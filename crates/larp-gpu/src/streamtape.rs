//! The streaming tape (`LARP_STREAM_TAPE=<dir>`; nothing otherwise): one
//! row a presented frame and one line a storage event, for measuring where
//! a frame's time goes while the world streams in and how far ahead the
//! title's reads could be known.
//!
//! `frames.csv`: per present, the frame number, its time (microseconds
//! since the tape began, on the presenting thread after the host's Present)
//! and the interval since the present before; then, for each counter of
//! every group ([`group`]), what it gained since the present before; then
//! the gauges ([`gauge`]) as they stand. A group is a slice of cumulative
//! counters a module owns and only ever adds to; the tape keeps the last
//! value it read of each, so nothing is reset and the module's own periodic
//! lines are untouched. A `#columns` line precedes the first row and every
//! row after a group or gauge joined.
//!
//! `events.csv`: lines in the order the writer got them, each starting
//! with its kind and a time in microseconds on the same clock ([`now_us`]);
//! the fields of each kind are said in the file's first lines (`#`).
//!
//! Both files are written by a thread of the tape's every 250 ms; the
//! present and the storage workers only push to buffers under a short lock.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

struct Tape {
    start: Instant,
    groups: Mutex<Vec<Group>>,
    gauges: Mutex<Vec<(&'static str, &'static AtomicU64)>>,
    frames: Mutex<Vec<String>>,
    events: Mutex<Vec<String>>,
    last_present: AtomicU64,
    width: AtomicU64,
}

struct Group {
    prefix: &'static str,
    counters: &'static [AtomicU64],
    names: &'static [&'static str],
    last: Vec<u64>,
}

static TAPE: OnceLock<Option<Tape>> = OnceLock::new();

fn tape() -> Option<&'static Tape> {
    TAPE.get_or_init(|| {
        let dir = std::env::var_os("LARP_STREAM_TAPE").filter(|d| !d.is_empty())?;
        let dir = std::path::PathBuf::from(dir);
        if let Err(error) = std::fs::create_dir_all(&dir) {
            tracing::warn!(%error, dir = %dir.display(), "stream tape: the folder could not be made; no tape");
            return None;
        }
        let spawned = std::thread::Builder::new()
            .name("larp: stream tape".into())
            .spawn(move || writer(dir));
        if let Err(error) = spawned {
            tracing::warn!(%error, "stream tape: no writer thread; no tape");
            return None;
        }
        tracing::info!("stream tape: on");
        Some(Tape {
            start: Instant::now(),
            groups: Mutex::new(Vec::new()),
            gauges: Mutex::new(Vec::new()),
            frames: Mutex::new(Vec::new()),
            events: Mutex::new(Vec::new()),
            last_present: AtomicU64::new(0),
            width: AtomicU64::new(u64::MAX),
        })
    })
    .as_ref()
}

/// Whether the tape is on (`LARP_STREAM_TAPE` names a folder).
#[inline]
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| tape().is_some())
}

/// Microseconds since the tape began (0 with no tape).
pub fn now_us() -> u64 {
    tape().map_or(0, |t| t.start.elapsed().as_micros() as u64)
}

/// The microsecond on the tape's clock of `at`.
pub fn us_of(at: Instant) -> u64 {
    tape().map_or(0, |t| at.saturating_duration_since(t.start).as_micros() as u64)
}

/// Adds a group of cumulative counters, written per frame as
/// `<prefix>.<name>` columns (once per prefix).
pub fn group(prefix: &'static str, counters: &'static [AtomicU64], names: &'static [&'static str]) {
    let Some(t) = tape() else { return };
    let mut groups = t.groups.lock().unwrap_or_else(|e| e.into_inner());
    if groups.iter().any(|g| g.prefix == prefix) {
        return;
    }
    let last = counters.iter().map(|c| c.load(Relaxed)).collect();
    let names = &names[..names.len().min(counters.len())];
    let counters = &counters[..names.len()];
    groups.push(Group { prefix, counters, names, last });
}

/// Adds a gauge: a value written per frame as it stands.
pub fn gauge(name: &'static str, value: &'static AtomicU64) {
    let Some(t) = tape() else { return };
    let mut gauges = t.gauges.lock().unwrap_or_else(|e| e.into_inner());
    if !gauges.iter().any(|g| g.0 == name) {
        gauges.push((name, value));
    }
}

/// Adds an event line `kind,us,fields`.
pub fn event(kind: &str, us: u64, fields: std::fmt::Arguments) {
    let Some(t) = tape() else { return };
    let line = format!("{kind},{us},{fields}\n");
    t.events.lock().unwrap_or_else(|e| e.into_inner()).push(line);
}

/// FNV-1a of `bytes` (names and paths on the tape).
pub fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

fn columns(groups: &[Group], gauges: &[(&'static str, &'static AtomicU64)]) -> String {
    let mut s = String::from("frame,us,interval_us");
    for g in groups {
        for n in g.names {
            s.push(',');
            s.push_str(g.prefix);
            s.push('.');
            s.push_str(n);
        }
    }
    for (n, _) in gauges {
        s.push_str(",g.");
        s.push_str(n);
    }
    s
}

/// A present: one row (`crate::queue` calls this after each).
pub(crate) fn presented(frame: u64) {
    let Some(t) = tape() else { return };
    static GROUPS: std::sync::Once = std::sync::Once::new();
    GROUPS.call_once(|| {
        crate::submitzones::tape_groups();
        crate::mips::tape_group();
        crate::texevents::tape_group();
        crate::host::mip_stream_tape_group();
        crate::framewaits::tape_group();
        crate::pipeline::tape_gauges();
    });
    let us = t.start.elapsed().as_micros() as u64;
    let before = t.last_present.swap(us, Relaxed);
    let interval = if before == 0 { 0 } else { us - before };
    use std::fmt::Write as _;
    let mut row = String::with_capacity(2048);
    let _ = write!(row, "{frame},{us},{interval}");
    let header = {
        let mut groups = t.groups.lock().unwrap_or_else(|e| e.into_inner());
        let mut width = 0;
        for g in groups.iter_mut() {
            for (i, c) in g.counters.iter().enumerate() {
                let v = c.load(Relaxed);
                let _ = write!(row, ",{}", v.wrapping_sub(g.last[i]));
                g.last[i] = v;
            }
            width += g.counters.len();
        }
        let gauges = t.gauges.lock().unwrap_or_else(|e| e.into_inner());
        for (_, v) in gauges.iter() {
            let _ = write!(row, ",{}", v.load(Relaxed));
        }
        width += gauges.len() << 32;
        (t.width.swap(width as u64, Relaxed) != width as u64).then(|| format!("#columns,{}\n", columns(&groups, &gauges)))
    };
    row.push('\n');
    let mut frames = t.frames.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(header) = header {
        frames.push(header);
    }
    frames.push(row);
}

fn writer(dir: std::path::PathBuf) {
    let open = |name: &str| {
        std::fs::File::create(dir.join(name)).map(|f| std::io::BufWriter::with_capacity(1 << 20, f))
    };
    let (mut frames, mut events) = match (open("frames.csv"), open("events.csv")) {
        (Ok(f), Ok(e)) => (f, e),
        (Err(error), _) | (_, Err(error)) => {
            tracing::warn!(%error, "stream tape: a file could not be made; nothing is written");
            return;
        }
    };
    let _ = events.write_all(EVENT_FIELDS.as_bytes());
    let t = loop {
        if let Some(Some(t)) = TAPE.get() {
            break t;
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    loop {
        std::thread::sleep(Duration::from_millis(250));
        let f = std::mem::take(&mut *t.frames.lock().unwrap_or_else(|e| e.into_inner()));
        let e = std::mem::take(&mut *t.events.lock().unwrap_or_else(|e| e.into_inner()));
        for line in f {
            let _ = frames.write_all(line.as_bytes());
        }
        for line in e {
            let _ = events.write_all(line.as_bytes());
        }
        let _ = frames.flush();
        let _ = events.flush();
    }
}

/// The event kinds and their fields: the events file's first lines.
const EVENT_FIELDS: &str = "\
# S,us,seq,queue,class: storage reads submitted to the workers (one line per read, at the title's Submit)
# R,us_end,seq,queue,us_start,served,options,file,offset,source_size,destination_size,into,read_us,inflate_us,unpack_us,write_us,store_us,destination,name: a storage read run (served 0 plain 1 decoded 2 stored 3 failed; into 0 title memory 1 mip buffer 2 none/refused; file: hash of its path, 0 for a memory source; name: hash of the request's name, 0 for none)
# W,us,queue,submitted_us: a status entry written (a batch of the title's done)
# Q,us,queue,waited_us: a title thread waited for room in a full queue
# N,us,hash,text: a request name first seen
# F,us,hash,path: a file opened
# L,us,place,ms_asked,slept_us: a title Sleep of 1 ms or more
";
