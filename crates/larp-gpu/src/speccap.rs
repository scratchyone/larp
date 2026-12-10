//! Diagnostics: the specialisation capture (`LARP_SPECCAP`). For a window of
//! frames, every execution (draw, mesh draw, dispatch, indirect execution)
//! of every program: its stages, its place in the run's submissions, the
//! raw root arguments its stages see, and the bytes of every constant view
//! its stages read, as the title had them when the execution was recorded
//! (the bind). The bytes are kept once each, by their hash.
//!
//! For guards: every view's bytes are read again when the list is
//! submitted and compared; for one execution in `LARP_SPECCAP_CARD_EVERY`
//! (default 16) the bytes the card reads (the fed heap's card buffer, at the
//! execution's place in the list, as `crate::passrec` copies them) are
//! copied back and compared with both.
//!
//! Views in memory the GPU owns (flags `g`/`t`: written by the card, so the
//! bind bytes may be stale): with `LARP_SPECCAP_OWNED` (`all`, or a comma
//! list of 16-digit program hashes) every execution of a named program also
//! copies back the bytes the card reads for each such view, from the
//! memory's copy on the card at the execution's place in the list
//! (`crate::shadow`, as `HostList::card_constants_at` reads it). Such an
//! execution counts as sampled; its card bytes are in `card.tsv` and
//! `blobs.bin` like the fed heap's.
//!
//! Start (`LARP_SPECCAP`): `route` (`LARP_SPECCAP_DELAY_S` seconds, default
//! 30, after the bench route's start, [`route_started`]), `frame:<n>`
//! (presented frame n), `file` (once `<folder>/GO` exists; looked for every
//! 30 frames), or `secs:<s>` (s seconds after the first present). It runs
//! `LARP_SPECCAP_FRAMES` frames (default 300) and closes by itself: the
//! folder's `CLOSED` file says the capture is whole. No key, no window.
//!
//! Folder (`LARP_SPECCAP_DIR`, else `speccap-<unix seconds>` in the data
//! folder):
//! - `execs.tsv`: one line per execution, in submission order within a list
//!   (see its header line).
//! - `blobs.bin` + `blobs.tsv`: every distinct byte string once (hash,
//!   offset, length).
//! - `card.tsv`: the sampled executions' card bytes per view.
//! - `programs.tsv`, `variants.tsv` (executions per program and tuple of
//!   bind bytes), `summary.txt`: counts and mismatches, written at the
//!   close.
//!
//! Views are named as `larp-shader` names them: the stage, the table's root
//! parameter (`slot`) and the view's dword in the table (`dword`; entry
//! `dword / 8` of 32 bytes), or a root constant view (`entry` = `root`).

use std::collections::{HashMap, HashSet};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::HostList;
use crate::pipeline::host::HostPipeline;

/// The `dword` of a root constant view.
pub(crate) const ROOT: u32 = u32::MAX;
/// Frames after which work never submitted or never finished is given up.
const GIVE_UP: u64 = 240;
const CARD_BUFFERS: usize = 16;

enum Start {
    Route(f64),
    Frame(u64),
    File,
    Secs(f64),
}

struct Config {
    start: Start,
    frames: u64,
    most: u32,
    card_every: u64,
    card_bytes: u64,
    /// Programs whose GPU-owned views' card bytes are copied every execution
    /// (`LARP_SPECCAP_OWNED`): `Some(empty)` for all.
    owned: Option<Vec<String>>,
    folder: PathBuf,
}

fn var<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG.get_or_init(read_config).as_ref()
}

fn read_config() -> Option<Config> {
    let v = std::env::var("LARP_SPECCAP").ok()?;
    let v = v.trim();
    let start = match v.split_once(':') {
        _ if v == "route" || v == "1" => Start::Route(var("LARP_SPECCAP_DELAY_S", 30.0f64)),
        _ if v == "file" => Start::File,
        Some(("frame", n)) if n.trim().parse::<u64>().is_ok() => Start::Frame(n.trim().parse().unwrap_or(0)),
        Some(("secs", s)) if s.trim().parse::<f64>().is_ok() => Start::Secs(s.trim().parse().unwrap_or(0.0)),
        _ => {
            tracing::warn!("LARP_SPECCAP: {v:?} is not route, file, frame:<n> or secs:<s>; the capture is off");
            return None;
        }
    };
    let folder = std::env::var_os("LARP_SPECCAP_DIR").map(PathBuf::from).unwrap_or_else(|| {
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        base().join(format!("speccap-{secs}"))
    });
    let c = Config {
        start,
        frames: var("LARP_SPECCAP_FRAMES", 300u64).max(1),
        most: var("LARP_SPECCAP_MAX_BYTES", 65536u32).clamp(16, 1 << 20),
        card_every: var("LARP_SPECCAP_CARD_EVERY", 16u64),
        card_bytes: var("LARP_SPECCAP_CARD_MB", 32u64).max(1) << 20,
        owned: std::env::var("LARP_SPECCAP_OWNED").ok().map(|v| {
            if v == "all" { Vec::new() } else { v.split(',').map(|h| h.trim().to_lowercase()).filter(|h| !h.is_empty()).collect() }
        }),
        folder,
    };
    tracing::info!(
        "speccap: on; start {}; {} frames; views kept to {} bytes; card bytes of one execution in {}; folder {}",
        match c.start {
            Start::Route(d) => format!("{d} s after the bench route's start"),
            Start::Frame(n) => format!("at frame {n}"),
            Start::File => "once GO exists in the folder".to_owned(),
            Start::Secs(s) => format!("{s} s after the first present"),
        },
        c.frames,
        c.most,
        c.card_every,
        c.folder.display(),
    );
    Some(c)
}

fn base() -> PathBuf {
    crate::capture::folder()
        .cloned()
        .or_else(|| std::env::var_os("LARP_DATA_DIR").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ----------------------------------------------------------------------------
// The window

const WAITING: u8 = 0;
const RECORDING: u8 = 1;
const CLOSING: u8 = 2;
const CLOSED: u8 = 3;

static STATE: AtomicU8 = AtomicU8::new(WAITING);
/// The quick test on every execution.
static ON: AtomicBool = AtomicBool::new(false);
static FIRST: AtomicU64 = AtomicU64::new(0);
static LAST: AtomicU64 = AtomicU64::new(0);
static CLOSE_AT: AtomicU64 = AtomicU64::new(0);
static ROUTE_AT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
static FIRST_PRESENT: OnceLock<std::time::Instant> = OnceLock::new();

/// Whether executions are being recorded now.
pub(crate) fn recording() -> bool {
    ON.load(Relaxed)
}

/// The bench route's flight started (`crate`'s users: `larp-hle`'s
/// `benchroute`).
pub fn route_started() {
    if config().is_some() {
        let mut at = lock(&ROUTE_AT);
        if at.is_none() {
            *at = Some(std::time::Instant::now());
            tracing::info!("speccap: the bench route started; the capture is armed");
        }
    }
}

fn begin(c: &Config, frame: u64, why: &str) {
    if let Err(e) = std::fs::create_dir_all(&c.folder) {
        tracing::warn!(error = %e, folder = %c.folder.display(), "speccap: no folder; the capture is off");
        STATE.store(CLOSED, Relaxed);
        return;
    }
    let _ = writer();
    FIRST.store(frame, Relaxed);
    LAST.store(frame + c.frames - 1, Relaxed);
    STATE.store(RECORDING, Relaxed);
    ON.store(true, Relaxed);
    tracing::info!("speccap: recording frames {} to {} ({why})", frame, frame + c.frames - 1);
}

/// At the title's present of `frame` (the frames recorded after it are
/// `frame + 1`).
pub(crate) fn presented(frame: u64) {
    let Some(c) = config() else { return };
    let first = *FIRST_PRESENT.get_or_init(std::time::Instant::now);
    let next = frame + 1;
    match STATE.load(Relaxed) {
        WAITING => {
            let why = match c.start {
                Start::Frame(n) => (next >= n).then(|| format!("frame {n}")),
                Start::Secs(s) => (first.elapsed().as_secs_f64() >= s).then(|| format!("{s} s after the first present")),
                Start::Route(d) => lock(&ROUTE_AT)
                    .as_ref()
                    .is_some_and(|at| at.elapsed().as_secs_f64() >= d)
                    .then(|| format!("{d} s after the bench route's start")),
                Start::File => (frame % 30 == 0 && c.folder.join("GO").exists()).then(|| "GO".to_owned()),
            };
            if let Some(why) = why {
                begin(c, next, &why);
            }
        }
        RECORDING => {
            card_poll(false);
            if next > LAST.load(Relaxed) {
                ON.store(false, Relaxed);
                STATE.store(CLOSING, Relaxed);
                CLOSE_AT.store(frame, Relaxed);
                with_cards(|cards| cards.seal());
                tracing::info!("speccap: frames recorded; closing once their lists have run");
            }
        }
        CLOSING => {
            let waited = frame.saturating_sub(CLOSE_AT.load(Relaxed));
            let pending = lock(&PENDING).as_ref().map_or(0, |p| p.values().map(Vec::len).sum::<usize>());
            card_poll(waited > GIVE_UP);
            let cards_left = with_cards(|cards| cards.busy());
            if (pending == 0 && cards_left == 0) || waited > GIVE_UP {
                STATE.store(CLOSED, Relaxed);
                let no_room = with_cards(|cards| cards.full);
                send(Job::Close { lost_pending: pending as u64, lost_cards: cards_left as u64, no_room });
            }
        }
        _ => {}
    }
}

// ----------------------------------------------------------------------------
// Recording

/// A constant view a stage of the bound pipeline reads.
pub(crate) struct View {
    pub(crate) stage: &'static str,
    pub(crate) slot: u8,
    /// The view's dword in its table ([`ROOT`]: a root view).
    pub(crate) dword: u32,
    pub(crate) address: u64,
    /// The view's size (a root view: the size its setter stored, 0 if none).
    pub(crate) size: u32,
    /// The end of the program's reads at fixed offsets, and its reads at
    /// offsets it computes (`larp_shader::emit::HostShader::constant_reads`;
    /// 0, 0 when not known).
    pub(crate) end: u32,
    pub(crate) computed: u32,
}

struct Kept {
    view: View,
    /// The bytes kept (the view's size or the program's reads past it,
    /// at most `LARP_SPECCAP_MAX_BYTES`).
    len: u32,
    bind: Option<u64>,
    /// The bind's bytes, until the submission compares them.
    bytes: Vec<u8>,
    /// At the submission: the hash then (`None`: unreadable).
    submit: Option<Option<u64>>,
    /// The card copy: (buffer, offset), or why none.
    card: Result<(usize, u64), &'static str>,
    /// At the bind: `g` all of the bytes are memory the GPU owns (the
    /// card's copy is the only holder; title memory may be stale), `t` some
    /// of them are, `w` flights in the air may write them.
    flags: &'static str,
}

struct Exec {
    id: u64,
    record_frame: u64,
    program: String,
    what: String,
    pos: u32,
    roots: u64,
    views: Vec<Kept>,
    sampled: bool,
}

static PENDING: Mutex<Option<HashMap<u64, Vec<Exec>>>> = Mutex::new(None);
static NEXT: AtomicU64 = AtomicU64::new(1);
/// Byte strings already sent to the writer, by hash.
static SEEN: Mutex<Option<HashSet<u64>>> = Mutex::new(None);

fn hash(bytes: &[u8]) -> u64 {
    let h = blake3::hash(bytes);
    u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default())
}

/// The hash of `bytes`, and the bytes sent to the writer if new.
fn keep(bytes: &[u8]) -> u64 {
    let h = hash(bytes);
    let new = lock(&SEEN).get_or_insert_with(HashSet::new).insert(h);
    if new {
        send(Job::Blob(h, bytes.to_vec()));
    }
    h
}

/// Before an execution of `p` on `list` (`what`: the command): what it
/// reads, recorded. `roots`: the root arguments its stages see, as bytes:
/// per root parameter a tag byte (`T` table: u64 offset of its first
/// descriptor in its heap, `!` outside the bound heaps: u64 address; `C`
/// constants: u16 count, then the dwords; `V` root view: u64 address, u64
/// size), the parameter's index byte, then the payload (little endian).
pub(crate) fn exec(list: &HostList, p: &HostPipeline, what: &str, views: Vec<View>, roots: &[u8]) {
    let Some(c) = config() else { return };
    let record_frame = crate::queue::presented() + 1;
    if record_frame < FIRST.load(Relaxed) || record_frame > LAST.load(Relaxed) {
        return;
    }
    let id = NEXT.fetch_add(1, Relaxed);
    let mut sampled = c.card_every > 0 && id % c.card_every == 0;
    let owned_copies = c.owned.as_ref().is_some_and(|w| {
        w.is_empty() || p.stages.iter().any(|s| w.iter().any(|h| format!("{}", s.shader.hash).starts_with(h.as_str())))
    });
    let program = p.stages.iter().map(|s| format!("{}:{}", s.shader.stage, s.shader.hash)).collect::<Vec<_>>().join(",");
    let roots = keep(roots);
    let mut waited = false;
    let mut kept = Vec::with_capacity(views.len());
    for view in views {
        let want = if view.size == 0 { 4096 } else { view.size.max(view.end) };
        let len = want.min(c.most);
        let mut bytes = vec![0u8; len as usize];
        let bind = (len > 0 && crate::host::read_title(view.address as *const u8, &mut bytes)).then(|| keep(&bytes));
        let (at, n) = (view.address as usize, len.max(1) as usize);
        let flags = match (
            crate::regions::owned(at, n),
            crate::regions::touches_owned(at, n),
            crate::host::flights_write(at, at + n),
        ) {
            (true, _, false) => "g",
            (true, _, true) => "gw",
            (false, true, false) => "t",
            (false, true, true) => "tw",
            (false, false, true) => "w",
            (false, false, false) => "",
        };
        let card = if view.dword == ROOT {
            Err("a root view")
        } else if owned_copies && (flags.contains('g') || flags.contains('t')) {
            let from = crate::shadow::find(view.address, u64::from(len.max(1)))
                .ok_or("GPU-owned, no copy on the card")
                .and_then(|s| {
                    let o = s.offset_in(view.address).ok_or("GPU-owned, not in its copy")?;
                    (s.left(view.address) >= u64::from(len)).then_some(()).ok_or("GPU-owned, past its copy")?;
                    Ok((s.buffer.clone(), o))
                });
            match from {
                Ok((buffer, o)) => card_copy_from(list, &buffer, o, len, record_frame, id, kept.len(), &mut waited),
                Err(e) => Err(e),
            }
        } else if !sampled {
            Err("not sampled")
        } else {
            card_copy(list, view.address, len, record_frame, id, kept.len(), &mut waited)
        };
        sampled |= card.is_ok();
        kept.push(Kept { view, len, bind, bytes, submit: None, card, flags });
    }
    if waited {
        crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
    }
    let mut pending = lock(&PENDING);
    let execs = pending.get_or_insert_with(HashMap::new).entry(list.id()).or_default();
    let pos = execs.len() as u32;
    execs.push(Exec { id, record_frame, program, what: what.to_owned(), pos, roots, views: kept, sampled });
}

/// At the submission of `list`: its executions get their place, their
/// views' bytes are read again, and they go to the writer.
pub(crate) fn submitted(list: &HostList) {
    if STATE.load(Relaxed) == WAITING || config().is_none() {
        return;
    }
    let ordinal = crate::host::started();
    let in_submission = {
        static IN_SUBMISSION: Mutex<(u64, u32)> = Mutex::new((0, 0));
        let mut s = lock(&IN_SUBMISSION);
        if s.0 != ordinal {
            *s = (ordinal, 0);
        }
        s.1 += 1;
        s.1 - 1
    };
    let Some(mut execs) = lock(&PENDING).as_mut().and_then(|p| p.remove(&list.id())) else {
        return;
    };
    let frame = crate::queue::presented() + 1;
    for e in &mut execs {
        for k in &mut e.views {
            if k.bind.is_none() {
                k.submit = Some(None);
                continue;
            }
            let mut now = vec![0u8; k.len as usize];
            k.submit = Some(if crate::host::read_title(k.view.address as *const u8, &mut now) {
                Some(if now == k.bytes { k.bind.unwrap_or(0) } else { keep(&now) })
            } else {
                None
            });
            k.bytes = Vec::new();
            if let Ok((buffer, offset)) = k.card {
                with_cards(|cards| cards.submitted(buffer, offset, ordinal));
            }
        }
    }
    send(Job::Execs { frame, ordinal, in_submission, list: list.id(), execs });
}

// ----------------------------------------------------------------------------
// The card's bytes, for sampled executions

struct CardEntry {
    offset: u64,
    len: u32,
    exec: u64,
    view: usize,
    ordinal: Option<u64>,
}

struct CardBuffer {
    buffer: ID3D12Resource,
    used: u64,
    /// Taken for a frame's copies and not given back yet.
    busy: bool,
    /// No copy goes in any more: (the frame it was sealed at).
    sealed: Option<u64>,
    frame: u64,
    entries: Vec<CardEntry>,
}

#[derive(Default)]
struct Cards {
    buffers: Vec<CardBuffer>,
    current: Option<usize>,
    failed: bool,
    /// Copies not made: no room.
    full: u64,
}

impl Cards {
    fn seal(&mut self) {
        if let Some(i) = self.current.take() {
            self.buffers[i].sealed = Some(crate::queue::presented());
        }
    }

    fn busy(&self) -> usize {
        self.buffers.iter().filter(|b| b.busy).count()
    }

    fn submitted(&mut self, buffer: usize, offset: u64, ordinal: u64) {
        if let Some(e) = self.buffers.get_mut(buffer).and_then(|b| b.entries.iter_mut().find(|e| e.offset == offset)) {
            e.ordinal = Some(ordinal);
        }
    }
}

static CARDS: Mutex<Option<Cards>> = Mutex::new(None);

fn with_cards<R>(f: impl FnOnce(&mut Cards) -> R) -> R {
    let mut a = lock(&CARDS);
    f(a.get_or_insert_with(Cards::default))
}

fn readback(size: u64) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe {
        host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made)
    }
    .ok()?;
    made.inspect(|b| crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, b))
}

/// A copy of what the card reads at `address` (`len` bytes) at this point of
/// `list`, into a read-back buffer: where it is.
fn card_copy(
    list: &HostList,
    address: u64,
    len: u32,
    record_frame: u64,
    exec: u64,
    view: usize,
    waited: &mut bool,
) -> Result<(usize, u64), &'static str> {
    let shadow = crate::heapfeed::holding(address, u64::from(len)).ok_or("not in the fed heap")?;
    let from = shadow.offset_in(address).ok_or("not in the fed heap's card buffer")?;
    if shadow.left(address) < u64::from(len) {
        return Err("past the fed heap's card buffer");
    }
    card_copy_from(list, &shadow.buffer, from, len, record_frame, exec, view, waited)
}

/// [`card_copy`] of `len` bytes at byte `from` of the card buffer `source`.
#[allow(clippy::too_many_arguments)]
fn card_copy_from(
    list: &HostList,
    source: &ID3D12Resource,
    from: u64,
    len: u32,
    record_frame: u64,
    exec: u64,
    view: usize,
    waited: &mut bool,
) -> Result<(usize, u64), &'static str> {
    let Some(c) = config() else { return Err("off") };
    if len == 0 {
        return Err("no bytes");
    }
    let (into, i, at) = with_cards(|cards| -> Result<_, &'static str> {
        let fits = |b: &CardBuffer| b.used.next_multiple_of(16) + u64::from(len) <= c.card_bytes;
        let current = cards.current.filter(|&i| cards.buffers[i].frame == record_frame && fits(&cards.buffers[i]));
        let i = match current {
            Some(i) => i,
            None => {
                cards.seal();
                let free = cards.buffers.iter().position(|b| !b.busy);
                let i = match free {
                    Some(i) => i,
                    None if cards.buffers.len() < CARD_BUFFERS && !cards.failed => match readback(c.card_bytes) {
                        Some(buffer) => {
                            cards.buffers.push(CardBuffer { buffer, used: 0, busy: false, sealed: None, frame: 0, entries: Vec::new() });
                            cards.buffers.len() - 1
                        }
                        None => {
                            cards.failed = true;
                            tracing::warn!("speccap: no read-back buffer; no more card bytes");
                            cards.full += 1;
                            return Err("no read-back buffer");
                        }
                    },
                    None => {
                        cards.full += 1;
                        return Err("the read-back buffers were full");
                    }
                };
                let b = &mut cards.buffers[i];
                (b.busy, b.used, b.sealed, b.frame) = (true, 0, None, record_frame);
                cards.current = Some(i);
                i
            }
        };
        let b = &mut cards.buffers[i];
        let at = b.used.next_multiple_of(16);
        b.used = at + u64::from(len);
        b.entries.push(CardEntry { offset: at, len, exec, view, ordinal: None });
        Ok((b.buffer.clone(), i, at))
    })?;
    if !*waited {
        // Whatever wrote the bytes before, done before the copy reads them.
        crate::barriers::wait(list, crate::barriers::Wait::Dump);
        *waited = true;
    }
    // SAFETY: an open list; both buffers are live and the ranges inside
    // them (checked above; the destination is the copy's own).
    unsafe { list.list.CopyBufferRegion(&into, at, source, from, u64::from(len)) };
    Ok((i, at))
}

/// The card buffers whose copies have all run: their bytes, to the writer.
/// `give_up`: entries never submitted are lost (not waited for).
fn card_poll(give_up: bool) {
    let finished = crate::host::finished();
    let now = crate::queue::presented();
    let ready: Vec<(usize, ID3D12Resource, u64, Vec<CardEntry>)> = with_cards(|cards| {
        let mut ready = Vec::new();
        for (i, b) in cards.buffers.iter_mut().enumerate() {
            let Some(sealed) = b.sealed else { continue };
            if !b.busy {
                continue;
            }
            let late = give_up || now > sealed + GIVE_UP;
            let done = b.entries.iter().all(|e| e.ordinal.map_or(late, |o| o <= finished));
            if done {
                ready.push((i, b.buffer.clone(), b.used, std::mem::take(&mut b.entries)));
            }
        }
        ready
    });
    for (i, buffer, used, entries) in ready {
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: used as usize };
        // SAFETY: a read-back buffer whose copies have run.
        let mapped = used > 0 && unsafe { buffer.Map(0, Some(&range), Some(&mut data)) }.is_ok() && !data.is_null();
        let mut out = Vec::with_capacity(entries.len());
        for e in &entries {
            let got = match e.ordinal {
                Some(o) if mapped && o <= finished => {
                    // SAFETY: inside the mapped range (the copy's own room).
                    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>().add(e.offset as usize), e.len as usize) };
                    Some(keep(bytes))
                }
                _ => None,
            };
            out.push((e.exec, e.view, got));
        }
        if mapped {
            // SAFETY: mapped above; nothing written.
            unsafe { buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        }
        send(Job::Card(out));
        with_cards(|cards| {
            let b = &mut cards.buffers[i];
            (b.used, b.busy, b.sealed) = (0, false, None);
        });
    }
}

// ----------------------------------------------------------------------------
// The writer

enum Job {
    Blob(u64, Vec<u8>),
    Execs { frame: u64, ordinal: u64, in_submission: u32, list: u64, execs: Vec<Exec> },
    /// Sampled executions' card bytes: execution, view, hash (`None`: lost).
    Card(Vec<(u64, usize, Option<u64>)>),
    Close { lost_pending: u64, lost_cards: u64, no_room: u64 },
}

fn writer() -> &'static Mutex<Option<std::sync::mpsc::Sender<Job>>> {
    static WRITER: OnceLock<Mutex<Option<std::sync::mpsc::Sender<Job>>>> = OnceLock::new();
    WRITER.get_or_init(|| {
        let Some(c) = config() else { return Mutex::new(None) };
        let (send, receive) = std::sync::mpsc::channel::<Job>();
        let folder = c.folder.clone();
        let spawned = std::thread::Builder::new().name("speccap writer".into()).spawn(move || {
            if let Err(e) = write_loop(&folder, &receive) {
                tracing::warn!(error = %e, "speccap: the writer stopped");
            }
        });
        match spawned {
            Ok(_) => Mutex::new(Some(send)),
            Err(e) => {
                tracing::warn!(error = %e, "speccap: no writer thread; nothing is saved");
                Mutex::new(None)
            }
        }
    })
}

fn send(job: Job) {
    if let Some(s) = lock(writer()).as_ref() {
        let _ = s.send(job);
    }
}

#[derive(Default, Clone)]
struct Stats {
    execs: u64,
    views: u64,
    /// Views whose bytes could not be read at the bind or the submission.
    unread: u64,
    truncated: u64,
    /// Views (and executions with one) whose bytes changed between the bind
    /// and the submission.
    bind_submit: u64,
    bind_submit_execs: u64,
    /// Sampled views with card bytes, and those that differ from the
    /// submission's and from the bind's; card bytes lost.
    card: u64,
    card_submit: u64,
    card_bind: u64,
    card_lost: u64,
    /// Views in memory the GPU owns (all or some), executions with one,
    /// views flights in the air may write.
    owned: u64,
    owned_execs: u64,
    in_air: u64,
    /// Distinct bind byte strings over all its views.
    distinct: HashSet<u64>,
}

fn write_loop(folder: &Path, receive: &std::sync::mpsc::Receiver<Job>) -> std::io::Result<()> {
    let open = |name: &str| std::fs::File::create(folder.join(name)).map(|f| BufWriter::with_capacity(1 << 20, f));
    let mut execs_out = open("execs.tsv")?;
    let mut blobs = open("blobs.bin")?;
    let mut blob_index = open("blobs.tsv")?;
    let mut card_out = open("card.tsv")?;
    writeln!(
        execs_out,
        "# frame\tsubmit_frame\tsubmission\tin_submission\tlist\tpos\tid\tsampled\tprogram\twhat\troots\tviews (stage,slot,dword,size,len,end,computed,bind,submit,flags;...)"
    )?;
    writeln!(blob_index, "# hash\toffset\tlen")?;
    writeln!(card_out, "# id\tview\tcard\tvs_submit\tvs_bind")?;
    let mut blob_at = 0u64;
    let mut blob_count = 0u64;
    let mut stats: HashMap<String, Stats> = HashMap::new();
    let mut total = Stats::default();
    let mut frames: HashSet<u64> = HashSet::new();
    // Per program and tuple of its views' bind bytes (in order): executions.
    let mut variants: HashMap<(String, String), u64> = HashMap::new();
    // Sampled executions: program and per view (bind, submit).
    let mut sampled: HashMap<u64, (String, Vec<(Option<u64>, Option<u64>)>)> = HashMap::new();
    let started = std::time::Instant::now();
    let h = |x: Option<u64>| x.map_or_else(|| "?".to_owned(), |x| format!("{x:016x}"));
    let mut flushed = std::time::Instant::now();
    while let Ok(job) = receive.recv() {
        // Kept on disk as it goes: a title that exits before the close
        // loses at most a second of it.
        if flushed.elapsed().as_secs() >= 1 {
            for f in [&mut execs_out, &mut blobs, &mut blob_index, &mut card_out] {
                f.flush()?;
            }
            flushed = std::time::Instant::now();
        }
        match job {
            Job::Blob(hash, bytes) => {
                blobs.write_all(&bytes)?;
                writeln!(blob_index, "{hash:016x}\t{blob_at}\t{}", bytes.len())?;
                blob_at += bytes.len() as u64;
                blob_count += 1;
            }
            Job::Execs { frame, ordinal, in_submission, list, execs } => {
                frames.insert(frame);
                for e in execs {
                    let s = stats.entry(e.program.clone()).or_default();
                    s.execs += 1;
                    total.execs += 1;
                    let mut changed = false;
                    let mut gpu_owned = false;
                    let mut line = format!(
                        "{}\t{frame}\t{ordinal}\t{in_submission}\t{list}\t{}\t{}\t{}\t{}\t{}\t{:016x}\t",
                        e.record_frame,
                        e.pos,
                        e.id,
                        u8::from(e.sampled),
                        e.program,
                        e.what,
                        e.roots
                    );
                    let mut pairs = Vec::new();
                    for (k, v) in e.views.iter().enumerate() {
                        let submit = v.submit.flatten();
                        let differs = v.bind.is_some() && submit.is_some() && v.bind != submit;
                        let unread = v.bind.is_none() || submit.is_none();
                        let want = if v.view.size == 0 { 4096 } else { v.view.size.max(v.view.end) };
                        let truncated = v.len < want;
                        changed |= differs;
                        let owned = v.flags.contains('g') || v.flags.contains('t');
                        gpu_owned |= owned;
                        for t in [&mut *s, &mut total] {
                            t.owned += u64::from(owned);
                            t.in_air += u64::from(v.flags.contains('w'));
                            t.views += 1;
                            t.unread += u64::from(unread);
                            t.truncated += u64::from(truncated);
                            t.bind_submit += u64::from(differs);
                        }
                        if let Some(b) = v.bind {
                            s.distinct.insert(b);
                        }
                        if k > 0 {
                            line.push(';');
                        }
                        let dword = if v.view.dword == ROOT { "root".to_owned() } else { v.view.dword.to_string() };
                        line.push_str(&format!(
                            "{},{},{},{},{},{},{},{},{},{}",
                            v.view.stage,
                            v.view.slot,
                            dword,
                            v.view.size,
                            v.len,
                            v.view.end,
                            v.view.computed,
                            h(v.bind),
                            if differs { h(submit) } else if submit.is_none() { "?".to_owned() } else { "=".to_owned() },
                            v.flags
                        ));
                        pairs.push((v.bind, submit));
                    }
                    if gpu_owned {
                        s.owned_execs += 1;
                        total.owned_execs += 1;
                    }
                    if changed {
                        s.bind_submit_execs += 1;
                        total.bind_submit_execs += 1;
                    }
                    let tuple = pairs.iter().map(|p| h(p.0)).collect::<Vec<_>>().join(",");
                    *variants.entry((e.program.clone(), tuple)).or_default() += 1;
                    if e.sampled {
                        sampled.insert(e.id, (e.program.clone(), pairs));
                    }
                    writeln!(execs_out, "{line}")?;
                }
            }
            Job::Card(entries) => {
                for (id, view, card) in entries {
                    let Some((program, pairs)) = sampled.get(&id) else { continue };
                    let (bind, submit) = pairs.get(view).copied().unwrap_or((None, None));
                    let s = stats.entry(program.clone()).or_default();
                    let cmp = |x: Option<u64>| match (card, x) {
                        (Some(c), Some(x)) => if c == x { "=" } else { "!" },
                        _ => "?",
                    };
                    let (vs_submit, vs_bind) = (cmp(submit), cmp(bind));
                    for t in [&mut *s, &mut total] {
                        if card.is_some() {
                            t.card += 1;
                            t.card_submit += u64::from(vs_submit == "!");
                            t.card_bind += u64::from(vs_bind == "!");
                        } else {
                            t.card_lost += 1;
                        }
                    }
                    writeln!(card_out, "{id}\t{view}\t{}\t{vs_submit}\t{vs_bind}", h(card))?;
                }
            }
            Job::Close { lost_pending, lost_cards, no_room } => {
                for f in [&mut execs_out, &mut blobs, &mut blob_index, &mut card_out] {
                    f.flush()?;
                }
                let mut programs = open("programs.tsv")?;
                writeln!(
                    programs,
                    "# program\texecs\tviews\tdistinct_bind_blobs\tunread\ttruncated\tbind_ne_submit_views\tbind_ne_submit_execs\tcard_views\tcard_ne_submit\tcard_ne_bind\tcard_lost\tgpu_owned_views\tgpu_owned_execs\tin_air_views"
                )?;
                let mut rows: Vec<_> = stats.iter().collect();
                rows.sort_by(|a, b| b.1.execs.cmp(&a.1.execs));
                for (p, s) in &rows {
                    writeln!(
                        programs,
                        "{p}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        s.execs,
                        s.views,
                        s.distinct.len(),
                        s.unread,
                        s.truncated,
                        s.bind_submit,
                        s.bind_submit_execs,
                        s.card,
                        s.card_submit,
                        s.card_bind,
                        s.card_lost,
                        s.owned,
                        s.owned_execs,
                        s.in_air
                    )?;
                }
                programs.flush()?;
                let mut out = open("variants.tsv")?;
                writeln!(out, "# program\texecs\tbind hashes of its views, in execs.tsv order")?;
                let mut rows: Vec<_> = variants.iter().collect();
                rows.sort_by(|a, b| b.1.cmp(a.1));
                for ((program, tuple), n) in rows {
                    writeln!(out, "{program}\t{n}\t{tuple}")?;
                }
                out.flush()?;
                let progs_bind_submit = stats.values().filter(|s| s.bind_submit > 0).count();
                let progs_card = stats.values().filter(|s| s.card_submit > 0).count();
                let summary = format!(
                    "frames {}\nexecutions {}\nprograms {}\nvariants {}\nviews {}\ndistinct_blobs {}\nblob_bytes {}\nunread_views {}\ntruncated_views {}\n\
                     bind_ne_submit_views {}\nbind_ne_submit_execs {}\nprograms_with_bind_ne_submit {}\ncard_sampled_views {}\n\
                     card_ne_submit {}\ncard_ne_bind {}\ncard_lost {}\nprograms_with_card_ne_submit {}\nlost_pending_execs {}\n\
                     gpu_owned_views {}\ngpu_owned_execs {}\nin_air_views {}\nlost_card_buffers {}\ncard_copies_without_room {}\nwriter_seconds {:.1}\n",
                    frames.len(),
                    total.execs,
                    stats.len(),
                    variants.len(),
                    total.views,
                    blob_count,
                    blob_at,
                    total.unread,
                    total.truncated,
                    total.bind_submit,
                    total.bind_submit_execs,
                    progs_bind_submit,
                    total.card,
                    total.card_submit,
                    total.card_bind,
                    total.card_lost,
                    progs_card,
                    lost_pending,
                    total.owned,
                    total.owned_execs,
                    total.in_air,
                    lost_cards,
                    no_room,
                    started.elapsed().as_secs_f64(),
                );
                std::fs::write(folder.join("summary.txt"), &summary)?;
                std::fs::write(folder.join("CLOSED"), b"closed\n")?;
                tracing::info!("speccap: closed, {}: {}", folder.display(), summary.replace('\n', "; "));
                return Ok(());
            }
        }
    }
    Ok(())
}
