//! The player: a capture's records, in order, on this layer as built now,
//! with no title. Calls go to the player's own objects' methods (the slots
//! the title called), events put memory and reservations back as the run
//! had them.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::rec::{self, Ev, Rd};
use crate::object::This;

/// What a play asks for.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Stop after this frame (0: play to the end).
    pub last_frame: u64,
    /// Start at the capture's window (`LARP_REPLAY_WINDOW`): before it only
    /// what makes and changes objects plays (and title memory, and the lists
    /// the window submits from their last reset), no frame's work; at it the
    /// card's state and the fences' values are put back.
    pub trim: bool,
    /// Which window of a multi-window capture a trimmed play starts at.
    pub window: u32,
    /// Frames `[first, last_frame)` are played this many times more, in this
    /// process (`LARP_REPLAY_LOOPS`): their records are kept as the first
    /// play reads them and played again, with no object made again, the
    /// card drained and the fences put back to the first frame's values
    /// before each pass. The card's other state is not put back.
    pub loops: u32,
    /// The loop's first frame.
    pub first: u64,
}

/// Where the player's time went in the frame being played (calls include
/// the present's, and so the frame's end, [`super::bench`]).
#[derive(Clone, Copy, Default)]
pub(crate) struct FrameCpu {
    pub calls: std::time::Duration,
    pub count: u64,
    pub longest: std::time::Duration,
    pub longest_name: &'static str,
    pub memory: std::time::Duration,
    pub memory_bytes: u64,
    pub side: std::time::Duration,
}

static FRAME_CPU: Mutex<FrameCpu> = Mutex::new(FrameCpu {
    calls: std::time::Duration::ZERO,
    count: 0,
    longest: std::time::Duration::ZERO,
    longest_name: "",
    memory: std::time::Duration::ZERO,
    memory_bytes: 0,
    side: std::time::Duration::ZERO,
});

fn frame_cpu_add(f: impl FnOnce(&mut FrameCpu)) {
    f(&mut FRAME_CPU.lock().unwrap_or_else(|e| e.into_inner()));
}

/// The frame's [`FrameCpu`] so far, and a new frame's begun. The present's
/// own call is still being played: it counts in the next frame.
pub(crate) fn frame_cpu() -> FrameCpu {
    std::mem::take(&mut *FRAME_CPU.lock().unwrap_or_else(|e| e.into_inner()))
}

fn method_name(t: u8, slot: u16) -> &'static str {
    super::methods::METHODS
        .iter()
        .find(|m| m.0 == t && m.1 == slot)
        .map_or("?", |m| m.2)
}

/// What a play did.
#[derive(Debug, Default)]
pub struct Report {
    pub records: u64,
    pub calls: u64,
    pub frames: u64,
    pub memory_bytes: u64,
    /// Calls that could not be played, by (table, slot): count and the
    /// first reason.
    pub failed: BTreeMap<(u8, u16), (u64, String)>,
    /// Calls whose result differed from the run's, by (table, slot).
    pub differed: BTreeMap<(u8, u16), u64>,
    /// Objects of the run named before the player had made them.
    pub missing_objects: u64,
    /// Blocks the run gave out that the player's calls did not take.
    pub blocks_left: u64,
    pub notes: BTreeMap<&'static str, u64>,
    pub seconds: f64,
    /// Records and bytes of the stream by what they are (calls by table,
    /// events by kind).
    pub kinds: BTreeMap<String, (u64, u64)>,
}

impl Report {
    /// One readable summary.
    pub fn text(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let _ = writeln!(
            s,
            "records {} calls {} frames {} memory {:.1} MB in {:.2} s; missing objects {}, blocks left {}",
            self.records,
            self.calls,
            self.frames,
            self.memory_bytes as f64 / 1e6,
            self.seconds,
            self.missing_objects,
            self.blocks_left
        );
        for ((t, slot), (n, why)) in &self.failed {
            let _ = writeln!(s, "failed {} x{n}: {why}", name(*t, *slot));
        }
        for ((t, slot), n) in &self.differed {
            let _ = writeln!(s, "result differed {} x{n}", name(*t, *slot));
        }
        for (what, n) in &self.notes {
            let _ = writeln!(s, "note x{n}: {what}");
        }
        for (kind, (n, bytes)) in &self.kinds {
            let _ = writeln!(
                s,
                "stream {kind}: {n} records, {:.1} MB",
                *bytes as f64 / 1e6
            );
        }
        s
    }
}

fn name(t: u8, slot: u16) -> String {
    super::methods::METHODS
        .iter()
        .find(|m| m.0 == t && m.1 == slot)
        .map_or_else(|| format!("{t}/{slot}"), |m| format!("{}({t}/{slot})", m.2))
}

static REPORT: Mutex<Option<Report>> = Mutex::new(None);
static FRAMES: AtomicU64 = AtomicU64::new(0);

fn report<R>(f: impl FnOnce(&mut Report) -> R) -> R {
    f(REPORT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default())
}

pub(crate) fn missing_object(run: u64) {
    let n = report(|r| {
        r.missing_objects += 1;
        r.missing_objects
    });
    if n <= 20 {
        tracing::warn!(
            run = format_args!("{run:#x}"),
            "replay: an object of the run the player has not made"
        );
    }
}

pub(crate) fn note(what: &'static str) {
    report(|r| *r.notes.entry(what).or_default() += 1);
}

/// The method in `slot` of the player's object `this`.
pub(crate) fn method(this: This, slot: u16) -> *const () {
    // SAFETY: one of our objects; its table has the slot.
    unsafe { *(*this).table().add(usize::from(slot)) }
}

/// A call handed out an object: the run's `run`, the player's `ours`.
pub(crate) fn handed_out(run: u64, ours: u64) {
    if run != 0 {
        super::play_objects().set(run, ours as This);
    }
    LAST_HANDED.with(|c| c.set(run));
}

/// A call's result against the run's.
pub(crate) fn returned(table: u8, slot: u16, was: u64, got: u64) {
    if was != got {
        report(|r| *r.differed.entry((table, slot)).or_default() += 1);
    }
}

pub(crate) fn frame_presented() {
    FRAMES.fetch_add(1, Ordering::Relaxed);
    if crate::host::replay_hide_window() {
        note("the window was shown by something; hidden again");
        tracing::warn!("replay: something showed the window; hidden again");
    }
    super::bench::presented();
    super::probe::presented(frame() - 1);
}

/// The frame being played: presents played so far.
pub(crate) fn frame() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

thread_local! {
    static LAST_HANDED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

static FENCES: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());

/// A fence the player made (the call that made it handed it out last).
pub(crate) fn fence_made(ours: u64) {
    let run = LAST_HANDED.with(std::cell::Cell::get);
    FENCES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(run, ours);
}

/// An address the title names in a list (waits, writes, copies): one inside
/// a fence of the run (its value: the title reads it at the fence's GPU
/// address) becomes the player's fence's; title memory stays (the player
/// has it at the run's addresses).
pub(crate) fn address(run: u64) -> u64 {
    const FENCE_BYTES: u64 = 256;
    let fences = FENCES.lock().unwrap_or_else(|e| e.into_inner());
    match fences.range(..=run).next_back() {
        Some((&f, &ours)) if run < f + FENCE_BYTES => ours + (run - f),
        _ => run,
    }
}

/// Commits `[at, at + len)` (reserved by the player before anything else,
/// else reserved here): the run's address. Null if it can't be had.
pub(crate) fn commit(at: usize, len: usize) -> *mut u8 {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    if len == 0 {
        return at as *mut u8;
    }
    // SAFETY: committing pages of a range the player owns, or reserving a
    // free one at that address.
    unsafe {
        let p = VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE);
        if !p.is_null() {
            return at as *mut u8;
        }
        let base = at & !0xffff;
        let p = VirtualAlloc(
            base as *const _,
            at + len - base,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        );
        if p.is_null() {
            note("an address of the run could not be had");
            tracing::error!(
                at = format_args!("{at:#x}"),
                len,
                "replay: the run's address is taken in this process"
            );
            return std::ptr::null_mut();
        }
    }
    at as *mut u8
}

thread_local! {
    /// The run's blocks for the call being played (from its thread's
    /// [`Ev::Block`] events), taken in order by [`super::forced_address`].
    pub(crate) static BLOCKS: std::cell::RefCell<VecDeque<(usize, usize)>> = const { std::cell::RefCell::new(VecDeque::new()) };
}

/// Plays the capture in `dir`.
pub fn play(dir: &std::path::Path, options: &Options) -> anyhow::Result<Report> {
    let started = std::time::Instant::now();
    watch_progress();
    let path = super::pack::stream_path(dir);
    let packed = super::pack::is_packed(&path);
    let map = if packed {
        None
    } else {
        Some(Mapped::open(&path)?)
    };
    super::set_mode(super::Mode::Replay);
    commit_on_touch();
    *REPORT.lock().unwrap_or_else(|e| e.into_inner()) = Some(Report::default());
    FRAMES.store(0, Ordering::Relaxed);
    if options.trim {
        stage(Stage::TrimPlan);
    }
    let mut skip = match (&map, options.trim) {
        (_, false) => Skip::default(),
        (Some(m), true) => trim_plan(rec::iter_from(m.bytes(), 8), options.window)?,
        (None, true) => trim_plan_packed(&path, options.window)?,
    };
    let mut unpacker = if packed {
        Some(super::pack::Unpacker::open(&path, UNPACK_THREADS, false)?)
    } else {
        None
    };
    let mut pending: HashMap<u32, VecDeque<(usize, usize)>> = HashMap::new();
    let mut memory_bytes = 0u64;
    let mut side_buffers = super::side::Buffers::default();
    let mut threads = RunThreads::default();
    let mut fences: Vec<(u64, u64)> = Vec::new();
    let (mut calls, mut count) = (0u64, 0u64);
    let mut kind_counts: BTreeMap<(u8, u16), (u64, u64)> = BTreeMap::new();
    let mut whole = map.as_ref().map(Mapped::bytes);
    let mut keep = Loop::new(options);
    let mut kept_bytes: Vec<u8> = Vec::new();
    let mut loop_bytes: Vec<u8> = Vec::new();
    'play: loop {
        let block;
        let data: &[u8] = match (whole.take(), unpacker.as_mut()) {
            _ if keep.passing() => {
                pending.clear();
                if keep.pass_begins() {
                    &loop_bytes
                } else {
                    break;
                }
            }
            (Some(bytes), _) => {
                anyhow::ensure!(
                    bytes.len() >= 8 && &bytes[..8] == rec::MAGIC,
                    "not a replay capture stream"
                );
                bytes
            }
            (None, Some(u)) => match u.next() {
                Some(b) => {
                    block = b?;
                    &block
                }
                None => break,
            },
            (None, None) => break,
        };
        // Records are read as they play (not listed first), and the pages
        // played leave the working set, or a stream as large as the PC's
        // memory squeezes out what the card's uploads need (cap14rep6).
        let mut dropped_to = data.as_ptr() as usize;
        for r in rec::iter_from(data, if packed || keep.passing() { 0 } else { 8 }) {
            let r = r?;
            let r = &r;
            let e = kind_counts
                .entry((r.table, if r.table == rec::T_EVENT { r.slot } else { 0 }))
                .or_default();
            e.0 += 1;
            e.1 += r.payload.len() as u64 + 4 + rec::HEADER as u64;
            count += 1;
            progress(r.seq);
            let at = r.payload.as_ptr() as usize;
            if at >= dropped_to + (256 << 20) {
                drop_pages(dropped_to, at);
                dropped_to = at;
                memory_line(at - data.as_ptr() as usize);
            }
            keep.keep(r, &mut kept_bytes);
            if r.table == rec::T_EVENT {
                let mut rd = Rd::new(r.payload);
                match r.slot {
                    s if s == Ev::Device as u16 => {
                        let run: u64 = rd.v();
                        let version: u32 = rd.v();
                        let newer: u8 = rd.v();
                        tracing::info!(
                            s = started.elapsed().as_secs_f32(),
                            "replay: stage: the device is made"
                        );
                        let ours = make_device(version, newer != 0)?;
                        super::play_objects().set(run, ours);
                    }
                    s if s == Ev::Reserved as u16 => {
                        let (base, len): (u64, u64) = (rd.v(), rd.v());
                        let (kind, flags, protect, placed): (u32, u64, u32, u8) =
                            (rd.v(), rd.v(), rd.v(), rd.v());
                        crate::regions::reserved(
                            base as usize,
                            len as usize,
                            kind,
                            flags,
                            protect,
                            placed != 0,
                        );
                    }
                    s if s == Ev::Remapped as u16 => {
                        let (at, len): (u64, u64) = (rd.v(), rd.v());
                        crate::title_memory_remapped(at as usize, len as usize);
                    }
                    s if s == Ev::Block as u16 => {
                        let (at, len): (u64, u64) = (rd.v(), rd.v());
                        pending
                            .entry(r.thread)
                            .or_default()
                            .push_back((at as usize, len as usize));
                    }
                    s if s == Ev::Memory as u16 => {
                        let started = std::time::Instant::now();
                        let at: u64 = rd.v();
                        let len: u32 = rd.v();
                        let bytes = &rd.left()[..len as usize];
                        for (from, to) in outside_ours(at, bytes.len() as u64) {
                            let part = &bytes[(from - at) as usize..(to - at) as usize];
                            let p = commit(from as usize, part.len());
                            if !p.is_null() {
                                // SAFETY: committed above, at the run's address.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(part.as_ptr(), p, part.len())
                                };
                            }
                            translate_records(from, part.len() as u64);
                        }
                        memory_bytes += u64::from(len);
                        frame_cpu_add(|c| {
                            c.memory += started.elapsed();
                            c.memory_bytes += u64::from(len);
                        });
                    }
                    s if s == Ev::Journal as u16 => {
                        // Each journaled read is a record wherever it lies
                        // (tables in the title's transient pages too).
                        for (at, len) in super::side::play_journal(&mut rd) {
                            if len >= 12 {
                                translate_record_at(at);
                            }
                        }
                    }
                    s if s == Ev::Side as u16 => {
                        let started = std::time::Instant::now();
                        let blocks = pending.remove(&r.thread).unwrap_or_default();
                        let (payload, buffers) =
                            (Raw::of(r.payload), Raw(&raw mut side_buffers as usize));
                        let (result, left) = threads.run(r.thread, move || {
                            BLOCKS.with(|b| *b.borrow_mut() = blocks);
                            // SAFETY: the player waits for this job; the
                            // payload and the buffers outlive it.
                            let mut rd = Rd::new(unsafe { payload.slice() });
                            let result = super::side::play(&mut rd, unsafe {
                                &mut *(buffers.0 as *mut super::side::Buffers)
                            });
                            (
                                result,
                                BLOCKS.with(|b| std::mem::take(&mut *b.borrow_mut())).len(),
                            )
                        });
                        if let Err(why) = result {
                            report(|rep| {
                                let e = rep.failed.entry((r.table, r.slot)).or_insert((0, why));
                                e.0 += 1;
                            });
                        }
                        report(|rep| rep.blocks_left += left as u64);
                        frame_cpu_add(|c| c.side += started.elapsed());
                    }
                    s if s == Ev::Fence as u16 && options.trim => {
                        let (run, value): (u64, u64) = (rd.v(), rd.v());
                        fences.push((run, value));
                    }
                    s if s == Ev::WindowEnd as u16 && options.trim => {
                        let index: u32 = rd.v();
                        if index == options.window {
                            break 'play;
                        }
                    }
                    s if s == Ev::Window as u16 && options.trim => {
                        let frame: u64 = rd.v();
                        let index: u32 = if rd.left().len() >= 4 { rd.v() } else { 0 };
                        if index != options.window {
                            fences.clear();
                            continue;
                        }
                        for (run, value) in fences.drain(..) {
                            match super::object(run) {
                                Some(f) if !f.is_null() => crate::fence::set(f, value),
                                _ => note("a fence of the window the player has not made"),
                            }
                        }
                        FRAMES.store(frame, Ordering::Relaxed);
                        super::bench::at_frame(frame);
                        let pack = super::card::Pack::open(&dir.join(super::pack_name(index)))?;
                        // The seed's reads are hashed as they go, for the
                        // verify check after it (no second read of the pack).
                        let pack = super::card::Hashing::new(&pack);
                        stage(Stage::Seed);
                        let tally = super::card::seed_counted(&pack)?;
                        tracing::info!(frame, tally = %tally.line(), s = started.elapsed().as_secs_f32(), "replay: the window opens (trimmed play)");
                        if super::verify::on() {
                            super::verify::after_seed(&pack);
                        }
                        stage(Stage::Window);
                    }
                    s if s == Ev::End as u16 => break 'play,
                    _ => {}
                }
                continue;
            }
            if skip.skipped(r) {
                // A submission before the window sends none of the title's
                // lists, but the layer's own copies queued ahead of it (the
                // fed heap's, streamed levels') go to the card with an
                // empty one and are retired: left queued, they filled the
                // card's shared memory (cap14rep8c).
                if skip.submits(r) {
                    threads.run(r.thread, || {
                        if let Some(host) = crate::host::host() {
                            host.execute(&[]);
                        }
                    });
                }
                continue;
            }
            if super::probe::skip(r) {
                continue;
            }
            // References: the title also counts them in its inlined code (the
            // object header's count), which no record carries, so the player's
            // counts are not the run's. Objects are kept to the end instead: a
            // release played early would free what a later call still names.
            // A release that left the run's object with no reference (its
            // count read from the object itself, the title's inlined counts
            // in it) ends the player's object too: kept to the end, a run
            // that streams a city outgrows the card (cap14rep4).
            if r.slot == 2
                && r.payload.len() >= 12
                && u32::from_le_bytes(r.payload[8..12].try_into().unwrap_or_default()) == 0
            {
                let run = u64::from_le_bytes(r.payload[..8].try_into().unwrap_or_default());
                if let Some(this) = super::object(run).filter(|t| !t.is_null()) {
                    let this = this as usize;
                    threads.run(r.thread, move || {
                        let this = this as This;
                        // SAFETY: the player's object, made by a played creation;
                        // its table's slot 2 is IUnknown::Release.
                        let f: extern "system" fn(This) -> u32 =
                            unsafe { std::mem::transmute(method(this, 2)) };
                        f(this);
                    });
                    super::play_objects().forget(run);
                    report(|rep| {
                        *rep.notes
                            .entry("objects released where the run's last reference went")
                            .or_default() += 1
                    });
                }
                continue;
            }
            if r.slot == 1 || r.slot == 2 {
                report(|rep| {
                    *rep.notes
                        .entry("references not played (objects kept)")
                        .or_default() += 1
                });
                continue;
            }
            calls += 1;
            *PLAYING.lock().unwrap_or_else(|e| e.into_inner()) = (r.seq, r.table, r.slot);
            let blocks = pending.remove(&r.thread).unwrap_or_default();
            let (payload, table, slot) = (Raw::of(r.payload), r.table, r.slot);
            let started = std::time::Instant::now();
            // On the thread that stands for the run's: the layer keeps
            // state per thread (a fill's note for its bind, a thread's
            // target views, its zones).
            let (result, left) = threads.run(r.thread, move || {
                BLOCKS.with(|b| *b.borrow_mut() = blocks);
                // SAFETY: the player waits for this job; the payload outlives it.
                let mut rd = Rd::new(unsafe { payload.slice() });
                let result = super::methods::play(table, slot, &mut rd);
                (
                    result,
                    BLOCKS.with(|b| std::mem::take(&mut *b.borrow_mut())).len(),
                )
            });
            let took = started.elapsed();
            frame_cpu_add(|c| {
                c.calls += took;
                c.count += 1;
                if took > c.longest {
                    c.longest = took;
                    c.longest_name = method_name(table, slot);
                }
            });
            if let Err(why) = result {
                report(|rep| {
                    let e = rep.failed.entry((r.table, r.slot)).or_insert((0, why));
                    e.0 += 1;
                });
            }
            if left != 0 {
                report(|rep| rep.blocks_left += left as u64);
            }
            if options.last_frame != 0 && FRAMES.load(Ordering::Relaxed) >= options.last_frame {
                if keep.window_played() {
                    if loop_bytes.is_empty() {
                        loop_bytes = std::mem::take(&mut kept_bytes);
                    }
                    continue 'play;
                }
                break 'play;
            }
        }
    }
    let mut out = REPORT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .unwrap_or_default();
    out.records = count;
    out.calls = calls;
    out.frames = FRAMES.load(Ordering::Relaxed);
    out.memory_bytes = memory_bytes;
    out.kinds = kind_counts
        .into_iter()
        .map(|((t, slot), v)| {
            (
                if t == rec::T_EVENT {
                    format!("event {slot}")
                } else {
                    format!("table {t}")
                },
                v,
            )
        })
        .collect();
    out.seconds = started.elapsed().as_secs_f64();
    if COMMITTED_ON_TOUCH.load(Ordering::Relaxed) > 0 {
        out.notes.insert(
            "title memory pages committed on first touch",
            COMMITTED_ON_TOUCH.load(Ordering::Relaxed),
        );
    }
    Ok(out)
}

/// A loop of frames `[first, last_frame)` ([`Options::loops`]).
struct Loop {
    first: u64,
    end: u64,
    loops: u32,
    /// Passes played after the first.
    passes: u32,
    /// Keeping the window's records (the first pass).
    keeping: bool,
    /// The first pass is over: the kept records play.
    replaying: bool,
    /// The fences' values (the player's) as the window began.
    fences: Vec<(u64, u64)>,
}

impl Loop {
    fn new(options: &Options) -> Loop {
        let on = options.loops > 0 && options.last_frame > options.first;
        if options.loops > 0 && !on {
            tracing::warn!(
                first = options.first,
                last = options.last_frame,
                "replay: a loop needs `--frames a:b`; played once"
            );
        }
        Loop {
            first: options.first,
            end: options.last_frame,
            loops: if on { options.loops } else { 0 },
            passes: 0,
            keeping: false,
            replaying: false,
            fences: Vec::new(),
        }
    }

    fn passing(&self) -> bool {
        self.replaying
    }

    /// Before a record of the first pass is played: the window's records are
    /// kept (as the stream had them), from the first frame's first record.
    fn keep(&mut self, r: &rec::Record<'_>, out: &mut Vec<u8>) {
        if self.loops == 0 || self.replaying {
            return;
        }
        if !self.keeping {
            if FRAMES.load(Ordering::Relaxed) < self.first {
                return;
            }
            self.keeping = true;
            self.fences = FENCES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .map(|&ours| (ours, crate::fence::value(ours as This)))
                .collect();
            super::bench::window_begins();
            tracing::info!(
                first = self.first,
                end = self.end,
                loops = self.loops,
                fences = self.fences.len(),
                "replay: the loop's frames are kept as they play"
            );
        }
        let len = (rec::HEADER + r.payload.len()) as u32;
        out.reserve(4 + len as usize);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&r.seq.to_le_bytes());
        out.extend_from_slice(&r.thread.to_le_bytes());
        out.push(r.table);
        out.extend_from_slice(&r.slot.to_le_bytes());
        out.extend_from_slice(r.payload);
    }

    /// The last frame of a pass was presented: whether another pass plays.
    fn window_played(&mut self) -> bool {
        if self.loops == 0 || (!self.keeping && !self.replaying) {
            return false;
        }
        self.keeping = false;
        self.replaying = self.passes < self.loops;
        self.replaying
    }

    /// The next pass begins: the card drained, the fences put back, the
    /// frame count at the window's first. False once every pass played.
    fn pass_begins(&mut self) -> bool {
        if self.passes >= self.loops {
            self.replaying = false;
            return false;
        }
        self.passes += 1;
        let started = std::time::Instant::now();
        if let Some(host) = crate::host::host() {
            host.replay_drain();
        }
        for &(ours, value) in &self.fences {
            crate::fence::set(ours as This, value);
        }
        FRAMES.store(self.first, Ordering::Relaxed);
        super::bench::pass_begins(self.first, self.passes);
        tracing::info!(
            pass = self.passes,
            of = self.loops,
            ms = format_args!("{:.1}", started.elapsed().as_secs_f64() * 1e3),
            "replay: the loop plays its frames again"
        );
        true
    }
}

/// Threads that decompress a packed stream ahead of the player.
const UNPACK_THREADS: usize = 3;

/// [`trim_plan`] over a packed stream: one pass that keeps the records it
/// reads.
fn trim_plan_packed(path: &std::path::Path, index: u32) -> anyhow::Result<Skip> {
    let mut kept = Vec::new();
    for block in super::pack::Unpacker::open(path, UNPACK_THREADS, false)? {
        let block = block?;
        let mut records = Vec::new();
        rec::records_from(&block, 0, &mut records)?;
        for r in records.iter().filter(|r| trim_reads(r)) {
            kept.push((r.seq, r.thread, r.table, r.slot, r.payload.to_vec()));
        }
    }
    let records: Vec<rec::Record<'_>> = kept
        .iter()
        .map(|(seq, thread, table, slot, payload)| rec::Record {
            seq: *seq,
            thread: *thread,
            table: *table,
            slot: *slot,
            payload,
        })
        .collect();
    trim_plan(records.into_iter().map(Ok), index)
}

/// The records [`trim_plan`] looks at.
fn trim_reads(r: &rec::Record<'_>) -> bool {
    (r.table == rec::T_EVENT && (r.slot == Ev::Window as u16 || r.slot == Ev::WindowEnd as u16))
        || matches!(
            (r.table, r.slot),
            (rec::T_QUEUE, 10 | 33)
                | (rec::T_NEWER_QUEUE, 10 | 35)
                | (rec::T_LIST, 10 | 137)
                | (rec::T_NEWER_LIST, 10 | 139)
        )
}

/// Makes the player's device as the run's was made.
fn make_device(version: u32, newer: bool) -> anyhow::Result<This> {
    let params = [version, 0, 0, 0, 0, 0, 0, 0];
    let iid = crate::device::creation_iid(newer);
    let mut out: This = std::ptr::null();
    let hr = crate::device::create(std::ptr::null(), params.as_ptr(), &iid, &mut out);
    anyhow::ensure!(
        hr == 0 && !out.is_null(),
        "replay: the device could not be made ({hr:#x})"
    );
    Ok(out)
}

/// What a trimmed play leaves out before the window.
#[derive(Default)]
struct Skip {
    /// The window's first record (seq); 0: nothing is left out.
    window: u64,
    /// Lists the window submits: from this record (seq) on, each plays.
    lists: HashMap<u64, u64>,
    /// Lists whose first close before the window has played: a list is made
    /// open, so its first close plays (on no work) and leaves it closed, as
    /// the window's first reset of it needs.
    closed: std::collections::HashSet<u64>,
}

impl Skip {
    /// A title submission before the window (left out, [`Skip::skipped`]).
    fn submits(&self, r: &rec::Record<'_>) -> bool {
        r.seq < self.window
            && matches!(
                (r.table, r.slot),
                (rec::T_QUEUE, 10 | 33) | (rec::T_NEWER_QUEUE, 10 | 35)
            )
    }

    fn skipped(&mut self, r: &rec::Record<'_>) -> bool {
        if r.seq >= self.window {
            return false;
        }
        match r.table {
            rec::T_LIST | rec::T_NEWER_LIST => {
                let this = u64::from_le_bytes(r.payload[..8].try_into().unwrap_or_default());
                let skipped = self.lists.get(&this).is_none_or(|&from| r.seq < from);
                if r.slot == 9 {
                    // Played or not, the list is closed from here.
                    return !self.closed.insert(this) && skipped;
                }
                skipped
            }
            // Presents play: the layer retires its own work (the uploads
            // of streamed levels and the fed heap) frame by frame, and
            // without frames before the window its upload memory filled the
            // card's budget (cap14rep7: layer frame 0, 15.4 GB shared).
            rec::T_QUEUE => r.slot != 30,
            rec::T_NEWER_QUEUE => r.slot != 32,
            rec::T_ALLOCATOR => true,
            rec::T_FENCE => r.slot == 10,
            _ => false,
        }
    }
}

/// The window's start, and the lists it submits from their last reset
/// before it: one pass over the records, ending at the window's end.
fn trim_plan<'a>(
    records: impl IntoIterator<Item = anyhow::Result<rec::Record<'a>>>,
    index: u32,
) -> anyhow::Result<Skip> {
    let started = std::time::Instant::now();
    let mut last_reset: HashMap<u64, u64> = HashMap::new();
    let mut window = None;
    let mut submitted = std::collections::HashSet::new();
    for r in records {
        let r = r?;
        if r.seq % 65536 == 0 {
            progress(r.seq);
        }
        if r.table == rec::T_EVENT && window.is_none() && r.slot == Ev::Window as u16 {
            let at = if r.payload.len() >= 12 {
                u32::from_le_bytes(r.payload[8..12].try_into().unwrap_or_default())
            } else {
                0
            };
            if at == index {
                window = Some(r.seq);
            }
            continue;
        }
        match window {
            None => {
                if matches!(
                    (r.table, r.slot),
                    (rec::T_LIST, 10 | 137) | (rec::T_NEWER_LIST, 10 | 139)
                ) {
                    let this = u64::from_le_bytes(r.payload[..8].try_into().unwrap_or_default());
                    last_reset.insert(this, r.seq);
                }
            }
            Some(_) => {
                if r.table == rec::T_EVENT
                    && r.slot == Ev::WindowEnd as u16
                    && r.payload.get(..4).is_some_and(|p| p == index.to_le_bytes())
                {
                    break;
                }
                if matches!(
                    (r.table, r.slot),
                    (rec::T_QUEUE, 10 | 33) | (rec::T_NEWER_QUEUE, 10 | 35)
                ) {
                    let mut rd = Rd::new(r.payload);
                    let _queue = rd.p();
                    let _count: u32 = rd.v();
                    let (p, n) = rd.bytes();
                    for k in 0..n / 8 {
                        // SAFETY: inside the copy.
                        submitted.insert(unsafe { p.add(k * 8).cast::<u64>().read_unaligned() });
                    }
                }
            }
        }
    }
    let window = window.ok_or_else(|| {
        anyhow::anyhow!(
            "replay: this capture has no window {index} (LARP_REPLAY_WINDOW); play it whole"
        )
    })?;
    let lists = last_reset
        .into_iter()
        .filter(|(this, _)| submitted.contains(this))
        .collect();
    tracing::info!(
        window,
        ms = started.elapsed().as_millis() as u64,
        "replay: stage: the trim plan is made"
    );
    Ok(Skip {
        window,
        lists,
        closed: Default::default(),
    })
}

/// The capture's stream mapped read-only (tens of GB: never read whole into
/// memory).
/// A line with the card's and the PC's memory, `read` bytes into the stream.
fn memory_line(read: usize) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some([own, shared]) = host.video_memory_groups() else {
        return;
    };
    tracing::info!(
        stream_mb = read >> 20,
        layer_frame = crate::queue::presented(),
        own_used_mb = own[1] >> 20,
        own_budget_mb = own[0] >> 20,
        shared_used_mb = shared[1] >> 20,
        shared_budget_mb = shared[0] >> 20,
        retired_waiting = crate::host::retired_waiting(),
        objects = super::play_objects().len(),
        "replay: memory"
    );
}

/// Takes the pages of `from..to` (a mapped, read-only view) out of the
/// working set: they stay in the file's cache, to be read again if touched.
fn drop_pages(from: usize, to: usize) {
    const PAGE: usize = 4096;
    let (from, to) = (from.next_multiple_of(PAGE), to & !(PAGE - 1));
    if to > from {
        // SAFETY: within a view we hold; unlocking pages never locked only
        // trims them from the working set (it then fails with
        // ERROR_NOT_LOCKED, which is what is wanted).
        unsafe {
            windows_sys::Win32::System::Memory::VirtualUnlock(from as *const _, to - from);
        }
    }
}

struct Mapped {
    view: *const u8,
    len: usize,
    _file: std::fs::File,
}

impl Mapped {
    fn open(path: &std::path::Path) -> anyhow::Result<Mapped> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY,
        };
        let file = std::fs::File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())?;
        anyhow::ensure!(len > 0, "{}: empty", path.display());
        // SAFETY: a mapping of a file we hold open, read-only.
        let view = unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            anyhow::ensure!(!mapping.is_null(), "{}: no file mapping", path.display());
            let view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
            windows_sys::Win32::Foundation::CloseHandle(mapping);
            view.Value.cast::<u8>().cast_const()
        };
        anyhow::ensure!(!view.is_null(), "{}: not mapped", path.display());
        Ok(Mapped {
            view,
            len,
            _file: file,
        })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the whole file, mapped while `self` lives.
        unsafe { std::slice::from_raw_parts(self.view, self.len) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: the view `open` mapped.
        unsafe {
            windows_sys::Win32::System::Memory::UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.view.cast_mut().cast(),
                },
            )
        };
    }
}

/// Title memory the run had committed is reserved here but committed only
/// where the stream writes it; a call that touches other pages of it (a
/// view written into the title's descriptor memory, a read of a zeroed
/// page) commits them on the spot, as the run's memory had them (zeroed).
fn commit_on_touch() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_POINTERS,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc,
        VirtualQuery,
    };
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes a live record.
        let record = unsafe { &*(*info).ExceptionRecord };
        if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || record.NumberParameters < 2
        {
            return CONTINUE_SEARCH;
        }
        let at = record.ExceptionInformation[1];
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe {
            VirtualQuery(
                at as *const _,
                &mut m,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        } == 0
            || m.State != MEM_RESERVE
        {
            // SAFETY: the system's live context record.
            let rip = unsafe { (*(*info).ContextRecord).Rip };
            fault_report(at, rip as usize);
            return CONTINUE_SEARCH;
        }
        let page = at & !0xfff;
        // SAFETY: committing a page of a reservation the player made.
        if unsafe { VirtualAlloc(page as *const _, 0x1000, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
            return CONTINUE_SEARCH;
        }
        COMMITTED_ON_TOUCH.fetch_add(1, Ordering::Relaxed);
        CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that only commits reserved pages.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(handler));
    });
}

static COMMITTED_ON_TOUCH: AtomicU64 = AtomicU64::new(0);

/// The record being played: (seq, table, slot), for a fault's report.
static PLAYING: Mutex<(u64, u8, u16)> = Mutex::new((0, 0, 0));

/// The stage the player is in ([`Stage`]), and a count that moves while
/// it works (record seq, keys read or checked), for [`watch_progress`].
static STAGE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static PROGRESS: AtomicU64 = AtomicU64::new(0);

/// Where a play is, for its progress lines.
#[derive(Clone, Copy)]
pub(crate) enum Stage {
    Start = 0,
    TrimPlan = 1,
    Device = 2,
    BeforeWindow = 3,
    Seed = 4,
    VerifySeed = 5,
    Window = 6,
}

const STAGE_NAMES: [&str; 7] = [
    "start",
    "trim plan",
    "device",
    "before the window",
    "seed",
    "verify seed",
    "window",
];

pub(crate) fn stage(s: Stage) {
    STAGE.store(s as u8, Ordering::Relaxed);
    PROGRESS.store(0, Ordering::Relaxed);
    tracing::info!(
        stage = STAGE_NAMES[s as usize],
        s = since_start(),
        "replay: stage"
    );
}

/// The stage's work moved on (`at` grows while it works).
pub(crate) fn progress(at: u64) {
    PROGRESS.store(at, Ordering::Relaxed);
}

fn since_start() -> f32 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs_f32()
}

/// A thread that says every 30 s which stage the player is in and how far
/// it is; when nothing moved for that long, a warning naming the stage
/// and (playing) the call it stands in.
fn watch_progress() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = since_start();
        let _ = std::thread::Builder::new()
            .name("replay-progress".into())
            .spawn(|| {
                let mut last = (u8::MAX, u64::MAX, u64::MAX);
                let mut still = 0u64;
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(30));
                    let now = (
                        STAGE.load(Ordering::Relaxed),
                        PROGRESS.load(Ordering::Relaxed),
                        FRAMES.load(Ordering::Relaxed),
                    );
                    let (seq, table, slot) = PLAYING.try_lock().map_or((0, 0, 0), |p| *p);
                    let stage = STAGE_NAMES[usize::from(now.0).min(STAGE_NAMES.len() - 1)];
                    if now == last {
                        still += 30;
                        tracing::warn!(
                            stage,
                            at = now.1,
                            frame = now.2,
                            call_seq = seq,
                            call = method_name(table, slot),
                            still_s = still,
                            s = since_start(),
                            "replay: progress: nothing moved"
                        );
                    } else {
                        still = 0;
                        tracing::info!(
                            stage,
                            at = now.1,
                            frame = now.2,
                            call = method_name(table, slot),
                            s = since_start(),
                            "replay: progress"
                        );
                    }
                    last = now;
                }
            });
    });
}

/// A fault the player cannot handle: which record was playing and the
/// stack as offsets in this module (symbolised offline with its PDB).
fn fault_report(at: usize, rip: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    let base = module_base();
    let (seq, table, slot) = PLAYING.try_lock().map_or((0, 0, 0), |p| *p);
    let mut frames = [std::ptr::null_mut(); 48];
    // SAFETY: room for 48 frames.
    let n = unsafe { RtlCaptureStackBackTrace(0, 48, frames.as_mut_ptr(), std::ptr::null_mut()) }
        as usize;
    let offsets: Vec<String> = std::iter::once(rip)
        .chain(frames[..n].iter().map(|&f| f as usize))
        .map(|f| {
            if f >= base && f - base < 0x1000_0000 {
                format!("+{:#x}", f - base)
            } else {
                format!("{f:#x}")
            }
        })
        .collect();
    eprintln!(
        "replay: fault reading/writing {at:#x} while playing record seq {seq} ({}); stack (larp_engine offsets): {}",
        name(table, slot),
        offsets.join(" ")
    );
    tracing::error!(at = format_args!("{at:#x}"), seq, record = %name(table, slot), stack = %offsets.join(" "), "replay: fault");
}

fn module_base() -> usize {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    // SAFETY: an address inside this module.
    unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            module_base as *const u16,
            &mut module,
        )
    };
    module as usize
}

/// Memory whose bytes are the player's own, never the run's: render target
/// and depth view heaps, whose records hold object addresses.
static OURS: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());

pub(crate) fn ours_alone(start: u64, len: u64) {
    OURS.lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(start, len);
}

/// The parts of `[at, at + len)` outside [`OURS`].
fn outside_ours(at: u64, len: u64) -> Vec<(u64, u64)> {
    let ours = OURS.lock().unwrap_or_else(|e| e.into_inner());
    let end = at + len;
    let mut out = Vec::new();
    let mut p = at;
    let first = ours.range(..=at).next_back().map_or(at, |(&s, _)| s);
    for (&s, &l) in ours.range(first..end) {
        let e = s + l;
        if e <= p {
            continue;
        }
        if s > p {
            out.push((p, s.min(end)));
        }
        p = p.max(e);
        if p >= end {
            break;
        }
    }
    if p < end {
        out.push((p, end));
    }
    if out.len() != 1 || out[0] != (at, end) {
        note("run bytes over a render target/depth view heap kept the player's");
    }
    out
}

/// Before the player runs (and before the device exists): the run's
/// console, card budget and `LARP_*` switches from the capture's first
/// record, each switch unless this process already sets it (an arm's own
/// choice wins). The switches applied, for the log.
pub fn apply_run_settings(dir: &std::path::Path) -> anyhow::Result<Vec<String>> {
    use std::io::Read;
    let path = super::pack::stream_path(dir);
    let head = if super::pack::is_packed(&path) {
        let first = super::pack::Unpacker::open(&path, 1, false)?
            .next()
            .transpose()?
            .map(|b| b.to_vec())
            .unwrap_or_default();
        [rec::MAGIC.as_slice(), &first].concat()
    } else {
        let mut head = vec![0u8; 1 << 20];
        let n = std::fs::File::open(&path)?.read(&mut head)?;
        head.truncate(n);
        head
    };
    anyhow::ensure!(
        head.len() >= 8 && &head[..8] == rec::MAGIC,
        "not a replay capture stream"
    );
    let len = u32::from_le_bytes(head[8..12].try_into()?) as usize;
    let body = head
        .get(12..12 + len)
        .ok_or_else(|| anyhow::anyhow!("first record cut short"))?;
    anyhow::ensure!(
        body[12] == rec::T_EVENT && u16::from_le_bytes([body[13], body[14]]) == Ev::Meta as u16,
        "the first record is not the capture's facts"
    );
    let text = String::from_utf8_lossy(&body[rec::HEADER..]).into_owned();
    let mut applied = Vec::new();
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        match k {
            "console" => crate::console::set(if v == "1" {
                crate::console::Console::SeriesS
            } else {
                crate::console::Console::SeriesX
            }),
            "card_budget" => crate::cardmem::ask(v.parse::<u64>().ok().filter(|&b| b != 0)),
            _ => {
                if let Some(var) = k.strip_prefix("env.")
                    && std::env::var_os(var).is_none()
                {
                    // SAFETY: before the player's threads exist (the runner
                    // calls this first).
                    unsafe { std::env::set_var(var, v) };
                    applied.push(format!("{var}={v}"));
                }
            }
        }
    }
    Ok(applied)
}

/// The tag every view record starts with (`crate::descriptor`).
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// Descriptor records: the run's (entry, generation) → the player's, where
/// the player's table gave a view another entry than the run's (entries are
/// handed out in the order views are first seen, across the title's
/// threads, and freed with resources the player keeps), and the descriptor
/// heaps' ranges, whose run bytes are translated by it.
#[derive(Default)]
struct Records {
    entries: HashMap<(u32, u32), (u32, u32)>,
    heaps: BTreeMap<u64, (u64, u64)>,
}

static RECORDS: Mutex<Option<Records>> = Mutex::new(None);

pub(crate) fn record_made(run: [u32; 3], ours: [u32; 3]) {
    if run[0] != VIEW_TAG || ours[0] != VIEW_TAG || run == ours {
        return;
    }
    note("a view's record names another entry than the run's (translated)");
    RECORDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .entries
        .insert((run[1], run[2]), (ours[1], ours[2]));
}

pub(crate) fn record_heap(start: u64, len: u64, stride: u64) {
    RECORDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .heaps
        .insert(start, (len, stride));
}

/// The run's bytes just written at `[at, at + len)`: records there name
/// the player's entries. Records lie in descriptor heaps and wherever the
/// title copies them (its transient pages' tables), on 16 bytes: every
/// 16-byte place that starts with the view tag and names an entry the
/// player numbered otherwise is translated.
pub(crate) fn translate_records(at: u64, len: u64) {
    let guard = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(r) = guard.as_ref() else { return };
    if r.entries.is_empty() {
        return;
    }
    let mut slot = at.div_ceil(16) * 16;
    while slot + 12 <= at + len {
        // SAFETY: inside bytes just written.
        let w = unsafe { (slot as *mut [u32; 3]).read_unaligned() };
        if w[0] == VIEW_TAG
            && let Some(&(i, g)) = r.entries.get(&(w[1], w[2]))
        {
            // SAFETY: as above.
            unsafe { (slot as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, g]) };
        }
        slot += 16;
    }
}

/// A pointer handed to a job the player waits for.
#[derive(Clone, Copy)]
struct Raw(usize);

#[derive(Clone, Copy)]
struct RawSlice(usize, usize);

impl Raw {
    fn of(s: &[u8]) -> RawSlice {
        RawSlice(s.as_ptr() as usize, s.len())
    }
}

impl RawSlice {
    /// # Safety
    /// The slice it was made of is still alive.
    unsafe fn slice<'a>(self) -> &'a [u8] {
        // SAFETY: the caller's.
        unsafe { std::slice::from_raw_parts(self.0 as *const u8, self.1) }
    }
}

/// One thread of the player's for each thread of the run: a call plays on
/// its run thread's, one at a time, in the stream's order (the player waits
/// for each). The hand-over spins a little before either side sleeps: a
/// frame is hundreds of calls, and two sleeps and wakes a call cost
/// milliseconds a frame.
#[derive(Default)]
struct RunThreads {
    map: HashMap<u32, std::sync::Arc<Hand>>,
}

type Job = Box<dyn FnOnce() + Send>;

/// One run thread's hand-over.
struct Hand {
    job: Mutex<Option<Job>>,
    posted: std::sync::atomic::AtomicBool,
    done: std::sync::atomic::AtomicBool,
    quit: std::sync::atomic::AtomicBool,
    worker: std::sync::OnceLock<std::thread::Thread>,
    player: std::thread::Thread,
}

/// How long a side spins for the other before it sleeps.
const SPIN: std::time::Duration = std::time::Duration::from_micros(50);

/// Waits for `flag` (and lowers it): spins for [`SPIN`], then sleeps until
/// woken (`unpark`), looking again at least every millisecond.
fn wait_for(flag: &std::sync::atomic::AtomicBool) {
    let mut started: Option<std::time::Instant> = None;
    let mut n = 0u32;
    while !flag.swap(false, Ordering::Acquire) {
        n = n.wrapping_add(1);
        if n % 64 != 0 {
            std::hint::spin_loop();
            continue;
        }
        let since = *started.get_or_insert_with(std::time::Instant::now);
        if since.elapsed() < SPIN {
            std::hint::spin_loop();
        } else {
            std::thread::park_timeout(std::time::Duration::from_millis(1));
        }
    }
}

impl RunThreads {
    fn run<R: Send + 'static>(
        &mut self,
        thread: u32,
        job: impl FnOnce() -> R + Send + 'static,
    ) -> R {
        let hand = self
            .map
            .entry(thread)
            .or_insert_with(|| {
                let hand = std::sync::Arc::new(Hand {
                    job: Mutex::new(None),
                    posted: std::sync::atomic::AtomicBool::new(false),
                    done: std::sync::atomic::AtomicBool::new(false),
                    quit: std::sync::atomic::AtomicBool::new(false),
                    worker: std::sync::OnceLock::new(),
                    player: std::thread::current(),
                });
                let theirs = hand.clone();
                let worker = std::thread::Builder::new()
                    .name(format!("replay-run-{thread}"))
                    .spawn(move || {
                        loop {
                            wait_for(&theirs.posted);
                            if theirs.quit.load(Ordering::Acquire) {
                                break;
                            }
                            let job = theirs.job.lock().unwrap_or_else(|e| e.into_inner()).take();
                            // A call that panics leaves no result: the
                            // player says so instead of waiting for good.
                            if let Some(job) = job {
                                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                            }
                            theirs.done.store(true, Ordering::Release);
                            theirs.player.unpark();
                        }
                    })
                    .expect("replay: a run thread could not be made");
                let _ = hand.worker.set(worker.thread().clone());
                hand
            })
            .clone();
        let out = std::sync::Arc::new(Mutex::new(None));
        let put = out.clone();
        *hand.job.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(move || {
            let r = job();
            *put.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        }));
        hand.posted.store(true, Ordering::Release);
        if let Some(w) = hand.worker.get() {
            w.unpark();
        }
        wait_for(&hand.done);
        out.lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .expect("replay: a call gave nothing back")
    }
}

impl Drop for RunThreads {
    fn drop(&mut self) {
        for hand in self.map.values() {
            hand.quit.store(true, Ordering::Release);
            hand.posted.store(true, Ordering::Release);
            if let Some(w) = hand.worker.get() {
                w.unpark();
            }
        }
    }
}

/// The record at `at` (a descriptor slot read in the run) names the
/// player's entry.
fn translate_record_at(at: u64) {
    let guard = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(r) = guard.as_ref() else { return };
    // SAFETY: a slot the run read, written back just now.
    let w = unsafe { (at as *mut [u32; 3]).read_unaligned() };
    if w[0] == VIEW_TAG
        && let Some(&(i, g)) = r.entries.get(&(w[1], w[2]))
    {
        // SAFETY: as above.
        unsafe { (at as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, g]) };
    }
}

#[cfg(test)]
mod skip_tests {
    use super::*;

    fn list(seq: u64, slot: u16, this: u64) -> (u64, u16, Vec<u8>) {
        (seq, slot, this.to_le_bytes().to_vec())
    }

    #[test]
    fn a_trimmed_play_closes_each_list_it_made_once_before_the_window() {
        let mut skip = Skip {
            window: 100,
            lists: HashMap::from([(0xb, 50)]),
            closed: Default::default(),
        };
        let plays = |skip: &mut Skip, (seq, slot, payload): (u64, u16, Vec<u8>)| {
            !skip.skipped(&rec::Record {
                seq,
                thread: 0,
                table: rec::T_LIST,
                slot,
                payload: &payload,
            })
        };
        // List a: made open, recorded, closed, reset and closed again, all before the window.
        assert!(
            !plays(&mut skip, list(1, 50, 0xa)),
            "work before the window is left out"
        );
        assert!(plays(&mut skip, list(2, 9, 0xa)), "its first close plays");
        assert!(!plays(&mut skip, list(3, 10, 0xa)));
        assert!(
            !plays(&mut skip, list(4, 9, 0xa)),
            "a later close stays out, after its reset left out"
        );
        // List b: the window submits it from its reset at 50.
        assert!(plays(&mut skip, list(10, 9, 0xb)), "its first close plays");
        assert!(plays(&mut skip, list(50, 10, 0xb)));
        assert!(plays(&mut skip, list(51, 50, 0xb)));
        assert!(
            plays(&mut skip, list(60, 9, 0xb)),
            "a close after the reset it plays from plays"
        );
        let queue = |skip: &mut Skip, table: u8, slot: u16| {
            let payload = 0x9u64.to_le_bytes();
            !skip.skipped(&rec::Record {
                seq: 20,
                thread: 0,
                table,
                slot,
                payload: &payload,
            })
        };
        assert!(
            queue(&mut skip, rec::T_QUEUE, 30),
            "a present plays before the window"
        );
        assert!(
            queue(&mut skip, rec::T_NEWER_QUEUE, 32),
            "a present plays before the window"
        );
        assert!(!queue(&mut skip, rec::T_QUEUE, 10), "a submission does not");
        // In the window everything plays.
        assert!(plays(&mut skip, list(100, 10, 0xa)));
    }

    fn stream(records: &[(u64, u8, u16, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        for (seq, table, slot, payload) in records {
            out.extend_from_slice(&((rec::HEADER + payload.len()) as u32).to_le_bytes());
            out.extend_from_slice(&seq.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.push(*table);
            out.extend_from_slice(&slot.to_le_bytes());
            out.extend_from_slice(payload);
        }
        out
    }

    #[test]
    fn the_trim_plan_keeps_the_last_reset_before_the_window_of_each_list_it_submits() {
        let window = |frame: u64| {
            let mut p = frame.to_le_bytes().to_vec();
            p.extend_from_slice(&0u32.to_le_bytes());
            p
        };
        let submit = |lists: &[u64]| {
            let mut p = 7u64.to_le_bytes().to_vec();
            p.extend_from_slice(&(lists.len() as u32).to_le_bytes());
            p.push(1);
            p.extend_from_slice(&((lists.len() * 8) as u32).to_le_bytes());
            for l in lists {
                p.extend_from_slice(&l.to_le_bytes());
            }
            p
        };
        let records = stream(&[
            (1, rec::T_LIST, 10, 0xau64.to_le_bytes().to_vec()),
            (2, rec::T_LIST, 10, 0xbu64.to_le_bytes().to_vec()),
            (3, rec::T_LIST, 10, 0xau64.to_le_bytes().to_vec()),
            (4, rec::T_EVENT, Ev::Window as u16, window(100)),
            (5, rec::T_QUEUE, 10, submit(&[0xa])),
            (
                6,
                rec::T_EVENT,
                Ev::WindowEnd as u16,
                0u32.to_le_bytes().to_vec(),
            ),
            (7, rec::T_QUEUE, 10, submit(&[0xb])),
        ]);
        let plan = trim_plan(rec::iter_from(&records, 0), 0).unwrap();
        assert_eq!(plan.window, 4);
        assert_eq!(
            plan.lists,
            HashMap::from([(0xa, 3)]),
            "b is submitted only after the window ends"
        );
    }
}
