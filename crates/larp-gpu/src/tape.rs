//! Diagnostics in any build: the frame tape (`LARP_FRAME_TAPE=<folder>`).
//! For K consecutive frames, every host command the title records (draws,
//! dispatches, copies, clears, resolves, barriers, queries, value writes
//! and waits) and the layer's own work, each as one line: its kind, its
//! programs, its shape, the title memory it reads and writes (`r`, `w`:
//! spans that hold every byte it may touch; `u`: not even that is known),
//! its targets, a hash of its root arguments, hashes of its small reads
//! at submission, and card timestamps. Beside them each frame's
//! submissions, the title's fence waits and signals, and the pages the
//! CPU write journal (`crate::watch`) found written during the frame.
//!
//! Lines are gzipped JSON, one file per frame (`tape-<frame>.jsonl.gz`)
//! with `meta.json` beside them, in a folder of the capture's own under
//! the one named. The format is the one `handoffs/SCR-1641/DESIGN.md` §4
//! describes (`FORMAT`).
//!
//! When: `LARP_FRAME_TAPE_FRAMES=<first>:<count>` captures frames
//! `first` .. `first + count - 1` (frames are counted by presents); a file
//! named `arm` in the folder starts a capture at the next look (every
//! [`ARM_EVERY`] presents) of `LARP_FRAME_TAPE_COUNT` frames (default
//! [`DEFAULT_COUNT`]) or the number the file holds, and is removed. The
//! tape is turned on [`WARM_UP`] frames before the first captured one, so
//! that lists recorded across a present are whole.
//!
//! Timestamps: by default only each list's first command and its close
//! take one (the list line). `LARP_FRAME_TAPE_TS=1` brackets every command
//! with two; that serializes back to back work on the card (tiny
//! dispatches cost more than without), so it is its own switch.
//! Timestamps are nanoseconds on the CPU's performance counter clock,
//! through each host queue's clock calibration.
//!
//! Lines are built when a list's run has landed (or, for lists waited for
//! at once, at the list's reset) and go to a writer thread, which writes a
//! frame's file [`CLOSE_AFTER`] presents after the frame, sorted by
//! submission. Off, recording a command reads one flag ([`on`]), a list's
//! close, landing and reset read one flag of the list's.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, mpsc};

use crate::host::HostList;
use crate::render_graph::{Access, Span};

/// What `meta.json` names the format.
pub(crate) const FORMAT: &str = "larp-frame-tape v0";
/// Timestamps a list's heap holds: two per command for 8191 commands, and
/// the close's.
const STAMPS: u32 = 16_384;
/// Presents after a frame before its file is written: its lists have landed.
const CLOSE_AFTER: u64 = 30;
/// Frames recorded before the first captured one (not written).
const WARM_UP: u64 = 2;
/// Read spans up to this size are hashed at submission (`rh`).
const HASH_MAX: u64 = 64 << 10;
/// Presents between two looks for the `arm` file.
const ARM_EVERY: u64 = 30;
const DEFAULT_COUNT: u64 = 30;

/// Commands are recorded into the tape now.
static ON: AtomicBool = AtomicBool::new(false);
/// Every command takes its two timestamps (`LARP_FRAME_TAPE_TS=1`).
static TIMED: AtomicBool = AtomicBool::new(false);
/// The frame being built: presents so far.
static FRAME: AtomicU64 = AtomicU64::new(0);
/// The captured frames, first and last (0, 0: none).
static FIRST: AtomicU64 = AtomicU64::new(0);
static LAST: AtomicU64 = AtomicU64::new(0);
/// Numbers the title's submissions, waits and signals, in call order.
static SEQ: AtomicU64 = AtomicU64::new(1);
/// Timestamps no room was left for, lines lost after the capture ended.
static DROPPED: AtomicU64 = AtomicU64::new(0);
static LOST: AtomicU64 = AtomicU64::new(0);
/// Lines of the layer's own lists and of other modules, in arrival order.
static EXTRA: AtomicU64 = AtomicU64::new(0);

/// Whether commands are recorded into the tape now: the one check a
/// command makes when the tape is off.
#[inline(always)]
pub(crate) fn on() -> bool {
    ON.load(Relaxed)
}

/// Whether each command takes timestamps of its own.
#[inline(always)]
pub(crate) fn timed() -> bool {
    TIMED.load(Relaxed)
}

/// Whether commands are recorded now, each with its own timestamps: the
/// host's batching of dispatches is off then, so that a command's
/// timestamps bracket its own work.
#[inline(always)]
pub(crate) fn timed_now() -> bool {
    on() && timed()
}

/// The frame a submission made now belongs to.
pub(crate) fn frame() -> u64 {
    FRAME.load(Relaxed)
}

fn in_window(frame: u64) -> bool {
    let first = FIRST.load(Relaxed);
    first != 0 && (first..=LAST.load(Relaxed)).contains(&frame)
}

// ----------------------------------------------------------------------------
// Switches

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Config {
    dir: PathBuf,
    frames: Option<(u64, u64)>,
    count: u64,
    timed: bool,
    hashes: bool,
}

/// `<first>:<count>`, count at least 1.
pub(crate) fn parse_frames(text: &str) -> Option<(u64, u64)> {
    let (first, count) = text.trim().split_once(':')?;
    let first: u64 = first.trim().parse().ok()?;
    let count: u64 = count.trim().parse().ok()?;
    (count > 0).then_some((first, count))
}

fn read_config(var: impl Fn(&str) -> Option<String>) -> Option<Config> {
    let dir = var("LARP_FRAME_TAPE").filter(|d| !d.trim().is_empty() && d.trim() != "0")?;
    let frames = var("LARP_FRAME_TAPE_FRAMES").and_then(|f| {
        let parsed = parse_frames(&f);
        if parsed.is_none() {
            tracing::warn!("LARP_FRAME_TAPE_FRAMES: {f:?} is not <first>:<count>; only the arm file starts a capture");
        }
        parsed
    });
    let flag = |name: &str, default: bool| var(name).map_or(default, |v| !v.trim().is_empty() && v.trim() != "0");
    Some(Config {
        dir: PathBuf::from(dir.trim()),
        frames,
        count: var("LARP_FRAME_TAPE_COUNT").and_then(|c| c.trim().parse().ok()).filter(|&c| c > 0).unwrap_or(DEFAULT_COUNT),
        timed: flag("LARP_FRAME_TAPE_TS", false),
        hashes: flag("LARP_FRAME_TAPE_RH", true),
    })
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let c = read_config(|name| std::env::var(name).ok());
            if let Some(c) = &c {
                tracing::info!(dir = %c.dir.display(), frames = ?c.frames, timed = c.timed, "frame tape: armed by environment");
            }
            c
        })
        .as_ref()
}

// ----------------------------------------------------------------------------
// When: the capture's frames, present by present

/// A capture's frames: the present that turned the tape on, and the first
/// and last frames written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Window {
    pub(crate) first: u64,
    pub(crate) last: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// Turn the tape on for this window.
    Start(Window),
    /// The frame ended (its frame and dirty lines).
    Ended(u64),
    /// Turn the tape off: the last frame ended.
    Stop,
    /// Write the frame's file.
    Close(u64),
    /// The capture is over: meta.json.
    Finish,
}

/// The capture plan, told of each present.
#[derive(Debug, Default)]
pub(crate) struct Plan {
    window: Option<Window>,
    /// The environment's frames were captured (they are captured once).
    planned_done: bool,
}

impl Plan {
    /// Present `n` (frame `n - 1` ended, frame `n` begins); `planned`: the
    /// environment's frames, `arm`: an arm file asked for this many.
    pub(crate) fn present(&mut self, n: u64, planned: Option<(u64, u64)>, arm: Option<u64>) -> Vec<Step> {
        let mut steps = Vec::new();
        if let Some(w) = self.window {
            if (w.first..=w.last).contains(&(n - 1)) {
                steps.push(Step::Ended(n - 1));
            }
            if n == w.last + 1 {
                steps.push(Step::Stop);
            }
            for f in w.first..=w.last {
                if n == f + CLOSE_AFTER {
                    steps.push(Step::Close(f));
                }
            }
            if n == w.last + CLOSE_AFTER {
                steps.push(Step::Finish);
                self.window = None;
            }
            return steps;
        }
        let window = match (planned, arm) {
            (Some((first, count)), _) if !self.planned_done && n + WARM_UP >= first => {
                self.planned_done = true;
                let first = first.max(n + WARM_UP);
                Some(Window { first, last: first + count - 1 })
            }
            (_, Some(count)) if count > 0 => Some(Window { first: n + WARM_UP, last: n + WARM_UP + count - 1 }),
            _ => None,
        };
        if let Some(w) = window {
            self.window = Some(w);
            steps.push(Step::Start(w));
        }
        steps
    }
}

struct State {
    plan: Plan,
    last_present: Option<std::time::Instant>,
    /// The write journal's asking at the last present.
    journal: u64,
    folder: Option<PathBuf>,
    window: Option<Window>,
}

static STATE: Mutex<State> =
    Mutex::new(State { plan: Plan { window: None, planned_done: false }, last_present: None, journal: 0, folder: None, window: None });

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// At each present (`crate::host`). Without the switch, one look at it.
pub(crate) fn present() {
    let Some(config) = config() else {
        return;
    };
    let n = FRAME.fetch_add(1, Relaxed) + 1;
    let now = std::time::Instant::now();
    let mut state = lock(&STATE);
    let arm = (state.window.is_none() && n.is_multiple_of(ARM_EVERY)).then(|| take_arm(&config.dir, config.count)).flatten();
    let steps = state.plan.present(n, config.frames, arm);
    let cpu_ms = state.last_present.replace(now).map(|t| now.saturating_duration_since(t).as_secs_f64() * 1e3);
    let journal = (state.window.is_some() || steps.iter().any(|s| matches!(s, Step::Start(_))))
        .then(|| crate::watch::written_since(state.journal));
    for step in steps {
        match step {
            Step::Start(w) => start(&mut state, config, w),
            Step::Ended(f) => {
                let mut lines = vec![((0, 0, 0), frame_line(f, cpu_ms, qpc_ns()))];
                if let Some((_, spans)) = &journal {
                    lines.push(((0, 0, 1), dirty_line(f, spans)));
                }
                send(Msg::Lines(f, lines));
            }
            Step::Stop => {
                ON.store(false, Relaxed);
                tracing::info!(frame = n - 1, "frame tape: recording stopped; writing the frames as their lists land");
            }
            Step::Close(f) => send(Msg::Close(f)),
            Step::Finish => {
                let meta = meta_json(config, state.window);
                send(Msg::End(meta));
                *lock(&WRITER) = None;
                FIRST.store(0, Relaxed);
                LAST.store(0, Relaxed);
                let folder = state.folder.take();
                state.window = None;
                tracing::info!(folder = ?folder, "frame tape: capture written");
            }
        }
    }
    if let Some((asked, _)) = journal {
        state.journal = asked;
    }
}

/// The arm file's count, if it is there (it is removed).
fn take_arm(dir: &Path, default: u64) -> Option<u64> {
    let path = dir.join("arm");
    let text = std::fs::read_to_string(&path).ok()?;
    let _ = std::fs::remove_file(&path);
    Some(text.trim().parse().ok().filter(|&c| c > 0).unwrap_or(default))
}

fn start(state: &mut State, config: &Config, w: Window) {
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let folder = config.dir.join(format!("tape-{}-{stamp}", w.first));
    if let Err(e) = std::fs::create_dir_all(&folder) {
        tracing::warn!(folder = %folder.display(), "frame tape: the folder could not be made ({e}); nothing is captured");
        return;
    }
    let (tx, rx) = mpsc::channel();
    let at = folder.clone();
    if std::thread::Builder::new().name("larp frame tape".into()).spawn(move || writer(&at, &rx)).is_err() {
        tracing::warn!("frame tape: no writer thread; nothing is captured");
        return;
    }
    *lock(&WRITER) = Some(tx);
    *lock(&CALIBRATION) = [None, None];
    state.folder = Some(folder.clone());
    state.window = Some(w);
    FIRST.store(w.first, Relaxed);
    LAST.store(w.last, Relaxed);
    TIMED.store(config.timed, Relaxed);
    ON.store(true, Relaxed);
    tracing::info!(folder = %folder.display(), first = w.first, last = w.last, timed = config.timed, "frame tape: recording");
}

// ----------------------------------------------------------------------------
// Commands

/// A command's grid or counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Shape {
    #[default]
    None,
    Grid([u32; 3]),
    Draw { vertices: u32, instances: u32 },
    Indexed { indices: u32, instances: u32 },
    Indirect { max: u32 },
    Bytes(u64),
}

/// A texture's width, height, depth or slices, and the title's format.
pub(crate) type Dims = (u64, u32, u32, u32);

/// One command, as its line holds it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Cmd {
    pub(crate) kind: &'static str,
    /// Work of the layer's own (`"src":"layer"`).
    pub(crate) layer: bool,
    /// The programs, `<stage>:<id>`.
    pub(crate) programs: Vec<String>,
    pub(crate) shape: Shape,
    pub(crate) access: Access,
    /// Spans the command writes whole (`wf`): a dead-store analysis may
    /// count on them.
    pub(crate) full: Vec<Span>,
    pub(crate) targets: Vec<(Span, Option<Dims>)>,
    pub(crate) depth: Option<(Span, Option<Dims>)>,
    /// Textures written, as title resources, with their memory and dims.
    pub(crate) textures: Vec<(usize, Span, Option<Dims>)>,
    pub(crate) roots: Option<u64>,
    /// A barrier's title order and scope, as a JSON object.
    pub(crate) barrier: Option<String>,
    /// More members, each `,"name":value`.
    pub(crate) extra: String,
    /// Read spans' hashes at submission: place in `r`, hash.
    hashes: Vec<(usize, u64)>,
    /// Timestamp slots, begin and end.
    slots: (Option<u32>, Option<u32>),
    /// Begun on one host list and ended on another (a cut between).
    cut: bool,
}

impl Cmd {
    pub(crate) fn new(kind: &'static str) -> Cmd {
        Cmd { kind, ..Cmd::default() }
    }

    pub(crate) fn unknown(kind: &'static str) -> Cmd {
        Cmd { kind, access: Access::unknown(), ..Cmd::default() }
    }

    pub(crate) fn reads(mut self, at: u64, len: u64) -> Cmd {
        self.access.read(at, len);
        self
    }

    pub(crate) fn writes(mut self, at: u64, len: u64) -> Cmd {
        self.access.write(at, len);
        self
    }

    /// Writes all of `[at, at + len)`.
    pub(crate) fn overwrites(mut self, at: u64, len: u64) -> Cmd {
        self.access.write(at, len);
        if len > 0 {
            self.full.push((at, at.saturating_add(len)));
        }
        self
    }

    pub(crate) fn shape(mut self, shape: Shape) -> Cmd {
        self.shape = shape;
        self
    }

    /// Writes texture `resource` (a title resource), all its memory if
    /// `whole`; unknown if its memory is not known.
    pub(crate) fn writes_texture(mut self, resource: usize, whole: bool) -> Cmd {
        match crate::resource::texture_span(resource as crate::object::This) {
            Some((at, len)) => {
                self = if whole { self.overwrites(at, len) } else { self.writes(at, len) };
                self.textures.push((resource, (at, at + len), crate::resource::dims(resource as crate::object::This)));
            }
            None => self.access = Access::unknown(),
        }
        self
    }

    /// Reads the memory of title resource `resource` (buffer or texture).
    pub(crate) fn reads_resource(mut self, resource: usize) -> Cmd {
        let r = resource as crate::object::This;
        match crate::resource::buffer_bytes(r).map(|(p, n)| (p as u64, n)).or_else(|| crate::resource::texture_span(r)) {
            Some((at, len)) => self.access.read(at, len),
            None => self.access = Access::unknown(),
        }
        self
    }

    /// Writes the memory of title resource `resource`, whole if `whole`.
    pub(crate) fn writes_resource(self, resource: usize, whole: bool) -> Cmd {
        let r = resource as crate::object::This;
        match crate::resource::buffer_bytes(r) {
            Some((p, n)) if whole => self.overwrites(p as u64, n),
            Some((p, n)) => self.writes(p as u64, n),
            None => self.writes_texture(resource, false),
        }
    }

    /// The written textures with their place in `w` (where a span of `w`
    /// is theirs: not after spans were joined) and dims.
    pub(crate) fn texture_places(&self) -> Vec<(usize, usize, Option<Dims>)> {
        self.textures
            .iter()
            .filter_map(|&(r, span, d)| Some((r, self.access.writes.iter().position(|&w| w == span)?, d)))
            .collect()
    }
}

/// The hash the tape gives bytes: the first 8 bytes of their BLAKE3.
pub(crate) fn hash(bytes: &[u8]) -> u64 {
    let h = blake3::hash(bytes);
    u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default())
}

/// A command's place on a list from its begin to its end.
pub(crate) struct Begin {
    id: u64,
    slot: Option<u32>,
}

/// A host list's tape: its commands since its reset.
#[derive(Default)]
pub(crate) struct OnList {
    has: AtomicBool,
    tape: Mutex<Option<Box<ListTape>>>,
}

struct Submitted {
    frame: u64,
    seq: u64,
    place: u32,
    queue: &'static str,
}

struct ListTape {
    id: u64,
    cmds: Vec<Cmd>,
    stamps: Option<crate::cardzones::Stamps>,
    used: u32,
    /// The list's first timestamp (its first command's begin).
    first: Option<u32>,
    /// The close's timestamp.
    closed: Option<u32>,
    /// A command of the layer's own runs until the next command or the
    /// close: its place.
    layer_open: Option<usize>,
    /// Its submissions in the captured frames not landed yet, in order (a
    /// list the title submits again before a reset runs again).
    subs: std::collections::VecDeque<Submitted>,
}

// SAFETY: the stamps' pointer is into a mapped buffer the struct owns.
unsafe impl Send for ListTape {}

/// Heaps of timestamps given back by lists that landed.
static SPARE: Mutex<Vec<crate::cardzones::Stamps>> = Mutex::new(Vec::new());

impl ListTape {
    fn new(id: u64) -> ListTape {
        ListTape { id, cmds: Vec::new(), stamps: None, used: 0, first: None, closed: None, layer_open: None, subs: std::collections::VecDeque::new() }
    }

    /// A timestamp into `list` now, at the next slot (one is kept for the close).
    fn stamp(&mut self, list: &HostList) -> Option<u32> {
        if self.closed.is_some() {
            return None;
        }
        if self.stamps.is_none() {
            // Untimed, a list takes two: its first command's and its close's.
            self.stamps = lock(&SPARE).pop().or_else(|| crate::cardzones::Stamps::new(if timed() { STAMPS } else { 4 }));
        }
        let stamps = self.stamps.as_ref()?;
        if self.used + 1 >= stamps.count() {
            DROPPED.fetch_add(1, Relaxed);
            return None;
        }
        let at = self.used;
        stamps.stamp(&list.list, at);
        self.used += 1;
        self.first.get_or_insert(at);
        Some(at)
    }

    /// Ends an open command of the layer's own.
    fn end_layer(&mut self, list: &HostList) {
        if let Some(i) = self.layer_open.take() {
            let end = if timed() { self.stamp(list) } else { None };
            self.cmds[i].slots.1 = end;
        }
    }

    fn give_back(&mut self) {
        if let Some(stamps) = self.stamps.take() {
            lock(&SPARE).push(stamps);
        }
    }
}

impl OnList {
    fn tape(&self) -> std::sync::MutexGuard<'_, Option<Box<ListTape>>> {
        lock(&self.tape)
    }
}

/// The list's tape for its recording now, made if need be.
fn list_tape<'a>(list: &HostList, g: &'a mut Option<Box<ListTape>>) -> &'a mut ListTape {
    let id = list.id();
    if g.as_ref().is_some_and(|t| t.id != id)
        && let Some(mut old) = g.take()
    {
        old.give_back();
    }
    list.tape.has.store(true, Relaxed);
    g.get_or_insert_with(|| Box::new(ListTape::new(id)))
}

/// Before a command of kind `kind` is recorded into `list` (with
/// [`on`]); `targets`: a draw's render targets and depth, as title
/// resources. Takes the command's first timestamp (timed), or the list's.
pub(crate) fn begin(list: &HostList, kind: &'static str, targets: Option<(&[usize], Option<usize>)>) -> Begin {
    hook_before_cmd(list, kind, targets);
    let mut g = list.tape.tape();
    let t = list_tape(list, &mut g);
    t.end_layer(list);
    let slot = if timed() || t.first.is_none() { t.stamp(list) } else { None };
    Begin { id: t.id, slot: if timed() { slot } else { None } }
}

/// Where the command being recorded into `list` now goes on the tape
/// (list, index), if the tape records the list: for lines of other
/// diagnostics that join the tape's (`crate::tune`).
#[cfg(feature = "diagnostics")]
pub(crate) fn place(list: &HostList) -> Option<(u64, u32)> {
    if !on() || !list.tape.has.load(Relaxed) {
        return None;
    }
    let g = list.tape.tape();
    let t = g.as_ref().filter(|t| t.id == list.id())?;
    Some((t.id, t.cmds.len() as u32))
}

/// After the command `begin` began was recorded, on `list` (the list now:
/// another one if the title's list was cut meanwhile).
pub(crate) fn end(list: &HostList, begin: Begin, mut cmd: Cmd) {
    let mut g = list.tape.tape();
    let t = list_tape(list, &mut g);
    if t.id == begin.id {
        let end = if begin.slot.is_some() { t.stamp(list) } else { None };
        cmd.slots = (begin.slot, end);
    } else {
        cmd.cut = true;
    }
    let i = t.cmds.len() as u32;
    let writes = cmd.access.writes.clone();
    let textures: Vec<(usize, usize)> = cmd.texture_places().into_iter().map(|(r, k, _)| (r, k)).collect();
    t.cmds.push(cmd);
    let id = t.id;
    drop(g);
    hook_after_cmd(list, id, i, &writes, &textures);
}

/// Work of the layer's own recorded into a title's list from here on
/// (`crate::cardzones::own`, names that start `layer:`): one command,
/// until the next command or the close.
pub(crate) fn layer(list: &HostList, name: &'static str) {
    let mut g = list.tape.tape();
    let t = list_tape(list, &mut g);
    t.end_layer(list);
    let slot = if timed() || t.first.is_none() { t.stamp(list) } else { None };
    let mut cmd = Cmd::unknown(name);
    cmd.layer = true;
    cmd.slots = (if timed() { slot } else { None }, None);
    t.layer_open = Some(t.cmds.len());
    t.cmds.push(cmd);
}

/// Adds member `name` (a JSON value) to the last command on `list`.
#[cfg_attr(not(test), allow(dead_code, reason = "for modules that add members to the tape's commands"))]
pub(crate) fn annotate(list: &HostList, name: &str, value: &str) {
    if !list.tape.has.load(Relaxed) {
        return;
    }
    let mut g = list.tape.tape();
    if let Some(cmd) = g.as_mut().and_then(|t| t.cmds.last_mut()) {
        let _ = write!(cmd.extra, ",\"{}\":{value}", escape(name));
    }
}

/// At the close of `list` (`HostList::close`): the close's timestamp and
/// all of them into the list's buffer.
pub(crate) fn close(list: &HostList) {
    if !list.tape.has.load(Relaxed) {
        return;
    }
    hook_closing(list);
    let mut g = list.tape.tape();
    let Some(t) = g.as_mut() else {
        return;
    };
    if t.id != list.id() || t.closed.is_some() {
        return;
    }
    t.end_layer(list);
    if t.first.is_none() {
        return;
    }
    let Some(stamps) = t.stamps.as_ref() else {
        return;
    };
    // The heap kept room for this one.
    let at = t.used;
    stamps.stamp(&list.list, at);
    stamps.resolve(&list.list, at + 1);
    t.used += 1;
    t.closed = Some(at);
}

/// The title submitted `lists` (their host lists, in order) to its queue
/// of kind `kind` (with [`on`]).
pub(crate) fn submitted(kind: u32, lists: &[&HostList]) {
    let frame = frame();
    let seq = SEQ.fetch_add(1, Relaxed);
    let keep = in_window(frame);
    let queue = queue_name(kind);
    let hashes = config().is_some_and(|c| c.hashes);
    let mut ids = Vec::new();
    let mut untaped = Vec::new();
    let mut known: HashMap<Span, u64> = HashMap::new();
    for (place, list) in lists.iter().enumerate() {
        let mut g = list.tape.tape();
        match g.as_mut() {
            Some(t) if t.id == list.id() => {
                if keep {
                    t.end_layer(list);
                    if hashes {
                        hash_reads(&mut t.cmds, &mut known);
                    }
                    t.subs.push_back(Submitted { frame, seq, place: place as u32, queue });
                    ids.push(list.id());
                }
            }
            _ => untaped.push(list.id()),
        }
    }
    if keep {
        send(Msg::Lines(frame, vec![((seq, 0, 0), submit_line(frame, seq, queue, &ids, &untaped))]));
    }
}

/// The title's queue of kind `kind` waits for (`wait`) or signals a fence.
pub(crate) fn fence(what: &'static str, kind: u32, fence: usize, value: u64) {
    let frame = frame();
    let seq = SEQ.fetch_add(1, Relaxed);
    if in_window(frame) {
        let line = format!(
            "{{\"t\":\"{what}\",\"f\":{frame},\"seq\":{seq},\"q\":\"{}\",\"fence\":{fence},\"v\":{value}}}",
            queue_name(kind)
        );
        send(Msg::Lines(frame, vec![((seq, 0, 0), line)]));
    }
}

/// The upscaler's jitter as the title passed it, and the phase its last
/// jitter query asked for: once a frame.
pub(crate) fn jitter(x: f32, y: f32, index: i32, count: i32) {
    let frame = frame();
    if in_window(frame) {
        let line = format!("{{\"t\":\"jitter\",\"f\":{frame},\"x\":{},\"y\":{},\"i\":{index},\"n\":{count}}}", num(f64::from(x)), num(f64::from(y)));
        send(Msg::Lines(frame, vec![((0, 0, 2), line)]));
    }
}

/// Title memory the CPU may read after the frame's work (`why`: the
/// presented image, `copyback`: what the card wrote that is handed back
/// into title memory, as its flight lands): live out of the frame.
pub(crate) fn liveout(why: &'static str, spans: &[Span]) {
    let frame = frame();
    if spans.is_empty() || !in_window(frame) {
        return;
    }
    let mut line = format!("{{\"t\":\"liveout\",\"f\":{frame},\"why\":\"{why}\",\"spans\":");
    let mut joined = spans.to_vec();
    joined.sort_unstable();
    joined.dedup();
    write_spans(&mut line, &joined);
    line.push('}');
    send(Msg::Lines(frame, vec![((u64::MAX - 2, 0, EXTRA.fetch_add(1, Relaxed) as u32), line)]));
}

/// A line of another module's for frame `frame` (sorted behind the
/// frame's submissions).
#[cfg_attr(not(test), allow(dead_code, reason = "for modules that add lines to the tape"))]
pub(crate) fn extra(frame: u64, line: String) {
    if in_window(frame) {
        send(Msg::Lines(frame, vec![((u64::MAX, 0, EXTRA.fetch_add(1, Relaxed) as u32), line)]));
    } else {
        LOST.fetch_add(1, Relaxed);
    }
}

/// A list of the layer's own (`crate::cardzones::layer`) ran on host queue
/// `queue` from `begin` to `end` (its queue's ticks).
pub(crate) fn layer_landed(queue: usize, name: &str, begin: u64, end: u64) {
    let frame = frame();
    if !in_window(frame) {
        return;
    }
    let n = EXTRA.fetch_add(1, Relaxed);
    let ts = match (to_ns(queue, begin), to_ns(queue, end)) {
        (Some(b), Some(e)) => format!(",\"ts\":[{b},{e}]"),
        _ => String::new(),
    };
    let line = format!(
        "{{\"t\":\"cmd\",\"f\":{frame},\"l\":0,\"i\":{n},\"q\":\"{}\",\"k\":\"{}\",\"src\":\"layer\",\"r\":[],\"w\":[],\"u\":true{ts}}}",
        host_queue_name(queue),
        escape(name)
    );
    send(Msg::Lines(frame, vec![((u64::MAX - 1, 0, n as u32), line)]));
}

/// The list's run landed on host queue `queue`: its lines.
pub(crate) fn landed(list: &HostList, queue: usize) {
    if !list.tape.has.load(Relaxed) {
        return;
    }
    let mut g = list.tape.tape();
    if let Some(t) = g.as_mut()
        && let Some(sub) = t.subs.pop_front()
    {
        let lines = lines_of(t, &sub, queue);
        drop(g);
        send(Msg::Lines(sub.frame, lines));
    }
}

/// The list is taken into use again (its last run is over): lines not yet
/// made (a submission waited for at once lands nothing) are made now.
pub(crate) fn reset(list: &HostList) {
    if !list.tape.has.load(Relaxed) {
        return;
    }
    flush(list, if list.is_compute() { crate::queues::COMPUTE } else { crate::queues::GRAPHICS });
}

/// Lines for what never landed (a submission waited for at once), and
/// the list's tape gone.
fn flush(list: &HostList, queue: usize) {
    let taken = list.tape.tape().take();
    list.tape.has.store(false, Relaxed);
    let Some(mut t) = taken else {
        return;
    };
    while let Some(sub) = t.subs.pop_front() {
        let lines = lines_of(&t, &sub, queue);
        send(Msg::Lines(sub.frame, lines));
    }
    t.give_back();
}

/// The lines of submission `sub` of the list `t` is the tape of, which ran
/// on host queue `queue`, with the timestamps its last run left.
fn lines_of(t: &ListTape, sub: &Submitted, queue: usize) -> Vec<(Key, String)> {
    let read = |slot: Option<u32>| -> Option<u64> {
        let stamps = t.stamps.as_ref()?;
        let closed = t.closed?;
        let slot = slot.filter(|&s| s <= closed)?;
        stamps.read(slot).filter(|&v| v != 0).and_then(|v| to_ns(queue, v))
    };
    let mut lines = Vec::with_capacity(t.cmds.len() + 1);
    let list_ts = read(t.first).zip(read(t.closed));
    lines.push(((sub.seq, sub.place + 1, 0), list_line(t, sub, list_ts)));
    for (i, cmd) in t.cmds.iter().enumerate() {
        let ts = read(cmd.slots.0).zip(read(cmd.slots.1));
        let more = hook_fields(t.id, i as u32);
        let line = cmd_line(cmd, &Place { frame: sub.frame, list: t.id, index: i as u32, queue: sub.queue, seq: sub.seq }, ts, more.as_deref());
        lines.push(((sub.seq, sub.place + 1, i as u32 + 1), line));
    }
    lines
}

/// Hashes of `cmds`' small read spans, as title memory holds them now.
fn hash_reads(cmds: &mut [Cmd], known: &mut HashMap<Span, u64>) {
    let mut bytes = Vec::new();
    for cmd in cmds.iter_mut() {
        cmd.hashes.clear();
        if cmd.access.unknown {
            continue;
        }
        for (k, &(s, e)) in cmd.access.reads.iter().enumerate() {
            if e <= s || e - s > HASH_MAX {
                continue;
            }
            let h = match known.get(&(s, e)) {
                Some(&h) => h,
                None => {
                    bytes.resize((e - s) as usize, 0);
                    if !crate::host::read_title(s as *const u8, &mut bytes) {
                        continue;
                    }
                    let h = hash(&bytes);
                    known.insert((s, e), h);
                    h
                }
            };
            cmd.hashes.push((k, h));
        }
    }
}

// ----------------------------------------------------------------------------
// Clocks

/// Per host queue: its clock and ours at the capture's start, and its rate.
static CALIBRATION: Mutex<[Option<(u64, u64, u64)>; 2]> = Mutex::new([None, None]);

fn qpc_rate() -> u64 {
    static RATE: OnceLock<u64> = OnceLock::new();
    *RATE.get_or_init(|| {
        let mut f = 0i64;
        // SAFETY: plain query.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f) };
        f.max(1) as u64
    })
}

fn qpc_ns() -> u64 {
    let mut c = 0i64;
    // SAFETY: plain query.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut c) };
    ticks_to_ns(c as u64, qpc_rate())
}

fn ticks_to_ns(ticks: u64, rate: u64) -> u64 {
    (u128::from(ticks) * 1_000_000_000 / u128::from(rate.max(1))) as u64
}

/// Queue `queue`'s timestamp `ticks` as nanoseconds of our clock.
fn to_ns(queue: usize, ticks: u64) -> Option<u64> {
    let mut cal = lock(&CALIBRATION);
    let slot = cal.get_mut(queue)?;
    if slot.is_none() {
        *slot = crate::host::host()?.queue_calibration_rate(queue);
    }
    let (card, ours, rate) = (*slot)?;
    Some(on_our_clock(ticks, card, rate, ticks_to_ns(ours, qpc_rate())))
}

/// `ticks` of a clock at `rate` that read `card` when ours read `ours_ns`.
fn on_our_clock(ticks: u64, card: u64, rate: u64, ours_ns: u64) -> u64 {
    if ticks >= card {
        ours_ns + ticks_to_ns(ticks - card, rate)
    } else {
        ours_ns.saturating_sub(ticks_to_ns(card - ticks, rate))
    }
}

// ----------------------------------------------------------------------------
// Lines

/// Where a command's line puts it.
pub(crate) struct Place {
    pub(crate) frame: u64,
    pub(crate) list: u64,
    pub(crate) index: u32,
    pub(crate) queue: &'static str,
    pub(crate) seq: u64,
}

fn queue_name(kind: u32) -> &'static str {
    match kind {
        0 => "direct",
        2 => "compute",
        3 => "copy",
        _ => "other",
    }
}

fn host_queue_name(queue: usize) -> &'static str {
    if queue == crate::queues::COMPUTE { "compute" } else { "direct" }
}

fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn num(v: f64) -> String {
    if v.is_finite() { format!("{v}") } else { "null".to_owned() }
}

fn write_spans(out: &mut String, spans: &[Span]) {
    out.push('[');
    for (k, (s, e)) in spans.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        let _ = write!(out, "[{s},{e}]");
    }
    out.push(']');
}

fn dims(out: &mut String, d: &Dims) {
    let _ = write!(out, "[{},{},{},\"{}\"]", d.0, d.1, d.2, d.3);
}

pub(crate) fn frame_line(frame: u64, cpu_ms: Option<f64>, at_ns: u64) -> String {
    format!("{{\"t\":\"frame\",\"f\":{frame},\"cpu_ms\":{},\"present_ns\":{at_ns}}}", cpu_ms.map_or("null".to_owned(), num))
}

/// The pages written since the last frame, as spans.
pub(crate) fn dirty_line(frame: u64, written: &[Span]) -> String {
    let mut out = format!("{{\"t\":\"dirty\",\"f\":{frame},\"page\":{},\"spans\":", crate::watch::PAGE);
    write_spans(&mut out, written);
    out.push('}');
    out
}

fn submit_line(frame: u64, seq: u64, queue: &str, lists: &[u64], untaped: &[u64]) -> String {
    let ids = |v: &[u64]| v.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
    format!(
        "{{\"t\":\"submit\",\"f\":{frame},\"seq\":{seq},\"q\":\"{queue}\",\"lists\":[{}],\"untaped\":[{}]}}",
        ids(lists),
        ids(untaped)
    )
}

fn list_line(t: &ListTape, sub: &Submitted, ts: Option<(u64, u64)>) -> String {
    let mut out = format!(
        "{{\"t\":\"list\",\"f\":{},\"l\":{},\"seq\":{},\"at\":{},\"q\":\"{}\",\"n\":{}",
        sub.frame,
        t.id,
        sub.seq,
        sub.place,
        sub.queue,
        t.cmds.len()
    );
    if let Some((b, e)) = ts {
        let _ = write!(out, ",\"ts\":[{b},{e}]");
    }
    out.push('}');
    out
}

/// A command's line.
pub(crate) fn cmd_line(cmd: &Cmd, at: &Place, ts: Option<(u64, u64)>, more: Option<&str>) -> String {
    let mut out = String::with_capacity(256);
    let _ = write!(
        out,
        "{{\"t\":\"cmd\",\"f\":{},\"l\":{},\"i\":{},\"q\":\"{}\",\"seq\":{},\"k\":\"{}\",\"src\":\"{}\",\"p\":[",
        at.frame,
        at.list,
        at.index,
        at.queue,
        at.seq,
        escape(cmd.kind),
        if cmd.layer { "layer" } else { "title" }
    );
    for (k, p) in cmd.programs.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\"", escape(p));
    }
    out.push(']');
    match cmd.shape {
        Shape::None => {}
        Shape::Grid([x, y, z]) => {
            let _ = write!(out, ",\"shape\":[{x},{y},{z}]");
        }
        Shape::Draw { vertices, instances } => {
            let _ = write!(out, ",\"shape\":{{\"vtx\":{vertices},\"inst\":{instances}}}");
        }
        Shape::Indexed { indices, instances } => {
            let _ = write!(out, ",\"shape\":{{\"idx\":{indices},\"inst\":{instances}}}");
        }
        Shape::Indirect { max } => {
            let _ = write!(out, ",\"shape\":{{\"max\":{max}}}");
        }
        Shape::Bytes(n) => {
            let _ = write!(out, ",\"shape\":{{\"bytes\":{n}}}");
        }
    }
    let a = &cmd.access;
    if a.unknown {
        out.push_str(",\"r\":[],\"w\":[],\"u\":true");
    } else {
        out.push_str(",\"r\":");
        write_spans(&mut out, &a.reads);
        out.push_str(",\"w\":");
        write_spans(&mut out, &a.writes);
        out.push_str(",\"u\":false");
        if !cmd.full.is_empty() {
            out.push_str(",\"wf\":");
            write_spans(&mut out, &cmd.full);
        }
    }
    if !cmd.targets.is_empty() {
        out.push_str(",\"rt\":");
        write_spans(&mut out, &cmd.targets.iter().map(|t| t.0).collect::<Vec<_>>());
        if cmd.targets.iter().all(|t| t.1.is_some()) {
            out.push_str(",\"rtd\":[");
            for (k, t) in cmd.targets.iter().enumerate() {
                if k > 0 {
                    out.push(',');
                }
                if let Some(d) = &t.1 {
                    dims(&mut out, d);
                }
            }
            out.push(']');
        }
    }
    if let Some(((s, e), d)) = &cmd.depth {
        let _ = write!(out, ",\"ds\":[{s},{e}]");
        if let Some(d) = d {
            let _ = write!(out, ",\"dsd\":[{},{},\"{}\"]", d.0, d.1, d.3);
        }
    }
    let wd: Vec<(usize, Dims)> = cmd.texture_places().into_iter().filter_map(|(_, k, d)| Some((k, d?))).collect();
    if !wd.is_empty() && !a.unknown {
        out.push_str(",\"wd\":[");
        for (n, (k, d)) in wd.iter().enumerate() {
            if n > 0 {
                out.push(',');
            }
            let _ = write!(out, "[{k},{},{},{},\"{}\"]", d.0, d.1, d.2, d.3);
        }
        out.push(']');
    }
    if let Some(rc) = cmd.roots {
        let _ = write!(out, ",\"rc\":\"{rc:016x}\"");
    }
    if !cmd.hashes.is_empty() && !a.unknown {
        out.push_str(",\"rh\":[");
        for (n, (k, h)) in cmd.hashes.iter().enumerate() {
            if n > 0 {
                out.push(',');
            }
            let _ = write!(out, "[{k},\"{h:016x}\"]");
        }
        out.push(']');
    }
    if let Some(bar) = &cmd.barrier {
        let _ = write!(out, ",\"bar\":{bar}");
    }
    if let Some((b, e)) = ts {
        let _ = write!(out, ",\"ts\":[{b},{e}]");
    }
    if cmd.cut {
        out.push_str(",\"cut\":true");
    }
    out.push_str(&cmd.extra);
    if let Some(more) = more {
        out.push_str(more);
    }
    out.push('}');
    out
}

fn meta_json(config: &Config, window: Option<Window>) -> String {
    let mut env: Vec<(String, String)> = std::env::vars().filter(|(k, _)| k.starts_with("LARP_")).collect();
    env.sort();
    let mut out = format!("{{\"format\":\"{FORMAT}\",\"larp\":\"{}\"", env!("CARGO_PKG_VERSION"));
    if let Some(sha) = option_env!("LARP_GIT_SHA") {
        let _ = write!(out, ",\"build\":\"{}\"", escape(sha));
    }
    if let Some(w) = window {
        let _ = write!(out, ",\"frames\":[{},{}],\"warm_up\":{WARM_UP}", w.first, w.last);
    }
    let _ = write!(
        out,
        ",\"ts\":\"{}\",\"rh\":{},\"dropped_stamps\":{},\"lost_lines\":{},\"clock\":\"qpc_ns\"",
        if config.timed { "per_command" } else { "per_list" },
        config.hashes,
        DROPPED.load(Relaxed),
        LOST.load(Relaxed)
    );
    out.push_str(",\"reservations\":[");
    for (n, (base, len, kind, flags, protect)) in crate::regions::all().into_iter().enumerate() {
        if n > 0 {
            out.push(',');
        }
        let _ = write!(out, "[{base},{len},{kind},{flags},{protect}]");
    }
    out.push(']');
    out.push_str(",\"env\":{");
    for (n, (k, v)) in env.iter().enumerate() {
        if n > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\":\"{}\"", escape(k), escape(v));
    }
    out.push_str("}}");
    out
}

// ----------------------------------------------------------------------------
// The writer

/// Where a line goes in its frame's file: submission, place of its list
/// in it (0: the submission's own line), place in the list.
type Key = (u64, u32, u32);

enum Msg {
    Lines(u64, Vec<(Key, String)>),
    Close(u64),
    End(String),
}

static WRITER: Mutex<Option<mpsc::Sender<Msg>>> = Mutex::new(None);

fn send(msg: Msg) {
    let sent = lock(&WRITER).as_ref().map(|tx| tx.send(msg).is_ok());
    if sent != Some(true) {
        LOST.fetch_add(1, Relaxed);
    }
}

/// A frame's lines in order, gzipped.
pub(crate) fn frame_file(mut lines: Vec<(Key, String)>) -> Vec<u8> {
    lines.sort_by_key(|l| l.0);
    let mut text = String::with_capacity(lines.iter().map(|l| l.1.len() + 1).sum());
    for (_, line) in &lines {
        text.push_str(line);
        text.push('\n');
    }
    gzip(text.as_bytes())
}

pub(crate) fn gzip(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; zlib_rs::compress_bound(raw.len()) + 64];
    let config = zlib_rs::DeflateConfig { window_bits: 31, ..zlib_rs::DeflateConfig::new(3) };
    let (written, rc) = zlib_rs::compress_slice(&mut out, raw, config);
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    let n = written.len();
    out.truncate(n);
    out
}

fn writer(folder: &Path, rx: &mpsc::Receiver<Msg>) {
    let mut frames: BTreeMap<u64, Vec<(Key, String)>> = BTreeMap::new();
    let mut closed = std::collections::BTreeSet::new();
    let mut late: Vec<(Key, String)> = Vec::new();
    let write = |name: String, bytes: &[u8]| {
        if let Err(e) = std::fs::write(folder.join(&name), bytes) {
            tracing::warn!(file = name, "frame tape: not written ({e})");
        }
    };
    while let Ok(msg) = rx.recv() {
        match msg {
            Msg::Lines(f, lines) if closed.contains(&f) => late.extend(lines),
            Msg::Lines(f, lines) => frames.entry(f).or_default().extend(lines),
            Msg::Close(f) => {
                closed.insert(f);
                let lines = frames.remove(&f).unwrap_or_default();
                write(format!("tape-{f}.jsonl.gz"), &frame_file(lines));
            }
            Msg::End(meta) => {
                for (f, lines) in std::mem::take(&mut frames) {
                    write(format!("tape-{f}.jsonl.gz"), &frame_file(lines));
                }
                if !late.is_empty() {
                    write("late.jsonl.gz".to_owned(), &frame_file(std::mem::take(&mut late)));
                }
                write("meta.json".to_owned(), meta.as_bytes());
                break;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Hooks for modules that add to the tape (GPU output hashes, per-draw keys).
// Each is a place another module's call goes; they do nothing here.

/// Before a command's first timestamp; `targets`: a draw's render targets
/// and depth as title resources.
#[inline]
fn hook_before_cmd(_list: &HostList, _kind: &'static str, _targets: Option<(&[usize], Option<usize>)>) {}

/// After a command's last timestamp, the list still open: the command's
/// place (list, index), its write spans and the textures it writes (title
/// resource, place in `w`).
#[inline]
fn hook_after_cmd(_list: &HostList, _id: u64, _index: u32, _writes: &[Span], _textures: &[(usize, usize)]) {}

/// At the start of the tape's close of a list.
#[inline]
fn hook_closing(_list: &HostList) {}

/// More members for the line of command `index` of list `id`, as
/// `,"name":value...`.
#[inline]
fn hook_fields(_id: u64, _index: u32) -> Option<String> {
    None
}

#[cfg(test)]
#[path = "tape_tests.rs"]
mod tests;
