//! `LARP_FRAMEC_SCHED=1` (default off): the title's compute dispatches on a
//! host list are recorded in dependence levels (`crate::render_graph::sched`)
//! instead of one by one behind the title's barriers.
//!
//! A dispatch is bound as always (`crate::draw::State::bind`: its tables'
//! lists made, its views brought up to date, everything the title's records
//! say now), but what the bind would set on the host list (heaps, root
//! signature, pipeline, root arguments) is kept in a [`Node`] instead, and
//! the dispatch is held in the list's [`Window`]. The title's global barrier
//! calls between held dispatches are taken in. The window is recorded, in
//! levels with one merged barrier call between them ([`Plain`]), when any
//! other command is recorded on the list: every recording on a host list
//! goes through [`Hooked`], which records what is held first. So nothing
//! is ever recorded on the list ahead of a dispatch held before it, and the
//! only commands that move are held dispatches, past each other, where the
//! window found no hazard between them.
//!
//! The spans a held dispatch's level comes from are those of the views its
//! descriptor records named when it was held. The bind takes the host slots
//! of the same records into the list's table lists, and a slot a list names
//! shows the same view until the list ends (`crate::descriptor::stage`), so
//! a record the title rewrites after the bind does not change what the
//! dispatch reads on the card. The records are read twice, though: for the
//! spans and by the bind. A record that differs between the two (a write
//! from another thread in between) makes the dispatch's access unknown, a
//! fence in its window ([`Records::changed`]: `stale`). At the list's
//! submission the records are read once more and the ones rewritten since
//! are counted (`rewritten`): that the GPU does not see them is the design's
//! claim above, and the count says how often it is relied on.

use crate::barriers::{Global, HeldTexture};
use crate::render_graph::Access;
use crate::render_graph::sched::{Counts, LevelSink, Window};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

thread_local! {
    /// The descriptor records read while noting ([`noting`]).
    static NOTED: std::cell::RefCell<Option<Vec<u64>>> = const { std::cell::RefCell::new(None) };
}

/// `crate::descriptor::view`, noting the record's handle while [`noting`].
pub(crate) fn noted_view(handle: u64) -> Option<crate::descriptor::View> {
    NOTED.with_borrow_mut(|n| {
        if let Some(n) = n {
            n.push(handle);
        }
    });
    crate::descriptor::view(handle)
}

/// Runs `f`, and the handles of the descriptor records it read through
/// [`noted_view`].
pub(crate) fn noting<R>(f: impl FnOnce() -> R) -> (R, Vec<u64>) {
    NOTED.with_borrow_mut(|n| *n = Some(Vec::new()));
    let r = f();
    (r, NOTED.with_borrow_mut(Option::take).unwrap_or_default())
}

/// A record's words that name its view: tag, index, generation.
pub(crate) type Words = [u32; 3];

/// The record words at `handle` in title memory.
pub(crate) fn record_words(handle: u64) -> Words {
    crate::descriptor::read_record::<3>(handle)
}

/// The descriptor records a held dispatch's spans came from, each once.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Records(pub(crate) Vec<(u64, Words)>);

impl Records {
    /// The records at `handles`, as `read` reads them now.
    pub(crate) fn of(mut handles: Vec<u64>, read: impl Fn(u64) -> Words) -> Records {
        handles.sort_unstable();
        handles.dedup();
        Records(handles.into_iter().map(|h| (h, read(h))).collect())
    }

    /// Whether any record reads otherwise now.
    pub(crate) fn changed(&self, read: impl Fn(u64) -> Words) -> bool {
        self.0.iter().any(|&(h, w)| read(h) != w)
    }
}

/// The records of the dispatches a list held since it was opened, for the
/// check at its submission: by handle, the words last seen and the held
/// dispatches that read them so.
#[derive(Debug, Default)]
pub(crate) struct Watch {
    seen: std::collections::HashMap<u64, (Words, u32)>,
    /// Held dispatches whose record a later held dispatch found rewritten.
    rewritten: u64,
}

impl Watch {
    pub(crate) fn add(&mut self, r: &Records) {
        for &(h, w) in &r.0 {
            let e = self.seen.entry(h).or_insert((w, 0));
            if e.0 != w {
                self.rewritten += u64::from(e.1);
                *e = (w, 0);
            }
            e.1 += 1;
        }
    }

    /// At the submission: the held dispatches (counted once per record) that
    /// read a record rewritten since, and the watch emptied.
    pub(crate) fn submitted(&mut self, read: impl Fn(u64) -> Words) -> u64 {
        let mut n = std::mem::take(&mut self.rewritten);
        for (&h, &(w, nodes)) in &self.seen {
            if read(h) != w {
                n += u64::from(nodes);
            }
        }
        self.seen.clear();
        n
    }

    pub(crate) fn clear(&mut self) {
        self.seen.clear();
        self.rewritten = 0;
    }
}

/// Held dispatches made a fence for a record read otherwise by their bind
/// (`stale`); held dispatches whose records were rewritten by their list's
/// submission, and such lists (`rewritten`); lists checked.
static STALE: AtomicU64 = AtomicU64::new(0);
static REWRITTEN: AtomicU64 = AtomicU64::new(0);
static REWRITTEN_LISTS: AtomicU64 = AtomicU64::new(0);
static CHECKED_LISTS: AtomicU64 = AtomicU64::new(0);

/// A held dispatch's records were read otherwise by its bind: its access is
/// taken as unknown.
pub(crate) fn stale() {
    STALE.fetch_add(1, Ordering::Relaxed);
}

thread_local! {
    /// The draw.rs line that last made a dispatch's access unknown
    /// ([`unknown_at`]; 0: a record read otherwise by the bind, `stale`).
    static UNKNOWN_AT: std::cell::Cell<(u32, &'static str)> = const { std::cell::Cell::new((0, "")) };
}

/// An unknown access, noting the line of `crate::draw::State::dispatch_access`
/// that found it so ([`unknown_lines`]).
pub(crate) fn unknown_at(line: u32) -> Access {
    UNKNOWN_AT.set((line, ""));
    Access::unknown()
}

/// [`unknown_at`], with why (a table reach refusal's name).
pub(crate) fn unknown_for(line: u32, why: &'static str) -> Access {
    UNKNOWN_AT.set((line, why));
    Access::unknown()
}

/// Held dispatches with an unknown access, by the line that made it so,
/// since the last report.
static UNKNOWN_LINES: Mutex<Vec<((u32, &'static str), u64)>> = Mutex::new(Vec::new());

fn note_unknown() {
    let line = UNKNOWN_AT.get();
    let mut u = UNKNOWN_LINES.lock().unwrap_or_else(|e| e.into_inner());
    match u.iter_mut().find(|e| e.0 == line) {
        Some(e) => e.1 += 1,
        None => u.push((line, 1)),
    }
}

/// Held dispatches whose program reads views from the heap by a computed
/// index (read as all of title memory), since the last report.
static HEAP_READS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn heap_read() {
    HEAP_READS.fetch_add(1, Ordering::Relaxed);
}

/// Held dispatches whose program reads title memory by address, through
/// views it picks from the heap or through structures (read as all of
/// title memory), since the last report.
static MEMORY_READS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn memory_read() {
    MEMORY_READS.fetch_add(1, Ordering::Relaxed);
}

/// The counts of the shadow that also takes unknown accesses as empty.
static SHADOW_KNOWN: Mutex<Counts> = Mutex::new(Counts {
    windows: 0,
    dispatches: 0,
    unknown: 0,
    absorbed: 0,
    recorded: 0,
    levels: 0,
    moved: 0,
    switches_title: 0,
    switches: 0,
});

/// Past this many held dispatches, the window is recorded.
const MOST_HELD: usize = 4096;

/// A root argument a held dispatch is recorded with.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub(crate) enum RootArg {
    /// Not set by its bind: its program does not read it.
    #[default]
    None,
    Srv(u64),
    Cbv(u64),
    Uav(u64),
    Table(u64),
    Constants(Vec<u32>),
}

/// A held dispatch: what its bind set, and its groups.
pub(crate) struct Node {
    /// Its pipeline: the programs, for a backend that records a level its
    /// own way (a work graph).
    #[allow(dead_code)]
    pub(crate) pipeline: Arc<crate::pipeline::host::HostPipeline>,
    pub(crate) heaps: [Option<ID3D12DescriptorHeap>; 2],
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) args: Vec<RootArg>,
    pub(crate) groups: [u32; 3],
    /// More groups in x than the host runs in one dispatch: run in parts,
    /// the base of each in this root constant (parameter, dword).
    pub(crate) parts: Option<(u32, u32)>,
}

/// What the host list has set, as the windows recorded it.
#[derive(Default)]
struct Real {
    heaps: [usize; 2],
    root: usize,
    pso: usize,
    args: Vec<RootArg>,
}

fn raw<T: windows::core::Interface>(o: &Option<T>) -> usize {
    o.as_ref().map_or(0, |o| o.as_raw() as usize)
}

/// Records levels as plain dispatches.
struct Plain<'a> {
    list: &'a ID3D12GraphicsCommandList,
    list7: &'a ID3D12GraphicsCommandList7,
    real: &'a mut Real,
}

impl LevelSink<Node, Global, HeldTexture> for Plain<'_> {
    fn barrier(&mut self, barriers: &[Global], textures: &[HeldTexture]) {
        crate::barriers::record_transitions_raw(self.list7, barriers, textures);
    }

    fn level(&mut self, nodes: &[Node]) {
        let l = self.list;
        let real = &mut *self.real;
        for n in nodes {
            // SAFETY: an open list; the heaps, root signature and pipeline
            // are held by the node, and by the list since their bind; the
            // root arguments are the bind's, which the list holds.
            unsafe {
                let heaps = [raw(&n.heaps[0]), raw(&n.heaps[1])];
                if real.heaps != heaps {
                    let set: Vec<Option<ID3D12DescriptorHeap>> = n.heaps.iter().flatten().cloned().map(Some).collect();
                    l.SetDescriptorHeaps(&set);
                    real.heaps = heaps;
                    real.root = 0;
                }
                if real.root != n.root.as_raw() as usize {
                    l.SetComputeRootSignature(&n.root);
                    real.root = n.root.as_raw() as usize;
                    real.args.clear();
                }
                if real.pso != n.pso.as_raw() as usize {
                    l.SetPipelineState(&n.pso);
                    real.pso = n.pso.as_raw() as usize;
                }
                if real.args.len() < n.args.len() {
                    real.args.resize(n.args.len(), RootArg::None);
                }
                for (param, arg) in n.args.iter().enumerate() {
                    if *arg == RootArg::None || real.args[param] == *arg {
                        continue;
                    }
                    let p = param as u32;
                    match arg {
                        RootArg::None => {}
                        RootArg::Srv(v) => l.SetComputeRootShaderResourceView(p, *v),
                        RootArg::Cbv(v) => l.SetComputeRootConstantBufferView(p, *v),
                        RootArg::Uav(v) => l.SetComputeRootUnorderedAccessView(p, *v),
                        RootArg::Table(v) => l.SetComputeRootDescriptorTable(p, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: *v }),
                        RootArg::Constants(w) => l.SetComputeRoot32BitConstants(p, w.len() as u32, w.as_ptr().cast(), 0),
                    }
                    real.args[param] = arg.clone();
                }
                let [x, y, z] = n.groups;
                match n.parts {
                    Some((param, dword)) if x > crate::indirect::PART => {
                        let mut base = 0;
                        while base < x {
                            l.SetComputeRoot32BitConstant(param, base, dword);
                            l.Dispatch((x - base).min(crate::indirect::PART), y, z);
                            base += crate::indirect::PART;
                        }
                        l.SetComputeRoot32BitConstant(param, 0, dword);
                        if let Some(a) = real.args.get_mut(param as usize) {
                            *a = RootArg::None;
                        }
                    }
                    _ => l.Dispatch(x, y, z),
                }
            }
        }
    }
}

/// Why a window was recorded.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Why {
    /// Another command was recorded on the list.
    Command = 0,
    /// The title's next command is one the window does not see.
    Other,
    /// The list is closed (or its batches flushed).
    Close,
    /// [`MOST_HELD`] dispatches held.
    Full,
}

/// What ends a window, besides [`Why`]: the title's next command, one the
/// window does not see.
#[derive(Clone, Copy, Debug)]
pub(crate) enum End {
    /// A command that flushes the draw batches for this reason first.
    Batch(crate::draw::Why),
    /// A title draw.
    Draw,
    /// A title barrier call the window may not take in, and why
    /// (`crate::barriers::NOT_OWABLE`).
    Barrier(u8),
    Other,
}

const ENDS: usize = crate::draw::Why::COUNT + 2 + crate::barriers::NOT_OWABLE.len();

impl End {
    fn index(self) -> usize {
        use crate::draw::Why as W;
        match self {
            End::Batch(w) => w as usize,
            End::Draw => W::COUNT,
            End::Other => W::COUNT + 1,
            End::Barrier(r) => W::COUNT + 2 + usize::from(r).min(crate::barriers::NOT_OWABLE.len() - 1),
        }
    }

    fn name(i: usize) -> &'static str {
        use crate::draw::Why as W;
        match i {
            i if i < W::COUNT => W::name_at(i),
            i if i == W::COUNT => "draw",
            i if i == W::COUNT + 1 => "other",
            i => crate::barriers::NOT_OWABLE[i - W::COUNT - 2],
        }
    }
}

/// Windows ended by each [`End`], since the last report.
static ENDED: [AtomicU64; ENDS] = [const { AtomicU64::new(0) }; ENDS];

/// The shadow window's counts since the last report: what the windows would
/// be if every title barrier call were taken in ([`Inner::shadow`]).
static SHADOW: Mutex<Counts> = Mutex::new(Counts {
    windows: 0,
    dispatches: 0,
    unknown: 0,
    absorbed: 0,
    recorded: 0,
    levels: 0,
    moved: 0,
    switches_title: 0,
    switches: 0,
});

struct Inner {
    window: Window<Node, Global, HeldTexture>,
    /// The same dispatches in a window that also takes in the title barrier
    /// calls the real one may not (texture barriers and the rest of
    /// `crate::barriers::NOT_OWABLE`), as one barrier each: what admitting
    /// them would give at most. Counted only, never recorded.
    shadow: Window<(), ()>,
    /// As `shadow`, with every unknown access taken as empty: what resolving
    /// all of them would give at most (an upper bound, not exact).
    known: Window<(), ()>,
    watch: Watch,
    real: Real,
    counts: Counts,
    why: [u64; 4],
}

/// A host list's window, and the list it records into.
pub(crate) struct Sched {
    list: ID3D12GraphicsCommandList,
    list7: ID3D12GraphicsCommandList7,
    holds: AtomicBool,
    inner: Mutex<Inner>,
}

// SAFETY: as `HostList`: the list is recorded by one thread at a time, and
// the window is under its lock.
unsafe impl Send for Sched {}
// SAFETY: as above.
unsafe impl Sync for Sched {}

impl Sched {
    pub(crate) fn new(list: &ID3D12GraphicsCommandList, list7: &ID3D12GraphicsCommandList7) -> Arc<Sched> {
        Arc::new(Sched {
            list: list.clone(),
            list7: list7.clone(),
            holds: AtomicBool::new(false),
            inner: Mutex::new(Inner { window: Window::default(), shadow: Window::default(), known: Window::default(), watch: Watch::default(), real: Real::default(), counts: Counts::default(), why: [0; 4] }),
        })
    }

    /// Holds a dispatch with `access`, grouped by `group`, whose spans
    /// came from the descriptor records `records`.
    pub(crate) fn hold(&self, access: &Access, group: u64, node: Node, records: &Records) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.watch.add(records);
        inner.window.dispatch(access, group, node);
        inner.shadow.dispatch(access, group, ());
        if access.unknown {
            note_unknown();
            inner.known.dispatch(&Access::default(), group, ());
        } else {
            inner.known.dispatch(access, group, ());
        }
        self.holds.store(true, Ordering::Relaxed);
        if inner.window.len() >= MOST_HELD {
            self.record(&mut inner, Why::Full);
        }
    }

    /// The title's global barrier call `globals`: taken in (`None`) or to be
    /// recorded now.
    pub(crate) fn barrier(&self, globals: &[Global]) -> Option<Vec<Global>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let _ = inner.shadow.barrier(&[()]);
        let _ = inner.known.barrier(&[()]);
        inner.window.barrier(globals)
    }

    /// The title's call of global barriers `globals` and texture barriers
    /// `textures` (`crate::barriers::Owe::Transitions`): taken in (true), or
    /// not, with nothing held (false: recorded as any other call, after
    /// [`Sched::end`]).
    pub(crate) fn transition(&self, globals: &[Global], textures: Vec<(crate::render_graph::Span, HeldTexture)>) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.window.is_empty() {
            return false;
        }
        let _ = inner.shadow.barrier(&[()]);
        let _ = inner.known.barrier(&[()]);
        inner.window.transition(globals, textures)
    }

    /// The title's next command is one the window does not see (`end`): what
    /// is held is recorded. The shadow window takes in a barrier call and
    /// ends at anything else.
    pub(crate) fn end(&self, end: End) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !inner.window.is_empty() {
            ENDED[end.index()].fetch_add(1, Ordering::Relaxed);
        }
        self.record(&mut inner, Why::Other);
        match end {
            End::Barrier(_) => {
                let _ = inner.shadow.barrier(&[()]);
                let _ = inner.known.barrier(&[()]);
            }
            _ => take_shadow(&mut inner),
        }
    }

    /// The list is submitted: its held dispatches' records are checked.
    pub(crate) fn submitted(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.watch.seen.is_empty() && inner.watch.rewritten == 0 {
            return;
        }
        let n = inner.watch.submitted(record_words);
        CHECKED_LISTS.fetch_add(1, Ordering::Relaxed);
        if n > 0 {
            REWRITTEN.fetch_add(n, Ordering::Relaxed);
            REWRITTEN_LISTS.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The list is emptied without a submission (a reset).
    pub(crate) fn cleared(&self) {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).watch.clear();
    }

    /// Records what is held, if anything.
    pub(crate) fn flush(&self, why: Why) {
        if !self.holds.load(Ordering::Relaxed) {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.record(&mut inner, why);
    }

    fn record(&self, inner: &mut Inner, why: Why) {
        self.holds.store(false, Ordering::Relaxed);
        if matches!(why, Why::Command | Why::Close) {
            take_shadow(inner);
        }
        if inner.window.is_empty() {
            return;
        }
        let schedule = inner.window.take();
        // What the list has set is not known to the windows across other
        // commands: the first dispatch sets it all.
        inner.real = Real::default();
        schedule.emit(&mut Plain { list: &self.list, list7: &self.list7, real: &mut inner.real });
        inner.counts.add(&schedule.counts);
        inner.why[why as usize] += 1;
        publish(&mut inner.counts, &mut inner.why);
    }
}

fn take_shadow(inner: &mut Inner) {
    if !inner.shadow.is_empty() {
        let s = inner.shadow.take();
        SHADOW.lock().unwrap_or_else(|e| e.into_inner()).add(&s.counts);
    }
    if !inner.known.is_empty() {
        let s = inner.known.take();
        SHADOW_KNOWN.lock().unwrap_or_else(|e| e.into_inner()).add(&s.counts);
    }
}

/// A host list's command list, through which every recording first records
/// what the list's window holds ([`Sched::flush`]).
pub(crate) struct Hooked<T> {
    raw: T,
    sched: Option<Arc<Sched>>,
}

impl<T> Hooked<T> {
    pub(crate) fn new(raw: T, sched: Option<Arc<Sched>>) -> Self {
        Hooked { raw, sched }
    }

    pub(crate) fn sched(&self) -> Option<&Arc<Sched>> {
        self.sched.as_ref()
    }
}

impl<T> Hooked<T> {
    /// The list without recording what is held first: for commands that are
    /// no work and order nothing (markers, timestamps), which may go ahead of
    /// held dispatches.
    pub(crate) fn unhooked(&self) -> &T {
        &self.raw
    }
}

impl<T> std::ops::Deref for Hooked<T> {
    type Target = T;
    #[inline]
    #[track_caller]
    fn deref(&self) -> &T {
        if let Some(s) = &self.sched
            && s.holds.load(Ordering::Relaxed)
        {
            note_command(std::panic::Location::caller());
            s.flush(Why::Command);
        }
        &self.raw
    }
}

/// Windows recorded because of another command on the list, by the place in
/// the layer that recorded it, since the last report.
static COMMANDS: Mutex<Vec<(&'static std::panic::Location<'static>, u64)>> = Mutex::new(Vec::new());

fn note_command(at: &'static std::panic::Location<'static>) {
    let mut c = COMMANDS.lock().unwrap_or_else(|e| e.into_inner());
    match c.iter_mut().find(|e| std::ptr::eq(e.0, at)) {
        Some(e) => e.1 += 1,
        None => c.push((at, 1)),
    }
}

/// Counts since the last report, and when it was.
static TOTAL: Mutex<(Counts, [u64; 4], Option<std::time::Instant>)> = Mutex::new((
    Counts {
        windows: 0,
        dispatches: 0,
        unknown: 0,
        absorbed: 0,
        recorded: 0,
        levels: 0,
        moved: 0,
        switches_title: 0,
        switches: 0,
    },
    [0; 4],
    None,
));

/// Dispatches recorded at once though the window was on, by why.
static UNHELD: AtomicU64 = AtomicU64::new(0);

/// A dispatch was recorded at once, not held (its bind could not be held).
pub(crate) fn unheld() {
    UNHELD.fetch_add(1, Ordering::Relaxed);
}

const REPORT_EVERY: std::time::Duration = std::time::Duration::from_secs(10);

fn publish(counts: &mut Counts, why: &mut [u64; 4]) {
    let mut total = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    total.0.add(counts);
    for (t, w) in total.1.iter_mut().zip(why.iter()) {
        *t += w;
    }
    *counts = Counts::default();
    *why = [0; 4];
    let now = std::time::Instant::now();
    let Some(since) = total.2 else {
        total.2 = Some(now);
        return;
    };
    let secs = now.duration_since(since);
    if secs < REPORT_EVERY {
        return;
    }
    let (t, w) = (std::mem::take(&mut total.0), std::mem::take(&mut total.1));
    total.2 = Some(now);
    drop(total);
    let unheld = UNHELD.swap(0, Ordering::Relaxed);
    let checks = [
        STALE.swap(0, Ordering::Relaxed),
        REWRITTEN.swap(0, Ordering::Relaxed),
        REWRITTEN_LISTS.swap(0, Ordering::Relaxed),
        CHECKED_LISTS.swap(0, Ordering::Relaxed),
    ];
    tracing::info!("{}", report(&t, &w, unheld, checks, secs.as_secs_f64()));
    let ended: Vec<(usize, u64)> =
        ENDED.iter().enumerate().map(|(i, n)| (i, n.swap(0, Ordering::Relaxed))).filter(|e| e.1 > 0).collect();
    let shadow = std::mem::take(&mut *SHADOW.lock().unwrap_or_else(|e| e.into_inner()));
    tracing::info!("{}", ends_report(&ended, &shadow, secs.as_secs_f64()));
    let mut commands = std::mem::take(&mut *COMMANDS.lock().unwrap_or_else(|e| e.into_inner()));
    commands.sort_by_key(|e| std::cmp::Reverse(e.1));
    let at: Vec<String> = commands
        .iter()
        .take(8)
        .map(|(l, n)| format!("{}:{} {:.0}", l.file().rsplit(['/', '\\']).next().unwrap_or(""), l.line(), *n as f64 / secs.as_secs_f64()))
        .collect();
    tracing::info!("framec sched commands that ended windows, per second, by where the layer recorded them: {}", at.join(", "));
    let known = std::mem::take(&mut *SHADOW_KNOWN.lock().unwrap_or_else(|e| e.into_inner()));
    let mut lines = std::mem::take(&mut *UNKNOWN_LINES.lock().unwrap_or_else(|e| e.into_inner()));
    lines.sort_by_key(|e| std::cmp::Reverse(e.1));
    tracing::info!("{}", known_report(&known, &lines, secs.as_secs_f64()));
}

/// The census line: counts per second.
pub(crate) fn report(t: &Counts, why: &[u64; 4], unheld: u64, checks: [u64; 4], secs: f64) -> String {
    let per = |n: u64| n as f64 / secs.max(1e-9);
    let width = if t.levels == 0 { 0.0 } else { t.dispatches as f64 / t.levels as f64 };
    format!(
        "framec sched (LARP_FRAMEC_SCHED), per second over {secs:.1} s: {:.0} windows of {:.0} dispatches ({:.0} unknown, \
         {:.0} not held); title barrier calls {:.0} taken in, {:.0} recorded ({:.0} saved); {:.0} levels, mean width {width:.2}; \
         {:.0} dispatches moved; pipeline switches {:.0} in the title's order, {:.0} recorded; windows recorded at: \
         {:.0} another command, {:.0} a command not seen, {:.0} close, {:.0} full; descriptor records: stale={} (held \
         dispatches whose bind read a record otherwise, made fences), rewritten={} in {} of {} lists submitted (records \
         rewritten after the bind; the card reads the bind's slots)",
        per(t.windows),
        per(t.dispatches),
        per(t.unknown),
        per(unheld),
        per(t.absorbed),
        per(t.recorded),
        per(t.absorbed.saturating_sub(t.recorded)),
        per(t.levels),
        per(t.moved),
        per(t.switches_title),
        per(t.switches),
        per(why[0]),
        per(why[1]),
        per(why[2]),
        per(why[3]),
        checks[0],
        checks[1],
        checks[2],
        checks[3],
    )
}

/// The second census line: what ended the windows that held dispatches, by
/// command, and the shadow window's counts.
pub(crate) fn ends_report(ended: &[(usize, u64)], shadow: &Counts, secs: f64) -> String {
    let per = |n: u64| n as f64 / secs.max(1e-9);
    let mut ended = ended.to_vec();
    ended.sort_by_key(|e| std::cmp::Reverse(e.1));
    let ends: Vec<String> = ended.iter().map(|&(i, n)| format!("{} {:.0}", End::name(i), per(n))).collect();
    let width = if shadow.levels == 0 { 0.0 } else { shadow.dispatches as f64 / shadow.levels as f64 };
    format!(
        "framec sched ends, per second over {secs:.1} s: windows that held dispatches ended at a command not seen: {}; \
         admitting every title barrier call (shadow, counted only): {:.0} windows of {:.0} dispatches, {:.0} levels, mean \
         width {width:.2}, barrier calls {:.0} taken in, {:.0} recorded ({:.0} saved)",
        if ends.is_empty() { "none".to_owned() } else { ends.join(", ") },
        per(shadow.windows),
        per(shadow.dispatches),
        per(shadow.levels),
        per(shadow.absorbed),
        per(shadow.recorded),
        per(shadow.absorbed.saturating_sub(shadow.recorded)),
    )
}

/// The fourth census line: the shadow that takes in every title barrier
/// call and takes unknown accesses as empty (an upper bound on what
/// resolving them would give), and the held dispatches with an unknown
/// access by the line of `dispatch_access` that found it (0: stale).
pub(crate) fn known_report(k: &Counts, lines: &[((u32, &'static str), u64)], secs: f64) -> String {
    let per = |n: u64| n as f64 / secs.max(1e-9);
    let width = if k.levels == 0 { 0.0 } else { k.dispatches as f64 / k.levels as f64 };
    let at: Vec<String> = lines
        .iter()
        .take(12)
        .map(|&((l, why), n)| if why.is_empty() { format!("draw.rs:{l} {:.0}", per(n)) } else { format!("draw.rs:{l} ({why}) {:.0}", per(n)) })
        .collect();
    format!(
        "framec sched bound, per second over {secs:.1} s: {:.0} dispatch accesses read all title memory through heap views, {:.0} \
         by address, through heap-picked views or structures; admitting every title barrier call and taking unknown accesses as \
         empty (counted only, not exact): {:.0} windows of {:.0} dispatches, {:.0} levels, mean width {width:.2}, barrier \
         calls {:.0} taken in, {:.0} recorded ({:.0} saved); unknown accesses by where dispatch_access found them: {}",
        per(HEAP_READS.swap(0, Ordering::Relaxed)),
        per(MEMORY_READS.swap(0, Ordering::Relaxed)),
        per(k.windows),
        per(k.dispatches),
        per(k.levels),
        per(k.absorbed),
        per(k.recorded),
        per(k.absorbed.saturating_sub(k.recorded)),
        if at.is_empty() { "none".to_owned() } else { at.join(", ") },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;

    /// Title memory of records, by handle.
    struct Memory(RefCell<HashMap<u64, Words>>);
    impl Memory {
        fn read(&self, h: u64) -> Words {
            self.0.borrow().get(&h).copied().unwrap_or_default()
        }
        fn write(&self, h: u64, w: Words) {
            self.0.borrow_mut().insert(h, w);
        }
    }

    #[test]
    fn a_record_rewritten_between_the_spans_and_the_bind_is_found() {
        let m = Memory(RefCell::new(HashMap::new()));
        m.write(64, [1, 2, 3]);
        m.write(96, [1, 4, 5]);
        let r = Records::of(vec![96, 64, 96], |h| m.read(h));
        assert_eq!(r.0, vec![(64, [1, 2, 3]), (96, [1, 4, 5])]);
        assert!(!r.changed(|h| m.read(h)));
        m.write(96, [1, 4, 6]);
        assert!(r.changed(|h| m.read(h)));
    }

    #[test]
    fn records_rewritten_after_the_bind_are_counted_at_the_submission() {
        let m = Memory(RefCell::new(HashMap::new()));
        m.write(0, [1, 1, 1]);
        m.write(32, [1, 2, 1]);
        let mut w = Watch::default();
        // Three held dispatches read the record at 0, one the record at 32.
        for _ in 0..3 {
            w.add(&Records::of(vec![0], |h| m.read(h)));
        }
        w.add(&Records::of(vec![32], |h| m.read(h)));
        assert_eq!(w.submitted(|h| m.read(h)), 0);
        // Rewritten after two binds: those two count; the third after it does not.
        for _ in 0..2 {
            w.add(&Records::of(vec![0], |h| m.read(h)));
        }
        m.write(0, [1, 1, 2]);
        w.add(&Records::of(vec![0], |h| m.read(h)));
        assert_eq!(w.submitted(|h| m.read(h)), 2);
        // Rewritten after the last bind: every reader counts.
        w.add(&Records::of(vec![0, 32], |h| m.read(h)));
        m.write(32, [1, 2, 2]);
        assert_eq!(w.submitted(|h| m.read(h)), 1);
        // A reset forgets.
        w.add(&Records::of(vec![0], |h| m.read(h)));
        m.write(0, [9, 9, 9]);
        w.clear();
        assert_eq!(w.submitted(|h| m.read(h)), 0);
    }
}
