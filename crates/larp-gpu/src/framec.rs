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

use crate::barriers::Global;
use crate::render_graph::Access;
use crate::render_graph::sched::{Counts, LevelSink, Window};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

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
    /// The title memory it writes, with `LARP_FRAMEC_WG_VERIFY` (for the
    /// work graph backend's check of a level against its dispatches).
    pub(crate) writes: Vec<crate::render_graph::Span>,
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
    /// Upload memory for work graph launches (`crate::workgraph::level`).
    wg: &'a crate::workgraph::level::ListArena,
}

impl LevelSink<Node, Global> for Plain<'_> {
    fn barrier(&mut self, barriers: &[Global]) {
        crate::barriers::record_globals_raw(self.list7, barriers);
    }

    fn level(&mut self, nodes: &[Node]) {
        // `LARP_FRAMEC_WG`: the level as one work graph launch where one is
        // compiled; it leaves the heaps, root signature and pipeline unknown.
        // With `LARP_FRAMEC_WG_VERIFY` the dispatches run after it as well,
        // on the memory as it was, and the two are compared after them.
        use crate::workgraph::level::{Launch, launch, verify_end};
        let verify = match launch(self.list, self.list7, self.wg, nodes) {
            Launch::Graph => {
                *self.real = Real::default();
                return;
            }
            Launch::Verify(v) => {
                *self.real = Real::default();
                Some(v)
            }
            Launch::Plain => None,
        };
        self.plain(nodes);
        if let Some(v) = verify {
            verify_end(self.list, self.list7, self.wg, v);
            *self.real = Real::default();
        }
    }
}

impl Plain<'_> {
    /// Records `nodes` as one dispatch each.
    fn plain(&mut self, nodes: &[Node]) {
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

struct Inner {
    window: Window<Node, Global>,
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
    /// Upload memory the list's work graph launches took, until it is cleared.
    wg: crate::workgraph::level::ListArena,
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
            inner: Mutex::new(Inner { window: Window::default(), real: Real::default(), counts: Counts::default(), why: [0; 4] }),
            wg: Default::default(),
        })
    }

    /// Holds a dispatch with `access`, grouped by `group`.
    pub(crate) fn hold(&self, access: &Access, group: u64, mut node: Node) {
        if crate::workgraph::level::verifying() {
            node.writes = access.writes.clone();
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.window.dispatch(access, group, node);
        self.holds.store(true, Ordering::Relaxed);
        if inner.window.len() >= MOST_HELD {
            self.record(&mut inner, Why::Full);
        }
    }

    /// The title's global barrier call `globals`: taken in (`None`) or to be
    /// recorded now.
    pub(crate) fn barrier(&self, globals: &[Global]) -> Option<Vec<Global>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.window.barrier(globals)
    }

    /// The list's submissions ran: what its launches held goes.
    pub(crate) fn cleared(&self) {
        self.wg.clear();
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
        if inner.window.is_empty() {
            return;
        }
        let schedule = inner.window.take();
        // What the list has set is not known to the windows across other
        // commands: the first dispatch sets it all.
        inner.real = Real::default();
        schedule.emit(&mut Plain { list: &self.list, list7: &self.list7, real: &mut inner.real, wg: &self.wg });
        inner.counts.add(&schedule.counts);
        inner.why[why as usize] += 1;
        publish(&mut inner.counts, &mut inner.why);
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

impl<T> std::ops::Deref for Hooked<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        if let Some(s) = &self.sched {
            s.flush(Why::Command);
        }
        &self.raw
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
    tracing::info!("{}", report(&t, &w, unheld, secs.as_secs_f64()));
}

/// The census line: counts per second.
pub(crate) fn report(t: &Counts, why: &[u64; 4], unheld: u64, secs: f64) -> String {
    let per = |n: u64| n as f64 / secs.max(1e-9);
    let width = if t.levels == 0 { 0.0 } else { t.dispatches as f64 / t.levels as f64 };
    format!(
        "framec sched (LARP_FRAMEC_SCHED), per second over {secs:.1} s: {:.0} windows of {:.0} dispatches ({:.0} unknown, \
         {:.0} not held); title barrier calls {:.0} taken in, {:.0} recorded ({:.0} saved); {:.0} levels, mean width {width:.2}; \
         {:.0} dispatches moved; pipeline switches {:.0} in the title's order, {:.0} recorded; windows recorded at: \
         {:.0} another command, {:.0} a command not seen, {:.0} close, {:.0} full",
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
    )
}
