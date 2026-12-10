//! D3D12 work graphs for runs of small compute dispatches
//! (`LARP_OPT_WORK_GRAPHS=1`, off unless set).
//!
//! The aim: a run of the title's small dispatches (skinning, particle
//! updates, buffer transforms, zero fills), which the host records as one
//! `Dispatch` each with a pipeline change between most of them, launched
//! as one `DispatchGraph` whose leaf nodes are those pipelines' shaders,
//! the title's barriers inside the run kept as joins on the GPU.
//!
//! What this module does today, with the switch on:
//! - logs the device's work graphs tier once ([`probe`]);
//! - plans every host list's dispatches into the clusters one graph launch
//!   could take ([`plan`]) and logs per frame how many dispatches those
//!   clusters hold, their levels and pipelines, and how often a cluster's
//!   shape repeats one already seen (a made graph runs again with new
//!   records; a new shape needs a new state object) ([`line`]).
//!
//! It changes no command: a work graph's nodes are shaders compiled for a
//! library (`lib_6_8`, `[Shader("node")]`), and the translator emits
//! `cs_6_x` programs, so no title shader can be a node yet. [`exec`]
//! holds the host side (state object, backing memory, `SetProgram`,
//! `DispatchGraph`) that `tools/wg-bench` runs on hardware.

pub mod exec;
pub mod plan;

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether `LARP_OPT_WORK_GRAPHS` asks for the planner: `1` or `on`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = asked(std::env::var("LARP_OPT_WORK_GRAPHS").ok().as_deref());
        if on {
            tracing::info!("perf: work graph planner (LARP_OPT_WORK_GRAPHS)");
        }
        on
    })
}

fn asked(value: Option<&str>) -> bool {
    value.map(str::trim).is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("on"))
}

/// Logs the device's work graphs tier, once, with the switch on.
pub(crate) fn probe(device: &ID3D12Device) {
    if !on() {
        return;
    }
    let tier = exec::tier(device);
    tracing::info!(
        tier = tier.0,
        supported = tier.0 >= D3D12_WORK_GRAPHS_TIER_1_0.0,
        "host device: work graphs tier (D3D12_OPTIONS21; 10 is tier 1.0)"
    );
}

/// What one host list's watch keeps: counters bumped on the hot paths
/// (relaxed, with the switch on only) and its planner, run at dispatches.
#[derive(Default)]
pub(crate) struct Watch {
    /// GPU work recorded ([`crate::host::HostList::note_gpu_work`]).
    work: AtomicU64,
    /// Barriers recorded.
    order: AtomicU64,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    planner: Option<plan::Planner>,
    /// `work` after the last dispatch was recorded, `order` when it was.
    work: u64,
    order: u64,
}

impl Watch {
    #[inline]
    pub(crate) fn worked(&self) {
        if on() {
            self.work.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn ordered(&self) {
        if on() {
            self.order.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// A dispatch of `pipeline` with `groups`, about to be recorded (its
    /// own GPU work not yet noted).
    pub(crate) fn dispatch(&self, pipeline: usize, groups: [u32; 3]) {
        if !on() {
            return;
        }
        let work = self.work.load(Ordering::Relaxed);
        let order = self.order.load(Ordering::Relaxed);
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut *s;
        let p = s.planner.get_or_insert_with(|| plan::Planner::new(plan::Limits::default()));
        if work != s.work {
            seen(p.work());
        }
        if order != s.order {
            p.barrier();
        }
        let n = groups.iter().map(|&g| u64::from(g)).product();
        seen(p.dispatch(pipeline as u64, n));
        s.order = order;
    }

    /// The dispatch [`Watch::dispatch`] saw is recorded, its own GPU work
    /// noted (or held in a batch): work noted since is someone else's.
    pub(crate) fn dispatched(&self) {
        if on() {
            self.state.lock().unwrap_or_else(|e| e.into_inner()).work = self.work.load(Ordering::Relaxed);
        }
    }

    /// The list is closed: its open cluster ends and its totals are kept.
    pub(crate) fn closed(&self) {
        if !on() {
            return;
        }
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut p) = s.planner.take() {
            seen(p.work());
            TOTALS.lock().unwrap_or_else(|e| e.into_inner()).0.add(&p.totals);
        }
        s.work = self.work.load(Ordering::Relaxed);
        s.order = self.order.load(Ordering::Relaxed);
    }
}

/// Totals since the last line, and the cluster shapes seen in the last
/// window and this one (the repeat rate of the next line).
static TOTALS: Mutex<(plan::Totals, Shapes)> = Mutex::new((
    plan::Totals { dispatches: 0, small: 0, clustered: 0, clusters: 0, flat: 0, levels: 0, pipelines: 0, cut: 0 },
    Shapes { now: None, before: None, repeats: 0, clusters: 0 },
));

struct Shapes {
    now: Option<std::collections::HashSet<u64>>,
    before: Option<std::collections::HashSet<u64>>,
    repeats: u64,
    clusters: u64,
}

fn seen(ended: Option<(plan::Cluster, plan::End)>) {
    let Some((c, _)) = ended else { return };
    let mut t = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    let s = &mut t.1;
    s.clusters += 1;
    let repeat = s.now.as_ref().is_some_and(|n| n.contains(&c.signature))
        || s.before.as_ref().is_some_and(|b| b.contains(&c.signature));
    s.repeats += u64::from(repeat);
    s.now.get_or_insert_with(Default::default).insert(c.signature);
}

/// The report's line, per frame over the last `frames`, with the switch on.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let (t, repeats, clusters, shapes) = {
        let mut g = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
        let t = std::mem::take(&mut g.0);
        let s = &mut g.1;
        let shapes = s.now.as_ref().map_or(0, |n| n.len());
        s.before = s.now.take();
        (t, std::mem::take(&mut s.repeats), std::mem::take(&mut s.clusters), shapes)
    };
    let f = |n: u64| n as f64 / frames;
    let per = |n: u64| if t.clusters == 0 { 0.0 } else { n as f64 / t.clusters as f64 };
    tracing::info!(
        "work graph planner, per frame: {:.1} dispatches, {:.1} small (<= {} groups), {:.1} of them in {:.1} clusters \
         a DispatchGraph could launch ({:.1} dispatches, {:.2} levels and {:.1} pipelines a cluster; {:.1} without a \
         barrier inside; {:.1} cut at the depth or size limit); {:.0}% of clusters repeat a shape seen this window or \
         the last ({} shapes this window)",
        f(t.dispatches),
        f(t.small),
        plan::Limits::default().tiny_groups,
        f(t.clustered),
        f(t.clusters),
        per(t.clustered),
        per(t.levels),
        per(t.pipelines),
        f(t.flat),
        f(t.cut),
        if clusters == 0 { 0.0 } else { 100.0 * repeats as f64 / clusters as f64 },
        shapes,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_is_opt_in() {
        assert!(!asked(None));
        assert!(!asked(Some("0")));
        assert!(!asked(Some("")));
        assert!(!asked(Some("off")));
        assert!(asked(Some("1")));
        assert!(asked(Some(" ON ")));
    }
}
