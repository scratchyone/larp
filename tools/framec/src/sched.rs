// SPDX-License-Identifier: GPL-3.0-or-later
//! T3: global scheduling bounds per frame, from the exact dependences only
//! (title barriers and fences dropped; unknown-access nodes order against
//! everything through their edges).
//!
//! Reported per frame: dependence levels (ASAP, in edges), the width of
//! each level, the critical path in GPU time, serial sums per queue, and a
//! list-scheduling simulator under explicit, labelled models:
//! - `title`: the title's order on its own queues, one command at a time
//!   per queue, a drain of `drain_us` at each title barrier, other queues
//!   waiting through the exact dependences;
//! - `levels`: each node on its title queue, as soon as their dependences finish, a
//!   drain of `drain_us` after a same-queue dependence (none between draws
//!   ordered by the raster pipeline on a shared target, which also share a level), `width` commands at
//!   once (width 1 = still serial, only drains and order change);
//! - `async`: as `levels`, dispatches may also go to the async compute
//!   queue (cross-queue dependence costs `fence_us`);
//! - `graph`: a work-graph backend, one launch of `graph_launch_us` per
//!   dependence level holding all its dispatches, each dispatch's own
//!   launch/drain overhead `overhead_us` removed (draws stay as in `levels`).
//!   A model of such a backend, not a measurement.
//! The lower bound with unlimited width and free drains is the critical path.
//! CPU-side submission (larp's own translation time) is not modelled.

use crate::ir::{Class, Ir};
use crate::tape::Queue;
use crate::timing::Timing;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[derive(Clone, Debug)]
pub struct Params {
    pub drain_us: Vec<f64>,
    pub widths: Vec<usize>,
    pub fence_us: f64,
    pub graph_launch_us: f64,
    pub overhead_us: Vec<f64>,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            drain_us: vec![0.15, 0.5, 1.0, 2.0],
            widths: vec![1, 4, 16],
            fence_us: 10.0,
            graph_launch_us: 5.0,
            overhead_us: vec![0.0, 0.5, 1.0, 1.5],
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ModelResult {
    pub model: String,
    pub drain_us: f64,
    pub width: usize,
    pub overhead_us: f64,
    pub ms: f64,
}

#[derive(Clone, Debug, Default)]
pub struct FrameSched {
    pub f: u64,
    pub work_nodes: usize,
    pub title_barriers: usize,
    pub levels: usize,
    /// Histogram of level widths: [1, 2-3, 4-7, 8-15, 16-63, 64+].
    pub width_hist: [usize; 6],
    pub single_dispatch_levels: usize,
    pub dispatch_levels: usize,
    pub crit_ms: f64,
    pub sum_ms: f64,
    pub sum_direct_ms: f64,
    pub sum_compute_ms: f64,
    pub sum_copy_ms: f64,
    pub measured_drain_us: Option<f64>,
    pub models: Vec<ModelResult>,
    /// ASAP level of each work node (by node id; frame-local vec aligned with `nodes`).
    pub nodes: Vec<usize>,
    pub node_level: Vec<usize>,
}

struct Local {
    ids: Vec<usize>,
    dur: Vec<f64>,
    preds: Vec<Vec<usize>>,
    succs: Vec<Vec<usize>>,
    /// Per pred: ordered by the raster pipeline (no drain, same level).
    raster: Vec<Vec<bool>>,
    q: Vec<Queue>,
    class: Vec<Class>,
    /// Title barriers before each node on its queue since the previous node there.
    barrier_before: Vec<bool>,
    /// Queue position and fence vector clock of each node (the title's own sync).
    pos: Vec<u64>,
    vc: Vec<[u64; 3]>,
}

fn local(ir: &Ir, t: &Timing, fi: usize) -> Local {
    let range = ir.frame_nodes(fi);
    let mut idx = vec![usize::MAX; range.len()];
    let mut l = Local {
        ids: Vec::new(),
        dur: Vec::new(),
        preds: Vec::new(),
        succs: Vec::new(),
        raster: Vec::new(),
        q: Vec::new(),
        class: Vec::new(),
        barrier_before: Vec::new(),
        pos: Vec::new(),
        vc: Vec::new(),
    };
    let mut pending = [false; 3];
    for id in range.clone() {
        let n = &ir.nodes[id];
        if n.class() == Class::Barrier {
            pending[n.queue().slot().min(2)] = true;
            continue;
        }
        if !n.class().is_work() {
            continue;
        }
        idx[id - range.start] = l.ids.len();
        l.ids.push(id);
        l.dur.push(t.dur_us[id]);
        l.q.push(n.queue());
        l.class.push(n.class());
        let s = n.queue().slot().min(2);
        l.barrier_before.push(pending[s]);
        l.pos.push(n.pos);
        l.vc.push(n.vc);
        pending[s] = false;
    }
    l.preds = vec![Vec::new(); l.ids.len()];
    l.succs = vec![Vec::new(); l.ids.len()];
    l.raster = vec![Vec::new(); l.ids.len()];
    for (k, &id) in l.ids.iter().enumerate() {
        for &e in &ir.preds[id] {
            let from = ir.edges[e as usize].from;
            if range.contains(&from) {
                let p = idx[from - range.start];
                if p != usize::MAX {
                    let ro = ir.raster_ordered(from, id);
                    match l.preds[k].iter().position(|&x| x == p) {
                        Some(j) => l.raster[k][j] &= ro,
                        None => {
                            l.preds[k].push(p);
                            l.raster[k].push(ro);
                            l.succs[p].push(k);
                        }
                    }
                }
            }
        }
    }
    l
}

fn asap_levels(l: &Local) -> Vec<usize> {
    let mut lv = vec![0usize; l.ids.len()];
    for k in 0..l.ids.len() {
        lv[k] = l.preds[k]
            .iter()
            .zip(&l.raster[k])
            .map(|(&p, &ro)| lv[p] + !ro as usize)
            .max()
            .unwrap_or(0);
    }
    lv
}

fn critical_us(l: &Local) -> f64 {
    let mut fin = vec![0f64; l.ids.len()];
    let mut best = 0f64;
    for k in 0..l.ids.len() {
        let st = l.preds[k].iter().map(|&p| fin[p]).fold(0.0, f64::max);
        fin[k] = st + l.dur[k];
        best = best.max(fin[k]);
    }
    best
}

/// Remaining critical path from each node (for list-scheduling priority).
fn bottom_levels(l: &Local) -> Vec<f64> {
    let mut b = vec![0f64; l.ids.len()];
    for k in (0..l.ids.len()).rev() {
        b[k] = l.dur[k] + l.succs[k].iter().map(|&s| b[s]).fold(0.0, f64::max);
    }
    b
}

/// Title order: each queue runs its commands one at a time in order, a
/// drain at each title barrier, and waits only where the title's fences
/// make it wait (not on dependences the title left to luck or ordered
/// another way), plus `fence` per cross-queue wait.
fn sim_title(l: &Local, drain: f64, fence: f64) -> f64 {
    use std::collections::HashMap;
    let mut fin_at: [HashMap<u64, f64>; 3] = Default::default();
    let mut qfree = [0f64; 3];
    let mut seen = [[0u64; 3]; 3];
    let mut end = 0f64;
    for k in 0..l.ids.len() {
        let s = l.q[k].slot().min(2);
        let mut st = qfree[s];
        if l.barrier_before[k] {
            st += drain;
        }
        for o in 0..3 {
            if o != s && l.vc[k][o] > seen[s][o] {
                seen[s][o] = l.vc[k][o];
                // The latest node of queue `o` this one waits for, in this frame.
                if let Some(f) = (1..=l.vc[k][o])
                    .rev()
                    .take(64)
                    .find_map(|p| fin_at[o].get(&p))
                {
                    st = st.max(f + fence);
                }
            }
        }
        let f = st + l.dur[k];
        fin_at[s].insert(l.pos[k], f);
        qfree[s] = f;
        end = end.max(f);
    }
    end
}

/// List scheduling by remaining critical path, `width` commands at once per
/// queue. Each node stays on its title queue; with `any_queue`, dispatches
/// may also run on the direct or the async compute queue.
fn sim_list(l: &Local, drain: f64, width: usize, any_queue: bool, fence: f64, prio: &[f64]) -> f64 {
    let n = l.ids.len();
    let mut indeg: Vec<usize> = l.preds.iter().map(|p| p.len()).collect();
    let mut ready: BinaryHeap<(u64, Reverse<usize>)> = BinaryHeap::new();
    for k in 0..n {
        if indeg[k] == 0 {
            ready.push(((prio[k] * 1000.0) as u64, Reverse(k)));
        }
    }
    // Slots per queue: finish times.
    let mut slots: Vec<Vec<f64>> = vec![vec![0.0; width.max(1)]; 3];
    let mut fin = vec![0f64; n];
    let mut on = vec![0usize; n];
    let mut end = 0f64;
    while let Some((_, Reverse(k))) = ready.pop() {
        let mut best: Option<(f64, usize, usize)> = None;
        let own = l.q[k].slot().min(2);
        let allowed: &[usize] = if any_queue && l.class[k] == Class::Dispatch && own < 2 {
            &[0, 1]
        } else {
            std::slice::from_ref(&own)
        };
        for &q in allowed {
            let mut rd = 0f64;
            for (&p, &ro) in l.preds[k].iter().zip(&l.raster[k]) {
                rd = rd.max(
                    fin[p]
                        + if on[p] != q {
                            fence
                        } else if ro {
                            0.0
                        } else {
                            drain
                        },
                );
            }
            let (si, sf) = slots[q]
                .iter()
                .enumerate()
                .fold((0, f64::MAX), |b, (i, &f)| if f < b.1 { (i, f) } else { b });
            let st = rd.max(sf);
            if best.is_none_or(|b| st < b.0) {
                best = Some((st, q, si));
            }
        }
        let (st, q, si) = best.unwrap();
        fin[k] = st + l.dur[k];
        on[k] = q;
        slots[q][si] = fin[k];
        end = end.max(fin[k]);
        for &s in &l.succs[k] {
            indeg[s] -= 1;
            if indeg[s] == 0 {
                ready.push(((prio[s] * 1000.0) as u64, Reverse(s)));
            }
        }
    }
    end
}

/// Work-graph model: per level, one launch; dispatches of the level run
/// together (`width` at once) with their own overhead removed; other work
/// of the level runs serially after them.
fn sim_graph(
    l: &Local,
    levels: &[usize],
    nlev: usize,
    launch: f64,
    overhead: f64,
    width: usize,
) -> f64 {
    let mut sum = vec![0f64; nlev];
    let mut maxd = vec![0f64; nlev];
    let mut other = vec![0f64; nlev];
    let mut has = vec![false; nlev];
    for k in 0..l.ids.len() {
        let lv = levels[k];
        if l.class[k] == Class::Dispatch {
            let d = (l.dur[k] - overhead).max(0.0);
            sum[lv] += d;
            maxd[lv] = maxd[lv].max(d);
            has[lv] = true;
        } else {
            other[lv] += l.dur[k];
        }
    }
    (0..nlev)
        .map(|v| {
            other[v]
                + if has[v] {
                    launch + maxd[v].max(sum[v] / width.max(1) as f64)
                } else {
                    0.0
                }
        })
        .sum()
}

pub fn analyze(ir: &Ir, t: &Timing, p: &Params) -> Vec<FrameSched> {
    let mut out = Vec::new();
    for fi in 0..ir.frames.len() {
        let l = local(ir, t, fi);
        let lv = asap_levels(&l);
        let nlev = lv.iter().map(|&x| x + 1).max().unwrap_or(0);
        let mut width = vec![0usize; nlev];
        let mut dwidth = vec![0usize; nlev];
        for k in 0..l.ids.len() {
            width[lv[k]] += 1;
            if l.class[k] == Class::Dispatch {
                dwidth[lv[k]] += 1;
            }
        }
        let mut hist = [0usize; 6];
        for &w in &width {
            let b = match w {
                0..=1 => 0,
                2..=3 => 1,
                4..=7 => 2,
                8..=15 => 3,
                16..=63 => 4,
                _ => 5,
            };
            hist[b] += 1;
        }
        let range = ir.frame_nodes(fi);
        let mut bars: Vec<f64> = range
            .clone()
            .filter(|&id| ir.nodes[id].class() == Class::Barrier)
            .filter_map(|id| ir.nodes[id].dur_ns().map(|d| d as f64 / 1000.0))
            .collect();
        bars.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let measured_drain = if bars.is_empty() {
            None
        } else {
            Some(bars[bars.len() / 2])
        };
        let mut fs = FrameSched {
            f: ir.frames[fi].f,
            work_nodes: l.ids.len(),
            title_barriers: range
                .clone()
                .filter(|&id| ir.nodes[id].class() == Class::Barrier)
                .count(),
            levels: nlev,
            width_hist: hist,
            single_dispatch_levels: dwidth.iter().filter(|&&w| w == 1).count(),
            dispatch_levels: dwidth.iter().filter(|&&w| w > 0).count(),
            crit_ms: critical_us(&l) / 1000.0,
            sum_ms: l.dur.iter().sum::<f64>() / 1000.0,
            measured_drain_us: measured_drain,
            nodes: l.ids.clone(),
            node_level: lv.clone(),
            ..FrameSched::default()
        };
        for k in 0..l.ids.len() {
            let d = l.dur[k] / 1000.0;
            match l.q[k] {
                Queue::Compute => fs.sum_compute_ms += d,
                Queue::Copy => fs.sum_copy_ms += d,
                _ => fs.sum_direct_ms += d,
            }
        }
        let prio = bottom_levels(&l);
        let mut drains = p.drain_us.clone();
        if let Some(m) = measured_drain {
            if !drains.iter().any(|&d| (d - m).abs() < 1e-9) {
                drains.push(m);
            }
        }
        for &dr in &drains {
            fs.models.push(ModelResult {
                model: "title".into(),
                drain_us: dr,
                width: 1,
                overhead_us: 0.0,
                ms: sim_title(&l, dr, p.fence_us) / 1000.0,
            });
            for &w in &p.widths {
                fs.models.push(ModelResult {
                    model: "levels".into(),
                    drain_us: dr,
                    width: w,
                    overhead_us: 0.0,
                    ms: sim_list(&l, dr, w, false, p.fence_us, &prio) / 1000.0,
                });
                fs.models.push(ModelResult {
                    model: "async".into(),
                    drain_us: dr,
                    width: w,
                    overhead_us: 0.0,
                    ms: sim_list(&l, dr, w, true, p.fence_us, &prio) / 1000.0,
                });
            }
        }
        for &o in &p.overhead_us {
            for &w in &p.widths {
                fs.models.push(ModelResult {
                    model: "graph".into(),
                    drain_us: p.graph_launch_us,
                    width: w,
                    overhead_us: o,
                    ms: sim_graph(&l, &lv, nlev, p.graph_launch_us, o, w) / 1000.0,
                });
            }
        }
        out.push(fs);
    }
    out
}
