// SPDX-License-Identifier: GPL-3.0-or-later
//! T4: producer -> consumer pairs (in-frame RAW edges between GPU work) by
//! kind, and the bytes a locality-aware order would keep in L2.
//!
//! Reuse distance of an edge = bytes the frame touches (reads + writes,
//! summed per command, so an over-estimate of distinct bytes) strictly
//! between producer and consumer in the title's order. The edge is an L2
//! hit today when distance + its bytes fit in L2 (approximate LRU). It can
//! be made one when the consumer may legally run right after the producer:
//! every other dependence of the consumer comes no later than the producer.
//! Shape classes come from the tape only (grids), not from shader
//! footprints: `same_grid` (equal dispatch grids, the pointwise candidates),
//! `reduce` (consumer grid at most half the producer's), `expand`, and
//! kind pairs for everything else.

use crate::ir::{Class, Dep, Ir};
use crate::spanmap::span_bytes;
use crate::timing::Timing;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct Params {
    pub l2_bytes: u64,
    pub dram_gbs: f64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            l2_bytes: 48 << 20,
            dram_gbs: 896.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct PairEdge {
    pub from: usize,
    pub to: usize,
    pub bytes: u64,
    pub class: String,
    pub dist: u64,
    pub hit_now: bool,
    pub hoistable: bool,
    pub new_hit: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ClassStats {
    pub edges: usize,
    pub bytes: u64,
    pub hit_now_bytes: u64,
    pub new_hit_bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub struct FrameLocality {
    pub f: u64,
    pub by_class: BTreeMap<String, ClassStats>,
    pub raw_bytes: u64,
    pub hit_now_bytes: u64,
    pub new_hit_bytes: u64,
    /// DRAM read time the new hits would save at `dram_gbs` (estimate; upper bound
    /// assuming those reads are bandwidth-bound).
    pub est_saved_ms: f64,
    /// Dispatch->dispatch same-grid chains (single consumer, single producer).
    pub fusable_chains: usize,
    /// Bytes those chains pass producer -> consumer.
    pub fusable_bytes: u64,
    pub edges: Vec<PairEdge>,
    /// Draw->draw (and target clear->draw) edges inside one raster pass, left out above.
    pub in_pass_edges: usize,
    pub in_pass_bytes: u64,
}

fn grid_size(g: Option<[u64; 3]>) -> Option<u64> {
    g.map(|g| g[0].max(1) * g[1].max(1) * g[2].max(1))
}

fn classify(ir: &Ir, from: usize, to: usize) -> String {
    let (a, b) = (&ir.nodes[from], &ir.nodes[to]);
    if a.class() == Class::Dispatch && b.class() == Class::Dispatch {
        match (grid_size(a.grid), grid_size(b.grid)) {
            _ if a.grid.is_some() && a.grid == b.grid => "dispatch>dispatch same_grid".into(),
            (Some(x), Some(y)) if y * 2 <= x => "dispatch>dispatch reduce".into(),
            (Some(x), Some(y)) if x * 2 <= y => "dispatch>dispatch expand".into(),
            _ => "dispatch>dispatch other_grid".into(),
        }
    } else {
        format!("{}>{}", a.class().name(), b.class().name())
    }
}

pub fn analyze(ir: &Ir, _t: &Timing, p: &Params) -> Vec<FrameLocality> {
    let mut out = Vec::new();
    for fi in 0..ir.frames.len() {
        let range = ir.frame_nodes(fi);
        let mut prefix = vec![0u64; range.len() + 1];
        for (k, id) in range.clone().enumerate() {
            let n = &ir.nodes[id];
            let b = if n.class().is_work() {
                span_bytes(&n.r) + span_bytes(&n.w)
            } else {
                0
            };
            prefix[k + 1] = prefix[k] + b;
        }
        let mut fl = FrameLocality {
            f: ir.frames[fi].f,
            ..FrameLocality::default()
        };
        for id in range.clone() {
            let n = &ir.nodes[id];
            if !n.class().is_work() {
                continue;
            }
            let preds: Vec<_> = ir.preds[id]
                .iter()
                .map(|&e| ir.edges[e as usize])
                .filter(|e| range.contains(&e.from))
                .collect();
            for e in preds
                .iter()
                .filter(|e| e.dep == Dep::Raw && ir.nodes[e.from].class().is_work())
            {
                if ir.raster_ordered(e.from, id) {
                    fl.in_pass_edges += 1;
                    fl.in_pass_bytes += e.bytes;
                    continue;
                }
                let dist = prefix[id - range.start] - prefix[e.from - range.start + 1];
                let hit_now = dist + e.bytes <= p.l2_bytes;
                let hoistable = preds
                    .iter()
                    .all(|q| q.from <= e.from || !ir.nodes[q.from].class().is_work());
                let new_hit = !hit_now && hoistable && e.bytes <= p.l2_bytes;
                let class = classify(ir, e.from, id);
                let cs = fl.by_class.entry(class.clone()).or_default();
                cs.edges += 1;
                cs.bytes += e.bytes;
                if hit_now {
                    cs.hit_now_bytes += e.bytes;
                    fl.hit_now_bytes += e.bytes;
                }
                if new_hit {
                    cs.new_hit_bytes += e.bytes;
                    fl.new_hit_bytes += e.bytes;
                }
                fl.raw_bytes += e.bytes;
                fl.edges.push(PairEdge {
                    from: e.from,
                    to: id,
                    bytes: e.bytes,
                    class,
                    dist,
                    hit_now,
                    hoistable,
                    new_hit,
                });
            }
        }
        // Chains: a same-grid dispatch pair where the producer feeds only this
        // consumer and the consumer reads only this producer (in frame).
        let mut raw_out = vec![0usize; range.len()];
        let mut raw_in = vec![0usize; range.len()];
        for e in &fl.edges {
            raw_out[e.from - range.start] += 1;
            raw_in[e.to - range.start] += 1;
        }
        for e in &fl.edges {
            if e.class.ends_with("same_grid")
                && raw_out[e.from - range.start] == 1
                && raw_in[e.to - range.start] == 1
            {
                fl.fusable_chains += 1;
                fl.fusable_bytes += e.bytes;
            }
        }
        fl.est_saved_ms = fl.new_hit_bytes as f64 / (p.dram_gbs * 1e9) * 1e3;
        out.push(fl);
    }
    out
}
