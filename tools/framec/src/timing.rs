// SPDX-License-Identifier: GPL-3.0-or-later
//! GPU time per node. From per-command timestamps when the tape has them;
//! otherwise from a cost model: median duration per (kind, programs) taken
//! from a timed tape or a `key,us` CSV (e.g. F11 gpuprof per program),
//! falling back to a per-class default, plus a fixed launch cost per
//! command (per-command timestamps distort tiny dispatches, so untimed
//! tapes are first-class).
//!
//! `share_ms` splits each instant of GPU busy time equally among the
//! commands running then, so it sums to busy time even with async overlap:
//! it is what removing a node could at most give back.

use crate::ir::{Class, Ir, Node};
use std::collections::HashMap;

pub fn cost_key(n: &Node) -> String {
    format!("{}|{}", n.kind, n.progs.join("+"))
}

#[derive(Clone, Debug, Default)]
pub struct CostModel {
    pub per_key: HashMap<String, f64>,
    /// Added to every modelled command (launch/drain), microseconds.
    pub launch_us: f64,
}

pub fn class_default_us(c: Class) -> f64 {
    match c {
        Class::Draw => 1.0,
        Class::Dispatch => 2.75,
        Class::Copy => 5.0,
        Class::Clear => 3.0,
        Class::Resolve => 10.0,
        Class::RtBuild => 50.0,
        Class::Layer => 20.0,
        Class::Query => 0.1,
        _ => 0.0,
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() { 0.0 } else { v[v.len() / 2] }
}

impl CostModel {
    /// Medians per key over the timed nodes of `ir`.
    pub fn from_ir(ir: &Ir) -> CostModel {
        let mut by: HashMap<String, Vec<f64>> = HashMap::new();
        for n in &ir.nodes {
            if let Some(d) = n.dur_ns() {
                if n.class().is_work() {
                    by.entry(cost_key(n)).or_default().push(d as f64 / 1000.0);
                }
            }
        }
        CostModel {
            per_key: by
                .into_iter()
                .map(|(k, mut v)| (k, median(&mut v)))
                .collect(),
            launch_us: 0.0,
        }
    }

    /// `key,us` lines (key = `kind|prog+prog`); `#` comments and a header allowed.
    pub fn load_csv(path: &std::path::Path) -> Result<CostModel, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut m = CostModel::default();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = line.rsplit_once(',') {
                if let Ok(us) = v.trim().parse::<f64>() {
                    m.per_key.insert(k.trim().to_string(), us);
                }
            }
        }
        Ok(m)
    }

    pub fn us(&self, n: &Node) -> f64 {
        if !n.class().is_work() {
            return 0.0;
        }
        self.per_key
            .get(&cost_key(n))
            .copied()
            .unwrap_or_else(|| class_default_us(n.class()))
            + self.launch_us
    }
}

#[derive(Clone, Debug, Default)]
pub struct Timing {
    /// Duration per node, microseconds (measured or modelled).
    pub dur_us: Vec<f64>,
    /// Exclusive share of busy GPU time per node, ms.
    pub share_ms: Vec<f64>,
    /// Whether node durations came from timestamps.
    pub measured: Vec<bool>,
    /// Per frame: union of busy intervals (ms), first-begin to last-end (ms), sum of durations (ms).
    pub frame_busy_ms: Vec<f64>,
    pub frame_span_ms: Vec<f64>,
    pub frame_sum_ms: Vec<f64>,
    /// Fraction of work nodes with timestamps.
    pub timed_fraction: f64,
}

/// Times every node: timestamps where present, else `model` (if none, the
/// tape's own timed nodes, then class defaults).
pub fn time(ir: &Ir, model: Option<&CostModel>) -> Timing {
    let own;
    let model = match model {
        Some(m) => m,
        None => {
            own = CostModel::from_ir(ir);
            &own
        }
    };
    let n = ir.nodes.len();
    let mut t = Timing {
        dur_us: vec![0.0; n],
        share_ms: vec![0.0; n],
        measured: vec![false; n],
        ..Timing::default()
    };
    let (mut work, mut timed) = (0usize, 0usize);
    for (fi, fr) in ir.frames.iter().enumerate() {
        let _ = fi;
        let mut ev: Vec<(u64, i32, usize)> = Vec::new();
        let mut sum = 0.0;
        let mut untimed_ms = 0.0;
        let (mut lo, mut hi) = (u64::MAX, 0u64);
        for id in fr.first..fr.end {
            let node = &ir.nodes[id];
            if node.class().is_work() {
                work += 1;
            }
            match node.ts {
                Some((b, e))
                    if e >= b && node.class() != Class::Host && node.class() != Class::Present =>
                {
                    t.dur_us[id] = (e - b) as f64 / 1000.0;
                    t.measured[id] = true;
                    if node.class().is_work() {
                        timed += 1;
                    }
                    if e > b {
                        ev.push((b, 1, id));
                        ev.push((e, -1, id));
                    }
                    lo = lo.min(b);
                    hi = hi.max(e);
                }
                _ => {
                    t.dur_us[id] = model.us(node);
                    t.share_ms[id] = t.dur_us[id] / 1000.0;
                    untimed_ms += t.share_ms[id];
                }
            }
            sum += t.dur_us[id] / 1000.0;
        }
        // Sweep: acc(t) = integral of 1/active; share = acc(end) - acc(start).
        ev.sort_by_key(|&(x, d, _)| (x, d));
        let mut start_acc: HashMap<usize, f64> = HashMap::new();
        let (mut acc, mut active, mut last, mut busy) = (0.0f64, 0i64, 0u64, 0u64);
        for (x, d, id) in ev {
            if active > 0 {
                acc += (x - last) as f64 / active as f64;
                busy += x - last;
            }
            last = x;
            if d > 0 {
                start_acc.insert(id, acc);
                active += 1;
            } else {
                let s = start_acc.remove(&id).unwrap_or(acc);
                t.share_ms[id] = (acc - s) / 1e6;
                active -= 1;
            }
        }
        t.frame_busy_ms.push(busy as f64 / 1e6 + untimed_ms);
        t.frame_span_ms
            .push(if hi > lo { (hi - lo) as f64 / 1e6 } else { 0.0 } + untimed_ms);
        t.frame_sum_ms.push(sum);
    }
    t.timed_fraction = if work > 0 {
        timed as f64 / work as f64
    } else {
        0.0
    };
    t
}
