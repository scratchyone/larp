// SPDX-License-Identifier: GPL-3.0-or-later
//! Frame structure recognition: hashes of each frame's command structure at
//! three strengths, how often each recurs, and how often a guard on it
//! would miss between consecutive frames.
//!
//! - `exact`: everything recorded except timestamps and content hashes
//!   (kinds, programs, shapes, spans, root constants, submissions).
//! - `structure`: modulo argument values: queue, list boundaries, kind and
//!   programs in order (no shapes, spans or constants).
//! - `programs`: the multiset of (queue, kind, programs).
//! Per list, the `structure` hash of each host list, matched as a multiset
//! against the previous frame's lists: a per-list guard's hit rate (by
//! count and by GPU time).

use crate::fnv::Fnv;
use crate::ir::{Class, Ir};
use crate::timing::Timing;
use std::collections::{BTreeMap, HashMap};

/// Compiled frame programs a guard keeps (ping-pong targets alternate with period 2).
pub const KEEP: usize = 4;

#[derive(Clone, Debug, Default)]
pub struct FrameStructure {
    pub f: u64,
    pub exact: u64,
    pub structure: u64,
    pub programs: u64,
    pub lists: usize,
    /// Lists whose structure hash also occurs in the previous frame (multiset match).
    pub lists_recurring: usize,
    pub list_ms: f64,
    pub list_ms_recurring: f64,
    /// Largest (queue, kind, programs) count changes against the previous frame.
    pub top_changes: Vec<(String, i64)>,
}

#[derive(Clone, Debug, Default)]
pub struct Structure {
    pub frames: Vec<FrameStructure>,
    /// Distinct hashes over the capture, per strength.
    pub distinct: [usize; 3],
    /// Consecutive-frame guard misses, per strength (out of frames - 1).
    pub misses: [usize; 3],
    /// Misses of a guard that keeps the last `KEEP` programs (hash not among the previous KEEP frames').
    pub misses_keep: [usize; 3],
}

fn sig(n: &crate::ir::Node) -> String {
    format!("{} {} {}", n.queue().name(), n.kind, n.progs.join("+"))
}

pub fn analyze(ir: &Ir, t: &Timing) -> Structure {
    let mut st = Structure::default();
    let mut prev_lists: Option<HashMap<u64, usize>> = None;
    let mut prev_counts: Option<HashMap<String, i64>> = None;
    for fi in 0..ir.frames.len() {
        let (mut ex, mut sh) = (Fnv::new(), Fnv::new());
        let mut counts: HashMap<String, i64> = HashMap::new();
        let mut lists: BTreeMap<(u64, u64), (Fnv, f64)> = BTreeMap::new();
        let mut list_seq: Vec<(u64, u64)> = Vec::new();
        let mut last: Option<(u64, Option<usize>)> = None;
        for id in ir.frame_nodes(fi) {
            let n = &ir.nodes[id];
            if matches!(n.class(), Class::Host | Class::Present) {
                continue;
            }
            let key = (n.list, n.submit);
            if last != Some(key) {
                ex.str("|list");
                sh.str("|list");
                ex.u64(n.submit.map_or(u64::MAX, |s| s as u64));
                last = Some(key);
            }
            let s = sig(n);
            sh.str(&s);
            ex.str(&s);
            ex.str(&n.shape);
            for &(a, b) in n.r.iter().chain(n.w.iter()) {
                ex.u64(a);
                ex.u64(b);
            }
            ex.str(n.rc.as_deref().unwrap_or(""));
            ex.u64(n.u as u64);
            *counts.entry(s.clone()).or_default() += 1;
            let lk = (n.submit.map_or(u64::MAX, |s| s as u64), n.list);
            let e = lists.entry(lk).or_insert_with(|| {
                list_seq.push(lk);
                (Fnv::new(), 0.0)
            });
            e.0.str(&s);
            e.1 += t.share_ms[id];
        }
        let mut pm: Vec<(&String, &i64)> = counts.iter().collect();
        pm.sort();
        let mut ph = Fnv::new();
        for (k, v) in pm {
            ph.str(k);
            ph.u64(*v as u64);
        }
        let mut fs = FrameStructure {
            f: ir.frames[fi].f,
            exact: ex.finish(),
            structure: sh.finish(),
            programs: ph.finish(),
            ..Default::default()
        };
        let cur: Vec<(u64, f64)> = list_seq
            .iter()
            .map(|k| (lists[k].0.clone().finish(), lists[k].1))
            .collect();
        fs.lists = cur.len();
        fs.list_ms = cur.iter().map(|c| c.1).sum();
        if let Some(prev) = &prev_lists {
            let mut avail = prev.clone();
            for (h, ms) in &cur {
                if let Some(c) = avail.get_mut(h) {
                    if *c > 0 {
                        *c -= 1;
                        fs.lists_recurring += 1;
                        fs.list_ms_recurring += ms;
                    }
                }
            }
        }
        if let Some(pc) = &prev_counts {
            let mut ch: Vec<(String, i64)> = Vec::new();
            for (k, v) in &counts {
                let d = v - pc.get(k).copied().unwrap_or(0);
                if d != 0 {
                    ch.push((k.clone(), d));
                }
            }
            for (k, v) in pc {
                if !counts.contains_key(k) {
                    ch.push((k.clone(), -v));
                }
            }
            ch.sort_by_key(|(k, d)| (-d.abs(), k.clone()));
            ch.truncate(5);
            fs.top_changes = ch;
        }
        let mut m: HashMap<u64, usize> = HashMap::new();
        for (h, _) in &cur {
            *m.entry(*h).or_default() += 1;
        }
        prev_lists = Some(m);
        prev_counts = Some(counts);
        st.frames.push(fs);
    }
    for k in 0..3 {
        let hs: Vec<u64> = st
            .frames
            .iter()
            .map(|f| [f.exact, f.structure, f.programs][k])
            .collect();
        let mut d = hs.clone();
        d.sort();
        d.dedup();
        st.distinct[k] = d.len();
        st.misses[k] = hs.windows(2).filter(|w| w[0] != w[1]).count();
        st.misses_keep[k] = (1..hs.len())
            .filter(|&i| !hs[i.saturating_sub(KEEP)..i].contains(&hs[i]))
            .count();
    }
    st
}
