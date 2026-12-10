// SPDX-License-Identifier: GPL-3.0-or-later
//! T2: dead work. A backward liveness pass over the whole capture.
//!
//! Live after the last captured frame: everything (the next frame is not
//! on tape). Always live: CPU-readable memory (tape `cpu_readable`), what
//! the frame presents (present pseudo node reads it), query results, and
//! anything an unknown-access node could read (everything, at that point).
//! Only must-writes (clears, copies, resolves, the tape's `wf`) kill
//! liveness: a draw or dispatch only may write its spans. A node is dead
//! when every byte it may write is dead after it; it then reads nothing,
//! so its producers can die too (one backward pass is the fixpoint over
//! straight-line code). `first_order` repeats the pass with every node
//! kept, so the difference is what the iteration added.

use crate::ir::{Class, Dep, Ir};
use crate::spanmap::{SpanSet, span_bytes};

#[derive(Clone, Debug, Default)]
pub struct Dead {
    pub dead: Vec<bool>,
    /// Dead when every node is kept alive (no iteration).
    pub first_order: Vec<bool>,
    /// Dead bytes among each node's writes (also for live nodes).
    pub dead_bytes: Vec<u64>,
    pub write_bytes: Vec<u64>,
    /// Work nodes with no declared writes (not judged).
    pub no_writes: Vec<bool>,
}

/// Live bytes, as the set of bytes not live: after the end of the
/// capture or an unknown access everything is live until killed.
struct Live(SpanSet);

impl Live {
    fn all() -> Live {
        Live(SpanSet::new())
    }
    fn insert(&mut self, s: u64, e: u64) {
        self.0.remove(s, e);
    }
    fn kill(&mut self, s: u64, e: u64) {
        self.0.insert(s, e);
    }
    /// The parts of `[s, e)` that are not live.
    fn dead_parts(&self, s: u64, e: u64) -> Vec<(u64, u64)> {
        self.0.parts(s, e)
    }
}

fn pass(ir: &Ir, iterate: bool, d: &mut Dead) -> Vec<bool> {
    let n = ir.nodes.len();
    let mut dead = vec![false; n];
    let mut live = Live::all();
    for id in (0..n).rev() {
        let node = &ir.nodes[id];
        match node.class() {
            Class::Barrier => continue,
            Class::Present => {
                for &(s, e) in &node.r {
                    live.insert(s, e);
                }
                continue;
            }
            Class::Host => {
                for &(s, e) in &node.mw {
                    live.kill(s, e);
                }
                continue;
            }
            _ => {}
        }
        if node.u {
            live = Live::all();
            continue;
        }
        let mut dbytes = 0u64;
        for &(s, e) in &node.w {
            for (a, b) in live.dead_parts(s, e) {
                dbytes += (b - a) - ir.cpu_readable.covered(a, b);
            }
        }
        let wbytes = span_bytes(&node.w);
        if iterate {
            d.dead_bytes[id] = dbytes;
            d.write_bytes[id] = wbytes;
            d.no_writes[id] = node.w.is_empty() && node.class().is_work();
        }
        let side_effect = node.class() == Class::Query;
        if wbytes > 0 && dbytes == wbytes && !side_effect {
            dead[id] = true;
            if iterate {
                continue;
            }
        }
        for &(s, e) in &node.mw {
            if ir.cpu_readable.covered(s, e) == 0 {
                live.kill(s, e);
            } else {
                for (a, b) in ir.cpu_readable.missing(s, e) {
                    live.kill(a, b);
                }
            }
        }
        for &(s, e) in &node.r {
            live.insert(s, e);
        }
    }
    dead
}

pub fn analyze(ir: &Ir) -> Dead {
    let n = ir.nodes.len();
    let mut d = Dead {
        dead_bytes: vec![0; n],
        write_bytes: vec![0; n],
        no_writes: vec![false; n],
        ..Dead::default()
    };
    d.dead = pass(ir, true, &mut d);
    let mut scratch = Dead {
        dead_bytes: vec![0; n],
        write_bytes: vec![0; n],
        no_writes: vec![false; n],
        ..Dead::default()
    };
    d.first_order = pass(ir, false, &mut scratch);
    d
}

/// The later nodes that overwrote a dead node's bytes (its WAW successors).
pub fn killers(ir: &Ir, id: usize) -> Vec<usize> {
    let mut k: Vec<usize> = ir.succs[id]
        .iter()
        .map(|&e| &ir.edges[e as usize])
        .filter(|e| e.dep == Dep::Waw)
        .map(|e| e.to)
        .collect();
    k.sort();
    k.dedup();
    k
}
