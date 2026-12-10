//! [`SCEV`](super::SCEV): affine induction variables of natural loops.
//!
//! A header join is an induction variable `{s, +, k}` when every edge into
//! the loop from outside brings the same start `s` and every back edge
//! brings `join + k`, for one constant `k`: on pass `n` through the loop
//! (counted from 0 at each entry) it holds `s + n·k` (mod 2^32), and so
//! does every use of it in the loop's blocks, inner loops included.
//!
//! 1. **One join for one recurrence.** Two induction variables of one
//!    header with the same start on each edge from outside and the same
//!    step are equal on every pass, and the first stands for the second.
//!    The lowering counts each loop's passes in a join of its own
//!    (`lower::LOOP_LIMIT`, `{0, +, 1}`), and the title's own counter is
//!    very often that same recurrence: the pair costs a join, an add and a
//!    register through the loop, where one does. Of two of the same step
//!    whose constant starts are `d` apart, one every read of which adds a
//!    constant `c` to it (a counter read only by its own steps and limit)
//!    is the other plus `c + d`.
//! 2. **Passes a loop can make.** A block of the loop (in none of its inner
//!    loops) that every back edge's block lies below, and whose branch
//!    leaves the loop whenever a compare of an induction variable of known
//!    start (plus a constant) with a constant holds (the branch's condition
//!    itself, or a term of an `or`, `and`, `xor true` or `select` it is made
//!    of), bounds the passes: the first `n` at which that compare leaves is
//!    the last pass there can be. A compare of an induction variable with a
//!    constant in the loop's blocks that has one outcome on every pass
//!    `0..=n` is that outcome. The lowering's iteration limit
//!    (`lower::LOOP_LIMIT`) then goes from loops whose own count ends them
//!    first, and a title loop's selects of its unrolled
//!    register arrays lose the elements its passes never reach.
//!
//! The arithmetic is the module's own (32-bit, wrapping), followed pass by
//! pass up to [`PASSES`], so a count that wraps or a signed compare is
//! taken as it comes.

use super::super::{Bin, Module, Op, Term, V, for_each_operand, pred};
use super::{map_operands, resolve};

/// The most passes followed for a bound.
const PASSES: u64 = 1 << 16;

/// An induction variable: its starts (by the outside block they come from)
/// and its step.
struct Iv {
    join: u32,
    starts: Vec<(usize, V)>,
    step: u32,
}

/// A compare of `start + n·step + off` with `k` (`swapped`: `k` is the left
/// operand), as pass `n` sees it.
#[derive(Clone, Copy)]
struct Counted {
    pred: u8,
    swapped: bool,
    start: u32,
    step: u32,
    off: u32,
    k: u32,
}

impl Counted {
    fn at(&self, n: u64) -> bool {
        let x = self
            .start
            .wrapping_add(self.step.wrapping_mul(n as u32))
            .wrapping_add(self.off);
        let (a, b) = if self.swapped { (self.k, x) } else { (x, self.k) };
        match self.pred {
            pred::EQ => a == b,
            pred::NE => a != b,
            pred::IUGT => a > b,
            pred::IUGE => a >= b,
            pred::IULT => a < b,
            pred::IULE => a <= b,
            pred::SGT => (a as i32) > (b as i32),
            pred::SGE => (a as i32) >= (b as i32),
            pred::SLT => (a as i32) < (b as i32),
            _ => (a as i32) <= (b as i32),
        }
    }
}

impl Module {
    /// See the module documentation. Returns whether anything changed.
    pub(super) fn scev_loops(&mut self) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let (idom, depth, loops, order, preds) = self.natural_loops();
        if loops.iter().all(Vec::is_empty) {
            return false;
        }
        let doms = |a: usize, mut b: usize| -> bool {
            if a == usize::MAX || b == usize::MAX || idom[b] == usize::MAX && b != 0 {
                return false;
            }
            while depth[b] > depth[a] {
                b = idom[b];
                if b == usize::MAX {
                    return false;
                }
            }
            a == b
        };
        // The header of the smallest loop each block is in.
        let mut innermost = vec![usize::MAX; n];
        for &h in &order {
            for &b in &loops[h] {
                if innermost[b] == usize::MAX || loops[h].len() < loops[innermost[b]].len() {
                    innermost[b] = h;
                }
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut folds: Vec<(u32, bool)> = Vec::new();
        // (a join, the join it is a constant from, and that constant)
        let mut shifts: Vec<(u32, u32, u32)> = Vec::new();
        // Who reads each value, in the blocks reached (made when first asked for).
        let mut users: Option<Vec<Vec<u32>>> = None;
        let readers = |m: &Module| {
            let mut users: Vec<Vec<u32>> = vec![Vec::new(); m.insts.len()];
            for &b in &order {
                for &id in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                    for_each_operand(&m.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            users[u as usize].push(id);
                        }
                    });
                }
            }
            users
        };
        for &hdr in &order {
            let body = &loops[hdr];
            if body.is_empty() {
                continue;
            }
            let in_loop = |b: usize| body.binary_search(&b).is_ok();
            let mut latches: Vec<usize> = preds[hdr].iter().copied().filter(|&p| in_loop(p)).collect();
            latches.sort_unstable();
            latches.dedup();
            if latches.is_empty() || preds[hdr].iter().all(|&p| in_loop(p)) {
                continue;
            }

            let ivs = self.induction_variables(hdr, &in_loop);
            if ivs.is_empty() {
                continue;
            }
            // 1. one join for one recurrence
            let mut involved = vec![false; ivs.len()];
            for i in 1..ivs.len() {
                if let Some(j) = (0..i).find(|&j| {
                    repl[ivs[j].join as usize].is_none()
                        && ivs[j].step == ivs[i].step
                        && ivs[j].starts == ivs[i].starts
                }) {
                    repl[ivs[i].join as usize] = Some(V::Inst(ivs[j].join));
                    involved[i] = true;
                    involved[j] = true;
                }
            }
            let start = |iv: &Iv| -> Option<u32> {
                let (_, s0) = iv.starts.first()?;
                if iv.starts.iter().any(|(_, s)| s != s0) {
                    return None;
                }
                let (bits, s) = self.int_k(*s0)?;
                (bits == 32).then_some(s as u32)
            };
            // ... and of the same step from starts `d` apart, where every
            // read of the one that goes adds a constant to it
            for i in 0..ivs.len() {
                let Some(si) = start(&ivs[i]) else {
                    continue;
                };
                if involved[i]
                    || !users.get_or_insert_with(|| readers(self))[ivs[i].join as usize]
                        .iter()
                        .all(|&u| self.adds_constant(u, ivs[i].join))
                {
                    continue;
                }
                let Some(j) = (0..ivs.len()).find(|&j| {
                    j != i && !involved[j] && ivs[j].step == ivs[i].step && start(&ivs[j]).is_some()
                }) else {
                    continue;
                };
                let d = si.wrapping_sub(start(&ivs[j]).expect("known start"));
                shifts.push((ivs[i].join, ivs[j].join, d));
                involved[i] = true;
                involved[j] = true;
            }
            // 2. passes the loop can make
            let known: Vec<(u32, u32, u32)> = ivs
                .iter()
                .filter_map(|iv| Some((iv.join, start(iv)?, iv.step)))
                .collect();
            if known.is_empty() {
                continue;
            }
            let mut last: Option<u64> = None;
            // (the block an exiting block stays by, entered from it alone,
            // and the first pass that leaves there instead)
            let mut stays: Vec<(usize, u64)> = Vec::new();
            for &e in body {
                // (a block of an inner loop runs more than once a pass)
                if innermost[e] != hdr {
                    continue;
                }
                let Some(Term::CondBr(c, t, f)) = self.blocks[e].term else {
                    continue;
                };
                if in_loop(t) == in_loop(f) || !latches.iter().all(|&l| doms(e, l)) {
                    continue;
                }
                let mut facts = Vec::new();
                self.implied(c, !in_loop(t), 8, &mut facts);
                for (cmp, holds) in facts {
                    let Some(ct) = self.counted(cmp, &known, &repl) else {
                        continue;
                    };
                    if let Some(first) = (0..PASSES).find(|&p| ct.at(p) == holds) {
                        last = Some(last.map_or(first, |l| l.min(first)));
                        let stay = if in_loop(t) { t } else { f };
                        if preds[stay].iter().all(|&p| p == e) {
                            stays.push((stay, first));
                        }
                    }
                }
            }
            let Some(last) = last else {
                continue;
            };
            for &b in body {
                // the passes that reach `b`: `0..=hi`
                let mut hi = Some(last);
                for &(stay, first) in &stays {
                    if doms(stay, b) {
                        hi = match (hi, first.checked_sub(1)) {
                            (Some(h), Some(f)) => Some(h.min(f)),
                            _ => None,
                        };
                    }
                }
                let Some(hi) = hi else {
                    continue;
                };
                for &id in &self.blocks[b].body {
                    if repl[id as usize].is_some() || folds.iter().any(|&(f, _)| f == id) {
                        continue;
                    }
                    let Some(ct) = self.counted(id, &known, &repl) else {
                        continue;
                    };
                    let first = ct.at(0);
                    if (1..=hi).all(|p| ct.at(p) == first) {
                        folds.push((id, first));
                    }
                }
            }
        }
        if folds.is_empty() && shifts.is_empty() && repl.iter().all(Option::is_none) {
            return false;
        }
        let users = if shifts.is_empty() { Vec::new() } else { users.unwrap_or_else(|| readers(self)) };
        for &(id, v) in &folds {
            repl[id as usize] = Some(self.bool(v));
        }
        // `q + c` is `p + (c + d)`; `q` is read by nothing then.
        for &(q, p, d) in &shifts {
            let i32t = self.insts[q as usize].ty;
            for &u in &users[q as usize] {
                let Op::Bin(Bin::Add, x, y) = self.insts[u as usize].op else {
                    continue;
                };
                let c = if x == V::Inst(q) { y } else { x };
                let Some((32, c)) = self.int_k(c) else {
                    continue;
                };
                let k = self.k(i32t, 32, u64::from((c as u32).wrapping_add(d)));
                self.insts[u as usize].op = Op::Bin(Bin::Add, V::Inst(p), k);
            }
            repl[q as usize] = Some(V::Inst(p));
        }
        // Every read of a value replaced reads its replacement, and the
        // replaced joins and compares (read by nothing now) leave.
        for b in 0..n {
            let ids: Vec<u32> = self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied().collect();
            for id in ids {
                map_operands(&mut self.insts[id as usize].op, |v| resolve(&repl, v));
            }
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        for blk in &mut self.blocks {
            blk.phis.retain(|&id| repl[id as usize].is_none());
            blk.body.retain(|&id| repl[id as usize].is_none());
        }
        true
    }

    /// The `i32` joins of `hdr` that are induction variables, in the order
    /// the header holds them.
    fn induction_variables(&self, hdr: usize, in_loop: &dyn Fn(usize) -> bool) -> Vec<Iv> {
        let mut out = Vec::new();
        for &p in &self.blocks[hdr].phis {
            if self.int_bits(self.insts[p as usize].ty) != Some(32) {
                continue;
            }
            let Op::Phi(inc) = &self.insts[p as usize].op else {
                continue;
            };
            let mut step = None;
            let mut starts = Vec::new();
            let mut ok = true;
            for &(v, from) in inc {
                if in_loop(from) {
                    let k = match v {
                        V::Inst(a) => match self.insts[a as usize].op {
                            Op::Bin(Bin::Add, x, y) if x == V::Inst(p) => self.int_k(y),
                            Op::Bin(Bin::Add, x, y) if y == V::Inst(p) => self.int_k(x),
                            _ => None,
                        },
                        _ => None,
                    };
                    match (k, step) {
                        (Some((32, k)), None) => step = Some(k as u32),
                        (Some((32, k)), Some(s)) if s == k as u32 => {}
                        _ => ok = false,
                    }
                } else {
                    starts.push((from, v));
                }
            }
            starts.sort_unstable_by_key(|&(b, _)| b);
            starts.dedup();
            if let (true, Some(step), false) = (ok, step, starts.is_empty()) {
                out.push(Iv { join: p, starts, step });
            }
        }
        out
    }

    /// Whether `u` is `x + c` or `c + x` of an `i32` constant `c`.
    fn adds_constant(&self, u: u32, x: u32) -> bool {
        match self.insts[u as usize].op {
            Op::Bin(Bin::Add, a, b) if a == V::Inst(x) => matches!(self.int_k(b), Some((32, _))),
            Op::Bin(Bin::Add, a, b) if b == V::Inst(x) => matches!(self.int_k(a), Some((32, _))),
            _ => false,
        }
    }

    /// Compares `facts` whose outcome (`.1`) makes `c` hold `val`.
    fn implied(&self, c: V, val: bool, depth: u32, facts: &mut Vec<(u32, bool)>) {
        let V::Inst(i) = c else {
            return;
        };
        if depth == 0 || self.int_bits(self.insts[i as usize].ty) != Some(1) {
            return;
        }
        let one = |v: V| self.int_k(v).map(|(_, x)| x != 0);
        match self.insts[i as usize].op {
            Op::Cmp(..) => facts.push((i, val)),
            Op::Bin(Bin::Or, a, b) if val => {
                self.implied(a, true, depth - 1, facts);
                self.implied(b, true, depth - 1, facts);
            }
            Op::Bin(Bin::And, a, b) if !val => {
                self.implied(a, false, depth - 1, facts);
                self.implied(b, false, depth - 1, facts);
            }
            Op::Bin(Bin::Xor, a, b) => match (one(a), one(b)) {
                (_, Some(true)) => self.implied(a, !val, depth - 1, facts),
                (Some(true), _) => self.implied(b, !val, depth - 1, facts),
                _ => {}
            },
            // `s ? x : y`, one arm a constant: that arm's outcome, when it
            // is `val`, follows from `s` alone, and `val` also follows from
            // the other arm's `val`.
            Op::Select(s, x, y) => match (one(x), one(y)) {
                (Some(xv), _) if xv == val => {
                    self.implied(s, true, depth - 1, facts);
                    self.implied(y, val, depth - 1, facts);
                }
                (_, Some(yv)) if yv == val => {
                    self.implied(s, false, depth - 1, facts);
                    self.implied(x, val, depth - 1, facts);
                }
                _ => {}
            },
            _ => {}
        }
    }

    /// `id` as a compare of an induction variable of `known` (`(join,
    /// start, step)`), plus a constant, with a constant.
    fn counted(&self, id: u32, known: &[(u32, u32, u32)], repl: &[Option<V>]) -> Option<Counted> {
        let Op::Cmp(p, a, b) = self.insts[id as usize].op else {
            return None;
        };
        if !(pred::EQ..=pred::SLE).contains(&p) || self.int_bits(self.type_of(a)) != Some(32) {
            return None;
        }
        let affine = |v: V| -> Option<(u32, u32, u32)> {
            let iv = |v: V| {
                let V::Inst(j) = resolve(repl, v) else { return None };
                known.iter().find(|&&(join, ..)| join == j).map(|&(_, s, k)| (s, k))
            };
            if let Some((s, k)) = iv(v) {
                return Some((s, k, 0));
            }
            let V::Inst(i) = v else { return None };
            let (x, off) = match self.insts[i as usize].op {
                Op::Bin(Bin::Add, x, y) => match (self.int_k(x), self.int_k(y)) {
                    (_, Some((32, c))) => (x, c as u32),
                    (Some((32, c)), _) => (y, c as u32),
                    _ => return None,
                },
                Op::Bin(Bin::Sub, x, y) => (x, (self.int_k(y)?.1 as u32).wrapping_neg()),
                _ => return None,
            };
            let (s, k) = iv(x)?;
            Some((s, k, off))
        };
        let k32 = |v: V| self.int_k(v).filter(|&(bits, _)| bits == 32).map(|(_, x)| x as u32);
        let (swapped, (start, step, off), k) = match (affine(a), k32(b), affine(b), k32(a)) {
            (Some(f), Some(k), ..) => (false, f, k),
            (_, _, Some(f), Some(k)) => (true, f, k),
            _ => return None,
        };
        Some(Counted { pred: p, swapped, start, step, off, k })
    }
}
