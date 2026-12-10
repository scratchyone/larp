//! [`LEGACY_LANE`](super::LEGACY_LANE): the legacy multiply's guarded fast lane.
//!
//! The console's legacy multiplies (`0 × anything = +0`) lower as
//! `select(a == 0 || b == 0, +0.0, a * b)`. In a block, the guarded selects
//! together with the pure work that reads them form a region. The region runs
//! once with every such select replaced by its product, while the tested
//! factors are folded into `m = umin(m, bits(x) << 1)`. When `m >= 0x01000000`
//! every tested factor `x` has `|x| >= FLT_MIN` (NaN and infinity included),
//! so no compare `x == 0` holds in any denormal mode and each select would
//! have picked its product. Then the region's results are those of the
//! original instructions, bit for bit. Otherwise the lane runs the original
//! region (the slow side, the instructions as they were) and the join takes
//! its values. Only arithmetic, compares, selects, casts, parts of results and
//! `dx.op` calls with no effect that read no other lane enter a region, so
//! running its fast side first and then the slow side changes nothing else.
//! Both sides give every lane the same bits, so a helper lane that a later
//! derivative reads has the value it had before.
//!
//! The integer form of the minimum does not depend on how the host orders NaN
//! or signed zeros in a float minimum.

use std::collections::{HashMap, HashSet};

use super::super::{Bin, Cast, Module, Op, Term, V, for_each_operand, pred};
use super::{Effect, map_operands, successors};

/// Rounds over the module (each takes at most one region out of a block).
const ROUNDS: usize = 64;

/// Per-module counts of what [`Module::legacy_lane`] did.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LaneCounts {
    /// Legacy multiply guards (`select(x == 0 [|| y == 0], +0.0, a * b)`) in reached code before.
    pub guards: u32,
    /// Guards moved into a region (absent from its fast side).
    pub laned: u32,
    pub regions: u32,
    /// Instructions of the fast sides as the original code had them (region work, guard
    /// conditions and selects).
    pub before: u32,
    /// Instructions of the fast sides as made (work, accumulator, final compare).
    pub after: u32,
    /// The same, counting a bitcast as free (it is no instruction on the GPU).
    pub before_alu: u32,
    pub after_alu: u32,
    /// Distinct factors the accumulators read.
    pub factors: u32,
    /// Guards left out: a tested constant; behind an effect in their block (next round's);
    /// in a region the lane would not make cheaper.
    pub skip_const: u32,
    pub skip_unprofitable: u32,
    /// Selects of `+0.0` and a product whose condition is not a zero test of its factors.
    pub unmatched: u32,
    /// Instructions in reached blocks before the pass, after it, and after it outside the
    /// slow sides (what a lane that takes every fast side runs through, at most).
    pub total_before: u32,
    pub total_after: u32,
    pub fast_path: u32,
    /// The same three without bitcasts (no instruction on the GPU).
    pub total_before_alu: u32,
    pub total_after_alu: u32,
    pub fast_path_alu: u32,
}

thread_local! {
    static LAST: std::cell::Cell<Option<LaneCounts>> = const { std::cell::Cell::new(None) };
}

/// The counts of the last module [`Module::legacy_lane`] ran over on this thread.
pub fn last_counts() -> Option<LaneCounts> {
    LAST.take()
}

pub(in crate::emit::bitcode) struct Guard {
    prod: V,
    pub(in crate::emit::bitcode) tested: Vec<V>,
}

impl Module {
    /// The values a guard's condition tests against zero: an `or` tree of `x == 0.0`.
    fn zero_tests(&self, c: V, out: &mut Vec<V>, nodes: &mut Vec<u32>) -> bool {
        let V::Inst(i) = c else { return false };
        match self.insts[i as usize].op {
            Op::Cmp(pred::OEQ, x, z) | Op::Cmp(pred::OEQ, z, x)
                if self.float_k(z).is_some_and(|k| k.to_bits() == 0)
                    && self.float_k(x).is_none() =>
            {
                nodes.push(i);
                out.push(x);
                true
            }
            Op::Bin(Bin::Or, a, b) => {
                nodes.push(i);
                self.zero_tests(a, out, nodes) && self.zero_tests(b, out, nodes)
            }
            _ => false,
        }
    }

    /// `select(x == 0 [|| y == 0], +0.0, a * b)`, the tested values a factor each.
    pub(in crate::emit::bitcode) fn legacy_guard(&self, id: u32) -> Option<(Guard, Vec<u32>)> {
        let Op::Select(c, t, f) = self.insts[id as usize].op else {
            return None;
        };
        if self.float_k(t).map(f32::to_bits) != Some(0) || self.float_k(t).is_none() {
            return None;
        }
        let V::Inst(p) = f else { return None };
        let Op::Bin(Bin::Mul, a, b) = self.insts[p as usize].op else {
            return None;
        };
        if self.type_of(f) != self.ty_f32? {
            return None;
        }
        let (mut tested, mut nodes) = (Vec::new(), Vec::new());
        if !self.zero_tests(c, &mut tested, &mut nodes) {
            return None;
        }
        if tested.iter().any(|&x| x != a && x != b) {
            return None;
        }
        tested.dedup();
        Some((
            Guard {
                prod: f,
                tested,
            },
            nodes,
        ))
    }

    /// Legacy multiply guards in reached code.
    pub(crate) fn count_legacy_guards(&self) -> u32 {
        let reached = self.reached();
        self.blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| reached[*b])
            .flat_map(|(_, blk)| &blk.body)
            .filter(|&&i| self.legacy_guard(i).is_some())
            .count() as u32
    }

    /// `select(c, +0.0, x * y)` with `c` not a zero test of `x` or `y`.
    fn count_unmatched_zero_selects(&self) -> u32 {
        let reached = self.reached();
        let mut n = 0;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if let Op::Select(_, t, V::Inst(p)) = self.insts[i as usize].op
                    && self.float_k(t).map(f32::to_bits) == Some(0)
                    && matches!(self.insts[p as usize].op, Op::Bin(Bin::Mul, ..))
                    && self.legacy_guard(i).is_none()
                {
                    n += 1;
                    if std::env::var_os("LANE_DEBUG").is_some() {
                        let Op::Select(c, ..) = self.insts[i as usize].op else {
                            unreachable!()
                        };
                        if let V::Inst(ci) = c {
                            eprintln!("unmatched cond {:?}", self.insts[ci as usize].op);
                        }
                    }
                }
            }
        }
        n
    }

    /// Splits every block's guarded legacy multiplies into a fast lane and an exact
    /// fallback ([`LEGACY_LANE`](super::LEGACY_LANE)).
    pub(crate) fn legacy_lane(&mut self) -> bool {
        let mut counts = LaneCounts {
            guards: self.count_legacy_guards(),
            ..Default::default()
        };
        counts.unmatched = self.count_unmatched_zero_selects();
        let body_count = |m: &Module, skip: &HashSet<usize>, alu: bool| {
            let reached = m.reached();
            m.blocks
                .iter()
                .enumerate()
                .filter(|(b, _)| reached[*b] && !skip.contains(b))
                .flat_map(|(_, k)| &k.body)
                .filter(|&&i| !alu || !matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
                .count() as u32
        };
        counts.total_before = body_count(self, &HashSet::new(), false);
        counts.total_before_alu = body_count(self, &HashSet::new(), true);
        let effects = self.effects();
        let movable_call: Vec<bool> = self
            .funcs
            .iter()
            .zip(&effects)
            .map(|(f, e)| {
                let Some(name) = f.name.strip_prefix("dx.op.") else {
                    return false;
                };
                *e == Effect::Pure
                    && ![
                        "deriv",
                        "eval",
                        "quad",
                        "wave",
                        "calculateLOD",
                        "isHelperLane",
                        "attributeAtVertex",
                        "createHandle",
                        "annotateHandle",
                    ]
                    .iter()
                    .any(|p| name.starts_with(p))
            })
            .collect();
        let mut changed = false;
        let mut done: HashSet<usize> = HashSet::new();
        let mut slows: HashSet<usize> = HashSet::new();
        for _ in 0..ROUNDS {
            let reached = self.reached();
            let mut any = false;
            for b in 0..self.blocks.len() {
                if !reached[b] || done.contains(&b) {
                    continue;
                }
                match self.lane_block(b, &movable_call, &mut counts) {
                    Some(slow) => {
                        done.insert(slow);
                        slows.insert(slow);
                        any = true;
                        changed = true;
                    }
                    None => {
                        done.insert(b);
                    }
                }
            }
            if !any {
                break;
            }
        }
        if changed {
            self.drop_dead_insts();
        }
        counts.total_after = body_count(self, &HashSet::new(), false);
        counts.fast_path = body_count(self, &slows, false);
        counts.total_after_alu = body_count(self, &HashSet::new(), true);
        counts.fast_path_alu = body_count(self, &slows, true);
        LAST.set(Some(counts));
        changed
    }

    fn pure_op(&self, op: &Op, movable_call: &[bool]) -> bool {
        match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => movable_call[*f as usize],
            _ => false,
        }
    }

    /// One region out of block `b`; returns the slow block made.
    fn lane_block(
        &mut self,
        b: usize,
        movable_call: &[bool],
        counts: &mut LaneCounts,
    ) -> Option<usize> {
        let body = self.blocks[b].body.clone();
        let mut guards: HashMap<u32, Guard> = HashMap::new();
        let mut cond_nodes: Vec<u32> = Vec::new();
        for &id in &body {
            if let Some((g, nodes)) = self.legacy_guard(id) {
                // A tested constant decides the guard: zero always fires, a normal never does
                // (`FINITE_MUL` has those); keep any guard on a constant out.
                if g.tested.iter().any(|&x| self.float_k(x).is_some()) {
                    counts.skip_const += 1;
                    continue;
                }
                cond_nodes.extend(nodes);
                guards.insert(id, g);
            }
        }
        if guards.is_empty() {
            return None;
        }
        // The region: guards and the pure work reading them, up to the first effect that reads one.
        let mut in_s: HashSet<u32> = HashSet::new();
        let mut cut = body.len();
        for (k, &id) in body.iter().enumerate() {
            let mut reads = false;
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(i) = v
                    && in_s.contains(&i)
                {
                    reads = true;
                }
            });
            if guards.contains_key(&id) || reads {
                if self.pure_op(&self.insts[id as usize].op, movable_call) {
                    in_s.insert(id);
                } else {
                    cut = k;
                    break;
                }
            }
        }
        let laned: Vec<u32> = body[..cut]
            .iter()
            .copied()
            .filter(|i| guards.contains_key(i))
            .collect();
        if laned.is_empty() {
            return None;
        }
        // Users of every instruction, module-wide.
        let mut users: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut outside: HashSet<u32> = HashSet::new();
        for (bb, blk) in self.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(i) = v {
                        users.entry(i).or_default().push(id);
                        if bb != b || blk.phis.contains(&id) {
                            outside.insert(i);
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(i), _, _)) = blk.term {
                outside.insert(i);
            }
        }
        // Guard conditions read only by guards of this block (laned now or in a later round) or
        // each other die once those guards are laned: the slow side reads clones of them.
        let laned_set: HashSet<u32> = laned.iter().copied().collect();
        let mut cond: HashSet<u32> = cond_nodes.iter().copied().collect();
        loop {
            let drop: Vec<u32> = cond
                .iter()
                .copied()
                .filter(|i| {
                    outside.contains(i)
                        || users.get(i).is_some_and(|us| {
                            us.iter()
                                .any(|u| !laned_set.contains(u) && !cond.contains(u))
                        })
                })
                .collect();
            if drop.is_empty() {
                break;
            }
            for i in drop {
                cond.remove(&i);
            }
        }
        let mut trees: HashMap<u32, Vec<u32>> = HashMap::new();
        for &g in &laned {
            let Op::Select(c, ..) = self.insts[g as usize].op else {
                unreachable!()
            };
            let (mut t, mut nodes) = (Vec::new(), Vec::new());
            self.zero_tests(c, &mut t, &mut nodes);
            nodes.reverse();
            trees.insert(g, nodes);
        }
        let dying: HashSet<u32> = trees
            .values()
            .flatten()
            .copied()
            .filter(|i| cond.contains(i))
            .collect();
        // Distinct factors, as the fast side has them.
        let mut factors: Vec<V> = Vec::new();
        for &g in &laned {
            for &x in &guards[&g].tested {
                if !factors.contains(&x) {
                    factors.push(x);
                }
            }
        }
        let region: Vec<u32> = body[..cut]
            .iter()
            .copied()
            .filter(|i| in_s.contains(i))
            .collect();
        let is_bitcast =
            |m: &Module, i: u32| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _));
        // Conditions in the region die on its fast side too; those before it, on both.
        let dying_in = dying.iter().filter(|i| in_s.contains(i)).count();
        let before = (region.len() + dying.len() - dying_in) as u32;
        let before_alu = before - region.iter().filter(|&&i| is_bitcast(self, i)).count() as u32;
        let work = (region.len() - laned.len() - dying_in) as u32;
        let work_alu = work - region.iter().filter(|&&i| is_bitcast(self, i)).count() as u32;
        let nf = factors.len() as u32;
        // bitcast, shl, umin per factor (the first no umin), one compare.
        let after = work + 3 * nf - 1 + 1;
        let after_alu = work_alu + 2 * nf - 1 + 1;
        if after_alu >= before_alu {
            counts.skip_unprofitable += laned.len() as u32;
            if std::env::var_os("LANE_DEBUG").is_some() {
                eprintln!(
                    "unprofitable: guards {} work {} conds {} factors {} region {}",
                    laned.len(),
                    work,
                    dying.len(),
                    nf,
                    region.len()
                );
            }
            return None;
        }
        // Build: the fast side stays in `b`, the slow side is `slow`, `join` takes the tail.
        let slow = self.new_block();
        let join = self.new_block();
        let head: Vec<u32> = body[..cut]
            .iter()
            .copied()
            .filter(|i| !in_s.contains(i))
            .collect();
        let tail: Vec<u32> = body[cut..].to_vec();
        self.blocks[b].body = head;
        let mut map: HashMap<u32, V> = HashMap::new();
        for &id in &region {
            if let Some(g) = guards.get(&id).filter(|_| laned_set.contains(&id)) {
                let p = match g.prod {
                    V::Inst(p) => map.get(&p).copied().unwrap_or(g.prod),
                    v => v,
                };
                map.insert(id, p);
                continue;
            }
            let mut op = self.insts[id as usize].op.clone();
            map_operands(&mut op, |v| match v {
                V::Inst(i) => map.get(&i).copied().unwrap_or(v),
                v => v,
            });
            let ty = self.insts[id as usize].ty;
            let n = self.insts.len() as u32;
            self.insts.push(super::super::Inst { ty, op });
            self.blocks[b].body.push(n);
            map.insert(id, V::Inst(n));
        }
        let i32t = self.int(32);
        let umin_ty = self.func_ty(i32t, vec![i32t, i32t, i32t]);
        let umin = self.function(
            "dx.op.binary.i32",
            umin_ty,
            Some(super::super::Attr::ReadNone),
            false,
        );
        let k40 = self.i32(40);
        let one = self.i32(1);
        let mut acc: Option<V> = None;
        for &x in &factors {
            let fx = match x {
                V::Inst(i) => map.get(&i).copied().unwrap_or(x),
                v => v,
            };
            let bits = self.cast(b, Cast::Bitcast, fx, i32t);
            let sh = self.bin(b, Bin::Shl, bits, one);
            acc = Some(match acc {
                None => sh,
                Some(m) => self.call(b, umin, vec![k40, m, sh]),
            });
        }
        let lim = self.i32(0x0100_0000);
        let ok = self.cmp(b, pred::IUGE, acc.expect("a factor"), lim);
        let term = self.blocks[b].term.take();
        self.blocks[b].term = Some(Term::CondBr(ok, join, slow));
        // The slow side: the region as it was, each laned guard reading its own clone of its
        // condition (the originals die with their last guard).
        let mut slow_body: Vec<u32> = Vec::new();
        let mut cloned: HashMap<u32, V> = HashMap::new();
        for &id in &region {
            if let Some(nodes) = trees.get(&id) {
                for &n in nodes {
                    if cloned.contains_key(&n) {
                        continue;
                    }
                    let mut op = self.insts[n as usize].op.clone();
                    map_operands(&mut op, |v| match v {
                        V::Inst(i) => cloned.get(&i).copied().unwrap_or(v),
                        v => v,
                    });
                    let ty = self.insts[n as usize].ty;
                    let c = self.insts.len() as u32;
                    self.insts.push(super::super::Inst { ty, op });
                    slow_body.push(c);
                    cloned.insert(n, V::Inst(c));
                }
                if let Op::Select(c, _, _) = &mut self.insts[id as usize].op
                    && let V::Inst(ci) = *c
                {
                    *c = cloned[&ci];
                }
            }
            slow_body.push(id);
        }
        let slow_conds: Vec<u32> = slow_body
            .iter()
            .copied()
            .filter(|i| !in_s.contains(i))
            .collect();
        self.blocks[slow].body = slow_body;
        self.blocks[slow].term = Some(Term::Br(join));
        // Joins for region values read past it.
        let mut phi_of: HashMap<u32, V> = HashMap::new();
        for &id in &region {
            let read_past = outside.contains(&id)
                || users
                    .get(&id)
                    .is_some_and(|us| us.iter().any(|u| !in_s.contains(u)))
                || matches!(term, Some(Term::CondBr(V::Inst(i), _, _)) if i == id);
            if !read_past {
                continue;
            }
            let ty = self.insts[id as usize].ty;
            let ph = self.phi(join, ty);
            let V::Inst(pi) = ph else { unreachable!() };
            self.insts[pi as usize].op = Op::Phi(vec![(map[&id], b), (V::Inst(id), slow)]);
            phi_of.insert(id, ph);
        }
        let joins: HashSet<u32> = self.blocks[join].phis.iter().copied().collect();
        let skip: HashSet<u32> = region
            .iter()
            .chain(&slow_conds)
            .copied()
            .chain(joins.iter().copied())
            .collect();
        let fast_new: HashSet<u32> = self.blocks[b].body.iter().copied().collect();
        let rename = |v: V| match v {
            V::Inst(i) => phi_of.get(&i).copied().unwrap_or(v),
            v => v,
        };
        for bb in 0..self.blocks.len() {
            if bb == slow {
                continue;
            }
            let ids: Vec<u32> = self.blocks[bb]
                .phis
                .iter()
                .chain(&self.blocks[bb].body)
                .copied()
                .collect();
            for id in ids {
                if skip.contains(&id) || (bb == b && fast_new.contains(&id)) {
                    continue;
                }
                map_operands(&mut self.insts[id as usize].op, rename);
            }
            if bb != b
                && let Some(Term::CondBr(c, t, f)) = self.blocks[bb].term
            {
                self.blocks[bb].term = Some(Term::CondBr(rename(c), t, f));
            }
        }
        for &t in &tail {
            map_operands(&mut self.insts[t as usize].op, rename);
        }
        let term = match term {
            Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(rename(c), t, f)),
            t => t,
        };
        for &s in successors(term).iter() {
            for k in 0..self.blocks[s].phis.len() {
                let p = self.blocks[s].phis[k];
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut().filter(|x| x.1 == b) {
                        x.1 = join;
                    }
                }
            }
        }
        self.blocks[join].body = tail;
        self.blocks[join].term = term;
        counts.laned += laned.len() as u32;
        counts.regions += 1;
        counts.before += before;
        counts.after += after;
        counts.before_alu += before_alu;
        counts.after_alu += after_alu;
        counts.factors += nf;
        Some(slow)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Bin, Module, Term, Ty, V, pred};
    use crate::emit::bitcode::compiler::differential::{Options, verify_pass, verify_pass_with};

    fn mk() -> (Module, usize, Ty) {
        let mut m = Module::default();
        let f32t = m.float();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        m.blocks[b].term = Some(Term::Ret);
        (m, b, f32t)
    }

    fn legacy(m: &mut Module, b: usize, a: V, x: V) -> V {
        let p = m.bin(b, Bin::Mul, a, x);
        let zero = m.f32(0);
        let az = m.cmp(b, pred::OEQ, a, zero);
        let xz = m.cmp(b, pred::OEQ, x, zero);
        let z = m.bin(b, Bin::Or, az, xz);
        m.select(b, z, zero, p)
    }

    fn unknown(m: &mut Module, f32t: Ty, name: &str) -> V {
        let b = 0;
        let ft = m.func_ty(f32t, vec![]);
        let f = m.function(name, ft, Some(Attr::ReadOnly), false);
        m.call(b, f, vec![])
    }

    fn sink(m: &mut Module, b: usize, f32t: Ty, v: V) {
        let void = m.void();
        let ft = m.func_ty(void, vec![f32t]);
        let f = m.function("sink", ft, None, false);
        m.call(b, f, vec![v]);
    }

    /// A scalar times a vector, then the products times each other and added: the shared
    /// factor makes the lane cheaper than the guards, and narrow inputs (zeros, denormals,
    /// infinities, NaNs among the bit patterns) take both sides.
    fn scaled(m: &mut Module, b: usize, f32t: Ty) {
        let s = unknown(m, f32t, "s");
        let xs: Vec<V> = (0..4).map(|k| unknown(m, f32t, &format!("x{k}"))).collect();
        let ps: Vec<V> = xs.iter().map(|&x| legacy(m, b, s, x)).collect();
        let q = legacy(m, b, ps[0], ps[1]);
        let r = m.bin(b, Bin::Add, q, ps[2]);
        let t = legacy(m, b, r, ps[3]);
        sink(m, b, f32t, t);
        sink(m, b, f32t, ps[2]);
    }

    #[test]
    fn legacy_lane_is_exact_on_a_shared_factor() {
        let (mut m, b, f32t) = mk();
        scaled(&mut m, b, f32t);
        let v = verify_pass_with(
            "legacy-lane",
            &m,
            Options {
                seeds: 256,
                ..Options::default()
            },
        );
        assert!(v.changed(), "the lane should take the region");
        let k = super::last_counts();
        assert!(k.is_some_and(|k| k.laned == 6 && k.regions == 1), "{k:?}");
    }

    #[test]
    fn legacy_lane_leaves_a_lone_guard() {
        let (mut m, b, f32t) = mk();
        let a = unknown(&mut m, f32t, "a");
        let x = unknown(&mut m, f32t, "x");
        let p = legacy(&mut m, b, a, x);
        sink(&mut m, b, f32t, p);
        let v = verify_pass("legacy-lane", &m);
        assert!(
            !v.changed(),
            "one guard on two factors costs as much as its lane"
        );
    }

    /// Control: the fast side alone (every guard its product) differs from the guards on
    /// these inputs, so the comparison can see a lane that skipped its fallback.
    #[test]
    fn dropped_guards_are_seen() {
        let (mut m, b, f32t) = mk();
        scaled(&mut m, b, f32t);
        let mut plain = m.clone();
        for i in 0..plain.insts.len() {
            if let Some((g, _)) = plain.legacy_guard(i as u32) {
                let nz = plain.f32(0x8000_0000);
                plain.insts[i].op = super::super::super::Op::Bin(Bin::Add, g.prod, nz);
            }
        }
        let differs = (0..64u64).any(|seed| {
            [0xffu64, 0x3].iter().any(|&n| {
                let x = super::super::super::interp::run_narrow(&m, seed, 3000, n);
                let y = super::super::super::interp::run_narrow(&plain, seed, 3000, n);
                crate::emit::bitcode::cfg_tests::same_effects(&x, &y).is_err()
            })
        });
        assert!(differs);
    }

    /// The hot programs of a corpus (`LANE_CORPUS` = created-shaders.bin, `LANE_HASHES` = one
    /// hash16 per line), each as the default clean-up leaves it, with the lane on top, through
    /// the interpreter differential. Writes `LANE_OUT` (hash, verdict).
    #[test]
    #[ignore]
    fn legacy_lane_corpus_differential() {
        use std::collections::HashSet;
        use std::io::Write;
        let bytes = std::fs::read(std::env::var("LANE_CORPUS").unwrap()).unwrap();
        let want: HashSet<String> = std::fs::read_to_string(std::env::var("LANE_HASHES").unwrap())
            .unwrap()
            .lines()
            .map(|l| l.trim().to_owned())
            .filter(|l| !l.is_empty())
            .collect();
        let mut out = std::fs::File::create(std::env::var("LANE_OUT").unwrap()).unwrap();
        crate::emit::set_host_max_wave(32);
        crate::emit::set_host_hw_f16_rtz(true);
        crate::emit::set_host_native16(true);
        crate::emit::set_view_heap_limit(999_999);
        crate::emit::set_view_title_limit(606_783);
        let (mut o, mut seen) = (8usize, HashSet::new());
        let mut bad = 0;
        while o + 4 <= bytes.len() {
            let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
            o += 4;
            let c = &bytes[o..o + n];
            o += n;
            let h = blake3::hash(c).to_hex()[..16].to_owned();
            if !want.contains(&h) || !seen.insert(h.clone()) {
                continue;
            }
            if crate::emit::translate(c).is_err() {
                writeln!(out, "{h},untranslated").unwrap();
                continue;
            }
            let Some(m) = crate::emit::shader::LAST_MODULE.with(|m| m.borrow_mut().take()) else {
                writeln!(out, "{h},no-module").unwrap();
                continue;
            };
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                verify_pass_with(
                    "legacy-lane",
                    &m,
                    Options {
                        seeds: 16,
                        limit: 20_000,
                        ..Options::default()
                    },
                )
            }));
            match r {
                Ok(v) => {
                    let k = super::last_counts().unwrap_or_default();
                    writeln!(
                        out,
                        "{h},ok,changed={},runs={},finished={},laned={}",
                        v.changed(),
                        v.runs,
                        v.finished,
                        k.laned
                    )
                    .unwrap();
                }
                Err(e) => {
                    bad += 1;
                    let msg = e
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_default();
                    writeln!(
                        out,
                        "{h},FAIL,{}",
                        msg.replace([',', '\n'], ";")
                            .chars()
                            .take(400)
                            .collect::<String>()
                    )
                    .unwrap();
                }
            }
            out.flush().unwrap();
        }
        assert_eq!(bad, 0, "see LANE_OUT");
    }
}
