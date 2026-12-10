//! [`LIVE_RANGE`](super::LIVE_RANGE): register pressure of every stage.
//!
//! The console keeps 16-bit data packed, two halves to a register, and
//! widens a half (`v_cvt_f32_f16`, `legacyF16ToF32`) where its compiler
//! scheduled it, often right after the load: from there to its last use
//! each half is a 32-bit float of its own while the packed dword it came
//! from would have held both. Address arithmetic, casts and selects of
//! values that stay live anyway are the same: one register more each, for
//! nothing the program needs at that point.
//!
//! Two moves, neither of which changes a value or an effect (only
//! instructions without an effect that cannot fault move or are made
//! again), kept only when the program's peak of values live at once is no
//! higher than before them:
//!
//! - [`Module::remat_cheap_values`] (`msps`) for every stage, with
//!   [`Module::is_cheap_live_range`]'s values as well: a half widened to a
//!   float, integer casts, integers converted to floats, selects (and the
//!   comparison only a select reads, inside a chain). A value is made
//!   again in a later block only where the leaves it is made of are live
//!   there already (or one leaf, taking no more room than the value).
//! - [`Module::sink_within_blocks`]: in one block, such a value (with the
//!   chain of such values only it reads) moves down to just above its
//!   first use there, when every leaf it is made of is live at that use
//!   anyway: between its old place and the new one the program holds one
//!   value less, and nowhere more. The order of the instructions with an
//!   effect, and every value, is as it was.

use super::super::{Cast, Module, Op, Term, TypeDef, V, for_each_operand};
use super::msps::Bits;

/// Rounds of [`Module::sink_within_blocks`].
const ROUNDS: usize = 6;
/// Most instructions moved together (a value and the chain only it reads).
const MAX_CHAIN: usize = 4;

impl Module {
    /// How many 32-bit registers instruction `id`'s value takes: 0 for a
    /// predicate (and what is no number), 2 for 64 bits.
    pub(super) fn value_weight(&self, id: u32) -> u32 {
        match self.types.get(self.insts[id as usize].ty.0 as usize) {
            Some(TypeDef::Int(8 | 16 | 32) | TypeDef::Half | TypeDef::Float) => 1,
            Some(TypeDef::Int(64) | TypeDef::Double) => 2,
            _ => 0,
        }
    }

    /// [`LIVE_RANGE`](super::LIVE_RANGE): see the module notes. Kept only
    /// where the program's peak is no higher than before (each move keeps
    /// it so on its own; several in one round could, in principle, meet).
    pub(super) fn shorten_live_ranges(&mut self) {
        let peak = self.register_peak();
        let saved = (self.insts.clone(), self.blocks.clone());
        if self.remat_cheap_values(true) {
            self.drop_dead_insts();
        }
        self.sink_within_blocks();
        if self.register_peak() > peak {
            (self.insts, self.blocks) = saved;
        }
        self.crush_loop_pressure();
    }

    /// The most values (by [`Module::value_weight`]) live at once.
    /// The most 32-bit registers live at once, with each component of a
    /// call's result (a load's `ResRet`) held from the call to the last read
    /// of it: [`Module::live_peak`] counts the aggregate as no register and
    /// each `extractvalue` from where it is read, so a component read only
    /// late would count as live nowhere before that.
    pub(super) fn register_peak(&mut self) -> u32 {
        let saved = (self.insts.clone(), self.blocks.clone());
        self.read_components_at_calls();
        let peak = self.live_peak();
        (self.insts, self.blocks) = saved;
        peak
    }

    /// Every component of a call's result read once, just after the call,
    /// in the place of each read of it: the values are as they were, and a
    /// component is one value from the call on, as it is in registers.
    pub(super) fn read_components_at_calls(&mut self) {
        let n = self.blocks.len();
        let mut first: std::collections::HashMap<(u32, u32), u32> = Default::default();
        let mut repl: Vec<Option<u32>> = vec![None; self.insts.len()];
        let mut after: std::collections::HashMap<u32, Vec<u32>> = Default::default();
        for b in 0..n {
            for &id in &self.blocks[b].body {
                if let Op::Extract(V::Inst(a), i) = self.insts[id as usize].op
                    && matches!(self.insts[a as usize].op, Op::Call(..))
                {
                    match first.get(&(a, i)) {
                        Some(&c) => repl[id as usize] = Some(c),
                        None => {
                            first.insert((a, i), id);
                            after.entry(a).or_default().push(id);
                        }
                    }
                }
            }
        }
        if first.is_empty() {
            return;
        }
        let moved: std::collections::HashSet<u32> = first.values().copied().collect();
        for b in 0..n {
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut out = Vec::with_capacity(body.len());
            for id in body {
                if moved.contains(&id) || repl[id as usize].is_some() {
                    continue;
                }
                out.push(id);
                if let Some(xs) = after.get(&id) {
                    out.extend(xs);
                }
            }
            self.blocks[b].body = out;
        }
        for b in 0..n {
            for k in 0..self.blocks[b].phis.len() + self.blocks[b].body.len() {
                let id = if k < self.blocks[b].phis.len() {
                    self.blocks[b].phis[k]
                } else {
                    self.blocks[b].body[k - self.blocks[b].phis.len()]
                };
                super::map_operands(&mut self.insts[id as usize].op, |v| match v {
                    V::Inst(u) => V::Inst(repl[u as usize].unwrap_or(u)),
                    v => v,
                });
            }
        }
    }

    pub(super) fn live_peak(&self) -> u32 {
        let (_, _, _, order, _) = self.natural_loops();
        let mut placed = vec![usize::MAX; self.insts.len()];
        for &b in &order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                placed[id as usize] = b;
            }
        }
        let (_, live_out) = self.liveness(&order, &placed);
        self.peak_pressure(&order, &live_out)
    }

    /// The weight of the values live just after each instruction of block
    /// `b`, and of those live into it, from the values live out of it.
    pub(super) fn pressure_after(&self, b: usize, live_out: &Bits) -> (Vec<u32>, u32) {
        let body = &self.blocks[b].body;
        let mut live = live_out.clone();
        let mut cur: u32 = 0;
        for (w, &word) in live.0.iter().enumerate() {
            let mut x = word;
            while x != 0 {
                let i = w as u32 * 64 + x.trailing_zeros();
                cur += self.value_weight(i);
                x &= x - 1;
            }
        }
        if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term
            && !live.get(c)
        {
            live.set(c);
            cur += self.value_weight(c);
        }
        let mut after = vec![0; body.len()];
        for k in (0..body.len()).rev() {
            after[k] = cur;
            let id = body[k];
            if live.get(id) {
                live.clear(id);
                cur -= self.value_weight(id);
            }
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(u) = v
                    && !live.get(u)
                {
                    live.set(u);
                    cur += self.value_weight(u);
                }
            });
        }
        (after, cur)
    }

    /// The most values live at once in the blocks of `order`.
    pub(super) fn peak_pressure(&self, order: &[usize], live_out: &[Bits]) -> u32 {
        order
            .iter()
            .map(|&b| {
                let (after, entry) = self.pressure_after(b, &live_out[b]);
                after.into_iter().max().unwrap_or(0).max(entry)
            })
            .max()
            .unwrap_or(0)
    }

    /// Whether instruction `id` is one [`LIVE_RANGE`](super::LIVE_RANGE)
    /// makes again or moves beyond what `MS_PS_REMAT` does: no effect, no
    /// fault, one operation, the same value wherever its operands are.
    pub(super) fn is_cheap_live_range(&self, id: u32) -> bool {
        let inst = &self.insts[id as usize];
        let ty = self.types.get(inst.ty.0 as usize);
        let narrow = |t: Option<&TypeDef>| {
            matches!(
                t,
                Some(TypeDef::Int(1 | 8 | 16 | 32) | TypeDef::Half | TypeDef::Float)
            )
        };
        if !narrow(ty) {
            return false;
        }
        let from = |v: V| self.types.get(self.type_of(v).0 as usize);
        match &inst.op {
            // A half widened to a float: exact, and one operation.
            Op::Call(f, args) => {
                self.funcs[*f as usize].name == "dx.op.legacyF16ToF32"
                    && args.len() == 2
                    && matches!(args[0], V::Const(_))
            }
            Op::Cast(Cast::ZExt | Cast::SExt | Cast::Trunc | Cast::Bitcast, x) => narrow(from(*x)),
            Op::Cast(Cast::UiToFp | Cast::SiToFp, x) => {
                matches!(from(*x), Some(TypeDef::Int(16 | 32)))
            }
            Op::Select(..) | Op::Cmp(..) => true,
            _ => false,
        }
    }

    /// Whether instruction `id` may move within its block: a scalar made by
    /// one operation without an effect whose value depends on its operands
    /// alone (LLVM's arithmetic, compares, selects and casts, and `dx.op`
    /// arithmetic). It still runs on the paths it ran on, after the values
    /// it reads, so its value is the one it had; a float operation stays in
    /// its block, with the operations a driver may fuse it with.
    fn is_sinkable(&self, id: u32, effects: &[super::Effect]) -> bool {
        let inst = &self.insts[id as usize];
        let narrow = |t: Option<&TypeDef>| {
            matches!(
                t,
                Some(TypeDef::Int(1 | 8 | 16 | 32) | TypeDef::Half | TypeDef::Float)
            )
        };
        if !narrow(self.types.get(inst.ty.0 as usize)) {
            return false;
        }
        match &inst.op {
            Op::Bin(..) | Op::Cmp(..) | Op::Select(..) => true,
            Op::Cast(_, x) => narrow(self.types.get(self.type_of(*x).0 as usize)),
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                matches!(effects[*f as usize], super::Effect::Pure)
                    && [
                        "dx.op.unary.",
                        "dx.op.binary.",
                        "dx.op.tertiary.",
                        "dx.op.quaternary.",
                        "dx.op.unaryBits.",
                        "dx.op.isSpecialFloat.",
                        "dx.op.dot2.",
                        "dx.op.dot3.",
                        "dx.op.dot4.",
                        "dx.op.legacyF16ToF32",
                        "dx.op.legacyF32ToF16",
                    ]
                    .iter()
                    .any(|p| name.starts_with(p))
                    && args
                        .iter()
                        .all(|a| narrow(self.types.get(self.type_of(*a).0 as usize)))
            }
            _ => false,
        }
    }

    /// [`LIVE_RANGE`](super::LIVE_RANGE): see the module notes.
    pub(super) fn sink_within_blocks(&mut self) -> bool {
        let mut any = false;
        for _ in 0..ROUNDS {
            if !self.sink_round() {
                break;
            }
            any = true;
        }
        any
    }

    fn sink_round(&mut self) -> bool {
        let (_, _, _, order, _) = self.natural_loops();
        let n_insts = self.insts.len();
        let mut placed = vec![usize::MAX; n_insts];
        for &b in &order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                placed[id as usize] = b;
            }
        }
        let (_, live_out) = self.liveness(&order, &placed);
        let effects = self.effects();
        let mut any = false;
        // Per instruction: its place in its block, the first and the last
        // place in that block that reads it (the terminator is place `n`).
        let mut at = vec![usize::MAX; n_insts];
        let mut first = vec![usize::MAX; n_insts];
        let mut last = vec![usize::MAX; n_insts];
        let mut users: Vec<u32> = vec![0; n_insts];
        let mut moved = Bits::new(n_insts);
        let mut read = Bits::new(n_insts);
        for &b in &order {
            let body = self.blocks[b].body.clone();
            let n = body.len();
            if n < 3 {
                continue;
            }
            let mut seen: Vec<u32> = Vec::new();
            let mut note =
                |u: u32, k: usize, first: &mut [usize], last: &mut [usize], users: &mut [u32]| {
                    if first[u as usize] == usize::MAX {
                        seen.push(u);
                        first[u as usize] = k;
                        users[u as usize] = 0;
                    }
                    last[u as usize] = k;
                    users[u as usize] += 1;
                };
            for (k, &id) in body.iter().enumerate() {
                at[id as usize] = k;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        note(u, k, &mut first, &mut last, &mut users);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term {
                note(c, n, &mut first, &mut last, &mut users);
            }
            // Whether `o` is live just above place `j` of the block (read
            // there or later, or out of the block).
            let live_at = |o: u32, j: usize, last: &[usize]| {
                live_out[b].get(o) || (last[o as usize] != usize::MAX && last[o as usize] >= j)
            };
            // (place moved to, the chain in the order it is made).
            let mut plans: Vec<(usize, Vec<u32>)> = Vec::new();
            for i in (0..n).rev() {
                let v = body[i];
                if moved.get(v)
                    || read.get(v)
                    || live_out[b].get(v)
                    || self.value_weight(v) == 0
                    || !self.is_sinkable(v, &effects)
                {
                    continue;
                }
                let j = first[v as usize];
                if j == usize::MAX || j <= i + 1 {
                    continue;
                }
                // A reader moved this round: its place is no longer `j`.
                let mut reader_moved = false;
                for &id in &body[j..] {
                    for_each_operand(&self.insts[id as usize].op, |x| {
                        reader_moved |= x == V::Inst(v) && moved.get(id);
                    });
                    if reader_moved {
                        break;
                    }
                }
                if reader_moved {
                    continue;
                }
                // The chain: at each link, one operand of this block only
                // that link reads, no wider than `v`.
                let mut chain: Vec<u32> = vec![v];
                while chain.len() < MAX_CHAIN {
                    let node = *chain.last().expect("the chain's last link");
                    let mut next = None;
                    for_each_operand(&self.insts[node as usize].op, |o| {
                        if let V::Inst(u) = o
                            && next.is_none()
                            && placed[u as usize] == b
                            && at[u as usize] < at[node as usize]
                            && users[u as usize] == 1
                            && !live_out[b].get(u)
                            && !moved.get(u)
                            && !read.get(u)
                            && !chain.contains(&u)
                            && self.value_weight(u) <= self.value_weight(v)
                            && self.is_sinkable(u, &effects)
                        {
                            next = Some(u);
                        }
                    });
                    match next {
                        Some(u) => chain.push(u),
                        None => break,
                    }
                }
                let mut leaves: Vec<u32> = Vec::new();
                for &node in &chain {
                    for_each_operand(&self.insts[node as usize].op, |o| {
                        if let V::Inst(u) = o
                            && !chain.contains(&u)
                            && !leaves.contains(&u)
                        {
                            leaves.push(u);
                        }
                    });
                }
                if leaves
                    .iter()
                    .any(|&o| moved.get(o) || !live_at(o, j, &last))
                {
                    continue;
                }
                for &t in &chain {
                    moved.set(t);
                }
                for &o in &leaves {
                    read.set(o);
                }
                chain.reverse();
                plans.push((j, chain));
            }
            for &u in &seen {
                first[u as usize] = usize::MAX;
                last[u as usize] = usize::MAX;
                users[u as usize] = 0;
            }
            if plans.is_empty() {
                continue;
            }
            any = true;
            // Chains bound for one place go in the order they were in.
            plans.sort_by_key(|(j, chain)| (*j, at[chain[0] as usize]));
            let mut out: Vec<u32> = Vec::with_capacity(n);
            let mut p = 0;
            for (k, &id) in body.iter().enumerate() {
                while p < plans.len() && plans[p].0 == k {
                    out.extend_from_slice(&plans[p].1);
                    p += 1;
                }
                if !moved.get(id) {
                    out.push(id);
                }
            }
            while p < plans.len() {
                out.extend_from_slice(&plans[p].1);
                p += 1;
            }
            debug_assert_eq!(out.len(), n);
            self.blocks[b].body = out;
        }
        any
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::interp::{Record, check_dominance, run};
    use super::super::super::{Attr, Bin, Cast, Module, Op, Term, TypeDef, V, pred};
    use super::super::{DEAD, FOLD, LIVE_RANGE, MS_PS_REMAT, REUSE};

    /// The calls to `name` in block `b`.
    fn calls(m: &Module, b: usize, name: &str) -> usize {
        m.blocks[b]
            .body
            .iter()
            .filter(|&&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == name)
            })
            .count()
    }

    /// Runs of `m` for a few seeds.
    fn runs(m: &Module) -> Vec<Record> {
        (0..16).map(|s| run(m, s, 10_000)).collect()
    }

    /// A compute program that reads a dword of two halves, widens both to
    /// floats, and uses them only after a branch that holds other values:
    /// (the module, its entry, the block after the branch).
    fn halves() -> (Module, usize, usize) {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let src_i_ty = m.ty(TypeDef::Func(i32t, vec![i32t]));
        let src_i = m.function("src_i", src_i_ty, Some(Attr::ReadOnly), false);
        let src_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
        let src_f = m.function("src_f", src_f_ty, Some(Attr::ReadOnly), false);
        let cvt_ty = m.ty(TypeDef::Func(f32t, vec![i32t, i32t]));
        let cvt = m.function("dx.op.legacyF16ToF32", cvt_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![f32t, f32t, f32t]));
        let sink = m.function("sink3", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);
        let (entry, then, join) = (m.new_block(), m.new_block(), m.new_block());
        let (k0, k1, k2, k3, k4, k7) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4), m.i32(7));
        let (k16, k131, kffff) = (m.i32(16), m.i32(131), m.i32(0xffff));
        let x = m.call(entry, src_i, vec![k0]);
        let lo = m.bin(entry, Bin::And, x, kffff);
        let hi = m.bin(entry, Bin::LShr, x, k16);
        let f0 = m.call(entry, cvt, vec![k131, lo]);
        let f1 = m.call(entry, cvt, vec![k131, hi]);
        let y = m.call(entry, src_i, vec![k1]);
        let c = m.cmp(entry, pred::IULT, y, k7);
        m.terminate(entry, Term::CondBr(c, then, join));
        let a = m.call(then, src_f, vec![k2]);
        let b = m.call(then, src_f, vec![k3]);
        let d = m.call(then, src_f, vec![k4]);
        m.call(then, sink, vec![a, b, d]);
        m.terminate(then, Term::Br(join));
        m.call(join, sink, vec![f0, f1, f0]);
        m.terminate(join, Term::Ret);
        (m, entry, join)
    }

    /// [`LIVE_RANGE`]: the dword stays live across the branch in place of
    /// its two floats, which are made again where they are used, in a
    /// compute program too; without the bit they stay where they were.
    #[test]
    fn halves_widened_again_at_their_use_keep_one_dword_live() {
        let (mut off, entry, join) = halves();
        off.optimise(DEAD | FOLD | REUSE | MS_PS_REMAT);
        assert_eq!(calls(&off, entry, "dx.op.legacyF16ToF32"), 2);
        assert_eq!(calls(&off, join, "dx.op.legacyF16ToF32"), 0);

        let (mut m, entry, join) = halves();
        let before = runs(&m);
        let peak = m.max_live_for_tests();
        m.optimise(DEAD | LIVE_RANGE);
        check_dominance(&m).unwrap();
        assert_eq!(calls(&m, entry, "dx.op.legacyF16ToF32"), 0);
        assert_eq!(
            calls(&m, join, "dx.op.legacyF16ToF32"),
            2,
            "both halves widen where they are used"
        );
        assert!(
            m.max_live_for_tests() < peak,
            "one dword live across the branch, not two floats"
        );
        assert_eq!(before, runs(&m), "the same values and effects");
        m.write();
    }

    /// Within one block, values whose operands stay live past their first
    /// use move down to that use; the calls with an effect keep their order.
    #[test]
    fn a_value_moves_down_to_its_use_when_its_operands_live_on() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let src_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
        let src_f = m.function("src_f", src_f_ty, Some(Attr::ReadOnly), false);
        let fma_ty = m.ty(TypeDef::Func(f32t, vec![i32t, f32t, f32t, f32t]));
        let fma = m.function("dx.op.tertiary.f32", fma_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![f32t, f32t, f32t]));
        let sink = m.function("sink3", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);
        let b0 = m.new_block();
        let (k0, k1, k2, k3, k4, k46) =
            (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4), m.i32(46));
        let a = m.call(b0, src_f, vec![k0]);
        let b = m.call(b0, src_f, vec![k1]);
        let s = m.bin(b0, Bin::Add, a, b);
        let t = m.call(b0, fma, vec![k46, a, b, a]);
        let t0 = m.call(b0, src_f, vec![k2]);
        let t1 = m.call(b0, src_f, vec![k3]);
        let t2 = m.call(b0, src_f, vec![k4]);
        let first = m.call(b0, sink, vec![t0, t1, t2]);
        let second = m.call(b0, sink, vec![s, t, a]);
        m.call(b0, sink, vec![b, a, b]);
        m.terminate(b0, Term::Ret);

        let before = runs(&m);
        let peak = m.max_live_for_tests();
        m.optimise(LIVE_RANGE);
        check_dominance(&m).unwrap();
        let at = |v: V| {
            let V::Inst(id) = v else { unreachable!() };
            m.blocks[b0].body.iter().position(|&x| x == id).unwrap()
        };
        assert!(
            at(s) > at(first) && at(t) > at(first),
            "both move below the first sink"
        );
        assert!(at(s) < at(second) && at(t) < at(second));
        assert!(
            at(first) < at(second),
            "calls with an effect keep their order"
        );
        assert_eq!(m.max_live_for_tests(), peak - 2);
        assert_eq!(before, runs(&m));
        m.write();
    }

    /// A value still used in its own block after the leaf it is made of
    /// dies there is not made again below with that leaf kept live: the
    /// leaf would live beside the value, not in its place.
    #[test]
    fn no_leaf_kept_live_beside_a_value_its_block_still_reads() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let src_i_ty = m.ty(TypeDef::Func(i32t, vec![i32t]));
        let src_i = m.function("src_i", src_i_ty, Some(Attr::ReadOnly), false);
        let src_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
        let src_f = m.function("src_f", src_f_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![f32t, f32t, f32t]));
        let sink = m.function("sink3", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);
        let (b0, b1) = (m.new_block(), m.new_block());
        let (k0, k2, k3, k4) = (m.i32(0), m.i32(2), m.i32(3), m.i32(4));
        let l = m.call(b0, src_i, vec![k0]);
        let f = m.cast(b0, Cast::Bitcast, l, f32t);
        let t0 = m.call(b0, src_f, vec![k2]);
        let t1 = m.call(b0, src_f, vec![k3]);
        let t2 = m.call(b0, src_f, vec![k4]);
        m.call(b0, sink, vec![t0, t1, t2]);
        m.call(b0, sink, vec![f, f, f]);
        m.terminate(b0, Term::Br(b1));
        m.call(b1, sink, vec![f, f, f]);
        m.terminate(b1, Term::Ret);
        let before = runs(&m);
        let peak = m.max_live_for_tests();
        m.optimise(LIVE_RANGE);
        check_dominance(&m).unwrap();
        assert!(m.max_live_for_tests() <= peak);
        assert_eq!(
            m.blocks[b1].body.len(),
            1,
            "the float is not made again below"
        );
        assert_eq!(before, runs(&m));
        m.write();
    }

    /// A value whose operands die where it is made stays there (moving it
    /// would keep them live instead), and float arithmetic is not made again
    /// in another block (where a driver could fuse it with what it feeds).
    #[test]
    fn no_move_that_lengthens_an_operand_and_no_float_arithmetic_across_blocks() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let src_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
        let src_f = m.function("src_f", src_f_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![f32t, f32t, f32t]));
        let sink = m.function("sink3", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);
        let (b0, b1) = (m.new_block(), m.new_block());
        let (k0, k1, k2, k3, k4, k5, k6) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
        );
        let a = m.call(b0, src_f, vec![k0]);
        let b = m.call(b0, src_f, vec![k1]);
        let s = m.bin(b0, Bin::Add, a, b);
        let c = m.call(b0, src_f, vec![k5]);
        let d = m.call(b0, src_f, vec![k6]);
        let p = m.bin(b0, Bin::Mul, c, d);
        let t0 = m.call(b0, src_f, vec![k2]);
        let t1 = m.call(b0, src_f, vec![k3]);
        let t2 = m.call(b0, src_f, vec![k4]);
        m.call(b0, sink, vec![t0, t1, t2]);
        m.call(b0, sink, vec![s, s, s]);
        m.terminate(b0, Term::Br(b1));
        m.call(b1, sink, vec![p, c, d]);
        m.terminate(b1, Term::Ret);
        let body = m.blocks[b0].body.clone();
        let before = runs(&m);
        m.optimise(LIVE_RANGE);
        assert_eq!(m.blocks[b0].body, body, "nothing in the first block moves");
        assert_eq!(
            m.blocks[b1].body.len(),
            1,
            "the product is not made again below"
        );
        assert_eq!(before, runs(&m));
        m.write();
    }
}
