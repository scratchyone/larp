//! [`PAGES`](super::PAGES): title memory read field by field.
//!
//! Every read of title memory looks its 64 KiB page up in the host's
//! directory (`lower.rs` `memory`): the page number `(lo >> 16) |
//! ((hi & 0xff) << 16)` of the 40-bit address, the directory entry, a note
//! of a page without a copy for the host (a store into `u<SLOT_FAULTS>`,
//! under `copy == 0`), and the handle of the copy. The title's programs
//! that walk its structures read a node's fields one load at a time
//! (`node + 64`, `node + 76`, `node + 80`, ...), each from its own address
//! with its own carry into the high word, so every field made its own
//! lookup though all of them lie in one aligned block and so in one page.
//!
//! - `fold_aligned_pages`: with `t` low bits of `x` known zero (an aligned
//!   node address: a shift, a masked base, sums of them), `x + c` and `x +
//!   (c & !(2^t - 1))` differ only in their low `t` bits, so
//!   - `(x + c) >> s` for `s >= t` is `(x + (c & !(2^t - 1))) >> s`;
//!   - the carry out of `x + c` (`x + c < x`; also `x + c1 < x + c0`, the
//!     carry out of `(x + c0) + (c1 - c0)`) is that of `x + (c & !(2^t -
//!     1))`, false when that is `x + 0`;
//!   - an unsigned comparison of a value with a constant that the value's
//!     known-zero bits (low ones included) or, for `(x + c) & m`, the low
//!     bits of `c` settle is that constant result (`(x + 84) & 0xffff <=
//!     0xfff8` for 64-byte aligned `x`: the read of a field that cannot
//!     cross into the next page).
//!
//!   Then the page numbers, directory reads and handles of one node's
//!   fields are one value for [`REUSE`](super::REUSE) and
//!   [`FIXED`](super::FIXED), and the paths for a read across two pages
//!   fold away.
//! - `drop_repeated_fault_stores`: the page faults the fields then note are
//!   one store again and again. A store into `u<SLOT_FAULTS>` in a block
//!   entered only from block `p2` when `c` holds, identical (same offset,
//!   same value) to one in a block entered only from `p1` when the same `c`
//!   holds, `p1` above `p2`, with no other store into `u<SLOT_FAULTS>` and
//!   no barrier on any path from the first to the second, is left out: `c`
//!   is made above `p1`, so where the second runs `c` held at the last
//!   `p1` too and the first ran, and nothing wrote the place since. The
//!   program never reads `u<SLOT_FAULTS>` (the host reads it after the
//!   frame), and no view of the title's lies in it.

use std::collections::HashMap;

use super::super::{Bin, Const, Inst, Module, Op, Term, V};
use super::{dominates, pred, successors};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_FAULTS};

/// How deep the known-bit analyses follow operands.
const DEPTH: u8 = 8;

impl Module {
    /// Low bits of the 32-bit value `v` provably zero, as a count.
    fn low_zeros(&self, v: V, depth: u8) -> u32 {
        if let Some((_, c)) = self.int_k(v) {
            return (c as u32).trailing_zeros();
        }
        let known = (self.known_zeros(v, 32, depth) as u32).trailing_ones();
        if depth == 0 {
            return known;
        }
        let V::Inst(i) = v else { return known };
        let d = depth - 1;
        let own = match self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or, a, b) => {
                self.low_zeros(a, d).min(self.low_zeros(b, d))
            }
            Op::Bin(Bin::And, a, b) => self.low_zeros(a, d).max(self.low_zeros(b, d)),
            Op::Bin(Bin::Mul, a, b) => (self.low_zeros(a, d) + self.low_zeros(b, d)).min(32),
            Op::Bin(Bin::Shl, a, b) => match self.int_k(b) {
                Some((_, s)) if s < 32 => (self.low_zeros(a, d) + s as u32).min(32),
                _ => 0,
            },
            Op::Select(_, t, f) => self.low_zeros(t, d).min(self.low_zeros(f, d)),
            _ => 0,
        };
        known.max(own)
    }

    /// Bits of the 32-bit value `v` provably zero, the low ones
    /// [`Self::low_zeros`] proves included.
    fn zero_bits(&self, v: V) -> u32 {
        let low = self.low_zeros(v, DEPTH);
        let low = if low >= 32 {
            u32::MAX
        } else {
            (1u32 << low) - 1
        };
        self.known_zeros(v, 32, DEPTH) as u32 | low
    }

    /// Largest value of `(x + c) & m` for a constant `m`, `t` low bits of
    /// `x` zero: the low `t` bits of `x + c` are those of `c`, the others
    /// any (`u32::MAX` for other values).
    fn masked_top(&self, v: V) -> u32 {
        let V::Inst(i) = v else { return u32::MAX };
        let Op::Bin(Bin::And, a, b) = self.insts[i as usize].op else {
            return u32::MAX;
        };
        let (s, m) = match (self.int_k(a), self.int_k(b)) {
            (None, Some((32, m))) => (a, m as u32),
            (Some((32, m)), None) => (b, m as u32),
            _ => return u32::MAX,
        };
        let (x, c) = self.term_and_offset(s);
        let t = self.low_zeros(x, DEPTH);
        let low = if t >= 32 { u32::MAX } else { (1u32 << t) - 1 };
        (m & !low) | (c & low & m)
    }

    /// `v` as a term plus a 32-bit constant (`x + c`: `(x, c)`; else `(v, 0)`).
    fn term_and_offset(&self, v: V) -> (V, u32) {
        if let V::Inst(i) = v
            && let Op::Bin(Bin::Add, a, b) = self.insts[i as usize].op
            && self.int_bits(self.insts[i as usize].ty) == Some(32)
        {
            if let Some((_, c)) = self.int_k(b) {
                return (a, c as u32);
            }
            if let Some((_, c)) = self.int_k(a) {
                return (b, c as u32);
            }
        }
        (v, 0)
    }

    /// Puts `x + c` before position `pos` of block `b`.
    fn add_before(&mut self, b: usize, pos: usize, x: V, c: u32) -> V {
        let ty = self.type_of(x);
        let k = self.i32(c);
        let id = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Bin(Bin::Add, x, k),
        });
        self.blocks[b].body.insert(pos, id);
        V::Inst(id)
    }

    /// The rewrites of the module doc's first item. Returns whether
    /// anything changed.
    pub(super) fn fold_aligned_pages(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let mut pos = 0;
            while pos < self.blocks[b].body.len() {
                let i = self.blocks[b].body[pos];
                let done = self.aligned_shift(b, &mut pos, i)
                    || self.aligned_carry(b, &mut pos, i)
                    || self.settled_compare(i);
                changed |= done;
                pos += 1;
            }
        }
        changed
    }

    /// `(x + c) >> s` as `(x + (c & !(2^t - 1))) >> s`, `t <= s` low bits
    /// of `x` zero.
    fn aligned_shift(&mut self, b: usize, pos: &mut usize, i: u32) -> bool {
        let Op::Bin(Bin::LShr, sum, s) = self.insts[i as usize].op else {
            return false;
        };
        if self.int_bits(self.insts[i as usize].ty) != Some(32) {
            return false;
        }
        let Some((_, s)) = self.int_k(s).filter(|&(_, s)| s < 32) else {
            return false;
        };
        let (x, c) = self.term_and_offset(sum);
        let t = self.low_zeros(x, DEPTH).min(s as u32);
        let high = c & !((1u64 << t) - 1) as u32;
        if c == 0 || high == c {
            return false;
        }
        let k = self.i32(s as u32);
        let base = if high == 0 {
            x
        } else {
            let v = self.add_before(b, *pos, x, high);
            *pos += 1;
            v
        };
        self.insts[i as usize].op = Op::Bin(Bin::LShr, base, k);
        true
    }

    /// The carry out of `term + d` (`sum < term` with `sum == term + d`) as
    /// that of `term + (d & !(2^t - 1))`, `t` low bits of `term` zero.
    fn aligned_carry(&mut self, b: usize, pos: &mut usize, i: u32) -> bool {
        let (sum, term) = match self.insts[i as usize].op {
            Op::Cmp(pred::IULT, a, z) => (a, z),
            Op::Cmp(pred::IUGT, a, z) => (z, a),
            _ => return false,
        };
        if sum == term || self.int_bits(self.type_of(sum)) != Some(32) {
            return false;
        }
        let (xs, cs) = self.term_and_offset(sum);
        let (xt, ct) = self.term_and_offset(term);
        let d = if xs == term {
            cs
        } else if xs == xt {
            cs.wrapping_sub(ct)
        } else {
            return false;
        };
        let t = self.low_zeros(term, DEPTH);
        let high = if t >= 32 {
            0
        } else {
            d & !((1u64 << t) - 1) as u32
        };
        if d == 0 || high == d {
            return false;
        }
        if high == 0 {
            let zero = self.i32(0);
            self.insts[i as usize].op = Op::Cmp(pred::IULT, zero, zero);
        } else {
            let v = self.add_before(b, *pos, term, high);
            *pos += 1;
            self.insts[i as usize].op = Op::Cmp(pred::IULT, v, term);
        }
        true
    }

    /// An unsigned comparison of a value with a constant that the value's
    /// zero bits settle, as that result.
    fn settled_compare(&mut self, i: u32) -> bool {
        let Op::Cmp(p @ (pred::IULT | pred::IULE | pred::IUGT | pred::IUGE), x, y) =
            self.insts[i as usize].op
        else {
            return false;
        };
        let (v, k, p) = match (self.int_k(x), self.int_k(y)) {
            (None, Some((32, k))) => (x, k as u32, p),
            (Some((32, k)), None) => (y, k as u32, swapped(p)),
            _ => return false,
        };
        if self.int_bits(self.type_of(v)) != Some(32) {
            return false;
        }
        let top = (!self.zero_bits(v)).min(self.masked_top(v));
        let holds = match p {
            pred::IULE if top <= k => true,
            pred::IULT if top < k => true,
            pred::IUGT if top <= k => false,
            pred::IUGE if top < k => false,
            _ => return false,
        };
        let zero = self.i32(0);
        let q = if holds { pred::IULE } else { pred::IULT };
        self.insts[i as usize].op = Op::Cmp(q, zero, zero);
        true
    }

    /// Whether `h` is the handle of the root UAV `u<SLOT_FAULTS>`.
    fn is_fault_handle(&self, h: V) -> bool {
        let call = |val: V, want: &str| -> Option<&[V]> {
            let V::Inst(a) = val else { return None };
            let Op::Call(cf, cargs) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*cf as usize].name == want).then_some(&cargs[..])
        };
        let made = call(h, "dx.op.annotateHandle")
            .and_then(|a| a.get(1).copied())
            .and_then(|m| call(m, "dx.op.createHandleFromBinding"));
        let Some(&V::Const(bind)) = made.and_then(|m| m.get(1)) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return false;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        field(0) == Some(u64::from(SLOT_FAULTS))
            && field(2) == Some(u64::from(ROOT_CBV_SPACE))
            && field(3) == Some(1)
    }

    /// What instruction `i` is to [`Self::drop_repeated_fault_stores`]: a
    /// store into `u<SLOT_FAULTS>` (`Some(true)`), a barrier or another
    /// store into it it cannot see past (`Some(false)`), or neither.
    fn fault_store_kind(&self, i: u32) -> Option<bool> {
        let Op::Call(f, ref args) = self.insts[i as usize].op else {
            return None;
        };
        let name = self.funcs[f as usize].name.as_str();
        if name == "dx.op.barrier" {
            return Some(false);
        }
        if name.starts_with("dx.op.rawBufferStore") || name.starts_with("dx.op.bufferStore") {
            return args
                .get(1)
                .is_some_and(|&h| self.is_fault_handle(h))
                .then_some(name == "dx.op.rawBufferStore.i32");
        }
        if name.starts_with("dx.op.atomic") {
            return args
                .get(1)
                .is_some_and(|&h| self.is_fault_handle(h))
                .then_some(false);
        }
        None
    }

    /// The rewrite of the module doc's second item. Returns whether
    /// anything changed.
    pub(super) fn drop_repeated_fault_stores(&mut self) -> bool {
        let n = self.blocks.len();
        if n < 3 {
            return false;
        }
        let stores: Vec<(usize, u32)> = (0..n)
            .flat_map(|b| self.blocks[b].body.iter().map(move |&i| (b, i)))
            .filter(|&(_, i)| self.fault_store_kind(i) == Some(true))
            .collect();
        if stores.len() < 2 {
            return false;
        }
        let tree = self.dominator_tree();
        let preds = &tree.preds;
        // The block a block is entered from, the condition and its side,
        // for blocks with one way in from a two-way branch.
        let guard = |m: &Self, b: usize| -> Option<(usize, V, bool)> {
            let [p] = preds[b][..] else { return None };
            match m.blocks[p].term {
                Some(Term::CondBr(c, t, f)) if t != f && t == b => Some((p, c, true)),
                Some(Term::CondBr(c, t, f)) if t != f && f == b => Some((p, c, false)),
                _ => None,
            }
        };
        let stops_in = |m: &Self, b: usize| {
            m.blocks[b]
                .body
                .iter()
                .any(|&i| m.fault_store_kind(i).is_some())
        };
        let mut stops: Vec<bool> = (0..n).map(|b| stops_in(self, b)).collect();
        let mut seen: HashMap<(Vec<V>, V, bool), Vec<(usize, u32)>> = HashMap::new();
        let mut changed = false;
        for &b in &tree.order {
            let mine: Vec<u32> = stores
                .iter()
                .filter(|&&(sb, _)| sb == b)
                .map(|&(_, i)| i)
                .collect();
            let Some((p2, c, side)) = guard(self, b) else {
                continue;
            };
            for i in mine {
                let Op::Call(_, ref args) = self.insts[i as usize].op else {
                    continue;
                };
                let key = (args.clone(), c, side);
                let before_clean = self.blocks[b]
                    .body
                    .iter()
                    .take_while(|&&x| x != i)
                    .all(|&x| self.fault_store_kind(x).is_none());
                let redundant = before_clean
                    && seen.get(&key).is_some_and(|earlier| {
                        earlier.iter().any(|&(b1, s1)| {
                            let Some((p1, _, _)) = guard(self, b1) else {
                                return false;
                            };
                            p1 != p2
                                && dominates(&tree.idom, p1, p2)
                                && self.blocks[b1]
                                    .body
                                    .iter()
                                    .skip_while(|&&x| x != s1)
                                    .skip(1)
                                    .all(|&x| self.fault_store_kind(x).is_none())
                                && self.clean_between(p1, b1, p2, preds, &stops)
                        })
                    });
                if redundant {
                    self.blocks[b].body.retain(|&x| x != i);
                    stops[b] = stops_in(self, b);
                    changed = true;
                } else {
                    seen.entry(key).or_default().push((b, i));
                }
            }
        }
        changed
    }

    /// Whether no block on a path from the end of `from` to `to` (`to`
    /// included) that does not pass `from` or `entry` (the one block `from`
    /// is entered from) again holds a store into `u<SLOT_FAULTS>` or a
    /// barrier. After the last time `entry` led to `from`, the run passes
    /// neither again on its way to `to`.
    fn clean_between(
        &self,
        entry: usize,
        from: usize,
        to: usize,
        preds: &[Vec<usize>],
        stops: &[bool],
    ) -> bool {
        let n = self.blocks.len();
        let mut ahead = vec![false; n];
        let mut stack: Vec<usize> = successors(self.blocks[from].term).iter().copied().collect();
        while let Some(b) = stack.pop() {
            if ahead[b] || b == from || b == entry {
                continue;
            }
            ahead[b] = true;
            stack.extend(successors(self.blocks[b].term).iter().copied());
        }
        if !ahead[to] {
            return false;
        }
        let mut behind = vec![false; n];
        let mut stack = vec![to];
        while let Some(b) = stack.pop() {
            if behind[b] || !ahead[b] {
                continue;
            }
            behind[b] = true;
            if stops[b] {
                return false;
            }
            stack.extend(preds[b].iter().copied());
        }
        true
    }
}

/// The predicate with its operands swapped (`k < x` is `x > k`).
fn swapped(p: u8) -> u8 {
    match p {
        pred::IULT => pred::IUGT,
        pred::IULE => pred::IUGE,
        pred::IUGT => pred::IULT,
        pred::IUGE => pred::IULE,
        p => p,
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::interp;
    use super::super::super::{Attr, Bin, Cast, Module, Op, Term, TypeDef, V};
    use super::super::{DEAD, FOLD, PAGES, REUSE, pred};
    use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_FAULTS};

    /// A program that reads fields of a 64-byte node at `tid << 6` (and of
    /// an address of no known alignment) the way `lower.rs` `memory` looks
    /// their pages up: the low word, its carry into the high word, the page
    /// number, and whether a 12-byte read at `node + 84` stays in its page.
    fn fields() -> Module {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.ty(TypeDef::Func(void, vec![i32t, i32t]));
        let sink = m.function("dx.op.testSink.i32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(void, vec![]));
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (k0, k1, k6, k16, k93, k255) = (
            m.i32(0),
            m.i32(1),
            m.i32(6),
            m.i32(16),
            m.i32(93),
            m.i32(255),
        );
        let x = m.call(b, tid, vec![k93, k0]);
        let hi = m.call(b, tid, vec![k93, k1]);
        let node = m.bin(b, Bin::Shl, x, k6);
        for (base, offsets) in [
            (node, [64u32, 76, 80, 108, 0, 0xfff0]),
            (x, [64, 76, 80, 108, 0, 4]),
        ] {
            for c in offsets {
                let kc = m.i32(c);
                let lo = m.bin(b, Bin::Add, base, kc);
                let wrapped = m.cmp(b, pred::IULT, lo, base);
                let carry = m.cast(b, Cast::ZExt, wrapped, i32t);
                let high = m.bin(b, Bin::Add, hi, carry);
                let low_page = m.bin(b, Bin::LShr, lo, k16);
                let high = m.bin(b, Bin::And, high, k255);
                let high = m.bin(b, Bin::Shl, high, k16);
                let page = m.bin(b, Bin::Or, low_page, high);
                m.call(b, sink, vec![kc, page]);
            }
        }
        let k84 = m.i32(84);
        let mask = m.i32(0xffff);
        let last = m.i32(0x1_0000 - 12);
        let field = m.bin(b, Bin::Add, node, k84);
        let within = m.bin(b, Bin::And, field, mask);
        let fits = m.cmp(b, pred::IULE, within, last);
        let fits = m.cast(b, Cast::ZExt, fits, i32t);
        m.call(b, sink, vec![k84, fits]);
        m.terminate(b, Term::Ret);
        m
    }

    fn shifts_by_16(m: &Module) -> usize {
        m.blocks[0]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::LShr, _, k) if m.int_k(k) == Some((32, 16))))
            .count()
    }

    #[test]
    fn pages_of_an_aligned_nodes_fields_are_one_lookup() {
        let old = fields();
        let mut new = fields();
        new.optimise(DEAD | FOLD | REUSE | PAGES);
        let mut without = fields();
        without.optimise(DEAD | FOLD | REUSE);
        // Node fields 64..108 share one page and one carry; 0xfff0 is its
        // own; the address of no known alignment keeps one per offset.
        assert_eq!(shifts_by_16(&without), 12);
        assert_eq!(shifts_by_16(&new), 3 + 6);
        for seed in 0..256 {
            let (a, b) = (
                interp::run(&old, seed, 10_000),
                interp::run(&new, seed, 10_000),
            );
            assert!(a.finished && b.finished);
            assert_eq!(a.effects, b.effects, "seed {seed}");
        }
        let sinks = |m: &Module| {
            m.blocks[0]
                .body
                .iter()
                .filter_map(|&i| match &m.insts[i as usize].op {
                    Op::Call(_, a) if m.int_k(a[0]) == Some((32, 84)) => Some(a[1]),
                    _ => None,
                })
                .collect::<Vec<V>>()
        };
        let one = new.i32(1);
        assert_eq!(
            sinks(&new),
            vec![one],
            "a 12-byte read at node + 84 stays in its page"
        );
        new.write();
    }

    #[test]
    fn a_page_fault_noted_again_under_its_condition_is_noted_once() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let bind_fn_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        let bind_fn = m.function(
            "dx.op.createHandleFromBinding",
            bind_fn_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let store_ty = m.func_ty(
            void,
            vec![
                i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t,
            ],
        );
        let store = m.function(
            "dx.op.rawBufferStore.i32",
            store_ty,
            Some(Attr::NoUnwind),
            false,
        );
        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);

        let blocks: Vec<usize> = (0..12).map(|_| m.new_block()).collect();
        let e = blocks[0];
        let (k0, k1, k4, k93) = (m.i32(0), m.i32(1), m.i32(4), m.i32(93));
        let slot = m.i32(u32::from(SLOT_FAULTS));
        let space = m.i32(ROOT_CBV_SPACE);
        let uav = m.i8(1);
        let bind = m.aggregate(bind_ty, &[slot, slot, space, uav]);
        let (k4107, k216, k217) = (m.i32(4107), m.i32(216), m.i32(217));
        let props = m.aggregate(props_ty, &[k4107, k0]);
        let no = m.bool(false);
        let raw = m.call(e, bind_fn, vec![k217, bind, slot, no]);
        let faults = m.call(e, ann, vec![k216, raw, props]);
        let page = m.call(e, tid, vec![k93, k0]);
        let copy = m.call(e, tid, vec![k93, k1]);
        let missing = m.cmp(e, pred::EQ, copy, k0);
        let other = m.cmp(e, pred::EQ, page, k0);
        let place = m.bin(e, Bin::Shl, page, k4);
        let place_b = m.bin(e, Bin::Add, place, k4);
        let undef = m.undef(i32t);
        let one = m.i8(1);
        let op = m.i32(140);
        let note = |m: &mut Module, b: usize, at: V| {
            m.call(
                b,
                store,
                vec![op, faults, at, undef, page, undef, undef, undef, one, k4],
            );
        };
        // e -> s1 (A) -> j1 -> s2 (A again: dropped) -> j2 -> s3 (B) -> j3
        // -> s4 (A after B: kept) -> j4 -> s5 (A under another condition:
        // kept) -> end.
        let [_, s1, j1, s2, j2, s3, j3, s4, j4, s5, end, _] = blocks[..] else {
            unreachable!()
        };
        m.terminate(e, Term::CondBr(missing, s1, j1));
        for (s, at, next) in [
            (s1, place, j1),
            (s2, place, j2),
            (s3, place_b, j3),
            (s4, place, j4),
            (s5, place, end),
        ] {
            note(&mut m, s, at);
            m.terminate(s, Term::Br(next));
        }
        m.terminate(j1, Term::CondBr(missing, s2, j2));
        m.terminate(j2, Term::CondBr(missing, s3, j3));
        m.terminate(j3, Term::CondBr(missing, s4, j4));
        m.terminate(j4, Term::CondBr(other, s5, end));
        m.terminate(end, Term::Ret);
        m.terminate(blocks[11], Term::Ret);

        let stores = |m: &Module| [s1, s2, s3, s4, s5].map(|b| m.blocks[b].body.len());
        assert_eq!(stores(&m), [1, 1, 1, 1, 1]);
        assert!(m.drop_repeated_fault_stores());
        assert_eq!(stores(&m), [1, 0, 1, 1, 1]);
        assert!(!m.drop_repeated_fault_stores());
    }
}
