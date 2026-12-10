//! [`MS_PS_REMAT`](super::MS_PS_REMAT): register pressure of mesh and pixel
//! programs.
//!
//! [`HOIST`](super::HOIST) makes a value several blocks compute once, in the
//! block above them all, and `sink_dominator_tree` can move it down only as
//! far as the nearest block above all its uses. Address arithmetic of the
//! title's buffers (a base plus a constant, a clamp, a shift) then stays live
//! from that block to its last use, one register per value, though the
//! values it is made of are live there anyway.
//!
//! `remat_cheap_values` makes such a value again (with the chain of cheap
//! values only it reads) in each later block that uses it, before the first
//! use there, when that block is in no loop the value's block is not in, no
//! phi takes the value from its own block, and every leaf of the chain is
//! live at the new place but at most one (and then in one block only).
//! Every use outside the value's own block is moved or none is, so the value
//! dies in its block, and wherever it was live after it, its copy or that one
//! leaf is live in its place: no program point holds more values than
//! before. Values are made again one level at a time (a value whose leaf was
//! made again waits for the next round), with liveness computed afresh each
//! round.

use super::super::{Bin, Cast, Inst, Module, Op, Term, TypeDef, V, for_each_operand};
use super::successors;

/// Rounds of [`Module::remat_cheap_values`].
pub(super) const ROUNDS: usize = 6;
/// Most blocks a value is made again in.
const MAX_BLOCKS: usize = 4;
/// Most blocks a value is made again in, with [`LIVE_RANGE`](super::LIVE_RANGE).
const MAX_BLOCKS_WIDE: usize = 8;
/// Most instructions made again for one value at one block.
const MAX_TREE: usize = 4;

/// A value made again: the value, the block, the user it is made before
/// (none: at the block's end) and the chain made, in order.
pub(super) type RematPlan = (u32, usize, Option<u32>, Vec<u32>);

/// A set of instruction ids.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Bits(pub(super) Vec<u64>);

impl Bits {
    pub(super) fn new(n: usize) -> Self {
        Bits(vec![0; n.div_ceil(64)])
    }
    pub(super) fn get(&self, i: u32) -> bool {
        self.0[i as usize / 64] >> (i % 64) & 1 != 0
    }
    pub(super) fn clear(&mut self, i: u32) {
        self.0[i as usize / 64] &= !(1 << (i % 64));
    }
    pub(super) fn set(&mut self, i: u32) {
        self.0[i as usize / 64] |= 1 << (i % 64);
    }
    fn union(&mut self, o: &Bits) {
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a |= *b;
        }
    }
}

/// The values live out of each block, kept over only the values that are
/// ever live across a block's edge: those read in another block than their
/// own, or by a phi. A value read only in its own block is never live into
/// or out of one, so the sets need no room for it.
pub(super) struct LiveOut {
    /// Per instruction: its place in `values`, or `u32::MAX`.
    slot: Vec<u32>,
    values: Vec<u32>,
    sets: Vec<Bits>,
}

impl LiveOut {
    pub(super) fn get(&self, b: usize, id: u32) -> bool {
        match self.slot.get(id as usize) {
            Some(&s) if s != u32::MAX => self.sets[b].get(s),
            _ => false,
        }
    }

    /// Calls `f` with each value live out of block `b`.
    pub(super) fn for_each(&self, b: usize, mut f: impl FnMut(u32)) {
        for (w, &word) in self.sets[b].0.iter().enumerate() {
            let mut x = word;
            while x != 0 {
                f(self.values[w * 64 + x.trailing_zeros() as usize]);
                x &= x - 1;
            }
        }
    }
}

/// A set over every instruction id that empties itself by what was put in
/// it, so one serves each block of a walk.
pub(super) struct Scratch {
    bits: Bits,
    put: Vec<u32>,
}

impl Scratch {
    pub(super) fn new(n_insts: usize) -> Self {
        Scratch {
            bits: Bits::new(n_insts),
            put: Vec::new(),
        }
    }
    /// Whether `i` was not in the set.
    pub(super) fn insert(&mut self, i: u32) -> bool {
        if self.bits.get(i) {
            return false;
        }
        self.bits.set(i);
        self.put.push(i);
        true
    }
    /// Whether `i` was in the set.
    pub(super) fn remove(&mut self, i: u32) -> bool {
        let was = self.bits.get(i);
        self.bits.clear(i);
        was
    }
    pub(super) fn reset(&mut self) {
        for &i in &self.put {
            self.bits.clear(i);
        }
        self.put.clear();
    }
}

impl Module {
    /// Whether instruction `id` is cheap integer arithmetic that may be made
    /// again anywhere its operands are: no effect, no fault, one ALU op.
    fn is_cheap_remat(&self, id: u32, wide: bool) -> bool {
        if wide && self.is_cheap_live_range(id) {
            return true;
        }
        let inst = &self.insts[id as usize];
        let int32 = matches!(
            self.types.get(inst.ty.0 as usize),
            Some(TypeDef::Int(16 | 32))
        );
        match &inst.op {
            Op::Bin(op, _, _) => {
                int32
                    && matches!(
                        op,
                        Bin::Add
                            | Bin::Sub
                            | Bin::Mul
                            | Bin::Shl
                            | Bin::LShr
                            | Bin::AShr
                            | Bin::And
                            | Bin::Or
                            | Bin::Xor
                    )
            }
            Op::Cast(Cast::Bitcast, _) => {
                matches!(
                    self.types.get(inst.ty.0 as usize),
                    Some(TypeDef::Int(32) | TypeDef::Float)
                )
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                // IMax, IMin, UMax, UMin; Ibfe, Ubfe.
                // A pixel input or the group's thread index: no operand
                // that is not a constant, the same wherever it is read.
                if matches!(
                    name,
                    "dx.op.loadInput.f32"
                        | "dx.op.loadInput.i32"
                        | "dx.op.flattenedThreadIdInGroup.i32"
                ) || name.starts_with("dx.op.threadIdInGroup.")
                {
                    return args.iter().all(|a| matches!(a, V::Const(_)));
                }
                int32
                    && match name {
                        "dx.op.binary.i32" => matches!(self.int_k(args[0]), Some((32, 37..=40))),
                        "dx.op.tertiary.i32" => matches!(self.int_k(args[0]), Some((32, 51 | 52))),
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// [`MS_PS_REMAT`](super::MS_PS_REMAT): see the module notes; `wide`
    /// ([`LIVE_RANGE`](super::LIVE_RANGE)) with the values of
    /// [`Module::is_cheap_live_range`] too. Where a value made again still
    /// lives in its own block beside a leaf kept live for it, the rounds can
    /// hold one more value at a point than before: without `wide` the module
    /// is then left as it was (`LIVE_RANGE` keeps or undoes its whole
    /// sequence by the same measure, `live_range`).
    pub(super) fn remat_cheap_values(&mut self, wide: bool) -> bool {
        if self.blocks.len() <= 1 {
            return false;
        }
        // (taken just before the first round that changes anything)
        let mut before: Option<(Module, usize)> = None;
        let mut any = false;
        for _ in 0..ROUNDS {
            let plans = self.remat_plans(wide);
            if plans.is_empty() {
                break;
            }
            if !any && !wide {
                before = Some((self.clone(), self.max_live_values()));
            }
            self.remat_apply(plans);
            any = true;
        }
        if any
            && let Some((before, peak)) = before
            && self.max_live_values() > peak
        {
            *self = before;
            return false;
        }
        any
    }

    /// SSA liveness: the values live out of each block of `order`
    /// (`placed`: each instruction's block).
    pub(super) fn liveness(&self, order: &[usize], placed: &[usize]) -> LiveOut {
        let n = self.blocks.len();
        let mut upward: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut defined: Vec<Vec<u32>> = vec![Vec::new(); n];
        // (successor's phi incoming from `b`) values, live out of `b`.
        let mut phi_out: Vec<Vec<u32>> = vec![Vec::new(); n];
        for &b in order {
            for &p in &self.blocks[b].phis {
                defined[b].push(p);
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, from) in inc {
                        if let V::Inst(u) = v
                            && from < n
                        {
                            phi_out[from].push(u);
                        }
                    }
                }
            }
            for &id in &self.blocks[b].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && placed[u as usize] != b
                    {
                        upward[b].push(u);
                    }
                });
                defined[b].push(id);
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term
                && placed[c as usize] != b
            {
                upward[b].push(c);
            }
        }
        self.solve_live_out(order, &upward, &defined, &phi_out)
    }

    /// The values live out of each block of `order`, from those each block
    /// reads from elsewhere (`upward`), defines, and passes to a
    /// successor's phis (`phi_out`): out = phi_out ∪ (∪ in of successors),
    /// in = upward ∪ (out − defined), to the least fixed point.
    fn solve_live_out(
        &self,
        order: &[usize],
        upward: &[Vec<u32>],
        defined: &[Vec<u32>],
        phi_out: &[Vec<u32>],
    ) -> LiveOut {
        let n = self.blocks.len();
        let mut slot = vec![u32::MAX; self.insts.len()];
        let mut values: Vec<u32> = Vec::new();
        for &u in upward.iter().chain(phi_out).flatten() {
            if slot[u as usize] == u32::MAX {
                slot[u as usize] = values.len() as u32;
                values.push(u);
            }
        }
        let g = values.len();
        let mut live_in = vec![Bits::new(g); n];
        for &b in order {
            for &u in &upward[b] {
                live_in[b].set(slot[u as usize]);
            }
        }
        let mut live_out = vec![Bits::new(g); n];
        let mut tmp = Bits::new(g);
        let mut changed = true;
        while changed {
            changed = false;
            for &b in order.iter().rev() {
                tmp.0.fill(0);
                for &u in &phi_out[b] {
                    tmp.set(slot[u as usize]);
                }
                for &s in successors(self.blocks[b].term).iter() {
                    tmp.union(&live_in[s]);
                }
                if tmp == live_out[b] {
                    continue;
                }
                live_out[b].0.copy_from_slice(&tmp.0);
                for &d in &defined[b] {
                    let k = slot[d as usize];
                    if k != u32::MAX {
                        tmp.clear(k);
                    }
                }
                for &u in &upward[b] {
                    tmp.set(slot[u as usize]);
                }
                live_in[b].0.copy_from_slice(&tmp.0);
                changed = true;
            }
        }
        LiveOut {
            slot,
            values,
            sets: live_out,
        }
    }

    /// One round of [`Module::remat_cheap_values`]: each value made again,
    /// the block, the user it is made before (or none: at the block's end)
    /// and the chain made, in order. Changes nothing.
    pub(super) fn remat_plans(&self, wide: bool) -> Vec<RematPlan> {
        let n = self.blocks.len();
        let (_, _, hdr_loops, order, _) = self.natural_loops();
        let mut enclosing: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (hdr, members) in hdr_loops.iter().enumerate() {
            for &m in members {
                enclosing[m].push(hdr);
            }
        }
        let mut reached = vec![false; n];
        for &b in &order {
            reached[b] = true;
        }
        let n_insts = self.insts.len();
        let mut placed = vec![usize::MAX; n_insts];
        for &b in &order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                placed[id as usize] = b;
            }
        }

        // (computed when a value first needs it)
        let live = std::cell::OnceCell::new();
        let live_out = || live.get_or_init(|| self.liveness(&order, &placed));

        // Use sites: (block, user instruction or None for a phi incoming
        // from that block).
        // (each value's use sites, in one list: `uses(v)`)
        let each_use = |f: &mut dyn FnMut(u32, (usize, Option<u32>))| {
            for &b in &order {
                for &p in &self.blocks[b].phis {
                    if let Op::Phi(inc) = &self.insts[p as usize].op {
                        for &(v, from) in inc {
                            if let V::Inst(u) = v {
                                f(u, (from, None));
                            }
                        }
                    }
                }
                for &id in &self.blocks[b].body {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            f(u, (b, Some(id)));
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term {
                    f(c, (b, None));
                }
            }
        };
        let mut start = vec![0u32; n_insts + 1];
        each_use(&mut |u, _| start[u as usize + 1] += 1);
        for i in 0..n_insts {
            start[i + 1] += start[i];
        }
        let mut sites = vec![(0usize, None); start[n_insts] as usize];
        let mut next = start.clone();
        each_use(&mut |u, site| {
            sites[next[u as usize] as usize] = site;
            next[u as usize] += 1;
        });
        let uses = |v: u32| &sites[start[v as usize] as usize..start[v as usize + 1] as usize];
        let sub_loops = |inner: usize, outer: usize| -> bool {
            enclosing[inner]
                .iter()
                .all(|h| enclosing[outer].binary_search(h).is_ok())
        };

        // Values made again this round (`moved`: their uses are no longer
        // as `uses` lists them) and their trees' leaves (`read`: live in more
        // places than liveness says, never fewer). A moved value is no
        // other tree's leaf, and neither is made again, until liveness is
        // computed afresh.
        let mut moved = Bits::new(n_insts);
        let mut read = Bits::new(n_insts);
        // (value, block, clone placed before this user or at the end).
        let mut plans: Vec<RematPlan> = Vec::new();
        // With `wide`: the most values live at once, each block's values
        // live after each of its instructions, and the blocks where a leaf
        // kept live this round overlaps the value it replaces.
        let mut peak: Option<u32> = None;
        let mut pressure: std::collections::HashMap<usize, Vec<u32>> = Default::default();
        let mut extended_in: Vec<usize> = Vec::new();
        for &d in order.iter().rev() {
            for &v in self.blocks[d].body.iter().rev() {
                if moved.get(v) || read.get(v) || !self.is_cheap_remat(v, wide) {
                    continue;
                }
                // A predicate is no register of the values counted.
                if wide && self.value_weight(v) == 0 {
                    continue;
                }
                let mut blocks: Vec<usize> = Vec::new();
                let mut ok = true;
                for &(ub, user) in uses(v) {
                    // A phi's incoming value from `d` itself (a loop's
                    // back edge) keeps `v` live out of `d`: its operands
                    // would be live there as well.
                    if ub == d && user.is_none() {
                        ok = false;
                        break;
                    }
                    if ub == d || blocks.contains(&ub) {
                        continue;
                    }
                    if ub >= n || !reached[ub] {
                        ok = false;
                        break;
                    }
                    blocks.push(ub);
                }
                if !ok
                    || blocks.is_empty()
                    || blocks.len() > if wide { MAX_BLOCKS_WIDE } else { MAX_BLOCKS }
                {
                    continue;
                }
                // The chain made again: `v` and, at each link, one cheap
                // operand only that link reads (it dies where it is made);
                // its leaves are the other operands.
                let mut tree: Vec<u32> = vec![v];
                let mut k = 0;
                while k < tree.len() && tree.len() < MAX_TREE {
                    let node = tree[k];
                    k += 1;
                    let mut inner: Vec<u32> = Vec::new();
                    for_each_operand(&self.insts[node as usize].op, |o| {
                        if let V::Inst(u) = o
                            && !tree.contains(&u)
                            && !inner.contains(&u)
                            && placed[u as usize] == d
                            && self.is_cheap_remat(u, wide)
                            && uses(u)
                                .iter()
                                .all(|&(_, w)| w.is_some_and(|w| w == node))
                        {
                            inner.push(u);
                        }
                    });
                    // A chain: one value made on the way at a time, in
                    // the place of the one it is made for.
                    if let Some(&u) = inner.first() {
                        tree.push(u);
                    }
                }
                let mut operands: Vec<u32> = Vec::new();
                for &node in &tree {
                    for_each_operand(&self.insts[node as usize].op, |o| {
                        if let V::Inst(u) = o
                            && !tree.contains(&u)
                            && !operands.contains(&u)
                        {
                            operands.push(u);
                        }
                    });
                }
                if tree.iter().any(|&t| moved.get(t) || read.get(t))
                    || operands.iter().any(|&o| moved.get(o))
                {
                    continue;
                }
                // Every block's clone point, and the leaves not live at any
                // of them: at most one.
                let mut points: Vec<(usize, Option<u32>)> = Vec::with_capacity(blocks.len());
                let mut extended: Option<u32> = None;
                let mut fits = true;
                let mut in_loop = false;
                for &ub in &blocks {
                    if !sub_loops(ub, d) {
                        if !wide {
                            fits = false;
                            break;
                        }
                        in_loop = true;
                    }
                    let body = &self.blocks[ub].body;
                    let at = body
                        .iter()
                        .position(|&id| uses(v).contains(&(ub, Some(id))));
                    for &o in &operands {
                        let live_at = live_out().get(ub, o)
                            || at.is_some_and(|k| {
                                body[k..].iter().any(|&id| {
                                    let mut reads = false;
                                    for_each_operand(&self.insts[id as usize].op, |x| {
                                        reads |= x == V::Inst(o)
                                    });
                                    reads
                                })
                            })
                            || matches!(self.blocks[ub].term, Some(Term::CondBr(c, _, _)) if c == V::Inst(o));
                        if !live_at {
                            match extended {
                                None => extended = Some(o),
                                Some(e) if e == o => {}
                                Some(_) => fits = false,
                            }
                        }
                    }
                    points.push((ub, at.map(|k| body[k])));
                }
                // With a leaf live longer, made again in one block only: in
                // two, one block's copy and the leaf the other needs later
                // could be live at once where `v` alone was.
                if !fits || (extended.is_some() && points.len() > 1) {
                    continue;
                }
                // A leaf live longer in `v`'s place must take no more room
                // than `v` did.
                if wide && extended.is_some_and(|o| self.value_weight(o) > self.value_weight(v)) {
                    continue;
                }
                // `v` stays live in its own block up to its last use there,
                // and the leaf now lives to the block's end: only where the
                // leaf was live past that use already is the leaf in `v`'s
                // place rather than beside it.
                let mut overlap = None;
                if wide && let Some(o) = extended {
                    let body = &self.blocks[d].body;
                    let reads = |id: u32, x: u32| {
                        let mut r = false;
                        for_each_operand(&self.insts[id as usize].op, |y| r |= y == V::Inst(x));
                        r
                    };
                    let term_reads = |x: u32| matches!(self.blocks[d].term, Some(Term::CondBr(c, _, _)) if c == V::Inst(x));
                    let last = |x: u32| {
                        if live_out().get(d, x) || term_reads(x) {
                            Some(body.len())
                        } else {
                            body.iter().rposition(|&id| reads(id, x))
                        }
                    };
                    // `v`'s own uses in its block (it is live out of it no more).
                    let v_last = if term_reads(v) {
                        Some(body.len())
                    } else {
                        body.iter().rposition(|&id| reads(id, v))
                    };
                    // Between the leaf's last read and `v`'s, both are
                    // live: only where that stays within the program's peak,
                    // and for one value of a block a round.
                    if let Some(vl) = v_last
                        && last(o).is_none_or(|ol| vl > ol)
                    {
                        let ol = last(o).unwrap_or(0);
                        let peak =
                            *peak.get_or_insert_with(|| self.peak_pressure(&order, live_out()));
                        let press = pressure
                            .entry(d)
                            .or_insert_with(|| self.pressure_after(d, live_out()).0);
                        let extra = self.value_weight(o);
                        if extended_in.contains(&d)
                            || press[ol..vl].iter().any(|&p| p + extra > peak)
                        {
                            continue;
                        }
                        overlap = Some(d);
                    }
                }
                // Made again in a loop `v` is not in, it runs each time
                // round: only one operation that takes no register beyond
                // what is live there anyway.
                if in_loop && (extended.is_some() || tree.len() > 1) {
                    continue;
                }
                if let Some(d) = overlap {
                    extended_in.push(d);
                }
                for &t in &tree {
                    moved.set(t);
                }
                for &o in &operands {
                    read.set(o);
                }
                tree.reverse();
                for (ub, first) in points {
                    plans.push((v, ub, first, tree.clone()));
                }
            }
        }
        plans
    }

    /// Makes the values of a round's plans ([`Module::remat_plans`]) again.
    pub(super) fn remat_apply(&mut self, plans: Vec<RematPlan>) {
        for (v, ub, first, tree) in plans {
            let at = first
                .and_then(|f| self.blocks[ub].body.iter().position(|&id| id == f))
                .unwrap_or(self.blocks[ub].body.len());
            let mut made: Vec<(u32, u32)> = Vec::with_capacity(tree.len());
            for (j, &node) in tree.iter().enumerate() {
                let id = self.insts.len() as u32;
                let mut op = self.insts[node as usize].op.clone();
                super::map_operands(&mut op, |x| match x {
                    V::Inst(u) => made.iter().find(|m| m.0 == u).map_or(x, |m| V::Inst(m.1)),
                    _ => x,
                });
                self.insts.push(Inst {
                    ty: self.insts[node as usize].ty,
                    op,
                });
                self.blocks[ub].body.insert(at + j, id);
                made.push((node, id));
            }
            let clone = made.last().expect("the tree's root").1;
            let swap = |x: V| if x == V::Inst(v) { V::Inst(clone) } else { x };
            let at = at + tree.len() - 1;
            for k in at + 1..self.blocks[ub].body.len() {
                let id = self.blocks[ub].body[k];
                super::map_operands(&mut self.insts[id as usize].op, swap);
            }
            if let Some(Term::CondBr(c, t, f)) = self.blocks[ub].term {
                self.blocks[ub].term = Some(Term::CondBr(swap(c), t, f));
            }
            for s in successors(self.blocks[ub].term)
                .iter()
                .copied()
                .collect::<Vec<_>>()
            {
                for k in 0..self.blocks[s].phis.len() {
                    let p = self.blocks[s].phis[k];
                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                        for x in inc.iter_mut() {
                            if x.1 == ub {
                                x.0 = swap(x.0);
                            }
                        }
                    }
                }
            }
        }
    }

    /// The most 32-bit registers' worth of values live at once at any point
    /// of the program, as a GPU holds them: `i1` none, 8- to 32-bit integers
    /// and `half`/`float` one, 64-bit two; a read's result (`ResRet`) one per
    /// field, each from the read to the last use of the `extractvalue` that
    /// takes it (an `extractvalue` names a register the read wrote, it is
    /// not a copy); constant buffer fields (`CBufRet`) none, being operands
    /// the host's compiler reads from its constant banks.
    pub(crate) fn peak_registers(&self) -> usize {
        let n_insts = self.insts.len();
        let order = self.dominator_tree().order;
        let mut placed = vec![usize::MAX; n_insts];
        for &b in &order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                placed[id as usize] = b;
            }
        }
        let scalar = |ty: super::super::Ty| match self.types.get(ty.0 as usize) {
            Some(TypeDef::Int(8 | 16 | 32) | TypeDef::Half | TypeDef::Float) => 1,
            Some(TypeDef::Int(64) | TypeDef::Double) => 2,
            _ => 0,
        };
        // A field taken from a read is the read's register: its def is the
        // read, and its `extractvalue` reads nothing.
        let mut root: Vec<u32> = (0..n_insts as u32).collect();
        let mut fields: Vec<Vec<u32>> = vec![Vec::new(); n_insts];
        let mut weight = vec![0usize; n_insts];
        for (id, inst) in self.insts.iter().enumerate() {
            match inst.op {
                Op::Extract(V::Inst(agg), _) => {
                    if let Some(TypeDef::Struct(name, _)) =
                        self.types.get(self.insts[agg as usize].ty.0 as usize)
                    {
                        if !name.as_deref().is_some_and(|n| n.contains("CBufRet")) {
                            root[id] = agg;
                            fields[agg as usize].push(id as u32);
                            weight[id] = scalar(inst.ty);
                        }
                    } else {
                        weight[id] = scalar(inst.ty);
                    }
                }
                _ => weight[id] = scalar(inst.ty),
            }
        }
        let def_block = |id: u32| placed[root[id as usize] as usize];
        let operands = |id: u32, f: &mut dyn FnMut(u32)| {
            if root[id as usize] != id {
                return;
            }
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(u) = v
                    && weight[u as usize] > 0
                {
                    f(u);
                }
            });
        };
        let n = self.blocks.len();
        let mut upward: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut defined: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut phi_out: Vec<Vec<u32>> = vec![Vec::new(); n];
        for &b in &order {
            for &p in &self.blocks[b].phis {
                defined[b].push(p);
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, from) in inc {
                        if let V::Inst(u) = v
                            && from < n
                            && weight[u as usize] > 0
                        {
                            phi_out[from].push(u);
                        }
                    }
                }
            }
            for &id in &self.blocks[b].body {
                operands(id, &mut |u| {
                    if def_block(u) != b {
                        upward[b].push(u);
                    }
                });
                defined[b].push(id);
                defined[b].extend_from_slice(&fields[id as usize]);
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term
                && def_block(c) != b
                && weight[c as usize] > 0
            {
                upward[b].push(c);
            }
        }
        let live_out = self.solve_live_out(&order, &upward, &defined, &phi_out);
        let mut peak = 0;
        let mut live = Scratch::new(n_insts);
        for &b in &order {
            let mut cur: usize = 0;
            live_out.for_each(b, |u| {
                live.insert(u);
                cur += weight[u as usize];
            });
            if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term
                && live.insert(c)
            {
                cur += weight[c as usize];
            }
            peak = peak.max(cur);
            for &id in self.blocks[b].body.iter().rev() {
                for &k in std::iter::once(&id).chain(&fields[id as usize]) {
                    if live.remove(k) {
                        cur -= weight[k as usize];
                    }
                }
                operands(id, &mut |u| {
                    if live.insert(u) {
                        cur += weight[u as usize];
                    }
                });
                peak = peak.max(cur);
            }
            live.reset();
        }
        peak
    }

    /// The most values (of integer and float types but `i1`) live at once
    /// at any point of the program.
    #[cfg(test)]
    pub(crate) fn max_live_for_tests(&self) -> usize {
        self.max_live_values()
    }

    /// The most values (of integer and float types but `i1`) live at once
    /// at any point of the program.
    fn max_live_values(&self) -> usize {
        let order = self.dominator_tree().order;
        let mut placed = vec![usize::MAX; self.insts.len()];
        for &b in &order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                placed[id as usize] = b;
            }
        }
        let live_out = self.liveness(&order, &placed);
        let counts = |id: u32| {
            matches!(
                self.types.get(self.insts[id as usize].ty.0 as usize),
                Some(TypeDef::Int(8 | 16 | 32 | 64) | TypeDef::Half | TypeDef::Float | TypeDef::Double)
            )
        };
        let mut peak = 0;
        let mut live = Scratch::new(self.insts.len());
        for &b in &order {
            let mut cur = 0;
            live_out.for_each(b, |u| {
                live.insert(u);
                cur += usize::from(counts(u));
            });
            if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term
                && live.insert(c)
            {
                cur += usize::from(counts(c));
            }
            peak = peak.max(cur);
            for &id in self.blocks[b].body.iter().rev() {
                if live.remove(id) {
                    cur -= usize::from(counts(id));
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && live.insert(u)
                    {
                        cur += usize::from(counts(u));
                    }
                });
                peak = peak.max(cur);
            }
            live.reset();
        }
        peak
    }
}
