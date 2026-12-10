//! Counts of a finished module for value specialisation (`emit::spec`).

use super::{Attr, Cast, Const, Module, Op, Term, TypeDef, V, successors};
use crate::emit::shader::{ROOT_CBV_SPACE, USER_DATA_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, SLOT_TABLE_CBVS};
use crate::emit::spec::{Ceiling, Stats};

impl Module {
    pub(super) fn dx_name(&self, op: &Op) -> Option<&str> {
        let Op::Call(f, _) = op else { return None };
        Some(self.funcs.get(*f as usize)?.name.as_str())
    }

    /// Whether the module calls a function whose name starts with `prefix`.
    pub(crate) fn has_call_named(&self, prefix: &str) -> bool {
        self.insts.iter().any(|i| self.dx_name(&i.op).is_some_and(|n| n.starts_with(prefix)))
    }

    /// Table constant dwords (root CBV register, byte) by what they alone make:
    /// - `decisive`: a branch's or a select's condition: the dwords worth specialising (what
    ///   prunes code), and the only ones a guard needs;
    /// - else an operand of an operation the card does not round exactly (a transcendental, a
    ///   division, min/max, a multiply-add, a dot product): dwords a specialisation must leave
    ///   as loads, since as a literal the driver may fold it on the CPU to other bits than the
    ///   card gives the unspecialised program.
    pub(crate) fn spec_cone(&self, decisive: bool) -> Vec<(u32, u32)> {
        let reached = self.reached();
        let n = self.insts.len();
        let mut known = vec![false; n];
        let is_known = |known: &[bool], v: V| match v {
            V::Const(_) => true,
            V::Inst(i) => known[i as usize],
            _ => false,
        };
        let order: Vec<u32> = self
            .blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| reached[*b])
            .flat_map(|(_, blk)| blk.phis.iter().chain(&blk.body).copied())
            .collect();
        let seed = |m: &Self, i: u32| -> Option<u32> {
            let Op::Call(_, args) = &m.insts[i as usize].op else { return None };
            let name = m.dx_name(&m.insts[i as usize].op)?;
            if !name.starts_with("dx.op.cbufferLoadLegacy") {
                return None;
            }
            let (slot, class) = m.root_binding(*args.get(1)?)?;
            (class == 2 && slot >= i64::from(SLOT_TABLE_CBVS)).then(|| (slot - i64::from(SLOT_TABLE_CBVS)) as u32)
        };
        loop {
            let mut changed = false;
            for &i in &order {
                if known[i as usize] {
                    continue;
                }
                let k = match &self.insts[i as usize].op {
                    Op::Call(f, args) => {
                        if seed(self, i).is_some() {
                            true
                        } else {
                            let name = self.funcs.get(*f as usize).map_or("", |f| f.name.as_str());
                            self.funcs.get(*f as usize).is_some_and(|f| f.attr == Some(Attr::ReadNone))
                                && name.starts_with("dx.op.")
                                && !name.starts_with("dx.op.createHandle")
                                && !name.starts_with("dx.op.annotateHandle")
                                && !name.contains("threadId")
                                && !name.contains("groupId")
                                && !name.contains("loadInput")
                                && !name.contains("eriv")
                                && !name.contains("Wave")
                                && !name.contains("Quad")
                                && args.iter().skip(1).all(|&a| is_known(&known, a))
                        }
                    }
                    Op::Bin(_, a, b) | Op::Cmp(_, a, b) => is_known(&known, *a) && is_known(&known, *b),
                    Op::Cast(_, a) | Op::Extract(a, _) => is_known(&known, *a),
                    Op::Select(a, b, d) => [*a, *b, *d].iter().all(|&x| is_known(&known, x)),
                    Op::Phi(inc) => !inc.is_empty() && inc.iter().all(|&(v, _)| is_known(&known, v)),
                    _ => false,
                };
                if k {
                    known[i as usize] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut roots: Vec<u32> = Vec::new();
        if decisive {
            // Conditions the values decide: branches and selects (what prunes code).
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(V::Inst(j), t, f)) = blk.term
                    && t != f
                    && known[j as usize]
                {
                    roots.push(j);
                }
                for &i in &blk.body {
                    if let Op::Select(V::Inst(j), ..) = self.insts[i as usize].op
                        && known[j as usize]
                    {
                        roots.push(j);
                    }
                }
            }
        } else {
        // Operands of inexact operations that are known (and not already constants).
        for &i in &order {
            let inst = &self.insts[i as usize];
            let operands: Vec<V> = match &inst.op {
                Op::Bin(b, a, c) if self.is_float_ty(inst.ty) && matches!(b, super::Bin::UDiv | super::Bin::SDiv | super::Bin::URem) => vec![*a, *c],
                Op::Call(_, args) => {
                    let Some(name) = self.dx_name(&inst.op) else { continue };
                    let code = match args.first() {
                        Some(V::Const(c)) => match self.consts.get(*c as usize) {
                            Some((_, Const::Int(x))) => *x,
                            _ => -1,
                        },
                        _ => -1,
                    };
                    let inexact = (name.starts_with("dx.op.unary.f") && matches!(code, 12..=25))
                        || (name.starts_with("dx.op.binary.f") && matches!(code, 35 | 36))
                        || (name.starts_with("dx.op.tertiary.f") && matches!(code, 46 | 47))
                        || name.starts_with("dx.op.dot");
                    if !inexact {
                        continue;
                    }
                    args.iter().skip(1).copied().collect()
                }
                _ => continue,
            };
            for v in operands {
                if let V::Inst(j) = v
                    && known[j as usize]
                {
                    roots.push(j);
                }
            }
        }
        }
        // Back to the seeds' dwords they are made of.
        let mut seen = vec![false; n];
        let mut out = Vec::new();
        while let Some(i) = roots.pop() {
            if std::mem::replace(&mut seen[i as usize], true) {
                continue;
            }
            let inst = &self.insts[i as usize];
            if let Op::Extract(V::Inst(c), col) = inst.op
                && let Some(reg) = seed(self, c)
                && let Op::Call(_, args) = &self.insts[c as usize].op
                && let Some(V::Const(r)) = args.get(2)
                && let Some((_, Const::Int(row))) = self.consts.get(*r as usize)
            {
                out.push((reg, (*row as u32) * 16 + col * 4));
                continue;
            }
            if let Some(reg) = seed(self, i) {
                // The whole row, read some other way.
                if let Op::Call(_, args) = &inst.op
                    && let Some(V::Const(r)) = args.get(2)
                    && let Some((_, Const::Int(row))) = self.consts.get(*r as usize)
                {
                    for col in 0..4 {
                        out.push((reg, (*row as u32) * 16 + col * 4));
                    }
                }
                continue;
            }
            let mut push = |v: V| {
                if let V::Inst(j) = v
                    && known[j as usize]
                {
                    roots.push(j);
                }
            };
            match &inst.op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                    push(*a);
                    push(*b);
                }
                Op::Cast(_, a) | Op::Extract(a, _) => push(*a),
                Op::Select(a, b, d) => {
                    push(*a);
                    push(*b);
                    push(*d);
                }
                Op::Phi(inc) => inc.iter().for_each(|&(v, _)| push(v)),
                Op::Call(_, args) => args.iter().skip(1).for_each(|&a| push(a)),
                _ => {}
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Counts of the reached code.
    pub(crate) fn spec_stats(&self) -> Stats {
        let reached = self.reached();
        let mut s = Stats::default();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            s.blocks += 1;
            if matches!(blk.term, Some(Term::CondBr(..))) {
                s.branches += 1;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                s.insts += 1;
                if let Some(n) = self.dx_name(&self.insts[i as usize].op) {
                    if n.contains("sample") || n.contains("Gather") {
                        s.samples += 1;
                        s.reads += 1;
                    } else if n.contains("Load") {
                        s.reads += 1;
                    }
                }
            }
        }
        s.peak = self.live_peak();
        s
    }

    /// The root slot and resource class of a handle made from a binding in [`ROOT_CBV_SPACE`].
    pub(super) fn root_binding(&self, h: V) -> Option<(i64, i64)> {
        self.binding(h).and_then(|(space, lo, class)| (space == i64::from(ROOT_CBV_SPACE)).then_some((lo, class)))
    }

    /// The space, first register and resource class of a handle made from a binding, through
    /// `annotateHandle`.
    fn binding(&self, mut h: V) -> Option<(i64, i64, i64)> {
        for _ in 0..4 {
            let V::Inst(i) = h else { return None };
            let Op::Call(_, args) = &self.insts[i as usize].op else { return None };
            let n = self.dx_name(&self.insts[i as usize].op)?;
            if n.starts_with("dx.op.annotateHandle") {
                h = *args.get(1)?;
                continue;
            }
            if !n.starts_with("dx.op.createHandleFromBinding") {
                return None;
            }
            let Some(V::Const(c)) = args.get(1) else { return None };
            let Some((_, Const::Aggregate(parts))) = self.consts.get(*c as usize) else { return None };
            let k = |j: usize| {
                parts.get(j).and_then(|&p| match self.consts.get(p as usize) {
                    Some((_, Const::Int(x))) => Some(*x),
                    _ => None,
                })
            };
            return Some((k(2)?, k(0)?, k(3)?));
        }
        None
    }

    /// Whether a load through `h` is a seed of `mask`'s classes: 1 table constants, 2 view
    /// shapes (strides, shifts), 4 view slot tables, 8 user data (inline values and pointers).
    fn seed_handle(&self, h: V, mask: u8) -> bool {
        if mask & 8 != 0 && self.binding(h).is_some_and(|(space, _, class)| space == i64::from(USER_DATA_SPACE) && class == 2) {
            return true;
        }
        let Some((slot, class)) = self.root_binding(h) else { return false };
        (mask & 1 != 0 && class == 2 && slot >= i64::from(SLOT_TABLE_CBVS))
            || (mask & 2 != 0 && class == 0 && (slot == i64::from(SLOT_STRIDES) || slot == i64::from(SLOT_SHIFTS)))
            || (mask & 4 != 0 && class == 0 && slot == i64::from(SLOT_TABLES))
    }

    pub(super) fn is_float_ty(&self, t: super::Ty) -> bool {
        matches!(self.types.get(t.0 as usize), Some(TypeDef::Float | TypeDef::Half | TypeDef::Double))
    }

    /// What the table constants alone decide ([`Ceiling`]).
    pub(crate) fn spec_ceiling(&self, mask: u8) -> Ceiling {
        let reached = self.reached();
        let n = self.insts.len();
        let mut known = vec![false; n];
        let mut c = Ceiling::default();
        let is_known = |known: &[bool], v: V| match v {
            V::Const(_) => true,
            V::Inst(i) => known[i as usize],
            _ => false,
        };
        // Seeds, then pure instructions over them, to a fixed point (blocks are not in
        // dominance order everywhere).
        let order: Vec<u32> =
            self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]).flat_map(|(_, blk)| blk.body.iter().copied()).collect();
        loop {
            let mut changed = false;
            for &i in &order {
                if known[i as usize] {
                    continue;
                }
                let inst = &self.insts[i as usize];
                let k = match &inst.op {
                    Op::Call(f, args) => {
                        let name = self.funcs.get(*f as usize).map_or("", |f| f.name.as_str());
                        if name.starts_with("dx.op.cbufferLoadLegacy") || name.starts_with("dx.op.rawBufferLoad") {
                            let seed = args.get(1).is_some_and(|&h| self.seed_handle(h, mask));
                            if seed {
                                c.seeds += 1;
                            }
                            seed
                        } else {
                            let pure = self.funcs.get(*f as usize).is_some_and(|f| f.attr == Some(Attr::ReadNone))
                                && name.starts_with("dx.op.")
                                && !name.starts_with("dx.op.createHandle")
                                && !name.starts_with("dx.op.annotateHandle")
                                && !name.contains("threadId")
                                && !name.contains("groupId")
                                && !name.contains("loadInput")
                                && !name.contains("Derivative")
                                && !name.contains("deriv")
                                && !name.contains("Wave")
                                && !name.contains("Quad");
                            pure && args.iter().skip(1).all(|&a| is_known(&known, a))
                        }
                    }
                    Op::Bin(_, a, b) | Op::Cmp(_, a, b) => is_known(&known, *a) && is_known(&known, *b),
                    Op::Cast(_, a) | Op::Extract(a, _) => is_known(&known, *a),
                    Op::Select(a, b, d) => [*a, *b, *d].iter().all(|&x| is_known(&known, x)),
                    _ => false,
                };
                if k {
                    known[i as usize] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for &i in &order {
            if !known[i as usize] {
                continue;
            }
            let inst = &self.insts[i as usize];
            let seed = matches!(&inst.op, Op::Call(..)) && self.dx_name(&inst.op).is_some_and(|n| n.starts_with("dx.op.cbufferLoadLegacy") || n.starts_with("dx.op.rawBufferLoad"));
            if seed || matches!(inst.op, Op::Extract(..)) {
                continue;
            }
            let float = self.is_float_ty(inst.ty)
                || matches!(inst.op, Op::Cmp(p, ..) if p < 32)
                || matches!(inst.op, Op::Cast(Cast::FpToUi | Cast::FpToSi, _))
                || matches!(inst.op, Op::Call(..));
            if float {
                c.float_ops += 1;
            } else {
                c.int_ops += 1;
            }
        }
        // Dead sides: blocks only the edge b -> t reaches (t's one predecessor is b, and t
        // dominates them).
        let nb = self.blocks.len();
        let mut preds = vec![Vec::new(); nb];
        for (b, blk) in self.blocks.iter().enumerate() {
            if reached[b] {
                for &s in successors(blk.term).iter() {
                    preds[s].push(b);
                }
            }
        }
        let idom = idoms(self, &reached, &preds);
        let dominated = |t: usize, x: usize| {
            let mut y = x;
            loop {
                if y == t {
                    return true;
                }
                let d = idom[y];
                if d == usize::MAX || d == y {
                    return false;
                }
                y = d;
            }
        };
        let size = |b: usize| (self.blocks[b].phis.len() + self.blocks[b].body.len()) as u32;
        let side = |t: usize, b: usize| -> Vec<usize> {
            if preds[t].len() != 1 || preds[t][0] != b {
                return Vec::new();
            }
            (0..nb).filter(|&x| reached[x] && dominated(t, x)).collect()
        };
        let mut inside = vec![false; nb];
        let mut branches: Vec<(usize, Vec<usize>, Vec<usize>)> = Vec::new();
        for b in 0..nb {
            if !reached[b] {
                continue;
            }
            let Some(Term::CondBr(cond, t, f)) = self.blocks[b].term else { continue };
            if t == f || !is_known(&known, cond) {
                continue;
            }
            c.branches += 1;
            branches.push((b, side(t, b), side(f, b)));
        }
        for (_, st, sf) in &branches {
            for &x in st.iter().chain(sf) {
                inside[x] = true;
            }
        }
        for (b, st, sf) in &branches {
            if inside[*b] {
                continue;
            }
            let (a, d): (u32, u32) = (st.iter().map(|&x| size(x)).sum(), sf.iter().map(|&x| size(x)).sum());
            c.dead_max += a.max(d);
            c.dead_min += a.min(d);
        }
        c
    }
}

/// Immediate dominators of the reached blocks (Cooper, Harvey, Kennedy); `usize::MAX` for the
/// others, the entry its own.
fn idoms(m: &Module, reached: &[bool], preds: &[Vec<usize>]) -> Vec<usize> {
    let nb = m.blocks.len();
    let mut post = Vec::new();
    let mut seen = vec![false; nb];
    let mut stack = vec![(0usize, 0usize)];
    if nb == 0 {
        return Vec::new();
    }
    seen[0] = true;
    while let Some(&mut (b, ref mut k)) = stack.last_mut() {
        let succ = successors(m.blocks[b].term);
        if *k < succ.len() {
            let s = succ[*k];
            *k += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    let mut num = vec![usize::MAX; nb];
    for (i, &b) in post.iter().enumerate() {
        num[b] = i;
    }
    let mut idom = vec![usize::MAX; nb];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in post.iter().rev() {
            if b == 0 {
                continue;
            }
            let mut new = usize::MAX;
            for &p in &preds[b] {
                if !reached[p] || idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while num[x] < num[y] {
                            x = idom[x];
                        }
                        while num[y] < num[x] {
                            y = idom[y];
                        }
                    }
                    x
                };
            }
            if new != usize::MAX && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}
