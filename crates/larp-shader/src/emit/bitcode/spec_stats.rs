//! Counts of a finished module for value specialisation (`emit::spec`).

use super::{Attr, Cast, Const, Module, Op, Term, TypeDef, V, successors};
use crate::emit::shader::{ROOT_CBV_SPACE, USER_DATA_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, SLOT_TABLE_CBVS};
use crate::emit::spec::{Ceiling, Stats};

/// What [`Module::spec_cone_of`] follows back to the table constants.
pub(crate) enum Cone {
    /// Operands of operations the card does not round exactly.
    Unsafe,
    /// Branch and select conditions.
    Decisive,
    /// The invariant slice: the given vertex output and primitive output signature ids
    /// (position, depth, clip, cull), and discard conditions.
    Slice(Vec<u32>, Vec<u32>),
}

impl Module {
    fn dx_name(&self, op: &Op) -> Option<&str> {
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
        self.spec_cone_of(if decisive { Cone::Decisive } else { Cone::Unsafe })
    }

    /// [`Self::spec_cone`] of any [`Cone`].
    pub(crate) fn spec_cone_of(&self, cone: Cone) -> Vec<(u32, u32)> {
        let decisive = matches!(cone, Cone::Decisive);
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
        if let Cone::Slice(outs, prims) = &cone {
            // The invariant slice: values stored to position, depth, clip and cull outputs,
            // discard conditions, and the condition of every branch any of them lies below
            // (control dependence, taken wide: every branch above).
            let mut slice_blocks = vec![false; self.blocks.len()];
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in &blk.body {
                    let inst = &self.insts[i as usize];
                    let Op::Call(_, args) = &inst.op else { continue };
                    let Some(name) = self.dx_name(&inst.op) else { continue };
                    let id = |k: usize| match args.get(k) {
                        Some(V::Const(c)) => match self.consts.get(*c as usize) {
                            Some((_, Const::Int(x))) => Some(*x as u32),
                            _ => None,
                        },
                        _ => None,
                    };
                    let value = if name.starts_with("dx.op.storeOutput") || name.starts_with("dx.op.storeVertexOutput") {
                        id(1).filter(|x| outs.contains(x)).and(args.get(4).copied())
                    } else if name.starts_with("dx.op.storePrimitiveOutput") {
                        id(1).filter(|x| prims.contains(x)).and(args.get(4).copied())
                    } else if name.starts_with("dx.op.discard") {
                        args.get(1).copied()
                    } else if name.starts_with("dx.op.setMeshOutputCounts") || name.starts_with("dx.op.emitIndices") {
                        // What a mesh program emits: every operand is in the slice.
                        slice_blocks[b] = true;
                        for &a in args.iter().skip(1) {
                            if let V::Inst(j) = a {
                                roots.push(j);
                            }
                        }
                        None
                    } else {
                        None
                    };
                    if let Some(v) = value {
                        slice_blocks[b] = true;
                        if let V::Inst(j) = v {
                            roots.push(j);
                        }
                    }
                }
            }
            // Control dependence. A store or discard in block S depends on every branch with
            // one side that can leave the program without passing S (S does not post-dominate
            // it); a phi in the slice depends on the branches between its block's immediate
            // dominator and its block (below, as phis are met).
            let nb = self.blocks.len();
            let mut preds = vec![Vec::new(); nb];
            for (b, blk) in self.blocks.iter().enumerate() {
                if reached[b] {
                    for &t in successors(blk.term).iter() {
                        preds[t].push(b);
                    }
                }
            }
            let exits: Vec<usize> =
                (0..nb).filter(|&b| reached[b] && matches!(self.blocks[b].term, Some(Term::Ret) | None)).collect();
            let reaches = |to: usize, avoid: Option<usize>| -> Vec<bool> {
                let mut r = vec![false; nb];
                if Some(to) == avoid {
                    return r;
                }
                r[to] = true;
                let mut w = vec![to];
                while let Some(x) = w.pop() {
                    for &p in &preds[x] {
                        if !r[p] && Some(p) != avoid {
                            r[p] = true;
                            w.push(p);
                        }
                    }
                }
                r
            };
            for sb in (0..nb).filter(|&b| slice_blocks[b]) {
                let to_s = reaches(sb, None);
                let mut avoid = vec![false; nb];
                for &e in &exits {
                    let r = reaches(e, Some(sb));
                    for x in 0..nb {
                        avoid[x] |= r[x];
                    }
                }
                for (b, blk) in self.blocks.iter().enumerate() {
                    if let Some(Term::CondBr(V::Inst(j), t, f)) = blk.term
                        && t != f
                        && reached[b]
                        && to_s[b]
                        && b != sb
                        && (avoid[t] || avoid[f])
                    {
                        roots.push(j);
                    }
                }
            }
            let idom = idoms(self, &reached, &preds);
            let block_of: std::collections::HashMap<u32, usize> = self
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, blk)| blk.phis.iter().chain(&blk.body).map(move |&i| (i, b)))
                .collect();
            let dominated = |d: usize, x: usize| {
                let mut y = x;
                loop {
                    if y == d {
                        return true;
                    }
                    let i = idom[y];
                    if i == usize::MAX || i == y {
                        return false;
                    }
                    y = i;
                }
            };
            // Every value of the slice, back to its seeds (known or not), with the conditions
            // of the selects and phis in it: a seed it reaches is kept as a load.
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
                    if let V::Inst(j) = v {
                        roots.push(j);
                    }
                };
                match &inst.op {
                    Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                        push(*a);
                        push(*b);
                    }
                    Op::Cast(_, a) | Op::Extract(a, _) | Op::Load(a) => push(*a),
                    Op::Select(a, b, d) => {
                        push(*a);
                        push(*b);
                        push(*d);
                    }
                    Op::Phi(inc) => {
                        inc.iter().for_each(|&(v, _)| push(v));
                        if let Some(&pb) = block_of.get(&i)
                            && idom.get(pb).is_some_and(|&d| d != usize::MAX)
                        {
                            let d = idom[pb];
                            let to_p = reaches(pb, None);
                            for (b, blk) in self.blocks.iter().enumerate() {
                                if let Some(Term::CondBr(V::Inst(j), t, f)) = blk.term
                                    && t != f
                                    && reached[b]
                                    && to_p[b]
                                    && b != pb
                                    && dominated(d, b)
                                {
                                    push(V::Inst(j));
                                }
                            }
                        }
                    }
                    Op::Call(_, args) => args.iter().skip(1).for_each(|&a| push(a)),
                    Op::Gep(_, a, idx) => {
                        push(*a);
                        idx.iter().for_each(|&x| push(x));
                    }
                    _ => {}
                }
            }
            out.sort_unstable();
            out.dedup();
            return out;
        }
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

    /// See `spec::last_slice_hash`.
    pub(crate) fn slice_hash(&self, outs: &[u32], prims: &[u32], places: &[(u8, u32)]) -> u64 {
        use std::hash::{Hash, Hasher};
        fn h<T: Hash>(x: T) -> u64 {
            let mut s = std::collections::hash_map::DefaultHasher::new();
            x.hash(&mut s);
            s.finish()
        }
        let reached = self.reached();
        let mut memo: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
        fn val(m: &Module, v: V, memo: &mut std::collections::HashMap<u32, u64>, places: &[(u8, u32)]) -> u64 {
            match v {
                V::Const(c) => h(("c", format!("{:?}", m.consts.get(c as usize)))),
                V::Global(g) => h(("g", g)),
                V::Func(f) => h(("f", m.funcs.get(f as usize).map(|f| f.name.clone()))),
                V::Inst(i) => {
                    if let Some(&x) = memo.get(&i) {
                        return x;
                    }
                    // A loop: what reaches the phi again counts as one mark.
                    memo.insert(i, h(("cycle", 0u8)));
                    let inst = &m.insts[i as usize];
                    let ty = h(format!("{:?}", m.types.get(inst.ty.0 as usize)));
                    let x = match &inst.op {
                        Op::Bin(b, a, c) => h(("bin", *b as u8, ty, val(m, *a, memo, places), val(m, *c, memo, places))),
                        Op::Cast(k, a) => h(("cast", *k as u8, ty, val(m, *a, memo, places))),
                        Op::Cmp(p, a, c) => h(("cmp", *p, val(m, *a, memo, places), val(m, *c, memo, places))),
                        Op::Select(a, b, c) => h(("sel", val(m, *a, memo, places), val(m, *b, memo, places), val(m, *c, memo, places))),
                        Op::Extract(a, k) => h(("ext", *k, val(m, *a, memo, places))),
                        Op::Call(_, _)
                            if m.root_binding(V::Inst(i)).is_some_and(|(slot, class)| {
                                class == 2 && slot >= i64::from(SLOT_TABLE_CBVS)
                            }) && m.dx_name(&inst.op).is_some_and(|n| n.starts_with("dx.op.createHandleFromBinding")) =>
                        {
                            // A table's constant view by its place, not its root CBV register (the
                            // registers are numbered by which places a translation reads).
                            let k = m.root_binding(V::Inst(i)).map_or(0, |(slot, _)| slot - i64::from(SLOT_TABLE_CBVS));
                            h(("tcbv", places.get(k as usize).copied()))
                        }
                        Op::Call(f, args) => {
                            let name = m.funcs.get(*f as usize).map(|f| f.name.clone());
                            let a: Vec<u64> = args.iter().map(|&x| val(m, x, memo, places)).collect();
                            h(("call", name, a))
                        }
                        Op::Phi(inc) => {
                            let mut a: Vec<u64> = inc.iter().map(|&(x, _)| val(m, x, memo, places)).collect();
                            a.sort_unstable();
                            h(("phi", ty, a))
                        }
                        Op::Gep(t, a, idx) => {
                            let ix: Vec<u64> = idx.iter().map(|&x| val(m, x, memo, places)).collect();
                            h(("gep", t.0, val(m, *a, memo, places), ix))
                        }
                        Op::Load(a) => h(("load", ty, val(m, *a, memo, places))),
                        other => h(("other", format!("{other:?}").len())),
                    };
                    memo.insert(i, x);
                    x
                }
            }
        }
        let mut roots: Vec<u64> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let inst = &self.insts[i as usize];
                let Op::Call(_, args) = &inst.op else { continue };
                let Some(name) = self.dx_name(&inst.op) else { continue };
                let k = |j: usize| match args.get(j) {
                    Some(V::Const(c)) => match self.consts.get(*c as usize) {
                        Some((_, Const::Int(x))) => Some(*x as u32),
                        _ => None,
                    },
                    _ => None,
                };
                let take = ((name.starts_with("dx.op.storeOutput") || name.starts_with("dx.op.storeVertexOutput"))
                    && k(1).is_some_and(|x| outs.contains(&x)))
                    || (name.starts_with("dx.op.storePrimitiveOutput") && k(1).is_some_and(|x| prims.contains(&x)))
                    || name.starts_with("dx.op.discard")
                    || name.starts_with("dx.op.setMeshOutputCounts")
                    || name.starts_with("dx.op.emitIndices");
                if take {
                    let a: Vec<u64> = args.iter().map(|&x| val(self, x, &mut memo, places)).collect();
                    roots.push(h((name.to_owned(), a)));
                }
            }
        }
        roots.sort_unstable();
        h(roots)
    }

    /// The invariant slice's roots as text, each expression to `depth` levels (debugging a
    /// slice hash mismatch).
    pub(crate) fn slice_dump(&self, outs: &[u32], prims: &[u32], depth: u32) -> Vec<String> {
        if depth == 0 {
            return self.slice_lines(outs, prims);
        }
        fn ex(m: &Module, v: V, d: u32) -> String {
            match v {
                V::Const(c) => format!("{:?}", m.consts.get(c as usize).map(|x| &x.1)),
                V::Inst(i) if d > 0 => {
                    let inst = &m.insts[i as usize];
                    match &inst.op {
                        Op::Call(f, args) => format!(
                            "{}({})",
                            m.funcs.get(*f as usize).map_or("?", |f| f.name.as_str()).trim_start_matches("dx.op."),
                            args.iter().map(|&a| ex(m, a, d - 1)).collect::<Vec<_>>().join(", ")
                        ),
                        Op::Phi(inc) => format!("phi[{}]", inc.iter().map(|&(a, _)| ex(m, a, d - 1)).collect::<Vec<_>>().join(" | ")),
                        Op::Bin(b, a, c) => format!("{b:?}({}, {})", ex(m, *a, d - 1), ex(m, *c, d - 1)),
                        Op::Cmp(p, a, c) => format!("cmp{p}({}, {})", ex(m, *a, d - 1), ex(m, *c, d - 1)),
                        Op::Select(a, b, c) => format!("sel({}, {}, {})", ex(m, *a, d - 1), ex(m, *b, d - 1), ex(m, *c, d - 1)),
                        Op::Cast(k, a) => format!("{k:?}({})", ex(m, *a, d - 1)),
                        Op::Extract(a, k) => format!("ext{k}({})", ex(m, *a, d - 1)),
                        other => format!("{other:?}").chars().take(60).collect(),
                    }
                }
                V::Inst(i) => format!("%{i}"),
                other => format!("{other:?}"),
            }
        }
        let reached = self.reached();
        let mut out = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let inst = &self.insts[i as usize];
                let Op::Call(_, args) = &inst.op else { continue };
                let Some(name) = self.dx_name(&inst.op) else { continue };
                let k = |j: usize| match args.get(j) {
                    Some(V::Const(c)) => match self.consts.get(*c as usize) {
                        Some((_, Const::Int(x))) => Some(*x as u32),
                        _ => None,
                    },
                    _ => None,
                };
                let take = ((name.starts_with("dx.op.storeOutput") || name.starts_with("dx.op.storeVertexOutput"))
                    && k(1).is_some_and(|x| outs.contains(&x)))
                    || (name.starts_with("dx.op.storePrimitiveOutput") && k(1).is_some_and(|x| prims.contains(&x)))
                    || name.starts_with("dx.op.discard")
                    || name.starts_with("dx.op.setMeshOutputCounts")
                    || name.starts_with("dx.op.emitIndices");
                if take {
                    out.push(ex(self, V::Inst(i), depth));
                }
            }
        }
        out.sort();
        out
    }

    /// The invariant slice as canonical lines: nodes numbered in depth-first post-order from
    /// the roots (block order), one line per node, so two slices diff line by line.
    fn slice_lines(&self, outs: &[u32], prims: &[u32]) -> Vec<String> {
        let reached = self.reached();
        let mut ids: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let mut lines: Vec<String> = Vec::new();
        fn node(m: &Module, i: u32, ids: &mut std::collections::HashMap<u32, usize>, lines: &mut Vec<String>) -> String {
            if let Some(&k) = ids.get(&i) {
                return format!("n{k}");
            }
            ids.insert(i, usize::MAX);
            let inst = &m.insts[i as usize];
            let mut arg = |v: V, ids: &mut std::collections::HashMap<u32, usize>, lines: &mut Vec<String>| match v {
                V::Inst(j) => match ids.get(&j) {
                    Some(&usize::MAX) => "loop".to_owned(),
                    _ => node(m, j, ids, lines),
                },
                V::Const(c) => format!("{:?}", m.consts.get(c as usize).map(|x| &x.1)),
                other => format!("{other:?}"),
            };
            let text = match &inst.op {
                Op::Call(f, args) => {
                    let a: Vec<String> = args.iter().map(|&x| arg(x, ids, lines)).collect();
                    format!("{}({})", m.funcs.get(*f as usize).map_or("?", |f| f.name.as_str()), a.join(", "))
                }
                Op::Phi(inc) => {
                    let mut a: Vec<String> = inc.iter().map(|&(x, _)| arg(x, ids, lines)).collect();
                    a.sort();
                    format!("phi[{}]", a.join(" | "))
                }
                Op::Bin(b, x, y) => format!("{b:?}({}, {})", arg(*x, ids, lines), arg(*y, ids, lines)),
                Op::Cmp(p, x, y) => format!("cmp{p}({}, {})", arg(*x, ids, lines), arg(*y, ids, lines)),
                Op::Select(a, b, c) => format!("sel({}, {}, {})", arg(*a, ids, lines), arg(*b, ids, lines), arg(*c, ids, lines)),
                Op::Cast(k, x) => format!("{k:?}({})", arg(*x, ids, lines)),
                Op::Extract(x, k) => format!("ext{k}({})", arg(*x, ids, lines)),
                Op::Load(x) => format!("load({})", arg(*x, ids, lines)),
                Op::Gep(t, x, idx) => {
                    let a: Vec<String> = idx.iter().map(|&y| arg(y, ids, lines)).collect();
                    format!("gep{}({}, {})", t.0, arg(*x, ids, lines), a.join(", "))
                }
                other => format!("{other:?}"),
            };
            let k = lines.len();
            lines.push(format!("n{k} = {text}"));
            ids.insert(i, k);
            format!("n{k}")
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let inst = &self.insts[i as usize];
                let Op::Call(_, args) = &inst.op else { continue };
                let Some(name) = self.dx_name(&inst.op) else { continue };
                let k = |j: usize| match args.get(j) {
                    Some(V::Const(c)) => match self.consts.get(*c as usize) {
                        Some((_, Const::Int(x))) => Some(*x as u32),
                        _ => None,
                    },
                    _ => None,
                };
                let take = ((name.starts_with("dx.op.storeOutput") || name.starts_with("dx.op.storeVertexOutput"))
                    && k(1).is_some_and(|x| outs.contains(&x)))
                    || (name.starts_with("dx.op.storePrimitiveOutput") && k(1).is_some_and(|x| prims.contains(&x)))
                    || name.starts_with("dx.op.discard")
                    || name.starts_with("dx.op.setMeshOutputCounts")
                    || name.starts_with("dx.op.emitIndices");
                if take {
                    let r = node(self, i, &mut ids, &mut lines);
                    lines.push(format!("root {r}"));
                }
            }
        }
        lines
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
    fn root_binding(&self, h: V) -> Option<(i64, i64)> {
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

    fn is_float_ty(&self, t: super::Ty) -> bool {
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
