//! [`MESH_PSO_OPT`](super::MESH_PSO_OPT): general structural DXIL optimization
//! passes targeting Mega-Mesh + Pixel PSO compile time and GPU frametime.
//!
//! 1. **64-bit packed equality narrowing** (`narrow_packed_i64_eq`): rewrites
//!    `icmp eq/ne i64 (or (zext a0) (shl (zext a1) 32)), (or (zext b0) (shl (zext b1) 32))`
//!    into 32-bit `and(icmp eq a0, b0, icmp eq a1, b1)` (or `or`/`ne`), removing
//!    `i64` shifts/zexts/compares on both zombie and live waterfall loops.
//! 2. **Zombie waterfall-loop elimination** (`eliminate_zombie_waterfall_loops`):
//!    removes single-block `waveReadLaneFirst` scalarization loops whose memory
//!    reads/samples are already 100% loop-invariant and whose loop-carried phis
//!    only capture loop-invariant values on lane match, collapsing the back-edge
//!    and dead descriptor-key chains.
//! 3. **Loop-Invariant Code Motion** (`licm`): hoists loop-invariant pure and
//!    non-aliasing read-only instructions from natural loop headers into their
//!    dedicated single-successor preheaders (zero speculation).
//! 4. **Non-speculative anticipable SRV load hoisting**
//!    (`hoist_anticipable_srv_loads`): hoists read-only SRV `rawBufferLoad`s
//!    executed on every path leaving a conditional branch up to the branch block
//!    (zero speculation), enabling dominator GVN and downstream CSE.
//! 5. **Dominator-tree late sinking** (`sink_dominator_tree`): bottom-up
//!    dominator-tree sinking of pure (and non-aliasing read-only) instructions
//!    to the LCA of their uses while strictly preserving loop nesting (never
//!    sinking into a loop not already containing the instruction), shrinking SSA
//!    live ranges and avoiding execution on untaken branches.
//! 6. **Raw buffer load mask narrowing** (`narrow_raw_load_masks`): tightens
//!    wide `rawBufferLoad` masks (`15`/`7`/`3`) to the tightest DXIL prefix
//!    mask (`7`/`3`/`1`) covering every extracted component (preserving loads
//!    whose lane-4 residency status is observed), eliminating dead memory traffic.

use std::collections::{HashMap, HashSet};

use super::super::{Bin, Cast, Inst, Module, Op, Term, TypeDef, V, for_each_operand, pred};
use super::{Effect, map_operands, successors};

impl Module {
    /// Whether `ty` is a scalar type valid as the result of a DXIL `select`.
    pub(super) fn is_select_legal_ty(&self, ty: super::super::Ty) -> bool {
        matches!(
            self.types.get(ty.0 as usize),
            Some(TypeDef::Int(1 | 16 | 32 | 64) | TypeDef::Half | TypeDef::Float | TypeDef::Double)
        )
    }

    /// Whether the module contains any memory-mutating store, atomic, or barrier
    /// that could alias a buffer/texture read (shader stage output writes like
    /// `storeOutput`/`storeVertexOutput` do not alias SRV/cbuffer reads).
    pub(super) fn has_aliasing_memory_write(&self) -> bool {
        let is_mem_write_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("rawBufferStore")
                    || name.starts_with("bufferStore")
                    || name.starts_with("textureStore")
                    || name.starts_with("atomic")
                    || name == "barrier"
            })
            .collect();
        for blk in &self.blocks {
            for &id in &blk.body {
                match &self.insts[id as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => return true,
                    Op::Call(f, _) if is_mem_write_fn[*f as usize] => return true,
                    _ => {}
                }
            }
        }
        false
    }

    /// Whether a call instruction is a read-only explicit-LOD / non-derivative
    /// DXIL read that has no side effects and does not depend on active quad
    /// neighbors (excludes implicit-derivative `sample` 60 / `calculateLOD` etc.).
    fn is_safe_readonly_call(&self, f: u32, args: &[V]) -> bool {
        let name = self.funcs[f as usize].name.as_str();
        let Some(short) = name.strip_prefix("dx.op.") else {
            return false;
        };
        let code = args.first().and_then(|&c| self.int_k(c)).map(|(_, k)| k);
        match code {
            Some(139) if short.starts_with("rawBufferLoad") => {
                args.get(1).is_some_and(|&h| self.is_readonly_srv(h))
            }
            Some(68) if short.starts_with("bufferLoad") => {
                args.get(1).is_some_and(|&h| self.is_readonly_srv(h))
            }
            Some(59) if short.starts_with("cbufferLoadLegacy") => true,
            Some(62) if short.starts_with("sampleLevel") => true,
            Some(65) if short.starts_with("sampleCmpLevelZero") => true,
            Some(66) if short.starts_with("textureLoad") => true,
            Some(73) if short.starts_with("textureGather") => true,
            Some(4) if short.starts_with("loadInput") => true,
            _ => false,
        }
    }

    fn is_discard_call(&self, id: u32) -> bool {
        matches!(
            &self.insts[id as usize].op,
            Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.discard"
        )
    }

    /// Unpacks a 64-bit value built as `or(zext i32 lo to i64, shl(zext i32 hi to i64, 32))`
    /// or a 64-bit integer constant into `(lo_i32, hi_i32)`.
    fn unpack_i64_pair(&mut self, v: V) -> Option<(V, V)> {
        if let Some((64, k)) = self.int_k(v) {
            return Some((self.i32(k as u32), self.i32((k >> 32) as u32)));
        }
        let V::Inst(oi) = v else { return None };
        let Op::Bin(Bin::Or, x, y) = self.insts[oi as usize].op else {
            return None;
        };
        let as_lo = |m: &Self, u: V| -> Option<V> {
            let V::Inst(zi) = u else { return None };
            let Op::Cast(Cast::ZExt, src) = m.insts[zi as usize].op else {
                return None;
            };
            (m.int_bits(m.type_of(src)) == Some(32)).then_some(src)
        };
        let as_hi = |m: &Self, u: V| -> Option<V> {
            let V::Inst(si) = u else { return None };
            let Op::Bin(Bin::Shl, base, sh) = m.insts[si as usize].op else {
                return None;
            };
            if m.int_k(sh) != Some((64, 32)) {
                return None;
            }
            as_lo(m, base)
        };
        if let (Some(lo), Some(hi)) = (as_lo(self, x), as_hi(self, y)) {
            Some((lo, hi))
        } else if let (Some(lo), Some(hi)) = (as_lo(self, y), as_hi(self, x)) {
            Some((lo, hi))
        } else {
            None
        }
    }

    /// Narrows 64-bit packed-pair `icmp eq`/`ne` into two 32-bit `icmp`s + `and`/`or`.
    pub(super) fn narrow_packed_i64_eq(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let mut pos = 0;
            while pos < self.blocks[b].body.len() {
                let id = self.blocks[b].body[pos];
                let Op::Cmp(p, lhs, rhs) = self.insts[id as usize].op else {
                    pos += 1;
                    continue;
                };
                if (p != pred::EQ && p != pred::NE)
                    || self.int_bits(self.type_of(lhs)) != Some(64)
                {
                    pos += 1;
                    continue;
                }
                let Some((a0, a1)) = self.unpack_i64_pair(lhs) else {
                    pos += 1;
                    continue;
                };
                let Some((b0, b1)) = self.unpack_i64_pair(rhs) else {
                    pos += 1;
                    continue;
                };
                let ty_i1 = self.insts[id as usize].ty;
                let c0 = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: ty_i1,
                    op: Op::Cmp(p, a0, b0),
                });
                let c1 = c0 + 1;
                self.insts.push(Inst {
                    ty: ty_i1,
                    op: Op::Cmp(p, a1, b1),
                });
                let comb = if p == pred::EQ { Bin::And } else { Bin::Or };
                self.insts[id as usize].op = Op::Bin(comb, V::Inst(c0), V::Inst(c1));
                self.blocks[b].body.splice(pos..pos, [c0, c1]);
                pos += 3;
                changed = true;
            }
        }
        changed
    }

    /// Eliminates single-block zombie `waveReadLaneFirst` waterfall loops whose
    /// memory/sample operations are already 100% loop-invariant and whose
    /// loop-carried phis only capture loop-invariant results upon lane match.
    pub(super) fn eliminate_zombie_waterfall_loops(&mut self) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let reached = self.reached();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            let succs = successors(self.blocks[b].term);
            for (idx, &s) in succs.iter().enumerate() {
                if !succs[..idx].contains(&s) {
                    preds[s].push(b);
                }
            }
        }
        let effects = self.effects();
        let mut changed = false;

        for l in 1..n {
            if !reached[l] {
                continue;
            }
            let Some(Term::CondBr(cont, t, f)) = self.blocks[l].term else {
                continue;
            };
            let (loop_on_true, exit) = if t == l && f != l {
                (true, f)
            } else if f == l && t != l {
                (false, t)
            } else {
                continue;
            };
            if preds[l].len() != 2 {
                continue;
            }
            let pre = if preds[l][0] == l {
                preds[l][1]
            } else if preds[l][1] == l {
                preds[l][0]
            } else {
                continue;
            };
            if pre == l {
                continue;
            }

            let mut in_loop: HashSet<u32> = HashSet::new();
            for &id in self.blocks[l].phis.iter().chain(&self.blocks[l].body) {
                in_loop.insert(id);
            }
            let is_inv = |v: V| !matches!(v, V::Inst(u) if in_loop.contains(&u));

            // 1. Collect waveReadLaneFirst calls on loop-invariant operands.
            let mut wrlf_arg: HashMap<u32, V> = HashMap::new();
            let mut body_ok = true;
            for &id in &self.blocks[l].body {
                match &self.insts[id as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                        body_ok = false;
                        break;
                    }
                    Op::Bin(op, _, rhs)
                        if self.int_bits(self.insts[id as usize].ty).is_some()
                            && matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem) =>
                    {
                        if matches!(op, Bin::SDiv)
                            || !self.int_k(*rhs).is_some_and(|(_, d)| d != 0)
                        {
                            body_ok = false;
                            break;
                        }
                    }
                    Op::Call(cf, args) => {
                        let fname = self.funcs[*cf as usize].name.as_str();
                        if fname.starts_with("dx.op.waveReadLaneFirst.")
                            && args.len() == 2
                            && self.int_k(args[0]) == Some((32, 118))
                            && is_inv(args[1])
                        {
                            wrlf_arg.insert(id, args[1]);
                        } else if effects[*cf as usize] == Effect::Pure
                            || self.is_safe_readonly_call(*cf, args)
                        {
                            // Allowed (loop-invariance checked below).
                        } else {
                            body_ok = false;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if !body_ok || wrlf_arg.is_empty() {
                continue;
            }

            // 2. Match conjunction of `waveReadLaneFirst(a_j) == a_j` checks.
            let is_match_conj = |m: &Self, root: V| -> bool {
                let mut stack = vec![root];
                let mut count = 0usize;
                let mut steps = 0usize;
                while let Some(v) = stack.pop() {
                    steps += 1;
                    if steps > 32 {
                        return false;
                    }
                    let V::Inst(vi) = v else { return false };
                    if !in_loop.contains(&vi) {
                        return false;
                    }
                    match m.insts[vi as usize].op {
                        Op::Bin(Bin::And, a, b) => {
                            stack.push(a);
                            stack.push(b);
                        }
                        Op::Cmp(pred::EQ, x, y) => {
                            let ok = match (x, y) {
                                (V::Inst(w), other) if wrlf_arg.get(&w) == Some(&other) => true,
                                (other, V::Inst(w)) if wrlf_arg.get(&w) == Some(&other) => true,
                                _ => false,
                            };
                            if !ok {
                                return false;
                            }
                            count += 1;
                        }
                        _ => return false,
                    }
                }
                count > 0
            };

            // Verify `neg` is exact boolean negation of `pos` (handling `xor(pos, true)`,
            // `select(a, xor(b, true), true)` for `!(a && b)`, `or(!a, !b)`, `icmp ne`).
            fn is_exact_not(m: &Module, neg: V, pos: V, depth: u32) -> bool {
                if depth == 0 {
                    return false;
                }
                let V::Inst(ni) = neg else { return false };
                match m.insts[ni as usize].op {
                    Op::Bin(Bin::Xor, x, y) => {
                        (x == pos && m.int_k(y) == Some((1, 1)))
                            || (y == pos && m.int_k(x) == Some((1, 1)))
                    }
                    Op::Select(c, t_v, f_v) if m.int_k(f_v) == Some((1, 1)) => {
                        // `select(c, t_v, true)` == `!c || t_v` == `!(c && !t_v)`.
                        if let V::Inst(pi) = pos
                            && let Op::Bin(Bin::And, pa, pb) = m.insts[pi as usize].op
                        {
                            (c == pa && is_exact_not(m, t_v, pb, depth - 1))
                                || (c == pb && is_exact_not(m, t_v, pa, depth - 1))
                        } else {
                            false
                        }
                    }
                    Op::Bin(Bin::Or, na, nb) => {
                        if let V::Inst(pi) = pos
                            && let Op::Bin(Bin::And, pa, pb) = m.insts[pi as usize].op
                        {
                            (is_exact_not(m, na, pa, depth - 1)
                                && is_exact_not(m, nb, pb, depth - 1))
                                || (is_exact_not(m, na, pb, depth - 1)
                                    && is_exact_not(m, nb, pa, depth - 1))
                        } else {
                            false
                        }
                    }
                    Op::Cmp(pred::NE, a, b) => {
                        if let V::Inst(pi) = pos
                            && let Op::Cmp(pred::EQ, pa, pb) = m.insts[pi as usize].op
                        {
                            (a == pa && b == pb) || (a == pb && b == pa)
                        } else {
                            false
                        }
                    }
                    _ => false,
                }
            }

            // Check whether `cap` is a loop iteration guard `iter + 1 < K` with `K >= 128`
            // (strictly larger than max DXIL wave size 128, so every active lane exits first).
            let is_safe_iter_cap = |m: &Self, cap: V| -> bool {
                let V::Inst(ci) = cap else { return false };
                let Op::Cmp(p, lhs, rhs) = m.insts[ci as usize].op else {
                    return false;
                };
                let (next_v, limit) = match p {
                    pred::IULT => {
                        let Some((32, k)) = m.int_k(rhs) else { return false };
                        (lhs, k)
                    }
                    pred::IULE => {
                        let Some((32, k)) = m.int_k(rhs) else { return false };
                        (lhs, k.saturating_add(1))
                    }
                    pred::IUGT => {
                        let Some((32, k)) = m.int_k(lhs) else { return false };
                        (rhs, k)
                    }
                    pred::IUGE => {
                        let Some((32, k)) = m.int_k(lhs) else { return false };
                        (rhs, k.saturating_add(1))
                    }
                    _ => return false,
                };
                if limit < 128 {
                    return false;
                }
                let V::Inst(ni) = next_v else { return false };
                let Op::Bin(Bin::Add, a, b) = m.insts[ni as usize].op else {
                    return false;
                };
                let phi_v = if m.int_k(b) == Some((32, 1)) {
                    a
                } else if m.int_k(a) == Some((32, 1)) {
                    b
                } else {
                    return false;
                };
                let V::Inst(pi) = phi_v else { return false };
                if !m.blocks[l].phis.contains(&pi) {
                    return false;
                }
                let Op::Phi(ref inc) = m.insts[pi as usize].op else {
                    return false;
                };
                if inc.len() != 2 {
                    return false;
                }
                let mut init_zero = false;
                let mut back_ok = false;
                for &(v, from) in inc {
                    if from == pre && m.int_k(v) == Some((32, 0)) {
                        init_zero = true;
                    } else if from == l && v == next_v {
                        back_ok = true;
                    }
                }
                init_zero && back_ok
            };

            // Find the unique `match_v` in `L` such that `cont` loops iff `!match_v (&& iter < K)`.
            let mut match_candidates: Vec<V> = Vec::new();
            for &id in &self.blocks[l].body {
                if self.int_bits(self.insts[id as usize].ty) == Some(1)
                    && is_match_conj(self, V::Inst(id))
                {
                    match_candidates.push(V::Inst(id));
                }
            }
            let found_match = if loop_on_true {
                let not_m_v = if let V::Inst(ci) = cont
                    && let Op::Bin(Bin::And, a, b) = self.insts[ci as usize].op
                {
                    if is_safe_iter_cap(self, b) {
                        Some(a)
                    } else if is_safe_iter_cap(self, a) {
                        Some(b)
                    } else {
                        None
                    }
                } else {
                    Some(cont)
                };
                not_m_v.and_then(|nm| {
                    match_candidates
                        .iter()
                        .copied()
                        .find(|&mv| is_exact_not(self, nm, mv, 4))
                        .map(|mv| (mv, Some(nm)))
                })
            } else {
                match_candidates
                    .iter()
                    .copied()
                    .find(|&mv| mv == cont)
                    .map(|mv| (mv, None))
            };
            let Some((match_v, not_match_v)) = found_match else {
                continue;
            };

            // 3. Taint analysis: any instruction depending on a loop phi or
            //    waveReadLaneFirst is tainted; read/sample calls must be untainted.
            let mut tainted: HashSet<u32> = HashSet::new();
            for &p in &self.blocks[l].phis {
                tainted.insert(p);
            }
            for &w in wrlf_arg.keys() {
                tainted.insert(w);
            }
            let mut read_tainted = false;
            for &id in &self.blocks[l].body {
                if tainted.contains(&id) {
                    continue;
                }
                let mut uses_taint = false;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v
                        && tainted.contains(&u)
                    {
                        uses_taint = true;
                    }
                });
                if uses_taint {
                    tainted.insert(id);
                    if let Op::Call(cf, args) = &self.insts[id as usize].op
                        && self.is_safe_readonly_call(*cf, args)
                    {
                        read_tainted = true;
                        break;
                    }
                }
            }
            if read_tainted {
                continue;
            }

            // 4. Find all values defined in `L` that escape outside `L`.
            let mut escaped: HashSet<u32> = HashSet::new();
            for ob in 0..n {
                if !reached[ob] || ob == l {
                    continue;
                }
                for &id in self.blocks[ob].phis.iter().chain(&self.blocks[ob].body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v
                            && in_loop.contains(&u)
                        {
                            escaped.insert(u);
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[ob].term
                    && in_loop.contains(&c)
                {
                    escaped.insert(c);
                }
            }

            // Map each escaping tainted value `u` -> loop-invariant replacement `inv_v`.
            let mut ext_repl: HashMap<u32, V> = HashMap::new();
            let mut escape_ok = true;
            for &e in &escaped {
                if !tainted.contains(&e) {
                    continue;
                }
                if self.blocks[l].phis.contains(&e) {
                    // A loop phi escaping directly (not through its update select) is not handled.
                    escape_ok = false;
                    break;
                }
                let Op::Select(sc, st, sf) = self.insts[e as usize].op else {
                    escape_ok = false;
                    break;
                };
                let inv_and_phi = if sc == match_v {
                    Some((st, sf))
                } else if not_match_v == Some(sc) || is_exact_not(self, sc, match_v, 4) {
                    Some((sf, st))
                } else {
                    None
                };
                let Some((inv_v, phi_v)) = inv_and_phi else {
                    escape_ok = false;
                    break;
                };
                if let V::Inst(u) = inv_v
                    && tainted.contains(&u)
                {
                    escape_ok = false;
                    break;
                }
                let V::Inst(pi) = phi_v else {
                    escape_ok = false;
                    break;
                };
                if !self.blocks[l].phis.contains(&pi) {
                    escape_ok = false;
                    break;
                }
                let Op::Phi(ref inc) = self.insts[pi as usize].op else {
                    escape_ok = false;
                    break;
                };
                let back_matches = inc.len() == 2
                    && inc.iter().any(|&(v, from)| from == l && v == V::Inst(e))
                    && inc.iter().any(|&(_, from)| from == pre);
                if !back_matches {
                    escape_ok = false;
                    break;
                }
                ext_repl.insert(e, inv_v);
            }
            if !escape_ok {
                continue;
            }

            // 5. Apply rewrite: substitute escaping selects with their loop-invariant
            //    results, strip loop phis and tainted instructions, and turn the loop
            //    into a straight-line fallthrough `Br(exit)`.
            if !ext_repl.is_empty() {
                for ob in 0..n {
                    if !reached[ob] || ob == l {
                        continue;
                    }
                    for &id in self.blocks[ob].phis.iter().chain(&self.blocks[ob].body) {
                        map_operands(&mut self.insts[id as usize].op, |v| match v {
                            V::Inst(u) => ext_repl.get(&u).copied().unwrap_or(v),
                            _ => v,
                        });
                    }
                    if let Some(Term::CondBr(V::Inst(c), ct, cf)) = self.blocks[ob].term
                        && let Some(&nv) = ext_repl.get(&c)
                    {
                        self.blocks[ob].term = Some(Term::CondBr(nv, ct, cf));
                    }
                }
            }
            self.blocks[l].phis.clear();
            self.blocks[l].body.retain(|id| !tainted.contains(id));
            self.blocks[l].term = Some(Term::Br(exit));
            changed = true;
        }
        changed
    }

    /// Computes natural loops keyed by loop header: returns `(idom, depth, loops, order, preds)`
    /// where `loops[hdr]` is the sorted list of blocks in the natural loop headed by `hdr`.
    pub(super) fn natural_loops(
        &self,
    ) -> (Vec<usize>, Vec<u32>, Vec<Vec<usize>>, Vec<usize>, Vec<Vec<usize>>) {
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut idom = vec![usize::MAX; n];
        let mut depth = vec![0u32; n];
        for &b in &tree.order {
            for &c in &tree.children[b] {
                idom[c] = b;
                depth[c] = depth[b] + 1;
            }
        }
        let doms = |a: usize, mut b: usize| -> bool {
            if a == usize::MAX || b == usize::MAX {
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
        let mut loop_of_hdr: HashMap<usize, HashSet<usize>> = HashMap::new();
        for &latch in &tree.order {
            for &hdr in successors(self.blocks[latch].term).iter() {
                if doms(hdr, latch) {
                    let set = loop_of_hdr.entry(hdr).or_default();
                    set.insert(hdr);
                    if set.insert(latch) {
                        let mut work = vec![latch];
                        while let Some(x) = work.pop() {
                            for &p in &tree.preds[x] {
                                if set.insert(p) {
                                    work.push(p);
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut hdr_loops: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (hdr, set) in loop_of_hdr {
            let mut v: Vec<usize> = set.into_iter().collect();
            v.sort_unstable();
            hdr_loops[hdr] = v;
        }
        (idom, depth, hdr_loops, tree.order, tree.preds)
    }

    /// Loop-Invariant Code Motion: hoists loop-invariant pure (and, when
    /// `allow_reads` is set, non-aliasing read-only) instructions out of
    /// natural loop headers into their dedicated single-successor preheader
    /// (zero speculation).
    pub(super) fn licm(
        &mut self,
        pure_lane_id: bool,
        pure_helper_lane: bool,
        allow_reads: bool,
        cs_hot: bool,
    ) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let (idom, depth, hdr_loops, order, preds) = self.natural_loops();
        let effects = self.effects_with_lane_id(pure_lane_id, pure_helper_lane);
        let no_buf_stores = !self.stores_to_buffers();

        let doms = |a: usize, mut b: usize| -> bool {
            if a == usize::MAX || b == usize::MAX {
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

        let is_any_write_or_bar = |m: &Self, id: u32| -> bool {
            match &m.insts[id as usize].op {
                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                Op::Call(f, _) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    let short = name.strip_prefix("dx.op.").unwrap_or(name);
                    short.starts_with("rawBufferStore")
                        || short.starts_with("bufferStore")
                        || short.starts_with("textureStore")
                        || short.starts_with("atomic")
                        || short == "barrier"
                        || short == "discard"
                }
                _ => false,
            }
        };

        let is_buf_write_or_bar = |m: &Self, id: u32| -> bool {
            if no_buf_stores {
                return false;
            }
            match &m.insts[id as usize].op {
                Op::Call(f, _) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    let short = name.strip_prefix("dx.op.").unwrap_or(name);
                    short.starts_with("rawBufferStore")
                        || short.starts_with("bufferStore")
                        || short.starts_with("atomic")
                        || short == "barrier"
                }
                _ => false,
            }
        };

        let is_pure_non_trap = |m: &Self, id: u32| -> bool {
            match &m.insts[id as usize].op {
                Op::Bin(op, _, rhs) => {
                    if m.int_bits(m.insts[id as usize].ty).is_some()
                        && matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem)
                    {
                        !matches!(op, Bin::SDiv) && m.int_k(*rhs).is_some_and(|(_, d)| d != 0)
                    } else {
                        true
                    }
                }
                Op::Cast(..)
                | Op::Cmp(..)
                | Op::Select(..)
                | Op::Extract(..)
                | Op::Gep(..) => true,
                Op::Call(cf, _) => effects[*cf as usize] == Effect::Pure,
                _ => false,
            }
        };

        let mut def_bb = vec![usize::MAX; self.insts.len()];
        for &b in &order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_bb[id as usize] = b;
            }
        }

        let mut changed = false;
        let hdr_iter: Vec<usize> = if cs_hot {
            order.iter().rev().copied().collect()
        } else {
            order.clone()
        };
        for hdr in hdr_iter {
            if hdr_loops[hdr].is_empty() {
                continue;
            }
            let loop_set: HashSet<usize> = hdr_loops[hdr].iter().copied().collect();
            // Require a unique outside-loop predecessor `pre` whose sole successor is `hdr`.
            let mut outside_pre: Option<usize> = None;
            let mut multi_out = false;
            for &p in &preds[hdr] {
                if !loop_set.contains(&p) {
                    if outside_pre.is_some() {
                        multi_out = true;
                        break;
                    }
                    outside_pre = Some(p);
                }
            }
            let Some(pre) = outside_pre else { continue };
            if multi_out || !matches!(self.blocks[pre].term, Some(Term::Br(dst)) if dst == hdr) {
                continue;
            }

            let loop_has_writes = hdr_loops[hdr]
                .iter()
                .any(|&b| self.blocks[b].body.iter().any(|&id| is_any_write_or_bar(self, id)));
            let loop_has_buf_writes = cs_hot
                && hdr_loops[hdr]
                    .iter()
                    .any(|&b| self.blocks[b].body.iter().any(|&id| is_buf_write_or_bar(self, id)));
            let loop_has_discard = hdr_loops[hdr]
                .iter()
                .any(|&b| self.blocks[b].body.iter().any(|&id| self.is_discard_call(id)));

            let latches: Vec<usize> = preds[hdr]
                .iter()
                .copied()
                .filter(|p| loop_set.contains(p))
                .collect();

            // Ordered loop blocks in RPO order.
            let loop_blocks: Vec<usize> = if cs_hot && !loop_has_discard {
                order
                    .iter()
                    .copied()
                    .filter(|b| loop_set.contains(b))
                    .collect()
            } else {
                vec![hdr]
            };

            let allow_data_loads = !cs_hot || hdr_loops[hdr].len() <= 24;
            // For conditional loop blocks (or non-header blocks of giant loops),
            // mark only lightweight immutable descriptor/table/shift handle chains so
            // we hoist scalar resource handles without speculating bulk float data.
            let mut handle_chain: HashSet<u32> = HashSet::new();
            if cs_hot && allow_reads && !loop_has_discard && loop_blocks.len() > 1 {
                for &b in loop_blocks.iter().rev() {
                    if b == hdr || (allow_data_loads && latches.iter().all(|&l| doms(b, l))) {
                        continue;
                    }
                    for &id in self.blocks[b].body.iter().rev() {
                        let is_seed = match &self.insts[id as usize].op {
                            Op::Call(cf, args) => {
                                let name = self.funcs[*cf as usize].name.as_str();
                                matches!(
                                    name,
                                    "dx.op.createHandleFromBinding"
                                        | "dx.op.createHandleFromHeap"
                                        | "dx.op.annotateHandle"
                                ) || ((name.starts_with("dx.op.rawBufferLoad.")
                                    || name.starts_with("dx.op.bufferLoad."))
                                    && args.get(1).is_some_and(|&h| {
                                        self.is_hoistable_host_table(h, true)
                                    }))
                            }
                            _ => false,
                        };
                        if is_seed {
                            handle_chain.insert(id);
                        }
                        if handle_chain.contains(&id) {
                            for_each_operand(&self.insts[id as usize].op, |v| {
                                if let V::Inst(u) = v {
                                    let db = def_bb[u as usize];
                                    if db != usize::MAX
                                        && loop_set.contains(&db)
                                        && is_pure_non_trap(self, u)
                                    {
                                        handle_chain.insert(u);
                                    }
                                }
                            });
                        }
                    }
                }
            }

            let mut hoisted = Vec::new();
            let max_rounds = if cs_hot { 6 } else { 1 };
            for _ in 0..max_rounds {
                let before = hoisted.len();
                for &b in &loop_blocks {
                    let is_uncond = b == hdr || latches.iter().all(|&l| doms(b, l));
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    let mut seen_discard = false;

                    for id in body {
                        if self.is_discard_call(id) {
                            seen_discard = true;
                        }
                        let mut all_out = true;
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(u) = v {
                                let db = def_bb[u as usize];
                                if db == usize::MAX || loop_set.contains(&db) {
                                    all_out = false;
                                }
                            }
                        });
                        let hoistable = all_out
                            && !seen_discard
                            && if is_uncond && (allow_data_loads || b == hdr) {
                                match &self.insts[id as usize].op {
                                    Op::Call(cf, args) => {
                                        if effects[*cf as usize] == Effect::Pure {
                                            true
                                        } else if !allow_reads {
                                            false
                                        } else {
                                            let name = self.funcs[*cf as usize].name.as_str();
                                            let short =
                                                name.strip_prefix("dx.op.").unwrap_or(name);
                                            if cs_hot && short.starts_with("cbufferLoadLegacy") {
                                                allow_data_loads
                                            } else if cs_hot
                                                && (short.starts_with("rawBufferLoad")
                                                    || short.starts_with("bufferLoad"))
                                            {
                                                args.get(1).is_some_and(|&h| {
                                                    self.is_hoistable_host_table(h, true)
                                                        || (allow_data_loads
                                                            && !loop_has_buf_writes
                                                            && self.is_readonly_srv(h))
                                                })
                                            } else {
                                                b == hdr
                                                    && allow_data_loads
                                                    && !loop_has_writes
                                                    && self.is_safe_readonly_call(*cf, args)
                                            }
                                        }
                                    }
                                    _ => is_pure_non_trap(self, id),
                                }
                            } else {
                                handle_chain.contains(&id)
                            };
                        if hoistable {
                            hoisted.push(id);
                            def_bb[id as usize] = pre;
                        } else {
                            kept.push(id);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if hoisted.len() == before {
                    break;
                }
            }
            if !hoisted.is_empty() {
                self.blocks[pre].body.extend(hoisted);
                changed = true;
            }
        }
        changed
    }

    /// Non-speculative anticipable hoisting of read-only SRV `rawBufferLoad`s
    /// when a module has no aliasing memory writes (or, under `cs_hot`, for
    /// read-only SRVs when the module writes no buffers, and for immutable host
    /// tables unconditionally): if every path leaving a conditional branch `b`
    /// unconditionally executes the exact same read-only SRV `rawBufferLoad`
    /// (with operands dominating `b`), hoists one copy into `b` so dominator
    /// GVN replaces all copies below.
    pub(super) fn hoist_anticipable_srv_loads(&mut self, cs_hot: bool) -> bool {
        let n = self.blocks.len();
        if n <= 2 {
            return false;
        }
        let has_alias_write = self.has_aliasing_memory_write();
        if !cs_hot && has_alias_write {
            return false;
        }
        let allow_all_readonly_srv = !has_alias_write || (cs_hot && !self.stores_to_buffers());
        let tree = self.dominator_tree();
        let mut idom = vec![usize::MAX; n];
        let mut depth = vec![0u32; n];
        for &b in &tree.order {
            for &c in &tree.children[b] {
                idom[c] = b;
                depth[c] = depth[b] + 1;
            }
        }
        let doms = |a: usize, mut b: usize| -> bool {
            if a == usize::MAX || b == usize::MAX {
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
        let mut def_bb = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_bb[id as usize] = b;
            }
        }

        // Collect all read-only SRV rawBufferLoad keys that occur in >= 2 blocks.
        #[derive(Clone, PartialEq, Eq, Hash)]
        struct LoadKey {
            func: u32,
            args: Vec<V>,
        }
        let mut key_id: HashMap<LoadKey, usize> = HashMap::new();
        let mut key_info: Vec<(LoadKey, super::super::Ty)> = Vec::new();
        let mut blk_keys: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut key_block_count: Vec<usize> = Vec::new();

        for &b in &tree.order {
            let mut seen_in_b: HashSet<usize> = HashSet::new();
            for &id in &self.blocks[b].body {
                if self.is_discard_call(id) {
                    break;
                }
                let Op::Call(cf, ref args) = self.insts[id as usize].op else {
                    continue;
                };
                if !self.funcs[cf as usize].name.starts_with("dx.op.rawBufferLoad.")
                    || args.len() != 6
                    || self.int_k(args[0]) != Some((32, 139))
                    || !(if allow_all_readonly_srv {
                        self.is_readonly_srv(args[1])
                    } else {
                        self.is_hoistable_host_table(args[1], true)
                    })
                {
                    continue;
                }
                let k = LoadKey {
                    func: cf,
                    args: args.clone(),
                };
                let kid = match key_id.get(&k) {
                    Some(&existing) => existing,
                    None => {
                        let next = key_info.len();
                        key_info.push((k.clone(), self.insts[id as usize].ty));
                        key_id.insert(k, next);
                        key_block_count.push(0);
                        next
                    }
                };
                if seen_in_b.insert(kid) {
                    blk_keys[b].push(kid);
                    key_block_count[kid] += 1;
                }
            }
        }

        // Keep only keys that appear in >= 2 distinct blocks.
        let dup_keys: Vec<usize> = (0..key_info.len())
            .filter(|&k| key_block_count[k] >= 2)
            .collect();
        if dup_keys.is_empty() {
            return false;
        }
        let dup_map: HashMap<usize, usize> = dup_keys
            .iter()
            .enumerate()
            .map(|(di, &kid)| (kid, di))
            .collect();
        let n_dup = dup_keys.len();

        // Backward anticipability dataflow (bitsets of u64 words) for the duplicate keys.
        let words = n_dup.div_ceil(64);
        let mut own = vec![vec![0u64; words]; n];
        let mut blk_has_discard = vec![false; n];
        for &b in &tree.order {
            blk_has_discard[b] = self.blocks[b].body.iter().any(|&id| self.is_discard_call(id));
            for &kid in &blk_keys[b] {
                if let Some(&di) = dup_map.get(&kid) {
                    own[b][di / 64] |= 1u64 << (di % 64);
                }
            }
        }
        let mut ant = own.clone();
        loop {
            let mut prog = false;
            for &b in tree.order.iter().rev() {
                if blk_has_discard[b] {
                    continue;
                }
                let succs = successors(self.blocks[b].term);
                if succs.is_empty() {
                    continue;
                }
                for w in 0..words {
                    let mut inter = !0u64;
                    for &s in succs.iter() {
                        inter &= ant[s][w];
                    }
                    let nv = own[b][w] | inter;
                    if nv != ant[b][w] {
                        ant[b][w] = nv;
                        prog = true;
                    }
                }
            }
            if !prog {
                break;
            }
        }

        // Hoist at the highest branch `b` where both arms anticipate `di` and all
        // operands dominate `b` (and no ancestor of `b` already has/hoisted `di`).
        let mut hoisted_at_or_above = own.clone();
        let mut changed = false;
        for &b in &tree.order {
            if b != 0 && idom[b] != usize::MAX {
                let p = idom[b];
                for w in 0..words {
                    hoisted_at_or_above[b][w] |= hoisted_at_or_above[p][w];
                }
            }
            if blk_has_discard[b] {
                continue;
            }
            let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                continue;
            };
            if t == f {
                continue;
            }
            for w in 0..words {
                let mut cand = (ant[t][w] & ant[f][w]) & !hoisted_at_or_above[b][w];
                while cand != 0 {
                    let bit = cand.trailing_zeros() as usize;
                    cand &= cand - 1;
                    let di = w * 64 + bit;
                    let kid = dup_keys[di];
                    let (ref lk, ty) = key_info[kid];
                    let args_dom = lk.args.iter().all(|&v| match v {
                        V::Inst(u) => doms(def_bb[u as usize], b),
                        _ => true,
                    });
                    if !args_dom {
                        continue;
                    }
                    let new_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty,
                        op: Op::Call(lk.func, lk.args.clone()),
                    });
                    self.blocks[b].body.push(new_id);
                    def_bb.push(b);
                    hoisted_at_or_above[b][w] |= 1u64 << bit;
                    changed = true;
                }
            }
        }
        changed
    }

    /// Click-style bottom-up dominator-tree late sinking: moves pure (and, in
    /// write-free shaders, read-only explicit-LOD) instructions down to the
    /// dominator LCA of all their uses, strictly preserving loop nesting
    /// (never sinking into any loop that does not already contain the def).
    ///
    /// This slashes SSA live ranges across basic blocks and loops (directly
    /// cutting NVIDIA `CreatePipelineState` register-allocator cost) and skips
    /// execution on untaken branches.
    ///
    /// With `pressure` ([`LIVE_RANGE`](super::LIVE_RANGE)) a value moves only
    /// when the operands it would keep live longer (those not live into the
    /// block it moves to, and not moved there with it) weigh no more than it
    /// does: a value of three operands that die where it is made stays.
    pub(super) fn sink_dominator_tree(
        &mut self,
        pure_lane_id: bool,
        pure_helper_lane: bool,
        pressure: bool,
    ) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let (idom, depth, hdr_loops, order, _) = self.natural_loops();
        let effects = self.effects_with_lane_id(pure_lane_id, pure_helper_lane);
        let write_free = !self.has_aliasing_memory_write();

        // For each block `b`, list the sorted loop headers containing `b`.
        let mut enclosing: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (hdr, members) in hdr_loops.iter().enumerate() {
            for &m in members {
                enclosing[m].push(hdr);
            }
        }
        let loops_subset = |dest: usize, cur: usize| -> bool {
            let d = &enclosing[dest];
            if d.is_empty() {
                return true;
            }
            let c = &enclosing[cur];
            if d.len() > c.len() {
                return false;
            }
            d.iter().all(|h| c.binary_search(h).is_ok())
        };

        let dom_lca = |mut a: usize, mut b: usize| -> usize {
            if a == usize::MAX {
                return b;
            }
            if b == usize::MAX {
                return a;
            }
            while depth[a] > depth[b] {
                a = idom[a];
            }
            while depth[b] > depth[a] {
                b = idom[b];
            }
            while a != b {
                a = idom[a];
                b = idom[b];
            }
            a
        };

        let n_insts = self.insts.len();
        let mut placed = vec![usize::MAX; n_insts];
        for &b in &order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                placed[id as usize] = b;
            }
        }

        // Build use lists: each use of `u` is either an instruction whose current
        // block is `placed[uid]` or a fixed block (Phi incoming pred / CondBr).
        #[derive(Clone, Copy)]
        enum UseSite {
            Inst(u32),
            Fixed(usize),
        }
        let mut uses: Vec<Vec<UseSite>> = vec![Vec::new(); n_insts];
        for &b in &order {
            for &p in &self.blocks[b].phis {
                if let Op::Phi(ref inc) = self.insts[p as usize].op {
                    for &(v, from) in inc {
                        if let V::Inst(u) = v {
                            uses[u as usize].push(UseSite::Fixed(from));
                        }
                    }
                }
            }
            for &id in &self.blocks[b].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize].push(UseSite::Inst(id));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term {
                uses[c as usize].push(UseSite::Fixed(b));
            }
        }

        // With `pressure`, a read-only view's loads move too where the
        // program writes no buffer (nothing between can change them).
        let loads_move = pressure && !self.stores_to_buffers();
        let live_in = if pressure {
            self.liveness(&order, &placed).0
        } else {
            Vec::new()
        };

        // Bottom-up walk in reverse RPO and reverse body order (every non-Phi user
        // is processed before its operands, so chains sink together and reversing
        // `sunk_to[dest]` preserves strict def-before-use topological order).
        let mut sunk_to: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut changed = false;

        for &cur in order.iter().rev() {
            if self.blocks[cur].body.is_empty() {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[cur].body);
            let mut kept_rev = Vec::with_capacity(body.len());

            for id in body.into_iter().rev() {
                let sinkable = !uses[id as usize].is_empty()
                    && match &self.insts[id as usize].op {
                        Op::Bin(op, _, rhs) => {
                            if self.int_bits(self.insts[id as usize].ty).is_some()
                                && matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem)
                            {
                                !matches!(op, Bin::SDiv)
                                    && self.int_k(*rhs).is_some_and(|(_, d)| d != 0)
                            } else {
                                true
                            }
                        }
                        Op::Cast(..)
                        | Op::Cmp(..)
                        | Op::Select(..)
                        | Op::Extract(..)
                        | Op::Gep(..) => true,
                        Op::Call(cf, args) => {
                            effects[*cf as usize] == Effect::Pure
                                || (write_free && self.is_safe_readonly_call(*cf, args))
                                || self.is_loop_remat_load(id, loads_move)
                        }
                        _ => false,
                    };

                if !sinkable {
                    kept_rev.push(id);
                    continue;
                }

                let mut lca = usize::MAX;
                let mut valid = true;
                for site in &uses[id as usize] {
                    let ub = match *site {
                        UseSite::Inst(uid) => placed[uid as usize],
                        UseSite::Fixed(fb) => fb,
                    };
                    if ub == usize::MAX {
                        valid = false;
                        break;
                    }
                    lca = dom_lca(lca, ub);
                }
                if !valid || lca == usize::MAX {
                    kept_rev.push(id);
                    continue;
                }

                // Walk up from `lca` until `dest` is not inside any loop that
                // doesn't also enclose `cur` (and never walk past `cur`).
                let mut dest = lca;
                while dest != cur && dest != usize::MAX && !loops_subset(dest, cur) {
                    dest = idom[dest];
                }
                let lengthens = |m: &Self| -> bool {
                    let mut cost = 0;
                    for_each_operand(&m.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v
                            && !live_in[dest].get(u)
                            && placed[u as usize] != dest
                        {
                            cost += m.value_weight(u);
                        }
                    });
                    // A load is as many values as the components read.
                    let mut weight = m.value_weight(id);
                    if weight == 0 && matches!(m.insts[id as usize].op, Op::Call(..)) {
                        let mut seen: Vec<u32> = Vec::new();
                        for site in &uses[id as usize] {
                            if let UseSite::Inst(uid) = *site
                                && let Op::Extract(_, i) = m.insts[uid as usize].op
                                && !seen.contains(&i)
                            {
                                seen.push(i);
                            }
                        }
                        weight = seen.len() as u32;
                    }
                    cost > weight
                };
                if dest != cur
                    && dest != usize::MAX
                    && depth[dest] > depth[cur]
                    && !(pressure && lengthens(self))
                {
                    placed[id as usize] = dest;
                    sunk_to[dest].push(id);
                    changed = true;
                } else {
                    kept_rev.push(id);
                }
            }
            kept_rev.reverse();
            self.blocks[cur].body = kept_rev;
        }

        if changed {
            for b in 0..n {
                if !sunk_to[b].is_empty() {
                    let mut prefix = std::mem::take(&mut sunk_to[b]);
                    prefix.reverse();
                    prefix.extend(std::mem::take(&mut self.blocks[b].body));
                    self.blocks[b].body = prefix;
                }
            }
        }
        changed
    }

    /// Narrows wide `rawBufferLoad` component masks (`15`/`7`/`3`) to the
    /// tightest DXIL prefix mask (`7`/`3`/`1`) covering all actually-extracted
    /// lanes, cutting wasted GPU memory bandwidth and VGPR pressure when
    /// trailing components become dead.
    pub(super) fn narrow_raw_load_masks(&mut self) -> bool {
        let reached = self.reached();
        let n_insts = self.insts.len();
        let mut bad_use = vec![false; n_insts];
        let mut max_lane: Vec<i8> = vec![-1; n_insts];

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(u) = v {
                        bad_use[u as usize] = true;
                    }
                });
            }
            for &id in &blk.body {
                if let Op::Extract(V::Inst(src), lane) = self.insts[id as usize].op {
                    if lane < 4 {
                        let l = lane as i8;
                        if l > max_lane[src as usize] {
                            max_lane[src as usize] = l;
                        }
                    } else {
                        bad_use[src as usize] = true;
                    }
                } else {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            bad_use[u as usize] = true;
                        }
                    });
                }
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                bad_use[c as usize] = true;
            }
        }

        let mut to_narrow: Vec<(u32, u8)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                if bad_use[id as usize] || max_lane[id as usize] < 0 {
                    continue;
                }
                let Op::Call(cf, ref args) = self.insts[id as usize].op else {
                    continue;
                };
                if args.len() != 6
                    || !self.funcs[cf as usize].name.starts_with("dx.op.rawBufferLoad.")
                    || self.int_k(args[0]) != Some((32, 139))
                {
                    continue;
                }
                let Some((8, cur_mask)) = self.int_k(args[4]) else {
                    continue;
                };
                if !matches!(cur_mask, 3 | 7 | 15) {
                    continue;
                }
                let need = (1u64 << (max_lane[id as usize] as u32 + 1)) - 1;
                if need < cur_mask {
                    to_narrow.push((id, need as u8));
                }
            }
        }

        if to_narrow.is_empty() {
            return false;
        }
        for (id, mask) in to_narrow {
            let mv = self.i8(mask);
            if let Op::Call(_, ref mut args) = self.insts[id as usize].op {
                args[4] = mv;
            }
        }
        true
    }
}
