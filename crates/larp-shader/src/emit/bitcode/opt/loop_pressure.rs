//! [`LIVE_RANGE`](super::LIVE_RANGE) for compute programs that hold more
//! than [`FLOOR`] values at once: values a loop only reads, made again in
//! the loop.
//!
//! A raymarch's setup computes, before its loop, the values every step
//! reads: loads of the title's buffers at addresses fixed for the thread,
//! with the casts, selects and integer arithmetic over them. The console
//! keeps the uniform ones in scalar registers; translated, each is one value
//! live from the setup through every step of the loop, and with
//! `HOIST`/`MESH_PSO_OPT`'s loop-invariant motion more come out of the loop
//! to join them.
//!
//! [`Module::crush_loop_pressure`] takes the loop the program's peak is in
//! (and the loops around it) and, of the values live through that loop that
//! it only reads inside, makes again at their uses those whose leaves weigh
//! less than they do: the components of one load share its address, so the
//! address is kept live through the loop in the place of up to four
//! components, and the load is made again where they are read. A load is
//! made again only from a read-only view in a program that writes no buffer
//! (nothing can change what it reads, so the copy reads the same bits),
//! never inside a loop nested in the one it is made again for (it goes in
//! front of that loop instead), and float arithmetic a driver could fuse
//! with what it feeds is never made again. Each round is kept only where the
//! program's peak ([`Module::register_peak`]) falls, and the pass as a whole
//! only where it ends below where it began.

use std::collections::HashMap;

use super::super::{Bin, Module, Op, Term, TypeDef, V, for_each_operand};
use super::successors;

/// Programs at or under this many values live at once are left alone.
const FLOOR: u32 = 128;
/// Rounds of [`Module::crush_loop_pressure`].
const ROUNDS: usize = 8;
/// Most instructions made again for one value.
const MAX_TREE: usize = 8;
/// Most blocks a value is made again in.
const MAX_BLOCKS: usize = 8;
/// Most blocks above the peak whose dominated blocks are tried as a region.
const MAX_REGIONS: usize = 32;

/// One value made again in one loop.
struct Candidate {
    /// The value, then what it is made of that is made with it (the
    /// operands live into the loop are leaves, read where they are).
    tree: Vec<u32>,
    /// The leaves not live into the loop, which now are.
    cost_leaves: Vec<u32>,
    /// The candidates among its leaves (made again with it, so it reads
    /// their copies).
    cand_leaves: Vec<u32>,
    /// Where it is made again: the block, and the first instruction there
    /// that reads it (`None`: the block's end, for a phi's incoming value,
    /// the branch, or in front of a nested loop).
    points: Vec<(usize, Option<u32>)>,
    /// Its reads in the loop: (block, instruction or `None` for the
    /// block's end), and the block whose copy it reads.
    sites: Vec<(usize, Option<u32>, usize)>,
}

impl Module {
    /// See the module notes.
    pub(super) fn crush_loop_pressure(&mut self) {
        if !self.is_compute || self.blocks.len() <= 2 {
            return;
        }
        let start = self.register_peak();
        if start <= FLOOR {
            return;
        }
        let readonly_ok = !self.stores_to_buffers();
        let saved = (self.insts.clone(), self.blocks.clone());
        // A load's components are read where it is made, so a component
        // live through a loop is a value live into it.
        self.read_components_at_calls();
        let mut peak = start;
        // The loops first; then, where they leave the peak, the regions
        // above it in the loop's step too.
        for regions in [false, true] {
            for _ in 0..ROUNDS {
                if peak <= FLOOR {
                    break;
                }
                let round = (self.insts.clone(), self.blocks.clone());
                if !self.remat_loop_round(readonly_ok, regions) {
                    break;
                }
                self.drop_dead_insts();
                let now = self.register_peak();
                if now >= peak {
                    (self.insts, self.blocks) = round;
                    break;
                }
                peak = now;
            }
        }
        if peak >= start {
            (self.insts, self.blocks) = saved;
        }
    }

    /// Whether `id` gives the same bits wherever its operands are, with no
    /// effect and no fault, and nothing a driver could fuse into a rounding
    /// of its own: integer arithmetic, casts, compares and selects; float
    /// negation, `FAbs`, `Saturate`, `FMin`/`FMax`.
    fn is_loop_remat_op(&self, id: u32) -> bool {
        if self.is_cheap_remat(id, true) {
            return true;
        }
        let inst = &self.insts[id as usize];
        let float = matches!(
            self.types.get(inst.ty.0 as usize),
            Some(TypeDef::Float | TypeDef::Half)
        );
        match &inst.op {
            Op::Bin(Bin::Sub, a, _) => float && self.float_k(*a) == Some(0.0),
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                float
                    && match name {
                        "dx.op.unary.f32" | "dx.op.unary.f16" => {
                            matches!(self.int_k(args[0]), Some((32, 6 | 7)))
                        }
                        "dx.op.binary.f32" | "dx.op.binary.f16" => {
                            matches!(self.int_k(args[0]), Some((32, 35 | 36)))
                        }
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    /// Whether `id` is a read of a buffer nothing in the program writes,
    /// through a read-only view (`readonly_ok`: the program writes no
    /// buffer): made again, it reads the same bits.
    pub(super) fn is_loop_remat_load(&self, id: u32, readonly_ok: bool) -> bool {
        if !readonly_ok {
            return false;
        }
        let Op::Call(f, ref args) = self.insts[id as usize].op else {
            return false;
        };
        let name = self.funcs[f as usize].name.as_str();
        let code = args.first().and_then(|&c| self.int_k(c)).map(|(_, k)| k);
        match code {
            Some(139) if name.starts_with("dx.op.rawBufferLoad.") => {}
            Some(68) if name.starts_with("dx.op.bufferLoad.") => {}
            _ => return false,
        }
        args.get(1).is_some_and(|&h| self.is_readonly_srv(h))
    }

    /// One round, in the region where it frees the most: the loops around
    /// the block where the program's peak is, and with `regions_too` the
    /// blocks each block above the peak dominates.
    fn remat_loop_round(&mut self, readonly_ok: bool, regions_too: bool) -> bool {
        let n = self.blocks.len();
        let (idom, depth, hdr_loops, order, preds) = self.natural_loops();
        let n_insts = self.insts.len();
        let mut placed = vec![usize::MAX; n_insts];
        for &b in &order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                placed[id as usize] = b;
            }
        }
        let (live_in, live_out) = self.liveness(&order, &placed);
        let mut peak_block = usize::MAX;
        let mut best = 0;
        for &b in &order {
            let (after, entry) = self.pressure_after(b, &live_out[b]);
            let m = after.into_iter().max().unwrap_or(0).max(entry);
            if m > best {
                best = m;
                peak_block = b;
            }
        }
        if peak_block == usize::MAX {
            return false;
        }
        let mut loops: Vec<usize> = (0..n)
            .filter(|&h| hdr_loops[h].binary_search(&peak_block).is_ok())
            .collect();
        loops.sort_by_key(|&h| std::cmp::Reverse(hdr_loops[h].len()));
        let mut enclosing: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (hdr, members) in hdr_loops.iter().enumerate() {
            for &m in members {
                enclosing[m].push(hdr);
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

        // Use sites: (block, user, or None for the block's end).
        let mut uses: Vec<Vec<(usize, Option<u32>)>> = vec![Vec::new(); n_insts];
        for &b in &order {
            for &p in &self.blocks[b].phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, from) in inc {
                        if let V::Inst(u) = v {
                            uses[u as usize].push((from, None));
                        }
                    }
                }
            }
            for &id in &self.blocks[b].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize].push((b, Some(id)));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[b].term {
                uses[c as usize].push((b, None));
            }
        }

        // The regions tried: the loops around the peak, outermost first,
        // then the blocks each block above the peak dominates (a value
        // made in the loop's step and read late in it is read only there).
        let mut regions: Vec<(usize, Vec<usize>)> =
            loops.iter().map(|&h| (h, hdr_loops[h].clone())).collect();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in &order {
            if idom[b] != usize::MAX && idom[b] != b {
                children[idom[b]].push(b);
            }
        }
        let mut h = if regions_too { peak_block } else { usize::MAX };
        for _ in 0..MAX_REGIONS {
            if h == usize::MAX {
                break;
            }
            let mut sub = vec![h];
            let mut k = 0;
            while k < sub.len() {
                let b = sub[k];
                k += 1;
                sub.extend(children[b].iter().copied());
            }
            sub.sort_unstable();
            if !regions.iter().any(|r| r.1 == sub) {
                regions.push((h, sub));
            }
            h = idom[h];
        }
        // And the blocks below the peak's: values made in its block (or
        // above) and read only further down.
        if regions_too {
            let mut below: Vec<usize> = children[peak_block].clone();
            let mut k = 0;
            while k < below.len() && regions.len() < loops.len() + 2 * MAX_REGIONS {
                let top = below[k];
                k += 1;
                below.extend(children[top].iter().copied());
                let mut sub = vec![top];
                let mut j = 0;
                while j < sub.len() {
                    let b = sub[j];
                    j += 1;
                    sub.extend(children[b].iter().copied());
                }
                sub.sort_unstable();
                if !regions.iter().any(|r| r.1 == sub) {
                    regions.push((top, sub));
                }
            }
        }
        let mut best_plan: Option<(u32, Vec<u32>, HashMap<u32, Candidate>)> = None;
        for (hdr, members) in &regions {
            let hdr = *hdr;
            let in_loop = |b: usize| b < n && members.binary_search(&b).is_ok();
            let mut exits: Vec<usize> = Vec::new();
            for &b in members {
                for &s in successors(self.blocks[b].term).iter() {
                    if !in_loop(s) && !exits.contains(&s) {
                        exits.push(s);
                    }
                }
            }
            let through = &live_in[hdr];
            let hdr_phis = &self.blocks[hdr].phis;
            // Where a value read at `ub` is made again: `ub`, or in front of
            // the outermost loop nested in this one that holds `ub`.
            let point_for = |ub: usize, at: Option<u32>| -> Option<(usize, Option<u32>)> {
                let nested = enclosing[ub]
                    .iter()
                    .copied()
                    .filter(|&h| h != hdr && in_loop(h))
                    .max_by_key(|&h| hdr_loops[h].len());
                let Some(inner) = nested else {
                    return Some((ub, at));
                };
                let mut outside = preds[inner].iter().copied().filter(|p| {
                    hdr_loops[inner].binary_search(p).is_err()
                });
                let pre = outside.next()?;
                if outside.next().is_some()
                    || !matches!(self.blocks[pre].term, Some(Term::Br(d)) if d == inner)
                    || !in_loop(pre)
                {
                    return None;
                }
                Some((pre, None))
            };

            let mut cands: HashMap<u32, Candidate> = HashMap::new();
            let mut w = 0usize;
            while w < through.0.len() * 64 {
                let word = through.0[w / 64];
                if word == 0 {
                    w = (w / 64 + 1) * 64;
                    continue;
                }
                if word >> (w % 64) & 1 == 0 {
                    w += 1;
                    continue;
                }
                let v = w as u32;
                w += 1;
                if v as usize >= n_insts
                    || hdr_phis.contains(&v)
                    || in_loop(placed[v as usize])
                    || self.value_weight(v) == 0
                    || exits.iter().any(|&e| live_in[e].get(v))
                {
                    continue;
                }
                // The value and what it is made of that is live nowhere in
                // the loop, made again with it.
                let remat = |id: u32| {
                    self.is_loop_remat_op(id)
                        || matches!(self.insts[id as usize].op, Op::Extract(V::Inst(c), _)
                            if self.is_loop_remat_load(c, readonly_ok))
                        || self.is_loop_remat_load(id, readonly_ok)
                };
                if !remat(v) {
                    continue;
                }
                let mut tree = vec![v];
                let mut k = 0;
                let mut ok = true;
                while k < tree.len() {
                    let node = tree[k];
                    k += 1;
                    for_each_operand(&self.insts[node as usize].op, |o| {
                        if let V::Inst(u) = o
                            && !tree.contains(&u)
                            && !through.get(u)
                            && remat(u)
                            && !matches!(self.insts[u as usize].op, Op::Phi(_))
                        {
                            tree.push(u);
                        }
                    });
                    if tree.len() > MAX_TREE {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let mut cost_leaves = Vec::new();
                let mut free_leaves = Vec::new();
                for &node in &tree {
                    for_each_operand(&self.insts[node as usize].op, |o| {
                        if let V::Inst(u) = o
                            && !tree.contains(&u)
                        {
                            if through.get(u) {
                                if !free_leaves.contains(&u) {
                                    free_leaves.push(u);
                                }
                            } else if !cost_leaves.contains(&u) {
                                cost_leaves.push(u);
                            }
                        }
                    });
                }
                // Every leaf comes before the loop.
                if cost_leaves
                    .iter()
                    .chain(&free_leaves)
                    .any(|&u| !doms(placed[u as usize], hdr))
                {
                    continue;
                }
                let mut sites: Vec<(usize, Option<u32>, usize)> = Vec::new();
                for &(ub, user) in &uses[v as usize] {
                    if !in_loop(ub) {
                        continue;
                    }
                    let Some(p) = point_for(ub, user) else {
                        ok = false;
                        break;
                    };
                    sites.push((ub, user, p.0));
                }
                let mut points: Vec<(usize, Option<u32>)> = Vec::new();
                for &(ub, user, cb) in &sites {
                    let at = if cb == ub { user } else { None };
                    match points.iter_mut().find(|q| q.0 == cb) {
                        None => points.push((cb, at)),
                        Some(q) => {
                            let body = &self.blocks[cb].body;
                            let pos = |a: Option<u32>| {
                                a.and_then(|id| body.iter().position(|&x| x == id))
                                    .unwrap_or(usize::MAX)
                            };
                            if pos(at) < pos(q.1) {
                                q.1 = at;
                            }
                        }
                    }
                }
                if !ok || points.is_empty() || points.len() > MAX_BLOCKS {
                    continue;
                }
                cands.insert(
                    v,
                    Candidate {
                        tree,
                        cost_leaves,
                        cand_leaves: free_leaves,
                        points,
                        sites,
                    },
                );
            }
            if cands.is_empty() {
                continue;
            }
            let keys: Vec<u32> = {
                let mut k: Vec<u32> = cands.keys().copied().collect();
                k.sort_unstable();
                k
            };
            for &v in &keys {
                let leaves = std::mem::take(&mut cands.get_mut(&v).unwrap().cand_leaves);
                cands.get_mut(&v).unwrap().cand_leaves =
                    leaves.into_iter().filter(|u| cands.contains_key(u)).collect();
            }
            // Candidates that share a leaf, or read one another, go
            // together: a group is worth making again when its values
            // weigh more than the leaves it keeps live through the loop.
            let idx: HashMap<u32, usize> = keys.iter().enumerate().map(|(i, &v)| (v, i)).collect();
            let mut parent: Vec<usize> = (0..keys.len()).collect();
            fn find(p: &mut [usize], mut x: usize) -> usize {
                while p[x] != x {
                    p[x] = p[p[x]];
                    x = p[x];
                }
                x
            }
            let mut leaf_owner: HashMap<u32, usize> = HashMap::new();
            for (i, &v) in keys.iter().enumerate() {
                let c = &cands[&v];
                for &l in c.cost_leaves.iter().chain(&c.tree[1..]) {
                    if let Some(&j) = leaf_owner.get(&l) {
                        let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                        parent[a] = b;
                    } else {
                        leaf_owner.insert(l, i);
                    }
                }
                for &u in &c.cand_leaves {
                    let (a, b) = (find(&mut parent, i), find(&mut parent, idx[&u]));
                    parent[a] = b;
                }
            }
            let mut groups: HashMap<usize, Vec<u32>> = HashMap::new();
            for (i, &v) in keys.iter().enumerate() {
                groups.entry(find(&mut parent, i)).or_default().push(v);
            }
            let mut chosen: Vec<u32> = Vec::new();
            let mut net = 0;
            let mut roots: Vec<usize> = groups.keys().copied().collect();
            roots.sort_unstable();
            for r in roots {
                let g = &groups[&r];
                let gain: u32 = g.iter().map(|&v| self.value_weight(v)).sum();
                let mut leaves: Vec<u32> = Vec::new();
                for &v in g {
                    for &l in &cands[&v].cost_leaves {
                        if !leaves.contains(&l) && !g.contains(&l) {
                            leaves.push(l);
                        }
                    }
                }
                let cost: u32 = leaves.iter().map(|&l| self.value_weight(l)).sum();
                if gain > cost {
                    chosen.extend(g);
                    net += gain - cost;
                }
            }
            if chosen.is_empty() || best_plan.as_ref().is_some_and(|b| b.0 >= net) {
                continue;
            }
            chosen.sort_unstable();
            best_plan = Some((net, chosen, cands));
        }
        let Some((_, chosen, cands)) = best_plan else {
            return false;
        };
        self.place_loop_remats(&chosen, &cands);
        true
    }

    /// Makes each of `chosen` again at its points in the loop, and has its
    /// reads in the loop read the copy.
    fn place_loop_remats(
        &mut self,
        chosen: &[u32],
        cands: &HashMap<u32, Candidate>,
    ) {
        let mut tree_of: HashMap<u32, Vec<u32>> = HashMap::new();
        for &v in chosen {
            tree_of.insert(v, cands[&v].tree.clone());
        }
        // For each block a copy goes in: where (the first point asked for
        // in it) and the values wanted there.
        let mut wanted: HashMap<usize, Vec<(u32, Option<u32>)>> = HashMap::new();
        for &v in chosen {
            for &(b, at) in &cands[&v].points {
                wanted.entry(b).or_default().push((v, at));
            }
        }
        // The copy of each value in each block.
        let mut copy: HashMap<(usize, u32), u32> = HashMap::new();
        let mut blocks: Vec<usize> = wanted.keys().copied().collect();
        blocks.sort_unstable();
        for b in blocks {
            let mut want = wanted[&b].clone();
            want.sort_by_key(|&(v, _)| v);
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut out = Vec::with_capacity(body.len() + want.len() * 2);
            let mut pending: Vec<u32> = Vec::new();
            for &id in &body {
                pending.clear();
                for &(v, at) in &want {
                    if at == Some(id) && !copy.contains_key(&(b, v)) {
                        pending.push(v);
                    }
                }
                for &v in &pending {
                    self.make_copy(v, b, &tree_of, &mut copy, &mut out);
                }
                out.push(id);
            }
            for &(v, _) in &want {
                if !copy.contains_key(&(b, v)) {
                    self.make_copy(v, b, &tree_of, &mut copy, &mut out);
                }
            }
            self.blocks[b].body = out;
        }
        // Reads in the loop read the copy where they are, or the one in
        // front of the nested loop they are in.
        for &v in chosen {
            for &(ub, user, cb) in &cands[&v].sites {
                let from_v = V::Inst(v);
                let to = V::Inst(copy[&(cb, v)]);
                match user {
                    Some(id) => super::map_operands(&mut self.insts[id as usize].op, |x| {
                        if x == from_v { to } else { x }
                    }),
                    None => {
                        if let Some(Term::CondBr(cv, t, f)) = self.blocks[ub].term
                            && cv == from_v
                        {
                            self.blocks[ub].term = Some(Term::CondBr(to, t, f));
                        }
                        for s in successors(self.blocks[ub].term).iter().copied().collect::<Vec<_>>() {
                            for k in 0..self.blocks[s].phis.len() {
                                let p = self.blocks[s].phis[k];
                                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                                    for e in inc.iter_mut() {
                                        if e.1 == ub && e.0 == from_v {
                                            e.0 = to;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Makes value `v` again in block `b` (what it is made of first),
    /// appending to `out`.
    fn make_copy(
        &mut self,
        v: u32,
        b: usize,
        tree_of: &HashMap<u32, Vec<u32>>,
        copy: &mut HashMap<(usize, u32), u32>,
        out: &mut Vec<u32>,
    ) -> u32 {
        if let Some(&c) = copy.get(&(b, v)) {
            return c;
        }
        let tree = tree_of[&v].clone();
        // In the order they were made: operands first.
        let mut nodes = tree.clone();
        nodes.reverse();
        let mut local: HashMap<u32, u32> = HashMap::new();
        for &node in &nodes {
            if let Some(&c) = copy.get(&(b, node)) {
                local.insert(node, c);
            }
        }
        let mut done = false;
        while !done {
            done = true;
            for &node in &nodes {
                if local.contains_key(&node) {
                    continue;
                }
                let mut ready = true;
                for_each_operand(&self.insts[node as usize].op, |o| {
                    if let V::Inst(u) = o
                        && tree.contains(&u)
                        && !local.contains_key(&u)
                    {
                        ready = false;
                    }
                });
                if !ready {
                    done = false;
                    continue;
                }
                // Leaves that are values made again too read their copy.
                let mut leaf_copies: Vec<(u32, u32)> = Vec::new();
                let mut leaves: Vec<u32> = Vec::new();
                for_each_operand(&self.insts[node as usize].op, |o| {
                    if let V::Inst(u) = o
                        && !tree.contains(&u)
                        && tree_of.contains_key(&u)
                        && !leaves.contains(&u)
                    {
                        leaves.push(u);
                    }
                });
                for u in leaves {
                    let c = self.make_copy(u, b, tree_of, copy, out);
                    leaf_copies.push((u, c));
                }
                let mut inst = self.insts[node as usize].clone();
                super::map_operands(&mut inst.op, |x| match x {
                    V::Inst(u) => {
                        if let Some(&c) = local.get(&u) {
                            V::Inst(c)
                        } else if let Some(&(_, c)) = leaf_copies.iter().find(|p| p.0 == u) {
                            V::Inst(c)
                        } else {
                            x
                        }
                    }
                    x => x,
                });
                let id = self.insts.len() as u32;
                self.insts.push(inst);
                out.push(id);
                local.insert(node, id);
                copy.insert((b, node), id);
            }
        }
        local[&v]
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::interp::{Record, check_dominance, run};
    use super::super::super::{Attr, Bin, Module, Op, Term, V, pred};
    use super::super::{DEAD, LIVE_RANGE};

    /// What runs of `m` for 16 seeds do: effects, blocks entered, and
    /// whether they finish (a copy made again adds steps).
    fn runs(m: &Module) -> Vec<(Record, usize, bool)> {
        (0..16)
            .map(|s| {
                let mut r = run(m, s, 100_000);
                let (blocks, finished) = (r.blocks, r.finished);
                r.steps = 0;
                (r, blocks, finished)
            })
            .collect()
    }

    /// The `rawBufferLoad`s in block `b`.
    fn loads_in(m: &Module, b: usize) -> usize {
        m.blocks[b]
            .body
            .iter()
            .filter(|&&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, _)
                    if m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad"))
            })
            .count()
    }

    /// A compute program whose loop carries `carried` floats and adds, in
    /// a second block of each step, the four components of a load made
    /// before the loop from a read-only view; the first block of a step
    /// holds six more values at once (with `store`, the program also writes
    /// a buffer; with `after`, the components are read after the loop too):
    /// (the module, its entry, the loop's second block, the exit).
    fn raymarch(carried: u32, store: bool, after: bool) -> (Module, usize, usize, usize) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1 = m.int(1);
        let f32t = m.float();
        let void = m.void();
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let main_t = m.func_ty(void, vec![]);
        m.ptr(main_t);
        m.function("main", main_t, None, true);
        let t = m.func_ty(handle, vec![i32t, i32t, i1, i1]);
        let f_heap = m.function("dx.op.createHandleFromHeap", t, Some(Attr::ReadNone), false);
        let t = m.func_ty(handle, vec![i32t, handle, props_t]);
        let f_ann = m.function("dx.op.annotateHandle", t, Some(Attr::ReadNone), false);
        let t = m.func_ty(ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        let f_raw = m.function("dx.op.rawBufferLoad.f32", t, Some(Attr::ReadOnly), false);
        let t = m.func_ty(
            void,
            vec![i32t, handle, i32t, i32t, f32t, f32t, f32t, f32t, i8t, i32t],
        );
        let f_store = m.function("dx.op.rawBufferStore.f32", t, Some(Attr::NoUnwind), false);
        let t = m.func_ty(i32t, vec![i32t]);
        let src_i = m.function("src_i", t, Some(Attr::ReadOnly), false);
        let t = m.func_ty(f32t, vec![i32t]);
        let src_f = m.function("src_f", t, Some(Attr::ReadOnly), false);
        let t = m.func_ty(void, vec![f32t]);
        let sink = m.function("sink", t, None, false);
        let (entry, head, cool, exit) = (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        let k = m.i32(216);
        let (k218, slot, f, f2) = (m.i32(218), m.i32(3), m.bool(false), m.bool(false));
        let h = m.call(entry, f_heap, vec![k218, slot, f, f2]);
        let p = [m.i32(11), m.i32(0)];
        let props = m.aggregate(props_t, &p);
        let srv = m.call(entry, f_ann, vec![k, h, props]);
        let k0 = m.i32(0);
        let addr = m.call(entry, src_i, vec![k0]);
        let (k139, undef, k15, k4) = (m.i32(139), m.undef(i32t), m.i8(15), m.i32(4));
        let load = m.call(entry, f_raw, vec![k139, srv, addr, undef, k15, k4]);
        let comps: Vec<V> = (0..4).map(|n| m.extract(entry, load, n)).collect();
        let init: Vec<V> = (0..carried)
            .map(|n| {
                let kn = m.i32(n + 1);
                m.call(entry, src_f, vec![kn])
            })
            .collect();
        let steps = {
            let (k9, k7, k1) = (m.i32(9), m.i32(7), m.i32(1));
            let x = m.call(entry, src_i, vec![k9]);
            let x = m.bin(entry, Bin::And, x, k7);
            m.bin(entry, Bin::Add, x, k1)
        };
        let zero = m.f32(0);
        m.terminate(entry, Term::Br(head));
        let i = m.phi(head, i32t);
        let acc = m.phi(head, f32t);
        let phis: Vec<V> = (0..carried).map(|_| m.phi(head, f32t)).collect();
        let tmps: Vec<V> = (0..6)
            .map(|j| {
                let kj = m.i32(j);
                let at = m.bin(head, Bin::Add, i, kj);
                m.call(head, src_f, vec![at])
            })
            .collect();
        let mut sum = tmps[0];
        for &t in &tmps[1..] {
            sum = m.bin(head, Bin::Add, sum, t);
        }
        let next: Vec<V> = phis.iter().map(|&p| m.bin(head, Bin::Add, p, sum)).collect();
        m.terminate(head, Term::Br(cool));
        let mut acc2 = acc;
        for &c in &comps {
            acc2 = m.bin(cool, Bin::Add, acc2, c);
        }
        let one = m.i32(1);
        let i2 = m.bin(cool, Bin::Add, i, one);
        let more = m.cmp(cool, pred::IULT, i2, steps);
        m.terminate(cool, Term::CondBr(more, head, exit));
        m.set_phi(i, vec![(k0, entry), (i2, cool)]);
        m.set_phi(acc, vec![(zero, entry), (acc2, cool)]);
        for (n, &p) in phis.iter().enumerate() {
            m.set_phi(p, vec![(init[n], entry), (next[n], cool)]);
        }
        for &v in next.iter().chain([&acc2]) {
            m.call(exit, sink, vec![v]);
        }
        if after {
            for &c in &comps {
                m.call(exit, sink, vec![c]);
            }
        }
        if store {
            let (k140, k1, kf) = (m.i32(140), m.i32(1), m.i8(1));
            let up = [m.i32(11 | 0x1000), m.i32(0)];
            let uprops = m.aggregate(props_t, &up);
            let uav = m.call(exit, f_ann, vec![k, h, uprops]);
            m.call(
                exit,
                f_store,
                vec![k140, uav, k0, undef, next[0], zero, zero, zero, kf, k1],
            );
        }
        m.terminate(exit, Term::Ret);
        m.is_compute = true;
        (m, entry, cool, exit)
    }

    /// Four components live through a loop that holds more than
    /// [`super::FLOOR`] values come from the loop's own copy of the load
    /// where they are read: its address is live through the loop's hot
    /// block in their place.
    #[test]
    fn a_loads_components_live_through_a_hot_loop_are_read_in_it() {
        let (mut m, entry, cool, _) = raymarch(130, false, false);
        let before = runs(&m);
        let peak = m.register_peak();
        assert!(peak > super::FLOOR);
        m.optimise(DEAD | LIVE_RANGE);
        check_dominance(&m).unwrap();
        assert_eq!(loads_in(&m, entry), 0, "the load before the loop is dead");
        assert_eq!(loads_in(&m, cool), 1, "one copy where they are read");
        assert_eq!(m.register_peak(), peak - 3, "one address for four components");
        assert_eq!(before, runs(&m), "the same values and effects");
        m.write();
    }

    /// No copy where the program writes a buffer, or where the loop holds
    /// few values.
    #[test]
    fn no_copy_of_a_load_a_store_could_change_or_in_a_cool_loop() {
        for (carried, store) in [(130, true), (40, false)] {
            let (mut m, entry, cool, _) = raymarch(carried, store, false);
            let before = runs(&m);
            let peak = m.register_peak();
            m.optimise(DEAD | LIVE_RANGE);
            check_dominance(&m).unwrap();
            assert_eq!(
                (loads_in(&m, entry), loads_in(&m, cool)),
                (1, 0),
                "{carried} {store}"
            );
            assert!(m.register_peak() <= peak);
            assert_eq!(before, runs(&m));
        }
    }

    /// Components read after the loop too get a copy there as well, so
    /// none is live through the loop.
    #[test]
    fn components_read_after_the_loop_too_are_read_from_a_copy_there() {
        let (mut m, entry, cool, exit) = raymarch(130, false, true);
        let before = runs(&m);
        let peak = m.register_peak();
        m.optimise(DEAD | LIVE_RANGE);
        check_dominance(&m).unwrap();
        assert_eq!(
            (loads_in(&m, entry), loads_in(&m, cool), loads_in(&m, exit)),
            (0, 1, 1)
        );
        assert!(m.register_peak() < peak);
        assert_eq!(before, runs(&m));
    }

    /// With pressure, sinking keeps a value whose three operands die where
    /// it is made in its place; without, it goes down to its use.
    #[test]
    fn pressure_aware_sinking_keeps_a_value_that_would_lengthen_its_operands() {
        let build = || {
            let mut m = Module::default();
            let i32t = m.int(32);
            let f32t = m.float();
            let void = m.void();
            let main_t = m.func_ty(void, vec![]);
            m.function("main", main_t, None, true);
            let t = m.func_ty(f32t, vec![i32t]);
            let src_f = m.function("src_f", t, Some(Attr::ReadOnly), false);
            let t = m.func_ty(i32t, vec![i32t]);
            let src_i = m.function("src_i", t, Some(Attr::ReadOnly), false);
            let t = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
            let fma = m.function("dx.op.tertiary.f32", t, Some(Attr::ReadNone), false);
            let t = m.func_ty(void, vec![f32t]);
            let sink = m.function("sink", t, None, false);
            let (entry, then, join) = (m.new_block(), m.new_block(), m.new_block());
            let ks: Vec<V> = (0..4).map(|n| m.i32(n)).collect();
            let a = m.call(entry, src_f, vec![ks[0]]);
            let b = m.call(entry, src_f, vec![ks[1]]);
            let c = m.call(entry, src_f, vec![ks[2]]);
            let k46 = m.i32(46);
            let t = m.call(entry, fma, vec![k46, a, b, c]);
            let x = m.call(entry, src_i, vec![ks[3]]);
            let seven = m.i32(7);
            let go = m.cmp(entry, pred::IULT, x, seven);
            m.terminate(entry, Term::CondBr(go, then, join));
            m.call(then, sink, vec![t]);
            m.terminate(then, Term::Br(join));
            m.terminate(join, Term::Ret);
            (m, entry, then, t)
        };
        let place = |m: &Module, v: V| {
            let V::Inst(id) = v else { unreachable!() };
            (0..m.blocks.len()).find(|&b| m.blocks[b].body.contains(&id))
        };
        let (mut far, _, then, t) = build();
        far.sink_dominator_tree(false, false, false);
        assert_eq!(place(&far, t), Some(then));
        let (mut m, entry, _, t) = build();
        let before = runs(&m);
        m.sink_dominator_tree(false, false, true);
        assert_eq!(place(&m, t), Some(entry));
        assert_eq!(before, runs(&m));
    }
}
