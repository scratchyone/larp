//! [`MESH_COUNTS`](super::MESH_COUNTS): a mesh program declares the output
//! counts it asks for instead of its maxima.
//!
//! The console's mesh program sends its counts from one lane
//! (`s_sendmsg` GS_ALLOC_REQ, m0 = vertices | primitives << 12), after it
//! has computed them, which DXIL cannot say: `setMeshOutputCounts` is called
//! once, by every thread, before any output is written. The lowering
//! declares the maxima at the top and culls every primitive first
//! (`Lower::mesh_prologue`), so the host draws all the primitives it was
//! promised, most of them culled, and keeps vertices no primitive uses.
//!
//! When the request is a value every thread of the group computes the same
//! (constants, constant buffers, the group id, reads of views nothing in the
//! draw writes, and phis whose every branch on the way is such a value), it
//! is made again in the deepest block that every path through the program
//! passes, that is in no loop and that comes before every output write; the
//! counts are declared there (clamped to the maxima, at least one vertex),
//! and the prologue's culling moves after them, to the primitives declared.
//! Each output write runs only when its vertex or primitive index is below
//! the count declared (D3D12 leaves writes past the counts undefined), and a
//! primitive naming a vertex past the vertices declared is culled, as one
//! naming a vertex no lane writes was.
//!
//! When the request is not such a value (the console builds it in one wave,
//! from the wave's index and its lanes, and reads it from the first lane),
//! the threads that send it leave it in a groupshared dword, and every thread
//! reads it there after a group barrier that fences groupshared memory alone,
//! in the same deepest block: the counts declared are those the console's
//! sending wave asked for, the same in every thread. Anything else keeps the
//! maxima.

use std::collections::HashMap;

use super::super::{Attr, Bin, Const, Inst, Module, Op, Term, V, pred};
use super::{Effect, effect, successors};

/// Most instructions made again for the request.
const MAX_CLONES: usize = 64;
/// Deepest value chain followed when asking whether every thread computes a value the same.
const MAX_DEPTH: u32 = 96;
/// The same for [`Module::group_uniform`] (a split mesh program's first-lane
/// reads, made of long header decodes).
const SPLIT_DEPTH: u32 = 2048;
/// `dx.op.barrier`'s mode for the request read from groupshared memory: the
/// group's threads meet (1), and groupshared memory is fenced (8), not
/// device memory.
const GROUP_SHARED_BARRIER: u32 = 1 | 8;

/// What the lowering of a mesh program leaves for [`Module::exact_mesh_counts`].
#[derive(Debug, Default, Clone)]
pub(crate) struct MeshCounts {
    /// Each output allocation request lowered.
    pub requests: Vec<Request>,
    /// The prologue's `setMeshOutputCounts` and its one culling `emitIndices`
    /// (both in the entry block), and the thread's index in the group.
    pub prologue: Option<(V, V, V)>,
    /// `emitIndices`' compares of a vertex index with the vertices lanes write
    /// (`icmp uge index, written`).
    pub vertex_bounds: Vec<V>,
    /// The block a lane stopped by the loop limit returns from (`Lower::abort_block`).
    pub abort: Option<usize>,
}

/// An output allocation request (`s_sendmsg` GS_ALLOC_REQ) and where it is sent.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Request {
    /// m0 (`None`: m0 had no value).
    pub m0: Option<V>,
    /// The block it is sent in.
    pub block: usize,
    /// The instruction of `block` it is sent after (`None`: at its top).
    pub after: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Vertex,
    Primitive,
}

/// Where the plan's request comes from at the counts.
enum Source {
    /// Made again there (the instructions, leaves first).
    Clones(Vec<u32>),
    /// Stored at this place (block, position) by the threads that send it,
    /// and read after a group barrier.
    Sent(usize, usize),
    /// Made again at the end of the plan's block (`at_q`, then, in the
    /// threads for which `c` holds, `in_s`: leaves first), stored by those
    /// threads and read after a group barrier between the block and its
    /// branch.
    Hoisted {
        c: V,
        at_q: Vec<u32>,
        in_s: Vec<u32>,
    },
}

impl Module {
    /// A request with `m0` sent now in `block`, after what it holds so far.
    pub(crate) fn request_at(&self, block: usize, m0: Option<V>) -> Request {
        Request {
            m0,
            block,
            after: self.blocks[block].body.last().copied(),
        }
    }

    /// [`MESH_COUNTS`](super::MESH_COUNTS) over a mesh program just lowered;
    /// `written` is the vertices lanes write (the maximum, at most the
    /// lanes), `max_primitives` the primitives declared. The bytes of
    /// groupshared memory it adds, or None (and the module as it was) when
    /// the request cannot be declared.
    pub(crate) fn exact_mesh_counts(
        &mut self,
        plan: &MeshCounts,
        written: u32,
        max_primitives: u32,
    ) -> Option<u32> {
        let plan = self.mesh_counts_plan(plan)?;
        let shared = if matches!(plan.source, Source::Clones(_)) {
            0
        } else {
            4
        };
        self.apply_mesh_counts(plan, written, max_primitives);
        Some(shared)
    }

    fn mesh_counts_plan(&self, mc: &MeshCounts) -> Option<Plan> {
        let [
            Request {
                m0: Some(V::Inst(m0)),
                block: sent_in,
                after,
            },
        ] = mc.requests[..]
        else {
            return None;
        };
        let (V::Inst(counts), V::Inst(cull), thread) = mc.prologue? else {
            return None;
        };
        if self.blocks.is_empty() {
            return None;
        }
        let n = self.blocks.len();
        let mut at: HashMap<u32, (usize, usize)> = HashMap::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                at.insert(p, (b, 0));
            }
            for (k, &id) in blk.body.iter().enumerate() {
                at.insert(id, (b, k));
            }
        }
        if at.get(&counts).map(|a| a.0) != Some(0) || at.get(&cull).map(|a| a.0) != Some(0) {
            return None;
        }
        let (idom, depth, hdr_loops, order, preds) = self.natural_loops();
        let reached = {
            let mut r = vec![false; n];
            for &b in &order {
                r[b] = true;
            }
            r
        };
        let mut in_loop = vec![false; n];
        for members in &hdr_loops {
            for &m in members {
                in_loop[m] = true;
            }
        }
        let doms = |a: usize, mut b: usize| -> bool {
            if !reached[a] || !reached[b] {
                return false;
            }
            while depth[b] > depth[a] {
                b = idom[b];
            }
            a == b
        };

        // The output writes and what bounds each.
        let names: Vec<Option<Kind>> = self
            .funcs
            .iter()
            .map(|f| {
                let s = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                if s.starts_with("storeVertexOutput") {
                    Some(Kind::Vertex)
                } else if s.starts_with("storePrimitiveOutput") || s == "emitIndices" {
                    Some(Kind::Primitive)
                } else {
                    None
                }
            })
            .collect();
        let write_of = |id: u32| -> Option<(Kind, V)> {
            let Op::Call(f, args) = &self.insts[id as usize].op else {
                return None;
            };
            let kind = names[*f as usize]?;
            let index = if self.funcs[*f as usize].name == "dx.op.emitIndices" {
                args.get(1)
            } else {
                args.get(5)
            };
            Some((kind, *index?))
        };
        let effects: Vec<Effect> = self.funcs.iter().map(effect).collect();
        let mut writes: Vec<(u32, Kind, V)> = Vec::new();
        let mut first_write = vec![usize::MAX; n];
        for &b in &order {
            for (k, &id) in self.blocks[b].body.iter().enumerate() {
                if id == cull {
                    continue;
                }
                if let Some((kind, index)) = write_of(id) {
                    writes.push((id, kind, index));
                    first_write[b] = first_write[b].min(k);
                } else if first_write[b] != usize::MAX {
                    // Only values may come between a block's writes: they move
                    // to the end of the block, after everything else in it.
                    let side = match &self.insts[id as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => {
                            matches!(effects[*f as usize], Effect::Writes | Effect::Lanes)
                        }
                        _ => false,
                    };
                    if side {
                        return None;
                    }
                }
            }
        }
        // Writes in blocks never reached are left as they are.
        let bounds: Vec<u32> = mc
            .vertex_bounds
            .iter()
            .filter_map(|v| match v {
                V::Inst(i) if at.get(i).is_some_and(|a| reached[a.0]) => Some(*i),
                _ => None,
            })
            .collect();
        for &i in &bounds {
            if !matches!(
                self.insts[i as usize].op,
                Op::Cmp(pred::IUGE, _, V::Const(_))
            ) {
                return None;
            }
        }
        if writes.is_empty() {
            return None;
        }

        // The deepest block above every write (and every bound) that every path passes.
        let mut lca = at[&writes[0].0].0;
        let mut meet = |x: usize| {
            let (mut a, mut b) = (lca, x);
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
            lca = a;
        };
        for &(id, ..) in &writes {
            meet(at[&id].0);
        }
        for &i in &bounds {
            meet(at[&i].0);
        }
        let first_use = |b: usize| -> usize {
            let mut k = first_write[b];
            if b == 0 {
                // The prologue's two calls leave the entry block.
                for &c in &[counts, cull] {
                    k = k.min(at[&c].1);
                }
            }
            for &i in &bounds {
                if at[&i].0 == b {
                    k = k.min(at[&i].1);
                }
            }
            k.min(self.blocks[b].body.len())
        };
        let passes_all = |d: usize| -> bool {
            // No way from the entry to a return without `d`.
            if d == 0 {
                return true;
            }
            let mut seen = vec![false; n];
            let mut stack = vec![0usize];
            seen[0] = true;
            while let Some(b) = stack.pop() {
                if matches!(self.blocks[b].term, Some(Term::Ret) | None) {
                    return false;
                }
                for &s in successors(self.blocks[b].term).iter() {
                    if s != d && !seen[s] {
                        seen[s] = true;
                        stack.push(s);
                    }
                }
            }
            true
        };
        let mut uni = Uniform {
            m: self,
            at: &at,
            idom: &idom,
            preds: &preds,
            doms: &doms,
            memo: HashMap::new(),
            limit: MAX_DEPTH,
        };
        let uniform = !self.has_aliasing_memory_write() && uni.value(V::Inst(m0), 0);
        // Otherwise (or when it cannot be made again where the counts go) the
        // request is read where the threads that send it left it: right after
        // it is sent, once, in a block every thread may reach.
        let sent = (|| {
            let (b, k) = match after {
                Some(x) => {
                    let &(b, k) = at.get(&x)?;
                    (
                        b,
                        if self.blocks[b].phis.contains(&x) {
                            0
                        } else {
                            k + 1
                        },
                    )
                }
                None => (sent_in, 0),
            };
            (b < n && reached[b] && !in_loop[b]).then_some((b, k))
        })();
        if !uniform && sent.is_none() {
            return None;
        }
        // Whether a path leads from `from` to `to`.
        let reaches = |from: usize, to: usize| -> bool {
            let mut seen = vec![false; n];
            let mut stack: Vec<usize> =
                successors(self.blocks[from].term).iter().copied().collect();
            while let Some(b) = stack.pop() {
                if b == to {
                    return true;
                }
                if !seen[b] {
                    seen[b] = true;
                    stack.extend(successors(self.blocks[b].term).iter().copied());
                }
            }
            false
        };
        // Whether the thread's index is made before `pos` of `d`.
        let thread_at = |d: usize, pos: usize| match thread {
            V::Inst(t) => at
                .get(&t)
                .is_some_and(|&(b, k)| (b != d && doms(b, d)) || (b == d && k < pos)),
            _ => false,
        };
        for made_again in [true, false] {
            if made_again && !uniform {
                continue;
            }
            let mut d = lca;
            loop {
                if !in_loop[d] && passes_all(d) {
                    let pos = first_use(d);
                    let source = if made_again {
                        self.clones(V::Inst(m0), d, pos, &at, &doms)
                            .map(Source::Clones)
                    } else {
                        // Sent before every thread meets here.
                        sent.filter(|&(s, k)| if s == d { k <= pos } else { !reaches(d, s) })
                            .map(|(s, k)| Source::Sent(s, k))
                    };
                    if thread_at(d, pos)
                        && let Some(source) = source
                    {
                        return Some(Plan {
                            m0,
                            counts,
                            cull,
                            thread,
                            d,
                            pos,
                            source,
                            writes,
                            bounds,
                        });
                    }
                }
                if d == 0 || idom[d] == usize::MAX {
                    break;
                }
                d = idom[d];
            }
        }
        // What the sending threads do before the first write is not a block
        // every thread passes (the console's thread 0 writes a culled
        // primitive in its own branch when the counts are out of range).
        // They send it from the branch they take (`p` ends `br c, s, x` and
        // is `s`'s one way in, and every thread passes `p` but those the loop
        // limit stops): the request and `c` are made again at the end of a
        // block `q` above `p` that every thread passes, the threads for
        // which `c` holds store the request there, and every thread meets
        // after it, before `q`'s branch. `q` is `p` when no loop can stop a
        // lane before it.
        let (s, k) = sent?;
        let p = match preds[s][..] {
            [p] => p,
            _ => return None,
        };
        let Some(Term::CondBr(c, t, x)) = self.blocks[p].term else {
            return None;
        };
        let abort = mc.abort;
        let all_but_stopped = |d: usize| -> bool {
            let mut seen = vec![false; n];
            let mut stack = vec![0usize];
            seen[0] = true;
            while let Some(b) = stack.pop() {
                if b == d || Some(b) == abort {
                    continue;
                }
                if matches!(self.blocks[b].term, Some(Term::Ret) | None) {
                    return false;
                }
                for &s in successors(self.blocks[b].term).iter() {
                    if !seen[s] {
                        seen[s] = true;
                        stack.push(s);
                    }
                }
            }
            true
        };
        if t != s || x == s || in_loop[p] || !all_but_stopped(p) {
            return None;
        }
        let below = |b: usize| b != p && doms(p, b);
        if !writes.iter().all(|w| below(at[&w.0].0)) || !bounds.iter().all(|&i| below(at[&i].0)) {
            return None;
        }
        let in_s = self.sender_clones(m0, s, k, &at)?;
        let mut q = p;
        loop {
            if !in_loop[q]
                && passes_all(q)
                && thread_at(q, usize::MAX)
                && let Some(at_q) = self.meeting_clones(c, &in_s, s, p, q, &at, &doms)
            {
                return Some(Plan {
                    m0,
                    counts,
                    cull,
                    thread,
                    d: q,
                    pos: usize::MAX,
                    source: Source::Hoisted { c, at_q, in_s },
                    writes,
                    bounds,
                });
            }
            if q == 0 || idom[q] == usize::MAX {
                return None;
            }
            q = idom[q];
        }
    }

    /// The instructions of `m0`'s chain that `s` makes before `k` (leaves
    /// first), to make again where the threads that send store it: None when
    /// one cannot be made again, or when `s` has an effect before `k`.
    fn sender_clones(
        &self,
        m0: u32,
        s: usize,
        k: usize,
        at: &HashMap<u32, (usize, usize)>,
    ) -> Option<Vec<u32>> {
        let effects: Vec<Effect> = self.funcs.iter().map(effect).collect();
        let prefix = &self.blocks[s].body[..k.min(self.blocks[s].body.len())];
        if !self.blocks[s].phis.is_empty()
            || prefix.iter().any(|&i| match &self.insts[i as usize].op {
                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                _ => false,
            })
        {
            return None;
        }
        // (the threads that run `s` run the copies: wave reads read the same lanes)
        self.chain(&[m0], &effects, at, |b, _| b == s, |i| prefix.contains(&i))
    }

    /// The instructions to make again at the end of `q` (leaves first) for
    /// `c` and what `in_s` reads, made in blocks between `q` and `p`: None
    /// when one cannot be. A wave read is made again only from `p`, which
    /// the lanes of `q` all reach (but those the loop limit stops), and no
    /// memory is read again.
    #[allow(clippy::too_many_arguments)]
    fn meeting_clones(
        &self,
        c: V,
        in_s: &[u32],
        s: usize,
        p: usize,
        q: usize,
        at: &HashMap<u32, (usize, usize)>,
        doms: &dyn Fn(usize, usize) -> bool,
    ) -> Option<Vec<u32>> {
        let effects: Vec<Effect> = self.funcs.iter().map(effect).collect();
        let mut roots: Vec<u32> = Vec::new();
        if let V::Inst(i) = c {
            roots.push(i);
        }
        for &i in in_s {
            super::super::for_each_operand(&self.insts[i as usize].op, |o| {
                if let V::Inst(x) = o
                    && at.get(&x).is_some_and(|a| a.0 != s)
                {
                    roots.push(x);
                }
            });
        }
        let there = |b: usize| doms(b, q);
        self.chain(
            &roots,
            &effects,
            at,
            |b, i| {
                !there(b)
                    && doms(b, p)
                    && !self.blocks[b].phis.contains(&i)
                    && match &self.insts[i as usize].op {
                        Op::Call(f, _) => match effects[*f as usize] {
                            Effect::Pure => true,
                            Effect::Lanes => b == p,
                            _ => false,
                        },
                        _ => true,
                    }
            },
            |_| true,
        )
        .filter(|made| {
            // what is not made again is there
            made.iter().all(|&i| {
                let mut ok = true;
                super::super::for_each_operand(&self.insts[i as usize].op, |o| {
                    if let V::Inst(x) = o
                        && !made.contains(&x)
                    {
                        ok &= at.get(&x).is_some_and(|a| there(a.0));
                    }
                });
                ok
            }) && roots
                .iter()
                .all(|r| made.contains(r) || at.get(r).is_some_and(|a| there(a.0)))
        })
    }

    /// `roots`' chain (leaves first): the instructions `remake(block, inst)`
    /// takes, of kinds made again (values, pure and lane-reading calls,
    /// none that writes), and those `allowed` (None past `MAX_CLONES`, or
    /// on an instruction `remake` takes that `allowed` does not or of
    /// another kind); the rest are left where they are.
    fn chain(
        &self,
        roots: &[u32],
        effects: &[Effect],
        at: &HashMap<u32, (usize, usize)>,
        remake: impl Fn(usize, u32) -> bool,
        allowed: impl Fn(u32) -> bool,
    ) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut stack: Vec<(u32, bool)> = roots.iter().map(|&r| (r, false)).collect();
        while let Some((i, done)) = stack.pop() {
            if done {
                out.push(i);
                continue;
            }
            if !seen.insert(i) {
                continue;
            }
            let &(b, _) = at.get(&i)?;
            if !remake(b, i) {
                continue;
            }
            if !allowed(i) || out.len() + stack.len() > MAX_CLONES {
                return None;
            }
            match &self.insts[i as usize].op {
                Op::Bin(..) | Op::Cmp(..) | Op::Cast(..) | Op::Select(..) | Op::Extract(..) => {}
                Op::Call(f, _) if matches!(effects[*f as usize], Effect::Pure | Effect::Lanes) => {}
                _ => return None,
            }
            stack.push((i, true));
            super::super::for_each_operand(&self.insts[i as usize].op, |o| {
                if let V::Inst(x) = o {
                    stack.push((x, false));
                }
            });
        }
        Some(out)
    }

    /// The instructions of `v`'s chain to make again at `pos` of block `d`
    /// (leaves first): those not there yet, and those above a first-lane read
    /// (which the copy reads through), or None when a value it needs is not
    /// there and cannot be made.
    fn clones(
        &self,
        v: V,
        d: usize,
        pos: usize,
        at: &HashMap<u32, (usize, usize)>,
        doms: &dyn Fn(usize, usize) -> bool,
    ) -> Option<Vec<u32>> {
        struct Walk<'a> {
            m: &'a Module,
            d: usize,
            pos: usize,
            at: &'a HashMap<u32, (usize, usize)>,
            doms: &'a dyn Fn(usize, usize) -> bool,
            out: Vec<u32>,
            seen: HashMap<u32, bool>,
        }
        impl Walk<'_> {
            /// Whether `v` is made again.
            fn go(&mut self, v: V) -> Option<bool> {
                let V::Inst(i) = v else { return Some(false) };
                if let Some(&made) = self.seen.get(&i) {
                    return Some(made);
                }
                let m = self.m;
                let &(b, k) = self.at.get(&i)?;
                let phi = m.blocks[b].phis.contains(&i);
                let there = (b != self.d && (self.doms)(b, self.d))
                    || (b == self.d && (phi || k < self.pos));
                let (cheap, read) = match &m.insts[i as usize].op {
                    Op::Bin(..) | Op::Cmp(..) | Op::Cast(..) | Op::Select(..) | Op::Extract(..) => {
                        (!phi, false)
                    }
                    Op::Call(f, _) => {
                        let func = &m.funcs[*f as usize];
                        let read = func.name.starts_with("dx.op.waveReadLaneFirst");
                        (read || effect(func) == Effect::Pure, read)
                    }
                    _ => (false, false),
                };
                let mut made = read;
                if cheap {
                    let mut ops = Vec::new();
                    super::super::for_each_operand(&m.insts[i as usize].op, |o| ops.push(o));
                    for o in ops {
                        match self.go(o) {
                            Some(x) => made |= x,
                            None if there => return self.keep(i),
                            None => return None,
                        }
                    }
                } else if !there {
                    return None;
                }
                if !made && there {
                    return self.keep(i);
                }
                if self.out.len() >= MAX_CLONES {
                    return if there { self.keep(i) } else { None };
                }
                self.seen.insert(i, true);
                self.out.push(i);
                Some(true)
            }
            fn keep(&mut self, i: u32) -> Option<bool> {
                self.seen.insert(i, false);
                Some(false)
            }
        }
        let mut w = Walk {
            m: self,
            d,
            pos,
            at,
            doms,
            out: Vec::new(),
            seen: HashMap::new(),
        };
        w.go(v)?;
        Some(w.out)
    }

    fn apply_mesh_counts(&mut self, p: Plan, written: u32, max_primitives: u32) {
        let Plan {
            m0,
            counts,
            cull,
            thread,
            mut d,
            mut pos,
            source,
            writes,
            bounds,
        } = p;
        let i32t = self.int(32);
        // The groupshared dword the senders leave the request in, and its address.
        let slot = (!matches!(source, Source::Clones(_))).then(|| {
            let arr = self.array(1, i32t);
            let g = self.global("mesh_counts", arr, 3);
            let ptr = self.ptr_in(i32t, 3);
            let k0 = self.i32(0);
            Inst {
                ty: ptr,
                op: Op::Gep(arr, g, vec![k0, k0]),
            }
        });
        if let (Source::Sent(s, k), Some(addr)) = (&source, &slot) {
            let mut sent = Cursor { d: *s, pos: *k };
            let addr = sent.put(self, addr.clone());
            let void = self.void();
            sent.put(
                self,
                Inst {
                    ty: void,
                    op: Op::Store(addr, V::Inst(m0)),
                },
            );
            if *s == d && *k <= pos {
                pos = sent.pos;
            }
        }
        if let (Source::Hoisted { c, at_q, in_s }, Some(addr)) = (&source, &slot) {
            // q: ..., c and what the request reads again, br c, st, j;
            // st: the request again, stored, br j; j: (every thread meets)
            // q's branch
            let (st, j) = (self.new_block(), self.new_block());
            let mut copy: HashMap<u32, V> = HashMap::new();
            let mut remake = |m: &mut Module, cur: &mut Cursor, list: &[u32]| {
                for &i in list {
                    let mut inst = m.insts[i as usize].clone();
                    super::map_operands(&mut inst.op, |o| match o {
                        V::Inst(x) => copy.get(&x).copied().unwrap_or(o),
                        _ => o,
                    });
                    let v = cur.put(m, inst);
                    copy.insert(i, v);
                }
            };
            let end = self.blocks[d].body.len();
            remake(self, &mut Cursor { d, pos: end }, at_q);
            let mut made = Cursor { d: st, pos: 0 };
            remake(self, &mut made, in_s);
            let c = match *c {
                V::Inst(x) => copy.get(&x).copied().unwrap_or(*c),
                c => c,
            };
            let req = copy.get(&m0).copied().unwrap_or(V::Inst(m0));
            let addr = made.put(self, addr.clone());
            let void = self.void();
            made.put(
                self,
                Inst {
                    ty: void,
                    op: Op::Store(addr, req),
                },
            );
            self.blocks[st].term = Some(Term::Br(j));
            self.blocks[j].term = self.blocks[d].term.take();
            self.blocks[d].term = Some(Term::CondBr(c, st, j));
            self.retarget_phis(d, j);
            (d, pos) = (j, 0);
        }
        self.blocks[0].body.retain(|&x| x != counts && x != cull);
        let mut at = Cursor { d, pos };
        let req = match source {
            Source::Clones(clones) => {
                // The request, made again here. A first-lane read of it is
                // the value read: every thread holds the same.
                let mut copy: HashMap<u32, V> = HashMap::new();
                for &i in &clones {
                    let mut inst = self.insts[i as usize].clone();
                    super::map_operands(&mut inst.op, |o| match o {
                        V::Inst(x) => copy.get(&x).copied().unwrap_or(o),
                        _ => o,
                    });
                    let v = match &inst.op {
                        Op::Call(f, args)
                            if self.funcs[*f as usize]
                                .name
                                .starts_with("dx.op.waveReadLaneFirst")
                                && self.type_of(args[1]) == inst.ty =>
                        {
                            args[1]
                        }
                        _ => at.put(self, inst),
                    };
                    copy.insert(i, v);
                }
                copy.get(&m0).copied().unwrap_or(V::Inst(m0))
            }
            Source::Sent(..) | Source::Hoisted { .. } => {
                // Every thread meets the senders here and reads what they left.
                let void = self.void();
                let t = self.func_ty(void, vec![i32t, i32t]);
                self.ptr(t);
                let barrier = self.function("dx.op.barrier", t, Some(Attr::NoDuplicate), false);
                let V::Func(barrier) = barrier else {
                    unreachable!()
                };
                let (k80, mode) = (self.i32(80), self.i32(GROUP_SHARED_BARRIER));
                at.put(
                    self,
                    Inst {
                        ty: void,
                        op: Op::Call(barrier, vec![k80, mode]),
                    },
                );
                let addr = at.put(self, slot.expect("a slot for the request"));
                at.put(
                    self,
                    Inst {
                        ty: i32t,
                        op: Op::Load(addr),
                    },
                )
            }
        };
        let i1 = self.int(1);
        let (mask, k12, kw, kp, k0, k1) = (
            self.i32(0x3FF),
            self.i32(12),
            self.i32(written),
            self.i32(max_primitives),
            self.i32(0),
            self.i32(1),
        );
        let bin = |m: &mut Module, at: &mut Cursor, op: Op| at.put(m, Inst { ty: i32t, op });
        let verts = bin(self, &mut at, Op::Bin(Bin::And, req, mask));
        let shifted = bin(self, &mut at, Op::Bin(Bin::LShr, req, k12));
        let prims = bin(self, &mut at, Op::Bin(Bin::And, shifted, mask));
        let over = at.put(
            self,
            Inst {
                ty: i1,
                op: Op::Cmp(pred::IUGT, verts, kw),
            },
        );
        let verts = bin(self, &mut at, Op::Select(over, kw, verts));
        let none = at.put(
            self,
            Inst {
                ty: i1,
                op: Op::Cmp(pred::EQ, verts, k0),
            },
        );
        let verts = bin(self, &mut at, Op::Select(none, k1, verts));
        let over = at.put(
            self,
            Inst {
                ty: i1,
                op: Op::Cmp(pred::IUGT, prims, kp),
            },
        );
        let prims = bin(self, &mut at, Op::Select(over, kp, prims));
        if let Op::Call(_, args) = &mut self.insts[counts as usize].op {
            args[1] = verts;
            args[2] = prims;
        }
        self.blocks[d].body.insert(at.pos, counts);
        at.pos += 1;
        // The prologue's culling, of the primitives declared.
        let culls = at.put(
            self,
            Inst {
                ty: i1,
                op: Op::Cmp(pred::IULT, thread, prims),
            },
        );
        let tail = self.split_at(d, at.pos);
        let then = self.new_block();
        self.blocks[then].body.push(cull);
        self.blocks[then].term = Some(Term::Br(tail));
        self.blocks[d].term = Some(Term::CondBr(culls, then, tail));
        // A vertex past the vertices declared culls its primitive.
        for i in bounds {
            if let Op::Cmp(_, _, b) = &mut self.insts[i as usize].op {
                *b = verts;
            }
        }
        // Each write runs below its count.
        let mut by_block: Vec<(usize, Vec<(u32, Kind, V)>)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            let here: Vec<(u32, Kind, V)> = blk
                .body
                .iter()
                .filter_map(|id| writes.iter().find(|w| w.0 == *id).copied())
                .collect();
            if !here.is_empty() {
                by_block.push((b, here));
            }
        }
        for (b, here) in by_block {
            self.blocks[b]
                .body
                .retain(|id| !here.iter().any(|w| w.0 == *id));
            let mut groups: Vec<(Kind, V, Vec<u32>)> = Vec::new();
            for (id, kind, index) in here {
                match groups.iter_mut().find(|g| g.0 == kind && g.1 == index) {
                    Some(g) => g.2.push(id),
                    None => groups.push((kind, index, vec![id])),
                }
            }
            let end = self.blocks[b].term.take();
            let mut cur = b;
            for (kind, index, ids) in groups {
                let count = if kind == Kind::Vertex { verts } else { prims };
                let i = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: i1,
                    op: Op::Cmp(pred::IULT, index, count),
                });
                self.blocks[cur].body.push(i);
                let (then, next) = (self.new_block(), self.new_block());
                self.blocks[then].body = ids;
                self.blocks[then].term = Some(Term::Br(next));
                self.blocks[cur].term = Some(Term::CondBr(V::Inst(i), then, next));
                cur = next;
            }
            self.blocks[cur].term = end;
            self.retarget_phis(b, cur);
        }
    }

    /// Moves the instructions of `b` from `pos` on, and its ending, to a new
    /// block that follows it; returns the new block (`b` is left unended).
    fn split_at(&mut self, b: usize, pos: usize) -> usize {
        let t = self.new_block();
        let rest = self.blocks[b].body.split_off(pos);
        self.blocks[t].body = rest;
        self.blocks[t].term = self.blocks[b].term.take();
        self.retarget_phis(b, t);
        t
    }

    /// The phis of `to`'s successors that took a value from `from` take it from `to`.
    fn retarget_phis(&mut self, from: usize, to: usize) {
        if from == to {
            return;
        }
        for s in successors(self.blocks[to].term)
            .iter()
            .copied()
            .collect::<Vec<_>>()
        {
            for p in self.blocks[s].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut() {
                        if x.1 == from {
                            x.1 = to;
                        }
                    }
                }
            }
        }
    }
}

/// Where [`Module::apply_mesh_counts`] puts instructions.
struct Cursor {
    d: usize,
    pos: usize,
}

impl Cursor {
    fn put(&mut self, m: &mut Module, inst: Inst) -> V {
        let i = m.insts.len() as u32;
        m.insts.push(inst);
        m.blocks[self.d].body.insert(self.pos, i);
        self.pos += 1;
        V::Inst(i)
    }
}

struct Plan {
    m0: u32,
    counts: u32,
    cull: u32,
    thread: V,
    d: usize,
    pos: usize,
    source: Source,
    writes: Vec<(u32, Kind, V)>,
    bounds: Vec<u32>,
}

/// Whether every thread of the group computes a value the same.
impl Module {
    /// For each of `values`, whether every thread of the group computes it
    /// the same (as the request [`Module::exact_mesh_counts`] makes again):
    /// constants, constant buffers, the group id, reads of views nothing in
    /// the program writes, and phis whose every branch on the way is such a value.
    pub(super) fn group_uniform(&self, values: &[V]) -> Vec<bool> {
        if self.blocks.is_empty() || self.has_aliasing_memory_write() {
            return vec![false; values.len()];
        }
        let n = self.blocks.len();
        let mut at: HashMap<u32, (usize, usize)> = HashMap::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                at.insert(p, (b, 0));
            }
            for (k, &id) in blk.body.iter().enumerate() {
                at.insert(id, (b, k));
            }
        }
        let (idom, depth, _, order, preds) = self.natural_loops();
        let mut reached = vec![false; n];
        for &b in &order {
            reached[b] = true;
        }
        let doms = |a: usize, mut b: usize| -> bool {
            if !reached[a] || !reached[b] {
                return false;
            }
            while depth[b] > depth[a] {
                b = idom[b];
            }
            a == b
        };
        let mut uni = Uniform {
            m: self,
            at: &at,
            idom: &idom,
            preds: &preds,
            doms: &doms,
            memo: HashMap::new(),
            limit: SPLIT_DEPTH,
        };
        let out: Vec<bool> = values.iter().map(|&v| uni.value(v, 0)).collect();
        if std::env::var_os("LARP_SPLIT_DEBUG").is_some() {
            // Each value not shown alike: the first value on its way whose
            // operands all are (what the proof stops at).
            for (&v, _) in values.iter().zip(&out).filter(|x| !*x.1) {
                let mut stack = vec![v];
                let mut seen = std::collections::HashSet::new();
                while let Some(x) = stack.pop() {
                    let V::Inst(i) = x else { continue };
                    if !seen.insert(i) {
                        continue;
                    }
                    let mut bad = Vec::new();
                    super::super::for_each_operand(&self.insts[i as usize].op, |o| {
                        if let V::Inst(j) = o
                            && uni.memo.get(&j) == Some(&false)
                        {
                            bad.push(o);
                        }
                    });
                    if bad.is_empty() || matches!(self.insts[i as usize].op, Op::Phi(_)) {
                        let name = match &self.insts[i as usize].op {
                            Op::Call(f, _) => self.funcs[*f as usize].name.clone(),
                            _ => String::new(),
                        };
                        eprintln!("split: {v:?} not alike at {i} {name} {:?} in block {:?}", self.insts[i as usize].op, at.get(&i));
                        if !bad.is_empty() {
                            stack.extend(bad);
                        }
                        if seen.len() > 64 {
                            break;
                        }
                        continue;
                    }
                    stack.extend(bad);
                }
            }
        }
        out
    }
}

struct Uniform<'a> {
    m: &'a Module,
    at: &'a HashMap<u32, (usize, usize)>,
    idom: &'a [usize],
    preds: &'a [Vec<usize>],
    doms: &'a dyn Fn(usize, usize) -> bool,
    memo: HashMap<u32, bool>,
    /// Deepest value chain followed.
    limit: u32,
}

impl Uniform<'_> {
    fn value(&mut self, v: V, depth: u32) -> bool {
        let i = match v {
            V::Const(c) => return !matches!(self.m.consts[c as usize].1, Const::Undef),
            V::Global(_) | V::Func(_) => return true,
            V::Inst(i) => i,
        };
        if let Some(&u) = self.memo.get(&i) {
            return u;
        }
        if depth > self.limit {
            return false;
        }
        // A cycle through phis is not followed.
        self.memo.insert(i, false);
        let m = self.m;
        let u = match &m.insts[i as usize].op {
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) => {
                self.value(*a, depth + 1) && self.value(*b, depth + 1)
            }
            Op::Cast(_, a) | Op::Extract(a, _) => self.value(*a, depth + 1),
            Op::Select(c, a, b) => {
                self.value(*c, depth + 1) && self.value(*a, depth + 1) && self.value(*b, depth + 1)
            }
            Op::Phi(inc) => {
                let inc = inc.clone();
                self.at
                    .get(&i)
                    .is_some_and(|&(b, _)| self.branches_alike(b, depth))
                    && inc.iter().all(|&(x, _)| self.value(x, depth + 1))
            }
            Op::Call(f, args) => {
                let name = m.funcs[*f as usize].name.as_str();
                let s = name.strip_prefix("dx.op.").unwrap_or(name);
                let rest = |me: &mut Self, from: usize| {
                    args[from..].iter().all(|&a| {
                        matches!(a, V::Const(c) if matches!(m.consts[c as usize].1, Const::Undef))
                            || me.value(a, depth + 1)
                    })
                };
                if s.starts_with("groupId") {
                    true
                } else if s.starts_with("waveReadLaneFirst")
                    || s.starts_with("cbufferLoadLegacy")
                    || s == "createHandleFromBinding"
                    || s == "createHandleFromHeap"
                    || s == "annotateHandle"
                    || s.starts_with("unary.")
                    || s.starts_with("unaryBits.")
                    || s.starts_with("binary.")
                    || s.starts_with("tertiary.")
                    || s.starts_with("quaternary.")
                    || s == "legacyF16ToF32"
                    || s == "legacyF32ToF16"
                {
                    rest(self, 1)
                } else if (s.starts_with("rawBufferLoad") || s.starts_with("bufferLoad"))
                    && args.get(1).is_some_and(|&h| m.is_readonly_srv(h))
                {
                    // Nothing in the program writes memory (`has_aliasing_memory_write`).
                    rest(self, 1)
                } else {
                    false
                }
            }
            _ => false,
        };
        self.memo.insert(i, u);
        u
    }

    /// Whether every branch between `b`'s immediate dominator and `b` goes
    /// the same way in every thread, so every thread comes into `b` from the
    /// same block.
    fn branches_alike(&mut self, b: usize, depth: u32) -> bool {
        let top = self.idom[b];
        if top == usize::MAX {
            return false;
        }
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![b];
        while let Some(x) = stack.pop() {
            for &p in &self.preds[x] {
                if p == b {
                    // a loop through `b`
                    return false;
                }
                if !(self.doms)(top, p) {
                    return false;
                }
                if seen.insert(p) && p != top {
                    stack.push(p);
                }
            }
        }
        seen.insert(top);
        let m = self.m;
        for x in seen {
            if let Some(Term::CondBr(c, ..)) = m.blocks[x].term
                && !self.value(c, depth + 1)
            {
                return false;
            }
        }
        true
    }
}
