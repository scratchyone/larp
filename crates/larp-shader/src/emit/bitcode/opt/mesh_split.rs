//! A mesh program as a vertex program and an index program (`emit::mesh_split`).
//!
//! The console's mesh programs are vertex programs in disguise: lane `l` of
//! group `g` computes vertex `l` of the group and writes it (every vertex
//! output names the writing thread's own index), and then, apart from it,
//! the lane names the corners of primitive `l`. Such a program splits in two:
//!
//! - an index program (compute, the same group size `L`): the mesh program
//!   with every vertex output left out and each `emitIndices(p, a, b, c)`
//!   made a store of `g*L + a, g*L + b, g*L + c` at slot `g*maxP + p` of a raw
//!   buffer (`u0` in [`SPLIT_INDEX_SPACE`](crate::emit::SPLIT_INDEX_SPACE)).
//!   Each thread first fills its slots (`l`, `l + L`, ... below `maxP`) with
//!   the degenerate `g*L` three times, so a slot no primitive is emitted to
//!   (past the counts, culled) draws nothing;
//! - a vertex program: the mesh program with every effect but the vertex
//!   outputs left out, run as vertex `v = g*L + l` (`SV_VertexID`): the
//!   group's id is `v / L`, the thread's `v % L`, and each vertex output
//!   becomes the vertex program's own output.
//!
//! The vertex program computes what the mesh program's thread computes for
//! its vertex, the same instructions on the same values, as long as what
//! the outputs depend on (their values, and every branch) is no other
//! thread's: no wave operation, no groupshared memory, and no memory a
//! thread of the draw writes. Anything else is refused, with the reason.

use std::collections::HashSet;

use super::super::{Attr, Bin, Module, Op, Term, V, for_each_operand, map_operands, pred};
use super::{Effect, effect};

/// The register space of the index program's output buffer (`u0`).
pub(crate) const INDEX_SPACE: u32 = 7;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Vertex,
    Primitive,
    Indices,
    Counts,
    Flat,
    ThreadInGroup,
    Group,
    Thread,
    Barrier,
    Payload,
    Other,
}

fn role(name: &str) -> Role {
    let s = name.strip_prefix("dx.op.").unwrap_or(name);
    let class = s.split('.').next().unwrap_or_default();
    match class {
        "storeVertexOutput" => Role::Vertex,
        "storePrimitiveOutput" => Role::Primitive,
        "emitIndices" => Role::Indices,
        "setMeshOutputCounts" => Role::Counts,
        "flattenedThreadIdInGroup" => Role::Flat,
        "threadIdInGroup" => Role::ThreadInGroup,
        "groupId" => Role::Group,
        "threadId" => Role::Thread,
        "barrier" | "barrierByMemoryType" | "barrierByMemoryHandle" | "barrierByNodeRecordHandle" => {
            Role::Barrier
        }
        "getMeshPayload" => Role::Payload,
        _ => Role::Other,
    }
}

impl Module {
    fn roles(&self) -> Vec<Role> {
        self.funcs.iter().map(|f| role(&f.name)).collect()
    }

    fn call_role(&self, roles: &[Role], i: u32) -> Option<(Role, &[V])> {
        match &self.insts[i as usize].op {
            Op::Call(f, args) => Some((roles.get(*f as usize).copied().unwrap_or(Role::Other), args)),
            _ => None,
        }
    }

    /// Whether `v` is the thread's index in its group (of `L` threads in x).
    fn is_flat(&self, roles: &[Role], v: V) -> bool {
        let V::Inst(i) = v else { return false };
        match self.call_role(roles, i) {
            Some((Role::Flat, _)) => true,
            Some((Role::ThreadInGroup, args)) => args.get(1).and_then(|&c| self.int_value(c)) == Some(0),
            _ => false,
        }
    }

    /// The global a pointer is into (through element addresses).
    fn root_global(&self, mut p: V) -> Option<u32> {
        loop {
            match p {
                V::Global(g) => return Some(g),
                V::Inst(i) => match &self.insts[i as usize].op {
                    Op::Gep(_, base, _) => p = *base,
                    Op::Cast(_, x) => p = *x,
                    _ => return None,
                },
                _ => return None,
            }
        }
    }

    /// What every split needs of the mesh program: no payload, no
    /// per-primitive outputs, no writes to memory other threads read
    /// (groupshared memory apart, which only the index program keeps).
    fn split_common(&self) -> Result<(), &'static str> {
        let roles = self.roles();
        let effects: Vec<Effect> = self.funcs.iter().map(effect).collect();
        let reached = self.reached();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                match &self.insts[i as usize].op {
                    Op::Call(f, _) => match roles[*f as usize] {
                        Role::Payload => return Err("a mesh payload"),
                        Role::Primitive => return Err("a per-primitive output"),
                        Role::Other if effects[*f as usize] == Effect::Writes => {
                            return Err("a UAV write or another effect");
                        }
                        _ => {}
                    },
                    Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => {
                        let space = self
                            .root_global(*p)
                            .map(|g| self.globals[g as usize].space);
                        if space != Some(3) {
                            return Err("a store to memory other than groupshared");
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// The index program of a mesh program of `lanes` threads (in x) that
    /// declares at most `max_prims` primitives (see the module notes).
    pub(crate) fn mesh_index_program(&mut self, lanes: u32, max_prims: u32) -> Result<(), &'static str> {
        self.split_common()?;
        if lanes == 0 || max_prims == 0 {
            return Err("no threads or no primitives");
        }
        let roles = self.roles();
        let reached = self.reached();
        let mut emits = Vec::new();
        for b in 0..self.blocks.len() {
            let keep: Vec<u32> = self.blocks[b]
                .body
                .iter()
                .copied()
                .filter(|&i| {
                    !matches!(self.call_role(&roles, i), Some((Role::Vertex | Role::Counts, _)))
                })
                .collect();
            if reached[b] {
                for &i in &keep {
                    if let Some((Role::Indices, args)) = self.call_role(&roles, i) {
                        if args.len() != 5 {
                            return Err("an emitIndices of another form");
                        }
                        emits.push((b, i));
                    }
                }
            }
            self.blocks[b].body = keep;
        }

        // Types and functions.
        let i1 = self.int(1);
        let i8t = self.int(8);
        let i32t = self.int(32);
        let void = self.void();
        let i8p = self.ptr(i8t);
        let handle_t = self.named_struct("dx.types.Handle", vec![i8p]);
        let bind_t = self.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = self.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let decl = |m: &mut Module, name: &str, ret, params: Vec<_>, attr| {
            let mut all = vec![i32t];
            all.extend(params);
            let t = m.func_ty(ret, all);
            m.ptr(t);
            m.function(name, t, Some(attr), false)
        };
        let f_bind = decl(self, "dx.op.createHandleFromBinding", handle_t, vec![bind_t, i32t, i1], Attr::ReadNone);
        let f_ann = decl(self, "dx.op.annotateHandle", handle_t, vec![handle_t, props_t], Attr::ReadNone);
        let f_gid = decl(self, "dx.op.groupId.i32", i32t, vec![i32t], Attr::ReadNone);
        let f_flat = decl(self, "dx.op.flattenedThreadIdInGroup.i32", i32t, vec![], Attr::ReadNone);
        let f_store = decl(
            self,
            "dx.op.rawBufferStore.i32",
            void,
            vec![handle_t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t],
            Attr::NoUnwind,
        );

        // The entry's head: the buffer, the group and the thread.
        let head = self.at(0, 0, |m, e| {
            let z = m.i32(0);
            let space = m.i32(INDEX_SPACE);
            let uav = m.i8(1);
            let bind = m.aggregate(bind_t, &[z, z, space, uav]);
            let (k217, no) = (m.i32(217), m.bool(false));
            let h = m.call(e, f_bind, vec![k217, bind, z, no]);
            let raw = m.i32(11 | 0x1000);
            let props = m.aggregate(props_t, &[raw, z]);
            let k216 = m.i32(216);
            let h = m.call(e, f_ann, vec![k216, h, props]);
            let k94 = m.i32(94);
            let g = m.call(e, f_gid, vec![k94, z]);
            let k96 = m.i32(96);
            let flat = m.call(e, f_flat, vec![k96]);
            let (kl, kp) = (m.i32(lanes), m.i32(max_prims));
            let base = m.bin(e, Bin::Mul, g, kl);
            let first = m.bin(e, Bin::Mul, g, kp);
            (h, flat, base, first)
        });
        let (h, flat, base, first) = head;
        let store = |m: &mut Module, b: usize, slot: V, idx: [V; 3]| {
            let at = m.bin(b, Bin::Add, first, slot);
            let k12 = m.i32(12);
            let off = m.bin(b, Bin::Mul, at, k12);
            let (k140, u, mask, align) = (m.i32(140), m.undef(i32t), m.i8(7), m.i32(4));
            m.call(b, f_store, vec![k140, h, off, u, idx[0], idx[1], idx[2], u, mask, align]);
        };

        // Each emitted primitive, a store (in place, in program order).
        for (_, i) in emits {
            let Op::Call(_, args) = self.insts[i as usize].op.clone() else { unreachable!() };
            let (b, pos) = (0..self.blocks.len())
                .find_map(|b| self.blocks[b].body.iter().position(|&x| x == i).map(|k| (b, k)))
                .expect("in a block");
            self.blocks[b].body.remove(pos);
            let (p, corners) = (args[1], [args[2], args[3], args[4]]);
            let guarded = !(self.is_flat(&roles, p) && lanes <= max_prims);
            let tail = if guarded { Some(self.split_block(b, pos)) } else { None };
            let at = if tail.is_some() { self.blocks[b].body.len() } else { pos };
            let ok = self.at(b, at, |m, b| {
                let kl = m.i32(lanes);
                let mut past = None;
                for &c in &corners {
                    let x = m.cmp(b, pred::IUGE, c, kl);
                    past = Some(match past {
                        None => x,
                        Some(y) => m.bin(b, Bin::Or, y, x),
                    });
                }
                let past = past.expect("three corners");
                let idx = corners.map(|c| {
                    let g = m.bin(b, Bin::Add, base, c);
                    m.select(b, past, base, g)
                });
                if tail.is_none() {
                    store(m, b, p, idx);
                    return None;
                }
                let kp = m.i32(max_prims);
                Some((m.cmp(b, pred::IULT, p, kp), idx))
            });
            if let (Some(tail), Some((ok, idx))) = (tail, ok) {
                let then = self.new_block();
                store(self, then, p, idx);
                self.terminate(then, Term::Br(tail));
                self.terminate(b, Term::CondBr(ok, then, tail));
            }
        }

        // Every slot of the thread starts degenerate, before anything else.
        let passes = max_prims.div_ceil(lanes);
        let degenerate = [base; 3];
        let mut after_head = self.blocks[0].body.iter().position(|&x| V::Inst(x) == first).expect("head") + 1;
        for pass in 0..passes {
            let slot = if pass == 0 {
                flat
            } else {
                let k = self.i32(pass * lanes);
                let s = self.at(0, after_head, |m, e| m.bin(e, Bin::Add, flat, k));
                after_head += 1;
                s
            };
            if (pass + 1) * lanes <= max_prims {
                let n = self.blocks[0].body.len();
                self.at(0, after_head, |m, e| store(m, e, slot, degenerate));
                after_head += self.blocks[0].body.len() - n;
            } else {
                let rest = self.split_block(0, after_head);
                let kp = self.i32(max_prims);
                let ok = self.cmp(0, pred::IULT, slot, kp);
                let then = self.new_block();
                store(self, then, slot, degenerate);
                self.terminate(then, Term::Br(rest));
                self.terminate(0, Term::CondBr(ok, then, rest));
                // (the last pass: nothing follows in the entry)
            }
        }
        Ok(())
    }

    /// The vertex program of a mesh program of `lanes` threads (in x): see
    /// the module notes. Its one input is `SV_VertexID` (input element 0).
    pub(crate) fn mesh_vertex_program(&mut self, lanes: u32) -> Result<(), &'static str> {
        self.split_common()?;
        if lanes == 0 {
            return Err("no threads");
        }
        let roles = self.roles();
        let effects: Vec<Effect> = self.funcs.iter().map(effect).collect();
        let reached = self.reached();
        // The vertex outputs, each of the thread's own vertex.
        let mut outputs = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if let Some((Role::Vertex, args)) = self.call_role(&roles, i) {
                    if args.len() != 6 {
                        return Err("a vertex output of another form");
                    }
                    if !self.is_flat(&roles, args[5]) {
                        return Err("a vertex written by another thread");
                    }
                    outputs.push(i);
                }
            }
        }
        if outputs.is_empty() {
            return Err("no vertex outputs");
        }

        // What they need: their values, every branch, and what those read.
        let n = self.insts.len();
        let mut need = vec![false; n];
        let mut work: Vec<u32> = Vec::new();
        let mark = |need: &mut Vec<bool>, work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !need[i as usize]
            {
                need[i as usize] = true;
                work.push(i);
            }
        };
        for &i in &outputs {
            need[i as usize] = true;
            work.push(i);
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            if reached[b]
                && let Some(Term::CondBr(c, ..)) = blk.term
            {
                mark(&mut need, &mut work, c);
            }
        }
        let mut private_read: HashSet<u32> = HashSet::new();
        loop {
            while let Some(i) = work.pop() {
                let op = &self.insts[i as usize].op;
                match op {
                    Op::Call(f, _) => match (roles[*f as usize], effects[*f as usize]) {
                        (Role::Vertex | Role::Flat | Role::ThreadInGroup | Role::Group | Role::Thread, _) => {}
                        (_, Effect::Lanes) => return Err("a wave operation in the vertex part"),
                        (_, Effect::Writes) => return Err("the vertex part reads an effect's result"),
                        _ => {}
                    },
                    Op::Load(p) => match self.root_global(*p) {
                        Some(g) if self.globals[g as usize].space == 3 => {
                            return Err("the vertex part reads groupshared memory");
                        }
                        Some(g) if self.globals[g as usize].init.is_none() => {
                            private_read.insert(g);
                        }
                        Some(_) => {}
                        None => return Err("the vertex part reads memory of an unknown place"),
                    },
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                        return Err("the vertex part reads an atomic's result");
                    }
                    _ => {}
                }
                let op = op.clone();
                for_each_operand(&op, |v| mark(&mut need, &mut work, v));
            }
            // A thread's own memory read: its stores too.
            let mut more = false;
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in &blk.body {
                    if let Op::Store(p, _) = self.insts[i as usize].op
                        && !need[i as usize]
                        && self.root_global(p).is_some_and(|g| private_read.contains(&g))
                    {
                        need[i as usize] = true;
                        work.push(i);
                        more = true;
                    }
                }
            }
            if !more {
                break;
            }
        }

        // The rest goes; the thread and its group come from the vertex's index.
        for b in 0..self.blocks.len() {
            let blk = &mut self.blocks[b];
            blk.phis.retain(|&i| need[i as usize]);
            blk.body.retain(|&i| need[i as usize]);
        }
        let i32t = self.int(32);
        let i8t = self.int(8);
        let void = self.void();
        let t = self.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        self.ptr(t);
        let f_input = self.function("dx.op.loadInput.i32", t, Some(Attr::ReadNone), false);
        let (vid, lane, group) = self.at(0, 0, |m, e| {
            let (k4, z, c0, u) = (m.i32(4), m.i32(0), m.i8(0), m.undef(i32t));
            let vid = m.call(e, f_input, vec![k4, z, z, c0, u]);
            let kl = m.i32(lanes);
            let lane = m.bin(e, Bin::URem, vid, kl);
            let group = m.bin(e, Bin::UDiv, vid, kl);
            (vid, lane, group)
        });
        let zero = self.i32(0);
        let mut replace: Vec<(V, V)> = Vec::new();
        for b in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                let with = match self.call_role(&roles, i) {
                    Some((Role::Flat, _)) => Some(lane),
                    Some((r @ (Role::ThreadInGroup | Role::Group | Role::Thread), args)) => {
                        let x = args.get(1).and_then(|&c| self.int_value(c)) == Some(0);
                        Some(match (r, x) {
                            (_, false) => zero,
                            (Role::ThreadInGroup, true) => lane,
                            (Role::Group, true) => group,
                            _ => vid,
                        })
                    }
                    _ => None,
                };
                match with {
                    Some(v) => replace.push((V::Inst(i), v)),
                    None => kept.push(i),
                }
            }
            self.blocks[b].body = kept;
        }
        self.replace_uses(&replace);
        // Each vertex output, the vertex program's.
        for i in outputs {
            let Op::Call(f, args) = self.insts[i as usize].op.clone() else { unreachable!() };
            let suffix = self.funcs[f as usize]
                .name
                .rsplit_once('.')
                .map(|(_, s)| s.to_string())
                .unwrap_or_default();
            let vt = self.type_of(args[4]);
            let t = self.func_ty(void, vec![i32t, i32t, i32t, i8t, vt]);
            self.ptr(t);
            let f_out = self.function(&format!("dx.op.storeOutput.{suffix}"), t, Some(Attr::NoUnwind), false);
            let V::Func(f_out) = f_out else { unreachable!() };
            let k5 = self.i32(5);
            self.insts[i as usize].op = Op::Call(f_out, vec![k5, args[1], args[2], args[3], args[4]]);
        }
        Ok(())
    }

    /// Runs `f` with block `b`, and moves what it adds to `b`'s end to
    /// position `pos` of its body.
    fn at<R>(&mut self, b: usize, pos: usize, f: impl FnOnce(&mut Module, usize) -> R) -> R {
        let n = self.blocks[b].body.len();
        let r = f(self, b);
        let added: Vec<u32> = self.blocks[b].body.drain(n..).collect();
        let body = &mut self.blocks[b].body;
        let tail: Vec<u32> = body.drain(pos..).collect();
        body.extend(added);
        body.extend(tail);
        r
    }

    /// Moves what follows position `pos` of block `b` (its body from `pos`
    /// and its branch) to a new block, which `b`'s successors' phis now
    /// name; `b` is left without a branch.
    fn split_block(&mut self, b: usize, pos: usize) -> usize {
        let rest = self.new_block();
        let tail: Vec<u32> = self.blocks[b].body.drain(pos..).collect();
        self.blocks[rest].body = tail;
        let term = self.blocks[b].term.take();
        self.blocks[rest].term = term;
        for s in super::successors(term).iter().copied().collect::<Vec<_>>() {
            for k in 0..self.blocks[s].phis.len() {
                let p = self.blocks[s].phis[k];
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut() {
                        if x.1 == b {
                            x.1 = rest;
                        }
                    }
                }
            }
        }
        rest
    }

    /// Every use of each first value made a use of the second.
    fn replace_uses(&mut self, pairs: &[(V, V)]) {
        if pairs.is_empty() {
            return;
        }
        let map: std::collections::HashMap<V, V> = pairs.iter().copied().collect();
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| {
                if let Some(&w) = map.get(v) {
                    *v = w;
                }
            });
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term
                && let Some(&w) = map.get(&c)
            {
                blk.term = Some(Term::CondBr(w, t, f));
            }
        }
    }
}
