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

use std::collections::{HashMap, HashSet};

use super::super::{Attr, Bin, Const, Module, Op, Term, V, for_each_operand, map_operands, pred};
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
                        // The thread that fills a slot degenerate is the one
                        // that emits to it (its stores are ordered, another
                        // thread's are not).
                        if !self.own_slot(&roles, args[1], lanes) {
                            return Err("a primitive emitted by another thread");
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
        self.keep_effects()
    }

    /// Leaves what the program's effects need and nothing else: their
    /// operands, the branches they are control dependent on (and those that
    /// pick a needed join's value), and what those read. A branch nothing
    /// needed depends on goes straight to where its ways meet (or returns);
    /// blocks no longer reached are left empty. (The clean-up keeps every
    /// branch, and with it the work of the vertex part's branches and loops.)
    fn keep_effects(&mut self) -> Result<(), &'static str> {
        let reached = self.reached();
        let effects: Vec<Effect> = self.funcs.iter().map(effect).collect();
        let n = self.insts.len();
        let nb = self.blocks.len();
        let mut block_of = vec![usize::MAX; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                block_of[i as usize] = b;
            }
        }
        let (ipdom, deps) = self.control_dependence(&reached)?;
        let mut need = vec![false; n];
        let mut branch = vec![false; nb];
        let mut work: Vec<u32> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let root = match &self.insts[i as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                    Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                    _ => false,
                };
                if root {
                    need[i as usize] = true;
                    work.push(i);
                }
            }
        }
        let mut blocks: Vec<usize> = Vec::new();
        let mark_branch = |a: usize, branch: &mut Vec<bool>, blocks: &mut Vec<usize>, need: &mut Vec<bool>, work: &mut Vec<u32>, m: &Module| {
            if !branch[a] {
                branch[a] = true;
                blocks.push(a);
                if let Some(Term::CondBr(V::Inst(c), ..)) = m.blocks[a].term
                    && !need[c as usize]
                {
                    need[c as usize] = true;
                    work.push(c);
                }
            }
        };
        while !work.is_empty() || !blocks.is_empty() {
            while let Some(b) = blocks.pop() {
                for &a in &deps[b] {
                    mark_branch(a, &mut branch, &mut blocks, &mut need, &mut work, self);
                }
            }
            let Some(i) = work.pop() else { continue };
            let b = block_of[i as usize];
            if b != usize::MAX {
                blocks.push(b);
            }
            let op = self.insts[i as usize].op.clone();
            if let Op::Phi(inc) = &op {
                for &(_, p) in inc {
                    if p < nb && reached[p] {
                        mark_branch(p, &mut branch, &mut blocks, &mut need, &mut work, self);
                    }
                }
            }
            // A load needs the stores to its place (groupshared memory: all of them).
            if let Op::Load(p) = op
                && let Some(g) = self.root_global(p)
            {
                for (bb, blk) in self.blocks.iter().enumerate() {
                    if !reached[bb] {
                        continue;
                    }
                    for &k in &blk.body {
                        if let Op::Store(q, _) | Op::AtomicRmw(_, q, _) | Op::CmpXchg(q, ..) = self.insts[k as usize].op
                            && self.root_global(q) == Some(g)
                            && !need[k as usize]
                        {
                            need[k as usize] = true;
                            work.push(k);
                        }
                    }
                }
            }
            for_each_operand(&op, |v| {
                if let V::Inst(j) = v
                    && !need[j as usize]
                {
                    need[j as usize] = true;
                    work.push(j);
                }
            });
        }
        for b in 0..nb {
            if reached[b] && !branch[b] && matches!(self.blocks[b].term, Some(Term::CondBr(..))) {
                self.blocks[b].term = Some(match ipdom[b] {
                    Some(d) => Term::Br(d),
                    None => Term::Ret,
                });
            }
            let blk = &mut self.blocks[b];
            blk.phis.retain(|&i| need[i as usize]);
            blk.body.retain(|&i| need[i as usize]);
        }
        let now = self.reached();
        for b in 0..nb {
            if !now[b] {
                let blk = &mut self.blocks[b];
                blk.phis.clear();
                blk.body.clear();
                blk.term = Some(Term::Ret);
            }
        }
        for b in 0..nb {
            for k in 0..self.blocks[b].phis.len() {
                let p = self.blocks[b].phis[k];
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    inc.retain(|x| x.1 < nb && now[x.1]);
                }
            }
        }
        Ok(())
    }

    /// The vertex program of a mesh program of `lanes` threads (in x): see
    /// the module notes. Its one input is `SV_VertexID` (input element 0).
    /// `wave`: the lanes of a host wave, which runs a run of `wave` threads of
    /// the group aligned to `wave` (a first-lane read gives the value of such a run).
    pub(crate) fn mesh_vertex_program(&mut self, lanes: u32, wave: u32) -> Result<(), &'static str> {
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

        // What they need: their values, the branches they are control
        // dependent on (and those that pick a needed join's value), and what
        // those read; a first-lane read of a value every thread of the group
        // computes alike is that value.
        let n = self.insts.len();
        let nb = self.blocks.len();
        let mut block_of = vec![usize::MAX; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                block_of[i as usize] = b;
            }
        }
        let (ipdom, deps) = self.control_dependence(&reached)?;
        let firsts: Vec<(u32, V)> = (0..nb)
            .filter(|&b| reached[b])
            .flat_map(|b| self.blocks[b].body.iter().copied())
            .filter_map(|i| match &self.insts[i as usize].op {
                Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst.") => {
                    Some((i, args[1]))
                }
                _ => None,
            })
            .collect();
        let alike = self.group_uniform(&firsts.iter().map(|f| f.1).collect::<Vec<_>>());
        let mut first_of: std::collections::HashMap<u32, V> = std::collections::HashMap::new();
        // First-lane reads of values to take at the run's first thread.
        let mut at_first: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
        let mut searched: HashSet<u32> = HashSet::new();
        for (k, &(i, x)) in firsts.iter().enumerate() {
            if alike[k] {
                first_of.insert(i, x);
                continue;
            }
            let Some(leaves) = self.alike_in_waves(x, &roles, lanes, wave) else { continue };
            if leaves.is_empty() {
                first_of.insert(i, x);
                continue;
            }
            // The run's first thread comes to the read whenever any of its
            // threads does: each branch the read depends on goes the same way
            // in the run, or takes the way to it in a thread whenever it does
            // in a later one of the run (a bound on the index).
            let b = block_of[i as usize];
            // (and so on, up each branch's own)
            let mut chain: Vec<(usize, usize)> = deps[b].iter().map(|&a| (a, b)).collect();
            let mut k = 0;
            while k < chain.len() {
                let (a, _) = chain[k];
                for &d in &deps[a] {
                    if d != a && !chain.iter().any(|x| x.0 == d) {
                        chain.push((d, a));
                    }
                }
                k += 1;
            }
            let together = chain.iter().all(|&(a, b)| match self.blocks[a].term {
                Some(Term::CondBr(c, t, f)) => {
                    let alike = self.group_uniform(&[c])[0]
                        || self.alike_in_waves(c, &roles, lanes, wave).is_some_and(|l| l.is_empty());
                    // the way from `a` toward `b`
                    let toward = |s: usize| {
                        let mut y = Some(s);
                        while let Some(z) = y {
                            if z == b {
                                return true;
                            }
                            if Some(z) == ipdom[a] {
                                return false;
                            }
                            y = ipdom[z];
                        }
                        false
                    };
                    let way = match (toward(t), toward(f)) {
                        (true, false) => Some(true),
                        (false, true) => Some(false),
                        _ => None,
                    };
                    let ok = alike || way.is_some_and(|w| self.first_comes(c, w, &roles, lanes, wave));
                    if !ok {
                        debug_split(|| format!("first-lane read {i}: branch {a} on {}", self.expr(c, 5)));
                    }
                    ok
                }
                _ => true,
            });
            if together {
                first_of.insert(i, x);
                at_first.insert(i, leaves);
            } else if lanes % wave == 0 && self.ancestors_in_order(b).is_some() {
                // The run's first thread to come: found by asking each thread
                // of the run in turn whether it comes (no loop on the way).
                first_of.insert(i, x);
                at_first.insert(i, leaves);
                searched.insert(i);
            } else {
                debug_split(|| format!("first-lane read {i}: the threads of a run may come apart"));
            }
        }
        let mut need = vec![false; n];
        let mut branch = vec![false; nb];
        let mut work: Vec<u32> = outputs.clone();
        for &i in &outputs {
            need[i as usize] = true;
        }
        let mut blocks: Vec<usize> = Vec::new();
        let mut private_read: HashSet<u32> = HashSet::new();
        loop {
            while !work.is_empty() || !blocks.is_empty() {
                // A block that runs: the branches it depends on.
                while let Some(b) = blocks.pop() {
                    for &a in &deps[b] {
                        if !branch[a] {
                            branch[a] = true;
                            blocks.push(a);
                            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[a].term
                                && !need[c as usize]
                            {
                                need[c as usize] = true;
                                work.push(c);
                            }
                        }
                    }
                }
                let Some(i) = work.pop() else { continue };
                let b = block_of[i as usize];
                if b != usize::MAX {
                    blocks.push(b);
                }
                let op = &self.insts[i as usize].op;
                let mut reads = Vec::new();
                match op {
                    Op::Call(f, args) => match (roles[*f as usize], effects[*f as usize]) {
                        (Role::Vertex | Role::Flat | Role::ThreadInGroup | Role::Group | Role::Thread, _) => {}
                        (_, Effect::Lanes) if first_of.contains_key(&i) => reads.push(args[1]),
                        (_, Effect::Lanes) if self.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst.") => {
                            return Err("the vertex part reads the first lane of a value not shown alike in the group");
                        }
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
                    Op::Phi(inc) => {
                        // the branch that picks its value
                        for &(_, p) in inc {
                            if p < nb && reached[p] && !branch[p] {
                                branch[p] = true;
                                blocks.push(p);
                                if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[p].term
                                    && !need[c as usize]
                                {
                                    need[c as usize] = true;
                                    work.push(c);
                                }
                            }
                        }
                    }
                    _ => {}
                }
                if reads.is_empty() {
                    for_each_operand(op, |v| reads.push(v));
                }
                for v in reads {
                    if let V::Inst(j) = v
                        && !need[j as usize]
                    {
                        need[j as usize] = true;
                        work.push(j);
                    }
                }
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

        // The rest goes: a branch nothing needed depends on goes straight to
        // where its ways meet (or returns, where they never do); blocks no
        // longer reached are left empty.
        for b in 0..nb {
            if reached[b] && !branch[b] && matches!(self.blocks[b].term, Some(Term::CondBr(..))) {
                self.blocks[b].term = Some(match ipdom[b] {
                    Some(d) => Term::Br(d),
                    None => Term::Ret,
                });
            }
            let blk = &mut self.blocks[b];
            blk.phis.retain(|&i| need[i as usize]);
            blk.body.retain(|&i| need[i as usize]);
        }
        let now = self.reached();
        for b in 0..nb {
            if !now[b] {
                let blk = &mut self.blocks[b];
                blk.phis.clear();
                blk.body.clear();
                blk.term = Some(Term::Ret);
            }
        }
        for b in 0..nb {
            for k in 0..self.blocks[b].phis.len() {
                let p = self.blocks[b].phis[k];
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    inc.retain(|x| x.1 < nb && now[x.1]);
                }
            }
        }
        let mut first_of = first_of;
        // Last in the program first: a read made with a loop of its own (a
        // search) then lies after every read still to be made, never on its way.
        let rank = {
            let mut seen = vec![false; self.blocks.len()];
            let mut post = Vec::new();
            let mut stack = vec![(0usize, 0usize)];
            seen[0] = true;
            while let Some(&mut (b, ref mut k)) = stack.last_mut() {
                let succ: Vec<usize> = super::successors(self.blocks[b].term).iter().copied().collect();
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
            let mut rank = vec![usize::MAX; self.blocks.len()];
            for (k, &b) in post.iter().rev().enumerate() {
                rank[b] = k;
            }
            rank
        };
        let mut reads: Vec<(usize, usize, u32)> = at_first
            .keys()
            .copied()
            .filter(|&i| need[i as usize])
            .filter_map(|i| {
                (0..self.blocks.len()).find_map(|b| self.blocks[b].body.iter().position(|&x| x == i).map(|k| (rank[b], k, i)))
            })
            .collect();
        reads.sort_unstable_by(|a, b| b.cmp(a));
        for (_, _, i) in reads {
            let x = first_of[&i];
            let at = self.take_at_first(i, x, &roles, wave, searched.contains(&i))?;
            first_of.insert(i, at);
        }
        let firsts: Vec<(V, V)> = first_of
            .iter()
            .filter(|(i, _)| need[**i as usize])
            .map(|(&i, &x)| (V::Inst(i), x))
            .collect();
        for &(f, _) in &firsts {
            let V::Inst(i) = f else { unreachable!() };
            for blk in &mut self.blocks {
                blk.body.retain(|&x| x != i);
            }
        }
        self.replace_uses(&firsts);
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

    /// Whether every thread of an aligned run of `wave` threads of the group
    /// computes `x` the same: `x` is made, by operations that read no memory
    /// and no other lane, of values every thread of the group computes alike
    /// and of values of the thread's index alone that are the same for every
    /// thread of such a run (each of those checked for every index below
    /// `lanes`). A first-lane read of such a value in such a run is the value.
    /// The values of the index alone that differ in a run (none: `x` is alike
    /// in each run), each to be taken at the run's first thread: what a
    /// first-lane read gives where every thread of the run comes together.
    fn alike_in_waves(&self, x: V, roles: &[Role], lanes: u32, wave: u32) -> Option<Vec<u32>> {
        if wave == 0 || !wave.is_power_of_two() {
            return None;
        }
        let mut leaves = Vec::new();
        // The values `x` is made of, up to those of the group or of the index alone.
        let mut nodes: Vec<u32> = Vec::new();
        let mut seen: HashSet<u32> = HashSet::new();
        let mut stack = vec![x];
        while let Some(v) = stack.pop() {
            let V::Inst(i) = v else { continue };
            if !seen.insert(i) || nodes.len() > 4096 {
                continue;
            }
            nodes.push(i);
            if self.is_flat(roles, v) {
                continue;
            }
            for_each_operand(&self.insts[i as usize].op, |o| stack.push(o));
        }
        let group = self.group_uniform(&nodes.iter().map(|&i| V::Inst(i)).collect::<Vec<_>>());
        let of_group: HashSet<u32> = nodes.iter().zip(&group).filter(|x| *x.1).map(|x| *x.0).collect();
        // Of the index alone: made of constants and the index.
        let mut memo: std::collections::HashMap<u32, bool> = std::collections::HashMap::new();
        fn of_index(m: &Module, roles: &[Role], v: V, memo: &mut std::collections::HashMap<u32, bool>, depth: u32) -> bool {
            match v {
                V::Const(_) => true,
                V::Inst(i) => {
                    if let Some(&b) = memo.get(&i) {
                        return b;
                    }
                    if depth > 512 {
                        return false;
                    }
                    memo.insert(i, false);
                    let b = m.is_flat(roles, v)
                        || (m.lane_free_op(i) && {
                            let mut all = true;
                            for_each_operand(&m.insts[i as usize].op, |o| {
                                all &= matches!(o, V::Func(_)) || of_index(m, roles, o, memo, depth + 1)
                            });
                            all
                        });
                    memo.insert(i, b);
                    b
                }
                _ => false,
            }
        }
        // Check the way from `x` down to group and index values; a join is
        // such a value when its values are and every branch since its
        // block's immediate dominator goes the same way in each run (no loop).
        let mut block_of: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                block_of.insert(p, b);
            }
        }
        let (idom, _, _, _, preds) = self.natural_loops();
        // (strict: under a join, where a value must be alike in the run as
        // it is, not taken at the run's first thread: a join is not made again)
        let mut stack = vec![(x, false)];
        let mut done: HashSet<(u32, bool)> = HashSet::new();
        while let Some((v, strict)) = stack.pop() {
            let V::Inst(i) = v else { continue };
            if !done.insert((i, strict)) || of_group.contains(&i) {
                continue;
            }
            if of_index(self, roles, v, &mut memo, 0) {
                // made of constants alone (no index on its way): the same everywhere
                let mut indexed = false;
                let mut walk = vec![v];
                let mut met: HashSet<u32> = HashSet::new();
                while let Some(w) = walk.pop() {
                    let V::Inst(j) = w else { continue };
                    if !met.insert(j) {
                        continue;
                    }
                    if self.is_flat(roles, w) {
                        indexed = true;
                        break;
                    }
                    for_each_operand(&self.insts[j as usize].op, |o| walk.push(o));
                }
                if !indexed {
                    continue;
                }
                // the same in every run of `wave` threads, for every index
                let same = (0..lanes).all(|t| {
                    let first = t & !(wave - 1);
                    match (self.eval_at(v, t, roles), self.eval_at(v, first, roles)) {
                        (Some(a), Some(b)) => a == b,
                        _ => false,
                    }
                });
                if !same {
                    if strict {
                        debug_split(|| format!("not alike in waves under a join: {}", self.expr(v, 8)));
                        return None;
                    }
                    // the value of the run's first thread, where every thread of the run comes
                    leaves.push(i);
                }
                continue;
            }
            if let Op::Phi(inc) = &self.insts[i as usize].op {
                let Some(&b) = block_of.get(&i) else { return None };
                let top = idom[b];
                if top == usize::MAX {
                    debug_split(|| format!("join {i} with no dominator"));
                    return None;
                }
                let mut region: HashSet<usize> = HashSet::new();
                let mut looped = false;
                let mut walk = vec![b];
                while let Some(y) = walk.pop() {
                    for &p in &preds[y] {
                        // (a loop through `b`: its branches are in the region)
                        looped |= p == b;
                        if p != b && region.insert(p) && p != top {
                            walk.push(p);
                        }
                    }
                }
                region.insert(top);
                // A join in no loop is made again at the first thread (by the
                // ways its branches go there); one in a loop must be alike.
                let strict = strict || looped;
                for r in region {
                    if let Some(Term::CondBr(c, ..)) = self.blocks[r].term {
                        stack.push((c, strict));
                    }
                }
                for &(v, _) in inc {
                    stack.push((v, strict));
                }
                continue;
            }
            // A first-lane read of such a value; a read of memory nothing in the
            // program writes, at such a place; a handle or constant buffer read.
            if let Op::Call(f, args) = &self.insts[i as usize].op {
                let name = self.funcs[*f as usize].name.as_str();
                let s = name.strip_prefix("dx.op.").unwrap_or(name);
                let first = s.starts_with("waveReadLaneFirst.");
                let fixed = s.starts_with("cbufferLoadLegacy")
                    || s == "createHandleFromBinding"
                    || s == "createHandleFromHeap"
                    || s == "annotateHandle";
                // (nothing in the program writes memory: a read is a function of its place)
                let read = effect(&self.funcs[*f as usize]) == Effect::Reads && !self.has_aliasing_memory_write();
                // (a first-lane read is alike in the run; the vertex program
                // makes it as its own first-lane read is made, or refuses it)
                if first {
                    continue;
                }
                if fixed || read {
                    stack.extend(args[1..].iter().copied().filter(|a| !matches!(a, V::Const(_))).map(|a| (a, strict)));
                    continue;
                }
            }
            if !self.lane_free_op(i) {
                debug_split(|| {
                    let name = match &self.insts[i as usize].op {
                        Op::Call(f, _) => self.funcs[*f as usize].name.clone(),
                        _ => String::new(),
                    };
                    format!("not alike in waves at {i} {name} {:?}", self.insts[i as usize].op)
                });
                return None;
            }
            for_each_operand(&self.insts[i as usize].op, |o| stack.push((o, strict)));
        }
        Some(leaves)
    }

    /// `x` as the first thread of the thread's run of `wave` threads makes it,
    /// made again right before the first-lane read `read`: every value on
    /// its way that depends on the thread's index (or is made where the read
    /// is not always reached through) is made again of the index of the run's
    /// first thread; a join in no loop by the ways its branches go for that
    /// thread. What is made again reads no other lane and writes nothing; no
    /// division is made where the program might not have made it.
    ///
    /// `search`: not every thread of the run comes to the read together: the
    /// first of them to come is found by a loop over the run's threads, each
    /// asked whether it comes (whether each branch on the way from the
    /// program's start goes its way, those branches' values made again for
    /// that thread), and `x` is made again for it.
    fn take_at_first(&mut self, read: u32, x: V, roles: &[Role], wave: u32, search: bool) -> Result<V, &'static str> {
        let nb = self.blocks.len();
        let rb = (0..nb)
            .find(|&b| self.blocks[b].body.contains(&read))
            .ok_or("a first-lane read in no block")?;
        let mut block_of: HashMap<u32, usize> = HashMap::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                block_of.insert(i, b);
            }
        }
        let (idom, depth, _, _, preds) = self.natural_loops();
        let doms = |a: usize, mut b: usize| -> bool {
            if idom.get(b).is_none() {
                return false;
            }
            while depth[b] > depth[a] {
                b = idom[b];
            }
            a == b
        };
        // The blocks between a join's immediate dominator and the join, in an order
        // where each comes after its predecessors there (None: a loop).
        let region_of = |jb: usize| -> Option<(usize, Vec<usize>)> {
            let top = idom[jb];
            if top == usize::MAX {
                return None;
            }
            let mut region: HashSet<usize> = HashSet::new();
            let mut walk = vec![jb];
            while let Some(y) = walk.pop() {
                for &p in &preds[y] {
                    if p == jb {
                        return None;
                    }
                    if region.insert(p) && p != top {
                        walk.push(p);
                    }
                }
            }
            region.insert(top);
            let mut order = Vec::new();
            let mut placed: HashSet<usize> = HashSet::new();
            while order.len() < region.len() {
                let before = order.len();
                // (in block order: the same program every time)
                let mut rs: Vec<usize> = region.iter().copied().collect();
                rs.sort_unstable();
                for r in rs {
                    if !placed.contains(&r) && (r == top || preds[r].iter().all(|p| !region.contains(p) || placed.contains(p))) {
                        placed.insert(r);
                        order.push(r);
                    }
                }
                if order.len() == before {
                    return None;
                }
            }
            Some((top, order))
        };
        // What depends on the index.
        fn on_index(
            m: &Module,
            roles: &[Role],
            v: V,
            memo: &mut HashMap<u32, bool>,
            block_of: &HashMap<u32, usize>,
            region_of: &dyn Fn(usize) -> Option<(usize, Vec<usize>)>,
        ) -> bool {
            let V::Inst(i) = v else { return false };
            if m.is_flat(roles, v) {
                return true;
            }
            if let Some(&r) = memo.get(&i) {
                return r;
            }
            memo.insert(i, false);
            let op = &m.insts[i as usize].op;
            let first = matches!(op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst."));
            let mut r = false;
            if !first {
                let mut ops = Vec::new();
                for_each_operand(op, |o| ops.push(o));
                if let Op::Phi(_) = op
                    && let Some(&jb) = block_of.get(&i)
                    && let Some((_, order)) = region_of(jb)
                {
                    for blk in order {
                        if let Some(Term::CondBr(c, ..)) = m.blocks[blk].term {
                            ops.push(c);
                        }
                    }
                }
                for o in ops {
                    r |= on_index(m, roles, o, memo, block_of, region_of);
                }
            }
            memo.insert(i, r);
            r
        }
        let mut memo = HashMap::new();
        if !on_index(self, roles, x, &mut memo, &block_of, &region_of) {
            return Ok(x);
        }
        let flat = {
            let mut found = None;
            let mut stack = vec![x];
            let mut seen = HashSet::new();
            while let Some(v) = stack.pop() {
                let V::Inst(i) = v else { continue };
                if !seen.insert(i) {
                    continue;
                }
                if self.is_flat(roles, v) {
                    found = Some(v);
                    break;
                }
                for_each_operand(&self.insts[i as usize].op, |o| stack.push(o));
                if let Op::Phi(_) = self.insts[i as usize].op
                    && let Some((_, order)) = block_of.get(&i).and_then(|&jb| region_of(jb))
                {
                    for blk in order {
                        if let Some(Term::CondBr(c, ..)) = self.blocks[blk].term {
                            stack.push(c);
                        }
                    }
                }
            }
            found.ok_or("a value of the index without the index")?
        };
        let pos = self.blocks[rb].body.iter().position(|&k| k == read).expect("in its block");
        struct Again<'a> {
            roles: &'a [Role],
            flat: V,
            first: V,
            rb: usize,
            /// Where what is made again goes.
            at: usize,
            /// Made for a thread that may not be its run's first to come anywhere.
            search: bool,
            memo: &'a HashMap<u32, bool>,
            block_of: &'a HashMap<u32, usize>,
            doms: &'a dyn Fn(usize, usize) -> bool,
            region_of: &'a dyn Fn(usize) -> Option<(usize, Vec<usize>)>,
            made: HashMap<u32, V>,
            failed: Option<&'static str>,
        }
        impl Again<'_> {
            fn value(&mut self, m: &mut Module, v: V) -> V {
                let V::Inst(i) = v else { return v };
                if m.is_flat(self.roles, v) || v == self.flat {
                    return self.first;
                }
                let here = self.block_of.get(&i).is_some_and(|&b| (self.doms)(b, self.rb));
                if here && !self.memo.get(&i).copied().unwrap_or(false) {
                    return v;
                }
                if let Some(&w) = self.made.get(&i) {
                    return w;
                }
                let op = m.insts[i as usize].op.clone();
                let ty = m.insts[i as usize].ty;
                let b = self.at;
                let w = match op {
                    Op::Phi(inc) => {
                        let Some(&jb) = self.block_of.get(&i) else {
                            self.failed = Some("a join in no block");
                            return v;
                        };
                        let Some((top, order)) = (self.region_of)(jb) else {
                            self.failed = Some("a first-lane read of a join in a loop of the thread's index");
                            return v;
                        };
                        // whether the first thread comes into each block of the region
                        let yes = m.bool(true);
                        let mut reach: HashMap<usize, V> = HashMap::new();
                        reach.insert(top, yes);
                        let edge = |me: &mut Self, m: &mut Module, p: usize, s: usize| -> V {
                            match m.blocks[p].term {
                                Some(Term::CondBr(c, t, f)) if t != f => {
                                    let c = me.value(m, c);
                                    if t == s {
                                        c
                                    } else {
                                        let yes = m.bool(true);
                                        m.bin(b, Bin::Xor, c, yes)
                                    }
                                }
                                _ => m.bool(true),
                            }
                        };
                        for &r in &order {
                            if r == top {
                                continue;
                            }
                            let mut any: Option<V> = None;
                            for p in m_preds(m, r) {
                                let Some(&rp) = reach.get(&p) else { continue };
                                let e = edge(self, m, p, r);
                                let both = m.bin(b, Bin::And, rp, e);
                                any = Some(match any {
                                    None => both,
                                    Some(a) => m.bin(b, Bin::Or, a, both),
                                });
                            }
                            let no = m.bool(false);
                            reach.insert(r, any.unwrap_or(no));
                        }
                        let mut acc: Option<V> = None;
                        for (val, p) in inc {
                            let Some(&rp) = reach.get(&p) else { continue };
                            let e = edge(self, m, p, jb);
                            let sel = m.bin(b, Bin::And, rp, e);
                            let val = self.value(m, val);
                            acc = Some(match acc {
                                None => val,
                                Some(a) => m.select(b, sel, val, a),
                            });
                        }
                        match acc {
                            Some(a) => a,
                            None => {
                                self.failed = Some("a join with no way in");
                                v
                            }
                        }
                    }
                    Op::Call(f, args) if m.funcs[f as usize].name.starts_with("dx.op.waveReadLaneFirst.") => {
                        // Where the read is always passed, as the vertex program
                        // makes it. Elsewhere it counts on the way the first thread
                        // takes there, where the first thread is the run's first to
                        // come: its own value.
                        if here {
                            return v;
                        }
                        if self.search {
                            self.failed = Some("a first-lane read on the way to a first-lane read the run comes to apart");
                            return v;
                        }
                        self.value(m, args[1])
                    }
                    Op::Call(f, _) if !matches!(effect(&m.funcs[f as usize]), Effect::Pure | Effect::Reads) => {
                        self.failed = Some("a first-lane read of an effect's or another lane's value");
                        return v;
                    }
                    Op::Load(_) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Gep(..) => {
                        self.failed = Some("a first-lane read of memory");
                        return v;
                    }
                    // An integer division the first thread may not have made
                    // (one where the read is always passed it made too, and a
                    // float division is defined everywhere): made total, its
                    // value the same wherever the program's own is defined (by
                    // 0: 1; signed, by -1: the negation, which overflows as the
                    // program's would not be made).
                    Op::Bin(op @ (Bin::UDiv | Bin::SDiv | Bin::URem), a, d)
                        if !here
                            && m.int_value(d).is_none_or(|k| k == 0 || k == -1)
                            && matches!(m.types[ty.0 as usize], super::super::TypeDef::Int(_)) =>
                    {
                        let (a, d) = (self.value(m, a), self.value(m, d));
                        let zero = m.int_const(ty, 0);
                        let one = m.int_const(ty, 1);
                        let is0 = m.cmp(b, pred::EQ, d, zero);
                        if op == Bin::SDiv {
                            let minus = m.int_const(ty, -1);
                            let is_m1 = m.cmp(b, pred::EQ, d, minus);
                            let bad = m.bin(b, Bin::Or, is0, is_m1);
                            let safe = m.select(b, bad, one, d);
                            let q = m.bin(b, Bin::SDiv, a, safe);
                            let neg = m.bin(b, Bin::Sub, zero, a);
                            m.select(b, is_m1, neg, q)
                        } else {
                            let safe = m.select(b, is0, one, d);
                            m.bin(b, op, a, safe)
                        }
                    }
                    mut op => {
                        let mut ops = Vec::new();
                        for_each_operand(&op, |o| ops.push(o));
                        let new: Vec<V> = ops.into_iter().map(|o| self.value(m, o)).collect();
                        let mut k = 0;
                        map_operands(&mut op, |o| {
                            *o = new[k];
                            k += 1;
                        });
                        m.push(b, ty, op)
                    }
                };
                self.made.insert(i, w);
                w
            }
        }
        fn m_preds(m: &Module, r: usize) -> Vec<usize> {
            (0..m.blocks.len()).filter(|&p| super::successors(m.blocks[p].term).contains(&r)).collect()
        }
        let mut again = Again {
            roles,
            flat,
            first: flat,
            rb,
            at: rb,
            search,
            memo: &memo,
            block_of: &block_of,
            doms: &doms,
            region_of: &region_of,
            made: HashMap::new(),
            failed: None,
        };
        let w = if !search {
            self.at(rb, pos, |m, b| {
                let k = m.i32(!(wave - 1));
                again.first = m.bin(b, Bin::And, flat, k);
                again.value(m, x)
            })
        } else {
            let order = self.ancestors_in_order(rb).ok_or("a first-lane read after a loop")?;
            // rb: ..., the run's first index; head: thread `l` of the run, whether
            // it comes (or is the run's last); found: `x` for it; rest: the read on.
            let rest = self.split_block(rb, pos);
            let (head, found) = (self.new_block(), self.new_block());
            let k = self.i32(!(wave - 1));
            let base = self.bin(rb, Bin::And, flat, k);
            self.terminate(rb, Term::Br(head));
            let i32t = self.int(32);
            let l = self.phi(head, i32t);
            again.at = head;
            again.first = l;
            let yes = self.bool(true);
            let mut reach: HashMap<usize, V> = HashMap::new();
            reach.insert(0, yes);
            for &r in &order {
                if r == 0 {
                    continue;
                }
                let mut any: Option<V> = None;
                let preds: Vec<usize> = (0..self.blocks.len())
                    .filter(|&p| p != head && p != found && p != rest && super::successors(self.blocks[p].term).contains(&r))
                    .collect();
                for p in preds {
                    let Some(&rp) = reach.get(&p) else { continue };
                    let e = match self.blocks[p].term {
                        Some(Term::CondBr(c, t, f)) if t != f => {
                            let c = again.value(self, c);
                            if t == r { c } else { self.bin(head, Bin::Xor, c, yes) }
                        }
                        _ => yes,
                    };
                    let both = self.bin(head, Bin::And, rp, e);
                    any = Some(match any {
                        None => both,
                        Some(a) => self.bin(head, Bin::Or, a, both),
                    });
                }
                let no = self.bool(false);
                reach.insert(r, any.unwrap_or(no));
            }
            let comes = reach.get(&rb).copied().ok_or("a first-lane read the program's start does not reach")?;
            let one = self.i32(1);
            let next = self.bin(head, Bin::Add, l, one);
            let w32 = self.i32(wave);
            let end = self.bin(head, Bin::Add, base, w32);
            let last = self.cmp(head, pred::IUGE, next, end);
            let stop = self.bin(head, Bin::Or, comes, last);
            self.terminate(head, Term::CondBr(stop, found, head));
            self.set_phi(l, vec![(base, rb), (next, head)]);
            again.at = found;
            again.made.clear();
            let w = again.value(self, x);
            self.terminate(found, Term::Br(rest));
            w
        };
        if let Some(why) = again.failed {
            return Err(why);
        }
        Ok(w)
    }

    /// The blocks from which `b` is reached (with `b`), each after every one
    /// of them that leads to it (None: a loop among them).
    fn ancestors_in_order(&self, b: usize) -> Option<Vec<usize>> {
        let nb = self.blocks.len();
        let reached = self.reached();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for p in 0..nb {
            if reached[p] {
                for &s in super::successors(self.blocks[p].term).iter() {
                    preds[s].push(p);
                }
            }
        }
        let mut set: HashSet<usize> = HashSet::new();
        let mut walk = vec![b];
        set.insert(b);
        while let Some(y) = walk.pop() {
            for &p in &preds[y] {
                if set.insert(p) {
                    walk.push(p);
                }
            }
        }
        let mut order = Vec::new();
        let mut placed: HashSet<usize> = HashSet::new();
        while order.len() < set.len() {
            let before = order.len();
            let mut ready: Vec<usize> = set
                .iter()
                .copied()
                .filter(|r| !placed.contains(r) && preds[*r].iter().all(|p| !set.contains(p) || placed.contains(p)))
                .collect();
            ready.sort_unstable();
            for r in ready {
                placed.insert(r);
                order.push(r);
            }
            if order.len() == before {
                return None;
            }
        }
        Some(order)
    }

    /// Whether primitive index `p` is a slot the thread itself fills: its
    /// index in the group, plus a multiple of `lanes`.
    fn own_slot(&self, roles: &[Role], p: V, lanes: u32) -> bool {
        if self.is_flat(roles, p) {
            return true;
        }
        let V::Inst(i) = p else { return false };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                let k = |v: V| self.int_value(v).is_some_and(|k| k >= 0 && k % i64::from(lanes) == 0);
                (self.is_flat(roles, a) && k(b)) || (self.is_flat(roles, b) && k(a))
            }
            _ => false,
        }
    }

    /// A key of how the vertex outputs `outputs` (signature element ids: the
    /// position and depth) are computed: a hash of what their stores need
    /// (their values, and what those are made of, down to constants, inputs
    /// and memory reads), each instruction by its operation, its type and its
    /// operands' places in that graph, so that two programs that compute those
    /// outputs by the same operations from the same inputs have one key,
    /// whatever else they do. Branches are left out (two programs that differ
    /// only in them share a key: a key may group more programs than compute
    /// alike, never fewer). Reads of resources count by their operation and
    /// type alone, not by where they read (`LARP_SPLIT_CLASS_BY_BINDING`, a
    /// diagnostic: by where they read too). None: no such output is stored.
    pub(crate) fn position_class(&self, outputs: &[u32]) -> Option<[u8; 32]> {
        let roles = self.roles();
        let reached = self.reached();
        let mut stores = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if let Some((Role::Vertex, args)) = self.call_role(&roles, i)
                    && args.len() == 6
                    && self.int_value(args[1]).is_some_and(|id| outputs.contains(&(id as u32)))
                {
                    stores.push(i);
                }
            }
        }
        if stores.is_empty() {
            return None;
        }
        let mut h = blake3::Hasher::new();
        let mut place: HashMap<u32, u64> = HashMap::new();
        fn visit(m: &Module, v: V, h: &mut blake3::Hasher, place: &mut HashMap<u32, u64>) {
            match v {
                V::Const(c) => {
                    h.update(b"k");
                    h.update(format!("{:?}{:?}", m.types[m.consts[c as usize].0.0 as usize], m.consts[c as usize].1).as_bytes());
                    if let super::super::Const::Aggregate(fields) = &m.consts[c as usize].1 {
                        for &f in fields {
                            visit(m, V::Const(f), h, place);
                        }
                    }
                }
                V::Global(g) => {
                    h.update(b"g");
                    h.update(m.globals[g as usize].name.as_bytes());
                }
                V::Func(f) => {
                    h.update(b"f");
                    h.update(m.funcs[f as usize].name.as_bytes());
                }
                V::Inst(i) => {
                    if let Some(&p) = place.get(&i) {
                        h.update(b"@");
                        h.update(&p.to_le_bytes());
                        return;
                    }
                    let p = place.len() as u64;
                    place.insert(i, p);
                    let inst = &m.insts[i as usize];
                    // A read of a resource (a handle, a constant buffer, a view):
                    // by its operation and type alone, not where it reads (two
                    // programs that bind their inputs at other places share a key).
                    if let Op::Call(f, _) = &inst.op
                        && std::env::var_os("LARP_SPLIT_CLASS_BY_BINDING").is_none()
                    {
                        let name = m.funcs[*f as usize].name.as_str();
                        let s = name.strip_prefix("dx.op.").unwrap_or(name);
                        let class = s.split('.').next().unwrap_or_default();
                        if matches!(
                            class,
                            "createHandleFromBinding" | "createHandleFromHeap" | "annotateHandle" | "cbufferLoadLegacy"
                                | "rawBufferLoad" | "bufferLoad" | "textureLoad" | "sampleLevel" | "sample"
                                | "sampleGrad" | "sampleBias" | "sampleCmpLevelZero" | "getDimensions"
                        ) {
                            h.update(b"(read ");
                            h.update(class.as_bytes());
                            h.update(format!("{:?})", m.types[inst.ty.0 as usize]).as_bytes());
                            return;
                        }
                    }
                    h.update(b"(");
                    h.update(format!("{:?}", m.types[inst.ty.0 as usize]).as_bytes());
                    let mut ops = Vec::new();
                    for_each_operand(&inst.op, |o| ops.push(o));
                    let what = match &inst.op {
                        Op::Bin(b, ..) => format!("bin{}", *b as u8),
                        Op::Cast(c, _) => format!("cast{}", *c as u8),
                        Op::Cmp(p, ..) => format!("cmp{p}"),
                        Op::Select(..) => "select".into(),
                        Op::Extract(_, k) => format!("extract{k}"),
                        Op::Call(f, _) => format!("call {}", m.funcs[*f as usize].name),
                        Op::Phi(_) => "phi".into(),
                        Op::Gep(t, ..) => format!("gep{:?}", m.types[t.0 as usize]),
                        Op::Load(_) => "load".into(),
                        Op::Store(..) => "store".into(),
                        Op::AtomicRmw(r, ..) => format!("rmw{}", *r as u8),
                        Op::CmpXchg(..) => "cmpxchg".into(),
                    };
                    h.update(what.as_bytes());
                    for o in ops {
                        visit(m, o, h, place);
                    }
                    h.update(b")");
                }
            }
        }
        for i in stores {
            visit(self, V::Inst(i), &mut h, &mut place);
        }
        Some(*h.finalize().as_bytes())
    }

    /// Whether, in every run of `wave` threads of the group, the run's first
    /// thread finds `c` to be `way` whenever a thread of the run does: `c`
    /// compares a value of the index alone that is least at the run's first
    /// thread (checked for every index below `lanes`) with a value alike in
    /// the run, the way that keeps the lesser indices.
    fn first_comes(&self, c: V, way: bool, roles: &[Role], lanes: u32, wave: u32) -> bool {
        let V::Inst(i) = c else { return false };
        let Op::Cmp(p, x, y) = self.insts[i as usize].op else { return false };
        // as `lhs < rhs` or `lhs <= rhs` holding where `c` is `way`
        let (lhs, rhs) = match (p, way) {
            (pred::IULT | pred::IULE, true) | (pred::IUGE | pred::IUGT, false) => (x, y),
            (pred::IUGT | pred::IUGE, true) | (pred::IULE | pred::IULT, false) => (y, x),
            _ => return false,
        };
        let alike = |v: V| {
            matches!(v, V::Const(_))
                || self.group_uniform(&[v])[0]
                || self.alike_in_waves(v, roles, lanes, wave).is_some_and(|l| l.is_empty())
        };
        if !alike(rhs) {
            return false;
        }
        // least at the run's first thread
        (0..lanes).all(|t| match (self.eval_at(lhs, t & !(wave - 1), roles), self.eval_at(lhs, t, roles)) {
            (Some(a), Some(b)) => a <= b,
            _ => false,
        })
    }

    /// `v` written out to depth `d` (for `LARP_SPLIT_DEBUG`).
    fn expr(&self, v: V, d: u32) -> String {
        match v {
            V::Const(_) => self.int_value(v).map_or("k".into(), |k| k.to_string()),
            V::Inst(i) if d > 0 => {
                let op = &self.insts[i as usize].op;
                let name = match op {
                    Op::Call(f, _) => self.funcs[*f as usize].name.trim_start_matches("dx.op.").to_string(),
                    Op::Bin(b, ..) => format!("{b:?}"),
                    Op::Cmp(p, ..) => format!("cmp{p}"),
                    Op::Cast(c, _) => format!("{c:?}"),
                    Op::Phi(_) => "phi".into(),
                    o => format!("{:?}", std::mem::discriminant(o)),
                };
                let mut args = Vec::new();
                for_each_operand(op, |o| args.push(self.expr(o, d - 1)));
                format!("{name}#{i}({})", args.join(","))
            }
            V::Inst(i) => format!("#{i}"),
            _ => "g".into(),
        }
    }

    /// Whether instruction `i` reads nothing but its operands (no memory, no
    /// other lane, no join of branches).
    fn lane_free_op(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(..) | Op::Cmp(..) | Op::Cast(..) | Op::Select(..) | Op::Extract(..) => true,
            // a function of its arguments alone, but the thread's ids
            Op::Call(f, _) => {
                effect(&self.funcs[*f as usize]) == Effect::Pure
                    && !matches!(
                        role(&self.funcs[*f as usize].name),
                        Role::Flat | Role::ThreadInGroup | Role::Group | Role::Thread
                    )
                    && !self.funcs[*f as usize].name.contains("waveGetLane")
            }
            _ => false,
        }
    }

    /// The integer value of `v` (made of constants and the thread's index) at index `t`.
    fn eval_at(&self, v: V, t: u32, roles: &[Role]) -> Option<u64> {
        let bits = |m: &Module, v: V| match m.types[m.type_of(v).0 as usize] {
            super::super::TypeDef::Int(b) => Some(b),
            _ => None,
        };
        let mask = |b: u32| if b >= 64 { !0u64 } else { (1u64 << b) - 1 };
        let sx = |x: u64, b: u32| if b >= 64 { x as i64 } else { ((x << (64 - b)) as i64) >> (64 - b) };
        match v {
            V::Const(_) => Some(self.int_value(v)? as u64 & mask(bits(self, v)?)),
            V::Inst(i) => {
                if self.is_flat(roles, v) {
                    return Some(u64::from(t));
                }
                let b = bits(self, v)?;
                let r = match &self.insts[i as usize].op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (self.eval_at(*x, t, roles)?, self.eval_at(*y, t, roles)?);
                        match op {
                            Bin::Add => x.wrapping_add(y),
                            Bin::Sub => x.wrapping_sub(y),
                            Bin::Mul => x.wrapping_mul(y),
                            Bin::UDiv => x.checked_div(y)?,
                            Bin::URem => x.checked_rem(y)?,
                            Bin::SDiv => (sx(x, b).checked_div(sx(y, b))?) as u64,
                            Bin::Shl => {
                                if y >= u64::from(b) { return None }
                                x << y
                            }
                            Bin::LShr => {
                                if y >= u64::from(b) { return None }
                                x >> y
                            }
                            Bin::AShr => {
                                if y >= u64::from(b) { return None }
                                (sx(x, b) >> y) as u64
                            }
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let ob = bits(self, *x)?;
                        let (x, y) = (self.eval_at(*x, t, roles)?, self.eval_at(*y, t, roles)?);
                        let (a, c) = (sx(x, ob), sx(y, ob));
                        u64::from(match *p {
                            pred::EQ => x == y,
                            pred::NE => x != y,
                            pred::IUGT => x > y,
                            pred::IUGE => x >= y,
                            pred::IULT => x < y,
                            pred::IULE => x <= y,
                            pred::SGT => a > c,
                            pred::SGE => a >= c,
                            pred::SLT => a < c,
                            pred::SLE => a <= c,
                            _ => return None,
                        })
                    }
                    Op::Select(c, x, y) => {
                        if self.eval_at(*c, t, roles)? & 1 != 0 { self.eval_at(*x, t, roles)? } else { self.eval_at(*y, t, roles)? }
                    }
                    Op::Cast(op, x) => {
                        let ob = bits(self, *x)?;
                        let x = self.eval_at(*x, t, roles)?;
                        match op {
                            super::super::Cast::ZExt | super::super::Cast::Trunc => x,
                            super::super::Cast::SExt => sx(x, ob) as u64,
                            _ => return None,
                        }
                    }
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        let s = name.strip_prefix("dx.op.").unwrap_or(name);
                        let code = self.int_value(*args.first()?)?;
                        let a = |k: usize| self.eval_at(*args.get(k)?, t, roles);
                        let sb = |x: u64| sx(x, b);
                        match (s.split('.').next()?, code) {
                            ("unaryBits", 31) => u64::from((a(1)? & mask(b)).count_ones()),
                            ("unaryBits", 32) => {
                                let x = a(1)? & mask(b);
                                if x == 0 { mask(b) } else { u64::from(x.trailing_zeros()) }
                            }
                            ("unary", 30) => u64::from((a(1)? as u32).reverse_bits()),
                            ("binary", 37) => sb(a(1)?).max(sb(a(2)?)) as u64,
                            ("binary", 38) => sb(a(1)?).min(sb(a(2)?)) as u64,
                            ("binary", 39) => a(1)?.max(a(2)?),
                            ("binary", 40) => a(1)?.min(a(2)?),
                            _ => return None,
                        }
                    }
                    _ => return None,
                };
                Some(r & mask(b))
            }
            _ => None,
        }
    }

    /// The immediate postdominator of each reached block (`None`: the
    /// program's end, past every return), and the blocks each block is
    /// control dependent on. An error when a reached block never returns.
    fn control_dependence(&self, reached: &[bool]) -> Result<(Vec<Option<usize>>, Vec<Vec<usize>>), &'static str> {
        let nb = self.blocks.len();
        let exit = nb;
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb + 1];
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb + 1];
        for b in 0..nb {
            if !reached[b] {
                continue;
            }
            let mut s: Vec<usize> = super::successors(self.blocks[b].term).iter().copied().collect();
            if matches!(self.blocks[b].term, Some(Term::Ret) | None) {
                s.push(exit);
            }
            for &t in &s {
                preds[t].push(b);
            }
            succs[b] = s;
        }
        // Dominators of the reversed graph (Cooper, Harvey and Kennedy), from the end.
        let mut order = Vec::new();
        let mut seen = vec![false; nb + 1];
        let mut stack = vec![(exit, 0usize)];
        seen[exit] = true;
        while let Some(&mut (x, ref mut k)) = stack.last_mut() {
            if *k < preds[x].len() {
                let p = preds[x][*k];
                *k += 1;
                if !seen[p] {
                    seen[p] = true;
                    stack.push((p, 0));
                }
            } else {
                order.push(x);
                stack.pop();
            }
        }
        if (0..nb).any(|b| reached[b] && !seen[b]) {
            return Err("a loop with no way out");
        }
        order.reverse();
        let mut rank = vec![usize::MAX; nb + 1];
        for (k, &x) in order.iter().enumerate() {
            rank[x] = k;
        }
        let mut idom = vec![usize::MAX; nb + 1];
        idom[exit] = exit;
        let mut changed = true;
        while changed {
            changed = false;
            for &x in &order[1..] {
                let mut new = usize::MAX;
                for &s in &succs[x] {
                    if idom[s] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        s
                    } else {
                        let (mut a, mut b) = (new, s);
                        while a != b {
                            while rank[a] > rank[b] {
                                a = idom[a];
                            }
                            while rank[b] > rank[a] {
                                b = idom[b];
                            }
                        }
                        a
                    };
                }
                if idom[x] != new {
                    idom[x] = new;
                    changed = true;
                }
            }
        }
        // Edge a -> s: every block from s up to (not including) a's immediate
        // postdominator depends on a.
        let mut deps: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for a in 0..nb {
            if !reached[a] {
                continue;
            }
            for &s in &succs[a] {
                let mut y = s;
                while y != idom[a] && y != exit {
                    if !deps[y].contains(&a) {
                        deps[y].push(a);
                    }
                    y = idom[y];
                }
            }
        }
        let ipdom = (0..nb).map(|b| (reached[b] && idom[b] != exit).then_some(idom[b])).collect();
        Ok((ipdom, deps))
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

/// `LARP_SPLIT_DEBUG`: why a split stops, on stderr.
fn debug_split(what: impl FnOnce() -> String) {
    if std::env::var_os("LARP_SPLIT_DEBUG").is_some() {
        eprintln!("split: {}", what());
    }
}

/// Deepest value chain followed by [`Module::group_uniform`].
const SPLIT_DEPTH: u32 = 2048;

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
