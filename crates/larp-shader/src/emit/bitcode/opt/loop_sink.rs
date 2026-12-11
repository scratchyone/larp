//! [`LOOP_SINK`](crate::emit::loop_sink): register pressure of compute programs whose
//! loops read values made before the loop.
//!
//! A value made before a loop and read on its trips stays in a register for the whole
//! loop. On NVIDIA that is where hot compute programs lose occupancy (HOME-3182: 1868
//! keeps about 123 registers live into its main loop; many are title-memory page entries
//! and the handles made from them).
//!
//! For each loop (largest first) `sink_loads_into_loops` takes the values made outside it
//! that are pure arithmetic, reads of views the program cannot change (`rawBufferLoad`/
//! `bufferLoad`/`textureLoad` of an `annotateHandle` that is not a UAV's, or
//! `cbufferLoadLegacy`), their components, or handles, and whose every use is in the loop
//! (at most [`MAX_DEPTH`] loops deeper, never a phi or a branch condition) or by another
//! such value. Their leaves are constants or values the loop reads anyway. Each block of
//! the loop that reads one gets its own copy of what it needs (at most [`MAX_TREE`]
//! values), before the first read there; the originals die. Nothing new is live through
//! the loop, and every copy is the same op on the same operands (a read of a view nothing
//! in the dispatch may write), so values are bit-identical. `LARP_OPT_LOOP_SINK_CHECK`
//! also runs the CPU interpreter on the program before and after and keeps the original
//! on any difference.

use super::super::{Inst, Module, Op, Term, V, for_each_operand};
use super::map_operands;

/// Most blocks one component is loaded again in.
const MAX_BLOCKS: usize = 4;
/// Most loops deeper than its block a component is loaded again in.
const MAX_DEPTH: usize = 2;
/// Most values made again in one block of the loop.
const MAX_TREE: usize = 24;

impl Module {
    /// Whether `id` is a load of a view the program cannot change.
    fn sinkable_read(&self, id: u32) -> bool {
        let Op::Call(f, args) = &self.insts[id as usize].op else { return false };
        let name = self.funcs[*f as usize].name.as_str();
        let Some(short) = name.strip_prefix("dx.op.") else { return false };
        let code = args.first().and_then(|&c| self.int_k(c)).map(|(_, k)| k);
        match code {
            Some(139) if short.starts_with("rawBufferLoad") => args.get(1).is_some_and(|&h| self.is_readonly_srv(h)),
            Some(68) if short.starts_with("bufferLoad") => args.get(1).is_some_and(|&h| self.is_readonly_srv(h)),
            Some(66) if short.starts_with("textureLoad") => args.get(1).is_some_and(|&h| self.is_readonly_srv(h)),
            Some(59) if short.starts_with("cbufferLoadLegacy") => true,
            _ => false,
        }
    }

    /// Whether `id` may be made again anywhere its operands are: pure arithmetic, a read
    /// of a view the program cannot change, a component of one, or a handle.
    fn sink_remat(&self, id: u32) -> bool {
        match &self.insts[id as usize].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => {
                let name = self.funcs[*f as usize].name.as_str();
                self.sinkable_read(id)
                    || matches!(name, "dx.op.createHandleFromHeap" | "dx.op.createHandleFromBinding" | "dx.op.annotateHandle")
            }
            _ => false,
        }
    }

    /// See the module notes. Returns how many values were made again (per block).
    pub(super) fn sink_loads_into_loops(&mut self) -> usize {
        let mut made = 0;
        let mut tried: Vec<usize> = Vec::new();
        // One loop at a time, the largest first; the analysis is made afresh after each.
        loop {
            let (_, _, hdr_loops, _, _) = self.natural_loops();
            let Some(h) = (0..hdr_loops.len())
                .filter(|h| !hdr_loops[*h].is_empty() && !tried.contains(h))
                .max_by_key(|&h| hdr_loops[h].len())
            else {
                break;
            };
            tried.push(h);
            made += self.sink_into_loop(h);
        }
        made
    }

    fn sink_into_loop(&mut self, h: usize) -> usize {
        let n = self.blocks.len();
        let (_, _, hdr_loops, order, _) = self.natural_loops();
        let members = &hdr_loops[h];
        let in_loop = |b: usize| members.binary_search(&b).is_ok();
        let mut enclosing: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (hdr, ms) in hdr_loops.iter().enumerate() {
            for &m in ms {
                enclosing[m].push(hdr);
            }
        }
        let n_insts = self.insts.len();
        let mut placed = vec![usize::MAX; n_insts];
        let mut rank = vec![usize::MAX; n_insts];
        let mut r = 0;
        for &b in &order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                placed[id as usize] = b;
                rank[id as usize] = r;
                r += 1;
            }
        }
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
        // A use inside the loop a copy may serve: not a phi or a branch condition, at most
        // [`MAX_DEPTH`] loops deeper than the header.
        let depth_ok = |b: usize| enclosing[b].iter().filter(|x| !enclosing[h].contains(x)).count() < MAX_DEPTH;
        let outside = |id: u32| placed[id as usize] != usize::MAX && !in_loop(placed[id as usize]);
        // The set made again: values outside the loop whose every use is in the loop or by
        // another member (greatest fixpoint), with at least one use in the loop.
        let mut set: Vec<bool> = (0..n_insts as u32).map(|id| outside(id) && self.sink_remat(id) && !uses[id as usize].is_empty()).collect();
        loop {
            let mut changed = false;
            for id in 0..n_insts {
                if !set[id] {
                    continue;
                }
                let ok = uses[id].iter().all(|&(b, w)| match w {
                    None => false,
                    Some(u) => set[u as usize] || (in_loop(b) && depth_ok(b)),
                });
                // leaves: constants or values read in the loop by something that stays
                let leaves_ok = {
                    let mut ok = true;
                    for_each_operand(&self.insts[id].op, |v| {
                        if let V::Inst(l) = v
                            && !set[l as usize]
                        {
                            ok &= !outside(l) || uses[l as usize].iter().any(|&(b, w)| in_loop(b) && w.is_none_or(|w| !set[w as usize]));
                        }
                    });
                    ok
                };
                if !ok || !leaves_ok {
                    set[id] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // Only values the loop reads (directly or through members) are worth a copy.
        let roots: Vec<u32> = (0..n_insts as u32).filter(|&id| set[id as usize] && uses[id as usize].iter().any(|&(b, _)| in_loop(b))).collect();
        if roots.is_empty() {
            return 0;
        }
        // Per block of the loop: the members its instructions read, with what they read.
        let mut per_block: Vec<(usize, Vec<u32>)> = Vec::new();
        for &v in &roots {
            for &(b, _) in &uses[v as usize] {
                if !in_loop(b) {
                    continue;
                }
                match per_block.iter_mut().find(|p| p.0 == b) {
                    Some(p) => {
                        if !p.1.contains(&v) {
                            p.1.push(v)
                        }
                    }
                    None => per_block.push((b, vec![v])),
                }
            }
        }
        let mut made = 0;
        for (ub, wanted) in per_block {
            // the members needed here, in program order
            let mut need: Vec<u32> = Vec::new();
            let mut stack = wanted.clone();
            while let Some(v) = stack.pop() {
                if need.contains(&v) {
                    continue;
                }
                need.push(v);
                for_each_operand(&self.insts[v as usize].op, |o| {
                    if let V::Inst(o) = o
                        && set[o as usize]
                    {
                        stack.push(o);
                    }
                });
            }
            if need.len() > MAX_TREE {
                continue;
            }
            need.sort_by_key(|&v| rank[v as usize]);
            let body = &self.blocks[ub].body;
            let Some(at) = body.iter().position(|&id| {
                let mut reads = false;
                for_each_operand(&self.insts[id as usize].op, |v| reads |= matches!(v, V::Inst(u) if wanted.contains(&u)));
                reads
            }) else {
                continue;
            };
            let mut remap: Vec<(u32, u32)> = Vec::with_capacity(need.len());
            for (j, &v) in need.iter().enumerate() {
                let id = self.insts.len() as u32;
                let mut op = self.insts[v as usize].op.clone();
                map_operands(&mut op, |x| match x {
                    V::Inst(u) => remap.iter().find(|r| r.0 == u).map_or(x, |r| V::Inst(r.1)),
                    _ => x,
                });
                self.insts.push(Inst { ty: self.insts[v as usize].ty, op });
                self.blocks[ub].body.insert(at + j, id);
                remap.push((v, id));
            }
            let f = |x: V| match x {
                V::Inst(u) => remap.iter().find(|r| r.0 == u).map_or(x, |r| V::Inst(r.1)),
                _ => x,
            };
            for k in at + need.len()..self.blocks[ub].body.len() {
                let id = self.blocks[ub].body[k];
                map_operands(&mut self.insts[id as usize].op, f);
            }
            made += need.len();
        }
        made
    }
}

/// What [`Module::loop_sink`] did in this process (for the offline check tool).
pub(crate) static SUNK: [std::sync::atomic::AtomicUsize; 3] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 3];

impl Module {
    /// Interpreter runs of `main` for the check: (effects, finished) per seed and width.
    fn sink_check_runs(&self) -> Vec<(Vec<(u64, Vec<u64>)>, bool)> {
        let mut out = Vec::new();
        for narrow in [u64::MAX, 0xff, 1] {
            for seed in 0..16 {
                let r = super::super::interp::run_narrow(self, seed, 200_000, narrow);
                out.push((r.effects, r.finished));
            }
        }
        out
    }

    /// [`sink_loads_into_loops`](Self::sink_loads_into_loops) on a compute program, with
    /// the interpreter check when `LARP_OPT_LOOP_SINK_CHECK` is set: any run that differs
    /// or does not finish keeps the original code.
    pub(super) fn loop_sink(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        let saved = crate::emit::loop_sink_check().then(|| (self.insts.clone(), self.blocks.clone()));
        let made = self.sink_loads_into_loops();
        if made == 0 {
            return;
        }
        self.drop_dead_insts();
        let Some((insts, blocks)) = saved else {
            SUNK[0].fetch_add(made, Relaxed);
            return;
        };
        let after = self.sink_check_runs();
        let new_insts = std::mem::replace(&mut self.insts, insts);
        let new_blocks = std::mem::replace(&mut self.blocks, blocks);
        let before = self.sink_check_runs();
        let same = after == before && after.iter().all(|r| r.1);
        if same {
            self.insts = new_insts;
            self.blocks = new_blocks;
            SUNK[0].fetch_add(made, Relaxed);
            SUNK[1].fetch_add(after.len(), Relaxed);
        } else {
            SUNK[2].fetch_add(1, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Bin, Module, Op, Term, TypeDef, V, pred};

    /// entry: handle, a load of an SRV (and one of a UAV) at base+16; loop: i from 0 while
    /// i < n, acc += load components; exit: store acc. Returns the module and the ids of
    /// the SRV load, the UAV load and the loop body block.
    fn looped() -> (Module, u32, u32, usize) {
        let mut m = Module::default();
        let i1t = m.ty(TypeDef::Int(1));
        let i8t = m.ty(TypeDef::Int(8));
        let i32t = m.ty(TypeDef::Int(32));
        let voidt = m.ty(TypeDef::Void);
        let i8ptr = m.ty(TypeDef::Ptr(i8t, 0));
        let handle_ty = m.ty(TypeDef::Struct(Some("dx.types.Handle".into()), vec![i8ptr]));
        let resret = m.ty(TypeDef::Struct(Some("dx.types.ResRet.i32".into()), vec![i32t, i32t, i32t, i32t, i32t]));
        let props_ty = m.ty(TypeDef::Struct(Some("dx.types.ResourceProperties".into()), vec![i32t, i32t]));
        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let heap_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, i32t, i1t, i1t]));
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, handle_ty, props_ty]));
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let raw_ty = m.ty(TypeDef::Func(resret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]));
        let raw = m.function("dx.op.rawBufferLoad.i32", raw_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![i32t, i32t]));
        let sink = m.function("dx.op.testSink.i32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);
        let entry = m.new_block();
        let head = m.new_block();
        let body = m.new_block();
        let exit = m.new_block();
        let (k0, k1, k4, k16, k93) = (m.i32(0), m.i32(1), m.i32(4), m.i32(16), m.i32(93));
        let (k139, k216, k218, k11, kuav) = (m.i32(139), m.i32(216), m.i32(218), m.i32(11), m.i32(0x100b));
        let kf = m.bool(false);
        let mask = m.i8(15);
        let undef = m.undef(i32t);
        let x = m.call(entry, tid, vec![k93, k0]);
        let k7 = m.i32(7);
        let n = m.bin(entry, Bin::And, x, k7);
        let base = m.bin(entry, Bin::Shl, x, k4);
        let h = m.call(entry, heap, vec![k218, k0, kf, kf]);
        let srv_props = m.aggregate(props_ty, &[k11, k0]);
        let uav_props = m.aggregate(props_ty, &[kuav, k0]);
        let srv = m.call(entry, ann, vec![k216, h, srv_props]);
        let uav = m.call(entry, ann, vec![k216, h, uav_props]);
        let addr = m.bin(entry, Bin::Add, base, k16);
        let ls = m.call(entry, raw, vec![k139, srv, addr, undef, mask, k4]);
        let ls0 = m.extract(entry, ls, 0);
        let ls1 = m.extract(entry, ls, 1);
        let k32 = m.i32(32);
        let addr_u = m.bin(entry, Bin::Add, base, k32);
        let lu = m.call(entry, raw, vec![k139, uav, addr_u, undef, mask, k4]);
        let lu0 = m.extract(entry, lu, 0);
        m.terminate(entry, Term::Br(head));
        let i = m.phi(head, i32t);
        let acc = m.phi(head, i32t);
        let more = m.cmp(head, pred::IULT, i, n);
        m.terminate(head, Term::CondBr(more, body, exit));
        // the loop reads `srv` and `base` itself, so they are live through it anyway
        let other = m.call(body, raw, vec![k139, srv, base, undef, mask, k4]);
        let other0 = m.extract(body, other, 0);
        let a1 = m.bin(body, Bin::Add, acc, ls0);
        let a2 = m.bin(body, Bin::Xor, a1, ls1);
        let a3 = m.bin(body, Bin::Add, a2, lu0);
        let a4 = m.bin(body, Bin::Add, a3, other0);
        let i2 = m.bin(body, Bin::Add, i, k1);
        m.terminate(body, Term::Br(head));
        m.set_phi(i, vec![(k0, entry), (i2, body)]);
        m.set_phi(acc, vec![(k0, entry), (a4, body)]);
        m.call(exit, sink, vec![acc, i]);
        m.terminate(exit, Term::Ret);
        let (V::Inst(ls), V::Inst(lu)) = (ls, lu) else { unreachable!() };
        (m, ls, lu, body)
    }

    #[test]
    fn srv_components_are_loaded_again_in_the_loop_and_the_runs_agree() {
        let (mut m, ls, lu, body) = looped();
        let before: Vec<_> = (0..32).map(|s| super::super::super::interp::run(&m, s, 10_000)).collect();
        assert_eq!(m.sink_loads_into_loops(), 4, "the SRV load, its address and both components; not the UAV's");
        m.drop_dead_insts();
        let after: Vec<_> = (0..32).map(|s| super::super::super::interp::run(&m, s, 10_000)).collect();
        for (a, b) in before.iter().zip(&after) {
            assert!(a.finished && b.finished);
            assert_eq!(a.effects, b.effects);
        }
        // the SRV load (with its address) is now in the loop body, the UAV load is not
        let in_body = |id: u32, m: &Module| m.blocks[body].body.iter().any(|&b| {
            matches!(&m.insts[b as usize].op, Op::Call(_, a) if a == match &m.insts[id as usize].op { Op::Call(_, a) => a, _ => unreachable!() })
        });
        assert!(!m.blocks[0].body.contains(&ls), "the SRV load left the entry block");
        assert!(m.blocks[0].body.contains(&lu), "the UAV load stays");
        assert!(!in_body(lu, &m));
        let loads_in_body = m.blocks[body]
            .body
            .iter()
            .filter(|&&b| matches!(&m.insts[b as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad")))
            .count();
        assert_eq!(loads_in_body, 2);
    }
}
