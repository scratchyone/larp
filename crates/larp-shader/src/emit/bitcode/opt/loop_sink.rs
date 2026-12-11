//! [`LOOP_SINK`](crate::emit::loop_sink): register pressure of compute programs whose
//! loops read values loaded before the loop.
//!
//! A value a read-only load gives before a loop and the loop uses on its trips stays in a
//! register for the whole loop. On NVIDIA that is where hot compute programs lose
//! occupancy (HOME-3182: 1868 keeps about 123 registers live into its main loop; 31 of
//! its DXIL live-ins are components of loads from read-only views made before it).
//!
//! `sink_loads_into_loops` makes such a load again in each block of the loop that uses
//! one of its components, before the first use there, and those uses read the copy:
//! - the load reads a read-only view (`rawBufferLoad`/`bufferLoad`/`textureLoad` of an
//!   `annotateHandle` whose properties are not a UAV's, or `cbufferLoadLegacy`), so the
//!   copy reads what the original read: the same op on the same operands;
//! - every use outside the component's block is in a loop the block is not in,
//!   at most [`MAX_DEPTH`] loops deeper (a copy in an inner loop runs on its trips), at
//!   most [`MAX_BLOCKS`] blocks, and no use is a phi or a branch condition;
//! - every operand of the load is a constant or a value that loop reads anyway, so the
//!   copy makes nothing live through the loop that was not already.
//!
//! The component then dies where it was made instead of living through the loop. Values
//! are bit-identical by construction (a read of a view nothing in the dispatch may
//! write); `LARP_OPT_LOOP_SINK_CHECK` also runs the CPU interpreter on the program
//! before and after and keeps the original on any difference.

use super::super::{Inst, Module, Op, Term, V, for_each_operand};
use super::map_operands;

/// Most blocks one component is loaded again in.
const MAX_BLOCKS: usize = 4;
/// Most loops deeper than its block a component is loaded again in.
const MAX_DEPTH: usize = 2;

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

    /// See the module notes. Returns how many components were made again.
    pub(super) fn sink_loads_into_loops(&mut self) -> usize {
        let n = self.blocks.len();
        if n <= 1 {
            return 0;
        }
        let (_, _, hdr_loops, order, _) = self.natural_loops();
        let mut enclosing: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (hdr, members) in hdr_loops.iter().enumerate() {
            for &m in members {
                enclosing[m].push(hdr);
            }
        }
        let n_insts = self.insts.len();
        let mut placed = vec![usize::MAX; n_insts];
        for &b in &order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                placed[id as usize] = b;
            }
        }
        // Use sites: (block, user, or None for a phi incoming or a branch condition).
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
        // The outermost loop `ub` is in and `d` is not (the copy runs on every trip of
        // the innermost one, so at most [`MAX_DEPTH`] loops deeper).
        let deeper = |d: usize, ub: usize| -> Option<usize> {
            let extra: Vec<usize> = enclosing[ub].iter().copied().filter(|h| !enclosing[d].contains(h)).collect();
            if extra.is_empty() || extra.len() > MAX_DEPTH {
                return None;
            }
            extra.into_iter().max_by_key(|&h| hdr_loops[h].len())
        };
        // (load, block) -> components to make again there.
        let mut plans: Vec<(u32, usize, Vec<(u32, u32)>, Vec<u32>)> = Vec::new();
        for &d in &order {
            for &e in &self.blocks[d].body {
                let Op::Extract(V::Inst(x), k) = self.insts[e as usize].op else { continue };
                if placed[x as usize] != d || !self.sinkable_read(x) {
                    continue;
                }
                let mut blocks: Vec<(usize, usize)> = Vec::new();
                let mut ok = true;
                for &(ub, user) in &uses[e as usize] {
                    if user.is_none() {
                        ok = false;
                        break;
                    }
                    if ub == d {
                        continue;
                    }
                    let Some(h) = deeper(d, ub) else {
                        ok = false;
                        break;
                    };
                    if !blocks.iter().any(|&(b, _)| b == ub) {
                        blocks.push((ub, h));
                    }
                }
                if !ok || blocks.is_empty() || blocks.len() > MAX_BLOCKS {
                    continue;
                }
                // The load's operands are read in each loop anyway, or are one cheap op over
                // such values (an address: a base plus an offset) that only this load reads,
                // made again with it.
                let Op::Call(_, args) = &self.insts[x as usize].op else { continue };
                let live_through = |o: u32, h: usize, but: u32| -> bool {
                    uses[o as usize].iter().any(|&(b, w)| hdr_loops[h].binary_search(&b).is_ok() && w != Some(but))
                };
                let mut chain: Vec<u32> = Vec::new();
                let mut fits = true;
                for a in args {
                    let V::Inst(o) = *a else { continue };
                    if blocks.iter().all(|&(_, h)| live_through(o, h, x)) {
                        continue;
                    }
                    let cheap = matches!(self.insts[o as usize].op, Op::Bin(..) | Op::Cast(..))
                        && uses[o as usize].iter().all(|&(_, w)| w == Some(x))
                        && placed[o as usize] != usize::MAX;
                    let mut leaves_ok = cheap;
                    if cheap {
                        for_each_operand(&self.insts[o as usize].op, |l| {
                            if let V::Inst(l) = l {
                                leaves_ok &= blocks.iter().all(|&(_, h)| live_through(l, h, o));
                            }
                        });
                    }
                    if !leaves_ok {
                        fits = false;
                        break;
                    }
                    chain.push(o);
                }
                if !fits {
                    continue;
                }
                for &(ub, _) in &blocks {
                    match plans.iter_mut().find(|p| p.0 == x && p.1 == ub) {
                        Some(p) => p.2.push((e, k)),
                        None => plans.push((x, ub, vec![(e, k)], chain.clone())),
                    }
                }
            }
        }
        let mut made = 0;
        for (x, ub, comps, chain) in plans {
            let body = &self.blocks[ub].body;
            let Some(at) = body.iter().position(|&id| {
                let mut reads = false;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    reads |= comps.iter().any(|&(e, _)| v == V::Inst(e));
                });
                reads
            }) else {
                continue;
            };
            let mut new_ids = Vec::new();
            let mut remap: Vec<(u32, u32)> = Vec::new();
            for &o in &chain {
                let id = self.insts.len() as u32;
                self.insts.push(Inst { ty: self.insts[o as usize].ty, op: self.insts[o as usize].op.clone() });
                new_ids.push(id);
                remap.push((o, id));
            }
            let load = self.insts.len() as u32;
            let mut op = self.insts[x as usize].op.clone();
            map_operands(&mut op, |v| match v {
                V::Inst(u) => remap.iter().find(|r| r.0 == u).map_or(v, |r| V::Inst(r.1)),
                _ => v,
            });
            self.insts.push(Inst { ty: self.insts[x as usize].ty, op });
            let mut swap: Vec<(u32, u32)> = Vec::with_capacity(comps.len());
            new_ids.push(load);
            for &(e, k) in &comps {
                let id = self.insts.len() as u32;
                self.insts.push(Inst { ty: self.insts[e as usize].ty, op: Op::Extract(V::Inst(load), k) });
                new_ids.push(id);
                swap.push((e, id));
            }
            let len = new_ids.len();
            for (j, id) in new_ids.into_iter().enumerate() {
                self.blocks[ub].body.insert(at + j, id);
            }
            let f = |v: V| match v {
                V::Inst(u) => swap.iter().find(|s| s.0 == u).map_or(v, |s| V::Inst(s.1)),
                _ => v,
            };
            for k in at + len..self.blocks[ub].body.len() {
                let id = self.blocks[ub].body[k];
                map_operands(&mut self.insts[id as usize].op, f);
            }
            made += comps.len();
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
        let lu = m.call(entry, raw, vec![k139, uav, addr, undef, mask, k4]);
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
        assert_eq!(m.sink_loads_into_loops(), 2, "both SRV components, not the UAV's");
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
