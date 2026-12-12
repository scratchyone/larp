//! Count live SSA results, not physical registers. Each live result (including
//! aggregates, predicates and addresses) is one token; constants cost nothing.
//! The four-way estimate assumes no sharing between logical lanes.

use super::{
    Bin, Cast, HashMap, HashSet, Module, Op, Term, TypeDef, V, for_each_operand, map_operands,
    successors,
};

const THREADS: u32 = 128;
const COPIES: usize = 4;
const MIN_SAVING: usize = 4 * COPIES;
/// Leave room for twelve groups in 100 KiB, even at one warp per group.
const LDS_BUDGET: u32 = 8192 / 4;

#[derive(Default)]
struct Pressure {
    peak: HashSet<u32>,
    barrier: HashSet<u32>,
}

impl Pressure {
    fn coarsened(&self) -> usize {
        self.peak.len() * COPIES
    }
}

fn add(live: &mut HashSet<u32>, v: V) {
    if let V::Inst(i) = v {
        live.insert(i);
    }
}

impl Module {
    fn mesh_pressure(&self) -> Pressure {
        let n = self.blocks.len();
        let mut out = vec![HashSet::new(); n];
        let mut preds = vec![Vec::new(); n];
        for (b, block) in self.blocks.iter().enumerate() {
            for &s in successors(block.term).iter() {
                preds[s].push(b);
            }
            if let Some(Term::CondBr(v, _, _)) = block.term {
                add(&mut out[b], v);
            }
            for &i in &block.phis {
                if let Op::Phi(args) = &self.insts[i as usize].op {
                    for &(v, p) in args {
                        add(&mut out[p], v);
                    }
                }
            }
        }
        let mut pressure = Pressure::default();
        let mut work: Vec<_> = (0..n).collect();
        let mut queued = vec![true; n];
        while let Some(b) = work.pop() {
            queued[b] = false;
            let mut live = out[b].clone();
            let block = &self.blocks[b];
            if live.len() > pressure.peak.len() {
                pressure.peak.clone_from(&live);
            }
            for &i in block.body.iter().rev() {
                live.remove(&i);
                let op = &self.insts[i as usize].op;
                for_each_operand(op, |v| add(&mut live, v));
                if live.len() > pressure.peak.len() {
                    pressure.peak.clone_from(&live);
                }
                if let Op::Call(f, _) = op
                    && self.funcs[*f as usize].name == "dx.op.barrier"
                    && live.len() > pressure.barrier.len()
                {
                    pressure.barrier.clone_from(&live);
                }
            }
            for i in &block.phis {
                live.remove(i);
            }
            for &p in &preds[b] {
                let old = out[p].len();
                out[p].extend(&live);
                if old != out[p].len() && !queued[p] {
                    queued[p] = true;
                    work.push(p);
                }
            }
        }
        pressure
    }

    /// One distinct word per (SSA definition, logical thread). Even on a
    /// backedge the last dynamic definition reaching a non-phi use is the
    /// last writer of that word. No other lane reads it; no new sync needed.
    pub(crate) fn stage_mesh_values(&mut self, lds: &mut u32) {
        let slots = LDS_BUDGET.saturating_sub(*lds) / THREADS;
        if slots < 4 || !self.has_barriers() {
            return;
        }
        let before = self.mesh_pressure();
        let mut candidates: Vec<_> = before.barrier.iter().copied().collect();
        let mut uses = vec![0u32; self.insts.len()];
        let mut count = |v| {
            if let V::Inst(i) = v {
                uses[i as usize] += 1;
            }
        };
        let mut lane = None;
        for (b, block) in self.blocks.iter().enumerate() {
            for &i in block.phis.iter().chain(&block.body) {
                let op = &self.insts[i as usize].op;
                if b == 0
                    && lane.is_none()
                    && let Op::Call(f, _) = op
                    && self.funcs[*f as usize].name == "dx.op.flattenedThreadIdInGroup.i32"
                {
                    lane = Some(V::Inst(i));
                }
                for_each_operand(op, |v| {
                    count(v);
                    if matches!(op, Op::Phi(_)) {
                        count(v);
                    }
                });
            }
        }
        let Some(lane) = lane else { return };
        for &i in &self.blocks[0].body {
            if V::Inst(i) == lane {
                break;
            }
            uses[i as usize] = 2;
        }
        candidates.retain(|&i| {
            let inst = &self.insts[i as usize];
            uses[i as usize] == 1
                && matches!(
                    self.types[inst.ty.0 as usize],
                    TypeDef::Int(32) | TypeDef::Float
                )
                && !matches!(inst.op, Op::Phi(_) | Op::Cast(Cast::Bitcast, _))
                && V::Inst(i) != lane
        });
        candidates.sort_unstable();
        candidates.truncate(slots as usize);
        if candidates.len() < 4 {
            return;
        }
        let original = self.blocks.clone();
        let old_len = self.insts.len();
        let old_types = self.types.len();
        let old_consts = self.consts.len();
        let mut saved = Vec::new();
        let words = THREADS * candidates.len() as u32;
        let int = self.int(32);
        let arr = self.array(words, int);
        let scratch = self.global("ms_stage", arr, 3);
        let offsets: HashMap<_, _> = candidates
            .iter()
            .enumerate()
            .map(|(k, &i)| (V::Inst(i), self.i32(k as u32 * THREADS)))
            .collect();
        let mut delayed = HashMap::new();
        for block in &original {
            for &i in &block.body {
                if let Op::Cast(_, v) = self.insts[i as usize].op
                    && !offsets.contains_key(&V::Inst(i))
                    && offsets.contains_key(&v)
                    && uses[i as usize] == 1
                    && matches!(
                        self.types[self.insts[i as usize].ty.0 as usize],
                        TypeDef::Int(32) | TypeDef::Float
                    )
                {
                    delayed.insert(V::Inst(i), v);
                }
            }
        }
        let address = |m: &mut Module, b, offset| {
            let idx = m.bin(b, Bin::Add, lane, offset);
            m.element(b, scratch, idx)
        };
        for (b, block) in original.iter().enumerate() {
            self.blocks[b].body.clear();
            for &i in &block.body {
                if delayed.contains_key(&V::Inst(i)) {
                    continue;
                }
                let mut loads = Vec::new();
                for_each_operand(&self.insts[i as usize].op, |v| {
                    let base = delayed.get(&v).copied().unwrap_or(v);
                    if let Some(&offset) = offsets.get(&base) {
                        loads.push((v, base, offset));
                    }
                });
                if !loads.is_empty() {
                    saved.push((i, self.insts[i as usize].op.clone()));
                }
                for (v, base, offset) in loads {
                    let ptr = address(self, b, offset);
                    let mut x = self.load(b, ptr);
                    let ty = self.type_of(base);
                    if ty != int {
                        x = self.cast(b, Cast::Bitcast, x, ty);
                    }
                    if let V::Inst(c) = v
                        && v != base
                        && let Op::Cast(op, _) = self.insts[c as usize].op
                    {
                        x = self.cast(b, op, x, self.type_of(v));
                    }
                    map_operands(
                        &mut self.insts[i as usize].op,
                        |a| if a == v { x } else { a },
                    );
                }
                self.blocks[b].body.push(i);
                let v = V::Inst(i);
                if let Some(&offset) = offsets.get(&v) {
                    let ptr = address(self, b, offset);
                    let bits = if self.type_of(v) == int {
                        v
                    } else {
                        self.cast(b, Cast::Bitcast, v, int)
                    };
                    self.store(b, ptr, bits);
                }
            }
        }
        if self.mesh_pressure().coarsened() + MIN_SAVING <= before.coarsened() {
            *lds += words;
        } else {
            self.blocks = original;
            self.insts.truncate(old_len);
            self.globals.pop();
            for t in self.types.drain(old_types..) {
                self.type_ids.remove(&t);
            }
            for c in self.consts.drain(old_consts..) {
                self.const_ids.remove(&c);
            }
            for (i, op) in saved {
                self.insts[i as usize].op = op;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, interp, pred};
    use crate::emit::container::SigElement;
    use crate::emit::shader::{Mesh, Shader};
    use crate::emit::validator::Validator;

    fn fixture() -> Shader {
        let mut s = Shader::new(false);
        s.threads = Some([128, 1, 1]);
        s.mesh = Some(Mesh {
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
        });
        s.lds_dwords = 128;
        let b = s.entry;
        let void = s.t.void;
        let n = s.m.i32(128);
        let z = s.m.i32(0);
        let mode = s.m.i32(9);
        s.op(b, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[n, n]);
        let lane = s.op(
            b,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            s.t.i32,
            96,
            &[],
        );
        s.op(
            b,
            "emitIndices",
            Attr::NoUnwind,
            void,
            169,
            &[lane, z, z, z],
        );
        let lds = s.lds();
        let ptr = s.m.element(b, lds, lane);
        s.m.store(b, ptr, lane);
        s.op(b, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
        let mut attrs = Vec::new();
        for k in 1..=16 {
            let mask = s.m.i32(k);
            let neighbor = s.m.bin(b, Bin::Xor, lane, mask);
            let p = s.m.element(b, lds, neighbor);
            let x = s.m.load(b, p);
            attrs.push(s.m.cast(b, Cast::UiToFp, x, s.t.f32));
        }
        s.op(b, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
        s.m.store(b, ptr, z);
        let export = s.m.new_block();
        let exit = s.m.new_block();
        let enabled = s.m.cmp(b, pred::NE, lane, z);
        s.m.terminate(b, Term::CondBr(enabled, export, exit));
        for row in 0u32..4 {
            s.outputs.push(SigElement {
                name: if row == 0 { "SV_Position" } else { "TEXCOORD" }.into(),
                index: row.saturating_sub(1),
                kind: if row == 0 { 3 } else { 0 },
                comp: 9,
                interp: if row == 0 { 4 } else { 2 },
                row: Some(row),
                col: 0,
                cols: 4,
                usage: 15,
                half: false,
            });
            let id = s.m.i32(row);
            for col in 0..4 {
                let c = s.m.i8(col);
                let x = attrs[row as usize * 4 + col as usize];
                s.op(
                    export,
                    "storeVertexOutput.f32",
                    Attr::NoUnwind,
                    void,
                    171,
                    &[id, z, c, x, lane],
                );
            }
        }
        s.m.terminate(export, Term::Br(exit));
        s.m.terminate(exit, Term::Ret);
        s
    }

    fn optimized() -> Shader {
        let mut s = fixture();
        s.m.is_compute = true;
        s.m.is_mesh_or_pixel = true;
        s.m.preserve_fp_contraction = true;
        s.m.optimise(super::super::MODULE);
        s
    }

    #[test]
    fn stage_across_mesh_barrier() {
        let mut s = optimized();
        let before = s.m.mesh_pressure();
        let baseline: Vec<_> = (0..64)
            .map(|seed| interp::run_narrow(&s.m, seed, 100, 127))
            .collect();
        s.m.stage_mesh_values(&mut s.lds_dwords);
        let after = s.m.mesh_pressure();
        assert_eq!((before.coarsened(), after.coarsened()), (72, 16));
        assert_eq!((before.barrier.len(), after.barrier.len()), (18, 3));
        assert_eq!(s.lds_dwords, LDS_BUDGET);
        for (seed, old) in baseline.iter().enumerate() {
            let mut new = interp::run_narrow(&s.m, seed as u64, 100, 127);
            assert!(old.finished && new.finished);
            let scratch = (2 << 40)..(2 << 40) + 15 * 128;
            new.effects
                .retain(|(op, args)| *op != 1 || !scratch.contains(&args[0]));
            let (tag, mem) = new.effects.last_mut().unwrap();
            assert_eq!(*tag, u64::MAX);
            assert_eq!(
                mem.chunks_exact(3)
                    .filter(|x| scratch.contains(&x[1]))
                    .count(),
                15
            );
            *mem = mem
                .chunks_exact(3)
                .filter(|x| !scratch.contains(&x[1]))
                .flatten()
                .copied()
                .collect();
            assert_eq!(old.effects, new.effects);
        }
    }

    #[test]
    fn mesh_container_reports_real_scratch_size() {
        let mut dxil = fixture().finish();
        let c = crate::Container::parse(&dxil).unwrap();
        let psv = c.part(crate::FourCC::PSV0).unwrap();
        let bytes = u32::from_le_bytes(psv.data[4..8].try_into().unwrap());
        let on = std::env::var("LARP_MS_REG_PRESSURE").as_deref() == Ok("1");
        assert_eq!(bytes, if on { 8192 } else { 512 });
        if let Ok(mut validator) = Validator::load(Validator::default_path().as_deref()) {
            validator.validate(&mut dxil).unwrap();
        }
        if let Ok(path) = std::env::var("LARP_MS_DXV_OUT") {
            std::fs::write(path, dxil).unwrap();
        }
    }

    #[test]
    fn loop_carries_only_the_backedge_phi_input() {
        let mut s = Shader::new(false);
        let header = s.m.new_block();
        let latch = s.m.new_block();
        let exit = s.m.new_block();
        let lane = s.op(
            0,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            s.t.i32,
            96,
            &[],
        );
        let one = s.m.i32(1);
        let first = s.op(0, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[one]);
        s.m.terminate(0, Term::Br(header));
        let phi = s.m.phi(header, s.t.i32);
        let mask = s.m.i32(31);
        s.m.bin(header, Bin::And, lane, mask);
        let next = s.m.bin(header, Bin::Add, phi, one);
        s.m.terminate(header, Term::Br(latch));
        let mode = s.m.i32(9);
        s.op(latch, "barrier", Attr::NoDuplicate, s.t.void, 80, &[mode]);
        let limit = s.m.i32(128);
        let cond = s.m.cmp(latch, pred::ULT, next, limit);
        s.m.terminate(latch, Term::CondBr(cond, header, exit));
        s.m.set_phi(phi, vec![(first, 0), (next, latch)]);
        s.m.terminate(exit, Term::Ret);
        let p = s.m.mesh_pressure();
        let live: HashSet<_> = p.barrier.into_iter().map(V::Inst).collect();
        assert_eq!(live, HashSet::from([lane, next]));
    }

    #[test]
    fn unchanged_peak_discards_scratch_and_rewrites() {
        let mut s = optimized();
        let exit = 2;
        let lds = s.lds();
        let mut values = Vec::new();
        for k in 0..24 {
            let index = s.m.i32(k);
            let p = s.m.element(exit, lds, index);
            values.push(s.m.load(exit, p));
        }
        for (k, x) in values.into_iter().enumerate() {
            let index = s.m.i32(24 + k as u32);
            let p = s.m.element(exit, lds, index);
            s.m.store(exit, p, x);
        }
        let original = format!("{:?}{:?}", s.m.blocks, s.m.insts);
        s.m.stage_mesh_values(&mut s.lds_dwords);
        assert_eq!(s.lds_dwords, 128);
        assert_eq!(s.m.globals.len(), 1);
        assert_eq!(original, format!("{:?}{:?}", s.m.blocks, s.m.insts));
    }

    #[test]
    fn no_scratch_without_headroom() {
        let mut s = optimized();
        let mut words = LDS_BUDGET;
        s.m.stage_mesh_values(&mut words);
        assert_eq!(words, LDS_BUDGET);
        assert_eq!(s.m.globals.len(), 1);
    }
}
