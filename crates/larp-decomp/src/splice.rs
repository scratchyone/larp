//! An [`Env`] that emits machine-model ops (inputs, memory, descriptors, exports, and
//! [`Op::Machine`] instructions the lift kept 1:1) with **the reference's own lowering of
//! that instruction**, re-rooted on the candidate's values.
//!
//! Today's lowering records, before the clean-up, which DXIL value it gave each machine
//! SSA value and which machine instruction each DXIL instruction was made for (bridge:
//! `reference_values`, `reference_origins`). For a DIR instruction:
//! - with a result: the reference's DXIL for the machine value(s) the lift tied to it
//!   (correspondence map) is copied with its backward slice;
//! - without one (a store, an export, a barrier): the reference's calls with side effects
//!   made for the same machine instruction (its [`Origin`](crate::ir::Origin)) are copied,
//!   in order, with their slices.
//!
//! A slice stops at any reference value that is the DXIL of a machine value the DIR has
//! already computed: there the candidate's own value goes in (bit-reinterpreted to the
//! reference's i32 / lane-bit form). Entry-block values (inputs, user data, handles made up
//! front) are copied as they are. Copying refuses phis, memory writes inside a slice and
//! slices past [`MAX_SLICE`] instructions; the shader then falls back.
//!
//! Exact by construction where it applies: the instructions are the reference's, on
//! operands that equal the reference's operands whenever the DIR values equal the machine
//! values they stand for (T4 checks that correspondence).

use std::collections::HashMap;

use larp_shader::emit::decomp_bridge::{InstDef, OpDef, RefLoop, Snapshot, TermDef, TyDef, Val};

use crate::emit_dxil::{EmitError, Emitter, Env, Result};
use crate::ir::{Function, Inst, Op, Scalar, V};

/// The most reference instructions one DIR instruction may copy.
pub const MAX_SLICE: usize = 20_000;
/// The deepest operand chain one copy follows (the copy recurses: bounded stack use).
pub const MAX_DEPTH: usize = 1_500;
/// The most reference instructions one shader may copy in all (bounded translate time).
pub const MAX_COPIED: usize = 2_000_000;

pub struct SpliceEnv {
    snap: Snapshot,
    in_entry: Vec<bool>,
    origins: Vec<(u32, u32)>,
    /// Machine SSA value → (reference DXIL value, lane bit?).
    reference: HashMap<u32, (Val, bool)>,
    /// Reference DXIL inst → machine SSA values it holds.
    holds: HashMap<u32, Vec<(u32, bool)>>,
    /// (DIR value, element) → machine SSA value; and back.
    pieces: HashMap<(u32, u8), u32>,
    piece_of: HashMap<u32, (V, u8)>,
    masks: HashMap<u32, u32>,
    mask_of: HashMap<u32, V>,
    /// Entry-block reference inst → its copy in the new body.
    copied: HashMap<u32, Val>,
    /// The machine program's loops as the lowering limited them, and each machine block's
    /// place in the lowering's order.
    pub loops: (Vec<RefLoop>, Vec<u32>),
    /// Reference block of each instruction; for a mesh program, the condition of the gate
    /// the lowering put around a block of output stores (its one predecessor's branch).
    block_of: Vec<u32>,
    gates: HashMap<u32, Val>,
    counts_done: bool,
    /// Reference instructions copied, DIR instructions spliced.
    pub copied_insts: usize,
    pub spliced: usize,
    /// Current recursion depth of [`Self::copy`].
    depth: usize,
}

impl SpliceEnv {
    pub fn new(snap: Snapshot, values: Vec<(u32, Val, bool)>, origins: Vec<(u32, u32)>, f: &Function) -> SpliceEnv {
        let mut in_entry = vec![false; snap.insts.len()];
        if let Some(b) = snap.blocks.first() {
            for &i in &b.body {
                in_entry[i as usize] = true;
            }
        }
        let mut holds: HashMap<u32, Vec<(u32, bool)>> = HashMap::new();
        for &(m, v, bit) in &values {
            if let Val::Inst(i) = v {
                holds.entry(i).or_default().push((m, bit));
            }
        }
        let mut block_of = vec![u32::MAX; snap.insts.len()];
        let mut preds: HashMap<u32, Vec<u32>> = HashMap::new();
        for (k, b) in snap.blocks.iter().enumerate() {
            for &i in b.phis.iter().chain(&b.body) {
                block_of[i as usize] = k as u32;
            }
            match b.term {
                Some(TermDef::Br(t)) => preds.entry(t as u32).or_default().push(k as u32),
                Some(TermDef::CondBr(_, t, f)) => {
                    preds.entry(t as u32).or_default().push(k as u32);
                    preds.entry(f as u32).or_default().push(k as u32);
                }
                _ => {}
            }
        }
        let mesh = snap.funcs.iter().any(|f| f.name.starts_with("dx.op.storeVertexOutput") || f.name.starts_with("dx.op.storePrimitiveOutput"));
        let mut gates = HashMap::new();
        if mesh {
            for (k, ps) in &preds {
                if let [p] = ps[..]
                    && let Some(TermDef::CondBr(c, t, f)) = snap.blocks[p as usize].term
                    && t as u32 == *k
                    && f as u32 != *k
                {
                    gates.insert(*k, c);
                }
            }
        }
        SpliceEnv {
            block_of,
            gates,
            counts_done: false,
            snap,
            in_entry,
            origins,
            reference: values.into_iter().map(|(k, v, b)| (k, (v, b))).collect(),
            holds,
            // (in machine-value order, so where several machine values share a DIR value
            // the same one wins every run)
            pieces: sorted(&f.map.results).chain(sorted(&f.map.values)).map(|(ir, p)| ((p.value.0, p.elem), ir)).collect(),
            piece_of: f.map.values.iter().map(|(&ir, p)| (ir, (p.value, p.elem))).collect(),
            masks: sorted(&f.map.masks).map(|(ir, v)| (v.0, ir)).collect(),
            mask_of: f.map.masks.iter().map(|(&ir, v)| (ir, *v)).collect(),
            copied: HashMap::new(),
            loops: (Vec::new(), Vec::new()),
            copied_insts: 0,
            spliced: 0,
            depth: 0,
        }
    }

    /// The candidate's own value for reference instruction `i`, when `i` holds a machine
    /// value the DIR already computed.
    fn substitute(&self, e: &mut Emitter<'_, '_>, i: u32) -> Result<Option<Val>> {
        let Some(ms) = self.holds.get(&i) else { return Ok(None) };
        let want = self.snap.insts[i as usize].ty;
        for &(m, bit) in ms {
            let found = if bit {
                self.mask_of.get(&m).and_then(|v| e.emitted(*v)).map(|x| x[0])
            } else {
                self.piece_of.get(&m).and_then(|&(v, k)| e.emitted(v).and_then(|x| x.get(usize::from(k)).copied()))
            };
            let Some(mine) = found else { continue };
            let have = e.type_of_val(mine);
            if have == want {
                return Ok(Some(mine));
            }
            // f32 ↔ i32 (the lowering keeps every dword an i32).
            let f32t = e.scalar_ty(Scalar::F32);
            let i32t = e.scalar_ty(Scalar::I32);
            if (have == f32t && want == i32t) || (have == i32t && want == f32t) {
                return Ok(Some(e.cast(11, mine, want)?));
            }
        }
        Ok(None)
    }

    fn copy(&mut self, e: &mut Emitter<'_, '_>, v: Val, budget: &mut usize, local: &mut HashMap<u32, Val>) -> Result<Val> {
        let Val::Inst(i) = v else { return Ok(v) };
        if let Some(&c) = self.copied.get(&i).or(local.get(&i)) {
            return Ok(c);
        }
        if self.in_entry.get(i as usize).copied().unwrap_or(false) {
            return self.copy_entry(e, i);
        }
        if let Some(mine) = self.substitute(e, i)? {
            local.insert(i, mine);
            return Ok(mine);
        }
        if *budget == 0 {
            return Err(EmitError::Env("reference slice too long".into()));
        }
        if self.depth >= MAX_DEPTH {
            return Err(EmitError::Env("reference slice too deep".into()));
        }
        if self.copied_insts >= MAX_COPIED {
            return Err(EmitError::Env("reference slices too large in all".into()));
        }
        *budget -= 1;
        self.depth += 1;
        let r = self.copy_slice(e, i, budget, local);
        self.depth -= 1;
        r
    }

    fn copy_slice(&mut self, e: &mut Emitter<'_, '_>, i: u32, budget: &mut usize, local: &mut HashMap<u32, Val>) -> Result<Val> {
        let InstDef { ty, op } = self.snap.insts[i as usize].clone();
        let mut args = |me: &mut Self, xs: Vec<Val>| -> Result<Vec<Val>> {
            let mut out = Vec::with_capacity(xs.len());
            for a in xs {
                out.push(me.copy(e, a, budget, local)?);
            }
            Ok(out)
        };
        let op = match op {
            OpDef::Bin(c, a, b) => {
                let x = args(self, vec![a, b])?;
                OpDef::Bin(c, x[0], x[1])
            }
            OpDef::Cast(c, a) => OpDef::Cast(c, args(self, vec![a])?[0]),
            OpDef::Cmp(c, a, b) => {
                let x = args(self, vec![a, b])?;
                OpDef::Cmp(c, x[0], x[1])
            }
            OpDef::Select(c, a, b) => {
                let x = args(self, vec![c, a, b])?;
                OpDef::Select(x[0], x[1], x[2])
            }
            OpDef::Extract(a, k) => OpDef::Extract(args(self, vec![a])?[0], k),
            OpDef::Call(f, xs) => OpDef::Call(f, args(self, xs)?),
            OpDef::Gep(t, p, xs) => {
                let mut all = vec![p];
                all.extend(xs);
                let x = args(self, all)?;
                OpDef::Gep(t, x[0], x[1..].to_vec())
            }
            // A load of memory the reference wrote at the same machine instruction (a
            // cross-lane exchange of a wave of 64 run as two of 32): nothing in the
            // candidate wrote it.
            OpDef::Load(_) if self.origins.get(i as usize).is_some_and(|&o| o.0 != u32::MAX && !self.effects_of(o).is_empty()) => {
                return Err(EmitError::Env("reference slice reads memory its own instruction wrote".into()));
            }
            OpDef::Load(p) => OpDef::Load(args(self, vec![p])?[0]),
            OpDef::Phi(_) => return Err(EmitError::Env("reference slice through a phi".into())),
            OpDef::Store(..) | OpDef::AtomicRmw(..) | OpDef::CmpXchg(..) => {
                return Err(EmitError::Env("reference slice through a memory write".into()));
            }
        };
        let c = e.push(ty, op)?;
        self.copied_insts += 1;
        local.insert(i, c);
        Ok(c)
    }

    /// An entry-block reference instruction, copied once into the candidate's entry block
    /// with its (entry-block) operands.
    fn copy_entry(&mut self, e: &mut Emitter<'_, '_>, i: u32) -> Result<Val> {
        if let Some(&c) = self.copied.get(&i) {
            return Ok(c);
        }
        let InstDef { ty, op } = self.snap.insts[i as usize].clone();
        let mut a = |me: &mut Self, v: Val| -> Result<Val> {
            match v {
                Val::Inst(j) if me.in_entry.get(j as usize).copied().unwrap_or(false) => me.copy_entry(e, j),
                Val::Inst(_) => Err(EmitError::Env("entry value from outside the entry".into())),
                other => Ok(other),
            }
        };
        let op = match op {
            OpDef::Bin(c, x, y) => OpDef::Bin(c, a(self, x)?, a(self, y)?),
            OpDef::Cast(c, x) => OpDef::Cast(c, a(self, x)?),
            OpDef::Cmp(c, x, y) => OpDef::Cmp(c, a(self, x)?, a(self, y)?),
            OpDef::Select(c, x, y) => OpDef::Select(a(self, c)?, a(self, x)?, a(self, y)?),
            OpDef::Extract(x, k) => OpDef::Extract(a(self, x)?, k),
            OpDef::Call(f, xs) => {
                let mut out = Vec::with_capacity(xs.len());
                for x in xs {
                    out.push(a(self, x)?);
                }
                OpDef::Call(f, out)
            }
            OpDef::Gep(t, p, xs) => {
                let p = a(self, p)?;
                let mut out = Vec::with_capacity(xs.len());
                for x in xs {
                    out.push(a(self, x)?);
                }
                OpDef::Gep(t, p, out)
            }
            OpDef::Load(p) => OpDef::Load(a(self, p)?),
            // The lowering's own prologue effects (`prologue`): copied once, in order.
            OpDef::AtomicRmw(k, p, x) if self.prologue_effect(i) => OpDef::AtomicRmw(k, a(self, p)?, a(self, x)?),
            OpDef::CmpXchg(p, x, y) if self.prologue_effect(i) => OpDef::CmpXchg(a(self, p)?, a(self, x)?, a(self, y)?),
            OpDef::Store(p, x) if self.prologue_effect(i) => OpDef::Store(a(self, p)?, a(self, x)?),
            other => return Err(EmitError::Env(format!("entry op {other:?}").chars().take(50).collect())),
        };
        let c = e.push_entry(ty, op);
        self.copied_insts += 1;
        self.copied.insert(i, c);
        Ok(c)
    }

    /// Whether entry-block reference instruction `i` is an effect the lowering made for no
    /// machine instruction (its prologue: a group-shared counter, the barrier after it, ...).
    fn prologue_effect(&self, i: u32) -> bool {
        let void = self.snap.types.iter().position(|t| *t == TyDef::Void).map(|t| t as u32);
        let d = &self.snap.insts[i as usize];
        self.in_entry.get(i as usize).copied().unwrap_or(false)
            && self.origins.get(i as usize).is_none_or(|o| o.0 == u32::MAX)
            && (matches!(d.op, OpDef::Store(..) | OpDef::AtomicRmw(..) | OpDef::CmpXchg(..))
                || matches!(d.op, OpDef::Call(f, _) if Some(d.ty) == void && self.snap.funcs[f as usize].attr != Some(1)))
    }

    fn value(&mut self, e: &mut Emitter<'_, '_>, m: u32, s: Scalar) -> Result<Val> {
        let &(v, bit) = self.reference.get(&m).ok_or_else(|| EmitError::Env("no reference value".into()))?;
        let mut budget = MAX_SLICE;
        let mut local = HashMap::new();
        let v = self.copy(e, v, &mut budget, &mut local)?;
        match (s, bit) {
            (Scalar::I1, true) | (Scalar::I32, false) => Ok(v),
            (Scalar::F32, false) => {
                let t = e.scalar_ty(Scalar::F32);
                e.cast(11, v, t)
            }
            _ => Err(EmitError::Env(format!("reference value as {s:?}"))),
        }
    }

    /// The output-count and culling calls a mesh program's reference made for no machine
    /// instruction outside its entry block, in order.
    fn mesh_count_calls(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for b in self.snap.blocks.iter().skip(1) {
            for &i in &b.body {
                let d = &self.snap.insts[i as usize];
                if self.origins.get(i as usize).is_none_or(|o| o.0 == u32::MAX)
                    && matches!(d.op, OpDef::Call(f, _) if {
                        let n = &self.snap.funcs[f as usize].name;
                        n.starts_with("dx.op.setMeshOutputCounts") || n.starts_with("dx.op.emitIndices")
                    })
                {
                    out.push(i);
                }
            }
        }
        out
    }

    /// The reference's calls with side effects made for machine instruction `origin`.
    fn effects_of(&self, origin: (u32, u32)) -> Vec<u32> {
        let void = self.snap.types.iter().position(|t| *t == TyDef::Void).map(|t| t as u32);
        let mut out = Vec::new();
        for b in &self.snap.blocks {
            for &i in &b.body {
                if self.origins.get(i as usize) != Some(&origin) {
                    continue;
                }
                let d = &self.snap.insts[i as usize];
                let effect = matches!(d.op, OpDef::Store(..) | OpDef::AtomicRmw(..) | OpDef::CmpXchg(..))
                    || matches!(d.op, OpDef::Call(f, _) if Some(d.ty) == void && self.snap.funcs[f as usize].attr != Some(1))
                    || matches!(d.op, OpDef::Call(f, _) if self.snap.funcs[f as usize].name.starts_with("dx.op.atomic"));
                if effect {
                    out.push(i);
                }
            }
        }
        out
    }
}

impl Env for SpliceEnv {
    fn gates_exports(&self) -> bool {
        !self.gates.is_empty()
    }

    fn type_ok(&self, s: Scalar) -> bool {
        let want = match s {
            Scalar::F16 => TyDef::Half,
            Scalar::I16 => TyDef::Int(16),
            Scalar::I64 => TyDef::Int(64),
            Scalar::F64 => TyDef::Double,
            _ => return true,
        };
        let Some(t) = self.snap.types.iter().position(|x| *x == want) else { return false };
        self.snap.insts.iter().any(|i| i.ty as usize == t)
    }

    fn reset(&mut self) {
        self.counts_done = false;
        self.copied.clear();
        self.copied_insts = 0;
        self.spliced = 0;
    }

    /// The lowering's prologue memory writes, copied first and in the reference's order,
    /// whether or not anything the body emits reads their results.
    fn prologue(&mut self, e: &mut Emitter<'_, '_>) -> Result<()> {
        let entry: Vec<u32> = self.snap.blocks.first().map(|b| b.body.clone()).unwrap_or_default();
        for i in entry {
            if self.prologue_effect(i) {
                self.copy_entry(e, i)?;
            }
        }
        Ok(())
    }

    /// The DIR loop's machine header: the earliest of `blocks` in the lowering's order (a
    /// loop's header comes before its body there). It must be a loop header the lowering
    /// saw; anything else (the header's code moved out of the region) falls back.
    fn loop_limit(&mut self, blocks: &std::collections::BTreeSet<u32>) -> Result<Option<(u32, bool)>> {
        let (loops, order) = &self.loops;
        let first = blocks.iter().filter_map(|&b| order.get(b as usize).filter(|&&r| r != u32::MAX).map(|&r| (r, b))).min();
        match first.and_then(|(_, b)| loops.iter().find(|l| l.header == b)) {
            Some(l) => Ok(l.limit.map(|n| (n, l.discards))),
            None => Err(EmitError::Unsupported("a loop whose machine header is not its first block".into())),
        }
    }

    fn emit(&mut self, e: &mut Emitter<'_, '_>, inst: &Inst, args: &[Vec<Val>]) -> Result<Vec<Val>> {
        self.splice(e, inst, args).map_err(|err| match err {
            EmitError::Env(s) => EmitError::Env(format!("{}: {s}", op_name(&inst.op))),
            other => other,
        })
    }
}

impl SpliceEnv {
    fn splice(&mut self, e: &mut Emitter<'_, '_>, inst: &Inst, _: &[Vec<Val>]) -> Result<Vec<Val>> {
        self.spliced += 1;
        let Some(d) = inst.dst else {
            if inst.origin.is_none() {
                return Err(EmitError::Env(format!("{} without an origin", op_name(&inst.op))));
            }
            let mut calls = self.effects_of((inst.origin.block, inst.origin.inst));
            // A kill the lift placed at another instruction (an export's): only the
            // reference's discards made there are its own; none → the native discard.
            if matches!(inst.op, Op::Kill) {
                calls.retain(|&c| {
                    matches!(&self.snap.insts[c as usize].op, OpDef::Call(f, _) if self.snap.funcs[*f as usize].name == "dx.op.discard")
                });
                if calls.is_empty() {
                    return Err(EmitError::Env("no reference discard here".into()));
                }
            }
            // A message or fence the reference lowered to nothing (`s_sendmsg` of a done or
            // dealloc message, a cache invalidate): nothing here either.
            // Likewise a barrier the reference dropped (a group of one wave: no barrier
            // anywhere in its code) and an export of an output the reference cut.
            let no_barrier = || {
                !self.snap.insts.iter().any(|d| matches!(d.op, OpDef::Call(f, _) if self.snap.funcs[f as usize].name.starts_with("dx.op.barrier")))
            };
            // A mesh program's output counts and culled primitives: the reference planned them
            // where the counts are known (`opt::exact_mesh_counts`), for no instruction.
            // They go before the first output write, where the reference puts them (one
            // call dominating every output write).
            if matches!(inst.op, Op::Export { .. }) && !self.gates.is_empty() && !self.counts_done {
                self.counts_done = true;
                let mut counts = self.mesh_count_calls();
                counts.extend(calls);
                calls = counts;
            }
            if calls.is_empty()
                && (matches!(inst.op, Op::Message { .. } | Op::Fence(_) | Op::Export { .. }) || matches!(inst.op, Op::Barrier) && no_barrier())
            {
                return Ok(Vec::new());
            }
            if calls.is_empty() {
                return Err(EmitError::Env(format!("{}: no reference effect", op_name(&inst.op))));
            }
            // A mesh program's output stores sit under the lowering's own gate (the lane
            // guard and the thread's vertex/primitive index in bounds): the same gate here.
            let mut open: Option<(u32, usize)> = None;
            for c in calls {
                let b = self.block_of.get(c as usize).copied().unwrap_or(u32::MAX);
                if matches!(inst.op, Op::Export { .. } | Op::Message { .. }) && open.is_none_or(|(ob, _)| ob != b) {
                    if let Some((_, j)) = open.take() {
                        e.rejoin(j);
                    }
                    if let Some(&g) = self.gates.get(&b) {
                        let mut budget = MAX_SLICE;
                        let mut local = HashMap::new();
                        let g = self.copy(e, g, &mut budget, &mut local)?;
                        open = Some((b, e.gate(g)?));
                    }
                }
                let InstDef { ty, op } = self.snap.insts[c as usize].clone();
                let mut budget = MAX_SLICE;
                let mut local = HashMap::new();
                let op = match op {
                    OpDef::Call(f, xs) => {
                        let mut out = Vec::new();
                        for a in xs {
                            out.push(self.copy(e, a, &mut budget, &mut local)?);
                        }
                        OpDef::Call(f, out)
                    }
                    OpDef::Store(p, x) => {
                        OpDef::Store(self.copy(e, p, &mut budget, &mut local)?, self.copy(e, x, &mut budget, &mut local)?)
                    }
                    _ => return Err(EmitError::Env("reference atomic as an effect".into())),
                };
                e.push(ty, op)?;
                self.copied_insts += 1;
            }
            if let Some((_, j)) = open {
                e.rejoin(j);
            }
            return Ok(Vec::new());
        };
        // A value the reference made with effects of its own at the same machine instruction
        // (a cross-lane exchange through group-shared memory and barriers when a wave of 64
        // runs as two of 32): its slice reads memory those effects wrote, which a copy of the
        // slice alone would not.
        if !inst.origin.is_none() && !self.effects_of((inst.origin.block, inst.origin.inst)).is_empty() {
            return Err(EmitError::Env("the reference makes it with memory effects".into()));
        }
        let s = inst.ty.scalar;
        if s == Scalar::I1
            && let Some(&m) = self.masks.get(&d.0)
        {
            return Ok(vec![self.value(e, m, s)?]);
        }
        let lanes = inst.ty.lanes.max(1);
        let mut out = Vec::with_capacity(usize::from(lanes));
        match s {
            Scalar::I64 | Scalar::F64 if lanes == 1 => {
                let lo = *self.pieces.get(&(d.0, 0)).ok_or_else(|| missing(inst))?;
                let hi = *self.pieces.get(&(d.0, 1)).ok_or_else(|| missing(inst))?;
                let lo = self.value(e, lo, Scalar::I32)?;
                let hi = self.value(e, hi, Scalar::I32)?;
                let t64 = e.int_ty(64);
                let l = e.cast(1, lo, t64)?;
                let h = e.cast(1, hi, t64)?;
                let k = e.konst(Scalar::I64, 32);
                let hs = e.bin(7, h, k)?;
                let w = e.bin(11, l, hs)?;
                out.push(if s == Scalar::F64 {
                    let t = e.ty(&TyDef::Double);
                    e.cast(11, w, t)?
                } else {
                    w
                });
            }
            Scalar::I32 | Scalar::F32 | Scalar::I1 => {
                for k in 0..lanes {
                    let m = *self.pieces.get(&(d.0, k)).ok_or_else(|| missing(inst))?;
                    out.push(self.value(e, m, s)?);
                }
            }
            _ => return Err(EmitError::Env(format!("{} of {s:?}", op_name(&inst.op)))),
        }
        Ok(out)
    }
}

fn sorted<T: Copy>(m: &HashMap<u32, T>) -> impl Iterator<Item = (u32, T)> {
    let mut v: Vec<(u32, T)> = m.iter().map(|(&k, &x)| (k, x)).collect();
    v.sort_by_key(|&(k, _)| k);
    v.into_iter()
}

fn missing(inst: &Inst) -> EmitError {
    EmitError::Env(format!("{} has no machine value", op_name(&inst.op)))
}

/// The op's name without its fields (for fallback reasons).
pub fn op_name(op: &Op) -> String {
    let s = format!("{op:?}");
    let end = s.find([' ', '(', '{']).unwrap_or(s.len());
    match op {
        Op::SysVal(_) => "SysVal".to_owned(),
        Op::Load { name, .. } | Op::Store { name, .. } | Op::Atomic { name, .. } => format!("{}:{name}", &s[..end]),
        Op::Machine(m) => format!("Machine:{}", m.name().unwrap_or("?")),
        _ => s[..end].to_owned(),
    }
}
