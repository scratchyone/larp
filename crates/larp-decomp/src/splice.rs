//! An [`Env`] that takes machine-model values from the reference itself: for a DIR
//! value the lift tied to machine SSA values (the correspondence map), the DXIL value
//! today's lowering gave those machine values is copied, with its whole computation,
//! from the reference module's entry block. Those are the program's inputs (user data,
//! system values) and everything the reference computes from them up front (descriptor
//! table reads, uniform loads it placed there).
//!
//! Exact by construction: the copied instructions are the reference's own, on the same
//! operands. Only entry-block values qualify (they dominate every use the body can make);
//! anything else is refused and the shader falls back.

use std::collections::HashMap;

use larp_shader::emit::decomp_bridge::{InstDef, OpDef, Snapshot, TyDef, Val};

use crate::emit_dxil::{EmitError, Emitter, Env, Result};
use crate::ir::{Function, Inst, Op, Scalar};

pub struct SpliceEnv {
    snap: Snapshot,
    /// Reference insts of the entry block.
    in_entry: Vec<bool>,
    /// Machine SSA value → (reference DXIL value, lane bit?).
    reference: HashMap<u32, (Val, bool)>,
    /// (DIR value, element) → machine SSA value.
    pieces: HashMap<(u32, u8), u32>,
    /// DIR value → machine SSA value of its lane bit (masks).
    masks: HashMap<u32, u32>,
    /// Reference inst → its copy in the new body.
    copied: HashMap<u32, Val>,
    /// Whether a reference value was used (statistics).
    pub spliced: usize,
}

impl SpliceEnv {
    pub fn new(snap: Snapshot, reference: Vec<(u32, Val, bool)>, f: &Function) -> SpliceEnv {
        let mut in_entry = vec![false; snap.insts.len()];
        if let Some(b) = snap.blocks.first() {
            for &i in &b.body {
                in_entry[i as usize] = true;
            }
        }
        SpliceEnv {
            snap,
            in_entry,
            reference: reference.into_iter().map(|(k, v, b)| (k, (v, b))).collect(),
            pieces: f.map.values.iter().map(|(&ir, p)| ((p.value.0, p.elem), ir)).collect(),
            masks: f.map.masks.iter().map(|(&ir, v)| (v.0, ir)).collect(),
            copied: HashMap::new(),
            spliced: 0,
        }
    }

    /// `v` (a reference value) in the new body: constants, globals and functions as they
    /// are; entry-block instructions copied with their operands.
    fn copy(&mut self, e: &mut Emitter<'_, '_>, v: Val) -> Result<Val> {
        let Val::Inst(i) = v else { return Ok(v) };
        if let Some(&c) = self.copied.get(&i) {
            return Ok(c);
        }
        if !self.in_entry.get(i as usize).copied().unwrap_or(false) {
            return Err(EmitError::Env("reference value outside the entry block".into()));
        }
        let InstDef { ty, op } = self.snap.insts[i as usize].clone();
        let op = match op {
            OpDef::Bin(c, a, b) => OpDef::Bin(c, self.copy(e, a)?, self.copy(e, b)?),
            OpDef::Cast(c, a) => OpDef::Cast(c, self.copy(e, a)?),
            OpDef::Cmp(c, a, b) => OpDef::Cmp(c, self.copy(e, a)?, self.copy(e, b)?),
            OpDef::Select(c, a, b) => OpDef::Select(self.copy(e, c)?, self.copy(e, a)?, self.copy(e, b)?),
            OpDef::Extract(a, k) => OpDef::Extract(self.copy(e, a)?, k),
            OpDef::Call(f, args) => {
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    out.push(self.copy(e, a)?);
                }
                OpDef::Call(f, out)
            }
            OpDef::Gep(t, p, args) => {
                let p = self.copy(e, p)?;
                let mut out = Vec::with_capacity(args.len());
                for a in args {
                    out.push(self.copy(e, a)?);
                }
                OpDef::Gep(t, p, out)
            }
            OpDef::Load(p) => OpDef::Load(self.copy(e, p)?),
            other => return Err(EmitError::Env(format!("reference entry op {other:?}").chars().take(60).collect())),
        };
        let c = e.push(ty, op)?;
        self.copied.insert(i, c);
        Ok(c)
    }

    /// The reference's value of machine value `ir` as DIR scalar `s` (bit-reinterpreted
    /// from the lowering's i32, or its lane bit).
    fn value(&mut self, e: &mut Emitter<'_, '_>, ir: u32, s: Scalar) -> Result<Val> {
        let &(v, bit) = self.reference.get(&ir).ok_or_else(|| {
            EmitError::Env(format!("no reference value (table {}, %{ir})", if self.reference.is_empty() { "empty" } else { "has others" }))
        })?;
        let v = self.copy(e, v)?;
        self.spliced += 1;
        match (s, bit) {
            (Scalar::I1, true) | (Scalar::I32, false) => Ok(v),
            (Scalar::F32, false) => {
                let t = e.scalar_ty(Scalar::F32);
                e.cast(11, v, t)
            }
            _ => Err(EmitError::Env(format!("reference value as {s:?}"))),
        }
    }
}

impl Env for SpliceEnv {
    fn emit(&mut self, e: &mut Emitter<'_, '_>, inst: &Inst, _: &[Vec<Val>]) -> Result<Vec<Val>> {
        let Some(d) = inst.dst else {
            return Err(EmitError::Env(format!("effect {}", op_name(&inst.op))));
        };
        let s = inst.ty.scalar;
        if s == Scalar::I1
            && let Some(&ir) = self.masks.get(&d.0)
        {
            return Ok(vec![self.value(e, ir, s)?]);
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
                    let ir = *self.pieces.get(&(d.0, k)).ok_or_else(|| missing(inst))?;
                    out.push(self.value(e, ir, s)?);
                }
            }
            _ => return Err(EmitError::Env(format!("{} of {s:?}", op_name(&inst.op)))),
        }
        Ok(out)
    }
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
