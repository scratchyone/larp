//! larp-shader machine SSA (`ir::Program`) → [`ExprDag`], with the reference semantics of
//! lower.rs for the ops it models. Used to run the fact engine and the idiom finder on the
//! ISA level before (and alongside) T1's DIR lift: same engine, same rules.
//!
//! Every register dword value becomes a node: float-produced values get an F32 node (their
//! i32 view is a `Bitcast`, made when something reads them as bits), the rest an I32 node.
//! Ops outside the modelled set make `Input` nodes (⊤ facts); a value read by such an op
//! is a root (observed). SDWA/DPP forms are opaque.

use std::collections::HashMap;

use larp_shader::gfx10::{Fields, Operand};
use larp_shader::ir::{Program, Reg, Value};

use crate::dag::{ExprDag, NodeId, NodeOp};
use crate::ir::{Op, Round, Scalar};

/// Where each ISA occurrence of interest lives in the graph (for the census).
#[derive(Debug, Default, Clone)]
pub struct Marks {
    /// `v_cvt_f16_f32` / `v_cvt_pkrtz_f16_f32` operands (the f32 being narrowed).
    pub f16_narrow: Vec<NodeId>,
    /// f32 values read by `v_med3_f32`.
    pub med3: Vec<[NodeId; 3]>,
    /// The ISA opcode that made each opaque value (`Input` node), for source classes.
    pub source: HashMap<NodeId, &'static str>,
    /// The ISA block of each node made while lowering a block's instructions.
    pub block_of: HashMap<NodeId, usize>,
}

const NULL: u8 = 125;

fn inline(code: u8) -> Option<u32> {
    let float = |f: f32| Some(f.to_bits());
    match code {
        128..=192 => Some(u32::from(code) - 128),
        193..=208 => Some((192 - i32::from(code)) as u32),
        240 => float(0.5),
        241 => float(-0.5),
        242 => float(1.0),
        243 => float(-1.0),
        244 => float(2.0),
        245 => float(-2.0),
        246 => float(4.0),
        247 => float(-4.0),
        248 => Some(0x3E22_F983),
        _ => None,
    }
}

const FLOAT_OPS: &[&str] = &[
    "v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_mul_legacy_f32", "v_max_f32", "v_min_f32", "v_mac_f32",
    "v_fmac_f32", "v_mac_legacy_f32", "v_mad_f32", "v_madak_f32", "v_madmk_f32", "v_mad_legacy_f32", "v_fma_f32",
    "v_fmaak_f32", "v_fmamk_f32", "v_max3_f32", "v_min3_f32", "v_med3_f32", "v_rcp_f32", "v_rsq_f32", "v_sqrt_f32",
    "v_exp_f32", "v_log_f32", "v_sin_f32", "v_cos_f32", "v_fract_f32", "v_floor_f32", "v_ceil_f32", "v_trunc_f32",
    "v_rndne_f32", "v_cvt_f32_u32", "v_cvt_f32_i32", "v_cvt_f32_ubyte0", "v_cvt_f32_ubyte1", "v_cvt_f32_ubyte2",
    "v_cvt_f32_ubyte3",
];

const INT_OPS: &[&str] = &[
    "v_mov_b32", "v_and_b32", "v_or_b32", "v_xor_b32", "v_lshlrev_b32", "v_lshrrev_b32", "v_ashrrev_i32", "v_add_nc_u32",
    "v_add_u32", "v_mul_u32_u24", "v_mad_u32_u24", "v_mul_lo_u32", "v_bfe_u32", "v_bfi_b32", "v_lshl_or_b32",
    "v_and_or_b32", "v_lshl_add_u32", "v_or3_b32", "v_cvt_u32_f32", "v_readfirstlane_b32", "v_cndmask_b32",
    "s_mov_b32", "s_movk_i32", "s_and_b32", "s_or_b32", "s_xor_b32", "s_lshl_b32", "s_lshr_b32", "s_add_u32",
    "s_add_i32", "s_mul_i32", "s_bfe_u32", "s_cselect_b32",
];

struct B<'p> {
    p: &'p Program,
    d: ExprDag,
    /// primary node of each value, and whether it is F32
    prim: HashMap<Value, (NodeId, bool)>,
    iview: HashMap<Value, NodeId>,
    fview: HashMap<Value, NodeId>,
    marks: Marks,
}

impl B<'_> {
    fn ir(&mut self, op: Op, ty: Scalar, args: Vec<NodeId>, uniform: bool) -> NodeId {
        self.d.push(NodeOp::Ir(op), ty, args, uniform)
    }

    fn ival(&mut self, v: Value) -> NodeId {
        if let Some(&n) = self.iview.get(&v) {
            return n;
        }
        let (n, is_f) = match self.prim.get(&v) {
            Some(&x) => x,
            None => {
                let n = self.d.input(Scalar::I32, v.0, false);
                self.prim.insert(v, (n, false));
                (n, false)
            }
        };
        let r = if is_f {
            let u = self.d.node(n).uniform;
            self.ir(Op::Bitcast, Scalar::I32, vec![n], u)
        } else {
            n
        };
        self.iview.insert(v, r);
        r
    }

    fn fval(&mut self, v: Value) -> NodeId {
        if let Some(&n) = self.fview.get(&v) {
            return n;
        }
        let (n, is_f) = match self.prim.get(&v) {
            Some(&x) => x,
            None => {
                let n = self.d.input(Scalar::I32, v.0, false);
                self.prim.insert(v, (n, false));
                (n, false)
            }
        };
        let r = if is_f {
            n
        } else {
            let u = self.d.node(n).uniform;
            self.ir(Op::Bitcast, Scalar::F32, vec![n], u)
        };
        self.fview.insert(v, r);
        r
    }

    fn operand_i(&mut self, inst: &larp_shader::ir::Inst, op: &Operand) -> Option<NodeId> {
        match *op {
            Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)).map(|v| self.ival(v)),
            Operand::Scalar { code, dwords: 1 } if code != NULL => inst.read(Reg::S(code)).map(|v| self.ival(v)),
            Operand::Const(c) => inline(c).map(|x| self.d.konst(Scalar::I32, u64::from(x))),
            Operand::Literal(x) => Some(self.d.konst(Scalar::I32, u64::from(x))),
            _ => None,
        }
    }

    fn operand_f(&mut self, inst: &larp_shader::ir::Inst, op: &Operand) -> Option<NodeId> {
        match *op {
            Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)).map(|v| self.fval(v)),
            Operand::Scalar { code, dwords: 1 } if code != NULL => inst.read(Reg::S(code)).map(|v| self.fval(v)),
            Operand::Const(c) => inline(c).map(|x| self.d.konst(Scalar::F32, u64::from(x))),
            Operand::Literal(x) => Some(self.d.konst(Scalar::F32, u64::from(x))),
            _ => None,
        }
    }

    /// Models one instruction; `None` = opaque.
    fn inst(&mut self, inst: &larp_shader::ir::Inst) -> Option<()> {
        let name = inst.name();
        let uni = inst.writes.iter().all(|(r, _)| matches!(r, Reg::S(_) | Reg::Scc));
        match &inst.fields {
            Fields::Valu(v) => {
                if v.sdwa.is_some() || v.dpp.is_some() {
                    return None;
                }
                let dst = match v.dst {
                    Some(Operand::Vector { reg, dwords: 1 }) => inst.write(Reg::V(reg))?,
                    Some(Operand::Scalar { code, dwords: 1 }) if name == "v_readfirstlane_b32" => inst.write(Reg::S(code))?,
                    _ => return None,
                };
                if FLOAT_OPS.contains(&name) {
                    let f = |b: &mut Self, k: usize| -> Option<NodeId> {
                        let op = *v.src.get(k)?;
                        let mut x = b.operand_f(inst, &op)?;
                        if v.abs >> k & 1 != 0 {
                            x = b.ir(Op::FAbs, Scalar::F32, vec![x], uni);
                        }
                        if v.neg >> k & 1 != 0 {
                            x = b.ir(Op::FNeg, Scalar::F32, vec![x], uni);
                        }
                        Some(x)
                    };
                    let r = match name {
                        "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32" | "v_max_f32"
                        | "v_min_f32" => {
                            let (a, b) = (f(self, 0)?, f(self, 1)?);
                            let (op, args) = match name {
                                "v_add_f32" => (Op::FAdd, vec![a, b]),
                                "v_sub_f32" => (Op::FSub, vec![a, b]),
                                "v_subrev_f32" => (Op::FSub, vec![b, a]),
                                "v_mul_f32" => (Op::FMul, vec![a, b]),
                                "v_mul_legacy_f32" => (Op::MulLegacy, vec![a, b]),
                                "v_max_f32" => (Op::FMax { ieee: false }, vec![a, b]),
                                _ => (Op::FMin { ieee: false }, vec![a, b]),
                            };
                            self.ir(op, Scalar::F32, args, uni)
                        }
                        "v_mac_f32" | "v_fmac_f32" | "v_mac_legacy_f32" => {
                            let (a, b) = (f(self, 0)?, f(self, 1)?);
                            let Some(Operand::Vector { reg, .. }) = v.dst else { return None };
                            let acc = inst.read(Reg::V(reg))?;
                            let acc = self.fval(acc);
                            match name {
                                "v_fmac_f32" => self.ir(Op::FMad, Scalar::F32, vec![a, b, acc], uni),
                                "v_mac_f32" => {
                                    let m = self.ir(Op::FMul, Scalar::F32, vec![a, b], uni);
                                    self.ir(Op::FAdd, Scalar::F32, vec![m, acc], uni)
                                }
                                _ => self.ir(Op::MadLegacy { fused: false }, Scalar::F32, vec![a, b, acc], uni),
                            }
                        }
                        "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" | "v_mad_legacy_f32" | "v_fma_f32" | "v_fmaak_f32"
                        | "v_fmamk_f32" => {
                            let (a, b, c) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                            match name {
                                "v_mad_legacy_f32" => self.ir(Op::MadLegacy { fused: false }, Scalar::F32, vec![a, b, c], uni),
                                "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => self.ir(Op::FMad, Scalar::F32, vec![a, b, c], uni),
                                _ => {
                                    let m = self.ir(Op::FMul, Scalar::F32, vec![a, b], uni);
                                    self.ir(Op::FAdd, Scalar::F32, vec![m, c], uni)
                                }
                            }
                        }
                        "v_max3_f32" | "v_min3_f32" | "v_med3_f32" => {
                            let (a, b, c) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                            match name {
                                "v_max3_f32" => {
                                    let t = self.ir(Op::FMax { ieee: false }, Scalar::F32, vec![a, b], uni);
                                    self.ir(Op::FMax { ieee: false }, Scalar::F32, vec![t, c], uni)
                                }
                                "v_min3_f32" => {
                                    let t = self.ir(Op::FMin { ieee: false }, Scalar::F32, vec![a, b], uni);
                                    self.ir(Op::FMin { ieee: false }, Scalar::F32, vec![t, c], uni)
                                }
                                _ => {
                                    self.marks.med3.push([a, b, c]);
                                    self.ir(Op::FMed3 { ieee: false }, Scalar::F32, vec![a, b, c], uni)
                                }
                            }
                        }
                        "v_cvt_f32_u32" | "v_cvt_f32_i32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2"
                        | "v_cvt_f32_ubyte3" => {
                            if v.abs != 0 || v.neg != 0 {
                                return None;
                            }
                            let x = self.operand_i(inst, v.src.first()?)?;
                            let (x, signed) = match name {
                                "v_cvt_f32_u32" => (x, false),
                                "v_cvt_f32_i32" => (x, true),
                                _ => {
                                    let k = u64::from(name.as_bytes()[name.len() - 1] - b'0');
                                    let sh = self.d.konst(Scalar::I32, 8 * k);
                                    let m = self.d.konst(Scalar::I32, 0xFF);
                                    let t = self.ir(Op::LShr, Scalar::I32, vec![x, sh], uni);
                                    (self.ir(Op::And, Scalar::I32, vec![t, m], uni), false)
                                }
                            };
                            self.ir(Op::IToF { signed }, Scalar::F32, vec![x], uni)
                        }
                        _ => {
                            let a = f(self, 0)?;
                            let op = match name {
                                "v_rcp_f32" => Op::Rcp,
                                "v_rsq_f32" => Op::Rsq,
                                "v_sqrt_f32" => Op::Sqrt,
                                "v_exp_f32" => Op::Exp2,
                                "v_log_f32" => Op::Log2,
                                "v_sin_f32" => Op::Sin,
                                "v_cos_f32" => Op::Cos,
                                "v_fract_f32" => Op::Frac,
                                "v_floor_f32" => Op::FRound(Round::Down),
                                "v_ceil_f32" => Op::FRound(Round::Up),
                                "v_trunc_f32" => Op::FRound(Round::Zero),
                                _ => Op::FRound(Round::Nearest),
                            };
                            self.ir(op, Scalar::F32, vec![a], uni)
                        }
                    };
                    let mut r = r;
                    if v.omod != 0 {
                        let k = [1.0f32, 2.0, 4.0, 0.5][usize::from(v.omod)];
                        let c = self.d.konst(Scalar::F32, u64::from(k.to_bits()));
                        r = self.ir(Op::FMul, Scalar::F32, vec![r, c], uni);
                    }
                    if v.clamp {
                        r = self.ir(Op::Clamp, Scalar::F32, vec![r], uni);
                    }
                    self.prim.insert(dst, (r, true));
                    self.fview.insert(dst, r);
                    return Some(());
                }
                if name == "v_cvt_f16_f32" || name == "v_cvt_pkrtz_f16_f32" {
                    if v.abs == 0 && v.neg == 0 && v.omod == 0 && !v.clamp {
                        for k in 0..if name == "v_cvt_f16_f32" { 1 } else { 2 } {
                            if let Some(op) = v.src.get(k)
                                && let Some(x) = self.operand_f(inst, op)
                            {
                                self.marks.f16_narrow.push(x);
                            }
                        }
                    }
                    return None;
                }
                if !INT_OPS.contains(&name) || v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                    return None;
                }
                if matches!(name, "v_mov_b32" | "v_readfirstlane_b32") && v.abs == 0 && v.neg == 0 && !v.clamp && v.omod == 0 {
                    // a copy: the same value (both views); readfirstlane of it is uniform
                    let r = match v.src.first().copied() {
                        Some(Operand::Vector { reg, dwords: 1 }) => Some(Reg::V(reg)),
                        Some(Operand::Scalar { code, dwords: 1 }) if code != NULL => Some(Reg::S(code)),
                        _ => None,
                    };
                    if let Some(r) = r {
                        let src = inst.read(r)?;
                        let (n, f) = match self.prim.get(&src) {
                            Some(&x) => x,
                            None => (self.ival(src), false),
                        };
                        self.prim.insert(dst, (n, f));
                        if let Some(&x) = self.fview.get(&src) {
                            self.fview.insert(dst, x);
                        }
                        if let Some(&x) = self.iview.get(&src) {
                            self.iview.insert(dst, x);
                        }
                        return Some(());
                    }
                }
                if name == "v_cvt_u32_f32" {
                    let x = self.operand_f(inst, v.src.first()?)?;
                    let r = self.ir(Op::FToI { signed: false }, Scalar::I32, vec![x], uni);
                    self.prim.insert(dst, (r, false));
                    return Some(());
                }
                if name == "v_cndmask_b32" {
                    let (a, b) = (v.src.first()?, v.src.get(1)?);
                    let c = self.d.input(Scalar::I1, u32::MAX, false);
                    // a float select when either side is a float value (constants and int-made
                    // values take their float view: same bits, so the same select)
                    let both_f = [a, b].iter().any(|o| match **o {
                        Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)).is_some_and(|v| self.prim.get(&v).is_some_and(|x| x.1)),
                        Operand::Scalar { code, dwords: 1 } if code != NULL => inst.read(Reg::S(code)).is_some_and(|v| self.prim.get(&v).is_some_and(|x| x.1)),
                        _ => false,
                    });
                    let r = if both_f {
                        let (x, y) = (self.operand_f(inst, a)?, self.operand_f(inst, b)?);
                        self.ir(Op::Select, Scalar::F32, vec![c, y, x], uni)
                    } else {
                        let (x, y) = (self.operand_i(inst, a)?, self.operand_i(inst, b)?);
                        self.ir(Op::Select, Scalar::I32, vec![c, y, x], uni)
                    };
                    self.prim.insert(dst, (r, both_f));
                    if both_f {
                        self.fview.insert(dst, r);
                    }
                    return Some(());
                }
                let mut s = Vec::new();
                for op in &v.src {
                    s.push(self.operand_i(inst, op)?);
                }
                let r = self.int_op(name, &s, uni)?;
                self.prim.insert(dst, (r, false));
                Some(())
            }
            Fields::Sop { dst, src, imm } => {
                if !INT_OPS.contains(&name) {
                    return None;
                }
                let dst = match dst {
                    Some(Operand::Scalar { code, dwords: 1 }) => inst.write(Reg::S(*code))?,
                    _ => return None,
                };
                if name == "s_mov_b32"
                    && let Some(Operand::Scalar { code, dwords: 1 }) = src.first()
                    && *code != NULL
                    && let Some(sv) = inst.read(Reg::S(*code))
                {
                    let x = match self.prim.get(&sv) {
                        Some(&x) => x,
                        None => (self.ival(sv), false),
                    };
                    self.prim.insert(dst, x);
                    if let Some(&y) = self.fview.get(&sv) {
                        self.fview.insert(dst, y);
                    }
                    if let Some(&y) = self.iview.get(&sv) {
                        self.iview.insert(dst, y);
                    }
                    return Some(());
                }
                let r = if name == "s_movk_i32" {
                    self.d.konst(Scalar::I32, u64::from(imm.unwrap_or(0) as i16 as i32 as u32))
                } else {
                    let mut s = Vec::new();
                    for op in src {
                        s.push(self.operand_i(inst, op)?);
                    }
                    if name == "s_bfe_u32" {
                        let k = self.d.const_bits(*s.get(1)?)? as u32;
                        let off = self.d.konst(Scalar::I32, u64::from(k & 31));
                        let w = self.d.konst(Scalar::I32, u64::from((k >> 16) & 0x7F));
                        self.ir(Op::Bfe { signed: false }, Scalar::I32, vec![s[0], off, w], true)
                    } else if name == "s_cselect_b32" {
                        let c = self.d.input(Scalar::I1, u32::MAX, true);
                        self.ir(Op::Select, Scalar::I32, vec![c, *s.first()?, *s.get(1)?], true)
                    } else {
                        self.int_op(name, &s, true)?
                    }
                };
                self.prim.insert(dst, (r, false));
                Some(())
            }
            _ => None,
        }
    }

    fn int_op(&mut self, name: &str, s: &[NodeId], uni: bool) -> Option<NodeId> {
        let i = Scalar::I32;
        let g = |k: usize| s.get(k).copied();
        Some(match name {
            "v_mov_b32" | "s_mov_b32" => g(0)?,
            "v_and_b32" | "s_and_b32" => self.ir(Op::And, i, vec![g(0)?, g(1)?], uni),
            "v_or_b32" | "s_or_b32" => self.ir(Op::Or, i, vec![g(0)?, g(1)?], uni),
            "v_xor_b32" | "s_xor_b32" => self.ir(Op::Xor, i, vec![g(0)?, g(1)?], uni),
            "v_lshlrev_b32" => self.ir(Op::Shl, i, vec![g(1)?, g(0)?], uni),
            "v_lshrrev_b32" => self.ir(Op::LShr, i, vec![g(1)?, g(0)?], uni),
            "v_ashrrev_i32" => self.ir(Op::AShr, i, vec![g(1)?, g(0)?], uni),
            "s_lshl_b32" => self.ir(Op::Shl, i, vec![g(0)?, g(1)?], uni),
            "s_lshr_b32" => self.ir(Op::LShr, i, vec![g(0)?, g(1)?], uni),
            "v_add_nc_u32" | "v_add_u32" | "s_add_u32" | "s_add_i32" => self.ir(Op::IAdd, i, vec![g(0)?, g(1)?], uni),
            "v_mul_lo_u32" | "s_mul_i32" => self.ir(Op::IMul { hi: false, signed: false }, i, vec![g(0)?, g(1)?], uni),
            "v_mul_u32_u24" => self.ir(Op::IMul24 { hi: false, signed: false }, i, vec![g(0)?, g(1)?], uni),
            "v_mad_u32_u24" => self.ir(Op::IMad24 { signed: false }, i, vec![g(0)?, g(1)?, g(2)?], uni),
            "v_bfe_u32" => self.ir(Op::Bfe { signed: false }, i, vec![g(0)?, g(1)?, g(2)?], uni),
            "v_bfi_b32" => self.ir(Op::Bfi, i, vec![g(0)?, g(1)?, g(2)?], uni),
            "v_lshl_or_b32" => {
                let t = self.ir(Op::Shl, i, vec![g(0)?, g(1)?], uni);
                self.ir(Op::Or, i, vec![t, g(2)?], uni)
            }
            "v_and_or_b32" => {
                let t = self.ir(Op::And, i, vec![g(0)?, g(1)?], uni);
                self.ir(Op::Or, i, vec![t, g(2)?], uni)
            }
            "v_lshl_add_u32" => {
                let t = self.ir(Op::Shl, i, vec![g(0)?, g(1)?], uni);
                self.ir(Op::IAdd, i, vec![t, g(2)?], uni)
            }
            "v_or3_b32" => {
                let t = self.ir(Op::Or, i, vec![g(0)?, g(1)?], uni);
                self.ir(Op::Or, i, vec![t, g(2)?], uni)
            }
            "v_readfirstlane_b32" => self.ir(Op::ReadFirstLane, i, vec![g(0)?], true),
            _ => return None,
        })
    }
}

/// Builds the graph. `fcmp`/`cc` unused here; facts come only from the program itself.
pub fn build(p: &Program) -> (ExprDag, Marks) {
    let mut b = B { p, d: ExprDag::default(), prim: HashMap::new(), iview: HashMap::new(), fview: HashMap::new(), marks: Marks::default() };
    // Pass 0: which values are float-produced (modelled float ops; phis of them).
    let mut is_f: HashMap<Value, bool> = HashMap::new();
    for blk in &p.blocks {
        for inst in &blk.insts {
            if FLOAT_OPS.contains(&inst.name())
                && let Fields::Valu(v) = &inst.fields
                && v.sdwa.is_none()
                && v.dpp.is_none()
            {
                for (_, w) in &inst.writes {
                    is_f.insert(*w, true);
                }
            }
        }
    }
    loop {
        let mut ch = false;
        for blk in &b.p.blocks {
            for phi in &blk.phis {
                if !is_f.get(&phi.value).copied().unwrap_or(false) && phi.args.iter().any(|a| is_f.get(a).copied().unwrap_or(false)) {
                    is_f.insert(phi.value, true);
                    ch = true;
                }
            }
        }
        if !ch {
            break;
        }
    }
    // Inputs, then phis (pre-allocated so back edges can name them).
    for &(reg, v) in &p.inputs {
        let n = b.d.input(Scalar::I32, v.0, matches!(reg, Reg::S(_)));
        b.marks.source.insert(n, if matches!(reg, Reg::S(_)) { "<input:sgpr>" } else { "<input:vgpr>" });
        b.prim.insert(v, (n, false));
    }
    let mut phis = Vec::new();
    for blk in &p.blocks {
        for phi in &blk.phis {
            let f = is_f.get(&phi.value).copied().unwrap_or(false);
            let ty = if f { Scalar::F32 } else { Scalar::I32 };
            let n = b.d.push(NodeOp::Phi, ty, Vec::new(), matches!(phi.reg, Reg::S(_)));
            b.prim.insert(phi.value, (n, f));
            phis.push((n, f, phi.args.clone()));
        }
    }
    let order = rpo(p);
    for &bi in &order {
        let first = b.d.nodes.len();
        for inst in &p.blocks[bi].insts {
            if b.inst(inst).is_none() {
                for (r, v) in &inst.reads {
                    if let Some(&(n, f)) = b.prim.get(v) {
                        let n = if f { b.ival(*v) } else { n };
                        b.d.roots.push(n);
                        let _ = r;
                    }
                }
                for (r, v) in &inst.writes {
                    let n = b.d.input(Scalar::I32, v.0, matches!(r, Reg::S(_) | Reg::Scc));
                    b.marks.source.insert(n, inst.name());
                    b.prim.insert(*v, (n, false));
                }
            }
        }
        for n in first..b.d.nodes.len() {
            b.marks.block_of.insert(NodeId(n as u32), bi);
        }
    }

    let mut pi = 0;
    for blk in &p.blocks {
        for phi in &blk.phis {
            let (n, f, _) = phis[pi].clone();
            pi += 1;
            let mut args = Vec::new();
            for a in &phi.args {
                let x = if f {
                    b.fval(*a)
                } else {
                    b.ival(*a)
                };
                args.push(x);
            }
            let uni = args.iter().all(|&x| b.d.node(x).uniform) && matches!(phi.reg, Reg::S(_));
            b.d.nodes[n.ix()].args = args;
            b.d.nodes[n.ix()].uniform = uni;
        }
    }
    (b.d, b.marks)
}

fn rpo(p: &Program) -> Vec<usize> {
    let n = p.blocks.len();
    let mut seen = vec![false; n];
    let mut post = Vec::new();
    let mut stack: Vec<(usize, usize)> = Vec::new();
    if n > 0 {
        seen[0] = true;
        stack.push((0, 0));
    }
    while let Some(&mut (b, ref mut k)) = stack.last_mut() {
        let succ: Vec<usize> = p.blocks[b].exit.successors().iter().copied().collect();
        if *k < succ.len() {
            let s = succ[*k];
            *k += 1;
            if s < n && !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    post.reverse();
    post
}
