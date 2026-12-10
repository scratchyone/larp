//! One machine instruction of the lane form as SPIR-V.

use super::{Emit, Key, Why};
use crate::builder::{self as sb, Id, glsl, op};
use larp_shader::gfx10::{Dpp, Fields, NULL, Operand, Valu};
use larp_shader::ir::{Inst, Reg};

/// The inline constants (operand codes 128-248).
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

/// The f16 inline constants, in the low half.
fn inline_f16(code: u8) -> Option<u32> {
    Some(match code {
        240 => 0x3800,
        241 => 0xB800,
        242 => 0x3C00,
        243 => 0xBC00,
        244 => 0x4000,
        245 => 0xC000,
        246 => 0x4400,
        247 => 0xC400,
        248 => 0x3118,
        _ => return inline(code),
    })
}

fn valu(inst: &Inst) -> &Valu {
    match &inst.fields {
        Fields::Valu(v) => v,
        _ => unreachable!("a VALU instruction"),
    }
}

/// The first register of a register operand.
/// The console's FLOAT_MODE at every program's start.
pub(super) const FLOAT_MODE: u32 = 0xC0;

/// The 16-bit integer VALU operations [`Emit::int16`] lowers.
const INT16: &[&str] = &[
    "v_add_nc_u16",
    "v_add_u16",
    "v_sub_nc_u16",
    "v_sub_u16",
    "v_subrev_nc_u16",
    "v_subrev_u16",
    "v_mul_lo_u16",
    "v_lshlrev_b16",
    "v_lshrrev_b16",
    "v_ashrrev_i16",
    "v_max_u16",
    "v_min_u16",
    "v_max_i16",
    "v_min_i16",
];

fn first(op: &Operand) -> Option<Reg> {
    match *op {
        Operand::Scalar { code, .. } if code != NULL => Some(Reg::S(code)),
        Operand::Vector { reg, .. } => Some(Reg::V(reg)),
        _ => None,
    }
}

fn nth(r: Reg, k: u8) -> Reg {
    match r {
        Reg::S(s) => Reg::S(s + k),
        Reg::V(v) => Reg::V(v + k),
        Reg::Scc => Reg::Scc,
    }
}

impl Emit<'_> {
    pub(super) fn inst(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let inst = &self.p.blocks[b].insts[i];
        self.stats.gfx10_insts += 1;
        let guard = match self.st.guards[b][i] {
            Some(g) => Some(self.eval(g)?),
            None => None,
        };
        let name = inst.name();
        match &inst.fields {
            Fields::Sopp { imm } => self.sopp(name, *imm),
            Fields::Sop { .. } => self.sop(inst),
            Fields::Smem { .. } => self.smem(inst),
            Fields::Valu(_) => self.valu(inst, guard),
            Fields::Ds { .. } => self.ds(inst, guard),
            Fields::Buffer { .. } => self.buffer(inst, guard),
            Fields::Flat { .. } => self.flat(inst, guard),
            Fields::Image { .. } => self.image(inst, guard),
            Fields::Vintrp { .. } | Fields::Exp { .. } => Err("a graphics instruction"),
        }
    }

    // ---- operands -------------------------------------------------------

    /// Operand `op` of `inst` as a dword (`k`: which dword of a range).
    pub(super) fn operand(&mut self, inst: &Inst, op: &Operand, k: u8) -> Result<Id, Why> {
        match *op {
            Operand::Scalar { code: NULL, .. } => Ok(self.c_u32(0)),
            Operand::Scalar { code, .. } => {
                let v = inst.read(Reg::S(code + k)).ok_or("an unread operand")?;
                self.data(v)
            }
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg + k)).ok_or("an unread operand")?;
                self.data(v)
            }
            Operand::Const(253) => {
                let v = inst.read(Reg::Scc).ok_or("an unread SCC")?;
                let c = self.get(Key::Scc(v))?;
                Ok(self.bit(c))
            }
            Operand::Const(c) => {
                let x = inline(c).ok_or("a special operand (vccz, execz, lds_direct)")?;
                // The high dword of a 64-bit integer constant is its sign.
                Ok(self.c_u32(if k == 0 {
                    x
                } else if (x as i32) < 0 && c < 240 {
                    u32::MAX
                } else {
                    0
                }))
            }
            Operand::Literal(x) => Ok(self.c_u32(if k == 0 { x } else { 0 })),
            Operand::Attr { .. } => Err("an attribute operand"),
        }
    }

    /// The lane's bit of a lane-mask operand.
    fn mask_operand(&mut self, inst: &Inst, op: &Operand) -> Result<Id, Why> {
        match *op {
            Operand::Scalar { code, .. } if code != NULL => {
                let v = inst.read(Reg::S(code)).ok_or("an unread mask")?;
                if let Some(&b) = self.st.masks.get(&v) {
                    return self.eval(b);
                }
                if let Some(&(_, _)) = self.ids.get(&Key::Bit(v)) {
                    return self.get(Key::Bit(v));
                }
                let x = self.data(v)?;
                Ok(self.lane_bit(x))
            }
            _ => {
                let x = self.operand(inst, op, 0)?;
                Ok(self.lane_bit(x))
            }
        }
    }

    /// VALU source `k` as a dword: SDWA selection, DPP on source 0.
    fn src(&mut self, inst: &Inst, k: usize) -> Result<Id, Why> {
        let v = valu(inst);
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let mut x = self.operand(inst, &op, 0)?;
        if k == 0
            && let Some(dpp) = v.dpp
        {
            x = self.dpp(inst, x, dpp)?;
        }
        if let Some(s) = v.sdwa {
            let sel = *s.src_sel.get(k).unwrap_or(&6);
            if sel < 6 {
                x = self.select_bits(x, sel, s.sext >> k & 1 != 0);
            }
        }
        Ok(x)
    }

    fn select_bits(&mut self, x: Id, sel: u8, sext: bool) -> Id {
        let (width, at) = if sel < 4 {
            (8u32, 8 * u32::from(sel))
        } else {
            (16, 16 * u32::from(sel - 4))
        };
        let left = self.c_u32(32 - width - at);
        let t = self.u(op::SHIFT_LEFT_LOGICAL, x, left);
        let right = self.c_u32(32 - width);
        self.u(
            if sext {
                op::SHIFT_RIGHT_ARITHMETIC
            } else {
                op::SHIFT_RIGHT_LOGICAL
            },
            t,
            right,
        )
    }

    /// VALU source `k` as an f32, with abs and neg.
    fn fsrc(&mut self, inst: &Inst, k: usize) -> Result<Id, Why> {
        let x = self.src(inst, k)?;
        let mut f = self.as_f(x);
        let v = valu(inst);
        if v.abs >> k & 1 != 0 {
            f = self.ext(self.t.f32_, glsl::F_ABS, &[f]);
        }
        if v.neg >> k & 1 != 0 {
            f = self.i(op::F_NEGATE, self.t.f32_, &[f]);
        }
        Ok(f)
    }

    /// An integer source: modifiers are refused.
    fn isrc(&mut self, inst: &Inst, k: usize) -> Result<Id, Why> {
        let v = valu(inst);
        if (v.abs | v.neg) >> k & 1 != 0 && v.sdwa.is_none() {
            return Err("integer operand modifiers");
        }
        self.src(inst, k)
    }

    /// Writes `x` to the VGPR destination dword `k` (old value where the guard fails).
    fn write_v(&mut self, inst: &Inst, k: u8, x: Id, guard: Option<Id>) -> Result<(), Why> {
        let v = valu_or_dst(inst).ok_or("a destination")?;
        let r = nth(v, k);
        let value = inst.write(r).ok_or("an unwritten destination")?;
        let x = match guard {
            Some(g) => {
                let old = match inst.read(r) {
                    Some(o) => self.data(o)?,
                    None => self.c_u32(0),
                };
                self.sel(self.t.u32_, g, x, old)
            }
            None => x,
        };
        self.define(Key::Data(value), x);
        Ok(())
    }

    /// The VALU result as written: SDWA placement, then [`Self::write_v`].
    fn out(&mut self, inst: &Inst, x: Id, guard: Option<Id>) -> Result<(), Why> {
        let v = valu(inst);
        let mut x = x;
        if let Some(s) = v.sdwa
            && s.dst_sel < 6
        {
            let (width, at) = if s.dst_sel < 4 {
                (8u32, 8 * u32::from(s.dst_sel))
            } else {
                (16, 16 * u32::from(s.dst_sel - 4))
            };
            let mask = ((1u64 << width) - 1) as u32;
            let m = self.c_u32(mask);
            let low = self.u(op::BITWISE_AND, x, m);
            let sh = self.c_u32(at);
            let placed = self.u(op::SHIFT_LEFT_LOGICAL, low, sh);
            x = match s.dst_unused {
                2 => {
                    let r = valu_or_dst(inst).ok_or("a destination")?;
                    let old = match inst.read(r) {
                        Some(o) => self.data(o)?,
                        None => self.c_u32(0),
                    };
                    let keep = self.c_u32(!(mask << at));
                    let kept = self.u(op::BITWISE_AND, old, keep);
                    self.u(op::BITWISE_OR, kept, placed)
                }
                1 => {
                    let l = self.c_u32(32 - width - at);
                    let t = self.u(op::SHIFT_LEFT_LOGICAL, x, l);
                    let r = self.c_u32(32 - width);
                    let s = self.u(op::SHIFT_RIGHT_ARITHMETIC, t, r);
                    self.u(op::SHIFT_LEFT_LOGICAL, s, sh)
                }
                _ => placed,
            };
        }
        self.write_v(inst, 0, x, guard)
    }

    /// A float result: output modifier and clamp, then [`Self::out`].
    fn fout(&mut self, inst: &Inst, f: Id, guard: Option<Id>) -> Result<(), Why> {
        let v = valu(inst);
        let mut f = f;
        match v.omod {
            1 => {
                f = {
                    let k = self.c_f32(2.0);
                    self.f(op::F_MUL, f, k)
                }
            }
            2 => {
                f = {
                    let k = self.c_f32(4.0);
                    self.f(op::F_MUL, f, k)
                }
            }
            3 => {
                f = {
                    let k = self.c_f32(0.5);
                    self.f(op::F_MUL, f, k)
                }
            }
            _ => {}
        }
        if v.clamp {
            let (z, o) = (self.c_f32(0.0), self.c_f32(1.0));
            f = self.ext(self.t.f32_, glsl::N_CLAMP, &[f, z, o]);
        }
        let x = self.as_u(f);
        self.out(inst, x, guard)
    }

    /// Defines every lane-mask value `inst` writes (SGPRs, VCC, EXEC) as `c`.
    fn write_bits(&mut self, inst: &Inst, which: Option<&Operand>, c: Id) {
        let regs: Vec<(Reg, larp_shader::ir::Value)> = inst.writes.clone();
        for (r, v) in regs {
            if let Reg::S(s) = r {
                let wanted = match which {
                    Some(&Operand::Scalar { code, dwords }) => s >= code && s < code + dwords,
                    _ => true,
                };
                if wanted {
                    self.define(Key::Bit(v), c);
                }
            }
        }
    }

    // ---- lanes ----------------------------------------------------------

    fn shuffle(&mut self, x: Id, lane: Id) -> Id {
        self.stats.subgroup_ops += 1;
        let s = self.scope_subgroup();
        self.i(op::GROUP_NON_UNIFORM_SHUFFLE, self.t.u32_, &[s, x, lane])
    }

    /// DPP on source 0: the value of the lane it names, or (out of the row,
    /// bound_ctrl) zero, or the destination's old value.
    fn dpp(&mut self, inst: &Inst, x: Id, dpp: Dpp) -> Result<Id, Why> {
        let lane = self.lane;
        let k = |e: &mut Self, v: u32| e.c_u32(v);
        let (src_lane, valid, bound) = match dpp {
            Dpp::Lanes { sel, .. } => {
                let seven = k(self, 7);
                let within = self.u(op::BITWISE_AND, lane, seven);
                let three = k(self, 3);
                let sh = self.u(op::I_MUL, within, three);
                let selc = k(self, sel);
                let s = self.u(op::SHIFT_RIGHT_LOGICAL, selc, sh);
                let s = self.u(op::BITWISE_AND, s, seven);
                let not7 = k(self, !7);
                let base = self.u(op::BITWISE_AND, lane, not7);
                (self.u(op::BITWISE_OR, base, s), self.c_bool(true), false)
            }
            Dpp::Row {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                ..
            } => {
                if row_mask & 3 != 3 || bank_mask != 0xF {
                    return Err("a DPP row or bank mask");
                }
                let f = k(self, 15);
                let within = self.u(op::BITWISE_AND, lane, f);
                let nf = k(self, !15);
                let row = self.u(op::BITWISE_AND, lane, nf);
                let c = u32::from(ctrl);
                let (w, valid) = match c {
                    0x000..=0x0FF => {
                        let three = k(self, 3);
                        let q = self.u(op::BITWISE_AND, lane, three);
                        let two = k(self, 2);
                        let sh = self.u(op::SHIFT_LEFT_LOGICAL, q, two);
                        let _ = sh;
                        let sh = self.u(op::I_MUL, q, two);
                        let cc = k(self, c);
                        let pick = self.u(op::SHIFT_RIGHT_LOGICAL, cc, sh);
                        let pick = self.u(op::BITWISE_AND, pick, three);
                        let nq = k(self, !3);
                        let qb = self.u(op::BITWISE_AND, within, nq);
                        (self.u(op::BITWISE_OR, qb, pick), self.c_bool(true))
                    }
                    0x101..=0x10F | 0x111..=0x11F => {
                        let n = k(self, c & 15);
                        let (w, valid) = if c < 0x110 {
                            let w = self.u(op::I_ADD, within, n);
                            let l = k(self, 16);
                            (w, self.cmp(op::U_LESS_THAN, w, l))
                        } else {
                            let w = self.u(op::I_SUB, within, n);
                            (w, self.cmp(op::U_GREATER_THAN_EQUAL, within, n))
                        };
                        let w = self.u(op::BITWISE_AND, w, f);
                        (w, valid)
                    }
                    0x121..=0x12F => {
                        let n = k(self, 16 - (c & 15));
                        let w = self.u(op::I_ADD, within, n);
                        (self.u(op::BITWISE_AND, w, f), self.c_bool(true))
                    }
                    0x140 => (self.u(op::BITWISE_XOR, within, f), self.c_bool(true)),
                    0x141 => {
                        let s = k(self, 7);
                        (self.u(op::BITWISE_XOR, within, s), self.c_bool(true))
                    }
                    0x150..=0x15F => (k(self, c & 15), self.c_bool(true)),
                    0x160..=0x16F => {
                        let m = k(self, c & 15);
                        (self.u(op::BITWISE_XOR, within, m), self.c_bool(true))
                    }
                    _ => return Err("a DPP control"),
                };
                (self.u(op::BITWISE_OR, row, w), valid, bound_ctrl)
            }
        };
        let fetched = self.shuffle(x, src_lane);
        let otherwise = if bound {
            self.c_u32(0)
        } else {
            // Writes are disabled for the lane: its destination keeps its value.
            let r = valu_or_dst(inst).ok_or("a destination")?;
            match inst.read(r) {
                Some(o) => self.data(o)?,
                None => self.c_u32(0),
            }
        };
        Ok(self.sel(self.t.u32_, valid, fetched, otherwise))
    }

    // ---- scalar program control ----------------------------------------

    fn sopp(&mut self, name: &'static str, imm: u16) -> Result<(), Why> {
        match name {
            "s_barrier" => {
                let w = self.c_u32(sb::SCOPE_WORKGROUP);
                let sem = self.c_u32(sb::SEMANTICS_WORKGROUP);
                self.body.put(op::CONTROL_BARRIER, &[w, w, sem]);
                Ok(())
            }
            n if n.starts_with("s_cbranch") || n == "s_branch" || n.starts_with("s_endpgm") => {
                Ok(())
            }
            "s_setprio" | "s_sleep" | "s_icache_inv" | "s_ttracedata" | "s_code_end" | "s_nop"
            | "s_clause" => Ok(()),
            // MODE bits 3:0 (rounding) and 7:4 (denormals).
            "s_round_mode" => self.mode_write(0, 4, u32::from(imm)),
            "s_denorm_mode" => self.mode_write(4, 4, u32::from(imm)),
            _ => Err(name),
        }
    }

    /// A write of MODE bits `off..off + size` with `x`. Every program starts in FLOAT_MODE
    /// 0xC0 (`larp-shader` `emit/lower.rs` `round16`: rounding to nearest even everywhere, f32
    /// denormals flushed, f16/f64 denormals kept), which the entry point's float-control
    /// execution modes declare; a write that keeps it is exact as nothing, one that changes
    /// the rounding or denormals (or touches MODE bits past them) is refused.
    fn mode_write(&mut self, off: u32, size: u32, x: u32) -> Result<(), Why> {
        if off + size > 8 {
            return Err("a MODE write past the float rounding and denormal fields");
        }
        let mask = ((1u32 << size) - 1) << off;
        if (x << off ^ FLOAT_MODE) & mask != 0 {
            return Err("a float mode change (rounding or denormals)");
        }
        self.stats.mode_writes += 1;
        Ok(())
    }

    // ---- scalar ALU -------------------------------------------------------

    fn sop(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        if name == "s_getpc_b64" {
            // The next instruction's title address: the program's code address (push
            // constant) plus its offset. Scalar loads of the code's constant table do not read
            // it (`compute::code_constants`).
            let Some(Operand::Scalar { code: d, .. }) = dst else {
                return Err(name);
            };
            let m = self.c_u32(3);
            let at = self.i(op::ACCESS_CHAIN, self.t.push_u64, &[self.push, m]);
            let base = self.i(op::LOAD, self.t.u64_, &[at]);
            let off = self.c_u64(inst.machine.offset as u64 + 4);
            let pc = self.add64(base, off);
            let pc = self.i(op::BITCAST, self.t.v2u32, &[pc]);
            for k in 0..2u8 {
                if let Some(v) = inst.write(Reg::S(d + k)) {
                    let w = self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[pc, u32::from(k)]);
                    self.define(Key::Data(v), w);
                }
            }
            return Ok(());
        }
        if matches!(name, "s_setreg_imm32_b32" | "s_setreg_b32") {
            let h = u32::from(imm.ok_or("a hardware register write")?);
            let (id, off, size) = (h & 0x3F, h >> 6 & 0x1F, (h >> 11 & 0x1F) + 1);
            return match id {
                // FLAT_SCRATCH_LO/HI: the scratch base, for scratch this translation refuses.
                20 | 21 => Ok(()),
                1 => {
                    let x = match src.first() {
                        Some(Operand::Literal(x)) => *x,
                        Some(Operand::Scalar { code, .. }) => inst
                            .read(Reg::S(*code))
                            .and_then(|v| self.constants.get(&v).copied())
                            .ok_or("a float mode set from a register")?,
                        _ => return Err("a float mode set from a register"),
                    };
                    self.mode_write(off, size, x)
                }
                _ => Err("a hardware register write"),
            };
        }
        // Mask logic: the lane form already holds its result as lane bits.
        // EXEC is implicit in the lane form (guards and reached flags).
        let written: Vec<_> = inst
            .writes
            .iter()
            .filter(|w| matches!(w.0, Reg::S(_)))
            .filter(|w| !matches!(w.0, Reg::S(126 | 127)) && !self.st.masks.contains_key(&w.1))
            .collect();
        if written.is_empty() && inst.writes.iter().any(|w| matches!(w.0, Reg::S(_))) {
            if let Some(scc) = inst.write(Reg::Scc) {
                // "Some lane has it": made where the lane form can say it; a read of one it
                // cannot is refused at the read ("a value read before it is made").
                if let Some(&b) = self.st.scc_some.get(&scc)
                    && let Ok(c) = self.eval(b)
                {
                    let s = self.scope_subgroup();
                    let any = self.i(op::GROUP_NON_UNIFORM_ANY, self.t.bool_, &[s, c]);
                    self.stats.subgroup_ops += 1;
                    self.define(Key::Scc(scc), any);
                }
            }
            return Ok(());
        }
        let s = |e: &mut Self, k: usize, d: u8| -> Result<Id, Why> {
            let o = *src.get(k).ok_or("a missing operand")?;
            e.operand(inst, &o, d)
        };
        let sext16 = |x: u16| x as i16 as i32 as u32;
        let out1 = |e: &mut Self, x: Id| -> Result<(), Why> {
            // A null destination is written nowhere.
            if let Some(v) = dst.as_ref().and_then(first).and_then(|d| inst.write(d)) {
                e.define(Key::Data(v), x);
            }
            Ok(())
        };
        let scc = |e: &mut Self, c: Id| {
            if let Some(v) = inst.write(Reg::Scc) {
                e.define(Key::Scc(v), c);
            }
        };
        let scc_nz = |e: &mut Self, x: Id| {
            let c = e.nonzero(x);
            if let Some(v) = inst.write(Reg::Scc) {
                e.define(Key::Scc(v), c);
            }
        };
        let scc_in = |e: &mut Self| -> Result<Id, Why> {
            let v = inst.read(Reg::Scc).ok_or("an unread SCC")?;
            e.get(Key::Scc(v))
        };
        let wide = name.ends_with("_b64");
        let bitwise = |n: &str| -> Option<(u16, bool, bool)> {
            // (opcode, invert source 1, invert result)
            Some(match n {
                "and" => (op::BITWISE_AND, false, false),
                "or" => (op::BITWISE_OR, false, false),
                "xor" => (op::BITWISE_XOR, false, false),
                "andn2" => (op::BITWISE_AND, true, false),
                "orn2" => (op::BITWISE_OR, true, false),
                "nand" => (op::BITWISE_AND, false, true),
                "nor" => (op::BITWISE_OR, false, true),
                "xnor" => (op::BITWISE_XOR, false, true),
                _ => return None,
            })
        };
        let stem = name
            .trim_start_matches("s_")
            .trim_end_matches("_b32")
            .trim_end_matches("_b64");
        if let Some((opc, inv1, invr)) = bitwise(stem) {
            let mut any = None;
            for d in 0..if wide { 2 } else { 1 } {
                let a = s(self, 0, d)?;
                let mut b = s(self, 1, d)?;
                if inv1 {
                    b = self.i(op::NOT, self.t.u32_, &[b]);
                }
                let mut x = self.u(opc, a, b);
                if invr {
                    x = self.i(op::NOT, self.t.u32_, &[x]);
                }
                if let Some(v) = dst
                    .as_ref()
                    .and_then(first)
                    .and_then(|dr| inst.write(nth(dr, d)))
                {
                    self.define(Key::Data(v), x);
                }
                any = Some(match any {
                    None => x,
                    Some(p) => self.u(op::BITWISE_OR, p, x),
                });
            }
            scc_nz(self, any.expect("one dword"));
            return Ok(());
        }
        match name {
            "s_mov_b32" | "s_mov_b64" | "s_cmov_b32" | "s_cmov_b64" => {
                let Some(dr) = dst.as_ref().and_then(first) else {
                    return Ok(());
                };
                for d in 0..if wide { 2 } else { 1 } {
                    let mut x = s(self, 0, d)?;
                    if name.starts_with("s_cmov") {
                        let c = scc_in(self)?;
                        let old = match inst.read(nth(dr, d)) {
                            Some(o) => self.data(o)?,
                            None => self.c_u32(0),
                        };
                        x = self.sel(self.t.u32_, c, x, old);
                    }
                    if let Some(v) = inst.write(nth(dr, d)) {
                        self.define(Key::Data(v), x);
                    }
                }
            }
            "s_movk_i32" => {
                let x = self.c_u32(sext16(imm.ok_or("an immediate")?));
                out1(self, x)?;
            }
            "s_not_b32" => {
                let a = s(self, 0, 0)?;
                let x = self.i(op::NOT, self.t.u32_, &[a]);
                out1(self, x)?;
                scc_nz(self, x);
            }
            "s_add_u32" | "s_addc_u32" | "s_sub_u32" | "s_subb_u32" => {
                let (a, b) = (s(self, 0, 0)?, s(self, 1, 0)?);
                let add = name.starts_with("s_add");
                let x = self.u(if add { op::I_ADD } else { op::I_SUB }, a, b);
                let mut carry = if add {
                    self.cmp(op::U_LESS_THAN, x, a)
                } else {
                    self.cmp(op::U_LESS_THAN, a, b)
                };
                let x = if name.ends_with("c_u32") || name.ends_with("b_u32") {
                    let cin = scc_in(self)?;
                    let ci = self.bit(cin);
                    let y = self.u(if add { op::I_ADD } else { op::I_SUB }, x, ci);
                    let c2 = if add {
                        self.cmp(op::U_LESS_THAN, y, x)
                    } else {
                        self.cmp(op::U_LESS_THAN, x, ci)
                    };
                    carry = self.or(carry, c2);
                    y
                } else {
                    x
                };
                out1(self, x)?;
                scc(self, carry);
            }
            "s_add_i32" | "s_sub_i32" => {
                let (a, b) = (s(self, 0, 0)?, s(self, 1, 0)?);
                let add = name == "s_add_i32";
                let x = self.u(if add { op::I_ADD } else { op::I_SUB }, a, b);
                // Signed overflow: the operands' signs (equal for add, different for sub) differ from the result's.
                let ab = self.u(op::BITWISE_XOR, a, b);
                let ax = self.u(op::BITWISE_XOR, a, x);
                let ab = if add {
                    self.i(op::NOT, self.t.u32_, &[ab])
                } else {
                    ab
                };
                let o = self.u(op::BITWISE_AND, ab, ax);
                let z = self.c_u32(0);
                let ov = self.cmp(op::S_LESS_THAN, o, z);
                out1(self, x)?;
                scc(self, ov);
            }
            "s_addk_i32" | "s_mulk_i32" => {
                let d = dst.as_ref().and_then(first).ok_or("a destination")?;
                let old = inst.read(d).ok_or("an unread destination")?;
                let a = self.data(old)?;
                let k = self.c_u32(sext16(imm.ok_or("an immediate")?));
                if name == "s_addk_i32" {
                    let x = self.u(op::I_ADD, a, k);
                    let ab = self.u(op::BITWISE_XOR, a, k);
                    let ax = self.u(op::BITWISE_XOR, a, x);
                    let nab = self.i(op::NOT, self.t.u32_, &[ab]);
                    let o = self.u(op::BITWISE_AND, nab, ax);
                    let z = self.c_u32(0);
                    let ov = self.cmp(op::S_LESS_THAN, o, z);
                    out1(self, x)?;
                    scc(self, ov);
                } else {
                    let x = self.u(op::I_MUL, a, k);
                    out1(self, x)?;
                }
            }
            "s_mul_i32" => {
                let (a, b) = (s(self, 0, 0)?, s(self, 1, 0)?);
                let x = self.u(op::I_MUL, a, b);
                out1(self, x)?;
            }
            "s_mul_hi_u32" | "s_mul_hi_i32" => {
                let (a, b) = (s(self, 0, 0)?, s(self, 1, 0)?);
                let x = self.mul_hi(a, b, name.ends_with("i32"));
                out1(self, x)?;
            }
            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
                let (a, b) = (s(self, 0, 0)?, s(self, 1, 0)?);
                let m = self.c_u32(31);
                let b = self.u(op::BITWISE_AND, b, m);
                let opc = match name {
                    "s_lshl_b32" => op::SHIFT_LEFT_LOGICAL,
                    "s_lshr_b32" => op::SHIFT_RIGHT_LOGICAL,
                    _ => op::SHIFT_RIGHT_ARITHMETIC,
                };
                let x = self.u(opc, a, b);
                out1(self, x)?;
                scc_nz(self, x);
            }
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let (a, b) = (s(self, 0, 0)?, s(self, 1, 0)?);
                let n = u32::from(name.as_bytes()[6] - b'0');
                let k = self.c_u32(n);
                let t = self.u(op::SHIFT_LEFT_LOGICAL, a, k);
                let x = self.u(op::I_ADD, t, b);
                let c1 = self.c_u32(u32::MAX >> n);
                let lost = self.cmp(op::U_GREATER_THAN, a, c1);
                let wrap = self.cmp(op::U_LESS_THAN, x, t);
                let c = self.or(lost, wrap);
                out1(self, x)?;
                scc(self, c);
            }
            "s_bfe_u32" | "s_bfe_i32" => {
                let (a, b) = (s(self, 0, 0)?, s(self, 1, 0)?);
                let m = self.c_u32(31);
                let off = self.u(op::BITWISE_AND, b, m);
                let sixteen = self.c_u32(16);
                let w = self.u(op::SHIFT_RIGHT_LOGICAL, b, sixteen);
                let m7 = self.c_u32(0x7F);
                let w = self.u(op::BITWISE_AND, w, m7);
                let x = self.bfe(a, off, w, name.ends_with("i32"));
                out1(self, x)?;
                scc_nz(self, x);
            }
            "s_bfm_b32" => {
                let (a, b) = (s(self, 0, 0)?, s(self, 1, 0)?);
                let x = self.bfm(a, b);
                out1(self, x)?;
            }
            "s_cselect_b32" | "s_cselect_b64" => {
                let c = scc_in(self)?;
                let dr = dst.as_ref().and_then(first).ok_or("a destination")?;
                for d in 0..if wide { 2 } else { 1 } {
                    let (a, b) = (s(self, 0, d)?, s(self, 1, d)?);
                    let x = self.sel(self.t.u32_, c, a, b);
                    if let Some(v) = inst.write(nth(dr, d)) {
                        self.define(Key::Data(v), x);
                    }
                }
            }
            n if n.starts_with("s_cmp_") || n.starts_with("s_cmpk_") => {
                let a = s(self, 0, 0)?;
                let b = if n.starts_with("s_cmpk_") {
                    let k = imm.ok_or("an immediate")?;
                    self.c_u32(if n.ends_with("i32") {
                        sext16(k)
                    } else {
                        u32::from(k)
                    })
                } else {
                    s(self, 1, 0)?
                };
                let signed = n.ends_with("i32");
                let rel = n.trim_start_matches("s_cmp_").trim_start_matches("s_cmpk_");
                let rel = &rel[..rel.len() - 4];
                let opc = match (rel, signed) {
                    ("eq", _) => op::I_EQUAL,
                    ("lg", _) => op::I_NOT_EQUAL,
                    ("gt", false) => op::U_GREATER_THAN,
                    ("ge", false) => op::U_GREATER_THAN_EQUAL,
                    ("lt", false) => op::U_LESS_THAN,
                    ("le", false) => op::U_LESS_THAN_EQUAL,
                    ("gt", true) => op::S_GREATER_THAN,
                    ("ge", true) => op::S_GREATER_THAN_EQUAL,
                    ("lt", true) => op::S_LESS_THAN,
                    ("le", true) => op::S_LESS_THAN_EQUAL,
                    _ => return Err("a scalar compare"),
                };
                let c = self.cmp(opc, a, b);
                scc(self, c);
            }
            "s_bitcmp0_b32" | "s_bitcmp1_b32" => {
                let (a, b) = (s(self, 0, 0)?, s(self, 1, 0)?);
                let m = self.c_u32(31);
                let b = self.u(op::BITWISE_AND, b, m);
                let t = self.u(op::SHIFT_RIGHT_LOGICAL, a, b);
                let one = self.c_u32(1);
                let t = self.u(op::BITWISE_AND, t, one);
                let set = self.nonzero(t);
                let c = if name == "s_bitcmp1_b32" {
                    set
                } else {
                    self.not(set)
                };
                scc(self, c);
            }
            "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" => {
                let (a, b) = (s(self, 0, 0)?, s(self, 1, 0)?);
                let (g, c) = match name {
                    "s_min_u32" => (glsl::U_MIN, op::U_LESS_THAN),
                    "s_max_u32" => (glsl::U_MAX, op::U_GREATER_THAN),
                    "s_min_i32" => (glsl::S_MIN, op::S_LESS_THAN),
                    _ => (glsl::S_MAX, op::S_GREATER_THAN),
                };
                let x = self.ext(self.t.u32_, g, &[a, b]);
                let first_chosen = self.cmp(c, a, b);
                out1(self, x)?;
                scc(self, first_chosen);
            }
            "s_abs_i32" => {
                let a = s(self, 0, 0)?;
                let z = self.c_u32(0);
                let neg = self.u(op::I_SUB, z, a);
                let lt = self.cmp(op::S_LESS_THAN, a, z);
                let x = self.sel(self.t.u32_, lt, neg, a);
                out1(self, x)?;
                scc_nz(self, x);
            }
            "s_sext_i32_i8" | "s_sext_i32_i16" => {
                let a = s(self, 0, 0)?;
                let x = self.select_bits(a, if name.ends_with("i8") { 0 } else { 4 }, true);
                out1(self, x)?;
            }
            "s_bcnt1_i32_b32" | "s_bcnt1_i32_b64" => {
                let mut x = {
                    let a = s(self, 0, 0)?;
                    self.u_un(op::BIT_COUNT, a)
                };
                if wide {
                    let a = s(self, 0, 1)?;
                    let y = self.u_un(op::BIT_COUNT, a);
                    x = self.u(op::I_ADD, x, y);
                }
                out1(self, x)?;
                scc_nz(self, x);
            }
            "s_ff1_i32_b32" => {
                let a = s(self, 0, 0)?;
                let x = self.ext(self.t.u32_, glsl::FIND_I_LSB, &[a]);
                out1(self, x)?;
            }
            "s_flbit_i32_b32" => {
                let a = s(self, 0, 0)?;
                let x = self.ffbh(a);
                out1(self, x)?;
            }
            "s_brev_b32" => {
                let a = s(self, 0, 0)?;
                let x = self.u_un(op::BIT_REVERSE, a);
                out1(self, x)?;
            }
            "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hh_b32_b16"
            | "s_pack_hl_b32_b16" => {
                let (a, b) = (s(self, 0, 0)?, s(self, 1, 0)?);
                let f = self.c_u32(0xFFFF);
                let sixteen = self.c_u32(16);
                let hi_a = name.as_bytes()[7] == b'h';
                let hi_b = name.as_bytes()[8] == b'h';
                let lo = if hi_a {
                    self.u(op::SHIFT_RIGHT_LOGICAL, a, sixteen)
                } else {
                    self.u(op::BITWISE_AND, a, f)
                };
                let hi = if hi_b {
                    let ff = self.c_u32(0xFFFF_0000);
                    self.u(op::BITWISE_AND, b, ff)
                } else {
                    self.u(op::SHIFT_LEFT_LOGICAL, b, sixteen)
                };
                let x = self.u(op::BITWISE_OR, lo, hi);
                out1(self, x)?;
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let d = dst.as_ref().and_then(first).ok_or("a destination")?;
                let old = match inst.read(d) {
                    Some(o) => self.data(o)?,
                    None => self.c_u32(0),
                };
                let n = s(self, 0, 0)?;
                let m = self.c_u32(31);
                let n = self.u(op::BITWISE_AND, n, m);
                let one = self.c_u32(1);
                let bit = self.u(op::SHIFT_LEFT_LOGICAL, one, n);
                let x = if name == "s_bitset1_b32" {
                    self.u(op::BITWISE_OR, old, bit)
                } else {
                    let nb = self.u_un(op::NOT, bit);
                    self.u(op::BITWISE_AND, old, nb)
                };
                out1(self, x)?;
            }
            "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                let (lo, hi) = (s(self, 0, 0)?, s(self, 0, 1)?);
                let n = s(self, 1, 0)?;
                let m = self.c_u32(63);
                let n = self.u(op::BITWISE_AND, n, m);
                let n = self.i(op::U_CONVERT, self.t.u64_, &[n]);
                let x = self.addr64(lo, hi);
                let opc = match name {
                    "s_lshl_b64" => op::SHIFT_LEFT_LOGICAL,
                    "s_lshr_b64" => op::SHIFT_RIGHT_LOGICAL,
                    _ => op::SHIFT_RIGHT_ARITHMETIC,
                };
                let r = self.i(opc, self.t.u64_, &[x, n]);
                let z = self.c_u64(0);
                let nz = self.i(op::I_NOT_EQUAL, self.t.bool_, &[r, z]);
                let v = self.i(op::BITCAST, self.t.v2u32, &[r]);
                let dr = dst.as_ref().and_then(first).ok_or("a destination")?;
                for d in 0..2u8 {
                    let w = self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[v, u32::from(d)]);
                    if let Some(val) = inst.write(nth(dr, d)) {
                        self.define(Key::Data(val), w);
                    }
                }
                scc(self, nz);
            }
            "s_absdiff_i32" => {
                let (a, b) = (s(self, 0, 0)?, s(self, 1, 0)?);
                let d = self.u(op::I_SUB, a, b);
                let e = self.u(op::I_SUB, b, a);
                let gt = self.cmp(op::S_GREATER_THAN, a, b);
                let x = self.sel(self.t.u32_, gt, d, e);
                out1(self, x)?;
                scc_nz(self, x);
            }
            _ => return Err(name),
        }
        Ok(())
    }

    pub(super) fn u_un(&mut self, opcode: u16, a: Id) -> Id {
        self.i(opcode, self.t.u32_, &[a])
    }

    fn mul_hi(&mut self, a: Id, b: Id, signed: bool) -> Id {
        let st = self.m.type_struct_shared(&[self.t.u32_, self.t.u32_]);
        let r = self.i(
            if signed {
                op::S_MUL_EXTENDED
            } else {
                op::U_MUL_EXTENDED
            },
            st,
            &[a, b],
        );
        self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[r, 1])
    }

    /// Bits `off`.. of `a`, `w` of them (0 for none), as the hardware's BFE.
    fn bfe(&mut self, a: Id, off: Id, w: Id, signed: bool) -> Id {
        let z = self.c_u32(0);
        let t32 = self.c_u32(32);
        let shifted = self.u(
            if signed {
                op::SHIFT_RIGHT_ARITHMETIC
            } else {
                op::SHIFT_RIGHT_LOGICAL
            },
            a,
            off,
        );
        let wide = self.cmp(op::U_GREATER_THAN_EQUAL, w, t32);
        let left = self.u(op::I_SUB, t32, w);
        let one = self.c_u32(1);
        let k31 = self.c_u32(31);
        let lclamp = self.ext(self.t.u32_, glsl::U_MIN, &[left, k31]);
        let _ = one;
        let up = self.u(op::SHIFT_LEFT_LOGICAL, shifted, lclamp);
        let down = self.u(
            if signed {
                op::SHIFT_RIGHT_ARITHMETIC
            } else {
                op::SHIFT_RIGHT_LOGICAL
            },
            up,
            lclamp,
        );
        let x = self.sel(self.t.u32_, wide, shifted, down);
        let none = self.cmp(op::I_EQUAL, w, z);
        // Past the top: as many bits as there are.
        let end = self.u(op::I_ADD, off, w);
        let past = self.cmp(op::U_GREATER_THAN, end, t32);
        let x = self.sel(self.t.u32_, past, shifted, x);
        self.sel(self.t.u32_, none, z, x)
    }

    /// `((1 << (a & 31)) - 1) << (b & 31)`.
    fn bfm(&mut self, a: Id, b: Id) -> Id {
        let m = self.c_u32(31);
        let a = self.u(op::BITWISE_AND, a, m);
        let b = self.u(op::BITWISE_AND, b, m);
        let one = self.c_u32(1);
        let t = self.u(op::SHIFT_LEFT_LOGICAL, one, a);
        let t = self.u(op::I_SUB, t, one);
        self.u(op::SHIFT_LEFT_LOGICAL, t, b)
    }

    /// Leading zeros from the top, -1 for 0 (`v_ffbh_u32`).
    fn ffbh(&mut self, a: Id) -> Id {
        let msb = self.ext(self.t.u32_, glsl::FIND_U_MSB, &[a]);
        let k = self.c_u32(31);
        let x = self.u(op::I_SUB, k, msb);
        let z = self.c_u32(0);
        let is0 = self.cmp(op::I_EQUAL, a, z);
        let m1 = self.c_u32(u32::MAX);
        self.sel(self.t.u32_, is0, m1, x)
    }

    // ---- vector ALU -----------------------------------------------------

    /// 16-bit integer operations on the low (or `op_sel`/SDWA-selected) halves: the result's
    /// low 16 bits go to the destination's low half (or the high one `op_sel` names), the
    /// other half kept, as `larp-shader`'s `write_half` has it; SDWA places it as for 32 bits.
    fn int16(&mut self, inst: &Inst, g: Option<Id>) -> Result<(), Why> {
        let v = valu(inst).clone();
        let name = inst.name();
        if v.clamp || v.omod != 0 || v.abs != 0 || v.neg != 0 || v.dpp.is_some() {
            return Err("modifiers on a 16-bit integer operation");
        }
        let ffff = self.c_u32(0xFFFF);
        let k16 = self.c_u32(16);
        let half = |e: &mut Self, k: usize| -> Result<Id, Why> {
            let x = e.src(inst, k)?;
            let x = if v.opsel >> k & 1 != 0 {
                e.u(op::SHIFT_RIGHT_LOGICAL, x, k16)
            } else {
                x
            };
            Ok(e.u(op::BITWISE_AND, x, ffff))
        };
        let (a, b) = (half(self, 0)?, half(self, 1)?);
        let sext = |e: &mut Self, x: Id| {
            let t = e.u(op::SHIFT_LEFT_LOGICAL, x, k16);
            e.u(op::SHIFT_RIGHT_ARITHMETIC, t, k16)
        };
        let r = match name {
            "v_add_nc_u16" | "v_add_u16" => self.u(op::I_ADD, a, b),
            "v_sub_nc_u16" | "v_sub_u16" => self.u(op::I_SUB, a, b),
            "v_subrev_nc_u16" | "v_subrev_u16" => self.u(op::I_SUB, b, a),
            "v_mul_lo_u16" => self.u(op::I_MUL, a, b),
            "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" => {
                let m = self.c_u32(15);
                let n = self.u(op::BITWISE_AND, a, m);
                let (opc, x) = match name {
                    "v_lshlrev_b16" => (op::SHIFT_LEFT_LOGICAL, b),
                    "v_lshrrev_b16" => (op::SHIFT_RIGHT_LOGICAL, b),
                    _ => (op::SHIFT_RIGHT_ARITHMETIC, sext(self, b)),
                };
                self.u(opc, x, n)
            }
            _ => {
                let (a, b, f) = match name {
                    "v_max_u16" => (a, b, glsl::U_MAX),
                    "v_min_u16" => (a, b, glsl::U_MIN),
                    "v_max_i16" => (sext(self, a), sext(self, b), glsl::S_MAX),
                    _ => (sext(self, a), sext(self, b), glsl::S_MIN),
                };
                self.ext(self.t.u32_, f, &[a, b])
            }
        };
        let r = self.u(op::BITWISE_AND, r, ffff);
        if v.sdwa.is_some() {
            return self.out(inst, r, g);
        }
        let d = valu_or_dst(inst).ok_or("a destination")?;
        let old = match inst.read(d) {
            Some(o) => self.data(o)?,
            None => self.c_u32(0),
        };
        let x = if v.opsel >> 3 & 1 != 0 {
            let o = self.u(op::BITWISE_AND, old, ffff);
            let x = self.u(op::SHIFT_LEFT_LOGICAL, r, k16);
            self.u(op::BITWISE_OR, o, x)
        } else {
            let keep = self.c_u32(0xFFFF_0000);
            let o = self.u(op::BITWISE_AND, old, keep);
            self.u(op::BITWISE_OR, o, r)
        };
        self.write_v(inst, 0, x, g)
    }

    fn valu(&mut self, inst: &Inst, g: Option<Id>) -> Result<(), Why> {
        let name = inst.name();
        let v = valu(inst).clone();
        if name.starts_with("v_cmp_") || name.starts_with("v_cmpx_") {
            return self.compare(inst, g);
        }
        if INT16.contains(&name) {
            return self.int16(inst, g);
        }
        if v.opsel != 0
            && !name.starts_with("v_pk_")
            && !name.starts_with("v_fma_mix")
            && !name.starts_with("v_cvt_f32_f16")
        {
            return Err("VOP3 operand selection");
        }
        let f2 = |e: &mut Self, opc: u16| -> Result<(), Why> {
            let (a, b) = (e.fsrc(inst, 0)?, e.fsrc(inst, 1)?);
            let r = e.f(opc, a, b);
            e.fout(inst, r, g)
        };
        let f2r = |e: &mut Self, opc: u16| -> Result<(), Why> {
            let (a, b) = (e.fsrc(inst, 0)?, e.fsrc(inst, 1)?);
            let r = e.f(opc, b, a);
            e.fout(inst, r, g)
        };
        let fx = |e: &mut Self, x: u32, n: usize| -> Result<(), Why> {
            let mut a = Vec::new();
            for k in 0..n {
                a.push(e.fsrc(inst, k)?);
            }
            let r = e.ext(e.t.f32_, x, &a);
            e.fout(inst, r, g)
        };
        let u2 = |e: &mut Self, opc: u16, rev: bool| -> Result<(), Why> {
            let (a, b) = (e.isrc(inst, 0)?, e.isrc(inst, 1)?);
            let r = if rev { e.u(opc, b, a) } else { e.u(opc, a, b) };
            e.out(inst, r, g)
        };
        let shift = |e: &mut Self, opc: u16, rev: bool| -> Result<(), Why> {
            let (a, b) = (e.isrc(inst, 0)?, e.isrc(inst, 1)?);
            let (x, n) = if rev { (b, a) } else { (a, b) };
            let m = e.c_u32(31);
            let n = e.u(op::BITWISE_AND, n, m);
            let r = e.u(opc, x, n);
            e.out(inst, r, g)
        };
        let ux = |e: &mut Self, x: u32, n: usize| -> Result<(), Why> {
            let mut a = Vec::new();
            for k in 0..n {
                a.push(e.isrc(inst, k)?);
            }
            let r = e.ext(e.t.u32_, x, &a);
            e.out(inst, r, g)
        };
        match name {
            "v_nop" => {}
            "v_mov_b32" => {
                let x = self.src(inst, 0)?;
                if v.abs | v.neg != 0 {
                    let f = self.fsrc(inst, 0)?;
                    return self.fout(inst, f, g);
                }
                self.out(inst, x, g)?;
            }
            "v_add_f32" => f2(self, op::F_ADD)?,
            "v_sub_f32" => f2(self, op::F_SUB)?,
            "v_subrev_f32" => f2r(self, op::F_SUB)?,
            "v_mul_f32" => f2(self, op::F_MUL)?,
            "v_mul_legacy_f32" => {
                let (a, b) = (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?);
                let r = self.mul_legacy(a, b);
                self.fout(inst, r, g)?;
            }
            "v_min_f32" => fx(self, glsl::N_MIN, 2)?,
            "v_max_f32" => fx(self, glsl::N_MAX, 2)?,
            "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" | "v_mad_f32" | "v_madak_f32"
            | "v_madmk_f32" => fx(self, glsl::FMA, 3)?,
            "v_mad_legacy_f32" | "v_fma_legacy_f32" => {
                let (a, b, c) = (
                    self.fsrc(inst, 0)?,
                    self.fsrc(inst, 1)?,
                    self.fsrc(inst, 2)?,
                );
                let m = self.mul_legacy(a, b);
                let r = self.f(op::F_ADD, m, c);
                self.fout(inst, r, g)?;
            }
            "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" | "v_fmac_legacy_f32" => {
                let (a, b) = (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?);
                let d = valu_or_dst(inst).ok_or("a destination")?;
                let acc = inst.read(d).ok_or("an unread accumulator")?;
                let acc = self.data(acc)?;
                let acc = self.as_f(acc);
                let r = if name.contains("legacy") {
                    let m = self.mul_legacy(a, b);
                    self.f(op::F_ADD, m, acc)
                } else {
                    self.ext(self.t.f32_, glsl::FMA, &[a, b, acc])
                };
                self.fout(inst, r, g)?;
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" => {
                let a = self.fsrc(inst, 0)?;
                let one = self.c_f32(1.0);
                let r = self.f(op::F_DIV, one, a);
                self.fout(inst, r, g)?;
            }
            "v_rsq_f32" => fx(self, glsl::INVERSE_SQRT, 1)?,
            "v_sqrt_f32" => fx(self, glsl::SQRT, 1)?,
            "v_exp_f32" => fx(self, glsl::EXP2, 1)?,
            "v_log_f32" => fx(self, glsl::LOG2, 1)?,
            "v_floor_f32" => fx(self, glsl::FLOOR, 1)?,
            "v_ceil_f32" => fx(self, glsl::CEIL, 1)?,
            "v_trunc_f32" => fx(self, glsl::TRUNC, 1)?,
            "v_rndne_f32" => fx(self, glsl::ROUND_EVEN, 1)?,
            "v_fract_f32" => fx(self, glsl::FRACT, 1)?,
            "v_sin_f32" | "v_cos_f32" => {
                let a = self.fsrc(inst, 0)?;
                let tau = self.c_f32(std::f32::consts::TAU);
                let x = self.f(op::F_MUL, a, tau);
                let r = self.ext(
                    self.t.f32_,
                    if name == "v_sin_f32" {
                        glsl::SIN
                    } else {
                        glsl::COS
                    },
                    &[x],
                );
                self.fout(inst, r, g)?;
            }
            "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
                let (x, y, z) = (
                    self.fsrc(inst, 0)?,
                    self.fsrc(inst, 1)?,
                    self.fsrc(inst, 2)?,
                );
                let ab = |e: &mut Self, f: Id| e.ext(e.t.f32_, glsl::F_ABS, &[f]);
                let (ax, ay, az) = (ab(self, x), ab(self, y), ab(self, z));
                let zx = self.cmp(op::F_ORD_GREATER_THAN_EQUAL, az, ax);
                let zy = self.cmp(op::F_ORD_GREATER_THAN_EQUAL, az, ay);
                let zmajor = self.and(zx, zy);
                let ymajor = self.cmp(op::F_ORD_GREATER_THAN_EQUAL, ay, ax);
                let zero = self.c_f32(0.0);
                let neg = |e: &mut Self, f: Id| e.i(op::F_NEGATE, e.t.f32_, &[f]);
                let lt0 = |e: &mut Self, f: Id| e.cmp(op::F_ORD_LESS_THAN, f, zero);
                let pick = |e: &mut Self, zv: Id, yv: Id, xv: Id| {
                    let t = e.sel(e.t.f32_, ymajor, yv, xv);
                    e.sel(e.t.f32_, zmajor, zv, t)
                };
                let r = match name {
                    "v_cubeid_f32" => {
                        let (zn, yn, xn) = (lt0(self, z), lt0(self, y), lt0(self, x));
                        let c = |e: &mut Self, v: f32| e.c_f32(v);
                        let (f5, f4, f3, f2, f1, f0) = (
                            c(self, 5.0),
                            c(self, 4.0),
                            c(self, 3.0),
                            c(self, 2.0),
                            c(self, 1.0),
                            c(self, 0.0),
                        );
                        let zv = self.sel(self.t.f32_, zn, f5, f4);
                        let yv = self.sel(self.t.f32_, yn, f3, f2);
                        let xv = self.sel(self.t.f32_, xn, f1, f0);
                        pick(self, zv, yv, xv)
                    }
                    "v_cubesc_f32" => {
                        let (zn, xn) = (lt0(self, z), lt0(self, x));
                        let nx = neg(self, x);
                        let nz = neg(self, z);
                        let zv = self.sel(self.t.f32_, zn, nx, x);
                        let xv = self.sel(self.t.f32_, xn, z, nz);
                        pick(self, zv, x, xv)
                    }
                    "v_cubetc_f32" => {
                        let yn = lt0(self, y);
                        let ny = neg(self, y);
                        let nz = neg(self, z);
                        let yv = self.sel(self.t.f32_, yn, nz, z);
                        pick(self, ny, yv, ny)
                    }
                    _ => {
                        let two = self.c_f32(2.0);
                        let m = pick(self, z, y, x);
                        self.f(op::F_MUL, two, m)
                    }
                };
                self.fout(inst, r, g)?;
            }
            "v_ldexp_f32" => {
                let a = self.fsrc(inst, 0)?;
                let e = self.isrc(inst, 1)?;
                let r = self.ext(self.t.f32_, glsl::LDEXP, &[a, e]);
                self.fout(inst, r, g)?;
            }
            "v_med3_f32" | "v_min3_f32" | "v_max3_f32" => {
                let (a, b, c) = (
                    self.fsrc(inst, 0)?,
                    self.fsrc(inst, 1)?,
                    self.fsrc(inst, 2)?,
                );
                let r = match name {
                    "v_min3_f32" => {
                        let t = self.ext(self.t.f32_, glsl::N_MIN, &[a, b]);
                        self.ext(self.t.f32_, glsl::N_MIN, &[t, c])
                    }
                    "v_max3_f32" => {
                        let t = self.ext(self.t.f32_, glsl::N_MAX, &[a, b]);
                        self.ext(self.t.f32_, glsl::N_MAX, &[t, c])
                    }
                    _ => {
                        let lo = self.ext(self.t.f32_, glsl::N_MIN, &[a, b]);
                        let hi = self.ext(self.t.f32_, glsl::N_MAX, &[a, b]);
                        let t = self.ext(self.t.f32_, glsl::N_MIN, &[hi, c]);
                        self.ext(self.t.f32_, glsl::N_MAX, &[lo, t])
                    }
                };
                self.fout(inst, r, g)?;
            }
            "v_div_scale_f32" => {
                let a = self.fsrc(inst, 0)?;
                let f = self.c_bool(false);
                self.write_bits(inst, v.carry.as_ref(), f);
                self.fout(inst, a, g)?;
                self.stats.approximations += 1;
            }
            "v_div_fmas_f32" => fx(self, glsl::FMA, 3)?,
            "v_div_fixup_f32" => {
                let (den, num) = (self.fsrc(inst, 1)?, self.fsrc(inst, 2)?);
                let r = self.f(op::F_DIV, num, den);
                self.fout(inst, r, g)?;
                self.stats.approximations += 1;
            }
            "v_cvt_f32_u32" | "v_cvt_f32_i32" => {
                let a = self.isrc(inst, 0)?;
                let r = self.i(
                    if name.ends_with("u32") {
                        op::CONVERT_U_TO_F
                    } else {
                        op::CONVERT_S_TO_F
                    },
                    self.t.f32_,
                    &[a],
                );
                self.fout(inst, r, g)?;
            }
            "v_cvt_u32_f32" | "v_cvt_i32_f32" | "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => {
                let mut a = self.fsrc(inst, 0)?;
                if name == "v_cvt_flr_i32_f32" {
                    a = self.ext(self.t.f32_, glsl::FLOOR, &[a]);
                } else if name == "v_cvt_rpi_i32_f32" {
                    let h = self.c_f32(0.5);
                    let t = self.f(op::F_ADD, a, h);
                    a = self.ext(self.t.f32_, glsl::FLOOR, &[t]);
                }
                let unsigned = name == "v_cvt_u32_f32";
                let (lo, hi) = if unsigned {
                    (0.0, 4_294_967_040.0)
                } else {
                    (-2_147_483_648.0, 2_147_483_520.0)
                };
                let (lo, hi) = (self.c_f32(lo), self.c_f32(hi));
                // NClamp: NaN gives the low end, as the hardware gives 0.
                let c = self.ext(self.t.f32_, glsl::N_CLAMP, &[a, lo, hi]);
                let r = self.i(
                    if unsigned {
                        op::CONVERT_F_TO_U
                    } else {
                        op::CONVERT_F_TO_S
                    },
                    self.t.u32_,
                    &[c],
                );
                let top = self.c_f32(if unsigned {
                    4_294_967_296.0
                } else {
                    2_147_483_648.0
                });
                let big = self.cmp(op::F_ORD_GREATER_THAN_EQUAL, a, top);
                let m = self.c_u32(if unsigned { u32::MAX } else { i32::MAX as u32 });
                let r = self.sel(self.t.u32_, big, m, r);
                self.out(inst, r, g)?;
            }
            "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let a = self.isrc(inst, 0)?;
                let n = u32::from(name.as_bytes()[name.len() - 1] - b'0');
                let sh = self.c_u32(8 * n);
                let t = self.u(op::SHIFT_RIGHT_LOGICAL, a, sh);
                let m = self.c_u32(0xFF);
                let t = self.u(op::BITWISE_AND, t, m);
                let r = self.i(op::CONVERT_U_TO_F, self.t.f32_, &[t]);
                self.fout(inst, r, g)?;
            }
            "v_cvt_f16_f32" => {
                let a = self.fsrc(inst, 0)?;
                let h = self.i(op::F_CONVERT, self.t.f16_, &[a]);
                let z = self.m.constant(self.t.f16_, 0);
                let p = self.i(op::COMPOSITE_CONSTRUCT, self.t.v2f16, &[h, z]);
                let r = self.as_u(p);
                self.stats.native_f16 += 1;
                self.out(inst, r, g)?;
            }
            "v_cvt_f32_f16" => {
                let x = self.src(inst, 0)?;
                let hi = v.opsel & 1 != 0;
                let h = self.half(x, hi);
                let mut f = self.i(op::F_CONVERT, self.t.f32_, &[h]);
                if v.abs & 1 != 0 {
                    f = self.ext(self.t.f32_, glsl::F_ABS, &[f]);
                }
                if v.neg & 1 != 0 {
                    f = self.i(op::F_NEGATE, self.t.f32_, &[f]);
                }
                self.stats.native_f16 += 1;
                self.fout(inst, f, g)?;
            }
            "v_cvt_pkrtz_f16_f32" => {
                let (a, b) = (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?);
                let p = self.i(op::COMPOSITE_CONSTRUCT, self.t.v2f32, &[a, b]);
                let r = self.ext(self.t.u32_, glsl::PACK_HALF_2X16, &[p]);
                self.stats.approximations += 1;
                self.out(inst, r, g)?;
            }
            n if n.starts_with("v_pk_") && n.ends_with("_f16") => self.packed_f16(inst, g)?,
            "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => self.fma_mix(inst, g)?,
            "v_add_nc_u32" | "v_add_u32" => u2(self, op::I_ADD, false)?,
            "v_sub_nc_u32" | "v_sub_u32" => u2(self, op::I_SUB, false)?,
            "v_subrev_nc_u32" | "v_subrev_u32" => u2(self, op::I_SUB, true)?,
            "v_mul_lo_u32" | "v_mul_lo_i32" => u2(self, op::I_MUL, false)?,
            "v_mul_hi_u32" | "v_mul_hi_i32" => {
                let (a, b) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?);
                let r = self.mul_hi(a, b, name.ends_with("i32"));
                self.out(inst, r, g)?;
            }
            "v_and_b32" => u2(self, op::BITWISE_AND, false)?,
            "v_or_b32" => u2(self, op::BITWISE_OR, false)?,
            "v_xor_b32" => u2(self, op::BITWISE_XOR, false)?,
            "v_xnor_b32" => {
                let (a, b) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?);
                let x = self.u(op::BITWISE_XOR, a, b);
                let r = self.u_un(op::NOT, x);
                self.out(inst, r, g)?;
            }
            "v_not_b32" => {
                let a = self.isrc(inst, 0)?;
                let r = self.u_un(op::NOT, a);
                self.out(inst, r, g)?;
            }
            "v_bfrev_b32" => {
                let a = self.isrc(inst, 0)?;
                let r = self.u_un(op::BIT_REVERSE, a);
                self.out(inst, r, g)?;
            }
            "v_ffbh_u32" => {
                let a = self.isrc(inst, 0)?;
                let r = self.ffbh(a);
                self.out(inst, r, g)?;
            }
            "v_ffbl_b32" => ux(self, glsl::FIND_I_LSB, 1)?,
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
                let n = self.isrc(inst, 0)?;
                let src = *v.src.get(1).ok_or("a missing operand")?;
                let (lo, hi) = (self.operand(inst, &src, 0)?, self.operand(inst, &src, 1)?);
                let x = self.addr64(lo, hi);
                let m = self.c_u32(63);
                let n = self.u(op::BITWISE_AND, n, m);
                let opc = match name {
                    "v_lshlrev_b64" => op::SHIFT_LEFT_LOGICAL,
                    "v_lshrrev_b64" => op::SHIFT_RIGHT_LOGICAL,
                    _ => op::SHIFT_RIGHT_ARITHMETIC,
                };
                let r = self.i(opc, self.t.u64_, &[x, n]);
                let r = self.i(op::BITCAST, self.t.v2u32, &[r]);
                for k in 0..2u8 {
                    let w = self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[r, u32::from(k)]);
                    self.write_v(inst, k, w, g)?;
                }
            }
            "v_swap_b32" => {
                let (
                    Some(&Operand::Vector { reg: sreg, .. }),
                    Some(Operand::Vector { reg: dreg, .. }),
                ) = (v.src.first(), v.dst)
                else {
                    return Err("v_swap_b32");
                };
                let a = inst.read(Reg::V(dreg)).ok_or("v_swap_b32")?;
                let b = inst.read(Reg::V(sreg)).ok_or("v_swap_b32")?;
                let (a, b) = (self.data(a)?, self.data(b)?);
                let put = |e: &mut Self, r: u8, x: Id, old: Id| -> Result<(), Why> {
                    let value = inst.write(Reg::V(r)).ok_or("an unwritten destination")?;
                    let x = match g {
                        Some(g) => e.sel(e.t.u32_, g, x, old),
                        None => x,
                    };
                    e.define(Key::Data(value), x);
                    Ok(())
                };
                put(self, dreg, b, a)?;
                if dreg != sreg {
                    put(self, sreg, a, b)?;
                }
            }
            "v_cvt_pk_u8_f32" => {
                // src0 rounded to nearest even and saturated to a byte, into byte src1[1:0]
                // of src2.
                let f = self.fsrc(inst, 0)?;
                let (b, d) = (self.isrc(inst, 1)?, self.isrc(inst, 2)?);
                let f = self.ext(self.t.f32_, glsl::ROUND_EVEN, &[f]);
                let (lo, hi) = (self.c_f32(0.0), self.c_f32(255.0));
                let f = self.ext(self.t.f32_, glsl::N_CLAMP, &[f, lo, hi]);
                let x = self.i(op::CONVERT_F_TO_U, self.t.u32_, &[f]);
                let three = self.c_u32(3);
                let sh = self.u(op::BITWISE_AND, b, three);
                let sh = self.u(op::SHIFT_LEFT_LOGICAL, sh, three);
                let x = self.u(op::SHIFT_LEFT_LOGICAL, x, sh);
                let ff = self.c_u32(0xFF);
                let hole = self.u(op::SHIFT_LEFT_LOGICAL, ff, sh);
                let hole = self.u_un(op::NOT, hole);
                let d = self.u(op::BITWISE_AND, d, hole);
                let r = self.u(op::BITWISE_OR, d, x);
                self.out(inst, r, g)?;
            }
            "v_lshlrev_b32" => shift(self, op::SHIFT_LEFT_LOGICAL, true)?,
            "v_lshrrev_b32" => shift(self, op::SHIFT_RIGHT_LOGICAL, true)?,
            "v_ashrrev_i32" => shift(self, op::SHIFT_RIGHT_ARITHMETIC, true)?,
            "v_lshl_b32" => shift(self, op::SHIFT_LEFT_LOGICAL, false)?,
            "v_lshr_b32" => shift(self, op::SHIFT_RIGHT_LOGICAL, false)?,
            "v_ashr_i32" => shift(self, op::SHIFT_RIGHT_ARITHMETIC, false)?,
            "v_min_u32" => ux(self, glsl::U_MIN, 2)?,
            "v_max_u32" => ux(self, glsl::U_MAX, 2)?,
            "v_min_i32" => ux(self, glsl::S_MIN, 2)?,
            "v_max_i32" => ux(self, glsl::S_MAX, 2)?,
            "v_min3_u32" | "v_max3_u32" | "v_min3_i32" | "v_max3_i32" | "v_med3_u32"
            | "v_med3_i32" => {
                let (a, b, c) = (
                    self.isrc(inst, 0)?,
                    self.isrc(inst, 1)?,
                    self.isrc(inst, 2)?,
                );
                let signed = name.ends_with("i32");
                let (mn, mx) = if signed {
                    (glsl::S_MIN, glsl::S_MAX)
                } else {
                    (glsl::U_MIN, glsl::U_MAX)
                };
                let r = if name.starts_with("v_min3") {
                    let t = self.ext(self.t.u32_, mn, &[a, b]);
                    self.ext(self.t.u32_, mn, &[t, c])
                } else if name.starts_with("v_max3") {
                    let t = self.ext(self.t.u32_, mx, &[a, b]);
                    self.ext(self.t.u32_, mx, &[t, c])
                } else {
                    let lo = self.ext(self.t.u32_, mn, &[a, b]);
                    let hi = self.ext(self.t.u32_, mx, &[a, b]);
                    let t = self.ext(self.t.u32_, mn, &[hi, c]);
                    self.ext(self.t.u32_, mx, &[lo, t])
                };
                self.out(inst, r, g)?;
            }
            "v_bfe_u32" | "v_bfe_i32" => {
                let (a, b, c) = (
                    self.isrc(inst, 0)?,
                    self.isrc(inst, 1)?,
                    self.isrc(inst, 2)?,
                );
                let m = self.c_u32(31);
                let off = self.u(op::BITWISE_AND, b, m);
                let w = self.u(op::BITWISE_AND, c, m);
                let r = self.bfe(a, off, w, name.ends_with("i32"));
                self.out(inst, r, g)?;
            }
            "v_bfi_b32" => {
                let (a, b, c) = (
                    self.isrc(inst, 0)?,
                    self.isrc(inst, 1)?,
                    self.isrc(inst, 2)?,
                );
                let ab = self.u(op::BITWISE_AND, a, b);
                let na = self.u_un(op::NOT, a);
                let nc = self.u(op::BITWISE_AND, na, c);
                let r = self.u(op::BITWISE_OR, ab, nc);
                self.out(inst, r, g)?;
            }
            "v_bfm_b32" => {
                let (a, b) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?);
                let r = self.bfm(a, b);
                self.out(inst, r, g)?;
            }
            "v_alignbit_b32" | "v_alignbyte_b32" => {
                let (a, b, c) = (
                    self.isrc(inst, 0)?,
                    self.isrc(inst, 1)?,
                    self.isrc(inst, 2)?,
                );
                let sh = if name == "v_alignbit_b32" {
                    let m = self.c_u32(31);
                    self.u(op::BITWISE_AND, c, m)
                } else {
                    let m = self.c_u32(3);
                    let t = self.u(op::BITWISE_AND, c, m);
                    let k = self.c_u32(3);
                    self.u(op::SHIFT_LEFT_LOGICAL, t, k)
                };
                let lo = self.u(op::SHIFT_RIGHT_LOGICAL, b, sh);
                let t32 = self.c_u32(32);
                let up = self.u(op::I_SUB, t32, sh);
                let m = self.c_u32(31);
                let upm = self.u(op::BITWISE_AND, up, m);
                let hi = self.u(op::SHIFT_LEFT_LOGICAL, a, upm);
                let z = self.c_u32(0);
                let is0 = self.cmp(op::I_EQUAL, sh, z);
                let hi = self.sel(self.t.u32_, is0, z, hi);
                let r = self.u(op::BITWISE_OR, lo, hi);
                self.out(inst, r, g)?;
            }
            "v_lshl_add_u32" | "v_add_lshl_u32" | "v_lshl_or_b32" | "v_and_or_b32"
            | "v_or3_b32" | "v_xor3_b32" | "v_add3_u32" | "v_xad_u32" => {
                let (a, b, c) = (
                    self.isrc(inst, 0)?,
                    self.isrc(inst, 1)?,
                    self.isrc(inst, 2)?,
                );
                let m = self.c_u32(31);
                let r = match name {
                    "v_lshl_add_u32" | "v_lshl_or_b32" => {
                        let n = self.u(op::BITWISE_AND, b, m);
                        let t = self.u(op::SHIFT_LEFT_LOGICAL, a, n);
                        self.u(
                            if name == "v_lshl_add_u32" {
                                op::I_ADD
                            } else {
                                op::BITWISE_OR
                            },
                            t,
                            c,
                        )
                    }
                    "v_add_lshl_u32" => {
                        let t = self.u(op::I_ADD, a, b);
                        let n = self.u(op::BITWISE_AND, c, m);
                        self.u(op::SHIFT_LEFT_LOGICAL, t, n)
                    }
                    "v_and_or_b32" => {
                        let t = self.u(op::BITWISE_AND, a, b);
                        self.u(op::BITWISE_OR, t, c)
                    }
                    "v_or3_b32" => {
                        let t = self.u(op::BITWISE_OR, a, b);
                        self.u(op::BITWISE_OR, t, c)
                    }
                    "v_xor3_b32" => {
                        let t = self.u(op::BITWISE_XOR, a, b);
                        self.u(op::BITWISE_XOR, t, c)
                    }
                    "v_xad_u32" => {
                        let t = self.u(op::BITWISE_XOR, a, b);
                        self.u(op::I_ADD, t, c)
                    }
                    _ => {
                        let t = self.u(op::I_ADD, a, b);
                        self.u(op::I_ADD, t, c)
                    }
                };
                self.out(inst, r, g)?;
            }
            "v_mad_u32_u24" | "v_mul_u32_u24" | "v_mad_i32_i24" | "v_mul_i32_i24" => {
                let (a, b) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?);
                let signed = name.ends_with("i24");
                let a = self.low24(a, signed);
                let b = self.low24(b, signed);
                let mut r = self.u(op::I_MUL, a, b);
                if name.starts_with("v_mad") {
                    let c = self.isrc(inst, 2)?;
                    r = self.u(op::I_ADD, r, c);
                }
                self.out(inst, r, g)?;
            }
            "v_perm_b32" => {
                let (a, b, c) = (
                    self.isrc(inst, 0)?,
                    self.isrc(inst, 1)?,
                    self.isrc(inst, 2)?,
                );
                // Bytes 0-3 of src1, then 4-7 of src0; selectors 8-11 a source half's sign,
                // 12 zero, 13 and up 0xFF.
                let both = self.addr64(b, a);
                let ff = self.c_u32(0xFF);
                let mut r = self.c_u32(0);
                for i in 0..4u32 {
                    let sh = self.c_u32(8 * i);
                    let sel = self.u(op::SHIFT_RIGHT_LOGICAL, c, sh);
                    let sel = self.u(op::BITWISE_AND, sel, ff);
                    let seven = self.c_u32(7);
                    let lim = self.ext(self.t.u32_, glsl::U_MIN, &[sel, seven]);
                    let eight = self.c_u32(8);
                    let bits = self.u(op::I_MUL, lim, eight);
                    let bits = self.i(op::U_CONVERT, self.t.u64_, &[bits]);
                    let t = self.i(op::SHIFT_RIGHT_LOGICAL, self.t.u64_, &[both, bits]);
                    let t = self.i(op::U_CONVERT, self.t.u32_, &[t]);
                    let mut byte = self.u(op::BITWISE_AND, t, ff);
                    for (k, (src, bit)) in [(b, 15u32), (b, 31), (a, 15), (a, 31)]
                        .into_iter()
                        .enumerate()
                    {
                        let kc = self.c_u32(8 + k as u32);
                        let is = self.cmp(op::I_EQUAL, sel, kc);
                        let bc = self.c_u32(bit);
                        let sbit = self.u(op::SHIFT_RIGHT_LOGICAL, src, bc);
                        let one = self.c_u32(1);
                        let sbit = self.u(op::BITWISE_AND, sbit, one);
                        let fill = self.u(op::I_MUL, sbit, ff);
                        byte = self.sel(self.t.u32_, is, fill, byte);
                    }
                    let twelve = self.c_u32(12);
                    let is12 = self.cmp(op::I_EQUAL, sel, twelve);
                    let z = self.c_u32(0);
                    byte = self.sel(self.t.u32_, is12, z, byte);
                    let thirteen = self.c_u32(13);
                    let hi = self.cmp(op::U_GREATER_THAN_EQUAL, sel, thirteen);
                    byte = self.sel(self.t.u32_, hi, ff, byte);
                    let placed = self.u(op::SHIFT_LEFT_LOGICAL, byte, sh);
                    r = self.u(op::BITWISE_OR, r, placed);
                }
                self.out(inst, r, g)?;
            }
            "v_bcnt_u32_b32" => {
                let (a, b) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?);
                let n = self.u_un(op::BIT_COUNT, a);
                let r = self.u(op::I_ADD, n, b);
                self.out(inst, r, g)?;
            }
            "v_mbcnt_lo_u32_b32" => {
                let (a, b) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?);
                let one = self.c_u32(1);
                let below = self.u(op::SHIFT_LEFT_LOGICAL, one, self.lane);
                let below = self.u(op::I_SUB, below, one);
                let m = self.u(op::BITWISE_AND, a, below);
                let n = self.u_un(op::BIT_COUNT, m);
                let r = self.u(op::I_ADD, n, b);
                self.out(inst, r, g)?;
            }
            "v_mbcnt_hi_u32_b32" => {
                // No lanes above 31 in a wave of 32.
                let b = self.isrc(inst, 1)?;
                self.out(inst, b, g)?;
            }
            "v_cndmask_b32" => {
                let (a, b) = (self.src(inst, 0)?, self.src(inst, 1)?);
                let mop = *v.src.get(2).ok_or("a mask operand")?;
                let c = self.mask_operand(inst, &mop)?;
                if (v.abs | v.neg) & 3 != 0 {
                    let (fa, fb) = (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?);
                    let r = self.sel(self.t.f32_, c, fb, fa);
                    return self.fout(inst, r, g);
                }
                let r = self.sel(self.t.u32_, c, b, a);
                self.out(inst, r, g)?;
            }
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32"
            | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" | "v_addc_co_u32" | "v_subb_co_u32"
            | "v_subbrev_co_u32" => {
                let (mut a, mut b) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?);
                if name.contains("subrev") || name.contains("subbrev") {
                    std::mem::swap(&mut a, &mut b);
                }
                let add = name.starts_with("v_add");
                let x = self.u(if add { op::I_ADD } else { op::I_SUB }, a, b);
                let mut carry = if add {
                    self.cmp(op::U_LESS_THAN, x, a)
                } else {
                    self.cmp(op::U_LESS_THAN, a, b)
                };
                let x = if name.contains("_ci_") || name.contains("addc") || name.contains("subb") {
                    let mop = *v.src.get(2).ok_or("a carry operand")?;
                    let cin = self.mask_operand(inst, &mop)?;
                    let ci = self.bit(cin);
                    let y = self.u(if add { op::I_ADD } else { op::I_SUB }, x, ci);
                    let c2 = if add {
                        self.cmp(op::U_LESS_THAN, y, x)
                    } else {
                        self.cmp(op::U_LESS_THAN, x, ci)
                    };
                    carry = self.or(carry, c2);
                    y
                } else {
                    x
                };
                let carry = match g {
                    Some(g) => self.and(g, carry),
                    None => carry,
                };
                self.write_bits(inst, v.carry.as_ref(), carry);
                if v.clamp {
                    return Err("an integer clamp");
                }
                self.out(inst, x, g)?;
            }
            "v_readfirstlane_b32" => {
                let x = self.src(inst, 0)?;
                let s = self.scope_subgroup();
                let r = match g {
                    None => self.i(op::GROUP_NON_UNIFORM_BROADCAST_FIRST, self.t.u32_, &[s, x]),
                    Some(gc) => {
                        let bal = self.i(op::GROUP_NON_UNIFORM_BALLOT, self.t.v4u32, &[s, gc]);
                        let l = self.i(
                            op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB,
                            self.t.u32_,
                            &[s, bal],
                        );
                        self.shuffle(x, l)
                    }
                };
                self.stats.subgroup_ops += 1;
                self.scalar_out(inst, r)?;
            }
            "v_readlane_b32" => {
                let x = self.src(inst, 0)?;
                let l = self.src(inst, 1)?;
                let m = self.c_u32(31);
                let l = self.u(op::BITWISE_AND, l, m);
                let r = self.shuffle(x, l);
                self.scalar_out(inst, r)?;
            }
            "v_writelane_b32" => {
                let x = self.src(inst, 0)?;
                let l = self.src(inst, 1)?;
                let m = self.c_u32(31);
                let l = self.u(op::BITWISE_AND, l, m);
                let me = self.cmp(op::I_EQUAL, l, self.lane);
                let d = valu_or_dst(inst).ok_or("a destination")?;
                let old = match inst.read(d) {
                    Some(o) => self.data(o)?,
                    None => self.c_u32(0),
                };
                let r = self.sel(self.t.u32_, me, x, old);
                self.write_v(inst, 0, r, None)?;
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                let x = self.src(inst, 0)?;
                let (s1, s2) = (self.src(inst, 1)?, self.src(inst, 2)?);
                let f = self.c_u32(15);
                let within = self.u(op::BITWISE_AND, self.lane, f);
                let seven = self.c_u32(7);
                let w7 = self.u(op::BITWISE_AND, within, seven);
                let four = self.c_u32(4);
                let sh = self.u(op::I_MUL, w7, four);
                let eight = self.c_u32(8);
                let high = self.cmp(op::U_GREATER_THAN_EQUAL, within, eight);
                let word = self.sel(self.t.u32_, high, s2, s1);
                let pick = self.u(op::SHIFT_RIGHT_LOGICAL, word, sh);
                let pick = self.u(op::BITWISE_AND, pick, f);
                let sixteen = self.c_u32(16);
                let row = self.u(op::BITWISE_AND, self.lane, sixteen);
                let row = if name == "v_permlanex16_b32" {
                    self.u(op::BITWISE_XOR, row, sixteen)
                } else {
                    row
                };
                let src_lane = self.u(op::BITWISE_OR, row, pick);
                let r = self.shuffle(x, src_lane);
                self.out(inst, r, g)?;
            }
            _ => return Err(name),
        }
        Ok(())
    }

    fn scalar_out(&mut self, inst: &Inst, x: Id) -> Result<(), Why> {
        let d = valu(inst)
            .dst
            .as_ref()
            .and_then(first)
            .ok_or("a destination")?;
        let v = inst.write(d).ok_or("an unwritten destination")?;
        self.define(Key::Data(v), x);
        Ok(())
    }

    fn low24(&mut self, a: Id, signed: bool) -> Id {
        let k = self.c_u32(8);
        let t = self.u(op::SHIFT_LEFT_LOGICAL, a, k);
        self.u(
            if signed {
                op::SHIFT_RIGHT_ARITHMETIC
            } else {
                op::SHIFT_RIGHT_LOGICAL
            },
            t,
            k,
        )
    }

    /// DX9 multiply: zero times anything (infinities and NaN too) is zero.
    fn mul_legacy(&mut self, a: Id, b: Id) -> Id {
        let z = self.c_f32(0.0);
        let r = self.f(op::F_MUL, a, b);
        // A square is 0 only where its operand is.
        if a == b {
            return r;
        }
        // A constant operand that is finite and not zero needs no test of its own.
        let finite_nonzero = |e: &Self, x: Id| {
            e.constant_of(x)
                .is_some_and(|(bits, _)| f32::from_bits(bits).is_finite() && bits << 1 != 0)
        };
        let either = match (finite_nonzero(self, a), finite_nonzero(self, b)) {
            (true, true) => return r,
            (true, false) => self.cmp(op::F_ORD_EQUAL, b, z),
            (false, true) => self.cmp(op::F_ORD_EQUAL, a, z),
            (false, false) => {
                let za = self.cmp(op::F_ORD_EQUAL, a, z);
                let zb = self.cmp(op::F_ORD_EQUAL, b, z);
                self.or(za, zb)
            }
        };
        self.sel(self.t.f32_, either, z, r)
    }

    /// Half `hi` of `x` as an f16.
    pub(super) fn half(&mut self, x: Id, hi: bool) -> Id {
        let p = self.i(op::BITCAST, self.t.v2f16, &[x]);
        self.i(op::COMPOSITE_EXTRACT, self.t.f16_, &[p, u32::from(hi)])
    }

    /// Packed f16 operations on native `f16vec2`.
    fn packed_f16(&mut self, inst: &Inst, g: Option<Id>) -> Result<(), Why> {
        let v = valu(inst).clone();
        let name = inst.name();
        let n = match name {
            "v_pk_fma_f16" => 3,
            "v_pk_add_f16" | "v_pk_mul_f16" | "v_pk_min_f16" | "v_pk_max_f16" => 2,
            _ => return Err(name),
        };
        let mut srcs = Vec::new();
        for k in 0..n {
            let o = *v.src.get(k).ok_or("a missing operand")?;
            let x = match o {
                Operand::Const(c @ 240..=248) => {
                    let h = inline_f16(c).expect("f16 constant");
                    self.c_u32(h)
                }
                _ => self.operand(inst, &o, 0)?,
            };
            let lo_hi = v.opsel >> k & 1 != 0;
            let hi_hi = v.opsel_hi >> k & 1 != 0;
            let l = self.half(x, lo_hi);
            let h = self.half(x, hi_hi);
            let l = if v.neg >> k & 1 != 0 {
                self.i(op::F_NEGATE, self.t.f16_, &[l])
            } else {
                l
            };
            let h = if v.neg_hi >> k & 1 != 0 {
                self.i(op::F_NEGATE, self.t.f16_, &[h])
            } else {
                h
            };
            srcs.push(self.i(op::COMPOSITE_CONSTRUCT, self.t.v2f16, &[l, h]));
        }
        let t = self.t.v2f16;
        let mut r = match name {
            "v_pk_add_f16" => self.i(op::F_ADD, t, &[srcs[0], srcs[1]]),
            "v_pk_mul_f16" => self.i(op::F_MUL, t, &[srcs[0], srcs[1]]),
            "v_pk_min_f16" => self.ext(t, glsl::N_MIN, &[srcs[0], srcs[1]]),
            "v_pk_max_f16" => self.ext(t, glsl::N_MAX, &[srcs[0], srcs[1]]),
            _ => self.ext(t, glsl::FMA, &[srcs[0], srcs[1], srcs[2]]),
        };
        if v.clamp {
            let (z, o) = (
                self.m.constant(self.t.f16_, 0),
                self.m.constant(self.t.f16_, 0x3C00),
            );
            let zz = self.m.constant_composite(t, &[z, z]);
            let oo = self.m.constant_composite(t, &[o, o]);
            r = self.ext(t, glsl::N_CLAMP, &[r, zz, oo]);
        }
        self.stats.native_f16 += 1;
        let x = self.as_u(r);
        self.write_v(inst, 0, x, g)
    }

    /// `v_fma_mix*`: each source an f32, or (`opsel_hi`) the half `opsel` names.
    fn fma_mix(&mut self, inst: &Inst, g: Option<Id>) -> Result<(), Why> {
        let v = valu(inst).clone();
        let mut srcs = Vec::new();
        for k in 0..3 {
            let o = *v.src.get(k).ok_or("a missing operand")?;
            let is_half = v.opsel_hi >> k & 1 != 0;
            let mut f = if is_half {
                let x = match o {
                    Operand::Const(c @ 240..=248) => {
                        self.c_u32(inline_f16(c).expect("f16 constant"))
                    }
                    _ => self.operand(inst, &o, 0)?,
                };
                let h = self.half(x, v.opsel >> k & 1 != 0);
                self.i(op::F_CONVERT, self.t.f32_, &[h])
            } else {
                let x = self.operand(inst, &o, 0)?;
                self.as_f(x)
            };
            // For the mix forms `neg_hi` is the absolute value.
            if v.neg_hi >> k & 1 != 0 {
                f = self.ext(self.t.f32_, glsl::F_ABS, &[f]);
            }
            if v.neg >> k & 1 != 0 {
                f = self.i(op::F_NEGATE, self.t.f32_, &[f]);
            }
            srcs.push(f);
        }
        let mut r = self.ext(self.t.f32_, glsl::FMA, &srcs);
        if v.clamp {
            let (z, o) = (self.c_f32(0.0), self.c_f32(1.0));
            r = self.ext(self.t.f32_, glsl::N_CLAMP, &[r, z, o]);
        }
        self.stats.native_f16 += 1;
        let name = inst.name();
        if name == "v_fma_mix_f32" {
            let x = self.as_u(r);
            return self.write_v(inst, 0, x, g);
        }
        let h = self.i(op::F_CONVERT, self.t.f16_, &[r]);
        let d = valu_or_dst(inst).ok_or("a destination")?;
        let old = match inst.read(d) {
            Some(o) => self.data(o)?,
            None => self.c_u32(0),
        };
        let p = self.i(op::BITCAST, self.t.v2f16, &[old]);
        let at = u32::from(name == "v_fma_mixhi_f16");
        let p = self.i(op::COMPOSITE_INSERT, self.t.v2f16, &[h, p, at]);
        let x = self.as_u(p);
        self.write_v(inst, 0, x, g)
    }

    fn compare(&mut self, inst: &Inst, g: Option<Id>) -> Result<(), Why> {
        let name = inst.name();
        let rest = name
            .trim_start_matches("v_cmpx_")
            .trim_start_matches("v_cmp_");
        let (rel, ty) = rest.rsplit_once('_').ok_or("a compare")?;
        let c = match ty {
            "f32" | "f16" => {
                let (a, b) = if ty == "f32" {
                    (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?)
                } else {
                    let (x, y) = (self.src(inst, 0)?, self.src(inst, 1)?);
                    let (hx, hy) = (self.half(x, false), self.half(y, false));
                    let mut a = self.i(op::F_CONVERT, self.t.f32_, &[hx]);
                    let mut b = self.i(op::F_CONVERT, self.t.f32_, &[hy]);
                    let v = valu(inst);
                    if v.abs & 1 != 0 {
                        a = self.ext(self.t.f32_, glsl::F_ABS, &[a]);
                    }
                    if v.neg & 1 != 0 {
                        a = self.i(op::F_NEGATE, self.t.f32_, &[a]);
                    }
                    if v.abs & 2 != 0 {
                        b = self.ext(self.t.f32_, glsl::F_ABS, &[b]);
                    }
                    if v.neg & 2 != 0 {
                        b = self.i(op::F_NEGATE, self.t.f32_, &[b]);
                    }
                    (a, b)
                };
                if rel == "class" {
                    let m = self.src(inst, 1)?;
                    self.class(a, m)
                } else {
                    let opc = match rel {
                        "lt" => op::F_ORD_LESS_THAN,
                        "eq" => op::F_ORD_EQUAL,
                        "le" => op::F_ORD_LESS_THAN_EQUAL,
                        "gt" => op::F_ORD_GREATER_THAN,
                        "lg" => op::F_ORD_NOT_EQUAL,
                        "ge" => op::F_ORD_GREATER_THAN_EQUAL,
                        "nge" => op::F_UNORD_LESS_THAN,
                        "nlg" => op::F_UNORD_EQUAL,
                        "ngt" => op::F_UNORD_LESS_THAN_EQUAL,
                        "nle" => op::F_UNORD_GREATER_THAN,
                        "neq" => op::F_UNORD_NOT_EQUAL,
                        "nlt" => op::F_UNORD_GREATER_THAN_EQUAL,
                        "o" | "u" => {
                            let na = self.i(op::IS_NAN, self.t.bool_, &[a]);
                            let nb = self.i(op::IS_NAN, self.t.bool_, &[b]);
                            let any = self.or(na, nb);
                            let c = if rel == "u" { any } else { self.not(any) };
                            return self.compare_out(inst, c, g);
                        }
                        "f" => {
                            return {
                                let c = self.c_bool(false);
                                self.compare_out(inst, c, g)
                            };
                        }
                        "tru" | "t" => {
                            return {
                                let c = self.c_bool(true);
                                self.compare_out(inst, c, g)
                            };
                        }
                        _ => return Err("a float compare"),
                    };
                    self.cmp(opc, a, b)
                }
            }
            "u32" | "i32" => {
                let (a, b) = (self.isrc(inst, 0)?, self.isrc(inst, 1)?);
                let signed = ty == "i32";
                let opc = match (rel, signed) {
                    ("eq", _) => op::I_EQUAL,
                    ("ne" | "lg", _) => op::I_NOT_EQUAL,
                    ("lt", false) => op::U_LESS_THAN,
                    ("le", false) => op::U_LESS_THAN_EQUAL,
                    ("gt", false) => op::U_GREATER_THAN,
                    ("ge", false) => op::U_GREATER_THAN_EQUAL,
                    ("lt", true) => op::S_LESS_THAN,
                    ("le", true) => op::S_LESS_THAN_EQUAL,
                    ("gt", true) => op::S_GREATER_THAN,
                    ("ge", true) => op::S_GREATER_THAN_EQUAL,
                    ("f", _) => {
                        return {
                            let c = self.c_bool(false);
                            self.compare_out(inst, c, g)
                        };
                    }
                    ("t", _) => {
                        return {
                            let c = self.c_bool(true);
                            self.compare_out(inst, c, g)
                        };
                    }
                    _ => return Err("an integer compare"),
                };
                self.cmp(opc, a, b)
            }
            _ => return Err("a compare of this type"),
        };
        self.compare_out(inst, c, g)
    }

    fn compare_out(&mut self, inst: &Inst, c: Id, g: Option<Id>) -> Result<(), Why> {
        let c = match g {
            Some(g) => self.and(g, c),
            None => c,
        };
        self.write_bits(inst, None, c);
        Ok(())
    }

    /// `v_cmp_class_f32`: whether `a` is in a class `m` names.
    fn class(&mut self, a: Id, m: Id) -> Id {
        let bits = self.as_u(a);
        let k = |e: &mut Self, x: u32| e.c_u32(x);
        let test = |e: &mut Self, n: u32| {
            let one = e.c_u32(1);
            let sh = e.c_u32(n);
            let b = e.u(op::SHIFT_LEFT_LOGICAL, one, sh);
            let t = e.u(op::BITWISE_AND, m, b);
            e.nonzero(t)
        };
        let z = k(self, 0);
        let sign_bit = k(self, 0x8000_0000);
        let s = self.u(op::BITWISE_AND, bits, sign_bit);
        let neg = self.nonzero(s);
        let pos = self.not(neg);
        let nan = self.i(op::IS_NAN, self.t.bool_, &[a]);
        let quiet_bit = k(self, 0x0040_0000);
        let q = self.u(op::BITWISE_AND, bits, quiet_bit);
        let quiet = self.nonzero(q);
        let snan = {
            let nq = self.not(quiet);
            self.and(nan, nq)
        };
        let qnan = self.and(nan, quiet);
        let inf = self.i(op::IS_INF, self.t.bool_, &[a]);
        let mag_mask = k(self, 0x7FFF_FFFF);
        let mag = self.u(op::BITWISE_AND, bits, mag_mask);
        let zero = self.cmp(op::I_EQUAL, mag, z);
        let exp_mask = k(self, 0x7F80_0000);
        let e = self.u(op::BITWISE_AND, bits, exp_mask);
        let e0 = self.cmp(op::I_EQUAL, e, z);
        let nz = self.not(zero);
        let denorm = self.and(e0, nz);
        let special = {
            let t = self.or(nan, inf);
            let t = self.or(t, zero);
            self.or(t, denorm)
        };
        let normal = self.not(special);
        let classes = [
            (0, snan),
            (1, qnan),
            (2, self.and(neg, inf)),
            (3, self.and(neg, normal)),
            (4, self.and(neg, denorm)),
            (5, self.and(neg, zero)),
            (6, self.and(pos, zero)),
            (7, self.and(pos, denorm)),
            (8, self.and(pos, normal)),
            (9, self.and(pos, inf)),
        ];
        let mut r = self.c_bool(false);
        for (n, c) in classes {
            let t = test(self, n);
            let both = self.and(t, c);
            r = self.or(r, both);
        }
        r
    }

    // ---- memory ---------------------------------------------------------

    /// `(hi << 32) | lo` as a u64.
    pub(super) fn addr64(&mut self, lo: Id, hi: Id) -> Id {
        let v = self.i(op::COMPOSITE_CONSTRUCT, self.t.v2u32, &[lo, hi]);
        self.i(op::BITCAST, self.t.u64_, &[v])
    }

    pub(super) fn zext64(&mut self, x: Id) -> Id {
        self.i(op::U_CONVERT, self.t.u64_, &[x])
    }

    pub(super) fn add64(&mut self, a: Id, b: Id) -> Id {
        self.i(op::I_ADD, self.t.u64_, &[a, b])
    }

    /// A pointer to `n` dwords at title address `addr`: one add and one cast.
    pub(super) fn pointer(&mut self, addr: Id, n: u8) -> Id {
        let device = self.add64(addr, self.va_base);
        self.i(
            op::CONVERT_U_TO_PTR,
            self.t.psb[usize::from(n - 1)],
            &[device],
        )
    }

    /// Loads `n` dwords at `addr` (dword-aligned).
    pub(super) fn load(&mut self, addr: Id, n: u8) -> Vec<Id> {
        self.stats.direct_accesses += 1;
        let p = self.pointer(addr, n);
        let ty = [self.t.u32_, self.t.v2u32, self.t.v3u32, self.t.v4u32][usize::from(n - 1)];
        let id = self.m.id();
        self.body.put(op::LOAD, &[ty, id, p, sb::MEMORY_ALIGNED, 4]);
        if n == 1 {
            return vec![id];
        }
        (0..u32::from(n))
            .map(|k| self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[id, k]))
            .collect()
    }

    pub(super) fn store(&mut self, addr: Id, words: &[Id]) {
        self.stats.direct_accesses += 1;
        let n = words.len() as u8;
        let p = self.pointer(addr, n);
        let x = if n == 1 {
            words[0]
        } else {
            let ty = [self.t.u32_, self.t.v2u32, self.t.v3u32, self.t.v4u32][usize::from(n - 1)];
            self.i(op::COMPOSITE_CONSTRUCT, ty, words)
        };
        self.body.put(op::STORE, &[p, x, sb::MEMORY_ALIGNED, 4]);
    }

    /// Loads under `cond` (none: always): what is loaded, or `otherwise`.
    pub(super) fn load_if(
        &mut self,
        cond: Option<Id>,
        addr: Id,
        n: u8,
        otherwise: &[Id],
    ) -> Vec<Id> {
        let Some(c) = cond else {
            return self.load(addr, n);
        };
        let scope = self.begin_if(c);
        let words = self.load(addr, n);
        let pairs: Vec<(Id, Id, Id)> = words
            .iter()
            .zip(otherwise)
            .map(|(&w, &o)| (self.t.u32_, w, o))
            .collect();
        self.end_if(scope, &pairs)
    }

    fn smem(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Smem {
            data,
            base,
            offset,
            soffset,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        let Some(Operand::Scalar { code: dst, dwords }) = data else {
            return match name {
                "s_dcache_inv" | "s_dcache_wb" | "s_gl1_inv" => Ok(()),
                _ => Err(name),
            };
        };
        if !name.starts_with("s_load_dword") && !name.starts_with("s_buffer_load_dword") {
            return Err(name);
        }
        if let Some(words) = self.code_loads.get(&inst.machine.offset).cloned() {
            for (k, w) in words.into_iter().enumerate() {
                if let Some(v) = inst.write(Reg::S(dst + k as u8)) {
                    let c = self.c_u32(w);
                    self.define(Key::Data(v), c);
                }
            }
            return Ok(());
        }
        let b0 = self.operand(inst, base, 0)?;
        let b1 = self.operand(inst, base, 1)?;
        let ffff = self.c_u32(0xFFFF);
        let hi = self.u(op::BITWISE_AND, b1, ffff);
        let mut addr = self.addr64(b0, hi);
        let so = self.operand(inst, soffset, 0)?;
        let imm = self.c_u32(*offset as u32);
        let off = self.u(op::I_ADD, so, imm);
        let not3 = self.c_u32(!3);
        let off = self.u(op::BITWISE_AND, off, not3);
        let buffer = name.starts_with("s_buffer");
        let limit = if buffer {
            let num = self.operand(inst, base, 2)?;
            let sixteen = self.c_u32(16);
            let st = self.u(op::SHIFT_RIGHT_LOGICAL, b1, sixteen);
            let m = self.c_u32(0x3FFF);
            let stride = self.u(op::BITWISE_AND, st, m);
            let z = self.c_u32(0);
            let raw = self.cmp(op::I_EQUAL, stride, z);
            let bytes = self.u(op::I_MUL, num, stride);
            Some(self.sel(self.t.u32_, raw, num, bytes))
        } else {
            None
        };
        if !buffer {
            // The signed offset of s_load reaches below the base.
            let so64 = self.zext64(so);
            let imm64 = self.c_u64(i64::from(*offset) as u64);
            let off64 = self.add64(so64, imm64);
            let not3 = self.c_u64(!3);
            let off64 = self.i(op::BITWISE_AND, self.t.u64_, &[off64, not3]);
            addr = self.add64(addr, off64);
            if let Some(first) = inst
                .write(Reg::S(*dst))
                .filter(|f| self.addr_needed.contains(f))
            {
                // Where the descriptors lie (offset included), for the image instructions
                // that take them.
                let x = self.i(op::BITCAST, self.t.v2u32, &[addr]);
                let lo = self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[x, 0]);
                let hi = self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[x, 1]);
                self.define(Key::AddrLo(first), lo);
                self.define(Key::AddrHi(first), hi);
            }
            if self.model && *dwords >= 4 {
                addr = self.model_descriptor(addr);
            }
        } else {
            let o = self.zext64(off);
            addr = self.add64(addr, o);
        }
        let mut words = Vec::new();
        let mut k = 0u8;
        while k < *dwords {
            let n = (*dwords - k).min(4);
            let at = if k == 0 {
                addr
            } else {
                let d = self.c_u64(4 * u64::from(k));
                self.add64(addr, d)
            };
            let cond = match limit {
                Some(limit) => {
                    let end = self.c_u32(4 * u32::from(k + n));
                    let e = self.u(op::I_ADD, off, end);
                    Some(self.cmp(op::U_LESS_THAN_EQUAL, e, limit))
                }
                None => None,
            };
            let zeros = vec![self.c_u32(0); usize::from(n)];
            words.extend(self.load_if(cond, at, n, &zeros));
            k += n;
        }
        for (k, w) in words.into_iter().enumerate() {
            if let Some(v) = inst.write(Reg::S(dst + k as u8)) {
                self.define(Key::Data(v), w);
            }
        }
        Ok(())
    }

    /// Dwords a MUBUF or global access moves, from its name.
    fn dwords_of(name: &str) -> Option<u8> {
        let tail = name.rsplit('_').next()?;
        Some(match tail {
            "dword" => 1,
            "dwordx2" => 2,
            "dwordx3" => 3,
            "dwordx4" => 4,
            _ => return None,
        })
    }

    fn buffer(&mut self, inst: &Inst, g: Option<Id>) -> Result<(), Why> {
        let Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            offset,
            offen,
            idxen,
            format,
            lds,
            tfe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        let typed = format.is_some() || name.contains("format");
        if typed && name.contains("d16") {
            return Err("a typed buffer access of 16-bit registers (d16)");
        }
        if *lds || *tfe {
            return Err("a buffer access to LDS or with TFE");
        }
        let s = |e: &mut Self, k: u8| e.operand(inst, rsrc, k);
        let (d0, d1, d2) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
        let ffff = self.c_u32(0xFFFF);
        let hi = self.u(op::BITWISE_AND, d1, ffff);
        let base = self.addr64(d0, hi);
        let sixteen = self.c_u32(16);
        let st = self.u(op::SHIFT_RIGHT_LOGICAL, d1, sixteen);
        let m = self.c_u32(0x3FFF);
        let stride = self.u(op::BITWISE_AND, st, m);
        let mut k = 0u8;
        let index = if *idxen {
            k += 1;
            Some(self.operand(inst, addr, 0)?)
        } else {
            None
        };
        let voff = if *offen {
            self.operand(inst, addr, k)?
        } else {
            self.c_u32(0)
        };
        let so = self.operand(inst, soffset, 0)?;
        let imm = self.c_u32(u32::from(*offset));
        let off = self.u(op::I_ADD, voff, so);
        let off = self.u(op::I_ADD, off, imm);
        let (elem, in_range_idx) = match index {
            Some(ix) => {
                let e = self.u(op::I_MUL, ix, stride);
                (Some(e), Some(self.cmp(op::U_LESS_THAN, ix, d2)))
            }
            None => (None, None),
        };
        let total = match elem {
            Some(e) => {
                let e64 = self.zext64(e);
                let o64 = self.zext64(off);
                self.add64(e64, o64)
            }
            None => self.zext64(off),
        };
        let at = self.add64(base, total);
        let z = self.c_u32(0);
        let raw = self.cmp(op::I_EQUAL, stride, z);
        if typed {
            let d3 = s(self, 3)?;
            // The descriptor's dword 3 when scalar moves made it of constants.
            let d3_known = match rsrc {
                Operand::Scalar { code, .. } => inst
                    .read(Reg::S(code + 3))
                    .and_then(|v| self.constants.get(&v).copied()),
                _ => None,
            };
            let fmt = match (format, d3_known) {
                (Some(f), _) => super::typed::Fmt::Known(u32::from(*f)),
                (None, Some(d3)) => super::typed::Fmt::Known((d3 >> 12) & 0x7F),
                (None, None) => super::typed::Fmt::Run(self.field(d3, 12, 7)),
            };
            let dst_sel = self.field(d3, 0, 12);
            let n = match name.rsplit('_').next() {
                Some("x") => 1u8,
                Some("xy") => 2,
                Some("xyz") => 3,
                Some("xyzw") => 4,
                _ => return Err(name),
            };
            let inside = self.cmp(op::U_LESS_THAN, off, d2);
            let in_range = match in_range_idx {
                Some(ix) => self.sel(self.t.bool_, raw, inside, ix),
                None => inside,
            };
            let cond = match g {
                Some(g) => self.and(g, in_range),
                None => in_range,
            };
            let reg = data.as_ref().and_then(first).ok_or("a data register")?;
            if name.contains("load") {
                let words = self.typed_load(fmt, dst_sel, at, cond, n)?;
                for (k, w) in words.into_iter().enumerate() {
                    let r = nth(reg, k as u8);
                    let x = match (g, inst.read(r)) {
                        (Some(gc), Some(o)) => {
                            let old = self.data(o)?;
                            self.sel(self.t.u32_, gc, w, old)
                        }
                        _ => w,
                    };
                    if let Some(v) = inst.write(r) {
                        self.define(Key::Data(v), x);
                    }
                }
                return Ok(());
            }
            let src = data.as_ref().ok_or("a data operand")?;
            let words: Vec<Id> = (0..n)
                .map(|k| self.operand(inst, src, k))
                .collect::<Result<_, _>>()?;
            return self.typed_store(fmt, at, cond, &words);
        }
        let size = |n: u32, e: &mut Self| e.c_u32(n);

        let sub = match name {
            n if n.ends_with("ubyte") || n.ends_with("sbyte") || n.ends_with("_byte") => Some(8u32),
            n if n.ends_with("ushort") || n.ends_with("sshort") || n.ends_with("_short") => {
                Some(16)
            }
            _ => None,
        };
        let n = Self::dwords_of(name).unwrap_or(1);
        let bytes = sub.map_or(4 * u32::from(n), |w| w / 8);
        let end = {
            let b = size(bytes, self);
            self.u(op::I_ADD, off, b)
        };
        let fits = self.cmp(op::U_LESS_THAN_EQUAL, end, d2);
        let in_range = match in_range_idx {
            Some(ix) => self.sel(self.t.bool_, raw, fits, ix),
            None => fits,
        };
        let cond = match g {
            Some(g) => self.and(g, in_range),
            None => in_range,
        };
        if name.starts_with("buffer_load") {
            let data = data.as_ref().and_then(first).ok_or("a destination")?;
            let otherwise: Vec<Id> = (0..n)
                .map(|k| -> Result<Id, Why> {
                    let r = nth(data, k);
                    match (g, inst.read(r)) {
                        (Some(gc), Some(o)) => {
                            let old = self.data(o)?;
                            Ok(self.sel(self.t.u32_, gc, z, old))
                        }
                        _ => Ok(z),
                    }
                })
                .collect::<Result<_, _>>()?;
            let words = match sub {
                None => self.load_if(Some(cond), at, n, &otherwise),
                Some(w) => {
                    let three = self.c_u64(3);
                    let not3 = self.i(op::NOT, self.t.u64_, &[three]);
                    let aligned = self.i(op::BITWISE_AND, self.t.u64_, &[at, not3]);
                    let loaded = self.load_if(Some(cond), aligned, 1, &[z])[0];
                    let three = self.c_u32(3);
                    let byte = self.u(op::BITWISE_AND, off, three);
                    let sh = self.u(op::SHIFT_LEFT_LOGICAL, byte, three);
                    let x = self.u(op::SHIFT_RIGHT_LOGICAL, loaded, sh);
                    let sel = if w == 8 { 0 } else { 4 };
                    let x =
                        self.select_bits(x, sel, name.contains("sbyte") || name.contains("sshort"));
                    // Lanes outside the guard keep their value.
                    vec![self.sel(self.t.u32_, cond, x, otherwise[0])]
                }
            };
            for (k, w) in words.into_iter().enumerate() {
                if let Some(v) = inst.write(nth(data, k as u8)) {
                    self.define(Key::Data(v), w);
                }
            }
            return Ok(());
        }
        let src = data.as_ref().ok_or("a data operand")?;
        if name.starts_with("buffer_store") {
            if sub.is_some() {
                return Err("a byte or short buffer store");
            }
            let words: Vec<Id> = (0..n)
                .map(|k| self.operand(inst, src, k))
                .collect::<Result<_, _>>()?;
            let scope = self.begin_if(cond);
            self.store(at, &words);
            self.end_if(scope, &[]);
            return Ok(());
        }
        if name.starts_with("buffer_atomic_") {
            return self.atomic(
                inst,
                name.trim_start_matches("buffer_atomic_"),
                at,
                src,
                cond,
                g,
            );
        }
        Err(name)
    }

    /// An atomic at title address `at` under `cond`; with GLC the old value goes to the data register.
    fn atomic(
        &mut self,
        inst: &Inst,
        op_name: &str,
        at: Id,
        src: &Operand,
        cond: Id,
        g: Option<Id>,
    ) -> Result<(), Why> {
        let opc = match op_name {
            "add" => op::ATOMIC_I_ADD,
            "sub" => op::ATOMIC_I_SUB,
            "smin" => op::ATOMIC_S_MIN,
            "umin" => op::ATOMIC_U_MIN,
            "smax" => op::ATOMIC_S_MAX,
            "umax" => op::ATOMIC_U_MAX,
            "and" => op::ATOMIC_AND,
            "or" => op::ATOMIC_OR,
            "xor" => op::ATOMIC_XOR,
            "swap" => op::ATOMIC_EXCHANGE,
            "cmpswap" => op::ATOMIC_COMPARE_EXCHANGE,
            _ => return Err("an atomic of this kind"),
        };
        let x = self.operand(inst, src, 0)?;
        let cmpv = if opc == op::ATOMIC_COMPARE_EXCHANGE {
            Some(self.operand(inst, src, 1)?)
        } else {
            None
        };
        let returns = match &inst.fields {
            Fields::Buffer { cache, .. } | Fields::Flat { cache, .. } => cache.glc,
            _ => false,
        };
        let dst = first(src).ok_or("a data register")?;
        let otherwise = match (returns, inst.read(dst)) {
            (true, Some(o)) => self.data(o)?,
            _ => self.c_u32(0),
        };
        let scope = self.begin_if(cond);
        self.stats.direct_accesses += 1;
        let p = self.pointer(at, 1);
        let dev = self.c_u32(sb::SCOPE_DEVICE);
        let none = self.c_u32(sb::SEMANTICS_NONE);
        let r = match cmpv {
            Some(c) => self.i(opc, self.t.u32_, &[p, dev, none, none, x, c]),
            None => self.i(opc, self.t.u32_, &[p, dev, none, x]),
        };
        let merged = self.end_if(scope, &[(self.t.u32_, r, otherwise)]);
        let _ = g;
        if returns && let Some(v) = inst.write(dst) {
            self.define(Key::Data(v), merged[0]);
        }
        Ok(())
    }

    fn flat(&mut self, inst: &Inst, g: Option<Id>) -> Result<(), Why> {
        let Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset,
            lds,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if name.starts_with("scratch_") || *lds {
            return Err("a scratch access");
        }
        let addr = addr.as_ref().ok_or("an address")?;
        let at = match saddr {
            Some(s @ Operand::Scalar { code, .. }) if *code != NULL => {
                let (lo, hi) = (self.operand(inst, s, 0)?, self.operand(inst, s, 1)?);
                let base = self.addr64(lo, hi);
                let v = self.operand(inst, addr, 0)?;
                let v = self.zext64(v);
                self.add64(base, v)
            }
            _ => {
                let (lo, hi) = (self.operand(inst, addr, 0)?, self.operand(inst, addr, 1)?);
                self.addr64(lo, hi)
            }
        };
        let off = self.c_u64(i64::from(*offset) as u64);
        let at = self.add64(at, off);
        let at = if self.model { self.model_page(at) } else { at };
        let n = Self::dwords_of(name).ok_or("a sub-dword global access")?;
        let cond = g;
        let rest = name
            .trim_start_matches("global_")
            .trim_start_matches("flat_");
        if rest.starts_with("load_") {
            let d = dst.as_ref().and_then(first).ok_or("a destination")?;
            let otherwise: Vec<Id> = (0..n)
                .map(|k| match inst.read(nth(d, k)) {
                    Some(o) => self.data(o),
                    None => Ok(self.c_u32(0)),
                })
                .collect::<Result<_, _>>()?;
            let words = self.load_if(cond, at, n, &otherwise);
            for (k, w) in words.into_iter().enumerate() {
                if let Some(v) = inst.write(nth(d, k as u8)) {
                    self.define(Key::Data(v), w);
                }
            }
            return Ok(());
        }
        let src = data.as_ref().ok_or("a data operand")?;
        if rest.starts_with("store_") {
            let words: Vec<Id> = (0..n)
                .map(|k| self.operand(inst, src, k))
                .collect::<Result<_, _>>()?;
            match cond {
                Some(c) => {
                    let scope = self.begin_if(c);
                    self.store(at, &words);
                    self.end_if(scope, &[]);
                }
                None => self.store(at, &words),
            }
            return Ok(());
        }
        if let Some(a) = rest.strip_prefix("atomic_") {
            let c = match cond {
                Some(c) => c,
                None => self.c_bool(true),
            };
            // Flat and global atomics return into `dst`.
            let returns_to = dst.as_ref().and_then(first);
            return self.global_atomic(inst, a, at, src, c, returns_to);
        }
        Err(name)
    }

    fn global_atomic(
        &mut self,
        inst: &Inst,
        a: &str,
        at: Id,
        src: &Operand,
        cond: Id,
        dst: Option<Reg>,
    ) -> Result<(), Why> {
        let opc = match a {
            "add" => op::ATOMIC_I_ADD,
            "sub" => op::ATOMIC_I_SUB,
            "smin" => op::ATOMIC_S_MIN,
            "umin" => op::ATOMIC_U_MIN,
            "smax" => op::ATOMIC_S_MAX,
            "umax" => op::ATOMIC_U_MAX,
            "and" => op::ATOMIC_AND,
            "or" => op::ATOMIC_OR,
            "xor" => op::ATOMIC_XOR,
            "swap" => op::ATOMIC_EXCHANGE,
            "cmpswap" => op::ATOMIC_COMPARE_EXCHANGE,
            _ => return Err("an atomic of this kind"),
        };
        let x = self.operand(inst, src, 0)?;
        let c = if opc == op::ATOMIC_COMPARE_EXCHANGE {
            Some(self.operand(inst, src, 1)?)
        } else {
            None
        };
        let otherwise = match dst.and_then(|d| inst.read(d)) {
            Some(o) => self.data(o)?,
            None => self.c_u32(0),
        };
        let scope = self.begin_if(cond);
        self.stats.direct_accesses += 1;
        let p = self.pointer(at, 1);
        let dev = self.c_u32(sb::SCOPE_DEVICE);
        let none = self.c_u32(sb::SEMANTICS_NONE);
        let r = match c {
            Some(c) => self.i(opc, self.t.u32_, &[p, dev, none, none, x, c]),
            None => self.i(opc, self.t.u32_, &[p, dev, none, x]),
        };
        let merged = self.end_if(scope, &[(self.t.u32_, r, otherwise)]);
        if let Some(v) = dst.and_then(|d| inst.write(d)) {
            self.define(Key::Data(v), merged[0]);
        }
        Ok(())
    }

    // ---- LDS --------------------------------------------------------------

    fn lds_ptr(&mut self, index: Id) -> Result<Id, Why> {
        let (lds, _) = self.lds.ok_or("an LDS access without LDS")?;
        self.stats.lds_accesses += 1;
        Ok(self.i(op::ACCESS_CHAIN, self.t.wg_u32, &[lds, index]))
    }

    fn ds(&mut self, inst: &Inst, g: Option<Id>) -> Result<(), Why> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *gds {
            return Err("a GDS access");
        }
        let name = inst.name();
        let off16 = u32::from(*offset0) | u32::from(*offset1) << 8;
        if name == "ds_swizzle_b32" {
            // The swizzled value is in the address field.
            let src = data.first().or(addr.as_ref()).ok_or("a swizzle source")?;
            let x = self.operand(inst, src, 0)?;
            let src_lane = if off16 & 0x8000 != 0 {
                let three = self.c_u32(3);
                let q = self.u(op::BITWISE_AND, self.lane, three);
                let two = self.c_u32(2);
                let sh = self.u(op::I_MUL, q, two);
                let c = self.c_u32(off16 & 0xFF);
                let pick = self.u(op::SHIFT_RIGHT_LOGICAL, c, sh);
                let pick = self.u(op::BITWISE_AND, pick, three);
                let nq = self.c_u32(!3);
                let qb = self.u(op::BITWISE_AND, self.lane, nq);
                self.u(op::BITWISE_OR, qb, pick)
            } else {
                let (and, or, xor) = (off16 & 0x1F, off16 >> 5 & 0x1F, off16 >> 10 & 0x1F);
                let a = self.c_u32(and);
                let t = self.u(op::BITWISE_AND, self.lane, a);
                let o = self.c_u32(or);
                let t = self.u(op::BITWISE_OR, t, o);
                let x2 = self.c_u32(xor);
                self.u(op::BITWISE_XOR, t, x2)
            };
            let r = self.shuffle(x, src_lane);
            return self.ds_out(inst, dst, &[r], g);
        }
        if name == "ds_bpermute_b32" {
            let a = addr.as_ref().ok_or("an address")?;
            let a = self.operand(inst, a, 0)?;
            let o = self.c_u32(off16);
            let a = self.u(op::I_ADD, a, o);
            let two = self.c_u32(2);
            let l = self.u(op::SHIFT_RIGHT_LOGICAL, a, two);
            let m = self.c_u32(31);
            let l = self.u(op::BITWISE_AND, l, m);
            let x = self.operand(inst, data.first().ok_or("a permute source")?, 0)?;
            let r = self.shuffle(x, l);
            return self.ds_out(inst, dst, &[r], g);
        }
        let a = addr.as_ref().ok_or("an address")?;
        let a = self.operand(inst, a, 0)?;
        let (_, len) = self.lds.ok_or("an LDS access without LDS")?;
        let len_c = self.c_u32(len);
        let two = self.c_u32(2);
        // The dword index of `a + byte`, and whether it is inside the group's LDS.
        let index = |e: &mut Self, byte: u32| -> (Id, Id) {
            let o = e.c_u32(byte);
            let b = e.u(op::I_ADD, a, o);
            let i = e.u(op::SHIFT_RIGHT_LOGICAL, b, two);
            let ok = e.cmp(op::U_LESS_THAN, i, len_c);
            (i, ok)
        };
        let width = match name.rsplit('_').next() {
            Some("b64") => 2u32,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        let pairs: Vec<u32> = if name.contains("read2") || name.contains("write2") {
            let scale = 4 * width * if name.contains("st64") { 64 } else { 1 };
            vec![u32::from(*offset0) * scale, u32::from(*offset1) * scale]
        } else {
            vec![off16]
        };
        // Every dword moved: (byte offset from a).
        let mut places = Vec::new();
        for &p in &pairs {
            for k in 0..width {
                places.push(p + 4 * k);
            }
        }
        let cond = |e: &mut Self, ok: Id| match g {
            Some(g) => e.and(g, ok),
            None => ok,
        };
        if name.starts_with("ds_read") || name.starts_with("ds_load") {
            let d = dst.as_ref().and_then(first).ok_or("a destination")?;
            if name.contains("u8")
                || name.contains("i8")
                || name.contains("u16")
                || name.contains("i16")
            {
                let (i, ok) = index(self, off16);
                let c = cond(self, ok);
                let old = match inst.read(d) {
                    Some(o) => self.data(o)?,
                    None => self.c_u32(0),
                };
                let scope = self.begin_if(c);
                let p = self.lds_ptr(i)?;
                let w = self.i(op::LOAD, self.t.u32_, &[p]);
                let r = self.end_if(scope, &[(self.t.u32_, w, old)])[0];
                let o = self.c_u32(off16);
                let byte = self.u(op::I_ADD, a, o);
                let three = self.c_u32(3);
                let b = self.u(op::BITWISE_AND, byte, three);
                let sh = self.u(op::SHIFT_LEFT_LOGICAL, b, three);
                let x = self.u(op::SHIFT_RIGHT_LOGICAL, r, sh);
                let sel = if name.contains('8') { 0 } else { 4 };
                let x = self.select_bits(x, sel, name.contains("i8") || name.contains("i16"));
                let x = self.sel(self.t.u32_, c, x, old);
                if let Some(v) = inst.write(d) {
                    self.define(Key::Data(v), x);
                }
                return Ok(());
            }
            let mut out = Vec::new();
            for (k, &p) in places.iter().enumerate() {
                let (i, ok) = index(self, p);
                let c = cond(self, ok);
                let old = match inst.read(nth(d, k as u8)) {
                    Some(o) => self.data(o)?,
                    None => self.c_u32(0),
                };
                let z = self.c_u32(0);
                let otherwise = match g {
                    Some(gc) => self.sel(self.t.u32_, gc, z, old),
                    None => z,
                };
                let scope = self.begin_if(c);
                let ptr = self.lds_ptr(i)?;
                let w = self.i(op::LOAD, self.t.u32_, &[ptr]);
                out.push(self.end_if(scope, &[(self.t.u32_, w, otherwise)])[0]);
            }
            for (k, w) in out.into_iter().enumerate() {
                if let Some(v) = inst.write(nth(d, k as u8)) {
                    self.define(Key::Data(v), w);
                }
            }
            return Ok(());
        }
        if name.starts_with("ds_write") || name.starts_with("ds_store") {
            if name.ends_with("b8") || name.ends_with("b16") {
                return Err("a byte or short LDS store");
            }
            let two_sources = name.contains("write2");
            let mut words = Vec::new();
            for (k, _) in places.iter().enumerate() {
                let (src, d) = if two_sources {
                    (
                        data.get(k / width as usize).ok_or("a store operand")?,
                        (k % width as usize) as u8,
                    )
                } else {
                    (data.first().ok_or("a store operand")?, k as u8)
                };
                words.push(self.operand(inst, src, d)?);
            }
            for (k, &p) in places.iter().enumerate() {
                let (i, ok) = index(self, p);
                let c = cond(self, ok);
                let scope = self.begin_if(c);
                let ptr = self.lds_ptr(i)?;
                self.body.put(op::STORE, &[ptr, words[k]]);
                self.end_if(scope, &[]);
            }
            return Ok(());
        }
        // LDS atomics.
        let stem = name
            .trim_start_matches("ds_")
            .trim_end_matches("_rtn_u32")
            .trim_end_matches("_rtn_b32")
            .trim_end_matches("_rtn_i32")
            .trim_end_matches("_u32")
            .trim_end_matches("_b32")
            .trim_end_matches("_i32");
        let signed = name.ends_with("i32");
        let opc = match (stem, signed) {
            ("add", _) => op::ATOMIC_I_ADD,
            ("sub", _) => op::ATOMIC_I_SUB,
            ("min", false) => op::ATOMIC_U_MIN,
            ("max", false) => op::ATOMIC_U_MAX,
            ("min", true) => op::ATOMIC_S_MIN,
            ("max", true) => op::ATOMIC_S_MAX,
            ("and", _) => op::ATOMIC_AND,
            ("or", _) => op::ATOMIC_OR,
            ("xor", _) => op::ATOMIC_XOR,
            ("wrxchg", _) => op::ATOMIC_EXCHANGE,
            ("cmpst", _) => op::ATOMIC_COMPARE_EXCHANGE,
            _ => return Err(name),
        };
        let x = self.operand(inst, data.first().ok_or("an atomic operand")?, 0)?;
        let x2 = if opc == op::ATOMIC_COMPARE_EXCHANGE {
            Some(self.operand(inst, data.get(1).ok_or("a second operand")?, 0)?)
        } else {
            None
        };
        let (i, ok) = index(self, off16);
        let c = cond(self, ok);
        let d = dst.as_ref().and_then(first);
        let otherwise = match d.and_then(|d| inst.read(d)) {
            Some(o) => self.data(o)?,
            None => self.c_u32(0),
        };
        let scope = self.begin_if(c);
        let ptr = self.lds_ptr(i)?;
        let wg = self.c_u32(sb::SCOPE_WORKGROUP);
        let none = self.c_u32(sb::SEMANTICS_NONE);
        let r = match x2 {
            // ds_cmpst: DS[A] == DATA ? DATA2 : DS[A].
            Some(new) => self.i(opc, self.t.u32_, &[ptr, wg, none, none, new, x]),
            None => self.i(opc, self.t.u32_, &[ptr, wg, none, x]),
        };
        let merged = self.end_if(scope, &[(self.t.u32_, r, otherwise)])[0];
        if let Some(v) = d.and_then(|d| inst.write(d)) {
            self.define(Key::Data(v), merged);
        }
        Ok(())
    }

    fn ds_out(
        &mut self,
        inst: &Inst,
        dst: &Option<Operand>,
        words: &[Id],
        g: Option<Id>,
    ) -> Result<(), Why> {
        let d = dst.as_ref().and_then(first).ok_or("a destination")?;
        for (k, &w) in words.iter().enumerate() {
            let r = nth(d, k as u8);
            let x = match (g, inst.read(r)) {
                (Some(gc), Some(o)) => {
                    let old = self.data(o)?;
                    self.sel(self.t.u32_, gc, w, old)
                }
                _ => w,
            };
            if let Some(v) = inst.write(r) {
                self.define(Key::Data(v), x);
            }
        }
        Ok(())
    }
}

/// The first destination register of a VALU instruction.
fn valu_or_dst(inst: &Inst) -> Option<Reg> {
    match &inst.fields {
        Fields::Valu(v) => v.dst.as_ref().and_then(first),
        _ => None,
    }
}
