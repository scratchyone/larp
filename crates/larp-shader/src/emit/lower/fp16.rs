//! Native SM 6.2+ 16-bit (`half` / `i16`, `Native16BitOps`) lowering helpers
//! and exhaustive verification tests for hardware that supports native 16-bit
//! shader ops (e.g. Blackwell `HFMA2`).

use super::super::bitcode::{Attr, Bin, Cast, V, pred};
use super::{Lower, Why, host_native16, inline_f16};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Reg, Value};

/// A cached native 16-bit SSA value for one 16-bit half of an IR value.
#[derive(Clone, Copy, Debug)]
pub(super) enum HalfVal {
    F16(V),
    I16(V),
}

/// Whether an optional SDWA modifier uses only 16-bit/32-bit word selections
/// (no byte extraction or sign-extension) so native 16-bit ops apply directly.
pub(super) fn sdwa_word_ok(sd: Option<crate::gfx10::Sdwa>) -> bool {
    match sd {
        None => true,
        Some(s) => {
            s.sext == 0
                && matches!(s.dst_sel, 4 | 5 | 6)
                && matches!(s.src_sel[0], 4 | 5 | 6)
                && matches!(s.src_sel[1], 4 | 5 | 6)
        }
    }
}

/// Same as [`sdwa_word_ok`] for compares (which have no `dst_sel`).
pub(super) fn sdwa_cmp_ok(sd: Option<crate::gfx10::Sdwa>) -> bool {
    match sd {
        None => true,
        Some(s) => {
            s.sext == 0
                && matches!(s.src_sel[0], 4 | 5 | 6)
                && matches!(s.src_sel[1], 4 | 5 | 6)
        }
    }
}

impl Lower<'_> {
    /// Whether this lowering emits native SM 6.2+ 16-bit ops (`half` / `i16`).
    pub(super) fn native_16bit(&self) -> bool {
        (super::super::shader_opt() & super::super::bitcode::opt::NATIVE_16BIT != 0)
            && host_native16()
    }

    /// Removes and returns any cached low/high native 16-bit values for `v`.
    pub(super) fn remove_16(&mut self, v: Value) -> (Option<HalfVal>, Option<HalfVal>) {
        (
            self.half_vals.remove(&(v, false)),
            self.half_vals.remove(&(v, true)),
        )
    }

    /// Restores cached low/high native 16-bit values for `v`.
    pub(super) fn restore_16(&mut self, v: Value, saved: (Option<HalfVal>, Option<HalfVal>)) {
        if let Some(lo) = saved.0 {
            self.half_vals.insert((v, false), lo);
        } else {
            self.half_vals.remove(&(v, false));
        }
        if let Some(hi) = saved.1 {
            self.half_vals.insert((v, true), hi);
        } else {
            self.half_vals.remove(&(v, true));
        }
    }

    /// Returns a cached native `half` for `(v, high)` if present (bitcasting a
    /// cached `i16` in place without widening to `i32`).
    pub(super) fn cached_f16(&mut self, v: Value, high: bool) -> Option<V> {
        let hv = self.half_vals.get(&(v, high)).copied()?;
        Some(match hv {
            HalfVal::F16(h) => h,
            HalfVal::I16(x) => {
                let f16t = self.s.m.half();
                self.s.m.cast(self.cur, Cast::Bitcast, x, f16t)
            }
        })
    }

    /// Returns a cached native `i16` for `(v, high)` if present (bitcasting a
    /// cached `half` in place without widening to `i32`).
    pub(super) fn cached_i16(&mut self, v: Value, high: bool) -> Option<V> {
        let hv = self.half_vals.get(&(v, high)).copied()?;
        Some(match hv {
            HalfVal::I16(x) => x,
            HalfVal::F16(h) => {
                let i16t = self.s.m.int(16);
                self.s.m.cast(self.cur, Cast::Bitcast, h, i16t)
            }
        })
    }

    /// Extracts low or high 16 bits from an `i32` SSA value as a DXIL `i16`.
    pub(super) fn i16_from_i32(&mut self, mut x: V, high: bool) -> V {
        let c = self.cur;
        if high {
            let k16 = self.s.m.i32(16);
            x = self.s.m.bin(c, Bin::LShr, x, k16);
        }
        let i16t = self.s.m.int(16);
        self.s.m.cast(c, Cast::Trunc, x, i16t)
    }

    /// Extracts low or high 16 bits from an `i32` SSA value as a DXIL `half`.
    pub(super) fn half_from_i32(&mut self, x: V, high: bool) -> V {
        let i16v = self.i16_from_i32(x, high);
        let f16t = self.s.m.half();
        self.s.m.cast(self.cur, Cast::Bitcast, i16v, f16t)
    }

    /// Zero-extends a DXIL `i16` into the low 16 bits of an `i32`.
    pub(super) fn i16_to_i32_low(&mut self, x: V) -> V {
        self.s.m.cast(self.cur, Cast::ZExt, x, self.s.t.i32)
    }

    /// Zero-extends a DXIL `half` into the low 16 bits of an `i32`.
    pub(super) fn half_to_i32_low(&mut self, h: V) -> V {
        let c = self.cur;
        let i16t = self.s.m.int(16);
        let i16v = self.s.m.cast(c, Cast::Bitcast, h, i16t);
        self.s.m.cast(c, Cast::ZExt, i16v, self.s.t.i32)
    }

    /// Emits `dx.op.unary.f16` for native `half`.
    pub(super) fn unary_f16(&mut self, op: u32, h: V) -> V {
        let f16t = self.s.m.half();
        self.s.op(self.cur, "unary.f16", Attr::ReadNone, f16t, op, &[h])
    }

    /// Emits `dx.op.binary.f16` for native `half`.
    pub(super) fn binary_f16(&mut self, op: u32, a: V, b: V) -> V {
        let f16t = self.s.m.half();
        self.s
            .op(self.cur, "binary.f16", Attr::ReadNone, f16t, op, &[a, b])
    }

    /// Emits `dx.op.tertiary.f16` FMad (`46`) for native `half` (Blackwell `HFMA`/`HFMA2`).
    pub(super) fn fmad_f16(&mut self, a: V, b: V, c: V) -> V {
        let f16t = self.s.m.half();
        self.s
            .op(self.cur, "tertiary.f16", Attr::ReadNone, f16t, 46, &[a, b, c])
    }

    /// Emits `dx.op.binary.i16` (`IMax=37, IMin=38, UMax=39, UMin=40`) for native `i16`.
    pub(super) fn binary_i16(&mut self, op: u32, a: V, b: V) -> V {
        let i16t = self.s.m.int(16);
        self.s
            .op(self.cur, "binary.i16", Attr::ReadNone, i16t, op, &[a, b])
    }

    /// Emits `dx.op.tertiary.i16` (`IMad=48, UMad=49`) for native `i16`.
    pub(super) fn tertiary_i16(&mut self, op: u32, a: V, b: V, c: V) -> V {
        let i16t = self.s.m.int(16);
        self.s
            .op(self.cur, "tertiary.i16", Attr::ReadNone, i16t, op, &[a, b, c])
    }

    /// Whether a `half` value is NaN, tested in `i16` arithmetic so host drivers
    /// cannot fold `fcmp uno` away under fast-math.
    pub(super) fn is_nan_f16(&mut self, h: V) -> V {
        let c = self.cur;
        let i16t = self.s.m.int(16);
        let bits = self.s.m.cast(c, Cast::Bitcast, h, i16t);
        let mask = self.s.m.i16(0x7FFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mask);
        let inf = self.s.m.i16(0x7C00);
        self.s.m.cmp(c, pred::IUGT, abs, inf)
    }

    /// Native `half` maximum (`max`) or minimum preserving RDNA2 signed-zero ordering.
    pub(super) fn half_max_min(&mut self, max: bool, a: V, b: V) -> V {
        let c = self.cur;
        let r = self.binary_f16(if max { 35 } else { 36 }, a, b);
        if a == b || self.s.m.half_nonzero_k(a) || self.s.m.half_nonzero_k(b) {
            return r;
        }
        let i16t = self.s.m.int(16);
        let f16t = self.s.m.half();
        let ia = self.s.m.cast(c, Cast::Bitcast, a, i16t);
        let ib = self.s.m.cast(c, Cast::Bitcast, b, i16t);
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let mag = self.s.m.i16(0x7FFF);
        let either = self.s.m.bin(c, Bin::And, either, mag);
        let zero = self.s.m.i16(0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        let op = if max { Bin::And } else { Bin::Or };
        let sign = self.s.m.bin(c, op, ia, ib);
        let signed = self.s.m.cast(c, Cast::Bitcast, sign, f16t);
        self.s.m.select(c, zeros, signed, r)
    }

    /// Native `half` median of three matching RDNA2 NaN-returns-min semantics.
    pub(super) fn half_med3(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        let lo = self.binary_f16(36, a, b);
        let hi = self.binary_f16(35, a, b);
        let t = self.binary_f16(36, hi, third);
        let median = self.binary_f16(35, lo, t);
        let least = self.binary_f16(36, lo, third);
        let nan_a = self.is_nan_f16(a);
        let nan_b = self.is_nan_f16(b);
        let nan_3 = self.is_nan_f16(third);
        let any = self.s.m.bin(c, Bin::Or, nan_a, nan_b);
        let any = self.s.m.bin(c, Bin::Or, any, nan_3);
        self.s.m.select(c, any, least, median)
    }

    /// If `op` already has a cached native 16-bit value for half `high`, widens
    /// it directly to `f32` via `fpext` instead of packing and calling `legacyF16ToF32`.
    pub(super) fn try_cached_f16_to_f32(&mut self, inst: &Inst, op: &Operand, high: bool) -> Option<V> {
        if !self.native_16bit() || self.free_on {
            return None;
        }
        let reg_val = match *op {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
            Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
            _ => None,
        }?;
        let h = self.cached_f16(reg_val, high)?;
        Some(self.s.m.cast(self.cur, Cast::FpExt, h, self.s.t.f32))
    }

    /// Reads an operand as a native DXIL `half`, using `half_vals` when safe and applying `abs`/`neg`.
    pub(super) fn half_f16_op(
        &mut self,
        inst: &Inst,
        op: &Operand,
        k: usize,
        high: bool,
        abs: bool,
        neg: bool,
    ) -> Result<V, Why> {
        let c = self.cur;
        if let Operand::Const(kc @ 240..=248) = *op {
            let mut bits = if high { 0 } else { inline_f16(kc) as u16 };
            if abs {
                bits &= 0x7FFF;
            }
            if neg {
                bits ^= 0x8000;
            }
            return Ok(self.s.m.f16(bits));
        }
        let mut h = match self.src0 {
            Some(x) if k == 0 => self.half_from_i32(x, high),
            _ => {
                let reg_val = match *op {
                    Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
                    Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
                    _ => None,
                };
                if !self.free_on
                    && let Some(v) = reg_val
                    && let Some(cached) = self.cached_f16(v, high)
                {
                    cached
                } else {
                    let raw = self.f16_operand(inst, op)?;
                    self.half_from_i32(raw, high)
                }
            }
        };
        if abs {
            h = self.unary_f16(6, h);
        }
        if neg {
            let nz = self.s.m.f16(0x8000);
            h = self.s.m.bin(c, Bin::Sub, nz, h);
        }
        Ok(h)
    }

    /// Source `k` of a 16-bit float instruction as a native `half` with `opsel`/`abs`/`neg`.
    pub(super) fn half_f16_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let mut high = v.opsel >> k & 1 != 0;
        if let Some(sd) = v.sdwa {
            match sd.src_sel.get(k).copied().unwrap_or(6) {
                4 | 6 => {}
                5 => high = true,
                _ => return Err("a byte select on a 16-bit operation"),
            }
        }
        self.half_f16_op(inst, &op, k, high, v.abs >> k & 1 != 0, v.neg >> k & 1 != 0)
    }

    /// Reads an operand as a native DXIL `i16`, using `half_vals` when safe.
    /// `f16_inline` matches `half_src` (`true`) vs `packed_src(..., false)` (`false`).
    pub(super) fn half_i16_op(
        &mut self,
        inst: &Inst,
        op: &Operand,
        k: usize,
        high: bool,
        f16_inline: bool,
    ) -> Result<V, Why> {
        match self.src0 {
            Some(x) if k == 0 => Ok(self.i16_from_i32(x, high)),
            _ => {
                let reg_val = match *op {
                    Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
                    Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
                    _ => None,
                };
                if !self.free_on
                    && let Some(v) = reg_val
                    && let Some(cached) = self.cached_i16(v, high)
                {
                    return Ok(cached);
                }
                let raw = if f16_inline {
                    self.f16_operand(inst, op)?
                } else {
                    self.operand(inst, op)?
                };
                Ok(self.i16_from_i32(raw, high))
            }
        }
    }

    /// Source `k` of a scalar 16-bit integer instruction as a native `i16`.
    pub(super) fn half_i16_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let mut high = v.opsel >> k & 1 != 0;
        if let Some(sd) = v.sdwa {
            match sd.src_sel.get(k).copied().unwrap_or(6) {
                4 | 6 => {}
                5 => high = true,
                _ => return Err("a byte select on a 16-bit operation"),
            }
        }
        self.half_i16_op(inst, &op, k, high, true)
    }

    /// Writes a native `half` result into `inst`'s destination half and caches it when unguarded.
    pub(super) fn write_half_f16(&mut self, inst: &Inst, h: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let mut high = v.opsel >> 3 & 1 != 0;
        let mut keep = true;
        if let Some(sd) = v.sdwa {
            match (sd.dst_sel, sd.dst_unused) {
                (4, 2) => {}
                (5, 2) => high = true,
                (4 | 6, _) => keep = false,
                (5, _) => (high, keep) = (true, false),
                _ => {}
            }
        }
        let x = self.half_to_i32_low(h);
        self.write_half(inst, x, guard)?;
        if guard.is_none()
            && !self.free_on
            && sdwa_word_ok(v.sdwa)
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.half_vals.insert((new, high), HalfVal::F16(h));
            if !keep {
                let z = self.s.m.f16(0);
                self.half_vals.insert((new, !high), HalfVal::F16(z));
            } else if let Some(old) = inst.read(Reg::V(reg))
                && let Some(&other) = self.half_vals.get(&(old, !high))
            {
                self.half_vals.insert((new, !high), other);
            }
        }
        Ok(())
    }

    /// Writes a native `i16` result into `inst`'s destination half and caches it when unguarded.
    pub(super) fn write_half_i16(&mut self, inst: &Inst, val: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let mut high = v.opsel >> 3 & 1 != 0;
        let mut keep = true;
        if let Some(sd) = v.sdwa {
            match (sd.dst_sel, sd.dst_unused) {
                (4, 2) => {}
                (5, 2) => high = true,
                (4 | 6, _) => keep = false,
                (5, _) => (high, keep) = (true, false),
                _ => {}
            }
        }
        let x = self.i16_to_i32_low(val);
        self.write_half(inst, x, guard)?;
        if guard.is_none()
            && !self.free_on
            && sdwa_word_ok(v.sdwa)
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.half_vals.insert((new, high), HalfVal::I16(val));
            if !keep {
                let z = self.s.m.i16(0);
                self.half_vals.insert((new, !high), HalfVal::I16(z));
            } else if let Some(old) = inst.read(Reg::V(reg))
                && let Some(&other) = self.half_vals.get(&(old, !high))
            {
                self.half_vals.insert((new, !high), other);
            }
        }
        Ok(())
    }

    /// Lowers a scalar 16-bit integer `valu16` instruction natively in DXIL `i16`.
    pub(super) fn valu16_int_native(
        &mut self,
        inst: &Inst,
        name: &str,
        guard: Option<V>,
    ) -> Result<(), Why> {
        let c = self.cur;
        let (a, b) = (self.half_i16_src(inst, 0)?, self.half_i16_src(inst, 1)?);
        let r = match name {
            "v_add_nc_u16" => self.s.m.bin(c, Bin::Add, a, b),
            "v_sub_nc_u16" => self.s.m.bin(c, Bin::Sub, a, b),
            "v_subrev_nc_u16" => self.s.m.bin(c, Bin::Sub, b, a),
            "v_mul_lo_u16" => self.s.m.bin(c, Bin::Mul, a, b),
            "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" => {
                let k15 = self.s.m.i16(15);
                let sh = self.s.m.bin(c, Bin::And, a, k15);
                let op = match name {
                    "v_lshlrev_b16" => Bin::Shl,
                    "v_lshrrev_b16" => Bin::LShr,
                    _ => Bin::AShr,
                };
                self.s.m.bin(c, op, b, sh)
            }
            "v_max_i16" => self.binary_i16(37, a, b),
            "v_min_i16" => self.binary_i16(38, a, b),
            "v_max_u16" => self.binary_i16(39, a, b),
            _ => self.binary_i16(40, a, b),
        };
        self.write_half_i16(inst, r, guard)
    }

    /// Lowers a VOP3P `v_pk_*_f16` instruction natively in DXIL `half`.
    pub(super) fn packed16_f16_native(
        &mut self,
        inst: &Inst,
        op: &str,
        guard: Option<V>,
        n: usize,
    ) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let mut h_res = [self.s.m.f16(0); 2];
        let mut halves = Vec::with_capacity(2);
        for (idx, high) in [false, true].into_iter().enumerate() {
            let mut xs = Vec::with_capacity(n);
            for k in 0..n {
                let sop = *v.src.get(k).ok_or("a missing operand")?;
                let sel = if high { v.opsel_hi } else { v.opsel } >> k & 1 != 0;
                let neg = (if high { v.neg_hi } else { v.neg }) >> k & 1 != 0;
                xs.push(self.half_f16_op(inst, &sop, k, sel, false, neg)?);
            }
            let mut r = match op {
                "add_f16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                "mul_f16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                "min_f16" => self.half_max_min(false, xs[0], xs[1]),
                "max_f16" => self.half_max_min(true, xs[0], xs[1]),
                _ => self.fmad_f16(xs[0], xs[1], xs[2]),
            };
            if v.clamp {
                r = self.unary_f16(7, r);
            }
            h_res[idx] = r;
            halves.push(self.half_to_i32_low(r));
        }
        let k16 = self.s.m.i32(16);
        let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
        let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a packed result outside a VGPR");
        };
        self.write(inst, Reg::V(reg), r, guard);
        if guard.is_none()
            && !self.free_on
            && v.sdwa.is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.half_vals.insert((new, false), HalfVal::F16(h_res[0]));
            self.half_vals.insert((new, true), HalfVal::F16(h_res[1]));
        }
        Ok(())
    }

    /// Lowers a VOP3P `v_pk_*_u16` / `v_pk_*_i16` / `v_pk_*_b16` instruction natively in DXIL `i16`.
    pub(super) fn packed16_i16_native(
        &mut self,
        inst: &Inst,
        op: &str,
        guard: Option<V>,
        n: usize,
    ) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let mut i_res = [self.s.m.i16(0); 2];
        let mut halves = Vec::with_capacity(2);
        for (idx, high) in [false, true].into_iter().enumerate() {
            let mut xs = Vec::with_capacity(n);
            for k in 0..n {
                let sop = *v.src.get(k).ok_or("a missing operand")?;
                let sel = if high { v.opsel_hi } else { v.opsel } >> k & 1 != 0;
                xs.push(self.half_i16_op(inst, &sop, k, sel, false)?);
            }
            let r = match op {
                "add_u16" | "add_i16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                "sub_u16" | "sub_i16" => self.s.m.bin(c, Bin::Sub, xs[0], xs[1]),
                "mul_lo_u16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                "mad_u16" => self.tertiary_i16(49, xs[0], xs[1], xs[2]),
                "mad_i16" => self.tertiary_i16(48, xs[0], xs[1], xs[2]),
                "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16" => {
                    let k15 = self.s.m.i16(15);
                    let sh = self.s.m.bin(c, Bin::And, xs[0], k15);
                    let bop = match op {
                        "lshlrev_b16" => Bin::Shl,
                        "lshrrev_b16" => Bin::LShr,
                        _ => Bin::AShr,
                    };
                    self.s.m.bin(c, bop, xs[1], sh)
                }
                "max_i16" => self.binary_i16(37, xs[0], xs[1]),
                "min_i16" => self.binary_i16(38, xs[0], xs[1]),
                "max_u16" => self.binary_i16(39, xs[0], xs[1]),
                _ => self.binary_i16(40, xs[0], xs[1]),
            };
            i_res[idx] = r;
            halves.push(self.i16_to_i32_low(r));
        }
        let k16 = self.s.m.i32(16);
        let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
        let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a packed result outside a VGPR");
        };
        self.write(inst, Reg::V(reg), r, guard);
        if guard.is_none()
            && !self.free_on
            && v.sdwa.is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.half_vals.insert((new, false), HalfVal::I16(i_res[0]));
            self.half_vals.insert((new, true), HalfVal::I16(i_res[1]));
        }
        Ok(())
    }
}
