// SPDX-License-Identifier: GPL-3.0-or-later
//! Scalar ALU opcodes (SOP1, SOP2, SOPC, SOPK) and their SCC results.
//!
//! Shape: the op's `d` is SDST (`None` for compares) and
//! `sd` is SCC out; an op whose pseudocode does not write SCC returns `sd: None` and
//! the interpreter keeps the old SCC. SCC in, where read, is the last source
//! (`Ty::Bit`). 64-bit operands are `Ty::B64`. A SOPK SIMM16 arrives raw (`Ty::B16`)
//! and the op extends it; read-modify-write destinations (`s_addk_i32`,
//! `s_mulk_i32`, `s_bitset*`) take the old SDST value as a source. `mode` is unused.

use super::{field, find_lsb, find_msb_from_top, iop};
use crate::bv::Bv;
use crate::ops::{LaneIn, LaneOut, Op};

fn nz<B: Bv>(d: B) -> LaneOut<B> {
    let scc = d.any();
    LaneOut::both(d, scc)
}

fn scc<B: Bv>(b: B) -> LaneOut<B> {
    LaneOut::bit(b)
}

/// Signed overflow of `d = a + b`: the operands agree in sign and `d` does not.
fn add_overflow<B: Bv>(a: &B, b: &B, d: &B) -> B {
    a.msb().eq(&b.msb()).and(&a.msb().ne(&d.msb()))
}

// ---------------------------------------------------------------------------
// Arithmetic.

/// D = S0 + S1; SCC = unsigned carry out.
pub fn s_add_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let s = i.src[0].zext(33).add(&i.src[1].zext(33));
    LaneOut::both(s.trunc(32), s.bit(32))
}

/// D = S0 + S1 + SCC; SCC = unsigned carry out.
pub fn s_addc_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let s = i.src[0]
        .zext(33)
        .add(&i.src[1].zext(33))
        .add(&i.src[2].zext(33));
    LaneOut::both(s.trunc(32), s.bit(32))
}

/// D = S0 - S1; SCC = S1 > S0 (unsigned borrow).
pub fn s_sub_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (a, b) = (&i.src[0], &i.src[1]);
    LaneOut::both(a.sub(b), b.ugt(a))
}

/// D = S0 - S1 - SCC; SCC = S1 + SCC > S0 (in 33 bits).
pub fn s_subb_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (a, b, c) = (&i.src[0], &i.src[1], &i.src[2]);
    let borrow = b.zext(33).add(&c.zext(33)).ugt(&a.zext(33));
    LaneOut::both(a.sub(b).sub(&c.zext(32)), borrow)
}

/// D = S0 + S1; SCC = signed overflow.
pub fn s_add_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (a, b) = (&i.src[0], &i.src[1]);
    let d = a.add(b);
    let o = add_overflow(a, b, &d);
    LaneOut::both(d, o)
}

/// D = S0 - S1; SCC = signed overflow (signs differ and D's sign differs from S0's).
pub fn s_sub_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (a, b) = (&i.src[0], &i.src[1]);
    let d = a.sub(b);
    let o = a.msb().ne(&b.msb()).and(&a.msb().ne(&d.msb()));
    LaneOut::both(d, o)
}

/// D = D + signext(SIMM16); SCC = signed overflow.
pub fn s_addk_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (a, k) = (&i.src[0], i.src[1].sext(32));
    let d = a.add(&k);
    let o = add_overflow(a, &k, &d);
    LaneOut::both(d, o)
}

/// D = D * signext(SIMM16) (low 32 bits); SCC unchanged.
pub fn s_mulk_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].mul(&i.src[1].sext(32)))
}

/// Low 32 bits of the product; SCC unchanged.
pub fn s_mul_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].mul(&i.src[1]))
}

/// High 32 bits of the unsigned product; SCC unchanged.
pub fn s_mul_hi_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].zext(64).mul(&i.src[1].zext(64)).extract(63, 32))
}

/// D = |S0| (0x80000000 stays 0x80000000); SCC = D != 0.
pub fn s_abs_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let x = &i.src[0];
    nz(B::ite(&x.msb(), &x.neg(), x))
}

/// SCC = (S0 < S1), signed.
pub fn s_min_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (a, b) = (&i.src[0], &i.src[1]);
    let c = a.slt(b);
    LaneOut::both(B::ite(&c, a, b), c)
}

pub fn s_min_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (a, b) = (&i.src[0], &i.src[1]);
    let c = a.ult(b);
    LaneOut::both(B::ite(&c, a, b), c)
}

/// SCC = (S0 > S1), signed.
pub fn s_max_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (a, b) = (&i.src[0], &i.src[1]);
    let c = a.sgt(b);
    LaneOut::both(B::ite(&c, a, b), c)
}

pub fn s_max_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (a, b) = (&i.src[0], &i.src[1]);
    let c = a.ugt(b);
    LaneOut::both(B::ite(&c, a, b), c)
}

// ---------------------------------------------------------------------------
// Moves and selects (SCC unchanged).

pub fn s_mov<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].clone())
}

/// D = signext(SIMM16).
pub fn s_movk_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].sext(32))
}

/// D = SCC ? S0 : S1.
pub fn s_cselect<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(B::ite(&i.src[2], &i.src[0], &i.src[1]))
}

// ---------------------------------------------------------------------------
// Bitwise (SCC = D != 0).

pub fn s_and<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].and(&i.src[1]))
}

pub fn s_or<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].or(&i.src[1]))
}

pub fn s_xor<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].xor(&i.src[1]))
}

pub fn s_andn2<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].and(&i.src[1].not()))
}

pub fn s_orn2<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].or(&i.src[1].not()))
}

pub fn s_not<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].not())
}

// ---------------------------------------------------------------------------
// Shifts (count S1[4:0] for 32-bit data, S1[5:0] for 64-bit; SCC = D != 0).

fn count<B: Bv>(i: &LaneIn<B>) -> B {
    let w = i.src[0].width();
    field(&i.src[1], if w == 64 { 6 } else { 5 }, w)
}

pub fn s_lshl<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].shl(&count(i)))
}

pub fn s_lshr<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].lshr(&count(i)))
}

pub fn s_ashr_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].ashr(&count(i)))
}

// ---------------------------------------------------------------------------
// Bitfields and bit counts.

/// D = ((1 << S0[4:0]) - 1) << S1[4:0]; SCC unchanged.
pub fn s_bfm_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let w = field(&i.src[0], 5, 32);
    LaneOut::d(w.k(1).shl(&w).subi(1).shl(&field(&i.src[1], 5, 32)))
}

/// Offset S1[4:0], width S1[22:16] (7 bits, so 0..=127).
///
/// The guide writes the mask as `(1 << width) - 1`, undefined in C for a width of
/// 32 or more; this reads it as all ones there (the field runs to bit 31), the value
/// a 32-bit shift that clears at or beyond the width gives. Measured for the signed
/// form on gfx1035 (AnyPS5): offset 23, width 37 of 0xbde5c099 gives 0xffffff7b,
/// the arithmetic shift; the unsigned form is read the same way, unmeasured.
fn bfe_fields<B: Bv>(i: &LaneIn<B>) -> (B, B) {
    (field(&i.src[1], 5, 32), i.src[1].extract(22, 16).zext(32))
}

/// D = (S0 >> off) & ((1 << width) - 1); SCC = D != 0.
pub fn s_bfe_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (off, w) = bfe_fields(i);
    let mask = w.k(1).shl(&w).subi(1);
    nz(i.src[0].lshr(&off).and(&mask))
}

/// The field sign-extended from its top bit: 0 for width 0; for width >= 32 the
/// whole arithmetic shift `S0.i >> off` (see [`bfe_fields`]); SCC = D != 0.
pub fn s_bfe_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (off, w) = bfe_fields(i);
    let t = i.src[0].ashr(&off);
    let wide = w.uge(&w.k(32));
    let up = w.k(32).sub(&w); // valid for w in 0..=32; w = 0 shifts everything out
    nz(B::ite(&wide, &t, &t.shl(&up).ashr(&up)))
}

/// D[S0[4:0]] = 0, other bits of the old D kept (src: [S0, D]); SCC unchanged.
pub fn s_bitset0_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let bit = i.src[1].k(1).shl(&field(&i.src[0], 5, 32));
    LaneOut::d(i.src[1].and(&bit.not()))
}

/// D[S0[4:0]] = 1, other bits of the old D kept (src: [S0, D]); SCC unchanged.
pub fn s_bitset1_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let bit = i.src[1].k(1).shl(&field(&i.src[0], 5, 32));
    LaneOut::d(i.src[1].or(&bit))
}

/// Bit reverse; SCC unchanged.
pub fn s_brev_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].bitrev())
}

/// D = count of ones (32-bit result for both widths); SCC = D != 0.
pub fn s_bcnt1_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].popcount().resize(32))
}

/// First one from the LSB, -1 if none; SCC unchanged.
pub fn s_ff1_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(find_lsb(&i.src[0]))
}

/// Zeros above the first one from the MSB, -1 if none; SCC unchanged.
pub fn s_flbit_i32_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(find_msb_from_top(&i.src[0]))
}

// ---------------------------------------------------------------------------
// Compares (SCC only).

macro_rules! scmp {
    ($($name:ident: $e:expr;)*) => {
        $(
            pub fn $name<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
                let f: fn(&B, &B) -> B = $e;
                scc(f(&i.src[0], &i.src[1]))
            }
        )*
    };
}

scmp! {
    s_cmp_eq: |a, b| a.eq(b);
    s_cmp_lg: |a, b| a.ne(b);
    s_cmp_gt_i32: |a, b| a.sgt(b);
    s_cmp_ge_i32: |a, b| a.sge(b);
    s_cmp_lt_i32: |a, b| a.slt(b);
    s_cmp_le_i32: |a, b| a.sle(b);
    s_cmp_gt_u32: |a, b| a.ugt(b);
    s_cmp_ge_u32: |a, b| a.uge(b);
    s_cmp_lt_u32: |a, b| a.ult(b);
    s_cmp_le_u32: |a, b| a.ule(b);
    s_cmpk_eq_i32: |a, k| a.eq(&k.sext(32));
    s_cmpk_lg_i32: |a, k| a.ne(&k.sext(32));
    s_cmpk_gt_i32: |a, k| a.sgt(&k.sext(32));
    s_cmpk_lt_i32: |a, k| a.slt(&k.sext(32));
    s_cmpk_eq_u32: |a, k| a.eq(&k.zext(32));
    s_cmpk_gt_u32: |a, k| a.ugt(&k.zext(32));
    s_cmpk_lt_u32: |a, k| a.ult(&k.zext(32));
}

pub fn ops() -> Vec<Op> {
    vec![
        // SOP2
        iop!("s_add_u32", s_add_u32, [B32, B32] -> B32 + sd),
        iop!("s_sub_u32", s_sub_u32, [B32, B32] -> B32 + sd),
        iop!("s_add_i32", s_add_i32, [B32, B32] -> B32 + sd),
        iop!("s_sub_i32", s_sub_i32, [B32, B32] -> B32 + sd),
        iop!("s_addc_u32", s_addc_u32, [B32, B32, Bit] -> B32 + sd),
        iop!("s_subb_u32", s_subb_u32, [B32, B32, Bit] -> B32 + sd),
        iop!("s_min_i32", s_min_i32, [B32, B32] -> B32 + sd),
        iop!("s_min_u32", s_min_u32, [B32, B32] -> B32 + sd),
        iop!("s_max_i32", s_max_i32, [B32, B32] -> B32 + sd),
        iop!("s_max_u32", s_max_u32, [B32, B32] -> B32 + sd),
        iop!("s_cselect_b32", s_cselect, [B32, B32, Bit] -> B32),
        iop!("s_cselect_b64", s_cselect, [B64, B64, Bit] -> B64),
        iop!("s_and_b32", s_and, [B32, B32] -> B32 + sd),
        iop!("s_and_b64", s_and, [B64, B64] -> B64 + sd),
        iop!("s_or_b32", s_or, [B32, B32] -> B32 + sd),
        iop!("s_or_b64", s_or, [B64, B64] -> B64 + sd),
        iop!("s_xor_b32", s_xor, [B32, B32] -> B32 + sd),
        iop!("s_xor_b64", s_xor, [B64, B64] -> B64 + sd),
        iop!("s_andn2_b32", s_andn2, [B32, B32] -> B32 + sd),
        iop!("s_andn2_b64", s_andn2, [B64, B64] -> B64 + sd),
        iop!("s_orn2_b32", s_orn2, [B32, B32] -> B32 + sd),
        iop!("s_lshl_b32", s_lshl, [B32, B32] -> B32 + sd),
        iop!("s_lshl_b64", s_lshl, [B64, B32] -> B64 + sd),
        iop!("s_lshr_b32", s_lshr, [B32, B32] -> B32 + sd),
        iop!("s_lshr_b64", s_lshr, [B64, B32] -> B64 + sd),
        iop!("s_ashr_i32", s_ashr_i32, [B32, B32] -> B32 + sd),
        iop!("s_bfm_b32", s_bfm_b32, [B32, B32] -> B32),
        iop!("s_mul_i32", s_mul_i32, [B32, B32] -> B32),
        iop!("s_bfe_u32", s_bfe_u32, [B32, B32] -> B32 + sd),
        iop!("s_bfe_i32", s_bfe_i32, [B32, B32] -> B32 + sd),
        iop!("s_mul_hi_u32", s_mul_hi_u32, [B32, B32] -> B32),
        // SOPK
        iop!("s_movk_i32", s_movk_i32, [B16] -> B32),
        iop!("s_cmpk_eq_i32", s_cmpk_eq_i32, [B32, B16] -> sd),
        iop!("s_cmpk_lg_i32", s_cmpk_lg_i32, [B32, B16] -> sd),
        iop!("s_cmpk_gt_i32", s_cmpk_gt_i32, [B32, B16] -> sd),
        iop!("s_cmpk_lt_i32", s_cmpk_lt_i32, [B32, B16] -> sd),
        iop!("s_cmpk_eq_u32", s_cmpk_eq_u32, [B32, B16] -> sd),
        iop!("s_cmpk_gt_u32", s_cmpk_gt_u32, [B32, B16] -> sd),
        iop!("s_cmpk_lt_u32", s_cmpk_lt_u32, [B32, B16] -> sd),
        iop!("s_addk_i32", s_addk_i32, [B32, B16] -> B32 + sd),
        iop!("s_mulk_i32", s_mulk_i32, [B32, B16] -> B32),
        // SOP1
        iop!("s_mov_b32", s_mov, [B32] -> B32),
        iop!("s_mov_b64", s_mov, [B64] -> B64),
        iop!("s_not_b32", s_not, [B32] -> B32 + sd),
        iop!("s_not_b64", s_not, [B64] -> B64 + sd),
        iop!("s_brev_b32", s_brev_b32, [B32] -> B32),
        iop!("s_bcnt1_i32_b32", s_bcnt1_i32, [B32] -> B32 + sd),
        iop!("s_bcnt1_i32_b64", s_bcnt1_i32, [B64] -> B32 + sd),
        iop!("s_ff1_i32_b32", s_ff1_i32, [B32] -> B32),
        iop!("s_ff1_i32_b64", s_ff1_i32, [B64] -> B32),
        iop!("s_flbit_i32_b32", s_flbit_i32_b32, [B32] -> B32),
        iop!("s_bitset0_b32", s_bitset0_b32, [B32, B32] -> B32),
        iop!("s_bitset1_b32", s_bitset1_b32, [B32, B32] -> B32),
        iop!("s_abs_i32", s_abs_i32, [B32] -> B32 + sd),
        // SOPC
        iop!("s_cmp_eq_u32", s_cmp_eq, [B32, B32] -> sd),
        iop!("s_cmp_lg_u32", s_cmp_lg, [B32, B32] -> sd),
        iop!("s_cmp_gt_i32", s_cmp_gt_i32, [B32, B32] -> sd),
        iop!("s_cmp_ge_i32", s_cmp_ge_i32, [B32, B32] -> sd),
        iop!("s_cmp_lt_i32", s_cmp_lt_i32, [B32, B32] -> sd),
        iop!("s_cmp_le_i32", s_cmp_le_i32, [B32, B32] -> sd),
        iop!("s_cmp_gt_u32", s_cmp_gt_u32, [B32, B32] -> sd),
        iop!("s_cmp_ge_u32", s_cmp_ge_u32, [B32, B32] -> sd),
        iop!("s_cmp_lt_u32", s_cmp_lt_u32, [B32, B32] -> sd),
        iop!("s_cmp_le_u32", s_cmp_le_u32, [B32, B32] -> sd),
        iop!("s_cmp_eq_u64", s_cmp_eq, [B64, B64] -> sd),
        iop!("s_cmp_lg_u64", s_cmp_lg, [B64, B64] -> sd),
    ]
}
