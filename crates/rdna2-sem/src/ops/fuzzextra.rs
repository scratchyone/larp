//! Opcodes outside the console corpus's 462 (encoding, opcode) pairs that the
//! synthetic fuzz generator (larp-shader-fuzz, generic weights) emits, so the
//! fuzz oracle (HOME-3090) can run its programs: VOP2/VOP3 forms and aliases
//! of meanings the families already have, the remaining VOPC predicates, and
//! the 64-bit and remaining 32-bit SALU logic, bit and compare forms.
//!
//! Every meaning here is the RDNA2 guide's pseudocode, built from the family
//! helpers (`fp::compare` through [`farith::cmp`], [`farith::v_fma_f32`], the
//! int bit scans); `v_cmpx_*` forms come from these by `wave::find_op`.
//! Checked by tests/fuzzextra.rs against independent plain-Rust references.

use super::farith::{self, Pred};
use super::int::{field, find_lsb, find_msb_from_top, iop};
use super::{LaneIn, LaneOut, Op, Ty};
use crate::bv::Bv;
use crate::fp::{F16, F32};
use crate::mode::{ctl16, ctl32};
use crate::op;

// ---------------------------------------------------------------------------
// VALU forms and aliases.

/// D = S0 - S1; borrow out = S1 > S0 (VOP3B).
pub fn v_sub_co_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (a, b) = (&i.src[0], &i.src[1]);
    LaneOut::both(a.sub(b), b.ugt(a))
}

/// D = S1 - S0; borrow out = S0 > S1 (VOP3B).
pub fn v_subrev_co_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (a, b) = (&i.src[0], &i.src[1]);
    LaneOut::both(b.sub(a), a.ugt(b))
}

/// Without clamp (an integer clamp is refused by `valu`), the wrapping sum.
pub fn v_add_nc_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].add(&i.src[1]))
}

pub fn v_sub_nc_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].sub(&i.src[1]))
}

/// The low 32 bits of the product are the same signed or unsigned.
pub fn v_mul_lo_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].mul(&i.src[1]))
}

pub fn v_xor3_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].xor(&i.src[1]).xor(&i.src[2]))
}

pub fn v_max3_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].smax(&i.src[1]).smax(&i.src[2]))
}

pub fn v_min3_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].smin(&i.src[1]).smin(&i.src[2]))
}

// ---------------------------------------------------------------------------
// VOPC: float predicates not in farith, integer predicates not in int.

macro_rules! fcmps {
    ($($name:ident = $f:ident $ctl:ident $p:ident;)*) => {
        $(pub fn $name<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
            LaneOut::bit(farith::cmp($f, Pred::$p, &i.src[0], &i.src[1], &$ctl(&i.mode)))
        })*
    };
}
fcmps! {
    v_cmp_f_f32 = F32 ctl32 F;
    v_cmp_o_f32 = F32 ctl32 O;
    v_cmp_u_f32 = F32 ctl32 U;
    v_cmp_nlg_f32 = F32 ctl32 Nlg;
    v_cmp_tru_f32 = F32 ctl32 Tru;
    v_cmp_f_f16 = F16 ctl16 F;
    v_cmp_ge_f16 = F16 ctl16 Ge;
    v_cmp_lg_f16 = F16 ctl16 Lg;
    v_cmp_o_f16 = F16 ctl16 O;
    v_cmp_u_f16 = F16 ctl16 U;
    v_cmp_nge_f16 = F16 ctl16 Nge;
    v_cmp_nlg_f16 = F16 ctl16 Nlg;
    v_cmp_ngt_f16 = F16 ctl16 Ngt;
    v_cmp_nle_f16 = F16 ctl16 Nle;
    v_cmp_tru_f16 = F16 ctl16 Tru;
}

pub fn v_cmp_class_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::bit(farith::class(F16, &i.src[0], &i.src[1]))
}

macro_rules! icmps {
    ($($name:ident: $e:expr;)*) => {
        $(pub fn $name<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
            let f: fn(&B, &B) -> B = $e;
            LaneOut::bit(f(&i.src[0], &i.src[1]))
        })*
    };
}
icmps! {
    cmp_f: |_, _| B::f();
    cmp_t: |_, _| B::t();
    cmp_eq: |a, b| a.eq(b);
    cmp_ne: |a, b| a.ne(b);
    cmp_lt_i: |a, b| a.slt(b);
    cmp_le_i: |a, b| a.sle(b);
    cmp_gt_i: |a, b| a.sgt(b);
    cmp_ge_i: |a, b| a.sge(b);
    cmp_lt_u: |a, b| a.ult(b);
    cmp_le_u: |a, b| a.ule(b);
    cmp_gt_u: |a, b| a.ugt(b);
    cmp_ge_u: |a, b| a.uge(b);
}

// ---------------------------------------------------------------------------
// SALU.

fn nz<B: Bv>(d: B) -> LaneOut<B> {
    let scc = d.any();
    LaneOut::both(d, scc)
}

pub fn s_xnor<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].xor(&i.src[1]).not())
}

pub fn s_nand<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].and(&i.src[1]).not())
}

pub fn s_nor<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].or(&i.src[1]).not())
}

pub fn s_orn2<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].or(&i.src[1].not()))
}

/// D = S0.i64 >> S1[5:0]; SCC = D != 0.
pub fn s_ashr_i64<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].ashr(&field(&i.src[1], 6, 64)))
}

/// Offset S1[5:0], width S1[22:16] (0..=127); a width of 64 or more takes the
/// whole shifted value, as the 32-bit forms read the guide's `(1 << w) - 1`.
fn bfe64_fields<B: Bv>(i: &LaneIn<B>) -> (B, B) {
    (field(&i.src[1], 6, 64), i.src[1].extract(22, 16).zext(64))
}

pub fn s_bfe_u64<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (off, w) = bfe64_fields(i);
    let mask = w.k(1).shl(&w).subi(1);
    let mask = B::ite(&w.uge(&w.k(64)), &B::ones(64), &mask);
    nz(i.src[0].lshr(&off).and(&mask))
}

pub fn s_bfe_i64<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (off, w) = bfe64_fields(i);
    let t = i.src[0].ashr(&off);
    let wide = w.uge(&w.k(64));
    let up = w.k(64).sub(&w);
    nz(B::ite(&wide, &t, &t.shl(&up).ashr(&up)))
}

/// D = ((1 << S0[5:0]) - 1) << S1[5:0]; SCC unchanged.
pub fn s_bfm_b64<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let w = field(&i.src[0], 6, 64);
    LaneOut::d(w.k(1).shl(&w).subi(1).shl(&field(&i.src[1], 6, 64)))
}

pub fn s_brev_b64<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].bitrev())
}

/// D[S0[5:0]] = 0 (src: [S0, D]); SCC unchanged.
pub fn s_bitset0_b64<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let bit = i.src[1].k(1).shl(&field(&i.src[0], 6, 64));
    LaneOut::d(i.src[1].and(&bit.not()))
}

pub fn s_bitset1_b64<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let bit = i.src[1].k(1).shl(&field(&i.src[0], 6, 64));
    LaneOut::d(i.src[1].or(&bit))
}

/// Count of zeros (32-bit result); SCC = D != 0.
pub fn s_bcnt0_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    nz(i.src[0].not().popcount().resize(32))
}

/// First zero from the LSB, -1 if none; SCC unchanged.
pub fn s_ff0_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(find_lsb(&i.src[0].not()))
}

/// Zeros above the first one from the MSB, -1 if none (64-bit source).
pub fn s_flbit_i32_b64<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(find_msb_from_top(&i.src[0]))
}

/// Bits from the MSB equal to the sign before the first that is not, -1 when
/// every bit is the sign (0 and -1); both widths.
pub fn s_flbit_i32_signed<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let x = &i.src[0];
    LaneOut::d(find_msb_from_top(&x.xor(&x.ashri(x.width() - 1))))
}

/// D = (S0 << n) + S1; SCC = the sum does not fit in 32 bits (shifted-out bits
/// included).
fn lshl_add<B: Bv>(i: &LaneIn<B>, n: u32) -> LaneOut<B> {
    let s = i.src[0].zext(64).shli(n).add(&i.src[1].zext(64));
    LaneOut::both(s.trunc(32), s.extract(63, 32).any())
}

pub fn s_lshl1_add_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    lshl_add(i, 1)
}
pub fn s_lshl2_add_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    lshl_add(i, 2)
}
pub fn s_lshl3_add_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    lshl_add(i, 3)
}
pub fn s_lshl4_add_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    lshl_add(i, 4)
}

pub fn s_mul_hi_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].sext(64).mul(&i.src[1].sext(64)).extract(63, 32))
}

pub fn s_pack_ll_b32_b16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[1].extract(15, 0).concat(&i.src[0].extract(15, 0)))
}
pub fn s_pack_lh_b32_b16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[1].extract(31, 16).concat(&i.src[0].extract(15, 0)))
}
pub fn s_pack_hh_b32_b16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[1].extract(31, 16).concat(&i.src[0].extract(31, 16)))
}

pub fn s_sext_i32_i8<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].trunc(8).sext(32))
}
pub fn s_sext_i32_i16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].trunc(16).sext(32))
}

macro_rules! scmps {
    ($($name:ident: $e:expr;)*) => {
        $(pub fn $name<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
            let f: fn(&B, &B) -> B = $e;
            LaneOut::bit(f(&i.src[0], &i.src[1]))
        })*
    };
}
scmps! {
    s_cmpk_lg_u32: |a, k| a.ne(&k.zext(32));
    s_cmpk_ge_i32: |a, k| a.sge(&k.sext(32));
    s_cmpk_le_i32: |a, k| a.sle(&k.sext(32));
    s_cmpk_ge_u32: |a, k| a.uge(&k.zext(32));
    s_cmpk_le_u32: |a, k| a.ule(&k.zext(32));
}

macro_rules! cmp_op {
    ($name:literal, $f:ident, $t:ident) => {
        Op { src: &[Ty::$t, Ty::$t], dst: None, sd: true, ..op!($name, $f, [$t, $t] -> $t) }
    };
}
macro_rules! icmp_op {
    ($name:literal, $f:ident, $t:ident) => {
        Op { src: &[Ty::$t, Ty::$t], dst: None, sd: true, float_mods: false, ..op!($name, $f, [$t, $t] -> $t) }
    };
}

pub fn ops() -> Vec<Op> {
    vec![
        // src: [S0, K, S1] (the decoder puts the literal second).
        op!("v_fmamk_f32", v_fma_f32, [F32, F32, F32] -> F32),
        iop!("v_sub_co_u32", v_sub_co_u32, [B32, B32] -> B32 + sd),
        iop!("v_subrev_co_u32", v_subrev_co_u32, [B32, B32] -> B32 + sd),
        iop!("v_add_nc_i32", v_add_nc_i32, [B32, B32] -> B32),
        iop!("v_sub_nc_i32", v_sub_nc_i32, [B32, B32] -> B32),
        iop!("v_mul_lo_i32", v_mul_lo_i32, [B32, B32] -> B32),
        iop!("v_xor3_b32", v_xor3_b32, [B32, B32, B32] -> B32),
        iop!("v_max3_i32", v_max3_i32, [B32, B32, B32] -> B32),
        iop!("v_min3_i32", v_min3_i32, [B32, B32, B32] -> B32),
        // Float compares.
        cmp_op!("v_cmp_f_f32", v_cmp_f_f32, F32),
        cmp_op!("v_cmp_o_f32", v_cmp_o_f32, F32),
        cmp_op!("v_cmp_u_f32", v_cmp_u_f32, F32),
        cmp_op!("v_cmp_nlg_f32", v_cmp_nlg_f32, F32),
        cmp_op!("v_cmp_tru_f32", v_cmp_tru_f32, F32),
        cmp_op!("v_cmp_f_f16", v_cmp_f_f16, F16),
        cmp_op!("v_cmp_ge_f16", v_cmp_ge_f16, F16),
        cmp_op!("v_cmp_lg_f16", v_cmp_lg_f16, F16),
        cmp_op!("v_cmp_o_f16", v_cmp_o_f16, F16),
        cmp_op!("v_cmp_u_f16", v_cmp_u_f16, F16),
        cmp_op!("v_cmp_nge_f16", v_cmp_nge_f16, F16),
        cmp_op!("v_cmp_nlg_f16", v_cmp_nlg_f16, F16),
        cmp_op!("v_cmp_ngt_f16", v_cmp_ngt_f16, F16),
        cmp_op!("v_cmp_nle_f16", v_cmp_nle_f16, F16),
        cmp_op!("v_cmp_tru_f16", v_cmp_tru_f16, F16),
        // Like v_cmp_class_f32: S0 the value (f16), S1 the class mask (no modifiers on it).
        Op { src: &[Ty::F16, Ty::B32], dst: None, sd: true, ..op!("v_cmp_class_f16", v_cmp_class_f16, [F16, B32] -> F16) },
        // v_cmpx_class: `wave::find_op` derives no v_cmpx from the class compares.
        Op { name: "v_cmpx_class_f32", ..farith::ops().into_iter().find(|o| o.name == "v_cmp_class_f32").unwrap() },
        Op { src: &[Ty::F16, Ty::B32], dst: None, sd: true, ..op!("v_cmpx_class_f16", v_cmp_class_f16, [F16, B32] -> F16) },
        // Integer compares.
        icmp_op!("v_cmp_f_i32", cmp_f, B32),
        icmp_op!("v_cmp_t_i32", cmp_t, B32),
        icmp_op!("v_cmp_ne_i32", cmp_ne, B32),
        icmp_op!("v_cmp_f_u32", cmp_f, B32),
        icmp_op!("v_cmp_t_u32", cmp_t, B32),
        icmp_op!("v_cmp_f_i64", cmp_f, B64),
        icmp_op!("v_cmp_t_i64", cmp_t, B64),
        icmp_op!("v_cmp_eq_i64", cmp_eq, B64),
        icmp_op!("v_cmp_ne_i64", cmp_ne, B64),
        icmp_op!("v_cmp_lt_i64", cmp_lt_i, B64),
        icmp_op!("v_cmp_le_i64", cmp_le_i, B64),
        icmp_op!("v_cmp_gt_i64", cmp_gt_i, B64),
        icmp_op!("v_cmp_ge_i64", cmp_ge_i, B64),
        icmp_op!("v_cmp_f_u64", cmp_f, B64),
        icmp_op!("v_cmp_t_u64", cmp_t, B64),
        icmp_op!("v_cmp_lt_u64", cmp_lt_u, B64),
        icmp_op!("v_cmp_le_u64", cmp_le_u, B64),
        icmp_op!("v_cmp_gt_u64", cmp_gt_u, B64),
        icmp_op!("v_cmp_ge_u64", cmp_ge_u, B64),
        icmp_op!("v_cmp_eq_i16", cmp_eq, B16),
        icmp_op!("v_cmp_ne_i16", cmp_ne, B16),
        icmp_op!("v_cmp_lt_i16", cmp_lt_i, B16),
        icmp_op!("v_cmp_le_i16", cmp_le_i, B16),
        icmp_op!("v_cmp_gt_i16", cmp_gt_i, B16),
        icmp_op!("v_cmp_ge_i16", cmp_ge_i, B16),
        icmp_op!("v_cmp_ne_u16", cmp_ne, B16),
        icmp_op!("v_cmp_lt_u16", cmp_lt_u, B16),
        icmp_op!("v_cmp_le_u16", cmp_le_u, B16),
        icmp_op!("v_cmp_gt_u16", cmp_gt_u, B16),
        icmp_op!("v_cmp_ge_u16", cmp_ge_u, B16),
        // SALU.
        iop!("s_xnor_b32", s_xnor, [B32, B32] -> B32 + sd),
        iop!("s_xnor_b64", s_xnor, [B64, B64] -> B64 + sd),
        iop!("s_nand_b32", s_nand, [B32, B32] -> B32 + sd),
        iop!("s_nand_b64", s_nand, [B64, B64] -> B64 + sd),
        iop!("s_nor_b32", s_nor, [B32, B32] -> B32 + sd),
        iop!("s_nor_b64", s_nor, [B64, B64] -> B64 + sd),
        iop!("s_orn2_b64", s_orn2, [B64, B64] -> B64 + sd),
        iop!("s_ashr_i64", s_ashr_i64, [B64, B32] -> B64 + sd),
        iop!("s_bfe_u64", s_bfe_u64, [B64, B32] -> B64 + sd),
        iop!("s_bfe_i64", s_bfe_i64, [B64, B32] -> B64 + sd),
        iop!("s_bfm_b64", s_bfm_b64, [B32, B32] -> B64),
        iop!("s_brev_b64", s_brev_b64, [B64] -> B64),
        iop!("s_bitset0_b64", s_bitset0_b64, [B32, B64] -> B64),
        iop!("s_bitset1_b64", s_bitset1_b64, [B32, B64] -> B64),
        iop!("s_bcnt0_i32_b32", s_bcnt0_i32, [B32] -> B32 + sd),
        iop!("s_bcnt0_i32_b64", s_bcnt0_i32, [B64] -> B32 + sd),
        iop!("s_ff0_i32_b32", s_ff0_i32, [B32] -> B32),
        iop!("s_ff0_i32_b64", s_ff0_i32, [B64] -> B32),
        iop!("s_flbit_i32_b64", s_flbit_i32_b64, [B64] -> B32),
        iop!("s_flbit_i32", s_flbit_i32_signed, [B32] -> B32),
        iop!("s_flbit_i32_i64", s_flbit_i32_signed, [B64] -> B32),
        iop!("s_lshl1_add_u32", s_lshl1_add_u32, [B32, B32] -> B32 + sd),
        iop!("s_lshl2_add_u32", s_lshl2_add_u32, [B32, B32] -> B32 + sd),
        iop!("s_lshl3_add_u32", s_lshl3_add_u32, [B32, B32] -> B32 + sd),
        iop!("s_lshl4_add_u32", s_lshl4_add_u32, [B32, B32] -> B32 + sd),
        iop!("s_mul_hi_i32", s_mul_hi_i32, [B32, B32] -> B32),
        iop!("s_pack_ll_b32_b16", s_pack_ll_b32_b16, [B32, B32] -> B32),
        iop!("s_pack_lh_b32_b16", s_pack_lh_b32_b16, [B32, B32] -> B32),
        iop!("s_pack_hh_b32_b16", s_pack_hh_b32_b16, [B32, B32] -> B32),
        iop!("s_sext_i32_i8", s_sext_i32_i8, [B32] -> B32),
        iop!("s_sext_i32_i16", s_sext_i32_i16, [B32] -> B32),
        iop!("s_cmp_eq_i32", cmp_eq, [B32, B32] -> sd),
        iop!("s_cmp_lg_i32", cmp_ne, [B32, B32] -> sd),
        iop!("s_cmpk_lg_u32", s_cmpk_lg_u32, [B32, B16] -> sd),
        iop!("s_cmpk_ge_i32", s_cmpk_ge_i32, [B32, B16] -> sd),
        iop!("s_cmpk_le_i32", s_cmpk_le_i32, [B32, B16] -> sd),
        iop!("s_cmpk_ge_u32", s_cmpk_ge_u32, [B32, B16] -> sd),
        iop!("s_cmpk_le_u32", s_cmpk_le_u32, [B32, B16] -> sd),
    ]
}

use farith::v_fma_f32;
