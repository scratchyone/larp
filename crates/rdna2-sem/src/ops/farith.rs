// SPDX-License-Identifier: GPL-3.0-or-later
//! Float arithmetic, min/max/med3 and float compares (f16, f32, f64).
//!
//! Sources, in order: RDNA2 measurements recorded as test vectors by AnyPS5's
//! execution tests and hardware-oracle notes (gfx1030-gfx1036, and gfx1010 for the
//! gfx10.1-only mad forms), then the RDNA2 guide's pseudocode (min/max/med3, class),
//! then LLVM AMDGPU. The NaN, default-NaN and tininess choices live in
//! [`fp::Policy`] (`fma_tiny` per op where measured); the choice of fused or split legacy mad is [`MAD_LEGACY`].
//!
//! The gfx10.1 opcodes (v_mad_f32, v_mac_f32, v_madak_f32, v_mad_legacy_f32) are not
//! in the RDNA2 guide. The console's compiler emits them, so its GPU decodes them;
//! their meaning here is the one measured on gfx1010 (RX 5700 XT).

use super::{LaneIn, LaneOut, Op, Ty};
use crate::bv::Bv;
use crate::fp::{self, Ctl, F16, F32, F64, Fmt};
use crate::mode::{bits, ctl16, ctl32, ctl64};
use crate::op;

/// What VOP3 opcode 0x140 (`v_mad_legacy_f32` in gfx10.1 decoders) computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegacyMad {
    /// gfx10.1 (measured on gfx1010): the DX9 product rounded to f32 and flushed,
    /// then added; sources, product and result flushed in every denormal mode.
    Split,
    /// gfx103x (`v_fma_legacy_f32`, measured on gfx1031 by AnyPS5 #1281): fused,
    /// with the same zero rule; denormals follow MODE.
    Fused,
}

/// The console's GPU runs gfx10.1 encodings (v_mad_f32 and v_mac_f32 are in the
/// corpus and do not exist on gfx103x), so 0x140 is taken as the gfx10.1 opcode.
/// Not measured on the console itself.
pub const MAD_LEGACY: LegacyMad = LegacyMad::Split;

// ---------------------------------------------------------------------------
// Helpers.

/// MODE.FP16_OVFL: an f16 result that overflowed to ±∞ from finite operands is
/// ±max finite instead, whatever the round mode; a true ∞ (an ∞ operand) stays.
pub fn ovfl16<B: Bv>(mode: &B, r: &B, srcs: &[&B]) -> B {
    let mut from_inf = B::f();
    for s in srcs {
        from_inf = from_inf.bor(&fp::is_inf(F16, s)).bor(&fp::is_nan(F16, s));
    }
    let clamp = mode
        .bit(bits::FP16_OVFL)
        .band(&fp::is_inf(F16, r))
        .band(&from_inf.not());
    let max = fp::sign(F16, r).concat(&B::lit(15, F16.max_finite()));
    B::ite(&clamp, &max, r)
}

fn d16<B: Bv>(i: &LaneIn<B>, r: B) -> LaneOut<B> {
    let srcs: Vec<&B> = i.src.iter().collect();
    LaneOut::d(ovfl16(&i.mode, &r, &srcs))
}

/// The same controls with f32 denormals flushed both ways (the gfx10.1 mad forms
/// ignore MODE's f32 denormal field).
fn flushing<B: Bv>(c: &Ctl<B>) -> Ctl<B> {
    Ctl {
        den_in: B::f(),
        den_out: B::f(),
        ..c.clone()
    }
}

/// DX9 product: +0 when either factor is zero after input flushing (∞ and NaN
/// included), else the IEEE product.
fn legacy_mul<B: Bv>(a: &B, b: &B, c: &Ctl<B>) -> B {
    let a = fp::flush_in(F32, a, &c.den_in);
    let b = fp::flush_in(F32, b, &c.den_in);
    let z = fp::is_zero(F32, &a).bor(&fp::is_zero(F32, &b));
    B::ite(&z, &B::zero(32), &fp::mul(F32, &a, &b, c))
}

/// RDNA2 guide's v_min/v_max pseudocode on input-flushed operands, with two measured
/// differences (AnyPS5 `F32MinMaxNan`, `F16MinMaxNan`, RDNA2): when both operands are
/// NaN the result is S0 (the guide says S1), and the result is not output-flushed
/// (f16 with denormal inputs kept and outputs flushed returns the denormal).
pub fn minmax<B: Bv>(f: Fmt, a: &B, b: &B, c: &Ctl<B>, max: bool) -> B {
    let a = fp::flush_in(f, a, &c.den_in);
    let b = fp::flush_in(f, b, &c.den_in);
    let (lt, eq, _) = fp::compare(f, &a, &b, c);
    let r = if max {
        // IEEE: S0 >= S1 ? S0 : S1, else S0 > S1 ? S0 : S1.
        let gt = lt.not().band(&eq.not());
        let pick_a = B::ite(&c.ieee, &gt.bor(&eq), &gt);
        B::ite(&pick_a, &a, &b)
    } else {
        B::ite(&lt, &a, &b)
    };
    let pz = |x: &B| x.eqi(0);
    let nz = |x: &B| x.eqi(f.sign_bit());
    let (a_pb_n, a_nb_p) = (pz(&a).band(&nz(&b)), nz(&a).band(&pz(&b)));
    let r = if max {
        B::ite(&a_pb_n, &a, &B::ite(&a_nb_p, &b, &r))
    } else {
        B::ite(&a_pb_n, &b, &B::ite(&a_nb_p, &a, &r))
    };
    let (na, nb) = (fp::is_nan(f, &a), fp::is_nan(f, &b));
    let r = B::ite(&nb, &a, &r);
    let r = B::ite(&na, &B::ite(&nb, &a, &b), &r);
    let r = B::ite(&c.ieee.band(&fp::is_snan(f, &b)), &fp::quiet(f, &b), &r);
    B::ite(&c.ieee.band(&fp::is_snan(f, &a)), &fp::quiet(f, &a), &r)
}

pub fn min3<B: Bv>(f: Fmt, a: &B, b: &B, z: &B, c: &Ctl<B>) -> B {
    minmax(f, &minmax(f, a, b, c, false), z, c, false)
}
pub fn max3<B: Bv>(f: Fmt, a: &B, b: &B, z: &B, c: &Ctl<B>) -> B {
    minmax(f, &minmax(f, a, b, c, true), z, c, true)
}

/// RDNA2 guide's v_med3 pseudocode: any NaN gives min3; otherwise the max of the two
/// operands other than the first one (in order) that equals max3. "Equals" is bitwise
/// on the input-flushed operands, not a float compare: med3(−0, +0, −2) is −0 and
/// med3(−0, −0, +0) is −0 (measured, AnyPS5 `F16MinMaxNan`, RDNA2).
pub fn med3<B: Bv>(f: Fmt, a: &B, b: &B, z: &B, c: &Ctl<B>) -> B {
    let fa = fp::flush_in(f, a, &c.den_in);
    let fb = fp::flush_in(f, b, &c.den_in);
    let fz = fp::flush_in(f, z, &c.den_in);
    let nan = fp::is_nan(f, &fa)
        .bor(&fp::is_nan(f, &fb))
        .bor(&fp::is_nan(f, &fz));
    let m = max3(f, &fa, &fb, &fz, c);
    let (m_is_a, m_is_b) = (m.eq(&fa), m.eq(&fb));
    let r = B::ite(
        &m_is_a,
        &minmax(f, &fb, &fz, c, true),
        &B::ite(
            &m_is_b,
            &minmax(f, &fa, &fz, c, true),
            &minmax(f, &fa, &fb, c, true),
        ),
    );
    B::ite(&nan, &min3(f, &fa, &fb, &fz, c), &r)
}

/// Every ordered/unordered predicate of a VOPC float compare, from (lt, eq, unordered).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pred {
    F,
    Lt,
    Eq,
    Le,
    Gt,
    Lg,
    Ge,
    O,
    U,
    Nge,
    Nlg,
    Ngt,
    Nle,
    Neq,
    Nlt,
    Tru,
}

/// One lane's float compare (also the per-lane part of v_cmpx_*). Operands are
/// input-flushed by MODE (measured for f16 on gfx1031/gfx1036 and listed for f32 on
/// gfx1035 by AnyPS5); a signaling NaN only matters to exception flags.
pub fn cmp<B: Bv>(f: Fmt, p: Pred, a: &B, b: &B, c: &Ctl<B>) -> B {
    let (lt, eq, un) = fp::compare(f, a, b, c);
    let gt = lt.bor(&eq).bor(&un).not();
    match p {
        Pred::F => B::f(),
        Pred::Lt => lt,
        Pred::Eq => eq,
        Pred::Le => lt.bor(&eq),
        Pred::Gt => gt,
        Pred::Lg => lt.bor(&gt),
        Pred::Ge => gt.bor(&eq),
        Pred::O => un.not(),
        Pred::U => un,
        Pred::Nge => gt.bor(&eq).not(),
        Pred::Nlg => lt.bor(&gt).not(),
        Pred::Ngt => gt.not(),
        Pred::Nle => lt.bor(&eq).not(),
        Pred::Neq => eq.not(),
        Pred::Nlt => lt.not(),
        Pred::Tru => B::t(),
    }
}

/// v_cmp_class: is `x` any of the classes set in `mask` (bits 0-9: sNaN, qNaN, −∞,
/// −normal, −denormal, −0, +0, +denormal, +normal, +∞)? Reads the raw operand: no
/// denormal flush (a denormal is a class of its own).
pub fn class<B: Bv>(f: Fmt, x: &B, mask: &B) -> B {
    let s = fp::sign(f, x);
    let ps = s.not();
    let normal = fp::exp_field(f, x)
        .any()
        .band(&fp::exp_field(f, x).eq(&B::ones(f.e)).not());
    let zero = fp::is_zero(f, x);
    let den = fp::is_denorm(f, x);
    let inf = fp::is_inf(f, x);
    let cls = [
        fp::is_snan(f, x),
        fp::is_nan(f, x).band(&fp::is_snan(f, x).not()),
        inf.band(&s),
        normal.band(&s),
        den.band(&s),
        zero.band(&s),
        zero.band(&ps),
        den.band(&ps),
        normal.band(&ps),
        inf.band(&ps),
    ];
    let mut r = B::f();
    for (i, k) in cls.iter().enumerate() {
        r = r.bor(&k.band(&mask.bit(i as u32)));
    }
    r
}

// ---------------------------------------------------------------------------
// f32.

pub fn v_add_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(fp::add(F32, &i.src[0], &i.src[1], &ctl32(&i.mode)))
}
pub fn v_sub_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(fp::sub(F32, &i.src[0], &i.src[1], &ctl32(&i.mode)))
}
/// S1 − S0, with S0 negated (a NaN S0 comes out with its sign flipped); NaN priority
/// stays S0 first (measured).
pub fn v_subrev_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(subrev(F32, &i.src[0], &i.src[1], &ctl32(&i.mode)))
}
fn subrev<B: Bv>(f: Fmt, s0: &B, s1: &B, c: &Ctl<B>) -> B {
    fp::add(f, &fp::neg(f, s0), s1, c)
}
pub fn v_mul_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(fp::mul(F32, &i.src[0], &i.src[1], &ctl32(&i.mode)))
}
/// DX9 rule: 0 × anything (∞ and NaN included) is +0, zero tested after input flush.
pub fn v_mul_legacy_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(legacy_mul(&i.src[0], &i.src[1], &ctl32(&i.mode)))
}
pub fn v_fma_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(fp::fma(
        F32,
        &i.src[0],
        &i.src[1],
        &i.src[2],
        &ctl32(&i.mode),
    ))
}
/// gfx10.1 v_mad_f32 / v_mac_f32 / v_madak_f32: product rounded (MODE round) and
/// flushed (tininess on the unbounded-exponent rounding), then added; sources,
/// product and result flushed in every f32 denormal mode (measured on gfx1010).
pub fn v_mad_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let c = flushing(&ctl32(&i.mode));
    let p = fp::mul(F32, &i.src[0], &i.src[1], &c);
    LaneOut::d(fp::add(F32, &p, &i.src[2], &c))
}
pub fn v_mad_legacy_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(mad_legacy(
        MAD_LEGACY,
        &i.src[0],
        &i.src[1],
        &i.src[2],
        &ctl32(&i.mode),
    ))
}
pub fn mad_legacy<B: Bv>(k: LegacyMad, a: &B, b: &B, z: &B, c: &Ctl<B>) -> B {
    match k {
        LegacyMad::Split => {
            let c = flushing(c);
            fp::add(F32, &legacy_mul(a, b, &c), z, &c)
        }
        LegacyMad::Fused => {
            let fa = fp::flush_in(F32, a, &c.den_in);
            let fb = fp::flush_in(F32, b, &c.den_in);
            let zf = fp::is_zero(F32, &fa).bor(&fp::is_zero(F32, &fb));
            B::ite(
                &zf,
                &fp::add(F32, &B::zero(32), z, c),
                &fp::fma(F32, &fa, &fb, z, c),
            )
        }
    }
}
pub fn v_min_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(minmax(F32, &i.src[0], &i.src[1], &ctl32(&i.mode), false))
}
pub fn v_max_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(minmax(F32, &i.src[0], &i.src[1], &ctl32(&i.mode), true))
}
pub fn v_min3_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(min3(F32, &i.src[0], &i.src[1], &i.src[2], &ctl32(&i.mode)))
}
pub fn v_max3_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(max3(F32, &i.src[0], &i.src[1], &i.src[2], &ctl32(&i.mode)))
}
pub fn v_med3_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(med3(F32, &i.src[0], &i.src[1], &i.src[2], &ctl32(&i.mode)))
}
pub fn v_cmp_class_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::bit(class(F32, &i.src[0], &i.src[1]))
}

// ---------------------------------------------------------------------------
// f16 (FP16_OVFL applies to the arithmetic results).

pub fn v_add_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    d16(i, fp::add(F16, &i.src[0], &i.src[1], &ctl16(&i.mode)))
}
pub fn v_sub_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    d16(i, fp::sub(F16, &i.src[0], &i.src[1], &ctl16(&i.mode)))
}
pub fn v_mul_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    d16(i, fp::mul(F16, &i.src[0], &i.src[1], &ctl16(&i.mode)))
}
/// f16 fma flushes a result whose 11-bit rounding with an unbounded exponent is
/// tiny: −(2^-14 − 2^-25), which rounds to −2^-14 in the format, gives −0 with f16
/// outputs flushed (AnyPS5 `F16FmaDenormalModes`, RDNA2), unlike f32 fma which keeps
/// such a result ([`fp::Tiny::InFormat`]). Unbounded (after-rounding) and before-rounding
/// tininess agree on every measured row; after-rounding is the choice here.
pub fn v_fma_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let c = ctl16(&i.mode);
    let c = Ctl {
        policy: fp::Policy {
            fma_tiny: fp::Tiny::AfterRounding,
            ..c.policy
        },
        ..c
    };
    d16(i, fp::fma(F16, &i.src[0], &i.src[1], &i.src[2], &c))
}
pub fn v_min_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(minmax(F16, &i.src[0], &i.src[1], &ctl16(&i.mode), false))
}
pub fn v_max_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(minmax(F16, &i.src[0], &i.src[1], &ctl16(&i.mode), true))
}
pub fn v_med3_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(med3(F16, &i.src[0], &i.src[1], &i.src[2], &ctl16(&i.mode)))
}

// ---------------------------------------------------------------------------
// f64.

pub fn v_add_f64<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(fp::add(F64, &i.src[0], &i.src[1], &ctl64(&i.mode)))
}

// ---------------------------------------------------------------------------
// Compares.

macro_rules! cmps {
    ($($name:ident = $f:ident $ctl:ident $p:ident;)*) => {
        $(pub fn $name<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
            LaneOut::bit(cmp($f, Pred::$p, &i.src[0], &i.src[1], &$ctl(&i.mode)))
        })*
    };
}
cmps! {
    v_cmp_eq_f16 = F16 ctl16 Eq;
    v_cmp_gt_f16 = F16 ctl16 Gt;
    v_cmp_le_f16 = F16 ctl16 Le;
    v_cmp_lt_f16 = F16 ctl16 Lt;
    v_cmp_neq_f16 = F16 ctl16 Neq;
    v_cmp_nlt_f16 = F16 ctl16 Nlt;
    v_cmp_eq_f32 = F32 ctl32 Eq;
    v_cmp_ge_f32 = F32 ctl32 Ge;
    v_cmp_gt_f32 = F32 ctl32 Gt;
    v_cmp_lg_f32 = F32 ctl32 Lg;
    v_cmp_le_f32 = F32 ctl32 Le;
    v_cmp_lt_f32 = F32 ctl32 Lt;
    v_cmp_neq_f32 = F32 ctl32 Neq;
    v_cmp_nge_f32 = F32 ctl32 Nge;
    v_cmp_ngt_f32 = F32 ctl32 Ngt;
    v_cmp_nle_f32 = F32 ctl32 Nle;
    v_cmp_nlt_f32 = F32 ctl32 Nlt;
}

macro_rules! cmp_op {
    ($name:literal, $f:ident, $t:ident) => {
        Op {
            src: &[Ty::$t, Ty::$t],
            dst: None,
            sd: true,
            ..op!($name, $f, [$t, $t] -> $t)
        }
    };
}

pub fn ops() -> Vec<Op> {
    vec![
        op!("v_add_f32", v_add_f32, [F32, F32] -> F32),
        op!("v_sub_f32", v_sub_f32, [F32, F32] -> F32),
        op!("v_subrev_f32", v_subrev_f32, [F32, F32] -> F32),
        op!("v_mul_f32", v_mul_f32, [F32, F32] -> F32),
        op!("v_mul_legacy_f32", v_mul_legacy_f32, [F32, F32] -> F32),
        op!("v_fma_f32", v_fma_f32, [F32, F32, F32] -> F32),
        // src2 is the old destination.
        op!("v_fmac_f32", v_fma_f32, [F32, F32, F32] -> F32),
        // src2 is the literal K.
        op!("v_fmaak_f32", v_fma_f32, [F32, F32, F32] -> F32),
        op!("v_mad_f32", v_mad_f32, [F32, F32, F32] -> F32),
        op!("v_mac_f32", v_mad_f32, [F32, F32, F32] -> F32),
        op!("v_madak_f32", v_mad_f32, [F32, F32, F32] -> F32),
        op!("v_mad_legacy_f32", v_mad_legacy_f32, [F32, F32, F32] -> F32),
        op!("v_min_f32", v_min_f32, [F32, F32] -> F32),
        op!("v_max_f32", v_max_f32, [F32, F32] -> F32),
        op!("v_min3_f32", v_min3_f32, [F32, F32, F32] -> F32),
        op!("v_max3_f32", v_max3_f32, [F32, F32, F32] -> F32),
        op!("v_med3_f32", v_med3_f32, [F32, F32, F32] -> F32),
        op!("v_add_f16", v_add_f16, [F16, F16] -> F16),
        op!("v_sub_f16", v_sub_f16, [F16, F16] -> F16),
        op!("v_mul_f16", v_mul_f16, [F16, F16] -> F16),
        op!("v_fma_f16", v_fma_f16, [F16, F16, F16] -> F16),
        op!("v_fmac_f16", v_fma_f16, [F16, F16, F16] -> F16),
        op!("v_min_f16", v_min_f16, [F16, F16] -> F16),
        op!("v_max_f16", v_max_f16, [F16, F16] -> F16),
        op!("v_med3_f16", v_med3_f16, [F16, F16, F16] -> F16),
        op!("v_add_f64", v_add_f64, [F64, F64] -> F64),
        cmp_op!("v_cmp_eq_f16", v_cmp_eq_f16, F16),
        cmp_op!("v_cmp_gt_f16", v_cmp_gt_f16, F16),
        cmp_op!("v_cmp_le_f16", v_cmp_le_f16, F16),
        cmp_op!("v_cmp_lt_f16", v_cmp_lt_f16, F16),
        cmp_op!("v_cmp_neq_f16", v_cmp_neq_f16, F16),
        cmp_op!("v_cmp_nlt_f16", v_cmp_nlt_f16, F16),
        cmp_op!("v_cmp_eq_f32", v_cmp_eq_f32, F32),
        cmp_op!("v_cmp_ge_f32", v_cmp_ge_f32, F32),
        cmp_op!("v_cmp_gt_f32", v_cmp_gt_f32, F32),
        cmp_op!("v_cmp_lg_f32", v_cmp_lg_f32, F32),
        cmp_op!("v_cmp_le_f32", v_cmp_le_f32, F32),
        cmp_op!("v_cmp_lt_f32", v_cmp_lt_f32, F32),
        cmp_op!("v_cmp_neq_f32", v_cmp_neq_f32, F32),
        cmp_op!("v_cmp_nge_f32", v_cmp_nge_f32, F32),
        cmp_op!("v_cmp_ngt_f32", v_cmp_ngt_f32, F32),
        cmp_op!("v_cmp_nle_f32", v_cmp_nle_f32, F32),
        cmp_op!("v_cmp_nlt_f32", v_cmp_nlt_f32, F32),
        Op {
            src: &[Ty::F32, Ty::B32],
            dst: None,
            sd: true,
            // The class mask is not a float: no float modifiers on src1; the wave
            // interpreter applies neg/abs to src0 only.
            ..op!("v_cmp_class_f32", v_cmp_class_f32, [F32, B32] -> F32)
        },
    ]
}
