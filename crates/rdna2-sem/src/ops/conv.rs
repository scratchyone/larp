// SPDX-License-Identifier: GPL-3.0-or-later
//! Conversions, rounding to integral values, packed f16, the mixed-precision FMAs,
//! parameter interpolation and the cube-map helpers.
//!
//! Hardware facts used here (beyond the RDNA2 guide) are the measured rows AnyPS5
//! records (github.com/boykopovar/AnyPS5, docs/dev/debt and the execution tests,
//! gfx1010/gfx103x hardware-oracle results; GPL-2.0, used as facts only, no code).
//! Choices no source settles are the constants in [`policy`].

use super::{LaneIn, LaneOut, Op};
use crate::bv::Bv;
use crate::fp::{self, Ctl, EW, F16, F32, F64, Fmt, NanRule, Policy, Tiny, rm};
use crate::mode::bits;
use crate::op;

/// Choices the sources leave open. Each is a recorded assumption until measured.
pub mod policy {
    /// `v_interp_p1_f32` / `v_interp_p2_f32` round `P × I + P0` once (an FMA). The
    /// guide writes `D = P10 * S + P0` without saying; AnyPS5 measured single
    /// rounding for the 16-bit forms only.
    pub const INTERP_F32_FUSED: bool = true;
    /// `v_rndne_f32` of a negative value that rounds to zero gives −0 (IEEE
    /// roundToIntegralTiesToEven), not the guide pseudocode's `floor(x + 0.5)` (+0).
    pub const RNDNE_KEEPS_SIGN: bool = true;
    /// `v_cubesc/tc/id_f32` flush denormal inputs in every f32 denormal mode, as
    /// `v_cubema_f32` is measured to (AnyPS5, gfx1010).
    pub const CUBE_FLUSHES_ALL: bool = true;
    /// The f16 result of `v_fma_mixlo/mixhi_f16` from a NaN source is the first NaN
    /// operand narrowed with the quiet bit set (as `v_cvt_f16_f32`), whatever IEEE
    /// mode says. AnyPS5 leaves these bits to the driver.
    pub const MIX16_NAN_ALWAYS_QUIET: bool = true;
    /// Clamp of a −0 result gives +0.
    pub const CLAMP_NEG_ZERO_TO_POS: bool = true;
}

// ---------------------------------------------------------------------------
// MODE fields.

struct Mode<B: Bv> {
    r32: B,
    r16: B,
    din32: B,
    dout32: B,
    din16: B,
    dout16: B,
    ieee: B,
    dx10: B,
    ovfl: B,
}

fn mode<B: Bv>(m: &B) -> Mode<B> {
    Mode {
        r32: m.extract(bits::ROUND32 + 1, bits::ROUND32),
        r16: m.extract(bits::ROUND16 + 1, bits::ROUND16),
        din32: m.bit(bits::DENORM32),
        dout32: m.bit(bits::DENORM32 + 1),
        din16: m.bit(bits::DENORM16),
        dout16: m.bit(bits::DENORM16 + 1),
        ieee: m.bit(bits::IEEE),
        dx10: m.bit(bits::DX10_CLAMP),
        ovfl: m.bit(bits::FP16_OVFL),
    }
}

/// Tininess for this family: the result rounded with an unbounded exponent
/// (AnyPS5: v_cvt_f16_f32, v_cvt_f32_f64, the f16 FMAs, packed mul/fma, mixlo/hi).
const UNBOUNDED: Policy = Policy {
    nan: NanRule::FirstQuieted,
    tiny: Tiny::AfterRounding,
    fma_tiny: Tiny::AfterRounding,
};

fn ctl<B: Bv>(round: &B, den_in: &B, den_out: &B, m: &Mode<B>) -> Ctl<B> {
    Ctl {
        policy: UNBOUNDED,
        ..ctl_fma32(round, den_in, den_out, m)
    }
}

/// f32-result FMAs follow v_fma_f32: in-format tininess with a nonzero addend,
/// unbounded for a lone product ([`Policy::RDNA2`], AnyPS5 `F32FmaDenormalMode1`).
fn ctl_fma32<B: Bv>(round: &B, den_in: &B, den_out: &B, m: &Mode<B>) -> Ctl<B> {
    Ctl {
        round: round.clone(),
        den_in: den_in.clone(),
        den_out: den_out.clone(),
        ieee: m.ieee.clone(),
        dx10_clamp: m.dx10.clone(),
        policy: Policy::RDNA2,
    }
}

/// A NaN operand returned by a unary op: quieted only with IEEE=1 (AnyPS5, gfx1035).
fn nanq<B: Bv>(f: Fmt, x: &B, ieee: &B) -> B {
    B::ite(ieee, &fp::quiet(f, x), x)
}

/// f16 on its bits to f32: NaN keeps sign and payload (shifted up 13), unquieted
/// (AnyPS5 `Float16ConversionProbe` and the fma_mix NaN measurement); denormal
/// halves read as ±0 unless `din16`.
fn widen<B: Bv>(h: &B, din16: &B) -> B {
    let h = fp::flush_in(F16, h, din16);
    let nan = fp::sign(F16, &h)
        .concat(&B::ones(8))
        .concat(&fp::man(F16, &h).zext(23).shli(13));
    let c = Ctl {
        den_in: B::t(),
        den_out: B::t(),
        ..Ctl::<B>::ieee()
    };
    B::ite(&fp::is_nan(F16, &h), &nan, &fp::convert(F16, F32, &h, &c))
}

/// f32 NaN to f16: sign, quiet bit, top 9 payload bits (AnyPS5 `NarrowBits`).
fn narrow_nan<B: Bv>(x: &B) -> B {
    fp::sign(F32, x)
        .concat(&B::ones(5))
        .concat(&x.extract(22, 13).ori(0x200))
}

/// f32 to f16 in `c`'s round mode and denormal controls; NaN as [`narrow_nan`].
fn narrow<B: Bv>(x: &B, c: &Ctl<B>) -> B {
    let x = fp::flush_in(F32, x, &c.den_in);
    B::ite(
        &fp::is_nan(F32, &x),
        &narrow_nan(&x),
        &fp::convert(F32, F16, &x, c),
    )
}

/// With MODE.FP16_OVFL an f16 result that rounded to ±∞ is ±max finite, unless a
/// source was infinite (AnyPS5, gfx1036).
fn ovfl16<B: Bv>(r: &B, src_inf: &B, m: &Mode<B>) -> B {
    let hit = m.ovfl.band(&fp::is_inf(F16, r)).band(&src_inf.not());
    B::ite(
        &hit,
        &fp::sign(F16, r).concat(&B::lit(15, F16.max_finite())),
        r,
    )
}

/// The clamp output modifier on an op that applies its own: [0, 1]; a NaN is +0
/// with DX10_CLAMP, else unchanged.
fn clamp01<B: Bv>(f: Fmt, r: &B, dx10: &B) -> B {
    let one = B::lit(f.w(), F_ONE(f));
    let nan = fp::is_nan(f, r);
    let neg = if policy::CLAMP_NEG_ZERO_TO_POS {
        fp::sign(f, r)
    } else {
        fp::sign(f, r).band(&fp::is_zero(f, r).not())
    };
    let big = fp::sign(f, r).not().band(&fp::abs(f, r).ugt(&one));
    let v = B::ite(&neg, &B::zero(f.w()), &B::ite(&big, &one, r));
    B::ite(&nan, &B::ite(dx10, &B::zero(f.w()), r), &v)
}

#[allow(non_snake_case)]
const fn F_ONE(f: Fmt) -> u128 {
    (f.bias() as u128) << f.m
}

// ---------------------------------------------------------------------------
// Round to an integral value.

/// `x` (finite or ∞; NaN is the caller's) rounded to an integral value of format
/// `f` in direction `dir` (2 bits, [`rm`]: nearest even, ceil, floor, trunc).
fn rint<B: Bv>(f: Fmt, x: &B, dir: &B) -> B {
    let w = f.w();
    let s = fp::sign(f, x);
    let e = fp::exp_field(f, x).zext(EW).subi(f.bias() as u128);
    let mag = fp::abs(f, x);
    let integral = e.sge(&B::lit(EW, f.m as u128));
    let small = e.slt(&B::zero(EW));
    let k = B::lit(EW, f.m as u128).sub(&e).trunc(8).zext(w);
    let unit = B::lit(w, 1).shl(&k);
    let low = B::ones(w).shl(&k).not();
    let frac = mag.and(&low);
    let tr = mag.and(&low.not());
    let inexact = frac.any();
    let half = B::lit(w, 1).shl(&k.subi(1));
    let odd = mag.and(&unit).any();
    let up_even = frac.ugt(&half).bor(&frac.eq(&half).band(&odd));
    let pick = |even: B, inx: B| {
        B::ite(
            &dir.eqi(rm::RNE),
            &even,
            &B::ite(
                &dir.eqi(rm::RTP),
                &inx.band(&s.not()),
                &B::ite(&dir.eqi(rm::RTN), &inx.band(&s), &B::f()),
            ),
        )
    };
    let up = pick(up_even, inexact);
    let mid = B::ite(&up, &tr.add(&unit), &tr).or(&x.andi(f.sign_bit()));
    // |x| < 1
    let nz = mag.any();
    let half_bits = B::lit(w, ((f.bias() - 1) as u128) << f.m);
    let up0 = pick(mag.ugt(&half_bits), nz);
    let zero = if policy::RNDNE_KEEPS_SIGN {
        fp::zero_of(f, &s)
    } else {
        B::ite(&dir.eqi(rm::RNE), &B::zero(w), &fp::zero_of(f, &s))
    };
    let tiny = B::ite(&up0, &s.concat(&B::lit(w - 1, F_ONE(f))), &zero);
    B::ite(&integral, x, &B::ite(&small, &tiny, &mid))
}

fn round_int<B: Bv>(f: Fmt, x: &B, dir: u128, din: &B, ieee: &B) -> B {
    let x = fp::flush_in(f, x, din);
    B::ite(
        &fp::is_nan(f, &x),
        &nanq(f, &x, ieee),
        &rint(f, &x, &B::lit(2, dir)),
    )
}

pub fn v_trunc_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    LaneOut::d(round_int(F32, &i.src[0], rm::RTZ, &m.din32, &m.ieee))
}
pub fn v_floor_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    LaneOut::d(round_int(F32, &i.src[0], rm::RTN, &m.din32, &m.ieee))
}
pub fn v_ceil_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    LaneOut::d(round_int(F32, &i.src[0], rm::RTP, &m.din32, &m.ieee))
}
pub fn v_rndne_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    LaneOut::d(round_int(F32, &i.src[0], rm::RNE, &m.din32, &m.ieee))
}
pub fn v_trunc_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    LaneOut::d(round_int(F16, &i.src[0], rm::RTZ, &m.din16, &m.ieee))
}

/// `x − floor(x)`, rounded once in the f32 round mode, then held below 1.0
/// (0x3f7fffff): DX's fract, never 1.0. ±∞ gives the default NaN. Measured by
/// AnyPS5 on gfx1010 in all round modes; zero results are +0 in every mode.
pub fn v_fract_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    let x = fp::flush_in(F32, &i.src[0], &m.din32);
    let c = ctl(&m.r32, &B::t(), &B::t(), &m);
    let s = fp::sign(F32, &x);
    let u = fp::unpack(F32, &x);
    let e = &u.exp;
    let below_one = B::lit(32, 0x3f7f_ffff);
    // fraction bits of |x| in 2^-48 fixed point, for −24 ≤ e < 23
    let k = B::lit(EW, 23).sub(e).trunc(8).zext(24);
    let fs = B::ite(
        &e.slt(&B::zero(EW)),
        &u.sig,
        &u.sig.and(&B::ones(24).shl(&k).not()),
    );
    let sh = e.addi(25).trunc(8).zext(64);
    let fx = fs.zext(64).shl(&sh);
    let pos = fp::round_pack(F32, &B::f(), &B::lit(EW, 15), &fx, &c);
    let negv = B::lit(64, 1 << 48).sub(&fx);
    let neg = fp::round_pack(F32, &B::f(), &B::lit(EW, 15), &negv, &c).umin(&below_one);
    let mid = B::ite(&fx.is_zero(), &B::zero(32), &B::ite(&s, &neg, &pos));
    let tiny = e.slt(&B::lit(EW, (-24i64) as u128 & crate::bv::mask(EW)));
    let tiny_r = B::ite(&s, &below_one, &fp::flush_out(F32, &x, &m.dout32));
    let r = B::ite(
        &e.sge(&B::lit(EW, 23)),
        &B::zero(32),
        &B::ite(&tiny, &tiny_r, &mid),
    );
    let r = B::ite(&fp::is_zero(F32, &x), &B::zero(32), &r);
    let r = B::ite(&fp::is_inf(F32, &x), &B::lit(32, F32.default_nan()), &r);
    LaneOut::d(B::ite(&fp::is_nan(F32, &x), &nanq(F32, &x, &m.ieee), &r))
}

// ---------------------------------------------------------------------------
// Conversions.

/// f32 → f16 in the f16 round mode (MODE[3:2]); f32 denormal inputs by MODE[4],
/// f16 denormal results by MODE[7] (AnyPS5, gfx1030/gfx1036, all 16 combinations).
pub fn v_cvt_f16_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    let c = ctl(&m.r16, &m.din32, &m.dout16, &m);
    let r = narrow(&i.src[0], &c);
    LaneOut::d(ovfl16(&r, &fp::is_inf(F32, &i.src[0]), &m))
}

/// f16 → f32, exact; denormal halves by MODE[6]; NaN on its bits.
pub fn v_cvt_f32_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    LaneOut::d(widen(&i.src[0], &m.din16))
}

/// f64 → f32 in the f32 round mode; f64 denormal inputs by MODE[6], f32 denormal
/// results by MODE[5] (AnyPS5, gfx1031/gfx1036).
pub fn v_cvt_f32_f64<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    LaneOut::d(fp::convert(
        F64,
        F32,
        &i.src[0],
        &ctl(&m.r32, &m.din16, &m.dout32, &m),
    ))
}

pub fn v_cvt_f32_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    LaneOut::d(fp::from_int(
        F32,
        &i.src[0],
        true,
        &ctl(&m.r32, &B::t(), &B::t(), &m),
    ))
}
pub fn v_cvt_f32_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    LaneOut::d(fp::from_int(
        F32,
        &i.src[0],
        false,
        &ctl(&m.r32, &B::t(), &B::t(), &m),
    ))
}

fn ubyte<B: Bv>(i: &LaneIn<B>, n: u32) -> LaneOut<B> {
    let m = mode(&i.mode);
    let b = i.src[0].extract(8 * n + 7, 8 * n).zext(32);
    LaneOut::d(fp::from_int(
        F32,
        &b,
        false,
        &ctl(&m.r32, &B::t(), &B::t(), &m),
    ))
}
pub fn v_cvt_f32_ubyte0<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    ubyte(i, 0)
}
pub fn v_cvt_f32_ubyte1<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    ubyte(i, 1)
}
pub fn v_cvt_f32_ubyte2<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    ubyte(i, 2)
}
pub fn v_cvt_f32_ubyte3<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    ubyte(i, 3)
}

/// Round toward zero, saturate, NaN → 0; f32 denormal inputs by MODE[4].
pub fn v_cvt_i32_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    LaneOut::d(fp::to_int(
        F32,
        &i.src[0],
        32,
        true,
        &ctl(&m.r32, &m.din32, &B::t(), &m),
    ))
}
pub fn v_cvt_u32_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    LaneOut::d(fp::to_int(
        F32,
        &i.src[0],
        32,
        false,
        &ctl(&m.r32, &m.din32, &B::t(), &m),
    ))
}

/// S0 rounded to an integer in the f32 round mode, clamped to 0..255 (NaN → 0),
/// written to the byte of S2 that S1[1:0] selects (AnyPS5, gfx1030/gfx1010).
pub fn v_cvt_pk_u8_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    let x = fp::flush_in(F32, &i.src[0], &m.din32);
    let r = rint(F32, &x, &m.r32);
    let n = fp::to_int(F32, &r, 32, true, &ctl(&m.r32, &B::t(), &B::t(), &m));
    let byte = B::ite(
        &n.slt(&B::zero(32)),
        &B::zero(32),
        &B::ite(&n.sgt(&B::lit(32, 255)), &B::lit(32, 255), &n),
    );
    let byte = B::ite(&fp::is_nan(F32, &x), &B::zero(32), &byte);
    let sh = i.src[1].extract(1, 0).zext(32).shli(3);
    let keep = B::lit(32, 0xff).shl(&sh).not();
    LaneOut::d(i.src[2].and(&keep).or(&byte.shl(&sh)))
}

/// Two f32 → f16 toward zero whatever MODE says; f16 denormal results by MODE[7].
pub fn v_cvt_pkrtz_f16_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    let c = ctl(&B::lit(2, rm::RTZ), &m.din32, &m.dout16, &m);
    LaneOut::d(narrow(&i.src[1], &c).concat(&narrow(&i.src[0], &c)))
}

/// D = {S1, S0}; denormal halves by MODE[6]; a signaling NaN half quieted with
/// IEEE=1 (AnyPS5, gfx1031/gfx1036).
pub fn v_pack_b32_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    let h = |x: &B| {
        let x = fp::flush_in(F16, x, &m.din16);
        B::ite(&fp::is_nan(F16, &x), &nanq(F16, &x, &m.ieee), &x)
    };
    LaneOut::d(h(&i.src[1]).concat(&h(&i.src[0])))
}

// ---------------------------------------------------------------------------
// Fused multiply-add with any input and output format.

/// `a × b + z` (inputs of format `fi`, already input-flushed, not NaN) rounded once
/// to format `fo` by `c` (round mode, output denormals, tininess). The invalid
/// cases are the caller's.
fn fma_to<B: Bv>(fi: Fmt, fo: Fmt, a: &B, b: &B, z: &B, c: &Ctl<B>) -> B {
    let ps = fp::sign(fi, a).xor(&fp::sign(fi, b));
    let (ia, ib, za, zb) = (
        fp::is_inf(fi, a),
        fp::is_inf(fi, b),
        fp::is_zero(fi, a),
        fp::is_zero(fi, b),
    );
    let (iz, zz, zs) = (fp::is_inf(fi, z), fp::is_zero(fi, z), fp::sign(fi, z));
    let pinf = ia.bor(&ib);
    let pzero = za.bor(&zb);
    let ua = fp::unpack(fi, a);
    let ub = fp::unpack(fi, b);
    let uz = fp::unpack(fi, z);
    let pw = 2 * (fi.m + 1);
    let p = ua.sig.zext(pw).mul(&ub.sig.zext(pw));
    let pe = ua.exp.add(&ub.exp).addi(1);
    let w = 3 * (fi.m + 1) + 6;
    let top = w - 2;
    let p_w = p.zext(w).shli(top - (pw - 1));
    let z_w = uz.sig.zext(w).shli(top - fi.m);
    let p_big = pe.sge(&uz.exp).bor(&zz).band(&pzero.not());
    let (hs, he, hm) = (
        B::ite(&p_big, &ps, &zs),
        B::ite(&p_big, &pe, &uz.exp),
        B::ite(&p_big, &p_w, &z_w),
    );
    let (ls, le, lm) = (
        B::ite(&p_big, &zs, &ps),
        B::ite(&p_big, &uz.exp, &pe),
        B::ite(&p_big, &z_w, &p_w),
    );
    let lm = B::ite(&B::ite(&p_big, &zz, &pzero), &B::zero(w), &lm);
    let lm = fp::shr_sticky(&lm, &he.sub(&le));
    let same = hs.eq(&ls);
    let diff = hm.sub(&lm);
    let neg_diff = diff.msb().band(&same.not());
    let sum = B::ite(&same, &hm.add(&lm), &B::ite(&neg_diff, &lm.sub(&hm), &diff));
    let rs = B::ite(&neg_diff, &ls, &hs);
    let cancel = c.round.eqi(rm::RTN);
    let r = fp::round_pack(fo, &rs, &he.addi(1), &sum, c);
    let cf = Ctl {
        policy: Policy {
            tiny: c.policy.fma_tiny,
            ..c.policy
        },
        ..c.clone()
    };
    let r = B::ite(&zz, &r, &fp::round_pack(fo, &rs, &he.addi(1), &sum, &cf));
    let r = B::ite(&sum.is_zero(), &fp::zero_of(fo, &cancel), &r);
    let zsign = B::ite(&ps.eq(&zs), &ps, &cancel);
    let r = B::ite(&pzero.band(&zz), &fp::zero_of(fo, &zsign), &r);
    B::ite(
        &pinf,
        &fp::inf_of(fo, &ps),
        &B::ite(&iz, &fp::inf_of(fo, &zs), &r),
    )
}

/// The full f32-input FMA family rule: first NaN operand (quieted with `nan_ieee`),
/// default NaN for an invalid operation, and an invalid product (∞ × 0) winning
/// over a NaN addend (AnyPS5, gfx1031). Result in format `fo`; `nan_to` maps the
/// f32 NaN to `fo`.
#[allow(clippy::too_many_arguments)]
fn fma_rule<B: Bv>(
    fi: Fmt,
    fo: Fmt,
    a: &B,
    b: &B,
    z: &B,
    c: &Ctl<B>,
    nan_ieee: &B,
    nan_to: impl Fn(&B) -> B,
) -> B {
    let (nan, any) = fp::nan_result(fi, &[a, b, z], c.policy, nan_ieee);
    let (ia, ib, za, zb) = (
        fp::is_inf(fi, a),
        fp::is_inf(fi, b),
        fp::is_zero(fi, a),
        fp::is_zero(fi, b),
    );
    let bad_prod = ia.band(&zb).bor(&ib.band(&za));
    let ps = fp::sign(fi, a).xor(&fp::sign(fi, b));
    let bad_sum = ia
        .bor(&ib)
        .band(&fp::is_inf(fi, z))
        .band(&ps.xor(&fp::sign(fi, z)));
    let dn = B::lit(fo.w(), fo.default_nan());
    let r = fma_to(fi, fo, a, b, z, c);
    let r = B::ite(&bad_sum, &dn, &r);
    let r = B::ite(&any, &nan_to(&nan), &r);
    B::ite(&bad_prod, &dn, &r)
}

// ---------------------------------------------------------------------------
// Packed f16 (VOP3P). `crate::valu` builds each Pk16 source from op_sel /
// op_sel_hi / neg_lo / neg_hi and clamps each half.

fn halves<B: Bv>(i: &LaneIn<B>, f: impl Fn(&[B]) -> B) -> LaneOut<B> {
    let lo: Vec<B> = i.src.iter().map(|s| s.extract(15, 0)).collect();
    let hi: Vec<B> = i.src.iter().map(|s| s.extract(31, 16)).collect();
    LaneOut::d(f(&hi).concat(&f(&lo)))
}

/// One f16 lane of add/mul/fma: the core f16 arithmetic, single rounding in the
/// f16 mode, f16 denormal controls, unbounded tininess, then FP16_OVFL (AnyPS5,
/// gfx1036 and gfx1031, every f16 round/denormal/IEEE/FP16_OVFL mode).
fn pk_lane<B: Bv>(m: &Mode<B>, s: &[B], f: impl Fn(&Ctl<B>) -> B) -> B {
    let c = ctl(&m.r16, &m.din16, &m.dout16, m);
    let inf = s.iter().fold(B::f(), |a, x| {
        a.bor(&fp::is_inf(F16, &fp::flush_in(F16, x, &m.din16)))
    });
    ovfl16(&f(&c), &inf, m)
}

pub fn v_pk_fma_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    // not fp::fma: its ∞ − ∞ check fires on ∞ × NaN + −∞, where the NaN wins
    halves(i, |s| {
        pk_lane(&m, s, |c| {
            let [a, b, z] = [0, 1, 2].map(|k| fp::flush_in(F16, &s[k], &m.din16));
            fma_rule(F16, F16, &a, &b, &z, c, &m.ieee, |n| n.clone())
        })
    })
}
pub fn v_pk_add_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    halves(i, |s| pk_lane(&m, s, |c| fp::add(F16, &s[0], &s[1], c)))
}
pub fn v_pk_mul_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    halves(i, |s| pk_lane(&m, s, |c| fp::mul(F16, &s[0], &s[1], c)))
}

/// The guide's v_min/v_max rule: with IEEE=1 a signaling NaN operand is returned
/// quieted; otherwise a NaN operand yields the other operand; −0 < +0. Inputs
/// flushed by MODE[6], results not (AnyPS5, gfx1035/gfx1031/gfx1036).
fn minmax1<B: Bv>(m: &Mode<B>, a: &B, b: &B, max: bool) -> B {
    let a = fp::flush_in(F16, a, &m.din16);
    let b = fp::flush_in(F16, b, &m.din16);
    let c = ctl(&m.r16, &B::t(), &B::t(), m);
    let (lt, _, _) = fp::compare(F16, &a, &b, &c);
    let (gt, _, _) = fp::compare(F16, &b, &a, &c);
    let both_zero = fp::is_zero(F16, &a).band(&fp::is_zero(F16, &b));
    // −0 vs +0: min takes the negative one, max the positive one
    let zero_pick = if max {
        B::ite(&fp::sign(F16, &a), &b, &a)
    } else {
        B::ite(&fp::sign(F16, &a), &a, &b)
    };
    let pick = if max {
        B::ite(&gt, &a, &b)
    } else {
        B::ite(&lt, &a, &b)
    };
    let r = B::ite(&both_zero, &zero_pick, &pick);
    let r = B::ite(&fp::is_nan(F16, &b), &a, &r);
    let r = B::ite(&fp::is_nan(F16, &a), &b, &r);
    let r = B::ite(&m.ieee.band(&fp::is_snan(F16, &b)), &fp::quiet(F16, &b), &r);
    B::ite(&m.ieee.band(&fp::is_snan(F16, &a)), &fp::quiet(F16, &a), &r)
}

pub fn v_pk_min_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    halves(i, |s| minmax1(&m, &s[0], &s[1], false))
}
pub fn v_pk_max_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    halves(i, |s| minmax1(&m, &s[0], &s[1], true))
}

// ---------------------------------------------------------------------------
// v_fma_mix*: per source, op_sel_hi picks f16 (the half op_sel names) or f32.

/// Bit layout of the `ctl` operand (B16) of the v_fma_mix ops.
pub mod mix_ctl {
    /// op_sel[2:0] at bits 2:0, op_sel_hi[2:0] at 5:3, neg[2:0] at 8:6, abs
    /// (the encoding's neg_hi field) at 11:9, clamp at bit 12.
    pub const OPSEL: u32 = 0;
    pub const OPSEL_HI: u32 = 3;
    pub const NEG: u32 = 6;
    pub const ABS: u32 = 9;
    pub const CLAMP: u32 = 12;
}

fn mix_srcs<B: Bv>(i: &LaneIn<B>, m: &Mode<B>) -> [B; 3] {
    let k = &i.src[3];
    std::array::from_fn(|n| {
        let n = n as u32;
        let s = &i.src[n as usize];
        let half = B::ite(
            &k.bit(mix_ctl::OPSEL + n),
            &s.extract(31, 16),
            &s.extract(15, 0),
        );
        let v = B::ite(
            &k.bit(mix_ctl::OPSEL_HI + n),
            &widen(&half, &m.din16),
            &fp::flush_in(F32, s, &m.din32),
        );
        let v = B::ite(&k.bit(mix_ctl::ABS + n), &fp::abs(F32, &v), &v);
        B::ite(&k.bit(mix_ctl::NEG + n), &fp::neg(F32, &v), &v)
    })
}

/// D.f32 = fma(S0, S1, S2) in f32 (f32 round mode and denormal output control).
pub fn v_fma_mix_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    let [a, b, z] = mix_srcs(i, &m);
    let c = ctl_fma32(&m.r32, &B::t(), &m.dout32, &m);
    let r = fma_rule(F32, F32, &a, &b, &z, &c, &m.ieee, |n| n.clone());
    let r = B::ite(
        &i.src[3].bit(mix_ctl::CLAMP),
        &clamp01(F32, &r, &m.dx10),
        &r,
    );
    LaneOut::d(r)
}

/// The exact product-sum rounded once to f16 in the f16 round mode, f16 denormal
/// output control and FP16_OVFL (AnyPS5, gfx1036).
fn mix16<B: Bv>(i: &LaneIn<B>) -> B {
    let m = mode(&i.mode);
    let [a, b, z] = mix_srcs(i, &m);
    let c = ctl(&m.r16, &B::t(), &m.dout16, &m);
    let q = if policy::MIX16_NAN_ALWAYS_QUIET {
        B::t()
    } else {
        m.ieee.clone()
    };
    let r = fma_rule(F32, F16, &a, &b, &z, &c, &q, |n| narrow_nan(n));
    let inf = fp::is_inf(F32, &a)
        .bor(&fp::is_inf(F32, &b))
        .bor(&fp::is_inf(F32, &z));
    let r = ovfl16(&r, &inf, &m);
    B::ite(
        &i.src[3].bit(mix_ctl::CLAMP),
        &clamp01(F16, &r, &m.dx10),
        &r,
    )
}

/// D[15:0] = the f16 result, D[31:16] kept (old D is the last source).
pub fn v_fma_mixlo_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[4].extract(31, 16).concat(&mix16(i)))
}
pub fn v_fma_mixhi_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(mix16(i).concat(&i.src[4].extract(15, 0)))
}

// ---------------------------------------------------------------------------
// Parameter interpolation. Sources are the barycentric (I or J), and the
// attribute values the interpolator read (P0, P10 = P1 − P0, P20 = P2 − P0);
// choosing the attribute, channel and half is the interpreter's.

fn interp_f32<B: Bv>(i: &LaneIn<B>, bary: &B, p: &B, base: &B) -> B {
    let m = mode(&i.mode);
    let a = fp::flush_in(F32, p, &m.din32);
    let b = fp::flush_in(F32, bary, &m.din32);
    let z = fp::flush_in(F32, base, &m.din32);
    let c = ctl_fma32(&m.r32, &B::t(), &m.dout32, &m);
    if policy::INTERP_F32_FUSED {
        fma_rule(F32, F32, &a, &b, &z, &c, &m.ieee, |n| n.clone())
    } else {
        fp::add(F32, &fp::mul(F32, &a, &b, &c), &z, &c)
    }
}

/// D = P10 × I + P0. Sources [I, P0, P10].
pub fn v_interp_p1_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(interp_f32(i, &i.src[0], &i.src[2], &i.src[1]))
}
/// D = P20 × J + D. Sources [J, D, P20].
pub fn v_interp_p2_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(interp_f32(i, &i.src[0], &i.src[2], &i.src[1]))
}
/// D = the parameter (P0, P10 or P20 as the encoding names it), unchanged.
pub fn v_interp_mov_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].clone())
}

/// D.f32 = P10 × I + P0 rounded once to f32. Sources [I f32, P0 f16, P10 f16].
/// f16 denormals by MODE[6], f32 by MODE[4]/[5]; a NaN quieted only with IEEE=1
/// (AnyPS5, gfx1035/gfx1036, all IEEE and denormal combinations).
pub fn v_interp_p1ll_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    let bary = fp::flush_in(F32, &i.src[0], &m.din32);
    let p0 = widen(&i.src[1], &m.din16);
    let p10 = widen(&i.src[2], &m.din16);
    let c = ctl_fma32(&m.r32, &B::t(), &m.dout32, &m);
    LaneOut::d(fma_rule(F32, F32, &p10, &bary, &p0, &c, &m.ieee, |n| {
        n.clone()
    }))
}

/// D.f16 = P20 × J + S2 rounded once to f16 in the f16 round mode. Sources
/// [J f32, P20 f16, S2 f32]. The f16 NaN result is always quiet (AnyPS5).
pub fn v_interp_p2_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = mode(&i.mode);
    let bary = fp::flush_in(F32, &i.src[0], &m.din32);
    let p20 = widen(&i.src[1], &m.din16);
    let s2 = fp::flush_in(F32, &i.src[2], &m.din32);
    let c = ctl(&m.r16, &B::t(), &m.dout16, &m);
    let r = fma_rule(F32, F16, &p20, &bary, &s2, &c, &B::t(), |n| narrow_nan(n));
    let inf = fp::is_inf(F32, &p20)
        .bor(&fp::is_inf(F32, &bary))
        .bor(&fp::is_inf(F32, &s2));
    LaneOut::d(ovfl16(&r, &inf, &m))
}

// ---------------------------------------------------------------------------
// Cube maps. Sources (x, y, z) after modifiers.

struct Cube<B: Bv> {
    x: B,
    y: B,
    z: B,
    /// z is the major axis; else y; else x.
    zmaj: B,
    ymaj: B,
}

fn cube<B: Bv>(i: &LaneIn<B>) -> (Cube<B>, Mode<B>) {
    let m = mode(&i.mode);
    let keep = if policy::CUBE_FLUSHES_ALL {
        B::f()
    } else {
        m.din32.clone()
    };
    let [x, y, z] = std::array::from_fn(|n| fp::flush_in(F32, &i.src[n], &keep));
    // |a| >= |b|, false when either is a NaN
    let ge = |a: &B, b: &B| {
        fp::abs(F32, a)
            .uge(&fp::abs(F32, b))
            .band(&fp::is_nan(F32, a).bor(&fp::is_nan(F32, b)).not())
    };
    let zmaj = ge(&z, &x).band(&ge(&z, &y));
    let ymaj = zmaj.not().band(&ge(&y, &x));
    (
        Cube {
            x,
            y,
            z,
            zmaj,
            ymaj,
        },
        m,
    )
}

/// a < 0 (false for −0 and NaN).
fn ltz<B: Bv>(a: &B) -> B {
    fp::sign(F32, a)
        .band(&fp::is_zero(F32, a).not())
        .band(&fp::is_nan(F32, a).not())
}

fn neg_nanq<B: Bv>(a: &B, m: &Mode<B>) -> B {
    let r = fp::neg(F32, a);
    B::ite(&fp::is_nan(F32, &r), &nanq(F32, &r, &m.ieee), &r)
}
fn pos_nanq<B: Bv>(a: &B, m: &Mode<B>) -> B {
    B::ite(&fp::is_nan(F32, a), &nanq(F32, a, &m.ieee), a)
}

pub fn v_cubeid_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (c, _) = cube(i);
    let f = |n: u128| B::lit(32, (n as f32).to_bits() as u128);
    let zf = B::ite(&ltz(&c.z), &f(5), &f(4));
    let yf = B::ite(&ltz(&c.y), &f(3), &f(2));
    let xf = B::ite(&ltz(&c.x), &f(1), &f(0));
    LaneOut::d(B::ite(&c.zmaj, &zf, &B::ite(&c.ymaj, &yf, &xf)))
}

pub fn v_cubesc_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (c, m) = cube(i);
    let zf = B::ite(&ltz(&c.z), &neg_nanq(&c.x, &m), &pos_nanq(&c.x, &m));
    let xf = B::ite(&ltz(&c.x), &pos_nanq(&c.z, &m), &neg_nanq(&c.z, &m));
    LaneOut::d(B::ite(
        &c.zmaj,
        &zf,
        &B::ite(&c.ymaj, &pos_nanq(&c.x, &m), &xf),
    ))
}

pub fn v_cubetc_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (c, m) = cube(i);
    let yf = B::ite(&ltz(&c.y), &neg_nanq(&c.z, &m), &pos_nanq(&c.z, &m));
    LaneOut::d(B::ite(&c.ymaj, &yf, &neg_nanq(&c.y, &m)))
}

/// 2 × the major axis value, rounded in the f32 round mode (an overflow follows
/// it); a zero result is +0, or the major axis value's sign toward −∞ (AnyPS5,
/// gfx1010, all round and denormal modes).
pub fn v_cubema_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (c, m) = cube(i);
    let v = B::ite(&c.zmaj, &c.z, &B::ite(&c.ymaj, &c.y, &c.x));
    let u = fp::unpack(F32, &v);
    let cc = ctl(&m.r32, &B::t(), &B::t(), &m);
    let r = fp::round_pack(F32, &u.sign, &u.exp.addi(1), &u.sig.zext(27).shli(3), &cc);
    let zero = B::ite(
        &m.r32.eqi(rm::RTN),
        &fp::zero_of(F32, &u.sign),
        &B::zero(32),
    );
    let r = B::ite(&fp::is_zero(F32, &v), &zero, &r);
    let r = B::ite(&fp::is_inf(F32, &v), &v, &r);
    LaneOut::d(B::ite(&fp::is_nan(F32, &v), &nanq(F32, &v, &m.ieee), &r))
}

pub fn ops() -> Vec<Op> {
    let raw = |o: Op| Op {
        float_mods: false,
        ..o
    };
    vec![
        op!("v_trunc_f32", v_trunc_f32, [F32] -> F32),
        op!("v_floor_f32", v_floor_f32, [F32] -> F32),
        op!("v_ceil_f32", v_ceil_f32, [F32] -> F32),
        op!("v_rndne_f32", v_rndne_f32, [F32] -> F32),
        op!("v_fract_f32", v_fract_f32, [F32] -> F32),
        op!("v_trunc_f16", v_trunc_f16, [F16] -> F16),
        op!("v_cvt_f16_f32", v_cvt_f16_f32, [F32] -> F16),
        op!("v_cvt_f32_f16", v_cvt_f32_f16, [F16] -> F32),
        op!("v_cvt_f32_f64", v_cvt_f32_f64, [F64] -> F32),
        op!("v_cvt_f32_i32", v_cvt_f32_i32, [B32] -> F32),
        op!("v_cvt_f32_u32", v_cvt_f32_u32, [B32] -> F32),
        op!("v_cvt_f32_ubyte0", v_cvt_f32_ubyte0, [B32] -> F32),
        op!("v_cvt_f32_ubyte1", v_cvt_f32_ubyte1, [B32] -> F32),
        op!("v_cvt_f32_ubyte2", v_cvt_f32_ubyte2, [B32] -> F32),
        op!("v_cvt_f32_ubyte3", v_cvt_f32_ubyte3, [B32] -> F32),
        op!("v_cvt_i32_f32", v_cvt_i32_f32, [F32] -> B32),
        op!("v_cvt_u32_f32", v_cvt_u32_f32, [F32] -> B32),
        op!("v_cvt_pk_u8_f32", v_cvt_pk_u8_f32, [F32, B32, B32] -> B32),
        op!("v_cvt_pkrtz_f16_f32", v_cvt_pkrtz_f16_f32, [F32, F32] -> Pk16),
        op!("v_pack_b32_f16", v_pack_b32_f16, [F16, F16] -> B32),
        op!("v_pk_add_f16", v_pk_add_f16, [Pk16, Pk16] -> Pk16),
        op!("v_pk_mul_f16", v_pk_mul_f16, [Pk16, Pk16] -> Pk16),
        op!("v_pk_fma_f16", v_pk_fma_f16, [Pk16, Pk16, Pk16] -> Pk16),
        op!("v_pk_min_f16", v_pk_min_f16, [Pk16, Pk16] -> Pk16),
        op!("v_pk_max_f16", v_pk_max_f16, [Pk16, Pk16] -> Pk16),
        raw(op!("v_fma_mix_f32", v_fma_mix_f32, [B32, B32, B32, B16] -> F32)),
        raw(op!("v_fma_mixlo_f16", v_fma_mixlo_f16, [B32, B32, B32, B16, B32] -> B32)),
        raw(op!("v_fma_mixhi_f16", v_fma_mixhi_f16, [B32, B32, B32, B16, B32] -> B32)),
        op!("v_interp_p1_f32", v_interp_p1_f32, [F32, F32, F32] -> F32),
        op!("v_interp_p2_f32", v_interp_p2_f32, [F32, F32, F32] -> F32),
        raw(op!("v_interp_mov_f32", v_interp_mov_f32, [B32] -> B32)),
        op!("v_interp_p1ll_f16", v_interp_p1ll_f16, [F32, F16, F16] -> F32),
        op!("v_interp_p2_f16", v_interp_p2_f16, [F32, F16, F32] -> F16),
        op!("v_cubeid_f32", v_cubeid_f32, [F32, F32, F32] -> F32),
        op!("v_cubesc_f32", v_cubesc_f32, [F32, F32, F32] -> F32),
        op!("v_cubetc_f32", v_cubetc_f32, [F32, F32, F32] -> F32),
        op!("v_cubema_f32", v_cubema_f32, [F32, F32, F32] -> F32),
    ]
}
