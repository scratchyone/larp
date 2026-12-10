// SPDX-License-Identifier: GPL-3.0-or-later
//! IEEE-754 binary16/32/64 arithmetic on bit-vectors, with the knobs RDNA2 exposes:
//! the four rounding modes, input and output denormal flushing (MODE.FP_DENORM),
//! NaN quieting and propagation, and the DX10 NaN clamp.
//!
//! Everything is written over [`Bv`], so the same code computes concrete bits and
//! builds QF_BV terms. Exactness of this core (round, add, mul, fma, conversions)
//! is tested against an independent soft-float (`tests/softfloat.rs`), exhaustively
//! for binary16 and on hundreds of millions of random and edge binary32 inputs.
//!
//! What is the ISA's choice rather than IEEE's is isolated in [`NanRule`] and
//! [`Tiny`], so a measurement that disagrees changes one place.

use crate::bv::Bv;

/// A binary floating-point format: exponent and stored mantissa widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fmt {
    pub e: u32,
    pub m: u32,
}

pub const F16: Fmt = Fmt { e: 5, m: 10 };
pub const F32: Fmt = Fmt { e: 8, m: 23 };
pub const F64: Fmt = Fmt { e: 11, m: 52 };

impl Fmt {
    pub const fn w(self) -> u32 {
        1 + self.e + self.m
    }
    pub const fn bias(self) -> i64 {
        (1 << (self.e - 1)) - 1
    }
    /// Unbiased exponent of the smallest normal.
    pub const fn emin(self) -> i64 {
        1 - self.bias()
    }
    pub const fn emax(self) -> i64 {
        self.bias()
    }
    pub const fn exp_mask(self) -> u128 {
        ((1u128 << self.e) - 1) << self.m
    }
    pub const fn man_mask(self) -> u128 {
        (1u128 << self.m) - 1
    }
    pub const fn sign_bit(self) -> u128 {
        1u128 << (self.e + self.m)
    }
    pub const fn quiet_bit(self) -> u128 {
        1u128 << (self.m - 1)
    }
    /// The default NaN RDNA2 writes for an invalid operation (0 × ∞, ∞ − ∞, √−1...):
    /// **negative**, quiet, zero payload (f32 0xffc00000, f16 0xfe00). Sources: the
    /// RDNA2 guide's examples (log(−1), rsq(−∞) → 0xffc00000) and AnyPS5's RDNA2
    /// measurements of add/sub/mul/fma (docs/dev/debt/shader.md).
    pub const fn default_nan(self) -> u128 {
        self.sign_bit() | self.exp_mask() | self.quiet_bit()
    }
    /// The positive quiet NaN (IEEE's usual default), for the reference tests.
    pub const fn pos_nan(self) -> u128 {
        self.exp_mask() | self.quiet_bit()
    }
    pub const fn inf(self) -> u128 {
        self.exp_mask()
    }
    pub const fn max_finite(self) -> u128 {
        self.exp_mask() - (1u128 << self.m) + self.man_mask()
    }
}

/// Width of the signed exponent the core computes in.
pub const EW: u32 = 16;

/// Rounding modes in MODE.FP_ROUND's encoding.
pub mod rm {
    pub const RNE: u128 = 0;
    pub const RTP: u128 = 1;
    pub const RTN: u128 = 2;
    pub const RTZ: u128 = 3;
}

/// How a NaN result is made when an operand is a NaN (an operation's own invalid
/// case always gives [`Fmt::default_nan`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanRule {
    /// The first NaN operand in operand order, payload kept, quieted only when
    /// MODE.IEEE is set (with IEEE clear a signaling NaN passes unchanged). Measured
    /// on RDNA2 by AnyPS5 (gfx103x) for unary ops, add/mul/fma and the packed ops.
    FirstQuieted,
    /// Always [`Fmt::default_nan`].
    Default,
}

/// When an output-flushed result counts as denormal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tiny {
    /// IEEE 754 tininess after rounding: the value rounded to the format's
    /// precision with an unbounded exponent, in the operation's round mode, is below
    /// the smallest normal. Measured on gfx103x by AnyPS5: 0x3f7fffff × 0x00800000
    /// flushes to 0, 0x3f7ffffe × 0x00800001 gives 0x00800000.
    AfterRounding,
    /// The exact result is below the smallest normal.
    BeforeRounding,
    /// The result rounded in the format (denormal precision) is a denormal. Measured
    /// for f32 fma with a nonzero addend (AnyPS5 `F32FmaDenormalMode1`, RDNA2):
    /// −(2^-126 − 2^-150 + 2^-173) is kept as −2^-126, which
    /// [`Tiny::AfterRounding`] would flush.
    InFormat,
}

/// The policies above, in one place. [`Policy::RDNA2`] is the model's claim about
/// the hardware; every field is a recorded assumption until measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Policy {
    pub nan: NanRule,
    pub tiny: Tiny,
    /// Tininess of [`fma`]'s fused result (a zero addend takes [`mul`]'s, `tiny`).
    pub fma_tiny: Tiny,
}

impl Policy {
    pub const RDNA2: Policy = Policy {
        nan: NanRule::FirstQuieted,
        tiny: Tiny::AfterRounding,
        fma_tiny: Tiny::InFormat,
    };
    /// Plain IEEE 754 with default-NaN results: what the soft-float tests compare to.
    pub const IEEE_DEFAULT_NAN: Policy = Policy {
        nan: NanRule::Default,
        tiny: Tiny::AfterRounding,
        fma_tiny: Tiny::AfterRounding,
    };
}

/// The float controls an operation reads, as 1- and 2-bit vectors (so they may be
/// symbolic: a program's MODE writes are data).
#[derive(Debug, Clone)]
pub struct Ctl<B: Bv> {
    /// 2 bits, [`rm`].
    pub round: B,
    /// 1 bit each: denormal inputs kept / denormal outputs kept.
    pub den_in: B,
    pub den_out: B,
    pub ieee: B,
    pub dx10_clamp: B,
    pub policy: Policy,
}

impl<B: Bv> Ctl<B> {
    /// Nearest even, denormals kept both ways, IEEE on, no clamp: IEEE 754.
    pub fn ieee() -> Self {
        Ctl {
            round: B::lit(2, rm::RNE),
            den_in: B::t(),
            den_out: B::t(),
            ieee: B::t(),
            dx10_clamp: B::f(),
            policy: Policy::IEEE_DEFAULT_NAN,
        }
    }
    pub fn with_round(mut self, r: u128) -> Self {
        self.round = B::lit(2, r);
        self
    }
}

// ---------------------------------------------------------------------------
// Classification.

pub fn sign<B: Bv>(f: Fmt, x: &B) -> B {
    x.bit(f.w() - 1)
}
pub fn exp_field<B: Bv>(f: Fmt, x: &B) -> B {
    x.extract(f.w() - 2, f.m)
}
pub fn man<B: Bv>(f: Fmt, x: &B) -> B {
    x.extract(f.m - 1, 0)
}
pub fn is_nan<B: Bv>(f: Fmt, x: &B) -> B {
    exp_field(f, x).eq(&B::ones(f.e)).band(&man(f, x).any())
}
pub fn is_snan<B: Bv>(f: Fmt, x: &B) -> B {
    is_nan(f, x).band(&x.bit(f.m - 1).not())
}
pub fn is_inf<B: Bv>(f: Fmt, x: &B) -> B {
    exp_field(f, x).eq(&B::ones(f.e)).band(&man(f, x).is_zero())
}
pub fn is_zero<B: Bv>(f: Fmt, x: &B) -> B {
    x.extract(f.w() - 2, 0).is_zero()
}
pub fn is_denorm<B: Bv>(f: Fmt, x: &B) -> B {
    exp_field(f, x).is_zero().band(&man(f, x).any())
}
pub fn quiet<B: Bv>(f: Fmt, x: &B) -> B {
    x.ori(f.quiet_bit())
}
pub fn neg<B: Bv>(f: Fmt, x: &B) -> B {
    x.xor(&x.k(f.sign_bit()))
}
pub fn abs<B: Bv>(f: Fmt, x: &B) -> B {
    x.andi(!f.sign_bit())
}
/// ±0 with the sign of `s` (1 bit).
pub fn zero_of<B: Bv>(f: Fmt, s: &B) -> B {
    s.concat(&B::zero(f.w() - 1))
}
pub fn inf_of<B: Bv>(f: Fmt, s: &B) -> B {
    s.concat(&B::lit(f.w() - 1, f.inf()))
}

/// Input denormal handling: a denormal reads as ±0 unless `keep` (1 bit).
pub fn flush_in<B: Bv>(f: Fmt, x: &B, keep: &B) -> B {
    let z = zero_of(f, &sign(f, x));
    B::ite(&is_denorm(f, x).band(&keep.not()), &z, x)
}

/// Output denormal handling: a denormal result is ±0 unless `keep` (1 bit). Applied
/// to every finite result, including those that pass an operand through (x + 0).
pub fn flush_out<B: Bv>(f: Fmt, x: &B, keep: &B) -> B {
    flush_in(f, x, keep)
}

/// The NaN an operation with NaN operands `xs` (already input-flushed) gives, and
/// whether any operand is a NaN.
pub fn nan_result<B: Bv>(f: Fmt, xs: &[&B], p: Policy, ieee: &B) -> (B, B) {
    let mut any = B::f();
    let mut r = B::lit(f.w(), f.default_nan());
    if p.nan == NanRule::FirstQuieted {
        for x in xs.iter().rev() {
            let q = B::ite(ieee, &quiet(f, x), x);
            r = B::ite(&is_nan(f, x), &q, &r);
        }
    }
    for x in xs {
        any = any.bor(&is_nan(f, x));
    }
    (r, any)
}

// ---------------------------------------------------------------------------
// Unpacked finite values.

/// A finite nonzero value `(-1)^sign × sig × 2^(exp − (sig width − 1))`, with sig's
/// top bit set (normalized), for a value that is not NaN, ∞ or 0.
#[derive(Debug, Clone)]
pub struct Unp<B: Bv> {
    pub sign: B,
    /// Signed, [`EW`] bits: the exponent of sig's top bit.
    pub exp: B,
    /// `f.m + 1` bits, top bit set unless the value is zero.
    pub sig: B,
}

/// Unpacks a value that is finite (zero gives sig 0). Denormals are normalized.
pub fn unpack<B: Bv>(f: Fmt, x: &B) -> Unp<B> {
    let s = sign(f, x);
    let e = exp_field(f, x);
    let m = man(f, x);
    let normal = e.any();
    let one = B::lit(1, 1);
    let sig_n = one.concat(&m);
    let sig_d = B::zero(1).concat(&m);
    // normal: exp = e - bias; denormal: value = m × 2^(emin - m)
    let exp_n = e.zext(EW).subi(f.bias() as u128);
    let lz0 = sig_d.clz(); // leading zeros in m+1 bits
    let sig_dn = sig_d.shl(&lz0);
    let lz = lz0.resize(EW);
    let exp_d = B::lit(EW, f.emin() as u128 & crate::bv::mask(EW)).sub(&lz);
    Unp {
        sign: s,
        exp: B::ite(&normal, &exp_n, &exp_d),
        sig: B::ite(&normal, &sig_n, &sig_dn),
    }
}

/// Logical right shift of `x` by `n` (any width, unsigned), with every bit shifted
/// out or-ed into the lowest bit (sticky). `n` may exceed the width.
pub fn shr_sticky<B: Bv>(x: &B, n: &B) -> B {
    let w = x.width();
    let nw = n.width().max(8);
    let n = n.zext(nw);
    let big = n.uge(&B::lit(nw, w as u128));
    let nn = if nw > w { n.trunc(w) } else { n.zext(w) };
    let shifted = x.lshr(&nn);
    let lost = x.and(&B::ones(w).shl(&nn).not());
    let r = shifted.or(&lost.any().zext(w));
    B::ite(&big, &x.any().zext(w), &r)
}

/// Rounds `(-1)^sign × sig × 2^(exp − (W − 1))` (sig of any width W, not
/// necessarily normalized; a nonzero bit below means "and more") to format `f`.
/// `sig == 0` gives ±0 with `sign`. Overflow follows the rounding mode (∞ or the
/// largest finite). `den_out` 0 flushes a denormal result to ±0 per [`Tiny`].
pub fn round_pack<B: Bv>(f: Fmt, sign: &B, exp: &B, sig: &B, c: &Ctl<B>) -> B {
    // Room for the kept bits, guard, round and a spare: widen on the right (the
    // top bit keeps its exponent).
    let sig = if sig.width() < f.m + 4 {
        sig.zext(f.m + 4).shli(f.m + 4 - sig.width())
    } else {
        sig.clone()
    };
    let w = sig.width();
    // Normalize: top bit to W-1.
    let lz = sig.clz();
    let sig = sig.shl(&lz);
    let lz_e = lz.resize(EW);
    let exp = exp.sub(&lz_e);
    // Where the kept mantissa's lsb lands: normal keeps m+1 bits; below emin, fewer.
    let emin = B::lit(EW, f.emin() as u128 & crate::bv::mask(EW));
    let below = exp.slt(&emin);
    let extra = B::ite(&below, &emin.sub(&exp), &B::zero(EW)); // extra right shift for denormals
    let keep_shift = (w - (f.m + 1)) as u128; // bits below the lsb when normal
    // shift so that the result has m+1 bits plus 2 bits (guard, round) and sticky:
    // first shift by keep_shift-2 (constant), then by `extra` with sticky.
    let pre = shr_sticky(&sig, &B::lit(8, keep_shift - 2)); // W bits, value in low m+3 bits
    let pre = pre.trunc(f.m + 3 + 1); // one spare bit on top stays 0
    let t = shr_sticky(&pre, &extra);
    let lsb = t.bit(2);
    let guard = t.bit(1);
    let rest = t.bit(0);
    let inexact = guard.bor(&rest);
    let r = &c.round;
    let up_rne = guard.band(&rest.bor(&lsb));
    let up_rtp = inexact.band(&sign.not());
    let up_rtn = inexact.band(sign);
    let up = B::ite(
        &r.eqi(rm::RNE),
        &up_rne,
        &B::ite(
            &r.eqi(rm::RTP),
            &up_rtp,
            &B::ite(&r.eqi(rm::RTN), &up_rtn, &B::f()),
        ),
    );
    let mant = t.lshri(2).trunc(f.m + 2); // m+1 bits + carry
    let mant = mant.add(&up.zext(f.m + 2));
    // Encode: (biased exponent − 1) × 2^m + mant, where a denormal has biased − 1 = 0
    // with mant < 2^m and the carries take care of the rest.
    let be1 = B::ite(
        &below,
        &B::zero(EW),
        &exp.addi((f.bias() - 1) as u128 & crate::bv::mask(EW)),
    );
    let ww = f.w() + 2;
    let enc = be1
        .resize(ww)
        .shl(&B::lit(ww, f.m as u128))
        .add(&mant.zext(ww));
    // Overflow: biased exponent field reached all ones (or exp too large before).
    let too_big = exp
        .sgt(&B::lit(EW, f.emax() as u128))
        .bor(&enc.uge(&B::lit(ww, f.inf())));
    let to_inf = B::ite(
        &r.eqi(rm::RNE),
        &B::t(),
        &B::ite(
            &r.eqi(rm::RTP),
            &sign.not(),
            &B::ite(&r.eqi(rm::RTN), sign, &B::f()),
        ),
    );
    let ovf = B::ite(
        &to_inf,
        &B::lit(f.w() - 1, f.inf()),
        &B::lit(f.w() - 1, f.max_finite()),
    );
    let body = B::ite(&too_big, &ovf, &enc.trunc(f.w() - 1));
    let out = sign.concat(&body);
    // Zero significand: signed zero.
    let out = B::ite(&sig.is_zero(), &zero_of(f, sign), &out);
    // Output denormal flush.
    let tiny = match c.policy.tiny {
        Tiny::AfterRounding => {
            // round to m+1 bits with no exponent floor; a carry out of the
            // mantissa lifts the exponent by one
            let u = shr_sticky(&sig, &B::lit(8, keep_shift - 2)).trunc(f.m + 4);
            let (ulsb, ug, ur) = (u.bit(2), u.bit(1), u.bit(0));
            let uin = ug.bor(&ur);
            let uup = B::ite(
                &r.eqi(rm::RNE),
                &ug.band(&ur.bor(&ulsb)),
                &B::ite(
                    &r.eqi(rm::RTP),
                    &uin.band(&sign.not()),
                    &B::ite(&r.eqi(rm::RTN), &uin.band(sign), &B::f()),
                ),
            );
            let all_ones = u.extract(f.m + 2, 2).eq(&B::ones(f.m + 1));
            let e2 = B::ite(&uup.band(&all_ones), &exp.addi(1), &exp);
            e2.slt(&emin).band(&sig.any())
        }
        Tiny::BeforeRounding => below.band(&sig.any()),
        Tiny::InFormat => is_denorm(f, &out),
    };
    B::ite(&tiny.band(&c.den_out.not()), &zero_of(f, sign), &out)
}

/// Sign of an exact zero sum of opposite-signed operands: −0 only toward −∞.
fn cancel_sign<B: Bv>(c: &Ctl<B>) -> B {
    c.round.eqi(rm::RTN)
}

/// a + b.
pub fn add<B: Bv>(f: Fmt, a: &B, b: &B, c: &Ctl<B>) -> B {
    let a = flush_in(f, a, &c.den_in);
    let b = flush_in(f, b, &c.den_in);
    let (nan, any_nan) = nan_result(f, &[&a, &b], c.policy, &c.ieee);
    let (ia, ib) = (is_inf(f, &a), is_inf(f, &b));
    let (sa, sb) = (sign(f, &a), sign(f, &b));
    let inf_inf_opp = ia.band(&ib).band(&sa.xor(&sb));
    let (za, zb) = (is_zero(f, &a), is_zero(f, &b));
    // finite path
    let ua = unpack(f, &a);
    let ub = unpack(f, &b);
    let w = 2 * (f.m + 1) + 3;
    // align: larger exponent first
    let a_big = ub
        .exp
        .slt(&ua.exp)
        .bor(&ua.exp.eq(&ub.exp).band(&ub.sig.ule(&ua.sig)));
    let (hi_s, hi_e, hi_m) = (
        B::ite(&a_big, &ua.sign, &ub.sign),
        B::ite(&a_big, &ua.exp, &ub.exp),
        B::ite(&a_big, &ua.sig, &ub.sig),
    );
    let (lo_s, lo_e, lo_m) = (
        B::ite(&a_big, &ub.sign, &ua.sign),
        B::ite(&a_big, &ub.exp, &ua.exp),
        B::ite(&a_big, &ub.sig, &ua.sig),
    );
    let top = w - 2; // hi's top bit lands here, one spare bit above for the carry
    let hi_w = hi_m.zext(w).shli(top - f.m);
    let lo_w = lo_m.zext(w).shli(top - f.m);
    let d = hi_e.sub(&lo_e); // >= 0
    let lo_w = shr_sticky(&lo_w, &d);
    let same = hi_s.eq(&lo_s);
    let s = B::ite(&same, &hi_w.add(&lo_w), &hi_w.sub(&lo_w));
    // value = s × 2^(hi_e − top)  → exponent of bit (w−1) is hi_e + 1
    let r = round_pack(f, &hi_s, &hi_e.addi(1), &s, c);
    let exact_zero = s.is_zero();
    let r = B::ite(&exact_zero, &zero_of(f, &cancel_sign(c)), &r);
    // zeros
    let both_zero_sign = B::ite(&sa.eq(&sb), &sa, &cancel_sign(c));
    let r = B::ite(
        &za.band(&zb),
        &zero_of(f, &both_zero_sign),
        &B::ite(&za, &b, &B::ite(&zb, &a, &r)),
    );
    // infinities
    let r = B::ite(&ia, &a, &B::ite(&ib, &b, &r));
    let r = B::ite(&inf_inf_opp, &B::lit(f.w(), f.default_nan()), &r);
    B::ite(&any_nan, &nan, &flush_out(f, &r, &c.den_out))
}

pub fn sub<B: Bv>(f: Fmt, a: &B, b: &B, c: &Ctl<B>) -> B {
    // The subtrahend is negated before the NaN rule reads it: a NaN `b` comes out
    // with its sign flipped (measured, AnyPS5 `F32ArithmeticNan`/`F16ArithmeticNan`).
    add(f, a, &neg(f, b), c)
}

/// a × b.
pub fn mul<B: Bv>(f: Fmt, a: &B, b: &B, c: &Ctl<B>) -> B {
    let a = flush_in(f, a, &c.den_in);
    let b = flush_in(f, b, &c.den_in);
    let (nan, any_nan) = nan_result(f, &[&a, &b], c.policy, &c.ieee);
    let s = sign(f, &a).xor(&sign(f, &b));
    let (ia, ib, za, zb) = (is_inf(f, &a), is_inf(f, &b), is_zero(f, &a), is_zero(f, &b));
    let invalid = ia.band(&zb).bor(&ib.band(&za));
    let ua = unpack(f, &a);
    let ub = unpack(f, &b);
    let w = 2 * (f.m + 1);
    let p = ua.sig.zext(w).mul(&ub.sig.zext(w));
    // sig_a × sig_b × 2^(ea − m + eb − m); top bit of a w-bit p is 2^(w−1)
    // exponent of bit w−1: ea + eb + 1
    let r = round_pack(
        f,
        &s,
        &ua.exp.add(&ub.exp).addi(1),
        &p.zext(w + 2).shli(2),
        c,
    );
    let r = B::ite(&za.bor(&zb), &zero_of(f, &s), &r);
    let r = B::ite(&ia.bor(&ib), &inf_of(f, &s), &r);
    let r = B::ite(&invalid, &B::lit(f.w(), f.default_nan()), &r);
    B::ite(&any_nan, &nan, &flush_out(f, &r, &c.den_out))
}

/// a × b + c, rounded once.
pub fn fma<B: Bv>(f: Fmt, a: &B, b: &B, cc: &B, c: &Ctl<B>) -> B {
    assert!(
        3 * (f.m + 1) + 8 <= 128,
        "fma of {f:?} is wider than 128 bits"
    );
    let a = flush_in(f, a, &c.den_in);
    let b = flush_in(f, b, &c.den_in);
    let z = flush_in(f, cc, &c.den_in);
    let (nan, any_nan) = nan_result(f, &[&a, &b, &z], c.policy, &c.ieee);
    let ps = sign(f, &a).xor(&sign(f, &b));
    let (ia, ib, za, zb) = (is_inf(f, &a), is_inf(f, &b), is_zero(f, &a), is_zero(f, &b));
    let (iz, zz, zs) = (is_inf(f, &z), is_zero(f, &z), sign(f, &z));
    let pinf = ia.bor(&ib);
    let pzero = za.bor(&zb);
    let invalid = ia
        .band(&zb)
        .bor(&ib.band(&za))
        .bor(&pinf.band(&iz).band(&ps.xor(&zs)));
    let ua = unpack(f, &a);
    let ub = unpack(f, &b);
    let uz = unpack(f, &z);
    let pw = 2 * (f.m + 1);
    let p = ua.sig.zext(pw).mul(&ub.sig.zext(pw)); // top bit at pw−1 or pw−2
    let pe = ua.exp.add(&ub.exp).addi(1); // exponent of bit pw−1
    // Work width: product bits, plus room to place the addend above or below.
    let w = 3 * (f.m + 1) + 6;
    let top = w - 2;
    // Place both with their reference bit at `top`; product reference bit = pw−1.
    let p_w = p.zext(w).shli(top - (pw - 1));
    let z_w = uz.sig.zext(w).shli(top - f.m);
    // A zero addend or zero product does not take part in alignment.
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
    let d = he.sub(&le);
    let lm = shr_sticky(&lm, &d);
    let same = hs.eq(&ls);
    // When signs differ the smaller may be the larger magnitude (same exponent).
    let diff = hm.sub(&lm);
    let neg_diff = diff.msb().band(&same.not());
    let sum = B::ite(&same, &hm.add(&lm), &B::ite(&neg_diff, &lm.sub(&hm), &diff));
    let rs = B::ite(&neg_diff, &ls, &hs);
    let fc = Ctl {
        policy: Policy {
            tiny: c.policy.fma_tiny,
            ..c.policy
        },
        ..c.clone()
    };
    let r = round_pack(f, &rs, &he.addi(1), &sum, &fc);
    let r = B::ite(&sum.is_zero(), &zero_of(f, &cancel_sign(c)), &r);
    // product zero: result is z (+ signed zero rules)
    let zero_sum_sign = B::ite(&ps.eq(&zs), &ps, &cancel_sign(c));
    let r = B::ite(
        &pzero.band(&zz),
        &zero_of(f, &zero_sum_sign),
        &B::ite(&pzero, &z, &r),
    );
    let r = B::ite(
        &zz.band(&pzero.not()),
        &mul(
            f,
            &a,
            &b,
            &Ctl {
                den_in: B::t(),
                ..c.clone()
            },
        ),
        &r,
    );
    let r = B::ite(&pinf, &inf_of(f, &ps), &B::ite(&iz, &z, &r));
    // An invalid product (0 × ∞) gives the default NaN even when the addend is a NaN
    // (measured on RDNA2, AnyPS5 `F32ArithmeticNan`: ∞ × 0 + qNaN = 0xffc00000).
    let inv_prod = ia.band(&zb).bor(&ib.band(&za));
    let r = B::ite(
        &invalid,
        &B::lit(f.w(), f.default_nan()),
        &flush_out(f, &r, &c.den_out),
    );
    let r = B::ite(&any_nan, &nan, &r);
    B::ite(&inv_prod, &B::lit(f.w(), f.default_nan()), &r)
}

/// Converts between formats (widening is exact; narrowing rounds by `c.round`).
/// `c.den_in` applies to the source format's denormals, `c.den_out` to the result's.
pub fn convert<B: Bv>(from: Fmt, to: Fmt, x: &B, c: &Ctl<B>) -> B {
    let x = flush_in(from, x, &c.den_in);
    let s = sign(from, &x);
    // NaN: keep the top payload bits, quieted.
    let pay = man(from, &x);
    let pay = if to.m >= from.m {
        pay.zext(to.m).shli(to.m - from.m)
    } else {
        pay.extract(from.m - 1, from.m - to.m)
    };
    let nan_raw = s.concat(&B::ones(to.e)).concat(&pay);
    let nan_out = B::ite(&c.ieee, &nan_raw.ori(to.quiet_bit()), &nan_raw);
    // a narrowed signaling payload that became all zero must stay a NaN
    let nan_out = B::ite(
        &man(to, &nan_out).is_zero(),
        &nan_out.ori(to.quiet_bit()),
        &nan_out,
    );
    let nan_out = if c.policy.nan == NanRule::Default {
        B::lit(to.w(), to.default_nan())
    } else {
        nan_out
    };
    let u = unpack(from, &x);
    let w = (from.m + 1).max(to.m + 3) + 2;
    let sig = u.sig.zext(w).shli(w - 1 - from.m);
    let r = round_pack(to, &s, &u.exp, &sig, c);
    let r = B::ite(&is_zero(from, &x), &zero_of(to, &s), &r);
    let r = B::ite(&is_inf(from, &x), &inf_of(to, &s), &r);
    B::ite(&is_nan(from, &x), &nan_out, &r)
}

/// An integer of width `x.width()` (signed if `signed`) to format `f`.
pub fn from_int<B: Bv>(f: Fmt, x: &B, signed: bool, c: &Ctl<B>) -> B {
    let n = x.width();
    let s = if signed { x.msb() } else { B::f() };
    let mag = if signed {
        B::ite(&s, &x.neg(), x)
    } else {
        x.clone()
    };
    let w = (n + 3).max(f.m + 3);
    let sig = mag.zext(w).shli(w - n);
    // bit w−1 of sig is 2^(n−1)
    let r = round_pack(f, &s, &B::lit(EW, (n - 1) as u128), &sig, c);
    B::ite(&mag.is_zero(), &B::zero(f.w()), &r)
}

/// Format `f` to a `n`-bit integer, rounding toward zero, saturating; NaN gives 0
/// (RDNA2's v_cvt_i32_f32 / v_cvt_u32_f32 rule).
pub fn to_int<B: Bv>(f: Fmt, x: &B, n: u32, signed: bool, c: &Ctl<B>) -> B {
    let x = flush_in(f, x, &c.den_in);
    let s = sign(f, &x);
    let u = unpack(f, &x);
    // value = sig × 2^(exp − m); integer part = sig >> (m − exp) or << (exp − m)
    let w = n.max(f.m + 1) + 2;
    let sig = u.sig.zext(w);
    let e = u.exp.clone();
    let sh_r = B::lit(EW, f.m as u128).sub(&e); // positive: shift right
    let right = sh_r.sgt(&B::zero(EW));
    let rshift = B::ite(
        &sh_r.sgt(&B::lit(EW, w as u128)),
        &B::lit(EW, w as u128),
        &sh_r,
    );
    let lshift = B::ite(&right, &B::zero(EW), &e.subi(f.m as u128));
    let fits_l = lshift.slt(&B::lit(EW, n as u128));
    let r_val = sig.lshr(&rshift.resize(w));
    let l_val = sig.shl(&lshift.resize(w));
    let mag = B::ite(&right, &r_val, &l_val);
    let ww = w.max(n + 2);
    let mag = mag.zext(ww);
    let too_big_exp = e.sge(&B::lit(EW, n as u128));
    let (max, min) = if signed {
        (
            B::lit(n, crate::bv::mask(n - 1)),
            B::lit(n, 1u128 << (n - 1)),
        )
    } else {
        (B::ones(n), B::zero(n))
    };
    let limit_pos = if signed {
        crate::bv::mask(n - 1)
    } else {
        crate::bv::mask(n)
    };
    let limit_neg = if signed { 1u128 << (n - 1) } else { 0 };
    let over_pos = too_big_exp
        .bor(&fits_l.not().band(&right.not()))
        .bor(&mag.ugt(&B::lit(ww, limit_pos)));
    let over_neg = too_big_exp
        .bor(&fits_l.not().band(&right.not()))
        .bor(&mag.ugt(&B::lit(ww, limit_neg)));
    let pos = B::ite(&over_pos, &max, &mag.trunc(n));
    let negv = B::ite(&over_neg, &min, &mag.trunc(n).neg());
    let r = B::ite(&s, &negv, &pos);
    let r = B::ite(&is_inf(f, &x), &B::ite(&s, &min, &max), &r);
    let r = B::ite(&is_zero(f, &x), &B::zero(n), &r);
    B::ite(&is_nan(f, &x), &B::zero(n), &r)
}

/// IEEE comparison predicates on (input-flushed) values: (lt, eq, unordered).
pub fn compare<B: Bv>(f: Fmt, a: &B, b: &B, c: &Ctl<B>) -> (B, B, B) {
    let a = flush_in(f, a, &c.den_in);
    let b = flush_in(f, b, &c.den_in);
    let un = is_nan(f, &a).bor(&is_nan(f, &b));
    let both_zero = is_zero(f, &a).band(&is_zero(f, &b));
    let eq = a.eq(&b).bor(&both_zero).band(&un.not());
    let (sa, sb) = (sign(f, &a), sign(f, &b));
    let ma = abs(f, &a);
    let mb = abs(f, &b);
    // a < b
    let lt_pos = sa.not().band(&sb.not()).band(&ma.ult(&mb));
    let lt_neg = sa.band(&sb).band(&mb.ult(&ma));
    let lt_mix = sa.band(&sb.not()).band(&both_zero.not());
    let lt = lt_pos.bor(&lt_neg).bor(&lt_mix).band(&un.not());
    (lt, eq, un)
}
