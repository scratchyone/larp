//! The transcendental approximations: `v_rcp`, `v_rcp_iflag`, `v_rsq`, `v_sqrt`,
//! `v_exp`, `v_log`, `v_sin`, `v_cos` (f32 and f16).
//!
//! RDNA2 does not define their in-domain bits: the guide gives an error bound
//! ("1ULP" for the f32 forms of rcp/rsq/sqrt/exp/log, "0.51ULP" for the f16 forms,
//! nothing for sin/cos). So each in-domain value is an uninterpreted function
//! ([`crate::uf::name`]), and everything else is exact around it:
//!
//! - NaN inputs: returned quieted when MODE.IEEE is 1 and unchanged when it is 0
//!   (AnyPS5 hw-oracle, RDNA2 gfx1035, both modes). Invalid inputs (√ and log of a
//!   negative number, sin/cos of ±∞) give the default NaN 0xffc00000 / 0xfe00
//!   (guide §12.8 functional examples).
//! - Denormals: the f32 rcp, rcp_iflag, rsq, sqrt, exp, log and cos read a denormal
//!   source as a zero of its sign and write a result below 2^-126 as a zero of its
//!   sign *whatever MODE says* (guide: "denormals are flushed"; AnyPS5
//!   RcpDenormalResult and TranscendentalOutputModifier pin this at FLOAT_MODE 0xf0
//!   and 0xc0). `v_sin_f32` follows MODE's f32 denormal bits (AnyPS5
//!   F32SinCosDenormalModes, gfx1031/gfx1036). The f16 forms follow MODE's f16/f64
//!   denormal bits for input and output (AnyPS5 F16DenormalFlush, gfx1036, every
//!   f16 input).
//! - Rounding mode: none of these reads MODE's round fields.
//! - FP16_OVFL (MODE[23]): an f16 result that would be ±∞ is ±0x7bff unless the
//!   source is ±∞ (AnyPS5 Fp16Overflow, gfx1036).
//! - Exact points: rcp/rsq/log of ±0, ±∞ and the like per the guide's tables;
//!   sin/cos at every multiple of a quarter turn are exactly 0 or ±1, a zero result is
//!   +0 unless the source is -0, and `v_sin_f32` of |x| < 1.5 × 2^-12 is
//!   x × 0x40c90fd5 rounded to nearest (AnyPS5 SinCosReduction / SinCosNearZero,
//!   gfx1010/gfx1036, and the guide's sin(-MaxFloat) = +0).
//! - Structure: `v_rcp_f32` of m × 2^e is `rcp_f32(m)` × 2^-e (AnyPS5 RcpHardware:
//!   256 mantissas × 6 exponents × 2 signs, gfx1031), so its function is
//!   uninterpreted only on [1, 2). `v_rcp_iflag_f32` is the same function.
//!
//! [`axioms`] gives what is known about each function's values as 1-bit terms a
//! solver can assume; [`axioms_text`] instantiates them for every application in a
//! set of terms, [`axioms_forall_text`] states them once with a quantifier.

use super::{Def, LaneIn, LaneOut, Op};
use crate::bv::{Bv, Node, S};
use crate::fp::{self, Ctl, EW, F16, F32, Fmt, Policy};
use crate::mode::bits;
use crate::uf::name as N;

/// What one lane's MODE gives a transcendental.
struct Env<B: Bv> {
    f: Fmt,
    ieee: B,
    den_in: B,
    den_out: B,
    /// FP16_OVFL (always 0 for f32).
    ovfl: B,
}

/// f32 forms that flush both ways whatever MODE says.
fn env32_flush<B: Bv>(mode: &B) -> Env<B> {
    Env {
        f: F32,
        ieee: mode.bit(bits::IEEE),
        den_in: B::f(),
        den_out: B::f(),
        ovfl: B::f(),
    }
}

/// `v_sin_f32`: MODE's f32 denormal bits.
fn env32_mode<B: Bv>(mode: &B) -> Env<B> {
    Env {
        f: F32,
        ieee: mode.bit(bits::IEEE),
        den_in: mode.bit(bits::DENORM32),
        den_out: mode.bit(bits::DENORM32 + 1),
        ovfl: B::f(),
    }
}

fn env16<B: Bv>(mode: &B) -> Env<B> {
    Env {
        f: F16,
        ieee: mode.bit(bits::IEEE),
        den_in: mode.bit(bits::DENORM16),
        den_out: mode.bit(bits::DENORM16 + 1),
        ovfl: mode.bit(bits::FP16_OVFL),
    }
}

fn lit<B: Bv>(f: Fmt, x: u128) -> B {
    B::lit(f.w(), x)
}

fn one<B: Bv>(f: Fmt) -> B {
    lit(f, (f.bias() as u128) << f.m)
}

/// `mag` (sign bit ignored) with sign `s`.
fn with_sign<B: Bv>(f: Fmt, s: &B, mag: &B) -> B {
    s.concat(&mag.extract(f.w() - 2, 0))
}

/// Shared ending: output denormal flush, FP16_OVFL, and the NaN cases.
fn finish<B: Bv>(e: &Env<B>, x: &B, r: &B, nan_out: &B, is_nan: &B) -> B {
    let f = e.f;
    let r = fp::flush_out(f, r, &e.den_out);
    let clamp = e
        .ovfl
        .band(&fp::is_inf(f, &r))
        .band(&fp::is_inf(f, x).not());
    let r = B::ite(
        &clamp,
        &with_sign(f, &fp::sign(f, &r), &lit(f, f.max_finite())),
        &r,
    );
    B::ite(is_nan, nan_out, &r)
}

/// Input flush and the NaN result.
fn start<B: Bv>(e: &Env<B>, x: &B) -> (B, B, B) {
    let xf = fp::flush_in(e.f, x, &e.den_in);
    let (n, any) = fp::nan_result(e.f, &[&xf], Policy::RDNA2, &e.ieee);
    (xf, n, any)
}

fn default_nan<B: Bv>(f: Fmt) -> B {
    lit(f, f.default_nan())
}

/// `v_rcp_f32` magnitude of a positive normal `a`: the uninterpreted reciprocal of
/// its mantissa in [1, 2), rescaled by its exponent. A result below 2^-126 is +0.
fn rcp32_mag<B: Bv>(a: &B) -> B {
    let m = fp::man(F32, a);
    let xm = B::lit(9, 0x7f).concat(&m);
    let q = B::uf(N::RCP_F32, &[xm], 32);
    let eq = fp::exp_field(F32, &q).zext(EW);
    let ea = fp::exp_field(F32, a).zext(EW);
    let er = eq.addi(127).sub(&ea);
    let normal = er.trunc(8).concat(&fp::man(F32, &q));
    let normal = B::zero(1).concat(&normal);
    let r = B::ite(&er.slt(&B::lit(EW, 1)), &B::zero(32), &normal);
    B::ite(&er.sgt(&B::lit(EW, 254)), &lit(F32, F32.inf()), &r)
}

fn rcp<B: Bv>(e: &Env<B>, x: &B) -> B {
    let f = e.f;
    let (xf, nan, isn) = start(e, x);
    let s = fp::sign(f, &xf);
    let a = fp::abs(f, &xf);
    let fin = if f == F32 {
        rcp32_mag(&a)
    } else {
        B::uf(N::RCP_F16, std::slice::from_ref(&a), 16)
    };
    let mag = B::ite(
        &fp::is_zero(f, &a),
        &lit(f, f.inf()),
        &B::ite(&fp::is_inf(f, &a), &B::zero(f.w()), &fin),
    );
    finish(e, x, &with_sign(f, &s, &mag), &nan, &isn)
}

/// rsq, sqrt and log: defined on positive numbers; a negative nonzero source is
/// invalid.
fn positive_domain<B: Bv>(e: &Env<B>, x: &B, name: &'static str, zero: B, inf: B) -> B {
    let f = e.f;
    let (xf, nan, isn) = start(e, x);
    let fin = B::uf(name, std::slice::from_ref(&xf), f.w());
    let r = B::ite(&fp::is_inf(f, &xf), &inf, &fin);
    let r = B::ite(&fp::sign(f, &xf), &default_nan(f), &r);
    let r = B::ite(&fp::is_zero(f, &xf), &zero, &r);
    finish(e, x, &r, &nan, &isn)
}

fn rsq<B: Bv>(e: &Env<B>, x: &B, name: &'static str) -> B {
    let f = e.f;
    let s = fp::sign(f, &fp::flush_in(f, x, &e.den_in));
    positive_domain(e, x, name, fp::inf_of(f, &s), B::zero(f.w()))
}

fn sqrt<B: Bv>(e: &Env<B>, x: &B, name: &'static str) -> B {
    let f = e.f;
    let s = fp::sign(f, &fp::flush_in(f, x, &e.den_in));
    positive_domain(e, x, name, fp::zero_of(f, &s), lit(f, f.inf()))
}

fn log<B: Bv>(e: &Env<B>, x: &B, name: &'static str) -> B {
    let f = e.f;
    positive_domain(e, x, name, fp::inf_of(f, &B::t()), lit(f, f.inf()))
}

fn exp<B: Bv>(e: &Env<B>, x: &B, name: &'static str) -> B {
    let f = e.f;
    let (xf, nan, isn) = start(e, x);
    let fin = B::uf(name, std::slice::from_ref(&xf), f.w());
    let inf = B::ite(&fp::sign(f, &xf), &B::zero(f.w()), &lit(f, f.inf()));
    let r = B::ite(&fp::is_inf(f, &xf), &inf, &fin);
    let r = B::ite(&fp::is_zero(f, &xf), &one(f), &r);
    finish(e, x, &r, &nan, &isn)
}

/// For a finite `x`: whether 4|x| is an integer, and 4|x| mod 4 (2 bits).
fn quarter<B: Bv>(f: Fmt, x: &B) -> (B, B) {
    let u = fp::unpack(f, &fp::abs(f, x));
    let sw = f.m + 3;
    let sig = u.sig.zext(sw);
    // 4|x| = sig × 2^(exp − m + 2); t = exp − m + 2.
    let t = u.exp.subi(f.m as u128 - 2);
    let up = t.sge(&B::zero(EW));
    let up_amt = B::ite(&t.sgt(&B::lit(EW, 2)), &B::lit(EW, 2), &t);
    let dn = t.neg();
    let dn_big = dn.sgt(&B::lit(EW, f.m as u128 + 1));
    let dn_amt = B::ite(&dn_big, &B::lit(EW, f.m as u128 + 1), &dn);
    let kept_dn = sig.lshr(&dn_amt.resize(sw));
    let exact_dn = kept_dn.shl(&dn_amt.resize(sw)).eq(&sig).band(&dn_big.not());
    let q = B::ite(&up, &sig.shl(&up_amt.resize(sw)), &kept_dn).extract(1, 0);
    let is_q = up.bor(&exact_dn).band(&fp::is_zero(f, x).not());
    (is_q, q)
}

/// sin (`cos` false) or cos (`cos` true) in turns.
fn trig<B: Bv>(e: &Env<B>, x: &B, name: &'static str, cos: bool) -> B {
    let f = e.f;
    let (xf, nan, isn) = start(e, x);
    let s = fp::sign(f, &xf);
    let fin = B::uf(name, std::slice::from_ref(&xf), f.w());
    let fin = B::ite(&fp::is_zero(f, &fin), &B::zero(f.w()), &fin);
    let (is_q, q) = quarter(f, &xf);
    let qv = if cos { q.addi(1) } else { q.clone() };
    // sin of quarter index qv: 0, 1, 0, -1 (and odd in x for sin).
    let unit = one::<B>(f);
    let peak_neg = qv.eqi(3);
    let peak_neg = if cos { peak_neg } else { peak_neg.xor(&s) };
    let peak = with_sign(f, &peak_neg, &unit);
    let exact = B::ite(&qv.bit(0), &peak, &B::zero(f.w()));
    let r = B::ite(&is_q, &exact, &fin);
    let r = if !cos && f == F32 {
        // |x| < 1.5 × 2^-12: x × 6.2831826 (0x40c90fd5), rounded to nearest.
        let c = Ctl {
            round: B::lit(2, fp::rm::RNE),
            den_in: B::t(),
            den_out: B::t(),
            ieee: e.ieee.clone(),
            dx10_clamp: B::f(),
            policy: Policy::RDNA2,
        };
        let lin = fp::mul(F32, &xf, &lit(F32, 0x40c9_0fd5), &c);
        let tiny = fp::abs(F32, &xf).ult(&lit(F32, 0x39c0_0000));
        B::ite(&tiny, &lin, &r)
    } else {
        r
    };
    let r = B::ite(&fp::is_inf(f, &xf), &default_nan(f), &r);
    let r = B::ite(
        &fp::is_zero(f, &xf),
        &if cos { one(f) } else { xf.clone() },
        &r,
    );
    finish(e, x, &r, &nan, &isn)
}

macro_rules! lane {
    ($name:ident, $env:ident, $body:expr) => {
        pub fn $name<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
            let e: Env<B> = $env(&i.mode);
            let body = $body;
            LaneOut::d(body(&e, &i.src[0]))
        }
    };
}

lane!(v_rcp_f32, env32_flush, |e, x| rcp(e, x));
lane!(v_rcp_iflag_f32, env32_flush, |e, x| rcp(e, x));
lane!(v_rsq_f32, env32_flush, |e, x| rsq(e, x, N::RSQ_F32));
lane!(v_sqrt_f32, env32_flush, |e, x| sqrt(e, x, N::SQRT_F32));
lane!(v_log_f32, env32_flush, |e, x| log(e, x, N::LOG_F32));
lane!(v_exp_f32, env32_flush, |e, x| exp(e, x, N::EXP_F32));
lane!(v_sin_f32, env32_mode, |e, x| trig(e, x, N::SIN_F32, false));
lane!(v_cos_f32, env32_flush, |e, x| trig(e, x, N::COS_F32, true));
lane!(v_rcp_f16, env16, |e, x| rcp(e, x));
lane!(v_rsq_f16, env16, |e, x| rsq(e, x, N::RSQ_F16));
lane!(v_sqrt_f16, env16, |e, x| sqrt(e, x, N::SQRT_F16));
lane!(v_log_f16, env16, |e, x| log(e, x, N::LOG_F16));
lane!(v_exp_f16, env16, |e, x| exp(e, x, N::EXP_F16));
lane!(v_sin_f16, env16, |e, x| trig(e, x, N::SIN_F16, false));
lane!(v_cos_f16, env16, |e, x| trig(e, x, N::COS_F16, true));

macro_rules! top {
    ($name:literal, $f:ident, $t:ident, $uf:expr) => {
        Op { def: Def::Uf($uf), ..crate::op!($name, $f, [$t] -> $t) }
    };
}

pub fn ops() -> Vec<Op> {
    vec![
        top!("v_rcp_f32", v_rcp_f32, F32, &[N::RCP_F32]),
        top!("v_rcp_iflag_f32", v_rcp_iflag_f32, F32, &[N::RCP_F32]),
        top!("v_rsq_f32", v_rsq_f32, F32, &[N::RSQ_F32]),
        top!("v_sqrt_f32", v_sqrt_f32, F32, &[N::SQRT_F32]),
        top!("v_log_f32", v_log_f32, F32, &[N::LOG_F32]),
        top!("v_exp_f32", v_exp_f32, F32, &[N::EXP_F32]),
        top!("v_sin_f32", v_sin_f32, F32, &[N::SIN_F32]),
        top!("v_cos_f32", v_cos_f32, F32, &[N::COS_F32]),
        top!("v_rcp_f16", v_rcp_f16, F16, &[N::RCP_F16]),
        top!("v_rsq_f16", v_rsq_f16, F16, &[N::RSQ_F16]),
        top!("v_sqrt_f16", v_sqrt_f16, F16, &[N::SQRT_F16]),
        top!("v_log_f16", v_log_f16, F16, &[N::LOG_F16]),
        top!("v_exp_f16", v_exp_f16, F16, &[N::EXP_F16]),
        top!("v_sin_f16", v_sin_f16, F16, &[N::SIN_F16]),
        top!("v_cos_f16", v_cos_f16, F16, &[N::COS_F16]),
    ]
}

// ---------------------------------------------------------------------------
// Axioms.

/// The format of a transcendental function's argument and value, if `name` is one.
pub fn fmt_of(name: &str) -> Option<Fmt> {
    use N::*;
    match name {
        n if [
            RCP_F32, RSQ_F32, SQRT_F32, EXP_F32, LOG_F32, SIN_F32, COS_F32,
        ]
        .contains(&n) =>
        {
            Some(F32)
        }
        n if [
            RCP_F16, RSQ_F16, SQRT_F16, EXP_F16, LOG_F16, SIN_F16, COS_F16,
        ]
        .contains(&n) =>
        {
            Some(F16)
        }
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Alg {
    Rcp,
    Rsq,
    Sqrt,
}

/// Compares `p × 2^d` with `q` (unsigned integers, `p, q ≥ 1`, `d` signed [`EW`]
/// bits): (less, greater).
fn cmp_scaled<B: Bv>(p: &B, d: &B, q: &B) -> (B, B) {
    let (pw, qw) = (p.width(), q.width());
    let w = pw + qw + 2;
    let (p, q) = (p.zext(w), q.zext(w));
    // d ≥ qw: p·2^d ≥ 2^qw > q. −d ≥ pw: q·2^−d ≥ 2^pw > p. Otherwise no overflow.
    let left = d.sge(&B::zero(EW));
    let l_big = d.sge(&B::lit(EW, qw as u128));
    let r_amt = d.neg();
    let r_big = r_amt.sge(&B::lit(EW, pw as u128));
    let amt_l = B::ite(&l_big, &B::zero(EW), d).resize(w);
    let amt_r = B::ite(&r_big, &B::zero(EW), &r_amt).resize(w);
    let a = B::ite(&left, &p.shl(&amt_l), &p);
    let b = B::ite(&left, &q, &q.shl(&amt_r));
    let lt = B::ite(
        &left,
        &B::ite(&l_big, &B::f(), &a.ult(&b)),
        &B::ite(&r_big, &B::t(), &a.ult(&b)),
    );
    let gt = B::ite(
        &left,
        &B::ite(&l_big, &B::t(), &b.ult(&a)),
        &B::ite(&r_big, &B::f(), &b.ult(&a)),
    );
    (lt, gt)
}

/// For positive finite `v` and positive finite `x`: is `v` below / above the exact
/// value of the algebraic function at `x`?
fn alg_side<B: Bv>(f: Fmt, k: Alg, v: &B, x: &B) -> (B, B) {
    let uv = fp::unpack(f, v);
    let ux = fp::unpack(f, x);
    let n = f.m + 1;
    let (sv, sx) = (uv.sig.zext(3 * n), ux.sig.zext(3 * n));
    let m = f.m as u128;
    match k {
        // v·x vs 1: sv·sx·2^(ev+ex−2m) vs 1
        Alg::Rcp => cmp_scaled(
            &sv.mul(&sx),
            &uv.exp.add(&ux.exp).subi(2 * m),
            &B::lit(1, 1),
        ),
        // v²·x vs 1
        Alg::Rsq => cmp_scaled(
            &sv.mul(&sv).mul(&sx),
            &uv.exp.add(&uv.exp).add(&ux.exp).subi(3 * m),
            &B::lit(1, 1),
        ),
        // v² vs x: sv²·2^(2ev − ex − m) vs sx
        Alg::Sqrt => cmp_scaled(
            &sv.mul(&sv),
            &uv.exp.add(&uv.exp).sub(&ux.exp).subi(m),
            &ux.sig,
        ),
    }
}

fn positive_finite<B: Bv>(f: Fmt, x: &B) -> B {
    fp::sign(f, x)
        .not()
        .band(&fp::is_zero(f, x).not())
        .band(&x.ult(&lit(f, f.inf())))
}

/// `r` is one of the two floats either side of the exact value (the exact value
/// itself when it is representable; +∞ above the largest finite).
fn faithful<B: Bv>(f: Fmt, k: Alg, x: &B, r: &B) -> B {
    let inf = lit::<B>(f, f.inf());
    let in_range = r.ugt(&B::zero(f.w())).band(&r.ule(&inf));
    let pred = r.subi(1);
    let succ = r.addi(1);
    let (below_pred, _) = alg_side(f, k, &pred, x);
    let (_, above_succ) = alg_side(f, k, &succ, x);
    let lo = pred.is_zero().bor(&below_pred);
    let hi = r.uge(&lit(f, f.max_finite())).bor(&above_succ);
    in_range.band(&lo).band(&hi)
}

/// 2^t as the float bounds of a value in [2^t, 2^t] (lower, upper): exact when
/// representable, [max finite, +∞] above, [0, smallest denormal] below.
fn pow2_bounds<B: Bv>(f: Fmt, t: &B) -> (B, B) {
    let tw = t.width();
    let emin = f.emin();
    let lo_lim = emin - f.m as i64;
    let k = |v: i64| B::lit(tw, (v as u128) & crate::bv::mask(tw));
    let over = t.sgt(&k(f.emax()));
    let under = t.slt(&k(lo_lim));
    let normal = t.sge(&k(emin));
    let n_bits = t.add(&k(f.bias())).resize(f.w()).shli(f.m);
    let d_bits = B::lit(f.w(), 1).shl(&t.sub(&k(lo_lim)).resize(f.w()));
    let exact = B::ite(&normal, &n_bits, &d_bits);
    let lo = B::ite(
        &over,
        &lit(f, f.max_finite()),
        &B::ite(&under, &B::zero(f.w()), &exact),
    );
    let hi = B::ite(
        &over,
        &lit(f, f.inf()),
        &B::ite(&under, &B::lit(f.w(), 1), &exact),
    );
    (lo, hi)
}

fn exp2_axiom<B: Bv>(f: Fmt, x: &B, r: &B) -> B {
    let c = Ctl::<B>::ieee();
    let t = fp::to_int(f, x, 32, true, &c).sext(34);
    let is_int = fp::from_int(f, &fp::to_int(f, x, 32, true, &c), true, &c).eq(x);
    let neg = fp::sign(f, x);
    let one = B::lit(34, 1);
    let lo_t = B::ite(&is_int, &t, &B::ite(&neg, &t.sub(&one), &t));
    let hi_t = B::ite(&is_int, &t, &B::ite(&neg, &t, &t.add(&one)));
    let (lo, _) = pow2_bounds(f, &lo_t);
    let (_, hi) = pow2_bounds(f, &hi_t);
    fp::sign(f, r).not().band(&r.uge(&lo)).band(&r.ule(&hi))
}

fn log2_axiom<B: Bv>(f: Fmt, x: &B, r: &B) -> B {
    let c = Ctl::<B>::ieee();
    let u = fp::unpack(f, x);
    let k = u.exp.sext(32);
    let lo = fp::from_int(f, &k, true, &c);
    let hi = fp::from_int(f, &k.addi(1), true, &c);
    let (lt_lo, _, un) = fp::compare(f, r, &lo, &c);
    let (lt_hi, eq_hi, _) = fp::compare(f, r, &hi, &c);
    let inside = un.not().band(&lt_lo.not()).band(&lt_hi.bor(&eq_hi));
    let pow2 = u.sig.eq(&B::lit(f.m + 1, 1u128 << f.m));
    let exact = B::ite(&k.is_zero(), &B::zero(f.w()), &lo);
    B::ite(&pow2, &r.eq(&exact), &inside)
}

fn unit_axiom<B: Bv>(f: Fmt, r: &B) -> B {
    let c = Ctl::<B>::ieee();
    let a = fp::abs(f, r);
    let (lt, eq, un) = fp::compare(f, &a, &one(f), &c);
    un.not().band(&lt.bor(&eq))
}

/// What is known about uninterpreted function `name` at argument `x` with value
/// `r`: labelled 1-bit terms, each true for every value the hardware gives.
///
/// - rcp, rsq, sqrt (f32 and f16): `r` is a faithful rounding of the exact value
///   (one of the two floats either side, the exact value when representable). The
///   guide's bounds are 1 ULP (f32) and 0.51 ULP (f16); a hardware sweep (TuxBox
///   #469, RX 6700 XT) found every rcp/rsq/sqrt/log/exp word to be faithful. For
///   `rcp_f32` the argument is the mantissa in [1, 2) (see the module docs).
/// - exp2: `2^floor(x) ≤ r ≤ 2^ceil(x)` (both representable or clamped), so
///   `r = 2^n` exactly for an integer `n` in range. Faithful rounding implies it.
/// - log2: for `x` in [2^k, 2^(k+1)), `k ≤ r ≤ k + 1`; `r = k` exactly for `x = 2^k`.
/// - sin, cos: `|r| ≤ 1`.
///
/// Each axiom is guarded by the argument domain the semantics calls the function on.
pub fn axioms<B: Bv>(name: &str, x: &B, r: &B) -> Vec<(&'static str, B)> {
    let Some(f) = fmt_of(name) else {
        return Vec::new();
    };
    let pos = positive_finite(f, x);
    let finite = fp::abs(f, x).ult(&lit(f, f.inf()));
    let imp = |g: &B, p: B| g.not().bor(&p);
    use N::*;
    match name {
        n if n == RCP_F32 => {
            let in_mant = x.extract(31, 23).eqi(0x7f);
            vec![(
                "rcp_f32 faithful on [1,2)",
                imp(&in_mant, faithful(f, Alg::Rcp, x, r)),
            )]
        }
        n if n == RCP_F16 => vec![("rcp_f16 faithful", imp(&pos, faithful(f, Alg::Rcp, x, r)))],
        n if n == RSQ_F32 || n == RSQ_F16 => {
            vec![("rsq faithful", imp(&pos, faithful(f, Alg::Rsq, x, r)))]
        }
        n if n == SQRT_F32 || n == SQRT_F16 => {
            vec![("sqrt faithful", imp(&pos, faithful(f, Alg::Sqrt, x, r)))]
        }
        n if n == EXP_F32 || n == EXP_F16 => {
            vec![("exp2 binade bracket", imp(&finite, exp2_axiom(f, x, r)))]
        }
        n if n == LOG_F32 || n == LOG_F16 => {
            vec![("log2 binade bracket", imp(&pos, log2_axiom(f, x, r)))]
        }
        _ => vec![("sin/cos in [-1,1]", imp(&finite, unit_axiom(f, r)))],
    }
}

/// `(assert ...)` lines instantiating [`axioms`] for every transcendental
/// application inside `roots` (QF_UFBV; pair with [`crate::smt`]'s declarations).
pub fn axioms_text(roots: &[&S]) -> String {
    let mut seen = std::collections::HashSet::new();
    let mut apps = Vec::new();
    let mut stack: Vec<S> = roots.iter().map(|s| (*s).clone()).collect();
    while let Some(t) = stack.pop() {
        if !seen.insert(t.clone()) {
            continue;
        }
        match t.node() {
            Node::Var(_) | Node::Lit(_) => {}
            Node::Bin(_, a, b) | Node::Cmp(_, a, b) | Node::Concat(a, b) => {
                stack.push(a.clone());
                stack.push(b.clone());
            }
            Node::Not(a) | Node::Extract(_, _, a) => stack.push(a.clone()),
            Node::Ite(c, a, b) => {
                stack.extend([c.clone(), a.clone(), b.clone()]);
            }
            Node::Uf(n, args) => {
                stack.extend(args.iter().cloned());
                if fmt_of(n).is_some() {
                    apps.push((*n, args[0].clone(), t.clone()));
                }
            }
        }
    }
    let mut out = String::new();
    for (n, x, r) in apps {
        for (label, a) in axioms(n, &x, &r) {
            out.push_str(&format!(
                "; {label}\n(assert (= {} #b1))\n",
                crate::smt::expr(&a)
            ));
        }
    }
    out
}

/// Every axiom of every transcendental, once, with a quantified argument (UFBV).
pub fn axioms_forall_text() -> String {
    use N::*;
    let mut out = String::new();
    for n in [
        RCP_F32, RSQ_F32, SQRT_F32, EXP_F32, LOG_F32, SIN_F32, COS_F32, RCP_F16, RSQ_F16, SQRT_F16,
        EXP_F16, LOG_F16, SIN_F16, COS_F16,
    ] {
        let f = fmt_of(n).unwrap();
        let x = S::var("x", f.w());
        let r = S::uf(n, std::slice::from_ref(&x), f.w());
        for (label, a) in axioms(n, &x, &r) {
            out.push_str(&format!(
                "; {label}\n(assert (forall ((x {})) (= {} #b1)))\n",
                crate::smt::sort(f.w()),
                crate::smt::expr(&a)
            ));
        }
    }
    out
}
