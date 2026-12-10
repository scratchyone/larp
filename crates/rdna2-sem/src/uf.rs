//! Uninterpreted operations and the concrete stand-ins the [`crate::bv::C`] reading
//! uses for them.
//!
//! An operation is uninterpreted when RDNA2 does not define its bits: the
//! transcendental approximations (`v_rcp_f32`, `v_rsq_f32`, `v_sqrt_f32`,
//! `v_exp_f32`, `v_log_f32`, `v_sin_f32`, `v_cos_f32` and their f16 forms; the guide
//! gives an error bound, not a function) and every read of memory, an image or the
//! interpolator. Their special cases (NaN, ±0, ±∞, negative inputs, denormal
//! flushing) are *not* uninterpreted: the semantics handles them around the call
//! (see `ops::trans`), so a solver knows them.
//!
//! The concrete stand-in here is the correctly rounded value (computed in f64),
//! which RDNA2 is not bound to give; tests compare such results by the documented
//! error bound, never bit for bit.

use crate::bv::C;

/// Names of the uninterpreted operations. One name, one signature.
pub mod name {
    pub const RCP_F32: &str = "rcp_f32";
    pub const RSQ_F32: &str = "rsq_f32";
    pub const SQRT_F32: &str = "sqrt_f32";
    pub const EXP_F32: &str = "exp2_f32";
    pub const LOG_F32: &str = "log2_f32";
    pub const SIN_F32: &str = "sin_f32";
    pub const COS_F32: &str = "cos_f32";
    pub const RCP_F16: &str = "rcp_f16";
    pub const RSQ_F16: &str = "rsq_f16";
    pub const SQRT_F16: &str = "sqrt_f16";
    pub const EXP_F16: &str = "exp2_f16";
    pub const LOG_F16: &str = "log2_f16";
    pub const SIN_F16: &str = "sin_f16";
    pub const COS_F16: &str = "cos_f16";
}

fn f32_of(c: &C) -> f64 {
    f32::from_bits(c.v as u32) as f64
}

/// The value of an f16 (exact in f64).
pub fn f16_of(c: &C) -> f64 {
    let b = c.v as u32 & 0xffff;
    let s = if b & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (b >> 10) & 0x1f;
    let m = (b & 0x3ff) as f64;
    s * match e {
        0 => m * 2f64.powi(-24),
        31 => {
            if m == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => (1024.0 + m) * 2f64.powi(e as i32 - 25),
    }
}

/// The default concrete model: correctly rounded results of the finite, in-domain
/// cases (the caller has handled the special cases), and a fixed hash for anything
/// unknown (memory and the like), so equal arguments give equal results.
///
/// The transcendentals are computed in f64 and rounded once to the result format
/// (f64 → f32 or f64 → f16, to nearest even); `ops::trans` says what each one's
/// argument is. The angle of sin/cos is in turns and is reduced exactly (the f64
/// difference `x − round(x)` of a narrower float is exact) before the f64 call.
pub fn reference(name: &str, args: &[C], w: u32) -> C {
    use name::*;
    let f32r = |x: f64| C::new(32, (x as f32).to_bits() as u128);
    let f16r = |x: f64| {
        let c = crate::fp::Ctl::<C>::ieee();
        crate::fp::convert(crate::fp::F64, crate::fp::F16, &C::u64(x.to_bits()), &c)
    };
    let turns = |x: f64| std::f64::consts::TAU * (x - x.round());
    match name {
        n if n == RCP_F32 => f32r(1.0 / f32_of(&args[0])),
        n if n == RSQ_F32 => f32r(1.0 / f32_of(&args[0]).sqrt()),
        n if n == SQRT_F32 => f32r(f32_of(&args[0]).sqrt()),
        n if n == EXP_F32 => f32r(f32_of(&args[0]).exp2()),
        n if n == LOG_F32 => f32r(f32_of(&args[0]).log2()),
        n if n == SIN_F32 => f32r(turns(f32_of(&args[0])).sin()),
        n if n == COS_F32 => f32r(turns(f32_of(&args[0])).cos()),
        n if n == RCP_F16 => f16r(1.0 / f16_of(&args[0])),
        n if n == RSQ_F16 => f16r(1.0 / f16_of(&args[0]).sqrt()),
        n if n == SQRT_F16 => f16r(f16_of(&args[0]).sqrt()),
        n if n == EXP_F16 => f16r(f16_of(&args[0]).exp2()),
        n if n == LOG_F16 => f16r(f16_of(&args[0]).log2()),
        n if n == SIN_F16 => f16r(turns(f16_of(&args[0])).sin()),
        n if n == COS_F16 => f16r(turns(f16_of(&args[0])).cos()),
        _ => {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for b in name.bytes() {
                h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
            }
            for a in args {
                h = (h ^ a.v as u64 ^ (a.v >> 64) as u64 ^ a.w as u64).wrapping_mul(0x100_0000_01b3);
                h ^= h >> 29;
            }
            let v = (h as u128) | ((h.rotate_left(17) as u128) << 64);
            C::new(w, v)
        }
    }
}
