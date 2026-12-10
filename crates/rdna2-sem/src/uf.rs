// SPDX-License-Identifier: GPL-3.0-or-later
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

/// The default concrete model: correctly rounded results of the finite, in-domain
/// cases (the caller has handled the special cases), and a fixed hash for anything
/// unknown (memory and the like), so equal arguments give equal results.
pub fn reference(name: &str, args: &[C], w: u32) -> C {
    use name::*;
    let f32r = |x: f64| C::new(32, (x as f32).to_bits() as u128);
    match name {
        n if n == RCP_F32 => f32r(1.0 / f32_of(&args[0])),
        n if n == RSQ_F32 => f32r(1.0 / f32_of(&args[0]).sqrt()),
        n if n == SQRT_F32 => f32r(f32_of(&args[0]).sqrt()),
        n if n == EXP_F32 => f32r(f32_of(&args[0]).exp2()),
        n if n == LOG_F32 => f32r(f32_of(&args[0]).log2()),
        // v_sin/v_cos take the angle in turns (x × 2π radians).
        n if n == SIN_F32 => f32r((f32_of(&args[0]) * std::f64::consts::TAU).sin()),
        n if n == COS_F32 => f32r((f32_of(&args[0]) * std::f64::consts::TAU).cos()),
        _ => {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for b in name.bytes() {
                h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
            }
            for a in args {
                h = (h ^ a.v as u64 ^ (a.v >> 64) as u64 ^ a.w as u64)
                    .wrapping_mul(0x100_0000_01b3);
                h ^= h >> 29;
            }
            let v = (h as u128) | ((h.rotate_left(17) as u128) << 64);
            C::new(w, v)
        }
    }
}
