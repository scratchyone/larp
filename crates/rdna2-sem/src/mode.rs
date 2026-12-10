// SPDX-License-Identifier: GPL-3.0-or-later
//! The MODE register (RDNA2 guide, section 3.5) and the float controls it gives.

use crate::bv::Bv;
use crate::fp::{Ctl, F16, F32, F64, Fmt, Policy};

/// MODE bit positions.
pub mod bits {
    /// [1:0] f32 round mode.
    pub const ROUND32: u32 = 0;
    /// [3:2] f16 and f64 round mode.
    pub const ROUND16: u32 = 2;
    /// [5:4] f32 denormals: bit 4 keeps inputs, bit 5 keeps outputs.
    pub const DENORM32: u32 = 4;
    /// [7:6] f16 and f64 denormals, as above.
    pub const DENORM16: u32 = 6;
    pub const DX10_CLAMP: u32 = 8;
    pub const IEEE: u32 = 9;
    /// f16 results that overflow clamp to the largest finite value.
    pub const FP16_OVFL: u32 = 23;
}

/// The MODE value a program starts with, from its FLOAT_MODE byte (MODE[7:0]) and
/// the DX10_CLAMP / IEEE_MODE bits of its program resource word.
pub fn initial(float_mode: u8, dx10_clamp: bool, ieee: bool) -> u32 {
    float_mode as u32 | (dx10_clamp as u32) << bits::DX10_CLAMP | (ieee as u32) << bits::IEEE
}

/// The float controls MODE gives an operation on format `f`.
pub fn ctl<B: Bv>(mode: &B, f: Fmt, policy: Policy) -> Ctl<B> {
    assert_eq!(mode.width(), 32);
    let (r, d) = if f == F32 {
        (bits::ROUND32, bits::DENORM32)
    } else {
        assert!(f == F16 || f == F64);
        (bits::ROUND16, bits::DENORM16)
    };
    Ctl {
        round: mode.extract(r + 1, r),
        den_in: mode.bit(d),
        den_out: mode.bit(d + 1),
        ieee: mode.bit(bits::IEEE),
        dx10_clamp: mode.bit(bits::DX10_CLAMP),
        policy,
    }
}

pub fn ctl32<B: Bv>(mode: &B) -> Ctl<B> {
    ctl(mode, F32, Policy::RDNA2)
}
pub fn ctl16<B: Bv>(mode: &B) -> Ctl<B> {
    ctl(mode, F16, Policy::RDNA2)
}
pub fn ctl64<B: Bv>(mode: &B) -> Ctl<B> {
    ctl(mode, F64, Policy::RDNA2)
}
