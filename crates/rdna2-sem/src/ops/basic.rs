//! A first handful of opcodes, one per shape, as the pattern for the family modules.

use super::{LaneIn, LaneOut, Op, Ty};
use crate::bv::Bv;
use crate::fp::{self, F32};
use crate::mode::ctl32;
use crate::op;

pub fn v_add_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(fp::add(F32, &i.src[0], &i.src[1], &ctl32(&i.mode)))
}

pub fn v_sub_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(fp::sub(F32, &i.src[0], &i.src[1], &ctl32(&i.mode)))
}

pub fn v_subrev_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(fp::sub(F32, &i.src[1], &i.src[0], &ctl32(&i.mode)))
}

pub fn v_mul_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(fp::mul(F32, &i.src[0], &i.src[1], &ctl32(&i.mode)))
}

/// DX9 rule: 0 × anything (∞ and NaN included) is +0. Zero is tested after input
/// denormal flushing, so a flushed denormal counts as zero.
pub fn v_mul_legacy_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let c = ctl32(&i.mode);
    let a = fp::flush_in(F32, &i.src[0], &c.den_in);
    let b = fp::flush_in(F32, &i.src[1], &c.den_in);
    let z = fp::is_zero(F32, &a).bor(&fp::is_zero(F32, &b));
    LaneOut::d(B::ite(&z, &B::zero(32), &fp::mul(F32, &a, &b, &c)))
}

pub fn v_fma_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(fp::fma(F32, &i.src[0], &i.src[1], &i.src[2], &ctl32(&i.mode)))
}

pub fn v_add_nc_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].add(&i.src[1]))
}

/// D = VCC lane bit ? S1 : S0.
pub fn v_cndmask_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(B::ite(&i.src[2], &i.src[1], &i.src[0]))
}

/// Ordered less-than.
pub fn v_cmp_lt_f32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (lt, _, _) = fp::compare(F32, &i.src[0], &i.src[1], &ctl32(&i.mode));
    LaneOut::bit(lt)
}

pub fn ops() -> Vec<Op> {
    let cmp = Op {
        name: "v_cmp_lt_f32",
        src: &[Ty::F32, Ty::F32],
        dst: None,
        sd: true,
        def: super::Def::Exact,
        float_mods: true,
        c: v_cmp_lt_f32,
        s: v_cmp_lt_f32,
    };
    vec![
        op!("v_add_f32", v_add_f32, [F32, F32] -> F32),
        op!("v_sub_f32", v_sub_f32, [F32, F32] -> F32),
        op!("v_subrev_f32", v_subrev_f32, [F32, F32] -> F32),
        op!("v_mul_f32", v_mul_f32, [F32, F32] -> F32),
        op!("v_mul_legacy_f32", v_mul_legacy_f32, [F32, F32] -> F32),
        op!("v_fma_f32", v_fma_f32, [F32, F32, F32] -> F32),
        Op { float_mods: false, ..op!("v_add_nc_u32", v_add_nc_u32, [B32, B32] -> B32) },
        Op { float_mods: false, ..op!("v_cndmask_b32", v_cndmask_b32, [B32, B32, Bit] -> B32) },
        cmp,
    ]
}
