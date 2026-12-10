//! A first handful of opcodes, one per shape, as the pattern for the family modules.
//! The float ones moved to `farith`.

use super::{LaneIn, LaneOut, Op};
use crate::bv::Bv;
use crate::op;

pub fn v_add_nc_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].add(&i.src[1]))
}

/// D = VCC lane bit ? S1 : S0.
pub fn v_cndmask_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(B::ite(&i.src[2], &i.src[1], &i.src[0]))
}

pub fn ops() -> Vec<Op> {
    vec![
        Op {
            float_mods: false,
            ..op!("v_add_nc_u32", v_add_nc_u32, [B32, B32] -> B32)
        },
        Op {
            float_mods: false,
            ..op!("v_cndmask_b32", v_cndmask_b32, [B32, B32, Bit] -> B32)
        },
    ]
}
