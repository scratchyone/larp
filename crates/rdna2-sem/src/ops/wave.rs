// SPDX-License-Identifier: GPL-3.0-or-later
//! The per-lane compares of the `v_cmpx_*` opcodes whose `v_cmp_*` form no family
//! registers (the corpus uses only their exec-writing form). Every other `v_cmpx_*`
//! reuses its family's `v_cmp_*` lane function ([`crate::wave::find_op`]); the EXEC
//! write is `crate::valu`'s.

use super::{Def, LaneIn, LaneOut, Op, Ty};
use crate::bv::Bv;
use crate::fp::{self, F16};
use crate::mode::ctl16;

/// Ordered ≥ on f16 (inputs flushed by MODE, like every float compare).
pub fn v_cmpx_ge_f16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (lt, _, un) = fp::compare(F16, &i.src[0], &i.src[1], &ctl16(&i.mode));
    LaneOut::bit(lt.bor(&un).not())
}

pub fn v_cmpx_lt_u64<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::bit(i.src[0].ult(&i.src[1]))
}

pub fn v_cmpx_ne_u16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::bit(i.src[0].ne(&i.src[1]))
}

fn cmp(
    name: &'static str,
    src: &'static [Ty],
    float: bool,
    c: super::LaneFn<crate::bv::C>,
    s: super::LaneFn<crate::bv::S>,
) -> Op {
    Op {
        name,
        src,
        dst: None,
        sd: true,
        def: Def::Exact,
        float_mods: float,
        c,
        s,
    }
}

pub fn ops() -> Vec<Op> {
    vec![
        cmp(
            "v_cmpx_ge_f16",
            &[Ty::F16, Ty::F16],
            true,
            v_cmpx_ge_f16,
            v_cmpx_ge_f16,
        ),
        cmp(
            "v_cmpx_lt_u64",
            &[Ty::B64, Ty::B64],
            false,
            v_cmpx_lt_u64,
            v_cmpx_lt_u64,
        ),
        cmp(
            "v_cmpx_ne_u16",
            &[Ty::B16, Ty::B16],
            false,
            v_cmpx_ne_u16,
            v_cmpx_ne_u16,
        ),
    ]
}
