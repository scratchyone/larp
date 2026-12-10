// SPDX-License-Identifier: GPL-3.0-or-later
//! Proves: when both operands are at least FLT_MIN in magnitude (or NaN/Inf),
//! v_mul_legacy_f32 == v_mul_f32, under every MODE.
use rdna2_sem::bv::{Bv, S};
use rdna2_sem::ops::{self, LaneIn};
use rdna2_sem::prove::equiv;
fn main() {
    let (m, a, b) = (S::var("mode", 32), S::var("a", 32), S::var("b", 32));
    let l = (ops::find("v_mul_legacy_f32").unwrap().s)(&LaneIn {
        mode: m.clone(),
        src: vec![a.clone(), b.clone()],
    })
    .d
    .unwrap();
    let r = (ops::find("v_mul_f32").unwrap().s)(&LaneIn {
        mode: m.clone(),
        src: vec![a.clone(), b.clone()],
    })
    .d
    .unwrap();
    let big = |x: &S| x.andi(0x7fff_ffff).uge(&S::lit(32, 0x0080_0000));
    println!(
        "all MODE, |a|,|b| >= FLT_MIN (bits): {:?}",
        equiv(&l, &r, &[big(&a), big(&b)])
    );
    println!(
        "all MODE, unconstrained: {:?}",
        equiv(&l, &r, &[]).clone() == rdna2_sem::prove::Verdict::Proven
    );
}
