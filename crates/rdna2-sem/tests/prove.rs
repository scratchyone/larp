// SPDX-License-Identifier: GPL-3.0-or-later
//! End-to-end proofs through the external solver (skipped without one).

use rdna2_sem::bv::S;
use rdna2_sem::ops::{self, LaneIn};
use rdna2_sem::prove::{Verdict, equiv};

fn solver_ok() -> bool {
    let s = std::env::var("RDNA2_SEM_SOLVER").unwrap_or_else(|_| "bitwuzla".into());
    let p = s.split_whitespace().next().unwrap().to_string();
    std::process::Command::new(p)
        .arg("--version")
        .output()
        .is_ok()
}

fn lane(name: &str, mode: &S, src: Vec<S>) -> S {
    (ops::find(name).unwrap().s)(&LaneIn {
        mode: mode.clone(),
        src,
    })
    .d
    .unwrap()
}

#[test]
fn sub_is_subrev_swapped() {
    if !solver_ok() {
        eprintln!("no solver: skipped");
        return;
    }
    let (m, a, b) = (S::var("mode", 32), S::var("a", 32), S::var("b", 32));
    let l = lane("v_sub_f32", &m, vec![a.clone(), b.clone()]);
    let r = lane("v_subrev_f32", &m, vec![b, a]);
    assert_eq!(equiv(&l, &r, &[]), Verdict::Proven);
}

#[test]
fn mul_legacy_differs_from_mul_on_zero_times_inf() {
    if !solver_ok() {
        return;
    }
    let (m, a, b) = (S::var("mode", 32), S::var("a", 32), S::var("b", 32));
    let l = lane("v_mul_legacy_f32", &m, vec![a.clone(), b.clone()]);
    let r = lane("v_mul_f32", &m, vec![a, b]);
    assert!(matches!(equiv(&l, &r, &[]), Verdict::Differs(_)));
}
