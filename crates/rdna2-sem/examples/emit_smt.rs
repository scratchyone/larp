// SPDX-License-Identifier: GPL-3.0-or-later
//! emit_smt <out.smt2>: every lane op's SMT-LIB2 definition.
fn main() {
    let out = std::env::args().nth(1).expect("emit_smt <out.smt2>");
    std::fs::write(&out, rdna2_sem::smt::lane_ops_text()).unwrap();
}
