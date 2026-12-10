// SPDX-License-Identifier: GPL-3.0-or-later
//! The symbolic reading, evaluated, equals the concrete reading: every lane op, on
//! random and edge inputs under random MODE values.

use rdna2_sem::bv::{C, S};
use rdna2_sem::ops::{self, LaneIn};
use std::collections::HashMap;

#[test]
fn symbolic_equals_concrete() {
    let mut x: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for op in ops::all() {
        rdna2_sem::bv::reset_terms();
        let mode = S::var("mode", 32);
        let src: Vec<S> = op
            .src
            .iter()
            .enumerate()
            .map(|(i, t)| S::var(&format!("s{i}"), t.width()))
            .collect();
        let sym = (op.s)(&LaneIn { mode, src });
        for _ in 0..3000 {
            let m = C::u32(next() as u32 & 0x3ff);
            let vals: Vec<C> = op
                .src
                .iter()
                .map(|t| {
                    let r = next();
                    let v = match r % 4 {
                        0 => r >> 2 & 0x807f_ffff,
                        1 => (r >> 2) | 0x7f80_0000,
                        _ => r >> 2,
                    };
                    C::new(t.width(), v as u128)
                })
                .collect();
            let conc = (op.c)(&LaneIn {
                mode: m,
                src: vals.clone(),
            });
            let mut env = HashMap::new();
            env.insert("mode".to_string(), m);
            for (i, v) in vals.iter().enumerate() {
                env.insert(format!("s{i}"), *v);
            }
            if let (Some(s), Some(c)) = (&sym.d, &conc.d) {
                assert_eq!(
                    rdna2_sem::smt::eval(s, &env),
                    *c,
                    "{} d {:?} {:?}",
                    op.name,
                    m,
                    vals
                );
            }
            if let (Some(s), Some(c)) = (&sym.sd, &conc.sd) {
                assert_eq!(rdna2_sem::smt::eval(s, &env), *c, "{} sd", op.name);
            }
        }
    }
}
