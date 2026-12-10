// SPDX-License-Identifier: GPL-3.0-or-later
//! Float arithmetic, min/max/med3 against measured RDNA2 results.
//!
//! The test reads the file named by `RDNA2_SEM_HW_FARITH` (skipped when unset).
//! That file holds input/result rows taken from the expectation tables of
//! AnyPS5's execution tests (github.com/boykopovar/AnyPS5, GPL-2.0-only, so the
//! rows are kept out of this repository like those of `hw_wave.rs`;
//! `core/libs/prx/libSceAgcDriver/tests/execution/`: F32ArithmeticNan, F16ArithmeticNan, F64ArithmeticNan, F32MinMaxNan,
//! F16MinMaxNan, VopcCompareTable, VCmpF32DenormalModes, VCmpF32Denormals,
//! VCmpF16DenormalModes, F32SeparateRounding, F64AddMulDirectedRounding,
//! F64AddMulDenormalModes, F32FmaFlushedInvalidProduct, F16FmaDenormalModes,
//! Float16FmaRounding, F32FmaDenormalMode1), which that project records as measured
//! on RDNA2 (gfx1031-gfx1036), and the gfx10.1 mad rows (F32MadDenormalModes,
//! FmaLegacy, MacLegacy) it records as measured on gfx1010 (RX 5700 XT).
//! Each line: `source row op MODE src... = result` or `source grid op MODE
//! v0,..,v15 = mask` (all pairs of 16 values), hex. MODE is the 32-bit MODE value
//! the test's float mode gives. Ops starting with `@` are not registered opcodes
//! (gfx103x `v_fma_legacy_f32`, f16 min3/max3) and go to the module functions.

use rdna2_sem::bv::C;
use rdna2_sem::fp::{F16, F32};
use rdna2_sem::mode::{ctl16, ctl32};
use rdna2_sem::ops::{self, LaneIn, farith};
use std::collections::BTreeMap;

fn eval(op: &str, mode: u32, src: &[u128]) -> u128 {
    let m = C::u32(mode);
    match op {
        "@fma_legacy_f32" => {
            let s: Vec<C> = src.iter().map(|&x| C::new(32, x)).collect();
            farith::mad_legacy(farith::LegacyMad::Fused, &s[0], &s[1], &s[2], &ctl32(&m)).v
        }
        "@v_min3_f16" | "@v_max3_f16" => {
            let s: Vec<C> = src.iter().map(|&x| C::new(16, x)).collect();
            let c = ctl16(&m);
            if op == "@v_min3_f16" {
                farith::min3(F16, &s[0], &s[1], &s[2], &c).v
            } else {
                farith::max3(F16, &s[0], &s[1], &s[2], &c).v
            }
        }
        _ if op.starts_with("@cmp_") => {
            let (p, f) = op[5..].split_once('_').unwrap();
            let p = match p {
                "nlg" => farith::Pred::Nlg,
                "ge" => farith::Pred::Ge,
                "lg" => farith::Pred::Lg,
                "nge" => farith::Pred::Nge,
                "ngt" => farith::Pred::Ngt,
                "nle" => farith::Pred::Nle,
                _ => panic!("{op}"),
            };
            if f == "f16" {
                farith::cmp(F16, p, &C::new(16, src[0]), &C::new(16, src[1]), &ctl16(&m)).v
            } else {
                farith::cmp(F32, p, &C::new(32, src[0]), &C::new(32, src[1]), &ctl32(&m)).v
            }
        }
        _ => {
            let o = ops::find(op).unwrap_or_else(|| panic!("no op {op}"));
            let s: Vec<C> = o
                .src
                .iter()
                .zip(src)
                .map(|(t, &x)| C::new(t.width(), x))
                .collect();
            let r = (o.c)(&LaneIn { mode: m, src: s });
            r.d.or(r.sd).unwrap().v
        }
    }
}

#[test]
fn anyps5_measured_rows() {
    let Ok(path) = std::env::var("RDNA2_SEM_HW_FARITH") else {
        eprintln!("RDNA2_SEM_HW_FARITH unset: skipped");
        return;
    };
    let text = std::fs::read_to_string(path).unwrap();
    let mut bad: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut n = 0;
    for line in text.lines().filter(|l| !l.is_empty()) {
        let (lhs, want) = line.split_once(" = ").unwrap();
        let mut it = lhs.split(' ');
        let (src, kind, op) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
        let mode = u32::from_str_radix(it.next().unwrap(), 16).unwrap();
        let hex = |x: &str| u128::from_str_radix(x, 16).unwrap();
        // `row`: one input tuple and its result. `grid`: 16 values and a 256-bit mask
        // (hex, most significant first) whose bit i*16+j is op(values[i], values[j]).
        let cases: Vec<(Vec<u128>, u128)> = if kind == "row" {
            vec![(it.map(hex).collect(), hex(want))]
        } else {
            let vals: Vec<u128> = it.next().unwrap().split(',').map(hex).collect();
            let digits: Vec<u8> = want
                .bytes()
                .rev()
                .map(|b| (b as char).to_digit(16).unwrap() as u8)
                .collect();
            (0..256)
                .map(|p| {
                    (
                        vec![vals[p / 16], vals[p % 16]],
                        (digits[p / 4] >> (p % 4) & 1) as u128,
                    )
                })
                .collect()
        };
        for (args, want) in cases {
            let got = eval(op, mode, &args);
            n += 1;
            if got != want {
                bad.entry(format!("{src} {op} mode {mode:#x}"))
                    .or_default()
                    .push(format!("{args:x?} got {got:#x} want {want:#x}"));
            }
        }
    }
    let total: usize = bad.values().map(|v| v.len()).sum();
    for (k, v) in &bad {
        eprintln!(
            "{k}: {} bad, e.g. {}",
            v.len(),
            v[..v.len().min(3)].join("; ")
        );
    }
    assert_eq!(total, 0, "{total} of {n} measured rows differ");
}
