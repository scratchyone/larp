// SPDX-License-Identifier: GPL-3.0-or-later
//! The bit-vector float core against an independent soft-float (rustc_apfloat), in
//! plain IEEE 754 settings (denormals kept, NaN results compared as "a NaN").
//! The default runs edge grids and random inputs; the `#[ignore]`d ones are
//! exhaustive (run them on a big box: `cargo test --release -- --ignored`).

use rdna2_sem::bv::C;
use rdna2_sem::fp::{self, Ctl, F16, F32, F64, Fmt};
use rustc_apfloat::ieee::{Double, Half, Single};
use rustc_apfloat::{Float, FloatConvert, Round};

const MODES: [(u128, Round); 4] = [
    (fp::rm::RNE, Round::NearestTiesToEven),
    (fp::rm::RTP, Round::TowardPositive),
    (fp::rm::RTN, Round::TowardNegative),
    (fp::rm::RTZ, Round::TowardZero),
];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Values that hit the corners often: specials, denormals, near-ties.
    fn f(&mut self, f: Fmt) -> u128 {
        let r = self.next();
        let w = f.w();
        let bits = (r as u128) & rdna2_sem::bv::mask(w);
        match r >> 60 {
            0 => bits & (f.sign_bit() | f.man_mask()), // denormal or zero
            1 => (bits & f.sign_bit()) | f.exp_mask() | (bits & f.man_mask() & 3), // inf / nan
            2 => (bits & !f.man_mask()) | (bits & 0xF), // short mantissa
            3 => (bits & !f.man_mask()) | (f.man_mask() - (bits & 0xF)), // long mantissa
            4 => (bits & (f.sign_bit() | f.man_mask())) | (1u128 << f.m) * (bits >> 40 & 3), // near emin
            5 => {
                (bits & (f.sign_bit() | f.man_mask()))
                    | (((1u128 << f.e) - 2 - (bits >> 40 & 3)) << f.m)
            } // near emax
            _ => bits,
        }
    }
}

fn is_nan(f: Fmt, x: u128) -> bool {
    x & f.exp_mask() == f.exp_mask() && x & f.man_mask() != 0
}

fn same(f: Fmt, ours: u128, theirs: u128) -> bool {
    ours == theirs || (is_nan(f, ours) && is_nan(f, theirs))
}

fn ctl(r: u128) -> Ctl<C> {
    Ctl::<C>::ieee().with_round(r)
}

macro_rules! check2 {
    ($fmt:expr, $ty:ty, $a:expr, $b:expr, $ours:path, $theirs:ident) => {{
        let (a, b) = ($a, $b);
        for (r, rr) in MODES {
            let o = $ours($fmt, &C::new($fmt.w(), a), &C::new($fmt.w(), b), &ctl(r)).v;
            let t = <$ty>::from_bits(a)
                .$theirs(<$ty>::from_bits(b), rr)
                .value
                .to_bits();
            assert!(
                same($fmt, o, t),
                "{} {:#x} {:#x} rm {}: ours {:#x} theirs {:#x}",
                stringify!($ours),
                a,
                b,
                r,
                o,
                t
            );
        }
    }};
}

fn run2(f: Fmt, n: usize, seed: u64, mut each: impl FnMut(u128, u128)) {
    let mut g = Rng(seed);
    for _ in 0..n {
        let (a, b) = (g.f(f), g.f(f));
        each(a, b);
    }
}

#[test]
fn f32_add_mul_random() {
    run2(F32, 200_000, 1, |a, b| {
        check2!(F32, Single, a, b, fp::add, add_r);
        check2!(F32, Single, a, b, fp::mul, mul_r);
        check2!(F32, Single, a, b, fp::sub, sub_r);
    });
}

#[test]
fn f16_add_mul_random() {
    run2(F16, 200_000, 2, |a, b| {
        check2!(F16, Half, a, b, fp::add, add_r);
        check2!(F16, Half, a, b, fp::mul, mul_r);
    });
}

#[test]
fn f64_add_mul_random() {
    run2(F64, 100_000, 3, |a, b| {
        check2!(F64, Double, a, b, fp::add, add_r);
        check2!(F64, Double, a, b, fp::mul, mul_r);
    });
}

fn fma_check(f: Fmt, a: u128, b: u128, c: u128) {
    for (r, rr) in MODES {
        let o = fp::fma(
            f,
            &C::new(f.w(), a),
            &C::new(f.w(), b),
            &C::new(f.w(), c),
            &ctl(r),
        )
        .v;
        let t = if f == F32 {
            Single::from_bits(a)
                .mul_add_r(Single::from_bits(b), Single::from_bits(c), rr)
                .value
                .to_bits()
        } else {
            Half::from_bits(a)
                .mul_add_r(Half::from_bits(b), Half::from_bits(c), rr)
                .value
                .to_bits()
        };
        assert!(
            same(f, o, t),
            "fma {f:?} {a:#x} {b:#x} {c:#x} rm {r}: ours {o:#x} theirs {t:#x}"
        );
    }
}

#[test]
fn fma_random() {
    for (f, seed) in [(F32, 4), (F16, 5)] {
        let mut g = Rng(seed);
        for _ in 0..150_000 {
            let (a, b, c) = (g.f(f), g.f(f), g.f(f));
            fma_check(f, a, b, c);
        }
    }
}

#[test]
fn fma_cancellation() {
    // a×b ≈ −c: the hard cases for alignment and the sign of zero.
    let mut g = Rng(6);
    for _ in 0..100_000 {
        let (a, b) = (g.f(F32), g.f(F32));
        let p = Single::from_bits(a)
            .mul_r(Single::from_bits(b), Round::NearestTiesToEven)
            .value
            .to_bits();
        let d = (g.next() % 5) as u128;
        let c = (p ^ F32.sign_bit()).wrapping_add(d).wrapping_sub(2) & 0xffff_ffff;
        fma_check(F32, a, b, c);
    }
}

#[test]
fn conversions_random() {
    let mut g = Rng(7);
    for _ in 0..200_000 {
        let x = g.f(F32);
        for (r, rr) in MODES {
            let o = fp::convert(F32, F16, &C::new(32, x), &ctl(r)).v;
            let mut li = false;
            let t: Half = Single::from_bits(x).convert_r(rr, &mut li).value;
            assert!(
                same(F16, o, t.to_bits()),
                "f32->f16 {x:#x} rm {r}: {o:#x} vs {:#x}",
                t.to_bits()
            );
            let x64 = g.f(F64);
            let o = fp::convert(F64, F32, &C::new(64, x64), &ctl(r)).v;
            let t: Single = Double::from_bits(x64).convert_r(rr, &mut li).value;
            assert!(
                same(F32, o, t.to_bits()),
                "f64->f32 {x64:#x} rm {r}: {o:#x} vs {:#x}",
                t.to_bits()
            );
        }
        let h = x & 0xffff;
        let o = fp::convert(F16, F32, &C::new(16, h), &ctl(0)).v;
        let mut li = false;
        let t: Single = Half::from_bits(h)
            .convert_r(Round::NearestTiesToEven, &mut li)
            .value;
        assert!(same(F32, o, t.to_bits()), "f16->f32 {h:#x}");
        let i = g.next() as u32;
        for (r, rr) in MODES {
            let o = fp::from_int(F32, &C::u32(i), false, &ctl(r)).v;
            let t = Single::from_u128_r(i as u128, rr).value.to_bits();
            assert_eq!(o, t, "u32->f32 {i:#x} rm {r}");
            let o = fp::from_int(F32, &C::u32(i), true, &ctl(r)).v;
            let t = Single::from_i128_r(i as i32 as i128, rr).value.to_bits();
            assert_eq!(o, t, "i32->f32 {i:#x} rm {r}");
        }
    }
}

#[test]
fn to_int_random() {
    let mut g = Rng(8);
    for _ in 0..300_000 {
        let x = g.f(F32) as u32;
        let v = f32::from_bits(x);
        let o = fp::to_int(F32, &C::u32(x), 32, true, &ctl(0)).v as u32;
        // Rust's `as` saturates and maps NaN to 0: RDNA2's rule.
        assert_eq!(o, v as i32 as u32, "f32->i32 {x:#x}");
        let o = fp::to_int(F32, &C::u32(x), 32, false, &ctl(0)).v as u32;
        assert_eq!(o, v as u32, "f32->u32 {x:#x}");
    }
}

#[test]
fn compare_random() {
    let mut g = Rng(9);
    for _ in 0..300_000 {
        let (a, b) = (g.f(F32) as u32, g.f(F32) as u32);
        let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
        let (lt, eq, un) = fp::compare(F32, &C::u32(a), &C::u32(b), &ctl(0));
        assert_eq!(lt.v != 0, fa < fb, "lt {a:#x} {b:#x}");
        assert_eq!(eq.v != 0, fa == fb, "eq {a:#x} {b:#x}");
        assert_eq!(un.v != 0, fa.is_nan() || fb.is_nan());
    }
}

#[test]
#[ignore]
fn f16_add_mul_exhaustive() {
    let n = std::thread::available_parallelism().map_or(4, |n| n.get()) as u128;
    std::thread::scope(|s| {
        for t in 0..n {
            s.spawn(move || {
                let mut a = t;
                while a <= 0xffff {
                    for b in 0..=0xffffu128 {
                        check2!(F16, Half, a, b, fp::add, add_r);
                        check2!(F16, Half, a, b, fp::mul, mul_r);
                    }
                    a += n;
                }
            });
        }
    });
}

#[test]
#[ignore]
fn f16_fma_random_large() {
    let n = std::thread::available_parallelism().map_or(4, |n| n.get()) as u64;
    std::thread::scope(|s| {
        for t in 0..n {
            s.spawn(move || {
                let mut g = Rng(0x9e37_79b9 + t);
                for _ in 0..25_000_000 / n {
                    let (a, b, c) = (g.f(F16), g.f(F16), g.f(F16));
                    fma_check(F16, a, b, c);
                }
            });
        }
    });
}

#[test]
#[ignore]
fn f32_random_large() {
    let n = std::thread::available_parallelism().map_or(4, |n| n.get()) as u64;
    std::thread::scope(|s| {
        for t in 0..n {
            s.spawn(move || {
                let mut g = Rng(0x51_7cc1_b727_220a + t);
                for _ in 0..20_000_000 / n {
                    let (a, b, c) = (g.f(F32), g.f(F32), g.f(F32));
                    check2!(F32, Single, a, b, fp::add, add_r);
                    check2!(F32, Single, a, b, fp::mul, mul_r);
                    fma_check(F32, a, b, c);
                }
            });
        }
    });
}

#[test]
#[ignore]
fn f32_to_f16_exhaustive() {
    for x in 0..=0xffff_ffffu128 {
        for (r, rr) in MODES {
            let o = fp::convert(F32, F16, &C::new(32, x), &ctl(r)).v;
            let mut li = false;
            let t: Half = Single::from_bits(x).convert_r(rr, &mut li).value;
            assert!(same(F16, o, t.to_bits()), "f32->f16 {x:#x} rm {r}");
        }
    }
}

#[test]
fn from_narrow_ints() {
    for x in 0..=0xffffu128 {
        let o = fp::from_int(F32, &C::new(16, x), true, &ctl(0)).v;
        assert_eq!(o, (x as u16 as i16 as f32).to_bits() as u128, "i16 {x:#x}");
        let o = fp::from_int(F32, &C::new(16, x), false, &ctl(0)).v;
        assert_eq!(o, (x as f32).to_bits() as u128, "u16 {x:#x}");
        let o = fp::from_int(F16, &C::new(8, x & 0xff), false, &ctl(0)).v;
        let mut li = false;
        let t: Half = Single::from_bits(((x & 0xff) as f32).to_bits() as u128)
            .convert_r(Round::NearestTiesToEven, &mut li)
            .value;
        assert_eq!(o, t.to_bits(), "u8->f16 {x:#x}");
    }
}

/// ∞ × NaN − ∞ is the NaN operand, not the invalid-operation default NaN
/// (found through v_pk_fma_f16).
#[test]
fn fma_inf_times_nan_minus_inf() {
    use rdna2_sem::mode::ctl16;
    let c = ctl16(&C::u32(0x193));
    let r = fp::fma(
        F16,
        &C::new(16, 0x7c00),
        &C::new(16, 0x7e01),
        &C::new(16, 0xfc00),
        &c,
    )
    .v;
    assert_eq!(r, 0x7e01);
    // the invalid product still beats a NaN addend
    let r = fp::fma(
        F16,
        &C::new(16, 0x7c00),
        &C::new(16, 0),
        &C::new(16, 0x7e01),
        &c,
    )
    .v;
    assert_eq!(r, 0xfe00);
}
