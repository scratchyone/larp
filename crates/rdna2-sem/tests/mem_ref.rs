//! Memory semantics against independent references written from the RDNA2 guide
//! with plain integer/f64 arithmetic (and rustc_apfloat for f16): buffer address
//! and range checks, every data-format conversion (exhaustive where the input is
//! 16 bits or less), and whole instructions against a byte-map interpreter.
//!
//! `cargo test --release --test mem_ref -- --ignored` runs the large versions
//! (every f32 for the float-to-UNORM/SNORM/f16 stores, 10^7 random buffer
//! addresses); `MEM_REF_N` scales the random counts.

use rdna2_sem::bv::C;
use rdna2_sem::fp::{F16, F32, Fmt};
use rdna2_sem::mem::{self, MemState, Policy, WaveIn, buffer, format};
use rustc_apfloat::ieee::{Half, Single};
use rustc_apfloat::{Float, FloatConvert, Round};
use std::collections::HashMap;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn n_or(d: u64) -> u64 {
    std::env::var("MEM_REF_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(d)
}

// ---------------------------------------------------------------------------
// Reference conversions.

/// p/q (p ≥ 0, q > 0, value ≤ 2) rounded to nearest even in format (e, m),
/// denormals kept. Exact integer arithmetic.
fn round_ratio(p: u128, q: u128, f: Fmt) -> u128 {
    if p == 0 {
        return 0;
    }
    let bias = (1i64 << (f.e - 1)) - 1;
    let emin = 1 - bias;
    // E = floor(log2(p/q))
    let mut e: i64 = 127 - p.leading_zeros() as i64 - (127 - q.leading_zeros() as i64);
    let ge = |e: i64| if e >= 0 { p >= q << e } else { p << (-e) >= q };
    while !ge(e) {
        e -= 1;
    }
    while ge(e + 1) {
        e += 1;
    }
    let e = e.max(emin);
    let sh = f.m as i64 - e;
    let (num, den) = if sh >= 0 {
        (p << sh, q)
    } else {
        (p, q << (-sh))
    };
    let mut sig = num / den;
    let r = num - sig * den;
    if 2 * r > den || (2 * r == den && sig & 1 == 1) {
        sig += 1;
    }
    let mut e = e;
    if sig >> (f.m + 1) != 0 {
        sig >>= 1;
        e += 1;
    }
    let biased = if sig >> f.m != 0 {
        (e + bias) as u128
    } else {
        0
    };
    biased << f.m | (sig & ((1u128 << f.m) - 1))
}

fn ref_unorm(c: u128, n: u32, f: Fmt) -> u128 {
    round_ratio(c, (1u128 << n) - 1, f)
}

fn ref_snorm(c: u128, n: u32, f: Fmt) -> u128 {
    let s = ((c << (128 - n)) as i128) >> (128 - n);
    let max = (1i128 << (n - 1)) - 1;
    let sign = (f.w() - 1) as u128;
    if s <= -max {
        return 1u128 << sign | ref_unorm(1, 1, f);
    }
    let m = round_ratio(s.unsigned_abs(), max as u128, f);
    if s < 0 { 1u128 << sign | m } else { m }
}

fn f16_to_f64(h: u16) -> f64 {
    let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10 & 31) as i32;
    let m = (h & 1023) as f64;
    match e {
        0 => s * m * 2f64.powi(-24),
        31 => {
            if m == 0.0 {
                s * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => s * (1.0 + m / 1024.0) * 2f64.powi(e - 15),
    }
}

fn in_val(bits: u32, d16: bool) -> f64 {
    if d16 {
        f16_to_f64(bits as u16)
    } else {
        f32::from_bits(bits) as f64
    }
}

/// x × (2^n − 1) after NaN → 0 and clamping to [0, 1], to nearest even (f64 is exact
/// here: 24 + 16 bits).
fn ref_to_unorm(x: f64, n: u32) -> u128 {
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    let x = x.min(1.0);
    (x * ((1u64 << n) - 1) as f64).round_ties_even() as u128
}

fn ref_to_snorm(x: f64, n: u32) -> u128 {
    if x.is_nan() {
        return 0;
    }
    let x = x.clamp(-1.0, 1.0);
    if n == 2 {
        // measured: a 2-bit SNORM field rounds a half away from zero
        let v = x.round() as i64;
        return (v as u128) & 3;
    }
    let v = (x * ((1u64 << (n - 1)) - 1) as f64).round_ties_even() as i64;
    (v as u128) & ((1u128 << n) - 1)
}

/// The measured f32 → f16 narrowing of the texture unit (16_FLOAT stores, d16
/// loads of 32-bit floats): toward zero, finite overflow → ±65504, NaN keeps sign
/// and the top payload bits (or 1).
fn ref_f32_to_f16(x: u32) -> u16 {
    let f = f32::from_bits(x);
    let sign = ((x >> 16) & 0x8000) as u16;
    if f.is_nan() {
        let top = ((x >> 13) & 0x3ff) as u16;
        return sign | 0x7c00 | if top == 0 { 1 } else { top };
    }
    let mut li = false;
    let t: Half = Single::from_bits(x as u128)
        .convert_r(Round::TowardZero, &mut li)
        .value;
    let t = t.to_bits() as u16;
    if t & 0x7fff == 0x7c00 && !f.is_infinite() {
        sign | 0x7bff
    } else {
        t
    }
}

/// The measured f16 → f32 widening: exact; a NaN keeps sign and payload, unquieted.
fn ref_f16_to_f32(h: u16) -> u32 {
    if h & 0x7c00 == 0x7c00 && h & 0x3ff != 0 {
        return ((h as u32 & 0x8000) << 16) | 0x7f80_0000 | ((h as u32 & 0x3ff) << 13);
    }
    let mut li = false;
    let t: Single = Half::from_bits(h as u128)
        .convert_r(Round::NearestTiesToEven, &mut li)
        .value;
    t.to_bits() as u32
}

/// Decoded value of an unsigned float field with 5 exponent bits.
fn small_float_val(v: u32, bits: u32) -> f64 {
    let mb = bits - 5;
    let e = (v >> mb) as i32;
    let m = (v & ((1 << mb) - 1)) as f64;
    match e {
        0 => m * 2f64.powi(-14 - mb as i32),
        31 => {
            if m == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => (1.0 + m / (1u32 << mb) as f64) * 2f64.powi(e - 15),
    }
}

/// The measured encoding into an unsigned small float: toward zero, finite overflow
/// → largest finite, +∞ → ∞, negatives (−0, −∞) → 0, NaN keeps the top payload bits
/// (or 1). `x` is an f32 (or f16 with `d16`) bit pattern.
fn ref_to_small_float(x: u32, d16: bool, bits: u32) -> u32 {
    let mb = bits - 5;
    let v = in_val(x, d16);
    if v.is_nan() {
        let (m, mw) = if d16 {
            (x & 0x3ff, 10)
        } else {
            (x & 0x7f_ffff, 23)
        };
        let top = m >> (mw - mb);
        return 31 << mb | if top == 0 { 1 } else { top };
    }
    if v <= 0.0 || (v == 0.0) {
        return 0;
    }
    if v.is_infinite() {
        return 31 << mb;
    }
    let max_code = (30u32 << mb) | ((1 << mb) - 1);
    // largest finite code whose value is <= v (monotonic)
    let (mut lo, mut hi) = (0u32, max_code);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if small_float_val(mid, bits) <= v {
            lo = mid
        } else {
            hi = mid - 1
        }
    }
    lo
}

// ---------------------------------------------------------------------------
// Conversion tests.

#[test]
fn unorm_snorm_to_float_exhaustive() {
    for n in [1u32, 2, 8, 10, 16] {
        for c in 0..(1u128 << n) {
            for (f, d16) in [(F32, false), (F16, true)] {
                let got = format::unorm_to_float(f, &C::new(n, c)).v;
                assert_eq!(got, ref_unorm(c, n, f), "unorm{n} {c} d16={d16}");
                if n >= 2 {
                    let got = format::snorm_to_float(f, &C::new(n, c)).v;
                    assert_eq!(got, ref_snorm(c, n, f), "snorm{n} {c} d16={d16}");
                }
            }
        }
    }
}

fn check_to_norm(x: u32, d16: bool) {
    let f = if d16 { F16 } else { F32 };
    let w = f.w();
    let v = in_val(x, d16);
    for n in [2u32, 8, 10, 16] {
        let got = format::float_to_unorm(f, &C::new(w, x as u128), n).v;
        assert_eq!(got, ref_to_unorm(v, n), "to_unorm{n} {x:#x} d16={d16}");
        let got = format::float_to_snorm(f, &C::new(w, x as u128), n).v;
        assert_eq!(got, ref_to_snorm(v, n), "to_snorm{n} {x:#x} d16={d16}");
    }
}

#[test]
fn float_to_norm_f16_exhaustive() {
    for x in 0..=0xffffu32 {
        check_to_norm(x, true);
    }
}

#[test]
fn float_to_norm_f32_random() {
    let mut r = Rng(7);
    let edges = [
        0u32,
        0x8000_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x3f00_0000,
        0x7f80_0000,
        0x7fc0_0000,
        0x0000_0001,
        0x3effffff,
        0x3c010204,
    ];
    for &x in &edges {
        check_to_norm(x, false);
    }
    for _ in 0..n_or(200_000) {
        let x = r.next() as u32;
        // half of the samples in [−1, 1]
        let x = if x & 1 == 0 { x & 0xbf7f_ffff } else { x };
        check_to_norm(x, false);
    }
}

/// Runs `f` on every u32 in [MEM_REF_LO, MEM_REF_HI) (default: all) on every core.
fn sweep_u32(f: fn(u32)) {
    let env = |k: &str, d: u64| {
        std::env::var(k)
            .ok()
            .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok())
            .unwrap_or(d)
    };
    let (lo, hi) = (env("MEM_REF_LO", 0), env("MEM_REF_HI", 1 << 32));
    let t = std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1);
    let chunk = (hi - lo).div_ceil(t);
    std::thread::scope(|s| {
        for i in 0..t {
            let (a, b) = (lo + i * chunk, (lo + (i + 1) * chunk).min(hi));
            s.spawn(move || {
                for x in a..b {
                    f(x as u32);
                }
            });
        }
    });
}

#[test]
#[ignore]
fn float_to_norm_f32_exhaustive() {
    sweep_u32(|x| check_to_norm(x, false));
}

fn check_f32_f16(x: u32) {
    let p = Policy::RDNA2;
    // 16_FLOAT store of an f32 component: one field.
    let r =
        format::encode_known(13, &[C::u32(x), C::u32(0), C::u32(0), C::u32(0)], false, &p).v as u16;
    assert_eq!(r, ref_f32_to_f16(x), "f32->f16 {x:#x}");
    // d16 load of 32_FLOAT narrows the same way
    let d = format::decode_known(22, &C::u32(x), true, &p, format::Fill::Repeat);
    assert_eq!(d[0].v as u16, ref_f32_to_f16(x), "d16 32_FLOAT {x:#x}");
}

#[test]
fn float16_formats() {
    let p = Policy::RDNA2;
    for h in 0..=0xffffu32 {
        let d = format::decode_known(13, &C::new(16, h as u128), false, &p, format::Fill::Repeat);
        assert_eq!(d[0].v as u32, ref_f16_to_f32(h as u16), "{h:#x}");
        assert_eq!((d[1].v, d[2].v, d[3].v), (d[0].v, d[0].v, d[0].v));
        // d16 load of 16_FLOAT is the bits
        let d = format::decode_known(13, &C::new(16, h as u128), true, &p, format::Fill::Zero);
        assert_eq!(d[0].v as u32, h);
    }
    let mut r = Rng(11);
    for _ in 0..n_or(200_000) {
        check_f32_f16(r.next() as u32);
    }
}

#[test]
#[ignore]
fn float16_store_exhaustive() {
    sweep_u32(check_f32_f16);
}

#[test]
fn small_floats() {
    let p = Policy::RDNA2;
    // 10_11_11_FLOAT (36): X 11 bits at 0, Y 11 at 11, Z 10 at 22.
    for v in 0..(1u32 << 11) {
        for (bits, fmt, lo, comp) in [
            (11u32, 36u32, 0u32, 0usize),
            (11, 36, 11, 1),
            (10, 36, 22, 2),
            (10, 43, 0, 0),
            (11, 43, 10, 1),
            (11, 43, 21, 2),
        ] {
            if v >> bits != 0 {
                continue;
            }
            let raw = C::new(32, (v as u128) << lo);
            let d = format::decode_known(fmt, &raw, false, &p, format::Fill::Zero);
            let want = small_float_val(v, bits);
            let mb = bits - 5;
            if want.is_nan() {
                assert_eq!(
                    d[comp].v as u32,
                    0x7f80_0000 | (v & ((1 << mb) - 1)) << (23 - mb)
                );
            } else {
                assert_eq!(
                    f32::from_bits(d[comp].v as u32) as f64,
                    want,
                    "fmt {fmt} comp {comp} code {v:#x}"
                );
            }
            let d = format::decode_known(fmt, &raw, true, &p, format::Fill::Zero);
            if want.is_nan() {
                assert_eq!(
                    d[comp].v as u32,
                    0x7c00 | (v & ((1 << mb) - 1)) << (10 - mb)
                );
            } else {
                assert_eq!(
                    f16_to_f64(d[comp].v as u16),
                    want,
                    "d16 fmt {fmt} code {v:#x}"
                )
            }
        }
    }
    let mut r = Rng(5);
    for i in 0..n_or(200_000) {
        let x = if i % 2 == 0 {
            r.next() as u32
        } else {
            (r.next() as u32 & 0x0fff_ffff) | 0x3000_0000
        };
        let xv = f32::from_bits(x) as f64;
        let e = format::encode_known(36, &[C::u32(x), C::u32(x), C::u32(x), C::u32(0)], false, &p).v
            as u32;
        for (bits, lo) in [(11u32, 0u32), (11, 11), (10, 22)] {
            let got = e >> lo & ((1 << bits) - 1);
            let want = ref_to_small_float(x, false, bits);
            assert_eq!(got, want, "{bits}-bit float of {x:#x} ({xv})");
        }
    }
}

/// Every known format, whole element, through an independently written layout
/// table (DXGI-style: X lowest).
#[test]
fn format_layouts() {
    let p = Policy::RDNA2;
    let mut r = Rng(99);
    // (format, bits of X, Y, Z, W from the lowest bit up)
    let mut table: Vec<(u32, Vec<u32>)> = Vec::new();
    for f in 1..=6 {
        table.push((f, vec![8]));
    }
    for f in 7..=13 {
        table.push((f, vec![16]));
    }
    for f in 14..=19 {
        table.push((f, vec![8, 8]));
    }
    for f in 20..=22 {
        table.push((f, vec![32]));
    }
    for f in 23..=29 {
        table.push((f, vec![16, 16]));
    }
    table.push((36, vec![11, 11, 10]));
    table.push((43, vec![10, 11, 11]));
    for f in [44, 45, 48, 49] {
        table.push((f, vec![2, 10, 10, 10]));
    }
    for f in 50..=55 {
        table.push((f, vec![10, 10, 10, 2]));
    }
    for f in 56..=61 {
        table.push((f, vec![8, 8, 8, 8]));
    }
    for f in 62..=64 {
        table.push((f, vec![32, 32]));
    }
    for f in 65..=71 {
        table.push((f, vec![16, 16, 16, 16]));
    }
    for f in 72..=74 {
        table.push((f, vec![32, 32, 32]));
    }
    for f in 75..=77 {
        table.push((f, vec![32, 32, 32, 32]));
    }
    assert_eq!(
        table.iter().map(|t| t.0).collect::<Vec<_>>(),
        format::known()
    );
    for (f, widths) in &table {
        let name_num = format::info(*f).unwrap().num;
        for _ in 0..2000 {
            let raw = r.next() as u128 | (r.next() as u128) << 64;
            for d16 in [false, true] {
                let d = format::decode_known(*f, &C::new(128, raw), d16, &p, format::Fill::Repeat);
                let mut lo = 0;
                for (i, &w) in widths.iter().enumerate() {
                    let c = (raw >> lo) & ((1u128 << w) - 1);
                    lo += w;
                    let fm = if d16 { F16 } else { F32 };
                    let want = match name_num {
                        format::Num::Unorm => ref_unorm(c, w, fm),
                        format::Num::Snorm => ref_snorm(c, w, fm),
                        format::Num::Uint => {
                            if d16 {
                                c.min(0xffff)
                            } else {
                                c
                            }
                        }
                        format::Num::Sint => {
                            let s = ((c << (128 - w)) as i128) >> (128 - w);
                            let s = if d16 { s.clamp(-32768, 32767) } else { s };
                            (s as u128) & if d16 { 0xffff } else { 0xffff_ffff }
                        }
                        format::Num::Uscaled | format::Num::Sscaled => {
                            let s = if name_num == format::Num::Sscaled {
                                ((c << (128 - w)) as i128) >> (128 - w)
                            } else {
                                c as i128
                            };
                            if d16 {
                                let mut li = false;
                                let t: Half = Single::from_bits((s as f32).to_bits() as u128)
                                    .convert_r(Round::NearestTiesToEven, &mut li)
                                    .value;
                                t.to_bits()
                            } else {
                                (s as f32).to_bits() as u128
                            }
                        }
                        format::Num::Float => continue,
                    };
                    assert_eq!(d[i].v, want, "fmt {f} comp {i} raw {raw:#x} d16={d16}");
                }
                for i in widths.len()..4 {
                    assert_eq!(d[i].v, d[i % widths.len()].v, "fmt {f} fill {i} repeats");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Buffer addressing.

struct RefV {
    base: u64,
    stride: u64,
    swz: bool,
    nr: u64,
    istride: u64,
    add_tid: bool,
    oob: u32,
}

fn ref_addr(
    v: &RefV,
    f: &buffer::BufFields,
    tid: u64,
    va: &[u32],
    soff: u32,
    extra: u32,
    payload: u64,
) -> (u64, bool) {
    let index =
        (if f.idxen { va[0] } else { 0 }).wrapping_add(if v.add_tid { tid as u32 } else { 0 })
            as u64;
    let offset = (if f.offen { va[f.idxen as usize] } else { 0 })
        .wrapping_add(f.offset as u32 + extra) as u64;
    let bo = if v.swz {
        let (im, il) = (index / v.istride, index % v.istride);
        let (om, ol) = (offset / 4, offset % 4);
        (im * v.stride + om * 4) * v.istride + il * 4 + ol
    } else {
        index * v.stride + offset
    };
    let addr = v.base.wrapping_add(soff as u64).wrapping_add(bo);
    let oob = match v.oob {
        0 => index >= v.nr || offset + payload > v.stride,
        1 => index >= v.nr,
        2 => v.nr == 0,
        _ => {
            if v.swz && v.stride != 0 {
                index >= v.nr || offset + payload > v.stride
            } else {
                offset + soff as u64 + payload > v.nr
            }
        }
    };
    (addr, oob)
}

fn addr_case(r: &mut Rng) {
    let base = r.next() & ((1 << 48) - 1);
    let stride = if r.below(4) == 0 { 0 } else { r.below(1 << 14) };
    let swz = r.below(2) == 1;
    let nr = if r.below(2) == 0 {
        r.below(1 << 12)
    } else {
        r.next() & 0xffff_ffff
    };
    let istr = r.below(4);
    let add_tid = r.below(2) == 1;
    let oob = r.below(4) as u32;
    let rs = [
        C::u32(base as u32),
        C::u32(
            (base >> 32) as u32
                | (stride as u32) << 16
                | (swz as u32) << 31
                | (r.below(2) as u32) << 30,
        ),
        C::u32(nr as u32),
        C::u32(
            (r.below(1 << 12) as u32)
                | (r.below(128) as u32) << 12
                | (istr as u32) << 21
                | (add_tid as u32) << 23
                | oob << 28,
        ),
    ];
    let f = buffer::BufFields {
        offset: r.below(4096) as u16,
        offen: r.below(2) == 1,
        idxen: r.below(2) == 1,
        ..Default::default()
    };
    let small = |r: &mut Rng| {
        if r.below(2) == 0 {
            r.below(1 << 12) as u32
        } else {
            r.next() as u32
        }
    };
    let va = [small(r), small(r)];
    let soff = small(r);
    let tid = r.below(64);
    let extra = 4 * r.below(4) as u32;
    let payload = [1u32, 2, 4, 8, 12, 16][r.below(6) as usize];
    let rv = RefV {
        base,
        stride,
        swz,
        nr,
        istride: 8 << istr,
        add_tid,
        oob,
    };
    let (want_a, want_o) = ref_addr(&rv, &f, tid, &va, soff, extra, payload as u64);
    let v = buffer::vsharp(&rs);
    let a = buffer::address(
        &v,
        &f,
        tid as u32,
        &[C::u32(va[0]), C::u32(va[1])][..f.idxen as usize + f.offen as usize]
            .to_vec()
            .iter()
            .chain([C::u32(va[1])].iter())
            .cloned()
            .collect::<Vec<_>>(),
        &C::u32(soff),
        extra,
    );
    let o = buffer::out_of_range(&v, &a, &C::u32(soff), payload);
    assert_eq!(
        (a.addr.v as u64, o.v != 0),
        (want_a, want_o),
        "{:?} V#={:x?} va={va:?} soff={soff} tid={tid}",
        f,
        rs.map(|c| c.v)
    );
}

#[test]
fn buffer_addressing_random() {
    let mut r = Rng(0xabcdef);
    for _ in 0..n_or(300_000) {
        addr_case(&mut r);
    }
}

#[test]
#[ignore]
fn buffer_addressing_1e7() {
    let mut r = Rng(0x5eed);
    for _ in 0..10_000_000 {
        addr_case(&mut r);
    }
}

// ---------------------------------------------------------------------------
// Whole instructions against a byte-map interpreter.

type Bytes = HashMap<u64, u8>;

fn init_byte(a: u64) -> u8 {
    rdna2_sem::uf::reference(mem::UF_GLOBAL, &[C::new(64, a as u128)], 8).v as u8
}

fn rd(m: &Bytes, a: u64, n: u64) -> u64 {
    (0..n).fold(0, |acc, i| {
        acc | (*m.get(&(a + i)).unwrap_or(&init_byte(a + i)) as u64) << (8 * i)
    })
}

fn wr(m: &mut Bytes, a: u64, n: u64, v: u64) {
    for i in 0..n {
        m.insert(a + i, (v >> (8 * i)) as u8);
    }
}

/// Global dword/short/byte loads, stores and 32-bit atomics in random sequences.
#[test]
fn global_sequences() {
    let mut r = Rng(31337);
    let ops = [
        "global_load_dword",
        "global_load_dwordx2",
        "global_load_dwordx3",
        "global_load_dwordx4",
        "global_load_ushort",
        "global_load_sbyte",
        "global_load_short_d16_hi",
        "global_store_dword",
        "global_store_dwordx4",
        "global_store_short",
        "global_store_byte_d16_hi",
        "global_atomic_add",
        "global_atomic_cmpswap",
        "global_atomic_umax",
        "global_atomic_smin",
        "global_atomic_inc",
        "global_atomic_dec",
        "global_atomic_swap",
    ];
    for _ in 0..n_or(2000) {
        let lanes = 32u32;
        let mut st: MemState<C> = MemState::new(0, Policy::RDNA2);
        let mut m: Bytes = HashMap::new();
        for _ in 0..8 {
            let name = ops[r.below(ops.len() as u64) as usize];
            let saddr = r.below(2) == 1;
            let f = mem::flat::FlatFields {
                offset: r.below(64) as i16 - 32,
                saddr,
                glc: r.below(2) == 1,
                ..Default::default()
            };
            let (na, nd, nv) = mem::flat::shape(name, &f).unwrap();
            let exec = r.next() as u32;
            let sbase = 0x1000u64 + r.below(16) * 4;
            let lanes_in: Vec<mem::flat::FlatLane<C>> = (0..lanes)
                .map(|_| {
                    let a = 0x1000 + r.below(24) * 2;
                    let va = if saddr {
                        vec![C::u32(a.wrapping_sub(sbase) as u32 & 0xffff_fffe)]
                    } else {
                        vec![C::u32(a as u32), C::u32(0)]
                    };
                    mem::flat::FlatLane {
                        vaddr: va.into_iter().take(na).collect(),
                        vdata: (0..nd)
                            .map(|_| {
                                C::u32((r.below(8) as u32 * 0x1111_1111) ^ (r.next() as u32 & 0xff))
                            })
                            .collect(),
                        vdst: (0..nv).map(|_| C::u32(r.next() as u32)).collect(),
                    }
                })
                .collect();
            let w = WaveIn {
                lanes,
                exec: C::new(lanes, exec as u128),
                m0: C::u32(0),
            };
            let sp = [C::u32(sbase as u32), C::u32(0)];
            let got =
                mem::flat::global(&mut st, &w, name, &f, saddr.then_some(&sp), &lanes_in).unwrap();
            // reference
            for lane in 0..lanes as usize {
                let l = &lanes_in[lane];
                let mut want: Vec<u32> = l.vdst.iter().map(|c| c.v as u32).collect();
                if exec >> lane & 1 == 1 {
                    let a = if saddr {
                        sbase.wrapping_add(l.vaddr[0].v as u64)
                    } else {
                        l.vaddr[0].v as u64 | (l.vaddr[1].v as u64) << 32
                    };
                    let a = a.wrapping_add(f.offset as i64 as u64);
                    let d: Vec<u32> = l.vdata.iter().map(|c| c.v as u32).collect();
                    let op = name.strip_prefix("global_").unwrap();
                    match op {
                        "load_dword" => want[0] = rd(&m, a, 4) as u32,
                        "load_dwordx2" | "load_dwordx3" | "load_dwordx4" => {
                            for j in 0..want.len() {
                                want[j] = rd(&m, a + 4 * j as u64, 4) as u32;
                            }
                        }
                        "load_ushort" => want[0] = rd(&m, a, 2) as u32,
                        "load_sbyte" => want[0] = rd(&m, a, 1) as u8 as i8 as i32 as u32,
                        "load_short_d16_hi" => {
                            want[0] = (want[0] & 0xffff) | (rd(&m, a, 2) as u32) << 16
                        }
                        "store_dword" => wr(&mut m, a, 4, d[0] as u64),
                        "store_dwordx4" => {
                            for j in 0..4 {
                                wr(&mut m, a + 4 * j, 4, d[j as usize] as u64)
                            }
                        }
                        "store_short" => wr(&mut m, a, 2, d[0] as u64 & 0xffff),
                        "store_byte_d16_hi" => wr(&mut m, a, 1, (d[0] >> 16) as u64 & 0xff),
                        _ => {
                            let old = rd(&m, a, 4) as u32;
                            let new = match op {
                                "atomic_add" => old.wrapping_add(d[0]),
                                "atomic_cmpswap" => {
                                    if old == d[1] {
                                        d[0]
                                    } else {
                                        old
                                    }
                                }
                                "atomic_umax" => old.max(d[0]),
                                "atomic_smin" => (old as i32).min(d[0] as i32) as u32,
                                "atomic_inc" => {
                                    if old >= d[0] {
                                        0
                                    } else {
                                        old + 1
                                    }
                                }
                                "atomic_dec" => {
                                    if old == 0 || old > d[0] {
                                        d[0]
                                    } else {
                                        old - 1
                                    }
                                }
                                "atomic_swap" => d[0],
                                _ => unreachable!(),
                            };
                            wr(&mut m, a, 4, new as u64);
                            if f.glc {
                                want[0] = old;
                            }
                        }
                    }
                }
                let g: Vec<u32> = got[lane].iter().map(|c| c.v as u32).collect();
                assert_eq!(g, want, "{name} lane {lane}");
            }
        }
    }
}

/// LDS reads, writes, read2/write2 (st64), atomics and range checks against a
/// byte-map interpreter.
#[test]
fn ds_sequences() {
    let mut r = Rng(4242);
    let ops = [
        "ds_read_b32",
        "ds_read2_b32",
        "ds_read2st64_b32",
        "ds_read_u16",
        "ds_read_u16_d16_hi",
        "ds_write_b32",
        "ds_write2_b32",
        "ds_write2st64_b32",
        "ds_write_b16",
        "ds_write_b16_d16_hi",
        "ds_add_u32",
        "ds_add_rtn_u32",
        "ds_max_i32",
        "ds_min_u32",
        "ds_max_u32",
        "ds_and_b32",
        "ds_or_b32",
        "ds_cmpst_rtn_b32",
        "ds_wrxchg_rtn_b32",
    ];
    let lds_size = 768u32;
    for _ in 0..n_or(2000) {
        let lanes = 64u32;
        let mut st: MemState<C> = MemState::new(lds_size, Policy::RDNA2);
        let mut m: HashMap<u64, u8> = HashMap::new();
        let init =
            |a: u64| rdna2_sem::uf::reference(mem::UF_LDS, &[C::new(32, a as u128)], 8).v as u8;
        for _ in 0..8 {
            let name = ops[r.below(ops.len() as u64) as usize];
            let f = mem::ds::DsFields {
                offset0: r.below(4) as u8,
                offset1: r.below(4) as u8,
                gds: false,
            };
            let (d0, d1, nv) = mem::ds::shape(name).unwrap();
            let exec = r.next();
            let lanes_in: Vec<mem::ds::DsLane<C>> = (0..lanes)
                .map(|_| mem::ds::DsLane {
                    addr: C::u32(r.below(200) as u32 * 2 + if r.below(16) == 0 { 700 } else { 0 }),
                    data0: (0..d0).map(|_| C::u32(r.next() as u32)).collect(),
                    data1: (0..d1).map(|_| C::u32(r.next() as u32)).collect(),
                    vdst: (0..nv).map(|_| C::u32(r.next() as u32)).collect(),
                })
                .collect();
            let w = WaveIn {
                lanes,
                exec: C::new(64, exec as u128),
                m0: C::u32(0xffff_ffff),
            };
            let got = mem::ds::ds(&mut st, &w, name, &f, &lanes_in).unwrap();
            let rdl = |m: &HashMap<u64, u8>, a: u64, n: u64| -> u64 {
                if a + n > lds_size as u64 {
                    return 0;
                }
                (0..n).fold(0, |acc, i| {
                    acc | (*m.get(&(a + i)).unwrap_or(&init(a + i)) as u64) << (8 * i)
                })
            };
            let wrl = |m: &mut HashMap<u64, u8>, a: u64, n: u64, v: u64| {
                if a + n <= lds_size as u64 {
                    for i in 0..n {
                        m.insert(a + i, (v >> (8 * i)) as u8);
                    }
                }
            };
            for lane in 0..lanes as usize {
                let l = &lanes_in[lane];
                let mut want: Vec<u32> = l.vdst.iter().map(|c| c.v as u32).collect();
                if exec >> lane & 1 == 1 {
                    let base = l.addr.v as u64;
                    let a = base + ((f.offset1 as u64) << 8 | f.offset0 as u64);
                    let (a0, a1) = (base + 4 * f.offset0 as u64, base + 4 * f.offset1 as u64);
                    let (s0, s1) = (base + 256 * f.offset0 as u64, base + 256 * f.offset1 as u64);
                    let d = l.data0.first().map(|c| c.v as u32).unwrap_or(0);
                    let e = l.data1.first().map(|c| c.v as u32).unwrap_or(0);
                    match name {
                        "ds_read_b32" => want[0] = rdl(&m, a, 4) as u32,
                        "ds_read2_b32" => {
                            want[0] = rdl(&m, a0, 4) as u32;
                            want[1] = rdl(&m, a1, 4) as u32;
                        }
                        "ds_read2st64_b32" => {
                            want[0] = rdl(&m, s0, 4) as u32;
                            want[1] = rdl(&m, s1, 4) as u32;
                        }
                        "ds_read_u16" => want[0] = rdl(&m, a, 2) as u32,
                        "ds_read_u16_d16_hi" => {
                            want[0] = want[0] & 0xffff | (rdl(&m, a, 2) as u32) << 16
                        }
                        "ds_write_b32" => wrl(&mut m, a, 4, d as u64),
                        "ds_write2_b32" => {
                            wrl(&mut m, a0, 4, d as u64);
                            if f.offset0 != f.offset1 {
                                wrl(&mut m, a1, 4, e as u64);
                            }
                        }
                        "ds_write2st64_b32" => {
                            wrl(&mut m, s0, 4, d as u64);
                            if f.offset0 != f.offset1 {
                                wrl(&mut m, s1, 4, e as u64);
                            }
                        }
                        "ds_write_b16" => wrl(&mut m, a, 2, d as u64 & 0xffff),
                        "ds_write_b16_d16_hi" => wrl(&mut m, a, 2, (d >> 16) as u64),
                        _ => {
                            let old = rdl(&m, a, 4) as u32;
                            let new = match name {
                                "ds_add_u32" | "ds_add_rtn_u32" => old.wrapping_add(d),
                                "ds_max_i32" => (old as i32).max(d as i32) as u32,
                                "ds_min_u32" => old.min(d),
                                "ds_max_u32" => old.max(d),
                                "ds_and_b32" => old & d,
                                "ds_or_b32" => old | d,
                                "ds_cmpst_rtn_b32" => {
                                    if old == d {
                                        e
                                    } else {
                                        old
                                    }
                                }
                                "ds_wrxchg_rtn_b32" => d,
                                _ => unreachable!(),
                            };
                            wrl(&mut m, a, 4, new as u64);
                            if name.contains("rtn") {
                                want[0] = old;
                            }
                        }
                    }
                }
                let g: Vec<u32> = got[lane].iter().map(|c| c.v as u32).collect();
                assert_eq!(g, want, "{name} lane {lane} {f:?}");
            }
        }
    }
}

/// Buffer dword loads/stores/atomics through random V#s against the reference
/// address and range rules plus a byte map.
#[test]
fn buffer_sequences() {
    let mut r = Rng(777);
    let ops = [
        "buffer_load_dword",
        "buffer_load_dwordx2",
        "buffer_load_dwordx3",
        "buffer_load_dwordx4",
        "buffer_load_ushort",
        "buffer_load_sbyte",
        "buffer_store_dword",
        "buffer_store_dwordx2",
        "buffer_store_dwordx3",
        "buffer_store_dwordx4",
        "buffer_atomic_add",
        "buffer_atomic_and",
        "buffer_atomic_or",
        "buffer_atomic_cmpswap",
        "buffer_atomic_smax",
        "buffer_atomic_smin",
        "buffer_atomic_swap",
        "buffer_atomic_umax",
        "buffer_atomic_umin",
    ];
    for _ in 0..n_or(1000) {
        let lanes = 32u32;
        let mut st: MemState<C> = MemState::new(0, Policy::RDNA2);
        let mut m: Bytes = HashMap::new();
        for _ in 0..6 {
            let name = ops[r.below(ops.len() as u64) as usize];
            let base = 0x2000 + r.below(8) * 4;
            let stride = [0u64, 4, 8, 12, 16][r.below(5) as usize];
            let swz = stride != 0 && r.below(3) == 0;
            let nr = r.below(64);
            let istr = r.below(4);
            let add_tid = r.below(3) == 0;
            let oob = r.below(4) as u32;
            let fmt = if r.below(8) == 0 { 0 } else { 4 + r.below(70) };
            let rs = [
                C::u32(base as u32),
                C::u32((stride as u32) << 16 | (swz as u32) << 31),
                C::u32(nr as u32),
                C::u32(
                    (fmt as u32) << 12 | (istr as u32) << 21 | (add_tid as u32) << 23 | oob << 28,
                ),
            ];
            let f = buffer::BufFields {
                offset: r.below(16) as u16 * 4,
                offen: r.below(2) == 1,
                idxen: r.below(2) == 1,
                glc: r.below(2) == 1,
                ..Default::default()
            };
            let nd = buffer::vdata_dwords(name, &f).unwrap();
            let soff = r.below(4) as u32 * 4;
            let exec = r.next() as u32;
            let lanes_in: Vec<buffer::BufLane<C>> = (0..lanes)
                .map(|_| buffer::BufLane {
                    vaddr: (0..buffer::vaddr_dwords(&f))
                        .map(|_| C::u32(r.below(16) as u32 * 4))
                        .collect(),
                    vdata: (0..nd).map(|_| C::u32(r.next() as u32)).collect(),
                })
                .collect();
            let w = WaveIn {
                lanes,
                exec: C::new(lanes, exec as u128),
                m0: C::u32(0),
            };
            let got = buffer::buffer(&mut st, &w, name, &f, &rs, &C::u32(soff), &lanes_in).unwrap();
            let rv = RefV {
                base,
                stride,
                swz,
                nr,
                istride: 8 << istr,
                add_tid,
                oob,
            };
            for lane in 0..lanes as usize {
                let l = &lanes_in[lane];
                let va: Vec<u32> = l.vaddr.iter().map(|c| c.v as u32).collect();
                let va2 = [
                    va.first().copied().unwrap_or(0),
                    va.get(1)
                        .copied()
                        .unwrap_or(va.first().copied().unwrap_or(0)),
                ];
                let mut want: Vec<u32> = l.vdata.iter().map(|c| c.v as u32).collect();
                let at = |extra: u32, payload: u64| {
                    let (a, o) = ref_addr(&rv, &f, lane as u64, &va2, soff, extra, payload);
                    (a, o || fmt == 0)
                };
                if exec >> lane & 1 == 1 {
                    let op = name.strip_prefix("buffer_").unwrap();
                    let d = want.clone();
                    match op {
                        "load_ushort" | "load_sbyte" => {
                            let n = if op == "load_ushort" { 2 } else { 1 };
                            let (a, o) = at(0, n);
                            let v = if o { 0 } else { rd(&m, a, n) };
                            want[0] = if n == 1 {
                                v as u8 as i8 as i32 as u32
                            } else {
                                v as u32
                            };
                        }
                        _ if op.starts_with("load_dword") => {
                            for j in 0..nd {
                                let (a, o) = at(4 * j as u32, 4);
                                want[j] = if o { 0 } else { rd(&m, a, 4) as u32 };
                            }
                        }
                        _ if op.starts_with("store_dword") => {
                            for j in 0..nd {
                                let (a, o) = at(4 * j as u32, 4);
                                if !o {
                                    wr(&mut m, a, 4, d[j] as u64);
                                }
                            }
                        }
                        _ => {
                            let (a, o) = at(0, 4);
                            let old = if o { 0 } else { rd(&m, a, 4) as u32 };
                            let new = match op {
                                "atomic_add" => old.wrapping_add(d[0]),
                                "atomic_and" => old & d[0],
                                "atomic_or" => old | d[0],
                                "atomic_cmpswap" => {
                                    if old == d[1] {
                                        d[0]
                                    } else {
                                        old
                                    }
                                }
                                "atomic_smax" => (old as i32).max(d[0] as i32) as u32,
                                "atomic_smin" => (old as i32).min(d[0] as i32) as u32,
                                "atomic_swap" => d[0],
                                "atomic_umax" => old.max(d[0]),
                                "atomic_umin" => old.min(d[0]),
                                _ => unreachable!(),
                            };
                            if !o {
                                wr(&mut m, a, 4, new as u64);
                            }
                            if f.glc {
                                want[0] = old;
                            }
                        }
                    }
                }
                let g: Vec<u32> = got[lane].iter().map(|c| c.v as u32).collect();
                assert_eq!(
                    g,
                    want,
                    "{name} lane {lane} {f:?} V#={:x?}",
                    rs.map(|c| c.v)
                );
            }
        }
    }
}

/// SMEM loads: address masking, immediate sign, s_buffer_load range.
#[test]
fn smem_loads() {
    let mut r = Rng(1);
    let st: MemState<C> = MemState::new(0, Policy::RDNA2);
    for _ in 0..n_or(100_000) {
        let base = r.next() & !0u64 >> 8;
        let imm = (r.below(1 << 21) as i32) - (1 << 20);
        let soff = r.below(1 << 10) as u32;
        // measured rule (Leonida SmemHardwareRuleTests, gfx1030): each part loses its
        // two low bits before the sum
        let off = ((imm as i64 as u64) & !3).wrapping_add(soff as u64 & !3);
        let a = (base & !3).wrapping_add(off);
        let (n, sfx) = [
            (1u64, "dword"),
            (2, "dwordx2"),
            (4, "dwordx4"),
            (8, "dwordx8"),
            (16, "dwordx16"),
        ][r.below(5) as usize];
        let got = mem::smem::smem(
            &st,
            &format!("s_load_{sfx}"),
            &[C::u32(base as u32), C::u32((base >> 32) as u32)],
            imm,
            &C::u32(soff),
        )
        .unwrap();
        assert_eq!(got.len() as u64, n);
        for i in 0..n {
            assert_eq!(
                got[i as usize].v as u64,
                rd(&HashMap::new(), a.wrapping_add(4 * i), 4)
            );
        }
        let stride = r.below(3) as u32 * 8;
        let nr = r.below(1 << 12) as u32;
        let imm = r.below(1 << 12) as i32;
        let v = [
            C::u32(base as u32),
            C::u32((base >> 32) as u32 & 0xffff | stride << 16),
            C::u32(nr),
            C::u32(0),
        ];
        let got =
            mem::smem::smem(&st, &format!("s_buffer_load_{sfx}"), &v, imm, &C::u32(soff)).unwrap();
        let b48 = base & 0xffff_ffff_ffff;
        let limit = if stride == 0 {
            nr as u64
        } else {
            nr as u64 * stride as u64
        };
        let off = (imm as u64 & !3) + (soff as u64 & !3);
        for i in 0..n {
            let o = off + 4 * i;
            let want = if o + 4 > limit {
                0
            } else {
                rd(&HashMap::new(), (b48 & !3) + o, 4)
            };
            assert_eq!(got[i as usize].v as u64, want);
        }
    }
}

// ---------------------------------------------------------------------------
// Images: store/load round trips through the texel store, A16 unpacking, DMASK,
// D16 packing, dst_sel and view bounds against a texel map.

#[allow(clippy::too_many_arguments)]
fn tsharp_words(
    base: u64,
    fmt: u32,
    wm1: u32,
    hm1: u32,
    base_level: u32,
    last_level: u32,
    depth: u32,
    base_array: u32,
    sel: [u32; 4],
) -> [C; 8] {
    let sel = sel[0] | sel[1] << 3 | sel[2] << 6 | sel[3] << 9;
    [
        C::u32(base as u32),
        C::u32((base >> 32) as u32 & 0xff | fmt << 20 | (wm1 & 3) << 30),
        C::u32(wm1 >> 2 | hm1 << 14),
        C::u32(sel | base_level << 12 | last_level << 16 | 9 << 28),
        C::u32(depth | base_array << 16),
        C::u32(0),
        C::u32(0),
        C::u32(0),
    ]
}

#[test]
fn image_store_load() {
    let mut r = Rng(2024);
    let p = Policy::RDNA2;
    for _ in 0..n_or(3000) {
        let lanes = 32u32;
        let mut st: MemState<C> = MemState::new(0, p);
        let mut tex: HashMap<(u32, u32, u32, u32), [u32; 4]> = HashMap::new();
        let fmt = [22u32, 20, 56, 77, 75][r.below(5) as usize];
        let dim = [1u8, 2, 5][r.below(3) as usize];
        let (wm1, hm1, depth) = (r.below(8) as u32, r.below(8) as u32, r.below(4) as u32);
        let (bl, ll, ba) = (
            r.below(2) as u32,
            2 + r.below(2) as u32,
            if dim == 5 { r.below(2) as u32 } else { 0 },
        );
        let t = tsharp_words(0x1234_5600, fmt, wm1, hm1, bl, ll, depth, ba, [4, 5, 6, 7]);
        let ncomp = format::info(fmt).unwrap().comps.len();
        let int_fmt = fmt == 20 || fmt == 75;
        for _ in 0..6 {
            let store = r.below(2) == 0;
            let mip_op = r.below(2) == 0;
            let name: &'static str = match (store, mip_op) {
                (true, false) => "image_store",
                (true, true) => "image_store_mip",
                (false, false) => "image_load",
                (false, true) => "image_load_mip",
            };
            let a16 = r.below(2) == 0;
            let d16 = r.below(3) == 0 && !int_fmt;
            let dmask = 1 + r.below(15) as u8;
            let f = mem::image::ImgFields {
                dmask,
                dim,
                a16,
                d16,
                unorm: true,
                ..Default::default()
            };
            let lay = mem::image::layout(name, dim, a16).unwrap();
            let nd = mem::image::vdata_dwords(name, &f).unwrap();
            let exec = r.next() as u32;
            let mut coords_all = Vec::new();
            let lanes_in: Vec<mem::image::ImgLane<C>> = (0..lanes)
                .map(|_| {
                    let mut body: Vec<u32> = (0..lay.body).map(|_| r.below(10) as u32).collect();
                    if mip_op {
                        *body.last_mut().unwrap() = r.below(4) as u32;
                    }
                    coords_all.push(body.clone());
                    let addr: Vec<C> = if a16 {
                        body.chunks(2)
                            .map(|c| C::u32(c[0] | c.get(1).copied().unwrap_or(0) << 16))
                            .collect()
                    } else {
                        body.iter().map(|&v| C::u32(v)).collect()
                    };
                    let vdata = (0..nd)
                        .map(|_| {
                            let v = r.next() as u32;
                            C::u32(if fmt == 56 && !d16 {
                                ((v % 300) as f32 / 256.0).to_bits()
                            } else {
                                v
                            })
                        })
                        .collect();
                    mem::image::ImgLane { addr, vdata }
                })
                .collect();
            let w = WaveIn {
                lanes,
                exec: C::new(lanes, exec as u128),
                m0: C::u32(0),
            };
            let got = mem::image::image(&mut st, &w, name, &f, &t, None, &lanes_in).unwrap();
            let sel: Vec<usize> = (0..4).filter(|i| dmask >> i & 1 != 0).collect();
            for lane in 0..lanes as usize {
                let b = &coords_all[lane];
                let (x, y) = (b[0], b[1]);
                let (z, layer) = match dim {
                    2 => (b[2], None),
                    5 => (0, Some(b[2])),
                    _ => (0, None),
                };
                let mip = bl + if mip_op { b[b.len() - 1] } else { 0 };
                let ext = |m1: u32| ((m1 + 1) >> mip).max(1);
                let mut ok = mip <= ll && x < ext(wm1) && y < ext(hm1);
                if dim == 2 {
                    ok &= z < ext(depth);
                }
                let zk = match layer {
                    Some(l) => {
                        ok &= ba + l < depth + 1;
                        ba + l
                    }
                    None => z,
                };
                let key = (mip, x, y, zk);
                let l = &lanes_in[lane];
                let mut want: Vec<u32> = l.vdata.iter().map(|c| c.v as u32).collect();
                let mut skip = false;
                if exec >> lane & 1 == 1 {
                    let comp16 = |j: usize| (l.vdata[j / 2].v as u32 >> (16 * (j % 2))) & 0xffff;
                    if store {
                        if ok {
                            let mut c = [0u32; 4];
                            for (j, &i) in sel.iter().enumerate() {
                                c[i] = if d16 { comp16(j) } else { l.vdata[j].v as u32 };
                            }
                            let mut v = [0u32; 4];
                            for i in 0..ncomp {
                                v[i] = match (fmt, d16) {
                                    (56, false) => ref_unorm(
                                        ref_to_unorm(f32::from_bits(c[i]) as f64, 8),
                                        8,
                                        F32,
                                    ) as u32,
                                    (56, true) => {
                                        ref_unorm(ref_to_unorm(f16_to_f64(c[i] as u16), 8), 8, F32)
                                            as u32
                                    }
                                    (_, true) => ref_f16_to_f32(c[i] as u16),
                                    _ => c[i],
                                };
                            }
                            tex.insert(key, v);
                        }
                    } else if ok && !tex.contains_key(&key) || (fmt == 56 && d16) {
                        // initial contents are uninterpreted; d16 UNORM8 loads round the
                        // exact quotient (checked in format tests): not compared here
                        skip = true;
                    } else {
                        let stored = tex.get(&key).copied().unwrap_or([0; 4]);
                        let comps: Vec<u32> = sel
                            .iter()
                            .map(|&i| {
                                if !ok {
                                    return 0;
                                }
                                let v = stored[i % ncomp];
                                if d16 { ref_f32_to_f16(v) as u32 } else { v }
                            })
                            .collect();
                        if d16 {
                            for (j, c) in comps.chunks(2).enumerate() {
                                let hi = if c.len() == 2 { c[1] } else { want[j] >> 16 };
                                want[j] = c[0] | hi << 16;
                            }
                        } else {
                            want[..comps.len()].copy_from_slice(&comps);
                        }
                    }
                }
                if skip {
                    continue;
                }
                let g: Vec<u32> = got[lane].iter().map(|c| c.v as u32).collect();
                assert_eq!(
                    g, want,
                    "{name} fmt {fmt} dim {dim} a16 {a16} d16 {d16} dmask {dmask:#x} lane {lane} coords {b:?}"
                );
            }
        }
    }
}

#[test]
fn exports_record() {
    let mut st: MemState<C> = MemState::new(0, Policy::RDNA2);
    let w = WaveIn {
        lanes: 32,
        exec: C::new(32, 0xf0f0_00ff),
        m0: C::u32(0),
    };
    let col = |k: u32| Some((0..32).map(|l| C::u32(k * 100 + l)).collect::<Vec<_>>());
    let f = mem::export::ExpFields {
        target: 0,
        en: 0xf,
        compr: true,
        done: true,
        vm: true,
    };
    mem::export::export(&mut st, &w, &f, [col(0), col(1), col(2), col(3)]);
    let f2 = mem::export::ExpFields {
        target: 33,
        en: 0b0101,
        compr: false,
        done: false,
        vm: false,
    };
    mem::export::export(&mut st, &w, &f2, [col(0), col(1), col(2), col(3)]);
    let e = &st.exports;
    assert_eq!(e[0].target, mem::export::Target::Mrt(0));
    assert_eq!(e[0].data[0].as_ref().unwrap()[5].v, 5);
    assert_eq!(e[0].data[1].as_ref().unwrap()[5].v, 105);
    assert!(e[0].data[2].is_none() && e[0].data[3].is_none());
    assert_eq!(e[1].target, mem::export::Target::Param(1));
    assert!(
        e[1].data[0].is_some()
            && e[1].data[1].is_none()
            && e[1].data[2].is_some()
            && e[1].data[3].is_none()
    );
    assert_eq!(e[1].exec.v, 0xf0f0_00ff);
}

// ---------------------------------------------------------------------------
// Format loads and stores through buffers, field by field against the reference
// conversions above. u32::MAX marks "a NaN" (payload rules are fp's, tested there).

fn ref_fields(fmt: u32) -> Vec<u32> {
    match fmt {
        1..=6 => vec![8],
        7..=13 => vec![16],
        14..=19 => vec![8, 8],
        20..=22 => vec![32],
        23..=29 => vec![16, 16],
        36 => vec![11, 11, 10],
        43 => vec![10, 11, 11],
        44 | 45 | 48 | 49 => vec![2, 10, 10, 10],
        50..=55 => vec![10, 10, 10, 2],
        56..=61 => vec![8, 8, 8, 8],
        62..=64 => vec![32, 32],
        65..=71 => vec![16, 16, 16, 16],
        72..=74 => vec![32, 32, 32],
        _ => vec![32, 32, 32, 32],
    }
}

fn f64_to_out(v: f64, d16: bool) -> u32 {
    if v.is_nan() {
        return u32::MAX;
    }
    let b = (v as f32).to_bits();
    if d16 {
        // integer → f16 (SCALED d16 loads): nearest even, not measured
        let mut li = false;
        let t: Half = Single::from_bits(b as u128)
            .convert_r(Round::NearestTiesToEven, &mut li)
            .value;
        t.to_bits() as u32
    } else {
        b
    }
}

fn ref_decode_field(num: format::Num, w: u32, c: u128, d16: bool) -> u32 {
    use format::Num::*;
    let fm = if d16 { F16 } else { F32 };
    let sx = ((c << (128 - w)) as i128) >> (128 - w);
    match num {
        Unorm => ref_unorm(c, w, fm) as u32,
        Snorm => ref_snorm(c, w, fm) as u32,
        Uint => {
            if d16 {
                c.min(0xffff) as u32
            } else {
                c as u32
            }
        }
        Sint => {
            (if d16 { sx.clamp(-32768, 32767) } else { sx } as u32)
                & if d16 { 0xffff } else { u32::MAX }
        }
        Uscaled => f64_to_out(c as f64, d16),
        Sscaled => f64_to_out(sx as f64, d16),
        Float => match w {
            32 => {
                if d16 {
                    ref_f32_to_f16(c as u32) as u32
                } else {
                    c as u32
                }
            }
            16 => {
                if d16 {
                    c as u32
                } else {
                    ref_f16_to_f32(c as u16)
                }
            }
            _ => {
                let mb = w - 5;
                let m = c as u32 & ((1 << mb) - 1);
                if c as u32 >> mb == 31 && m != 0 {
                    if d16 {
                        0x7c00 | m << (10 - mb)
                    } else {
                        0x7f80_0000 | m << (23 - mb)
                    }
                } else {
                    f64_to_out(small_float_val(c as u32, w), d16)
                }
            }
        },
    }
}

fn ref_encode_field(num: format::Num, w: u32, x: u32, d16: bool) -> u128 {
    use format::Num::*;
    let v = in_val(x, d16);
    let m = (1u128 << w) - 1;
    let ix = if d16 {
        x as u16 as i16 as i64
    } else {
        x as i32 as i64
    };
    let ux = if d16 { x as u16 as u64 } else { x as u64 };
    match num {
        Unorm => ref_to_unorm(v, w),
        Snorm => ref_to_snorm(v, w),
        Uint => (ux as u128).min(m),
        Sint => (ix.clamp(-(1 << (w - 1)), (1 << (w - 1)) - 1) as u128) & m,
        // measured: SCALED stores convert as NORM
        Uscaled => ref_to_unorm(v, w),
        Sscaled => ref_to_snorm(v, w),
        Float => match w {
            32 => {
                if d16 {
                    ref_f16_to_f32(x as u16) as u128
                } else {
                    x as u128
                }
            }
            16 => {
                if d16 {
                    x as u128 & 0xffff
                } else {
                    ref_f32_to_f16(x) as u128
                }
            }
            _ => ref_to_small_float(x, d16, w) as u128,
        },
    }
}

#[test]
fn buffer_format_loads_stores() {
    let mut r = Rng(0xf0f0);
    let known = format::known();
    for _ in 0..n_or(20_000) {
        let lanes = 4u32;
        let mut st: MemState<C> = MemState::new(0, Policy::RDNA2);
        let typed = r.below(3) == 0;
        let fmt = known[r.below(known.len() as u64) as usize];
        let info = format::info(fmt).unwrap();
        let store = r.below(2) == 0;
        let d16 = r.below(3) == 0;
        let hi = d16 && !typed && r.below(4) == 0;
        let comps = if hi { 1 } else { 1 + r.below(4) as usize };
        let xyzw = ["x", "xy", "xyz", "xyzw"][comps - 1];
        let name: &'static str = Box::leak(
            format!(
                "{}buffer_{}_format_{}{}",
                if typed { "t" } else { "" },
                if store { "store" } else { "load" },
                if hi {
                    "d16_hi_"
                } else if d16 {
                    "d16_"
                } else {
                    ""
                },
                xyzw
            )
            .into_boxed_str(),
        );
        let sels = [0u32, 1, 4, 5, 6, 7];
        let dst_sel: [u32; 4] = std::array::from_fn(|_| sels[r.below(6) as usize]);
        let vfmt = if typed { 4 + r.below(70) as u32 } else { fmt };
        let nr = r.below(80);
        let base = 0x4000u64;
        let rs = [
            C::u32(base as u32),
            C::u32(0),
            C::u32(nr as u32),
            C::u32(
                dst_sel[0]
                    | dst_sel[1] << 3
                    | dst_sel[2] << 6
                    | dst_sel[3] << 9
                    | vfmt << 12
                    | 3 << 28,
            ),
        ];
        let f = buffer::BufFields {
            offen: true,
            format: typed.then_some(fmt as u8),
            ..Default::default()
        };
        let nd = buffer::vdata_dwords(name, &f).unwrap();
        let lanes_in: Vec<buffer::BufLane<C>> = (0..lanes)
            .map(|_| buffer::BufLane {
                vaddr: vec![C::u32(info.bytes * r.below(6) as u32)],
                vdata: (0..nd)
                    .map(|_| {
                        let x = r.next() as u32;
                        // mostly in-range floats for the norm formats
                        C::u32(if r.below(2) == 0 {
                            if d16 {
                                (x & 0xbfff) | (x & 0x3c00) >> 1
                            } else {
                                x & 0xbf7f_ffff
                            }
                        } else {
                            x
                        })
                    })
                    .collect(),
            })
            .collect();
        let w = WaveIn {
            lanes,
            exec: C::new(lanes, 0xf),
            m0: C::u32(0),
        };
        let got = buffer::buffer(&mut st, &w, name, &f, &rs, &C::u32(0), &lanes_in).unwrap();
        let cw = if d16 { 16 } else { 32 };
        for lane in 0..lanes as usize {
            let l = &lanes_in[lane];
            let off = l.vaddr[0].v as u64;
            let oob = off + info.bytes as u64 > nr;
            let a = base + off;
            let widths = ref_fields(fmt);
            if store {
                let overwritten = lanes_in[lane + 1..]
                    .iter()
                    .any(|o| o.vaddr[0].v == l.vaddr[0].v);
                if oob || overwritten {
                    continue;
                }
                // measured two-component routing through a V#: (x, y) when
                // DST_SEL_Y = Y and DST_SEL_Z is 0 or 1, else (x, w); MTBUF (x, y)
                let route_w = !typed && widths.len() == 2 && !(dst_sel[1] == 5 && dst_sel[2] <= 1);
                let comp = |i: usize| -> u32 {
                    let i = if route_w && i == 1 { 3 } else { i };
                    if i >= comps {
                        0
                    } else if !d16 {
                        l.vdata[i].v as u32
                    } else if hi {
                        l.vdata[0].v as u32 >> 16
                    } else {
                        (l.vdata[i / 2].v as u32 >> (16 * (i % 2))) & 0xffff
                    }
                };
                let mut lo = 0;
                for (i, &wb) in widths.iter().enumerate() {
                    let want = ref_encode_field(info.num, wb, comp(i), d16);
                    let raw = (0..info.bytes as u64).fold(0u128, |acc, b| {
                        acc | (st.global.read_byte(&C::new(64, (a + b) as u128)).v << (8 * b))
                    });
                    let g = raw >> lo & ((1u128 << wb) - 1);
                    lo += wb;
                    assert_eq!(g, want, "{name} fmt {fmt} comp {i} in {:#x}", comp(i));
                }
            } else {
                let raw = rd(&HashMap::new(), a, (info.bytes as u64).min(8)) as u128
                    | if info.bytes > 8 {
                        (rd(&HashMap::new(), a + 8, info.bytes as u64 - 8) as u128) << 64
                    } else {
                        0
                    };
                let mut dec = [0u32; 4];
                let mut lo = 0;
                for (i, &wb) in widths.iter().enumerate() {
                    dec[i] = ref_decode_field(info.num, wb, raw >> lo & ((1u128 << wb) - 1), d16);
                    lo += wb;
                }
                let one = if info.num.is_int() {
                    1
                } else if d16 {
                    0x3c00
                } else {
                    0x3f80_0000
                };
                for i in widths.len()..4 {
                    dec[i] = dec[i % widths.len()];
                }
                let val: Vec<u32> = (0..4)
                    .map(|i| {
                        if typed {
                            return if oob {
                                0
                            } else if i < widths.len() {
                                dec[i]
                            } else {
                                0
                            };
                        }
                        match dst_sel[i] {
                            1 => one,
                            0 => 0,
                            s if oob => {
                                let _ = s;
                                0
                            }
                            s => dec[(s - 4) as usize],
                        }
                    })
                    .collect();
                let mut want: Vec<u32> = l.vdata.iter().map(|c| c.v as u32).collect();
                if !d16 {
                    want[..comps].copy_from_slice(&val[..comps]);
                } else if hi {
                    want[0] = want[0] & 0xffff | val[0] << 16;
                } else {
                    for j in 0..comps.div_ceil(2) {
                        let h = if 2 * j + 1 < comps {
                            val[2 * j + 1]
                        } else {
                            want[j] >> 16
                        };
                        want[j] = val[2 * j] | h << 16;
                    }
                }
                let _ = cw;
                let g: Vec<u32> = got[lane].iter().map(|c| c.v as u32).collect();
                assert_eq!(
                    g, want,
                    "{name} fmt {fmt} sel {dst_sel:?} off {off} nr {nr} raw {raw:#x}"
                );
            }
        }
    }
}

#[test]
fn image_atomics() {
    let mut r = Rng(606);
    let ops = [
        "image_atomic_add",
        "image_atomic_cmpswap",
        "image_atomic_or",
        "image_atomic_umax",
        "image_atomic_umin",
        "image_atomic_swap",
        "image_atomic_smin",
    ];
    for _ in 0..n_or(2000) {
        let lanes = 32u32;
        let mut st: MemState<C> = MemState::new(0, Policy::RDNA2);
        let t = tsharp_words(0x9900, 20, 3, 3, 0, 0, 0, 0, [4, 5, 6, 7]);
        let mut tex: HashMap<(u32, u32), u32> = HashMap::new();
        // initialise every texel with a store so the values are known
        let f = mem::image::ImgFields {
            dmask: 1,
            dim: 1,
            unorm: true,
            ..Default::default()
        };
        let init: Vec<mem::image::ImgLane<C>> = (0..16u32)
            .map(|i| mem::image::ImgLane {
                addr: vec![C::u32(i % 4), C::u32(i / 4)],
                vdata: vec![C::u32(r.below(50) as u32)],
            })
            .chain((16..32).map(|_| mem::image::ImgLane {
                addr: vec![C::u32(9), C::u32(9)],
                vdata: vec![C::u32(0)],
            }))
            .collect();
        let w = WaveIn {
            lanes,
            exec: C::new(32, 0xffff),
            m0: C::u32(0),
        };
        mem::image::image(&mut st, &w, "image_store", &f, &t, None, &init).unwrap();
        for (i, l) in init.iter().enumerate().take(16) {
            tex.insert((i as u32 % 4, i as u32 / 4), l.vdata[0].v as u32);
        }
        for _ in 0..4 {
            let name = ops[r.below(ops.len() as u64) as usize];
            let cmp = name.contains("cmpswap");
            let glc = r.below(2) == 0;
            let f = mem::image::ImgFields {
                dmask: if cmp { 3 } else { 1 },
                dim: 1,
                glc,
                unorm: true,
                ..Default::default()
            };
            let exec = r.next() as u32;
            let lanes_in: Vec<mem::image::ImgLane<C>> = (0..lanes)
                .map(|_| mem::image::ImgLane {
                    addr: vec![C::u32(r.below(5) as u32), C::u32(r.below(4) as u32)],
                    vdata: (0..1 + cmp as usize)
                        .map(|_| C::u32(r.below(50) as u32))
                        .collect(),
                })
                .collect();
            let w = WaveIn {
                lanes,
                exec: C::new(32, exec as u128),
                m0: C::u32(0),
            };
            let got = mem::image::image(&mut st, &w, name, &f, &t, None, &lanes_in).unwrap();
            for lane in 0..lanes as usize {
                let l = &lanes_in[lane];
                let (x, y) = (l.addr[0].v as u32, l.addr[1].v as u32);
                let d: Vec<u32> = l.vdata.iter().map(|c| c.v as u32).collect();
                let mut want = d.clone();
                if exec >> lane & 1 == 1 {
                    let ok = x < 4 && y < 4;
                    let old = if ok { tex[&(x, y)] } else { 0 };
                    let new = match name {
                        "image_atomic_add" => old.wrapping_add(d[0]),
                        "image_atomic_cmpswap" => {
                            if old == d[1] {
                                d[0]
                            } else {
                                old
                            }
                        }
                        "image_atomic_or" => old | d[0],
                        "image_atomic_umax" => old.max(d[0]),
                        "image_atomic_umin" => old.min(d[0]),
                        "image_atomic_swap" => d[0],
                        _ => (old as i32).min(d[0] as i32) as u32,
                    };
                    if ok {
                        tex.insert((x, y), new);
                    }
                    if glc {
                        want[0] = old;
                    }
                }
                let g: Vec<u32> = got[lane].iter().map(|c| c.v as u32).collect();
                assert_eq!(g, want, "{name} lane {lane} ({x},{y})");
            }
        }
    }
}
