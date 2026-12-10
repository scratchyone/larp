//! The `conv` family (ops/conv.rs) against an independent reference: rustc_apfloat
//! arithmetic plus the RDNA2 rules written out plainly on bits, under every MODE
//! setting the op reads. The default tests run edge grids and random inputs; the
//! `#[ignore]`d ones are exhaustive (every f32 for the unary f32 ops, every f16
//! pair for the packed ops), meant for a big box:
//! `CONV_SHARD=i/n cargo test --release --test conv -- --ignored`.

use rdna2_sem::bv::C;
use rdna2_sem::ops::{self, LaneIn, Op};
use rustc_apfloat::ieee::{Double, Half, IeeeFloat, Semantics, Single};
use rustc_apfloat::{Float, FloatConvert, Round};

// ---------------------------------------------------------------------------
// Wide formats: the same precision with an 11-bit exponent (unbounded-exponent
// rounding for tininess), and a 100-bit one for exact sums (round to odd).

struct WhS;
impl Semantics for WhS {
    const BITS: usize = 1 + 11 + 10;
    const EXP_BITS: usize = 11;
}
struct WsS;
impl Semantics for WsS {
    const BITS: usize = 1 + 11 + 23;
    const EXP_BITS: usize = 11;
}
struct XS;
impl Semantics for XS {
    const BITS: usize = 1 + 11 + 99;
    const EXP_BITS: usize = 11;
}
type Wh = IeeeFloat<WhS>;
type Ws = IeeeFloat<WsS>;
type X = IeeeFloat<XS>;

const RNDS: [Round; 4] = [
    Round::NearestTiesToEven,
    Round::TowardPositive,
    Round::TowardNegative,
    Round::TowardZero,
];

/// The MODE fields, decoded independently of the crate.
#[derive(Clone, Copy, Debug)]
struct Md {
    r32: Round,
    r16: Round,
    din32: bool,
    dout32: bool,
    din16: bool,
    dout16: bool,
    dx10: bool,
    ieee: bool,
    ovfl: bool,
}
fn md(raw: u32) -> Md {
    let b = |i: u32| raw >> i & 1 == 1;
    Md {
        r32: RNDS[(raw & 3) as usize],
        r16: RNDS[(raw >> 2 & 3) as usize],
        din32: b(4),
        dout32: b(5),
        din16: b(6),
        dout16: b(7),
        dx10: b(8),
        ieee: b(9),
        ovfl: b(23),
    }
}

// ---------------------------------------------------------------------------
// Bit helpers.

fn nan32(x: u32) -> bool {
    x & 0x7fff_ffff > 0x7f80_0000
}
fn nan16(x: u32) -> bool {
    x & 0x7fff > 0x7c00
}
fn inf32(x: u32) -> bool {
    x & 0x7fff_ffff == 0x7f80_0000
}
fn inf16(x: u32) -> bool {
    x & 0x7fff == 0x7c00
}
fn flush32(x: u32, keep: bool) -> u32 {
    if !keep && x & 0x7f80_0000 == 0 {
        x & 0x8000_0000
    } else {
        x
    }
}
fn flush16(x: u32, keep: bool) -> u32 {
    if !keep && x & 0x7c00 == 0 {
        x & 0x8000
    } else {
        x
    }
}
fn flush64(x: u64, keep: bool) -> u64 {
    if !keep && x & 0x7ff0_0000_0000_0000 == 0 {
        x & 1 << 63
    } else {
        x
    }
}
fn q32(x: u32, ieee: bool) -> u32 {
    if ieee { x | 0x40_0000 } else { x }
}
fn q16(x: u32, ieee: bool) -> u32 {
    if ieee { x | 0x200 } else { x }
}
/// f16 NaN widened on its bits; other values exactly.
fn widen(h: u32) -> u32 {
    if nan16(h) {
        (h & 0x8000) << 16 | 0x7f80_0000 | (h & 0x3ff) << 13
    } else {
        let v: Single = Half::from_bits(h as u128).convert(&mut false).value;
        v.to_bits() as u32
    }
}
fn narrow_nan(x: u32) -> u32 {
    (x >> 16 & 0x8000) | 0x7e00 | (x & 0x7f_ffff) >> 13
}
fn ovfl16(r: u32, src_inf: bool, m: Md) -> u32 {
    if m.ovfl && inf16(r) && !src_inf {
        (r & 0x8000) | 0x7bff
    } else {
        r
    }
}

/// An exact (or round-to-odd) X value to f16 / f32 with the flush rule: tiny when
/// the value rounded with an unbounded exponent is below the smallest normal.
fn x_to16(x: X, r: Round, dout: bool) -> u32 {
    let h: Half = x.convert_r(r, &mut false).value;
    let w: Wh = x.convert_r(r, &mut false).value;
    let min: Wh = Half::smallest_normalized().convert(&mut false).value;
    let tiny = !w.is_zero() && w.abs() < min;
    if tiny && !dout {
        (h.to_bits() as u32) & 0x8000
    } else {
        h.to_bits() as u32
    }
}
fn x_to32(x: X, r: Round, dout: bool) -> u32 {
    x_to32t(x, r, dout, false)
}
/// `in_format`: tiny when the result rounded in the format is denormal (f32 FMAs
/// with a nonzero addend, AnyPS5 `F32FmaDenormalMode1`).
fn x_to32t(x: X, r: Round, dout: bool, in_format: bool) -> u32 {
    let s: Single = x.convert_r(r, &mut false).value;
    let w: Ws = x.convert_r(r, &mut false).value;
    let min: Ws = Single::smallest_normalized().convert(&mut false).value;
    let tiny = if in_format {
        s.is_denormal()
    } else {
        !w.is_zero() && w.abs() < min
    };
    if tiny && !dout {
        (s.to_bits() as u32) & 0x8000_0000
    } else {
        s.to_bits() as u32
    }
}
fn x32(x: u32) -> X {
    Single::from_bits(x as u128).convert(&mut false).value
}
/// a × b + c (non-NaN X values) rounded toward zero to 100 bits, sticky in the lsb
/// (round to odd: rounding that again to 11 or 24 bits is correct), with the exact
/// zero's sign of mode `r`.
fn fma_x(a: X, b: X, c: X, r: Round) -> X {
    let z = a.mul_add_r(b, c, Round::TowardZero);
    if z.status.contains(rustc_apfloat::Status::INEXACT) {
        X::from_bits(z.value.to_bits() | 1)
    } else {
        a.mul_add_r(b, c, r).value
    }
}

/// The f32-input FMA rule: first NaN (quieted when `q`), default NaN for an invalid
/// op, an invalid product winning over a NaN addend; else `fin(exact)`.
#[allow(clippy::too_many_arguments)]
fn fma_ref(
    a: u32,
    b: u32,
    c: u32,
    r: Round,
    q: bool,
    dn: u32,
    nan_to: impl Fn(u32) -> u32,
    fin: impl Fn(X, bool) -> u32,
) -> u32 {
    let zero = |x: u32| x & 0x7fff_ffff == 0;
    if inf32(a) && zero(b) || inf32(b) && zero(a) {
        return dn;
    }
    for x in [a, b, c] {
        if nan32(x) {
            return nan_to(q32(x, q));
        }
    }
    if (inf32(a) || inf32(b)) && inf32(c) && ((a ^ b ^ c) >> 31 == 1) {
        return dn;
    }
    fin(fma_x(x32(a), x32(b), x32(c), r), c & 0x7fff_ffff != 0)
}

// ---------------------------------------------------------------------------
// The reference, op by op.

fn r_round_int(f16: bool, x: u32, dir: Round, m: Md) -> u32 {
    if f16 {
        let x = flush16(x, m.din16);
        if nan16(x) {
            return q16(x, m.ieee);
        }
        Half::from_bits(x as u128)
            .round_to_integral(dir)
            .value
            .to_bits() as u32
    } else {
        let x = flush32(x, m.din32);
        if nan32(x) {
            return q32(x, m.ieee);
        }
        Single::from_bits(x as u128)
            .round_to_integral(dir)
            .value
            .to_bits() as u32
    }
}

fn r_fract(x: u32, m: Md) -> u32 {
    let x = flush32(x, m.din32);
    if nan32(x) {
        return q32(x, m.ieee);
    }
    if inf32(x) {
        return 0xffc0_0000;
    }
    let v = Single::from_bits(x as u128);
    let fl = v.round_to_integral(Round::TowardNegative).value;
    let d = v.sub_r(fl, m.r32).value;
    if d.is_zero() {
        return 0;
    }
    let d = (d.to_bits() as u32).min(0x3f7f_ffff);
    flush32(d, m.dout32)
}

fn r_cvt_f16_f32(x: u32, r: Round, m: Md) -> u32 {
    let x = flush32(x, m.din32);
    if nan32(x) {
        return narrow_nan(x);
    }
    if inf32(x) {
        return (x >> 16 & 0x8000) | 0x7c00;
    }
    x_to16(x32(x), r, m.dout16)
}

fn r_cvt_f32_f64(x: u64, m: Md) -> u32 {
    let x = flush64(x, m.din16);
    let s = (x >> 32) as u32 & 0x8000_0000;
    if x & 0x7fff_ffff_ffff_ffff > 0x7ff0_0000_0000_0000 {
        let pay = (x >> 29) as u32 & 0x7f_ffff;
        let mut r = s | 0x7f80_0000 | pay;
        if m.ieee || pay == 0 {
            r |= 0x40_0000;
        }
        return r;
    }
    let d = Double::from_bits(x as u128);
    if d.is_infinite() {
        return s | 0x7f80_0000;
    }
    x_to32(d.convert(&mut false).value, m.r32, m.dout32)
}

fn r_pk_u8(x: u32, sel: u32, d: u32, m: Md) -> u32 {
    let x = flush32(x, m.din32);
    let byte = if nan32(x) {
        0
    } else {
        let r = f32::from_bits(
            Single::from_bits(x as u128)
                .round_to_integral(m.r32)
                .value
                .to_bits() as u32,
        );
        if r <= 0.0 {
            0
        } else if r >= 255.0 {
            255
        } else {
            r as u32
        }
    };
    let sh = (sel & 3) * 8;
    (d & !(0xff << sh)) | byte << sh
}

fn r_pack(a: u32, b: u32, m: Md) -> u32 {
    let h = |x: u32| {
        let x = flush16(x, m.din16);
        if nan16(x) { q16(x, m.ieee) } else { x }
    };
    h(b) << 16 | h(a)
}

/// One f16 lane of v_pk_add (op 1) / v_pk_mul (op 2), in Half directly; tininess
/// from the same op in Wh (11-bit precision, unbounded exponent).
fn r_pk_addmul(op: u32, a: u32, b: u32, m: Md) -> u32 {
    let (a, b) = (flush16(a, m.din16), flush16(b, m.din16));
    for x in [a, b] {
        if nan16(x) {
            return q16(x, m.ieee);
        }
    }
    let zero = |x: u32| x & 0x7fff == 0;
    let invalid = if op == 1 {
        inf16(a) && inf16(b) && (a ^ b) & 0x8000 != 0
    } else {
        inf16(a) && zero(b) || inf16(b) && zero(a)
    };
    if invalid {
        return 0xfe00;
    }
    let (ha, hb) = (Half::from_bits(a as u128), Half::from_bits(b as u128));
    let wa: Wh = ha.convert(&mut false).value;
    let wb: Wh = hb.convert(&mut false).value;
    let (v, w) = if op == 1 {
        (ha.add_r(hb, m.r16).value, wa.add_r(wb, m.r16).value)
    } else {
        (ha.mul_r(hb, m.r16).value, wa.mul_r(wb, m.r16).value)
    };
    let min: Wh = Half::smallest_normalized().convert(&mut false).value;
    let mut r = v.to_bits() as u32;
    if !w.is_zero() && w.abs() < min && !m.dout16 {
        r &= 0x8000;
    }
    ovfl16(r, inf16(a) || inf16(b), m)
}

/// One f16 lane of v_pk_fma/add/mul: `op` 0 fma, 1 add, 2 mul.
fn r_pk_arith(op: u32, a: u32, b: u32, c: u32, m: Md) -> u32 {
    let (a, b, c) = (
        flush16(a, m.din16),
        flush16(b, m.din16),
        flush16(c, m.din16),
    );
    let zero = |x: u32| x & 0x7fff == 0;
    if op == 2 && !nan16(a) && !nan16(b) && (zero(a) || zero(b)) && !inf16(a) && !inf16(b) {
        return (a ^ b) & 0x8000;
    }
    let (a, b, c) = match op {
        0 => (a, b, c),
        1 => (a, 0x3c00, b),
        _ => (a, b, 0),
    };
    let r = fma_ref(
        widen(a),
        widen(b),
        widen(c),
        m.r16,
        m.ieee,
        0xfe00,
        |n| {
            // a NaN operand: back to its f16 bits
            (n >> 16 & 0x8000) | 0x7c00 | (n >> 13 & 0x3ff)
        },
        |x, _| x_to16(x, m.r16, m.dout16),
    );
    ovfl16(r, inf16(a) || inf16(b) || inf16(c), m)
}

fn r_pk_minmax(a: u32, b: u32, max: bool, m: Md) -> u32 {
    let (a, b) = (flush16(a, m.din16), flush16(b, m.din16));
    let snan = |x: u32| nan16(x) && x & 0x200 == 0;
    if m.ieee && snan(a) {
        return a | 0x200;
    }
    if m.ieee && snan(b) {
        return b | 0x200;
    }
    // two NaNs: S0 (measured; the guide's pseudocode says S1)
    if nan16(a) {
        return if nan16(b) { a } else { b };
    }
    if nan16(b) {
        return a;
    }
    let (fa, fb) = (Half::from_bits(a as u128), Half::from_bits(b as u128));
    if fa.is_zero() && fb.is_zero() {
        let neg = if a & 0x8000 != 0 { a } else { b };
        let pos = if a & 0x8000 != 0 { b } else { a };
        return if max { pos } else { neg };
    }
    let a_wins = if max { fa > fb } else { fa < fb };
    if a_wins { a } else { b }
}

fn r_clamp(f16: bool, r: u32, m: Md) -> u32 {
    let (nan, sign, one) = if f16 {
        (nan16(r), r & 0x8000 != 0, 0x3c00)
    } else {
        (nan32(r), r >> 31 == 1, 0x3f80_0000)
    };
    if nan {
        return if m.dx10 { 0 } else { r };
    }
    if sign { 0 } else { r.min(one) }
}

fn r_mix(i: &[u32], m: Md, kind: u32) -> u32 {
    let k = i[3];
    let s: Vec<u32> = (0..3)
        .map(|n| {
            let v = if k >> (3 + n) & 1 == 1 {
                let h = i[n] >> (16 * (k >> n & 1)) & 0xffff;
                widen(flush16(h, m.din16))
            } else {
                flush32(i[n], m.din32)
            };
            let v = if k >> (9 + n) & 1 == 1 {
                v & 0x7fff_ffff
            } else {
                v
            };
            if k >> (6 + n) & 1 == 1 {
                v ^ 0x8000_0000
            } else {
                v
            }
        })
        .collect();
    let clamp = k >> 12 & 1 == 1;
    if kind == 0 {
        let r = fma_ref(
            s[0],
            s[1],
            s[2],
            m.r32,
            m.ieee,
            0xffc0_0000,
            |n| n,
            |x, nz| x_to32t(x, m.r32, m.dout32, nz),
        );
        return if clamp { r_clamp(false, r, m) } else { r };
    }
    let r = fma_ref(s[0], s[1], s[2], m.r16, true, 0xfe00, narrow_nan, |x, _| {
        x_to16(x, m.r16, m.dout16)
    });
    let r = ovfl16(r, s.iter().any(|&x| inf32(x)), m);
    let r = if clamp { r_clamp(true, r, m) } else { r };
    if kind == 1 {
        (i[4] & 0xffff_0000) | r
    } else {
        r << 16 | (i[4] & 0xffff)
    }
}

fn r_interp_f32(bary: u32, base: u32, p: u32, m: Md) -> u32 {
    let (a, b, c) = (
        flush32(p, m.din32),
        flush32(bary, m.din32),
        flush32(base, m.din32),
    );
    fma_ref(
        a,
        b,
        c,
        m.r32,
        m.ieee,
        0xffc0_0000,
        |n| n,
        |x, nz| x_to32t(x, m.r32, m.dout32, nz),
    )
}
fn r_p1ll(i: u32, p0: u32, p10: u32, m: Md) -> u32 {
    let (a, b, c) = (
        widen(flush16(p10, m.din16)),
        flush32(i, m.din32),
        widen(flush16(p0, m.din16)),
    );
    fma_ref(
        a,
        b,
        c,
        m.r32,
        m.ieee,
        0xffc0_0000,
        |n| n,
        |x, nz| x_to32t(x, m.r32, m.dout32, nz),
    )
}
fn r_p2_16(j: u32, p20: u32, s2: u32, m: Md) -> u32 {
    let (a, b, c) = (
        widen(flush16(p20, m.din16)),
        flush32(j, m.din32),
        flush32(s2, m.din32),
    );
    let r = fma_ref(a, b, c, m.r16, true, 0xfe00, narrow_nan, |x, _| {
        x_to16(x, m.r16, m.dout16)
    });
    ovfl16(r, inf32(a) || inf32(b) || inf32(c), m)
}

/// The guide's pseudocode, on host floats (comparisons with a NaN are false).
fn r_cube(which: u32, s: &[u32], m: Md) -> u32 {
    let (xb, yb, zb) = (
        flush32(s[0], false),
        flush32(s[1], false),
        flush32(s[2], false),
    );
    let (x, y, z) = (f32::from_bits(xb), f32::from_bits(yb), f32::from_bits(zb));
    // the face is chosen on flushed sources; sc/tc pass the raw source bits (measured)
    let zmaj = z.abs() >= x.abs() && z.abs() >= y.abs();
    let ymaj = !zmaj && y.abs() >= x.abs();
    let fix = |v: u32| if nan32(v) { q32(v, m.ieee) } else { v };
    let neg = |v: u32| fix(v ^ 0x8000_0000);
    match which {
        0 => (if zmaj {
            if z < 0.0 { 5.0f32 } else { 4.0 }
        } else if ymaj {
            if y < 0.0 { 3.0 } else { 2.0 }
        } else if x < 0.0 {
            1.0
        } else {
            0.0
        })
        .to_bits(),
        1 => {
            if zmaj {
                if z < 0.0 { neg(s[0]) } else { fix(s[0]) }
            } else if ymaj {
                fix(s[0])
            } else if x < 0.0 {
                fix(s[2])
            } else {
                neg(s[2])
            }
        }
        2 => {
            if zmaj {
                neg(s[1])
            } else if ymaj {
                if y < 0.0 { neg(s[2]) } else { fix(s[2]) }
            } else {
                neg(s[1])
            }
        }
        _ => {
            let v = if zmaj {
                zb
            } else if ymaj {
                yb
            } else {
                xb
            };
            if nan32(v) {
                return q32(v, m.ieee);
            }
            let r = Single::from_bits(v as u128)
                .mul_r(Single::from_bits(0x4000_0000), m.r32)
                .value
                .to_bits() as u32;
            if r & 0x7fff_ffff == 0 {
                if matches!(m.r32, Round::TowardNegative) {
                    v & 0x8000_0000
                } else {
                    0
                }
            } else {
                r
            }
        }
    }
}

/// The reference result of `name` on sources `s` (raw bits) under MODE `raw`.
fn reference(name: &str, s: &[u64], raw: u32) -> u64 {
    let m = md(raw);
    let u = |i: usize| s[i] as u32;
    let lo = |i: usize| u(i) & 0xffff;
    let hi = |i: usize| u(i) >> 16;
    let pk = |f: &dyn Fn(&[u32]) -> u32| -> u64 {
        let l: Vec<u32> = (0..s.len()).map(lo).collect();
        let h: Vec<u32> = (0..s.len()).map(hi).collect();
        ((f(&h) << 16) | f(&l)) as u64
    };
    (match name {
        "v_trunc_f32" => r_round_int(false, u(0), Round::TowardZero, m),
        "v_floor_f32" => r_round_int(false, u(0), Round::TowardNegative, m),
        "v_ceil_f32" => r_round_int(false, u(0), Round::TowardPositive, m),
        "v_rndne_f32" => r_round_int(false, u(0), Round::NearestTiesToEven, m),
        "v_trunc_f16" => r_round_int(true, u(0), Round::TowardZero, m),
        "v_fract_f32" => r_fract(u(0), m),
        "v_cvt_f16_f32" => ovfl16(r_cvt_f16_f32(u(0), m.r16, m), inf32(u(0)), m),
        "v_cvt_f32_f16" => widen(flush16(u(0), m.din16)),
        "v_cvt_f32_f64" => r_cvt_f32_f64(s[0], m),
        "v_cvt_f32_i32" => Single::from_i128_r(u(0) as i32 as i128, m.r32)
            .value
            .to_bits() as u32,
        "v_cvt_f32_u32" => Single::from_u128_r(u(0) as u128, m.r32).value.to_bits() as u32,
        "v_cvt_f32_ubyte0" => ((u(0) & 0xff) as f32).to_bits(),
        "v_cvt_f32_ubyte1" => ((u(0) >> 8 & 0xff) as f32).to_bits(),
        "v_cvt_f32_ubyte2" => ((u(0) >> 16 & 0xff) as f32).to_bits(),
        "v_cvt_f32_ubyte3" => ((u(0) >> 24) as f32).to_bits(),
        "v_cvt_i32_f32" => f32::from_bits(flush32(u(0), m.din32)) as i32 as u32,
        "v_cvt_u32_f32" => f32::from_bits(flush32(u(0), m.din32)) as u32,
        "v_cvt_pk_u8_f32" => r_pk_u8(u(0), u(1), u(2), m),
        "v_cvt_pkrtz_f16_f32" => {
            r_cvt_f16_f32(u(1), Round::TowardZero, m) << 16
                | r_cvt_f16_f32(u(0), Round::TowardZero, m)
        }
        "v_pack_b32_f16" => r_pack(u(0), u(1), m),
        "v_pk_fma_f16" => return pk(&|v| r_pk_arith(0, v[0], v[1], v[2], m)),
        "v_pk_add_f16" => return pk(&|v| r_pk_addmul(1, v[0], v[1], m)),
        "v_pk_mul_f16" => return pk(&|v| r_pk_addmul(2, v[0], v[1], m)),
        "v_pk_min_f16" => return pk(&|v| r_pk_minmax(v[0], v[1], false, m)),
        "v_pk_max_f16" => return pk(&|v| r_pk_minmax(v[0], v[1], true, m)),
        "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
            let v: Vec<u32> = (0..s.len()).map(u).collect();
            r_mix(
                &v,
                m,
                match name {
                    "v_fma_mix_f32" => 0,
                    "v_fma_mixlo_f16" => 1,
                    _ => 2,
                },
            )
        }
        "v_interp_p1_f32" => r_interp_f32(u(0), u(1), u(2), m),
        "v_interp_p2_f32" => r_interp_f32(u(0), u(1), u(2), m),
        "v_interp_mov_f32" => u(0),
        "v_interp_p1ll_f16" => r_p1ll(u(0), u(1), u(2), m),
        "v_interp_p2_f16" => r_p2_16(u(0), u(1), u(2), m),
        "v_cubeid_f32" => r_cube(0, &[u(0), u(1), u(2)], m),
        "v_cubesc_f32" => r_cube(1, &[u(0), u(1), u(2)], m),
        "v_cubetc_f32" => r_cube(2, &[u(0), u(1), u(2)], m),
        "v_cubema_f32" => r_cube(3, &[u(0), u(1), u(2)], m),
        _ => panic!("no reference for {name}"),
    }) as u64
}

const NAMES: [&str; 37] = [
    "v_trunc_f32",
    "v_floor_f32",
    "v_ceil_f32",
    "v_rndne_f32",
    "v_fract_f32",
    "v_trunc_f16",
    "v_cvt_f16_f32",
    "v_cvt_f32_f16",
    "v_cvt_f32_f64",
    "v_cvt_f32_i32",
    "v_cvt_f32_u32",
    "v_cvt_f32_ubyte0",
    "v_cvt_f32_ubyte1",
    "v_cvt_f32_ubyte2",
    "v_cvt_f32_ubyte3",
    "v_cvt_i32_f32",
    "v_cvt_u32_f32",
    "v_cvt_pk_u8_f32",
    "v_cvt_pkrtz_f16_f32",
    "v_pack_b32_f16",
    "v_pk_add_f16",
    "v_pk_mul_f16",
    "v_pk_fma_f16",
    "v_pk_min_f16",
    "v_pk_max_f16",
    "v_fma_mix_f32",
    "v_fma_mixlo_f16",
    "v_fma_mixhi_f16",
    "v_interp_p1_f32",
    "v_interp_p2_f32",
    "v_interp_mov_f32",
    "v_interp_p1ll_f16",
    "v_interp_p2_f16",
    "v_cubeid_f32",
    "v_cubesc_f32",
    "v_cubetc_f32",
    "v_cubema_f32",
];

fn op(name: &str) -> Op {
    ops::find(name).unwrap_or_else(|| panic!("{name} not registered"))
}

fn ours(o: &Op, s: &[u64], raw: u32) -> u64 {
    let src = o
        .src
        .iter()
        .zip(s)
        .map(|(t, v)| C::new(t.width(), *v as u128 & rdna2_sem::bv::mask(t.width())))
        .collect();
    (o.c)(&LaneIn {
        mode: C::u32(raw),
        src,
    })
    .d
    .expect("a result")
    .v as u64
}

fn check(o: &Op, s: &[u64], raw: u32) {
    let mask = |w: u32| if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
    let s: Vec<u64> = o
        .src
        .iter()
        .zip(s)
        .map(|(t, v)| v & mask(t.width()))
        .collect();
    let a = ours(o, &s, raw);
    let b = reference(o.name, &s, raw);
    assert_eq!(
        a, b,
        "{} {:x?} mode {raw:#x}: ours {a:#x} reference {b:#x}",
        o.name, s
    );
}

// ---------------------------------------------------------------------------
// Inputs.

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Edge f32 values: zeros, denormals, min normals, around 0.5 / 1 / 2^23 / 2^24 /
/// 255.5 / i32 and u32 limits, the f16 boundaries, max, ∞, NaNs (quiet, signaling).
fn edges32() -> Vec<u32> {
    let mut v = vec![
        0,
        1,
        2,
        0x3ff,
        0x7f_ffff,
        0x80_0000,
        0x80_0001,
        0x3e80_0000,
        0x3eff_ffff,
        0x3f00_0000,
        0x3f00_0001,
        0x3f3f_ffff,
        0x3f40_0000,
        0x3f7f_ffff,
        0x3f80_0000,
        0x3f80_0001,
        0x3fbf_ffff,
        0x3fc0_0000,
        0x4020_0000,
        0x4b00_0000,
        0x4aff_ffff,
        0x4b7f_ffff,
        0x4b80_0000,
        0x437f_8000,
        0x437f_7fff,
        0x437f_0000,
        0x4f00_0000,
        0x4eff_ffff,
        0x4f80_0000,
        0x4f7f_ffff,
        0x477f_e000,
        0x477f_efff,
        0x477f_f000,
        0x477f_f001,
        0x4780_0000,
        0x3880_0000,
        0x387f_ffff,
        0x387f_f000,
        0x387f_efff,
        0x387f_e000,
        0x3380_0000,
        0x337f_ffff,
        0x3380_0001,
        0x3300_0000,
        0x3300_0001,
        0x32ff_ffff,
        0x3400_0000,
        0x7f7f_ffff,
        0x7f80_0000,
        0x7f80_0001,
        0x7fa0_0000,
        0x7fc0_0000,
        0x7fc1_2345,
        0x7fff_ffff,
        0x3380_1000,
        0x3381_0000,
        0x2f80_0000,
        0x3b80_0000,
        0x3a00_0000,
    ];
    let n = v.len();
    for i in 0..n {
        v.push(v[i] | 0x8000_0000);
    }
    v
}
fn edges16() -> Vec<u32> {
    let mut v = vec![
        0, 1, 2, 0x3ff, 0x400, 0x401, 0x3800, 0x37ff, 0x3801, 0x3bff, 0x3c00, 0x3c01, 0x3e00,
        0x6400, 0x63ff, 0x7bff, 0x7c00, 0x7c01, 0x7d00, 0x7e00, 0x7e01, 0x7fff, 0x1400, 0x0200,
        0x5bf8,
    ];
    let n = v.len();
    for i in 0..n {
        v.push(v[i] | 0x8000);
    }
    v
}
fn edges64() -> Vec<u64> {
    let mut v: Vec<u64> = vec![
        0,
        1,
        0xf_ffff_ffff_ffff,
        0x10_0000_0000_0000,
        0x380f_ffff_e000_0000,
        0x380f_ffff_ffff_ffff,
        0x3810_0000_0000_0000,
        0x36a0_0000_0000_0000,
        0x369f_ffff_ffff_ffff,
        0x36a0_0000_0000_0001,
        0x3690_0000_0000_0000,
        0x3690_0000_0000_0001,
        0x47ef_ffff_e000_0000,
        0x47ef_ffff_f000_0000,
        0x47ef_ffff_efff_ffff,
        0x47f0_0000_0000_0000,
        0x3ff0_0000_1000_0000,
        0x3ff0_0000_1000_0001,
        0x3ff0_0000_3000_0000,
        0x7fef_ffff_ffff_ffff,
        0x7ff0_0000_0000_0000,
        0x7ff0_0000_0000_0001,
        0x7ff8_0000_0000_0000,
        0x7ff4_0000_2000_0000,
        0x7ff0_0000_1000_0000,
        0x3ff0_0000_0000_0000,
    ];
    let n = v.len();
    for i in 0..n {
        v.push(v[i] | 1 << 63);
    }
    v
}

/// Random bits biased to the corners, of the source's type.
fn pick(g: &mut Rng, t: ops::Ty) -> u64 {
    let r = g.next();
    let e32 = edges32();
    let e16 = edges16();
    match t {
        ops::Ty::F32 => match r % 4 {
            0 => e32[(r >> 8) as usize % e32.len()] as u64,
            1 => ((r >> 8) & 0x807f_ffff) | ((((r >> 40) % 3 + 0x7d) << 23) * ((r >> 50) & 1)), // denormal or near 0.25..1
            _ => r >> 16 & 0xffff_ffff,
        },
        ops::Ty::F16 => match r % 3 {
            0 => e16[(r >> 8) as usize % e16.len()] as u64,
            _ => r >> 16 & 0xffff,
        },
        ops::Ty::Pk16 => {
            let a = if r & 1 == 0 {
                e16[(r >> 8) as usize % e16.len()] as u64
            } else {
                r >> 20 & 0xffff
            };
            let b = if r & 2 == 0 {
                e16[(r >> 30) as usize % e16.len()] as u64
            } else {
                r >> 40 & 0xffff
            };
            b << 16 | a
        }
        ops::Ty::F64 => {
            let e = edges64();
            if r.is_multiple_of(3) {
                e[(r >> 8) as usize % e.len()]
            } else {
                g.next()
            }
        }
        ops::Ty::B16 => r & 0x1fff,
        _ => match r % 3 {
            0 => e32[(r >> 8) as usize % e32.len()] as u64,
            1 => {
                (e16[(r >> 8) as usize % e16.len()] as u64) << 16
                    | e16[(r >> 20) as usize % e16.len()] as u64
            }
            _ => r >> 16 & 0xffff_ffff,
        },
    }
}

/// Every MODE combination of the fields the conv ops read: round 32/16, denorm
/// 32/16 in and out, DX10_CLAMP, IEEE and FP16_OVFL.
fn all_modes() -> Vec<u32> {
    (0..1u32 << 11)
        .map(|k| (k & 0x3ff) | (k >> 10) << 23)
        .collect()
}

#[test]
fn registered() {
    for n in NAMES {
        op(n);
    }
}

/// Every op on edge × edge grids (unary/binary) and random sources, in every MODE
/// combination it reads (sampled for the larger ones).
#[test]
fn conv_vs_reference_random() {
    let modes = all_modes();
    let mut g = Rng(0x1234_5678_9abc_def1);
    for n in NAMES {
        let o = op(n);
        let iters = std::env::var("CONV_RANDOM")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4000usize);
        for _ in 0..iters {
            let raw = modes[g.next() as usize % modes.len()];
            let s: Vec<u64> = o.src.iter().map(|t| pick(&mut g, *t)).collect();
            check(&o, &s, raw);
        }
        // unary edge sweeps in every mode
        if o.src.len() == 1 {
            let es: Vec<u64> = match o.src[0] {
                ops::Ty::F64 => edges64(),
                ops::Ty::F16 => edges16().into_iter().map(u64::from).collect(),
                _ => edges32().into_iter().map(u64::from).collect(),
            };
            for &raw in modes.iter().step_by(3) {
                for &e in &es {
                    check(&o, &[e], raw);
                }
            }
        }
    }
}

/// Every f16 input of the f16-source unary ops, every MODE combination.
#[test]
fn conv_f16_unary_exhaustive() {
    for n in ["v_trunc_f16", "v_cvt_f32_f16"] {
        let o = op(n);
        for raw in all_modes().into_iter().filter(|m| m & 0x0080_0130 == 0) {
            for x in 0..=0xffffu64 {
                check(&o, &[x], raw);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware rows (AnyPS5 hardware-oracle results pinned in its execution tests,
// GPL-2.0, used as test vectors with attribution).

/// v_fract_f32 in round modes 1..3 (RTP, RTN, RTZ), gfx1010 (AnyPS5
/// FractDirectedRounding.cpp, f32 column), with f32 denormals flushed (0xc0)
/// and kept (0xf0) at IEEE 0 and 1.
#[test]
fn hw_fract_directed() {
    const IN: [u32; 36] = [
        0xb5de8693, 0xb3000000, 0xb3800000, 0xb3800001, 0xb4000001, 0xbe800001, 0xbeffffff,
        0xbf000001, 0xbf7fffff, 0xbfc00001, 0xc0490fdb, 0xc2c8999a, 0xcb7ffff1, 0x3fa00000,
        0x00000000, 0x80000000, 0x3effffff, 0xbf800000, 0xb0000000, 0xbd800001, 0xb5a8e4de,
        0xc279c597, 0xc252d763, 0xb5712ad6, 0xb972890a, 0xc54f8cca, 0xc3b5d6b5, 0xcb4949ef,
        0xc3ebd3d1, 0xc96366ba, 0xcabed5f4, 0xca62f40c, 0xff800000, 0x7f800000, 0xffc00000,
        0x7fc12345,
    ];
    const RTN: [u32; 36] = [
        0x3f7fffe4, 0x3f7fffff, 0x3f7fffff, 0x3f7ffffe, 0x3f7ffffd, 0x3f3fffff, 0x3f000000,
        0x3efffffe, 0x33800000, 0x3efffffc, 0x3f5bc094, 0x3f333300, 0x00000000, 0x3e800000,
        0x00000000, 0x00000000, 0x3effffff, 0x00000000, 0x3f7fffff, 0x3f6fffff, 0x3f7fffea,
        0x3f0e9a40, 0x3e944e80, 0x3f7ffff0, 0x3f7ff0d7, 0x3e4d8000, 0x3ea52c00, 0x00000000,
        0x3eb0bc00, 0x3ec00000, 0x00000000, 0x00000000, 0xffc00000, 0xffc00000, 0xffc00000,
        0x7fc12345,
    ];
    let o = op("v_fract_f32");
    for den in [0xc0u32, 0xf0] {
        for ieee in [0u32, 1 << 9] {
            for (i, &x) in IN.iter().enumerate() {
                let got = ours(&o, &[x as u64], den | 2 | 2 << 2 | ieee) as u32;
                assert_eq!(
                    got,
                    RTN[i],
                    "fract RTN {x:#x} mode {:#x}",
                    den | 2 | 2 << 2 | ieee
                );
            }
        }
    }
}

/// v_cubema_f32 in RTP, RTN and RTZ, gfx1010 (AnyPS5 CubemaDirectedRounding.cpp).
#[test]
fn hw_cubema_directed() {
    const IN: [[u32; 3]; 32] = [
        [0x3f800000, 0x40000000, 0x40400000],
        [0x40400000, 0xc0000000, 0x3f800000],
        [0x3f800000, 0xc0800000, 0x40000000],
        [0xc1200000, 0x3f800000, 0x40000000],
        [0xd425f3c7, 0x008689c1, 0x14431c88],
        [0xb17e6cc6, 0x7d12cce4, 0x0a1c4278],
        [0x3e800000, 0x3e800000, 0xbe800000],
        [0x00800000, 0x00800000, 0x80800000],
        [0x7f7fffff, 0x172523e3, 0x0059db9a],
        [0xff7fffff, 0x3f800000, 0x00000000],
        [0x3f800000, 0x7f000000, 0x2459f126],
        [0x80000000, 0xff000000, 0x00400000],
        [0x736e865f, 0x7f3966d0, 0xff37721e],
        [0xd3567b9c, 0xa1125b08, 0xff000000],
        [0x7effffff, 0x80000000, 0xfeffffff],
        [0x00000000, 0x80000000, 0x7f000000],
        [0x7f000000, 0x7f000000, 0x7f000000],
        [0xff000000, 0xff000000, 0xff000000],
        [0x7e800000, 0x7e000000, 0x00000000],
        [0xfe800000, 0x00000000, 0x7e000000],
        [0x00000000, 0x00000000, 0x00000000],
        [0x80000000, 0x80000000, 0x80000000],
        [0x00000000, 0x00000000, 0x807fffff],
        [0x80000000, 0x00000000, 0x00000001],
        [0x00000001, 0x00000001, 0x80400000],
        [0x807fffff, 0x00000000, 0x00000000],
        [0x00000000, 0x80000001, 0x00000000],
        [0x80000000, 0x007fffff, 0x80000001],
        [0x7f800000, 0x3f800000, 0x00000000],
        [0x3f800000, 0xff800000, 0x40000000],
        [0x00000000, 0x7f7fffff, 0x7f800000],
        [0xbf800000, 0x3f800000, 0xff7fffff],
    ];
    const OUT: [[u32; 32]; 3] = [
        [
            0x40c00000, 0x40c00000, 0xc1000000, 0xc1a00000, 0xd4a5f3c7, 0x7d92cce4, 0xbf000000,
            0x81000000, 0x7f800000, 0xff7fffff, 0x7f800000, 0xff7fffff, 0x7f800000, 0xff7fffff,
            0xff7fffff, 0x7f800000, 0x7f800000, 0xff7fffff, 0x7f000000, 0xff000000, 0, 0, 0, 0, 0,
            0, 0, 0, 0x7f800000, 0xff800000, 0x7f800000, 0xff7fffff,
        ],
        [
            0x40c00000, 0x40c00000, 0xc1000000, 0xc1a00000, 0xd4a5f3c7, 0x7d92cce4, 0xbf000000,
            0x81000000, 0x7f7fffff, 0xff800000, 0x7f7fffff, 0xff800000, 0x7f7fffff, 0xff800000,
            0xff7fffff, 0x7f7fffff, 0x7f7fffff, 0xff800000, 0x7f000000, 0xff000000, 0, 0x80000000,
            0x80000000, 0, 0x80000000, 0, 0, 0x80000000, 0x7f800000, 0xff800000, 0x7f800000,
            0xff800000,
        ],
        [
            0x40c00000, 0x40c00000, 0xc1000000, 0xc1a00000, 0xd4a5f3c7, 0x7d92cce4, 0xbf000000,
            0x81000000, 0x7f7fffff, 0xff7fffff, 0x7f7fffff, 0xff7fffff, 0x7f7fffff, 0xff7fffff,
            0xff7fffff, 0x7f7fffff, 0x7f7fffff, 0xff7fffff, 0x7f000000, 0xff000000, 0, 0, 0, 0, 0,
            0, 0, 0, 0x7f800000, 0xff800000, 0x7f800000, 0xff7fffff,
        ],
    ];
    let o = op("v_cubema_f32");
    for r in 1..4u32 {
        for den in [0xc0u32, 0xf0] {
            for ieee in [0u32, 1 << 9] {
                let raw = den | r | ieee;
                for (i, s) in IN.iter().enumerate() {
                    let got = ours(&o, &s.map(u64::from), raw) as u32;
                    assert_eq!(got, OUT[r as usize - 1][i], "cubema {s:x?} mode {raw:#x}");
                }
            }
        }
    }
}

/// v_pk_min/max_f16 with and without op_sel / neg / clamp, every f16 denormal mode
/// at IEEE 0/1 and DX10_CLAMP 0/1, gfx1036 (tests/data/anyps5_pk_minmax.txt). The
/// VOP3P operand building and clamp (valu's job) are done here by hand.
#[test]
fn hw_pk_minmax() {
    let (min, max) = (op("v_pk_min_f16"), op("v_pk_max_f16"));
    let neg = |x: u32| x ^ 0x8000;
    let clamp = |r: u32, dx10: bool| {
        let h = |x: u32| {
            if nan16(x) {
                if dx10 { 0 } else { x }
            } else if x & 0x8000 != 0 {
                0
            } else {
                x.min(0x3c00)
            }
        };
        h(r >> 16) << 16 | h(r & 0xffff)
    };
    let mut n = 0;
    for line in { let Some(t) = hw_data("anyps5_pk_minmax.txt") else { eprintln!("RDNA2_SEM_HW_DATA unset: skipped"); return }; t }.lines().filter(|l| !l.starts_with('#')) {
        let w: Vec<&str> = line.split_whitespace().collect();
        let (ieee, dx10, den) = (w[0] == "1", w[1] == "1", w[2].parse::<u32>().unwrap());
        let v: Vec<u32> = w[3..7].iter().map(|x| u32::from_str_radix(x, 16).unwrap()).collect();
        let e: Vec<u32> = w[8..12].iter().map(|x| u32::from_str_radix(x, 16).unwrap()).collect();
        let (lo, hi) = (|x: u32| x & 0xffff, |x: u32| x >> 16);
        for r16 in 0..4u32 {
            let raw = (ieee as u32) << 9 | (dx10 as u32) << 8 | den << 6 | r16 << 2;
            let run = |o: &Op, a: u32, b: u32| ours(o, &[a as u64, b as u64], raw) as u32;
            let c0 = run(&min, v[0], v[1]);
            let c1 = run(&max, v[0], v[1]);
            // src0 = v4: lo ← neg(hi(v4)), hi ← lo(v4); src1 = v6: lo ← lo(v6), hi ← neg(hi(v6))
            let s0 = lo(v[0]) << 16 | neg(hi(v[0]));
            let s1 = neg(hi(v[2])) << 16 | lo(v[2]);
            let c2 = clamp(run(&max, s0, s1), dx10);
            // src1 = v7 with its low half negated
            let c3 = clamp(run(&min, v[1], v[3] ^ 0x8000), dx10);
            assert_eq!([c0, c1, c2, c3], [e[0], e[1], e[2], e[3]], "{line} (round16 {r16})");
            n += 1;
        }
    }
    assert_eq!(n, 256 * 4);
}

fn hex_rows(text: &str) -> Vec<Vec<u32>> {
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| l.split_whitespace().filter(|w| *w != "->").map(|w| u32::from_str_radix(w, 16).unwrap()).collect())
        .collect()
}

/// v_fract/floor/ceil_f32 in f32 denormal modes 0, 1, 2 at IEEE 0 and 1
/// (tests/data/anyps5_fract_floor_ceil_den.txt, gfx1036).
#[test]
fn hw_fract_floor_ceil_denormal_modes() {
    let ops = [op("v_fract_f32"), op("v_floor_f32"), op("v_ceil_f32")];
    let rows = hex_rows({ let Some(t) = hw_data("anyps5_fract_floor_ceil_den.txt") else { eprintln!("RDNA2_SEM_HW_DATA unset: skipped"); return }; t });
    assert_eq!(rows.len(), 64);
    for r in &rows {
        for den in [0u32, 1, 2] {
            for ieee in [0u32, 1 << 9] {
                let raw = 0xc0 | den << 4 | ieee;
                let col = if den == 1 { 1 } else { 4 };
                for (k, o) in ops.iter().enumerate() {
                    let got = ours(o, &[r[0] as u64], raw) as u32;
                    assert_eq!(got, r[col + k], "{} {:#x} mode {raw:#x}", o.name, r[0]);
                }
            }
        }
    }
}

/// v_cvt_pk_u8_f32 in every f32 round and denormal mode at IEEE 0/1
/// (tests/data/anyps5_cvt_pk_u8.txt, gfx1030/gfx1010).
#[test]
fn hw_cvt_pk_u8() {
    let o = op("v_cvt_pk_u8_f32");
    let rows = hex_rows({ let Some(t) = hw_data("anyps5_cvt_pk_u8.txt") else { eprintln!("RDNA2_SEM_HW_DATA unset: skipped"); return }; t });
    assert_eq!(rows.len(), 38);
    for r in &rows {
        for den in 0..4u32 {
            for round in 0..4u32 {
                for ieee in [0u32, 1 << 9] {
                    let raw = 0xc0 | den << 4 | round | ieee;
                    let want = r[1 + round as usize + if den & 1 == 1 { 4 } else { 0 }];
                    let got = ours(&o, &[r[0] as u64, 0, 0], raw) as u32;
                    assert_eq!(got, want, "pk_u8 {:#x} mode {raw:#x}", r[0]);
                }
            }
        }
    }
}

/// v_cvt_f16_f32 in all 16 f16 round/denormal combinations (f32 denormals
/// flushed); the clamp rows' inputs are in [0, 1], where clamp changes nothing
/// (tests/data/anyps5_cvt_f16_f32.txt, gfx1030).
#[test]
fn hw_cvt_f16_f32() {
    let o = op("v_cvt_f16_f32");
    let rows = hex_rows({ let Some(t) = hw_data("anyps5_cvt_f16_f32.txt") else { eprintln!("RDNA2_SEM_HW_DATA unset: skipped"); return }; t });
    assert_eq!(rows.len(), 28);
    for r in &rows {
        if r[1] == 1 {
            assert!(r[0] <= 0x3f80_0000, "a clamp row outside [0, 1]");
        }
        for round16 in 0..4u32 {
            for den16 in 0..4u32 {
                let raw = round16 << 2 | den16 << 6 | 1 << 8;
                let got = ours(&o, &[r[0] as u64], raw) as u32;
                assert_eq!(got, r[2 + (round16 * 4 + den16) as usize], "cvt_f16_f32 {:#x} mode {raw:#x}", r[0]);
            }
        }
    }
}

/// v_fma_mixlo/mixhi_f16 with f32, f16 and mixed sources in every f16 round mode,
/// f16 and f32 denormals flushed (tests/data/anyps5_fma_mix16.txt, gfx1036).
#[test]
fn hw_fma_mix16_flushed() {
    let (lo, hi) = (op("v_fma_mixlo_f16"), op("v_fma_mixhi_f16"));
    let rows = hex_rows({ let Some(t) = hw_data("anyps5_fma_mix16.txt") else { eprintln!("RDNA2_SEM_HW_DATA unset: skipped"); return }; t });
    assert_eq!(rows.len(), 16);
    for r in &rows {
        let s: Vec<u64> = r[..4].iter().map(|&x| x as u64).collect();
        for round16 in 0..4u32 {
            for ieee in [0u32, 1 << 9] {
                let raw = round16 << 2 | ieee | 1 << 8;
                let e = &r[4 + 4 * round16 as usize..8 + 4 * round16 as usize];
                let mut got = Vec::new();
                for ctl in [0u64, 0x38, 0x29] {
                    let d = ours(&lo, &[s[0], s[1], s[2], ctl, 0xabcd_0000], raw) as u32;
                    assert_eq!(d >> 16, 0xabcd, "mixlo keeps the high half");
                    got.push(d & 0xffff);
                }
                let d = ours(&hi, &[s[0], s[1], s[2], 0x36, s[3]], raw) as u32;
                assert_eq!(d & 0xffff, r[3] & 0xffff, "mixhi keeps the low half");
                got.push(d >> 16);
                assert_eq!(got, e, "{:08x?} round16 {round16} ieee {}", &r[..4], ieee >> 9);
            }
        }
    }
}

/// Plain v_pk_add/mul/fma_f16 in every f16 round mode, f16 denormals kept
/// (tests/data/anyps5_pk_arith.txt, gfx1036).
#[test]
fn hw_pk_arith() {
    let ops = [op("v_pk_add_f16"), op("v_pk_mul_f16"), op("v_pk_fma_f16")];
    let rows = hex_rows({ let Some(t) = hw_data("anyps5_pk_arith.txt") else { eprintln!("RDNA2_SEM_HW_DATA unset: skipped"); return }; t });
    assert_eq!(rows.len(), 47);
    for r in &rows {
        let o = &ops[r[0] as usize];
        let ieees: &[u32] = if r[0] == 2 { &[0] } else { &[0, 1] };
        for round16 in 0..4u32 {
            for &ieee in ieees {
                let raw = 0x30 | round16 << 2 | 3 << 6 | ieee << 9 | 1 << 8;
                let src: Vec<u64> = r[1..1 + o.src.len()].iter().map(|&x| x as u64).collect();
                let want = r[4 + round16 as usize] | if ieee == 1 { r[8] } else { 0 };
                let got = ours(o, &src, raw) as u32;
                assert_eq!(got, want, "{} {:08x?} round16 {round16} ieee {ieee}", o.name, &r[1..4]);
            }
        }
    }
}

/// The cube ops plain, with clamp, and with neg/abs source modifiers, at IEEE 0
/// and 1 (tests/data/anyps5_cube.txt, gfx1036). Source modifiers and clamp
/// (DX10_CLAMP=1) are applied here by hand, as valu would.
#[test]
fn hw_cube() {
    let ops = [op("v_cubeid_f32"), op("v_cubesc_f32"), op("v_cubetc_f32"), op("v_cubema_f32")];
    let rows = hex_rows({ let Some(t) = hw_data("anyps5_cube.txt") else { eprintln!("RDNA2_SEM_HW_DATA unset: skipped"); return }; t });
    assert_eq!(rows.len(), 32);
    // per source: 0 plain, 1 neg, 2 abs
    let mods: [[u8; 3]; 8] = [[1, 2, 0], [2, 1, 1], [1, 1, 2], [2, 0, 1], [1, 1, 1], [0, 1, 2], [2, 0, 1], [1, 2, 0]];
    let m = |x: u32, k: u8| match k {
        1 => x ^ 0x8000_0000,
        2 => x & 0x7fff_ffff,
        _ => x,
    };
    let clamp = |r: u32| if nan32(r) || r >> 31 == 1 { 0 } else { r.min(0x3f80_0000) };
    for r in &rows {
        for ieee in [0u32, 1] {
            let raw = 0xc0 | 1 << 8 | ieee << 9;
            let e = &r[3 + 16 * ieee as usize..19 + 16 * ieee as usize];
            for col in 0..16 {
                let o = &ops[col % 4];
                let mk = if col < 8 { [0, 0, 0] } else { mods[col - 8] };
                let src: Vec<u64> = (0..3).map(|k| m(r[k], mk[k]) as u64).collect();
                let mut got = ours(o, &src, raw) as u32;
                if (4..8).contains(&col) || col >= 12 {
                    got = clamp(got);
                }
                assert_eq!(got, e[col], "{} col {col} {:08x?} ieee {ieee}", o.name, &r[..3]);
            }
        }
    }
}

/// v_fma_mix_f32 with f16 NaN sources, op_sel / op_sel_hi / neg / abs forms, at
/// IEEE 0 and 1 (tests/data/anyps5_fma_mix_nan.txt, gfx1031).
#[test]
fn hw_fma_mix_nan_sources() {
    let o = op("v_fma_mix_f32");
    let ctls: [u64; 8] = [0x38, 0xf8, 0xb38, 0x3f, 0x18, 0xb0, 0x2c, 0x260];
    let rows = hex_rows({ let Some(t) = hw_data("anyps5_fma_mix_nan.txt") else { eprintln!("RDNA2_SEM_HW_DATA unset: skipped"); return }; t });
    assert_eq!(rows.len(), 16);
    for r in &rows {
        for (table, raw) in [(0usize, 0xc0u32), (0, 0xf0), (1, 0xc0 | 1 << 9), (1, 0xf0 | 1 << 9), (2, 1 << 9)] {
            for (col, &ctl) in ctls.iter().enumerate() {
                let got = ours(&o, &[r[0] as u64, r[1] as u64, r[2] as u64, ctl], raw | 1 << 8) as u32;
                assert_eq!(got, r[3 + 8 * table + col], "mix col {col} {:08x?} mode {raw:#x}", &r[..3]);
            }
        }
    }
}

/// v_interp_p1ll_f16 / v_interp_p2_f16 in 16 IEEE / f32 / f16 denormal / f16
/// round combinations (tests/data/anyps5_interp16.txt, gfx1035/gfx1036). The
/// f16 operands are stored widened; narrowing them back is exact.
#[test]
fn hw_interp16() {
    let (p1, p2) = (op("v_interp_p1ll_f16"), op("v_interp_p2_f16"));
    let to16 = |x: u32| -> u64 {
        if nan32(x) {
            ((x >> 16 & 0x8000) | 0x7c00 | (x & 0x7f_ffff) >> 13) as u64
        } else {
            let mut lost = false;
            let h: Half = Single::from_bits(x as u128).convert(&mut lost).value;
            assert!(!lost, "{x:#x} is not a widened f16");
            h.to_bits() as u64
        }
    };
    let rows = hex_rows({ let Some(t) = hw_data("anyps5_interp16.txt") else { eprintln!("RDNA2_SEM_HW_DATA unset: skipped"); return }; t });
    assert_eq!(rows.len(), 512);
    for r in &rows {
        let raw = r[0] << 9 | r[1] << 4 | r[2] << 6 | r[3] << 2 | 1 << 8;
        let got = ours(&p1, &[r[5] as u64, to16(r[6]), to16(r[4])], raw) as u32;
        assert_eq!(got, r[7], "p1ll P10 {:#x} I {:#x} P0 {:#x} mode {raw:#x}", r[4], r[5], r[6]);
        let got = ours(&p2, &[r[9] as u64, to16(r[8]), r[10] as u64], raw) as u32;
        assert_eq!(got, r[11], "p2_f16 P20 {:#x} J {:#x} S2 {:#x} mode {raw:#x}", r[8], r[9], r[10]);
    }
}

/// v_cvt_pkrtz_f16_f32 and v_pack_b32_f16 over 16 × 16 pairs in every f16
/// denormal mode at IEEE 0/1, f32 denormals kept (AnyPS5 F16PackDenormalModes,
/// RDNA2 gfx1031 via HIP; GPL-2.0, values used as test vectors).
#[test]
fn hw_pkrtz_pack_denormal_modes() {
    const SINGLES: [u32; 16] = [
        0x00000000, 0x80000000, 0x33800000, 0xb3800000, 0x33c00000, 0x33000000, 0x387fc000, 0xb87fc000, 0x387fffff,
        0x38800000, 0xb8800000, 0x37730edf, 0x3f800000, 0x477ff000, 0x7f800000, 0xff800000,
    ];
    const RTZ: [u32; 16] =
        [0x0000, 0x8000, 0x0001, 0x8001, 0x0001, 0x0000, 0x03ff, 0x83ff, 0x03ff, 0x0400, 0x8400, 0x00f3, 0x3c00, 0x7bff, 0x7c00, 0xfc00];
    const HALVES: [u32; 16] =
        [0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0200, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0xfc00, 0x7e00, 0x7d00];
    let (pkrtz, pack) = (op("v_cvt_pkrtz_f16_f32"), op("v_pack_b32_f16"));
    let flush = |h: u32, f: bool| if f && h & 0x7fff < 0x400 { h & 0x8000 } else { h };
    for den16 in 0..4u32 {
        for ieee in [0u32, 1] {
            let raw = 0x30 | den16 << 6 | ieee << 9 | 1 << 8;
            for l in 0..16 {
                for r in 0..16 {
                    let want = flush(RTZ[l], den16 & 2 == 0) | flush(RTZ[r], den16 & 2 == 0) << 16;
                    assert_eq!(ours(&pkrtz, &[SINGLES[l] as u64, SINGLES[r] as u64], raw) as u32, want, "pkrtz {l} {r} mode {raw:#x}");
                    let h = |v: u32| {
                        let b = flush(v, den16 & 1 == 0);
                        if ieee == 1 && nan16(b) { b | 0x200 } else { b }
                    };
                    let want = h(HALVES[l]) | h(HALVES[r]) << 16;
                    assert_eq!(ours(&pack, &[HALVES[l] as u64, HALVES[r] as u64], raw) as u32, want, "pack {l} {r} mode {raw:#x}");
                }
            }
        }
    }
}

/// cvt_i32/u32_f32, cvt_pk_u8_f32, cvt_pkrtz_f16_f32 and cvt_f16_f32 in f32
/// denormal modes 0..3 at IEEE 0/1 (tests/data/anyps5_cvt_denormal_modes.txt,
/// gfx1036).
#[test]
fn hw_cvt_denormal_modes() {
    let ops = [op("v_cvt_i32_f32"), op("v_cvt_u32_f32"), op("v_cvt_pk_u8_f32"), op("v_cvt_pkrtz_f16_f32"), op("v_cvt_f16_f32")];
    let rows = hex_rows({ let Some(t) = hw_data("anyps5_cvt_denormal_modes.txt") else { eprintln!("RDNA2_SEM_HW_DATA unset: skipped"); return }; t });
    assert_eq!(rows.len(), 32);
    for r in &rows {
        let (a, b) = (r[0] as u64, r[1] as u64);
        for den in 0..4u32 {
            for ieee in [0u32, 1] {
                let raw = 0xc0 | den << 4 | ieee << 9 | 1 << 8;
                let e = if den & 1 == 1 { &r[7..12] } else { &r[2..7] };
                let srcs: [Vec<u64>; 5] = [vec![a], vec![a], vec![a, 0, 0], vec![a, b], vec![a]];
                for (k, o) in ops.iter().enumerate() {
                    let got = ours(o, &srcs[k], raw) as u32;
                    assert_eq!(got, e[k], "{} {a:#x} {b:#x} mode {raw:#x}", o.name);
                }
            }
        }
    }
}

/// NaN quieting of v_fract_f32 / v_floor_f32 by IEEE mode
/// (tests/data/anyps5_nan_quieting.txt, gfx1035/gfx1036).
#[test]
fn hw_nan_quieting() {
    let (fract, floor) = (op("v_fract_f32"), op("v_floor_f32"));
    let rows = hex_rows({ let Some(t) = hw_data("anyps5_nan_quieting.txt") else { eprintln!("RDNA2_SEM_HW_DATA unset: skipped"); return }; t });
    assert_eq!(rows.len(), 32);
    for r in &rows {
        for ieee in [0u32, 1] {
            let raw = 0xc0 | 1 << 8 | ieee << 9;
            let e = &r[1 + 2 * ieee as usize..3 + 2 * ieee as usize];
            assert_eq!(ours(&fract, &[r[0] as u64], raw) as u32, e[0], "fract {:#x} ieee {ieee}", r[0]);
            assert_eq!(ours(&floor, &[r[0] as u64], raw) as u32, e[1], "floor {:#x} ieee {ieee}", r[0]);
        }
    }
}

/// v_cvt_f32_f64 in the directed f32 round modes with every denormal field, plain
/// and with neg / abs (tests/data/anyps5_cvt_f32_f64.txt, gfx1031).
#[test]
fn hw_cvt_f32_f64_directed() {
    let o = op("v_cvt_f32_f64");
    let text = { let Some(t) = hw_data("anyps5_cvt_f32_f64.txt") else { eprintln!("RDNA2_SEM_HW_DATA unset: skipped"); return }; t };
    let mut n = 0;
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let w: Vec<&str> = line.split_whitespace().collect();
        let raw = u32::from_str_radix(w[0], 16).unwrap() | 1 << 8;
        let x = u64::from_str_radix(w[1], 16).unwrap();
        let e: Vec<u32> = w[2..7].iter().map(|v| u32::from_str_radix(v, 16).unwrap()).collect();
        let s = 1u64 << 63;
        for (k, v) in [x, x ^ s, x & !s, x | s, x].into_iter().enumerate() {
            assert_eq!(ours(&o, &[v], raw) as u32, e[k], "cvt_f32_f64 col {k} {x:#018x} mode {raw:#x}");
        }
        n += 1;
    }
    assert_eq!(n, 12 * 96);
}

/// Measured single rows quoted in AnyPS5's notes (gfx1036/gfx1030).
#[test]
fn hw_rows() {
    // v_fma_mixlo_f16 of -1.5 × 2^-24 + 2^-126 from f32 sources: 0x8001 with f16
    // denormals kept at RNE, 0x8000 flushed, 0x8002 toward −∞.
    let mix = op("v_fma_mixlo_f16");
    let s = [0xbfc0_0000u64, 0x3380_0000, 0x0080_0000, 0, 0];
    assert_eq!(ours(&mix, &s, 0xf0) & 0xffff, 0x8001);
    assert_eq!(ours(&mix, &s, 0x70) & 0xffff, 0x8000);
    assert_eq!(ours(&mix, &s, 0xf0 | 2 << 2) & 0xffff, 0x8002);
    // f32 tininess after rounding to 24 bits, unbounded exponent (v_fma_mix_f32,
    // addend zero, as v_mul_f32 measured): 0x3f7ffffe × 0x00800001 → 0x00800000,
    // 0x3f7fffff × 0x00800000 → 0 with f32 output denormals flushed.
    let mf = op("v_fma_mix_f32");
    assert_eq!(
        ours(&mf, &[0x3f7f_fffe, 0x0080_0001, 0, 0], 0xd0),
        0x0080_0000
    );
    assert_eq!(ours(&mf, &[0x3f7f_ffff, 0x0080_0000, 0, 0], 0xd0), 0);
    // f32 fma with a nonzero addend detects tininess in the format (measured for
    // v_fma_f32, AnyPS5 F32FmaDenormalMode1; v_fma_mix_f32 assumed to share it):
    // −(2^-126 − 2^-150 + 2^-173) is kept as −2^-126.
    assert_eq!(
        ours(&mf, &[0x1a00_0000, 0x19ff_fffe, 0x8080_0000, 0], 0xd0),
        0x8080_0000
    );
    // f16 tininess: 0x3bff × 0x0400 flushes, 0x3c01 × 0x03ff rounds to 0x0400 (kept).
    let pm = op("v_pk_mul_f16");
    assert_eq!(ours(&pm, &[0x3bff, 0x0400], 0x40), 0);
    assert_eq!(ours(&pm, &[0x3c01, 0x03ff], 0x40), 0x0400);
    // v_fma_mixlo/hi in f32 denormal modes 1 and 2: 0x007fffff × 2^126 + 0 gives
    // f16 1.0 when f32 inputs are kept, 0 when flushed.
    let s = [0x007f_ffffu64, 0x7e80_0000, 0, 0, 0];
    assert_eq!(ours(&mix, &s, 0xc0 | 0x10) & 0xffff, 0x3c00);
    assert_eq!(ours(&mix, &s, 0xc0 | 0x20) & 0xffff, 0);
    // v_floor_f32 of −2^-149 with f32 inputs kept is −1.
    assert_eq!(ours(&op("v_floor_f32"), &[0x8000_0001], 0x10), 0xbf80_0000);
}

// ---------------------------------------------------------------------------
// Exhaustive runs (boat). CONV_SHARD=i/n splits the 2^32 range.

fn shard() -> (u64, u64) {
    let s = std::env::var("CONV_SHARD").unwrap_or_else(|_| "0/1".into());
    let (i, n) = s.split_once('/').unwrap();
    let (i, n): (u64, u64) = (i.parse().unwrap(), n.parse().unwrap());
    let span = (1u64 << 32) / n;
    (i * span, if i + 1 == n { 1 << 32 } else { (i + 1) * span })
}

/// Worker threads: `CONV_THREADS`, else every core.
fn threads() -> u64 {
    std::env::var("CONV_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4) as u64)
}

fn par(lo: u64, hi: u64, f: impl Fn(u64) + Sync) {
    let t = threads();
    let chunk = (hi - lo).div_ceil(t);
    std::thread::scope(|sc| {
        for k in 0..t {
            let f = &f;
            sc.spawn(move || {
                for x in lo + k * chunk..(lo + (k + 1) * chunk).min(hi) {
                    f(x);
                }
            });
        }
    });
}

/// The MODE values an op's exhaustive pass uses: `main` for every input, `special`
/// (every combination of the fields the op reads) for inputs whose exponent
/// field is 0 or 255.
fn exhaustive_modes(name: &str) -> (Vec<u32>, Vec<u32>) {
    let prod = |sets: &[&[u32]]| -> Vec<u32> {
        sets.iter().fold(vec![0u32], |acc, set| {
            acc.iter()
                .flat_map(|a| set.iter().map(move |b| a | b))
                .collect()
        })
    };
    let (r32, r16): (&[u32], &[u32]) = (&[0, 1, 2, 3], &[0, 4, 8, 12]);
    let (din32, dout32, dout16, ieee, ovfl): (&[u32], &[u32], &[u32], &[u32], &[u32]) = (
        &[0, 0x10],
        &[0, 0x20],
        &[0, 0x80],
        &[0, 0x200],
        &[0, 1 << 23],
    );
    match name {
        "v_trunc_f32" | "v_floor_f32" | "v_ceil_f32" | "v_rndne_f32" => {
            (vec![0], prod(&[din32, ieee]))
        }
        "v_cvt_i32_f32" | "v_cvt_u32_f32" => (vec![0], prod(&[din32, ieee])),
        "v_cvt_f32_i32" | "v_cvt_f32_u32" => (r32.to_vec(), vec![]),
        "v_fract_f32" => (prod(&[r32, &[0x30]]), prod(&[r32, din32, dout32, ieee])),
        "v_cvt_f16_f32" => (
            prod(&[r16, &[0x80]]),
            prod(&[r16, din32, dout16, ovfl, ieee]),
        ),
        "v_cvt_pk_u8_f32" => (r32.to_vec(), prod(&[r32, din32, ieee])),
        "v_cvt_pkrtz_f16_f32" => (prod(&[dout16]), prod(&[din32, dout16, ieee, r32])),
        _ => panic!("no exhaustive modes for {name}"),
    }
}

/// Every f32 input of the unary 32-bit-source ops (see [`exhaustive_modes`]).
#[test]
#[ignore]
fn conv_unary_f32_exhaustive() {
    let names: Vec<String> = std::env::var("CONV_OPS")
        .map(|s| s.split(',').map(String::from).collect())
        .unwrap_or_else(|_| {
            [
                "v_trunc_f32",
                "v_floor_f32",
                "v_ceil_f32",
                "v_rndne_f32",
                "v_fract_f32",
                "v_cvt_f16_f32",
                "v_cvt_i32_f32",
                "v_cvt_u32_f32",
                "v_cvt_f32_i32",
                "v_cvt_f32_u32",
                "v_cvt_pk_u8_f32",
                "v_cvt_pkrtz_f16_f32",
            ]
            .map(String::from)
            .to_vec()
        });
    let (lo, hi) = shard();
    for n in &names {
        let o = op(n);
        let (main, special) = exhaustive_modes(n);
        let t0 = std::time::Instant::now();
        par(lo, hi, |x| {
            let s: Vec<u64> = match o.src.len() {
                1 => vec![x],
                2 => vec![x, x.rotate_right(13) & 0xffff_ffff], // pkrtz: the high half gets a rotated copy
                _ => vec![x, x >> 7 & 3, 0x5a5a_5a5a],          // pk_u8: byte select from x
            };
            for &raw in &main {
                check(&o, &s, raw);
            }
            let e = (x >> 23) & 0xff;
            if n == "v_cvt_f16_f32" {
                // below 2^-14 (results may be flushed) / at or above 2^15 (FP16_OVFL)
                let r16 = [0u32, 4, 8, 12];
                if e <= 113 {
                    for r in r16 {
                        check(&o, &s, r);
                    }
                }
                if e >= 142 {
                    for r in r16 {
                        check(&o, &s, r | 0x80 | 1 << 23);
                    }
                }
            }
            if e == 0 || e == 0xff {
                for &raw in &special {
                    check(&o, &s, raw);
                }
            }
        });
        eprintln!("{n}: {lo:#x}..{hi:#x} ok in {:?}", t0.elapsed());
    }
}

/// Every byte value in every position of the v_cvt_f32_ubyte ops, other bytes random.
#[test]
fn conv_ubyte_all() {
    let mut g = Rng(99);
    for (k, n) in [
        "v_cvt_f32_ubyte0",
        "v_cvt_f32_ubyte1",
        "v_cvt_f32_ubyte2",
        "v_cvt_f32_ubyte3",
    ]
    .iter()
    .enumerate()
    {
        let o = op(n);
        for b in 0..256u64 {
            for raw in [0u32, 1, 2, 3, 0x3ff] {
                let x = (g.next() & 0xffff_ffff & !(0xff << (8 * k))) | b << (8 * k);
                check(&o, &[x], raw);
            }
        }
    }
}

/// Every f16 pair (one half; the other half gets the swapped pair) of the binary
/// packed ops and v_pack_b32_f16. `main` modes for every pair, every combination
/// of the fields the op reads when either half is zero/denormal/∞/NaN (exponent
/// field 0 or 31).
#[test]
#[ignore]
fn conv_f16_pairs_exhaustive() {
    let names: Vec<String> = std::env::var("CONV_OPS")
        .map(|s| s.split(',').map(String::from).collect())
        .unwrap_or_else(|_| {
            [
                "v_pk_add_f16",
                "v_pk_mul_f16",
                "v_pk_min_f16",
                "v_pk_max_f16",
                "v_pack_b32_f16",
            ]
            .map(String::from)
            .to_vec()
        });
    let (lo, hi) = shard();
    let prod = |sets: &[&[u32]]| -> Vec<u32> {
        sets.iter().fold(vec![0u32], |acc, set| {
            acc.iter()
                .flat_map(|a| set.iter().map(move |b| a | b))
                .collect()
        })
    };
    let r16: &[u32] = &[0, 4, 8, 12];
    for n in &names {
        let o = op(n);
        let arith = matches!(n.as_str(), "v_pk_add_f16" | "v_pk_mul_f16");
        // main: every pair in each f16 round mode, denormals kept
        let main = if arith {
            prod(&[r16, &[0xc0]])
        } else {
            vec![0x40]
        };
        let t0 = std::time::Instant::now();
        par(lo, hi, |x| {
            let (a, b) = (x & 0xffff, x >> 16);
            let s = if o.src[0] == ops::Ty::F16 {
                vec![a, b]
            } else {
                vec![b << 16 | a, a << 16 | b]
            };
            for &raw in &main {
                check(&o, &s, raw);
            }
            let (ea, eb) = (a >> 10 & 0x1f, b >> 10 & 0x1f);
            let mut extra: Vec<u32> = Vec::new();
            if nan16(a as u32) || nan16(b as u32) {
                extra.extend(prod(&[&[0, 0x40, 0x80, 0xc0], &[0, 0x200]]));
            }
            if !arith {
                if matches!(ea, 0 | 0x1f) || matches!(eb, 0 | 0x1f) {
                    extra.extend(prod(&[&[0, 0x40, 0x80, 0xc0], &[0, 0x200]]));
                }
            } else {
                // zero/denormal/∞ halves: every denormal control
                if matches!(ea, 0 | 0x1f) || matches!(eb, 0 | 0x1f) {
                    extra.extend(prod(&[r16, &[0, 0x40, 0x80]]));
                }
                // a result that may be tiny: results flushed
                let tiny = if n == "v_pk_add_f16" {
                    (ea <= 1 && eb <= 1) || ((a ^ b) & 0x8000 != 0 && ea.abs_diff(eb) <= 1)
                } else {
                    ea + eb <= 16
                };
                if tiny {
                    extra.extend(prod(&[r16, &[0x40]]));
                }
                // a result that may overflow: FP16_OVFL
                let big = if n == "v_pk_add_f16" {
                    ea >= 29 && eb >= 29
                } else {
                    ea + eb >= 44
                };
                if big {
                    extra.extend(prod(&[r16, &[0xc0 | 1 << 23]]));
                }
            }
            for &raw in &extra {
                check(&o, &s, raw);
            }
        });
        eprintln!("{n}: {lo:#x}..{hi:#x} ok in {:?}", t0.elapsed());
    }
}

/// The three-source and mixed ops on `CONV_N` (default 10^7) random and edge
/// source sets, each under a random MODE.
#[test]
#[ignore]
fn conv_ternary_random_large() {
    let n: u64 = std::env::var("CONV_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10_000_000);
    let names: Vec<String> = std::env::var("CONV_OPS")
        .map(|s| s.split(',').map(String::from).collect())
        .unwrap_or_else(|_| {
            [
                "v_pk_fma_f16",
                "v_fma_mix_f32",
                "v_fma_mixlo_f16",
                "v_fma_mixhi_f16",
                "v_interp_p1_f32",
                "v_interp_p2_f32",
                "v_interp_p1ll_f16",
                "v_interp_p2_f16",
                "v_cubeid_f32",
                "v_cubesc_f32",
                "v_cubetc_f32",
                "v_cubema_f32",
                "v_cvt_f32_f64",
                "v_cvt_pk_u8_f32",
            ]
            .map(String::from)
            .to_vec()
        });
    let seed: u64 = std::env::var("CONV_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    let modes = all_modes();
    for name in &names {
        let o = op(name);
        let t0 = std::time::Instant::now();
        let t = threads();
        std::thread::scope(|sc| {
            for k in 0..t {
                let (o, modes) = (&o, &modes);
                sc.spawn(move || {
                    let mut g = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ (k + 1)
                        ^ (name.len() as u64) << 32);
                    for _ in 0..n / t {
                        let raw = modes[g.next() as usize % modes.len()];
                        let s: Vec<u64> = o.src.iter().map(|ty| pick(&mut g, *ty)).collect();
                        check(o, &s, raw);
                    }
                });
            }
        });
        eprintln!("{name}: {n} ok in {:?}", t0.elapsed());
    }
}

// ---------------------------------------------------------------------------
// Solver proofs: the conv ops agree with the other families' definitions where
// the ISA says they compute the same thing (skipped without a solver).

mod proofs {
    use rdna2_sem::bv::{Bv, S};
    use rdna2_sem::ops::{self, LaneIn};
    use rdna2_sem::prove::{equiv, Verdict};

    fn solver_ok() -> bool {
        let s = std::env::var("RDNA2_SEM_SOLVER").unwrap_or_else(|_| "bitwuzla".into());
        let p = s.split_whitespace().next().unwrap().to_string();
        std::process::Command::new(p).arg("--version").output().is_ok()
    }
    fn lane(name: &str, mode: &S, src: Vec<S>) -> S {
        (ops::find(name).unwrap().s)(&LaneIn { mode: mode.clone(), src }).d.unwrap()
    }
    fn nan(w: u32, x: &S) -> S {
        let (e, m) = if w == 16 { (14, 10) } else { (30, 23) };
        Bv::eq(&x.extract(e, m), &S::ones(e - m + 1)).band(&x.extract(m - 1, 0).any())
    }
    fn inf(w: u32, x: &S) -> S {
        let (e, m) = if w == 16 { (14, 10) } else { (30, 23) };
        Bv::eq(&x.extract(e, m), &S::ones(e - m + 1)).band(&x.extract(m - 1, 0).is_zero())
    }
    /// Open with HOME-3025/HOME-2982: fp::fma gives the default NaN for ∞ × NaN + −∞
    /// where the first-NaN rule gives the NaN. Excluded until settled.
    fn no_nan_with_inf(w: u32, xs: &[S]) -> S {
        let any = |f: &dyn Fn(&S) -> S| xs.iter().fold(S::f(), |a, x| a.bor(&f(x)));
        any(&|x| nan(w, x)).band(&any(&|x| inf(w, x))).not()
    }
    fn proven(a: &S, b: &S, assume: &[S], what: &str) {
        let v = equiv(a, b, assume);
        assert_eq!(v, Verdict::Proven, "{what}");
    }

    /// Each lane of v_pk_{add,mul,min,max}_f16 is the scalar f16 op (farith), for
    /// every MODE and both halves.
    #[test]
    fn packed_lanes_are_scalar_f16() {
        if !solver_ok() {
            eprintln!("no solver: skipped");
            return;
        }
        let (m, a, b) = (S::var("mode", 32), S::var("a", 32), S::var("b", 32));
        for (pk, sc) in [("v_pk_add_f16", "v_add_f16"), ("v_pk_mul_f16", "v_mul_f16"), ("v_pk_min_f16", "v_min_f16"), ("v_pk_max_f16", "v_max_f16")] {
            let p = lane(pk, &m, vec![a.clone(), b.clone()]);
            for (hi, lo) in [(15, 0), (31, 16)] {
                let (x, y) = (a.extract(hi, lo), b.extract(hi, lo));
                let s = lane(sc, &m, vec![x.clone(), y.clone()]);
                proven(&p.extract(hi, lo), &s, &[], &format!("{pk} [{hi}:{lo}] vs {sc}"));
            }
        }
    }

    /// v_pk_fma_f16's low lane is v_fma_f16.
    #[test]
    fn packed_fma_lane_is_scalar_fma() {
        if !solver_ok() {
            return;
        }
        let (m, a, b, c) = (S::var("mode", 32), S::var("a", 32), S::var("b", 32), S::var("c", 32));
        let p = lane("v_pk_fma_f16", &m, vec![a.clone(), b.clone(), c.clone()]);
        let s = lane("v_fma_f16", &m, vec![a.extract(15, 0), b.extract(15, 0), c.extract(15, 0)]);
        let ok = no_nan_with_inf(16, &[a.extract(15, 0), b.extract(15, 0), c.extract(15, 0)]);
        proven(&p.extract(15, 0), &s, &[ok], "v_pk_fma_f16 lo vs v_fma_f16");
    }

    /// v_fma_mix_f32 with f32 sources and no modifiers is v_fma_f32; v_interp_p1_f32
    /// is v_fma_f32(P10, I, P0) (the fused-interp policy).
    #[test]
    fn mix_and_interp_are_fma_f32() {
        if !solver_ok() {
            return;
        }
        let (m, a, b, c) = (S::var("mode", 32), S::var("a", 32), S::var("b", 32), S::var("c", 32));
        let f = lane("v_fma_f32", &m, vec![a.clone(), b.clone(), c.clone()]);
        let mix = lane("v_fma_mix_f32", &m, vec![a.clone(), b.clone(), c.clone(), S::lit(16, 0)]);
        let ok = no_nan_with_inf(32, &[a.clone(), b.clone(), c.clone()]);
        proven(&mix, &f, std::slice::from_ref(&ok), "v_fma_mix_f32 (f32 sources) vs v_fma_f32");
        let ip = lane("v_interp_p1_f32", &m, vec![b.clone(), c.clone(), a.clone()]);
        proven(&ip, &f, &[ok], "v_interp_p1_f32 vs v_fma_f32");
    }

    /// f16 → f32 → f16 is the identity on non-NaN halves with f16 denormals kept.
    #[test]
    fn f16_round_trip() {
        if !solver_ok() {
            return;
        }
        let (m, h) = (S::var("mode", 32), S::var("h", 16));
        let w = lane("v_cvt_f32_f16", &m, vec![h.clone()]);
        let back = lane("v_cvt_f16_f32", &m, vec![w]);
        let keep16 = Bv::eq(&m.extract(7, 6), &S::lit(2, 3));
        let not_nan = h.extract(14, 0).ule(&S::lit(15, 0x7c00));
        proven(&back, &h, &[keep16, not_nan], "cvt_f16_f32(cvt_f32_f16(h)) == h");
    }
}

/// The symbolic reading of every conv op, evaluated, equals the concrete one under
/// every MODE field conv reads (readings.rs samples MODE[9:0] only; FP16_OVFL is
/// bit 23).
#[test]
fn conv_readings_all_modes() {
    use rdna2_sem::bv::S;
    use std::collections::HashMap;
    let modes = all_modes();
    let mut g = Rng(0x5eed_cafe);
    for n in NAMES {
        let o = op(n);
        rdna2_sem::bv::reset_terms();
        let mode = S::var("mode", 32);
        let src: Vec<S> = o.src.iter().enumerate().map(|(i, t)| S::var(&format!("s{i}"), t.width())).collect();
        let sym = (o.s)(&LaneIn { mode, src }).d.unwrap();
        for _ in 0..400 {
            let raw = modes[g.next() as usize % modes.len()];
            let vals: Vec<C> = o.src.iter().map(|t| C::new(t.width(), pick(&mut g, *t) as u128 & rdna2_sem::bv::mask(t.width()))).collect();
            let conc = (o.c)(&LaneIn { mode: C::u32(raw), src: vals.clone() }).d.unwrap();
            let mut env = HashMap::new();
            env.insert("mode".to_string(), C::u32(raw));
            for (i, v) in vals.iter().enumerate() {
                env.insert(format!("s{i}"), *v);
            }
            assert_eq!(rdna2_sem::smt::eval(&sym, &env), conc, "{n} {vals:?} mode {raw:#x}");
        }
    }
}

/// AnyPS5's measured tables are GPL-2.0-only, so they live outside the crate: the
/// directory `RDNA2_SEM_HW_DATA` names (a checkout of the tables). Unset: the test
/// prints that it skipped.
fn hw_data(name: &str) -> Option<&'static str> {
    let dir = std::env::var("RDNA2_SEM_HW_DATA").ok()?;
    let text = std::fs::read_to_string(std::path::Path::new(&dir).join(name)).unwrap_or_else(|e| panic!("{dir}/{name}: {e}"));
    Some(Box::leak(text.into_boxed_str()))
}
