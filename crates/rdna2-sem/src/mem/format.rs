//! Buffer and image data formats (RDNA2 guide, table 47) and the conversions the
//! texture unit applies between memory and VGPRs.
//!
//! Field layout: a format name lists its fields from the most significant down, so
//! `2_10_10_10` keeps X in bits 9:0 and W in 31:30, and `10_11_11_FLOAT` keeps X
//! (11 bits) lowest and Z (10 bits) highest (Mesa maps DXGI R11G11B10 to it).
//!
//! The guide gives the formats but not the rounding of the conversions. The rules
//! here are the ones measured on RDNA2 (gfx1036, gfx1031) and RDNA3.5 (gfx1150) by
//! the Leonida project (docs/buffer_formats.md and tests/semantic/test_buffer_*;
//! facts only, no code taken):
//! - UNORM/SNORM to float (f32, and f16 for d16): the correctly rounded quotient,
//!   rounded once (computed here exactly from the repeating binary fraction
//!   c/(2^n−1)); the most negative SNORM code is −1.
//! - USCALED/SSCALED loads: the integer as a float. Stores convert them as UNORM/SNORM.
//! - Float to UNORM/SNORM stores: NaN → 0, clamp, the exact product rounded to
//!   nearest even, except a 2-bit SNORM field, where a half rounds away from zero.
//! - UINT/SINT stores and d16 loads saturate.
//! - Narrowing to f16 (16_FLOAT stores, d16 loads of 32-bit floats) and to the
//!   unsigned 11/10-bit floats: toward zero, a finite overflow gives the largest
//!   finite value, infinities stay, a NaN keeps its sign (not for the unsigned
//!   floats) and its top payload bits, or payload 1 when those are 0; unsigned floats
//!   store 0 for every negative value, −0 and −∞.
//! - Widening half and small floats: exact; a NaN keeps sign and payload, not quieted.

use super::{IntNarrow, Policy};
use crate::bv::{Bv, mask};
use crate::fp::{self, Ctl, F16, F32, Fmt};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Num {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

impl Num {
    pub fn is_int(self) -> bool {
        matches!(self, Num::Uint | Num::Sint)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Info {
    /// Element size in bytes.
    pub bytes: u32,
    /// (lowest bit, width) of X, Y, Z, W present in memory.
    pub comps: Vec<(u32, u32)>,
    pub num: Num,
}

const N6: [Num; 6] = [
    Num::Unorm,
    Num::Snorm,
    Num::Uscaled,
    Num::Sscaled,
    Num::Uint,
    Num::Sint,
];
const N7: [Num; 7] = [
    Num::Unorm,
    Num::Snorm,
    Num::Uscaled,
    Num::Sscaled,
    Num::Uint,
    Num::Sint,
    Num::Float,
];
const N3: [Num; 3] = [Num::Uint, Num::Sint, Num::Float];

fn same(w: u32, n: u32) -> Vec<(u32, u32)> {
    (0..n).map(|i| (i * w, w)).collect()
}

/// The formats the guide lists for buffers and images (1..=77). Others (the
/// image-only formats 128+, and 30-35, 37-42, 46, 47, which the RDNA2 guide does
/// not list) have no exact conversion here: [`decode`] and [`encode`] leave them
/// uninterpreted.
pub fn info(fmt: u32) -> Option<Info> {
    let i = |bytes, comps, num| Some(Info { bytes, comps, num });
    match fmt {
        1..=6 => i(1, same(8, 1), N6[(fmt - 1) as usize]),
        7..=13 => i(2, same(16, 1), N7[(fmt - 7) as usize]),
        14..=19 => i(2, same(8, 2), N6[(fmt - 14) as usize]),
        20..=22 => i(4, same(32, 1), N3[(fmt - 20) as usize]),
        23..=29 => i(4, same(16, 2), N7[(fmt - 23) as usize]),
        36 => i(4, vec![(0, 11), (11, 11), (22, 10)], Num::Float),
        43 => i(4, vec![(0, 10), (10, 11), (21, 11)], Num::Float),
        44 | 45 | 48 | 49 => {
            let num = [
                Num::Unorm,
                Num::Snorm,
                Num::Uscaled,
                Num::Sscaled,
                Num::Uint,
                Num::Sint,
            ][(fmt - 44) as usize];
            i(4, vec![(0, 2), (2, 10), (12, 10), (22, 10)], num)
        }
        50..=55 => i(
            4,
            vec![(0, 10), (10, 10), (20, 10), (30, 2)],
            N6[(fmt - 50) as usize],
        ),
        56..=61 => i(4, same(8, 4), N6[(fmt - 56) as usize]),
        62..=64 => i(8, same(32, 2), N3[(fmt - 62) as usize]),
        65..=71 => i(8, same(16, 4), N7[(fmt - 65) as usize]),
        72..=74 => i(12, same(32, 3), N3[(fmt - 72) as usize]),
        75..=77 => i(16, same(32, 4), N3[(fmt - 75) as usize]),
        _ => None,
    }
}

/// Every format with an exact conversion.
pub fn known() -> Vec<u32> {
    (0..256).filter(|f| info(*f).is_some()).collect()
}

/// Uninterpreted conversions of formats without an exact rule: (format 8 bits,
/// raw 128 bits) -> 4 × 32 (or 4 × 16 in the low 64 for d16).
pub const UF_DECODE: &str = "fmt_decode";
pub const UF_DECODE16: &str = "fmt_decode_d16";
/// (format 8 bits, components 128 bits) -> raw 128 bits.
pub const UF_ENCODE: &str = "fmt_encode";
pub const UF_ENCODE16: &str = "fmt_encode_d16";

fn ctl<B: Bv>() -> Ctl<B> {
    Ctl {
        policy: crate::fp::Policy::RDNA2,
        ..Ctl::ieee()
    }
}

/// The float format of a small unsigned float field (`bits` 10 or 11), as a
/// signed format of one more bit.
fn small_float(bits: u32) -> Fmt {
    Fmt { e: 5, m: bits - 5 }
}

/// Correctly rounded c / (2^n − 1) for an `n`-bit unsigned c, in format `f`.
pub fn unorm_to_float<B: Bv>(f: Fmt, c: &B) -> B {
    let n = c.width();
    let one = one_of::<B>(f);
    if n == 1 {
        return B::ite(&c.bit(0), &one, &B::zero(f.w()));
    }
    // c/(2^n−1) = 0.ccc… in binary (c repeated forever). Keep enough copies for
    // the top set bit plus m+3 bits, then a sticky bit for the infinite rest.
    let need = (n - 1) + f.m + 4;
    let k = need.div_ceil(n);
    let mut sig = c.clone();
    for _ in 1..k {
        sig = sig.concat(c);
    }
    let sig = sig.concat(&c.any());
    let exp = B::lit(fp::EW, (-1i64) as u128 & mask(fp::EW));
    let r = fp::round_pack(f, &B::f(), &exp, &sig, &ctl());
    B::ite(&c.eq(&B::ones(n)), &one, &r)
}

/// max(c / (2^(n−1) − 1), −1) for an `n`-bit signed c, in format `f`.
pub fn snorm_to_float<B: Bv>(f: Fmt, c: &B) -> B {
    let n = c.width();
    let neg = c.msb();
    let mag = B::ite(&neg, &c.neg(), c).trunc(n - 1);
    let m = unorm_to_float(f, &mag);
    let sgn = B::ite(&neg, &B::lit(f.w(), f.sign_bit()), &B::zero(f.w()));
    let v = m.or(&sgn);
    let v = B::ite(&mag.is_zero(), &B::zero(f.w()), &v);
    // The most negative code is −1 too.
    let most_neg = c.eq(&B::lit(n, 1u128 << (n - 1)));
    B::ite(
        &most_neg,
        &one_of::<B>(f).or(&B::lit(f.w(), f.sign_bit())),
        &v,
    )
}

fn one_of<B: Bv>(f: Fmt) -> B {
    B::lit(f.w(), (f.bias() as u128) << f.m)
}

/// round_to_nearest_even(x × (2^n − 1)) for a float `x` (format `fin`) known to be
/// in (0, 1); 0 for smaller x. Exact: x × 2^F is an integer for every x that can
/// round to a nonzero result.
fn scale_round<B: Bv>(fin: Fmt, x: &B, n: u32) -> B {
    let u = fp::unpack(fin, x);
    let f = n + fin.m + 2;
    let w = 64;
    assert!(f + n + 1 < w);
    // X = sig × 2^(exp − m + F); exp ≤ −1 here.
    let s = u.exp.add(&B::lit(fp::EW, (f - fin.m) as u128));
    let tiny = s.slt(&B::zero(fp::EW));
    let xv = u.sig.zext(w).shl(&s.resize(w));
    let xv = B::ite(&tiny, &B::zero(w), &xv);
    let p = xv.mul(&B::lit(w, mask(n)));
    let i = p.lshri(f);
    let frac = p.andi(mask(f));
    let half = B::lit(w, 1u128 << (f - 1));
    let up = frac.ugt(&half).bor(&frac.eq(&half).band(&i.bit(0)));
    i.add(&up.zext(w)).trunc(n)
}

/// Float (format `fin`) to `n`-bit UNORM: NaN → 0, clamp to [0, 1], × (2^n − 1),
/// nearest even.
pub fn float_to_unorm<B: Bv>(fin: Fmt, x: &B, n: u32) -> B {
    let x = fp::flush_in(fin, x, &B::t());
    let neg_or_zero = fp::sign(fin, &x).bor(&fp::is_zero(fin, &x));
    let ge1 = x.uge(&one_of::<B>(fin)).band(&fp::sign(fin, &x).not());
    let r = scale_round(fin, &x, n);
    let r = B::ite(&ge1, &B::ones(n), &r);
    let r = B::ite(&neg_or_zero, &B::zero(n), &r);
    B::ite(&fp::is_nan(fin, &x), &B::zero(n), &r)
}

/// Float to `n`-bit SNORM: NaN → 0, clamp to [−1, 1], × (2^(n−1) − 1), nearest even.
pub fn float_to_snorm<B: Bv>(fin: Fmt, x: &B, n: u32) -> B {
    let s = fp::sign(fin, x);
    let a = fp::abs(fin, x);
    let mag = if n == 2 {
        // Measured: the 2-bit field rounds a half away from zero (|x| ≥ 0.5 → 1).
        let half = B::lit(fin.w(), ((fin.bias() - 1) as u128) << fin.m);
        let a = fp::flush_in(fin, &a, &B::t());
        a.uge(&half).zext(n)
    } else {
        float_to_unorm(fin, &a, n - 1).zext(n)
    };
    let r = B::ite(&s, &mag.neg(), &mag);
    B::ite(&fp::is_nan(fin, x), &B::zero(n), &r)
}

/// An integer of width ≥ `n` narrowed to `n` bits.
fn narrow_int<B: Bv>(x: &B, n: u32, signed: bool, p: IntNarrow) -> B {
    let w = x.width();
    if w == n {
        return x.clone();
    }
    if w < n {
        return if signed { x.sext(n) } else { x.zext(n) };
    }
    match p {
        IntNarrow::Truncate => x.trunc(n),
        IntNarrow::Clamp => {
            if signed {
                let max = B::lit(w, mask(n - 1));
                let min = B::lit(w, mask(w) ^ mask(n - 1));
                x.smin(&max).smax(&min).trunc(n)
            } else {
                x.umin(&B::lit(w, mask(n))).trunc(n)
            }
        }
    }
}

/// Exact widening of a float field (signed format `from`) to `to`; a NaN keeps its
/// sign and payload (shifted up) and is not quieted.
fn widen<B: Bv>(from: Fmt, to: Fmt, x: &B) -> B {
    let mut c: Ctl<B> = ctl();
    c.ieee = B::f();
    let r = fp::convert(from, to, x, &c);
    let pay = fp::man(from, x).zext(to.m).shli(to.m - from.m);
    let nan = fp::sign(from, x).concat(&B::ones(to.e)).concat(&pay);
    B::ite(&fp::is_nan(from, x), &nan, &r)
}

/// Narrowing toward zero with saturation (finite overflow → largest finite); a NaN
/// keeps sign and top payload bits, or payload 1 when those are all zero.
fn narrow<B: Bv>(from: Fmt, to: Fmt, x: &B) -> B {
    let c: Ctl<B> = ctl::<B>().with_round(fp::rm::RTZ);
    let r = fp::convert(from, to, x, &c);
    let top = fp::man(from, x).extract(from.m - 1, from.m - to.m);
    let top = B::ite(&top.is_zero(), &B::lit(to.m, 1), &top);
    let nan = fp::sign(from, x).concat(&B::ones(to.e)).concat(&top);
    B::ite(&fp::is_nan(from, x), &nan, &r)
}

/// One memory field to a VGPR component: 32 bits, or 16 with `d16`.
fn decode_field<B: Bv>(num: Num, v: &B, d16: bool, p: &Policy) -> B {
    let n = v.width();
    let of = if d16 { F16 } else { F32 };
    let ow = of.w();
    match num {
        Num::Unorm => unorm_to_float(of, v),
        Num::Snorm => snorm_to_float(of, v),
        Num::Uscaled => fp::from_int(of, &v.zext(32), false, &ctl()),
        Num::Sscaled => fp::from_int(of, &v.sext(32), true, &ctl()),
        Num::Uint => narrow_int(v, ow, false, p.int_narrow),
        Num::Sint => narrow_int(v, ow, true, p.int_narrow),
        Num::Float => match n {
            32 if !d16 => v.clone(),
            32 => narrow(F32, F16, v),
            16 if d16 => v.clone(),
            16 => widen(F16, F32, v),
            10 | 11 => widen(small_float(n), of, &B::f().concat(v)),
            _ => unreachable!("float field of {n} bits"),
        },
    }
}

/// One VGPR component (32 bits, or 16 with `d16`) to an `n`-bit memory field.
fn encode_field<B: Bv>(num: Num, v: &B, n: u32, d16: bool, p: &Policy) -> B {
    let inf = if d16 { F16 } else { F32 };
    match num {
        Num::Unorm => float_to_unorm(inf, v, n),
        Num::Snorm => float_to_snorm(inf, v, n),
        // Measured: a SCALED store converts as NORM (it does not undo the load's
        // "not divided").
        Num::Uscaled => float_to_unorm(inf, v, n),
        Num::Sscaled => float_to_snorm(inf, v, n),
        Num::Uint => narrow_int(v, n, false, p.int_narrow),
        Num::Sint => narrow_int(v, n, true, p.int_narrow),
        Num::Float => match n {
            32 if !d16 => v.clone(),
            32 => widen(F16, F32, v),
            16 if d16 => v.clone(),
            16 => narrow(F32, F16, v),
            10 | 11 => {
                // Unsigned: every negative value (not NaN), −0 and −∞ become +0.
                let sf = small_float(n);
                let neg = fp::sign(inf, v).band(&fp::is_nan(inf, v).not());
                let r = narrow(inf, sf, v);
                B::ite(&neg, &B::zero(n), &r.trunc(n))
            }
            _ => unreachable!("float field of {n} bits"),
        },
    }
}

/// What a channel the format lacks reads as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fill {
    /// Channel c reads channel c mod n (measured through a V#, before DST_SEL).
    Repeat,
    /// 0 (MTBUF: the instruction names X000, XY00, XYZ0 or XYZW).
    Zero,
}

/// Decodes a concrete format's element (`raw`, at least `bytes × 8` bits) into
/// X, Y, Z, W (32 bits each, 16 with `d16`).
pub fn decode_known<B: Bv>(fmt: u32, raw: &B, d16: bool, p: &Policy, fill: Fill) -> [B; 4] {
    let inf = info(fmt).expect("known format");
    let n = inf.comps.len();
    let fields: Vec<B> = inf
        .comps
        .iter()
        .map(|&(lo, w)| decode_field(inf.num, &raw.extract(lo + w - 1, lo), d16, p))
        .collect();
    std::array::from_fn(|i| match (i < n, fill) {
        (true, _) | (false, Fill::Repeat) => fields[i % n].clone(),
        (false, Fill::Zero) => B::zero(if d16 { 16 } else { 32 }),
    })
}

/// Encodes X, Y, Z, W (32 or 16 bits) into a concrete format's element of
/// `bytes × 8` bits; components the format lacks are dropped.
pub fn encode_known<B: Bv>(fmt: u32, comps: &[B; 4], d16: bool, p: &Policy) -> B {
    let inf = info(fmt).expect("known format");
    let mut out: Option<B> = None;
    let mut used = 0;
    for (i, &(lo, w)) in inf.comps.iter().enumerate() {
        assert_eq!(lo, used);
        let f = encode_field(inf.num, &comps[i], w, d16, p);
        out = Some(match out {
            None => f,
            Some(o) => f.concat(&o),
        });
        used += w;
    }
    let o = out.unwrap();
    if used < inf.bytes * 8 {
        B::zero(inf.bytes * 8 - used).concat(&o)
    } else {
        o
    }
}

fn pack4<B: Bv>(c: &[B; 4]) -> B {
    c[3].concat(&c[2]).concat(&c[1]).concat(&c[0])
}

fn unpack4<B: Bv>(v: &B, w: u32) -> [B; 4] {
    std::array::from_fn(|i| v.extract(w * i as u32 + w - 1, w * i as u32))
}

/// Decodes the element at the low end of `raw128` (128 bits) for a format given as
/// an 8-bit value, concrete or symbolic.
pub fn decode<B: Bv>(fmt: &B, raw128: &B, d16: bool, p: &Policy, fill: Fill) -> [B; 4] {
    assert_eq!(fmt.width(), 8);
    assert_eq!(raw128.width(), 128);
    let w = if d16 { 16 } else { 32 };
    let unknown = || {
        let r = B::uf(
            if d16 { UF_DECODE16 } else { UF_DECODE },
            &[fmt.clone(), raw128.clone()],
            128,
        );
        unpack4(&r, w)
    };
    if let Some(k) = fmt.konst() {
        return if info(k as u32).is_some() {
            decode_known(k as u32, raw128, d16, p, fill)
        } else {
            unknown()
        };
    }
    let mut acc = pack4(&unknown());
    for k in known() {
        acc = B::ite(
            &fmt.eqi(k as u128),
            &pack4(&decode_known(k, raw128, d16, p, fill)),
            &acc,
        );
    }
    unpack4(&acc, w)
}

/// Encodes components for a format given as an 8-bit value: (raw 128 bits, the
/// element's byte count as 8 bits).
pub fn encode<B: Bv>(fmt: &B, comps: &[B; 4], d16: bool, p: &Policy) -> (B, B) {
    let packed = pack4(comps);
    let packed = if d16 {
        B::zero(64).concat(&packed)
    } else {
        packed
    };
    let unknown = B::uf(
        if d16 { UF_ENCODE16 } else { UF_ENCODE },
        &[fmt.clone(), packed],
        128,
    );
    let unknown_bytes = B::uf("fmt_bytes", std::slice::from_ref(fmt), 8);
    if let Some(k) = fmt.konst() {
        return match info(k as u32) {
            Some(inf) => (
                encode_known(k as u32, comps, d16, p).zext(128),
                B::lit(8, inf.bytes as u128),
            ),
            None => (unknown, unknown_bytes),
        };
    }
    let (mut raw, mut bytes) = (unknown, unknown_bytes);
    for k in known() {
        let inf = info(k).unwrap();
        let hit = fmt.eqi(k as u128);
        raw = B::ite(&hit, &encode_known(k, comps, d16, p).zext(128), &raw);
        bytes = B::ite(&hit, &B::lit(8, inf.bytes as u128), &bytes);
    }
    (raw, bytes)
}

/// Element size in bytes (8 bits) of a format given as an 8-bit value.
pub fn bytes<B: Bv>(fmt: &B) -> B {
    if let Some(k) = fmt.konst() {
        return match info(k as u32) {
            Some(inf) => B::lit(8, inf.bytes as u128),
            None => B::uf("fmt_bytes", std::slice::from_ref(fmt), 8),
        };
    }
    let mut b = B::uf("fmt_bytes", std::slice::from_ref(fmt), 8);
    for k in known() {
        b = B::ite(
            &fmt.eqi(k as u128),
            &B::lit(8, info(k).unwrap().bytes as u128),
            &b,
        );
    }
    b
}
