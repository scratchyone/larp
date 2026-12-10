// SPDX-License-Identifier: GPL-3.0-or-later
//! The farith opcodes against an independent reference: rustc_apfloat for the
//! arithmetic, native f64 for compares and min/max, with the RDNA2 rules (denormal
//! flushing, NaN choice, FP16_OVFL, legacy zero rule) applied around it as
//! separately written code. The rules themselves come from hardware rows
//! (`hw_farith.rs`); this checks that the bit-vector definitions compute them on
//! every input.
//!
//! The default tests run random and edge inputs. The `#[ignore]`d ones are the
//! exhaustive f16 passes and the 10^7-input f32/f64 pass; run them on a big box:
//! `FARITH_SHARD=i/n cargo test --release --test farith_ref -- --ignored` (each
//! shard takes the a-operands with a % n == i and uses every core).

// The unordered predicates are negated ordered compares on purpose.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use rdna2_sem::bv::C;
use rdna2_sem::ops::{self, LaneIn};
use rustc_apfloat::ieee::{Double, Half, Single};
use rustc_apfloat::{Float, FloatConvert, Round};

const RMS: [Round; 4] = [
    Round::NearestTiesToEven,
    Round::TowardPositive,
    Round::TowardNegative,
    Round::TowardZero,
];

// ---------------------------------------------------------------------------
// MODE.

#[derive(Clone, Copy, Debug)]
struct Mode {
    rm: usize,
    den_in: bool,
    den_out: bool,
    ieee: bool,
    ovfl: bool,
}

impl Mode {
    /// The MODE value for an op on a `w`-bit format. The fields the op must not read
    /// get different settings, so reading the wrong field shows.
    fn reg(self, w: u32) -> u32 {
        let den = (self.den_in as u32) | (self.den_out as u32) << 1;
        let other_rm = 3 - self.rm as u32;
        let (round, d) = if w == 32 {
            (self.rm as u32 | other_rm << 2, den << 4 | (!den & 3) << 6)
        } else {
            ((self.rm as u32) << 2 | other_rm, den << 6 | (!den & 3) << 4)
        };
        round | d | 1 << 8 | (self.ieee as u32) << 9 | (self.ovfl as u32) << 23
    }
    /// What a raw MODE value means for an op on a `w`-bit format.
    fn of(raw: u32, w: u32) -> Mode {
        let (rm, den) = if w == 32 {
            (raw & 3, raw >> 4 & 3)
        } else {
            (raw >> 2 & 3, raw >> 6 & 3)
        };
        Mode {
            rm: rm as usize,
            den_in: den & 1 != 0,
            den_out: den & 2 != 0,
            ieee: raw >> 9 & 1 != 0,
            ovfl: raw >> 23 & 1 != 0,
        }
    }
    fn all() -> Vec<Mode> {
        let mut v = Vec::new();
        for rm in 0..4 {
            for den in 0..4 {
                for ieee in [false, true] {
                    for ovfl in [false, true] {
                        v.push(Mode {
                            rm,
                            den_in: den & 1 != 0,
                            den_out: den & 2 != 0,
                            ieee,
                            ovfl,
                        });
                    }
                }
            }
        }
        v
    }
}

fn run(op: &str, mode: u32, src: &[u128]) -> u128 {
    static OPS: std::sync::OnceLock<std::collections::HashMap<&'static str, ops::Op>> =
        std::sync::OnceLock::new();
    let o = OPS
        .get_or_init(|| ops::all().into_iter().map(|o| (o.name, o)).collect())
        .get(op)
        .unwrap_or_else(|| panic!("no op {op}"));
    let s: Vec<C> = o
        .src
        .iter()
        .zip(src)
        .map(|(t, &x)| C::new(t.width(), x))
        .collect();
    let r = (o.c)(&LaneIn {
        mode: C::u32(mode),
        src: s,
    });
    r.d.or(r.sd).unwrap().v
}

// ---------------------------------------------------------------------------
// Bit-level helpers of the reference.

#[derive(Clone, Copy)]
struct F {
    w: u32,
    m: u32,
}
const H: F = F { w: 16, m: 10 };
const S: F = F { w: 32, m: 23 };
const D: F = F { w: 64, m: 52 };

impl F {
    fn sign(self) -> u128 {
        1 << (self.w - 1)
    }
    fn exp(self) -> u128 {
        (self.sign() - 1) & !((1 << self.m) - 1)
    }
    fn nan(self, x: u128) -> bool {
        x & (self.sign() - 1) > self.exp()
    }
    fn snan(self, x: u128) -> bool {
        self.nan(x) && x & (1 << (self.m - 1)) == 0
    }
    fn inf(self, x: u128) -> bool {
        x & (self.sign() - 1) == self.exp()
    }
    fn denorm(self, x: u128) -> bool {
        x & self.exp() == 0 && x & ((1 << self.m) - 1) != 0
    }
    fn zero(self, x: u128) -> bool {
        x & (self.sign() - 1) == 0
    }
    fn flush(self, x: u128, keep: bool) -> u128 {
        if !keep && self.denorm(x) {
            x & self.sign()
        } else {
            x
        }
    }
    fn quiet(self, x: u128, ieee: bool) -> u128 {
        if ieee { x | 1 << (self.m - 1) } else { x }
    }
    fn default_nan(self) -> u128 {
        self.sign() | self.exp() | 1 << (self.m - 1)
    }
    fn neg(self, x: u128) -> u128 {
        x ^ self.sign()
    }
}

/// Arithmetic in format `f` through apfloat.
fn ap(f: F, op: char, a: u128, b: u128, c: u128, rm: Round) -> u128 {
    macro_rules! go {
        ($t:ty) => {{
            let (a, b, c) = (<$t>::from_bits(a), <$t>::from_bits(b), <$t>::from_bits(c));
            match op {
                '+' => a.add_r(b, rm).value.to_bits(),
                '*' => a.mul_r(b, rm).value.to_bits(),
                _ => a.mul_add_r(b, c, rm).value.to_bits(),
            }
        }};
    }
    match f.w {
        16 => go!(Half),
        32 => go!(Single),
        _ => go!(Double),
    }
}

/// A rounding of |x| equal to rounding x in `rm` (directed modes swap for negatives).
fn rm_abs(rm: Round, neg: bool) -> Round {
    match (rm, neg) {
        (Round::TowardPositive, true) => Round::TowardNegative,
        (Round::TowardNegative, true) => Round::TowardPositive,
        _ => rm,
    }
}

/// Whether the exact value `e` (as f64, exact) rounded to `f`'s precision with an
/// unbounded exponent is below `f`'s smallest normal: scale |e| into the normal
/// range, round there, compare with the scaled boundary.
fn tiny_unbounded(f: F, e: f64, rm: Round) -> bool {
    let mut li = false;
    let emin = if f.w == 16 { -14 } else { -126 };
    let k = -emin;
    let a = e.abs();
    if a >= 2f64.powi(emin) {
        return false;
    }
    if a < 2f64.powi(emin - 4) {
        return true;
    }
    let s = Double::from_bits((a * 2f64.powi(k)).to_bits() as u128);
    let r = rm_abs(rm, e < 0.0);
    let back = if f.w == 16 {
        let h: Half = s.convert_r(r, &mut li).value;
        f64::from_bits(Double::to_bits(h.convert(&mut li).value) as u64)
    } else {
        let h: Single = s.convert_r(r, &mut li).value;
        f32::from_bits(h.to_bits() as u32) as f64
    };
    back < 2f64.powi(emin + k)
}

fn to_f64(f: F, x: u128) -> f64 {
    let mut li = false;
    match f.w {
        16 => f64::from_bits(Double::to_bits(Half::from_bits(x).convert(&mut li).value) as u64),
        32 => f32::from_bits(x as u32) as f64,
        _ => f64::from_bits(x as u64),
    }
}

fn ovfl16(m: Mode, r: u128, srcs: &[u128]) -> u128 {
    if m.ovfl && H.inf(r) && srcs.iter().all(|&s| !H.inf(s) && !H.nan(s)) {
        (r & 0x8000) | 0x7bff
    } else {
        r
    }
}

// ---------------------------------------------------------------------------
// Reference ops.

/// a + b, a − b, b − a (subrev), a × b in format f.
fn ref_bin(f: F, op: &str, a: u128, b: u128, m: Mode) -> u128 {
    let rm = RMS[m.rm];
    let (mut x, mut y) = (f.flush(a, m.den_in), f.flush(b, m.den_in));
    let k = match op {
        "add" => '+',
        "sub" => {
            y = f.neg(y);
            '+'
        }
        "subrev" => {
            x = f.neg(x);
            '+'
        }
        _ => '*',
    };
    let r = if f.nan(x) {
        f.quiet(x, m.ieee)
    } else if f.nan(y) {
        f.quiet(y, m.ieee)
    } else {
        let r = ap(f, k, x, y, 0, rm);
        if f.nan(r) {
            f.default_nan()
        } else if !m.den_out
            && k == '*'
            && !f.zero(r)
            && !f.inf(r)
            && f.w <= 32
            && tiny_unbounded(f, to_f64(f, x) * to_f64(f, y), rm)
        {
            // f16 and f32 products are exact in f64.
            r & f.sign()
        } else {
            f.flush(r, m.den_out)
        }
    };
    if f.w == 16 { ovfl16(m, r, &[a, b]) } else { r }
}

fn ref_fma(f: F, a: u128, b: u128, c: u128, m: Mode) -> u128 {
    let rm = RMS[m.rm];
    let (x, y, z) = (
        f.flush(a, m.den_in),
        f.flush(b, m.den_in),
        f.flush(c, m.den_in),
    );
    let invalid_product = (f.inf(x) && f.zero(y)) || (f.zero(x) && f.inf(y));
    let r = if invalid_product {
        f.default_nan()
    } else if let Some(&n) = [x, y, z].iter().find(|&&v| f.nan(v)) {
        f.quiet(n, m.ieee)
    } else {
        let r = ap(f, 'f', x, y, z, rm);
        if f.nan(r) {
            f.default_nan()
        } else if m.den_out || f.zero(r) || f.inf(r) {
            r
        } else if f.zero(z) {
            // A zero addend: the product's rule.
            if tiny_unbounded(f, to_f64(f, x) * to_f64(f, y), rm) {
                r & f.sign()
            } else {
                r
            }
        } else if f.w == 16 {
            // f16: unbounded tininess of the exact result (exact in f64: 22-bit
            // product and an addend within 2^-24..2^16).
            let e = to_f64(f, x) * to_f64(f, y) + to_f64(f, z);
            if tiny_unbounded(f, e, rm) {
                r & f.sign()
            } else {
                r
            }
        } else {
            f.flush(r, false)
        }
    };
    if f.w == 16 {
        ovfl16(m, r, &[a, b, c])
    } else {
        r
    }
}

/// Native-float compare of input-flushed operands.
fn ref_cmp(f: F, p: &str, a: u128, b: u128, keep: bool) -> bool {
    let (x, y) = (to_f64(f, f.flush(a, keep)), to_f64(f, f.flush(b, keep)));
    match p {
        "lt" => x < y,
        "eq" => x == y,
        "le" => x <= y,
        "gt" => x > y,
        "lg" => x != y && !x.is_nan() && !y.is_nan(),
        "ge" => x >= y,
        "nge" => !(x >= y),
        "nlg" => x == y || x.is_nan() || y.is_nan(),
        "ngt" => !(x > y),
        "nle" => !(x <= y),
        "neq" => x != y,
        "nlt" => !(x < y),
        _ => unreachable!(),
    }
}

fn ref_minmax(f: F, max: bool, a: u128, b: u128, m: Mode) -> u128 {
    let (a, b) = (f.flush(a, m.den_in), f.flush(b, m.den_in));
    if m.ieee && f.snan(a) {
        return f.quiet(a, true);
    }
    if m.ieee && f.snan(b) {
        return f.quiet(b, true);
    }
    match (f.nan(a), f.nan(b)) {
        (true, true) | (false, true) => return a,
        (true, false) => return b,
        _ => {}
    }
    let (x, y) = (to_f64(f, a), to_f64(f, b));
    if x == y {
        if f.zero(a) && f.zero(b) {
            // max prefers +0, min −0.
            let a_neg = a & f.sign() != 0;
            return if a_neg != max { a } else { b };
        }
        return a;
    }
    if (x > y) == max { a } else { b }
}

fn ref_med3(f: F, a: u128, b: u128, c: u128, m: Mode) -> u128 {
    let mn = |x, y| ref_minmax(f, false, x, y, m);
    let mx = |x, y| ref_minmax(f, true, x, y, m);
    let (a, b, c) = (
        f.flush(a, m.den_in),
        f.flush(b, m.den_in),
        f.flush(c, m.den_in),
    );
    if f.nan(a) || f.nan(b) || f.nan(c) {
        return mn(mn(a, b), c);
    }
    let m3 = mx(mx(a, b), c);
    if m3 == a {
        mx(b, c)
    } else if m3 == b {
        mx(a, c)
    } else {
        mx(a, b)
    }
}

/// gfx10.1 v_mad_f32 (split, always flushing) and v_mad_legacy_f32 (split).
fn ref_mad(a: u128, b: u128, c: u128, m: Mode, legacy: bool) -> u128 {
    let m = Mode {
        den_in: false,
        den_out: false,
        ..m
    };
    let (x, y) = (S.flush(a, false), S.flush(b, false));
    let p = if legacy && (S.zero(x) || S.zero(y)) {
        0
    } else {
        ref_bin(S, "mul", x, y, m)
    };
    ref_bin(S, "add", p, c, m)
}

fn class_ref(x: u32) -> u32 {
    let v = f32::from_bits(x);
    let neg = x >> 31 != 0;
    let k = if v.is_nan() {
        if x & 0x40_0000 == 0 { 0 } else { 1 }
    } else if v.is_infinite() {
        if neg { 2 } else { 9 }
    } else if v == 0.0 {
        if neg { 5 } else { 6 }
    } else if v.is_subnormal() {
        if neg { 4 } else { 7 }
    } else if neg {
        3
    } else {
        8
    };
    1 << k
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
    /// Corner-heavy values of format f.
    fn f(&mut self, f: F) -> u128 {
        let r = self.next();
        let bits = (r as u128 | (self.next() as u128) << 64) & ((1u128 << f.w) - 1);
        let man = (1u128 << f.m) - 1;
        let e1 = (1u128 << (f.w - 1 - f.m)) - 1;
        let sel = bits >> (f.w - 8) & 3;
        match r >> 59 {
            0 | 1 => bits & (f.sign() | man),
            2 => (bits & f.sign()) | f.exp() | (bits & man & 3),
            3 => (bits & f.sign()) | f.exp() | (bits & man),
            4 => (bits & !man) | (bits & 0xF),
            5 => (bits & !man) | (man - (bits & 0xF)),
            6 | 7 => (bits & (f.sign() | man)) | ((1 << f.m) * sel),
            8 => (bits & (f.sign() | man)) | ((e1 - 1 - sel) << f.m),
            9 => bits & f.sign(),
            10 | 11 => (bits & (f.sign() | man)) | ((e1 / 2 + sel * 2 - 3) << f.m),
            _ => bits,
        }
    }
}

fn shard() -> (u64, u64) {
    match std::env::var("FARITH_SHARD") {
        Ok(s) => {
            let (i, n) = s.split_once('/').unwrap();
            (i.parse().unwrap(), n.parse().unwrap())
        }
        Err(_) => (0, 1),
    }
}

/// Runs `each(a)` for this shard's a in 0..count across every core; returns the
/// number of checks and the failures (at most a few per thread).
fn par(count: u64, each: impl Fn(u64, &mut Vec<String>) -> u64 + Sync) -> (u64, Vec<String>) {
    let (si, sn) = shard();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1);
    let out = std::sync::Mutex::new((0u64, Vec::new()));
    std::thread::scope(|s| {
        for t in 0..threads {
            let (each, out) = (&each, &out);
            s.spawn(move || {
                let (mut n, mut bad) = (0, Vec::new());
                let mut a = si + t * sn;
                while a < count && bad.len() <= 20 {
                    n += each(a, &mut bad);
                    a += sn * threads;
                }
                let mut o = out.lock().unwrap();
                o.0 += n;
                o.1.extend(bad);
            });
        }
    });
    out.into_inner().unwrap()
}

fn report(name: &str, (n, bad): (u64, Vec<String>)) {
    eprintln!(
        "{name}: {n} checks, {} failures (shard {:?})",
        bad.len(),
        shard()
    );
    assert!(
        bad.is_empty(),
        "{name}: {}",
        bad[..bad.len().min(10)].join("\n")
    );
}

fn chk(op: &str, w: u32, m: Mode, src: &[u128], want: u128, bad: &mut Vec<String>) -> u64 {
    chk_raw(op, m.reg(w), m, src, want, bad)
}

fn chk_raw(op: &str, raw: u32, m: Mode, src: &[u128], want: u128, bad: &mut Vec<String>) -> u64 {
    let got = run(op, raw, src);
    if got != want {
        bad.push(format!("{op} {src:x?} {m:?}: {got:#x} want {want:#x}"));
    }
    1
}

const F32_BIN: [(&str, &str); 4] = [
    ("v_add_f32", "add"),
    ("v_sub_f32", "sub"),
    ("v_subrev_f32", "subrev"),
    ("v_mul_f32", "mul"),
];
const F16_BIN: [(&str, &str); 3] = [
    ("v_add_f16", "add"),
    ("v_sub_f16", "sub"),
    ("v_mul_f16", "mul"),
];
const F32_CMPS: [&str; 11] = [
    "eq", "ge", "gt", "lg", "le", "lt", "neq", "nge", "ngt", "nle", "nlt",
];
const F16_CMPS: [&str; 6] = ["eq", "gt", "le", "lt", "neq", "nlt"];

/// One random round over every farith op (except the exhaustive f16 binaries) under
/// the raw MODE value `raw`. Opcodes that share a lane function with one checked
/// here (v_fmac/fmaak_f32 = v_fma_f32, v_mac/madak_f32 = v_mad_f32, v_fmac_f16 =
/// v_fma_f16) are covered by `aliases_share_lane_functions`.
fn random_round(g: &mut Rng, raw: u32, bad: &mut Vec<String>) -> u64 {
    let (m, mh, md) = (Mode::of(raw, 32), Mode::of(raw, 16), Mode::of(raw, 64));
    let (a, b, c) = (g.f(S), g.f(S), g.f(S));
    let (h0, h1, h2) = (g.f(H), g.f(H), g.f(H));
    let (d0, d1) = (g.f(D), g.f(D));
    let mut n = 0;
    for (op, kind) in F32_BIN {
        n += chk_raw(op, raw, m, &[a, b], ref_bin(S, kind, a, b, m), bad);
    }
    for (op, kind) in F16_BIN {
        n += chk_raw(op, raw, mh, &[h0, h1], ref_bin(H, kind, h0, h1, mh), bad);
    }
    n += chk_raw(
        "v_add_f64",
        raw,
        md,
        &[d0, d1],
        ref_bin(D, "add", d0, d1, md),
        bad,
    );
    n += chk_raw("v_fma_f32", raw, m, &[a, b, c], ref_fma(S, a, b, c, m), bad);
    n += chk_raw(
        "v_mad_f32",
        raw,
        m,
        &[a, b, c],
        ref_mad(a, b, c, m, false),
        bad,
    );
    n += chk_raw(
        "v_mad_legacy_f32",
        raw,
        m,
        &[a, b, c],
        ref_mad(a, b, c, m, true),
        bad,
    );
    let (fa, fb) = (S.flush(a, m.den_in), S.flush(b, m.den_in));
    let legacy = if S.zero(fa) || S.zero(fb) {
        0
    } else {
        ref_bin(S, "mul", a, b, m)
    };
    n += chk_raw("v_mul_legacy_f32", raw, m, &[a, b], legacy, bad);
    n += chk_raw(
        "v_min_f32",
        raw,
        m,
        &[a, b],
        ref_minmax(S, false, a, b, m),
        bad,
    );
    n += chk_raw(
        "v_max_f32",
        raw,
        m,
        &[a, b],
        ref_minmax(S, true, a, b, m),
        bad,
    );
    let mn3 = ref_minmax(S, false, ref_minmax(S, false, a, b, m), c, m);
    let mx3 = ref_minmax(S, true, ref_minmax(S, true, a, b, m), c, m);
    n += chk_raw("v_min3_f32", raw, m, &[a, b, c], mn3, bad);
    n += chk_raw("v_max3_f32", raw, m, &[a, b, c], mx3, bad);
    n += chk_raw(
        "v_med3_f32",
        raw,
        m,
        &[a, b, c],
        ref_med3(S, a, b, c, m),
        bad,
    );
    n += chk_raw(
        "v_min_f16",
        raw,
        mh,
        &[h0, h1],
        ref_minmax(H, false, h0, h1, mh),
        bad,
    );
    n += chk_raw(
        "v_max_f16",
        raw,
        mh,
        &[h0, h1],
        ref_minmax(H, true, h0, h1, mh),
        bad,
    );
    n += chk_raw(
        "v_fma_f16",
        raw,
        mh,
        &[h0, h1, h2],
        ref_fma(H, h0, h1, h2, mh),
        bad,
    );
    n += chk_raw(
        "v_med3_f16",
        raw,
        mh,
        &[h0, h1, h2],
        ref_med3(H, h0, h1, h2, mh),
        bad,
    );
    for p in F32_CMPS {
        n += chk_raw(
            &format!("v_cmp_{p}_f32"),
            raw,
            m,
            &[a, b],
            ref_cmp(S, p, a, b, m.den_in) as u128,
            bad,
        );
    }
    for p in F16_CMPS {
        n += chk_raw(
            &format!("v_cmp_{p}_f16"),
            raw,
            mh,
            &[h0, h1],
            ref_cmp(H, p, h0, h1, mh.den_in) as u128,
            bad,
        );
    }
    let mask = (g.next() & 0x3ff) as u128;
    n += chk_raw(
        "v_cmp_class_f32",
        raw,
        m,
        &[a, mask],
        (class_ref(a as u32) as u128 & mask != 0) as u128,
        bad,
    );
    n
}

/// The 64 MODE settings (per format; see [`Mode::reg`]) as raw values.
fn all_raw() -> Vec<u32> {
    Mode::all().into_iter().map(|m| m.reg(32)).collect()
}

/// The console's MODE values: FLOAT_MODE 0xC0 (f32 denormals flushed, f16/f64 kept,
/// nearest even) and 0xC0 with f16/f64 round toward zero (s_setreg of MODE[3:2]),
/// each with IEEE off and on and DX10_CLAMP set.
const CONSOLE_RAW: [u32; 4] = [0x1c0, 0x3c0, 0x1cc, 0x3cc];

#[test]
fn aliases_share_lane_functions() {
    let f = |n: &str| ops::find(n).unwrap().c as usize;
    for (a, b) in [
        ("v_fmac_f32", "v_fma_f32"),
        ("v_fmaak_f32", "v_fma_f32"),
        ("v_mac_f32", "v_mad_f32"),
        ("v_madak_f32", "v_mad_f32"),
        ("v_fmac_f16", "v_fma_f16"),
    ] {
        assert_eq!(f(a), f(b), "{a} and {b}");
    }
}

// ---------------------------------------------------------------------------
// Default (quick) test.

#[test]
fn every_op_random() {
    let raws = all_raw();
    let mut g = Rng(0x1234_5678_9abc_def1);
    let mut bad = Vec::new();
    for i in 0..30_000 {
        random_round(&mut g, raws[i % raws.len()], &mut bad);
        random_round(&mut g, CONSOLE_RAW[i % 4], &mut bad);
    }
    assert!(
        bad.is_empty(),
        "{} failures:\n{}",
        bad.len(),
        bad[..bad.len().min(10)].join("\n")
    );
}

// ---------------------------------------------------------------------------
// Heavy passes (ignored by default; run with --ignored --release).

/// Every round mode with IEEE on and denormals kept; at nearest even with IEEE off,
/// denormals flushed both ways and inputs kept with outputs flushed; FP16_OVFL
/// toward −∞.
fn modes_f16_bin() -> Vec<Mode> {
    let mut v: Vec<Mode> = (0..4)
        .map(|rm| Mode {
            rm,
            den_in: true,
            den_out: true,
            ieee: true,
            ovfl: false,
        })
        .collect();
    v.push(Mode {
        rm: 0,
        den_in: false,
        den_out: false,
        ieee: false,
        ovfl: false,
    });
    v.push(Mode {
        rm: 0,
        den_in: true,
        den_out: false,
        ieee: false,
        ovfl: false,
    });
    v.push(Mode {
        rm: 2,
        den_in: true,
        den_out: true,
        ieee: false,
        ovfl: true,
    });
    v
}

#[test]
#[ignore]
fn f16_bin_exhaustive() {
    let modes = modes_f16_bin();
    report(
        "f16 add/sub/mul, all pairs x 7 modes",
        par(1 << 16, |a, bad| {
            let a = a as u128;
            let mut n = 0;
            for b in 0..1u128 << 16 {
                for &m in &modes {
                    for (op, kind) in F16_BIN {
                        n += chk(op, 16, m, &[a, b], ref_bin(H, kind, a, b, m), bad);
                    }
                }
            }
            n
        }),
    );
}

#[test]
#[ignore]
fn f16_cmp_minmax_exhaustive() {
    report(
        "f16 compares and min/max, all pairs",
        par(1 << 16, |a, bad| {
            let a = a as u128;
            let mut n = 0;
            for b in 0..1u128 << 16 {
                for keep in [false, true] {
                    let m = Mode {
                        rm: 0,
                        den_in: keep,
                        den_out: !keep,
                        ieee: false,
                        ovfl: false,
                    };
                    for p in F16_CMPS {
                        n += chk(
                            &format!("v_cmp_{p}_f16"),
                            16,
                            m,
                            &[a, b],
                            ref_cmp(H, p, a, b, keep) as u128,
                            bad,
                        );
                    }
                    for ieee in [false, true] {
                        let m = Mode { ieee, ..m };
                        n += chk(
                            "v_min_f16",
                            16,
                            m,
                            &[a, b],
                            ref_minmax(H, false, a, b, m),
                            bad,
                        );
                        n += chk(
                            "v_max_f16",
                            16,
                            m,
                            &[a, b],
                            ref_minmax(H, true, a, b, m),
                            bad,
                        );
                    }
                }
            }
            n
        }),
    );
}

/// 10^5 random rounds per MODE setting (6.4 × 10^6), then 10^7 rounds at the
/// console's MODE values: every op sees ≥ 1.64 × 10^7 inputs. Rounds are split
/// over `FARITH_SHARD` by chunk of 10^4.
#[test]
#[ignore]
fn every_op_random_stratified() {
    let raws = all_raw();
    let chunks = (64 * 10 + 1000) as u64;
    report(
        "every farith op: 1e5 rounds x 64 MODEs + 1e7 rounds at console MODEs",
        par(chunks, |chunk, bad| {
            let mut g =
                Rng((0x9e37_79b9_7f4a_7c15u64 ^ chunk.wrapping_mul(0x2545_f491_4f6c_dd1d)) | 1);
            let pick = |i: u64| {
                if chunk < 640 {
                    raws[(chunk / 10) as usize]
                } else {
                    CONSOLE_RAW[(i % 4) as usize]
                }
            };
            (0..10_000u64)
                .map(|i| random_round(&mut g, pick(i), bad))
                .sum()
        }),
    );
}
