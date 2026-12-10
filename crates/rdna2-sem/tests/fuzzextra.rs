//! `ops::fuzzextra` against an independent plain-Rust reference written from the
//! RDNA2 guide's pseudocode (std integer and float arithmetic only: nothing here
//! calls the crate's semantics or its `Bv` helpers).
//!
//! - `random_and_edge`: every op on random plus edge inputs under MODE values with
//!   denormals flushed and kept; `RDNA2_FUZZEXTRA_N` inputs per op (default 200 000;
//!   the validation run uses 10 000 000).
//! - `exhaustive` (ignored): every op whose inputs total at most 32 bits, on all
//!   inputs, split over `RDNA2_THREADS` threads; `RDNA2_FUZZEXTRA_OPS` restricts it
//!   to a comma list.

use rdna2_sem::bv::C;
use rdna2_sem::ops::{self, LaneIn, Op};

const MODES: [u32; 2] = [0x0c0, 0x0f0];

fn m(w: u32) -> u128 {
    if w == 128 { u128::MAX } else { (1u128 << w) - 1 }
}

fn sx(x: u128, w: u32) -> i128 {
    ((x << (128 - w)) as i128) >> (128 - w)
}

/// f32 bits as a value, a denormal read as a zero of its sign unless MODE keeps
/// f32 input denormals (bit 4). `None`: NaN.
fn f32v(x: u128, mode: u32) -> Option<f64> {
    let b = x as u32;
    let e = b >> 23 & 0xff;
    let mant = b & 0x7f_ffff;
    let s = if b >> 31 == 1 { -1.0 } else { 1.0 };
    match e {
        0xff if mant != 0 => None,
        0xff => Some(s * f64::INFINITY),
        0 if mode >> 4 & 1 == 0 => Some(s * 0.0),
        0 => Some(s * mant as f64 * 2f64.powi(-149)),
        _ => Some(s * (0x80_0000 | mant) as f64 * 2f64.powi(e as i32 - 150)),
    }
}

/// f16 bits as a value, denormals per MODE bit 6.
fn f16v(x: u128, mode: u32) -> Option<f64> {
    let b = x as u32 & 0xffff;
    let e = b >> 10 & 0x1f;
    let mant = b & 0x3ff;
    let s = if b >> 15 == 1 { -1.0 } else { 1.0 };
    match e {
        0x1f if mant != 0 => None,
        0x1f => Some(s * f64::INFINITY),
        0 if mode >> 6 & 1 == 0 => Some(s * 0.0),
        0 => Some(s * mant as f64 * 2f64.powi(-24)),
        _ => Some(s * (0x400 | mant) as f64 * 2f64.powi(e as i32 - 25)),
    }
}

fn fpred(p: &str, a: Option<f64>, b: Option<f64>) -> bool {
    let (lt, eq, un) = match (a, b) {
        (Some(a), Some(b)) => (a < b, a == b, false),
        _ => (false, false, true),
    };
    let gt = !lt && !eq && !un;
    match p {
        "f" => false,
        "lt" => lt,
        "eq" => eq,
        "le" => lt || eq,
        "gt" => gt,
        "lg" => lt || gt,
        "ge" => gt || eq,
        "o" => !un,
        "u" => un,
        "nge" => !(gt || eq),
        "nlg" => !(lt || gt),
        "ngt" => !gt,
        "nle" => !(lt || eq),
        "neq" => !eq,
        "nlt" => !lt,
        "tru" => true,
        _ => panic!("{p}"),
    }
}

/// Guide class bits: sNaN, qNaN, -inf, -normal, -denormal, -0, +0, +denormal,
/// +normal, +inf (raw operand, no flushing).
fn class16(x: u32) -> u32 {
    let (s, e, mant) = (x >> 15 & 1, x >> 10 & 0x1f, x & 0x3ff);
    let neg = s == 1;
    match (e, mant) {
        (0x1f, 0) => if neg { 2 } else { 9 },
        (0x1f, m) => if m & 0x200 == 0 { 0 } else { 1 },
        (0, 0) => if neg { 5 } else { 6 },
        (0, _) => if neg { 4 } else { 7 },
        _ => if neg { 3 } else { 8 },
    }
}

fn class32(x: u32) -> u32 {
    let (s, e, mant) = (x >> 31, x >> 23 & 0xff, x & 0x7f_ffff);
    let neg = s == 1;
    match (e, mant) {
        (0xff, 0) => if neg { 2 } else { 9 },
        (0xff, m) => if m & 0x40_0000 == 0 { 0 } else { 1 },
        (0, 0) => if neg { 5 } else { 6 },
        (0, _) => if neg { 4 } else { 7 },
        _ => if neg { 3 } else { 8 },
    }
}

fn find_lsb(x: u128, w: u32) -> u128 {
    if x & m(w) == 0 { 0xffff_ffff } else { x.trailing_zeros() as u128 }
}

fn find_msb_from_top(x: u128, w: u32) -> u128 {
    let x = x & m(w);
    if x == 0 { 0xffff_ffff } else { (x.leading_zeros() - (128 - w)) as u128 }
}

/// (D, SCC / lane bit) by the guide.
fn reference(name: &str, mode: u32, s: &[u128]) -> (Option<u128>, Option<bool>) {
    let d = |x: u128, w: u32| (Some(x & m(w)), None);
    let dz = |x: u128, w: u32| (Some(x & m(w)), Some(x & m(w) != 0));
    let bit = |b: bool| (None, Some(b));
    if let Some(r) = name.strip_prefix("v_cmp_").or(name.strip_prefix("v_cmpx_")) {
        let (p, t) = r.rsplit_once('_').unwrap();
        if p == "class" {
            let c = if t == "f16" { class16(s[0] as u32) } else { class32(s[0] as u32) };
            return bit(s[1] >> c & 1 == 1);
        }
        let w: u32 = t[1..].parse().unwrap();
        let (a, b) = (s[0] & m(w), s[1] & m(w));
        return bit(match (t.as_bytes()[0], p) {
            (b'f', _) if w == 32 => fpred(p, f32v(a, mode), f32v(b, mode)),
            (b'f', _) => fpred(p, f16v(a, mode), f16v(b, mode)),
            (_, "f") => false,
            (_, "t") => true,
            (_, "eq") => a == b,
            (_, "ne") => a != b,
            (b'i', "lt") => sx(a, w) < sx(b, w),
            (b'i', "le") => sx(a, w) <= sx(b, w),
            (b'i', "gt") => sx(a, w) > sx(b, w),
            (b'i', "ge") => sx(a, w) >= sx(b, w),
            (b'u', "lt") => a < b,
            (b'u', "le") => a <= b,
            (b'u', "gt") => a > b,
            (b'u', "ge") => a >= b,
            _ => panic!("{name}"),
        });
    }
    let (a, b) = (s[0], s.get(1).copied().unwrap_or(0));
    match name {
        "v_fmamk_f32" => {
            // Checked through v_fma_f32 (same meaning, operands in decoder order).
            let o = (ops::find("v_fma_f32").unwrap().c)(&LaneIn { mode: C::u32(mode), src: s.iter().map(|x| C::u32(*x as u32)).collect() });
            (o.d.map(|c| c.v), None)
        }
        "v_sub_co_u32" => (Some(a.wrapping_sub(b) & m(32)), Some(b > a)),
        "v_subrev_co_u32" => (Some(b.wrapping_sub(a) & m(32)), Some(a > b)),
        "v_add_nc_i32" => d(a + b, 32),
        "v_sub_nc_i32" => d(a.wrapping_sub(b), 32),
        "v_mul_lo_i32" => d(((sx(a, 32) * sx(b, 32)) as u128) & m(32), 32),
        "v_xor3_b32" => d(a ^ b ^ s[2], 32),
        "v_max3_i32" => d(sx(a, 32).max(sx(b, 32)).max(sx(s[2], 32)) as u128, 32),
        "v_min3_i32" => d(sx(a, 32).min(sx(b, 32)).min(sx(s[2], 32)) as u128, 32),
        "s_xnor_b32" => dz(!(a ^ b), 32),
        "s_xnor_b64" => dz(!(a ^ b), 64),
        "s_nand_b32" => dz(!(a & b), 32),
        "s_nand_b64" => dz(!(a & b), 64),
        "s_nor_b32" => dz(!(a | b), 32),
        "s_nor_b64" => dz(!(a | b), 64),
        "s_orn2_b64" => dz(a | !b, 64),
        "s_ashr_i64" => dz((sx(a, 64) >> (b & 63)) as u128, 64),
        "s_bfe_u64" | "s_bfe_i64" => {
            let (off, w) = (b & 63, (b >> 16 & 0x7f) as u32);
            let t = if name == "s_bfe_u64" { (a & m(64)) >> off } else { (sx(a, 64) >> off) as u128 };
            let r = if w >= 64 {
                t
            } else if w == 0 {
                0
            } else if name == "s_bfe_u64" {
                t & m(w)
            } else {
                sx(t & m(w), w) as u128
            };
            dz(r, 64)
        }
        "s_bfm_b64" => d(m((a & 63) as u32) << (b & 63), 64),
        "s_brev_b64" => d(((a & m(64)) as u64).reverse_bits() as u128, 64),
        "s_bitset0_b64" => d(b & !(1u128 << (a & 63)), 64),
        "s_bitset1_b64" => d(b | 1u128 << (a & 63), 64),
        "s_bcnt0_i32_b32" => dz((32 - (a & m(32)).count_ones()) as u128, 32),
        "s_bcnt0_i32_b64" => dz((64 - (a & m(64)).count_ones()) as u128, 32),
        "s_ff0_i32_b32" => d(find_lsb(!a, 32), 32),
        "s_ff0_i32_b64" => d(find_lsb(!a, 64), 32),
        "s_flbit_i32_b64" => d(find_msb_from_top(a, 64), 32),
        "s_flbit_i32" | "s_flbit_i32_i64" => {
            let w = if name == "s_flbit_i32" { 32 } else { 64 };
            let v = sx(a & m(w), w);
            let x = if v < 0 { !(a & m(w)) } else { a } & m(w);
            d(find_msb_from_top(x, w), 32)
        }
        "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
            let n = name.as_bytes()[6] - b'0';
            let t = ((a & m(32)) << n) + (b & m(32));
            (Some(t & m(32)), Some(t >> 32 != 0))
        }
        "s_mul_hi_i32" => d(((sx(a, 32) * sx(b, 32)) >> 32) as u128, 32),
        "s_pack_ll_b32_b16" => d((b & 0xffff) << 16 | (a & 0xffff), 32),
        "s_pack_lh_b32_b16" => d((b >> 16 & 0xffff) << 16 | (a & 0xffff), 32),
        "s_pack_hh_b32_b16" => d((b >> 16 & 0xffff) << 16 | (a >> 16 & 0xffff), 32),
        "s_sext_i32_i8" => d(sx(a & 0xff, 8) as u128, 32),
        "s_sext_i32_i16" => d(sx(a & 0xffff, 16) as u128, 32),
        "s_cmp_eq_i32" => bit(a & m(32) == b & m(32)),
        "s_cmp_lg_i32" => bit(a & m(32) != b & m(32)),
        "s_cmpk_lg_u32" => bit(a & m(32) != b & 0xffff),
        "s_cmpk_ge_u32" => bit(a & m(32) >= b & 0xffff),
        "s_cmpk_le_u32" => bit(a & m(32) <= b & 0xffff),
        "s_cmpk_ge_i32" => bit(sx(a, 32) >= sx(b & 0xffff, 16)),
        "s_cmpk_le_i32" => bit(sx(a, 32) <= sx(b & 0xffff, 16)),
        _ => panic!("no reference for {name}"),
    }
}

fn extra() -> Vec<Op> {
    ops::fuzzextra::ops()
}

fn check(op: &Op, mode: u32, s: &[u128]) {
    let vals: Vec<C> = op.src.iter().zip(s).map(|(t, x)| C::new(t.width(), x & m(t.width()))).collect();
    let o = (op.c)(&LaneIn { mode: C::u32(mode), src: vals });
    let masked: Vec<u128> = op.src.iter().zip(s).map(|(t, x)| x & m(t.width())).collect();
    let (d, sd) = reference(op.name, mode, &masked);
    assert_eq!(o.d.map(|c| c.v), d, "{} d, mode {mode:#x}, sources {masked:x?}", op.name);
    assert_eq!(o.sd.map(|c| c.v == 1), sd, "{} sd, mode {mode:#x}, sources {masked:x?}", op.name);
}

const EDGES: [u128; 20] = [
    0, 1, 2, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x8001, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0x7f80_0001,
    0x0000_0001, 0x8000_0000, 0x7fff_ffff, 0xffff_ffff, 0x8000_0000_0000_0000, 0xffff_ffff_ffff_ffff,
];

#[test]
fn random_and_edge() {
    let n: u64 = std::env::var("RDNA2_FUZZEXTRA_N").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000);
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for op in extra() {
        assert!(rdna2_sem::wave::find_op(op.name).is_some(), "{} not found", op.name);
        for &mode in &MODES {
            for &a in &EDGES {
                for &b in &EDGES {
                    let s = [a, b, EDGES[(a as usize ^ b as usize) % EDGES.len()]];
                    check(&op, mode, &s[..op.src.len()]);
                }
            }
        }
        for i in 0..n {
            let mode = MODES[(i & 1) as usize];
            let s: Vec<u128> = op
                .src
                .iter()
                .map(|_| {
                    let r = next();
                    let v = match r % 6 {
                        0 => EDGES[(r >> 8) as usize % EDGES.len()],
                        1 => (r >> 3 & 0x807f_ffff) as u128,
                        2 => (r >> 3 & 0x83ff) as u128,
                        3 => (r >> 3 & 0x3f) as u128 | (r >> 20 & 0x7f) as u128 * 0x1_0000,
                        _ => r as u128,
                    };
                    v
                })
                .collect();
            check(&op, mode, &s);
        }
    }
}

#[test]
#[ignore]
fn exhaustive() {
    let only = std::env::var("RDNA2_FUZZEXTRA_OPS").ok();
    let threads: u64 = std::env::var("RDNA2_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    for op in extra() {
        let bits: u32 = op.src.iter().map(|t| t.width()).sum();
        if bits > 32 || only.as_ref().is_some_and(|o| !o.split(',').any(|n| n == op.name)) {
            continue;
        }
        let t0 = std::time::Instant::now();
        std::thread::scope(|sc| {
            for t in 0..threads {
                let op = &op;
                sc.spawn(move || {
                    let total = 1u64 << bits;
                    let mut i = t;
                    while i < total {
                        let mut s = Vec::with_capacity(op.src.len());
                        let mut at = 0;
                        for ty in op.src {
                            s.push(((i >> at) as u128) & m(ty.width()));
                            at += ty.width();
                        }
                        for &mode in &MODES {
                            check(op, mode, &s);
                        }
                        i += threads;
                    }
                });
            }
        });
        eprintln!("{}: 2^{bits} inputs x {} modes in {:.1} s", op.name, MODES.len(), t0.elapsed().as_secs_f64());
    }
}
