// SPDX-License-Identifier: GPL-3.0-or-later
//! The integer and scalar ops against an independent plain-Rust reference written
//! from the RDNA2 guide's pseudocode (std integer arithmetic only: nothing here
//! calls the crate's semantics or its `Bv` helpers).
//!
//! - `random_and_edge`: every op on random plus edge inputs; `RDNA2_INT_N` inputs
//!   per op (default 100 000; a full validation run uses 10 000 000).
//! - `exhaustive` (ignored): every op whose inputs total at most 32 bits, on all
//!   inputs, split over threads; `RDNA2_INT_OPS` restricts it to a comma list.
//! - `guide_examples`: the guide's own "functional examples".

use rdna2_sem::bv::C;
use rdna2_sem::ops::{self, LaneIn, Op, Ty};

/// The ops this file covers.
const NAMES: &[&str] = &[
    "s_abs_i32",
    "s_add_i32",
    "s_add_u32",
    "s_addc_u32",
    "s_addk_i32",
    "s_and_b32",
    "s_and_b64",
    "s_andn2_b32",
    "s_andn2_b64",
    "s_ashr_i32",
    "s_bcnt1_i32_b32",
    "s_bcnt1_i32_b64",
    "s_bfe_i32",
    "s_bfe_u32",
    "s_bfm_b32",
    "s_bitset0_b32",
    "s_bitset1_b32",
    "s_brev_b32",
    "s_cmp_eq_u32",
    "s_cmp_eq_u64",
    "s_cmp_ge_i32",
    "s_cmp_ge_u32",
    "s_cmp_gt_i32",
    "s_cmp_gt_u32",
    "s_cmp_le_i32",
    "s_cmp_le_u32",
    "s_cmp_lg_u32",
    "s_cmp_lg_u64",
    "s_cmp_lt_i32",
    "s_cmp_lt_u32",
    "s_cmpk_eq_i32",
    "s_cmpk_eq_u32",
    "s_cmpk_gt_i32",
    "s_cmpk_gt_u32",
    "s_cmpk_lg_i32",
    "s_cmpk_lt_i32",
    "s_cmpk_lt_u32",
    "s_cselect_b32",
    "s_cselect_b64",
    "s_ff1_i32_b32",
    "s_ff1_i32_b64",
    "s_flbit_i32_b32",
    "s_lshl_b32",
    "s_lshl_b64",
    "s_lshr_b32",
    "s_lshr_b64",
    "s_max_i32",
    "s_max_u32",
    "s_min_i32",
    "s_min_u32",
    "s_mov_b32",
    "s_mov_b64",
    "s_movk_i32",
    "s_mul_hi_u32",
    "s_mul_i32",
    "s_mulk_i32",
    "s_not_b32",
    "s_not_b64",
    "s_or_b32",
    "s_or_b64",
    "s_orn2_b32",
    "s_sub_i32",
    "s_sub_u32",
    "s_subb_u32",
    "s_xor_b32",
    "s_xor_b64",
    "v_add3_u32",
    "v_add_co_ci_u32",
    "v_add_co_u32",
    "v_add_lshl_u32",
    "v_add_nc_u16",
    "v_add_nc_u32",
    "v_alignbit_b32",
    "v_alignbyte_b32",
    "v_and_b32",
    "v_and_or_b32",
    "v_ashrrev_i32",
    "v_bcnt_u32_b32",
    "v_bfe_i32",
    "v_bfe_u32",
    "v_bfi_b32",
    "v_bfm_b32",
    "v_bfrev_b32",
    "v_cmp_eq_i32",
    "v_cmp_eq_u16",
    "v_cmp_eq_u32",
    "v_cmp_eq_u64",
    "v_cmp_ge_i32",
    "v_cmp_ge_u32",
    "v_cmp_gt_i32",
    "v_cmp_gt_u32",
    "v_cmp_le_i32",
    "v_cmp_le_u32",
    "v_cmp_lt_i32",
    "v_cmp_lt_u32",
    "v_cmp_ne_u32",
    "v_cmp_ne_u64",
    "v_cndmask_b32",
    "v_ffbh_i32",
    "v_ffbh_u32",
    "v_ffbl_b32",
    "v_lshl_add_u32",
    "v_lshl_or_b32",
    "v_lshlrev_b32",
    "v_lshlrev_b64",
    "v_lshrrev_b16",
    "v_lshrrev_b32",
    "v_mad_i32_i24",
    "v_mad_u32_u24",
    "v_max3_u32",
    "v_max_i32",
    "v_max_u32",
    "v_med3_i32",
    "v_med3_u32",
    "v_min3_u32",
    "v_min_i32",
    "v_min_u32",
    "v_mov_b32",
    "v_mul_hi_i32",
    "v_mul_hi_u32",
    "v_mul_i32_i24",
    "v_mul_lo_u32",
    "v_mul_u32_u24",
    "v_not_b32",
    "v_or3_b32",
    "v_or_b32",
    "v_perm_b32",
    "v_pk_lshlrev_b16",
    "v_pk_lshrrev_b16",
    "v_sub_co_ci_u32",
    "v_sub_nc_u32",
    "v_subrev_co_ci_u32",
    "v_subrev_nc_u32",
    "v_xad_u32",
    "v_xnor_b32",
    "v_xor_b32",
];

/// Expected (D, SCC or lane bit) for one op on raw operand values.
type Want = (Option<u64>, Option<bool>);

fn sx16(k: u64) -> u32 {
    k as u16 as i16 as i32 as u32
}

fn not_found(x: Option<u32>) -> u32 {
    x.unwrap_or(u32::MAX)
}

/// Guide: D.i = -1; for i in 0..bits: if S0[bits-1-i] == 1 { D = i; break }.
fn scan_msb(x: u64, bits: u32) -> u32 {
    not_found((0..bits).find(|i| (x >> (bits - 1 - i)) & 1 == 1))
}

/// Guide: D.i = -1; for i in 0..bits: if S0[i] == 1 { D = i; break }.
fn scan_lsb(x: u64, bits: u32) -> u32 {
    not_found((0..bits).find(|i| (x >> i) & 1 == 1))
}

fn byte_permute(inp: u64, sel: u32) -> u32 {
    let b = |k: u32| ((inp >> (8 * k)) & 0xff) as u32;
    let sign = |k: u32| if b(k) & 0x80 != 0 { 0xff } else { 0 };
    match sel {
        13.. => 0xff,
        12 => 0,
        11 => sign(7),
        10 => sign(5),
        9 => sign(3),
        8 => sign(1),
        s => b(s),
    }
}

fn med3<T: Ord + Copy>(a: T, b: T, c: T) -> T {
    let mut v = [a, b, c];
    v.sort();
    v[1]
}

fn bfe_signed_field(a: u32, off: u32, w: u32) -> u32 {
    if w == 0 {
        return 0;
    }
    let t = ((a as i32) >> off) as u32;
    if w >= 32 {
        return t;
    }
    let mask = (1u32 << w) - 1;
    let f = t & mask;
    if (f >> (w - 1)) & 1 == 1 {
        f | !mask
    } else {
        f
    }
}

fn i24(x: u32) -> i64 {
    ((x << 8) as i32 >> 8) as i64
}

fn reference(name: &str, s: &[u64]) -> Want {
    let a = s[0] as u32;
    let b = s.get(1).map_or(0, |&x| x as u32);
    let c = s.get(2).map_or(0, |&x| x as u32);
    let (ai, bi, ci) = (a as i32, b as i32, c as i32);
    let d = |x: u32| (Some(x as u64), None);
    let d64 = |x: u64| (Some(x), None);
    let dz = |x: u32| (Some(x as u64), Some(x != 0));
    let dz64 = |x: u64| (Some(x), Some(x != 0));
    let ds = |x: u32, f: bool| (Some(x as u64), Some(f));
    let f = |x: bool| (None, Some(x));
    match name {
        // ---- SALU
        "s_add_u32" => {
            let (r, o) = a.overflowing_add(b);
            ds(r, o)
        }
        "s_sub_u32" => ds(a.wrapping_sub(b), b > a),
        "s_add_i32" => {
            let (r, o) = ai.overflowing_add(bi);
            ds(r as u32, o)
        }
        "s_sub_i32" => {
            let (r, o) = ai.overflowing_sub(bi);
            ds(r as u32, o)
        }
        "s_addc_u32" => {
            let t = a as u64 + b as u64 + c as u64;
            ds(t as u32, t >= 1 << 32)
        }
        "s_subb_u32" => ds(
            a.wrapping_sub(b).wrapping_sub(c),
            b as u64 + c as u64 > a as u64,
        ),
        "s_min_i32" => ds(ai.min(bi) as u32, ai < bi),
        "s_min_u32" => ds(a.min(b), a < b),
        "s_max_i32" => ds(ai.max(bi) as u32, ai > bi),
        "s_max_u32" => ds(a.max(b), a > b),
        "s_cselect_b32" => d(if c != 0 { a } else { b }),
        "s_cselect_b64" => d64(if s[2] != 0 { s[0] } else { s[1] }),
        "s_and_b32" => dz(a & b),
        "s_or_b32" => dz(a | b),
        "s_xor_b32" => dz(a ^ b),
        "s_andn2_b32" => dz(a & !b),
        "s_orn2_b32" => dz(a | !b),
        "s_and_b64" => dz64(s[0] & s[1]),
        "s_or_b64" => dz64(s[0] | s[1]),
        "s_xor_b64" => dz64(s[0] ^ s[1]),
        "s_andn2_b64" => dz64(s[0] & !s[1]),
        "s_lshl_b32" => dz(a << (b & 31)),
        "s_lshr_b32" => dz(a >> (b & 31)),
        "s_ashr_i32" => dz((ai >> (b & 31)) as u32),
        "s_lshl_b64" => dz64(s[0] << (b & 63)),
        "s_lshr_b64" => dz64(s[0] >> (b & 63)),
        "s_bfm_b32" => d((((1u64 << (a & 31)) - 1) as u32) << (b & 31)),
        "s_mul_i32" => d(ai.wrapping_mul(bi) as u32),
        "s_mul_hi_u32" => d(((a as u64 * b as u64) >> 32) as u32),
        "s_bfe_u32" => {
            let (off, w) = (b & 31, (b >> 16) & 127);
            let mask = if w >= 32 { u32::MAX } else { (1u32 << w) - 1 };
            dz((a >> off) & mask)
        }
        "s_bfe_i32" => dz(bfe_signed_field(a, b & 31, (b >> 16) & 127)),
        "s_movk_i32" => d(sx16(s[0])),
        "s_cmpk_eq_i32" => f(a == sx16(s[1])),
        "s_cmpk_lg_i32" => f(a != sx16(s[1])),
        "s_cmpk_gt_i32" => f(ai > sx16(s[1]) as i32),
        "s_cmpk_lt_i32" => f(ai < (sx16(s[1]) as i32)),
        "s_cmpk_eq_u32" => f(a == s[1] as u16 as u32),
        "s_cmpk_gt_u32" => f(a > s[1] as u16 as u32),
        "s_cmpk_lt_u32" => f(a < s[1] as u16 as u32),
        "s_addk_i32" => {
            let (r, o) = ai.overflowing_add(sx16(s[1]) as i32);
            ds(r as u32, o)
        }
        "s_mulk_i32" => d(ai.wrapping_mul(sx16(s[1]) as i32) as u32),
        "s_mov_b32" => d(a),
        "s_mov_b64" => d64(s[0]),
        "s_not_b32" => dz(!a),
        "s_not_b64" => dz64(!s[0]),
        "s_brev_b32" => d(a.reverse_bits()),
        "s_bcnt1_i32_b32" => dz(a.count_ones()),
        "s_bcnt1_i32_b64" => dz(s[0].count_ones()),
        "s_ff1_i32_b32" => d(scan_lsb(s[0], 32)),
        "s_ff1_i32_b64" => d(scan_lsb(s[0], 64)),
        "s_flbit_i32_b32" => d(scan_msb(s[0], 32)),
        "s_bitset0_b32" => d(b & !(1 << (a & 31))),
        "s_bitset1_b32" => d(b | (1 << (a & 31))),
        "s_abs_i32" => dz(ai.wrapping_abs() as u32),
        "s_cmp_eq_u32" => f(a == b),
        "s_cmp_lg_u32" => f(a != b),
        "s_cmp_gt_i32" => f(ai > bi),
        "s_cmp_ge_i32" => f(ai >= bi),
        "s_cmp_lt_i32" => f(ai < bi),
        "s_cmp_le_i32" => f(ai <= bi),
        "s_cmp_gt_u32" => f(a > b),
        "s_cmp_ge_u32" => f(a >= b),
        "s_cmp_lt_u32" => f(a < b),
        "s_cmp_le_u32" => f(a <= b),
        "s_cmp_eq_u64" => f(s[0] == s[1]),
        "s_cmp_lg_u64" => f(s[0] != s[1]),
        // ---- VALU
        "v_mov_b32" => d(a),
        "v_not_b32" => d(!a),
        "v_and_b32" => d(a & b),
        "v_or_b32" => d(a | b),
        "v_xor_b32" => d(a ^ b),
        "v_xnor_b32" => d(!(a ^ b)),
        "v_or3_b32" => d(a | b | c),
        "v_and_or_b32" => d((a & b) | c),
        "v_cndmask_b32" => d(if c != 0 { b } else { a }),
        "v_lshlrev_b32" => d(b << (a & 31)),
        "v_lshrrev_b32" => d(b >> (a & 31)),
        "v_ashrrev_i32" => d((bi >> (a & 31)) as u32),
        "v_lshlrev_b64" => d64(s[1] << (a & 63)),
        "v_lshrrev_b16" => d(((b as u16) >> (a & 15)) as u32),
        "v_pk_lshlrev_b16" => {
            let lo = (b as u16) << (a & 15);
            let hi = ((b >> 16) as u16) << ((a >> 16) & 15);
            d(((hi as u32) << 16) | lo as u32)
        }
        "v_pk_lshrrev_b16" => {
            let lo = (b as u16) >> (a & 15);
            let hi = ((b >> 16) as u16) >> ((a >> 16) & 15);
            d(((hi as u32) << 16) | lo as u32)
        }
        "v_lshl_add_u32" => d((a << (b & 31)).wrapping_add(c)),
        "v_add_lshl_u32" => d(a.wrapping_add(b) << (c & 31)),
        "v_lshl_or_b32" => d((a << (b & 31)) | c),
        "v_alignbit_b32" => d(((((a as u64) << 32) | b as u64) >> (c & 31)) as u32),
        "v_alignbyte_b32" => d(((((a as u64) << 32) | b as u64) >> (8 * (c & 3))) as u32),
        "v_bfe_u32" => {
            let (off, w) = (b & 31, c & 31);
            d((a >> off) & ((1u32 << w) - 1))
        }
        "v_bfe_i32" => d(bfe_signed_field(a, b & 31, c & 31)),
        "v_bfi_b32" => d((a & b) | (!a & c)),
        "v_bfm_b32" => d(((1u32 << (a & 31)) - 1) << (b & 31)),
        "v_bfrev_b32" => d(a.reverse_bits()),
        "v_bcnt_u32_b32" => d(b.wrapping_add(a.count_ones())),
        "v_ffbh_u32" => d(scan_msb(a as u64, 32)),
        "v_ffbl_b32" => d(scan_lsb(a as u64, 32)),
        // Guide: for i in 1..=31: if S0[31-i] != S0[31] { D = i; break }.
        "v_ffbh_i32" => d(not_found((1..32).find(|i| (a >> (31 - i)) & 1 != a >> 31))),
        "v_perm_b32" => {
            let inp = ((a as u64) << 32) | b as u64;
            d((0..4).fold(0u32, |r, k| {
                r | (byte_permute(inp, (c >> (8 * k)) & 0xff) << (8 * k))
            }))
        }
        "v_add_nc_u32" => d(a.wrapping_add(b)),
        "v_sub_nc_u32" => d(a.wrapping_sub(b)),
        "v_subrev_nc_u32" => d(b.wrapping_sub(a)),
        "v_add_nc_u16" => d((a as u16).wrapping_add(b as u16) as u32),
        "v_add3_u32" => d(a.wrapping_add(b).wrapping_add(c)),
        "v_xad_u32" => d((a ^ b).wrapping_add(c)),
        "v_add_co_u32" => {
            let (r, o) = a.overflowing_add(b);
            ds(r, o)
        }
        "v_add_co_ci_u32" => {
            let t = a as u64 + b as u64 + c as u64;
            ds(t as u32, t >> 32 != 0)
        }
        "v_sub_co_ci_u32" => ds(
            a.wrapping_sub(b).wrapping_sub(c),
            b as u64 + c as u64 > a as u64,
        ),
        "v_subrev_co_ci_u32" => ds(
            b.wrapping_sub(a).wrapping_sub(c),
            a as u64 + c as u64 > b as u64,
        ),
        "v_mul_lo_u32" => d(a.wrapping_mul(b)),
        "v_mul_hi_u32" => d(((a as u64 * b as u64) >> 32) as u32),
        "v_mul_hi_i32" => d(((ai as i64 * bi as i64) >> 32) as u32),
        "v_mul_i32_i24" => d((i24(a) * i24(b)) as u32),
        "v_mul_u32_u24" => d(((a & 0xff_ffff) as u64 * (b & 0xff_ffff) as u64) as u32),
        "v_mad_i32_i24" => d(((i24(a) * i24(b)) as i32).wrapping_add(ci) as u32),
        "v_mad_u32_u24" => {
            d((((a & 0xff_ffff) as u64 * (b & 0xff_ffff) as u64) as u32).wrapping_add(c))
        }
        "v_min_i32" => d(ai.min(bi) as u32),
        "v_max_i32" => d(ai.max(bi) as u32),
        "v_min_u32" => d(a.min(b)),
        "v_max_u32" => d(a.max(b)),
        "v_min3_u32" => d(a.min(b).min(c)),
        "v_max3_u32" => d(a.max(b).max(c)),
        "v_med3_i32" => d(med3(ai, bi, ci) as u32),
        "v_med3_u32" => d(med3(a, b, c)),
        "v_cmp_eq_i32" | "v_cmp_eq_u32" => f(a == b),
        "v_cmp_ne_u32" => f(a != b),
        "v_cmp_ge_i32" => f(ai >= bi),
        "v_cmp_gt_i32" => f(ai > bi),
        "v_cmp_le_i32" => f(ai <= bi),
        "v_cmp_lt_i32" => f(ai < bi),
        "v_cmp_ge_u32" => f(a >= b),
        "v_cmp_gt_u32" => f(a > b),
        "v_cmp_le_u32" => f(a <= b),
        "v_cmp_lt_u32" => f(a < b),
        "v_cmp_eq_u16" => f(a as u16 == b as u16),
        "v_cmp_eq_u64" => f(s[0] == s[1]),
        "v_cmp_ne_u64" => f(s[0] != s[1]),
        _ => panic!("no reference for {name}"),
    }
}

fn op(name: &str) -> Op {
    ops::find(name).unwrap_or_else(|| panic!("{name} not registered"))
}

fn width_mask(w: u32) -> u64 {
    if w == 64 { u64::MAX } else { (1u64 << w) - 1 }
}

struct Runner {
    op: Op,
    lane: LaneIn<C>,
}

impl Runner {
    fn new(name: &str) -> Runner {
        let op = op(name);
        let src = op.src.iter().map(|t| C::new(t.width(), 0)).collect();
        Runner {
            op,
            lane: LaneIn {
                mode: C::u32(0),
                src,
            },
        }
    }
    fn check(&mut self, vals: &[u64]) {
        for (k, (&v, t)) in vals.iter().zip(self.op.src).enumerate() {
            self.lane.src[k] = C::new(t.width(), v as u128);
        }
        let got = (self.op.c)(&self.lane);
        let want = reference(self.op.name, vals);
        let gd = got.d.map(|x| x.v as u64);
        let gs = got.sd.map(|x| x.v != 0);
        if gd != want.0 || gs != want.1 {
            panic!(
                "{}: inputs {:#x?}: semantics (d {:#x?}, sd {:?}) reference (d {:#x?}, sd {:?})",
                self.op.name, vals, gd, gs, want.0, want.1
            );
        }
    }
}

struct Rng(u64);

impl Rng {
    /// splitmix64.
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

const EDGE32: &[u32] = &[
    0,
    1,
    2,
    3,
    0x7f,
    0x80,
    0xff,
    0x100,
    0x7fff,
    0x8000,
    0xffff,
    0x1_0000,
    0x7f_ffff,
    0x80_0000,
    0xff_ffff,
    0x100_0000,
    0xff80_0000,
    0x7fff_ffff,
    0x8000_0000,
    0x8000_0001,
    0xffff_fffe,
    0xffff_ffff,
    0x5555_5555,
    0xaaaa_aaaa,
    0x0c0c_0c0c,
    0x0d0d_0d0d,
    0x0807_0605,
    0x0b0a_0908,
];

/// One operand value of width `w`: edges, small counts, bitfield descriptors,
/// byte selectors, powers of two and neighbours, sign-extended 24-bit values, or
/// uniform bits.
fn pick(r: &mut Rng, w: u32) -> u64 {
    let x = r.next();
    if w == 1 {
        return x & 1;
    }
    let v = match x % 10 {
        0 | 1 => EDGE32[(x >> 8) as usize % EDGE32.len()] as u64,
        2 => (x >> 8) % 72,
        3 => ((x >> 8) & 63) | (((x >> 16) & 127) << 16) | ((x >> 32) & 0xff80_ffc0),
        4 => (0..4).fold(0, |a, k| a | (((x >> (8 + 4 * k)) & 15) << (8 * k))),
        5 => {
            let p = 1u64 << ((x >> 8) % w as u64);
            p.wrapping_add(((x >> 16) % 3).wrapping_sub(1))
        }
        6 => ((((x >> 8) as u32) << 8) as i32 >> 8) as i64 as u64,
        7 if w == 64 => {
            let lo = EDGE32[(x >> 8) as usize % EDGE32.len()] as u64;
            let hi = EDGE32[(x >> 20) as usize % EDGE32.len()] as u64;
            (hi << 32) | lo
        }
        8 if w == 16 => (x >> 8) as i16 as u64,
        _ => r.next(),
    };
    v & width_mask(w)
}

fn inputs_per_op() -> u64 {
    std::env::var("RDNA2_INT_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(100_000)
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |p| p.get())
}

#[test]
fn covers_every_name() {
    let all = ops::all();
    for n in NAMES {
        assert_eq!(
            all.iter().filter(|o| o.name == *n).count(),
            1,
            "{n} registered once"
        );
    }
}

#[test]
fn random_and_edge() {
    let n = inputs_per_op();
    let t = threads();
    std::thread::scope(|sc| {
        for k in 0..t {
            sc.spawn(move || {
                for (j, name) in NAMES.iter().enumerate().skip(k).step_by(t) {
                    let mut run = Runner::new(name);
                    let mut r = Rng(0x5eed_0000_0000 ^ j as u64);
                    let widths: Vec<u32> = run.op.src.iter().map(|t| t.width()).collect();
                    let mut vals = vec![0u64; widths.len()];
                    for _ in 0..n {
                        for (i, &w) in widths.iter().enumerate() {
                            vals[i] = pick(&mut r, w);
                        }
                        run.check(&vals);
                    }
                    eprintln!("random {name}: {n} inputs ok");
                }
            });
        }
    });
}

/// Ops whose inputs total at most 32 bits.
fn small_ops() -> Vec<&'static str> {
    NAMES
        .iter()
        .copied()
        .filter(|n| op(n).src.iter().map(|t: &Ty| t.width()).sum::<u32>() <= 32)
        .collect()
}

#[test]
#[ignore]
fn exhaustive() {
    let only: Option<Vec<String>> = std::env::var("RDNA2_INT_OPS")
        .ok()
        .map(|s| s.split(',').map(str::to_string).collect());
    let t = threads() as u64;
    for name in small_ops() {
        if only.as_ref().is_some_and(|o| !o.iter().any(|x| x == name)) {
            continue;
        }
        let widths: Vec<u32> = op(name).src.iter().map(|t| t.width()).collect();
        let count = 1u64 << widths.iter().sum::<u32>();
        let start = std::time::Instant::now();
        std::thread::scope(|sc| {
            for k in 0..t {
                let widths = widths.clone();
                sc.spawn(move || {
                    let mut run = Runner::new(name);
                    let mut vals = vec![0u64; widths.len()];
                    let mut x = k;
                    while x < count {
                        let mut rest = x;
                        for (i, &w) in widths.iter().enumerate() {
                            vals[i] = rest & width_mask(w);
                            rest >>= w;
                        }
                        run.check(&vals);
                        x += t;
                    }
                });
            }
        });
        eprintln!(
            "exhaustive {name}: {count} inputs ok in {:.1?}",
            start.elapsed()
        );
    }
}

#[test]
fn small_op_list() {
    eprintln!("exhaustive-eligible: {:?}", small_ops());
}

/// The guide's "functional examples" for the bit scans and counts.
#[test]
fn guide_examples() {
    let one = |name: &str, x: u64| {
        let o = op(name);
        let src = vec![C::new(o.src[0].width(), x as u128)];
        (o.c)(&LaneIn {
            mode: C::u32(0),
            src,
        })
        .d
        .expect("d")
        .v as u32
    };
    for (x, d) in [
        (1, 1),
        (0x7fff_ffff, 0x7fff_ffff),
        (0x8000_0000, 0x8000_0000),
        (0x8000_0001, 0x7fff_ffff),
        (0x8000_0002, 0x7fff_fffe),
    ] {
        assert_eq!(one("s_abs_i32", x), d);
    }
    for (x, d) in [
        (0xaaaa_aaaa, 1),
        (0x5555_5555, 0),
        (0, u32::MAX),
        (0xffff_ffff, 0),
        (0x1_0000, 16),
    ] {
        assert_eq!(one("s_ff1_i32_b32", x), d);
    }
    for (x, d) in [
        (0, u32::MAX),
        (0xcccc, 16),
        (0xffff_3333, 0),
        (0x7fff_ffff, 1),
        (0x8000_0000, 0),
        (0xffff_ffff, 0),
    ] {
        assert_eq!(one("s_flbit_i32_b32", x), d);
    }
    for (x, d) in [(0, 0), (0xcccc_cccc, 16), (0xffff_ffff, 32)] {
        assert_eq!(one("s_bcnt1_i32_b32", x), d);
    }
    for (x, d) in [
        (0, u32::MAX),
        (0x8000_00ff, 0),
        (0x1000_00ff, 3),
        (0xffff, 16),
        (1, 31),
    ] {
        assert_eq!(one("v_ffbh_u32", x), d);
    }
    for (x, d) in [
        (0, u32::MAX),
        (0xff00_0001, 0),
        (0xff00_0008, 3),
        (0xffff_0000, 16),
        (0x8000_0000, 31),
    ] {
        assert_eq!(one("v_ffbl_b32", x), d);
    }
    for (x, d) in [
        (0, u32::MAX),
        (0x4000_0000, 1),
        (0x8000_0000, 1),
        (0x0fff_ffff, 4),
        (0xffff_0000, 16),
        (0xffff_fffe, 31),
        (0xffff_ffff, u32::MAX),
    ] {
        assert_eq!(one("v_ffbh_i32", x), d);
    }
}
