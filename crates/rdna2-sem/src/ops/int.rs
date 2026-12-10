// SPDX-License-Identifier: GPL-3.0-or-later
//! Integer and bitwise VALU opcodes (VOP1, VOP2, VOP3, VOP3P, VOPC), and through
//! [`salu`] the scalar ALU opcodes (SOP1, SOP2, SOPC, SOPK) with their SCC results.
//!
//! Meanings follow the RDNA2 ISA guide's per-opcode pseudocode. Where the guide is
//! wrong or open on some bits, the item says so and names the other evidence used.
//!
//! Operand conventions beyond `ops/mod.rs`:
//! - A carry or borrow in (VCC or the VOP3 SGPR pair's lane bit) is the last source,
//!   `Ty::Bit`; a carry or borrow out, and a compare result, is the lane's `sd`.
//! - Shift-count operands arrive whole; the op masks them the way the hardware does.
//! - 16-bit ops take and give 16-bit values; which half of a VGPR they read and
//!   write (opsel, SDWA) is the wave interpreter's business.
//! - Packed 16-bit integer ops (`v_pk_*_b16`) take whole 32-bit operands (`Ty::B32`):
//!   opsel/opsel_hi choose halves before the call, and neg/abs do not apply.

use super::{LaneIn, LaneOut, Op, Ty};
use crate::bv::Bv;

pub mod salu;

/// Low `bits` bits of `x`, zero-extended to `w` bits: a hardware shift count field.
pub(crate) fn field<B: Bv>(x: &B, bits: u32, w: u32) -> B {
    x.trunc(bits).zext(w)
}

/// `x` when `found`, else -1 (all ones): the "not found" result of the bit scans.
pub(crate) fn or_neg1<B: Bv>(found: &B, x: &B) -> B {
    B::ite(found, x, &B::ones(x.width()))
}

/// Position of the first one from the MSB, or -1 when `x` is 0 (32-bit result).
pub(crate) fn find_msb_from_top<B: Bv>(x: &B) -> B {
    or_neg1(&x.any(), &x.clz().resize(32))
}

/// Position of the first one from the LSB, or -1 when `x` is 0 (32-bit result).
pub(crate) fn find_lsb<B: Bv>(x: &B) -> B {
    or_neg1(&x.any(), &x.ctz().resize(32))
}

/// `(1 << w) - 1` in `x`'s width, `w` already a value of that width; a count at or
/// beyond the width gives all ones (the shift gives 0).
fn low_mask<B: Bv>(w: &B) -> B {
    w.k(1).shl(w).subi(1)
}

/// `{hi, lo}` as one 64-bit value.
fn pair<B: Bv>(hi: &B, lo: &B) -> B {
    hi.concat(lo)
}

fn carry_add<B: Bv>(a: &B, b: &B, cin: &B) -> (B, B) {
    let s = a.zext(33).add(&b.zext(33)).add(&cin.zext(33));
    (s.trunc(32), s.bit(32))
}

/// `a - b - bin` and its borrow (`b + bin > a`, unsigned, in 33 bits).
fn borrow_sub<B: Bv>(a: &B, b: &B, bin: &B) -> (B, B) {
    let d = a.sub(b).sub(&bin.zext(32));
    let borrow = b.zext(33).add(&bin.zext(33)).ugt(&a.zext(33));
    (d, borrow)
}

fn sext24<B: Bv>(x: &B) -> B {
    x.trunc(24).sext(32)
}

fn zext24<B: Bv>(x: &B) -> B {
    x.trunc(24).zext(32)
}

// ---------------------------------------------------------------------------
// Moves, bitwise.

pub fn v_mov_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].clone())
}

pub fn v_not_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].not())
}

pub fn v_and_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].and(&i.src[1]))
}

pub fn v_or_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].or(&i.src[1]))
}

pub fn v_xor_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].xor(&i.src[1]))
}

pub fn v_xnor_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].xor(&i.src[1]).not())
}

pub fn v_or3_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].or(&i.src[1]).or(&i.src[2]))
}

pub fn v_and_or_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].and(&i.src[1]).or(&i.src[2]))
}

/// D = VCC lane bit ? S1 : S0. The sources are typed F32 only so that the VOP3
/// abs/neg modifiers reach them: on this opcode they are pure sign-bit operations
/// (clear / flip bit 31), with no NaN quieting and no denormal flushing, and the
/// selection itself moves bits unchanged.
pub fn v_cndmask_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(B::ite(&i.src[2], &i.src[1], &i.src[0]))
}

// ---------------------------------------------------------------------------
// Shifts. Counts are the low 5 bits (32-bit data), 6 bits (64-bit), 4 bits (16-bit).

pub fn v_lshlrev_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[1].shl(&field(&i.src[0], 5, 32)))
}

pub fn v_lshrrev_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[1].lshr(&field(&i.src[0], 5, 32)))
}

pub fn v_ashrrev_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[1].ashr(&field(&i.src[0], 5, 32)))
}

/// D.u64 = S1.u64 << S0.u[5:0] (S0 is the 32-bit count, S1 the 64-bit data).
pub fn v_lshlrev_b64<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[1].shl(&field(&i.src[0], 6, 64)))
}

/// D.u16 = S1.u16 >> S0.u[3:0].
pub fn v_lshrrev_b16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[1].lshr(&field(&i.src[0], 4, 16)))
}

fn pk16<B: Bv>(i: &LaneIn<B>, f: fn(&B, &B) -> B) -> B {
    let (a, b) = (&i.src[0], &i.src[1]);
    let hi = f(&b.extract(31, 16), &field(&a.extract(31, 16), 4, 16));
    let lo = f(&b.extract(15, 0), &field(&a.extract(15, 0), 4, 16));
    hi.concat(&lo)
}

/// Per half: D.h = S1.h << S0.h[3:0].
pub fn v_pk_lshlrev_b16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(pk16(i, |x, n| x.shl(n)))
}

/// Per half: D.h = S1.h >> S0.h[3:0].
pub fn v_pk_lshrrev_b16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(pk16(i, |x, n| x.lshr(n)))
}

pub fn v_lshl_add_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].shl(&field(&i.src[1], 5, 32)).add(&i.src[2]))
}

pub fn v_add_lshl_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].add(&i.src[1]).shl(&field(&i.src[2], 5, 32)))
}

pub fn v_lshl_or_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].shl(&field(&i.src[1], 5, 32)).or(&i.src[2]))
}

/// D = ({S0, S1} >> S2[4:0])[31:0].
pub fn v_alignbit_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let p = pair(&i.src[0], &i.src[1]);
    LaneOut::d(p.lshr(&field(&i.src[2], 5, 64)).trunc(32))
}

/// Bits of S2 that select the byte shift of `v_alignbyte_b32`.
///
/// The RDNA2 guide's pseudocode reads `8 * S2.u[4:0]`; the GCN3 and RDNA3 guides,
/// LLVM's lowering of `llvm.amdgcn.alignbyte` and Mesa's ACO all use `S2.u[1:0]`.
/// With `[4:0]` a selector of 4..31 would shift whole words out. Measured on RDNA2
/// (gfx1035, AnyPS5's hw-oracle rows): `[1:0]`, e.g. S2 = 8 selects S1 unshifted.
pub const ALIGNBYTE_SEL_BITS: u32 = 2;

/// D = ({S0, S1} >> (8 * S2[ALIGNBYTE_SEL_BITS-1:0]))[31:0].
pub fn v_alignbyte_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let p = pair(&i.src[0], &i.src[1]);
    let n = field(&i.src[2], ALIGNBYTE_SEL_BITS, 64).shli(3);
    LaneOut::d(p.lshr(&n).trunc(32))
}

// ---------------------------------------------------------------------------
// Bitfields and bit scans.

/// D = (S0 >> S1[4:0]) & ((1 << S2[4:0]) - 1).
pub fn v_bfe_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let t = i.src[0].lshr(&field(&i.src[1], 5, 32));
    LaneOut::d(t.and(&low_mask(&field(&i.src[2], 5, 32))))
}

/// The field `(S0 >> S1[4:0]) & ((1 << S2[4:0]) - 1)`, sign-extended from its top
/// bit (bit `S2[4:0] - 1`); 0 for a zero width. The guide's pseudocode omits the
/// sign extension, but the opcode's name, its "signed bitfield extract" use, LLVM's
/// `AMDGPUISD::BFE_I32` constant folding and Mesa all extend, and so does the
/// hardware (gfx1035, AnyPS5's hw-oracle rows): with the arithmetic shift the
/// field's sign comes from S0 whenever offset + width reaches bit 31.
pub fn v_bfe_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let t = i.src[0].ashr(&field(&i.src[1], 5, 32));
    let w = field(&i.src[2], 5, 32);
    let up = w.k(32).sub(&w); // 1..=32; 32 (width 0) shifts everything out
    LaneOut::d(t.shl(&up).ashr(&up))
}

/// D = (S0 & S1) | (~S0 & S2).
pub fn v_bfi_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let m = &i.src[0];
    LaneOut::d(m.and(&i.src[1]).or(&m.not().and(&i.src[2])))
}

/// D = ((1 << S0[4:0]) - 1) << S1[4:0].
pub fn v_bfm_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(low_mask(&field(&i.src[0], 5, 32)).shl(&field(&i.src[1], 5, 32)))
}

pub fn v_bfrev_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].bitrev())
}

/// D = popcount(S0) + S1.
pub fn v_bcnt_u32_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].popcount().add(&i.src[1]))
}

/// Leading zeros, -1 for 0.
pub fn v_ffbh_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(find_msb_from_top(&i.src[0]))
}

/// Trailing zeros, -1 for 0.
pub fn v_ffbl_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(find_lsb(&i.src[0]))
}

/// Count of bits below the sign bit equal to it, from the top; -1 for 0 and -1.
pub fn v_ffbh_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let x = &i.src[0];
    LaneOut::d(find_msb_from_top(&x.xor(&x.ashri(31))))
}

/// Byte permute of `{S0, S1}` (S1 is bytes 0-3) by the four selector bytes of S2.
/// Selector: 0-7 that byte; 8, 9, 10, 11 the sign of byte 1, 3, 5, 7 replicated;
/// 12 gives 0x00; 13-255 give 0xff.
pub fn v_perm_b32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let p = pair(&i.src[0], &i.src[1]);
    let sel = &i.src[2];
    let mut out: Option<B> = None;
    for k in (0..4).rev() {
        let s = sel.extract(8 * k + 7, 8 * k);
        let byte = p.lshr(&field(&s, 3, 64).shli(3)).trunc(8);
        let sign = |n: u32| B::ite(&p.bit(8 * n + 7), &B::ones(8), &B::zero(8));
        let mut r = B::ite(&s.ult(&s.k(8)), &byte, &B::ones(8));
        for (v, n) in [(8u128, 1u32), (9, 3), (10, 5), (11, 7)] {
            r = B::ite(&s.eqi(v), &sign(n), &r);
        }
        r = B::ite(&s.eqi(12), &B::zero(8), &r);
        out = Some(match out {
            None => r,
            Some(h) => h.concat(&r),
        });
    }
    LaneOut::d(out.expect("four bytes"))
}

// ---------------------------------------------------------------------------
// Adds, subtracts, multiplies.

pub fn v_add_nc_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].add(&i.src[1]))
}

pub fn v_sub_nc_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].sub(&i.src[1]))
}

pub fn v_subrev_nc_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[1].sub(&i.src[0]))
}

/// 16-bit wrapping add (the VOP3 clamp, unsigned saturation, is not modelled).
pub fn v_add_nc_u16<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].add(&i.src[1]))
}

pub fn v_add3_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].add(&i.src[1]).add(&i.src[2]))
}

/// D = (S0 ^ S1) + S2.
pub fn v_xad_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].xor(&i.src[1]).add(&i.src[2]))
}

/// D = S0 + S1, carry out.
pub fn v_add_co_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (d, c) = carry_add(&i.src[0], &i.src[1], &B::f());
    LaneOut::both(d, c)
}

/// D = S0 + S1 + carry in, carry out.
pub fn v_add_co_ci_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (d, c) = carry_add(&i.src[0], &i.src[1], &i.src[2]);
    LaneOut::both(d, c)
}

/// D = S0 - S1 - borrow in; borrow out = S1 + borrow in > S0.
pub fn v_sub_co_ci_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (d, b) = borrow_sub(&i.src[0], &i.src[1], &i.src[2]);
    LaneOut::both(d, b)
}

/// D = S1 - S0 - borrow in; borrow out = S0 + borrow in > S1.
pub fn v_subrev_co_ci_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    let (d, b) = borrow_sub(&i.src[1], &i.src[0], &i.src[2]);
    LaneOut::both(d, b)
}

pub fn v_mul_lo_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].mul(&i.src[1]))
}

pub fn v_mul_hi_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].zext(64).mul(&i.src[1].zext(64)).extract(63, 32))
}

pub fn v_mul_hi_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].sext(64).mul(&i.src[1].sext(64)).extract(63, 32))
}

/// Low 32 bits of S0[23:0] * S1[23:0], both signed (the 48-bit product's low half).
pub fn v_mul_i32_i24<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(sext24(&i.src[0]).mul(&sext24(&i.src[1])))
}

pub fn v_mul_u32_u24<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(zext24(&i.src[0]).mul(&zext24(&i.src[1])))
}

pub fn v_mad_i32_i24<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(sext24(&i.src[0]).mul(&sext24(&i.src[1])).add(&i.src[2]))
}

pub fn v_mad_u32_u24<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(zext24(&i.src[0]).mul(&zext24(&i.src[1])).add(&i.src[2]))
}

// ---------------------------------------------------------------------------
// Min, max, median.

pub fn v_min_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].smin(&i.src[1]))
}

pub fn v_max_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].smax(&i.src[1]))
}

pub fn v_min_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].umin(&i.src[1]))
}

pub fn v_max_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].umax(&i.src[1]))
}

pub fn v_min3_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].umin(&i.src[1]).umin(&i.src[2]))
}

pub fn v_max3_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(i.src[0].umax(&i.src[1]).umax(&i.src[2]))
}

/// The guide's form: the max of the two operands other than the first one equal
/// to the max of all three.
fn med3<B: Bv>(i: &LaneIn<B>, max: fn(&B, &B) -> B) -> B {
    let (a, b, c) = (&i.src[0], &i.src[1], &i.src[2]);
    let m = max(&max(a, b), c);
    B::ite(
        &m.eq(a),
        &max(b, c),
        &B::ite(&m.eq(b), &max(a, c), &max(a, b)),
    )
}

pub fn v_med3_i32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(med3(i, |x, y| x.smax(y)))
}

pub fn v_med3_u32<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
    LaneOut::d(med3(i, |x, y| x.umax(y)))
}

// ---------------------------------------------------------------------------
// Compares: the lane's bit of the result mask.

macro_rules! vcmp {
    ($($name:ident: $e:expr;)*) => {
        $(
            pub fn $name<B: Bv>(i: &LaneIn<B>) -> LaneOut<B> {
                let f: fn(&B, &B) -> B = $e;
                LaneOut::bit(f(&i.src[0], &i.src[1]))
            }
        )*
    };
}

vcmp! {
    v_cmp_eq_i32: |a, b| a.eq(b);
    v_cmp_ge_i32: |a, b| a.sge(b);
    v_cmp_gt_i32: |a, b| a.sgt(b);
    v_cmp_le_i32: |a, b| a.sle(b);
    v_cmp_lt_i32: |a, b| a.slt(b);
    v_cmp_eq_u32: |a, b| a.eq(b);
    v_cmp_ne_u32: |a, b| a.ne(b);
    v_cmp_ge_u32: |a, b| a.uge(b);
    v_cmp_gt_u32: |a, b| a.ugt(b);
    v_cmp_le_u32: |a, b| a.ule(b);
    v_cmp_lt_u32: |a, b| a.ult(b);
    v_cmp_eq_u16: |a, b| a.eq(b);
    v_cmp_eq_u64: |a, b| a.eq(b);
    v_cmp_ne_u64: |a, b| a.ne(b);
}

// ---------------------------------------------------------------------------
// Registry.

/// An integer op: no float modifiers.
macro_rules! iop {
    ($name:literal, $f:ident, [$($t:ident),*] -> sd) => {
        Op { dst: None, sd: true, float_mods: false, ..crate::op!($name, $f, [$($t),*] -> Bit) }
    };
    ($name:literal, $f:ident, [$($t:ident),*] -> $d:ident) => {
        Op { float_mods: false, ..crate::op!($name, $f, [$($t),*] -> $d) }
    };
    ($name:literal, $f:ident, [$($t:ident),*] -> $d:ident + sd) => {
        Op { sd: true, float_mods: false, ..crate::op!($name, $f, [$($t),*] -> $d) }
    };
}
pub(crate) use iop;

pub fn ops() -> Vec<Op> {
    let mut v = vec![
        iop!("v_mov_b32", v_mov_b32, [B32] -> B32),
        iop!("v_not_b32", v_not_b32, [B32] -> B32),
        iop!("v_and_b32", v_and_b32, [B32, B32] -> B32),
        iop!("v_or_b32", v_or_b32, [B32, B32] -> B32),
        iop!("v_xor_b32", v_xor_b32, [B32, B32] -> B32),
        iop!("v_xnor_b32", v_xnor_b32, [B32, B32] -> B32),
        iop!("v_or3_b32", v_or3_b32, [B32, B32, B32] -> B32),
        iop!("v_and_or_b32", v_and_or_b32, [B32, B32, B32] -> B32),
        Op {
            dst: Some(Ty::B32),
            ..crate::op!("v_cndmask_b32", v_cndmask_b32, [F32, F32, Bit] -> B32)
        },
        iop!("v_lshlrev_b32", v_lshlrev_b32, [B32, B32] -> B32),
        iop!("v_lshrrev_b32", v_lshrrev_b32, [B32, B32] -> B32),
        iop!("v_ashrrev_i32", v_ashrrev_i32, [B32, B32] -> B32),
        iop!("v_lshlrev_b64", v_lshlrev_b64, [B32, B64] -> B64),
        iop!("v_lshrrev_b16", v_lshrrev_b16, [B16, B16] -> B16),
        iop!("v_pk_lshlrev_b16", v_pk_lshlrev_b16, [B32, B32] -> B32),
        iop!("v_pk_lshrrev_b16", v_pk_lshrrev_b16, [B32, B32] -> B32),
        iop!("v_lshl_add_u32", v_lshl_add_u32, [B32, B32, B32] -> B32),
        iop!("v_add_lshl_u32", v_add_lshl_u32, [B32, B32, B32] -> B32),
        iop!("v_lshl_or_b32", v_lshl_or_b32, [B32, B32, B32] -> B32),
        iop!("v_alignbit_b32", v_alignbit_b32, [B32, B32, B32] -> B32),
        iop!("v_alignbyte_b32", v_alignbyte_b32, [B32, B32, B32] -> B32),
        iop!("v_bfe_u32", v_bfe_u32, [B32, B32, B32] -> B32),
        iop!("v_bfe_i32", v_bfe_i32, [B32, B32, B32] -> B32),
        iop!("v_bfi_b32", v_bfi_b32, [B32, B32, B32] -> B32),
        iop!("v_bfm_b32", v_bfm_b32, [B32, B32] -> B32),
        iop!("v_bfrev_b32", v_bfrev_b32, [B32] -> B32),
        iop!("v_bcnt_u32_b32", v_bcnt_u32_b32, [B32, B32] -> B32),
        iop!("v_ffbh_u32", v_ffbh_u32, [B32] -> B32),
        iop!("v_ffbh_i32", v_ffbh_i32, [B32] -> B32),
        iop!("v_ffbl_b32", v_ffbl_b32, [B32] -> B32),
        iop!("v_perm_b32", v_perm_b32, [B32, B32, B32] -> B32),
        iop!("v_add_nc_u32", v_add_nc_u32, [B32, B32] -> B32),
        iop!("v_sub_nc_u32", v_sub_nc_u32, [B32, B32] -> B32),
        iop!("v_subrev_nc_u32", v_subrev_nc_u32, [B32, B32] -> B32),
        iop!("v_add_nc_u16", v_add_nc_u16, [B16, B16] -> B16),
        iop!("v_add3_u32", v_add3_u32, [B32, B32, B32] -> B32),
        iop!("v_xad_u32", v_xad_u32, [B32, B32, B32] -> B32),
        iop!("v_add_co_u32", v_add_co_u32, [B32, B32] -> B32 + sd),
        iop!("v_add_co_ci_u32", v_add_co_ci_u32, [B32, B32, Bit] -> B32 + sd),
        iop!("v_sub_co_ci_u32", v_sub_co_ci_u32, [B32, B32, Bit] -> B32 + sd),
        iop!("v_subrev_co_ci_u32", v_subrev_co_ci_u32, [B32, B32, Bit] -> B32 + sd),
        iop!("v_mul_lo_u32", v_mul_lo_u32, [B32, B32] -> B32),
        iop!("v_mul_hi_u32", v_mul_hi_u32, [B32, B32] -> B32),
        iop!("v_mul_hi_i32", v_mul_hi_i32, [B32, B32] -> B32),
        iop!("v_mul_i32_i24", v_mul_i32_i24, [B32, B32] -> B32),
        iop!("v_mul_u32_u24", v_mul_u32_u24, [B32, B32] -> B32),
        iop!("v_mad_i32_i24", v_mad_i32_i24, [B32, B32, B32] -> B32),
        iop!("v_mad_u32_u24", v_mad_u32_u24, [B32, B32, B32] -> B32),
        iop!("v_min_i32", v_min_i32, [B32, B32] -> B32),
        iop!("v_max_i32", v_max_i32, [B32, B32] -> B32),
        iop!("v_min_u32", v_min_u32, [B32, B32] -> B32),
        iop!("v_max_u32", v_max_u32, [B32, B32] -> B32),
        iop!("v_min3_u32", v_min3_u32, [B32, B32, B32] -> B32),
        iop!("v_max3_u32", v_max3_u32, [B32, B32, B32] -> B32),
        iop!("v_med3_i32", v_med3_i32, [B32, B32, B32] -> B32),
        iop!("v_med3_u32", v_med3_u32, [B32, B32, B32] -> B32),
        iop!("v_cmp_eq_i32", v_cmp_eq_i32, [B32, B32] -> sd),
        iop!("v_cmp_ge_i32", v_cmp_ge_i32, [B32, B32] -> sd),
        iop!("v_cmp_gt_i32", v_cmp_gt_i32, [B32, B32] -> sd),
        iop!("v_cmp_le_i32", v_cmp_le_i32, [B32, B32] -> sd),
        iop!("v_cmp_lt_i32", v_cmp_lt_i32, [B32, B32] -> sd),
        iop!("v_cmp_eq_u32", v_cmp_eq_u32, [B32, B32] -> sd),
        iop!("v_cmp_ne_u32", v_cmp_ne_u32, [B32, B32] -> sd),
        iop!("v_cmp_ge_u32", v_cmp_ge_u32, [B32, B32] -> sd),
        iop!("v_cmp_gt_u32", v_cmp_gt_u32, [B32, B32] -> sd),
        iop!("v_cmp_le_u32", v_cmp_le_u32, [B32, B32] -> sd),
        iop!("v_cmp_lt_u32", v_cmp_lt_u32, [B32, B32] -> sd),
        iop!("v_cmp_eq_u16", v_cmp_eq_u16, [B16, B16] -> sd),
        iop!("v_cmp_eq_u64", v_cmp_eq_u64, [B64, B64] -> sd),
        iop!("v_cmp_ne_u64", v_cmp_ne_u64, [B64, B64] -> sd),
    ];
    v.extend(salu::ops());
    v
}
