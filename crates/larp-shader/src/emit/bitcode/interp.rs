//! Test support: one thread of a module run on the CPU, for comparing a
//! module before and after the clean-up. Nothing here is the hardware's
//! arithmetic for the `dx.op` functions: every call without an effect is a
//! fixed function of its arguments (a hash), every read of memory gives
//! what was stored there or a fixed function of the place, and every call
//! with an effect is written down with its arguments, in order. Two modules
//! that compute the same values and have the same effects give the same
//! record for every seed; the integer and float arithmetic of LLVM's own
//! instructions is done as LLVM defines it, so that branches go both ways.
//! The host's own tables hold what the host writes there ([`host_contract`]).

use std::collections::HashMap;

use super::opt::{Effect, effect};
use super::{Bin, Cast, Const, Module, Op, Term, Ty, TypeDef, V};
use crate::emit::shader::{CONSTANTS_REACH, ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_TABLES, USER_DATA_SPACE};

#[derive(Debug, Clone, PartialEq, Eq)]
enum Val {
    S(u64),
    A(Vec<Val>),
}

impl Val {
    fn s(&self) -> u64 {
        match self {
            Val::S(x) => *x,
            Val::A(_) => panic!("aggregate used as a scalar"),
        }
    }
    fn flat(&self, out: &mut Vec<u64>) {
        match self {
            Val::S(x) => out.push(*x),
            Val::A(v) => v.iter().for_each(|x| x.flat(out)),
        }
    }
}

fn mix(mut h: u64, x: u64) -> u64 {
    h ^= x
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    let mut z = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn hash_all(seed: u64, xs: &[u64]) -> u64 {
    xs.iter().fold(seed, |h, &x| mix(h, x))
}

/// The byte offset raw accesses are clamped to (`shader.rs`, `Shader::op`):
/// it and every place above it lie past every host view, so a read there
/// gives zeros and a store there is dropped.
const PAST_EVERY_VIEW: u64 = 0x7fff_ffc0;

/// A handle of one of the host's own tables (`t<slot>` in ROOT_CBV_SPACE).
const HOST_TABLE: u64 = 0xb0a7_0000_0000_0000;

/// What the host writes in its own tables, of dword `x`: a list entry
/// (`SLOT_TABLES`) with `CONSTANTS_IN_HEAP` set names an offset whose bytes
/// (16 a unit) stay within `CONSTANTS_REACH`; a view's shift
/// (`SLOT_SHIFTS`) is 0, 4, 8 or 12.
fn host_contract(handle: u64, x: u64) -> u64 {
    if handle == HOST_TABLE | u64::from(SLOT_TABLES) && x >> 31 != 0 {
        0x8000_0000 | (x & 0x7fff_ffff) % ((CONSTANTS_REACH >> 4) + 1)
    } else if handle == HOST_TABLE | u64::from(SLOT_SHIFTS) {
        (x % 4) * 4
    } else {
        x
    }
}

fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !Machine::mask(bits)) as i64
    } else {
        x as i64
    }
}

const NAN32: u64 = 0x7FFF_FFFF;
const NAN16: u64 = 0x7FFF;

fn f16_value(h: u64) -> f64 {
    let h = h as u16;
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((h >> 10) & 0x1F);
    let m = f64::from(h & 0x3FF);
    sign * match e {
        0 => m * 2f64.powi(-24),
        31 if m == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1024.0 + m) * 2f64.powi(e - 25),
    }
}

fn f16_round(x: f64) -> u64 {
    if x.is_nan() {
        return NAN16;
    }
    let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    if a.is_infinite() {
        return sign | 0x7C00;
    }
    let e = if a < 2f64.powi(-14) { -14 } else { a.log2().floor() as i32 };
    let e = if 2f64.powi(e) > a {
        e - 1
    } else if 2f64.powi(e + 1) <= a {
        e + 1
    } else {
        e
    };
    let e = e.max(-14);
    let q = 2f64.powi(e - 10);
    let n = a / q;
    let mut r = n.floor();
    let f = n - r;
    if f > 0.5 || (f == 0.5 && r % 2.0 == 1.0) {
        r += 1.0;
    }
    let v = r * q;
    if v >= 65520.0 || v.is_infinite() || v > 65504.0 {
        return sign | 0x7C00;
    }
    let bits = if v < 2f64.powi(-14) {
        (v / 2f64.powi(-24)) as u64
    } else {
        let e = v.log2().floor() as i32;
        let e = if 2f64.powi(e) > v {
            e - 1
        } else if 2f64.powi(e + 1) <= v {
            e + 1
        } else {
            e
        };
        let m = (v / 2f64.powi(e - 10)) as u64 - 1024;
        ((e + 15) as u64) << 10 | m
    };
    sign | bits
}

fn f32_out(x: f32) -> u64 {
    if x.is_nan() { NAN32 } else { u64::from(x.to_bits()) }
}

pub(crate) fn name_hash(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

/// What one run did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Record {
    /// Every call with an effect and every store, with its arguments.
    pub effects: Vec<(u64, Vec<u64>)>,
    /// Blocks entered.
    pub blocks: usize,
    /// Reached `ret` within the limit.
    pub finished: bool,
    /// Instructions run.
    pub steps: u64,
    /// Every call that reads other lanes, by instruction, with the
    /// arguments it passed: one thread run for every lane's state, so
    /// these stand for what each lane gives the others.
    pub lanes: Vec<(u32, Vec<u64>)>,
    /// Integer divisions by zero (undefined), by instruction.
    pub zero_divisions: Vec<u32>,
}

/// One compute thread's ids and the user-data dwords the host sets for it ([`run_thread`]).
#[derive(Debug, Clone, Default)]
pub(crate) struct Thread {
    /// `SV_GroupID`.
    pub group: [u32; 3],
    /// `SV_GroupIndex`; the thread's lane is its low 5 bits (host waves of 32).
    pub flat: u32,
    /// The group's size as the program declares it (`numthreads`).
    pub threads: [u32; 3],
    /// User-data dwords by index: what a read of them gives.
    pub user: Vec<(u32, u32)>,
}

/// The handle of the user-data buffer while a [`Thread`] runs.
const USER_TABLE: u64 = 0x05e7_0000_0000_0000;

struct Machine<'a> {
    m: &'a Module,
    /// The compute thread [`run_thread`] runs as.
    coarse_thread: Option<Thread>,
    seed: u64,
    vals: Vec<Option<Val>>,
    mem: HashMap<(u64, u64), u64>,
    rec: Record,
    /// The instruction being run.
    at: u32,
    effects: Vec<Effect>,
    /// Kept bits of the values made up for calls and memory ([`run_narrow`]).
    narrow: u64,
    /// The thread's index in its group, when it runs with others ([`run_group`]).
    thread: Option<u64>,
    /// [`run_lane`]: the lane, the lane reads that stand for their operand,
    /// the operands they were passed, and how often each wave-wide call ran.
    lane: Option<u64>,
    folded: Vec<u32>,
    operands: Vec<(u32, Vec<u64>)>,
    wave_calls: HashMap<u32, u64>,
    /// Where the thread is: its block, the block it came from, and the next
    /// instruction of the block (0: the block is yet to be entered).
    b: usize,
    from: usize,
    k: usize,
}

/// Why a thread stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stop {
    Ret,
    Limit,
    /// At a group barrier, which it runs past next time ([`run_group`]).
    Barrier,
}

impl Machine<'_> {
    fn bits(&self, t: Ty) -> Option<u32> {
        match self.m.types[t.0 as usize] {
            TypeDef::Int(b) => Some(b),
            _ => None,
        }
    }
    fn is_double(&self, t: Ty) -> bool {
        matches!(self.m.types[t.0 as usize], TypeDef::Double)
    }
    fn is_half(&self, t: Ty) -> bool {
        matches!(self.m.types[t.0 as usize], TypeDef::Half)
    }
    fn mask(bits: u32) -> u64 {
        if bits >= 64 { !0 } else { (1u64 << bits) - 1 }
    }
    /// A value of type `t` made of `h`.
    fn shaped(&self, t: Ty, h: u64) -> Val {
        match &self.m.types[t.0 as usize] {
            TypeDef::Struct(_, f) => Val::A(
                f.iter()
                    .enumerate()
                    .map(|(k, &ft)| self.shaped(ft, mix(h, k as u64)))
                    .collect(),
            ),
            TypeDef::Array(n, e) => Val::A(
                (0..*n)
                    .map(|k| self.shaped(*e, mix(h, u64::from(k))))
                    .collect(),
            ),
            TypeDef::Int(b) => Val::S(h & self.narrow & Self::mask(*b)),
            TypeDef::Half => Val::S(h & self.narrow & 0xffff),
            TypeDef::Float => Val::S(h & self.narrow & 0xffff_ffff),
            _ => Val::S(h),
        }
    }
    fn constant(&self, i: u32) -> Val {
        let (t, c) = &self.m.consts[i as usize];
        match c {
            Const::Int(x) => Val::S(*x as u64 & self.bits(*t).map_or(!0, Self::mask)),
            Const::Half(b) => Val::S(u64::from(*b)),
            Const::Float(b) => Val::S(u64::from(*b)),
            Const::Undef => self.shaped(*t, 0).zeroed(),
            Const::Aggregate(f) => Val::A(f.iter().map(|&k| self.constant(k)).collect()),
        }
    }
    fn get(&self, v: V) -> Val {
        match v {
            V::Const(i) => self.constant(i),
            V::Inst(i) => self.vals[i as usize]
                .clone()
                .unwrap_or_else(|| panic!("%{i} read before it is made")),
            V::Global(g) => Val::S((u64::from(g) + 1) << 40),
            V::Func(f) => Val::S(u64::from(f)),
        }
    }

    fn float_bin(op: Bin, a: f64, b: f64) -> f64 {
        match op {
            Bin::Add => a + b,
            Bin::Sub => a - b,
            Bin::Mul => a * b,
            Bin::SDiv => a / b,
            Bin::URem => a % b,
            _ => panic!("float {op:?}"),
        }
    }

    fn bin(&self, ty: Ty, op: Bin, a: u64, b: u64) -> u64 {
        if let Some(bits) = self.bits(ty) {
            let m = Self::mask(bits);
            let sa = signed(bits, a);
            let sb = signed(bits, b);
            let r = match op {
                Bin::Add => a.wrapping_add(b),
                Bin::Sub => a.wrapping_sub(b),
                Bin::Mul => a.wrapping_mul(b),
                Bin::UDiv => a.checked_div(b).unwrap_or(0),
                Bin::SDiv => sa.checked_div(sb).unwrap_or(0) as u64,
                Bin::URem => a.checked_rem(b).unwrap_or(0),
                Bin::Shl => {
                    if b < u64::from(bits) {
                        a << b
                    } else {
                        0
                    }
                }
                Bin::LShr => {
                    if b < u64::from(bits) {
                        a >> b
                    } else {
                        0
                    }
                }
                Bin::AShr => {
                    if b < u64::from(bits) {
                        (sa >> b) as u64
                    } else {
                        0
                    }
                }
                Bin::And => a & b,
                Bin::Or => a | b,
                Bin::Xor => a ^ b,
            };
            r & m
        } else if self.is_double(ty) {
            Self::float_bin(op, f64::from_bits(a), f64::from_bits(b)).to_bits()
        } else if self.is_half(ty) {
            f16_round(Self::float_bin(op, f16_value(a), f16_value(b)))
        } else {
            let (x, y) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
            let r = match op {
                Bin::Add => x + y,
                Bin::Sub => x - y,
                Bin::Mul => x * y,
                Bin::SDiv => x / y,
                Bin::URem => x % y,
                _ => panic!("float {op:?}"),
            };
            f32_out(r)
        }
    }

    fn cmp(&self, ty: Ty, p: u8, a: u64, b: u64) -> bool {
        if let Some(bits) = self.bits(ty) {
            let (sa, sb) = (signed(bits, a), signed(bits, b));
            return match p {
                32 => a == b,
                33 => a != b,
                34 => a > b,
                35 => a >= b,
                36 => a < b,
                37 => a <= b,
                38 => sa > sb,
                39 => sa >= sb,
                40 => sa < sb,
                41 => sa <= sb,
                _ => panic!("int predicate {p}"),
            };
        }
        let (x, y) = if self.is_double(ty) {
            (f64::from_bits(a), f64::from_bits(b))
        } else if self.is_half(ty) {
            (f16_value(a), f16_value(b))
        } else {
            (
                f64::from(f32::from_bits(a as u32)),
                f64::from(f32::from_bits(b as u32)),
            )
        };
        let uno = x.is_nan() || y.is_nan();
        let (lt, eq, gt) = (x < y, x == y, x > y);
        let o = |r: bool| !uno && r;
        let u = |r: bool| uno || r;
        match p {
            0 => false,
            1 => o(eq),
            2 => o(gt),
            3 => o(gt || eq),
            4 => o(lt),
            5 => o(lt || eq),
            6 => o(lt || gt),
            7 => !uno,
            8 => uno,
            9 => u(eq),
            10 => u(gt),
            11 => u(gt || eq),
            12 => u(lt),
            13 => u(lt || eq),
            14 => u(lt || gt),
            15 => true,
            _ => panic!("float predicate {p}"),
        }
    }

    fn cast(&self, op: Cast, from: Ty, to: Ty, a: u64) -> u64 {
        let fb = self.bits(from);
        let tb = self.bits(to);
        let fl = |x: u64| -> f64 {
            if self.is_double(from) {
                f64::from_bits(x)
            } else if self.is_half(from) {
                f16_value(x)
            } else {
                f64::from(f32::from_bits(x as u32))
            }
        };
        let to_float = |x: f64| -> u64 {
            if self.is_double(to) {
                x.to_bits()
            } else if self.is_half(to) {
                f16_round(x)
            } else {
                f32_out(x as f32)
            }
        };
        match op {
            Cast::Trunc => a & Self::mask(tb.unwrap()),
            Cast::ZExt => a,
            Cast::SExt => signed(fb.unwrap(), a) as u64 & Self::mask(tb.unwrap()),
            Cast::FpToUi => {
                let x = fl(a);
                (if x.is_nan() || x < 0.0 { 0 } else { x as u64 }) & Self::mask(tb.unwrap())
            }
            Cast::FpToSi => (fl(a) as i64 as u64) & Self::mask(tb.unwrap()),
            Cast::UiToFp => to_float(a as f64),
            Cast::SiToFp => to_float(signed(fb.unwrap(), a) as f64),
            Cast::FpTrunc => to_float(fl(a)),
            Cast::FpExt => {
                if self.is_half(from) && matches!(self.m.types[to.0 as usize], TypeDef::Float) {
                    let h = a & 0xFFFF;
                    if h & 0x7C00 == 0x7C00 && h & 0x3FF != 0 {
                        ((h & 0x8000) << 16) | 0x7FC0_0000 | ((h & 0x3FF) << 13)
                    } else {
                        f32_out(f16_value(h) as f32)
                    }
                } else {
                    to_float(fl(a))
                }
            }
            Cast::Bitcast => a,
        }
    }

    /// The `dx.op` arithmetic the clean-up reasons about (clamps, bounds,
    /// bit fields), as DXIL defines it; `None` for the rest, which stay
    /// fixed functions of their arguments.
    fn arithmetic(&self, short: &str, a: &[u64], ty: Ty) -> Option<u64> {
        let int = |k: usize| a.get(k).map(|&x| x & 0xffff_ffff);
        let s32 = |k: usize| a.get(k).map(|&x| x as u32 as i32);
        let fl = |k: usize| a.get(k).map(|&x| f32::from_bits(x as u32));
        let bits32 = self.bits(ty) == Some(32);
        let f32ty = matches!(self.m.types[ty.0 as usize], TypeDef::Float);
        let op = a.first()?;
        let r = match (short, op) {
            (s, 37) if s.starts_with("binary.i32") => s32(1)?.max(s32(2)?) as u32 as u64,
            (s, 38) if s.starts_with("binary.i32") => s32(1)?.min(s32(2)?) as u32 as u64,
            (s, 39) if s.starts_with("binary.i32") => int(1)?.max(int(2)?),
            (s, 40) if s.starts_with("binary.i32") => int(1)?.min(int(2)?),
            (s, 35) if s.starts_with("binary.f32") && f32ty => {
                let (x, y) = (fl(1)?, fl(2)?);
                u64::from(
                    if x.is_nan() {
                        y
                    } else if y.is_nan() {
                        x
                    } else {
                        x.max(y)
                    }
                    .to_bits(),
                )
            }
            (s, 36) if s.starts_with("binary.f32") && f32ty => {
                let (x, y) = (fl(1)?, fl(2)?);
                u64::from(
                    if x.is_nan() {
                        y
                    } else if y.is_nan() {
                        x
                    } else {
                        x.min(y)
                    }
                    .to_bits(),
                )
            }
            (s, k)
                if s.starts_with("unary.f32")
                    && f32ty
                    && matches!(k, 6 | 7 | 12 | 13 | 14 | 21..=29) =>
            {
                let x = fl(1)?;
                let r = match k {
                    6 => x.abs(),
                    7 => {
                        if x.is_nan() {
                            0.0
                        } else {
                            x.clamp(0.0, 1.0)
                        }
                    }
                    12 => x.cos(),
                    13 => x.sin(),
                    14 => x.tan(),
                    21 => x.exp2(),
                    22 => x - x.floor(),
                    23 => x.log2(),
                    24 => x.sqrt(),
                    25 => 1.0 / x.sqrt(),
                    26 => x.round_ties_even(),
                    27 => x.floor(),
                    28 => x.ceil(),
                    _ => x.trunc(),
                };
                u64::from(r.to_bits())
            }
            (s, 46) if s.starts_with("tertiary.f32") && f32ty => {
                u64::from((fl(1)? * fl(2)? + fl(3)?).to_bits())
            }
            (s, 48) if s.starts_with("tertiary.i32") && bits32 => {
                (s32(1)?.wrapping_mul(s32(2)?).wrapping_add(s32(3)?)) as u32 as u64
            }
            (s, 49) if s.starts_with("tertiary.i32") && bits32 => (int(1)? as u32)
                .wrapping_mul(int(2)? as u32)
                .wrapping_add(int(3)? as u32)
                as u64,
            (s, 52) if s.starts_with("tertiary.i32") && bits32 => {
                // Ubfe(width, offset, value)
                let (w, o, v) = ((int(1)? & 31) as u32, (int(2)? & 31) as u32, int(3)? as u32);
                if w == 0 {
                    0
                } else if w + o < 32 {
                    u64::from((v << (32 - w - o)) >> (32 - w))
                } else {
                    u64::from(v >> o)
                }
            }
            (s, 51) if s.starts_with("tertiary.i32") && bits32 => {
                let (w, o, v) = ((int(1)? & 31) as u32, (int(2)? & 31) as u32, s32(3)?);
                if w == 0 {
                    0
                } else if w + o < 32 {
                    ((v << (32 - w - o)) >> (32 - w)) as u32 as u64
                } else {
                    (v >> o) as u32 as u64
                }
            }
            (s, 53) if s.starts_with("quaternary.i32") && bits32 => {
                // Bfi(width, offset, value, replaced)
                let (w, o, v, r) = (
                    (int(1)? & 31) as u32,
                    (int(2)? & 31) as u32,
                    int(3)? as u32,
                    int(4)? as u32,
                );
                let mask = (((1u64 << w) - 1) as u32) << o;
                u64::from(((v << o) & mask) | (r & !mask))
            }
            (s, 31) if s.starts_with("unaryBits") => u64::from((int(1)? as u32).count_ones()),
            (s, 30) if s.starts_with("unary.i32") && bits32 => {
                u64::from((int(1)? as u32).reverse_bits())
            }
            (s, 130) if s.starts_with("legacyF32ToF16") && bits32 => {
                // D3D12 legacyF32ToF16: IEEE binary16 RTZ conversion.
                let x = int(1)? as u32;
                let sign = (x >> 16) & 0x8000;
                let abs = x & 0x7FFF_FFFF;
                let bits = if abs > 0x7F80_0000 {
                    0x7FFF
                } else if abs == 0x7F80_0000 {
                    sign | 0x7C00
                } else if abs < 0x3880_0000 {
                    let e = abs >> 23;
                    let s = 126u32.saturating_sub(e).min(31);
                    let mant = if e == 0 { 0 } else { (abs & 0x7F_FFFF) | 0x80_0000 };
                    sign | (mant >> s)
                } else {
                    let normal = (abs - 0x3800_0000) >> 13;
                    sign | normal.min(0x7BFF)
                };
                u64::from(bits)
            }
            (s, 131) if s.starts_with("legacyF16ToF32") && f32ty => {
                let h = a.get(1).copied()? & 0xFFFF;
                if h & 0x7C00 == 0x7C00 && h & 0x3FF != 0 {
                    ((h & 0x8000) << 16) | 0x7FC0_0000 | ((h & 0x3FF) << 13)
                } else {
                    f32_out(f16_value(h) as f32)
                }
            }
            (s, 37) if s.starts_with("binary.i16") && self.bits(ty) == Some(16) => {
                signed(16, *a.get(1)?).max(signed(16, *a.get(2)?)) as u16 as u64
            }
            (s, 38) if s.starts_with("binary.i16") && self.bits(ty) == Some(16) => {
                signed(16, *a.get(1)?).min(signed(16, *a.get(2)?)) as u16 as u64
            }
            (s, 39) if s.starts_with("binary.i16") && self.bits(ty) == Some(16) => {
                (*a.get(1)? & 0xFFFF).max(*a.get(2)? & 0xFFFF)
            }
            (s, 40) if s.starts_with("binary.i16") && self.bits(ty) == Some(16) => {
                (*a.get(1)? & 0xFFFF).min(*a.get(2)? & 0xFFFF)
            }
            (s, 48 | 49) if s.starts_with("tertiary.i16") && self.bits(ty) == Some(16) => {
                ((*a.get(1)? as u16)
                    .wrapping_mul(*a.get(2)? as u16)
                    .wrapping_add(*a.get(3)? as u16)) as u64
            }
            (s, &k) if s.starts_with("unary.f16") && self.is_half(ty) => {
                let raw = *a.get(1)?;
                if k == 6 {
                    raw & 0x7FFF
                } else {
                    let x = f16_value(raw);
                    let res = match k {
                        7 if x.is_nan() || x <= 0.0 => 0.0,
                        7 => x.min(1.0),
                        26 => x.round_ties_even(),
                        27 => x.floor(),
                        28 => x.ceil(),
                        29 => x.trunc(),
                        _ => return None,
                    };
                    f16_round(res)
                }
            }
            (s, &k) if s.starts_with("binary.f16") && self.is_half(ty) && matches!(k, 35 | 36) => {
                let (x, y) = (f16_value(*a.get(1)?), f16_value(*a.get(2)?));
                let max = k == 35;
                let res = if x.is_nan() {
                    y
                } else if y.is_nan() {
                    x
                } else if (x > y) == max || (x == y && (x.is_sign_positive() == max)) {
                    x
                } else {
                    y
                };
                f16_round(res)
            }
            (s, 46) if s.starts_with("tertiary.f16") && self.is_half(ty) => {
                let (x, y, z) = (
                    f16_value(*a.get(1)?),
                    f16_value(*a.get(2)?),
                    f16_value(*a.get(3)?),
                );
                f16_round(x.mul_add(y, z))
            }
            _ => return None,
        };
        Some(r)
    }

    fn note(&mut self, what: u64, args: Vec<u64>) {
        self.rec.effects.push((what, args));
    }

    fn call(&mut self, f: u32, args: &[V], ty: Ty) -> Val {
        let Some(t) = self.coarse_thread.clone() else {
            return self.call_any(f, args, ty);
        };
        let name = self.m.funcs[f as usize].name.clone();
        let short = name.strip_prefix("dx.op.").unwrap_or(&name);
        let arg = |s: &mut Self, k: usize| s.get(args[k]).s();
        let [x, y, _] = t.threads;
        match short {
            "groupId.i32" => return Val::S(u64::from(t.group[arg(self, 1) as usize])),
            "flattenedThreadIdInGroup.i32" => return Val::S(u64::from(t.flat)),
            "waveGetLaneIndex" => return Val::S(u64::from(t.flat & 31)),
            "threadIdInGroup.i32" => {
                let id = [t.flat % x, t.flat / x % y, t.flat / (x * y)];
                return Val::S(u64::from(id[arg(self, 1) as usize]));
            }
            "threadId.i32" => {
                let c = arg(self, 1) as usize;
                let id = [t.flat % x, t.flat / x % y, t.flat / (x * y)];
                return Val::S(u64::from(t.group[c].wrapping_mul(t.threads[c]).wrapping_add(id[c])));
            }
            "createHandleFromBinding" => {
                let mut a = Vec::new();
                self.get(args[1]).flat(&mut a);
                if a == [0, 0, u64::from(USER_DATA_SPACE), 2] {
                    return Val::S(USER_TABLE);
                }
            }
            _ => {}
        }
        let v = self.call_any(f, args, ty);
        if short.starts_with("cbufferLoadLegacy") && arg(self, 1) == USER_TABLE {
            let row = arg(self, 2) as u32;
            if let Val::A(mut cols) = v {
                for &(index, value) in &t.user {
                    if index / 4 == row {
                        cols[(index % 4) as usize] = Val::S(u64::from(value));
                    }
                }
                return Val::A(cols);
            }
        }
        v
    }

    fn call_any(&mut self, f: u32, args: &[V], ty: Ty) -> Val {
        let func = &self.m.funcs[f as usize];
        let name = func.name.clone();
        let short = name.strip_prefix("dx.op.").unwrap_or(&name).to_string();
        let mut a = Vec::new();
        for &x in args {
            self.get(x).flat(&mut a);
        }
        let nh = if short.starts_with("waveReadLaneAt.") {
            name_hash("waveReadLaneAt")
        } else if short.starts_with("waveReadLaneFirst.") {
            name_hash("waveReadLaneFirst")
        } else if short.starts_with("quadReadLaneAt.") {
            name_hash("quadReadLaneAt")
        } else if short.starts_with("quadOp.") {
            name_hash("quadOp")
        } else {
            name_hash(&short)
        };
        if let Some(lane) = self.lane {
            if self.folded.contains(&self.at) {
                let mut x = Vec::new();
                self.get(args[1]).flat(&mut x);
                self.operands.push((self.at, x));
                return self.get(args[1]);
            }
            if WAVE_WIDE.iter().any(|w| short.starts_with(w)) {
                let n = self.wave_calls.entry(self.at).or_insert(0);
                *n += 1;
                let x = hash_all(nh, &[u64::from(self.at), *n]);
                return self.shaped(ty, x);
            }
            if LANE_VARYING.iter().any(|w| short.starts_with(w)) {
                let x = hash_all(nh ^ lane.wrapping_add(1), &a);
                return self.shaped(ty, x);
            }
        }
        if short == "annotateHandle" {
            return self.get(args[1]);
        }
        if let Some(t) = self.thread
            && (short.starts_with("flattenedThreadIdInGroup")
                || (short.starts_with("threadIdInGroup") && a.get(1) == Some(&0)))
        {
            return Val::S(t);
        }
        // The host's own tables in ROOT_CBV_SPACE, recognised by their reads below.
        if short == "createHandleFromBinding"
            && a.len() >= 5
            && a[3] == u64::from(ROOT_CBV_SPACE)
            && a[4] == 0
        {
            return Val::S(HOST_TABLE | a[1]);
        }
        if let Some(v) = self.arithmetic(&short, &a, ty) {
            let float_op = ["unary.f32", "binary.f32", "tertiary.f32"].contains(&short.as_str());
            if float_op && a[0] != 6 && f32::from_bits(v as u32).is_nan() {
                return Val::S(NAN32);
            }
            return Val::S(v);
        }
        let class = if short == "waveGetLaneIndex" || short == "waveGetLaneCount" {
            Effect::Pure
        } else {
            self.effects[f as usize]
        };
        let h0 = |a: &[u64]| hash_all(nh, a);
        match class {
            Effect::Pure => self.shaped(ty, h0(&a)),
            Effect::Lanes => {
                self.rec.lanes.push((self.at, a.clone()));
                self.shaped(ty, h0(&a))
            }
            Effect::Reads => {
                // a[0] opcode, a[1] handle; the place is the rest but mask
                // and alignment for raw loads
                let handle = a.get(1).copied().unwrap_or(0);
                if short.starts_with("rawBufferLoad") {
                    let base =
                        a[2].wrapping_add(if args.len() > 3 { a[3] } else { 0 }) & 0xffff_ffff;
                    let mut out = Vec::new();
                    for k in 0..4u64 {
                        let place = (base + 4 * k) & 0xffff_ffff;
                        if place >= PAST_EVERY_VIEW {
                            out.push(Val::S(0));
                            continue;
                        }
                        let x = self
                            .mem
                            .get(&(handle, place))
                            .copied()
                            .unwrap_or_else(|| hash_all(self.seed, &[handle, place]));
                        out.push(Val::S(host_contract(handle, x & 0xffff_ffff)));
                    }
                    out.push(Val::S(0));
                    return Val::A(out);
                }
                let place = hash_all(nh, a.get(2..).unwrap_or(&[]));
                let x = self
                    .mem
                    .get(&(handle, place))
                    .copied()
                    .unwrap_or_else(|| hash_all(self.seed, &[handle, place]));
                self.shaped(ty, x)
            }
            Effect::Writes => {
                let handle = a.get(1).copied().unwrap_or(0);
                if short.starts_with("rawBufferStore") && a.len() >= 9 {
                    let base = a[2].wrapping_add(a[3]) & 0xffff_ffff;
                    let mask = a[8];
                    for k in 0..4u64 {
                        if mask >> k & 1 != 0 && (base + 4 * k) & 0xffff_ffff < PAST_EVERY_VIEW {
                            self.mem
                                .insert((handle, (base + 4 * k) & 0xffff_ffff), a[4 + k as usize]);
                        }
                    }
                } else if short.starts_with("bufferStore") || short.starts_with("textureStore") {
                    // any later read of this handle at this place: a fixed function of the store
                    let n = a.len();
                    let place = hash_all(nh, a.get(2..n.saturating_sub(5).max(2)).unwrap_or(&[]));
                    self.mem.insert((handle, place), hash_all(self.seed, &a));
                } else if short.starts_with("atomic") {
                    let place = hash_all(nh, a.get(2..a.len().clamp(2, 5)).unwrap_or(&[]));
                    self.mem
                        .insert((handle, place), hash_all(self.seed ^ 1, &a));
                }
                self.note(nh, a.clone());
                let n = self.rec.effects.len() as u64;
                self.shaped(ty, hash_all(self.seed, &[nh, n]))
            }
        }
    }

    fn run(&mut self, limit: usize) -> Stop {
        let m = self.m;
        loop {
            let (b, from) = (self.b, self.from);
            let blk = &m.blocks[b];
            if self.k == 0 {
                self.rec.blocks += 1;
                if self.rec.blocks > limit {
                    return Stop::Limit;
                }
                // phis together, from the block we came from
                let mut phi_vals = Vec::new();
                for &p in &blk.phis {
                    let Op::Phi(inc) = &m.insts[p as usize].op else {
                        unreachable!()
                    };
                    let v = inc
                        .iter()
                        .find(|(_, pb)| *pb == from)
                        .map(|(v, _)| self.get(*v))
                        .unwrap_or_else(|| panic!("phi %{p} has no value from block {from}"));
                    phi_vals.push((p, v));
                }
                for (p, v) in phi_vals {
                    self.vals[p as usize] = Some(v);
                }
            }
            while let Some(&i) = blk.body.get(self.k) {
                self.k += 1;
                self.rec.steps += 1;
                let inst = &m.insts[i as usize];
                let ty = inst.ty;
                let v = match &inst.op {
                    Op::Bin(op, a, c) => {
                        let (x, y) = (self.get(*a).s(), self.get(*c).s());
                        if matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem)
                            && let Some(bits) = self.bits(ty)
                            && y & Self::mask(bits) == 0
                        {
                            self.rec.zero_divisions.push(i);
                        }
                        Some(Val::S(self.bin(ty, *op, x, y)))
                    }
                    Op::Cast(op, a) => {
                        let from_t = m.type_of(*a);
                        Some(Val::S(self.cast(*op, from_t, ty, self.get(*a).s())))
                    }
                    Op::Cmp(p, a, c) => {
                        let t = m.type_of(*a);
                        Some(Val::S(u64::from(self.cmp(
                            t,
                            *p,
                            self.get(*a).s(),
                            self.get(*c).s(),
                        ))))
                    }
                    Op::Select(c, t, f) => Some(if self.get(*c).s() & 1 != 0 {
                        self.get(*t)
                    } else {
                        self.get(*f)
                    }),
                    Op::Extract(a, n) => match self.get(*a) {
                        Val::A(v) => Some(v[*n as usize].clone()),
                        Val::S(_) => panic!("extract of a scalar"),
                    },
                    Op::Call(f, args) => {
                        self.at = i;
                        Some(self.call(*f, args, ty))
                    }
                    Op::Phi(_) => unreachable!(),
                    Op::Gep(_, p, idx) => {
                        let base = self.get(*p).s();
                        let k = idx.last().map_or(0, |&x| self.get(x).s());
                        Some(Val::S(base.wrapping_add(k & 0xffff_ffff)))
                    }
                    Op::Load(p) => {
                        let at = self.get(*p).s();
                        Some(match self.mem.get(&(0, at)).copied() {
                            // what was stored, whole (only made-up values are cut)
                            Some(x) => {
                                let narrow = std::mem::replace(&mut self.narrow, !0);
                                let v = self.shaped(ty, x);
                                self.narrow = narrow;
                                v
                            }
                            None => self.shaped(ty, hash_all(self.seed ^ 2, &[at])),
                        })
                    }
                    Op::Store(p, v) => {
                        let at = self.get(*p).s();
                        let x = self.get(*v).s();
                        self.mem.insert((0, at), x);
                        self.note(1, vec![at, x]);
                        None
                    }
                    Op::AtomicRmw(op, p, v) => {
                        let at = self.get(*p).s();
                        let x = self.get(*v).s();
                        let old = self
                            .mem
                            .get(&(0, at))
                            .copied()
                            .unwrap_or_else(|| hash_all(self.seed ^ 2, &[at]))
                            & 0xffff_ffff;
                        let new = hash_all(*op as u64, &[old, x]) & 0xffff_ffff;
                        self.mem.insert((0, at), new);
                        self.note(2, vec![at, x, *op as u64]);
                        Some(Val::S(old))
                    }
                    Op::CmpXchg(p, e, n) => {
                        let at = self.get(*p).s();
                        let (e, n) = (self.get(*e).s(), self.get(*n).s());
                        let old = self
                            .mem
                            .get(&(0, at))
                            .copied()
                            .unwrap_or_else(|| hash_all(self.seed ^ 2, &[at]))
                            & 0xffff_ffff;
                        if old == e {
                            self.mem.insert((0, at), n);
                        }
                        self.note(3, vec![at, e, n]);
                        Some(Val::A(vec![Val::S(old), Val::S(u64::from(old == e))]))
                    }
                };
                if let Some(v) = v {
                    self.vals[i as usize] = Some(v);
                }
                let barrier = |f: u32| m.funcs[f as usize].name == "dx.op.barrier";
                if self.thread.is_some() && matches!(inst.op, Op::Call(f, _) if barrier(f)) {
                    return Stop::Barrier;
                }
            }
            self.k = 0;
            self.from = b;
            match blk.term {
                Some(Term::Br(t)) => self.b = t,
                Some(Term::CondBr(c, t, f)) => {
                    self.b = if self.get(c).s() & 1 != 0 { t } else { f };
                }
                Some(Term::Ret) | None => {
                    self.rec.finished = true;
                    return Stop::Ret;
                }
            }
        }
    }
}

impl Val {
    fn zeroed(self) -> Val {
        match self {
            Val::S(_) => Val::S(0),
            Val::A(v) => Val::A(v.into_iter().map(Val::zeroed).collect()),
        }
    }
}

/// Runs `m`'s `main` as one thread, with memory and inputs made of `seed`,
/// entering at most `limit` blocks.
pub(crate) fn run(m: &Module, seed: u64, limit: usize) -> Record {
    run_narrow(m, seed, limit, !0)
}

/// [`run`] with the values made up for calls and memory cut to the bits of
/// `narrow`: small values take the branches that compare them with small
/// constants (a lane index, a count, a flag) both ways.
pub(crate) fn run_narrow(m: &Module, seed: u64, limit: usize, narrow: u64) -> Record {
    run_with(m, seed, limit, narrow, None)
}

/// [`run`] as compute thread `thread`: its ids and user-data dwords are what `thread` says.
pub(crate) fn run_thread(m: &Module, seed: u64, limit: usize, thread: Thread) -> Record {
    run_with(m, seed, limit, !0, Some(thread))
}

fn run_with(m: &Module, seed: u64, limit: usize, narrow: u64, thread: Option<Thread>) -> Record {
    let mut mach = Machine::new(m, seed, narrow, None);
    mach.coarse_thread = thread;
    mach.run(limit);
    let mem = std::mem::take(&mut mach.mem);
    finish(mach.rec, mem)
}

/// The calls whose result is one lane's own ([`run_lane`]): its ids,
/// inputs and place in its quad or among the lanes before it.
const LANE_VARYING: &[&str] = &[
    "loadInput",
    "threadId",
    "flattenedThreadIdInGroup",
    "waveGetLaneIndex",
    "primitiveID",
    "sampleIndex",
    "coverage",
    "innerCoverage",
    "isHelperLane",
    "evalSnapped",
    "evalSampleIndex",
    "evalCentroid",
    "attributeAtVertex",
    "barycentrics",
    "viewID",
    "waveIsFirstLane",
    "wavePrefix",
    "waveMultiPrefix",
    "waveMatch",
    "quadReadLaneAt",
    "quadOp",
    "quadVote",
    "outputControlPointID",
    "gsInstanceID",
    "domainLocation",
    "loadOutputControlPoint",
    "loadPatchConstant",
];

/// The calls every lane of the wave gets the same result of ([`run_lane`]).
const WAVE_WIDE: &[&str] = &[
    "waveActive",
    "waveAnyTrue",
    "waveAllTrue",
    "waveAllEqual",
    "waveReadLaneFirst",
    "waveReadLaneAt",
];

/// Runs `m`'s `main` as lane `lane` of a wave, for checking that the lane
/// reads `folded` (instruction ids) are passed what every lane holds the
/// same: the calls in [`LANE_VARYING`] make up a result of the lane as
/// well as their arguments, the calls in [`WAVE_WIDE`] one of the call and
/// how often it ran (the same in every lane), and each call in `folded`
/// gives its operand (so that a fold that depends on another is checked
/// against it). The operand each call in `folded` was passed, by call,
/// in order.
pub(crate) fn run_lane(
    m: &Module,
    seed: u64,
    limit: usize,
    lane: u64,
    folded: &[u32],
) -> Vec<(u32, Vec<u64>)> {
    let mut mach = Machine::new(m, seed, !0, None);
    mach.lane = Some(lane);
    mach.folded = folded.to_vec();
    mach.run(limit);
    mach.operands
}

/// Runs `m`'s `main` as the `threads` threads of one group: the same inputs
/// and memory (`seed`), each its own index in the group
/// (`flattenedThreadIdInGroup`, `threadIdInGroup`'s x), one memory for all.
/// Every thread runs up to its next group barrier before any runs past it;
/// panics when they do not all meet as many barriers. Each thread's record,
/// in order, with the memory the group left.
pub(crate) fn run_group(
    m: &Module,
    seed: u64,
    threads: u32,
    limit: usize,
    narrow: u64,
) -> Vec<Record> {
    let mut machines: Vec<Machine> = (0..threads)
        .map(|t| Machine::new(m, seed, narrow, Some(u64::from(t))))
        .collect();
    let mut mem = HashMap::new();
    let mut meetings = 0;
    loop {
        let mut stops = Vec::new();
        for mach in &mut machines {
            mach.mem = std::mem::take(&mut mem);
            stops.push(mach.run(limit));
            mem = std::mem::take(&mut mach.mem);
        }
        if stops.iter().all(|&s| s != Stop::Barrier) {
            break;
        }
        assert!(
            stops.iter().all(|&s| s == Stop::Barrier),
            "seed {seed}: after {meetings} barriers, some threads meet another and some do not"
        );
        meetings += 1;
    }
    machines
        .into_iter()
        .map(|mach| finish(mach.rec, mem.clone()))
        .collect()
}

/// `rec` with the final memory, which is part of what the run did.
fn finish(mut rec: Record, mem: HashMap<(u64, u64), u64>) -> Record {
    let mut mem: Vec<_> = mem.into_iter().collect();
    mem.sort_unstable();
    rec.effects.push((
        u64::MAX,
        mem.into_iter().flat_map(|((h, p), x)| [h, p, x]).collect(),
    ));
    rec
}

impl<'a> Machine<'a> {
    fn new(m: &'a Module, seed: u64, narrow: u64, thread: Option<u64>) -> Self {
        Machine {
            narrow,
            m,
            seed,
            vals: vec![None; m.insts.len()],
            mem: HashMap::new(),
            rec: Record {
                effects: Vec::new(),
                blocks: 0,
                finished: false,
                steps: 0,
                lanes: Vec::new(),
                zero_divisions: Vec::new(),
            },
            at: 0,
            effects: m.funcs.iter().map(effect).collect(),
            thread,
            coarse_thread: None,
            lane: None,
            folded: Vec::new(),
            operands: Vec::new(),
            wave_calls: HashMap::new(),
            b: 0,
            from: usize::MAX,
            k: 0,
        }
    }
}

/// Whether every value `m` reads is made where every path to the read has
/// made it (SSA dominance), each block's own values before their reads.
pub(crate) fn check_dominance(m: &Module) -> Result<(), String> {
    let n = m.blocks.len();
    let reached = m.reached();
    // iterative dominator sets (small modules in tests; real ones are fine too)
    let order: Vec<usize> = (0..n).filter(|&b| reached[b]).collect();
    let mut preds = vec![Vec::new(); n];
    for &b in &order {
        for &s in super::successors(m.blocks[b].term).iter() {
            preds[s].push(b);
        }
    }
    let tree = m.dominator_tree_for_tests();
    let mut idom = vec![usize::MAX; n];
    let mut depth = vec![0u32; n];
    for &b in &tree.0 {
        for &c in &tree.1[b] {
            idom[c] = b;
            depth[c] = depth[b] + 1;
        }
    }
    let dominates = |a: usize, mut b: usize| {
        while depth[b] > depth[a] {
            b = idom[b];
        }
        a == b
    };
    let mut home = vec![(usize::MAX, 0usize); m.insts.len()];
    for &b in &order {
        for (k, &i) in m.blocks[b].phis.iter().enumerate() {
            home[i as usize] = (b, k);
        }
        let np = m.blocks[b].phis.len();
        for (k, &i) in m.blocks[b].body.iter().enumerate() {
            home[i as usize] = (b, np + k);
        }
    }
    let ok_at = |v: V, b: usize, pos: usize| -> Result<(), String> {
        if let V::Inst(o) = v {
            let (hb, hp) = home[o as usize];
            if hb == usize::MAX {
                return Err(format!("%{o} is in no reached block"));
            }
            if !(dominates(hb, b) && (hb != b || hp < pos)) {
                return Err(format!(
                    "%{o} (block {hb}) does not dominate its use in block {b}"
                ));
            }
        }
        Ok(())
    };
    for &b in &order {
        let blk = &m.blocks[b];
        for &p in &blk.phis {
            let Op::Phi(inc) = &m.insts[p as usize].op else {
                unreachable!()
            };
            for &(v, pb) in inc {
                if reached[pb] {
                    ok_at(v, pb, usize::MAX)?;
                }
            }
        }
        let np = blk.phis.len();
        for (k, &i) in blk.body.iter().enumerate() {
            let mut r = Ok(());
            super::for_each_operand(&m.insts[i as usize].op, |v| {
                if r.is_ok() {
                    r = ok_at(v, b, np + k);
                }
            });
            r?;
        }
        if let Some(Term::CondBr(c, _, _)) = blk.term {
            ok_at(c, b, usize::MAX)?;
        }
    }
    Ok(())
}
