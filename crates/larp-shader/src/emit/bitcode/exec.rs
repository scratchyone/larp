//! An exact CPU executor of a module this crate wrote, for the differential
//! harness (`rdna2-diff`, feature `harness`).
//!
//! Unlike [`super::interp`] (which hashes every `dx.op` call so that two
//! modules can be compared with each other), every instruction and every
//! `dx.op` here computes what DXIL defines, bit for bit. Where DXIL leaves the
//! result to the implementation, the choice is a [`HostModel`] knob, never a
//! silent pick: the harness runs a case under several models and calls a
//! result *host-defined* when only the model decides it.
//!
//! - LLVM's float instructions are IEEE 754 binary16/32/64 with round to
//!   nearest even, on the operands after [`HostModel`]'s denormal handling
//!   (the module declares no `fp32-denorm-mode`, so DXIL's default "any"
//!   applies: flushing or keeping f32 denormals are both allowed).
//! - NaN results take [`NanRule`]'s bits (DXIL never fixes a NaN payload).
//! - `FMad` is fused or not by [`HostModel::fmad_fused`] (DXIL lets either be).
//! - The approximate operations (`Cos`, `Sin`, `Exp`, `Log`, `Sqrt`, `Rsqrt`,
//!   `Tan`, the hyperbolics and inverses) give the correctly rounded value
//!   (computed in f64) and count as [`Outcome::approximate`]: DXIL bounds
//!   their error, it does not define their bits.
//!
//! Every lane runs as its own thread to its end; a lane-dependent operation
//! (wave and quad operations, implicit-derivative samples) is refused with an
//! error, since lanes are not run together here.

use std::collections::HashMap;

use super::{Bin, Cast, Const, Module, Op, Term, Ty, TypeDef, V};

/// What a run did, beyond the buffers it stored to.
#[derive(Debug, Clone, Default)]
pub struct Outcome {
    /// Approximate operations run, any thread: `dx.op`s by DXIL opcode, LLVM's
    /// float divide and remainder as 1000 + their `Bin` code.
    pub approximate: Vec<u32>,
    /// Places where LLVM gives poison or undefined behaviour and the executor
    /// carried on with a stated value (out-of-range float to integer, a
    /// shift by the width or more, an integer division by zero).
    pub undefined: Vec<String>,
    /// Instructions run, all threads.
    pub steps: u64,
    /// Every `dx.op` opcode the run called (sorted, distinct).
    pub dx_ops: Vec<u32>,
}

/// A resource the module reaches, by how it names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResKey {
    /// `createHandleFromBinding` / `createHandle`: class (0 SRV, 1 UAV, 2 CBV,
    /// 3 sampler), space, register.
    Binding { class: u8, space: u32, register: u32 },
    /// `createHandleFromHeap` (resource heap), by index.
    Heap(u32),
}

/// One buffer's dwords. Reads past its end give 0 and stores there are
/// dropped (D3D12's bounds rule for raw and structured views); a resource
/// with no buffer given reads as zeros.
#[derive(Debug, Clone)]
pub struct Buffer {
    pub key: ResKey,
    pub data: Vec<u32>,
}

/// Which threads run, and what the host sets for them.
#[derive(Debug, Clone)]
pub struct Lanes {
    /// `numthreads` of the group; every thread of group `group` runs.
    pub threads: [u32; 3],
    pub group: [u32; 3],
    /// The host wave size (`WaveGetLaneCount`).
    pub wave: u32,
}

/// How denormals of one float width are treated (inputs and results alike).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Denorm {
    Preserve,
    Flush,
}

/// The bits of NaN results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanRule {
    /// The first NaN operand, quieted; an invalid operation gives the
    /// default NaN (`0xFFC00000` for f32, as x86 SSE and llvmpipe do).
    Propagate,
    /// Always this f32 pattern (f16 and f64 likewise: all-ones payload,
    /// positive), as NVIDIA's hardware is believed to give (unverified).
    Canonical,
}

/// Which way `FMax`/`FMin` order +0 and -0 (DXIL leaves it open).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroOrder {
    /// -0 < +0, as IEEE 754-2019 maximum/minimum.
    Signed,
    /// Equal: the first operand is the result.
    First,
    /// Equal: the second operand is the result.
    Second,
}

/// How `LegacyF32ToF16` rounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rounding {
    NearestEven,
    TowardZero,
}

/// The implementation's choices where DXIL leaves them open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostModel {
    pub f32_denorm: Denorm,
    pub f16_denorm: Denorm,
    pub f64_denorm: Denorm,
    pub nan: NanRule,
    pub fmad_fused: bool,
    pub zero_order: ZeroOrder,
    pub f32_to_f16: Rounding,
    /// With f32 denormals flushed: a result is flushed when its exact value is
    /// below the least normal (tininess before rounding), else when the rounded
    /// result is a denormal.
    pub f32_tiny_before_rounding: bool,
    /// Out-of-range float-to-integer conversions saturate (D3D), else give 0.
    pub fp_to_int_saturates: bool,
    /// `Saturate` of -0 gives +0 (else -0, which lies in [0, 1]).
    pub saturate_zero_positive: bool,
}

impl HostModel {
    /// IEEE throughout: denormals kept, NaNs propagated, `FMad` unfused,
    /// signed zeros ordered.
    pub const IEEE: HostModel = HostModel {
        f32_denorm: Denorm::Preserve,
        f16_denorm: Denorm::Preserve,
        f64_denorm: Denorm::Preserve,
        nan: NanRule::Propagate,
        fmad_fused: false,
        zero_order: ZeroOrder::Signed,
        f32_to_f16: Rounding::NearestEven,
        f32_tiny_before_rounding: false,
        fp_to_int_saturates: true,
        saturate_zero_positive: false,
    };
}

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
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fk {
    H,
    F,
    D,
}

const fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1u64 << bits) - 1 }
}

fn sext(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 { (x | !mask(bits)) as i64 } else { x as i64 }
}

/// binary16 bits to f64 (exact).
pub fn f16_to_f64(h: u64) -> f64 {
    let h = h & 0xFFFF;
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10) & 0x1F;
    let m = (h & 0x3FF) as f64;
    match e {
        0 => s * m * 2f64.powi(-24),
        31 if m == 0.0 => s * f64::INFINITY,
        31 => f64::from_bits(((h & 0x8000) << 48) | 0x7FF8_0000_0000_0000 | ((h & 0x1FF) << 42)),
        _ => s * (1024.0 + m) * 2f64.powi(e as i32 - 25),
    }
}

/// f64 to binary16 bits, rounded to nearest even or toward zero (NaN keeps
/// its sign and top payload bits, quieted).
pub fn f64_to_f16(x: f64, rtz: bool) -> u64 {
    let b = x.to_bits();
    let sign = (b >> 48) & 0x8000;
    if x.is_nan() {
        return sign | 0x7E00 | ((b >> 42) & 0x1FF);
    }
    let a = x.abs();
    let round = |q: f64| if rtz { q.trunc() } else { q.round_ties_even() };
    if a.is_infinite() {
        return sign | 0x7C00;
    }
    if a < 2f64.powi(-14) {
        return sign | round(a * 2f64.powi(24)) as u64;
    }
    let mut e = ((a.to_bits() >> 52) as i32) - 1023;
    let mut r = round(a * 2f64.powi(10 - e));
    if r >= 2048.0 {
        e += 1;
        r = 1024.0;
    }
    if e > 15 {
        return sign | if rtz { 0x7BFF } else { 0x7C00 };
    }
    sign | (((e + 15) as u64) << 10) | (r as u64 - 1024)
}

struct Thread {
    vals: Vec<Option<Val>>,
    id: [u32; 3],
    flat: u32,
    /// Where it is: block, the block it came from, the next instruction of the
    /// block's body (`None`: the block is yet to be entered).
    b: usize,
    from: usize,
    k: Option<usize>,
    steps: u64,
    done: bool,
}

/// Why a thread stopped.
enum Stop {
    Ret,
    /// At a lane-dependent call (instruction), not yet run.
    Wave(u32),
}

struct Machine<'a> {
    m: &'a Module,
    host: HostModel,
    lanes: &'a Lanes,
    buffers: &'a mut [Buffer],
    /// Handle values by what they name.
    handles: Vec<ResKey>,
    /// Group-shared and static memory, by pointer.
    mem: HashMap<u64, u64>,
    out: Outcome,
}

impl Machine<'_> {
    fn def(&self, t: Ty) -> &TypeDef {
        &self.m.types[t.0 as usize]
    }
    fn fk(&self, t: Ty) -> Option<Fk> {
        match self.def(t) {
            TypeDef::Half => Some(Fk::H),
            TypeDef::Float => Some(Fk::F),
            TypeDef::Double => Some(Fk::D),
            _ => None,
        }
    }
    fn bits(&self, t: Ty) -> Option<u32> {
        match self.def(t) {
            TypeDef::Int(b) => Some(*b),
            TypeDef::Half => Some(16),
            TypeDef::Float => Some(32),
            TypeDef::Double => Some(64),
            _ => None,
        }
    }

    fn zero(&self, t: Ty) -> Val {
        match self.def(t) {
            TypeDef::Struct(_, f) => Val::A(f.clone().iter().map(|&ft| self.zero(ft)).collect()),
            TypeDef::Array(n, e) => Val::A((0..*n).map(|_| self.zero(*e)).collect()),
            _ => Val::S(0),
        }
    }

    fn constant(&self, i: u32) -> Val {
        let (t, c) = &self.m.consts[i as usize];
        match c {
            Const::Int(x) => Val::S(*x as u64 & self.bits(*t).map_or(!0, mask)),
            Const::Half(b) => Val::S(u64::from(*b)),
            Const::Float(b) => Val::S(u64::from(*b)),
            Const::Undef => self.zero(*t),
            Const::Aggregate(f) => Val::A(f.iter().map(|&k| self.constant(k)).collect()),
        }
    }

    fn get(&self, t: &Thread, v: V) -> Val {
        match v {
            V::Const(i) => self.constant(i),
            V::Inst(i) => t.vals[i as usize].clone().unwrap_or_else(|| panic!("%{i} read before it is made")),
            V::Global(g) => Val::S((u64::from(g) + 1) << 40),
            V::Func(f) => Val::S(u64::from(f)),
        }
    }

    // ---- floats -------------------------------------------------------

    fn denorm(&self, k: Fk) -> Denorm {
        match k {
            Fk::H => self.host.f16_denorm,
            Fk::F => self.host.f32_denorm,
            Fk::D => self.host.f64_denorm,
        }
    }

    fn to_f64(k: Fk, x: u64) -> f64 {
        match k {
            Fk::H => f16_to_f64(x),
            Fk::F => f64::from(f32::from_bits(x as u32)),
            Fk::D => f64::from_bits(x),
        }
    }

    fn is_nan(k: Fk, x: u64) -> bool {
        Self::to_f64(k, x).is_nan()
    }

    fn quiet(k: Fk, x: u64) -> u64 {
        match k {
            Fk::H => x | 0x200,
            Fk::F => x | 0x40_0000,
            Fk::D => x | 0x8_0000_0000_0000,
        }
    }

    fn sign_bit(k: Fk) -> u64 {
        match k {
            Fk::H => 0x8000,
            Fk::F => 0x8000_0000,
            Fk::D => 0x8000_0000_0000_0000,
        }
    }

    fn is_denormal(k: Fk, x: u64) -> bool {
        let (e, m) = match k {
            Fk::H => ((x >> 10) & 0x1F, x & 0x3FF),
            Fk::F => ((x >> 23) & 0xFF, x & 0x7F_FFFF),
            Fk::D => ((x >> 52) & 0x7FF, x & 0xF_FFFF_FFFF_FFFF),
        };
        e == 0 && m != 0
    }

    /// The operand as the host reads it (denormals flushed or kept).
    fn fin(&self, k: Fk, x: u64) -> u64 {
        if self.denorm(k) == Denorm::Flush && Self::is_denormal(k, x) { x & Self::sign_bit(k) } else { x }
    }

    /// A result as the host writes it.
    fn fout(&self, k: Fk, x: u64) -> u64 {
        self.fin(k, x)
    }

    /// The NaN result of an operation on `ops` (already read).
    fn nan(&self, k: Fk, ops: &[u64]) -> u64 {
        match self.host.nan {
            NanRule::Canonical => match k {
                Fk::H => 0x7FFF,
                Fk::F => 0x7FFF_FFFF,
                Fk::D => 0x7FFF_FFFF_FFFF_FFFF,
            },
            NanRule::Propagate => match ops.iter().find(|&&x| Self::is_nan(k, x)) {
                Some(&x) => Self::quiet(k, x),
                None => match k {
                    Fk::H => 0xFE00,
                    Fk::F => 0xFFC0_0000,
                    Fk::D => 0xFFF8_0000_0000_0000,
                },
            },
        }
    }

    /// Rounds an exact-enough f64 to `k` (f16: from f64 the double rounding of
    /// +, -, ×, ÷ and √ is harmless; f32: callers compute in f32 themselves).
    fn round_to(k: Fk, x: f64) -> u64 {
        match k {
            Fk::H => f64_to_f16(x, false),
            Fk::F => u64::from((x as f32).to_bits()),
            Fk::D => x.to_bits(),
        }
    }

    fn farith(&self, k: Fk, op: Bin, a: u64, b: u64) -> u64 {
        let (a, b) = (self.fin(k, a), self.fin(k, b));
        let r = match k {
            Fk::F => {
                let (x, y) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
                let r = match op {
                    Bin::Add => x + y,
                    Bin::Sub => x - y,
                    Bin::Mul => x * y,
                    Bin::SDiv => x / y,
                    Bin::URem => x % y,
                    _ => panic!("float {op:?}"),
                };
                u64::from(r.to_bits())
            }
            Fk::D => {
                let (x, y) = (f64::from_bits(a), f64::from_bits(b));
                let r = match op {
                    Bin::Add => x + y,
                    Bin::Sub => x - y,
                    Bin::Mul => x * y,
                    Bin::SDiv => x / y,
                    Bin::URem => x % y,
                    _ => panic!("float {op:?}"),
                };
                r.to_bits()
            }
            Fk::H => {
                let (x, y) = (f16_to_f64(a), f16_to_f64(b));
                let r = match op {
                    Bin::Add => x + y,
                    Bin::Sub => x - y,
                    Bin::Mul => x * y,
                    Bin::SDiv => x / y,
                    Bin::URem => x % y,
                    _ => panic!("float {op:?}"),
                };
                f64_to_f16(r, false)
            }
        };
        if Self::is_nan(k, r) {
            return self.nan(k, &[a, b]);
        }
        if k == Fk::F && op != Bin::URem {
            let (x, y) = (Self::to_f64(k, a), Self::to_f64(k, b));
            let exact = match op {
                Bin::Add => x + y,
                Bin::Sub => x - y,
                Bin::Mul => x * y,
                _ => x / y,
            };
            return self.tiny_f32(exact, r);
        }
        self.fout(k, r)
    }

    /// An f32 result `r` of exact value `exact` (an f64 near enough: exact for
    /// products and sums of f32, within an f64 rounding for the rest) as the host
    /// writes it.
    fn tiny_f32(&self, exact: f64, r: u64) -> u64 {
        if self.host.f32_denorm == Denorm::Flush
            && self.host.f32_tiny_before_rounding
            && exact != 0.0
            && exact.abs() < 2f64.powi(-126)
        {
            return u64::from(exact < 0.0) << 31;
        }
        self.fout(Fk::F, r)
    }

    fn fma(&self, k: Fk, a: u64, b: u64, c: u64, fused: bool) -> u64 {
        if !fused {
            let p = self.farith(k, Bin::Mul, a, b);
            return self.farith(k, Bin::Add, p, c);
        }
        let (a, b, c) = (self.fin(k, a), self.fin(k, b), self.fin(k, c));
        let r = match k {
            Fk::F => u64::from(f32::from_bits(a as u32).mul_add(f32::from_bits(b as u32), f32::from_bits(c as u32)).to_bits()),
            Fk::D => f64::from_bits(a).mul_add(f64::from_bits(b), f64::from_bits(c)).to_bits(),
            // f16 × f16 is exact in f64; f64's fused add then rounds once to
            // 53 bits, and 53 ≥ 2·11 + 2 makes the second rounding harmless.
            Fk::H => f64_to_f16(f16_to_f64(a).mul_add(f16_to_f64(b), f16_to_f64(c)), false),
        };
        if Self::is_nan(k, r) {
            return self.nan(k, &[a, b, c]);
        }
        if k == Fk::F {
            let exact = Self::to_f64(k, a).mul_add(Self::to_f64(k, b), Self::to_f64(k, c));
            return self.tiny_f32(exact, r);
        }
        self.fout(k, r)
    }

    fn fcmp(&self, k: Fk, p: u8, a: u64, b: u64) -> bool {
        let (x, y) = (Self::to_f64(k, self.fin(k, a)), Self::to_f64(k, self.fin(k, b)));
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

    fn fminmax(&self, k: Fk, max: bool, a: u64, b: u64) -> u64 {
        let (a, b) = (self.fin(k, a), self.fin(k, b));
        let (x, y) = (Self::to_f64(k, a), Self::to_f64(k, b));
        let r = if x.is_nan() && y.is_nan() {
            return self.nan(k, &[a, b]);
        } else if x.is_nan() {
            b
        } else if y.is_nan() {
            a
        } else if x == y {
            match self.host.zero_order {
                ZeroOrder::First => a,
                ZeroOrder::Second => b,
                ZeroOrder::Signed => {
                    let a_neg = a & Self::sign_bit(k) != 0;
                    if a_neg == max { b } else { a }
                }
            }
        } else if (x > y) == max {
            a
        } else {
            b
        };
        self.fout(k, r)
    }

    fn cast(&mut self, op: Cast, from: Ty, to: Ty, a: u64) -> u64 {
        let fb = self.bits(from).unwrap_or(64);
        let tb = self.bits(to).unwrap_or(64);
        let ffk = self.fk(from);
        let tfk = self.fk(to);
        match op {
            Cast::Trunc => a & mask(tb),
            Cast::ZExt => a & mask(fb),
            Cast::SExt => sext(fb, a) as u64 & mask(tb),
            Cast::Bitcast => a,
            Cast::FpToUi | Cast::FpToSi => {
                let k = ffk.expect("float source");
                let x = Self::to_f64(k, self.fin(k, a)).trunc();
                let signed = op == Cast::FpToSi;
                let (lo, hi) = if signed {
                    (-(2f64.powi(tb as i32 - 1)), 2f64.powi(tb as i32 - 1))
                } else {
                    (0.0, 2f64.powi(tb as i32))
                };
                if x.is_nan() || x < lo || x >= hi {
                    // LLVM: poison. D3D's float-to-integer rule (D3D11.3 functional
                    // spec): NaN gives 0, the rest saturates; the host's choice.
                    self.out.undefined.push(format!("{op:?} of {a:#x} out of range (LLVM poison; D3D saturates)"));
                    if !self.host.fp_to_int_saturates || x.is_nan() {
                        return 0;
                    }
                    let v = if x < lo { lo } else { hi - 1.0 };
                    return (if signed { v as i64 as u64 } else { v as u64 }) & mask(tb);
                }
                (if signed { x as i64 as u64 } else { x as u64 }) & mask(tb)
            }
            Cast::UiToFp | Cast::SiToFp => {
                let k = tfk.expect("float result");
                let x = a & mask(fb);
                let r = match (op, k) {
                    (Cast::UiToFp, Fk::F) => u64::from((x as f32).to_bits()),
                    (Cast::SiToFp, Fk::F) => u64::from((sext(fb, x) as f32).to_bits()),
                    (Cast::UiToFp, Fk::D) => (x as f64).to_bits(),
                    (Cast::SiToFp, Fk::D) => (sext(fb, x) as f64).to_bits(),
                    // Integers of up to 32 bits are exact in f64; one rounding to f16.
                    (Cast::UiToFp, Fk::H) => f64_to_f16(x as f64, false),
                    (_, Fk::H) => f64_to_f16(sext(fb, x) as f64, false),
                    _ => unreachable!(),
                };
                self.fout(k, r)
            }
            Cast::FpTrunc | Cast::FpExt => {
                let (fk, tk) = (ffk.expect("float"), tfk.expect("float"));
                let a = self.fin(fk, a);
                if Self::is_nan(fk, a) {
                    return self.nan_convert(fk, tk, a);
                }
                let x = Self::to_f64(fk, a);
                let r = match (fk, tk) {
                    (Fk::D, Fk::H) => {
                        // f64 to f16 directly: one rounding.
                        f64_to_f16(x, false)
                    }
                    _ => Self::round_to(tk, x),
                };
                self.fout(tk, r)
            }
        }
    }

    /// A NaN converted between widths: the payload's top bits, quieted
    /// ([`NanRule::Propagate`]), or the canonical NaN.
    fn nan_convert(&self, fk: Fk, tk: Fk, a: u64) -> u64 {
        if self.host.nan == NanRule::Canonical {
            return self.nan(tk, &[]);
        }
        let x = Self::to_f64(fk, a);
        let b = x.to_bits();
        match tk {
            Fk::D => Self::quiet(Fk::D, b),
            Fk::F => Self::quiet(Fk::F, ((b >> 32) & 0x8000_0000) | 0x7F80_0000 | ((b >> 29) & 0x7F_FFFF)),
            Fk::H => f64_to_f16(x, false),
        }
    }

    fn bin(&mut self, ty: Ty, op: Bin, a: u64, b: u64) -> u64 {
        if let Some(k) = self.fk(ty) {
            if matches!(op, Bin::SDiv | Bin::URem) && k != Fk::D {
                // D3D's f32 (and min-precision) divide is bounded at 2.5 ULP, not
                // correctly rounded: the exact quotient here is one admissible answer.
                self.out.approximate.push(1000 + op as u32);
            }
            return self.farith(k, op, a, b);
        }
        let bits = self.bits(ty).expect("integer");
        let (a, b) = (a & mask(bits), b & mask(bits));
        let (sa, sb) = (sext(bits, a), sext(bits, b));
        let shift_ok = |me: &mut Self, what| {
            if b >= u64::from(bits) {
                me.out.undefined.push(format!("{what:?} by {b} of an i{bits} (poison); taken as 0"));
                false
            } else {
                true
            }
        };
        let r = match op {
            Bin::Add => a.wrapping_add(b),
            Bin::Sub => a.wrapping_sub(b),
            Bin::Mul => a.wrapping_mul(b),
            Bin::UDiv | Bin::URem | Bin::SDiv if b == 0 => {
                self.out.undefined.push(format!("{op:?} by zero (undefined); taken as 0"));
                0
            }
            Bin::UDiv => a / b,
            Bin::URem => a % b,
            Bin::SDiv => sa.wrapping_div(sb) as u64,
            Bin::Shl => if shift_ok(self, op) { a << b } else { 0 },
            Bin::LShr => if shift_ok(self, op) { a >> b } else { 0 },
            Bin::AShr => if shift_ok(self, op) { (sa >> b) as u64 } else { 0 },
            Bin::And => a & b,
            Bin::Or => a | b,
            Bin::Xor => a ^ b,
        };
        r & mask(bits)
    }

    fn icmp(&self, ty: Ty, p: u8, a: u64, b: u64) -> bool {
        let bits = self.bits(ty).unwrap_or(64);
        let (a, b) = (a & mask(bits), b & mask(bits));
        let (sa, sb) = (sext(bits, a), sext(bits, b));
        match p {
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
        }
    }

    // ---- resources ----------------------------------------------------

    fn handle(&mut self, key: ResKey) -> Val {
        let id = match self.handles.iter().position(|k| *k == key) {
            Some(i) => i,
            None => {
                self.handles.push(key);
                self.handles.len() - 1
            }
        };
        Val::A(vec![Val::S(id as u64)])
    }

    fn key_of(&self, h: &Val) -> ResKey {
        match h {
            Val::A(v) => self.handles[v[0].s() as usize],
            Val::S(_) => panic!("handle is not a handle"),
        }
    }

    fn read_dword(&self, key: ResKey, dword: u64) -> u32 {
        self.buffers
            .iter()
            .find(|b| b.key == key)
            .and_then(|b| b.data.get(dword as usize).copied())
            .unwrap_or(0)
    }

    fn write_dword(&mut self, key: ResKey, dword: u64, x: u32) {
        if let Some(b) = self.buffers.iter_mut().find(|b| b.key == key)
            && let Some(slot) = b.data.get_mut(dword as usize)
        {
            *slot = x;
        }
    }

    /// The scalar result type's element width of a `ResRet`/`CBufRet` struct.
    fn elem_bits(&self, ty: Ty) -> u32 {
        match self.def(ty) {
            TypeDef::Struct(_, f) => self.bits(f[0]).unwrap_or(32),
            _ => 32,
        }
    }

    // ---- dx.op ----------------------------------------------------------

    fn dx(&mut self, t: &Thread, name: &str, a: &[Val], at: &[Ty], ty: Ty) -> Result<Option<Val>, String> {
        let op = a[0].s() as u32;
        if !self.out.dx_ops.contains(&op) {
            self.out.dx_ops.push(op);
        }
        let s = |k: usize| a[k].s();
        let rk = self.fk(ty);
        let arg_fk = |me: &Self, k: usize| me.fk(at[k]);
        let arg_bits = |me: &Self, k: usize| me.bits(at[k]).unwrap_or(32);
        let approx = |me: &mut Self, f: fn(f64) -> f64| -> Result<Option<Val>, String> {
            let k = rk.ok_or("approximate op without a float result")?;
            let x = me.fin(k, s(1));
            me.out.approximate.push(op);
            if Self::is_nan(k, x) {
                return Ok(Some(Val::S(me.nan(k, &[x]))));
            }
            let r = Self::round_to(k, f(Self::to_f64(k, x)));
            let r = if Self::is_nan(k, r) { me.nan(k, &[x]) } else { me.fout(k, r) };
            Ok(Some(Val::S(r)))
        };
        let exact = |me: &Self, f: fn(f64) -> f64| -> Result<Option<Val>, String> {
            let k = rk.ok_or("float op without a float result")?;
            let x = me.fin(k, s(1));
            if Self::is_nan(k, x) {
                return Ok(Some(Val::S(me.nan(k, &[x]))));
            }
            Ok(Some(Val::S(me.fout(k, Self::round_to(k, f(Self::to_f64(k, x)))))))
        };
        let int_bits = self.bits(ty).unwrap_or(32);
        let r = match op {
            // Ids.
            93 => Some(Val::S(u64::from(self.lanes.group[s(1) as usize] * self.lanes.threads[s(1) as usize] + t.id[s(1) as usize]))),
            94 => Some(Val::S(u64::from(self.lanes.group[s(1) as usize]))),
            95 => Some(Val::S(u64::from(t.id[s(1) as usize]))),
            96 => Some(Val::S(u64::from(t.flat))),
            112 => Some(Val::S(u64::from(self.lanes.wave))),
            111 => Some(Val::S(u64::from(t.flat % self.lanes.wave))),
            // Handles.
            217 => {
                let Val::A(bind) = &a[1] else { return Err("ResBind not an aggregate".into()) };
                let (lo, space, class) = (bind[0].s() as u32, bind[2].s() as u32, bind[3].s() as u8);
                let _ = lo;
                Some(self.handle(ResKey::Binding { class, space, register: s(2) as u32 }))
            }
            57 => {
                // createHandle(class, rangeId, index, nonUniform): the range's space is in
                // metadata; the harness names such handles by class and index alone.
                Some(self.handle(ResKey::Binding { class: s(1) as u8, space: u32::MAX, register: s(3) as u32 }))
            }
            218 => Some(self.handle(ResKey::Heap(s(1) as u32))),
            216 => Some(a[1].clone()),
            // Memory.
            59 => {
                let key = self.key_of(&a[1]);
                let row = s(2);
                let bits = self.elem_bits(ty);
                if bits != 32 {
                    return Err(format!("cbufferLoadLegacy of {bits}-bit elements"));
                }
                Some(Val::A((0..4).map(|k| Val::S(u64::from(self.read_dword(key, row * 4 + k)))).collect()))
            }
            139 | 68 => {
                let key = self.key_of(&a[1]);
                let at = s(2);
                if op == 68 {
                    return Err("bufferLoad (typed) is not modelled".into());
                }
                let mask_ = s(4);
                let bits = self.elem_bits(ty);
                if bits != 32 || at % 4 != 0 {
                    return Err(format!("rawBufferLoad of {bits}-bit elements at {at}"));
                }
                let mut v: Vec<Val> = (0..4)
                    .map(|k| Val::S(if mask_ >> k & 1 != 0 { u64::from(self.read_dword(key, at / 4 + k)) } else { 0 }))
                    .collect();
                v.push(Val::S(1));
                Some(Val::A(v))
            }
            140 | 69 => {
                let key = self.key_of(&a[1]);
                if op == 69 {
                    return Err("bufferStore (typed) is not modelled".into());
                }
                let at = s(2);
                let mask_ = s(8);
                if arg_bits(self, 4) != 32 || at % 4 != 0 {
                    return Err(format!("rawBufferStore at {at}"));
                }
                for k in 0..4 {
                    if mask_ >> k & 1 != 0 {
                        let x = s(4 + k as usize) as u32;
                        self.write_dword(key, at / 4 + k, x);
                    }
                }
                None
            }
            80 => None,
            // Float unary.
            6 => {
                let k = rk.ok_or("fabs")?;
                Some(Val::S(self.fin(k, s(1)) & !Self::sign_bit(k)))
            }
            7 => {
                let k = rk.ok_or("saturate")?;
                let x = self.fin(k, s(1));
                let f = Self::to_f64(k, x);
                let one = Self::round_to(k, 1.0);
                Some(Val::S(if f.is_nan() { 0 } else if f <= 0.0 { if f == 0.0 && !self.host.saturate_zero_positive { x } else { 0 } } else if f >= 1.0 { one } else { x }))
            }
            8..=11 => {
                let k = arg_fk(self, 1).ok_or("float class op")?;
                let x = self.fin(k, s(1));
                let f = Self::to_f64(k, x);
                let r = match op {
                    8 => f.is_nan(),
                    9 => f.is_infinite(),
                    10 => f.is_finite(),
                    _ => f.is_normal(),
                };
                Some(Val::S(u64::from(r)))
            }
            12 => approx(self, f64::cos)?,
            13 => approx(self, f64::sin)?,
            14 => approx(self, f64::tan)?,
            15 => approx(self, f64::acos)?,
            16 => approx(self, f64::asin)?,
            17 => approx(self, f64::atan)?,
            18 => approx(self, f64::cosh)?,
            19 => approx(self, f64::sinh)?,
            20 => approx(self, f64::tanh)?,
            21 => approx(self, f64::exp2)?,
            23 => approx(self, f64::log2)?,
            24 => approx(self, f64::sqrt)?,
            25 => approx(self, |x| 1.0 / x.sqrt())?,
            22 => {
                // Frc: x - floor(x), one rounding (DXIL does not bound it more tightly; the
                // f64 difference is exact for f16 and f32 inputs).
                approx(self, |x| x - x.floor())?
            }
            26 => exact(self, f64::round_ties_even)?,
            27 => exact(self, f64::floor)?,
            28 => exact(self, f64::ceil)?,
            29 => exact(self, f64::trunc)?,
            // Integer unary.
            30 => Some(Val::S(((s(1) as u32).reverse_bits() >> (32 - int_bits.min(32))) as u64 & mask(int_bits))),
            31 => Some(Val::S(u64::from((s(1) & mask(arg_bits(self, 1))).count_ones()))),
            32 => {
                let w = arg_bits(self, 1);
                let x = s(1) & mask(w);
                Some(Val::S(if x == 0 { 0xFFFF_FFFF } else { u64::from(x.trailing_zeros()) }))
            }
            33 => {
                let w = arg_bits(self, 1);
                let x = s(1) & mask(w);
                Some(Val::S(if x == 0 { 0xFFFF_FFFF } else { u64::from(x.leading_zeros() - (64 - w)) }))
            }
            34 => {
                let w = arg_bits(self, 1);
                let x = s(1) & mask(w);
                let y = if sext(w, x) < 0 { !x & mask(w) } else { x };
                Some(Val::S(if y == 0 { 0xFFFF_FFFF } else { u64::from(y.leading_zeros() - (64 - w)) }))
            }
            // Binary.
            35 | 36 => {
                let k = rk.ok_or("fmax")?;
                Some(Val::S(self.fminmax(k, op == 35, s(1), s(2))))
            }
            37..=40 => {
                let (x, y) = (s(1) & mask(int_bits), s(2) & mask(int_bits));
                let (sx, sy) = (sext(int_bits, x), sext(int_bits, y));
                Some(Val::S(match op {
                    37 => if sx >= sy { x } else { y },
                    38 => if sx <= sy { x } else { y },
                    39 => x.max(y),
                    _ => x.min(y),
                }))
            }
            41 | 42 => {
                // IMul/UMul: { high 32 bits, low 32 bits } (DXIL.rst: "multiply of 32-bit
                // operands to produce the correct full 64-bit result"; element 0 is hi).
                let p = if op == 41 {
                    (i64::from(s(1) as u32 as i32) * i64::from(s(2) as u32 as i32)) as u64
                } else {
                    (s(1) & 0xFFFF_FFFF) * (s(2) & 0xFFFF_FFFF)
                };
                Some(Val::A(vec![Val::S(p >> 32), Val::S(p & 0xFFFF_FFFF)]))
            }
            43 => {
                let (x, y) = (s(1) & 0xFFFF_FFFF, s(2) & 0xFFFF_FFFF);
                if y == 0 {
                    // D3D: division by zero gives 0xFFFFFFFF for both.
                    Some(Val::A(vec![Val::S(0xFFFF_FFFF), Val::S(0xFFFF_FFFF)]))
                } else {
                    Some(Val::A(vec![Val::S(x / y), Val::S(x % y)]))
                }
            }
            44 | 45 => {
                let (x, y) = (s(1) & 0xFFFF_FFFF, s(2) & 0xFFFF_FFFF);
                if op == 44 {
                    let r = x + y;
                    Some(Val::A(vec![Val::S(r & 0xFFFF_FFFF), Val::S(r >> 32)]))
                } else {
                    Some(Val::A(vec![Val::S(x.wrapping_sub(y) & 0xFFFF_FFFF), Val::S(u64::from(x < y))]))
                }
            }
            // Tertiary.
            46 => {
                let k = rk.ok_or("fmad")?;
                Some(Val::S(self.fma(k, s(1), s(2), s(3), self.host.fmad_fused)))
            }
            47 => {
                let k = rk.ok_or("fma")?;
                Some(Val::S(self.fma(k, s(1), s(2), s(3), true)))
            }
            48 | 49 => Some(Val::S(s(1).wrapping_mul(s(2)).wrapping_add(s(3)) & mask(int_bits))),
            51 | 52 => {
                // Ibfe/Ubfe(width, offset, value), 32-bit: width and offset mod 32; a field
                // running past bit 31 takes the bits there are (DXIL follows D3D11).
                let (w, o, x) = ((s(1) & 31) as u32, (s(2) & 31) as u32, s(3) as u32);
                Some(Val::S(u64::from(if w == 0 {
                    0
                } else if w + o < 32 {
                    if op == 51 { (((x << (32 - w - o)) as i32) >> (32 - w)) as u32 } else { (x << (32 - w - o)) >> (32 - w) }
                } else if op == 51 {
                    ((x as i32) >> o) as u32
                } else {
                    x >> o
                })))
            }
            53 => {
                // Bfi(width, offset, value, replaced), 32-bit, D3D11 rules.
                let (w, o, x, y) = ((s(1) & 31) as u32, (s(2) & 31) as u32, s(3) as u32, s(4) as u32);
                let m = (((1u64 << w) - 1) << o) as u32;
                Some(Val::S(u64::from(((x << o) & m) | (y & !m))))
            }
            // Bit casts and conversions.
            124..=129 => Some(Val::S(s(1))),
            130 => {
                let x = self.fin(Fk::F, s(1));
                let f = f64::from(f32::from_bits(x as u32));
                Some(Val::S(if f.is_nan() {
                    match self.host.nan {
                        NanRule::Canonical => 0x7FFF,
                        NanRule::Propagate => f64_to_f16(f, false),
                    }
                } else {
                    f64_to_f16(f, self.host.f32_to_f16 == Rounding::TowardZero)
                }))
            }
            131 => {
                let h = self.fin(Fk::H, s(1));
                let r = if Self::is_nan(Fk::H, h) {
                    self.nan_convert(Fk::H, Fk::F, h)
                } else {
                    u64::from((f16_to_f64(h) as f32).to_bits())
                };
                Some(Val::S(self.fout(Fk::F, r)))
            }
            101 => Some(Val::S((s(2) << 32) | (s(1) & 0xFFFF_FFFF))),
            102 => Some(Val::A(vec![Val::S(s(1) & 0xFFFF_FFFF), Val::S(s(1) >> 32)])),
            _ => return Err(format!("dx.op {op} ({name}) is not modelled")),
        };
        Ok(r)
    }

}

/// Whether a `dx.op` reads other lanes (as `bitcode::lane_dependent`, kept here
/// so the executor builds against translators that predate it).
fn lane_dependent(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("dx.op.") else { return false };
    let class = rest.split('.').next().unwrap_or_default();
    matches!(class, "sample" | "sampleBias" | "sampleCmp" | "sampleCmpBias" | "calculateLOD" | "derivCoarseX" | "derivCoarseY" | "derivFineX" | "derivFineY")
        || (class.starts_with("wave") || class.starts_with("quad")) && !matches!(class, "waveGetLaneIndex" | "waveGetLaneCount")
}

/// Runs `t` to its end or to the next lane-dependent call.
fn step_thread(mach: &mut Machine, t: &mut Thread, limit: u64) -> Result<Stop, String> {
    let m = mach.m;
    loop {
        let b = t.b;
        let blk = &m.blocks[b];
        if t.k.is_none() {
            let mut phi_vals = Vec::new();
            for &p in &blk.phis {
                let Op::Phi(inc) = &m.insts[p as usize].op else { unreachable!() };
                let v = inc
                    .iter()
                    .find(|(_, pb)| *pb == t.from)
                    .map(|(v, _)| mach.get(t, *v))
                    .ok_or_else(|| format!("phi %{p} has no value from block {}", t.from))?;
                phi_vals.push((p, v));
            }
            for (p, v) in phi_vals {
                t.vals[p as usize] = Some(v);
            }
            t.k = Some(0);
        }
        while let Some(&i) = blk.body.get(t.k.unwrap_or(0)) {
            t.steps += 1;
            if t.steps > limit {
                return Err(format!("thread {} ran past {limit} instructions", t.flat));
            }
            let inst = &m.insts[i as usize];
            let ty = inst.ty;
            if let Op::Call(f, _) = &inst.op
                && lane_dependent(&m.funcs[*f as usize].name)
            {
                return Ok(Stop::Wave(i));
            }
            t.k = Some(t.k.unwrap_or(0) + 1);
            let v = match &inst.op {
                Op::Bin(op, a, c) => {
                    let (x, y) = (mach.get(t, *a).s(), mach.get(t, *c).s());
                    Some(Val::S(mach.bin(ty, *op, x, y)))
                }
                Op::Cast(op, a) => {
                    let from_t = m.type_of(*a);
                    let x = mach.get(t, *a).s();
                    Some(Val::S(mach.cast(*op, from_t, ty, x)))
                }
                Op::Cmp(p, a, c) => {
                    let at = m.type_of(*a);
                    let (x, y) = (mach.get(t, *a).s(), mach.get(t, *c).s());
                    let r = match mach.fk(at) {
                        Some(k) => mach.fcmp(k, *p, x, y),
                        None => mach.icmp(at, *p, x, y),
                    };
                    Some(Val::S(u64::from(r)))
                }
                Op::Select(c, x, y) => Some(if mach.get(t, *c).s() & 1 != 0 { mach.get(t, *x) } else { mach.get(t, *y) }),
                Op::Extract(a, n) => match mach.get(t, *a) {
                    Val::A(v) => Some(v[*n as usize].clone()),
                    Val::S(_) => return Err("extract of a scalar".into()),
                },
                Op::Call(f, args) => {
                    let name = m.funcs[*f as usize].name.clone();
                    if !name.starts_with("dx.op.") {
                        return Err(format!("call of {name}"));
                    }
                    let vals: Vec<Val> = args.iter().map(|&a| mach.get(t, a)).collect();
                    let tys: Vec<Ty> = args.iter().map(|&a| m.type_of(a)).collect();
                    mach.dx(t, &name, &vals, &tys, ty)?
                }
                Op::Phi(_) => unreachable!(),
                Op::Gep(_, p, idx) => {
                    let base = mach.get(t, *p).s();
                    let k = idx.last().map_or(0, |&x| mach.get(t, x).s());
                    Some(Val::S(base.wrapping_add(k & 0xffff_ffff)))
                }
                Op::Load(p) => {
                    let at = mach.get(t, *p).s();
                    Some(Val::S(mach.mem.get(&at).copied().unwrap_or(0)))
                }
                Op::Store(p, v) => {
                    let at = mach.get(t, *p).s();
                    let x = mach.get(t, *v).s();
                    mach.mem.insert(at, x);
                    None
                }
                Op::AtomicRmw(..) | Op::CmpXchg(..) => return Err("atomics are not modelled".into()),
            };
            if let Some(v) = v {
                t.vals[i as usize] = Some(v);
            }
        }
        t.from = b;
        t.k = None;
        match blk.term {
            Some(Term::Br(x)) => t.b = x,
            Some(Term::CondBr(c, x, y)) => t.b = if mach.get(t, c).s() & 1 != 0 { x } else { y },
            Some(Term::Ret) | None => {
                mach.out.steps += t.steps;
                t.done = true;
                return Ok(Stop::Ret);
            }
        }
    }
}

impl Machine<'_> {
    /// Runs lane-dependent call `i` for the threads of `group` (indices into `ts`,
    /// the wave's threads, by lane), every one of them stopped there: those are the
    /// operation's active lanes.
    fn wave_op(&mut self, ts: &mut [Thread], group: &[usize], i: u32) -> Result<(), String> {
        let m = self.m;
        let Op::Call(f, args) = &m.insts[i as usize].op else { unreachable!() };
        let name = m.funcs[*f as usize].name.clone();
        let ty = m.insts[i as usize].ty;
        let arg = |me: &Self, t: &Thread, k: usize| me.get(t, args[k]).s();
        let op = arg(self, &ts[group[0]], 0) as u32;
        if !self.out.dx_ops.contains(&op) {
            self.out.dx_ops.push(op);
        }
        let wave = self.lanes.wave as usize;
        let lane = |t: &Thread| t.flat as usize % wave;
        let bits = self.bits(ty).unwrap_or(32);
        let first = group.iter().copied().min_by_key(|&g| lane(&ts[g])).expect("a lane");
        let vals: Vec<u64> = if args.len() > 1 { group.iter().map(|&g| arg(self, &ts[g], 1)).collect() } else { Vec::new() };
        let by_lane = |l: usize| group.iter().position(|&g| lane(&ts[g]) == l);
        let mut results: Vec<Val> = Vec::with_capacity(group.len());
        for (gi, &g) in group.iter().enumerate() {
            let me = lane(&ts[g]);
            let r = match op {
                110 => Val::S(u64::from(g == first)),
                113 => Val::S(u64::from(vals.iter().any(|&v| v & 1 != 0))),
                114 => Val::S(u64::from(vals.iter().all(|&v| v & 1 != 0))),
                115 => Val::S(u64::from(vals.iter().all(|&v| v == vals[0]))),
                116 => {
                    let mut w = [0u64; 4];
                    for (k, &gg) in group.iter().enumerate() {
                        if vals[k] & 1 != 0 {
                            let l = lane(&ts[gg]);
                            w[l / 32] |= 1 << (l % 32);
                        }
                    }
                    Val::A(w.iter().map(|&x| Val::S(x)).collect())
                }
                117 | 122 => {
                    let at = arg(self, &ts[g], 2) as usize;
                    let src = if op == 122 { (me & !3) + (at & 3) } else { at % wave };
                    match by_lane(src) {
                        Some(k) => Val::S(vals[k]),
                        None => {
                            self.out.undefined.push(format!("{name}: lane {src} is not active (undefined); taken as 0"));
                            Val::S(0)
                        }
                    }
                }
                118 => Val::S(vals[group.iter().position(|&x| x == first).expect("first")]),
                123 => {
                    let dir = arg(self, &ts[g], 2);
                    let src = match dir {
                        0 => me ^ 1,
                        1 => me ^ 2,
                        _ => me ^ 3,
                    };
                    match by_lane(src) {
                        Some(k) => Val::S(vals[k]),
                        None => {
                            self.out.undefined.push(format!("{name}: lane {src} is not active (undefined); taken as 0"));
                            Val::S(0)
                        }
                    }
                }
                119 | 121 | 120 => {
                    if self.fk(ty).is_some() {
                        return Err(format!("{name}: float wave reductions are not modelled (their order is the host's)"));
                    }
                    let kind = arg(self, &ts[g], 2);
                    let signed = op != 120 && arg(self, &ts[g], 3) == 0;
                    let lanes_in: Vec<u64> = if op == 121 {
                        group.iter().enumerate().filter(|&(_, &gg)| lane(&ts[gg]) < me).map(|(k, _)| vals[k]).collect()
                    } else {
                        vals.clone()
                    };
                    let mk = mask(bits);
                    let fold = |init: u64, f: &dyn Fn(u64, u64) -> u64| lanes_in.iter().fold(init, |a, &x| f(a, x & mk)) & mk;
                    let s = |x: u64| sext(bits, x);
                    Val::S(match (op, kind) {
                        (120, 0) => fold(mk, &|a, x| a & x),
                        (120, 1) => fold(0, &|a, x| a | x),
                        (120, _) => fold(0, &|a, x| a ^ x),
                        (_, 0) => fold(0, &|a, x| a.wrapping_add(x)),
                        (_, 1) => fold(1, &|a, x| a.wrapping_mul(x)),
                        (_, 2) if signed => fold(mk >> 1, &|a, x| if s(x) < s(a) { x } else { a }),
                        (_, 2) => fold(mk, &|a, x| a.min(x)),
                        (_, _) if signed => fold(mk ^ (mk >> 1), &|a, x| if s(x) > s(a) { x } else { a }),
                        _ => fold(0, &|a, x| a.max(x)),
                    })
                }
                135 => Val::S(vals.iter().filter(|&&v| v & 1 != 0).count() as u64),
                136 => Val::S(group.iter().enumerate().filter(|&(k, &gg)| lane(&ts[gg]) < me && vals[k] & 1 != 0).count() as u64),
                _ => return Err(format!("wave op {op} ({name}) is not modelled")),
            };
            let _ = gi;
            results.push(r);
        }
        for (&g, r) in group.iter().zip(results) {
            ts[g].vals[i as usize] = Some(r);
            ts[g].k = Some(ts[g].k.unwrap_or(0) + 1);
        }
        Ok(())
    }
}

/// Runs every thread of `lanes`' group, in order of their flat index.
pub(crate) fn run(m: &Module, lanes: &Lanes, buffers: &mut [Buffer], host: &HostModel) -> Result<Outcome, String> {
    if m.globals.iter().any(|g| g.init.is_some()) {
        return Err("constant tables (initialised globals) are not modelled".into());
    }
    let mut mach = Machine { m, host: *host, lanes, buffers, handles: Vec::new(), mem: HashMap::new(), out: Outcome::default() };
    let [x, y, z] = lanes.threads;
    let n = x * y * z;
    let wave = lanes.wave.max(1);
    for base in (0..n).step_by(wave as usize) {
        let mut ts: Vec<Thread> = (base..n.min(base + wave))
            .map(|flat| Thread {
                vals: vec![None; m.insts.len()],
                id: [flat % x, flat / x % y, flat / (x * y)],
                flat,
                b: 0,
                from: usize::MAX,
                k: None,
                steps: 0,
                done: false,
            })
            .collect();
        let mut at: Vec<Option<u32>> = vec![None; ts.len()];
        loop {
            for (k, t) in ts.iter_mut().enumerate() {
                if !t.done && at[k].is_none() {
                    at[k] = match step_thread(&mut mach, t, 1 << 24)? {
                        Stop::Ret => None,
                        Stop::Wave(i) => Some(i),
                    };
                }
            }
            // The lanes stopped at the earliest such call (by block, then place) run it
            // together; the rest wait (structured code: a lane further on has left the
            // region the others are in).
            let order = |i: u32| {
                let b = m.blocks.iter().position(|blk| blk.body.contains(&i)).unwrap_or(usize::MAX);
                (b, i)
            };
            let Some(next) = at.iter().flatten().copied().min_by_key(|&i| order(i)) else { break };
            let group: Vec<usize> = (0..ts.len()).filter(|&k| at[k] == Some(next)).collect();
            mach.wave_op(&mut ts, &group, next)?;
            for &g in &group {
                at[g] = None;
            }
        }
    }
    mach.out.dx_ops.sort_unstable();
    Ok(mach.out)
}

pub(crate) fn dump(m: &Module) -> String {
    let mut out = String::new();
    for (b, blk) in m.blocks.iter().enumerate() {
        out += &format!("block {b}:\n");
        for &i in blk.phis.iter().chain(&blk.body) {
            let inst = &m.insts[i as usize];
            let extra = if let Op::Call(f, _) = &inst.op { m.funcs[*f as usize].name.clone() } else { String::new() };
            out += &format!("  %{i}: {:?} = {:?} {extra}\n", m.types[inst.ty.0 as usize], inst.op);
        }
        out += &format!("  {:?}\n", blk.term);
    }
    out
}
