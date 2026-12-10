//! Exact SPIR-V instruction sequences for the D3D12 (NVIDIA, fp32 FTZ) semantics that NVIDIA
//! Vulkan does not give for free (G5, DESIGN §5 "G5 result"), plus CPU reference models and a
//! tiny SPIR-V evaluator that the tests run the generated sequences on.
//!
//! Self-contained: no rspirv/naga, no crate dependencies. The emitter plugs in through [`Sink`].
//!
//! What G5 measured (RTX 5070 Ti, 621.24), and what this module assumes from it:
//! - fp32 arithmetic (fadd/fmul/mad/...) already flushes denormals on Vulkan, like D3D12.
//! - fmin/fmax/med3/min3/max3/abs/`x==0`/floor/frac/clamp keep denormal *inputs* on Vulkan;
//!   D3D12 flushes them. Moves, neg and select keep denormals on both.
//! - D3D12 legacy `f32tof16` rounds toward zero, clamps finite overflow to 65504.
//!
//! Generators here never rely on whether the driver flushes a compare or an `FAbs`: every
//! threshold test is written so both behaviours give the same answer (the tests run the
//! evaluator in both modes).

pub mod op {
    pub const EXT_INST: u16 = 12;
    pub const U_CONVERT: u16 = 113;
    pub const BITCAST: u16 = 124;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_MUL: u16 = 133;
    pub const IS_NAN: u16 = 156;
    pub const LOGICAL_OR: u16 = 166;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const U_GREATER_THAN: u16 = 172;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const U_LESS_THAN: u16 = 176;
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_UNORD_EQUAL: u16 = 181;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const F_UNORD_NOT_EQUAL: u16 = 183;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_UNORD_LESS_THAN: u16 = 185;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const F_UNORD_GREATER_THAN: u16 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const F_UNORD_LESS_THAN_EQUAL: u16 = 189;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_AND: u16 = 199;
}

/// GLSL.std.450 instruction numbers used here.
pub mod glsl {
    pub const F_ABS: u32 = 4;
    pub const U_MIN: u32 = 38;
    pub const N_MIN: u32 = 79;
    pub const N_MAX: u32 = 80;
}

pub const FLT_MIN_BITS: u32 = 0x0080_0000;
pub const SIGN: u32 = 0x8000_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tys {
    pub u32_: u32,
    pub f32_: u32,
    pub bool_: u32,
}

/// What the generators need from an emitter. `op` appends one result-bearing instruction to
/// the current block (`ty`, fresh id, then `operands`) and returns the id; `glsl` the same for
/// a GLSL.std.450 `OpExtInst`. Constants are module-level and may be deduplicated.
pub trait Sink {
    type E;
    fn op(&mut self, opcode: u16, ty: u32, operands: &[u32]) -> Result<u32, Self::E>;
    fn glsl(&mut self, ty: u32, inst: u32, args: &[u32]) -> Result<u32, Self::E>;
    fn no_contraction(&mut self, id: u32);
    fn u32c(&mut self, v: u32) -> u32;
    fn f32c(&mut self, bits: u32) -> u32;
    fn tys(&self) -> Tys;
}

/// Float compare, as DXIL `fcmp` predicates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Oeq,
    One,
    Olt,
    Ole,
    Ogt,
    Oge,
    Ueq,
    Une,
    Ult,
    Ule,
    Ugt,
    Uge,
}

impl Cmp {
    pub const ALL: [Cmp; 12] =
        [Cmp::Oeq, Cmp::One, Cmp::Olt, Cmp::Ole, Cmp::Ogt, Cmp::Oge, Cmp::Ueq, Cmp::Une, Cmp::Ult, Cmp::Ule, Cmp::Ugt, Cmp::Uge];

    pub fn opcode(self) -> u16 {
        match self {
            Cmp::Oeq => op::F_ORD_EQUAL,
            Cmp::One => op::F_ORD_NOT_EQUAL,
            Cmp::Olt => op::F_ORD_LESS_THAN,
            Cmp::Ole => op::F_ORD_LESS_THAN_EQUAL,
            Cmp::Ogt => op::F_ORD_GREATER_THAN,
            Cmp::Oge => op::F_ORD_GREATER_THAN_EQUAL,
            Cmp::Ueq => op::F_UNORD_EQUAL,
            Cmp::Une => op::F_UNORD_NOT_EQUAL,
            Cmp::Ult => op::F_UNORD_LESS_THAN,
            Cmp::Ule => op::F_UNORD_LESS_THAN_EQUAL,
            Cmp::Ugt => op::F_UNORD_GREATER_THAN,
            Cmp::Uge => op::F_UNORD_GREATER_THAN_EQUAL,
        }
    }

    fn from_opcode(o: u16) -> Option<Cmp> {
        Cmp::ALL.into_iter().find(|c| c.opcode() == o)
    }

    pub fn eval(self, a: f32, b: f32) -> bool {
        let un = a.is_nan() || b.is_nan();
        match self {
            Cmp::Oeq => a == b,
            Cmp::One => !un && a != b,
            Cmp::Olt => a < b,
            Cmp::Ole => a <= b,
            Cmp::Ogt => a > b,
            Cmp::Oge => a >= b,
            Cmp::Ueq => un || a == b,
            Cmp::Une => un || a != b,
            Cmp::Ult => un || a < b,
            Cmp::Ule => un || a <= b,
            Cmp::Ugt => un || a > b,
            Cmp::Uge => un || a >= b,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Generators
// ---------------------------------------------------------------------------------------------

/// D3D12 input flush, sign kept: `exp(x)==0 ? x & sign : x` in integer code. 4 SPIR-V ops
/// (+2 bitcasts). Use where the sign of a flushed zero can reach the result (fmin/fmax/med3/
/// min3/max3/clamp/floor/frac). Not for moves, neg or select (G5: D3D12 keeps denormals there).
pub fn ftz<S: Sink>(s: &mut S, x: u32) -> Result<u32, S::E> {
    let t = s.tys();
    let xb = s.op(op::BITCAST, t.u32_, &[x])?;
    let em = s.u32c(0x7F80_0000);
    let e = s.op(op::BITWISE_AND, t.u32_, &[xb, em])?;
    let z = s.u32c(0);
    let den = s.op(op::I_EQUAL, t.bool_, &[e, z])?;
    let sm = s.u32c(SIGN);
    let sg = s.op(op::BITWISE_AND, t.u32_, &[xb, sm])?;
    let r = s.op(op::SELECT, t.u32_, &[den, sg, xb])?;
    s.op(op::BITCAST, t.f32_, &[r])
}

/// The same flush with the zero/denormal test as one float compare (`|x| < FLT_MIN`, abs is a
/// free source modifier on NVIDIA). 3 SPIR-V ops + FAbs + 2 bitcasts.
pub fn ftz_cmp<S: Sink>(s: &mut S, x: u32) -> Result<u32, S::E> {
    let t = s.tys();
    let den = is_zero_ftz(s, x)?;
    let xb = s.op(op::BITCAST, t.u32_, &[x])?;
    let sm = s.u32c(SIGN);
    let sg = s.op(op::BITWISE_AND, t.u32_, &[xb, sm])?;
    let r = s.op(op::SELECT, t.u32_, &[den, sg, xb])?;
    s.op(op::BITCAST, t.f32_, &[r])
}

/// Flush to +0 regardless of sign: `|x| < FLT_MIN ? +0 : x`. 2 SPIR-V ops + FAbs. Exact only
/// for consumers that cannot see the sign of a zero: compares and `FAbs`.
pub fn ftz_unsigned<S: Sink>(s: &mut S, x: u32) -> Result<u32, S::E> {
    let t = s.tys();
    let den = is_zero_ftz(s, x)?;
    let z = s.f32c(0);
    s.op(op::SELECT, t.f32_, &[den, z, x])
}

/// D3D12 `x == 0` (x zero or denormal): `FOrdLessThan(FAbs x, FLT_MIN)`. Correct whether or not
/// the driver flushes FAbs or the compare (a flushed denormal is 0 < FLT_MIN too).
pub fn is_zero_ftz<S: Sink>(s: &mut S, x: u32) -> Result<u32, S::E> {
    let t = s.tys();
    let ax = s.glsl(t.f32_, glsl::F_ABS, &[x])?;
    let m = s.f32c(FLT_MIN_BITS);
    s.op(op::F_ORD_LESS_THAN, t.bool_, &[ax, m])
}

/// D3D12 `x <cc> 0.0` as one threshold compare, no flush.
pub fn fcmp_zero_ftz<S: Sink>(s: &mut S, cc: Cmp, x: u32) -> Result<u32, S::E> {
    let t = s.tys();
    let pos = s.f32c(FLT_MIN_BITS);
    let neg = s.f32c(FLT_MIN_BITS | SIGN);
    let (code, k, abs) = match cc {
        Cmp::Oeq => (op::F_ORD_LESS_THAN, pos, true),
        Cmp::Ueq => (op::F_UNORD_LESS_THAN, pos, true),
        Cmp::One => (op::F_ORD_GREATER_THAN_EQUAL, pos, true),
        Cmp::Une => (op::F_UNORD_GREATER_THAN_EQUAL, pos, true),
        Cmp::Olt => (op::F_ORD_LESS_THAN_EQUAL, neg, false),
        Cmp::Ult => (op::F_UNORD_LESS_THAN_EQUAL, neg, false),
        Cmp::Ole => (op::F_ORD_LESS_THAN, pos, false),
        Cmp::Ule => (op::F_UNORD_LESS_THAN, pos, false),
        Cmp::Ogt => (op::F_ORD_GREATER_THAN_EQUAL, pos, false),
        Cmp::Ugt => (op::F_UNORD_GREATER_THAN_EQUAL, pos, false),
        Cmp::Oge => (op::F_ORD_GREATER_THAN, neg, false),
        Cmp::Uge => (op::F_UNORD_GREATER_THAN, neg, false),
    };
    let v = if abs { s.glsl(t.f32_, glsl::F_ABS, &[x])? } else { x };
    s.op(code, t.bool_, &[v, k])
}

/// D3D12 `a <cc> b` for two variables: both sides flushed to +0 (compares can't see the sign).
pub fn fcmp_ftz<S: Sink>(s: &mut S, cc: Cmp, a: u32, b: u32) -> Result<u32, S::E> {
    let t = s.tys();
    let a = ftz_unsigned(s, a)?;
    let b = ftz_unsigned(s, b)?;
    s.op(cc.opcode(), t.bool_, &[a, b])
}

/// Which zero test the legacy-multiply guard uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Guard {
    /// `|a| < FLT_MIN || |b| < FLT_MIN`: only spec-defined ops (no NaN rule needed).
    TwoCompares,
    /// `NMin(|a|,|b|) < FLT_MIN`: relies on NMin returning the non-NaN operand.
    NMin,
}

/// Legacy multiply `(a==0 || b==0) ? +0 : a*b` with D3D12's flushing `==0`.
/// 6 SPIR-V ops (FAbs×2, 2 compares, or, FMul, select) for [`Guard::TwoCompares`]; the FMul is
/// decorated NoContraction.
pub fn legacy_mul<S: Sink>(s: &mut S, g: Guard, a: u32, b: u32) -> Result<u32, S::E> {
    let t = s.tys();
    let any = match g {
        Guard::TwoCompares => {
            let za = is_zero_ftz(s, a)?;
            let zb = is_zero_ftz(s, b)?;
            s.op(op::LOGICAL_OR, t.bool_, &[za, zb])?
        }
        Guard::NMin => {
            let aa = s.glsl(t.f32_, glsl::F_ABS, &[a])?;
            let ab = s.glsl(t.f32_, glsl::F_ABS, &[b])?;
            let m = s.glsl(t.f32_, glsl::N_MIN, &[aa, ab])?;
            let k = s.f32c(FLT_MIN_BITS);
            s.op(op::F_ORD_LESS_THAN, t.bool_, &[m, k])?
        }
    };
    let p = s.op(op::F_MUL, t.f32_, &[a, b])?;
    s.no_contraction(p);
    let z = s.f32c(0);
    s.op(op::SELECT, t.f32_, &[any, z, p])
}

/// Legacy mad: `legacy_mul(a, b) + c`, unfused (NoContraction).
pub fn legacy_mad<S: Sink>(s: &mut S, g: Guard, a: u32, b: u32, c: u32) -> Result<u32, S::E> {
    let t = s.tys();
    let m = legacy_mul(s, g, a, b)?;
    let r = s.op(op::F_ADD, t.f32_, &[m, c])?;
    s.no_contraction(r);
    Ok(r)
}

/// What the D3D12 legacy `f32tof16` does at the edges that G5 did not pin down for this module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F16Rules {
    /// NaN → `0x7fff | sign` (true) or always `0x7fff` (false).
    pub nan_keeps_sign: bool,
    /// ±inf → `±0x7bff` (true, clamped like finite overflow) or `±0x7c00` (false).
    pub inf_clamps: bool,
}

/// Measured on windy (G5 g5_f32tof16, 12,288 inputs, HOME-3069): every NaN → 0x7fff (sign
/// dropped), ±inf → ±0x7c00, finite overflow → ±0x7bff, f16 denormal results kept.
pub const F16_D3D12: F16Rules = F16Rules { nan_keeps_sign: false, inf_clamps: false };

/// f32 → f16 bits (in the low 16 bits of a u32), round toward zero, finite overflow → ±65504,
/// f16 denormals kept, values below the smallest f16 denormal → ±0. Integer code only.
/// 18 SPIR-V ops + bitcast with [`F16_D3D12`] (UMin counted).
pub fn f32_to_f16_rtz<S: Sink>(s: &mut S, r: F16Rules, x: u32) -> Result<u32, S::E> {
    let t = s.tys();
    let u = t.u32_;
    let xb = s.op(op::BITCAST, u, &[x])?;
    let k = |s: &mut S, v: u32| s.u32c(v);
    let km = k(s, 0x7FFF_FFFF);
    let a = s.op(op::BITWISE_AND, u, &[xb, km])?;
    // normal f16 (a >= 2^-14): truncating the mantissa is the shift; rebias the exponent.
    let k13 = k(s, 13);
    let n0 = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[a, k13])?;
    let kb = k(s, 112 << 10);
    let n = s.op(op::I_SUB, u, &[n0, kb])?;
    // f16 denormal: (1.m) >> (126 - e), shift clamped to 31 (a zero result below 2^-24).
    let k23 = k(s, 23);
    let e = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[a, k23])?;
    let k126 = k(s, 126);
    let sh = s.op(op::I_SUB, u, &[k126, e])?;
    let k31 = k(s, 31);
    let shc = s.glsl(u, glsl::U_MIN, &[sh, k31])?;
    let kmm = k(s, 0x7F_FFFF);
    let mm = s.op(op::BITWISE_AND, u, &[a, kmm])?;
    let kimp = k(s, 0x80_0000);
    let full = s.op(op::BITWISE_OR, u, &[mm, kimp])?;
    let d = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[full, shc])?;
    let kn = k(s, 0x3880_0000);
    let isn = s.op(op::U_GREATER_THAN_EQUAL, t.bool_, &[a, kn])?;
    let mag = s.op(op::SELECT, u, &[isn, n, d])?;
    // finite overflow (and inf/NaN, fixed below) → 0x7bff; n is monotonic in a.
    let kmax = k(s, 0x7BFF);
    let mut mag = s.glsl(u, glsl::U_MIN, &[mag, kmax])?;
    let kinf = k(s, 0x7F80_0000);
    if !r.inf_clamps {
        let isinf = s.op(op::I_EQUAL, t.bool_, &[a, kinf])?;
        let hinf = k(s, 0x7C00);
        mag = s.op(op::SELECT, u, &[isinf, hinf, mag])?;
    }
    let isnan = s.op(op::U_GREATER_THAN, t.bool_, &[a, kinf])?;
    let hnan = k(s, 0x7FFF);
    let k16 = k(s, 16);
    let s0 = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[xb, k16])?;
    let k8000 = k(s, 0x8000);
    let sign = s.op(op::BITWISE_AND, u, &[s0, k8000])?;
    if r.nan_keeps_sign {
        let mag = s.op(op::SELECT, u, &[isnan, hnan, mag])?;
        s.op(op::BITWISE_OR, u, &[sign, mag])
    } else {
        let w = s.op(op::BITWISE_OR, u, &[sign, mag])?;
        s.op(op::SELECT, u, &[isnan, hnan, w])
    }
}

// ---------------------------------------------------------------------------------------------
// CPU reference models (D3D12 on NVIDIA, as measured by HOME-3011 / G5)
// ---------------------------------------------------------------------------------------------

pub mod model {
    use super::*;

    pub fn ftz(x: u32) -> u32 {
        if x & 0x7F80_0000 == 0 { x & SIGN } else { x }
    }

    pub fn f(x: u32) -> f32 {
        f32::from_bits(x)
    }

    /// NVIDIA fp32 FTZ arithmetic: inputs flushed, IEEE round-to-nearest-even, and a result whose
    /// exact value is below FLT_MIN flushed to a signed zero (tininess before rounding: matches
    /// all 10,403 non-NaN G5 D3D12 fmul words, incl. the 4 that round up to FLT_MIN).
    /// A NaN result is canonical 0x7fffffff (host NaN propagation is order-dependent; the
    /// generated code and the model share this FMUL/FADD, so the choice cannot hide a diff).
    pub fn fmul(a: u32, b: u32) -> u32 {
        let (x, y) = (f(ftz(a)), f(ftz(b)));
        canon(x * y, f64::from(x) * f64::from(y))
    }

    pub fn fadd(a: u32, b: u32) -> u32 {
        let (x, y) = (f(ftz(a)), f(ftz(b)));
        canon(x + y, f64::from(x) + f64::from(y))
    }

    /// `exact` is the unrounded result (exact in f64 whenever it is near FLT_MIN).
    fn canon(r: f32, exact: f64) -> u32 {
        if r.is_nan() {
            0x7FFF_FFFF
        } else if exact.abs() < f64::from(f32::MIN_POSITIVE) {
            r.to_bits() & SIGN
        } else {
            r.to_bits()
        }
    }

    /// D3D12 `a <cc> b`: compare inputs flushed.
    pub fn fcmp(cc: Cmp, a: u32, b: u32) -> bool {
        cc.eval(f(ftz(a)), f(ftz(b)))
    }

    /// larp's legacy multiply on D3D12: `select(a==0 || b==0, +0, a*b)`.
    pub fn legacy_mul(a: u32, b: u32) -> u32 {
        if fcmp(Cmp::Oeq, a, 0) || fcmp(Cmp::Oeq, b, 0) { 0 } else { fmul(a, b) }
    }

    pub fn legacy_mad(a: u32, b: u32, c: u32) -> u32 {
        fadd(legacy_mul(a, b), c)
    }

    /// D3D12 legacy `f32tof16`: round toward zero, finite overflow → ±65504.
    pub fn f32_to_f16_rtz(r: F16Rules, x: u32) -> u32 {
        let sign = (x >> 16) & 0x8000;
        let a = x & 0x7FFF_FFFF;
        if a > 0x7F80_0000 {
            return if r.nan_keeps_sign { sign | 0x7FFF } else { 0x7FFF };
        }
        if a == 0x7F80_0000 {
            return sign | if r.inf_clamps { 0x7BFF } else { 0x7C00 };
        }
        let v = f64::from(f32::from_bits(a));
        if v >= 65504.0 {
            return sign | 0x7BFF;
        }
        // f16 value = k * 2^-24 for denormals, else (1 + m/1024) * 2^(e-15): search by truncation.
        let mag = if v < 2f64.powi(-14) {
            (v * 2f64.powi(24)).floor() as u32
        } else {
            let e = v.log2().floor() as i32;
            let e = if 2f64.powi(e) > v { e - 1 } else if 2f64.powi(e + 1) <= v { e + 1 } else { e };
            let m = ((v / 2f64.powi(e) - 1.0) * 1024.0).floor() as u32;
            (((e + 15) as u32) << 10) | m
        };
        sign | mag
    }
}

// ---------------------------------------------------------------------------------------------
// Mini evaluator: records what a generator emits, then runs it on concrete inputs.
// ---------------------------------------------------------------------------------------------

/// How the modelled Vulkan driver treats denormal inputs of the ops G5 found keep them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Driver {
    /// Compares and FAbs/NMin/NMax flush denormal inputs (false = G5's NVIDIA Vulkan).
    pub flushes_minmax_cmp: bool,
}

pub const NVIDIA_VK: Driver = Driver { flushes_minmax_cmp: false };

#[derive(Clone, Debug)]
pub struct Inst {
    pub opcode: u16,
    pub ty: u32,
    pub id: u32,
    pub operands: Vec<u32>,
}

#[derive(Default, Clone, Debug)]
pub struct Recorder {
    next: u32,
    pub consts: Vec<(u32, u32)>,
    pub code: Vec<Inst>,
    pub no_contraction: Vec<u32>,
    pub params: Vec<u32>,
}

pub const REC_TYS: Tys = Tys { u32_: 1, f32_: 2, bool_: 3 };
pub const REC_GLSL: u32 = 4;

impl Recorder {
    pub fn new() -> Self {
        Recorder { next: 16, ..Default::default() }
    }

    fn fresh(&mut self) -> u32 {
        self.next += 1;
        self.next
    }

    /// A function parameter (input value).
    pub fn param(&mut self) -> u32 {
        let id = self.fresh();
        self.params.push(id);
        id
    }

    /// Arithmetic/logic instruction count (bitcasts excluded: they are free).
    pub fn cost(&self) -> usize {
        self.code.iter().filter(|i| i.opcode != op::BITCAST).count()
    }

    pub fn compile(&self, out: u32) -> Program {
        Program { n: self.next as usize + 1, consts: self.consts.clone(), code: self.code.clone(), params: self.params.clone(), out }
    }
}

impl Sink for Recorder {
    type E = std::convert::Infallible;
    fn op(&mut self, opcode: u16, ty: u32, operands: &[u32]) -> Result<u32, Self::E> {
        let id = self.fresh();
        self.code.push(Inst { opcode, ty, id, operands: operands.to_vec() });
        Ok(id)
    }
    fn glsl(&mut self, ty: u32, inst: u32, args: &[u32]) -> Result<u32, Self::E> {
        let mut ops = vec![REC_GLSL, inst];
        ops.extend_from_slice(args);
        self.op(op::EXT_INST, ty, &ops)
    }
    fn no_contraction(&mut self, id: u32) {
        self.no_contraction.push(id);
    }
    fn u32c(&mut self, v: u32) -> u32 {
        if let Some(&(id, _)) = self.consts.iter().find(|c| c.1 == v) {
            return id;
        }
        let id = self.fresh();
        self.consts.push((id, v));
        id
    }
    fn f32c(&mut self, bits: u32) -> u32 {
        self.u32c(bits)
    }
    fn tys(&self) -> Tys {
        REC_TYS
    }
}

#[derive(Clone, Debug)]
pub struct Program {
    n: usize,
    consts: Vec<(u32, u32)>,
    code: Vec<Inst>,
    params: Vec<u32>,
    out: u32,
}

impl Program {
    /// Runs the program. Every value is 32 bits (bools 0/1). Panics on undefined behaviour the
    /// emitted code must never hit (shift ≥ 32, unknown opcode).
    pub fn run(&self, d: Driver, args: &[u32], vals: &mut Vec<u32>) -> u32 {
        vals.clear();
        vals.resize(self.n, 0);
        for &(id, v) in &self.consts {
            vals[id as usize] = v;
        }
        for (p, a) in self.params.iter().zip(args) {
            vals[*p as usize] = *a;
        }
        let fl = |x: u32| if d.flushes_minmax_cmp { model::ftz(x) } else { x };
        let f = f32::from_bits;
        for i in &self.code {
            let o = |k: usize| vals[i.operands[k] as usize];
            let r = match i.opcode {
                op::BITCAST => o(0),
                op::BITWISE_AND => o(0) & o(1),
                op::BITWISE_OR => o(0) | o(1),
                op::I_ADD => o(0).wrapping_add(o(1)),
                op::I_SUB => o(0).wrapping_sub(o(1)),
                op::SHIFT_RIGHT_LOGICAL => {
                    assert!(o(1) < 32, "shift by {} is undefined", o(1));
                    o(0) >> o(1)
                }
                op::SHIFT_LEFT_LOGICAL => {
                    assert!(o(1) < 32, "shift by {} is undefined", o(1));
                    o(0) << o(1)
                }
                op::I_EQUAL => (o(0) == o(1)) as u32,
                op::U_GREATER_THAN => (o(0) > o(1)) as u32,
                op::U_GREATER_THAN_EQUAL => (o(0) >= o(1)) as u32,
                op::U_LESS_THAN => (o(0) < o(1)) as u32,
                op::LOGICAL_OR => ((o(0) | o(1)) != 0) as u32,
                op::SELECT => {
                    if o(0) != 0 { o(1) } else { o(2) }
                }
                op::IS_NAN => f(o(0)).is_nan() as u32,
                op::F_MUL => model::fmul(o(0), o(1)),
                op::F_ADD => model::fadd(o(0), o(1)),
                op::EXT_INST => {
                    let a = |k: usize| vals[i.operands[2 + k] as usize];
                    match i.operands[1] {
                        glsl::F_ABS => fl(a(0)) & 0x7FFF_FFFF,
                        glsl::U_MIN => a(0).min(a(1)),
                        glsl::N_MIN | glsl::N_MAX => {
                            let (x, y) = (fl(a(0)), fl(a(1)));
                            let max = i.operands[1] == glsl::N_MAX;
                            if f(x).is_nan() {
                                y
                            } else if f(y).is_nan() {
                                x
                            } else if f(x) == f(y) {
                                // ±0 tie: -0 < +0
                                if (x & SIGN != 0) ^ max { x } else { y }
                            } else if (f(x) < f(y)) ^ max {
                                x
                            } else {
                                y
                            }
                        }
                        other => panic!("GLSL.std.450 {other} not modelled"),
                    }
                }
                code => match Cmp::from_opcode(code) {
                    Some(cc) => cc.eval(f(fl(o(0))), f(fl(o(1)))) as u32,
                    None => panic!("opcode {code} not modelled"),
                },
            };
            vals[i.id as usize] = r;
        }
        vals[self.out as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DRIVERS: [Driver; 2] = [NVIDIA_VK, Driver { flushes_minmax_cmp: true }];

    /// xorshift64*: deterministic samples.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
        }
    }

    /// Edge values: zeros, denormal edges, FLT_MIN neighbours, 1, max, inf, NaNs with payloads,
    /// f16 boundaries; both signs.
    fn specials() -> Vec<u32> {
        let mut v = vec![
            0, 1, 2, 0x3, 0x40_0000, 0x7F_FFFE, 0x7F_FFFF, 0x80_0000, 0x80_0001, 0x100_0000, 0x3F80_0000, 0x3F7F_FFFF,
            0x3F80_0001, 0x7F7F_FFFF, 0x7F80_0000, 0x7F80_0001, 0x7FC0_0000, 0x7FFF_FFFF, 0x7FA0_0000, 0x477F_E000,
            0x477F_DFFF, 0x477F_F000, 0x477F_FFFF, 0x4780_0000, 0x3880_0000, 0x387F_FFFF, 0x3380_0000, 0x337F_FFFF,
            0x3300_0000, 0x1F80_0000, 0x2000_0000, 0x5F80_0000, 0x6000_0000, 0x0080_0000 + 0x40_0000, 0x3400_0000,
        ];
        let n = v.len();
        for i in 0..n {
            v.push(v[i] | SIGN);
        }
        v
    }

    fn check_unary(name: &str, prog: &Program, d: Driver, want: impl Fn(u32) -> u32) {
        let mut vals = Vec::new();
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut test = |x: u32| {
            let got = prog.run(d, &[x], &mut vals);
            assert_eq!(got, want(x), "{name} {d:?} x={x:#010x}");
        };
        for x in specials() {
            test(x);
        }
        // every sign/exponent × 2^15 mantissas (top bits stepped, low bits all-zero/all-one/random)
        for se in 0..512u32 {
            for j in 0..(1u32 << 13) {
                let hi = (j << 10) & 0x7F_FFFF;
                for lo in [0, 0x3FF, rng.next() & 0x3FF, 1] {
                    test((se << 23) | hi | lo);
                }
            }
        }
        for _ in 0..1u32 << 22 {
            test(rng.next());
        }
    }

    fn check_binary(name: &str, prog: &Program, d: Driver, want: impl Fn(u32, u32) -> u32) {
        let mut vals = Vec::new();
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        let sp = specials();
        let pick = |rng: &mut Rng| {
            let r = rng.next();
            match r % 4 {
                0 => sp[(r >> 8) as usize % sp.len()],
                1 => rng.next() & 0x807F_FFFF, // denormals and zeros
                _ => rng.next(),
            }
        };
        for &a in &sp {
            for &b in &sp {
                let got = prog.run(d, &[a, b], &mut vals);
                assert_eq!(got, want(a, b), "{name} {d:?} a={a:#010x} b={b:#010x}");
            }
        }
        for _ in 0..1u32 << 24 {
            let (a, b) = (pick(&mut rng), pick(&mut rng));
            let got = prog.run(d, &[a, b], &mut vals);
            assert_eq!(got, want(a, b), "{name} {d:?} a={a:#010x} b={b:#010x}");
        }
    }

    fn unary(g: impl FnOnce(&mut Recorder, u32) -> u32) -> (Program, usize) {
        let mut r = Recorder::new();
        let x = r.param();
        let out = g(&mut r, x);
        (r.compile(out), r.cost())
    }

    fn binary(g: impl FnOnce(&mut Recorder, u32, u32) -> u32) -> (Program, usize, Recorder) {
        let mut r = Recorder::new();
        let (a, b) = (r.param(), r.param());
        let out = g(&mut r, a, b);
        (r.compile(out), r.cost(), r)
    }

    fn ok<T>(r: Result<T, std::convert::Infallible>) -> T {
        match r {
            Ok(v) => v,
            Err(e) => match e {},
        }
    }

    #[test]
    fn f16_model_spot() {
        let r = F16_D3D12;
        assert_eq!(model::f32_to_f16_rtz(r, 1.0f32.to_bits()), 0x3C00);
        assert_eq!(model::f32_to_f16_rtz(r, 65504.0f32.to_bits()), 0x7BFF);
        assert_eq!(model::f32_to_f16_rtz(r, 65519.99f32.to_bits()), 0x7BFF);
        assert_eq!(model::f32_to_f16_rtz(r, 1e9f32.to_bits()), 0x7BFF);
        assert_eq!(model::f32_to_f16_rtz(r, (-1e9f32).to_bits()), 0xFBFF);
        assert_eq!(model::f32_to_f16_rtz(r, f32::INFINITY.to_bits()), 0x7C00);
        assert_eq!(model::f32_to_f16_rtz(r, 0xFFC0_0000), 0x7FFF);
        assert_eq!(model::f32_to_f16_rtz(r, f32::NEG_INFINITY.to_bits()), 0xFC00);
        assert_eq!(model::f32_to_f16_rtz(F16Rules { nan_keeps_sign: true, inf_clamps: true }, 0xFFC0_0000), 0xFFFF);
        assert_eq!(model::f32_to_f16_rtz(r, 2f32.powi(-24).to_bits()), 0x0001);
        assert_eq!(model::f32_to_f16_rtz(r, (2f32.powi(-24) * 0.99).to_bits()), 0);
        assert_eq!(model::f32_to_f16_rtz(r, (-2f32.powi(-14)).to_bits()), 0x8400);
        assert_eq!(model::f32_to_f16_rtz(r, 0.1f32.to_bits()), 0x2E66); // RNE would be 0x2E66 too
        assert_eq!(model::f32_to_f16_rtz(r, 0.3f32.to_bits()), 0x34CC); // RNE: 0x34CD
        assert_eq!(model::f32_to_f16_rtz(r, 1.9999f32.to_bits()), 0x3FFF);
    }

    #[test]
    fn f16_rtz_matches_model() {
        for rules in [
            F16_D3D12,
            F16Rules { nan_keeps_sign: false, inf_clamps: false },
            F16Rules { nan_keeps_sign: false, inf_clamps: true },
            F16Rules { nan_keeps_sign: true, inf_clamps: true },
        ] {
            let (p, cost) = unary(|r, x| ok(f32_to_f16_rtz(r, rules, x)));
            eprintln!("f32_to_f16_rtz {rules:?}: {cost} ops");
            check_unary("f16", &p, NVIDIA_VK, |x| model::f32_to_f16_rtz(rules, x));
        }
    }

    #[test]
    fn ftz_forms_match_model() {
        for d in DRIVERS {
            let (p, c1) = unary(|r, x| ok(ftz(r, x)));
            check_unary("ftz", &p, d, model::ftz);
            let (p, c2) = unary(|r, x| ok(ftz_cmp(r, x)));
            check_unary("ftz_cmp", &p, d, model::ftz);
            eprintln!("ftz {c1} ops, ftz_cmp {c2} ops (FAbs counted; free on NVIDIA)");
        }
    }

    #[test]
    fn zero_compares_match_model() {
        for d in DRIVERS {
            let (p, _) = unary(|r, x| ok(is_zero_ftz(r, x)));
            check_unary("is_zero", &p, d, |x| model::fcmp(Cmp::Oeq, x, 0) as u32);
            for cc in Cmp::ALL {
                let (p, _) = unary(|r, x| ok(fcmp_zero_ftz(r, cc, x)));
                check_unary("fcmp0", &p, d, |x| model::fcmp(cc, x, 0) as u32);
                let (p, _) = unary(|r, x| ok(fcmp_zero_ftz(r, cc, x)));
                check_unary("fcmp0 -0", &p, d, |x| model::fcmp(cc, x, SIGN) as u32);
            }
        }
    }

    #[test]
    fn fcmp_matches_model() {
        for d in DRIVERS {
            for cc in Cmp::ALL {
                let (p, ..) = binary(|r, a, b| ok(fcmp_ftz(r, cc, a, b)));
                check_binary("fcmp", &p, d, |a, b| model::fcmp(cc, a, b) as u32);
            }
        }
    }

    #[test]
    fn legacy_mul_matches_model() {
        for d in DRIVERS {
            for g in [Guard::TwoCompares, Guard::NMin] {
                let (p, cost, rec) = binary(|r, a, b| ok(legacy_mul(r, g, a, b)));
                assert_eq!(rec.no_contraction.len(), 1);
                eprintln!("legacy_mul {g:?}: {cost} ops (2 FAbs counted; free on NVIDIA)");
                check_binary("legacy_mul", &p, d, model::legacy_mul);
            }
        }
    }

    #[test]
    fn legacy_mad_matches_model() {
        let mut r = Recorder::new();
        let (a, b, c) = (r.param(), r.param(), r.param());
        let out = ok(legacy_mad(&mut r, Guard::TwoCompares, a, b, c));
        assert_eq!(r.no_contraction.len(), 2);
        let p = r.compile(out);
        let mut vals = Vec::new();
        let mut rng = Rng(7);
        let sp = specials();
        for i in 0..1u32 << 22 {
            let pick = |rng: &mut Rng| if i % 2 == 0 { sp[rng.next() as usize % sp.len()] } else { rng.next() };
            let (x, y, z) = (pick(&mut rng), pick(&mut rng), pick(&mut rng));
            assert_eq!(p.run(NVIDIA_VK, &[x, y, z], &mut vals), model::legacy_mad(x, y, z), "{x:#x} {y:#x} {z:#x}");
        }
    }

    fn naive_guard(r: &mut Recorder, a: u32, b: u32) -> u32 {
        let t = r.tys();
        let z = r.f32c(0);
        let za = ok(r.op(op::F_ORD_EQUAL, t.bool_, &[a, z]));
        let zb = ok(r.op(op::F_ORD_EQUAL, t.bool_, &[b, z]));
        let any = ok(r.op(op::LOGICAL_OR, t.bool_, &[za, zb]));
        let m = ok(r.op(op::F_MUL, t.f32_, &[a, b]));
        ok(r.op(op::SELECT, t.f32_, &[any, z, m]))
    }

    /// Under the evaluator's NVIDIA_VK model (isolated compares keep denormals, as G5's feq0
    /// measured) the unflushed guard is not D3D12.
    #[test]
    fn unflushed_guard_differs() {
        let (p, ..) = binary(naive_guard);
        let mut vals = Vec::new();
        // NaN * denormal: D3D12 → +0 (denormal == 0), unflushed Vulkan compare → NaN.
        assert_eq!(model::legacy_mul(0x7FC0_0000, 1), 0);
        assert_ne!(p.run(NVIDIA_VK, &[0x7FC0_0000, 1], &mut vals), 0);
    }

    /// Checks the CPU models and generated code against D3D12 words measured on windy (G5,
    /// HOME-3069's out.zip + package inputs; synthetic data). Runs only when G5_DIR names a
    /// directory holding inputs/{f,h}.bin and out_d3d12/exact/*.out.
    #[test]
    fn measured_d3d12_g5() {
        let Ok(dir) = std::env::var("G5_DIR") else { return };
        let dir = std::path::Path::new(&dir);
        let words = |p: &str| -> Vec<u32> {
            std::fs::read(dir.join(p)).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let mut vals = Vec::new();
        let (h, f) = (words("inputs/h.bin"), words("inputs/f.bin"));
        let (p16, _) = unary(|r, x| ok(f32_to_f16_rtz(r, F16_D3D12, x)));
        let (pz, _) = unary(|r, x| ok(is_zero_ftz(r, x)));
        let mut n = [0usize; 4];
        for (t, &want) in words("out_d3d12/exact/g5_f32tof16.out").iter().enumerate() {
            let x = h[8 * t];
            assert_eq!(model::f32_to_f16_rtz(F16_D3D12, x) & 0xFFFF, want & 0xFFFF, "model f32tof16 x={x:#010x} (out {want:#x})");
            assert_eq!(p16.run(NVIDIA_VK, &[x], &mut vals), want & 0xFFFF, "gen f32tof16 x={x:#010x}");
            n[0] += 1;
        }
        for (t, &want) in words("out_d3d12/exact/g5_fmul.out").iter().enumerate() {
            let (a, b) = (f[8 * t], f[8 * t + 1]);
            let m = model::fmul(a, b);
            if f32::from_bits(want).is_nan() && f32::from_bits(m).is_nan() {
                continue;
            }
            if m != want {
                n[3] += 1;
                eprintln!("fmul model differs a={a:#010x} b={b:#010x} d3d12={want:#010x} model={m:#010x}");
            }
            n[1] += 1;
        }
        for (t, &want) in words("out_d3d12/exact/g5_feq0.out").iter().enumerate() {
            let x = f[8 * t];
            assert_eq!(pz.run(NVIDIA_VK, &[x], &mut vals) != 0, want != 0, "feq0 x={x:#010x} out={want:#x}");
            n[2] += 1;
        }
        // Vulkan words (dxil-spirv, no fp32 denorm mode). Isolated `x == 0` keeps denormals
        // (the evaluator's NVIDIA_VK model); larp's whole legacy-mul kernel already matched the
        // D3D12 model there, so the driver's behaviour depends on context: the exact guard is
        // the one form that is right either way.
        let (naive_eq, _) = unary(|r, x| {
            let (t, z) = (r.tys(), r.f32c(0));
            ok(r.op(op::F_ORD_EQUAL, t.bool_, &[x, z]))
        });
        for (t, &got) in words("out_vk/exact/g5_feq0.out").iter().enumerate() {
            let x = f[8 * t];
            assert_eq!(naive_eq.run(NVIDIA_VK, &[x], &mut vals) != 0, got != 0, "vk feq0 x={x:#010x}");
        }
        let (exact, ..) = binary(|r, a, b| ok(legacy_mul(r, Guard::TwoCompares, a, b)));
        let mut vk_n = 0;
        for (t, &got) in words("out_vk/exact/lmul_larp.o3.exact.out").iter().enumerate() {
            let (a, b) = (f[8 * t], f[8 * t + 1]);
            let e = exact.run(NVIDIA_VK, &[a, b], &mut vals);
            if !(f32::from_bits(e).is_nan() && f32::from_bits(got).is_nan()) {
                assert_eq!(e, got, "vk lmul_larp a={a:#010x} b={b:#010x}");
                vk_n += 1;
            }
        }
        eprintln!("measured: f32tof16 {} words, fmul {} (model diffs {}), feq0 {}", n[0], n[1], n[3], n[2]);
        eprintln!("measured: vk feq0 12288 words = evaluator; vk lmul_larp = exact guard on {vk_n} non-NaN words");
        assert!(n[3] == 0, "fmul model off on {} words", n[3]);
    }
}
