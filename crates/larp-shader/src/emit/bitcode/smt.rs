//! Translation validation of two modules with an SMT solver (larp-decomp's
//! `check`, layer B.3): whether a candidate module does what its reference
//! does for every input, not just for the inputs a run tries.
//!
//! Both modules' `main` become one SMT-LIB 2 query over bit vectors and
//! IEEE floats (QF_UFBVFP). The query asks for inputs on which the two
//! modules' effect traces differ; `unsat` is the proof.
//!
//! What a module computes, as encoded here:
//! - Every instruction is defined once (SSA); a block runs when one of its
//!   in-edges was taken; a phi is its incoming value of the edge taken.
//! - Integer arithmetic, compares, selects and casts as LLVM defines them;
//!   a shift by its width or more (poison in LLVM) is an uninterpreted
//!   function (UF) of its operands.
//! - f16/f32 `fadd`, `fsub`, `fmul`, compares, int<->float conversions in
//!   range, and the `dx.op`s DXIL defines to the bit (abs, saturate, the
//!   four roundings, min/max but for a +0/-0 pair, integer min/max/mad,
//!   bit counts and reversal) as IEEE 754 defines them with round to
//!   nearest even. A NaN result of float arithmetic is one value (DXIL
//!   leaves its payload to the driver); moves keep every bit.
//! - f32 denormals: [`Denorm`]; the module declares no `fp32-denorm-mode`,
//!   so DXIL's `any` lets the driver keep or flush them, and the checker
//!   proves both.
//! - Every other call without an effect (inputs, constant buffers, handles,
//!   resource reads, the float operations DXIL leaves to the driver: `sin`,
//!   `cos`, `exp`, `log`, `sqrt`, `rsqrt`, `fdiv`, `frem`, `FMad`) is a UF
//!   of its arguments: equal only when the same function gets equal
//!   arguments.
//! - Memory (resources and group-shared): this thread cannot know what other
//!   threads do, so every read, and every result an effect gives back (an
//!   atomic's old value), is a UF of its arguments and of how many effects
//!   this thread has made before it on the path taken. Sound because the
//!   traces are proven equal: up to the first effect where they would
//!   differ, both threads have done the same things, so the rest of the
//!   machine (other threads, their own earlier stores) answers both alike;
//!   and any difference is itself in the trace. A read moved across an
//!   effect is therefore not provable here (strict), whatever the aliasing.
//! - Wave and quad operations read other lanes: each is a UF of its own
//!   arguments, which is sound only because the checker requires the two
//!   modules to run the same wave operations, in the same order, in blocks
//!   every path runs, with arguments equal for every input (so every lane
//!   gives the same values to the others), and no discard.
//! - Calls with an effect (stores, outputs, barriers, discards) are the
//!   trace: the i-th effect one module makes on an input must be the i-th
//!   the other makes, with the same function and equal arguments, and both
//!   make as many.
//!
//! Anything else (loops, f64 arithmetic, more than [`MAX_TERMS`] instructions) is
//! [`Smt::Unsupported`]: no proof, never a pass.

use std::collections::HashMap;
use std::fmt::Write as _;

use super::opt::{Effect, effect};
use super::{Bin, Cast, Const, Module, Op, Term, TypeDef, V};

/// Instructions of both modules together above which no query is built.
pub const MAX_TERMS: usize = 400_000;

/// Spec axioms on driver-defined ops (T2b, HOME-3081), each off unless named in
/// `LARP_T2_AXIOMS` (comma list; `uf` names every one). With an axiom on, the UF standing
/// for the op is constrained as the cited spec line says, here and in the interpreter's
/// strict runs alike ([`super::interp`]), and T2's facts (`larp_decomp::facts`) may rely
/// on it. Names: `zpair`, `fmad`, `sqrt`, `rsq`, `exp`, `trig`, `frc`.
pub fn axiom(name: &str) -> bool {
    static A: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let on = A.get_or_init(|| {
        std::env::var("LARP_T2_AXIOMS").unwrap_or_default().split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect()
    });
    on.iter().any(|x| x == name || (x == "uf" && name != "zpair"))
}

/// How float arithmetic reads and writes f32 denormals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Denorm {
    Preserve,
    /// Inputs and results flushed; a result is flushed when it is a denormal
    /// after rounding.
    FlushToZero,
    /// Inputs flushed; a result is flushed when its exact value is below the
    /// least normal, before rounding (as RDNA2 does, HOME-2982): IEEE lets
    /// either detect tininess, and DXIL says nothing.
    FlushBeforeRounding,
}

/// Every f32 denormal behaviour the driver may pick; a proof must hold in each.
pub const DENORMS: [Denorm; 3] = [Denorm::Preserve, Denorm::FlushToZero, Denorm::FlushBeforeRounding];

/// The solver's answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Smt {
    /// `unsat`: the traces agree on every input.
    Equal,
    /// `sat`: an input on which they differ (the solver's model, abridged).
    Differ(String),
    /// The query is outside what this encoding covers.
    Unsupported(String),
    /// `unknown` or out of time.
    Unknown(String),
}

#[derive(Clone)]
enum Val {
    S(String, u32),
    A(Vec<Val>),
    /// An element of a constant table: the global and the index (32 bits).
    P(u32, String),
}

impl Val {
    fn s(&self) -> Result<(&str, u32), String> {
        match self {
            Val::S(t, w) => Ok((t, *w)),
            Val::A(_) => Err("aggregate used as a scalar".into()),
            Val::P(..) => Err("pointer used as a scalar".into()),
        }
    }
}

struct Event {
    guard: String,
    what: String,
    args: Vec<Val>,
}

struct LaneOp {
    what: String,
    args: Vec<Val>,
}

struct Enc<'a> {
    m: &'a Module,
    tag: &'static str,
    den: Denorm,
    out: &'a mut String,
    ufs: &'a mut HashMap<String, String>,
    fresh: &'a mut u32,
    /// Undefined values by use, shared by the two sides: each use in the
    /// candidate is its own free value; the reference's k-th use takes the
    /// candidate's k-th (a choice the reference allows), so a proof holds
    /// for every value the candidate's undefs take.
    undefs: &'a mut Vec<(u32, String)>,
    undef_at: usize,
    /// How many effects this thread has made so far on the path taken (a
    /// 32-bit term): what memory reads and effect results are functions of,
    /// besides their arguments (see the module notes on memory).
    count: String,
    /// Definitions by body, shared by the two sides: the same computation is
    /// one name, so equal code on both sides is equal on sight.
    memo: &'a mut HashMap<String, String>,
    vals: HashMap<u32, Val>,
    events: Vec<Event>,
    lanes: Vec<LaneOp>,
    edge: HashMap<(usize, usize), String>,
}

fn bv(x: u64, w: u32) -> String {
    format!("(_ bv{} {w})", if w == 64 { x } else { x & ((1u64 << w) - 1) })
}

fn fsort(w: u32) -> Result<(u32, u32), String> {
    match w {
        16 => Ok((5, 11)),
        32 => Ok((8, 24)),
        _ => Err(format!("f{w} arithmetic")),
    }
}

fn canon_nan(w: u32) -> u64 {
    if w == 16 { 0x7FFF } else { 0x7FFF_FFFF }
}

impl Enc<'_> {
    fn fresh(&mut self, sort: &str) -> String {
        *self.fresh += 1;
        let n = format!("k{}", self.fresh);
        let _ = writeln!(self.out, "(declare-const {n} {sort})");
        n
    }

    fn named(&mut self, prefix: &str, sort: &str, body: String) -> String {
        let key = format!("{sort}|{body}");
        if let Some(n) = self.memo.get(&key) {
            return n.clone();
        }
        *self.fresh += 1;
        let n = format!("{prefix}{}", self.fresh);
        let _ = writeln!(self.out, "(define-fun {n} () {sort} {body})");
        self.memo.insert(key, n.clone());
        n
    }

    fn def(&mut self, body: String, w: u32) -> String {
        self.named("d", &format!("(_ BitVec {w})"), body)
    }

    fn bdef(&mut self, body: String) -> String {
        self.named("b", "Bool", body)
    }

    /// A UF named for `what`, applied to `args`, giving `w` bits.
    fn uf(&mut self, what: &str, args: &[(String, u32)], w: u32) -> String {
        let mut key = format!("{what}|{w}");
        for (_, aw) in args {
            let _ = write!(key, "|{aw}");
        }
        let n = self.ufs.len();
        let name = self
            .ufs
            .entry(key)
            .or_insert_with(|| {
                let name = format!("uf{n}");
                let sorts: String = args.iter().map(|(_, aw)| format!(" (_ BitVec {aw})")).collect();
                let _ = writeln!(self.out, "(declare-fun {name} ({sorts}) (_ BitVec {w}))");
                name
            })
            .clone();
        if args.is_empty() {
            name
        } else {
            let a: String = args.iter().map(|(t, _)| format!(" {t}")).collect();
            format!("({name}{a})")
        }
    }

    fn width(&self, t: super::Ty) -> Result<u32, String> {
        match &self.m.types[t.0 as usize] {
            TypeDef::Int(b) => Ok(*b),
            TypeDef::Half => Ok(16),
            TypeDef::Float => Ok(32),
            TypeDef::Double => Ok(64),
            d => Err(format!("value of type {d:?}")),
        }
    }

    fn is_float(&self, t: super::Ty) -> bool {
        matches!(self.m.types[t.0 as usize], TypeDef::Half | TypeDef::Float | TypeDef::Double)
    }

    fn shape(&mut self, t: super::Ty, mk: &mut dyn FnMut(&mut Self, u32) -> String) -> Result<Val, String> {
        match self.m.types[t.0 as usize].clone() {
            TypeDef::Struct(_, f) => f.iter().map(|&ft| self.shape(ft, mk)).collect::<Result<_, _>>().map(Val::A),
            TypeDef::Array(n, e) => (0..n).map(|_| self.shape(e, mk)).collect::<Result<_, _>>().map(Val::A),
            TypeDef::Void => Ok(Val::A(Vec::new())),
            // a handle's pointer: an opaque value, equal only to itself
            TypeDef::Ptr(..) => Ok(Val::S(mk(self, 64), 64)),
            _ => {
                let w = self.width(t)?;
                Ok(Val::S(mk(self, w), w))
            }
        }
    }

    fn get(&mut self, v: V) -> Result<Val, String> {
        match v {
            V::Inst(i) => self.vals.get(&i).cloned().ok_or_else(|| format!("{} %{i} read before it is made", self.tag)),
            V::Const(c) => self.constant(c),
            V::Global(g) => Ok(Val::P(g, bv(0, 32))),
            V::Func(_) => Err("function value".into()),
        }
    }

    fn constant(&mut self, c: u32) -> Result<Val, String> {
        let (t, k) = self.m.consts[c as usize].clone();
        match k {
            Const::Int(x) => {
                let w = self.width(t)?;
                Ok(Val::S(bv(x as u64, w), w))
            }
            Const::Half(h) => Ok(Val::S(bv(u64::from(h), 16), 16)),
            Const::Float(f) => Ok(Val::S(bv(u64::from(f), 32), 32)),
            Const::Undef => self.shape(t, &mut |e, w| {
                let k = e.undef_at;
                e.undef_at += 1;
                match e.undefs.get(k) {
                    Some((uw, name)) if *uw == w => name.clone(),
                    Some(_) => e.fresh(&format!("(_ BitVec {w})")),
                    None => {
                        let name = e.fresh(&format!("(_ BitVec {w})"));
                        e.undefs.push((w, name.clone()));
                        name
                    }
                }
            }),
            Const::Aggregate(xs) => xs.iter().map(|&x| self.constant(x)).collect::<Result<_, _>>().map(Val::A),
        }
    }

    fn flat(&self, v: &Val, out: &mut Vec<(String, u32)>) {
        match v {
            Val::S(t, w) => out.push((t.clone(), *w)),
            Val::A(xs) => xs.iter().for_each(|x| self.flat(x, out)),
            Val::P(g, i) => {
                out.push((bv(u64::from(*g), 32), 32));
                out.push((i.clone(), 32));
            }
        }
    }

    /// The float `x` (bits) as the denormal mode reads it.
    fn den_bits(&self, x: &str, w: u32) -> String {
        if w == 32 && self.den != Denorm::Preserve {
            format!("(ite (= ((_ extract 30 23) {x}) #x00) (concat ((_ extract 31 31) {x}) (_ bv0 31)) {x})")
        } else {
            x.to_string()
        }
    }

    fn fp(&self, x: &str, w: u32) -> Result<String, String> {
        let (e, s) = fsort(w)?;
        Ok(format!("((_ to_fp {e} {s}) {})", self.den_bits(x, w)))
    }

    /// The bits of float `r` (an FP term): NaN as one value, then the denormal mode.
    fn bits_of(&mut self, r: String, w: u32) -> Result<String, String> {
        let (e, s) = fsort(w)?;
        let rn = self.def_fp(r.clone(), e, s);
        // z3's `fp.to_ieee_bv`: one function of the value, so equal terms on the
        // two sides stay syntactically equal; NaN is replaced just below
        let b = format!("(fp.to_ieee_bv {rn})");
        let raw = format!("(ite (fp.isNaN {rn}) {} {b})", bv(canon_nan(w), w));
        let rounded = ["(fp.add RNE ", "(fp.sub RNE ", "(fp.mul RNE ", "(fp.fma RNE "];
        if w == 32 && self.den == Denorm::FlushBeforeRounding && rounded.iter().any(|p| r.starts_with(p)) {
            let rtz = self.def_fp(r.replacen(" RNE ", " RTZ ", 1), e, s);
            let tiny = format!("(fp.lt (fp.abs {rtz}) ((_ to_fp 8 24) #x00800000))");
            let zero = format!("(concat ((_ extract 31 31) {b}) (_ bv0 31))");
            let flushed = format!("(ite {tiny} {zero} {raw})");
            return Ok(self.def(self.den_bits(&flushed, w), w));
        }
        Ok(self.def(self.den_bits(&raw, w), w))
    }

    fn def_fp(&mut self, body: String, e: u32, s: u32) -> String {
        self.named("f", &format!("(_ FloatingPoint {e} {s})"), body)
    }

    fn bin(&mut self, ty: super::Ty, op: Bin, a: &str, b: &str, w: u32) -> Result<String, String> {
        if !self.is_float(ty) {
            let shift = |o: &str| format!("({o} {a} {b})");
            let guarded = |e: &mut Self, o: &str| -> String {
                let poison = e.uf(&format!("poison{op:?}"), &[(a.to_string(), w), (b.to_string(), w)], w);
                format!("(ite (bvult {b} {}) {} {poison})", bv(u64::from(w), w), shift(o))
            };
            return Ok(match op {
                Bin::Add => shift("bvadd"),
                Bin::Sub => shift("bvsub"),
                Bin::Mul => shift("bvmul"),
                Bin::And => shift("bvand"),
                Bin::Or => shift("bvor"),
                Bin::Xor => shift("bvxor"),
                Bin::Shl => guarded(self, "bvshl"),
                Bin::LShr => guarded(self, "bvlshr"),
                Bin::AShr => guarded(self, "bvashr"),
                Bin::UDiv | Bin::SDiv | Bin::URem => {
                    let o = match op {
                        Bin::UDiv => "bvudiv",
                        Bin::SDiv => "bvsdiv",
                        _ => "bvurem",
                    };
                    let undefined = self.uf(&format!("div0{op:?}"), &[(a.to_string(), w), (b.to_string(), w)], w);
                    let mut bad = format!("(= {b} {})", bv(0, w));
                    if op == Bin::SDiv {
                        let min = bv(1u64 << (w - 1), w);
                        bad = format!("(or {bad} (and (= {a} {min}) (= {b} {})))", bv(u64::MAX, w));
                    }
                    format!("(ite {bad} {undefined} ({o} {a} {b}))")
                }
            });
        }
        match op {
            Bin::Add | Bin::Sub | Bin::Mul => {
                let o = match op {
                    Bin::Add => "fp.add",
                    Bin::Sub => "fp.sub",
                    _ => "fp.mul",
                };
                let r = format!("({o} RNE {} {})", self.fp(a, w)?, self.fp(b, w)?);
                self.bits_of(r, w)
            }
            _ => Ok(self.uf(&format!("fdrv{op:?}"), &[(a.to_string(), w), (b.to_string(), w)], w)),
        }
    }

    fn cmp(&mut self, p: u8, a: &str, b: &str, w: u32, float: bool) -> Result<String, String> {
        if !float {
            let o = match p {
                32 => "=",
                34 => "bvugt",
                35 => "bvuge",
                36 => "bvult",
                37 => "bvule",
                38 => "bvsgt",
                39 => "bvsge",
                40 => "bvslt",
                41 => "bvsle",
                33 => return Ok(format!("(not (= {a} {b}))")),
                _ => return Err(format!("int predicate {p}")),
            };
            return Ok(format!("({o} {a} {b})"));
        }
        let (x, y) = (self.fp(a, w)?, self.fp(b, w)?);
        let uno = format!("(or (fp.isNaN {x}) (fp.isNaN {y}))");
        let lt = format!("(fp.lt {x} {y})");
        let gt = format!("(fp.gt {x} {y})");
        let eq = format!("(fp.eq {x} {y})");
        let base = match p & 7 {
            0 => "false".to_string(),
            1 => eq,
            2 => gt,
            3 => format!("(or {gt} {eq})"),
            4 => lt,
            5 => format!("(or {lt} {eq})"),
            6 => format!("(or {lt} {gt})"),
            _ => "true".to_string(),
        };
        Ok(match p {
            0 => "false".into(),
            15 => "true".into(),
            7 => format!("(not {uno})"),
            8 => uno,
            1..=6 => format!("(and (not {uno}) {base})"),
            9..=14 => format!("(or {uno} {base})"),
            _ => return Err(format!("float predicate {p}")),
        })
    }

    fn cast(&mut self, op: Cast, from: super::Ty, to: super::Ty, a: &str) -> Result<String, String> {
        let fw = self.width(from)?;
        let tw = self.width(to)?;
        Ok(match op {
            Cast::Trunc => format!("((_ extract {} 0) {a})", tw - 1),
            Cast::ZExt => format!("((_ zero_extend {}) {a})", tw - fw),
            Cast::SExt => format!("((_ sign_extend {}) {a})", tw - fw),
            Cast::Bitcast => a.to_string(),
            Cast::UiToFp | Cast::SiToFp => {
                let (e, s) = fsort(tw)?;
                let o = if op == Cast::UiToFp { "to_fp_unsigned" } else { "to_fp" };
                let r = format!("((_ {o} {e} {s}) RNE {a})");
                self.bits_of(r, tw)?
            }
            Cast::FpToUi | Cast::FpToSi => {
                let x = self.fp(a, fw)?;
                let (e, s) = fsort(fw)?;
                let t = self.def_fp(format!("(fp.roundToIntegral RTZ {x})"), e, s);
                let lit = |v: f64| format!("((_ to_fp {e} {s}) RNE {v:.1})");
                let (lo, hi) = if op == Cast::FpToUi {
                    (0.0, 2f64.powi(tw as i32))
                } else {
                    (-(2f64.powi(tw as i32 - 1)), 2f64.powi(tw as i32 - 1))
                };
                let inr = format!("(and (not (fp.isNaN {t})) (fp.leq {} {t}) (fp.lt {t} {}))", lit(lo), lit(hi));
                let o = if op == Cast::FpToUi { "fp.to_ubv" } else { "fp.to_sbv" };
                let free = self.uf(&format!("fptoi{op:?}"), &[(a.to_string(), fw)], tw);
                format!("(ite {inr} ((_ {o} {tw}) RTZ {t}) {free})")
            }
            Cast::FpExt if fw == 16 && tw == 32 => {
                let nan = format!("(and (= ((_ extract 14 10) {a}) #b11111) (not (= ((_ extract 9 0) {a}) (_ bv0 10))))");
                let pay = format!(
                    "(concat ((_ extract 15 15) {a}) #b111111111 ((_ extract 9 0) {a}) (_ bv0 13))"
                );
                let r = format!("((_ to_fp 8 24) RNE {})", self.fp(a, 16)?);
                let plain = self.bits_of(r, 32)?;
                format!("(ite {nan} {pay} {plain})")
            }
            Cast::FpTrunc if fw == 32 && tw == 16 => {
                let r = format!("((_ to_fp 5 11) RNE {})", self.fp(a, 32)?);
                self.bits_of(r, 16)?
            }
            _ => return Err(format!("cast {op:?} f{fw}->f{tw}")),
        })
    }

    /// The spec axiom ([`axiom`]) constraining `u`, the UF result of driver-defined
    /// f32 `dx.op` `short` with arguments `a` (opcode first), if one is on.
    fn axiom_on(&mut self, short: &str, a: &[(String, u32)], u: &str) -> Result<Option<String>, String> {
        let Some(op) = a.first().and_then(|(o, _)| o.strip_prefix("(_ bv")).and_then(|r| r.split(' ').next()).and_then(|n| n.parse::<u64>().ok())
        else {
            return Ok(None);
        };
        let arg = |k: usize| a.get(k).map(|v| v.0.clone()).ok_or("missing operand".to_string());
        let x = |e: &Self| -> Result<String, String> { e.fp(&arg(1)?, 32) };
        let uf = format!("((_ to_fp 8 24) {u})");
        let sign_clear = format!("(= ((_ extract 31 31) {u}) #b0)");
        let not_nan = format!("(not (fp.isNaN {uf}))");
        Ok(match (short, op) {
            // D3D11.3 22.10.21 sqrt: "+0 → +0, +denorm → +0, +F → +F, +inf → +inf"
            ("unary.f32", 24) if axiom("sqrt") => {
                let x = x(self)?;
                Some(format!("(=> (and (not (fp.isNaN {x})) (not (fp.isNegative {x}))) (and {sign_clear} {not_nan}))"))
            }
            // D3D11.3 22.10.19 rsq: "+0 → +inf, +denorm → +inf, +F → +F, +inf → +0"
            ("unary.f32", 25) if axiom("rsq") => {
                let x = x(self)?;
                Some(format!("(=> (and (not (fp.isNaN {x})) (not (fp.isNegative {x}))) (and {sign_clear} {not_nan}))"))
            }
            // D3D11.3 22.10.6 exp: "-inf → 0, -F → +F, ±denorm/±0 → 1, +F → +F, +inf → +inf"
            ("unary.f32", 21) if axiom("exp") => {
                let x = x(self)?;
                Some(format!("(=> (not (fp.isNaN {x})) (and {sign_clear} {not_nan}))"))
            }
            // D3D11.3 22.10.20 sincos: "-F → [-1 to +1], ±denorm/±0 → ±0 (sin) / +1 (cos), +F → [-1 to +1]"
            ("unary.f32", 12 | 13) if axiom("trig") => {
                let x = x(self)?;
                let one = "((_ to_fp 8 24) #x3f800000)";
                Some(format!("(=> (not (or (fp.isNaN {x}) (fp.isInfinite {x}))) (and {not_nan} (fp.leq (fp.abs {uf}) {one})))"))
            }
            // D3D11.3 22.10.7 frc: "-F → [+0 to 1), ±denorm/±0 → +0, +F → [+0 to 1)"; [+0, 1]
            // here: f32 x − round_ni(x) for a tiny negative x rounds to 1.0
            ("unary.f32", 22) if axiom("frc") => {
                let x = x(self)?;
                let one = "((_ to_fp 8 24) #x3f800000)";
                Some(format!("(=> (not (or (fp.isNaN {x}) (fp.isInfinite {x}))) (and {sign_clear} {not_nan} (fp.leq {uf} {one})))"))
            }
            // DXIL.rst FMad: "This operation is not fused for \"precise\" operations.
            // FMad(a,b,c) = a * b + c" (larp sets no fast-math flags: fused or not)
            ("tertiary.f32", 46) if axiom("fmad") => {
                let (p, q, r) = (self.fp(&arg(1)?, 32)?, self.fp(&arg(2)?, 32)?, self.fp(&arg(3)?, 32)?);
                let fused = self.bits_of(format!("(fp.fma RNE {p} {q} {r})"), 32)?;
                let m = self.bits_of(format!("(fp.mul RNE {p} {q})"), 32)?;
                let mf = self.fp(&m, 32)?;
                let unfused = self.bits_of(format!("(fp.add RNE {mf} {r})"), 32)?;
                Some(format!("(or (= {u} {fused}) (= {u} {unfused}))"))
            }
            _ => None,
        })
    }

    /// A `dx.op` DXIL defines to the bit, or `None`.
    fn arithmetic(&mut self, short: &str, a: &[(String, u32)], w: u32) -> Result<Option<String>, String> {
        let Some((op, _)) = a.first() else { return Ok(None) };
        let Some(op) = op.strip_prefix("(_ bv").and_then(|r| r.split(' ').next()).and_then(|n| n.parse::<u64>().ok())
        else {
            return Ok(None);
        };
        let x = |k: usize| a.get(k).map(|v| v.0.clone()).ok_or("missing operand".to_string());
        let class = short.split('.').next().unwrap_or("");
        let suffix = short.rsplit('.').next().unwrap_or("");
        Ok(Some(match (class, suffix, op) {
            ("binary", "i32", 37) => format!("(ite (bvsge {0} {1}) {0} {1})", x(1)?, x(2)?),
            ("binary", "i32", 38) => format!("(ite (bvsle {0} {1}) {0} {1})", x(1)?, x(2)?),
            ("binary", "i32", 39) => format!("(ite (bvuge {0} {1}) {0} {1})", x(1)?, x(2)?),
            ("binary", "i32", 40) => format!("(ite (bvule {0} {1}) {0} {1})", x(1)?, x(2)?),
            ("tertiary", "i32", 48 | 49) => format!("(bvadd (bvmul {} {}) {})", x(1)?, x(2)?, x(3)?),
            ("unaryBits", _, 31) if w == 32 && a.get(1).is_some_and(|v| v.1 == 32) => {
                let v = x(1)?;
                let terms: Vec<String> =
                    (0..32).map(|i| format!("((_ zero_extend 31) ((_ extract {i} {i}) {v}))")).collect();
                format!("(bvadd {})", terms.join(" "))
            }
            ("unary", "i32", 30) => {
                let v = x(1)?;
                let bits: Vec<String> = (0..32).map(|i| format!("((_ extract {i} {i}) {v})")).collect();
                format!("(concat {})", bits.join(" "))
            }
            ("unary", "f32" | "f16", 6) => {
                let v = self.den_bits(&x(1)?, w);
                let abs = format!("(bvand {v} {})", bv(if w == 16 { 0x7FFF } else { 0x7FFF_FFFF }, w));
                self.den_bits(&abs, w)
            }
            ("unary", "f32" | "f16", 7) => {
                let (e, s) = fsort(w)?;
                let f = self.fp(&x(1)?, w)?;
                let zero = format!("(_ +zero {e} {s})");
                let one = format!("((_ to_fp {e} {s}) RNE 1.0)");
                let r = format!(
                    "(ite (or (fp.isNaN {f}) (fp.leq {f} {zero})) {zero} (ite (fp.geq {f} {one}) {one} {f}))"
                );
                self.bits_of(r, w)?
            }
            ("unary", "f32" | "f16", 26..=29) => {
                let mode = ["RNE", "RTN", "RTP", "RTZ"][(op - 26) as usize];
                let r = format!("(fp.roundToIntegral {mode} {})", self.fp(&x(1)?, w)?);
                self.bits_of(r, w)?
            }
            ("binary", "f32" | "f16", 35 | 36) => {
                let (p, q) = (self.fp(&x(1)?, w)?, self.fp(&x(2)?, w)?);
                let o = if op == 35 { "fp.max" } else { "fp.min" };
                let pair = format!("(and (fp.isZero {p}) (fp.isZero {q}) (not (= (fp.isNegative {p}) (fp.isNegative {q}))))");
                let free = self.uf(&format!("dx.{short}.{op}.zeros"), &a[1..3], w);
                if axiom("zpair") {
                    // DXIL.rst FMax/FMin: "F | a or b" (denorms "flushed (sign preserved)
                    // before comparison, however the result written to dest may or may not
                    // be denorm flushed"): one of the two operands, as read or flushed.
                    let (x1, x2) = (x(1)?, x(2)?);
                    let (f1, f2) = (self.den_bits(&x1, w), self.den_bits(&x2, w));
                    let _ = writeln!(self.out, "(assert (or (= {free} {x1}) (= {free} {x2}) (= {free} {f1}) (= {free} {f2})))");
                }
                let r = self.bits_of(format!("({o} {p} {q})"), w)?;
                format!("(ite {pair} {free} {r})")
            }
            _ => return Ok(None),
        }))
    }

    fn call(&mut self, i: u32, f: u32, args: &[V], ty: super::Ty, block_always: bool) -> Result<Val, String> {
        let func = &self.m.funcs[f as usize];
        let name = func.name.clone();
        let short = name.strip_prefix("dx.op.").unwrap_or(&name).to_string();
        let mut a = Vec::new();
        for &x in args {
            let v = self.get(x)?;
            self.flat(&v, &mut a);
        }
        let class = if short == "waveGetLaneIndex" || short == "waveGetLaneCount" {
            Effect::Pure
        } else {
            effect(func)
        };
        // Implicit derivatives (samples with a computed LOD, calculateLOD,
        // derivatives) read the quad's other lanes: like wave operations they
        // must run where every path runs, in the reference's order, with
        // arguments equal for every input (HOME-3121).
        if class != Effect::Lanes && quad_dependent(self.m, f, args) {
            if !block_always {
                return Err(format!("{} quad-dependent {short} in a block not every path runs", self.tag));
            }
            self.lanes.push(LaneOp { what: name.clone(), args: a.iter().map(|(t, w)| Val::S(t.clone(), *w)).collect() });
        }
        // what another lane gives is not a function of this lane's arguments:
        // each cross-lane op is its own function, named by its place in the
        // (matched) sequence (HOME-3120)
        let mut a = a;
        if class == Effect::Lanes || quad_dependent(self.m, f, args) {
            a.push((bv(self.lanes.len() as u64 + u64::from(class == Effect::Lanes), 32), 32));
        }
        match class {
            Effect::Pure | Effect::Reads => {
                if let Some(w) = self.width(ty).ok()
                    && let Some(r) = self.arithmetic(&short, &a, w)?
                {
                    return Ok(Val::S(self.def(r, w), w));
                }
                let mut a = a;
                if class == Effect::Reads {
                    a.push((self.count.clone(), 32));
                }
                let mut k = 0;
                let v = self.shape(ty, &mut |e, w| {
                    k += 1;
                    let r = e.uf(&format!("{name}#{k}"), &a, w);
                    e.def(r, w)
                })?;
                if class == Effect::Pure
                    && let Val::S(u, 32) = &v
                    && let Some(ax) = self.axiom_on(&short, &a, u)?
                {
                    let _ = writeln!(self.out, "(assert {ax})");
                }
                Ok(v)
            }
            Effect::Lanes => {
                if !block_always {
                    return Err(format!("{} wave operation {short} in a block not every path runs", self.tag));
                }
                self.lanes.push(LaneOp { what: name.clone(), args: a[..a.len() - 1].iter().map(|(t, w)| Val::S(t.clone(), *w)).collect() });
                let mut k = 0;
                self.shape(ty, &mut |e, w| {
                    k += 1;
                    let r = e.uf(&format!("{name}#{k}"), &a, w);
                    e.def(r, w)
                })
            }
            Effect::Writes => {
                let _ = i;
                self.effect(&name, &a, ty)
            }
        }
    }
}

impl Enc<'_> {
    /// An effect in the trace; its result (an atomic's old value, say) is a
    /// function of its arguments and of how many effects came before.
    fn effect(&mut self, what: &str, a: &[(String, u32)], ty: super::Ty) -> Result<Val, String> {
        self.events.push(Event {
            guard: String::new(),
            what: what.to_string(),
            args: a.iter().map(|(t, w)| Val::S(t.clone(), *w)).collect(),
        });
        let mut a = a.to_vec();
        a.push((self.count.clone(), 32));
        let mut k = 0;
        self.shape(ty, &mut |e, w| {
            k += 1;
            let r = e.uf(&format!("{what}=>{k}"), &a, w);
            e.def(r, w)
        })
    }

    /// The group-shared place `p` names: (global, index) as bits.
    fn place(&mut self, p: V) -> Result<Vec<(String, u32)>, String> {
        let Val::P(g, at) = self.get(p)? else { return Err("memory access through a non-place".into()) };
        Ok(vec![(bv(u64::from(g), 32), 32), (at, 32)])
    }
}

/// Whether call `f(args)` reads other lanes of its quad: the samples with
/// implicit derivatives and LOD ([`super::lane_dependent`]) and the
/// derivative opcodes of `dx.op.unary` (83-86, DerivCoarseX..DerivFineY).
pub(crate) fn quad_dependent(m: &Module, f: u32, args: &[V]) -> bool {
    let name = &m.funcs[f as usize].name;
    super::lane_dependent(name)
        || (name.starts_with("dx.op.unary.")
            && args.first().and_then(|&a| m.int_value(a)).is_some_and(|op| (83..=86).contains(&op)))
}

/// Blocks in an order where every edge goes forward, or `Err` on a loop.
fn topo(m: &Module) -> Result<Vec<usize>, String> {
    let n = m.blocks.len();
    let mut state = vec![0u8; n];
    let mut post = Vec::new();
    let mut stack = vec![(0usize, false)];
    while let Some((b, done)) = stack.pop() {
        if done {
            state[b] = 2;
            post.push(b);
            continue;
        }
        if state[b] != 0 {
            continue;
        }
        state[b] = 1;
        stack.push((b, true));
        for s in succs(m, b) {
            match state[s] {
                1 => return Err("loop".into()),
                0 => stack.push((s, false)),
                _ => {}
            }
        }
    }
    post.reverse();
    Ok(post)
}

fn succs(m: &Module, b: usize) -> Vec<usize> {
    match m.blocks[b].term {
        Some(Term::Br(t)) => vec![t],
        Some(Term::CondBr(_, t, f)) => vec![t, f],
        _ => Vec::new(),
    }
}

/// Blocks every path from the entry to a return runs.
fn always(m: &Module, order: &[usize]) -> Vec<bool> {
    let n = m.blocks.len();
    let mut out = vec![false; n];
    for &cut in order {
        // reach a return from the entry without `cut`?
        let mut seen = vec![false; n];
        let mut stack = if cut == 0 { Vec::new() } else { vec![0] };
        let mut escapes = false;
        while let Some(b) = stack.pop() {
            if seen[b] {
                continue;
            }
            seen[b] = true;
            if matches!(m.blocks[b].term, Some(Term::Ret)) {
                escapes = true;
                break;
            }
            stack.extend(succs(m, b).into_iter().filter(|&s| s != cut));
        }
        out[cut] = !escapes;
    }
    out
}

fn encode(e: &mut Enc) -> Result<(), String> {
    let m = e.m;
    let order = topo(m)?;
    let always = always(m, &order);
    let mut reach: HashMap<usize, String> = HashMap::new();
    let discards = m.funcs.iter().any(|f| f.name.starts_with("dx.op.discard"));
    for &b in &order {
        over_time()?;
        let r = if b == 0 {
            "true".to_string()
        } else {
            let ins: Vec<String> =
                e.edge.iter().filter(|((_, to), _)| *to == b).map(|(_, g)| g.clone()).collect();
            if ins.is_empty() { "false".to_string() } else { e.bdef(format!("(or false {})", ins.join(" "))) }
        };
        reach.insert(b, r.clone());
        let blk = &m.blocks[b];
        for &i in &blk.phis {
            let inst = &m.insts[i as usize];
            let Op::Phi(inc) = &inst.op else { return Err("phi expected".into()) };
            let w = e.width(inst.ty)?;
            let mut acc = e.fresh(&format!("(_ BitVec {w})"));
            for &(v, from) in inc {
                let Some(g) = e.edge.get(&(from, b)).cloned() else { continue };
                let (t, _) = e.get(v)?.s().map(|(t, w)| (t.to_string(), w))?;
                acc = format!("(ite {g} {t} {acc})");
            }
            let d = e.def(acc, w);
            e.vals.insert(i, Val::S(d, w));
        }
        for &i in &blk.body {
            over_time()?;
            let n_events = e.events.len();
            let v = eval(e, i, always[b], discards).map_err(|err| {
                let op = match &m.insts[i as usize].op {
                    Op::Call(f, _) => m.funcs.get(*f as usize).map_or("call".to_string(), |f| f.name.clone()),
                    other => format!("{other:?}").split('(').next().unwrap_or("").to_string(),
                };
                format!("{err} [{op}]")
            })?;
            if e.events.len() > n_events {
                e.events.last_mut().unwrap().guard = r.clone();
                let c = e.count.clone();
                e.count = e.def(format!("(bvadd {c} (ite {r} (_ bv1 32) (_ bv0 32)))"), 32);
            }
            e.vals.insert(i, v);
        }
        match blk.term {
            Some(Term::Br(t)) => {
                e.edge.insert((b, t), r.clone());
            }
            Some(Term::CondBr(c, t, f)) => {
                let c = e.get(c)?;
                let c = c.s()?.0.to_string();
                if t == f {
                    e.edge.insert((b, t), r.clone());
                } else {
                    let gt = e.bdef(format!("(and {r} (= {c} #b1))"));
                    let gf = e.bdef(format!("(and {r} (= {c} #b0))"));
                    e.edge.insert((b, t), gt);
                    e.edge.insert((b, f), gf);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// One instruction of a block body.
fn eval(e: &mut Enc, i: u32, always_block: bool, discards: bool) -> Result<Val, String> {
    let m = e.m;
    let inst = m.insts[i as usize].clone();
    Ok(match &inst.op {
        Op::Bin(op, x, y) => {
            let w = e.width(inst.ty)?;
            let (a, b2) = (e.get(*x)?, e.get(*y)?);
            let r = e.bin(inst.ty, *op, a.s()?.0, b2.s()?.0, w)?;
            Val::S(e.def(r, w), w)
        }
        Op::Cmp(p, x, y) => {
            let (a, b2) = (e.get(*x)?, e.get(*y)?);
            let (at, aw) = a.s()?;
            let float = *p < 32;
            let ty = match x {
                V::Inst(k) => m.insts[*k as usize].ty,
                V::Const(k) => m.consts[*k as usize].0,
                _ => return Err("compare of a pointer".into()),
            };
            let _ = ty;
            let c = e.cmp(*p, at, b2.s()?.0, aw, float)?;
            Val::S(e.def(format!("(ite {c} #b1 #b0)"), 1), 1)
        }
        Op::Select(c, x, y) => {
            let (c, a, b2) = (e.get(*c)?, e.get(*x)?, e.get(*y)?);
            select(e, c.s()?.0, &a, &b2)?
        }
        Op::Cast(op, x) => {
            let from = match x {
                V::Inst(k) => m.insts[*k as usize].ty,
                V::Const(k) => m.consts[*k as usize].0,
                _ => return Err("cast of a pointer".into()),
            };
            let a = e.get(*x)?;
            let r = e.cast(*op, from, inst.ty, a.s()?.0)?;
            let w = e.width(inst.ty)?;
            Val::S(e.def(r, w), w)
        }
        Op::Extract(x, k) => match e.get(*x)? {
            Val::A(xs) => xs.get(*k as usize).cloned().ok_or("extract out of range")?,
            _ => return Err("extract of a scalar".into()),
        },
        Op::Call(f, args) => {
            let lane = effect(&m.funcs[*f as usize]) == Effect::Lanes || quad_dependent(m, *f, args);
            if lane && discards {
                return Err("wave operation in a module that discards".into());
            }
            e.call(i, *f, args, inst.ty, always_block)?
        }
        Op::Gep(_, base, idx) => {
            let Val::P(g, at) = e.get(*base)? else { return Err("gep of a non-table".into()) };
            if at != bv(0, 32) || idx.len() != 2 || e.m.int_value(idx[0]) != Some(0) {
                return Err("gep shape".into());
            }
            let i = e.get(idx[1])?;
            let (t, w) = i.s()?;
            let t = match w {
                32 => t.to_string(),
                w if w < 32 => format!("((_ zero_extend {}) {t})", 32 - w),
                _ => format!("((_ extract 31 0) {t})"),
            };
            if w > 32 {
                return Err("gep index wider than 32 bits".into());
            }
            Val::P(g, e.def(t, 32))
        }
        Op::Load(ptr) => {
            let Val::P(g, at) = e.get(*ptr)? else { return Err("load of a non-table".into()) };
            let Some(init) = e.m.globals[g as usize].init else {
                // group-shared memory: what the group left there, by place and by
                // how many effects this thread has made
                let mut a = e.place(*ptr)?;
                a.push((e.count.clone(), 32));
                let w = e.width(inst.ty)?;
                let r = e.uf("groupshared.load", &a, w);
                return Ok(Val::S(e.def(r, w), w));
            };
            let (_, k) = e.m.consts[init as usize].clone();
            let elems = match k {
                Const::Aggregate(xs) => xs,
                _ => return Err("table of no elements".into()),
            };
            let w = e.width(inst.ty)?;
            let oob = e.uf(&format!("table{g}.out_of_bounds"), &[(at.clone(), 32)], w);
            let mut acc = oob;
            for (n, c) in elems.iter().enumerate().rev() {
                let v = e.constant(*c)?;
                let (cv, cw) = v.s()?;
                if cw != w {
                    return Err("table element type".into());
                }
                acc = format!("(ite (= {at} {}) {cv} {acc})", bv(n as u64, 32));
            }
            Val::S(e.def(acc, w), w)
        }
        Op::Store(ptr, v) => {
            let mut a = e.place(*ptr)?;
            let v = e.get(*v)?;
            e.flat(&v, &mut a);
            e.effect("groupshared.store", &a, inst.ty)?
        }
        Op::AtomicRmw(op, ptr, v) => {
            let mut a = e.place(*ptr)?;
            let v = e.get(*v)?;
            e.flat(&v, &mut a);
            e.effect(&format!("groupshared.atomic.{op:?}"), &a, inst.ty)?
        }
        Op::CmpXchg(ptr, x, y) => {
            let mut a = e.place(*ptr)?;
            for v in [*x, *y] {
                let v = e.get(v)?;
                e.flat(&v, &mut a);
            }
            e.effect("groupshared.cmpxchg", &a, inst.ty)?
        }
        Op::Phi(_) => return Err("phi in a block body".into()),
        other => return Err(format!("{} {other:?}", e.tag)),
    })
}

fn select(e: &mut Enc, c: &str, a: &Val, b: &Val) -> Result<Val, String> {
    match (a, b) {
        (Val::S(x, w), Val::S(y, _)) => Ok(Val::S(e.def(format!("(ite (= {c} #b1) {x} {y})"), *w), *w)),
        (Val::A(xs), Val::A(ys)) => {
            xs.iter().zip(ys).map(|(x, y)| select(e, c, x, y)).collect::<Result<_, _>>().map(Val::A)
        }
        _ => Err("select of mixed shapes".into()),
    }
}

fn size(m: &Module) -> usize {
    m.insts.len()
}

/// The SMT-LIB 2 query whose `unsat` proves `x` does what `r` does, under `den`.
pub(crate) fn query(r: &Module, x: &Module, den: Denorm) -> Result<String, String> {
    if size(r) + size(x) > MAX_TERMS {
        return Err(format!("{} instructions", size(r) + size(x)));
    }
    for (tag, m) in [("reference", r), ("candidate", x)] {
        let _ = (tag, m);
    }
    let mut out = String::from("(set-logic QF_FPBV)\n");
    let mut ufs = HashMap::new();
    let mut fresh = 0;
    let mut undefs = Vec::new();
    let mut memo = HashMap::new();
    let mut sides = Vec::new();
    for (tag, m) in [("reference", r), ("candidate", x)] {
        let mut e = Enc {
            m,
            tag,
            den,
            out: &mut out,
            ufs: &mut ufs,
            fresh: &mut fresh,
            undefs: &mut undefs,
            undef_at: 0,
            count: "(_ bv0 32)".to_string(),
            memo: &mut memo,
            vals: HashMap::new(),
            events: Vec::new(),
            lanes: Vec::new(),
            edge: HashMap::new(),
        };
        encode(&mut e).map_err(|err| format!("{tag}: {err}"))?;
        sides.push((e.events, e.lanes));
    }
    let (xs, xl) = sides.pop().unwrap();
    let (rs, rl) = sides.pop().unwrap();
    let mut ok = Vec::new();
    // wave operations: the same ones, in order, with equal arguments always
    if rl.len() != xl.len() {
        return Err(format!("{} wave operations against {}", rl.len(), xl.len()));
    }
    for (p, q) in rl.iter().zip(&xl) {
        if p.what != q.what || p.args.len() != q.args.len() {
            return Err(format!("wave operations differ: {} against {}", p.what, q.what));
        }
        for (a, b) in p.args.iter().zip(&q.args) {
            ok.push(format!("(= {} {})", a.s()?.0, b.s()?.0));
        }
    }
    // effect traces: positions by the guards of the events before
    let pos = |evs: &[Event], k: usize| -> String {
        if k == 0 {
            return "(_ bv0 32)".into();
        }
        let t: Vec<String> = evs[..k].iter().map(|e| format!("(ite {} (_ bv1 32) (_ bv0 32))", e.guard)).collect();
        format!("(bvadd (_ bv0 32) {})", t.join(" "))
    };
    let posdef = |out: &mut String, evs: &[Event], tag: &str| -> Vec<String> {
        (0..=evs.len())
            .map(|k| {
                let n = format!("pos_{tag}{k}");
                let _ = writeln!(out, "(define-fun {n} () (_ BitVec 32) {})", pos(evs, k));
                n
            })
            .collect()
    };
    let rp = posdef(&mut out, &rs, "r");
    let xp = posdef(&mut out, &xs, "x");
    ok.push(format!("(= {} {})", rp[rs.len()], xp[xs.len()]));
    for (i, p) in rs.iter().enumerate() {
        over_time()?;
        for (j, q) in xs.iter().enumerate() {
            let meet = format!("(and {} {} (= {} {}))", p.guard, q.guard, rp[i], xp[j]);
            let same = if p.what == q.what && p.args.len() == q.args.len() {
                let eqs: Vec<String> = p
                    .args
                    .iter()
                    .zip(&q.args)
                    .map(|(a, b)| Ok(format!("(= {} {})", a.s()?.0, b.s()?.0)))
                    .collect::<Result<_, String>>()?;
                format!("(and true {})", eqs.join(" "))
            } else {
                "false".into()
            };
            ok.push(format!("(=> {meet} {same})"));
        }
    }
    let _ = writeln!(out, "(assert (not (and true {})))", ok.join("\n  "));
    out.push_str("(check-sat)\n");
    Ok(out)
}

/// Runs `query` through `z3` (the `LARP_SMT` program, else `z3` on the path)
/// with a limit of `timeout_ms`.
pub(crate) fn prove(r: &Module, x: &Module, den: Denorm, timeout_ms: u64) -> Smt {
    // building the query counts against the same limit as solving it
    BUILD_DEADLINE.set(Some(std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms)));
    let q = query(r, x, den);
    BUILD_DEADLINE.set(None);
    let q = match q {
        Ok(q) => q,
        Err(e) if e.contains(OVER_TIME) => return Smt::Unknown(e),
        Err(e) => return Smt::Unsupported(e),
    };
    solve(&q, timeout_ms)
}

thread_local! {
    /// When a query being built must be given up (see [`prove`]).
    static BUILD_DEADLINE: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
}

const OVER_TIME: &str = "query construction over the time limit";

fn over_time() -> Result<(), String> {
    match BUILD_DEADLINE.get() {
        Some(d) if std::time::Instant::now() > d => Err(OVER_TIME.into()),
        _ => Ok(()),
    }
}

/// Runs one SMT-LIB 2 query; `unsat` is [`Smt::Equal`].
pub fn solve(q: &str, timeout_ms: u64) -> Smt {
    use std::io::Write;
    if let Ok(dir) = std::env::var("LARP_SMT_DUMP") {
        let n = q.len() as u64 ^ q.bytes().fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(u64::from(b)));
        let _ = std::fs::write(format!("{dir}/{n:016x}.smt2"), q);
    }
    let prog = std::env::var("LARP_SMT").unwrap_or_else(|_| "z3".into());
    // only a solver known by name answers for a proof (HOME-3120)
    let base = std::path::Path::new(&prog).file_name().and_then(|n| n.to_str()).unwrap_or("");
    if !(base == "z3" || base.starts_with("bitwuzla") || base == "bzla.py") {
        return Smt::Unknown(format!("solver {prog} is not z3 or bitwuzla"));
    }
    let child = std::process::Command::new(&prog)
        .args(["-in", "-smt2", &format!("-t:{timeout_ms}"), "-memory:2048"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => return Smt::Unknown(format!("no solver ({prog}): {e}")),
    };
    // fed from its own thread: z3 works through the query as it reads it, so a
    // blocking write would hold this thread past the limit below
    let writer = child.stdin.take().map(|mut stdin| {
        let q = q.to_string();
        std::thread::spawn(move || {
            let _ = stdin.write_all(q.as_bytes());
        })
    });
    // z3's own limit is soft: past it (and a grace second) the solver is
    // killed, and a killed or crashed solver is no answer, never a proof
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms + 1000);
    let mut stdout = child.stdout.take();
    let reader = std::thread::spawn(move || {
        let mut s = String::new();
        if let Some(o) = stdout.as_mut() {
            let _ = std::io::Read::read_to_string(o, &mut s);
        }
        s
    });
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if std::time::Instant::now() < deadline => std::thread::sleep(std::time::Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                if let Some(w) = writer {
                    let _ = w.join();
                }
                return Smt::Unknown("solver killed at the time limit".into());
            }
        }
    }
    let text = reader.join().unwrap_or_default();
    if let Some(w) = writer {
        let _ = w.join();
    }
    let out = std::process::Output { status: child.wait().unwrap_or_else(|_| std::process::ExitStatus::default()), stdout: text.into_bytes(), stderr: Vec::new() };
    let text = String::from_utf8_lossy(&out.stdout);
    let ok = out.status.success();
    match text.lines().next().unwrap_or("").trim() {
        "unsat" if ok && text.trim() == "unsat" => Smt::Equal,
        "sat" => Smt::Differ(text.chars().take(400).collect()),
        other => Smt::Unknown(format!("{other} {}", String::from_utf8_lossy(&out.stderr).chars().take(200).collect::<String>())),
    }
}

/// One rewritten region: the candidate computes `roots` (reference
/// instruction, candidate instruction) from the same `leaves` (reference
/// instruction, candidate instruction) with pure dataflow only; everything
/// else in the two modules is the same code.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Region {
    pub roots: Vec<(u32, u32)>,
    pub leaves: Vec<(u32, u32)>,
}

/// The instructions `roots` compute from `leaves`: every one pure.
fn closure(m: &Module, roots: &[u32], leaves: &[u32]) -> Result<Vec<u32>, String> {
    let mut seen = std::collections::BTreeSet::new();
    let mut stack: Vec<u32> = roots.to_vec();
    while let Some(i) = stack.pop() {
        if leaves.contains(&i) || !seen.insert(i) {
            continue;
        }
        let inst = &m.insts[i as usize];
        let ops: Vec<V> = match &inst.op {
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) => vec![*a, *b],
            Op::Cast(_, a) | Op::Extract(a, _) => vec![*a],
            Op::Select(a, b, c) => vec![*a, *b, *c],
            Op::Call(f, xs) => {
                let name = &m.funcs[*f as usize].name;
                if effect(&m.funcs[*f as usize]) != Effect::Pure || name == "dx.op.annotateHandle" {
                    return Err(format!("region holds {name}, which is not pure"));
                }
                xs.clone()
            }
            other => return Err(format!("region holds {other:?}")),
        };
        stack.extend(ops.into_iter().filter_map(|v| if let V::Inst(k) = v { Some(k) } else { None }));
    }
    Ok(seen.into_iter().collect())
}

fn const_eq(r: &Module, a: u32, x: &Module, b: u32) -> bool {
    let (ta, ka) = &r.consts[a as usize];
    let (tb, kb) = &x.consts[b as usize];
    if !ty_eq(r, *ta, x, *tb) {
        return false;
    }
    match (ka, kb) {
        (Const::Aggregate(p), Const::Aggregate(q)) => {
            p.len() == q.len() && p.iter().zip(q).all(|(&p, &q)| const_eq(r, p, x, q))
        }
        (Const::Undef, _) | (_, Const::Undef) => false,
        (p, q) => p == q,
    }
}

fn ty_eq(r: &Module, a: super::Ty, x: &Module, b: super::Ty) -> bool {
    match (&r.types[a.0 as usize], &x.types[b.0 as usize]) {
        (TypeDef::Ptr(p, s), TypeDef::Ptr(q, t)) => s == t && ty_eq(r, *p, x, *q),
        (TypeDef::Struct(n, f), TypeDef::Struct(o, g)) => {
            n == o && f.len() == g.len() && f.iter().zip(g).all(|(&f, &g)| ty_eq(r, f, x, g))
        }
        (TypeDef::Array(n, e), TypeDef::Array(o, f)) => n == o && ty_eq(r, *e, x, *f),
        (TypeDef::Func(p, a), TypeDef::Func(q, b)) => {
            ty_eq(r, *p, x, *q) && a.len() == b.len() && a.iter().zip(b).all(|(&a, &b)| ty_eq(r, a, x, b))
        }
        (p, q) => p == q,
    }
}

/// Whether `r` and `x` are the same code outside the regions' instructions,
/// with the regions' roots standing for each other.
fn same_outside(r: &Module, x: &Module, out_r: &[u32], out_x: &[u32], roots: &[(u32, u32)]) -> Result<Vec<(u32, u32)>, String> {
    if r.blocks.len() != x.blocks.len() {
        return Err("block counts differ".into());
    }
    let mut map: HashMap<u32, u32> = roots.iter().copied().collect();
    let mut pending = Vec::new();
    let operand = |a: V, b: V, map: &HashMap<u32, u32>, pending: &mut Vec<(u32, u32)>| -> Result<(), String> {
        match (a, b) {
            (V::Inst(p), V::Inst(q)) => {
                match map.get(&p) {
                    Some(&m) if m != q => return Err(format!("%{p} stands for %{m}, used against %{q}")),
                    Some(_) => {}
                    None => pending.push((p, q)),
                }
                Ok(())
            }
            (V::Const(p), V::Const(q)) if const_eq(r, p, x, q) => Ok(()),
            (V::Func(p), V::Func(q)) if r.funcs[p as usize].name == x.funcs[q as usize].name => Ok(()),
            (V::Global(p), V::Global(q)) if r.globals[p as usize].name == x.globals[q as usize].name => Ok(()),
            _ => Err(format!("operands {a:?} and {b:?} differ")),
        }
    };
    for b in 0..r.blocks.len() {
        let (rb, xb) = (&r.blocks[b], &x.blocks[b]);
        let keep = |list: &[u32], out: &[u32]| -> Vec<u32> { list.iter().copied().filter(|i| !out.contains(i)).collect() };
        let ri: Vec<u32> = rb.phis.iter().copied().chain(keep(&rb.body, out_r)).collect();
        let xi: Vec<u32> = xb.phis.iter().copied().chain(keep(&xb.body, out_x)).collect();
        if ri.len() != xi.len() || rb.phis.len() != xb.phis.len() {
            return Err(format!("block {b}: {} instructions against {}", ri.len(), xi.len()));
        }
        for (&p, &q) in ri.iter().zip(&xi) {
            let (a, c) = (&r.insts[p as usize], &x.insts[q as usize]);
            if !ty_eq(r, a.ty, x, c.ty) {
                return Err(format!("block {b}: %{p} and %{q} differ in type"));
            }
            let pairs: Vec<(V, V)> = match (&a.op, &c.op) {
                (Op::Bin(o, a1, a2), Op::Bin(p2, b1, b2)) if o == p2 => vec![(*a1, *b1), (*a2, *b2)],
                (Op::Cmp(o, a1, a2), Op::Cmp(p2, b1, b2)) if o == p2 => vec![(*a1, *b1), (*a2, *b2)],
                (Op::Cast(o, a1), Op::Cast(p2, b1)) if o == p2 => vec![(*a1, *b1)],
                (Op::Extract(a1, k), Op::Extract(b1, l)) if k == l => vec![(*a1, *b1)],
                (Op::Select(a1, a2, a3), Op::Select(b1, b2, b3)) => vec![(*a1, *b1), (*a2, *b2), (*a3, *b3)],
                (Op::Load(a1), Op::Load(b1)) => vec![(*a1, *b1)],
                (Op::Store(a1, a2), Op::Store(b1, b2)) => vec![(*a1, *b1), (*a2, *b2)],
                (Op::AtomicRmw(o, a1, a2), Op::AtomicRmw(p2, b1, b2)) if o == p2 => vec![(*a1, *b1), (*a2, *b2)],
                (Op::CmpXchg(a1, a2, a3), Op::CmpXchg(b1, b2, b3)) => vec![(*a1, *b1), (*a2, *b2), (*a3, *b3)],
                (Op::Gep(t, a1, xs), Op::Gep(u, b1, ys)) if ty_eq(r, *t, x, *u) && xs.len() == ys.len() => {
                    std::iter::once((*a1, *b1)).chain(xs.iter().copied().zip(ys.iter().copied())).collect()
                }
                (Op::Call(f, xs), Op::Call(g, ys)) if r.funcs[*f as usize].name == x.funcs[*g as usize].name && xs.len() == ys.len() => {
                    xs.iter().copied().zip(ys.iter().copied()).collect()
                }
                (Op::Phi(xs), Op::Phi(ys)) if xs.len() == ys.len() => {
                    let mut v = Vec::new();
                    for ((a1, f1), (b1, f2)) in xs.iter().zip(ys) {
                        if f1 != f2 {
                            return Err(format!("block {b}: phi %{p} incoming blocks differ"));
                        }
                        v.push((*a1, *b1));
                    }
                    v
                }
                _ => return Err(format!("block {b}: %{p} and %{q} are different operations")),
            };
            if let Some(&m) = map.get(&p)
                && m != q
            {
                return Err(format!("%{p} is a root for %{m}, met against %{q}"));
            }
            map.insert(p, q);
            for (u, v) in pairs {
                operand(u, v, &map, &mut pending)?;
            }
        }
        match (rb.term, xb.term) {
            (Some(Term::Br(t)), Some(Term::Br(u))) if t == u => {}
            (Some(Term::Ret), Some(Term::Ret)) | (None, None) => {}
            (Some(Term::CondBr(c, t, f)), Some(Term::CondBr(d, u, g))) if t == u && f == g => {
                operand(c, d, &map, &mut pending)?;
            }
            _ => return Err(format!("block {b}: terminators differ")),
        }
    }
    for (p, q) in pending {
        if map.get(&p) != Some(&q) {
            return Err(format!("%{p} used against %{q}, which do not correspond"));
        }
    }
    Ok(map.into_iter().collect())
}

/// The query whose `unsat` proves every region's candidate roots equal to
/// its reference roots for all values of its leaves, after checking that
/// the modules are the same code outside the regions.
pub(crate) fn region_query(r: &Module, x: &Module, regions: &[Region], den: Denorm) -> Result<String, String> {
    let mut out_r = Vec::new();
    let mut out_x = Vec::new();
    let mut sets = Vec::new();
    for g in regions {
        let lr: Vec<u32> = g.leaves.iter().map(|l| l.0).collect();
        let lx: Vec<u32> = g.leaves.iter().map(|l| l.1).collect();
        let sr = closure(r, &g.roots.iter().map(|p| p.0).collect::<Vec<_>>(), &lr)?;
        let sx = closure(x, &g.roots.iter().map(|p| p.1).collect::<Vec<_>>(), &lx)?;
        out_r.extend(&sr);
        out_x.extend(&sx);
        sets.push((sr, sx));
    }
    let all_roots: Vec<(u32, u32)> = regions.iter().flat_map(|g| g.roots.iter().copied()).collect();
    let map = same_outside(r, x, &out_r, &out_x, &all_roots)?;
    for g in regions {
        for &(p, q) in &g.leaves {
            // a leaf inside another region stands for its partner only as
            // that region's root, proven there
            let ok = if out_r.contains(&p) || out_x.contains(&q) {
                all_roots.contains(&(p, q))
            } else {
                map.iter().find(|m| m.0 == p).map(|m| m.1) == Some(q)
            };
            if !ok {
                return Err(format!("leaf %{p} does not correspond to %{q}"));
            }
        }
    }
    region_formula(r, x, regions, &sets, den)
}

/// The closures of each region's roots down to its leaves, reference then
/// candidate.
fn region_sets(r: &Module, x: &Module, regions: &[Region]) -> Result<Vec<(Vec<u32>, Vec<u32>)>, String> {
    let mut sets = Vec::new();
    for g in regions {
        let lr: Vec<u32> = g.leaves.iter().map(|l| l.0).collect();
        let lx: Vec<u32> = g.leaves.iter().map(|l| l.1).collect();
        let sr = closure(r, &g.roots.iter().map(|p| p.0).collect::<Vec<_>>(), &lr)?;
        let sx = closure(x, &g.roots.iter().map(|p| p.1).collect::<Vec<_>>(), &lx)?;
        sets.push((sr, sx));
    }
    Ok(sets)
}

/// [`region_query`] for a caller that has itself shown the two modules
/// alike outside the regions, with each leaf pair standing for one value
/// (`cert`'s replay): only that each region's roots are equal for all
/// values of its leaves.
pub(crate) fn region_query_aligned(r: &Module, x: &Module, regions: &[Region], den: Denorm) -> Result<String, String> {
    let sets = region_sets(r, x, regions)?;
    region_formula(r, x, regions, &sets, den)
}

fn region_formula(r: &Module, x: &Module, regions: &[Region], sets: &[(Vec<u32>, Vec<u32>)], den: Denorm) -> Result<String, String> {
    let mut out = String::from("(set-logic QF_FPBV)\n");
    let mut ufs = HashMap::new();
    let mut fresh = 0;
    let mut undefs = Vec::new();
    let mut memo = HashMap::new();
    let mut ok = Vec::new();
    for (gi, (g, (sr, sx))) in regions.iter().zip(sets).enumerate() {
        let mut leaves = Vec::new();
        for &(p, q) in &g.leaves {
            let (tp, tq) = (r.insts[p as usize].ty, x.insts[q as usize].ty);
            if !ty_eq(r, tp, x, tq) {
                return Err(format!("leaf %{p} and %{q} differ in type"));
            }
            leaves.push((p, q, tp));
        }
        let mut results = Vec::new();
        for (tag, m, set, side) in [("reference", r, sr, 0), ("candidate", x, sx, 1)] {
            let mut e = Enc {
                m,
                tag,
                den,
                out: &mut out,
                ufs: &mut ufs,
                fresh: &mut fresh,
                undefs: &mut undefs,
                undef_at: 0,
                count: "(_ bv0 32)".to_string(),
                memo: &mut memo,
                vals: HashMap::new(),
                events: Vec::new(),
                lanes: Vec::new(),
                edge: HashMap::new(),
            };
            for (k, &(p, q, t)) in leaves.iter().enumerate() {
                let mut n = 0;
                let v = e.shape(t, &mut |_, w| {
                    n += 1;
                    format!("leaf{gi}r{k}x{n}w{w}")
                })?;
                e.vals.insert(if side == 0 { p } else { q }, v);
            }
            // declare the leaves once, on the reference side
            if side == 0 {
                for (k, &(_, _, t)) in leaves.iter().enumerate() {
                    let mut n = 0;
                    e.shape(t, &mut |e, w| {
                        n += 1;
                        let _ = writeln!(e.out, "(declare-const leaf{gi}r{k}x{n}w{w} (_ BitVec {w}))");
                        String::new()
                    })?;
                }
            }
            // operands before users
            let mut todo: Vec<(u32, bool)> = set.iter().rev().map(|&i| (i, false)).collect();
            while let Some((i, ready)) = todo.pop() {
                if e.vals.contains_key(&i) {
                    continue;
                }
                if !ready {
                    todo.push((i, true));
                    for v in operands(m, i) {
                        if let V::Inst(k) = v
                            && !e.vals.contains_key(&k)
                        {
                            if !set.contains(&k) {
                                return Err(format!("{tag} region reads %{k}, not a leaf"));
                            }
                            todo.push((k, false));
                        }
                    }
                    continue;
                }
                let v = eval(&mut e, i, false, false)?;
                e.vals.insert(i, v);
            }
            let roots: Vec<Val> = g
                .roots
                .iter()
                .map(|&(p, q)| e.vals.get(&if side == 0 { p } else { q }).cloned().ok_or("root not computed"))
                .collect::<Result<_, _>>()?;
            results.push(roots);
        }
        for (a, b) in results[0].iter().zip(&results[1]) {
            let (mut fa, mut fb) = (Vec::new(), Vec::new());
            flat(a, &mut fa);
            flat(b, &mut fb);
            if fa.len() != fb.len() {
                return Err("roots differ in shape".into());
            }
            for (p, q) in fa.iter().zip(&fb) {
                ok.push(format!("(= {p} {q})"));
            }
        }
    }
    let _ = writeln!(out, "(assert (not (and true {})))\n(check-sat)", ok.join(" "));
    Ok(out)
}

fn flat(v: &Val, out: &mut Vec<String>) {
    match v {
        Val::S(t, _) => out.push(t.clone()),
        Val::A(xs) => xs.iter().for_each(|x| flat(x, out)),
        Val::P(g, i) => {
            out.push(bv(u64::from(*g), 32));
            out.push(i.clone());
        }
    }
}

fn operands(m: &Module, i: u32) -> Vec<V> {
    match &m.insts[i as usize].op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) => vec![*a, *b],
        Op::Cast(_, a) | Op::Extract(a, _) => vec![*a],
        Op::Select(a, b, c) => vec![*a, *b, *c],
        Op::Call(_, xs) => xs.clone(),
        _ => Vec::new(),
    }
}

/// [`region_query`] through the solver.
pub(crate) fn prove_regions(r: &Module, x: &Module, regions: &[Region], den: Denorm, timeout_ms: u64) -> Smt {
    match region_query(r, x, regions, den) {
        Ok(q) => solve(&q, timeout_ms),
        Err(e) => Smt::Unsupported(e),
    }
}
