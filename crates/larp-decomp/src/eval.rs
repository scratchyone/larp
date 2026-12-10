//! A small reference evaluator of DIR over one wave (lanes in lock step, structured
//! control flow by active masks), for testing the lift against an ISA interpreter on
//! synthetic programs. It knows the ops the tests use; anything else is an error, never
//! a guess. Memory is a model the caller supplies ([`Memory`]).

use std::collections::HashMap;

use larp_shader::ir::Reg;

use crate::ir::{Cc, Function, Inst, Op, Region, Round, Scalar, SysVal, Ty, V, Var};

/// Per lane, the elements of a value (raw bits, `ty.scalar.bits()` wide each).
type Lanes = Vec<Vec<u64>>;

pub trait Memory {
    /// A load of `n` dwords for `lane` (args: the op's arguments for that lane, raw).
    fn load(&mut self, op: &Op, lane: u32, args: &[Vec<u64>], n: usize) -> Vec<u32>;
    fn store(&mut self, op: &Op, lane: u32, args: &[Vec<u64>]);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Run,
    Break,
    Continue,
    Return,
}

pub struct Eval<'a> {
    f: &'a Function,
    lanes: u32,
    vals: HashMap<V, Lanes>,
    vars: HashMap<Var, Vec<Vec<u64>>>,
    state: Vec<State>,
    inputs: &'a dyn Fn(Reg, u32) -> u32,
    mem: &'a mut dyn Memory,
    pub steps: usize,
}

pub type Error = String;

fn mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

fn f32_of(x: u64) -> f32 {
    f32::from_bits(x as u32)
}
fn f64_of(x: u64) -> f64 {
    f64::from_bits(x)
}

/// Raw bits of a value's elements → little-endian bytes → regrouped as `to`.
fn regroup(elems: &[u64], from: Scalar, to: Ty) -> Vec<u64> {
    let mut bits: Vec<bool> = Vec::new();
    for &e in elems {
        for k in 0..from.bits() {
            bits.push(e >> k & 1 != 0);
        }
    }
    let w = to.scalar.bits() as usize;
    (0..usize::from(to.lanes))
        .map(|i| (0..w).fold(0u64, |acc, k| acc | (u64::from(bits.get(i * w + k).copied().unwrap_or(false)) << k)))
        .collect()
}

impl<'a> Eval<'a> {
    pub fn new(f: &'a Function, lanes: u32, inputs: &'a dyn Fn(Reg, u32) -> u32, mem: &'a mut dyn Memory) -> Self {
        Eval { f, lanes, vals: HashMap::new(), vars: HashMap::new(), state: vec![State::Run; lanes as usize], inputs, mem, steps: 0 }
    }

    pub fn run(&mut self) -> Result<(), Error> {
        let all = vec![true; self.lanes as usize];
        let body = &self.f.body;
        self.regions(body, &all)
    }

    fn active(&self, m: &[bool]) -> Vec<bool> {
        m.iter().zip(&self.state).map(|(&a, &s)| a && s == State::Run).collect()
    }

    fn regions(&mut self, rs: &[Region], m: &[bool]) -> Result<(), Error> {
        for r in rs {
            let act = self.active(m);
            if !act.iter().any(|&a| a) {
                return Ok(());
            }
            match r {
                Region::Block(is) => {
                    for i in is {
                        self.inst(i, &act)?;
                    }
                }
                Region::If { cond, then, els } => {
                    let c = self.vals.get(cond).ok_or("an undefined condition")?.clone();
                    let t: Vec<bool> = act.iter().enumerate().map(|(l, &a)| a && c[l][0] & 1 != 0).collect();
                    let e: Vec<bool> = act.iter().enumerate().map(|(l, &a)| a && c[l][0] & 1 == 0).collect();
                    self.regions(then, &t)?;
                    self.regions(els, &e)?;
                }
                Region::Loop(body) => {
                    let mut inside = act.clone();
                    let mut n = 0;
                    while inside.iter().any(|&a| a) {
                        n += 1;
                        if n > 100_000 {
                            return Err("a loop that does not end".into());
                        }
                        self.regions(body, &inside)?;
                        for l in 0..self.lanes as usize {
                            if !inside[l] {
                                continue;
                            }
                            match self.state[l] {
                                State::Continue | State::Run => self.state[l] = State::Run,
                                State::Break => {
                                    self.state[l] = State::Run;
                                    inside[l] = false;
                                }
                                State::Return => inside[l] = false,
                            }
                        }
                    }
                }
                Region::Break | Region::Continue | Region::Return | Region::Discard => {
                    let s = match r {
                        Region::Break => State::Break,
                        Region::Continue => State::Continue,
                        _ => State::Return,
                    };
                    for l in 0..self.lanes as usize {
                        if act[l] {
                            self.state[l] = s;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn arg(&self, v: V) -> Result<&Lanes, Error> {
        self.vals.get(&v).ok_or_else(|| format!("{v} read before it is defined"))
    }

    fn inst(&mut self, i: &Inst, act: &[bool]) -> Result<(), Error> {
        self.steps += 1;
        let n = self.lanes as usize;
        let ty = i.ty;
        let w = ty.scalar.bits();
        let args: Vec<Lanes> = i.args.iter().map(|&a| self.arg(a).cloned()).collect::<Result<_, _>>()?;
        let ats: Vec<Ty> = i.args.iter().map(|&a| self.f.ty(a)).collect();
        // lane-wise results; lanes not active keep the value they had (none: zeros)
        let mut out: Lanes = self.vals.get(&i.dst.unwrap_or(V(u32::MAX))).cloned().unwrap_or_else(|| vec![vec![0; usize::from(ty.lanes)]; n]);
        let wave_bool = |k: usize| -> Vec<bool> { (0..n).map(|l| act[l] && args[k][l][0] & 1 != 0).collect() };
        match &i.op {
            Op::Ballot => {
                let b = wave_bool(0);
                let m = b.iter().enumerate().fold(0u64, |a, (l, &x)| a | (u64::from(x) << l));
                for l in 0..n {
                    out[l] = vec![m & mask(w)];
                }
            }
            Op::WaveAny | Op::WaveAll => {
                let b = wave_bool(0);
                let any = b.iter().any(|&x| x);
                let all = (0..n).all(|l| !act[l] || b[l]);
                let r = u64::from(if matches!(i.op, Op::WaveAny) { any } else { all });
                for l in 0..n {
                    out[l] = vec![r];
                }
            }
            Op::WaveMax => {
                let m = (0..n).filter(|&l| act[l]).map(|l| args[0][l][0]).max().ok_or("no active lane")?;
                for l in 0..n {
                    out[l] = vec![m];
                }
            }
            Op::ReadFirstWhere => {
                let first = (0..n).find(|&l| act[l] && args[0][l][0] & 1 != 0).ok_or("no lane with the condition")?;
                let r = args[1][first].clone();
                for l in 0..n {
                    out[l] = r.clone();
                }
            }
            Op::ReadFirstLane => {
                let first = (0..n).find(|&l| act[l]).ok_or("no active lane")?;
                let r = args[0][first].clone();
                for l in 0..n {
                    out[l] = r.clone();
                }
            }
            Op::ReadLane => {
                for l in 0..n {
                    if act[l] {
                        let src = args[1][l][0] as usize % n;
                        out[l] = args[0][src].clone();
                    }
                }
            }
            Op::WriteLane => {
                // uniform lane index: that lane gets arg 0, the others keep the old value
                let at = (0..n).find(|&l| act[l]).map(|l| args[1][l][0] as usize % n).ok_or("no active lane")?;
                for l in 0..n {
                    out[l] = if l == at { args[0][l].clone() } else { args[2][l].clone() };
                }
            }
            Op::VarSet(var) => {
                let e = self.vars.entry(*var).or_insert_with(|| vec![vec![0]; n]);
                for l in 0..n {
                    if act[l] {
                        e[l] = args[0][l].clone();
                    }
                }
                return Ok(());
            }
            Op::Store { .. } | Op::Export { .. } => {
                for l in 0..n {
                    if act[l] {
                        let a: Vec<Vec<u64>> = args.iter().map(|x| x[l].clone()).collect();
                        self.mem.store(&i.op, l as u32, &a);
                    }
                }
                return Ok(());
            }
            Op::Load { .. } => {
                let dw = (ty.bits() / 32) as usize;
                for l in 0..n {
                    if act[l] {
                        let a: Vec<Vec<u64>> = args.iter().map(|x| x[l].clone()).collect();
                        let d = self.mem.load(&i.op, l as u32, &a, dw);
                        out[l] = d.iter().map(|&x| u64::from(x)).collect();
                    }
                }
            }
            op => {
                for l in 0..n {
                    if !act[l] {
                        continue;
                    }
                    let a: Vec<&Vec<u64>> = args.iter().map(|x| &x[l]).collect();
                    out[l] = match op {
                        Op::Vector | Op::Shuffle(_) | Op::Extract(_) | Op::Insert(_) | Op::Bitcast => match op {
                            Op::Vector => a.iter().map(|x| x[0]).collect(),
                            Op::Extract(k) => vec![a[0][usize::from(*k)]],
                            Op::Bitcast => regroup(a[0], ats[0].scalar, ty),
                            _ => return Err(format!("eval: {op:?}")),
                        },
                        _ => {
                            let mut r = Vec::with_capacity(usize::from(ty.lanes));
                            for e in 0..usize::from(ty.lanes) {
                                let el = |k: usize| a[k].get(e).copied().unwrap_or(a[k][0]);
                                r.push(self.scalar(op, ty, &ats, &el, l as u32)? & mask(w));
                            }
                            r
                        }
                    };
                }
            }
        }
        if let Some(d) = i.dst {
            self.vals.insert(d, out);
        }
        Ok(())
    }

    fn scalar(&mut self, op: &Op, ty: Ty, ats: &[Ty], a: &dyn Fn(usize) -> u64, lane: u32) -> Result<u64, Error> {
        let s = ty.scalar;
        let aw = ats.first().map(|t| t.scalar.bits()).unwrap_or(32);
        let sext = |x: u64, w: u32| -> i64 { ((x << (64 - w)) as i64) >> (64 - w) };
        let fl = |x: f64| -> u64 {
            match s {
                Scalar::F32 => u64::from((x as f32).to_bits()),
                Scalar::F64 => x.to_bits(),
                _ => 0,
            }
        };
        let fa = |k: usize| -> f64 {
            match ats[k].scalar {
                Scalar::F32 => f64::from(f32_of(a(k))),
                Scalar::F64 => f64_of(a(k)),
                _ => f64::NAN,
            }
        };
        // f32 arithmetic is done in f32 (one rounding), f64 in f64
        let f2 = |g32: fn(f32, f32) -> f32, g64: fn(f64, f64) -> f64| -> Result<u64, Error> {
            Ok(match s {
                Scalar::F32 => u64::from(g32(f32_of(a(0)), f32_of(a(1))).to_bits()),
                Scalar::F64 => g64(f64_of(a(0)), f64_of(a(1))).to_bits(),
                _ => return Err(format!("eval: {op:?} on {ty}")),
            })
        };
        Ok(match op {
            Op::Const(bits) => bits[0],
            Op::Undef => 0,
            Op::SysVal(SysVal::Input { reg }) => u64::from((self.inputs)(*reg, lane)),
            Op::LaneId => u64::from(lane),
            Op::VarGet(var) => self.vars.get(var).map_or(0, |v| v[lane as usize][0]),
            Op::FAdd => f2(|x, y| x + y, |x, y| x + y)?,
            Op::FSub => f2(|x, y| x - y, |x, y| x - y)?,
            Op::FMul => f2(|x, y| x * y, |x, y| x * y)?,
            Op::FMin { .. } => f2(f32::min, f64::min)?,
            Op::FMax { .. } => f2(f32::max, f64::max)?,
            Op::MulLegacy => {
                let (x, y) = (f32_of(a(0)), f32_of(a(1)));
                u64::from(if x == 0.0 || y == 0.0 { 0.0f32 } else { x * y }.to_bits())
            }
            Op::Fma => match s {
                Scalar::F32 => u64::from(f32_of(a(0)).mul_add(f32_of(a(1)), f32_of(a(2))).to_bits()),
                Scalar::F64 => f64_of(a(0)).mul_add(f64_of(a(1)), f64_of(a(2))).to_bits(),
                _ => return Err("eval: fma type".into()),
            },
            Op::FMad => u64::from((f32_of(a(0)) * f32_of(a(1)) + f32_of(a(2))).to_bits()),
            Op::FNeg => a(0) ^ (1 << (s.bits() - 1)),
            Op::FAbs => a(0) & !(1 << (s.bits() - 1)),
            Op::Clamp => fl(fa(0).clamp(0.0, 1.0).max(0.0) + 0.0),
            Op::FMed3 { .. } => {
                let (x, y, z) = (fa(0), fa(1), fa(2));
                fl(x.max(y).min(x.min(y).max(z)))
            }
            Op::FCvt { round: Round::Nearest } => fl(fa(0)),
            Op::IToF { signed } => fl(if *signed { sext(a(0), aw) as f64 } else { a(0) as f64 }),
            Op::FToI { signed } => {
                let x = fa(0);
                let x = if x.is_nan() { 0.0 } else { x.trunc() };
                if *signed { (x.clamp(i32::MIN as f64, i32::MAX as f64) as i32) as u32 as u64 } else { x.clamp(0.0, u32::MAX as f64) as u32 as u64 }
            }
            Op::FRound(r) => fl(match r {
                Round::Zero => fa(0).trunc(),
                Round::Down => fa(0).floor(),
                Round::Up => fa(0).ceil(),
                Round::Nearest => fa(0).round_ties_even(),
            }),
            Op::FCmp(cc) => {
                let (x, y) = (fa(0), fa(1));
                let un = x.is_nan() || y.is_nan();
                u64::from(match cc {
                    Cc::F => false,
                    Cc::T => true,
                    Cc::Eq => x == y,
                    Cc::Ne => !un && x != y,
                    Cc::Lt => x < y,
                    Cc::Le => x <= y,
                    Cc::Gt => x > y,
                    Cc::Ge => x >= y,
                    Cc::O => !un,
                    Cc::Uo => un,
                    Cc::UEq => un || x == y,
                    Cc::UNe => un || x != y,
                    Cc::ULt => un || x < y,
                    Cc::ULe => un || x <= y,
                    Cc::UGt => un || x > y,
                    Cc::UGe => un || x >= y,
                    _ => return Err(format!("eval: {cc:?}")),
                })
            }
            Op::ICmp(cc) => {
                let (x, y) = (a(0), a(1));
                let (sx, sy) = (sext(x, aw), sext(y, aw));
                u64::from(match cc {
                    Cc::F => false,
                    Cc::T => true,
                    Cc::Eq => x == y,
                    Cc::Ne => x != y,
                    Cc::Lt => x < y,
                    Cc::Le => x <= y,
                    Cc::Gt => x > y,
                    Cc::Ge => x >= y,
                    Cc::SLt => sx < sy,
                    Cc::SLe => sx <= sy,
                    Cc::SGt => sx > sy,
                    Cc::SGe => sx >= sy,
                    _ => return Err(format!("eval: {cc:?}")),
                })
            }
            Op::IAdd => a(0).wrapping_add(a(1)),
            Op::ISub => a(0).wrapping_sub(a(1)),
            Op::IAddC => a(0).wrapping_add(a(1)).wrapping_add(a(2) & 1),
            Op::ISubB => a(0).wrapping_sub(a(1)).wrapping_sub(a(2) & 1),
            Op::AddCarry => {
                let c = if ats.len() > 2 { a(2) & 1 } else { 0 };
                u64::from((a(0) as u128 + a(1) as u128 + c as u128) >> aw != 0)
            }
            Op::SubBorrow => {
                let c = if ats.len() > 2 { a(2) & 1 } else { 0 };
                u64::from((a(0) as u128) < a(1) as u128 + c as u128)
            }
            Op::IMul { hi: false, .. } => a(0).wrapping_mul(a(1)),
            Op::IMul { hi: true, signed: false } => (a(0) * a(1)) >> 32,
            Op::IMul { hi: true, signed: true } => ((sext(a(0), 32) * sext(a(1), 32)) >> 32) as u64,
            Op::IMad64 { signed: false } => a(0).wrapping_mul(a(1)).wrapping_add(a(2)),
            Op::Shl => a(0) << (a(1) & u64::from(s.bits() - 1)),
            Op::LShr => a(0) >> (a(1) & u64::from(aw - 1)),
            Op::AShr => (sext(a(0), aw) >> (a(1) & u64::from(aw - 1))) as u64,
            Op::And => a(0) & a(1),
            Op::Or => a(0) | a(1),
            Op::Xor => a(0) ^ a(1),
            Op::Not => !a(0),
            Op::AndNot => a(0) & !a(1),
            Op::OrNot => a(0) | !a(1),
            Op::IMin { signed } => if *signed { sext(a(0), aw).min(sext(a(1), aw)) as u64 } else { a(0).min(a(1)) },
            Op::IMax { signed } => if *signed { sext(a(0), aw).max(sext(a(1), aw)) as u64 } else { a(0).max(a(1)) },
            Op::Bfe { signed } => {
                let (x, o, wd) = (a(0), a(1) as u32, a(2) as u32);
                if wd == 0 {
                    0
                } else {
                    let f = (x >> o) & mask(wd);
                    if *signed { sext(f, wd) as u64 } else { f }
                }
            }
            Op::BitCount => u64::from((a(0) & mask(aw)).count_ones()),
            Op::Select => if a(0) & 1 != 0 { a(1) } else { a(2) },
            Op::Trunc => a(0),
            Op::Ext { signed } => if *signed { sext(a(0), aw) as u64 } else { a(0) },
            _ => return Err(format!("eval: {op:?}")),
        })
    }
}
