//! Whole-shader specialisation on known constants (T7, DESIGN.md §3.6).
//!
//! Given dword values a caller knows for one execution of a program (its user-data SGPRs,
//! dwords of the constant views it reads through `s_buffer_load`), [`specialize`] returns
//! a copy of the [`Function`] that is equal to the original *whenever those inputs hold
//! those values*, with:
//! - every value computed only from known inputs and constants replaced by a constant,
//! - every `If` whose condition became a constant replaced by the side it takes,
//! - every effect-free instruction whose result is no longer used removed.
//!
//! **Invariance (DESIGN.md §4.1):** the backward slice of position, depth and clip/cull
//! outputs ([`invariant_slice`]) is never folded, substituted or pruned: a branch with a
//! known condition that holds any of it is kept whole, so the slice reaches the emitter
//! exactly as lifted. (Its values may still be evaluated, so a branch *outside* the slice
//! that tests one can be resolved; the slice's own instructions are not replaced.) [`cut_outputs`] only ever removes parameter channels and code with
//! no remaining use, which never includes the slice (it feeds a kept export).
//!
//! It is generic: the key comes from the user's own run (HOME-2987's capture), the pass has
//! no per-program rules. Folds are restricted to ops whose DIR meaning is bit-exact and
//! mode-free (integer, bitwise, compares, selects, bit moves); no float op is folded, so
//! denormal and rounding modes cannot matter.
//!
//! What a checker (T4) must discharge, all recorded in [`Specialised`]:
//! 1. **Guard:** the runtime uses the specialised function only when every
//!    [`Specialised::guard`] entry holds (HOME-2987's dispatch-time compare).
//! 2. **Substitutions** ([`Specialised::reads`]): each listed value is the input or constant
//!    load the provenance names, and its dwords are the guard's.
//! 3. **Ground folds** ([`Specialised::folds`]): `op(args) == result` for constant args,
//!    one evaluation each of the reference semantics (HOME-2982's concrete interpreter).
//! 4. **Prunes** ([`Specialised::pruned`]): the condition is a folded value with that
//!    constant; then `if true {A} else {B} ≡ A` is a structural rule.
//! 5. **Dead code:** removed instructions have no effect ([`Op::has_effect`]) and no use.
//!
//! Proof shape: (guard) ⇒ substitution ⇒ ground evaluation ⇒ if-simplification ⇒ DCE,
//! each step an equivalence on its own, so the certificate is linear in the program.

use std::collections::HashMap;

use crate::ir::{Cc, Function, Inst, Op, Origin, Region, Scalar, Space, SysVal, Ty, V};
use larp_shader::ir::Reg;

/// A constant input by where it comes from (HOME-2987's key form, shared with its capture).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ConstRef {
    /// A user-data SGPR on entry, by its machine register number.
    UserData { sgpr: u8 },
    /// A dword of a constant view: user-data slot, table entry (the view's 32-byte record
    /// at `table + 32 * entry`), byte offset in the view.
    View { slot: u8, entry: u32, byte: u32 },
}

/// Known values for one execution.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Key(pub HashMap<ConstRef, u32>);

/// Where a descriptor value comes from: the (user-data slot, table entry) of the constant
/// view whose descriptor dwords `desc` holds, when provenance (T2/T9's facts over
/// `resource::Resources`) proves it. `None` leaves that load unknown.
pub trait Provenance {
    fn view(&self, f: &Function, desc: V) -> Option<(u8, u32)>;
}

/// No descriptor provenance: only user-data SGPRs specialise.
pub struct NoViews;

impl Provenance for NoViews {
    fn view(&self, _: &Function, _: V) -> Option<(u8, u32)> {
        None
    }
}

/// A value replaced by known inputs (obligation 2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Read {
    pub value: V,
    pub from: Vec<ConstRef>,
    pub bits: Vec<u64>,
    pub origin: Origin,
}

/// A ground evaluation (obligation 3): `op` applied to `args` (raw element bits, each of
/// `arg_tys`) gives `result` of `ty`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fold {
    pub value: V,
    pub op: Op,
    pub ty: Ty,
    pub arg_tys: Vec<Ty>,
    pub args: Vec<Vec<u64>>,
    pub result: Vec<u64>,
    pub origin: Origin,
}

/// An `If` resolved by a constant condition (obligation 4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pruned {
    pub cond: V,
    pub taken: bool,
    /// Instructions in the side not taken.
    pub removed: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Specialised {
    pub function: Function,
    /// Every key entry the result depends on, sorted.
    pub guard: Vec<(ConstRef, u32)>,
    pub reads: Vec<Read>,
    pub folds: Vec<Fold>,
    pub pruned: Vec<Pruned>,
    /// `If`s with a known condition left whole because they hold part of the invariant
    /// slice ([`invariant_slice`]).
    pub kept_for_invariance: usize,
    /// Instructions before and after.
    pub insts_before: usize,
    pub insts_after: usize,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

fn sext(x: u64, bits: u32) -> i64 {
    if bits >= 64 {
        x as i64
    } else {
        let s = 64 - bits;
        ((x << s) as i64) >> s
    }
}

/// Bit-exact evaluation of `op` on constant scalar (or vector element) args; `None` for an
/// op this pass does not fold. Element widths are the args' and the result's types.
fn eval(op: &Op, ty: Ty, arg_tys: &[Ty], args: &[Vec<u64>]) -> Option<Vec<u64>> {
    let rb = ty.scalar.bits();
    let one = |x: u64| Some(vec![x & mask(rb)]);
    // Element-wise integer ops on scalars only (vectors go through Vector/Extract).
    let scalar = ty.lanes == 1 && arg_tys.iter().all(|t| t.lanes == 1);
    let int = |t: &Ty| !t.scalar.is_float();
    match op {
        Op::Vector => {
            if !arg_tys.iter().all(|t| t.lanes == 1 && t.scalar == ty.scalar) || args.len() != ty.lanes as usize {
                return None;
            }
            Some(args.iter().map(|a| a[0]).collect())
        }
        Op::Extract(n) => args.first()?.get(*n as usize).map(|x| vec![*x]),
        Op::Bitcast => {
            let (a, at) = (args.first()?, arg_tys.first()?);
            if at.bits() != ty.bits() {
                return None;
            }
            // Repack the raw bits into the result's element width.
            let (ab, bb) = (at.scalar.bits(), rb);
            let mut wide: u128 = 0;
            for (k, e) in a.iter().enumerate() {
                wide |= u128::from(*e & mask(ab)) << (k as u32 * ab);
            }
            Some((0..ty.lanes).map(|k| ((wide >> (u32::from(k) * bb)) as u64) & mask(bb)).collect())
        }
        _ if !scalar => None,
        Op::Select => {
            let c = args.first()?[0] & 1;
            Some(if c != 0 { args.get(1)?.clone() } else { args.get(2)?.clone() })
        }
        Op::ICmp(cc) => {
            let at = arg_tys.first()?;
            if !int(at) || ty.scalar != Scalar::I1 {
                return None;
            }
            let ab = at.scalar.bits();
            let (a, b) = (args[0][0] & mask(ab), args.get(1)?[0] & mask(ab));
            let (sa, sb) = (sext(a, ab), sext(b, ab));
            let r = match cc {
                Cc::F => false,
                Cc::T => true,
                Cc::Eq => a == b,
                Cc::Ne => a != b,
                Cc::Lt => a < b,
                Cc::Le => a <= b,
                Cc::Gt => a > b,
                Cc::Ge => a >= b,
                Cc::SLt => sa < sb,
                Cc::SLe => sa <= sb,
                Cc::SGt => sa > sb,
                Cc::SGe => sa >= sb,
                _ => return None,
            };
            Some(vec![u64::from(r)])
        }
        Op::Trunc => {
            if !int(&ty) || !int(arg_tys.first()?) {
                return None;
            }
            one(args[0][0])
        }
        Op::Ext { signed } => {
            let at = arg_tys.first()?;
            if !int(&ty) || !int(at) {
                return None;
            }
            let ab = at.scalar.bits();
            let a = args[0][0] & mask(ab);
            one(if *signed { sext(a, ab) as u64 } else { a })
        }
        _ => {
            if !int(&ty) || !arg_tys.iter().all(int) || ty.scalar == Scalar::I1 && !matches!(op, Op::And | Op::Or | Op::Xor | Op::Not) {
                return None;
            }
            let m = mask(rb);
            let a = args.first().map(|x| x[0] & m).unwrap_or(0);
            let b = args.get(1).map(|x| x[0] & m).unwrap_or(0);
            let need = |n: usize| (args.len() == n).then_some(());
            match op {
                Op::IAdd => need(2).and_then(|_| one(a.wrapping_add(b))),
                Op::ISub => need(2).and_then(|_| one(a.wrapping_sub(b))),
                Op::IMul { hi: false, .. } => need(2).and_then(|_| one(a.wrapping_mul(b))),
                Op::INeg => need(1).and_then(|_| one(a.wrapping_neg())),
                Op::Shl => need(2).and_then(|_| one(a << (b & u64::from(rb - 1)))),
                Op::LShr => need(2).and_then(|_| one(a >> (b & u64::from(rb - 1)))),
                Op::AShr => need(2).and_then(|_| one((sext(a, rb) >> (b & u64::from(rb - 1))) as u64)),
                Op::And => need(2).and_then(|_| one(a & b)),
                Op::Or => need(2).and_then(|_| one(a | b)),
                Op::Xor => need(2).and_then(|_| one(a ^ b)),
                Op::Not => need(1).and_then(|_| one(!a)),
                Op::AndNot => need(2).and_then(|_| one(a & !b)),
                Op::OrNot => need(2).and_then(|_| one(a | !b)),
                Op::Nand => need(2).and_then(|_| one(!(a & b))),
                Op::Nor => need(2).and_then(|_| one(!(a | b))),
                Op::Xnor => need(2).and_then(|_| one(!(a ^ b))),
                Op::IMin { signed: false } => need(2).and_then(|_| one(a.min(b))),
                Op::IMax { signed: false } => need(2).and_then(|_| one(a.max(b))),
                Op::IMin { signed: true } => need(2).and_then(|_| one(sext(a, rb).min(sext(b, rb)) as u64)),
                Op::IMax { signed: true } => need(2).and_then(|_| one(sext(a, rb).max(sext(b, rb)) as u64)),
                _ => None,
            }
        }
    }
}

/// Whether an export target is part of the cross-pipeline invariant (DESIGN.md §4.1):
/// position and the clip/cull distances that ride on `pos1+` (12-15), and depth (MRTZ, 8).
fn invariant_target(t: crate::ir::ExpTarget) -> bool {
    t.0 == 8 || (12..=15).contains(&t.0)
}

/// The values in the backward slice of position, depth and clip/cull outputs (DESIGN.md
/// §4.1, Rachel's hard constraint): data operands, the conditions of every `If` that
/// encloses a slice instruction, and through variables every `VarSet` of a variable a
/// slice instruction reads. These must reach the emitter exactly as the reference has
/// them, so no T7 pass rewrites, folds or prunes around them.
pub fn invariant_slice(f: &Function) -> std::collections::HashSet<V> {
    use std::collections::HashSet;
    let mut set: HashSet<V> = HashSet::new();
    let mut vars: HashSet<crate::ir::Var> = HashSet::new();
    fn walk(rs: &[Region], set: &mut HashSet<V>, vars: &mut HashSet<crate::ir::Var>, changed: &mut bool) -> bool {
        let mut any = false;
        for r in rs {
            match r {
                Region::Block(is) => {
                    for i in is {
                        let member = match &i.op {
                            Op::Export { target, .. } => invariant_target(*target),
                            Op::VarSet(v) => vars.contains(v),
                            _ => i.dst.is_some_and(|d| set.contains(&d)),
                        };
                        if member {
                            any = true;
                            if let Op::VarGet(v) = &i.op {
                                *changed |= vars.insert(*v);
                            }
                            for a in &i.args {
                                *changed |= set.insert(*a);
                            }
                        }
                    }
                }
                Region::If { cond, then, els } => {
                    let t = walk(then, set, vars, changed);
                    let e = walk(els, set, vars, changed);
                    if t || e {
                        any = true;
                        *changed |= set.insert(*cond);
                    }
                }
                Region::Loop(b) => {
                    // A loop's exits are Ifs inside it; a slice instruction in it makes every
                    // exit condition part of the slice (the trip count decides its values).
                    if walk(b, set, vars, changed) {
                        any = true;
                        conds(b, set, changed);
                    }
                }
                _ => {}
            }
        }
        any
    }
    fn conds(rs: &[Region], set: &mut HashSet<V>, changed: &mut bool) {
        for r in rs {
            match r {
                Region::If { cond, then, els } => {
                    *changed |= set.insert(*cond);
                    conds(then, set, changed);
                    conds(els, set, changed);
                }
                Region::Loop(b) => conds(b, set, changed),
                _ => {}
            }
        }
    }
    loop {
        let mut changed = false;
        walk(&f.body, &mut set, &mut vars, &mut changed);
        if !changed {
            return set;
        }
    }
}

fn touches(rs: &[Region], frozen: &std::collections::HashSet<V>) -> bool {
    rs.iter().any(|r| match r {
        Region::Block(is) => is.iter().any(|i| match &i.op {
            Op::Export { target, .. } => invariant_target(*target),
            _ => i.dst.is_some_and(|d| frozen.contains(&d)) || matches!(i.op, Op::VarSet(_)) && i.args.iter().any(|a| frozen.contains(a)),
        }),
        Region::If { then, els, .. } => touches(then, frozen) || touches(els, frozen),
        Region::Loop(b) => touches(b, frozen),
        _ => false,
    })
}

struct Pass<'a> {
    f: &'a Function,
    key: &'a Key,
    prov: &'a dyn Provenance,
    known: HashMap<V, Vec<u64>>,
    guard: HashMap<ConstRef, u32>,
    reads: Vec<Read>,
    folds: Vec<Fold>,
    pruned: Vec<Pruned>,
    frozen: std::collections::HashSet<V>,
    /// `If`s left whole because a side holds part of the invariant slice.
    kept_for_invariance: usize,
}

fn count(rs: &[Region]) -> usize {
    rs.iter()
        .map(|r| match r {
            Region::Block(is) => is.len(),
            Region::If { then, els, .. } => count(then) + count(els),
            Region::Loop(b) => count(b),
            _ => 0,
        })
        .sum()
}

impl Pass<'_> {
    fn seed(&mut self, i: &Inst) -> Option<(Vec<ConstRef>, Vec<u64>)> {
        match &i.op {
            Op::SysVal(SysVal::Input { reg: Reg::S(sgpr) }) if i.ty == Ty::I32 => {
                let r = ConstRef::UserData { sgpr: *sgpr };
                let v = *self.key.0.get(&r)?;
                Some((vec![r], vec![u64::from(v)]))
            }
            Op::Load { space: Space::ScalarBuffer, addr, .. } if i.ty.scalar.bits() == 32 && !i.ty.scalar.is_float() => {
                // Args: (descriptor, soffset); the byte offset is the immediate + soffset.
                let (&desc, offs) = i.args.split_first()?;
                let (slot, entry) = self.prov.view(self.f, desc)?;
                let mut byte: u64 = addr.offset as i64 as u64;
                for o in offs {
                    byte = byte.wrapping_add(*self.known.get(o)?.first()?);
                }
                let mut refs = Vec::new();
                let mut bits = Vec::new();
                for k in 0..u32::from(i.ty.lanes) {
                    let r = ConstRef::View { slot, entry, byte: (byte as u32).wrapping_add(4 * k) };
                    bits.push(u64::from(*self.key.0.get(&r)?));
                    refs.push(r);
                }
                Some((refs, bits))
            }
            _ => None,
        }
    }

    fn block(&mut self, is: &[Inst]) -> Vec<Inst> {
        let mut out = Vec::with_capacity(is.len());
        for i in is {
            let Some(dst) = i.dst else {
                out.push(i.clone());
                continue;
            };
            if let Op::Const(bits) = &i.op {
                self.known.insert(dst, bits.clone());
                out.push(i.clone());
                continue;
            }
            // Invariant slice: the instruction stays verbatim, but its value may still be
            // known (and recorded as an obligation) for code outside the slice.
            let frozen = self.frozen.contains(&dst);
            if let Some((refs, bits)) = self.seed(i) {
                for (r, b) in refs.iter().zip(&bits) {
                    self.guard.insert(*r, *b as u32);
                }
                self.reads.push(Read { value: dst, from: refs, bits: bits.clone(), origin: i.origin });
                self.known.insert(dst, bits.clone());
                out.push(if frozen { i.clone() } else { Inst { op: Op::Const(bits), ty: i.ty, dst: Some(dst), args: Vec::new(), origin: i.origin } });
                continue;
            }
            if !i.op.has_effect() && !i.args.is_empty() {
                let args: Option<Vec<Vec<u64>>> = i.args.iter().map(|a| self.known.get(a).cloned()).collect();
                if let Some(args) = args {
                    let arg_tys: Vec<Ty> = i.args.iter().map(|a| self.f.ty(*a)).collect();
                    if let Some(result) = eval(&i.op, i.ty, &arg_tys, &args) {
                        self.folds.push(Fold { value: dst, op: i.op.clone(), ty: i.ty, arg_tys, args, result: result.clone(), origin: i.origin });
                        self.known.insert(dst, result.clone());
                        out.push(if frozen { i.clone() } else { Inst { op: Op::Const(result), ty: i.ty, dst: Some(dst), args: Vec::new(), origin: i.origin } });
                        continue;
                    }
                }
            }
            out.push(i.clone());
        }
        out
    }

    fn regions(&mut self, rs: &[Region]) -> Vec<Region> {
        let mut out = Vec::new();
        for r in rs {
            match r {
                Region::Block(is) => out.push(Region::Block(self.block(is))),
                Region::If { cond, then, els } => match self.known.get(cond).map(|b| b[0] & 1 != 0) {
                    Some(_) if touches(then, &self.frozen) || touches(els, &self.frozen) => {
                        self.kept_for_invariance += 1;
                        let then = self.regions(then);
                        let els = self.regions(els);
                        out.push(Region::If { cond: *cond, then, els });
                    }
                    Some(taken) => {
                        let (keep, drop) = if taken { (then, els) } else { (els, then) };
                        self.pruned.push(Pruned { cond: *cond, taken, removed: count(drop) });
                        out.extend(self.regions(keep));
                    }
                    None => {
                        let then = self.regions(then);
                        let els = self.regions(els);
                        out.push(Region::If { cond: *cond, then, els });
                    }
                },
                Region::Loop(b) => out.push(Region::Loop(self.regions(b))),
                other => out.push(other.clone()),
            }
        }
        out
    }
}

fn uses(rs: &[Region], out: &mut HashMap<V, usize>) {
    for r in rs {
        match r {
            Region::Block(is) => {
                for i in is {
                    for a in &i.args {
                        *out.entry(*a).or_default() += 1;
                    }
                }
            }
            Region::If { cond, then, els } => {
                *out.entry(*cond).or_default() += 1;
                uses(then, out);
                uses(els, out);
            }
            Region::Loop(b) => uses(b, out),
            _ => {}
        }
    }
}

/// Removes effect-free instructions whose result nobody uses, until none is left; merges
/// adjacent blocks and drops empty ones.
fn dce(rs: Vec<Region>) -> Vec<Region> {
    let mut rs = rs;
    loop {
        let mut u = HashMap::new();
        uses(&rs, &mut u);
        let mut removed = false;
        fn sweep(rs: &mut [Region], u: &HashMap<V, usize>, removed: &mut bool) {
            for r in rs.iter_mut() {
                match r {
                    Region::Block(is) => is.retain(|i| {
                        let dead = !i.op.has_effect() && i.dst.is_some_and(|d| !u.contains_key(&d));
                        *removed |= dead;
                        !dead
                    }),
                    Region::If { then, els, .. } => {
                        sweep(then, u, removed);
                        sweep(els, u, removed);
                    }
                    Region::Loop(b) => sweep(b, u, removed),
                    _ => {}
                }
            }
        }
        sweep(&mut rs, &u, &mut removed);
        if !removed {
            break;
        }
    }
    fn tidy(rs: Vec<Region>) -> Vec<Region> {
        let mut out: Vec<Region> = Vec::new();
        for r in rs {
            let r = match r {
                Region::If { cond, then, els } => Region::If { cond, then: tidy(then), els: tidy(els) },
                Region::Loop(b) => Region::Loop(tidy(b)),
                other => other,
            };
            match (out.last_mut(), r) {
                (_, Region::Block(is)) if is.is_empty() => {}
                (Some(Region::Block(prev)), Region::Block(is)) => prev.extend(is),
                (_, r) => out.push(r),
            }
        }
        out
    }
    tidy(rs)
}

/// Specialises `f` on `key` (see the module docs for what the result guarantees).
pub fn specialize(f: &Function, key: &Key, prov: &dyn Provenance) -> Specialised {
    let frozen = invariant_slice(f);
    let mut p = Pass { f, key, prov, known: HashMap::new(), guard: HashMap::new(), reads: Vec::new(), folds: Vec::new(), pruned: Vec::new(), frozen, kept_for_invariance: 0 };
    let body = p.regions(&f.body);
    let body = dce(body);
    let mut function = f.clone();
    function.body = body;
    let mut guard: Vec<(ConstRef, u32)> = p.guard.into_iter().collect();
    guard.sort();
    let insts_after = count(&function.body);
    Specialised { function, guard, reads: p.reads, folds: p.folds, pruned: p.pruned, kept_for_invariance: p.kept_for_invariance, insts_before: count(&f.body), insts_after }
}

/// What [`cut_outputs`] removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cut {
    pub function: Function,
    /// Exports dropped whole, and channels disabled in the ones kept.
    pub exports_dropped: usize,
    pub channels_dropped: usize,
    pub insts_before: usize,
    pub insts_after: usize,
}

/// Drops the parameter outputs no consumer reads (VS/MS → PS interface, T7), then the
/// code that only fed them. `read(target, channel)` says whether the paired stage reads
/// that channel (true for every non-parameter target: position, primitive, MRT...).
///
/// Assumes an [`Op::Export`]'s arg `c` is channel `c` (bit `c` of `en`). Obligation for
/// T4 (pipeline-level): every input the paired stage reads is in the kept set (a check on
/// its signature/loads), so the pair computes the same; the rest is effect-free DCE.
pub fn cut_outputs(f: &Function, read: &dyn Fn(crate::ir::ExpTarget, u8) -> bool) -> Cut {
    let mut function = f.clone();
    let (mut exports_dropped, mut channels_dropped) = (0, 0);
    let mut undef: Option<V> = None;
    fn walk(rs: &mut [Region], f: &mut Function, read: &dyn Fn(crate::ir::ExpTarget, u8) -> bool, undef: &mut Option<V>, ed: &mut usize, cd: &mut usize) {
        for r in rs.iter_mut() {
            match r {
                Region::Block(is) => {
                    let mut out = Vec::with_capacity(is.len());
                    for mut i in std::mem::take(is) {
                        if let Op::Export { target, en, compr, done, vm } = i.op {
                            let keep: u8 = (0..4u8).filter(|c| en & (1 << c) != 0 && read(target, *c)).fold(0, |m, c| m | (1 << c));
                            if keep == 0 && !done && !compr {
                                *ed += 1;
                                continue;
                            }
                            if keep != en && !compr {
                                *cd += (en & !keep).count_ones() as usize;
                                for c in 0..4usize {
                                    if keep & (1 << c) == 0 && c < i.args.len() {
                                        let u = *undef.get_or_insert_with(|| f.new_value(Ty::F32, crate::ir::Uniformity::Uniform));
                                        i.args[c] = u;
                                    }
                                }
                                i.op = Op::Export { target, en: keep, compr, done, vm };
                            }
                        }
                        out.push(i);
                    }
                    *is = out;
                }
                Region::If { then, els, .. } => {
                    walk(then, f, read, undef, ed, cd);
                    walk(els, f, read, undef, ed, cd);
                }
                Region::Loop(b) => walk(b, f, read, undef, ed, cd),
                _ => {}
            }
        }
    }
    let mut body = std::mem::take(&mut function.body);
    walk(&mut body, &mut function, read, &mut undef, &mut exports_dropped, &mut channels_dropped);
    if let Some(u) = undef {
        body.insert(0, Region::Block(vec![Inst { op: Op::Undef, ty: Ty::F32, dst: Some(u), args: Vec::new(), origin: Origin::NONE }]));
    }
    function.body = dce(body);
    let insts_after = count(&function.body);
    Cut { function, exports_dropped, channels_dropped, insts_before: count(&f.body), insts_after }
}

/// The certificate as text, one obligation per line, for T4's checker and for review.
pub fn certificate(s: &Specialised) -> String {
    let mut out = String::new();
    for (r, v) in &s.guard {
        out += &format!("guard {r:?} == {v:#010x}\n");
    }
    for r in &s.reads {
        out += &format!("read {} <- {:?} = {:x?}\n", r.value, r.from, r.bits);
    }
    for f in &s.folds {
        out += &format!("fold {} = {:?}:{} {:x?} -> {:x?}\n", f.value, f.op, f.ty, f.args, f.result);
    }
    for p in &s.pruned {
        out += &format!("prune if {} == {} (drops {} insts)\n", p.cond, p.taken, p.removed);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ExpTarget, Uniformity};

    struct B {
        f: Function,
    }

    impl B {
        fn new() -> B {
            B { f: Function::new(false) }
        }
        fn v(&mut self, ty: Ty) -> V {
            self.f.new_value(ty, Uniformity::Uniform)
        }
        fn inst(&mut self, op: Op, ty: Ty, args: Vec<V>) -> (V, Inst) {
            let d = self.v(ty);
            (d, Inst { op, ty, dst: Some(d), args, origin: Origin::NONE })
        }
        fn konst(&mut self, ty: Ty, x: u64) -> (V, Inst) {
            self.inst(Op::Const(vec![x]), ty, Vec::new())
        }
        fn input(&mut self, sgpr: u8) -> (V, Inst) {
            self.inst(Op::SysVal(SysVal::Input { reg: Reg::S(sgpr) }), Ty::I32, Vec::new())
        }
    }

    fn export(args: Vec<V>) -> Inst {
        Inst { op: Op::Export { target: ExpTarget(0), en: 1, compr: false, done: true, vm: false }, ty: Ty::VOID, dst: None, args, origin: Origin::NONE }
    }

    /// if ((s2 & 4) != 0) { x = a*b*b...; export x } else { export a }
    fn flag_program() -> (Function, V) {
        let mut b = B::new();
        let (s2, i0) = b.input(2);
        let (k4, i1) = b.konst(Ty::I32, 4);
        let (m, i2) = b.inst(Op::And, Ty::I32, vec![s2, k4]);
        let (z, i3) = b.konst(Ty::I32, 0);
        let (c, i4) = b.inst(Op::ICmp(Cc::Ne), Ty::I1, vec![m, z]);
        let (a, i5) = b.inst(Op::SysVal(SysVal::Input { reg: Reg::V(0) }), Ty::F32, Vec::new());
        let mut then = Vec::new();
        let mut x = a;
        for _ in 0..8 {
            let (y, i) = b.inst(Op::FMul, Ty::F32, vec![x, a]);
            then.push(i);
            x = y;
        }
        then.push(export(vec![x]));
        let els = vec![export(vec![a])];
        b.f.body = vec![
            Region::Block(vec![i0, i1, i2, i3, i4, i5]),
            Region::If { cond: c, then: vec![Region::Block(then)], els: vec![Region::Block(els)] },
        ];
        (b.f, s2)
    }

    #[test]
    fn user_data_flag_prunes_the_side_not_taken() {
        let (f, _) = flag_program();
        let key = Key(HashMap::from([(ConstRef::UserData { sgpr: 2 }, 0x0000_0001)]));
        let s = specialize(&f, &key, &NoViews);
        assert_eq!(s.guard, vec![(ConstRef::UserData { sgpr: 2 }, 1)]);
        assert_eq!(s.pruned.len(), 1);
        assert!(!s.pruned[0].taken);
        assert_eq!(s.pruned[0].removed, 9);
        // Only the input it exports and the export remain.
        assert_eq!(s.insts_after, 2, "{}", s.function);
        assert!(s.function.insts().iter().all(|i| !matches!(i.op, Op::FMul)));
    }

    #[test]
    fn taken_side_is_kept_whole() {
        let (f, _) = flag_program();
        let key = Key(HashMap::from([(ConstRef::UserData { sgpr: 2 }, 0xffff_ffff)]));
        let s = specialize(&f, &key, &NoViews);
        assert!(s.pruned[0].taken);
        assert_eq!(s.function.insts().iter().filter(|i| matches!(i.op, Op::FMul)).count(), 8);
        assert!(s.function.body.iter().all(|r| !matches!(r, Region::If { .. })));
    }

    #[test]
    fn unknown_inputs_change_nothing() {
        let (f, _) = flag_program();
        let key = Key(HashMap::from([(ConstRef::UserData { sgpr: 3 }, 7)]));
        let s = specialize(&f, &key, &NoViews);
        assert!(s.guard.is_empty() && s.folds.is_empty() && s.pruned.is_empty());
        assert_eq!(s.function, f);
    }

    struct OneView(V);
    impl Provenance for OneView {
        fn view(&self, _: &Function, desc: V) -> Option<(u8, u32)> {
            (desc == self.0).then_some((1, 5))
        }
    }

    #[test]
    fn constant_view_dwords_fold_through_signed_compare_and_select() {
        let mut b = B::new();
        let (desc, i0) = b.inst(Op::SysVal(SysVal::Input { reg: Reg::S(4) }), Ty::v(Scalar::I32, 4), Vec::new());
        let (off, i1) = b.konst(Ty::I32, 16);
        let (ld, i2) = b.inst(Op::Load { space: Space::ScalarBuffer, name: "s_buffer_load_dwordx2", addr: crate::ir::Addr { offset: 8, idxen: false, offen: false }, format: None, glc: false, slc: false, dlc: false }, Ty::v(Scalar::I32, 2), vec![desc, off]);
        let (e1, i3) = b.inst(Op::Extract(1), Ty::I32, vec![ld]);
        let (zero, i4) = b.konst(Ty::I32, 0);
        let (neg, i5) = b.inst(Op::ICmp(Cc::SLt), Ty::I1, vec![e1, zero]);
        let (seven, i6) = b.konst(Ty::I32, 7);
        let (nine, i7) = b.konst(Ty::I32, 9);
        let (sel, i8) = b.inst(Op::Select, Ty::I32, vec![neg, seven, nine]);
        let mut f = b.f;
        f.body = vec![Region::Block(vec![i0, i1, i2, i3, i4, i5, i6, i7, i8, export(vec![sel])])];
        let key = Key(HashMap::from([
            (ConstRef::View { slot: 1, entry: 5, byte: 24 }, 0),
            (ConstRef::View { slot: 1, entry: 5, byte: 28 }, 0x8000_0000),
        ]));
        let s = specialize(&f, &key, &OneView(desc));
        assert_eq!(s.guard.len(), 2);
        assert_eq!(s.reads.len(), 1);
        let last = s.function.insts().into_iter().find(|i| i.dst == Some(sel)).unwrap().clone();
        assert_eq!(last.op, Op::Const(vec![7]), "{}", s.function);
        // The load, the descriptor input and every intermediate are dead.
        assert_eq!(s.insts_after, 2, "{}", s.function);
        assert!(certificate(&s).contains("guard View { slot: 1, entry: 5, byte: 28 } == 0x80000000"));
    }

    #[test]
    fn a_missing_dword_keeps_the_load() {
        let mut b = B::new();
        let (desc, i0) = b.inst(Op::SysVal(SysVal::Input { reg: Reg::S(4) }), Ty::v(Scalar::I32, 4), Vec::new());
        let (off, i1) = b.konst(Ty::I32, 0);
        let (ld, i2) = b.inst(Op::Load { space: Space::ScalarBuffer, name: "s_buffer_load_dwordx2", addr: crate::ir::Addr { offset: 8, idxen: false, offen: false }, format: None, glc: false, slc: false, dlc: false }, Ty::v(Scalar::I32, 2), vec![desc, off]);
        let mut f = b.f;
        f.body = vec![Region::Block(vec![i0, i1, i2, export(vec![ld])])];
        let key = Key(HashMap::from([(ConstRef::View { slot: 1, entry: 5, byte: 0 }, 1)]));
        let s = specialize(&f, &key, &OneView(desc));
        assert!(s.guard.is_empty() && s.reads.is_empty());
        assert_eq!(s.function, f);
    }

    #[test]
    fn loop_exit_under_constant_if_is_spliced() {
        let mut b = B::new();
        let (s0, i0) = b.input(0);
        let (one, i1) = b.konst(Ty::I32, 1);
        let (c, i2) = b.inst(Op::ICmp(Cc::Eq), Ty::I1, vec![s0, one]);
        let body = vec![
            Region::Block(vec![export(vec![s0])]),
            Region::If { cond: c, then: vec![Region::Break], els: vec![Region::Continue] },
        ];
        let mut f = b.f;
        f.body = vec![Region::Block(vec![i0, i1, i2]), Region::Loop(body)];
        let s = specialize(&f, &Key(HashMap::from([(ConstRef::UserData { sgpr: 0 }, 1)])), &NoViews);
        let Region::Loop(lb) = s.function.body.last().unwrap() else { panic!("{}", s.function) };
        assert_eq!(lb.last(), Some(&Region::Break));
    }

    #[test]
    fn unread_parameter_channels_and_their_code_are_cut() {
        let mut b = B::new();
        let (a, i0) = b.inst(Op::SysVal(SysVal::Input { reg: Reg::V(0) }), Ty::F32, Vec::new());
        let (sq, i1) = b.inst(Op::FMul, Ty::F32, vec![a, a]);
        let (cu, i2) = b.inst(Op::FMul, Ty::F32, vec![sq, a]);
        let exp = |target: u8, en: u8, done: bool, args: Vec<V>| Inst {
            op: Op::Export { target: ExpTarget(target), en, compr: false, done, vm: false },
            ty: Ty::VOID,
            dst: None,
            args,
            origin: Origin::NONE,
        };
        let mut f = b.f;
        f.body = vec![Region::Block(vec![i0, i1, i2, exp(12, 1, false, vec![a]), exp(32, 3, false, vec![a, cu]), exp(33, 1, true, vec![sq])])];
        // The pixel stage reads param 32 channel 0 only; param 33 not at all (but it is the
        // `done` export, kept with its channel disabled).
        let c = cut_outputs(&f, &|t, ch| t.0 < 32 || (t.0 == 32 && ch == 0));
        assert_eq!(c.channels_dropped, 2);
        assert!(c.function.insts().iter().all(|i| !matches!(i.op, Op::FMul)), "{}", c.function);
    }

    #[test]
    fn invariant_slice_is_never_folded_or_pruned() {
        let mut b = B::new();
        let (s0, i0) = b.input(0);
        let (one, i1) = b.konst(Ty::I32, 1);
        let (c, i2) = b.inst(Op::ICmp(Cc::Eq), Ty::I1, vec![s0, one]);
        let (sum, i3) = b.inst(Op::IAdd, Ty::I32, vec![s0, one]);
        let (pos, i4) = b.inst(Op::Bitcast, Ty::F32, vec![sum]);
        let (a, i5) = b.inst(Op::SysVal(SysVal::Input { reg: Reg::V(0) }), Ty::F32, Vec::new());
        let (sq, i6) = b.inst(Op::FMul, Ty::F32, vec![a, a]);
        let exp = |target: u8, args: Vec<V>| Inst {
            op: Op::Export { target: ExpTarget(target), en: 1, compr: false, done: false, vm: false },
            ty: Ty::VOID,
            dst: None,
            args,
            origin: Origin::NONE,
        };
        let mut f = b.f;
        // Position = bitcast(s0 + 1) under `if (s0 == 1)`; a parameter export in another
        // constant branch next to it.
        f.body = vec![
            Region::Block(vec![i0, i1, i2, i3, i4, i5, i6]),
            Region::If { cond: c, then: vec![Region::Block(vec![exp(12, vec![pos])])], els: vec![] },
            Region::If { cond: c, then: vec![Region::Block(vec![exp(32, vec![sq])])], els: vec![Region::Block(vec![exp(32, vec![a])])] },
        ];
        let slice = invariant_slice(&f);
        assert!(slice.contains(&pos) && slice.contains(&sum) && slice.contains(&c) && slice.contains(&s0));
        assert!(!slice.contains(&sq));
        let s = specialize(&f, &Key(HashMap::from([(ConstRef::UserData { sgpr: 0 }, 1)])), &NoViews);
        // The position branch stays, with its computation as it was; the parameter branch
        // is resolved.
        assert_eq!(s.kept_for_invariance, 1);
        assert_eq!(s.pruned.len(), 1);
        let kept: Vec<&Inst> = s.function.insts();
        assert!(kept.iter().any(|i| i.dst == Some(sum) && i.op == Op::IAdd), "{}", s.function);
        assert!(kept.iter().any(|i| i.dst == Some(pos) && i.op == Op::Bitcast));
        assert!(kept.iter().any(|i| i.dst == Some(c) && matches!(i.op, Op::ICmp(_))));
        // Slice values may be evaluated (obligations for the prune) but stay instructions.
        assert!(s.function.insts().iter().all(|i| !(i.dst.is_some_and(|d| slice.contains(&d)) && matches!(i.op, Op::Const(_)) && f.insts().iter().any(|o| o.dst == i.dst && !matches!(o.op, Op::Const(_))))));
        // cut_outputs leaves every slice instruction in place.
        let cut = cut_outputs(&f, &|t, _| t.0 != 32);
        for v in [s0, sum, pos, c] {
            assert!(cut.function.insts().iter().any(|i| i.dst == Some(v)));
        }
    }

    #[test]
    fn eval_is_bit_exact_at_the_edges() {
        let i32t = Ty::I32;
        let e = |op: Op, a: u64, b: u64| eval(&op, i32t, &[i32t, i32t], &[vec![a], vec![b]]).unwrap()[0];
        assert_eq!(e(Op::IAdd, 0xffff_ffff, 1), 0);
        assert_eq!(e(Op::Shl, 1, 33), 2, "shift amount masked to width - 1");
        assert_eq!(e(Op::AShr, 0x8000_0000, 31), 0xffff_ffff);
        assert_eq!(e(Op::LShr, 0x8000_0000, 31), 1);
        assert_eq!(e(Op::IMin { signed: true }, 0xffff_ffff, 0), 0xffff_ffff);
        assert_eq!(e(Op::IMin { signed: false }, 0xffff_ffff, 0), 0);
        assert_eq!(eval(&Op::FAdd, Ty::F32, &[Ty::F32, Ty::F32], &[vec![0], vec![0]]), None, "no float folds");
        let bc = eval(&Op::Bitcast, Ty::v(Scalar::I16, 2), &[Ty::I32], &[vec![0x1234_5678]]).unwrap();
        assert_eq!(bc, vec![0x5678, 0x1234]);
    }
}
