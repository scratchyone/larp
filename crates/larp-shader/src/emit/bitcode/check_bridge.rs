//! What larp-decomp's checker (`check`) asks of two modules: differential
//! runs on the interpreter ([`differential`]) and the SMT proof
//! ([`super::smt`]). The reference module is the one today's translation
//! makes; the candidate is the lifted one.

use super::Module;
use super::interp::{self, Record, Semantics};

/// Seeds and block limit of a differential check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    pub seeds: u64,
    pub limit: usize,
}

impl Default for Plan {
    fn default() -> Self {
        Plan { seeds: 32, limit: 100_000 }
    }
}

/// What the differential runs found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Diff {
    /// Every run of both finished with the same effects; `runs` per module.
    Same { runs: u64 },
    /// A run whose effects differ.
    Differ { seed: u64, mode: String, what: String },
    /// A run that did not finish or divided by zero: no evidence either way.
    Inconclusive { seed: u64, mode: String, why: String },
}

/// The modes every seed runs in: both f32 denormal modes; plain and
/// edge-biased made-up values; full-width, byte-wide and one-bit values
/// (flags, lane indices and EXEC-like masks both ways).
pub(crate) fn modes() -> Vec<(String, Semantics, u64)> {
    let mut out = Vec::new();
    for ftz in [false, true] {
        for edge in [false, true] {
            for narrow in [!0u64, 0xff, 1] {
                let sem = Semantics { strict: true, ftz, edge };
                out.push((format!("ftz={ftz} edge={edge} narrow={narrow:#x}"), sem, narrow));
            }
        }
    }
    out
}

/// What of a record two equivalent modules share: the effects in order,
/// the final memory, and what each lane gives the others, in order.
fn observed(r: &Record) -> (&[(u64, Vec<u64>)], Vec<&Vec<u64>>) {
    (&r.effects, r.lanes.iter().map(|(_, a)| a).collect())
}

/// Runs `reference` and `candidate` on the same made-up inputs in every
/// mode of [`modes`] for `plan.seeds` seeds, with [`Semantics::strict`].
pub(crate) fn differential(reference: &Module, candidate: &Module, plan: Plan) -> Diff {
    let mut runs = 0;
    for (mode, sem, narrow) in modes() {
        for seed in 0..plan.seeds {
            let a = interp::run_sem(reference, seed, plan.limit, narrow, sem);
            let b = interp::run_sem(candidate, seed, plan.limit, narrow, sem);
            if !a.finished || !b.finished {
                return Diff::Inconclusive { seed, mode, why: "block limit".into() };
            }
            if !a.zero_divisions.is_empty() || !b.zero_divisions.is_empty() {
                return Diff::Inconclusive { seed, mode, why: "integer division by zero".into() };
            }
            if observed(&a) != observed(&b) {
                let what = first_difference(&a, &b);
                return Diff::Differ { seed, mode, what };
            }
            runs += 1;
        }
    }
    Diff::Same { runs }
}

fn first_difference(a: &Record, b: &Record) -> String {
    for (k, (x, y)) in a.effects.iter().zip(&b.effects).enumerate() {
        if x != y {
            return format!("effect {k}: {x:x?} against {y:x?}");
        }
    }
    if a.effects.len() != b.effects.len() {
        return format!("{} effects against {}", a.effects.len(), b.effects.len());
    }
    "lane reads differ".into()
}

/// Instructions in `m` (for budgets and reports).
pub(crate) fn instructions(m: &Module) -> usize {
    m.insts.len()
}

/// A copy of the module a translation made, kept to check a rewrite of it against.
#[cfg(feature = "decomp")]
#[derive(Clone)]
pub struct Kept(Module);

#[cfg(feature = "decomp")]
impl std::fmt::Debug for Kept {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Kept({} instructions)", self.0.insts.len())
    }
}

#[cfg(feature = "decomp")]
impl Kept {
    /// The module as it is now.
    pub fn of(bridge: &super::bridge::Bridge<'_>) -> Kept {
        Kept(bridge.module().clone())
    }
    pub fn instructions(&self) -> usize {
        instructions(&self.0)
    }
}

/// The SMT proof of `candidate` against `reference` in both f32 denormal
/// modes ([`super::smt::prove`]), each with `timeout_ms`.
#[cfg(feature = "decomp")]
pub fn prove_kept(reference: &Kept, candidate: &Kept, timeout_ms: u64) -> [super::smt::Smt; 2] {
    use super::smt::{Denorm, prove};
    [
        prove(&reference.0, &candidate.0, Denorm::Preserve, timeout_ms),
        prove(&reference.0, &candidate.0, Denorm::FlushToZero, timeout_ms),
    ]
}

/// [`differential`] of two kept modules.
#[cfg(feature = "decomp")]
pub fn differential_kept(reference: &Kept, candidate: &Kept, plan: Plan) -> Diff {
    differential(&reference.0, &candidate.0, plan)
}

/// The module's interface as text: its named metadata (entry point,
/// signatures, resources, shader flags, numthreads), with every value named
/// by what it is rather than by its index, and the type of each global.
pub(crate) fn interface(m: &Module) -> String {
    use super::{Const, MdDef, TypeDef};
    use std::fmt::Write as _;
    fn ty(m: &Module, t: super::Ty, out: &mut String) {
        match &m.types[t.0 as usize] {
            TypeDef::Struct(n, f) => {
                let _ = write!(out, "{{{n:?}");
                for &x in f {
                    out.push(' ');
                    ty(m, x, out);
                }
                out.push('}');
            }
            TypeDef::Array(n, e) => {
                let _ = write!(out, "[{n} x ");
                ty(m, *e, out);
                out.push(']');
            }
            TypeDef::Ptr(p, s) => {
                ty(m, *p, out);
                let _ = write!(out, " addrspace({s})*");
            }
            TypeDef::Func(r, a) => {
                ty(m, *r, out);
                out.push('(');
                for &x in a {
                    ty(m, x, out);
                    out.push(',');
                }
                out.push(')');
            }
            d => {
                let _ = write!(out, "{d:?}");
            }
        }
    }
    fn konst(m: &Module, c: u32, out: &mut String) {
        let (t, k) = &m.consts[c as usize];
        ty(m, *t, out);
        match k {
            Const::Aggregate(xs) => {
                out.push('<');
                for &x in xs {
                    konst(m, x, out);
                    out.push(',');
                }
                out.push('>');
            }
            k => {
                let _ = write!(out, " {k:?}");
            }
        }
    }
    fn md(m: &Module, k: super::Md, depth: u32, out: &mut String) {
        if depth > 64 {
            out.push_str("...");
            return;
        }
        match &m.mds[k.0 as usize] {
            MdDef::Str(s) => {
                let _ = write!(out, "!{s:?}");
            }
            MdDef::Value(t, v) => {
                ty(m, *t, out);
                out.push(' ');
                match v {
                    super::V::Func(f) => out.push_str(&m.funcs[*f as usize].name),
                    super::V::Global(g) => out.push_str(&m.globals[*g as usize].name),
                    super::V::Const(c) => konst(m, *c, out),
                    super::V::Inst(i) => {
                        let _ = write!(out, "%inst{i}");
                    }
                }
            }
            MdDef::Node(xs) => {
                out.push_str("!{");
                for x in xs {
                    match x {
                        Some(x) => md(m, *x, depth + 1, out),
                        None => out.push_str("null"),
                    }
                    out.push_str(", ");
                }
                out.push('}');
            }
        }
    }
    let mut out = String::new();
    for (name, nodes) in &m.named {
        let _ = write!(out, "!{name} = ");
        for &n in nodes {
            md(m, n, 0, &mut out);
            out.push(' ');
        }
        out.push('\n');
    }
    for g in &m.globals {
        let _ = write!(out, "@{} space {} : ", g.name, g.space);
        ty(m, g.ty, &mut out);
        if let Some(i) = g.init {
            out.push_str(" = ");
            konst(m, i, &mut out);
        }
        out.push('\n');
    }
    out
}

#[cfg(feature = "decomp")]
impl Kept {
    /// [`interface`] of the kept module.
    pub fn interface(&self) -> String {
        interface(&self.0)
    }
}

/// Region certificates (`smt::Region`) of `candidate` against `reference`,
/// re-checked here: the same code outside the regions, and each region's
/// roots equal for all values of its leaves, in both f32 denormal modes.
#[cfg(feature = "decomp")]
pub fn prove_regions_kept(reference: &Kept, candidate: &Kept, regions: &[super::smt::Region], timeout_ms: u64) -> [super::smt::Smt; 2] {
    use super::smt::{Denorm, prove_regions};
    [
        prove_regions(&reference.0, &candidate.0, regions, Denorm::Preserve, timeout_ms),
        prove_regions(&reference.0, &candidate.0, regions, Denorm::FlushToZero, timeout_ms),
    ]
}
