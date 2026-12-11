//! What larp-decomp's checker (`check`) asks of two modules: differential
//! runs on the interpreter ([`differential`]) and the SMT proof
//! ([`super::smt`]). The reference module is the one today's translation
//! makes; the candidate is the lifted one.

use super::Module;
use super::interp::{self, Record, Semantics};
pub use super::interp::{Captured, ResKey};

/// Seeds and block limit of a differential check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    pub seeds: u64,
    pub limit: usize,
    /// Wall-clock milliseconds for all runs of one shader: past it the check
    /// stops as [`Diff::Inconclusive`] (never a pass).
    pub budget_ms: u64,
}

impl Default for Plan {
    fn default() -> Self {
        Plan { seeds: 32, limit: 100_000, budget_ms: 60_000 }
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

/// [`differential`] on recorded frame inputs: every set in `caps` × every
/// seed of `plan` × both f32 denormal modes, values the capture does not
/// cover made up as usual (edge-biased half the runs). `Same` only when
/// every run of both finished with the same effects.
pub(crate) fn differential_captured(reference: &Module, candidate: &Module, plan: Plan, caps: &[Captured]) -> Diff {
    let mut runs = 0;
    let start = std::time::Instant::now();
    for (n, cap) in caps.iter().enumerate() {
        for ftz in [false, true] {
            for edge in [false, true] {
                let sem = Semantics { strict: true, ftz, edge };
                let mode = format!("captured set {n} ftz={ftz} edge={edge}");
                for seed in 0..plan.seeds {
                    if start.elapsed().as_millis() as u64 > plan.budget_ms {
                        return Diff::Inconclusive { seed, mode, why: "time budget".into() };
                    }
                    let a = interp::run_captured(reference, seed, plan.limit, !0, sem, cap);
                    let b = interp::run_captured(candidate, seed, plan.limit, !0, sem, cap);
                    if !a.finished || !b.finished {
                        return Diff::Inconclusive { seed, mode, why: "block limit".into() };
                    }
                    if a.effects != b.effects {
                        let what = first_difference(&a, &b);
                        return Diff::Differ { seed, mode, what };
                    }
                    if observed(&a) != observed(&b) {
                        return Diff::Inconclusive { seed, mode, why: "wave reads differ".into() };
                    }
                    runs += 1;
                }
            }
        }
    }
    Diff::Same { runs }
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
            if a.effects != b.effects {
                let what = first_difference(&a, &b);
                return Diff::Differ { seed, mode, what };
            }
            if observed(&a) != observed(&b) {
                // the same effects, but other wave reads (one CSE'd, say): a
                // single-thread run cannot tell whether the other lanes still
                // see the same, so this is no evidence either way
                return Diff::Inconclusive { seed, mode, why: "wave reads differ".into() };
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
    pub(crate) fn module(&self) -> &Module {
        &self.0
    }
}

/// The SMT proof of `candidate` against `reference` in every f32 denormal
/// behaviour (`smt::DENORMS`) ([`super::smt::prove`]), each with `timeout_ms`.
#[cfg(feature = "decomp")]
pub fn prove_kept(reference: &Kept, candidate: &Kept, timeout_ms: u64) -> Vec<super::smt::Smt> {
    super::smt::DENORMS.iter().map(|&d| super::smt::prove(&reference.0, &candidate.0, d, timeout_ms)).collect()
}

/// [`differential_captured`] of two kept modules.
#[cfg(feature = "decomp")]
pub fn differential_captured_kept(reference: &Kept, candidate: &Kept, plan: Plan, caps: &[Captured]) -> Diff {
    differential_captured(&reference.0, &candidate.0, plan, caps)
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
            if name == "dx.entryPoints"
                && let MdDef::Node(ops) = &m.mds[n.0 as usize]
            {
                // the entry: every operand as is but the shader flags, which
                // [`shader_flags`] gives (a candidate may drop features it no
                // longer uses)
                out.push_str("entry{");
                for (k, op) in ops.iter().enumerate() {
                    match op {
                        Some(x) if k == 4 => props_without_flags(m, *x, &mut out, md),
                        Some(x) => md(m, *x, 0, &mut out),
                        None => out.push_str("null"),
                    }
                    out.push_str(", ");
                }
                out.push('}');
            } else {
                md(m, n, 0, &mut out);
            }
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

type MdPrint = fn(&Module, super::Md, u32, &mut String);

/// An entry's properties (tag, value pairs) but the shader flags (tag 0).
fn props_without_flags(m: &Module, props: super::Md, out: &mut String, md: MdPrint) {
    let super::MdDef::Node(xs) = &m.mds[props.0 as usize] else {
        md(m, props, 0, out);
        return;
    };
    out.push_str("props{");
    let mut k = 0;
    while k < xs.len() {
        let tag = xs[k].and_then(|t| md_int(m, t));
        if tag == Some(0) {
            k += 2;
            continue;
        }
        match xs[k] {
            Some(x) => md(m, x, 0, out),
            None => out.push_str("null"),
        }
        out.push_str(", ");
        k += 1;
    }
    out.push('}');
}

fn md_int(m: &Module, k: super::Md) -> Option<i64> {
    match &m.mds[k.0 as usize] {
        super::MdDef::Value(_, v) => m.int_value(*v),
        _ => None,
    }
}

/// The shader flags the entry point declares (property tag 0), 0 if none.
pub(crate) fn shader_flags(m: &Module) -> u64 {
    for (name, nodes) in &m.named {
        if name != "dx.entryPoints" {
            continue;
        }
        for &n in nodes {
            let super::MdDef::Node(ops) = &m.mds[n.0 as usize] else { continue };
            let Some(Some(props)) = ops.get(4) else { continue };
            let super::MdDef::Node(xs) = &m.mds[props.0 as usize] else { continue };
            for pair in xs.chunks(2) {
                if pair[0].and_then(|t| md_int(m, t)) == Some(0) {
                    return pair.get(1).copied().flatten().and_then(|v| md_int(m, v)).unwrap_or(0) as u64;
                }
            }
        }
    }
    0
}

/// The branch conditions that decide whether, and with which incoming values,
/// the slice of `roots` runs: the closure of the data slice under control
/// dependence (Ferrante-Ottenstein-Warren, from post-dominators with one
/// virtual exit after every `ret`). A slice instruction in block B adds the
/// condition of every branch B is control dependent on; a slice phi in block
/// J adds the condition of each predecessor's branch (which edge reaches J)
/// and that predecessor's own control dependences. Every other branch only
/// steers code outside the slice, which cannot change a slice value. When a
/// block cannot reach a `ret` (no post-dominator), every condition counts.
fn control_slice(m: &Module, roots: &[super::V]) -> Vec<super::V> {
    use super::{Op, Term, V};
    let n = m.blocks.len();
    let succs = |b: usize| -> Vec<usize> {
        match m.blocks[b].term {
            Some(Term::Br(t)) => vec![t],
            Some(Term::CondBr(_, t, f)) => vec![t, f],
            _ => Vec::new(),
        }
    };
    let all_conds = || -> Vec<V> {
        m.blocks.iter().filter_map(|b| if let Some(Term::CondBr(c, ..)) = b.term { Some(c) } else { None }).collect()
    };
    // post-dominator sets over blocks plus a virtual exit `n`
    let exit = n;
    let full: Vec<bool> = vec![true; n + 1];
    let mut pdom: Vec<Vec<bool>> = (0..=n).map(|b| if b == exit { (0..=n).map(|k| k == exit).collect() } else { full.clone() }).collect();
    let next = |b: usize| -> Vec<usize> {
        let mut v = succs(b);
        if matches!(m.blocks[b].term, Some(Term::Ret)) {
            v.push(exit);
        }
        v
    };
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let ss = next(b);
            let mut new: Vec<bool> = if ss.is_empty() {
                vec![false; n + 1]
            } else {
                let mut acc = full.clone();
                for &s in &ss {
                    for k in 0..=n {
                        acc[k] &= pdom[s][k];
                    }
                }
                acc
            };
            new[b] = true;
            if new != pdom[b] {
                pdom[b] = new;
                changed = true;
            }
        }
    }
    // a block that cannot reach a `ret` has no post-dominators: be conservative
    let mut reaches = vec![false; n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..n {
            if !reaches[b] && next(b).iter().any(|&s| s == exit || reaches[s]) {
                reaches[b] = true;
                changed = true;
            }
        }
    }
    if (0..n).any(|b| !reaches[b] && (b == 0 || !m.blocks[b].body.is_empty() || !m.blocks[b].phis.is_empty())) {
        return all_conds();
    }
    // B control dependent on the branch of A: A -> S, B pdom S, B not strictly pdom A
    let cdep = |b: usize| -> Vec<usize> {
        (0..n)
            .filter(|&a| {
                matches!(m.blocks[a].term, Some(Term::CondBr(..)))
                    && succs(a).iter().any(|&s| pdom[s][b])
                    && !(pdom[a][b] && a != b)
            })
            .collect()
    };
    let mut block_of = vec![usize::MAX; m.insts.len()];
    for (b, blk) in m.blocks.iter().enumerate() {
        for &i in blk.phis.iter().chain(&blk.body) {
            block_of[i as usize] = b;
        }
    }
    let mut seen_inst = vec![false; m.insts.len()];
    let mut seen_block = vec![false; n];
    let mut conds: Vec<(usize, V)> = Vec::new();
    let mut seen_cond = std::collections::HashSet::new();
    let mut work: Vec<V> = roots.to_vec();
    let mut blocks_todo: Vec<usize> = Vec::new();
    loop {
        if let Some(v) = work.pop() {
            let V::Inst(i) = v else { continue };
            if std::mem::replace(&mut seen_inst[i as usize], true) {
                continue;
            }
            let b = block_of[i as usize];
            if b == usize::MAX {
                continue;
            }
            blocks_todo.push(b);
            match &m.insts[i as usize].op {
                Op::Phi(xs) => {
                    for (x, p) in xs {
                        work.push(*x);
                        blocks_todo.push(*p);
                        if let Some(Term::CondBr(c, ..)) = m.blocks[*p].term
                            && seen_cond.insert(*p)
                        {
                            conds.push((*p, c));
                            work.push(c);
                        }
                    }
                }
                Op::Bin(_, a, c) | Op::Cmp(_, a, c) | Op::Store(a, c) | Op::AtomicRmw(_, a, c) => work.extend([*a, *c]),
                Op::Cast(_, a) | Op::Extract(a, _) | Op::Load(a) => work.push(*a),
                Op::Select(a, b2, c) | Op::CmpXchg(a, b2, c) => work.extend([*a, *b2, *c]),
                Op::Call(_, xs) => work.extend(xs.iter().copied()),
                Op::Gep(_, a, xs) => {
                    work.push(*a);
                    work.extend(xs.iter().copied());
                }
            }
            continue;
        }
        let Some(b) = blocks_todo.pop() else { break };
        if std::mem::replace(&mut seen_block[b], true) {
            continue;
        }
        for a in cdep(b) {
            if let Some(Term::CondBr(c, ..)) = m.blocks[a].term
                && seen_cond.insert(a)
            {
                conds.push((a, c));
                work.push(c);
            }
            blocks_todo.push(a);
        }
    }
    conds.sort_by_key(|&(a, _)| a);
    conds.into_iter().map(|(_, c)| c).collect()
}

#[cfg(feature = "decomp")]
impl Kept {
    /// [`shader_flags`] of the kept module.
    pub fn shader_flags(&self) -> u64 {
        shader_flags(&self.0)
    }
    /// [`interface`] of the kept module.
    pub fn interface(&self) -> String {
        interface(&self.0)
    }
}

/// Region certificates (`smt::Region`) of `candidate` against `reference`,
/// re-checked here: the same code outside the regions, and each region's
/// roots equal for all values of its leaves, in both f32 denormal modes.
#[cfg(feature = "decomp")]
pub fn prove_regions_kept(reference: &Kept, candidate: &Kept, regions: &[super::smt::Region], timeout_ms: u64) -> Vec<super::smt::Smt> {
    super::smt::DENORMS
        .iter()
        .map(|&d| super::smt::prove_regions(&reference.0, &candidate.0, regions, d, timeout_ms))
        .collect()
}

/// Output signature ids whose values other pipelines must reproduce bit for
/// bit: SV_Position (3), SV_ClipDistance (6), SV_CullDistance (7), SV_Depth
/// and its bounded forms (17-19).
fn invariant_outputs(m: &Module) -> Vec<u64> {
    use super::MdDef;
    let node = |k: super::Md| match &m.mds[k.0 as usize] {
        MdDef::Node(xs) => Some(xs.clone()),
        _ => None,
    };
    let int = |k: Option<super::Md>| match k.map(|k| &m.mds[k.0 as usize]) {
        Some(MdDef::Value(_, v)) => m.int_value(*v).map(|x| x as u64),
        _ => None,
    };
    let mut out = Vec::new();
    for (name, nodes) in &m.named {
        if name != "dx.entryPoints" {
            continue;
        }
        for &entry in nodes {
            let Some(entry) = node(entry) else { continue };
            let Some(Some(sigs)) = entry.get(2) else { continue };
            let Some(sigs) = node(*sigs) else { continue };
            let Some(Some(outputs)) = sigs.get(1) else { continue };
            for e in node(*outputs).unwrap_or_default().into_iter().flatten() {
                let Some(e) = node(e) else { continue };
                if let (Some(id), Some(kind)) = (int(e.first().copied().flatten()), int(e.get(3).copied().flatten()))
                    && matches!(kind, 3 | 6 | 7 | 17..=19)
                {
                    out.push(id);
                }
            }
        }
    }
    out
}

/// The code that makes the invariant outputs ([`invariant_outputs`]) and
/// every branch condition, printed as a DAG with values named by what they
/// are: two modules print the same text exactly when the driver is handed
/// the same instructions, in the same order and with the same operands, for
/// those values. Empty when the program writes none.
pub(crate) fn invariant_slice(m: &Module) -> String {
    invariant_slice_for(m, &invariant_outputs(m))
}

/// [`invariant_slice`] with the invariant output ids given (from the
/// container's signature when the module has no signature metadata yet;
/// `u64::MAX`: every output).
pub(crate) fn invariant_slice_for(m: &Module, given: &[u64]) -> String {
    use super::{Op, V};
    use std::collections::HashMap;
    use std::fmt::Write as _;
    let mut ids = invariant_outputs(m);
    ids.extend_from_slice(given);
    let store = |name: &str| {
        name.starts_with("dx.op.storeOutput") || name.starts_with("dx.op.storeVertexOutput") || name.starts_with("dx.op.storePrimitiveOutput")
    };
    let mut roots: Vec<V> = Vec::new();
    let placed = m.blocks.iter().flat_map(|b| b.phis.iter().chain(&b.body)).copied();
    for i in placed {
        let inst = &m.insts[i as usize];
        if let Op::Call(f, args) = &inst.op
            && m.funcs.get(*f as usize).is_some_and(|f| store(&f.name))
            && (ids.contains(&u64::MAX) || args.get(1).and_then(|&a| m.int_value(a)).is_some_and(|id| ids.contains(&(id as u64))))
        {
            roots.push(V::Inst(i));
        }
        // which pixels survive (discard, coverage) is shared with a depth
        // prepass of the same draw as much as the depth is
        if let Op::Call(f, _) = &inst.op
            && m.funcs.get(*f as usize).is_some_and(|f| f.name.starts_with("dx.op.discard") || f.name.starts_with("dx.op.storeCoverage"))
        {
            roots.push(V::Inst(i));
        }
    }
    if roots.is_empty() {
        return String::new();
    }
    roots.extend(control_slice(m, &roots));
    // Each root printed as its canonical form: a 128-bit structural hash of
    // the operation, its type and its operands' forms, so two modules print
    // the same text exactly when the slice hands the driver the same
    // instructions on the same operands. Block layout is not part of it: a
    // phi is the multiset of its incoming forms (which edge selects which
    // value is pinned by the selecting conditions, themselves roots here,
    // and by the separate proof that the values are equal); the roots are a
    // sorted multiset too.
    let operands = |i: u32| -> Vec<V> {
        match &m.insts[i as usize].op {
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => vec![*a, *b],
            Op::Cast(_, a) | Op::Extract(a, _) | Op::Load(a) => vec![*a],
            Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => vec![*a, *b, *c],
            Op::Call(_, xs) => xs.clone(),
            Op::Phi(xs) => xs.iter().map(|(v, _)| *v).collect(),
            Op::Gep(_, a, xs) => std::iter::once(*a).chain(xs.iter().copied()).collect(),
        }
    };
    let head = |i: u32| -> String {
        let inst = &m.insts[i as usize];
        let mut h = match &inst.op {
            Op::Call(f, _) => format!("call {}", m.funcs.get(*f as usize).map_or("?", |f| f.name.as_str())),
            Op::Bin(o, ..) => format!("bin {o:?}"),
            Op::AtomicRmw(o, ..) => format!("atomic {o:?}"),
            Op::Cmp(p, ..) => format!("cmp {p}"),
            Op::Cast(c, _) => format!("cast {c:?}"),
            Op::Extract(_, k) => format!("extract {k}"),
            Op::Gep(t, ..) => format!("gep {:?}", m.types[t.0 as usize]),
            Op::Phi(_) => "phi".into(),
            other => format!("{other:?}").split('(').next().unwrap_or("").to_string(),
        };
        let _ = write!(h, " : {:?}", m.types[inst.ty.0 as usize]);
        h
    };
    fn h128(s: &str) -> u128 {
        let mut a: u64 = 0xcbf2_9ce4_8422_2325;
        let mut b: u64 = 0x9e37_79b9_7f4a_7c15;
        for &x in s.as_bytes() {
            a = (a ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
            b = (b ^ u64::from(x)).wrapping_mul(0xbf58_476d_1ce4_e5b9).rotate_left(17);
        }
        (u128::from(a) << 64) | u128::from(b)
    }
    // Canonical forms of the slice as a rooted graph, cycles included (loop
    // phis): a depth-first unfolding in which an operand already on the
    // current path is written `back(d)`, d the distance up the path to it (a
    // de Bruijn index, so independent of instruction numbering and block
    // layout). Operands are visited in their fixed order; a phi's incomings
    // are sorted by their forms. A form whose back references all stay inside
    // its own subtree does not depend on the path it was reached by and is
    // memoised; the others are recomputed per path. Past a work budget the
    // form is a token unique to this call, so the two slices differ (fail
    // closed).
    struct Canon<'m, H: Fn(u32) -> String, O: Fn(u32) -> Vec<V>> {
        m: &'m Module,
        head: H,
        operands: O,
        memo: HashMap<u32, u128>,
        path: Vec<u32>,
        budget: usize,
        over: bool,
    }
    impl<H: Fn(u32) -> String, O: Fn(u32) -> Vec<V>> Canon<'_, H, O> {
        /// The form of `v` and the lowest path index its back references reach.
        fn form(&mut self, v: V) -> (String, usize) {
            let m = self.m;
            let i = match v {
                V::Inst(k) => k,
                V::Const(c) => return (format!("k{:?}", m.consts[c as usize]), usize::MAX),
                V::Func(f) => return (format!("fn {}", m.funcs[f as usize].name), usize::MAX),
                V::Global(g) => return (format!("g {}", m.globals[g as usize].name), usize::MAX),
            };
            if let Some(at) = self.path.iter().rposition(|&p| p == i) {
                return (format!("back({})", self.path.len() - at), at);
            }
            if let Some(f) = self.memo.get(&i) {
                return (format!("{f:032x}"), usize::MAX);
            }
            if self.budget == 0 || self.path.len() > 4096 {
                self.over = true;
                return ("over".into(), usize::MAX);
            }
            self.budget -= 1;
            let me = self.path.len();
            self.path.push(i);
            let mut low = usize::MAX;
            let mut parts = Vec::new();
            for o in (self.operands)(i) {
                let (f, l) = self.form(o);
                low = low.min(l);
                parts.push(f);
            }
            self.path.pop();
            if matches!(m.insts[i as usize].op, Op::Phi(_)) {
                parts.sort();
            }
            let h = h128(&format!("{}({})", (self.head)(i), parts.join(",")));
            if low >= me {
                self.memo.insert(i, h);
                low = usize::MAX;
            }
            (format!("{h:032x}"), low)
        }
    }
    let mut canon = Canon { m, head, operands, memo: HashMap::new(), path: Vec::new(), budget: 1 << 20, over: false };
    let mut root_forms: Vec<String> = Vec::new();
    for &r in &roots {
        let (f, _) = canon.form(r);
        root_forms.push(f);
    }
    if canon.over {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        root_forms.push(format!("over budget {}", N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    }
    root_forms.sort();
    let mut out = String::new();
    for f in &root_forms {
        let _ = writeln!(out, "{f}");
    }
    let _ = writeln!(out, "roots {}", roots.len());
    out
}

#[cfg(feature = "decomp")]
impl Kept {
    /// [`invariant_slice`] of the kept module.
    pub fn invariant_slice(&self) -> String {
        invariant_slice(&self.0)
    }
    /// [`invariant_slice_for`] of the kept module.
    pub fn invariant_slice_for(&self, ids: &[u64]) -> String {
        invariant_slice_for(&self.0, ids)
    }
}
