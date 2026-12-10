//! Idiom rules (T2): console-workaround forms → native forms, each applied only where the
//! facts ([`crate::facts`]) discharge its side condition.
//!
//! Every rule is `{id, pattern, side condition, replacement}`. The side condition has two
//! layers, both machine-checked:
//! 1. a *value-level* predicate `side(args)` under which `pattern ≡ replacement` bit for bit;
//!    that implication is the rule's Layer-A obligation, written as SMT-LIB in
//!    `crates/larp-decomp/rules/<name>.smt2` (QF_FP; both denorm modes) for T4's harness;
//! 2. a *fact-level* test here (`fact_side`) that implies `side` for every value the facts
//!    allow (the facts' concretisation). The fact-level tests are written directly over the
//!    class predicates of [`FFact`]/[`IFact`], whose meaning is fixed in `facts.rs`.
//!
//! `saves` is the reference lowering's instruction count minus the native form's, read off
//! lower.rs for the op (an estimate of DXIL removed: bitcode::opt may already have removed
//! some of the reference's scaffolding; T6's attribution measures what survives).

use crate::dag::{ExprDag, NodeId, NodeOp};
use crate::facts::{FFact, FactTable};
use crate::ir::{Cc, Op, Scalar};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RuleId(pub u16);

#[derive(Debug, Clone, Copy)]
pub struct Rule {
    pub id: RuleId,
    pub name: &'static str,
    pub pattern: &'static str,
    pub side: &'static str,
    pub replacement: &'static str,
    /// Reference DXIL instructions removed per application (lower.rs's lowering).
    pub saves: u32,
}

macro_rules! rules {
    ($($c:ident = $id:literal, $name:literal, $pat:literal, $side:literal, $rep:literal, $saves:literal;)*) => {
        $(pub const $c: RuleId = RuleId($id);)*
        pub const RULES: &[Rule] = &[$(Rule { id: RuleId($id), name: $name, pattern: $pat, side: $side, replacement: $rep, saves: $saves }),*];
    };
}

rules! {
    LM_NATIVE = 1, "legacy_mul_native",
        "(MulLegacy a b) = select(a==0 || b==0, +0, a*b)",
        "ok(a,b) && ok(b,a); ok(s,o) := zero(s) -> (finite(o) && sign(s) == sign(o))",
        "(FMul a b)", 4;
    LM_DROP_A = 2, "legacy_mul_drop_test_a",
        "(MulLegacy a b)",
        "ok(a,b)",
        "select(b==0, +0, a*b)", 2;
    LM_DROP_B = 3, "legacy_mul_drop_test_b",
        "(MulLegacy a b)",
        "ok(b,a)",
        "select(a==0, +0, a*b)", 2;
    LM_SIGN_SINK = 4, "legacy_mul_sign_sink",
        "(MulLegacy a b) read only by zero-sign-insensitive users",
        "(zero(a) -> finite(b)) && (zero(b) -> finite(a)) && every user u: u(+0) == u(-0)",
        "(FMul a b)", 4;
    LMAD_NATIVE = 5, "mad_legacy_native",
        "(MadLegacy a b c) = select(a==0 || b==0, +0, a*b) + c",
        "(zero(a) -> finite(b)) && (zero(b) -> finite(a)) && c never acts as -0 (flushed)",
        "(FAdd (FMul a b) c)", 4;
    MM_NOFIX = 6, "maxmin_no_zero_fixup",
        "(FMax a b) / (FMin a b) with lower.rs's both-zero sign fixup",
        "!(exact0(a) && exact0(b)) || zeros of a,b share one sign",
        "dx.op FMax/FMin", 8;
    MM_SIGN_SINK = 7, "maxmin_sign_sink",
        "(FMax a b) / (FMin a b) read only by zero-sign-insensitive users",
        "every user u: u(+0) == u(-0)",
        "dx.op FMax/FMin", 8;
    MUL24_NATIVE = 8, "mul_u24_native",
        "(IMul24 a b) = (a & 0xFFFFFF) * (b & 0xFFFFFF)",
        "a < 2^24 && b < 2^24",
        "(IMul a b)", 2;
    AND_NOP = 9, "and_known_mask",
        "(And x k)",
        "known_zero(x) | k == ~0",
        "x", 1;
    BFE_SHIFT = 10, "bfe_to_shift",
        "(Bfe x off w), off,w const",
        "x >> off < 2^w",
        "(LShr x off)", 1;
    RFL_UNIFORM = 11, "readfirstlane_uniform",
        "(ReadFirstLane x)",
        "uniform(x)",
        "x", 1;
    FCMP_FOLD = 12, "fcmp_fold",
        "(FCmp cc a b)",
        "facts decide the comparison",
        "true / false", 1;
    MM_ZERO_CONST = 13, "maxmin_zero_constant_select",
        "(FMax x ±0) / (FMin x ±0) with lower.rs's fixup",
        "none (exact for every x)",
        "max(x,+0)=select(x>0,x,+0); max(x,-0)=select(x>=0,x,-0); min(x,+0)=select(x<=0,x,+0); min(x,-0)=select(x<0,x,-0)", 7;
    MED3_NONAN = 14, "med3_no_nan_path",
        "(FMed3 a b c) = select(nan(a)|nan(b)|nan(c), min3, median)",
        "!nan(a) && !nan(b) && !nan(c)",
        "median = max(min(a,b), min(max(a,b), c))", 12;
    LM_NONNEG = 15, "legacy_mul_nonneg_fmax",
        "(MulLegacy a b) = select(a==0 || b==0, +0, a*b)",
        "nonneg(a) && nonneg(b); nonneg(x) := !nan(x) && sign bit clear (Inf allowed)",
        "dx.op FMax(+0, (FMul a b))", 3;
    LMAD_NONNEG = 16, "mad_legacy_nonneg_fmax",
        "(MadLegacy a b c) = select(a==0 || b==0, +0, a*b) + c",
        "nonneg(a) && nonneg(b)",
        "(FAdd dx.op FMax(+0, (FMul a b)) c)", 3;
    LM_DROP_SINK_A = 17, "legacy_mul_drop_test_a_sign_sink",
        "(MulLegacy a b) read only by zero-sign-insensitive users",
        "(zero(a) -> finite(b)) && every user u: u(+0) == u(-0)",
        "select(b==0, +0, a*b)", 2;
    LM_DROP_SINK_B = 18, "legacy_mul_drop_test_b_sign_sink",
        "(MulLegacy a b) read only by zero-sign-insensitive users",
        "(zero(b) -> finite(a)) && every user u: u(+0) == u(-0)",
        "select(a==0, +0, a*b)", 2;
}

pub fn rule(id: RuleId) -> &'static Rule {
    RULES.iter().find(|r| r.id == id).expect("rule id")
}

/// `ok(s, o)`: whenever `s` acts as zero (±0, or a denormal a flushing mode treats as 0),
/// `s * o` is +0 (so the legacy test on `s` is redundant).
pub fn ok(s: &FFact, o: &FFact) -> bool {
    !s.zeroish() || (o.finite() && !(s.zeroish_neg() && o.sign_pos()) && !(s.zeroish_pos() && o.sign_neg()))
}

/// The zero case of a legacy product cannot make NaN: `zero(s) -> finite(o)` both ways.
fn no_zero_nan(a: &FFact, b: &FFact) -> bool {
    (!a.zeroish() || b.finite()) && (!b.zeroish() || a.finite())
}

fn exact0(f: &FFact) -> bool {
    f.nzero || f.pzero
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rewrite {
    pub node: NodeId,
    pub rule: RuleId,
}

/// Whether `user` reads `v` (one of its args) only in a way where +0 and −0 in `v` give
/// the same bits out.
fn sign_insensitive_use(dag: &ExprDag, facts: &FactTable, user: NodeId, v: NodeId) -> bool {
    let u = dag.node(user);
    let other = |k: usize| facts.get(u.args[k]).f();
    let NodeOp::Ir(op) = &u.op else { return false };
    let pos: Vec<usize> = u.args.iter().enumerate().filter(|(_, a)| **a == v).map(|(i, _)| i).collect();
    match op {
        Op::FCmp(cc) => !matches!(cc, Cc::Class),
        Op::MulLegacy => true,
        // as a factor the legacy test treats ±0 alike; as the addend, no
        Op::MadLegacy { .. } => pos.iter().all(|&p| p < 2),
        // ±0 + y is y for y not acting as −0 (a negative denormal flushes to −0)
        Op::FAdd if pos.len() == 1 => !other(1 - pos[0]).zeroish_neg(),
        Op::FSub if pos == [0] => !other(1).zeroish_pos(),
        Op::FSub if pos == [1] => !other(0).zeroish_neg(),
        // exact ops that map ±0 alike (approximate ops are uninterpreted: never)
        Op::FToI { .. } | Op::FAbs => true,
        _ => false,
    }
}

/// Whether `user` maps ±0 in `v` to results that differ at most in the sign of a zero
/// (so `v`'s zero sign is dead if `user`'s is).
fn sign_propagating_use(dag: &ExprDag, facts: &FactTable, user: NodeId, v: NodeId) -> bool {
    let u = dag.node(user);
    let other_finite = |k: usize| facts.get(u.args[k]).f().finite();
    match &u.op {
        NodeOp::Phi => true,
        NodeOp::Input(_) => false,
        NodeOp::Ir(op) => match op {
            Op::FNeg | Op::FAdd | Op::FSub | Op::FMax { .. } | Op::FMin { .. } | Op::FRound(_) => true,
            Op::Select => u.args[0] != v,
            Op::FMul => u.args.iter().enumerate().all(|(k, &a)| a != v || other_finite(1 - k)),
            Op::FMad | Op::Fma => u.args.iter().enumerate().all(|(k, &a)| a != v || (k < 2 && other_finite(1 - k))),
            _ => false,
        },
    }
}

/// The F32 values whose sign of zero no observation can tell (greatest fixpoint over
/// users): every use is sign-insensitive, or sign-propagating into such a value.
pub fn sign_dead(dag: &ExprDag, facts: &FactTable) -> Vec<bool> {
    sign_dead_with(dag, facts, &dag.users())
}

fn sign_dead_with(dag: &ExprDag, facts: &FactTable, users: &[Vec<NodeId>]) -> Vec<bool> {
    let roots = dag.is_root();
    let mut dead: Vec<bool> = (0..dag.nodes.len())
        .map(|i| dag.nodes[i].ty == Scalar::F32 && !roots[i] && !users[i].is_empty())
        .collect();
    // worklist: a value's verdict depends on its users'; when one flips to observed, its
    // operands are re-checked
    let mut work: Vec<usize> = (0..dag.nodes.len()).rev().filter(|&i| dead[i]).collect();
    let mut queued = dead.clone();
    while let Some(i) = work.pop() {
        queued[i] = false;
        if !dead[i] {
            continue;
        }
        let v = NodeId(i as u32);
        let ok = users[i].iter().all(|&u| {
            sign_insensitive_use(dag, facts, u, v) || (dead[u.ix()] && sign_propagating_use(dag, facts, u, v))
        });
        if !ok {
            dead[i] = false;
            for &a in &dag.nodes[i].args {
                if dead[a.ix()] && !queued[a.ix()] {
                    queued[a.ix()] = true;
                    work.push(a.ix());
                }
            }
        }
    }
    dead
}

/// For a max/min with a ±0 constant operand: the facts of the other operand. A denormal
/// in it under a flushing target makes the reference's FMax(−0, +0) (not bit-defined)
/// reachable, so the rule also needs no denormals; see rules/maxmin_zero_constant_select.smt2.
pub fn zero_const_operand(dag: &ExprDag, facts: &FactTable, n: NodeId) -> Option<FFact> {
    let node = dag.node(n);
    if !matches!(node.op, NodeOp::Ir(Op::FMax { .. } | Op::FMin { .. })) {
        return None;
    }
    (0..2)
        .find(|&k| matches!(dag.const_bits(node.args[k]), Some(0 | 0x8000_0000)))
        .map(|k| facts.get(node.args[1 - k]).f())
}

fn is_sink(r: RuleId) -> bool {
    matches!(r, LM_SIGN_SINK | MM_SIGN_SINK | LM_DROP_SINK_A | LM_DROP_SINK_B)
}

/// Sign bit clear and not NaN (±Inf allowed; a value read flushed stays +0).
pub fn nonneg(x: &FFact) -> bool {
    !x.nan && !x.sign_neg()
}

/// The zero case of `s` cannot make NaN: `zero(s) -> finite(o)`.
fn zero_finite(s: &FFact, o: &FFact) -> bool {
    !s.zeroish() || o.finite()
}

/// Sets the ops of `w` (a copy of `dag`) to `dag`'s with the sign-sink rewrites in `sinks`
/// applied (their values may now be −0 where the reference's were +0, so facts and other
/// rewrites are re-judged on it). A drop-test sink is modelled as the plain product, whose
/// facts contain its values. `prev`: the sinks applied before (restored first).
fn set_sinks(w: &mut ExprDag, dag: &ExprDag, prev: &[NodeId], sinks: &[NodeId]) {
    for &n in prev {
        w.nodes[n.ix()].op = dag.nodes[n.ix()].op.clone();
    }
    for &n in sinks {
        let op = match &dag.nodes[n.ix()].op {
            NodeOp::Ir(Op::MulLegacy) => Op::FMul,
            NodeOp::Ir(Op::FMax { .. }) => Op::FMax { ieee: true },
            NodeOp::Ir(Op::FMin { .. }) => Op::FMin { ieee: true },
            _ => continue,
        };
        w.nodes[n.ix()].op = NodeOp::Ir(op);
    }
}

/// Every rewrite the facts allow, one per node, composed soundly: value-preserving rewrites
/// are judged on the facts of the graph with the chosen sign-sink rewrites applied, and a
/// sink stays only while its value is still sign-dead (and, for a product, NaN-free in its
/// zero case) in that graph. `facts` must be [`crate::facts::solve`] of `dag`.
pub fn find(dag: &ExprDag, facts: &FactTable) -> Vec<Rewrite> {
    find_composed(dag, facts).0
}

/// [`find`], with the certificate the rewrites rest on: the graph with the sign sinks applied
/// and its fact table (a post-fixpoint of that graph; [`crate::facts::check`] re-validates it).
pub fn find_composed(dag: &ExprDag, facts: &FactTable) -> (Vec<Rewrite>, ExprDag, FactTable) {
    let users = dag.users();
    let mut w = dag.clone();
    let mut applied: Vec<NodeId> = Vec::new();
    let mut sinks: Vec<Rewrite> = Vec::new();
    let mut cur = find_once_with(dag, facts, &users);
    let mut table = facts.clone();
    let finish = |cur: Vec<Rewrite>, sinks: &[Rewrite]| {
        let mut out: Vec<Rewrite> = cur.into_iter().filter(|r| !is_sink(r.rule)).collect();
        out.extend_from_slice(sinks);
        out.sort_by_key(|r| r.node);
        out
    };
    let nodes = |v: &[Rewrite]| v.iter().map(|r| r.node).collect::<Vec<_>>();
    for _ in 0..8 {
        let new: Vec<Rewrite> = cur.iter().filter(|r| is_sink(r.rule)).copied().collect();
        if new.is_empty() && sinks.is_empty() {
            return (cur, w, table);
        }
        let all: Vec<Rewrite> = sinks.iter().chain(&new).copied().collect();
        let all_n = nodes(&all);
        set_sinks(&mut w, dag, &applied, &all_n);
        applied = all_n.clone();
        // facts of the graph with the sinks: re-solved from `facts` through their cone only
        let t = crate::facts::solve_from(&w, facts, &all_n, &users);
        let dead = sign_dead_with(&w, &t, &users);
        let mut keep: Vec<Rewrite> = all
            .iter()
            .copied()
            .filter(|r| {
                let node = w.node(r.node);
                let f = |k: usize| t.get(node.args[k]).f();
                dead[r.node.ix()]
                    && match r.rule {
                        LM_SIGN_SINK => no_zero_nan(&f(0), &f(1)),
                        LM_DROP_SINK_A => zero_finite(&f(0), &f(1)),
                        LM_DROP_SINK_B => zero_finite(&f(1), &f(0)),
                        _ => true,
                    }
            })
            .collect();
        keep.sort_by_key(|r| r.node);
        keep.dedup_by_key(|r| r.node);
        let t = if keep.len() == all.len() {
            t
        } else {
            let keep_n = nodes(&keep);
            set_sinks(&mut w, dag, &applied, &keep_n);
            applied = keep_n.clone();
            crate::facts::solve_from(&w, facts, &keep_n, &users)
        };
        let rest = find_once_with(&w, &t, &users);
        let stable = keep == sinks && rest.iter().all(|r| !is_sink(r.rule));
        sinks = keep;
        cur = rest;
        table = t;
        if stable {
            return (finish(cur, &sinks), w, table);
        }
    }
    // Out of rounds: the last state is still consistent (`sinks` verified sign-dead with
    // exactly that set applied, `cur` judged on that graph's facts); later sink candidates
    // are left out.
    (finish(cur, &sinks), w, table)
}

/// One pass: every rewrite `facts` justify on `dag` as it stands (sign-sink rewrites judged
/// alone; [`find`] composes them).
pub fn find_once(dag: &ExprDag, facts: &FactTable) -> Vec<Rewrite> {
    find_once_with(dag, facts, &dag.users())
}

fn find_once_with(dag: &ExprDag, facts: &FactTable, users: &[Vec<NodeId>]) -> Vec<Rewrite> {
    let dead = sign_dead_with(dag, facts, users);
    let insensitive = |n: NodeId| -> bool { dead[n.ix()] };
    let mut out = Vec::new();
    for (i, node) in dag.nodes.iter().enumerate() {
        let id = NodeId(i as u32);
        let NodeOp::Ir(op) = &node.op else { continue };
        let f = |k: usize| facts.get(node.args[k]).f();
        let r = match (op, node.ty) {
            (Op::MulLegacy, Scalar::F32) => {
                let (a, b) = (f(0), f(1));
                let (oa, ob) = (ok(&a, &b), ok(&b, &a));
                if oa && ob {
                    Some(LM_NATIVE)
                } else if no_zero_nan(&a, &b) && insensitive(id) {
                    Some(LM_SIGN_SINK)
                } else if nonneg(&a) && nonneg(&b) {
                    Some(LM_NONNEG)
                } else if oa {
                    Some(LM_DROP_A)
                } else if ob {
                    Some(LM_DROP_B)
                } else if zero_finite(&a, &b) && insensitive(id) {
                    Some(LM_DROP_SINK_A)
                } else if zero_finite(&b, &a) && insensitive(id) {
                    Some(LM_DROP_SINK_B)
                } else {
                    None
                }
            }
            (Op::MadLegacy { fused: false }, Scalar::F32) => {
                let (a, b, c) = (f(0), f(1), f(2));
                let (oa, ob) = (ok(&a, &b), ok(&b, &a));
                if (oa && ob) || (no_zero_nan(&a, &b) && !c.zeroish_neg()) {
                    Some(LMAD_NATIVE)
                } else if nonneg(&a) && nonneg(&b) {
                    Some(LMAD_NONNEG)
                } else if oa {
                    Some(LM_DROP_A)
                } else if ob {
                    Some(LM_DROP_B)
                } else {
                    None
                }
            }
            (Op::FMax { .. } | Op::FMin { .. }, Scalar::F32)
                if zero_const_operand(dag, facts, id).is_some_and(|x| !x.neg_denorm() && !x.pos_denorm())
                    && !{
                        let (a, b) = (f(0), f(1));
                        !(exact0(&a) && exact0(&b)) || (!a.nzero && !b.nzero) || (!a.pzero && !b.pzero)
                    } =>
            {
                Some(MM_ZERO_CONST)
            }
            (Op::FMed3 { .. }, Scalar::F32) => (!f(0).nan && !f(1).nan && !f(2).nan).then_some(MED3_NONAN),
            (Op::FMax { .. } | Op::FMin { .. }, Scalar::F32) => {
                let (a, b) = (f(0), f(1));
                let fix_dead = !(exact0(&a) && exact0(&b)) || (!a.nzero && !b.nzero) || (!a.pzero && !b.pzero);
                if fix_dead {
                    Some(MM_NOFIX)
                } else if insensitive(id) && crate::facts::axioms().zpair {
                    // bare FMax/FMin of a ±0 pair is an unconstrained UF in the checker
                    Some(MM_SIGN_SINK)
                } else {
                    None
                }
            }
            (Op::IMul24 { hi: false, signed: false } | Op::IMad24 { signed: false }, Scalar::I32) => {
                let (a, b) = (facts.get(node.args[0]).i(), facts.get(node.args[1]).i());
                (a.hi < 1 << 24 && b.hi < 1 << 24).then_some(MUL24_NATIVE)
            }
            (Op::And, Scalar::I32) => {
                let (x, y) = (facts.get(node.args[0]).i(), facts.get(node.args[1]).i());
                let red = |x: &crate::facts::IFact, k: Option<u32>| k.is_some_and(|k| x.zeros | k == !0);
                (red(&x, y.known()) || red(&y, x.known())).then_some(AND_NOP)
            }
            (Op::Bfe { signed: false }, Scalar::I32) => {
                let (x, off, w) = (facts.get(node.args[0]).i(), facts.get(node.args[1]).i().known(), facts.get(node.args[2]).i().known());
                match (off, w) {
                    (Some(off), Some(w)) if w & 31 != 0 && (u64::from(x.hi) >> (off & 31)) < (1u64 << (w & 31)) => Some(BFE_SHIFT),
                    _ => None,
                }
            }
            (Op::ReadFirstLane, _) => dag.node(node.args[0]).uniform.then_some(RFL_UNIFORM),
            (Op::FCmp(_), Scalar::I1) => {
                let b = facts.get(id).b();
                (b.can_true != b.can_false).then_some(FCMP_FOLD)
            }
            _ => None,
        };
        if let Some(rule) = r {
            out.push(Rewrite { node: id, rule });
        }
    }
    out
}

/// Applies rewrites: returns the new graph (same node ids for every kept node; new nodes
/// appended) and the rule ids used, the log T4's certificate checker replays.
pub fn apply(dag: &ExprDag, rewrites: &[Rewrite]) -> (ExprDag, Vec<RuleId>) {
    let mut d = dag.clone();
    let mut used = Vec::new();
    for rw in rewrites {
        let n = rw.node;
        let node = d.node(n).clone();
        let zero = |d: &mut ExprDag| d.konst(Scalar::F32, 0);
        match rw.rule {
            LM_NATIVE | LM_SIGN_SINK => {
                d.nodes[n.ix()].op = NodeOp::Ir(Op::FMul);
            }
            LMAD_NATIVE => {
                let m = d.push(NodeOp::Ir(Op::FMul), Scalar::F32, node.args[..2].to_vec(), node.uniform);
                d.nodes[n.ix()] = crate::dag::Node { op: NodeOp::Ir(Op::FAdd), ty: Scalar::F32, args: vec![m, node.args[2]], uniform: node.uniform };
            }
            LM_NONNEG | LMAD_NONNEG => {
                let m = d.push(NodeOp::Ir(Op::FMul), Scalar::F32, node.args[..2].to_vec(), node.uniform);
                let z = zero(&mut d);
                if rw.rule == LMAD_NONNEG {
                    let x = d.push(NodeOp::Ir(Op::FMax { ieee: true }), Scalar::F32, vec![z, m], node.uniform);
                    d.nodes[n.ix()] = crate::dag::Node { op: NodeOp::Ir(Op::FAdd), ty: Scalar::F32, args: vec![x, node.args[2]], uniform: node.uniform };
                } else {
                    d.nodes[n.ix()] = crate::dag::Node { op: NodeOp::Ir(Op::FMax { ieee: true }), ty: Scalar::F32, args: vec![z, m], uniform: node.uniform };
                }
            }
            LM_DROP_A | LM_DROP_B | LM_DROP_SINK_A | LM_DROP_SINK_B => {
                let t = if matches!(rw.rule, LM_DROP_A | LM_DROP_SINK_A) { node.args[1] } else { node.args[0] };
                let m = d.push(NodeOp::Ir(Op::FMul), Scalar::F32, node.args[..2].to_vec(), node.uniform);
                let z = zero(&mut d);
                let c = d.push(NodeOp::Ir(Op::FCmp(Cc::Eq)), Scalar::I1, vec![t, z], node.uniform);
                let mut prod = m;
                if let Op::MadLegacy { .. } = op_of(&node) {
                    let sel = d.push(NodeOp::Ir(Op::Select), Scalar::F32, vec![c, z, m], node.uniform);
                    prod = d.push(NodeOp::Ir(Op::FAdd), Scalar::F32, vec![sel, node.args[2]], node.uniform);
                    d.nodes[n.ix()] = d.nodes[prod.ix()].clone();
                } else {
                    d.nodes[n.ix()] = crate::dag::Node { op: NodeOp::Ir(Op::Select), ty: Scalar::F32, args: vec![c, z, prod], uniform: node.uniform };
                }
            }
            MM_NOFIX | MM_SIGN_SINK => {
                // the op stays FMax/FMin; the emitter maps it to the bare dx.op (no fixup)
                d.nodes[n.ix()].op = NodeOp::Ir(match op_of(&node) {
                    Op::FMax { .. } => Op::FMax { ieee: true },
                    _ => Op::FMin { ieee: true },
                });
            }
            MUL24_NATIVE => {
                d.nodes[n.ix()].op = NodeOp::Ir(match op_of(&node) {
                    Op::IMad24 { .. } => Op::IMad24 { signed: false },
                    _ => Op::IMul { hi: false, signed: false },
                });
            }
            AND_NOP | RFL_UNIFORM => {
                let keep = node.args[0];
                d.nodes[n.ix()] = crate::dag::Node { op: NodeOp::Phi, ty: node.ty, args: vec![keep], uniform: node.uniform };
            }
            BFE_SHIFT => {
                d.nodes[n.ix()] = crate::dag::Node { op: NodeOp::Ir(Op::LShr), ty: node.ty, args: vec![node.args[0], node.args[1]], uniform: node.uniform };
            }
            FCMP_FOLD | MED3_NONAN => {}
            MM_ZERO_CONST => {
                let max = matches!(op_of(&node), Op::FMax { .. });
                let k = if matches!(d.const_bits(node.args[0]), Some(0 | 0x8000_0000)) { 0 } else { 1 };
                let (z, x) = (node.args[k], node.args[1 - k]);
                let neg = d.const_bits(z) == Some(0x8000_0000);
                let zero = d.konst(Scalar::F32, 0);
                let cc = match (max, neg) {
                    (true, false) => Cc::Gt,
                    (true, true) => Cc::Ge,
                    (false, false) => Cc::Le,
                    (false, true) => Cc::Lt,
                };
                let c = d.push(NodeOp::Ir(Op::FCmp(cc)), Scalar::I1, vec![x, zero], node.uniform);
                d.nodes[n.ix()] = crate::dag::Node { op: NodeOp::Ir(Op::Select), ty: Scalar::F32, args: vec![c, x, z], uniform: node.uniform };
            }
            _ => continue,
        }
        used.push(rw.rule);
    }
    (d, used)
}

fn op_of(n: &crate::dag::Node) -> Op {
    match &n.op {
        NodeOp::Ir(op) => op.clone(),
        _ => Op::Undef,
    }
}

/// Which parts of lower.rs's f32 → f16 narrowing (`f16_bits_nearest`, 27 DXIL; `f16_bits`
/// toward zero with the host's RTZ convert, 1 DXIL + a 6-DXIL NaN fixup) the facts of the
/// narrowed value make dead. Each `false` is a sub-sequence the emitter may drop; the
/// Layer-A obligations are `rules/f16_rne_*.smt2` (exhaustive over the 2^32 inputs too).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct F16Needs {
    /// NaN path (is_nan compare, payload shift/mask/or, select): 5 DXIL.
    pub nan: bool,
    /// Sign extraction and re-insertion (lshr, and, or): 3 DXIL.
    pub sign: bool,
    /// f16-denormal path (×2^24, fptoui, compare, select) and the exponent floor (umax): 5 DXIL.
    pub denorm: bool,
    /// Clamp at infinity (umin): 1 DXIL.
    pub overflow: bool,
}

pub const F16_RNE_TOTAL: u32 = 27;

impl F16Needs {
    pub fn of(x: &FFact) -> F16Needs {
        // normal f16 results only: |x| at least the smallest normal half (2^-14) and no zero
        let normal_only = x.numeric() && !x.zeroish() && (x.lo >= 6.103515625e-5 || x.hi <= -6.103515625e-5);
        F16Needs {
            nan: x.nan,
            sign: x.sign_neg() || x.nan,
            denorm: !normal_only,
            overflow: !(x.numeric() && x.lo > -65520.0 && x.hi < 65520.0),
        }
    }

    /// DXIL removed from the 27-instruction nearest-even sequence.
    pub fn rne_saves(&self) -> u32 {
        5 * u32::from(!self.nan) + 3 * u32::from(!self.sign) + 5 * u32::from(!self.denorm) + u32::from(!self.overflow)
    }
}

/// lower.rs `f16_bits_nearest` on concrete bits, with the parts [`F16Needs`] marks dead
/// dropped (`keep`), and f32 denormals flushed in the adds when `ftz`.
pub fn f16_rne_bits(x: u32, keep: F16Needs, ftz: bool) -> u32 {
    let fl = |v: f32| if ftz && v != 0.0 && v.abs() < f32::MIN_POSITIVE { f32::from_bits(v.to_bits() & 0x8000_0000) } else { v };
    let sign = if keep.sign { (x >> 16) & 0x8000 } else { 0 };
    let a = x & 0x7FFF_FFFF;
    let e = a & 0x7F80_0000;
    let least = 0x3880_0000u32;
    let e = if keep.denorm { e.max(least) } else { e };
    let e = e.wrapping_add(13 << 23);
    let magic = fl(f32::from_bits(e));
    let af = fl(f32::from_bits(a));
    let up = fl(af + magic);
    let r = fl(up - magic);
    let rb = r.to_bits();
    let normal = rb.wrapping_sub(0x3800_0000) >> 13;
    let mut out = normal;
    if keep.denorm {
        let units = fl(r * 16_777_216.0);
        let den = if units.is_nan() { 0 } else { units as u32 };
        if rb < least {
            out = den;
        }
    }
    if keep.overflow {
        out = out.min(0x7C00);
    }
    if keep.nan && a > 0x7F80_0000 {
        out = ((a >> 13) & 0x3FF) | 0x7E00;
    }
    out | sign
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::facts::FFact;

    const ALL: F16Needs = F16Needs { nan: true, sign: true, denorm: true, overflow: true };

    /// The most each input allows dropped (the per-value predicates the facts imply).
    fn max_drop(x: u32) -> F16Needs {
        let f = f32::from_bits(x);
        F16Needs {
            nan: f.is_nan(),
            sign: x & 0x8000_0000 != 0,
            denorm: !(f.is_nan() || f.abs() >= 6.103515625e-5),
            overflow: !(f.is_nan() || f.abs() < 65520.0),
        }
    }

    fn check_range(step: usize) {
        for ftz in [false, true] {
            for x in (0..=u32::MAX).step_by(step) {
                let full = f16_rne_bits(x, ALL, ftz);
                let m = max_drop(x);
                assert_eq!(f16_rne_bits(x, m, ftz), full, "x={x:#x} drop all {m:?} ftz={ftz}");
                for k in 0..4 {
                    let mut one = ALL;
                    match k {
                        0 => one.nan = m.nan,
                        1 => one.sign = m.sign,
                        2 => one.denorm = m.denorm,
                        _ => one.overflow = m.overflow,
                    }
                    assert_eq!(f16_rne_bits(x, one, ftz), full, "x={x:#x} drop {k} ftz={ftz}");
                }
            }
        }
    }

    #[test]
    fn f16_rne_drops_are_exact_sampled() {
        check_range(65_521);
        for &x in &[0u32, 0x8000_0000, 0x3880_0000, 0x387F_FFFF, 0x477F_EFFF, 0x477F_F000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0001, 0xFFC0_1234, 1, 0x8000_0001] {
            let full = f16_rne_bits(x, ALL, false);
            assert_eq!(f16_rne_bits(x, max_drop(x), false), full, "{x:#x}");
        }
    }

    /// All 2^32 inputs, both denorm modes (`cargo test --release -- --ignored`).
    #[test]
    #[ignore]
    fn f16_rne_drops_are_exact_exhaustive() {
        check_range(1);
    }

    #[test]
    fn f16_needs_from_facts_imply_value_predicates() {
        // facts → needs must never drop a part some allowed value needs
        let samples = [0u32, 0x8000_0000, 0x3F80_0000, 0x3880_0000, 0x477F_F000, 0x7F80_0000, 0x7FC0_0000, 0xBF80_0000, 1, 0x4780_0000];
        for &lo in &samples {
            for &hi in &samples {
                let (l, h) = (f32::from_bits(lo), f32::from_bits(hi));
                if l.is_nan() || h.is_nan() || l > h {
                    continue;
                }
                let fact = FFact::konst(lo).join(&FFact::konst(hi));
                let needs = F16Needs::of(&fact);
                for &x in &samples {
                    let v = f32::from_bits(x);
                    let inside = !v.is_nan() && v >= l && v <= h && (v != 0.0 || (if v.is_sign_negative() { fact.nzero } else { fact.pzero }));
                    if inside {
                        let m = max_drop(x);
                        assert!(needs.nan || !m.nan);
                        assert!(needs.sign || !m.sign, "{lo:#x}..{hi:#x} x={x:#x}");
                        assert!(needs.denorm || !m.denorm);
                        assert!(needs.overflow || !m.overflow);
                    }
                }
            }
        }
    }

    #[test]
    fn sign_sink_composes_with_downstream_rules() {
        use crate::dag::{ExprDag, NodeOp};
        use crate::ir::{Op, Scalar};
        let mut d = ExprDag::default();
        let i = d.input(Scalar::I32, 0, false);
        let a = d.push(NodeOp::Ir(Op::IToF { signed: true }), Scalar::F32, vec![i], false);
        let x = d.input(Scalar::I32, 1, false);
        let one = d.konst(Scalar::I32, 1);
        let bit = d.push(NodeOp::Ir(Op::And), Scalar::I32, vec![x, one], false);
        let b = d.push(NodeOp::Ir(Op::IToF { signed: false }), Scalar::F32, vec![bit], false); // {+0, 1}
        let nb = d.push(NodeOp::Ir(Op::FNeg), Scalar::F32, vec![b], false); // {−0, −1}
        let v = d.push(NodeOp::Ir(Op::MulLegacy), Scalar::F32, vec![a, nb], false);
        let two = d.konst(Scalar::F32, u64::from(2.0f32.to_bits()));
        let y = d.push(NodeOp::Ir(Op::MulLegacy), Scalar::F32, vec![v, two], false);
        d.roots.push(y);
        let t = crate::facts::solve(&d);
        let once = find_once(&d, &t);
        assert!(once.iter().any(|r| r.node == v && r.rule == LM_SIGN_SINK), "{once:?}");
        assert!(once.iter().any(|r| r.node == y && r.rule == LM_NATIVE), "{once:?}");
        // composed: once v may be −0, y's plain product would be −0 where legacy gives +0
        let all = find(&d, &t);
        assert!(all.iter().any(|r| r.node == v && r.rule == LM_SIGN_SINK), "{all:?}");
        assert!(!all.iter().any(|r| r.node == y && r.rule == LM_NATIVE), "{all:?}");
    }

    /// Counterexample (T2b soundness triage): sqrt is a driver-defined op, an unconstrained
    /// UF in the checker. Facts that bound its result (sqrt(itof(i)) ≥ +0) let
    /// legacy(sqrt(x), 2) become a plain fmul, but the UF may answer −0: legacy gives +0,
    /// fmul −0. With the checker's semantics (no `uf` axiom) the rule must not fire.
    #[test]
    fn no_rule_on_facts_from_driver_defined_ops() {
        use crate::dag::{ExprDag, NodeOp};
        use crate::ir::{Op, Scalar};
        let mut d = ExprDag::default();
        let i = d.input(Scalar::I32, 0, false);
        let x = d.push(NodeOp::Ir(Op::IToF { signed: false }), Scalar::F32, vec![i], false);
        let s = d.push(NodeOp::Ir(Op::Sqrt), Scalar::F32, vec![x], false);
        let two = d.konst(Scalar::F32, u64::from(2.0f32.to_bits()));
        let m = d.push(NodeOp::Ir(Op::MulLegacy), Scalar::F32, vec![s, two], false);
        d.roots.push(m);
        let t = crate::facts::solve(&d);
        assert_eq!(t.get(s).f(), FFact::TOP);
        let rws = find(&d, &t);
        // only the constant's test may go
        assert!(rws.iter().filter(|r| r.node == m).all(|r| r.rule == LM_DROP_B), "{rws:?}");
        // the checker's counterexample: UF sqrt = −0
        let (a, b) = (-0.0f32, 2.0f32);
        let legacy = if a == 0.0 || b == 0.0 { 0.0f32 } else { a * b };
        assert_ne!(legacy.to_bits(), (a * b).to_bits());
    }

    /// Counterexample: a bare FMax of a +0/−0 pair is an unconstrained UF in the checker
    /// (smt.rs `dx.*.35.zeros`), so even a zero-sign-insensitive reader (fcmp) can see a
    /// different value (e.g. NaN). MM_SIGN_SINK needs the `zpair` axiom.
    #[test]
    fn no_maxmin_sign_sink_without_zero_pair_axiom() {
        use crate::dag::{ExprDag, NodeOp};
        use crate::ir::{Cc, Op, Scalar};
        let mut d = ExprDag::default();
        let i = d.input(Scalar::I32, 0, false);
        let one = d.konst(Scalar::I32, 1);
        let bit = d.push(NodeOp::Ir(Op::And), Scalar::I32, vec![i, one], false);
        let a = d.push(NodeOp::Ir(Op::IToF { signed: false }), Scalar::F32, vec![bit], false); // {+0, 1}
        let b = d.push(NodeOp::Ir(Op::FNeg), Scalar::F32, vec![a], false); // {−0, −1}
        let mx = d.push(NodeOp::Ir(Op::FMax { ieee: false }), Scalar::F32, vec![a, b], false);
        let z = d.konst(Scalar::F32, 0);
        let c = d.push(NodeOp::Ir(Op::FCmp(Cc::Eq)), Scalar::I1, vec![mx, z], false);
        d.roots.push(c);
        let t = crate::facts::solve(&d);
        let once = find_once(&d, &t);
        assert!(!once.iter().any(|r| r.node == mx), "{once:?}");
    }

    /// legacy(a, b) == fmax(+0, a*b) for sign-clear non-NaN a, b (HOME-3010's rule), on edge
    /// values in both denorm modes, and the facts pick LM_NONNEG for x*x times |y|+Inf.
    #[test]
    fn nonneg_fmax_rule() {
        let vals: Vec<f32> = vec![0.0, 1.0, 2.5, f32::INFINITY, f32::from_bits(1), f32::MIN_POSITIVE, 1e-30, 1e30, f32::MAX];
        for ftz in [false, true] {
            let fl = |v: f32| if ftz && v != 0.0 && v.abs() < f32::MIN_POSITIVE { f32::from_bits(v.to_bits() & 0x8000_0000) } else { v };
            for &a in &vals {
                for &b in &vals {
                    let (x, y) = (fl(a), fl(b));
                    let legacy = if x == 0.0 || y == 0.0 { 0.0f32 } else { fl(x * y) };
                    let p = fl(x * y);
                    assert!(p.is_nan() || !p.is_sign_negative());
                    let fast = if p.is_nan() { 0.0 } else { p.max(0.0) };
                    assert_eq!(legacy.to_bits(), fast.to_bits(), "{a:?} {b:?} ftz={ftz}");
                }
            }
        }
        use crate::dag::{ExprDag, NodeOp};
        use crate::ir::{Op, Scalar};
        let mut d = ExprDag::default();
        let x = d.input(Scalar::F32, 0, false);
        let sq = d.push(NodeOp::Ir(Op::FMul), Scalar::F32, vec![x, x], false);
        let ab = d.push(NodeOp::Ir(Op::FAbs), Scalar::F32, vec![x], false);
        let m = d.push(NodeOp::Ir(Op::MulLegacy), Scalar::F32, vec![sq, ab], false);
        d.roots.push(m);
        let t = crate::facts::solve(&d);
        crate::facts::check(&d, &t).unwrap();
        let rws = find(&d, &t);
        // x NaN makes both operands NaN: not nonneg
        assert!(!rws.iter().any(|r| r.node == m && r.rule == LM_NONNEG), "{rws:?}");
        let mut d = ExprDag::default();
        let i = d.input(Scalar::I32, 0, false);
        let x = d.push(NodeOp::Ir(Op::IToF { signed: true }), Scalar::F32, vec![i], false);
        let sq = d.push(NodeOp::Ir(Op::FMul), Scalar::F32, vec![x, x], false);
        let sq1 = d.push(NodeOp::Ir(Op::FMul), Scalar::F32, vec![sq, sq], false);
        let sq2 = d.push(NodeOp::Ir(Op::FMul), Scalar::F32, vec![sq1, sq1], false); // x^8: up to +Inf
        let ab = d.push(NodeOp::Ir(Op::FAbs), Scalar::F32, vec![x], false); // may be +0
        let m = d.push(NodeOp::Ir(Op::MulLegacy), Scalar::F32, vec![sq2, ab], false);
        d.roots.push(m);
        let t = crate::facts::solve(&d);
        crate::facts::check(&d, &t).unwrap();
        let rws = find(&d, &t);
        assert!(rws.iter().any(|r| r.node == m && r.rule == LM_NONNEG), "{rws:?} {:?} {:?}", t.get(sq2), t.get(ab));
    }

    /// Drop-test sinks: legacy(a, b) with a's zero case NaN-free but b's not, read only by a
    /// compare: the test on a goes, the products differ at most in the sign of a zero.
    #[test]
    fn drop_test_sign_sink() {
        use crate::dag::{ExprDag, NodeOp};
        use crate::ir::{Cc, Op, Scalar};
        let mut d = ExprDag::default();
        let i = d.input(Scalar::I32, 0, false);
        let a = d.push(NodeOp::Ir(Op::IToF { signed: true }), Scalar::F32, vec![i], false); // finite, ±, may be +0
        let b = d.input(Scalar::F32, 1, false); // anything
        let m = d.push(NodeOp::Ir(Op::MulLegacy), Scalar::F32, vec![b, a], false);
        let z = d.konst(Scalar::F32, 0);
        let c = d.push(NodeOp::Ir(Op::FCmp(Cc::Lt)), Scalar::I1, vec![m, z], false);
        d.roots.push(c);
        let t = crate::facts::solve(&d);
        let (rws, w, cert) = find_composed(&d, &t);
        crate::facts::check(&w, &cert).unwrap();
        // b may be zero with a = ±F (b*a = ±0), a may be zero only with b anything (NaN): test on b goes
        assert!(rws.iter().any(|r| r.node == m && r.rule == LM_DROP_SINK_A), "{rws:?}");
        // a stored value (sign-sensitive) keeps both tests
        d.roots.push(m);
        let t = crate::facts::solve(&d);
        let rws = find(&d, &t);
        assert!(!rws.iter().any(|r| r.node == m), "{rws:?}");
        // concretely: the dropped form differs from legacy at most in a zero's sign
        let vals = [0.0f32, -0.0, 1.0, -3.0, f32::INFINITY, f32::NAN, 1e-45];
        for &bv in &vals {
            for &av in &[0.0f32, 1.0, -2.0, 1e30] {
                let legacy = if bv == 0.0 || av == 0.0 { 0.0f32 } else { bv * av };
                let dropped = if av == 0.0 { 0.0f32 } else { bv * av };
                assert!(legacy.to_bits() == dropped.to_bits() || (legacy == 0.0 && dropped == 0.0) || (legacy.is_nan() && dropped.is_nan()), "{bv} {av}");
            }
        }
    }

    #[test]
    fn legacy_mul_rules_on_edges() {
        // ok() against concrete legacy semantics over edge values, both denorm modes
        let vals: Vec<f32> = vec![0.0, -0.0, 1.0, -1.0, 2.5, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::from_bits(1), -f32::from_bits(1), 1e30, -1e-30, f32::MIN_POSITIVE];
        for ftz in [false, true] {
            let fl = |v: f32| if ftz && v != 0.0 && v.abs() < f32::MIN_POSITIVE { f32::from_bits(v.to_bits() & 0x8000_0000) } else { v };
            for &a in &vals {
                for &b in &vals {
                    let (fa, fb) = (FFact::konst(a.to_bits()), FFact::konst(b.to_bits()));
                    let (x, y) = (fl(a), fl(b));
                    let legacy = if x == 0.0 || y == 0.0 { 0.0f32 } else { fl(x * y) };
                    let native = fl(x * y);
                    if ok(&fa, &fb) && ok(&fb, &fa) {
                        assert_eq!(legacy.to_bits(), native.to_bits(), "native {a:?} {b:?} ftz={ftz}");
                    }
                    if ok(&fa, &fb) {
                        let drop_a = if y == 0.0 { 0.0f32 } else { native };
                        assert_eq!(legacy.to_bits(), drop_a.to_bits(), "drop a {a:?} {b:?}");
                    }
                }
            }
        }
    }
}

/// What [`rewrite_function`] did: the rewrite log (rule, DIR value rewritten) and the fact
/// certificate it relied on: [`crate::dir_dag::build`] of the input function with the
/// sign-sink rewrites applied (`dag`; same node ids) and its fact table.
pub struct DirRewrites {
    pub log: Vec<(RuleId, crate::ir::V)>,
    /// Per `log` entry: the rewrite rests on a spec axiom (`LARP_T2_AXIOMS`); without the
    /// axioms the facts would not allow it.
    pub spec_axiom: Vec<bool>,
    pub dag: ExprDag,
    pub facts: FactTable,
}

/// Runs facts + idioms on a DIR function and rewrites it in place with plain DIR ops (T3's
/// emission contract): LM_NATIVE/LM_SIGN_SINK → FMul; LMAD_NATIVE → FMul + FAdd;
/// LM_DROP_A/B → FCmp(Eq) + Select(+0, FMul); MM_NOFIX/MM_SIGN_SINK → the same FMax/FMin with
/// its dst in `f.facts_native` (emitted bare); MED3_NONAN → FMin/FMax median chain, all in
/// `f.facts_native`; MUL24_NATIVE → IMul. Other rules are
/// recorded by [`find`] but not applied here.
pub fn rewrite_function(f: &mut crate::ir::Function) -> DirRewrites {
    use crate::ir::{Inst, Region, Ty, V};
    let dd = crate::dir_dag::build(f);
    let facts = crate::facts::solve(&dd.dag);
    let (rws, cert_dag, cert) = find_composed(&dd.dag, &facts);
    let plain: Option<std::collections::HashSet<Rewrite>> = (crate::facts::axioms() != Default::default()).then(|| {
        crate::facts::without_axioms(|| {
            let t = crate::facts::solve(&dd.dag);
            find(&dd.dag, &t).into_iter().collect()
        })
    });
    let mut by_node: std::collections::HashMap<NodeId, RuleId> = Default::default();
    for r in &rws {
        by_node.insert(r.node, r.rule);
    }
    // DESIGN.md 4.1: the position/depth/clip slice is emitted as the reference emits it;
    // where there is one or the program kills lanes, so is every branch condition's and
    // kill's (the checker holds those instruction-identical too).
    f.mark_invariant();
    if !f.invariant.is_empty() || f.insts().iter().any(|i| matches!(i.op, Op::Kill)) {
        f.mark_invariant_with(true);
    }
    let mut want: std::collections::HashMap<V, RuleId> = Default::default();
    for (&v, &n) in &dd.map {
        if f.invariant.contains(&v) {
            continue;
        }
        if let Some(&r) = by_node.get(&n) {
            want.insert(v, r);
        }
    }
    let mut log = Vec::new();
    fn walk(rs: &mut [Region], f: &mut crate::ir::Function, want: &std::collections::HashMap<V, RuleId>, log: &mut Vec<(RuleId, V)>) {
        for r in rs.iter_mut() {
            match r {
                Region::Block(insts) => {
                    let old = std::mem::take(insts);
                    for i in old {
                        let Some(dst) = i.dst else {
                            insts.push(i);
                            continue;
                        };
                        let Some(&rule) = want.get(&dst) else {
                            insts.push(i);
                            continue;
                        };
                        let u = f.values[dst.0 as usize].uniformity;
                        let tmp = |f: &mut crate::ir::Function, insts: &mut Vec<Inst>, op: Op, ty: Ty, args: Vec<V>| -> V {
                            let v = f.new_value(ty, u);
                            insts.push(Inst { op, ty, dst: Some(v), args, origin: i.origin });
                            v
                        };
                        let fin = |op: Op, args: Vec<V>| Inst { op, ty: i.ty, dst: Some(dst), args, origin: i.origin };
                        let applied = match (rule, &i.op) {
                            (LM_NATIVE | LM_SIGN_SINK, Op::MulLegacy) => {
                                insts.push(fin(Op::FMul, i.args.clone()));
                                true
                            }
                            (LMAD_NATIVE, Op::MadLegacy { .. }) => {
                                let m = tmp(f, insts, Op::FMul, i.ty, i.args[..2].to_vec());
                                insts.push(fin(Op::FAdd, vec![m, i.args[2]]));
                                true
                            }
                            (LM_NONNEG | LMAD_NONNEG, Op::MulLegacy | Op::MadLegacy { fused: false }) => {
                                // fmax(+0, a*b): the product is never −0 (both signs clear), so
                                // the bare dx.op FMax sees no ±0 pair; it maps 0×Inf's NaN to +0
                                let z = tmp(f, insts, Op::Const(vec![0]), Ty::F32, vec![]);
                                let m = tmp(f, insts, Op::FMul, i.ty, i.args[..2].to_vec());
                                if rule == LMAD_NONNEG {
                                    let x = tmp(f, insts, Op::FMax { ieee: true }, i.ty, vec![z, m]);
                                    f.facts_native.insert(x);
                                    insts.push(fin(Op::FAdd, vec![x, i.args[2]]));
                                } else {
                                    f.facts_native.insert(dst);
                                    insts.push(fin(Op::FMax { ieee: true }, vec![z, m]));
                                }
                                true
                            }
                            (LM_DROP_A | LM_DROP_B | LM_DROP_SINK_A | LM_DROP_SINK_B, Op::MulLegacy | Op::MadLegacy { .. }) => {
                                let t = if matches!(rule, LM_DROP_A | LM_DROP_SINK_A) { i.args[1] } else { i.args[0] };
                                let z = tmp(f, insts, Op::Const(vec![0]), Ty::F32, vec![]);
                                let c = tmp(f, insts, Op::FCmp(Cc::Eq), Ty::I1, vec![t, z]);
                                let m = tmp(f, insts, Op::FMul, i.ty, i.args[..2].to_vec());
                                if matches!(i.op, Op::MadLegacy { .. }) {
                                    let s = tmp(f, insts, Op::Select, i.ty, vec![c, z, m]);
                                    insts.push(fin(Op::FAdd, vec![s, i.args[2]]));
                                } else {
                                    insts.push(fin(Op::Select, vec![c, z, m]));
                                }
                                true
                            }
                            (MM_NOFIX | MM_SIGN_SINK, Op::FMax { .. } | Op::FMin { .. }) => {
                                // same op; the emitter lowers it bare (no both-zero fixup)
                                f.facts_native.insert(dst);
                                insts.push(i.clone());
                                true
                            }
                            (MED3_NONAN, Op::FMed3 { ieee }) => {
                                // the median chain of bare FMin/FMax, as the reference's med3
                                // computes it when no operand is NaN
                                let ieee = *ieee;
                                let (a, b, c) = (i.args[0], i.args[1], i.args[2]);
                                let lo = tmp(f, insts, Op::FMin { ieee }, i.ty, vec![a, b]);
                                let hi = tmp(f, insts, Op::FMax { ieee }, i.ty, vec![a, b]);
                                let t = tmp(f, insts, Op::FMin { ieee }, i.ty, vec![hi, c]);
                                insts.push(fin(Op::FMax { ieee }, vec![lo, t]));
                                f.facts_native.extend([lo, hi, t, dst]);
                                true
                            }
                            (MUL24_NATIVE, Op::IMul24 { hi: false, signed: false }) => {
                                insts.push(fin(Op::IMul { hi: false, signed: false }, i.args.clone()));
                                true
                            }
                            _ => false,
                        };
                        if applied {
                            log.push((rule, dst));
                        } else {
                            insts.push(i);
                        }
                    }
                }
                Region::If { then, els, .. } => {
                    walk(then, f, want, log);
                    walk(els, f, want, log);
                }
                Region::Loop(b) => walk(b, f, want, log),
                _ => {}
            }
        }
    }
    let mut body = std::mem::take(&mut f.body);
    walk(&mut body, f, &want, &mut log);
    f.body = body;
    let spec_axiom = log
        .iter()
        .map(|(r, v)| plain.as_ref().is_some_and(|p| !p.contains(&Rewrite { node: dd.map[v], rule: *r })))
        .collect();
    DirRewrites { log, spec_axiom, dag: cert_dag, facts: cert }
}
