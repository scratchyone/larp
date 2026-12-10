//! The rewrite rules, as data ([`Spec`]) that both builds the e-graph
//! rewrites and exports to the SMT prover (`spec_jsonl`).
//!
//! Every rule in the base tier is meant to hold bit for bit for every input,
//! under IEEE denormals and under flush-to-zero alike, NaN payloads included.
//! Rules that need canonical NaN results or IEEE denormals are in their own
//! tiers and off by default. A rule is a template over a type `{t}`;
//! conditions name e-class facts.

use egg::{ConditionalApplier, Id, Pattern, Rewrite, Subst, Var};

use crate::{An, EG, Fact, L, Ty};

#[derive(Clone, Debug)]
pub struct Tiers {
    /// Float add/mul commutativity: exact when the target's NaN results are
    /// canonical (one bit pattern), as larp's interpreter models them.
    pub nan_canonical: bool,
    /// Identities that would drop an operation on a value the target might
    /// flush (x - 0 -> x and the like).
    pub ieee_denorm: bool,
    /// Float rewrites that change which value feeds a float add or multiply
    /// (an fmul becoming or ceasing to be an add's operand): exact in DXIL,
    /// but NVIDIA's driver may contract fmul+fadd into an FMA regardless of
    /// flags (lower.rs notes it applies fast-math folds), which would make
    /// them change bits. Off until the driver's contraction is pinned down.
    pub contraction: bool,
}

impl Default for Tiers {
    fn default() -> Self {
        Tiers { nan_canonical: false, ieee_denorm: false, contraction: false }
    }
}

/// A side condition on a pattern variable.
#[derive(Clone, Debug, PartialEq)]
pub enum Cond {
    /// The variable's e-class is a constant.
    Const(&'static str),
    /// A constant below the type's width.
    ShiftOk(&'static str),
    /// Two constants that differ.
    Differ(&'static str, &'static str),
    /// The e-class has these facts.
    Facts(&'static str, Fact),
    /// The e-class has this type.
    TyIs(&'static str, Ty),
    /// Two e-classes have the same type.
    SameTy(&'static str, &'static str),
}

#[derive(Clone, Debug)]
pub struct Spec {
    pub id: String,
    pub ty: Ty,
    pub lhs: String,
    pub rhs: String,
    pub conds: Vec<Cond>,
    pub tier: &'static str,
}

fn fill(s: &str, t: Ty) -> String {
    let all = format!("#{:x}:{}", t.mask(), t.name());
    s.replace("{all}", &all).replace("{t}", t.name())
}

struct B {
    out: Vec<Spec>,
}

impl B {
    fn r(&mut self, id: &str, tys: &[Ty], lhs: &str, rhs: &str, conds: &[Cond], tier: &'static str) {
        for &t in tys {
            self.out.push(Spec {
                id: format!("{id}.{}", t.name()),
                ty: t,
                lhs: fill(lhs, t),
                rhs: fill(rhs, t),
                conds: conds.to_vec(),
                tier,
            });
        }
    }
    fn both(&mut self, id: &str, tys: &[Ty], a: &str, b: &str, conds: &[Cond], tier: &'static str) {
        self.r(&format!("{id}>"), tys, a, b, conds, tier);
        self.r(&format!("{id}<"), tys, b, a, conds, tier);
    }
}

const ICMP_NEG: [(&str, &str); 5] = [("eq", "ne"), ("ugt", "ule"), ("uge", "ult"), ("sgt", "sle"), ("sge", "slt")];
const ICMP_SWAP: [(&str, &str); 4] = [("ugt", "ult"), ("uge", "ule"), ("sgt", "slt"), ("sge", "sle")];
// `one` is never emitted (AMD treats it as `une`), so it's left out.
const FCMP_NEG: [(&str, &str); 6] = [("oeq", "une"), ("ogt", "ule"), ("oge", "ult"), ("olt", "uge"), ("ole", "ugt"), ("ord", "uno")];
const FCMP_SWAP: [(&str, &str); 4] = [("ogt", "olt"), ("oge", "ole"), ("ugt", "ult"), ("uge", "ule")];
const FCMP_ORDERED: [(&str, &str); 5] = [("ueq", "oeq"), ("ugt", "ogt"), ("uge", "oge"), ("ult", "olt"), ("ule", "ole")];

/// Every rule spec of the enabled tiers.
pub fn specs(t: &Tiers) -> Vec<Spec> {
    use Cond::*;
    let mut b = B { out: Vec::new() };
    let ints = &Ty::INTS;
    let bools = &[Ty::I1];
    let ints_b = &[Ty::I1, Ty::I8, Ty::I16, Ty::I32, Ty::I64];
    let floats = &Ty::FLOATS;
    let all_tys = &[Ty::I1, Ty::I8, Ty::I16, Ty::I32, Ty::I64, Ty::F16, Ty::F32, Ty::F64];

    // integer ring and lattice laws (wrapping, so exact)
    for op in ["add", "mul"] {
        b.r(&format!("{op}.comm"), ints, &format!("({op}:{{t}} ?a ?b)"), &format!("({op}:{{t}} ?b ?a)"), &[], "base");
        b.both(&format!("{op}.assoc"), ints, &format!("({op}:{{t}} ?a ({op}:{{t}} ?b ?c))"), &format!("({op}:{{t}} ({op}:{{t}} ?a ?b) ?c)"), &[], "base");
    }
    for op in ["and", "or", "xor"] {
        b.r(&format!("{op}.comm"), ints_b, &format!("({op}:{{t}} ?a ?b)"), &format!("({op}:{{t}} ?b ?a)"), &[], "base");
        b.both(&format!("{op}.assoc"), ints_b, &format!("({op}:{{t}} ?a ({op}:{{t}} ?b ?c))"), &format!("({op}:{{t}} ({op}:{{t}} ?a ?b) ?c)"), &[], "base");
    }
    b.r("and.idem", ints_b, "(and:{t} ?a ?a)", "?a", &[], "base");
    b.r("or.idem", ints_b, "(or:{t} ?a ?a)", "?a", &[], "base");
    b.r("xor.self", ints_b, "(xor:{t} ?a ?a)", "#0:{t}", &[], "base");
    b.r("sub.self", ints, "(sub:{t} ?a ?a)", "#0:{t}", &[], "base");
    b.r("add.0", ints, "(add:{t} ?a #0:{t})", "?a", &[], "base");
    b.r("mul.1", ints, "(mul:{t} ?a #1:{t})", "?a", &[], "base");
    b.r("mul.0", ints, "(mul:{t} ?a #0:{t})", "#0:{t}", &[], "base");
    b.r("and.0", ints_b, "(and:{t} ?a #0:{t})", "#0:{t}", &[], "base");
    b.r("and.all", ints_b, "(and:{t} ?a {all})", "?a", &[], "base");
    b.r("or.0", ints_b, "(or:{t} ?a #0:{t})", "?a", &[], "base");
    b.r("or.all", ints_b, "(or:{t} ?a {all})", "{all}", &[], "base");
    b.r("xor.0", ints_b, "(xor:{t} ?a #0:{t})", "?a", &[], "base");
    for s in ["shl", "lshr", "ashr"] {
        b.r(&format!("{s}.0"), ints, &format!("({s}:{{t}} ?a #0:{{t}})"), "?a", &[], "base");
    }
    b.r("sub.const", ints, "(sub:{t} ?a ?k)", "(add:{t} ?a (sub:{t} #0:{t} ?k))", &[Const("?k")], "base");
    b.r("sub.add.cancel", ints, "(sub:{t} (add:{t} ?a ?b) ?b)", "?a", &[], "base");
    b.r("add.sub.cancel", ints, "(add:{t} (sub:{t} ?a ?b) ?b)", "?a", &[], "base");
    b.r("mul.factor", ints, "(add:{t} (mul:{t} ?a ?b) (mul:{t} ?a ?c))", "(mul:{t} ?a (add:{t} ?b ?c))", &[], "base");
    b.r("and.or.factor", ints_b, "(or:{t} (and:{t} ?a ?b) (and:{t} ?a ?c))", "(and:{t} ?a (or:{t} ?b ?c))", &[], "base");
    b.r("or.and.factor", ints_b, "(and:{t} (or:{t} ?a ?b) (or:{t} ?a ?c))", "(or:{t} ?a (and:{t} ?b ?c))", &[], "base");
    b.r("and.absorb", ints_b, "(and:{t} ?a (or:{t} ?a ?b))", "?a", &[], "base");
    b.r("or.absorb", ints_b, "(or:{t} ?a (and:{t} ?a ?b))", "?a", &[], "base");

    // shifts by constants
    b.r("shl.shl", ints, "(shl:{t} (shl:{t} ?a ?j) ?k)", "(shl:{t} ?a (add:{t} ?j ?k))", &[ShiftOk("?j"), ShiftOk("?k"), ShiftOk("(add ?j ?k)")], "base");
    b.r("lshr.lshr", ints, "(lshr:{t} (lshr:{t} ?a ?j) ?k)", "(lshr:{t} ?a (add:{t} ?j ?k))", &[ShiftOk("?j"), ShiftOk("?k"), ShiftOk("(add ?j ?k)")], "base");
    b.r("shl.lshr.mask", ints, "(lshr:{t} (shl:{t} ?a ?k) ?k)", "(and:{t} ?a (lshr:{t} {all} ?k))", &[ShiftOk("?k")], "base");
    b.r("lshr.shl.mask", ints, "(shl:{t} (lshr:{t} ?a ?k) ?k)", "(and:{t} ?a (shl:{t} {all} ?k))", &[ShiftOk("?k")], "base");
    b.both("shl.and.dist", ints, "(shl:{t} (and:{t} ?a ?m) ?k)", "(and:{t} (shl:{t} ?a ?k) (shl:{t} ?m ?k))", &[Const("?m"), ShiftOk("?k")], "base");
    b.both("lshr.and.dist", ints, "(lshr:{t} (and:{t} ?a ?m) ?k)", "(and:{t} (lshr:{t} ?a ?k) (lshr:{t} ?m ?k))", &[Const("?m"), ShiftOk("?k")], "base");
    for op in ["and", "or", "xor"] {
        b.r(&format!("shl.{op}.factor"), ints, &format!("({op}:{{t}} (shl:{{t}} ?a ?k) (shl:{{t}} ?b ?k))"), &format!("(shl:{{t}} ({op}:{{t}} ?a ?b) ?k)"), &[ShiftOk("?k")], "base");
        b.r(&format!("lshr.{op}.factor"), ints, &format!("({op}:{{t}} (lshr:{{t}} ?a ?k) (lshr:{{t}} ?b ?k))"), &format!("(lshr:{{t}} ({op}:{{t}} ?a ?b) ?k)"), &[ShiftOk("?k")], "base");
    }
    b.r("shl.add.factor", ints, "(add:{t} (shl:{t} ?a ?k) (shl:{t} ?b ?k))", "(shl:{t} (add:{t} ?a ?b) ?k)", &[ShiftOk("?k")], "base");

    // booleans
    b.r("not.not", bools, "(xor:{t} (xor:{t} ?a #1:{t}) #1:{t})", "?a", &[], "base");
    b.r("demorgan.and", bools, "(and:{t} (xor:{t} ?a #1:{t}) (xor:{t} ?b #1:{t}))", "(xor:{t} (or:{t} ?a ?b) #1:{t})", &[], "base");
    b.r("demorgan.or", bools, "(or:{t} (xor:{t} ?a #1:{t}) (xor:{t} ?b #1:{t}))", "(xor:{t} (and:{t} ?a ?b) #1:{t})", &[], "base");
    b.r("sel.bool.id", bools, "(select:{t} ?c #1:i1 #0:i1)", "?c", &[TyIs("?c", Ty::I1)], "base");
    b.r("sel.bool.not", bools, "(select:{t} ?c #0:i1 #1:i1)", "(xor:i1 ?c #1:i1)", &[], "base");
    b.r("sel.bool.and", bools, "(select:{t} ?c ?a #0:i1)", "(and:i1 ?c ?a)", &[], "base");
    b.r("sel.bool.or", bools, "(select:{t} ?c #1:i1 ?b)", "(or:i1 ?c ?b)", &[], "base");
    b.r("sel.bool.andn", bools, "(select:{t} ?c #0:i1 ?b)", "(and:i1 (xor:i1 ?c #1:i1) ?b)", &[], "base");
    b.r("sel.bool.orn", bools, "(select:{t} ?c ?a #1:i1)", "(or:i1 (xor:i1 ?c #1:i1) ?a)", &[], "base");

    // integer compares (`{t}` is the result, i1; operands are any integer)
    for (p, q) in ICMP_NEG {
        b.both(&format!("icmp.neg.{p}"), bools, &format!("(xor:i1 (icmp.{p}:i1 ?a ?b) #1:i1)"), &format!("(icmp.{q}:i1 ?a ?b)"), &[], "base");
        b.both(&format!("icmp.neg.{q}"), bools, &format!("(xor:i1 (icmp.{q}:i1 ?a ?b) #1:i1)"), &format!("(icmp.{p}:i1 ?a ?b)"), &[], "base");
    }
    for (p, q) in ICMP_SWAP {
        b.r(&format!("icmp.swap.{p}"), bools, &format!("(icmp.{p}:i1 ?a ?b)"), &format!("(icmp.{q}:i1 ?b ?a)"), &[], "base");
        b.r(&format!("icmp.swap.{q}"), bools, &format!("(icmp.{q}:i1 ?a ?b)"), &format!("(icmp.{p}:i1 ?b ?a)"), &[], "base");
    }
    b.r("icmp.eq.comm", bools, "(icmp.eq:i1 ?a ?b)", "(icmp.eq:i1 ?b ?a)", &[], "base");
    b.r("icmp.ne.comm", bools, "(icmp.ne:i1 ?a ?b)", "(icmp.ne:i1 ?b ?a)", &[], "base");
    b.r("icmp.eq.self", bools, "(icmp.eq:i1 ?a ?a)", "#1:i1", &[], "base");
    b.r("icmp.ne.self", bools, "(icmp.ne:i1 ?a ?a)", "#0:i1", &[], "base");
    for ty in [Ty::I8, Ty::I16, Ty::I32, Ty::I64] {
        let z = format!("#0:{}", ty.name());
        b.r(&format!("icmp.eq.xor.{}", ty.name()), bools, &format!("(icmp.eq:i1 (xor:{} ?a ?b) {z})", ty.name()), "(icmp.eq:i1 ?a ?b)", &[], "base");
        b.r(&format!("icmp.ne.xor.{}", ty.name()), bools, &format!("(icmp.ne:i1 (xor:{} ?a ?b) {z})", ty.name()), "(icmp.ne:i1 ?a ?b)", &[], "base");
        b.r(&format!("icmp.eq.sub.{}", ty.name()), bools, &format!("(icmp.eq:i1 (sub:{} ?a ?b) {z})", ty.name()), "(icmp.eq:i1 ?a ?b)", &[], "base");
        b.r(&format!("icmp.ne.zext.{}", ty.name()), bools, &format!("(icmp.ne:i1 (zext:{} ?c) {z})", ty.name()), "?c", &[TyIs("?c", Ty::I1)], "base");
        b.r(&format!("icmp.eq.zext.{}", ty.name()), bools, &format!("(icmp.eq:i1 (zext:{} ?c) {z})", ty.name()), "(xor:i1 ?c #1:i1)", &[TyIs("?c", Ty::I1)], "base");
        b.r(&format!("icmp.eq.sel.{}", ty.name()), bools, &format!("(icmp.eq:i1 (select:{} ?c ?j ?k) ?j)", ty.name()), "?c", &[Differ("?j", "?k")], "base");
        b.r(&format!("icmp.eq.sel2.{}", ty.name()), bools, &format!("(icmp.eq:i1 (select:{} ?c ?j ?k) ?k)", ty.name()), "(xor:i1 ?c #1:i1)", &[Differ("?j", "?k")], "base");
        b.r(&format!("icmp.ne.sel.{}", ty.name()), bools, &format!("(icmp.ne:i1 (select:{} ?c ?j ?k) ?k)", ty.name()), "?c", &[Differ("?j", "?k")], "base");
        b.r(&format!("icmp.ne.sel2.{}", ty.name()), bools, &format!("(icmp.ne:i1 (select:{} ?c ?j ?k) ?j)", ty.name()), "(xor:i1 ?c #1:i1)", &[Differ("?j", "?k")], "base");
    }

    // float compares: exact relabellings, and facts that settle them
    for (p, q) in FCMP_NEG {
        b.r(&format!("fcmp.neg.{p}"), bools, &format!("(xor:i1 (fcmp.{p}:i1 ?a ?b) #1:i1)"), &format!("(fcmp.{q}:i1 ?a ?b)"), &[], "base");
        b.r(&format!("fcmp.neg.{q}"), bools, &format!("(xor:i1 (fcmp.{q}:i1 ?a ?b) #1:i1)"), &format!("(fcmp.{p}:i1 ?a ?b)"), &[], "base");
    }
    for (p, q) in FCMP_SWAP {
        b.r(&format!("fcmp.swap.{p}"), bools, &format!("(fcmp.{p}:i1 ?a ?b)"), &format!("(fcmp.{q}:i1 ?b ?a)"), &[], "base");
        b.r(&format!("fcmp.swap.{q}"), bools, &format!("(fcmp.{q}:i1 ?a ?b)"), &format!("(fcmp.{p}:i1 ?b ?a)"), &[], "base");
    }
    for p in ["oeq", "une", "ord", "uno"] {
        b.r(&format!("fcmp.comm.{p}"), bools, &format!("(fcmp.{p}:i1 ?a ?b)"), &format!("(fcmp.{p}:i1 ?b ?a)"), &[], "base");
    }
    let nn = Fact::NOTNAN;
    for (u, o) in FCMP_ORDERED {
        b.r(&format!("fcmp.notnan.{u}"), bools, &format!("(fcmp.{u}:i1 ?a ?b)"), &format!("(fcmp.{o}:i1 ?a ?b)"), &[Facts("?a", nn), Facts("?b", nn)], "base");
    }
    b.r("fcmp.notnan.ord", bools, "(fcmp.ord:i1 ?a ?b)", "#1:i1", &[Facts("?a", nn), Facts("?b", nn)], "base");
    b.r("fcmp.notnan.uno", bools, "(fcmp.uno:i1 ?a ?b)", "#0:i1", &[Facts("?a", nn), Facts("?b", nn)], "base");
    b.r("fcmp.notnan.oeq.self", bools, "(fcmp.oeq:i1 ?a ?a)", "#1:i1", &[Facts("?a", nn)], "base");
    b.r("fcmp.notnan.une.self", bools, "(fcmp.une:i1 ?a ?a)", "#0:i1", &[Facts("?a", nn)], "base");
    b.r("fcmp.ord.self", bools, "(fcmp.ord:i1 ?a ?a)", "(fcmp.oeq:i1 ?a ?a)", &[], "base");
    b.r("fcmp.uno.self", bools, "(fcmp.uno:i1 ?a ?a)", "(fcmp.une:i1 ?a ?a)", &[], "base");
    for ty in Ty::FLOATS {
        let z = format!("#0:{}", ty.name());
        let nz = Fact::NONZERO;
        b.r(&format!("fcmp.oeq.nonzero.{}", ty.name()), bools, &format!("(fcmp.oeq:i1 ?a {z})"), "#0:i1", &[Facts("?a", nz)], "base");
        b.r(&format!("fcmp.une.nonzero.{}", ty.name()), bools, &format!("(fcmp.une:i1 ?a {z})"), "#1:i1", &[Facts("?a", nz)], "base");
    }

    // selects
    b.r("sel.same", all_tys, "(select:{t} ?c ?a ?a)", "?a", &[], "base");
    b.r("sel.true", all_tys, "(select:{t} #1:i1 ?a ?b)", "?a", &[], "base");
    b.r("sel.false", all_tys, "(select:{t} #0:i1 ?a ?b)", "?b", &[], "base");
    b.r("sel.not", all_tys, "(select:{t} (xor:i1 ?c #1:i1) ?a ?b)", "(select:{t} ?c ?b ?a)", &[], "base");
    b.r("sel.nest.then", all_tys, "(select:{t} ?c (select:{t} ?c ?a ?b) ?d)", "(select:{t} ?c ?a ?d)", &[], "base");
    b.r("sel.nest.else", all_tys, "(select:{t} ?c ?a (select:{t} ?c ?b ?d))", "(select:{t} ?c ?a ?d)", &[], "base");
    b.both("sel.or", all_tys, "(select:{t} ?c ?a (select:{t} ?d ?a ?b))", "(select:{t} (or:i1 ?c ?d) ?a ?b)", &[], "base");
    b.both("sel.and", all_tys, "(select:{t} ?c (select:{t} ?d ?a ?b) ?b)", "(select:{t} (and:i1 ?c ?d) ?a ?b)", &[], "base");
    // a select of two results of one operation is the operation of a select
    for op in ["add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr"] {
        b.r(&format!("sel.hoist.{op}.l"), ints, &format!("(select:{{t}} ?c ({op}:{{t}} ?a ?x) ({op}:{{t}} ?b ?x))"), &format!("({op}:{{t}} (select:{{t}} ?c ?a ?b) ?x)"), &[], "base");
        b.r(&format!("sel.hoist.{op}.r"), ints, &format!("(select:{{t}} ?c ({op}:{{t}} ?x ?a) ({op}:{{t}} ?x ?b))"), &format!("({op}:{{t}} ?x (select:{{t}} ?c ?a ?b))"), &[], "base");
    }
    for op in ["fadd", "fsub", "fmul"] {
        b.r(&format!("sel.hoist.{op}.l"), floats, &format!("(select:{{t}} ?c ({op}:{{t}} ?a ?x) ({op}:{{t}} ?b ?x))"), &format!("({op}:{{t}} (select:{{t}} ?c ?a ?b) ?x)"), &[], "contraction");
        b.r(&format!("sel.hoist.{op}.r"), floats, &format!("(select:{{t}} ?c ({op}:{{t}} ?x ?a) ({op}:{{t}} ?x ?b))"), &format!("({op}:{{t}} ?x (select:{{t}} ?c ?a ?b))"), &[], "contraction");
    }
    // an operation of two selects on one condition is a select of the operation
    // (with constant arms the arm folds: legacy-multiply guards summed share one guard)
    for op in ["add", "sub", "mul", "and", "or", "xor"] {
        b.r(&format!("op.sel.sel.{op}"), ints, &format!("({op}:{{t}} (select:{{t}} ?c ?a ?b) (select:{{t}} ?c ?d ?e))"), &format!("(select:{{t}} ?c ({op}:{{t}} ?a ?d) ({op}:{{t}} ?b ?e))"), &[Const("?a"), Const("?d")], "base");
        b.r(&format!("op.sel.sel.else.{op}"), ints, &format!("({op}:{{t}} (select:{{t}} ?c ?a ?b) (select:{{t}} ?c ?d ?e))"), &format!("(select:{{t}} ?c ({op}:{{t}} ?a ?d) ({op}:{{t}} ?b ?e))"), &[Const("?b"), Const("?e")], "base");
    }
    for op in ["fadd", "fsub", "fmul"] {
        b.r(&format!("op.sel.sel.{op}"), floats, &format!("({op}:{{t}} (select:{{t}} ?c ?a ?b) (select:{{t}} ?c ?d ?e))"), &format!("(select:{{t}} ?c ({op}:{{t}} ?a ?d) ({op}:{{t}} ?b ?e))"), &[Const("?a"), Const("?d")], "contraction");
        b.r(&format!("op.sel.sel.else.{op}"), floats, &format!("({op}:{{t}} (select:{{t}} ?c ?a ?b) (select:{{t}} ?c ?d ?e))"), &format!("(select:{{t}} ?c ({op}:{{t}} ?a ?d) ({op}:{{t}} ?b ?e))"), &[Const("?b"), Const("?e")], "contraction");
    }

    let tys8 = [Ty::I1, Ty::I8, Ty::I16, Ty::I32, Ty::I64, Ty::F16, Ty::F32, Ty::F64];
    for c in ["zext", "sext", "trunc", "bitcast", "uitofp", "sitofp", "fptoui", "fptosi", "fpext", "fptrunc"] {
        for to in tys8 {
            for from in tys8 {
                if !cast_ok(c, from, to) {
                    continue;
                }
                let (f, tn) = (from.name(), to.name());
                b.r(&format!("sel.hoist.{c}.{f}"), &[to], &format!("(select:{tn} ?c ({c}:{tn} ?a) ({c}:{tn} ?b))"), &format!("({c}:{tn} (select:{f} ?c ?a ?b))"), &[TyIs("?a", from), TyIs("?b", from)], "base");
            }
        }
    }

    // casts
    for to in tys8 {
        for mid in tys8 {
            let (m, tn) = (mid.name(), to.name());
            if cast_ok("bitcast", to, mid) {
                b.r(&format!("bitcast.bitcast.{m}"), &[to], &format!("(bitcast:{tn} (bitcast:{m} ?a))"), "?a", &[TyIs("?a", to)], "base");
            }
            if cast_ok("zext", to, mid) {
                b.r(&format!("trunc.zext.{m}"), &[to], &format!("(trunc:{tn} (zext:{m} ?a))"), "?a", &[TyIs("?a", to)], "base");
                b.r(&format!("trunc.sext.{m}"), &[to], &format!("(trunc:{tn} (sext:{m} ?a))"), "?a", &[TyIs("?a", to)], "base");
            }
        }
    }

    // the sign of a zero, settled by facts: x == 0 ? +0 : x is x when x is never -0 or a denormal
    for ty in Ty::FLOATS {
        let z = format!("#0:{}", ty.name());
        b.r(
            &format!("signzero.fixup.{}", ty.name()),
            &[ty],
            &format!("(select:{{t}} (fcmp.oeq:i1 ?a {z}) {z} ?a)"),
            "?a",
            &[Facts("?a", Fact::NOTNEGZ.or(Fact::NODENORM))],
            // the fix-up's operand may be an fmul that would then feed an add directly
            "contraction",
        );
    }

    // floats
    // a + a <-> a * 2: fails when fadd and fmul flush denormals differently, and is contraction-sensitive
    if t.contraction {
        b.both("fadd.twice", floats, "(fadd:{t} ?a ?a)", "(fmul:{t} ?a #2:{t})", &[], "pending-const");
    }
    if t.nan_canonical {
        b.r("fadd.comm", floats, "(fadd:{t} ?a ?b)", "(fadd:{t} ?b ?a)", &[], "nan_canonical");
        b.r("fmul.comm", floats, "(fmul:{t} ?a ?b)", "(fmul:{t} ?b ?a)", &[], "nan_canonical");
    }
    if t.ieee_denorm {
        b.r("fsub.zero", floats, "(fsub:{t} ?a #0:{t})", "?a", &[Facts("?a", Fact::NOTNAN)], "ieee_denorm");
    }
    // `fadd.twice` needs the constant 2.0 per type, which the template can't
    // spell: it is filled in below and the placeholder dropped.
    let mut out: Vec<Spec> = Vec::new();
    for mut s in b.out {
        // a float rule whose result is one of its operands can put an fmul
        // straight in front of an add that a select or bitcast used to
        // separate: contraction-sensitive (and it could make two pipelines
        // that share a position computation contract differently)
        if s.ty.is_float() && s.rhs.starts_with('?') {
            s.tier = "contraction";
        }
        if s.tier == "contraction" && !t.contraction {
            continue;
        }
        if s.tier == "pending-const" {
            let two = match s.ty {
                Ty::F16 => 0x4000u64,
                Ty::F32 => 0x4000_0000,
                Ty::F64 => 0x4000_0000_0000_0000,
                _ => continue,
            };
            let fix = |x: &str| x.replace(&format!("#2:{}", s.ty.name()), &format!("#{two:x}:{}", s.ty.name()));
            out.push(Spec { lhs: fix(&s.lhs), rhs: fix(&s.rhs), tier: "contraction", ..s });
        } else {
            out.push(s);
        }
    }
    out
}

fn var(s: &str) -> Var {
    s.parse().expect("var")
}

fn check(eg: &mut EG, subst: &Subst, ty: Ty, conds: &[Cond]) -> bool {
    let cls = |eg: &EG, v: &str| -> Option<Id> { subst.get(var(v)).map(|&i| eg.find(i)) };
    for c in conds {
        let ok = match c {
            Cond::Const(v) => cls(eg, v).is_some_and(|i| eg[i].data.k.is_some()),
            Cond::ShiftOk(v) => {
                if let Some(inner) = v.strip_prefix("(add ").and_then(|s| s.strip_suffix(')')) {
                    let mut it = inner.split(' ');
                    let (a, b) = (it.next().unwrap_or(""), it.next().unwrap_or(""));
                    match (cls(eg, a).and_then(|i| eg[i].data.k), cls(eg, b).and_then(|i| eg[i].data.k)) {
                        (Some(x), Some(y)) => x.checked_add(y).is_some_and(|s| s < u64::from(ty.bits())),
                        _ => false,
                    }
                } else {
                    cls(eg, v).and_then(|i| eg[i].data.k).is_some_and(|k| k < u64::from(ty.bits()))
                }
            }
            Cond::Differ(a, b) => match (cls(eg, a).and_then(|i| eg[i].data.k), cls(eg, b).and_then(|i| eg[i].data.k)) {
                (Some(x), Some(y)) => x != y,
                _ => false,
            },
            Cond::Facts(v, f) => cls(eg, v).is_some_and(|i| eg[i].data.facts.has(*f)),
            Cond::TyIs(v, t) => cls(eg, v).is_some_and(|i| eg[i].data.ty == *t),
            Cond::SameTy(a, b) => match (cls(eg, a), cls(eg, b)) {
                (Some(x), Some(y)) => eg[x].data.ty == eg[y].data.ty,
                _ => false,
            },
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Whether `c` casts `from` to `to`.
pub fn cast_ok(c: &str, from: Ty, to: Ty) -> bool {
    let (fi, ti) = (!from.is_float(), !to.is_float());
    match c {
        "zext" | "sext" => fi && ti && from.bits() < to.bits(),
        "trunc" => fi && ti && from.bits() > to.bits(),
        "bitcast" => from != to && from.bits() == to.bits() && from != Ty::I1,
        "uitofp" | "sitofp" => fi && !ti,
        "fptoui" | "fptosi" => !fi && ti,
        "fpext" => !fi && !ti && from.bits() < to.bits(),
        "fptrunc" => !fi && !ti && from.bits() > to.bits(),
        _ => false,
    }
}

/// The e-graph rewrites of the enabled tiers.
pub fn rules(t: &Tiers) -> Vec<Rewrite<L, An>> {
    let mut out = Vec::new();
    for s in specs(t) {
        let lhs: Pattern<L> = s.lhs.parse().unwrap_or_else(|e| panic!("{}: {}: {e}", s.id, s.lhs));
        let rhs: Pattern<L> = s.rhs.parse().unwrap_or_else(|e| panic!("{}: {}: {e}", s.id, s.rhs));
        let (conds, ty) = (s.conds.clone(), s.ty);
        let cond = move |eg: &mut EG, _id: Id, subst: &Subst| check(eg, subst, ty, &conds);
        out.push(Rewrite::new(s.id.clone(), lhs, ConditionalApplier { condition: cond, applier: rhs }).expect("rule"));
    }
    out
}

/// The rule specs as JSON lines for the prover: `id`, `ty`, `lhs`, `rhs`,
/// `cond`, `tier`, in the prover's s-expression vocabulary.
pub fn spec_jsonl(t: &Tiers) -> String {
    let mut s = String::new();
    for (k, r) in specs(&Tiers { nan_canonical: true, ieee_denorm: true, contraction: true }).into_iter().enumerate() {
        if (r.tier == "nan_canonical" && !t.nan_canonical) || (r.tier == "ieee_denorm" && !t.ieee_denorm) || (r.tier == "contraction" && !t.contraction) {
            continue;
        }
        let conds: Vec<String> = r
            .conds
            .iter()
            .map(|c| match c {
                Cond::Const(v) => format!("(const {v})"),
                Cond::ShiftOk(v) => format!("(ult {v} {})", r.ty.bits()),
                Cond::Differ(a, b) => format!("(distinct_consts {a} {b})"),
                Cond::Facts(v, f) => {
                    let mut names = Vec::new();
                    for (bit, n) in [(Fact::NONZERO, "nonzero"), (Fact::NOTNAN, "notnan"), (Fact::FINITE, "finite"), (Fact::NOTNEGZ, "not_negzero"), (Fact::NONNEG, "nonneg"), (Fact::NODENORM, "nodenorm")] {
                        if f.has(bit) {
                            names.push(format!("({n} {v})"));
                        }
                    }
                    names.join(" ")
                }
                Cond::TyIs(v, t) => format!("(type {v} {})", t.name()),
                Cond::SameTy(a, b) => format!("(same_type {a} {b})"),
            })
            .collect();
        s.push_str(&format!(
            "{{\"num\":{},\"id\":\"{}\",\"ty\":\"{}\",\"lhs\":\"{}\",\"rhs\":\"{}\",\"cond\":[{}],\"tier\":\"{}\"}}\n",
            1000 + k,
            r.id,
            r.ty.name(),
            r.lhs,
            r.rhs,
            conds.iter().map(|c| format!("\"{c}\"")).collect::<Vec<_>>().join(","),
            r.tier
        ));
    }
    s
}
