use std::collections::HashMap;

use crate::{Config, Fact, dag_from_sexp, optimize, rules};

fn run(s: &str, facts: &[(u32, Fact)]) -> (usize, usize) {
    let d = dag_from_sexp(s);
    let f: HashMap<u32, Fact> = facts.iter().copied().collect();
    let (out, rep) = optimize(&d, &f, &Config::default());
    (rep.before_ops, out.map_or(rep.before_ops, |o| o.op_count()))
}

#[test]
fn rules_parse() {
    let n = rules::rules(&rules::Tiers { nan_canonical: true, ieee_denorm: true, contraction: true }).len();
    assert!(n > 200, "{n}");
    assert!(rules::spec_jsonl(&rules::Tiers::default()).lines().count() > 200);
}

#[test]
fn cancels() {
    assert_eq!(run("(sub:i32 (add:i32 %0:i32 %1:i32) %1:i32)", &[]), (2, 0));
}

#[test]
fn shifts_fold() {
    assert_eq!(run("(lshr:i32 (lshr:i32 %0:i32 #3:i32) #4:i32)", &[]), (2, 1));
    assert_eq!(run("(shl:i32 (lshr:i32 %0:i32 #4:i32) #4:i32)", &[]), (2, 1));
}

#[test]
fn select_hoist() {
    assert_eq!(run("(select:i32 %0:i1 (add:i32 %1:i32 %2:i32) (add:i32 %3:i32 %2:i32))", &[]), (3, 2));
    // a cast of two operands of different types must not be hoisted
    assert_eq!(run("(select:i32 %0:i1 (zext:i32 %1:i8) (zext:i32 %2:i16))", &[]), (3, 3));
    assert_eq!(run("(select:i32 %0:i1 (zext:i32 %1:i8) (zext:i32 %2:i8))", &[]), (3, 2));
}

#[test]
fn legacy_guard_with_facts() {
    // select(a == 0 || b == 0, +0, a * b) with a = uitofp(n), n nonzero
    let g = "(select:f32 (or:i1 (fcmp.oeq:i1 (uitofp:f32 %0:i32) #0:f32) (fcmp.oeq:i1 %1:f32 #0:f32)) #0:f32 (fmul:f32 (uitofp:f32 %0:i32) %1:f32))";
    assert_eq!(run(g, &[]), (7, 6));
    assert_eq!(run(g, &[(0, Fact::NONZERO)]), (7, 4));
}

#[test]
fn sign_fixup() {
    let run = |s: &str, f: &[(u32, Fact)]| {
        let mut cfg = Config::default();
        cfg.tiers.contraction = true;
        let d = dag_from_sexp(s);
        let (out, rep) = optimize(&d, &f.iter().copied().collect(), &cfg);
        (rep.before_ops, out.map_or(rep.before_ops, |o| o.op_count()))
    };
    let g = "(select:f32 (fcmp.oeq:i1 (uitofp:f32 %0:i32) #0:f32) #0:f32 (uitofp:f32 %0:i32))";
    assert_eq!(run(g, &[]), (4, 1));
    // a value that may be -0 keeps its fix-up
    let h = "(select:f32 (fcmp.oeq:i1 %0:f32 #0:f32) #0:f32 %0:f32)";
    assert_eq!(run(h, &[]), (2, 2));
}

#[test]
fn compares() {
    assert_eq!(run("(xor:i1 (icmp.ult:i1 %0:i32 %1:i32) #1:i1)", &[]), (2, 1));
    assert_eq!(run("(icmp.ne:i1 (zext:i32 %0:i1) #0:i32)", &[]), (2, 0));
    assert_eq!(run("(and:i1 (icmp.ult:i1 %0:i32 %1:i32) (icmp.ugt:i1 %1:i32 %0:i32))", &[]), (3, 1));
}

fn z3() -> bool {
    std::process::Command::new("z3").arg("-version").output().is_ok()
}

#[test]
fn smt_validates() {
    use crate::smt::{Verdict, proven};
    if !z3() {
        return;
    }
    let p = |a: &str, b: &str| proven(&dag_from_sexp(a), &dag_from_sexp(b), 20_000);
    assert_eq!(p("(select:f32 %0:i1 (fmul:f32 %1:f32 %3:f32) (fmul:f32 %2:f32 %3:f32))", "(fmul:f32 (select:f32 %0:i1 %1:f32 %2:f32) %3:f32)"), Verdict::Proven);
    assert_eq!(p("(lshr:i32 (shl:i32 %0:i32 #4:i32) #4:i32)", "(and:i32 %0:i32 #fffffff:i32)"), Verdict::Proven);
    // not exact: reassociating float adds, and x - 0 -> x under flush-to-zero
    assert_eq!(p("(fadd:f32 (fadd:f32 %0:f32 %1:f32) %2:f32)", "(fadd:f32 %0:f32 (fadd:f32 %1:f32 %2:f32))"), Verdict::Refuted);
    assert_eq!(p("(fsub:f32 %0:f32 #0:f32)", "%0:f32"), Verdict::Refuted);
    // the sign fix-up of a uitofp is a no-op in both environments
    assert_eq!(p("(select:f32 (fcmp.oeq:i1 (uitofp:f32 %0:i32) #0:f32) #0:f32 (uitofp:f32 %0:i32))", "(uitofp:f32 %0:i32)"), Verdict::Proven);
}

#[test]
fn summed_guards_share_one_guard() {
    // legacy(a0, b) + legacy(a1, b): the b == 0 test moves out of both terms
    let g = "(fadd:f32 (select:f32 (or:i1 (fcmp.oeq:i1 %0:f32 #0:f32) (fcmp.oeq:i1 %2:f32 #0:f32)) #0:f32 (fmul:f32 %0:f32 %2:f32)) (select:f32 (or:i1 (fcmp.oeq:i1 %1:f32 #0:f32) (fcmp.oeq:i1 %2:f32 #0:f32)) #0:f32 (fmul:f32 %1:f32 %2:f32)))";
    let d = dag_from_sexp(g);
    let mut cfg = Config::default();
    cfg.tiers.contraction = true;
    let (out, rep) = optimize(&d, &HashMap::new(), &cfg);
    assert!(out.is_some_and(|o| o.op_count() < rep.before_ops));
    // off by default: it changes which value feeds the fadd
    assert_eq!(run(g, &[]).1, run(g, &[]).0 - 1);
}
