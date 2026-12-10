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
    let n = rules::rules(&rules::Tiers { nan_canonical: true, ieee_denorm: true }).len();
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
