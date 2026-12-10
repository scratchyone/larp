//! Tier B replay (`cert`) on small synthetic modules: what it must show
//! equal without a solver, what it may show equal only through a solver
//! query, and what it must never show equal.

use super::cert::replay;
use super::{Attr, Bin, Module, Term, Ty, V, pred};

struct Kit {
    m: Module,
    f32t: Ty,
    i32t: Ty,
    input: V,
    output: V,
    binary: V,
}

fn kit() -> Kit {
    let mut m = Module::default();
    let void = m.void();
    let i32t = m.int(32);
    let i8t = m.int(8);
    let f32t = m.float();
    let main_ty = m.func_ty(void, vec![]);
    m.function("main", main_ty, None, true);
    let in_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
    let input = m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
    let out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
    let output = m.function("dx.op.storeOutput.f32", out_ty, Some(Attr::NoUnwind), false);
    let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
    let binary = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
    Kit { m, f32t, i32t, input, output, binary }
}

impl Kit {
    fn load(&mut self, b: usize, k: u32) -> V {
        let (op, z, row) = (self.m.i32(4), self.m.i32(0), self.m.i32(k));
        let col = self.m.i8(0);
        self.m.call(b, self.input, vec![op, row, z, col, z])
    }
    fn store(&mut self, b: usize, k: u32, v: V) {
        let (op, z, row) = (self.m.i32(5), self.m.i32(0), self.m.i32(k));
        let col = self.m.i8(0);
        self.m.call(b, self.output, vec![op, row, z, col, v]);
    }
    fn bin(&mut self, b: usize, op: u32, x: V, y: V) -> V {
        let op = self.m.i32(op);
        self.m.call(b, self.binary, vec![op, x, y])
    }
}

fn straight(body: impl Fn(&mut Kit, usize, V, V, V) -> V) -> Module {
    let mut k = kit();
    let b = k.m.new_block();
    let (x, y, z) = (k.load(b, 0), k.load(b, 1), k.load(b, 2));
    let r = body(&mut k, b, x, y, z);
    k.store(b, 0, r);
    k.m.terminate(b, Term::Ret);
    k.m
}

/// `if (cond(x, y)) out = x + z else out = y * z`, written with `pred` and
/// the branch arms in the given order.
fn diamond(p: u8, swap: bool, negate: bool) -> Module {
    let mut k = kit();
    let e = k.m.new_block();
    let t = k.m.new_block();
    let f = k.m.new_block();
    let j = k.m.new_block();
    let (x, y, z) = (k.load(e, 0), k.load(e, 1), k.load(e, 2));
    let mut c = k.m.cmp(e, p, x, y);
    if negate {
        let one = k.m.bool(true);
        c = k.m.bin(e, Bin::Xor, c, one);
    }
    let (a, b) = if swap { (f, t) } else { (t, f) };
    k.m.terminate(e, Term::CondBr(c, a, b));
    let s = k.m.bin(t, Bin::Add, x, z);
    k.m.terminate(t, Term::Br(j));
    let q = k.m.bin(f, Bin::Mul, y, z);
    k.m.terminate(f, Term::Br(j));
    let phi = k.m.phi(j, k.f32t);
    k.m.set_phi(phi, vec![(s, t), (q, f)]);
    k.store(j, 0, phi);
    k.m.terminate(j, Term::Ret);
    k.m
}

fn have_solver() -> bool {
    std::process::Command::new(std::env::var("LARP_SMT").unwrap_or_else(|_| "z3".into())).arg("-version").output().is_ok()
}

#[test]
fn the_same_module_replays_without_a_solver() {
    let a = straight(|k, b, x, y, z| {
        let p = k.m.bin(b, Bin::Mul, x, y);
        k.m.bin(b, Bin::Add, p, z)
    });
    let r = replay(&a, &a.clone(), 1).unwrap();
    assert_eq!((r.effects, r.queries), (1, 0));
}

#[test]
fn order_of_pure_code_and_commuted_operands_need_no_solver() {
    let r = straight(|k, b, x, y, z| {
        let p = k.m.bin(b, Bin::Mul, x, y);
        let s = k.bin(b, 35, p, z);
        k.m.bin(b, Bin::Add, s, x)
    });
    let c = straight(|k, b, x, y, z| {
        let p = k.m.bin(b, Bin::Mul, y, x);
        let s = k.bin(b, 35, p, z);
        k.m.bin(b, Bin::Add, x, s)
    });
    assert_eq!(replay(&r, &c, 1).unwrap().queries, 0);
}

#[test]
fn a_branch_written_negated_with_swapped_arms_needs_no_solver() {
    // olt(x, y) taken to `then` against uge(x, y) (its complement) taken to
    // `else`, and against xor(olt, true) the same way
    let r = diamond(pred::OLT, false, false);
    assert_eq!(replay(&r, &diamond(pred::UGE, true, false), 1).unwrap().queries, 0);
    assert_eq!(replay(&r, &diamond(pred::OLT, true, true), 1).unwrap().queries, 0);
    // ogt(y, x) is olt(x, y) with its operands swapped: built by hand below
}

#[test]
fn a_different_branch_is_never_equal() {
    let r = diamond(pred::OLT, false, false);
    // ult differs from olt on NaN
    assert!(replay(&r, &diamond(pred::ULT, false, false), 5_000).is_err());
    // the arms swapped without negating
    assert!(replay(&r, &diamond(pred::OLT, true, false), 5_000).is_err());
}

#[test]
fn a_guard_equal_only_by_compare_semantics_takes_a_solver() {
    // store under olt(x,y) | ogt(x,y) against store under not(ueq(x,y)):
    // the same predicate (ordered and unequal), as two different atoms
    let build = |one: bool| {
        let mut k = kit();
        let e = k.m.new_block();
        let t = k.m.new_block();
        let j = k.m.new_block();
        let (x, y) = (k.load(e, 0), k.load(e, 1));
        let c = if one {
            let a = k.m.cmp(e, pred::OLT, x, y);
            let b = k.m.cmp(e, pred::OGT, x, y);
            k.m.bin(e, Bin::Or, a, b)
        } else {
            let u = k.m.cmp(e, pred::UEQ, x, y);
            let tr = k.m.bool(true);
            k.m.bin(e, Bin::Xor, u, tr)
        };
        k.m.terminate(e, Term::CondBr(c, t, j));
        k.store(t, 0, x);
        k.m.terminate(t, Term::Br(j));
        k.m.terminate(j, Term::Ret);
        k.m
    };
    let (r, c) = (build(true), build(false));
    if !have_solver() {
        eprintln!("no SMT solver: skipped");
        return;
    }
    let got = replay(&r, &c, 20_000).unwrap();
    assert_eq!(got.guards, 1);
    // and ordered-or-unequal is not the same as unordered-or-unequal
    let wrong = {
        let mut k = kit();
        let e = k.m.new_block();
        let t = k.m.new_block();
        let j = k.m.new_block();
        let (x, y) = (k.load(e, 0), k.load(e, 1));
        let c = k.m.cmp(e, pred::UNE, x, y);
        k.m.terminate(e, Term::CondBr(c, t, j));
        k.store(t, 0, x);
        k.m.terminate(t, Term::Br(j));
        k.m.terminate(j, Term::Ret);
        k.m
    };
    assert!(replay(&r, &wrong, 20_000).is_err());
}

#[test]
fn arguments_written_differently_are_proven_as_regions() {
    let r = straight(|k, b, x, _, _| {
        let two = k.m.f32(2f32.to_bits());
        k.m.bin(b, Bin::Mul, x, two)
    });
    let c = straight(|k, b, x, _, _| k.m.bin(b, Bin::Add, x, x));
    if !have_solver() {
        assert!(replay(&r, &c, 20_000).is_err());
        return;
    }
    let got = replay(&r, &c, 20_000).unwrap();
    assert_eq!(got.regions + got.sites, 1, "proven as a region or as a substituted site");
}

#[test]
fn arguments_that_differ_are_never_equal() {
    let r = straight(|k, b, x, y, _| k.m.bin(b, Bin::Add, x, y));
    let c = straight(|k, b, x, y, _| k.m.bin(b, Bin::Sub, x, y));
    assert!(replay(&r, &c, 20_000).is_err());
    // legacy multiply's guard is not a plain multiply (0 * inf)
    let r = straight(|k, b, x, y, _| {
        let zero = k.m.f32(0);
        let p = k.m.bin(b, Bin::Mul, x, y);
        let xz = k.m.cmp(b, pred::OEQ, x, zero);
        let yz = k.m.cmp(b, pred::OEQ, y, zero);
        let any = k.m.bin(b, Bin::Or, xz, yz);
        k.m.select(b, any, zero, p)
    });
    let c = straight(|k, b, x, y, _| k.m.bin(b, Bin::Mul, x, y));
    assert!(replay(&r, &c, 20_000).is_err());
    // FMax of +0/-0 depends on operand order: never commuted
    let r = straight(|k, b, x, y, _| k.bin(b, 35, x, y));
    let c = straight(|k, b, x, y, _| k.bin(b, 35, y, x));
    assert!(replay(&r, &c, 20_000).is_err());
}

#[test]
fn effects_in_another_order_are_never_equal() {
    let build = |swap: bool| {
        let mut k = kit();
        let b = k.m.new_block();
        let (x, y) = (k.load(b, 0), k.load(b, 1));
        if swap {
            k.store(b, 1, y);
            k.store(b, 0, x);
        } else {
            k.store(b, 0, x);
            k.store(b, 1, y);
        }
        k.m.terminate(b, Term::Ret);
        k.m
    };
    assert!(replay(&build(false), &build(true), 20_000).is_err());
}

#[test]
fn an_undef_where_the_reference_has_a_value_is_never_equal() {
    let r = straight(|_, _, x, _, _| x);
    let c = straight(|k, _, _, _, _| {
        let t = k.f32t;
        k.m.undef(t)
    });
    assert!(replay(&r, &c, 20_000).is_err());
}

// ---- HOME-3120's probes, on the replay path: each must fail closed ----

#[test]
fn wave_reads_are_not_functions_of_their_own_arguments() {
    // select(x == y, rlf(x), rlf(y)) against rlf(y): equal per lane only if
    // a wave read were a function of this lane's argument
    let mk = |cand: bool| {
        let mut k = kit();
        let wty = k.m.func_ty(k.f32t, vec![k.i32t, k.f32t]);
        let rlf = k.m.function("dx.op.waveReadLaneFirst.f32", wty, Some(Attr::NoUnwind), false);
        let b = k.m.new_block();
        let (x, y) = (k.load(b, 0), k.load(b, 1));
        let op = k.m.i32(118);
        let a = k.m.call(b, rlf, vec![op, x]);
        let c = k.m.call(b, rlf, vec![op, y]);
        let out = if cand {
            c
        } else {
            let xi = k.m.cast(b, super::Cast::Bitcast, x, k.i32t);
            let yi = k.m.cast(b, super::Cast::Bitcast, y, k.i32t);
            let same = k.m.cmp(b, pred::EQ, xi, yi);
            k.m.select(b, same, a, c)
        };
        k.store(b, 0, out);
        k.m.terminate(b, Term::Ret);
        k.m
    };
    assert!(replay(&mk(false), &mk(true), 20_000).is_err());
    // two reads of the same argument are still two reads
    let twice = |cand: bool| {
        let mut k = kit();
        let wty = k.m.func_ty(k.f32t, vec![k.i32t, k.f32t]);
        let rlf = k.m.function("dx.op.waveReadLaneFirst.f32", wty, Some(Attr::NoUnwind), false);
        let b = k.m.new_block();
        let x = k.load(b, 0);
        let op = k.m.i32(118);
        let a = k.m.call(b, rlf, vec![op, x]);
        let c = k.m.call(b, rlf, vec![op, x]);
        k.store(b, 0, if cand { c } else { a });
        k.m.terminate(b, Term::Ret);
        k.m
    };
    assert!(replay(&twice(false), &twice(true), 20_000).is_err());
    assert!(replay(&twice(false), &twice(false).clone(), 20_000).is_ok());
}

#[test]
fn implicit_derivative_samples_never_move_under_a_branch() {
    let mk = |cand: bool| {
        let mut k = kit();
        let sty = k.m.func_ty(k.f32t, vec![k.i32t, k.f32t]);
        let sample = k.m.function("dx.op.sample.f32", sty, Some(Attr::ReadOnly), false);
        let e = k.m.new_block();
        let t = k.m.new_block();
        let j = k.m.new_block();
        let (x, y) = (k.load(e, 0), k.load(e, 1));
        let op = k.m.i32(60);
        let s = if cand { None } else { Some(k.m.call(e, sample, vec![op, x])) };
        let zero = k.m.f32(0);
        let c = k.m.cmp(e, pred::OGT, y, zero);
        k.m.terminate(e, Term::CondBr(c, t, j));
        let s = s.unwrap_or_else(|| k.m.call(t, sample, vec![op, x]));
        k.store(t, 0, s);
        k.m.terminate(t, Term::Br(j));
        k.m.terminate(j, Term::Ret);
        k.m
    };
    assert!(replay(&mk(false), &mk(true), 20_000).is_err());
    assert!(replay(&mk(true), &mk(false), 20_000).is_err());
    assert!(replay(&mk(false), &mk(false).clone(), 20_000).is_ok());
}

#[test]
fn a_branch_to_one_block_keeps_both_edges() {
    let r = straight(|_, _, x, _, _| x);
    let mut k = kit();
    let e = k.m.new_block();
    let bb = k.m.new_block();
    let x = k.load(e, 0);
    k.store(e, 0, x);
    let t = k.m.bool(true);
    k.m.terminate(e, Term::CondBr(t, bb, bb));
    k.store(bb, 1, x);
    k.m.terminate(bb, Term::Ret);
    assert!(replay(&r, &k.m, 20_000).is_err());
    // and a store under br c, B, B runs whatever c is
    let mk = |split: bool| {
        let mut k = kit();
        let e = k.m.new_block();
        let bb = k.m.new_block();
        let (x, y) = (k.load(e, 0), k.load(e, 1));
        let zero = k.m.f32(0);
        let c = k.m.cmp(e, pred::OLT, y, zero);
        if split {
            k.m.terminate(e, Term::CondBr(c, bb, bb));
        } else {
            k.m.terminate(e, Term::Br(bb));
        }
        k.store(bb, 0, x);
        k.m.terminate(bb, Term::Ret);
        k.m
    };
    assert_eq!(replay(&mk(false), &mk(true), 1).unwrap().queries, 0);
}

#[test]
fn resource_properties_are_part_of_the_handle() {
    // annotateHandle with another format is another handle
    let mk = |props: u32| {
        let mut k = kit();
        let void = k.m.void();
        let h = k.m.int(32);
        let ann_ty = k.m.func_ty(h, vec![k.i32t, h, k.i32t]);
        let ann = k.m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let st_ty = k.m.func_ty(void, vec![k.i32t, h, k.f32t]);
        let st = k.m.function("dx.op.bufferStore.f32", st_ty, Some(Attr::NoUnwind), false);
        let b = k.m.new_block();
        let x = k.load(b, 0);
        let (op, raw, p) = (k.m.i32(216), k.m.i32(7), k.m.i32(props));
        let hd = k.m.call(b, ann, vec![op, raw, p]);
        let op = k.m.i32(69);
        k.m.call(b, st, vec![op, hd, x]);
        k.m.terminate(b, Term::Ret);
        k.m
    };
    assert!(replay(&mk(1), &mk(2), 20_000).is_err());
    assert!(replay(&mk(1), &mk(1), 1).is_ok());
}
