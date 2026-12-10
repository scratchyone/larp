//! The lift on synthetic GFX10 programs (tests/programs/*.s, assembled by tests/gen.py).

mod programs;

use larp_decomp::ir::{Function, Op, Region};
use larp_decomp::lift::{LiftInput, Lifted, lift};

fn lifted(words: &[u32], wave64: bool) -> Lifted {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = larp_shader::ir::build(&code, wave64, 32).expect("ir::build");
    let st = larp_shader::structure::structure(&p).expect("structure");
    let l = lift(&LiftInput { program: &p, structured: &st, native: None, io: None, resources: None }).expect("lift");
    check_wellformed(&l.function);
    eprintln!("{}", l.function);
    eprintln!("{:?}", l.stats);
    l
}

/// Every value is defined once, before its uses in program order, and each instruction's
/// result exists iff its type is not void.
fn check_wellformed(f: &Function) {
    let mut defined = vec![false; f.values.len()];
    fn walk(f: &Function, rs: &[Region], defined: &mut Vec<bool>) {
        for r in rs {
            match r {
                Region::Block(is) => {
                    for i in is {
                        for a in &i.args {
                            assert!(defined[a.0 as usize], "{a} used before it is defined in {:?}", i.op);
                        }
                        assert_eq!(i.dst.is_some(), !i.ty.is_void(), "{:?}", i.op);
                        if let Some(d) = i.dst {
                            assert!(!defined[d.0 as usize], "{d} defined twice");
                            assert_eq!(f.values[d.0 as usize].ty, i.ty);
                            defined[d.0 as usize] = true;
                        }
                    }
                }
                Region::If { cond, then, els } => {
                    assert!(defined[cond.0 as usize], "if on undefined {cond}");
                    assert_eq!(f.ty(*cond), larp_decomp::ir::Ty::I1);
                    walk(f, then, defined);
                    walk(f, els, defined);
                }
                Region::Loop(b) => walk(f, b, defined),
                _ => {}
            }
        }
    }
    walk(f, &f.body, &mut defined);
}

fn count(f: &Function, pred: impl Fn(&Op) -> bool) -> usize {
    f.insts().iter().filter(|i| pred(&i.op)).count()
}

fn shape(rs: &[Region]) -> String {
    let mut s = String::new();
    for r in rs {
        match r {
            Region::Block(_) => {}
            Region::If { then, els, .. } => s += &format!("if({})else({})", shape(then), shape(els)),
            Region::Loop(b) => s += &format!("loop({})", shape(b)),
            Region::Break => s += "break;",
            Region::Continue => s += "continue;",
            Region::Return => s += "return;",
            Region::Discard => s += "discard;",
        }
    }
    s
}

#[test]
fn divergent_if_has_no_exec_and_one_if() {
    let l = lifted(programs::DIVERGENT_IF, false);
    let f = &l.function;
    assert_eq!(f.machine_ops(), 0, "{:?}", l.stats.machine_by_name);
    assert_eq!(shape(&f.body), "if()else()return;");
    assert_eq!(count(f, |o| matches!(o, Op::FMul)), 1);
    assert_eq!(count(f, |o| matches!(o, Op::FAdd)), 1);
    assert_eq!(count(f, |o| matches!(o, Op::FCmp(_))), 1);
    // the mask moves (s_and_saveexec, s_or exec) make no code
    assert_eq!(count(f, |o| matches!(o, Op::Ballot)), 0);
    assert_eq!(count(f, |o| matches!(o, Op::Store { .. })), 1);
}

#[test]
fn if_else_structures_both_arms() {
    let l = lifted(programs::IF_ELSE, false);
    let f = &l.function;
    assert_eq!(f.machine_ops(), 0, "{:?}", l.stats.machine_by_name);
    assert_eq!(count(f, |o| matches!(o, Op::Store { .. })), 1);
    assert!(shape(&f.body).matches("if(").count() >= 2, "{}", shape(&f.body));
}

#[test]
fn uniform_loop_is_a_loop_with_uniform_values() {
    let l = lifted(programs::UNIFORM_LOOP, false);
    let f = &l.function;
    assert_eq!(f.machine_ops(), 0, "{:?}", l.stats.machine_by_name);
    assert!(shape(&f.body).starts_with("loop("), "{}", shape(&f.body));
    assert_eq!(l.stats.structure.loops, 1);
    let cmp = f.insts().into_iter().find(|i| matches!(i.op, Op::ICmp(_))).expect("the compare");
    assert_eq!(f.values[cmp.dst.expect("a result").0 as usize].uniformity, larp_decomp::ir::Uniformity::Uniform);
}

#[test]
fn divergent_loop_breaks_per_lane() {
    let l = lifted(programs::DIVERGENT_LOOP, false);
    let f = &l.function;
    assert_eq!(f.machine_ops(), 0, "{:?}", l.stats.machine_by_name);
    assert_eq!(l.stats.structure.loops, 1);
    assert!(shape(&f.body).contains("break;"), "{}", shape(&f.body));
    assert_eq!(count(f, |o| matches!(o, Op::FMul)), 1);
}

#[test]
fn pairs64_are_typed_values() {
    let l = lifted(programs::PAIRS64, false);
    let f = &l.function;
    assert_eq!(f.machine_ops(), 0, "{:?}", l.stats.machine_by_name);
    let mul = f.insts().into_iter().find(|i| matches!(i.op, Op::FMul)).expect("the f64 mul");
    assert_eq!(mul.ty, larp_decomp::ir::Ty::F64);
    // the f64 chain reads each result back as the same value: no re-packing between them
    // packed: v[0:1] (two inputs) and the descriptor, once
    assert_eq!(count(f, |o| matches!(o, Op::Vector)), 2);
    assert_eq!(count(f, |o| matches!(o, Op::Bitcast)), 4, "f32 in, f64 results out to i32x2 for the stores");
}

#[test]
fn f16_pack_and_select() {
    let l = lifted(programs::F16_PACK, false);
    let f = &l.function;
    assert_eq!(f.machine_ops(), 0, "{:?}", l.stats.machine_by_name);
    assert_eq!(count(f, |o| matches!(o, Op::CvtPkRtz)), 1);
    assert_eq!(count(f, |o| matches!(o, Op::Select)), 1);
}

#[test]
fn lanes_spills_loads_samples_exports() {
    let l = lifted(programs::LANES, false);
    let f = &l.function;
    assert_eq!(f.machine_ops(), 0, "{:?}", l.stats.machine_by_name);
    assert_eq!(count(f, |o| matches!(o, Op::Sample { .. })), 1);
    assert_eq!(count(f, |o| matches!(o, Op::Export { .. })), 1);
    assert_eq!(count(f, |o| matches!(o, Op::MulLegacy)), 1);
    assert_eq!(count(f, |o| matches!(o, Op::ReadFirstLane)), 1);
}

#[test]
fn halves_keep_the_other_half_and_pack() {
    let l = lifted(programs::HALVES, false);
    let f = &l.function;
    assert_eq!(f.machine_ops(), 0, "{:?}", l.stats.machine_by_name);
    assert_eq!(count(f, |o| matches!(o, Op::FCvt { .. })), 1);
    let pk = f.insts().into_iter().filter(|i| matches!(i.op, Op::Fma) && i.ty == larp_decomp::ir::Ty::v(larp_decomp::ir::Scalar::F16, 2)).count();
    assert_eq!(pk, 1);
    assert_eq!(count(f, |o| matches!(o, Op::FNeg)), 2);
}

#[test]
fn guarded_effects_run_under_an_if() {
    let l = lifted(programs::GUARDED_W64, true);
    let f = &l.function;
    assert_eq!(f.machine_ops(), 0, "{:?}", l.stats.machine_by_name);
    assert!(f.wave64);
    // the load and the first store under the compare; the last store in every lane
    let s = shape(&f.body);
    assert_eq!(s.matches("if(").count(), 2, "{s}");
    assert_eq!(count(f, |o| matches!(o, Op::Store { .. })), 2);
    assert_eq!(count(f, |o| matches!(o, Op::Load { .. })), 1);
    // the load's own result is in the correspondence (the register then holds a variable)
    let load = f.insts().into_iter().find(|i| matches!(i.op, Op::Load { .. })).and_then(|i| i.dst).expect("the load");
    assert!(f.map.results.values().any(|p| p.value == load && p.elem == 0));
}

/// A scalar the console's wave computes inside a divergent `if` is the whole wave's after
/// the join (the diff test against rdna2-sem showed a per-lane phi gets it wrong): the
/// join picks the value of the way taken latest in the code by any lane.
#[test]
fn scalar_through_a_divergent_join_is_the_waves() {
    let l = lifted(programs::SCALAR_IN_DIVERGENT, false);
    let f = &l.function;
    assert_eq!(f.machine_ops(), 0, "{:?}", l.stats.machine_by_name);
    assert_eq!(count(f, |o| matches!(o, Op::ReadFirstWhere)), 1);
    assert_eq!(count(f, |o| matches!(o, Op::WaveMax)), 1);
}

/// A scalar counted in a loop lanes leave at different iterations, read after the loop:
/// the console's value is the wave's last iteration's, so the exit takes the value of the
/// lanes that iterated most.
#[test]
fn scalar_out_of_a_divergent_loop_is_the_waves() {
    let l = lifted(programs::SCALAR_OUT_OF_LOOP, false);
    let f = &l.function;
    assert_eq!(f.machine_ops(), 0, "{:?}", l.stats.machine_by_name);
    assert!(count(f, |o| matches!(o, Op::ReadFirstWhere)) >= 1);
}

/// DESIGN.md 4.1: the position/depth slice is tagged INVARIANT, the rest is not.
#[test]
fn position_slice_is_invariant() {
    let l = lifted(programs::POSITION, false);
    let f = &l.function;
    let muls: Vec<_> = f.insts().into_iter().filter(|i| matches!(i.op, Op::FMul)).collect();
    assert_eq!(muls.len(), 2);
    let inv: Vec<bool> = muls.iter().map(|i| f.invariant.contains(&i.dst.expect("a result"))).collect();
    assert_eq!(inv, vec![true, false]);
    let add = f.insts().into_iter().find(|i| matches!(i.op, Op::FAdd)).expect("the add");
    assert!(f.invariant.contains(&add.dst.expect("a result")));
}

#[test]
fn reductions_dpp_permlane_and_a_guarded_readfirstlane() {
    let l = lifted(programs::REDUCE, false);
    let f = &l.function;
    assert_eq!(f.machine_ops(), 0, "{:?}", l.stats.machine_by_name);
    assert_eq!(count(f, |o| matches!(o, Op::DppWrites(_))), 2);
    assert_eq!(count(f, |o| matches!(o, Op::Lanes(_))), 3);
    assert_eq!(count(f, |o| matches!(o, Op::ReadFirstWhere)), 1);
}
