use crate::bridge::{BlockDef, ConstDef, FuncDef, InstDef, OpDef, Snapshot, TermDef, TyDef, Val};
use crate::ir::{Node, Op};
use crate::linear::{LTerm, Ssa, linearize, renumber, simplify};
use crate::{lift, passes, structurize, vector};

const I1: u32 = 1;
const I32: u32 = 2;
const F32: u32 = 3;

fn k(c: u32) -> Val {
    Val::Const(c)
}
fn v(i: u32) -> Val {
    Val::Inst(i)
}

/// Constants: 0 = 0, 1 = 1, 2 = true, 3 = false, 4 = 3, 5 = 4, 6 = -1, 7 = 139, 8 = undef f32, 9 = 15, 10 = 2.0
fn module(insts: Vec<InstDef>, blocks: Vec<BlockDef>) -> Snapshot {
    Snapshot {
        types: vec![
            TyDef::Void, // 0
            TyDef::Int(1),
            TyDef::Int(32),
            TyDef::Float,
            TyDef::Struct(Some("dx.types.ResRet.f32".into()), vec![F32, F32, F32, F32, I32]),
            TyDef::Func(4, vec![I32, I32, I32, I32, I32, I32]),
        ],
        consts: vec![
            (I32, ConstDef::Int(0)),
            (I32, ConstDef::Int(1)),
            (I1, ConstDef::Int(-1)),
            (I1, ConstDef::Int(0)),
            (I32, ConstDef::Int(3)),
            (I32, ConstDef::Int(4)),
            (I32, ConstDef::Int(-1)),
            (I32, ConstDef::Int(139)),
            (F32, ConstDef::Undef),
            (I32, ConstDef::Int(15)),
            (F32, ConstDef::Float(2f32.to_bits())),
        ],
        globals: vec![],
        funcs: vec![FuncDef {
            name: "dx.op.rawBufferLoad.f32".into(),
            ty: 5,
            attr: Some(3),
            body: false,
        }],
        insts,
        blocks,
        preserve_fp_contraction: false,
        is_compute: true,
    }
}

fn i(ty: u32, op: OpDef) -> InstDef {
    InstDef { ty, op }
}
fn b(phis: Vec<u32>, body: Vec<u32>, term: TermDef) -> BlockDef {
    BlockDef { phis, body, term: Some(term) }
}

/// Every block emitted once, as `structurize` checks; then SSA again.
fn round(s: Snapshot) -> (structurize::Report, crate::ir::Func, usize) {
    let (mut f, cfg) = lift::lift(s);
    let r = structurize::structurize(&mut f, &cfg).expect("structures");
    let mut g = f.clone();
    let mut c = renumber(&linearize(&g, false, true));
    simplify(&mut c);
    let mut ssa = Ssa::new(&mut g, &c);
    for (bi, bl) in c.blocks.iter().enumerate() {
        for (j, &x) in bl.insts.iter().enumerate() {
            for a in crate::ir::Func::args(&g.insts[x as usize].op.clone()) {
                ssa.read(&mut g, a, bi, j);
            }
        }
        if let Some(LTerm::CondBr(a, ..)) = bl.term {
            ssa.read(&mut g, a, bi, bl.insts.len());
        }
    }
    ssa.prune(&g);
    if std::env::var_os("DBG").is_some() {
        eprintln!("{:#?}\n{:?}\nphis {:?} alias {:?}", f.body, c.blocks, ssa.phis, ssa.alias);
    }
    let phis = (0..ssa.phis.len()).filter(|&p| !ssa.alias.contains_key(&(ssa.phi_base + p as u32))).count();
    (r, f, phis)
}

#[test]
fn a_diamond_is_an_if_and_its_phi_comes_back() {
    let s = module(
        vec![
            i(I32, OpDef::Bin(0, k(1), k(1))),
            i(I1, OpDef::Cmp(32, v(0), k(0))),
            i(I32, OpDef::Bin(0, v(0), k(1))),
            i(I32, OpDef::Bin(1, v(0), k(1))),
            i(I32, OpDef::Phi(vec![(v(2), 1), (v(3), 2)])),
            i(I32, OpDef::Bin(0, v(4), v(4))),
        ],
        vec![
            b(vec![], vec![0, 1], TermDef::CondBr(v(1), 1, 2)),
            b(vec![], vec![2], TermDef::Br(3)),
            b(vec![], vec![3], TermDef::Br(3)),
            b(vec![4], vec![5], TermDef::Ret),
        ],
    );
    let (r, f, phis) = round(s);
    assert_eq!((r.ifs, r.join_flags, r.phi_vars, r.loops), (1, 0, 1, 0));
    assert!(matches!(f.body.as_slice(), [Node::Code(_), Node::If { .. }, Node::Code(_), Node::Return]));
    assert_eq!(phis, 1);
}

#[test]
fn a_short_circuit_join_gets_one_flag() {
    // b0: c ? b1 : b2; b1: c ? b2 : b3; b2 -> b3; b3: ret
    let s = module(
        vec![
            i(I1, OpDef::Cmp(32, k(1), k(0))),
            i(I1, OpDef::Cmp(33, k(1), k(0))),
            i(I32, OpDef::Bin(0, k(1), k(1))),
            i(I32, OpDef::Bin(0, k(4), k(1))),
        ],
        vec![
            b(vec![], vec![0], TermDef::CondBr(v(0), 1, 2)),
            b(vec![], vec![1], TermDef::CondBr(v(1), 2, 3)),
            b(vec![], vec![2], TermDef::Br(3)),
            b(vec![], vec![3], TermDef::Ret),
        ],
    );
    let (r, _, _) = round(s);
    assert_eq!(r.join_flags, 1);
}

#[test]
fn a_loop_with_two_exits_flags_them() {
    // b0 -> b1; b1: i = phi(0, n); i == 1 ? b3 : b2; b2: n = i + 1; n == 4 ? b4 : b1; b3, b4 -> b5; b5: ret
    let s = module(
        vec![
            i(I32, OpDef::Phi(vec![(k(0), 0), (v(2), 2)])),
            i(I1, OpDef::Cmp(32, v(0), k(1))),
            i(I32, OpDef::Bin(0, v(0), k(1))),
            i(I1, OpDef::Cmp(32, v(2), k(5))),
            i(I32, OpDef::Bin(0, v(0), v(0))),
            i(I32, OpDef::Bin(0, v(2), v(2))),
            i(I32, OpDef::Phi(vec![(v(4), 3), (v(5), 4)])),
            i(I32, OpDef::Bin(0, v(6), v(6))),
        ],
        vec![
            b(vec![], vec![], TermDef::Br(1)),
            b(vec![0], vec![1], TermDef::CondBr(v(1), 3, 2)),
            b(vec![], vec![2, 3], TermDef::CondBr(v(3), 4, 1)),
            b(vec![], vec![4], TermDef::Br(5)),
            b(vec![], vec![5], TermDef::Br(5)),
            b(vec![6], vec![7], TermDef::Ret),
        ],
    );
    let (r, _, phis) = round(s);
    assert_eq!((r.loops, r.multi_exit_loops, r.continues), (1, 1, 1), "{r:?}");
    // the counter's phi and the exit join's phi
    assert!(phis >= 2);
}

#[test]
fn constant_offsets_fold_exactly() {
    // x = 1 + 1 is folded; (y + 3) + 4 with y unknown becomes y + 7
    let s = module(
        vec![
            i(I32, OpDef::Phi(vec![(k(0), 0), (v(3), 1)])),
            i(I32, OpDef::Bin(0, v(0), k(4))),
            i(I32, OpDef::Bin(0, v(1), k(5))),
            i(I32, OpDef::Bin(10, v(2), k(6))),
            i(I1, OpDef::Cmp(32, v(3), k(0))),
        ],
        vec![
            b(vec![], vec![], TermDef::Br(1)),
            b(vec![0], vec![1, 2, 3, 4], TermDef::CondBr(v(4), 2, 1)),
            b(vec![], vec![], TermDef::Ret),
        ],
    );
    let (mut f, cfg) = lift::lift(s);
    structurize::structurize(&mut f, &cfg).expect("structures");
    let mut st = passes::Stats::default();
    passes::fold(&mut f, &mut st);
    passes::dead(&mut f, &mut st);
    assert_eq!((st.reassociated, st.identities), (1, 1));
    // (y + 7): the constant is 7
    let adds: Vec<_> = f
        .walk()
        .into_iter()
        .filter_map(|x| match f.insts[x as usize].op {
            Op::Bin(0, _, c) => f.const_int(c),
            _ => None,
        })
        .collect();
    assert_eq!(adds, vec![7]);
}

#[test]
fn lanes_of_one_load_become_one_vector_and_come_back() {
    // three fields of a raw load, each times 2.0
    let s = module(
        vec![
            i(4, OpDef::Call(0, vec![k(7), k(0), k(0), k(0), k(9), k(5)])),
            i(F32, OpDef::Extract(v(0), 0)),
            i(F32, OpDef::Extract(v(0), 1)),
            i(F32, OpDef::Extract(v(0), 2)),
            i(F32, OpDef::Bin(2, v(1), k(10))),
            i(F32, OpDef::Bin(2, v(2), k(10))),
            i(F32, OpDef::Bin(2, v(3), k(10))),
            i(F32, OpDef::Bin(0, v(4), v(5))),
            i(F32, OpDef::Bin(0, v(7), v(6))),
        ],
        vec![b(vec![], vec![0, 1, 2, 3, 4, 5, 6, 7, 8], TermDef::Ret)],
    );
    let (mut f, cfg) = lift::lift(s);
    structurize::structurize(&mut f, &cfg).expect("structures");
    let before: Vec<_> = (4..=8).map(|x| f.insts[x].op.clone()).collect();
    let st = vector::vectorize(&mut f);
    assert_eq!((st.vectorized, st.widths[3]), (3, 1));
    assert!((4..=6).all(|x| matches!(f.insts[x].op, Op::Lane(..))));
    vector::scalarize(&mut f);
    let after: Vec<_> = (4..=8).map(|x| f.insts[x].op.clone()).collect();
    assert_eq!(before, after);
    assert_eq!(f.walk().len(), 9);
}
