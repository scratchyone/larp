//! The tree back into the DXIL module, through the bridge: blocks from the
//! regions, SSA from the variables, every value scalar (run
//! [`crate::vector::scalarize`] first). A join's flag becomes a branch
//! straight to the join (DXIL needs no structure).

use std::collections::HashMap;

use crate::bridge::{BlockDef, Bridge, ConstDef, InstDef, OpDef, TermDef, TyDef, Val};
use crate::ir::{Arg, DxOp, Func, Op};
use crate::linear::{LTerm, Ssa, linearize, renumber, simplify};

pub fn lower(f: &mut Func, bridge: &mut Bridge<'_>) -> Result<(), String> {
    let mut c = renumber(&linearize(f, false, std::env::var_os("MIDIR_NOGOTO").is_none()));
    simplify(&mut c);
    let mut ssa = Ssa::new(f, &c);
    let mut args: HashMap<u32, Vec<Arg>> = HashMap::new();
    let mut conds: Vec<Option<Arg>> = vec![None; c.blocks.len()];
    for (b, bl) in c.blocks.iter().enumerate() {
        for (k, &i) in bl.insts.iter().enumerate() {
            let op = f.insts[i as usize].op.clone();
            if matches!(op, Op::VarGet(_) | Op::VarSet(..)) {
                continue;
            }
            if f.insts[i as usize].ty.lanes != 1 || matches!(op, Op::Pack(_) | Op::Lane(..)) {
                return Err(format!("%{i}: a vector left for the DXIL lowering"));
            }
            for a in Func::args(&op) {
                if let Arg::I(v) = a
                    && matches!(f.insts[v as usize].op, Op::VarGet(fv) if f.flag_vars.contains(&fv))
                    && !ssa.block_of.contains_key(&v)
                {
                    return Err(format!("%{i} ({op:?}) reads the join flag %{v}, which a branch replaced"));
                }
            }
            let a: Vec<Arg> = Func::args(&op).into_iter().map(|a| ssa.read(f, a, b, k)).collect();
            args.insert(i, a);
        }
        if let Some(LTerm::CondBr(a, ..)) = bl.term {
            if let Arg::I(v) = a
                && !ssa.block_of.contains_key(&v)
                && matches!(f.insts[v as usize].op, Op::VarGet(_))
            {
                return Err(format!("block {b} branches on %{v}, which no block holds"));
            }
            conds[b] = Some(ssa.read(f, a, b, bl.insts.len()));
        }
    }
    ssa.prune(f);
    // Blocks left with nothing but a jump, entered from one block that does
    // not also jump to the same place: the edge goes straight on.
    let nb = c.blocks.len();
    let mut skip = vec![false; nb];
    let has_phis = |b: usize, ssa: &Ssa| {
        ssa.phis
            .iter()
            .enumerate()
            .any(|(k, p)| p.0 == b && !ssa.alias.contains_key(&(ssa.phi_base + k as u32)))
    };
    let succ_of = |b: usize, skip: &[bool]| -> Vec<usize> {
        c.succ(b)
            .into_iter()
            .map(|mut x| {
                while skip[x] {
                    let Some(LTerm::Br(t)) = c.blocks[x].term else { unreachable!() };
                    x = t;
                }
                x
            })
            .collect()
    };
    for e in 1..nb {
        let empty = c.blocks[e].insts.iter().all(|i| !args.contains_key(i));
        let Some(LTerm::Br(t)) = c.blocks[e].term else { continue };
        if !empty || t == e || ssa.preds[e].len() != 1 || has_phis(e, &ssa) {
            continue;
        }
        let p = ssa.preds[e][0];
        if p == e || skip[p] {
            continue;
        }
        skip[e] = true;
        let after = succ_of(p, &skip);
        if after.iter().filter(|&&x| x == succ_of(e, &skip)[0]).count() > 1 {
            skip[e] = false;
        }
    }
    // The block each predecessor entry of a phi now comes from.
    let from = |mut b: usize| {
        while skip[b] {
            b = ssa.preds[b][0];
        }
        b
    };
    // numbering
    let mut num: HashMap<u32, u32> = HashMap::new();
    let mut next = 0u32;
    for (b, bl) in c.blocks.iter().enumerate() {
        if skip[b] {
            continue;
        }
        for (k, p) in ssa.phis.iter().enumerate() {
            let id = ssa.phi_base + k as u32;
            if p.0 == b && !ssa.alias.contains_key(&id) {
                num.insert(id, next);
                next += 1;
            }
        }
        for &i in &bl.insts {
            if args.contains_key(&i) {
                num.insert(i, next);
                next += 1;
            }
        }
    }
    let mut new_consts: HashMap<u32, u32> = HashMap::new();
    let mut i32_ty = None;
    let mut val = |f: &Func, ssa: &Ssa, a: Arg, bridge: &mut Bridge<'_>| -> Result<Val, String> {
        Ok(match ssa.resolve(a) {
            Arg::I(v) => Val::Inst(*num.get(&v).ok_or_else(|| format!("%{v} has no place"))?),
            Arg::C(k) if (k as usize) < f.bridge_consts => Val::Const(k),
            Arg::C(k) => {
                let id = match new_consts.get(&k) {
                    Some(&x) => x,
                    None => {
                        let (t, d) = &f.consts[k as usize];
                        let x = bridge.intern_const(*t, d);
                        new_consts.insert(k, x);
                        x
                    }
                };
                Val::Const(id)
            }
            Arg::X(x) => x,
        })
    };
    let mut insts: Vec<InstDef> = Vec::with_capacity(next as usize);
    let mut blocks: Vec<BlockDef> = vec![BlockDef::default(); c.blocks.len()];
    for (b, bl) in c.blocks.iter().enumerate() {
        if skip[b] {
            continue;
        }
        for (k, p) in ssa.phis.iter().enumerate() {
            let id = ssa.phi_base + k as u32;
            if p.0 != b || ssa.alias.contains_key(&id) {
                continue;
            }
            let mut inc = Vec::new();
            for (j, &o) in p.2.iter().enumerate() {
                inc.push((val(f, &ssa, o, bridge)?, from(ssa.preds[b][j])));
            }
            blocks[b].phis.push(insts.len() as u32);
            insts.push(InstDef { ty: p.1.base, op: OpDef::Phi(inc) });
        }
        for &i in &bl.insts {
            let Some(a) = args.get(&i) else { continue };
            let mut v = Vec::with_capacity(a.len());
            for &x in a {
                v.push(val(f, &ssa, x, bridge)?);
            }
            let op = match &f.insts[i as usize].op {
                Op::Bin(cd, ..) => OpDef::Bin(*cd, v[0], v[1]),
                Op::Cast(cd, _) => OpDef::Cast(*cd, v[0]),
                Op::Cmp(p, ..) => OpDef::Cmp(*p, v[0], v[1]),
                Op::Select(..) => OpDef::Select(v[0], v[1], v[2]),
                Op::Field(_, k) => OpDef::Extract(v[0], *k),
                Op::Call { func, op, .. } => {
                    let mut all = Vec::with_capacity(v.len() + 1);
                    if *op != DxOp::Other(u32::MAX) {
                        let t = match i32_ty {
                            Some(t) => t,
                            None => {
                                let t = bridge.intern_type(&TyDef::Int(32));
                                i32_ty = Some(t);
                                t
                            }
                        };
                        all.push(Val::Const(bridge.intern_const(t, &ConstDef::Int(i64::from(op.code())))));
                    }
                    all.extend(v);
                    OpDef::Call(*func, all)
                }
                Op::Gep(t, ..) => OpDef::Gep(*t, v[0], v[1..].to_vec()),
                Op::Load(_) => OpDef::Load(v[0]),
                Op::Store(..) => OpDef::Store(v[0], v[1]),
                Op::Rmw(r, ..) => OpDef::AtomicRmw(*r, v[0], v[1]),
                Op::CmpXchg(..) => OpDef::CmpXchg(v[0], v[1], v[2]),
                o => return Err(format!("%{i}: {o:?} left for the DXIL lowering")),
            };
            blocks[b].body.push(insts.len() as u32);
            insts.push(InstDef { ty: f.insts[i as usize].ty.base, op });
        }
        let to = succ_of(b, &skip);
        blocks[b].term = Some(match bl.term.expect("ends") {
            LTerm::Br(_) => TermDef::Br(to[0]),
            LTerm::CondBr(..) => TermDef::CondBr(val(f, &ssa, conds[b].expect("cond"), bridge)?, to[0], to[1]),
            LTerm::Ret => TermDef::Ret,
        });
    }
    bridge.replace_code(insts, blocks);
    Ok(())
}
