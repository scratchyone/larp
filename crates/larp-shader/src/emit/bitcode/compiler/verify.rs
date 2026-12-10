//! Structural checks of a module, over what [`Module::write`] writes (the
//! blocks reached from the entry, the phis something reads): every block
//! ends, branches go to blocks that exist, a phi names each edge into its
//! block once with one value per predecessor, every value is made where
//! every path to its use has made it (SSA dominance), and every
//! instruction's operands have the types its opcode asks for.

use super::super::{Cast, Module, Op, Term, Ty, TypeDef, V, for_each_operand, successors};
use super::analysis::{Cfg, DomTree};

/// What is wrong with a module: one line per fault, at most
/// [`MAX_FAULTS`] of them.
pub(crate) type Faults = Vec<String>;

const MAX_FAULTS: usize = 32;

/// Checks `m` (see the module's documentation).
pub(crate) fn verify_module(m: &Module) -> Result<(), Faults> {
    let mut faults = Faults::new();
    macro_rules! fault {
        ($($t:tt)*) => {
            if faults.len() < MAX_FAULTS {
                faults.push(format!($($t)*));
            }
        };
    }
    let n = m.blocks.len();
    if n == 0 {
        return Err(vec!["no blocks".into()]);
    }
    for (b, blk) in m.blocks.iter().enumerate() {
        for &s in successors(blk.term).iter() {
            if s >= n {
                fault!("block {b} branches to block {s} of {n}");
            }
        }
    }
    if !faults.is_empty() {
        return Err(faults);
    }
    let cfg = Cfg::compute(m);
    let dom = DomTree::compute(m);
    let live = m.live();
    // Where each instruction is: (block, position; phis first).
    let mut home = vec![(usize::MAX, 0usize); m.insts.len()];
    for &b in &dom.order {
        let blk = &m.blocks[b];
        if blk.term.is_none() {
            fault!("block {b} does not end");
        }
        for (k, &i) in blk.phis.iter().chain(&blk.body).enumerate() {
            if i as usize >= m.insts.len() {
                fault!("block {b} names %{i} of {}", m.insts.len());
                continue;
            }
            if home[i as usize].0 != usize::MAX {
                fault!("%{i} is in block {} and block {b}", home[i as usize].0);
            }
            home[i as usize] = (b, k);
            let is_phi = matches!(m.insts[i as usize].op, Op::Phi(_));
            if is_phi != (k < blk.phis.len()) {
                fault!("%{i} in block {b}: a phi outside the phis or the other way");
            }
        }
    }
    if !faults.is_empty() {
        return Err(faults);
    }
    // Is `v` made before position `at` of block `b` on every path?
    let available = |v: V, b: usize, at: usize| -> Result<(), String> {
        let V::Inst(i) = v else { return Ok(()) };
        let (db, dk) = home[i as usize];
        if db == usize::MAX {
            return Err(format!("%{i} is in no reached block"));
        }
        if m.is_void(m.insts[i as usize].ty) {
            return Err(format!("%{i} has no value"));
        }
        if (db == b && dk < at) || (db != b && dom.dominates(db, b)) {
            Ok(())
        } else {
            Err(format!(
                "%{i} (block {db}) does not dominate its use in block {b}"
            ))
        }
    };
    for &b in &dom.order {
        let blk = &m.blocks[b];
        let np = blk.phis.len();
        // The reached predecessors, once per edge, sorted.
        let mut preds: Vec<usize> = cfg.preds[b]
            .iter()
            .copied()
            .filter(|&p| cfg.reached[p])
            .collect();
        preds.sort_unstable();
        for (k, &i) in blk.phis.iter().chain(&blk.body).enumerate() {
            let inst = &m.insts[i as usize];
            if let Op::Phi(inc) = &inst.op {
                if !live[i as usize] {
                    continue;
                }
                let mut from: Vec<usize> = inc.iter().map(|x| x.1).collect();
                from.sort_unstable();
                if from != preds {
                    fault!("phi %{i} in block {b} comes from {from:?}, the block from {preds:?}");
                }
                for &(v, p) in inc {
                    if inc.iter().any(|&(w, q)| q == p && w != v) {
                        fault!("phi %{i} takes two values from block {p}");
                    }
                    if p < n && cfg.reached[p] {
                        let end = m.blocks[p].phis.len() + m.blocks[p].body.len();
                        if let Err(e) = available(v, p, end) {
                            fault!("phi %{i} from block {p}: {e}");
                        }
                    }
                    if m.type_of(v) != inst.ty {
                        fault!("phi %{i}: an incoming value of another type");
                    }
                }
            } else {
                for_each_operand(&inst.op, |v| {
                    if let Err(e) = available(v, b, k) {
                        fault!("%{i}: {e}");
                    }
                });
                if let Err(e) = check_types(m, inst.ty, &inst.op) {
                    fault!("%{i}: {e}");
                }
            }
        }
        if let Some(Term::CondBr(c, ..)) = blk.term {
            let end = np + blk.body.len();
            if let Err(e) = available(c, b, end) {
                fault!("branch of block {b}: {e}");
            }
            if !is_int(m, m.type_of(c), 1) {
                fault!("branch of block {b} on a value that is not an i1");
            }
        }
    }
    if faults.is_empty() {
        Ok(())
    } else {
        Err(faults)
    }
}

fn def(m: &Module, t: Ty) -> &TypeDef {
    &m.types[t.0 as usize]
}

fn is_int(m: &Module, t: Ty, bits: u32) -> bool {
    *def(m, t) == TypeDef::Int(bits)
}

/// Bits of a scalar integer or float type.
fn scalar_bits(m: &Module, t: Ty) -> Option<(bool, u32)> {
    match def(m, t) {
        TypeDef::Int(b) => Some((false, *b)),
        TypeDef::Half => Some((true, 16)),
        TypeDef::Float => Some((true, 32)),
        TypeDef::Double => Some((true, 64)),
        _ => None,
    }
}

fn check_types(m: &Module, ty: Ty, op: &Op) -> Result<(), String> {
    let t = |v: V| m.type_of(v);
    match op {
        Op::Bin(_, a, b) => {
            if t(*a) != ty || t(*b) != ty || scalar_bits(m, ty).is_none() {
                return Err("binary operation of mixed or non-scalar types".into());
            }
        }
        Op::Cmp(p, a, b) => {
            if !is_int(m, ty, 1) || t(*a) != t(*b) {
                return Err("comparison of mixed types or not to an i1".into());
            }
            let float = matches!(scalar_bits(m, t(*a)), Some((true, _)));
            if float != (*p < 32) {
                return Err(format!("predicate {p} on the wrong kind of operand"));
            }
        }
        Op::Select(c, a, b) => {
            if !is_int(m, t(*c), 1) || t(*a) != ty || t(*b) != ty {
                return Err("select of mixed types or on a non-i1".into());
            }
        }
        Op::Cast(op, v) => {
            let (from, to) = (scalar_bits(m, t(*v)), scalar_bits(m, ty));
            let ok = match (op, from, to) {
                (Cast::Trunc, Some((false, a)), Some((false, b))) => a > b,
                (Cast::ZExt | Cast::SExt, Some((false, a)), Some((false, b))) => a < b,
                (Cast::FpToUi | Cast::FpToSi, Some((true, _)), Some((false, _))) => true,
                (Cast::UiToFp | Cast::SiToFp, Some((false, _)), Some((true, _))) => true,
                (Cast::FpTrunc, Some((true, a)), Some((true, b))) => a > b,
                (Cast::FpExt, Some((true, a)), Some((true, b))) => a < b,
                (Cast::Bitcast, Some((_, a)), Some((_, b))) => a == b,
                (Cast::Bitcast, None, None) => {
                    matches!(
                        (def(m, t(*v)), def(m, ty)),
                        (TypeDef::Ptr(..), TypeDef::Ptr(..))
                    )
                }
                _ => false,
            };
            if !ok {
                return Err(format!(
                    "{op:?} from {:?} to {:?}",
                    def(m, t(*v)),
                    def(m, ty)
                ));
            }
        }
        Op::Extract(a, k) => {
            let field = match def(m, t(*a)) {
                TypeDef::Struct(_, f) => f.get(*k as usize).copied(),
                TypeDef::Array(len, of) => (*k < *len).then_some(*of),
                _ => None,
            };
            if field != Some(ty) {
                return Err(format!(
                    "field {k} of an aggregate that has none of that type"
                ));
            }
        }
        Op::Call(f, args) => {
            let Some(func) = m.funcs.get(*f as usize) else {
                return Err(format!("call of function {f} of {}", m.funcs.len()));
            };
            let TypeDef::Func(ret, params) = def(m, func.ty) else {
                return Err(format!("call of {}, not a function", func.name));
            };
            if *ret != ty {
                return Err(format!("call of {}: result of another type", func.name));
            }
            if params.len() != args.len()
                || params.iter().zip(args).any(|(&p, &a)| m.type_of(a) != p)
            {
                return Err(format!("call of {}: arguments of other types", func.name));
            }
        }
        Op::Load(p) => match def(m, t(*p)) {
            TypeDef::Ptr(to, _) if *to == ty => {}
            _ => return Err("load of another type than the pointer's".into()),
        },
        Op::Store(p, v) => match def(m, t(*p)) {
            TypeDef::Ptr(to, _) if *to == t(*v) => {}
            _ => return Err("store of another type than the pointer's".into()),
        },
        Op::AtomicRmw(_, p, v) | Op::CmpXchg(p, _, v) => match def(m, t(*p)) {
            TypeDef::Ptr(to, _) if *to == t(*v) => {}
            _ => return Err("atomic of another type than the pointer's".into()),
        },
        Op::Gep(_, p, _) => {
            if !matches!(def(m, t(*p)), TypeDef::Ptr(..)) || !matches!(def(m, ty), TypeDef::Ptr(..))
            {
                return Err("address of a non-pointer".into());
            }
        }
        Op::Phi(_) => {}
    }
    Ok(())
}
