//! The lowering's module, as the bridge gives it, into the mid-level IR's
//! values: instruction `i` of the snapshot is value `i`, `dx.op` calls get
//! their opcode as an enum, and the blocks stay a graph ([`Cfg`]) until
//! [`crate::structurize`] makes them a tree.

use crate::bridge::{ConstDef, OpDef, Snapshot, TermDef, Val};
use crate::ir::{Arg, DxOp, Func, Op, Ty};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Term {
    Br(usize),
    CondBr(Arg, usize, usize),
    Ret,
}

#[derive(Debug, Clone)]
pub struct CBlock {
    pub phis: Vec<u32>,
    pub body: Vec<u32>,
    /// `None`: not reached.
    pub term: Option<Term>,
}

#[derive(Debug, Clone)]
pub struct Cfg {
    pub blocks: Vec<CBlock>,
}

impl Cfg {
    pub fn succ(&self, b: usize) -> Vec<usize> {
        match self.blocks[b].term {
            Some(Term::Br(x)) => vec![x],
            Some(Term::CondBr(_, x, y)) => vec![x, y],
            _ => vec![],
        }
    }
}

pub fn arg(v: Val) -> Arg {
    match v {
        Val::Inst(i) => Arg::I(i),
        Val::Const(c) => Arg::C(c),
        x => Arg::X(x),
    }
}

pub fn lift(s: Snapshot) -> (Func, Cfg) {
    let mut f = Func {
        types: s.types.clone(),
        consts: s.consts.clone(),
        bridge_consts: s.consts.len(),
        snapshot: s,
        insts: Vec::new(),
        vars: Vec::new(),
        body: Vec::new(),
        const_index: Default::default(),
        flag_vars: Default::default(),
    };
    let s = &f.snapshot;
    let mut live = vec![false; s.insts.len()];
    for b in s.blocks.iter().filter(|b| b.term.is_some()) {
        for &i in b.phis.iter().chain(&b.body) {
            live[i as usize] = true;
        }
    }
    let mut insts = Vec::with_capacity(s.insts.len());
    for (k, d) in s.insts.iter().enumerate() {
        let ty = Ty::scalar(d.ty);
        if !live[k] {
            // left in the arena by the clean-up; no block holds it
            insts.push(crate::ir::Inst { ty, op: Op::Pack(Vec::new()) });
            continue;
        }
        let op = match &d.op {
            OpDef::Bin(c, a, b) => Op::Bin(*c, arg(*a), arg(*b)),
            OpDef::Cast(c, a) => Op::Cast(*c, arg(*a)),
            OpDef::Cmp(p, a, b) => Op::Cmp(*p, arg(*a), arg(*b)),
            OpDef::Select(c, a, b) => Op::Select(arg(*c), arg(*a), arg(*b)),
            OpDef::Extract(a, k) => Op::Field(arg(*a), *k),
            OpDef::Call(func, a) => {
                let opcode = match a.first() {
                    Some(Val::Const(c)) => match s.consts[*c as usize].1 {
                        ConstDef::Int(x) if s.funcs[*func as usize].name.starts_with("dx.op.") => Some(x as u32),
                        _ => None,
                    },
                    _ => None,
                };
                match opcode {
                    Some(o) => Op::Call {
                        func: *func,
                        op: DxOp::from_opcode(o),
                        args: a[1..].iter().map(|&x| arg(x)).collect(),
                    },
                    None => Op::Call {
                        func: *func,
                        op: DxOp::Other(u32::MAX),
                        args: a.iter().map(|&x| arg(x)).collect(),
                    },
                }
            }
            OpDef::Phi(a) => Op::Phi(a.iter().map(|&(x, b)| (arg(x), b)).collect()),
            OpDef::Gep(t, p, a) => Op::Gep(*t, arg(*p), a.iter().map(|&x| arg(x)).collect()),
            OpDef::Load(p) => Op::Load(arg(*p)),
            OpDef::Store(p, x) => Op::Store(arg(*p), arg(*x)),
            OpDef::AtomicRmw(r, p, x) => Op::Rmw(*r, arg(*p), arg(*x)),
            OpDef::CmpXchg(p, e, n) => Op::CmpXchg(arg(*p), arg(*e), arg(*n)),
        };
        insts.push(crate::ir::Inst { ty, op });
    }
    let blocks = s
        .blocks
        .iter()
        .map(|b| CBlock {
            phis: b.phis.clone(),
            body: b.body.clone(),
            term: b.term.map(|t| match t {
                TermDef::Br(x) => Term::Br(x),
                TermDef::CondBr(c, x, y) => Term::CondBr(arg(c), x, y),
                TermDef::Ret => Term::Ret,
            }),
        })
        .collect();
    f.insts = insts;
    (f, Cfg { blocks })
}
