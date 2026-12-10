//! Vector recovery (superword-level parallelism) and its exact undoing.
//!
//! The lowering emits one scalar operation per console lane per component:
//! an RGBA sample is four `extractvalue`s, each run through its own `fmul`,
//! `FMad`, `Saturate`. Here operations of one straight-line region that do
//! the same thing to the lanes of one vector value (the components of one
//! load, sample or constant-buffer row, or of an operation already made a
//! vector) become one vector operation, and the scalars become lanes of it:
//!
//! - top-down from vector sources: operations whose operands are lanes of
//!   the same vectors (other operands equal) are grouped by kind;
//! - bottom-up from vector sinks: the values a store writes, when the
//!   operations making them are isomorphic, become one vector operation of
//!   packed operands, and so on down while the operands are isomorphic too.
//!
//! A vector operation is exactly its lanes side by side, so [`scalarize`]
//! turns every lane back into the scalar operation it was, in place.

use std::collections::{HashMap, HashSet};

use crate::ir::{Arg, DxOp, Effect, Func, Node, Op, Ty};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stats {
    /// Scalar lane operations that could be vector lanes (arithmetic,
    /// compares, selects, casts, element-wise intrinsics).
    pub lane_ops: usize,
    /// Of those, now lanes of a vector operation.
    pub vectorized: usize,
    /// Vector operations by width (index 2, 3, 4).
    pub widths: [usize; 5],
    /// Vector values packed from scalars for a vector operand.
    pub packs: usize,
}

impl Stats {
    pub fn ratio(&self) -> f64 {
        if self.lane_ops == 0 { 0.0 } else { self.vectorized as f64 / self.lane_ops as f64 }
    }
}

fn lane_op(f: &Func, i: u32) -> bool {
    let inst = &f.insts[i as usize];
    if inst.ty.lanes != 1 || f.effect(i) != Effect::Pure {
        return false;
    }
    match &inst.op {
        Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) => true,
        Op::Call { op, .. } => op.elementwise(),
        _ => false,
    }
}

/// The operation's kind without its operands.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Kind {
    Bin(u8),
    Cast(u8),
    Cmp(u8),
    Select,
    Call(u32, DxOp),
}

fn kind(op: &Op) -> Option<Kind> {
    Some(match op {
        Op::Bin(c, ..) => Kind::Bin(*c),
        Op::Cast(c, _) => Kind::Cast(*c),
        Op::Cmp(p, ..) => Kind::Cmp(*p),
        Op::Select(..) => Kind::Select,
        Op::Call { func, op, .. } => Kind::Call(*func, *op),
        _ => return None,
    })
}

fn with_args(op: &Op, args: &[Arg]) -> Op {
    let mut o = op.clone();
    for (a, &n) in Func::args_mut(&mut o).into_iter().zip(args) {
        *a = n;
    }
    o
}

/// [`provenance`] for the analyses.
pub fn provenance_pub(f: &Func, a: Arg) -> Option<(u32, u8)> {
    provenance(f, a)
}

/// The vector a scalar is a lane of: a multi-component result's field, or
/// a lane of a vector operation.
fn provenance(f: &Func, a: Arg) -> Option<(u32, u8)> {
    let Arg::I(i) = a else { return None };
    match f.insts[i as usize].op {
        Op::Field(Arg::I(s), k) if matches!(f.insts[s as usize].op, Op::Call { .. }) && k < 4 => Some((s, k as u8)),
        Op::Lane(Arg::I(v), k) => Some((v, k)),
        _ => None,
    }
}

pub fn vectorize(f: &mut Func) -> Stats {
    let mut st = Stats::default();
    st.lane_ops = f.walk().into_iter().filter(|&i| lane_op(f, i)).count();
    for _ in 0..6 {
        let before = st.vectorized;
        let mut body = std::mem::take(&mut f.body);
        visit(f, &mut body, &mut st);
        f.body = body;
        if st.vectorized == before {
            break;
        }
    }
    st
}

fn visit(f: &mut Func, n: &mut [Node], st: &mut Stats) {
    for x in n.iter_mut() {
        match x {
            Node::Code(c) => {
                top_down(f, c, st);
                bottom_up(f, c, st);
            }
            Node::If { then, els, .. } => {
                visit(f, then, st);
                visit(f, els, st);
            }
            Node::Loop { body } => visit(f, body, st),
            _ => {}
        }
    }
}

/// A vector operand from per-lane scalars: the vector itself when they are
/// its lanes in order, a constant splat or pack otherwise.
fn operand(f: &mut Func, lanes: &[Arg], st: &mut Stats, code: &mut Vec<u32>, at: &mut usize) -> Arg {
    let n = lanes.len() as u8;
    if let Some((v, 0)) = provenance(f, lanes[0])
        && matches!(f.insts[v as usize].op, Op::Call { .. } | Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..))
        && f.insts[v as usize].ty.lanes == n
        && lanes.iter().enumerate().all(|(j, &a)| provenance(f, a) == Some((v, j as u8)))
    {
        return Arg::I(v);
    }
    let ty = f.ty_of(lanes[0]).vec(n);
    let p = f.push(ty, Op::Pack(lanes.to_vec()));
    code.insert(*at, p);
    *at += 1;
    st.packs += 1;
    Arg::I(p)
}

/// Makes `members` (scalar, isomorphic, in `code`) one vector operation at
/// the first member's place; each member becomes its lane.
fn fuse(f: &mut Func, code: &mut Vec<u32>, members: &[u32], st: &mut Stats) -> bool {
    let pos: HashMap<u32, usize> = code.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let Some(first) = members.iter().map(|m| pos.get(m).copied()).collect::<Option<Vec<_>>>() else { return false };
    let first = *first.iter().min().expect("members");
    // every operand must exist before the first member
    let set: HashSet<u32> = members.iter().copied().collect();
    for &m in members {
        for a in Func::args(&f.insts[m as usize].op) {
            if let Arg::I(d) = a
                && (set.contains(&d) || pos.get(&d).is_some_and(|&p| p >= first))
            {
                return false;
            }
        }
    }
    let n = members.len();
    let op0 = f.insts[members[0] as usize].op.clone();
    let ty = f.insts[members[0] as usize].ty.vec(n as u8);
    let per: Vec<Vec<Arg>> = members.iter().map(|&m| Func::args(&f.insts[m as usize].op)).collect();
    let mut at = first;
    let mut vargs = Vec::new();
    for j in 0..per[0].len() {
        let lanes: Vec<Arg> = per.iter().map(|p| p[j]).collect();
        if lanes.iter().all(|&a| a == lanes[0]) {
            // the same scalar in every lane: a splat
            vargs.push(lanes[0]);
        } else {
            vargs.push(operand(f, &lanes, st, code, &mut at));
        }
    }
    let v = f.push(ty, with_args(&op0, &vargs));
    code.insert(at, v);
    // the members, now lanes of `v`, right after it: their users see them earlier,
    // which they always may, and the next group's operands are ready sooner
    code.retain(|x| !set.contains(x));
    let at = code.iter().position(|&x| x == v).expect("just put") + 1;
    for (j, &m) in members.iter().enumerate() {
        f.insts[m as usize].op = Op::Lane(Arg::I(v), j as u8);
        code.insert(at + j, m);
    }
    st.vectorized += n;
    st.widths[n.min(4)] += 1;
    true
}

fn top_down(f: &mut Func, code: &mut Vec<u32>, st: &mut Stats) {
    // group by kind, type and operands (a lane of a vector counts as that vector)
    #[derive(PartialEq, Eq, Hash)]
    enum Desc {
        Of(u32),
        Is(Arg),
    }
    let mut groups: HashMap<(Kind, Ty, Vec<Desc>), Vec<(u32, Vec<u8>)>> = HashMap::new();
    let mut order = Vec::new();
    for &i in code.iter() {
        if !lane_op(f, i) {
            continue;
        }
        let op = &f.insts[i as usize].op;
        let Some(k) = kind(op) else { continue };
        let mut desc = Vec::new();
        let mut lanes = Vec::new();
        for a in Func::args(op) {
            match provenance(f, a) {
                Some((v, l)) => {
                    desc.push(Desc::Of(v));
                    lanes.push(l);
                }
                None => desc.push(Desc::Is(a)),
            }
        }
        if lanes.is_empty() {
            continue;
        }
        let key = (k, f.insts[i as usize].ty, desc);
        if !groups.contains_key(&key) {
            order.push(i);
        }
        groups.entry(key).or_default().push((i, lanes));
    }
    let mut keys: Vec<_> = groups.into_iter().filter(|g| g.1.len() > 1).collect();
    keys.sort_by_key(|g| code.iter().position(|&x| x == g.1[0].0));
    for (_, mut ms) in keys {
        // one member per lane of the first vector operand, in lane order
        ms.sort_by_key(|m| m.1.clone());
        ms.dedup_by_key(|m| m.1[0]);
        for chunk in ms.chunks(4) {
            if chunk.len() < 2 {
                continue;
            }
            let members: Vec<u32> = chunk.iter().map(|m| m.0).collect();
            if members.iter().all(|&m| lane_op(f, m)) {
                fuse(f, code, &members, st);
            }
        }
    }
}

/// Stores' values: the same operation in each lane, operands packed.
fn bottom_up(f: &mut Func, code: &mut Vec<u32>, st: &mut Stats) {
    let pos: HashMap<u32, usize> = code.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let mut seeds: Vec<Vec<Arg>> = Vec::new();
    for &i in code.iter() {
        if let Op::Call { op, args, .. } = &f.insts[i as usize].op {
            let vals: Option<&[Arg]> = match op {
                DxOp::TextureStore if args.len() >= 9 => Some(&args[4..8]),
                DxOp::RawBufferStore if args.len() >= 8 => Some(&args[3..7]),
                DxOp::BufferStore if args.len() >= 8 => Some(&args[3..7]),
                _ => None,
            };
            if let Some(v) = vals {
                seeds.push(v.to_vec());
            }
        }
    }
    let mut work = seeds;
    let mut depth = 0;
    while let Some(vals) = work.pop() {
        depth += 1;
        if depth > 256 {
            break;
        }
        // the longest prefix of distinct isomorphic lane operations in this code
        let ids: Vec<u32> = vals
            .iter()
            .map_while(|a| match a {
                Arg::I(x) if pos.contains_key(x) && lane_op(f, *x) => Some(*x),
                _ => None,
            })
            .collect();
        if ids.len() < 2 {
            continue;
        }
        let k0 = kind(&f.insts[ids[0] as usize].op);
        let ty0 = f.insts[ids[0] as usize].ty;
        let mut n = 1;
        while n < ids.len() && kind(&f.insts[ids[n] as usize].op) == k0 && f.insts[ids[n] as usize].ty == ty0 && !ids[..n].contains(&ids[n]) {
            n += 1;
        }
        if n < 2 {
            continue;
        }
        let members = &ids[..n];
        let per: Vec<Vec<Arg>> = members.iter().map(|&m| Func::args(&f.insts[m as usize].op)).collect();
        if fuse(f, code, members, st) {
            for j in 0..per[0].len() {
                let lanes: Vec<Arg> = per.iter().map(|p| p[j]).collect();
                if !lanes.iter().all(|&a| a == lanes[0]) {
                    work.push(lanes);
                }
            }
        }
    }
}

/// Every vector value back into the scalar operations it was made of: each
/// lane of a vector operation is again that operation on its lane's
/// operands, in its own place; packs, lanes of packs and the vector
/// operations themselves go.
pub fn scalarize(f: &mut Func) {
    let order = f.walk();
    // each vector operation's lanes: the instructions that were its members
    let mut lanes_of: HashMap<(u32, u8), u32> = HashMap::new();
    for &i in &order {
        if let Op::Lane(Arg::I(v), j) = f.insts[i as usize].op {
            lanes_of.insert((v, j), i);
        }
    }
    fn lane(f: &Func, lanes_of: &HashMap<(u32, u8), u32>, a: Arg, j: u8) -> Arg {
        match a {
            Arg::I(i) if f.insts[i as usize].ty.lanes > 1 => match &f.insts[i as usize].op {
                Op::Pack(v) => v[j as usize],
                _ => Arg::I(*lanes_of.get(&(i, j)).expect("every lane of a vector operation is an instruction")),
            },
            x => x,
        }
    }
    let mut vector_ops = HashSet::new();
    let mut repl = HashMap::new();
    for &i in &order {
        if let Op::Lane(Arg::I(v), j) = f.insts[i as usize].op.clone() {
            let vop = f.insts[v as usize].op.clone();
            if let Op::Pack(x) = &vop {
                repl.insert(i, x[j as usize]);
                continue;
            }
            vector_ops.insert(v);
            let args: Vec<Arg> = Func::args(&vop).into_iter().map(|a| lane(f, &lanes_of, a, j)).collect();
            let ty = f.insts[i as usize].ty;
            f.insts[i as usize] = crate::ir::Inst { ty, op: with_args(&vop, &args) };
        }
    }
    crate::passes::apply(f, &repl);
    let gone: HashSet<u32> = f
        .walk()
        .into_iter()
        .filter(|&i| vector_ops.contains(&i) || matches!(f.insts[i as usize].op, Op::Pack(_)))
        .collect();
    crate::passes::remove(f, &|i| gone.contains(&i));
}
