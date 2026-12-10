//! Idiom recognition and uniformity, as analyses over the scalar tree (run
//! before vector recovery). What is found is counted and kept as
//! annotations ([`Found`]): the operations stay the ones the console code
//! made, so recognising an idiom never changes a bit. The vector lowering
//! (SPIR-V) is where the shapes pay off.

use std::collections::{HashMap, HashSet};

use crate::bridge::ConstDef;
use crate::ir::{Arg, DxOp, Func, Node, Op};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Found {
    /// `a0*b0 + a1*b1 (+ a2*b2 (+ a3*b3))` chains by length (index 2-4):
    /// `FMad` over a first product, or `fadd` of products.
    pub dots: [usize; 5],
    /// Dots of 3 or 4 that share one operand vector with another: rows of
    /// a matrix times that vector.
    pub matrix_rows: usize,
    /// `x * rsqrt(dot(x, x))`.
    pub normalizes: usize,
    /// `a.y*b.z - a.z*b.y` shaped lanes of a cross product.
    pub cross_lanes: usize,
    /// `a + t * (b - a)`.
    pub lerps: usize,
    /// `min(max(x, lo), hi)` (float or integer), and `Saturate` calls.
    pub clamps: usize,
    pub saturates: usize,
    /// Bit-field extracts: native `Ubfe`/`Ibfe`, and `(x >> k) & mask`.
    pub bfe: usize,
    /// Bit-field inserts: native `Bfi`, and `(x & ~m) | ((y << k) & m)`.
    pub bfi: usize,
    /// Buffer offsets of the form `base + (idx << k | idx * c) (+ off)`.
    pub addresses: usize,
    /// Two halves of one dword unpacked to `f32` (low and `>> 16`).
    pub f16_unpack_pairs: usize,
    /// Two `f32` packed to halves of one dword.
    pub f16_pack_pairs: usize,
    /// Values the same in every lane of a wave.
    pub uniform_values: usize,
    pub values: usize,
    /// Lane reads (`WaveReadLaneFirst`/`WaveReadLaneAt`) of a value already
    /// the same in every lane.
    pub redundant_lane_reads: usize,
    /// Branches on a uniform condition.
    pub uniform_branches: usize,
    pub branches: usize,
}

const ADD: u8 = 0;
const SUB: u8 = 1;
const MUL: u8 = 2;
const SHL: u8 = 7;
const LSHR: u8 = 8;
const AND: u8 = 10;
const OR: u8 = 11;

fn inst(f: &Func, a: Arg) -> Option<&Op> {
    match a {
        Arg::I(i) => Some(&f.insts[i as usize].op),
        _ => None,
    }
}

fn call(f: &Func, a: Arg, want: DxOp) -> Option<Vec<Arg>> {
    match inst(f, a)? {
        Op::Call { op, args, .. } if *op == want => Some(args.clone()),
        _ => None,
    }
}

fn fmul(f: &Func, a: Arg) -> Option<(Arg, Arg)> {
    match inst(f, a)? {
        Op::Bin(MUL, x, y) if f.is_float(f.ty_of(a)) => Some((*x, *y)),
        _ => None,
    }
}

/// The products of a dot chain ending at `a`, first product first.
fn dot_chain(f: &Func, a: Arg) -> Option<(Vec<(Arg, Arg)>, bool)> {
    if let Some(args) = call(f, a, DxOp::FMad) {
        let (mut terms, fused) = match dot_chain(f, args[2]) {
            Some((t, true)) => (t, true),
            _ => (vec![fmul(f, args[2])?], true),
        };
        terms.push((args[0], args[1]));
        return Some((terms, fused));
    }
    if let Some(Op::Bin(ADD, x, y)) = inst(f, a)
        && f.is_float(f.ty_of(a))
    {
        let p = fmul(f, *y)?;
        let (mut terms, fused) = match dot_chain(f, *x) {
            Some((t, false)) => (t, false),
            _ => (vec![fmul(f, *x)?], false),
        };
        terms.push(p);
        return Some((terms, fused));
    }
    None
}

pub fn find(f: &Func) -> Found {
    let mut r = Found::default();
    let all = f.walk();
    let mut uses: HashMap<u32, usize> = HashMap::new();
    for &i in &all {
        for a in Func::args(&f.insts[i as usize].op) {
            if let Arg::I(v) = a {
                *uses.entry(v).or_default() += 1;
            }
        }
    }
    // dots: the longest chain at each root (a chain value used other than by the next link)
    let mut in_chain: HashSet<u32> = HashSet::new();
    let mut dot_operands: Vec<Vec<Vec<Arg>>> = Vec::new();
    for &i in all.iter().rev() {
        if in_chain.contains(&i) {
            continue;
        }
        if let Some((terms, _fused)) = dot_chain(f, Arg::I(i))
            && (2..=4).contains(&terms.len())
        {
            r.dots[terms.len()] += 1;
            let mut x = Arg::I(i);
            for _ in 1..terms.len() {
                if let Arg::I(v) = x {
                    in_chain.insert(v);
                }
                x = match inst(f, x) {
                    Some(Op::Call { args, .. }) => args[2],
                    Some(Op::Bin(_, a, _)) => *a,
                    _ => break,
                };
            }
            if terms.len() >= 3 {
                let mut left: Vec<Arg> = terms.iter().map(|t| t.0).collect();
                let mut right: Vec<Arg> = terms.iter().map(|t| t.1).collect();
                left.sort();
                right.sort();
                if left != right {
                    dot_operands.push(vec![left, right]);
                }
            }
            // normalize: x * rsqrt(dot(x, x)) on the users
            if terms.iter().all(|t| t.0 == t.1) {
                for &u in &all {
                    if let Op::Call { op: DxOp::Rsqrt, args, .. } = &f.insts[u as usize].op
                        && args[0] == Arg::I(i)
                    {
                        let users = all
                            .iter()
                            .filter(|&&m| matches!(f.insts[m as usize].op, Op::Bin(MUL, a, b) if a == Arg::I(u) || b == Arg::I(u)))
                            .count();
                        if users >= 2 {
                            r.normalizes += 1;
                        }
                    }
                }
            }
        }
    }
    let mut by_side: HashMap<&Vec<Arg>, HashSet<usize>> = HashMap::new();
    for (d, sides) in dot_operands.iter().enumerate() {
        for side in sides {
            by_side.entry(side).or_default().insert(d);
        }
    }
    r.matrix_rows = (0..dot_operands.len())
        .filter(|&d| dot_operands[d].iter().any(|side| by_side[side].len() >= 2))
        .count();
    let mut unpack: HashMap<Arg, u8> = HashMap::new();
    for &i in &all {
        let a = Arg::I(i);
        let op = &f.insts[i as usize].op;
        match op {
            Op::Call { op: DxOp::Saturate, .. } => r.saturates += 1,
            Op::Call { op: DxOp::FMin | DxOp::UMin | DxOp::IMin, args, .. } => {
                let inner = match f.insts[i as usize].op {
                    Op::Call { op: DxOp::FMin, .. } => DxOp::FMax,
                    Op::Call { op: DxOp::UMin, .. } => DxOp::UMax,
                    _ => DxOp::IMax,
                };
                if call(f, args[0], inner).is_some() || call(f, args[1], inner).is_some() {
                    r.clamps += 1;
                }
            }
            Op::Call { op: DxOp::Ubfe | DxOp::Ibfe, .. } => r.bfe += 1,
            Op::Call { op: DxOp::Bfi, .. } => r.bfi += 1,
            Op::Bin(AND, x, k) if f.const_int(*k).is_some_and(|m| m > 0 && (m + 1) & m == 0) => {
                if matches!(inst(f, *x), Some(Op::Bin(LSHR, _, s)) if f.const_int(*s).is_some()) {
                    r.bfe += 1;
                }
            }
            Op::Bin(OR, x, y) => {
                let masked = |v: Arg| matches!(inst(f, v), Some(Op::Bin(AND, ..)));
                let shifted = |v: Arg| matches!(inst(f, v), Some(Op::Bin(AND, s, _)) if matches!(inst(f, *s), Some(Op::Bin(SHL, ..))));
                if masked(*x) && shifted(*y) || masked(*y) && shifted(*x) {
                    r.bfi += 1;
                }
                // f16 pack: lo | (hi << 16) of two LegacyF32ToF16
                let half = |v: Arg| call(f, v, DxOp::LegacyF32ToF16).is_some();
                let hi = |v: Arg| matches!(inst(f, v), Some(Op::Bin(SHL, h, s)) if f.const_int(*s) == Some(16) && half(*h));
                if half(*x) && hi(*y) || half(*y) && hi(*x) {
                    r.f16_pack_pairs += 1;
                }
            }
            Op::Call { op: DxOp::FMad, args, .. } => {
                // lerp: FMad(t, b - a, a)
                if let Some(Op::Bin(SUB, _, x)) = inst(f, args[1])
                    && *x == args[2]
                    && f.is_float(f.ty_of(args[1]))
                {
                    r.lerps += 1;
                }
            }
            Op::Call { op: DxOp::LegacyF16ToF32, args, .. } => {
                let (src, part) = match inst(f, args[0]) {
                    Some(Op::Bin(LSHR, s, k)) if f.const_int(*k) == Some(16) => (*s, 2u8),
                    _ => (args[0], 1u8),
                };
                *unpack.entry(src).or_default() |= part;
            }
            _ => {}
        }
        // lerp: a + t * (b - a)
        if let Op::Bin(ADD, x, y) = op
            && f.is_float(f.ty_of(a))
            && let Some((_, d)) = fmul(f, *y)
            && matches!(inst(f, d), Some(Op::Bin(SUB, _, z)) if z == x)
        {
            r.lerps += 1;
        }
        // cross lane: p - q, p = a*b, q = c*d, the four distinct and lanes of two pairs
        if let Op::Bin(SUB, x, y) = op
            && f.is_float(f.ty_of(a))
            && let (Some((p0, p1)), Some((q0, q1))) = (fmul(f, *x), fmul(f, *y))
        {
            let lane = |v: Arg| crate::vector::provenance_pub(f, v);
            if let (Some((s0, l0)), Some((s1, l1)), Some((t0, m0)), Some((t1, m1))) = (lane(p0), lane(p1), lane(q0), lane(q1))
                && s0 == t0
                && s1 == t1
                && l0 == m1
                && l1 == m0
                && l0 != l1
            {
                r.cross_lanes += 1;
            }
        }
        // address: an add of a shifted/multiplied index feeding a buffer load's offset
        if let Op::Call { op: DxOp::RawBufferLoad | DxOp::RawBufferStore | DxOp::BufferLoad, args, .. } = op
            && args.len() > 1
        {
            let mut off = args[1];
            if let Some(Op::Bin(ADD, b, k)) = inst(f, off)
                && f.const_int(*k).is_some()
            {
                off = *b;
            }
            if let Some(Op::Bin(ADD, x, y)) = inst(f, off) {
                let scaled = |v: Arg| matches!(inst(f, v), Some(Op::Bin(SHL | MUL, _, k)) if f.const_int(*k).is_some());
                if scaled(*x) || scaled(*y) {
                    r.addresses += 1;
                }
            }
        }
    }
    r.f16_unpack_pairs = unpack.values().filter(|&&m| m == 3).count();
    let _ = uses;
    uniformity(f, &mut r);
    r
}

/// Values the same in every lane: constants, thread-group ids, constant
/// buffer reads, descriptor handles, lane reads that broadcast, and what is
/// computed from them alone; a variable only when every write of it is
/// uniform and none sits under a lane-varying branch (conservatively, any
/// loop holding one).
fn uniformity(f: &Func, r: &mut Found) {
    let mut varying: HashSet<u32> = HashSet::new();
    let mut var_varying: HashSet<u32> = HashSet::new();
    let source_varies = |op: &Op| match op {
        Op::Call { op, .. } => matches!(
            op,
            DxOp::ThreadId | DxOp::ThreadIdInGroup | DxOp::FlattenedThreadIdInGroup | DxOp::WaveGetLaneIndex | DxOp::QuadReadLaneAt | DxOp::QuadOp | DxOp::AtomicBinOp | DxOp::AtomicCompareExchange
        ) || matches!(op, DxOp::Other(_)),
        Op::Load(_) | Op::Rmw(..) | Op::CmpXchg(..) => true,
        _ => false,
    };
    let broadcasts = |op: &Op| matches!(op, Op::Call { op: DxOp::WaveReadLaneFirst | DxOp::WaveActiveBallot | DxOp::WaveActiveBit | DxOp::WaveActiveOp | DxOp::WaveAllTrue | DxOp::WaveAnyTrue, .. });
    for _ in 0..8 {
        let before = (varying.len(), var_varying.len());
        fn go(f: &Func, n: &[Node], ctl: bool, varying: &mut HashSet<u32>, var_varying: &mut HashSet<u32>, source_varies: &dyn Fn(&Op) -> bool, broadcasts: &dyn Fn(&Op) -> bool) {
            for x in n {
                match x {
                    Node::Code(c) => {
                        for &i in c {
                            let op = &f.insts[i as usize].op;
                            let v = if broadcasts(op) {
                                false
                            } else if source_varies(op) {
                                true
                            } else if let Op::VarGet(var) = op {
                                var_varying.contains(var)
                            } else {
                                Func::args(op).iter().any(|a| matches!(a, Arg::I(d) if varying.contains(d)))
                            };
                            if let Op::VarSet(var, a) = op
                                && (!ctl || matches!(a, Arg::I(d) if varying.contains(d)))
                            {
                                var_varying.insert(*var);
                            }
                            if v {
                                varying.insert(i);
                            }
                        }
                    }
                    Node::If { cond, then, els } => {
                        let u = !matches!(cond, Arg::I(d) if varying.contains(d));
                        go(f, then, ctl && u, varying, var_varying, source_varies, broadcasts);
                        go(f, els, ctl && u, varying, var_varying, source_varies, broadcasts);
                    }
                    Node::Loop { body } => {
                        let any_varying_branch = has_varying_branch(body, varying);
                        go(f, body, ctl && !any_varying_branch, varying, var_varying, source_varies, broadcasts);
                    }
                    _ => {}
                }
            }
        }
        fn has_varying_branch(n: &[Node], varying: &HashSet<u32>) -> bool {
            n.iter().any(|x| match x {
                Node::If { cond, then, els } => matches!(cond, Arg::I(d) if varying.contains(d)) || has_varying_branch(then, varying) || has_varying_branch(els, varying),
                Node::Loop { body } => has_varying_branch(body, varying),
                _ => false,
            })
        }
        go(f, &f.body, true, &mut varying, &mut var_varying, &source_varies, &broadcasts);
        if (varying.len(), var_varying.len()) == before {
            break;
        }
    }
    let all = f.walk();
    for &i in &all {
        let op = &f.insts[i as usize].op;
        if matches!(op, Op::VarSet(..) | Op::Store(..)) || f.insts[i as usize].ty.base == u32::MAX {
            continue;
        }
        if let Some(crate::bridge::TyDef::Void) = f.types.get(f.insts[i as usize].ty.base as usize) {
            continue;
        }
        r.values += 1;
        if !varying.contains(&i) {
            r.uniform_values += 1;
        }
        if let Op::Call { op: DxOp::WaveReadLaneFirst | DxOp::WaveReadLaneAt, args, .. } = op
            && !matches!(args[0], Arg::I(d) if varying.contains(&d))
        {
            r.redundant_lane_reads += 1;
        }
    }
    fn branches(n: &[Node], varying: &HashSet<u32>, r: &mut Found) {
        for x in n {
            match x {
                Node::If { cond, then, els } => {
                    r.branches += 1;
                    if !matches!(cond, Arg::I(d) if varying.contains(d)) {
                        r.uniform_branches += 1;
                    }
                    branches(then, varying, r);
                    branches(els, varying, r);
                }
                Node::Loop { body } => branches(body, varying, r),
                _ => {}
            }
        }
    }
    branches(&f.body, &varying, r);
    let _ = ConstDef::Undef;
}
