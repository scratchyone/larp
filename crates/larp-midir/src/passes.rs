//! Exact clean-up on the tree: constant folding and integer identities,
//! scoped value numbering, dead code, and sinking toward uses (shorter live
//! ranges, fewer values live at once).
//!
//! Every rewrite gives the same bits for every input: integer arithmetic is
//! wrapping two's complement at the value's width, float operations are
//! never re-associated, folded or reordered, and only operations without
//! effects move or merge.

use std::collections::HashMap;

use crate::bridge::ConstDef;
use crate::ir::{Arg, Effect, Func, Node, Op};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stats {
    pub folded: usize,
    pub identities: usize,
    pub reassociated: usize,
    pub numbered: usize,
    pub dead: usize,
    pub sunk: usize,
    pub sunk_into_arms: usize,
    pub rematerialized: usize,
}

const ADD: u8 = 0;
const SUB: u8 = 1;
const MUL: u8 = 2;
const SHL: u8 = 7;
const LSHR: u8 = 8;
const ASHR: u8 = 9;
const AND: u8 = 10;
const OR: u8 = 11;
const XOR: u8 = 12;

fn sext(bits: u32, x: i64) -> i64 {
    if bits >= 64 {
        x
    } else {
        let s = 64 - bits;
        (x << s) >> s
    }
}

/// Replaces uses everywhere through `repl` (chains followed).
pub fn apply(f: &mut Func, repl: &HashMap<u32, Arg>) {
    if repl.is_empty() {
        return;
    }
    let res = |mut a: Arg| {
        let mut k = 0;
        while let Arg::I(v) = a {
            match repl.get(&v) {
                Some(&x) if k < 100_000 => {
                    a = x;
                    k += 1;
                }
                _ => break,
            }
        }
        a
    };
    for i in f.walk() {
        for a in Func::args_mut(&mut f.insts[i as usize].op) {
            *a = res(*a);
        }
    }
    fn conds(n: &mut [Node], res: &dyn Fn(Arg) -> Arg) {
        for x in n {
            match x {
                Node::If { cond, then, els } => {
                    *cond = res(*cond);
                    conds(then, res);
                    conds(els, res);
                }
                Node::Loop { body } => conds(body, res),
                _ => {}
            }
        }
    }
    conds(&mut f.body, &res);
    remove(f, &|i| repl.contains_key(&i));
}

/// Drops instructions from the tree.
pub fn remove(f: &mut Func, gone: &dyn Fn(u32) -> bool) {
    fn go(n: &mut Vec<Node>, gone: &dyn Fn(u32) -> bool) {
        for x in n.iter_mut() {
            match x {
                Node::Code(c) => c.retain(|&i| !gone(i)),
                Node::If { then, els, .. } => {
                    go(then, gone);
                    go(els, gone);
                }
                Node::Loop { body } => go(body, gone),
                _ => {}
            }
        }
    }
    go(&mut f.body, gone);
}

fn fold_one(f: &mut Func, i: u32, st: &mut Stats) -> Option<Arg> {
    let ty = f.insts[i as usize].ty;
    if ty.lanes != 1 {
        return None;
    }
    let op = f.insts[i as usize].op.clone();
    let bits = f.int_bits(ty);
    let k = |f: &Func, a: Arg| f.const_int(a);
    match op {
        Op::Bin(c, a, b) if bits.is_some() => {
            let bits = bits?;
            let (ka, kb) = (k(f, a), k(f, b));
            if let (Some(x), Some(y)) = (ka, kb) {
                let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
                let (ux, uy) = (x as u64 & mask, y as u64 & mask);
                let r: Option<u64> = match c {
                    ADD => Some(ux.wrapping_add(uy)),
                    SUB => Some(ux.wrapping_sub(uy)),
                    MUL => Some(ux.wrapping_mul(uy)),
                    AND => Some(ux & uy),
                    OR => Some(ux | uy),
                    XOR => Some(ux ^ uy),
                    SHL if uy < u64::from(bits) => Some(ux << uy),
                    LSHR if uy < u64::from(bits) => Some(ux >> uy),
                    ASHR if uy < u64::from(bits) => Some((sext(bits, ux as i64) >> uy) as u64),
                    _ => None,
                };
                if let Some(r) = r {
                    st.folded += 1;
                    return Some(f.konst(ty.base, ConstDef::Int(sext(bits, (r & mask) as i64))));
                }
                return None;
            }
            let all = sext(bits, -1);
            let id = match (c, ka, kb) {
                (ADD | SUB | OR | XOR | SHL | LSHR | ASHR, _, Some(0)) => Some(a),
                (ADD | OR | XOR, Some(0), _) => Some(b),
                (MUL, _, Some(1)) => Some(a),
                (MUL, Some(1), _) => Some(b),
                (AND, _, Some(x)) if x == all => Some(a),
                (AND, Some(x), _) if x == all => Some(b),
                (AND | OR, _, _) if a == b => Some(a),
                _ => None,
            };
            if id.is_some() {
                st.identities += 1;
                return id;
            }
            if c == SUB && a == b || c == XOR && a == b || (c == AND || c == MUL) && (ka == Some(0) || kb == Some(0)) {
                st.identities += 1;
                return Some(f.konst(ty.base, ConstDef::Int(0)));
            }
            // (x + c1) + c2 -> x + (c1 + c2); (x - c1) + c2 likewise
            if c == ADD
                && let Some(c2) = kb
                && let Arg::I(inner) = a
                && let Op::Bin(ic @ (ADD | SUB), x, kc) = f.insts[inner as usize].op.clone()
                && f.insts[inner as usize].ty == ty
                && let Some(c1) = k(f, kc)
            {
                let c1 = if ic == SUB { c1.wrapping_neg() } else { c1 };
                let sum = sext(bits, c1.wrapping_add(c2));
                let kk = f.konst(ty.base, ConstDef::Int(sum));
                f.insts[i as usize].op = Op::Bin(ADD, x, kk);
                st.reassociated += 1;
                return if sum == 0 { Some(x) } else { None };
            }
            None
        }
        Op::Select(c, a, b) => {
            if a == b {
                st.identities += 1;
                return Some(a);
            }
            match k(f, c) {
                Some(0) => {
                    st.folded += 1;
                    Some(b)
                }
                Some(_) => {
                    st.folded += 1;
                    Some(a)
                }
                None => None,
            }
        }
        _ => None,
    }
}

/// Folds constants and integer identities until nothing changes.
pub fn fold(f: &mut Func, st: &mut Stats) {
    loop {
        let mut repl = HashMap::new();
        for i in f.walk() {
            if let Some(a) = fold_one(f, i, st) {
                repl.insert(i, a);
            }
        }
        if repl.is_empty() {
            break;
        }
        apply(f, &repl);
    }
}

fn commutes(op: &Op) -> bool {
    matches!(op, Op::Bin(ADD | MUL | AND | OR | XOR, ..))
}

/// Pure operations equal in kind, type and operands, where one dominates
/// the other in the tree, become one.
pub fn number(f: &mut Func, st: &mut Stats) {
    fn go(f: &Func, n: &[Node], scopes: &mut Vec<HashMap<(crate::ir::Ty, Op), u32>>, repl: &mut HashMap<u32, Arg>) {
        for x in n {
            match x {
                Node::Code(c) => {
                    for &i in c {
                        if f.effect(i) != Effect::Pure || matches!(f.insts[i as usize].op, Op::Phi(_) | Op::VarGet(_)) {
                            continue;
                        }
                        let mut op = f.insts[i as usize].op.clone();
                        for a in Func::args_mut(&mut op) {
                            while let Arg::I(v) = *a {
                                match repl.get(&v) {
                                    Some(&r) => *a = r,
                                    None => break,
                                }
                            }
                        }
                        if commutes(&op)
                            && f.int_bits(f.insts[i as usize].ty).is_some()
                            && let Op::Bin(_, a, b) = &mut op
                            && *b < *a
                        {
                            std::mem::swap(a, b);
                        }
                        let key = (f.insts[i as usize].ty, op);
                        if let Some(&e) = scopes.iter().rev().find_map(|s| s.get(&key)) {
                            repl.insert(i, Arg::I(e));
                        } else {
                            scopes.last_mut().expect("scope").insert(key, i);
                        }
                    }
                }
                Node::If { then, els, .. } => {
                    scopes.push(HashMap::new());
                    go(f, then, scopes, repl);
                    scopes.pop();
                    scopes.push(HashMap::new());
                    go(f, els, scopes, repl);
                    scopes.pop();
                }
                Node::Loop { body } => {
                    scopes.push(HashMap::new());
                    go(f, body, scopes, repl);
                    scopes.pop();
                }
                _ => {}
            }
        }
    }
    let mut repl = HashMap::new();
    go(f, &f.body.clone(), &mut vec![HashMap::new()], &mut repl);
    st.numbered += repl.len();
    apply(f, &repl);
}

/// Every instruction's uses, counted (tree conditions included).
pub fn use_counts(f: &Func) -> HashMap<u32, usize> {
    let mut u = HashMap::new();
    for i in f.walk() {
        for a in Func::args(&f.insts[i as usize].op) {
            if let Arg::I(v) = a {
                *u.entry(v).or_default() += 1;
            }
        }
    }
    fn conds(n: &[Node], u: &mut HashMap<u32, usize>) {
        for x in n {
            match x {
                Node::If { cond, then, els } => {
                    if let Arg::I(v) = cond {
                        *u.entry(*v).or_default() += 1;
                    }
                    conds(then, u);
                    conds(els, u);
                }
                Node::Loop { body } => conds(body, u),
                _ => {}
            }
        }
    }
    conds(&f.body, &mut u);
    u
}

/// Removes operations without effects that nothing reads.
pub fn dead(f: &mut Func, st: &mut Stats) {
    loop {
        let u = use_counts(f);
        let gone: std::collections::HashSet<u32> = f
            .walk()
            .into_iter()
            .filter(|&i| {
                !u.contains_key(&i)
                    && (f.effect(i) == Effect::Pure && !matches!(f.insts[i as usize].op, Op::VarSet(..))
                        || matches!(f.insts[i as usize].op, Op::VarGet(_)))
            })
            .collect();
        if gone.is_empty() {
            break;
        }
        st.dead += gone.len();
        remove(f, &|i| gone.contains(&i));
    }
}

/// Where a use is: the path of (sequence position, arm) down the tree.
type Path = Vec<(usize, u8)>;

fn paths(n: &[Node], prefix: &mut Path, out: &mut HashMap<u32, Vec<Path>>, at: &mut HashMap<u32, Path>, f: &Func) {
    for (k, x) in n.iter().enumerate() {
        match x {
            Node::Code(c) => {
                for (j, &i) in c.iter().enumerate() {
                    let mut p = prefix.clone();
                    p.push((k, 0));
                    p.push((j, 0));
                    for a in Func::args(&f.insts[i as usize].op) {
                        if let Arg::I(v) = a {
                            out.entry(v).or_default().push(p.clone());
                        }
                    }
                    at.insert(i, p);
                }
            }
            Node::If { cond, then, els } => {
                if let Arg::I(v) = cond {
                    let mut p = prefix.clone();
                    p.push((k, 0));
                    out.entry(*v).or_default().push(p);
                }
                prefix.push((k, 1));
                paths(then, prefix, out, at, f);
                prefix.pop();
                prefix.push((k, 2));
                paths(els, prefix, out, at, f);
                prefix.pop();
            }
            Node::Loop { body } => {
                prefix.push((k, 3));
                paths(body, prefix, out, at, f);
                prefix.pop();
            }
            _ => {}
        }
    }
}

fn seq_at<'a>(n: &'a mut Vec<Node>, path: &[(usize, u8)]) -> &'a mut Vec<Node> {
    let mut cur = n;
    for &(k, arm) in path {
        cur = match &mut cur[k] {
            Node::If { then, els, .. } => {
                if arm == 1 {
                    then
                } else {
                    els
                }
            }
            Node::Loop { body } => body,
            _ => unreachable!("path through code"),
        };
    }
    cur
}

/// Moves operations without effects down to their uses: into the one
/// `If` arm that holds all of them (never into a loop), else to just before
/// the first use. Operations with more than one operand move only into
/// arms (moving them down a sequence may lengthen two lives to shorten one).
pub fn sink(f: &mut Func, st: &mut Stats) {
    for _ in 0..4 {
        pad(&mut f.body);
        let mut uses = HashMap::new();
        let mut at = HashMap::new();
        paths(&f.body.clone(), &mut Vec::new(), &mut uses, &mut at, f);
        let mut moves: Vec<(u32, Path, usize)> = Vec::new();
        let order = f.walk();
        for &i in order.iter().rev() {
            let inst = &f.insts[i as usize];
            if f.effect(i) != Effect::Pure || matches!(inst.op, Op::Phi(_) | Op::VarGet(_) | Op::VarSet(..) | Op::Field(..)) {
                continue;
            }
            let Some(us) = uses.get(&i) else { continue };
            let def = &at[&i];
            // the def's sequence is def[..len-2], its code node def[len-2].0, index def[len-1].0
            let seq = &def[..def.len() - 2];
            let (node, idx) = (def[def.len() - 2].0, def[def.len() - 1].0);
            // common prefix of the uses below `seq`
            let mut target: Path = seq.to_vec();
            let below: Vec<&Path> = us.iter().collect();
            let mut depth = seq.len();
            let mut into_arm = false;
            loop {
                let first = below[0].get(depth).copied();
                let Some((k, arm)) = first else { break };
                if arm == 0 || arm == 3 || !below.iter().all(|p| p.get(depth) == Some(&(k, arm)) && p.len() > depth + 1) {
                    break;
                }
                target.push((k, arm));
                depth += 1;
                into_arm = true;
            }
            let operands = Func::args(&inst.op).iter().filter(|a| matches!(a, Arg::I(_))).count();
            if !into_arm {
                if operands > 1 {
                    continue;
                }
                // to just before the first use in this sequence
                let first = below.iter().map(|p| (p[depth].0, p.get(depth + 1).map_or(0, |x| x.0))).min().expect("a use");
                if first.0 == node {
                    // same code node: before the first use there
                    if first.1 > idx + 1 {
                        moves.push((i, target.clone(), usize::MAX - first.1));
                    }
                    continue;
                }
                if first.0 > node + 1 || first.0 == node + 1 && first.1 > 0 {
                    moves.push((i, target.clone(), first.0));
                }
                continue;
            }
            moves.push((i, target, 0));
        }
        if moves.is_empty() {
            merge(&mut f.body);
            break;
        }
        // apply: every sequence has a code node first and between any two
        // other nodes (`pad`), so moves only insert into code nodes
        let moved: std::collections::HashSet<u32> = moves.iter().map(|m| m.0).collect();
        remove(f, &|i| moved.contains(&i));
        let rank: HashMap<u32, usize> = order.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        moves.sort_by_key(|m| rank[&m.0]);
        let mut starts: HashMap<(Path, usize), usize> = HashMap::new();
        for (i, path, pos) in &moves {
            let seq = seq_at(&mut f.body, path);
            if *pos == 0 && path.len() > at[i].len() - 2 {
                let n = starts.entry((path.clone(), 0)).or_default();
                if let Node::Code(c) = &mut seq[0] {
                    c.insert(*n, *i);
                    *n += 1;
                }
                st.sunk_into_arms += 1;
            } else if *pos > usize::MAX / 2 {
                let def = &at[i];
                let node = def[def.len() - 2].0;
                let before = usize::MAX - pos;
                if let Node::Code(c) = &mut seq[node] {
                    let p = c
                        .iter()
                        .position(|&x| !moved.contains(&x) && at.get(&x).is_some_and(|q| q.last().expect("index").0 >= before))
                        .unwrap_or(c.len());
                    c.insert(p, *i);
                }
            } else if let Node::Code(c) = &mut seq[*pos] {
                let n = starts.entry((path.clone(), *pos)).or_default();
                c.insert(*n, *i);
                *n += 1;
            } else if let Node::Code(c) = &mut seq[*pos - 1] {
                c.push(*i);
            }
        }
        st.sunk += moves.len();
        merge(&mut f.body);
    }
}

/// A code node first in every sequence and between any two other nodes.
pub fn pad(n: &mut Vec<Node>) {
    let old = std::mem::take(n);
    for x in old {
        let x = match x {
            Node::If { cond, mut then, mut els } => {
                pad(&mut then);
                pad(&mut els);
                Node::If { cond, then, els }
            }
            Node::Loop { mut body } => {
                pad(&mut body);
                Node::Loop { body }
            }
            x => x,
        };
        if !matches!(x, Node::Code(_)) && !matches!(n.last(), Some(Node::Code(_))) {
            n.push(Node::Code(Vec::new()));
        }
        n.push(x);
    }
    if n.is_empty() {
        n.push(Node::Code(Vec::new()));
    }
}

/// Neighbouring code nodes as one.
pub fn merge(n: &mut Vec<Node>) {
    let old = std::mem::take(n);
    for x in old {
        let x = match x {
            Node::If { cond, mut then, mut els } => {
                merge(&mut then);
                merge(&mut els);
                Node::If { cond, then, els }
            }
            Node::Loop { mut body } => {
                merge(&mut body);
                Node::Loop { body }
            }
            x => x,
        };
        if let (Some(Node::Code(a)), Node::Code(b)) = (n.last_mut(), &x) {
            a.extend(b);
            continue;
        }
        if matches!(&x, Node::Code(c) if c.is_empty()) {
            continue;
        }
        n.push(x);
    }
}

#[derive(Clone, Copy)]
enum UseAt {
    Inst(u32),
    Cond,
}

/// Re-computes, next to each group of its uses, a value made by one cheap
/// operation from one other value and constants (`base + 432`, `x << 4`,
/// a compare with a constant), so that only its operand stays live across
/// the code between: the inverse of hoisting, done where many such values
/// of one operand were live at once. Each copy is the same operation on the
/// same operands, so it gives the same bits.
pub fn remat(f: &mut Func, st: &mut Stats) {
    for _ in 0..4 {
        pad(&mut f.body);
        // uses: value -> (user, sequence path, node, index)
        let mut uses: HashMap<u32, Vec<(UseAt, Path, usize, usize)>> = HashMap::new();
        let mut home: HashMap<u32, (Path, usize)> = HashMap::new();
        fn walk(n: &[Node], p: &mut Path, f: &Func, uses: &mut HashMap<u32, Vec<(UseAt, Path, usize, usize)>>, home: &mut HashMap<u32, (Path, usize)>) {
            for (k, x) in n.iter().enumerate() {
                match x {
                    Node::Code(c) => {
                        for (j, &i) in c.iter().enumerate() {
                            home.insert(i, (p.clone(), k));
                            for a in Func::args(&f.insts[i as usize].op) {
                                if let Arg::I(v) = a {
                                    uses.entry(v).or_default().push((UseAt::Inst(i), p.clone(), k, j));
                                }
                            }
                        }
                    }
                    Node::If { cond, then, els } => {
                        if let Arg::I(v) = cond {
                            uses.entry(*v).or_default().push((UseAt::Cond, p.clone(), k - 1, usize::MAX));
                        }
                        p.push((k, 1));
                        walk(then, p, f, uses, home);
                        p.pop();
                        p.push((k, 2));
                        walk(els, p, f, uses, home);
                        p.pop();
                    }
                    Node::Loop { body } => {
                        p.push((k, 3));
                        walk(body, p, f, uses, home);
                        p.pop();
                    }
                    _ => {}
                }
            }
        }
        walk(&f.body.clone(), &mut Vec::new(), f, &mut uses, &mut home);
        let mut inserts: Vec<(Path, usize, Option<u32>, u32)> = Vec::new();
        let mut rewrite: Vec<(UseAt, Path, usize, u32, u32)> = Vec::new();
        let mut gone: std::collections::HashSet<u32> = Default::default();
        let mut touched: std::collections::HashSet<u32> = Default::default();
        for i in f.walk() {
            let inst = &f.insts[i as usize];
            if inst.ty.lanes != 1 || f.effect(i) != Effect::Pure {
                continue;
            }
            if !matches!(inst.op, Op::Bin(..) | Op::Cast(..) | Op::Cmp(..)) {
                continue;
            }
            let ops: Vec<Arg> = Func::args(&inst.op).into_iter().filter(|a| matches!(a, Arg::I(_))).collect();
            if ops.len() != 1 || ops.iter().any(|a| matches!(a, Arg::I(x) if touched.contains(x))) {
                continue;
            }
            let Some(us) = uses.get(&i) else { continue };
            let (hp, hk) = home[&i].clone();
            // groups of uses by the code node they are placed in
            // (path, node, first index, the user there)
            let mut groups: Vec<(Path, usize, usize, Option<u32>)> = Vec::new();
            for (u, p, k, j) in us {
                if *p == hp && *k == hk {
                    continue;
                }
                let user = match u {
                    UseAt::Inst(x) => Some(*x),
                    UseAt::Cond => None,
                };
                match groups.iter_mut().find(|g| g.0 == *p && g.1 == *k) {
                    Some(g) => {
                        if *j < g.2 {
                            g.2 = *j;
                            g.3 = user;
                        }
                    }
                    None => groups.push((p.clone(), *k, *j, user)),
                }
            }
            if groups.is_empty() || groups.len() > 4 {
                continue;
            }
            let local = us.iter().any(|(_, p, k, _)| *p == hp && *k == hk);
            for (gi, g) in groups.iter().enumerate() {
                let copy = if gi == 0 && !local {
                    i
                } else {
                    let ty = f.insts[i as usize].ty;
                    let op = f.insts[i as usize].op.clone();
                    f.push(ty, op)
                };
                inserts.push((g.0.clone(), g.1, g.3, copy));
                for (u, p, k, _) in us {
                    if *p == g.0 && *k == g.1 {
                        rewrite.push((*u, p.clone(), *k, i, copy));
                    }
                }
            }
            touched.insert(i);
            if !local {
                gone.insert(i);
            }
            st.rematerialized += groups.len() - usize::from(!local);
        }
        if inserts.is_empty() {
            merge(&mut f.body);
            break;
        }
        // rewrite uses
        for (u, p, k, from, to) in &rewrite {
            if from == to {
                continue;
            }
            match u {
                UseAt::Inst(user) => {
                    for a in Func::args_mut(&mut f.insts[*user as usize].op) {
                        if *a == Arg::I(*from) {
                            *a = Arg::I(*to);
                        }
                    }
                }
                UseAt::Cond => {
                    let seq = seq_at(&mut f.body, p);
                    if let Node::If { cond, .. } = &mut seq[k + 1]
                        && *cond == Arg::I(*from)
                    {
                        *cond = Arg::I(*to);
                    }
                }
            }
        }
        remove(f, &|x| gone.contains(&x));
        // each copy right before the first user in its code node (or at its end, for a branch)
        for (p, k, user, copy) in inserts {
            let seq = seq_at(&mut f.body, &p);
            if let Node::Code(c) = &mut seq[k] {
                let at = user.and_then(|u| c.iter().position(|&x| x == u)).unwrap_or(c.len());
                c.insert(at, copy);
            }
        }
        merge(&mut f.body);
    }
}
