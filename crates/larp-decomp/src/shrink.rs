//! T3c: exact size passes over the candidate's body (after the emitter and larp-midir,
//! before larp-shader's clean-up), for shapes the emitter's region-by-region lowering makes
//! and today's lowering does not.
//!
//! [`fold_joins`]: a block that only merges values (phis, no body) and jumps on to the next
//! join is folded into that join: its predecessors jump to the join directly and the join's
//! phis take the merged values from them (`if a {..} else if b {..} else {..}` as one
//! three-way join, as today's path lays it out). A pure CFG change: every path computes the
//! same values in the same order.
//!
//! [`drop_noop_discards`]: `dx.op.discard(false)` does nothing (DXIL: the pixel is
//! discarded when the condition is true); the splices copy such calls where the reference's
//! condition was a constant in the candidate's values.
//!
//! [`fold_empty_arms`]: a conditional branch whose two ways reach the same block through
//! blocks that do nothing (no body, no phis), with the join's phis taking the same value on
//! both, is a jump.

use std::collections::HashMap;

use larp_shader::emit::decomp_bridge::{BlockDef, Bridge, ConstDef, InstDef, OpDef, Snapshot, TermDef, Val};

fn operands(op: &OpDef, mut f: impl FnMut(Val)) {
    match op {
        OpDef::Bin(_, a, b) | OpDef::Cmp(_, a, b) | OpDef::Store(a, b) | OpDef::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        OpDef::Cast(_, a) | OpDef::Extract(a, _) | OpDef::Load(a) => f(*a),
        OpDef::Select(a, b, c) | OpDef::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        OpDef::Call(_, xs) => xs.iter().copied().for_each(f),
        OpDef::Gep(_, a, xs) => {
            f(*a);
            xs.iter().copied().for_each(f);
        }
        OpDef::Phi(xs) => xs.iter().for_each(|(v, _)| f(*v)),
    }
}

fn targets(t: &Option<TermDef>) -> Vec<usize> {
    match t {
        Some(TermDef::Br(b)) => vec![*b],
        Some(TermDef::CondBr(_, a, b)) => vec![*a, *b],
        _ => Vec::new(),
    }
}

/// Folds merge-only blocks into the join they jump to (see the module doc). Returns how
/// many blocks were folded; `blocks` keeps its numbering (folded blocks become unreachable
/// and are dropped by [`drop_unreachable`]).
pub fn fold_joins(insts: &mut [InstDef], blocks: &mut [BlockDef]) -> usize {
    let mut folded = 0;
    loop {
        let n = blocks.len();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (b, bd) in blocks.iter().enumerate() {
            for t in targets(&bd.term) {
                preds[t].push(b);
            }
        }
        let reached = reachable(blocks);
        let headers = loop_headers(blocks);
        // uses of each instruction: (user inst or usize::MAX for a terminator)
        let mut uses: HashMap<u32, Vec<u32>> = HashMap::new();
        for (b, bd) in blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in bd.phis.iter().chain(&bd.body) {
                operands(&insts[i as usize].op, |v| {
                    if let Val::Inst(x) = v {
                        uses.entry(x).or_default().push(i);
                    }
                });
            }
            if let Some(TermDef::CondBr(Val::Inst(x), ..)) = bd.term {
                uses.entry(x).or_default().push(u32::MAX);
            }
        }
        let mut did = false;
        for b in 1..n {
            if !reached[b] || !blocks[b].body.is_empty() {
                continue;
            }
            let Some(TermDef::Br(j)) = blocks[b].term else { continue };
            // loops are left alone: no header, no back edge
            if j == b || headers[j] || headers[b] {
                continue;
            }
            let ps = preds[b].clone();
            if ps.is_empty() {
                continue;
            }
            // a predecessor reaching the join directly, or the block twice, would need two
            // incoming entries for one edge
            if ps.iter().any(|&p| preds[j].contains(&p) || targets(&blocks[p].term).iter().filter(|&&t| t == b).count() != 1) {
                continue;
            }
            // the block's phis are read only by the join's phis
            let jphis: Vec<u32> = blocks[j].phis.clone();
            let ok = blocks[b].phis.iter().all(|&ph| uses.get(&ph).is_none_or(|us| us.iter().all(|u| jphis.contains(u))));
            if !ok {
                continue;
            }
            // a join phi reading a phi of b for its own b edge only
            let bphis: Vec<u32> = blocks[b].phis.clone();
            let incoming_of = |insts: &[InstDef], ph: u32, p: usize| -> Option<Val> {
                match &insts[ph as usize].op {
                    OpDef::Phi(xs) => xs.iter().find(|(_, from)| *from == p).map(|(v, _)| *v),
                    _ => None,
                }
            };
            let mut rewrite = Vec::new();
            let mut bad = false;
            for &jp in &jphis {
                let OpDef::Phi(xs) = &insts[jp as usize].op else {
                    bad = true;
                    break;
                };
                let mut out = Vec::new();
                for &(v, from) in xs {
                    if from == b {
                        for &p in &ps {
                            let w = match v {
                                Val::Inst(x) if bphis.contains(&x) => match incoming_of(insts, x, p) {
                                    Some(w) => w,
                                    None => {
                                        bad = true;
                                        v
                                    }
                                },
                                _ => v,
                            };
                            out.push((w, p));
                        }
                    } else {
                        if let Val::Inst(x) = v
                            && bphis.contains(&x)
                        {
                            bad = true;
                        }
                        out.push((v, from));
                    }
                }
                rewrite.push((jp, out));
            }
            if bad {
                continue;
            }
            for (jp, out) in rewrite {
                insts[jp as usize].op = OpDef::Phi(out);
            }
            for &p in &ps {
                blocks[p].term = match blocks[p].term {
                    Some(TermDef::Br(_)) => Some(TermDef::Br(j)),
                    Some(TermDef::CondBr(c, x, y)) => Some(TermDef::CondBr(c, if x == b { j } else { x }, if y == b { j } else { y })),
                    t => t,
                };
            }
            blocks[b].phis.clear();
            blocks[b].term = Some(TermDef::Ret);
            folded += 1;
            did = true;
            break;
        }
        if !did {
            return folded;
        }
    }
}

fn reachable(blocks: &[BlockDef]) -> Vec<bool> {
    let mut seen = vec![false; blocks.len()];
    let mut stack = vec![0usize];
    while let Some(b) = stack.pop() {
        if b >= blocks.len() || seen[b] {
            continue;
        }
        seen[b] = true;
        stack.extend(targets(&blocks[b].term));
    }
    seen
}

/// Blocks a back edge enters (depth-first from the entry: an edge to a block on the stack).
fn loop_headers(blocks: &[BlockDef]) -> Vec<bool> {
    let n = blocks.len();
    let mut state = vec![0u8; n]; // 0 new, 1 on stack, 2 done
    let mut head = vec![false; n];
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    state[0] = 1;
    while let Some(top) = stack.len().checked_sub(1) {
        let (b, k) = stack[top];
        let ts = targets(&blocks[b].term);
        if k < ts.len() {
            stack[top].1 += 1;
            let t = ts[k];
            if t >= n {
                continue;
            }
            match state[t] {
                0 => {
                    state[t] = 1;
                    stack.push((t, 0));
                }
                1 => head[t] = true,
                _ => {}
            }
        } else {
            state[b] = 2;
            stack.pop();
        }
    }
    head
}

/// Drops blocks nothing reaches, renumbering the rest (and phi incoming blocks).
pub fn drop_unreachable(insts: &mut [InstDef], blocks: Vec<BlockDef>) -> Vec<BlockDef> {
    let reached = reachable(&blocks);
    let mut map = vec![usize::MAX; blocks.len()];
    let mut k = 0;
    for (b, &r) in reached.iter().enumerate() {
        if r {
            map[b] = k;
            k += 1;
        }
    }
    let mut out = Vec::with_capacity(k);
    for (b, mut bd) in blocks.into_iter().enumerate() {
        if !reached[b] {
            continue;
        }
        bd.term = match bd.term {
            Some(TermDef::Br(t)) => Some(TermDef::Br(map[t])),
            Some(TermDef::CondBr(c, x, y)) => Some(TermDef::CondBr(c, map[x], map[y])),
            t => t,
        };
        for &ph in &bd.phis {
            if let OpDef::Phi(xs) = &mut insts[ph as usize].op {
                xs.retain(|(_, from)| reached[*from]);
                for (_, from) in xs.iter_mut() {
                    *from = map[*from];
                }
            }
        }
        out.push(bd);
    }
    out
}

/// Removes `dx.op.discard(_, false)` calls. Returns how many.
pub fn drop_noop_discards(snap: &Snapshot, blocks: &mut [BlockDef]) -> usize {
    let Some(f) = snap.funcs.iter().position(|f| f.name == "dx.op.discard") else { return 0 };
    let is_false = |v: Val| matches!(v, Val::Const(c) if matches!(snap.consts.get(c as usize), Some((_, ConstDef::Int(0)))));
    let mut n = 0;
    for b in blocks.iter_mut() {
        let before = b.body.len();
        b.body.retain(|&i| !matches!(&snap.insts[i as usize].op, OpDef::Call(g, xs) if *g as usize == f && xs.len() == 2 && is_false(xs[1])));
        n += before - b.body.len();
    }
    n
}

/// Conditional branches whose two ways meet through empty blocks become jumps (see the
/// module doc). Returns how many.
pub fn fold_empty_arms(insts: &mut [InstDef], blocks: &mut [BlockDef]) -> usize {
    let empty = |blocks: &[BlockDef], b: usize| blocks[b].body.is_empty() && blocks[b].phis.is_empty();
    let mut n = 0;
    let mut reached = reachable(blocks);
    for p in 0..blocks.len() {
        if !reached[p] {
            continue;
        }
        let Some(TermDef::CondBr(_, a, b)) = blocks[p].term else { continue };
        let fwd = |x: usize| -> (usize, usize) {
            // (block the edge arrives at, block the join sees it from)
            match blocks[x].term {
                Some(TermDef::Br(t)) if empty(blocks, x) && t != x => (t, x),
                _ => (x, p),
            }
        };
        let ((ja, fa), (jb, fb)) = (if a == b { (a, p) } else { fwd(a) }, if a == b { (b, p) } else { fwd(b) });
        if ja != jb || a == b {
            continue;
        }
        let j = ja;
        // the edges into j: from fa and from fb (one of them may be p itself)
        let mut ok = true;
        let mut rewrites = Vec::new();
        for &ph in &blocks[j].phis {
            let OpDef::Phi(xs) = &insts[ph as usize].op else {
                ok = false;
                break;
            };
            let va = xs.iter().find(|(_, f)| *f == fa).map(|(v, _)| *v);
            let vb = xs.iter().find(|(_, f)| *f == fb).map(|(v, _)| *v);
            if va.is_none() || va != vb {
                ok = false;
                break;
            }
            let mut out: Vec<(Val, usize)> = xs.iter().copied().filter(|(_, f)| *f != fa && *f != fb).collect();
            out.push((va.unwrap(), p));
            rewrites.push((ph, out));
        }
        if !ok {
            continue;
        }
        // the empty arm blocks must have no other predecessors (else j keeps their edges)
        let preds_of = |x: usize| blocks.iter().enumerate().filter(|(k, _)| reached[*k]).map(|(_, bd)| bd).filter(|bd| targets(&bd.term).contains(&x)).count();
        if (fa != p && preds_of(fa) != 1) || (fb != p && preds_of(fb) != 1) {
            continue;
        }
        for (ph, out) in rewrites {
            insts[ph as usize].op = OpDef::Phi(out);
        }
        blocks[p].term = Some(TermDef::Br(j));
        for x in [fa, fb] {
            if x != p {
                blocks[x].term = Some(TermDef::Ret);
            }
        }
        n += 1;
        reached = reachable(blocks);
    }
    n
}

/// [`drop_noop_discards`], [`fold_empty_arms`] and [`fold_joins`] on `br`'s body (off with
/// `SHRINK_NO_CFG`). Returns whether anything changed.
pub fn cfg(br: &mut Bridge<'_>) -> bool {
    if std::env::var_os("SHRINK_NO_CFG").is_some() {
        return false;
    }
    let s = br.snapshot();
    let mut blocks = s.blocks.clone();
    let d = drop_noop_discards(&s, &mut blocks);
    let mut insts = s.insts;
    let mut n = d;
    loop {
        let k = fold_empty_arms(&mut insts, &mut blocks) + fold_joins(&mut insts, &mut blocks);
        if k == 0 {
            break;
        }
        n += k;
    }
    if n == 0 {
        return false;
    }
    let blocks = drop_unreachable(&mut insts, blocks);
    br.replace_code(insts, blocks);
    true
}
