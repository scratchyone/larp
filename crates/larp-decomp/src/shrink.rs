//! T3c: exact size passes over the candidate's body (after the emitter and larp-midir,
//! before larp-shader's clean-up), for shapes the emitter's region-by-region lowering makes
//! and today's lowering does not.
//!
//! [`fold_joins`]: a block that only merges values (phis, no body) and jumps on to the next
//! join is folded into that join: its predecessors jump to the join directly and the join's
//! phis take the merged values from them (`if a {..} else if b {..} else {..}` as one
//! three-way join, as today's path lays it out). A pure CFG change: every path computes the
//! same values in the same order.

use std::collections::HashMap;

use larp_shader::emit::decomp_bridge::{BlockDef, InstDef, OpDef, TermDef, Val};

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
