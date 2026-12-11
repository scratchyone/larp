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

pub fn operands(op: &OpDef, mut f: impl FnMut(Val)) {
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

pub fn targets(t: &Option<TermDef>) -> Vec<usize> {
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

pub fn reachable(blocks: &[BlockDef]) -> Vec<bool> {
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
pub fn loop_headers(blocks: &[BlockDef]) -> Vec<bool> {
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

/// Immediate dominators of the reachable blocks (Cooper, Harvey and Kennedy), `usize::MAX`
/// for the entry and unreachable blocks; and the reverse post-order.
pub fn dominators(blocks: &[BlockDef]) -> (Vec<usize>, Vec<usize>) {
    let n = blocks.len();
    let mut post = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    seen[0] = true;
    while let Some(top) = stack.len().checked_sub(1) {
        let (b, k) = stack[top];
        let ts = targets(&blocks[b].term);
        if k < ts.len() {
            stack[top].1 += 1;
            let t = ts[k];
            if t < n && !seen[t] {
                seen[t] = true;
                stack.push((t, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    let rpo: Vec<usize> = post.iter().rev().copied().collect();
    let mut order = vec![usize::MAX; n];
    for (k, &b) in rpo.iter().enumerate() {
        order[b] = k;
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &b in &rpo {
        for t in targets(&blocks[b].term) {
            if t < n {
                preds[t].push(b);
            }
        }
    }
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new = usize::MAX;
            for &p in &preds[b] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while order[x] > order[y] {
                            x = idom[x];
                        }
                        while order[y] > order[x] {
                            y = idom[y];
                        }
                    }
                    x
                };
            }
            if new != usize::MAX && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom[0] = usize::MAX;
    (idom, rpo)
}

/// What the conditional branches above a block say about i1 values there: a block entered
/// only by one edge of `br c` knows `c`, and through `or` (false), `and` (true) and
/// `xor _, true` the operands of `c`; every block it dominates knows the same. Uses of a
/// known value (a phi's incoming value: at the end of its incoming block) become the
/// constant; larp-shader's clean-up then folds them. Returns how many uses.
pub fn branch_facts(br: &mut Bridge<'_>) -> usize {
    let s = br.snapshot();
    let mut insts = s.insts;
    let mut blocks = s.blocks;
    let n = blocks.len();
    if n < 2 {
        return 0;
    }
    let (idom, rpo) = dominators(&blocks);
    let mut npred = vec![0usize; n];
    let mut single: Vec<Option<usize>> = vec![None; n];
    for &b in &rpo {
        for t in targets(&blocks[b].term) {
            if t < n {
                npred[t] += 1;
                single[t] = Some(b);
            }
        }
    }
    let is_true = |v: Val| -> Option<bool> {
        match v {
            Val::Const(c) => match s.consts.get(c as usize) {
                Some((_, ConstDef::Int(k))) => Some(k & 1 == 1),
                _ => None,
            },
            _ => None,
        }
    };
    let i1 = br.intern_type(&larp_shader::emit::decomp_bridge::TyDef::Int(1));
    let kt = Val::Const(br.intern_const(i1, &ConstDef::Int(-1)));
    let kf = Val::Const(br.intern_const(i1, &ConstDef::Int(0)));
    let mut facts: Vec<HashMap<u32, bool>> = vec![HashMap::new(); n];
    for &b in &rpo {
        let mut f = if idom[b] == usize::MAX { HashMap::new() } else { facts[idom[b]].clone() };
        if npred[b] == 1
            && let Some(p) = single[b]
            && let Some(TermDef::CondBr(Val::Inst(c), t, e)) = blocks[p].term
            && t != e
        {
            let mut work = vec![(c, b == t)];
            while let Some((x, v)) = work.pop() {
                if f.insert(x, v).is_some() {
                    continue;
                }
                match insts[x as usize].op {
                    OpDef::Bin(11, Val::Inst(a), Val::Inst(c2)) if !v => work.extend([(a, false), (c2, false)]),
                    OpDef::Bin(10, Val::Inst(a), Val::Inst(c2)) if v => work.extend([(a, true), (c2, true)]),
                    OpDef::Bin(12, Val::Inst(a), k) if insts[x as usize].ty == i1 && is_true(k) == Some(true) => work.push((a, !v)),
                    _ => {}
                }
            }
        }
        facts[b] = f;
    }
    let mut count = 0;
    // facts in, and i1 and/or/xor/select with a constant operand folded (alias), in reverse
    // post-order so an alias is known before its uses
    let mut alias: HashMap<u32, Val> = HashMap::new();
    let konst = |v: Val| is_true(v).or_else(|| if v == kt { Some(true) } else if v == kf { Some(false) } else { None });
    for &b in &rpo {
        let fb = facts[b].clone();
        let resolve = |v: Val, alias: &HashMap<u32, Val>, fb: &HashMap<u32, bool>, count: &mut usize| -> Val {
            let mut v = v;
            while let Val::Inst(x) = v {
                if let Some(&a) = alias.get(&x) {
                    v = a;
                } else {
                    break;
                }
            }
            if let Val::Inst(x) = v
                && let Some(&k) = fb.get(&x)
            {
                *count += 1;
                return if k { kt } else { kf };
            }
            v
        };
        for &ph in &blocks[b].phis {
            if let OpDef::Phi(xs) = &mut insts[ph as usize].op {
                for (v, from) in xs.iter_mut() {
                    let ff = facts.get(*from).cloned().unwrap_or_default();
                    *v = resolve(*v, &alias, &ff, &mut count);
                }
            }
        }
        let body = blocks[b].body.clone();
        let mut new_body = Vec::with_capacity(body.len());
        for &i in &body {
            let ty = insts[i as usize].ty;
            let mut op = insts[i as usize].op.clone();
            let use_facts = ty == i1 || matches!(op, OpDef::Select(..));
            let empty = HashMap::new();
            let ff = if use_facts { &fb } else { &empty };
            match &mut op {
                OpDef::Bin(_, a, c) | OpDef::Cmp(_, a, c) | OpDef::Store(a, c) | OpDef::AtomicRmw(_, a, c) => {
                    *a = resolve(*a, &alias, ff, &mut count);
                    *c = resolve(*c, &alias, ff, &mut count);
                }
                OpDef::Cast(_, a) | OpDef::Extract(a, _) | OpDef::Load(a) => *a = resolve(*a, &alias, &empty, &mut count),
                OpDef::Select(c, a, d) => {
                    *c = resolve(*c, &alias, &fb, &mut count);
                    *a = resolve(*a, &alias, &empty, &mut count);
                    *d = resolve(*d, &alias, &empty, &mut count);
                }
                OpDef::CmpXchg(a, c, d) => {
                    *a = resolve(*a, &alias, &empty, &mut count);
                    *c = resolve(*c, &alias, &empty, &mut count);
                    *d = resolve(*d, &alias, &empty, &mut count);
                }
                OpDef::Call(_, xs) => xs.iter_mut().for_each(|x| *x = resolve(*x, &alias, &empty, &mut count)),
                OpDef::Gep(_, a, xs) => {
                    *a = resolve(*a, &alias, &empty, &mut count);
                    xs.iter_mut().for_each(|x| *x = resolve(*x, &alias, &empty, &mut count));
                }
                OpDef::Phi(_) => {}
            }
            let folded = match op {
                OpDef::Bin(code @ (10 | 11 | 12), a, c) if ty == i1 => match (code, konst(a), konst(c)) {
                    (10, Some(true), _) => Some(c),
                    (10, _, Some(true)) => Some(a),
                    (10, Some(false), _) | (10, _, Some(false)) => Some(kf),
                    (11, Some(false), _) => Some(c),
                    (11, _, Some(false)) => Some(a),
                    (11, Some(true), _) | (11, _, Some(true)) => Some(kt),
                    (12, Some(false), _) => Some(c),
                    (12, _, Some(false)) => Some(a),
                    (12, Some(true), Some(true)) => Some(kf),
                    _ => None,
                },
                OpDef::Select(c, a, d) => match konst(c) {
                    Some(true) => Some(a),
                    Some(false) => Some(d),
                    None if a == d => Some(a),
                    None => nan_select(&s.funcs, &s.consts, &insts, c, a, d),
                },
                _ => None,
            };
            if let Some(v) = folded {
                alias.insert(i, v);
            }
            // De Morgan: or(!x, !y) = !and(x, y), and(!x, !y) = !or(x, y) (one not for two)
            if folded.is_none()
                && ty == i1
                && let OpDef::Bin(code @ (10 | 11), Val::Inst(l), Val::Inst(r)) = op
            {
                let not_of = |v: u32| match insts[v as usize].op {
                    OpDef::Bin(12, x, k) if konst(k) == Some(true) => Some(x),
                    OpDef::Bin(12, k, x) if konst(k) == Some(true) => Some(x),
                    _ => None,
                };
                if let (Some(x), Some(y)) = (not_of(l), not_of(r)) {
                    insts.push(InstDef { ty: i1, op: OpDef::Bin(if code == 10 { 11 } else { 10 }, x, y) });
                    let id = insts.len() as u32 - 1;
                    new_body.push(id);
                    op = OpDef::Bin(12, Val::Inst(id), kt);
                    count += 1;
                }
            }
            insts[i as usize].op = op;
            new_body.push(i);
        }
        blocks[b].body = new_body;
    }
    // phis read values defined anywhere: resolve aliases once more; terminators too
    for b in 0..n {
        for &ph in &blocks[b].phis.clone() {
            if let OpDef::Phi(xs) = &mut insts[ph as usize].op {
                for (v, _) in xs.iter_mut() {
                    while let Val::Inst(x) = *v {
                        match alias.get(&x) {
                            Some(&a) => *v = a,
                            None => break,
                        }
                    }
                }
            }
        }
        if let Some(TermDef::CondBr(c, t, e)) = blocks[b].term {
            let mut c = c;
            while let Val::Inst(x) = c {
                match alias.get(&x) {
                    Some(&a) => c = a,
                    None => break,
                }
            }
            blocks[b].term = Some(TermDef::CondBr(c, t, e));
        }
    }
    if count == 0 && alias.is_empty() {
        return 0;
    }
    dce(&mut insts, &mut blocks);
    count += alias.len();
    if count > 0 {
        br.replace_code(insts, blocks);
    }
    count
}

/// Removes instructions without uses and without effects (arithmetic, compares, casts,
/// selects, parts of results, phis; calls only to functions marked readnone).
pub fn dce(insts: &mut [InstDef], blocks: &mut [BlockDef]) {
    let _ = insts;
    loop {
        let mut used = vec![false; insts.len()];
        for bd in blocks.iter() {
            for &i in bd.phis.iter().chain(&bd.body) {
                operands(&insts[i as usize].op, |v| {
                    if let Val::Inst(x) = v {
                        used[x as usize] = true;
                    }
                });
            }
            if let Some(TermDef::CondBr(Val::Inst(x), ..)) = bd.term {
                used[x as usize] = true;
            }
        }
        let pure = |i: u32| matches!(insts[i as usize].op, OpDef::Bin(c, ..) if !(3..=6).contains(&c)) || matches!(insts[i as usize].op, OpDef::Cast(..) | OpDef::Cmp(..) | OpDef::Select(..) | OpDef::Extract(..) | OpDef::Phi(_));
        let mut gone = 0;
        for bd in blocks.iter_mut() {
            let before = bd.phis.len() + bd.body.len();
            bd.phis.retain(|&i| used[i as usize] || !pure(i));
            bd.body.retain(|&i| used[i as usize] || !pure(i));
            gone += before - bd.phis.len() - bd.body.len();
        }
        if gone == 0 {
            return;
        }
    }
}

/// The most instructions [`if_convert`] moves out of a branch arm.
const IF_CONVERT_MAX: usize = 6;

/// `br c, A, J` where `A` only computes (arithmetic, compares, casts, selects, parts of
/// results, readnone/readonly calls and quad reads) and jumps to `J`: `A`'s instructions run
/// before the branch and `J`'s phis take `select(c, from A, from p)` from `p`, which jumps to
/// `J`. Exact: nothing in `A` has an effect, so running it on the other way changes nothing
/// that way reads; DXIL defines no fault for any of them. (Quad reads and derivatives in
/// non-uniform control flow read lanes the branch left inactive as undefined; run
/// unconditionally, as today's path runs them, they read the lanes' values.)
/// Before larp-shader's clean-up only (it folds the one-way phis left behind).
pub fn if_convert(br: &mut Bridge<'_>) -> usize {
    let s = br.snapshot();
    let mut insts = s.insts;
    let mut blocks = s.blocks;
    let n = blocks.len();
    let speculatable = |op: &OpDef| match op {
        OpDef::Bin(c, ..) => !(3..=6).contains(c),
        OpDef::Cast(..) | OpDef::Cmp(..) | OpDef::Select(..) | OpDef::Extract(..) => true,
        OpDef::Call(f, _) => s.funcs.get(*f as usize).is_some_and(|f| {
            matches!(f.attr, Some(1) | Some(3)) || f.name.starts_with("dx.op.quadReadLaneAt") || f.name.starts_with("dx.op.quadOp")
        }),
        _ => false,
    };
    let mut done = 0;
    let headers = loop_headers(&blocks);
    for p in 0..n {
        let reached = reachable(&blocks);
        if !reached[p] {
            continue;
        }
        let Some(TermDef::CondBr(c, x, y)) = blocks[p].term else { continue };
        if x == y {
            continue;
        }
        let mut npred = vec![0usize; n];
        for (b, bd) in blocks.iter().enumerate() {
            if reached[b] {
                for t in targets(&bd.term) {
                    npred[t] += 1;
                }
            }
        }
        // which way is the arm: A one of x/y, J the other, A -> J
        let arm = [(x, y, true), (y, x, false)].into_iter().find(|&(a, j, _)| {
            a != p && j != p && npred[a] == 1 && blocks[a].phis.is_empty() && blocks[a].term == Some(TermDef::Br(j)) && !headers[a] && !headers[j]
                && blocks[a].body.len() <= IF_CONVERT_MAX
                && blocks[a].body.iter().all(|&i| speculatable(&insts[i as usize].op))
        });
        let Some((a, j, a_is_true)) = arm else { continue };
        let jphis = blocks[j].phis.clone();
        let mut sels = Vec::new();
        let mut ok = true;
        for &ph in &jphis {
            let OpDef::Phi(xs) = &insts[ph as usize].op else {
                ok = false;
                break;
            };
            let va = xs.iter().find(|(_, f)| *f == a).map(|(v, _)| *v);
            let vp = xs.iter().find(|(_, f)| *f == p).map(|(v, _)| *v);
            let (Some(va), Some(vp)) = (va, vp) else {
                ok = false;
                break;
            };
            sels.push((ph, va, vp));
        }
        if !ok {
            continue;
        }
        let body = std::mem::take(&mut blocks[a].body);
        blocks[p].body.extend(body);
        let undef = |v: Val| matches!(v, Val::Const(c) if matches!(s.consts.get(c as usize), Some((_, ConstDef::Undef))));
        for (ph, va, vp) in sels {
            let ty = insts[ph as usize].ty;
            // an undefined way takes the other's value (a refinement; DXIL rejects reading undef)
            let v = if va == vp || undef(vp) {
                va
            } else if undef(va) {
                vp
            } else {
                insts.push(InstDef { ty, op: if a_is_true { OpDef::Select(c, va, vp) } else { OpDef::Select(c, vp, va) } });
                let id = insts.len() as u32 - 1;
                blocks[p].body.push(id);
                Val::Inst(id)
            };
            if let OpDef::Phi(xs) = &mut insts[ph as usize].op {
                xs.retain(|(_, f)| *f != a && *f != p);
                xs.push((v, p));
            }
        }
        blocks[p].term = Some(TermDef::Br(j));
        blocks[a].term = Some(TermDef::Ret);
        done += 1;
    }
    if done > 0 {
        let blocks = drop_unreachable(&mut insts, blocks);
        br.replace_code(insts, blocks);
    }
    done
}

/// `select(x is NaN, p, q)` is `q` when `p` and `q` are the same number for a NaN `x`:
/// both are made of `x`, constants and DXIL FMin/FMax (IEEE minNum/maxNum: a NaN operand
/// gives the other), and evaluating them with `x` NaN gives the same non-NaN bits without
/// ever comparing two zeros of different signs (FMin/FMax leave that order to the driver).
/// Today's med3 with two constant bounds is such a select: its NaN path is the bound the
/// clamp itself gives a NaN.
fn nan_select(funcs: &[larp_shader::emit::decomp_bridge::FuncDef], consts: &[(u32, ConstDef)], insts: &[InstDef], c: Val, p: Val, q: Val) -> Option<Val> {
    let Val::Inst(ci) = c else { return None };
    // fcmp uno x, x (8) or fcmp une x, x (14)
    let x = match insts[ci as usize].op {
        OpDef::Cmp(8 | 14, a, b) if a == b => a,
        _ => return None,
    };
    fn eval(funcs: &[larp_shader::emit::decomp_bridge::FuncDef], consts: &[(u32, ConstDef)], insts: &[InstDef], x: Val, v: Val, depth: u32) -> Option<Option<u32>> {
        // Some(None) = NaN, Some(Some(bits)) = a number, None = unknown
        if v == x {
            return Some(None);
        }
        match v {
            Val::Const(k) => match consts.get(k as usize) {
                Some((_, ConstDef::Float(b))) if f32::from_bits(*b).is_subnormal() => None,
                Some((_, ConstDef::Float(b))) => Some(if f32::from_bits(*b).is_nan() { None } else { Some(*b) }),
                _ => None,
            },
            Val::Inst(i) if depth > 0 => {
                let OpDef::Call(f, args) = &insts[i as usize].op else { return None };
                if !funcs.get(*f as usize).is_some_and(|f| f.name == "dx.op.binary.f32") || args.len() != 3 {
                    return None;
                }
                let op = match args[0] {
                    Val::Const(k) => match consts.get(k as usize) {
                        Some((_, ConstDef::Int(o))) => *o,
                        _ => return None,
                    },
                    _ => return None,
                };
                if op != 35 && op != 36 {
                    return None;
                }
                let a = eval(funcs, consts, insts, x, args[1], depth - 1)?;
                let b = eval(funcs, consts, insts, x, args[2], depth - 1)?;
                Some(match (a, b) {
                    (None, None) => None,
                    (None, Some(y)) | (Some(y), None) => Some(y),
                    (Some(y), Some(z)) => {
                        let (fy, fz) = (f32::from_bits(y), f32::from_bits(z));
                        if fy == 0.0 && fz == 0.0 && y != z {
                            return None;
                        }
                        Some(if (op == 35) == (fy >= fz) { y } else { z })
                    }
                })
            }
            _ => None,
        }
    }
    let a = eval(funcs, consts, insts, x, p, 6)?;
    let b = eval(funcs, consts, insts, x, q, 6)?;
    match (a, b) {
        (Some(y), Some(z)) if y == z => Some(q),
        _ => None,
    }
}

/// Whether the body has invariant-slice roots the passes here must leave alone (DESIGN
/// §4.1 and T4's slice check: discards, and then every branch condition). Compute programs
/// and pixel programs without a discard have none here (vertex, mesh and depth-writing
/// programs keep the reference before this runs).
pub fn has_slice_roots(br: &Bridge<'_>) -> bool {
    let s = br.snapshot();
    let Some(f) = s.funcs.iter().position(|f| f.name == "dx.op.discard") else { return false };
    s.blocks.iter().any(|b| b.body.iter().any(|&i| matches!(&s.insts[i as usize].op, OpDef::Call(g, _) if *g as usize == f)))
}
