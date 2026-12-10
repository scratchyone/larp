//! Analyses of a module's `main`, computed on demand and shared by the
//! passes of one [`super::PassManager`] run through an [`AnalysisCache`].
//!
//! Each analysis depends on the control-flow graph alone ([`Cfg`],
//! [`DomTree`], [`PostDomTree`], [`LoopInfo`]) or on the graph and the
//! values ([`DefUse`], [`Uniformity`], [`Liveness`]). A pass reports what
//! it kept ([`Preserved`]); the cache drops exactly the analyses that
//! depend on what the pass changed. Debug builds fingerprint the module
//! whenever an analysis is handed out from the cache, so a pass that
//! reports [`Preserved::Cfg`] and then rewires a branch fails loudly
//! instead of reading a stale tree.
//!
//! The post-dominator tree, loops, uniformity and liveness have no
//! shipped pass reading them yet (the passes the architecture document
//! plans do); the tests cover them.
#![cfg_attr(not(test), allow(dead_code))]

use std::hash::Hasher;
use std::rc::Rc;

use super::super::opt::{Effect, effect};
use super::super::{FxHasher, Module, Op, Term, TypeDef, V, for_each_operand, successors};

/// What a pass left as it was, for [`AnalysisCache::invalidate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Preserved {
    /// Nothing changed.
    All,
    /// The blocks and their edges are as they were (instructions, operands,
    /// branch conditions or declarations may have changed).
    Cfg,
    /// Anything may have changed.
    Nothing,
}

/// The edges of `main`: per block, the blocks that branch to it.
pub(crate) struct Cfg {
    /// Per block, the blocks that branch to it, once per edge (a
    /// conditional branch with both targets the same counts twice), in
    /// increasing order of the branching block. Every block's terminator
    /// counts, reached or not.
    pub preds: Vec<Vec<usize>>,
    /// The blocks reached from the entry.
    pub reached: Vec<bool>,
}

impl Cfg {
    pub(crate) fn compute(m: &Module) -> Self {
        let n = m.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for (b, blk) in m.blocks.iter().enumerate() {
            for &s in successors(blk.term).iter() {
                if s < n {
                    preds[s].push(b);
                }
            }
        }
        Cfg {
            preds,
            reached: m.reached(),
        }
    }

    /// Per block, its incoming edges, the entry counting one more (the
    /// function's own entry edge).
    pub(crate) fn edges_in(&self) -> Vec<u32> {
        let mut count: Vec<u32> = self.preds.iter().map(|p| p.len() as u32).collect();
        if let Some(entry) = count.first_mut() {
            *entry += 1;
        }
        count
    }
}

/// The reached blocks in reverse postorder and their immediate dominators
/// (Cooper, Harvey and Kennedy, "A Simple, Fast Dominance Algorithm").
pub(crate) struct DomTree {
    /// The blocks reached from the entry, each after the blocks that
    /// dominate it (reverse postorder).
    pub order: Vec<usize>,
    /// Each block's children in the dominator tree.
    pub children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    pub preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`usize::MAX` for unreachable blocks).
    pub idom: Vec<usize>,
}

impl DomTree {
    pub(crate) fn compute(m: &Module) -> Self {
        let n = m.blocks.len();
        let succs = |b: usize| successors(m.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        DomTree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Whether every path from the entry to `b` passes `a` (both reached).
    pub(crate) fn dominates(&self, a: usize, b: usize) -> bool {
        let idom = &self.idom;
        if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
            return false;
        }
        let mut cur = b;
        loop {
            if cur == a {
                return true;
            }
            if cur == 0 {
                return false;
            }
            cur = idom[cur];
        }
    }
}

/// Immediate post-dominators: over the reversed graph from a virtual exit
/// that every returning block branches to.
pub(crate) struct PostDomTree {
    /// Immediate post-dominator per block: [`PostDomTree::EXIT`] for a
    /// block whose only post-dominator is the exit, `usize::MAX` for a block
    /// that is not reached or from which no return is reached (an endless
    /// loop).
    pub ipdom: Vec<usize>,
}

impl PostDomTree {
    /// The virtual exit node.
    pub(crate) const EXIT: usize = usize::MAX - 1;

    pub(crate) fn compute(m: &Module, cfg: &Cfg) -> Self {
        let n = m.blocks.len();
        let exit = n;
        // Reversed edges: node -> its predecessors (the exit's are the returns).
        let rsuccs = |x: usize| -> Vec<usize> {
            if x == exit {
                (0..n)
                    .filter(|&b| cfg.reached[b] && matches!(m.blocks[b].term, Some(Term::Ret)))
                    .collect()
            } else {
                cfg.preds[x]
                    .iter()
                    .copied()
                    .filter(|&p| cfg.reached[p])
                    .collect()
            }
        };
        let rpreds = |x: usize| -> Vec<usize> {
            let mut s: Vec<usize> = successors(m.blocks[x].term).to_vec();
            if matches!(m.blocks[x].term, Some(Term::Ret)) {
                s.push(exit);
            }
            s
        };
        let mut seen = vec![false; n + 1];
        let mut post = Vec::new();
        let mut stack = vec![(exit, rsuccs(exit), 0usize)];
        seen[exit] = true;
        while let Some(top) = stack.last_mut() {
            let k = top.2;
            top.2 += 1;
            match top.1.get(k).copied() {
                Some(s) if !seen[s] => {
                    seen[s] = true;
                    let next = rsuccs(s);
                    stack.push((s, next, 0));
                }
                Some(_) => {}
                None => {
                    post.push(top.0);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut number = vec![usize::MAX; n + 1];
        for (k, &b) in post.iter().enumerate() {
            number[b] = k;
        }
        let mut ipdom = vec![usize::MAX; n + 1];
        ipdom[exit] = exit;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &post[1..] {
                let mut new = usize::MAX;
                for p in rpreds(b) {
                    if p > n || ipdom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = ipdom[x];
                        }
                        while number[y] > number[x] {
                            y = ipdom[y];
                        }
                    }
                    new = x;
                }
                if ipdom[b] != new {
                    ipdom[b] = new;
                    changed = true;
                }
            }
        }
        ipdom.truncate(n);
        for d in &mut ipdom {
            if *d == exit {
                *d = Self::EXIT;
            }
        }
        PostDomTree { ipdom }
    }

    /// Whether every path from `b` to a return passes `a`.
    pub(crate) fn post_dominates(&self, a: usize, b: usize) -> bool {
        let mut cur = b;
        loop {
            if cur == a {
                return true;
            }
            match self.ipdom.get(cur) {
                Some(&next) if next != usize::MAX && next != Self::EXIT => cur = next,
                _ => return false,
            }
        }
    }
}

/// A natural loop: a header and the blocks of every back edge to it.
#[derive(Debug, Clone)]
pub(crate) struct Loop {
    pub header: usize,
    /// The blocks of the loop, header first, then in increasing order.
    pub blocks: Vec<usize>,
    /// The blocks in the loop that branch back to the header.
    pub latches: Vec<usize>,
    /// The edges that leave the loop: (block in the loop, block outside).
    pub exits: Vec<(usize, usize)>,
    /// The innermost loop containing this one.
    pub parent: Option<usize>,
    /// 1 for an outermost loop.
    pub depth: u32,
}

/// The natural loops of `main` (back edges are edges to a dominator).
pub(crate) struct LoopInfo {
    pub loops: Vec<Loop>,
    /// Per block: the innermost loop containing it.
    pub innermost: Vec<Option<usize>>,
}

impl LoopInfo {
    pub(crate) fn compute(m: &Module, cfg: &Cfg, dom: &DomTree) -> Self {
        let n = m.blocks.len();
        let mut loops: Vec<Loop> = Vec::new();
        for &h in &dom.order {
            let mut latches: Vec<usize> = cfg.preds[h]
                .iter()
                .copied()
                .filter(|&u| cfg.reached[u] && dom.dominates(h, u))
                .collect();
            latches.dedup();
            if latches.is_empty() {
                continue;
            }
            let mut inside = vec![false; n];
            inside[h] = true;
            let mut work: Vec<usize> = latches.clone();
            for &l in &latches {
                inside[l] = true;
            }
            while let Some(b) = work.pop() {
                if b == h {
                    continue;
                }
                for &p in &cfg.preds[b] {
                    if cfg.reached[p] && !inside[p] {
                        inside[p] = true;
                        work.push(p);
                    }
                }
            }
            let mut blocks = vec![h];
            blocks.extend((0..n).filter(|&b| inside[b] && b != h));
            let mut exits = Vec::new();
            for &b in &blocks {
                for &s in successors(m.blocks[b].term).iter() {
                    if !inside[s] {
                        exits.push((b, s));
                    }
                }
            }
            loops.push(Loop {
                header: h,
                blocks,
                latches,
                exits,
                parent: None,
                depth: 1,
            });
        }
        // Headers in reverse postorder: an enclosing loop comes first, and a
        // loop's parent is the last earlier loop that holds its header.
        let mut innermost = vec![None; n];
        for k in 0..loops.len() {
            let h = loops[k].header;
            let parent = (0..k)
                .rev()
                .find(|&p| loops[p].blocks.binary_search(&h).is_ok() || loops[p].header == h);
            loops[k].parent = parent;
            loops[k].depth = parent.map_or(1, |p| loops[p].depth + 1);
            for &b in &loops[k].blocks {
                innermost[b] = Some(k);
            }
        }
        LoopInfo { loops, innermost }
    }

    /// How many loops hold `b`.
    pub(crate) fn depth(&self, b: usize) -> u32 {
        self.innermost[b].map_or(0, |l| self.loops[l].depth)
    }
}

/// Who reads each instruction's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum User {
    Inst(u32),
    /// The condition of this block's branch.
    Branch(usize),
}

/// Def-use chains (and with them use-def: an instruction's operands are
/// its use-def chain) over every block's phis, bodies and branch
/// conditions, reached or not.
pub(crate) struct DefUse {
    first: Vec<u32>,
    users: Vec<User>,
    /// Per instruction, the block it is in (`usize::MAX`: in none).
    pub block: Vec<usize>,
}

impl DefUse {
    pub(crate) fn compute(m: &Module) -> Self {
        let n = m.insts.len();
        let mut count = vec![0u32; n + 1];
        let mut block = vec![usize::MAX; n];
        for (b, blk) in m.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                block[i as usize] = b;
                for_each_operand(&m.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        count[u as usize + 1] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                count[c as usize + 1] += 1;
            }
        }
        for k in 1..=n {
            count[k] += count[k - 1];
        }
        let mut fill = count.clone();
        let mut users = vec![User::Branch(0); count[n] as usize];
        for (b, blk) in m.blocks.iter().enumerate() {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&m.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        users[fill[u as usize] as usize] = User::Inst(i);
                        fill[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                users[fill[c as usize] as usize] = User::Branch(b);
                fill[c as usize] += 1;
            }
        }
        DefUse {
            first: count,
            users,
            block,
        }
    }

    /// Every read of `i`'s value, once per operand that names it.
    pub(crate) fn users(&self, i: u32) -> &[User] {
        let i = i as usize;
        &self.users[self.first[i] as usize..self.first[i + 1] as usize]
    }

    /// How many operands (and branch conditions) name `i`.
    pub(crate) fn use_count(&self, i: u32) -> u32 {
        let i = i as usize;
        self.first[i + 1] - self.first[i]
    }
}

/// `dx.op` functions whose result differs between the lanes of a wave
/// whatever their arguments.
const LANE_VARYING: &[&str] = &[
    "threadId",
    "threadIdInGroup",
    "flattenedThreadIdInGroup",
    "loadInput",
    "attributeAtVertex",
    "evalCentroid",
    "evalSampleIndex",
    "evalSnapped",
    "sampleIndex",
    "coverage",
    "innerCoverage",
    "primitiveID",
    "viewID",
    "isHelperLane",
    "waveGetLaneIndex",
    "waveIsFirstLane",
    "wavePrefix",
    "waveMultiPrefix",
    "waveMatch",
    "quad",
    "dispatchRaysIndex",
    "rayQuery_",
    "storePatchConstant",
    "loadOutputControlPoint",
    "loadPatchConstant",
    "domainLocation",
    "outputControlPointID",
    "gsInstanceID",
    "vertexID",
    "instanceID",
];

/// Wave operations whose result every active lane shares.
const WAVE_UNIFORM: &[&str] = &[
    "waveReadLaneFirst",
    "waveActive",
    "waveAllTrue",
    "waveAnyTrue",
    "waveGetLaneCount",
];

/// Which values are the same in every lane of a wave that computes them
/// (and at every use: a value that leaves a loop lanes leave on different
/// rounds is not). Optimistic fixpoint over the transfer rules below; a
/// lane-varying source ([`LANE_VARYING`], atomics, phis at blocks a
/// divergent branch reaches) seeds divergence.
pub(crate) struct Uniformity {
    pub divergent: Vec<bool>,
    /// Per block: its branch condition is divergent.
    pub divergent_branch: Vec<bool>,
}

impl Uniformity {
    pub(crate) fn compute(m: &Module, dom: &DomTree, loops: &LoopInfo) -> Self {
        let n_insts = m.insts.len();
        let n = m.blocks.len();
        let effects: Vec<Effect> = m.funcs.iter().map(effect).collect();
        let short = |f: u32| {
            let name = m.funcs[f as usize].name.as_str();
            name.strip_prefix("dx.op.").unwrap_or(name)
        };
        let varying: Vec<bool> = (0..m.funcs.len() as u32)
            .map(|f| LANE_VARYING.iter().any(|p| short(f).starts_with(p)))
            .collect();
        let wave_uniform: Vec<bool> = (0..m.funcs.len() as u32)
            .map(|f| WAVE_UNIFORM.iter().any(|p| short(f).starts_with(p)))
            .collect();
        let read_lane_at: Vec<bool> = (0..m.funcs.len() as u32)
            .map(|f| short(f).starts_with("waveReadLaneAt"))
            .collect();
        let mut div = vec![false; n_insts];
        let mut div_branch = vec![false; n];
        let is_div = |div: &[bool], v: V| matches!(v, V::Inst(i) if div[i as usize]);
        loop {
            let mut changed = false;
            // Blocks a divergent branch reaches: lanes may arrive by different edges.
            let mut joined = vec![false; n];
            let mut work: Vec<usize> = Vec::new();
            for &b in &dom.order {
                if div_branch[b] {
                    for &s in successors(m.blocks[b].term).iter() {
                        if !joined[s] {
                            joined[s] = true;
                            work.push(s);
                        }
                    }
                }
            }
            while let Some(b) = work.pop() {
                for &s in successors(m.blocks[b].term).iter() {
                    if !joined[s] {
                        joined[s] = true;
                        work.push(s);
                    }
                }
            }
            for &b in &dom.order {
                let blk = &m.blocks[b];
                for &i in blk.phis.iter().chain(&blk.body) {
                    if div[i as usize] {
                        continue;
                    }
                    let op = &m.insts[i as usize].op;
                    let any_div = || {
                        let mut d = false;
                        for_each_operand(op, |v| d |= is_div(&div, v));
                        d
                    };
                    let d = match op {
                        Op::Phi(_) => joined[b] || any_div(),
                        Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Store(..) => false,
                        Op::Call(f, args) => {
                            let f = *f;
                            if varying[f as usize] {
                                true
                            } else if wave_uniform[f as usize] {
                                false
                            } else if read_lane_at[f as usize] {
                                args.get(2).is_some_and(|&l| is_div(&div, l))
                            } else {
                                match effects[f as usize] {
                                    Effect::Writes | Effect::Lanes => true,
                                    Effect::Pure | Effect::Reads => any_div(),
                                }
                            }
                        }
                        _ => any_div(),
                    };
                    if d {
                        div[i as usize] = true;
                        changed = true;
                    }
                }
                if let Some(Term::CondBr(c, ..)) = blk.term
                    && !div_branch[b]
                    && is_div(&div, c)
                {
                    div_branch[b] = true;
                    changed = true;
                }
            }
            // Temporal divergence: lanes leave a loop with a divergent exit
            // on different rounds, so a value made in it differs after it.
            for l in &loops.loops {
                if !l.exits.iter().any(|&(b, _)| div_branch[b]) {
                    continue;
                }
                for &b in &l.blocks {
                    for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                        if !div[i as usize] && !m.is_void(m.insts[i as usize].ty) {
                            div[i as usize] = true;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        Uniformity {
            divergent: div,
            divergent_branch: div_branch,
        }
    }

    pub(crate) fn is_uniform(&self, v: V) -> bool {
        match v {
            V::Inst(i) => !self.divergent[i as usize],
            _ => true,
        }
    }
}

/// A set of dense indices.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct BitSet(Vec<u64>);

impl BitSet {
    fn new(n: usize) -> Self {
        BitSet(vec![0; n.div_ceil(64)])
    }
    fn insert(&mut self, i: usize) -> bool {
        let (w, b) = (i / 64, 1u64 << (i % 64));
        let was = self.0[w] & b != 0;
        self.0[w] |= b;
        !was
    }
    fn remove(&mut self, i: usize) -> bool {
        let (w, b) = (i / 64, 1u64 << (i % 64));
        let was = self.0[w] & b != 0;
        self.0[w] &= !b;
        was
    }
    pub(crate) fn contains(&self, i: usize) -> bool {
        self.0[i / 64] & (1 << (i % 64)) != 0
    }
    fn union_with(&mut self, other: &BitSet) -> bool {
        let mut changed = false;
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            let n = *a | *b;
            changed |= n != *a;
            *a = n;
        }
        changed
    }
    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(w, &bits)| {
            let mut bits = bits;
            std::iter::from_fn(move || {
                (bits != 0).then(|| {
                    let t = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    w * 64 + t
                })
            })
        })
    }
}

/// Exact SSA liveness over the reached blocks (a phi's operand is live at
/// the end of the block it comes from, not at the phi's block), and the
/// register pressure it gives: how many values, and how many 32-bit
/// registers of them, are live at once.
pub(crate) struct Liveness {
    /// Dense index of each instruction's value (`u32::MAX`: not a value).
    pub index: Vec<u32>,
    pub live_in: Vec<BitSet>,
    pub live_out: Vec<BitSet>,
    /// Per block, the most values live at once in it.
    pub block_values: Vec<u32>,
    /// Per block, the most 32-bit registers live at once in it.
    pub block_dwords: Vec<u32>,
    pub max_values: u32,
    pub max_dwords: u32,
}

impl Liveness {
    pub(crate) fn compute(m: &Module, cfg: &Cfg, dom: &DomTree) -> Self {
        let n = m.blocks.len();
        let mut index = vec![u32::MAX; m.insts.len()];
        let mut dwords = Vec::new();
        for &b in &dom.order {
            for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                let ty = m.insts[i as usize].ty;
                if !m.is_void(ty) {
                    index[i as usize] = dwords.len() as u32;
                    dwords.push(m.dwords(ty));
                }
            }
        }
        let nv = dwords.len();
        let idx = |v: V| match v {
            V::Inst(i) if index[i as usize] != u32::MAX => Some(index[i as usize] as usize),
            _ => None,
        };
        // Per block: values read before any definition in it (phis apart),
        // values defined in it, and per successor edge the phi operands.
        let mut uses = vec![BitSet::new(nv); n];
        let mut defs = vec![BitSet::new(nv); n];
        let mut phi_out = vec![BitSet::new(nv); n];
        for &b in &dom.order {
            let blk = &m.blocks[b];
            for &i in &blk.phis {
                if let Some(d) = idx(V::Inst(i)) {
                    defs[b].insert(d);
                }
                if let Op::Phi(inc) = &m.insts[i as usize].op {
                    for &(v, from) in inc {
                        if from < n
                            && cfg.reached[from]
                            && let Some(u) = idx(v)
                        {
                            phi_out[from].insert(u);
                        }
                    }
                }
            }
            for &i in &blk.body {
                for_each_operand(&m.insts[i as usize].op, |v| {
                    if let Some(u) = idx(v)
                        && !defs[b].contains(u)
                    {
                        uses[b].insert(u);
                    }
                });
                if let Some(d) = idx(V::Inst(i)) {
                    defs[b].insert(d);
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term
                && let Some(u) = idx(c)
                && !defs[b].contains(u)
            {
                uses[b].insert(u);
            }
        }
        let mut live_in = vec![BitSet::new(nv); n];
        let mut live_out = vec![BitSet::new(nv); n];
        let mut changed = true;
        while changed {
            changed = false;
            for &b in dom.order.iter().rev() {
                let mut out = phi_out[b].clone();
                for &s in successors(m.blocks[b].term).iter() {
                    let mut from_s = live_in[s].clone();
                    for &p in &m.blocks[s].phis {
                        if let Some(d) = idx(V::Inst(p)) {
                            from_s.remove(d);
                        }
                    }
                    out.union_with(&from_s);
                }
                let mut inn = out.clone();
                for d in defs[b].iter() {
                    inn.remove(d);
                }
                inn.union_with(&uses[b]);
                for &p in &m.blocks[b].phis {
                    if let Some(d) = idx(V::Inst(p)) {
                        inn.insert(d);
                    }
                }
                if out != live_out[b] {
                    live_out[b] = out;
                    changed = true;
                }
                if inn != live_in[b] {
                    live_in[b] = inn;
                    changed = true;
                }
            }
        }
        let mut block_values = vec![0u32; n];
        let mut block_dwords = vec![0u32; n];
        for &b in &dom.order {
            let blk = &m.blocks[b];
            let mut live = live_out[b].clone();
            if let Some(Term::CondBr(c, ..)) = blk.term
                && let Some(u) = idx(c)
            {
                live.insert(u);
            }
            let weigh = |s: &BitSet| {
                s.iter()
                    .fold((0u32, 0u32), |(v, d), x| (v + 1, d + dwords[x]))
            };
            let (mut most_v, mut most_d) = weigh(&live);
            let (mut cur_v, mut cur_d) = (most_v, most_d);
            for &i in blk.body.iter().rev() {
                if let Some(d) = idx(V::Inst(i))
                    && live.remove(d)
                {
                    cur_v -= 1;
                    cur_d -= dwords[d];
                }
                for_each_operand(&m.insts[i as usize].op, |v| {
                    if let Some(u) = idx(v)
                        && live.insert(u)
                    {
                        cur_v += 1;
                        cur_d += dwords[u];
                    }
                });
                most_v = most_v.max(cur_v);
                most_d = most_d.max(cur_d);
            }
            let (v, d) = weigh(&live_in[b]);
            block_values[b] = most_v.max(v);
            block_dwords[b] = most_d.max(d);
        }
        Liveness {
            max_values: block_values.iter().copied().max().unwrap_or(0),
            max_dwords: block_dwords.iter().copied().max().unwrap_or(0),
            index,
            live_in,
            live_out,
            block_values,
            block_dwords,
        }
    }

    /// Whether `v` is live on entry to block `b`.
    pub(crate) fn live_in_at(&self, b: usize, v: V) -> bool {
        match v {
            V::Inst(i) if self.index[i as usize] != u32::MAX => {
                self.live_in[b].contains(self.index[i as usize] as usize)
            }
            _ => false,
        }
    }
}

impl Module {
    /// 32-bit registers a value of `ty` takes (a pointer, a handle or a
    /// bit: one).
    pub(crate) fn dwords(&self, ty: super::super::Ty) -> u32 {
        match &self.types[ty.0 as usize] {
            TypeDef::Void | TypeDef::Func(..) => 0,
            TypeDef::Int(b) => b.div_ceil(32).max(1),
            TypeDef::Half | TypeDef::Float | TypeDef::Ptr(..) => 1,
            TypeDef::Double => 2,
            TypeDef::Struct(_, fields) => fields.iter().map(|&f| self.dwords(f)).sum(),
            TypeDef::Array(k, of) => k * self.dwords(*of),
        }
    }
}

/// A hash of every block's edges.
fn cfg_fingerprint(m: &Module) -> u64 {
    let mut h = FxHasher::default();
    h.add(m.blocks.len() as u64);
    for blk in &m.blocks {
        match blk.term {
            None => h.add(0),
            Some(Term::Ret) => h.add(1),
            Some(Term::Br(t)) => {
                h.add(2);
                h.add(t as u64);
            }
            Some(Term::CondBr(_, t, f)) => {
                h.add(3);
                h.add(t as u64);
                h.add(f as u64);
            }
        }
    }
    h.finish()
}

/// A hash of the edges, of where every instruction is, of what each reads
/// and of the functions called.
fn values_fingerprint(m: &Module) -> u64 {
    let mut h = FxHasher::default();
    h.add(cfg_fingerprint(m));
    h.add(m.insts.len() as u64);
    h.add(m.funcs.len() as u64);
    for blk in &m.blocks {
        h.add(blk.phis.len() as u64);
        for &i in blk.phis.iter().chain(&blk.body) {
            h.add(u64::from(i));
            let op = &m.insts[i as usize].op;
            if let Op::Call(f, _) = op {
                h.add(u64::from(*f));
            }
            for_each_operand(op, |v| {
                std::hash::Hash::hash(&v, &mut h);
            });
            if let Op::Phi(inc) = op {
                inc.iter().for_each(|&(_, b)| h.add(b as u64));
            }
        }
        if let Some(Term::CondBr(c, ..)) = blk.term {
            std::hash::Hash::hash(&c, &mut h);
        }
    }
    h.finish()
}

/// Which analysis, for [`AnalysisCache::stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Cfg = 0,
    Dom,
    PostDom,
    Loops,
    DefUse,
    Uniformity,
    Liveness,
}

/// How often each analysis was computed and served from the cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub computed: [u32; 7],
    pub hits: [u32; 7],
}

/// The analyses of one module, each computed the first time a pass asks
/// for it and kept until a pass changes what it depends on.
#[derive(Default)]
pub(crate) struct AnalysisCache {
    cfg: Option<Rc<Cfg>>,
    dom: Option<Rc<DomTree>>,
    postdom: Option<Rc<PostDomTree>>,
    loops: Option<Rc<LoopInfo>>,
    def_use: Option<Rc<DefUse>>,
    uniformity: Option<Rc<Uniformity>>,
    liveness: Option<Rc<Liveness>>,
    /// Debug builds: the module's fingerprints when the kept analyses were
    /// made.
    cfg_print: Option<u64>,
    values_print: Option<u64>,
    pub stats: Stats,
}

macro_rules! cached {
    ($self:ident, $m:ident, $field:ident, $kind:expr, $values:expr, $make:expr) => {{
        $self.check($m, $values);
        if let Some(a) = &$self.$field {
            $self.stats.hits[$kind as usize] += 1;
            return Rc::clone(a);
        }
        $self.stats.computed[$kind as usize] += 1;
        let a = Rc::new($make);
        $self.$field = Some(Rc::clone(&a));
        $self.stamp($m, $values);
        a
    }};
}

impl AnalysisCache {
    pub(crate) fn cfg(&mut self, m: &Module) -> Rc<Cfg> {
        cached!(self, m, cfg, Kind::Cfg, false, Cfg::compute(m))
    }

    pub(crate) fn dom_tree(&mut self, m: &Module) -> Rc<DomTree> {
        cached!(self, m, dom, Kind::Dom, false, DomTree::compute(m))
    }

    pub(crate) fn post_dom_tree(&mut self, m: &Module) -> Rc<PostDomTree> {
        let cfg = self.cfg(m);
        cached!(
            self,
            m,
            postdom,
            Kind::PostDom,
            false,
            PostDomTree::compute(m, &cfg)
        )
    }

    pub(crate) fn loops(&mut self, m: &Module) -> Rc<LoopInfo> {
        let cfg = self.cfg(m);
        let dom = self.dom_tree(m);
        cached!(
            self,
            m,
            loops,
            Kind::Loops,
            false,
            LoopInfo::compute(m, &cfg, &dom)
        )
    }

    pub(crate) fn def_use(&mut self, m: &Module) -> Rc<DefUse> {
        cached!(self, m, def_use, Kind::DefUse, true, DefUse::compute(m))
    }

    pub(crate) fn uniformity(&mut self, m: &Module) -> Rc<Uniformity> {
        let dom = self.dom_tree(m);
        let loops = self.loops(m);
        cached!(
            self,
            m,
            uniformity,
            Kind::Uniformity,
            true,
            Uniformity::compute(m, &dom, &loops)
        )
    }

    pub(crate) fn liveness(&mut self, m: &Module) -> Rc<Liveness> {
        let cfg = self.cfg(m);
        let dom = self.dom_tree(m);
        cached!(
            self,
            m,
            liveness,
            Kind::Liveness,
            true,
            Liveness::compute(m, &cfg, &dom)
        )
    }

    /// Drops what a pass that kept `kept` may have changed.
    pub(crate) fn invalidate(&mut self, kept: Preserved) {
        match kept {
            Preserved::All => {}
            Preserved::Cfg => {
                self.def_use = None;
                self.uniformity = None;
                self.liveness = None;
                self.values_print = None;
            }
            Preserved::Nothing => {
                *self = AnalysisCache {
                    stats: self.stats,
                    ..AnalysisCache::default()
                }
            }
        }
    }

    /// Debug builds: the kept analyses were made of this module as it is.
    fn check(&self, m: &Module, values: bool) {
        if !cfg!(debug_assertions) {
            return;
        }
        if let Some(p) = self.cfg_print {
            assert_eq!(
                p,
                cfg_fingerprint(m),
                "a pass changed the blocks' edges and reported it kept them"
            );
        }
        if values && let Some(p) = self.values_print {
            assert_eq!(
                p,
                values_fingerprint(m),
                "a pass changed the instructions and reported it kept them"
            );
        }
    }

    fn stamp(&mut self, m: &Module, values: bool) {
        if !cfg!(debug_assertions) {
            return;
        }
        self.cfg_print.get_or_insert_with(|| cfg_fingerprint(m));
        if values {
            self.values_print
                .get_or_insert_with(|| values_fingerprint(m));
        }
    }
}
