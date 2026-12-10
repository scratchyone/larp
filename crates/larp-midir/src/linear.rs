//! The tree back into blocks, and its variables back into SSA values.
//!
//! [`linearize`] gives each region its blocks (an `If` a then, an else and
//! a merge block; a `Loop` a header and an exit; `continue` goes to the
//! header). [`Ssa`] then reads every variable (and every value whose
//! definition no longer dominates a use) the way Braun et al. (2013) build
//! SSA: a block's value is its own last write, or the value its one
//! predecessor ends with, or a phi of its predecessors' values; trivial phis
//! (one value besides themselves and `undef`, where that value dominates)
//! are removed.

use std::collections::HashMap;

use crate::bridge::ConstDef;
use crate::ir::{Arg, Func, Node, Op, Ty};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LTerm {
    Br(usize),
    CondBr(Arg, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
pub struct LBlock {
    pub insts: Vec<u32>,
    pub term: Option<LTerm>,
}

/// Where a structured construct starts and ends (for SPIR-V's merge
/// declarations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Construct {
    Selection { header: usize, merge: usize },
    Loop { header: usize, merge: usize, cont: usize },
}

#[derive(Debug, Clone, Default)]
pub struct LCfg {
    pub blocks: Vec<LBlock>,
    pub constructs: Vec<Construct>,
}

impl LCfg {
    fn new_block(&mut self) -> usize {
        self.blocks.push(LBlock::default());
        self.blocks.len() - 1
    }

    pub fn succ(&self, b: usize) -> Vec<usize> {
        match self.blocks[b].term {
            Some(LTerm::Br(x)) => vec![x],
            Some(LTerm::CondBr(_, x, y)) => vec![x, y],
            _ => vec![],
        }
    }
}

/// `separate_continue`: a `continue` goes to a block of its own that goes
/// to the header (SPIR-V's continue construct); otherwise to the header.
///
/// `goto`: a write of `true` to a join's flag is a branch to the join, the
/// `if (flag)` around the join is where it starts, and nothing else of the
/// flag is left (for DXIL, which needs no structure).
pub fn linearize(f: &Func, separate_continue: bool, goto: bool) -> LCfg {
    let mut c = LCfg::default();
    let entry = c.new_block();
    let mut sites = HashMap::new();
    fn last_sites(f: &Func, n: &[Node], out: &mut HashMap<u32, usize>) {
        for x in n {
            match x {
                Node::If { cond, then, els } => {
                    if let Arg::I(i) = cond
                        && let Op::VarGet(v) = f.insts[*i as usize].op
                        && f.flag_vars.contains(&v)
                        && nothing(els)
                    {
                        out.insert(v, x as *const Node as usize);
                    }
                    last_sites(f, then, out);
                    last_sites(f, els, out);
                }
                Node::Loop { body } => last_sites(f, body, out),
                _ => {}
            }
        }
    }
    last_sites(f, &f.body, &mut sites);
    let g = Goto {
        f,
        on: goto,
        labels: std::cell::RefCell::new(HashMap::new()),
        sites,
    };
    let end = emit_nodes(&mut c, &f.body, entry, None, None, separate_continue, &g);
    if let Some(e) = end {
        c.blocks[e].term = Some(LTerm::Ret);
    }
    c
}

/// No code at all (empty code nodes only).
fn nothing(n: &[Node]) -> bool {
    n.iter().all(|x| matches!(x, Node::Code(c) if c.is_empty()))
}

struct Goto<'a> {
    f: &'a Func,
    on: bool,
    labels: std::cell::RefCell<HashMap<u32, usize>>,
    /// The last `if (flag)` of each flag: where a branch to it goes. The
    /// others only pass the flag on (out of a loop) and are left out.
    sites: HashMap<u32, usize>,
}

impl Goto<'_> {
    fn label(&self, c: &mut LCfg, var: u32) -> usize {
        *self.labels.borrow_mut().entry(var).or_insert_with(|| c.new_block())
    }
    /// The flag a value reads, if it is a join's.
    fn flag_of(&self, a: Arg) -> Option<u32> {
        match a {
            Arg::I(i) => match self.f.insts[i as usize].op {
                Op::VarGet(v) if self.on && self.f.flag_vars.contains(&v) => Some(v),
                _ => None,
            },
            _ => None,
        }
    }
}

fn emit_nodes(c: &mut LCfg, nodes: &[Node], mut cur: usize, brk: Option<usize>, cont: Option<usize>, sep: bool, g: &Goto<'_>) -> Option<usize> {
    for n in nodes {
        match n {
            Node::Code(i) if g.on => {
                for &x in i {
                    match g.f.insts[x as usize].op {
                        Op::VarSet(v, k) if g.f.flag_vars.contains(&v) => {
                            // a flag nothing tests (an exit that is the code after the loop)
                            if g.f.const_int(k) == Some(0) || !g.sites.contains_key(&v) {
                                continue;
                            }
                            let l = g.label(c, v);
                            c.blocks[cur].term = Some(LTerm::Br(l));
                            return None;
                        }
                        Op::VarGet(v) if g.f.flag_vars.contains(&v) => {}
                        _ => c.blocks[cur].insts.push(x),
                    }
                }
            }
            Node::Code(i) => c.blocks[cur].insts.extend(i),
            Node::If { cond, then, els } if nothing(els) && g.flag_of(*cond).is_some() => {
                let v = g.flag_of(*cond).expect("flag");
                if g.sites.get(&v) != Some(&(n as *const Node as usize)) {
                    continue;
                }
                let l = g.label(c, v);
                let after = c.new_block();
                c.blocks[cur].term = Some(LTerm::Br(after));
                if let Some(t) = emit_nodes(c, then, l, brk, cont, sep, g) {
                    c.blocks[t].term = Some(LTerm::Br(after));
                }
                cur = after;
            }
            Node::If { cond, then, els } => {
                let tb = c.new_block();
                let merge = c.new_block();
                let eb = if els.is_empty() { merge } else { c.new_block() };
                c.blocks[cur].term = Some(LTerm::CondBr(*cond, tb, eb));
                c.constructs.push(Construct::Selection { header: cur, merge });
                if let Some(t) = emit_nodes(c, then, tb, brk, cont, sep, g) {
                    c.blocks[t].term = Some(LTerm::Br(merge));
                }
                if !els.is_empty()
                    && let Some(e) = emit_nodes(c, els, eb, brk, cont, sep, g)
                {
                    c.blocks[e].term = Some(LTerm::Br(merge));
                }
                cur = merge;
            }
            Node::Loop { body } => {
                let header = c.new_block();
                let exit = c.new_block();
                let cb = if sep { c.new_block() } else { header };
                c.blocks[cur].term = Some(LTerm::Br(header));
                let first = if sep { c.new_block() } else { header };
                if sep {
                    c.blocks[header].term = Some(LTerm::Br(first));
                    c.blocks[cb].term = Some(LTerm::Br(header));
                }
                c.constructs.push(Construct::Loop { header, merge: exit, cont: cb });
                if let Some(t) = emit_nodes(c, body, first, Some(exit), Some(cb), sep, g) {
                    c.blocks[t].term = Some(LTerm::Br(cb));
                }
                cur = exit;
            }
            Node::Break => {
                c.blocks[cur].term = Some(LTerm::Br(brk.expect("break in a loop")));
                return None;
            }
            Node::Continue => {
                c.blocks[cur].term = Some(LTerm::Br(cont.expect("continue in a loop")));
                return None;
            }
            Node::Return => {
                c.blocks[cur].term = Some(LTerm::Ret);
                return None;
            }
        }
    }
    Some(cur)
}

/// Blocks the entry reaches, in reverse post-order, renumbered so (block 0
/// the entry). Blocks without an end (after a jump) are dropped.
pub fn renumber(c: &LCfg) -> LCfg {
    let n = c.blocks.len();
    let mut order = Vec::new();
    let mut seen = vec![false; n];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(&mut (b, ref mut k)) = stack.last_mut() {
        let s = c.succ(b);
        if *k < s.len() {
            let x = s[*k];
            *k += 1;
            if !seen[x] {
                seen[x] = true;
                stack.push((x, 0));
            }
        } else {
            order.push(b);
            stack.pop();
        }
    }
    order.reverse();
    let mut new = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        new[b] = i;
    }
    let map = |t: LTerm| match t {
        LTerm::Br(x) => LTerm::Br(new[x]),
        LTerm::CondBr(a, x, y) => LTerm::CondBr(a, new[x], new[y]),
        LTerm::Ret => LTerm::Ret,
    };
    LCfg {
        blocks: order
            .iter()
            .map(|&b| LBlock {
                insts: c.blocks[b].insts.clone(),
                term: Some(map(c.blocks[b].term.expect("reached block ends"))),
            })
            .collect(),
        constructs: c
            .constructs
            .iter()
            .filter_map(|k| match *k {
                Construct::Selection { header, merge } if new[header] != usize::MAX => Some(Construct::Selection {
                    header: new[header],
                    merge: new[merge],
                }),
                Construct::Loop { header, merge, cont } if new[header] != usize::MAX => Some(Construct::Loop {
                    header: new[header],
                    merge: new[merge],
                    cont: new[cont],
                }),
                _ => None,
            })
            .collect(),
    }
}

/// Empty blocks that only jump are skipped, and a block that is its
/// successor's only predecessor takes its successor in (before SSA: no
/// phis yet). The constructs are dropped (DXIL has none).
pub fn simplify(c: &mut LCfg) {
    c.constructs.clear();
    loop {
        let mut changed = false;
        let n = c.blocks.len();
        // skip empty forwarding blocks
        let mut fwd: Vec<usize> = (0..n).collect();
        for (b, f) in fwd.iter_mut().enumerate() {
            if b != 0 && c.blocks[b].insts.is_empty() && let Some(LTerm::Br(t)) = c.blocks[b].term && t != b {
                *f = t;
            }
        }
        let resolve = |mut x: usize| {
            let mut k = 0;
            while fwd[x] != x && k < n {
                x = fwd[x];
                k += 1;
            }
            x
        };
        for b in 0..n {
            let t = c.blocks[b].term;
            let nt = match t {
                Some(LTerm::Br(x)) => Some(LTerm::Br(resolve(x))),
                Some(LTerm::CondBr(a, x, y)) => {
                    let (x, y) = (resolve(x), resolve(y));
                    Some(if x == y { LTerm::Br(x) } else { LTerm::CondBr(a, x, y) })
                }
                o => o,
            };
            if nt != t {
                c.blocks[b].term = nt;
                changed = true;
            }
        }
        let r = renumber(c);
        if r.blocks.len() != c.blocks.len() {
            changed = true;
        }
        *c = r;
        // merge single-predecessor successors
        let n = c.blocks.len();
        let mut preds = vec![0usize; n];
        for b in 0..n {
            for s in c.succ(b) {
                preds[s] += 1;
            }
        }
        for b in 0..n {
            if let Some(LTerm::Br(t)) = c.blocks[b].term
                && t != b
                && t != 0
                && preds[t] == 1
                && c.blocks[t].term.is_some()
            {
                let moved = std::mem::take(&mut c.blocks[t].insts);
                c.blocks[b].insts.extend(moved);
                c.blocks[b].term = c.blocks[t].term.take();
                // `t` is now unreachable; keep it ending so renumber drops it
                c.blocks[t].term = Some(LTerm::Ret);
                preds[t] = usize::MAX / 2;
                changed = true;
                break;
            }
        }
        *c = renumber(c);
        if !changed {
            break;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Var(u32),
    Val(u32),
}

/// SSA reconstruction over a renumbered [`LCfg`].
pub struct Ssa {
    pub preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
    /// Block of each instruction placed in the graph.
    pub block_of: HashMap<u32, usize>,
    pos: HashMap<u32, usize>,
    /// Per block: variable writes and demoted definitions, by key, (position, inst).
    writes: Vec<HashMap<Key, Vec<(usize, u32)>>>,
    demoted: std::collections::HashSet<u32>,
    entry_memo: HashMap<(Key, usize), Arg>,
    get_memo: HashMap<u32, Arg>,
    /// New phis: (block, type, operands by predecessor).
    pub phis: Vec<(usize, Ty, Vec<Arg>)>,
    /// Phi `i` is value `phi_base + i`.
    pub phi_base: u32,
    pub alias: HashMap<u32, Arg>,
    undef: HashMap<Ty, Arg>,
}

impl Ssa {
    pub fn new(f: &mut Func, c: &LCfg) -> Ssa {
        let n = c.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for b in 0..n {
            for s in c.succ(b) {
                preds[s].push(b);
            }
        }
        // blocks are in reverse post-order: dominators by CHK on indices
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for b in 1..n {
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
                            while x > y {
                                x = idom[x];
                            }
                            while y > x {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut block_of = HashMap::new();
        let mut pos = HashMap::new();
        for (b, bl) in c.blocks.iter().enumerate() {
            for (k, &i) in bl.insts.iter().enumerate() {
                block_of.insert(i, b);
                pos.insert(i, k);
            }
        }
        let mut s = Ssa {
            preds,
            idom,
            block_of,
            pos,
            writes: vec![HashMap::new(); n],
            demoted: Default::default(),
            entry_memo: HashMap::new(),
            get_memo: HashMap::new(),
            phis: Vec::new(),
            phi_base: f.insts.len() as u32,
            alias: HashMap::new(),
            undef: HashMap::new(),
        };
        // values whose definition does not dominate a use
        for (b, bl) in c.blocks.iter().enumerate() {
            let uses = bl
                .insts
                .iter()
                .flat_map(|&i| Func::args(&f.insts[i as usize].op))
                .chain(match bl.term {
                    Some(LTerm::CondBr(a, ..)) => Some(a),
                    _ => None,
                });
            for a in uses {
                if let Arg::I(v) = a
                    && !matches!(f.insts[v as usize].op, Op::VarGet(_))
                {
                    match s.block_of.get(&v) {
                        Some(&d) if s.dominates(d, b) => {}
                        _ => {
                            s.demoted.insert(v);
                        }
                    }
                }
            }
        }
        for (b, bl) in c.blocks.iter().enumerate() {
            for (k, &i) in bl.insts.iter().enumerate() {
                match f.insts[i as usize].op {
                    Op::VarSet(v, _) => s.writes[b].entry(Key::Var(v)).or_default().push((k, i)),
                    _ if s.demoted.contains(&i) => s.writes[b].entry(Key::Val(i)).or_default().push((k, i)),
                    _ => {}
                }
            }
        }
        s
    }

    pub fn dominates(&self, a: usize, mut b: usize) -> bool {
        loop {
            if a == b {
                return true;
            }
            if b == 0 || self.idom[b] == usize::MAX {
                return false;
            }
            b = self.idom[b];
        }
    }

    fn undef_of(&mut self, f: &mut Func, ty: Ty) -> Arg {
        if let Some(&u) = self.undef.get(&ty) {
            return u;
        }
        let u = f.konst(ty.base, ConstDef::Undef);
        self.undef.insert(ty, u);
        u
    }

    fn key_ty(f: &Func, k: Key) -> Ty {
        match k {
            Key::Var(v) => f.vars[v as usize],
            Key::Val(i) => f.insts[i as usize].ty,
        }
    }

    /// The value of `k` where block `b` is entered.
    fn at_entry(&mut self, f: &mut Func, k: Key, b: usize) -> Arg {
        if let Some(&a) = self.entry_memo.get(&(k, b)) {
            return a;
        }
        let ty = Self::key_ty(f, k);
        let preds = self.preds[b].clone();
        let r = if preds.is_empty() {
            self.undef_of(f, ty)
        } else if preds.len() == 1 {
            let r = self.at_exit(f, k, preds[0]);
            self.entry_memo.insert((k, b), r);
            r
        } else {
            let id = self.phi_base + self.phis.len() as u32;
            self.phis.push((b, ty, Vec::new()));
            let me = Arg::I(id);
            self.entry_memo.insert((k, b), me);
            let ops: Vec<Arg> = preds.iter().map(|&p| self.at_exit(f, k, p)).collect();
            self.phis[(id - self.phi_base) as usize].2 = ops;
            me
        };
        self.entry_memo.insert((k, b), r);
        r
    }

    fn at_exit(&mut self, f: &mut Func, k: Key, b: usize) -> Arg {
        if let Some(w) = self.writes[b].get(&k).and_then(|w| w.last()).copied() {
            return self.written(f, k, b, w.1);
        }
        self.at_entry(f, k, b)
    }

    fn written(&mut self, f: &mut Func, k: Key, b: usize, inst: u32) -> Arg {
        match k {
            Key::Val(i) => Arg::I(i),
            Key::Var(_) => {
                let Op::VarSet(_, a) = f.insts[inst as usize].op else { unreachable!() };
                self.read(f, a, b, self.pos[&inst])
            }
        }
    }

    /// What `a` is when read at position `at` of block `b`.
    pub fn read(&mut self, f: &mut Func, a: Arg, b: usize, at: usize) -> Arg {
        let Arg::I(v) = a else { return a };
        if v >= self.phi_base {
            return a;
        }
        match f.insts[v as usize].op {
            Op::VarGet(var) => {
                if let Some(&r) = self.get_memo.get(&v) {
                    return r;
                }
                let Some(&gb) = self.block_of.get(&v) else {
                    panic!("%{v} ({:?}, flag var: {}) is read but has no block", f.insts[v as usize].op, f.flag_vars.contains(&var));
                };
                let gp = self.pos[&v];
                let r = self.before(f, Key::Var(var), gb, gp);
                self.get_memo.insert(v, r);
                r
            }
            _ if self.demoted.contains(&v) => self.before(f, Key::Val(v), b, at),
            _ => a,
        }
    }

    fn before(&mut self, f: &mut Func, k: Key, b: usize, at: usize) -> Arg {
        let w = self.writes[b]
            .get(&k)
            .and_then(|w| w.iter().rev().find(|x| x.0 < at))
            .copied();
        match w {
            Some((_, inst)) => self.written(f, k, b, inst),
            None => self.at_entry(f, k, b),
        }
    }

    pub fn resolve(&self, mut a: Arg) -> Arg {
        let mut k = 0;
        while let Arg::I(v) = a {
            match self.alias.get(&v) {
                Some(&x) if k < 1_000_000 => {
                    a = x;
                    k += 1;
                }
                _ => break,
            }
        }
        a
    }

    fn def_block(&self, a: Arg) -> Option<usize> {
        match a {
            Arg::I(v) if v >= self.phi_base => Some(self.phis[(v - self.phi_base) as usize].0),
            Arg::I(v) => self.block_of.get(&v).copied(),
            _ => Some(0),
        }
    }

    /// Removes trivial phis until none is left.
    pub fn prune(&mut self, f: &Func) {
        loop {
            let mut changed = false;
            for i in 0..self.phis.len() {
                let id = self.phi_base + i as u32;
                if self.alias.contains_key(&id) {
                    continue;
                }
                let mut same: Option<Arg> = None;
                let mut trivial = true;
                for k in 0..self.phis[i].2.len() {
                    let o = self.resolve(self.phis[i].2[k]);
                    if o == Arg::I(id) || f.is_undef(o) || Some(o) == same {
                        continue;
                    }
                    if same.is_some() {
                        trivial = false;
                        break;
                    }
                    same = Some(o);
                }
                if !trivial {
                    continue;
                }
                let b = self.phis[i].0;
                let to = match same {
                    None => continue,
                    Some(o) => o,
                };
                // the value must be available where the phi was
                if self.def_block(to).is_some_and(|d| d != b && self.dominates(d, b)) {
                    self.alias.insert(id, to);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
}
