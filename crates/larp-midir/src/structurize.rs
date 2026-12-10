//! A reducible control-flow graph into a tree of structured regions.
//!
//! Each loop is looked at as a graph without cycles: its body's blocks, each
//! loop nested in it collapsed into its header, and the edges that go back
//! to its header or leave it pointing at a sink. A branch whose two arms
//! each own every block up to the branch's post-dominator becomes an
//! [`Node::If`]; an arm that only jumps (`break`, `continue`, `return`) is
//! put in an `If` of its own and the other arm goes on at the same level.
//! A loop with one exit is a [`Node::Loop`] followed by its exit block.
//!
//! What does not nest that way is a join: a block the branch immediately
//! dominates that both arms (or a loop's several exits) reach before the
//! post-dominator. Each join gets one boolean flag; the edges into it set the
//! flag, and after the `If` (or the `Loop`) the join's own region runs under
//! `if (flag)`. Only joins are flagged, so everything the branch dominates
//! still dominates them, and no value has to leave SSA for it.
//!
//! Phis become variables: each edge sets the variables of its target's
//! phis, each phi reads its variable. The lowerings make them SSA again.

use std::collections::HashMap;

use crate::bridge::{ConstDef, TyDef};
use crate::ir::{Arg, Func, Node, Op, Ty};
use crate::lift::{Cfg, Term};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    pub blocks: usize,
    pub ifs: usize,
    pub loops: usize,
    pub breaks: usize,
    pub continues: usize,
    pub returns: usize,
    /// Blocks two arms of a branch both reach before its post-dominator,
    /// each emitted once after the branch under a flag the arms set.
    pub join_flags: usize,
    /// Loops with more than one exit target.
    pub multi_exit_loops: usize,
    pub phi_vars: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dest {
    Node(usize),
    /// An empty block that only returns.
    Return,
    Continue,
    Exit(usize),
}

struct Loop {
    header: usize,
    body: Vec<bool>,
    parent: Option<usize>,
    exits: Vec<usize>,
}

/// The graph of one loop's body (or of the function), without cycles.
struct Dag {
    /// Nodes in topological order.
    nodes: Vec<usize>,
    preds: HashMap<usize, Vec<usize>>,
    /// `None`: only the sink post-dominates.
    ipdom: HashMap<usize, Option<usize>>,
    /// Immediate dominators within the graph (the entry its own).
    idom: HashMap<usize, usize>,
}

const SINK: usize = usize::MAX;

struct S<'a> {
    f: &'a mut Func,
    cfg: &'a Cfg,
    rpo_index: Vec<usize>,
    loops: Vec<Loop>,
    loop_of: Vec<Option<usize>>,
    header_loop: HashMap<usize, usize>,
    phi_in: HashMap<u32, Vec<(Arg, usize)>>,
    phi_var: HashMap<u32, u32>,
    flag_var: HashMap<usize, u32>,
    exit_flags: Vec<bool>,
    joins: std::collections::HashSet<usize>,
    dags: HashMap<Option<usize>, std::rc::Rc<Dag>>,
    bool_ty: u32,
    tru: Arg,
    fals: Arg,
    report: Report,
    emitted: Vec<usize>,
}

pub fn structurize(f: &mut Func, cfg: &Cfg) -> Result<Report, String> {
    let n = cfg.blocks.len();
    // reverse post-order
    let mut order = Vec::new();
    let mut seen = vec![false; n];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(&mut (b, ref mut k)) = stack.last_mut() {
        let s = cfg.succ(b);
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
    let mut rpo_index = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        rpo_index[b] = i;
    }
    let mut preds = vec![Vec::new(); n];
    for &b in &order {
        for s in cfg.succ(b) {
            preds[s].push(b);
        }
    }
    // dominators (Cooper, Harvey, Kennedy)
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().skip(1) {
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
                        while rpo_index[x] > rpo_index[y] {
                            x = idom[x];
                        }
                        while rpo_index[y] > rpo_index[x] {
                            y = idom[y];
                        }
                    }
                    x
                };
            }
            if idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        if b == 0 {
            return false;
        }
        b = idom[b];
    };
    // loops
    let mut latches: HashMap<usize, Vec<usize>> = HashMap::new();
    for &b in &order {
        for s in cfg.succ(b) {
            if rpo_index[s] <= rpo_index[b] {
                if !dominates(s, b) {
                    return Err(format!("irreducible edge b{b} -> b{s}"));
                }
                latches.entry(s).or_default().push(b);
            }
        }
    }
    let mut loops: Vec<Loop> = Vec::new();
    for (&h, ls) in &latches {
        let mut body = vec![false; n];
        body[h] = true;
        let mut work: Vec<usize> = ls.clone();
        while let Some(x) = work.pop() {
            if body[x] {
                continue;
            }
            body[x] = true;
            work.extend(preds[x].iter().copied());
        }
        loops.push(Loop {
            header: h,
            body,
            parent: None,
            exits: Vec::new(),
        });
    }
    loops.sort_by_key(|l| rpo_index[l.header]);
    let size: Vec<usize> = loops.iter().map(|l| l.body.iter().filter(|&&x| x).count()).collect();
    for i in 0..loops.len() {
        let mut best: Option<usize> = None;
        for j in 0..loops.len() {
            if i != j && loops[j].body[loops[i].header] && size[j] > size[i] && best.is_none_or(|b| size[j] < size[b]) {
                best = Some(j);
            }
        }
        loops[i].parent = best;
    }
    let mut loop_of = vec![None; n];
    for &b in &order {
        let mut best: Option<usize> = None;
        for (j, l) in loops.iter().enumerate() {
            if l.body[b] && best.is_none_or(|x| size[j] < size[x]) {
                best = Some(j);
            }
        }
        loop_of[b] = best;
    }
    for l in &mut loops {
        let mut ex = Vec::new();
        for &b in &order {
            if l.body[b] {
                for s in cfg.succ(b) {
                    if !l.body[s] && !ex.contains(&s) {
                        ex.push(s);
                    }
                }
            }
        }
        ex.sort_by_key(|&x| rpo_index[x]);
        l.exits = ex;
    }
    if std::env::var_os("MIDIR_DEBUG").is_some() {
        for l in &loops {
            let size = l.body.iter().filter(|&&x| x).count();
            let ex: Vec<String> = l
                .exits
                .iter()
                .map(|&e| format!("b{e}(preds {:?}, insts {}, succ {:?})", preds[e], cfg.blocks[e].body.len(), cfg.succ(e)))
                .collect();
            eprintln!("loop b{} size {size} exits {}", l.header, ex.join(" "));
        }
    }
    let header_loop = loops.iter().enumerate().map(|(i, l)| (l.header, i)).collect();
    let bool_ty = f.find_type(&TyDef::Int(1)).ok_or("no i1 type")?;
    let tru = f.konst(bool_ty, ConstDef::Int(-1));
    let fals = f.konst(bool_ty, ConstDef::Int(0));
    let nl = loops.len();
    let mut s = S {
        f,
        cfg,
        rpo_index,
        loops,
        loop_of,
        header_loop,
        phi_in: HashMap::new(),
        phi_var: HashMap::new(),
        flag_var: HashMap::new(),
        exit_flags: vec![false; nl],
        joins: Default::default(),
        dags: HashMap::new(),
        bool_ty,
        tru,
        fals,
        report: Report::default(),
        emitted: Vec::new(),
    };
    s.report.blocks = order.len();
    // phis to variables
    for &b in &order {
        for &p in &cfg.blocks[b].phis {
            let Op::Phi(inc) = s.f.insts[p as usize].op.clone() else {
                return Err(format!("phi %{p} is not a phi"));
            };
            let var = s.f.vars.len() as u32;
            s.f.vars.push(s.f.insts[p as usize].ty);
            s.phi_in.insert(p, inc);
            s.phi_var.insert(p, var);
            s.f.insts[p as usize].op = Op::VarGet(var);
            s.report.phi_vars += 1;
        }
    }
    let mut body = Vec::new();
    s.region(0, &[], None, &mut body)?;
    let mut seen = vec![0u8; n];
    for &b in &s.emitted {
        seen[b] += 1;
        if seen[b] > 1 {
            return Err(format!("b{b} emitted twice"));
        }
    }
    for &b in &order {
        let bl = &cfg.blocks[b];
        if bl.phis.is_empty() && bl.body.is_empty() && bl.term == Some(Term::Ret) {
            continue;
        }
        if seen[b] == 0 {
            return Err(format!("b{b} not emitted"));
        }
    }
    let report = s.report.clone();
    s.f.body = merge_code(body);
    Ok(report)
}

fn merge_code(nodes: Vec<Node>) -> Vec<Node> {
    let mut out: Vec<Node> = Vec::new();
    for n in nodes {
        let n = match n {
            Node::If { cond, then, els } => Node::If {
                cond,
                then: merge_code(then),
                els: merge_code(els),
            },
            Node::Loop { body } => Node::Loop { body: merge_code(body) },
            x => x,
        };
        if let (Some(Node::Code(a)), Node::Code(b)) = (out.last_mut(), &n) {
            a.extend(b);
            continue;
        }
        if let Node::Code(c) = &n
            && c.is_empty()
        {
            continue;
        }
        let jump = matches!(n, Node::Break | Node::Continue | Node::Return);
        out.push(n);
        if jump {
            break;
        }
    }
    out
}

impl S<'_> {
    fn in_ctx(&self, b: usize, ctx: Option<usize>) -> bool {
        ctx.is_none_or(|l| self.loops[l].body[b])
    }

    fn node_of(&self, b: usize, ctx: Option<usize>) -> usize {
        let mut l = self.loop_of[b];
        while l != ctx {
            let lp = l.expect("block inside the context");
            if self.loops[lp].parent == ctx {
                return self.loops[lp].header;
            }
            l = self.loops[lp].parent;
        }
        b
    }

    fn child_loop(&self, n: usize, ctx: Option<usize>) -> Option<usize> {
        let &l = self.header_loop.get(&n)?;
        (Some(l) != ctx && self.loops[l].parent == ctx).then_some(l)
    }

    fn classify(&self, s: usize, ctx: Option<usize>) -> Dest {
        let bl = &self.cfg.blocks[s];
        if bl.phis.is_empty() && bl.body.is_empty() && bl.term == Some(Term::Ret) {
            return Dest::Return;
        }
        if let Some(l) = ctx {
            if s == self.loops[l].header {
                return Dest::Continue;
            }
            if !self.loops[l].body[s] {
                return Dest::Exit(s);
            }
        }
        Dest::Node(self.node_of(s, ctx))
    }

    /// A node's edges in its context's graph; for a nested loop, its exits.
    fn dests(&self, n: usize, ctx: Option<usize>) -> Vec<Dest> {
        let child = self.child_loop(n, ctx);
        let raw = match child {
            Some(l) => self.loops[l].exits.clone(),
            None => self.cfg.succ(n),
        };
        let mut out = Vec::new();
        for s in raw {
            let d = self.classify(s, ctx);
            // a loop returns from inside its body
            if child.is_some() && d == Dest::Return {
                continue;
            }
            if !out.contains(&d) {
                out.push(d);
            }
        }
        out
    }

    fn dag(&mut self, ctx: Option<usize>) -> std::rc::Rc<Dag> {
        if let Some(d) = self.dags.get(&ctx) {
            return d.clone();
        }
        let mut nodes: Vec<usize> = (0..self.cfg.blocks.len())
            .filter(|&b| self.rpo_index[b] != usize::MAX && self.in_ctx(b, ctx) && self.node_of(b, ctx) == b)
            .collect();
        nodes.sort_by_key(|&b| self.rpo_index[b]);
        let mut preds: HashMap<usize, Vec<usize>> = nodes.iter().map(|&b| (b, Vec::new())).collect();
        let mut succs: HashMap<usize, (Vec<usize>, bool)> = HashMap::new();
        for &b in &nodes {
            let mut ns = Vec::new();
            let mut sink = matches!(self.cfg.blocks[b].term, Some(Term::Ret)) && self.child_loop(b, ctx).is_none();
            for d in self.dests(b, ctx) {
                match d {
                    Dest::Node(m) => {
                        preds.get_mut(&m).expect("node").push(b);
                        ns.push(m);
                    }
                    _ => sink = true,
                }
            }
            succs.insert(b, (ns, sink));
        }
        let pos: HashMap<usize, usize> = nodes.iter().enumerate().map(|(i, &b)| (b, i)).collect();
        let ord = |x: usize| if x == SINK { usize::MAX } else { pos[&x] };
        let mut ipd: HashMap<usize, usize> = HashMap::new();
        for &b in nodes.iter().rev() {
            let (ns, sink) = &succs[&b];
            let mut cur: Option<usize> = if *sink { Some(SINK) } else { None };
            for &m in ns {
                cur = Some(match cur {
                    None => m,
                    Some(c) => {
                        let (mut x, mut y) = (c, m);
                        while x != y {
                            while ord(x) < ord(y) {
                                x = ipd[&x];
                            }
                            while ord(y) < ord(x) {
                                y = ipd[&y];
                            }
                        }
                        x
                    }
                });
            }
            ipd.insert(b, cur.unwrap_or(SINK));
        }
        let mut idom: HashMap<usize, usize> = HashMap::new();
        if let Some(&root) = nodes.first() {
            idom.insert(root, root);
            for &b in nodes.iter().skip(1) {
                let mut cur: Option<usize> = None;
                for &p in &preds[&b] {
                    if !idom.contains_key(&p) {
                        continue;
                    }
                    cur = Some(match cur {
                        None => p,
                        Some(c) => {
                            let (mut x, mut y) = (c, p);
                            while x != y {
                                while pos[&x] > pos[&y] {
                                    x = idom[&x];
                                }
                                while pos[&y] > pos[&x] {
                                    y = idom[&y];
                                }
                            }
                            x
                        }
                    });
                }
                idom.insert(b, cur.unwrap_or(root));
            }
        }
        let d = std::rc::Rc::new(Dag {
            idom,
            ipdom: nodes
                .iter()
                .map(|&b| (b, (ipd[&b] != SINK).then_some(ipd[&b])))
                .collect(),
            nodes,
            preds,
        });
        self.dags.insert(ctx, d.clone());
        d
    }

    fn code(&mut self, insts: Vec<u32>, out: &mut Vec<Node>) {
        out.push(Node::Code(insts));
    }

    fn flag(&mut self, b: usize) -> u32 {
        if let Some(&v) = self.flag_var.get(&b) {
            return v;
        }
        let v = self.f.vars.len() as u32;
        self.f.vars.push(Ty::scalar(self.bool_ty));
        self.flag_var.insert(b, v);
        self.f.flag_vars.insert(v);
        v
    }

    fn set_flag(&mut self, b: usize, on: bool) -> u32 {
        let v = self.flag(b);
        let k = if on { self.tru } else { self.fals };
        self.f.push(Ty::scalar(self.bool_ty), Op::VarSet(v, k))
    }

    /// The variable writes of the edge `from` -> `to`.
    fn edge_sets(&mut self, from: usize, to: usize) -> Vec<u32> {
        let mut out = Vec::new();
        for &p in &self.cfg.blocks[to].phis.clone() {
            let inc = &self.phi_in[&p];
            let Some(&(v, _)) = inc.iter().find(|x| x.1 == from) else {
                continue;
            };
            let var = self.phi_var[&p];
            let void = self.f.insts[p as usize].ty;
            out.push(self.f.push(void, Op::VarSet(var, v)));
        }
        out
    }

    fn block_code(&mut self, b: usize, out: &mut Vec<Node>) {
        self.emitted.push(b);
        let bl = &self.cfg.blocks[b];
        let insts = bl.phis.iter().chain(&bl.body).copied().collect();
        self.code(insts, out);
    }

    /// A jump out of the context's loop to `e`.
    /// The flag that says a loop of `ctx` was left for `e`: a join's own flag
    /// when `ctx` goes on to `e` as a block (the join's `if` tests it), an
    /// exit flag of its own when `ctx` passes `e` on as a jump (a `continue`
    /// to `e` or a `break` toward it): one block can be both, a loop header
    /// that is also a branch's join.
    fn exit_key(&self, e: usize, ctx: Option<usize>) -> usize {
        match self.classify(e, ctx) {
            Dest::Node(_) => e,
            _ => e | 1 << 40,
        }
    }

    fn exit_jump(&mut self, e: usize, ctx: Option<usize>, out: &mut Vec<Node>) {
        let l = ctx.expect("an exit is out of a loop");
        if self.exit_flags[l] || self.joins.contains(&e) {
            let key = self.exit_key(e, self.loops[l].parent);
            let s = self.set_flag(key, true);
            self.code(vec![s], out);
        }
        self.report.breaks += 1;
        out.push(Node::Break);
    }

    /// The edge `from` -> `to` taken: variable writes, then what it does.
    /// Returns whether control goes on to a node (`Some`) after the writes.
    fn take(&mut self, from: usize, to: usize, ctx: Option<usize>, out: &mut Vec<Node>) -> Option<usize> {
        let sets = self.edge_sets(from, to);
        self.code(sets, out);
        match self.classify(to, ctx) {
            Dest::Continue => {
                self.report.continues += 1;
                out.push(Node::Continue);
                None
            }
            Dest::Exit(e) => {
                self.exit_jump(e, ctx, out);
                None
            }
            Dest::Return => {
                self.report.returns += 1;
                out.push(Node::Return);
                None
            }
            Dest::Node(m) => {
                if self.joins.contains(&m) {
                    let s = self.set_flag(m, true);
                    self.code(vec![s], out);
                }
                Some(m)
            }
        }
    }

    fn region(&mut self, entry: usize, stops: &[usize], ctx: Option<usize>, out: &mut Vec<Node>) -> Result<(), String> {
        let mut cur = entry;
        loop {
            if stops.contains(&cur) {
                return Ok(());
            }
            if let Some(l) = self.child_loop(cur, ctx) {
                let dests = self.dests(cur, ctx);
                let ip = self.dag(ctx).ipdom[&cur];
                let multi = dests.len() > 1;
                self.emit_loop(l, ctx, multi, out)?;
                if !multi {
                    match dests.first() {
                        Some(Dest::Node(m)) => {
                            cur = *m;
                            continue;
                        }
                        Some(Dest::Continue) => {
                            self.report.continues += 1;
                            out.push(Node::Continue);
                        }
                        Some(Dest::Exit(e)) => {
                            let e = *e;
                            self.exit_jump(e, ctx, out);
                        }
                        Some(Dest::Return) | None => {
                            self.report.returns += 1;
                            out.push(Node::Return);
                        }
                    }
                    return Ok(());
                }
                // several exits: each one's flag was set on the way out
                let mut joins = Vec::new();
                for &d in &dests {
                    match d {
                        Dest::Node(x) => {
                            if Some(x) != ip && !stops.contains(&x) {
                                joins.push(x);
                            }
                        }
                        Dest::Continue | Dest::Exit(_) => {
                            let e = match d {
                                Dest::Exit(e) => e,
                                _ => self.loops[ctx.expect("continue in a loop")].header,
                            };
                            let get = self.get_flag(e | 1 << 40);
                            self.code(vec![get], out);
                            let mut then = Vec::new();
                            if d == Dest::Continue {
                                self.report.continues += 1;
                                then.push(Node::Continue);
                            } else {
                                self.exit_jump(e, ctx, &mut then);
                            }
                            out.push(Node::If { cond: Arg::I(get), then, els: Vec::new() });
                        }
                        Dest::Return => {}
                    }
                }
                joins.sort_by_key(|&b| self.rpo_index[b]);
                self.emit_joins(&joins, stops, ip, ctx, out)?;
                match ip {
                    Some(m) if !stops.contains(&m) => cur = m,
                    _ => return Ok(()),
                }
                continue;
            }
            self.block_code(cur, out);
            match self.cfg.blocks[cur].term.expect("reached") {
                Term::Ret => {
                    self.report.returns += 1;
                    out.push(Node::Return);
                    return Ok(());
                }
                Term::Br(s) => match self.take(cur, s, ctx, out) {
                    Some(m) if !stops.contains(&m) => cur = m,
                    _ => return Ok(()),
                },
                Term::CondBr(_, t, fb) if t == fb => match self.take(cur, t, ctx, out) {
                    Some(m) if !stops.contains(&m) => cur = m,
                    _ => return Ok(()),
                },
                Term::CondBr(c, t, fb) => {
                    let dag = self.dag(ctx);
                    let m = dag.ipdom[&cur];
                    let entry_of = |d: Dest| match d {
                        Dest::Node(x) if Some(x) != m && !stops.contains(&x) && dag.preds[&x].iter().all(|&p| p == cur) => Some(x),
                        _ => None,
                    };
                    let dt = self.classify(t, ctx);
                    let df = self.classify(fb, ctx);
                    let arms = [entry_of(dt), entry_of(df)];
                    let mut joins: Vec<usize> = dag
                        .nodes
                        .iter()
                        .copied()
                        .filter(|&x| dag.idom[&x] == cur && x != cur && Some(x) != m && !stops.contains(&x) && !arms.contains(&Some(x)))
                        .collect();
                    joins.sort_by_key(|&b| self.rpo_index[b]);
                    self.report.ifs += 1;
                    let mut arm_stops: Vec<usize> = stops.to_vec();
                    arm_stops.extend(m);
                    arm_stops.extend(joins.iter().copied());
                    if !joins.is_empty() {
                        for &j in &joins {
                            self.joins.insert(j);
                        }
                        let resets: Vec<u32> = joins.iter().map(|&j| self.set_flag(j, false)).collect();
                        self.code(resets, out);
                    }
                    let jump = |d: Dest| matches!(d, Dest::Continue | Dest::Exit(_) | Dest::Return);
                    if joins.is_empty() && (jump(dt) && arms[1].is_some() || jump(df) && arms[0].is_some()) {
                        // an arm that only jumps: the other goes on at this level
                        let mut then = Vec::new();
                        let mut els = Vec::new();
                        let a = self.take(cur, t, ctx, &mut then);
                        let b = self.take(cur, fb, ctx, &mut els);
                        out.push(Node::If { cond: c, then, els });
                        cur = a.or(b).expect("one arm goes on");
                        continue;
                    }
                    let mut then = Vec::new();
                    if let Some(x) = self.take(cur, t, ctx, &mut then)
                        && !arm_stops.contains(&x)
                    {
                        self.region(x, &arm_stops, ctx, &mut then)?;
                    }
                    let mut els = Vec::new();
                    if let Some(x) = self.take(cur, fb, ctx, &mut els)
                        && !arm_stops.contains(&x)
                    {
                        self.region(x, &arm_stops, ctx, &mut els)?;
                    }
                    out.push(Node::If { cond: c, then, els });
                    self.emit_joins(&joins, stops, m, ctx, out)?;
                    match m {
                        Some(x) if !stops.contains(&x) => cur = x,
                        _ => return Ok(()),
                    }
                }
            }
        }
    }

    /// Each join in topological order, under its flag, up to `m`, the
    /// other joins and the outer stops.
    fn emit_joins(&mut self, joins: &[usize], stops: &[usize], m: Option<usize>, ctx: Option<usize>, out: &mut Vec<Node>) -> Result<(), String> {
        for &j in joins {
            self.report.join_flags += 1;
            let get = self.get_flag(j);
            self.code(vec![get], out);
            let mut st: Vec<usize> = stops.to_vec();
            st.extend(m);
            st.extend(joins.iter().copied().filter(|&x| x != j));
            let mut inner = Vec::new();
            self.region(j, &st, ctx, &mut inner)?;
            out.push(Node::If {
                cond: Arg::I(get),
                then: inner,
                els: Vec::new(),
            });
        }
        Ok(())
    }

    fn get_flag(&mut self, b: usize) -> u32 {
        let v = self.flag(b);
        self.f.push(Ty::scalar(self.bool_ty), Op::VarGet(v))
    }

    fn emit_loop(&mut self, l: usize, ctx: Option<usize>, multi: bool, out: &mut Vec<Node>) -> Result<(), String> {
        let exits: Vec<usize> = self.loops[l]
            .exits
            .iter()
            .copied()
            .filter(|&e| self.classify(e, Some(l)) != Dest::Return)
            .collect();
        self.exit_flags[l] = multi;
        if multi {
            // the exits' flags are set by `exit_jump` (exit_flags); they are not
            // joins of a branch, and an exit that is the loop's post-dominator
            // has no `if (flag)` at all
            self.report.multi_exit_loops += 1;
            let keys: Vec<usize> = exits.iter().map(|&e| self.exit_key(e, ctx)).collect();
            let resets: Vec<u32> = keys.iter().map(|&k| self.set_flag(k, false)).collect();
            self.code(resets, out);
        }
        let mut body = Vec::new();
        let h = self.loops[l].header;
        self.region(h, &[], Some(l), &mut body)?;
        self.report.loops += 1;
        out.push(Node::Loop { body });
        Ok(())
    }
}
