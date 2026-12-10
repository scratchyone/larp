// SPDX-License-Identifier: GPL-3.0-or-later
//! The whole-frame dataflow IR: every command of every captured frame as a
//! node in one linear order, with exact byte-span dependences.
//!
//! Order: per frame, a host pseudo node carrying the CPU's dirty spans
//! (title memory written since the previous tape), then the submissions by
//! `seq`, each submission's lists in order, each list's commands by index;
//! lists no submission names follow in tape order; a present pseudo node
//! reading the presented image closes the frame. Frames follow each other,
//! so reads of memory written last frame (history) get cross-frame edges.
//!
//! Dependences: RAW to the last writer of every read byte, WAW to the last
//! writer of every written byte, WAR from every reader since that write
//! (readers from this frame and the previous one; older WAR edges are
//! implied by frame order and dropped).
//! A command whose accesses are not known exactly (`u`) may read and write
//! anything: it depends on everything since the previous such command and
//! everything after depends on it; it never counts as having overwritten
//! anything (so it cannot hide a reader of an earlier write).
//!
//! Queues are ordered only by fences: each node carries a vector clock over
//! the three GPU queues, so `happens_before` answers exactly, and a
//! cross-queue dependence with no fence path is counted as a race.

use crate::spanmap::{Span, SpanMap, SpanSet};
use crate::tape::{Cmd, Queue, Tape, kind_must_writes};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Class {
    Draw,
    Dispatch,
    Copy,
    Clear,
    Resolve,
    Barrier,
    Query,
    RtBuild,
    Layer,
    Host,
    Present,
    Other,
}

impl Class {
    pub fn of(kind: &str) -> Class {
        if kind.starts_with("layer:") {
            Class::Layer
        } else if kind.starts_with("draw") || kind.starts_with("mesh") {
            Class::Draw
        } else if kind.starts_with("dispatch") {
            Class::Dispatch
        } else if kind.starts_with("copy") {
            Class::Copy
        } else if kind.starts_with("clear") {
            Class::Clear
        } else {
            match kind {
                "resolve" => Class::Resolve,
                "barrier" => Class::Barrier,
                "query" | "query_resolve" | "write_value" => Class::Query,
                "rt_build" => Class::RtBuild,
                "host" => Class::Host,
                "present" => Class::Present,
                _ => Class::Other,
            }
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Class::Draw => "draw",
            Class::Dispatch => "dispatch",
            Class::Copy => "copy",
            Class::Clear => "clear",
            Class::Resolve => "resolve",
            Class::Barrier => "barrier",
            Class::Query => "query",
            Class::RtBuild => "rt_build",
            Class::Layer => "layer",
            Class::Host => "host",
            Class::Present => "present",
            Class::Other => "other",
        }
    }

    /// GPU work (not a pseudo node or a barrier).
    pub fn is_work(self) -> bool {
        !matches!(self, Class::Host | Class::Present | Class::Barrier)
    }
}

/// Who last wrote a byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ev {
    /// Written before the capture began (or never).
    Pre,
    Node(usize),
}

/// A piece of a node's read (or write) span with the last writer before
/// the node; `ri` indexes the node's `r` (or `w`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub s: u64,
    pub e: u64,
    pub ev: Ev,
    pub ri: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Dep {
    Raw,
    War,
    Waw,
    /// Ordered because one side's accesses are unknown.
    Unknown,
}

impl Dep {
    pub fn name(self) -> &'static str {
        match self {
            Dep::Raw => "RAW",
            Dep::War => "WAR",
            Dep::Waw => "WAW",
            Dep::Unknown => "UNK",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge {
    pub from: usize,
    pub to: usize,
    pub dep: Dep,
    pub bytes: u64,
    pub cross_frame: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Node {
    pub id: usize,
    /// Index into `Ir::frames`.
    pub frame: usize,
    pub q: Option<Queue>,
    pub kind: String,
    pub class: Option<Class>,
    pub list: u64,
    pub i: u64,
    pub src: String,
    pub progs: Vec<String>,
    pub shape: String,
    pub grid: Option<[u64; 3]>,
    pub r: Vec<Span>,
    pub w: Vec<Span>,
    /// Bytes certainly overwritten (subset of `w`): clears, copies, resolves,
    /// or the tape's `mw`.
    pub mw: Vec<Span>,
    pub rt: Vec<Span>,
    pub ds: Option<Span>,
    pub u: bool,
    pub rc: Option<String>,
    pub rh: Vec<(usize, String)>,
    pub oh: Vec<crate::tape::OutHash>,
    pub key_static: Option<String>,
    pub key_dyn: Option<String>,
    pub bar: Option<String>,
    pub ts: Option<(u64, u64)>,
    pub det: Option<bool>,
    pub line: usize,
    /// Tape fields framec does not interpret, verbatim.
    pub extra: serde_json::Map<String, serde_json::Value>,
    /// Submission index within the frame (`None` for pseudo nodes and lists never submitted).
    pub submit: Option<usize>,
    /// 1-based position on its queue across the capture.
    pub pos: u64,
    /// Fence vector clock: positions on each GPU queue known complete before this node runs
    /// (own queue: own position).
    pub vc: [u64; 3],
    /// Last writer of every read byte.
    pub rd: Vec<Piece>,
    /// Last writer, before this node, of every byte it writes.
    pub wprior: Vec<Piece>,
    /// The latest unknown-access node before this one.
    pub unk_before: Option<usize>,
}

impl Node {
    pub fn class(&self) -> Class {
        self.class.unwrap_or(Class::Other)
    }
    pub fn queue(&self) -> Queue {
        self.q.unwrap_or(Queue::Direct)
    }
    pub fn dur_ns(&self) -> Option<u64> {
        self.ts.map(|(b, e)| e.saturating_sub(b))
    }
    /// Spans whose old content may survive this node's write (written maybe, not surely).
    pub fn may_only(&self) -> Vec<Span> {
        let must = SpanSet::from_spans(&self.mw);
        let mut out = Vec::new();
        for &(s, e) in &self.w {
            out.extend(must.missing(s, e));
        }
        out
    }
}

#[derive(Clone, Debug, Default)]
pub struct FrameInfo {
    pub f: u64,
    pub cpu_ms: Option<f64>,
    /// Node range `[first, end)` (host node first, present last).
    pub first: usize,
    pub end: usize,
    pub host: usize,
    pub present: usize,
    pub submits: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Ir {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
    pub frames: Vec<FrameInfo>,
    pub cpu_readable: SpanSet,
    pub warnings: Vec<String>,
    /// Cross-queue data dependences (RAW/WAR/WAW) with no fence path between the two nodes.
    pub races: Vec<(usize, usize)>,
    /// Cross-queue orderings implied only by an unknown access, with no fence path.
    pub unknown_races: usize,
    /// Edge indexes into each node / out of each node.
    pub preds: Vec<Vec<u32>>,
    pub succs: Vec<Vec<u32>>,
}

fn node_from(cmd: &Cmd, id: usize, frame: usize, q: Queue, has_wf: bool) -> Node {
    let class = Class::of(&cmd.kind);
    let mw = match &cmd.mw {
        Some(m) => m.clone(),
        None if !has_wf && kind_must_writes(&cmd.kind) => cmd.w.clone(),
        None => Vec::new(),
    };
    Node {
        id,
        frame,
        q: Some(q),
        kind: cmd.kind.clone(),
        class: Some(class),
        list: cmd.list,
        i: cmd.i,
        src: cmd.src.clone(),
        progs: cmd.progs.clone(),
        shape: cmd.shape.clone(),
        grid: cmd.grid,
        r: cmd.r.iter().copied().filter(|s| s.0 < s.1).collect(),
        w: cmd.w.iter().copied().filter(|s| s.0 < s.1).collect(),
        mw,
        rt: cmd.rt.clone(),
        ds: cmd.ds,
        u: cmd.u,
        rc: cmd.rc.clone(),
        rh: cmd.rh.clone(),
        oh: cmd.oh.clone(),
        key_static: cmd.key_static.clone(),
        key_dyn: cmd.key_dyn.clone(),
        bar: cmd.bar.clone(),
        ts: cmd.ts,
        det: cmd.det,
        line: cmd.line,
        extra: cmd.extra.clone(),
        ..Node::default()
    }
}

impl Ir {
    pub fn frame_nodes(&self, fi: usize) -> std::ops::Range<usize> {
        self.frames[fi].first..self.frames[fi].end
    }

    /// Whether `a` is known complete before `b` starts (same queue order,
    /// fences, or host/frame order).
    pub fn happens_before(&self, a: usize, b: usize) -> bool {
        let (na, nb) = (&self.nodes[a], &self.nodes[b]);
        if a >= b {
            return false;
        }
        match (na.queue(), nb.queue()) {
            (Queue::Host, _) => true,
            (_, Queue::Host) => na.frame < nb.frame || nb.class() == Class::Present,
            (qa, qb) if qa == qb => true,
            (qa, _) => nb.vc[qa.slot()] >= na.pos,
        }
    }

    pub fn build(tape: &Tape) -> Ir {
        let mut ir = Ir {
            warnings: tape.notes.clone(),
            cpu_readable: SpanSet::from_spans(&tape.cpu_readable),
            ..Ir::default()
        };
        for ft in &tape.frames {
            for &(s, e) in &ft.cpu_readable {
                ir.cpu_readable.insert(s, e);
            }
        }
        // Must-writes: the tape's `wf` when it has any (v0.1: r/w are
        // may-supersets, so a copy's or clear's `w` can be larger than what
        // it writes); a tape without `wf` anywhere falls back to the kind.
        let has_wf = tape
            .frames
            .iter()
            .any(|f| f.cmds.iter().any(|c| c.mw.is_some()));
        if !has_wf
            && tape
                .frames
                .iter()
                .any(|f| f.cmds.iter().any(|c| kind_must_writes(&c.kind)))
        {
            ir.warnings.push(
                "tape has no wf (must-write) fields: T2 assumes clears/copies/resolves overwrite their whole w span".into(),
            );
        }
        // Linearize, with fence vector clocks.
        let mut qpos = [0u64; 3];
        let mut qvc = [[0u64; 3]; 3];
        let mut signals: HashMap<u64, Vec<(u64, [u64; 3])>> = HashMap::new();
        for (fi, ft) in tape.frames.iter().enumerate() {
            let first = ir.nodes.len();
            let host = ir.nodes.len();
            ir.nodes.push(Node {
                id: host,
                frame: fi,
                q: Some(Queue::Host),
                kind: "host".into(),
                class: Some(Class::Host),
                w: ft.dirty.clone(),
                mw: ft.dirty.clone(),
                ..Node::default()
            });
            let mut by_list: HashMap<u64, Vec<&Cmd>> = HashMap::new();
            let mut list_order: Vec<u64> = Vec::new();
            for c in &ft.cmds {
                let v = by_list.entry(c.list).or_default();
                if v.is_empty() {
                    list_order.push(c.list);
                }
                v.push(c);
            }
            for v in by_list.values_mut() {
                v.sort_by_key(|c| (c.i, c.line));
            }
            let list_q: HashMap<u64, Queue> = ft
                .lists
                .iter()
                .filter_map(|l| l.q.map(|q| (l.l, q)))
                .collect();
            // Submissions and fence waits/signals in title call order.
            enum Ev2 {
                Submit(usize),
                Sync(usize),
            }
            let mut evs: Vec<((u64, usize), Ev2)> = Vec::new();
            for (n, s) in ft.submits.iter().enumerate() {
                evs.push(((s.seq.unwrap_or(u64::MAX), s.line), Ev2::Submit(n)));
            }
            for (n, s) in ft.syncs.iter().enumerate() {
                evs.push(((s.seq.unwrap_or(u64::MAX), s.line), Ev2::Sync(n)));
            }
            evs.sort_by_key(|e| e.0);
            let mut placed: HashMap<u64, usize> = HashMap::new();
            let wait = |ir: &mut Ir,
                        signals: &HashMap<u64, Vec<(u64, [u64; 3])>>,
                        qvc: &mut [[u64; 3]; 3],
                        slot: usize,
                        fence: u64,
                        v: u64| {
                match signals
                    .get(&fence)
                    .and_then(|sv| sv.iter().find(|(val, _)| *val >= v))
                {
                    Some((_, svc)) => {
                        for k in 0..3 {
                            qvc[slot][k] = qvc[slot][k].max(svc[k]);
                        }
                    }
                    None => ir.warnings.push(format!(
                        "frame {}: wait on fence {fence} >= {v} with no earlier signal (ignored)",
                        ft.f
                    )),
                }
            };
            let push_node = |ir: &mut Ir,
                             mut n: Node,
                             slot: usize,
                             qpos: &mut [u64; 3],
                             qvc: &mut [[u64; 3]; 3],
                             sub: Option<usize>| {
                qpos[slot] += 1;
                qvc[slot][slot] = qpos[slot];
                n.id = ir.nodes.len();
                n.pos = qpos[slot];
                n.vc = qvc[slot];
                n.submit = sub;
                ir.nodes.push(n);
            };
            let emit_list = |ir: &mut Ir,
                             q: Queue,
                             l: u64,
                             sub: Option<usize>,
                             qpos: &mut [u64; 3],
                             qvc: &mut [[u64; 3]; 3],
                             placed: &mut HashMap<u64, usize>| {
                if placed.contains_key(&l) {
                    ir.warnings.push(format!(
                        "frame {}: list {l} submitted again; its commands are placed once",
                        ft.f
                    ));
                    return;
                }
                placed.insert(l, sub.unwrap_or(usize::MAX));
                let slot = q.slot().min(2);
                let Some(cmds) = by_list.get(&l) else { return };
                for c in cmds {
                    push_node(ir, node_from(c, 0, fi, q, has_wf), slot, qpos, qvc, sub);
                }
            };
            for (_, e) in &evs {
                match *e {
                    Ev2::Submit(n) => {
                        let s = &ft.submits[n];
                        let q = s.q.unwrap_or(Queue::Direct);
                        let slot = q.slot().min(2);
                        for &(fence, v) in &s.waits {
                            wait(&mut ir, &signals, &mut qvc, slot, fence, v);
                        }
                        for &l in &s.lists {
                            if s.untaped.contains(&l) {
                                continue;
                            }
                            emit_list(&mut ir, q, l, Some(n), &mut qpos, &mut qvc, &mut placed);
                        }
                        for &l in &s.untaped {
                            // Not on tape: anything could be read or written.
                            let n2 = Node {
                                frame: fi,
                                q: Some(q),
                                kind: "untaped".into(),
                                class: Some(Class::Other),
                                list: l,
                                u: true,
                                ..Node::default()
                            };
                            push_node(&mut ir, n2, slot, &mut qpos, &mut qvc, Some(n));
                            placed.insert(l, n);
                        }
                        for &(fence, v) in &s.signals {
                            signals.entry(fence).or_default().push((v, qvc[slot]));
                        }
                    }
                    Ev2::Sync(n) => {
                        let s = &ft.syncs[n];
                        let slot = s.q.unwrap_or(Queue::Direct).slot().min(2);
                        if s.wait {
                            wait(&mut ir, &signals, &mut qvc, slot, s.fence, s.v);
                        } else {
                            signals.entry(s.fence).or_default().push((s.v, qvc[slot]));
                        }
                    }
                }
            }
            let mut unsubmitted = 0;
            for &l in &list_order {
                if !placed.contains_key(&l) {
                    unsubmitted += 1;
                    let q = list_q
                        .get(&l)
                        .copied()
                        .or(by_list[&l][0].q)
                        .unwrap_or(Queue::Direct);
                    emit_list(&mut ir, q, l, None, &mut qpos, &mut qvc, &mut placed);
                }
            }
            if unsubmitted > 0 && !ft.submits.is_empty() {
                ir.warnings.push(format!(
                    "frame {}: {unsubmitted} lists recorded but not submitted in this tape; placed after the submissions, in tape order",
                    ft.f
                ));
            }
            let present = ir.nodes.len();
            let mut pspans = ft.presents.clone();
            pspans.extend(tape.present.iter().copied());
            ir.nodes.push(Node {
                id: present,
                frame: fi,
                q: Some(Queue::Host),
                kind: "present".into(),
                class: Some(Class::Present),
                r: pspans,
                ..Node::default()
            });
            ir.frames.push(FrameInfo {
                f: ft.f,
                cpu_ms: ft.cpu_ms,
                first,
                end: ir.nodes.len(),
                host,
                present,
                submits: ft.submits.len(),
            });
            if ft.unmatched_oh > 0 {
                ir.warnings.push(format!(
                    "frame {}: {} oh lines name no command",
                    ft.f, ft.unmatched_oh
                ));
            }
            if ft.unknown_lines > 0 {
                ir.warnings.push(format!(
                    "frame {}: {} lines of unknown type skipped",
                    ft.f, ft.unknown_lines
                ));
            }
        }
        ir.dataflow();
        ir
    }

    /// Computes `rd`, `wd`, `unk_before`, the edges and the races.
    fn dataflow(&mut self) {
        let mut lastw: SpanMap<u32> = SpanMap::new();
        let mut readers: SpanMap<Vec<u32>> = SpanMap::new();
        let mut since_unknown: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut last_unknown: Option<usize> = None;
        let mut acc: HashMap<(u32, u32, Dep), u64> = HashMap::new();
        let n = self.nodes.len();
        let mut cur_frame = usize::MAX;
        for id in 0..n {
            let node = &self.nodes[id];
            if node.frame != cur_frame {
                // Readers older than the previous frame only give WAR edges
                // across two or more frames, which no analysis uses: drop them.
                cur_frame = node.frame;
                let keep = cur_frame.saturating_sub(1);
                let nodes = &self.nodes;
                readers.retain(|v| {
                    v.retain(|&r| nodes[r as usize].frame >= keep);
                    !v.is_empty()
                });
            }
            let node = &self.nodes[id];
            let mut rd = Vec::new();
            let mut wd = Vec::new();
            let mut mine: Vec<u32> = Vec::new();
            for (ri, &(s, e)) in node.r.iter().enumerate() {
                lastw.query_gaps(s, e, |a, b, w| {
                    let ev = w.map_or(Ev::Pre, |&w| Ev::Node(w as usize));
                    rd.push(Piece {
                        s: a,
                        e: b,
                        ev,
                        ri: ri as u32,
                    });
                    if let Some(&w) = w {
                        if w as usize != id {
                            *acc.entry((w, id as u32, Dep::Raw)).or_default() += b - a;
                            mine.push(w);
                        }
                    }
                });
            }
            for (wi, &(s, e)) in node.w.iter().enumerate() {
                lastw.query_gaps(s, e, |a, b, w| {
                    let ev = w.map_or(Ev::Pre, |&w| Ev::Node(w as usize));
                    wd.push(Piece {
                        s: a,
                        e: b,
                        ev,
                        ri: wi as u32,
                    });
                    if let Some(&w) = w {
                        if w as usize != id {
                            *acc.entry((w, id as u32, Dep::Waw)).or_default() += b - a;
                            mine.push(w);
                        }
                    }
                });
                readers.query(s, e, |a, b, rs| {
                    for &r in rs {
                        if r as usize != id {
                            *acc.entry((r, id as u32, Dep::War)).or_default() += b - a;
                            mine.push(r);
                        }
                    }
                });
            }
            let unknown = node.u;
            let r = node.r.clone();
            let w = node.w.clone();
            let class = node.class();
            {
                let node = &mut self.nodes[id];
                node.rd = rd;
                node.wprior = wd;
                node.unk_before = last_unknown;
            }
            if class == Class::Barrier {
                continue;
            }
            if let Some(u) = last_unknown {
                acc.entry((u as u32, id as u32, Dep::Unknown)).or_default();
            }
            // The frontier since the last unknown access keeps only nodes with
            // no successor yet: every other one reaches a frontier node, so an
            // unknown access ordered after the frontier is after all of them.
            if unknown {
                let mut f: Vec<u32> = since_unknown.drain().collect();
                f.sort_unstable();
                for p in f {
                    acc.entry((p, id as u32, Dep::Unknown)).or_default();
                }
                last_unknown = Some(id);
            } else {
                for p in &mine {
                    since_unknown.remove(p);
                }
                since_unknown.insert(id as u32);
            }
            for &(s, e) in &r {
                readers.update(s, e, |v| {
                    let mut v = v.cloned().unwrap_or_default();
                    if v.last() != Some(&(id as u32)) {
                        v.push(id as u32);
                    }
                    Some(v)
                });
            }
            for &(s, e) in &w {
                lastw.assign(s, e, id as u32);
                readers.remove(s, e);
            }
        }
        let mut edges: Vec<Edge> = acc
            .into_iter()
            .map(|((f, t, d), bytes)| Edge {
                from: f as usize,
                to: t as usize,
                dep: d,
                bytes,
                cross_frame: self.nodes[f as usize].frame != self.nodes[t as usize].frame,
            })
            .collect();
        edges.sort_by_key(|e| (e.to, e.from, e.dep));
        // Several kinds between one pair: keep each (they carry different bytes).
        let mut races = Vec::new();
        for e in &edges {
            if !self.happens_before(e.from, e.to) {
                if e.dep == Dep::Unknown {
                    self.unknown_races += 1;
                } else {
                    races.push((e.from, e.to));
                }
            }
        }
        races.sort();
        races.dedup();
        self.races = races;
        self.preds = vec![Vec::new(); n];
        self.succs = vec![Vec::new(); n];
        for (k, e) in edges.iter().enumerate() {
            self.preds[e.to].push(k as u32);
            self.succs[e.from].push(k as u32);
        }
        self.edges = edges;
    }

    /// Whether `to` is ordered after `from` by the raster pipeline alone:
    /// both draws or target clears on one queue, and every byte `from`
    /// writes is a render/depth target `to` draws into (no barrier needed
    /// between them, and they belong to one pass).
    pub fn raster_ordered(&self, from: usize, to: usize) -> bool {
        let (a, b) = (&self.nodes[from], &self.nodes[to]);
        let rasterish = |n: &Node| {
            n.class() == Class::Draw
                || (n.class() == Class::Clear && (n.kind == "clear_rtv" || n.kind == "clear_dsv"))
        };
        if !rasterish(a) || b.class() != Class::Draw || a.queue() != b.queue() || a.w.is_empty() {
            return false;
        }
        let mut targets = SpanSet::from_spans(&b.rt);
        if let Some(d) = b.ds {
            targets.insert(d.0, d.1);
        }
        a.w.iter().all(|&(s, e)| targets.missing(s, e).is_empty())
    }

    /// Short description of a node for evidence strings.
    pub fn describe(&self, id: usize) -> String {
        let n = &self.nodes[id];
        match n.class() {
            Class::Host => format!("cpu-writes@frame{}", self.frames[n.frame].f),
            Class::Present => format!("present@frame{}", self.frames[n.frame].f),
            _ => format!(
                "#{id}(f{} {} l{} i{} {} {})",
                self.frames[n.frame].f,
                n.queue().name(),
                n.list,
                n.i,
                n.kind,
                n.progs.join("+")
            ),
        }
    }

    pub fn ev_describe(&self, ev: Ev) -> String {
        match ev {
            Ev::Pre => "pre-capture".into(),
            Ev::Node(n) => self.describe(n),
        }
    }
}
