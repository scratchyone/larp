//! The symbolic D3D12 command list that checks `LARP_OPT_DRAW_BATCH`.
//!
//! [`Model`] stands in for the host list behind [`RootSink`]: it keeps the
//! root arguments of both bind points the way the D3D12 runtime defines
//! them, checks every command signature against the rules of the
//! `ExecuteIndirect` specification (`IndirectDrawing.md`, "Validation"),
//! reads every indirect record out of an argument buffer of exactly the
//! size the batch asked for (a read past it is an error), interprets them
//! as the runtime's pseudo-code does, and after each call applies "State
//! leakage" adversarially: the dwords a signature set become 0, the rest of
//! that block of constants undefined, and every root view it set null.
//!
//! The random scenarios drive [`Sent`] exactly as the binds do (stage,
//! commit, send on a table change, on another kind or pipeline, at the
//! cap and at the end) and check, for every draw, that what it ran with
//! equals what the same draws recorded one by one ran with; and, after
//! every scenario, that each root argument [`Sent`] still holds as known is
//! what the list has (the cache never lets a bind skip an argument the
//! call reset).

use std::cell::{Cell, RefCell};

use super::{
    Arg, BATCH_CAP, BatchEntry, DrawBatch, MeshSource, RootSink, Sent, Why, mesh_candidate, pack_batch_records, plan_batch,
};
use crate::host::{BatchArg, BatchKind};

/// A root parameter as the root signature declares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decl {
    Constants(u32),
    Cbv,
    Srv,
    Uav,
    Table,
}

/// A root parameter as the list has it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Slot {
    /// Nothing set since the root signature was.
    Unset,
    /// The dwords, `None` where undefined.
    Constants(Vec<Option<u32>>),
    /// A root view: its kind ([`Arg::RtasSrv`] as [`Arg::Srv`]) and address.
    View(Arg, u64),
    Table(u64),
}

/// A draw or dispatch the card runs: its kind, its action arguments and the
/// root arguments of its bind point then.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Ran {
    kind: BatchKind,
    args: Vec<u32>,
    roots: Vec<Slot>,
}

struct Model {
    layout: [Vec<Decl>; 2],
    roots: RefCell<[Vec<Slot>; 2]>,
    ran: RefCell<Vec<Ran>>,
    errors: RefCell<Vec<String>>,
    /// `ExecuteIndirect` calls, and the records they ran.
    calls: Cell<usize>,
    records: Cell<usize>,
    /// No signature or argument memory to be had: every batch goes direct.
    refuse: bool,
    seq: Cell<u64>,
}

impl Model {
    fn new(layout: [Vec<Decl>; 2], refuse: bool) -> Self {
        let roots = [
            vec![Slot::Unset; layout[0].len()],
            vec![Slot::Unset; layout[1].len()],
        ];
        Model {
            layout,
            roots: RefCell::new(roots),
            ran: RefCell::default(),
            errors: RefCell::default(),
            calls: Cell::new(0),
            records: Cell::new(0),
            refuse,
            seq: Cell::new(0),
        }
    }

    fn error(&self, e: String) {
        self.errors.borrow_mut().push(e);
    }

    fn decl(&self, compute: bool, param: u32) -> Option<Decl> {
        self.layout[usize::from(compute)]
            .get(param as usize)
            .copied()
    }

    fn put_constants(&self, compute: bool, param: u32, words: &[u32], offset: u32) {
        let Some(Decl::Constants(n)) = self.decl(compute, param) else {
            self.error(format!(
                "root constants at param {param} (compute {compute}), declared {:?}",
                self.decl(compute, param)
            ));
            return;
        };
        if words.is_empty() || offset as usize + words.len() > n as usize {
            self.error(format!(
                "root constants at param {param}: {} words at {offset} of {n}",
                words.len()
            ));
            return;
        }
        let mut roots = self.roots.borrow_mut();
        let slot = &mut roots[usize::from(compute)][param as usize];
        if !matches!(slot, Slot::Constants(_)) {
            *slot = Slot::Constants(vec![None; n as usize]);
        }
        if let Slot::Constants(w) = slot {
            for (i, &v) in words.iter().enumerate() {
                w[offset as usize + i] = Some(v);
            }
        }
    }

    fn put_view(&self, compute: bool, param: u32, kind: Arg, value: u64) {
        let (want, slot) = match kind {
            Arg::Srv | Arg::RtasSrv => (Decl::Srv, Slot::View(Arg::Srv, value)),
            Arg::Cbv => (Decl::Cbv, Slot::View(Arg::Cbv, value)),
            Arg::Uav => (Decl::Uav, Slot::View(Arg::Uav, value)),
            Arg::Table => (Decl::Table, Slot::Table(value)),
            Arg::Constants => {
                self.error(format!("constants set as a view at param {param}"));
                return;
            }
        };
        if self.decl(compute, param) != Some(want) {
            self.error(format!(
                "{kind:?} at param {param} (compute {compute}), declared {:?}",
                self.decl(compute, param)
            ));
            return;
        }
        self.roots.borrow_mut()[usize::from(compute)][param as usize] = slot;
    }

    fn run(&self, kind: BatchKind, args: &[u32]) {
        let roots = self.roots.borrow()[usize::from(kind.compute())].clone();
        self.ran.borrow_mut().push(Ran {
            kind,
            args: args.to_vec(),
            roots,
        });
    }

    /// The `CreateCommandSignature` rules of the specification for one
    /// batch's arguments and action: the record's size, or an error.
    fn check_signature(
        &self,
        kind: BatchKind,
        args: &[BatchArg],
        stride: u32,
    ) -> Result<u32, String> {
        let compute = kind.compute();
        let mut last: Option<u32> = None;
        let mut size = 0u32;
        for &a in args {
            let (param, bytes) = match a {
                BatchArg::Constant {
                    param,
                    dest_offset,
                    count,
                } => {
                    let Some(Decl::Constants(n)) = self.decl(compute, param) else {
                        return Err(format!(
                            "constant argument at param {param}, declared {:?}",
                            self.decl(compute, param)
                        ));
                    };
                    if count == 0 {
                        return Err(format!("Num32BitValuesToSet 0 at param {param}"));
                    }
                    if dest_offset + count > n {
                        return Err(format!(
                            "constants {dest_offset}+{count} past the {n} of param {param}"
                        ));
                    }
                    (param, 4 * count)
                }
                BatchArg::Cbv { param } | BatchArg::Srv { param } | BatchArg::Uav { param } => {
                    let want = match a {
                        BatchArg::Cbv { .. } => Decl::Cbv,
                        BatchArg::Srv { .. } => Decl::Srv,
                        _ => Decl::Uav,
                    };
                    if self.decl(compute, param) != Some(want) {
                        return Err(format!(
                            "{a:?} at param {param}, declared {:?}",
                            self.decl(compute, param)
                        ));
                    }
                    (param, 8)
                }
            };
            // Sorted from the smallest root parameter index to the largest,
            // each defined no more than once.
            if last.is_some_and(|l| param <= l) {
                return Err(format!(
                    "root parameter {param} after {last:?}: not strictly ascending"
                ));
            }
            last = Some(param);
            size += bytes;
        }
        // Exactly one action, last.
        size += 4 * kind.action_words() as u32;
        if stride % 4 != 0 {
            return Err(format!("ByteStride {stride} not on 4 bytes"));
        }
        if stride < size {
            return Err(format!(
                "ByteStride {stride} smaller than the {size} bytes of a record"
            ));
        }
        Ok(size)
    }
}

impl RootSink for Model {
    fn sink_id(&self) -> u64 {
        7
    }

    fn inline_seq(&self) -> u64 {
        self.seq.get()
    }

    unsafe fn root_constants(&self, compute: bool, param: u32, words: &[u32], offset: u32) {
        self.put_constants(compute, param, words, offset);
    }

    unsafe fn root_argument(&self, compute: bool, param: u32, kind: Arg, value: u64) {
        self.put_view(compute, param, kind, value);
    }

    unsafe fn action(&self, kind: BatchKind, args: &[u32; 5], source: Option<&MeshSource>) {
        if let Some(MeshSource::Model(words)) = source {
            let start = args[0] as usize / 4;
            self.run(kind, &words[start..start + 3]);
        } else {
            self.run(kind, &args[..kind.action_words()]);
        }
    }

    unsafe fn execute_batch(
        &self,
        batch: &DrawBatch,
        kind: BatchKind,
        args: &[BatchArg],
        stride: u32,
        count: u32,
        fill: &mut dyn FnMut(&mut [u8]),
    ) -> bool {
        if self.refuse {
            return false;
        }
        if let Err(e) = self.check_signature(kind, args, stride) {
            self.error(format!("command signature refused: {e}"));
            return false;
        }
        if count == 0 || count as usize > BATCH_CAP {
            self.error(format!("ExecuteIndirect of {count} records"));
        }
        // The argument memory is exactly what was asked for: every byte of it
        // written, the same whatever it held before.
        let len = stride as usize * count as usize;
        let mut buffer = vec![0xa5u8; len];
        fill(&mut buffer);
        let mut again = vec![0x5au8; len];
        fill(&mut again);
        if buffer != again {
            self.error("the records leave bytes of the argument memory unwritten".to_owned());
        }
        if let Some(MeshSource::Model(words)) = &batch.source {
            for record in buffer.chunks_exact_mut(stride as usize) {
                let tail = &mut record[stride as usize - 12..];
                let offset = u32::from_le_bytes(tail[..4].try_into().unwrap()) as usize;
                assert_eq!(offset % 4, 0);
                for (dst, word) in tail.chunks_exact_mut(4).zip(&words[offset / 4..offset / 4 + 3]) {
                    dst.copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        let compute = kind.compute();
        let read = |at: usize, n: usize| -> Option<Vec<u32>> {
            let bytes = buffer.get(at..at + 4 * n)?;
            Some(
                bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
                    .collect(),
            )
        };
        for i in 0..count as usize {
            let mut at = i * stride as usize;
            for &a in args {
                match a {
                    BatchArg::Constant {
                        param,
                        dest_offset,
                        count,
                    } => {
                        let Some(words) = read(at, count as usize) else {
                            self.error(format!(
                                "record {i}: constants read past the argument buffer"
                            ));
                            return true;
                        };
                        self.put_constants(compute, param, &words, dest_offset);
                        at += 4 * count as usize;
                    }
                    BatchArg::Cbv { param } | BatchArg::Srv { param } | BatchArg::Uav { param } => {
                        let Some(w) = read(at, 2) else {
                            self.error(format!(
                                "record {i}: a root view read past the argument buffer"
                            ));
                            return true;
                        };
                        let value = u64::from(w[0]) | u64::from(w[1]) << 32;
                        let kind = match a {
                            BatchArg::Cbv { .. } => Arg::Cbv,
                            BatchArg::Srv { .. } => Arg::Srv,
                            _ => Arg::Uav,
                        };
                        if kind == Arg::Cbv && value % 256 != 0 {
                            self.error(format!(
                                "record {i}: a root CBV at {value:#x}, off 256 bytes"
                            ));
                        }
                        self.put_view(compute, param, kind, value);
                        at += 8;
                    }
                }
            }
            let Some(action) = read(at, kind.action_words()) else {
                self.error(format!(
                    "record {i}: the action read past the argument buffer"
                ));
                return true;
            };
            self.run(kind, &action);
            self.records.set(self.records.get() + 1);
        }
        // State leakage, at its most adversarial: what the signature set is
        // 0 (constants) or null (views); the other words of a block it set
        // part of are not known.
        let mut roots = self.roots.borrow_mut();
        for &a in args {
            match a {
                BatchArg::Constant {
                    param,
                    dest_offset,
                    count,
                } => {
                    if let Slot::Constants(w) = &mut roots[usize::from(compute)][param as usize] {
                        for (k, word) in w.iter_mut().enumerate() {
                            let set =
                                k >= dest_offset as usize && k < (dest_offset + count) as usize;
                            *word = if set { Some(0) } else { None };
                        }
                    }
                }
                BatchArg::Cbv { param } => {
                    roots[usize::from(compute)][param as usize] = Slot::View(Arg::Cbv, 0)
                }
                BatchArg::Srv { param } => {
                    roots[usize::from(compute)][param as usize] = Slot::View(Arg::Srv, 0)
                }
                BatchArg::Uav { param } => {
                    roots[usize::from(compute)][param as usize] = Slot::View(Arg::Uav, 0)
                }
            }
        }
        self.calls.set(self.calls.get() + 1);
        true
    }

    fn gpu_work(&self) {
        self.seq.set(self.seq.get() + 1);
    }

    fn breadcrumb(&self, what: &dyn Fn() -> String) {
        assert!(!what().is_empty());
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

/// One root argument a bind sends.
#[derive(Clone, Debug)]
enum Op {
    Constants(u32, Vec<u32>),
    View(u32, Arg, u64),
}

impl Op {
    fn param(&self) -> u32 {
        match self {
            Op::Constants(p, _) | Op::View(p, _, _) => *p,
        }
    }
}

/// A title draw as its bind leaves it: its kind and pipeline, the root
/// arguments its stages read (in the order the bind sends them), and the
/// action's arguments.
#[derive(Clone, Debug)]
struct Draw {
    kind: BatchKind,
    pso: usize,
    ops: Vec<Op>,
    args: [u32; 5],
}

fn address(rng: &mut Rng, decl: Decl, misaligned: bool) -> u64 {
    let base = 0x1_0000_0000 + (rng.below(1 << 20) << 8);
    match decl {
        Decl::Cbv if misaligned => base + 16,
        Decl::Cbv => base,
        Decl::Table => 0x8000_0000 + rng.below(64) * 32,
        _ => base + rng.below(64) * 4,
    }
}

fn layout(rng: &mut Rng) -> Vec<Decl> {
    (0..1 + rng.below(9))
        .map(|_| match rng.below(5) {
            0 | 1 => Decl::Constants(1 + rng.below(16) as u32),
            2 => Decl::Cbv,
            3 => Decl::Srv,
            _ if rng.chance(50) => Decl::Uav,
            _ => Decl::Table,
        })
        .collect()
}

/// A scenario: two root signatures' layouts, the arguments set before the
/// draws, and the draws.
struct Scenario {
    layout: [Vec<Decl>; 2],
    before: Vec<(bool, Op)>,
    draws: Vec<Draw>,
}

fn scenario(rng: &mut Rng) -> Scenario {
    let layout = [layout(rng), layout(rng)];
    // Three pipelines a bind point, each reading some of its parameters.
    let used: Vec<Vec<Vec<u32>>> = (0..2)
        .map(|c| {
            (0..3)
                .map(|_| {
                    let n = layout[c].len() as u32;
                    let mut ps: Vec<u32> = (0..n).filter(|_| rng.chance(75)).collect();
                    if ps.is_empty() {
                        ps.push(rng.below(u64::from(n)) as u32);
                    }
                    ps
                })
                .collect()
        })
        .collect();
    let value = |rng: &mut Rng, c: usize, p: u32, misaligned: bool| -> Op {
        match layout[c][p as usize] {
            Decl::Constants(n) => {
                Op::Constants(p, (0..n).map(|_| rng.below(1 << 31) as u32).collect())
            }
            d => {
                let kind = match d {
                    Decl::Cbv => Arg::Cbv,
                    Decl::Srv => Arg::Srv,
                    Decl::Uav => Arg::Uav,
                    _ => Arg::Table,
                };
                Op::View(p, kind, address(rng, d, misaligned))
            }
        }
    };
    let mut before = Vec::new();
    for c in 0..2 {
        for p in 0..layout[c].len() as u32 {
            if rng.chance(50) {
                before.push((c == 1, value(rng, c, p, false)));
            }
        }
    }
    // How often each parameter changes from draw to draw.
    let vary: Vec<Vec<u64>> = (0..2)
        .map(|c| {
            layout[c]
                .iter()
                .map(|d| {
                    if *d == Decl::Table {
                        rng.below(8)
                    } else {
                        [0, 5, 50, 100][rng.below(4) as usize]
                    }
                })
                .collect()
        })
        .collect();
    let misaligned = rng.chance(10);
    let mut last: Vec<Vec<Option<Op>>> = (0..2).map(|c| vec![None; layout[c].len()]).collect();
    let mut draws = Vec::new();
    let mut kind = BatchKind::DispatchMesh;
    let mut pso = 0usize;
    for _ in 0..1 + rng.below(700) {
        if draws.is_empty() || rng.chance(8) {
            kind = [
                BatchKind::DispatchMesh,
                BatchKind::Dispatch,
                BatchKind::Draw,
                BatchKind::DrawIndexed,
            ][rng.below(4) as usize];
        }
        if draws.is_empty() || rng.chance(5) {
            pso = rng.below(3) as usize;
        }
        let c = usize::from(kind.compute());
        let mut ops = Vec::new();
        for &p in &used[c][pso] {
            let keep = last[c][p as usize]
                .clone()
                .filter(|_| !rng.chance(vary[c][p as usize]));
            let op = match keep {
                Some(op) => op,
                None => {
                    // A block of constants that changes in a word or two.
                    let off = misaligned && rng.chance(20);
                    let fresh = value(rng, c, p, off);
                    match (&last[c][p as usize], fresh) {
                        (Some(Op::Constants(_, old)), Op::Constants(_, new)) if rng.chance(60) => {
                            let mut w = old.clone();
                            let k = rng.below(w.len() as u64) as usize;
                            w[k] = new[k];
                            Op::Constants(p, w)
                        }
                        (_, fresh) => fresh,
                    }
                }
            };
            last[c][p as usize] = Some(op.clone());
            ops.push(op);
        }
        // The bind's order: no matter to the list.
        if rng.chance(30) {
            ops.reverse();
        }
        let args: [u32; 5] = std::array::from_fn(|_| rng.below(1 << 16) as u32);
        let args = match kind {
            BatchKind::DispatchMesh => [args[0], 1, 1, 0, 0],
            BatchKind::Dispatch => [args[0], args[1], args[2], 0, 0],
            BatchKind::Draw => [args[0], args[1], args[2], args[3], 0],
            BatchKind::DrawIndexed => [
                args[0],
                args[1],
                args[2],
                (-(args[3] as i32)) as u32,
                args[4],
            ],
        };
        draws.push(Draw {
            kind,
            pso: c * 3 + pso,
            ops,
            args,
        });
    }
    Scenario {
        layout,
        before,
        draws,
    }
}

/// The draws recorded one by one, every argument set as it comes: what the
/// card runs without batches.
fn reference(s: &Scenario) -> Model {
    let m = Model::new(s.layout.clone(), false);
    for (compute, op) in &s.before {
        apply(&m, *compute, op);
    }
    for d in &s.draws {
        for op in &d.ops {
            apply(&m, d.kind.compute(), op);
        }
        m.run(d.kind, &d.args[..d.kind.action_words()]);
    }
    m
}

fn apply(m: &Model, compute: bool, op: &Op) {
    match op {
        Op::Constants(p, w) => m.put_constants(compute, *p, w, 0),
        Op::View(p, kind, v) => m.put_view(compute, *p, *kind, *v),
    }
}

/// The draws through [`Sent`] as the binds send them with batching on.
fn batched(s: &Scenario, refuse: bool) -> (Model, Sent) {
    let m = Model::new(s.layout.clone(), refuse);
    let mut sent = Sent::default();
    sent.begin(false);
    sent.begin(true);
    let name: std::sync::Arc<str> = "model".into();
    for (compute, op) in &s.before {
        send(&mut sent, &m, *compute, op);
    }
    for d in &s.draws {
        // The bind sends the held draws first when the pipeline, the bind
        // point or the kind differ (`State::bind`, `State::hold_graphics`);
        // `Sent::commit_staged` checks again.
        if sent.has_batch() && sent.batch.pso != d.pso && d.pso % 2 == 0 {
            sent.flush_batch(&m, Why::Pipeline);
        }
        sent.begin_capture();
        for op in &d.ops {
            send(&mut sent, &m, d.kind.compute(), op);
        }
        sent.commit_staged(&m, d.kind, d.pso, None, &name, d.args);
    }
    sent.flush_batch(&m, Why::Close);
    (m, sent)
}

fn send(sent: &mut Sent, m: &Model, compute: bool, op: &Op) {
    // SAFETY: the model checks every argument against its layout.
    unsafe {
        match op {
            Op::Constants(p, w) => sent.constants(m, compute, *p, w),
            Op::View(p, kind, v) => sent.set(m, compute, *p, *kind, *v),
        }
    }
}

/// What a draw reads: the root arguments of its pipeline.
fn read_by(d: &Draw, roots: &[Slot]) -> Vec<(u32, Slot)> {
    d.ops
        .iter()
        .map(|op| (op.param(), roots[op.param() as usize].clone()))
        .collect()
}

fn defined(slot: &Slot) -> bool {
    match slot {
        Slot::Unset => false,
        Slot::Constants(w) => w.iter().all(Option::is_some),
        Slot::View(_, v) | Slot::Table(v) => *v != 0,
    }
}

/// Every root argument [`Sent`] holds as known is what the list has.
fn cache_holds(sent: &Sent, m: &Model) -> Result<(), String> {
    let roots = m.roots.borrow();
    for c in 0..2 {
        for (p, had) in sent.had[c].iter().enumerate() {
            if had.kind == 0 {
                continue;
            }
            let Some(slot) = roots[c].get(p) else {
                return Err(format!(
                    "known param {p} (compute {}) past the layout",
                    c == 1
                ));
            };
            let holds = match slot {
                Slot::Constants(w) => {
                    had.kind == Arg::Constants as u8
                        && w.len() == had.words.len()
                        && w.iter().zip(&had.words).all(|(a, b)| *a == Some(*b))
                }
                Slot::View(kind, v) => {
                    let had_kind = if had.kind == Arg::RtasSrv as u8 {
                        Arg::Srv as u8
                    } else {
                        had.kind
                    };
                    had_kind == *kind as u8 && had.value == *v
                }
                Slot::Table(v) => had.kind == Arg::Table as u8 && had.value == *v,
                Slot::Unset => false,
            };
            if !holds {
                return Err(format!(
                    "param {p} (compute {}): known as kind {} {:#x} {:?}, the list has {slot:?}",
                    c == 1,
                    had.kind,
                    had.value,
                    had.words
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn batches_run_every_draw_with_the_root_arguments_of_the_draws_one_by_one() {
    let mut rng = Rng(0x5eed_d3d1_2e1e_c7u64);
    let (mut calls, mut records, mut direct, mut draws) = (0, 0, 0, 0);
    for case in 0..1500 {
        let s = scenario(&mut rng);
        let refuse = rng.chance(8);
        let want = reference(&s);
        assert!(
            want.errors.borrow().is_empty(),
            "case {case}: the reference broke the layout: {:?}",
            want.errors.borrow()
        );
        let (got, mut sent) = batched(&s, refuse);
        assert!(
            got.errors.borrow().is_empty(),
            "case {case}: {:?}",
            got.errors.borrow()
        );
        let (want_ran, got_ran) = (want.ran.borrow(), got.ran.borrow());
        assert_eq!(got_ran.len(), s.draws.len(), "case {case}: draws run");
        for (i, d) in s.draws.iter().enumerate() {
            let (w, g) = (&want_ran[i], &got_ran[i]);
            assert_eq!(
                (g.kind, &g.args),
                (w.kind, &w.args),
                "case {case}, draw {i}: another draw ran"
            );
            let (w_read, g_read) = (read_by(d, &w.roots), read_by(d, &g.roots));
            assert!(
                w_read.iter().all(|(_, s)| defined(s)),
                "case {case}, draw {i}: the reference reads undefined {w_read:?}"
            );
            assert_eq!(
                g_read, w_read,
                "case {case}, draw {i} ({:?}): ran with other root arguments",
                d.kind
            );
        }
        if let Err(e) = cache_holds(&sent, &got) {
            panic!("case {case}: after the batches: {e}");
        }
        // The next bind after the batches, as unbatched code sends it: the
        // draw runs with what it sets, whatever the calls reset.
        if let Some(d) = s.draws.last() {
            for op in &d.ops {
                send(&mut sent, &got, d.kind.compute(), op);
                apply(&want, d.kind.compute(), op);
            }
            let after = |m: &Model| read_by(d, &m.roots.borrow()[usize::from(d.kind.compute())]);
            assert_eq!(
                after(&got),
                after(&want),
                "case {case}: the bind after the batches"
            );
            assert!(
                got.errors.borrow().is_empty(),
                "case {case}: {:?}",
                got.errors.borrow()
            );
            cache_holds(&sent, &got)
                .unwrap_or_else(|e| panic!("case {case}: after the next bind: {e}"));
        }
        calls += got.calls.get();
        records += got.records.get();
        direct += s.draws.len() - got.records.get();
        draws += s.draws.len();
        assert!(!sent.has_batch() && !sent.capturing);
    }
    // The scenarios reach both ways of sending (with this seed: about 19k
    // calls holding 170k of 535k draws, the rest sent one by one).
    assert!(
        calls > 10_000 && records > draws / 4 && direct > draws / 4,
        "calls {calls}, records {records}, direct {direct} of {draws}"
    );
}

/// The command signature of a plan, checked by the model's rules, for
/// every kind, with root views at the parameters around constants.
#[test]
fn plans_keep_the_signature_rules_and_pack_records_that_end_in_the_buffer() {
    let layout = vec![
        Decl::Constants(4),
        Decl::Srv,
        Decl::Cbv,
        Decl::Constants(2),
        Decl::Constants(2),
        Decl::Cbv,
    ];
    for kind in [
        BatchKind::DispatchMesh,
        BatchKind::Dispatch,
        BatchKind::Draw,
        BatchKind::DrawIndexed,
    ] {
        let mut batch = DrawBatch::default();
        // Params 0 (constants, one word varies), 3 (constants, the same), 4
        // (constants, both vary), 1 (SRV varies), 2 (CBV, the same), 5 (CBV varies).
        let draws: [([u32; 8], [u64; 3], [u32; 5]); 2] = [
            (
                [10, 20, 30, 40, 7, 8, 1, 2],
                [
                    0x1111_0000_2222_0000,
                    0x5555_0000_6666_0000,
                    0x7777_0000_8888_0000,
                ],
                [12, 1, 1, 9, 4],
            ),
            (
                [10, 99, 30, 40, 7, 8, 3, 4],
                [
                    0x3333_0000_4444_0000,
                    0x5555_0000_6666_0000,
                    0x9999_0000_aaaa_0000,
                ],
                [34, 2, 3, 7, 5],
            ),
        ];
        for (words, views, args) in draws {
            let (cs, wb, ds) = (
                batch.const_spans.len(),
                batch.const_words.len(),
                batch.descs.len(),
            );
            batch.const_words.extend_from_slice(&words);
            batch
                .const_spans
                .extend_from_slice(&[(0, wb, 4), (3, wb + 4, 2), (4, wb + 6, 2)]);
            batch.descs.extend_from_slice(&[
                (1, Arg::Srv, views[0]),
                (2, Arg::Cbv, views[1]),
                (5, Arg::Cbv, views[2]),
            ]);
            batch.draws.push(BatchEntry {
                const_span_start: cs,
                const_span_len: 3,
                desc_start: ds,
                desc_len: 3,
                args,
            });
        }
        let plan = plan_batch(&batch, kind).expect("a uniform batch");
        assert_eq!(
            plan.args,
            vec![
                BatchArg::Constant {
                    param: 0,
                    dest_offset: 0,
                    count: 4
                },
                BatchArg::Srv { param: 1 },
                BatchArg::Constant {
                    param: 4,
                    dest_offset: 0,
                    count: 2
                },
                BatchArg::Cbv { param: 5 },
            ],
            "{kind:?}: the varying arguments, whole blocks, in strictly ascending RootParameterIndex"
        );
        assert_eq!(plan.inv_descs, vec![(2, Arg::Cbv, 0x5555_0000_6666_0000)]);
        assert_eq!(plan.inv_consts, vec![(3, 4, 2)]);
        let m = Model::new([layout.clone(), layout.clone()], false);
        let size = m
            .check_signature(kind, &plan.args, plan.stride)
            .expect("the rules hold");
        assert_eq!(plan.stride, size, "{kind:?}: tightly packed");
        assert_eq!(plan.stride, 16 + 8 + 8 + 8 + 4 * kind.action_words() as u32);

        let mut buf = vec![0u8; plan.stride as usize * 2];
        pack_batch_records(&batch, &plan, kind, &mut buf);
        let u32_at = |off: usize| u32::from_ne_bytes(buf[off..off + 4].try_into().unwrap());
        let u64_at = |off: usize| u64::from_ne_bytes(buf[off..off + 8].try_into().unwrap());
        for (r, (words, views, args)) in draws.iter().enumerate() {
            let at = r * plan.stride as usize;
            assert_eq!(
                [u32_at(at), u32_at(at + 4), u32_at(at + 8), u32_at(at + 12)],
                words[..4]
            );
            assert_eq!(u64_at(at + 16), views[0]);
            assert_eq!([u32_at(at + 24), u32_at(at + 28)], words[6..8]);
            assert_eq!(u64_at(at + 32), views[2]);
            let action: Vec<u32> = (0..kind.action_words())
                .map(|k| u32_at(at + 40 + 4 * k))
                .collect();
            let want: Vec<u32> = match kind {
                BatchKind::DispatchMesh | BatchKind::Dispatch => args[..3].to_vec(),
                _ => args[..kind.action_words()].to_vec(),
            };
            assert_eq!(action, want, "{kind:?}: record {r}'s action");
        }

        // State leakage: every varying parameter forgotten, the others kept.
        let mut sent = Sent::default();
        for p in 0..=5u32 {
            let h = sent.at(kind.compute(), p);
            h.kind = Arg::Srv as u8;
            h.value = 0xdead_0000 + u64::from(p);
        }
        sent.invalidate_after_indirect(kind.compute(), &plan);
        for p in [0u32, 1, 4, 5] {
            assert_eq!(
                sent.at(kind.compute(), p).kind,
                0,
                "varying param {p} must be forgotten"
            );
        }
        for p in [2u32, 3] {
            assert_eq!(
                sent.at(kind.compute(), p).kind,
                Arg::Srv as u8,
                "invariant param {p} stays cached"
            );
        }
    }
}

/// A varying root CBV off 256 bytes, or a parameter staged twice, sends the
/// draws one by one; a batch whose draws share everything needs no root
/// signature in its command signature.
#[test]
fn plans_refuse_what_the_indirect_rules_refuse() {
    let entry = |i: usize, args: [u32; 5]| BatchEntry {
        const_span_start: i,
        const_span_len: 1,
        desc_start: i,
        desc_len: 1,
        args,
    };
    let mut batch = DrawBatch::default();
    batch.const_words.extend_from_slice(&[1, 1]);
    batch.const_spans.extend_from_slice(&[(0, 0, 1), (0, 1, 1)]);
    batch
        .descs
        .extend_from_slice(&[(1, Arg::Cbv, 0x1000), (1, Arg::Cbv, 0x1010)]);
    batch
        .draws
        .extend([entry(0, [1, 1, 1, 0, 0]), entry(1, [2, 1, 1, 0, 0])]);
    assert!(
        plan_batch(&batch, BatchKind::Dispatch).is_none(),
        "a varying CBV at 0x1010 is off 256 bytes"
    );
    batch.descs[1].2 = 0x1100;
    assert!(plan_batch(&batch, BatchKind::Dispatch).is_some());
    batch.descs[1].0 = 0;
    batch.descs[0].0 = 0;
    assert!(
        plan_batch(&batch, BatchKind::Dispatch).is_none(),
        "param 0 staged as constants and as a view"
    );

    let mut same = DrawBatch::default();
    same.const_words.extend_from_slice(&[42, 43, 42, 43]);
    same.const_spans.extend_from_slice(&[(0, 0, 2), (0, 2, 2)]);
    same.descs
        .extend_from_slice(&[(1, Arg::Srv, 0xaaaa_0000), (1, Arg::Srv, 0xaaaa_0000)]);
    same.draws
        .extend([entry(0, [8, 4, 1, 0, 0]), entry(1, [16, 2, 3, 0, 0])]);
    let plan = plan_batch(&same, BatchKind::Dispatch).expect("a batch that shares every argument");
    assert!(plan.args.is_empty() && plan.varying.is_empty());
    assert_eq!(plan.stride, 12);
    let mut buf = vec![0u8; 24];
    pack_batch_records(&same, &plan, BatchKind::Dispatch, &mut buf);
    let words: Vec<u32> = buf
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(words, [8, 4, 1, 16, 2, 3]);
}

/// Work recorded on the list while draws are held trips the order guard:
/// the held draws go out (late, but all of them) and batching turns off.
#[test]
fn work_recorded_between_held_draws_trips_the_order_guard() {
    use std::sync::atomic::Ordering;
    let layout = vec![Decl::Constants(1)];
    let m = Model::new([layout.clone(), layout], false);
    let mut sent = Sent::default();
    sent.begin(false);
    let name: std::sync::Arc<str> = "guard".into();
    let hold = |sent: &mut Sent, w: u32| {
        sent.begin_capture();
        // SAFETY: the model checks every argument.
        unsafe { sent.constants(&m, false, 0, &[w]) };
        sent.commit_staged(&m, BatchKind::DispatchMesh, 1, None, &name, [w, 1, 1, 0, 0]);
    };
    let tripped_before = super::BATCH_TRIPPED.load(Ordering::Relaxed);
    hold(&mut sent, 1);
    hold(&mut sent, 2);
    assert_eq!(sent.batch.draws.len(), 2, "nothing between them: both held");
    m.gpu_work();
    hold(&mut sent, 3);
    assert!(
        super::BATCH_TRIPPED.load(Ordering::Relaxed),
        "the guard trips"
    );
    assert_eq!(
        m.ran.borrow().len(),
        2,
        "the two held before the work went out"
    );
    sent.flush_batch(&m, Why::Close);
    let ran: Vec<u32> = m.ran.borrow().iter().map(|r| r.args[0]).collect();
    assert_eq!(ran, [1, 2, 3]);
    assert!(m.errors.borrow().is_empty(), "{:?}", m.errors.borrow());
    super::BATCH_TRIPPED.store(tripped_before, Ordering::Relaxed);
}

/// The cap: a run of more than [`BATCH_CAP`] draws goes out in calls of at
/// most that many, each record read inside its own buffer.
#[test]
fn long_runs_go_out_in_calls_of_at_most_the_cap() {
    let layout = vec![Decl::Constants(2), Decl::Srv];
    let m = Model::new([layout.clone(), layout], false);
    let mut sent = Sent::default();
    sent.begin(false);
    let name: std::sync::Arc<str> = "cap".into();
    let n = 2 * BATCH_CAP + 3;
    for i in 0..n as u32 {
        sent.begin_capture();
        // SAFETY: the model checks every argument.
        unsafe {
            sent.constants(&m, false, 0, &[i, 7]);
            sent.set(&m, false, 1, Arg::Srv, 0x4000_0000 + u64::from(i % 3) * 64);
        }
        sent.commit_staged(
            &m,
            BatchKind::DrawIndexed,
            1,
            None,
            &name,
            [3, 1, i, (-1i32) as u32, 0],
        );
    }
    sent.flush_batch(&m, Why::Close);
    assert!(m.errors.borrow().is_empty(), "{:?}", m.errors.borrow());
    assert_eq!(m.calls.get(), 3);
    assert_eq!(m.records.get(), n);
    let ran = m.ran.borrow();
    for (i, r) in ran.iter().enumerate() {
        assert_eq!(r.args, [3, 1, i as u32, u32::MAX, 0]);
        assert_eq!(r.roots[0], Slot::Constants(vec![Some(i as u32), Some(7)]));
        assert_eq!(
            r.roots[1],
            Slot::View(Arg::Srv, 0x4000_0000 + (i as u64 % 3) * 64)
        );
    }
    cache_holds(&sent, &m).unwrap();
}

#[test]
fn mesh_singletons_require_opt_in_fixed_count_and_no_query() {
    assert!(mesh_candidate(true, (10, 12, 1), false, false));
    assert!(mesh_candidate(true, (10, 32, 1), false, false));
    for spec in [(10, 8, 1), (10, 14, 1), (10, 12, 0), (10, 12, 2), (2, 12, 1), (0, 16, 1)] {
        assert!(!mesh_candidate(true, spec, false, false));
    }
    assert!(!mesh_candidate(true, (10, 12, 1), true, false));
    assert!(!mesh_candidate(true, (10, 12, 1), false, true));
    assert!(!mesh_candidate(false, (10, 12, 1), false, false));
}

#[test]
fn mesh_source_change_and_direct_mesh_split_runs() {
    let model = Model::new([vec![], vec![]], false);
    let mut sent = Sent::default();
    let name = "mesh".into();
    let mesh = BatchKind::DispatchMesh;
    for x in [5, 5, 9] {
        sent.begin_capture();
        let source = MeshSource::Model(vec![x, 1, 1].into());
        sent.commit_from(&model, mesh, 1, None, &name, [0; 5], Some(source));
    }
    sent.begin_capture();
    sent.commit_staged(&model, mesh, 1, None, &name, [20, 1, 1, 0, 0]);
    sent.flush_batch(&model, Why::Close);
    assert!(model.errors.borrow().is_empty());
    assert_eq!(model.calls.get(), 1);
    assert_eq!(model.records.get(), 2);
    assert_eq!(model.ran.borrow().iter().map(|r| r.args[0]).collect::<Vec<_>>(), [5, 5, 9, 20]);
}

#[test]
fn mesh_gather_forces_the_next_compute_root_to_rebind_once() {
    let mut state = super::State::default();
    state.bind_root_if_changed(true, 7, || {});
    state.bind_root_if_changed(false, 8, || {});
    state.sent.update_constants(true, 0, &[1, 2]);
    state.sent.compute_root_lost = true;
    state.bind_root_if_changed(false, 8, || panic!("graphics root was preserved"));
    let mut rebound = false;
    state.bind_root_if_changed(true, 7, || rebound = true);
    assert!(rebound);
    assert_eq!(state.sent.update_constants(true, 0, &[1, 2]), 0..2);
    state.bind_root_if_changed(true, 7, || panic!("already restored"));
}

#[test]
fn scattered_mesh_records_preserve_roots_xyz_order_and_fallback() {
    let offset = |i: u32| (i * 437 % 1000) * 32;
    let mut words = vec![u32::MAX; 8000];
    for i in 0..1000 {
        let at = offset(i) as usize / 4;
        words[at..at + 3].copy_from_slice(&[i, i % 7 + 1, 3]);
    }
    let words: std::sync::Arc<[u32]> = words.into();
    let name = "scattered".into();
    let run = |enabled, refuse, split| {
        let model = Model::new([vec![Decl::Constants(2), Decl::Table, Decl::Constants(1)], vec![]], refuse);
        let mut sent = Sent::default();
        for i in 0..1000 {
            if split && i == 100 {
                sent.flush_batch(&model, Why::Barrier);
                assert_eq!(model.ran.borrow().len(), 100);
                model.gpu_work();
            }
            let capture = mesh_candidate(enabled, (10, 12, 1), false, false);
            if capture {
                sent.begin_capture();
            }
            let table = if split && i >= 200 { 2 } else { 1 };
            // SAFETY: the model validates each argument against its layout.
            unsafe {
                sent.constants(&model, false, 2, &[i + 91]);
                sent.set(&model, false, 1, Arg::Table, table);
                sent.constants(&model, false, 0, &[17, i]);
            }
            let action = [offset(i), 0, 0, 0, 0];
            let source = MeshSource::Model(words.clone());
            if capture {
                let pso = if split && i >= 300 { 2 } else { 1 };
                sent.commit_from(&model, BatchKind::DispatchMesh, pso, None, &name, action, Some(source));
                if i == 1 {
                    let plan = plan_batch(&sent.batch, BatchKind::DispatchMesh).unwrap();
                    assert_eq!(plan.stride, 24);
                    let mut records = [0; 48];
                    pack_batch_records(&sent.batch, &plan, BatchKind::DispatchMesh, &mut records);
                    let expected = [17u32, 0, 91, offset(0), 0, 0, 17, 1, 92, offset(1), 0, 0];
                    assert_eq!(records, expected.map(u32::to_le_bytes).as_flattened());
                }
            } else {
                // SAFETY: the model reads one original record with roots set.
                unsafe { model.action(BatchKind::DispatchMesh, &action, Some(&source)) };
            }
        }
        sent.flush_batch(&model, Why::Close);
        assert!(model.errors.borrow().is_empty(), "{:?}", model.errors.borrow());
        cache_holds(&sent, &model).unwrap();
        assert_eq!(sent.compute_root_lost, enabled && !refuse);
        assert_eq!(model.calls.get(), if !enabled || refuse { 0 } else if split { 6 } else { 4 });
        assert_eq!(model.ran.borrow().len(), 1000);
        model.ran.into_inner()
    };
    for split in [false, true] {
        let original = run(false, false, split);
        for (i, r) in original.iter().enumerate() {
            let i = i as u32;
            assert_eq!(r.args, [i, i % 7 + 1, 3]);
            assert_eq!(r.roots[0], Slot::Constants(vec![Some(17), Some(i)]));
            assert_eq!(r.roots[2], Slot::Constants(vec![Some(i + 91)]));
        }
        assert_eq!(run(true, false, split), original);
        assert_eq!(run(true, true, split), original);
    }
}

#[test]
fn every_reason_has_a_name() {
    assert_eq!(Why::NAMES.len(), Why::COUNT);
    assert_eq!(Why::NAMES[Why::Guard as usize], "order guard");
    assert_eq!(Why::NAMES[Why::Pipeline as usize], "pipeline");
}

#[test]
fn batch_line_tolerates_no_frames() {
    super::batch_line(0.0);
    let _ = DrawBatch::default();
}
