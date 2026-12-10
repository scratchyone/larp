//! Exact reuse inside a depth-only pass (`LARP_DEPTH_REUSE`, default off):
//! granularity level 2 of exact incremental rendering.
//!
//! A pass whose draws only write depth, all with one comparison family
//! (LESS / LESS_EQUAL: every write is `d = min(d, z)`; GREATER /
//! GREATER_EQUAL: `max`), with no colour, stencil, depth-bounds, stores or
//! open queries, ends with each sample at the min (max) of its start value and
//! every fragment's depth, whatever the draws' order or grouping. So the
//! depth after the start and the draws of a subset S ("static": the same draw
//! keys as the frame before) can be kept, and a later pass that starts the
//! same way and draws every key of S again ends the same when it starts from
//! the kept depth and draws only the rest. The proof, its conditions and the
//! floating-point edge cases (signed zero ties on float formats) are in the
//! crew's design notes (`PROOF.md` of HOME-3007); [`classify`] is the
//! per-draw half of the conditions, [`Pass`] the per-pass half, [`decide`]
//! the reuse rule.
//!
//! Modes:
//! - `census`: every depth pass is classified and its draws keyed
//!   ([`Key`]); at each frame turn one line says how many passes qualify, how
//!   many of their draws (and primitives) have last frame's key, and how many
//!   are the same draw with changed inputs (a moved cascade). Nothing changes
//!   on the card.
//! - `verify` / `on`: the restore path ([`decide`]); the card side is in
//!   `crate::draw` and needs the submission-time predication of `crate::incr`.
//!
//! The keys are an estimate of input identity: they are taken at a list's
//! recording, while the exact versions are those at its submission. With
//! `LARP_INCR` on, read spans are keyed by `crate::incr::version` (the card's
//! writers and the CPU's stamps) and the census says how many unchanged
//! draws read no memory the card may have written; without it, only CPU
//! writes are seen, and every draw that reads memory counts as possibly
//! card-fed. Constant views' bytes are also hashed from title memory.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

/// `LARP_DEPTH_REUSE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Census,
    Verify,
    On,
}

static MODE: AtomicU8 = AtomicU8::new(u8::MAX);

pub(crate) fn mode() -> Mode {
    let m = MODE.load(Ordering::Relaxed);
    let m = if m == u8::MAX {
        let read = match std::env::var("LARP_DEPTH_REUSE").as_deref() {
            Ok("census" | "1") => 1,
            Ok("verify") => 2,
            Ok("on") => 3,
            _ => 0,
        };
        MODE.store(read, Ordering::Relaxed);
        read
    } else {
        m
    };
    match m {
        1 => Mode::Census,
        2 => Mode::Verify,
        3 => Mode::On,
        _ => Mode::Off,
    }
}

#[inline]
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// D3D12_COMPARISON_FUNC values.
pub(crate) mod func {
    pub(crate) const NEVER: u32 = 1;
    pub(crate) const LESS: u32 = 2;
    pub(crate) const EQUAL: u32 = 3;
    pub(crate) const LESS_EQUAL: u32 = 4;
    pub(crate) const GREATER: u32 = 5;
    pub(crate) const NOT_EQUAL: u32 = 6;
    pub(crate) const GREATER_EQUAL: u32 = 7;
    pub(crate) const ALWAYS: u32 = 8;
}

/// The fixed-function state of a draw that bears on what it writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Fixed {
    pub(crate) depth_enable: bool,
    /// DepthWriteMask ALL.
    pub(crate) depth_write: bool,
    pub(crate) depth_func: u32,
    pub(crate) stencil_enable: bool,
    pub(crate) stencil_write_mask: u8,
    /// Every stencil op of both faces is KEEP.
    pub(crate) stencil_keeps: bool,
    pub(crate) depth_bounds: bool,
    /// A render target the pipeline declares has a nonzero write mask (and a
    /// target is bound there: the caller's).
    pub(crate) colour_writes: bool,
}

/// What the draw's programs can do besides rasterize.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Programs {
    /// Any stage can store to memory or images (or its code is not known).
    pub(crate) stores: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Op {
    Min,
    Max,
}

/// Why a draw or pass does not qualify.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Reason {
    Colour,
    Stencil,
    DepthBounds,
    /// EQUAL, NOT_EQUAL or ALWAYS with depth writes.
    Func,
    Stores,
    /// An occlusion or statistics query is open over the draw.
    Query,
    /// Draws of both the min and the max family.
    Mixed,
    /// Its read-only depth view, or a draw that does not run on the host.
    Other,
    /// No draw in the pass writes depth.
    Empty,
}

impl Reason {
    pub(crate) const ALL: [Reason; 9] = [
        Reason::Colour,
        Reason::Stencil,
        Reason::DepthBounds,
        Reason::Func,
        Reason::Stores,
        Reason::Query,
        Reason::Mixed,
        Reason::Other,
        Reason::Empty,
    ];

    pub(crate) fn word(self) -> &'static str {
        match self {
            Reason::Colour => "colour",
            Reason::Stencil => "stencil",
            Reason::DepthBounds => "depth-bounds",
            Reason::Func => "func",
            Reason::Stores => "stores",
            Reason::Query => "query",
            Reason::Mixed => "mixed",
            Reason::Other => "other",
            Reason::Empty => "empty",
        }
    }
}

/// A draw's effect on the pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// Writes depth with `d = min(d, z)` (or max) and nothing else.
    Write(Op),
    /// Writes nothing at all.
    Neutral,
    No(Reason),
}

/// The per-draw half of the conditions (see the module notes).
pub(crate) fn classify(f: &Fixed, p: &Programs) -> Class {
    if p.stores {
        return Class::No(Reason::Stores);
    }
    if f.colour_writes {
        return Class::No(Reason::Colour);
    }
    let stencil_writes = f.stencil_enable && f.stencil_write_mask != 0 && !f.stencil_keeps;
    if stencil_writes {
        return Class::No(Reason::Stencil);
    }
    let depth_writes = f.depth_enable && f.depth_write && f.depth_func != func::NEVER;
    if !depth_writes {
        return Class::Neutral;
    }
    if f.depth_bounds {
        return Class::No(Reason::DepthBounds);
    }
    match f.depth_func {
        func::LESS | func::LESS_EQUAL => Class::Write(Op::Min),
        func::GREATER | func::GREATER_EQUAL => Class::Write(Op::Max),
        func::EQUAL | func::NOT_EQUAL | func::ALWAYS => Class::No(Reason::Func),
        _ => Class::No(Reason::Func),
    }
}

/// What a pass starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Start {
    /// A clear of the whole depth plane to these bits (f32 bits of the
    /// clear value), and of the stencil plane to this value if it cleared it.
    Clear { depth_bits: u32, stencil: Option<u8> },
    /// Whatever the texture held (no clear, a clear with rectangles, or of
    /// the stencil plane alone).
    Prior,
}

/// One draw of a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Draw {
    /// Everything that decides its fragments (see [`Key`]).
    pub(crate) key: u64,
    /// The key without the versions of the memory it reads: what the CPU
    /// gave the draw directly (constant values and contents).
    pub(crate) loose: u64,
    /// The key without memory contents and root constant values: the same
    /// draw call of the same object.
    pub(crate) structure: u64,
    /// Primitives it rasterizes (indices / 3 x instances, mesh groups), if
    /// the CPU knows them.
    pub(crate) prims: Option<u64>,
    /// Its read set is not known exactly: its key proves nothing.
    pub(crate) unknown: bool,
    /// It reads memory the card may have written (or this is not known:
    /// without `LARP_INCR` every draw that reads memory counts). Its key
    /// then stands on `crate::incr`'s card versions, an estimate at
    /// recording.
    pub(crate) card: bool,
    pub(crate) class: Class,
}

/// One pass: a run of draws into one depth texture between its binding (or
/// clear) and the next change of targets.
#[derive(Clone, Debug)]
pub(crate) struct Pass {
    /// The depth texture (title resource) and the pass's ordinal among the
    /// frame's passes on it.
    pub(crate) depth: usize,
    pub(crate) ordinal: u32,
    pub(crate) start: Start,
    pub(crate) op: Option<Op>,
    pub(crate) broken: Option<Reason>,
    pub(crate) draws: Vec<Draw>,
}

impl Pass {
    pub(crate) fn new(depth: usize, start: Start) -> Pass {
        Pass { depth, ordinal: 0, start, op: None, broken: None, draws: Vec::new() }
    }

    pub(crate) fn draw(&mut self, d: Draw) {
        match d.class {
            Class::Write(op) => match self.op {
                None => self.op = Some(op),
                Some(o) if o != op => self.disqualify(Reason::Mixed),
                Some(_) => {}
            },
            Class::Neutral => {}
            Class::No(r) => self.disqualify(r),
        }
        self.draws.push(d);
    }

    pub(crate) fn disqualify(&mut self, r: Reason) {
        if self.broken.is_none() {
            self.broken = Some(r);
        }
    }

    /// Whether the pass's final depth is the min (max) of its start and its
    /// fragments: its family.
    pub(crate) fn qualifies(&self) -> Result<Op, Reason> {
        if let Some(r) = self.broken {
            return Err(r);
        }
        self.op.ok_or(Reason::Empty)
    }

    /// The keys of its depth-writing draws whose key proves something.
    pub(crate) fn keys(&self) -> HashSet<u64> {
        self.draws.iter().filter(|d| !d.unknown && matches!(d.class, Class::Write(_))).map(|d| d.key).collect()
    }
}

/// What a kept pass stood on: the start and family it was made with, and
/// the keys of the draws whose depth it holds.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Kept {
    pub(crate) start: Start,
    pub(crate) op: Op,
    pub(crate) statics: HashSet<u64>,
}

/// Why a pass is drawn whole although something was kept.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Redraw {
    NothingKept,
    NotQualifying(Reason),
    OtherStart,
    OtherOp,
    /// A draw of the kept set is not in this pass: the kept depth holds its
    /// fragments, which this pass must not have.
    Missing,
    NoStatics,
}

/// The reuse rule: draw only the draws at the returned indices, after
/// restoring the kept depth in place of the start, or draw everything.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    Reuse { draw: Vec<usize>, skip: Vec<usize> },
    Whole(Redraw),
}

/// Restore `kept` and draw what this returns, or draw `pass` whole. Exact
/// (see the module notes) when: the pass qualifies with the kept family;
/// it starts as the kept one did (the same clear); and every kept key is a
/// key of a draw of this pass. Draws whose key is kept may be skipped (their
/// fragments are in the kept depth); the rest are drawn, in their order.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn decide(kept: Option<&Kept>, pass: &Pass) -> Decision {
    let Some(kept) = kept else {
        return Decision::Whole(Redraw::NothingKept);
    };
    let op = match pass.qualifies() {
        Ok(op) => op,
        Err(r) => return Decision::Whole(Redraw::NotQualifying(r)),
    };
    if op != kept.op {
        return Decision::Whole(Redraw::OtherOp);
    }
    if pass.start != kept.start || pass.start == Start::Prior {
        return Decision::Whole(Redraw::OtherStart);
    }
    if kept.statics.is_empty() {
        return Decision::Whole(Redraw::NoStatics);
    }
    let have = pass.keys();
    if !kept.statics.is_subset(&have) {
        return Decision::Whole(Redraw::Missing);
    }
    let (mut draw, mut skip) = (Vec::new(), Vec::new());
    for (i, d) in pass.draws.iter().enumerate() {
        let kept_draw = !d.unknown && matches!(d.class, Class::Write(_)) && kept.statics.contains(&d.key);
        if kept_draw || d.class == Class::Neutral {
            skip.push(i);
        } else {
            draw.push(i);
        }
    }
    Decision::Reuse { draw, skip }
}

/// The draws of `pass` to keep the depth of for the next frame: those whose
/// key the pass before had too (likely static). Empty if the pass does not
/// qualify or does not start from a clear.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn statics(before: &HashSet<u64>, pass: &Pass) -> HashSet<u64> {
    if pass.qualifies().is_err() || pass.start == Start::Prior {
        return HashSet::new();
    }
    pass.keys().intersection(before).copied().collect()
}

/// Census of one pass against its counterpart of the frame before.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stat {
    pub(crate) qualifying: bool,
    pub(crate) matched: bool,
    pub(crate) start_same: bool,
    pub(crate) draws: u64,
    /// Depth-writing draws whose key the pass before had.
    pub(crate) same: u64,
    /// Of `same`, those that read no memory the card may have written.
    pub(crate) same_cpu_only: u64,
    pub(crate) same_cpu_only_prims: u64,
    /// Depth-writing draws whose loose key the pass before had (whether or
    /// not their memory is known unchanged).
    pub(crate) same_loose: u64,
    /// Same structure as a draw before, other constants.
    pub(crate) changed: u64,
    /// Draws whose read set is unknown.
    pub(crate) unknown: u64,
    pub(crate) prims: u64,
    pub(crate) same_prims: u64,
    /// Draws whose primitive count the CPU does not know.
    pub(crate) prims_unknown: u64,
}

/// A pass as the next frame compares with it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Last {
    pub(crate) depth: usize,
    pub(crate) start: Option<Start>,
    pub(crate) keys: HashSet<u64>,
    pub(crate) looses: HashSet<u64>,
    pub(crate) structures: HashSet<u64>,
}

impl Last {
    pub(crate) fn of(pass: &Pass) -> Last {
        Last {
            depth: pass.depth,
            start: Some(pass.start),
            keys: pass.keys(),
            looses: pass.draws.iter().map(|d| d.loose).collect(),
            structures: pass.draws.iter().map(|d| d.structure).collect(),
        }
    }
}

pub(crate) fn compare(last: Option<&Last>, pass: &Pass) -> Stat {
    let mut s = Stat { qualifying: pass.qualifies().is_ok(), matched: last.is_some(), ..Stat::default() };
    s.start_same = last.is_some_and(|l| l.start == Some(pass.start) && pass.start != Start::Prior);
    for d in &pass.draws {
        if !matches!(d.class, Class::Write(_)) {
            continue;
        }
        s.draws += 1;
        s.unknown += u64::from(d.unknown);
        let prims = d.prims.unwrap_or(0);
        s.prims += prims;
        s.prims_unknown += u64::from(d.prims.is_none());
        let Some(l) = last else { continue };
        if !d.unknown && l.keys.contains(&d.key) {
            s.same += 1;
            s.same_prims += prims;
            if !d.card {
                s.same_cpu_only += 1;
                s.same_cpu_only_prims += prims;
            }
        }
        if l.looses.contains(&d.loose) {
            s.same_loose += 1;
        } else if l.structures.contains(&d.structure) {
            s.changed += 1;
        }
    }
    s
}

/// Of the passes of the frame before on `pass`'s depth texture, the one
/// whose draws it shares most structures with (passes recorded on several
/// threads do not keep their order from frame to frame).
pub(crate) fn counterpart<'a>(before: &'a [Last], pass: &Pass) -> Option<&'a Last> {
    let structures: HashSet<u64> = pass.draws.iter().map(|d| d.structure).collect();
    before
        .iter()
        .filter(|l| l.depth == pass.depth)
        .map(|l| (l.structures.intersection(&structures).count(), l))
        .filter(|&(n, _)| n > 0)
        .max_by_key(|&(n, _)| n)
        .map(|(_, l)| l)
}

/// Sums of a frame's passes.
#[derive(Clone, Debug, Default)]
pub(crate) struct Sums {
    pub(crate) passes: u64,
    pub(crate) qualifying: u64,
    pub(crate) reusable: u64,
    pub(crate) all_same: u64,
    pub(crate) draws: u64,
    pub(crate) same: u64,
    pub(crate) same_cpu_only: u64,
    pub(crate) same_cpu_only_prims: u64,
    pub(crate) same_loose: u64,
    pub(crate) changed: u64,
    pub(crate) unknown: u64,
    pub(crate) prims: u64,
    pub(crate) same_prims: u64,
    pub(crate) prims_unknown: u64,
    pub(crate) reasons: [u64; Reason::ALL.len()],
}

impl Sums {
    pub(crate) fn add(&mut self, pass: &Pass, s: &Stat) {
        self.passes += 1;
        match pass.qualifies() {
            Ok(_) => self.qualifying += 1,
            Err(r) => {
                self.reasons[Reason::ALL.iter().position(|&x| x == r).unwrap_or(0)] += 1;
                return;
            }
        }
        if s.start_same && s.same > 0 {
            self.reusable += 1;
            if s.same == s.draws {
                self.all_same += 1;
            }
        }
        self.draws += s.draws;
        self.same += s.same;
        self.same_cpu_only += s.same_cpu_only;
        self.same_cpu_only_prims += s.same_cpu_only_prims;
        self.same_loose += s.same_loose;
        self.changed += s.changed;
        self.unknown += s.unknown;
        self.prims += s.prims;
        self.same_prims += s.same_prims;
        self.prims_unknown += s.prims_unknown;
    }

    pub(crate) fn line(&self, frame: u64) -> String {
        let pct = |a: u64, b: u64| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };
        let reasons: Vec<String> = Reason::ALL
            .iter()
            .zip(self.reasons)
            .filter(|&(_, n)| n > 0)
            .map(|(r, n)| format!("{} {n}", r.word()))
            .collect();
        format!(
            "depth reuse census: frame {frame}: {} depth passes, {} qualify ({} reusable, {} wholly same); \
             their draws {} same {} ({:.1}%; reading no card-written memory {}), same but for memory versions {}, \
             changed constants {}, unknown reads {}; primitives {} same {} ({:.1}%; reading no card-written memory {}), \
             {} draws of unknown count; not qualifying: [{}]",
            self.passes,
            self.qualifying,
            self.reusable,
            self.all_same,
            self.draws,
            self.same,
            pct(self.same, self.draws),
            self.same_cpu_only,
            self.same_loose,
            self.changed,
            self.unknown,
            self.prims,
            self.same_prims,
            pct(self.same_prims, self.prims),
            self.same_cpu_only_prims,
            self.prims_unknown,
            reasons.join(", ")
        )
    }
}

/// The census across frames: the passes of the frame before and the sums of
/// this one. Passes end on the recording threads; a frame turn is the first
/// pass ended under a later presented-frame number.
#[derive(Default)]
pub(crate) struct Census {
    frame: u64,
    before: Vec<Last>,
    now: Vec<Last>,
    ordinals: HashMap<usize, u32>,
    sums: Sums,
}

impl Census {
    /// A pass ended in `frame`: its stat, and the frame line of the frame
    /// before if this turned it.
    pub(crate) fn ended(&mut self, frame: u64, mut pass: Pass) -> (Stat, Option<String>) {
        let mut line = None;
        if frame != self.frame {
            if self.sums.passes > 0 {
                line = Some(self.sums.line(self.frame));
            }
            self.before = std::mem::take(&mut self.now);
            self.ordinals.clear();
            self.sums = Sums::default();
            self.frame = frame;
        }
        let ordinal = self.ordinals.entry(pass.depth).or_insert(0);
        pass.ordinal = *ordinal;
        *ordinal += 1;
        let stat = compare(counterpart(&self.before, &pass), &pass);
        self.sums.add(&pass, &stat);
        self.now.push(Last::of(&pass));
        (stat, line)
    }
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

/// A pass ended (census mode): counted, and the frame line logged at a
/// frame turn.
pub(crate) fn pass_ended(pass: Pass) {
    let frame = crate::queue::presented();
    let line = {
        let mut c = CENSUS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        c.get_or_insert_with(Census::default).ended(frame, pass).1
    };
    #[cfg(feature = "diagnostics")]
    let verify = mode() == Mode::Verify;
    #[cfg(feature = "diagnostics")]
    if verify {
        card::poll();
    }
    if let Some(line) = line {
        #[cfg(feature = "diagnostics")]
        if verify {
            tracing::info!("{line}; verify: {}", card::line());
            return;
        }
        tracing::info!("{line}");
    }
}

/// A title list's open pass and the clears that start the next ones
/// (`crate::draw::State`).
#[derive(Default)]
pub(crate) struct Track {
    pass: Option<Pass>,
    /// Depth views cleared since their last pass in this list, and how.
    cleared: Vec<(usize, Start)>,
    /// Tests: the passes ended, in place of the census.
    #[cfg(test)]
    ended: Vec<Pass>,
}

impl Track {
    /// The depth view `depth` was cleared with `start`.
    pub(crate) fn cleared(&mut self, depth: usize, start: Start) {
        if self.pass.as_ref().is_some_and(|p| p.depth == depth)
            && let Some(p) = self.pass.take()
        {
            self.finish(p);
        }
        self.cleared.retain(|c| c.0 != depth);
        self.cleared.push((depth, start));
    }

    /// The targets are now those with depth view `depth` (0: none).
    pub(crate) fn targets(&mut self, depth: usize) {
        if self.pass.as_ref().is_some_and(|p| p.depth != depth)
            && let Some(p) = self.pass.take()
        {
            self.finish(p);
        }
    }

    /// A draw into depth view `depth` was recorded.
    pub(crate) fn draw(&mut self, depth: usize, d: Draw) {
        self.targets(depth);
        let pass = self.pass.get_or_insert_with(|| {
            let start = match self.cleared.iter().position(|c| c.0 == depth) {
                Some(i) => self.cleared.swap_remove(i).1,
                None => Start::Prior,
            };
            Pass::new(depth, start)
        });
        pass.draw(d);
    }

    /// The open pass.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) fn open(&self) -> Option<&Pass> {
        self.pass.as_ref()
    }

    /// Something the pass's conditions forbid happened in it.
    pub(crate) fn disqualify(&mut self, r: Reason) {
        if let Some(p) = &mut self.pass {
            p.disqualify(r);
        }
    }

    fn finish(&mut self, p: Pass) {
        #[cfg(test)]
        self.ended.push(p.clone());
        pass_ended(p);
    }

    /// The list ends (or is reset): its open pass ends.
    pub(crate) fn end(&mut self) {
        if let Some(p) = self.pass.take() {
            self.finish(p);
        }
        self.cleared.clear();
    }
}

/// Builds a draw's keys: the structure (the draw call of an object: its
/// pipeline, buffers' places, arguments, targets) is part of the loose key
/// (plus constant values and contents), which is part of the key (plus the
/// versions of the memory it reads).
#[derive(Default)]
pub(crate) struct Key {
    key: std::collections::hash_map::DefaultHasher,
    loose: std::collections::hash_map::DefaultHasher,
    structure: std::collections::hash_map::DefaultHasher,
    pub(crate) unknown: bool,
}

impl Key {
    pub(crate) fn structure<T: Hash + ?Sized>(&mut self, v: &T) {
        v.hash(&mut self.key);
        v.hash(&mut self.loose);
        v.hash(&mut self.structure);
    }

    /// A constant value or content the CPU gave the draw.
    pub(crate) fn content<T: Hash + ?Sized>(&mut self, v: &T) {
        v.hash(&mut self.key);
        v.hash(&mut self.loose);
    }

    /// A version of memory the draw reads.
    pub(crate) fn version<T: Hash + ?Sized>(&mut self, v: &T) {
        v.hash(&mut self.key);
    }

    /// (key, loose, structure)
    pub(crate) fn finish(&self) -> (u64, u64, u64) {
        (self.key.finish(), self.loose.finish(), self.structure.finish())
    }
}

/// The primitive count of `vertices` (or indices) in `topology`
/// (D3D_PRIMITIVE_TOPOLOGY), times `instances`.
pub(crate) fn primitives(topology: u32, vertices: u32, instances: u32) -> u64 {
    let v = u64::from(vertices);
    let per = match topology {
        1 => v,                     // points
        2 => v / 2,                 // lines
        3 => v.saturating_sub(1),   // line strip
        4 => v / 3,                 // triangles
        5 => v.saturating_sub(2),   // triangle strip
        10 => v / 4,                // lines with adjacency
        11 => v.saturating_sub(3),  // line strip with adjacency
        12 => v / 6,                // triangles with adjacency
        13 => v.saturating_sub(4) / 2,
        _ => v / 3,
    };
    per * u64::from(instances.max(1))
}

/// Census fields for a draw's tape line (`crate::tape`, HOME-3002's
/// recorder): `dq`, `dp`, `dk`, `dku`, `dprim`, as raw JSON values. Not
/// called until this branch and the tape's are joined.
#[allow(dead_code)]
pub(crate) fn tape_fields(d: &Draw, pass_seq: u64) -> [(&'static str, String); 5] {
    let dq = match d.class {
        Class::Write(Op::Min) => "\"min\"".to_owned(),
        Class::Write(Op::Max) => "\"max\"".to_owned(),
        Class::Neutral => "\"neutral\"".to_owned(),
        Class::No(r) => format!("\"no:{}\"", r.word()),
    };
    [
        ("dq", dq),
        ("dp", pass_seq.to_string()),
        ("dk", format!("\"{:016x}\"", d.key)),
        ("dku", d.unknown.to_string()),
        ("dprim", d.prims.map_or_else(|| "null".to_owned(), |p| p.to_string())),
    ]
}

#[cfg(feature = "diagnostics")]
pub(crate) mod card;

#[cfg(test)]
mod tests;
