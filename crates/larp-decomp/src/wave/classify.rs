//! ISA-level classification of a console wave64 program by what its lanes see of each other
//! (T5, DESIGN.md 3.5). Works on larp-shader's machine SSA ([`Program`]) and lane form
//! ([`Structured`]), the same inputs the lifter takes, so it runs on every program whether or
//! not it lifts yet: it is both the census tool and the precheck of [`super::retarget`].
//!
//! The question for each program: on a host whose waves are 32 lanes, with console wave `w`
//! run as host waves `2w` (console lanes 0..31) and `2w+1` (lanes 32..63), which values or
//! effects can differ from the console's? A value differs only if it depends on lanes of
//! the other half. The analysis is a taint over SSA values: *sources* are the instructions
//! that read other lanes across the 32-lane boundary (or that LDS may carry between the
//! halves without a barrier); *sinks* are where a tainted value becomes observable (a branch
//! the wave takes together, an effect, an export). A program with no source is exact as two
//! waves of 32 (lane-independent or half-local); otherwise each (source, sink) pair is
//! classified and [`super::retarget`] decides whether a split-free wave32 form is provable.

use std::collections::{HashMap, HashSet};

use larp_shader::gfx10::{Fields, Operand};
use larp_shader::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};
use larp_shader::structure::{Atom, LaneExit, Structured};

/// Where cross-half information comes from. Bit flags so a value can carry several.
pub mod src {
    /// `s_or_saveexec -1` whole-wave section (reductions, prefix sums): its results read every
    /// lane of the wave.
    pub const SECTION: u16 = 1 << 0;
    /// A lane mask read as a count (`s_bcnt1`) – a reduction over the wave.
    pub const COUNT: u16 = 1 << 1;
    /// A lane mask tested for "any lane" (SCC of a mask op, `s_cmp` of a mask, `vccz`/`execz`
    /// of a mask that is not the skip of a per-lane branch).
    pub const ANY: u16 = 1 << 2;
    /// A first-lane number (`s_ff1`, `s_flbit`) or other mask bits read as data.
    pub const MASK_DATA: u16 = 1 << 3;
    /// `v_mbcnt`: lanes below this one (a prefix count).
    pub const MBCNT: u16 = 1 << 4;
    /// `v_readlane`/`v_writelane` with a lane number.
    pub const READLANE: u16 = 1 << 5;
    /// `v_readfirstlane` of a value that differs between lanes.
    pub const FIRSTLANE: u16 = 1 << 6;
    /// `ds_permute_b32` (push to a lane anywhere in the wave).
    pub const PERMUTE: u16 = 1 << 7;
    /// An LDS load in a group whose console waves may share LDS without a barrier between
    /// the halves.
    pub const LDS: u16 = 1 << 8;
    /// A value that only some lanes of the wave write and others read (a scalar written in
    /// a per-lane region and read after it).
    pub const ESCAPE: u16 = 1 << 9;

    pub const NAMES: [(u16, &str); 10] = [
        (SECTION, "section"),
        (COUNT, "count"),
        (ANY, "any"),
        (MASK_DATA, "mask_data"),
        (MBCNT, "mbcnt"),
        (READLANE, "readlane"),
        (FIRSTLANE, "firstlane"),
        (PERMUTE, "permute"),
        (LDS, "lds"),
        (ESCAPE, "escape"),
    ];
}

/// The cross-lane class of a whole program, from the least to the most demanding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    /// No instruction reads another lane, no LDS can pass between the halves.
    Independent,
    /// Cross-lane reads all confined to aligned groups of ≤ 32 lanes (DPP16/DPP8 rows,
    /// `ds_swizzle`, `v_permlane16`/`x16`, `ds_bpermute` per half, quad derivatives).
    HalfLocal,
    /// Cross-half values reach only branch conditions ("any lane" tests, ballots as branches).
    BallotBranch,
    /// Reductions / prefix counts over the wave (sections, `s_bcnt1`, `v_mbcnt`).
    Reduction,
    /// Lane reads by number or first lane of varying values (`v_readlane`, `s_ff1`, ...).
    LaneRead,
    /// `ds_permute` across the wave.
    Permute,
    /// LDS shared within one console wave without barriers (group > 32 lanes with LDS).
    LdsExchange,
}

impl Class {
    pub fn name(self) -> &'static str {
        match self {
            Class::Independent => "independent",
            Class::HalfLocal => "half_local",
            Class::BallotBranch => "ballot_branch",
            Class::Reduction => "reduction",
            Class::LaneRead => "lane_read",
            Class::Permute => "permute",
            Class::LdsExchange => "lds_exchange",
        }
    }
}

/// Where a tainted value becomes observable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sink {
    /// The branch closing `block` reads it.
    Branch { block: usize },
    /// A store / atomic / export / scalar store at (block, inst) reads it, as data or address.
    Effect { block: usize, inst: usize, atomic: Option<&'static str> },
    /// A write of EXEC reads it (the lane's activity then depends on the other half).
    Exec { block: usize, inst: usize },
}

/// What the program needs to know about itself beyond the code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Info {
    /// Console threads per group (compute / mesh), 0 when not a group stage.
    pub group: u32,
    /// LDS bytes the console allocates.
    pub lds_bytes: u32,
    /// The group's shape (compute), for [`super::lds::private`].
    pub threads: [u32; 3],
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Profile {
    pub wave64: bool,
    /// Every LDS access private to its thread ([`super::lds::private`]).
    pub lds_private: bool,
    /// Half-local cross-lane instructions (DPP rows, swizzle, permlane, bpermute, quad).
    pub half_local: usize,
    /// Per source kind: instructions that are sources.
    pub sources: Vec<(u16, usize)>,
    /// Union of the source kinds that reach each sink.
    pub sinks: Vec<(Sink, u16)>,
    /// `s_barrier`s in the console program.
    pub barriers: usize,
    /// LDS instructions (not swizzle/permute).
    pub lds_ops: usize,
    /// Atomics whose return value is used.
    pub atomics_ret: usize,
    /// Branches larp's lane form takes wave-wide (`Structured::wide`).
    pub wide: usize,
    /// For each varying first-lane read: the opcode that made its operand (diagnostics).
    pub firstlane_from: Vec<&'static str>,
}

impl Profile {
    pub fn source_kinds(&self) -> u16 {
        self.sources.iter().fold(0, |a, &(k, _)| a | k)
    }

    /// Kinds that reach some sink.
    pub fn observed(&self) -> u16 {
        self.sinks.iter().fold(0, |a, &(_, k)| a | k)
    }

    pub fn class(&self) -> Class {
        let k = self.observed();
        if k & src::LDS != 0 {
            Class::LdsExchange
        } else if k & src::PERMUTE != 0 {
            Class::Permute
        } else if k & (src::READLANE | src::FIRSTLANE | src::MASK_DATA | src::ESCAPE) != 0 {
            Class::LaneRead
        } else if k & (src::SECTION | src::COUNT | src::MBCNT) != 0 {
            Class::Reduction
        } else if k & src::ANY != 0 {
            Class::BallotBranch
        } else if self.half_local > 0 {
            Class::HalfLocal
        } else {
            Class::Independent
        }
    }
}

/// Whether DPP / swizzle / permlane / bpermute: reads confined within 32 aligned lanes on GFX10
/// (DPP16 controls act within rows of 16, DPP8 within 8, `ds_swizzle` within 32,
/// `v_permlanex16` across the two rows of one half, `ds_bpermute_b32` per half in wave64 —
/// larp-shader's lowering relies on the same facts, lower.rs "thread relabelling").
fn half_local(inst: &Inst) -> bool {
    let n = inst.name();
    matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
        || n.starts_with("ds_swizzle")
        || n.starts_with("v_permlane")
        || n == "ds_bpermute_b32"
        || n.starts_with("image_sample") && !n.contains("_l") && !n.contains("_lz")
}

fn is_lds(inst: &Inst) -> bool {
    matches!(&inst.fields, Fields::Ds { gds: false, .. })
        && !inst.name().starts_with("ds_swizzle")
        && !inst.name().contains("permute")
        && !inst.name().starts_with("ds_nop")
}

fn is_effect(inst: &Inst) -> Option<Option<&'static str>> {
    let n = inst.name();
    let atomic = n.contains("atomic") || n.starts_with("ds_") && (n.contains("_add") || n.contains("_sub")
        || n.contains("_min") || n.contains("_max") || n.contains("_and") || n.contains("_or")
        || n.contains("_xor") || n.contains("_inc") || n.contains("_dec") || n.contains("_cmpst")
        || n.contains("_wrxchg"));
    let store = n.contains("store") || n.starts_with("ds_write") || n.starts_with("exp")
        || matches!(&inst.fields, Fields::Exp { .. });
    if atomic {
        Some(Some(n))
    } else if store {
        Some(None)
    } else {
        None
    }
}

/// Successor blocks.
pub fn succs(exit: &Exit) -> Vec<usize> {
    match *exit {
        Exit::Jump(t) => vec![t],
        Exit::Branch { taken, not_taken } => vec![taken, not_taken],
        Exit::End | Exit::Indirect => Vec::new(),
    }
}

/// Classifies `p`. `st` is its lane form.
pub fn profile(p: &Program, st: &Structured, info: Info) -> Profile {
    let mut out = Profile { wave64: p.wave64, wide: st.wide.len(), lds_private: info.lds_bytes > 0 && super::lds::private(p, info.threads), ..Profile::default() };
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    // LDS can pass between the halves of one console wave without a barrier when a group has
    // more than one host wave's worth of threads (the two halves are then two host waves).
    let shared_lds = p.wave64 && info.lds_bytes > 0 && info.group > 32 && !super::lds::private(p, info.threads);
    // Varying VGPR values (differ between lanes); everything else is the same in every lane.
    let mut varying: HashSet<Value> = HashSet::new();
    for &(r, v) in &p.inputs {
        if matches!(r, Reg::V(_)) {
            varying.insert(v);
        }
    }
    let mut taint: HashMap<Value, u16> = HashMap::new();
    let mut counts: HashMap<u16, usize> = HashMap::new();
    // values the lane form knows as "some lane has it" (SCC of mask ops)
    let scc_some: HashSet<Value> = st.scc_some.keys().copied().collect();
    // fixpoint over loops
    for round in 0..64 {
        let mut changed = false;
        let first = round == 0;
        for (bi, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                let t = phi.args.iter().fold(0, |a, v| a | taint.get(v).copied().unwrap_or(0));
                if t != 0 && taint.get(&phi.value).copied().unwrap_or(0) | t != taint.get(&phi.value).copied().unwrap_or(0) {
                    *taint.entry(phi.value).or_default() |= t;
                    changed = true;
                }
                if matches!(phi.reg, Reg::V(_)) {
                    // different values joined where lanes part (a per-lane branch, or a
                    // predecessor some lanes skip) differ between lanes
                    let parted = block.preds.iter().any(|&q| {
                        st.reach.get(q) != st.reach.get(bi)
                            || matches!(st.exits.get(q), Some(LaneExit::Branch { when, .. })
                                if st.bools.support(*when).iter().any(|a| !matches!(a, Atom::Uniform(_))))
                    });
                    let vary = phi.args.iter().any(|a| varying.contains(a))
                        || parted && phi.args.windows(2).any(|w| w[0] != w[1]);
                    if vary && varying.insert(phi.value) {
                        changed = true;
                    }
                }
            }
            let mut section: Option<Value> = None;
            for (ii, inst) in block.insts.iter().enumerate() {
                let n = inst.name();
                let read_t = inst.reads.iter().fold(0u16, |a, (_, v)| a | taint.get(v).copied().unwrap_or(0));
                let read_vary = inst.reads.iter().any(|(r, v)| matches!(r, Reg::V(_)) && varying.contains(v));
                let mut new: u16 = read_t;
                let mut srcs: u16 = 0;
                // whole-wave section: from `s_or_saveexec_b64 s, -1` to the EXEC restore
                if n.starts_with("s_or_saveexec") && matches!(&inst.fields, Fields::Sop { src, .. } if src.iter().any(|o| matches!(o, Operand::Const(193)))) {
                    section = inst.writes.iter().find(|(r, _)| !matches!(r, Reg::Scc) && *r != Reg::S(EXEC) && *r != Reg::S(EXEC + 1)).map(|&(_, v)| v);
                }
                let in_section = section.is_some();
                if in_section {
                    srcs |= src::SECTION;
                    if inst.writes.iter().any(|&(r, _)| r == Reg::S(EXEC)) && inst.reads.iter().any(|&(_, v)| Some(v) == section) {
                        section = None;
                    }
                }
                if half_local(inst) {
                    if first {
                        out.half_local += 1;
                    }
                } else if !in_section {
                    match n {
                        "v_readlane_b32" | "v_writelane_b32" => srcs |= src::READLANE,
                        "v_readfirstlane_b32" if read_vary => {
                            srcs |= src::FIRSTLANE;
                            if first {
                                let from = inst.reads.iter().find(|(r, _)| matches!(r, Reg::V(_))).and_then(|&(_, v)| {
                                    p.blocks.iter().flat_map(|b| b.insts.iter()).find(|i| i.writes.iter().any(|&(_, w)| w == v)).map(|i| i.name())
                                });
                                out.firstlane_from.push(from.unwrap_or("phi/input"));
                            }
                        }
                        _ if n.starts_with("v_mbcnt") => srcs |= src::MBCNT,
                        "ds_permute_b32" => srcs |= src::PERMUTE,
                        _ => {}
                    }
                    // a mask read as data by a scalar instruction that does not make a mask
                    let mask_read = inst.reads.iter().any(|&(r, v)| {
                        matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1 || c == VCC || c == VCC + 1) && is_mask(v)
                            || matches!(r, Reg::S(_)) && is_mask(v)
                    });
                    let makes_mask = inst.writes.iter().any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w));
                    if let Fields::Sop { .. } = inst.fields
                        && mask_read
                    {
                        if n.starts_with("s_bcnt") {
                            srcs |= src::COUNT;
                        } else if n.starts_with("s_ff") || n.starts_with("s_flbit") {
                            srcs |= src::MASK_DATA;
                        } else if !makes_mask && !n.starts_with("s_cmp") && !n.starts_with("s_mov") {
                            srcs |= src::MASK_DATA;
                        }
                    }
                    if let Fields::Valu(_) = inst.fields
                        && !n.starts_with("v_cndmask")
                        && !n.contains("_co_ci_")
                        && !n.starts_with("v_mbcnt")
                        && !n.starts_with("v_div_fmas")
                        && inst.reads.iter().any(|&(r, v)| matches!(r, Reg::S(c) if c != EXEC && c != EXEC + 1) && is_mask(v))
                    {
                        srcs |= src::MASK_DATA;
                    }
                    // "some lane of the wave": SCC set by a mask op, read later
                    if inst.writes.iter().any(|&(r, w)| r == Reg::Scc && scc_some.contains(&w))
                        || n.starts_with("s_cmp") && mask_read
                    {
                        for &(r, w) in &inst.writes {
                            if r == Reg::Scc {
                                let e = taint.entry(w).or_default();
                                if *e & src::ANY == 0 {
                                    *e |= src::ANY;
                                    changed = true;
                                }
                            }
                        }
                    }
                    if shared_lds && is_lds(inst) && inst.writes.iter().any(|(r, _)| matches!(r, Reg::V(_))) {
                        srcs |= src::LDS;
                    }
                }
                if first {
                    if srcs != 0 {
                        for (k, _) in src::NAMES {
                            if srcs & k != 0 {
                                *counts.entry(k).or_default() += 1;
                            }
                        }
                    }
                    if is_lds(inst) {
                        out.lds_ops += 1;
                    }
                    if n == "s_barrier" {
                        out.barriers += 1;
                    }
                }
                // a section's internal lane reads are the section's; its result is SECTION
                new |= srcs;
                let vary_out = read_vary
                    || matches!(&inst.fields, Fields::Valu(_)) && inst.reads.iter().any(|&(r, v)| matches!(r, Reg::S(c) if c != EXEC && c != EXEC + 1) && is_mask(v))
                    || n.starts_with("v_mbcnt")
                    // a load whose address is the same in every lane reads one value for all;
                    // interpolation and atomics' returns differ per lane
                    || matches!(&inst.fields, Fields::Vintrp { .. })
                    || n.contains("atomic") || n.starts_with("ds_") && !n.starts_with("ds_read") && !n.starts_with("ds_load")
                    || n.starts_with("image_sample") || n.starts_with("image_gather")
                    // a guarded write keeps other lanes' old values
                    || st.guards.get(bi).and_then(|g| g.get(ii)).is_some_and(|g| g.is_some());
                for &(r, w) in &inst.writes {
                    if new != 0 && r != Reg::S(EXEC) && r != Reg::S(EXEC + 1) {
                        let e = taint.entry(w).or_default();
                        if *e | new != *e {
                            *e |= new;
                            changed = true;
                        }
                    }
                    if matches!(r, Reg::V(_)) && vary_out && n != "v_readfirstlane_b32" && varying.insert(w) {
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    // Scalars written inside a per-lane region and read after it: in the half that had no
    // lane in the region they keep their old value (the console's wave ran the region).
    if let Some(esc) = scalar_escapes(p, st) {
        for v in esc {
            *taint.entry(v).or_default() |= src::ESCAPE;
        }
        // propagate once more through dataflow (cheap, bounded)
        for _ in 0..8 {
            let mut changed = false;
            for block in &p.blocks {
                for phi in &block.phis {
                    let t = phi.args.iter().fold(0, |a, v| a | taint.get(v).copied().unwrap_or(0));
                    let e = taint.entry(phi.value).or_default();
                    if *e | t != *e {
                        *e |= t;
                        changed = true;
                    }
                }
                for inst in &block.insts {
                    let t = inst.reads.iter().fold(0u16, |a, (_, v)| a | taint.get(v).copied().unwrap_or(0));
                    if t == 0 {
                        continue;
                    }
                    for &(r, w) in &inst.writes {
                        if r != Reg::S(EXEC) && r != Reg::S(EXEC + 1) {
                            let e = taint.entry(w).or_default();
                            if *e | t != *e {
                                *e |= t;
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }
    // sinks
    let mut sinks: Vec<(Sink, u16)> = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let t = inst.reads.iter().fold(0u16, |a, (_, v)| a | taint.get(v).copied().unwrap_or(0));
            if let Some(atomic) = is_effect(inst) {
                if atomic.is_some() && inst.writes.iter().any(|(r, _)| matches!(r, Reg::V(_) | Reg::S(_))) {
                    out.atomics_ret += 1;
                }
                if t != 0 {
                    sinks.push((Sink::Effect { block: b, inst: i, atomic }, t));
                }
            }
            if t != 0 && inst.writes.iter().any(|&(r, _)| r == Reg::S(EXEC)) && !inst.name().starts_with("s_or_saveexec") {
                // EXEC from a cross-half value: only counted when it is not a section's restore
                let restore = inst.reads.iter().all(|&(r, _)| matches!(r, Reg::S(_)));
                if !restore || t & !src::SECTION != 0 {
                    sinks.push((Sink::Exec { block: b, inst: i }, t));
                }
            }
        }
        if let Exit::Branch { .. } = block.exit
            && let Some(last) = block.insts.last()
        {
            let t = last.reads.iter().fold(0u16, |a, (_, v)| a | taint.get(v).copied().unwrap_or(0));
            let t = if st.wide.contains(&b) { t | src::ANY } else { t };
            if t != 0 {
                sinks.push((Sink::Branch { block: b }, t));
            }
        }
    }
    out.sinks = sinks;
    let mut sources: Vec<(u16, usize)> = counts.into_iter().collect();
    sources.sort();
    out.sources = sources;
    out
}

/// Scalars (not masks) written in a block only some lanes of the wave run and read in a
/// block they all run: [`larp_shader`]'s `scalar_escapes` idea, by the lane form's guards.
/// A block is "per-lane" when its reach condition is not trivially true.
fn scalar_escapes(p: &Program, st: &Structured) -> Option<Vec<Value>> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let all = st.reach.first().copied()?;
    let per_lane: Vec<bool> = st.reach.iter().map(|&r| r != all).collect();
    let mut def: HashMap<Value, usize> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for inst in &block.insts {
            if !matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. }) && !inst.name().starts_with("v_readfirstlane") && !inst.name().starts_with("v_readlane") {
                continue;
            }
            for &(r, w) in &inst.writes {
                let scalar = match r {
                    Reg::S(c) => c != EXEC && c != EXEC + 1 && !is_mask(w),
                    Reg::Scc => !st.scc_some.contains_key(&w),
                    _ => false,
                };
                if scalar {
                    def.insert(w, b);
                }
            }
        }
    }
    let mut out = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        if per_lane.get(b).copied().unwrap_or(true) {
            continue;
        }
        for phi in &block.phis {
            for &a in &phi.args {
                if def.get(&a).is_some_and(|&d| per_lane.get(d).copied().unwrap_or(false)) {
                    out.push(a);
                }
            }
        }
        for inst in &block.insts {
            for &(_, v) in &inst.reads {
                if def.get(&v).is_some_and(|&d| per_lane.get(d).copied().unwrap_or(false)) {
                    out.push(v);
                }
            }
        }
    }
    out.sort_unstable_by_key(|v| format!("{v:?}"));
    out.dedup();
    Some(out)
}
