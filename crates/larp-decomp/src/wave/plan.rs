//! The wave32 plan of a console wave64 program: for each place a cross-half value is
//! observed ([`classify::Sink`]), either a split-free wave32 form with the proof obligations
//! that make it exact, or a refusal (the program then keeps today's form: split barriers,
//! lane pairs, or the reference DXIL as a whole). Every obligation is either discharged here
//! from the program (marked `discharged`) or handed to T4's checker; nothing is assumed
//! silently. The assumptions about what the console leaves free are listed in
//! [`Assumption`] and documented in docs/wave32.md.

use std::collections::HashSet;

use larp_shader::gfx10::{Fields, Operand};
use larp_shader::ir::{EXEC, Program, Reg, Value};
use larp_shader::structure::{LaneExit, Structured, structure_wide};

use super::classify::{self, Class, Info, Profile, Sink, src};

/// What the console's memory model leaves free that a plan relies on. Each is a statement
/// about every execution the console may produce, not about this program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Assumption {
    /// The relative order in which different waves' atomics on one address take effect is not
    /// fixed on the console (waves of a dispatch run concurrently). An integer atomic with a
    /// commutative, associative op (add, sub-as-add, and, or, xor, min, max) whose return is
    /// unused ends in the same memory for every order: issuing a wave's total as two partial
    /// totals (one per half) gives the same final memory. Exact (integers mod 2^32), no
    /// ordering assumption needed beyond "no other observer reads mid-way", which the console
    /// does not guarantee either (another wave may read between two waves' atomics).
    CommutativeAtomic,
    /// Reservation (`allocation idiom`): a first-lane atomic add of a wave's count returns a
    /// base, lanes take base + prefix. Per half, each half reserves its own run. The set of
    /// slots written is the same contiguous range over the dispatch; which slot holds which
    /// lane's record changes. The console already leaves inter-wave order free, so only a
    /// consumer that relies on a wave's 64 records being adjacent could tell. larp-shader's
    /// `wave_local` makes the same assumption today (`with_local_waves`).
    AppendOrder,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Obligation {
    /// Console lane `l` of wave `w` is host wave `2w + l/32`, lane `l % 32`; thread ids map
    /// identically (the lane-independent class needs no particular mapping, only that every
    /// console thread runs exactly once). Discharged by construction of the dispatch.
    LaneMap,
    /// Every cross-lane read stays inside its aligned 32-lane half (DPP16/DPP8 rows,
    /// `ds_swizzle`, `v_permlane16`/`x16`, `ds_bpermute` per half, quad derivatives). Needs
    /// a host wave = exactly one console half in lane order: the dispatch relabels threads
    /// (today's `wave_base` LDS counter) — or T4 shows the reads only use quad-aligned lanes.
    HalfLocal { reads: usize },
    /// The branch closing `block` is taken by the whole console wave when some lane has its
    /// condition. Per half it is taken when some lane *of the half* has it. Exact because:
    /// (a) the side taken on "some lane" is a skip region R (the other successor is R's
    /// immediate post-dominator), (b) every vector instruction in R runs only in lanes with
    /// the condition (lane-form guard implication, checked with the BDDs), (c) R has no
    /// barrier, no scalar memory effect, no `s_sendmsg`, no whole-wave section, and (d) no
    /// scalar or mask value defined in R is read outside it. A half with no lane holding the
    /// condition then has no lane that the console would run in R and nothing in R it could
    /// observe; skipping R is the console's behaviour for its lanes.
    HalfBranch { block: usize, discharged: bool },
    /// Integer atomic at (block, inst) whose operand is a wave total: issue the half total.
    HalfAtomic { block: usize, inst: usize, op: &'static str, assumption: Assumption },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Native wave32, no group barrier, no LDS exchange, no lane relabelling.
    Plain32,
    /// Native wave32; the obligations hold (all discharged here or by T4).
    Wave32(Vec<Obligation>),
    /// No split-free form proven: why (first reason), the sink.
    Refused(&'static str, Option<Sink>),
}

impl Verdict {
    pub fn name(&self) -> &'static str {
        match self {
            Verdict::Plain32 => "plain32",
            Verdict::Wave32(_) => "wave32",
            Verdict::Refused(..) => "refused",
        }
    }
}

/// Immediate post-dominators (None: exits / unreachable from the exit).
pub fn ipdom(p: &Program) -> Vec<Option<usize>> {
    let n = p.blocks.len();
    let exit = n; // virtual exit
    let succ: Vec<Vec<usize>> = p
        .blocks
        .iter()
        .map(|b| {
            let s = classify::succs(&b.exit);
            if s.is_empty() { vec![exit] } else { s }
        })
        .collect();
    // iterative dataflow on bitsets (programs are small: hundreds of blocks)
    let all: Vec<bool> = vec![true; n + 1];
    let mut pd: Vec<Vec<bool>> = vec![all; n + 1];
    pd[exit] = (0..=n).map(|i| i == exit).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            let mut new: Vec<bool> = vec![true; n + 1];
            for &s in &succ[b] {
                for i in 0..=n {
                    new[i] &= pd[s][i];
                }
            }
            new[b] = true;
            if new != pd[b] {
                pd[b] = new;
                changed = true;
            }
        }
    }
    (0..n)
        .map(|b| {
            // the strict post-dominator that every other strict post-dominator post-dominates
            let strict: Vec<usize> = (0..n).filter(|&i| i != b && pd[b][i]).collect();
            strict.iter().copied().find(|&c| strict.iter().all(|&o| o == c || pd[c][o]))
        })
        .collect()
}

/// Blocks reachable from `from` without passing `stop`.
fn region(p: &Program, from: usize, stop: Option<usize>) -> Vec<usize> {
    let mut seen = HashSet::new();
    let mut work = vec![from];
    while let Some(b) = work.pop() {
        if Some(b) == stop || !seen.insert(b) {
            continue;
        }
        work.extend(classify::succs(&p.blocks[b].exit));
    }
    let mut v: Vec<usize> = seen.into_iter().collect();
    v.sort_unstable();
    v
}

/// [`Obligation::HalfBranch`] (a)–(d) for the branch closing `b`; Err(reason).
fn half_branch(p: &Program, st0: &Structured, pdom: &[Option<usize>], b: usize) -> Result<(), &'static str> {
    // The plain lane form takes a mask branch per lane (each lane by its own bit), so its
    // reach inside the region already assumes what is to be shown. The form with this one
    // branch taken by the whole wave keeps the console's EXEC as guards past it.
    if st0.wave_any.get(b).copied().flatten().is_none() {
        return Ok(());
    }
    let wide: HashSet<usize> = [b].into_iter().collect();
    let st = &structure_wide(p, &wide).map_err(|_| "the wave-wide form of the branch does not structure")?;
    let LaneExit::Branch { when, taken, not_taken } = st.exits[b] else {
        return Err("a branch the lane form does not know");
    };
    // which side the wave takes on "some lane": wave_any true → taken on any(when);
    // false → taken when all, i.e. not_taken on any(!when). A uniform branch (no wave_any) has
    // the same condition in every lane: always fine per half.
    // `cond`, `pol`: the lane condition of the side and whether it is `when` or its negation
    let (side, cond, pol) = match st.wave_any.get(b).copied().flatten() {
        Some(true) => (taken, when, true),
        Some(false) => (not_taken, when, false),
        None => return Ok(()),
    };
    let other = if side == taken { not_taken } else { taken };
    let join = pdom[b];
    if join != Some(other) {
        return Err("the branch is not a skip (its other side has code of its own)");
    }
    let r = region(p, side, join);
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let inside: HashSet<usize> = r.iter().copied().collect();
    let mut defined: HashSet<Value> = HashSet::new();
    for &rb in &r {
        for (i, inst) in p.blocks[rb].insts.iter().enumerate() {
            let n = inst.name();
            if n == "s_barrier" {
                return Err("a barrier in the region");
            }
            if n.starts_with("s_store") || n.starts_with("s_buffer_store") || n.starts_with("s_atomic")
                || n.starts_with("s_buffer_atomic") || n.starts_with("s_sendmsg") || n.starts_with("ds_gws")
                || matches!(&inst.fields, Fields::Ds { gds: true, .. })
            {
                return Err("a scalar effect in the region");
            }
            if n.starts_with("s_or_saveexec") && matches!(&inst.fields, Fields::Sop { src, .. } if src.iter().any(|o| matches!(o, Operand::Const(193)))) {
                return Err("a whole-wave section in the region");
            }
            let vector = !matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. });
            if vector {
                // lanes that run it: reach of the block and the instruction's guard
                let mut all = vec![(st.reach[rb], true), (cond, !pol)];
                if let Some(Some(g)) = st.guards.get(rb).and_then(|g| g.get(i)) {
                    all.push((*g, true));
                }
                if st.bools.meet(&all) {
                    return Err("a vector instruction in the region runs in lanes without the condition");
                }
            }
            for &(r, w) in &inst.writes {
                if matches!(r, Reg::S(_) | Reg::Scc) && r != Reg::S(EXEC) && r != Reg::S(EXEC + 1) {
                    defined.insert(w);
                }
            }
        }
        for phi in &p.blocks[rb].phis {
            if !matches!(phi.reg, Reg::V(_)) {
                defined.insert(phi.value);
            }
        }
    }
    for (ob, block) in p.blocks.iter().enumerate() {
        if inside.contains(&ob) {
            continue;
        }
        let reads_inside = |v: &Value| defined.contains(v);
        if block.phis.iter().any(|phi| !matches!(phi.reg, Reg::V(_)) && phi.args.iter().any(reads_inside)) {
            return Err("a scalar or mask from the region read after it");
        }
        for inst in &block.insts {
            if inst.reads.iter().any(|(r, v)| !matches!(r, Reg::V(_)) && reads_inside(v)) {
                let _ = is_mask;
                return Err("a scalar or mask from the region read after it");
            }
        }
    }
    Ok(())
}

/// The plan for `p`.
pub fn plan(p: &Program, st: &Structured, _info: Info, prof: &Profile) -> Verdict {
    if !p.wave64 {
        return Verdict::Plain32;
    }
    let class = prof.class();
    match class {
        Class::Independent => return Verdict::Plain32,
        Class::HalfLocal => return Verdict::Wave32(vec![Obligation::LaneMap, Obligation::HalfLocal { reads: prof.half_local }]),
        _ => {}
    }
    let pdom = ipdom(p);
    let mut obl = vec![Obligation::LaneMap];
    if prof.half_local > 0 {
        obl.push(Obligation::HalfLocal { reads: prof.half_local });
    }
    for &(sink, kinds) in &prof.sinks {
        let hard = kinds & (src::LDS | src::PERMUTE | src::READLANE | src::FIRSTLANE | src::MASK_DATA | src::ESCAPE);
        if hard != 0 {
            let why = if hard & src::LDS != 0 {
                "LDS shared between the halves without a barrier"
            } else if hard & src::PERMUTE != 0 {
                "ds_permute across the halves"
            } else if hard & src::ESCAPE != 0 {
                "a scalar from a per-lane region read where every lane runs"
            } else if hard & src::MASK_DATA != 0 {
                "lane mask bits read as data"
            } else {
                "a lane read by number or a varying first-lane read"
            };
            return Verdict::Refused(why, Some(sink));
        }
        match sink {
            Sink::Branch { block } => {
                if kinds & (src::SECTION | src::COUNT | src::MBCNT) != 0 && kinds & src::ANY == 0 {
                    return Verdict::Refused("a branch on a wave total", Some(sink));
                }
                match half_branch(p, st, &pdom, block) {
                    Ok(()) => obl.push(Obligation::HalfBranch { block, discharged: true }),
                    Err(why) => return Verdict::Refused(why, Some(sink)),
                }
            }
            Sink::Effect { block, inst, atomic: Some(op) } => {
                let commutative = ["_add", "_or", "_and", "_xor", "_min", "_max", "_umin", "_umax", "_smin", "_smax", "_inc", "_sub"]
                    .iter()
                    .any(|s| op.contains(s))
                    && !op.contains("_f32")
                    && !op.contains("fadd")
                    && !op.contains("fmin")
                    && !op.contains("fmax");
                if !commutative {
                    return Verdict::Refused("a wave total into a non-commutative or float atomic", Some(sink));
                }
                let used = p.blocks[block].insts[inst].writes.iter().any(|(r, _)| matches!(r, Reg::V(_) | Reg::S(_)));
                let assumption = if used { Assumption::AppendOrder } else { Assumption::CommutativeAtomic };
                obl.push(Obligation::HalfAtomic { block, inst, op, assumption });
            }
            Sink::Effect { .. } => {
                return Verdict::Refused("a wave total stored as data (needs a groupshared combine: a barrier)", Some(sink));
            }
            Sink::Exec { .. } => return Verdict::Refused("EXEC set from a wave total", Some(sink)),
        }
    }
    Verdict::Wave32(obl)
}
