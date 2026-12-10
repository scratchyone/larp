//! The clean-up's module passes before the barrier clean-up, one pipeline
//! step each, in the order and under the switches the single legacy step
//! `front` (`Module::optimise_front`) ran them in as one block: the
//! switches decide which steps run, and each step's transforms run as they
//! did there, so the module that comes out is the one that block made.
//!
//! The steps keep the [`AnalysisCache`] up to date as they go: every
//! transform runs through [`t`], which keeps the control-flow analyses when
//! the blocks' edges came out as they went in and drops everything
//! otherwise, and the dead-code sweeps between transforms read the reached
//! blocks from the cache ([`dead`]). A step has then already accounted for
//! what it changed, and reports [`Outcome::tracked`].

use super::super::opt::{
    BIT_ALG, BITCAST_CARRIERS, CFG, COALESCE, CS_HOT, DEAD, FACTS, FINITE_MUL, FIXED, FOLD,
    GUARDED_FUSE, HOIST, LOADS, MESH_PSO_OPT, MINCUT_RETYPE, MS_PS_HOT, MS_PS_UNIFORM, NATIVE_BFE,
    REUSE, WRAP,
};
use super::super::{Module, Term};
use super::analysis::{AnalysisCache, Preserved};
use super::manager::{Outcome, Run, Step};

/// The switches under which the value merge runs after a transform.
const MERGE: u32 = FOLD | REUSE | FACTS | LOADS | FIXED;

/// The blocks' edges, exactly: what [`super::analysis::Cfg`] and the
/// analyses built on it are computed from.
fn edges(m: &Module) -> Vec<(u8, usize, usize)> {
    m.blocks
        .iter()
        .map(|b| match b.term {
            None => (0, 0, 0),
            Some(Term::Ret) => (1, 0, 0),
            Some(Term::Br(t)) => (2, t, t),
            Some(Term::CondBr(_, t, f)) => (3, t, f),
        })
        .collect()
}

/// Runs one transform, then drops from the cache what it may have made
/// stale: the per-value analyses always, the control-flow ones only when
/// the edges changed.
fn t(m: &mut Module, cache: &mut AnalysisCache, f: impl FnOnce(&mut Module) -> bool) -> bool {
    let before = edges(m);
    let changed = f(m);
    cache.invalidate(if edges(m) == before {
        Preserved::Cfg
    } else {
        Preserved::Nothing
    });
    changed
}

/// What no effect reads leaves the reached blocks; unreached blocks are
/// emptied. Returns the reached blocks. Only block bodies change.
fn dead(m: &mut Module, cache: &mut AnalysisCache) -> Vec<bool> {
    let cfg = cache.cfg(m);
    m.drop_dead_insts_in(&cfg.reached);
    cache.invalidate(Preserved::Cfg);
    cfg.reached.clone()
}

/// The value merge (folding, reuse, facts and loads, as `passes` says).
fn merge(m: &mut Module, cache: &mut AnalysisCache, passes: u32) -> bool {
    t(m, cache, |m| m.merge(passes))
}

/// After a transform changed the module: dead code out, values merged.
fn tidy(m: &mut Module, cache: &mut AnalysisCache, passes: u32) {
    if passes & DEAD != 0 {
        dead(m, cache);
    }
    if passes & MERGE != 0 {
        merge(m, cache, passes);
    }
}

/// [`MESH_PSO_OPT`], first: packed i64 compares narrowed, zombie waterfall
/// loops removed, loop-invariant code hoisted.
fn mesh_pso_head(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    let (gf, ms, cs) = (passes & GUARDED_FUSE != 0, passes & MS_PS_HOT != 0, passes & CS_HOT != 0);
    let mut changed = t(m, c, Module::narrow_packed_i64_eq);
    if t(m, c, Module::eliminate_zombie_waterfall_loops) {
        changed = true;
        if passes & DEAD != 0 {
            dead(m, c);
        }
    }
    if passes & HOIST != 0 {
        changed |= t(m, c, |m| m.licm(gf, ms, false, cs));
    }
    Outcome::tracked(changed)
}

/// Whether the rounds simplify the control flow.
fn cfg_rounds(passes: u32) -> bool {
    passes & CFG != 0 && passes & FOLD != 0
}

/// The rounds' value merge: everything but [`WRAP`]'s carries.
fn round_merge(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    Outcome::tracked(merge(m, c, passes & !WRAP))
}

/// [`MESH_PSO_OPT`] in the rounds: packed compares and zombie loops again.
fn round_mesh_pso(m: &mut Module, c: &mut AnalysisCache, _: u32) -> Outcome {
    let mut changed = t(m, c, Module::narrow_packed_i64_eq);
    changed |= t(m, c, Module::eliminate_zombie_waterfall_loops);
    Outcome::tracked(changed)
}

/// [`HOIST`]: one instruction for a value several blocks compute (and,
/// with [`MESH_PSO_OPT`], loop-invariant code out of loops).
fn round_hoist(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    let (gf, ms, cs) = (passes & GUARDED_FUSE != 0, passes & MS_PS_HOT != 0, passes & CS_HOT != 0);
    let mut changed = t(m, c, |m| m.hoist(gf, ms, cs));
    if passes & MESH_PSO_OPT != 0 {
        changed |= t(m, c, |m| m.licm(gf, ms, false, cs));
    }
    Outcome::tracked(changed)
}

/// Float phis and bitcast carriers retyped ([`MINCUT_RETYPE`],
/// [`BITCAST_CARRIERS`], or float phis alone), then guarded facts.
fn round_retype(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    let gf = passes & GUARDED_FUSE != 0;
    let ms = passes & MS_PS_HOT != 0;
    let mut changed = false;
    if passes & MINCUT_RETYPE != 0 {
        changed |= t(m, c, |m| m.fold_float_bit_patterns(false));
        changed |= t(m, c, |m| m.retype_bitcast_carriers_mincut_all(ms));
    } else if passes & BITCAST_CARRIERS != 0 {
        changed |= t(m, c, Module::retype_bitcast_carriers_all);
    } else {
        changed |= t(m, c, Module::retype_float_phis);
    }
    changed |= t(m, c, |m| m.simplify_guarded_uses(gf));
    if gf {
        changed |= t(m, c, Module::merge_nested_selects);
    }
    Outcome::tracked(changed)
}

/// [`FOLD`]: operands replaced, unread instructions pruned.
fn prune(m: &mut Module, c: &mut AnalysisCache, _: u32) -> Outcome {
    Outcome::tracked(t(m, c, Module::prune))
}

/// [`CFG`]: dead diamonds emptied first (with [`DEAD`]), then the control
/// flow simplified.
fn round_simplify_cfg(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    let reached = (passes & DEAD != 0).then(|| dead(m, c));
    let (bit_alg, mesh) = (passes & BIT_ALG != 0, passes & MESH_PSO_OPT != 0);
    Outcome::tracked(t(m, c, |m| m.simplify_cfg(reached, bit_alg, mesh)))
}

/// One round of folding, reuse, facts, hoisting and control-flow
/// simplification. Values merged in one round can make two joins the same
/// in the next (a loop's registers that only go round), and a branch that
/// goes one way leaves blocks with one way in.
const ROUND: &[Step] = &[
    Step {
        name: "merge",
        switches: FOLD | REUSE | FACTS | LOADS | FIXED,
        enabled: |_, _| true,
        run: Run::Pass(round_merge),
    },
    Step {
        name: "mesh-pso-narrow",
        switches: MESH_PSO_OPT,
        enabled: |_, p| p & MESH_PSO_OPT != 0,
        run: Run::Pass(round_mesh_pso),
    },
    Step {
        name: "hoist",
        switches: HOIST | MESH_PSO_OPT,
        enabled: |_, p| p & HOIST != 0,
        run: Run::Pass(round_hoist),
    },
    Step {
        name: "retype",
        switches: CFG | MINCUT_RETYPE | BITCAST_CARRIERS | GUARDED_FUSE,
        enabled: |_, p| cfg_rounds(p),
        run: Run::Pass(round_retype),
    },
    Step {
        name: "prune",
        switches: FOLD,
        enabled: |_, p| p & FOLD != 0,
        run: Run::Pass(prune),
    },
    Step {
        name: "simplify-cfg",
        switches: CFG | DEAD,
        enabled: |_, p| cfg_rounds(p),
        run: Run::Pass(round_simplify_cfg),
    },
];

/// [`COALESCE`]: contiguous raw loads merged into wide ones.
fn coalesce(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    let (ms, cs) = (passes & MS_PS_HOT != 0, passes & CS_HOT != 0);
    let changed = t(m, c, |m| m.coalesce_raw_loads(ms, cs));
    if changed && passes & MERGE != 0 {
        merge(m, c, passes & !WRAP);
    }
    Outcome::tracked(changed)
}

/// [`WRAP`]: carries of adds that cannot wrap (the bounds come from
/// [`FOLD`]'s analysis, and the carries fold only once it runs).
fn wrap(m: &mut Module, c: &mut AnalysisCache, _: u32) -> Outcome {
    Outcome::tracked(t(m, c, Module::unwrap_shifted))
}

/// The value merge, [`WRAP`] included.
fn merge_all(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    Outcome::tracked(merge(m, c, passes))
}

const WRAP_ROUND: &[Step] = &[
    Step {
        name: "merge",
        switches: FOLD | REUSE | FACTS | LOADS | FIXED | WRAP,
        enabled: |_, _| true,
        run: Run::Pass(merge_all),
    },
    Step {
        name: "prune",
        switches: FOLD,
        enabled: |_, _| true,
        run: Run::Pass(prune),
    },
];

/// [`CS_HOT`]: raw loads covered by an earlier overlapping one forwarded.
fn forward_loads(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    let changed = t(m, c, |m| m.forward_overlapping_raw_loads(passes));
    if changed {
        tidy(m, c, passes);
    }
    Outcome::tracked(changed)
}

fn uniform_reads_enabled(m: &Module, passes: u32) -> bool {
    (m.is_compute && passes & CS_HOT != 0)
        || (m.is_mesh_or_pixel && passes & MS_PS_UNIFORM != 0)
}

/// Lane reads of a value every lane already has dropped ([`CS_HOT`] in
/// compute, [`MS_PS_UNIFORM`] in mesh and pixel programs).
fn uniform_reads(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    let graphics = m.is_mesh_or_pixel && !m.is_compute;
    let group = m.is_mesh_or_pixel && passes & MS_PS_UNIFORM != 0;
    let changed = t(m, c, |m| m.eliminate_uniform_wave_reads(graphics, group));
    if changed {
        tidy(m, c, passes);
    }
    Outcome::tracked(changed)
}

/// [`FINITE_MUL`]: redundant legacy-multiply zero guards, again while
/// [`BIT_ALG`] (or [`MINCUT_RETYPE`]'s deeper facts) finds more.
fn finite_mul(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    let bit_alg = passes & BIT_ALG != 0;
    let deep_nz = passes & MINCUT_RETYPE != 0;
    let (gf, ms, cs, mesh) = (
        passes & GUARDED_FUSE != 0,
        passes & MS_PS_HOT != 0,
        passes & CS_HOT != 0,
        passes & MESH_PSO_OPT != 0,
    );
    let mut changed = false;
    let max_iters = if deep_nz {
        4
    } else if bit_alg {
        2
    } else {
        1
    };
    for _ in 0..max_iters {
        if !t(m, c, |m| m.simplify_legacy_mul(bit_alg, deep_nz, gf, ms, cs, mesh)) {
            break;
        }
        changed = true;
        if bit_alg && passes & DEAD != 0 {
            dead(m, c);
        }
    }
    if changed && passes & MERGE != 0 {
        merge(m, c, passes);
    }
    Outcome::tracked(changed)
}

/// [`BITCAST_CARRIERS`] or [`MINCUT_RETYPE`] at the end: raw loads and
/// carriers retyped, the legacy multiplies that opens up, then native
/// bitfield extracts ([`NATIVE_BFE`] or [`GUARDED_FUSE`]).
fn retype_tail(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    let mincut = passes & MINCUT_RETYPE != 0;
    let (gf, ms, cs, mesh) = (
        passes & GUARDED_FUSE != 0,
        passes & MS_PS_HOT != 0,
        passes & CS_HOT != 0,
        passes & MESH_PSO_OPT != 0,
    );
    let mut tail_changed = t(m, c, |m| m.retype_raw_buffer_loads(mincut));
    if mincut {
        tail_changed |= t(m, c, |m| m.fold_float_bit_patterns(true));
        tail_changed |= t(m, c, |m| m.retype_bitcast_carriers_mincut_all(ms));
    } else {
        tail_changed |= t(m, c, Module::retype_bitcast_carriers_all);
    }
    if tail_changed && passes & MERGE != 0 {
        merge(m, c, passes);
    }
    let mut changed = tail_changed;
    if mincut && tail_changed {
        let mut again = t(m, c, |m| m.fold_float_bit_patterns(true));
        again |= t(m, c, |m| m.retype_bitcast_carriers_mincut_all(ms));
        if again && passes & MERGE != 0 {
            merge(m, c, passes);
        }
    }
    if ms
        && passes & FINITE_MUL != 0
        && tail_changed
        && t(m, c, |m| m.simplify_legacy_mul(passes & BIT_ALG != 0, mincut, gf, true, cs, mesh))
    {
        tidy(m, c, passes);
    }
    if (passes & NATIVE_BFE != 0 || gf) && t(m, c, |m| m.fold_lshr_and_to_ubfe(cs)) {
        changed = true;
        if passes & DEAD != 0 {
            dead(m, c);
        }
    }
    Outcome::tracked(changed)
}

/// [`GUARDED_FUSE`]: native DXIL operations fused.
fn fuse_dxil_ops(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    let changed = t(m, c, Module::fuse_dxil_ops);
    if changed {
        tidy(m, c, passes);
    }
    Outcome::tracked(changed)
}

/// [`MS_PS_HOT`] with [`HOIST`]: hoisting again, helper lanes pure.
fn ms_ps_hoist(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    let (gf, cs) = (passes & GUARDED_FUSE != 0, passes & CS_HOT != 0);
    let changed = t(m, c, |m| m.hoist(gf, true, cs));
    if changed && passes & MERGE != 0 {
        merge(m, c, passes);
    }
    Outcome::tracked(changed)
}

/// [`MESH_PSO_OPT`], last: zombie loops, anticipable SRV loads and
/// loop-invariant reads hoisted, then the module tidied.
fn mesh_pso_post(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    let (gf, ms, cs) = (passes & GUARDED_FUSE != 0, passes & MS_PS_HOT != 0, passes & CS_HOT != 0);
    let merges = passes & MERGE != 0;
    let mut post_changed = t(m, c, Module::eliminate_zombie_waterfall_loops);
    if passes & HOIST != 0 {
        if t(m, c, |m| m.hoist_anticipable_srv_loads(cs)) {
            post_changed = true;
            if merges {
                merge(m, c, passes);
            }
        }
        post_changed |= t(m, c, |m| m.licm(gf, ms, true, cs));
    }
    if post_changed && merges {
        merge(m, c, passes);
    }
    if passes & DEAD != 0 {
        dead(m, c);
    }
    let bit_alg = passes & BIT_ALG != 0;
    let mut changed = post_changed;
    if passes & CFG != 0 && passes & FOLD != 0 && t(m, c, |m| m.simplify_cfg(None, bit_alg, true)) {
        changed = true;
        if merges {
            merge(m, c, passes);
        }
    }
    if passes & COALESCE != 0 && t(m, c, |m| m.coalesce_raw_loads(ms, cs)) {
        changed = true;
        if merges {
            merge(m, c, passes);
        }
    }
    Outcome::tracked(changed)
}

/// [`CS_HOT`] with [`BIT_ALG`]: `countbits(x) == 0` as `x == 0`.
fn countbits(m: &mut Module, c: &mut AnalysisCache, passes: u32) -> Outcome {
    let changed = t(m, c, Module::fold_countbits_zero_cmps);
    if changed {
        tidy(m, c, passes);
    }
    Outcome::tracked(changed)
}

const FORWARD_LOADS: Step = Step {
    name: "forward-loads",
    switches: CS_HOT | FIXED | LOADS | DEAD,
    enabled: |_, p| p & CS_HOT != 0 && p & (FIXED | LOADS) != 0,
    run: Run::Pass(forward_loads),
};

const UNIFORM_READS: Step = Step {
    name: "uniform-reads",
    switches: CS_HOT | MS_PS_UNIFORM | DEAD,
    enabled: uniform_reads_enabled,
    run: Run::Pass(uniform_reads),
};

/// Every module pass before the barrier clean-up, in order.
pub(super) const FRONT: &[Step] = &[
    Step {
        name: "mesh-pso-head",
        switches: MESH_PSO_OPT | HOIST | DEAD,
        enabled: |_, p| p & MESH_PSO_OPT != 0,
        run: Run::Pass(mesh_pso_head),
    },
    Step {
        name: "rounds",
        switches: FOLD | REUSE | FACTS | LOADS | FIXED | HOIST,
        enabled: |_, p| p & (FOLD | REUSE | FACTS | LOADS | FIXED | HOIST) != 0,
        run: Run::Fixpoint {
            rounds: |p| if cfg_rounds(p) { 6 } else { 4 },
            body: ROUND,
        },
    },
    Step {
        name: "coalesce",
        switches: COALESCE,
        enabled: |_, p| p & COALESCE != 0,
        run: Run::Pass(coalesce),
    },
    Step {
        name: "wrap",
        switches: WRAP | FOLD,
        enabled: |_, p| p & WRAP != 0 && p & FOLD != 0,
        run: Run::Pass(wrap),
    },
    Step {
        name: "wrap-rounds",
        switches: WRAP | FOLD,
        enabled: |_, p| p & WRAP != 0 && p & FOLD != 0,
        run: Run::Fixpoint {
            rounds: |_| 4,
            body: WRAP_ROUND,
        },
    },
    FORWARD_LOADS,
    UNIFORM_READS,
    Step {
        name: "finite-mul",
        switches: FINITE_MUL | BIT_ALG | MINCUT_RETYPE,
        enabled: |_, p| p & FINITE_MUL != 0,
        run: Run::Pass(finite_mul),
    },
    Step {
        name: "retype-tail",
        switches: BITCAST_CARRIERS | MINCUT_RETYPE | GUARDED_FUSE,
        enabled: |_, p| p & (BITCAST_CARRIERS | MINCUT_RETYPE) != 0,
        run: Run::Pass(retype_tail),
    },
    Step {
        name: "fuse-dxil-ops",
        switches: GUARDED_FUSE,
        enabled: |_, p| p & GUARDED_FUSE != 0,
        run: Run::Pass(fuse_dxil_ops),
    },
    Step {
        name: "ms-ps-hoist",
        switches: MS_PS_HOT | HOIST,
        enabled: |_, p| p & MS_PS_HOT != 0 && p & HOIST != 0,
        run: Run::Pass(ms_ps_hoist),
    },
    FORWARD_LOADS,
    UNIFORM_READS,
    Step {
        name: "mesh-pso-post",
        switches: MESH_PSO_OPT | HOIST | CFG | COALESCE | DEAD,
        enabled: |_, p| p & MESH_PSO_OPT != 0,
        run: Run::Pass(mesh_pso_post),
    },
    Step {
        name: "countbits",
        switches: CS_HOT | BIT_ALG,
        enabled: |_, p| p & CS_HOT != 0 && p & BIT_ALG != 0,
        run: Run::Pass(countbits),
    },
];
