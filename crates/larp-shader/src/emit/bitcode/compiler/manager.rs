//! The pass pipeline: an ordered list of steps, each switched on by the
//! registered switches ([`super::registry`]) and the kind of program, run
//! over one [`AnalysisCache`] so that what one step computes the next one
//! reads, until a step reports that it changed what the analysis depends
//! on ([`Preserved`]).
//!
//! The steps the clean-up had before this pipeline existed run as they
//! did, one legacy step each ([`front`], [`mesh_pso_tail`], [`remat`]),
//! keeping no analysis. The ported steps ([`wave_barriers`], [`dead`],
//! [`cs_sink`]) take the control-flow graph, the dominator tree and the
//! def-use chains from the cache and keep the graph, so the graph and the
//! tree are computed once for all three.

use super::super::Module;
use super::super::opt::{
    BARRIER_FENCES, CS_HOT, DEAD, GUARD_REGIONS, GUARDED_FUSE, HOIST, LIVE_RANGE, MESH_PSO_OPT,
    MODULE, MS_PS_HOT, MS_PS_REMAT, WAVE_BARRIERS,
};
use super::analysis::{AnalysisCache, Preserved, Stats};

/// The switches [`front`] reads: every module pass but the ones the later
/// steps run (with none of these on, `optimise_front` does nothing).
const FRONT: u64 = MODULE & !(DEAD | WAVE_BARRIERS | MS_PS_REMAT | BARRIER_FENCES | LIVE_RANGE);
use super::verify::verify_module;

/// What a step did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Outcome {
    pub changed: bool,
    /// What it left as it was (when it changed anything).
    pub kept: Preserved,
}

impl Outcome {
    /// A legacy step: whatever it did, it keeps nothing.
    const LEGACY: Outcome = Outcome {
        changed: true,
        kept: Preserved::Nothing,
    };

    fn kept_cfg(changed: bool) -> Outcome {
        Outcome {
            changed,
            kept: if changed {
                Preserved::Cfg
            } else {
                Preserved::All
            },
        }
    }
}

/// One step of the pipeline.
pub(crate) struct Step {
    pub name: &'static str,
    /// The switches it answers to (it runs when [`Step::enabled`] says so).
    pub switches: u64,
    /// Whether the step runs for this module under these switches.
    pub enabled: fn(&Module, u64) -> bool,
    pub run: fn(&mut Module, &mut AnalysisCache, u64) -> Outcome,
}

/// Every module pass before the barrier clean-up, as the clean-up ran
/// them (`Module::optimise_front`): the rounds of folding, reuse, facts,
/// hoisting and control-flow simplification, then the passes that follow
/// them.
fn front(m: &mut Module, _: &mut AnalysisCache, passes: u64) -> Outcome {
    m.optimise_front(passes);
    Outcome::LEGACY
}

/// [`BARRIER_FENCES`]: group barriers keep their UAV fence only where it
/// orders a UAV access before them against one after them.
fn barrier_fences(m: &mut Module, _: &mut AnalysisCache, _: u64) -> Outcome {
    Outcome {
        changed: m.narrow_barrier_fences(),
        kept: Preserved::Nothing,
    }
}

/// [`WAVE_BARRIERS`]: with [`CS_HOT`], TGSM barriers no LDS access between
/// them and the next needs are dropped; then adjacent barriers merge.
/// Only block bodies change.
fn wave_barriers(m: &mut Module, cache: &mut AnalysisCache, passes: u64) -> Outcome {
    let mut changed = false;
    if passes & CS_HOT != 0 && m.has_barrier_function() {
        let cfg = cache.cfg(m);
        changed |= m.eliminate_redundant_tgsm_barriers_in(&cfg.preds);
    }
    changed |= m.merge_adjacent_barriers();
    Outcome::kept_cfg(changed)
}

/// [`DEAD`]: what nothing with an effect reads leaves the module, and
/// unreached blocks are emptied; the blocks' edges stay.
fn dead(m: &mut Module, cache: &mut AnalysisCache, _: u64) -> Outcome {
    let cfg = cache.cfg(m);
    m.drop_dead_in(&cfg.reached);
    // Which instructions are left is not tracked: report a change.
    Outcome::kept_cfg(true)
}

/// [`MESH_PSO_OPT`]'s last passes: raw load masks narrowed, then values
/// sunk down the dominator tree to their uses.
fn mesh_pso_tail(m: &mut Module, _: &mut AnalysisCache, passes: u64) -> Outcome {
    m.narrow_raw_load_masks_and_sink(passes & GUARDED_FUSE != 0, passes & MS_PS_HOT != 0);
    Outcome::LEGACY
}

/// [`MESH_PSO_OPT`]'s last passes with [`LIVE_RANGE`]: the tail from
/// [`mesh_pso_tail`] through [`live_range`], once sinking as far as the
/// uses go and once only where a move keeps no more values live, the run
/// with the lower register peak kept. The steps it runs are off after it.
fn pressure_tail(m: &mut Module, _: &mut AnalysisCache, passes: u64) -> Outcome {
    m.pressure_tail(passes, passes & GUARDED_FUSE != 0, passes & MS_PS_HOT != 0);
    Outcome::LEGACY
}

/// Whether [`pressure_tail`] runs in place of the steps from
/// [`mesh_pso_tail`] through [`live_range`].
fn pressure_tail_on(p: u64) -> bool {
    p & MESH_PSO_OPT != 0 && p & LIVE_RANGE != 0
}

/// [`CS_HOT`] without [`MESH_PSO_OPT`]: pure values only one side of a
/// branch reads move into that side.
fn cs_sink(m: &mut Module, cache: &mut AnalysisCache, _: u64) -> Outcome {
    if m.blocks.len() < 2 {
        return Outcome::kept_cfg(false);
    }
    let cfg = cache.cfg(m);
    let dom = cache.dom_tree(m);
    let uses = cache.def_use(m);
    Outcome::kept_cfg(m.sink_single_branch_in(&dom, &cfg.edges_in(), &uses))
}

/// [`MS_PS_REMAT`]: cheap values made again at their uses in mesh and
/// pixel programs.
fn remat(m: &mut Module, _: &mut AnalysisCache, _: u64) -> Outcome {
    m.remat_and_drop_dead();
    Outcome::LEGACY
}

/// [`GUARD_REGIONS`] (opt-in): a block's guarded run of selects as a
/// branch and a join. Adds blocks.
fn guard_regions(m: &mut Module, _: &mut AnalysisCache, _: u64) -> Outcome {
    Outcome {
        changed: m.guard_regions(),
        kept: Preserved::Nothing,
    }
}

/// [`LIVE_RANGE`]: register pressure of every stage, after every other
/// step; kept only where the peak is no higher.
fn live_range(m: &mut Module, _: &mut AnalysisCache, _: u64) -> Outcome {
    m.shorten_live_ranges();
    Outcome::LEGACY
}

/// The clean-up, in order.
pub(crate) const STANDARD: &[Step] = &[
    Step {
        name: "front",
        switches: FRONT,
        enabled: |_, p| p & FRONT != 0,
        run: front,
    },
    Step {
        name: "barrier-fences",
        switches: BARRIER_FENCES,
        enabled: |_, p| p & BARRIER_FENCES != 0,
        run: barrier_fences,
    },
    Step {
        name: "wave-barriers",
        switches: WAVE_BARRIERS | CS_HOT,
        enabled: |_, p| p & WAVE_BARRIERS != 0,
        run: wave_barriers,
    },
    Step {
        name: "dead",
        switches: DEAD,
        enabled: |_, p| p & DEAD != 0,
        run: dead,
    },
    Step {
        name: "mesh-pso-tail",
        switches: MESH_PSO_OPT | GUARDED_FUSE | MS_PS_HOT | HOIST,
        enabled: |_, p| p & MESH_PSO_OPT != 0 && !pressure_tail_on(p),
        run: mesh_pso_tail,
    },
    Step {
        name: "pressure-tail",
        switches: MESH_PSO_OPT | LIVE_RANGE | GUARDED_FUSE | MS_PS_HOT | MS_PS_REMAT | GUARD_REGIONS,
        enabled: |_, p| pressure_tail_on(p),
        run: pressure_tail,
    },
    Step {
        name: "cs-sink",
        switches: CS_HOT,
        enabled: |_, p| p & MESH_PSO_OPT == 0 && p & CS_HOT != 0,
        run: cs_sink,
    },
    Step {
        name: "ms-ps-remat",
        switches: MS_PS_REMAT,
        enabled: |m, p| m.is_mesh_or_pixel && p & MS_PS_REMAT != 0 && !pressure_tail_on(p),
        run: remat,
    },
    Step {
        name: "guard-regions",
        switches: GUARD_REGIONS,
        enabled: |_, p| p & GUARD_REGIONS != 0 && !pressure_tail_on(p),
        run: guard_regions,
    },
    Step {
        name: "live-range",
        switches: LIVE_RANGE,
        enabled: |_, p| p & LIVE_RANGE != 0 && !pressure_tail_on(p),
        run: live_range,
    },
];

/// What one run did.
#[derive(Debug, Clone, Default)]
pub(crate) struct Report {
    /// The steps that ran, and whether each changed the module.
    pub ran: Vec<(&'static str, bool)>,
    pub stats: Stats,
}

/// Runs a pipeline of [`Step`]s over a module.
pub(crate) struct PassManager {
    passes: u64,
    pipeline: &'static [Step],
    verify: bool,
}

/// `LARP_SHADER_VERIFY` (with the `diagnostics` feature): check the module
/// after every step, and name the step that broke it.
fn verify_from_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics")
            && std::env::var_os("LARP_SHADER_VERIFY").is_some_and(|v| v != "0")
    })
}

impl PassManager {
    /// The standard pipeline under the switches `passes` (`LARP_SHADER_OPT`
    /// bits).
    pub(crate) fn new(passes: u64) -> Self {
        PassManager {
            passes,
            pipeline: STANDARD,
            verify: verify_from_env(),
        }
    }

    /// Checks the module before the first step and after each one
    /// ([`verify_module`]), panicking with the step's name on a fault.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn verify_each(mut self, on: bool) -> Self {
        self.verify = on;
        self
    }

    pub(crate) fn run(&self, m: &mut Module) -> Report {
        let mut cache = AnalysisCache::default();
        let mut report = Report::default();
        if self.verify {
            check(m, "lowering", 0);
        }
        for step in self.pipeline {
            if !(step.enabled)(m, self.passes) {
                continue;
            }
            let out = (step.run)(m, &mut cache, self.passes);
            cache.invalidate(out.kept);
            report.ran.push((step.name, out.changed));
            if self.verify {
                check(m, step.name, step.switches & self.passes);
            }
        }
        report.stats = cache.stats;
        report
    }
}

fn check(m: &Module, after: &str, switches: u64) {
    if let Err(faults) = verify_module(m) {
        panic!(
            "larp-shader: the module is broken after step `{after}` (switches {:?}):\n  {}",
            super::registry::names(switches),
            faults.join("\n  ")
        );
    }
}
