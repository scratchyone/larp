//! The pass pipeline: an ordered list of steps, each switched on by the
//! registered switches ([`super::registry`]) and the kind of program, run
//! over one [`AnalysisCache`] so that what one step computes the next one
//! reads, until a step reports that it changed what the analysis depends
//! on ([`Preserved`]).
//!
//! The module passes before the barrier clean-up are one step each
//! ([`super::front`]); the rounds of folding, reuse, facts, hoisting and
//! control-flow simplification are a [`Run::Fixpoint`] over their steps.
//! Those steps keep the cache as they go, so the control-flow graph, the
//! dominator tree and the reached blocks outlive every transform that
//! leaves the edges as they were. Two steps still run as legacy steps
//! keeping no analysis ([`mesh_pso_tail`], [`remat`]); the ported ones
//! ([`wave_barriers`], [`dead`], [`cs_sink`]) take the graph, the dominator
//! tree and the def-use chains from the cache and keep the graph.
//!
//! After the standard pipeline, the opt-in steps ([`OPT_IN`]) answer to
//! environment switches instead of `LARP_SHADER_OPT` bits:
//! `LARP_OPT_MIDIR_PRESSURE=1` runs the mid-level IR's Pressure mode
//! (`larp-midir`, when the program links it) on compute programs.

use super::super::Module;
use super::super::opt::{
    CS_HOT, DEAD, GUARDED_FUSE, HOIST, MESH_PSO_OPT, MODULE, MS_PS_HOT, MS_PS_REMAT, WAVE_BARRIERS,
};
use super::analysis::{AnalysisCache, Preserved, Stats};

/// The switches the front steps read: every module pass but the ones the
/// later steps run (with none of these on, no front step runs).
const FRONT: u32 = MODULE & !(DEAD | WAVE_BARRIERS | MS_PS_REMAT);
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

    /// A step that kept the cache up to date itself as it went.
    pub(super) fn tracked(changed: bool) -> Outcome {
        Outcome {
            changed,
            kept: Preserved::All,
        }
    }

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
    pub switches: u32,
    /// Whether the step runs for this module under these switches.
    pub enabled: fn(&Module, u32) -> bool,
    pub run: Run,
}

/// What a step does.
#[derive(Clone, Copy)]
pub(crate) enum Run {
    /// One pass.
    Pass(fn(&mut Module, &mut AnalysisCache, u32) -> Outcome),
    /// The steps in order, once.
    Steps(&'static [Step]),
    /// The steps in order, again while any of them changed the module, at
    /// most `rounds(switches)` times.
    Fixpoint {
        rounds: fn(u32) -> usize,
        body: &'static [Step],
    },
}

/// [`WAVE_BARRIERS`]: with [`CS_HOT`], TGSM barriers no LDS access between
/// them and the next needs are dropped; then adjacent barriers merge.
/// Only block bodies change.
fn wave_barriers(m: &mut Module, cache: &mut AnalysisCache, passes: u32) -> Outcome {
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
fn dead(m: &mut Module, cache: &mut AnalysisCache, _: u32) -> Outcome {
    let cfg = cache.cfg(m);
    m.drop_dead_in(&cfg.reached);
    // Which instructions are left is not tracked: report a change.
    Outcome::kept_cfg(true)
}

/// [`MESH_PSO_OPT`]'s last passes: raw load masks narrowed, then values
/// sunk down the dominator tree to their uses.
fn mesh_pso_tail(m: &mut Module, _: &mut AnalysisCache, passes: u32) -> Outcome {
    m.narrow_raw_load_masks_and_sink(passes & GUARDED_FUSE != 0, passes & MS_PS_HOT != 0);
    Outcome::LEGACY
}

/// [`CS_HOT`] without [`MESH_PSO_OPT`]: pure values only one side of a
/// branch reads move into that side.
fn cs_sink(m: &mut Module, cache: &mut AnalysisCache, _: u32) -> Outcome {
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
fn remat(m: &mut Module, _: &mut AnalysisCache, _: u32) -> Outcome {
    m.remat_and_drop_dead();
    Outcome::LEGACY
}

/// The clean-up, in order.
pub(crate) const STANDARD: &[Step] = &[
    Step {
        name: "front",
        switches: FRONT,
        enabled: |_, p| p & FRONT != 0,
        run: Run::Steps(super::front::FRONT),
    },
    Step {
        name: "wave-barriers",
        switches: WAVE_BARRIERS | CS_HOT,
        enabled: |_, p| p & WAVE_BARRIERS != 0,
        run: Run::Pass(wave_barriers),
    },
    Step {
        name: "dead",
        switches: DEAD,
        enabled: |_, p| p & DEAD != 0,
        run: Run::Pass(dead),
    },
    Step {
        name: "mesh-pso-tail",
        switches: MESH_PSO_OPT | GUARDED_FUSE | MS_PS_HOT | HOIST,
        enabled: |_, p| p & MESH_PSO_OPT != 0,
        run: Run::Pass(mesh_pso_tail),
    },
    Step {
        name: "cs-sink",
        switches: CS_HOT,
        enabled: |_, p| p & MESH_PSO_OPT == 0 && p & CS_HOT != 0,
        run: Run::Pass(cs_sink),
    },
    Step {
        name: "ms-ps-remat",
        switches: MS_PS_REMAT,
        enabled: |m, p| m.is_mesh_or_pixel && p & MS_PS_REMAT != 0,
        run: Run::Pass(remat),
    },
];

/// `LARP_OPT_MIDIR_PRESSURE=1`: the mid-level IR's Pressure mode on compute
/// programs, when a pass is registered for it (`larp_midir::install`).
fn midir_pressure_enabled(m: &Module, _: u32) -> bool {
    cfg!(feature = "midir") && m.is_compute && super::super::super::midir_pressure()
}

#[cfg(feature = "midir")]
fn midir_pressure(m: &mut Module, _: &mut AnalysisCache, _: u32) -> Outcome {
    Outcome {
        changed: super::super::bridge::run_pressure(m),
        kept: Preserved::Nothing,
    }
}

#[cfg(not(feature = "midir"))]
fn midir_pressure(_: &mut Module, _: &mut AnalysisCache, _: u32) -> Outcome {
    Outcome::tracked(false)
}

/// The steps after [`STANDARD`] that no `LARP_SHADER_OPT` bit turns on,
/// each answering to an environment switch (`larp_shader::SWITCHES`).
pub(crate) const OPT_IN: &[Step] = &[Step {
    name: "midir-pressure",
    switches: 0,
    enabled: midir_pressure_enabled,
    run: Run::Pass(midir_pressure),
}];

/// What one run did.
#[derive(Debug, Clone, Default)]
pub(crate) struct Report {
    /// The steps that ran, and whether each changed the module.
    pub ran: Vec<(&'static str, bool)>,
    pub stats: Stats,
}

/// Runs a pipeline of [`Step`]s over a module.
pub(crate) struct PassManager {
    passes: u32,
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
    pub(crate) fn new(passes: u32) -> Self {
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
        self.run_steps(self.pipeline, m, &mut cache, &mut report);
        if self.passes != 0 {
            self.run_steps(OPT_IN, m, &mut cache, &mut report);
        }
        report.stats = cache.stats;
        report
    }

    /// Runs the enabled steps in order; whether any changed the module.
    fn run_steps(
        &self,
        steps: &'static [Step],
        m: &mut Module,
        cache: &mut AnalysisCache,
        report: &mut Report,
    ) -> bool {
        let mut changed = false;
        for step in steps {
            if !(step.enabled)(m, self.passes) {
                continue;
            }
            match step.run {
                Run::Pass(run) => {
                    let out = run(m, cache, self.passes);
                    cache.invalidate(out.kept);
                    report.ran.push((step.name, out.changed));
                    changed |= out.changed;
                    if self.verify {
                        check(m, step.name, step.switches & self.passes);
                    }
                }
                Run::Steps(body) => changed |= self.run_steps(body, m, cache, report),
                Run::Fixpoint { rounds, body } => {
                    for _ in 0..rounds(self.passes) {
                        if !self.run_steps(body, m, cache, report) {
                            break;
                        }
                        changed = true;
                    }
                }
            }
        }
        changed
    }
}

fn check(m: &Module, after: &str, switches: u32) {
    if let Err(faults) = verify_module(m) {
        panic!(
            "larp-shader: the module is broken after step `{after}` (switches {:?}):\n  {}",
            super::registry::names(switches),
            faults.join("\n  ")
        );
    }
}
