//! Test support: [`verify_pass`], the one-line check of any registered
//! pass. It runs the pass on a copy of a module through the
//! [`PassManager`] (checking the module's structure after every step),
//! then runs the module before and after on the CPU interpreter
//! (`interp`) over a number of seeds, each with the made-up inputs cut to
//! a few widths so that branches on small values go both ways, and
//! compares what the two runs did (`cfg_tests::same_effects`). With a
//! program built as a whole [`Shader`] ([`verify_pass_on_shader`]), the
//! containers made without and with the pass also go through `dxil.dll`'s
//! validator where the tests run on Windows.

use super::super::Module;
use super::super::cfg_tests::same_effects;
use super::super::interp::{Record, name_hash, run_narrow};
use super::PassManager;
use super::registry;
use super::verify::verify_module;
use crate::emit::shader::Shader;

/// How hard [`verify_pass_with`] looks.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Options {
    /// Seeds per input width.
    pub seeds: u64,
    /// Blocks a run may enter.
    pub limit: usize,
    /// Calls (`dx.op.` names without the prefix) left out of the comparison:
    /// one thread run on the CPU cannot tell what a barrier is for, so a
    /// pass over barriers compares the rest.
    pub ignore_calls: &'static [&'static str],
}

impl Default for Options {
    fn default() -> Self {
        Options {
            seeds: 32,
            limit: 3000,
            ignore_calls: &[],
        }
    }
}

/// The widths the made-up inputs are cut to.
const NARROW: [u64; 3] = [!0, 0xff, 0x3];

/// What [`verify_pass_with`] saw.
#[derive(Debug, Clone)]
pub(crate) struct Verdict {
    /// The switches the spec named.
    pub passes: u64,
    /// The pipeline's steps that ran, and whether each changed the module.
    pub ran: Vec<(&'static str, bool)>,
    /// Interpreter runs compared, and how many reached `ret`.
    pub runs: u64,
    pub finished: u64,
    /// Whether the containers went through the validator (Windows).
    pub validated: bool,
}

impl Verdict {
    /// Whether any step changed the module.
    pub(crate) fn changed(&self) -> bool {
        self.ran.iter().any(|r| r.1)
    }
}

/// The switches `spec` names (registry names: `"dead"`, `"cs-hot,wave-barriers"`).
fn switches(spec: &str) -> u64 {
    let (passes, unknown) = registry::apply(0, spec);
    assert!(
        unknown.is_empty(),
        "verify_pass: no pass is named {unknown:?}"
    );
    passes
}

/// [`verify_pass_with`] with the default [`Options`].
pub(crate) fn verify_pass(spec: &str, m: &Module) -> Verdict {
    verify_pass_with(spec, m, Options::default())
}

/// Runs the passes `spec` names on a copy of `m` and checks the result
/// (see the module's documentation); panics naming the first fault.
pub(crate) fn verify_pass_with(spec: &str, m: &Module, opts: Options) -> Verdict {
    let passes = switches(spec);
    if let Err(faults) = verify_module(m) {
        panic!(
            "verify_pass({spec}): the module given is broken:\n  {}",
            faults.join("\n  ")
        );
    }
    let mut after = m.clone();
    let report = PassManager::new(passes).verify_each(true).run(&mut after);
    let ignored: Vec<u64> = opts.ignore_calls.iter().map(|n| name_hash(n)).collect();
    let run = |m: &Module, seed, narrow| {
        let mut r: Record = run_narrow(m, seed, opts.limit, narrow);
        r.effects.retain(|e| !ignored.contains(&e.0));
        r
    };
    let mut runs = 0;
    let mut finished = 0;
    for seed in 0..opts.seeds {
        for narrow in NARROW {
            let x = run(m, seed, narrow);
            let y = run(&after, seed, narrow);
            if let Err(e) = same_effects(&x, &y) {
                panic!("verify_pass({spec}): seed {seed}, inputs cut to {narrow:#x}: {e}");
            }
            runs += 1;
            finished += u64::from(x.finished);
        }
    }
    Verdict {
        passes,
        ran: report.ran,
        runs,
        finished,
        validated: false,
    }
}

/// [`verify_pass_with`] on the module of the program `build` makes, and on
/// Windows the validator on its containers made without and with the
/// passes.
pub(crate) fn verify_pass_on_shader(
    spec: &str,
    build: impl Fn() -> Shader,
    opts: Options,
) -> Verdict {
    let mut s = build();
    s.set_opt_context();
    let mut verdict = verify_pass_with(spec, &s.m, opts);
    let passes = verdict.passes;
    let containers = [
        build().finish_with_passes(0),
        build().finish_with_passes(passes),
    ];
    #[cfg(windows)]
    {
        use crate::emit::validator::Validator;
        if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
            for (which, mut c) in ["without", "with"].into_iter().zip(containers) {
                if let Err(e) = v.validate(&mut c) {
                    panic!(
                        "verify_pass({spec}): the container {which} the passes fails validation: {e}"
                    );
                }
            }
            verdict.validated = true;
        }
    }
    #[cfg(not(windows))]
    {
        drop(containers);
        verdict.validated = false;
    }
    verdict
}
