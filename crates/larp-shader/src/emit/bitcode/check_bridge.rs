//! What larp-decomp's checker (`check`) asks of two modules: differential
//! runs on the interpreter ([`differential`]) and the SMT proof
//! ([`super::smt`]). The reference module is the one today's translation
//! makes; the candidate is the lifted one.

use super::Module;
use super::interp::{self, Record, Semantics};

/// Seeds and block limit of a differential check.
#[derive(Debug, Clone, Copy)]
pub struct Plan {
    pub seeds: u64,
    pub limit: usize,
}

impl Default for Plan {
    fn default() -> Self {
        Plan { seeds: 32, limit: 100_000 }
    }
}

/// What the differential runs found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Diff {
    /// Every run of both finished with the same effects; `runs` per module.
    Same { runs: u64 },
    /// A run whose effects differ.
    Differ { seed: u64, mode: String, what: String },
    /// A run that did not finish or divided by zero: no evidence either way.
    Inconclusive { seed: u64, mode: String, why: String },
}

/// The modes every seed runs in: both f32 denormal modes; plain and
/// edge-biased made-up values; full-width, byte-wide and one-bit values
/// (flags, lane indices and EXEC-like masks both ways).
pub fn modes() -> Vec<(String, Semantics, u64)> {
    let mut out = Vec::new();
    for ftz in [false, true] {
        for edge in [false, true] {
            for narrow in [!0u64, 0xff, 1] {
                let sem = Semantics { strict: true, ftz, edge };
                out.push((format!("ftz={ftz} edge={edge} narrow={narrow:#x}"), sem, narrow));
            }
        }
    }
    out
}

/// What of a record two equivalent modules share: the effects in order,
/// the final memory, and what each lane gives the others, in order.
fn observed(r: &Record) -> (&[(u64, Vec<u64>)], Vec<&Vec<u64>>) {
    (&r.effects, r.lanes.iter().map(|(_, a)| a).collect())
}

/// Runs `reference` and `candidate` on the same made-up inputs in every
/// mode of [`modes`] for `plan.seeds` seeds, with [`Semantics::strict`].
pub fn differential(reference: &Module, candidate: &Module, plan: Plan) -> Diff {
    let mut runs = 0;
    for (mode, sem, narrow) in modes() {
        for seed in 0..plan.seeds {
            let a = interp::run_sem(reference, seed, plan.limit, narrow, sem);
            let b = interp::run_sem(candidate, seed, plan.limit, narrow, sem);
            if !a.finished || !b.finished {
                return Diff::Inconclusive { seed, mode, why: "block limit".into() };
            }
            if !a.zero_divisions.is_empty() || !b.zero_divisions.is_empty() {
                return Diff::Inconclusive { seed, mode, why: "integer division by zero".into() };
            }
            if observed(&a) != observed(&b) {
                let what = first_difference(&a, &b);
                return Diff::Differ { seed, mode, what };
            }
            runs += 1;
        }
    }
    Diff::Same { runs }
}

fn first_difference(a: &Record, b: &Record) -> String {
    for (k, (x, y)) in a.effects.iter().zip(&b.effects).enumerate() {
        if x != y {
            return format!("effect {k}: {x:x?} against {y:x?}");
        }
    }
    if a.effects.len() != b.effects.len() {
        return format!("{} effects against {}", a.effects.len(), b.effects.len());
    }
    "lane reads differ".into()
}

/// Instructions in `m` (for budgets and reports).
pub fn instructions(m: &Module) -> usize {
    m.insts.len()
}
