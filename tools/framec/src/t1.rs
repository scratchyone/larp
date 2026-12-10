//! T1 temporal memoization: owned by HOME-2986 / HOME-3008 (semantics in
//! their DESIGN.md section 2: key = static + dynamic + versions, early
//! cutoff, U vs P). This module is the hook the whole-frame report calls;
//! the analysis itself lands here from that thread, on this crate's IR
//! (`Node::rd` / `Node::wprior` reaching definitions, `Node::unk_before`,
//! `Node::oh`, `Node::extra`, `Timing::share_ms`).

use crate::ir::Ir;
use crate::timing::Timing;

#[derive(Clone, Debug, Default)]
pub struct T1Opts {}

#[derive(Clone, Debug, Default)]
pub struct T1Frame {
    pub f: u64,
    /// (metric, ms) rows, printed as given.
    pub rows: Vec<(String, f64)>,
}

#[derive(Clone, Debug, Default)]
pub struct T1Report {
    pub frames: Vec<T1Frame>,
    pub notes: Vec<String>,
}

pub fn analyze(_ir: &Ir, _t: &Timing, _opts: &T1Opts) -> T1Report {
    T1Report { frames: Vec::new(), notes: vec!["T1 not in this build yet (HOME-3008 is porting it onto this IR)".into()] }
}
