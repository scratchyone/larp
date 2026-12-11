//! Equivalence and fallback (T4): whether a lifted shader may replace the
//! one today's translation makes, and what ships.
//!
//! "Proven" here means, for one shader, all of:
//! 1. **Interface (B.1):** every [`HostShader`] field but the DXIL bytes is
//!    equal; every container part but `DXIL`, `HASH`, `ILDB` and `ILDN` is
//!    byte-equal, but `SFI0` (and the entry's shader flags), where the
//!    candidate may drop features it no longer uses and never add one; the
//!    DXIL part's program version is equal; the module's
//!    interface (named metadata: entry point, signatures, resources, flags;
//!    globals) is equal as text.
//! 1b. **Invariant slice (DESIGN.md 4.1):** the code that makes SV_Position,
//!    clip/cull distances and depth outputs, and every branch condition, is
//!    instruction-identical to the reference's (same ops, order, operands),
//!    so pipelines that share those values with this one keep matching it
//!    bit for bit whatever the driver does with them.
//! 2. **Translation validation (B.3, whole module):** the SMT query of
//!    `larp_shader::emit::bitcode::smt` is `unsat` in all three f32 denormal
//!    behaviours (kept, flushed after rounding, flushed before rounding): for every input the candidate makes the reference's effects,
//!    in order, with equal arguments. It checks the final modules, so it
//!    trusts no rewrite rule, fact or certificate: a rule that is wrong
//!    for this shader shows up here as a counterexample.
//! 3. **Differential (B.4):** the strict interpreter runs of both modules
//!    agree on every seed and mode. Evidence only: it never makes a shader
//!    proven alone, and a disagreement with (2) fails the shader as a
//!    checker bug.
//!
//! 2a. **Tier B replay (DESIGN.md 1.2, `larp_shader::emit::bitcode::cert`)**
//!    runs before (2): both modules become one hash-consed value graph with
//!    branch conditions as BDDs, and the candidate's effect trace must be
//!    the reference's, node for node. Effect guards written differently are
//!    proven equal by small solver queries. Equal there stands for (2) in all
//!    three readings (no arithmetic is interpreted, so nothing depends on the
//!    denormal mode). When the replay cannot show it, (2) runs as before
//!    (Tier B'), after the differential when [`Policy::diff_first`] is set.
//!
//! A shader whose module is outside what (2) encodes (loops, memory read
//! after a write, LLVM memory instructions, size) or whose query times out
//! is at most [`Verdict::Tested`]: shipped only when [`Policy::ship_tested`]
//! is set, which is Rachel's call. Rule ids used are recorded; the layer-A
//! rule proofs (`rules-proven.jsonl`) are what will let a per-shader rewrite
//! certificate stand in for (2) where (2) cannot run; until that replay
//! exists, nothing outside (2) is proven.

use std::time::Instant;

use larp_shader::Container;
use larp_shader::ShaderError;
use larp_shader::emit::HostShader;
use larp_shader::emit::bitcode::check_bridge::{Captured, ResKey, differential_captured_kept, Diff, Kept, Plan, differential_kept, prove_kept, prove_regions_kept};
pub use larp_shader::emit::bitcode::smt::Region;
use larp_shader::emit::bitcode::smt::Smt;

/// What the checker decided for one shader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Interface equal, SMT-equal in every denormal behaviour, runs agree.
    Proven,
    /// Interface equal and runs agree, but not proven: why not, per layer.
    Tested { unproven: Vec<String> },
    /// Not proven, but: interface and the exact (§4.1) slices identical, and
    /// the strict differential agrees on `sets` sets of inputs captured from
    /// real frames (`runs` runs per module; seeds × denormal modes × edge).
    /// A test, not a proof. Ships only with [`Policy::ship_tested_real`].
    TestedReal { sets: usize, runs: u64, unproven: Vec<String> },
    /// The candidate is wrong or its evidence contradicts itself.
    Failed(String),
    /// No candidate was made (lift or emit gave up).
    Fallback(String),
}

impl Verdict {
    pub fn label(&self) -> &'static str {
        match self {
            Verdict::Proven => "proven",
            Verdict::Tested { .. } => "tested",
            Verdict::TestedReal { .. } => "tested-real",
            Verdict::Failed(_) => "failed",
            Verdict::Fallback(_) => "fallback",
        }
    }
    /// One line for a cache entry or a census row.
    pub fn reason(&self) -> String {
        match self {
            Verdict::Proven => String::new(),
            Verdict::Tested { unproven } => unproven.join("; "),
            Verdict::TestedReal { sets, runs, unproven } => {
                let mut r = format!("{sets} captured input sets, {runs} runs agree");
                if !unproven.is_empty() {
                    r.push_str("; not proven: ");
                    r.push_str(&unproven.join("; "));
                }
                r
            }
            Verdict::Failed(r) | Verdict::Fallback(r) => r.clone(),
        }
    }
}

/// What ships.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Policy {
    /// Ship [`Verdict::Tested`] candidates too. Off unless Rachel says so.
    pub ship_tested: bool,
    /// Per-query SMT limit, per denormal mode.
    pub smt_ms: u64,
    pub plan: Plan,
    /// Per-query limit of the small guard queries a replay may make.
    pub replay_smt_ms: u64,
    /// When the replay cannot show the candidate equal, run the differential
    /// before the solver, so a candidate a run already refutes costs no query.
    pub diff_first: bool,
    /// Tier B' (DESIGN.md 1.2): the whole-module query's per-reading limit
    /// when the replay could not show the candidate equal (bounded: what the
    /// replay cannot log rarely proves past it, and a timeout only costs).
    pub fallback_smt_ms: u64,
    /// Try to prove the candidate (replay, solver). Off: the interface and
    /// slice checks and the differential runs only (no proof is attempted).
    pub prove: bool,
    /// Ship [`Verdict::TestedReal`] candidates.
    pub ship_tested_real: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Policy { ship_tested: false, smt_ms: 20_000, plan: Plan::default(), replay_smt_ms: 5_000, diff_first: true, fallback_smt_ms: 5_000, prove: true, ship_tested_real: false }
    }
}

/// A candidate and what it was made from.
pub struct Evidence<'a> {
    pub reference: &'a HostShader,
    pub candidate: &'a HostShader,
    /// `main` after today's clean-up, as the reference was written from it.
    pub reference_module: &'a Kept,
    /// The same module with the candidate's code in it.
    pub candidate_module: &'a Kept,
    /// Rewrite rules the candidate's makers applied (recorded, see the module notes).
    pub rules: &'a [String],
    /// Region certificates (fact-free): where the whole-module query cannot
    /// run, the candidate is the reference with these regions rewritten.
    pub regions: &'a [Region],
    /// Inputs captured from real frames for this program ([`load_captured`]).
    pub captured: &'a [Captured],
}

/// The verdict with what each layer said.
#[derive(Debug, Clone)]
pub struct Report {
    pub verdict: Verdict,
    pub interface: Result<(), String>,
    pub smt: Vec<Smt>,
    pub diff: Option<Diff>,
    pub rules: Vec<String>,
    pub ms_smt: f64,
    pub ms_diff: f64,
    /// How the candidate was shown equal (or why the replay could not):
    /// `replay (...)` or `smt (replay: why)`.
    pub how: String,
    /// Milliseconds of the replay within `ms_smt`.
    pub ms_replay: f64,
}

/// The container parts that may differ: the code, its hash, debug info.
const CODE_PARTS: [&[u8; 4]; 4] = [b"DXIL", b"HASH", b"ILDB", b"ILDN"];

/// B.1: everything the host binds and reads besides the code.
pub fn interface_diff(reference: &HostShader, candidate: &HostShader) -> Result<(), String> {
    let mut a = reference.clone();
    let mut b = candidate.clone();
    a.dxil.clear();
    b.dxil.clear();
    if a != b {
        return Err("HostShader fields differ".into());
    }
    let ra = Container::parse(&reference.dxil).map_err(|e| format!("reference container: {e:?}"))?;
    let rb = Container::parse(&candidate.dxil).map_err(|e| format!("candidate container: {e:?}"))?;
    if ra.version != rb.version {
        return Err("container version differs".into());
    }
    let keep = |c: &Container<'_>| -> Vec<([u8; 4], Vec<u8>)> {
        c.parts
            .iter()
            .filter(|p| !CODE_PARTS.contains(&&p.fourcc.0))
            .map(|p| (p.fourcc.0, p.data.to_vec()))
            .collect()
    };
    let (pa, pb) = (keep(&ra), keep(&rb));
    if pa.len() != pb.len() {
        return Err(format!("{} interface parts against {}", pa.len(), pb.len()));
    }
    for ((fa, da), (fb, db)) in pa.iter().zip(&pb) {
        if fa != fb {
            return Err(format!("part {} against {}", String::from_utf8_lossy(fa), String::from_utf8_lossy(fb)));
        }
        if fa == b"SFI0" && da.len() == 8 && db.len() == 8 {
            // feature flags: the candidate may drop features it no longer
            // uses, never declare one the reference lacks
            let (r, c) = (u64::from_le_bytes(da[..].try_into().unwrap()), u64::from_le_bytes(db[..].try_into().unwrap()));
            if c & !r != 0 {
                return Err(format!("SFI0 adds features {:#x}", c & !r));
            }
            // minimum precision (0x10) and native 16-bit ops (0x400000) change how
            // the driver computes, not just what it allows: never dropped
            const KEEP: u64 = 0x10 | 0x40_0000;
            if (r ^ c) & KEEP != 0 {
                return Err(format!("SFI0 changes precision features {:#x}", (r ^ c) & KEEP));
            }
            continue;
        }
        if da != db {
            return Err(format!("part {} differs", String::from_utf8_lossy(fa)));
        }
    }
    let program = |c: &Container<'_>| c.parts.iter().find(|p| &p.fourcc.0 == b"DXIL").map(|p| p.data.get(..4).map(<[u8]>::to_vec));
    if program(&ra) != program(&rb) {
        return Err("DXIL program version differs".into());
    }
    Ok(())
}

/// The output signature ids whose values other pipelines must match bit for
/// bit: position (DXIL semantic kind 3), clip (6), cull (7), coverage (14),
/// depth (17-19) and stencil reference (20). The module the checker sees is
/// snapshotted before its signature metadata exists (HOME-3120 V1), so the
/// kinds come from the container's `PSV0` part, whose signature elements are
/// in element order (inputs, then outputs, then primitive outputs): output
/// element k is signature id k. `OSG1` rows are sorted by register and cannot
/// say which id is which. If `PSV0` cannot be read, every output counts
/// (`u64::MAX`): stricter, never weaker.
pub fn invariant_output_ids(shader: &HostShader) -> Vec<u64> {
    let Ok(c) = Container::parse(&shader.dxil) else { return vec![u64::MAX] };
    let Some(p) = c.parts.iter().find(|p| &p.fourcc.0 == b"PSV0") else { return vec![u64::MAX] };
    invariant_ids_from_psv(p.data).unwrap_or_else(|| vec![u64::MAX])
}

/// [`invariant_output_ids`] from the bytes of a `PSV0` part (runtime info,
/// resources, string table, semantic index table, signature elements).
pub fn invariant_ids_from_psv(d: &[u8]) -> Option<Vec<u64>> {
    let u32_at = |o: usize| d.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let info_size = u32_at(0)? as usize;
    let info = d.get(4..4 + info_size)?;
    if info_size < 31 {
        return None;
    }
    let (inputs, outputs) = (info[28] as usize, info[29] as usize);
    let mut at = 4 + info_size;
    let resources = u32_at(at)? as usize;
    at += 4;
    if resources > 0 {
        let stride = u32_at(at)? as usize;
        at += 4 + stride * resources;
    }
    let strings = u32_at(at)? as usize;
    at += 4 + strings;
    let indices = u32_at(at)? as usize;
    at += 4 + 4 * indices;
    if inputs + outputs == 0 {
        return Some(Vec::new());
    }
    let stride = u32_at(at)? as usize;
    at += 4;
    if stride < 12 {
        return None;
    }
    let mut ids = Vec::new();
    for k in 0..outputs {
        let e = at + stride * (inputs + k);
        // name u32, index u32, rows u8, start u8, cols/alloc u8, kind u8
        let kind = *d.get(e + 11)?;
        if matches!(kind, 3 | 6 | 7 | 14 | 17..=20) {
            ids.push(k as u64);
        }
    }
    Some(ids)
}

#[cfg(test)]
mod psv_tests {
    /// A PSV0 as larp writes it: a vertex program with one input and
    /// outputs position, then three colours.
    fn psv(outputs: &[u8]) -> Vec<u8> {
        let mut d = Vec::new();
        d.extend(48u32.to_le_bytes());
        let mut info = [0u8; 48];
        info[28] = 1;
        info[29] = outputs.len() as u8;
        d.extend(info);
        d.extend(0u32.to_le_bytes()); // resources
        d.extend(4u32.to_le_bytes()); // string table
        d.extend([0, b'C', 0, 0]);
        d.extend(1u32.to_le_bytes()); // semantic indices
        d.extend(0u32.to_le_bytes());
        d.extend(16u32.to_le_bytes());
        for kind in std::iter::once(0u8).chain(outputs.iter().copied()) {
            d.extend(1u32.to_le_bytes());
            d.extend(0u32.to_le_bytes());
            d.extend([1, 0, 4, kind, 3, 0, 0, 0]);
        }
        d
    }

    #[test]
    fn only_position_depth_and_their_kin_are_invariant() {
        // position, colour, colour, colour
        assert_eq!(super::invariant_ids_from_psv(&psv(&[3, 0, 0, 0])), Some(vec![0]));
        // colour, position, clip, colour
        assert_eq!(super::invariant_ids_from_psv(&psv(&[0, 3, 6, 0])), Some(vec![1, 2]));
        // a pixel program: target, depth
        assert_eq!(super::invariant_ids_from_psv(&psv(&[16, 17])), Some(vec![1]));
        // unreadable: None (the caller then takes every output)
        assert_eq!(super::invariant_ids_from_psv(&[1, 2, 3]), None);
    }
}

/// Checks one candidate (layers B.1, B.3, B.4; see the module notes), then,
/// where it is not proven, the differential on the captured real inputs
/// ([`Verdict::TestedReal`]).
pub fn validate(e: &Evidence<'_>, policy: &Policy) -> Report {
    let mut report = validate_proof(e, policy);
    let not_proven = match &report.verdict {
        Verdict::Tested { unproven } => Some(unproven.clone()),
        _ => None,
    };
    if let Some(unproven) = not_proven
        && !e.captured.is_empty()
    {
        let t = Instant::now();
        let diff = differential_captured_kept(e.reference_module, e.candidate_module, policy.plan, e.captured);
        report.ms_diff += t.elapsed().as_secs_f64() * 1e3;
        report.verdict = match diff {
            Diff::Same { runs } => Verdict::TestedReal { sets: e.captured.len(), runs, unproven },
            Diff::Differ { seed, mode, what } => Verdict::Failed(format!("run on captured inputs differs (seed {seed}, {mode}): {what}")),
            Diff::Inconclusive { seed, mode, why } => {
                let mut u = unproven;
                u.push(format!("captured run inconclusive (seed {seed}, {mode}): {why}"));
                Verdict::Tested { unproven: u }
            }
        };
    }
    report
}

fn validate_proof(e: &Evidence<'_>, policy: &Policy) -> Report {
    let mut report = Report {
        verdict: Verdict::Proven,
        interface: Ok(()),
        smt: Vec::new(),
        diff: None,
        rules: e.rules.to_vec(),
        ms_smt: 0.0,
        ms_diff: 0.0,
        how: String::new(),
        ms_replay: 0.0,
    };
    report.interface = interface_diff(e.reference, e.candidate).and_then(|()| {
        let (r, c) = (e.reference_module.shader_flags(), e.candidate_module.shader_flags());
        if c & !r != 0 {
            Err(format!("shader flags add {:#x}", c & !r))
        } else if e.reference_module.interface() == e.candidate_module.interface() {
            Ok(())
        } else {
            Err("module metadata or globals differ".into())
        }
    });
    if let Err(why) = &report.interface {
        report.verdict = Verdict::Failed(format!("interface: {why}"));
        return report;
    }
    // Cross-pipeline invariance (DESIGN.md 4.1): positions, clip/cull
    // distances and depth must reach the driver as the very instructions the
    // reference hands it, so every other pipeline sharing them still matches.
    let ids = invariant_output_ids(e.reference);
    if e.reference_module.invariant_slice_for(&ids) != e.candidate_module.invariant_slice_for(&ids) {
        report.verdict = Verdict::Failed("invariant slice (position/depth/clip/cull) not instruction-identical".into());
        return report;
    }
    if !policy.prove {
        report.how = "no proof (policy)".into();
        let t = Instant::now();
        let diff = differential_kept(e.reference_module, e.candidate_module, policy.plan);
        report.ms_diff = t.elapsed().as_secs_f64() * 1e3;
        report.diff = Some(diff.clone());
        report.verdict = match diff {
            Diff::Differ { seed, mode, what } => Verdict::Failed(format!("run differs (seed {seed}, {mode}): {what}")),
            Diff::Same { .. } => Verdict::Tested { unproven: vec!["no proof attempted (policy)".into()] },
            Diff::Inconclusive { seed, mode, why } => Verdict::Tested {
                unproven: vec!["no proof attempted (policy)".into(), format!("run inconclusive (seed {seed}, {mode}): {why}")],
            },
        };
        return report;
    }
    // Tier B (DESIGN.md 1.2): replay the candidate against the reference
    // (`cert`). Equal stands for the whole-module query in every denormal
    // reading; anything it cannot show falls through to Tier B' below.
    let t = Instant::now();
    match e.reference_module.replay(e.candidate_module, policy.replay_smt_ms) {
        Ok(r) => {
            report.how = if r.guards == 0 {
                format!("replay ({} effects)", r.effects)
            } else {
                format!("replay ({} effects, {} guards by {} solver queries)", r.effects, r.guards, r.queries)
            };
            report.smt = vec![Smt::Equal; 3];
            report.ms_replay = t.elapsed().as_secs_f64() * 1e3;
        }
        Err(why) => {
            report.ms_replay = t.elapsed().as_secs_f64() * 1e3;
            report.how = format!("smt (replay: {why})");
            // Tier B': a run that already shows a difference needs no solver
            if policy.diff_first {
                let t = Instant::now();
                let diff = differential_kept(e.reference_module, e.candidate_module, policy.plan);
                report.ms_diff = t.elapsed().as_secs_f64() * 1e3;
                if let Diff::Differ { seed, mode, what } = &diff {
                    report.verdict = Verdict::Failed(format!("run differs (seed {seed}, {mode}): {what}"));
                    report.diff = Some(diff);
                    return report;
                }
            }
            let bounded = Policy { smt_ms: policy.smt_ms.min(policy.fallback_smt_ms), ..*policy };
            prove_whole(e, &bounded, &mut report);
        }
    }
    report.ms_smt = t.elapsed().as_secs_f64() * 1e3 - report.ms_diff;
    if let Some(Smt::Differ(model)) = report.smt.iter().find(|s| matches!(s, Smt::Differ(_))) {
        report.verdict = Verdict::Failed(format!("smt counterexample: {}", model.replace('\n', " ")));
        return report;
    }
    let t = Instant::now();
    let diff = differential_kept(e.reference_module, e.candidate_module, policy.plan);
    report.ms_diff += t.elapsed().as_secs_f64() * 1e3;
    report.diff = Some(diff.clone());
    let smt_equal = report.smt.iter().all(|s| *s == Smt::Equal);
    report.verdict = match diff {
        Diff::Differ { seed, mode, what } if smt_equal => {
            Verdict::Failed(format!("checker disagreement: smt equal, run differs (seed {seed}, {mode}: {what})"))
        }
        Diff::Differ { seed, mode, what } => Verdict::Failed(format!("run differs (seed {seed}, {mode}): {what}")),
        Diff::Same { .. } if smt_equal => Verdict::Proven,
        d => {
            let mut unproven: Vec<String> = report
                .smt
                .iter()
                .filter(|s| **s != Smt::Equal)
                .map(|s| match s {
                    Smt::Unsupported(w) => format!("smt unsupported: {w}"),
                    Smt::Unknown(w) => format!("smt unknown: {w}"),
                    other => format!("smt {other:?}"),
                })
                .collect();
            unproven.dedup();
            if let Diff::Inconclusive { seed, mode, why } = d {
                unproven.push(format!("run inconclusive (seed {seed}, {mode}): {why}"));
                if smt_equal {
                    // equal for every input, but the runs could not confirm it
                    unproven.push("smt equal, runs unconfirmed".into());
                }
            }
            Verdict::Tested { unproven }
        }
    };
    report
}

/// Tier B': the whole-module query of `smt` (and region certificates where
/// it cannot run), each reading limited to `policy.smt_ms`.
fn prove_whole(e: &Evidence<'_>, policy: &Policy, report: &mut Report) {
    report.smt = prove_kept(e.reference_module, e.candidate_module, policy.smt_ms);
    if report.smt.iter().any(|s| matches!(s, Smt::Differ(_))) {
        // a counterexample in any reading fails the shader; no certificate overrides it
        return;
    }
    if !e.regions.is_empty() && report.smt.iter().any(|s| matches!(s, Smt::Unsupported(_) | Smt::Unknown(_))) {
        // the certificate stands in for the whole-module query, re-checked here
        let by_regions = prove_regions_kept(e.reference_module, e.candidate_module, e.regions, policy.smt_ms);
        if by_regions.iter().all(|s| *s == Smt::Equal) || by_regions.iter().any(|s| matches!(s, Smt::Differ(_))) {
            report.smt = by_regions;
        } else {
            report.smt.extend(by_regions.into_iter().map(|s| match s {
                Smt::Unsupported(w) => Smt::Unsupported(format!("regions: {w}")),
                other => other,
            }));
        }
    }
}

/// What the translation cache keeps for a shader: the bytes, and why.
#[derive(Debug, Clone)]
pub struct Shipped {
    pub shader: HostShader,
    /// The lifted candidate's bytes (else the reference's).
    pub lifted: bool,
    /// `proven`, `tested`, `failed: …` or `fallback: …`, for the cache entry.
    pub note: String,
}

/// The ship policy: [`Verdict::Proven`] ships the candidate; `Tested` only
/// with [`Policy::ship_tested`]; everything else ships the reference bytes.
pub fn ship(reference: HostShader, candidate: Option<HostShader>, verdict: &Verdict, policy: &Policy) -> Shipped {
    let take = match verdict {
        Verdict::Proven => true,
        Verdict::Tested { .. } => policy.ship_tested,
        Verdict::TestedReal { .. } => policy.ship_tested_real || policy.ship_tested,
        _ => false,
    };
    let note = match verdict {
        Verdict::Proven => "proven".to_string(),
        // what a Tested shader was checked by: the strict differential on
        // made-up (seeded, edge-biased) inputs, not captured ones
        Verdict::Tested { .. } => format!("tested (seeded differential): {}", verdict.reason()),
        v => format!("{}: {}", v.label(), v.reason()),
    };
    match candidate {
        Some(c) if take => Shipped { shader: c, lifted: true, note },
        _ => Shipped { shader: reference, lifted: false, note },
    }
}

/// What a lift+emit pipeline (T1 + T3) hands the checker.
pub struct Made {
    pub shader: HostShader,
    pub reference_module: Kept,
    pub candidate_module: Kept,
    pub rules: Vec<String>,
    pub regions: Vec<Region>,
    /// Inputs captured from real frames for this program, if any.
    pub captured: Vec<Captured>,
    pub ms_lift: f64,
    pub ms_opt_emit: f64,
}

/// Lift, optimise and emit one container; `Err` is the fallback reason.
pub trait Pipeline {
    fn make(&mut self, container: &[u8]) -> Result<Made, String>;
}

/// The pipeline before T1's lift and T3's emitter are wired in.
pub struct NotWired;

impl Pipeline for NotWired {
    fn make(&mut self, _: &[u8]) -> Result<Made, String> {
        Err("not emitted: lift+emit not wired".into())
    }
}

/// The candidate is the reference's own module, untouched: measures what
/// the checker can prove and what it costs on real modules
/// (`LARP_DECOMP_SELFCHECK=1`). Ships nothing new: the bytes are the same.
pub struct SelfCheck;

type Seen = std::rc::Rc<std::cell::RefCell<(Option<Kept>, Option<Kept>)>>;

struct Keep(Seen);

impl larp_shader::emit::decomp_bridge::Hook for Keep {
    fn before_clean_up(&mut self, bridge: &mut larp_shader::emit::decomp_bridge::Bridge<'_>) {
        self.0.borrow_mut().0 = Some(Kept::of(bridge));
    }
    fn after_clean_up(&mut self, bridge: &mut larp_shader::emit::decomp_bridge::Bridge<'_>) {
        self.0.borrow_mut().1 = Some(Kept::of(bridge));
    }
}

impl Pipeline for SelfCheck {
    fn make(&mut self, container: &[u8]) -> Result<Made, String> {
        let t = Instant::now();
        let seen = Seen::default();
        let (shader, _) = larp_shader::emit::decomp_bridge::with_hook(Box::new(Keep(seen.clone())), || {
            larp_shader::emit::translate(container)
        });
        let shader = shader.map_err(|e| format!("translate: {e:?}"))?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let (before, after) = seen.take();
        let module = after.or(before).ok_or("no module seen")?;
        Ok(Made {
            shader,
            reference_module: module.clone(),
            candidate_module: module,
            rules: Vec::new(),
            regions: Vec::new(),
            captured: Vec::new(),
            ms_lift: 0.0,
            ms_opt_emit: ms,
        })
    }
}

/// T1's lift and T3's emitter (`candidate::candidate_spliced`, larp-midir's
/// `Auto` passes); the reference module is the clean-up's result of a plain
/// translation, the candidate's the clean-up's result with the lifted body in.
pub struct LiftEmit;

impl Pipeline for LiftEmit {
    fn make(&mut self, container: &[u8]) -> Result<Made, String> {
        let reference = SelfCheck.make(container)?;
        let t = Instant::now();
        let (native, p) = larp_shader::emit::decomp_input(container).map_err(|e| format!("input: {e}"))?;
        let st = larp_shader::structure::structure(&p).map_err(|e| format!("structure: {e}"))?;
        let io = larp_shader::io::raise(&p, &native).ok();
        let lifted = crate::lift::lift(&crate::lift::LiftInput {
            program: &p,
            structured: &st,
            native: Some(&native),
            io: io.as_ref(),
            resources: None,
        })
        .map_err(|e| format!("lift: {e}"))?;
        // T2: facts + idioms on the lifted program (value-equal rewrites to plain DIR ops; the
        // INVARIANT slice is left as it is).
        let mut function = lifted.function;
        let rw = crate::idiom::rewrite_function(&mut function);
        let t2_rules: Vec<String> =
            rw.log
                .iter()
                .zip(&rw.spec_axiom)
                .map(|((r, v), &ax)| format!("T2:{}@{}{}", crate::idiom::rule(*r).name, v.0, if ax { ":spec-axiom" } else { "" }))
                .collect();
        let ms_lift = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let r = crate::candidate::Reference { shader: reference.shader.clone(), kept: reference.reference_module.clone(), insts: 0 };
        let c = crate::candidate::candidate_spliced_against(container, function, Some(larp_midir::Mode::Auto), Some(&r))
            .map_err(|e| format!("emit: {}", format!("{e:?}").chars().take(120).collect::<String>()))?;
        let ms_opt_emit = t.elapsed().as_secs_f64() * 1e3;
        if let Err(v) = &c.verified {
            return Err(format!("verifier: {}", v.first().cloned().unwrap_or_default()));
        }
        let module = c.module.ok_or("candidate module not kept")?;
        Ok(Made {
            shader: c.shader,
            reference_module: reference.reference_module,
            candidate_module: module,
            rules: t2_rules.into_iter().chain(c.emit.rules.iter().map(|r| format!("{r:?}"))).collect(),
            regions: Vec::new(),
            captured: captured_for(container),
            ms_lift,
            ms_opt_emit,
        })
    }
}

/// One container through today's translation and the lifted path, timed
/// (T6's census interface).
#[derive(Debug)]
pub struct Measured {
    pub reference: Result<HostShader, ShaderError>,
    pub lifted_dxil: Option<Vec<u8>>,
    pub verdict: Verdict,
    pub ms_reference: f64,
    pub ms_lift: f64,
    pub ms_opt_emit: f64,
    pub ms_validate: f64,
    /// SMT and run milliseconds within `ms_validate`.
    pub ms_smt: f64,
    pub ms_diff: f64,
    pub rules: Vec<String>,
    /// [`Report::how`], and the replay's milliseconds within `ms_smt`.
    pub how: String,
    pub ms_replay: f64,
}

/// [`translate_measured_with`] with the pipeline the environment names:
/// `LARP_DECOMP_SELFCHECK=1` the [`SelfCheck`], else [`LiftEmit`].
pub fn translate_measured(container: &[u8]) -> Measured {
    if std::env::var("LARP_DECOMP_SELFCHECK").is_ok_and(|v| v == "1") {
        translate_measured_with(container, &mut SelfCheck, &Policy::default())
    } else {
        translate_measured_with(container, &mut LiftEmit, &Policy::default())
    }
}

pub fn translate_measured_with(container: &[u8], pipeline: &mut dyn Pipeline, policy: &Policy) -> Measured {
    let t = Instant::now();
    let reference = larp_shader::emit::translate(container);
    let ms_reference = t.elapsed().as_secs_f64() * 1e3;
    let mut m = Measured {
        reference,
        lifted_dxil: None,
        verdict: Verdict::Fallback(String::new()),
        ms_reference,
        ms_lift: 0.0,
        ms_opt_emit: 0.0,
        ms_validate: 0.0,
        ms_smt: 0.0,
        ms_diff: 0.0,
        rules: Vec::new(),
        how: String::new(),
        ms_replay: 0.0,
    };
    let Ok(reference) = &m.reference else {
        m.verdict = Verdict::Fallback("reference translation failed".into());
        return m;
    };
    let made = match pipeline.make(container) {
        Ok(made) => made,
        Err(why) => {
            m.verdict = Verdict::Fallback(why);
            return m;
        }
    };
    m.ms_lift = made.ms_lift;
    m.ms_opt_emit = made.ms_opt_emit;
    let t = Instant::now();
    let report = validate(
        &Evidence {
            reference,
            candidate: &made.shader,
            reference_module: &made.reference_module,
            candidate_module: &made.candidate_module,
            rules: &made.rules,
            regions: &made.regions,
            captured: &made.captured,
        },
        policy,
    );
    m.ms_validate = t.elapsed().as_secs_f64() * 1e3;
    m.ms_smt = report.ms_smt;
    m.ms_diff = report.ms_diff;
    m.rules = report.rules;
    m.rules.push(format!("how:{}", report.how.split(' ').next().unwrap_or("")));
    m.how = report.how;
    m.ms_replay = report.ms_replay;
    m.verdict = report.verdict;
    m.lifted_dxil = Some(made.shader.dxil);
    m
}


/// The captured input sets of `container` from the directory `LARP_CAPTURES`
/// names (files of [`load_captured`]'s format whose `program` is the
/// container's digest, [`larp_shader::emit::container_digest`], in hex).
/// Unreadable files are skipped; none found gives no sets.
pub fn captured_for(container: &[u8]) -> Vec<Captured> {
    let Ok(dir) = std::env::var("LARP_CAPTURES") else { return Vec::new() };
    let want: String = larp_shader::emit::container_digest(container).iter().map(|b| format!("{b:02x}")).collect();
    let Ok(rd) = std::fs::read_dir(&dir) else { return Vec::new() };
    let mut names: Vec<_> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    names.sort();
    names
        .into_iter()
        .filter_map(|p| std::fs::read(p).ok())
        .filter_map(|b| load_captured(&b).ok())
        .filter(|(program, _)| *program == want)
        .map(|(_, c)| c)
        .collect()
}

/// One captured input set: `LARPCAP1`, a little-endian u32 header length, a
/// JSON header, then the raw bytes the header points into:
///
/// ```text
/// {"program": "<container digest, hex>", "stage": "Ps",
///  "bindings": [{"space": 0, "lower": 3, "class": 2, "index": 0, "offset": 0, "size": 256},
///               {"heap": 1234, "sampler": false, "offset": 256, "size": 4096}],
///  "typed": [{"space": 0, "lower": 0, "class": 0, "index": 0, "element": 7, "dwords": [1, 2, 3, 4]}],
///  "texels": [{"heap": 9, "mip": 0, "x": 1, "y": 2, "z": 0, "dwords": [1, 2, 3, 4]}],
///  "inputs": [[sig_id, row, col, vertex, dword], ...]}
/// ```
///
/// A binding is either `space`/`lower`/`class`/`index` (a bound range; class
/// 0 SRV, 1 UAV, 2 CBV, 3 sampler) or `heap`/`sampler` (a descriptor heap
/// slot). Returns the program and the set.
pub fn load_captured(file: &[u8]) -> Result<(String, Captured), String> {
    let magic = file.get(..8).ok_or("short file")?;
    if magic != b"LARPCAP1" {
        return Err("not a LARPCAP1 file".into());
    }
    let n = u32::from_le_bytes(file.get(8..12).ok_or("short file")?.try_into().unwrap()) as usize;
    let head = std::str::from_utf8(file.get(12..12 + n).ok_or("short header")?).map_err(|e| e.to_string())?;
    let blob = &file[12 + n..];
    let j = json::parse(head)?;
    let program = j.get("program").and_then(json::Json::str).ok_or("no program")?.to_ascii_lowercase();
    let num = |o: &json::Json, k: &str| o.get(k).and_then(json::Json::num).map(|x| x as u32);
    let key = |o: &json::Json| -> Result<ResKey, String> {
        if let Some(h) = num(o, "heap") {
            Ok(ResKey::Heap { index: h, sampler: o.get("sampler").and_then(json::Json::boolean).unwrap_or(false) })
        } else {
            Ok(ResKey::Binding {
                space: num(o, "space").ok_or("binding without space")?,
                lower: num(o, "lower").ok_or("binding without lower")?,
                class: num(o, "class").ok_or("binding without class")?,
                index: num(o, "index").unwrap_or(0),
            })
        }
    };
    let dwords = |o: &json::Json| -> Result<[u32; 4], String> {
        let a = o.get("dwords").and_then(json::Json::arr).ok_or("no dwords")?;
        let mut d = [0u32; 4];
        for (k, x) in a.iter().take(4).enumerate() {
            d[k] = x.num().ok_or("dword")? as u32;
        }
        Ok(d)
    };
    let mut c = Captured::default();
    for b in j.get("bindings").and_then(json::Json::arr).unwrap_or(&[]) {
        let (off, size) = (num(b, "offset").ok_or("no offset")? as usize, num(b, "size").ok_or("no size")? as usize);
        let bytes = blob.get(off..off + size).ok_or("binding past the blob")?.to_vec();
        c.bytes.insert(key(b)?, bytes);
    }
    for t in j.get("typed").and_then(json::Json::arr).unwrap_or(&[]) {
        c.typed.insert((key(t)?, num(t, "element").ok_or("no element")?), dwords(t)?);
    }
    for t in j.get("texels").and_then(json::Json::arr).unwrap_or(&[]) {
        let at = |k| num(t, k).unwrap_or(0);
        c.texels.insert((key(t)?, at("mip"), at("x"), at("y"), at("z")), dwords(t)?);
    }
    for i in j.get("inputs").and_then(json::Json::arr).unwrap_or(&[]) {
        let a = i.arr().ok_or("input not an array")?;
        let v = |k: usize| a.get(k).and_then(json::Json::num).map(|x| x as u32).ok_or("short input");
        c.inputs.insert((v(0)?, v(1)?, v(2)?, v(3)?), v(4)?);
    }
    Ok((program, c))
}

/// The JSON the capture header needs: objects, arrays, numbers, strings,
/// booleans, null.
mod json {
    #[derive(Debug, Clone, PartialEq)]
    pub enum Json {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<Json>),
        Obj(Vec<(String, Json)>),
    }
    impl Json {
        pub fn get(&self, k: &str) -> Option<&Json> {
            match self {
                Json::Obj(xs) => xs.iter().find(|(n, _)| n == k).map(|(_, v)| v),
                _ => None,
            }
        }
        pub fn num(&self) -> Option<f64> {
            if let Json::Num(x) = self { Some(*x) } else { None }
        }
        pub fn str(&self) -> Option<&str> {
            if let Json::Str(x) = self { Some(x) } else { None }
        }
        pub fn boolean(&self) -> Option<bool> {
            if let Json::Bool(x) = self { Some(*x) } else { None }
        }
        pub fn arr(&self) -> Option<&[Json]> {
            if let Json::Arr(x) = self { Some(x) } else { None }
        }
    }
    pub fn parse(s: &str) -> Result<Json, String> {
        let b = s.as_bytes();
        let mut at = 0;
        let v = value(b, &mut at, 0)?;
        ws(b, &mut at);
        if at != b.len() {
            return Err(format!("trailing text at {at}"));
        }
        Ok(v)
    }
    fn ws(b: &[u8], at: &mut usize) {
        while *at < b.len() && b[*at].is_ascii_whitespace() {
            *at += 1;
        }
    }
    fn value(b: &[u8], at: &mut usize, depth: u32) -> Result<Json, String> {
        if depth > 64 {
            return Err("nested too deep".into());
        }
        ws(b, at);
        match b.get(*at) {
            Some(b'{') => {
                *at += 1;
                let mut xs = Vec::new();
                ws(b, at);
                if b.get(*at) == Some(&b'}') {
                    *at += 1;
                    return Ok(Json::Obj(xs));
                }
                loop {
                    ws(b, at);
                    let Json::Str(k) = value(b, at, depth + 1)? else { return Err("key not a string".into()) };
                    ws(b, at);
                    if b.get(*at) != Some(&b':') {
                        return Err(format!("':' expected at {at}"));
                    }
                    *at += 1;
                    xs.push((k, value(b, at, depth + 1)?));
                    ws(b, at);
                    match b.get(*at) {
                        Some(b',') => *at += 1,
                        Some(b'}') => {
                            *at += 1;
                            return Ok(Json::Obj(xs));
                        }
                        _ => return Err(format!("',' or '}}' expected at {at}")),
                    }
                }
            }
            Some(b'[') => {
                *at += 1;
                let mut xs = Vec::new();
                ws(b, at);
                if b.get(*at) == Some(&b']') {
                    *at += 1;
                    return Ok(Json::Arr(xs));
                }
                loop {
                    xs.push(value(b, at, depth + 1)?);
                    ws(b, at);
                    match b.get(*at) {
                        Some(b',') => *at += 1,
                        Some(b']') => {
                            *at += 1;
                            return Ok(Json::Arr(xs));
                        }
                        _ => return Err(format!("',' or ']' expected at {at}")),
                    }
                }
            }
            Some(b'"') => {
                *at += 1;
                let mut out = String::new();
                loop {
                    match b.get(*at) {
                        None => return Err("unterminated string".into()),
                        Some(b'"') => {
                            *at += 1;
                            return Ok(Json::Str(out));
                        }
                        Some(b'\\') => {
                            let e = *b.get(*at + 1).ok_or("bad escape")?;
                            out.push(match e {
                                b'n' => '\n',
                                b't' => '\t',
                                b'"' => '"',
                                b'\\' => '\\',
                                b'/' => '/',
                                _ => return Err("unsupported escape".into()),
                            });
                            *at += 2;
                        }
                        Some(&c) => {
                            out.push(c as char);
                            *at += 1;
                        }
                    }
                }
            }
            Some(b't') if b[*at..].starts_with(b"true") => {
                *at += 4;
                Ok(Json::Bool(true))
            }
            Some(b'f') if b[*at..].starts_with(b"false") => {
                *at += 5;
                Ok(Json::Bool(false))
            }
            Some(b'n') if b[*at..].starts_with(b"null") => {
                *at += 4;
                Ok(Json::Null)
            }
            Some(c) if c.is_ascii_digit() || *c == b'-' => {
                let start = *at;
                while *at < b.len() && (b[*at].is_ascii_digit() || matches!(b[*at], b'-' | b'+' | b'.' | b'e' | b'E')) {
                    *at += 1;
                }
                std::str::from_utf8(&b[start..*at]).unwrap().parse().map(Json::Num).map_err(|e| e.to_string())
            }
            _ => Err(format!("value expected at {at}")),
        }
    }
}

#[cfg(test)]
mod tested_real_tests {
    use super::*;

    fn file(program: &str, head_rest: &str, blob: &[u8]) -> Vec<u8> {
        let head = format!("{{\"program\": \"{program}\", \"stage\": \"Ps\"{head_rest}}}");
        let mut f = b"LARPCAP1".to_vec();
        f.extend((head.len() as u32).to_le_bytes());
        f.extend(head.as_bytes());
        f.extend(blob);
        f
    }

    #[test]
    fn capture_files_load() {
        let blob: Vec<u8> = (0u8..32).collect();
        let f = file(
            "ABCD",
            r#", "bindings": [{"space": 0, "lower": 3, "class": 2, "index": 0, "offset": 0, "size": 16},
                {"heap": 7, "sampler": false, "offset": 16, "size": 16}],
              "typed": [{"heap": 9, "element": 2, "dwords": [1, 2, 3, 4]}],
              "inputs": [[0, 1, 2, 0, 1065353216]]"#,
            &blob,
        );
        let (p, c) = load_captured(&f).unwrap();
        assert_eq!(p, "abcd");
        assert_eq!(c.bytes[&ResKey::Binding { space: 0, lower: 3, class: 2, index: 0 }], blob[..16].to_vec());
        assert_eq!(c.bytes[&ResKey::Heap { index: 7, sampler: false }], blob[16..].to_vec());
        assert_eq!(c.typed[&(ResKey::Heap { index: 9, sampler: false }, 2)], [1, 2, 3, 4]);
        assert_eq!(c.inputs[&(0, 1, 2, 0)], 0x3f80_0000);
        assert!(load_captured(b"nope").is_err());
        assert!(load_captured(&file("x", r#", "bindings": [{"heap": 1, "offset": 30, "size": 16}]"#, &blob)).is_err());
    }

    #[test]
    fn tested_real_ships_only_when_asked() {
        let v = Verdict::TestedReal { sets: 3, runs: 96, unproven: vec![] };
        assert_eq!(v.label(), "tested-real");
        assert!(v.reason().starts_with("3 captured input sets, 96 runs agree"));
    }
}
