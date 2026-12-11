//! The candidate container X for one console container (T3): today's translation runs as
//! usual and, at the bridge, the DIR's optimised body replaces `main`'s. Everything else
//! in the container and in the `HostShader` is built by the reference's own code from the
//! reference's own state, and [`interface_diff`] checks that it came out byte-identical.

use std::cell::RefCell;
use std::rc::Rc;

use larp_shader::ShaderError;
use larp_shader::emit::HostShader;
use larp_shader::emit::decomp_bridge::{Bridge, Hook, with_hook};
use larp_shader::{Container, FourCC};

use crate::emit_dxil::{EmitError, EmitStats, Env, NoEnv, emit};
use crate::ir::Function;
use crate::splice::SpliceEnv;

/// Where the body goes in: before larp-shader's ≈40 exact clean-up passes (they then run
/// on the emitted code too) or after them (the emitter's output exactly).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum At {
    BeforeCleanUp,
    AfterCleanUp,
}

/// The optimiser after emission: larp-midir's exact passes (fold, value numbering,
/// dead code, and in `Pressure`/`Auto` rematerialisation; HOME-2949) over the emitted
/// body, through the same bridge. `None` keeps the emitter's output as it is.
pub type Opt = Option<larp_midir::Mode>;

/// What [`candidate`] made.
#[derive(Debug, Clone)]
pub struct Candidate {
    pub shader: HostShader,
    pub emit: EmitStats,
    /// `main`'s reached instructions in the reference module at the same point (for the
    /// census: reference vs candidate at the same stage).
    pub reference_insts: usize,
    /// `main`'s reached instructions after the body went in, at the same point.
    pub candidate_insts: usize,
    /// `main`'s reached instructions right after emission, before the optimiser.
    pub emitted_insts: usize,
    /// The structural verifier on the module after emission and the optimiser.
    pub verified: Result<(), Vec<String>>,
    /// `main`'s reached instructions in the finished module (after the clean-up), the
    /// number to compare with [`final_reference_insts`].
    pub final_insts: usize,
    /// Why the optimiser was skipped (it refused or panicked; the emitted body stays).
    pub opt_refused: Option<String>,
    /// The finished module (after the clean-up), for the checker (T4).
    pub module: Option<larp_shader::emit::bitcode::check_bridge::Kept>,
}

#[derive(Debug)]
pub enum CandidateError {
    /// The reference translation itself failed.
    Translate(ShaderError),
    /// The emitter refused (the shader falls back whole).
    Emit(EmitError),
    /// The program writes a value other pipelines must reproduce bit for bit (a vertex or
    /// mesh program's position, a pixel program's depth) and the candidate's code for
    /// those values is not the reference's, instruction for instruction: the program keeps the reference
    /// (Rachel's cross-pipeline invariance rule; z-fighting otherwise).
    Invariant(&'static str),
    /// The candidate's code uses a feature (SFI0 bits) the reference's does not declare.
    Features(u64),
    /// The hook never ran (the translation took a path without the bridge, e.g. a
    /// shader with no clean-up passes).
    NoBridge,
}

type HookOut = Result<(EmitStats, usize, usize, usize, Result<(), Vec<String>>, Option<String>), EmitError>;

struct EmitHook {
    func: Function,
    at: At,
    opt: Opt,
    /// `None`: splice machine-model values from the reference ([`SpliceEnv`]).
    env: Option<Box<dyn Env>>,
    out: Rc<RefCell<Option<HookOut>>>,
    final_insts: Rc<RefCell<usize>>,
    kept: Rc<RefCell<Option<larp_shader::emit::bitcode::check_bridge::Kept>>>,
    /// The reference's finished pixel program discards nothing: its clean-up proved every
    /// loop ends by its own count before the iteration limit (`opt::SCEV`), so the same
    /// loops here need no limit either.
    limits_proven_unreached: bool,
}

impl EmitHook {
    fn run(&mut self, br: &mut Bridge<'_>) {
        if self.out.borrow().is_some() {
            return;
        }
        let reference = br.reached_insts();
        let diff = std::env::var_os("EMIT_DIFF").is_some();
        let seeds = 0..std::env::var("EMIT_DIFF_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(4u64);
        let ref_runs: Vec<_> = if diff { seeds.clone().map(|k| br.record(k, 200_000, u64::MAX)).collect() } else { Vec::new() };
        let f = std::mem::replace(&mut self.func, Function::new(false));
        // A pixel program whose lanes the reference discards (EXEC kills it lowers as
        // `discard`) but whose DIR has no kill would keep those pixels: fall back.
        // A console wave of 64 run as two host waves of 32: the reference exchanges lanes
        // through group-shared memory around every cross-lane step, which the DIR (one wave
        // of 64) does not model; until T5's wave64→32 pass, such programs keep the reference
        // (lane-independent ones run as two independent halves either way).
        let cross_lane = |i: &&crate::ir::Inst| {
            use crate::ir::Op;
            matches!(
                i.op,
                Op::ReadFirstLane
                    | Op::ReadLane
                    | Op::WriteLane
                    | Op::Ballot
                    | Op::WaveMax
                    | Op::ReadFirstWhere
                    | Op::WaveAny
                    | Op::WaveAll
                    | Op::ActiveCount
                    | Op::FirstActiveLane
                    | Op::LaneId
                    | Op::Lanes(_)
                    | Op::DppWrites(_)
            )
        };
        if f.wave64 && larp_shader::emit::host_uses_wave32() && f.insts().iter().any(cross_lane) {
            let mut ops: Vec<String> = f.insts().into_iter().filter(|i| cross_lane(&i)).map(|i| crate::splice::op_name(&i.op)).collect();
            ops.sort();
            ops.dedup();
            *self.out.borrow_mut() =
                Some(Err(EmitError::Unsupported(format!("a cross-lane op in a wave64 program on 32-lane host waves (T5): {}", ops.join(",")))));
            return;
        }
        let origins = br.reference_origins();
        let discard_at = reference_discards(br, &origins);
        let discards = !discard_at.is_empty();
        if discards && !has_kill(&f) {
            let at: Vec<String> = discard_at.iter().take(3).map(|(b, i)| if *b == u32::MAX { "-".into() } else { format!("b{b}.{i}") }).collect();
            *self.out.borrow_mut() =
                Some(Err(EmitError::Unsupported(format!("the reference discards; the DIR has no kill (at {})", at.join(" ")))));
            return;
        }
        // The checker holds every branch condition instruction-identical where the program
        // has an invariant output or discards: emit those slices verbatim too.
        let mut f = f;
        if discards || !f.invariant.is_empty() {
            f.mark_invariant_with(true);
        }
        let opt = self.opt;
        let mut splice;
        let env: &mut dyn Env = match self.env.as_mut() {
            Some(e) => e.as_mut(),
            None => {
                splice = SpliceEnv::new(br.snapshot(), br.reference_values(), origins.clone(), &f);
                splice.loops = br.reference_loops();
                if self.limits_proven_unreached && splice.loops.0.iter().all(|l| l.discards) {
                    for l in &mut splice.loops.0 {
                        l.limit = None;
                    }
                }
                if std::env::var_os("EMIT_SLICE_DUMP").is_some() {
                    eprintln!("LOOPS {:?} discards-before-clean-up {}", splice.loops.0, discard_at.len());
                }
                &mut splice
            }
        };
        let r = emit(&f, br, env).map(|e| {
            let emitted = br.reached_insts();
            if diff {
                for (k, r) in seeds.clone().zip(&ref_runs) {
                    let c = br.record(k, 200_000, u64::MAX);
                    if c.effects != r.effects || c.finished != r.finished {
                        let at = c.effects.iter().zip(&r.effects).position(|(a, b)| a != b).unwrap_or(c.effects.len().min(r.effects.len()));
                        let msg = format!("emitted seed {k}: effects {} vs {} first differing #{at}: cand {:?} ref {:?}", c.effects.len(), r.effects.len(), c.effects.get(at), r.effects.get(at));
                        LAST_DIFF.with(|d| *d.borrow_mut() = Some(msg));
                        break;
                    }
                }
            }
            let mut refused = None;
            if let Some(mode) = opt {
                let snap = br.snapshot();
                let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| larp_midir::run(br, mode)));
                match ran {
                    Ok(Ok(_)) => {}
                    Ok(Err(why)) => refused = Some(why),
                    Err(_) => refused = Some("panicked".to_owned()),
                }
                if refused.is_some() {
                    br.replace_code(snap.insts, snap.blocks);
                }
            }
            // T3c: exact CFG clean-ups the emitter's region-by-region shape needs, and
            // the booleans the branches above a block already decide.
            if !crate::shrink::has_slice_roots(br) {
                crate::shrink::cfg(br);
                if std::env::var_os("SHRINK_NO_FACTS").is_none() {
                    crate::shrink::branch_facts(br);
                }
                if std::env::var_os("SHRINK_NO_IFCVT").is_none() && crate::shrink::if_convert(br) > 0 {
                    crate::shrink::cfg(br);
                }
            }
            if diff {
                for (k, r) in seeds.clone().zip(&ref_runs) {
                    let c = br.record(k, 200_000, u64::MAX);
                    if c.effects != r.effects || c.finished != r.finished {
                        LAST_DIFF.with(|d| {
                            d.borrow_mut().get_or_insert_with(|| format!("after midir seed {k}"));
                        });
                        break;
                    }
                }
            }
            let verified = br.verify();
            (e, reference, emitted, br.reached_insts(), verified, refused)
        });
        *self.out.borrow_mut() = Some(r);
    }
}

impl Hook for EmitHook {
    fn before_clean_up(&mut self, br: &mut Bridge<'_>) {
        if self.at == At::BeforeCleanUp {
            self.run(br);
        }
    }

    fn after_clean_up(&mut self, br: &mut Bridge<'_>) {
        if self.at == At::AfterCleanUp {
            self.run(br);
        }
        // T3c: again on the cleaned-up body (the clean-up folds discard conditions to
        // constants and empties blocks).
        if matches!(self.out.borrow().as_ref(), Some(Ok(_))) && !crate::shrink::has_slice_roots(br) {
            if std::env::var_os("SHRINK_NO_FACTS").is_none() {
                crate::shrink::branch_facts(br);
            }
            crate::shrink::cfg(br);
        }
        *self.final_insts.borrow_mut() = br.reached_insts();
        *self.kept.borrow_mut() = Some(larp_shader::emit::bitcode::check_bridge::Kept::of(br));
        if std::env::var_os("EMIT_HIST").is_some() {
            eprintln!("HIST cand {}", histogram(br));
        }
    }
}

/// Optimise `func` (the DIR of `container`), emit it into `container`'s translation and
/// return the candidate. `env` resolves memory, descriptors, inputs and exports.
pub fn candidate(container: &[u8], func: Function, at: At, opt: Opt, env: Box<dyn Env>) -> Result<Candidate, CandidateError> {
    let out = Rc::new(RefCell::new(None));
    let hook = EmitHook { func, at, opt, env: Some(env), out: out.clone(), final_insts: Rc::default(), kept: Rc::default(), limits_proven_unreached: false };
    finish(container, hook, out, Guard::Off)
}

/// [`candidate`] with machine-model values spliced from the reference's entry block
/// ([`SpliceEnv`]); emits before the clean-up, where the lowering's value map holds.
pub fn candidate_spliced(container: &[u8], func: Function, opt: Opt) -> Result<Candidate, CandidateError> {
    candidate_spliced_against(container, func, opt, None)
}

/// [`candidate_spliced`] with today's translation of the same container already made
/// (for the feature-flag and invariant-slice guards; made here when `None`).
pub fn candidate_spliced_against(container: &[u8], func: Function, opt: Opt, reference: Option<&Reference>) -> Result<Candidate, CandidateError> {
    let out = Rc::new(RefCell::new(None));
    let hook = EmitHook { func, at: At::BeforeCleanUp, opt, env: None, out: out.clone(), final_insts: Rc::default(), kept: Rc::default(), limits_proven_unreached: false };
    finish(container, hook, out, Guard::Against(reference))
}

/// Today's translation of a container and its finished module.
pub struct Reference {
    pub shader: HostShader,
    pub kept: larp_shader::emit::bitcode::check_bridge::Kept,
    /// `main`'s reached instructions in the finished module ([`final_reference_insts`]).
    pub insts: usize,
}

fn sfi0(dxil: &[u8]) -> Option<u64> {
    let c = Container::parse(dxil).ok()?;
    let p = c.parts.iter().find(|p| &p.fourcc.0 == b"SFI0")?;
    Some(u64::from_le_bytes(p.data.get(..8)?.try_into().ok()?))
}

/// Whether [`finish`] holds the candidate to the reference's feature flags and invariant
/// slice (against the given translation, or one made there).
enum Guard<'a> {
    Off,
    Against(Option<&'a Reference>),
}

fn finish(container: &[u8], mut hook: EmitHook, out: Rc<RefCell<Option<HookOut>>>, guard: Guard<'_>) -> Result<Candidate, CandidateError> {
    let made;
    let guard = match guard {
        Guard::Against(None) => {
            made = reference_kept(container);
            Guard::Against(made.as_ref())
        }
        g => g,
    };
    // A pixel program whose finished reference has no discard (and no invariant output):
    // every loop-limit abort the lowering made was proven unreachable by its clean-up.
    if let Guard::Against(Some(r)) = &guard {
        hook.limits_proven_unreached = r.kept.invariant_slice().is_empty();
    }
    let fin = hook.final_insts.clone();
    let kept = hook.kept.clone();
    let (r, _) = with_hook(Box::new(hook), || larp_shader::emit::translate(container));
    let shader = r.map_err(CandidateError::Translate)?;
    let got = out.borrow_mut().take();
    match got {
        None => Err(CandidateError::NoBridge),
        Some(Err(e)) => Err(CandidateError::Emit(e)),
        Some(Ok((emit, reference_insts, emitted_insts, candidate_insts, verified, opt_refused))) => {
            let module = kept.borrow_mut().take();
            // DESIGN.md 4.1: the code for position, clip/cull, depth, discards and (then)
            // every branch condition must be the reference's, instruction for instruction.
            let made;
            let (guarded, reference) = match guard {
                Guard::Off => (false, None),
                Guard::Against(Some(r)) => (true, Some(r)),
                Guard::Against(None) => {
                    made = reference_kept(container);
                    (true, made.as_ref())
                }
            };
            // The candidate may drop a feature the reference declares, never add one.
            if let (Some(r), Some(c)) = (reference.and_then(|r| sfi0(&r.shader.dxil)), sfi0(&shader.dxil))
                && c & !r != 0
            {
                return Err(CandidateError::Features(c & !r));
            }
            // Exactly T4's check (`check::validate`): the output ids from the reference's
            // container (its module has no signature metadata yet when kept).
            if guarded
                && let Some(m) = &module
                && let Some(r) = reference
            {
                let ids = crate::check::invariant_output_ids(&r.shader);
                let mine = m.invariant_slice_for(&ids);
                let theirs = r.kept.invariant_slice_for(&ids);
                if mine != theirs {
                    if std::env::var_os("EMIT_SLICE_DUMP").is_some() {
                        eprintln!("SLICE cand\n{mine}\nSLICE ref\n{theirs}");
                    }
                    return Err(CandidateError::Invariant(match invariant_outputs(container) {
                        Some(_) => "invariant slice not instruction-identical",
                        None => "discard/branch slice not instruction-identical",
                    }));
                }
            }
            Ok(Candidate { shader, emit, reference_insts, emitted_insts, candidate_insts, verified, final_insts: *fin.borrow(), opt_refused, module })
        }
    }
}

/// [`candidate`] with no resolver (pure-ALU programs only).
pub fn candidate_alu(container: &[u8], func: Function, at: At, opt: Opt) -> Result<Candidate, CandidateError> {
    candidate(container, func, at, opt, Box::new(NoEnv))
}

/// Container parts that carry the body (and its hash) rather than the interface.
const BODY_PARTS: [[u8; 4]; 3] = [*b"DXIL", *b"HASH", *b"ILDB"];

/// Every way `candidate` differs from `reference` outside the DXIL body: `HostShader`
/// fields and container parts (signatures, PSV, root layout, feature flags, ...).
/// Empty = the interface is byte-identical.
pub fn interface_diff(reference: &HostShader, candidate: &HostShader) -> Vec<String> {
    let mut out = Vec::new();
    let mut a = reference.clone();
    let mut b = candidate.clone();
    a.dxil.clear();
    b.dxil.clear();
    if a != b {
        out.push("HostShader fields differ".to_owned());
    }
    match (Container::parse(&reference.dxil), Container::parse(&candidate.dxil)) {
        (Ok(r), Ok(c)) => {
            let keep = |p: &&larp_shader::Part<'_>| !BODY_PARTS.contains(&p.fourcc.0);
            let rp: Vec<_> = r.parts.iter().filter(keep).map(|p| (p.fourcc.0, p.data)).collect();
            let cp: Vec<_> = c.parts.iter().filter(keep).map(|p| (p.fourcc.0, p.data)).collect();
            if rp.len() != cp.len() {
                out.push(format!("{} interface parts vs {}", rp.len(), cp.len()));
            }
            for ((rf, rd), (cf, cd)) in rp.iter().zip(&cp) {
                if rf != cf || rd != cd {
                    out.push(format!("part {} differs", String::from_utf8_lossy(rf)));
                }
            }
            let dxil = FourCC(*b"DXIL");
            if c.part(dxil).is_none() {
                out.push("no DXIL part".to_owned());
            }
        }
        (r, c) => out.push(format!("container parse: reference {:?}, candidate {:?}", r.is_ok(), c.is_ok())),
    }
    out
}

thread_local! {
    static LAST_DIFF: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// With `EMIT_DIFF` set: the first interpreter difference (larp-shader's `interp`, four
/// seeds) between the reference and the candidate of the last [`candidate`] on this
/// thread, if any. Evidence only (the interpreter hashes `dx.op` calls); T4 decides.
pub fn take_last_diff() -> Option<String> {
    LAST_DIFF.with(|d| d.borrow_mut().take())
}

struct CountHook(Rc<RefCell<usize>>);

impl Hook for CountHook {
    fn before_clean_up(&mut self, _: &mut Bridge<'_>) {}
    fn after_clean_up(&mut self, br: &mut Bridge<'_>) {
        *self.0.borrow_mut() = br.reached_insts();
        if std::env::var_os("EMIT_HIST").is_some() {
            eprintln!("HIST ref {}", histogram(br));
        }
    }
}

struct KeepHook(Rc<RefCell<Option<(larp_shader::emit::bitcode::check_bridge::Kept, usize)>>>);


impl Hook for KeepHook {
    fn before_clean_up(&mut self, _: &mut Bridge<'_>) {}
    fn after_clean_up(&mut self, br: &mut Bridge<'_>) {
        *self.0.borrow_mut() = Some((larp_shader::emit::bitcode::check_bridge::Kept::of(br), br.reached_insts()));
    }
}

/// Today's translation of `container` and its finished module (after the clean-up).
pub fn reference_kept(container: &[u8]) -> Option<Reference> {
    let k = Rc::new(RefCell::new(None));
    let (r, _) = with_hook(Box::new(KeepHook(k.clone())), || larp_shader::emit::translate(container));
    let shader = r.ok()?;
    let (kept, insts) = k.borrow_mut().take()?;
    Some(Reference { shader, kept, insts })
}

/// Today's translation of `container` and `main`'s reached instructions in its finished
/// module (the same count as [`Candidate::final_insts`]).
pub fn final_reference_insts(container: &[u8]) -> Result<(HostShader, usize), ShaderError> {
    let n = Rc::new(RefCell::new(0));
    let (r, _) = with_hook(Box::new(CountHook(n.clone())), || larp_shader::emit::translate(container));
    let k = *n.borrow();
    r.map(|s| (s, k))
}

/// Instruction kinds of `main` (LLVM op, or the callee's name), counted: for finding where
/// a candidate differs from its reference in size. Diagnostics only.
pub fn histogram(br: &Bridge<'_>) -> String {
    use larp_shader::emit::decomp_bridge::OpDef;
    let s = br.snapshot();
    let mut h: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for b in &s.blocks {
        for &i in b.phis.iter().chain(&b.body) {
            let k = match &s.insts[i as usize].op {
                OpDef::Bin(c, ..) => format!("bin{c}"),
                OpDef::Cast(c, _) => format!("cast{c}"),
                OpDef::Cmp(c, ..) => format!("cmp{c}"),
                OpDef::Select(..) => "select".into(),
                OpDef::Extract(..) => "extract".into(),
                OpDef::Call(f, _) => s.funcs[*f as usize].name.clone(),
                OpDef::Phi(_) => "phi".into(),
                OpDef::Gep(..) => "gep".into(),
                OpDef::Load(_) => "load".into(),
                OpDef::Store(..) => "store".into(),
                OpDef::AtomicRmw(..) => "rmw".into(),
                OpDef::CmpXchg(..) => "cmpxchg".into(),
            };
            *h.entry(k).or_default() += 1;
        }
    }
    h.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ")
}

/// Whether `container`'s program writes cross-pipeline invariant values (see
/// [`CandidateError::Invariant`]).
pub fn invariant_outputs(container: &[u8]) -> Option<&'static str> {
    let (native, _) = larp_shader::emit::decomp_input(container).ok()?;
    match native.stage {
        larp_shader::native::HwStage::Vs | larp_shader::native::HwStage::Ms => Some("a position export"),
        larp_shader::native::HwStage::Ps => {
            let c = Container::parse(container).ok()?;
            let osg = c.parts.iter().find(|p| &p.fourcc.0 == b"OSG1")?;
            osg.data.windows(8).any(|w| w == b"SV_Depth").then_some("a depth export")
        }
        _ => None,
    }
}

/// The machine instructions (origins) the reference's discards were made for, except the
/// loop-limit abort's (the emitter makes its own, `Rule::LoopLimit`).
fn reference_discards(br: &Bridge<'_>, origins: &[(u32, u32)]) -> Vec<(u32, u32)> {
    use larp_shader::emit::decomp_bridge::{OpDef, TermDef, Val};
    let s = br.snapshot();
    let Some(d) = s.funcs.iter().position(|f| f.name == "dx.op.discard") else { return Vec::new() };
    // the abort block: the not-taken side of `icmp ult (add counter, 1), limit` on a back edge
    let counted = |c: Val| match c {
        Val::Inst(k) => match s.insts[k as usize].op {
            OpDef::Cmp(36, Val::Inst(n), _) => {
                matches!(s.insts[n as usize].op, OpDef::Bin(0, Val::Inst(p), _) if matches!(s.insts[p as usize].op, OpDef::Phi(_)))
            }
            _ => false,
        },
        _ => false,
    };
    let aborts: std::collections::HashSet<usize> = s
        .blocks
        .iter()
        .filter_map(|b| match b.term {
            Some(TermDef::CondBr(c, _, f)) if counted(c) && s.blocks[f].body.len() == 1 => Some(f),
            _ => None,
        })
        .collect();
    let mut out = Vec::new();
    for (k, b) in s.blocks.iter().enumerate() {
        if aborts.contains(&k) {
            continue;
        }
        for &i in &b.body {
            if matches!(&s.insts[i as usize].op, OpDef::Call(f, _) if *f as usize == d) {
                out.push(origins.get(i as usize).copied().unwrap_or((u32::MAX, u32::MAX)));
            }
        }
    }
    out
}

fn has_kill(f: &Function) -> bool {
    fn walk(rs: &[crate::ir::Region]) -> bool {
        rs.iter().any(|r| match r {
            crate::ir::Region::Block(is) => is.iter().any(|i| matches!(i.op, crate::ir::Op::Kill)),
            crate::ir::Region::If { then, els, .. } => walk(then) || walk(els),
            crate::ir::Region::Loop(b) => walk(b),
            crate::ir::Region::Discard => true,
            _ => false,
        })
    }
    walk(&f.body)
}
