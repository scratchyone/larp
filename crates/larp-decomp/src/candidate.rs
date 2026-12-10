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

/// Where the body goes in: before larp-shader's ≈40 exact clean-up passes (they then run
/// on the emitted code too) or after them (the emitter's output exactly).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum At {
    BeforeCleanUp,
    AfterCleanUp,
}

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
    /// The structural verifier on the module right after the body went in.
    pub verified: Result<(), Vec<String>>,
}

#[derive(Debug)]
pub enum CandidateError {
    /// The reference translation itself failed.
    Translate(ShaderError),
    /// The emitter refused (the shader falls back whole).
    Emit(EmitError),
    /// The hook never ran (the translation took a path without the bridge, e.g. a
    /// shader with no clean-up passes).
    NoBridge,
}

type HookOut = Result<(EmitStats, usize, usize, Result<(), Vec<String>>), EmitError>;

struct EmitHook {
    func: Function,
    at: At,
    env: Box<dyn Env>,
    out: Rc<RefCell<Option<HookOut>>>,
}

impl EmitHook {
    fn run(&mut self, br: &mut Bridge<'_>) {
        if self.out.borrow().is_some() {
            return;
        }
        let reference = br.reached_insts();
        let f = std::mem::replace(&mut self.func, Function::new(false));
        let r = emit(&f, br, self.env.as_mut()).map(|e| {
            let verified = br.verify();
            (e, reference, br.reached_insts(), verified)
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
    }
}

/// Optimise `func` (the DIR of `container`), emit it into `container`'s translation and
/// return the candidate. `env` resolves memory, descriptors, inputs and exports.
pub fn candidate(container: &[u8], func: Function, at: At, env: Box<dyn Env>) -> Result<Candidate, CandidateError> {
    let out = Rc::new(RefCell::new(None));
    let hook = EmitHook { func, at, env, out: out.clone() };
    let (r, _) = with_hook(Box::new(hook), || larp_shader::emit::translate(container));
    let shader = r.map_err(CandidateError::Translate)?;
    let got = out.borrow_mut().take();
    match got {
        None => Err(CandidateError::NoBridge),
        Some(Err(e)) => Err(CandidateError::Emit(e)),
        Some(Ok((emit, reference_insts, candidate_insts, verified))) => {
            Ok(Candidate { shader, emit, reference_insts, candidate_insts, verified })
        }
    }
}

/// [`candidate`] with no resolver (pure-ALU programs only).
pub fn candidate_alu(container: &[u8], func: Function, at: At) -> Result<Candidate, CandidateError> {
    candidate(container, func, at, Box::new(NoEnv))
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
