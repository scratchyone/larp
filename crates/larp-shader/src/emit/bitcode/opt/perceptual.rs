//! `LARP_PERCEPTUAL`: the perceptual-exactness tier.
//!
//! Every value of a program is either *exact* (its bits must stay what the
//! exact translation computes) or *tolerant* (it only ever reaches pixels, so
//! an error far below what an eye can see is allowed). The split is made per
//! program, from the program alone, by a backward demand walk:
//!
//! - Exact seeds: every operand of an effect (memory and buffer writes,
//!   atomics, discard, wave and lane ops with effects, mesh counts and
//!   indices, every output of a vertex, mesh, geometry, hull or domain
//!   program, depth, coverage and stencil outputs, integer render targets,
//!   alpha of render target 0), every branch condition, every non-float
//!   operand of a read (addresses, indices, coordinates of loads, handles,
//!   descriptor words of every read), every pointer, and what group-shared stores write as
//!   soon as one group-shared load is exact.
//! - Exactness spreads to every operand of an exact value (a `select`'s
//!   condition only when the `select` itself is exact).
//! - Everything else is tolerant: it reaches only the float components of a
//!   pixel program's colour targets ([`Module::perc_outputs`]) or, with
//!   [`TEX_STORES`], the float values of a texture store, through
//!   arithmetic, selects, texture samples (whose float coordinates inherit the
//!   sample's class) and lane-local pure calls.
//!
//! What it buys, by bit of [`bits`]:
//! - [`SIGN_BLIND`]: a tolerant colour store sees `-0.0` and `+0.0` alike, so
//!   [`FINITE_MUL`](super::FINITE_MUL) may drop more legacy-multiply guards
//!   (only guards on tolerant values, and only where `0 * Inf` / `0 * NaN`
//!   still cannot happen).
//! - [`ASSUME_FINITE`]: on tolerant guards only, the values a program reads
//!   (inputs, constants, texture and buffer reads) count as finite with a
//!   magnitude bound ([`assume_bound`]); infinities made inside the program
//!   (a reciprocal of zero, an overflow) are still tracked.
//! - [`FMAD`]: every tolerant `fmul + fadd` becomes one `FMad`, whatever the
//!   product's other uses (a rule of the expression alone, so two programs
//!   with the same expression fuse it the same way).
//! - [`ARCP_NSZ`]: tolerant float `fadd`/`fsub`/`fmul`/`fdiv` carry the
//!   `arcp` and `nsz` fast-math flags. Never `nnan`/`ninf`/`fast`.
//!
//! What it can't see: a colour target or texture another frame reads back
//! (temporal history) or the CPU reads. Those are guarded by the perceptual
//! verification (several frames, FLIP and HDR error), not here.

use super::super::{Attr, Bin, Cast, Module, Op, Term, TypeDef, V, for_each_operand, successors};
use super::{Effect, map_operands};
use super::super::pred;

/// Classify and count only ([`stats`]); the DXIL is unchanged.
pub const CLASSIFY: u32 = 1;
/// Tolerant colour stores are blind to the sign of zero.
pub const SIGN_BLIND: u32 = 2;
/// Read values count as finite on tolerant guards.
pub const ASSUME_FINITE: u32 = 4;
/// Tolerant `fmul + fadd` becomes `FMad`.
pub const FMAD: u32 = 8;
/// `arcp nsz` on tolerant float arithmetic.
pub const ARCP_NSZ: u32 = 16;
/// The float values a compute or pixel program stores to a texture are
/// tolerant sinks too (off: only pixel colour targets are). Such a texture
/// may be read back as data by a later pass (a depth pyramid, particle
/// state), which only the frame-level verification can rule out.
pub const TEX_STORES: u32 = 32;
/// A branch whose two ways differ only in tolerant values (no exact effect
/// between the branch and where its ways meet, no exact value merged there,
/// not a loop) decides nothing exact: its condition follows those values
/// instead of being exact.
pub const BRANCHES: u32 = 64;
/// Alpha of render target 0 is tolerant too (off: exact, since alpha to
/// coverage would turn it into coverage; only for pipelines without it).
pub const RT0_ALPHA: u32 = 128;
/// Every legacy-multiply guard on a tolerant value becomes the plain product,
/// with no proof that `0 * Inf` / `0 * NaN` cannot happen (where it does, the
/// legacy `+0` becomes NaN). Only the perceptual verification can accept it.
pub const UNGUARD: u32 = 256;
/// Each tolerant colour or texture store (not a mesh program's vertex
/// output: its pixel stage's stores do it) writes `0` for a NaN (two
/// instructions a store), so a NaN [`UNGUARD`] lets in stays one pixel and
/// never reaches an upscaler's history.
pub const SCRUB: u32 = 512;
/// A mesh program is translated once per pixel stage, and its vertex
/// outputs that pixel stage only reads into tolerant values are tolerant
/// sinks too ([`record_pixel_inputs`], `translate_mesh_perceptual`). Position,
/// clip and cull outputs stay exact; so does every output a pixel stage
/// reads into an exact value (an alpha test's coordinates), so a depth
/// prepass and its main pass still agree on what they discard.
pub const INTERP: u32 = 1024;

/// A pixel stage's tolerant inputs: (semantic, semantic index, first column,
/// tolerant columns relative to it).
pub type TolerantInputs = Vec<(String, u32, u8, u8)>;

fn pixel_registry() -> &'static std::sync::Mutex<std::collections::HashMap<[u8; 32], TolerantInputs>> {
    static R: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<[u8; 32], TolerantInputs>>> =
        std::sync::OnceLock::new();
    R.get_or_init(Default::default)
}

/// Records the tolerant inputs of the pixel stage whose container is `dxil`.
pub(crate) fn record_pixel_inputs(dxil: &[u8], inputs: TolerantInputs) {
    let key = *blake3::hash(dxil).as_bytes();
    pixel_registry().lock().unwrap_or_else(|e| e.into_inner()).insert(key, inputs);
}

/// The tolerant inputs recorded for the pixel stage whose container is
/// `dxil` (`None`: not translated in this run with [`INTERP`], or none).
pub fn pixel_inputs_tolerant(dxil: &[u8]) -> Option<TolerantInputs> {
    let key = *blake3::hash(dxil).as_bytes();
    pixel_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .filter(|v| v.iter().any(|e| e.3 != 0))
        .cloned()
}

/// What makes a value exact, for the census ([`Stats::guards_exact_by`]).
pub const SEED_POSITION: u32 = 0;
pub const SEED_OUTPUT: u32 = 1;
pub const SEED_BUFFER_STORE: u32 = 2;
pub const SEED_TEXTURE_STORE: u32 = 3;
pub const SEED_EFFECT: u32 = 4;
pub const SEED_BRANCH: u32 = 5;
pub const SEED_ADDRESS: u32 = 6;
/// Integer coordinates and offsets of texture reads (a different texel, not
/// different data): split from [`SEED_ADDRESS`] for the census.
pub const SEED_TEXEL: u32 = 7;
pub const SEEDS: usize = 8;

/// LLVM 3.7 bitcode fast-math flag bits.
pub(crate) const FMF_NSZ: u8 = 1 << 3;
pub(crate) const FMF_ARCP: u8 = 1 << 4;

/// `LARP_PERCEPTUAL` (a bit mask of the constants above; unset or 0 = off).
pub fn bits() -> u32 {
    #[cfg(test)]
    if let Some(b) = TEST_BITS.get() {
        return b;
    }
    static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| {
        std::env::var("LARP_PERCEPTUAL")
            .ok()
            .and_then(|v| {
                let v = v.trim();
                v.strip_prefix("0x")
                    .map_or_else(|| v.parse().ok(), |h| u32::from_str_radix(h, 16).ok())
            })
            .unwrap_or(0)
    })
}

/// The magnitude [`ASSUME_FINITE`] gives read values: `2^LARP_PERCEPTUAL_INPUT_LOG2`
/// (default 32, at most 126).
pub fn assume_bound() -> f32 {
    static B: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        let e = std::env::var("LARP_PERCEPTUAL_INPUT_LOG2")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .unwrap_or(32)
            .clamp(0, 126);
        2f32.powi(e)
    })
}

/// `LARP_PERCEPTUAL_RELAX`: a mask of `1 << SEED_*` categories whose exact
/// seeds are dropped (research only: each relaxes Rachel's must-be-exact
/// list, which is hers to approve; unset or 0 = none).
pub fn relax() -> u32 {
    static R: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("LARP_PERCEPTUAL_RELAX")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
            & !(1 << SEED_POSITION)
    })
}

#[cfg(test)]
thread_local! {
    static TEST_BITS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_bits(b: Option<u32>) -> Option<u32> {
    TEST_BITS.replace(b)
}

/// What one program's tier did, for the census.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    /// Live instructions, and those of float type.
    pub insts: u32,
    pub float_insts: u32,
    /// Live float instructions classified tolerant.
    pub tolerant_float: u32,
    /// Legacy-multiply guards (`select(.., +0.0, fmul)`) before the tier, and
    /// those on tolerant values.
    pub guards: u32,
    pub tolerant_guards: u32,
    /// Guards left after the tier.
    pub guards_after: u32,
    /// `FMad`s the tier made.
    pub fmads: u32,
    /// Instructions given `arcp nsz`.
    pub flagged: u32,
    /// With [`CLASSIFY`]: per `SEED_*`, the guards that seed alone makes
    /// exact (a guard can count under several).
    pub guards_exact_by: [u32; SEEDS],
    /// With [`CLASSIFY`]: per `SEED_*`, the guards that would turn tolerant
    /// if that seed alone were dropped (what relaxing it is worth).
    pub guards_freed_without: [u32; SEEDS],
    /// Float divides (larp makes every `v_rcp_f32` one), and those on
    /// tolerant values (what `arcp` may turn into a hardware reciprocal).
    pub fdivs: u32,
    pub tolerant_fdivs: u32,
    /// Guards [`UNGUARD`] made plain products, and stores [`SCRUB`] guarded.
    pub unguarded: u32,
    pub scrubbed: u32,
}

thread_local! {
    static LAST: std::cell::Cell<Option<Stats>> = const { std::cell::Cell::new(None) };
}

/// The [`Stats`] of the last program translated on this thread with the tier
/// on, taken (so a program without them reads `None`).
pub fn take_stats() -> Option<Stats> {
    LAST.take()
}

/// The classification [`Module::perceptual_classify`] hands to
/// [`Module::simplify_legacy_mul_in`].
pub(crate) struct Perc {
    /// Per instruction: tolerant.
    pub tolerant: Vec<bool>,
    /// Per instruction: a tolerant colour or texture store (blind to the sign
    /// of zero of what it stores).
    pub sign_blind: Vec<bool>,
    /// [`ASSUME_FINITE`]'s bound, when on.
    pub assume: Option<f32>,
}

impl Module {
    fn is_floaty(&self, ty: super::Ty) -> bool {
        matches!(self.types[ty.0 as usize], TypeDef::Float | TypeDef::Half | TypeDef::Double)
    }

    fn is_f32(&self, ty: super::Ty) -> bool {
        matches!(self.types[ty.0 as usize], TypeDef::Float)
    }

    /// Whether instruction `i` is a value the program reads from outside
    /// (an input, a constant, a texture or buffer read, a group-shared load,
    /// a float made from loaded bits): what [`ASSUME_FINITE`] bounds.
    pub(crate) fn perceptual_read(&self, i: u32) -> bool {
        let read_call = |f: u32| {
            let name = &self.funcs[f as usize].name;
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            matches!(self.funcs[f as usize].attr, Some(Attr::ReadOnly))
                || ["loadInput", "attributeAtVertex", "evalCentroid", "evalSampleIndex", "evalSnapped", "cbufferLoad"]
                    .iter()
                    .any(|p| short.starts_with(p))
        };
        match &self.insts[i as usize].op {
            Op::Call(f, _) => read_call(*f),
            Op::Extract(V::Inst(c), _) => {
                matches!(&self.insts[*c as usize].op, Op::Call(f, _) if read_call(*f))
            }
            Op::Load(_) => true,
            Op::Cast(Cast::Bitcast, x) => !self.is_floaty(self.type_of(*x)),
            _ => false,
        }
    }

    /// Per instruction, whether it is exact, and per instruction, whether it
    /// is a tolerant store (module docs).
    pub(crate) fn perceptual_classify(&self) -> (Vec<bool>, Vec<bool>) {
        self.perceptual_classify_from(u32::MAX & !relax())
    }

    /// [`Self::perceptual_classify`] with only the exact seeds of the
    /// categories in `cats` (bits of `1 << SEED_*`), for the census's
    /// attribution of what keeps a value exact.
    pub(crate) fn perceptual_classify_from(&self, cats: u32) -> (Vec<bool>, Vec<bool>) {
        let tex_stores = self.perc_texture_stores && bits() & TEX_STORES != 0;
        let n = self.insts.len();
        let effects = self.effects();
        let reached = self.reached();
        let mut exact = vec![false; n];
        let mut sign_blind = vec![false; n];
        let mut work: Vec<u32> = Vec::new();
        let mut lds_values: Vec<V> = Vec::new();
        let mut lds_loads: Vec<u32> = Vec::new();
        let mut branches: Vec<(usize, V)> = Vec::new();
        let push = |work: &mut Vec<u32>, cat: u32, v: V| {
            if let V::Inst(i) = v
                && cats & (1 << cat) != 0
            {
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                match &self.insts[id as usize].op {
                    Op::Call(f, args) => {
                        let func = &self.funcs[*f as usize];
                        let name = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
                        let output = ["storeOutput.", "storeVertexOutput.", "storePrimitiveOutput.", "storePatchConstant."]
                            .iter()
                            .any(|p| name.starts_with(p));
                        if output && args.len() >= 5 {
                            let sig = self.int_k(args[1]).map(|(_, k)| k as u32);
                            let col = self.int_k(args[3]).map(|(_, k)| k as u8);
                            let tolerant = (name.starts_with("storeOutput.") || name.starts_with("storeVertexOutput."))
                                && match (sig, col) {
                                    (Some(s), Some(c)) => self
                                        .perc_outputs
                                        .iter()
                                        .any(|&(ts, mask)| ts == s && mask & (1 << c) != 0),
                                    _ => false,
                                }
                                && self.is_floaty(self.type_of(args[4]));
                            let cat = if sig.is_some_and(|s| self.perc_position_outputs.contains(&s)) {
                                SEED_POSITION
                            } else {
                                SEED_OUTPUT
                            };
                            if tolerant {
                                sign_blind[id as usize] = true;
                                for (k, &a) in args.iter().enumerate() {
                                    if k != 4 {
                                        push(&mut work, SEED_ADDRESS, a);
                                    }
                                }
                            } else {
                                args.iter().for_each(|&a| push(&mut work, cat, a));
                            }
                        } else if name.starts_with("textureStore.") && args.len() == 10 {
                            let tolerant_vals = tex_stores
                                && self.is_floaty(self.type_of(args[5]));
                            for (k, &a) in args.iter().enumerate() {
                                if !(tolerant_vals && (5..9).contains(&k)) {
                                    let cat = if (5..9).contains(&k) { SEED_TEXTURE_STORE } else { SEED_ADDRESS };
                                    push(&mut work, cat, a);
                                }
                            }
                            sign_blind[id as usize] = tolerant_vals;
                        } else if effects[*f as usize] == Effect::Writes {
                            let cat = if name.starts_with("rawBufferStore")
                                || name.starts_with("bufferStore")
                                || name.starts_with("atomic")
                            {
                                SEED_BUFFER_STORE
                            } else {
                                SEED_EFFECT
                            };
                            args.iter().for_each(|&a| push(&mut work, cat, a));
                            push(&mut work, cat, V::Inst(id));
                        } else if matches!(func.attr, Some(Attr::ReadOnly)) {
                            // A read: its handle, addresses, indices and
                            // integer coordinates stay exact; float
                            // coordinates (a sample's) follow the read's class.
                            let texel = ["textureLoad", "sample", "textureGather", "calculateLOD"]
                                .iter()
                                .any(|p| name.starts_with(p));
                            for &a in args {
                                let ty = self.type_of(a);
                                if !self.is_floaty(ty) {
                                    let int = matches!(self.types[ty.0 as usize], TypeDef::Int(_));
                                    push(&mut work, if texel && int { SEED_TEXEL } else { SEED_ADDRESS }, a);
                                }
                            }
                        }
                        // Pure arithmetic and lane moves (f16 packing,
                        // integer ops on float bits): every operand follows
                        // the call's class. What a handle or an index reaches
                        // is exact through the read that uses it.
                    }
                    Op::Store(p, v) => {
                        push(&mut work, SEED_ADDRESS, *p);
                        lds_values.push(*v);
                    }
                    Op::Load(p) => {
                        push(&mut work, SEED_ADDRESS, *p);
                        lds_loads.push(id);
                    }
                    Op::Gep(..) => {
                        for_each_operand(&self.insts[id as usize].op, |a| push(&mut work, SEED_ADDRESS, a));
                    }
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                        for_each_operand(&self.insts[id as usize].op, |a| push(&mut work, SEED_BUFFER_STORE, a));
                        push(&mut work, SEED_BUFFER_STORE, V::Inst(id));
                    }
                    _ => {}
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                if bits() & BRANCHES != 0 {
                    branches.push((b, c));
                } else {
                    push(&mut work, SEED_BRANCH, c);
                }
            }
        }
        let ipdom = if branches.is_empty() { Vec::new() } else { self.post_dominators(&reached) };
        let mut lds_done = false;
        loop {
            while let Some(i) = work.pop() {
                if std::mem::replace(&mut exact[i as usize], true) {
                    continue;
                }
                for_each_operand(&self.insts[i as usize].op, |a| {
                    if let V::Inst(j) = a {
                        work.push(j);
                    }
                });
            }
            let before = branches.len();
            branches.retain(|&(b, c)| {
                if self.branch_decides_exact(b, &ipdom, &exact, &sign_blind) {
                    push(&mut work, SEED_BRANCH, c);
                    false
                } else {
                    true
                }
            });
            if branches.len() != before {
                continue;
            }
            if lds_done || !lds_loads.iter().any(|&l| exact[l as usize]) {
                break;
            }
            lds_done = true;
            lds_values.iter().for_each(|&v| {
                if let V::Inst(j) = v {
                    work.push(j);
                }
            });
        }
        (exact, sign_blind)
    }

    /// Immediate post-dominator of each reached block (`None` for the exit
    /// side: blocks that return, and blocks that never reach a return).
    fn post_dominators(&self, reached: &[bool]) -> Vec<Option<usize>> {
        let n = self.blocks.len();
        let exit = n;
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &s in successors(blk.term).iter() {
                preds[s].push(b);
            }
            if matches!(blk.term, Some(Term::Ret)) {
                preds[exit].push(b);
            }
        }
        // Post-order of the reversed graph from the exit.
        let mut order = Vec::with_capacity(n + 1);
        let mut seen = vec![false; n + 1];
        let mut stack = vec![(exit, 0usize)];
        seen[exit] = true;
        while let Some(&mut (x, ref mut k)) = stack.last_mut() {
            if let Some(&p) = preds[x].get(*k) {
                *k += 1;
                if !seen[p] {
                    seen[p] = true;
                    stack.push((p, 0));
                }
            } else {
                order.push(x);
                stack.pop();
            }
        }
        let mut num = vec![usize::MAX; n + 1];
        for (i, &x) in order.iter().enumerate() {
            num[x] = i;
        }
        let mut idom: Vec<Option<usize>> = vec![None; n + 1];
        idom[exit] = Some(exit);
        let mut changed = true;
        while changed {
            changed = false;
            for &x in order.iter().rev() {
                if x == exit {
                    continue;
                }
                let succ: Vec<usize> = if matches!(self.blocks[x].term, Some(Term::Ret)) {
                    vec![exit]
                } else {
                    successors(self.blocks[x].term).iter().copied().collect()
                };
                let mut new: Option<usize> = None;
                for s in succ {
                    if idom[s].is_none() {
                        continue;
                    }
                    new = Some(match new {
                        None => s,
                        Some(mut a) => {
                            let mut b = s;
                            while a != b {
                                while num[a] < num[b] {
                                    a = idom[a].unwrap();
                                }
                                while num[b] < num[a] {
                                    b = idom[b].unwrap();
                                }
                            }
                            a
                        }
                    });
                }
                if new.is_some() && idom[x] != new {
                    idom[x] = new;
                    changed = true;
                }
            }
        }
        idom.truncate(n);
        idom.into_iter().map(|d| d.filter(|&d| d != exit)).collect()
    }

    /// Whether the branch ending block `b` decides anything exact: an exact
    /// effect or an exact merged value between it and its post-dominator, a
    /// way back to `b` (a loop), or no post-dominator to bound it.
    fn branch_decides_exact(&self, b: usize, ipdom: &[Option<usize>], exact: &[bool], sign_blind: &[bool]) -> bool {
        let effects = self.effects();
        let stop = ipdom[b];
        let mut seen = vec![false; self.blocks.len()];
        let mut work: Vec<usize> = successors(self.blocks[b].term).iter().copied().collect();
        let exact_phis = |x: usize| self.blocks[x].phis.iter().any(|&p| exact[p as usize]);
        if let Some(p) = stop
            && exact_phis(p)
        {
            return true;
        }
        while let Some(x) = work.pop() {
            if Some(x) == stop || std::mem::replace(&mut seen[x], true) {
                continue;
            }
            if x == b {
                return true;
            }
            let blk = &self.blocks[x];
            if stop.is_none() && matches!(blk.term, Some(Term::Ret)) {
                // Both ways run to the end: whatever this way does is decided.
                return true;
            }
            if exact_phis(x) {
                return true;
            }
            for &i in &blk.body {
                let effect = match &self.insts[i as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                    Op::Call(f, _) => effects[*f as usize] == Effect::Writes && !sign_blind[i as usize],
                    _ => false,
                };
                if effect {
                    return true;
                }
            }
            work.extend(successors(blk.term).iter().copied());
        }
        false
    }

    /// Per input signature id: the columns some `loadInput` (or an
    /// evaluation at another place) reads, and those of them read into an
    /// exact value.
    pub(crate) fn perceptual_input_columns(&self) -> Vec<(u32, u8, u8)> {
        let (exact, _) = self.perceptual_classify();
        let mut cols: std::collections::BTreeMap<u32, (u8, u8)> = Default::default();
        for i in self.live_insts() {
            let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
            let name = &self.funcs[*f as usize].name;
            let reads_input = ["dx.op.loadInput.", "dx.op.attributeAtVertex.", "dx.op.evalCentroid.", "dx.op.evalSampleIndex.", "dx.op.evalSnapped."]
                .iter()
                .any(|p| name.starts_with(p));
            if !reads_input || args.len() < 4 {
                continue;
            }
            let e = cols.entry(self.int_k(args[1]).map_or(u32::MAX, |(_, k)| k as u32)).or_default();
            // A column the code picks at run time: every column, exact.
            let bit = self.int_k(args[3]).map_or(0xF, |(_, k)| 1u8 << (k & 7));
            e.0 |= bit;
            if exact[i as usize] || bit == 0xF {
                e.1 |= bit;
            }
        }
        cols.into_iter().map(|(s, (r, e))| (s, r, e)).collect()
    }

    /// The guard a legacy multiply leaves, `select(c, +0.0, fmul)`.
    fn is_legacy_guard(&self, i: u32) -> bool {
        let Op::Select(c, t, f) = self.insts[i as usize].op else { return false };
        // Not [`SCRUB`]'s NaN select.
        let scrub = matches!(c, V::Inst(ci) if matches!(self.insts[ci as usize].op, Op::Cmp(pred::UNO, ..)));
        !scrub
            && self.float_bits_k(t) == Some(0)
            && matches!(f, V::Inst(m) if matches!(self.insts[m as usize].op, Op::Bin(Bin::Mul, ..)))
    }

    fn live_insts(&self) -> Vec<u32> {
        let reached = self.reached();
        self.blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| reached[*b])
            .flat_map(|(_, blk)| blk.phis.iter().chain(&blk.body).copied())
            .collect()
    }

    /// The tier, after [`Module::optimise`] with `passes`; `bits` as
    /// [`bits`]. Returns what it did.
    pub(crate) fn perceptual(&mut self, bits: u32, passes: u32) -> Stats {
        let mut st = Stats::default();
        if self.blocks.is_empty() || bits == 0 {
            return st;
        }
        let tolerant_of = |m: &Self| {
            let (exact, sign_blind) = m.perceptual_classify();
            (exact.iter().map(|e| !e).collect::<Vec<bool>>(), sign_blind)
        };
        let (tolerant, _) = tolerant_of(self);
        for i in self.live_insts() {
            let ty = self.insts[i as usize].ty;
            st.insts += u32::from(!self.is_void(ty));
            if self.is_floaty(ty) {
                st.float_insts += 1;
                st.tolerant_float += u32::from(tolerant[i as usize]);
            }
            if self.is_floaty(ty) && matches!(self.insts[i as usize].op, Op::Bin(Bin::SDiv, ..)) {
                st.fdivs += 1;
                st.tolerant_fdivs += u32::from(tolerant[i as usize]);
            }
            if self.is_legacy_guard(i) {
                st.guards += 1;
                st.tolerant_guards += u32::from(tolerant[i as usize]);
            }
        }
        if bits & CLASSIFY != 0 {
            let guards: Vec<u32> = self.live_insts().into_iter().filter(|&i| self.is_legacy_guard(i)).collect();
            let (all, _) = self.perceptual_classify();
            for k in 0..SEEDS {
                let (exact, _) = self.perceptual_classify_from(1 << k);
                st.guards_exact_by[k] = guards.iter().filter(|&&g| exact[g as usize]).count() as u32;
                let (without, _) = self.perceptual_classify_from(u32::MAX & !(1 << k));
                st.guards_freed_without[k] =
                    guards.iter().filter(|&&g| all[g as usize] && !without[g as usize]).count() as u32;
            }
        }
        if bits & (SIGN_BLIND | ASSUME_FINITE) != 0 && passes & super::FINITE_MUL != 0 {
            let bit_alg = passes & super::BIT_ALG != 0;
            let deep_nz = passes & super::MINCUT_RETYPE != 0;
            for _ in 0..4 {
                let (tolerant, sign_blind) = tolerant_of(self);
                let perc = Perc {
                    tolerant,
                    sign_blind: if bits & SIGN_BLIND != 0 { sign_blind } else { Vec::new() },
                    assume: (bits & ASSUME_FINITE != 0).then(assume_bound),
                };
                if !self.simplify_legacy_mul_in(
                    bit_alg,
                    deep_nz,
                    passes & super::GUARDED_FUSE != 0,
                    passes & super::MS_PS_HOT != 0,
                    passes & super::CS_HOT != 0,
                    passes & super::MESH_PSO_OPT != 0,
                    Some(&perc),
                ) {
                    break;
                }
                if passes & super::DEAD != 0 {
                    self.drop_dead_insts();
                }
            }
        }
        if bits & UNGUARD != 0 {
            st.unguarded = self.perceptual_unguard();
            if st.unguarded > 0 && passes & super::DEAD != 0 {
                self.drop_dead_insts();
            }
        }
        if bits & SCRUB != 0 {
            st.scrubbed = self.perceptual_scrub();
        }
        if bits & FMAD != 0 {
            st.fmads = self.perceptual_fmad();
            if st.fmads > 0 && passes & super::DEAD != 0 {
                self.drop_dead_insts();
            }
        }
        if bits & ARCP_NSZ != 0 {
            let (tolerant, _) = tolerant_of(self);
            for i in self.live_insts() {
                let inst = &self.insts[i as usize];
                if tolerant[i as usize]
                    && self.is_floaty(inst.ty)
                    && matches!(inst.op, Op::Bin(Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv, ..))
                {
                    self.fmf.insert(i, FMF_ARCP | FMF_NSZ);
                    st.flagged += 1;
                }
            }
        }
        st.guards_after = self.live_insts().into_iter().filter(|&i| self.is_legacy_guard(i)).count() as u32;
        LAST.set(Some(st));
        st
    }

    /// The two factors of a legacy-multiply guard `select(c, +0.0, a * b)`
    /// whose `c` is `a == 0`, `b == 0`, or their `or`.
    fn guard_factors(&self, i: u32) -> Option<V> {
        let Op::Select(c, t, V::Inst(m)) = self.insts[i as usize].op else { return None };
        if self.float_bits_k(t) != Some(0) {
            return None;
        }
        let Op::Bin(Bin::Mul, a, b) = self.insts[m as usize].op else { return None };
        let zero_test = |v: V| -> Option<V> {
            let V::Inst(ci) = v else { return None };
            let Op::Cmp(pred::OEQ, x, y) = self.insts[ci as usize].op else { return None };
            if self.float_bits_k(y).is_some_and(|k| k & 0x7FFF_FFFF == 0) {
                Some(x)
            } else if self.float_bits_k(x).is_some_and(|k| k & 0x7FFF_FFFF == 0) {
                Some(y)
            } else {
                None
            }
        };
        let factor = |x: V| x == a || x == b;
        let ok = match zero_test(c) {
            Some(x) => factor(x),
            None => match c {
                V::Inst(oi) => match self.insts[oi as usize].op {
                    Op::Bin(Bin::Or, c1, c2) => {
                        zero_test(c1).is_some_and(factor) && zero_test(c2).is_some_and(factor)
                    }
                    _ => false,
                },
                _ => false,
            },
        };
        ok.then_some(V::Inst(m))
    }

    /// [`UNGUARD`]: tolerant guards become their plain product.
    fn perceptual_unguard(&mut self) -> u32 {
        let (exact, _) = self.perceptual_classify();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut n = 0;
        for i in self.live_insts() {
            if exact[i as usize] {
                continue;
            }
            if let Some(m) = self.guard_factors(i) {
                repl[i as usize] = Some(m);
                n += 1;
            }
        }
        if n == 0 {
            return 0;
        }
        let resolve = |v: V| match v {
            V::Inst(i) => repl[i as usize].unwrap_or(v),
            _ => v,
        };
        for b in 0..self.blocks.len() {
            let ids: Vec<u32> = self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied().collect();
            for i in ids {
                map_operands(&mut self.insts[i as usize].op, resolve);
            }
        }
        n
    }

    /// [`SCRUB`]: each tolerant store's float values pass through
    /// `select(uno(v, v), +0.0, v)`, placed just before the store.
    fn perceptual_scrub(&mut self) -> u32 {
        let (_, sign_blind) = self.perceptual_classify();
        let zero = self.f32(0);
        let mut n = 0;
        for b in 0..self.blocks.len() {
            let mut k = 0;
            while k < self.blocks[b].body.len() {
                let id = self.blocks[b].body[k];
                if !sign_blind.get(id as usize).copied().unwrap_or(false) {
                    k += 1;
                    continue;
                }
                let Op::Call(f, args) = self.insts[id as usize].op.clone() else {
                    k += 1;
                    continue;
                };
                let name = &self.funcs[f as usize].name;
                // A vertex output's NaN reaches only tolerant pixel values,
                // which the pixel stage's own stores scrub.
                if name.contains("VertexOutput.") {
                    k += 1;
                    continue;
                }
                let slots: Vec<usize> = if name.contains("Output.") {
                    vec![4]
                } else {
                    (5..9).collect()
                };
                let mut args = args;
                let start = self.blocks[b].body.len();
                for &s in &slots {
                    let v = args[s];
                    if !self.is_f32(self.type_of(v)) || matches!(v, V::Const(_)) {
                        continue;
                    }
                    let nan = self.cmp(b, pred::UNO, v, v);
                    args[s] = self.select(b, nan, zero, v);
                }
                let made: Vec<u32> = self.blocks[b].body.drain(start..).collect();
                let added = made.len();
                for (j, m) in made.into_iter().enumerate() {
                    self.blocks[b].body.insert(k + j, m);
                }
                self.insts[id as usize].op = Op::Call(f, args);
                n += u32::from(added > 0);
                k += added + 1;
            }
        }
        n
    }

    /// [`FMAD`]: every tolerant f32 `fadd` with an f32 `fmul` operand becomes
    /// `FMad`. The product stays for its other uses, if it has any.
    fn perceptual_fmad(&mut self) -> u32 {
        let (exact, _) = self.perceptual_classify();
        let mut fused = Vec::new();
        for i in self.live_insts() {
            let inst = &self.insts[i as usize];
            if exact[i as usize] || !self.is_f32(inst.ty) {
                continue;
            }
            let Op::Bin(Bin::Add, x, y) = inst.op else { continue };
            let mul = |v: V| match v {
                V::Inst(m) => match self.insts[m as usize].op {
                    Op::Bin(Bin::Mul, a, b) if self.is_f32(self.insts[m as usize].ty) => Some((a, b)),
                    _ => None,
                },
                _ => None,
            };
            if let Some((a, b)) = mul(x) {
                fused.push((i, a, b, y));
            } else if let Some((a, b)) = mul(y) {
                fused.push((i, a, b, x));
            }
        }
        if fused.is_empty() {
            return 0;
        }
        let it = self.ty(TypeDef::Int(32));
        let ft = self.ty(TypeDef::Float);
        let fty = self.ty(TypeDef::Func(ft, vec![it, ft, ft, ft]));
        let V::Func(f) = self.function("dx.op.tertiary.f32", fty, Some(Attr::ReadNone), false) else {
            unreachable!()
        };
        let k = self.i32(46);
        for &(i, a, b, c) in &fused {
            self.insts[i as usize].op = Op::Call(f, vec![k, a, b, c]);
        }
        fused.len() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Attr, Bin, Cast, Module, Op, Term, Ty, V, pred};
    use super::super::{DEAD, FINITE_MUL, FOLD};
    use super::*;

    struct Ps {
        m: Module,
        b: usize,
        f32t: Ty,
        i32t: Ty,
    }

    /// A pixel-like module whose signature 0 is a tolerant colour target
    /// (all four components) and signature 1 an exact output.
    fn ps() -> Ps {
        let mut m = Module::default();
        let f32t = m.float();
        let i32t = m.int(32);
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        m.blocks[b].term = Some(Term::Ret);
        m.perc_outputs = vec![(0, 0b1111)];
        Ps { m, b, f32t, i32t }
    }

    impl Ps {
        fn read(&mut self, name: &str) -> V {
            let ft = self.m.func_ty(self.f32t, vec![]);
            let f = self.m.function(name, ft, Some(Attr::ReadOnly), false);
            self.m.call(self.b, f, vec![])
        }
        fn unary(&mut self, code: u32, x: V) -> V {
            let ft = self.m.func_ty(self.f32t, vec![self.i32t, self.f32t]);
            let f = self.m.function("dx.op.unary.f32", ft, Some(Attr::ReadNone), false);
            let k = self.m.i32(code);
            self.m.call(self.b, f, vec![k, x])
        }
        fn store(&mut self, sig: u32, v: V) {
            let void = self.m.void();
            let i8t = self.m.int(8);
            let ft = self.m.func_ty(void, vec![self.i32t, self.i32t, self.i32t, i8t, self.f32t]);
            let f = self.m.function("dx.op.storeOutput.f32", ft, Some(Attr::NoUnwind), false);
            let (k5, s, r, c) = (self.m.i32(5), self.m.i32(sig), self.m.i32(0), self.m.i8(0));
            self.m.call(self.b, f, vec![k5, s, r, c, v]);
        }
        fn discard(&mut self, c: V) {
            let void = self.m.void();
            let i1 = self.m.int(1);
            let ft = self.m.func_ty(void, vec![self.i32t, i1]);
            let f = self.m.function("dx.op.discard", ft, Some(Attr::NoUnwind), false);
            let k = self.m.i32(82);
            self.m.call(self.b, f, vec![k, c]);
        }
        fn legacy(&mut self, a: V, b: V) -> V {
            let mul = self.m.bin(self.b, Bin::Mul, a, b);
            let zero = self.m.f32(0);
            let az = self.m.cmp(self.b, pred::OEQ, a, zero);
            let bz = self.m.cmp(self.b, pred::OEQ, b, zero);
            let z = self.m.bin(self.b, Bin::Or, az, bz);
            self.m.select(self.b, z, zero, mul)
        }
        fn guards(&self) -> usize {
            self.m.live_insts().into_iter().filter(|&i| self.m.is_legacy_guard(i)).count()
        }
        fn exact(&self, v: V) -> bool {
            let V::Inst(i) = v else { panic!() };
            self.m.perceptual_classify().0[i as usize]
        }
    }

    const PASSES: u32 = DEAD | FOLD | FINITE_MUL;

    #[test]
    fn colour_is_tolerant_and_discard_outputs_and_addresses_are_exact() {
        let mut p = ps();
        let (x, y, z, w) = (p.read("x"), p.read("y"), p.read("z"), p.read("w"));
        let colour = p.m.bin(p.b, Bin::Mul, x, y);
        p.store(0, colour);
        let pos = p.m.bin(p.b, Bin::Add, x, z);
        p.store(1, pos);
        let alpha = p.m.bin(p.b, Bin::Mul, z, w);
        let half = p.m.f32(0.5f32.to_bits());
        let kill = p.m.cmp(p.b, pred::OLT, alpha, half);
        p.discard(kill);
        let idx_f = p.m.bin(p.b, Bin::Mul, y, w);
        let idx = p.m.cast(p.b, Cast::FpToUi, idx_f, p.i32t);
        let ft = p.m.func_ty(p.f32t, vec![p.i32t]);
        let lut = p.m.function("dx.op.bufferLoad.f32", ft, Some(Attr::ReadOnly), false);
        let looked = p.m.call(p.b, lut, vec![idx]);
        let tinted = p.m.bin(p.b, Bin::Mul, looked, x);
        p.store(0, tinted);
        assert!(!p.exact(colour));
        assert!(!p.exact(tinted));
        assert!(p.exact(pos), "an output outside perc_outputs is exact");
        assert!(p.exact(alpha), "what a discard decides on is exact");
        assert!(p.exact(idx_f), "what becomes an address is exact");
    }

    #[test]
    fn select_condition_follows_the_select() {
        let mut p = ps();
        let (x, y, z) = (p.read("x"), p.read("y"), p.read("z"));
        let c = p.m.cmp(p.b, pred::OLT, x, y);
        let s = p.m.select(p.b, c, y, z);
        p.store(0, s);
        let c2 = p.m.cmp(p.b, pred::OLT, z, y);
        let s2 = p.m.select(p.b, c2, x, y);
        p.store(1, s2);
        assert!(!p.exact(c));
        assert!(p.exact(c2));
    }

    #[test]
    fn group_shared_values_turn_exact_when_a_load_is() {
        let mut p = ps();
        let x = p.read("x");
        let arr = p.m.array(4, p.f32t);
        let g = p.m.global("g", arr, 3);
        let zero = p.m.i32(0);
        let ptr = p.m.element(p.b, g, zero);
        let v = p.m.bin(p.b, Bin::Mul, x, x);
        p.m.store(p.b, ptr, v);
        let back = p.m.load(p.b, ptr);
        p.store(1, back);
        assert!(p.exact(v), "an exact group-shared load makes every stored value exact");
    }

    #[test]
    fn assumed_finite_reads_drop_only_tolerant_guards() {
        // Assumed-finite reads alone still leave -0.0 where the legacy rule
        // gives +0.0; the colour store must also be blind to the sign of zero.
        let both = ASSUME_FINITE | SIGN_BLIND;
        for (sig, bits, left) in [(0, both, 0), (1, both, 1), (0, ASSUME_FINITE, 1), (0, SIGN_BLIND, 1)] {
            let mut p = ps();
            let (x, y) = (p.read("x"), p.read("y"));
            let g = p.legacy(x, y);
            p.store(sig, g);
            p.m.optimise(PASSES);
            assert_eq!(p.guards(), 1);
            let st = p.m.perceptual(bits, PASSES);
            assert_eq!(st.guards, 1);
            assert_eq!(p.guards(), left, "sig {sig} bits {bits}");
        }
    }

    #[test]
    fn assumed_finite_still_tracks_infinities_made_in_the_program() {
        let mut p = ps();
        let (x, y) = (p.read("x"), p.read("y"));
        let one = p.m.f32(1f32.to_bits());
        let r = p.m.bin(p.b, Bin::SDiv, one, x);
        let g = p.legacy(r, y);
        p.store(0, g);
        p.m.optimise(PASSES);
        p.m.perceptual(ASSUME_FINITE | SIGN_BLIND, PASSES);
        assert_eq!(p.guards(), 1, "0 * (1/0) must stay +0");
    }

    #[test]
    fn sign_blind_colour_store_drops_a_finite_guard_the_exact_tier_keeps() {
        for (sig, left) in [(0, 0), (1, 1)] {
            let mut p = ps();
            let x = p.read("x");
            let a = p.unary(7, x);
            let neg2 = p.m.f32((-2.0f32).to_bits());
            let g = p.legacy(a, neg2);
            p.store(sig, g);
            p.m.optimise(PASSES);
            assert_eq!(p.guards(), 1, "the exact tier keeps it");
            p.m.perceptual(SIGN_BLIND, PASSES);
            assert_eq!(p.guards(), left, "sig {sig}");
        }
    }

    #[test]
    fn fmad_and_flags_touch_only_tolerant_arithmetic() {
        let mut p = ps();
        let (x, y, z) = (p.read("x"), p.read("y"), p.read("z"));
        let mul = p.m.bin(p.b, Bin::Mul, x, y);
        let pos = p.m.bin(p.b, Bin::Add, mul, z);
        p.store(1, pos);
        let col = p.m.bin(p.b, Bin::Add, mul, x);
        p.store(0, col);
        p.m.optimise(DEAD);
        let st = p.m.perceptual(FMAD | ARCP_NSZ, DEAD);
        assert_eq!(st.fmads, 1);
        let (V::Inst(pi), V::Inst(ci), V::Inst(mi)) = (pos, col, mul) else { panic!() };
        assert!(matches!(p.m.insts[pi as usize].op, Op::Bin(Bin::Add, ..)));
        assert!(matches!(p.m.insts[mi as usize].op, Op::Bin(Bin::Mul, ..)));
        assert!(matches!(p.m.insts[ci as usize].op, Op::Call(..)));
        assert!(!p.m.fmf.contains_key(&pi) && !p.m.fmf.contains_key(&mi));
        p.m.write();
    }

    #[test]
    fn exact_slice_is_the_same_whatever_the_colour_code_around_it() {
        // The Jason splotches class: two programs with the same position
        // expression, one with colour code sharing its product. The
        // position's instructions must come out identical and unflagged.
        let shape = |with_colour: bool| {
            let mut p = ps();
            let (x, y, z) = (p.read("x"), p.read("y"), p.read("z"));
            let mul = p.m.bin(p.b, Bin::Mul, x, y);
            let pos = p.m.bin(p.b, Bin::Add, mul, z);
            p.store(1, pos);
            if with_colour {
                let c = p.m.bin(p.b, Bin::Add, mul, y);
                let g = p.legacy(c, x);
                p.store(0, g);
            }
            p.m.optimise(PASSES);
            p.m.perceptual(SIGN_BLIND | ASSUME_FINITE | FMAD | ARCP_NSZ, PASSES);
            let (V::Inst(pi), V::Inst(mi)) = (pos, mul) else { panic!() };
            (
                format!("{:?}", p.m.insts[pi as usize].op).starts_with("Bin(Add"),
                format!("{:?}", p.m.insts[mi as usize].op).starts_with("Bin(Mul"),
                p.m.fmf.get(&pi).copied(),
                p.m.fmf.get(&mi).copied(),
            )
        };
        assert_eq!(shape(false), (true, true, None, None));
        assert_eq!(shape(true), (true, true, None, None));
    }

    #[test]
    fn texture_stores_are_tolerant_only_when_asked() {
        for (asked, exact) in [(false, true), (true, false)] {
            let mut p = ps();
            p.m.perc_texture_stores = true;
            let (x, y) = (p.read("x"), p.read("y"));
            let v = p.m.bin(p.b, Bin::Mul, x, y);
            let void = p.m.void();
            let i8t = p.m.int(8);
            let h = p.read("handle");
            let ft = p.m.func_ty(void, vec![p.i32t, p.f32t, p.i32t, p.i32t, p.i32t, p.f32t, p.f32t, p.f32t, p.f32t, i8t]);
            let f = p.m.function("dx.op.textureStore.f32", ft, Some(Attr::NoUnwind), false);
            let (k, c, m) = (p.m.i32(67), p.m.i32(0), p.m.i8(15));
            p.m.call(p.b, f, vec![k, h, c, c, c, v, v, v, v, m]);
            let old = set_test_bits(Some(if asked { CLASSIFY | TEX_STORES } else { CLASSIFY }));
            assert_eq!(p.exact(v), exact, "asked {asked}");
            set_test_bits(old);
        }
    }

    #[test]
    fn unguard_takes_only_tolerant_guards_and_scrub_guards_the_store() {
        for (sig, left, scrubbed) in [(0, 0, 1), (1, 1, 0)] {
            let mut p = ps();
            let (x, y) = (p.read("x"), p.read("y"));
            let one = p.m.f32(1f32.to_bits());
            let r = p.m.bin(p.b, Bin::SDiv, one, x);
            let g = p.legacy(r, y);
            p.store(sig, g);
            p.m.optimise(PASSES);
            let st = p.m.perceptual(UNGUARD | SCRUB, PASSES);
            assert_eq!(p.guards(), left, "sig {sig}");
            assert_eq!(st.scrubbed, scrubbed);
            p.m.write();
        }
    }

    #[test]
    fn unguard_leaves_a_select_that_is_not_a_guard() {
        let mut p = ps();
        let (x, y, c) = (p.read("x"), p.read("y"), p.read("c"));
        let mul = p.m.bin(p.b, Bin::Mul, x, y);
        let zero = p.m.f32(0);
        let half = p.m.f32(0.5f32.to_bits());
        let cond = p.m.cmp(p.b, pred::OLT, c, half);
        let s = p.m.select(p.b, cond, zero, mul);
        p.store(0, s);
        p.m.optimise(DEAD);
        let st = p.m.perceptual(UNGUARD, DEAD);
        assert_eq!(st.unguarded, 0);
    }

    #[test]
    fn vertex_outputs_are_tolerant_only_where_listed_and_their_index_stays_exact() {
        let mut p = ps();
        let (x, y) = (p.read("x"), p.read("y"));
        let idx_f = p.read("lane");
        let idx = p.m.cast(p.b, Cast::FpToUi, idx_f, p.i32t);
        let v = p.m.bin(p.b, Bin::Mul, x, y);
        let w = p.m.bin(p.b, Bin::Add, x, y);
        let void = p.m.void();
        let i8t = p.m.int(8);
        let ft = p.m.func_ty(void, vec![p.i32t, p.i32t, p.i32t, i8t, p.f32t, p.i32t]);
        let f = p.m.function("dx.op.storeVertexOutput.f32", ft, Some(Attr::NoUnwind), false);
        let (k, s0, s1, r, c) = (p.m.i32(171), p.m.i32(0), p.m.i32(1), p.m.i32(0), p.m.i8(0));
        p.m.call(p.b, f, vec![k, s0, r, c, v, idx]);
        p.m.call(p.b, f, vec![k, s1, r, c, w, idx]);
        assert!(!p.exact(v), "listed vertex output");
        assert!(p.exact(w), "unlisted vertex output");
        assert!(p.exact(idx_f), "the vertex index of a tolerant store");
    }

    #[test]
    fn pixel_input_columns_split_colour_reads_from_discard_reads() {
        let mut p = ps();
        let i8t = p.m.int(8);
        let ft = p.m.func_ty(p.f32t, vec![p.i32t, p.i32t, p.i32t, i8t, p.i32t]);
        let f = p.m.function("dx.op.loadInput.f32", ft, Some(Attr::ReadNone), false);
        let (k, s0, s1, r, c0, c1, u) = (p.m.i32(4), p.m.i32(0), p.m.i32(1), p.m.i32(0), p.m.i8(0), p.m.i8(1), p.m.undef(p.i32t));
        let col = p.m.call(p.b, f, vec![k, s0, r, c0, u]);
        let uv = p.m.call(p.b, f, vec![k, s1, r, c1, u]);
        let tint = p.m.bin(p.b, Bin::Mul, col, uv);
        p.store(0, tint);
        let half = p.m.f32(0.5f32.to_bits());
        let kill = p.m.cmp(p.b, pred::OLT, uv, half);
        p.discard(kill);
        assert_eq!(p.m.perceptual_input_columns(), vec![(0, 0b01, 0), (1, 0b10, 0b10)]);
    }
}
