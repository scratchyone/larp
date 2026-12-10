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
//!   operand of a call (addresses, indices, coordinates of loads, handles,
//!   descriptor words), every pointer, and what group-shared stores write as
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

use super::super::{Attr, Bin, Cast, Module, Op, Term, TypeDef, V, for_each_operand};
use super::Effect;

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
        let tex_stores = self.perc_texture_stores && bits() & TEX_STORES != 0;
        let n = self.insts.len();
        let effects = self.effects();
        let reached = self.reached();
        let mut exact = vec![false; n];
        let mut sign_blind = vec![false; n];
        let mut work: Vec<u32> = Vec::new();
        let mut lds_values: Vec<V> = Vec::new();
        let mut lds_loads: Vec<u32> = Vec::new();
        let push = |work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v {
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
                        if name.starts_with("storeOutput.") && args.len() >= 5 {
                            let sig = self.int_k(args[1]).map(|(_, k)| k as u32);
                            let col = self.int_k(args[3]).map(|(_, k)| k as u8);
                            let tolerant = match (sig, col) {
                                (Some(s), Some(c)) => self
                                    .perc_outputs
                                    .iter()
                                    .any(|&(ts, mask)| ts == s && mask & (1 << c) != 0),
                                _ => false,
                            } && self.is_floaty(self.type_of(args[4]));
                            if tolerant {
                                sign_blind[id as usize] = true;
                            } else {
                                args.iter().for_each(|&a| push(&mut work, a));
                            }
                        } else if name.starts_with("textureStore.") && args.len() == 10 {
                            let tolerant_vals = tex_stores
                                && self.is_floaty(self.type_of(args[5]));
                            for (k, &a) in args.iter().enumerate() {
                                if !(tolerant_vals && (5..9).contains(&k)) {
                                    push(&mut work, a);
                                }
                            }
                            sign_blind[id as usize] = tolerant_vals;
                        } else if effects[*f as usize] == Effect::Writes {
                            args.iter().for_each(|&a| push(&mut work, a));
                            push(&mut work, V::Inst(id));
                        } else {
                            // Addresses, indices, handles and integer data of
                            // a read or a pure call stay exact; float operands
                            // follow the call's own class.
                            for &a in args {
                                if !self.is_floaty(self.type_of(a)) {
                                    push(&mut work, a);
                                }
                            }
                        }
                    }
                    Op::Store(p, v) => {
                        push(&mut work, *p);
                        lds_values.push(*v);
                    }
                    Op::Load(p) => {
                        push(&mut work, *p);
                        lds_loads.push(id);
                    }
                    Op::Gep(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                        for_each_operand(&self.insts[id as usize].op, |a| push(&mut work, a));
                        push(&mut work, V::Inst(id));
                    }
                    _ => {}
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                push(&mut work, c);
            }
        }
        let mut lds_done = false;
        loop {
            while let Some(i) = work.pop() {
                if std::mem::replace(&mut exact[i as usize], true) {
                    continue;
                }
                for_each_operand(&self.insts[i as usize].op, |a| push(&mut work, a));
            }
            if lds_done || !lds_loads.iter().any(|&l| exact[l as usize]) {
                break;
            }
            lds_done = true;
            lds_values.iter().for_each(|&v| push(&mut work, v));
        }
        (exact, sign_blind)
    }

    /// The guard a legacy multiply leaves, `select(c, +0.0, fmul)`.
    fn is_legacy_guard(&self, i: u32) -> bool {
        let Op::Select(_, t, f) = self.insts[i as usize].op else { return false };
        self.float_bits_k(t) == Some(0)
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
            if self.is_legacy_guard(i) {
                st.guards += 1;
                st.tolerant_guards += u32::from(tolerant[i as usize]);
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
