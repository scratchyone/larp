//! DIR → the body of `main` in the reference's DXIL module (T3, DESIGN.md 3.4).
//!
//! The emitter writes only code: it runs inside larp-shader's translation of the same
//! container (through `emit::decomp_bridge`), so the module's types, declarations,
//! metadata, signatures, PSV and every `HostShader` field are the reference's own and the
//! container around the body is built by the same code that built the reference.
//!
//! Every DIR value becomes one DXIL value per element (scalarisation for DXIL). Variables
//! ([`Op::VarGet`] / [`Op::VarSet`]) become SSA again: phis at `If` joins, loop headers and
//! loop exits, built while walking the region tree (no dominance frontiers needed).
//!
//! Each DIR op is emitted by a named lowering rule ([`Rule`]); the emitter records which
//! rules a shader used so T4 can check that each one is proven. Ops whose meaning is
//! tied to the machine model (memory, descriptors, inputs and exports, DPP/permutes) go
//! through [`Env`]: the resolver that knows the reference's resource and signature layout.
//! An op neither the emitter nor the environment can express is an [`EmitError`], and the
//! shader falls back whole to the reference bytes.

use std::collections::{BTreeMap, BTreeSet};

use larp_shader::emit::decomp_bridge::{BlockDef, Bridge, ConstDef, InstDef, OpDef, TermDef, TyDef, Val};

use crate::ir::{Cc, Function, Inst, Op, Region, Round, Scalar, SysVal, Ty, V, Var};

/// Why a shader could not be emitted (it falls back to the reference).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmitError {
    /// An [`Op::Machine`] instruction: larp-shader's per-instruction lowering is a method
    /// of its stateful `Lower` (register file, EXEC, page tables), not callable on one
    /// instruction in isolation, so the whole shader falls back.
    Machine(String),
    /// An op this emitter has no exact lowering for yet.
    Unsupported(String),
    /// The environment could not resolve a resource, input or export.
    Env(String),
    /// The DIR is malformed (a value used before it is defined, wrong arity, ...).
    Malformed(String),
}

impl EmitError {
    /// The same reason, naming what read the unresolved value.
    pub fn read_by(&self, reader: &str) -> EmitError {
        match self {
            EmitError::Env(s) => EmitError::Env(format!("{s} [read by {reader}]")),
            EmitError::Unsupported(s) => EmitError::Unsupported(format!("{s} [read by {reader}]")),
            other => other.clone(),
        }
    }
}

impl std::fmt::Display for EmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EmitError::Machine(s) => write!(f, "machine op: {s}"),
            EmitError::Unsupported(s) => write!(f, "unsupported: {s}"),
            EmitError::Env(s) => write!(f, "environment: {s}"),
            EmitError::Malformed(s) => write!(f, "malformed DIR: {s}"),
        }
    }
}

pub type Result<T> = std::result::Result<T, EmitError>;

/// Named lowering rules. Each maps one DIR op to a fixed DXIL form; the list a shader
/// used is part of what T4 checks (each must be in the proven set).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rule {
    /// IEEE add/sub/mul as LLVM `fadd`/`fsub`/`fmul`.
    FArith,
    /// `FMad` (unfused) as `fmul` then `fadd`: two roundings, as the ISA's.
    FMadUnfused,
    /// `FNeg` as `fsub -0.0, x` (sign flip, exact for NaN payloads under LLVM 3.7 rules).
    FNegSub,
    /// `FAbs` as `dx.op.unary(FAbs)`.
    FAbsOp,
    /// `Clamp` as `dx.op.unary(Saturate)` (NaN → 0 in both).
    ClampSaturate,
    /// `FMin`/`FMax` as `dx.op.binary(FMin/FMax)`.
    FMinMaxOp,
    /// f32 `FMin`/`FMax` as the reference's `max_min` (DXIL min/max plus the ±0 order).
    FMinMaxReference,
    /// f32 `FMed3` as the reference's `med3` (median, the least where any is NaN).
    FMed3Reference,
    /// `FMed3` as max(min(a, b), min(max(a, b), c)).
    FMed3MinMax,
    /// Float compares as `fcmp` with the same predicate.
    FCmp,
    /// `FRound` as `Round_ne/ni/pi/z`.
    FRoundOp,
    /// f32 ↔ f16 / f64 conversions, round to nearest (`fptrunc` / `fpext`).
    FCvtNearest,
    /// Float → int as the reference lowers it: D3D `fpto[su]i` (saturating, NaN → 0).
    FToISaturating,
    /// Int → float, `[su]itofp`.
    IToF,
    /// `MulLegacy` as select(a == 0 || b == 0, +0, a * b); `MadLegacy` adds c after.
    MulLegacyGuard,
    /// Uninterpreted float functions (`Rcp` as 1/x, `Rsq`, `Sqrt`, `Exp2`, `Log2`, `Sin`,
    /// `Cos` scaled by 2π, `Frac`): same function, same argument, as the reference must.
    FloatUf,
    /// Integer add/sub/mul/bit ops as LLVM binary ops.
    IArith,
    /// Carry/borrow as unsigned compares on the wrapped result.
    Carry,
    /// High 32 bits of a 32×32 product through a 64-bit multiply.
    MulHi64,
    /// Shifts with the amount masked to the width (ISA semantics), constant amounts folded.
    ShiftMasked,
    /// `IMin/IMax` as `dx.op.binary(IMin/IMax/UMin/UMax)`; `IMed3` as min/max.
    IMinMaxOp,
    /// `IAbs`/`INeg` as select/sub.
    IAbsNeg,
    /// Integer compares as `icmp`.
    ICmp,
    /// `Bfe` as `dx.op.tertiary(Ubfe/Ibfe)`.
    BfeOp,
    /// `Bfi`/`Bfm` as bit ops.
    BitInsertMask,
    /// `BitCount`, `BitRev`, `FirstBit` as `dx.op.unaryBits` / `unary`.
    BitsOp,
    /// `Select`, casts, vector plumbing (no code beyond LLVM casts).
    Plumbing,
    /// Variables as phis.
    VarSsa,
    /// Wave ops as `dx.op.wave*` (`ReadFirstLane`, `ReadLane`, `Ballot`, any/all, lane
    /// index, active count).
    WaveOp,
    /// Pixel derivatives as `dx.op.unary(DerivCoarseX/Y, DerivFineX/Y)`.
    DerivOp,
    /// `Barrier` as `dx.op.barrier` with the reference's group-sync mode.
    BarrierOp,
    /// `Kill` / `Region::Discard` as `dx.op.discard(true)`.
    DiscardOp,
    /// f32 `Fma` as `dx.op.tertiary(FMad)`, exactly as the reference lowers `v_fma_f32`.
    FmaAsReference,
    /// `QuadAny` as the OR of the lane bit read across X, Y and the diagonal of the quad.
    QuadOp,
    /// Resolved by the [`Env`] (memory, descriptors, inputs, exports, system values).
    EnvOp,
    /// A value in the cross-pipeline invariant slice (DESIGN.md 4.1: position, clip/cull,
    /// depth): the reference's own lowering, verbatim.
    InvariantVerbatim,
    /// A value whose operands the emitter could not resolve (no machine value for them),
    /// taken whole as the reference's DXIL for the machine value the lift tied to it.
    SpliceByValue,
    /// A loop's iteration limit as the reference's (`LOOP_LIMIT`): counter, compare,
    /// leave (a pixel discards).
    LoopLimit,
}

/// Resolves the machine-model ops (memory, descriptors, inputs, exports, system values)
/// against the reference's resource and signature layout. The default refuses all of
/// them, so a shader that uses one falls back until a resolver covers it.
pub trait Env {
    /// Emit `inst` (whose args are already emitted, `args[i]` the elements of arg i) and
    /// return the elements of its result (empty for void).
    fn emit(&mut self, e: &mut Emitter<'_, '_>, inst: &Inst, args: &[Vec<Val>]) -> Result<Vec<Val>>;
    /// Forgets what an abandoned emission attempt copied.
    fn reset(&mut self) {}
    /// Whether the environment puts each export under the reference's own gate (a mesh
    /// program's vertex/primitive stores): an `If` around exports alone is then not emitted.
    fn gates_exports(&self) -> bool {
        false
    }
    /// Whether the emitter may make values of scalar `s` (a 16- or 64-bit type the
    /// reference's code has none of would add a feature flag): yes by default.
    fn type_ok(&self, _s: Scalar) -> bool {
        true
    }
    /// Code the body starts with (the reference's prologue effects); none by default.
    fn prologue(&mut self, _: &mut Emitter<'_, '_>) -> Result<()> {
        Ok(())
    }
    /// The iteration limit the reference puts on the loop whose body comes from machine
    /// blocks `blocks`, and whether a lane it stops discards; `None`: no limit.
    fn loop_limit(&mut self, _blocks: &BTreeSet<u32>) -> Result<Option<(u32, bool)>> {
        Ok(None)
    }
}

/// The environment that resolves nothing.
pub struct NoEnv;

impl Env for NoEnv {
    fn emit(&mut self, _: &mut Emitter<'_, '_>, inst: &Inst, _: &[Vec<Val>]) -> Result<Vec<Val>> {
        Err(EmitError::Env(crate::splice::op_name(&inst.op)))
    }
}

/// What one emission produced, for the census and for T4.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmitStats {
    /// DXIL instructions written (phis and terminators included).
    pub insts: usize,
    pub blocks: usize,
    pub rules: BTreeSet<Rule>,
    /// Instructions emitted bare because T2's facts discharged them (`facts_native`).
    pub discharged: usize,
    /// ISA-semantic ops emitted in the emitter's own form because the environment had
    /// no reference lowering for them (T4: these need the rule proofs).
    pub native_isa_semantic: usize,
    /// Which ops those were (op name → count), for the probe.
    pub native_isa_ops: BTreeMap<String, usize>,
    /// Whether the code uses wave or quad ops (the container's feature flags must then
    /// declare them; see [`emit`]).
    pub wave_ops: bool,
    /// Variables left unresolved (set from values only the reference's effects read).
    pub unresolved_vars: usize,
}

struct LoopCtx {
    header: usize,
    exit: usize,
    /// Var → (element → header phi inst id).
    header_phis: BTreeMap<u32, Vec<u32>>,
    continues: Vec<(usize, Defs)>,
    breaks: Vec<(usize, Defs)>,
    /// The reference's iteration limit on this loop: (counter phi, limit).
    counter: Option<(u32, u32)>,
}

type Defs = BTreeMap<u32, Vec<Val>>;

/// The emitter state: the new body of `main` as bridge definitions.
pub struct Emitter<'b, 'm> {
    pub br: &'b mut Bridge<'m>,
    insts: Vec<InstDef>,
    blocks: Vec<BlockDef>,
    /// Current block, `None` after a terminator (the rest of the region list is dead).
    cur: Option<usize>,
    vals: Vec<Option<Vec<Val>>>,
    defs: Defs,
    loops: Vec<LoopCtx>,
    func: *const Function,
    pub stats: EmitStats,
    tys: BTreeMap<TyDefKey, u32>,
    /// DIR values the environment could not give, with why.
    poisoned: BTreeMap<u32, EmitError>,
    /// The block a lane stopped by a loop's iteration limit leaves through.
    abort: Option<usize>,
    /// The program has a kill (its branch conditions are in the invariant slice).
    has_kill: bool,
    /// Variables set from unresolved values: their reads are unresolved too.
    poison_vars: BTreeMap<u32, EmitError>,
    /// A variable this attempt found set from an unresolved value.
    want_poison: Option<(u32, EmitError)>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct TyDefKey(String);

impl<'b, 'm> Emitter<'b, 'm> {
    // ---- types and constants ----

    pub fn ty(&mut self, t: &TyDef) -> u32 {
        let key = TyDefKey(format!("{t:?}"));
        if let Some(&id) = self.tys.get(&key) {
            return id;
        }
        let id = self.br.intern_type(t);
        self.tys.insert(key, id);
        id
    }

    pub fn scalar_ty(&mut self, s: Scalar) -> u32 {
        let t = match s {
            Scalar::I1 => TyDef::Int(1),
            Scalar::I16 => TyDef::Int(16),
            Scalar::I32 => TyDef::Int(32),
            Scalar::I64 => TyDef::Int(64),
            Scalar::F16 => TyDef::Half,
            Scalar::F32 => TyDef::Float,
            Scalar::F64 => TyDef::Double,
        };
        self.ty(&t)
    }

    pub fn int_ty(&mut self, bits: u32) -> u32 {
        self.ty(&TyDef::Int(bits))
    }

    pub fn void_ty(&mut self) -> u32 {
        self.ty(&TyDef::Void)
    }

    /// A named struct type (`dx.types.*`); the reference module declares most of them.
    pub fn struct_ty(&mut self, name: &str, fields: Vec<u32>) -> u32 {
        self.ty(&TyDef::Struct(Some(name.to_owned()), fields))
    }

    /// A constant of scalar `s` from raw bits (sign-extended for integers, as the module
    /// stores them).
    pub fn konst(&mut self, s: Scalar, bits: u64) -> Val {
        let ty = self.scalar_ty(s);
        let c = match s {
            Scalar::I1 => ConstDef::Int(if bits & 1 != 0 { -1 } else { 0 }),
            Scalar::I16 => ConstDef::Int(i64::from(bits as u16 as i16)),
            Scalar::I32 => ConstDef::Int(i64::from(bits as u32 as i32)),
            Scalar::I64 => ConstDef::Int(bits as i64),
            Scalar::F16 => ConstDef::Half(bits as u16),
            Scalar::F32 => ConstDef::Float(bits as u32),
            Scalar::F64 => return self.undef_of(ty), // f64 constants: not in the bridge's ConstDef
        };
        Val::Const(self.br.intern_const(ty, &c))
    }

    pub fn i32k(&mut self, v: u32) -> Val {
        self.konst(Scalar::I32, u64::from(v))
    }

    pub fn i8k(&mut self, v: u8) -> Val {
        let ty = self.int_ty(8);
        Val::Const(self.br.intern_const(ty, &ConstDef::Int(i64::from(v as i8))))
    }

    pub fn f32k(&mut self, v: f32) -> Val {
        self.konst(Scalar::F32, u64::from(v.to_bits()))
    }

    pub fn undef_of(&mut self, ty: u32) -> Val {
        Val::Const(self.br.intern_const(ty, &ConstDef::Undef))
    }

    /// Ends the current block with the back edge to the innermost loop's `header`,
    /// counting the iteration where the reference limits the loop.
    fn back_edge(&mut self, header: usize) -> Result<()> {
        let counter = self.loops.last().and_then(|c| c.counter);
        let Some((phi, limit)) = counter else {
            self.terminate(TermDef::Br(header));
            return Ok(());
        };
        let b = self.block()?;
        let one = self.i32k(1);
        let next = self.bin(0, Val::Inst(phi), one)?;
        let lim = self.i32k(limit);
        let ok = self.cmp(36, next, lim)?;
        if let OpDef::Phi(inc) = &mut self.insts[phi as usize].op {
            inc.push((next, b));
        }
        let abort = self.abort.ok_or_else(|| EmitError::Malformed("no abort block".into()))?;
        self.terminate(TermDef::CondBr(ok, header, abort));
        Ok(())
    }

    // ---- instructions ----

    fn block(&mut self) -> Result<usize> {
        self.cur.ok_or_else(|| EmitError::Malformed("code after a terminator".into()))
    }

    pub fn push(&mut self, ty: u32, op: OpDef) -> Result<Val> {
        let b = self.block()?;
        self.insts.push(InstDef { ty, op });
        let id = self.insts.len() as u32 - 1;
        self.blocks[b].body.push(id);
        Ok(Val::Inst(id))
    }

    /// Pushes into the entry block (for values that must dominate the whole body; their
    /// operands must be constants or entry-block values themselves).
    pub fn push_entry(&mut self, ty: u32, op: OpDef) -> Val {
        self.insts.push(InstDef { ty, op });
        let id = self.insts.len() as u32 - 1;
        self.blocks[0].body.push(id);
        Val::Inst(id)
    }

    fn new_block(&mut self) -> usize {
        self.blocks.push(BlockDef::default());
        self.blocks.len() - 1
    }

    /// Opens code only the lanes where `c` holds run (for an environment that reproduces
    /// the reference's own gate around an effect): returns the join block for [`Self::rejoin`].
    pub fn gate(&mut self, c: Val) -> Result<usize> {
        self.block()?;
        let (then, join) = (self.new_block(), self.new_block());
        self.terminate(TermDef::CondBr(c, then, join));
        self.cur = Some(then);
        Ok(join)
    }

    /// Closes a [`Self::gate`].
    pub fn rejoin(&mut self, join: usize) {
        self.terminate(TermDef::Br(join));
        self.cur = Some(join);
    }

    fn terminate(&mut self, t: TermDef) {
        if let Some(b) = self.cur.take() {
            self.blocks[b].term = Some(t);
        }
    }

    fn phi(&mut self, block: usize, ty: u32, incoming: Vec<(Val, usize)>) -> u32 {
        self.insts.push(InstDef { ty, op: OpDef::Phi(incoming) });
        let id = self.insts.len() as u32 - 1;
        self.blocks[block].phis.push(id);
        id
    }

    pub fn type_of_val(&mut self, v: Val) -> u32 {
        match v {
            Val::Inst(i) => self.insts[i as usize].ty,
            Val::Const(c) => self.br.const_type(c),
            Val::Global(g) => self.br.global_ptr_type(g),
            Val::Func(f) => self.br.func_type(f),
        }
    }

    pub fn bin(&mut self, code: u8, a: Val, b: Val) -> Result<Val> {
        let ty = self.type_of_val(a);
        self.push(ty, OpDef::Bin(code, a, b))
    }

    pub fn cmp(&mut self, pred: u8, a: Val, b: Val) -> Result<Val> {
        let ty = self.int_ty(1);
        self.push(ty, OpDef::Cmp(pred, a, b))
    }

    /// The negation of an i1: `x` for `x ^ true`, a constant folded, else `x ^ true`.
    /// (Compares are not inverted here: the clean-up's patterns read the original
    /// predicates, and an inverted copy of a compare with other uses costs one more.)
    pub fn not1(&mut self, v: Val) -> Result<Val> {
        if let Val::Inst(i) = v {
            let op = self.insts[i as usize].op.clone();
            match op {
                OpDef::Bin(12, x, y) if self.br.const_int(y).is_some_and(|k| k & 1 == 1) && self.type_of_val(x) == self.type_of_val(v) => {
                    return Ok(x);
                }
                _ => {}
            }
        }
        if let Some(k) = self.br.const_int(v) {
            return Ok(self.konst(Scalar::I1, u64::from(k & 1 == 0)));
        }
        let m = self.konst(Scalar::I1, 1);
        self.bin(12, v, m)
    }

    pub fn select(&mut self, c: Val, a: Val, b: Val) -> Result<Val> {
        let ty = self.type_of_val(a);
        self.push(ty, OpDef::Select(c, a, b))
    }

    pub fn cast(&mut self, code: u8, v: Val, to: u32) -> Result<Val> {
        self.push(to, OpDef::Cast(code, v))
    }

    pub fn extract(&mut self, agg: Val, k: u32, ty: u32) -> Result<Val> {
        self.push(ty, OpDef::Extract(agg, k))
    }

    /// `dx.op.<name>(opcode, args...)` returning `ret`, declared if new. `attr` as the
    /// bridge numbers them: 1 readnone, 2 nounwind, 3 readonly, 4 noduplicate.
    pub fn dx_op(&mut self, name: &str, attr: u8, ret: u32, opcode: u32, args: &[Val]) -> Result<Val> {
        let i32t = self.int_ty(32);
        let mut params = vec![i32t];
        params.extend(args.iter().map(|&a| self.type_of_val(a)));
        let fty = self.ty(&TyDef::Func(ret, params));
        let _ = self.ty(&TyDef::Ptr(fty, 0));
        let f = self.br.intern_func(&format!("dx.op.{name}"), fty, Some(attr));
        let mut all = vec![self.i32k(opcode)];
        all.extend_from_slice(args);
        self.push(ret, OpDef::Call(f, all))
    }

    fn overload(s: Scalar) -> &'static str {
        match s {
            Scalar::I1 => "i1",
            Scalar::I16 => "i16",
            Scalar::I32 => "i32",
            Scalar::I64 => "i64",
            Scalar::F16 => "f16",
            Scalar::F32 => "f32",
            Scalar::F64 => "f64",
        }
    }

    fn unary_op(&mut self, class: &str, s: Scalar, opcode: u32, a: Val) -> Result<Val> {
        let t = self.scalar_ty(s);
        self.dx_op(&format!("{class}.{}", Self::overload(s)), 1, t, opcode, &[a])
    }

    fn binary_op(&mut self, s: Scalar, opcode: u32, a: Val, b: Val) -> Result<Val> {
        let t = self.scalar_ty(s);
        self.dx_op(&format!("binary.{}", Self::overload(s)), 1, t, opcode, &[a, b])
    }

    /// The elements already emitted for DIR value `v`.
    pub fn emitted(&self, v: V) -> Option<&Vec<Val>> {
        if self.poisoned.contains_key(&v.0) {
            return None;
        }
        self.vals.get(v.0 as usize).and_then(|x| x.as_ref())
    }

    fn val(&self, v: V) -> Result<&Vec<Val>> {
        self.vals
            .get(v.0 as usize)
            .and_then(|x| x.as_ref())
            .ok_or_else(|| EmitError::Malformed(format!("{v} used before its definition")))
    }

    fn func(&self) -> &Function {
        // SAFETY: `func` outlives the emitter (set by `emit` from a shared borrow held for
        // the whole call) and is never mutated through the emitter.
        unsafe { &*self.func }
    }

    fn rule(&mut self, r: Rule) {
        self.stats.rules.insert(r);
    }

    // ---- variables ----

    fn var_elems(&mut self, var: Var) -> (Scalar, usize) {
        let t = self.func().vars[var.0 as usize].ty;
        (t.scalar, usize::from(t.lanes.max(1)))
    }

    fn read_var(&mut self, var: Var) -> Vec<Val> {
        if let Some(d) = self.defs.get(&var.0) {
            return d.clone();
        }
        let (s, n) = self.var_elems(var);
        let t = self.scalar_ty(s);
        let u = self.undef_of(t);
        vec![u; n]
    }

    /// Phis at `block` for every variable whose definitions differ between `edges`.
    fn merge(&mut self, block: usize, edges: &[(usize, Defs)]) -> Defs {
        let mut out = Defs::new();
        if edges.is_empty() {
            return out;
        }
        if edges.len() == 1 {
            return edges[0].1.clone();
        }
        let keys: BTreeSet<u32> = edges.iter().flat_map(|(_, d)| d.keys().copied()).collect();
        for k in keys {
            let (s, n) = self.var_elems(Var(k));
            let t = self.scalar_ty(s);
            let u = self.undef_of(t);
            let per: Vec<Vec<Val>> = edges.iter().map(|(_, d)| d.get(&k).cloned().unwrap_or_else(|| vec![u; n])).collect();
            let mut merged = Vec::with_capacity(n);
            for e in 0..n {
                let first = per[0][e];
                if per.iter().all(|p| p[e] == first) {
                    merged.push(first);
                } else {
                    let inc = edges.iter().zip(&per).map(|((b, _), p)| (p[e], *b)).collect();
                    let id = self.phi(block, t, inc);
                    merged.push(Val::Inst(id));
                }
            }
            out.insert(k, merged);
        }
        out
    }

    // ---- regions ----

    fn regions(&mut self, rs: &[Region], env: &mut dyn Env) -> Result<()> {
        for r in rs {
            if self.cur.is_none() {
                break;
            }
            self.region(r, env)?;
        }
        Ok(())
    }

    fn region(&mut self, r: &Region, env: &mut dyn Env) -> Result<()> {
        match r {
            Region::Block(is) => {
                for i in is {
                    self.inst(i, env)?;
                }
            }
            Region::If { then, els, .. }
                if els.is_empty()
                    && env.gates_exports()
                    && !then.is_empty()
                    && then.iter().all(|r| matches!(r, Region::Block(is) if is.iter().all(|i| matches!(i.op, Op::Export { .. })))) =>
            {
                // The reference's gate (copied with the exports) holds this condition.
                self.regions(then, env)?;
            }
            Region::If { cond, then, els } => {
                if let Some(why) = self.poisoned.get(&cond.0) {
                    return Err(why.read_by("a branch"));
                }
                let c = *self.val(*cond)?.first().ok_or_else(|| EmitError::Malformed("empty cond".into()))?;
                let (tb, eb, join) = (self.new_block(), self.new_block(), self.new_block());
                // a branch on `x ^ true` is the branch on `x` with its targets swapped
                // (not where branch conditions are in the invariant slice: a program with a
                // kill, whose conditions T4 compares instruction for instruction)
                let negated = if self.has_kill { None } else { match c {
                    Val::Inst(i) => match self.insts[i as usize].op.clone() {
                        OpDef::Bin(12, x, k) if self.br.const_int(k).is_some_and(|k| k & 1 == 1) && self.type_of_val(x) == self.int_ty(1) => Some(x),
                        _ => None,
                    },
                    _ => None,
                } };
                self.terminate(match negated {
                    Some(x) => TermDef::CondBr(x, eb, tb),
                    None => TermDef::CondBr(c, tb, eb),
                });
                let entry_defs = self.defs.clone();
                let mut edges = Vec::new();
                for (b, body) in [(tb, then), (eb, els)] {
                    self.cur = Some(b);
                    self.defs = entry_defs.clone();
                    self.regions(body, env)?;
                    if let Some(end) = self.cur {
                        edges.push((end, std::mem::take(&mut self.defs)));
                        self.terminate(TermDef::Br(join));
                    }
                }
                if edges.is_empty() {
                    self.cur = None;
                    self.defs = entry_defs;
                } else {
                    self.cur = Some(join);
                    self.defs = self.merge(join, &edges);
                }
            }
            Region::Loop(body) => {
                self.rule(Rule::VarSsa);
                let pre = self.block()?;
                let (header, exit) = (self.new_block(), self.new_block());
                self.terminate(TermDef::Br(header));
                let mut set = BTreeSet::new();
                vars_set(body, &mut set);
                let mut header_phis = BTreeMap::new();
                for &k in &set {
                    let cur = self.read_var(Var(k));
                    let (s, _) = self.var_elems(Var(k));
                    let t = self.scalar_ty(s);
                    let ids: Vec<u32> = cur.iter().map(|&v| self.phi(header, t, vec![(v, pre)])).collect();
                    self.defs.insert(k, ids.iter().map(|&i| Val::Inst(i)).collect());
                    header_phis.insert(k, ids);
                }
                // The reference's iteration limit (LOOP_LIMIT): a counter phi, checked on
                // every back edge, past it the lane leaves (a pixel discards).
                let mut blocks = BTreeSet::new();
                origin_blocks(body, &mut blocks);
                let counter = match env.loop_limit(&blocks)? {
                    Some((limit, discards)) => {
                        self.rule(Rule::LoopLimit);
                        let t32 = self.int_ty(32);
                        let zero = self.i32k(0);
                        if self.abort.is_none() {
                            let a = self.new_block();
                            let back = self.cur.replace(a);
                            if discards {
                                let t = self.konst(Scalar::I1, 1);
                                let void = self.void_ty();
                                self.dx_op("discard", 2, void, 82, &[t])?;
                            }
                            self.terminate(TermDef::Ret);
                            self.cur = back;
                            self.abort = Some(a);
                        }
                        Some((self.phi(header, t32, vec![(zero, pre)]), limit))
                    }
                    None => None,
                };
                self.loops.push(LoopCtx { header, exit, header_phis, continues: Vec::new(), breaks: Vec::new(), counter });
                self.cur = Some(header);
                self.regions(body, env)?;
                if let Some(end) = self.cur {
                    let d = self.defs.clone();
                    self.loops.last_mut().unwrap().continues.push((end, d));
                    self.back_edge(header)?;
                }
                let ctx = self.loops.pop().unwrap();
                for (k, ids) in &ctx.header_phis {
                    for (e, &id) in ids.iter().enumerate() {
                        let mut inc = match &self.insts[id as usize].op {
                            OpDef::Phi(x) => x.clone(),
                            _ => unreachable!(),
                        };
                        for (b, d) in &ctx.continues {
                            let v = d.get(k).map(|x| x[e]).unwrap_or(Val::Inst(id));
                            inc.push((v, *b));
                        }
                        self.insts[id as usize].op = OpDef::Phi(inc);
                    }
                }
                if ctx.breaks.is_empty() {
                    self.cur = None;
                } else {
                    self.cur = Some(exit);
                    self.defs = self.merge(exit, &ctx.breaks);
                }
            }
            Region::Break | Region::Continue => {
                let b = self.block()?;
                let d = self.defs.clone();
                let ctx = self.loops.last_mut().ok_or_else(|| EmitError::Malformed("break outside a loop".into()))?;
                let target = if matches!(r, Region::Break) {
                    ctx.breaks.push((b, d));
                    ctx.exit
                } else {
                    ctx.continues.push((b, d));
                    let h = ctx.header;
                    return self.back_edge(h);
                };
                self.terminate(TermDef::Br(target));
            }
            Region::Return => self.terminate(TermDef::Ret),
            Region::Discard => {
                self.rule(Rule::DiscardOp);
                // DXIL's discard does not end the lane: it goes on as a helper (its
                // derivatives still serve its quad, its writes are dropped), as the
                // reference's does; so the code goes on too.
                let t = self.konst(Scalar::I1, 1);
                let void = self.void_ty();
                self.dx_op("discard", 2, void, 82, &[t])?;
            }
        }
        Ok(())
    }

    // ---- instructions ----

    fn inst(&mut self, i: &Inst, env: &mut dyn Env) -> Result<()> {
        if let (Op::VarGet(var), Some(d)) = (&i.op, i.dst)
            && let Some(why) = self.poison_vars.get(&var.0).cloned()
        {
            self.poisoned.insert(d.0, why);
            let t = self.scalar_ty(i.ty.scalar);
            let u = self.undef_of(t);
            let slot = d.0 as usize;
            if self.vals.len() <= slot {
                self.vals.resize(slot + 1, None);
            }
            self.vals[slot] = Some(vec![u; usize::from(i.ty.lanes.max(1))]);
            return Ok(());
        }
        if let Op::VarSet(var) = i.op
            && let Some(why) = i.args.iter().find_map(|a| self.poisoned.get(&a.0)).cloned()
        {
            if self.poison_vars.contains_key(&var.0) {
                return Ok(());
            }
            self.want_poison = Some((var.0, why.clone()));
            return Err(why.read_by("VarSet"));
        }
        let to_env = goes_to_env(&i.op);
        let mut args = Vec::with_capacity(i.args.len());
        for &a in &i.args {
            if !to_env && let Some(why) = self.poisoned.get(&a.0).cloned() {
                // A pure value of unresolved values is unresolved too; anything else that
                // reads one falls back.
                let pure = !i.op.has_effect() && !matches!(i.op, Op::VarSet(_));
                return match i.dst {
                    Some(d) if pure => {
                        // The lift tied a machine value to this result: the reference's
                        // DXIL for it stands in for the whole unresolved chain (an f16
                        // interpolation's dword, the last step of a med3).
                        if let Ok(out) = env.emit(self, i, &[])
                            && out.len() == usize::from(i.ty.lanes.max(1))
                        {
                            self.rule(Rule::SpliceByValue);
                            let slot = d.0 as usize;
                            if self.vals.len() <= slot {
                                self.vals.resize(slot + 1, None);
                            }
                            self.vals[slot] = Some(out);
                            return Ok(());
                        }
                        self.poisoned.insert(d.0, why);
                        let t = self.scalar_ty(i.ty.scalar);
                        let u = self.undef_of(t);
                        let slot = d.0 as usize;
                        if self.vals.len() <= slot {
                            self.vals.resize(slot + 1, None);
                        }
                        self.vals[slot] = Some(vec![u; usize::from(i.ty.lanes.max(1))]);
                        Ok(())
                    }
                    _ => Err(why.read_by(&crate::splice::op_name(&i.op))),
                };
            }
            args.push(self.val(a)?.clone());
        }
        let out = match self.op(i, &args, env) {
            Ok(out) => out,
            // A value the environment cannot give stays unresolved until something other
            // than the environment reads it (the environment's splices read the reference's
            // operands, not these): a descriptor dword the reference turned into a handle.
            Err(why)
                if !i.op.has_effect()
                    && i.dst.is_some()
                    && (to_env || reference_first(&i.op) || matches!(why, EmitError::Unsupported(_))) =>
            {
                let d = i.dst.unwrap();
                self.poisoned.insert(d.0, why);
                let t = self.scalar_ty(i.ty.scalar);
                vec![self.undef_of(t); usize::from(i.ty.lanes.max(1))]
            }
            Err(e) => return Err(e),
        };
        if let Some(d) = i.dst {
            let want = usize::from(i.ty.lanes.max(1));
            if out.len() != want {
                return Err(EmitError::Malformed(format!("{d}: {} elements for {}", out.len(), i.ty)));
            }
            let slot = d.0 as usize;
            if self.vals.len() <= slot {
                self.vals.resize(slot + 1, None);
            }
            self.vals[slot] = Some(out);
        }
        Ok(())
    }

    fn arg_scalar(&self, i: &Inst, k: usize) -> Scalar {
        self.func().ty(i.args[k]).scalar
    }

    fn op(&mut self, i: &Inst, a: &[Vec<Val>], env: &mut dyn Env) -> Result<Vec<Val>> {
        // ISA-semantic ops: the reference's own lowering first (exactly what lower.rs
        // does), the emitter's form only where the environment has none. T2 rewrites
        // the ones its facts discharge into plain ops (`FMul`, `FMax { ieee: true }`, ...).
        // T2's discharged forms (`Function::facts_native`: min/max whose zero fixup or
        // med3 whose NaN path its facts proved dead) are emitted bare.
        // DESIGN.md 4.1: a value in the invariant slice is the reference's instructions,
        // whatever the op, where the lift tied a machine value to it (the finished slice is
        // compared instruction for instruction in `candidate`).
        let frozen = i.dst.is_some_and(|d| self.func().invariant.contains(&d))
            && !goes_to_env(&i.op)
            && !matches!(i.op, Op::Const(_) | Op::Undef | Op::VarGet(_) | Op::VarSet(_));
        if frozen {
            match env.emit(self, i, a) {
                Ok(v) => {
                    self.rule(Rule::InvariantVerbatim);
                    return Ok(v);
                }
                // No machine value to take (plumbing, a T1 expansion): the emitter's form,
                // which the finished-slice comparison in `candidate` accepts or refuses.
                Err(_) => {}
            }
        }
        let discharged = i.dst.is_some_and(|d| self.func().facts_native.contains(&d));
        if !frozen && reference_first(&i.op) && !discharged {
            match env.emit(self, i, a) {
                Ok(v) => {
                    self.rule(Rule::EnvOp);
                    return Ok(v);
                }
                // No native form proven equal to the reference's for these: signed zeros
                // (min/max/med3), the reference's choice of function (rcp, rsq, sqrt, exp,
                // log, sin, cos, fract), its barrier mode.
                Err(e) if !native_exact(&i.op) => {
                    return Err(EmitError::Unsupported(format!("{} ({e})", crate::splice::op_name(&i.op)).chars().take(90).collect()));
                }
                Err(_) => {}
            }
            self.stats.native_isa_semantic += 1;
            *self.stats.native_isa_ops.entry(crate::splice::op_name(&i.op)).or_default() += 1;
        }
        let s = i.ty.scalar;
        // A console wave of 64 runs as two host waves of 32: the host's wave ops see half
        // of it (the reference exchanges through group-shared memory and barriers there).
        if self.func().wave64
            && larp_shader::emit::host_uses_wave32()
            && matches!(
                i.op,
                Op::ReadFirstLane
                    | Op::ReadLane
                    | Op::Ballot
                    | Op::WaveAny
                    | Op::WaveAll
                    | Op::WaveMax
                    | Op::ReadFirstWhere
                    | Op::ActiveCount
                    | Op::FirstActiveLane
                    | Op::LaneId
            )
        {
            return Err(EmitError::Unsupported(format!("{} of a wave of 64 on host waves of 32", crate::splice::op_name(&i.op))));
        }
        if i.dst.is_some() && !env.type_ok(s) {
            // The reference keeps this in 32-bit dwords: left unresolved, so the dword the
            // lift tied a machine value to comes whole from the reference.
            return Err(EmitError::Unsupported(format!("a {s:?} value the reference keeps in dwords")));
        }
        let n = usize::from(i.ty.lanes.max(1));
        let need = |k: usize| -> Result<()> {
            if a.len() < k {
                Err(EmitError::Malformed(format!("{:?}: {} args, {k} needed", i.op, a.len())))
            } else {
                Ok(())
            }
        };
        // Elementwise helper: arg k element e (scalars broadcast).
        let el = |k: usize, e: usize| -> Val { if a[k].len() == 1 { a[k][0] } else { a[k][e] } };
        let mut out = Vec::with_capacity(n);
        macro_rules! each {
            ($body:expr) => {{
                for e in 0..n {
                    #[allow(clippy::redundant_closure_call)]
                    let v = ($body)(self, e)?;
                    out.push(v);
                }
            }};
        }
        match &i.op {
            Op::Const(bits) => {
                self.rule(Rule::Plumbing);
                for e in 0..n {
                    let b = bits.get(e).or(bits.first()).copied().unwrap_or(0);
                    out.push(self.konst(s, b));
                }
            }
            Op::Undef => {
                let t = self.scalar_ty(s);
                for _ in 0..n {
                    out.push(self.undef_of(t));
                }
            }
            Op::VarGet(var) => {
                self.rule(Rule::VarSsa);
                out = self.read_var(*var);
            }
            Op::VarSet(var) => {
                need(1)?;
                self.rule(Rule::VarSsa);
                self.defs.insert(var.0, a[0].clone());
            }
            Op::FAdd | Op::FSub | Op::FMul => {
                need(2)?;
                self.rule(Rule::FArith);
                let code = match i.op {
                    Op::FAdd => 0,
                    Op::FSub => 1,
                    _ => 2,
                };
                each!(|me: &mut Self, e| me.bin(code, el(0, e), el(1, e)))
            }
            Op::FMad => {
                need(3)?;
                self.rule(Rule::FMadUnfused);
                each!(|me: &mut Self, e| {
                    let p = me.bin(2, el(0, e), el(1, e))?;
                    me.bin(0, p, el(2, e))
                })
            }
            Op::Fma if s == Scalar::F64 => {
                need(3)?;
                self.rule(Rule::FArith);
                each!(|me: &mut Self, e| {
                    let t = me.scalar_ty(s);
                    me.dx_op("tertiary.f64", 1, t, 47, &[el(0, e), el(1, e), el(2, e)])
                })
            }
            Op::FNeg => {
                need(1)?;
                self.rule(Rule::FNegSub);
                let mz = match s {
                    Scalar::F16 => 0x8000,
                    Scalar::F32 => 0x8000_0000,
                    _ => return Err(EmitError::Unsupported("fneg f64".into())),
                };
                each!(|me: &mut Self, e| {
                    let z = me.konst(s, mz);
                    me.bin(1, z, el(0, e))
                })
            }
            Op::FAbs => {
                self.rule(Rule::FAbsOp);
                each!(|me: &mut Self, e| me.unary_op("unary", s, 6, el(0, e)))
            }
            Op::Clamp => {
                self.rule(Rule::ClampSaturate);
                each!(|me: &mut Self, e| me.unary_op("unary", s, 7, el(0, e)))
            }
            Op::FMin { .. } | Op::FMax { .. } if discharged => {
                need(2)?;
                self.rule(Rule::FMinMaxOp);
                self.stats.discharged += 1;
                let code = if matches!(i.op, Op::FMax { .. }) { 35 } else { 36 };
                each!(|me: &mut Self, e| me.binary_op(s, code, el(0, e), el(1, e)))
            }
            Op::FMin { .. } | Op::FMax { .. } if s == Scalar::F32 => {
                need(2)?;
                self.rule(Rule::FMinMaxReference);
                let max = matches!(i.op, Op::FMax { .. });
                each!(|me: &mut Self, e| me.max_min(max, el(0, e), el(1, e)))
            }
            Op::FMed3 { .. } if discharged => {
                need(3)?;
                self.rule(Rule::FMed3MinMax);
                self.stats.discharged += 1;
                each!(|me: &mut Self, e| {
                    let lo = me.binary_op(s, 36, el(0, e), el(1, e))?;
                    let hi = me.binary_op(s, 35, el(0, e), el(1, e))?;
                    let hc = me.binary_op(s, 36, hi, el(2, e))?;
                    me.binary_op(s, 35, lo, hc)
                })
            }
            Op::FMed3 { .. } if s == Scalar::F32 => {
                need(3)?;
                self.rule(Rule::FMed3Reference);
                each!(|me: &mut Self, e| me.med3(el(0, e), el(1, e), el(2, e)))
            }
            Op::FCmp(cc) => {
                need(2)?;
                self.rule(Rule::FCmp);
                let p = fpred(*cc).ok_or_else(|| EmitError::Unsupported(format!("fcmp {cc:?}")))?;
                let n = usize::from(self.func().ty(i.args[0]).lanes.max(1));
                for e in 0..n {
                    out.push(self.cmp(p, el(0, e), el(1, e))?);
                }
            }
            Op::FCvt { round: Round::Nearest } => {
                self.rule(Rule::FCvtNearest);
                let from = self.arg_scalar(i, 0);
                let code = if from.bits() > s.bits() { 7 } else { 8 };
                let t = self.scalar_ty(s);
                each!(|me: &mut Self, e| me.cast(code, el(0, e), t))
            }
            Op::FToI { signed } => {
                self.rule(Rule::FToISaturating);
                let from = self.arg_scalar(i, 0);
                if from != Scalar::F32 || s != Scalar::I32 {
                    return Err(EmitError::Unsupported(format!("ftoi {from:?}->{s:?}")));
                }
                let signed = *signed;
                each!(|me: &mut Self, e| me.ftoi(el(0, e), signed))
            }
            Op::IToF { signed } => {
                self.rule(Rule::IToF);
                let t = self.scalar_ty(s);
                let code = if *signed { 6 } else { 5 };
                each!(|me: &mut Self, e| me.cast(code, el(0, e), t))
            }
            Op::FRound(r) => {
                self.rule(Rule::FRoundOp);
                let code = match r {
                    Round::Nearest => 26,
                    Round::Down => 27,
                    Round::Up => 28,
                    Round::Zero => 29,
                };
                each!(|me: &mut Self, e| me.unary_op("unary", s, code, el(0, e)))
            }
            Op::MulLegacy | Op::MadLegacy { fused: false } => {
                self.rule(Rule::MulLegacyGuard);
                let mad = matches!(i.op, Op::MadLegacy { .. });
                need(if mad { 3 } else { 2 })?;
                each!(|me: &mut Self, e| {
                    let z = me.konst(s, 0);
                    let za = me.cmp(1, el(0, e), z)?;
                    let zb = me.cmp(1, el(1, e), z)?;
                    let any = me.bin(11, za, zb)?;
                    let p = me.bin(2, el(0, e), el(1, e))?;
                    let r = me.select(any, z, p)?;
                    if mad { me.bin(0, r, el(2, e)) } else { Ok(r) }
                })
            }
            Op::Rcp => {
                self.rule(Rule::FloatUf);
                each!(|me: &mut Self, e| {
                    let one = me.konst(s, if s == Scalar::F16 { 0x3c00 } else { 0x3f80_0000 });
                    me.bin(4, one, el(0, e))
                })
            }
            Op::Rsq | Op::Sqrt | Op::Exp2 | Op::Log2 | Op::Frac => {
                self.rule(Rule::FloatUf);
                let code = match i.op {
                    Op::Rsq => 25,
                    Op::Sqrt => 24,
                    Op::Exp2 => 21,
                    Op::Log2 => 23,
                    _ => 22,
                };
                each!(|me: &mut Self, e| me.unary_op("unary", s, code, el(0, e)))
            }
            Op::Sin | Op::Cos => {
                self.rule(Rule::FloatUf);
                if s != Scalar::F32 {
                    return Err(EmitError::Unsupported("sin/cos non-f32".into()));
                }
                let code = if matches!(i.op, Op::Sin) { 13 } else { 12 };
                each!(|me: &mut Self, e| {
                    let k = me.f32k(std::f32::consts::TAU);
                    let x = me.bin(2, el(0, e), k)?;
                    me.unary_op("unary", s, code, x)
                })
            }
            Op::IAdd | Op::ISub | Op::And | Op::Or | Op::Xor => {
                need(2)?;
                self.rule(Rule::IArith);
                let code = match i.op {
                    Op::IAdd => 0,
                    Op::ISub => 1,
                    Op::And => 10,
                    Op::Or => 11,
                    _ => 12,
                };
                each!(|me: &mut Self, e| me.bin(code, el(0, e), el(1, e)))
            }
            Op::Not | Op::INeg => {
                self.rule(Rule::IArith);
                let neg = matches!(i.op, Op::INeg);
                each!(|me: &mut Self, e| {
                    if neg {
                        let z = me.konst(s, 0);
                        me.bin(1, z, el(0, e))
                    } else if s == Scalar::I1 && !me.has_kill {
                        me.not1(el(0, e))
                    } else {
                        let m = me.konst(s, u64::MAX);
                        me.bin(12, el(0, e), m)
                    }
                })
            }
            Op::AndNot | Op::OrNot | Op::Nand | Op::Nor | Op::Xnor => {
                need(2)?;
                self.rule(Rule::IArith);
                each!(|me: &mut Self, e| {
                    let m = me.konst(s, u64::MAX);
                    match i.op {
                        Op::AndNot | Op::OrNot => {
                            let nb = if s == Scalar::I1 && !me.has_kill { me.not1(el(1, e))? } else { me.bin(12, el(1, e), m)? };
                            me.bin(if matches!(i.op, Op::AndNot) { 10 } else { 11 }, el(0, e), nb)
                        }
                        Op::Nand => {
                            let x = me.bin(10, el(0, e), el(1, e))?;
                            me.bin(12, x, m)
                        }
                        Op::Nor => {
                            let x = me.bin(11, el(0, e), el(1, e))?;
                            me.bin(12, x, m)
                        }
                        _ => {
                            let x = me.bin(12, el(0, e), el(1, e))?;
                            me.bin(12, x, m)
                        }
                    }
                })
            }
            Op::IMul { hi: false, .. } => {
                need(2)?;
                self.rule(Rule::IArith);
                each!(|me: &mut Self, e| me.bin(2, el(0, e), el(1, e)))
            }
            Op::IMul { hi: true, signed } if s == Scalar::I32 => {
                need(2)?;
                self.rule(Rule::MulHi64);
                let ext = if *signed { 2 } else { 1 };
                each!(|me: &mut Self, e| {
                    let t64 = me.int_ty(64);
                    let t32 = me.int_ty(32);
                    let x = me.cast(ext, el(0, e), t64)?;
                    let y = me.cast(ext, el(1, e), t64)?;
                    let p = me.bin(2, x, y)?;
                    let k = me.konst(Scalar::I64, 32);
                    let h = me.bin(8, p, k)?;
                    me.cast(0, h, t32)
                })
            }
            Op::AddCarry | Op::SubBorrow => {
                need(2)?;
                self.rule(Rule::Carry);
                let add = matches!(i.op, Op::AddCarry);
                let has_in = a.len() > 2;
                each!(|me: &mut Self, e| {
                    let t = me.scalar_ty(me.arg_scalar(i, 0));
                    let r = me.bin(if add { 0 } else { 1 }, el(0, e), el(1, e))?;
                    // add: carry iff r <u a; sub: borrow iff a <u b.
                    let c1 = if add { me.cmp(36, r, el(0, e))? } else { me.cmp(36, el(0, e), el(1, e))? };
                    if !has_in {
                        return Ok(c1);
                    }
                    let cin = me.cast(1, el(2, e), t)?;
                    let c2 = if add {
                        let r2 = me.bin(0, r, cin)?;
                        me.cmp(36, r2, r)?
                    } else {
                        me.cmp(36, r, cin)?
                    };
                    me.bin(11, c1, c2)
                })
            }
            Op::IAddC | Op::ISubB => {
                need(3)?;
                self.rule(Rule::Carry);
                let add = matches!(i.op, Op::IAddC);
                each!(|me: &mut Self, e| {
                    let t = me.scalar_ty(s);
                    let r = me.bin(if add { 0 } else { 1 }, el(0, e), el(1, e))?;
                    let c = me.cast(1, el(2, e), t)?;
                    me.bin(if add { 0 } else { 1 }, r, c)
                })
            }
            Op::Shl | Op::LShr | Op::AShr => {
                need(2)?;
                self.rule(Rule::ShiftMasked);
                let code = match i.op {
                    Op::Shl => 7,
                    Op::LShr => 8,
                    _ => 9,
                };
                let width = u64::from(s.bits());
                let amt_s = self.arg_scalar(i, 1);
                each!(|me: &mut Self, e| {
                    let mut amt = el(1, e);
                    if amt_s != s {
                        let t = me.scalar_ty(s);
                        amt = me.cast(if amt_s.bits() > s.bits() { 0 } else { 1 }, amt, t)?;
                    }
                    let in_range = me.br.const_int(amt).is_some_and(|k| (k as u64) < width);
                    if !in_range {
                        let m = me.konst(s, width - 1);
                        amt = me.bin(10, amt, m)?;
                    }
                    me.bin(code, el(0, e), amt)
                })
            }
            Op::IMin { signed } | Op::IMax { signed } => {
                need(2)?;
                self.rule(Rule::IMinMaxOp);
                let max = matches!(i.op, Op::IMax { .. });
                let code = match (max, *signed) {
                    (true, true) => 37,
                    (false, true) => 38,
                    (true, false) => 39,
                    (false, false) => 40,
                };
                each!(|me: &mut Self, e| me.binary_op(s, code, el(0, e), el(1, e)))
            }
            Op::IMed3 { signed } => {
                need(3)?;
                self.rule(Rule::IMinMaxOp);
                let (mx, mn) = if *signed { (37, 38) } else { (39, 40) };
                each!(|me: &mut Self, e| {
                    let lo = me.binary_op(s, mn, el(0, e), el(1, e))?;
                    let hi = me.binary_op(s, mx, el(0, e), el(1, e))?;
                    let hc = me.binary_op(s, mn, hi, el(2, e))?;
                    me.binary_op(s, mx, lo, hc)
                })
            }
            Op::IAbs => {
                self.rule(Rule::IAbsNeg);
                each!(|me: &mut Self, e| {
                    let z = me.konst(s, 0);
                    let neg = me.cmp(40, el(0, e), z)?;
                    let m = me.bin(1, z, el(0, e))?;
                    me.select(neg, m, el(0, e))
                })
            }
            Op::ICmp(cc) => {
                need(2)?;
                self.rule(Rule::ICmp);
                let p = ipred(*cc).ok_or_else(|| EmitError::Unsupported(format!("icmp {cc:?}")))?;
                let n = usize::from(self.func().ty(i.args[0]).lanes.max(1));
                for e in 0..n {
                    out.push(self.cmp(p, el(0, e), el(1, e))?);
                }
            }
            Op::Bfe { signed } if s == Scalar::I32 => {
                need(3)?;
                self.rule(Rule::BfeOp);
                let code = if *signed { 51 } else { 52 };
                each!(|me: &mut Self, e| {
                    let t = me.scalar_ty(s);
                    // DXIL (width, offset, value); ISA (src, offset, width).
                    me.dx_op("tertiary.i32", 1, t, code, &[el(2, e), el(1, e), el(0, e)])
                })
            }
            Op::Bfi => {
                need(3)?;
                self.rule(Rule::BitInsertMask);
                each!(|me: &mut Self, e| {
                    let m = me.konst(s, u64::MAX);
                    let x = me.bin(10, el(0, e), el(1, e))?;
                    let nm = me.bin(12, el(0, e), m)?;
                    let y = me.bin(10, nm, el(2, e))?;
                    me.bin(11, x, y)
                })
            }
            Op::Bfm if s == Scalar::I32 => {
                need(2)?;
                self.rule(Rule::BitInsertMask);
                // ((1 << (width & 31)) - 1) << (offset & 31); args (width, offset).
                each!(|me: &mut Self, e| {
                    let m31 = me.konst(s, 31);
                    let one = me.konst(s, 1);
                    let w = me.bin(10, el(0, e), m31)?;
                    let o = me.bin(10, el(1, e), m31)?;
                    let b = me.bin(7, one, w)?;
                    let mask = me.bin(1, b, one)?;
                    me.bin(7, mask, o)
                })
            }
            Op::BitCount | Op::BitRev | Op::FirstBit { .. } if self.arg_scalar(i, 0) == Scalar::I32 => {
                self.rule(Rule::BitsOp);
                let (class, code) = match i.op {
                    Op::BitCount => ("unaryBits", 31),
                    Op::BitRev => ("unary", 30),
                    Op::FirstBit { msb: false, .. } => ("unaryBits", 32),
                    Op::FirstBit { msb: true, signed: false } => ("unaryBits", 33),
                    _ => ("unaryBits", 34),
                };
                each!(|me: &mut Self, e| {
                    let t = me.int_ty(32);
                    me.dx_op(&format!("{class}.i32"), 1, t, code, &[el(0, e)])
                })
            }
            Op::Select => {
                need(3)?;
                self.rule(Rule::Plumbing);
                each!(|me: &mut Self, e| me.select(el(0, e), el(1, e), el(2, e)))
            }
            Op::Bitcast => {
                need(1)?;
                self.rule(Rule::Plumbing);
                let from = self.func().ty(i.args[0]);
                out = self.bitcast(&a[0], from, i.ty)?;
            }
            Op::Trunc | Op::Ext { .. } => {
                need(1)?;
                self.rule(Rule::Plumbing);
                let code = match i.op {
                    Op::Trunc => 0,
                    Op::Ext { signed: true } => 2,
                    _ => 1,
                };
                let t = self.scalar_ty(s);
                each!(|me: &mut Self, e| me.cast(code, el(0, e), t))
            }
            Op::Vector => {
                self.rule(Rule::Plumbing);
                out = a.iter().flatten().copied().collect();
            }
            Op::Extract(k) => {
                need(1)?;
                out.push(*a[0].get(usize::from(*k)).ok_or_else(|| EmitError::Malformed("extract past the end".into()))?);
            }
            Op::Insert(k) => {
                need(2)?;
                out = a[0].clone();
                let k = usize::from(*k);
                if k >= out.len() {
                    return Err(EmitError::Malformed("insert past the end".into()));
                }
                out[k] = a[1][0];
            }
            Op::Shuffle(idx) => {
                need(1)?;
                let all: Vec<Val> = a.iter().flatten().copied().collect();
                for &x in idx {
                    out.push(*all.get(usize::from(x)).ok_or_else(|| EmitError::Malformed("shuffle index".into()))?);
                }
            }
            Op::ReadFirstLane | Op::ReadLane => {
                self.rule(Rule::WaveOp);
                self.stats.wave_ops = true;
                let at = matches!(i.op, Op::ReadLane);
                if !matches!(s, Scalar::I32 | Scalar::F32 | Scalar::I16 | Scalar::F16 | Scalar::I64) {
                    return Err(EmitError::Unsupported(format!("wave read {s:?}")));
                }
                each!(|me: &mut Self, e| {
                    let t = me.scalar_ty(s);
                    let ov = Self::overload(s);
                    if at {
                        me.dx_op(&format!("waveReadLaneAt.{ov}"), 2, t, 117, &[el(0, e), a[1][0]])
                    } else {
                        me.dx_op(&format!("waveReadLaneFirst.{ov}"), 2, t, 118, &[el(0, e)])
                    }
                })
            }
            Op::WaveAny | Op::WaveAll => {
                self.rule(Rule::WaveOp);
                self.stats.wave_ops = true;
                let code = if matches!(i.op, Op::WaveAny) { 113 } else { 114 };
                let name = if code == 113 { "waveAnyTrue" } else { "waveAllTrue" };
                let t = self.int_ty(1);
                out.push(self.dx_op(name, 2, t, code, &[a[0][0]])?);
            }
            Op::Ballot => {
                self.rule(Rule::WaveOp);
                self.stats.wave_ops = true;
                let i32t = self.int_ty(32);
                let four = self.struct_ty("dx.types.fouri32", vec![i32t; 4]);
                let b = self.dx_op("waveActiveBallot", 2, four, 116, &[a[0][0]])?;
                let lo = self.extract(b, 0, i32t)?;
                match s {
                    Scalar::I32 => out.push(lo),
                    Scalar::I64 => {
                        let hi = self.extract(b, 1, i32t)?;
                        let t64 = self.int_ty(64);
                        let l = self.cast(1, lo, t64)?;
                        let h = self.cast(1, hi, t64)?;
                        let k = self.konst(Scalar::I64, 32);
                        let hs = self.bin(7, h, k)?;
                        out.push(self.bin(11, l, hs)?);
                    }
                    _ => return Err(EmitError::Malformed("ballot type".into())),
                }
            }
            Op::ActiveCount => {
                self.rule(Rule::WaveOp);
                self.stats.wave_ops = true;
                let t1 = self.konst(Scalar::I1, 1);
                let t = self.int_ty(32);
                out.push(self.dx_op("waveAllOp", 2, t, 135, &[t1])?);
            }
            Op::FirstActiveLane => {
                self.rule(Rule::WaveOp);
                self.stats.wave_ops = true;
                let t = self.int_ty(32);
                let lane = self.dx_op("waveGetLaneIndex", 3, t, 111, &[])?;
                out.push(self.dx_op("waveReadLaneFirst.i32", 2, t, 118, &[lane])?);
            }
            Op::LaneId => {
                self.rule(Rule::WaveOp);
                self.stats.wave_ops = true;
                let t = self.int_ty(32);
                out.push(self.dx_op("waveGetLaneIndex", 3, t, 111, &[])?);
            }
            Op::Derivative { y, coarse } => {
                self.rule(Rule::DerivOp);
                let code = match (*coarse, *y) {
                    (true, false) => 83,
                    (true, true) => 84,
                    (false, false) => 85,
                    (false, true) => 86,
                };
                each!(|me: &mut Self, e| me.unary_op("unary", s, code, el(0, e)))
            }
            Op::Barrier => {
                self.rule(Rule::BarrierOp);
                let void = self.void_ty();
                // SyncThreadGroup | AccessGroupSharedMemory (DXC's GroupMemoryBarrierWithGroupSync).
                let mode = self.i32k(9);
                self.dx_op("barrier", 4, void, 80, &[mode])?;
            }
            Op::Kill => {
                self.rule(Rule::DiscardOp);
                let void = self.void_ty();
                let c = match a.first() {
                    Some(c) => c[0],
                    None => self.konst(Scalar::I1, 1),
                };
                self.dx_op("discard", 2, void, 82, &[c])?;
            }
            Op::Machine(m) => match env.emit(self, i, a) {
                Ok(v) => {
                    self.rule(Rule::EnvOp);
                    out = v;
                }
                Err(_) => return Err(EmitError::Machine(m.name().unwrap_or("?").to_owned())),
            },
            Op::SysVal(_)
            | Op::Load { .. }
            | Op::Store { .. }
            | Op::Atomic { .. }
            | Op::Sample { .. }
            | Op::Gather { .. }
            | Op::ImageLoad { .. }
            | Op::ImageStore { .. }
            | Op::ImageAtomic { .. }
            | Op::Query { .. }
            | Op::BvhIntersect { .. }
            | Op::Interp { .. }
            | Op::Export { .. }
            | Op::Lanes(_)
            | Op::Fence(_)
            | Op::Message { .. } => {
                self.rule(Rule::EnvOp);
                out = env.emit(self, i, a)?;
            }
            Op::Fused3(name) if s == Scalar::I32 => {
                need(3)?;
                self.rule(Rule::IArith);
                let name = *name;
                each!(|me: &mut Self, e| {
                    let m31 = me.konst(s, 31);
                    let (x, y, z) = (el(0, e), el(1, e), el(2, e));
                    match name {
                        "v_lshl_add_u32" => {
                            let sh = me.bin(10, y, m31)?;
                            let t = me.bin(7, x, sh)?;
                            me.bin(0, t, z)
                        }
                        "v_add_lshl_u32" => {
                            let t = me.bin(0, x, y)?;
                            let sh = me.bin(10, z, m31)?;
                            me.bin(7, t, sh)
                        }
                        "v_lshl_or_b32" => {
                            let sh = me.bin(10, y, m31)?;
                            let t = me.bin(7, x, sh)?;
                            me.bin(11, t, z)
                        }
                        "v_and_or_b32" => {
                            let t = me.bin(10, x, y)?;
                            me.bin(11, t, z)
                        }
                        "v_or3_b32" => {
                            let t = me.bin(11, x, y)?;
                            me.bin(11, t, z)
                        }
                        "v_xor3_b32" => {
                            let t = me.bin(12, x, y)?;
                            me.bin(12, t, z)
                        }
                        "v_add3_u32" => {
                            let t = me.bin(0, x, y)?;
                            me.bin(0, t, z)
                        }
                        "v_xad_u32" => {
                            let t = me.bin(12, x, y)?;
                            me.bin(0, t, z)
                        }
                        other => Err(EmitError::Unsupported(other.to_owned())),
                    }
                })
            }
            Op::Fma if s == Scalar::F32 => {
                // The reference lowers v_fma_f32 (and fmaak/fmamk) as dx.op fmad; the same
                // here keeps the two bit-identical (T1, lower.rs's shortcut).
                need(3)?;
                self.rule(Rule::FmaAsReference);
                each!(|me: &mut Self, e| {
                    let t = me.scalar_ty(s);
                    me.dx_op("tertiary.f32", 1, t, 46, &[el(0, e), el(1, e), el(2, e)])
                })
            }
            Op::BitCount if self.arg_scalar(i, 0) == Scalar::I64 => {
                self.rule(Rule::BitsOp);
                each!(|me: &mut Self, e| {
                    let t32 = me.int_ty(32);
                    let k = me.konst(Scalar::I64, 32);
                    let lo = me.cast(0, el(0, e), t32)?;
                    let h = me.bin(8, el(0, e), k)?;
                    let hi = me.cast(0, h, t32)?;
                    let a = me.dx_op("unaryBits.i32", 1, t32, 31, &[lo])?;
                    let b = me.dx_op("unaryBits.i32", 1, t32, 31, &[hi])?;
                    me.bin(0, a, b)
                })
            }
            Op::IsHelper => {
                // as today's path asks it (quad_live): dx.op.isHelperLane, read-only
                self.stats.wave_ops = true;
                let t1 = self.int_ty(1);
                out.push(self.dx_op("isHelperLane.i1", 3, t1, 221, &[])?);
            }
            Op::QuadAny => {
                need(1)?;
                self.rule(Rule::QuadOp);
                self.stats.wave_ops = true;
                let t32 = self.int_ty(32);
                let b = self.cast(1, a[0][0], t32)?;
                let mut acc = b;
                for dir in 0..3u8 {
                    let d = self.i8k(dir);
                    let x = self.dx_op("quadOp.i32", 2, t32, 123, &[b, d])?;
                    acc = self.bin(11, acc, x)?;
                }
                let z = self.i32k(0);
                out.push(self.cmp(33, acc, z)?);
            }
            Op::WaveMax if s == Scalar::I32 => {
                need(1)?;
                self.rule(Rule::WaveOp);
                self.stats.wave_ops = true;
                let t32 = self.int_ty(32);
                let (op, sign) = (self.i8k(3), self.i8k(1));
                out.push(self.dx_op("waveActiveOp.i32", 2, t32, 119, &[a[0][0], op, sign])?);
            }
            Op::ReadFirstWhere => {
                need(2)?;
                self.rule(Rule::WaveOp);
                self.stats.wave_ops = true;
                // The lowest active lane with the condition: min over (cond ? lane : ~0),
                // then that lane's x.
                let t32 = self.int_ty(32);
                let lane = self.dx_op("waveGetLaneIndex", 3, t32, 111, &[])?;
                let none = self.i32k(u32::MAX);
                let pick = self.select(a[0][0], lane, none)?;
                let (op, sign) = (self.i8k(2), self.i8k(1));
                let first = self.dx_op("waveActiveOp.i32", 2, t32, 119, &[pick, op, sign])?;
                for e in 0..n {
                    let x = el(1, e);
                    let v = match s {
                        Scalar::I32 | Scalar::F32 => {
                            let t = self.scalar_ty(s);
                            let ov = Self::overload(s);
                            self.dx_op(&format!("waveReadLaneAt.{ov}"), 2, t, 117, &[x, first])?
                        }
                        Scalar::I1 => {
                            let w = self.cast(1, x, t32)?;
                            let r = self.dx_op("waveReadLaneAt.i32", 2, t32, 117, &[w, first])?;
                            let z = self.i32k(0);
                            self.cmp(33, r, z)?
                        }
                        _ => return Err(EmitError::Unsupported(format!("ReadFirstWhere of {s:?}"))),
                    };
                    out.push(v);
                }
            }
            // No native lowering here yet: the reference's own lowering of the instruction,
            // through the environment, or the shader falls back.
            other => match env.emit(self, i, a) {
                Ok(v) => {
                    self.rule(Rule::EnvOp);
                    out = v;
                }
                Err(e) => {
                    let name = crate::splice::op_name(other);
                    return Err(EmitError::Unsupported(format!("{name} ({e})").chars().take(90).collect()));
                }
            },
        }
        Ok(out)
    }

    /// `v_max_f32`/`v_min_f32` exactly as the reference lowers them (lower.rs `max_min`):
    /// DXIL FMax/FMin, then of two zeros +0 unless both are -0 (max), -0 unless neither
    /// (min); bare under the same host and clean-up switches the reference reads.
    fn max_min(&mut self, max: bool, a: Val, b: Val) -> Result<Val> {
        let r = self.binary_op(Scalar::F32, if max { 35 } else { 36 }, a, b)?;
        let nonzero_k = |me: &Self, v: Val| me.br.const_float(v).is_some_and(|k| k & 0x7FFF_FFFF != 0);
        if larp_shader::emit::host_float_bits() & 1 != 0
            || (larp_shader::emit::shader_opt() & larp_shader::emit::bitcode::opt::BIT_ALG != 0
                && (a == b || nonzero_k(self, a) || nonzero_k(self, b)))
        {
            return Ok(r);
        }
        let i32t = self.int_ty(32);
        let f32t = self.scalar_ty(Scalar::F32);
        let ia = self.cast(11, a, i32t)?;
        let ib = self.cast(11, b, i32t)?;
        let either = self.bin(11, ia, ib)?;
        let magnitude = self.i32k(0x7FFF_FFFF);
        let either = self.bin(10, either, magnitude)?;
        let zero = self.i32k(0);
        let zeros = self.cmp(32, either, zero)?;
        let sign = self.bin(if max { 10 } else { 11 }, ia, ib)?;
        let signed = self.cast(11, sign, f32t)?;
        self.select(zeros, signed, r)
    }

    /// `v_med3_f32` exactly as the reference lowers it (lower.rs `med3`): the median by
    /// DXIL FMin/FMax, the least of the three where any is NaN.
    fn med3(&mut self, a: Val, b: Val, third: Val) -> Result<Val> {
        if larp_shader::emit::host_float_bits() & 4 != 0 {
            let k = [a, b, third].map(|x| self.br.const_float(x).map(f32::from_bits));
            let ordered = match k {
                [None, Some(x), Some(y)] => Some((a, b, third, x, y)),
                [Some(x), None, Some(y)] => Some((b, a, third, x, y)),
                [Some(x), Some(y), None] => Some((third, a, b, x, y)),
                _ => None,
            };
            if let Some((v, k1, k2, x, y)) = ordered
                && !x.is_nan()
                && !y.is_nan()
            {
                let (lo, hi) = if x.total_cmp(&y).is_le() { (k1, k2) } else { (k2, k1) };
                let raised = self.binary_op(Scalar::F32, 35, v, lo)?;
                return self.binary_op(Scalar::F32, 36, raised, hi);
            }
        }
        let lo = self.binary_op(Scalar::F32, 36, a, b)?;
        let hi = self.binary_op(Scalar::F32, 35, a, b)?;
        let t = self.binary_op(Scalar::F32, 36, hi, third)?;
        let median = self.binary_op(Scalar::F32, 35, lo, t)?;
        let least = self.binary_op(Scalar::F32, 36, lo, third)?;
        let i32t = self.int_ty(32);
        let mut nan = None;
        for x in [a, b, third] {
            let bits = self.cast(11, x, i32t)?;
            let mask = self.i32k(0x7FFF_FFFF);
            let abs = self.bin(10, bits, mask)?;
            let inf = self.i32k(0x7F80_0000);
            let n = self.cmp(34, abs, inf)?;
            nan = Some(match nan {
                None => n,
                Some(m) => self.bin(11, m, n)?,
            });
        }
        self.select(nan.expect("three"), least, median)
    }

    /// ISA float → int conversion: NaN → 0, saturating at the type's range.
    fn ftoi(&mut self, x: Val, signed: bool) -> Result<Val> {
        // As the reference lowers `v_cvt_[iu]32_f32`: D3D's `fpto[su]i` saturates and gives
        // 0 for NaN, as the ISA does; an explicit range guard here would be code the
        // reference does not have (and a different function where DXIL leaves the
        // out-of-range result to the driver).
        let t = self.int_ty(32);
        self.cast(if signed { 4 } else { 3 }, x, t)
    }

    /// Same bits, other type: elementwise when the element sizes match, else through
    /// integers (i64 ↔ 2 × i32, i32 ↔ 2 × f16/i16).
    fn bitcast(&mut self, src: &[Val], from: Ty, to: Ty) -> Result<Vec<Val>> {
        if from.bits() != to.bits() {
            return Err(EmitError::Malformed(format!("bitcast {from} -> {to}")));
        }
        let tt = self.scalar_ty(to.scalar);
        if from.scalar.bits() == to.scalar.bits() {
            let mut out = Vec::new();
            for &v in src {
                out.push(if from.scalar == to.scalar { v } else { self.cast(11, v, tt)? });
            }
            return Ok(out);
        }
        // Through one wide integer per group.
        let (fb, tb) = (from.scalar.bits(), to.scalar.bits());
        let mut out = Vec::new();
        if fb < tb {
            let per = (tb / fb) as usize;
            let wide = self.int_ty(tb);
            let narrow = self.int_ty(fb);
            for chunk in src.chunks(per) {
                let mut acc: Option<Val> = None;
                for (k, &v) in chunk.iter().enumerate() {
                    let vi = if from.scalar.is_float() { self.cast(11, v, narrow)? } else { v };
                    let z = self.cast(1, vi, wide)?;
                    let z = if k == 0 {
                        z
                    } else {
                        let sh = self.konst(int_of(tb), u64::from(fb) * k as u64);
                        self.bin(7, z, sh)?
                    };
                    acc = Some(match acc {
                        None => z,
                        Some(a) => self.bin(11, a, z)?,
                    });
                }
                let w = acc.unwrap();
                out.push(if to.scalar.is_float() { self.cast(11, w, tt)? } else { w });
            }
        } else {
            let per = fb / tb;
            let wide = self.int_ty(fb);
            let narrow = self.int_ty(tb);
            for &v in src {
                let w = if from.scalar.is_float() { self.cast(11, v, wide)? } else { v };
                for k in 0..per {
                    let part = if k == 0 {
                        w
                    } else {
                        let sh = self.konst(int_of(fb), u64::from(tb * k));
                        self.bin(8, w, sh)?
                    };
                    let t = self.cast(0, part, narrow)?;
                    out.push(if to.scalar.is_float() { self.cast(11, t, tt)? } else { t });
                }
            }
        }
        Ok(out)
    }
}

/// Ops whose ISA meaning the emitter's native form is not proven to match in every
/// case (signed zeros, NaN, denormals, rounding of non-bit-defined functions): emitted
/// through the environment (the reference's lowering) when it can.
fn reference_first(op: &Op) -> bool {
    matches!(
        op,
        Op::FMin { .. }
            | Op::FMax { .. }
            | Op::FMed3 { .. }
            | Op::Clamp
            | Op::FCvt { .. }
            | Op::FToI { .. }
            | Op::IToF { .. }
            | Op::FRound(_)
            | Op::Frac
            | Op::Rcp
            | Op::Rsq
            | Op::Sqrt
            | Op::Exp2
            | Op::Log2
            | Op::Sin
            | Op::Cos
            | Op::MulLegacy
            | Op::MadLegacy { .. }
            | Op::FMad
            | Op::Fma
            | Op::Bfe { .. }
            | Op::FirstBit { .. }
            | Op::Barrier
            | Op::Kill
            | Op::FCmp(Cc::Class)
    )
}

/// Of the [`reference_first`] ops, those whose native form here is exact against the ISA
/// meaning the reference implements (used only when the reference's lowering cannot be
/// spliced): conversions, rounding, saturating float→int, the legacy-mul guard, unfused
/// mad, saturate (NaN → 0), bit-field ops, f32 fma as the reference's fmad.
fn native_exact(op: &Op) -> bool {
    matches!(
        op,
        Op::FCvt { .. }
            | Op::FToI { .. }
            | Op::IToF { .. }
            | Op::FRound(_)
            | Op::MulLegacy
            | Op::MadLegacy { fused: false }
            | Op::FMad
            | Op::Fma
            | Op::Clamp
            | Op::Bfe { .. }
            | Op::FirstBit { .. }
            | Op::Kill
            | Op::FMin { ieee: true }
            | Op::FMax { ieee: true }
            | Op::FMed3 { ieee: true }
    )
}

/// Whether the emitter hands `op` to the [`Env`].
fn goes_to_env(op: &Op) -> bool {
    matches!(
        op,
        Op::SysVal(_)
            | Op::Load { .. }
            | Op::Store { .. }
            | Op::Atomic { .. }
            | Op::Sample { .. }
            | Op::Gather { .. }
            | Op::ImageLoad { .. }
            | Op::ImageStore { .. }
            | Op::ImageAtomic { .. }
            | Op::Query { .. }
            | Op::BvhIntersect { .. }
            | Op::Interp { .. }
            | Op::Export { .. }
            | Op::Lanes(_)
            | Op::Fence(_)
            | Op::Message { .. }
            | Op::Machine(_)
    )
}

fn int_of(bits: u32) -> Scalar {
    match bits {
        16 => Scalar::I16,
        32 => Scalar::I32,
        _ => Scalar::I64,
    }
}

/// The machine blocks the instructions of `rs` come from.
fn origin_blocks(rs: &[Region], out: &mut BTreeSet<u32>) {
    for r in rs {
        match r {
            Region::Block(is) => out.extend(is.iter().filter(|i| !i.origin.is_none()).map(|i| i.origin.block)),
            Region::If { then, els, .. } => {
                origin_blocks(then, out);
                origin_blocks(els, out);
            }
            Region::Loop(b) => origin_blocks(b, out),
            _ => {}
        }
    }
}

fn vars_set(rs: &[Region], out: &mut BTreeSet<u32>) {
    for r in rs {
        match r {
            Region::Block(is) => {
                for i in is {
                    if let Op::VarSet(v) = i.op {
                        out.insert(v.0);
                    }
                }
            }
            Region::If { then, els, .. } => {
                vars_set(then, out);
                vars_set(els, out);
            }
            Region::Loop(b) => vars_set(b, out),
            _ => {}
        }
    }
}

/// LLVM float predicate for a DIR condition.
fn fpred(cc: Cc) -> Option<u8> {
    Some(match cc {
        Cc::Eq => 1,
        Cc::Gt => 2,
        Cc::Ge => 3,
        Cc::Lt => 4,
        Cc::Le => 5,
        // ONE is not emitted (the AMD driver reads it as UNE): ordered-and-not-equal as
        // OLT | OGT is a two-instruction form, refused here, T2 rewrites it.
        Cc::O => 7,
        Cc::Uo => 8,
        Cc::UEq => 9,
        Cc::UGt => 10,
        Cc::UGe => 11,
        Cc::ULt => 12,
        Cc::ULe => 13,
        Cc::UNe | Cc::Ne => 14,
        _ => return None,
    })
}

/// LLVM integer predicate: `Lt..Ge` unsigned, `SLt..SGe` signed.
fn ipred(cc: Cc) -> Option<u8> {
    Some(match cc {
        Cc::Eq => 32,
        Cc::Ne => 33,
        Cc::Gt => 34,
        Cc::Ge => 35,
        Cc::Lt => 36,
        Cc::Le => 37,
        Cc::SGt => 38,
        Cc::SGe => 39,
        Cc::SLt => 40,
        Cc::SLe => 41,
        _ => return None,
    })
}

/// Emits `f` as the new body of `main` behind `br`, resolving machine-model ops through
/// `env`. On error the module is left untouched.
pub fn emit(f: &Function, br: &mut Bridge<'_>, env: &mut dyn Env) -> Result<EmitStats> {
    // A variable set from an unresolved value is itself unresolved (its reads too); found
    // one at a time, each found one restarts the emission with it known.
    let mut poison_vars: BTreeMap<u32, EmitError> = BTreeMap::new();
    loop {
        env.reset();
        let mut e = Emitter {
            br: &mut *br,
            insts: Vec::new(),
            blocks: vec![BlockDef::default()],
            cur: Some(0),
            vals: vec![None; f.values.len()],
            defs: Defs::new(),
            loops: Vec::new(),
            func: f as *const Function,
            stats: EmitStats::default(),
            tys: BTreeMap::new(),
            poisoned: BTreeMap::new(),
            abort: None,
            has_kill: has_kill(&f.body),
            poison_vars: poison_vars.clone(),
            want_poison: None,
        };
        let r = env.prologue(&mut e).and_then(|_| e.regions(&f.body, env));
        if let Err(err) = r {
            match e.want_poison.take() {
                Some((var, why)) if poison_vars.len() < 64 && !poison_vars.contains_key(&var) => {
                    poison_vars.insert(var, why);
                    continue;
                }
                _ => return Err(err),
            }
        }
        e.terminate(TermDef::Ret);
        // Blocks nothing reaches (a loop exit no break takes) end in a return.
        for b in &mut e.blocks {
            if b.term.is_none() {
                b.term = Some(TermDef::Ret);
            }
        }
        let Emitter { insts, blocks, mut stats, br: b, .. } = e;
        stats.insts = insts.len() + blocks.len();
        stats.blocks = blocks.len();
        stats.unresolved_vars = poison_vars.len();
        b.replace_code(insts, blocks);
        return Ok(stats);
    }
}

fn has_kill(rs: &[Region]) -> bool {
    rs.iter().any(|r| match r {
        Region::Block(is) => is.iter().any(|i| matches!(i.op, Op::Kill)),
        Region::If { then, els, .. } => has_kill(then) || has_kill(els),
        Region::Loop(b) => has_kill(b),
        _ => false,
    })
}
