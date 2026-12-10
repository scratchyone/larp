//! DIR → SPIR-V 1.6 for Vulkan 1.3 (V5 of the native Vulkan backend,
//! handoffs/vulkan/V5-interface.md): the same [`Function`] T3's `emit_dxil` gets,
//! emitted as a SPIR-V module instead of a DXIL body, with no DXIL and no dxil-spirv in
//! between.
//!
//! Exactness. Each DIR op is lowered by the same rule as `emit_dxil` (the [`Rule`] names
//! are shared, so T4's proof of the DXIL candidate carries over rule by rule), to the
//! SPIR-V op that has the DXIL op's meaning:
//! - every float add/sub/mul/div is decorated `NoContraction`, SPIR-V's twin of DXIL
//!   without fast-math flags (no FMA formation, no reassociation);
//! - the invariant slice ([`Function::invariant`], DESIGN.md 4.1) is never rewritten: it
//!   is lowered by the same rules as everything else and a position output is decorated
//!   `Invariant` (Vulkan's cross-pipeline guarantee);
//! - float controls: f16 denormals preserved, round to nearest even for f16 and f32. The
//!   f32 denormal mode is [`Fp32Denorm`]: on cards without
//!   `shaderDenormFlushToZeroFloat32` (the RTX 5070 Ti on 621.24) nothing can be declared,
//!   and gate G5 measures what the driver does by default.
//!
//! Binding model (V1, HOME-3065, handoffs/vulkan/V1-abi.md): push constants are
//! `va_base` u64 @0, the view heap's, the sampler heap's and the code's title addresses
//! (u64 @8, @16, @24), then the user SGPRs (u32 each from @32). Title memory is reached by
//! pointer (`PhysicalStorageBuffer64`) at title address + `va_base`; buffer descriptors
//! (V#) are decoded in the shader with the console's range rules (out-of-range loads give
//! 0, stores are dropped). Images and samplers (descriptor heap) are not emitted yet:
//! those shaders fall back.
//!
//! Lane operations are subgroup operations: a console wave of 32 is a subgroup of 32
//! (the pipeline needs `requiredSubgroupSize` 32 with full subgroups; that is in
//! [`Reflect`], not in the module).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use larp_shader::ir::Reg;
use larp_spirv::builder::{Body, Builder, Id};

pub use crate::emit_dxil::{EmitError, Result, Rule};
use crate::ir::{AtomicOp, Cc, Function, Inst, Op, Region, Round, Scalar, Space, SysVal, Ty, V};

/// What f32 denormals do (gate G5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp32Denorm {
    /// Declare nothing: the driver's default.
    Default,
    /// `DenormFlushToZero 32` (only on cards that report `shaderDenormFlushToZeroFloat32`).
    FlushToZero,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    pub fp32_denorm: Fp32Denorm,
    /// Flush f32 denormal inputs of the ops NVIDIA Vulkan does not flush but D3D12 does
    /// (gate G5, windy 621.24: min/max/med3, abs, compares, floor/ceil/trunc, fract,
    /// saturate). Arithmetic (add/mul/fma/div/sqrt/rcp/exp/log) already flushes there.
    pub flush_denormal_inputs: bool,
    /// `DenormPreserve 16` and `RoundingModeRTE 16/32` (supported on the 5070 Ti).
    pub f16_preserve_rte: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { fp32_denorm: Fp32Denorm::Default, flush_denormal_inputs: true, f16_preserve_rte: true }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Compute,
}

/// What the runtime (V4, HOME-3068) and the pipeline layer (V2, HOME-3066) need beside
/// the words.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Reflect {
    pub workgroup: [u32; 3],
    /// Bytes of the push-constant block (≤ 256).
    pub push_bytes: u32,
    /// The module uses subgroup operations: create with `requiredSubgroupSize` 32 and
    /// full subgroups.
    pub required_subgroup: Option<u32>,
    /// Workgroup (LDS) bytes.
    pub lds_bytes: u32,
    /// Device features the module needs.
    pub float16: bool,
    pub int16: bool,
    pub int64: bool,
    pub float64: bool,
    pub demote: bool,
    /// Position is decorated `Invariant` (graphics stages).
    pub position_invariant: bool,
    /// S# words of the samplers the program builds from constants: set 1 binding 0, in order.
    pub static_samplers: Vec<[u32; 4]>,
    /// Implicit-LOD sampling in compute: needs `computeDerivativeGroupLinear`.
    pub compute_derivatives: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpirvStats {
    /// Instructions of the entry point's function (labels, phis and terminators included).
    pub insts: usize,
    pub blocks: usize,
    pub rules: BTreeSet<Rule>,
    /// Results decorated `NoContraction`.
    pub no_contraction: usize,
    pub subgroup_ops: usize,
    /// f32 inputs flushed in shader code ([`Options::flush_denormal_inputs`]).
    pub flushes: usize,
    /// Loads, stores and atomics through a title-memory pointer.
    pub pointer_accesses: usize,
    pub phis: usize,
    /// Instructions saved by local value numbering.
    pub reused: usize,
}

#[derive(Debug, Clone)]
pub struct SpirvShader {
    pub words: Vec<u32>,
    pub entry: &'static str,
    pub stage: Stage,
    pub reflect: Reflect,
    pub stats: SpirvStats,
}

/// The program's hardware setup the emitter needs (from `native::ComputeIo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeSetup {
    pub threads: [u32; 3],
    pub user_sgprs: u8,
    /// SGPR of each workgroup id component.
    pub group_ids: [Option<u8>; 3],
    pub thread_id_vgprs: u8,
    pub lds_bytes: u32,
    /// SGPRs the hardware sets up (user, system, scratch offset); reads above read 0.
    pub initialized_sgprs: u8,
    /// Synthetic tests only: registers that are not program inputs read
    /// [`synthetic_input`] (the same function the DIR evaluator is given).
    pub synthetic: bool,
}

/// What a synthetic test program reads from a register the hardware does not set up:
/// VGPR `r` in lane `lane` = lane * 0x01000193 + (r + 1) * 0x9E3779B9; SGPR `r` =
/// (r + 1) * 0x85EBCA6B (uniform). Only for synthetic programs.
pub fn synthetic_input(reg: Reg, lane: u32) -> u32 {
    match reg {
        Reg::V(r) => lane.wrapping_mul(0x0100_0193).wrapping_add((u32::from(r) + 1).wrapping_mul(0x9E37_79B9)),
        Reg::S(r) => (u32::from(r) + 1).wrapping_mul(0x85EB_CA6B),
        _ => 0,
    }
}

impl ComputeSetup {
    pub fn from_native(cs: &larp_shader::native::ComputeIo) -> ComputeSetup {
        let (ids, _) = cs.system_sgprs();
        ComputeSetup {
            threads: cs.threads,
            user_sgprs: cs.user_sgprs(),
            group_ids: ids,
            thread_id_vgprs: cs.thread_id_vgprs(),
            lds_bytes: cs.lds_bytes(),
            initialized_sgprs: cs.initialized_sgprs(),
            synthetic: false,
        }
    }
}

// ---- SPIR-V numbers ---------------------------------------------------------------------
mod o {
    pub const UNDEF: u16 = 1;
    pub const EXT_INST: u16 = 12;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const U_CONVERT: u16 = 113;
    pub const S_CONVERT: u16 = 114;
    pub const F_CONVERT: u16 = 115;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const BITCAST: u16 = 124;
    pub const S_NEGATE: u16 = 126;
    pub const F_NEGATE: u16 = 127;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_SUB: u16 = 131;
    pub const I_MUL: u16 = 132;
    pub const F_MUL: u16 = 133;
    pub const F_DIV: u16 = 136;
    pub const U_MUL_EXTENDED: u16 = 151;
    pub const S_MUL_EXTENDED: u16 = 152;
    pub const ORDERED: u16 = 162;
    pub const UNORDERED: u16 = 163;
    pub const LOGICAL_NOT_EQUAL: u16 = 165;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const S_GREATER_THAN: u16 = 173;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    pub const U_LESS_THAN: u16 = 176;
    pub const S_LESS_THAN: u16 = 177;
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    pub const S_LESS_THAN_EQUAL: u16 = 179;
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_UNORD_EQUAL: u16 = 181;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const F_UNORD_NOT_EQUAL: u16 = 183;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_UNORD_LESS_THAN: u16 = 185;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const F_UNORD_GREATER_THAN: u16 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const F_UNORD_LESS_THAN_EQUAL: u16 = 189;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const BIT_FIELD_S_EXTRACT: u16 = 202;
    pub const BIT_FIELD_U_EXTRACT: u16 = 203;
    pub const BIT_REVERSE: u16 = 204;
    pub const BIT_COUNT: u16 = 205;
    pub const DPDX: u16 = 207;
    pub const DPDY: u16 = 208;
    pub const DPDX_FINE: u16 = 210;
    pub const DPDY_FINE: u16 = 211;
    pub const DPDX_COARSE: u16 = 213;
    pub const DPDY_COARSE: u16 = 214;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const ATOMIC_I_SUB: u16 = 235;
    pub const ATOMIC_S_MIN: u16 = 236;
    pub const ATOMIC_U_MIN: u16 = 237;
    pub const ATOMIC_S_MAX: u16 = 238;
    pub const ATOMIC_U_MAX: u16 = 239;
    pub const ATOMIC_AND: u16 = 240;
    pub const ATOMIC_OR: u16 = 241;
    pub const ATOMIC_XOR: u16 = 242;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const RETURN: u16 = 253;
    pub const UNREACHABLE: u16 = 255;
    pub const GNU_ALL: u16 = 334;
    pub const GNU_ANY: u16 = 335;
    pub const GNU_BROADCAST: u16 = 337;
    pub const GNU_BROADCAST_FIRST: u16 = 338;
    pub const GNU_BALLOT: u16 = 339;
    pub const GNU_BALLOT_BIT_COUNT: u16 = 342;
    pub const GNU_U_MAX: u16 = 357;
    pub const GNU_SHUFFLE: u16 = 345;
    pub const GNU_BALLOT_FIND_LSB: u16 = 343;
    pub const GNU_QUAD_SWAP: u16 = 366;
    pub const DEMOTE: u16 = 5380;
    pub const IS_HELPER: u16 = 5381;
}

mod g {
    pub const ROUND_EVEN: u32 = 2;
    pub const TRUNC: u32 = 3;
    pub const F_ABS: u32 = 4;
    pub const FLOOR: u32 = 8;
    pub const CEIL: u32 = 9;
    pub const FRACT: u32 = 10;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const EXP2: u32 = 29;
    pub const LOG2: u32 = 30;
    pub const SQRT: u32 = 31;
    pub const INVERSE_SQRT: u32 = 32;
    pub const U_MIN: u32 = 38;
    pub const S_MIN: u32 = 39;
    pub const U_MAX: u32 = 41;
    pub const S_MAX: u32 = 42;
    pub const FMA: u32 = 50;
    pub const FIND_I_LSB: u32 = 73;
    pub const FIND_S_MSB: u32 = 74;
    pub const FIND_U_MSB: u32 = 75;
    pub const N_MIN: u32 = 79;
    pub const N_MAX: u32 = 80;
    pub const N_CLAMP: u32 = 81;
}

const DEC_NO_CONTRACTION: u32 = 42;
const DEC_BUILTIN: u32 = 11;
const DEC_BLOCK: u32 = 2;
const DEC_OFFSET: u32 = 35;
const DEC_ARRAY_STRIDE: u32 = 6;
const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_PUSH: u32 = 9;
const SC_PSB: u32 = 5349;
const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;
const MEM_ALIGNED: u32 = 2;

// ---- escape analysis -----------------------------------------------------------------------

/// Values read outside the construct (`If` arm or loop body) that defines them. DIR allows
/// that (the lanes that read them ran the definition); SPIR-V needs the definition to
/// dominate the use, so these travel like variables, with phis at joins.
fn escaping(f: &Function) -> HashSet<u32> {
    fn walk(rs: &[Region], stack: &mut Vec<u32>, next: &mut u32, def: &mut HashMap<u32, Vec<u32>>, uses: &mut Vec<(u32, Vec<u32>)>) {
        for r in rs {
            match r {
                Region::Block(is) => {
                    for i in is {
                        for a in &i.args {
                            uses.push((a.0, stack.clone()));
                        }
                        if let Some(d) = i.dst {
                            def.insert(d.0, stack.clone());
                        }
                    }
                }
                Region::If { cond, then, els } => {
                    uses.push((cond.0, stack.clone()));
                    for arm in [then, els] {
                        *next += 1;
                        stack.push(*next);
                        walk(arm, stack, next, def, uses);
                        stack.pop();
                    }
                }
                Region::Loop(b) => {
                    *next += 1;
                    stack.push(*next);
                    walk(b, stack, next, def, uses);
                    stack.pop();
                }
                _ => {}
            }
        }
    }
    let (mut def, mut uses, mut next) = (HashMap::new(), Vec::new(), 0);
    walk(&f.body, &mut Vec::new(), &mut next, &mut def, &mut uses);
    let mut out = HashSet::new();
    for (v, at) in uses {
        if let Some(d) = def.get(&v)
            && !(d.len() <= at.len() && at[..d.len()] == d[..])
        {
            out.insert(v);
        }
    }
    out
}

/// Variable keys: DIR variables, and escaping values (bit 63).
type Key = u64;
const VAL_KEY: u64 = 1 << 63;
/// The title address (u64) of the dword a descriptor variable holds (see `addr_vars`).
const SHADOW_KEY: u64 = 1 << 62;

/// Variables that only ever hold descriptor dwords straight from a scalar load (possibly
/// through other such variables or a scalar join, `ReadFirstWhere`): their dword's title
/// address travels beside them, so a T# merged at a join still has a heap slot.
fn addr_vars(f: &Function) -> HashSet<u32> {
    let insts = f.insts();
    let defs: HashMap<u32, &Inst> = insts.iter().filter_map(|i| i.dst.map(|d| (d.0, *i))).collect();
    let mut sets: HashMap<u32, Vec<V>> = HashMap::new();
    for i in &insts {
        if let Op::VarSet(v) = i.op
            && f.vars[v.0 as usize].ty == Ty::I32
        {
            sets.entry(v.0).or_default().push(i.args[0]);
        }
    }
    let mut ok: HashSet<u32> = sets.keys().copied().collect();
    loop {
        let addressable = |v: V, ok: &HashSet<u32>| -> bool {
            let mut v = v;
            for _ in 0..8 {
                let Some(i) = defs.get(&v.0) else { return false };
                match &i.op {
                    Op::Extract(_) => {
                        return defs.get(&i.args[0].0).is_some_and(|l| matches!(l.op, Op::Load { space: Space::ScalarGlobal, .. }));
                    }
                    Op::VarGet(var) => return ok.contains(&var.0),
                    Op::ReadFirstWhere => v = i.args[1],
                    _ => return false,
                }
            }
            false
        };
        let bad: Vec<u32> = ok.iter().copied().filter(|k| !sets[k].iter().all(|&a| addressable(a, &ok))).collect();
        if bad.is_empty() {
            return ok;
        }
        for b in bad {
            ok.remove(&b);
        }
    }
}

fn keys_set(rs: &[Region], esc: &HashSet<u32>, av: &HashSet<u32>, out: &mut BTreeSet<Key>) {
    for r in rs {
        match r {
            Region::Block(is) => {
                for i in is {
                    if let Op::VarSet(v) = i.op {
                        out.insert(u64::from(v.0));
                        if av.contains(&v.0) {
                            out.insert(SHADOW_KEY | u64::from(v.0));
                        }
                    }
                    if let Some(d) = i.dst
                        && esc.contains(&d.0)
                    {
                        out.insert(VAL_KEY | u64::from(d.0));
                        if matches!(i.op, Op::Load { space: Space::ScalarGlobal, .. }) {
                            out.insert(VAL_KEY | SHADOW_KEY | u64::from(d.0));
                        }
                    }
                }
            }
            Region::If { then, els, .. } => {
                keys_set(then, esc, av, out);
                keys_set(els, esc, av, out);
            }
            Region::Loop(b) => keys_set(b, esc, av, out),
            _ => {}
        }
    }
}

// ---- the emitter -------------------------------------------------------------------------

struct Blk {
    label: Id,
    phis: Vec<(Id, Id, Vec<(Id, Id)>)>,
    code: Body,
    /// Merge instruction + terminator.
    tail: Option<Body>,
}

type Defs = BTreeMap<Key, Vec<Id>>;

struct LoopCtx {
    header: usize,
    cont: usize,
    merge: usize,
    /// Key → header phi ids (index into the header's phi list) per element.
    phis: BTreeMap<Key, Vec<usize>>,
    continues: Vec<(usize, Defs)>,
    breaks: Vec<(usize, Defs)>,
}

#[derive(Clone, Copy)]
struct Types {
    bool_: Id,
    u32_: Id,
    u64_: Id,
    f32_: Id,
    v3u32: Id,
    v4u32: Id,
    psb_u32: Id,
}

pub struct SpirvEmitter<'f> {
    m: Builder,
    f: &'f Function,
    t: Types,
    glsl: Id,
    blocks: Vec<Blk>,
    order: Vec<usize>,
    cur: Option<usize>,
    vals: Vec<Option<Vec<Id>>>,
    defs: Defs,
    loops: Vec<LoopCtx>,
    esc: HashSet<u32>,
    setup: ComputeSetup,
    // module-level objects
    push: Id,
    push_u32: Id,
    push_u64: Id,
    in_wg: Id,
    in_local: Id,
    in_lane: Id,
    lds: Option<(Id, Id, u32)>,
    va_base: Option<Id>,
    interface: Vec<Id>,
    pub stats: SpirvStats,
    reflect: Reflect,
    opts: Options,
    /// Per-block memo of derived values (block, source id, kind).
    memo: HashMap<(usize, Id, u8), Id>,
    lvn: HashMap<Vec<u32>, Id>,
    nc: HashSet<Id>,
    addr_vars: HashSet<u32>,
    addr_of: HashMap<u32, Id>,
    /// Title address (u64 id) a ScalarGlobal load read from, by its result value.
    load_addr: HashMap<u32, Id>,
    /// Defining instruction of each value.
    defs_of: HashMap<u32, &'f Inst>,
    images: HashMap<(u32, u32, bool, u32, u32), (Id, Id)>,
    samplers: HashMap<u32, (Id, Id)>,
    static_samplers: Vec<[u32; 4]>,
    derivatives: bool,
}

impl<'f> SpirvEmitter<'f> {
    // ---- types and constants ----

    fn sty(&mut self, s: Scalar) -> Id {
        match s {
            Scalar::I1 => self.t.bool_,
            Scalar::I16 => {
                self.reflect.int16 = true;
                self.m.type_int(16, false)
            }
            Scalar::I32 => self.t.u32_,
            Scalar::I64 => {
                self.reflect.int64 = true;
                self.m.type_int(64, false)
            }
            Scalar::F16 => {
                self.reflect.float16 = true;
                self.m.type_float(16)
            }
            Scalar::F32 => self.t.f32_,
            Scalar::F64 => {
                self.reflect.float64 = true;
                self.m.type_float(64)
            }
        }
    }

    fn konst(&mut self, s: Scalar, bits: u64) -> Id {
        let t = self.sty(s);
        match s {
            Scalar::I1 => self.m.constant_bool(t, bits & 1 != 0),
            Scalar::I16 | Scalar::F16 => self.m.constant(t, (bits & 0xFFFF) as u32),
            Scalar::I32 | Scalar::F32 => self.m.constant(t, bits as u32),
            Scalar::I64 | Scalar::F64 => self.m.constant64(t, bits),
        }
    }

    fn k32(&mut self, v: u32) -> Id {
        self.m.constant(self.t.u32_, v)
    }

    fn k64(&mut self, v: u64) -> Id {
        self.reflect.int64 = true;
        self.m.constant64(self.t.u64_, v)
    }

    fn undef(&mut self, ty: Id) -> Id {
        self.m.undef(ty)
    }

    // ---- code ----

    fn blk(&mut self) -> Result<usize> {
        self.cur.ok_or_else(|| EmitError::Malformed("code after a terminator".into()))
    }

    fn enter(&mut self, b: usize) {
        self.cur = Some(b);
        if !self.order.contains(&b) {
            self.order.push(b);
        }
    }

    fn new_block(&mut self) -> usize {
        let label = self.m.id();
        self.blocks.push(Blk { label, phis: Vec::new(), code: Body::default(), tail: None });
        self.blocks.len() - 1
    }

    fn put(&mut self, opcode: u16, operands: &[u32]) -> Result<()> {
        let b = self.blk()?;
        self.blocks[b].code.put(opcode, operands);
        Ok(())
    }

    /// An instruction with a result: `ty`, then the operands.
    fn i(&mut self, opcode: u16, ty: Id, operands: &[u32]) -> Result<Id> {
        // Local value numbering: a pure instruction already made in this block with the same
        // operands is reused (exact: same op, same inputs).
        let pure = !matches!(
            opcode,
            o::LOAD | o::STORE | o::CONTROL_BARRIER | o::DEMOTE | o::IS_HELPER | 224..=242 | 333..=366 | 207..=215
        );
        let key = pure.then(|| {
            let mut k = vec![self.cur.unwrap_or(usize::MAX) as u32, u32::from(opcode), ty];
            k.extend_from_slice(operands);
            k
        });
        if let Some(k) = &key
            && let Some(&v) = self.lvn.get(k)
        {
            self.stats.reused += 1;
            return Ok(v);
        }
        let id = self.m.id();
        if let Some(k) = key {
            self.lvn.insert(k, id);
        }
        let mut ops = vec![ty, id];
        ops.extend_from_slice(operands);
        self.put(opcode, &ops)?;
        Ok(id)
    }

    fn ext(&mut self, ty: Id, inst: u32, args: &[Id]) -> Result<Id> {
        let mut ops = vec![self.glsl, inst];
        ops.extend_from_slice(args);
        self.i(o::EXT_INST, ty, &ops)
    }

    /// A float arithmetic result, decorated NoContraction.
    fn farith(&mut self, opcode: u16, ty: Id, a: Id, b: Id) -> Result<Id> {
        let id = self.i(opcode, ty, &[a, b])?;
        if self.nc.insert(id) {
            self.m.decorate(id, DEC_NO_CONTRACTION, &[]);
            self.stats.no_contraction += 1;
        }
        Ok(id)
    }

    fn terminate(&mut self, merge: Option<(u16, Vec<u32>)>, opcode: u16, operands: &[u32]) {
        if let Some(b) = self.cur.take() {
            let mut t = Body::default();
            if let Some((mo, mops)) = merge {
                t.put(mo, &mops);
            }
            t.put(opcode, operands);
            self.blocks[b].tail = Some(t);
        }
    }

    fn phi(&mut self, block: usize, ty: Id, incoming: Vec<(Id, Id)>) -> Id {
        let id = self.m.id();
        self.blocks[block].phis.push((id, ty, incoming));
        self.stats.phis += 1;
        id
    }

    fn key_elems(&mut self, k: Key) -> (Id, usize) {
        if k & SHADOW_KEY != 0 {
            return (self.t.u64_, 1);
        }
        let ty = if k & VAL_KEY != 0 { self.f.ty(V((k & !VAL_KEY) as u32)) } else { self.f.vars[k as usize].ty };
        let s = self.sty(ty.scalar);
        (s, usize::from(ty.lanes.max(1)))
    }

    fn read_key(&mut self, k: Key) -> Vec<Id> {
        if let Some(d) = self.defs.get(&k) {
            return d.clone();
        }
        let (t, n) = self.key_elems(k);
        let u = self.undef(t);
        vec![u; n]
    }

    /// Phis at `block` (no code in it yet) for every key whose definitions differ between `edges`.
    fn merge(&mut self, block: usize, edges: &[(usize, Defs)]) -> Defs {
        if edges.is_empty() {
            return Defs::new();
        }
        if edges.len() == 1 {
            return edges[0].1.clone();
        }
        let keys: BTreeSet<Key> = edges.iter().flat_map(|(_, d)| d.keys().copied()).collect();
        let mut out = Defs::new();
        for k in keys {
            let (t, n) = self.key_elems(k);
            let u = self.undef(t);
            let per: Vec<Vec<Id>> = edges.iter().map(|(_, d)| d.get(&k).cloned().unwrap_or_else(|| vec![u; n])).collect();
            let mut merged = Vec::with_capacity(n);
            for e in 0..n {
                let first = per[0][e];
                if per.iter().all(|p| p[e] == first) {
                    merged.push(first);
                } else {
                    let inc = edges.iter().zip(&per).map(|((b, _), p)| (p[e], self.blocks[*b].label)).collect();
                    merged.push(self.phi(block, t, inc));
                }
            }
            out.insert(k, merged);
        }
        out
    }

    fn val(&self, v: V) -> Result<Vec<Id>> {
        if self.esc.contains(&v.0)
            && let Some(d) = self.defs.get(&(VAL_KEY | u64::from(v.0)))
        {
            return Ok(d.clone());
        }
        self.vals
            .get(v.0 as usize)
            .and_then(|x| x.clone())
            .ok_or_else(|| EmitError::Malformed(format!("{v} used before it is defined")))
    }

    // ---- regions ----

    fn regions(&mut self, rs: &[Region]) -> Result<()> {
        for r in rs {
            if self.cur.is_none() {
                break;
            }
            self.region(r)?;
        }
        Ok(())
    }

    fn region(&mut self, r: &Region) -> Result<()> {
        match r {
            Region::Block(is) => {
                for i in is {
                    self.inst(i)?;
                }
            }
            Region::If { cond, then, els } => {
                let c = self.val(*cond)?[0];
                let (tb, eb, join) = (self.new_block(), self.new_block(), self.new_block());
                let (tl, el, jl) = (self.blocks[tb].label, self.blocks[eb].label, self.blocks[join].label);
                self.terminate(Some((o::SELECTION_MERGE, vec![jl, 0])), o::BRANCH_CONDITIONAL, &[c, tl, el]);
                let entry = self.defs.clone();
                let mut edges = Vec::new();
                for (b, body) in [(tb, then), (eb, els)] {
                    self.enter(b);
                    self.defs = entry.clone();
                    self.regions(body)?;
                    if let Some(end) = self.cur {
                        edges.push((end, std::mem::take(&mut self.defs)));
                        self.terminate(None, o::BRANCH, &[jl]);
                    }
                }
                if edges.is_empty() {
                    // Both arms leave: the merge block is unreachable.
                    self.enter(join);
                    self.terminate(None, o::UNREACHABLE, &[]);
                    self.cur = None;
                    self.defs = entry;
                } else {
                    self.enter(join);
                    self.defs = self.merge(join, &edges);
                }
            }
            Region::Loop(body) => {
                self.stats.rules.insert(Rule::VarSsa);
                let pre = self.blk()?;
                let (header, first, cont, merge) = (self.new_block(), self.new_block(), self.new_block(), self.new_block());
                let hl = self.blocks[header].label;
                self.terminate(None, o::BRANCH, &[hl]);
                let mut set = BTreeSet::new();
                keys_set(body, &self.esc, &self.addr_vars, &mut set);
                let mut phis = BTreeMap::new();
                let pre_label = self.blocks[pre].label;
                for &k in &set {
                    let cur = self.read_key(k);
                    let (t, _) = self.key_elems(k);
                    let mut idx = Vec::new();
                    let mut ids = Vec::new();
                    for &v in &cur {
                        let id = self.phi(header, t, vec![(v, pre_label)]);
                        idx.push(self.blocks[header].phis.len() - 1);
                        ids.push(id);
                    }
                    self.defs.insert(k, ids);
                    phis.insert(k, idx);
                }
                let (fl, cl, ml) = (self.blocks[first].label, self.blocks[cont].label, self.blocks[merge].label);
                self.enter(header);
                self.terminate(Some((o::LOOP_MERGE, vec![ml, cl, 0])), o::BRANCH, &[fl]);
                self.loops.push(LoopCtx { header, cont, merge, phis, continues: Vec::new(), breaks: Vec::new() });
                self.enter(first);
                self.regions(body)?;
                if let Some(end) = self.cur {
                    let d = self.defs.clone();
                    self.loops.last_mut().unwrap().continues.push((end, d));
                    self.terminate(None, o::BRANCH, &[cl]);
                }
                let ctx = self.loops.pop().unwrap();
                // The continue target: phis of the continue edges, then the back edge.
                let back = if ctx.continues.is_empty() {
                    // Unreachable continue target: the header's own values.
                    let mut d = Defs::new();
                    for (k, idx) in &ctx.phis {
                        d.insert(*k, idx.iter().map(|&p| self.blocks[header].phis[p].0).collect());
                    }
                    d
                } else {
                    self.merge(cont, &ctx.continues)
                };
                let cont_label = self.blocks[cont].label;
                for (k, idx) in &ctx.phis {
                    for (e, &p) in idx.iter().enumerate() {
                        let own = self.blocks[header].phis[p].0;
                        let v = back.get(k).map(|x| x[e]).unwrap_or(own);
                        self.blocks[header].phis[p].2.push((v, cont_label));
                    }
                }
                self.enter(cont);
                self.terminate(None, o::BRANCH, &[hl]);
                self.enter(merge);
                if ctx.breaks.is_empty() {
                    self.terminate(None, o::UNREACHABLE, &[]);
                    self.cur = None;
                } else {
                    self.defs = self.merge(merge, &ctx.breaks);
                }
                let _ = ctx.header;
            }
            Region::Break | Region::Continue => {
                let b = self.blk()?;
                let d = self.defs.clone();
                let ctx = self.loops.last_mut().ok_or_else(|| EmitError::Malformed("break outside a loop".into()))?;
                let target = if matches!(r, Region::Break) {
                    ctx.breaks.push((b, d));
                    ctx.merge
                } else {
                    ctx.continues.push((b, d));
                    ctx.cont
                };
                let l = self.blocks[target].label;
                self.terminate(None, o::BRANCH, &[l]);
            }
            Region::Return => self.terminate(None, o::RETURN, &[]),
            Region::Discard => {
                self.stats.rules.insert(Rule::DiscardOp);
                self.reflect.demote = true;
                self.put(o::DEMOTE, &[])?;
            }
        }
        Ok(())
    }

    // ---- instructions ----

    fn inst(&mut self, i: &Inst) -> Result<()> {
        let mut args = Vec::with_capacity(i.args.len());
        for &a in &i.args {
            args.push(self.val(a)?);
        }
        let out = self.op(i, &args)?;
        if let Some(d) = i.dst {
            let want = usize::from(i.ty.lanes.max(1));
            if out.len() != want {
                return Err(EmitError::Malformed(format!("{d}: {} elements for {}", out.len(), i.ty)));
            }
            if self.esc.contains(&d.0) {
                self.defs.insert(VAL_KEY | u64::from(d.0), out.clone());
            }
            let slot = d.0 as usize;
            if self.vals.len() <= slot {
                self.vals.resize(slot + 1, None);
            }
            self.vals[slot] = Some(out);
        }
        Ok(())
    }

    fn arg_ty(&self, i: &Inst, k: usize) -> Ty {
        self.f.ty(i.args[k])
    }

    fn rule(&mut self, r: Rule) {
        self.stats.rules.insert(r);
    }

    fn sel(&mut self, ty: Id, c: Id, a: Id, b: Id) -> Result<Id> {
        self.i(o::SELECT, ty, &[c, a, b])
    }

    fn op(&mut self, i: &Inst, a: &[Vec<Id>]) -> Result<Vec<Id>> {
        let s = i.ty.scalar;
        let n = usize::from(i.ty.lanes.max(1));
        let need = |k: usize| -> Result<()> {
            if a.len() < k { Err(EmitError::Malformed(format!("{:?}: {} args, {k} needed", i.op, a.len()))) } else { Ok(()) }
        };
        let el = |k: usize, e: usize| -> Id { if a[k].len() == 1 { a[k][0] } else { a[k][e] } };
        let t = self.sty(s);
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
                for _ in 0..n {
                    out.push(self.undef(t));
                }
            }
            Op::VarGet(var) => {
                self.rule(Rule::VarSsa);
                out = self.read_key(u64::from(var.0));
                if self.addr_vars.contains(&var.0)
                    && let Some(d) = i.dst
                {
                    let ad = self.read_key(SHADOW_KEY | u64::from(var.0))[0];
                    self.addr_of.insert(d.0, ad);
                }
            }
            Op::VarSet(var) => {
                need(1)?;
                self.rule(Rule::VarSsa);
                self.defs.insert(u64::from(var.0), a[0].clone());
                if self.addr_vars.contains(&var.0) {
                    match self.dword_addr(i.args[0], 0, 0)? {
                        Some(ad) => {
                            self.defs.insert(SHADOW_KEY | u64::from(var.0), vec![ad]);
                        }
                        None => return Err(EmitError::Malformed("descriptor variable without an address".into())),
                    }
                }
            }
            Op::FAdd | Op::FSub | Op::FMul => {
                need(2)?;
                self.rule(Rule::FArith);
                let code = match i.op {
                    Op::FAdd => o::F_ADD,
                    Op::FSub => o::F_SUB,
                    _ => o::F_MUL,
                };
                each!(|me: &mut Self, e| me.farith(code, t, el(0, e), el(1, e)))
            }
            Op::FMad => {
                need(3)?;
                self.rule(Rule::FMadUnfused);
                each!(|me: &mut Self, e| {
                    let p = me.farith(o::F_MUL, t, el(0, e), el(1, e))?;
                    me.farith(o::F_ADD, t, p, el(2, e))
                })
            }
            Op::Fma if matches!(s, Scalar::F32 | Scalar::F64 | Scalar::F16) && self.arg_ty(i, 0).scalar == s => {
                // The reference's dx.op fmad (f32) / fma (f64): one rounding (HOME-3011: one FFMA).
                need(3)?;
                self.rule(Rule::FmaAsReference);
                each!(|me: &mut Self, e| me.ext(t, g::FMA, &[el(0, e), el(1, e), el(2, e)]))
            }
            Op::FNeg => {
                self.rule(Rule::FNegSub);
                each!(|me: &mut Self, e| me.i(o::F_NEGATE, t, &[el(0, e)]))
            }
            Op::FAbs => {
                self.rule(Rule::FAbsOp);
                each!(|me: &mut Self, e| {
                    let x = me.ftz(el(0, e), s)?;
                    me.ext(t, g::F_ABS, &[x])
                })
            }
            Op::Clamp => {
                // saturate: NaN → 0, as NClamp (NMax(NaN, 0) = 0).
                self.rule(Rule::ClampSaturate);
                let (z, one) = match s {
                    Scalar::F16 => (self.konst(s, 0), self.konst(s, 0x3c00)),
                    Scalar::F32 => (self.konst(s, 0), self.konst(s, 0x3f80_0000)),
                    _ => return Err(EmitError::Unsupported("clamp f64".into())),
                };
                each!(|me: &mut Self, e| {
                    let x = me.ftz(el(0, e), s)?;
                    me.ext(t, g::N_CLAMP, &[x, z, one])
                })
            }
            Op::FMin { .. } | Op::FMax { .. } => {
                // dx.op FMin/FMax are IEEE minNum/maxNum (a NaN operand gives the other): NMin/NMax.
                need(2)?;
                self.rule(Rule::FMinMaxOp);
                let code = if matches!(i.op, Op::FMax { .. }) { g::N_MAX } else { g::N_MIN };
                each!(|me: &mut Self, e| {
                    let x = me.ftz(el(0, e), s)?;
                    let y = me.ftz(el(1, e), s)?;
                    me.ext(t, code, &[x, y])
                })
            }
            Op::FMed3 { .. } => {
                need(3)?;
                self.rule(Rule::FMed3MinMax);
                each!(|me: &mut Self, e| {
                    let (x, y, w) = (me.ftz(el(0, e), s)?, me.ftz(el(1, e), s)?, me.ftz(el(2, e), s)?);
                    let lo = me.ext(t, g::N_MIN, &[x, y])?;
                    let hi = me.ext(t, g::N_MAX, &[x, y])?;
                    let hc = me.ext(t, g::N_MIN, &[hi, w])?;
                    me.ext(t, g::N_MAX, &[lo, hc])
                })
            }
            Op::FCmp(cc) => {
                need(2)?;
                self.rule(Rule::FCmp);
                let n_in = usize::from(self.arg_ty(i, 0).lanes.max(1));
                let b = self.t.bool_;
                let fs = self.arg_ty(i, 0).scalar;
                for e in 0..n_in {
                    let (x0, x1) = if *cc == Cc::Class {
                        (el(0, e), el(1, e))
                    } else {
                        (self.ftz(el(0, e), fs)?, self.ftz(el(1, e), fs)?)
                    };
                    let el = |k: usize, _e: usize| if k == 0 { x0 } else { x1 };
                    let v = match cc {
                        Cc::Class => {
                            let m = a[1][0];
                            self.class_test(x0, fs, m)?
                        }
                        Cc::O | Cc::Uo => {
                            // OpOrdered/OpUnordered are Kernel-only: IsNan.
                            let na = self.i(156, b, &[el(0, e)])?;
                            let nb = self.i(156, b, &[el(1, e)])?;
                            let un = self.i(o::LOGICAL_OR, b, &[na, nb])?;
                            if *cc == Cc::O { self.i(o::LOGICAL_NOT, b, &[un])? } else { un }
                        }
                        _ => {
                            let code = fcmp(*cc).ok_or_else(|| EmitError::Unsupported(format!("fcmp {cc:?}")))?;
                            self.i(code, b, &[el(0, e), el(1, e)])?
                        }
                    };
                    out.push(v);
                }
            }
            Op::FCvt { round: Round::Nearest } => {
                self.rule(Rule::FCvtNearest);
                each!(|me: &mut Self, e| me.i(o::F_CONVERT, t, &[el(0, e)]))
            }
            Op::FToI { signed } => {
                self.rule(Rule::FToISaturating);
                if self.arg_ty(i, 0).scalar != Scalar::F32 || s != Scalar::I32 {
                    return Err(EmitError::Unsupported("ftoi width".into()));
                }
                let signed = *signed;
                each!(|me: &mut Self, e| me.ftoi(el(0, e), signed))
            }
            Op::IToF { signed } => {
                self.rule(Rule::IToF);
                let code = if *signed { o::CONVERT_S_TO_F } else { o::CONVERT_U_TO_F };
                each!(|me: &mut Self, e| me.i(code, t, &[el(0, e)]))
            }
            Op::FRound(r) => {
                self.rule(Rule::FRoundOp);
                let code = match r {
                    Round::Nearest => g::ROUND_EVEN,
                    Round::Down => g::FLOOR,
                    Round::Up => g::CEIL,
                    Round::Zero => g::TRUNC,
                };
                each!(|me: &mut Self, e| {
                    let x = if code == g::ROUND_EVEN { el(0, e) } else { me.ftz(el(0, e), s)? };
                    me.ext(t, code, &[x])
                })
            }
            Op::MulLegacy | Op::MadLegacy { fused: false } => {
                self.rule(Rule::MulLegacyGuard);
                let mad = matches!(i.op, Op::MadLegacy { .. });
                need(if mad { 3 } else { 2 })?;
                let b = self.t.bool_;
                each!(|me: &mut Self, e| {
                    let z = me.konst(s, 0);
                    // a == 0 after D3D12's input flush, as |a| < FLT_MIN: exact whether or not
                    // the driver flushes the compare (G5), 2 ops (HOME-3127's TwoCompares).
                    let (za, zb) = (me.is_zero_ftz(el(0, e), s)?, me.is_zero_ftz(el(1, e), s)?);
                    let any = me.i(o::LOGICAL_OR, b, &[za, zb])?;
                    let p = me.farith(o::F_MUL, t, el(0, e), el(1, e))?;
                    let r = me.sel(t, any, z, p)?;
                    if mad { me.farith(o::F_ADD, t, r, el(2, e)) } else { Ok(r) }
                })
            }
            // lower.rs lowers v_rcp_iflag_f32 exactly as v_rcp_f32.
            Op::Rcp | Op::RcpVariant("v_rcp_iflag_f32") => {
                self.rule(Rule::FloatUf);
                each!(|me: &mut Self, e| {
                    let one = me.konst(s, if s == Scalar::F16 { 0x3c00 } else { 0x3f80_0000 });
                    me.farith(o::F_DIV, t, one, el(0, e))
                })
            }
            Op::Rsq | Op::Sqrt | Op::Exp2 | Op::Log2 | Op::Frac => {
                self.rule(Rule::FloatUf);
                let code = match i.op {
                    Op::Rsq => g::INVERSE_SQRT,
                    Op::Sqrt => g::SQRT,
                    Op::Exp2 => g::EXP2,
                    Op::Log2 => g::LOG2,
                    _ => g::FRACT,
                };
                each!(|me: &mut Self, e| {
                    let x = if code == g::FRACT { me.ftz(el(0, e), s)? } else { el(0, e) };
                    me.ext(t, code, &[x])
                })
            }
            Op::Sin | Op::Cos => {
                self.rule(Rule::FloatUf);
                if s != Scalar::F32 {
                    return Err(EmitError::Unsupported("sin/cos non-f32".into()));
                }
                let code = if matches!(i.op, Op::Sin) { g::SIN } else { g::COS };
                each!(|me: &mut Self, e| {
                    let k = me.konst(Scalar::F32, u64::from(std::f32::consts::TAU.to_bits()));
                    let x = me.farith(o::F_MUL, t, el(0, e), k)?;
                    me.ext(t, code, &[x])
                })
            }
            Op::IAdd | Op::ISub | Op::And | Op::Or | Op::Xor if s == Scalar::I1 => {
                self.rule(Rule::IArith);
                let code = match i.op {
                    Op::And => o::LOGICAL_AND,
                    Op::Or => o::LOGICAL_OR,
                    _ => o::LOGICAL_NOT_EQUAL,
                };
                each!(|me: &mut Self, e| me.i(code, t, &[el(0, e), el(1, e)]))
            }
            Op::IAdd | Op::ISub | Op::And | Op::Or | Op::Xor => {
                need(2)?;
                self.rule(Rule::IArith);
                let code = match i.op {
                    Op::IAdd => o::I_ADD,
                    Op::ISub => o::I_SUB,
                    Op::And => o::BITWISE_AND,
                    Op::Or => o::BITWISE_OR,
                    _ => o::BITWISE_XOR,
                };
                each!(|me: &mut Self, e| me.i(code, t, &[el(0, e), el(1, e)]))
            }
            Op::Not if s == Scalar::I1 => {
                self.rule(Rule::IArith);
                each!(|me: &mut Self, e| me.i(o::LOGICAL_NOT, t, &[el(0, e)]))
            }
            Op::Not | Op::INeg => {
                self.rule(Rule::IArith);
                let code = if matches!(i.op, Op::INeg) { o::S_NEGATE } else { o::NOT };
                each!(|me: &mut Self, e| me.i(code, t, &[el(0, e)]))
            }
            Op::AndNot | Op::OrNot | Op::Nand | Op::Nor | Op::Xnor => {
                need(2)?;
                self.rule(Rule::IArith);
                let b1 = s == Scalar::I1;
                let (and, or, xor, not) = if b1 {
                    (o::LOGICAL_AND, o::LOGICAL_OR, o::LOGICAL_NOT_EQUAL, o::LOGICAL_NOT)
                } else {
                    (o::BITWISE_AND, o::BITWISE_OR, o::BITWISE_XOR, o::NOT)
                };
                each!(|me: &mut Self, e| {
                    let (x, y) = (el(0, e), el(1, e));
                    match i.op {
                        Op::AndNot => {
                            let ny = me.i(not, t, &[y])?;
                            me.i(and, t, &[x, ny])
                        }
                        Op::OrNot => {
                            let ny = me.i(not, t, &[y])?;
                            me.i(or, t, &[x, ny])
                        }
                        Op::Nand => {
                            let r = me.i(and, t, &[x, y])?;
                            me.i(not, t, &[r])
                        }
                        Op::Nor => {
                            let r = me.i(or, t, &[x, y])?;
                            me.i(not, t, &[r])
                        }
                        _ => {
                            let r = me.i(xor, t, &[x, y])?;
                            me.i(not, t, &[r])
                        }
                    }
                })
            }
            Op::IMul { hi: false, .. } => {
                need(2)?;
                self.rule(Rule::IArith);
                each!(|me: &mut Self, e| me.i(o::I_MUL, t, &[el(0, e), el(1, e)]))
            }
            Op::IMul { hi: true, signed } if s == Scalar::I32 => {
                need(2)?;
                self.rule(Rule::MulHi64);
                let st = self.m.type_struct_shared(&[t, t]);
                let code = if *signed { o::S_MUL_EXTENDED } else { o::U_MUL_EXTENDED };
                each!(|me: &mut Self, e| {
                    let r = me.i(code, st, &[el(0, e), el(1, e)])?;
                    me.i(o::COMPOSITE_EXTRACT, t, &[r, 1])
                })
            }
            Op::IMul24 { hi: false, signed } | Op::IMad24 { signed } if s == Scalar::I32 => {
                // Low 24 bits of each operand (sign-extended when signed), low 32 of the product.
                self.rule(Rule::IArith);
                let mad = matches!(i.op, Op::IMad24 { .. });
                let signed = *signed;
                each!(|me: &mut Self, e| {
                    let x = me.low24(el(0, e), signed)?;
                    let y = me.low24(el(1, e), signed)?;
                    let p = me.i(o::I_MUL, t, &[x, y])?;
                    if mad { me.i(o::I_ADD, t, &[p, el(2, e)]) } else { Ok(p) }
                })
            }
            Op::AddCarry | Op::SubBorrow => {
                need(2)?;
                self.rule(Rule::Carry);
                let add = matches!(i.op, Op::AddCarry);
                let has_in = a.len() > 2;
                let at = self.sty(self.arg_ty(i, 0).scalar);
                let b = self.t.bool_;
                each!(|me: &mut Self, e| {
                    let r = me.i(if add { o::I_ADD } else { o::I_SUB }, at, &[el(0, e), el(1, e)])?;
                    let c1 = if add { me.i(o::U_LESS_THAN, b, &[r, el(0, e)])? } else { me.i(o::U_LESS_THAN, b, &[el(0, e), el(1, e)])? };
                    if !has_in {
                        return Ok(c1);
                    }
                    let (one, zero) = (me.konst(me.f.ty(i.args[0]).scalar, 1), me.konst(me.f.ty(i.args[0]).scalar, 0));
                    let cin = me.sel(at, el(2, e), one, zero)?;
                    let c2 = if add {
                        let r2 = me.i(o::I_ADD, at, &[r, cin])?;
                        me.i(o::U_LESS_THAN, b, &[r2, r])?
                    } else {
                        me.i(o::U_LESS_THAN, b, &[r, cin])?
                    };
                    me.i(o::LOGICAL_OR, b, &[c1, c2])
                })
            }
            Op::IAddC | Op::ISubB => {
                need(3)?;
                self.rule(Rule::Carry);
                let add = matches!(i.op, Op::IAddC);
                each!(|me: &mut Self, e| {
                    let r = me.i(if add { o::I_ADD } else { o::I_SUB }, t, &[el(0, e), el(1, e)])?;
                    let (one, zero) = (me.konst(s, 1), me.konst(s, 0));
                    let c = me.sel(t, el(2, e), one, zero)?;
                    me.i(if add { o::I_ADD } else { o::I_SUB }, t, &[r, c])
                })
            }
            Op::Shl | Op::LShr | Op::AShr => {
                need(2)?;
                self.rule(Rule::ShiftMasked);
                let code = match i.op {
                    Op::Shl => o::SHIFT_LEFT_LOGICAL,
                    Op::LShr => o::SHIFT_RIGHT_LOGICAL,
                    _ => o::SHIFT_RIGHT_ARITHMETIC,
                };
                let width = u64::from(s.bits());
                let amt_s = self.arg_ty(i, 1).scalar;
                let consts: Vec<Option<u64>> = (0..n).map(|e| self.const_of(i.args[1], e)).collect();
                each!(|me: &mut Self, e| {
                    let mut amt = el(1, e);
                    if amt_s != s {
                        amt = me.i(o::U_CONVERT, t, &[amt])?;
                    }
                    if !consts[e].is_some_and(|k| k < width) {
                        let m = me.konst(s, width - 1);
                        amt = me.i(o::BITWISE_AND, t, &[amt, m])?;
                    }
                    me.i(code, t, &[el(0, e), amt])
                })
            }
            Op::IMin { signed } | Op::IMax { signed } => {
                need(2)?;
                self.rule(Rule::IMinMaxOp);
                let code = match (matches!(i.op, Op::IMax { .. }), *signed) {
                    (true, true) => g::S_MAX,
                    (false, true) => g::S_MIN,
                    (true, false) => g::U_MAX,
                    (false, false) => g::U_MIN,
                };
                each!(|me: &mut Self, e| me.ext(t, code, &[el(0, e), el(1, e)]))
            }
            Op::IMed3 { signed } => {
                need(3)?;
                self.rule(Rule::IMinMaxOp);
                let (mx, mn) = if *signed { (g::S_MAX, g::S_MIN) } else { (g::U_MAX, g::U_MIN) };
                each!(|me: &mut Self, e| {
                    let lo = me.ext(t, mn, &[el(0, e), el(1, e)])?;
                    let hi = me.ext(t, mx, &[el(0, e), el(1, e)])?;
                    let hc = me.ext(t, mn, &[hi, el(2, e)])?;
                    me.ext(t, mx, &[lo, hc])
                })
            }
            Op::IAbs => {
                self.rule(Rule::IAbsNeg);
                let b = self.t.bool_;
                each!(|me: &mut Self, e| {
                    let z = me.konst(s, 0);
                    let neg = me.i(o::S_LESS_THAN, b, &[el(0, e), z])?;
                    let m = me.i(o::I_SUB, t, &[z, el(0, e)])?;
                    me.sel(t, neg, m, el(0, e))
                })
            }
            Op::ICmp(cc) => {
                need(2)?;
                self.rule(Rule::ICmp);
                let b = self.t.bool_;
                let n_in = usize::from(self.arg_ty(i, 0).lanes.max(1));
                let bool_args = self.arg_ty(i, 0).scalar == Scalar::I1;
                for e in 0..n_in {
                    let code = if bool_args {
                        match cc {
                            Cc::Eq => 164,
                            Cc::Ne => o::LOGICAL_NOT_EQUAL,
                            _ => return Err(EmitError::Unsupported(format!("icmp i1 {cc:?}"))),
                        }
                    } else {
                        icmp(*cc).ok_or_else(|| EmitError::Unsupported(format!("icmp {cc:?}")))?
                    };
                    out.push(self.i(code, b, &[el(0, e), el(1, e)])?);
                }
            }
            Op::Bfe { signed } if s == Scalar::I32 => {
                // ISA/DXIL: width & 31, offset & 31; bits past 31 are not read. SPIR-V's
                // extract needs offset + count ≤ 32: count = min(width, 32 - offset).
                need(3)?;
                self.rule(Rule::BfeOp);
                let code = if *signed { o::BIT_FIELD_S_EXTRACT } else { o::BIT_FIELD_U_EXTRACT };
                each!(|me: &mut Self, e| {
                    let m31 = me.k32(31);
                    let k32 = me.k32(32);
                    let off = me.i(o::BITWISE_AND, t, &[el(1, e), m31])?;
                    let w = me.i(o::BITWISE_AND, t, &[el(2, e), m31])?;
                    let room = me.i(o::I_SUB, t, &[k32, off])?;
                    let cnt = me.ext(t, g::U_MIN, &[w, room])?;
                    me.i(code, t, &[el(0, e), off, cnt])
                })
            }
            Op::Bfi => {
                need(3)?;
                self.rule(Rule::BitInsertMask);
                each!(|me: &mut Self, e| {
                    let x = me.i(o::BITWISE_AND, t, &[el(0, e), el(1, e)])?;
                    let nm = me.i(o::NOT, t, &[el(0, e)])?;
                    let y = me.i(o::BITWISE_AND, t, &[nm, el(2, e)])?;
                    me.i(o::BITWISE_OR, t, &[x, y])
                })
            }
            Op::Bfm if s == Scalar::I32 => {
                need(2)?;
                self.rule(Rule::BitInsertMask);
                each!(|me: &mut Self, e| {
                    let m31 = me.k32(31);
                    let one = me.k32(1);
                    let w = me.i(o::BITWISE_AND, t, &[el(0, e), m31])?;
                    let off = me.i(o::BITWISE_AND, t, &[el(1, e), m31])?;
                    let b = me.i(o::SHIFT_LEFT_LOGICAL, t, &[one, w])?;
                    let mask = me.i(o::I_SUB, t, &[b, one])?;
                    me.i(o::SHIFT_LEFT_LOGICAL, t, &[mask, off])
                })
            }
            Op::BitCount if self.arg_ty(i, 0).scalar == Scalar::I32 => {
                self.rule(Rule::BitsOp);
                each!(|me: &mut Self, e| me.i(o::BIT_COUNT, t, &[el(0, e)]))
            }
            Op::BitCount if self.arg_ty(i, 0).scalar == Scalar::I64 => {
                self.rule(Rule::BitsOp);
                let (u, u64_) = (self.t.u32_, self.t.u64_);
                each!(|me: &mut Self, e| {
                    let lo = me.i(o::U_CONVERT, u, &[el(0, e)])?;
                    let k = me.k32(32);
                    let h = me.i(o::SHIFT_RIGHT_LOGICAL, u64_, &[el(0, e), k])?;
                    let hi = me.i(o::U_CONVERT, u, &[h])?;
                    let a0 = me.i(o::BIT_COUNT, u, &[lo])?;
                    let a1 = me.i(o::BIT_COUNT, u, &[hi])?;
                    me.i(o::I_ADD, u, &[a0, a1])
                })
            }
            Op::BitRev if self.arg_ty(i, 0).scalar == Scalar::I32 => {
                self.rule(Rule::BitsOp);
                each!(|me: &mut Self, e| me.i(o::BIT_REVERSE, t, &[el(0, e)]))
            }
            Op::FirstBit { msb, signed } if self.arg_ty(i, 0).scalar == Scalar::I32 => {
                // ISA: -1 when no bit; from the top for msb (v_ffbh: 31 - index).
                self.rule(Rule::BitsOp);
                let (msb, signed) = (*msb, *signed);
                let b = self.t.bool_;
                each!(|me: &mut Self, e| {
                    if !msb {
                        return me.ext(t, g::FIND_I_LSB, &[el(0, e)]);
                    }
                    let idx = me.ext(t, if signed { g::FIND_S_MSB } else { g::FIND_U_MSB }, &[el(0, e)])?;
                    let m1 = me.k32(u32::MAX);
                    let none = me.i(o::I_EQUAL, b, &[idx, m1])?;
                    let k31 = me.k32(31);
                    let top = me.i(o::I_SUB, t, &[k31, idx])?;
                    me.sel(t, none, m1, top)
                })
            }
            Op::Select => {
                need(3)?;
                self.rule(Rule::Plumbing);
                each!(|me: &mut Self, e| me.sel(t, el(0, e), el(1, e), el(2, e)))
            }
            Op::Bitcast => {
                need(1)?;
                self.rule(Rule::Plumbing);
                let from = self.arg_ty(i, 0);
                out = self.bitcast(&a[0], from, i.ty)?;
            }
            Op::Trunc | Op::Ext { .. } => {
                need(1)?;
                self.rule(Rule::Plumbing);
                let from = self.arg_ty(i, 0).scalar;
                let signed = matches!(i.op, Op::Ext { signed: true });
                let b = self.t.bool_;
                each!(|me: &mut Self, e| {
                    if from == Scalar::I1 {
                        let one = me.konst(s, if signed { u64::MAX } else { 1 });
                        let z = me.konst(s, 0);
                        return me.sel(t, el(0, e), one, z);
                    }
                    if s == Scalar::I1 {
                        let one = me.konst(from, 1);
                        let z = me.konst(from, 0);
                        let ft = me.sty(from);
                        let x = me.i(o::BITWISE_AND, ft, &[el(0, e), one])?;
                        return me.i(o::I_NOT_EQUAL, b, &[x, z]);
                    }
                    me.i(if signed { o::S_CONVERT } else { o::U_CONVERT }, t, &[el(0, e)])
                })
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
                let all: Vec<Id> = a.iter().flatten().copied().collect();
                for &x in idx {
                    out.push(*all.get(usize::from(x)).ok_or_else(|| EmitError::Malformed("shuffle index".into()))?);
                }
            }
            Op::ReadFirstLane | Op::ReadLane => {
                self.rule(Rule::WaveOp);
                self.subgroup(61);
                let at = matches!(i.op, Op::ReadLane);
                if at {
                    self.subgroup(64);
                }
                let sg = self.k32(SCOPE_SUBGROUP);
                each!(|me: &mut Self, e| {
                    me.stats.subgroup_ops += 1;
                    if at {
                        me.i(o::GNU_BROADCAST, t, &[sg, el(0, e), a[1][0]])
                    } else {
                        me.i(o::GNU_BROADCAST_FIRST, t, &[sg, el(0, e)])
                    }
                })
            }
            Op::WaveAny | Op::WaveAll => {
                self.rule(Rule::WaveOp);
                self.subgroup(62);
                let sg = self.k32(SCOPE_SUBGROUP);
                let code = if matches!(i.op, Op::WaveAny) { o::GNU_ANY } else { o::GNU_ALL };
                self.stats.subgroup_ops += 1;
                out.push(self.i(code, self.t.bool_, &[sg, a[0][0]])?);
            }
            Op::Ballot => {
                // Wave32 host: the mask's high half (a T5-retargeted wave64 ballot) is 0.
                self.rule(Rule::WaveOp);
                let b = self.ballot(a[0][0])?;
                out.push(match s {
                    Scalar::I32 => b,
                    Scalar::I64 => self.zext64(b)?,
                    _ => return Err(EmitError::Malformed("ballot type".into())),
                });
            }
            Op::ActiveCount => {
                self.rule(Rule::WaveOp);
                self.subgroup(64);
                let sg = self.k32(SCOPE_SUBGROUP);
                let tr = self.konst(Scalar::I1, 1);
                let v4 = self.t.v4u32;
                let bal = self.i(o::GNU_BALLOT, v4, &[sg, tr])?;
                self.stats.subgroup_ops += 2;
                out.push(self.i(o::GNU_BALLOT_BIT_COUNT, self.t.u32_, &[sg, 0, bal])?);
            }
            Op::FirstActiveLane => {
                self.rule(Rule::WaveOp);
                self.subgroup(61);
                let lane = self.lane()?;
                let sg = self.k32(SCOPE_SUBGROUP);
                self.stats.subgroup_ops += 1;
                out.push(self.i(o::GNU_BROADCAST_FIRST, self.t.u32_, &[sg, lane])?);
            }
            Op::LaneId => {
                self.rule(Rule::WaveOp);
                out.push(self.lane()?);
            }
            Op::WaveMax if s == Scalar::I32 => {
                self.rule(Rule::WaveOp);
                self.subgroup(63);
                let sg = self.k32(SCOPE_SUBGROUP);
                self.stats.subgroup_ops += 1;
                out.push(self.i(o::GNU_U_MAX, t, &[sg, 0, a[0][0]])?);
            }
            Op::Derivative { y, coarse } => {
                self.rule(Rule::DerivOp);
                let code = match (*coarse, *y) {
                    (true, false) => o::DPDX_COARSE,
                    (true, true) => o::DPDY_COARSE,
                    (false, false) => o::DPDX_FINE,
                    (false, true) => o::DPDY_FINE,
                };
                let _ = (o::DPDX, o::DPDY);
                each!(|me: &mut Self, e| me.i(code, t, &[el(0, e)]))
            }
            Op::QuadAny => {
                self.rule(Rule::QuadOp);
                self.subgroup(68);
                let sg = self.k32(SCOPE_SUBGROUP);
                let b = self.t.bool_;
                let mut acc = a[0][0];
                let x0 = a[0][0];
                for dir in 0..3u32 {
                    let d = self.k32(dir);
                    let x = self.i(o::GNU_QUAD_SWAP, b, &[sg, x0, d])?;
                    acc = self.i(o::LOGICAL_OR, b, &[acc, x])?;
                    self.stats.subgroup_ops += 1;
                }
                out.push(acc);
            }
            Op::IsHelper => {
                self.reflect.demote = true;
                out.push(self.i(o::IS_HELPER, self.t.bool_, &[])?);
            }
            Op::Barrier => {
                // The reference's barrier mode 11: group sync, group-shared and global UAV
                // memory (device scope).
                self.rule(Rule::BarrierOp);
                let wg = self.k32(SCOPE_WORKGROUP);
                let dev = self.k32(SCOPE_DEVICE);
                let sem = self.k32(0x8 | 0x40 | 0x100);
                self.put(o::CONTROL_BARRIER, &[wg, dev, sem])?;
            }
            Op::Kill => {
                self.rule(Rule::DiscardOp);
                self.reflect.demote = true;
                match a.first() {
                    None => self.put(o::DEMOTE, &[])?,
                    Some(c) => self.cond(c[0], |me| me.put(o::DEMOTE, &[]))?,
                }
            }
            Op::Fence(_) | Op::Message { .. } => {
                // The reference emits nothing for these (cache invalidations; s_sendmsg /
                // s_setreg it drops).
            }
            Op::SysVal(SysVal::Input { reg }) => {
                out = self.input(*reg, i.ty)?;
            }
            Op::Load { .. } | Op::Store { .. } | Op::Atomic { .. } => {
                out = self.memory(i, a)?;
            }
            Op::Fused3(name) if s == Scalar::I32 => {
                need(3)?;
                self.rule(Rule::IArith);
                let name = *name;
                each!(|me: &mut Self, e| {
                    let m31 = me.k32(31);
                    let (x, y, z) = (el(0, e), el(1, e), el(2, e));
                    let sh = |me: &mut Self, v: Id| me.i(o::BITWISE_AND, t, &[v, m31]);
                    match name {
                        "v_lshl_add_u32" => {
                            let k = sh(me, y)?;
                            let r = me.i(o::SHIFT_LEFT_LOGICAL, t, &[x, k])?;
                            me.i(o::I_ADD, t, &[r, z])
                        }
                        "v_add_lshl_u32" => {
                            let r = me.i(o::I_ADD, t, &[x, y])?;
                            let k = sh(me, z)?;
                            me.i(o::SHIFT_LEFT_LOGICAL, t, &[r, k])
                        }
                        "v_lshl_or_b32" => {
                            let k = sh(me, y)?;
                            let r = me.i(o::SHIFT_LEFT_LOGICAL, t, &[x, k])?;
                            me.i(o::BITWISE_OR, t, &[r, z])
                        }
                        "v_and_or_b32" => {
                            let r = me.i(o::BITWISE_AND, t, &[x, y])?;
                            me.i(o::BITWISE_OR, t, &[r, z])
                        }
                        "v_or3_b32" => {
                            let r = me.i(o::BITWISE_OR, t, &[x, y])?;
                            me.i(o::BITWISE_OR, t, &[r, z])
                        }
                        "v_xor3_b32" => {
                            let r = me.i(o::BITWISE_XOR, t, &[x, y])?;
                            me.i(o::BITWISE_XOR, t, &[r, z])
                        }
                        "v_add3_u32" => {
                            let r = me.i(o::I_ADD, t, &[x, y])?;
                            me.i(o::I_ADD, t, &[r, z])
                        }
                        "v_xad_u32" => {
                            let r = me.i(o::BITWISE_XOR, t, &[x, y])?;
                            me.i(o::I_ADD, t, &[r, z])
                        }
                        other => Err(EmitError::Unsupported(other.to_owned())),
                    }
                })
            }
            Op::ReadFirstWhere => {
                // x of the lowest active lane whose cond is set (undefined when none).
                need(2)?;
                self.rule(Rule::WaveOp);
                self.subgroup(64);
                let sg = self.k32(SCOPE_SUBGROUP);
                let v4 = self.t.v4u32;
                let u = self.t.u32_;
                let bal = self.i(o::GNU_BALLOT, v4, &[sg, a[0][0]])?;
                let lsb = self.i(o::GNU_BALLOT_FIND_LSB, u, &[sg, bal])?;
                let m31 = self.k32(31);
                let at = self.i(o::BITWISE_AND, u, &[lsb, m31])?;
                self.stats.subgroup_ops += 2;
                each!(|me: &mut Self, e| {
                    me.stats.subgroup_ops += 1;
                    me.i(o::GNU_BROADCAST, t, &[sg, el(1, e), at])
                });
                // A descriptor dword's title address follows the same lane.
                if let Some(d) = i.dst
                    && let Some(ad) = self.dword_addr(i.args[1], 0, 0)?
                {
                    // As two dwords (64-bit subgroup ops need extended types).
                    let (u64_, u) = (self.t.u64_, self.t.u32_);
                    let lo = self.i(o::U_CONVERT, u, &[ad])?;
                    let k32 = self.k32(32);
                    let h = self.i(o::SHIFT_RIGHT_LOGICAL, u64_, &[ad, k32])?;
                    let hi = self.i(o::U_CONVERT, u, &[h])?;
                    let lo = self.i(o::GNU_BROADCAST, u, &[sg, lo, at])?;
                    let hi = self.i(o::GNU_BROADCAST, u, &[sg, hi, at])?;
                    let lo = self.zext64(lo)?;
                    let hi = self.zext64(hi)?;
                    let hs = self.i(o::SHIFT_LEFT_LOGICAL, u64_, &[hi, k32])?;
                    let r = self.i(o::BITWISE_OR, u64_, &[hs, lo])?;
                    self.addr_of.insert(d.0, r);
                }
            }
            Op::WriteLane => {
                need(3)?;
                self.rule(Rule::WaveOp);
                let lane = self.lane()?;
                let b = self.t.bool_;
                let here = self.i(o::I_EQUAL, b, &[lane, a[1][0]])?;
                each!(|me: &mut Self, e| me.sel(t, here, el(0, e), el(2, e)))
            }
            Op::IMad64 { signed } if s == Scalar::I64 => {
                need(3)?;
                self.rule(Rule::IArith);
                let t64 = t;
                let code = if *signed { o::S_CONVERT } else { o::U_CONVERT };
                let x = self.i(code, t64, &[a[0][0]])?;
                let y = self.i(code, t64, &[a[1][0]])?;
                let p = self.i(o::I_MUL, t64, &[x, y])?;
                out.push(self.i(o::I_ADD, t64, &[p, a[2][0]])?);
            }
            Op::CvtPkRtz => {
                // v_cvt_pkrtz_f16_f32: each f32 to f16 bits rounding toward zero, exactly, in
                // integer code (SPIR-V has no per-op RTZ conversion outside 16-bit stores).
                need(2)?;
                self.rule(Rule::Plumbing);
                let h0 = self.f32_to_f16_rtz(a[0][0])?;
                let h1 = self.f32_to_f16_rtz(a[1][0])?;
                let u = self.t.u32_;
                let k16 = self.k32(16);
                let hi = self.i(o::SHIFT_LEFT_LOGICAL, u, &[h1, k16])?;
                let w = self.i(o::BITWISE_OR, u, &[h0, hi])?;
                out = match i.ty {
                    Ty { scalar: Scalar::I32, lanes: 1 } => vec![w],
                    other => self.bitcast(&[w], Ty::I32, other)?,
                };
            }
            Op::Lanes(sh) => {
                self.rule(Rule::WaveOp);
                let (src, ok, masks, bound) = self.lane_source(*sh, a)?;
                let u = self.t.u32_;
                let sg = self.k32(SCOPE_SUBGROUP);
                self.subgroup(65);
                let old = a.last().unwrap()[0];
                let x = self.as_u32(a[0][0], self.arg_ty(i, 0).scalar)?;
                let got = self.i(o::GNU_SHUFFLE, u, &[sg, x, src])?;
                self.stats.subgroup_ops += 1;
                let zero = self.k32(0);
                let old_u = self.as_u32(old, self.f.ty(*i.args.last().unwrap()).scalar)?;
                let miss = if bound { zero } else { old_u };
                let r = self.sel(u, ok, got, miss)?;
                let r = match masks {
                    Some(m) => self.sel(u, m, r, old_u)?,
                    None => r,
                };
                out.push(self.from_u32(r, s)?);
            }
            Op::DppWrites(sh) => {
                self.rule(Rule::WaveOp);
                let (_, ok, masks, bound) = self.lane_source(*sh, &[])?;
                let b = self.t.bool_;
                let w = if bound { self.konst(Scalar::I1, 1) } else { ok };
                out.push(match masks {
                    Some(m) => self.i(o::LOGICAL_AND, b, &[m, w])?,
                    None => w,
                });
            }
            Op::AlignBit { bytes } if s == Scalar::I32 => {
                // ({a, b} >> shift) low 32 bits; shift = c & 31 (bits) or (c & 3) * 8 (bytes).
                need(3)?;
                self.rule(Rule::IArith);
                let bytes = *bytes;
                let u64_ = self.t.u64_;
                each!(|me: &mut Self, e| {
                    let hi = me.zext64(el(0, e))?;
                    let lo = me.zext64(el(1, e))?;
                    let k32 = me.k32(32);
                    let hs = me.i(o::SHIFT_LEFT_LOGICAL, u64_, &[hi, k32])?;
                    let v = me.i(o::BITWISE_OR, u64_, &[hs, lo])?;
                    let sh = if bytes {
                        let m3 = me.k32(3);
                        let b3 = me.i(o::BITWISE_AND, t, &[el(2, e), m3])?;
                        let k3 = me.k32(3);
                        me.i(o::SHIFT_LEFT_LOGICAL, t, &[b3, k3])?
                    } else {
                        let m31 = me.k32(31);
                        me.i(o::BITWISE_AND, t, &[el(2, e), m31])?
                    };
                    let r = me.i(o::SHIFT_RIGHT_LOGICAL, u64_, &[v, sh])?;
                    me.i(o::U_CONVERT, t, &[r])
                })
            }
            Op::BytePerm if s == Scalar::I32 => {
                // v_perm_b32: byte i of the result by selector byte i of c over {a (bytes 4-7),
                // b (bytes 0-3)}: 0-7 that byte, 8-11 the sign of byte 1/3/5/7 replicated,
                // 12 zero, 13+ 0xff.
                need(3)?;
                self.rule(Rule::IArith);
                let (u64_, b) = (self.t.u64_, self.t.bool_);
                each!(|me: &mut Self, e| {
                    let hi = me.zext64(el(0, e))?;
                    let lo = me.zext64(el(1, e))?;
                    let k32 = me.k32(32);
                    let hs = me.i(o::SHIFT_LEFT_LOGICAL, u64_, &[hi, k32])?;
                    let v = me.i(o::BITWISE_OR, u64_, &[hs, lo])?;
                    let mut acc: Option<Id> = None;
                    for i in 0..4u32 {
                        let k = me.k32(8 * i);
                        let s0 = me.i(o::SHIFT_RIGHT_LOGICAL, t, &[el(2, e), k])?;
                        let ff = me.k32(0xFF);
                        let sel = me.i(o::BITWISE_AND, t, &[s0, ff])?;
                        let m7 = me.k32(7);
                        let s7 = me.i(o::BITWISE_AND, t, &[sel, m7])?;
                        let k3 = me.k32(3);
                        let sh = me.i(o::SHIFT_LEFT_LOGICAL, t, &[s7, k3])?;
                        let x = me.i(o::SHIFT_RIGHT_LOGICAL, u64_, &[v, sh])?;
                        let x = me.i(o::U_CONVERT, t, &[x])?;
                        let pick = me.i(o::BITWISE_AND, t, &[x, ff])?;
                        // sign of byte 2*(sel-8)+1: bit 16*(sel & 3) + 15
                        let k4 = me.k32(4);
                        let s3 = me.i(o::BITWISE_AND, t, &[sel, k3])?;
                        let sb = me.i(o::SHIFT_LEFT_LOGICAL, t, &[s3, k4])?;
                        let k15 = me.k32(15);
                        let bit = me.i(o::I_ADD, t, &[sb, k15])?;
                        let y = me.i(o::SHIFT_RIGHT_LOGICAL, u64_, &[v, bit])?;
                        let y = me.i(o::U_CONVERT, t, &[y])?;
                        let one = me.k32(1);
                        let y1 = me.i(o::BITWISE_AND, t, &[y, one])?;
                        let neg = me.i(o::I_EQUAL, b, &[y1, one])?;
                        let z = me.k32(0);
                        let fill = me.sel(t, neg, ff, z)?;
                        let k8 = me.k32(8);
                        let k12 = me.k32(12);
                        let lt8 = me.i(o::U_LESS_THAN, b, &[sel, k8])?;
                        let lt12 = me.i(o::U_LESS_THAN, b, &[sel, k12])?;
                        let is12 = me.i(o::I_EQUAL, b, &[sel, k12])?;
                        let r = me.sel(t, is12, z, ff)?;
                        let r = me.sel(t, lt12, fill, r)?;
                        let r = me.sel(t, lt8, pick, r)?;
                        let r = if i == 0 { r } else { me.i(o::SHIFT_LEFT_LOGICAL, t, &[r, k])? };
                        acc = Some(match acc {
                            None => r,
                            Some(a) => me.i(o::BITWISE_OR, t, &[a, r])?,
                        });
                    }
                    Ok(acc.unwrap())
                })
            }
            Op::ImageLoad { .. } | Op::ImageStore { .. } | Op::Sample { .. } | Op::Gather { .. } => {
                self.rule(Rule::EnvOp);
                out = self.image(i, a)?;
            }
            Op::CubeId | Op::CubeSc | Op::CubeTc | Op::CubeMa if s == Scalar::F32 => {
                // As lower.rs: major axis z when |z| >= |x| and |z| >= |y|, else y when
                // |y| >= |x|, else x (compares and abs with D3D12's input flush, G5).
                need(3)?;
                self.rule(Rule::EnvOp);
                let (b, f) = (self.t.bool_, self.t.f32_);
                let (x, y, z) = (a[0][0], a[1][0], a[2][0]);
                let ab = |me: &mut Self, v: Id| -> Result<Id> {
                    let w = me.ftz(v, Scalar::F32)?;
                    me.ext(f, g::F_ABS, &[w])
                };
                let (ax, ay, az) = (ab(self, x)?, ab(self, y)?, ab(self, z)?);
                let zx = self.i(o::F_ORD_GREATER_THAN_EQUAL, b, &[az, ax])?;
                let zy = self.i(o::F_ORD_GREATER_THAN_EQUAL, b, &[az, ay])?;
                let zmaj = self.i(o::LOGICAL_AND, b, &[zx, zy])?;
                let ymaj = self.i(o::F_ORD_GREATER_THAN_EQUAL, b, &[ay, ax])?;
                let zero = self.m.constant(f, 0);
                let neg = |me: &mut Self, v: Id| -> Result<Id> {
                    let w = me.ftz(v, Scalar::F32)?;
                    me.i(o::F_ORD_LESS_THAN, b, &[w, zero])
                };
                let minus = |me: &mut Self, v: Id| me.i(o::F_NEGATE, f, &[v]);
                let pick = |me: &mut Self, zv: Id, yv: Id, xv: Id| -> Result<Id> {
                    let t = me.sel(f, ymaj, yv, xv)?;
                    me.sel(f, zmaj, zv, t)
                };
                let r = match i.op {
                    Op::CubeId => {
                        let k = |me: &mut Self, v: f32| me.m.constant(f, v.to_bits());
                        let (nz, ny, nx) = (neg(self, z)?, neg(self, y)?, neg(self, x)?);
                        let (f5, f4, f3, f2, f1, f0) = (k(self, 5.0), k(self, 4.0), k(self, 3.0), k(self, 2.0), k(self, 1.0), k(self, 0.0));
                        let zf = self.sel(f, nz, f5, f4)?;
                        let yf = self.sel(f, ny, f3, f2)?;
                        let xf = self.sel(f, nx, f1, f0)?;
                        pick(self, zf, yf, xf)?
                    }
                    Op::CubeSc => {
                        let (nz, nx) = (neg(self, z)?, neg(self, x)?);
                        let (mx, mz) = (minus(self, x)?, minus(self, z)?);
                        let zf = self.sel(f, nz, mx, x)?;
                        let xf = self.sel(f, nx, z, mz)?;
                        pick(self, zf, x, xf)?
                    }
                    Op::CubeTc => {
                        let ny = neg(self, y)?;
                        let (my, mz) = (minus(self, y)?, minus(self, z)?);
                        let yf = self.sel(f, ny, mz, z)?;
                        pick(self, my, yf, my)?
                    }
                    _ => {
                        let t = pick(self, z, y, x)?;
                        let two = self.m.constant(f, 2.0f32.to_bits());
                        self.farith(o::F_MUL, f, t, two)?
                    }
                };
                out.push(r);
            }
            Op::BvhIntersect { a16: false, b64 } => {
                self.rule(Rule::EnvOp);
                out = self.bvh(i, a, *b64)?;
            }
            Op::Machine(m) => return Err(EmitError::Machine(m.name().unwrap_or("?").to_owned())),
            other => return Err(EmitError::Unsupported(crate::splice::op_name(other).chars().take(60).collect())),
        }
        Ok(out)
    }


    /// Exact f32 → f16 bits, round toward zero, as D3D12's legacy f32tof16 on NVIDIA (G5:
    /// NaN → 0x7fff of either sign, ±inf kept,
    /// finite overflow → ±65504; below the smallest f16 denormal → ±0).
    fn f32_to_f16_rtz(&mut self, x: Id) -> Result<Id> {
        let (u, b) = (self.t.u32_, self.t.bool_);
        let xb = self.i(o::BITCAST, u, &[x])?;
        let k = |me: &mut Self, v: u32| me.k32(v);
        let k16 = k(self, 16);
        let sgn0 = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[xb, k16])?;
        let m8000 = k(self, 0x8000);
        let sign = self.i(o::BITWISE_AND, u, &[sgn0, m8000])?;
        let k23 = k(self, 23);
        let e0 = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[xb, k23])?;
        let ff = k(self, 0xFF);
        let e = self.i(o::BITWISE_AND, u, &[e0, ff])?;
        let mm = k(self, 0x7F_FFFF);
        let m = self.i(o::BITWISE_AND, u, &[xb, mm])?;
        // normal: ((e - 112) << 10) | (m >> 13) for 113 <= e <= 142
        let k112 = k(self, 112);
        let eh = self.i(o::I_SUB, u, &[e, k112])?;
        let k10 = k(self, 10);
        let ehs = self.i(o::SHIFT_LEFT_LOGICAL, u, &[eh, k10])?;
        let k13 = k(self, 13);
        let mh = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[m, k13])?;
        let normal = self.i(o::BITWISE_OR, u, &[ehs, mh])?;
        // denormal: (m | 0x800000) >> (126 - e) for 103 <= e <= 112 (shift 14..23); below → 0
        let imp = k(self, 0x80_0000);
        let full = self.i(o::BITWISE_OR, u, &[m, imp])?;
        let k126 = k(self, 126);
        let shn = self.i(o::I_SUB, u, &[k126, e])?;
        let k31 = k(self, 31);
        let shc = self.ext(u, g::U_MIN, &[shn, k31])?;
        let den = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[full, shc])?;
        let k113 = k(self, 113);
        let is_norm = self.i(o::U_GREATER_THAN_EQUAL, b, &[e, k113])?;
        let mag = self.sel(u, is_norm, normal, den)?;
        let k143 = k(self, 143);
        let over = self.i(o::U_GREATER_THAN_EQUAL, b, &[e, k143])?;
        let max = k(self, 0x7BFF);
        let mag = self.sel(u, over, max, mag)?;
        let k255 = k(self, 255);
        let special = self.i(o::I_EQUAL, b, &[e, k255])?;
        let z = k(self, 0);
        let is_inf = self.i(o::I_EQUAL, b, &[m, z])?;
        let (inf, nan) = (k(self, 0x7C00), k(self, 0x7FFF));
        let mag = self.sel(u, special, inf, mag)?;
        let r = self.i(o::BITWISE_OR, u, &[sign, mag])?;
        // NaN → 0x7fff whatever its sign (windy D3D12, G5: 996 NaN inputs, both signs).
        let not_inf = self.i(o::LOGICAL_NOT, b, &[is_inf])?;
        let is_nan = self.i(o::LOGICAL_AND, b, &[special, not_inf])?;
        self.sel(u, is_nan, nan, r)
    }

    /// For a lane permutation: the source lane, whether it is valid (in range, and
    /// active or fetch-inactive), the DPP row/bank mask test (None when all pass), and
    /// bound_ctrl.
    fn lane_source(&mut self, sh: crate::ir::LaneShuffle, a: &[Vec<Id>]) -> Result<(Id, Id, Option<Id>, bool)> {
        use crate::ir::LaneShuffle as L;
        let (u, b) = (self.t.u32_, self.t.bool_);
        let lane = self.lane()?;
        let k = |me: &mut Self, v: u32| me.k32(v);
        let tr = self.konst(Scalar::I1, 1);
        let (src, in_range, fi, bound, masks) = match sh {
            L::Dpp { ctrl, row_mask, bank_mask, bound_ctrl, fi } => {
                let c = u32::from(ctrl);
                let m15 = k(self, 15);
                let li = self.i(o::BITWISE_AND, u, &[lane, m15])?;
                let not15 = k(self, !15);
                let row = self.i(o::BITWISE_AND, u, &[lane, not15])?;
                let (src, ok) = match c {
                    0x000..=0x0FF => {
                        let m3 = k(self, 3);
                        let q = self.i(o::BITWISE_AND, u, &[lane, m3])?;
                        let k1 = k(self, 1);
                        let sh2 = self.i(o::SHIFT_LEFT_LOGICAL, u, &[q, k1])?;
                        let cc = k(self, c);
                        let sel = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[cc, sh2])?;
                        let s3 = self.i(o::BITWISE_AND, u, &[sel, m3])?;
                        let n3 = k(self, !3);
                        let base = self.i(o::BITWISE_AND, u, &[lane, n3])?;
                        (self.i(o::BITWISE_OR, u, &[base, s3])?, tr)
                    }
                    0x101..=0x10F | 0x111..=0x11F => {
                        let n = k(self, c & 15);
                        if c < 0x110 {
                            let t = self.i(o::I_ADD, u, &[li, n])?;
                            let k16 = k(self, 16);
                            let ok = self.i(o::U_LESS_THAN, b, &[t, k16])?;
                            (self.i(o::I_ADD, u, &[lane, n])?, ok)
                        } else {
                            let ok = self.i(o::U_GREATER_THAN_EQUAL, b, &[li, n])?;
                            (self.i(o::I_SUB, u, &[lane, n])?, ok)
                        }
                    }
                    0x121..=0x12F => {
                        let n = k(self, c & 15);
                        let t = self.i(o::I_SUB, u, &[li, n])?;
                        let t = self.i(o::BITWISE_AND, u, &[t, m15])?;
                        (self.i(o::BITWISE_OR, u, &[row, t])?, tr)
                    }
                    0x140 => {
                        let t = self.i(o::I_SUB, u, &[m15, li])?;
                        (self.i(o::BITWISE_OR, u, &[row, t])?, tr)
                    }
                    0x141 => {
                        let m7 = k(self, 7);
                        let n7 = k(self, !7);
                        let l7 = self.i(o::BITWISE_AND, u, &[lane, m7])?;
                        let t = self.i(o::I_SUB, u, &[m7, l7])?;
                        let base = self.i(o::BITWISE_AND, u, &[lane, n7])?;
                        (self.i(o::BITWISE_OR, u, &[base, t])?, tr)
                    }
                    0x150..=0x15F => {
                        let n = k(self, c & 15);
                        (self.i(o::BITWISE_OR, u, &[row, n])?, tr)
                    }
                    0x160..=0x16F => {
                        let n = k(self, c & 15);
                        let t = self.i(o::BITWISE_XOR, u, &[li, n])?;
                        (self.i(o::BITWISE_OR, u, &[row, t])?, tr)
                    }
                    _ => return Err(EmitError::Unsupported(format!("dpp ctrl {c:#x}"))),
                };
                let masks = if row_mask & 3 == 3 && bank_mask == 0xF {
                    None
                } else {
                    let k4 = k(self, 4);
                    let r = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[lane, k4])?;
                    let rm = k(self, u32::from(row_mask));
                    let rb = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[rm, r])?;
                    let k2 = k(self, 2);
                    let bk0 = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[lane, k2])?;
                    let m3 = k(self, 3);
                    let bk = self.i(o::BITWISE_AND, u, &[bk0, m3])?;
                    let bm = k(self, u32::from(bank_mask));
                    let bb = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[bm, bk])?;
                    let both = self.i(o::BITWISE_AND, u, &[rb, bb])?;
                    let one = k(self, 1);
                    let bit = self.i(o::BITWISE_AND, u, &[both, one])?;
                    Some(self.i(o::I_EQUAL, b, &[bit, one])?)
                };
                (src, ok, fi, bound_ctrl, masks)
            }
            L::Dpp8 { sel, fi } => {
                let m7 = k(self, 7);
                let l7 = self.i(o::BITWISE_AND, u, &[lane, m7])?;
                let k3 = k(self, 3);
                let sh3 = self.i(o::I_MUL, u, &[l7, k3])?;
                let sl = k(self, sel);
                let s0 = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[sl, sh3])?;
                let s7 = self.i(o::BITWISE_AND, u, &[s0, m7])?;
                let n7 = k(self, !7);
                let base = self.i(o::BITWISE_AND, u, &[lane, n7])?;
                (self.i(o::BITWISE_OR, u, &[base, s7])?, tr, fi, false, None)
            }
            L::Swizzle { pattern } => {
                let p = u32::from(pattern);
                let src = if p & 0x8000 != 0 {
                    let m3 = k(self, 3);
                    let q = self.i(o::BITWISE_AND, u, &[lane, m3])?;
                    let k1 = k(self, 1);
                    let sh2 = self.i(o::SHIFT_LEFT_LOGICAL, u, &[q, k1])?;
                    let pp = k(self, p & 0xFF);
                    let s0 = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[pp, sh2])?;
                    let s3 = self.i(o::BITWISE_AND, u, &[s0, m3])?;
                    let n3 = k(self, !3);
                    let base = self.i(o::BITWISE_AND, u, &[lane, n3])?;
                    self.i(o::BITWISE_OR, u, &[base, s3])?
                } else {
                    let (and, or, xor) = (p & 0x1F, (p >> 5) & 0x1F, (p >> 10) & 0x1F);
                    let ka = k(self, and | !0x1F);
                    let x = self.i(o::BITWISE_AND, u, &[lane, ka])?;
                    let ko = k(self, or);
                    let x = self.i(o::BITWISE_OR, u, &[x, ko])?;
                    let kx = k(self, xor);
                    self.i(o::BITWISE_XOR, u, &[x, kx])?
                };
                (src, tr, false, false, None)
            }
            L::Permute { backward: true } => {
                if a.len() < 3 {
                    return Err(EmitError::Malformed("bpermute args".into()));
                }
                let k2 = k(self, 2);
                let s0 = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[a[1][0], k2])?;
                let m31 = k(self, 31);
                (self.i(o::BITWISE_AND, u, &[s0, m31])?, tr, false, false, None)
            }
            L::Permlane16 { x, fi, bound_ctrl } => {
                // Lane i of a row of 16 reads lane nibble (i & 15) of {s2, s1} (s1: lanes 0-7),
                // from its own row or (x16) the other one.
                if a.len() < 4 {
                    return Err(EmitError::Malformed("permlane args".into()));
                }
                let m15 = k(self, 15);
                let li = self.i(o::BITWISE_AND, u, &[lane, m15])?;
                let k8 = k(self, 8);
                let hi = self.i(o::U_GREATER_THAN_EQUAL, b, &[li, k8])?;
                let sel = self.sel(u, hi, a[2][0], a[1][0])?;
                let m7 = k(self, 7);
                let l7 = self.i(o::BITWISE_AND, u, &[li, m7])?;
                let k2 = k(self, 2);
                let sh = self.i(o::SHIFT_LEFT_LOGICAL, u, &[l7, k2])?;
                let n0 = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[sel, sh])?;
                let nib = self.i(o::BITWISE_AND, u, &[n0, m15])?;
                let k16 = k(self, 16);
                let row = self.i(o::BITWISE_AND, u, &[lane, k16])?;
                let row = if x { self.i(o::BITWISE_XOR, u, &[row, k16])? } else { row };
                (self.i(o::BITWISE_OR, u, &[row, nib])?, tr, fi, bound_ctrl, None)
            }
            other => return Err(EmitError::Unsupported(format!("lanes {other:?}"))),
        };
        // Active source (EXEC): ballot of the running lanes.
        let ok = if fi {
            in_range
        } else {
            let all = self.ballot(tr)?;
            let m31 = k(self, 31);
            let sc = self.i(o::BITWISE_AND, u, &[src, m31])?;
            let sb = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[all, sc])?;
            let one = k(self, 1);
            let bit = self.i(o::BITWISE_AND, u, &[sb, one])?;
            let act = self.i(o::I_EQUAL, b, &[bit, one])?;
            let k32 = k(self, 32);
            let lt = self.i(o::U_LESS_THAN, b, &[src, k32])?;
            let act = self.i(o::LOGICAL_AND, b, &[act, lt])?;
            self.i(o::LOGICAL_AND, b, &[in_range, act])?
        };
        let m31 = k(self, 31);
        let src = self.i(o::BITWISE_AND, u, &[src, m31])?;
        Ok((src, ok, masks, bound))
    }

    /// `v_cmp_class_f32`: whether `x`'s class (on its raw bits) is in mask `m` (ISA bit
    /// order: sNaN, qNaN, -inf, -normal, -denorm, -0, +0, +denorm, +normal, +inf).
    fn class_test(&mut self, x: Id, s: Scalar, m: Id) -> Result<Id> {
        if s != Scalar::F32 {
            return Err(EmitError::Unsupported("class of non-f32".into()));
        }
        let (u, b) = (self.t.u32_, self.t.bool_);
        let bits = self.i(o::BITCAST, u, &[x])?;
        let k = |me: &mut Self, v: u32| me.k32(v);
        let em = k(self, 0x7F80_0000);
        let mm = k(self, 0x007F_FFFF);
        let e = self.i(o::BITWISE_AND, u, &[bits, em])?;
        let man = self.i(o::BITWISE_AND, u, &[bits, mm])?;
        let z = k(self, 0);
        let e_max = self.i(o::I_EQUAL, b, &[e, em])?;
        let e_zero = self.i(o::I_EQUAL, b, &[e, z])?;
        let m_zero = self.i(o::I_EQUAL, b, &[man, z])?;
        let qb = k(self, 0x0040_0000);
        let q = self.i(o::BITWISE_AND, u, &[bits, qb])?;
        let quiet = self.i(o::I_NOT_EQUAL, b, &[q, z])?;
        let k31 = k(self, 31);
        let sign = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[bits, k31])?;
        let neg = self.i(o::I_NOT_EQUAL, b, &[sign, z])?;
        // Class index for each case, negative and positive side.
        let c = |me: &mut Self, ni: u32, pi: u32| -> Result<Id> {
            let (a, bb) = (me.k32(ni), me.k32(pi));
            me.sel(u, neg, a, bb)
        };
        let normal = c(self, 3, 8)?;
        let zero_c = c(self, 5, 6)?;
        let den_c = c(self, 4, 7)?;
        let inf_c = c(self, 2, 9)?;
        let (sn, qn) = (k(self, 0), k(self, 1));
        let nan_c = self.sel(u, quiet, qn, sn)?;
        let small = self.sel(u, m_zero, zero_c, den_c)?;
        let big = self.sel(u, m_zero, inf_c, nan_c)?;
        let idx = self.sel(u, e_zero, small, normal)?;
        let idx = self.sel(u, e_max, big, idx)?;
        let sh = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[m, idx])?;
        let one = k(self, 1);
        let bit = self.i(o::BITWISE_AND, u, &[sh, one])?;
        self.i(o::I_EQUAL, b, &[bit, one])
    }

    /// `x == 0` with D3D12's denormal flush: `|x| < FLT_MIN` for f32 (no flush needed).
    fn is_zero_ftz(&mut self, x: Id, s: Scalar) -> Result<Id> {
        let b = self.t.bool_;
        if s != Scalar::F32 || !self.opts.flush_denormal_inputs {
            let z = self.konst(s, 0);
            return self.i(o::F_ORD_EQUAL, b, &[x, z]);
        }
        let key = (self.cur.unwrap_or(usize::MAX), x, 1u8);
        if let Some(&v) = self.memo.get(&key) {
            return Ok(v);
        }
        let f = self.t.f32_;
        let ax = self.ext(f, g::F_ABS, &[x])?;
        let min = self.m.constant(f, 0x0080_0000);
        let r = self.i(o::F_ORD_LESS_THAN, b, &[ax, min])?;
        self.memo.insert(key, r);
        Ok(r)
    }

    /// A denormal f32 to a zero of its sign (integer code: exponent field 0 → sign only).
    fn ftz(&mut self, x: Id, s: Scalar) -> Result<Id> {
        if s != Scalar::F32 || !self.opts.flush_denormal_inputs || self.opts.fp32_denorm == Fp32Denorm::FlushToZero {
            return Ok(x);
        }
        let key = (self.cur.unwrap_or(usize::MAX), x, 0u8);
        if let Some(&v) = self.memo.get(&key) {
            return Ok(v);
        }
        self.stats.flushes += 1;
        let (u, b, f) = (self.t.u32_, self.t.bool_, self.t.f32_);
        let xb = self.i(o::BITCAST, u, &[x])?;
        let em = self.k32(0x7F80_0000);
        let e = self.i(o::BITWISE_AND, u, &[xb, em])?;
        let z = self.k32(0);
        let den = self.i(o::I_EQUAL, b, &[e, z])?;
        let sm = self.k32(0x8000_0000);
        let sg = self.i(o::BITWISE_AND, u, &[xb, sm])?;
        let r = self.sel(u, den, sg, xb)?;
        let r = self.i(o::BITCAST, f, &[r])?;
        self.memo.insert(key, r);
        Ok(r)
    }

    fn const_of(&self, v: V, e: usize) -> Option<u64> {
        // Constants are emitted on first use only through Op::Const; find its definition.
        self.f.insts().into_iter().find(|i| i.dst == Some(v)).and_then(|i| match &i.op {
            Op::Const(b) => b.get(e).or(b.first()).copied(),
            _ => None,
        })
    }

    fn low24(&mut self, x: Id, signed: bool) -> Result<Id> {
        let t = self.t.u32_;
        let k8 = self.k32(8);
        let l = self.i(o::SHIFT_LEFT_LOGICAL, t, &[x, k8])?;
        self.i(if signed { o::SHIFT_RIGHT_ARITHMETIC } else { o::SHIFT_RIGHT_LOGICAL }, t, &[l, k8])
    }

    fn subgroup(&mut self, cap: u32) {
        self.m.capability(61);
        self.m.capability(cap);
        self.reflect.required_subgroup = Some(32);
    }

    fn lane(&mut self) -> Result<Id> {
        self.subgroup(61);
        let lane = self.in_lane;
        self.i(o::LOAD, self.t.u32_, &[lane])
    }

    fn ballot(&mut self, c: Id) -> Result<Id> {
        self.subgroup(64);
        let sg = self.k32(SCOPE_SUBGROUP);
        let v4 = self.t.v4u32;
        let b = self.i(o::GNU_BALLOT, v4, &[sg, c])?;
        self.stats.subgroup_ops += 1;
        self.i(o::COMPOSITE_EXTRACT, self.t.u32_, &[b, 0])
    }

    /// `if (c) { body }` as its own selection construct.
    fn cond(&mut self, c: Id, body: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        let (tb, join) = (self.new_block(), self.new_block());
        let (tl, jl) = (self.blocks[tb].label, self.blocks[join].label);
        self.terminate(Some((o::SELECTION_MERGE, vec![jl, 0])), o::BRANCH_CONDITIONAL, &[c, tl, jl]);
        self.enter(tb);
        body(self)?;
        self.terminate(None, o::BRANCH, &[jl]);
        self.enter(join);
        Ok(())
    }

    /// `c ? load(...) : 0` with the load only on the taken path, as a phi.
    fn cond_value(&mut self, c: Id, ty: Id, body: impl FnOnce(&mut Self) -> Result<Id>) -> Result<Id> {
        let from = self.blk()?;
        let from_l = self.blocks[from].label;
        let (tb, join) = (self.new_block(), self.new_block());
        let (tl, jl) = (self.blocks[tb].label, self.blocks[join].label);
        self.terminate(Some((o::SELECTION_MERGE, vec![jl, 0])), o::BRANCH_CONDITIONAL, &[c, tl, jl]);
        self.enter(tb);
        let v = body(self)?;
        let end = self.blk()?;
        let end_l = self.blocks[end].label;
        self.terminate(None, o::BRANCH, &[jl]);
        self.enter(join);
        let z = self.m.constant_null(ty);
        Ok(self.phi(join, ty, vec![(v, end_l), (z, from_l)]))
    }

    // ---- inputs ----

    fn va_base(&mut self) -> Result<Id> {
        if let Some(v) = self.va_base {
            return Ok(v);
        }
        // Loaded once at the top of the entry block.
        let id = self.m.id();
        let at = self.m.id();
        let zero = self.k32(0);
        let (p64, u64_, push) = (self.push_u64, self.t.u64_, self.push);
        let mut b = Body::default();
        b.put(o::ACCESS_CHAIN, &[p64, at, push, zero]);
        b.put(o::LOAD, &[u64_, id, at]);
        let mut code = b.code;
        code.extend_from_slice(&self.blocks[0].code.code);
        self.blocks[0].code.code = code;
        self.va_base = Some(id);
        Ok(id)
    }

    fn input(&mut self, reg: Reg, ty: Ty) -> Result<Vec<Id>> {
        let u = self.t.u32_;
        let st = self.setup;
        let v = match reg {
            Reg::S(s) if s < st.user_sgprs => {
                let (pu, push) = (self.push_u32, self.push);
                let four = self.k32(4);
                let k = self.k32(u32::from(s));
                let at = self.i(o::ACCESS_CHAIN, pu, &[push, four, k])?;
                self.i(o::LOAD, u, &[at])?
            }
            Reg::S(s) if st.group_ids.contains(&Some(s)) => {
                let c = st.group_ids.iter().position(|&x| x == Some(s)).unwrap() as u32;
                let (v3, wg) = (self.t.v3u32, self.in_wg);
                let w = self.i(o::LOAD, v3, &[wg])?;
                self.i(o::COMPOSITE_EXTRACT, u, &[w, c])?
            }
            Reg::V(r) if r < st.thread_id_vgprs => {
                let (v3, li) = (self.t.v3u32, self.in_local);
                let w = self.i(o::LOAD, v3, &[li])?;
                self.i(o::COMPOSITE_EXTRACT, u, &[w, u32::from(r)])?
            }
            Reg::S(126) => {
                // exec_lo on entry: every lane of the wave (full subgroups).
                let tr = self.konst(Scalar::I1, 1);
                self.ballot(tr)?
            }
            Reg::S(127) => self.k32(0),
            Reg::V(r) if st.synthetic => {
                let lane = self.lane()?;
                let (a, b) = (self.k32(0x0100_0193), self.k32((u32::from(r) + 1).wrapping_mul(0x9E37_79B9)));
                let x = self.i(o::I_MUL, u, &[lane, a])?;
                self.i(o::I_ADD, u, &[x, b])?
            }
            Reg::S(r) if st.synthetic => self.k32((u32::from(r) + 1).wrapping_mul(0x85EB_CA6B)),
            // As today's lowering (`lower.rs` inputs): VGPRs nobody set, SGPRs above the
            // ones the hardware initializes, and parked scalar lanes read zero.
            Reg::V(_) => self.k32(0),
            Reg::S(n) if (n <= 105 && n >= st.initialized_sgprs) || n >= larp_shader::ir::PARKED => self.k32(0),
            other => return Err(EmitError::Env(format!("input {other:?}"))),
        };
        match ty {
            Ty { scalar: Scalar::I32, lanes: 1 } => Ok(vec![v]),
            Ty { scalar: Scalar::F32, lanes: 1 } => Ok(vec![self.i(o::BITCAST, self.t.f32_, &[v])?]),
            other => Err(EmitError::Env(format!("input {reg:?} as {other}"))),
        }
    }

    // ---- memory ----

    fn zext64(&mut self, x: Id) -> Result<Id> {
        let t = self.t.u64_;
        self.i(o::U_CONVERT, t, &[x])
    }

    fn add64(&mut self, a: Id, b: Id) -> Result<Id> {
        let t = self.t.u64_;
        self.i(o::I_ADD, t, &[a, b])
    }

    /// Device pointer to a dword at title address `addr` (u64).
    fn title_ptr(&mut self, addr: Id) -> Result<Id> {
        self.m.capability(5347);
        let va = self.va_base()?;
        let d = self.add64(addr, va)?;
        let p = self.t.psb_u32;
        self.stats.pointer_accesses += 1;
        self.i(o::CONVERT_U_TO_PTR, p, &[d])
    }

    fn load_dword(&mut self, addr: Id) -> Result<Id> {
        let p = self.title_ptr(addr)?;
        let u = self.t.u32_;
        self.i(o::LOAD, u, &[p, MEM_ALIGNED, 4])
    }

    fn store_dword(&mut self, addr: Id, v: Id) -> Result<()> {
        let p = self.title_ptr(addr)?;
        self.put(o::STORE, &[p, v, MEM_ALIGNED, 4])
    }

    fn as_u32(&mut self, x: Id, s: Scalar) -> Result<Id> {
        match s {
            Scalar::I32 => Ok(x),
            Scalar::F32 => self.i(o::BITCAST, self.t.u32_, &[x]),
            _ => Err(EmitError::Unsupported(format!("memory data {s:?}"))),
        }
    }

    fn from_u32(&mut self, x: Id, s: Scalar) -> Result<Id> {
        match s {
            Scalar::I32 => Ok(x),
            Scalar::F32 => self.i(o::BITCAST, self.t.f32_, &[x]),
            _ => Err(EmitError::Unsupported(format!("memory data {s:?}"))),
        }
    }

    /// The 48-bit base of a buffer descriptor, its stride and its record count.
    fn vsharp(&mut self, d: &[Id]) -> Result<(Id, Id, Id)> {
        let u = self.t.u32_;
        let ffff = self.k32(0xFFFF);
        let hi = self.i(o::BITWISE_AND, u, &[d[1], ffff])?;
        let lo64 = self.zext64(d[0])?;
        let hi64 = self.zext64(hi)?;
        let k32 = self.k32(32);
        let hs = self.i(o::SHIFT_LEFT_LOGICAL, self.t.u64_, &[hi64, k32])?;
        let base = self.i(o::BITWISE_OR, self.t.u64_, &[lo64, hs])?;
        let k16 = self.k32(16);
        let st = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[d[1], k16])?;
        let m = self.k32(0x3FFF);
        let stride = self.i(o::BITWISE_AND, u, &[st, m])?;
        Ok((base, stride, d[2]))
    }

    fn memory(&mut self, i: &Inst, a: &[Vec<Id>]) -> Result<Vec<Id>> {
        self.rule(Rule::EnvOp);
        let (space, name, addr) = match &i.op {
            Op::Load { space: Space::Buffer, name, format: Some(fmt), .. } if name.starts_with("tbuffer_load_format_") => {
                return self.tbuffer_load(i, a, *fmt);
            }
            Op::Load { space, name, addr, format: None, .. }
            | Op::Store { space, name, addr, format: None, .. }
            | Op::Atomic { space, name, addr, .. } => (*space, *name, *addr),
            _ => return Err(EmitError::Env(format!("typed {}", crate::splice::op_name(&i.op)))),
        };
        let store = matches!(i.op, Op::Store { .. });
        let atomic = matches!(i.op, Op::Atomic { .. });
        let u = self.t.u32_;
        let b = self.t.bool_;
        let n = if store || atomic {
            usize::from(self.f.ty(*i.args.last().unwrap()).lanes.max(1))
        } else {
            usize::from(i.ty.lanes.max(1))
        };
        if (name.contains("byte") || name.contains("short")) || (atomic && n != 1) {
            return Err(EmitError::Env(format!("sub-dword or wide {name}")));
        }
        let data_s = if store || atomic { self.f.ty(*i.args.last().unwrap()).scalar } else { i.ty.scalar };
        match space {
            Space::ScalarGlobal | Space::Global => {
                // title address = base (+ zero-extended vgpr offset with saddr) + signed imm
                // (+ soffset for s_load); s_load ignores the low two bits.
                let base = a[0][0];
                let mut at = base;
                let extra_end = if store || atomic { a.len() - 1 } else { a.len() };
                for x in &a[1..extra_end] {
                    let z = self.zext64(x[0])?;
                    at = self.add64(at, z)?;
                }
                let imm = self.k64(i64::from(addr.offset) as u64);
                at = self.add64(at, imm)?;
                if space == Space::ScalarGlobal {
                    let m = self.k64(!3);
                    at = self.i(o::BITWISE_AND, self.t.u64_, &[at, m])?;
                }
                if atomic {
                    let p = self.title_ptr(at)?;
                    return self.atomic(i, p, a);
                }
                if space == Space::ScalarGlobal
                    && let Some(d) = i.dst
                {
                    self.load_addr.insert(d.0, at);
                    if self.esc.contains(&d.0) {
                        self.defs.insert(VAL_KEY | SHADOW_KEY | u64::from(d.0), vec![at]);
                    }
                }
                let mut out = Vec::new();
                for k in 0..n {
                    let ak = if k == 0 {
                        at
                    } else {
                        let d = self.k64(4 * k as u64);
                        self.add64(at, d)?
                    };
                    if store {
                        let v = a.last().unwrap()[k];
                        let v = self.as_u32(v, data_s)?;
                        self.store_dword(ak, v)?;
                    } else {
                        let w = self.load_dword(ak)?;
                        out.push(self.from_u32(w, data_s)?);
                    }
                }
                Ok(out)
            }
            Space::ScalarBuffer | Space::Buffer => {
                let d = &a[0];
                let (base, stride, num) = self.vsharp(d)?;
                let z = self.k32(0);
                let raw = self.i(o::I_EQUAL, b, &[stride, z])?;
                let imm = self.k32(addr.offset as u32);
                let (off, index) = if space == Space::ScalarBuffer {
                    let so = a[1][0];
                    let o0 = self.i(o::I_ADD, u, &[so, imm])?;
                    let m = self.k32(!3);
                    (self.i(o::BITWISE_AND, u, &[o0, m])?, None)
                } else {
                    let mut k = 1;
                    let index = if addr.idxen {
                        k += 1;
                        Some(a[1][0])
                    } else {
                        None
                    };
                    let voff = if addr.offen {
                        k += 1;
                        a[k - 1][0]
                    } else {
                        z
                    };
                    let so = a[k][0];
                    let o0 = self.i(o::I_ADD, u, &[voff, so])?;
                    (self.i(o::I_ADD, u, &[o0, imm])?, index)
                };
                // Range: raw (stride 0) by bytes against num_records (scalar loads: also
                // records × stride when strided); structured by index < num_records.
                let limit = if space == Space::ScalarBuffer {
                    let bytes = self.i(o::I_MUL, u, &[num, stride])?;
                    self.sel(u, raw, num, bytes)?
                } else {
                    num
                };
                let (total, idx_ok) = match index {
                    Some(ix) => {
                        let e = self.i(o::I_MUL, u, &[ix, stride])?;
                        let e64 = self.zext64(e)?;
                        let o64 = self.zext64(off)?;
                        (self.add64(e64, o64)?, Some(self.i(o::U_LESS_THAN, b, &[ix, num])?))
                    }
                    None => (self.zext64(off)?, None),
                };
                let at = self.add64(base, total)?;
                let bytes = self.k32(4 * n as u32);
                let end = self.i(o::I_ADD, u, &[off, bytes])?;
                let fits = self.i(o::U_LESS_THAN_EQUAL, b, &[end, limit])?;
                let ok = match idx_ok {
                    Some(ix) if space == Space::Buffer => self.sel(b, raw, fits, ix)?,
                    _ => fits,
                };
                if atomic {
                    let ty = self.sty(i.ty.scalar);
                    if i.dst.is_some() {
                        let r = self.cond_value(ok, ty, |me| {
                            let p = me.title_ptr(at)?;
                            Ok(me.atomic(i, p, a)?[0])
                        })?;
                        return Ok(vec![r]);
                    }
                    self.cond(ok, |me| {
                        let p = me.title_ptr(at)?;
                        me.atomic(i, p, a).map(|_| ())
                    })?;
                    return Ok(vec![]);
                }
                if store {
                    let vals: Vec<Id> = a.last().unwrap().clone();
                    self.cond(ok, |me| {
                        for (k, &v) in vals.iter().enumerate() {
                            let ak = if k == 0 {
                                at
                            } else {
                                let d = me.k64(4 * k as u64);
                                me.add64(at, d)?
                            };
                            let v = me.as_u32(v, data_s)?;
                            me.store_dword(ak, v)?;
                        }
                        Ok(())
                    })?;
                    return Ok(vec![]);
                }
                let mut out = Vec::new();
                for k in 0..n {
                    let w = self.cond_value(ok, u, |me| {
                        let ak = if k == 0 {
                            at
                        } else {
                            let d = me.k64(4 * k as u64);
                            me.add64(at, d)?
                        };
                        me.load_dword(ak)
                    })?;
                    out.push(self.from_u32(w, data_s)?);
                }
                Ok(out)
            }
            Space::Lds => {
                let (var, ptr, dwords) = self.lds.ok_or_else(|| EmitError::Env("LDS without a size".into()))?;
                let two = name.contains("2st64") || name.contains("read2") || name.contains("write2");
                if two {
                    return Err(EmitError::Env(name.to_string()));
                }
                let k2 = self.k32(2);
                let imm = self.k32(addr.offset as u32);
                let byte = self.i(o::I_ADD, u, &[a[0][0], imm])?;
                let first = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[byte, k2])?;
                let lim = self.k32(dwords);
                if atomic {
                    let ok = self.i(o::U_LESS_THAN, b, &[first, lim])?;
                    let ty = self.sty(i.ty.scalar);
                    let r = self.cond_value(ok, if i.dst.is_some() { ty } else { u }, |me| {
                        let p = me.i(o::ACCESS_CHAIN, ptr, &[var, first])?;
                        let r = me.atomic_wg(i, p, a)?;
                        Ok(r.first().copied().unwrap_or_else(|| me.m.constant_null(u)))
                    })?;
                    return Ok(if i.dst.is_some() { vec![r] } else { vec![] });
                }
                let mut out = Vec::new();
                for k in 0..n {
                    let kk = self.k32(k as u32);
                    let ix = self.i(o::I_ADD, u, &[first, kk])?;
                    let ok = self.i(o::U_LESS_THAN, b, &[ix, lim])?;
                    if store {
                        let v = a.last().unwrap()[k];
                        let v = self.as_u32(v, data_s)?;
                        self.cond(ok, |me| {
                            let p = me.i(o::ACCESS_CHAIN, ptr, &[var, ix])?;
                            me.put(o::STORE, &[p, v])
                        })?;
                    } else {
                        let w = self.cond_value(ok, u, |me| {
                            let p = me.i(o::ACCESS_CHAIN, ptr, &[var, ix])?;
                            me.i(o::LOAD, u, &[p])
                        })?;
                        out.push(self.from_u32(w, data_s)?);
                    }
                }
                Ok(out)
            }
            Space::Scratch | Space::Gds => Err(EmitError::Env(format!("{space:?}"))),
        }
    }

    fn atomic_code(op: AtomicOp) -> Option<u16> {
        Some(match op {
            AtomicOp::Swap => o::ATOMIC_EXCHANGE,
            AtomicOp::Add => o::ATOMIC_I_ADD,
            AtomicOp::Sub => o::ATOMIC_I_SUB,
            AtomicOp::SMin => o::ATOMIC_S_MIN,
            AtomicOp::UMin => o::ATOMIC_U_MIN,
            AtomicOp::SMax => o::ATOMIC_S_MAX,
            AtomicOp::UMax => o::ATOMIC_U_MAX,
            AtomicOp::And => o::ATOMIC_AND,
            AtomicOp::Or => o::ATOMIC_OR,
            AtomicOp::Xor => o::ATOMIC_XOR,
            _ => return None,
        })
    }

    fn atomic_at(&mut self, i: &Inst, p: Id, a: &[Vec<Id>], scope: u32) -> Result<Vec<Id>> {
        let Op::Atomic { op, .. } = i.op else { unreachable!() };
        let u = self.t.u32_;
        let sc = self.k32(scope);
        let sem = self.k32(0);
        let data = a.last().unwrap()[0];
        let r = if op == AtomicOp::CmpSwap {
            // ISA data = {src, cmp}.
            let d = a.last().unwrap();
            if d.len() < 2 {
                return Err(EmitError::Malformed("cmpswap data".into()));
            }
            self.i(o::ATOMIC_COMPARE_EXCHANGE, u, &[p, sc, sem, sem, d[0], d[1]])?
        } else {
            let code = Self::atomic_code(op).ok_or_else(|| EmitError::Env(format!("atomic {op:?}")))?;
            self.i(code, u, &[p, sc, sem, data])?
        };
        Ok(if i.dst.is_some() { vec![r] } else { vec![] })
    }

    fn atomic(&mut self, i: &Inst, p: Id, a: &[Vec<Id>]) -> Result<Vec<Id>> {
        self.atomic_at(i, p, a, SCOPE_DEVICE)
    }

    fn atomic_wg(&mut self, i: &Inst, p: Id, a: &[Vec<Id>]) -> Result<Vec<Id>> {
        self.atomic_at(i, p, a, SCOPE_WORKGROUP)
    }

    /// ISA float → int: NaN → 0, saturating (the reference's selects).
    fn ftoi(&mut self, x: Id, signed: bool) -> Result<Id> {
        let (u, f, b) = (self.t.u32_, self.t.f32_, self.t.bool_);
        if signed {
            let r = self.i(o::CONVERT_F_TO_S, u, &[x])?;
            let hi = self.m.constant(f, 2_147_483_648.0f32.to_bits());
            let lo = self.m.constant(f, (-2_147_483_648.0f32).to_bits());
            let over = self.i(o::F_ORD_GREATER_THAN_EQUAL, b, &[x, hi])?;
            let under = self.i(o::F_ORD_LESS_THAN, b, &[x, lo])?;
            let nan = self.i(156, b, &[x])?;
            let (max, min, zero) = (self.k32(i32::MAX as u32), self.k32(i32::MIN as u32), self.k32(0));
            let r = self.sel(u, over, max, r)?;
            let r = self.sel(u, under, min, r)?;
            self.sel(u, nan, zero, r)
        } else {
            let r = self.i(o::CONVERT_F_TO_U, u, &[x])?;
            let hi = self.m.constant(f, 4_294_967_296.0f32.to_bits());
            let m1 = self.m.constant(f, (-1.0f32).to_bits());
            let over = self.i(o::F_ORD_GREATER_THAN_EQUAL, b, &[x, hi])?;
            let under = self.i(o::F_UNORD_LESS_THAN_EQUAL, b, &[x, m1])?;
            let (max, zero) = (self.k32(u32::MAX), self.k32(0));
            let r = self.sel(u, over, max, r)?;
            self.sel(u, under, zero, r)
        }
    }

    fn bitcast(&mut self, src: &[Id], from: Ty, to: Ty) -> Result<Vec<Id>> {
        if from.bits() != to.bits() {
            return Err(EmitError::Malformed(format!("bitcast {from} -> {to}")));
        }
        let tt = self.sty(to.scalar);
        if from.scalar.bits() == to.scalar.bits() {
            let mut out = Vec::new();
            for &v in src {
                out.push(if from.scalar == to.scalar { v } else { self.i(o::BITCAST, tt, &[v])? });
            }
            return Ok(out);
        }
        // Through integers: narrow parts packed low first.
        let (fb, tb) = (from.scalar.bits(), to.scalar.bits());
        let ity = |me: &mut Self, bits: u32| me.sty(int_of(bits));
        let mut out = Vec::new();
        if fb < tb {
            let per = (tb / fb) as usize;
            let wide = ity(self, tb);
            let narrow = ity(self, fb);
            for chunk in src.chunks(per) {
                let mut acc: Option<Id> = None;
                for (k, &v) in chunk.iter().enumerate() {
                    let vi = if from.scalar.is_float() { self.i(o::BITCAST, narrow, &[v])? } else { v };
                    let z = self.i(o::U_CONVERT, wide, &[vi])?;
                    let z = if k == 0 {
                        z
                    } else {
                        let sh = self.k32(fb * k as u32);
                        self.i(o::SHIFT_LEFT_LOGICAL, wide, &[z, sh])?
                    };
                    acc = Some(match acc {
                        None => z,
                        Some(a) => self.i(o::BITWISE_OR, wide, &[a, z])?,
                    });
                }
                let w = acc.unwrap();
                out.push(if to.scalar.is_float() { self.i(o::BITCAST, tt, &[w])? } else { w });
            }
        } else {
            let per = fb / tb;
            let wide = ity(self, fb);
            let narrow = ity(self, tb);
            for &v in src {
                let w = if from.scalar.is_float() { self.i(o::BITCAST, wide, &[v])? } else { v };
                for k in 0..per {
                    let part = if k == 0 {
                        w
                    } else {
                        let sh = self.k32(tb * k);
                        self.i(o::SHIFT_RIGHT_LOGICAL, wide, &[w, sh])?
                    };
                    let t = self.i(o::U_CONVERT, narrow, &[part])?;
                    out.push(if to.scalar.is_float() { self.i(o::BITCAST, tt, &[t])? } else { t });
                }
            }
        }
        Ok(out)
    }
}

fn int_of(bits: u32) -> Scalar {
    match bits {
        16 => Scalar::I16,
        32 => Scalar::I32,
        _ => Scalar::I64,
    }
}

/// SPIR-V float compare for a DIR condition (DXIL's predicates; `Ne` is unordered as there).
fn fcmp(cc: Cc) -> Option<u16> {
    Some(match cc {
        Cc::Eq => o::F_ORD_EQUAL,
        Cc::Gt => o::F_ORD_GREATER_THAN,
        Cc::Ge => o::F_ORD_GREATER_THAN_EQUAL,
        Cc::Lt => o::F_ORD_LESS_THAN,
        Cc::Le => o::F_ORD_LESS_THAN_EQUAL,
        Cc::UEq => o::F_UNORD_EQUAL,
        Cc::UGt => o::F_UNORD_GREATER_THAN,
        Cc::UGe => o::F_UNORD_GREATER_THAN_EQUAL,
        Cc::ULt => o::F_UNORD_LESS_THAN,
        Cc::ULe => o::F_UNORD_LESS_THAN_EQUAL,
        Cc::UNe | Cc::Ne => o::F_UNORD_NOT_EQUAL,
        _ => return None,
    })
}

const F_ORD_EQUAL_UNUSED: u16 = o::F_ORD_NOT_EQUAL;

fn icmp(cc: Cc) -> Option<u16> {
    Some(match cc {
        Cc::Eq => o::I_EQUAL,
        Cc::Ne => o::I_NOT_EQUAL,
        Cc::Gt => o::U_GREATER_THAN,
        Cc::Ge => o::U_GREATER_THAN_EQUAL,
        Cc::Lt => o::U_LESS_THAN,
        Cc::Le => o::U_LESS_THAN_EQUAL,
        Cc::SGt => o::S_GREATER_THAN,
        Cc::SGe => o::S_GREATER_THAN_EQUAL,
        Cc::SLt => o::S_LESS_THAN,
        Cc::SLe => o::S_LESS_THAN_EQUAL,
        _ => return None,
    })
}

/// Emits `f` as a compute module. Wave64 DIR (before T5) is refused.
pub fn emit_compute(f: &Function, setup: ComputeSetup, opts: Options) -> Result<SpirvShader> {
    if f.wave64 {
        return Err(EmitError::Unsupported("wave64 (T5 makes wave32)".into()));
    }
    let _ = F_ORD_EQUAL_UNUSED;
    let mut m = Builder::new();
    m.capability(1); // Shader
    m.capability(5347); // PhysicalStorageBufferAddresses (the memory model names it)
    m.capability(61); // GroupNonUniform (the SubgroupLocalInvocationId builtin is declared)
    m.memory_model(5348, 1); // PhysicalStorageBuffer64, GLSL450
    let glsl = m.glsl();
    let void = m.type_void();
    let bool_ = m.type_bool();
    let u32_ = m.type_int(32, false);
    let u64_ = m.type_int(64, false);
    let f32_ = m.type_float(32);
    let v3u32 = m.type_vector(u32_, 3);
    let v4u32 = m.type_vector(u32_, 4);
    let psb_u32 = m.type_pointer(SC_PSB, u32_);
    let t = Types { bool_, u32_, u64_, f32_, v3u32, v4u32, psb_u32 };
    let _ = void;
    // Push constants (V1's ABI).
    let nuser = m.constant(u32_, u32::from(setup.user_sgprs.max(1)));
    let user = m.type_array(u32_, nuser);
    m.decorate(user, DEC_ARRAY_STRIDE, &[4]);
    let block = m.type_struct(&[u64_, u64_, u64_, u64_, user]);
    m.decorate(block, DEC_BLOCK, &[]);
    for (k, off) in [0u32, 8, 16, 24, 32].into_iter().enumerate() {
        m.member_decorate(block, k as u32, DEC_OFFSET, &[off]);
    }
    let pb = m.type_pointer(SC_PUSH, block);
    let push = m.global_variable(pb, SC_PUSH);
    let push_u32 = m.type_pointer(SC_PUSH, u32_);
    let push_u64 = m.type_pointer(SC_PUSH, u64_);
    let in_v3 = m.type_pointer(SC_INPUT, v3u32);
    let in_u32 = m.type_pointer(SC_INPUT, u32_);
    let in_wg = m.global_variable(in_v3, SC_INPUT);
    m.decorate(in_wg, DEC_BUILTIN, &[26]);
    let in_local = m.global_variable(in_v3, SC_INPUT);
    m.decorate(in_local, DEC_BUILTIN, &[27]);
    let in_lane = m.global_variable(in_u32, SC_INPUT);
    m.decorate(in_lane, DEC_BUILTIN, &[41]);
    let mut interface = vec![push, in_wg, in_local, in_lane];
    let lds = if setup.lds_bytes > 0 {
        let dwords = setup.lds_bytes / 4;
        let n = m.constant(u32_, dwords);
        let arr = m.type_array(u32_, n);
        let pa = m.type_pointer(SC_WORKGROUP, arr);
        let var = m.global_variable(pa, SC_WORKGROUP);
        interface.push(var);
        let pe = m.type_pointer(SC_WORKGROUP, u32_);
        Some((var, pe, dwords))
    } else {
        None
    };
    let mut e = SpirvEmitter {
        m,
        f,
        t,
        glsl,
        blocks: Vec::new(),
        order: Vec::new(),
        cur: None,
        vals: vec![None; f.values.len()],
        defs: Defs::new(),
        loops: Vec::new(),
        esc: escaping(f),
        setup,
        push,
        push_u32,
        push_u64,
        in_wg,
        in_local,
        in_lane,
        lds,
        va_base: None,
        interface,
        stats: SpirvStats::default(),
        opts,
        memo: HashMap::new(),
        lvn: HashMap::new(),
        nc: HashSet::new(),
        addr_vars: addr_vars(f),
        addr_of: HashMap::new(),
        load_addr: HashMap::new(),
        defs_of: f.insts().into_iter().filter_map(|i| i.dst.map(|d| (d.0, i))).collect(),
        images: HashMap::new(),
        samplers: HashMap::new(),
        static_samplers: Vec::new(),
        derivatives: false,
        reflect: Reflect { int64: true, workgroup: setup.threads, push_bytes: 32 + 4 * u32::from(setup.user_sgprs), lds_bytes: setup.lds_bytes, ..Default::default() },
    };
    let entry = e.new_block();
    e.enter(entry);
    e.regions(&f.body)?;
    e.terminate(None, o::RETURN, &[]);
    for b in &mut e.blocks {
        if b.tail.is_none() {
            let mut t = Body::default();
            t.put(o::UNREACHABLE, &[]);
            b.tail = Some(t);
        }
    }
    // Dead phis (escaping values and loop-carried keys nobody reads on that path): drop
    // until stable. Operand words are scanned conservatively (a literal equal to a phi id
    // keeps it).
    loop {
        let mut used: HashSet<u32> = HashSet::new();
        for b in &e.blocks {
            used.extend(b.code.code.iter().copied());
            used.extend(b.tail.as_ref().unwrap().code.iter().copied());
            for (id, _, inc) in &b.phis {
                used.extend(inc.iter().map(|(v, _)| *v).filter(|v| v != id));
            }
        }
        let mut removed = 0;
        for b in &mut e.blocks {
            let before = b.phis.len();
            b.phis.retain(|(id, _, _)| used.contains(id));
            removed += before - b.phis.len();
        }
        if removed == 0 {
            break;
        }
        e.stats.phis -= removed;
    }
    // Capabilities and modes.
    let r = &e.reflect;
    if r.float16 {
        e.m.capability(9);
    }
    if r.float64 {
        e.m.capability(10);
    }
    if r.int64 {
        e.m.capability(11);
    }
    if r.int16 {
        e.m.capability(22);
    }
    if r.demote {
        e.m.capability(5379);
    }
    // Function.
    let fty = e.m.type_function(void, &[]);
    let func = e.m.id();
    let mut code = Body::default();
    code.put(o::FUNCTION, &[void, func, 0, fty]);
    let mut insts = 1usize;
    for &bi in &e.order {
        let b = &e.blocks[bi];
        code.put(o::LABEL, &[b.label]);
        insts += 1;
        for (id, ty, inc) in &b.phis {
            let mut ops = vec![*ty, *id];
            for (v, l) in inc {
                ops.push(*v);
                ops.push(*l);
            }
            code.put(o::PHI, &ops);
            insts += 1;
        }
        code.code.extend_from_slice(&b.code.code);
        code.code.extend_from_slice(&b.tail.as_ref().unwrap().code);
    }
    code.put(o::FUNCTION_END, &[]);
    let iface = e.interface.clone();
    e.m.entry_point(5, func, "main", &iface);
    let [x, y, z] = setup.threads;
    e.m.execution_mode(func, 17, &[x.max(1), y.max(1), z.max(1)]);
    if e.derivatives && !setup.threads.iter().product::<u32>().is_multiple_of(4) {
        return Err(EmitError::Unsupported("implicit LOD in a group not a multiple of 4".into()));
    }
    if e.derivatives {
        e.m.extension("SPV_KHR_compute_shader_derivatives");
        e.m.capability(5350); // ComputeDerivativeGroupLinearKHR
        e.m.execution_mode(func, 5290, &[]); // DerivativeGroupLinearKHR
        e.reflect.compute_derivatives = true;
    }
    if opts.fp32_denorm == Fp32Denorm::FlushToZero {
        e.m.capability(4465);
        e.m.execution_mode(func, 4460, &[32]);
    }
    if opts.f16_preserve_rte {
        e.m.capability(4464);
        e.m.capability(4467);
        e.m.execution_mode(func, 4459, &[16]);
        e.m.execution_mode(func, 4462, &[16]);
        e.m.execution_mode(func, 4462, &[32]);
    }
    let words = e.m.finish(&code.code);
    let counted = larp_spirv::builder::instructions(&words).map(|v| v.len()).unwrap_or(0);
    let _ = insts;
    e.reflect.static_samplers = e.static_samplers.clone();
    let mut stats = e.stats;
    stats.blocks = e.blocks.len();
    stats.insts = function_insts(&words).unwrap_or(counted);
    Ok(SpirvShader { words, entry: "main", stage: Stage::Compute, reflect: e.reflect, stats })
}

/// [`emit_compute`], with a wave64 lift first retargeted to wave32 by T5's pass
/// (`wave::retarget`, which refuses what is not exact at wave32).
pub fn emit_compute_any(f: &Function, setup: ComputeSetup, opts: Options) -> Result<SpirvShader> {
    if !f.wave64 {
        return emit_compute(f, setup, opts);
    }
    let shared_lds = setup.threads.iter().product::<u32>() > 32 && setup.lds_bytes > 0;
    let r = crate::wave::retarget(f, shared_lds).map_err(|why| EmitError::Unsupported(format!("wave64: {why}")))?;
    emit_compute(&r.function, setup, opts)
}

/// Instructions between OpFunction and OpFunctionEnd (inclusive), the count compared
/// across emitters.
pub fn function_insts(words: &[u32]) -> Option<usize> {
    let all = larp_spirv::builder::instructions(words)?;
    let start = all.iter().position(|(op, _)| *op == o::FUNCTION)?;
    Some(all.len() - start)
}

// ---- images (V1-abi v3 §3c) --------------------------------------------------------------
//
// Set 0: binding 0 every sampled image, binding 1 every storage image (one aliased variable
// per image type), binding 2 the samplers; set 1 binding 0 the static samplers (S# built from
// constants), in `Reflect::static_samplers` order. A descriptor's slot is where the
// program's scalar load read it, less the heap's title address (push +8 views, +16
// samplers), >> 5 (views) or >> 4 (samplers). Shape from the instruction's dim (cube as its
// six-layer 2D array, as larp-spirv); numeric type of fetches and stores from the T#'s
// FORMAT (dword 1 bits 20-28) through GFX10's format table, as larp-spirv's `integer_view`.

const IMG_SAMPLED_BINDING: u32 = 0;
const IMG_STORAGE_BINDING: u32 = 1;
const IMG_SAMPLER_BINDING: u32 = 2;

/// GFX10 buffer/image formats 1..: numeric kind 4 = uint, 5 = sint (larp-spirv `typed.rs`).
fn format_numeric() -> Vec<u32> {
    const NORM: &[u32] = &[0, 1, 2, 3, 4, 5];
    const ALL: &[u32] = &[0, 1, 2, 3, 4, 5, 6];
    const WIDE: &[u32] = &[4, 5, 6];
    let fams: [&[u32]; 14] = [NORM, ALL, NORM, WIDE, ALL, ALL, ALL, NORM, NORM, NORM, WIDE, ALL, WIDE, WIDE];
    let mut v = vec![u32::MAX];
    for f in fams {
        v.extend_from_slice(f);
    }
    v
}

impl SpirvEmitter<'_> {
    /// (load value, element) each element of `v` comes from, through extracts/vectors/shuffles.
    fn elem_origin(&self, v: V, e: usize, depth: u32) -> Option<(u32, usize)> {
        if depth > 16 {
            return None;
        }
        let i = self.defs_of.get(&v.0)?;
        match &i.op {
            Op::Load { space: Space::ScalarGlobal, .. } => Some((v.0, e)),
            Op::Extract(k) => self.elem_origin(i.args[0], usize::from(*k), depth + 1),
            Op::Vector => {
                let mut at = e;
                for &a in &i.args {
                    let n = usize::from(self.f.ty(a).lanes.max(1));
                    if at < n {
                        return self.elem_origin(a, at, depth + 1);
                    }
                    at -= n;
                }
                None
            }
            Op::Shuffle(idx) => {
                let x = usize::from(*idx.get(e)?);
                let mut at = x;
                for &a in &i.args {
                    let n = usize::from(self.f.ty(a).lanes.max(1));
                    if at < n {
                        return self.elem_origin(a, at, depth + 1);
                    }
                    at -= n;
                }
                None
            }
            _ => None,
        }
    }

    /// The constant bits of element `e` of `v`, if it is one.
    fn const_elem(&self, v: V, e: usize, depth: u32) -> Option<u32> {
        if depth > 16 {
            return None;
        }
        let i = self.defs_of.get(&v.0)?;
        let scalar = self.f.ty(v).lanes <= 1 && self.f.ty(v).bits() == 32;
        let arg = |k: usize| -> Option<u32> { self.const_elem(*i.args.get(k)?, 0, depth + 1) };
        match &i.op {
            Op::Const(b) => b.get(e).or(b.first()).map(|&x| x as u32),
            // Folded scalar integer ops of constants (S# fields the program computes from
            // constants, e.g. `v_bfrev` of an immediate).
            Op::BitRev if scalar => arg(0).map(u32::reverse_bits),
            Op::Bitcast if scalar && self.f.ty(i.args[0]).bits() == 32 => arg(0),
            Op::And if scalar => Some(arg(0)? & arg(1)?),
            Op::Or if scalar => Some(arg(0)? | arg(1)?),
            Op::Xor if scalar => Some(arg(0)? ^ arg(1)?),
            Op::IAdd if scalar => Some(arg(0)?.wrapping_add(arg(1)?)),
            Op::Shl if scalar => Some(arg(0)? << (arg(1)? & 31)),
            Op::LShr if scalar => Some(arg(0)? >> (arg(1)? & 31)),
            Op::Extract(k) => self.const_elem(i.args[0], usize::from(*k), depth + 1),
            Op::Vector => {
                let mut at = e;
                for &a in &i.args {
                    let n = usize::from(self.f.ty(a).lanes.max(1));
                    if at < n {
                        return self.const_elem(a, at, depth + 1);
                    }
                    at -= n;
                }
                None
            }
            _ => None,
        }
    }

    /// Title address (u64 id) of dword `e` of `v` when it comes unedited from a scalar load,
    /// directly or through descriptor variables / scalar joins.
    fn dword_addr(&mut self, v: V, e: usize, depth: u32) -> Result<Option<Id>> {
        if depth > 16 {
            return Ok(None);
        }
        if e == 0
            && let Some(&a) = self.addr_of.get(&v.0)
        {
            return Ok(Some(a));
        }
        let Some(i) = self.defs_of.get(&v.0).copied() else { return Ok(None) };
        match &i.op {
            Op::Load { space: Space::ScalarGlobal, .. } => {
                let at = if self.esc.contains(&v.0) {
                    match self.defs.get(&(VAL_KEY | SHADOW_KEY | u64::from(v.0))) {
                        Some(x) => x[0],
                        None => return Ok(None),
                    }
                } else {
                    match self.load_addr.get(&v.0) {
                        Some(&a) => a,
                        None => return Ok(None),
                    }
                };
                if e == 0 {
                    return Ok(Some(at));
                }
                let d = self.k64(4 * e as u64);
                Ok(Some(self.add64(at, d)?))
            }
            Op::Extract(k) => self.dword_addr(i.args[0], usize::from(*k), depth + 1),
            Op::Vector => {
                let mut at = e;
                for &a in &i.args {
                    let n = usize::from(self.f.ty(a).lanes.max(1));
                    if at < n {
                        return self.dword_addr(a, at, depth + 1);
                    }
                    at -= n;
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    /// Heap slot of the descriptor value `v` (`dwords` long): its whole dword run must come
    /// unedited from one scalar load. `member`: push-constant member of the heap (1 views,
    /// 2 samplers), `shift`: log2 slot size.
    fn desc_slot(&mut self, v: V, dwords: usize, member: u32, shift: u32) -> Result<Id> {
        let Some((load, k)) = self.elem_origin(v, 0, 0) else {
            // Merged at a join: every dword must carry its address; the first one's is the
            // descriptor's.
            let mut first = None;
            for d in 0..dwords {
                match self.dword_addr(v, d, 0)? {
                    Some(a) if d == 0 => first = Some(a),
                    Some(_) => {}
                    None => return Err(EmitError::Env(format!("a descriptor built in registers ({v})"))),
                }
            }
            let at = first.unwrap();
            return self.slot_of(at, member, shift);
        };
        for d in 1..dwords {
            if self.elem_origin(v, d, 0) != Some((load, k + d)) {
                return Err(EmitError::Env("an edited descriptor".into()));
            }
        }
        let at = if self.esc.contains(&load) {
            self.dword_addr(V(load), 0, 0)?.ok_or_else(|| EmitError::Env("a descriptor load outside its construct".into()))?
        } else {
            *self.load_addr.get(&load).ok_or_else(|| EmitError::Env("a descriptor load not emitted".into()))?
        };
        let u64_ = self.t.u64_;
        let at = if k == 0 {
            at
        } else {
            let d = self.k64(4 * k as u64);
            self.add64(at, d)?
        };
        self.slot_of(at, member, shift)
    }

    fn slot_of(&mut self, at: Id, member: u32, shift: u32) -> Result<Id> {
        let u64_ = self.t.u64_;
        let (pu64, push) = (self.push_u64, self.push);
        let m = self.k32(member);
        let p = self.i(o::ACCESS_CHAIN, pu64, &[push, m])?;
        let heap = self.i(o::LOAD, u64_, &[p])?;
        let d = self.i(o::I_SUB, u64_, &[at, heap])?;
        let sh = self.k32(shift);
        let d = self.i(o::SHIFT_RIGHT_LOGICAL, u64_, &[d, sh])?;
        let u = self.t.u32_;
        self.i(o::U_CONVERT, u, &[d])
    }

    /// The aliased descriptor variable of an image type (made once) and the image type.
    fn image_var(&mut self, dim: u32, arrayed: bool, storage: bool, num: u32) -> (Id, Id) {
        let key = (dim, u32::from(storage), arrayed, num, 0);
        if let Some(&x) = self.images.get(&key) {
            return x;
        }
        let st = match num {
            1 | 2 => self.t.u32_,
            _ => self.t.f32_,
        };
        let st = if num == 2 { self.m.type_int(32, true) } else { st };
        let img = self.m.type_image(st, dim, arrayed, if storage { 2 } else { 1 });
        let arr = self.m.type_runtime_array(img);
        let p = self.m.type_pointer(0, arr);
        let var = self.m.global_variable(p, 0);
        self.m.decorate(var, 34, &[0]);
        self.m.decorate(var, 33, &[if storage { IMG_STORAGE_BINDING } else { IMG_SAMPLED_BINDING }]);
        self.interface.push(var);
        self.m.capability(5302); // RuntimeDescriptorArray
        if dim == 0 {
            self.m.capability(if storage { 44 } else { 43 }); // Image1D / Sampled1D
        }
        if storage {
            self.m.capability(55);
            self.m.capability(56);
        }
        self.images.insert(key, (var, img));
        (var, img)
    }

    fn load_image(&mut self, dim: u32, arrayed: bool, storage: bool, num: u32, slot: Id, nonuniform: bool) -> Result<(Id, Id)> {
        let (var, img) = self.image_var(dim, arrayed, storage, num);
        let p = self.m.type_pointer(0, img);
        let at = self.i(o::ACCESS_CHAIN, p, &[var, slot])?;
        let x = self.i(o::LOAD, img, &[at])?;
        if nonuniform {
            self.m.capability(5301);
            for id in [slot, at, x] {
                self.m.decorate(id, 5300, &[]);
            }
        }
        Ok((x, img))
    }

    fn sampler(&mut self, set: u32, binding: u32, slot: Id) -> Result<Id> {
        let (var, sty) = match self.samplers.get(&(set << 8 | binding)) {
            Some(&x) => x,
            None => {
                let sty = self.m.type_sampler();
                let arr = self.m.type_runtime_array(sty);
                let p = self.m.type_pointer(0, arr);
                let var = self.m.global_variable(p, 0);
                self.m.decorate(var, 34, &[set]);
                self.m.decorate(var, 33, &[binding]);
                self.interface.push(var);
                self.m.capability(5302);
                self.samplers.insert(set << 8 | binding, (var, sty));
                (var, sty)
            }
        };
        let p = self.m.type_pointer(0, sty);
        let at = self.i(o::ACCESS_CHAIN, p, &[var, slot])?;
        self.i(o::LOAD, sty, &[at])
    }

    /// (is uint, is sint) of the T#'s FORMAT (dword 1 bits 20-28).
    fn view_numeric(&mut self, d1: Id) -> Result<(Id, Id)> {
        let (u, b) = (self.t.u32_, self.t.bool_);
        let tab = format_numeric();
        let mut um = [0u32; 4];
        let mut sm = [0u32; 4];
        for (f, &n) in tab.iter().enumerate().take(128) {
            if n == 4 {
                um[f / 32] |= 1 << (f % 32);
            }
            if n == 5 {
                sm[f / 32] |= 1 << (f % 32);
            }
        }
        let k20 = self.k32(20);
        let f0 = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[d1, k20])?;
        let m = self.k32(0x1FF);
        let fmt = self.i(o::BITWISE_AND, u, &[f0, m])?;
        let k128 = self.k32(128);
        let listed = self.i(o::U_LESS_THAN, b, &[fmt, k128])?;
        let m127 = self.k32(127);
        let f7 = self.i(o::BITWISE_AND, u, &[fmt, m127])?;
        let k5 = self.k32(5);
        let w = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[f7, k5])?;
        let m31 = self.k32(31);
        let bit = self.i(o::BITWISE_AND, u, &[f7, m31])?;
        let v4 = self.t.v4u32;
        let mut outs = Vec::new();
        for mask in [um, sm] {
            let parts: Vec<Id> = mask.iter().map(|&x| self.k32(x)).collect();
            let c = self.m.constant_composite(v4, &parts);
            let word = self.i(77, u, &[c, w])?;
            let sh = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[word, bit])?;
            let one = self.k32(1);
            let x = self.i(o::BITWISE_AND, u, &[sh, one])?;
            let set = self.i(o::I_EQUAL, b, &[x, one])?;
            outs.push(self.i(o::LOGICAL_AND, b, &[listed, set])?);
        }
        Ok((outs[0], outs[1]))
    }

    #[allow(dead_code)]
    /// `c ? then() : els()` as a selection construct with a phi (each arm may add blocks).
    fn branch_value(&mut self, c: Id, ty: Id, then: &mut dyn FnMut(&mut Self) -> Result<Id>, els: &mut dyn FnMut(&mut Self) -> Result<Id>) -> Result<Id> {
        let (tb, eb, join) = (self.new_block(), self.new_block(), self.new_block());
        let (tl, el, jl) = (self.blocks[tb].label, self.blocks[eb].label, self.blocks[join].label);
        self.terminate(Some((o::SELECTION_MERGE, vec![jl, 0])), o::BRANCH_CONDITIONAL, &[c, tl, el]);
        self.enter(tb);
        let a = then(self)?;
        let ae = self.blk()?;
        self.terminate(None, o::BRANCH, &[jl]);
        self.enter(eb);
        let b = els(self)?;
        let be = self.blk()?;
        self.terminate(None, o::BRANCH, &[jl]);
        self.enter(join);
        let (al, bl) = (self.blocks[ae].label, self.blocks[be].label);
        Ok(self.phi(join, ty, vec![(a, al), (b, bl)]))
    }

    /// The 3 numeric arms (float, uint, sint) by the view's format, joined as a v4u32.
    fn by_numeric(&mut self, d1: Id, make: &mut dyn FnMut(&mut Self, u32) -> Result<Id>) -> Result<Id> {
        let (isu, iss) = self.view_numeric(d1)?;
        let v4 = self.t.v4u32;
        // if isu { make(uint) } else { if iss { make(sint) } else { make(float) } }
        let (ub, eb, join) = (self.new_block(), self.new_block(), self.new_block());
        let (ul, el, jl) = (self.blocks[ub].label, self.blocks[eb].label, self.blocks[join].label);
        self.terminate(Some((o::SELECTION_MERGE, vec![jl, 0])), o::BRANCH_CONDITIONAL, &[isu, ul, el]);
        self.enter(ub);
        let ru = make(self, 1)?;
        let ue = self.blk()?;
        self.terminate(None, o::BRANCH, &[jl]);
        self.enter(eb);
        let (sb, fb, j2) = (self.new_block(), self.new_block(), self.new_block());
        let (sl, fl, j2l) = (self.blocks[sb].label, self.blocks[fb].label, self.blocks[j2].label);
        self.terminate(Some((o::SELECTION_MERGE, vec![j2l, 0])), o::BRANCH_CONDITIONAL, &[iss, sl, fl]);
        self.enter(sb);
        let rs = make(self, 2)?;
        let se = self.blk()?;
        self.terminate(None, o::BRANCH, &[j2l]);
        self.enter(fb);
        let rf = make(self, 0)?;
        let fe = self.blk()?;
        self.terminate(None, o::BRANCH, &[j2l]);
        self.enter(j2);
        let (sel, fel) = (self.blocks[se].label, self.blocks[fe].label);
        let r2 = self.phi(j2, v4, vec![(rs, sel), (rf, fel)]);
        let e2 = self.blk()?;
        self.terminate(None, o::BRANCH, &[jl]);
        self.enter(join);
        let (uel, e2l) = (self.blocks[ue].label, self.blocks[e2].label);
        Ok(self.phi(join, v4, vec![(ru, uel), (r2, e2l)]))
    }

    fn image(&mut self, i: &Inst, a: &[Vec<Id>]) -> Result<Vec<Id>> {
        let (info, kind) = match &i.op {
            Op::ImageLoad { info, mip, .. } => (*info, if *mip { 1 } else { 0 }),
            Op::ImageStore { info, mip, .. } => (*info, if *mip { 3 } else { 2 }),
            Op::Sample { info, mode, .. } => {
                if mode.derivs || mode.offset || mode.clamp || (mode.bias && (mode.lz || mode.lod)) {
                    return Err(EmitError::Unsupported("sample variant".into()));
                }
                (*info, 4)
            }
            Op::Gather { info, mode, .. } => {
                if !mode.lz || mode.offset || mode.bias || mode.lod {
                    return Err(EmitError::Unsupported("gather variant".into()));
                }
                (*info, 5)
            }
            _ => unreachable!(),
        };
        if info.d16 {
            return Err(EmitError::Unsupported("d16 image".into()));
        }
        let (coords, dim, arrayed) = match info.dim {
            0 => (1usize, 0u32, false),
            1 => (2, 1, false),
            2 => (3, 2, false),
            3 | 5 => (3, 1, true),
            4 => (2, 0, true),
            _ => return Err(EmitError::Unsupported("multisampled image".into())),
        };
        let sampling = kind >= 4;
        if info.unorm && sampling {
            return Err(EmitError::Unsupported("unnormalized coordinates".into()));
        }
        let (u, f) = (self.t.u32_, self.t.f32_);
        let desc = i.args[0];
        let nonuniform = self.f.values[desc.0 as usize].uniformity != crate::ir::Uniformity::Uniform;
        let slot = self.desc_slot(desc, usize::from(self.f.ty(desc).lanes.max(1)), 1, 5)?;
        let d1 = a[0][1];
        // Address dwords, flattened.
        let first = if sampling { 2 } else { 1 };
        let end = if kind >= 2 && kind <= 3 { a.len() - 1 } else { a.len() };
        let mut addr: Vec<Id> = a[first..end].iter().flatten().copied().collect();
        let mut addr_s: Vec<Scalar> = i.args[first..end].iter().flat_map(|&v| std::iter::repeat_n(self.f.ty(v).scalar, usize::from(self.f.ty(v).lanes.max(1)))).collect();
        if info.a16 {
            // 16-bit address components, two to a dword (low half first), after the 32-bit
            // ones (depth reference). Integer coordinates are zero-extended; float ones
            // are f16 widened exactly.
            let pre = match &i.op {
                Op::Sample { mode, .. } | Op::Gather { mode, .. } => usize::from(mode.compare),
                _ => 0,
            };
            let mut wide = addr[..pre.min(addr.len())].to_vec();
            let mut wide_s = addr_s[..pre.min(addr_s.len())].to_vec();
            for k in pre..addr.len() {
                let x = self.as_u32(addr[k], if addr_s[k] == Scalar::F32 { Scalar::F32 } else { Scalar::I32 })?;
                if sampling {
                    let v2 = self.m.type_vector(f, 2);
                    let p = self.ext(v2, 62, &[x])?; // UnpackHalf2x16
                    for h in 0..2u32 {
                        wide.push(self.i(o::COMPOSITE_EXTRACT, f, &[p, h])?);
                        wide_s.push(Scalar::F32);
                    }
                } else {
                    let m = self.k32(0xFFFF);
                    let k16 = self.k32(16);
                    wide.push(self.i(o::BITWISE_AND, u, &[x, m])?);
                    wide.push(self.i(o::SHIFT_RIGHT_LOGICAL, u, &[x, k16])?);
                    wide_s.extend([Scalar::I32, Scalar::I32]);
                }
            }
            addr = wide;
            addr_s = wide_s;
        }
        let channels: Vec<usize> = (0..4).filter(|c| info.dmask >> c & 1 != 0).collect();
        let lod_op = 0x2u32;
        let vec_of = |me: &mut Self, xs: &[Id], st: Id| -> Result<Id> {
            if xs.len() == 1 {
                return Ok(xs[0]);
            }
            let vt = me.m.type_vector(st, xs.len() as u32);
            me.i(80, vt, xs)
        };
        let to_u = |me: &mut Self, x: Id, s: Scalar| -> Result<Id> { if s == Scalar::I32 { Ok(x) } else { me.as_u32(x, s) } };
        let to_f = |me: &mut Self, x: Id, s: Scalar| -> Result<Id> {
            if s == Scalar::F32 { Ok(x) } else { me.i(o::BITCAST, me.t.f32_, &[x]) }
        };
        let need = coords + match kind {
            1 | 3 => 1,
            _ => 0,
        };
        if addr.len() < need {
            return Err(EmitError::Malformed("image address too short".into()));
        }
        let v4 = self.t.v4u32;
        let v4f = self.m.type_vector(f, 4);
        let texel: Id = match kind {
            0 | 1 => {
                let mut cs = Vec::new();
                for k in 0..coords {
                    cs.push(to_u(self, addr[k], addr_s[k])?);
                }
                let c = vec_of(self, &cs, u)?;
                let lod = if kind == 1 { to_u(self, addr[coords], addr_s[coords])? } else { self.k32(0) };
                self.by_numeric(d1, &mut |me, num| {
                    let (img, ity) = me.load_image(dim, arrayed, false, num, slot, nonuniform)?;
                    let _ = ity;
                    let rt = match num {
                        2 => {
                            let i32_ = me.m.type_int(32, true);
                            me.m.type_vector(i32_, 4)
                        }
                        1 => me.t.v4u32,
                        _ => v4f,
                    };
                    let r = me.i(95, rt, &[img, c, lod_op, lod])?;
                    if num == 1 { Ok(r) } else { me.i(o::BITCAST, v4, &[r]) }
                })?
            }
            2 | 3 => {
                let mut cs = Vec::new();
                for k in 0..coords {
                    cs.push(to_u(self, addr[k], addr_s[k])?);
                }
                let c = vec_of(self, &cs, u)?;
                let lod = if kind == 3 { Some(to_u(self, addr[coords], addr_s[coords])?) } else { None };
                let data = a.last().unwrap().clone();
                let ds = self.f.ty(*i.args.last().unwrap()).scalar;
                let z = self.k32(0);
                let mut t = [z; 4];
                for (k, &ch) in channels.iter().enumerate() {
                    t[ch] = to_u(self, *data.get(k).ok_or_else(|| EmitError::Malformed("store data".into()))?, ds)?;
                }
                let tv = self.i(80, v4, &t)?;
                let _ = self.by_numeric(d1, &mut |me, num| {
                    let (img, _) = me.load_image(dim, arrayed, true, num, slot, nonuniform)?;
                    let tx = match num {
                        1 => tv,
                        2 => {
                            let i32_ = me.m.type_int(32, true);
                            let v4i = me.m.type_vector(i32_, 4);
                            me.i(o::BITCAST, v4i, &[tv])?
                        }
                        _ => me.i(o::BITCAST, v4f, &[tv])?,
                    };
                    let mut ops = vec![img, c, tx];
                    if let Some(l) = lod {
                        ops.extend([lod_op, l]);
                    }
                    me.put(99, &ops)?;
                    Ok(me.m.constant_null(v4))
                })?;
                return Ok(vec![]);
            }
            _ => {
                let mode = match &i.op {
                    Op::Sample { mode, .. } | Op::Gather { mode, .. } => *mode,
                    _ => unreachable!(),
                };
                let cmp = mode.compare;
                // ISA address order: bias, depth reference, coordinates, LOD.
                let implicit = kind == 4 && !mode.lz && !mode.lod;
                let bias_at = usize::from(mode.bias);
                let at = usize::from(cmp) + bias_at;
                if addr.len() < at + coords + usize::from(mode.lod) {
                    return Err(EmitError::Malformed("sample address too short".into()));
                }
                let mut cs = Vec::new();
                for k in 0..coords {
                    cs.push(to_f(self, addr[at + k], addr_s[at + k])?);
                }
                let c = vec_of(self, &cs, f)?;
                let dref = if cmp { Some(to_f(self, addr[bias_at], addr_s[bias_at])?) } else { None };
                let bias = if mode.bias { Some(to_f(self, addr[0], addr_s[0])?) } else { None };
                let lod = if mode.lod { to_f(self, addr[at + coords], addr_s[at + coords])? } else { self.m.constant(f, 0) };
                // Sampler: static (constant S#) or from the sampler heap.
                let sv = i.args[1];
                let consts: Option<Vec<u32>> = (0..4).map(|e| self.const_elem(sv, e, 0)).collect();
                let s = match consts {
                    Some(w) => {
                        let w = [w[0], w[1], w[2], w[3]];
                        let k = match self.static_samplers.iter().position(|x| *x == w) {
                            Some(k) => k,
                            None => {
                                self.static_samplers.push(w);
                                self.static_samplers.len() - 1
                            }
                        } as u32;
                        let kk = self.k32(k);
                        self.sampler(1, 0, kk)?
                    }
                    None => {
                        let ss = self.desc_slot(sv, 4, 2, 4)?;
                        self.sampler(0, IMG_SAMPLER_BINDING, ss)?
                    }
                };
                let (img, ity) = self.load_image(dim, arrayed, false, 0, slot, nonuniform)?;
                let sit = self.m.type_sampled_image(ity);
                let si = self.i(86, sit, &[img, s])?;
                let r = if kind == 5 {
                    match dref {
                        None => {
                            let comp = self.k32(channels.first().copied().unwrap_or(0) as u32);
                            self.i(96, v4f, &[si, c, comp])?
                        }
                        Some(d) => self.i(97, v4f, &[si, c, d])?,
                    }
                } else if implicit {
                    // Level from the quad's derivatives: compute derivative groups of four
                    // consecutive lanes (VK_KHR_compute_shader_derivatives), the console's quads.
                    self.derivatives = true;
                    let mut ops = vec![si, c];
                    if let Some(d) = dref {
                        ops.push(d);
                    }
                    if let Some(bv) = bias {
                        ops.extend([0x1, bv]);
                    }
                    match dref {
                        None => self.i(87, v4f, &ops)?,
                        Some(_) => {
                            let x = self.i(89, f, &ops)?;
                            let z = self.m.constant(f, 0);
                            let one = self.m.constant(f, 0x3f80_0000);
                            self.i(80, v4f, &[x, z, z, one])?
                        }
                    }
                } else {
                    match dref {
                        None => self.i(88, v4f, &[si, c, lod_op, lod])?,
                        Some(d) => {
                            let x = self.i(90, f, &[si, c, d, lod_op, lod])?;
                            let z = self.m.constant(f, 0);
                            let one = self.m.constant(f, 0x3f80_0000);
                            self.i(80, v4f, &[x, z, z, one])?
                        }
                    }
                };
                self.i(o::BITCAST, v4, &[r])?
            }
        };
        let picks: Vec<usize> = if kind == 5 { vec![0, 1, 2, 3] } else { channels };
        let n = usize::from(i.ty.lanes.max(1));
        let mut out = Vec::new();
        for &c in picks.iter().take(n) {
            let w = self.i(o::COMPOSITE_EXTRACT, u, &[texel, c as u32])?;
            out.push(self.from_u32(w, i.ty.scalar)?);
        }
        while out.len() < n {
            out.push(self.k32(0));
        }
        Ok(out)
    }
}

// ---- typed buffer loads (tbuffer, format in the instruction) -----------------------------

/// GFX10 buffer format → (channel widths, numeric: 0 unorm, 1 snorm, 2 uscaled, 3 sscaled,
/// 4 uint, 5 sint, 6 float), as lower.rs `buffer_format`.
fn tbuffer_format(f: u8) -> Option<(&'static [u32], u32)> {
    const NORM: &[u32] = &[0, 1, 2, 3, 4, 5];
    const ALL: &[u32] = &[0, 1, 2, 3, 4, 5, 6];
    const WIDE: &[u32] = &[4, 5, 6];
    const FAM: [(&[u32], &[u32]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),
        (&[10, 11, 11], ALL),
        (&[2, 10, 10, 10], NORM),
        (&[10, 10, 10, 2], NORM),
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut k = usize::from(f).checked_sub(1)?;
    for (bits, ns) in FAM {
        if k < ns.len() {
            return Some((bits, ns[k]));
        }
        k -= ns.len();
    }
    None
}

impl SpirvEmitter<'_> {
    /// lower.rs `exact_norm`: the bits of the float nearest `a / (2^w - 1)` (w ≤ 16), in
    /// integers only.
    fn exact_norm(&mut self, a: Id, w: u32) -> Result<Id> {
        let (u, b) = (self.t.u32_, self.t.bool_);
        let d = (1u64 << w) - 1;
        let (kk, r) = ((1u64 << 32) / d, (1u64 << 32) % d);
        let k = |me: &mut Self, v: u64| me.k32(v as u32);
        let (one, zero, dv, k8) = (k(self, 1), k(self, 0), k(self, d), k(self, 8));
        let kv = k(self, kk);
        let mut q = self.i(o::I_MUL, u, &[a, kv])?;
        let mut rem = a;
        if r != 1 {
            let rv = k(self, r);
            let t = self.i(o::I_MUL, u, &[a, rv])?;
            let more = self.i(134, u, &[t, dv])?;
            q = self.i(o::I_ADD, u, &[q, more])?;
            rem = self.i(137, u, &[t, dv])?;
        }
        let mut bias = k(self, 127 + 23 - 32);
        if kk < 1 << 24 {
            let t = self.i(o::SHIFT_LEFT_LOGICAL, u, &[rem, k8])?;
            let more = self.i(134, u, &[t, dv])?;
            let rest = self.i(137, u, &[t, dv])?;
            let wide = self.i(o::SHIFT_LEFT_LOGICAL, u, &[q, k8])?;
            let wide = self.i(o::BITWISE_OR, u, &[wide, more])?;
            let limit = k(self, 1 << 24);
            let small = self.i(o::U_LESS_THAN, b, &[q, limit])?;
            q = self.sel(u, small, wide, q)?;
            rem = self.sel(u, small, rest, rem)?;
            let b40 = k(self, 127 + 23 - 40);
            bias = self.sel(u, small, b40, bias)?;
        }
        let mut shift = one;
        for bit in 25..32 {
            let at = k(self, 1 << bit);
            let ge = self.i(o::U_GREATER_THAN_EQUAL, b, &[q, at])?;
            let add = self.sel(u, ge, one, zero)?;
            shift = self.i(o::I_ADD, u, &[shift, add])?;
        }
        let mant = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[q, shift])?;
        let below = self.i(o::I_SUB, u, &[shift, one])?;
        let half = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[q, below])?;
        let half = self.i(o::BITWISE_AND, u, &[half, one])?;
        let low = self.i(o::SHIFT_LEFT_LOGICAL, u, &[one, below])?;
        let low = self.i(o::I_SUB, u, &[low, one])?;
        let low = self.i(o::BITWISE_AND, u, &[q, low])?;
        let rest = self.i(o::BITWISE_OR, u, &[low, rem])?;
        let sticky = self.i(o::I_NOT_EQUAL, b, &[rest, zero])?;
        let odd = self.i(o::BITWISE_AND, u, &[mant, one])?;
        let tie = self.sel(u, sticky, one, odd)?;
        let up = self.i(o::BITWISE_AND, u, &[half, tie])?;
        let mant = self.i(o::I_ADD, u, &[mant, up])?;
        let k24 = k(self, 24);
        let carry = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[mant, k24])?;
        let mant = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[mant, carry])?;
        let e = self.i(o::I_ADD, u, &[bias, shift])?;
        let e = self.i(o::I_ADD, u, &[e, carry])?;
        let k23 = k(self, 23);
        let e = self.i(o::SHIFT_LEFT_LOGICAL, u, &[e, k23])?;
        let fr = k(self, 0x7F_FFFF);
        let m = self.i(o::BITWISE_AND, u, &[mant, fr])?;
        let bits = self.i(o::BITWISE_OR, u, &[e, m])?;
        let is_zero = self.i(o::I_EQUAL, b, &[a, zero])?;
        self.sel(u, is_zero, zero, bits)
    }

    /// `tbuffer_load_format_*`: the element at the buffer address, decoded from the
    /// instruction's format exactly as lower.rs `format_load` does (DST_SEL taken as the
    /// identity, as there; channels past the format read 0, 0, 0, 1). Out of range (raw: the
    /// byte offset at or past num_records; structured: the index) reads zero words.
    fn tbuffer_load(&mut self, i: &Inst, a: &[Vec<Id>], fmt: u8) -> Result<Vec<Id>> {
        self.rule(Rule::EnvOp);
        let Op::Load { addr, name, .. } = &i.op else { unreachable!() };
        let (bits, numeric) = tbuffer_format(fmt).ok_or_else(|| EmitError::Env(format!("buffer format {fmt}")))?;
        let channels = match name.rsplit('_').next() {
            Some("x") => 1u32,
            Some("xy") => 2,
            Some("xyz") => 3,
            Some("xyzw") => 4,
            _ => return Err(EmitError::Env(name.to_string())),
        };
        let total: u32 = bits.iter().sum();
        if total > 32 && total % 32 != 0 {
            return Err(EmitError::Env("odd typed element".into()));
        }
        let (u, b, f) = (self.t.u32_, self.t.bool_, self.t.f32_);
        let (base, stride, num) = self.vsharp(&a[0])?;
        let z = self.k32(0);
        let raw = self.i(o::I_EQUAL, b, &[stride, z])?;
        let imm = self.k32(addr.offset as u32);
        let mut k = 1;
        let index = if addr.idxen {
            k += 1;
            Some(a[1][0])
        } else {
            None
        };
        let voff = if addr.offen {
            k += 1;
            a[k - 1][0]
        } else {
            z
        };
        let so = a[k][0];
        let o0 = self.i(o::I_ADD, u, &[voff, so])?;
        let off = self.i(o::I_ADD, u, &[o0, imm])?;
        let inside = self.i(o::U_LESS_THAN, b, &[off, num])?;
        let (total_off, ok) = match index {
            Some(ix) => {
                let e = self.i(o::I_MUL, u, &[ix, stride])?;
                let e64 = self.zext64(e)?;
                let o64 = self.zext64(off)?;
                let ixok = self.i(o::U_LESS_THAN, b, &[ix, num])?;
                (self.add64(e64, o64)?, self.sel(b, raw, inside, ixok)?)
            }
            None => (self.zext64(off)?, inside),
        };
        let at = self.add64(base, total_off)?;
        let words: Vec<Id> = if total < 32 {
            let m3 = self.k64(!3);
            let al = self.i(o::BITWISE_AND, self.t.u64_, &[at, m3])?;
            let w = self.cond_value(ok, u, |me| me.load_dword(al))?;
            let k3 = self.k32(3);
            let byte = self.i(o::BITWISE_AND, u, &[off, k3])?;
            let sh = self.i(o::SHIFT_LEFT_LOGICAL, u, &[byte, k3])?;
            vec![self.i(o::SHIFT_RIGHT_LOGICAL, u, &[w, sh])?]
        } else {
            let mut ws = Vec::new();
            for kk in 0..total / 32 {
                let ak = if kk == 0 {
                    at
                } else {
                    let d = self.k64(4 * u64::from(kk));
                    self.add64(at, d)?
                };
                ws.push(self.cond_value(ok, u, |me| me.load_dword(ak))?);
            }
            ws
        };
        let mut out = Vec::new();
        let mut pos = 0u32;
        for &w in bits {
            let word = words[(pos / 32) as usize];
            let field = if w == 32 {
                word
            } else {
                let sh = self.k32(pos % 32);
                let t = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[word, sh])?;
                let m = self.k32((1u32 << w) - 1);
                self.i(o::BITWISE_AND, u, &[t, m])?
            };
            pos += w;
            let signed = |me: &mut Self| -> Result<Id> {
                if w == 32 {
                    return Ok(field);
                }
                let kk = me.k32(32 - w);
                let t = me.i(o::SHIFT_LEFT_LOGICAL, u, &[field, kk])?;
                me.i(o::SHIFT_RIGHT_ARITHMETIC, u, &[t, kk])
            };
            let x = match numeric {
                0 => {
                    let top = (1u64 << w) - 1;
                    let q = if w <= 16 {
                        self.exact_norm(field, w)?
                    } else {
                        let fl = self.i(o::CONVERT_U_TO_F, f, &[field])?;
                        let max = self.m.constant(f, (top as f32).to_bits());
                        let q = self.farith(o::F_DIV, f, fl, max)?;
                        self.i(o::BITCAST, u, &[q])?
                    };
                    let high = self.k32(top as u32);
                    let one = self.k32(1.0f32.to_bits());
                    let at_top = self.i(o::I_EQUAL, b, &[field, high])?;
                    self.sel(u, at_top, one, q)?
                }
                1 => {
                    let sv = signed(self)?;
                    let top = (1u32 << (w - 1)) - 1;
                    let q = if w <= 17 {
                        let (zero, sign) = (self.k32(0), self.k32(0x8000_0000));
                        let neg = self.i(o::S_LESS_THAN, b, &[sv, zero])?;
                        let minus = self.i(o::I_SUB, u, &[zero, sv])?;
                        let mg = self.sel(u, neg, minus, sv)?;
                        let q = self.exact_norm(mg, w - 1)?;
                        let sg = self.sel(u, neg, sign, zero)?;
                        self.i(o::BITWISE_OR, u, &[q, sg])?
                    } else {
                        let fl = self.i(o::CONVERT_S_TO_F, f, &[sv])?;
                        let max = self.m.constant(f, (top as f32).to_bits());
                        let q = self.farith(o::F_DIV, f, fl, max)?;
                        self.i(o::BITCAST, u, &[q])?
                    };
                    let high = self.k32(top);
                    let one = self.k32(1.0f32.to_bits());
                    let at_top = self.i(o::S_GREATER_THAN_EQUAL, b, &[sv, high])?;
                    let q = self.sel(u, at_top, one, q)?;
                    let low = self.k32(top.wrapping_neg());
                    let m1 = self.k32((-1.0f32).to_bits());
                    let at_bottom = self.i(o::S_LESS_THAN_EQUAL, b, &[sv, low])?;
                    self.sel(u, at_bottom, m1, q)?
                }
                2 => {
                    let fl = self.i(o::CONVERT_U_TO_F, f, &[field])?;
                    self.i(o::BITCAST, u, &[fl])?
                }
                3 => {
                    let sv = signed(self)?;
                    let fl = self.i(o::CONVERT_S_TO_F, f, &[sv])?;
                    self.i(o::BITCAST, u, &[fl])?
                }
                4 => field,
                5 => signed(self)?,
                _ if w == 32 => field,
                _ => {
                    // 16/11/10-bit floats as f16 bits (11/10: shifted into place), widened
                    // exactly (legacyF16ToF32 / UnpackHalf2x16).
                    let h = if w == 16 {
                        field
                    } else {
                        let sh = self.k32(15 - w);
                        self.i(o::SHIFT_LEFT_LOGICAL, u, &[field, sh])?
                    };
                    let v2 = self.m.type_vector(f, 2);
                    let p = self.ext(v2, 62, &[h])?;
                    let x = self.i(o::COMPOSITE_EXTRACT, f, &[p, 0])?;
                    self.i(o::BITCAST, u, &[x])?
                }
            };
            out.push(x);
        }
        let one = if matches!(numeric, 4 | 5) { 1 } else { 1.0f32.to_bits() };
        for kk in out.len() as u32..channels {
            out.push(self.k32(if kk == 3 { one } else { 0 }));
        }
        out.truncate(channels as usize);
        let s = i.ty.scalar;
        let mut res = Vec::new();
        for w in out {
            res.push(self.from_u32(w, s)?);
        }
        Ok(res)
    }
}

// ---- ray-tracing node test (larp-shader emit/intersect.rs op for op, as larp-spirv bvh.rs) ----

impl SpirvEmitter<'_> {
    /// Several values joined after `if c { then() }` (else `other`).
    fn if_values(&mut self, c: Id, ty: &[Id], other: &[Id], then: &mut dyn FnMut(&mut Self) -> Result<Vec<Id>>) -> Result<Vec<Id>> {
        let from = self.blk()?;
        let from_l = self.blocks[from].label;
        let (tb, join) = (self.new_block(), self.new_block());
        let (tl, jl) = (self.blocks[tb].label, self.blocks[join].label);
        self.terminate(Some((o::SELECTION_MERGE, vec![jl, 0])), o::BRANCH_CONDITIONAL, &[c, tl, jl]);
        self.enter(tb);
        let vs = then(self)?;
        let end = self.blk()?;
        let end_l = self.blocks[end].label;
        self.terminate(None, o::BRANCH, &[jl]);
        self.enter(join);
        let mut out = Vec::new();
        for k in 0..vs.len() {
            out.push(self.phi(join, ty[k], vec![(vs[k], end_l), (other[k], from_l)]));
        }
        Ok(out)
    }

    fn node_words(&mut self, node: Id, extra: Option<Id>, offset: u32, count: u32) -> Result<Vec<Id>> {
        let mut at = node;
        if let Some(e) = extra {
            let e = self.zext64(e)?;
            at = self.add64(at, e)?;
        }
        let mut out = Vec::new();
        for k in 0..count {
            let off = self.k64(u64::from(offset + 4 * k));
            let a = self.add64(at, off)?;
            out.push(self.load_dword(a)?);
        }
        Ok(out)
    }

    fn bvh(&mut self, i: &Inst, a: &[Vec<Id>], wide: bool) -> Result<Vec<Id>> {
        use larp_shader::bvh;
        let (u, b, f) = (self.t.u32_, self.t.bool_, self.t.f32_);
        let desc = i.args[0];
        let (Some(word1), Some(word3)) = (self.const_elem(desc, 1, 0), self.const_elem(desc, 3, 0)) else {
            return Err(EmitError::Env("a ray-tracing structure descriptor from a table".into()));
        };
        if word3 >> 28 != bvh::DESCRIPTOR_TYPE || word3 & bvh::RETURN_BARYCENTRICS == 0 {
            return Err(EmitError::Env("a ray-tracing structure descriptor of another kind".into()));
        }
        let sort = word1 & bvh::BOX_SORT != 0;
        let x: Vec<Id> = a[1..].iter().flatten().copied().collect();
        let xs: Vec<Scalar> = i.args[1..].iter().flat_map(|&v| std::iter::repeat_n(self.f.ty(v).scalar, usize::from(self.f.ty(v).lanes.max(1)))).collect();
        if x.len() != if wide { 12 } else { 11 } {
            return Err(EmitError::Malformed("ray-tracing node test operands".into()));
        }
        let mut xu = Vec::new();
        for (k, &v) in x.iter().enumerate() {
            xu.push(self.as_u32(v, if xs[k] == Scalar::F32 { Scalar::F32 } else { Scalar::I32 })?);
        }
        let (w0, w1) = (a[0][0], a[0][1]);
        let pointer = xu[0];
        let pointer_high = if wide { xu[1] } else { self.k32(0) };
        let fl: Vec<Id> = xu[1 + usize::from(wide)..].iter().map(|&v| self.i(o::BITCAST, f, &[v])).collect::<Result<_>>()?;
        // D3D12 flushes denormal inputs of the compares and min/max below (G5); arithmetic
        // flushes them on both APIs, so flushing the ray's floats once is exact.
        let mut fz = Vec::new();
        for &v in &fl {
            fz.push(self.ftz(v, Scalar::F32)?);
        }
        let (extent, origin, direction, inverse) = (fz[0], [fz[1], fz[2], fz[3]], [fz[4], fz[5], fz[6]], [fz[7], fz[8], fz[9]]);
        let u64_ = self.t.u64_;
        let byte = self.k32(0xff);
        let bh = self.i(o::BITWISE_AND, u, &[w1, byte])?;
        let lo = self.zext64(w0)?;
        let hi = self.zext64(bh)?;
        let k32 = self.k32(32);
        let hs = self.i(o::SHIFT_LEFT_LOGICAL, u64_, &[hi, k32])?;
        let base = self.i(o::BITWISE_OR, u64_, &[lo, hs])?;
        let k8 = self.k32(8);
        let base = self.i(o::SHIFT_LEFT_LOGICAL, u64_, &[base, k8])?;
        let plo = self.zext64(pointer)?;
        let phi_ = self.zext64(pointer_high)?;
        let phs = self.i(o::SHIFT_LEFT_LOGICAL, u64_, &[phi_, k32])?;
        let p = self.i(o::BITWISE_OR, u64_, &[plo, phs])?;
        let (k3, k6) = (self.k32(3), self.k32(6));
        let p = self.i(o::SHIFT_RIGHT_LOGICAL, u64_, &[p, k3])?;
        let p = self.i(o::SHIFT_LEFT_LOGICAL, u64_, &[p, k6])?;
        let node = self.add64(base, p)?;
        let (c7, c6, c4) = (self.k32(7), self.k32(6), self.k32(4));
        let kind = self.i(o::BITWISE_AND, u, &[pointer, c7])?;
        let pair = self.i(o::BITWISE_AND, u, &[pointer, c6])?;
        let is_box = self.i(o::I_EQUAL, b, &[pair, c4])?;
        let is_tri = self.i(o::U_LESS_THAN, b, &[kind, c4])?;
        let miss: Vec<Id> = bvh::MISS.iter().map(|m| self.k32(m.to_bits())).collect();
        let tys = [u; 4];
        let after_box = self.if_values(is_box, &tys, &miss, &mut |me| me.bvh_boxes(node, kind, extent, origin, inverse, sort))?;
        let result = self.if_values(is_tri, &tys, &after_box, &mut |me| me.bvh_triangle(node, kind, origin, direction, inverse))?;
        let s = i.ty.scalar;
        result.iter().map(|&w| self.from_u32(w, s)).collect()
    }

    fn bvh_boxes(&mut self, node: Id, kind: Id, extent: Id, origin: [Id; 3], inverse: [Id; 3], sort: bool) -> Result<Vec<Id>> {
        use larp_shader::bvh;
        let (u, b, f) = (self.t.u32_, self.t.bool_, self.t.f32_);
        let children = self.node_words(node, None, 0, 4)?;
        let c5 = self.k32(5);
        let wide = self.i(o::I_EQUAL, b, &[kind, c5])?;
        let zero = self.m.constant(f, 0);
        let undef = vec![zero; 24];
        let ftys = [f; 24];
        let after_wide = self.if_values(wide, &ftys, &undef, &mut |me| {
            let words = me.node_words(node, None, 16, 24)?;
            words.iter().map(|&w| me.i(o::BITCAST, f, &[w])).collect()
        })?;
        let half = self.i(o::LOGICAL_NOT, b, &[wide])?;
        let coords = self.if_values(half, &ftys, &after_wide, &mut |me| {
            let words = me.node_words(node, None, 16, 12)?;
            let v2 = me.m.type_vector(f, 2);
            let mut out = Vec::new();
            for w in words {
                let p = me.ext(v2, 62, &[w])?;
                out.push(me.i(o::COMPOSITE_EXTRACT, f, &[p, 0])?);
                out.push(me.i(o::COMPOSITE_EXTRACT, f, &[p, 1])?);
            }
            Ok(out)
        })?;
        let most = self.m.constant(f, f32::MAX.to_bits());
        let least = self.m.constant(f, (-f32::MAX).to_bits());
        let mut inv = [zero; 3];
        for k in 0..3 {
            let x = self.ext(f, g::N_MAX, &[inverse[k], least])?;
            inv[k] = self.ext(f, g::N_MIN, &[x, most])?;
        }
        let none = self.k32(bvh::NONE);
        let infinity = self.m.constant(f, f32::INFINITY.to_bits());
        let mut ids = [none; 4];
        let mut dist = [infinity; 4];
        for n in 0..4 {
            let bx = &coords[6 * n..6 * n + 6];
            let (mut near, mut far) = ([zero; 3], [zero; 3]);
            for ax in 0..3 {
                let low = self.farith(o::F_SUB, f, bx[ax], origin[ax])?;
                let low = self.farith(o::F_MUL, f, low, inv[ax])?;
                let high = self.farith(o::F_SUB, f, bx[3 + ax], origin[ax])?;
                let high = self.farith(o::F_MUL, f, high, inv[ax])?;
                near[ax] = self.ext(f, g::N_MIN, &[low, high])?;
                far[ax] = self.ext(f, g::N_MAX, &[low, high])?;
            }
            let enter = self.ext(f, g::N_MAX, &[near[0], near[1]])?;
            let enter = self.ext(f, g::N_MAX, &[enter, near[2]])?;
            let leave = self.ext(f, g::N_MIN, &[far[0], far[1]])?;
            let leave = self.ext(f, g::N_MIN, &[leave, far[2]])?;
            let from = self.ext(f, g::N_MAX, &[enter, zero])?;
            let through = self.i(o::F_ORD_GREATER_THAN_EQUAL, b, &[leave, from])?;
            let before = self.i(o::F_ORD_LESS_THAN, b, &[enter, extent])?;
            let bits = self.i(o::BITCAST, u, &[bx[0]])?;
            let mask = self.k32(0x7FFF_FFFF);
            let abs = self.i(o::BITWISE_AND, u, &[bits, mask])?;
            let infb = self.k32(0x7F80_0000);
            let off = self.i(o::U_GREATER_THAN, b, &[abs, infb])?;
            let on = self.i(o::LOGICAL_NOT, b, &[off])?;
            let hit = self.i(o::LOGICAL_AND, b, &[through, before])?;
            let hit = self.i(o::LOGICAL_AND, b, &[hit, on])?;
            ids[n] = self.sel(u, hit, children[n], none)?;
            dist[n] = self.sel(f, hit, enter, infinity)?;
        }
        if sort {
            for (x, y) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.i(o::F_ORD_LESS_THAN, b, &[dist[y], dist[x]])?;
                let (dx, dy) = (dist[x], dist[y]);
                dist[x] = self.sel(f, swap, dy, dx)?;
                dist[y] = self.sel(f, swap, dx, dy)?;
                let (ix, iy) = (ids[x], ids[y]);
                ids[x] = self.sel(u, swap, iy, ix)?;
                ids[y] = self.sel(u, swap, ix, iy)?;
            }
        }
        Ok(ids.to_vec())
    }

    fn bvh_triangle(&mut self, node: Id, kind: Id, origin: [Id; 3], direction: [Id; 3], inverse: [Id; 3]) -> Result<Vec<Id>> {
        use larp_shader::bvh;
        let (u, b, f) = (self.t.u32_, self.t.bool_, self.t.f32_);
        let id = self.node_words(node, None, 60, 1)?[0];
        let (k2, k3, k12, k15) = (self.k32(2), self.k32(3), self.k32(12), self.k32(15));
        let shift = self.i(o::SHIFT_LEFT_LOGICAL, u, &[kind, k3])?;
        let id = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[id, shift])?;
        let ii = self.i(o::BITWISE_AND, u, &[id, k3])?;
        let j = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[id, k2])?;
        let j = self.i(o::BITWISE_AND, u, &[j, k3])?;
        let first = self.i(o::I_SUB, u, &[k3, ii])?;
        let first = self.i(o::I_SUB, u, &[first, j])?;
        let first = self.i(o::BITWISE_AND, u, &[first, k3])?;
        let (k0, k1) = (self.k32(0), self.k32(1));
        let maps: Vec<Id> = (0..4).map(|n| self.k32(bvh::vertex_map(n))).collect();
        let is0 = self.i(o::I_EQUAL, b, &[kind, k0])?;
        let is1 = self.i(o::I_EQUAL, b, &[kind, k1])?;
        let is2 = self.i(o::I_EQUAL, b, &[kind, k2])?;
        let map = self.sel(u, is2, maps[2], maps[3])?;
        let map = self.sel(u, is1, maps[1], map)?;
        let map = self.sel(u, is0, maps[0], map)?;
        let mut p = Vec::new();
        for n in [first, ii, j] {
            let nib = self.i(o::SHIFT_LEFT_LOGICAL, u, &[n, k2])?;
            let vertex = self.i(o::SHIFT_RIGHT_LOGICAL, u, &[map, nib])?;
            let vertex = self.i(o::BITWISE_AND, u, &[vertex, k15])?;
            let byte = self.i(o::I_MUL, u, &[vertex, k12])?;
            let words = self.node_words(node, Some(byte), 0, 3)?;
            let mut r = [k0; 3];
            for ax in 0..3 {
                let fw = self.i(o::BITCAST, f, &[words[ax]])?;
                r[ax] = self.farith(o::F_SUB, f, fw, origin[ax])?;
            }
            p.push(r);
        }
        let fzero = self.m.constant(f, 0);
        let mut size = [fzero; 3];
        for ax in 0..3 {
            size[ax] = self.ext(f, g::F_ABS, &[direction[ax]])?;
        }
        let xy = self.i(o::F_ORD_GREATER_THAN_EQUAL, b, &[size[0], size[1]])?;
        let xz = self.i(o::F_ORD_GREATER_THAN_EQUAL, b, &[size[0], size[2]])?;
        let yz = self.i(o::F_ORD_GREATER_THAN_EQUAL, b, &[size[1], size[2]])?;
        let z0 = self.i(o::LOGICAL_AND, b, &[xy, xz])?;
        let nxy = self.i(o::LOGICAL_NOT, b, &[xy])?;
        let z1 = self.i(o::LOGICAL_AND, b, &[nxy, yz])?;
        let pick = |me: &mut Self, q: [Id; 3], n: usize| -> Result<Id> {
            let rest = me.sel(f, z1, q[(1 + n) % 3], q[(2 + n) % 3])?;
            me.sel(f, z0, q[n % 3], rest)
        };
        let dz = pick(self, direction, 0)?;
        let backwards = self.i(o::F_ORD_LESS_THAN, b, &[dz, fzero])?;
        let axes = |me: &mut Self, q: [Id; 3]| -> Result<[Id; 3]> {
            let (x, y) = (pick(me, q, 1)?, pick(me, q, 2)?);
            Ok([me.sel(f, backwards, y, x)?, me.sel(f, backwards, x, y)?, pick(me, q, 0)?])
        };
        let d = axes(self, direction)?;
        let sz = pick(self, inverse, 0)?;
        let sx = self.farith(o::F_MUL, f, d[0], sz)?;
        let sy = self.farith(o::F_MUL, f, d[1], sz)?;
        let mut sh = Vec::new();
        for r in p {
            let r = axes(self, r)?;
            let x = self.farith(o::F_MUL, f, sx, r[2])?;
            let x = self.farith(o::F_SUB, f, r[0], x)?;
            let y = self.farith(o::F_MUL, f, sy, r[2])?;
            let y = self.farith(o::F_SUB, f, r[1], y)?;
            let z = self.farith(o::F_MUL, f, sz, r[2])?;
            sh.push((x, y, z));
        }
        let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sh[..] else { unreachable!() };
        let cross = |me: &mut Self, p: Id, q: Id, r: Id, s: Id| -> Result<Id> {
            let a = me.farith(o::F_MUL, f, p, q)?;
            let c = me.farith(o::F_MUL, f, r, s)?;
            me.farith(o::F_SUB, f, a, c)
        };
        let uu = cross(self, cx, by, cy, bx)?;
        let v = cross(self, ax, cy, ay, cx)?;
        let w = cross(self, bx, ay, by, ax)?;
        let any = |me: &mut Self, p: u16| -> Result<Id> {
            let a = me.i(p, b, &[uu, fzero])?;
            let c = me.i(p, b, &[v, fzero])?;
            let d = me.i(p, b, &[w, fzero])?;
            let a = me.i(o::LOGICAL_OR, b, &[a, c])?;
            me.i(o::LOGICAL_OR, b, &[a, d])
        };
        let behind = any(self, o::F_ORD_LESS_THAN)?;
        let before = any(self, o::F_ORD_GREATER_THAN)?;
        let outside = self.i(o::LOGICAL_AND, b, &[behind, before])?;
        let inside = self.i(o::LOGICAL_NOT, b, &[outside])?;
        let det = self.farith(o::F_ADD, f, v, w)?;
        let det = self.farith(o::F_ADD, f, uu, det)?;
        let t = self.farith(o::F_MUL, f, uu, az)?;
        let t2 = self.farith(o::F_MUL, f, v, bz)?;
        let t = self.farith(o::F_ADD, f, t, t2)?;
        let t2 = self.farith(o::F_MUL, f, w, cz)?;
        let t = self.farith(o::F_ADD, f, t, t2)?;
        let front = self.i(o::F_ORD_GREATER_THAN, b, &[det, fzero])?;
        let fa = self.i(o::F_ORD_GREATER_THAN_EQUAL, b, &[t, fzero])?;
        let front = self.i(o::LOGICAL_AND, b, &[front, fa])?;
        let back = self.i(o::F_ORD_LESS_THAN, b, &[det, fzero])?;
        let ba = self.i(o::F_ORD_LESS_THAN_EQUAL, b, &[t, fzero])?;
        let back = self.i(o::LOGICAL_AND, b, &[back, ba])?;
        let ahead = self.i(o::LOGICAL_OR, b, &[front, back])?;
        let hit = self.i(o::LOGICAL_AND, b, &[inside, ahead])?;
        let outs = [t, det, v, w];
        let mut res = Vec::new();
        for n in 0..4 {
            let m = self.m.constant(f, bvh::MISS[n].to_bits());
            let x = self.sel(f, hit, outs[n], m)?;
            res.push(self.i(o::BITCAST, u, &[x])?);
        }
        Ok(res)
    }
}
