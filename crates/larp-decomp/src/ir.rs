//! DIR, the decomp IR: what a shader computes, as typed SSA values in a tree of
//! structured regions, with every instruction tied to the GFX10 instruction it
//! came from.
//!
//! Shape:
//! - A [`Function`] is a body (`Vec<Region>`) plus a table of values ([`V`]) with their
//!   type and uniformity, and a table of variables ([`Var`]).
//! - Values are SSA: each is defined by exactly one [`Inst`] (or is a function input) and
//!   every use is dominated by the definition in the region tree.
//! - Join points of the machine CFG (phis) and the flags a structuriser needs are
//!   *variables*: [`Op::VarSet`] / [`Op::VarGet`], exactly as larp-midir does it. Backends
//!   rebuild SSA (DXIL phis) from them; nothing in between needs dominance frontiers.
//! - Lane masks are `I1` values per lane (the lane's own bit); wave-level questions about
//!   them are explicit lane ops ([`Op::Ballot`], [`Op::WaveAny`], ...).
//! - EXEC is gone: an instruction the machine ran under a partial EXEC sits inside an
//!   [`Region::If`] on the lane's condition. An instruction proven to run with every lane
//!   that reaches it has no guard.
//!
//! Every op has a written, bit-level meaning (doc comments below; T4's reference model
//! follows them). An instruction the lifter does not understand stays as
//! [`Op::Machine`], so the lift is total; coverage is the fraction of shaders without one.

use std::fmt;

use larp_shader::gfx10::Instruction;

/// Scalar element type. `I1` is one bit per lane (a compare result, a lane's bit of a mask).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Scalar {
    I1,
    I16,
    I32,
    I64,
    F16,
    F32,
    F64,
}

impl Scalar {
    pub fn bits(self) -> u32 {
        match self {
            Scalar::I1 => 1,
            Scalar::I16 | Scalar::F16 => 16,
            Scalar::I32 | Scalar::F32 => 32,
            Scalar::I64 | Scalar::F64 => 64,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Scalar::F16 | Scalar::F32 | Scalar::F64)
    }
}

/// A value's type: `lanes` (1..=4, or more for wide tuples such as 8-dword descriptors)
/// elements of `scalar`. `lanes == 0` is [`Ty::VOID`]: an instruction without a result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ty {
    pub scalar: Scalar,
    pub lanes: u8,
}

impl Ty {
    pub const VOID: Ty = Ty { scalar: Scalar::I32, lanes: 0 };
    pub const I1: Ty = Ty::s(Scalar::I1);
    pub const I16: Ty = Ty::s(Scalar::I16);
    pub const I32: Ty = Ty::s(Scalar::I32);
    pub const I64: Ty = Ty::s(Scalar::I64);
    pub const F16: Ty = Ty::s(Scalar::F16);
    pub const F32: Ty = Ty::s(Scalar::F32);
    pub const F64: Ty = Ty::s(Scalar::F64);

    pub const fn s(scalar: Scalar) -> Ty {
        Ty { scalar, lanes: 1 }
    }

    pub const fn v(scalar: Scalar, lanes: u8) -> Ty {
        Ty { scalar, lanes }
    }

    pub fn is_void(self) -> bool {
        self.lanes == 0
    }

    pub fn bits(self) -> u32 {
        self.scalar.bits() * u32::from(self.lanes)
    }

    /// The element type of a vector.
    pub fn elem(self) -> Ty {
        Ty::s(self.scalar)
    }
}

/// An SSA value of a [`Function`] (index into [`Function::values`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct V(pub u32);

/// A mutable variable of a [`Function`] (index into [`Function::vars`]): what machine phis
/// and structuriser flags become.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Var(pub u32);

/// Whether a value is the same in every lane of the wave.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Uniformity {
    /// Same in every active lane (SGPR origin, or computed only from such values).
    Uniform,
    /// Same in the four lanes of each quad.
    QuadUniform,
    /// May differ per lane.
    Varying,
}

/// ISA provenance: the instruction `inst` of block `block` of the `ir::Program` it was
/// lifted from. [`Origin::NONE`] marks instructions the lifter made with no single source
/// (variable writes on edges, structuriser flags).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Origin {
    pub block: u32,
    pub inst: u32,
}

impl Origin {
    pub const NONE: Origin = Origin { block: u32::MAX, inst: u32::MAX };

    pub fn new(block: usize, inst: usize) -> Origin {
        Origin { block: block as u32, inst: inst as u32 }
    }

    pub fn is_none(self) -> bool {
        self == Origin::NONE
    }
}

/// Comparison condition. Float conditions are ordered (`false` on NaN) unless `U*`
/// (unordered: `true` on NaN). `O`/`Uo`: both operands non-NaN / some NaN. Integer
/// conditions use the signed/unsigned variants; `Eq`/`Ne` serve both.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Cc {
    F,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    /// Float only.
    O,
    Uo,
    UEq,
    UNe,
    ULt,
    ULe,
    UGt,
    UGe,
    /// Integer only (signed); `Lt`..`Ge` are unsigned for integers.
    SLt,
    SLe,
    SGt,
    SGe,
    T,
    /// `v_cmp_class_*`: arg 1 is the class mask (ISA bit order).
    Class,
}

/// Float rounding for conversions and [`Op::FRound`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Round {
    /// Round to nearest, ties to even.
    Nearest,
    /// Toward zero (`trunc`).
    Zero,
    /// Toward -inf (`floor`).
    Down,
    /// Toward +inf (`ceil`).
    Up,
}

/// Memory space of a load/store/atomic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Space {
    /// Scalar memory through a buffer descriptor (`s_buffer_load`).
    ScalarBuffer,
    /// Scalar memory by a 64-bit address (`s_load`): descriptor tables, constants.
    ScalarGlobal,
    /// `buffer_*` through a V#.
    Buffer,
    /// `global_*` / `flat_*` by a 64-bit address.
    Global,
    /// Per-lane private (`scratch_*`, or buffer ops on the scratch descriptor).
    Scratch,
    /// LDS (`ds_*`).
    Lds,
    /// GDS.
    Gds,
}

/// Address fields of a memory op beyond its argument values: the instruction's
/// immediate offset and, for buffer ops, which of the address dwords are an index and an
/// offset (`idxen`, `offen`; the address args are in ISA order: index, then offset).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Addr {
    /// LDS ops: `offset0 | offset1 << 8` (`read2`/`write2`: two offsets, scaled as the
    /// opcode name says).
    pub offset: i32,
    pub idxen: bool,
    pub offen: bool,
}

/// Where a descriptor came from. The resolved binding is `resource::Resources`'s; the
/// DIR keeps the value(s) carrying the descriptor dwords as the op's arguments and this
/// as the static summary T2/T3 refine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DescRef {
    /// The descriptor dwords are the op's first argument (a vector of 4 or 8 I32).
    Dwords,
}

/// Sampler reference, as [`DescRef`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampRef {
    /// The sampler dwords (4 x I32) follow the image descriptor in the arguments.
    Dwords,
}

/// The MIMG sample variants, by the ISA's name suffix: bias, LOD, level zero, derivatives,
/// compare, offset, clamp. Kept as the flags so `image_sample_c_d_o` etc. stay exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SampleMode {
    pub bias: bool,
    pub lod: bool,
    pub lz: bool,
    pub derivs: bool,
    pub compare: bool,
    pub offset: bool,
    pub clamp: bool,
    pub coarse_derivs: bool,
}

/// Image op details shared by samples, gathers, loads and stores (the MIMG fields that
/// change meaning).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageInfo {
    pub dim: u8,
    pub dmask: u8,
    pub unorm: bool,
    pub a16: bool,
    pub d16: bool,
    pub glc: bool,
    pub slc: bool,
    pub dlc: bool,
}

/// Export target (the `exp` instruction's), as in `io::Target` numbering of the ISA:
/// 0-7 MRT, 8 MRTZ, 9 NULL, 12-15 POS, 20-51 PARAM, 32-.. prim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpTarget(pub u8);

/// System values the hardware places in registers before the program starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SysVal {
    /// A register the hardware or a fetch routine set up on entry, by its ISA name: the
    /// meaning is `native::NativeProgram`'s and `io::Io`'s (user SGPRs, thread ids,
    /// barycentrics, vertex inputs). `dword` indexes multi-dword inputs.
    Input { reg: larp_shader::ir::Reg },
}

/// Atomic operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicOp {
    Swap,
    CmpSwap,
    Add,
    Sub,
    SMin,
    UMin,
    SMax,
    UMax,
    And,
    Or,
    Xor,
    Inc,
    Dec,
    FMin,
    FMax,
    FAdd,
}

/// Cross-lane permutation of a value (wave semantics explicit).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LaneShuffle {
    /// DPP row control (`dpp_ctrl`, row/bank masks, bound_ctrl, fetch-inactive).
    Dpp { ctrl: u16, row_mask: u8, bank_mask: u8, bound_ctrl: bool, fi: bool },
    /// DPP8 lane selects.
    Dpp8 { sel: u32, fi: bool },
    /// `ds_swizzle_b32` offset pattern.
    Swizzle { pattern: u16 },
    /// `v_permlane16_b32` / `v_permlanex16_b32` (selects are args).
    Permlane16 { x: bool, fi: bool, bound_ctrl: bool },
    /// `ds_permute_b32` (push) / `ds_bpermute_b32` (pull): address is an arg.
    Permute { backward: bool },
}

/// Ops. Unless said otherwise, args are the ISA's source order after modifiers have been
/// made explicit ([`Op::FNeg`], [`Op::FAbs`], [`Op::Clamp`] are separate instructions), and
/// vector-typed results apply per element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    // ---- values ----
    /// A constant; `bits` holds the raw bits of every element (low element first), each
    /// element `ty.scalar.bits()` wide.
    Const(Vec<u64>),
    /// Undefined value (a register read before any write that is not an input).
    Undef,
    /// A program input (see [`SysVal`]).
    SysVal(SysVal),
    /// Read a variable.
    VarGet(Var),
    /// Write a variable: arg 0.
    VarSet(Var),

    // ---- exact IEEE float ops (round to nearest even; denormals per the program mode) ----
    FAdd,
    FSub,
    FMul,
    /// Fused a*b+c, one rounding to the result type (`v_fma_mix*`: f32 args, an f16
    /// result).
    Fma,
    /// `v_mad_f32`/`v_mac_f32`: a*b rounded, then +c rounded (not fused).
    FMad,
    FNeg,
    FAbs,
    /// Clamp to [0, 1] (ISA clamp bit / `v_med3(x, 0, 1)` semantics: NaN → 0).
    Clamp,
    /// `ieee`: IEEE-754 minNum (sNaN quieting) vs the ISA's non-IEEE mode.
    FMin { ieee: bool },
    FMax { ieee: bool },
    FMed3 { ieee: bool },
    FCmp(Cc),
    /// Float→float conversion, rounding `round`.
    FCvt { round: Round },
    /// Float→int (`signed`), ISA saturating semantics (NaN → 0).
    FToI { signed: bool },
    /// Int→float (`signed`), round to nearest.
    IToF { signed: bool },
    /// Round to integral value in float.
    FRound(Round),
    /// `v_fract`: x - floor(x), ISA clamp below 1.0.
    Frac,
    Ldexp,
    /// `v_frexp_mant` / `v_frexp_exp`.
    FrexpMant,
    FrexpExp,
    /// `v_cvt_pkrtz_f16_f32`: two f32 → f16x2, round toward zero.
    CvtPkRtz,
    /// `v_cvt_pk*` integer/norm packs, by ISA name (rare; exact per ISA).
    CvtPk(&'static str),

    // ---- ISA-semantic float ops (kept until facts discharge them) ----
    /// `v_mul_legacy_f32`: 0 * anything (incl. Inf/NaN) = +0.
    MulLegacy,
    /// `v_mad_legacy_f32` / `v_fma_legacy_f32` (`fused`).
    MadLegacy { fused: bool },
    // Not bit-defined in DXIL: uninterpreted functions for proofs.
    Rcp,
    Rsq,
    Sqrt,
    Exp2,
    Log2,
    /// ISA `v_sin_f32`/`v_cos_f32`: argument in turns (x * 2π radians).
    Sin,
    Cos,
    /// Clamped `v_rcp_iflag` / `v_rcp_legacy` etc. by ISA name.
    RcpVariant(&'static str),
    CubeId,
    CubeSc,
    CubeTc,
    CubeMa,
    /// `v_dot2_*` / `v_dot4_*` by ISA name.
    Dot(&'static str),

    // ---- integer ----
    /// Wrapping add; the carry-out is a separate [`Op::AddCarry`].
    IAdd,
    ISub,
    /// a + b + carry_in (arg 2, I1): result.
    IAddC,
    /// a - b - borrow_in (arg 2, I1).
    ISubB,
    /// Carry-out (I1) of a + b (+ arg 2 if present).
    AddCarry,
    /// Borrow-out (I1) of a - b (- arg 2 if present).
    SubBorrow,
    /// Low (`hi == false`) or high half of the product.
    IMul { hi: bool, signed: bool },
    /// `v_mul_u32_u24` etc.: product of the low 24 bits (`hi`: bits 32-47).
    IMul24 { hi: bool, signed: bool },
    /// `v_mad_u32_u24`/`v_mad_i32_i24`: IMul24 + c.
    IMad24 { signed: bool },
    /// `v_mad_u64_u32` / `v_mad_i64_i32`: 64-bit result.
    IMad64 { signed: bool },
    /// Shift by arg 1 masked to the type's width - 1.
    Shl,
    LShr,
    AShr,
    And,
    Or,
    Xor,
    Not,
    /// a & !b
    AndNot,
    /// a | !b
    OrNot,
    Nand,
    Nor,
    Xnor,
    IMin { signed: bool },
    IMax { signed: bool },
    IMed3 { signed: bool },
    IAbs,
    INeg,
    ICmp(Cc),
    /// `s_bfe`/`v_bfe`: (src, offset, width) with ISA masking.
    Bfe { signed: bool },
    /// `v_bfi_b32`: (mask, a, b) = (mask & a) | (!mask & b).
    Bfi,
    /// `s_bfm`/`v_bfm`: ((1 << width) - 1) << offset.
    Bfm,
    BitCount,
    /// Bit reverse.
    BitRev,
    /// Find first set bit: `msb` from the top (`v_ffbh`), `signed` = first bit unlike sign.
    /// ISA semantics: -1 when none.
    FirstBit { msb: bool, signed: bool },
    /// `v_alignbit_b32`/`v_alignbyte_b32`: ({a,b} >> shift).
    AlignBit { bytes: bool },
    /// `v_perm_b32` byte permute.
    BytePerm,
    /// `v_lshl_add`, `v_add_lshl`, `v_lshl_or`, `v_and_or`, `v_or3`, `v_xor3`, `v_add3`,
    /// `v_xad`: kept as one op by ISA name (exact; T2 may split).
    Fused3(&'static str),
    /// `v_sad_*`, `v_msad_*`, `v_qsad*`, `v_mqsad*` by ISA name.
    Sad(&'static str),

    // ---- conversion / bits ----
    /// (cond: I1, a, b) → cond ? a : b.
    Select,
    /// Same bits, other type (sizes equal).
    Bitcast,
    /// Keep the low bits.
    Trunc,
    /// Widen; `signed` sign-extends.
    Ext { signed: bool },
    /// Build a vector from scalars (args in element order).
    Vector,
    /// Element `n` of a vector.
    Extract(u8),
    /// Replace element `n` (args: vector, element).
    Insert(u8),
    /// Elements of arg 0 (and arg 1 past its length), by index.
    Shuffle(Vec<u8>),

    // ---- lane ops ----
    /// The lane's index in the console wave (0..32 or 0..64), I32.
    LaneId,
    /// Value of the first active lane.
    ReadFirstLane,
    /// Value in lane arg 1 (uniform).
    ReadLane,
    /// Write arg 0 into lane arg 1 of arg 2 (`v_writelane`).
    WriteLane,
    /// Mask of active lanes whose I1 arg is set; `ty` is I32 (wave32) or I64 (wave64).
    Ballot,
    /// The largest (unsigned) arg over the active lanes.
    WaveMax,
    /// (cond: I1, x): `x` of the lowest active lane whose `cond` is set, in every lane
    /// (undefined when none is; `v_readfirstlane` with an empty EXEC reads lane 0). What a
    /// wave (scalar) register holds after a join lanes
    /// reach by different ways: the value of the way the console's wave took last.
    ReadFirstWhere,
    /// Lane's bit: is any active lane's I1 arg set / are all of them.
    WaveAny,
    WaveAll,
    /// Number of active lanes / lane id of the first active lane.
    ActiveCount,
    FirstActiveLane,
    /// Cross-lane read of arg 0 under a permutation (extra args: selects or addresses).
    /// A lane whose source lane is out of range, or inactive without `fi`, reads 0 with
    /// `bound_ctrl` and else the last arg (the old value); a DPP lane whose row or bank
    /// mask bit is clear also takes the last arg.
    Lanes(LaneShuffle),
    /// Whether this lane writes the result of an ALU op with DPP `shuffle`: its row and
    /// bank are enabled by the masks, and its source lane is valid (in range, and active
    /// or `fi`) or `bound_ctrl` is set. Lanes that do not write keep their old value.
    DppWrites(LaneShuffle),
    /// Pixel derivatives (`coarse`, x or y).
    Derivative { y: bool, coarse: bool },
    /// Whole-quad: is the I1 set in any of the quad's four lanes, inactive (helper or
    /// killed) lanes included (`s_wqm` on a mask, a pixel program's live mask).
    QuadAny,
    /// I1: this lane is a helper lane (it runs only so its quad has derivatives; it was
    /// never covered, so the console's live mask does not have it).
    IsHelper,

    // ---- memory / resources ----
    /// Load `ty` from `space`. Args: the descriptor (`<4 x i32>`) or 64-bit base address
    /// (`i64`), then the address dwords in ISA order (I32 each), then the scalar offset
    /// (`soffset`, I32) where the encoding has one. `name` is the ISA opcode (format, sign
    /// and width variants live there).
    Load { space: Space, name: &'static str, addr: Addr, format: Option<u8>, glc: bool, slc: bool, dlc: bool },
    /// As [`Op::Load`], with the data to store as the last arg.
    Store { space: Space, name: &'static str, addr: Addr, format: Option<u8>, glc: bool, slc: bool, dlc: bool },
    /// As [`Op::Load`], data (then compare value) last; returns the pre-op value when `ret`.
    Atomic { space: Space, name: &'static str, addr: Addr, op: AtomicOp, ret: bool },
    /// Args: (image desc, sampler desc, address components in ISA order).
    Sample { desc: DescRef, samp: SampRef, mode: SampleMode, info: ImageInfo },
    Gather { desc: DescRef, samp: SampRef, mode: SampleMode, info: ImageInfo },
    /// `image_load`, `image_load_mip`, ... by mip flag.
    ImageLoad { desc: DescRef, mip: bool, info: ImageInfo },
    ImageStore { desc: DescRef, mip: bool, info: ImageInfo },
    ImageAtomic { desc: DescRef, op: AtomicOp, ret: bool, info: ImageInfo },
    /// `image_get_resinfo` / `image_get_lod` by name.
    Query { name: &'static str, info: ImageInfo },
    /// `image_bvh_intersect_ray` (HOME-2979).
    BvhIntersect { a16: bool, b64: bool },
    /// Vertex/pixel parameter interpolation (`v_interp_*`): args (i/j or none).
    Interp { attr: u8, chan: u8, mode: &'static str },
    /// `exp`: args are up to 4 values (`compr`: two f16x2), `en` the enabled lanes mask.
    Export { target: ExpTarget, en: u8, compr: bool, done: bool, vm: bool },
    /// `s_barrier`.
    Barrier,
    /// `s_waitcnt`-free memory fence by ISA name (buffer_gl0_inv etc.): ordering only.
    Fence(&'static str),
    /// Pixel discard (`dx.op.discard`): in lanes where the I1 arg holds (no arg: every
    /// running lane), the pixel's outputs are dropped; the lane runs on as a helper (its
    /// quad's derivatives still see it). The lift places it where today's path discards: a
    /// lane outside a final export's EXEC, and a lane leaving without its final export.
    Kill,
    /// `s_sendmsg` and friends that have effects (GS emit/cut, done), and `s_setreg*`
    /// (a hardware register such as MODE set: args are the source values), by ISA name and
    /// imm.
    Message { name: &'static str, imm: u16 },

    // ---- escape hatch ----
    /// An ISA instruction the lifter does not understand, kept 1:1. Args are the register
    /// dwords it reads (ir order), results the dwords it writes (one I32 each, as a vector
    /// when several). `writes_exec` etc. are visible from the instruction itself.
    Machine(Box<Instruction>),
}

impl Op {
    /// Whether the op has an effect besides its result (must not be removed or reordered
    /// across another effect).
    pub fn has_effect(&self) -> bool {
        matches!(
            self,
            Op::VarSet(_)
                | Op::Store { .. }
                | Op::Atomic { .. }
                | Op::ImageStore { .. }
                | Op::ImageAtomic { .. }
                | Op::Export { .. }
                | Op::Barrier
                | Op::Fence(_)
                | Op::Kill
                | Op::Message { .. }
                | Op::Machine(_)
        )
    }
}

/// One instruction. `dst` is `None` iff `ty` is void.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inst {
    pub op: Op,
    pub ty: Ty,
    pub dst: Option<V>,
    pub args: Vec<V>,
    pub origin: Origin,
}

/// Structured control flow. Loops run until a `Break`; `Continue` goes to the loop's start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Region {
    Block(Vec<Inst>),
    /// `cond` is an I1 value. When it is a per-lane value the region is per-lane
    /// (divergent), as in HLSL.
    If { cond: V, then: Vec<Region>, els: Vec<Region> },
    Loop(Vec<Region>),
    Break,
    Continue,
    Return,
    /// Pixel discard: the lane leaves the program here.
    Discard,
}

/// Type, uniformity and definition site of one value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueInfo {
    pub ty: Ty,
    pub uniformity: Uniformity,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VarInfo {
    pub ty: Ty,
    /// Why it exists: the machine phi's value, or a structuriser flag.
    pub kind: VarKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarKind {
    /// A phi of the machine IR (its `ir::Value`s, low dword first).
    Phi { block: u32 },
    /// A structuriser flag (join or multi-exit loop).
    Flag,
}

/// One ISA dword value ↔ the DIR value holding it: `value` element `elem` (or the whole
/// value when it is a scalar), possibly reinterpreted (`bitcast`: the DIR type is not I32,
/// the dword is the raw bits; for 64-bit types `elem` picks the low/high dword as 0/1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    pub value: V,
    pub elem: u8,
}

/// The correspondence map T4 uses: every machine SSA dword that survives into DIR, and
/// every machine instruction's fate.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Correspondence {
    /// `ir::Value` index → where its 32 bits live in DIR.
    pub values: std::collections::HashMap<u32, Piece>,
    /// Lane masks (`ir::Value` of the low dword) → the I1 value of the lane's bit.
    pub masks: std::collections::HashMap<u32, V>,
    /// `ir::Value` index → the result of the DIR op that computes it, where that differs
    /// from what [`Self::values`] says the register holds afterwards: under a guard (the
    /// register keeps its old value in the other lanes: a select or a variable), or a d16
    /// load's half merged into its register. Equal to the machine value in the lanes where
    /// the op runs. Every op result that writes registers is here, so a backend can find
    /// the machine dwords of a sample, load or interpolation result vector element-wise.
    pub results: std::collections::HashMap<u32, Piece>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Function {
    pub wave64: bool,
    pub body: Vec<Region>,
    pub values: Vec<ValueInfo>,
    pub vars: Vec<VarInfo>,
    pub map: Correspondence,
    /// The INVARIANT slice (DESIGN.md 4.1): every value position, depth and clip/cull
    /// exports depend on (data, variables, and the conditions of the regions around
    /// them). It must be bit-identical across pipelines, so no pass may rewrite it: it is
    /// emitted as the reference emits it.
    pub invariant: std::collections::HashSet<V>,
    /// Values T2's facts proved need none of the reference lowering's exact-semantics
    /// scaffolding (FMax/FMin both-zero fixup, med3 NaN path): the emitter lowers these
    /// instructions as the bare DXIL op (T2 rules MM_NOFIX, MM_SIGN_SINK, MED3_NONAN).
    pub facts_native: std::collections::HashSet<V>,
}

impl Function {
    pub fn new(wave64: bool) -> Function {
        Function {
            wave64,
            body: Vec::new(),
            values: Vec::new(),
            vars: Vec::new(),
            map: Correspondence::default(),
            invariant: std::collections::HashSet::new(),
            facts_native: std::collections::HashSet::new(),
        }
    }

    pub fn new_value(&mut self, ty: Ty, uniformity: Uniformity) -> V {
        self.values.push(ValueInfo { ty, uniformity });
        V(self.values.len() as u32 - 1)
    }

    pub fn new_var(&mut self, ty: Ty, kind: VarKind) -> Var {
        self.vars.push(VarInfo { ty, kind });
        Var(self.vars.len() as u32 - 1)
    }

    pub fn ty(&self, v: V) -> Ty {
        self.values[v.0 as usize].ty
    }

    /// Every instruction in the body, in program order.
    pub fn insts(&self) -> Vec<&Inst> {
        fn walk<'a>(rs: &'a [Region], out: &mut Vec<&'a Inst>) {
            for r in rs {
                match r {
                    Region::Block(is) => out.extend(is.iter()),
                    Region::If { then, els, .. } => {
                        walk(then, out);
                        walk(els, out);
                    }
                    Region::Loop(b) => walk(b, out),
                    _ => {}
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.body, &mut out);
        out
    }

    /// Marks [`Self::invariant`]: the backward slice of the position (`exp pos0-3`: position
    /// and clip/cull distances) and depth (`exp mrtz`) exports.
    pub fn mark_invariant(&mut self) {
        self.mark_invariant_with(false);
    }

    /// [`Self::mark_invariant`], and with `branches` also the backward slice of every
    /// branch condition and kill: what the checker holds instruction-identical in a
    /// program that writes position/depth or discards (which pixels survive is shared
    /// with a depth prepass of the same draw).
    pub fn mark_invariant_with(&mut self, branches: bool) {
        let mut def: std::collections::HashMap<V, &Inst> = std::collections::HashMap::new();
        let mut sets: std::collections::HashMap<Var, Vec<&Inst>> = std::collections::HashMap::new();
        let mut work: Vec<V> = Vec::new();
        fn walk<'a>(
            rs: &'a [Region],
            branches: bool,
            conds: &mut Vec<V>,
            def: &mut std::collections::HashMap<V, &'a Inst>,
            sets: &mut std::collections::HashMap<Var, Vec<&'a Inst>>,
            work: &mut Vec<V>,
            set_conds: &mut std::collections::HashMap<*const Inst, Vec<V>>,
        ) {
            for r in rs {
                match r {
                    Region::Block(is) => {
                        for i in is {
                            if let Some(d) = i.dst {
                                def.insert(d, i);
                            }
                            if let Op::VarSet(v) = i.op {
                                sets.entry(v).or_default().push(i);
                                set_conds.insert(i as *const Inst, conds.clone());
                            }
                            if let Op::Export { target: ExpTarget(t), .. } = i.op
                                && (t == 8 || (12..=15).contains(&t))
                            {
                                work.extend(i.args.iter().copied());
                                work.extend(conds.iter().copied());
                            }
                            if branches && matches!(i.op, Op::Kill) {
                                work.extend(i.args.iter().copied());
                                work.extend(conds.iter().copied());
                            }
                        }
                    }
                    Region::If { cond, then, els } => {
                        if branches {
                            work.push(*cond);
                        }
                        conds.push(*cond);
                        walk(then, branches, conds, def, sets, work, set_conds);
                        walk(els, branches, conds, def, sets, work, set_conds);
                        conds.pop();
                    }
                    Region::Loop(b) => walk(b, branches, conds, def, sets, work, set_conds),
                    _ => {}
                }
            }
        }
        let mut set_conds = std::collections::HashMap::new();
        walk(&self.body, branches, &mut Vec::new(), &mut def, &mut sets, &mut work, &mut set_conds);
        let mut seen = std::collections::HashSet::new();
        let mut vars_seen = std::collections::HashSet::new();
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            let Some(i) = def.get(&v) else { continue };
            work.extend(i.args.iter().copied());
            if let Op::VarGet(var) = i.op
                && vars_seen.insert(var)
            {
                for s in sets.get(&var).into_iter().flatten() {
                    work.extend(s.args.iter().copied());
                    work.extend(set_conds.get(&(*s as *const Inst)).into_iter().flatten().copied());
                }
            }
        }
        self.invariant = seen;
    }

    /// Structural check: every value is defined once, with the type its table says, before
    /// every use in program order; conditions are I1; results exist exactly for non-void
    /// types. Uses follow the control-flow graph's dominance, not lexical scope: a value
    /// made inside an `If` arm may be read after it by lanes that ran the arm (the machine
    /// SSA the lift comes from guarantees every lane reading it did), and one made in a
    /// loop body after the loop (the lane's last iteration's).
    pub fn verify(&self) -> Result<(), String> {
        fn walk(f: &Function, rs: &[Region], scope: &mut Vec<V>, defined: &mut [bool]) -> Result<(), String> {
            for r in rs {
                match r {
                    Region::Block(is) => {
                        for i in is {
                            for a in &i.args {
                                if !defined.get(a.0 as usize).copied().unwrap_or(false) {
                                    return Err(format!("{a} used before it is defined ({:?})", i.op));
                                }
                            }
                            if i.dst.is_some() == i.ty.is_void() {
                                return Err(format!("{:?}: result and type disagree", i.op));
                            }
                            if let Some(d) = i.dst {
                                let k = d.0 as usize;
                                if k >= defined.len() || defined[k] {
                                    return Err(format!("{d} defined twice"));
                                }
                                if f.values[k].ty != i.ty {
                                    return Err(format!("{d}: type {} vs {}", i.ty, f.values[k].ty));
                                }
                                defined[k] = true;
                                scope.push(d);
                            }
                        }
                    }
                    Region::If { cond, then, els } => {
                        if !defined.get(cond.0 as usize).copied().unwrap_or(false) || f.ty(*cond) != Ty::I1 {
                            return Err(format!("if on {cond}"));
                        }
                        walk(f, then, scope, defined)?;
                        walk(f, els, scope, defined)?;
                    }
                    Region::Loop(b) => walk(f, b, scope, defined)?,
                    _ => {}
                }
            }
            Ok(())
        }
        let mut defined = vec![false; self.values.len()];
        walk(self, &self.body, &mut Vec::new(), &mut defined)
    }

    /// Instructions that survive dead-code removal: those with an effect, the conditions
    /// of regions, and everything they use (through variables), transitively. A size
    /// measure of what the lift says the shader computes; constants, bitcasts and other
    /// free ops included.
    pub fn live_insts(&self) -> usize {
        let insts = self.insts();
        let mut def: std::collections::HashMap<V, usize> = std::collections::HashMap::new();
        let mut sets: std::collections::HashMap<Var, Vec<usize>> = std::collections::HashMap::new();
        for (k, i) in insts.iter().enumerate() {
            if let Some(d) = i.dst {
                def.insert(d, k);
            }
            if let Op::VarSet(v) = i.op {
                sets.entry(v).or_default().push(k);
            }
        }
        let mut live = vec![false; insts.len()];
        let mut work: Vec<usize> = Vec::new();
        for (k, i) in insts.iter().enumerate() {
            if i.op.has_effect() && !matches!(i.op, Op::VarSet(_)) {
                work.push(k);
            }
        }
        fn conds(rs: &[Region], out: &mut Vec<V>) {
            for r in rs {
                match r {
                    Region::If { cond, then, els } => {
                        out.push(*cond);
                        conds(then, out);
                        conds(els, out);
                    }
                    Region::Loop(b) => conds(b, out),
                    _ => {}
                }
            }
        }
        let mut cs = Vec::new();
        conds(&self.body, &mut cs);
        work.extend(cs.iter().filter_map(|c| def.get(c).copied()));
        while let Some(k) = work.pop() {
            if std::mem::replace(&mut live[k], true) {
                continue;
            }
            let i = insts[k];
            work.extend(i.args.iter().filter_map(|a| def.get(a).copied()));
            if let Op::VarGet(v) = i.op {
                work.extend(sets.get(&v).into_iter().flatten().copied());
            }
        }
        live.iter().filter(|&&x| x).count()
    }

    /// Number of [`Op::Machine`] instructions (0 = fully lifted).
    pub fn machine_ops(&self) -> usize {
        self.insts().iter().filter(|i| matches!(i.op, Op::Machine(_))).count()
    }
}

impl fmt::Display for V {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

impl fmt::Display for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "${}", self.0)
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_void() {
            return f.write_str("void");
        }
        let s = match self.scalar {
            Scalar::I1 => "i1",
            Scalar::I16 => "i16",
            Scalar::I32 => "i32",
            Scalar::I64 => "i64",
            Scalar::F16 => "f16",
            Scalar::F32 => "f32",
            Scalar::F64 => "f64",
        };
        if self.lanes == 1 { f.write_str(s) } else { write!(f, "<{} x {s}>", self.lanes) }
    }
}
