//! The mid-level IR: typed SSA values with an explicit vector width, `dx.op`
//! intrinsics named by an enum, and control flow as a tree of structured
//! regions (`If`, `Loop`, `Break`, `Continue`, `Return`), the way NIR keeps
//! it. Recognised idioms are annotations ([`crate::idiom`]), not operations.
//!
//! Values that a region boundary carries (the lowering's phis, and values
//! whose definition does not dominate a use once the regions are fixed) are
//! function variables ([`Op::VarGet`]/[`Op::VarSet`]); the lowerings make
//! them SSA again (minimal phis, Braun et al. 2013).

use crate::bridge::{ConstDef, Snapshot, TyDef, Val};

/// A type: a bridge type (scalar, handle, struct, pointer) and a vector width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Ty {
    pub base: u32,
    pub lanes: u8,
}

impl Ty {
    pub fn scalar(base: u32) -> Ty {
        Ty { base, lanes: 1 }
    }
    pub fn vec(self, lanes: u8) -> Ty {
        Ty { base: self.base, lanes }
    }
    pub fn elem(self) -> Ty {
        Ty { base: self.base, lanes: 1 }
    }
}

/// An operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Arg {
    /// An instruction's value.
    I(u32),
    /// A constant ([`Func::consts`]; the bridge's ids, new ones after them).
    C(u32),
    /// A global or a function.
    X(Val),
}

/// What an intrinsic does to memory and lanes (from its `dx.op` attribute).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    /// A function of its arguments.
    Pure,
    /// Reads memory: equal calls give equal results only without a write between.
    Reads,
    /// Writes memory, synchronises, or reads other lanes.
    Writes,
}

/// The `dx.op` families the passes reason about by name; every other
/// intrinsic is [`DxOp::Other`] with its opcode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DxOp {
    FAbs,
    Saturate,
    Sqrt,
    Rsqrt,
    Frc,
    Exp,
    Log,
    Sin,
    Cos,
    RoundNe,
    RoundNi,
    RoundPi,
    RoundZ,
    FMax,
    FMin,
    UMax,
    UMin,
    IMax,
    IMin,
    FMad,
    Fma,
    IMad,
    UMad,
    Ibfe,
    Ubfe,
    Bfi,
    CountBits,
    FirstbitLo,
    FirstbitHi,
    LegacyF16ToF32,
    LegacyF32ToF16,
    RawBufferLoad,
    RawBufferStore,
    BufferLoad,
    BufferStore,
    TextureLoad,
    TextureStore,
    Sample,
    SampleLevel,
    SampleGrad,
    SampleCmpLevelZero,
    SampleCmpLevel,
    TextureGather,
    TextureGatherCmp,
    CbufferLoadLegacy,
    CreateHandleFromHeap,
    CreateHandleFromBinding,
    AnnotateHandle,
    GetDimensions,
    ThreadId,
    GroupId,
    ThreadIdInGroup,
    FlattenedThreadIdInGroup,
    Barrier,
    WaveGetLaneIndex,
    WaveReadLaneAt,
    WaveReadLaneFirst,
    WaveActiveBallot,
    WaveActiveBit,
    WaveActiveOp,
    WaveAllTrue,
    WaveAnyTrue,
    QuadReadLaneAt,
    QuadOp,
    AtomicBinOp,
    AtomicCompareExchange,
    Other(u32),
}

impl DxOp {
    pub fn from_opcode(op: u32) -> DxOp {
        use DxOp::*;
        match op {
            6 => FAbs,
            7 => Saturate,
            12 => Cos,
            13 => Sin,
            21 => Exp,
            22 => Frc,
            23 => Log,
            24 => Sqrt,
            25 => Rsqrt,
            26 => RoundNe,
            27 => RoundNi,
            28 => RoundPi,
            29 => RoundZ,
            31 => CountBits,
            32 => FirstbitLo,
            33 => FirstbitHi,
            35 => FMax,
            36 => FMin,
            37 => IMax,
            38 => IMin,
            39 => UMax,
            40 => UMin,
            46 => FMad,
            47 => Fma,
            48 => IMad,
            49 => UMad,
            51 => Ibfe,
            52 => Ubfe,
            53 => Bfi,
            59 => CbufferLoadLegacy,
            60 => Sample,
            62 => SampleLevel,
            63 => SampleGrad,
            64 => SampleCmpLevel,
            65 => SampleCmpLevelZero,
            66 => TextureLoad,
            67 => TextureStore,
            68 => BufferLoad,
            69 => BufferStore,
            72 => GetDimensions,
            73 => TextureGather,
            74 => TextureGatherCmp,
            78 => AtomicBinOp,
            79 => AtomicCompareExchange,
            80 => Barrier,
            93 => ThreadId,
            94 => GroupId,
            95 => ThreadIdInGroup,
            96 => FlattenedThreadIdInGroup,
            111 => WaveGetLaneIndex,
            114 => WaveAllTrue,
            113 => WaveAnyTrue,
            116 => WaveActiveBallot,
            117 => WaveReadLaneAt,
            118 => WaveReadLaneFirst,
            119 => WaveActiveOp,
            120 => WaveActiveBit,
            122 => QuadReadLaneAt,
            123 => QuadOp,
            130 => LegacyF32ToF16,
            131 => LegacyF16ToF32,
            139 => RawBufferLoad,
            140 => RawBufferStore,
            216 => AnnotateHandle,
            217 => CreateHandleFromBinding,
            218 => CreateHandleFromHeap,
            o => Other(o),
        }
    }

    /// The `dx.op` opcode.
    pub fn code(self) -> u32 {
        match self {
            DxOp::Other(o) => o,
            op => (0..300u32).find(|&o| DxOp::from_opcode(o) == op).expect("named opcode"),
        }
    }

    /// Whether it maps lanes of equal-width operands to lanes of its result,
    /// so a vector form is the same calls side by side.
    pub fn elementwise(self) -> bool {
        use DxOp::*;
        matches!(
            self,
            FAbs | Saturate
                | Sqrt
                | Rsqrt
                | Frc
                | Exp
                | Log
                | Sin
                | Cos
                | RoundNe
                | RoundNi
                | RoundPi
                | RoundZ
                | FMax
                | FMin
                | UMax
                | UMin
                | IMax
                | IMin
                | FMad
                | Fma
                | IMad
                | UMad
                | Ibfe
                | Ubfe
                | Bfi
                | CountBits
                | FirstbitLo
                | FirstbitHi
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Op {
    /// LLVM binary operation (code as `bitcode::Bin`), lane by lane.
    Bin(u8, Arg, Arg),
    Cast(u8, Arg),
    Cmp(u8, Arg, Arg),
    Select(Arg, Arg, Arg),
    /// A `dx.op` call: the declared function, the opcode as an enum, the
    /// arguments after the opcode. On a vector type, lane by lane.
    Call { func: u32, op: DxOp, args: Vec<Arg> },
    /// A field of a struct result (`extractvalue`).
    Field(Arg, u32),
    Gep(u32, Arg, Vec<Arg>),
    Load(Arg),
    Store(Arg, Arg),
    Rmw(u8, Arg, Arg),
    CmpXchg(Arg, Arg, Arg),
    /// A vector from scalars.
    Pack(Vec<Arg>),
    /// One lane of a vector.
    Lane(Arg, u8),
    VarGet(u32),
    VarSet(u32, Arg),
    /// Only between lifting and structuring.
    Phi(Vec<(Arg, usize)>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inst {
    pub ty: Ty,
    pub op: Op,
}

/// A structured region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Node {
    /// Straight-line instructions.
    Code(Vec<u32>),
    If {
        cond: Arg,
        then: Vec<Node>,
        els: Vec<Node>,
    },
    /// Runs its body until a [`Node::Break`] of this loop.
    Loop { body: Vec<Node> },
    Break,
    Continue,
    Return,
}

/// One program: the module's tables (as the bridge gave them) and the code.
#[derive(Debug, Clone)]
pub struct Func {
    pub types: Vec<TyDef>,
    pub consts: Vec<(u32, ConstDef)>,
    /// The bridge's constant count: ids from here on are new.
    pub bridge_consts: usize,
    pub snapshot: Snapshot,
    pub insts: Vec<Inst>,
    /// Types of the function variables.
    pub vars: Vec<Ty>,
    pub body: Vec<Node>,
    pub const_index: std::collections::HashMap<(u32, ConstDef), u32>,
    /// The variables that flag a join (`structurize`): a lowering without
    /// structure may branch straight to the join instead.
    pub flag_vars: std::collections::HashSet<u32>,
}

impl Func {
    pub fn push(&mut self, ty: Ty, op: Op) -> u32 {
        self.insts.push(Inst { ty, op });
        self.insts.len() as u32 - 1
    }

    pub fn konst(&mut self, ty: u32, c: ConstDef) -> Arg {
        if self.const_index.is_empty() {
            for (i, k) in self.consts.iter().enumerate() {
                self.const_index.entry(k.clone()).or_insert(i as u32);
            }
        }
        if let Some(&i) = self.const_index.get(&(ty, c.clone())) {
            return Arg::C(i);
        }
        self.consts.push((ty, c.clone()));
        let i = self.consts.len() as u32 - 1;
        self.const_index.insert((ty, c), i);
        Arg::C(i)
    }

    pub fn const_int(&self, a: Arg) -> Option<i64> {
        match a {
            Arg::C(c) => match self.consts[c as usize].1 {
                ConstDef::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    pub fn const_f32(&self, a: Arg) -> Option<u32> {
        match a {
            Arg::C(c) => match self.consts[c as usize].1 {
                ConstDef::Float(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    pub fn is_undef(&self, a: Arg) -> bool {
        matches!(a, Arg::C(c) if self.consts[c as usize].1 == ConstDef::Undef)
    }

    pub fn ty_of(&self, a: Arg) -> Ty {
        match a {
            Arg::I(i) => self.insts[i as usize].ty,
            Arg::C(c) => Ty::scalar(self.consts[c as usize].0),
            Arg::X(Val::Global(g)) => Ty::scalar(
                self.snapshot
                    .types
                    .iter()
                    .position(|t| *t == TyDef::Ptr(self.snapshot.globals[g as usize].ty, self.snapshot.globals[g as usize].space))
                    .map_or(u32::MAX, |p| p as u32),
            ),
            Arg::X(_) => Ty::scalar(u32::MAX),
        }
    }

    pub fn type_def(&self, t: u32) -> &TyDef {
        &self.types[t as usize]
    }

    pub fn is_float(&self, t: Ty) -> bool {
        matches!(self.types.get(t.base as usize), Some(TyDef::Float | TyDef::Half | TyDef::Double))
    }

    pub fn int_bits(&self, t: Ty) -> Option<u32> {
        match self.types.get(t.base as usize) {
            Some(TyDef::Int(b)) => Some(*b),
            _ => None,
        }
    }

    pub fn find_type(&self, t: &TyDef) -> Option<u32> {
        self.types.iter().position(|x| x == t).map(|p| p as u32)
    }

    /// Every operand of an operation.
    pub fn args(op: &Op) -> Vec<Arg> {
        match op {
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::Rmw(_, a, b) => vec![*a, *b],
            Op::Cast(_, a) | Op::Field(a, _) | Op::Load(a) | Op::Lane(a, _) | Op::VarSet(_, a) => vec![*a],
            Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => vec![*a, *b, *c],
            Op::Call { args, .. } | Op::Pack(args) => args.clone(),
            Op::Gep(_, p, a) => std::iter::once(*p).chain(a.iter().copied()).collect(),
            Op::VarGet(_) => vec![],
            Op::Phi(a) => a.iter().map(|x| x.0).collect(),
        }
    }

    pub fn args_mut(op: &mut Op) -> Vec<&mut Arg> {
        match op {
            Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::Rmw(_, a, b) => vec![a, b],
            Op::Cast(_, a) | Op::Field(a, _) | Op::Load(a) | Op::Lane(a, _) | Op::VarSet(_, a) => vec![a],
            Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => vec![a, b, c],
            Op::Call { args, .. } | Op::Pack(args) => args.iter_mut().collect(),
            Op::Gep(_, p, a) => std::iter::once(p).chain(a.iter_mut()).collect(),
            Op::VarGet(_) => vec![],
            Op::Phi(a) => a.iter_mut().map(|x| &mut x.0).collect(),
        }
    }

    /// The bridge's attribute of a declared function.
    pub fn effect_of_func(&self, func: u32) -> Effect {
        match self.snapshot.funcs[func as usize].attr {
            Some(1) => Effect::Pure,
            Some(3) => Effect::Reads,
            _ => Effect::Writes,
        }
    }

    /// What an instruction does beyond making its value.
    pub fn effect(&self, i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Call { func, op, .. } => {
                // Lane reads, votes, prefixes, derivatives: what they see depends
                // on which lanes run them there, so they neither move nor merge.
                if let DxOp::Other(o) = op
                    && matches!(o, 83..=86 | 110 | 112 | 115 | 121 | 135 | 136 | 165..=167 | 222)
                {
                    return Effect::Writes;
                }
                if matches!(
                    op,
                    DxOp::WaveReadLaneAt
                        | DxOp::WaveReadLaneFirst
                        | DxOp::WaveActiveBallot
                        | DxOp::WaveActiveBit
                        | DxOp::WaveActiveOp
                        | DxOp::WaveAllTrue
                        | DxOp::WaveAnyTrue
                        | DxOp::QuadReadLaneAt
                        | DxOp::QuadOp
                ) {
                    return Effect::Writes;
                }
                self.effect_of_func(*func)
            }
            Op::Load(_) => Effect::Reads,
            Op::Store(..) | Op::Rmw(..) | Op::CmpXchg(..) | Op::VarSet(..) => Effect::Writes,
            Op::VarGet(_) => Effect::Reads,
            _ => Effect::Pure,
        }
    }

    /// Every instruction the tree holds, in order.
    pub fn walk(&self) -> Vec<u32> {
        fn go(n: &[Node], out: &mut Vec<u32>) {
            for x in n {
                match x {
                    Node::Code(c) => out.extend(c),
                    Node::If { then, els, .. } => {
                        go(then, out);
                        go(els, out);
                    }
                    Node::Loop { body } => go(body, out),
                    _ => {}
                }
            }
        }
        let mut out = Vec::new();
        go(&self.body, &mut out);
        out
    }
}
