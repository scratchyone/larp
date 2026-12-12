//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value, bitcasts through `select` of free
//!   bitcasts) give their operand, `i32` block-entry PHIs strictly carrying
//!   `f32` bitcasts are retyped to `f32`, monotone guarded-demand unwraps
//!   redundant `select` guards, and empty trampolines/dead diamonds collapse
//!   in [`Module::simplify_cfg`]. Float arithmetic is left alone: `x + 0.0`
//!   and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a comparison in either operand order, a register read as a float
//!   again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the canonical
//!   comparison and its opposite). The lowering branches on a lane's
//!   condition and then guards each instruction behind the branch with the
//!   same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//! - [`COALESCE`]: merges contiguous intra-block scalar `rawBufferLoad.f32`
//!   calls (`mask = 1`, `align = 4`) on the same `(handle, base, shift)` into
//!   wide `mask = 3/7/15` loads (`Load2`/`Load3`/`Load4`).
//! - [`WRAP`]: after [`COALESCE`], the carry of an add that cannot wrap (by
//!   the upper bounds [`FOLD`] proves) is 0, so `shifted(off, shift)`
//!   (`lower.rs`: `off + shift`, or `off` where that sum wraps) is the sum;
//!   and a `shifted(off, shift)` clamped to `k < 2^31` with `shift <= k`
//!   is `umin(off, k - shift) + shift`, the same value for every `off`
//!   (see [`Module::unwrap_shifted`]).
//! - [`FINITE_MUL`]: eliminates or narrows `v_mul_legacy_f32` zero-guards
//!   (`select(a == 0 || b == 0, +0.0, a * b)`) whenever sound float interval
//!   analysis proves `0 * Inf` / `0 * NaN` cannot occur and `-0.0` is either
//!   impossible or unobservable at every use.
//!
//! - [`HOIST`]: one instruction for the values several blocks compute
//!   that none of them runs before the others (the two sides of a branch,
//!   blocks after one another below a branch): the first one moves to the
//!   end of the block above all of them (their nearest common dominator)
//!   where everything it reads is already made there, and the others give
//!   its result. Only what has no effect and cannot fault wherever it runs:
//!   integer and float arithmetic but division and remainder of integers,
//!   compares, selects, casts, parts of results, handles of
//!   bindings and of heap slots the index of which is clamped into the
//!   heap, and reads of the stage's lists of view slots (`t<SLOT_TABLES>`:
//!   a view of the scratch chunk that holds them, whose bounds make a read
//!   past them zero, and no view of the title's lies in it, so no store
//!   changes them). The value is the same wherever it is made: what it
//!   reads is made in a block above the new place, and every path to an
//!   old place passes the new one after the last time anything it reads
//!   was made (else that path would not pass the new place at all). Wave,
//!   quad and derivative operations stay where they are.
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

mod guarded_facts;
mod mesh_pso;
mod msps;

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::shader::{
    CONSTANTS_REACH, ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, heap_view_slot,
};

/// Handle category for guarded same-BB `rawBufferLoad.i32(mask=1)` coalescing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CoalesceHandle {
    /// Host-managed fixed raw tables (`t252`, `t253`, `t255`): non-straddling.
    HostTable,
    /// `SLOT_MEMORY` (`t254`, 64 KiB pages) or a direct `heap_view_slot()`
    /// heap raw SRV: coalesce strictly inside one 16B-aligned granule.
    AlignedGranule16,
}

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Merges contiguous intra-block scalar `rawBufferLoad.f32` calls into wide loads.
pub const COALESCE: u32 = 128;
/// Carries of adds that cannot wrap, and clamped shifted offsets as one
/// clamp and an add (after [`COALESCE`], whose patterns they are).
pub const WRAP: u32 = 256;

/// How deep [`WRAP`] follows operands for an upper bound.
const WRAP_DEPTH: u32 = 8;
/// Eliminates or narrows provably redundant `v_mul_legacy_f32` zero-guards.
pub const FINITE_MUL: u32 = 512;
/// One instruction for a value several blocks compute, in the block above
/// them all.
pub const HOIST: u32 = 1024;
/// With [`FOLD`]: comparisons keyed in one canonical operand order (for
/// [`REUSE`] and [`FACTS`]), `i32` loop joins of float bits retyped to
/// `f32`, guards a value's every reader already implies unwrapped
/// (`guarded_facts`), and empty or one-way blocks folded into their
/// neighbours ([`Module::simplify_cfg`]); larp#781.
pub const CFG: u32 = 2048;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Wave64-to-Wave32 barrier reduction: skips split-wave LDS barriers where
/// neither a prior read nor a conflicting write occurred since the last kept
/// barrier, batches independent intra-block half-wave exchanges into a single
/// barrier with ping-pong double-buffered LDS slots, and merges adjacent
/// barriers with no intervening memory operations.
pub const WAVE_BARRIERS: u32 = 4096;
/// Lowers RNE `f16_bits_nearest` via `dx.op.legacyF32ToF16` after exact f32
/// RNE rounding (`(|f| + c) - c`), with exact overflow and NaN-payload selects.
pub const F16_HW_NEAREST: u32 = 8192;
/// Bitwise/fcmp algebraic identities in `FOLD` and transitive `-0.0`-sink
/// propagation in `FINITE_MUL`.
pub const BIT_ALG: u32 = 16384;
/// Lowers `v_bfe_u32`/`v_bfe_i32` and `s_bfe_u32`/`s_bfe_i32` directly to
/// native DXIL `dx.op.tertiary.i32` `Ubfe` (52) / `Ibfe` (51).
pub const NATIVE_BFE: u32 = 32768;
/// Lowers hot scalar and packed FP16 & I16 shader operations to native SM 6.2+
/// `half` and `i16` DXIL (`Native16BitOps`) when supported by the host GPU.
pub const NATIVE_16BIT: u32 = 65536;
/// Unified bitcast-carrier (`Phi` + `Select`) retyping in both directions
/// (`i32 <-> f32`, `i16 <-> f16`), `rawBufferLoad.f32` -> `.i32` retyping when
/// all extracted lanes are integer-bitcast, `Select` boolean/negated-condition
/// canonicalization, and single-use `lshr + and` -> `Ubfe` fusion.
pub const BITCAST_CARRIERS: u32 = 131072;
/// Exact min-cut bitcast-carrier (`Phi` + `Select` + `WaveReadLane*`) retyping,
/// cost-based `rawBufferLoad.f32` -> `.i32` retyping, and float bit-pattern
/// folding (`isnan`/`ord`/`FAbs`/`|x|==0`).
pub const MINCUT_RETYPE: u32 = 262144;
/// Deep guarded-demand (`i1` select/or/xor + `Phi` branch edges), native DXIL
/// fusion (`FMad`/`IMad`/`IMin`/`IMax`/`UMin`/`UMax`/`Ubfe`/`Ibfe`/`Bfi`),
/// shared-condition nested-select merging, exact `fneg`/`icmp(select)` folds,
/// pure `waveGetLaneIndex`, and `-0.0` sink refinements.
pub const GUARDED_FUSE: u32 = 524288;
/// Hot Mesh + Pixel shader optimizations: `quadReadLaneAt`/`quadOp` min-cut
/// bitcast-carrier retyping, constant-index `createHandleFromHeap` & pure float
/// DXIL op hoisting, pure `isHelperLane`, `FAbs`-aware & loop-`Phi` fixpoint
/// `FMax`/`FMin` signed-zero fixup elimination, `fcmp(select)` & integer
/// `add(add(x,c1),c2)` folding, and `rawBufferLoad.i32` coalescing.
pub const MS_PS_HOT: u32 = 1_048_576;
/// Hot Compute shader optimizations: `SLOT_MEMORY` page-table `fixed_read` GVN
/// & `SLOT_SHIFTS`/`SLOT_MEMORY` hoisting, exact `lshr(or/xor/and/add)` &
/// 64-bit zero-extended shift narrowing, `urem`/`udiv` power-of-two & `UMin`
/// range folds, `Saturate(FMax/FMin(x, x))` & non-NaN `FMax/FMin(x, x)` folds,
/// and cold-branch sinking of single-target-only pure instructions.
pub const CS_HOT: u32 = 2_097_152;
/// Structural Mega-Mesh + Pixel PSO optimizations: 64-bit packed equality
/// narrowing, zombie waterfall-loop elimination, loop-invariant code motion,
/// phi-aware CFG simplification & tiny pure-ALU if-conversion, non-speculative
/// anticipable read-only SRV load hoisting, `select` branch fact learning,
/// `legacy_mul` constant-factor guard narrowing, and dominator-tree late
/// sinking.
pub const MESH_PSO_OPT: u32 = 4_194_304;
/// Mesh + Pixel register pressure: after every other pass, cheap integer
/// values (adds, shifts, masks, clamps), pixel inputs and thread indices a
/// dominating block made for uses in later blocks are made again at those
/// uses when at most one of the leaves they are made of is not already live
/// there, so no program point holds more values than before
/// (`msps::remat_cheap_values`).
pub const MS_PS_REMAT: u32 = 8_388_608;
/// Mesh + Pixel lane reads of uniform values: `waveReadLaneFirst`,
/// `waveReadLaneAt`, `quadReadLaneAt` and `quadOp` of a value every lane
/// (helper lanes included) computes the same (constants, constant buffers,
/// the group, and reads of views nothing in the draw writes at such places)
/// are that value ([`Module::eliminate_uniform_wave_reads`] in its graphics
/// form).
pub const MS_PS_UNIFORM: u32 = 16_777_216;
/// The passes over the module.
pub const MODULE: u32 = DEAD
    | FOLD
    | REUSE
    | FACTS
    | LOADS
    | FIXED
    | COALESCE
    | WRAP
    | FINITE_MUL
    | HOIST
    | CFG
    | WAVE_BARRIERS
    | BIT_ALG
    | BITCAST_CARRIERS
    | MINCUT_RETYPE
    | GUARDED_FUSE
    | MS_PS_HOT
    | CS_HOT
    | MESH_PSO_OPT
    | MS_PS_REMAT
    | MS_PS_UNIFORM;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST | F16_HW_NEAREST | NATIVE_BFE | NATIVE_16BIT;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A native 16-bit type (`half` or `i16`), as a result or an operand.
    pub native_16bit: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
    /// Comparisons keyed by [`canonical_cmp`] ([`CFG`]).
    canon: bool,
}

#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], canon: bool, i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            let (p, a, b) = if canon { canonical_cmp(*p, *a, *b) } else { (*p, *a, *b) };
            h.add(2);
            h.add(u64::from(p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            for a in args {
                a.hash(&mut h);
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(insts: &[Inst], types: &[TypeDef], canon: bool, a_idx: u32, b_idx: u32) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (&Op::Cmp(p1, x1, y1), &Op::Cmp(p2, x2, y2)) if canon => {
            canonical_cmp(p1, x1, y1) == canonical_cmp(p2, x2, y2)
        }
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => p1 == p2 && x1 == x2 && y1 == y2,
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => f1 == f2 && args1 == args2,
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, self.canon, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, self.canon, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
}

/// [`HOIST`]: what makes two instructions it may move one value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Moved {
    Bin(u8, Ty, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`usize::MAX` for unreachable blocks).
    idom: Vec<usize>,
}

fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        if cur == 0 {
            return false;
        }
        cur = idom[cur];
    }
}

/// Canonical `(pred, a, b)` for comparison equivalence: symmetric predicates
/// order operands `a <= b`, and greater-than predicates flip to less-than by
/// swapping `(a, b)`. Preserves IEEE-754 NaN semantics for every float
/// predicate (ordered stays ordered, unordered stays unordered).
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    match p {
        pred::EQ
        | pred::NE
        | pred::OEQ
        | pred::UEQ
        | pred::ONE
        | pred::UNE
        | pred::ORD
        | pred::UNO => {
            if b < a {
                (p, b, a)
            } else {
                (p, a, b)
            }
        }
        pred::IUGT => (pred::IULT, b, a),
        pred::IUGE => (pred::IULE, b, a),
        pred::SGT => (pred::SLT, b, a),
        pred::SGE => (pred::SLE, b, a),
        pred::OGT => (pred::OLT, b, a),
        pred::OGE => (pred::OLE, b, a),
        pred::UGT => (pred::ULT, b, a),
        pred::UGE => (pred::ULE, b, a),
        _ => (p, a, b),
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn half_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let e = u32::from((h >> 10) & 0x1F);
    let m = u32::from(h & 0x3FF);
    let bits = match (e, m) {
        (0, 0) => sign,
        (0, _) => {
            let shift = m.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | ((m << (shift + 13)) & 0x7F_FFFF)
        }
        (31, 0) => sign | 0x7F80_0000,
        (31, _) => sign | 0x7FC0_0000 | (m << 13),
        _ => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        let guarded_fuse = passes & GUARDED_FUSE != 0;
        let ms_ps_hot = passes & MS_PS_HOT != 0;
        let cs_hot = passes & CS_HOT != 0;
        let mesh_pso_opt = passes & MESH_PSO_OPT != 0;
        if mesh_pso_opt {
            self.narrow_packed_i64_eq();
            if self.eliminate_zombie_waterfall_loops() && passes & DEAD != 0 {
                self.drop_dead_insts();
            }
            if passes & HOIST != 0 {
                self.licm(guarded_fuse, ms_ps_hot, false, cs_hot);
            }
        }
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | HOIST) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            let cfg = passes & CFG != 0 && passes & FOLD != 0;
            for _ in 0..if cfg { 6 } else { 4 } {
                let mut changed = passes & FOLD != 0 && self.factor_select_i1();
                changed |= self.merge(passes & !WRAP);
                if passes & LOADS != 0 {
                    changed |= self.coalesce_post_clamp_loads();
                }
                if mesh_pso_opt {
                    changed |= self.narrow_packed_i64_eq();
                    changed |= self.eliminate_zombie_waterfall_loops();
                }
                if passes & HOIST != 0 {
                    changed |= self.hoist(guarded_fuse, ms_ps_hot, cs_hot);
                    if mesh_pso_opt {
                        changed |= self.licm(guarded_fuse, ms_ps_hot, false, cs_hot);
                    }
                }
                if cfg {
                    if passes & MINCUT_RETYPE != 0 {
                        changed |= self.fold_float_bit_patterns(false);
                        changed |= self.retype_bitcast_carriers_mincut_all(ms_ps_hot);
                    } else if passes & BITCAST_CARRIERS != 0 {
                        changed |= self.retype_bitcast_carriers_all();
                    } else {
                        changed |= self.retype_float_phis();
                    }
                    changed |= self.simplify_guarded_uses(guarded_fuse);
                    if guarded_fuse {
                        changed |= self.merge_nested_selects();
                    }
                }
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if cfg {
                    // Drop dead ALU and unread phis first so dead diamonds
                    // become empty trampolines for `simplify_cfg`.
                    let reached = (passes & DEAD != 0).then(|| self.drop_dead_insts());
                    changed |= self.simplify_cfg(reached, passes & BIT_ALG != 0, mesh_pso_opt);
                    changed |= self.thread_phi_trampolines();
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & COALESCE != 0 && self.coalesce_raw_loads(ms_ps_hot, cs_hot) {
            if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                self.merge(passes & !WRAP);
            }
        }
        // The bounds come from FOLD's analysis, and the carries it folds
        // only once FOLD runs.
        if passes & WRAP != 0 && passes & FOLD != 0 {
            self.unwrap_shifted();
            for _ in 0..4 {
                let mut changed = self.merge(passes);
                changed |= self.prune();
                if !changed {
                    break;
                }
            }
        }
        if cs_hot && passes & (FIXED | LOADS) != 0 && self.forward_overlapping_raw_loads(passes) {
            if passes & DEAD != 0 {
                self.drop_dead_insts();
            }
            if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                self.merge(passes);
            }
        }
        if ((self.is_compute && cs_hot)
            || (self.is_mesh_or_pixel && passes & MS_PS_UNIFORM != 0))
            && self.eliminate_uniform_wave_reads(
                self.is_mesh_or_pixel && !self.is_compute,
                self.is_mesh_or_pixel && passes & MS_PS_UNIFORM != 0,
            )
        {
            if passes & DEAD != 0 {
                self.drop_dead_insts();
            }
            if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                self.merge(passes);
            }
        }
        if passes & FINITE_MUL != 0 {
            let bit_alg = passes & BIT_ALG != 0;
            let deep_nz = passes & MINCUT_RETYPE != 0;
            let mut mul_changed = false;
            let max_iters = if deep_nz { 4 } else if bit_alg { 2 } else { 1 };
            for _ in 0..max_iters {
                if !self.simplify_legacy_mul(
                    bit_alg,
                    deep_nz,
                    guarded_fuse,
                    ms_ps_hot,
                    cs_hot,
                    mesh_pso_opt,
                ) {
                    break;
                }
                mul_changed = true;
                if bit_alg && passes & DEAD != 0 {
                    self.drop_dead_insts();
                }
            }
            if mul_changed && passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                self.merge(passes);
            }
        }
        if passes & (BITCAST_CARRIERS | MINCUT_RETYPE) != 0 {
            let mincut = passes & MINCUT_RETYPE != 0;
            let mut tail_changed = self.retype_raw_buffer_loads(mincut);
            if mincut {
                tail_changed |= self.fold_float_bit_patterns(true);
                tail_changed |= self.retype_bitcast_carriers_mincut_all(ms_ps_hot);
            } else {
                tail_changed |= self.retype_bitcast_carriers_all();
            }
            if tail_changed && passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                self.merge(passes);
            }
            if mincut && tail_changed {
                let mut again = self.fold_float_bit_patterns(true);
                again |= self.retype_bitcast_carriers_mincut_all(ms_ps_hot);
                if again && passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                    self.merge(passes);
                }
            }
            if ms_ps_hot
                && passes & FINITE_MUL != 0
                && tail_changed
                && self.simplify_legacy_mul(
                    passes & BIT_ALG != 0,
                    mincut,
                    guarded_fuse,
                    true,
                    cs_hot,
                    mesh_pso_opt,
                )
            {
                if passes & DEAD != 0 {
                    self.drop_dead_insts();
                }
                if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                    self.merge(passes);
                }
            }
            if (passes & NATIVE_BFE != 0 || guarded_fuse)
                && self.fold_lshr_and_to_ubfe(cs_hot)
                && passes & DEAD != 0
            {
                self.drop_dead_insts();
            }
        }
        if guarded_fuse {
            if self.fuse_dxil_ops() {
                if passes & DEAD != 0 {
                    self.drop_dead_insts();
                }
                if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                    self.merge(passes);
                }
            }
        }
        if ms_ps_hot && passes & HOIST != 0 {
            if self.hoist(guarded_fuse, true, cs_hot)
                && passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0
            {
                self.merge(passes);
            }
        }
        if cs_hot && passes & (FIXED | LOADS) != 0 && self.forward_overlapping_raw_loads(passes) {
            if passes & DEAD != 0 {
                self.drop_dead_insts();
            }
            if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                self.merge(passes);
            }
        }
        if ((self.is_compute && cs_hot)
            || (self.is_mesh_or_pixel && passes & MS_PS_UNIFORM != 0))
            && self.eliminate_uniform_wave_reads(
                self.is_mesh_or_pixel && !self.is_compute,
                self.is_mesh_or_pixel && passes & MS_PS_UNIFORM != 0,
            )
        {
            if passes & DEAD != 0 {
                self.drop_dead_insts();
            }
            if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                self.merge(passes);
            }
        }
        if mesh_pso_opt {
            let mut post_changed = false;
            if self.eliminate_zombie_waterfall_loops() {
                post_changed = true;
            }
            if passes & HOIST != 0 {
                if self.hoist_anticipable_srv_loads(cs_hot) {
                    post_changed = true;
                    if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                        self.merge(passes);
                    }
                }
                post_changed |= self.licm(guarded_fuse, ms_ps_hot, true, cs_hot);
            }
            if post_changed && passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                self.merge(passes);
            }
            if passes & DEAD != 0 {
                self.drop_dead_insts();
            }
            if passes & CFG != 0 && passes & FOLD != 0
                && self.simplify_cfg(None, passes & BIT_ALG != 0, true)
                && passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0
            {
                self.merge(passes);
            }
            if passes & COALESCE != 0
                && self.coalesce_raw_loads(ms_ps_hot, cs_hot)
                && passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0
            {
                self.merge(passes);
            }
        }
        if cs_hot && passes & BIT_ALG != 0 && self.fold_countbits_zero_cmps() {
            if passes & DEAD != 0 {
                self.drop_dead_insts();
            }
            if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                self.merge(passes);
            }
        }
        if passes & WAVE_BARRIERS != 0 {
            if cs_hot {
                self.eliminate_redundant_tgsm_barriers();
            }
            self.merge_adjacent_barriers();
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
        if mesh_pso_opt {
            self.narrow_raw_load_masks();
            self.sink_dominator_tree(guarded_fuse, ms_ps_hot);
        } else if cs_hot {
            self.sink_single_branch();
        }
        if self.is_mesh_or_pixel && passes & MS_PS_REMAT != 0 && self.remat_cheap_values() {
            self.drop_dead_insts();
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    fn effects_with_lane_id(&self, pure_lane_id: bool, pure_helper_lane: bool) -> Vec<Effect> {
        self.funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                if pure_lane_id && (name == "waveGetLaneIndex" || name == "waveGetLaneCount") {
                    return Effect::Pure;
                }
                if pure_helper_lane && name.starts_with("isHelperLane") {
                    return Effect::Pure;
                }
                effect(f)
            })
            .collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    /// The reached blocks in reverse postorder and each one's children in
    /// the dominator tree.
    #[cfg(test)]
    pub(super) fn dominator_tree_for_tests(&self) -> (Vec<usize>, Vec<Vec<usize>>) {
        let t = self.dominator_tree();
        (t.order, t.children)
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(
        &self,
        repl: &[Option<V>],
        canon: bool,
        v: V,
        holds: bool,
        facts: &mut Facts,
        depth: u32,
    ) {
        let v = if canon { resolve(repl, v) } else { v };
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(repl, canon, a, true, facts, depth - 1);
                self.learn(repl, canon, b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(repl, canon, a, false, facts, depth - 1);
                self.learn(repl, canon, b, false, facts, depth - 1);
            }
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                let (c, t, f) = if canon {
                    (resolve(repl, c), resolve(repl, t), resolve(repl, f))
                } else {
                    (c, t, f)
                };
                // If exactly one arm is a constant equal to `!holds`, the select
                // can evaluate to `holds` only by taking the other arm.
                let is_bool_k = |val: V, expected: bool| {
                    self.int_k(val) == Some((1, u64::from(expected)))
                };
                match (is_bool_k(t, !holds), is_bool_k(f, !holds)) {
                    (true, false) => {
                        self.learn(repl, canon, c, false, facts, depth - 1);
                        self.learn(repl, canon, f, holds, facts, depth - 1);
                    }
                    (false, true) => {
                        self.learn(repl, canon, c, true, facts, depth - 1);
                        self.learn(repl, canon, t, holds, facts, depth - 1);
                    }
                    (false, false) => {
                        if t == f {
                            self.learn(repl, canon, t, holds, facts, depth - 1);
                        } else if !holds && t == c {
                            self.learn(repl, canon, c, false, facts, depth - 1);
                            self.learn(repl, canon, f, false, facts, depth - 1);
                        } else if holds && f == c {
                            self.learn(repl, canon, c, true, facts, depth - 1);
                            self.learn(repl, canon, t, true, facts, depth - 1);
                        } else {
                            // Common-conjunct (`holds == true`, `Bin::And`) or
                            // common-disjunct (`holds == false`, `Bin::Or`) learning:
                            // any value implied by BOTH arms must equal `holds`
                            // regardless of `c`.
                            let want_op = if holds { Bin::And } else { Bin::Or };
                            let implied = |v: V| -> [Option<V>; 3] {
                                if let V::Inst(j) = v
                                    && let Op::Bin(op, x, y) = self.insts[j as usize].op
                                    && op == want_op
                                {
                                    [Some(v), Some(x), Some(y)]
                                } else {
                                    [Some(v), None, None]
                                }
                            };
                            let ts = implied(t);
                            let fs = implied(f);
                            for tv in ts.into_iter().flatten() {
                                if fs.contains(&Some(tv)) {
                                    self.learn(repl, canon, tv, holds, facts, depth - 1);
                                }
                            }
                        }
                    }
                    (true, true) => {}
                }
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (a, b) = if canon { (resolve(repl, a), resolve(repl, b)) } else { (a, b) };
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(
                    repl,
                    canon,
                    x,
                    holds != (k != 0),
                    facts,
                    depth - 1,
                );
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) if !canon => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    facts.compares_undo.push(key);
                }
            }
            // [`CFG`]: the comparison itself and its opposite, both
            // canonicalised so flipped operands (`b > a` vs `a < b`) hit the
            // same entry.
            Op::Cmp(p, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                for (key, val) in [
                    (canonical_cmp(p, a, b), holds),
                    (canonical_cmp(opposite(p), a, b), !holds),
                ] {
                    if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                        e.insert(val);
                        facts.compares_undo.push(key);
                    }
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types.get(ty.0 as usize)? {
            TypeDef::Int(bits) => Some(*bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = self.consts.get(i as usize)? else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// Bits of integer value `v` (width `bits`) provably equal to 0.
    fn known_zeros(&self, v: V, bits: u32, depth: u8) -> u64 {
        let all = mask(bits);
        if let Some((_, c)) = self.int_k(v) {
            return (!c) & all;
        }
        if depth == 0 {
            return 0;
        }
        let V::Inst(idx) = v else {
            return 0;
        };
        match self.insts[idx as usize].op {
            Op::Bin(Bin::And, a, b) => {
                self.known_zeros(a, bits, depth - 1) | self.known_zeros(b, bits, depth - 1)
            }
            Op::Bin(Bin::Or, a, b) => {
                self.known_zeros(a, bits, depth - 1) & self.known_zeros(b, bits, depth - 1)
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((_, sh)) = self.int_k(b)
                    && sh < u64::from(bits)
                {
                    let sh = sh as u32;
                    let high_zeros = all & !(all >> sh);
                    ((self.known_zeros(a, bits, depth - 1) >> sh) | high_zeros) & all
                } else {
                    0
                }
            }
            Op::Bin(Bin::Shl, a, b) => {
                if let Some((_, sh)) = self.int_k(b)
                    && sh < u64::from(bits)
                {
                    let sh = sh as u32;
                    let low_zeros = if sh == 0 { 0 } else { (1u64 << sh) - 1 };
                    ((self.known_zeros(a, bits, depth - 1) << sh) | low_zeros) & all
                } else {
                    0
                }
            }
            Op::Cast(Cast::ZExt, a) => {
                if let Some(fb) = self.int_bits(self.type_of(a))
                    && fb < bits
                {
                    let hi = all & !mask(fb);
                    (self.known_zeros(a, fb, depth - 1) | hi) & all
                } else {
                    0
                }
            }
            Op::Select(_, t, f) => {
                self.known_zeros(t, bits, depth - 1) & self.known_zeros(f, bits, depth - 1)
            }
            Op::Call(f, ref args) => {
                let name = self.funcs[f as usize].name.as_str();
                let op = args.first().and_then(|&x| self.int_k(x)).map(|k| k.1);
                match (name, op) {
                    ("dx.op.legacyF32ToF16", Some(130)) if bits >= 16 => all & !0xFFFF,
                    ("dx.op.unaryBits.i32", Some(31)) if bits >= 6 => all & !0x3F,
                    ("dx.op.binary.i32", Some(40)) if args.len() == 3 => {
                        let k = self
                            .int_k(args[1])
                            .or_else(|| self.int_k(args[2]))
                            .map(|k| k.1);
                        if let Some(lim) = k {
                            if lim == 0 {
                                all
                            } else {
                                let used = (1u64 << (64 - lim.leading_zeros())) - 1;
                                all & !used
                            }
                        } else {
                            0
                        }
                    }
                    ("dx.op.tertiary.i32", Some(52)) if args.len() == 4 && bits == 32 => {
                        if let Some((_, kw)) = self.int_k(args[1]) {
                            let bw = (kw as u32) & 31;
                            if bw == 0 {
                                all
                            } else {
                                let hi = all & !mask(bw);
                                if let Some((_, ko)) = self.int_k(args[2]) {
                                    let bo = (ko as u32) & 31;
                                    let shift_hi = if bo == 0 { 0 } else { all & !(all >> bo) };
                                    let from_v = (self.known_zeros(args[3], bits, depth - 1) >> bo) | shift_hi;
                                    (hi | from_v) & all
                                } else {
                                    hi
                                }
                            }
                        } else {
                            0
                        }
                    }
                    _ => 0,
                }
            }
            _ => 0,
        }
    }

    /// Whether `f` with `args` is `dx.op.binary.i32` `UMin` (opcode 40),
    /// returning its two operands `(a, b)`.
    fn umin_args(&self, f: u32, args: &[V]) -> Option<(V, V)> {
        if args.len() == 3
            && self.int_k(args[0]) == Some((32, 40))
            && self.funcs[f as usize].name == "dx.op.binary.i32"
        {
            Some((args[1], args[2]))
        } else {
            None
        }
    }

    /// Whether `v` is a `Const::Undef`.
    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(i) if self.consts[i as usize].1 == Const::Undef)
    }

    /// If `v` is an `i1` boolean NOT (`xor x, true`), returns `Some(x)`.
    fn is_i1_not(&self, v: V) -> Option<V> {
        let V::Inst(j) = v else { return None };
        let inst = &self.insts[j as usize];
        if self.int_bits(inst.ty) != Some(1) {
            return None;
        }
        let Op::Bin(Bin::Xor, a, b) = inst.op else {
            return None;
        };
        if self.int_k(b) == Some((1, 1)) {
            Some(a)
        } else if self.int_k(a) == Some((1, 1)) {
            Some(b)
        } else {
            None
        }
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool, passes: u32) -> Option<V> {
        let wrap = passes & WRAP != 0;
        let bit_alg = passes & BIT_ALG != 0;
        let guarded_fuse = passes & GUARDED_FUSE != 0;
        let ms_ps_hot = passes & MS_PS_HOT != 0;
        let cs_hot = passes & CS_HOT != 0;
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Exact IEEE-754 fneg (`fsub -0.0, x`) algebraic folds on f32.
                if guarded_fuse && matches!(self.types[ty.0 as usize], TypeDef::Float) {
                    let fneg_of = |m: &Self, v: V| -> Option<V> {
                        let V::Inst(ni) = v else { return None };
                        if let Op::Bin(Bin::Sub, lhs, rhs) = m.insts[ni as usize].op
                            && m.float_bits_k(lhs) == Some(0x8000_0000)
                        {
                            Some(rhs)
                        } else {
                            None
                        }
                    };
                    match op {
                        Bin::Add => {
                            if let Some(y) = fneg_of(self, b) {
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, a, y);
                                *changed = true;
                                return None;
                            }
                            if let Some(x) = fneg_of(self, a) {
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, b, x);
                                *changed = true;
                                return None;
                            }
                        }
                        Bin::Sub => {
                            if let Some(y) = fneg_of(self, b) {
                                // Only rewrite `a - (-y) -> a + y` when `a` is not `-0.0`
                                // (for `-0.0 - (-y)`, that's double fneg).
                                if self.float_bits_k(a) != Some(0x8000_0000) {
                                    self.insts[i as usize].op = Op::Bin(Bin::Add, a, y);
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                        Bin::Mul => {
                            if let (Some(x), Some(y)) = (fneg_of(self, a), fneg_of(self, b)) {
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, x, y);
                                *changed = true;
                                return None;
                            }
                            if let (Some(kb), Some(y)) = (self.float_bits_k(a), fneg_of(self, b))
                                && !f32::from_bits(kb).is_nan()
                            {
                                let nk = self.f32(kb ^ 0x8000_0000);
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, nk, y);
                                *changed = true;
                                return None;
                            }
                            if let (Some(x), Some(kb)) = (fneg_of(self, a), self.float_bits_k(b))
                                && !f32::from_bits(kb).is_nan()
                            {
                                let nk = self.f32(kb ^ 0x8000_0000);
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, x, nk);
                                *changed = true;
                                return None;
                            }
                        }
                        _ => {}
                    }
                    return None;
                }
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                if let Some(v) = match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ => None,
                } {
                    return Some(v);
                }
                if op == Bin::URem
                    && let Some(d) = kb
                    && d > 0
                    && (d & (d - 1)) == 0
                {
                    if d == 1 {
                        return Some(self.k(ty, bits, 0));
                    }
                    let mask = self.k(ty, bits, d - 1);
                    self.insts[i as usize].op = Op::Bin(Bin::And, a, mask);
                    *changed = true;
                    return None;
                }
                if op == Bin::UDiv
                    && let Some(d) = kb
                    && d > 0
                    && (d & (d - 1)) == 0
                {
                    if d == 1 {
                        return Some(a);
                    }
                    let sh = self.k(ty, bits, u64::from(d.trailing_zeros()));
                    self.insts[i as usize].op = Op::Bin(Bin::LShr, a, sh);
                    *changed = true;
                    return None;
                }
                if matches!(op, Bin::And | Bin::Or) {
                    for (inner, other) in [(a, b), (b, a)] {
                        let V::Inst(j) = inner else { continue };
                        let Op::Bin(inner_op, x, y) = self.insts[j as usize].op else { continue };
                        if self.is_undef(other) || (x != other && y != other) {
                            continue;
                        }
                        if inner_op == op {
                            return Some(inner);
                        }
                        if matches!(inner_op, Bin::And | Bin::Or) && !self.is_undef(x) && !self.is_undef(y) {
                            return Some(other);
                        }
                        if inner_op == Bin::Xor
                            && self.int_k(if x == other { y } else { x }) == Some((bits, all))
                        {
                            return Some(self.k(ty, bits, if op == Bin::And { 0 } else { all }));
                        }
                    }
                }
                if ms_ps_hot {
                    if op == Bin::Add
                        && let Some((x, c2)) =
                            kb.map(|m| (a, m)).or_else(|| ka.map(|m| (b, m)))
                        && let V::Inst(xi) = x
                    {
                        match self.insts[xi as usize].op {
                            Op::Bin(Bin::Add, y1, y2) => {
                                let inner = if let Some((_, c1)) = self.int_k(y2) {
                                    Some((y1, c1))
                                } else if let Some((_, c1)) = self.int_k(y1) {
                                    Some((y2, c1))
                                } else {
                                    None
                                };
                                if let Some((y, c1)) = inner {
                                    let sum = c1.wrapping_add(c2) & all;
                                    if sum == 0 {
                                        return Some(y);
                                    }
                                    let nk = self.k(ty, bits, sum);
                                    self.insts[i as usize].op = Op::Bin(Bin::Add, y, nk);
                                    *changed = true;
                                    return None;
                                }
                            }
                            Op::Bin(Bin::Sub, y1, y2) => {
                                if let Some((_, c1)) = self.int_k(y2) {
                                    let diff = c2.wrapping_sub(c1) & all;
                                    if diff == 0 {
                                        return Some(y1);
                                    }
                                    let nk = self.k(ty, bits, diff);
                                    self.insts[i as usize].op = Op::Bin(Bin::Add, y1, nk);
                                    *changed = true;
                                    return None;
                                }
                            }
                            _ => {}
                        }
                    }
                    if bits == 1
                        && matches!(op, Bin::Or | Bin::And)
                        && let (V::Inst(ai), V::Inst(bi)) = (a, b)
                        && let (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) =
                            (&self.insts[ai as usize].op, &self.insts[bi as usize].op)
                        && let (p1, x1, y1, p2, x2, y2) = (*p1, *x1, *y1, *p2, *x2, *y2)
                        && p1 <= pred::TRUE
                        && p2 <= pred::TRUE
                    {
                        let p2_aligned = if x1 == x2 && y1 == y2 {
                            Some(p2)
                        } else if x1 == y2 && y1 == x2 {
                            // Swap GT (bit 1) and LT (bit 2) bits when operands are swapped.
                            Some((p2 & !6) | ((p2 & 2) << 1) | ((p2 & 4) >> 1))
                        } else {
                            None
                        };
                        if let Some(p2a) = p2_aligned {
                            let comb = if op == Bin::Or { p1 | p2a } else { p1 & p2a };
                            if comb == pred::FALSE {
                                return Some(self.bool(false));
                            }
                            if comb == pred::TRUE {
                                return Some(self.bool(true));
                            }
                            // Never emit pred::ONE (6): AMD D3D12 miscompiles it as UNE.
                            if comb != pred::ONE {
                                self.insts[i as usize].op = Op::Cmp(comb, x1, y1);
                                *changed = true;
                                return None;
                            }
                        }
                    }
                }
                if !bit_alg && op != Bin::Xor {
                    return None;
                }
                match op {
                    Bin::And => {
                        let (x, m) = if let Some(m) = kb {
                            (a, m)
                        } else if let Some(m) = ka {
                            (b, m)
                        } else {
                            return None;
                        };
                        let cleared = (!m) & all;
                        let kz = self.known_zeros(x, bits, 4);
                        if (cleared & kz) == cleared {
                            return Some(x);
                        }
                        if (m & !kz) == 0 {
                            return Some(self.k(ty, bits, 0));
                        }
                        // `(y & m1) & m2 -> y & (m1 & m2)`
                        if let V::Inst(xi) = x
                            && let Op::Bin(Bin::And, y1, y2) = self.insts[xi as usize].op
                        {
                            let inner = if let Some((_, m1)) = self.int_k(y2) {
                                Some((y1, m1))
                            } else if let Some((_, m1)) = self.int_k(y1) {
                                Some((y2, m1))
                            } else {
                                None
                            };
                            if let Some((y, m1)) = inner {
                                let nm = m1 & m;
                                if nm == 0 {
                                    return Some(self.k(ty, bits, 0));
                                }
                                let nk = self.k(ty, bits, nm);
                                self.insts[i as usize].op = Op::Bin(Bin::And, y, nk);
                                *changed = true;
                            }
                        }
                        None
                    }
                    Bin::Or => {
                        // `(y | m1) | m2 -> y | (m1 | m2)`
                        if let Some((x, m)) =
                            kb.map(|m| (a, m)).or_else(|| ka.map(|m| (b, m)))
                            && let V::Inst(xi) = x
                            && let Op::Bin(Bin::Or, y1, y2) = self.insts[xi as usize].op
                        {
                            let inner = if let Some((_, m1)) = self.int_k(y2) {
                                Some((y1, m1))
                            } else if let Some((_, m1)) = self.int_k(y1) {
                                Some((y2, m1))
                            } else {
                                None
                            };
                            if let Some((y, m1)) = inner {
                                let nm = (m1 | m) & all;
                                if nm == all {
                                    return Some(self.k(ty, bits, all));
                                }
                                let nk = self.k(ty, bits, nm);
                                self.insts[i as usize].op = Op::Bin(Bin::Or, y, nk);
                                *changed = true;
                                return None;
                            }
                        }
                        // `(x & m1) | (x & m2) -> x & (m1 | m2)` (or `x` if full mask)
                        if let (V::Inst(ai), V::Inst(bi)) = (a, b) {
                            let unpack_and = |idx: u32| -> Option<(V, u64)> {
                                if let Op::Bin(Bin::And, u, v) = self.insts[idx as usize].op {
                                    if let Some((_, m)) = self.int_k(v) {
                                        return Some((u, m));
                                    }
                                    if let Some((_, m)) = self.int_k(u) {
                                        return Some((v, m));
                                    }
                                }
                                None
                            };
                            if let (Some((x1, m1)), Some((x2, m2))) =
                                (unpack_and(ai), unpack_and(bi))
                                && x1 == x2
                            {
                                let nm = (m1 | m2) & all;
                                if nm == all {
                                    return Some(x1);
                                }
                                let nk = self.k(ty, bits, nm);
                                self.insts[i as usize].op = Op::Bin(Bin::And, x1, nk);
                                *changed = true;
                                return None;
                            }
                            // `or(fcmp p1(u, v), fcmp p2(u, v)) -> fcmp (p1 | p2)(u, v)`
                            // (never emit `pred::ONE` due to AMD D3D12 driver quirk).
                            if bits == 1
                                && let (
                                    &Op::Cmp(p1, u1, v1),
                                    &Op::Cmp(p2, u2, v2),
                                ) = (
                                    &self.insts[ai as usize].op,
                                    &self.insts[bi as usize].op,
                                )
                                && p1 <= pred::TRUE
                                && p2 <= pred::TRUE
                            {
                                let flip_f = |p: u8| {
                                    (p & !6) | ((p & 2) << 1) | ((p & 4) >> 1)
                                };
                                let merged = if u1 == u2 && v1 == v2 {
                                    Some((p1 | p2, u1, v1))
                                } else if u1 == v2 && v1 == u2 {
                                    Some((p1 | flip_f(p2), u1, v1))
                                } else {
                                    None
                                };
                                if let Some((pm, u, v)) = merged {
                                    if pm == pred::TRUE {
                                        return Some(self.bool(true));
                                    }
                                    if pm != pred::ONE {
                                        self.insts[i as usize].op = Op::Cmp(pm, u, v);
                                        *changed = true;
                                        return None;
                                    }
                                }
                            }
                            // Exact funnel-shift collapse from narrowed 64-bit address shifts:
                            // `or(lshr(shl(x, k), s), shl(lshr(x, 32 - k), 32 - s))` -> `lshr(x, s - k)`
                            // for `1 <= k < s < 32`.
                            if cs_hot && bits == 32 {
                                let try_funnel = |m: &Self, lo_id: u32, hi_id: u32| -> Option<(V, u32)> {
                                    let Op::Bin(Bin::LShr, lo_in, s_v) = m.insts[lo_id as usize].op else {
                                        return None;
                                    };
                                    let Op::Bin(Bin::Shl, hi_in, sh_hi_v) = m.insts[hi_id as usize].op else {
                                        return None;
                                    };
                                    let (_, s) = m.int_k(s_v)?;
                                    let (_, sh_hi) = m.int_k(sh_hi_v)?;
                                    if s == 0 || s >= 32 || sh_hi != 32 - s {
                                        return None;
                                    }
                                    let (V::Inst(lo_shl), V::Inst(hi_lshr)) = (lo_in, hi_in) else {
                                        return None;
                                    };
                                    let Op::Bin(Bin::Shl, x1, k_v) = m.insts[lo_shl as usize].op else {
                                        return None;
                                    };
                                    let Op::Bin(Bin::LShr, x2, rk_v) = m.insts[hi_lshr as usize].op else {
                                        return None;
                                    };
                                    if x1 != x2 {
                                        return None;
                                    }
                                    let (_, k) = m.int_k(k_v)?;
                                    let (_, rk) = m.int_k(rk_v)?;
                                    if k >= 1 && k < s && rk == 32 - k {
                                        Some((x1, (s - k) as u32))
                                    } else {
                                        None
                                    }
                                };
                                if let Some((x, net)) =
                                    try_funnel(self, ai, bi).or_else(|| try_funnel(self, bi, ai))
                                {
                                    let nk = self.k(ty, bits, u64::from(net));
                                    self.insts[i as usize].op = Op::Bin(Bin::LShr, x, nk);
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                        None
                    }
                    Bin::LShr => {
                        let Some(k) = kb.filter(|&k| k < u64::from(bits)) else {
                            return None;
                        };
                        let k = k as u32;
                        let V::Inst(ai) = a else { return None };
                        match self.insts[ai as usize].op {
                            Op::Bin(Bin::Shl, x, sh) if self.int_k(sh).map(|v| v.1) == Some(u64::from(k)) => {
                                let nk = self.k(ty, bits, all >> k);
                                self.insts[i as usize].op = Op::Bin(Bin::And, x, nk);
                                *changed = true;
                                None
                            }
                            Op::Bin(Bin::LShr, x, sh) => {
                                if let Some((_, k1)) = self.int_k(sh)
                                    && k1 < u64::from(bits)
                                {
                                    let tot = k1 + u64::from(k);
                                    if tot >= u64::from(bits) {
                                        return Some(self.k(ty, bits, 0));
                                    }
                                    let nk = self.k(ty, bits, tot);
                                    self.insts[i as usize].op = Op::Bin(Bin::LShr, x, nk);
                                    *changed = true;
                                }
                                None
                            }
                            Op::Bin(Bin::And, x, m) | Op::Bin(Bin::And, m, x)
                                if self.int_k(m).is_some() =>
                            {
                                let (_, mv) = self.int_k(m).unwrap();
                                if (mv >> k) == 0 {
                                    return Some(self.k(ty, bits, 0));
                                }
                                if cs_hot && ((mv >> k) & (all >> k)) == (all >> k) {
                                    self.insts[i as usize].op = Op::Bin(Bin::LShr, x, b);
                                    *changed = true;
                                }
                                None
                            }
                            Op::Bin(Bin::Or | Bin::Xor, x, c) | Op::Bin(Bin::Or | Bin::Xor, c, x)
                                if cs_hot
                                    && self
                                        .int_k(c)
                                        .is_some_and(|(_, cv)| (cv >> k) == 0) =>
                            {
                                self.insts[i as usize].op = Op::Bin(Bin::LShr, x, b);
                                *changed = true;
                                None
                            }
                            Op::Bin(Bin::Add, x, c) | Op::Bin(Bin::Add, c, x)
                                if cs_hot && k > 0 && k < 64 && self.int_k(c).is_some() =>
                            {
                                let (_, cv) = self.int_k(c).unwrap();
                                let low_mask = (1u64 << k) - 1;
                                if cv <= low_mask {
                                    let max_low_x = (!self.known_zeros(x, bits, 4)) & low_mask;
                                    if max_low_x + cv <= low_mask {
                                        self.insts[i as usize].op = Op::Bin(Bin::LShr, x, b);
                                        *changed = true;
                                    }
                                }
                                None
                            }
                            _ => None,
                        }
                    }
                    Bin::Shl => {
                        let Some(k) = kb.filter(|&k| k < u64::from(bits)) else {
                            return None;
                        };
                        let k = k as u32;
                        let V::Inst(ai) = a else { return None };
                        match self.insts[ai as usize].op {
                            Op::Bin(Bin::LShr, x, sh) if self.int_k(sh).map(|v| v.1) == Some(u64::from(k)) => {
                                let nk = self.k(ty, bits, (all << k) & all);
                                self.insts[i as usize].op = Op::Bin(Bin::And, x, nk);
                                *changed = true;
                                None
                            }
                            Op::Bin(Bin::Shl, x, sh) => {
                                if let Some((_, k1)) = self.int_k(sh)
                                    && k1 < u64::from(bits)
                                {
                                    let tot = k1 + u64::from(k);
                                    if tot >= u64::from(bits) {
                                        return Some(self.k(ty, bits, 0));
                                    }
                                    let nk = self.k(ty, bits, tot);
                                    self.insts[i as usize].op = Op::Bin(Bin::Shl, x, nk);
                                    *changed = true;
                                }
                                None
                            }
                            Op::Bin(Bin::And, u, v) => {
                                let inner = if let Some((_, m)) = self.int_k(v) {
                                    Some((u, m))
                                } else if let Some((_, m)) = self.int_k(u) {
                                    Some((v, m))
                                } else {
                                    None
                                };
                                if let Some((x, m)) = inner {
                                    if ((m << k) & all) == 0 {
                                        return Some(self.k(ty, bits, 0));
                                    }
                                    if (((!m) << k) & all) == 0 {
                                        self.insts[i as usize].op = Op::Bin(Bin::Shl, x, b);
                                        *changed = true;
                                    }
                                }
                                None
                            }
                            _ => None,
                        }
                    }
                    Bin::Xor => {
                        if a == b && !self.is_undef(a) {
                            return Some(self.k(ty, bits, 0));
                        }
                        if let Some((x, m)) =
                            kb.map(|m| (a, m)).or_else(|| ka.map(|m| (b, m)))
                            && let V::Inst(xi) = x
                            && let Op::Bin(Bin::Xor, y1, y2) = self.insts[xi as usize].op
                        {
                            let inner = if let Some((_, m1)) = self.int_k(y2) {
                                Some((y1, m1))
                            } else if let Some((_, m1)) = self.int_k(y1) {
                                Some((y2, m1))
                            } else {
                                None
                            };
                            if let Some((y, m1)) = inner {
                                let nm = (m1 ^ m) & all;
                                if nm == 0 {
                                    return Some(y);
                                }
                                let nk = self.k(ty, bits, nm);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, y, nk);
                                *changed = true;
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                let eval_fcmp = |x: f32, y: f32| -> bool {
                    let unordered = x.is_nan() || y.is_nan();
                    // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                    // or unordered.
                    if unordered {
                        p & 8 != 0
                    } else {
                        (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                    }
                };
                let float_val = |m: &Self, v: V| -> Option<f32> {
                    let V::Const(c) = v else { return None };
                    match m.consts[c as usize].1 {
                        Const::Float(bits) => Some(f32::from_bits(bits)),
                        Const::Half(bits) => Some(half_bits_to_f32(bits)),
                        _ => None,
                    }
                };
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                if let (Some(x), Some(y)) = (float_val(self, a), float_val(self, b)) {
                    return Some(self.bool(eval_fcmp(x, y)));
                }
                // `fcmp oeq x, 0.0` is unconditionally false when `x` is provably
                // normal, non-zero, and finite (e.g. `clamp(v, 1e-6, 1.0)`).
                if p == pred::OEQ && self.types[self.type_of(a).0 as usize] == TypeDef::Float {
                    let other = if self.float_k(b).is_some_and(|k| k == 0.0) {
                        Some(a)
                    } else if self.float_k(a).is_some_and(|k| k == 0.0) {
                        Some(b)
                    } else {
                        None
                    };
                    if other.is_some_and(|v| self.is_provably_nonzero_finite_f32(v)) {
                        return Some(self.bool(false));
                    }
                }
                // `fcmp pred (select c, k1, k2), k` -> `c` / `!c` / constant.
                if ms_ps_hot {
                    let mut fold_sel_fcmp = |m: &mut Self, sel_v: V, k_val: f32, sel_on_lhs: bool| -> Option<Option<V>> {
                        let V::Inst(si) = sel_v else { return None };
                        let Op::Select(c, tv, fv) = m.insts[si as usize].op else {
                            return None;
                        };
                        let (Some(kt), Some(kf)) = (float_val(m, tv), float_val(m, fv)) else {
                            return None;
                        };
                        let (rt, rf) = if sel_on_lhs {
                            (eval_fcmp(kt, k_val), eval_fcmp(kf, k_val))
                        } else {
                            (eval_fcmp(k_val, kt), eval_fcmp(k_val, kf))
                        };
                        if rt == rf {
                            Some(Some(m.bool(rt)))
                        } else if rt {
                            Some(Some(c))
                        } else {
                            let one = m.bool(true);
                            m.insts[i as usize].op = Op::Bin(Bin::Xor, c, one);
                            *changed = true;
                            Some(None)
                        }
                    };
                    if let Some(kb) = float_val(self, b)
                        && let Some(res) = fold_sel_fcmp(self, a, kb, true)
                    {
                        return res;
                    }
                    if let Some(ka) = float_val(self, a)
                        && let Some(res) = fold_sel_fcmp(self, b, ka, false)
                    {
                        return res;
                    }
                }
                None
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // [`WRAP`]: the carry of an add that cannot wrap.
                if wrap && let Some(carry) = self.carry(p, a, b) {
                    return Some(self.bool(carry));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                // `icmp pred (select c, k1, k2), k` -> `c` / `!c` / constant.
                if guarded_fuse {
                    let mut fold_sel_cmp = |m: &mut Self, sel_v: V, k_val: u64, bits: u32, sel_on_lhs: bool| -> Option<Option<V>> {
                        let V::Inst(si) = sel_v else { return None };
                        let Op::Select(c, tv, fv) = m.insts[si as usize].op else {
                            return None;
                        };
                        let (Some((_, kt)), Some((_, kf))) = (m.int_k(tv), m.int_k(fv)) else {
                            return None;
                        };
                        let (rt, rf) = if sel_on_lhs {
                            (holds(kt, k_val, bits), holds(kf, k_val, bits))
                        } else {
                            (holds(k_val, kt, bits), holds(k_val, kf, bits))
                        };
                        if rt == rf {
                            Some(Some(m.bool(rt)))
                        } else if rt {
                            Some(Some(c))
                        } else {
                            let one = m.bool(true);
                            m.insts[i as usize].op = Op::Bin(Bin::Xor, c, one);
                            *changed = true;
                            Some(None)
                        }
                    };
                    if let Some((bits, kb)) = self.int_k(b)
                        && let Some(res) = fold_sel_cmp(self, a, kb, bits, true)
                    {
                        return res;
                    }
                    if let Some((bits, ka)) = self.int_k(a)
                        && let Some(res) = fold_sel_cmp(self, b, ka, bits, false)
                    {
                        return res;
                    }
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c_val)) = self.int_k(c) {
                    return Some(if c_val != 0 { t } else { f });
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t) == Some((1, 1))
                    && self.int_k(f) == Some((1, 0))
                {
                    return Some(c);
                }
                let mut inner = false;
                // Invert `select(xor(c, true), t, f)` -> `select(c, f, t)` for any type.
                while let Some(inner_c) = self.is_i1_not(c) {
                    if inner_c == c {
                        break;
                    }
                    c = inner_c;
                    std::mem::swap(&mut t, &mut f);
                    inner = true;
                }
                if let Some((_, c_val)) = self.int_k(c) {
                    return Some(if c_val != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) {
                    if !self.is_undef(c) {
                        // Under `c == true`: `and(c, x) == x` and `or(!c, x) == x`.
                        for _ in 0..8 {
                            let V::Inst(x) = t else { break };
                            let next = match self.insts[x as usize].op {
                                Op::Select(c2, t2, _) if c2 == c => Some(t2),
                                Op::Bin(Bin::And, a, b) if a == c && !self.is_undef(b) => Some(b),
                                Op::Bin(Bin::And, a, b) if b == c && !self.is_undef(a) => Some(a),
                                Op::Bin(Bin::Or, a, b)
                                    if self.is_i1_not(a) == Some(c) && !self.is_undef(b) =>
                                {
                                    Some(b)
                                }
                                Op::Bin(Bin::Or, a, b)
                                    if self.is_i1_not(b) == Some(c) && !self.is_undef(a) =>
                                {
                                    Some(a)
                                }
                                _ => None,
                            };
                            match next {
                                Some(n) if n != t => {
                                    t = n;
                                    inner = true;
                                }
                                _ => break,
                            }
                        }
                        // Under `c == false`: `or(c, x) == x` and `and(!c, x) == x`.
                        for _ in 0..8 {
                            let V::Inst(x) = f else { break };
                            let next = match self.insts[x as usize].op {
                                Op::Select(c2, _, f2) if c2 == c => Some(f2),
                                Op::Bin(Bin::Or, a, b) if a == c && !self.is_undef(b) => Some(b),
                                Op::Bin(Bin::Or, a, b) if b == c && !self.is_undef(a) => Some(a),
                                Op::Bin(Bin::And, a, b)
                                    if self.is_i1_not(a) == Some(c) && !self.is_undef(b) =>
                                {
                                    Some(b)
                                }
                                Op::Bin(Bin::And, a, b)
                                    if self.is_i1_not(b) == Some(c) && !self.is_undef(a) =>
                                {
                                    Some(a)
                                }
                                _ => None,
                            };
                            match next {
                                Some(n) if n != f => {
                                    f = n;
                                    inner = true;
                                }
                                _ => break,
                            }
                        }
                        // Under `c == true`: `c` and `or(c, x)` evaluate to `true`.
                        let t_implied_true = t == c
                            || matches!(
                                t,
                                V::Inst(x) if matches!(
                                    self.insts[x as usize].op,
                                    Op::Bin(Bin::Or, a, b)
                                        if (a == c && !self.is_undef(b))
                                            || (b == c && !self.is_undef(a))
                                )
                            );
                        if t_implied_true {
                            t = self.bool(true);
                            inner = true;
                        }
                        // Under `c == false`: `c` and `and(c, x)` evaluate to `false`.
                        let f_implied_false = f == c
                            || matches!(
                                f,
                                V::Inst(x) if matches!(
                                    self.insts[x as usize].op,
                                    Op::Bin(Bin::And, a, b)
                                        if (a == c && !self.is_undef(b))
                                            || (b == c && !self.is_undef(a))
                                )
                            );
                        if f_implied_false {
                            f = self.bool(false);
                            inner = true;
                        }
                        if t == f {
                            return Some(t);
                        }
                    }
                    let t_true = self.int_k(t) == Some((1, 1));
                    let t_false = self.int_k(t) == Some((1, 0));
                    let f_true = self.int_k(f) == Some((1, 1));
                    let f_false = self.int_k(f) == Some((1, 0));
                    if t_true && f_false {
                        return Some(c);
                    }
                    if t_false && f_true {
                        let yes = self.bool(true);
                        self.insts[i as usize].op = Op::Bin(Bin::Xor, c, yes);
                        *changed = true;
                        return self.simplify(i, changed, passes);
                    }
                    if !self.is_undef(c) {
                        // `select(c, !c, f)` / `select(c, and(!c, x), f)` -> `and(!c, f)`
                        // (zero-alloc: `!c` already exists).
                        let t_not_c = if self.is_i1_not(t) == Some(c) {
                            Some(t)
                        } else if let V::Inst(x) = t
                            && let Op::Bin(Bin::And, a, b) = self.insts[x as usize].op
                        {
                            if self.is_i1_not(a) == Some(c) && !self.is_undef(b) {
                                Some(a)
                            } else if self.is_i1_not(b) == Some(c) && !self.is_undef(a) {
                                Some(b)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(not_c) = t_not_c
                            && !self.is_undef(f)
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::And, not_c, f);
                            *changed = true;
                            return self.simplify(i, changed, passes);
                        }
                        // `select(c, t, !c)` / `select(c, t, or(!c, x))` -> `or(t, !c)`
                        // (zero-alloc: `!c` already exists).
                        let f_not_c = if self.is_i1_not(f) == Some(c) {
                            Some(f)
                        } else if let V::Inst(x) = f
                            && let Op::Bin(Bin::Or, a, b) = self.insts[x as usize].op
                        {
                            if self.is_i1_not(a) == Some(c) && !self.is_undef(b) {
                                Some(a)
                            } else if self.is_i1_not(b) == Some(c) && !self.is_undef(a) {
                                Some(b)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(not_c) = f_not_c
                            && !self.is_undef(t)
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, t, not_c);
                            *changed = true;
                            return self.simplify(i, changed, passes);
                        }
                    }
                    if f_false && !self.is_undef(t) {
                        if t == c {
                            return Some(c);
                        }
                        self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                        *changed = true;
                        return self.simplify(i, changed, passes);
                    }
                    if t_true && !self.is_undef(f) {
                        if f == c {
                            return Some(c);
                        }
                        self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                        *changed = true;
                        return self.simplify(i, changed, passes);
                    }
                }
                if self.types[ty.0 as usize] == TypeDef::Float
                    && self.float_k(t).is_some_and(|k| k.to_bits() == 0)
                    && let V::Inst(m_id) = f
                    && self.insts[m_id as usize].ty == ty
                    && let Op::Bin(Bin::Mul, ma, mb) = self.insts[m_id as usize].op
                {
                    let eq_zero_operand = |m: &Self, v: V| -> Option<V> {
                        let V::Inst(ci) = v else { return None };
                        let Op::Cmp(pred::OEQ, x, y) = m.insts[ci as usize].op else {
                            return None;
                        };
                        if m.float_k(y).is_some_and(|k| k == 0.0) {
                            Some(x)
                        } else if m.float_k(x).is_some_and(|k| k == 0.0) {
                            Some(y)
                        } else {
                            None
                        }
                    };
                    // Each rule below gives the select's own value, the sign of a zero
                    // product included: a finite or nonzero factor alone does not, as
                    // `-3 * 0` is -0 where the select gives +0.
                    if let Some(z_arg) = eq_zero_operand(self, c)
                        && (z_arg == ma || z_arg == mb)
                    {
                        // Half-finite legacy_mul: `select(fcmp oeq z_arg, 0.0, 0.0, fmul(ma, mb))`.
                        if self.is_provably_nonzero_finite_f32(z_arg) {
                            return Some(f);
                        }
                        let fin_a = self.is_provably_finite_f32(ma, 6);
                        let fin_b = self.is_provably_finite_f32(mb, 6);
                        if fin_a
                            && fin_b
                            && self.is_provably_nonneg_f32(ma, 6)
                            && self.is_provably_nonneg_f32(mb, 6)
                        {
                            return Some(f);
                        }
                    } else if let V::Inst(oi) = c
                        && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                        && let (Some(z1), Some(z2)) =
                            (eq_zero_operand(self, c1), eq_zero_operand(self, c2))
                        && ((z1 == ma && z2 == mb) || (z1 == mb && z2 == ma))
                    {
                        // Full legacy_mul: `select(or(fcmp oeq a, 0.0, fcmp oeq b, 0.0), 0.0, fmul(a, b))`.
                        let nz_a = self.is_provably_nonzero_finite_f32(ma);
                        let nz_b = self.is_provably_nonzero_finite_f32(mb);
                        if nz_a && nz_b {
                            return Some(f);
                        }
                        let fin_a = self.is_provably_finite_f32(ma, 6);
                        let fin_b = self.is_provably_finite_f32(mb, 6);
                        if fin_a
                            && fin_b
                            && self.is_provably_nonneg_f32(ma, 6)
                            && self.is_provably_nonneg_f32(mb, 6)
                        {
                            return Some(f);
                        }
                        let (c_ma, c_mb) = if z1 == ma { (c1, c2) } else { (c2, c1) };
                        if nz_a {
                            c = c_mb;
                            inner = true;
                        } else if nz_b {
                            c = c_ma;
                            inner = true;
                        }
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let is_i32_f32_pair = (self.int_bits(from) == Some(32)
                            && self.types[ty.0 as usize] == TypeDef::Float)
                            || (self.types[from.0 as usize] == TypeDef::Float
                                && self.int_bits(ty) == Some(32));
                        let is_i16_f16_pair = (self.int_bits(from) == Some(16)
                            && self.types[ty.0 as usize] == TypeDef::Half)
                            || (self.types[from.0 as usize] == TypeDef::Half
                                && self.int_bits(ty) == Some(16));
                        if (is_i32_f32_pair || is_i16_f16_pair)
                            && let V::Inst(s) = x
                            && let Op::Select(c, a, b) = self.insts[s as usize].op
                            && self.can_free_bitcast(a, from, ty)
                            && self.can_free_bitcast(b, from, ty)
                        {
                            let a2 = self.free_bitcast(a, from, ty).expect("pre-checked a");
                            let b2 = self.free_bitcast(b, from, ty).expect("pre-checked b");
                            self.insts[i as usize].op = Op::Select(c, a2, b2);
                            *changed = true;
                            return None;
                        }
                        self.const_bitcast(x, from, ty)
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // Unpacking low/high i16 from a freshly packed i32.
                        if op == Cast::Trunc && to == 16 && self.int_bits(from) == Some(32) {
                            if let Some(unpacked) = self.unpack_i16_from_i32(x, ty) {
                                return Some(unpacked);
                            }
                        }
                        // Narrowing `trunc i64 (shl (zext i32 y), k)` -> `shl i32 y, k`
                        // and `trunc i64 (lshr (shl (zext i32 y), k), 32)` -> `lshr i32 y, 32 - k`
                        // for `0 < k < 32`.
                        if cs_hot && op == Cast::Trunc && to == 32 && self.int_bits(from) == Some(64)
                            && let V::Inst(xi) = x
                        {
                            let zext_i32 = |m: &Self, v: V| -> Option<V> {
                                let V::Inst(zi) = v else { return None };
                                if let Op::Cast(Cast::ZExt, inner) = m.insts[zi as usize].op
                                    && m.type_of(inner) == ty
                                {
                                    Some(inner)
                                } else {
                                    None
                                }
                            };
                            match self.insts[xi as usize].op {
                                Op::Bin(Bin::Shl, src, sh)
                                    if let Some((_, k)) = self.int_k(sh)
                                        && k > 0
                                        && k < 32
                                        && let Some(y) = zext_i32(self, src) =>
                                {
                                    let nk = self.k(ty, 32, k);
                                    self.insts[i as usize].op = Op::Bin(Bin::Shl, y, nk);
                                    *changed = true;
                                }
                                Op::Bin(Bin::LShr, src, sh32)
                                    if self.int_k(sh32).map(|v| v.1) == Some(32)
                                        && let V::Inst(si) = src
                                        && let Op::Bin(Bin::Shl, z, sh) = self.insts[si as usize].op
                                        && let Some((_, k)) = self.int_k(sh)
                                        && k > 0
                                        && k < 32
                                        && let Some(y) = zext_i32(self, z) =>
                                {
                                    let nk = self.k(ty, 32, 32 - k);
                                    self.insts[i as usize].op = Op::Bin(Bin::LShr, y, nk);
                                    *changed = true;
                                }
                                _ => {}
                            }
                        }
                        None
                    }
                    Cast::FpExt => {
                        if matches!(self.types[ty.0 as usize], TypeDef::Float)
                            && let V::Const(c) = x
                            && let Const::Half(bits) = self.consts[c as usize].1
                        {
                            let f = half_bits_to_f32(bits);
                            if !f.is_nan() {
                                return Some(self.f32(f.to_bits()));
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, ref args)
                if (guarded_fuse || cs_hot)
                    && args.len() == 2
                    && self.funcs[f as usize].name == "dx.op.unary.f32" =>
            {
                let (a0, a1) = (args[0], args[1]);
                if guarded_fuse
                    && self.int_k(a0) == Some((32, 6))
                    && let V::Inst(ni) = a1
                    && let Op::Bin(Bin::Sub, lhs, rhs) = self.insts[ni as usize].op
                    && self.float_bits_k(lhs) == Some(0x8000_0000)
                {
                    self.insts[i as usize].op = Op::Call(f, vec![a0, rhs]);
                    *changed = true;
                } else if cs_hot
                    && self.int_k(a0) == Some((32, 7))
                    && let V::Inst(mi) = a1
                    && let Op::Call(mf, ref margs) = self.insts[mi as usize].op
                    && margs.len() == 3
                    && self.funcs[mf as usize].name == "dx.op.binary.f32"
                    && matches!(self.int_k(margs[0]), Some((32, 35 | 36)))
                    && margs[1] == margs[2]
                {
                    let x = margs[1];
                    self.insts[i as usize].op = Op::Call(f, vec![a0, x]);
                    *changed = true;
                }
                None
            }
            Op::Call(f, ref args)
                if guarded_fuse
                    && args.len() == 4
                    && self.funcs[f as usize].name == "dx.op.tertiary.f32" =>
            {
                let (a0, a1, a2, a3) = (args[0], args[1], args[2], args[3]);
                if self.int_k(a0) == Some((32, 46)) {
                    let fneg_of = |m: &Self, v: V| -> Option<V> {
                        let V::Inst(ni) = v else { return None };
                        if let Op::Bin(Bin::Sub, lhs, rhs) = m.insts[ni as usize].op
                            && m.float_bits_k(lhs) == Some(0x8000_0000)
                        {
                            Some(rhs)
                        } else {
                            None
                        }
                    };
                    if let (Some(x), Some(y)) = (fneg_of(self, a1), fneg_of(self, a2)) {
                        self.insts[i as usize].op = Op::Call(f, vec![a0, x, y, a3]);
                        *changed = true;
                    } else if let (Some(kb), Some(y)) =
                        (self.float_bits_k(a1), fneg_of(self, a2))
                        && !f32::from_bits(kb).is_nan()
                    {
                        let nk = self.f32(kb ^ 0x8000_0000);
                        self.insts[i as usize].op = Op::Call(f, vec![a0, nk, y, a3]);
                        *changed = true;
                    } else if let (Some(x), Some(kb)) =
                        (fneg_of(self, a1), self.float_bits_k(a2))
                        && !f32::from_bits(kb).is_nan()
                    {
                        let nk = self.f32(kb ^ 0x8000_0000);
                        self.insts[i as usize].op = Op::Call(f, vec![a0, x, nk, a3]);
                        *changed = true;
                    }
                }
                None
            }
            Op::Call(f, ref args)
                if args.len() == 3 && self.funcs[f as usize].name == "dx.op.binary.i32" =>
            {
                let (a0, a1, a2) = (args[0], args[1], args[2]);
                let (_, code) = self.int_k(a0)?;
                let (ka, kb) = (
                    self.int_k(a1).map(|k| k.1 as u32),
                    self.int_k(a2).map(|k| k.1 as u32),
                );
                if let (Some(x), Some(y)) = (ka, kb) {
                    return match code {
                        39 => Some(self.i32(x.max(y))),
                        40 => Some(self.i32(x.min(y))),
                        _ => None,
                    };
                }
                if a1 == a2 && matches!(code, 39 | 40) {
                    return Some(a1);
                }
                let (dyn_v, k) = match (ka, kb) {
                    (Some(k), None) => (a2, k),
                    (None, Some(k)) => (a1, k),
                    _ => return None,
                };
                match (code, k) {
                    (39, 0) => Some(dyn_v),
                    (39, u32::MAX) => Some(self.i32(u32::MAX)),
                    (40, 0) => Some(self.i32(0)),
                    (40, u32::MAX) => Some(dyn_v),
                    (40, k) if self.max_u32_bound_with(dyn_v, 4, cs_hot) <= k
                        || self.known_u32_max(dyn_v, 12) <= k => Some(dyn_v),
                    (40, k) => {
                        let V::Inst(j) = dyn_v else { return None };
                        let Op::Call(g, inner) = &self.insts[j as usize].op else { return None };
                        let (x, y) = self.umin_args(*g, inner)?;
                        let base = match (self.int_k(x), self.int_k(y)) {
                            (Some((32, c)), _) if c > u64::from(k) => y,
                            (_, Some((32, c))) if c > u64::from(k) => x,
                            _ => return None,
                        };
                        if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                            args[if a1 == dyn_v { 1 } else { 2 }] = base;
                            *changed = true;
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, ref args)
                if args.len() == 3 && self.funcs[f as usize].name == "dx.op.binary.i16" =>
            {
                let (a0, a1, a2) = (args[0], args[1], args[2]);
                let (_, code) = self.int_k(a0)?;
                if !matches!(code, 37..=40) {
                    return None;
                }
                if a1 == a2 {
                    return Some(a1);
                }
                let (ka, kb) = (
                    self.int_k(a1).map(|k| k.1 as u16),
                    self.int_k(a2).map(|k| k.1 as u16),
                );
                if let (Some(x), Some(y)) = (ka, kb) {
                    let r = match code {
                        37 => (x as i16).max(y as i16) as u16,
                        38 => (x as i16).min(y as i16) as u16,
                        39 => x.max(y),
                        _ => x.min(y),
                    };
                    return Some(self.i16(r));
                }
                let (dyn_v, k) = match (ka, kb) {
                    (Some(k), None) => (a2, k),
                    (None, Some(k)) => (a1, k),
                    _ => return None,
                };
                match (code, k) {
                    (39, 0) | (40, u16::MAX) => Some(dyn_v),
                    (39, u16::MAX) => Some(self.i16(u16::MAX)),
                    (40, 0) => Some(self.i16(0)),
                    _ => None,
                }
            }
            Op::Call(f, ref args)
                if args.len() == 4 && self.funcs[f as usize].name == "dx.op.tertiary.i16" =>
            {
                let (a0, a1, a2, a3) = (args[0], args[1], args[2], args[3]);
                let (_, code) = self.int_k(a0)?;
                if !matches!(code, 48 | 49) {
                    return None;
                }
                let (Some((_, x)), Some((_, y)), Some((_, z))) =
                    (self.int_k(a1), self.int_k(a2), self.int_k(a3))
                else {
                    return None;
                };
                let r = (x as u16).wrapping_mul(y as u16).wrapping_add(z as u16);
                Some(self.i16(r))
            }
            Op::Call(f, ref args)
                if args.len() == 4 && self.funcs[f as usize].name == "dx.op.tertiary.i32" =>
            {
                let (a0, a1, a2, a3) = (args[0], args[1], args[2], args[3]);
                let (_, code) = self.int_k(a0)?;
                if !matches!(code, 51 | 52) {
                    return None;
                }
                let kw = self.int_k(a1).map(|k| (k.1 as u32) & 31);
                if kw == Some(0) {
                    return Some(self.i32(0));
                }
                let (Some(w), Some((_, ko))) = (kw, self.int_k(a2)) else {
                    return None;
                };
                let o = (ko as u32) & 31;
                if let Some((_, kv)) = self.int_k(a3) {
                    let res = if code == 52 {
                        let v = kv as u32;
                        if w + o < 32 {
                            (v << (32 - w - o)) >> (32 - w)
                        } else {
                            v >> o
                        }
                    } else {
                        let v = kv as i32;
                        (if w + o < 32 {
                            (v << (32 - w - o)) >> (32 - w)
                        } else {
                            v >> o
                        }) as u32
                    };
                    return Some(self.i32(res));
                }
                let src_mask = (((1u64 << w) - 1) << o) & 0xFFFF_FFFF;
                if (self.known_zeros(a3, 32, 4) & src_mask) == src_mask {
                    return Some(self.i32(0));
                }
                if let V::Inst(vi) = a3
                    && let Op::Bin(Bin::Or, x, y) = self.insts[vi as usize].op
                {
                    let keep = if (self.known_zeros(x, 32, 4) & src_mask) == src_mask {
                        Some(y)
                    } else if (self.known_zeros(y, 32, 4) & src_mask) == src_mask {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(nv) = keep {
                        self.insts[i as usize].op = Op::Call(f, vec![a0, a1, a2, nv]);
                        *changed = true;
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// If `v` is a dword read from one of the host's own root SRV tables
    /// (`SLOT_TABLES` or `SLOT_SHIFTS` in `ROOT_CBV_SPACE`, SRV class 0),
    /// returns that table's register slot.
    fn host_table_slot(&self, v: V) -> Option<u8> {
        let V::Inst(bc) = v else { return None };
        let Op::Cast(Cast::Bitcast, ext) = self.insts[bc as usize].op else {
            return None;
        };
        let V::Inst(ei) = ext else { return None };
        let Op::Extract(V::Inst(load), 0) = self.insts[ei as usize].op else {
            return None;
        };
        let Op::Call(f, args) = &self.insts[load as usize].op else {
            return None;
        };
        let name = self.funcs[*f as usize].name.as_str();
        if !name.starts_with("dx.op.rawBufferLoad.") {
            return None;
        }
        let call = |val: V, want: &str| -> Option<&[V]> {
            let V::Inst(a) = val else { return None };
            let Op::Call(cf, cargs) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*cf as usize].name == want).then_some(&cargs[..])
        };
        let annotated = call(*args.get(1)?, "dx.op.annotateHandle")?;
        let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
        let V::Const(bind) = *made.get(1)? else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return None;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        if field(2)? != u64::from(ROOT_CBV_SPACE) || field(3)? != 0 {
            return None;
        }
        let slot = field(0)?;
        if slot == u64::from(SLOT_SHIFTS) {
            Some(SLOT_SHIFTS)
        } else if slot == u64::from(SLOT_TABLES) {
            Some(SLOT_TABLES)
        } else {
            None
        }
    }

    /// [`WRAP`]: the value of the comparison `p a b` where it asks whether
    /// a 32-bit add wrapped (`x + y < y`, or `y > x + y`, either term) and
    /// the terms' upper bounds say it cannot: false. None for anything else.
    fn carry(&self, p: u8, a: V, b: V) -> Option<bool> {
        let (sum, term) = match p {
            pred::IULT => (a, b),
            pred::IUGT => (b, a),
            _ => return None,
        };
        let V::Inst(s) = sum else { return None };
        let Op::Bin(Bin::Add, x, y) = self.insts[s as usize].op else {
            return None;
        };
        if self.int_bits(self.type_of(sum)) != Some(32) || (term != x && term != y) {
            return None;
        }
        self.max_u32_bound(x, WRAP_DEPTH)
            .checked_add(self.max_u32_bound(y, WRAP_DEPTH))
            .map(|_| false)
    }

    /// For a call `umin(shifted(off, shift), k)` (`dx.op.binary.i32`
    /// opcode 40; `shifted` as `lower.rs` makes it: `select(off + shift <
    /// shift, off, off + shift)`) with a constant `k < 2^31`, `shift` at
    /// most `k` by its upper bound, and an add that may wrap (one that
    /// cannot is [`Self::carry`]'s): the function, `off`, `shift` and `k`.
    fn clamped_shift(&self, i: u32) -> Option<(u32, V, V, u32)> {
        let Op::Call(f, ref args) = self.insts[i as usize].op else {
            return None;
        };
        if args.len() != 3
            || self.funcs[f as usize].name != "dx.op.binary.i32"
            || self.int_k(args[0]) != Some((32, 40))
        {
            return None;
        }
        let (x, k) = match (self.int_k(args[1]), self.int_k(args[2])) {
            (None, Some((32, k))) => (args[1], k),
            (Some((32, k)), None) => (args[2], k),
            _ => return None,
        };
        let k = u32::try_from(k).ok().filter(|&k| k < 1 << 31)?;
        let V::Inst(sel) = x else { return None };
        let Op::Select(cond, off, sum) = self.insts[sel as usize].op else {
            return None;
        };
        let (V::Inst(c), V::Inst(s)) = (cond, sum) else {
            return None;
        };
        let Op::Bin(Bin::Add, p, q) = self.insts[s as usize].op else {
            return None;
        };
        let shift = if p == off {
            q
        } else if q == off {
            p
        } else {
            return None;
        };
        let wraps = match self.insts[c as usize].op {
            Op::Cmp(pred::IULT, a, b) => a == sum && b == shift,
            Op::Cmp(pred::IUGT, a, b) => a == shift && b == sum,
            _ => false,
        };
        if !wraps || self.int_bits(self.type_of(x)) != Some(32) {
            return None;
        }
        let top = self.max_u32_bound(shift, WRAP_DEPTH);
        if top > k || self.max_u32_bound(off, WRAP_DEPTH).checked_add(top).is_some() {
            return None;
        }
        Some((f, off, shift, k))
    }

    /// [`WRAP`]: each `umin(shifted(off, shift), k)` of
    /// [`Self::clamped_shift`] as `umin(off, k - shift) + shift`. The same
    /// value for every `off`, given `shift <= k < 2^31`:
    /// - `off <= k - shift`: `off + shift <= k` does not wrap, and both
    ///   are `off + shift`.
    /// - otherwise the new value is `k`. Where `off + shift` wraps, `off >=
    ///   2^32 - shift >= 2^32 - k > k` and the old one is `umin(off, k) =
    ///   k`; where it does not, `off + shift > k` and the old one is `k`.
    ///
    /// Three instructions for four, and `k - shift` is one value for every
    /// access through the view ([`REUSE`]). Returns whether anything
    /// changed.
    fn unwrap_shifted(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let mut pos = 0;
            while pos < self.blocks[b].body.len() {
                let i = self.blocks[b].body[pos];
                let Some((f, off, shift, k)) = self.clamped_shift(i) else {
                    pos += 1;
                    continue;
                };
                let ty = self.insts[i as usize].ty;
                let kv = self.i32(k);
                let code = self.i32(40);
                let room = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty,
                    op: Op::Bin(Bin::Sub, kv, shift),
                });
                let min = room + 1;
                self.insts.push(Inst {
                    ty,
                    op: Op::Call(f, vec![code, off, V::Inst(room)]),
                });
                self.insts[i as usize].op = Op::Bin(Bin::Add, V::Inst(min), shift);
                self.blocks[b].body.splice(pos..pos, [room, min]);
                pos += 3;
                changed = true;
            }
        }
        changed
    }

    /// Upper bound on an unsigned 32-bit integer value (`u32::MAX` if unknown).
    fn max_u32_bound(&self, v: V, depth: u32) -> u32 {
        self.max_u32_bound_with(v, depth, false)
    }

    fn max_u32_bound_with(&self, v: V, depth: u32, cs_hot: bool) -> u32 {
        if let Some((_, k)) = self.int_k(v) {
            return k as u32;
        }
        if depth == 0 {
            return u32::MAX;
        }
        // Host contract (`shader.rs` `SLOT_SHIFTS`): view shifts are 0, 4, 8 or 12.
        if self.host_table_slot(v) == Some(SLOT_SHIFTS) {
            return 12;
        }
        let V::Inst(i) = v else {
            return u32::MAX;
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Or, x, y) => self
                .max_u32_bound_with(*x, depth - 1, cs_hot)
                .checked_add(self.max_u32_bound_with(*y, depth - 1, cs_hot))
                .unwrap_or(u32::MAX),
            Op::Bin(Bin::Mul, x, y) if cs_hot => self
                .max_u32_bound_with(*x, depth - 1, cs_hot)
                .checked_mul(self.max_u32_bound_with(*y, depth - 1, cs_hot))
                .unwrap_or(u32::MAX),
            Op::Bin(Bin::And, x, y) => self
                .max_u32_bound_with(*x, depth - 1, cs_hot)
                .min(self.max_u32_bound_with(*y, depth - 1, cs_hot)),
            Op::Bin(Bin::URem, _, d) if cs_hot => match self.int_k(*d) {
                Some((_, dv)) if dv > 0 => (dv as u32) - 1,
                _ => u32::MAX,
            },
            Op::Bin(Bin::UDiv, x, d) if cs_hot => match self.int_k(*d) {
                Some((_, dv)) if dv > 0 => {
                    self.max_u32_bound_with(*x, depth - 1, cs_hot) / (dv as u32)
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::LShr, x, s) => {
                if let Some((_, sh)) = self.int_k(*s)
                    && sh < 32
                {
                    self.max_u32_bound_with(*x, depth - 1, cs_hot) >> (sh as u32)
                } else {
                    u32::MAX
                }
            }
            Op::Bin(Bin::Shl, x, s) => {
                if let Some((_, sh)) = self.int_k(*s)
                    && sh < 32
                {
                    let mx = self.max_u32_bound_with(*x, depth - 1, cs_hot);
                    if mx <= (u32::MAX >> (sh as u32)) {
                        mx << (sh as u32)
                    } else {
                        u32::MAX
                    }
                } else {
                    u32::MAX
                }
            }
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(b) if b < 32 => (1u32 << b) - 1,
                _ => u32::MAX,
            },
            Op::Select(cond, t, f) => {
                // Host contract (`shader.rs` `CONSTANTS_REACH`): when bit 31 of a
                // `SLOT_TABLES` entry is set (`in_heap`), `entry << 4 <= CONSTANTS_REACH`.
                let is_in_heap_offset = |c: V, arm: V| -> bool {
                    let V::Inst(ci) = c else { return false };
                    let Op::Cmp(pred::NE, lhs, rhs) = self.insts[ci as usize].op else {
                        return false;
                    };
                    let flag = if self.int_k(rhs) == Some((32, 0)) {
                        lhs
                    } else if self.int_k(lhs) == Some((32, 0)) {
                        rhs
                    } else {
                        return false;
                    };
                    let V::Inst(fi) = flag else { return false };
                    let Op::Bin(Bin::LShr, entry, top) = self.insts[fi as usize].op else {
                        return false;
                    };
                    if self.int_k(top) != Some((32, 31))
                        || self.host_table_slot(entry) != Some(SLOT_TABLES)
                    {
                        return false;
                    }
                    let V::Inst(ai) = arm else { return false };
                    matches!(
                        self.insts[ai as usize].op,
                        Op::Bin(Bin::Shl, e2, sh) if e2 == entry && self.int_k(sh) == Some((32, 4))
                    )
                };
                if is_in_heap_offset(*cond, *t) {
                    (CONSTANTS_REACH as u32).max(self.max_u32_bound_with(*f, depth - 1, cs_hot))
                } else {
                    self.max_u32_bound_with(*t, depth - 1, cs_hot)
                        .max(self.max_u32_bound_with(*f, depth - 1, cs_hot))
                }
            }
            Op::Call(f, args)
                if args.len() == 3
                    && self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && self.int_k(args[0]) == Some((32, 40)) =>
            {
                self.max_u32_bound_with(args[1], depth - 1, cs_hot)
                    .min(self.max_u32_bound_with(args[2], depth - 1, cs_hot))
            }
            Op::Call(f, args)
                if args.len() == 4
                    && self.funcs[*f as usize].name == "dx.op.tertiary.i32"
                    && self.int_k(args[0]) == Some((32, 52)) =>
            {
                if let Some((_, kw)) = self.int_k(args[1]) {
                    let bw = (kw as u32) & 31;
                    let w_bound = if bw == 0 { 0 } else { (1u32 << bw) - 1 };
                    if let Some((_, ko)) = self.int_k(args[2]) {
                        let bo = (ko as u32) & 31;
                        w_bound.min(self.max_u32_bound_with(args[3], depth - 1, cs_hot) >> bo)
                    } else {
                        w_bound
                    }
                } else {
                    u32::MAX
                }
            }
            Op::Call(f, args)
                if cs_hot
                    && args.len() == 4
                    && self.funcs[*f as usize].name == "dx.op.tertiary.i32"
                    && matches!(self.int_k(args[0]), Some((32, 48 | 49))) =>
            {
                self.max_u32_bound_with(args[1], depth - 1, cs_hot)
                    .checked_mul(self.max_u32_bound_with(args[2], depth - 1, cs_hot))
                    .and_then(|p| p.checked_add(self.max_u32_bound_with(args[3], depth - 1, cs_hot)))
                    .unwrap_or(u32::MAX)
            }
            Op::Call(f, args)
                if cs_hot
                    && args.len() == 2
                    && self.funcs[*f as usize].name == "dx.op.unaryBits.i32"
                    && self.int_k(args[0]) == Some((32, 31)) =>
            {
                32
            }
            _ => u32::MAX,
        }
    }

    /// Constant bitcast `from -> to` without emitting an instruction,
    /// rejecting signaling-NaN integer bit patterns into `f32`.
    /// Unpacks an `i16` directly when `x` is an `i32` packed from 16-bit
    /// halves (`Or(ZExt(lo), Shl(ZExt(hi), 16))` or `LShr(..., 16)`).
    fn unpack_i16_from_i32(&self, x: V, i16_ty: Ty) -> Option<V> {
        let zext_i16 = |v: V| -> Option<V> {
            let V::Inst(idx) = v else { return None };
            match self.insts[idx as usize].op {
                Op::Cast(Cast::ZExt | Cast::SExt, z) if self.type_of(z) == i16_ty => Some(z),
                _ => None,
            }
        };
        let shl16_i16 = |v: V| -> Option<V> {
            let V::Inst(idx) = v else { return None };
            let Op::Bin(Bin::Shl, inner, sh) = self.insts[idx as usize].op else {
                return None;
            };
            if self.int_k(sh) == Some((32, 16)) {
                zext_i16(inner)
            } else {
                None
            }
        };
        let low16_zero = |v: V| -> bool { (self.known_zeros(v, 32, 3) & 0xFFFF) == 0xFFFF };
        let high16_zero = |v: V| -> bool { (self.known_zeros(v, 32, 3) & 0xFFFF_0000) == 0xFFFF_0000 };
        let V::Inst(xi) = x else { return None };
        match self.insts[xi as usize].op {
            Op::Bin(Bin::Or, a, b) => {
                if let Some(lo) = zext_i16(a)
                    && low16_zero(b)
                {
                    return Some(lo);
                }
                if let Some(lo) = zext_i16(b)
                    && low16_zero(a)
                {
                    return Some(lo);
                }
                None
            }
            Op::Bin(Bin::LShr, inner, sh) if self.int_k(sh) == Some((32, 16)) => {
                let V::Inst(ii) = inner else { return None };
                if let Op::Bin(Bin::Or, a, b) = self.insts[ii as usize].op {
                    if let Some(hi) = shl16_i16(a)
                        && high16_zero(b)
                    {
                        return Some(hi);
                    }
                    if let Some(hi) = shl16_i16(b)
                        && high16_zero(a)
                    {
                        return Some(hi);
                    }
                } else if let Some(hi) = shl16_i16(inner) {
                    return Some(hi);
                }
                None
            }
            _ => None,
        }
    }

    /// Whether constant `v` (`from -> to`) can be bitcast without emitting an instruction.
    fn can_const_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        let V::Const(c) = v else { return false };
        let Some(to_ty) = self.types.get(to.0 as usize) else {
            return false;
        };
        let to_float = matches!(to_ty, TypeDef::Float);
        let to_half = matches!(to_ty, TypeDef::Half);
        match self.consts.get(c as usize).map(|(_, k)| k) {
            Some(Const::Int(bits)) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = *bits as u32;
                !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
            }
            Some(Const::Int(_)) if to_half && self.int_bits(from) == Some(16) => true,
            Some(Const::Float(_)) if self.int_bits(to) == Some(32) => true,
            Some(Const::Half(_)) if self.int_bits(to) == Some(16) => true,
            Some(Const::Undef) => true,
            _ => false,
        }
    }

    /// Whether `v` (`from -> to`) can be reinterpreted without emitting a bitcast instruction.
    fn can_free_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return true;
        }
        self.can_const_bitcast(v, from, to)
    }

    /// Constant bitcast `from -> to` without emitting an instruction,
    /// rejecting signaling-NaN integer bit patterns into `f32`.
    fn const_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        let V::Const(c) = v else { return None };
        let to_float = matches!(self.types.get(to.0 as usize)?, TypeDef::Float);
        let to_half = matches!(self.types.get(to.0 as usize)?, TypeDef::Half);
        match self.consts.get(c as usize)?.1 {
            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = bits as u32;
                if (b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0 {
                    return None;
                }
                Some(self.f32(b32))
            }
            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                Some(self.f16(bits as u16))
            }
            Const::Float(bits) if self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
            Const::Half(bits) if self.int_bits(to) == Some(16) => Some(self.i16(bits)),
            Const::Undef => Some(self.undef(to)),
            _ => None,
        }
    }

    /// Reinterprets `v` (`from -> to`) for free when `v` is an inverse bitcast
    /// from `to` or a bitcastable constant.
    fn free_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return Some(z);
        }
        self.const_bitcast(v, from, to)
    }

    /// Whether a `dx.op.*` name is a pure value-only math intrinsic safe to
    /// execute speculatively (never accesses descriptors, resources, inputs,
    /// or memory, and never traps on any bit pattern).
    pub(super) fn is_speculatable_pure_call(name: &str) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        matches!(
            base,
            "unary"
                | "unaryBits"
                | "binary"
                | "tertiary"
                | "quaternary"
                | "isSpecialFloat"
                | "legacyF16ToF32"
                | "legacyF32ToF16"
                | "bitcastI16toF16"
                | "bitcastF16toI16"
                | "makeDouble"
                | "splitDouble"
                | "dot2AddHalf"
                | "dot2"
                | "dot3"
                | "dot4"
        )
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    /// Returns a per-block bitmap where `after[b]` is `true` if block `b`
    /// contains a buffer write (`bufferStore`/`rawBufferStore`/`atomic`/`barrier`)
    /// or is reachable from any such block. For blocks with `after[b] == false`,
    /// no buffer write has executed on any path from entry to `b`.
    fn blocks_after_buffer_write(&self) -> Vec<bool> {
        let n = self.blocks.len();
        let mut after = vec![false; n];
        let is_write: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
                    || name == "barrier"
            })
            .collect();
        if !is_write.iter().any(|&w| w) {
            return after;
        }
        let mut work = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if blk.body.iter().any(|&i| {
                matches!(self.insts[i as usize].op, Op::Call(f, _) if is_write[f as usize])
            }) {
                after[b] = true;
                work.push(b);
            }
        }
        while let Some(b) = work.pop() {
            let succs: [Option<usize>; 2] = match self.blocks[b].term {
                Some(Term::Br(s)) => [Some(s), None],
                Some(Term::CondBr(_, t, f)) => [Some(t), (f != t).then_some(f)],
                _ => [None, None],
            };
            for s in succs.into_iter().flatten() {
                if !after[s] {
                    after[s] = true;
                    work.push(s);
                }
            }
        }
        after
    }

    /// Whether the module contains any `dx.op.barrier` call.
    fn has_barriers(&self) -> bool {
        let is_bar: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name == "dx.op.barrier")
            .collect();
        if !is_bar.iter().any(|&b| b) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_bar[f as usize])
        })
    }

    /// Whether `v` is an `annotateHandle` with read-only SRV `ResourceProperties`
    /// (bit 12 `0x1000` = UAV is 0, e.g. `ByteAddressBuffer` = 11).
    fn is_readonly_srv(&self, v: V) -> bool {
        let V::Inst(a) = v else { return false };
        let Op::Call(f, ref args) = self.insts[a as usize].op else {
            return false;
        };
        if self.funcs[f as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Const(props)) = args.get(2) else {
            return false;
        };
        let Const::Aggregate(ref fields) = self.consts[props as usize].1 else {
            return false;
        };
        let Some(&tag_c) = fields.first() else {
            return false;
        };
        matches!(self.consts[tag_c as usize].1, Const::Int(tag) if (tag as u64 & 0x1000) == 0)
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs, cs_hot: bool, pre_write: bool) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        if cs_hot && pre_write && args.get(1).is_some_and(|&h| self.is_readonly_srv(h)) {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let reg = field(0)?;
            let is_table = reg == u64::from(SLOT_TABLES)
                || reg == u64::from(SLOT_SHIFTS)
                || reg == u64::from(SLOT_STRIDES)
                || reg == u64::from(SLOT_MEMORY);
            Some(is_table && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// The handle `v` of the stage's lists of view slots
    /// (`t<SLOT_TABLES>` in [`ROOT_CBV_SPACE`], an SRV), as
    /// `Shader::root_srv_handle` makes it.
    #[cfg(test)]
    fn is_slot_tables(&self, v: V) -> bool {
        let call = |v: V, name: &str| -> Option<&[V]> {
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*f as usize].name == name).then_some(&args[..])
        };
        let binding = || -> Option<bool> {
            let annotated = call(v, "dx.op.annotateHandle")?;
            let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            Some(
                field(0)? == u64::from(SLOT_TABLES)
                    && field(1)? == u64::from(SLOT_TABLES)
                    && field(2)? == u64::from(ROOT_CBV_SPACE)
                    && field(3)? == 0,
            )
        };
        binding().unwrap_or(false)
    }

    #[cfg(test)]
    pub(super) fn is_slot_tables_for_tests(&self, v: V) -> bool {
        self.is_slot_tables(v)
    }

    fn is_hoistable_host_table(&self, v: V, cs_hot: bool) -> bool {
        let call = |v: V, name: &str| -> Option<&[V]> {
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*f as usize].name == name).then_some(&args[..])
        };
        let binding = || -> Option<bool> {
            let annotated = call(v, "dx.op.annotateHandle")?;
            let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let f0 = field(0)?;
            let f1 = field(1)?;
            let ok_reg = f0 == f1
                && (f0 == u64::from(SLOT_TABLES)
                    || (cs_hot
                        && (f0 == u64::from(SLOT_SHIFTS) || f0 == u64::from(SLOT_MEMORY))));
            Some(ok_reg && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// [`HOIST`]: whether `i` may run in a block above its own, on paths
    /// that did not run it, and give the same value there.
    fn movable(&self, effects: &[Effect], i: u32, ms_ps_hot: bool, cs_hot: bool) -> bool {
        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Bin(op, _, _) => {
                self.int_bits(inst.ty).is_none() || !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem)
            }
            Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let Some(name) = name.strip_prefix("dx.op.") else {
                    return false;
                };
                if name.starts_with("rawBufferLoad") {
                    return args
                        .get(1)
                        .is_some_and(|&h| self.is_hoistable_host_table(h, cs_hot));
                }
                if effects[*f as usize] != Effect::Pure {
                    return false;
                }
                let Some(code) = args.first().and_then(|&c| self.int_k(c)).map(|(_, k)| k) else {
                    return false;
                };
                match code {
                    // annotateHandle, createHandleFromBinding (no read of the
                    // resource: a constant buffer's rows may lie past what the
                    // title bound where the program does not read them)
                    216 | 217 => true,
                    // integer IMax, IMin, UMax, UMin; Bfrev, Countbits, FirstbitLo/Hi/SHi;
                    // IMad, UMad, Ibfe, Ubfe, Bfi
                    37..=40 | 30..=34 | 48 | 49 | 51..=53 => true,
                    // Pure non-trapping float/helper/resource-dimension DXIL ops
                    // (FAbs, Saturate, Cos, Sin, Exp, Frc, Log, Sqrt, Rsqrt, Round_*,
                    // FMax, FMin, FMad, getDimensions, legacyF32ToF16, legacyF16ToF32,
                    // isHelperLane).
                    6 | 7 | 12 | 13 | 21..=29 | 35 | 36 | 46 | 72 | 130 | 131 | 221
                        if ms_ps_hot =>
                    {
                        true
                    }
                    // createHandleFromHeap: only an index clamped below a
                    // constant (`Shader::heap_handle`'s UMin), or (under MS_PS_HOT)
                    // a constant in-bounds slot of the heap.
                    218 => args.get(1).is_some_and(|&x| {
                        if ms_ps_hot && let Some((32, k)) = self.int_k(x) {
                            let is_sampler =
                                args.get(2).and_then(|&s| self.int_k(s)).is_some_and(|(_, v)| v != 0);
                            let limit = if is_sampler { 2047 } else { 999_999 };
                            return k <= limit;
                        }
                        let V::Inst(m) = x else { return false };
                        let Op::Call(g, a) = &self.insts[m as usize].op else {
                            return false;
                        };
                        self.funcs[*g as usize].name == "dx.op.binary.i32"
                            && a.first().and_then(|&c| self.int_k(c)).is_some_and(|(_, k)| k == 40)
                            && a.get(2).and_then(|&c| self.int_k(c)).is_some()
                    }),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// [`HOIST`]: what makes two movable instructions ([`Self::movable`])
    /// the same value: the operation and its operands, integer sums,
    /// products and bit operations whichever way round.
    fn moved_key(&self, i: u32) -> Option<Moved> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                Moved::Bin(*op as u8, inst.ty, a, b)
            }
            Op::Cast(op, v) => Moved::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Moved::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Moved::Select(*c, *t, *f),
            Op::Extract(a, n) => Moved::Extract(*a, *n),
            Op::Call(f, args) => Moved::Call(*f, args.clone()),
            _ => return None,
        })
    }

    /// [`HOIST`]: one walk over the blocks, each after those above it.
    /// Returns whether anything changed.
    fn hoist(&mut self, pure_lane_id: bool, ms_ps_hot: bool, cs_hot: bool) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects_with_lane_id(pure_lane_id, ms_ps_hot);
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut idom = vec![usize::MAX; n];
        let mut depth = vec![0u32; n];
        for &b in &tree.order {
            for &c in &tree.children[b] {
                idom[c] = b;
                depth[c] = depth[b] + 1;
            }
        }
        let above = |a: usize, mut b: usize| {
            while depth[b] > depth[a] {
                b = idom[b];
            }
            a == b
        };
        let meet = |mut a: usize, mut b: usize| {
            while depth[a] > depth[b] {
                a = idom[a];
            }
            while depth[b] > depth[a] {
                b = idom[b];
            }
            while a != b {
                a = idom[a];
                b = idom[b];
            }
            a
        };
        let mut home = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[i as usize] = b;
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut moved: Vec<Vec<u32>> = vec![Vec::new(); n];
        // Per value: the instructions that make it, one per group of blocks
        // a block above them all could serve.
        let mut made: std::collections::HashMap<Moved, Vec<u32>> = std::collections::HashMap::new();
        let mut changed = false;
        for &b in &tree.order {
            for k in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[k];
                map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                if !self.movable(&effects, i, ms_ps_hot, cs_hot) {
                    continue;
                }
                let Some(key) = self.moved_key(i) else { continue };
                let reps = made.entry(key).or_default();
                let mut merged = false;
                for &r in reps.iter() {
                    let h = home[r as usize];
                    let to = meet(h, b);
                    if to != h {
                        let mut ready = true;
                        super::for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(o) = v {
                                let at = home[o as usize];
                                ready &= at != usize::MAX && above(at, to);
                            }
                        });
                        if !ready {
                            continue;
                        }
                        home[r as usize] = to;
                        moved[to].push(r);
                    }
                    repl[i as usize] = Some(V::Inst(r));
                    merged = true;
                    changed = true;
                    break;
                }
                if !merged {
                    reps.push(i);
                }
            }
        }
        if !changed {
            return false;
        }
        for &b in &tree.order {
            let keep = |i: &u32| repl[*i as usize].is_none() && home[*i as usize] == b;
            let mut body: Vec<u32> = self.blocks[b].body.iter().copied().filter(keep).collect();
            body.extend(moved[b].iter().copied().filter(keep));
            self.blocks[b].body = body;
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Extracts `((func_id, handle, index, elem_off), mask)` from a
    /// `dx.op.rawBufferLoad.*` (opcode 139) call with a valid constant mask `1..=15`.
    fn raw_buf_load_info(&self, i: u32, raw_buf_load_fn: &[bool]) -> Option<((u32, V, V, V), u8)> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !raw_buf_load_fn[*f as usize] || args.len() != 6 {
            return None;
        }
        if self.int_k(args[0]) != Some((32, 139)) {
            return None;
        }
        let (_, m) = self.int_k(args[4])?;
        let m = m as u8;
        if m == 0 || m > 15 {
            return None;
        }
        Some(((*f, args[1], args[2], args[3]), m))
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects_with_lane_id(
            passes & GUARDED_FUSE != 0,
            passes & MS_PS_HOT != 0,
        );
        let tree = self.dominator_tree();
        let no_barriers = passes & CS_HOT != 0 && passes & FIXED != 0 && !self.has_barriers();
        let after_write = if passes & CS_HOT != 0 && passes & FIXED != 0 && !no_barriers {
            self.blocks_after_buffer_write()
        } else {
            Vec::new()
        };
        let fixed = (passes & FIXED != 0).then(|| (!self.stores_to_buffers(), self.fixed_funcs()));
        let raw_buf_load_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let short = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                short.starts_with("rawBufferLoad.")
            })
            .collect();
        let has_raw_load = passes & (LOADS | FIXED) != 0 && raw_buf_load_fn.iter().any(|&x| x);
        // A narrower `rawBufferLoad` may reuse an earlier wider-mask load only
        // when it has no `extractvalue(..., 4)` (residency/OOB status) or
        // non-extract use, because OOB status can differ across widths.
        let raw_load_unsafe_narrow: Vec<bool> = if has_raw_load {
            let mut flags = vec![false; self.insts.len()];
            for blk in &self.blocks {
                for &u in blk.phis.iter().chain(&blk.body) {
                    match &self.insts[u as usize].op {
                        Op::Extract(V::Inst(src), lane) => {
                            if *lane >= 4 {
                                flags[*src as usize] = true;
                            }
                        }
                        op => {
                            for_each_operand(op, |v| {
                                if let V::Inst(src) = v {
                                    flags[src as usize] = true;
                                }
                            });
                        }
                    }
                }
                if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                    flags[src as usize] = true;
                }
            }
            flags
        } else {
            Vec::new()
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let canon = passes & CFG != 0;
        let mut known = InstSet { canon, ..InstSet::default() };
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        let mut known_raw: FxHashMap<(u32, V, V, V), (u8, u32)> = FxHashMap::default();
        let mut known_raw_undo: Vec<((u32, V, V, V), Option<(u8, u32)>)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet { canon, ..InstSet::default() };
        let mut read_raw: FxHashMap<(u32, V, V, V), (u8, u32)> = FxHashMap::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, raw_mark, bits_mark, cmp_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for (key, prev) in known_raw_undo.drain(raw_mark..).rev() {
                        match prev {
                            Some(val) => {
                                known_raw.insert(key, val);
                            }
                            None => {
                                known_raw.remove(&key);
                            }
                        }
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let raw_mark = known_raw_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            // Backedges don't invalidate the unique entry edge's condition.
            let p = tree.idom[b];
            if passes & FACTS != 0
                && b != 0
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
                && (b == t || b == f)
                && tree.preds[b].iter().all(|&q| q == p || dominates(&tree.idom, b, q))
            {
                self.learn(
                    &repl,
                    canon,
                    resolve(&repl, c),
                    b == t,
                    &mut facts,
                    8,
                );
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            read_raw.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&if canon {
                        canonical_cmp(p, x, y)
                    } else {
                        (p, x, y)
                    })
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed, passes)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed.as_ref().is_some_and(|(every, ff)| {
                        let pre_write = no_barriers || !after_write.get(b).copied().unwrap_or(true);
                        self.fixed_read(i, *every, ff, passes & CS_HOT != 0, pre_write)
                    }),
                    _ => false,
                };
                let raw_info = if has_raw_load && class == Effect::Reads {
                    self.raw_buf_load_info(i, &raw_buf_load_fn)
                } else {
                    None
                };
                if unchanging {
                    if let Some((rkey, cur_mask)) = raw_info
                        && let Some(&(prev_mask, prev_id)) = known_raw.get(&rkey)
                        && (prev_mask & cur_mask) == cur_mask
                        && (prev_mask == cur_mask || !raw_load_unsafe_narrow[i as usize])
                    {
                        repl[i as usize] = Some(V::Inst(prev_id));
                        changed = true;
                        continue;
                    }
                    match known.get_or_insert(&self.insts, &self.types, i) {
                        Lookup::Hit(first) => {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                    if let Some((rkey, cur_mask)) = raw_info {
                        let prev = known_raw.get(&rkey).copied();
                        if prev.is_none_or(|(pm, _)| cur_mask.count_ones() > pm.count_ones()) {
                            known_raw.insert(rkey, (cur_mask, i));
                            known_raw_undo.push((rkey, prev));
                        }
                    }
                } else if passes & LOADS != 0 && matches!(class, Effect::Reads | Effect::Lanes) {
                    // Reads of memory, and wave operations (the same lanes run
                    // the whole block): the block's own earlier one.
                    if let Some((rkey, cur_mask)) = raw_info
                        && let Some(&(prev_mask, prev_id)) = read_raw.get(&rkey)
                        && (prev_mask & cur_mask) == cur_mask
                        && (prev_mask == cur_mask || !raw_load_unsafe_narrow[i as usize])
                    {
                        repl[i as usize] = Some(V::Inst(prev_id));
                        changed = true;
                        continue;
                    }
                    if let Lookup::Hit(first) = read.get_or_insert(&self.insts, &self.types, i) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    if let Some((rkey, cur_mask)) = raw_info {
                        let prev = read_raw.get(&rkey).copied();
                        if prev.is_none_or(|(pm, _)| cur_mask.count_ones() > pm.count_ones()) {
                            read_raw.insert(rkey, (cur_mask, i));
                        }
                    }
                }
                if class == Effect::Writes {
                    read.clear();
                    read_raw.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, mut t, mut f)) = self.blocks[b].term {
                let mut c = resolve(&repl, c);
                if has_bits {
                    c = known_bit(&facts.bits, c);
                }
                if passes & FOLD != 0 {
                    while let Some(inner_c) = self.is_i1_not(c) {
                        let next_c = resolve(&repl, inner_c);
                        let next_c = if has_bits {
                            known_bit(&facts.bits, next_c)
                        } else {
                            next_c
                        };
                        if next_c == c {
                            break;
                        }
                        c = next_c;
                        std::mem::swap(&mut t, &mut f);
                        changed = true;
                    }
                }
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, raw_mark, bits_mark, cmp_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Rewrites single-use `select i1 (c, a, and(a, b))` into `and(a, or(c, b))`
    /// and `select i1 (c, or(a, b), a)` into `or(a, and(c, b))` in place (2 -> 2
    /// ops, zero new allocations) when the inner `and`/`or` is in the same block
    /// and `c` dominates it, unlocking `FACTS` `learn(And/Or)` and CSE.
    fn factor_select_i1(&mut self) -> bool {
        let n_insts = self.insts.len();
        if self.blocks.is_empty() || n_insts == 0 {
            return false;
        }
        let reached = self.reached();
        let mut use_count = vec![0u32; n_insts];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        use_count[src as usize] = use_count[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                use_count[c as usize] = use_count[c as usize].saturating_add(1);
            }
        }
        let mut def_block = vec![usize::MAX; n_insts];
        let mut def_pos = vec![0usize; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
                def_pos[p as usize] = 0;
            }
            for (k, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = k + 1;
            }
        }

        let mut mutated = vec![false; n_insts];
        let mut changed = false;

        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body_len = self.blocks[b].body.len();
            for idx in 0..body_len {
                let id = self.blocks[b].body[idx];
                let ty = self.insts[id as usize].ty;
                if mutated[id as usize] || self.int_bits(ty) != Some(1) {
                    continue;
                }
                let Op::Select(c, t, f) = self.insts[id as usize].op else {
                    continue;
                };
                if self.is_undef(c)
                    || self.int_k(c).is_some()
                    || self.is_undef(t)
                    || self.is_undef(f)
                {
                    continue;
                }
                let c_doms_u = |u: u32| -> bool {
                    match c {
                        V::Inst(cid) => {
                            let cb = def_block[cid as usize];
                            if cb == usize::MAX {
                                false
                            } else if cb == b {
                                def_pos[cid as usize] < def_pos[u as usize]
                            } else {
                                true
                            }
                        }
                        _ => true,
                    }
                };

                // Pattern 1: `select(c, a, u)` where single-use `u = and(a, b)` ->
                // `u = or(c, b)`, `id = and(a, u)`.
                if let V::Inst(u) = f
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::And, x, y) = self.insts[u as usize].op
                {
                    let other = if x == t {
                        Some(y)
                    } else if y == t {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::Or, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::And, t, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                        continue;
                    }
                }

                // Pattern 2: `select(c, u, a)` where single-use `u = or(a, b)` ->
                // `u = and(c, b)`, `id = or(a, u)`.
                if let V::Inst(u) = t
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::Or, x, y) = self.insts[u as usize].op
                {
                    let other = if x == f {
                        Some(y)
                    } else if y == f {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::And, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::Or, f, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Retypes `i32` PHI nodes whose only incoming edges and non-PHI uses are
    /// `bitcast f32 <-> i32` (or constant float bit patterns / peer candidates)
    /// directly to `f32`, eliminating loop-edge bitcasts.
    fn retype_float_phis(&mut self) -> bool {
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };

        let n_insts = self.insts.len();
        let mut is_cand = vec![false; n_insts];
        let mut init_cands: Vec<u32> = Vec::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if self.insts[p as usize].ty == i32t
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    is_cand[p as usize] = true;
                    init_cands.push(p);
                }
            }
        }
        if init_cands.is_empty() {
            return false;
        }

        let mut non_phi_users: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_consumers: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut phi_inputs: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(src) = v
                            && is_cand[src as usize]
                        {
                            phi_consumers.entry(src).or_default().push(p);
                            if is_cand[p as usize] {
                                phi_inputs.entry(p).or_default().push(src);
                            }
                        }
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && is_cand[src as usize]
                    {
                        non_phi_users.entry(src).or_default().push(id);
                    }
                });
            }
        }

        let is_bitcast_f32_to_i32 = |m: &Self, v: V| -> Option<V> {
            let V::Inst(src) = v else { return None };
            match m.insts[src as usize].op {
                Op::Cast(Cast::Bitcast, f_val) if m.type_of(f_val) == f32t => Some(f_val),
                _ => None,
            }
        };
        let is_bitcast_i32_to_f32 = |m: &Self, uid: u32, pid: u32| -> bool {
            matches!(
                m.insts[uid as usize].op,
                Op::Cast(Cast::Bitcast, V::Inst(src)) if src == pid && m.insts[uid as usize].ty == f32t
            )
        };

        for &p in &init_cands {
            let ok = non_phi_users
                .get(&p)
                .is_none_or(|us| us.iter().all(|&u| is_bitcast_i32_to_f32(self, u, p)));
            if !ok {
                is_cand[p as usize] = false;
            }
        }

        let prune = |m: &Self, is_cand: &mut [bool]| {
            let mut work = std::collections::VecDeque::new();
            let mut in_q = vec![false; n_insts];
            for &p in &init_cands {
                if is_cand[p as usize] {
                    work.push_back(p);
                    in_q[p as usize] = true;
                }
            }
            while let Some(p) = work.pop_front() {
                in_q[p as usize] = false;
                if !is_cand[p as usize] {
                    continue;
                }
                let consumers_ok = phi_consumers
                    .get(&p)
                    .is_none_or(|qs| qs.iter().all(|&q| is_cand[q as usize]));
                let inputs_ok = consumers_ok
                    && match &m.insts[p as usize].op {
                        Op::Phi(inc) => inc.iter().all(|&(v, _)| match v {
                            V::Inst(src) => is_cand[src as usize] || is_bitcast_f32_to_i32(m, v).is_some(),
                            V::Const(c) => match m.consts[c as usize].1 {
                                Const::Int(bits) => {
                                    let b32 = bits as u32;
                                    !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
                                }
                                Const::Undef => true,
                                _ => false,
                            },
                            _ => false,
                        }),
                        _ => false,
                    };
                if !inputs_ok {
                    is_cand[p as usize] = false;
                    for &q in phi_consumers.get(&p).into_iter().flatten() {
                        if is_cand[q as usize] && !in_q[q as usize] {
                            in_q[q as usize] = true;
                            work.push_back(q);
                        }
                    }
                    for &src in phi_inputs.get(&p).into_iter().flatten() {
                        if is_cand[src as usize] && !in_q[src as usize] {
                            in_q[src as usize] = true;
                            work.push_back(src);
                        }
                    }
                }
            }
        };
        prune(self, &mut is_cand);

        let mut reaches_bitcast = vec![false; n_insts];
        let mut rq = std::collections::VecDeque::new();
        for &p in &init_cands {
            if is_cand[p as usize] && !non_phi_users.get(&p).is_none_or(Vec::is_empty) {
                reaches_bitcast[p as usize] = true;
                rq.push_back(p);
            }
        }
        while let Some(q) = rq.pop_front() {
            for &src in phi_inputs.get(&q).into_iter().flatten() {
                if is_cand[src as usize] && !reaches_bitcast[src as usize] {
                    reaches_bitcast[src as usize] = true;
                    rq.push_back(src);
                }
            }
        }
        for &p in &init_cands {
            is_cand[p as usize] &= reaches_bitcast[p as usize];
        }
        prune(self, &mut is_cand);

        let mut cand_list: Vec<u32> = init_cands
            .iter()
            .copied()
            .filter(|&p| is_cand[p as usize])
            .collect();
        if cand_list.is_empty() {
            return false;
        }
        cand_list.sort_unstable();

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        for &p in &cand_list {
            if let Some(users) = non_phi_users.get(&p) {
                for &u in users {
                    repl[u as usize] = Some(V::Inst(p));
                }
            }
        }
        let mut new_phis: Vec<(u32, Vec<(V, usize)>)> = Vec::with_capacity(cand_list.len());
        for &p in &cand_list {
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else {
                continue;
            };
            let mut next_inc = Vec::with_capacity(inc.len());
            for (v, pred_blk) in inc {
                let mapped = match v {
                    V::Inst(src) if is_cand[src as usize] => V::Inst(src),
                    V::Inst(src) => match self.insts[src as usize].op {
                        Op::Cast(Cast::Bitcast, f_val) => resolve(&repl, f_val),
                        _ => unreachable!(),
                    },
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => self.f32(bits as u32),
                        Const::Undef => self.undef(f32t),
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                next_inc.push((mapped, pred_blk));
            }
            new_phis.push((p, next_inc));
        }
        for (p, next_inc) in new_phis {
            self.insts[p as usize].ty = f32t;
            self.insts[p as usize].op = Op::Phi(next_inc);
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Runs exact min-cut bitcast-carrier retyping across `i32 <-> f32` and
    /// `i16 <-> half`, including `Phi`, `Select`, `waveReadLaneAt`,
    /// `waveReadLaneFirst`, and (under `MS_PS_HOT`) `quadReadLaneAt`/`quadOp`.
    fn retype_bitcast_carriers_mincut_all(&mut self, ms_ps_hot: bool) -> bool {
        let mut changed = false;
        let find_ty = |m: &Self, needle: &TypeDef| -> Option<Ty> {
            m.types
                .iter()
                .position(|t| t == needle)
                .map(|i| Ty(i as u32))
        };
        if let (Some(i32t), Some(f32t)) = (
            find_ty(self, &TypeDef::Int(32)),
            find_ty(self, &TypeDef::Float),
        ) {
            changed |= self.retype_bitcast_carriers_mincut(i32t, f32t, ms_ps_hot);
            changed |= self.retype_bitcast_carriers_mincut(f32t, i32t, ms_ps_hot);
        }
        if let (Some(i16t), Some(f16t)) = (
            find_ty(self, &TypeDef::Int(16)),
            find_ty(self, &TypeDef::Half),
        ) {
            changed |= self.retype_bitcast_carriers_mincut(i16t, f16t, ms_ps_hot);
            changed |= self.retype_bitcast_carriers_mincut(f16t, i16t, ms_ps_hot);
        }
        changed
    }

    /// Retypes the globally optimal subset of `from_ty` bitcast-transparent
    /// carriers (`Phi`, `Select`, `waveReadLaneAt`, `waveReadLaneFirst`, and
    /// `quadReadLaneAt`/`quadOp`) to `to_ty` via an exact minimum s-t cut
    /// (Dinic's algorithm) over the shared-bitcast flow network. Strictly
    /// reduces total bitcasts.
    fn retype_bitcast_carriers_mincut(&mut self, from_ty: Ty, to_ty: Ty, ms_ps_hot: bool) -> bool {
        let from_def = self.types[from_ty.0 as usize].clone();
        let to_def = self.types[to_ty.0 as usize].clone();
        let (from_suf, to_suf) = match (&from_def, &to_def) {
            (TypeDef::Int(32), TypeDef::Float) => ("i32", "f32"),
            (TypeDef::Float, TypeDef::Int(32)) => ("f32", "i32"),
            (TypeDef::Int(16), TypeDef::Half) => ("i16", "f16"),
            (TypeDef::Half, TypeDef::Int(16)) => ("f16", "i16"),
            _ => return false,
        };
        let wave_at_from = format!("dx.op.waveReadLaneAt.{from_suf}");
        let wave_first_from = format!("dx.op.waveReadLaneFirst.{from_suf}");
        let quad_at_from = format!("dx.op.quadReadLaneAt.{from_suf}");
        let quad_op_from = format!("dx.op.quadOp.{from_suf}");

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum CarrierKind {
            Phi,
            Select,
            WaveAt(u32),
            WaveFirst(u32),
            QuadAt(u32),
            QuadOp(u32),
        }

        let const_convertible = |m: &Self, c: u32| -> bool {
            match (&from_def, &to_def, &m.consts[c as usize].1) {
                (_, _, Const::Undef) => true,
                (TypeDef::Int(32), TypeDef::Float, Const::Int(bits)) => {
                    let b = *bits as u32;
                    let is_snan =
                        (b & 0x7f80_0000) == 0x7f80_0000 && (b & 0x007f_ffff) != 0 && (b & 0x0040_0000) == 0;
                    !is_snan
                }
                (TypeDef::Float, TypeDef::Int(32), Const::Float(_)) => true,
                (TypeDef::Int(16), TypeDef::Half, Const::Int(bits)) => {
                    let b = *bits as u16;
                    let is_snan = (b & 0x7c00) == 0x7c00 && (b & 0x03ff) != 0 && (b & 0x0200) == 0;
                    !is_snan
                }
                (TypeDef::Half, TypeDef::Int(16), Const::Half(_)) => true,
                _ => false,
            }
        };

        let is_bitcast_in = |m: &Self, v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            if m.insts[id as usize].ty != from_ty {
                return None;
            }
            if let Op::Cast(Cast::Bitcast, src) = m.insts[id as usize].op
                && m.type_of(src) == to_ty
            {
                Some(src)
            } else {
                None
            }
        };

        let orig_inst_len = self.insts.len();
        let mut def_loc: Vec<(usize, bool)> = vec![(usize::MAX, false); orig_inst_len];
        let mut carriers: FxHashMap<u32, CarrierKind> = FxHashMap::default();
        let mut carrier_list: Vec<u32> = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            for &id in &blk.phis {
                def_loc[id as usize] = (bi, true);
                if self.insts[id as usize].ty == from_ty
                    && matches!(self.insts[id as usize].op, Op::Phi(_))
                {
                    carriers.insert(id, CarrierKind::Phi);
                    carrier_list.push(id);
                }
            }
            for &id in &blk.body {
                def_loc[id as usize] = (bi, false);
                if self.insts[id as usize].ty != from_ty {
                    continue;
                }
                match &self.insts[id as usize].op {
                    Op::Select(_, _, _) => {
                        carriers.insert(id, CarrierKind::Select);
                        carrier_list.push(id);
                    }
                    Op::Call(f, args) => {
                        let fname = self.funcs[*f as usize].name.as_str();
                        if fname == wave_at_from
                            && args.len() == 3
                            && self.int_k(args[0]).map(|k| k.1) == Some(117)
                        {
                            carriers.insert(id, CarrierKind::WaveAt(*f));
                            carrier_list.push(id);
                        } else if fname == wave_first_from
                            && args.len() == 2
                            && self.int_k(args[0]).map(|k| k.1) == Some(118)
                        {
                            carriers.insert(id, CarrierKind::WaveFirst(*f));
                            carrier_list.push(id);
                        } else if ms_ps_hot
                            && fname == quad_at_from
                            && args.len() == 3
                            && self.int_k(args[0]).map(|k| k.1) == Some(122)
                        {
                            carriers.insert(id, CarrierKind::QuadAt(*f));
                            carrier_list.push(id);
                        } else if ms_ps_hot
                            && fname == quad_op_from
                            && args.len() == 3
                            && self.int_k(args[0]).map(|k| k.1) == Some(123)
                        {
                            carriers.insert(id, CarrierKind::QuadOp(*f));
                            carrier_list.push(id);
                        }
                    }
                    _ => {}
                }
            }
        }
        if carrier_list.is_empty() {
            return false;
        }

        let mut carrier_in_carriers: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut carrier_in_bc: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut carrier_in_other: FxHashMap<V, Vec<u32>> = FxHashMap::default();
        let mut pinned_to_s: HashSet<u32> = HashSet::new();
        let mut has_any_bc = false;

        for &cid in &carrier_list {
            let mut seen_v: Vec<V> = Vec::new();
            let mut add_in = |v: V| {
                if !seen_v.contains(&v) {
                    seen_v.push(v);
                }
            };
            match &self.insts[cid as usize].op {
                Op::Phi(inc) => {
                    for &(v, _) in inc {
                        add_in(v);
                    }
                }
                Op::Select(_, t, f) => {
                    add_in(*t);
                    add_in(*f);
                }
                Op::Call(_, args) => {
                    add_in(args[1]);
                }
                _ => {}
            }
            for v in seen_v {
                match v {
                    V::Inst(src) if carriers.contains_key(&src) => {
                        carrier_in_carriers.entry(src).or_default().push(cid);
                    }
                    V::Inst(src) if is_bitcast_in(self, v).is_some() => {
                        carrier_in_bc.entry(src).or_default().push(cid);
                        has_any_bc = true;
                    }
                    V::Const(k) => {
                        if !const_convertible(self, k) {
                            pinned_to_s.insert(cid);
                        }
                    }
                    V::Inst(_) => {
                        carrier_in_other.entry(v).or_default().push(cid);
                    }
                    _ => {
                        pinned_to_s.insert(cid);
                    }
                }
            }
        }

        let mut carrier_bc_outs: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut carrier_has_non_bc_out: HashSet<u32> = HashSet::new();
        let mut bc_in_has_non_carrier_user: HashSet<u32> = HashSet::new();

        for blk in &self.blocks {
            for &uid in blk.phis.iter().chain(&blk.body) {
                let u_carrier = carriers.get(&uid).copied();
                if self.insts[uid as usize].ty == to_ty
                    && let Op::Cast(Cast::Bitcast, V::Inst(src)) = self.insts[uid as usize].op
                    && carriers.contains_key(&src)
                {
                    carrier_bc_outs.entry(src).or_default().push(uid);
                    has_any_bc = true;
                    continue;
                }
                match (u_carrier, &self.insts[uid as usize].op) {
                    (Some(CarrierKind::Phi), Op::Phi(_)) => {}
                    (Some(CarrierKind::Select), Op::Select(cond, _, _)) => {
                        if let V::Inst(src) = *cond {
                            if carriers.contains_key(&src) {
                                carrier_has_non_bc_out.insert(src);
                            }
                            if carrier_in_bc.contains_key(&src) {
                                bc_in_has_non_carrier_user.insert(src);
                            }
                        }
                    }
                    (
                        Some(
                            CarrierKind::WaveAt(_)
                                | CarrierKind::QuadAt(_)
                                | CarrierKind::QuadOp(_),
                        ),
                        Op::Call(_, args),
                    ) => {
                        for &v in &[args[0], args[2]] {
                            if let V::Inst(src) = v {
                                if carriers.contains_key(&src) {
                                    carrier_has_non_bc_out.insert(src);
                                }
                                if carrier_in_bc.contains_key(&src) {
                                    bc_in_has_non_carrier_user.insert(src);
                                }
                            }
                        }
                    }
                    (Some(CarrierKind::WaveFirst(_)), Op::Call(_, args)) => {
                        if let V::Inst(src) = args[0] {
                            if carriers.contains_key(&src) {
                                carrier_has_non_bc_out.insert(src);
                            }
                            if carrier_in_bc.contains_key(&src) {
                                bc_in_has_non_carrier_user.insert(src);
                            }
                        }
                    }
                    _ => {
                        for_each_operand(&self.insts[uid as usize].op, |v| {
                            if let V::Inst(src) = v {
                                if carriers.contains_key(&src) {
                                    carrier_has_non_bc_out.insert(src);
                                }
                                if carrier_in_bc.contains_key(&src) {
                                    bc_in_has_non_carrier_user.insert(src);
                                }
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term {
                if carriers.contains_key(&src) {
                    carrier_has_non_bc_out.insert(src);
                }
                if carrier_in_bc.contains_key(&src) {
                    bc_in_has_non_carrier_user.insert(src);
                }
            }
        }
        if !has_any_bc {
            return false;
        }

        struct Edge {
            to: usize,
            cap: i32,
            rev: usize,
        }
        struct Dinic {
            adj: Vec<Vec<Edge>>,
        }
        impl Dinic {
            fn new(n: usize) -> Self {
                Self {
                    adj: (0..n).map(|_| Vec::new()).collect(),
                }
            }
            fn add_node(&mut self) -> usize {
                let id = self.adj.len();
                self.adj.push(Vec::new());
                id
            }
            fn add_edge(&mut self, u: usize, v: usize, cap: i32) {
                let ru = self.adj[v].len();
                let rv = self.adj[u].len();
                self.adj[u].push(Edge { to: v, cap, rev: ru });
                self.adj[v].push(Edge { to: u, cap: 0, rev: rv });
            }
            fn max_flow(&mut self, s: usize, t: usize) -> (i32, Vec<bool>) {
                let n = self.adj.len();
                let mut level = vec![-1i32; n];
                let mut q = std::collections::VecDeque::new();
                let mut flow = 0i32;
                loop {
                    level.fill(-1);
                    level[s] = 0;
                    q.clear();
                    q.push_back(s);
                    while let Some(u) = q.pop_front() {
                        for e in &self.adj[u] {
                            if e.cap > 0 && level[e.to] < 0 {
                                level[e.to] = level[u] + 1;
                                q.push_back(e.to);
                            }
                        }
                    }
                    if level[t] < 0 {
                        break;
                    }
                    let mut it = vec![0usize; n];
                    fn dfs(
                        adj: &mut [Vec<Edge>],
                        level: &[i32],
                        it: &mut [usize],
                        u: usize,
                        t: usize,
                        pushed: i32,
                    ) -> i32 {
                        if u == t || pushed == 0 {
                            return pushed;
                        }
                        while it[u] < adj[u].len() {
                            let i = it[u];
                            let (v, cap, rev) = (adj[u][i].to, adj[u][i].cap, adj[u][i].rev);
                            if cap > 0 && level[v] == level[u] + 1 {
                                let tr = dfs(adj, level, it, v, t, pushed.min(cap));
                                if tr > 0 {
                                    adj[u][i].cap -= tr;
                                    adj[v][rev].cap += tr;
                                    return tr;
                                }
                            }
                            it[u] += 1;
                        }
                        0
                    }
                    loop {
                        let p = dfs(&mut self.adj, &level, &mut it, s, t, i32::MAX / 4);
                        if p == 0 {
                            break;
                        }
                        flow += p;
                    }
                }
                let mut vis = vec![false; n];
                vis[s] = true;
                q.clear();
                q.push_back(s);
                while let Some(u) = q.pop_front() {
                    for e in &self.adj[u] {
                        if e.cap > 0 && !vis[e.to] {
                            vis[e.to] = true;
                            q.push_back(e.to);
                        }
                    }
                }
                (flow, vis)
            }
        }

        const S: usize = 0;
        const T: usize = 1;
        const INF: i32 = 1_000_000;

        let mut node_of: FxHashMap<u32, usize> = FxHashMap::default();
        for (i, &cid) in carrier_list.iter().enumerate() {
            node_of.insert(cid, 2 + i);
        }
        let mut g = Dinic::new(2 + carrier_list.len());
        let mut trivial_cut: i32 = 0;

        for &cid in &carrier_list {
            let u = node_of[&cid];
            if pinned_to_s.contains(&cid) {
                g.add_edge(S, u, INF);
            }
            let c_users = carrier_in_carriers.get(&cid);
            let has_non_bc = carrier_has_non_bc_out.contains(&cid);
            if let Some(users) = c_users {
                let s2t = g.add_node();
                g.add_edge(u, s2t, 1);
                for &cu in users {
                    g.add_edge(s2t, node_of[&cu], INF);
                }
            }
            if has_non_bc || c_users.is_some() {
                let t2s = g.add_node();
                g.add_edge(t2s, u, 1);
                if has_non_bc {
                    g.add_edge(S, t2s, INF);
                }
                if let Some(users) = c_users {
                    for &cu in users {
                        g.add_edge(node_of[&cu], t2s, INF);
                    }
                }
            }
            if let Some(bcs) = carrier_bc_outs.get(&cid) {
                let k = bcs.len() as i32;
                g.add_edge(u, T, k);
                trivial_cut += k;
            }
        }

        let mut bc_in_keys: Vec<u32> = carrier_in_bc.keys().copied().collect();
        bc_in_keys.sort_unstable();
        for bc_id in bc_in_keys {
            let bnode = g.add_node();
            g.add_edge(bnode, T, 1);
            trivial_cut += 1;
            if bc_in_has_non_carrier_user.contains(&bc_id) {
                g.add_edge(S, bnode, INF);
            }
            for &cu in &carrier_in_bc[&bc_id] {
                g.add_edge(node_of[&cu], bnode, INF);
            }
        }

        for (&_v, users) in &carrier_in_other {
            let wnode = g.add_node();
            g.add_edge(S, wnode, 1);
            for &cu in users {
                g.add_edge(wnode, node_of[&cu], INF);
            }
        }

        let (min_cut, vis) = g.max_flow(S, T);
        if min_cut >= trivial_cut {
            return false;
        }

        let mut retyped: HashSet<u32> = HashSet::new();
        let mut retyped_list: Vec<u32> = Vec::new();
        for &cid in &carrier_list {
            if !vis[node_of[&cid]] {
                retyped.insert(cid);
                retyped_list.push(cid);
            }
        }
        if retyped_list.is_empty() {
            return false;
        }

        let mut wave_at_to_fn: Option<u32> = None;
        let mut wave_first_to_fn: Option<u32> = None;
        let mut quad_at_to_fn: Option<u32> = None;
        let mut quad_op_to_fn: Option<u32> = None;
        let i32t_opt = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32));
        for &cid in &retyped_list {
            match carriers[&cid] {
                CarrierKind::WaveAt(orig_f) if wave_at_to_fn.is_none() => {
                    let i32t = i32t_opt.unwrap();
                    let attr = self.funcs[orig_f as usize].attr;
                    let fty = self.ty(TypeDef::Func(to_ty, vec![i32t, to_ty, i32t]));
                    let fname = format!("dx.op.waveReadLaneAt.{to_suf}");
                    let V::Func(fid) = self.function(&fname, fty, attr, false) else {
                        unreachable!();
                    };
                    wave_at_to_fn = Some(fid);
                }
                CarrierKind::WaveFirst(orig_f) if wave_first_to_fn.is_none() => {
                    let i32t = i32t_opt.unwrap();
                    let attr = self.funcs[orig_f as usize].attr;
                    let fty = self.ty(TypeDef::Func(to_ty, vec![i32t, to_ty]));
                    let fname = format!("dx.op.waveReadLaneFirst.{to_suf}");
                    let V::Func(fid) = self.function(&fname, fty, attr, false) else {
                        unreachable!();
                    };
                    wave_first_to_fn = Some(fid);
                }
                CarrierKind::QuadAt(orig_f) if quad_at_to_fn.is_none() => {
                    let i32t = i32t_opt.unwrap();
                    let attr = self.funcs[orig_f as usize].attr;
                    let fty = self.ty(TypeDef::Func(to_ty, vec![i32t, to_ty, i32t]));
                    let fname = format!("dx.op.quadReadLaneAt.{to_suf}");
                    let V::Func(fid) = self.function(&fname, fty, attr, false) else {
                        unreachable!();
                    };
                    quad_at_to_fn = Some(fid);
                }
                CarrierKind::QuadOp(orig_f) if quad_op_to_fn.is_none() => {
                    let i32t = i32t_opt.unwrap();
                    let i8t = self.ty(TypeDef::Int(8));
                    let attr = self.funcs[orig_f as usize].attr;
                    let fty = self.ty(TypeDef::Func(to_ty, vec![i32t, to_ty, i8t]));
                    let fname = format!("dx.op.quadOp.{to_suf}");
                    let V::Func(fid) = self.function(&fname, fty, attr, false) else {
                        unreachable!();
                    };
                    quad_op_to_fn = Some(fid);
                }
                _ => {}
            }
        }

        let mut insert_at_head: Vec<Vec<u32>> = vec![Vec::new(); self.blocks.len()];
        let mut insert_after: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut schedule_after = |val: V, new_id: u32| match val {
            V::Inst(src) => {
                let (bi, is_phi) = def_loc[src as usize];
                if is_phi {
                    insert_at_head[bi].push(new_id);
                } else {
                    insert_after.entry(src).or_default().push(new_id);
                }
            }
            _ => unreachable!(),
        };

        let mut repl: Vec<Option<V>> = vec![None; orig_inst_len];
        for &cid in &retyped_list {
            if let Some(bcs) = carrier_bc_outs.get(&cid) {
                for &bc_id in bcs {
                    repl[bc_id as usize] = Some(V::Inst(cid));
                }
            }
        }

        let mut in_cast_map: FxHashMap<V, V> = FxHashMap::default();
        for &cid in &retyped_list {
            let mut check_in = |m: &mut Self, v: V| match v {
                V::Inst(src) if retyped.contains(&src) => {}
                V::Inst(_) if is_bitcast_in(m, v).is_some() => {}
                V::Const(_) => {}
                V::Inst(_) => {
                    if !in_cast_map.contains_key(&v) {
                        let bc_id = m.insts.len() as u32;
                        m.insts.push(Inst {
                            op: Op::Cast(Cast::Bitcast, v),
                            ty: to_ty,
                        });
                        schedule_after(v, bc_id);
                        in_cast_map.insert(v, V::Inst(bc_id));
                    }
                }
                _ => {}
            };
            let op_clone = self.insts[cid as usize].op.clone();
            match op_clone {
                Op::Phi(inc) => {
                    for (v, _) in inc {
                        check_in(self, v);
                    }
                }
                Op::Select(_, t, f) => {
                    check_in(self, t);
                    check_in(self, f);
                }
                Op::Call(_, args) => {
                    check_in(self, args[1]);
                }
                _ => {}
            }
        }

        let mut out_cast_map: FxHashMap<u32, V> = FxHashMap::default();
        for &cid in &retyped_list {
            let needs_out = carrier_has_non_bc_out.contains(&cid)
                || carrier_in_carriers
                    .get(&cid)
                    .is_some_and(|us| us.iter().any(|u| !retyped.contains(u)));
            if needs_out {
                let bc_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    op: Op::Cast(Cast::Bitcast, V::Inst(cid)),
                    ty: from_ty,
                });
                schedule_after(V::Inst(cid), bc_id);
                out_cast_map.insert(cid, V::Inst(bc_id));
            }
        }

        let map_non_retyped = |v: V| -> V {
            if let V::Inst(src) = v {
                if repl[src as usize].is_some() {
                    return resolve(&repl, v);
                }
                if let Some(&bc) = out_cast_map.get(&src) {
                    return bc;
                }
            }
            v
        };

        let mut updates: Vec<(u32, Op)> = Vec::with_capacity(retyped_list.len());
        for &cid in &retyped_list {
            let op = self.insts[cid as usize].op.clone();
            let map_carried = |m: &mut Self, v: V| -> V {
                match v {
                    V::Inst(src) if retyped.contains(&src) => V::Inst(src),
                    V::Inst(src) if is_bitcast_in(m, v).is_some() => match m.insts[src as usize].op {
                        Op::Cast(Cast::Bitcast, val) => resolve(&repl, val),
                        _ => unreachable!(),
                    },
                    V::Const(c) => match (&from_def, &to_def, m.consts[c as usize].1.clone()) {
                        (_, _, Const::Undef) => m.undef(to_ty),
                        (TypeDef::Int(32), TypeDef::Float, Const::Int(bits)) => m.f32(bits as u32),
                        (TypeDef::Float, TypeDef::Int(32), Const::Float(bits)) => {
                            m.int_const(to_ty, i64::from(bits as i32))
                        }
                        (TypeDef::Int(16), TypeDef::Half, Const::Int(bits)) => m.f16(bits as u16),
                        (TypeDef::Half, TypeDef::Int(16), Const::Half(bits)) => m.i16(bits),
                        _ => unreachable!(),
                    },
                    _ => in_cast_map[&v],
                }
            };
            let new_op = match op {
                Op::Phi(inc) => Op::Phi(
                    inc.into_iter()
                        .map(|(v, pred_blk)| (map_carried(self, v), pred_blk))
                        .collect(),
                ),
                Op::Select(c, t, f) => {
                    let t2 = map_carried(self, t);
                    let f2 = map_carried(self, f);
                    Op::Select(map_non_retyped(c), t2, f2)
                }
                Op::Call(_, mut args) => match carriers[&cid] {
                    CarrierKind::WaveAt(_) => {
                        args[1] = map_carried(self, args[1]);
                        args[2] = map_non_retyped(args[2]);
                        Op::Call(wave_at_to_fn.unwrap(), args)
                    }
                    CarrierKind::WaveFirst(_) => {
                        args[1] = map_carried(self, args[1]);
                        Op::Call(wave_first_to_fn.unwrap(), args)
                    }
                    CarrierKind::QuadAt(_) => {
                        args[1] = map_carried(self, args[1]);
                        args[2] = map_non_retyped(args[2]);
                        Op::Call(quad_at_to_fn.unwrap(), args)
                    }
                    CarrierKind::QuadOp(_) => {
                        args[1] = map_carried(self, args[1]);
                        args[2] = map_non_retyped(args[2]);
                        Op::Call(quad_op_to_fn.unwrap(), args)
                    }
                    _ => unreachable!(),
                },
                _ => continue,
            };
            updates.push((cid, new_op));
        }
        for (cid, new_op) in updates {
            self.insts[cid as usize].ty = to_ty;
            self.insts[cid as usize].op = new_op;
        }

        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                if (id as usize) >= orig_inst_len
                    || retyped.contains(&id)
                    || repl[id as usize].is_some()
                {
                    continue;
                }
                map_operands(&mut self.insts[id as usize].op, |v| map_non_retyped(v));
            }
        }
        for (bi, blk) in self.blocks.iter_mut().enumerate() {
            let head = &insert_at_head[bi];
            let mut new_body = Vec::with_capacity(blk.body.len() + head.len());
            new_body.extend_from_slice(head);
            for &id in &blk.body {
                if (id as usize) >= orig_inst_len || repl[id as usize].is_none() {
                    new_body.push(id);
                }
                if let Some(after) = insert_after.get(&id) {
                    new_body.extend_from_slice(after);
                }
            }
            blk.body = new_body;
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(map_non_retyped(c), t, f));
            }
        }
        true
    }

    /// Folds float bit-pattern idioms over `and(bitcast float x to i32, 0x7FFF_FFFF)`:
    /// - `icmp ugt/ult (abs_bits, 0x7F80_0000)` -> `fcmp uno float x, x`
    /// - `icmp ule/uge (abs_bits, 0x7F80_0000)` -> `fcmp ord float x, x`
    /// - `bitcast i32 abs_bits to float` -> `dx.op.unary.f32(6, x)` (`FAbs`)
    /// - when `fold_zero` is true (after `simplify_legacy_mul`):
    ///   `icmp eq (abs_bits, 0)` -> `fcmp oeq float x, 0.0`,
    ///   `icmp ne (abs_bits, 0)` -> `fcmp une float x, 0.0`.
    fn fold_float_bit_patterns(&mut self, fold_zero: bool) -> bool {
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };

        let abs_float_src = |m: &Self, v: V| -> Option<V> {
            let V::Inst(aid) = v else { return None };
            let Op::Bin(Bin::And, a, b) = m.insts[aid as usize].op else {
                return None;
            };
            let bc_v = match (m.int_k(a), m.int_k(b)) {
                (None, Some((32, 0x7FFF_FFFF))) => a,
                (Some((32, 0x7FFF_FFFF)), None) => b,
                _ => return None,
            };
            let V::Inst(bid) = bc_v else { return None };
            if let Op::Cast(Cast::Bitcast, x) = m.insts[bid as usize].op
                && m.type_of(x) == f32t
            {
                Some(x)
            } else {
                None
            }
        };

        enum Rewrite {
            Cmp(u8, V, V),
            FAbs(V),
        }
        let mut rewrites: Vec<(u32, Rewrite)> = Vec::new();
        let mut need_fabs = false;
        let mut need_zero = false;

        for blk in &self.blocks {
            for &id in &blk.body {
                match self.insts[id as usize].op {
                    Op::Cmp(p, a, b) => {
                        let (abs_v, k, swapped) = match (self.int_k(a), self.int_k(b)) {
                            (None, Some((32, k))) => (a, k as u32, false),
                            (Some((32, k)), None) => (b, k as u32, true),
                            _ => continue,
                        };
                        let Some(x) = abs_float_src(self, abs_v) else {
                            continue;
                        };
                        let p_norm = if swapped {
                            match p {
                                pred::IUGT => pred::IULT,
                                pred::IULT => pred::IUGT,
                                pred::IUGE => pred::IULE,
                                pred::IULE => pred::IUGE,
                                other => other,
                            }
                        } else {
                            p
                        };
                        if k == 0x7F80_0000 {
                            if p_norm == pred::IUGT {
                                rewrites.push((id, Rewrite::Cmp(pred::UNO, x, x)));
                            } else if p_norm == pred::IULE {
                                rewrites.push((id, Rewrite::Cmp(pred::ORD, x, x)));
                            }
                        } else if fold_zero && k == 0 {
                            if p_norm == pred::EQ {
                                need_zero = true;
                                rewrites.push((id, Rewrite::Cmp(pred::OEQ, x, x)));
                            } else if p_norm == pred::NE {
                                need_zero = true;
                                rewrites.push((id, Rewrite::Cmp(pred::UNE, x, x)));
                            }
                        }
                    }
                    Op::Cast(Cast::Bitcast, v) if self.insts[id as usize].ty == f32t => {
                        if let Some(x) = abs_float_src(self, v) {
                            need_fabs = true;
                            rewrites.push((id, Rewrite::FAbs(x)));
                        }
                    }
                    _ => {}
                }
            }
        }
        if rewrites.is_empty() {
            return false;
        }
        let zero_f = if need_zero { Some(self.f32(0)) } else { None };
        let fabs_info = if need_fabs {
            let fty = self.ty(TypeDef::Func(f32t, vec![i32t, f32t]));
            let V::Func(fid) = self.function("dx.op.unary.f32", fty, Some(Attr::ReadNone), false)
            else {
                unreachable!();
            };
            let op6 = self.int_const(i32t, 6);
            Some((fid, op6))
        } else {
            None
        };
        for (id, rw) in rewrites {
            match rw {
                Rewrite::Cmp(p, x, y) => {
                    let rhs = if p == pred::OEQ || p == pred::UNE {
                        zero_f.unwrap()
                    } else {
                        y
                    };
                    self.insts[id as usize].op = Op::Cmp(p, x, rhs);
                }
                Rewrite::FAbs(x) => {
                    let (fid, op6) = fabs_info.unwrap();
                    self.insts[id as usize].op = Op::Call(fid, vec![op6, x]);
                }
            }
        }
        true
    }

    /// Retypes connected components of `Phi` and `Select` carriers between
    /// bit-compatible scalar types (`i32 <-> f32`, `i16 <-> half`) so bitcasts
    /// on incoming and outgoing edges cancel across arbitrary chains.
    fn retype_bitcast_carriers_all(&mut self) -> bool {
        let mut changed = false;
        let find_ty = |m: &Self, needle: &TypeDef| -> Option<Ty> {
            m.types
                .iter()
                .position(|t| t == needle)
                .map(|i| Ty(i as u32))
        };
        if let (Some(i32t), Some(f32t)) = (find_ty(self, &TypeDef::Int(32)), find_ty(self, &TypeDef::Float)) {
            changed |= self.retype_bitcast_carriers(i32t, f32t);
            changed |= self.retype_bitcast_carriers(f32t, i32t);
        }
        if let (Some(i16t), Some(f16t)) = (find_ty(self, &TypeDef::Int(16)), find_ty(self, &TypeDef::Half)) {
            changed |= self.retype_bitcast_carriers(i16t, f16t);
            changed |= self.retype_bitcast_carriers(f16t, i16t);
        }
        changed
    }

    fn retype_bitcast_carriers(&mut self, from_ty: Ty, to_ty: Ty) -> bool {
        let mut candidates: HashSet<u32> = HashSet::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if self.insts[p as usize].ty == from_ty
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    candidates.insert(p);
                }
            }
            for &id in &blk.body {
                if self.insts[id as usize].ty == from_ty
                    && matches!(self.insts[id as usize].op, Op::Select(_, _, _))
                {
                    candidates.insert(id);
                }
            }
        }
        if candidates.is_empty() {
            return false;
        }

        let mut other_users: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut carrier_consumers: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut bad_term: HashSet<u32> = HashSet::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                let is_cand = candidates.contains(&p);
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(src) = v
                            && candidates.contains(&src)
                        {
                            if is_cand {
                                carrier_consumers.entry(src).or_default().push(p);
                            } else {
                                other_users.entry(src).or_default().push(p);
                            }
                        }
                    }
                }
            }
            for &id in &blk.body {
                let is_cand = candidates.contains(&id);
                match self.insts[id as usize].op {
                    Op::Select(c, t, f) if is_cand => {
                        if let V::Inst(src) = c
                            && candidates.contains(&src)
                        {
                            other_users.entry(src).or_default().push(id);
                        }
                        for v in [t, f] {
                            if let V::Inst(src) = v
                                && candidates.contains(&src)
                            {
                                carrier_consumers.entry(src).or_default().push(id);
                            }
                        }
                    }
                    _ => {
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(src) = v
                                && candidates.contains(&src)
                            {
                                other_users.entry(src).or_default().push(id);
                            }
                        });
                    }
                }
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term
                && candidates.contains(&src)
            {
                bad_term.insert(src);
            }
        }

        let from_def = self.types[from_ty.0 as usize].clone();
        let to_def = self.types[to_ty.0 as usize].clone();
        let is_bitcast_in = |m: &Self, v: V| -> Option<V> {
            let V::Inst(src) = v else { return None };
            match m.insts[src as usize].op {
                Op::Cast(Cast::Bitcast, val) if m.type_of(val) == to_ty => Some(val),
                _ => None,
            }
        };
        let is_bitcast_out = |m: &Self, uid: u32, cid: u32| -> bool {
            matches!(
                m.insts[uid as usize].op,
                Op::Cast(Cast::Bitcast, V::Inst(src)) if src == cid && m.insts[uid as usize].ty == to_ty
            )
        };
        let const_convertible = |m: &Self, c: u32| -> bool {
            match (&from_def, &to_def, &m.consts[c as usize].1) {
                (_, _, Const::Undef) => true,
                (TypeDef::Int(32), TypeDef::Float, Const::Int(bits)) => {
                    let b32 = *bits as u32;
                    !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
                }
                (TypeDef::Float, TypeDef::Int(32), Const::Float(_)) => true,
                (TypeDef::Int(16), TypeDef::Half, Const::Int(bits)) => {
                    let b16 = *bits as u16;
                    !((b16 & 0x7e00) == 0x7c00 && (b16 & 0x01ff) != 0)
                }
                (TypeDef::Half, TypeDef::Int(16), Const::Half(_)) => true,
                _ => false,
            }
        };

        candidates.retain(|&p| {
            !bad_term.contains(&p)
                && other_users
                    .get(&p)
                    .is_none_or(|us| us.iter().all(|&u| is_bitcast_out(self, u, p)))
        });

        let prune = |candidates: &mut HashSet<u32>| loop {
            let before = candidates.len();
            let snap = candidates.clone();
            candidates.retain(|&p| {
                let consumers_ok = carrier_consumers
                    .get(&p)
                    .is_none_or(|qs| qs.iter().all(|q| snap.contains(q)));
                if !consumers_ok {
                    return false;
                }
                let input_ok = |v: V| match v {
                    V::Inst(src) => snap.contains(&src) || is_bitcast_in(self, v).is_some(),
                    V::Const(c) => const_convertible(self, c),
                    _ => false,
                };
                match &self.insts[p as usize].op {
                    Op::Phi(inc) => inc.iter().all(|&(v, _)| input_ok(v)),
                    Op::Select(_, t, f) => input_ok(*t) && input_ok(*f),
                    _ => false,
                }
            });
            if candidates.len() == before {
                break;
            }
        };
        prune(&mut candidates);

        let mut reaches_bitcast: HashSet<u32> = candidates
            .iter()
            .copied()
            .filter(|p| !other_users.get(p).is_none_or(Vec::is_empty))
            .collect();
        loop {
            let before = reaches_bitcast.len();
            for &p in &candidates {
                if !reaches_bitcast.contains(&p)
                    && carrier_consumers
                        .get(&p)
                        .is_some_and(|qs| qs.iter().any(|q| reaches_bitcast.contains(q)))
                {
                    reaches_bitcast.insert(p);
                }
            }
            if reaches_bitcast.len() == before {
                break;
            }
        }
        candidates.retain(|p| reaches_bitcast.contains(p));
        prune(&mut candidates);
        if candidates.is_empty() {
            return false;
        }

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for &p in &candidates {
            if let Some(users) = other_users.get(&p) {
                for &u in users {
                    repl[u as usize] = Some(V::Inst(p));
                }
            }
        }

        let mut cand_list: Vec<u32> = candidates.iter().copied().collect();
        cand_list.sort_unstable();
        let mut updates: Vec<(u32, Op)> = Vec::with_capacity(cand_list.len());
        for p in cand_list {
            let op = self.insts[p as usize].op.clone();
            let map_val = |m: &mut Self, v: V| -> V {
                match v {
                    V::Inst(src) if candidates.contains(&src) => V::Inst(src),
                    V::Inst(src) => match m.insts[src as usize].op {
                        Op::Cast(Cast::Bitcast, val) => resolve(&repl, val),
                        _ => unreachable!(),
                    },
                    V::Const(c) => match (&from_def, &to_def, m.consts[c as usize].1.clone()) {
                        (_, _, Const::Undef) => m.undef(to_ty),
                        (TypeDef::Int(32), TypeDef::Float, Const::Int(bits)) => m.f32(bits as u32),
                        (TypeDef::Float, TypeDef::Int(32), Const::Float(bits)) => {
                            m.int_const(to_ty, i64::from(bits as i32))
                        }
                        (TypeDef::Int(16), TypeDef::Half, Const::Int(bits)) => m.f16(bits as u16),
                        (TypeDef::Half, TypeDef::Int(16), Const::Half(bits)) => m.i16(bits),
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                }
            };
            let new_op = match op {
                Op::Phi(inc) => Op::Phi(
                    inc.into_iter()
                        .map(|(v, pred_blk)| (map_val(self, v), pred_blk))
                        .collect(),
                ),
                Op::Select(c, t, f) => {
                    let t2 = map_val(self, t);
                    let f2 = map_val(self, f);
                    Op::Select(resolve(&repl, c), t2, f2)
                }
                _ => continue,
            };
            updates.push((p, new_op));
        }
        for (p, new_op) in updates {
            self.insts[p as usize].ty = to_ty;
            self.insts[p as usize].op = new_op;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Retypes `dx.op.rawBufferLoad.f32` calls to `dx.op.rawBufferLoad.i32`
    /// when extracted data lanes (`0..=3`) are integer-bitcast: strictly all
    /// lanes when `cost_based == false`, or whenever eliminated `float->i32`
    /// bitcasts strictly exceed inserted `i32->float` bitcasts on float lanes
    /// when `cost_based == true`.
    fn retype_raw_buffer_loads(&mut self, cost_based: bool) -> bool {
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let mut raw_loads: HashSet<u32> = HashSet::new();
        let mut sample_f: Option<u32> = None;
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, _) = self.insts[id as usize].op
                    && self.funcs[f as usize].name == "dx.op.rawBufferLoad.f32"
                {
                    raw_loads.insert(id);
                    if sample_f.is_none() {
                        sample_f = Some(f);
                    }
                }
            }
        }
        let Some(sample_f) = sample_f else {
            return false;
        };

        let mut load_users: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut extracts: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut ext_users: HashMap<u32, Vec<u32>> = HashMap::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Extract(V::Inst(src), lane) = self.insts[id as usize].op
                    && raw_loads.contains(&src)
                {
                    extracts.insert(id, (src, lane));
                }
            }
        }
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        if raw_loads.contains(&src) {
                            load_users.entry(src).or_default().push(id);
                        }
                        if extracts.contains_key(&src) {
                            ext_users.entry(src).or_default().push(id);
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term {
                if raw_loads.contains(&src) {
                    load_users.entry(src).or_default().push(u32::MAX);
                }
                if extracts.contains_key(&src) {
                    ext_users.entry(src).or_default().push(u32::MAX);
                }
            }
        }

        let mut chosen: Vec<(u32, Vec<u32>, Vec<(u32, u32)>, Vec<u32>)> = Vec::new();
        let mut load_list: Vec<u32> = raw_loads.into_iter().collect();
        load_list.sort_unstable();
        for lid in load_list {
            let Some(lusers) = load_users.get(&lid) else {
                continue;
            };
            if lusers.is_empty() || !lusers.iter().all(|u| extracts.contains_key(u)) {
                continue;
            }
            let mut data_exts = Vec::new();
            let mut bcs = Vec::new();
            let mut float_exts = Vec::new();
            let mut ok = true;
            for &eid in lusers {
                let (_, lane) = extracts[&eid];
                if lane >= 4 {
                    continue;
                }
                data_exts.push(eid);
                let mut has_non_bc = false;
                if let Some(eus) = ext_users.get(&eid) {
                    for &uid in eus {
                        if uid != u32::MAX
                            && matches!(
                                self.insts[uid as usize].op,
                                Op::Cast(Cast::Bitcast, V::Inst(s))
                                    if s == eid && self.insts[uid as usize].ty == i32t
                            )
                        {
                            bcs.push((uid, eid));
                        } else {
                            has_non_bc = true;
                        }
                    }
                }
                if has_non_bc {
                    if cost_based {
                        float_exts.push(eid);
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && bcs.len() > float_exts.len() {
                chosen.push((lid, data_exts, bcs, float_exts));
            }
        }
        if chosen.is_empty() {
            return false;
        }

        let TypeDef::Func(_, params) = self.types[self.funcs[sample_f as usize].ty.0 as usize].clone() else {
            return false;
        };
        let res_ret_i32 = self.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let fty = self.ty(TypeDef::Func(res_ret_i32, params));
        let V::Func(f_i32) = self.function("dx.op.rawBufferLoad.i32", fty, Some(Attr::ReadOnly), false) else {
            unreachable!();
        };

        let orig_inst_len = self.insts.len();
        let mut repl: Vec<Option<V>> = vec![None; orig_inst_len];
        let mut float_cast_map: FxHashMap<u32, V> = FxHashMap::default();
        let mut insert_after: FxHashMap<u32, Vec<u32>> = FxHashMap::default();

        for (lid, data_exts, bcs, float_exts) in chosen {
            self.insts[lid as usize].ty = res_ret_i32;
            if let Op::Call(ref mut f, _) = self.insts[lid as usize].op {
                *f = f_i32;
            }
            for eid in data_exts {
                self.insts[eid as usize].ty = i32t;
            }
            for (bc_id, eid) in bcs {
                repl[bc_id as usize] = Some(V::Inst(eid));
            }
            for eid in float_exts {
                let bc_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    op: Op::Cast(Cast::Bitcast, V::Inst(eid)),
                    ty: f32t,
                });
                float_cast_map.insert(eid, V::Inst(bc_id));
                insert_after.entry(eid).or_default().push(bc_id);
            }
        }
        let map_val = |v: V| -> V {
            if let V::Inst(src) = v {
                if repl[src as usize].is_some() {
                    return resolve(&repl, v);
                }
                if let Some(&bc) = float_cast_map.get(&src) {
                    return bc;
                }
            }
            v
        };
        for blk in &mut self.blocks {
            let mut new_body = Vec::with_capacity(blk.body.len() + insert_after.len());
            for &id in &blk.body {
                if (id as usize) >= orig_inst_len || repl[id as usize].is_none() {
                    new_body.push(id);
                }
                if let Some(after) = insert_after.get(&id) {
                    new_body.extend_from_slice(after);
                }
            }
            blk.body = new_body;
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(map_val(c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if (i as usize) >= orig_inst_len {
                    continue;
                }
                map_operands(&mut insts[i as usize].op, |v| map_val(v));
            }
        }
        true
    }

    /// Fuses single-use `(x >> off) & ((1 << w) - 1)` (`1 <= off < 32`,
    /// `1 <= w < 32`, `off + w < 32`) into a single native DXIL `Ubfe`
    /// (`dx.op.tertiary.i32(52, w, off, x)`).
    fn fold_lshr_and_to_ubfe(&mut self, cs_hot: bool) -> bool {
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        uses[src as usize] = uses[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term {
                uses[src as usize] = uses[src as usize].saturating_add(1);
            }
        }
        let mut matches: Vec<(u32, u32, V, V)> = Vec::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                if self.insts[id as usize].ty != i32t {
                    continue;
                }
                let Op::Bin(Bin::And, a, b) = self.insts[id as usize].op else {
                    continue;
                };
                let (sh_v, m_val) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((32, k))) => (a, k as u32),
                    (Some((32, k)), None) => (b, k as u32),
                    _ => continue,
                };
                if m_val == 0 || m_val == u32::MAX || (m_val & (m_val.wrapping_add(1))) != 0 {
                    continue;
                }
                let w = m_val.count_ones();
                let V::Inst(sh_id) = sh_v else { continue };
                if uses[sh_id as usize] != 1 {
                    continue;
                }
                let Op::Bin(Bin::LShr, x, off_v) = self.insts[sh_id as usize].op else {
                    continue;
                };
                if let Some((32, off_k)) = self.int_k(off_v) {
                    let off = off_k as u32;
                    if off == 0 || off >= 32 || off + w >= 32 {
                        continue;
                    }
                    matches.push((id, w, off_v, x));
                } else if cs_hot && self.max_u32_bound_with(off_v, 4, true).saturating_add(w) <= 32
                {
                    matches.push((id, w, off_v, x));
                }
            }
        }
        if matches.is_empty() {
            return false;
        }
        let fty = self.ty(TypeDef::Func(i32t, vec![i32t, i32t, i32t, i32t]));
        let V::Func(f_tert) = self.function("dx.op.tertiary.i32", fty, Some(Attr::ReadNone), false) else {
            unreachable!();
        };
        let k52 = self.i32(52);
        for (id, w, off_v, x) in matches {
            let kw = self.i32(w);
            self.insts[id as usize].op = Op::Call(f_tert, vec![k52, kw, off_v, x]);
        }
        true
    }

    /// Merges single-use nested selects sharing the same `(outer_cond, inner_cond)`
    /// pair into a single select on `and(c1, c2)` / `or(c1, c2)` whenever the
    /// combined boolean already dominates or is shared by >= 2 selects in the block.
    fn merge_nested_selects(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let Some(i1t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(1))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        uses[src as usize] = uses[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term {
                uses[src as usize] = uses[src as usize].saturating_add(1);
            }
        }

        let norm_pair = |a: V, b: V| if a <= b { (a, b) } else { (b, a) };
        let tree = self.dominator_tree();
        let mut changed = false;

        enum Walk {
            Enter(usize),
            Leave(usize),
        }
        let mut known_bool: HashMap<(bool, V, V), V> = HashMap::new();
        let mut undo: Vec<(bool, V, V)> = Vec::new();
        let mut stack = vec![Walk::Enter(0)];

        while let Some(step) = stack.pop() {
            match step {
                Walk::Leave(mark) => {
                    for key in undo.drain(mark..) {
                        known_bool.remove(&key);
                    }
                }
                Walk::Enter(b) => {
                    let mark = undo.len();
                    // Collect candidates in block `b`: (pos, id, is_and, (c1, c2), new_t, new_f, existing)
                    let mut cands: Vec<(usize, u32, bool, (V, V), V, V, Option<V>)> = Vec::new();
                    let mut group_counts: HashMap<(bool, V, V), usize> = HashMap::new();

                    for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                        match self.insts[id as usize].op {
                            Op::Bin(Bin::And, a, b2) if self.insts[id as usize].ty == i1t => {
                                let (x, y) = norm_pair(a, b2);
                                if let std::collections::hash_map::Entry::Vacant(e) =
                                    known_bool.entry((true, x, y))
                                {
                                    e.insert(V::Inst(id));
                                    undo.push((true, x, y));
                                }
                            }
                            Op::Bin(Bin::Or, a, b2) if self.insts[id as usize].ty == i1t => {
                                let (x, y) = norm_pair(a, b2);
                                if let std::collections::hash_map::Entry::Vacant(e) =
                                    known_bool.entry((false, x, y))
                                {
                                    e.insert(V::Inst(id));
                                    undo.push((false, x, y));
                                }
                            }
                            Op::Select(c1, tv, fv) => {
                                if let V::Inst(ti) = tv
                                    && uses[ti as usize] == 1
                                    && let Op::Select(c2, t2, f2) = self.insts[ti as usize].op
                                    && f2 == fv
                                    && c1 != c2
                                {
                                    let pair = norm_pair(c1, c2);
                                    let existing = known_bool.get(&(true, pair.0, pair.1)).copied();
                                    if existing.is_none() {
                                        *group_counts.entry((true, pair.0, pair.1)).or_insert(0) += 1;
                                    }
                                    cands.push((pos, id, true, pair, t2, fv, existing));
                                } else if let V::Inst(fi) = fv
                                    && uses[fi as usize] == 1
                                    && let Op::Select(c2, t2, f2) = self.insts[fi as usize].op
                                    && t2 == tv
                                    && c1 != c2
                                {
                                    let pair = norm_pair(c1, c2);
                                    let existing = known_bool.get(&(false, pair.0, pair.1)).copied();
                                    if existing.is_none() {
                                        *group_counts.entry((false, pair.0, pair.1)).or_insert(0) += 1;
                                    }
                                    cands.push((pos, id, false, pair, tv, f2, existing));
                                }
                            }
                            _ => {}
                        }
                    }

                    // Rewrite candidates whose combined bool already dominates or is shared >= 2x.
                    let mut inserts: Vec<(usize, u32)> = Vec::new();
                    let mut created: HashMap<(bool, V, V), V> = HashMap::new();
                    for (pos, id, is_and, pair, nt, nf, existing) in cands {
                        let key = (is_and, pair.0, pair.1);
                        let comb = if let Some(v) = existing {
                            v
                        } else if let Some(&v) = created.get(&key) {
                            v
                        } else if group_counts.get(&key).copied().unwrap_or(0) >= 2 {
                            let new_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i1t,
                                op: Op::Bin(
                                    if is_and { Bin::And } else { Bin::Or },
                                    pair.0,
                                    pair.1,
                                ),
                            });
                            let v = V::Inst(new_id);
                            created.insert(key, v);
                            if let std::collections::hash_map::Entry::Vacant(e) =
                                known_bool.entry(key)
                            {
                                e.insert(v);
                                undo.push(key);
                            }
                            inserts.push((pos, new_id));
                            v
                        } else {
                            continue;
                        };
                        self.insts[id as usize].op = Op::Select(comb, nt, nf);
                        changed = true;
                    }
                    if !inserts.is_empty() {
                        // Insert in reverse position order so indices stay valid.
                        inserts.sort_by_key(|&(pos, _)| std::cmp::Reverse(pos));
                        for (pos, new_id) in inserts {
                            self.blocks[b].body.insert(pos, new_id);
                        }
                    }

                    stack.push(Walk::Leave(mark));
                    for &child in tree.children[b].iter().rev() {
                        stack.push(Walk::Enter(child));
                    }
                }
            }
        }
        changed
    }

    /// Fuses exact single-use arithmetic, min/max, and bitfield idioms into
    /// native DXIL ops:
    /// - `(x & mask) >> off`, `(x << s1) >>s s2`, `(x << s1) >>u s2` -> `Ubfe`/`Ibfe`
    /// - `(r & !mask) | ((v << o) & mask)` (and variants) -> `Bfi`
    /// - `select(icmp pred a, b, a/b, b/a)` -> `IMax`/`IMin`/`UMax`/`UMin`
    /// - `fmul + fadd` / `fmul ± const` -> `FMad` (`f32` and `half`)
    /// - `mul + add` (`i32`) -> `IMad`
    fn fuse_dxil_ops(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let i32t = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32));
        let f32t = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32));
        let f16t = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Half)
            .map(|i| Ty(i as u32));

        let mut uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        uses[src as usize] = uses[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), _, _)) = blk.term {
                uses[src as usize] = uses[src as usize].saturating_add(1);
            }
        }

        enum Fusion {
            BinI32(u32, u32, V, V),            // (id, opcode 37..=40, a, b)
            TertI32(u32, u32, V, V, V),        // (id, opcode 48, a, b, c)
            BfeI32(u32, u32, u32, u32, V),     // (id, opcode 51/52, w, o, x)
            QuatI32(u32, u32, u32, u32, V, V), // (id, opcode 53, w, o, v, r)
            FMadF32(u32, V, V, V),             // (id, a, b, c)
            FMadF32Const(u32, V, V, u32, u8),  // (id, v1, v2, negated_bits, slot: 0=a, 1=b, 2=c)
            FMadF16(u32, V, V, V),             // (id, a, b, c)
        }

        let mut fusions: Vec<Fusion> = Vec::new();
        let mut consumed = vec![false; self.insts.len()];
        let mut rewritten = vec![false; self.insts.len()];
        let allow_fmad = !self.preserve_fp_contraction
            && !self
                .funcs
                .iter()
                .any(|f| f.name.starts_with("dx.op.storeVertexOutput."));

        let extract_and_mask = |m: &Self, v: V| -> Option<(u32, V, u32)> {
            let V::Inst(aid) = v else { return None };
            let Op::Bin(Bin::And, x, y) = m.insts[aid as usize].op else {
                return None;
            };
            match (m.int_k(x), m.int_k(y)) {
                (Some((32, k)), None) => Some((aid, y, k as u32)),
                (None, Some((32, k))) => Some((aid, x, k as u32)),
                _ => None,
            }
        };

        for blk in &self.blocks {
            for &id in &blk.body {
                if consumed[id as usize] || rewritten[id as usize] {
                    continue;
                }
                let ty = self.insts[id as usize].ty;
                match self.insts[id as usize].op {
                    // Integer Min/Max: select(icmp pred a, b, a/b, b/a)
                    Op::Select(V::Inst(ci), tv, fv)
                        if i32t == Some(ty) && uses[ci as usize] == 1 && !rewritten[ci as usize] =>
                    {
                        if let Op::Cmp(p, ca, cb) = self.insts[ci as usize].op {
                            let swapped = if ca == tv && cb == fv {
                                Some(false)
                            } else if ca == fv && cb == tv {
                                Some(true)
                            } else {
                                None
                            };
                            if let Some(sw) = swapped {
                                let code = match p {
                                    pred::SLT | pred::SLE => Some(if !sw { 38 } else { 37 }),
                                    pred::SGT | pred::SGE => Some(if !sw { 37 } else { 38 }),
                                    pred::IULT | pred::IULE => Some(if !sw { 40 } else { 39 }),
                                    pred::IUGT | pred::IUGE => Some(if !sw { 39 } else { 40 }),
                                    _ => None,
                                };
                                if let Some(code) = code {
                                    consumed[ci as usize] = true;
                                    rewritten[id as usize] = true;
                                    fusions.push(Fusion::BinI32(id, code, ca, cb));
                                }
                            }
                        }
                    }
                    // (x & mask) >> off -> Ubfe, (x << s1) >>u s2 -> Ubfe
                    Op::Bin(Bin::LShr, lhs, rhs) if i32t == Some(ty) => {
                        if let Some((32, off_k)) = self.int_k(rhs) {
                            let off = off_k as u32;
                            if off > 0 && off < 32 {
                                if let V::Inst(li) = lhs
                                    && uses[li as usize] == 1
                                    && !rewritten[li as usize]
                                {
                                    if let Some((_, x, mask)) = extract_and_mask(self, lhs) {
                                        if (mask & ((1u32 << off) - 1)) == 0 {
                                            let shifted = mask >> off;
                                            if shifted != 0
                                                && shifted != u32::MAX
                                                && (shifted & shifted.wrapping_add(1)) == 0
                                            {
                                                let w = shifted.count_ones();
                                                if off + w < 32 {
                                                    consumed[li as usize] = true;
                                                    rewritten[id as usize] = true;
                                                    fusions.push(Fusion::BfeI32(id, 52, w, off, x));
                                                }
                                            }
                                        }
                                    } else if let Op::Bin(Bin::Shl, x, s1v) =
                                        self.insts[li as usize].op
                                        && let Some((32, s1k)) = self.int_k(s1v)
                                    {
                                        let s1 = s1k as u32;
                                        if s1 > 0 && s1 <= off {
                                            let w = 32 - off;
                                            let o = off - s1;
                                            if w > 0 && w < 32 && o + w < 32 {
                                                consumed[li as usize] = true;
                                                rewritten[id as usize] = true;
                                                fusions.push(Fusion::BfeI32(id, 52, w, o, x));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // (x << s1) >>s s2 -> Ibfe(32 - s2, s2 - s1, x)
                    Op::Bin(Bin::AShr, V::Inst(li), rhs)
                        if i32t == Some(ty) && uses[li as usize] == 1 && !rewritten[li as usize] =>
                    {
                        if let Some((32, s2k)) = self.int_k(rhs)
                            && let Op::Bin(Bin::Shl, x, s1v) = self.insts[li as usize].op
                            && let Some((32, s1k)) = self.int_k(s1v)
                        {
                            let (s1, s2) = (s1k as u32, s2k as u32);
                            if s1 > 0 && s2 < 32 && s1 <= s2 {
                                let w = 32 - s2;
                                let o = s2 - s1;
                                if w > 0 && w < 32 && o + w < 32 {
                                    consumed[li as usize] = true;
                                    rewritten[id as usize] = true;
                                    fusions.push(Fusion::BfeI32(id, 51, w, o, x));
                                }
                            }
                        }
                    }
                    // Bfi: or(and(r, !mask), v_part)
                    Op::Bin(Bin::Or, a, b) if i32t == Some(ty) => {
                        let mut matched_bfi = None;
                        for (r_cand, v_cand) in [(a, b), (b, a)] {
                            let Some((rid, r, keep_mask)) = extract_and_mask(self, r_cand) else {
                                continue;
                            };
                            if rewritten[rid as usize] {
                                continue;
                            }
                            let ins_mask = !keep_mask;
                            if ins_mask == 0 || ins_mask == u32::MAX {
                                continue;
                            }
                            let o = ins_mask.trailing_zeros();
                            let shifted = ins_mask >> o;
                            if (shifted & shifted.wrapping_add(1)) != 0 {
                                continue;
                            }
                            let w = shifted.count_ones();
                            if w == 0 || w >= 32 || o + w > 32 {
                                continue;
                            }
                            let V::Inst(vid) = v_cand else { continue };
                            if rewritten[vid as usize] {
                                continue;
                            }
                            let r_1use = uses[rid as usize] == 1;
                            let v_1use = uses[vid as usize] == 1;
                            match self.insts[vid as usize].op {
                                // (r & !mask) | (v << o) when o + w == 32
                                Op::Bin(Bin::Shl, v, shv)
                                    if o > 0
                                        && o + w == 32
                                        && self.int_k(shv) == Some((32, u64::from(o)))
                                        && (r_1use || v_1use) =>
                                {
                                    matched_bfi = Some((rid, vid, w, o, v, r));
                                    break;
                                }
                                // (r & !mask) | ((v & low_mask) << o)
                                Op::Bin(Bin::Shl, inner_v, shv)
                                    if o > 0
                                        && self.int_k(shv) == Some((32, u64::from(o))) =>
                                {
                                    if let Some((iid, v, lm)) = extract_and_mask(self, inner_v)
                                        && lm == shifted
                                        && !rewritten[iid as usize]
                                        && (r_1use || v_1use || uses[iid as usize] == 1)
                                    {
                                        matched_bfi = Some((rid, vid, w, o, v, r));
                                        break;
                                    }
                                }
                                // (r & !mask) | ((v << o) & ins_mask) or (r & !mask) | (v & ins_mask)
                                Op::Bin(Bin::And, _, _) => {
                                    if let Some((_, inner_v, vm)) = extract_and_mask(self, v_cand)
                                        && vm == ins_mask
                                    {
                                        if o == 0 && (r_1use || v_1use) {
                                            matched_bfi = Some((rid, vid, w, 0, inner_v, r));
                                            break;
                                        } else if o > 0
                                            && let V::Inst(sid) = inner_v
                                            && !rewritten[sid as usize]
                                            && let Op::Bin(Bin::Shl, v, shv) =
                                                self.insts[sid as usize].op
                                            && self.int_k(shv) == Some((32, u64::from(o)))
                                            && (r_1use || v_1use || uses[sid as usize] == 1)
                                        {
                                            matched_bfi = Some((rid, vid, w, o, v, r));
                                            break;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        if let Some((rid, vid, w, o, v, r)) = matched_bfi {
                            consumed[rid as usize] = true;
                            consumed[vid as usize] = true;
                            rewritten[id as usize] = true;
                            fusions.push(Fusion::QuatI32(id, 53, w, o, v, r));
                        }
                    }
                    // FMad (f32 / half) and IMad (i32) from single-use mul + add
                    Op::Bin(Bin::Add, a, b) => {
                        let try_mul = |m: &Self, cand: V| -> Option<(u32, V, V)> {
                            let V::Inst(mi) = cand else { return None };
                            if uses[mi as usize] != 1 || rewritten[mi as usize] {
                                return None;
                            }
                            if let Op::Bin(Bin::Mul, x, y) = m.insts[mi as usize].op {
                                Some((mi, x, y))
                            } else {
                                None
                            }
                        };
                        let pair = try_mul(self, a)
                            .map(|(mi, x, y)| (mi, x, y, b))
                            .or_else(|| try_mul(self, b).map(|(mi, x, y)| (mi, x, y, a)));
                        if let Some((mi, x, y, c)) = pair {
                            if allow_fmad && f32t == Some(ty) {
                                consumed[mi as usize] = true;
                                rewritten[id as usize] = true;
                                fusions.push(Fusion::FMadF32(id, x, y, c));
                            } else if allow_fmad && f16t == Some(ty) {
                                consumed[mi as usize] = true;
                                rewritten[id as usize] = true;
                                fusions.push(Fusion::FMadF16(id, x, y, c));
                            } else if i32t == Some(ty) {
                                consumed[mi as usize] = true;
                                rewritten[id as usize] = true;
                                fusions.push(Fusion::TertI32(id, 48, x, y, c));
                            }
                        }
                    }
                    // FMad (f32) from single-use fmul ± constant
                    Op::Bin(Bin::Sub, a, b) if allow_fmad && f32t == Some(ty) => {
                        if let V::Inst(mi) = a
                            && uses[mi as usize] == 1
                            && !rewritten[mi as usize]
                            && let Op::Bin(Bin::Mul, x, y) = self.insts[mi as usize].op
                            && let Some(kb) = self.float_bits_k(b)
                            && !f32::from_bits(kb).is_nan()
                        {
                            consumed[mi as usize] = true;
                            rewritten[id as usize] = true;
                            fusions.push(Fusion::FMadF32Const(id, x, y, kb ^ 0x8000_0000, 2));
                        } else if let V::Inst(mi) = b
                            && uses[mi as usize] == 1
                            && !rewritten[mi as usize]
                            && let Op::Bin(Bin::Mul, x, y) = self.insts[mi as usize].op
                        {
                            if let Some(kx) = self.float_bits_k(x)
                                && !f32::from_bits(kx).is_nan()
                            {
                                consumed[mi as usize] = true;
                                rewritten[id as usize] = true;
                                fusions.push(Fusion::FMadF32Const(id, y, a, kx ^ 0x8000_0000, 0));
                            } else if let Some(ky) = self.float_bits_k(y)
                                && !f32::from_bits(ky).is_nan()
                            {
                                consumed[mi as usize] = true;
                                rewritten[id as usize] = true;
                                fusions.push(Fusion::FMadF32Const(id, x, a, ky ^ 0x8000_0000, 1));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if fusions.is_empty() {
            return false;
        }

        let mut f_bin_i32 = None;
        let mut f_tert_i32 = None;
        let mut f_quat_i32 = None;
        let mut f_tert_f32 = None;
        let mut f_tert_f16 = None;

        for f in fusions {
            match f {
                Fusion::BinI32(id, code, a, b) => {
                    let func = *f_bin_i32.get_or_insert_with(|| {
                        let t = i32t.unwrap();
                        let fty = self.ty(TypeDef::Func(t, vec![t, t, t]));
                        let V::Func(fh) =
                            self.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false)
                        else {
                            unreachable!();
                        };
                        fh
                    });
                    let kc = self.i32(code);
                    self.insts[id as usize].op = Op::Call(func, vec![kc, a, b]);
                }
                Fusion::TertI32(id, code, a, b, c) => {
                    let func = *f_tert_i32.get_or_insert_with(|| {
                        let t = i32t.unwrap();
                        let fty = self.ty(TypeDef::Func(t, vec![t, t, t, t]));
                        let V::Func(fh) =
                            self.function("dx.op.tertiary.i32", fty, Some(Attr::ReadNone), false)
                        else {
                            unreachable!();
                        };
                        fh
                    });
                    let kc = self.i32(code);
                    self.insts[id as usize].op = Op::Call(func, vec![kc, a, b, c]);
                }
                Fusion::BfeI32(id, code, w, o, x) => {
                    let func = *f_tert_i32.get_or_insert_with(|| {
                        let t = i32t.unwrap();
                        let fty = self.ty(TypeDef::Func(t, vec![t, t, t, t]));
                        let V::Func(fh) =
                            self.function("dx.op.tertiary.i32", fty, Some(Attr::ReadNone), false)
                        else {
                            unreachable!();
                        };
                        fh
                    });
                    let kc = self.i32(code);
                    let kw = self.i32(w);
                    let ko = self.i32(o);
                    self.insts[id as usize].op = Op::Call(func, vec![kc, kw, ko, x]);
                }
                Fusion::QuatI32(id, code, w, o, v, r) => {
                    let func = *f_quat_i32.get_or_insert_with(|| {
                        let t = i32t.unwrap();
                        let fty = self.ty(TypeDef::Func(t, vec![t, t, t, t, t]));
                        let V::Func(fh) =
                            self.function("dx.op.quaternary.i32", fty, Some(Attr::ReadNone), false)
                        else {
                            unreachable!();
                        };
                        fh
                    });
                    let kc = self.i32(code);
                    let kw = self.i32(w);
                    let ko = self.i32(o);
                    self.insts[id as usize].op = Op::Call(func, vec![kc, kw, ko, v, r]);
                }
                Fusion::FMadF32(id, a, b, c) => {
                    let func = *f_tert_f32.get_or_insert_with(|| {
                        let it = self.ty(TypeDef::Int(32));
                        let ft = f32t.unwrap();
                        let fty = self.ty(TypeDef::Func(ft, vec![it, ft, ft, ft]));
                        let V::Func(fh) =
                            self.function("dx.op.tertiary.f32", fty, Some(Attr::ReadNone), false)
                        else {
                            unreachable!();
                        };
                        fh
                    });
                    let kc = self.i32(46);
                    self.insts[id as usize].op = Op::Call(func, vec![kc, a, b, c]);
                }
                Fusion::FMadF32Const(id, v1, v2, bits, slot) => {
                    let func = *f_tert_f32.get_or_insert_with(|| {
                        let it = self.ty(TypeDef::Int(32));
                        let ft = f32t.unwrap();
                        let fty = self.ty(TypeDef::Func(ft, vec![it, ft, ft, ft]));
                        let V::Func(fh) =
                            self.function("dx.op.tertiary.f32", fty, Some(Attr::ReadNone), false)
                        else {
                            unreachable!();
                        };
                        fh
                    });
                    let kc = self.i32(46);
                    let kv = self.f32(bits);
                    let args = match slot {
                        0 => vec![kc, kv, v1, v2],
                        1 => vec![kc, v1, kv, v2],
                        _ => vec![kc, v1, v2, kv],
                    };
                    self.insts[id as usize].op = Op::Call(func, args);
                }
                Fusion::FMadF16(id, a, b, c) => {
                    let func = *f_tert_f16.get_or_insert_with(|| {
                        let it = self.ty(TypeDef::Int(32));
                        let ht = f16t.unwrap();
                        let fty = self.ty(TypeDef::Func(ht, vec![it, ht, ht, ht]));
                        let V::Func(fh) =
                            self.function("dx.op.tertiary.f16", fty, Some(Attr::ReadNone), false)
                        else {
                            unreachable!();
                        };
                        fh
                    });
                    let kc = self.i32(46);
                    self.insts[id as usize].op = Op::Call(func, vec![kc, a, b, c]);
                }
            }
        }
        true
    }

    fn thread_phi_trampolines(&mut self) -> bool {
        let n = self.blocks.len();
        let mut reached = self.reached();
        let mut any_changed = false;
        // Thread single-predecessor empty trampolines `p -> e -> t` into
        //    PHI-bearing target blocks `t` when all five safety preconditions hold:
        //    (1) `e` is a live, empty, phi-free `Br(t)` (`e != 0`, `t != 0`, `t != e`,
        //        `!t.phis.is_empty()`) with unique live predecessor `p != e` ending in `CondBr`.
        //    (2) `p` is not already a predecessor of `t` (other arm != `t` and no PHI in `t`
        //        already references `p`).
        //    (3) `t` does not dominate `p` (prevents back-edge / shared-latch creation).
        //    (4) `p -> e -> t` does not exit any natural loop `h` that does not dominate `t`
        //        (preserves dedicated loop exits into multi-predecessor blocks).
        //    (5) Rewrite `p`'s terminator, update `(v, e) -> (v, p)` in `t`'s PHIs, and reap `e`.
        let phi_trampolines: Vec<(usize, usize)> = (1..n)
            .filter_map(|e| {
                if reached[e]
                    && self.blocks[e].phis.is_empty()
                    && self.blocks[e].body.is_empty()
                    && let Some(Term::Br(t)) = self.blocks[e].term
                    && t != 0
                    && t != e
                    && reached[t]
                    && !self.blocks[t].phis.is_empty()
                {
                    Some((e, t))
                } else {
                    None
                }
            })
            .collect();

        if !phi_trampolines.is_empty() {
            let (rpo, preds, idom) = self.analyze();
            let mut latches: Vec<Vec<usize>> = vec![Vec::new(); n];
            for &h in &rpo {
                for &u in &preds[h] {
                    if dominates(&idom, h, u) {
                        latches[h].push(u);
                    }
                }
            }
            let mut vis_mark = vec![0u32; n];
            let mut vis_gen = 0u32;
            let mut stk: Vec<usize> = Vec::new();
            let mut exits_loop = |p: usize, t: usize| -> bool {
                let mut h = p;
                loop {
                    if dominates(&idom, h, t) {
                        return false;
                    }
                    if !latches[h].is_empty() {
                        if p == h {
                            return true;
                        }
                        vis_gen += 1;
                        vis_mark[h] = vis_gen;
                        stk.clear();
                        for &u in &latches[h] {
                            if u == p {
                                return true;
                            }
                            if vis_mark[u] != vis_gen {
                                vis_mark[u] = vis_gen;
                                stk.push(u);
                            }
                        }
                        while let Some(cur) = stk.pop() {
                            for &pr in &preds[cur] {
                                if pr == p {
                                    return true;
                                }
                                if vis_mark[pr] != vis_gen {
                                    vis_mark[pr] = vis_gen;
                                    stk.push(pr);
                                }
                            }
                        }
                    }
                    if h == 0 || idom[h] == usize::MAX || idom[h] == h {
                        return false;
                    }
                    h = idom[h];
                }
            };

            for (e, t) in phi_trampolines {
                if !reached[e] || !reached[t] || preds[e].len() != 1 {
                    continue;
                }
                let p = preds[e][0];
                if p == e || !reached[p] {
                    continue;
                }
                let Some(Term::CondBr(c, a, b)) = self.blocks[p].term else {
                    continue;
                };
                let (new_term, other) = if a == e && b != e {
                    (Term::CondBr(c, t, b), b)
                } else if b == e && a != e {
                    (Term::CondBr(c, a, t), a)
                } else {
                    continue;
                };
                if other == t {
                    continue;
                }
                let already_in_phi = self.blocks[t].phis.iter().any(|&phi| {
                    matches!(
                        &self.insts[phi as usize].op,
                        Op::Phi(inc) if inc.iter().any(|&(_, from)| from == p)
                    )
                });
                if already_in_phi {
                    continue;
                }
                if dominates(&idom, t, p) || exits_loop(p, t) {
                    continue;
                }
                self.blocks[p].term = Some(new_term);
                for &phi in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                        for (_, from) in incoming.iter_mut() {
                            if *from == e {
                                *from = p;
                            }
                        }
                    }
                }
                reached[e] = false;
                self.blocks[e].term = None;
                any_changed = true;
            }
        }
        any_changed
    }

    /// Simplifies the CFG in place by folding identical-target conditional
    /// branches (`CondBr(_, t, t)` -> `Br(t)`), threading empty phi-free
    /// trampolines into phi-free targets, coalescing single-predecessor
    /// unconditional chains (`a: Br(b)` into `a`), and (with `BIT_ALG`)
    /// merging consecutive one-sided diamonds guarded by the same condition
    /// (`MESH_PSO_OPT`: more, see steps 3a, 3E, 4b and 5).
    fn simplify_cfg(&mut self, reached: Option<Vec<bool>>, bit_alg: bool, mesh_pso_opt: bool) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = reached.unwrap_or_else(|| self.reached());
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let resolve_opt = |repl: &[Option<V>], v: V| -> V {
            if repl.is_empty() { v } else { resolve(repl, v) }
        };
        let effects = if bit_alg || mesh_pso_opt {
            Some(self.effects())
        } else {
            None
        };
        // The fork's extra steps (3a, 4, 4b, 5) index and grow `repl` as they add
        // instructions, so it is allocated up front when any of them can run.
        let mut repl: Vec<Option<V>> = if effects.is_some() {
            vec![None; self.insts.len()]
        } else {
            Vec::new()
        };
        let mut phi_marks = vec![0u32; self.insts.len()];
        let mut phi_gen = 0u32;
        let mut any_changed = false;
        let mut any_phi_replaced = false;

        loop {
            let mut round = false;
            if phi_marks.len() < self.insts.len() {
                phi_marks.resize(self.insts.len(), 0);
            }

            // 1. Fold `CondBr(_, t, t)` -> `Br(t)` when every phi in `t`
            // agrees on a single incoming value for `b`.
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve_opt(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            // 2. Coalesce single-predecessor unconditional fallthrough `a -> b`.
            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    if !self.blocks[b].phis.is_empty() {
                        phi_gen += 1;
                        for &pid in &self.blocks[b].phis {
                            phi_marks[pid as usize] = phi_gen;
                        }
                    }
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve_opt(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first {
                            if phi_marks[id as usize] == phi_gen {
                                ok = false;
                                break;
                            }
                            #[cfg(debug_assertions)]
                            debug_assert!(
                                !self.blocks[b].body.contains(&id),
                                "coalesced block {b} phi references instruction {id} in its own body"
                            );
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    if !phi_vals.is_empty() && repl.is_empty() {
                        repl.resize(self.insts.len(), None);
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            // 3a. Under `MESH_PSO_OPT`, fold double-empty diamonds
            // `p: CondBr(c, e1, e2)` where `e1: Br(t)` and `e2: Br(t)` are both
            // single-predecessor empty blocks into `select`s in `p` + `Br(t)`.
            if mesh_pso_opt {
                for p in 0..n {
                    if !reached[p] {
                        continue;
                    }
                    let Some(Term::CondBr(c, e1, e2)) = self.blocks[p].term else {
                        continue;
                    };
                    if e1 == e2
                        || e1 == 0
                        || e2 == 0
                        || !reached[e1]
                        || !reached[e2]
                        || pred_count[e1] != 1
                        || pred_count[e2] != 1
                        || !self.blocks[e1].phis.is_empty()
                        || !self.blocks[e1].body.is_empty()
                        || !self.blocks[e2].phis.is_empty()
                        || !self.blocks[e2].body.is_empty()
                    {
                        continue;
                    }
                    let (Some(Term::Br(t1)), Some(Term::Br(t2))) =
                        (self.blocks[e1].term, self.blocks[e2].term)
                    else {
                        continue;
                    };
                    if t1 != t2 || t1 == p || t1 == e1 || t1 == e2 {
                        continue;
                    }
                    let t = t1;
                    // Verify `p` is not already an incoming predecessor of any phi in `t`,
                    // and every differing phi has a select-legal scalar type.
                    let mut phi_pairs: Vec<(u32, V, V)> = Vec::with_capacity(self.blocks[t].phis.len());
                    let mut ok = true;
                    for &q in &self.blocks[t].phis {
                        let Op::Phi(ref inc) = self.insts[q as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut v1 = None;
                        let mut v2 = None;
                        for &(v, from) in inc {
                            if from == p {
                                ok = false;
                                break;
                            }
                            if from == e1 {
                                v1 = Some(resolve(&repl, v));
                            } else if from == e2 {
                                v2 = Some(resolve(&repl, v));
                            }
                        }
                        if !ok {
                            break;
                        }
                        let (Some(a), Some(b)) = (v1, v2) else {
                            ok = false;
                            break;
                        };
                        if a != b && !self.is_select_legal_ty(self.insts[q as usize].ty) {
                            ok = false;
                            break;
                        }
                        phi_pairs.push((q, a, b));
                    }
                    if !ok {
                        continue;
                    }
                    let cond = resolve(&repl, c);
                    for (q, a, b) in phi_pairs {
                        let combined = if a == b {
                            a
                        } else {
                            let ty = self.insts[q as usize].ty;
                            let sid = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty,
                                op: Op::Select(cond, a, b),
                            });
                            repl.push(None);
                            self.blocks[p].body.push(sid);
                            V::Inst(sid)
                        };
                        if let Op::Phi(ref mut inc) = self.insts[q as usize].op {
                            inc.retain(|&(_, from)| from != e1 && from != e2);
                            inc.push((combined, p));
                        }
                    }
                    self.blocks[p].term = Some(Term::Br(t));
                    self.blocks[e1].term = None;
                    self.blocks[e2].term = None;
                    reached[e1] = false;
                    reached[e2] = false;
                    pred_count[e1] = 0;
                    pred_count[e2] = 0;
                    pred_count[t] -= 1;
                    round = true;
                    any_changed = true;
                }
            }

            // 3. Thread jumps through empty phi-free trampolines (`e: Br(t)` with
            //    phi-free `t != 0`): `CondBr` threading preserves critical-edge
            //    splitters (dedicated exits and preheaders), while `Br` threading
            //    may point multiple predecessors at a phi-free target (repaired by
            //    `single_latches()` before `write()`):
            //    - Fold dead diamonds (`CondBr(_, a, b)` where both arms reach the
            //      same phi-free target `t`) -> `Br(t)`.
            //    - Thread `Br(dst)` -> `Br(t)`.
            //    - Thread a `CondBr` arm only when it holds the unique entry chain
            //      to a single-predecessor `t`.
            let mut thread_next = vec![None; n];
            for e in 1..n {
                if reached[e]
                    && self.blocks[e].phis.is_empty()
                    && self.blocks[e].body.is_empty()
                    && let Some(Term::Br(t)) = self.blocks[e].term
                    && t != 0
                    && t != e
                    && self.blocks[t].phis.is_empty()
                {
                    thread_next[e] = Some(t);
                }
            }
            let mut state = vec![0u8; n];
            state[0] = 2;
            let mut dest: Vec<usize> = (0..n).collect();
            let mut stack: Vec<usize> = Vec::new();
            for start in 1..n {
                if state[start] != 0 || thread_next[start].is_none() {
                    state[start] = 2;
                    continue;
                }
                stack.clear();
                let mut cur = start;
                let final_dest = loop {
                    if state[cur] == 2 {
                        break dest[cur];
                    }
                    if state[cur] == 1 {
                        let cyc_start =
                            stack.iter().position(|&b| b == cur).expect("cycle node on stack");
                        let rep = stack[cyc_start..]
                            .iter()
                            .copied()
                            .min_by_key(|&b| (pred_count[b] <= 1, b))
                            .expect("non-empty cycle");
                        if let Some(old_next) = thread_next[rep].take() {
                            self.blocks[rep].term = Some(Term::Br(rep));
                            pred_count[old_next] -= 1;
                            pred_count[rep] += 1;
                            round = true;
                            any_changed = true;
                        }
                        break rep;
                    }
                    if let Some(nxt) = thread_next[cur] {
                        state[cur] = 1;
                        stack.push(cur);
                        cur = nxt;
                    } else {
                        state[cur] = 2;
                        dest[cur] = cur;
                        break cur;
                    }
                };
                for b in stack.drain(..) {
                    state[b] = 2;
                    dest[b] = final_dest;
                }
            }

            let can_single_thread = |arm: usize, target: usize, pred_count: &[usize]| -> bool {
                if arm == target || !reached[target] || pred_count[target] != 1 {
                    return false;
                }
                let mut cur = arm;
                let mut steps = 0usize;
                while cur != target {
                    if pred_count[cur] != 1 || steps >= n {
                        return false;
                    }
                    let Some(nxt) = thread_next[cur] else {
                        return false;
                    };
                    cur = nxt;
                    steps += 1;
                }
                true
            };

            // Phase 3A: rewrite non-trampoline predecessors first so trampolines keep
            // stable terminators until Phase 3B reaps dead ones.
            for p in 0..n {
                if !reached[p] || thread_next[p].is_some() {
                    continue;
                }
                match self.blocks[p].term {
                    Some(Term::Br(dst)) => {
                        let ta = dest[dst];
                        if ta != dst {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[dst] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        }
                    }
                    Some(Term::CondBr(c, a, b)) => {
                        let (ta, tb) = (dest[a], dest[b]);
                        if ta == tb && self.blocks[ta].phis.is_empty() {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[a] -= 1;
                            pred_count[b] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        } else if ta != tb {
                            let mut na = a;
                            let mut nb = b;
                            let mut term_changed = false;
                            if a != ta && can_single_thread(a, ta, &pred_count) {
                                na = ta;
                                pred_count[a] -= 1;
                                pred_count[ta] += 1;
                                term_changed = true;
                            }
                            if b != tb && can_single_thread(b, tb, &pred_count) {
                                nb = tb;
                                pred_count[b] -= 1;
                                pred_count[tb] += 1;
                                term_changed = true;
                            }
                            if term_changed {
                                self.blocks[p].term = Some(Term::CondBr(c, na, nb));
                                round = true;
                                any_changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let reap_dead_trampolines = |blocks: &mut [super::Block],
                                         reached: &mut [bool],
                                         pred_count: &mut [usize],
                                         thread_next: &[Option<usize>],
                                         round: &mut bool,
                                         any_changed: &mut bool| {
                let mut dead_q = Vec::new();
                for e in 1..n {
                    if reached[e] && pred_count[e] == 0 && thread_next[e].is_some() {
                        dead_q.push(e);
                    }
                }
                let mut qi = 0;
                while qi < dead_q.len() {
                    let e = dead_q[qi];
                    qi += 1;
                    if !reached[e] {
                        continue;
                    }
                    if let Some(Term::Br(nxt)) = blocks[e].term {
                        reached[e] = false;
                        blocks[e].term = None;
                        pred_count[nxt] -= 1;
                        if reached[nxt] && pred_count[nxt] == 0 && thread_next[nxt].is_some() {
                            dead_q.push(nxt);
                        }
                        *round = true;
                        *any_changed = true;
                    }
                }
            };

            // Phase 3B: reap dead trampolines using live terminators.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            // Phase 3C: shorten any surviving trampoline chains (critical-edge splitters).
            for e in 1..n {
                if !reached[e] || thread_next[e].is_none() {
                    continue;
                }
                if let Some(Term::Br(dst)) = self.blocks[e].term {
                    let ta = dest[dst];
                    if ta != dst {
                        self.blocks[e].term = Some(Term::Br(ta));
                        pred_count[dst] -= 1;
                        pred_count[ta] += 1;
                        round = true;
                        any_changed = true;
                    }
                }
            }

            // Phase 3D: reap interior trampolines orphaned by Phase 3C.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            if mesh_pso_opt {
                // 3E. Under `MESH_PSO_OPT`, also thread empty phi-free trampolines
                // (`e: Br(t)`, `e != 0`, `t != e`) into phi-bearing targets `t` when
                // no predecessor of `e` already edges to `t` or double-edges to `e`.
                for e in 1..n {
                    if !reached[e] {
                        continue;
                    }
                    if !self.blocks[e].phis.is_empty() || !self.blocks[e].body.is_empty() {
                        continue;
                    }
                    let Some(Term::Br(t)) = self.blocks[e].term else {
                        continue;
                    };
                    if t == e {
                        continue;
                    }
                    if self.blocks[t].phis.is_empty() {
                        continue;
                    }
                    let mut ps: Vec<usize> = Vec::new();
                    let mut ok = true;
                    for p in 0..n {
                        if !reached[p] {
                            continue;
                        }
                        match self.blocks[p].term {
                            Some(Term::Br(dst)) if dst == e => {
                                if p == e {
                                    ok = false;
                                    break;
                                }
                                ps.push(p);
                            }
                            Some(Term::CondBr(_, a, b)) if a == e || b == e => {
                                if p == e || (a == e && b == e) || a == t || b == t {
                                    ok = false;
                                    break;
                                }
                                ps.push(p);
                            }
                            _ => {}
                        }
                    }
                    if !ok || ps.is_empty() {
                        continue;
                    }
                    // Also check no phi in `t` already has an entry from any `p` in `ps`,
                    // and every phi in `t` has an incoming value for `e`.
                    for &q in &self.blocks[t].phis {
                        let Op::Phi(ref inc) = self.insts[q as usize].op else {
                            ok = false;
                            break;
                        };
                        if !inc.iter().any(|&(_, from)| from == e)
                            || inc.iter().any(|&(_, from)| ps.contains(&from))
                        {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    for &q in &self.blocks[t].phis {
                        if let Op::Phi(ref mut inc) = self.insts[q as usize].op {
                            let val = inc
                                .iter()
                                .find(|&&(_, from)| from == e)
                                .map(|&(v, _)| resolve(&repl, v))
                                .unwrap();
                            inc.retain(|&(_, from)| from != e);
                            for &p in &ps {
                                inc.push((val, p));
                            }
                        }
                    }
                    for &p in &ps {
                        match self.blocks[p].term {
                            Some(Term::Br(dst)) if dst == e => {
                                self.blocks[p].term = Some(Term::Br(t));
                                pred_count[e] -= 1;
                                pred_count[t] += 1;
                            }
                            Some(Term::CondBr(c, mut a, mut b)) if a == e || b == e => {
                                if a == e {
                                    a = t;
                                    pred_count[e] -= 1;
                                    pred_count[t] += 1;
                                }
                                if b == e {
                                    b = t;
                                    pred_count[e] -= 1;
                                    pred_count[t] += 1;
                                }
                                self.blocks[p].term = Some(Term::CondBr(c, a, b));
                            }
                            _ => {}
                        }
                    }
                    debug_assert_eq!(pred_count[e], 0);
                    reached[e] = false;
                    self.blocks[e].term = None;
                    pred_count[t] -= 1;
                    round = true;
                    any_changed = true;
                }
            }

            // 4. Merge consecutive one-sided diamonds guarded by the exact same
            // condition: `b: if (c) { t1 } -> j1; j1: if (c) { t2 } -> j2`
            // becomes `b: if (c) { t1; t2 } -> j2` when `j1` is empty/phi-free
            // (or under `MESH_PSO_OPT`, phi-bearing when `pred_count[j2] == 2`)
            // and neither `t1` nor `t2` contains barriers or wave/quad ops.
            if let Some(ref effs) = effects {
                let block_ok = |m: &Self, blk: usize| -> bool {
                    m.blocks[blk].body.iter().all(|&id| match &m.insts[id as usize].op {
                        Op::Call(f, _) => {
                            effs[*f as usize] != Effect::Lanes
                                && m.funcs[*f as usize].name != "dx.op.barrier"
                        }
                        _ => true,
                    })
                };
                for b in 0..n {
                    if !reached[b] {
                        continue;
                    }
                    loop {
                        let Some(Term::CondBr(c1, a1, b1)) = self.blocks[b].term else {
                            break;
                        };
                        if a1 == b1 {
                            break;
                        }
                        // Try true-side diamond (`t1 = a1, j1 = b1`) or false-side (`t1 = b1, j1 = a1`).
                        let pick = [
                            (true, a1, b1),
                            (false, b1, a1),
                        ]
                        .into_iter()
                        .find_map(|(on_true, t1, j1)| {
                            let j1_has_phis = !self.blocks[j1].phis.is_empty();
                            if t1 == b
                                || j1 == b
                                || !reached[t1]
                                || !reached[j1]
                                || pred_count[t1] != 1
                                || pred_count[j1] != 2
                                || !self.blocks[t1].phis.is_empty()
                                || (j1_has_phis && !mesh_pso_opt)
                                || !self.blocks[j1].body.is_empty()
                                || !matches!(self.blocks[t1].term, Some(Term::Br(x)) if x == j1)
                            {
                                return None;
                            }
                            let Some(Term::CondBr(c2, a2, b2)) = self.blocks[j1].term else {
                                return None;
                            };
                            if resolve(&repl, c1) != resolve(&repl, c2) || a2 == b2 {
                                return None;
                            }
                            let (t2, j2) = if on_true { (a2, b2) } else { (b2, a2) };
                            if t2 == b
                                || t2 == t1
                                || t2 == j1
                                || j2 == b
                                || j2 == t1
                                || j2 == j1
                                || j2 == t2
                                || !reached[t2]
                                || !reached[j2]
                                || pred_count[t2] != 1
                                || (j1_has_phis && pred_count[j2] != 2)
                                || !self.blocks[t2].phis.is_empty()
                                || !matches!(self.blocks[t2].term, Some(Term::Br(x)) if x == j2)
                            {
                                return None;
                            }
                            if !block_ok(self, t1) || !block_ok(self, t2) {
                                return None;
                            }
                            // When `j1` has phis, verify each phi has exact incoming `(v_t1, t1)`
                            // and `(v_b, b)` without referencing another phi of `j1`.
                            if j1_has_phis {
                                for &p in &self.blocks[j1].phis {
                                    let Op::Phi(ref inc) = self.insts[p as usize].op else {
                                        return None;
                                    };
                                    if inc.len() != 2 {
                                        return None;
                                    }
                                    let mut has_t1 = false;
                                    let mut has_b = false;
                                    for &(v, from) in inc {
                                        let rv = resolve(&repl, v);
                                        if let V::Inst(id) = rv
                                            && self.blocks[j1].phis.contains(&id)
                                        {
                                            return None;
                                        }
                                        if from == t1 {
                                            has_t1 = true;
                                        } else if from == b {
                                            has_b = true;
                                        }
                                    }
                                    if !has_t1 || !has_b {
                                        return None;
                                    }
                                }
                            }
                            Some((on_true, t1, j1, t2, j2))
                        });
                        let Some((on_true, t1, j1, t2, j2)) = pick else {
                            break;
                        };
                        let j1_phis = std::mem::take(&mut self.blocks[j1].phis);
                        let mut j1_map: HashMap<u32, (V, V)> = HashMap::new();
                        for &p in &j1_phis {
                            if let Op::Phi(ref inc) = self.insts[p as usize].op {
                                let mut vt1 = None;
                                let mut vb = None;
                                for &(v, from) in inc {
                                    if from == t1 {
                                        vt1 = Some(resolve(&repl, v));
                                    } else if from == b {
                                        vb = Some(resolve(&repl, v));
                                    }
                                }
                                if let (Some(a), Some(bv)) = (vt1, vb) {
                                    j1_map.insert(p, (a, bv));
                                }
                            }
                        }
                        let t2_body = std::mem::take(&mut self.blocks[t2].body);
                        if !j1_map.is_empty() {
                            for &id in &t2_body {
                                map_operands(&mut self.insts[id as usize].op, |v| match v {
                                    V::Inst(u) => j1_map.get(&u).map_or(v, |&(vt1, _)| vt1),
                                    _ => v,
                                });
                            }
                        }
                        self.blocks[t1].body.extend(t2_body);
                        self.blocks[t1].term = Some(Term::Br(j2));
                        self.blocks[b].term = Some(if on_true {
                            Term::CondBr(c1, t1, j2)
                        } else {
                            Term::CondBr(c1, j2, t1)
                        });
                        for &q in &self.blocks[j2].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (val, from) in incoming.iter_mut() {
                                    if *from == j1 {
                                        if let V::Inst(u) = resolve(&repl, *val)
                                            && let Some(&(_, vb)) = j1_map.get(&u)
                                        {
                                            *val = vb;
                                        }
                                        *from = b;
                                    } else if *from == t2 {
                                        if let V::Inst(u) = resolve(&repl, *val)
                                            && let Some(&(vt1, _)) = j1_map.get(&u)
                                        {
                                            *val = vt1;
                                        }
                                        *from = t1;
                                    }
                                }
                            }
                        }
                        if !j1_phis.is_empty() {
                            // Keep `j1`'s phis in `j2.phis` (their incoming blocks `(t1, b)`
                            // already match `j2`'s new predecessors `{t1, b}`).
                            self.blocks[j2].phis.extend(j1_phis);
                        }
                        self.blocks[j1].term = None;
                        self.blocks[t2].term = None;
                        reached[j1] = false;
                        reached[t2] = false;
                        pred_count[j1] = 0;
                        pred_count[t2] = 0;
                        round = true;
                        any_changed = true;
                    }
                }
            }

            // 4b. Under `MESH_PSO_OPT`, fold consecutive opposite-polarity
            // one-sided diamonds `b: if (c) { t1 } -> j1; j1: if (!c) { f2 } -> j2`
            // into a single two-sided diamond `b: if (c) { t1 } else { f2 } -> j2`,
            // eliminating the redundant branch and join block `j1`.
            if mesh_pso_opt && let Some(ref effs) = effects {
                let block_ok = |m: &Self, blk: usize| -> bool {
                    m.blocks[blk].body.iter().all(|&id| match &m.insts[id as usize].op {
                        Op::Call(f, _) => {
                            effs[*f as usize] != Effect::Lanes
                                && m.funcs[*f as usize].name != "dx.op.barrier"
                        }
                        _ => true,
                    })
                };
                for b in 0..n {
                    if !reached[b] {
                        continue;
                    }
                    let Some(Term::CondBr(c1, a1, b1)) = self.blocks[b].term else {
                        continue;
                    };
                    if a1 == b1 {
                        continue;
                    }
                    let pick = [(true, a1, b1), (false, b1, a1)].into_iter().find_map(
                        |(on_true, t1, j1)| {
                            let j1_has_phis = !self.blocks[j1].phis.is_empty();
                            if t1 == b
                                || j1 == b
                                || !reached[t1]
                                || !reached[j1]
                                || pred_count[t1] != 1
                                || pred_count[j1] != 2
                                || !self.blocks[t1].phis.is_empty()
                                || !self.blocks[j1].body.is_empty()
                                || !matches!(self.blocks[t1].term, Some(Term::Br(x)) if x == j1)
                            {
                                return None;
                            }
                            let Some(Term::CondBr(c2, a2, b2)) = self.blocks[j1].term else {
                                return None;
                            };
                            if resolve(&repl, c1) != resolve(&repl, c2) || a2 == b2 {
                                return None;
                            }
                            let (j2, f2) = if on_true { (a2, b2) } else { (b2, a2) };
                            if f2 == b
                                || f2 == t1
                                || f2 == j1
                                || j2 == b
                                || j2 == t1
                                || j2 == j1
                                || j2 == f2
                                || !reached[f2]
                                || !reached[j2]
                                || pred_count[f2] != 1
                                || (j1_has_phis && pred_count[j2] != 2)
                                || !self.blocks[f2].phis.is_empty()
                                || !matches!(self.blocks[f2].term, Some(Term::Br(x)) if x == j2)
                            {
                                return None;
                            }
                            // Ensure `t1` does not already appear in `j2`'s phis.
                            if self.blocks[j2].phis.iter().any(|&q| {
                                matches!(
                                    &self.insts[q as usize].op,
                                    Op::Phi(inc) if inc.iter().any(|&(_, from)| from == t1)
                                )
                            }) {
                                return None;
                            }
                            if !block_ok(self, t1) || !block_ok(self, f2) {
                                return None;
                            }
                            if j1_has_phis {
                                for &p in &self.blocks[j1].phis {
                                    let Op::Phi(ref inc) = self.insts[p as usize].op else {
                                        return None;
                                    };
                                    if inc.len() != 2 {
                                        return None;
                                    }
                                    let mut has_t1 = false;
                                    let mut has_b = false;
                                    for &(v, from) in inc {
                                        let rv = resolve(&repl, v);
                                        if let V::Inst(id) = rv
                                            && self.blocks[j1].phis.contains(&id)
                                        {
                                            return None;
                                        }
                                        if from == t1 {
                                            has_t1 = true;
                                        } else if from == b {
                                            has_b = true;
                                        }
                                    }
                                    if !has_t1 || !has_b {
                                        return None;
                                    }
                                }
                            }
                            Some((on_true, t1, j1, f2, j2))
                        },
                    );
                    let Some((on_true, t1, j1, f2, j2)) = pick else {
                        continue;
                    };
                    let j1_phis = std::mem::take(&mut self.blocks[j1].phis);
                    let mut j1_map: HashMap<u32, (V, V)> = HashMap::new();
                    for &p in &j1_phis {
                        if let Op::Phi(ref inc) = self.insts[p as usize].op {
                            let mut vt1 = None;
                            let mut vb = None;
                            for &(v, from) in inc {
                                if from == t1 {
                                    vt1 = Some(resolve(&repl, v));
                                } else if from == b {
                                    vb = Some(resolve(&repl, v));
                                }
                            }
                            if let (Some(a), Some(bv)) = (vt1, vb) {
                                j1_map.insert(p, (a, bv));
                            }
                        }
                    }
                    if !j1_map.is_empty() {
                        for &id in &self.blocks[f2].body {
                            map_operands(&mut self.insts[id as usize].op, |v| match v {
                                V::Inst(u) => j1_map.get(&u).map_or(v, |&(_, vb)| vb),
                                _ => v,
                            });
                        }
                    }
                    for &q in &self.blocks[j2].phis {
                        if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                            for (val, from) in incoming.iter_mut() {
                                if *from == j1 {
                                    if let V::Inst(u) = resolve(&repl, *val)
                                        && let Some(&(vt1, _)) = j1_map.get(&u)
                                    {
                                        *val = vt1;
                                    }
                                    *from = t1;
                                } else if *from == f2 {
                                    if let V::Inst(u) = resolve(&repl, *val)
                                        && let Some(&(_, vb)) = j1_map.get(&u)
                                    {
                                        *val = vb;
                                    }
                                }
                            }
                        }
                    }
                    for &p in &j1_phis {
                        if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                            for (_, from) in incoming.iter_mut() {
                                if *from == b {
                                    *from = f2;
                                }
                            }
                        }
                    }
                    if !j1_phis.is_empty() {
                        self.blocks[j2].phis.extend(j1_phis);
                    }
                    self.blocks[t1].term = Some(Term::Br(j2));
                    self.blocks[b].term = Some(if on_true {
                        Term::CondBr(c1, t1, f2)
                    } else {
                        Term::CondBr(c1, f2, t1)
                    });
                    self.blocks[j1].term = None;
                    reached[j1] = false;
                    pred_count[j1] = 0;
                    round = true;
                    any_changed = true;
                }
            }

            // 5. Under `MESH_PSO_OPT`, if-convert tiny cheap pure-ALU diamonds
            // (one-sided `p -> {arm, j}` or two-sided `p -> {a, b} -> j`) into
            // branchless `select`s, eliminating branches, basic blocks, and phis.
            if mesh_pso_opt {
                let is_tiny_alu = |m: &Self, id: u32| -> bool {
                    match &m.insts[id as usize].op {
                        Op::Bin(op, _, _) => matches!(
                            op,
                            Bin::Add
                                | Bin::Sub
                                | Bin::Mul
                                | Bin::And
                                | Bin::Or
                                | Bin::Xor
                                | Bin::Shl
                                | Bin::LShr
                                | Bin::AShr
                        ),
                        Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
                        Op::Call(f, args) => {
                            let name = m.funcs[*f as usize].name.as_str();
                            let Some(short) = name.strip_prefix("dx.op.") else {
                                return false;
                            };
                            let code = args.first().and_then(|&c| m.int_k(c)).map(|(_, k)| k);
                            matches!(
                                (short, code),
                                ("unary.f32" | "unary.f16", Some(6 | 7))
                                    | ("binary.f32" | "binary.f16", Some(35 | 36))
                                    | ("binary.i32" | "binary.i16", Some(37..=40))
                                    | ("tertiary.f32" | "tertiary.f16", Some(46))
                                    | ("tertiary.i32" | "tertiary.i16", Some(48 | 49 | 51 | 52))
                                    | ("quaternary.i32", Some(53))
                                    | ("legacyF16ToF32", Some(131))
                            )
                        }
                        _ => false,
                    }
                };
                for p in 0..n {
                    if !reached[p] {
                        continue;
                    }
                    let Some(Term::CondBr(c, a, b)) = self.blocks[p].term else {
                        continue;
                    };
                    if a == b || a == p || b == p || !reached[a] || !reached[b] {
                        continue;
                    }
                    // Identify two-sided `(a -> j, b -> j)` or one-sided `(a -> b)` / `(b -> a)`.
                    let kind = if pred_count[a] == 1
                        && pred_count[b] == 1
                        && self.blocks[a].phis.is_empty()
                        && self.blocks[b].phis.is_empty()
                        && matches!(self.blocks[a].term, Some(Term::Br(ja)) if matches!(self.blocks[b].term, Some(Term::Br(jb)) if ja == jb && ja != p && ja != a && ja != b && pred_count[ja] == 2))
                    {
                        let Some(Term::Br(j)) = self.blocks[a].term else { unreachable!() };
                        Some((Some(a), Some(b), j, a, b))
                    } else if pred_count[a] == 1
                        && pred_count[b] == 2
                        && self.blocks[a].phis.is_empty()
                        && matches!(self.blocks[a].term, Some(Term::Br(ja)) if ja == b)
                    {
                        Some((Some(a), None, b, a, p))
                    } else if pred_count[b] == 1
                        && pred_count[a] == 2
                        && self.blocks[b].phis.is_empty()
                        && matches!(self.blocks[b].term, Some(Term::Br(jb)) if jb == a)
                    {
                        Some((None, Some(b), a, p, b))
                    } else {
                        None
                    };
                    let Some((t_arm, f_arm, j, true_from, false_from)) = kind else {
                        continue;
                    };
                    let t_len = t_arm.map_or(0, |x| self.blocks[x].body.len());
                    let f_len = f_arm.map_or(0, |x| self.blocks[x].body.len());
                    if t_len > 4
                        || f_len > 4
                        || t_len + f_len == 0
                        || t_len + f_len > 6
                        || self.blocks[j].phis.len() > 6
                    {
                        continue;
                    }
                    let arms_ok = t_arm
                        .into_iter()
                        .chain(f_arm)
                        .all(|arm| self.blocks[arm].body.iter().all(|&id| is_tiny_alu(self, id)));
                    if !arms_ok {
                        continue;
                    }
                    let mut phi_pairs: Vec<(u32, V, V)> =
                        Vec::with_capacity(self.blocks[j].phis.len());
                    let mut phis_ok = true;
                    for &q in &self.blocks[j].phis {
                        let Op::Phi(ref inc) = self.insts[q as usize].op else {
                            phis_ok = false;
                            break;
                        };
                        let mut vt = None;
                        let mut vf = None;
                        for &(v, from) in inc {
                            if from == true_from {
                                vt = Some(resolve(&repl, v));
                            } else if from == false_from {
                                vf = Some(resolve(&repl, v));
                            }
                        }
                        let (Some(tv), Some(fv)) = (vt, vf) else {
                            phis_ok = false;
                            break;
                        };
                        if tv != fv && !self.is_select_legal_ty(self.insts[q as usize].ty) {
                            phis_ok = false;
                            break;
                        }
                        phi_pairs.push((q, tv, fv));
                    }
                    if !phis_ok {
                        continue;
                    }
                    if let Some(ta) = t_arm {
                        let body = std::mem::take(&mut self.blocks[ta].body);
                        self.blocks[p].body.extend(body);
                        self.blocks[ta].term = None;
                        reached[ta] = false;
                        pred_count[ta] = 0;
                    }
                    if let Some(fa) = f_arm {
                        let body = std::mem::take(&mut self.blocks[fa].body);
                        self.blocks[p].body.extend(body);
                        self.blocks[fa].term = None;
                        reached[fa] = false;
                        pred_count[fa] = 0;
                    }
                    let cond = resolve(&repl, c);
                    for (q, tv, fv) in phi_pairs {
                        let combined = if tv == fv {
                            tv
                        } else {
                            let ty = self.insts[q as usize].ty;
                            let sid = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty,
                                op: Op::Select(cond, tv, fv),
                            });
                            repl.push(None);
                            self.blocks[p].body.push(sid);
                            V::Inst(sid)
                        };
                        repl[q as usize] = Some(combined);
                        any_phi_replaced = true;
                    }
                    self.blocks[j].phis.clear();
                    self.blocks[p].term = Some(Term::Br(j));
                    pred_count[j] = 1;
                    round = true;
                    any_changed = true;
                }
            }

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        any_changed
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// Keeps the instructions with an effect, the branch conditions, and what
    /// they read, transitively; empties unreachable blocks and returns
    /// reachability (leaving function/table cleanup to [`Self::drop_dead`]).
    fn drop_dead_insts(&mut self) -> Vec<bool> {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        reached
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        self.drop_dead_insts();
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let native16 =
            |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_16bit |= native16(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let ot = self.type_of(v);
                    u.int64 |= wide(ot);
                    u.native_16bit |= native16(ot);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }

    /// Classifies handles provably safe from straddling for same-BB scalar
    /// `rawBufferLoad.i32(mask=1)` coalescing.
    fn coalesce_handle_kind(
        &self,
        h: V,
        ff: &FixedFuncs,
        heap_fn: Option<u32>,
    ) -> Option<CoalesceHandle> {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let annotated = call(h, ff.annotate)?;
        let raw_h = *annotated.get(1)?;
        if let Some(made) = call(raw_h, ff.binding) {
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            if field(2)? != u64::from(ROOT_CBV_SPACE) || field(3)? != 0 {
                return None;
            }
            let slot = field(0)?;
            if slot == u64::from(SLOT_TABLES)
                || slot == u64::from(SLOT_SHIFTS)
                || slot == u64::from(SLOT_STRIDES)
            {
                return Some(CoalesceHandle::HostTable);
            }
            if slot == u64::from(SLOT_MEMORY) {
                return Some(CoalesceHandle::AlignedGranule16);
            }
            return None;
        }
        if let Some(made) = call(raw_h, heap_fn) {
            // Must be view heap (`sampler == false`) and raw SRV (`props0 == 11`, not UAV).
            if self.int_k(*made.get(2)?) != Some((1, 0)) {
                return None;
            }
            let V::Const(props) = *annotated.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            let props0 = match self.consts[*fields.first()? as usize].1 {
                Const::Int(x) => x as u64 & 0xffff_ffff,
                _ => return None,
            };
            if props0 != 11 {
                return None;
            }
            let heap_slot = u64::from(heap_view_slot());
            let mut idx = *made.get(1)?;
            // Unwrap optional `UMin(idx, VIEW_LIMIT)` clamp emitted by `Shader::heap_handle`.
            if let V::Inst(u) = idx
                && let Op::Call(uf, uargs) = &self.insts[u as usize].op
                && let Some((a, b)) = self.umin_args(*uf, uargs)
            {
                if self.int_k(b).is_some_and(|(_, lim)| lim >= heap_slot) {
                    idx = a;
                } else if self.int_k(a).is_some_and(|(_, lim)| lim >= heap_slot) {
                    idx = b;
                }
            }
            if self.int_k(idx) == Some((32, heap_slot)) {
                return Some(CoalesceHandle::AlignedGranule16);
            }
        }
        None
    }

    /// Decomposes a post-clamp byte offset into `(base, delta)` by unwrapping
    /// only `Bin::Add` with a constant and `Bin::Or` with a constant strictly
    /// below the base's provable alignment (NEVER looking through `UMin` or
    /// `Select`/`shifted` clamps).
    fn decompose_raw_offset(&self, mut v: V) -> (Option<V>, u32) {
        let mut delta = 0u32;
        for _ in 0..8 {
            if let Some((32, k)) = self.int_k(v) {
                return (None, delta.wrapping_add(k as u32));
            }
            let V::Inst(idx) = v else {
                return (Some(v), delta);
            };
            match self.insts[idx as usize].op {
                Op::Bin(Bin::Add, a, b) => {
                    if let Some((32, k)) = self.int_k(b) {
                        delta = delta.wrapping_add(k as u32);
                        v = a;
                    } else if let Some((32, k)) = self.int_k(a) {
                        delta = delta.wrapping_add(k as u32);
                        v = b;
                    } else {
                        return (Some(v), delta);
                    }
                }
                Op::Bin(Bin::Or, a, b) => {
                    if let Some((32, k)) = self.int_k(b) {
                        let k32 = k as u32;
                        if k32 < self.known_align(a, 12) {
                            delta = delta.wrapping_add(k32);
                            v = a;
                            continue;
                        }
                    } else if let Some((32, k)) = self.int_k(a) {
                        let k32 = k as u32;
                        if k32 < self.known_align(b, 12) {
                            delta = delta.wrapping_add(k32);
                            v = b;
                            continue;
                        }
                    }
                    return (Some(v), delta);
                }
                _ => return (Some(v), delta),
            }
        }
        (Some(v), delta)
    }

    /// Guarded same-BB post-clamp coalescing of adjacent scalar
    /// `rawBufferLoad.i32(mask=1)` calls on provably non-straddling handles
    /// into 2/3/4-dword vector loads (`mask = 3/7/15`) with true alignment.
    fn coalesce_post_clamp_loads(&mut self) -> bool {
        let Some(raw_load_i32_fn) = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.rawBufferLoad.i32")
            .map(|i| i as u32)
        else {
            return false;
        };
        let effects = self.effects();
        let ff = self.fixed_funcs();
        let heap_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.createHandleFromHeap")
            .map(|i| i as u32);
        let n_insts = self.insts.len();
        let mut unsafe_coalesce = vec![false; n_insts];
        let mut has_extract0 = vec![false; n_insts];
        for blk in &self.blocks {
            for &u in blk.phis.iter().chain(&blk.body) {
                match &self.insts[u as usize].op {
                    Op::Extract(V::Inst(src), 0) => has_extract0[*src as usize] = true,
                    Op::Extract(V::Inst(src), _) => unsafe_coalesce[*src as usize] = true,
                    op => for_each_operand(op, |v| {
                        if let V::Inst(src) = v {
                            unsafe_coalesce[src as usize] = true;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                unsafe_coalesce[src as usize] = true;
            }
        }

        const COALESCE_MAX_DIST: usize = 24;

        #[derive(Clone, Copy)]
        struct Cand {
            id: u32,
            pos: usize,
            handle: V,
            elem_off: V,
            off: V,
            base: Option<V>,
            delta: u32,
            orig_align: u32,
            kind: CoalesceHandle,
        }

        let reached = self.reached();
        let mut widened: Vec<(u32, u8, u32)> = Vec::new();
        let mut rewrites: Vec<Option<(u32, u32)>> = vec![None; n_insts];
        let mut seg: Vec<Cand> = Vec::new();

        let flush_seg = |m: &Self,
                         seg: &mut Vec<Cand>,
                         widened: &mut Vec<(u32, u8, u32)>,
                         rewrites: &mut [Option<(u32, u32)>]| {
            if seg.len() < 2 {
                seg.clear();
                return;
            }
            let mut consumed = vec![false; seg.len()];
            for i in 0..seg.len() {
                if consumed[i] {
                    continue;
                }
                let c0 = seg[i];
                if m.known_u32_max(c0.off, 12) > 0x7fff_ffc0 {
                    continue;
                }
                if c0.kind == CoalesceHandle::AlignedGranule16
                    && c0.base.is_some_and(|b| m.known_align(b, 12) < 16)
                {
                    continue;
                }
                let mut lanes: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                let mut n = 1usize;
                for k in 1..4usize {
                    if c0.kind == CoalesceHandle::AlignedGranule16
                        && (c0.delta % 16) + 4 * (k as u32 + 1) > 16
                    {
                        break;
                    }
                    let want_delta = c0.delta.wrapping_add(4 * (k as u32));
                    let mut found = false;
                    for j in (i + 1)..seg.len() {
                        if seg[j].pos - c0.pos > COALESCE_MAX_DIST {
                            break;
                        }
                        if !consumed[j]
                            && seg[j].handle == c0.handle
                            && seg[j].elem_off == c0.elem_off
                            && seg[j].base == c0.base
                            && seg[j].delta == want_delta
                        {
                            lanes[k - 1].push(j);
                            found = true;
                        }
                    }
                    if !found {
                        break;
                    }
                    n = k + 1;
                }
                if n >= 2 {
                    consumed[i] = true;
                    for k in 1..n {
                        for &j in &lanes[k - 1] {
                            consumed[j] = true;
                            rewrites[seg[j].id as usize] = Some((c0.id, k as u32));
                        }
                    }
                    let new_mask = (1u8 << n) - 1;
                    let prov_align = m.known_align(c0.off, 12).max(c0.orig_align);
                    let new_align = if prov_align >= 16 {
                        16
                    } else if prov_align >= 8 {
                        8
                    } else {
                        4
                    };
                    widened.push((c0.id, new_mask, new_align));
                }
            }
            seg.clear();
        };

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            seg.clear();
            for (pos, &id) in blk.body.iter().enumerate() {
                if self.class(&effects, id) == Effect::Writes {
                    flush_seg(self, &mut seg, &mut widened, &mut rewrites);
                    continue;
                }
                if unsafe_coalesce[id as usize] || !has_extract0[id as usize] {
                    continue;
                }
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if *f != raw_load_i32_fn
                    || args.len() != 6
                    || self.int_k(args[0]) != Some((32, 139))
                    || !self.is_undef(args[3])
                    || self.int_k(args[4]) != Some((8, 1))
                {
                    continue;
                }
                let Some(kind) = self.coalesce_handle_kind(args[1], &ff, heap_fn) else {
                    continue;
                };
                let orig_align = self.int_k(args[5]).map_or(4, |(_, a)| a as u32);
                let (base, delta) = self.decompose_raw_offset(args[2]);
                seg.push(Cand {
                    id,
                    pos,
                    handle: args[1],
                    elem_off: args[3],
                    off: args[2],
                    base,
                    delta,
                    orig_align,
                    kind,
                });
            }
            flush_seg(self, &mut seg, &mut widened, &mut rewrites);
        }

        if widened.is_empty() {
            return false;
        }
        for (id, new_mask, new_align) in widened {
            let m_val = self.i8(new_mask);
            let a_val = self.i32(new_align);
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[4] = m_val;
                args[5] = a_val;
            }
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| rewrites[id as usize].is_none());
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &u in &blk.body {
                if let Op::Extract(V::Inst(src), 0) = insts[u as usize].op
                    && let Some((target, lane)) = rewrites[src as usize]
                {
                    insts[u as usize].op = Op::Extract(V::Inst(target), lane);
                }
            }
        }
        true
    }

    /// [`COALESCE`]: merges contiguous intra-block scalar `rawBufferLoad.f32`
    /// calls (`mask = 1`, `align = 4`) on the same `(handle, base, shift)` into
    /// wide `mask = 3/7/15` loads (`Load2`/`Load3`/`Load4`).
    fn coalesce_raw_loads(&mut self, ms_ps_hot: bool, cs_hot: bool) -> bool {
        #[derive(Clone, Copy)]
        struct RawLoadInfo {
            inst: u32,
            pos: usize,
            func: u32,
            handle: V,
            raw_addr: V,
            shift: Option<V>,
            base: Option<V>,
            offset: u32,
            clamped: bool,
        }

        let effects = self.effects();
        let n_insts = self.insts.len();
        let mut bad_use = vec![false; n_insts];
        let mut extract0_users: HashMap<u32, Vec<u32>> = HashMap::new();

        for b in 0..self.blocks.len() {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        bad_use[s as usize] = true;
                    }
                });
            }
            for &j in &self.blocks[b].body {
                if let Op::Extract(V::Inst(src), 0) = self.insts[j as usize].op {
                    extract0_users.entry(src).or_default().push(j);
                } else {
                    for_each_operand(&self.insts[j as usize].op, |v| {
                        if let V::Inst(s) = v {
                            bad_use[s as usize] = true;
                        }
                    });
                }
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = self.blocks[b].term {
                bad_use[s as usize] = true;
            }
        }

        let parse_load = |m: &Self, inst_idx: u32, pos: usize| -> Option<RawLoadInfo> {
            let Op::Call(f, ref args) = m.insts[inst_idx as usize].op else {
                return None;
            };
            let fname = m.funcs[f as usize].name.as_str();
            let supported_fn = fname == "dx.op.rawBufferLoad.f32"
                || ((ms_ps_hot || cs_hot) && fname == "dx.op.rawBufferLoad.i32");
            if args.len() != 6
                || !supported_fn
                || m.int_k(args[0]) != Some((32, 139))
                || m.int_k(args[4]) != Some((8, 1))
                || m.int_k(args[5]) != Some((32, 4))
            {
                return None;
            }
            let V::Const(uc) = args[3] else { return None };
            if !matches!(m.consts[uc as usize].1, Const::Undef) {
                return None;
            }
            let handle = args[1];
            let raw_addr = args[2];
            let mut cur = raw_addr;

            // Unwrap optional post-WRAP `add(UMin(inner, sub(0x7fff_ffc0, sh)), sh)`.
            let mut clamped = false;
            let mut shift: Option<V> = None;
            let mut unwrapped_post = false;
            if cs_hot
                && let V::Inst(ai) = cur
                && let Op::Bin(Bin::Add, a1, a2) = m.insts[ai as usize].op
            {
                for (umin_v, sh_v) in [(a1, a2), (a2, a1)] {
                    if let V::Inst(ui) = umin_v
                        && let Op::Call(uf, ref uargs) = m.insts[ui as usize].op
                        && uargs.len() == 3
                        && m.funcs[uf as usize].name == "dx.op.binary.i32"
                        && m.int_k(uargs[0]) == Some((32, 40))
                    {
                        for (inner_v, lim_v) in [(uargs[1], uargs[2]), (uargs[2], uargs[1])] {
                            if let V::Inst(si) = lim_v
                                && let Op::Bin(Bin::Sub, c_lim, s_op) = m.insts[si as usize].op
                                && m.int_k(c_lim) == Some((32, 0x7fff_ffc0))
                                && s_op == sh_v
                            {
                                cur = inner_v;
                                shift = Some(sh_v);
                                clamped = true;
                                unwrapped_post = true;
                                break;
                            }
                        }
                    }
                    if unwrapped_post {
                        break;
                    }
                }
            }

            if !unwrapped_post {
                // Unwrap optional UMin(x, 0x7fff_ffc0) inserted by Shader::bound.
                if let V::Inst(u) = cur
                    && let Op::Call(uf, ref uargs) = m.insts[u as usize].op
                    && uargs.len() == 3
                    && m.funcs[uf as usize].name == "dx.op.binary.i32"
                    && m.int_k(uargs[0]) == Some((32, 40))
                {
                    if m.int_k(uargs[2]) == Some((32, 0x7fff_ffc0)) {
                        cur = uargs[1];
                        clamped = true;
                    } else if m.int_k(uargs[1]) == Some((32, 0x7fff_ffc0)) {
                        cur = uargs[2];
                        clamped = true;
                    }
                }

                // Unwrap optional shifted(off, shift) = select(ult(add(off, shift), shift), off, add(off, shift)).
                if let V::Inst(sel_i) = cur
                    && let Op::Select(cond, t_v, f_v) = m.insts[sel_i as usize].op
                    && let V::Inst(add_i) = f_v
                    && let Op::Bin(Bin::Add, a1, a2) = m.insts[add_i as usize].op
                    && let V::Inst(cmp_i) = cond
                    && let Op::Cmp(p, c1, c2) = m.insts[cmp_i as usize].op
                {
                    let cand = if a1 == t_v {
                        Some(a2)
                    } else if a2 == t_v {
                        Some(a1)
                    } else {
                        None
                    };
                    if let Some(sh) = cand
                        && ((p == pred::IULT && c1 == f_v && c2 == sh)
                            || (p == pred::IUGT && c1 == sh && c2 == f_v))
                    {
                        cur = t_v;
                        shift = Some(sh);
                    }
                }
            }

            // Decompose cur into (base, non-wrapping constant byte offset).
            let mut base_v = cur;
            let mut offset: u32 = 0;
            for _ in 0..4 {
                if let Some((32, k)) = m.int_k(base_v) {
                    let Some(total) = offset.checked_add(k as u32) else {
                        return None;
                    };
                    return Some(RawLoadInfo {
                        inst: inst_idx,
                        pos,
                        func: f,
                        handle,
                        raw_addr,
                        shift,
                        base: None,
                        offset: total,
                        clamped,
                    });
                }
                if let V::Inst(bi) = base_v {
                    match m.insts[bi as usize].op {
                        Op::Bin(Bin::Add, x, y) => {
                            if let Some((32, k)) = m.int_k(y)
                                && let Some(total) = offset.checked_add(k as u32)
                            {
                                offset = total;
                                base_v = x;
                                continue;
                            } else if let Some((32, k)) = m.int_k(x)
                                && let Some(total) = offset.checked_add(k as u32)
                            {
                                offset = total;
                                base_v = y;
                                continue;
                            }
                        }
                        Op::Bin(Bin::Or, x, y) if cs_hot => {
                            if let Some((32, k)) = m.int_k(y)
                                && (m.known_zeros(x, 32, 4) & k) == k
                                && let Some(total) = offset.checked_add(k as u32)
                            {
                                offset = total;
                                base_v = x;
                                continue;
                            } else if let Some((32, k)) = m.int_k(x)
                                && (m.known_zeros(y, 32, 4) & k) == k
                                && let Some(total) = offset.checked_add(k as u32)
                            {
                                offset = total;
                                base_v = y;
                                continue;
                            }
                        }
                        _ => {}
                    }
                }
                break;
            }
            Some(RawLoadInfo {
                inst: inst_idx,
                pos,
                func: f,
                handle,
                raw_addr,
                shift,
                base: Some(base_v),
                offset,
                clamped,
            })
        };

        let mut any_changed = false;
        let mask_vals = [self.i8(1), self.i8(3), self.i8(7), self.i8(15)];

        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let body = self.blocks[b].body.clone();
            let mut pos_in_block: HashMap<u32, usize> = HashMap::with_capacity(body.len());
            for (pos, &inst_id) in body.iter().enumerate() {
                pos_in_block.insert(inst_id, pos);
            }

            let mut deleted: HashSet<u32> = HashSet::new();
            let mut placed_before: HashMap<u32, usize> = HashMap::new();
            let mut block_changed = false;

            // Split block into segments separated by any Effect::Writes instruction.
            let mut seg_start = 0usize;
            while seg_start < body.len() {
                let mut seg_end = seg_start;
                while seg_end < body.len()
                    && self.class(&effects, body[seg_end]) != Effect::Writes
                {
                    seg_end += 1;
                }

                // Group candidate mask=1 rawBufferLoads in this write-free segment.
                let mut groups: HashMap<(u32, V, Option<V>, Option<V>), Vec<RawLoadInfo>> =
                    HashMap::new();
                for pos in seg_start..seg_end {
                    let inst_id = body[pos];
                    if bad_use[inst_id as usize] || !extract0_users.contains_key(&inst_id) {
                        continue;
                    }
                    if let Some(info) = parse_load(self, inst_id, pos) {
                        groups
                            .entry((info.func, info.handle, info.base, info.shift))
                            .or_default()
                            .push(info);
                    }
                }

                for ((_, _, base, shift), mut loads) in groups {
                    if loads.len() < 2 {
                        continue;
                    }
                    loads.sort_by_key(|l| (l.offset, l.pos));

                    // Sound unsigned upper bounds: only coalesce when the entire
                    // widened byte range (including any unwrapped `shifted()` sum
                    // and `UMin(..., 0x7fff_ffc0)` clamp) is provably non-wrapping
                    // and stays below any active clamp ceiling.
                    let base_max: u64 =
                        base.map_or(0, |bv| u64::from(self.max_u32_bound_with(bv, 4, cs_hot)));
                    let shift_max: u64 =
                        shift.map_or(0, |sv| u64::from(self.max_u32_bound_with(sv, 4, cs_hot)));
                    let base_tz: u32 = if cs_hot {
                        base.map_or(0, |bv| (self.known_zeros(bv, 32, 4) as u32).trailing_ones())
                    } else {
                        0
                    };

                    // Collapse duplicate offsets into entries (same offset & clamp state).
                    let mut entries: Vec<(u32, RawLoadInfo, Vec<u32>)> = Vec::new();
                    for l in loads {
                        if let Some(last) = entries.last_mut()
                            && last.0 == l.offset
                            && last.1.clamped == l.clamped
                        {
                            last.2.push(l.inst);
                        } else {
                            entries.push((l.offset, l, Vec::new()));
                        }
                    }

                    let mut idx = 0usize;
                    while idx < entries.len() {
                        let start_off = entries[idx].0;
                        let mut end = idx + 1;
                        let mut any_clamped = entries[idx].1.clamped;
                        while end < entries.len() && (end - idx) < 4 {
                            let step = 4 * (end - idx) as u32;
                            let Some(expected) = start_off.checked_add(step) else {
                                break;
                            };
                            if entries[end].0 != expected {
                                break;
                            }
                            let clamped_here = any_clamped || entries[end].1.clamped;
                            let limit: u64 = if clamped_here {
                                0x7fff_ffc0
                            } else {
                                u64::from(u32::MAX)
                            };
                            let aligned_no_wrap = !clamped_here
                                && shift.is_none()
                                && base_tz >= 4
                                && base_tz < 32
                                && (u64::from(start_off) >> base_tz)
                                    == ((u64::from(expected) + 3) >> base_tz);
                            if !aligned_no_wrap && base_max + u64::from(expected) + shift_max > limit
                            {
                                break;
                            }
                            any_clamped = clamped_here;
                            end += 1;
                        }
                        let run_len = end - idx;
                        if run_len < 2 {
                            idx += 1;
                            continue;
                        }

                        // Earliest position in the block among all loads in this run.
                        let mut min_pos = usize::MAX;
                        for e in &entries[idx..end] {
                            min_pos = min_pos.min(e.1.pos);
                            for &dup in &e.2 {
                                if let Some(&dp) = pos_in_block.get(&dup) {
                                    min_pos = min_pos.min(dp);
                                }
                            }
                        }

                        let lead = entries[idx].1;
                        // Collect pure same-block dependencies of `lead` at pos >= min_pos if hoisting.
                        let mut deps: Vec<u32> = Vec::new();
                        let mut can_hoist = true;
                        if lead.pos > min_pos {
                            let mut seen_dep: HashSet<u32> = HashSet::new();
                            let mut work = vec![lead.handle, lead.raw_addr];
                            while let Some(v) = work.pop() {
                                let V::Inst(op) = v else { continue };
                                let Some(&op_pos) = pos_in_block.get(&op) else {
                                    continue;
                                };
                                if op_pos < min_pos || !seen_dep.insert(op) {
                                    continue;
                                }
                                if self.class(&effects, op) != Effect::Pure
                                    || matches!(self.insts[op as usize].op, Op::Phi(_))
                                {
                                    can_hoist = false;
                                    break;
                                }
                                deps.push(op);
                                for_each_operand(&self.insts[op as usize].op, |child| {
                                    work.push(child);
                                });
                            }
                        }

                        if !can_hoist {
                            idx += 1;
                            continue;
                        }

                        // Widen lead's mask to (1 << run_len) - 1.
                        if let Op::Call(_, ref mut args) = self.insts[lead.inst as usize].op {
                            args[4] = mask_vals[run_len - 1];
                        }
                        if lead.pos > min_pos {
                            for d in deps {
                                placed_before
                                    .entry(d)
                                    .and_modify(|m| *m = (*m).min(min_pos))
                                    .or_insert(min_pos);
                            }
                            placed_before
                                .entry(lead.inst)
                                .and_modify(|m| *m = (*m).min(min_pos))
                                .or_insert(min_pos);
                        }

                        for (ch, e) in entries[idx..end].iter().enumerate() {
                            if ch > 0 {
                                if let Some(users) = extract0_users.get(&e.1.inst) {
                                    for &u in users {
                                        self.insts[u as usize].op =
                                            Op::Extract(V::Inst(lead.inst), ch as u32);
                                    }
                                }
                                deleted.insert(e.1.inst);
                            }
                            for &dup in &e.2 {
                                if let Some(users) = extract0_users.get(&dup) {
                                    for &u in users {
                                        self.insts[u as usize].op =
                                            Op::Extract(V::Inst(lead.inst), ch as u32);
                                    }
                                }
                                deleted.insert(dup);
                            }
                        }

                        block_changed = true;
                        any_changed = true;
                        idx = end;
                    }
                }

                seg_start = seg_end + 1;
            }

            if block_changed {
                let mut buckets: HashMap<usize, Vec<(usize, u32)>> = HashMap::new();
                for (&inst_id, &target_pos) in &placed_before {
                    if !deleted.contains(&inst_id)
                        && let Some(&orig_pos) = pos_in_block.get(&inst_id)
                    {
                        buckets
                            .entry(target_pos)
                            .or_default()
                            .push((orig_pos, inst_id));
                    }
                }
                for list in buckets.values_mut() {
                    list.sort_by_key(|&(orig, _)| orig);
                }

                let mut new_body = Vec::with_capacity(body.len());
                for (pos, &inst_id) in body.iter().enumerate() {
                    if let Some(moved) = buckets.get(&pos) {
                        for &(_, mid) in moved {
                            new_body.push(mid);
                        }
                    }
                    if !deleted.contains(&inst_id) && !placed_before.contains_key(&inst_id) {
                        new_body.push(inst_id);
                    }
                }
                self.blocks[b].body = new_body;
            }
        }

        any_changed
    }

    /// [`CS_HOT`]: forwards dominated `rawBufferLoad.{f32,i32}` calls whose byte
    /// range is a contiguous sub-range of a dominating wider `rawBufferLoad` on the
    /// same `(handle, base, shift, clamped)` with no intervening aliasing write.
    /// Eliminates redundant narrower loads (e.g. a `mask=3` load at `+20` after a
    /// dominating `mask=15` load at `+16`) and restores downstream GVN.
    fn forward_overlapping_raw_loads(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects_with_lane_id(
            passes & GUARDED_FUSE != 0,
            passes & MS_PS_HOT != 0,
        );
        let tree = self.dominator_tree();
        let no_barriers = passes & CS_HOT != 0 && passes & FIXED != 0 && !self.has_barriers();
        let after_write = if passes & CS_HOT != 0 && passes & FIXED != 0 && !no_barriers {
            self.blocks_after_buffer_write()
        } else {
            Vec::new()
        };
        let fixed = (passes & FIXED != 0).then(|| (!self.stores_to_buffers(), self.fixed_funcs()));
        let n_insts = self.insts.len();

        let mut bad_use = vec![false; n_insts];
        let mut extract_users: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        bad_use[s as usize] = true;
                    }
                });
            }
            for &j in &self.blocks[b].body {
                if let Op::Extract(V::Inst(src), lane) = self.insts[j as usize].op {
                    if lane < 4 {
                        extract_users.entry(src).or_default().push((j, lane));
                    } else {
                        bad_use[src as usize] = true;
                    }
                } else {
                    for_each_operand(&self.insts[j as usize].op, |v| {
                        if let V::Inst(s) = v {
                            bad_use[s as usize] = true;
                        }
                    });
                }
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = self.blocks[b].term {
                bad_use[s as usize] = true;
            }
        }

        #[derive(Clone, Copy)]
        struct ParsedLoad {
            is_f32: bool,
            handle: V,
            base: Option<V>,
            offset: u32,
            shift: Option<V>,
            clamped: bool,
            lanes: u32,
        }

        let parse_load = |m: &Self, id: u32| -> Option<ParsedLoad> {
            let Op::Call(f, ref args) = m.insts[id as usize].op else {
                return None;
            };
            let fname = m.funcs[f as usize].name.as_str();
            let is_f32 = if fname == "dx.op.rawBufferLoad.f32" {
                true
            } else if fname == "dx.op.rawBufferLoad.i32" {
                false
            } else {
                return None;
            };
            if args.len() != 6
                || m.int_k(args[0]) != Some((32, 139))
                || m.int_k(args[5]) != Some((32, 4))
            {
                return None;
            }
            let V::Const(uc) = args[3] else { return None };
            if !matches!(m.consts[uc as usize].1, Const::Undef) {
                return None;
            }
            let lanes = match m.int_k(args[4]) {
                Some((8, 1)) => 1,
                Some((8, 3)) => 2,
                Some((8, 7)) => 3,
                Some((8, 15)) => 4,
                _ => return None,
            };
            let handle = args[1];
            let mut cur = args[2];
            let mut clamped = false;
            let mut shift: Option<V> = None;

            // Case A (post-WRAP): add(UMin(inner, sub(0x7fff_ffc0, sh)), sh)
            let mut unwrapped_post = false;
            if let V::Inst(ai) = cur
                && let Op::Bin(Bin::Add, a1, a2) = m.insts[ai as usize].op
            {
                for (umin_v, sh_v) in [(a1, a2), (a2, a1)] {
                    if let V::Inst(ui) = umin_v
                        && let Op::Call(uf, ref uargs) = m.insts[ui as usize].op
                        && uargs.len() == 3
                        && m.funcs[uf as usize].name == "dx.op.binary.i32"
                        && m.int_k(uargs[0]) == Some((32, 40))
                    {
                        for (inner_v, lim_v) in [(uargs[1], uargs[2]), (uargs[2], uargs[1])] {
                            if let V::Inst(si) = lim_v
                                && let Op::Bin(Bin::Sub, c_lim, s_op) = m.insts[si as usize].op
                                && m.int_k(c_lim) == Some((32, 0x7fff_ffc0))
                                && s_op == sh_v
                            {
                                cur = inner_v;
                                shift = Some(sh_v);
                                clamped = true;
                                unwrapped_post = true;
                                break;
                            }
                        }
                    }
                    if unwrapped_post {
                        break;
                    }
                }
            }

            if !unwrapped_post {
                // Case B (pre-WRAP): optional UMin(x, 0x7fff_ffc0) + optional shifted(off, sh)
                if let V::Inst(u) = cur
                    && let Op::Call(uf, ref uargs) = m.insts[u as usize].op
                    && uargs.len() == 3
                    && m.funcs[uf as usize].name == "dx.op.binary.i32"
                    && m.int_k(uargs[0]) == Some((32, 40))
                {
                    if m.int_k(uargs[2]) == Some((32, 0x7fff_ffc0)) {
                        cur = uargs[1];
                        clamped = true;
                    } else if m.int_k(uargs[1]) == Some((32, 0x7fff_ffc0)) {
                        cur = uargs[2];
                        clamped = true;
                    }
                }
                if let V::Inst(sel_i) = cur
                    && let Op::Select(cond, t_v, f_v) = m.insts[sel_i as usize].op
                    && let V::Inst(add_i) = f_v
                    && let Op::Bin(Bin::Add, a1, a2) = m.insts[add_i as usize].op
                    && let V::Inst(cmp_i) = cond
                    && let Op::Cmp(p, c1, c2) = m.insts[cmp_i as usize].op
                {
                    let cand = if a1 == t_v {
                        Some(a2)
                    } else if a2 == t_v {
                        Some(a1)
                    } else {
                        None
                    };
                    if let Some(sh) = cand
                        && ((p == pred::IULT && c1 == f_v && c2 == sh)
                            || (p == pred::IUGT && c1 == sh && c2 == f_v))
                    {
                        cur = t_v;
                        shift = Some(sh);
                    }
                }
            }

            // Peel constant byte offsets from Add or disjoint Or.
            let mut base_v = cur;
            let mut offset: u32 = 0;
            for _ in 0..4 {
                if let Some((32, k)) = m.int_k(base_v) {
                    let total = offset.checked_add(k as u32)?;
                    return Some(ParsedLoad {
                        is_f32,
                        handle,
                        base: None,
                        offset: total,
                        shift,
                        clamped,
                        lanes,
                    });
                }
                if let V::Inst(bi) = base_v {
                    match m.insts[bi as usize].op {
                        Op::Bin(Bin::Add, x, y) => {
                            if let Some((32, k)) = m.int_k(y)
                                && let Some(total) = offset.checked_add(k as u32)
                            {
                                offset = total;
                                base_v = x;
                                continue;
                            } else if let Some((32, k)) = m.int_k(x)
                                && let Some(total) = offset.checked_add(k as u32)
                            {
                                offset = total;
                                base_v = y;
                                continue;
                            }
                        }
                        Op::Bin(Bin::Or, x, y) => {
                            let cand = if let Some((32, k)) = m.int_k(y) {
                                Some((x, k as u32))
                            } else if let Some((32, k)) = m.int_k(x) {
                                Some((y, k as u32))
                            } else {
                                None
                            };
                            if let Some((inner, k)) = cand
                                && ((k as u64) & !m.known_zeros(inner, 32, 4)) == 0
                                && let Some(total) = offset.checked_add(k)
                            {
                                offset = total;
                                base_v = inner;
                                continue;
                            }
                        }
                        _ => {}
                    }
                }
                break;
            }
            Some(ParsedLoad {
                is_f32,
                handle,
                base: Some(base_v),
                offset,
                shift,
                clamped,
                lanes,
            })
        };

        let f32_ty = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32));
        let i32_ty = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32));

        type Key = (V, Option<V>, Option<V>, bool);
        type Entry = (u32, bool, u32, u32); // (inst, is_f32, offset, lanes)
        let mut dom_map: HashMap<Key, Vec<Entry>> = HashMap::new();
        let mut undo: Vec<Key> = Vec::new();
        // Per forwarded extract user: (extract_inst, dom_inst, use_is_f32, dom_is_f32, dom_lane)
        let mut lane_forwards: Vec<(u32, u32, bool, bool, u32)> = Vec::new();

        enum Step {
            Enter(usize),
            Leave(usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            match step {
                Step::Leave(mark) => {
                    while undo.len() > mark {
                        let k = undo.pop().unwrap();
                        if let Some(v) = dom_map.get_mut(&k) {
                            v.pop();
                        }
                    }
                }
                Step::Enter(b) => {
                    let mark = undo.len();
                    let mut blk_map: HashMap<Key, Vec<Entry>> = HashMap::new();
                    for &id in &self.blocks[b].body {
                        let class = self.class(&effects, id);
                        if class == Effect::Writes {
                            blk_map.clear();
                            continue;
                        }
                        if class != Effect::Reads {
                            continue;
                        }
                        let Some(info) = parse_load(self, id) else {
                            continue;
                        };
                        let is_fixed = fixed.as_ref().is_some_and(|(every, ff)| {
                            let pre_write =
                                no_barriers || !after_write.get(b).copied().unwrap_or(true);
                            self.fixed_read(id, *every, ff, true, pre_write)
                        });
                        let key: Key = (info.handle, info.base, info.shift, info.clamped);
                        let can_use_dom = is_fixed || passes & LOADS != 0;

                        let mut all_lanes_hit: Option<Vec<(u32, u32, bool, bool, u32)>> = None;
                        if can_use_dom
                            && !bad_use[id as usize]
                            && let Some(users) = extract_users.get(&id)
                            && !users.is_empty()
                        {
                            let find_lane = |target_off: u32, list: &[Entry]| -> Option<(u32, bool, u32)> {
                                let cs_hot = passes & CS_HOT != 0;
                                for &(dom_inst, dom_f32, dom_off, dom_lanes) in list {
                                    if target_off < dom_off || (target_off - dom_off) % 4 != 0 {
                                        continue;
                                    }
                                    let dom_lane = (target_off - dom_off) / 4;
                                    if dom_lane >= dom_lanes {
                                        continue;
                                    }
                                    if dom_off == info.offset {
                                        return Some((dom_inst, dom_f32, dom_lane));
                                    }
                                    let bmax = info.base.map_or(0u64, |bv| {
                                        u64::from(self.max_u32_bound_with(bv, 4, cs_hot))
                                    });
                                    let smax = info.shift.map_or(0u64, |sv| {
                                        u64::from(self.max_u32_bound_with(sv, 4, cs_hot))
                                    });
                                    let non_wrap = if info.clamped {
                                        bmax + u64::from(target_off) + smax <= 0x7fff_ffc0
                                    } else if info.shift.is_some() {
                                        bmax + u64::from(target_off) + 3 + smax
                                            <= u64::from(u32::MAX)
                                    } else {
                                        let lo_off = dom_off.min(info.offset);
                                        let hi_end = u64::from(target_off) + 3;
                                        if bmax + hi_end <= u64::from(u32::MAX) {
                                            true
                                        } else if let Some(bv) = info.base {
                                            let tz = (self.known_zeros(bv, 32, 4) as u32)
                                                .trailing_ones();
                                            tz >= 4
                                                && tz < 32
                                                && (u64::from(lo_off) >> tz) == (hi_end >> tz)
                                        } else {
                                            false
                                        }
                                    };
                                    if non_wrap {
                                        return Some((dom_inst, dom_f32, dom_lane));
                                    }
                                }
                                None
                            };

                            let mut resolved = Vec::with_capacity(users.len());
                            let mut ok = true;
                            for &(u, lane) in users {
                                let Some(target_off) = info.offset.checked_add(4 * lane) else {
                                    ok = false;
                                    break;
                                };
                                let mut hit = None;
                                if is_fixed
                                    && let Some(list) = dom_map.get(&key)
                                {
                                    hit = find_lane(target_off, list);
                                }
                                if hit.is_none()
                                    && passes & LOADS != 0
                                    && let Some(list) = blk_map.get(&key)
                                {
                                    hit = find_lane(target_off, list);
                                }
                                if let Some((dom_inst, dom_f32, dom_lane)) = hit
                                    && (dom_f32 == info.is_f32
                                        || (f32_ty.is_some() && i32_ty.is_some()))
                                {
                                    resolved.push((u, dom_inst, info.is_f32, dom_f32, dom_lane));
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                all_lanes_hit = Some(resolved);
                            }
                        }

                        if let Some(resolved) = all_lanes_hit {
                            lane_forwards.extend(resolved);
                            continue;
                        }

                        let entry = (id, info.is_f32, info.offset, info.lanes);
                        if is_fixed {
                            dom_map.entry(key).or_default().push(entry);
                            undo.push(key);
                        } else if passes & LOADS != 0 {
                            blk_map.entry(key).or_default().push(entry);
                        }
                    }
                    steps.push(Step::Leave(mark));
                    for &c in tree.children[b].iter().rev() {
                        steps.push(Step::Enter(c));
                    }
                }
            }
        }

        if lane_forwards.is_empty() {
            return false;
        }

        let mut insert_before: HashMap<u32, u32> = HashMap::new();
        for (u, dom_inst, use_f32, dom_f32, dom_lane) in lane_forwards {
            if use_f32 == dom_f32 {
                self.insts[u as usize].op = Op::Extract(V::Inst(dom_inst), dom_lane);
            } else {
                let dom_ty = if dom_f32 {
                    f32_ty.unwrap()
                } else {
                    i32_ty.unwrap()
                };
                let ext_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: dom_ty,
                    op: Op::Extract(V::Inst(dom_inst), dom_lane),
                });
                self.insts[u as usize].op = Op::Cast(Cast::Bitcast, V::Inst(ext_id));
                insert_before.insert(u, ext_id);
            }
        }
        if !insert_before.is_empty() {
            for blk in &mut self.blocks {
                if blk.body.iter().any(|id| insert_before.contains_key(id)) {
                    let mut out = Vec::with_capacity(blk.body.len() + 4);
                    for &id in &blk.body {
                        if let Some(&ext_id) = insert_before.get(&id) {
                            out.push(ext_id);
                        }
                        out.push(id);
                    }
                    blk.body = out;
                }
            }
        }
        true
    }

    /// [`CS_HOT`]: eliminates `dx.op.waveReadLaneFirst` calls whose operand is
    /// provably identical across every active lane at the call site.
    ///
    /// `graphics` ([`MS_PS_UNIFORM`]): a pixel program, whose waves may hold
    /// helper lanes (which take no part in wave operations) and lanes of
    /// several primitives. Only a value every lane computes the same
    /// wherever it runs (`Uniform::Global`) is folded, and then also as the
    /// operand of `waveReadLaneAt`, `quadReadLaneAt` and `quadOp` (a quad
    /// read of a lane that does not run gives an undefined value, of which
    /// that value is one). Reads of textures at such places are such values
    /// too when nothing in the program writes a buffer or texture.
    ///
    /// `group` ([`MS_PS_UNIFORM`]): `groupId` reads (by their overloaded
    /// name) are uniform as well (a mesh program's wave runs lanes of one
    /// group).
    fn eliminate_uniform_wave_reads(&mut self, graphics: bool, group: bool) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let has_wrlf = self.funcs.iter().any(|f| {
            f.name.starts_with("dx.op.waveReadLaneFirst")
                || (graphics
                    && (f.name.starts_with("dx.op.waveReadLaneAt")
                        || f.name.starts_with("dx.op.quadReadLaneAt")
                        || f.name.starts_with("dx.op.quadOp")))
        });
        if !has_wrlf {
            return false;
        }
        let textures_fixed = graphics && {
            let writes: Vec<bool> = self
                .funcs
                .iter()
                .map(|f| {
                    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                    name.starts_with("textureStore")
                        || name.starts_with("bufferStore")
                        || name.starts_with("rawBufferStore")
                        || name.starts_with("atomic")
                })
                .collect();
            !self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
                matches!(self.insts[i as usize].op, Op::Call(f, _) if writes[f as usize])
                    || matches!(self.insts[i as usize].op, Op::AtomicRmw(..) | Op::CmpXchg(..))
            })
        };

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Uniform {
            None,
            Wave(usize),
            Global,
        }

        let (idom, depth, hdr_loops, order, _preds) = self.natural_loops();
        let n = self.blocks.len();
        let mut rpo_pos = vec![usize::MAX; n];
        for (pos, &b) in order.iter().enumerate() {
            rpo_pos[b] = pos;
        }
        let doms = |a: usize, mut b: usize| -> bool {
            if a == usize::MAX || b == usize::MAX {
                return false;
            }
            while depth[b] > depth[a] {
                b = idom[b];
                if b == usize::MAX {
                    return false;
                }
            }
            a == b
        };

        let mut cfg_reducible = true;
        'red: for &u in &order {
            for &v in successors(self.blocks[u].term).iter() {
                if rpo_pos[v] <= rpo_pos[u] && !doms(v, u) {
                    cfg_reducible = false;
                    break 'red;
                }
            }
        }

        let mut loops_of: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (hdr, members) in hdr_loops.iter().enumerate() {
            for &m in members {
                loops_of[m].push(hdr);
            }
        }
        let loops_subset = |a: usize, b: usize| -> bool {
            let la = &loops_of[a];
            let lb = &loops_of[b];
            la.iter().all(|h| lb.binary_search(h).is_ok())
        };
        let wave_valid_at = |def_b: usize, use_b: usize| -> bool {
            if def_b == use_b {
                return true;
            }
            cfg_reducible && doms(def_b, use_b) && loops_subset(def_b, use_b)
        };

        let every = !self.stores_to_buffers();
        let ff = self.fixed_funcs();
        let no_barriers = !self.has_barriers();
        let after_write = if every || no_barriers {
            Vec::new()
        } else {
            self.blocks_after_buffer_write()
        };

        let is_undef = |m: &Self, v: V| -> bool {
            matches!(v, V::Const(c) if matches!(m.consts[c as usize].1, Const::Undef))
        };

        let mut uniform = vec![Uniform::None; self.insts.len()];
        let val_u = |m: &Self, uniform: &[Uniform], v: V| -> Uniform {
            match v {
                V::Const(c) => {
                    if matches!(m.consts[c as usize].1, Const::Undef) {
                        Uniform::None
                    } else {
                        Uniform::Global
                    }
                }
                V::Global(_) | V::Func(_) => Uniform::Global,
                V::Inst(i) => uniform[i as usize],
            }
        };

        let mut repl: HashMap<u32, V> = HashMap::new();

        for &b in &order {
            let pre_write = no_barriers || !after_write.get(b).copied().unwrap_or(true);
            for &id in &self.blocks[b].body {
                let combine_slice = |m: &Self, uniform: &[Uniform], vals: &[V], skip_undef: bool| -> Uniform {
                    let mut all_global = true;
                    for &v in vals {
                        if skip_undef && is_undef(m, v) {
                            continue;
                        }
                        match val_u(m, uniform, v) {
                            Uniform::Global => {}
                            Uniform::Wave(db) if wave_valid_at(db, b) => {
                                all_global = false;
                            }
                            _ => return Uniform::None,
                        }
                    }
                    if all_global {
                        Uniform::Global
                    } else {
                        Uniform::Wave(b)
                    }
                };

                let u = match &self.insts[id as usize].op {
                    Op::Bin(_, x, y) | Op::Cmp(_, x, y) => {
                        combine_slice(self, &uniform, &[*x, *y], false)
                    }
                    Op::Cast(_, x) | Op::Extract(x, _) => {
                        combine_slice(self, &uniform, &[*x], false)
                    }
                    Op::Select(c, t, f) => combine_slice(self, &uniform, &[*c, *t, *f], false),
                    Op::Gep(_, base, idx) => {
                        let mut vals = Vec::with_capacity(1 + idx.len());
                        vals.push(*base);
                        vals.extend_from_slice(idx);
                        combine_slice(self, &uniform, &vals, false)
                    }
                    Op::Call(f, args) => {
                        let fname = self.funcs[*f as usize].name.as_str();
                        let short = fname.strip_prefix("dx.op.").unwrap_or(fname);
                        // (A wave of a mesh program runs lanes of one group.)
                        if short == "groupId"
                            || short == "waveGetLaneCount"
                            || (group && short == "groupId.i32")
                        {
                            Uniform::Global
                        } else if short.starts_with("waveReadLaneFirst") && args.len() == 2 {
                            let src = args[1];
                            let su = val_u(self, &uniform, src);
                            let can_fold = self.type_of(src) == self.insts[id as usize].ty
                                && match su {
                                    Uniform::Global => true,
                                    Uniform::Wave(db) => !graphics && wave_valid_at(db, b),
                                    Uniform::None => false,
                                };
                            if can_fold {
                                repl.insert(id, src);
                                su
                            } else {
                                Uniform::Wave(b)
                            }
                        } else if graphics
                            && (short.starts_with("waveReadLaneAt")
                                || short.starts_with("quadReadLaneAt")
                                || short.starts_with("quadOp"))
                            && args.len() == 3
                            && self.type_of(args[1]) == self.insts[id as usize].ty
                            && val_u(self, &uniform, args[1]) == Uniform::Global
                        {
                            repl.insert(id, args[1]);
                            Uniform::Global
                        } else if graphics && (short.starts_with("quad") || short.starts_with("wave")) {
                            Uniform::None
                        } else if short.starts_with("waveActive") {
                            Uniform::Wave(b)
                        } else if short.starts_with("waveReadLaneAt") && args.len() == 3 {
                            if combine_slice(self, &uniform, &[args[2]], false) != Uniform::None {
                                Uniform::Wave(b)
                            } else {
                                Uniform::None
                            }
                        } else if short.starts_with("cbufferLoadLegacy")
                            || short == "createHandleFromBinding"
                            || short == "createHandleFromHeap"
                            || short == "annotateHandle"
                            || short.starts_with("getDimensions")
                            || short.starts_with("unary.")
                            || short.starts_with("unaryBits.")
                            || short.starts_with("binary.")
                            || short.starts_with("tertiary.")
                            || short.starts_with("quaternary.")
                            || short.starts_with("isSpecialFloat.")
                            || short == "makeDouble"
                            || short == "splitDouble"
                            || short.starts_with("dot2")
                            || short.starts_with("dot3")
                            || short.starts_with("dot4")
                            || short == "legacyF32ToF16"
                            || short == "legacyF16ToF32"
                        {
                            combine_slice(self, &uniform, &args[1..], false)
                        } else if short.starts_with("rawBufferLoad") && args.len() == 6 {
                            if self.is_readonly_srv(args[1]) {
                                let au = combine_slice(self, &uniform, &[args[1], args[2]], false);
                                if au == Uniform::Global
                                    && (self.is_hoistable_host_table(args[1], true)
                                        || self.fixed_read(id, every, &ff, true, pre_write))
                                {
                                    Uniform::Global
                                } else if au != Uniform::None {
                                    Uniform::Wave(b)
                                } else {
                                    Uniform::None
                                }
                            } else {
                                Uniform::None
                            }
                        } else if short.starts_with("bufferLoad") && args.len() >= 4 {
                            if self.is_readonly_srv(args[1]) {
                                let au =
                                    combine_slice(self, &uniform, &[args[1], args[2], args[3]], true);
                                if au == Uniform::Global
                                    && (self.is_hoistable_host_table(args[1], true)
                                        || self.fixed_read(id, every, &ff, true, pre_write))
                                {
                                    Uniform::Global
                                } else if au != Uniform::None {
                                    Uniform::Wave(b)
                                } else {
                                    Uniform::None
                                }
                            } else {
                                Uniform::None
                            }
                        } else if (short.starts_with("sampleLevel")
                            || short.starts_with("sampleCmpLevelZero")
                            || short.starts_with("textureLoad")
                            || short.starts_with("textureGather"))
                            && args.len() >= 3
                            && self.is_readonly_srv(args[1])
                        {
                            match combine_slice(self, &uniform, &args[1..], true) {
                                Uniform::Global if textures_fixed => Uniform::Global,
                                Uniform::None => Uniform::None,
                                _ => Uniform::Wave(b),
                            }
                        } else {
                            Uniform::None
                        }
                    }
                    _ => Uniform::None,
                };
                uniform[id as usize] = u;
            }
        }

        if repl.is_empty() {
            return false;
        }

        let resolve = |mut v: V| -> V {
            while let V::Inst(i) = v {
                if let Some(&next) = repl.get(&i) {
                    v = next;
                } else {
                    break;
                }
            }
            v
        };

        for blk in &mut self.blocks {
            for &p in &blk.phis {
                map_operands(&mut self.insts[p as usize].op, resolve);
            }
            for &id in &blk.body {
                map_operands(&mut self.insts[id as usize].op, resolve);
            }
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(c), t, f));
            }
            blk.body.retain(|id| !repl.contains_key(id));
        }
        true
    }

    pub(crate) fn float_bits_k(&self, v: V) -> Option<u32> {
        let V::Const(i) = v else { return None };
        let (_, Const::Float(bits)) = &self.consts[i as usize] else {
            return None;
        };
        Some(*bits)
    }

    /// [`FINITE_MUL`]: eliminates or narrows `v_mul_legacy_f32` zero-guards
    /// (`select(a == 0 || b == 0, +0.0, a * b)`) whenever sound float interval
    /// analysis proves `0 * Inf` / `0 * NaN` cannot occur and `-0.0` is either
    /// impossible or unobservable at every use.
    fn simplify_legacy_mul(
        &mut self,
        bit_alg: bool,
        deep_nz: bool,
        guarded_fuse: bool,
        ms_ps_hot: bool,
        cs_hot: bool,
        mesh_pso_opt: bool,
    ) -> bool {
        if self.blocks.is_empty() {
            return false;
        }

        #[derive(Clone, Copy)]
        struct FBound {
            lo: f32,
            hi: f32,
            no_nan: bool,
            /// Guaranteed not to hold the IEEE `-0.0` bit pattern (`0x8000_0000`).
            no_neg_zero: bool,
        }
        impl FBound {
            const UNKNOWN: Self = Self {
                lo: f32::NEG_INFINITY,
                hi: f32::INFINITY,
                no_nan: false,
                no_neg_zero: false,
            };
            fn exact_bits(bits: u32) -> Self {
                let x = f32::from_bits(bits);
                if x.is_nan() {
                    Self {
                        lo: f32::NEG_INFINITY,
                        hi: f32::INFINITY,
                        no_nan: false,
                        no_neg_zero: true,
                    }
                } else {
                    Self {
                        lo: x,
                        hi: x,
                        no_nan: true,
                        no_neg_zero: bits != 0x8000_0000,
                    }
                }
            }
            fn is_finite(self) -> bool {
                self.no_nan && self.lo.is_finite() && self.hi.is_finite()
            }
            fn is_nonzero(self) -> bool {
                // Require normal magnitude (`>= f32::MIN_POSITIVE`) so host FTZ
                // flushing denormals to zero cannot make `fcmp oeq(x, 0.0)` true.
                self.no_nan && (self.lo >= f32::MIN_POSITIVE || self.hi <= -f32::MIN_POSITIVE)
            }
            fn can_be_pos_zero(self) -> bool {
                !self.no_nan || (self.lo <= 0.0 && self.hi >= 0.0)
            }
            fn can_be_neg_zero(self) -> bool {
                !self.no_neg_zero && (!self.no_nan || (self.lo <= 0.0 && self.hi >= 0.0))
            }
            fn can_be_neg(self) -> bool {
                !self.no_nan || self.lo < 0.0 || self.can_be_neg_zero()
            }
            fn can_be_pos(self) -> bool {
                !self.no_nan || self.hi > 0.0 || self.can_be_pos_zero()
            }
            fn join(self, other: Self) -> Self {
                Self {
                    lo: self.lo.min(other.lo),
                    hi: self.hi.max(other.hi),
                    no_nan: self.no_nan && other.no_nan,
                    no_neg_zero: self.no_neg_zero && other.no_neg_zero,
                }
            }
            fn intersect(self, other: Self) -> Self {
                let lo = self.lo.max(other.lo);
                let hi = self.hi.min(other.hi);
                if lo > hi {
                    return self;
                }
                let no_nan = self.no_nan || other.no_nan;
                let no_neg_zero = self.no_neg_zero
                    || other.no_neg_zero
                    || (no_nan && (lo >= f32::MIN_POSITIVE || hi <= -f32::MIN_POSITIVE));
                Self {
                    lo,
                    hi,
                    no_nan,
                    no_neg_zero,
                }
            }
        }

        let f64_to_f32_down = |x: f64| -> f32 {
            let y = x as f32;
            if y.is_finite() && f64::from(y) > x {
                y.next_down()
            } else {
                y
            }
        };
        let f64_to_f32_up = |x: f64| -> f32 {
            let y = x as f32;
            if y.is_finite() && f64::from(y) < x {
                y.next_up()
            } else {
                y
            }
        };
        let nudge_down = |mut x: f32, ulps: u32| -> f32 {
            if x.is_finite() {
                for _ in 0..ulps {
                    x = x.next_down();
                }
            }
            x
        };
        let nudge_up = |mut x: f32, ulps: u32| -> f32 {
            if x.is_finite() {
                for _ in 0..ulps {
                    x = x.next_up();
                }
            }
            x
        };

        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let mut bounds = vec![FBound::UNKNOWN; n_insts];
        let mut computed = vec![false; n_insts];

        // Under `cs_hot`, collect dominating float comparison branch facts
        // (`if (x > k)` / `if (x >= k)` / `if (x < k)` / `if (x <= k)` / `== k`)
        // along single-predecessor branch edges and inherit down the dom tree.
        let mut blk_facts: Vec<Vec<(u32, FBound)>> = if cs_hot {
            vec![Vec::new(); self.blocks.len()]
        } else {
            Vec::new()
        };
        if cs_hot {
            let mut idom = vec![usize::MAX; self.blocks.len()];
            for &b in &tree.order {
                for &c in &tree.children[b] {
                    idom[c] = b;
                }
            }
            for &b in &tree.order {
                if b != 0 && idom[b] != usize::MAX {
                    blk_facts[b] = blk_facts[idom[b]].clone();
                }
                if tree.preds[b].len() == 1 {
                    let p = tree.preds[b][0];
                    if let Some(Term::CondBr(mut cond, t, f)) = self.blocks[p].term
                        && t != f
                    {
                        let mut taken_true = b == t;
                        // Unwrap optional `xor i1 %c, true`.
                        for _ in 0..2 {
                            if let V::Inst(xi) = cond
                                && let Op::Bin(Bin::Xor, a, b2) = self.insts[xi as usize].op
                            {
                                if self.int_k(b2) == Some((1, 1)) {
                                    cond = a;
                                    taken_true = !taken_true;
                                    continue;
                                } else if self.int_k(a) == Some((1, 1)) {
                                    cond = b2;
                                    taken_true = !taken_true;
                                    continue;
                                }
                            }
                            break;
                        }
                        if let V::Inst(ci) = cond
                            && let Op::Cmp(mut cmp_p, lhs, rhs) = self.insts[ci as usize].op
                            && cmp_p <= pred::TRUE
                        {
                            let extracted = if let (V::Inst(vi), Some(kb)) =
                                (lhs, self.float_bits_k(rhs))
                            {
                                Some((vi, cmp_p, f32::from_bits(kb)))
                            } else if let (Some(kb), V::Inst(vi)) =
                                (self.float_bits_k(lhs), rhs)
                            {
                                cmp_p = match cmp_p {
                                    pred::OGT => pred::OLT,
                                    pred::OGE => pred::OLE,
                                    pred::OLT => pred::OGT,
                                    pred::OLE => pred::OGE,
                                    pred::UGT => pred::ULT,
                                    pred::UGE => pred::ULE,
                                    pred::ULT => pred::UGT,
                                    pred::ULE => pred::UGE,
                                    other => other,
                                };
                                Some((vi, cmp_p, f32::from_bits(kb)))
                            } else {
                                None
                            };
                            if let Some((vi, cp, k)) = extracted
                                && k.is_finite()
                            {
                                let fact = match (cp, taken_true) {
                                    (pred::OGT, true) | (pred::ULE, false) => Some(FBound {
                                        lo: k,
                                        hi: f32::INFINITY,
                                        no_nan: true,
                                        no_neg_zero: k >= 0.0,
                                    }),
                                    (pred::OGE, true) | (pred::ULT, false) => Some(FBound {
                                        lo: k,
                                        hi: f32::INFINITY,
                                        no_nan: true,
                                        no_neg_zero: k >= f32::MIN_POSITIVE,
                                    }),
                                    (pred::OLT, true) | (pred::UGE, false) => Some(FBound {
                                        lo: f32::NEG_INFINITY,
                                        hi: k,
                                        no_nan: true,
                                        no_neg_zero: k <= -f32::MIN_POSITIVE,
                                    }),
                                    (pred::OLE, true) | (pred::UGT, false) => Some(FBound {
                                        lo: f32::NEG_INFINITY,
                                        hi: k,
                                        no_nan: true,
                                        no_neg_zero: k <= -f32::MIN_POSITIVE,
                                    }),
                                    (pred::OEQ, true) | (pred::UNE, false) => Some(FBound {
                                        lo: k,
                                        hi: k,
                                        no_nan: true,
                                        no_neg_zero: k != 0.0,
                                    }),
                                    _ => None,
                                };
                                if let Some(fb) = fact {
                                    if let Some(slot) =
                                        blk_facts[b].iter_mut().find(|(id, _)| *id == vi)
                                    {
                                        slot.1 = slot.1.intersect(fb);
                                    } else if blk_facts[b].len() < 16 {
                                        blk_facts[b].push((vi, fb));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let is_float_ty = |m: &Self, ty: Ty| {
            matches!(m.types.get(ty.0 as usize), Some(TypeDef::Float))
        };
        let get_bound = |m: &Self, bounds: &[FBound], v: V| -> FBound {
            match v {
                V::Const(c) => match m.consts.get(c as usize).map(|x| &x.1) {
                    Some(Const::Float(bits)) => FBound::exact_bits(*bits),
                    _ => FBound::UNKNOWN,
                },
                V::Inst(i) => bounds[i as usize],
                _ => FBound::UNKNOWN,
            }
        };
        let get_bound_at = |m: &Self, bounds: &[FBound], blk: usize, v: V| -> FBound {
            let mut bnd = get_bound(m, bounds, v);
            if cs_hot
                && let V::Inst(vi) = v
                && let Some((_, fb)) = blk_facts[blk].iter().find(|(id, _)| *id == vi)
            {
                bnd = bnd.intersect(*fb);
            }
            bnd
        };

        let sq_bound = |a: FBound| -> FBound {
            if a.is_finite() {
                let lo64 = if a.lo <= 0.0 && a.hi >= 0.0 {
                    0.0
                } else {
                    (f64::from(a.lo) * f64::from(a.lo)).min(f64::from(a.hi) * f64::from(a.hi))
                };
                let hi64 =
                    (f64::from(a.lo) * f64::from(a.lo)).max(f64::from(a.hi) * f64::from(a.hi));
                let lo = f64_to_f32_down(lo64).max(0.0);
                let hi = f64_to_f32_up(hi64);
                FBound {
                    lo,
                    hi,
                    no_nan: true,
                    no_neg_zero: true,
                }
            } else {
                FBound {
                    lo: 0.0,
                    hi: f32::INFINITY,
                    no_nan: a.no_nan,
                    no_neg_zero: true,
                }
            }
        };

        let mul_bound = |a: FBound, b: FBound| -> FBound {
            if a.is_finite() && b.is_finite() {
                let corners = [
                    f64::from(a.lo) * f64::from(b.lo),
                    f64::from(a.lo) * f64::from(b.hi),
                    f64::from(a.hi) * f64::from(b.lo),
                    f64::from(a.hi) * f64::from(b.hi),
                ];
                let lo = corners.iter().copied().fold(f64::INFINITY, f64::min) as f32;
                let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
                if lo.is_finite() && hi.is_finite() {
                    let no_neg_zero = lo > 0.0
                        || hi < 0.0
                        || (!a.can_be_neg() && !b.can_be_neg())
                        || (a.hi < 0.0 && b.hi < 0.0);
                    return FBound {
                        lo,
                        hi,
                        no_nan: true,
                        no_neg_zero,
                    };
                }
                return FBound::UNKNOWN;
            }
            if cs_hot && a.no_nan && b.no_nan {
                if a.lo >= f32::MIN_POSITIVE
                    && b.lo >= 0.0
                    && (a.hi.is_finite() || b.lo >= f32::MIN_POSITIVE)
                {
                    let lo = f64_to_f32_down(f64::from(a.lo) * f64::from(b.lo)).max(0.0);
                    return FBound {
                        lo,
                        hi: f32::INFINITY,
                        no_nan: true,
                        no_neg_zero: true,
                    };
                }
                if b.lo >= f32::MIN_POSITIVE
                    && a.lo >= 0.0
                    && (b.hi.is_finite() || a.lo >= f32::MIN_POSITIVE)
                {
                    let lo = f64_to_f32_down(f64::from(a.lo) * f64::from(b.lo)).max(0.0);
                    return FBound {
                        lo,
                        hi: f32::INFINITY,
                        no_nan: true,
                        no_neg_zero: true,
                    };
                }
            }
            FBound::UNKNOWN
        };

        let add_bound = |a: FBound, b: FBound| -> FBound {
            if a.is_finite() && b.is_finite() {
                let lo = (f64::from(a.lo) + f64::from(b.lo)) as f32;
                let hi = (f64::from(a.hi) + f64::from(b.hi)) as f32;
                if lo.is_finite() && hi.is_finite() {
                    // In IEEE 754 round-to-nearest-even, `x + y` is `-0.0` only when
                    // both `x == -0.0` and `y == -0.0`.
                    let no_neg_zero = lo > 0.0 || hi < 0.0 || a.no_neg_zero || b.no_neg_zero;
                    return FBound {
                        lo,
                        hi,
                        no_nan: true,
                        no_neg_zero,
                    };
                }
                return FBound::UNKNOWN;
            }
            if cs_hot && a.no_nan && b.no_nan {
                if a.lo > f32::NEG_INFINITY && b.lo > f32::NEG_INFINITY {
                    let lo = f64_to_f32_down(f64::from(a.lo) + f64::from(b.lo));
                    if lo > f32::NEG_INFINITY {
                        return FBound {
                            lo,
                            hi: f32::INFINITY,
                            no_nan: true,
                            no_neg_zero: lo >= f32::MIN_POSITIVE || a.no_neg_zero || b.no_neg_zero,
                        };
                    }
                }
                if a.hi < f32::INFINITY && b.hi < f32::INFINITY {
                    let hi = f64_to_f32_up(f64::from(a.hi) + f64::from(b.hi));
                    if hi < f32::INFINITY {
                        return FBound {
                            lo: f32::NEG_INFINITY,
                            hi,
                            no_nan: true,
                            no_neg_zero: hi <= -f32::MIN_POSITIVE
                                || a.no_neg_zero
                                || b.no_neg_zero,
                        };
                    }
                }
            }
            FBound::UNKNOWN
        };

        // Recognises `lower.rs::max_min`'s signed-zero fixup:
        // `select(eq(and(or(ia, ib), 0x7fff_ffff), 0), bitcast(and|or(ia, ib)), FMax|FMin(a, b))`,
        // including after `FOLD` simplifies `or(ia, 0) -> ia` and `bitcast(0) -> +0.0`.
        let is_max_min_zero_fixup = |m: &Self, cond: V, t: V, f: V| -> Option<(bool, V, V)> {
            let V::Inst(fi) = f else { return None };
            let Op::Call(ff, ref fargs) = m.insts[fi as usize].op else {
                return None;
            };
            if fargs.len() != 3 || m.funcs[ff as usize].name != "dx.op.binary.f32" {
                return None;
            }
            let is_max = match m.int_k(fargs[0]) {
                Some((_, 35)) => true,
                Some((_, 36)) => false,
                _ => return None,
            };
            let matches_arg = |iv: V, fv: V| -> bool {
                if let (Some((32, ibits)), Some(fbits)) = (m.int_k(iv), m.float_bits_k(fv)) {
                    return ibits as u32 == fbits;
                }
                if let V::Inst(bi) = iv
                    && matches!(m.insts[bi as usize].op, Op::Cast(Cast::Bitcast, src) if src == fv)
                {
                    return true;
                }
                if bit_alg
                    && let V::Inst(fi) = fv
                    && matches!(m.insts[fi as usize].op, Op::Cast(Cast::Bitcast, src) if src == iv)
                {
                    return true;
                }
                if ms_ps_hot
                    && let V::Inst(bi) = iv
                    && let V::Inst(fi) = fv
                {
                    // `and(bitcast(x), 0x7FFF_FFFF)` is bit-identical to `bitcast(FAbs(x))`.
                    if let Op::Bin(Bin::And, a1, a2) = m.insts[bi as usize].op
                        && let Some(src_i) = if m.int_k(a1) == Some((32, 0x7FFF_FFFF)) {
                            Some(a2)
                        } else if m.int_k(a2) == Some((32, 0x7FFF_FFFF)) {
                            Some(a1)
                        } else {
                            None
                        }
                        && let V::Inst(si) = src_i
                        && let Op::Cast(Cast::Bitcast, x) = m.insts[si as usize].op
                        && let Op::Call(cf, ref cargs) = m.insts[fi as usize].op
                        && cargs.len() == 2
                        && m.funcs[cf as usize].name == "dx.op.unary.f32"
                        && m.int_k(cargs[0]) == Some((32, 6))
                        && cargs[1] == x
                    {
                        return true;
                    }
                    // `xor(bitcast(x), 0x8000_0000)` is bit-identical to `bitcast(fsub -0.0, x)`.
                    if let Op::Bin(Bin::Xor, a1, a2) = m.insts[bi as usize].op
                        && let Some(src_i) = if m.int_k(a1) == Some((32, 0x8000_0000)) {
                            Some(a2)
                        } else if m.int_k(a2) == Some((32, 0x8000_0000)) {
                            Some(a1)
                        } else {
                            None
                        }
                        && let V::Inst(si) = src_i
                        && let Op::Cast(Cast::Bitcast, x) = m.insts[si as usize].op
                        && let Op::Bin(Bin::Sub, lhs, rhs) = m.insts[fi as usize].op
                        && m.float_bits_k(lhs) == Some(0x8000_0000)
                        && rhs == x
                    {
                        return true;
                    }
                }
                false
            };
            let t_ok = if !bit_alg {
                match t {
                    V::Inst(ti) => matches!(m.insts[ti as usize].op, Op::Cast(Cast::Bitcast, _)),
                    _ => matches!(m.float_bits_k(t), Some(0 | 0x8000_0000)),
                }
            } else {
                match t {
                    _ if matches!(m.float_bits_k(t), Some(0 | 0x8000_0000)) => true,
                    _ if t == fargs[1] || t == fargs[2] => true,
                    V::Inst(ti) => {
                        if let Op::Cast(Cast::Bitcast, src) = m.insts[ti as usize].op {
                            if let V::Inst(si) = src
                                && let Op::Bin(Bin::And | Bin::Or, x, y) = m.insts[si as usize].op
                            {
                                (matches_arg(x, fargs[1]) && matches_arg(y, fargs[2]))
                                    || (matches_arg(x, fargs[2]) && matches_arg(y, fargs[1]))
                            } else {
                                matches_arg(src, fargs[1]) || matches_arg(src, fargs[2])
                            }
                        } else {
                            false
                        }
                    }
                    _ => false,
                }
            };
            if !t_ok {
                return None;
            }
            let V::Inst(ci) = cond else { return None };
            let Op::Cmp(pred::EQ, lhs, rhs) = m.insts[ci as usize].op else {
                return None;
            };
            let masked = if m.int_k(rhs) == Some((32, 0)) {
                lhs
            } else if m.int_k(lhs) == Some((32, 0)) {
                rhs
            } else {
                return None;
            };
            let V::Inst(mi) = masked else { return None };
            let inner = if let Op::Bin(Bin::And, m1, m2) = m.insts[mi as usize].op {
                if m.int_k(m2) == Some((32, 0x7FFF_FFFF)) {
                    m1
                } else if m.int_k(m1) == Some((32, 0x7FFF_FFFF)) {
                    m2
                } else {
                    return None;
                }
            } else if bit_alg {
                // `BIT_ALG` may have folded away `& 0x7FFF_FFFF` when the sign bit is known 0.
                masked
            } else {
                return None;
            };
            let matched = if let V::Inst(oi) = inner
                && let Op::Bin(Bin::Or, ia, ib) = m.insts[oi as usize].op
            {
                (matches_arg(ia, fargs[1]) && matches_arg(ib, fargs[2]))
                    || (matches_arg(ia, fargs[2]) && matches_arg(ib, fargs[1]))
            } else {
                // `FOLD` collapsed `or(ia, 0)` to `ia` (or `or(ia, ia)` to `ia`).
                (matches_arg(inner, fargs[1])
                    && (m.float_bits_k(fargs[2]) == Some(0) || fargs[1] == fargs[2]))
                    || (matches_arg(inner, fargs[2]) && m.float_bits_k(fargs[1]) == Some(0))
            };
            if matched {
                Some((is_max, fargs[1], fargs[2]))
            } else {
                None
            }
        };

        let fbound_eq = |a: FBound, b: FBound| -> bool {
            a.lo.to_bits() == b.lo.to_bits()
                && a.hi.to_bits() == b.hi.to_bits()
                && a.no_nan == b.no_nan
                && a.no_neg_zero == b.no_neg_zero
        };

        // Pass 1: propagate sound float intervals in RPO (with monotone
        // loop-Phi fixpoint + widening under `MS_PS_HOT`).
        let max_fb_rounds = if ms_ps_hot { 8 } else { 1 };
        let mut fb_converged = false;
        for fb_round in 0..max_fb_rounds {
            let mut fb_changed = false;
            let force_unknown_phis = ms_ps_hot && fb_round + 1 == max_fb_rounds;
            for &b in &tree.order {
                for &p in &self.blocks[b].phis {
                    let ty = self.insts[p as usize].ty;
                    if is_float_ty(self, ty)
                        && let Op::Phi(ref inc) = self.insts[p as usize].op
                        && !inc.is_empty()
                    {
                        if !ms_ps_hot {
                            let mut acc: Option<FBound> = None;
                            let mut all_ready = true;
                            for &(v, pred_b) in inc {
                                if let V::Inst(vi) = v
                                    && !computed[vi as usize]
                                {
                                    all_ready = false;
                                    break;
                                }
                                let vb = get_bound_at(self, &bounds, pred_b, v);
                                acc = Some(match acc {
                                    Some(cur) => cur.join(vb),
                                    None => vb,
                                });
                            }
                            if all_ready && let Some(ab) = acc {
                                bounds[p as usize] = ab;
                            }
                        } else if force_unknown_phis {
                            bounds[p as usize] = FBound::UNKNOWN;
                        } else {
                            let mut acc: Option<FBound> = None;
                            for &(v, pred_b) in inc {
                                if let V::Inst(vi) = v
                                    && !computed[vi as usize]
                                {
                                    continue;
                                }
                                let vb = get_bound_at(self, &bounds, pred_b, v);
                                acc = Some(match acc {
                                    Some(cur) => cur.join(vb),
                                    None => vb,
                                });
                            }
                            if let Some(mut ab) = acc {
                                let old = bounds[p as usize];
                                if computed[p as usize] && !fbound_eq(old, ab) {
                                    if fb_round >= 2 {
                                        // Sound upward widening to guarantee fast convergence
                                        // while preserving sign (`>= 0.0` / `<= 0.0`), `no_nan`,
                                        // and `no_neg_zero`.
                                        let lo = if ab.lo < old.lo {
                                            if ab.lo >= 0.0 { 0.0 } else { f32::NEG_INFINITY }
                                        } else {
                                            old.lo.min(ab.lo)
                                        };
                                        let hi = if ab.hi > old.hi {
                                            if ab.hi <= 0.0 { 0.0 } else { f32::INFINITY }
                                        } else {
                                            old.hi.max(ab.hi)
                                        };
                                        ab = FBound {
                                            lo,
                                            hi,
                                            no_nan: old.no_nan && ab.no_nan,
                                            no_neg_zero: old.no_neg_zero && ab.no_neg_zero,
                                        };
                                    } else {
                                        ab = old.join(ab);
                                    }
                                }
                                if !computed[p as usize] || !fbound_eq(old, ab) {
                                    bounds[p as usize] = ab;
                                    fb_changed = true;
                                }
                            } else if !computed[p as usize] {
                                // Still no ready incoming edge; leave uncomputed for next round.
                                continue;
                            }
                        }
                    }
                    computed[p as usize] = true;
                }
            let cur_blk = b;
            for &i in &self.blocks[cur_blk].body {
                let ty = self.insts[i as usize].ty;
                if is_float_ty(self, ty) {
                    let bnd = match &self.insts[i as usize].op {
                        Op::Cast(Cast::Bitcast, x) if ms_ps_hot => {
                            if self.int_bits(self.type_of(*x)) == Some(32)
                                && (self.known_zeros(*x, 32, 4) & 0x8000_0000) != 0
                            {
                                FBound {
                                    lo: 0.0,
                                    hi: f32::INFINITY,
                                    no_nan: false,
                                    no_neg_zero: true,
                                }
                            } else {
                                FBound::UNKNOWN
                            }
                        }
                        Op::Cast(Cast::UiToFp, x) => match self.int_bits(self.type_of(*x)) {
                            Some(bits) if bits <= 64 => {
                                let hi = if bits == 64 {
                                    u64::MAX as f32
                                } else {
                                    ((1u64 << bits) - 1) as f32
                                };
                                FBound {
                                    lo: 0.0,
                                    hi,
                                    no_nan: true,
                                    no_neg_zero: true,
                                }
                            }
                            _ => FBound::UNKNOWN,
                        },
                        Op::Cast(Cast::SiToFp, x) => match self.int_bits(self.type_of(*x)) {
                            Some(bits) if (1..=64).contains(&bits) => {
                                let (lo, hi) = if bits == 64 {
                                    (i64::MIN as f32, i64::MAX as f32)
                                } else {
                                    (-(1i64 << (bits - 1)) as f32, ((1i64 << (bits - 1)) - 1) as f32)
                                };
                                FBound {
                                    lo,
                                    hi,
                                    no_nan: true,
                                    no_neg_zero: true,
                                }
                            }
                            _ => FBound::UNKNOWN,
                        },
                        Op::Bin(Bin::Add, a, b) => add_bound(
                            get_bound_at(self, &bounds, cur_blk, *a),
                            get_bound_at(self, &bounds, cur_blk, *b),
                        ),
                        Op::Bin(Bin::Sub, a, b) => {
                            let ba = get_bound_at(self, &bounds, cur_blk, *a);
                            let bb = get_bound_at(self, &bounds, cur_blk, *b);
                            if self.float_bits_k(*a) == Some(0x8000_0000) {
                                // Negation: -0.0 - x flips the sign bit of x.
                                FBound {
                                    lo: -bb.hi,
                                    hi: -bb.lo,
                                    no_nan: bb.no_nan,
                                    no_neg_zero: bb.is_nonzero(),
                                }
                            } else {
                                let neg_b = FBound {
                                    lo: -bb.hi,
                                    hi: -bb.lo,
                                    no_nan: bb.no_nan,
                                    no_neg_zero: bb.is_nonzero(),
                                };
                                add_bound(ba, neg_b)
                            }
                        }
                        Op::Bin(Bin::Mul, a, b) => {
                            if cs_hot && a == b {
                                sq_bound(get_bound_at(self, &bounds, cur_blk, *a))
                            } else {
                                mul_bound(
                                    get_bound_at(self, &bounds, cur_blk, *a),
                                    get_bound_at(self, &bounds, cur_blk, *b),
                                )
                            }
                        }
                        Op::Bin(Bin::SDiv, a, b) => {
                            let ba = get_bound_at(self, &bounds, cur_blk, *a);
                            let bb = get_bound_at(self, &bounds, cur_blk, *b);
                            if ba.is_finite()
                                && bb.is_nonzero()
                                && (bb.is_finite() || (cs_hot && bb.no_nan))
                            {
                                let corners = [
                                    f64::from(ba.lo) / f64::from(bb.lo),
                                    f64::from(ba.lo) / f64::from(bb.hi),
                                    f64::from(ba.hi) / f64::from(bb.lo),
                                    f64::from(ba.hi) / f64::from(bb.hi),
                                ];
                                let raw_lo =
                                    corners.iter().copied().fold(f64::INFINITY, f64::min);
                                let raw_hi =
                                    corners.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                                let (lo, hi) = if bb.is_finite() {
                                    (raw_lo as f32, raw_hi as f32)
                                } else {
                                    // Semi-bounded divisor (e.g. `1.0 / FMax(x, eps)`):
                                    // round outward with 4-ULP margin for D3D12 2.5-ULP fdiv,
                                    // without crossing 0.0 when exact quotient cannot change sign.
                                    let mut d_lo = nudge_down(f64_to_f32_down(raw_lo), 4);
                                    if raw_lo >= 0.0 && d_lo < 0.0 {
                                        d_lo = 0.0;
                                    }
                                    let mut d_hi = nudge_up(f64_to_f32_up(raw_hi), 4);
                                    if raw_hi <= 0.0 && d_hi > 0.0 {
                                        d_hi = 0.0;
                                    }
                                    (d_lo, d_hi)
                                };
                                if lo.is_finite() && hi.is_finite() {
                                    let no_neg_zero = lo >= f32::MIN_POSITIVE
                                        || hi <= -f32::MIN_POSITIVE
                                        || (!ba.can_be_neg() && bb.lo >= f32::MIN_POSITIVE)
                                        || (!ba.can_be_pos() && bb.hi <= -f32::MIN_POSITIVE);
                                    FBound {
                                        lo,
                                        hi,
                                        no_nan: true,
                                        no_neg_zero,
                                    }
                                } else {
                                    FBound::UNKNOWN
                                }
                            } else {
                                FBound::UNKNOWN
                            }
                        }
                        Op::Select(cond, t, f) => {
                            if let Some((is_max, a, b)) =
                                is_max_min_zero_fixup(self, *cond, *t, *f)
                            {
                                // `zeros` holds iff both inputs are ±0.0, so the
                                // numeric interval equals `FMax`/`FMin`'s own bound.
                                let mut rb = get_bound_at(self, &bounds, cur_blk, *f);
                                let ba = get_bound_at(self, &bounds, cur_blk, a);
                                let bb = get_bound_at(self, &bounds, cur_blk, b);
                                // `max_min(true, a, b)` avoids `-0.0` if its lower bound is
                                // strictly positive, neither operand can be `-0.0`, or at
                                // least one operand is guaranteed `>= +0.0` (so `max(x, +0.0)`
                                // cannot return `-0.0`, whereas `max(x, -1.0)` can).
                                // `max_min(false, a, b)` produces `-0.0` if either can be `-0.0`.
                                rb.no_neg_zero = if is_max {
                                    rb.lo >= f32::MIN_POSITIVE
                                        || (ba.no_neg_zero && bb.no_neg_zero)
                                        || (ba.no_neg_zero && ba.lo >= 0.0)
                                        || (bb.no_neg_zero && bb.lo >= 0.0)
                                } else {
                                    rb.hi <= -f32::MIN_POSITIVE || (ba.no_neg_zero && bb.no_neg_zero)
                                };
                                rb
                            } else {
                                let joined = get_bound_at(self, &bounds, cur_blk, *t)
                                    .join(get_bound_at(self, &bounds, cur_blk, *f));
                                if cs_hot
                                    && !joined.no_nan
                                    && self.float_bits_k(*t) == Some(0)
                                    && let V::Inst(mi) = *f
                                    && let Op::Bin(Bin::Mul, ma, mb) = self.insts[mi as usize].op
                                {
                                    let ba = get_bound_at(self, &bounds, cur_blk, ma);
                                    let bb = get_bound_at(self, &bounds, cur_blk, mb);
                                    if ba.no_nan && bb.no_nan {
                                        let is_oeq0 = |v: V, x: V| -> bool {
                                            let V::Inst(ci) = v else { return false };
                                            let Op::Cmp(pred::OEQ, c1, c2) =
                                                self.insts[ci as usize].op
                                            else {
                                                return false;
                                            };
                                            (c1 == x
                                                && self
                                                    .float_k(c2)
                                                    .is_some_and(|k| k == 0.0 && !k.is_nan()))
                                                || (c2 == x
                                                    && self
                                                        .float_k(c1)
                                                        .is_some_and(|k| k == 0.0 && !k.is_nan()))
                                        };
                                        let guards = |c: V, x: V| -> bool {
                                            if is_oeq0(c, x) {
                                                return true;
                                            }
                                            if let V::Inst(oi) = c
                                                && let Op::Bin(Bin::Or, o1, o2) =
                                                    self.insts[oi as usize].op
                                            {
                                                return is_oeq0(o1, x) || is_oeq0(o2, x);
                                            }
                                            false
                                        };
                                        let a_safe =
                                            guards(*cond, ma) || bb.is_finite() || ba.is_nonzero();
                                        let b_safe =
                                            guards(*cond, mb) || ba.is_finite() || bb.is_nonzero();
                                        if a_safe && b_safe {
                                            if (ba.lo >= 0.0 && bb.lo >= 0.0)
                                                || (ba.hi <= 0.0 && bb.hi <= 0.0)
                                            {
                                                FBound {
                                                    lo: 0.0,
                                                    hi: f32::INFINITY,
                                                    no_nan: true,
                                                    no_neg_zero: true,
                                                }
                                            } else if (ba.lo >= 0.0 && bb.hi <= 0.0)
                                                || (ba.hi <= 0.0 && bb.lo >= 0.0)
                                            {
                                                FBound {
                                                    lo: f32::NEG_INFINITY,
                                                    hi: 0.0,
                                                    no_nan: true,
                                                    no_neg_zero: false,
                                                }
                                            } else {
                                                FBound {
                                                    lo: f32::NEG_INFINITY,
                                                    hi: f32::INFINITY,
                                                    no_nan: true,
                                                    no_neg_zero: false,
                                                }
                                            }
                                        } else {
                                            joined
                                        }
                                    } else {
                                        joined
                                    }
                                } else {
                                    joined
                                }
                            }
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let op = args.first().and_then(|&v| self.int_k(v)).map(|k| k.1);
                            match (name, op) {
                                // Saturate: always in [+0.0, 1.0], absorbs NaN/Inf.
                                ("dx.op.unary.f32", Some(7)) => FBound {
                                    lo: 0.0,
                                    hi: 1.0,
                                    no_nan: true,
                                    no_neg_zero: true,
                                },
                                // FAbs: clears the sign bit.
                                ("dx.op.unary.f32", Some(6)) if args.len() == 2 => {
                                    let a = get_bound_at(self, &bounds, cur_blk, args[1]);
                                    if !a.no_nan {
                                        FBound {
                                            lo: f32::NEG_INFINITY,
                                            hi: f32::INFINITY,
                                            no_nan: false,
                                            no_neg_zero: true,
                                        }
                                    } else if a.lo >= 0.0 {
                                        FBound {
                                            no_neg_zero: true,
                                            ..a
                                        }
                                    } else if a.hi <= 0.0 {
                                        FBound {
                                            lo: -a.hi,
                                            hi: -a.lo,
                                            no_nan: true,
                                            no_neg_zero: true,
                                        }
                                    } else {
                                        FBound {
                                            lo: 0.0,
                                            hi: (-a.lo).max(a.hi),
                                            no_nan: true,
                                            no_neg_zero: true,
                                        }
                                    }
                                }
                                // Cos / Sin of finite input: [-1, 1]
                                ("dx.op.unary.f32", Some(12 | 13)) if args.len() == 2 => {
                                    if get_bound_at(self, &bounds, cur_blk, args[1]).is_finite() {
                                        FBound {
                                            lo: -1.0,
                                            hi: 1.0,
                                            no_nan: true,
                                            no_neg_zero: false,
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                // Exp (2^x): strictly positive (or +0.0 on underflow)
                                ("dx.op.unary.f32", Some(21)) if args.len() == 2 => {
                                    let a = get_bound_at(self, &bounds, cur_blk, args[1]);
                                    if a.is_finite() && a.hi <= 126.0 {
                                        let lo = a.lo.exp2();
                                        let hi = a.hi.exp2();
                                        if lo.is_finite() && hi.is_finite() {
                                            FBound {
                                                lo,
                                                hi,
                                                no_nan: true,
                                                no_neg_zero: true,
                                            }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else if cs_hot && a.no_nan && a.hi <= 126.0 {
                                        let hi = nudge_up(
                                            f64_to_f32_up(f64::from(a.hi).exp2()),
                                            4,
                                        );
                                        if hi.is_finite() {
                                            FBound {
                                                lo: 0.0,
                                                hi,
                                                no_nan: true,
                                                no_neg_zero: true,
                                            }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                // Frc (fract) of finite input: [+0.0, 1.0]
                                ("dx.op.unary.f32", Some(22)) if args.len() == 2 => {
                                    if get_bound_at(self, &bounds, cur_blk, args[1]).is_finite() {
                                        FBound {
                                            lo: 0.0,
                                            hi: 1.0,
                                            no_nan: true,
                                            no_neg_zero: true,
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                // Log2 of strictly positive input
                                ("dx.op.unary.f32", Some(23)) if args.len() == 2 => {
                                    let a = get_bound_at(self, &bounds, cur_blk, args[1]);
                                    if a.is_finite() && a.lo > 0.0 {
                                        FBound {
                                            lo: a.lo.log2(),
                                            hi: a.hi.log2(),
                                            no_nan: true,
                                            no_neg_zero: true,
                                        }
                                    } else if cs_hot && a.no_nan && a.lo >= f32::MIN_POSITIVE {
                                        let lo = nudge_down(
                                            f64_to_f32_down(f64::from(a.lo).log2()),
                                            4,
                                        );
                                        FBound {
                                            lo,
                                            hi: f32::INFINITY,
                                            no_nan: true,
                                            no_neg_zero: true,
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                // Sqrt of non-negative input
                                ("dx.op.unary.f32", Some(24)) if args.len() == 2 => {
                                    let a = get_bound_at(self, &bounds, cur_blk, args[1]);
                                    if a.is_finite() && a.lo >= 0.0 {
                                        FBound {
                                            lo: a.lo.sqrt(),
                                            hi: a.hi.sqrt(),
                                            no_nan: true,
                                            no_neg_zero: a.no_neg_zero,
                                        }
                                    } else if cs_hot && a.no_nan && a.lo >= 0.0 {
                                        let lo = f64_to_f32_down(f64::from(a.lo).sqrt()).max(0.0);
                                        FBound {
                                            lo,
                                            hi: f32::INFINITY,
                                            no_nan: true,
                                            no_neg_zero: a.no_neg_zero || lo >= f32::MIN_POSITIVE,
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                // Rsqrt of strictly positive input (semi-bounded `[eps, +inf]` -> finite `[0, rsqrt(eps)]`)
                                ("dx.op.unary.f32", Some(25)) if args.len() == 2 => {
                                    let a = get_bound_at(self, &bounds, cur_blk, args[1]);
                                    if a.is_finite() && a.lo > 0.0 {
                                        let lo = 1.0 / a.hi.sqrt();
                                        let hi = 1.0 / a.lo.sqrt();
                                        if lo.is_finite() && hi.is_finite() {
                                            FBound {
                                                lo,
                                                hi,
                                                no_nan: true,
                                                no_neg_zero: true,
                                            }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else if cs_hot && a.no_nan && a.lo >= f32::MIN_POSITIVE {
                                        let hi = nudge_up(
                                            f64_to_f32_up(1.0 / f64::from(a.lo).sqrt()),
                                            4,
                                        );
                                        if hi.is_finite() {
                                            FBound {
                                                lo: 0.0,
                                                hi,
                                                no_nan: true,
                                                no_neg_zero: true,
                                            }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                // Rounding ops preserve finiteness.
                                ("dx.op.unary.f32", Some(code @ 26..=29)) if args.len() == 2 => {
                                    let a = get_bound_at(self, &bounds, cur_blk, args[1]);
                                    if a.is_finite() {
                                        let lo = a.lo.floor();
                                        let hi = a.hi.ceil();
                                        if lo.is_finite() && hi.is_finite() {
                                            // `Round_ne` (26), `Round_pi` (28, ceil) and `Round_z`
                                            // (29, trunc) map inputs in `(-1, 0)` to `-0.0`; only
                                            // `Round_ni` (27, floor) preserves `no_neg_zero` for
                                            // negative inputs.
                                            let no_neg_zero = lo >= f32::MIN_POSITIVE
                                                || hi <= -f32::MIN_POSITIVE
                                                || (a.no_neg_zero && (code == 27 || a.lo >= 0.0));
                                            FBound {
                                                lo,
                                                hi,
                                                no_nan: true,
                                                no_neg_zero,
                                            }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                // FMax (IEEE maxNum: skips NaN if other arg is non-NaN)
                                ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                    let a = get_bound_at(self, &bounds, cur_blk, args[1]);
                                    let b = get_bound_at(self, &bounds, cur_blk, args[2]);
                                    let no_nan = a.no_nan || b.no_nan;
                                    let lo = match (a.no_nan, b.no_nan) {
                                        (true, true) => a.lo.max(b.lo),
                                        (true, false) => a.lo,
                                        (false, true) => b.lo,
                                        (false, false) => f32::NEG_INFINITY,
                                    };
                                    let hi = a.hi.max(b.hi);
                                    let no_neg_zero = lo > 0.0 || (a.no_neg_zero && b.no_neg_zero);
                                    FBound {
                                        lo,
                                        hi,
                                        no_nan,
                                        no_neg_zero,
                                    }
                                }
                                // FMin (IEEE minNum: skips NaN if other arg is non-NaN)
                                ("dx.op.binary.f32", Some(36)) if args.len() == 3 => {
                                    let a = get_bound_at(self, &bounds, cur_blk, args[1]);
                                    let b = get_bound_at(self, &bounds, cur_blk, args[2]);
                                    let no_nan = a.no_nan || b.no_nan;
                                    let hi = match (a.no_nan, b.no_nan) {
                                        (true, true) => a.hi.min(b.hi),
                                        (true, false) => a.hi,
                                        (false, true) => b.hi,
                                        (false, false) => f32::INFINITY,
                                    };
                                    let lo = a.lo.min(b.lo);
                                    let no_neg_zero = hi < 0.0 || (a.no_neg_zero && b.no_neg_zero);
                                    FBound {
                                        lo,
                                        hi,
                                        no_nan,
                                        no_neg_zero,
                                    }
                                }
                                // FMad(a, b, c)
                                ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                    let a = get_bound_at(self, &bounds, cur_blk, args[1]);
                                    let b = get_bound_at(self, &bounds, cur_blk, args[2]);
                                    let c = get_bound_at(self, &bounds, cur_blk, args[3]);
                                    let prod = if cs_hot && args[1] == args[2] {
                                        sq_bound(a)
                                    } else {
                                        mul_bound(a, b)
                                    };
                                    add_bound(prod, c)
                                }
                                _ => FBound::UNKNOWN,
                            }
                        }
                        _ => FBound::UNKNOWN,
                    };
                    if !ms_ps_hot {
                        bounds[i as usize] = bnd;
                    } else if !computed[i as usize] || !fbound_eq(bounds[i as usize], bnd) {
                        bounds[i as usize] = bnd;
                        fb_changed = true;
                    }
                }
                computed[i as usize] = true;
            }
            }
            if !fb_changed {
                fb_converged = true;
                break;
            }
        }
        let _ = fb_converged;

        // Pass 2: track downstream sink properties for each f32 instruction:
        // - `all_nan_zero_sink`: every use maps NaN, -0.0 and +0.0 identically
        //   (`Saturate(v)` or `FMax(v, k)` where `k > 0.0` is finite).
        // - `all_neg_zero_insensitive`: every use produces bit-identical output
        //   for `-0.0` and `+0.0` (so eliminating a guard only needs NaN safety).
        let mut has_use = vec![false; n_insts];
        let mut all_nan_zero_sink = vec![true; n_insts];
        let mut all_neg_zero_insensitive = vec![true; n_insts];
        // With `bit_alg`, collect float instruction uses so we can run a sound
        // least-fixpoint backward propagation of `-0.0`-insensitivity.
        let mut users: Vec<Vec<u32>> = if bit_alg {
            vec![Vec::new(); n_insts]
        } else {
            Vec::new()
        };
        let mut cond_used = if bit_alg {
            vec![false; n_insts]
        } else {
            Vec::new()
        };
        // Helper: matches `fcmp oeq float x, 0.0` (either operand order), returns `x`.
        let is_zero_f32 = |m: &Self, v: V| -> bool {
            m.float_k(v).is_some_and(|k| k == 0.0 && !k.is_nan())
        };
        let oeq_zero_of = |m: &Self, v: V| -> Option<V> {
            let V::Inst(ci) = v else { return None };
            let Op::Cmp(p, x, y) = m.insts[ci as usize].op else {
                return None;
            };
            if p != pred::OEQ {
                return None;
            }
            if is_zero_f32(m, y) {
                Some(x)
            } else if is_zero_f32(m, x) {
                Some(y)
            } else {
                None
            }
        };
        let cond_implies_zero = |m: &Self, cond: V, target: V| -> bool {
            if oeq_zero_of(m, cond) == Some(target) {
                return true;
            }
            if let V::Inst(oi) = cond
                && let Op::Bin(Bin::Or, c1, c2) = m.insts[oi as usize].op
            {
                return oeq_zero_of(m, c1) == Some(target) || oeq_zero_of(m, c2) == Some(target);
            }
            false
        };
        let use_is_nz_insensitive = |m: &Self, target: u32, user: u32, nz: &[bool], users_map: &[Vec<u32>]| -> (bool, bool) {
            let op = &m.insts[user as usize].op;
            match op {
                Op::Phi(_) => (false, bit_alg && nz[user as usize]),
                // Float comparisons treat -0.0 and +0.0 identically.
                Op::Cmp(p, _, _) if *p <= pred::TRUE => (false, true),
                // Integer truncation conversions treat -0.0 and +0.0 both as 0.
                Op::Cast(Cast::FpToSi | Cast::FpToUi, _) if bit_alg => (false, true),
                // Select preserves `-0.0` vs `+0.0` in its chosen arm.
                Op::Select(cond, _, _) if bit_alg && *cond != V::Inst(target) => {
                    (false, nz[user as usize])
                }
                // IEEE 754 RNE: `(-0.0) + c == (+0.0) + c` iff `c != -0.0`;
                // if `c == -0.0`, result differs only by `-0.0` vs `+0.0`.
                Op::Bin(Bin::Add, x, y) if is_float_ty(m, m.insts[user as usize].ty) => {
                    let other = if *x == V::Inst(target) {
                        Some(*y)
                    } else if *y == V::Inst(target) {
                        Some(*x)
                    } else {
                        None
                    };
                    let direct = other.is_some_and(|o| {
                        o != V::Inst(target) && get_bound(m, &bounds, o).no_neg_zero
                    });
                    (false, direct || (bit_alg && nz[user as usize]))
                }
                // `(-0.0) - c == (+0.0) - c` iff `c != +0.0`; `c - (-0.0) == c - (+0.0)`
                // iff `c != -0.0`; otherwise result differs only by `-0.0` vs `+0.0`.
                Op::Bin(Bin::Sub, x, y) if is_float_ty(m, m.insts[user as usize].ty) => {
                    let direct = if *x == V::Inst(target) && *y != V::Inst(target) {
                        get_bound(m, &bounds, *y).is_nonzero()
                    } else if *y == V::Inst(target) && *x != V::Inst(target) {
                        get_bound(m, &bounds, *x).no_neg_zero
                    } else {
                        false
                    };
                    (false, direct || (bit_alg && nz[user as usize]))
                }
                // `(±0.0) * y` differs only by `-0.0` vs `+0.0` (or both are NaN),
                // and when every user of `fmul` is a `v_mul_legacy_f32` zero-guard
                // checking `target == 0.0`, `±0.0` is always replaced by `+0.0`.
                Op::Bin(Bin::Mul, x, y)
                    if bit_alg && is_float_ty(m, m.insts[user as usize].ty) =>
                {
                    let is_operand = *x == V::Inst(target) || *y == V::Inst(target);
                    let guarded = deep_nz
                        && is_operand
                        && !users_map.is_empty()
                        && !users_map[user as usize].is_empty()
                        && users_map[user as usize].iter().all(|&sel_u| {
                            matches!(
                                m.insts[sel_u as usize].op,
                                Op::Select(c, t_v, f_v)
                                    if f_v == V::Inst(user)
                                        && m.float_bits_k(t_v) == Some(0)
                                        && cond_implies_zero(m, c, V::Inst(target))
                            )
                        });
                    let ok = if guarded {
                        true
                    } else if guarded_fuse && *x == V::Inst(target) && *y == V::Inst(target) {
                        // `(±0.0) * (±0.0) == +0.0` unconditionally.
                        true
                    } else if !nz[user as usize] {
                        false
                    } else if deep_nz && is_operand {
                        true
                    } else if *x == V::Inst(target) && *y == V::Inst(target) {
                        true
                    } else if *x == V::Inst(target) {
                        get_bound(m, &bounds, *y).is_finite()
                    } else if *y == V::Inst(target) {
                        get_bound(m, &bounds, *x).is_finite()
                    } else {
                        false
                    };
                    (false, ok)
                }
                Op::Bin(Bin::SDiv, x, y)
                    if guarded_fuse && is_float_ty(m, m.insts[user as usize].ty) =>
                {
                    // `(±0.0) / y` differs only by `±0.0` (or both are NaN).
                    (
                        false,
                        *x == V::Inst(target) && *y != V::Inst(target) && nz[user as usize],
                    )
                }
                Op::Call(f, args) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    let code = args.first().and_then(|&v| m.int_k(v)).map(|k| k.1);
                    match (name, code) {
                        // Saturate: maps NaN, -0.0 and +0.0 to +0.0.
                        ("dx.op.unary.f32", Some(7)) if args.len() == 2 => {
                            let mk = args[1] == V::Inst(target);
                            (mk, mk)
                        }
                        // FAbs, Cos, Exp (and Log2 when guarded_fuse): identical on -0.0 and +0.0.
                        ("dx.op.unary.f32", Some(6 | 12 | 21)) if args.len() == 2 => {
                            (false, args[1] == V::Inst(target))
                        }
                        ("dx.op.unary.f32", Some(23)) if guarded_fuse && args.len() == 2 => {
                            (false, args[1] == V::Inst(target))
                        }
                        // Sin, Sqrt, Round/Floor/Ceil/Trunc: map ±0.0 to ±0.0.
                        ("dx.op.unary.f32", Some(13 | 24 | 26 | 27 | 28 | 29))
                            if bit_alg && args.len() == 2 =>
                        {
                            (false, args[1] == V::Inst(target) && nz[user as usize])
                        }
                        // Cross-lane value reads forward the exact float bits.
                        ("dx.op.waveReadLaneAt.f32", Some(117))
                        | ("dx.op.waveReadLaneFirst.f32", Some(118))
                            if guarded_fuse && args.len() >= 2 =>
                        {
                            (false, args[1] == V::Inst(target) && nz[user as usize])
                        }
                        ("dx.op.quadReadLaneAt.f32", Some(122))
                        | ("dx.op.quadOp.f32", Some(123))
                            if mesh_pso_opt && args.len() >= 2 =>
                        {
                            (false, args[1] == V::Inst(target) && nz[user as usize])
                        }
                        // FMax(v, k) with strictly positive finite k (or positive interval):
                        // maps NaN, -0.0 and +0.0 all to k. Also for `k >= +0.0` (no_nan)
                        // when `nz[user]` holds, NaN/+0.0/-0.0 all collapse indistinguishably.
                        ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                            let other = if args[1] == V::Inst(target) {
                                Some(args[2])
                            } else if args[2] == V::Inst(target) {
                                Some(args[1])
                            } else {
                                None
                            };
                            let pos = other.is_some_and(|o| {
                                m.float_k(o).is_some_and(|k| k.is_finite() && k > 0.0)
                                    || (guarded_fuse && {
                                        let ob = get_bound(m, &bounds, o);
                                        ob.no_nan && ob.lo >= f32::MIN_POSITIVE
                                    })
                            });
                            let nonneg_sink = cs_hot
                                && bit_alg
                                && nz[user as usize]
                                && other.is_some_and(|o| {
                                    let ob = get_bound(m, &bounds, o);
                                    ob.no_nan && ob.lo >= 0.0
                                });
                            (pos || nonneg_sink, pos || nonneg_sink || (bit_alg && nz[user as usize]))
                        }
                        // FMin(v, k) with strictly negative interval maps NaN/-0.0/+0.0 to k;
                        // also for `k <= 0.0` (no_nan) when `nz[user]` holds.
                        ("dx.op.binary.f32", Some(36)) if bit_alg && args.len() == 3 => {
                            let other = if args[1] == V::Inst(target) {
                                Some(args[2])
                            } else if args[2] == V::Inst(target) {
                                Some(args[1])
                            } else {
                                None
                            };
                            let neg = guarded_fuse
                                && other.is_some_and(|o| {
                                    let ob = get_bound(m, &bounds, o);
                                    ob.no_nan && ob.hi <= -f32::MIN_POSITIVE
                                });
                            let nonpos_sink = cs_hot
                                && nz[user as usize]
                                && other.is_some_and(|o| {
                                    let ob = get_bound(m, &bounds, o);
                                    ob.no_nan && ob.hi <= 0.0
                                });
                            (neg || nonpos_sink, neg || nonpos_sink || nz[user as usize])
                        }
                        // FMad(a, b, c)
                        ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                            let mut ok = args[3] == V::Inst(target)
                                && args[1] != V::Inst(target)
                                && args[2] != V::Inst(target)
                                && mul_bound(
                                    get_bound(m, &bounds, args[1]),
                                    get_bound(m, &bounds, args[2]),
                                )
                                .no_neg_zero;
                            if bit_alg && !ok {
                                let c_no_nz = get_bound(m, &bounds, args[3]).no_neg_zero;
                                let c_or_nz = c_no_nz || nz[user as usize];
                                let a_hit = args[1] == V::Inst(target);
                                let b_hit = args[2] == V::Inst(target);
                                let c_hit = args[3] == V::Inst(target);
                                if c_hit && !a_hit && !b_hit {
                                    ok = nz[user as usize];
                                } else if a_hit && !b_hit && !c_hit {
                                    ok = (deep_nz || get_bound(m, &bounds, args[2]).is_finite())
                                        && c_or_nz;
                                } else if b_hit && !a_hit && !c_hit {
                                    ok = (deep_nz || get_bound(m, &bounds, args[1]).is_finite())
                                        && c_or_nz;
                                } else if a_hit && b_hit && !c_hit {
                                    // (±0.0) * (±0.0) == +0.0 regardless of sign!
                                    ok = true;
                                }
                            }
                            (false, ok)
                        }
                        _ => (false, false),
                    }
                }
                _ => (false, false),
            }
        };

        let empty_nz: &[bool] = &[];
        let empty_users: &[Vec<u32>] = &[];
        let init_nz = vec![false; n_insts];
        let base_nz = if bit_alg { &init_nz[..] } else { empty_nz };

        for b in 0..self.blocks.len() {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                        all_nan_zero_sink[s as usize] = false;
                        all_neg_zero_insensitive[s as usize] = false;
                        if bit_alg && is_float_ty(self, self.insts[s as usize].ty) {
                            users[s as usize].push(p);
                        }
                    }
                });
            }
            for &j in &self.blocks[b].body {
                let op = &self.insts[j as usize].op;
                for_each_operand(op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                        let (nan_sink, nz_insens) =
                            use_is_nz_insensitive(self, s, j, base_nz, empty_users);
                        if !nan_sink {
                            all_nan_zero_sink[s as usize] = false;
                        }
                        if !nz_insens {
                            all_neg_zero_insensitive[s as usize] = false;
                        }
                        if bit_alg && is_float_ty(self, self.insts[s as usize].ty) {
                            users[s as usize].push(j);
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = self.blocks[b].term {
                has_use[s as usize] = true;
                all_nan_zero_sink[s as usize] = false;
                all_neg_zero_insensitive[s as usize] = false;
                if bit_alg {
                    cond_used[s as usize] = true;
                }
            }
        }

        if bit_alg {
            // Least-fixpoint backward propagation of `-0.0`-insensitivity.
            let mut nz = vec![false; n_insts];
            for i in 0..n_insts {
                if has_use[i] && all_neg_zero_insensitive[i] {
                    nz[i] = true;
                }
            }
            for _ in 0..12 {
                let mut prog = false;
                for &b in tree.order.iter().rev() {
                    for &s in self.blocks[b].body.iter().rev().chain(self.blocks[b].phis.iter()) {
                        let su = s as usize;
                        if nz[su] || cond_used[su] || users[su].is_empty() {
                            continue;
                        }
                        if users[su]
                            .iter()
                            .all(|&u| use_is_nz_insensitive(self, s, u, &nz, &users).1)
                        {
                            nz[su] = true;
                            prog = true;
                        }
                    }
                }
                if !prog {
                    break;
                }
            }
            for i in 0..n_insts {
                if nz[i] {
                    all_neg_zero_insensitive[i] = true;
                }
                if cs_hot
                    && has_use[i]
                    && !all_nan_zero_sink[i]
                    && !cond_used[i]
                    && !users[i].is_empty()
                    && users[i]
                        .iter()
                        .all(|&u| use_is_nz_insensitive(self, i as u32, u, &nz, &users).0)
                {
                    all_nan_zero_sink[i] = true;
                }
            }
        }

        // Pass 3: simplify or eliminate provably redundant legacy_mul guards.
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;
        let false_i1 = if cs_hot && self.ty_i1.is_some() {
            Some(self.bool(false))
        } else {
            None
        };

        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                // Fold `is_nan_f32(x)` = `iugt(and(bitcast(x), 0x7FFF_FFFF), 0x7F80_0000)` -> false
                // whenever float bounds prove `x` cannot be NaN.
                if let Some(fv) = false_i1
                    && let Op::Cmp(cmp_p, lhs, rhs) = self.insts[i as usize].op
                    && let Some(abs_v) = if cmp_p == pred::IUGT
                        && self.int_k(rhs) == Some((32, 0x7F80_0000))
                    {
                        Some(lhs)
                    } else if cmp_p == pred::IULT && self.int_k(lhs) == Some((32, 0x7F80_0000)) {
                        Some(rhs)
                    } else {
                        None
                    }
                    && let V::Inst(ai) = abs_v
                    && let Op::Bin(Bin::And, a1, a2) = self.insts[ai as usize].op
                    && let Some(bc_v) = if self.int_k(a2) == Some((32, 0x7FFF_FFFF)) {
                        Some(a1)
                    } else if self.int_k(a1) == Some((32, 0x7FFF_FFFF)) {
                        Some(a2)
                    } else {
                        None
                    }
                    && let V::Inst(bi) = bc_v
                    && let Op::Cast(Cast::Bitcast, src_f) = self.insts[bi as usize].op
                    && is_float_ty(self, self.type_of(src_f))
                    && get_bound_at(self, &bounds, b, src_f).no_nan
                {
                    repl[i as usize] = Some(fv);
                    changed = true;
                    continue;
                }
                if cs_hot
                    && let Op::Call(f, ref args) = self.insts[i as usize].op
                    && args.len() == 3
                    && self.funcs[f as usize].name == "dx.op.binary.f32"
                    && matches!(self.int_k(args[0]), Some((32, 35 | 36)))
                    && args[1] == args[2]
                {
                    let x = args[1];
                    let bx = get_bound_at(self, &bounds, b, x);
                    if bx.no_nan || (has_use[i as usize] && all_nan_zero_sink[i as usize]) {
                        repl[i as usize] = Some(x);
                        changed = true;
                        continue;
                    }
                }
                let Op::Select(cond, t_v, f_v) = self.insts[i as usize].op else {
                    continue;
                };
                if !is_float_ty(self, self.insts[i as usize].ty) {
                    continue;
                }
                // With `BIT_ALG`, drop `lower.rs::max_min`'s signed-zero fixup
                // whenever `FMax`/`FMin` already matches bit-for-bit or every
                // downstream use is `-0.0`-insensitive.
                if bit_alg
                    && let Some((_, a, b_op)) = is_max_min_zero_fixup(self, cond, t_v, f_v)
                {
                    let ba = get_bound_at(self, &bounds, b, a);
                    let bb = get_bound_at(self, &bounds, b, b_op);
                    let nz_ok = has_use[i as usize] && all_neg_zero_insensitive[i as usize];
                    let both_no_neg_zero = if ms_ps_hot {
                        // `cond` triggers iff both `a` and `b` are `±0.0`.
                        // When neither can be `-0.0`, `cond` implies `a == +0.0 && b == +0.0`,
                        // where `FMax/FMin(+0.0, +0.0) == +0.0` bit-identically (even if
                        // `a` or `b` could otherwise be NaN or negative, in which case `cond` is false).
                        ba.no_neg_zero && bb.no_neg_zero
                    } else {
                        ba.no_nan
                            && bb.no_nan
                            && ba.no_neg_zero
                            && bb.no_neg_zero
                            && ba.lo >= 0.0
                            && bb.lo >= 0.0
                    };
                    if a == b_op || nz_ok || ba.is_nonzero() || bb.is_nonzero() || both_no_neg_zero {
                        repl[i as usize] = Some(f_v);
                        changed = true;
                        continue;
                    }
                }
                // Only match `select(cond, +0.0, a * b)`.
                if self.float_bits_k(t_v) != Some(0) {
                    continue;
                }
                let V::Inst(mi) = f_v else { continue };
                let Op::Bin(Bin::Mul, a, b_op) = self.insts[mi as usize].op else {
                    continue;
                };

                enum GuardKind {
                    Both(V, V),   // (cmp_a, cmp_b)
                    SingleA,      // cond == oeq(a, 0)
                    SingleB,      // cond == oeq(b_op, 0)
                    OtherAndA(V), // cond == or(other, oeq(a, 0))
                    OtherAndB(V), // cond == or(other, oeq(b_op, 0))
                }
                let guard = if let Some(x) = oeq_zero_of(self, cond) {
                    if x == a {
                        Some(GuardKind::SingleA)
                    } else if x == b_op {
                        Some(GuardKind::SingleB)
                    } else {
                        None
                    }
                } else if let V::Inst(oi) = cond
                    && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                {
                    match (oeq_zero_of(self, c1), oeq_zero_of(self, c2)) {
                        (Some(x1), Some(x2)) if x1 == a && x2 == b_op => {
                            Some(GuardKind::Both(c1, c2))
                        }
                        (Some(x1), Some(x2)) if x1 == b_op && x2 == a => {
                            Some(GuardKind::Both(c2, c1))
                        }
                        (Some(x1), _) if mesh_pso_opt && x1 == a => {
                            Some(GuardKind::OtherAndA(c2))
                        }
                        (Some(x1), _) if mesh_pso_opt && x1 == b_op => {
                            Some(GuardKind::OtherAndB(c2))
                        }
                        (_, Some(x2)) if mesh_pso_opt && x2 == a => {
                            Some(GuardKind::OtherAndA(c1))
                        }
                        (_, Some(x2)) if mesh_pso_opt && x2 == b_op => {
                            Some(GuardKind::OtherAndB(c1))
                        }
                        _ => None,
                    }
                } else {
                    None
                };

                let Some(guard) = guard else { continue };

                let ba = get_bound_at(self, &bounds, b, a);
                let bb = get_bound_at(self, &bounds, b, b_op);

                // Can `a == 0` produce a different result from `a * b`?
                // (Either `b` may be Inf/NaN -> `NaN != +0.0`, or `a * b` may be `-0.0`
                // while a downstream user can observe `-0.0` vs `+0.0`.)
                // When `a == b_op`, `(±0.0) * (±0.0) == +0.0` unconditionally (neither
                // `0 * Inf`/`0 * NaN` nor `-0.0` is possible).
                let nz_ok = has_use[i as usize] && all_neg_zero_insensitive[i as usize];
                let a_zero_neg_zero =
                    !nz_ok && ((ba.can_be_pos_zero() && bb.can_be_neg()) || (ba.can_be_neg_zero() && bb.can_be_pos()));
                let b_zero_neg_zero =
                    !nz_ok && ((bb.can_be_pos_zero() && ba.can_be_neg()) || (bb.can_be_neg_zero() && ba.can_be_pos()));

                let same_op = cs_hot && a == b_op;
                let a_zero_danger = !same_op && !ba.is_nonzero() && (!bb.is_finite() || a_zero_neg_zero);
                let b_zero_danger = !same_op && !bb.is_nonzero() && (!ba.is_finite() || b_zero_neg_zero);
                let sink_safe = has_use[i as usize] && all_nan_zero_sink[i as usize];

                match guard {
                    GuardKind::OtherAndA(other) => {
                        if sink_safe || !a_zero_danger {
                            let new_op = if let V::Inst(xi) = other
                                && let Op::Bin(Bin::Xor, x1, x2) = self.insts[xi as usize].op
                            {
                                if self.int_k(x2) == Some((1, 1)) {
                                    Op::Select(x1, f_v, t_v)
                                } else if self.int_k(x1) == Some((1, 1)) {
                                    Op::Select(x2, f_v, t_v)
                                } else {
                                    Op::Select(other, t_v, f_v)
                                }
                            } else {
                                Op::Select(other, t_v, f_v)
                            };
                            self.insts[i as usize].op = new_op;
                            changed = true;
                        }
                    }
                    GuardKind::OtherAndB(other) => {
                        if sink_safe || !b_zero_danger {
                            let new_op = if let V::Inst(xi) = other
                                && let Op::Bin(Bin::Xor, x1, x2) = self.insts[xi as usize].op
                            {
                                if self.int_k(x2) == Some((1, 1)) {
                                    Op::Select(x1, f_v, t_v)
                                } else if self.int_k(x1) == Some((1, 1)) {
                                    Op::Select(x2, f_v, t_v)
                                } else {
                                    Op::Select(other, t_v, f_v)
                                }
                            } else {
                                Op::Select(other, t_v, f_v)
                            };
                            self.insts[i as usize].op = new_op;
                            changed = true;
                        }
                    }
                    _ => {
                        let fully_safe = sink_safe
                            || (!a_zero_danger && !b_zero_danger)
                            || matches!(guard, GuardKind::SingleA) && !a_zero_danger
                            || matches!(guard, GuardKind::SingleB) && !b_zero_danger;

                        if fully_safe {
                            repl[i as usize] = Some(f_v);
                            changed = true;
                        } else if let GuardKind::Both(cmp_a, cmp_b) = guard {
                            if !a_zero_danger {
                                self.insts[i as usize].op = Op::Select(cmp_b, t_v, f_v);
                                changed = true;
                            } else if !b_zero_danger {
                                self.insts[i as usize].op = Op::Select(cmp_a, t_v, f_v);
                                changed = true;
                            }
                        }
                    }
                }
            }
        }

        if changed && repl.iter().any(Option::is_some) {
            for b in 0..self.blocks.len() {
                for &p in &self.blocks[b].phis {
                    map_operands(&mut self.insts[p as usize].op, |v| resolve(&repl, v));
                }
                for &i in &self.blocks[b].body {
                    map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
                self.blocks[b]
                    .body
                    .retain(|&i| repl[i as usize].is_none());
            }
        }

        changed
    }

    /// [`CS_HOT`]: folds zero-comparisons on `dx.op.unaryBits.i32(31)` (`Countbits`):
    /// - `Countbits(x) == 0` / `!= 0` -> `x == 0` / `!= 0`
    /// - `(Countbits(a) + Countbits(b)) == 0` / `!= 0` -> `(a | b) == 0` / `!= 0`
    /// (Since `0 <= Countbits <= 32`, `Countbits(a) + Countbits(b) <= 64` never wraps.)
    fn fold_countbits_zero_cmps(&mut self) -> bool {
        let has_cb = self
            .funcs
            .iter()
            .any(|f| f.name == "dx.op.unaryBits.i32");
        if !has_cb {
            return false;
        }
        let Some(i32_ty) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let zero = self.i32(0);

        let cb_arg = |m: &Self, v: V| -> Option<V> {
            let V::Inst(ci) = v else { return None };
            let Op::Call(f, ref args) = m.insts[ci as usize].op else {
                return None;
            };
            if args.len() == 2
                && m.funcs[f as usize].name == "dx.op.unaryBits.i32"
                && m.int_k(args[0]) == Some((32, 31))
            {
                Some(args[1])
            } else {
                None
            }
        };

        let mut changed = false;
        for b in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut out = Vec::with_capacity(body.len());
            for id in body {
                let rewrite = if let Op::Cmp(p, lhs, rhs) = self.insts[id as usize].op {
                    let norm = if self.int_k(rhs) == Some((32, 0)) {
                        match p {
                            pred::EQ | pred::IULE => Some((lhs, pred::EQ)),
                            pred::NE | pred::IUGT => Some((lhs, pred::NE)),
                            _ => None,
                        }
                    } else if self.int_k(lhs) == Some((32, 0)) {
                        match p {
                            pred::EQ | pred::IUGE => Some((rhs, pred::EQ)),
                            pred::NE | pred::IULT => Some((rhs, pred::NE)),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if let Some((val, cmp_p)) = norm {
                        if let Some(x) = cb_arg(self, val) {
                            Some((None, cmp_p, x))
                        } else if let V::Inst(ai) = val
                            && let Op::Bin(Bin::Add | Bin::Or, x, y) = self.insts[ai as usize].op
                            && let (Some(a), Some(b2)) = (cb_arg(self, x), cb_arg(self, y))
                        {
                            Some((Some((a, b2)), cmp_p, V::Inst(0)))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((pair, cmp_p, single)) = rewrite {
                    let target_v = if let Some((a, b2)) = pair {
                        let or_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i32_ty,
                            op: Op::Bin(Bin::Or, a, b2),
                        });
                        out.push(or_id);
                        V::Inst(or_id)
                    } else {
                        single
                    };
                    self.insts[id as usize].op = Op::Cmp(cmp_p, target_v, zero);
                    changed = true;
                }
                out.push(id);
            }
            self.blocks[b].body = out;
        }
        changed
    }

    /// [`CS_HOT`]: eliminates provably redundant TGSM-only (`mode == 9`)
    /// `dx.op.barrier` calls created by wave64→wave32 LDS exchanges:
    /// 1. Trailing load-only barrier (`B1 -> loads(R) -> B2(9)`) when every
    ///    forward path from `B2` reaches `ret` or another `barrier(>=9)` before
    ///    any store/atomic overlapping `R` or any UAV write.
    /// 2. Leading barrier before disjoint LDS stores (`B1(9) -> stores(W) -> B2`)
    ///    when every backward path from `B1` reaches entry or another `barrier(>=9)`
    ///    before any LDS load/store/atomic overlapping `W` or any UAV write.
    fn eliminate_redundant_tgsm_barriers(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let has_bar = self.funcs.iter().any(|f| f.name == "dx.op.barrier");
        if !has_bar {
            return false;
        }

        let n = self.blocks.len();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in 0..n {
            for &s in successors(self.blocks[b].term).iter() {
                if s < n && !preds[s].contains(&b) {
                    preds[s].push(b);
                }
            }
        }

        let bar_mode = |m: &Self, id: u32| -> Option<u32> {
            let Op::Call(f, ref args) = m.insts[id as usize].op else {
                return None;
            };
            if m.funcs[f as usize].name == "dx.op.barrier"
                && args.len() == 2
                && let Some((_, mode)) = m.int_k(args[1])
            {
                Some(mode as u32)
            } else {
                None
            }
        };

        let is_uav_write_or_atomic = |m: &Self, id: u32| -> bool {
            let Op::Call(f, _) = m.insts[id as usize].op else {
                return false;
            };
            let name = m.funcs[f as usize].name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            short.starts_with("rawBufferStore")
                || short.starts_with("bufferStore")
                || short.starts_with("textureStore")
                || short.starts_with("atomic")
                || short == "discard"
        };

        let lds_range = |m: &Self, ptr: V| -> (u32, u32) {
            let V::Inst(gi) = ptr else {
                return (0, u32::MAX);
            };
            let Op::Gep(_, base, ref indices) = m.insts[gi as usize].op else {
                return (0, u32::MAX);
            };
            if !matches!(base, V::Global(_))
                || indices.len() != 2
                || m.int_k(indices[0]) != Some((32, 0))
            {
                return (0, u32::MAX);
            }
            let idx = indices[1];
            if let Some((_, k)) = m.int_k(idx) {
                return (k as u32, k as u32);
            }
            if let V::Inst(ai) = idx
                && let Op::Bin(Bin::Add, x, y) = m.insts[ai as usize].op
            {
                let (base_k, var_v) = if let Some((_, k)) = m.int_k(x) {
                    (Some(k as u32), y)
                } else if let Some((_, k)) = m.int_k(y) {
                    (Some(k as u32), x)
                } else {
                    (None, x)
                };
                if let Some(k) = base_k {
                    let mx = m.max_u32_bound_with(var_v, 5, true);
                    if let Some(hi) = k.checked_add(mx) {
                        return (k, hi);
                    }
                }
            }
            let mx = m.max_u32_bound_with(idx, 5, true);
            (0, mx)
        };

        let overlaps = |a: (u32, u32), b: (u32, u32)| -> bool { a.0 <= b.1 && b.0 <= a.1 };
        let any_overlap =
            |r: (u32, u32), list: &[(u32, u32)]| -> bool { list.iter().any(|&x| overlaps(r, x)) };

        // Delete one provably redundant barrier at a time so each subsequent proof
        // sees the exact post-deletion barrier set (never self-invalidating).
        let mut any_changed = false;
        loop {
            let mut deleted_one = false;
            'blocks: for b in 0..n {
                let len = self.blocks[b].body.len();
                let bar_positions: Vec<(usize, u32)> = self.blocks[b]
                    .body
                    .iter()
                    .enumerate()
                    .filter_map(|(pos, &id)| bar_mode(self, id).map(|m| (pos, m)))
                    .collect();
                if bar_positions.len() < 2 {
                    continue;
                }
                for pair in bar_positions.windows(2) {
                    let (p1, m1) = pair[0];
                    let (p2, m2) = pair[1];
                    let mut read_ranges: Vec<(u32, u32)> = Vec::new();
                    let mut write_ranges: Vec<(u32, u32)> = Vec::new();
                    let mut has_atomic = false;
                    let mut has_uav = false;
                    for &id in &self.blocks[b].body[p1 + 1..p2] {
                        match self.insts[id as usize].op {
                            Op::Load(ptr) => read_ranges.push(lds_range(self, ptr)),
                            Op::Store(ptr, _) => write_ranges.push(lds_range(self, ptr)),
                            Op::AtomicRmw(_, _, _) | Op::CmpXchg(_, _, _) => has_atomic = true,
                            _ if is_uav_write_or_atomic(self, id) => has_uav = true,
                            _ => {}
                        }
                    }
                    if has_atomic || has_uav {
                        continue;
                    }

                    // Rule 1: trailing load-only TGSM barrier `B2` (mode == 9).
                    if (m1 & 9) == 9 && m2 == 9 && write_ranges.is_empty() {
                        let mut safe = true;
                        let mut visited = vec![false; n];
                        let mut work: Vec<(usize, usize)> = vec![(b, p2 + 1)];
                        while let Some((cur, start_pos)) = work.pop() {
                            let mut hit_bar = false;
                            for &id in &self.blocks[cur].body[start_pos..] {
                                if let Some(mm) = bar_mode(self, id)
                                    && (mm & 9) == 9
                                {
                                    hit_bar = true;
                                    break;
                                }
                                if is_uav_write_or_atomic(self, id) {
                                    safe = false;
                                    break;
                                }
                                match self.insts[id as usize].op {
                                    Op::Store(ptr, _)
                                    | Op::AtomicRmw(_, ptr, _)
                                    | Op::CmpXchg(ptr, _, _) => {
                                        if any_overlap(lds_range(self, ptr), &read_ranges) {
                                            safe = false;
                                            break;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            if !safe {
                                break;
                            }
                            if hit_bar {
                                continue;
                            }
                            for &s in successors(self.blocks[cur].term).iter() {
                                if s < n && !visited[s] {
                                    visited[s] = true;
                                    work.push((s, 0));
                                }
                            }
                        }
                        if safe {
                            self.blocks[b].body.remove(p2);
                            deleted_one = true;
                            any_changed = true;
                            break 'blocks;
                        }
                    }

                    // Rule 2: leading TGSM barrier `B1` (mode == 9) before disjoint LDS stores.
                    if m1 == 9 && (m2 & 9) == 9 && read_ranges.is_empty() {
                        let mut safe = true;
                        let mut visited = vec![false; n];
                        let mut work: Vec<(usize, usize)> = vec![(b, p1)];
                        while let Some((cur, end_pos)) = work.pop() {
                            let mut hit_bar = false;
                            for &id in self.blocks[cur].body[..end_pos].iter().rev() {
                                if let Some(mm) = bar_mode(self, id)
                                    && (mm & 9) == 9
                                {
                                    hit_bar = true;
                                    break;
                                }
                                if is_uav_write_or_atomic(self, id) {
                                    safe = false;
                                    break;
                                }
                                match self.insts[id as usize].op {
                                    Op::Load(ptr)
                                    | Op::Store(ptr, _)
                                    | Op::AtomicRmw(_, ptr, _)
                                    | Op::CmpXchg(ptr, _, _) => {
                                        if any_overlap(lds_range(self, ptr), &write_ranges) {
                                            safe = false;
                                            break;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            if !safe {
                                break;
                            }
                            if hit_bar || cur == 0 {
                                continue;
                            }
                            for &p in &preds[cur] {
                                if !visited[p] {
                                    visited[p] = true;
                                    work.push((p, self.blocks[p].body.len()));
                                }
                            }
                        }
                        if safe {
                            self.blocks[b].body.remove(p1);
                            deleted_one = true;
                            any_changed = true;
                            break 'blocks;
                        }
                    }
                }
                let _ = len;
            }
            if !deleted_one {
                break;
            }
        }
        any_changed
    }

    /// Merges adjacent `dx.op.barrier` calls within a basic block when no
    /// memory operation or non-pure call occurs between them, OR-ing their
    /// barrier mode flags.
    fn merge_adjacent_barriers(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut out = Vec::with_capacity(body.len());
            let mut last_bar: Option<(u32, u32)> = None;
            for idx in body {
                let op = &self.insts[idx as usize].op;
                if let Op::Call(f, args) = op
                    && self.funcs[*f as usize].name == "dx.op.barrier"
                    && args.len() == 2
                    && let Some((_, mode)) = self.int_k(args[1])
                {
                    let mode = mode as u32;
                    if let Some((prev_idx, prev_mode)) = last_bar {
                        let merged = prev_mode | mode;
                        if merged != prev_mode {
                            let new_mode = self.i32(merged);
                            if let Op::Call(_, prev_args) = &mut self.insts[prev_idx as usize].op {
                                prev_args[1] = new_mode;
                            }
                        }
                        last_bar = Some((prev_idx, merged));
                        changed = true;
                        continue;
                    }
                    last_bar = Some((idx, mode));
                    out.push(idx);
                    continue;
                }
                let breaks = match op {
                    Op::Load(_) | Op::Store(_, _) | Op::AtomicRmw(_, _, _) | Op::CmpXchg(_, _, _) => {
                        true
                    }
                    Op::Call(f, _) => effects[*f as usize] != Effect::Pure,
                    _ => false,
                };
                if breaks {
                    last_bar = None;
                }
                out.push(idx);
            }
            self.blocks[b].body = out;
        }
        changed
    }

    /// [`CS_HOT`]: sinks pure, non-trapping instructions (including `urem`/`udiv`
    /// with a non-zero constant divisor) from a conditional-branch block into a
    /// single-predecessor successor when every use of the instruction lies inside
    /// that successor. Avoids executing cold-path math (such as `urem _, 4095`
    /// for VA page-fault logging) on the hot branch.
    fn sink_single_branch(&mut self) -> bool {
        let n_blocks = self.blocks.len();
        if n_blocks < 2 {
            return false;
        }
        let effects = self.effects_with_lane_id(true, true);
        let tree = self.dominator_tree();
        let mut pred_count = vec![0u32; n_blocks];
        pred_count[0] = 1;
        for blk in &self.blocks {
            match blk.term {
                Some(Term::Br(s)) => pred_count[s] += 1,
                Some(Term::CondBr(_, t, f)) => {
                    pred_count[t] += 1;
                    pred_count[f] += 1;
                }
                _ => {}
            }
        }
        let mut total_uses = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        total_uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                total_uses[c as usize] += 1;
            }
        }
        let mut changed = false;
        for &b in &tree.order {
            let Some(Term::CondBr(cond, t, f)) = self.blocks[b].term else {
                continue;
            };
            if t == f || self.blocks[b].body.is_empty() {
                continue;
            }
            for target in [t, f] {
                if pred_count[target] != 1 {
                    continue;
                }
                let mut uses_in_target: FxHashMap<u32, u32> = FxHashMap::default();
                for &id in &self.blocks[target].body {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(u) = v {
                            *uses_in_target.entry(u).or_insert(0) += 1;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), _, _)) = self.blocks[target].term {
                    *uses_in_target.entry(c).or_insert(0) += 1;
                }
                let succs: [Option<usize>; 2] = match self.blocks[target].term {
                    Some(Term::Br(s)) => [Some(s), None],
                    Some(Term::CondBr(_, st, sf)) => [Some(st), (sf != st).then_some(sf)],
                    _ => [None, None],
                };
                for succ in succs.into_iter().flatten() {
                    for &p in &self.blocks[succ].phis {
                        if let Op::Phi(ref incoming) = self.insts[p as usize].op {
                            for &(v, from) in incoming {
                                if from == target
                                    && let V::Inst(u) = v
                                {
                                    *uses_in_target.entry(u).or_insert(0) += 1;
                                }
                            }
                        }
                    }
                }
                let mut sunk: Vec<u32> = Vec::new();
                let mut kept: Vec<u32> = Vec::with_capacity(self.blocks[b].body.len());
                for &id in self.blocks[b].body.iter().rev() {
                    let sinkable = V::Inst(id) != cond
                        && total_uses[id as usize] > 0
                        && uses_in_target.get(&id).copied().unwrap_or(0) == total_uses[id as usize]
                        && match &self.insts[id as usize].op {
                            Op::Bin(op, _, rhs) => {
                                if self.int_bits(self.insts[id as usize].ty).is_some()
                                    && matches!(op, Bin::UDiv | Bin::URem)
                                {
                                    self.int_k(*rhs).is_some_and(|(_, d)| d != 0)
                                } else if self.int_bits(self.insts[id as usize].ty).is_some()
                                    && matches!(op, Bin::SDiv)
                                {
                                    false
                                } else {
                                    true
                                }
                            }
                            Op::Cast(..)
                            | Op::Cmp(..)
                            | Op::Select(..)
                            | Op::Extract(..)
                            | Op::Gep(..) => true,
                            Op::Call(cf, _) => effects[*cf as usize] == Effect::Pure,
                            _ => false,
                        };
                    if sinkable {
                        sunk.push(id);
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(u) = v {
                                *uses_in_target.entry(u).or_insert(0) += 1;
                            }
                        });
                    } else {
                        kept.push(id);
                    }
                }
                if !sunk.is_empty() {
                    kept.reverse();
                    self.blocks[b].body = kept;
                    sunk.reverse();
                    sunk.extend(std::mem::take(&mut self.blocks[target].body));
                    self.blocks[target].body = sunk;
                    changed = true;
                }
            }
        }
        changed
    }

    /// Coalesces independent intra-block Wave64-to-Wave32 half-wave exchanges
    /// into single-barrier batches and ping-pong double-buffers their LDS
    /// scratch slots across a uniform 1-bit `phase`, eliminating trailing
    /// release barriers.
    pub(crate) fn optimize_wave_exchanges(
        &mut self,
        lds: V,
        lds_dwords: &mut u32,
        num_waves: u32,
        wave_idx: V,
        pair_anchor: u32,
        sites: &[ExchangeSite],
    ) -> bool {
        if self.blocks.is_empty() || sites.is_empty() || *lds_dwords >= 8192 {
            return false;
        }
        let num_waves = num_waves.max(1);
        let reached = self.reached();
        let n_blocks = self.blocks.len();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        for b in 0..n_blocks {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                if s < n_blocks && reached[s] && !preds[s].contains(&b) {
                    preds[s].push(b);
                }
            }
        }
        let avail = 8192u32.saturating_sub(*lds_dwords);
        let can_pingpong = preds[0].is_empty() && avail >= 4 * num_waves;
        let denom = if can_pingpong {
            4 * num_waves
        } else {
            2 * num_waves
        };
        let max_batch = (avail / denom).clamp(1, 16) as usize;
        if !can_pingpong && max_batch <= 1 {
            return false;
        }

        let effects = self.effects();
        let is_wave_read = |name: &str| -> bool {
            name.starts_with("dx.op.waveActiveBallot")
                || name.starts_with("dx.op.waveAnyTrue")
                || name.starts_with("dx.op.waveAllTrue")
                || name.starts_with("dx.op.waveReadLaneFirst")
                || name.starts_with("dx.op.waveReadLaneAt")
                || name.starts_with("dx.op.waveActiveOp")
                || name.starts_with("dx.op.waveActiveBit")
                || name.starts_with("dx.op.wavePrefixOp")
                || name == "dx.op.waveGetLaneIndex"
                || name == "dx.op.waveIsFirstLane"
                || name == "dx.op.waveGetLaneCount"
        };

        // Group valid contiguous sites by reachable block.
        let mut by_block: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for (si, s) in sites.iter().enumerate() {
            if s.block < n_blocks && reached[s.block] {
                by_block.entry(s.block).or_default().push(si);
            }
        }
        if by_block.is_empty() {
            return false;
        }

        enum BlockItem {
            Inst(u32),
            Batch(Vec<usize>),
        }

        let mut plans: FxHashMap<usize, Vec<BlockItem>> = FxHashMap::default();
        let mut max_used_width = 0usize;
        let mut any_saved = false;

        for (&b, block_sites) in &by_block {
            let body = &self.blocks[b].body;
            let mut start_to_site: FxHashMap<u32, usize> = FxHashMap::default();
            for &si in block_sites {
                start_to_site.insert(sites[si].half, si);
            }

            // Parse body into segments (Regular inst or contiguous 11-inst ExchangeSite).
            enum Seg {
                Reg(u32),
                Exch(usize),
            }
            let mut segs: Vec<Seg> = Vec::with_capacity(body.len());
            let mut k = 0usize;
            while k < body.len() {
                if let Some(&si) = start_to_site.get(&body[k]) {
                    let s = &sites[si];
                    let expected = [
                        s.half, s.index, s.ptr_st, s.store, s.bar_mid, s.k1, s.p0, s.p1, s.lo,
                        s.hi, s.bar_end,
                    ];
                    if k + expected.len() <= body.len()
                        && body[k..k + expected.len()] == expected
                    {
                        segs.push(Seg::Exch(si));
                        k += expected.len();
                        continue;
                    }
                }
                segs.push(Seg::Reg(body[k]));
                k += 1;
            }

            let mut out: Vec<BlockItem> = Vec::with_capacity(segs.len());
            let mut cur_batch: Vec<usize> = Vec::new();
            let mut tainted: HashSet<u32> = HashSet::new();
            let mut pre_insts: Vec<u32> = Vec::new();
            let mut post_insts: Vec<u32> = Vec::new();
            let mut pend_pre: Vec<u32> = Vec::new();
            let mut pend_post: Vec<u32> = Vec::new();
            let mut pend_raw: Vec<u32> = Vec::new();

            let flush = |out: &mut Vec<BlockItem>,
                         cur_batch: &mut Vec<usize>,
                         tainted: &mut HashSet<u32>,
                         pre_insts: &mut Vec<u32>,
                         post_insts: &mut Vec<u32>,
                         pend_pre: &mut Vec<u32>,
                         pend_post: &mut Vec<u32>,
                         pend_raw: &mut Vec<u32>,
                         max_used_width: &mut usize,
                         any_saved: &mut bool| {
                if cur_batch.is_empty() {
                    return;
                }
                *max_used_width = (*max_used_width).max(cur_batch.len());
                if cur_batch.len() > 1 {
                    *any_saved = true;
                }
                for i in pre_insts.drain(..) {
                    out.push(BlockItem::Inst(i));
                }
                out.push(BlockItem::Batch(std::mem::take(cur_batch)));
                for i in post_insts.drain(..) {
                    out.push(BlockItem::Inst(i));
                }
                for i in pend_raw.drain(..) {
                    out.push(BlockItem::Inst(i));
                }
                pend_pre.clear();
                pend_post.clear();
                tainted.clear();
            };

            for seg in segs {
                match seg {
                    Seg::Exch(si) => {
                        let s = &sites[si];
                        let mine_tainted = matches!(s.mine, V::Inst(m) if tainted.contains(&m));
                        if !cur_batch.is_empty() && !mine_tainted && cur_batch.len() < max_batch {
                            pre_insts.append(&mut pend_pre);
                            post_insts.append(&mut pend_post);
                            pend_raw.clear();
                            cur_batch.push(si);
                            tainted.insert(s.lo);
                            tainted.insert(s.hi);
                        } else {
                            flush(
                                &mut out,
                                &mut cur_batch,
                                &mut tainted,
                                &mut pre_insts,
                                &mut post_insts,
                                &mut pend_pre,
                                &mut pend_post,
                                &mut pend_raw,
                                &mut max_used_width,
                                &mut any_saved,
                            );
                            cur_batch.push(si);
                            tainted.insert(s.lo);
                            tainted.insert(s.hi);
                        }
                    }
                    Seg::Reg(idx) => {
                        if cur_batch.is_empty() {
                            out.push(BlockItem::Inst(idx));
                            continue;
                        }
                        let op = &self.insts[idx as usize].op;
                        let must_flush = match op {
                            Op::Load(_)
                            | Op::Store(_, _)
                            | Op::AtomicRmw(_, _, _)
                            | Op::CmpXchg(_, _, _) => true,
                            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                            _ => false,
                        };
                        if must_flush {
                            flush(
                                &mut out,
                                &mut cur_batch,
                                &mut tainted,
                                &mut pre_insts,
                                &mut post_insts,
                                &mut pend_pre,
                                &mut pend_post,
                                &mut pend_raw,
                                &mut max_used_width,
                                &mut any_saved,
                            );
                            out.push(BlockItem::Inst(idx));
                            continue;
                        }
                        let hoistable = match op {
                            Op::Bin(_, _, _)
                            | Op::Cmp(_, _, _)
                            | Op::Select(_, _, _)
                            | Op::Cast(_, _)
                            | Op::Extract(_, _)
                            | Op::Gep(_, _, _) => true,
                            Op::Call(f, _) => {
                                let fname = self.funcs[*f as usize].name.as_str();
                                effects[*f as usize] == Effect::Pure
                                    || is_wave_read(fname)
                                    || fname.starts_with("dx.op.cbufferLoad")
                            }
                            _ => false,
                        };
                        let mut reads_tainted = false;
                        for_each_operand(op, |v| {
                            if let V::Inst(u) = v
                                && tainted.contains(&u)
                            {
                                reads_tainted = true;
                            }
                        });
                        pend_raw.push(idx);
                        if hoistable && !reads_tainted {
                            pend_pre.push(idx);
                        } else {
                            pend_post.push(idx);
                            tainted.insert(idx);
                        }
                    }
                }
            }
            flush(
                &mut out,
                &mut cur_batch,
                &mut tainted,
                &mut pre_insts,
                &mut post_insts,
                &mut pend_pre,
                &mut pend_post,
                &mut pend_raw,
                &mut max_used_width,
                &mut any_saved,
            );
            plans.insert(b, out);
        }

        if max_used_width == 0 || (!can_pingpong && !any_saved) {
            return false;
        }

        // Allocate fresh LDS scratch strictly past existing LDS allocations.
        let wave_stride = 2 * (max_used_width as u32);
        let bank_dwords = wave_stride * num_waves;
        let new_base = *lds_dwords;
        let needed = if can_pingpong {
            2 * bank_dwords
        } else {
            bank_dwords
        };
        if new_base + needed > 8192 {
            return false;
        }
        *lds_dwords += needed;
        self.grow_global_array(lds, *lds_dwords);

        let i32t = self.int(32);
        let boolt = self.int(1);
        let bool_false = self.bool(false);
        let bool_true = self.bool(true);
        let one_i32 = self.i32(1);
        let bank_k = self.i32(bank_dwords);

        let push_raw = |m: &mut Self, ty: Ty, op: Op| -> u32 {
            let id = m.insts.len() as u32;
            m.insts.push(Inst { ty, op });
            id
        };

        // Compute `batch_pair = new_base + wave_idx * wave_stride` and
        // `batch_pair_bank1 = batch_pair + bank_dwords` in block 0 right after
        // `pair_anchor` so they dominate every exchange in the module.
        let (batch_pair, batch_pair_bank1) = if num_waves == 1 {
            (self.i32(new_base), self.i32(new_base + bank_dwords))
        } else {
            let mut extra = Vec::new();
            let scaled = if wave_stride.is_power_of_two() {
                let sh = self.i32(wave_stride.trailing_zeros());
                let id = push_raw(self, i32t, Op::Bin(Bin::Shl, wave_idx, sh));
                extra.push(id);
                V::Inst(id)
            } else {
                let ws = self.i32(wave_stride);
                let id = push_raw(self, i32t, Op::Bin(Bin::Mul, wave_idx, ws));
                extra.push(id);
                V::Inst(id)
            };
            let base_v = self.i32(new_base);
            let id0 = push_raw(self, i32t, Op::Bin(Bin::Add, base_v, scaled));
            extra.push(id0);
            let bp1 = if can_pingpong {
                let id1 = push_raw(self, i32t, Op::Bin(Bin::Add, V::Inst(id0), bank_k));
                extra.push(id1);
                V::Inst(id1)
            } else {
                V::Inst(id0)
            };
            if let Some(plan0) = plans.get_mut(&0) {
                if let Some(pos) = plan0
                    .iter()
                    .position(|it| matches!(it, BlockItem::Inst(x) if *x == pair_anchor))
                {
                    let tail = plan0.split_off(pos + 1);
                    for id in extra {
                        plan0.push(BlockItem::Inst(id));
                    }
                    plan0.extend(tail);
                } else {
                    let tail = std::mem::take(plan0);
                    for id in extra {
                        plan0.push(BlockItem::Inst(id));
                    }
                    plan0.extend(tail);
                }
            } else {
                let body0 = &mut self.blocks[0].body;
                if let Some(pos) = body0.iter().position(|&x| x == pair_anchor) {
                    body0.splice(pos + 1..pos + 1, extra);
                } else {
                    body0.splice(0..0, extra);
                }
            }
            (V::Inst(id0), bp1)
        };

        let tree = self.dominator_tree();
        let mut phase_phi: Vec<Option<V>> = vec![None; n_blocks];
        let mut phase_out: Vec<V> = vec![bool_false; n_blocks];
        if can_pingpong {
            for &b in &tree.order {
                if b != 0 && (preds[b].len() >= 2 || preds[b].contains(&b)) {
                    let p = self.phi(b, boolt);
                    phase_phi[b] = Some(p);
                }
            }
        }

        for &b in &tree.order {
            let mut phase = if !can_pingpong || b == 0 {
                bool_false
            } else if let Some(p) = phase_phi[b] {
                p
            } else {
                phase_out[preds[b][0]]
            };

            if let Some(plan) = plans.remove(&b) {
                let mut new_body = Vec::with_capacity(self.blocks[b].body.len() + 16);
                for item in plan {
                    match item {
                        BlockItem::Inst(id) => new_body.push(id),
                        BlockItem::Batch(batch_sites) => {
                            let bank_base = if !can_pingpong || phase == bool_false {
                                batch_pair
                            } else if phase == bool_true {
                                batch_pair_bank1
                            } else {
                                let id = push_raw(
                                    self,
                                    i32t,
                                    Op::Select(phase, batch_pair_bank1, batch_pair),
                                );
                                new_body.push(id);
                                V::Inst(id)
                            };

                            let mut slot_bases: Vec<V> = Vec::with_capacity(batch_sites.len());
                            for (slot_idx, &si) in batch_sites.iter().enumerate() {
                                let s = &sites[si];
                                let sb = if slot_idx == 0 {
                                    bank_base
                                } else {
                                    let off = self.i32((slot_idx as u32) * 2);
                                    let id =
                                        push_raw(self, i32t, Op::Bin(Bin::Add, bank_base, off));
                                    new_body.push(id);
                                    V::Inst(id)
                                };
                                slot_bases.push(sb);
                                self.insts[s.index as usize].op =
                                    Op::Bin(Bin::Add, sb, V::Inst(s.half));
                                new_body.push(s.half);
                                new_body.push(s.index);
                                new_body.push(s.ptr_st);
                                new_body.push(s.store);
                            }

                            // Single shared midpoint barrier for the entire batch.
                            new_body.push(sites[batch_sites[0]].bar_mid);

                            for (slot_idx, &si) in batch_sites.iter().enumerate() {
                                let s = &sites[si];
                                let sb = slot_bases[slot_idx];
                                self.insts[s.k1 as usize].op = Op::Bin(Bin::Add, sb, one_i32);
                                if let Op::Gep(_, _, ref mut args) = self.insts[s.p0 as usize].op {
                                    args[1] = sb;
                                }
                                new_body.push(s.k1);
                                new_body.push(s.p0);
                                new_body.push(s.p1);
                                new_body.push(s.lo);
                                new_body.push(s.hi);
                            }

                            if can_pingpong {
                                phase = if phase == bool_false {
                                    bool_true
                                } else if phase == bool_true {
                                    bool_false
                                } else {
                                    let id =
                                        push_raw(self, boolt, Op::Bin(Bin::Xor, phase, bool_true));
                                    new_body.push(id);
                                    V::Inst(id)
                                };
                            } else {
                                new_body.push(sites[batch_sites[0]].bar_end);
                            }
                        }
                    }
                }
                self.blocks[b].body = new_body;
            }
            phase_out[b] = phase;
        }

        if can_pingpong {
            for &b in &tree.order {
                if let Some(V::Inst(pi)) = phase_phi[b] {
                    let inc: Vec<(V, usize)> =
                        preds[b].iter().map(|&p| (phase_out[p], p)).collect();
                    self.insts[pi as usize].op = Op::Phi(inc);
                }
            }
        }

        true
    }
}

/// Recorded half-wave exchange emitted by `Lower::exchange_halves`.
pub(crate) struct ExchangeSite {
    pub block: usize,
    pub half: u32,
    pub index: u32,
    pub ptr_st: u32,
    pub store: u32,
    pub bar_mid: u32,
    pub k1: u32,
    pub p0: u32,
    pub p1: u32,
    pub lo: u32,
    pub hi: u32,
    pub bar_end: u32,
    pub mine: V,
}

/// Recorded `gone_site` LDS ballot exchange emitted by `Lower::gone_site`.
pub(crate) struct GoneSite {
    pub block: usize,
    pub store_ptr: u32,
    pub load_ptrs: Vec<u32>,
    pub bar_end: u32,
}

impl Module {
    /// Ping-pong double-buffers `Lower::gone_site` LDS ballot slots across a
    /// uniform 1-bit `phase`, eliminating the trailing release barrier on each
    /// site.
    pub(crate) fn optimize_gone_pingpong(
        &mut self,
        lds: V,
        lds_dwords: &mut u32,
        width: u32,
        gone_slot: u32,
        sites: &[GoneSite],
    ) -> bool {
        if self.blocks.is_empty() || sites.is_empty() || width == 0 || *lds_dwords + width > 8192 {
            return false;
        }
        let reached = self.reached();
        let n_blocks = self.blocks.len();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        for b in 0..n_blocks {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                if s < n_blocks && reached[s] && !preds[s].contains(&b) {
                    preds[s].push(b);
                }
            }
        }
        if !preds[0].is_empty() {
            return false;
        }
        let mut by_block: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for (si, s) in sites.iter().enumerate() {
            if s.block < n_blocks && reached[s.block] {
                by_block.entry(s.block).or_default().push(si);
            }
        }
        if by_block.is_empty() {
            return false;
        }

        let bank1_base = *lds_dwords;
        let delta = bank1_base.wrapping_sub(gone_slot);
        *lds_dwords += width;
        self.grow_global_array(lds, *lds_dwords);

        let i32t = self.int(32);
        let boolt = self.int(1);
        let bool_false = self.bool(false);
        let bool_true = self.bool(true);
        let zero_i32 = self.i32(0);
        let delta_k = self.i32(delta);

        let push_raw = |m: &mut Self, ty: Ty, op: Op| -> u32 {
            let id = m.insts.len() as u32;
            m.insts.push(Inst { ty, op });
            id
        };

        let tree = self.dominator_tree();
        let mut phase_phi: Vec<Option<V>> = vec![None; n_blocks];
        let mut phase_out: Vec<V> = vec![bool_false; n_blocks];
        for &b in &tree.order {
            if b != 0 && (preds[b].len() >= 2 || preds[b].contains(&b)) {
                phase_phi[b] = Some(self.phi(b, boolt));
            }
        }

        for &b in &tree.order {
            let mut phase = if b == 0 {
                bool_false
            } else if let Some(p) = phase_phi[b] {
                p
            } else {
                phase_out[preds[b][0]]
            };

            if let Some(block_sites) = by_block.get(&b) {
                let mut store_map: FxHashMap<u32, usize> = FxHashMap::default();
                let mut load_map: FxHashMap<u32, usize> = FxHashMap::default();
                let mut drop_bar: HashSet<u32> = HashSet::new();
                for &si in block_sites {
                    let s = &sites[si];
                    store_map.insert(s.store_ptr, si);
                    for &lp in &s.load_ptrs {
                        load_map.insert(lp, si);
                    }
                    drop_bar.insert(s.bar_end);
                }
                let mut site_off: FxHashMap<usize, Option<V>> = FxHashMap::default();
                let body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(body.len() + block_sites.len() * 4);
                for idx in body {
                    if drop_bar.contains(&idx) {
                        continue;
                    }
                    if let Some(&si) = store_map.get(&idx) {
                        let off = if phase == bool_false {
                            None
                        } else if phase == bool_true {
                            Some(delta_k)
                        } else {
                            let id = push_raw(
                                self,
                                i32t,
                                Op::Select(phase, delta_k, zero_i32),
                            );
                            new_body.push(id);
                            Some(V::Inst(id))
                        };
                        site_off.insert(si, off);
                        if let Some(off_v) = off
                            && let Op::Gep(_, _, ref mut args) = self.insts[idx as usize].op
                            && args.len() == 2
                        {
                            let old_i = args[1];
                            let sh = push_raw(self, i32t, Op::Bin(Bin::Add, old_i, off_v));
                            new_body.push(sh);
                            if let Op::Gep(_, _, ref mut args2) = self.insts[idx as usize].op {
                                args2[1] = V::Inst(sh);
                            }
                        }
                        phase = if phase == bool_false {
                            bool_true
                        } else if phase == bool_true {
                            bool_false
                        } else {
                            let id = push_raw(self, boolt, Op::Bin(Bin::Xor, phase, bool_true));
                            new_body.push(id);
                            V::Inst(id)
                        };
                        new_body.push(idx);
                        continue;
                    }
                    if let Some(&si) = load_map.get(&idx)
                        && let Some(Some(off_v)) = site_off.get(&si).copied()
                    {
                        let old_i = if let Op::Gep(_, _, ref args) = self.insts[idx as usize].op
                            && args.len() == 2
                        {
                            Some(args[1])
                        } else {
                            None
                        };
                        if let Some(old_i) = old_i {
                            let sh = push_raw(self, i32t, Op::Bin(Bin::Add, old_i, off_v));
                            new_body.push(sh);
                            if let Op::Gep(_, _, ref mut args2) = self.insts[idx as usize].op {
                                args2[1] = V::Inst(sh);
                            }
                        }
                    }
                    new_body.push(idx);
                }
                self.blocks[b].body = new_body;
            }
            phase_out[b] = phase;
        }

        for &b in &tree.order {
            if let Some(V::Inst(pi)) = phase_phi[b] {
                let inc: Vec<(V, usize)> = preds[b].iter().map(|&p| (phase_out[p], p)).collect();
                self.insts[pi as usize].op = Op::Phi(inc);
            }
        }
        true
    }
}

#[cfg(test)]
mod raw_tests {
    use super::*;

    struct RawHarness {
        m: Module,
        b: usize,
        i32t: Ty,
        handle: V,
        raw_load_fn: V,
        bin_i32_fn: V,
        sink_fn: V,
        write_fn: V,
        undef_i32: V,
    }

    fn mk_raw_harness() -> RawHarness {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_ret_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        m.blocks[b].term = Some(Term::Ret);

        let mk_h_ty = m.func_ty(handle_ty, vec![]);
        let mk_h_fn = m.function("mk_handle", mk_h_ty, Some(Attr::ReadNone), false);
        let handle = m.call(b, mk_h_fn, vec![]);

        let raw_load_ty = m.func_ty(res_ret_ty, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        let raw_load_fn =
            m.function("dx.op.rawBufferLoad.f32", raw_load_ty, Some(Attr::ReadOnly), false);

        let bin_i32_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let bin_i32_fn = m.function("dx.op.binary.i32", bin_i32_ty, Some(Attr::ReadNone), false);

        let sink_ty = m.func_ty(void, vec![f32t]);
        let sink_fn = m.function("sink", sink_ty, None, false);

        let write_ty = m.func_ty(void, vec![]);
        let write_fn = m.function("barrier_or_store", write_ty, None, false);

        let undef_i32 = m.undef(i32t);

        RawHarness {
            m,
            b,
            i32t,
            handle,
            raw_load_fn,
            bin_i32_fn,
            sink_fn,
            write_fn,
            undef_i32,
        }
    }

    impl RawHarness {
        fn raw_load(&mut self, addr: V) -> (V, V) {
            let op = self.m.i32(139);
            let mask = self.m.i8(1);
            let align = self.m.i32(4);
            let call = self.m.call(
                self.b,
                self.raw_load_fn,
                vec![op, self.handle, addr, self.undef_i32, mask, align],
            );
            let val = self.m.extract(self.b, call, 0);
            (call, val)
        }

        fn umin(&mut self, a: V, b: V) -> V {
            let op = self.m.i32(40);
            self.m.call(self.b, self.bin_i32_fn, vec![op, a, b])
        }

        fn sink(&mut self, v: V) {
            self.m.call(self.b, self.sink_fn, vec![v]);
        }

        fn unknown_i32(&mut self, name: &str) -> V {
            let ft = self.m.func_ty(self.i32t, vec![]);
            let f = self.m.function(name, ft, Some(Attr::ReadOnly), false);
            self.m.call(self.b, f, vec![])
        }

        fn count_raw_loads(&self) -> Vec<u8> {
            self.m.blocks[self.b]
                .body
                .iter()
                .filter_map(|&i| {
                    let Op::Call(f, ref args) = self.m.insts[i as usize].op else {
                        return None;
                    };
                    (self.m.funcs[f as usize].name == "dx.op.rawBufferLoad.f32")
                        .then(|| self.m.int_k(args[4]).unwrap().1 as u8)
                })
                .collect()
        }
    }

    #[test]
    fn coalesce_merges_out_of_order_bounded_loads_into_load4() {
        let mut h = mk_raw_harness();
        let raw_base = h.unknown_i32("base");
        let mask = h.m.i32(0xFFFF);
        let base = h.m.bin(h.b, Bin::And, raw_base, mask); // provably <= 0xFFFF
        let clamp = h.m.i32(0x7FFF_FFC0);
        // Emit offsets +8, +0, +12, +4 out of order, each wrapped in UMin(..., 0x7FFFFFC0).
        let mut vals = Vec::new();
        for off in [8u32, 0, 12, 4] {
            let k = h.m.i32(off);
            let addr = h.m.bin(h.b, Bin::Add, base, k);
            let clamped = h.umin(addr, clamp);
            let (_, v) = h.raw_load(clamped);
            vals.push(v);
        }
        for v in vals {
            h.sink(v);
        }

        assert_eq!(h.count_raw_loads(), vec![1, 1, 1, 1]);
        h.m.optimise(DEAD | FOLD | REUSE | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![15], "4 contiguous bounded loads should merge into mask=15");
    }

    #[test]
    fn coalesce_skips_unbounded_dynamic_base_that_can_wrap() {
        let mut h = mk_raw_harness();
        // Dynamic base with no upper bound could be e.g. 0xFFFF_FFFC, where
        // scalar `base + 0` and `base + 4` wrap independently.
        let base = h.unknown_i32("base");
        let k0 = h.m.i32(0);
        let k4 = h.m.i32(4);
        let a0 = h.m.bin(h.b, Bin::Add, base, k0);
        let a4 = h.m.bin(h.b, Bin::Add, base, k4);
        let (_, v0) = h.raw_load(a0);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | FOLD | REUSE | COALESCE);
        assert_eq!(
            h.count_raw_loads(),
            vec![1, 1],
            "unbounded dynamic base must stay scalar to preserve 32-bit wrap semantics"
        );
    }

    #[test]
    fn coalesce_skips_shifted_run_when_later_offset_can_overflow() {
        let mut h = mk_raw_harness();
        // `shift = 0xFFFF_FFFE` with `off = 0` and `off = 4`: first `off + shift`
        // stays in range (`0xFFFF_FFFE`), second wraps and falls back to `4`.
        let shift = h.m.i32(0xFFFF_FFFE);
        let emit_shifted = |h: &mut RawHarness, off: u32| -> V {
            let off_v = h.m.i32(off);
            let sum = h.m.bin(h.b, Bin::Add, off_v, shift);
            let ovf = h.m.cmp(h.b, pred::IULT, sum, shift);
            h.m.select(h.b, ovf, off_v, sum)
        };
        let a0 = emit_shifted(&mut h, 0);
        let a4 = emit_shifted(&mut h, 4);
        let (_, v0) = h.raw_load(a0);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        // Run COALESCE without FOLD so the shifted() pattern stays intact.
        h.m.optimise(DEAD | COALESCE);
        assert_eq!(
            h.count_raw_loads(),
            vec![1, 1],
            "shifted run where a later offset overflows must not coalesce"
        );
    }

    #[test]
    fn coalesce_merges_bounded_shifted_run() {
        let mut h = mk_raw_harness();
        let raw_base = h.unknown_i32("base");
        let raw_shift = h.unknown_i32("shift");
        let m16 = h.m.i32(0xFFFF);
        let base = h.m.bin(h.b, Bin::And, raw_base, m16);
        let shift = h.m.bin(h.b, Bin::And, raw_shift, m16);
        let emit_shifted = |h: &mut RawHarness, off: u32| -> V {
            let k = h.m.i32(off);
            let off_v = h.m.bin(h.b, Bin::Add, base, k);
            let sum = h.m.bin(h.b, Bin::Add, off_v, shift);
            let ovf = h.m.cmp(h.b, pred::IULT, sum, shift);
            h.m.select(h.b, ovf, off_v, sum)
        };
        let a0 = emit_shifted(&mut h, 0);
        let a4 = emit_shifted(&mut h, 4);
        let (_, v0) = h.raw_load(a0);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | FOLD | REUSE | COALESCE);
        assert_eq!(
            h.count_raw_loads(),
            vec![3],
            "bounded base + bounded shift cannot overflow and should merge into mask=3"
        );
    }

    #[test]
    fn coalesce_does_not_cross_write_barrier() {
        let mut h = mk_raw_harness();
        let raw_base = h.unknown_i32("base");
        let mask = h.m.i32(0xFFFF);
        let base = h.m.bin(h.b, Bin::And, raw_base, mask);
        let k0 = h.m.i32(0);
        let k4 = h.m.i32(4);
        let a0 = h.m.bin(h.b, Bin::Add, base, k0);
        let (_, v0) = h.raw_load(a0);
        h.m.call(h.b, h.write_fn, vec![]);
        let a4 = h.m.bin(h.b, Bin::Add, base, k4);
        let (_, v4) = h.raw_load(a4);
        h.sink(v0);
        h.sink(v4);

        h.m.optimise(DEAD | FOLD | COALESCE);
        assert_eq!(h.count_raw_loads(), vec![1, 1], "must not coalesce across Effect::Writes");
    }

    #[test]
    fn umin_folds_when_upper_bound_proves_clamp_redundant() {
        let mut h = mk_raw_harness();
        let x = h.unknown_i32("x");
        let mask = h.m.i32(0xFFFF);
        let masked = h.m.bin(h.b, Bin::And, x, mask);
        let sh = h.m.i32(4);
        let shifted = h.m.bin(h.b, Bin::Shl, masked, sh); // max = 0xFFFF0 <= 0x7FFFFFC0
        let clamp = h.m.i32(0x7FFF_FFC0);
        let clamped = h.umin(shifted, clamp);
        let (_, v) = h.raw_load(clamped);
        h.sink(v);

        h.m.optimise(DEAD | FOLD);
        let umin_count = h.m.blocks[h.b]
            .body
            .iter()
            .filter(|&&i| {
                matches!(
                    &h.m.insts[i as usize].op,
                    Op::Call(f, _) if h.m.funcs[*f as usize].name == "dx.op.binary.i32"
                )
            })
            .count();
        assert_eq!(umin_count, 0, "provably bounded UMin should fold away");
    }

    #[test]
    fn umin_preserved_when_value_can_exceed_bound() {
        let mut h = mk_raw_harness();
        let x = h.unknown_i32("x");
        let clamp = h.m.i32(0x7FFF_FFC0);
        let clamped = h.umin(x, clamp);
        let (_, v) = h.raw_load(clamped);
        h.sink(v);

        h.m.optimise(DEAD | FOLD);
        let umin_count = h.m.blocks[h.b]
            .body
            .iter()
            .filter(|&&i| {
                matches!(
                    &h.m.insts[i as usize].op,
                    Op::Call(f, _) if h.m.funcs[*f as usize].name == "dx.op.binary.i32"
                )
            })
            .count();
        assert_eq!(umin_count, 1, "unbounded UMin must remain");
    }

    /// The identity [`Module::unwrap_shifted`] rests on, in `n`-bit words:
    /// for every `k < 2^(n-1)`, `shift <= k` and `off`,
    /// `umin(shifted(off, shift), k) == umin(off, k - shift) + shift`.
    /// Checked for every value at 8 and 9 bits; the proof does not depend
    /// on the width.
    #[test]
    fn unwrap_identity_holds_for_every_small_word() {
        for n in [8u32, 9] {
            let words = 1u64 << n;
            let full = words - 1;
            for k in 0..words / 2 {
                for shift in 0..=k {
                    for off in 0..words {
                        let sum = (off + shift) & full;
                        let old = if sum < shift { off } else { sum }.min(k);
                        let new = off.min(k - shift) + shift;
                        assert_eq!(old, new, "{n} bits: off {off} shift {shift} k {k}");
                    }
                }
            }
        }
    }

    /// The values a block computes, for a module of the harness's kind:
    /// integer arithmetic, compares, selects, `dx.op.binary.i32` umin/umax,
    /// inputs by function name; returns the byte offset of each dword the
    /// `rawBufferLoad`s read, in order.
    fn offsets_read(m: &Module, b: usize, inputs: &HashMap<&str, u32>) -> Vec<u32> {
        let mut vals: HashMap<u32, u64> = HashMap::new();
        let get = |vals: &HashMap<u32, u64>, v: V| -> u64 {
            match v {
                V::Inst(i) => vals[&i],
                _ => m.int_k(v).map_or(0, |k| k.1),
            }
        };
        let mut read = Vec::new();
        for &i in &m.blocks[b].body {
            let x = match &m.insts[i as usize].op {
                Op::Bin(op, a, c) => {
                    let (a, c) = (get(&vals, *a) as u32, get(&vals, *c) as u32);
                    u64::from(match op {
                        Bin::Add => a.wrapping_add(c),
                        Bin::Sub => a.wrapping_sub(c),
                        Bin::Mul => a.wrapping_mul(c),
                        Bin::And => a & c,
                        Bin::Or => a | c,
                        Bin::Xor => a ^ c,
                        Bin::Shl => a << c,
                        Bin::LShr => a >> c,
                        _ => unreachable!(),
                    })
                }
                Op::Cmp(p, a, c) => {
                    let (a, c) = (get(&vals, *a), get(&vals, *c));
                    u64::from(match *p {
                        pred::IULT => a < c,
                        pred::IUGT => a > c,
                        pred::IULE => a <= c,
                        pred::IUGE => a >= c,
                        pred::EQ => a == c,
                        pred::NE => a != c,
                        _ => unreachable!(),
                    })
                }
                Op::Select(c, t, f) => {
                    if get(&vals, *c) != 0 {
                        get(&vals, *t)
                    } else {
                        get(&vals, *f)
                    }
                }
                Op::Extract(..) => 0,
                Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                    "dx.op.binary.i32" => {
                        let (a, c) = (get(&vals, args[1]), get(&vals, args[2]));
                        match m.int_k(args[0]).unwrap().1 {
                            39 => a.max(c),
                            40 => a.min(c),
                            _ => unreachable!(),
                        }
                    }
                    "dx.op.rawBufferLoad.f32" => {
                        // each dword the mask reads (a merged load reads several)
                        let at = get(&vals, args[2]) as u32;
                        let mask = m.int_k(args[4]).unwrap().1;
                        read.extend((0..4).filter(|j| mask >> j & 1 != 0).map(|j| at.wrapping_add(4 * j)));
                        0
                    }
                    name => inputs.get(name).copied().map_or(0, u64::from),
                },
                _ => 0,
            };
            vals.insert(i, x);
        }
        read
    }

    /// A harness block reading at `umin(shifted(off + k, shift), clamp)`
    /// for each `k` of `offsets`, `shift` an input masked to `shift_mask`
    /// (`None`: unmasked) and `off` one masked to `off_mask`.
    fn shifted_reads(offsets: &[u32], off_mask: Option<u32>, shift_mask: Option<u32>, clamp: u32) -> RawHarness {
        let mut h = mk_raw_harness();
        let mut off = h.unknown_i32("off");
        if let Some(mk) = off_mask {
            let mk = h.m.i32(mk);
            off = h.m.bin(h.b, Bin::And, off, mk);
        }
        let mut shift = h.unknown_i32("shift");
        if let Some(mk) = shift_mask {
            let mk = h.m.i32(mk);
            shift = h.m.bin(h.b, Bin::And, shift, mk);
        }
        let clamp = h.m.i32(clamp);
        let mut vals = Vec::new();
        for &k in offsets {
            let kv = h.m.i32(k);
            let at = h.m.bin(h.b, Bin::Add, off, kv);
            let sum = h.m.bin(h.b, Bin::Add, at, shift);
            let wrapped = h.m.cmp(h.b, pred::IULT, sum, shift);
            let sel = h.m.select(h.b, wrapped, at, sum);
            let clamped = h.umin(sel, clamp);
            let (_, v) = h.raw_load(clamped);
            vals.push(v);
        }
        // (kept apart, so COALESCE has nothing to merge)
        h.m.call(h.b, h.write_fn, vec![]);
        for v in vals {
            h.sink(v);
        }
        h
    }

    fn count_ops(h: &RawHarness, what: impl Fn(&Module, &Op) -> bool) -> usize {
        h.m.blocks[h.b].body.iter().filter(|&&i| what(&h.m, &h.m.insts[i as usize].op)).count()
    }

    fn is_select(_: &Module, op: &Op) -> bool {
        matches!(op, Op::Select(..))
    }

    fn is_umin(m: &Module, op: &Op) -> bool {
        matches!(op, Op::Call(f, a) if m.funcs[*f as usize].name == "dx.op.binary.i32"
            && m.int_k(a[0]) == Some((32, 40)))
    }

    /// Edge values of a 32-bit offset around the clamps, the wrap and 0.
    fn edges(shift: u32, k: u32) -> Vec<u32> {
        let mut v = vec![0, 1, 3, 4, 0x7fff_ffff, 0x8000_0000, 0x8000_0040, u32::MAX, u32::MAX - 3, 0xdead_beef];
        for c in [k, k.wrapping_sub(shift), 0u32.wrapping_sub(shift), 0x7fff_ffc0, 0x07ff_ffff] {
            for d in [-8i32, -4, -1, 0, 1, 4, 8] {
                v.push(c.wrapping_add_signed(d));
            }
        }
        v
    }

    /// Old and new modules read at the same offsets for every input tried.
    fn same_reads(offsets: &[u32], off_mask: Option<u32>, shift_mask: Option<u32>, clamp: u32, shifts: &[u32]) -> (RawHarness, RawHarness) {
        let old = shifted_reads(offsets, off_mask, shift_mask, clamp);
        let mut new = shifted_reads(offsets, off_mask, shift_mask, clamp);
        new.m.optimise(MODULE);
        for &shift in shifts {
            for off in edges(shift, clamp) {
                let inputs = HashMap::from([("off", off), ("shift", shift)]);
                let (a, b) = (offsets_read(&old.m, old.b, &inputs), offsets_read(&new.m, new.b, &inputs));
                assert_eq!(a, b, "off {off:#x} shift {shift:#x}");
            }
        }
        (old, new)
    }

    #[test]
    fn wrap_unwraps_clamped_shifted_offsets() {
        let shifts = [0, 4, 8, 12, 13, 15];
        let (old, new) = same_reads(&[0, 16, 32, 0xffff_fffc], None, Some(15), 0x7fff_ffc0, &shifts);
        assert_eq!(count_ops(&old, is_select), 4);
        assert_eq!(count_ops(&new, is_select), 0, "every shifted offset is one clamp and an add");
        assert_eq!(count_ops(&new, is_umin), 4);
        // one `k - shift` for all four
        let subs = count_ops(&new, |_, op| matches!(op, Op::Bin(Bin::Sub, ..)));
        assert_eq!(subs, 1);
    }

    #[test]
    fn wrap_unwraps_up_to_a_shift_of_the_clamp() {
        // `shift` up to the clamp itself (a heap view's offset)
        let k = 0x7fff_ffc0;
        let shifts = [0, 4, 0x7fff_0000, k - 4, k];
        same_reads(&[0, 8], None, Some(k), k, &shifts);
    }

    #[test]
    fn wrap_folds_shifted_offsets_that_cannot_wrap() {
        let (_, new) = same_reads(&[0, 4, 64], Some(0xffff), Some(15), 0x7fff_ffc0, &[0, 4, 12, 15]);
        assert_eq!(count_ops(&new, is_select), 0);
        assert_eq!(count_ops(&new, is_umin), 0, "offset + shift is below the clamp");
    }

    #[test]
    fn wrap_keeps_shifted_offsets_it_cannot_bound() {
        // A shift of no known bound (it may pass the clamp), and a clamp at
        // 2^31 or more: left as they are.
        let (_, new) = same_reads(&[0, 4], None, None, 0x7fff_ffc0, &[0, 12, 0x8000_0000, u32::MAX]);
        assert_eq!(count_ops(&new, is_select), 2);
        let (_, new) = same_reads(&[0, 4], None, Some(15), 0x8000_0000, &[0, 12, 15]);
        assert_eq!(count_ops(&new, is_select), 2);
    }

    #[test]
    fn wrap_waits_for_coalesce() {
        // A bounded run COALESCE merges: WRAP runs after it, on the merged load.
        let mut h = mk_raw_harness();
        let raw_base = h.unknown_i32("base");
        let raw_shift = h.unknown_i32("shift");
        let m16 = h.m.i32(0xFFFF);
        let base = h.m.bin(h.b, Bin::And, raw_base, m16);
        let shift = h.m.bin(h.b, Bin::And, raw_shift, m16);
        let mut vals = Vec::new();
        for off in [0u32, 4] {
            let k = h.m.i32(off);
            let at = h.m.bin(h.b, Bin::Add, base, k);
            let sum = h.m.bin(h.b, Bin::Add, at, shift);
            let ovf = h.m.cmp(h.b, pred::IULT, sum, shift);
            let sel = h.m.select(h.b, ovf, at, sum);
            vals.push(h.raw_load(sel).1);
        }
        for v in vals {
            h.sink(v);
        }
        h.m.optimise(MODULE);
        assert_eq!(h.count_raw_loads(), vec![3]);
        assert_eq!(count_ops(&h, is_select), 0);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => RefKey::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => RefKey::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, duplicate Calls/Geps)
        // plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative int Sub
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, &types, idx);
                match (set.get_or_insert(&insts, &types, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders × 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    // Upstream #3758 tests (larpcity/larp), on the merged passes.

    #[test]
    fn optimise_single_pass_flags_do_not_panic() {
        for flag in [DEAD, FOLD, FIRST, 0] {
            let mut m = build_random_module(7);
            m.optimise(flag);
            m.write();
        }
    }

    #[test]
    fn optimise_is_idempotent_with_cfg_simplification() {
        for seed in 0..30u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let b1 = m.write();
            m.optimise(ALL);
            let b2 = m.write();
            assert_eq!(b1, b2, "optimise(ALL) not idempotent on seed {seed}");
        }
    }

}

#[cfg(test)]
mod finite_mul_tests {
    use super::*;

    fn mk_module() -> (Module, usize, Ty, Ty) {
        let mut m = Module::default();
        let f32t = m.float();
        let i32t = m.int(32);
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        m.blocks[b].term = Some(Term::Ret);
        (m, b, f32t, i32t)
    }

    fn emit_legacy_mul(m: &mut Module, b: usize, a: V, bb: V) -> V {
        let mul = m.bin(b, Bin::Mul, a, bb);
        let zero = m.f32(0);
        let az = m.cmp(b, pred::OEQ, a, zero);
        let bz = m.cmp(b, pred::OEQ, bb, zero);
        let z = m.bin(b, Bin::Or, az, bz);
        m.select(b, z, zero, mul)
    }

    fn emit_unary_f32(m: &mut Module, b: usize, f32t: Ty, i32t: Ty, code: u32, x: V) -> V {
        let ft = m.func_ty(f32t, vec![i32t, f32t]);
        let fid = m.function("dx.op.unary.f32", ft, Some(Attr::ReadNone), false);
        let op = m.i32(code);
        m.call(b, fid, vec![op, x])
    }

    fn emit_sink(m: &mut Module, b: usize, f32t: Ty, v: V) {
        let void = m.void();
        let ft = m.func_ty(void, vec![f32t]);
        let fid = m.function("sink", ft, None, false);
        m.call(b, fid, vec![v]);
    }

    fn emit_unknown_f32(m: &mut Module, b: usize, f32t: Ty, name: &str) -> V {
        let ft = m.func_ty(f32t, vec![]);
        let fid = m.function(name, ft, Some(Attr::ReadOnly), false);
        m.call(b, fid, vec![])
    }

    fn count_selects(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    #[test]
    fn finite_mul_drops_guard_for_nonneg_finite_operands() {
        let (mut m, b, f32t, i32t) = mk_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0); // Saturate -> [+0.0, 1.0]
        let bb = emit_unary_f32(&mut m, b, f32t, i32t, 7, u1); // Saturate -> [+0.0, 1.0]
        let res = emit_legacy_mul(&mut m, b, a, bb);
        emit_sink(&mut m, b, f32t, res);

        assert_eq!(count_selects(&m), 1);
        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0, "both inputs are finite non-negative");
    }

    #[test]
    fn finite_mul_keeps_guard_when_neg_zero_observable() {
        let (mut m, b, f32t, i32t) = mk_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0); // [+0.0, 1.0]
        let neg2 = m.f32((-2.0f32).to_bits());
        let res = emit_legacy_mul(&mut m, b, a, neg2);
        emit_sink(&mut m, b, f32t, res);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        // `a == +0.0` gives `+0.0` under legacy_mul vs `-0.0` under plain mul,
        // and `sink` may inspect raw bits: guard must stay on `a`.
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_drops_guard_when_neg_zero_unobservable_in_fadd() {
        let (mut m, b, f32t, i32t) = mk_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0); // [+0.0, 1.0]
        let neg2 = m.f32((-2.0f32).to_bits());
        let prod = emit_legacy_mul(&mut m, b, a, neg2);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one); // (-0.0) + 1.0 == (+0.0) + 1.0
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0);
    }

    #[test]
    fn finite_mul_narrows_one_sided_guard_for_finite_times_unknown() {
        let (mut m, b, f32t, i32t) = mk_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0); // [+0.0, 1.0]
        let prod = emit_legacy_mul(&mut m, b, a, u1);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        // `a` is finite so `u1 == 0` cannot cause `0 * Inf`; only `a == 0` guard remains.
        assert_eq!(count_selects(&m), 1);
        let or_count = m
            .blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Or, ..)))
            .count();
        assert_eq!(or_count, 0, "two-sided `or` should narrow to single `oeq(a, 0)`");
    }

    #[test]
    fn finite_mul_preserves_guard_for_unknown_times_unknown() {
        let (mut m, b, f32t, _i32t) = mk_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let prod = emit_legacy_mul(&mut m, b, u0, u1);
        emit_sink(&mut m, b, f32t, prod);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
        let or_count = m
            .blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Or, ..)))
            .count();
        assert_eq!(or_count, 1, "unknown * unknown must keep full 0*Inf guard");
    }

    #[test]
    fn finite_mul_drops_guard_feeding_saturate_sink() {
        let (mut m, b, f32t, i32t) = mk_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let prod = emit_legacy_mul(&mut m, b, u0, u1);
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, prod);
        emit_sink(&mut m, b, f32t, sat);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0, "Saturate absorbs NaN and -0.0 to +0.0");
    }

    #[test]
    fn finite_mul_tracks_max_min_zero_fixup_bounds() {
        let (mut m, b, f32t, i32t) = mk_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let bin_fn = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let emit_max_min = |m: &mut Module, is_max: bool, a: V, bb: V| -> V {
            let op = m.i32(if is_max { 35 } else { 36 });
            let r = m.call(b, bin_fn, vec![op, a, bb]);
            let ia = m.cast(b, Cast::Bitcast, a, i32t);
            let ib = m.cast(b, Cast::Bitcast, bb, i32t);
            let either = m.bin(b, Bin::Or, ia, ib);
            let mag = m.i32(0x7FFF_FFFF);
            let either = m.bin(b, Bin::And, either, mag);
            let iz = m.i32(0);
            let zeros = m.cmp(b, pred::EQ, either, iz);
            let sign = m.bin(b, if is_max { Bin::And } else { Bin::Or }, ia, ib);
            let signed = m.cast(b, Cast::Bitcast, sign, f32t);
            m.select(b, zeros, signed, r)
        };
        let zero = m.f32(0);
        let one = m.f32(1.0f32.to_bits());
        let clamped_lo = emit_max_min(&mut m, true, u0, zero);
        let clamped = emit_max_min(&mut m, false, clamped_lo, one);
        let two = m.f32(2.0f32.to_bits());
        let res = emit_legacy_mul(&mut m, b, clamped, two);
        emit_sink(&mut m, b, f32t, res);

        // Before: 2 max_min selects + 1 legacy_mul select = 3.
        assert_eq!(count_selects(&m), 3);
        m.optimise(DEAD | FOLD | FINITE_MUL);
        // After: legacy_mul select is gone; only the 2 max_min selects remain.
        assert_eq!(count_selects(&m), 2);
    }

    #[test]
    fn finite_mul_keeps_guard_when_max_min_neg_const_can_return_neg_zero() {
        // `t = legacy_mul(saturate(x), sin(saturate(y)))` can produce `-0.0`
        // under plain `fmul`; `max(u, -1.0)` can return `-0.0` when `u == -0.0`,
        // so `t + max(u, -1.0)` CAN observe `-0.0` vs `+0.0` and must keep the guard.
        let (mut m, b, f32t, i32t) = mk_module();
        let x = emit_unknown_f32(&mut m, b, f32t, "x");
        let y = emit_unknown_f32(&mut m, b, f32t, "y");
        let u = emit_unknown_f32(&mut m, b, f32t, "u");
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let bin_fn = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let neg1 = m.f32((-1.0f32).to_bits());
        let op = m.i32(35);
        let r = m.call(b, bin_fn, vec![op, u, neg1]);
        let ia = m.cast(b, Cast::Bitcast, u, i32t);
        let ib = m.cast(b, Cast::Bitcast, neg1, i32t);
        let either = m.bin(b, Bin::Or, ia, ib);
        let mag = m.i32(0x7FFF_FFFF);
        let either = m.bin(b, Bin::And, either, mag);
        let iz = m.i32(0);
        let zeros = m.cmp(b, pred::EQ, either, iz);
        let sign = m.bin(b, Bin::And, ia, ib);
        let signed = m.cast(b, Cast::Bitcast, sign, f32t);
        let max_neg1 = m.select(b, zeros, signed, r);

        let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, x); // [+0.0, 1.0]
        let sy = emit_unary_f32(&mut m, b, f32t, i32t, 7, y);
        let sin_y = emit_unary_f32(&mut m, b, f32t, i32t, 13, sy); // [-1.0, 1.0]
        let t = emit_legacy_mul(&mut m, b, sx, sin_y);
        let sum = m.bin(b, Bin::Add, t, max_neg1);
        emit_sink(&mut m, b, f32t, sum);

        // Before: 1 max_min select + 1 legacy_mul select = 2.
        assert_eq!(count_selects(&m), 2);
        m.optimise(DEAD | FOLD | FINITE_MUL);
        // Both selects must remain.
        assert_eq!(count_selects(&m), 2, "max(u, -1.0) can be -0.0 so legacy_mul guard must stay");
    }

    #[test]
    fn finite_mul_keeps_guard_when_rounding_can_create_neg_zero() {
        // `frc(sat(u)) - 0.5` has `no_neg_zero = true` and range `[-0.5, 0.5]`,
        // but `round_ne`/`ceil`/`trunc` of inputs in `(-0.5, 0)` produce `-0.0`.
        for code in [26u32, 28, 29] {
            let (mut m, b, f32t, i32t) = mk_module();
            let x = emit_unknown_f32(&mut m, b, f32t, "x");
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, x); // [+0.0, 1.0]
            let neg2 = m.f32((-2.0f32).to_bits());
            let t = emit_legacy_mul(&mut m, b, sx, neg2);

            let su = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let fr = emit_unary_f32(&mut m, b, f32t, i32t, 22, su); // [+0.0, 1.0], no_neg_zero
            let half = m.f32(0.5f32.to_bits());
            let centered = m.bin(b, Bin::Sub, fr, half); // [-0.5, 0.5], no_neg_zero = true
            let rounded = emit_unary_f32(&mut m, b, f32t, i32t, code, centered);
            let sum = m.bin(b, Bin::Add, t, rounded);
            emit_sink(&mut m, b, f32t, sum);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(
                count_selects(&m),
                1,
                "rounding op {code} can produce -0.0 so legacy_mul guard must stay"
            );
        }
    }

    #[test]
    fn finite_mul_keeps_guard_when_nonzero_bound_is_subnormal() {
        let (mut m, b, f32t, i32t) = mk_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0); // [0.0, 1.0]
        let c140 = m.f32(140.0f32.to_bits());
        let exp_in = m.bin(b, Bin::Sub, sat, c140); // [-140.0, -139.0]
        // 2^[-140, -139] lies strictly in positive f32 subnormals (may FTZ to 0).
        let subnorm = emit_unary_f32(&mut m, b, f32t, i32t, 21, exp_in);
        let prod = emit_legacy_mul(&mut m, b, subnorm, u1);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        // `subnorm` is finite so `u1 == 0` guard can drop, but `subnorm` is
        // subnormal (< f32::MIN_POSITIVE) so `oeq(subnorm, 0)` MUST stay.
        assert_eq!(count_selects(&m), 1);
    }
}

#[cfg(test)]
mod cfg_tests {
    use super::*;

    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        then: usize,
        other: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            then,
            other,
        }
    }

    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    fn select_operands(m: &Module, v: V) -> Option<(V, V, V)> {
        let V::Inst(i) = v else { return None };
        match m.insts.get(i as usize)?.op {
            Op::Select(c, t, f) => Some((c, t, f)),
            _ => None,
        }
    }

    #[test]
    fn canonical_facts_propagate_flipped_comparisons() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
        } = diamond();
        // Entry branches on `x <u y`.
        // In `then`: `y >u x` is true, `y <=u x` is false.
        let flipped_true = m.cmp(then, pred::IUGT, y, x);
        let flipped_false = m.cmp(then, pred::IULE, y, x);
        let s1 = m.select(then, flipped_true, x, y);
        let s2 = m.select(then, flipped_false, x, y);
        m.call(then, writes, vec![s1, s2]);
        // In `other`: `y <=u x` is true, `y >u x` is false.
        let o1 = m.cmp(other, pred::IULE, y, x);
        let o2 = m.cmp(other, pred::IUGT, y, x);
        let s3 = m.select(other, o1, x, y);
        let s4 = m.select(other, o2, x, y);
        m.call(other, writes, vec![s3, s4]);
        m.optimise(FOLD | FACTS | DEAD | CFG);
        assert_eq!(stores(&m, then), [[x, y]]);
        assert_eq!(stores(&m, other), [[x, y]]);
        m.write();
    }

    #[test]
    fn guarded_demand_unwraps_chains_conjunctions_and_bitcast_selects() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let r2 = m.call(b, reads, vec![z, k3]);
        let old1 = m.call(b, reads, vec![z, k4]);
        let old2 = m.call(b, reads, vec![z, k5]);
        let x1 = m.call(b, reads, vec![z, k6]);
        let x2 = m.call(b, reads, vec![z, k7]);

        let c0 = m.cmp(b, pred::NE, r0, z);
        let c1 = m.cmp(b, pred::NE, r1, z);
        let c2 = m.cmp(b, pred::NE, r2, z);
        let vcc = m.cmp(b, pred::IUGT, x1, x2);
        let g1 = m.bin(b, Bin::And, c0, c1);
        let g2_tail = m.bin(b, Bin::And, c1, c2);
        let g2 = m.bin(b, Bin::And, c0, g2_tail);

        let f1 = m.cast(b, Cast::Bitcast, x1, f32t);
        let f2 = m.cast(b, Cast::Bitcast, x2, f32t);
        let f1_i = m.cast(b, Cast::Bitcast, f1, i32t);
        let s1 = m.select(b, g1, f1_i, old1);

        let s1_f = m.cast(b, Cast::Bitcast, s1, f32t);
        let sum = m.bin(b, Bin::Add, s1_f, f2);
        let sum_i = m.cast(b, Cast::Bitcast, sum, i32t);
        let one_f_bits = m.i32(1.0f32.to_bits());
        let cnd = m.select(b, vcc, sum_i, one_f_bits);
        let cnd_f = m.cast(b, Cast::Bitcast, cnd, f32t);
        let prod = m.bin(b, Bin::Mul, cnd_f, f2);
        let prod_i = m.cast(b, Cast::Bitcast, prod, i32t);
        let out = m.select(b, g2, prod_i, old2);

        m.call(b, writes, vec![out, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD | CFG);
        let selects: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .copied()
            .collect();
        let bitcasts = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
            .count();
        assert_eq!(selects.len(), 2, "expected 2 selects, got {}", selects.len());
        assert!(
            selects.iter().any(|&i| m.insts[i as usize].ty == f32t),
            "bitcast(select(vcc, bitcast(sum), 0x3f800000)) should fold to f32 select"
        );
        assert_eq!(bitcasts, 3, "expected 3 bitcasts, got {bitcasts}");
        m.write();
    }

    #[test]
    fn guard_facts_keep_true_arm_guard_after_false_arm_use() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let a = m.call(b, reads, vec![z, k3]);
        let oa = m.call(b, reads, vec![z, k4]);
        let old = m.call(b, reads, vec![z, k5]);
        let y = m.call(b, reads, vec![z, k6]);
        let g0 = m.cmp(b, pred::NE, r0, z);
        let g1 = m.cmp(b, pred::NE, r1, z);
        let inner = m.select(b, g0, a, oa);
        let x = m.bin(b, Bin::Add, inner, k7);
        let s0 = m.select(b, g0, x, old);
        let s1 = m.select(b, g1, y, s0);
        m.call(b, writes, vec![s0, z]);
        m.call(b, writes, vec![s1, k1]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | REUSE | DEAD | CFG);
        m.write();
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 2, "monotone demand must unwrap inner select, leaving 2");
        assert!(select_operands(&m, inner).is_some());
    }

    #[test]
    fn guarded_demand_negative_controls_preserve_traps_lanes_reads_and_narrowed_false_arm() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let wave_sum = m.function("dx.op.waveActiveAllOp.i32", fty, Some(Attr::NoUnwind), false);

        let (z, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let d = m.call(b, reads, vec![z, k3]);
        let old = m.call(b, reads, vec![z, k4]);
        let g1 = m.cmp(b, pred::NE, r0, z);
        let c2 = m.cmp(b, pred::NE, r1, z);
        let g2 = m.bin(b, Bin::And, g1, c2);

        // 1. Trapping integer UDiv: must NOT unwrap guarded divisor.
        let safe_div = m.select(b, g1, d, k1);
        let q = m.bin(b, Bin::UDiv, r1, safe_div);
        let out_div = m.select(b, g1, q, old);

        // 2. Cross-lane wave op: must NOT unwrap operand under `g1`.
        let lane_in = m.select(b, g1, d, z);
        let wsum = m.call(b, wave_sum, vec![k1, lane_in]);
        let out_wave = m.select(b, g1, wsum, old);

        // 3. Memory read (`Effect::Reads`): must NOT unwrap address/index under `g1`.
        let safe_idx = m.select(b, g1, d, k2);
        let loaded = m.call(b, reads, vec![safe_idx, k1]);
        let out_load = m.select(b, g1, loaded, old);

        // 4. False arm of narrowed guard `g2 = g1 & c2`: `g2 == false` does NOT
        //    imply `g1 == false`.
        let outer_g1 = m.select(b, g1, d, old);
        let out_narrow_f = m.select(b, g2, r1, outer_g1);

        let s1 = m.bin(b, Bin::Add, out_div, out_wave);
        let s2 = m.bin(b, Bin::Add, out_load, out_narrow_f);
        let total = m.bin(b, Bin::Add, s1, s2);
        m.call(b, writes, vec![total, z]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD | CFG);
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 8, "all 8 negative-control selects must remain intact");
        m.write();
    }

    #[test]
    fn simplify_cfg_coalesces_chains_dead_diamonds_and_unlocks_cross_block_loads() {
        // 1. Chain `entry -> b1 -> b2` with chained single-pred phis and duplicate
        //    shared loads after an LDS store: coalescing into `entry` unlocks
        //    within-block `LOADS` reuse across the former block boundary.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let (b1, b2) = (k.m.new_block(), k.m.new_block());

        let ptr0 = k.m.element(k.b, lds, k0);
        let ld0 = k.m.load(k.b, ptr0);
        k.m.store(k.b, ptr0, ld0);
        k.m.terminate(k.b, Term::Br(b1));

        let p1 = k.m.phi(b1, i32t);
        k.m.set_phi(p1, vec![(ld0, k.b)]);
        let ld1 = k.m.load(b1, ptr0);
        k.m.terminate(b1, Term::Br(b2));

        let p2 = k.m.phi(b2, i32t);
        k.m.set_phi(p2, vec![(p1, b1)]);
        let ld2 = k.m.load(b2, ptr0);
        let sum = k.m.bin(b2, Bin::Add, p2, ld1);
        let sum2 = k.m.bin(b2, Bin::Add, sum, ld2);
        k.m.call(b2, k.writes, vec![sum2, k1]);
        k.m.terminate(b2, Term::Ret);

        k.m.optimise(FOLD | REUSE | LOADS | DEAD | CFG);
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let load_count = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Load(_)))
            .count();
        assert_eq!(load_count, 2, "cross-block duplicate LDS load after store must reuse");
        k.m.write();

        // 2. Empty dead diamond collapses completely into a single straight-line block.
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let _dead_then = m.bin(then, Bin::Add, x, y);
        let _dead_other = m.bin(other, Bin::Xor, x, y);
        m.terminate(then, Term::Br(join));
        m.terminate(other, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (x, other)]);
        m.call(join, writes, vec![p, y]);
        m.terminate(join, Term::Ret);
        m.optimise(ALL);
        assert_eq!(m.reached().iter().filter(|&&r| r).count(), 1);
        assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
        assert_eq!(stores(&m, b), [[x, y]]);
        m.write();

        // 3. Negative controls: live loop header and degenerate dead phi cycle.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let (head, pre, dead_cyc, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iv = k.m.phi(head, i32t);
        let next = k.m.bin(head, Bin::Add, iv, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, pre));
        k.m.set_phi(iv, vec![(k0, k.b), (next, head)]);
        k.m.call(pre, k.writes, vec![next, k0]);
        k.m.terminate(pre, Term::Br(dead_cyc));
        let ca = k.m.phi(dead_cyc, i32t);
        let cb = k.m.phi(dead_cyc, i32t);
        k.m.set_phi(ca, vec![(cb, pre)]);
        k.m.set_phi(cb, vec![(ca, pre)]);
        k.m.call(dead_cyc, k.writes, vec![next, k1]);
        k.m.terminate(dead_cyc, Term::Br(exit));
        k.m.terminate(exit, Term::Ret);
        // Without DEAD first, dead phi cycle prevents merging `dead_cyc` into `pre`.
        k.m.optimise(FOLD | CFG);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Br(t)) if t == dead_cyc));
        assert!(!k.m.blocks[dead_cyc].phis.is_empty());
        k.m.write();
        // With FULL passes, `drop_dead_insts` clears the dead cycle and coalesces cleanly.
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, pre), [[next, k0], [next, k1]]);
        k.m.write();
    }

    #[test]
    fn retype_float_phis_eliminates_loop_bitcasts_preserves_bits_and_validates() {
        // 1. Unit IR: i32 PHI carrying Bitcast(f32 -> i32), -0.0, and qNaN retypes to f32.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_nzero, k_nan) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x8000_0000),
            k.m.i32(0x7fc0_0001),
        );
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let pick_nan = k.m.cmp(k.b, pred::EQ, init_bits, k0);
        let br_nan = k.m.new_block();
        let br_nzero = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(pick_nan, br_nan, br_nzero));
        k.m.terminate(br_nan, Term::Br(head));
        k.m.terminate(br_nzero, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let f_phi = k.m.phi(head, i32t);
        let f_val = k.m.cast(head, Cast::Bitcast, f_phi, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let f_next = k.m.bin(head, Bin::Add, f_val, one_f);
        let f_next_i = k.m.cast(head, Cast::Bitcast, f_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_nan), (k0, br_nzero), (next_idx, head)]);
        k.m.set_phi(
            f_phi,
            vec![(k_nan, br_nan), (k_nzero, br_nzero), (f_next_i, head)],
        );

        let f_exit = k.m.cast(exit, Cast::Bitcast, f_phi, f32t);
        let f_exit_scaled = k.m.bin(exit, Bin::Add, f_exit, one_f);
        let f_exit_int = k.m.cast(exit, Cast::FpToSi, f_exit_scaled, i32t);
        let out_mix = k.m.bin(exit, Bin::Add, f_exit_int, idx);
        k.m.call(exit, k.writes, vec![k0, out_mix]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD | CFG);
        let V::Inst(idx_id) = idx else { unreachable!() };
        let V::Inst(f_phi_id) = f_phi else { unreachable!() };
        assert_eq!(k.m.insts[idx_id as usize].ty, i32t, "integer induction phi stays i32");
        assert_eq!(k.m.insts[f_phi_id as usize].ty, f32t, "float loop phi must retype to f32");
        let Op::Phi(inc) = &k.m.insts[f_phi_id as usize].op else {
            panic!()
        };
        let has_bits = |bits: u32| {
            inc.iter().any(|&(v, _)| match v {
                V::Const(c) => matches!(k.m.consts[c as usize].1, Const::Float(b) if b == bits),
                _ => false,
            })
        };
        assert!(has_bits(0x7fc0_0001), "NaN payload bit pattern must be preserved");
        assert!(has_bits(0x8000_0000), "-0.0 bit pattern must be preserved");
        assert!(inc.iter().any(|&(v, _)| v == f_next), "backedge must take f_next directly");

        // 2. Real Shader container validated by dxil.dll.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 1;
        let ud = s.user_data_handle();
        let (e, si32, sf32) = (s.entry, s.t.i32, s.t.f32);
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.f32", vec![sf32; 4]);
        let (sk0, sk1, sk4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let seed_cb = s.op(e, "cbufferLoadLegacy.f32", Attr::ReadOnly, cbuf_ret, 59, &[ud, sk0]);
        let seed_f = s.m.extract(e, seed_cb, 0);
        let seed_f_i = s.m.cast(e, Cast::Bitcast, seed_f, si32);
        let head_b = s.m.new_block();
        let exit_b = s.m.new_block();
        s.m.terminate(e, Term::Br(head_b));
        let i_phi = s.m.phi(head_b, si32);
        let acc_i_phi = s.m.phi(head_b, si32);
        let acc_f = s.m.cast(head_b, Cast::Bitcast, acc_i_phi, sf32);
        let half_f = s.m.f32(0.5f32.to_bits());
        let acc_next_f = s.m.bin(head_b, Bin::Add, acc_f, half_f);
        let acc_next_i = s.m.cast(head_b, Cast::Bitcast, acc_next_f, si32);
        let i_next = s.m.bin(head_b, Bin::Add, i_phi, sk1);
        let cont = s.m.cmp(head_b, pred::IULT, i_next, sk4);
        s.m.terminate(head_b, Term::CondBr(cont, head_b, exit_b));
        s.m.set_phi(i_phi, vec![(sk0, e), (i_next, head_b)]);
        s.m.set_phi(acc_i_phi, vec![(seed_f_i, e), (acc_next_i, head_b)]);
        let final_f = s.m.cast(exit_b, Cast::Bitcast, acc_i_phi, sf32);
        let uav = s.heap_handle(exit_b, sk0, false, false, (11 | 0x1000, 0));
        let undef_f = s.m.undef(sf32);
        let undef = s.m.undef(si32);
        let mask1 = s.m.i8(1);
        s.op(
            exit_b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, sk0, undef, final_f, undef_f, undef_f, undef_f, mask1, sk4],
        );
        s.m.terminate(exit_b, Term::Ret);

        let V::Inst(acc_phi_id) = acc_i_phi else { unreachable!() };
        s.m.optimise(ALL);
        assert_eq!(s.m.insts[acc_phi_id as usize].ty, sf32);
        let dxil = s.finish();
        #[cfg(windows)]
        if let Ok(mut v) = crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        ) {
            let mut dxil = dxil;
            v.validate(&mut dxil).unwrap();
        }
        #[cfg(not(windows))]
        drop(dxil);
    }

    #[test]
    fn retype_float_phis_rejects_signaling_nan_bits() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_snan, k_inf) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x7f80_0001),
            k.m.i32(0x7f80_0000),
        );
        let sel_in = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::EQ, sel_in, k0);
        let (br_a, br_b, head, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(k.b, Term::CondBr(cond, br_a, br_b));
        k.m.terminate(br_a, Term::Br(head));
        k.m.terminate(br_b, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let snan_phi = k.m.phi(head, i32t);
        let inf_phi = k.m.phi(head, i32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let snan_f = k.m.cast(head, Cast::Bitcast, snan_phi, f32t);
        let snan_next = k.m.bin(head, Bin::Add, snan_f, one_f);
        let snan_next_i = k.m.cast(head, Cast::Bitcast, snan_next, i32t);
        let inf_f = k.m.cast(head, Cast::Bitcast, inf_phi, f32t);
        let inf_next = k.m.bin(head, Bin::Add, inf_f, one_f);
        let inf_next_i = k.m.cast(head, Cast::Bitcast, inf_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_a), (k0, br_b), (next_idx, head)]);
        k.m.set_phi(
            snan_phi,
            vec![(k_snan, br_a), (k_inf, br_b), (snan_next_i, head)],
        );
        k.m.set_phi(
            inf_phi,
            vec![(k_inf, br_a), (k_inf, br_b), (inf_next_i, head)],
        );

        let snan_out = k.m.cast(exit, Cast::Bitcast, snan_phi, f32t);
        let inf_out = k.m.cast(exit, Cast::Bitcast, inf_phi, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, snan_out, inf_out);
        let sum_i = k.m.cast(exit, Cast::FpToUi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD | CFG);
        let V::Inst(snan_id) = snan_phi else { unreachable!() };
        let V::Inst(inf_id) = inf_phi else { unreachable!() };
        assert_eq!(k.m.insts[snan_id as usize].ty, i32t, "sNaN incoming phi must remain i32");
        assert_eq!(k.m.insts[inf_id as usize].ty, f32t, "Inf incoming phi may retype to f32");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_prunes_candidates_feeding_unretyped_cyclic_i32_phi() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_f = k.m.cast(k.b, Cast::Bitcast, init_bits, f32t);
        let init_i = k.m.cast(k.b, Cast::Bitcast, init_f, i32t);

        let loop1 = k.m.new_block();
        let loop2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(loop1));

        let idx = k.m.phi(loop1, i32t);
        let p = k.m.phi(loop1, i32t);
        let s = k.m.phi(loop1, i32t);
        let p_f = k.m.cast(loop1, Cast::Bitcast, p, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let p_next_f = k.m.bin(loop1, Bin::Add, p_f, one_f);
        let p_next_i = k.m.cast(loop1, Cast::Bitcast, p_next_f, i32t);
        let next_idx = k.m.bin(loop1, Bin::Add, idx, k1);
        let more1 = k.m.cmp(loop1, pred::IULT, next_idx, k1);
        k.m.terminate(loop1, Term::CondBr(more1, loop1, loop2));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, loop1)]);
        k.m.set_phi(p, vec![(init_i, k.b), (p_next_i, loop1)]);
        k.m.set_phi(s, vec![(init_i, k.b), (p, loop1)]);

        // Cyclic `i32` consumer PHI `q` never reaches a bitcast user, so it stays `i32`.
        // `p` feeds `q`, and `s` consumes `p`; both must be pruned so no dangling `f32`
        // edge enters `q` and no unresolved `s` input remains.
        let q = k.m.phi(loop2, i32t);
        let more2 = k.m.cmp(loop2, pred::IULT, init_bits, k1);
        k.m.set_phi(q, vec![(p, loop1), (q, loop2)]);
        k.m.terminate(loop2, Term::CondBr(more2, loop2, exit));

        let p_out = k.m.cast(exit, Cast::Bitcast, p, f32t);
        let s_out = k.m.cast(exit, Cast::Bitcast, s, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, p_out, s_out);
        let sum_i = k.m.cast(exit, Cast::FpToSi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(!k.m.retype_float_phis());
        for phi_v in [p, s, q] {
            let V::Inst(id) = phi_v else { unreachable!() };
            let phi_ty = k.m.insts[id as usize].ty;
            assert_eq!(phi_ty, i32t, "PHI {id} must stay i32");
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            for &(v, _) in inc {
                assert_eq!(
                    k.m.type_of(v),
                    phi_ty,
                    "PHI {id} incoming {v:?} must match PHI type"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn bitcast_carriers_retype_select_chains_and_preserve_snan() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let raw_a = k.m.call(k.b, k.reads, vec![k0, k0]);
        let raw_b = k.m.call(k.b, k.reads, vec![k0, k1]);
        let fa = k.m.cast(k.b, Cast::Bitcast, raw_a, f32t);
        let fb = k.m.cast(k.b, Cast::Bitcast, raw_b, f32t);
        let ia = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
        let ib = k.m.cast(k.b, Cast::Bitcast, fb, i32t);
        let c1 = k.m.cmp(k.b, pred::EQ, raw_a, k0);
        let c2 = k.m.cmp(k.b, pred::EQ, raw_b, k1);
        let s1 = k.m.select(k.b, c1, ia, ib);
        let k_one_bits = k.m.i32(1.0f32.to_bits());
        let s2 = k.m.select(k.b, c2, s1, k_one_bits);
        let out_f = k.m.cast(k.b, Cast::Bitcast, s2, f32t);
        let out_i = k.m.cast(k.b, Cast::FpToSi, out_f, i32t);
        k.m.call(k.b, k.writes, vec![k0, out_i]);
        k.m.terminate(k.b, Term::Ret);

        assert!(k.m.retype_bitcast_carriers_all());
        for s in [s1, s2] {
            let V::Inst(id) = s else { unreachable!() };
            assert_eq!(k.m.insts[id as usize].ty, f32t, "select {id} should retype to f32");
        }
        k.m.write();
    }

    #[test]
    fn retype_raw_buffer_loads_converts_int_only_loads() {
        let mut m = Module::default();
        let (i32t, f32t, i8t) = (m.int(32), m.float(), m.int(8));
        let i8p = m.ptr(i8t);
        let voidt = m.void();
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_ret_f32 = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let f_ty = m.ty(TypeDef::Func(
            res_ret_f32,
            vec![i32t, handle_ty, i32t, i32t, i8t, i32t],
        ));
        let f_load = m.function("dx.op.rawBufferLoad.f32", f_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![i32t]));
        let f_sink = m.function("sink", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        let _main = m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (k139, k0, k4) = (m.i32(139), m.i32(0), m.i32(4));
        let mask1 = m.i8(1);
        let undef_i32 = m.undef(i32t);
        let undef_h = m.undef(handle_ty);
        let load = m.call(b, f_load, vec![k139, undef_h, k0, undef_i32, mask1, k4]);
        let ext = m.extract(b, load, 0);
        let bc = m.cast(b, Cast::Bitcast, ext, i32t);
        m.call(b, f_sink, vec![bc]);
        m.terminate(b, Term::Ret);

        assert!(m.retype_raw_buffer_loads(false));
        let V::Inst(lid) = load else { unreachable!() };
        let Op::Call(f, _) = m.insts[lid as usize].op else {
            panic!();
        };
        assert_eq!(m.funcs[f as usize].name, "dx.op.rawBufferLoad.i32");
        let V::Inst(eid) = ext else { unreachable!() };
        assert_eq!(m.insts[eid as usize].ty, i32t);
        m.write();
    }

    #[test]
    fn select_canonicalization_and_lshr_and_ubfe_fusion() {
        let mut k = kit();
        let (k0, k1, k8, k255) = (k.m.i32(0), k.m.i32(1), k.m.i32(8), k.m.i32(255));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let c = k.m.cmp(k.b, pred::EQ, x, k0);
        let t_true = k.m.bool(true);
        let nc = k.m.bin(k.b, Bin::Xor, c, t_true);
        let sel = k.m.select(k.b, nc, x, y);
        let sh = k.m.bin(k.b, Bin::LShr, sel, k8);
        let masked = k.m.bin(k.b, Bin::And, sh, k255);
        k.m.call(k.b, k.writes, vec![k0, masked]);
        k.m.terminate(k.b, Term::Ret);

        k.m.optimise(DEAD | FOLD | NATIVE_BFE | BITCAST_CARRIERS);
        let has_xor = k.m.blocks[0]
            .body
            .iter()
            .any(|&id| matches!(k.m.insts[id as usize].op, Op::Bin(Bin::Xor, _, _)));
        assert!(!has_xor, "xor i1 c, true should be folded into swapped select");
        let has_ubfe = k.m.blocks[0].body.iter().any(|&id| {
            matches!(&k.m.insts[id as usize].op, Op::Call(f, args)
                if k.m.funcs[*f as usize].name == "dx.op.tertiary.i32"
                && k.m.int_k(args[0]) == Some((32, 52))
                && k.m.int_k(args[1]) == Some((32, 8))
                && k.m.int_k(args[2]) == Some((32, 8)))
        });
        assert!(has_ubfe, "single-use (x >> 8) & 255 should fuse to Ubfe(8, 8, x)");
        k.m.write();
    }

    #[test]
    fn mincut_retypes_mixed_carrier_component_and_wave_read() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let f_in_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
        let f_in = m.function("src_f", f_in_ty, Some(Attr::ReadOnly), false);
        let f_cond_ty = m.ty(TypeDef::Func(i32t, vec![i32t]));
        let f_cond = m.function("src_i", f_cond_ty, Some(Attr::ReadOnly), false);
        let f_wave_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let f_wave = m.function(
            "dx.op.waveReadLaneFirst.i32",
            f_wave_ty,
            Some(Attr::NoUnwind),
            false,
        );
        let sink_f_ty = m.ty(TypeDef::Func(voidt, vec![f32t]));
        let sink_f = m.function("sink_f", sink_f_ty, None, false);
        let sink_i_ty = m.ty(TypeDef::Func(voidt, vec![i32t]));
        let sink_i = m.function("sink_i", sink_i_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        let _main = m.function("main", main_ty, None, true);

        let b = m.new_block();
        let (k0, k1, k118) = (m.i32(0), m.i32(1), m.i32(118));
        let fa = m.call(b, f_in, vec![k0]);
        let fb = m.call(b, f_in, vec![k1]);
        let ia = m.cast(b, Cast::Bitcast, fa, i32t);
        let ib = m.cast(b, Cast::Bitcast, fb, i32t);
        let ci = m.call(b, f_cond, vec![k0]);
        let cond = m.cmp(b, pred::NE, ci, k0);
        let sel = m.select(b, cond, ia, ib);
        let wr = m.call(b, f_wave, vec![k118, sel]);
        let out_f = m.cast(b, Cast::Bitcast, wr, f32t);
        m.call(b, sink_f, vec![out_f]);
        // One non-bitcast i32 user on `sel`: pure retyping rejects this component,
        // but exact min-cut retypes `sel` + `wr` to float (3 bitcasts removed, 1 added).
        m.call(b, sink_i, vec![sel]);
        m.terminate(b, Term::Ret);

        assert!(m.retype_bitcast_carriers_mincut_all(false));
        m.drop_dead_insts();
        let V::Inst(wr_id) = wr else { unreachable!() };
        assert_eq!(m.insts[wr_id as usize].ty, f32t);
        let Op::Call(wf, _) = m.insts[wr_id as usize].op else {
            panic!();
        };
        assert_eq!(m.funcs[wf as usize].name, "dx.op.waveReadLaneFirst.f32");
        let bc_count = m.blocks[0]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cast(Cast::Bitcast, _)))
            .count();
        assert_eq!(bc_count, 1, "expected exactly 1 boundary bitcast for sink_i");
        m.write();
    }

    #[test]
    fn fold_float_bit_patterns_rewrites_isnan_ord_fabs_and_abs_zero() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let i1t = m.ty(TypeDef::Int(1));
        let voidt = m.ty(TypeDef::Void);
        let f_in_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
        let f_in = m.function("src_f", f_in_ty, Some(Attr::ReadOnly), false);
        let sink_b_ty = m.ty(TypeDef::Func(voidt, vec![i1t]));
        let sink_b = m.function("sink_b", sink_b_ty, None, false);
        let sink_f_ty = m.ty(TypeDef::Func(voidt, vec![f32t]));
        let sink_f = m.function("sink_f", sink_f_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        let _main = m.function("main", main_ty, None, true);

        let b = m.new_block();
        let (k0, k_abs, k_inf) = (m.i32(0), m.i32(0x7FFF_FFFF), m.i32(0x7F80_0000));
        let x = m.call(b, f_in, vec![k0]);
        let xi = m.cast(b, Cast::Bitcast, x, i32t);
        let ax = m.bin(b, Bin::And, xi, k_abs);
        let is_nan = m.cmp(b, pred::IUGT, ax, k_inf);
        let is_ord = m.cmp(b, pred::IULE, ax, k_inf);
        let is_zero = m.cmp(b, pred::EQ, ax, k0);
        let abs_f = m.cast(b, Cast::Bitcast, ax, f32t);
        m.call(b, sink_b, vec![is_nan]);
        m.call(b, sink_b, vec![is_ord]);
        m.call(b, sink_b, vec![is_zero]);
        m.call(b, sink_f, vec![abs_f]);
        m.terminate(b, Term::Ret);

        assert!(m.fold_float_bit_patterns(true));
        m.drop_dead_insts();
        let V::Inst(nan_id) = is_nan else { unreachable!() };
        let V::Inst(ord_id) = is_ord else { unreachable!() };
        let V::Inst(zero_id) = is_zero else { unreachable!() };
        let V::Inst(abs_id) = abs_f else { unreachable!() };
        assert!(matches!(m.insts[nan_id as usize].op, Op::Cmp(pred::UNO, _, _)));
        assert!(matches!(m.insts[ord_id as usize].op, Op::Cmp(pred::ORD, _, _)));
        assert!(matches!(m.insts[zero_id as usize].op, Op::Cmp(pred::OEQ, _, _)));
        assert!(matches!(&m.insts[abs_id as usize].op, Op::Call(f, args)
            if m.funcs[*f as usize].name == "dx.op.unary.f32"
            && m.int_k(args[0]) == Some((32, 6))));
        m.write();
    }

    #[test]
    fn cost_based_raw_buffer_load_retypes_mixed_lanes() {
        let mut m = Module::default();
        let (i32t, f32t, i8t) = (m.int(32), m.float(), m.int(8));
        let i8p = m.ptr(i8t);
        let voidt = m.void();
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let res_ret_f32 = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let f_ty = m.ty(TypeDef::Func(
            res_ret_f32,
            vec![i32t, handle_ty, i32t, i32t, i8t, i32t],
        ));
        let f_load = m.function("dx.op.rawBufferLoad.f32", f_ty, Some(Attr::ReadOnly), false);
        let sink_i_ty = m.ty(TypeDef::Func(voidt, vec![i32t]));
        let sink_i = m.function("sink_i", sink_i_ty, None, false);
        let sink_f_ty = m.ty(TypeDef::Func(voidt, vec![f32t]));
        let sink_f = m.function("sink_f", sink_f_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        let _main = m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (k139, k0, k4) = (m.i32(139), m.i32(0), m.i32(4));
        let mask15 = m.i8(15);
        let undef_i32 = m.undef(i32t);
        let undef_h = m.undef(handle_ty);
        let load = m.call(b, f_load, vec![k139, undef_h, k0, undef_i32, mask15, k4]);
        let e0 = m.extract(b, load, 0);
        let e1 = m.extract(b, load, 1);
        let e2 = m.extract(b, load, 2);
        let e3 = m.extract(b, load, 3);
        let b0 = m.cast(b, Cast::Bitcast, e0, i32t);
        let b1 = m.cast(b, Cast::Bitcast, e1, i32t);
        let b2 = m.cast(b, Cast::Bitcast, e2, i32t);
        m.call(b, sink_i, vec![b0]);
        m.call(b, sink_i, vec![b1]);
        m.call(b, sink_i, vec![b2]);
        m.call(b, sink_f, vec![e3]);
        m.terminate(b, Term::Ret);

        assert!(!m.retype_raw_buffer_loads(false), "strict mode must skip mixed lanes");
        assert!(m.retype_raw_buffer_loads(true), "cost-based mode should retype 3 i32 vs 1 f32");
        let V::Inst(lid) = load else { unreachable!() };
        let Op::Call(f, _) = m.insts[lid as usize].op else {
            panic!();
        };
        assert_eq!(m.funcs[f as usize].name, "dx.op.rawBufferLoad.i32");
        let bc_count = m.blocks[0]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cast(Cast::Bitcast, _)))
            .count();
        assert_eq!(bc_count, 1, "expected 1 i32->f32 bitcast on lane 3 instead of 3 f32->i32");
        m.write();
    }

    #[test]
    fn deep_nz_drops_max_min_fixup_feeding_legacy_mul_guard() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let src_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
        let src = m.function("src_f", src_ty, Some(Attr::ReadOnly), false);
        let binf_ty = m.ty(TypeDef::Func(f32t, vec![i32t, f32t, f32t]));
        let binf = m.function("dx.op.binary.f32", binf_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![f32t]));
        let sink = m.function("sink_f", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        let _main = m.function("main", main_ty, None, true);

        let b = m.new_block();
        let (k0, k1, k2, k35, k_abs) = (m.i32(0), m.i32(1), m.i32(2), m.i32(35), m.i32(0x7FFF_FFFF));
        let f0 = m.f32(0);
        let a = m.call(b, src, vec![k0]);
        let bv = m.call(b, src, vec![k1]);
        let y = m.call(b, src, vec![k2]);
        let fmax = m.call(b, binf, vec![k35, a, bv]);
        let ia = m.cast(b, Cast::Bitcast, a, i32t);
        let ib = m.cast(b, Cast::Bitcast, bv, i32t);
        let or_ab = m.bin(b, Bin::Or, ia, ib);
        let mag = m.bin(b, Bin::And, or_ab, k_abs);
        let both_zero = m.cmp(b, pred::EQ, mag, k0);
        let and_ab = m.bin(b, Bin::And, ia, ib);
        let zero_f = m.cast(b, Cast::Bitcast, and_ab, f32t);
        let mm = m.select(b, both_zero, zero_f, fmax);
        // Feed `mm` into a v_mul_legacy_f32 guarded multiply with unknown `y`.
        let prod = m.bin(b, Bin::Mul, mm, y);
        let z_mm = m.cmp(b, pred::OEQ, mm, f0);
        let z_y = m.cmp(b, pred::OEQ, y, f0);
        let z_any = m.bin(b, Bin::Or, z_mm, z_y);
        let res = m.select(b, z_any, f0, prod);
        m.call(b, sink, vec![res]);
        m.terminate(b, Term::Ret);

        assert!(m.simplify_legacy_mul(true, true, false, false, false, false));
        m.drop_dead_insts();
        let sel_count = m.blocks[0]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(_, _, _)))
            .count();
        assert_eq!(sel_count, 1, "max_min zero fixup select should be dropped, leaving only legacy_mul guard");
        m.write();
    }

    #[test]
    fn guarded_fuse_deep_i1_select_unwraps_guarded_uses() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let voidt = m.ty(TypeDef::Void);
        let src_ty = m.ty(TypeDef::Func(i32t, vec![i32t]));
        let src = m.function("src_i", src_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![i32t]));
        let sink = m.function("sink_i", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        let _main = m.function("main", main_ty, None, true);

        let b = m.new_block();
        let (k0, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
        let a = m.call(b, src, vec![k0]);
        let old = m.call(b, src, vec![k1]);
        let p_in = m.call(b, src, vec![k2]);
        let q_in = m.call(b, src, vec![k3]);
        let p = m.cmp(b, pred::NE, p_in, k0);
        let q = m.cmp(b, pred::NE, q_in, k0);
        // exec = select(p, false, q) == (!p && q)
        let f_const = m.bool(false);
        let exec = m.select(b, p, f_const, q);
        // Guarded under q, then consumed only under exec (which implies q == true and p == false).
        let v1 = m.select(b, q, a, old);
        let v2 = m.select(b, p, k4, v1);
        let out = m.select(b, exec, v2, old);
        m.call(b, sink, vec![out]);
        m.terminate(b, Term::Ret);

        m.optimise(DEAD | FOLD | CFG | GUARDED_FUSE);
        let sel_count = m.blocks[0]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(_, _, _)))
            .count();
        // Only `exec = select(p, false, q)` and `out = select(exec, a, old)` remain.
        assert_eq!(sel_count, 2, "inner selects guarded by q and p should unwrap under select(p, false, q)");
        m.write();
    }

    #[test]
    fn guarded_fuse_dxil_fmad_imad_minmax_bfe_bfi() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let src_i_ty = m.ty(TypeDef::Func(i32t, vec![i32t]));
        let src_i = m.function("src_i", src_i_ty, Some(Attr::ReadOnly), false);
        let src_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
        let src_f = m.function("src_f", src_f_ty, Some(Attr::ReadOnly), false);
        let sink_i_ty = m.ty(TypeDef::Func(voidt, vec![i32t]));
        let sink_i = m.function("sink_i", sink_i_ty, None, false);
        let sink_f_ty = m.ty(TypeDef::Func(voidt, vec![f32t]));
        let sink_f = m.function("sink_f", sink_f_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        let _main = m.function("main", main_ty, None, true);

        let b = m.new_block();
        let (k0, k1, k2, k8, k16, k24, km16) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(8),
            m.i32(16),
            m.i32(24),
            m.i32(0xFFFF),
        );
        let ia = m.call(b, src_i, vec![k0]);
        let ib = m.call(b, src_i, vec![k1]);
        let ic = m.call(b, src_i, vec![k2]);
        let fa = m.call(b, src_f, vec![k0]);
        let fb = m.call(b, src_f, vec![k1]);
        let fc = m.call(b, src_f, vec![k2]);

        // FMad
        let fmul = m.bin(b, Bin::Mul, fa, fb);
        let fmad = m.bin(b, Bin::Add, fmul, fc);
        // IMad
        let imul = m.bin(b, Bin::Mul, ia, ib);
        let imad = m.bin(b, Bin::Add, imul, ic);
        // IMin
        let cmp = m.cmp(b, pred::SLT, ia, ib);
        let imin = m.select(b, cmp, ia, ib);
        // Ibfe: (ia << 8) >>s 24 -> Ibfe(8, 16, ia)
        let shl8 = m.bin(b, Bin::Shl, ia, k8);
        let ibfe = m.bin(b, Bin::AShr, shl8, k24);
        // Bfi: (ia & 0xFFFF) | (ib << 16) -> Bfi(16, 16, ib, ia)
        let lo = m.bin(b, Bin::And, ia, km16);
        let hi = m.bin(b, Bin::Shl, ib, k16);
        let bfi = m.bin(b, Bin::Or, lo, hi);

        m.call(b, sink_f, vec![fmad]);
        m.call(b, sink_i, vec![imad]);
        m.call(b, sink_i, vec![imin]);
        m.call(b, sink_i, vec![ibfe]);
        m.call(b, sink_i, vec![bfi]);
        m.terminate(b, Term::Ret);

        m.optimise(DEAD | FOLD | GUARDED_FUSE);
        let has_call = |name: &str, code: u64| {
            m.blocks[0].body.iter().any(|&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, args)
                    if m.funcs[*f as usize].name == name && m.int_k(args[0]) == Some((32, code)))
            })
        };
        assert!(has_call("dx.op.tertiary.f32", 46), "expected FMad");
        assert!(has_call("dx.op.tertiary.i32", 48), "expected IMad");
        assert!(has_call("dx.op.binary.i32", 38), "expected IMin");
        assert!(has_call("dx.op.tertiary.i32", 51), "expected Ibfe");
        assert!(has_call("dx.op.quaternary.i32", 53), "expected Bfi");
        m.write();
    }

    #[test]
    fn guarded_fuse_preserves_fp_contraction_for_geometry_stages() {
        let build = |reuse_mul: bool, use_vertex_output: bool| {
            let mut m = Module::default();
            if !use_vertex_output {
                m.preserve_fp_contraction = true;
            }
            let i8t = m.ty(TypeDef::Int(8));
            let i32t = m.ty(TypeDef::Int(32));
            let f32t = m.ty(TypeDef::Float);
            let voidt = m.ty(TypeDef::Void);
            let src_i_ty = m.ty(TypeDef::Func(i32t, vec![i32t]));
            let src_i = m.function("src_i", src_i_ty, Some(Attr::ReadOnly), false);
            let src_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
            let src_f = m.function("src_f", src_f_ty, Some(Attr::ReadOnly), false);
            let sink_i_ty = m.ty(TypeDef::Func(voidt, vec![i32t]));
            let sink_i = m.function("sink_i", sink_i_ty, None, false);
            let sink_f_ty = m.ty(TypeDef::Func(voidt, vec![f32t]));
            let sink_f = m.function("sink_f", sink_f_ty, None, false);
            let sv_ty = m.ty(TypeDef::Func(voidt, vec![i32t, i32t, i32t, i8t, f32t, i32t]));
            let sv_out = if use_vertex_output {
                Some(m.function("dx.op.storeVertexOutput.f32", sv_ty, Some(Attr::NoUnwind), false))
            } else {
                None
            };
            let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
            let _main = m.function("main", main_ty, None, true);

            let b = m.new_block();
            let (k0, k1, k2, k171) = (m.i32(0), m.i32(1), m.i32(2), m.i32(171));
            let c0 = m.i8(0);
            let a = m.call(b, src_f, vec![k0]);
            let x = m.call(b, src_f, vec![k1]);
            let c = m.call(b, src_f, vec![k2]);
            let prod = m.bin(b, Bin::Mul, a, x);
            let pos = m.bin(b, Bin::Add, prod, c);
            let k3 = m.f32(3.0f32.to_bits());
            let sub_k = m.bin(b, Bin::Sub, prod, k3);
            if let Some(sv) = sv_out {
                m.call(b, sv, vec![k171, k0, k0, c0, pos, k0]);
            } else {
                m.call(b, sink_f, vec![pos]);
            }
            if reuse_mul {
                m.call(b, sink_f, vec![sub_k]);
            }
            // Integer IMad must still fuse even when FMad contraction is disabled.
            let ia = m.call(b, src_i, vec![k0]);
            let ib = m.call(b, src_i, vec![k1]);
            let ic = m.call(b, src_i, vec![k2]);
            let imul = m.bin(b, Bin::Mul, ia, ib);
            let imad = m.bin(b, Bin::Add, imul, ic);
            m.call(b, sink_i, vec![imad]);
            m.terminate(b, Term::Ret);
            m.optimise(DEAD | FOLD | GUARDED_FUSE);
            m
        };

        for (reuse_mul, use_vo) in [(false, false), (true, false), (false, true), (true, true)] {
            let m = build(reuse_mul, use_vo);
            let has_call = |name: &str, op: u32| {
                m.insts.iter().any(|inst| {
                    matches!(&inst.op, Op::Call(f, args)
                        if m.funcs[*f as usize].name == name
                            && args.first().and_then(|&a| m.int_k(a)).is_some_and(|(_, k)| k == u64::from(op)))
                })
            };
            assert!(
                !has_call("dx.op.tertiary.f32", 46),
                "geometry/position stages must never contract fmul+fadd into FMad (reuse_mul={reuse_mul}, use_vo={use_vo})"
            );
            assert!(
                has_call("dx.op.tertiary.i32", 48),
                "integer IMad must still fuse when FMad contraction is disabled"
            );
            m.write();
        }
    }

    #[test]
    fn guarded_fuse_fneg_fcmp_and_icmp_select_folds() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let src_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
        let src_f = m.function("src_f", src_f_ty, Some(Attr::ReadOnly), false);
        let un_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t, f32t]));
        let un_f = m.function("dx.op.unary.f32", un_f_ty, Some(Attr::ReadNone), false);
        let sink_f_ty = m.ty(TypeDef::Func(voidt, vec![f32t]));
        let sink_f = m.function("sink_f", sink_f_ty, None, false);
        let sink_i_ty = m.ty(TypeDef::Func(voidt, vec![i32t]));
        let sink_i = m.function("sink_i", sink_i_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        let _main = m.function("main", main_ty, None, true);

        let b = m.new_block();
        let (k0, k1, k6) = (m.i32(0), m.i32(1), m.i32(6));
        let f0 = m.f32(0);
        let fneg0 = m.f32(0x8000_0000);
        let f2 = m.f32(2.0f32.to_bits());
        let x = m.call(b, src_f, vec![k0]);
        let y = m.call(b, src_f, vec![k1]);

        let ny = m.bin(b, Bin::Sub, fneg0, y);
        let sub_via_add = m.bin(b, Bin::Add, x, ny); // -> fsub x, y
        let mul_const_neg = m.bin(b, Bin::Mul, f2, ny); // -> fmul -2.0, y
        let abs_neg = m.call(b, un_f, vec![k6, ny]); // -> FAbs(y)
        let eq0 = m.cmp(b, pred::OEQ, x, f0);
        let sel01 = m.select(b, eq0, k1, k0);
        let is1 = m.cmp(b, pred::EQ, sel01, k1); // -> eq0
        let z = m.cast(b, Cast::ZExt, is1, i32t);

        m.call(b, sink_f, vec![sub_via_add]);
        m.call(b, sink_f, vec![mul_const_neg]);
        m.call(b, sink_f, vec![abs_neg]);
        m.call(b, sink_i, vec![z]);
        m.terminate(b, Term::Ret);

        m.optimise(DEAD | FOLD | GUARDED_FUSE);
        let has_sel = m.blocks[0]
            .body
            .iter()
            .any(|&id| matches!(m.insts[id as usize].op, Op::Select(_, _, _)));
        let has_fneg = m.blocks[0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Bin(Bin::Sub, lhs, _) if m.float_bits_k(lhs) == Some(0x8000_0000))
        });
        assert!(!has_sel, "icmp eq (select c, 1, 0), 1 should fold to c");
        assert!(!has_fneg, "fneg folded into fsub, fmul(-2.0, y), and FAbs(y) should be dead");
        m.write();
    }

    #[test]
    fn guarded_fuse_x_times_x_and_nested_select_merge() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let src_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
        let src_f = m.function("src_f", src_f_ty, Some(Attr::ReadOnly), false);
        let src_i_ty = m.ty(TypeDef::Func(i32t, vec![i32t]));
        let src_i = m.function("src_i", src_i_ty, Some(Attr::ReadOnly), false);
        let sink_f_ty = m.ty(TypeDef::Func(voidt, vec![f32t]));
        let sink_f = m.function("sink_f", sink_f_ty, None, false);
        let sink_i_ty = m.ty(TypeDef::Func(voidt, vec![i32t]));
        let sink_i = m.function("sink_i", sink_i_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        let _main = m.function("main", main_ty, None, true);

        let b = m.new_block();
        let (k0, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
        let f0 = m.f32(0);
        let f_half = m.f32(0.5f32.to_bits());
        let x = m.call(b, src_f, vec![k0]);
        // legacy_mul(x, 0.5) feeding x*x: (-0.0)*(-0.0) == +0.0 unconditionally!
        let prod = m.bin(b, Bin::Mul, x, f_half);
        let zx = m.cmp(b, pred::OEQ, x, f0);
        let g = m.select(b, zx, f0, prod);
        let sq = m.bin(b, Bin::Mul, g, g);
        m.call(b, sink_f, vec![sq]);

        // Two nested selects sharing (c1, c2) -> 1 shared `and` + 2 selects (instead of 4 selects).
        let a1 = m.call(b, src_i, vec![k0]);
        let a2 = m.call(b, src_i, vec![k1]);
        let b1 = m.call(b, src_i, vec![k2]);
        let b2 = m.call(b, src_i, vec![k3]);
        let c1 = m.cmp(b, pred::NE, a1, k0);
        let c2 = m.cmp(b, pred::NE, a2, k0);
        let s1_in = m.select(b, c2, a1, b1);
        let s1 = m.select(b, c1, s1_in, b1);
        let s2_in = m.select(b, c2, a2, b2);
        let s2 = m.select(b, c1, s2_in, b2);
        m.call(b, sink_i, vec![s1]);
        m.call(b, sink_i, vec![s2]);
        m.terminate(b, Term::Ret);

        m.optimise(DEAD | FOLD | CFG | FINITE_MUL | BIT_ALG | MINCUT_RETYPE | GUARDED_FUSE);
        let sel_count = m.blocks[0]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(_, _, _)))
            .count();
        assert_eq!(sel_count, 2, "x*x legacy_mul guard should vanish and 4 nested selects should merge to 2");
        m.write();
    }

    #[test]
    fn ms_ps_hot_quad_read_lane_at_retypes_to_f32() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let src_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
        let src_f = m.function("src_f", src_f_ty, Some(Attr::ReadOnly), false);
        let quad_i_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t, i32t]));
        let quad_i = m.function("dx.op.quadReadLaneAt.i32", quad_i_ty, Some(Attr::ReadOnly), false);
        let sink_f_ty = m.ty(TypeDef::Func(voidt, vec![f32t]));
        let sink_f = m.function("sink_f", sink_f_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        let _main = m.function("main", main_ty, None, true);

        let b = m.new_block();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k122 = m.i32(122);
        let x = m.call(b, src_f, vec![k0]);
        let xi = m.cast(b, Cast::Bitcast, x, i32t);
        let q0 = m.call(b, quad_i, vec![k122, xi, k0]);
        let q1 = m.call(b, quad_i, vec![k122, xi, k1]);
        let f0 = m.cast(b, Cast::Bitcast, q0, f32t);
        let f1 = m.cast(b, Cast::Bitcast, q1, f32t);
        let diff = m.bin(b, Bin::Sub, f1, f0);
        m.call(b, sink_f, vec![diff]);
        m.terminate(b, Term::Ret);

        let before: Vec<_> = (0..8)
            .map(|seed| super::super::interp::run(&m, seed, 10_000))
            .collect();
        m.optimise(DEAD | FOLD | CFG | MINCUT_RETYPE | MS_PS_HOT);
        let bc_count = m.blocks[0]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cast(Cast::Bitcast, _)))
            .count();
        let quad_f_count = m.blocks[0]
            .body
            .iter()
            .filter(|&&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, _)
                    if m.funcs[*f as usize].name == "dx.op.quadReadLaneAt.f32")
            })
            .count();
        assert_eq!(bc_count, 0, "all float<->i32 bitcasts around quadReadLaneAt should vanish");
        assert_eq!(quad_f_count, 2, "both quadReadLaneAt.i32 should retype to .f32");
        for (seed, exp) in before.iter().enumerate() {
            let got = super::super::interp::run(&m, seed as u64, 10_000);
            assert!(got.finished && exp.effects == got.effects, "quadReadLaneAt retyping must be bit-exact for seed {seed}");
        }
        m.write();
    }

    #[test]
    fn ms_ps_hot_hoists_const_heap_handle_and_is_helper_lane() {
        let mut m = Module::default();
        let i1t = m.ty(TypeDef::Int(1));
        let i32t = m.ty(TypeDef::Int(32));
        let voidt = m.ty(TypeDef::Void);
        let handle_ty = m.ty(TypeDef::Struct(Some("dx.types.Handle".into()), vec![i32t]));
        let src_i_ty = m.ty(TypeDef::Func(i32t, vec![i32t]));
        let src_i = m.function("src_i", src_i_ty, Some(Attr::ReadOnly), false);
        let heap_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, i32t, i1t, i1t]));
        let heap_fn = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let helper_ty = m.ty(TypeDef::Func(i1t, vec![i32t]));
        let helper_fn = m.function("dx.op.isHelperLane.i1", helper_ty, Some(Attr::ReadOnly), false);
        let use_h_ty = m.ty(TypeDef::Func(voidt, vec![handle_ty, i1t]));
        let use_h = m.function("use_h", use_h_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        let _main = m.function("main", main_ty, None, true);

        let b0 = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();
        let b3 = m.new_block();
        let k0 = m.i32(0);
        let k64 = m.i32(64);
        let k218 = m.i32(218);
        let k221 = m.i32(221);
        let t = m.bool(true);
        let f = m.bool(false);

        let cond_v = m.call(b0, src_i, vec![k0]);
        let cond = m.cmp(b0, pred::NE, cond_v, k0);
        m.terminate(b0, Term::CondBr(cond, b1, b2));

        let h1 = m.call(b1, heap_fn, vec![k218, k64, t, f]);
        let hl1 = m.call(b1, helper_fn, vec![k221]);
        m.call(b1, use_h, vec![h1, hl1]);
        m.terminate(b1, Term::Br(b3));

        let h2 = m.call(b2, heap_fn, vec![k218, k64, t, f]);
        let hl2 = m.call(b2, helper_fn, vec![k221]);
        m.call(b2, use_h, vec![h2, hl2]);
        m.terminate(b2, Term::Br(b3));

        m.terminate(b3, Term::Ret);

        m.optimise(DEAD | FOLD | REUSE | HOIST | MS_PS_HOT);
        let count_fn = |name: &str| {
            m.blocks
                .iter()
                .flat_map(|blk| blk.body.iter())
                .filter(|&&id| matches!(&m.insts[id as usize].op, Op::Call(fid, _) if m.funcs[*fid as usize].name == name))
                .count()
        };
        assert_eq!(count_fn("dx.op.createHandleFromHeap"), 1, "const-index createHandleFromHeap should hoist and merge");
        assert_eq!(count_fn("dx.op.isHelperLane.i1"), 1, "isHelperLane should hoist and merge as pure");
        m.write();
    }

    #[test]
    fn ms_ps_hot_eliminates_fabs_fmax_zero_fixup() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let src_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
        let src_f = m.function("src_f", src_f_ty, Some(Attr::ReadOnly), false);
        let unary_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t, f32t]));
        let unary_f = m.function("dx.op.unary.f32", unary_f_ty, Some(Attr::ReadNone), false);
        let binary_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t, f32t, f32t]));
        let binary_f = m.function("dx.op.binary.f32", binary_f_ty, Some(Attr::ReadNone), false);
        let sink_f_ty = m.ty(TypeDef::Func(voidt, vec![f32t]));
        let sink_f = m.function("sink_f", sink_f_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        let _main = m.function("main", main_ty, None, true);

        let b = m.new_block();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k6 = m.i32(6);
        let k35 = m.i32(35);
        let mask = m.i32(0x7FFF_FFFF);
        let x = m.call(b, src_f, vec![k0]);
        let y = m.call(b, src_f, vec![k1]);
        let ax = m.call(b, unary_f, vec![k6, x]);
        let ay = m.call(b, unary_f, vec![k6, y]);
        let bx = m.cast(b, Cast::Bitcast, x, i32t);
        let by = m.cast(b, Cast::Bitcast, y, i32t);
        let ix = m.bin(b, Bin::And, mask, bx);
        let iy = m.bin(b, Bin::And, mask, by);
        let fmax = m.call(b, binary_f, vec![k35, ax, ay]);
        let or_xy = m.bin(b, Bin::Or, ix, iy);
        let eq0 = m.cmp(b, pred::EQ, or_xy, k0);
        let and_xy = m.bin(b, Bin::And, ix, iy);
        let zf = m.cast(b, Cast::Bitcast, and_xy, f32t);
        let res = m.select(b, eq0, zf, fmax);
        m.call(b, sink_f, vec![res]);
        m.terminate(b, Term::Ret);

        let before: Vec<_> = (0..8)
            .map(|seed| super::super::interp::run(&m, seed, 10_000))
            .collect();
        m.optimise(DEAD | FOLD | FINITE_MUL | BIT_ALG | MINCUT_RETYPE | MS_PS_HOT);
        let sel_count = m.blocks[0]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(_, _, _)))
            .count();
        assert_eq!(sel_count, 0, "FMax(FAbs(x), FAbs(y)) signed-zero fixup should be eliminated");
        for (seed, exp) in before.iter().enumerate() {
            let got = super::super::interp::run(&m, seed as u64, 10_000);
            assert!(got.finished && exp.effects == got.effects, "FAbs FMax fixup elimination must be bit-exact for seed {seed}");
        }
        m.write();
    }

    #[test]
    fn ms_ps_hot_folds_fcmp_select_add_add_and_fcmp_combine() {
        let mut m = Module::default();
        let i1t = m.ty(TypeDef::Int(1));
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let src_i_ty = m.ty(TypeDef::Func(i32t, vec![i32t]));
        let src_i = m.function("src_i", src_i_ty, Some(Attr::ReadOnly), false);
        let src_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t]));
        let src_f = m.function("src_f", src_f_ty, Some(Attr::ReadOnly), false);
        let sink_i_ty = m.ty(TypeDef::Func(voidt, vec![i32t]));
        let sink_i = m.function("sink_i", sink_i_ty, None, false);
        let sink_b_ty = m.ty(TypeDef::Func(voidt, vec![i1t]));
        let sink_b = m.function("sink_b", sink_b_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        let _main = m.function("main", main_ty, None, true);

        let b = m.new_block();
        let k0 = m.i32(0);
        let k12 = m.i32(12);
        let k4 = m.i32(4);
        let f0 = m.f32(0.0f32.to_bits());
        let f1 = m.f32(1.0f32.to_bits());
        let fm1 = m.f32((-1.0f32).to_bits());

        let x = m.call(b, src_i, vec![k0]);
        let a1 = m.bin(b, Bin::Add, x, k12);
        let a2 = m.bin(b, Bin::Add, a1, k4);
        m.call(b, sink_i, vec![a2]);

        let c = m.cmp(b, pred::NE, x, k0);
        let s = m.select(b, c, f1, fm1);
        let eq0 = m.cmp(b, pred::OEQ, s, f0);
        m.call(b, sink_b, vec![eq0]);

        let fx = m.call(b, src_f, vec![k0]);
        let feq = m.cmp(b, pred::OEQ, fx, f0);
        let fgt = m.cmp(b, pred::OGT, fx, f0);
        let flt = m.cmp(b, pred::OLT, fx, f0);
        let ge = m.bin(b, Bin::Or, feq, fgt);
        let ne_ord = m.bin(b, Bin::Or, flt, fgt);
        m.call(b, sink_b, vec![ge]);
        m.call(b, sink_b, vec![ne_ord]);
        m.terminate(b, Term::Ret);

        let before: Vec<_> = (0..8)
            .map(|seed| super::super::interp::run(&m, seed, 10_000))
            .collect();
        m.optimise(DEAD | FOLD | MS_PS_HOT);
        let has_add16 = m.blocks[0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Bin(Bin::Add, _, k) if m.int_k(k) == Some((32, 16)))
        });
        let has_oge = m.blocks[0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Cmp(pred::OGE, _, _))
        });
        let has_one = m.blocks[0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Cmp(pred::ONE, _, _))
        });
        assert!(has_add16, "add(add(x, 12), 4) should fold to add(x, 16)");
        assert!(has_oge, "or(fcmp oeq, fcmp ogt) should fold to fcmp oge");
        assert!(!has_one, "or(fcmp olt, fcmp ogt) must NOT emit pred::ONE (AMD driver bug)");
        for (seed, exp) in before.iter().enumerate() {
            let got = super::super::interp::run(&m, seed as u64, 10_000);
            assert!(got.finished && exp.effects == got.effects, "algebraic folds must be bit-exact for seed {seed}");
        }
        m.write();
    }

    #[test]
    fn cs_hot_lshr_or_add_and_64bit_funnel_shift() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let i64t = m.ty(TypeDef::Int(64));
        let voidt = m.ty(TypeDef::Void);
        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![i32t, i32t]));
        let sink = m.function("dx.op.testSink.i32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);

        let b = m.new_block();
        let k93 = m.i32(93);
        let k0 = m.i32(0);
        let x = m.call(b, tid, vec![k93, k0]);

        // 64-bit `(zext i32 x) << 8`, split into lo/hi, OR low offset 52, then page `(lo >> 16) | ((hi & 255) << 16)`.
        let z = m.cast(b, Cast::ZExt, x, i64t);
        let k8_64 = m.k(i64t, 64, 8);
        let k32_64 = m.k(i64t, 64, 32);
        let sh64 = m.bin(b, Bin::Shl, z, k8_64);
        let lo = m.cast(b, Cast::Trunc, sh64, i32t);
        let hi64 = m.bin(b, Bin::LShr, sh64, k32_64);
        let hi = m.cast(b, Cast::Trunc, hi64, i32t);
        let k52 = m.i32(52);
        let k16 = m.i32(16);
        let k255 = m.i32(255);
        let lo52 = m.bin(b, Bin::Or, lo, k52);
        let p_lo = m.bin(b, Bin::LShr, lo52, k16);
        let hi_m = m.bin(b, Bin::And, hi, k255);
        let p_hi = m.bin(b, Bin::Shl, hi_m, k16);
        let page = m.bin(b, Bin::Or, p_lo, p_hi);
        // Also test `lshr(add(lo, 64), 16)` where lo has low 8 bits zero -> no carry into bit 16.
        let k64 = m.i32(64);
        let lo64 = m.bin(b, Bin::Add, lo, k64);
        let p_add = m.bin(b, Bin::LShr, lo64, k16);
        m.call(b, sink, vec![page, p_add]);
        m.terminate(b, Term::Ret);

        let before: Vec<_> = (0..16)
            .map(|s| super::super::interp::run(&m, s, 10_000))
            .collect();
        m.optimise(DEAD | FOLD | REUSE | FACTS | CFG | CS_HOT);

        let has_i64_cast = m.blocks[0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Cast(Cast::ZExt | Cast::Trunc, _))
        });
        assert!(!has_i64_cast, "64-bit zext/trunc shift should narrow to 32-bit");
        for (seed, exp) in before.iter().enumerate() {
            let got = super::super::interp::run(&m, seed as u64, 10_000);
            assert!(
                got.finished && exp.effects == got.effects,
                "64-bit funnel shift fold must be bit-exact for seed {seed}"
            );
        }
        m.write();
    }

    #[test]
    fn cs_hot_urem_pow2_and_umin_range() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let voidt = m.ty(TypeDef::Void);
        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let bin_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t, i32t]));
        let bin_i32 = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![i32t, i32t]));
        let sink = m.function("dx.op.testSink.i32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);

        let b = m.new_block();
        let k93 = m.i32(93);
        let k0 = m.i32(0);
        let x = m.call(b, tid, vec![k93, k0]);

        let k32 = m.i32(32);
        let rem32 = m.bin(b, Bin::URem, x, k32);

        let k4095 = m.i32(4095);
        let k1 = m.i32(1);
        let k2 = m.i32(2);
        let k40 = m.i32(40);
        let k_lim = m.i32(2_147_483_584);
        let r = m.bin(b, Bin::URem, x, k4095);
        let p = m.bin(b, Bin::Add, r, k1);
        let off = m.bin(b, Bin::Shl, p, k2);
        let clamped = m.call(b, bin_i32, vec![k40, off, k_lim]);

        m.call(b, sink, vec![rem32, clamped]);
        m.terminate(b, Term::Ret);

        let before: Vec<_> = (0..16)
            .map(|s| super::super::interp::run(&m, s, 10_000))
            .collect();
        m.optimise(DEAD | FOLD | CS_HOT);

        let has_umin = m.blocks[0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.binary.i32")
        });
        assert!(!has_umin, "provably in-bounds UMin after urem 4095 must be eliminated");
        let urem_cnt = m.blocks[0]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::URem, _, _)))
            .count();
        assert_eq!(urem_cnt, 1, "power-of-two urem 32 must fold to and 31");
        for (seed, exp) in before.iter().enumerate() {
            let got = super::super::interp::run(&m, seed as u64, 10_000);
            assert!(
                got.finished && exp.effects == got.effects,
                "urem/UMin folds must be bit-exact for seed {seed}"
            );
        }
        m.write();
    }

    #[test]
    fn cs_hot_sink_single_branch_urem() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let voidt = m.ty(TypeDef::Void);
        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![i32t]));
        let sink = m.function("dx.op.testSink.i32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let cold = m.new_block();
        let join = m.new_block();
        let k93 = m.i32(93);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k2 = m.i32(2);
        let k4095 = m.i32(4095);
        let x = m.call(entry, tid, vec![k93, k0]);
        let cond = m.cmp(entry, pred::EQ, x, k0);
        let r = m.bin(entry, Bin::URem, x, k4095);
        let p = m.bin(entry, Bin::Add, r, k1);
        let off = m.bin(entry, Bin::Shl, p, k2);
        m.terminate(entry, Term::CondBr(cond, cold, join));

        m.call(cold, sink, vec![off]);
        m.terminate(cold, Term::Br(join));
        m.terminate(join, Term::Ret);

        let before: Vec<_> = (0..16)
            .map(|s| super::super::interp::run(&m, s, 10_000))
            .collect();
        m.optimise(DEAD | FOLD | CS_HOT);

        let urem_in_entry = m.blocks[entry]
            .body
            .iter()
            .any(|&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::URem, _, _)));
        let urem_in_cold = m.blocks[cold]
            .body
            .iter()
            .any(|&id| matches!(m.insts[id as usize].op, Op::Bin(Bin::URem, _, _)));
        assert!(!urem_in_entry && urem_in_cold, "urem chain must sink into cold block");
        for (seed, exp) in before.iter().enumerate() {
            let got = super::super::interp::run(&m, seed as u64, 10_000);
            assert!(
                got.finished && exp.effects == got.effects,
                "cold-branch sinking must be bit-exact for seed {seed}"
            );
        }
        m.write();
    }

    #[test]
    fn cs_hot_saturate_and_non_nan_fmax_idempotent() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let unary_ty = m.ty(TypeDef::Func(f32t, vec![i32t, f32t]));
        let unary_f = m.function("dx.op.unary.f32", unary_ty, Some(Attr::ReadNone), false);
        let bin_ty = m.ty(TypeDef::Func(f32t, vec![i32t, f32t, f32t]));
        let bin_f = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![f32t, f32t]));
        let sink = m.function("dx.op.testSink.f32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);

        let b = m.new_block();
        let k93 = m.i32(93);
        let k0 = m.i32(0);
        let k7 = m.i32(7);
        let k35 = m.i32(35);
        let raw = m.call(b, tid, vec![k93, k0]);
        let x = m.cast(b, Cast::Bitcast, raw, f32t);
        let fm1 = m.call(b, bin_f, vec![k35, x, x]);
        let s1 = m.call(b, unary_f, vec![k7, fm1]);
        let fm2 = m.call(b, bin_f, vec![k35, s1, s1]);
        m.call(b, sink, vec![s1, fm2]);
        m.terminate(b, Term::Ret);

        let before: Vec<_> = (0..16)
            .map(|s| super::super::interp::run(&m, s, 10_000))
            .collect();
        m.optimise(DEAD | FOLD | FINITE_MUL | CS_HOT);

        let has_fmax = m.blocks[0].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.binary.f32")
        });
        assert!(!has_fmax, "both Saturate(FMax(x,x)) and non-NaN FMax(s,s) must fold away");
        for (seed, exp) in before.iter().enumerate() {
            let got = super::super::interp::run(&m, seed as u64, 10_000);
            assert!(
                got.finished && exp.effects == got.effects,
                "FMax(x,x) folds must be bit-exact for seed {seed}"
            );
        }
        m.write();
    }

    #[test]
    fn mesh_pso_opt_narrows_packed_i64_eq_and_eliminates_zombie_waterfall_loop() {
        let mut m = Module::default();
        let i1t = m.ty(TypeDef::Int(1));
        let i8t = m.ty(TypeDef::Int(8));
        let i32t = m.ty(TypeDef::Int(32));
        let i64t = m.ty(TypeDef::Int(64));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let i8ptr = m.ty(TypeDef::Ptr(i8t, 0));
        let handle_ty = m.ty(TypeDef::Struct(
            Some("dx.types.Handle".into()),
            vec![i8ptr],
        ));
        let resret_f = m.ty(TypeDef::Struct(
            Some("dx.types.ResRet.f32".into()),
            vec![f32t, f32t, f32t, f32t, i32t],
        ));
        let props_ty = m.ty(TypeDef::Struct(
            Some("dx.types.ResourceProperties".into()),
            vec![i32t, i32t],
        ));
        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let wrlf_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let wrlf = m.function("dx.op.waveReadLaneFirst.i32", wrlf_ty, Some(Attr::ReadOnly), false);
        let heap_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, i32t, i1t, i1t]));
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, handle_ty, props_ty]));
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let sample_ty = m.ty(TypeDef::Func(
            resret_f,
            vec![i32t, handle_ty, handle_ty, f32t, f32t, f32t, f32t, i32t, i32t, i32t, f32t],
        ));
        let sample_lvl = m.function("dx.op.sampleLevel.f32", sample_ty, Some(Attr::ReadOnly), false);
        let raw_ty = m.ty(TypeDef::Func(resret_f, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]));
        let raw_load = m.function("dx.op.rawBufferLoad.f32", raw_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![f32t, f32t]));
        let sink = m.function("dx.op.testSink.f32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let zombie_bb = m.new_block();
        let mid_bb = m.new_block();
        let live_bb = m.new_block();
        let exit_bb = m.new_block();

        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k11 = m.i32(11);
        let k14 = m.i32(14);
        let k62 = m.i32(62);
        let k93 = m.i32(93);
        let k118 = m.i32(118);
        let k139 = m.i32(139);
        let k216 = m.i32(216);
        let k218 = m.i32(218);
        let k256 = m.i32(256);
        let k32_64 = m.k(i64t, 64, 32);
        let ktrue = m.bool(true);
        let kfalse = m.bool(false);
        let f0 = m.f32(0.0f32.to_bits());
        let undef_i32 = m.undef(i32t);
        let undef_f32 = m.undef(f32t);
        let mask1 = m.i8(1);

        let a0 = m.call(entry, tid, vec![k93, k0]);
        let a1 = m.call(entry, tid, vec![k93, k1]);
        let a2 = m.bin(entry, Bin::Xor, a0, k1);
        let a3 = m.bin(entry, Bin::Add, a1, k1);
        let h_raw = m.call(entry, heap, vec![k218, k0, kfalse, kfalse]);
        let srv_props = m.aggregate(props_ty, &[k11, k0]);
        let h_srv = m.call(entry, ann, vec![k216, h_raw, srv_props]);
        let s_raw = m.call(entry, heap, vec![k218, k0, ktrue, kfalse]);
        let smp_props = m.aggregate(props_ty, &[k14, k0]);
        let h_smp = m.call(entry, ann, vec![k216, s_raw, smp_props]);
        m.terminate(entry, Term::Br(zombie_bb));

        // 1. Zombie waterfall loop: 4 waveReadLaneFirst + two 64-bit packed compares,
        //    loop-invariant sampleLevel.f32, loop-carried phi + select.
        let z_iter = m.phi(zombie_bb, i32t);
        let z_val = m.phi(zombie_bb, f32t);
        let w0 = m.call(zombie_bb, wrlf, vec![k118, a0]);
        let w1 = m.call(zombie_bb, wrlf, vec![k118, a1]);
        let w2 = m.call(zombie_bb, wrlf, vec![k118, a2]);
        let w3 = m.call(zombie_bb, wrlf, vec![k118, a3]);
        let pack = |m: &mut Module, b: usize, lo: V, hi: V| {
            let zlo = m.cast(b, Cast::ZExt, lo, i64t);
            let zhi = m.cast(b, Cast::ZExt, hi, i64t);
            let sh = m.bin(b, Bin::Shl, zhi, k32_64);
            m.bin(b, Bin::Or, zlo, sh)
        };
        let pw01 = pack(&mut m, zombie_bb, w0, w1);
        let pa01 = pack(&mut m, zombie_bb, a0, a1);
        let eq01 = m.cmp(zombie_bb, pred::EQ, pw01, pa01);
        let pw23 = pack(&mut m, zombie_bb, w2, w3);
        let pa23 = pack(&mut m, zombie_bb, a2, a3);
        let eq23 = m.cmp(zombie_bb, pred::EQ, pw23, pa23);
        let z_match = m.bin(zombie_bb, Bin::And, eq23, eq01);
        let z_smp = m.call(
            zombie_bb,
            sample_lvl,
            vec![k62, h_srv, h_smp, f0, undef_f32, undef_f32, undef_f32, k0, undef_i32, undef_i32, f0],
        );
        let z_res = m.extract(zombie_bb, z_smp, 0);
        let z_next = m.select(zombie_bb, z_match, z_res, z_val);
        let not_eq01 = m.bin(zombie_bb, Bin::Xor, eq01, ktrue);
        let z_not_match = m.select(zombie_bb, eq23, not_eq01, ktrue);
        let z_iter_next = m.bin(zombie_bb, Bin::Add, z_iter, k1);
        let z_cap = m.cmp(zombie_bb, pred::IULT, z_iter_next, k256);
        let z_cont = m.bin(zombie_bb, Bin::And, z_not_match, z_cap);
        m.set_phi(z_iter, vec![(k0, entry), (z_iter_next, zombie_bb)]);
        m.set_phi(z_val, vec![(f0, entry), (z_next, zombie_bb)]);
        m.terminate(zombie_bb, Term::CondBr(z_cont, zombie_bb, mid_bb));

        m.terminate(mid_bb, Term::Br(live_bb));

        // 2. Negative control: live waterfall loop where `w0` IS used as load offset.
        //    Its 64-bit packed compare MUST narrow to 32-bit, while the loop MUST stay.
        let l_iter = m.phi(live_bb, i32t);
        let l_val = m.phi(live_bb, f32t);
        let lw0 = m.call(live_bb, wrlf, vec![k118, a0]);
        let lw1 = m.call(live_bb, wrlf, vec![k118, a1]);
        let lpw = pack(&mut m, live_bb, lw0, lw1);
        let lpa = pack(&mut m, live_bb, a0, a1);
        let l_match = m.cmp(live_bb, pred::EQ, lpw, lpa);
        let l_ld = m.call(live_bb, raw_load, vec![k139, h_srv, lw0, undef_i32, mask1, k4]);
        let l_res = m.extract(live_bb, l_ld, 0);
        let l_next = m.select(live_bb, l_match, l_res, l_val);
        let l_not_match = m.bin(live_bb, Bin::Xor, l_match, ktrue);
        let l_iter_next = m.bin(live_bb, Bin::Add, l_iter, k1);
        let l_cap = m.cmp(live_bb, pred::IULT, l_iter_next, k256);
        let l_cont = m.bin(live_bb, Bin::And, l_not_match, l_cap);
        m.set_phi(l_iter, vec![(k0, mid_bb), (l_iter_next, live_bb)]);
        m.set_phi(l_val, vec![(f0, mid_bb), (l_next, live_bb)]);
        m.terminate(live_bb, Term::CondBr(l_cont, live_bb, exit_bb));

        m.call(exit_bb, sink, vec![z_next, l_next]);
        m.terminate(exit_bb, Term::Ret);

        // 32-lane wave-accurate simulation of the zombie waterfall loop math:
        // verify that for every divergent 32-lane key assignment, exiting the loop
        // always yields the exact loop-invariant sample value on every active lane.
        let lane_keys: Vec<[u32; 4]> = (0..32u32)
            .map(|l| [l / 3, l % 5, l ^ 7, l.wrapping_mul(17)])
            .collect();
        let lane_sample: Vec<f32> = (0..32u32).map(|l| (l as f32) * 0.25 + 1.5).collect();
        let mut active = [true; 32];
        let mut out_val = [0.0f32; 32];
        for _iter in 0..256 {
            let Some(first) = active.iter().position(|&a| a) else {
                break;
            };
            let fk = lane_keys[first];
            for l in 0..32 {
                if !active[l] {
                    continue;
                }
                let eq01 = fk[0] == lane_keys[l][0] && fk[1] == lane_keys[l][1];
                let eq23 = fk[2] == lane_keys[l][2] && fk[3] == lane_keys[l][3];
                if eq01 && eq23 {
                    out_val[l] = lane_sample[l];
                    active[l] = false;
                }
            }
        }
        assert!(active.iter().all(|&a| !a), "all 32 lanes must exit within 32 < 256 iterations");
        assert_eq!(out_val, lane_sample.as_slice(), "32-lane wave simulation must match loop-invariant sample bit-for-bit");

        m.optimise(DEAD | FOLD | REUSE | FACTS | CFG | MESH_PSO_OPT);

        let reached = m.reached();
        let mut back_edges = 0usize;
        let mut wrlf_count = 0usize;
        let mut i64_ops = 0usize;
        for (b, blk) in m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            if let Some(Term::CondBr(_, t, f)) = blk.term
                && (t == b || f == b)
            {
                back_edges += 1;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                if m.int_bits(m.insts[id as usize].ty) == Some(64) {
                    i64_ops += 1;
                }
                if matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name.starts_with("dx.op.waveReadLaneFirst")) {
                    wrlf_count += 1;
                }
            }
        }
        assert_eq!(back_edges, 1, "zombie waterfall loop must vanish while live waterfall loop stays");
        assert_eq!(wrlf_count, 2, "only the 2 live waveReadLaneFirst calls should remain");
        assert_eq!(i64_ops, 0, "all packed 64-bit compares must narrow to 32-bit");
        assert!(!m.usage().int64, "int64 usage flag must clear once packed i64 ops are gone");
        m.write();
    }

    #[test]
    fn mesh_pso_opt_phi_aware_cfg_trampolines_if_else_merge_and_tiny_diamond() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let voidt = m.ty(TypeDef::Void);
        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![i32t, i32t, i32t]));
        let sink = m.function("dx.op.testSink.i32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let de1 = m.new_block();
        let de2 = m.new_block();
        let dj = m.new_block();
        let ta = m.new_block();
        let tb = m.new_block();
        let tj = m.new_block();
        let s1 = m.new_block();
        let se1 = m.new_block();
        let sj1 = m.new_block();
        let s2 = m.new_block();
        let se2 = m.new_block();
        let exit = m.new_block();

        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k2 = m.i32(2);
        let k7 = m.i32(7);
        let k11 = m.i32(11);
        let k93 = m.i32(93);
        let x = m.call(entry, tid, vec![k93, k0]);
        let y = m.call(entry, tid, vec![k93, k1]);
        let x1 = m.bin(entry, Bin::And, x, k1);
        let b1 = m.cmp(entry, pred::NE, x1, k0);
        let x2 = m.bin(entry, Bin::And, x, k2);
        let b2 = m.cmp(entry, pred::NE, x2, k0);
        // Double-empty diamond `entry -> {de1, de2} -> dj`
        m.terminate(entry, Term::CondBr(b1, de1, de2));
        m.terminate(de1, Term::Br(dj));
        m.terminate(de2, Term::Br(dj));

        let d_phi = m.phi(dj, i32t);
        m.set_phi(d_phi, vec![(k7, de1), (k11, de2)]);
        // Tiny pure-ALU diamond `dj -> {ta, tb} -> tj`
        m.terminate(dj, Term::CondBr(b2, ta, tb));
        let ta_v = m.bin(ta, Bin::Add, d_phi, y);
        m.terminate(ta, Term::Br(tj));
        let tb_v = m.bin(tb, Bin::Sub, d_phi, y);
        m.terminate(tb, Term::Br(tj));

        let t_phi = m.phi(tj, i32t);
        m.set_phi(t_phi, vec![(ta_v, ta), (tb_v, tb)]);
        // Opposite-polarity consecutive diamonds with empty trampolines and a phi in `sj1`,
        // each body too big (>4 insts) for tiny-ALU if-conversion so Step 4b merges them into if/else.
        m.terminate(tj, Term::CondBr(b1, s1, se1));
        let mut acc1 = t_phi;
        for _ in 0..6 {
            acc1 = m.bin(s1, Bin::Add, acc1, y);
        }
        m.terminate(s1, Term::Br(sj1));
        m.terminate(se1, Term::Br(sj1));

        let sj1_phi = m.phi(sj1, i32t);
        m.set_phi(sj1_phi, vec![(acc1, s1), (t_phi, se1)]);
        m.terminate(sj1, Term::CondBr(b1, se2, s2));
        let mut acc2 = sj1_phi;
        for _ in 0..6 {
            acc2 = m.bin(s2, Bin::Xor, acc2, x);
        }
        m.terminate(s2, Term::Br(exit));
        m.terminate(se2, Term::Br(exit));

        let ex_phi = m.phi(exit, i32t);
        m.set_phi(ex_phi, vec![(sj1_phi, se2), (acc2, s2)]);
        m.call(exit, sink, vec![d_phi, t_phi, ex_phi]);
        m.terminate(exit, Term::Ret);

        let before: Vec<_> = (0..32)
            .map(|s| super::super::interp::run(&m, s, 10_000))
            .collect();
        m.optimise(DEAD | FOLD | REUSE | FACTS | CFG | BIT_ALG | MESH_PSO_OPT);

        let reached = m.reached();
        let live_bbs = reached.iter().filter(|&&r| r).count();
        assert_eq!(live_bbs, 4, "13 BBs (trampolines + double-empty + tiny diamond + split if/else) must collapse to 4 BBs (entry, s1, s2, exit)");
        for (seed, exp) in before.iter().enumerate() {
            let got = super::super::interp::run(&m, seed as u64, 10_000);
            assert!(
                got.finished && exp.effects == got.effects,
                "phi-aware CFG simplification must be bit-exact for seed {seed}"
            );
        }
        m.write();
    }

    #[test]
    fn mesh_pso_opt_licm_hoists_loop_invariants_and_respects_memory_writes() {
        let mut m = Module::default();
        let i1t = m.ty(TypeDef::Int(1));
        let i8t = m.ty(TypeDef::Int(8));
        let i32t = m.ty(TypeDef::Int(32));
        let voidt = m.ty(TypeDef::Void);
        let i8ptr = m.ty(TypeDef::Ptr(i8t, 0));
        let handle_ty = m.ty(TypeDef::Struct(
            Some("dx.types.Handle".into()),
            vec![i8ptr],
        ));
        let resret_i = m.ty(TypeDef::Struct(
            Some("dx.types.ResRet.i32".into()),
            vec![i32t, i32t, i32t, i32t, i32t],
        ));
        let props_ty = m.ty(TypeDef::Struct(
            Some("dx.types.ResourceProperties".into()),
            vec![i32t, i32t],
        ));
        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let heap_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, i32t, i1t, i1t]));
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, handle_ty, props_ty]));
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let raw_ty = m.ty(TypeDef::Func(resret_i, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]));
        let raw_load = m.function("dx.op.rawBufferLoad.i32", raw_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![i32t]));
        let sink = m.function("dx.op.testSink.i32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let pre = m.new_block();
        let hdr = m.new_block();
        let exit = m.new_block();

        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k11 = m.i32(11);
        let k93 = m.i32(93);
        let k139 = m.i32(139);
        let k216 = m.i32(216);
        let k218 = m.i32(218);
        let kfalse = m.bool(false);
        let mask1 = m.i8(1);
        let undef_i32 = m.undef(i32t);

        let x = m.call(entry, tid, vec![k93, k0]);
        let cond = m.cmp(entry, pred::NE, x, k0);
        let h_raw = m.call(entry, heap, vec![k218, k0, kfalse, kfalse]);
        let srv_props = m.aggregate(props_ty, &[k11, k0]);
        let h_srv = m.call(entry, ann, vec![k216, h_raw, srv_props]);
        m.terminate(entry, Term::CondBr(cond, pre, exit));
        m.terminate(pre, Term::Br(hdr));

        let iv = m.phi(hdr, i32t);
        let acc = m.phi(hdr, i32t);
        // Loop-invariant address + SRV load sitting inside loop header:
        let inv_addr = m.bin(hdr, Bin::Shl, x, k4);
        let inv_ld = m.call(hdr, raw_load, vec![k139, h_srv, inv_addr, undef_i32, mask1, k4]);
        let inv_val = m.extract(hdr, inv_ld, 0);
        let acc_next = m.bin(hdr, Bin::Add, acc, inv_val);
        let iv_next = m.bin(hdr, Bin::Add, iv, k1);
        let cont = m.cmp(hdr, pred::IULT, iv_next, k4);
        m.set_phi(iv, vec![(k0, pre), (iv_next, hdr)]);
        m.set_phi(acc, vec![(k0, pre), (acc_next, hdr)]);
        m.terminate(hdr, Term::CondBr(cont, hdr, exit));

        let out = m.phi(exit, i32t);
        m.set_phi(out, vec![(k0, entry), (acc_next, hdr)]);
        m.call(exit, sink, vec![out]);
        m.terminate(exit, Term::Ret);

        let before: Vec<_> = (0..32)
            .map(|s| super::super::interp::run(&m, s, 10_000))
            .collect();
        m.optimise(DEAD | FOLD | REUSE | HOIST | MESH_PSO_OPT);

        let ld_in_hdr = m.blocks[hdr].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32")
        });
        assert!(!ld_in_hdr, "loop-invariant read-only SRV rawBufferLoad must hoist out of loop header into preheader");
        let ld_in_pre = m.blocks[pre].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32")
        });
        assert!(ld_in_pre, "hoisted SRV load must land in dedicated preheader (zero speculation on exit path)");
        for (seed, exp) in before.iter().enumerate() {
            let got = super::super::interp::run(&m, seed as u64, 10_000);
            assert!(
                got.finished && exp.effects == got.effects,
                "LICM must be bit-exact for seed {seed}"
            );
        }
        m.write();
    }

    #[test]
    fn mesh_pso_opt_anticipable_srv_hoist_and_narrow_raw_load_masks() {
        let mut m = Module::default();
        let i1t = m.ty(TypeDef::Int(1));
        let i8t = m.ty(TypeDef::Int(8));
        let i32t = m.ty(TypeDef::Int(32));
        let voidt = m.ty(TypeDef::Void);
        let i8ptr = m.ty(TypeDef::Ptr(i8t, 0));
        let handle_ty = m.ty(TypeDef::Struct(
            Some("dx.types.Handle".into()),
            vec![i8ptr],
        ));
        let resret_i = m.ty(TypeDef::Struct(
            Some("dx.types.ResRet.i32".into()),
            vec![i32t, i32t, i32t, i32t, i32t],
        ));
        let props_ty = m.ty(TypeDef::Struct(
            Some("dx.types.ResourceProperties".into()),
            vec![i32t, i32t],
        ));
        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let heap_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, i32t, i1t, i1t]));
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, handle_ty, props_ty]));
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let raw_ty = m.ty(TypeDef::Func(resret_i, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]));
        let raw_load = m.function("dx.op.rawBufferLoad.i32", raw_ty, Some(Attr::ReadOnly), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![i32t, i32t]));
        let sink = m.function("dx.op.testSink.i32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let b_true = m.new_block();
        let b_false = m.new_block();
        let join = m.new_block();

        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k11 = m.i32(11);
        let k16 = m.i32(16);
        let k93 = m.i32(93);
        let k139 = m.i32(139);
        let k216 = m.i32(216);
        let k218 = m.i32(218);
        let kfalse = m.bool(false);
        let mask15 = m.i8(15);
        let undef_i32 = m.undef(i32t);

        let x = m.call(entry, tid, vec![k93, k0]);
        let x1 = m.bin(entry, Bin::And, x, k1);
        let cond = m.cmp(entry, pred::NE, x1, k0);
        let h_raw = m.call(entry, heap, vec![k218, k0, kfalse, kfalse]);
        let srv_props = m.aggregate(props_ty, &[k11, k0]);
        let h_srv = m.call(entry, ann, vec![k216, h_raw, srv_props]);
        m.terminate(entry, Term::CondBr(cond, b_true, b_false));

        // Same read-only SRV load (mask=15, only lanes 0..1 extracted!) in BOTH arms:
        let lt = m.call(b_true, raw_load, vec![k139, h_srv, k0, undef_i32, mask15, k4]);
        let lt0 = m.extract(b_true, lt, 0);
        let lt1 = m.extract(b_true, lt, 1);
        // One-sided load (ONLY in b_true) MUST NOT be hoisted to entry!
        let l_only = m.call(b_true, raw_load, vec![k139, h_srv, k16, undef_i32, mask15, k4]);
        let l_only0 = m.extract(b_true, l_only, 0);
        let l_only_stat = m.extract(b_true, l_only, 4); // lane 4 status -> mask MUST stay 15!
        let vt = m.bin(b_true, Bin::Add, lt0, l_only0);
        let vt2 = m.bin(b_true, Bin::Add, lt1, l_only_stat);
        m.terminate(b_true, Term::Br(join));

        let lf = m.call(b_false, raw_load, vec![k139, h_srv, k0, undef_i32, mask15, k4]);
        let lf0 = m.extract(b_false, lf, 0);
        let lf1 = m.extract(b_false, lf, 1);
        let vf = m.bin(b_false, Bin::Xor, lf0, lf1);
        m.terminate(b_false, Term::Br(join));

        let p1 = m.phi(join, i32t);
        let p2 = m.phi(join, i32t);
        m.set_phi(p1, vec![(vt, b_true), (vf, b_false)]);
        m.set_phi(p2, vec![(vt2, b_true), (lf1, b_false)]);
        m.call(join, sink, vec![p1, p2]);
        m.terminate(join, Term::Ret);

        let before: Vec<_> = (0..32)
            .map(|s| super::super::interp::run(&m, s, 10_000))
            .collect();
        m.optimise(DEAD | FOLD | REUSE | FIXED | HOIST | CS_HOT | MESH_PSO_OPT);

        let mut total_loads = 0usize;
        let mut entry_masks = Vec::new();
        let mut true_masks = Vec::new();
        for (b, blk) in m.blocks.iter().enumerate() {
            for &id in &blk.body {
                if let Op::Call(f, ref args) = m.insts[id as usize].op
                    && m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"
                {
                    total_loads += 1;
                    let mask = m.int_k(args[4]).unwrap().1;
                    if b == entry {
                        entry_masks.push(mask);
                    } else if b == b_true {
                        true_masks.push(mask);
                    }
                }
            }
        }
        assert_eq!(total_loads, 2, "duplicate anticipable SRV load across both arms must collapse to 1 (+1 one-sided load)");
        assert_eq!(entry_masks, vec![3], "hoisted SRV load with only lanes 0..1 read must narrow mask 15 -> 3");
        assert_eq!(true_masks, vec![15], "one-sided load must stay in b_true and keep mask 15 due to lane-4 status read");
        for (seed, exp) in before.iter().enumerate() {
            let got = super::super::interp::run(&m, seed as u64, 10_000);
            assert!(
                got.finished && exp.effects == got.effects,
                "anticipable SRV hoist & mask narrowing must be bit-exact for seed {seed}"
            );
        }
        m.write();
    }

    #[test]
    fn mesh_pso_opt_dominator_tree_sinking_and_legacy_mul_other_or_guard() {
        let mut m = Module::default();
        let i32t = m.ty(TypeDef::Int(32));
        let f32t = m.ty(TypeDef::Float);
        let voidt = m.ty(TypeDef::Void);
        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![f32t, f32t]));
        let sink = m.function("dx.op.testSink.f32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let mid = m.new_block();
        let cold = m.new_block();
        let join = m.new_block();

        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k2 = m.i32(2);
        let k93 = m.i32(93);
        let ktrue = m.bool(true);
        let f0 = m.f32(0.0f32.to_bits());
        let f1 = m.f32(1.0f32.to_bits());
        let f2 = m.f32(2.0f32.to_bits());

        let x = m.call(entry, tid, vec![k93, k0]);
        let y = m.call(entry, tid, vec![k93, k1]);
        let xf = m.cast(entry, Cast::Bitcast, x, f32t);
        let x1 = m.bin(entry, Bin::And, x, k1);
        let c1 = m.cmp(entry, pred::NE, x1, k0);
        let y2 = m.bin(entry, Bin::And, y, k2);
        let c2 = m.cmp(entry, pred::NE, y2, k0);
        // Pure chain computed in `entry`, ONLY used 2 dominator levels down in `cold`:
        let cold_add = m.bin(entry, Bin::Add, x, y);
        let cold_f = m.cast(entry, Cast::UiToFp, cold_add, f32t);
        // `select(or(xor(c1, true), fcmp oeq xf, 0.0), +0.0, fmul(1.0, xf))`
        // consumed by `-0.0`-insensitive `fadd(..., 2.0)`:
        let prod = m.bin(entry, Bin::Mul, f1, xf);
        let not_c1 = m.bin(entry, Bin::Xor, c1, ktrue);
        let is_z = m.cmp(entry, pred::OEQ, xf, f0);
        let or_c = m.bin(entry, Bin::Or, not_c1, is_z);
        let guarded = m.select(entry, or_c, f0, prod);
        let out_a = m.bin(entry, Bin::Add, guarded, f2);
        m.terminate(entry, Term::CondBr(c1, mid, join));
        m.terminate(mid, Term::CondBr(c2, cold, join));
        // Keep `cold` non-tiny so CFG if-conversion does not inline it.
        let mut cf = cold_f;
        for _ in 0..6 {
            cf = m.bin(cold, Bin::Add, cf, f1);
        }
        m.terminate(cold, Term::Br(join));

        let out_b = m.phi(join, f32t);
        m.set_phi(out_b, vec![(f0, entry), (f1, mid), (cf, cold)]);
        m.call(join, sink, vec![out_a, out_b]);
        m.terminate(join, Term::Ret);

        let before: Vec<_> = (0..32)
            .map(|s| super::super::interp::run(&m, s, 10_000))
            .collect();
        m.optimise(DEAD | FOLD | REUSE | FINITE_MUL | BIT_ALG | MINCUT_RETYPE | MESH_PSO_OPT);

        let cold_f_in_cold = m.blocks[cold].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Cast(Cast::UiToFp, _))
        });
        assert!(cold_f_in_cold, "2-level cold-only pure chain must sink from entry all the way into cold");
        let has_fcmp = m.blocks[entry].body.iter().any(|&id| {
            matches!(m.insts[id as usize].op, Op::Cmp(pred::OEQ, _, _))
        });
        assert!(!has_fcmp, "redundant fcmp oeq 0.0 inside or(!c, oeq(x,0)) for fmul(1.0, x) must be dropped");
        for (seed, exp) in before.iter().enumerate() {
            let got = super::super::interp::run(&m, seed as u64, 10_000);
            assert!(
                got.finished && exp.effects == got.effects,
                "dominator-tree sinking and legacy_mul guard narrowing must be bit-exact for seed {seed}"
            );
        }
        m.write();
    }

    #[test]
    fn cs_hot_forward_overlapping_raw_loads_and_clamp_soundness() {
        let mut m = Module::default();
        let voidt = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let resret_f = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let heap_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, i32t, i1t, i1t]));
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, handle_ty, props_ty]));
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let raw_ty = m.ty(TypeDef::Func(resret_f, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]));
        let raw_load = m.function("dx.op.rawBufferLoad.f32", raw_ty, Some(Attr::ReadOnly), false);
        let umin_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t, i32t]));
        let umin = m.function("dx.op.binary.i32", umin_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![f32t, f32t, f32t]));
        let sink = m.function("dx.op.testSink.f32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let (k0, k4, k8, k11, k40, k93, k139, k216, k218) = (
            m.i32(0),
            m.i32(4),
            m.i32(8),
            m.i32(11),
            m.i32(40),
            m.i32(93),
            m.i32(139),
            m.i32(216),
            m.i32(218),
        );
        let clamp = m.i32(0x7fff_ffc0);
        let mask1 = m.i8(1);
        let mask3 = m.i8(3);
        let mask15 = m.i8(15);
        let kfalse = m.bool(false);
        let undef_i32 = m.undef(i32t);

        let raw_t = m.call(entry, tid, vec![k93, k0]);
        let h_raw = m.call(entry, heap, vec![k218, k0, kfalse, kfalse]);
        let srv_props = m.aggregate(props_ty, &[k11, k0]);
        let h_srv = m.call(entry, ann, vec![k216, h_raw, srv_props]);

        // Case 1: bounded base + clamped wide load at +0, narrower load at +8 -> MUST forward.
        let mask_ff = m.i32(0xFF);
        let b_small = m.bin(entry, Bin::And, raw_t, mask_ff);
        let a0_c = m.call(entry, umin, vec![k40, b_small, clamp]);
        let w_small = m.call(entry, raw_load, vec![k139, h_srv, a0_c, undef_i32, mask15, k4]);
        let w_s0 = m.extract(entry, w_small, 0);
        let b_small_8 = m.bin(entry, Bin::Add, b_small, k8);
        let a8_c = m.call(entry, umin, vec![k40, b_small_8, clamp]);
        let n_small = m.call(entry, raw_load, vec![k139, h_srv, a8_c, undef_i32, mask1, k4]);
        let n_s0 = m.extract(entry, n_small, 0);

        // Case 2: unbounded clamped wide load at +0, narrower load at SAME +0 (mask=3) -> MUST forward,
        // while unbounded clamped load at +8 (different offset) MUST NOT forward (clamp differs near 2GB).
        let u0_c = m.call(entry, umin, vec![k40, raw_t, clamp]);
        let w_unb = m.call(entry, raw_load, vec![k139, h_srv, u0_c, undef_i32, mask15, k4]);
        let w_u0 = m.extract(entry, w_unb, 0);
        let same_unb = m.call(entry, raw_load, vec![k139, h_srv, u0_c, undef_i32, mask3, k4]);
        let same_u1 = m.extract(entry, same_unb, 1);
        let raw_t_8 = m.bin(entry, Bin::Add, raw_t, k8);
        let u8_c = m.call(entry, umin, vec![k40, raw_t_8, clamp]);
        let diff_unb = m.call(entry, raw_load, vec![k139, h_srv, u8_c, undef_i32, mask1, k4]);
        let diff_u0 = m.extract(entry, diff_unb, 0);

        let sum1 = m.bin(entry, Bin::Add, w_s0, n_s0);
        let sum2 = m.bin(entry, Bin::Add, w_u0, same_u1);
        m.call(entry, sink, vec![sum1, sum2, diff_u0]);
        m.terminate(entry, Term::Ret);

        let before: Vec<_> = (0..32)
            .map(|s| super::super::interp::run(&m, s, 10_000))
            .collect();
        m.optimise(DEAD | FOLD | REUSE | LOADS | FIXED | CS_HOT);

        let load_masks: Vec<u64> = m.blocks[entry]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.f32" => {
                    m.int_k(args[4]).map(|(_, k)| k)
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            load_masks,
            vec![15, 15, 1],
            "bounded +8 and same-offset unbounded loads must forward; different-offset unbounded clamped load must stay"
        );
        for (seed, exp) in before.iter().enumerate() {
            let got = super::super::interp::run(&m, seed as u64, 10_000);
            assert!(got.finished && exp.effects == got.effects, "mismatch for seed {seed}");
        }
        m.write();
    }

    #[test]
    fn cs_hot_eliminate_uniform_wave_reads_respects_loops_and_divergence() {
        let mut m = Module::default();
        m.is_compute = true;
        let voidt = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.f32", vec![f32t, f32t, f32t, f32t]);

        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let bind_fn_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, bind_ty, i32t, i1t]));
        let bind_fn = m.function("dx.op.createHandleFromBinding", bind_fn_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, handle_ty, props_ty]));
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.ty(TypeDef::Func(cbuf_ret, vec![i32t, handle_ty, i32t]));
        let cb_load = m.function("dx.op.cbufferLoadLegacy.f32", cb_ty, Some(Attr::ReadOnly), false);
        let wrlf_f_ty = m.ty(TypeDef::Func(f32t, vec![i32t, f32t]));
        let wrlf_f = m.function("dx.op.waveReadLaneFirst.f32", wrlf_f_ty, Some(Attr::NoUnwind), false);
        let wrlf_i_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let wrlf_i = m.function("dx.op.waveReadLaneFirst.i32", wrlf_i_ty, Some(Attr::NoUnwind), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![f32t, i32t, i32t]));
        let sink = m.function("dx.op.testSink", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let hdr = m.new_block();
        let exit = m.new_block();

        let (k0, k1, k13, k32, k59, k93, k118, k216, k217) = (
            m.i32(0), m.i32(1), m.i32(13), m.i32(32), m.i32(59), m.i32(93), m.i32(118), m.i32(216), m.i32(217),
        );
        let k2_8 = m.i8(2);
        let kfalse = m.bool(false);

        let t = m.call(entry, tid, vec![k93, k0]);
        let cb_bind = m.aggregate(bind_ty, &[k0, k0, k0, k2_8]);
        let h0 = m.call(entry, bind_fn, vec![k217, cb_bind, k0, kfalse]);
        let cb_props = m.aggregate(props_ty, &[k13, k32]);
        let h_cb = m.call(entry, ann, vec![k216, h0, cb_props]);
        m.terminate(entry, Term::Br(hdr));

        // Loop header with a varying phi and an in-loop waveReadLaneFirst.
        let p_var = m.phi(hdr, i32t);
        let row = m.call(hdr, cb_load, vec![k59, h_cb, k0]);
        let f0 = m.extract(hdr, row, 0);
        let f1 = m.extract(hdr, row, 1);
        let diff = m.bin(hdr, Bin::Sub, f0, f1);
        // Globally uniform cb-diff -> MUST be eliminated!
        let u_read = m.call(hdr, wrlf_f, vec![k118, diff]);
        // Varying threadId -> MUST be preserved!
        let v_read = m.call(hdr, wrlf_i, vec![k118, t]);
        // Loop phi -> MUST be preserved!
        let p_read = m.call(hdr, wrlf_i, vec![k118, p_var]);
        let next = m.bin(hdr, Bin::Add, p_var, k1);
        m.set_phi(p_var, vec![(t, entry), (next, hdr)]);
        let keep = m.cmp(hdr, pred::IULT, next, k32);
        m.terminate(hdr, Term::CondBr(keep, hdr, exit));

        // Wave-local `v_read` escapes loop `hdr` into `exit`: waveReadLaneFirst(v_read) in `exit`
        // MUST NOT be eliminated because lanes can exit on different iterations!
        let esc_read = m.call(exit, wrlf_i, vec![k118, v_read]);
        let combined = m.bin(exit, Bin::Add, p_read, esc_read);
        m.call(exit, sink, vec![u_read, v_read, combined]);
        m.terminate(exit, Term::Ret);

        m.optimise(DEAD | FOLD | REUSE | CS_HOT);

        let wrlf_f_cnt: usize = m
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&id| {
                matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.waveReadLaneFirst.f32")
            })
            .count();
        let wrlf_i_cnt: usize = m
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&id| {
                matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.waveReadLaneFirst.i32")
            })
            .count();
        assert_eq!(wrlf_f_cnt, 0, "uniform cbuffer fsub waveReadLaneFirst must be eliminated");
        assert_eq!(wrlf_i_cnt, 3, "varying, phi, and loop-escaping waveReadLaneFirst calls must stay");
        m.write();
    }

    /// [`MS_PS_UNIFORM`]: in a pixel program, lane reads of a value every
    /// lane computes the same (a constant buffer's, a texture read at such a
    /// place when nothing is written) are that value; reads of a pixel input
    /// or of a loop's join stay.
    #[test]
    fn ms_ps_uniform_folds_only_values_every_lane_computes_the_same() {
        let build = |stores: bool| {
            let mut m = Module::default();
            m.is_mesh_or_pixel = true;
            let voidt = m.void();
            let i1t = m.int(1);
            let i8t = m.int(8);
            let i32t = m.int(32);
            let f32t = m.float();
            let i8p = m.ptr(i8t);
            let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let cbuf_ret = m.named_struct("dx.types.CBufRet.f32", vec![f32t, f32t, f32t, f32t]);
            let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let input_ty = m.ty(TypeDef::Func(f32t, vec![i32t, i32t, i32t, i8t, i32t]));
            let input = m.function("dx.op.loadInput.f32", input_ty, Some(Attr::ReadNone), false);
            let bind_fn_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, bind_ty, i32t, i1t]));
            let bind_fn = m.function("dx.op.createHandleFromBinding", bind_fn_ty, Some(Attr::ReadNone), false);
            let ann_ty = m.ty(TypeDef::Func(handle_ty, vec![i32t, handle_ty, props_ty]));
            let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let cb_ty = m.ty(TypeDef::Func(cbuf_ret, vec![i32t, handle_ty, i32t]));
            let cb_load = m.function("dx.op.cbufferLoadLegacy.f32", cb_ty, Some(Attr::ReadOnly), false);
            let tl_ty = m.ty(TypeDef::Func(res_ret, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i32t]));
            let tex_load = m.function("dx.op.textureLoad.f32", tl_ty, Some(Attr::ReadOnly), false);
            let wrlf_ty = m.ty(TypeDef::Func(f32t, vec![i32t, f32t]));
            let wrlf = m.function("dx.op.waveReadLaneFirst.f32", wrlf_ty, Some(Attr::NoUnwind), false);
            let quad_ty = m.ty(TypeDef::Func(f32t, vec![i32t, f32t, i8t]));
            let quad = m.function("dx.op.quadOp.f32", quad_ty, Some(Attr::NoUnwind), false);
            let st_ty = m.ty(TypeDef::Func(voidt, vec![i32t, handle_ty, i32t, i32t, f32t, f32t, f32t, f32t, i8t, i32t]));
            let store = m.function("dx.op.rawBufferStore.f32", st_ty, None, false);
            let sink_ty = m.ty(TypeDef::Func(voidt, vec![f32t, f32t, f32t, f32t, f32t]));
            let sink = m.function("dx.op.testSink", sink_ty, None, false);
            let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
            m.function("main", main_ty, None, true);

            let entry = m.new_block();
            let hdr = m.new_block();
            let exit = m.new_block();
            let (k0, k1, k2, k4, k13, k32, k59, k66, k118, k123, k216, k217) = (
                m.i32(0), m.i32(1), m.i32(2), m.i32(4), m.i32(13), m.i32(32), m.i32(59), m.i32(66),
                m.i32(118), m.i32(123), m.i32(216), m.i32(217),
            );
            let (k0_8, k1_8, k2_8, k15_8) = (m.i8(0), m.i8(1), m.i8(2), m.i8(15));
            let kfalse = m.bool(false);
            let iu = m.undef(i32t);
            let cb_bind = m.aggregate(bind_ty, &[k0, k0, k0, k2_8]);
            let h0 = m.call(entry, bind_fn, vec![k217, cb_bind, k0, kfalse]);
            let cb_props = m.aggregate(props_ty, &[k13, k32]);
            let h_cb = m.call(entry, ann, vec![k216, h0, cb_props]);
            let tex_bind = m.aggregate(bind_ty, &[k0, k0, k0, k0_8]);
            let h1 = m.call(entry, bind_fn, vec![k217, tex_bind, k0, kfalse]);
            let tex_props = m.aggregate(props_ty, &[k2, k1]);
            let h_tex = m.call(entry, ann, vec![k216, h1, tex_props]);
            let row = m.call(entry, cb_load, vec![k59, h_cb, k0]);
            let c0 = m.extract(entry, row, 0);
            let texel = m.call(entry, tex_load, vec![k66, h_tex, k0, k1, k0, iu, iu, iu, iu]);
            let t0 = m.extract(entry, texel, 2);
            let uni = m.bin(entry, Bin::Mul, c0, t0);
            let px = m.call(entry, input, vec![k4, k0, k0, k0_8, iu]);
            m.terminate(entry, Term::Br(hdr));

            let p = m.phi(hdr, f32t);
            let u_first = m.call(hdr, wrlf, vec![k118, uni]);
            let u_quad = m.call(hdr, quad, vec![k123, uni, k1_8]);
            let v_first = m.call(hdr, wrlf, vec![k118, px]);
            let v_quad = m.call(hdr, quad, vec![k123, px, k0_8]);
            let p_first = m.call(hdr, wrlf, vec![k118, p]);
            let next = m.bin(hdr, Bin::Add, p, c0);
            m.set_phi(p, vec![(px, entry), (next, hdr)]);
            let keep = m.cmp(hdr, pred::OLT, next, t0);
            m.terminate(hdr, Term::CondBr(keep, hdr, exit));
            if stores {
                let uav_bind = m.aggregate(bind_ty, &[k0, k0, k0, k1_8]);
                let h2 = m.call(exit, bind_fn, vec![k217, uav_bind, k0, kfalse]);
                let uav_tag = m.i32(4096 | 11);
                let uav_props = m.aggregate(props_ty, &[uav_tag, k0]);
                let h_uav = m.call(exit, ann, vec![k216, h2, uav_props]);
                let k140 = m.i32(140);
                m.call(exit, store, vec![k140, h_uav, k0, iu, px, px, px, px, k15_8, k4]);
            }
            m.call(exit, sink, vec![u_first, u_quad, v_first, v_quad, p_first]);
            m.terminate(exit, Term::Ret);
            m.optimise(DEAD | FOLD | REUSE | MS_PS_UNIFORM);
            let lane_reads = m
                .blocks
                .iter()
                .flat_map(|b| &b.body)
                .filter(|&&id| {
                    matches!(m.insts[id as usize].op, Op::Call(f, _)
                        if m.funcs[f as usize].name.starts_with("dx.op.waveReadLaneFirst")
                            || m.funcs[f as usize].name.starts_with("dx.op.quadOp"))
                })
                .count();
            m.write();
            lane_reads
        };
        assert_eq!(build(false), 3, "the constant buffer times texel reads fold; input and join reads stay");
        assert_eq!(build(true), 5, "with a store in the program the texel is not known fixed");
    }

    #[test]
    fn cs_hot_finite_mul_semi_bounded_rsqrt_div_square_and_fmax_zero() {
        let mut m = Module::default();
        let voidt = m.void();
        let i32t = m.int(32);
        let f32t = m.float();

        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let un_ty = m.ty(TypeDef::Func(f32t, vec![i32t, f32t]));
        let un_f = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);
        let bin_ty = m.ty(TypeDef::Func(f32t, vec![i32t, f32t, f32t]));
        let bin_f = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![f32t, f32t, f32t, f32t, f32t]));
        let sink = m.function("dx.op.testSink.f32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let (k0, k1, k7, k25, k35, k93) = (
            m.i32(0), m.i32(1), m.i32(7), m.i32(25), m.i32(35), m.i32(93),
        );
        let f0 = m.f32(0);
        let f1 = m.f32(1.0f32.to_bits());
        let eps = m.f32(1e-6f32.to_bits());
        let subnorm = m.f32(1e-40f32.to_bits());

        let t0 = m.call(entry, tid, vec![k93, k0]);
        let t1 = m.call(entry, tid, vec![k93, k1]);
        let x = m.cast(entry, Cast::Bitcast, t0, f32t);
        let y = m.cast(entry, Cast::Bitcast, t1, f32t);
        let sat_y = m.call(entry, un_f, vec![k7, y]);

        let mk_legacy = |m: &mut Module, b: usize, a: V, bb: V| -> V {
            let p = m.bin(b, Bin::Mul, a, bb);
            let az = m.cmp(b, pred::OEQ, a, f0);
            let bz = m.cmp(b, pred::OEQ, bb, f0);
            let z = m.bin(b, Bin::Or, az, bz);
            m.select(b, z, f0, p)
        };

        // 1. Self-square `legacy_mul(x, x)` -> unconditionally plain `x * x`.
        let r_sq = mk_legacy(&mut m, entry, x, x);
        // 2. `Rsqrt(FMax(x, 1e-6))` is finite -> `legacy_mul(rs, sat_y)` drops guard completely.
        let xm = m.call(entry, bin_f, vec![k35, x, eps]);
        let rs = m.call(entry, un_f, vec![k25, xm]);
        let r_rsqrt = mk_legacy(&mut m, entry, rs, sat_y);
        // 3. `1.0 / FMax(x, 1e-6)` is finite -> `legacy_mul(rcp, sat_y)` drops guard completely.
        let rcp = m.bin(entry, Bin::SDiv, f1, xm);
        let r_div = mk_legacy(&mut m, entry, rcp, sat_y);
        // 4. `FMax(legacy_mul(x, y), +0.0)` with -0.0-insensitive sink (FAbs) drops guard.
        let lm_xy = mk_legacy(&mut m, entry, x, y);
        let fm_xy = m.call(entry, bin_f, vec![k35, lm_xy, f0]);
        let k6 = m.i32(6);
        let r_fmax0 = m.call(entry, un_f, vec![k6, fm_xy]);
        // 5. FTZ negative test: `Rsqrt(FMax(x, 1e-40))` (subnormal < MIN_POSITIVE) MUST keep guard!
        let xm_sub = m.call(entry, bin_f, vec![k35, x, subnorm]);
        let rs_sub = m.call(entry, un_f, vec![k25, xm_sub]);
        let r_sub = mk_legacy(&mut m, entry, rs_sub, sat_y);

        m.call(entry, sink, vec![r_sq, r_rsqrt, r_div, r_fmax0, r_sub]);
        m.terminate(entry, Term::Ret);

        let before: Vec<_> = (0..32)
            .map(|s| super::super::interp::run(&m, s, 10_000))
            .collect();
        m.optimise(DEAD | FOLD | REUSE | FINITE_MUL | BIT_ALG | GUARDED_FUSE | MINCUT_RETYPE | CS_HOT);

        let remaining_selects = m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(
            remaining_selects, 1,
            "only the subnormal-clamped FTZ negative test should retain its legacy_mul select"
        );
        for (seed, exp) in before.iter().enumerate() {
            let got = super::super::interp::run(&m, seed as u64, 10_000);
            assert!(got.finished && exp.effects == got.effects, "mismatch for seed {seed}");
        }
        m.write();
    }

    #[test]
    fn cs_hot_fold_countbits_zero_cmps_and_redundant_tgsm_barriers() {
        let mut m = Module::default();
        let voidt = m.void();
        let i32t = m.int(32);
        let arr_ty = m.ty(TypeDef::Array(160, i32t));
        let lds = m.global("lds", arr_ty, 3);

        let tid_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let cb_ty = m.ty(TypeDef::Func(i32t, vec![i32t, i32t]));
        let cb = m.function("dx.op.unaryBits.i32", cb_ty, Some(Attr::ReadNone), false);
        let bar_ty = m.ty(TypeDef::Func(voidt, vec![i32t, i32t]));
        let bar = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let sink_ty = m.ty(TypeDef::Func(voidt, vec![i32t, i32t, i32t]));
        let sink = m.function("dx.op.testSink.i32", sink_ty, None, false);
        let main_ty = m.ty(TypeDef::Func(voidt, vec![]));
        m.function("main", main_ty, None, true);

        let entry = m.new_block();
        let (k0, k1, k9, k31, k80, k93, k128, k131) = (
            m.i32(0), m.i32(1), m.i32(9), m.i32(31), m.i32(80), m.i32(93), m.i32(128), m.i32(131),
        );
        let a = m.call(entry, tid, vec![k93, k0]);
        let b = m.call(entry, tid, vec![k93, k1]);

        // Countbits zero comparisons: single and sum of two.
        let ca = m.call(entry, cb, vec![k31, a]);
        let cb_v = m.call(entry, cb, vec![k31, b]);
        let csum = m.bin(entry, Bin::Add, ca, cb_v);
        let eq0 = m.cmp(entry, pred::EQ, ca, k0);
        let ne0 = m.cmp(entry, pred::NE, csum, k0);
        let s1 = m.select(entry, eq0, k1, k0);
        let s2 = m.select(entry, ne0, k1, k0);

        // LDS exchange barriers:
        // B0 -> load @lds[128] -> B1 (redundant: next store is disjoint @lds[131] before B2!) -> store @lds[131] -> B2 -> load @lds[131] -> B3 (needed: followed by overlapping store @lds[131]!).
        let p128 = m.element(entry, lds, k128);
        let p131 = m.element(entry, lds, k131);
        m.store(entry, p128, a);
        m.call(entry, bar, vec![k80, k9]); // B0
        let v128 = m.load(entry, p128);
        m.call(entry, bar, vec![k80, k9]); // B1: redundant trailing barrier
        m.store(entry, p131, b);
        m.call(entry, bar, vec![k80, k9]); // B2
        let v131 = m.load(entry, p131);
        m.call(entry, bar, vec![k80, k9]); // B3: MUST stay (overlapping store to p131 follows!)
        m.store(entry, p131, v128);
        let v_sum = m.bin(entry, Bin::Add, v128, v131);
        m.call(entry, sink, vec![s1, s2, v_sum]);
        m.terminate(entry, Term::Ret);

        m.optimise(DEAD | FOLD | REUSE | BIT_ALG | WAVE_BARRIERS | CS_HOT);

        let cb_cnt = m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| {
                matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.unaryBits.i32")
            })
            .count();
        let bar_cnt = m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| {
                matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.barrier")
            })
            .count();
        assert_eq!(cb_cnt, 0, "Countbits(a)==0 and Countbits(a)+Countbits(b)!=0 must fold away");
        assert_eq!(bar_cnt, 3, "B1 must be eliminated while B0, B2, and overlapping B3 stay");
        m.write();
    }

    // Upstream #3758 / #3883 tests (larpcity/larp), on the merged passes (here
    // `simplify_cfg` and `retype_float_phis` run under [`CFG`], part of [`MODULE`]).
    #[test]
    fn simplify_cfg_resolves_descending_block_phi_chain() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x_val = k.m.call(k.b, k.reads, vec![one, one]);
        let y_val = k.m.call(k.b, k.reads, vec![two, two]);
        let cond = k.m.cmp(k.b, pred::IULT, x_val, y_val);
        // Blocks in non-topological index order: chain `x(3) -> a(1) -> b(2)`.
        let a = k.m.new_block(); // 1
        let b = k.m.new_block(); // 2
        let x = k.m.new_block(); // 3
        let alt = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(cond, x, alt));
        k.m.call(alt, k.writes, vec![y_val, one]);
        k.m.terminate(alt, Term::Ret);

        // Allocate `p_b` before `p_a` so `p_b < p_a` in `insts`.
        let p_b = k.m.phi(b, i32t);
        let p_a = k.m.phi(a, i32t);
        k.m.set_phi(p_a, vec![(x_val, x)]);
        k.m.set_phi(p_b, vec![(p_a, a)]);

        k.m.terminate(x, Term::Br(a));
        k.m.terminate(a, Term::Br(b));
        k.m.call(b, k.writes, vec![p_b, two]);
        k.m.terminate(b, Term::Ret);

        k.m.optimise(FOLD | DEAD | CFG);
        let reached = k.m.reached();
        assert!(!reached[a] && !reached[b], "a and b must coalesce into x");
        assert!(reached[x]);
        assert!(matches!(k.m.blocks[x].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, x), [[x_val, two]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_prune_then_coalesce_resolves_phi_via_repl() {
        // Exercises `prune()` -> `simplify_cfg` coalesce `repl` rewriting in one round.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let true_k = k.m.bool(true);
        // Descending block indices: exit(3) -> alt(2) -> join `j`(1), dead `o`(4).
        let j = k.m.new_block(); // 1
        let alt = k.m.new_block(); // 2
        let exit = k.m.new_block(); // 3
        let o = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(true_k, j, o));
        k.m.terminate(o, Term::Br(j));

        let phi = k.m.phi(j, i32t);
        k.m.set_phi(phi, vec![(v1, k.b), (v2, o)]);
        let cond_in = k.m.call(k.b, k.reads, vec![k2, k2]);
        let c = k.m.cmp(j, pred::IULT, phi, cond_in);
        k.m.terminate(j, Term::CondBr(c, exit, alt));

        k.m.call(alt, k.writes, vec![phi, k2]);
        k.m.terminate(alt, Term::Br(exit));
        let succ_phi = k.m.phi(exit, i32t);
        k.m.set_phi(succ_phi, vec![(phi, j), (k0, alt)]);
        k.m.call(exit, k.writes, vec![succ_phi, k1]);
        k.m.terminate(exit, Term::Ret);

        // Run `prune` + `simplify_cfg` directly (no `merge` beforehand) so `repl` fires.
        assert!(k.m.prune());
        assert!(k.m.simplify_cfg(None, false, false));
        let reached = k.m.reached();
        assert!(!reached[j] && !reached[o], "j must coalesce into entry after prune");
        let Some(Term::CondBr(term_c, _, _)) = k.m.blocks[k.b].term else {
            panic!("expected CondBr in entry");
        };
        let &Op::Cmp(_, ca, _) = &k.m.insts[match term_c {
            V::Inst(id) => id as usize,
            _ => panic!("expected cmp inst as condition"),
        }]
        .op
        else {
            panic!("expected cmp op");
        };
        assert_eq!(ca, v1, "cmp operand must resolve through repl to v1");
        assert_eq!(stores(&k.m, alt), [[v1, k2]], "store operand must resolve to v1");
        let Op::Phi(inc) = &k.m.insts[match succ_phi {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi inst"),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(v1, k.b), (k0, alt)], "successor phi must rewrite operand and block");
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_agreeing_phis_folds() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let z = k.m.new_block();
        let t = k.m.new_block();
        let br_c = k.m.cmp(b, pred::IULT, y, k2);
        k.m.terminate(k.b, Term::CondBr(cond, b, z));
        k.m.terminate(b, Term::CondBr(br_c, t, t));
        k.m.terminate(z, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (x, b), (y, z)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None, false, false));
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(x, b), (y, z)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_disagreeing_phis_kept() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.terminate(b, Term::CondBr(cond, t, t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (y, b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, c)) if a == t && c == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc.len(), 2);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_self_loop_same_target() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let b = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.call(b, k.writes, vec![x, k0]);
        k.m.terminate(b, Term::CondBr(cond, b, b));

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[k.b] && reached[b], "loop entry k.b and self-loop b remain distinct");
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == b));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_thread_into_existing_pred_target_phi_free() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k1]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(!reached[e] && !reached[t]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[x, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_thread_into_phi_target() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, v1, v2);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(v1, e), (v2, k.b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[e] && reached[t], "empty edge block e must stay for t's phi");
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == e && b == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(v1, e), (v2, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_cycle_terminates() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e1, exit));
        k.m.terminate(e1, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.call(exit, k.writes, vec![x, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        let live_empty: Vec<usize> = [e1, e2].into_iter().filter(|&b| reached[b]).collect();
        assert_eq!(live_empty.len(), 1, "cycle collapses to a single self-loop block");
        let rep = live_empty[0];
        assert!(matches!(k.m.blocks[rep].term, Some(Term::Br(dst)) if dst == rep));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_chain_descending_indices() {
        let mut k = kit();
        let (k0, k1, k2, k3, k4, k5) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(2),
            k.m.i32(3),
            k.m.i32(4),
            k.m.i32(5),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c0 = k.m.cmp(k.b, pred::IULT, x, k1);
        let c1 = k.m.cmp(k.b, pred::IULT, x, k2);
        let c2 = k.m.cmp(k.b, pred::IULT, x, k3);
        let c3 = k.m.cmp(k.b, pred::IULT, x, k4);
        let c4 = k.m.cmp(k.b, pred::IULT, x, k5);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let e3 = k.m.new_block();
        let t = k.m.new_block();
        let p0 = k.m.new_block();
        let p1 = k.m.new_block();
        let p2 = k.m.new_block();
        let p3 = k.m.new_block();
        let p4 = k.m.new_block();
        // Every node in `e3 -> e2 -> e1 -> t` has `pred_count >= 2` (e3: 3, e2: 2, e1: 2, t: 2),
        // blocking Step 2 coalescing so Step 3 threads `p4`, folds `p0`/`p2`, and reaps `e3 -> e2 -> e1`.
        k.m.terminate(k.b, Term::CondBr(c0, p0, p1));
        k.m.call(p0, k.writes, vec![x, k0]);
        k.m.terminate(p0, Term::CondBr(c1, e3, e2));
        k.m.call(p1, k.writes, vec![x, k1]);
        k.m.terminate(p1, Term::CondBr(c2, p2, p3));
        k.m.call(p2, k.writes, vec![x, k2]);
        k.m.terminate(p2, Term::CondBr(c3, e3, e1));
        k.m.call(p3, k.writes, vec![x, k3]);
        k.m.terminate(p3, Term::CondBr(c4, p4, t));
        k.m.call(p4, k.writes, vec![x, k4]);
        k.m.terminate(p4, Term::Br(e3));
        k.m.terminate(e3, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.terminate(e1, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None, false, false));
        let reached = k.m.reached();
        assert!(!reached[e3] && !reached[e2] && !reached[e1] && reached[t]);
        assert!(matches!(k.m.blocks[p0].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p2].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p4].term, Some(Term::Br(dst)) if dst == t));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_coalesces_latch_into_header_self_loop() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h = k.m.new_block();
        let l = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let iv = k.m.phi(h, i32t);
        k.m.terminate(h, Term::Br(l));
        let next = k.m.bin(l, Bin::Add, iv, k1);
        let c = k.m.cmp(l, pred::IULT, next, k4);
        k.m.terminate(l, Term::CondBr(c, h, exit));
        k.m.set_phi(iv, vec![(k0, k.b), (next, l)]);
        k.m.call(exit, k.writes, vec![next, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[h] && !reached[l], "latch l must coalesce into h");
        let Op::Phi(inc) = &k.m.insts[match iv {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(k0, k.b), (next, h)]);
        k.m.single_latches();
        k.m.write();
    }

    #[test]
    fn simplify_cfg_ignores_unreachable_preds_fold_only_and_dead() {
        for passes in [FOLD, ALL] {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let x = k.m.call(k.b, k.reads, vec![k0, k0]);
            let c = k.m.cmp(k.b, pred::IULT, x, k1);
            let b = k.m.new_block();
            let u1 = k.m.new_block();
            let u2 = k.m.new_block();
            k.m.terminate(k.b, Term::Br(b));
            let p = k.m.phi(b, i32t);
            k.m.set_phi(p, vec![(x, k.b)]);
            k.m.call(b, k.writes, vec![p, k0]);
            k.m.terminate(b, Term::Ret);
            // Unreachable cycle referencing `p` and branching into `b`.
            let bt = k.m.bool(true);
            let uc = k.m.bin(u1, Bin::Xor, c, bt);
            let _ = k.m.bin(u1, Bin::Add, p, k1);
            k.m.terminate(u1, Term::CondBr(uc, u2, b));
            k.m.terminate(u2, Term::Br(u1));

            k.m.optimise(passes);
            k.m.write();
        }
    }

    #[test]
    fn simplify_cfg_preserves_dedicated_loop_exit() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let init_v = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_c = k.m.cmp(k.b, pred::IULT, init_v, k4);
        let h = k.m.new_block();
        let exit_edge = k.m.new_block();
        let other_arm = k.m.new_block();
        let multi_exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(init_c, h, other_arm));
        let iv = k.m.phi(h, i32t);
        let next = k.m.bin(h, Bin::Add, iv, k1);
        let cont = k.m.cmp(h, pred::IULT, next, k4);
        k.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k.m.set_phi(iv, vec![(k0, k.b), (next, h)]);
        k.m.terminate(exit_edge, Term::Br(multi_exit));
        k.m.call(other_arm, k.writes, vec![init_v, k1]);
        k.m.terminate(other_arm, Term::Br(multi_exit));
        k.m.call(multi_exit, k.writes, vec![init_v, k0]);
        k.m.terminate(multi_exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[exit_edge], "dedicated loop exit edge must be preserved");
        assert!(matches!(k.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_shared_latch_created() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h_out = k.m.new_block();
        let h_in = k.m.new_block();
        let l_out = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h_out));

        let iv_out = k.m.phi(h_out, i32t);
        let next_out = k.m.bin(h_out, Bin::Add, iv_out, k1);
        let cond_out = k.m.cmp(h_out, pred::IULT, next_out, k4);
        k.m.terminate(h_out, Term::CondBr(cond_out, h_in, exit));
        k.m.set_phi(iv_out, vec![(k0, k.b), (next_out, l_out)]);

        let iv_in = k.m.phi(h_in, i32t);
        let next_in = k.m.bin(h_in, Bin::Add, iv_in, k1);
        let cond_in = k.m.cmp(h_in, pred::IULT, next_in, k4);
        k.m.call(h_in, k.writes, vec![iv_in, iv_out]);
        k.m.terminate(h_in, Term::CondBr(cond_in, h_in, l_out));
        k.m.set_phi(iv_in, vec![(k0, h_out), (next_in, h_in)]);

        k.m.terminate(l_out, Term::Br(h_out));
        k.m.call(exit, k.writes, vec![next_out, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        k.m.single_latches();
        let reached = k.m.reached();
        // Ensure no single block branches back to both h_out and h_in.
        for (b, blk) in k.m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            if let Some(Term::CondBr(_, t, f)) = blk.term {
                assert!(
                    !((t == h_in && f == h_out) || (t == h_out && f == h_in)),
                    "block {b} must not share a latch for both loops"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn optimise_final_dce_runs_after_last_cfg_change() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let dead_arg = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cmp = k.m.cmp(k.b, pred::IULT, dead_arg, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cmp, e1, e2));
        k.m.terminate(e1, Term::Br(exit));
        k.m.terminate(e2, Term::Br(exit));
        k.m.call(exit, k.writes, vec![k0, k1]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[k0, k1]]);
        assert!(
            !k.m.funcs.iter().any(|f| f.name == "dx.op.bufferLoad.i32"),
            "now-unused ReadOnly declaration must be dropped after final DCE"
        );
        k.m.write();
    }

    #[test]
    fn loads_lanes_reuse_after_coalesce_but_not_across_join() {
        let build_wave_kit = || {
            let mut k = kit();
            let i1 = k.m.int(1);
            let i32t = k.m.int(32);
            let wty = k.m.func_ty(i1, vec![i32t, i1]);
            k.m.ptr(wty);
            let wave = k.m.function("waveAnyTrue.i1", wty, Some(Attr::ReadOnly), false);
            (k, wave)
        };
        let wave_calls = |m: &Module| -> usize {
            let reached = m.reached();
            m.blocks
                .iter()
                .enumerate()
                .filter(|&(b, _)| reached[b])
                .flat_map(|(_, blk)| blk.body.iter())
                .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "waveAnyTrue.i1"))
                .count()
        };

        // 1. Coalesced `b -> b1` allows identical wave ops to merge within the combined block.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w1 = k.m.call(k.b, wave, vec![op101, bcond]);
        let b1 = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b1));
        let w2 = k.m.call(b1, wave, vec![op101, bcond]);
        let s1 = k.m.select(b1, w1, k1, k0);
        let s2 = k.m.select(b1, w2, k1, k0);
        let sum = k.m.bin(b1, Bin::Add, s1, s2);
        k.m.call(b1, k.writes, vec![sum, k0]);
        k.m.terminate(b1, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 1, "wave ops must reuse once b -> b1 coalesces");
        k.m.write();

        // 2. Across a non-empty diamond join, `join` cannot reuse `b`'s wave op.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, k2, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w_pre = k.m.call(k.b, wave, vec![op101, bcond]);
        let (bt, bf, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(bcond, bt, bf));
        k.m.call(bt, k.writes, vec![k1, k0]);
        k.m.terminate(bt, Term::Br(join));
        k.m.call(bf, k.writes, vec![k2, k0]);
        k.m.terminate(bf, Term::Br(join));
        let w_join = k.m.call(join, wave, vec![op101, bcond]);
        let s_pre = k.m.select(join, w_pre, k1, k0);
        let s_join = k.m.select(join, w_join, k1, k0);
        let sum = k.m.bin(join, Bin::Add, s_pre, s_join);
        k.m.call(join, k.writes, vec![sum, k1]);
        k.m.terminate(join, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 2, "wave op in join must not reuse pre-branch wave op");
        k.m.write();
    }


    #[test]
    fn retype_float_phis_rejects_negative_and_max_payload_snan() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, one_f) = (k.m.i32(0), k.m.i32(1), k.m.f32(1.0f32.to_bits()));
        let (k_nsnan, k_msnan, k_qnan, k_ninf, k_ndenorm) = (
            k.m.i32(0xff80_0001),
            k.m.i32(0x7fbf_ffff),
            k.m.i32(0xffc0_0001),
            k.m.i32(0xff80_0000),
            k.m.i32(0x8000_0001),
        );
        let sel = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c1 = k.m.cmp(k.b, pred::EQ, sel, k0);
        let b1 = k.m.new_block();
        let b2 = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(c1, b1, b2));
        k.m.terminate(b1, Term::Br(head));
        k.m.terminate(b2, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.set_phi(idx, vec![(k0, b1), (k0, b2), (next_idx, head)]);

        let make_loop_phi = |m: &mut Module, init_a: V, init_b: V| {
            let p = m.phi(head, i32t);
            let pf = m.cast(head, Cast::Bitcast, p, f32t);
            let next_f = m.bin(head, Bin::Add, pf, one_f);
            let next_i = m.cast(head, Cast::Bitcast, next_f, i32t);
            m.set_phi(p, vec![(init_a, b1), (init_b, b2), (next_i, head)]);
            (p, m.cast(exit, Cast::Bitcast, p, f32t))
        };

        let (p_nsnan, u_nsnan) = make_loop_phi(&mut k.m, k_nsnan, k_ninf);
        let (p_msnan, u_msnan) = make_loop_phi(&mut k.m, k_msnan, k_ninf);
        let (p_ok, u_ok) = make_loop_phi(&mut k.m, k_qnan, k_ninf);
        let (p_nd, u_nd) = make_loop_phi(&mut k.m, k_ndenorm, k_qnan);
        k.m.terminate(head, Term::CondBr(more, head, exit));

        let s1 = k.m.bin(exit, Bin::Add, u_nsnan, u_msnan);
        let s2 = k.m.bin(exit, Bin::Add, u_ok, u_nd);
        let sum = k.m.bin(exit, Bin::Add, s1, s2);
        let out_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
        k.m.call(exit, k.writes, vec![k0, out_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(k.m.retype_float_phis());
        let ty_of = |v: V| -> Ty { k.m.type_of(v) };
        assert_eq!(ty_of(p_nsnan), i32t, "negative sNaN 0xff80_0001 must stay i32");
        assert_eq!(ty_of(p_msnan), i32t, "max-payload sNaN 0x7fbf_ffff must stay i32");
        assert_eq!(ty_of(p_ok), f32t, "0xffc0_0001 / 0xff80_0000 must retype to f32");
        assert_eq!(ty_of(p_nd), f32t, "0x8000_0001 / 0xffc0_0001 must retype to f32");

        let float_bits_in_phi = |phi: V| -> Vec<u32> {
            let V::Inst(id) = phi else { unreachable!() };
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            inc.iter()
                .filter_map(|&(v, _)| match v {
                    V::Const(c) => match k.m.consts[c as usize].1 {
                        Const::Float(b) => Some(b),
                        _ => None,
                    },
                    _ => None,
                })
                .collect()
        };
        assert_eq!(float_bits_in_phi(p_ok), vec![0xffc0_0001, 0xff80_0000]);
        assert_eq!(float_bits_in_phi(p_nd), vec![0x8000_0001, 0xffc0_0001]);
        k.m.write();
    }

    #[test]
    fn retype_float_phis_swapped_header_phis() {
        let mut results: Vec<[bool; 2]> = Vec::new();
        for p_first in [true, false] {
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let ra = k.m.call(k.b, k.reads, vec![k0, k0]);
            let rb = k.m.call(k.b, k.reads, vec![k0, k1]);
            let fa = k.m.cast(k.b, Cast::SiToFp, ra, f32t);
            let fb = k.m.cast(k.b, Cast::SiToFp, rb, f32t);
            let ba = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
            let bb = k.m.cast(k.b, Cast::Bitcast, fb, i32t);
            let l = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(k.b, Term::Br(l));

            let (p, q) = if p_first {
                (k.m.phi(l, i32t), k.m.phi(l, i32t))
            } else {
                let q = k.m.phi(l, i32t);
                let p = k.m.phi(l, i32t);
                (p, q)
            };
            k.m.set_phi(p, vec![(ba, k.b), (q, l)]);
            k.m.set_phi(q, vec![(bb, k.b), (p, l)]);
            let pf = k.m.cast(l, Cast::Bitcast, p, f32t);
            let qf = k.m.cast(l, Cast::Bitcast, q, f32t);
            let cnt = k.m.call(l, k.reads, vec![k1, k0]);
            let cont = k.m.cmp(l, pred::NE, cnt, k0);
            k.m.terminate(l, Term::CondBr(cont, l, exit));
            let sum = k.m.bin(exit, Bin::Add, pf, qf);
            let sum_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
            k.m.call(exit, k.writes, vec![k0, sum_i]);
            k.m.terminate(exit, Term::Ret);

            assert!(k.m.retype_float_phis());
            for phi in [p, q] {
                let V::Inst(id) = phi else { unreachable!() };
                assert_eq!(k.m.insts[id as usize].ty, f32t);
                let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                    panic!()
                };
                for &(v, _) in inc {
                    assert_eq!(k.m.type_of(v), f32t);
                }
            }
            k.m.write();
            results.push([k.m.type_of(p) == f32t, k.m.type_of(q) == f32t]);
        }
        assert_eq!(results[0], [true, true]);
        assert_eq!(results[0], results[1]);
    }

    #[test]
    fn retype_float_phis_duplicate_pred_entries_stay_identical() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k_const, k_undef) = (k.m.i32(0), k.m.i32(0x3f80_0000), k.m.undef(i32t));
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, h, h));

        let p_const = k.m.phi(h, i32t);
        let p_undef = k.m.phi(h, i32t);
        k.m.set_phi(p_const, vec![(k_const, k.b), (k_const, k.b)]);
        k.m.set_phi(p_undef, vec![(k_undef, k.b), (k_undef, k.b)]);
        let f1 = k.m.cast(h, Cast::Bitcast, p_const, f32t);
        let f2 = k.m.cast(h, Cast::Bitcast, p_undef, f32t);
        let sum = k.m.bin(h, Bin::Add, f1, f2);
        let sum_i = k.m.cast(h, Cast::Bitcast, sum, i32t);
        k.m.call(h, k.writes, vec![k0, sum_i]);
        k.m.terminate(h, Term::Ret);

        assert!(k.m.retype_float_phis());
        for phi in [p_const, p_undef] {
            let V::Inst(id) = phi else { unreachable!() };
            assert_eq!(k.m.insts[id as usize].ty, f32t);
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            assert_eq!(inc.len(), 2);
            assert_eq!(inc[0], inc[1], "duplicate pred entries must stay identical V");
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_idempotent_and_no_f32_type() {
        // 1. i32-only module (no float type registered) returns false cleanly.
        let mut k = kit();
        let i32t = k.m.int(32);
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let p = k.m.phi(h, i32t);
        k.m.set_phi(p, vec![(r, k.b)]);
        k.m.call(h, k.writes, vec![k0, p]);
        k.m.terminate(h, Term::Ret);
        assert!(!k.m.retype_float_phis());
        k.m.write();

        // 2. Second call after retype returns false.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, kf) = (k2.m.i32(0), k2.m.f32(1.0f32.to_bits()));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let rf = k2.m.cast(k2.b, Cast::SiToFp, r, f32t);
        let rbi = k2.m.cast(k2.b, Cast::Bitcast, rf, i32t);
        let br_f = k2.m.cmp(k2.b, pred::NE, r, k0);
        let (b1, b2, j) = (k2.m.new_block(), k2.m.new_block(), k2.m.new_block());
        k2.m.terminate(k2.b, Term::CondBr(br_f, b1, b2));
        k2.m.terminate(b1, Term::Br(j));
        k2.m.terminate(b2, Term::Br(j));
        let phi = k2.m.phi(j, i32t);
        let one_bits = k2.m.i32(0x3f80_0000);
        k2.m.set_phi(phi, vec![(rbi, b1), (one_bits, b2)]);
        let used = k2.m.cast(j, Cast::Bitcast, phi, f32t);
        let sum = k2.m.bin(j, Bin::Add, used, kf);
        let sum_i = k2.m.cast(j, Cast::Bitcast, sum, i32t);
        k2.m.call(j, k2.writes, vec![k0, sum_i]);
        k2.m.terminate(j, Term::Ret);
        assert!(k2.m.retype_float_phis());
        assert!(!k2.m.retype_float_phis(), "second retype call must return false");
        k2.m.write();
    }

    #[test]
    fn bitcast_select_fold() {
        // 1. Fold `bitcast(select(c, bc(fa), undef_i)) -> select(c, fa, undef_f)`.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let fa = k.m.cast(k.b, Cast::SiToFp, r, f32t);
        let bc_fa = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
        let undef_i = k.m.undef(i32t);
        let sel = k.m.select(k.b, cond, bc_fa, undef_i);
        let bc_sel = k.m.cast(k.b, Cast::Bitcast, sel, f32t);
        let out_i = k.m.cast(k.b, Cast::FpToSi, bc_sel, i32t);
        k.m.call(k.b, k.writes, vec![k0, out_i]);
        k.m.terminate(k.b, Term::Ret);

        let V::Inst(sel_id) = bc_sel else { unreachable!() };
        k.m.optimise(FOLD | DEAD | CFG);
        assert!(matches!(
            k.m.insts[sel_id as usize].op,
            Op::Select(c, a, b) if c == cond && a == fa && matches!(b, V::Const(ci) if k.m.consts[ci as usize] == (f32t, Const::Undef))
        ));
        k.m.write();

        // 2. sNaN on second arm must refuse the fold WITHOUT leaking constants into `m.consts` from the first arm.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, k_one_bits, k_snan) = (k2.m.i32(0), k2.m.i32(0x3f80_0000), k2.m.i32(0x7f80_0001));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let cond = k2.m.cmp(k2.b, pred::NE, r, k0);
        let sel = k2.m.select(k2.b, cond, k_one_bits, k_snan);
        let bc_sel = k2.m.cast(k2.b, Cast::Bitcast, sel, f32t);
        let out_i = k2.m.cast(k2.b, Cast::FpToSi, bc_sel, i32t);
        k2.m.call(k2.b, k2.writes, vec![k0, out_i]);
        k2.m.terminate(k2.b, Term::Ret);

        let consts_before = k2.m.consts.len();
        let mut changed = false;
        let V::Inst(bc_id) = bc_sel else { unreachable!() };
        assert_eq!(k2.m.simplify(bc_id, &mut changed, 0), None);
        assert!(!changed, "sNaN second arm must not fold");
        assert_eq!(
            k2.m.consts.len(),
            consts_before,
            "failed select-bitcast fold must not leak first-arm f32 constant"
        );
    }

    #[test]
    fn umin_folding_and_blackwell_hang_guard_safety() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let umin_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        k.m.ptr(umin_ty);
        let umin_fn = k.m.function("dx.op.binary.i32", umin_ty, Some(Attr::ReadNone), false);
        let op40 = k.m.i32(40);
        let k0 = k.m.i32(0);
        let k1 = k.m.i32(1);
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);

        let umin = |m: &mut Module, a: V, b: V| m.call(k.b, umin_fn, vec![op40, a, b]);

        // 1. UMin(const_a, const_b) -> min(a, b)
        let k500 = k.m.i32(500);
        let k100 = k.m.i32(100);
        let c_fold = umin(&mut k.m, k500, k100);

        // 2. UMin(UMin(x, 606782), 999999) -> UMin(x, 606782)
        let k606 = k.m.i32(606_782);
        let k999 = k.m.i32(999_999);
        let u1 = umin(&mut k.m, x, k606);
        let u1_outer = umin(&mut k.m, u1, k999);

        // 3. UMin(UMin(y, 999999), 606782) -> UMin(y, 606782) (inner dropped)
        let u2 = umin(&mut k.m, y, k999);
        let u2_outer = umin(&mut k.m, u2, k606);

        // 4. Provably in-range t252 offset: UMin((x >> 5) << 2, 0x7fffffc0) -> (x >> 5) << 2
        let guard = k.m.i32(0x7fff_ffc0);
        let k5 = k.m.i32(5);
        let k2 = k.m.i32(2);
        let sh5 = k.m.bin(k.b, Bin::LShr, x, k5);
        let t252_byte = k.m.bin(k.b, Bin::Shl, sh5, k2);
        let t252_clamped = umin(&mut k.m, t252_byte, guard);

        // 5. Provably in-range t253 offset: UMin(UMin(x, 2097151) << 2, 0x7fffffc0) -> UMin(x, 2097151) << 2
        let k2m = k.m.i32(2_097_151);
        let slot = umin(&mut k.m, x, k2m);
        let t253_byte = k.m.bin(k.b, Bin::Shl, slot, k2);
        let t253_clamped = umin(&mut k.m, t253_byte, guard);

        // 6. ZExt(i1) and Select of masked values <= guard
        let cmp = k.m.cmp(k.b, pred::NE, x, k0);
        let zx = k.m.cast(k.b, Cast::ZExt, cmp, i32t);
        let k32 = k.m.i32(32);
        let zx_clamped = umin(&mut k.m, zx, k32);

        // 7. NEGATIVE / BLACKWELL HANG-GUARD TESTS: MUST NOT BE REMOVED!
        let k4 = k.m.i32(4);
        // 7a. Unproven dynamic x
        let keep_dyn = umin(&mut k.m, x, guard);
        // 7b. `in_heap` `entry << 4` (unbounded shift)
        let sh4 = k.m.bin(k.b, Bin::Shl, x, k4);
        let keep_sh4 = umin(&mut k.m, sh4, guard);
        // 7c. `(x & 0x07FF_FFFF) << 4`: max is 0x7FFF_FFF0 > 0x7FFF_FFC0!
        let m27 = k.m.i32(0x07ff_ffff);
        let masked27 = k.m.bin(k.b, Bin::And, x, m27);
        let sh4_27 = k.m.bin(k.b, Bin::Shl, masked27, k4);
        let keep_27 = umin(&mut k.m, sh4_27, guard);
        // 7d. `x + 4` (can wrap past 2^32!)
        let add4 = k.m.bin(k.b, Bin::Add, x, k4);
        let keep_add4 = umin(&mut k.m, add4, guard);
        let bfe_ty = k.m.func_ty(i32t, vec![i32t; 4]);
        k.m.ptr(bfe_ty);
        let bfe = k.m.function("dx.op.tertiary.i32", bfe_ty, Some(Attr::ReadNone), false);
        let signed = k.m.i32(51);
        let extracted = k.m.call(k.b, bfe, vec![signed, k5, k4, x]);
        let keep_signed = umin(&mut k.m, extracted, guard);

        // Keep all results live via writes.
        let mut sink = c_fold;
        for v in [
            u1_outer,
            u2_outer,
            t252_clamped,
            t253_clamped,
            zx_clamped,
            keep_dyn,
            keep_sh4,
            keep_27,
            keep_add4,
            keep_signed,
        ] {
            sink = k.m.bin(k.b, Bin::Add, sink, v);
        }
        k.m.call(k.b, k.writes, vec![k0, sink]);
        k.m.terminate(k.b, Term::Ret);

        k.m.optimise(FOLD | REUSE | DEAD);

        // Count remaining UMin calls:
        // Kept: u1, u2_outer, slot, keep_dyn, keep_sh4, keep_27, keep_add4 and keep_signed.
        // Folded away: c_fold, u1_outer, u2 (inner), t252_clamped, t253_clamped, zx_clamped = 6 removed!
        let umin_calls: Vec<(V, V)> = k.m.blocks[k.b]
            .body
            .iter()
            .filter_map(|&id| match &k.m.insts[id as usize].op {
                Op::Call(f, args) => k.m.umin_args(*f, args),
                _ => None,
            })
            .collect();
        assert_eq!(
            umin_calls.len(),
            8,
            "expected 3 inner clamps and 5 hang guards, got {umin_calls:?}"
        );
        assert!(umin_calls.contains(&(extracted, guard)));
        let guard_calls = umin_calls
            .iter()
            .filter(|&&(_, b)| k.m.int_k(b) == Some((32, 0x7fff_ffc0)))
            .count();
        assert_eq!(
            guard_calls, 5,
            "all unproven 0x7fffffc0 hang guards must be preserved, got {umin_calls:?}"
        );
        // Confirm no 999_999 clamp survived.
        assert!(
            !umin_calls
                .iter()
                .any(|&(_, b)| k.m.int_k(b) == Some((32, 999_999))),
            "outer redundant 999999 clamp must be folded away"
        );
        k.m.write();
    }

    #[test]
    fn s1b_slot_memory_fixed_cse_across_store() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind =
            m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty =
            m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store =
            m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let slot_mem = m.i32(u32::from(SLOT_MEMORY));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c11 = m.i32(11);
        let bind_mem = m.aggregate(bind_ty, &[slot_mem, slot_mem, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let b_false = m.bool(false);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let undef = m.undef(i32t);
        let mask15 = m.i8(15);

        let h_mem_raw = m.call(b, f_bind, vec![op_bind, bind_mem, slot_mem, b_false]);
        let h_mem = m.call(b, f_ann, vec![op_ann, h_mem_raw, props]);
        let h_uav_raw = m.call(b, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b, f_ann, vec![op_ann, h_uav_raw, props]);

        let r1 = m.call(b, f_load, vec![op_load, h_mem, c0, undef, mask15, c4]);
        let v1 = m.extract(b, r1, 0);
        m.call(b, f_store, vec![op_store, h_uav, c0, undef, v1, v1, v1, v1, mask15, c4]);
        let r2 = m.call(b, f_load, vec![op_load, h_mem, c0, undef, mask15, c4]);
        let v2 = m.extract(b, r2, 0);
        let sum = m.bin(b, Bin::Add, v1, v2);
        m.call(b, f_store, vec![op_store, h_uav, c4, undef, sum, sum, sum, sum, mask15, c4]);
        m.terminate(b, Term::Ret);

        m.optimise(FIXED | REUSE | DEAD);
        let mem_loads = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"))
            .count();
        assert_eq!(mem_loads, 1, "SLOT_MEMORY (t254) loads must CSE across buffer stores under FIXED");
        m.write();
    }

    #[test]
    fn s2_select_i1_collapse_algebra_and_learn_select() {
        // 1. select i1 collapse, CondBr inversion, xor/and/or identities, pow2 udiv/urem.
        let mut k = kit();
        let i1t = k.m.int(1);
        let (k0, k1, k2, k8, k16) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(8), k.m.i32(16));
        let (bt, bf, bu) = (k.m.bool(true), k.m.bool(false), k.m.undef(i1t));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let z = k.m.call(k.b, k.reads, vec![k1, k0]);
        let c = k.m.cmp(k.b, pred::NE, x, k0);
        let t = k.m.cmp(k.b, pred::NE, y, k0);
        let f = k.m.cmp(k.b, pred::NE, z, k0);

        let s_not = k.m.select(k.b, c, bf, bt);
        let s_and = k.m.select(k.b, c, t, bf);
        let s_or = k.m.select(k.b, c, bt, f);
        let s_undef = k.m.select(k.b, c, bu, bf);
        let s_inv = k.m.select(k.b, s_not, x, y);
        let x_dbl = k.m.bin(k.b, Bin::Xor, s_not, bt);
        let a_abs = k.m.bin(k.b, Bin::And, c, s_and);
        let a_comp = k.m.bin(k.b, Bin::And, c, s_not);
        let udiv8 = k.m.bin(k.b, Bin::UDiv, x, k8);
        let urem16 = k.m.bin(k.b, Bin::URem, x, k16);

        let pick_dbl = k.m.select(k.b, x_dbl, k1, k0);
        let pick_abs = k.m.select(k.b, a_abs, k1, k0);
        let pick_comp = k.m.select(k.b, a_comp, k1, k2);
        let pick_or = k.m.select(k.b, s_or, k1, k0);
        let pick_undef = k.m.select(k.b, s_undef, k1, k0);
        k.m.call(k.b, k.writes, vec![s_inv, udiv8]);
        k.m.call(k.b, k.writes, vec![urem16, pick_dbl]);
        k.m.call(k.b, k.writes, vec![pick_abs, pick_comp]);
        k.m.call(k.b, k.writes, vec![pick_or, pick_undef]);

        let b_then = k.m.new_block();
        let b_else = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(s_not, b_then, b_else));
        k.m.call(b_then, k.writes, vec![k1, k0]);
        k.m.terminate(b_then, Term::Ret);
        k.m.call(b_else, k.writes, vec![k2, k0]);
        k.m.terminate(b_else, Term::Ret);

        k.m.optimise(FOLD | REUSE | FACTS | DEAD);

        let inst_op = |v: V| -> &Op {
            let V::Inst(id) = v else { panic!("expected inst") };
            &k.m.insts[id as usize].op
        };
        assert!(matches!(inst_op(s_and), Op::Bin(Bin::And, a, b) if *a == c && *b == t));
        assert!(matches!(inst_op(s_or), Op::Bin(Bin::Or, a, b) if *a == c && *b == f));
        assert!(
            matches!(inst_op(s_undef), Op::Select(cond, a, b) if *cond == c && *a == bu && *b == bf),
            "select(c, undef, false) must NOT be rewritten to and"
        );
        assert!(
            matches!(inst_op(s_inv), Op::Select(cond, a, b) if *cond == c && *a == y && *b == x),
            "select(xor(c, true), x, y) must invert to select(c, y, x)"
        );
        assert!(
            matches!(inst_op(udiv8), Op::Bin(Bin::LShr, a, s) if *a == x && k.m.int_k(*s) == Some((32, 3))),
            "udiv by 8 must fold to lshr by 3"
        );
        assert!(
            matches!(inst_op(urem16), Op::Bin(Bin::And, a, m) if *a == x && k.m.int_k(*m) == Some((32, 15))),
            "urem by 16 must fold to and with 15"
        );
        assert!(
            matches!(inst_op(pick_dbl), Op::Select(cond, ..) if *cond == c),
            "xor(xor(c, true), true) must collapse to c"
        );
        assert!(
            matches!(inst_op(pick_abs), Op::Select(cond, ..) if *cond == s_and),
            "and(c, and(c, t)) must collapse to inner and"
        );
        assert_eq!(stores(&k.m, k.b)[2][1], k2, "and(c, xor(c, true)) must fold to false -> k2");
        assert!(
            matches!(k.m.blocks[k.b].term, Some(Term::CondBr(cond, a, b)) if cond == c && a == b_else && b == b_then),
            "CondBr(xor(c, true), t, f) must invert to CondBr(c, f, t)"
        );
        k.m.write();

        // 2. learn(Op::Select) with FACTS only (no FOLD rewriting Select -> And/Or).
        let mut k2_kit = kit();
        let (z0, z1, z2) = (k2_kit.m.i32(0), k2_kit.m.i32(1), k2_kit.m.i32(2));
        let (y_true, y_false) = (k2_kit.m.bool(true), k2_kit.m.bool(false));
        let a = k2_kit.m.call(k2_kit.b, k2_kit.reads, vec![z0, z0]);
        let b_val = k2_kit.m.call(k2_kit.b, k2_kit.reads, vec![z0, z1]);
        let c1 = k2_kit.m.cmp(k2_kit.b, pred::NE, a, z0);
        let t1 = k2_kit.m.cmp(k2_kit.b, pred::NE, b_val, z0);
        // select(c1, t1, false): holds == true forces c1 = true and t1 = true;
        // holds == false forces NEITHER.
        let sel_and = k2_kit.m.select(k2_kit.b, c1, t1, y_false);
        let b_true = k2_kit.m.new_block();
        let b_false = k2_kit.m.new_block();
        k2_kit.m.terminate(k2_kit.b, Term::CondBr(sel_and, b_true, b_false));

        let use_c_in_true = k2_kit.m.select(b_true, c1, z1, z0);
        let use_t_in_true = k2_kit.m.select(b_true, t1, z2, z0);
        k2_kit.m.call(b_true, k2_kit.writes, vec![use_c_in_true, use_t_in_true]);
        k2_kit.m.terminate(b_true, Term::Ret);

        let use_c_in_false = k2_kit.m.select(b_false, c1, z1, z0);
        // Also test holds == false on select(c1, true, t1) -> forces c1 = false and t1 = false.
        let sel_or = k2_kit.m.select(b_false, c1, y_true, t1);
        let b_or_t = k2_kit.m.new_block();
        let b_or_f = k2_kit.m.new_block();
        k2_kit.m.call(b_false, k2_kit.writes, vec![use_c_in_false, z0]);
        k2_kit.m.terminate(b_false, Term::CondBr(sel_or, b_or_t, b_or_f));

        let use_c_or_t = k2_kit.m.select(b_or_t, c1, z1, z0);
        k2_kit.m.call(b_or_t, k2_kit.writes, vec![use_c_or_t, z1]);
        k2_kit.m.terminate(b_or_t, Term::Ret);

        let use_c_or_f = k2_kit.m.select(b_or_f, c1, z1, z0);
        let use_t_or_f = k2_kit.m.select(b_or_f, t1, z2, z0);
        k2_kit.m.call(b_or_f, k2_kit.writes, vec![use_c_or_f, use_t_or_f]);
        k2_kit.m.terminate(b_or_f, Term::Ret);

        k2_kit.m.optimise(FACTS | DEAD);
        let sel_cond = |v: V| -> V {
            let V::Inst(id) = v else { unreachable!() };
            match k2_kit.m.insts[id as usize].op {
                Op::Select(cond, ..) => cond,
                _ => panic!("expected select"),
            }
        };
        assert_eq!(sel_cond(use_c_in_true), y_true, "select(c, t, false)==true learns c=true");
        assert_eq!(sel_cond(use_t_in_true), y_true, "select(c, t, false)==true learns t=true");
        assert_eq!(sel_cond(use_c_in_false), c1, "select(c, t, false)==false must not learn c");
        assert_eq!(sel_cond(use_c_or_t), c1, "select(c, true, t)==true must not learn c");
        assert_eq!(sel_cond(use_c_or_f), y_false, "select(c, true, t)==false learns c=false");
        assert_eq!(sel_cond(use_t_or_f), y_false, "select(c, true, t)==false learns t=false");
        k2_kit.m.write();
    }

    #[test]
    fn s4_threads_single_pred_phi_trampoline_and_preserves_invariants() {
        // 1. Safe 1-pred empty trampoline into PHI join threads and rewrites PHI incoming block.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let other = k.m.new_block();
        let join = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, other));
        k.m.terminate(e, Term::Br(join));
        k.m.call(other, k.writes, vec![y, k1]);
        k.m.terminate(other, Term::Br(join));
        let phi = k.m.phi(join, i32t);
        k.m.set_phi(phi, vec![(x, e), (y, other)]);
        k.m.call(join, k.writes, vec![phi, k0]);
        k.m.terminate(join, Term::Ret);

        k.m.optimise(DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | CFG);
        let reached = k.m.reached();
        assert!(!reached[e], "safe 1-pred empty trampoline e into PHI block must thread");
        assert!(reached[k.b] && reached[other] && reached[join]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == join && b == other));
        let Op::Phi(inc) = &k.m.insts[match phi {
            V::Inst(id) => id as usize,
            _ => unreachable!(),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(x, k.b), (y, other)]);
        k.m.write();

        // 2. Double trampoline `p -> (e1, e2) -> join` threads at most ONE arm so `p` is not duplicated.
        let mut k2 = kit();
        let i32t = k2.m.int(32);
        let (k0, k1) = (k2.m.i32(0), k2.m.i32(1));
        let x = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let y = k2.m.call(k2.b, k2.reads, vec![k0, k1]);
        let cond = k2.m.cmp(k2.b, pred::IULT, x, y);
        let (e1, e2, join) = (k2.m.new_block(), k2.m.new_block(), k2.m.new_block());
        k2.m.terminate(k2.b, Term::CondBr(cond, e1, e2));
        k2.m.terminate(e1, Term::Br(join));
        k2.m.terminate(e2, Term::Br(join));
        let phi = k2.m.phi(join, i32t);
        k2.m.set_phi(phi, vec![(x, e1), (y, e2)]);
        k2.m.call(join, k2.writes, vec![phi, k0]);
        k2.m.terminate(join, Term::Ret);

        k2.m.optimise(DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | CFG);
        let r2 = k2.m.reached();
        assert_eq!(
            usize::from(r2[e1]) + usize::from(r2[e2]),
            1,
            "exactly one of the two trampolines must survive to avoid duplicate pred in PHI"
        );
        k2.m.write();

        // 3. Dedicated loop exit into a multi-pred PHI target MUST NOT be threaded.
        let mut k3 = kit();
        let i32t = k3.m.int(32);
        let (k0, k1, k4) = (k3.m.i32(0), k3.m.i32(1), k3.m.i32(4));
        let init_v = k3.m.call(k3.b, k3.reads, vec![k0, k0]);
        let init_c = k3.m.cmp(k3.b, pred::IULT, init_v, k4);
        let h = k3.m.new_block();
        let exit_edge = k3.m.new_block();
        let other_arm = k3.m.new_block();
        let multi_exit = k3.m.new_block();
        k3.m.terminate(k3.b, Term::CondBr(init_c, h, other_arm));
        let iv = k3.m.phi(h, i32t);
        let next = k3.m.bin(h, Bin::Add, iv, k1);
        let cont = k3.m.cmp(h, pred::IULT, next, k4);
        k3.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k3.m.set_phi(iv, vec![(k0, k3.b), (next, h)]);
        k3.m.terminate(exit_edge, Term::Br(multi_exit));
        k3.m.call(other_arm, k3.writes, vec![init_v, k1]);
        k3.m.terminate(other_arm, Term::Br(multi_exit));
        let exit_phi = k3.m.phi(multi_exit, i32t);
        k3.m.set_phi(exit_phi, vec![(next, exit_edge), (init_v, other_arm)]);
        k3.m.call(multi_exit, k3.writes, vec![exit_phi, k0]);
        k3.m.terminate(multi_exit, Term::Ret);

        k3.m.optimise(DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | CFG);
        let r3 = k3.m.reached();
        assert!(r3[exit_edge], "dedicated loop exit into multi-pred PHI block must be preserved");
        assert!(matches!(k3.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge));
        k3.m.write();
    }

    #[test]
    fn known_u32_max_and_f32_finiteness_bounds() {
        let mut k = kit();
        let (i1t, i8t, i32t, f32t) = (k.m.int(1), k.m.int(8), k.m.int(32), k.m.float());
        let (k0, k1, k2, k4, k5) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(4), k.m.i32(5));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::NE, x, k0);

        // DXIL intrinsic helpers for known_u32_max.
        let bin_i32_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        k.m.ptr(bin_i32_ty);
        let bin_i32 = k.m.function("dx.op.binary.i32", bin_i32_ty, Some(Attr::ReadNone), false);
        let unary_bits_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
        k.m.ptr(unary_bits_ty);
        let unary_bits =
            k.m.function("dx.op.unaryBits.i32", unary_bits_ty, Some(Attr::ReadNone), false);
        let id0_ty = k.m.func_ty(i32t, vec![i32t]);
        k.m.ptr(id0_ty);
        let flat_tid = k.m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            id0_ty,
            Some(Attr::ReadNone),
            false,
        );
        let lane_fn = k.m.function("dx.op.waveGetLaneIndex", id0_ty, Some(Attr::ReadOnly), false);
        let tid_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
        k.m.ptr(tid_ty);
        let tid_fn = k.m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);

        let op96 = k.m.i32(96);
        let op95 = k.m.i32(95);
        let op111 = k.m.i32(111);
        let op31 = k.m.i32(31);
        let op32 = k.m.i32(32);
        let op39 = k.m.i32(39);
        let op40 = k.m.i32(40);
        let bt = k.m.bool(true);

        let v_flat = k.m.call(k.b, flat_tid, vec![op96]);
        let v_tid = k.m.call(k.b, tid_fn, vec![op95, k0]);
        let v_lane = k.m.call(k.b, lane_fn, vec![op111]);
        let v_cnt = k.m.call(k.b, unary_bits, vec![op31, x]);
        let v_fblo = k.m.call(k.b, unary_bits, vec![op32, x]);
        let v_umax = k.m.call(k.b, bin_i32, vec![op39, v_lane, v_cnt]);
        let v_umin = k.m.call(k.b, bin_i32, vec![op40, x, k4]);
        let v_or44 = k.m.bin(k.b, Bin::Or, v_umin, v_umin);
        let v_lshr_dyn = k.m.bin(k.b, Bin::LShr, v_lane, x);
        let v_mul_ok = k.m.bin(k.b, Bin::Mul, v_flat, k4);
        let v_mul_ovf = k.m.bin(k.b, Bin::Mul, x, k4);
        let v_zext_i1 = k.m.cast(k.b, Cast::ZExt, cond, i32t);
        let v_i8_k = k.m.i8(255);
        let v_zext_i8 = k.m.cast(k.b, Cast::ZExt, v_i8_k, i32t);
        let v_urem = k.m.bin(k.b, Bin::URem, x, k5);
        let v_udiv = k.m.bin(k.b, Bin::UDiv, v_flat, k2);
        let v_add_ok = k.m.bin(k.b, Bin::Add, v_lane, v_cnt);

        assert_eq!(k.m.known_u32_max(bt, 8), 1);
        assert_eq!(k.m.known_u32_max(v_i8_k, 8), 255);
        assert_eq!(k.m.known_u32_max(v_zext_i1, 8), 1);
        assert_eq!(k.m.known_u32_max(v_zext_i8, 8), 255);
        assert_eq!(k.m.known_u32_max(v_flat, 8), 1023);
        assert_eq!(k.m.known_u32_max(v_tid, 8), 1023);
        assert_eq!(k.m.known_u32_max(v_lane, 8), 127);
        assert_eq!(k.m.known_u32_max(v_cnt, 8), 32);
        assert_eq!(k.m.known_u32_max(v_fblo, 8), u32::MAX);
        assert_eq!(k.m.known_u32_max(v_umax, 8), 127);
        assert_eq!(k.m.known_u32_max(v_umin, 8), 4);
        // Critical soundness check: max(a)=4, max(b)=4 -> a|b can be 3|4 = 7, NOT 4!
        assert_eq!(k.m.known_u32_max(v_or44, 8), 7);
        assert_eq!(k.m.known_u32_max(v_lshr_dyn, 8), 127);
        assert_eq!(k.m.known_u32_max(v_mul_ok, 8), 1023 * 4);
        assert_eq!(k.m.known_u32_max(v_mul_ovf, 8), u32::MAX);
        assert_eq!(k.m.known_u32_max(v_urem, 8), 4);
        assert_eq!(k.m.known_u32_max(v_udiv, 8), 1023 / 2);
        assert_eq!(k.m.known_u32_max(v_add_ok, 8), 159);
        assert_eq!(k.m.known_u32_max(v_flat, 0), u32::MAX);

        // S5: f32 nonzero-finite & max_abs_f32 / is_provably_finite_f32 checks.
        let unary_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        k.m.ptr(unary_f32_ty);
        let unary_f32 = k.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
        let bin_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        k.m.ptr(bin_f32_ty);
        let bin_f32 = k.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
        let ter_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        k.m.ptr(ter_f32_ty);
        let ter_f32 = k.m.function("dx.op.tertiary.f32", ter_f32_ty, Some(Attr::ReadNone), false);

        let f0 = k.m.f32(0.0f32.to_bits());
        let f1 = k.m.f32(1.0f32.to_bits());
        let f1_5 = k.m.f32(1.5f32.to_bits());
        let fn2 = k.m.f32((-2.0f32).to_bits());
        let f_sub = k.m.f32(1);
        let f_huge = k.m.f32(1.0e20f32.to_bits());
        let f_unk = k.m.cast(k.b, Cast::Bitcast, y, f32t);
        let op6 = k.m.i32(6);
        let op7 = k.m.i32(7);
        let op13 = k.m.i32(13);
        let op35 = k.m.i32(35);
        let op36 = k.m.i32(36);
        let op46 = k.m.i32(46);

        let nz_sel_ok = k.m.select(k.b, cond, f1_5, fn2);
        let nz_sel_bad = k.m.select(k.b, cond, f1_5, f0);
        let nz_neg = k.m.bin(k.b, Bin::Sub, f0, f1_5);
        let nz_fabs = k.m.call(k.b, unary_f32, vec![op6, fn2]);
        let nz_fabs_zero = k.m.call(k.b, unary_f32, vec![op6, f0]);

        assert!(k.m.is_provably_nonzero_finite_f32(f1_5));
        assert!(!k.m.is_provably_nonzero_finite_f32(f0));
        assert!(!k.m.is_provably_nonzero_finite_f32(f_sub));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_sel_ok));
        assert!(!k.m.is_provably_nonzero_finite_f32(nz_sel_bad));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_neg));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_fabs));
        assert!(!k.m.is_provably_nonzero_finite_f32(nz_fabs_zero));

        let f_ui = k.m.cast(k.b, Cast::UiToFp, x, f32t);
        let f_sat = k.m.call(k.b, unary_f32, vec![op7, f_unk]);
        let f_sin_ok = k.m.call(k.b, unary_f32, vec![op13, f_sat]);
        let f_sin_bad = k.m.call(k.b, unary_f32, vec![op13, f_unk]);
        let f_add = k.m.bin(k.b, Bin::Add, f_sat, f1_5);
        let f_mul_ok = k.m.bin(k.b, Bin::Mul, f_sat, fn2);
        let f_mul_ovf = k.m.bin(k.b, Bin::Mul, f_huge, f_huge);
        let f_mad_ok = k.m.call(k.b, ter_f32, vec![op46, f_sat, fn2, f1_5]);
        let f_clamp = {
            let lo = k.m.call(k.b, bin_f32, vec![op35, f_unk, f0]);
            k.m.call(k.b, bin_f32, vec![op36, lo, f1])
        };

        // Acyclic diamond PHI vs cyclic loop PHI.
        let b_l = k.m.new_block();
        let b_r = k.m.new_block();
        let b_j = k.m.new_block();
        let b_loop = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, b_l, b_r));
        k.m.terminate(b_l, Term::Br(b_j));
        k.m.terminate(b_r, Term::Br(b_j));
        let phi_acyc = k.m.phi(b_j, f32t);
        k.m.set_phi(phi_acyc, vec![(f_sat, b_l), (f1_5, b_r)]);
        k.m.terminate(b_j, Term::Br(b_loop));
        let phi_cyc = k.m.phi(b_loop, f32t);
        let cyc_next = k.m.bin(b_loop, Bin::Add, phi_cyc, f1);
        k.m.set_phi(phi_cyc, vec![(f0, b_j), (cyc_next, b_loop)]);
        k.m.terminate(b_loop, Term::Ret);

        let _ = (i1t, i8t);
        assert!(k.m.is_provably_finite_f32(f_ui, 6));
        assert!(k.m.is_provably_finite_f32(f_sat, 6));
        assert!(k.m.is_provably_finite_f32(f_sin_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_sin_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_add, 6));
        assert!(k.m.is_provably_finite_f32(f_mul_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_mul_ovf, 6), "1e20 * 1e20 exceeds finite bound");
        assert!(k.m.is_provably_finite_f32(f_mad_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_clamp, 6));
        assert!(k.m.is_provably_finite_f32(phi_acyc, 6), "acyclic finite PHI must be finite");
        assert!(!k.m.is_provably_finite_f32(phi_cyc, 6), "cyclic loop PHI must be rejected");
    }

    #[test]
    fn p3c2_wider_mask_narrowing_cse_and_post_clamp_s3c_coalescing() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind =
            m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        m.ptr(f_heap_ty);
        let f_heap =
            m.function("dx.op.createHandleFromHeap", f_heap_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty =
            m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store =
            m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let b = m.new_block();
        let slot_tbl = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c8 = m.i32(8);
        let c11 = m.i32(11);
        let c12 = m.i32(12);
        let c16 = m.i32(16);
        let c255 = m.i32(255);
        let guard = m.i32(0x7fff_ffc0);
        let bind_tbl = m.aggregate(bind_ty, &[slot_tbl, slot_tbl, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let props_srv = m.aggregate(props_ty, &[c11, c0]);
        let raw_uav = m.i32(11 | 0x1000);
        let props_uav = m.aggregate(props_ty, &[raw_uav, c0]);
        let b_false = m.bool(false);
        let op_bind = m.i32(217);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_umin = m.i32(40);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let mask3 = m.i8(3);
        let mask15 = m.i8(15);

        let h_tbl_raw = m.call(b, f_bind, vec![op_bind, bind_tbl, slot_tbl, b_false]);
        let h_tbl = m.call(b, f_ann, vec![op_ann, h_tbl_raw, props_srv]);
        let h_uav_raw = m.call(b, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b, f_ann, vec![op_ann, h_uav_raw, props_uav]);

        // 1. Wider-mask narrowing CSE: mask=15 followed by mask=1 and mask=3 (no status extract).
        let r_wide = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask15, c4]);
        let v_w0 = m.extract(b, r_wide, 0);
        let r_n1 = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask1, c4]);
        let v_n1 = m.extract(b, r_n1, 0);
        let r_n3 = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask3, c4]);
        let v_n3 = m.extract(b, r_n3, 1);
        // Negative: mask=1 WITH status extract (lane 4) must NOT narrow to mask=15!
        let r_status = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask1, c4]);
        let v_st0 = m.extract(b, r_status, 0);
        let v_st4 = m.extract(b, r_status, 4);

        // 2. Post-clamp S3c coalescing on SLOT_TABLES (16B-aligned base -> mask=15, align=16).
        let dyn_idx = m.bin(b, Bin::And, v_w0, c255);
        let base16 = m.bin(b, Bin::Shl, dyn_idx, c4);
        let off_4 = m.bin(b, Bin::Add, base16, c4);
        let off_8 = m.bin(b, Bin::Or, base16, c8);
        let off_12 = m.bin(b, Bin::Add, base16, c12);
        let c_l0 = m.call(b, f_load, vec![op_load, h_tbl, base16, undef, mask1, c4]);
        let c_l1 = m.call(b, f_load, vec![op_load, h_tbl, off_4, undef, mask1, c4]);
        let c_l2 = m.call(b, f_load, vec![op_load, h_tbl, off_8, undef, mask1, c4]);
        let c_l3 = m.call(b, f_load, vec![op_load, h_tbl, off_12, undef, mask1, c4]);
        let cv0 = m.extract(b, c_l0, 0);
        let cv1 = m.extract(b, c_l1, 0);
        let cv2 = m.extract(b, c_l2, 0);
        let cv3 = m.extract(b, c_l3, 0);

        // 3a. POSITIVE: Post-clamp S3c coalescing on direct `heap_view_slot()` handle (2 dwords -> mask=3, align=16).
        let heap_slot = m.i32(heap_view_slot());
        let h_heap_raw = m.call(b, f_heap, vec![op_heap, heap_slot, b_false, b_false]);
        let h_heap = m.call(b, f_ann, vec![op_ann, h_heap_raw, props_srv]);
        let hd0 = m.call(b, f_load, vec![op_load, h_heap, base16, undef, mask1, c4]);
        let hd1 = m.call(b, f_load, vec![op_load, h_heap, off_4, undef, mask1, c4]);
        let hdv0 = m.extract(b, hd0, 0);
        let hdv1 = m.extract(b, hd1, 0);

        // 3b. NEGATIVE: `Op::Select(in_heap, heap_slot, dyn_idx)` MUST NOT coalesce
        //     (when `in_heap == false`, `dyn_idx` is an arbitrary title raw SRV whose
        //     byte length is not guaranteed 16B-aligned).
        let in_heap = m.cmp(b, pred::SLT, v_w0, c0);
        let slot_sel = m.select(b, in_heap, heap_slot, dyn_idx);
        let at_sel = m.select(b, in_heap, base16, c0);
        let h_const_raw = m.call(b, f_heap, vec![op_heap, slot_sel, b_false, b_false]);
        let h_const = m.call(b, f_ann, vec![op_ann, h_const_raw, props_srv]);
        let at_p4 = m.bin(b, Bin::Add, at_sel, c4);
        let tc0 = m.call(b, f_load, vec![op_load, h_const, at_sel, undef, mask1, c4]);
        let tc1 = m.call(b, f_load, vec![op_load, h_const, at_p4, undef, mask1, c4]);
        let tcv0 = m.extract(b, tc0, 0);
        let tcv1 = m.extract(b, tc1, 0);

        // 4. NEGATIVE: separately clamped UMin(x, 0x7fff_ffc0) and UMin(x + 4, 0x7fff_ffc0) MUST NOT coalesce!
        let x_plus4 = m.bin(b, Bin::Add, v_st0, c4);
        let cl0 = m.call(b, f_bin, vec![op_umin, v_st0, guard]);
        let cl1 = m.call(b, f_bin, vec![op_umin, x_plus4, guard]);
        let u_l0 = m.call(b, f_load, vec![op_load, h_tbl, cl0, undef, mask1, c4]);
        let u_l1 = m.call(b, f_load, vec![op_load, h_tbl, cl1, undef, mask1, c4]);
        let uv0 = m.extract(b, u_l0, 0);
        let uv1 = m.extract(b, u_l1, 0);

        // 5. NEGATIVE: reverse order in BB (off+4 before off+0) MUST NOT coalesce (dominance safety).
        let c32 = m.i32(32);
        let c36 = m.i32(36);
        let rev1 = m.call(b, f_load, vec![op_load, h_tbl, c36, undef, mask1, c4]);
        let rev0 = m.call(b, f_load, vec![op_load, h_tbl, c32, undef, mask1, c4]);
        let rv1 = m.extract(b, rev1, 0);
        let rv0 = m.extract(b, rev0, 0);

        // 6. NEGATIVE: adjacent SLOT_TABLES loads separated by > 24 body instructions MUST NOT coalesce!
        let c64 = m.i32(64);
        let c68 = m.i32(68);
        let far0 = m.call(b, f_load, vec![op_load, h_tbl, c64, undef, mask1, c4]);
        let fv0 = m.extract(b, far0, 0);
        let mut pad = fv0;
        for step in 0..26u32 {
            let (op, rhs) = if step.is_multiple_of(2) {
                (Bin::Add, v_w0)
            } else {
                (Bin::Xor, v_st0)
            };
            pad = m.bin(b, op, pad, rhs);
        }
        let far1 = m.call(b, f_load, vec![op_load, h_tbl, c68, undef, mask1, c4]);
        let fv1 = m.extract(b, far1, 0);

        // 7. NEGATIVE: UAV narrowing works before store, NOT across store.
        let uav_w = m.call(b, f_load, vec![op_load, h_uav, c0, undef, mask15, c4]);
        let uav_n_before = m.call(b, f_load, vec![op_load, h_uav, c0, undef, mask1, c4]);
        let uav_v0 = m.extract(b, uav_w, 0);
        let uav_v1 = m.extract(b, uav_n_before, 0);
        let mut acc = v_w0;
        for v in [
            v_n1, v_n3, v_st0, v_st4, cv0, cv1, cv2, cv3, hdv0, hdv1, tcv0, tcv1, uv0, uv1, rv0,
            rv1, pad, fv1, uav_v0, uav_v1,
        ] {
            acc = m.bin(b, Bin::Add, acc, v);
        }
        m.call(b, f_store, vec![op_store, h_uav, c16, undef, acc, acc, acc, acc, mask15, c4]);
        let uav_n_after = m.call(b, f_load, vec![op_load, h_uav, c0, undef, mask1, c4]);
        let uav_v2 = m.extract(b, uav_n_after, 0);
        m.call(
            b,
            f_store,
            vec![op_store, h_uav, c0, undef, uav_v2, uav_v2, uav_v2, uav_v2, mask15, c4],
        );
        m.terminate(b, Term::Ret);

        m.optimise(DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | CFG);

        let raw_loads: Vec<(V, V, u8, u32)> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                    Some((
                        args[1],
                        args[2],
                        m.int_k(args[4]).unwrap().1 as u8,
                        m.int_k(args[5]).unwrap().1 as u32,
                    ))
                }
                _ => None,
            })
            .collect();

        // Expected surviving rawBufferLoad.i32 calls (14 total):
        //  1) h_tbl @ c0 mask=15 (r_wide; r_n1 & r_n3 narrowed into it!)
        //  2) h_tbl @ c0 mask=1  (r_status; kept because lane 4 status is extracted!)
        //  3) h_tbl @ base16 mask=15 align=16 (4 scalar loads coalesced into 1!)
        //  4) h_heap @ base16 mask=3 align=16 (2 direct heap_view_slot scalar loads coalesced!)
        //  5-6) h_const @ at_sel mask=1 AND h_const @ at_p4 mask=1 (Select handle NOT coalesced!)
        //  7-8) h_tbl @ cl0 mask=1 AND h_tbl @ cl1 mask=1 (separately clamped UMin NOT coalesced!)
        //  9-10) h_tbl @ c36 mask=1 AND h_tbl @ c32 mask=1 (reverse order NOT coalesced!)
        // 11-12) h_tbl @ c64 mask=1 AND h_tbl @ c68 mask=1 (distance > 24 NOT coalesced!)
        // 13) h_uav @ c0 mask=15 (uav_n_before narrowed into it!)
        // 14) h_uav @ c0 mask=1  (after store, NOT narrowed across store!)
        assert_eq!(
            raw_loads.len(),
            14,
            "unexpected rawBufferLoad.i32 count: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_tbl && off == base16 && mk == 15 && al == 16),
            "4 adjacent SLOT_TABLES scalar loads must coalesce to mask=15, align=16: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_heap && off == base16 && mk == 3 && al == 16),
            "2 adjacent direct heap_view_slot scalar loads must coalesce to mask=3, align=16: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, _, mk, _)| h == h_const && mk == 1).count(),
            2,
            "Select-wrapped heap handle must NOT coalesce: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, off, _, _)| h == h_tbl && (off == cl0 || off == cl1)).count(),
            2,
            "separately clamped UMin offsets must NOT coalesce: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, off, mk, _)| h == h_tbl && (off == c64 || off == c68) && mk == 1).count(),
            2,
            "loads separated by > 24 body instructions must NOT coalesce: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, ..)| h == h_uav).count(),
            2,
            "UAV load before store narrows, load after store stays separate: {raw_loads:?}"
        );
        m.write();
        m.optimise(ALL);
        let uav_reads = m.blocks[b].body.iter().filter(|&&id| {
            matches!(&m.insts[id as usize].op, Op::Call(f, args)
                if m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.") && args[1] == h_uav)
        });
        assert_eq!(uav_reads.count(), 2);
        m.write();
    }

    #[test]
    fn p4_3_select_i1_absorption_and_learn_common_conjunct() {
        // 1. learn(Op::Select) common-conjunct & common-disjunct (FACTS | DEAD only, no FOLD).
        let mut k1 = kit();
        let (z0, z1, z2, z3) = (k1.m.i32(0), k1.m.i32(1), k1.m.i32(2), k1.m.i32(3));
        let (bt, bf) = (k1.m.bool(true), k1.m.bool(false));
        let r0 = k1.m.call(k1.b, k1.reads, vec![z0, z0]);
        let r1 = k1.m.call(k1.b, k1.reads, vec![z0, z1]);
        let r2 = k1.m.call(k1.b, k1.reads, vec![z0, z2]);
        let r3 = k1.m.call(k1.b, k1.reads, vec![z0, z3]);
        let a = k1.m.cmp(k1.b, pred::NE, r0, z0);
        let b = k1.m.cmp(k1.b, pred::NE, r1, z0);
        let c = k1.m.cmp(k1.b, pred::NE, r2, z0);
        let d = k1.m.cmp(k1.b, pred::NE, r3, z0);

        // 1a: select(c, a, and(a, b)) -> holds=true learns a=true (not b/c); holds=false learns nothing.
        let ab_and = k1.m.bin(k1.b, Bin::And, a, b);
        let sel_cc1 = k1.m.select(k1.b, c, a, ab_and);
        let b1_t = k1.m.new_block();
        let b1_f = k1.m.new_block();
        k1.m.terminate(k1.b, Term::CondBr(sel_cc1, b1_t, b1_f));

        let t1_a = k1.m.select(b1_t, a, z1, z0);
        let t1_b = k1.m.select(b1_t, b, z1, z0);
        let t1_c = k1.m.select(b1_t, c, z1, z0);
        k1.m.call(b1_t, k1.writes, vec![t1_a, t1_b]);
        k1.m.call(b1_t, k1.writes, vec![t1_c, z0]);
        k1.m.terminate(b1_t, Term::Ret);

        // 1b: inside b1_f (where a is NOT learned), test select(c, and(a, d), and(b, a)).
        let f1_a = k1.m.select(b1_f, a, z1, z0);
        k1.m.call(b1_f, k1.writes, vec![f1_a, z0]);
        let ad_and = k1.m.bin(b1_f, Bin::And, a, d);
        let ba_and = k1.m.bin(b1_f, Bin::And, b, a);
        let sel_cc2 = k1.m.select(b1_f, c, ad_and, ba_and);
        let b2_t = k1.m.new_block();
        let b2_f = k1.m.new_block();
        k1.m.terminate(b1_f, Term::CondBr(sel_cc2, b2_t, b2_f));

        let t2_a = k1.m.select(b2_t, a, z1, z0);
        let t2_d = k1.m.select(b2_t, d, z1, z0);
        k1.m.call(b2_t, k1.writes, vec![t2_a, t2_d]);
        k1.m.terminate(b2_t, Term::Ret);

        // 1c: inside b2_f, test common disjunct select(c, a, or(a, b)) -> holds=false learns a=false.
        let ab_or = k1.m.bin(b2_f, Bin::Or, a, b);
        let sel_cd1 = k1.m.select(b2_f, c, a, ab_or);
        let b3_t = k1.m.new_block();
        let b3_f = k1.m.new_block();
        k1.m.terminate(b2_f, Term::CondBr(sel_cd1, b3_t, b3_f));

        let t3_a = k1.m.select(b3_t, a, z1, z0);
        k1.m.call(b3_t, k1.writes, vec![t3_a, z0]);
        // 1d: inside b3_t (where a is NOT learned), test select(c, or(d, a), or(a, b)).
        let da_or = k1.m.bin(b3_t, Bin::Or, d, a);
        let sel_cd2 = k1.m.select(b3_t, c, da_or, ab_or);
        let b4_t = k1.m.new_block();
        let b4_f = k1.m.new_block();
        k1.m.terminate(b3_t, Term::CondBr(sel_cd2, b4_t, b4_f));

        k1.m.call(b4_t, k1.writes, vec![z1, z0]);
        k1.m.terminate(b4_t, Term::Ret);

        let f4_a = k1.m.select(b4_f, a, z1, z0);
        let f4_d = k1.m.select(b4_f, d, z1, z0);
        k1.m.call(b4_f, k1.writes, vec![f4_a, f4_d]);
        k1.m.terminate(b4_f, Term::Ret);

        let f3_a = k1.m.select(b3_f, a, z1, z0);
        let f3_b = k1.m.select(b3_f, b, z1, z0);
        k1.m.call(b3_f, k1.writes, vec![f3_a, f3_b]);
        k1.m.terminate(b3_f, Term::Ret);

        k1.m.optimise(FACTS | DEAD);
        let sel_cond = |m: &Module, v: V| -> V {
            let V::Inst(id) = v else { unreachable!() };
            match m.insts[id as usize].op {
                Op::Select(cond, ..) => cond,
                _ => panic!("expected select"),
            }
        };
        assert_eq!(sel_cond(&k1.m, t1_a), bt, "select(c, a, a&b)==true must learn a=true");
        assert_eq!(sel_cond(&k1.m, t1_b), b, "select(c, a, a&b)==true must not learn b");
        assert_eq!(sel_cond(&k1.m, t1_c), c, "select(c, a, a&b)==true must not learn c");
        assert_eq!(sel_cond(&k1.m, f1_a), a, "select(c, a, a&b)==false must not learn a");
        assert_eq!(sel_cond(&k1.m, t2_a), bt, "select(c, a&d, b&a)==true must learn a=true");
        assert_eq!(sel_cond(&k1.m, t2_d), d, "select(c, a&d, b&a)==true must not learn d");
        assert_eq!(sel_cond(&k1.m, t3_a), a, "select(c, a, a|b)==true must not learn a");
        assert_eq!(sel_cond(&k1.m, f3_a), bf, "select(c, a, a|b)==false must learn a=false");
        assert_eq!(sel_cond(&k1.m, f3_b), b, "select(c, a, a|b)==false must not learn b");
        assert_eq!(sel_cond(&k1.m, f4_a), bf, "select(c, d|a, a|b)==false must learn a=false");
        assert_eq!(sel_cond(&k1.m, f4_d), d, "select(c, d|a, a|b)==false must not learn d");
        k1.m.write();

        // 2. Zero-alloc simplify() select i1 rules (FOLD | DEAD, zero new inst allocations).
        let mut k2 = kit();
        let i1t = k2.m.int(1);
        let (q0, q1, q2, q3) = (k2.m.i32(0), k2.m.i32(1), k2.m.i32(2), k2.m.i32(3));
        let (qt, qu) = (k2.m.bool(true), k2.m.undef(i1t));
        let v0 = k2.m.call(k2.b, k2.reads, vec![q0, q0]);
        let v1 = k2.m.call(k2.b, k2.reads, vec![q0, q1]);
        let v2 = k2.m.call(k2.b, k2.reads, vec![q0, q2]);
        let v3 = k2.m.call(k2.b, k2.reads, vec![q0, q3]);
        let sc = k2.m.cmp(k2.b, pred::NE, v0, q0);
        let sa = k2.m.cmp(k2.b, pred::NE, v1, q0);
        let sb = k2.m.cmp(k2.b, pred::NE, v2, q0);
        let sx = k2.m.cmp(k2.b, pred::NE, v3, q0);
        let not_sc = k2.m.bin(k2.b, Bin::Xor, sc, qt);

        let and_cx = k2.m.bin(k2.b, Bin::And, sc, sx);
        let or_cx = k2.m.bin(k2.b, Bin::Or, sc, sx);
        let and_a_notc = k2.m.bin(k2.b, Bin::And, sa, not_sc);
        let or_a_c = k2.m.bin(k2.b, Bin::Or, sa, sc);
        let and_a_c = k2.m.bin(k2.b, Bin::And, sa, sc);

        let s_ccf = k2.m.select(k2.b, sc, sc, sb);
        let s_ctc = k2.m.select(k2.b, sc, sa, sc);
        let s_and_f = k2.m.select(k2.b, sc, sa, and_cx);
        let s_or_t = k2.m.select(k2.b, sc, or_cx, sb);
        let s_peel_t = k2.m.select(k2.b, sc, and_cx, sb);
        let s_peel_f = k2.m.select(k2.b, sc, sa, or_cx);
        let s_id_notc = k2.m.select(k2.b, sc, sa, and_a_notc);
        let s_id_orc = k2.m.select(k2.b, sc, sa, or_a_c);
        let s_id_andc = k2.m.select(k2.b, sc, and_a_c, sa);
        let s_undef_f = k2.m.select(k2.b, sc, sc, qu);
        let s_undef_t = k2.m.select(k2.b, sc, qu, and_cx);

        // Keep `and_a_notc` multi-use so `simplify()` (not `factor_select_i1`) collapses `s_id_notc`.
        let p_multi_notc = k2.m.select(k2.b, and_a_notc, q1, q0);
        let p_id_notc = k2.m.select(k2.b, s_id_notc, q1, q0);
        let p_id_orc = k2.m.select(k2.b, s_id_orc, q1, q0);
        let p_id_andc = k2.m.select(k2.b, s_id_andc, q1, q0);
        for v in [
            s_ccf,
            s_ctc,
            s_and_f,
            s_or_t,
            s_peel_t,
            s_peel_f,
            s_undef_f,
            s_undef_t,
        ] {
            let w = k2.m.select(k2.b, v, q1, q0);
            k2.m.call(k2.b, k2.writes, vec![w, q0]);
        }
        k2.m.call(k2.b, k2.writes, vec![p_multi_notc, p_id_notc]);
        k2.m.call(k2.b, k2.writes, vec![p_id_orc, p_id_andc]);
        k2.m.terminate(k2.b, Term::Ret);

        let insts_before = k2.m.insts.len();
        k2.m.optimise(FOLD | DEAD);
        assert_eq!(k2.m.insts.len(), insts_before, "simplify() must allocate zero instructions");

        fn op_of<'a>(m: &'a Module, v: V) -> &'a Op {
            let V::Inst(id) = v else { panic!("expected inst") };
            &m.insts[id as usize].op
        }
        assert!(matches!(op_of(&k2.m, s_ccf), Op::Bin(Bin::Or, x, y) if *x == sc && *y == sb));
        assert!(matches!(op_of(&k2.m, s_ctc), Op::Bin(Bin::And, x, y) if *x == sc && *y == sa));
        assert!(matches!(op_of(&k2.m, s_and_f), Op::Bin(Bin::And, x, y) if *x == sc && *y == sa));
        assert!(matches!(op_of(&k2.m, s_or_t), Op::Bin(Bin::Or, x, y) if *x == sc && *y == sb));
        assert!(matches!(
            op_of(&k2.m, s_peel_t),
            Op::Select(cc, tt, ff) if *cc == sc && *tt == sx && *ff == sb
        ));
        assert!(matches!(
            op_of(&k2.m, s_peel_f),
            Op::Select(cc, tt, ff) if *cc == sc && *tt == sa && *ff == sx
        ));
        assert_eq!(sel_cond(&k2.m, p_id_notc), sa, "select(c, a, a & !c) must collapse to a");
        assert_eq!(sel_cond(&k2.m, p_id_orc), sa, "select(c, a, a | c) must collapse to a");
        assert_eq!(sel_cond(&k2.m, p_id_andc), sa, "select(c, a & c, a) must collapse to a");
        assert!(
            matches!(op_of(&k2.m, s_undef_f), Op::Select(_, _, ff) if *ff == qu),
            "select(c, c, undef) must not rewrite to or"
        );
        assert!(
            matches!(op_of(&k2.m, s_undef_t), Op::Select(_, tt, _) if *tt == qu),
            "select(c, undef, and(c, x)) must not rewrite to and"
        );
        k2.m.write();

        // 3. factor_select_i1() single-use in-place rewrite + multi-use & dominance guards.
        let mut k3 = kit();
        let (p0, p1, p2, p3) = (k3.m.i32(0), k3.m.i32(1), k3.m.i32(2), k3.m.i32(3));
        let m0 = k3.m.call(k3.b, k3.reads, vec![p0, p0]);
        let m1 = k3.m.call(k3.b, k3.reads, vec![p0, p1]);
        let m2 = k3.m.call(k3.b, k3.reads, vec![p0, p2]);
        let m3 = k3.m.call(k3.b, k3.reads, vec![p0, p3]);
        let fa = k3.m.cmp(k3.b, pred::NE, m0, p0);
        let fb = k3.m.cmp(k3.b, pred::NE, m1, p0);
        let fc_early = k3.m.cmp(k3.b, pred::NE, m2, p0);

        // 3a. Single-use `and(a, b)` with dominating `c_early`: rewrites in place to `and(a, or(c, b))`.
        let u_and = k3.m.bin(k3.b, Bin::And, fa, fb);
        let sel_and = k3.m.select(k3.b, fc_early, fa, u_and);

        // 3b. Multi-use `and(a, b)`: MUST NOT rewrite!
        let u_multi = k3.m.bin(k3.b, Bin::And, fa, fb);
        let sel_multi = k3.m.select(k3.b, fc_early, fa, u_multi);

        // 3c. Single-use `and(a, b)` where `c_late` is defined AFTER `u_late`: MUST NOT rewrite!
        let u_late = k3.m.bin(k3.b, Bin::And, fa, fb);
        let fc_late = k3.m.cmp(k3.b, pred::NE, m3, p0);
        let sel_late = k3.m.select(k3.b, fc_late, fa, u_late);

        let w_u_multi = k3.m.select(k3.b, u_multi, p1, p0);
        let w_sel_multi = k3.m.select(k3.b, sel_multi, p1, p0);
        let w_sel_late = k3.m.select(k3.b, sel_late, p1, p0);
        k3.m.call(k3.b, k3.writes, vec![w_u_multi, w_sel_multi]);
        k3.m.call(k3.b, k3.writes, vec![w_sel_late, p0]);

        let bf_t = k3.m.new_block();
        let bf_f = k3.m.new_block();
        let bf2_t = k3.m.new_block();
        let bf2_f = k3.m.new_block();
        k3.m.terminate(k3.b, Term::CondBr(sel_and, bf_t, bf_f));

        let check_a_t = k3.m.select(bf_t, fa, p1, p0);
        k3.m.call(bf_t, k3.writes, vec![check_a_t, p0]);
        k3.m.terminate(bf_t, Term::Ret);

        // 3d. Dual single-use `or(a, b)` with cross-block dominating `c_early`: rewrites to `or(a, and(c, b))`.
        let u_or = k3.m.bin(bf_f, Bin::Or, fa, fb);
        let sel_or = k3.m.select(bf_f, fc_early, u_or, fa);
        k3.m.terminate(bf_f, Term::CondBr(sel_or, bf2_t, bf2_f));

        k3.m.call(bf2_t, k3.writes, vec![p1, p0]);
        k3.m.terminate(bf2_t, Term::Ret);

        let check_a_f = k3.m.select(bf2_f, fa, p1, p2);
        k3.m.call(bf2_f, k3.writes, vec![check_a_f, p0]);
        k3.m.terminate(bf2_f, Term::Ret);

        let k3_insts_before = k3.m.insts.len();
        k3.m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(k3.m.insts.len(), k3_insts_before, "factor_select_i1 must allocate zero instructions");

        assert!(matches!(op_of(&k3.m, u_and), Op::Bin(Bin::Or, x, y) if *x == fc_early && *y == fb));
        assert!(matches!(op_of(&k3.m, sel_and), Op::Bin(Bin::And, x, y) if *x == fa && *y == u_and));
        assert_eq!(stores(&k3.m, bf_t), [[p1, p0]], "factored And unlocks learn(a=true)");

        assert!(matches!(op_of(&k3.m, u_or), Op::Bin(Bin::And, x, y) if *x == fc_early && *y == fb));
        assert!(matches!(op_of(&k3.m, sel_or), Op::Bin(Bin::Or, x, y) if *x == fa && *y == u_or));
        assert_eq!(stores(&k3.m, bf2_f), [[p2, p0]], "factored Or unlocks learn(a=false)");

        assert!(
            matches!(op_of(&k3.m, u_multi), Op::Bin(Bin::And, x, y) if *x == fa && *y == fb),
            "multi-use and(a, b) must NOT be mutated in place"
        );
        assert!(
            matches!(op_of(&k3.m, sel_multi), Op::Select(cc, tt, ff) if *cc == fc_early && *tt == fa && *ff == u_multi),
            "select of multi-use and(a, b) must remain Select"
        );
        assert!(
            matches!(op_of(&k3.m, u_late), Op::Bin(Bin::And, x, y) if *x == fa && *y == fb),
            "u_late must NOT be mutated when c_late does not dominate it"
        );
        assert!(
            matches!(op_of(&k3.m, sel_late), Op::Select(cc, tt, ff) if *cc == fc_late && *tt == fa && *ff == u_late),
            "select with non-dominating c_late must remain Select"
        );
        k3.m.write();
    }

    /// The legacy-multiply selects keep their compares for finite factors of unknown
    /// sign with every `LARP_HOST_FLOAT` bit: `select(b == 0, 0, a * b)` and
    /// `select(a == 0 || b == 0, 0, a * b)` give +0 for `a = -3, b = 0`, the plain
    /// product -0.
    #[test]
    fn legacy_mul_selects_of_signed_finite_factors_stay() {
        struct FloatBitsGuard(Option<u32>);
        impl Drop for FloatBitsGuard {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }
        let _guard = FloatBitsGuard(crate::emit::lower::set_test_host_float_bits(Some(0)));
        for bits in [0, 2, 7] {
            crate::emit::lower::set_test_host_float_bits(Some(bits));
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let (z0, z1) = (k.m.i32(0), k.m.i32(1));
            let a_i = k.m.call(k.b, k.reads, vec![z0, z0]);
            let b_i = k.m.call(k.b, k.reads, vec![z0, z1]);
            // Finite (|x| <= 2^31) and of either sign.
            let a = k.m.cast(k.b, Cast::SiToFp, a_i, f32t);
            let b = k.m.cast(k.b, Cast::SiToFp, b_i, f32t);
            let f0 = k.m.f32(0.0f32.to_bits());
            let m_half = k.m.bin(k.b, Bin::Mul, a, b);
            let b_zero = k.m.cmp(k.b, pred::OEQ, b, f0);
            let half = k.m.select(k.b, b_zero, f0, m_half);
            let m_full = k.m.bin(k.b, Bin::Mul, a, b);
            let a_zero = k.m.cmp(k.b, pred::OEQ, a, f0);
            let b_zero2 = k.m.cmp(k.b, pred::OEQ, b, f0);
            let either = k.m.bin(k.b, Bin::Or, a_zero, b_zero2);
            let full = k.m.select(k.b, either, f0, m_full);
            let out0 = k.m.cast(k.b, Cast::Bitcast, half, i32t);
            let out1 = k.m.cast(k.b, Cast::Bitcast, full, i32t);
            k.m.call(k.b, k.writes, vec![out0, out1]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL);
            let body = &k.m.blocks[k.b].body;
            let count = |f: fn(&Op) -> bool| body.iter().filter(|&&id| f(&k.m.insts[id as usize].op)).count();
            // (the two products and the zero compares of `b` may merge; each select stays)
            assert_eq!(count(|op| matches!(op, Op::Select(..))), 2, "bits={bits}: both selects must stay");
            assert!(count(|op| matches!(op, Op::Cmp(..))) >= 2, "bits={bits}: compares of a and b must stay");
            k.m.write();
        }
    }

    #[test]
    fn p3c3a_rsqrt_fmax_samplecmp_finiteness_and_post_fold_legacy_mul() {
        struct FloatBitsGuard(Option<u32>);
        impl Drop for FloatBitsGuard {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }
        let _guard = FloatBitsGuard(crate::emit::lower::set_test_host_float_bits(Some(0)));

        // 1. Extended known_u32_max (Phi, Ubfe, Shl+LShr) & f32 finiteness/nonzero bounds.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k4, k6, k10, k24, k25, k255) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(4),
            k.m.i32(6),
            k.m.i32(10),
            k.m.i32(24),
            k.m.i32(25),
            k.m.i32(255),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::NE, x, k0);

        let ter_i32_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
        k.m.ptr(ter_i32_ty);
        let ter_i32 = k.m.function("dx.op.tertiary.i32", ter_i32_ty, Some(Attr::ReadNone), false);
        let op51 = k.m.i32(51);
        let op52 = k.m.i32(52);
        let ibfe6 = k.m.call(k.b, ter_i32, vec![op51, k6, k4, x]);
        let ubfe6 = k.m.call(k.b, ter_i32, vec![op52, k6, k4, x]);
        let ubfe0 = k.m.call(k.b, ter_i32, vec![op52, k0, k4, x]);
        let shl24 = k.m.bin(k.b, Bin::Shl, x, k24);
        let shl_lshr = k.m.bin(k.b, Bin::LShr, shl24, k24);
        assert_eq!(k.m.known_u32_max(ibfe6, 12), u32::MAX);
        assert_eq!(k.m.known_u32_max(ubfe6, 12), 63);
        assert_eq!(k.m.known_u32_max(ubfe0, 12), 0);
        assert_eq!(k.m.known_u32_max(shl_lshr, 12), 255);

        // Acyclic vs cyclic integer PHI in known_u32_max.
        let b_a = k.m.new_block();
        let b_b = k.m.new_block();
        let b_j = k.m.new_block();
        let b_lp = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, b_a, b_b));
        k.m.terminate(b_a, Term::Br(b_j));
        k.m.terminate(b_b, Term::Br(b_j));
        let iphi_acyc = k.m.phi(b_j, i32t);
        k.m.set_phi(iphi_acyc, vec![(k10, b_a), (k25, b_b)]);
        k.m.terminate(b_j, Term::Br(b_lp));
        let iphi_cyc = k.m.phi(b_lp, i32t);
        let iphi_next = k.m.bin(b_lp, Bin::Add, iphi_cyc, k1);
        k.m.set_phi(iphi_cyc, vec![(k0, b_j), (iphi_next, b_lp)]);
        k.m.terminate(b_lp, Term::Ret);
        assert_eq!(k.m.known_u32_max(iphi_acyc, 12), 25);
        assert_eq!(k.m.known_u32_max(iphi_cyc, 12), u32::MAX);

        // Float bounds: Rsqrt, FDiv, Sqrt, Exp, Log, Dot3, SampleCmp, UiToFp tightening.
        let unary_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        k.m.ptr(unary_f32_ty);
        let unary_f32 = k.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
        let bin_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        k.m.ptr(bin_f32_ty);
        let bin_f32 = k.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
        let dot3_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t, f32t, f32t, f32t]);
        k.m.ptr(dot3_ty);
        let dot3_fn = k.m.function("dx.op.dot3.f32", dot3_ty, Some(Attr::ReadNone), false);
        let res_ret_f32 = k.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let scmp_ty = k.m.func_ty(res_ret_f32, vec![i32t, f32t]);
        k.m.ptr(scmp_ty);
        let scmp_fn =
            k.m.function("dx.op.sampleCmpLevelZero.f32", scmp_ty, Some(Attr::ReadOnly), false);

        let f0 = k.m.f32(0.0f32.to_bits());
        let feps = k.m.f32(1e-6f32.to_bits());
        let f1 = k.m.f32(1.0f32.to_bits());
        let f10 = k.m.f32(10.0f32.to_bits());
        let f_unk = k.m.cast(k.b, Cast::Bitcast, x, f32t);
        let f_unk2 = k.m.cast(k.b, Cast::Bitcast, y, f32t);
        let (op7, op21, op23, op24, op25, op35, op36, op55, op65) = (
            k.m.i32(7),
            k.m.i32(21),
            k.m.i32(23),
            k.m.i32(24),
            k.m.i32(25),
            k.m.i32(35),
            k.m.i32(36),
            k.m.i32(55),
            k.m.i32(65),
        );

        let f_sat = k.m.call(k.b, unary_f32, vec![op7, f_unk]);
        let f_fmax_eps = k.m.call(k.b, bin_f32, vec![op35, f_unk, feps]);
        let f_fmax_zero = k.m.call(k.b, bin_f32, vec![op35, f_unk, f0]);
        let f_clamp_pos = k.m.call(k.b, bin_f32, vec![op36, f_fmax_eps, f1]);
        let f_rsqrt_ok = k.m.call(k.b, unary_f32, vec![op25, f_fmax_eps]);
        let f_rsqrt_bad = k.m.call(k.b, unary_f32, vec![op25, f_fmax_zero]);
        let f_div_ok = k.m.bin(k.b, Bin::SDiv, f_sat, f_fmax_eps);
        let f_sqrt_ok = k.m.call(k.b, unary_f32, vec![op24, f_clamp_pos]);
        let f_sqrt_bad = k.m.call(k.b, unary_f32, vec![op24, f_unk]);
        let f_fmin10 = k.m.call(k.b, bin_f32, vec![op36, f_unk, f10]);
        let f_exp_ok = k.m.call(k.b, unary_f32, vec![op21, f_fmin10]);
        let f_exp_bad = k.m.call(k.b, unary_f32, vec![op21, f_unk]);
        let f_log_ok = k.m.call(k.b, unary_f32, vec![op23, f_clamp_pos]);
        let f_dot3 = k.m.call(k.b, dot3_fn, vec![op55, f_sat, f_sat, f_sat, f1, f1, f1]);
        let scmp_ret = k.m.call(k.b, scmp_fn, vec![op65, f_unk]);
        let f_scmp = k.m.extract(k.b, scmp_ret, 0);
        let f_one_plus_sat = k.m.bin(k.b, Bin::Add, f1, f_sat);
        let u8_v = k.m.bin(k.b, Bin::And, x, k255);
        let f_ui_tight = k.m.cast(k.b, Cast::UiToFp, u8_v, f32t);

        assert!(k.m.is_provably_finite_f32(f_rsqrt_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_rsqrt_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_div_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_sqrt_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_sqrt_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_exp_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_exp_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_log_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_dot3, 6));
        assert!(k.m.is_provably_finite_f32(f_scmp, 6));
        assert_eq!(k.m.max_abs_f32(f_ui_tight, 4, &mut Vec::new()), Some(255.0));
        assert!(k.m.is_provably_nonzero_finite_f32(f_clamp_pos));
        assert!(k.m.is_provably_nonzero_finite_f32(f_one_plus_sat));
        assert!(
            !k.m.is_provably_nonzero_finite_f32(f_fmax_eps),
            "unbounded FMax(x, eps) can be +Inf and must not be nonzero-finite"
        );

        // 2. Post-fold legacy_mul cleanup in opt.rs simplify():
        let build_legacy_mul_case = |bits: u32| -> (Module, usize, usize) {
            crate::emit::lower::set_test_host_float_bits(Some(bits));
            let mut k2 = kit();
            let (i32t, f32t) = (k2.m.int(32), k2.m.float());
            let (z0, z1) = (k2.m.i32(0), k2.m.i32(1));
            let a_i = k2.m.call(k2.b, k2.reads, vec![z0, z0]);
            let b_i = k2.m.call(k2.b, k2.reads, vec![z0, z1]);
            let fa = k2.m.cast(k2.b, Cast::Bitcast, a_i, f32t);
            let fb = k2.m.cast(k2.b, Cast::Bitcast, b_i, f32t);

            let unary_f32_ty = k2.m.func_ty(f32t, vec![i32t, f32t]);
            k2.m.ptr(unary_f32_ty);
            let unary_f32 =
                k2.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
            let bin_f32_ty = k2.m.func_ty(f32t, vec![i32t, f32t, f32t]);
            k2.m.ptr(bin_f32_ty);
            let bin_f32 =
                k2.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
            let res_ret_f32 =
                k2.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let scmp_ty = k2.m.func_ty(res_ret_f32, vec![i32t, f32t]);
            k2.m.ptr(scmp_ty);
            let scmp_fn = k2.m.function(
                "dx.op.sampleCmpLevelZero.f32",
                scmp_ty,
                Some(Attr::ReadOnly),
                false,
            );

            let f0 = k2.m.f32(0.0f32.to_bits());
            let feps = k2.m.f32(1e-6f32.to_bits());
            let f1 = k2.m.f32(1.0f32.to_bits());
            let (op25, op35, op36, op65) =
                (k2.m.i32(25), k2.m.i32(35), k2.m.i32(36), k2.m.i32(65));

            // Half-finite legacy_mul with provably nonzero-finite factor `clamp(fa, 1e-6, 1.0)`:
            let cl_lo = k2.m.call(k2.b, bin_f32, vec![op35, fa, feps]);
            let cl = k2.m.call(k2.b, bin_f32, vec![op36, cl_lo, f1]);
            let m_half = k2.m.bin(k2.b, Bin::Mul, cl, fb);
            let c_half = k2.m.cmp(k2.b, pred::OEQ, cl, f0);
            let sel_half = k2.m.select(k2.b, c_half, f0, m_half);

            // Full legacy_mul with `rsqrt(FMax(fa, 1e-6))` * `sampleCmp`: both finite!
            let rsq = k2.m.call(k2.b, unary_f32, vec![op25, cl_lo]);
            let scmp_r = k2.m.call(k2.b, scmp_fn, vec![op65, fb]);
            let scmp = k2.m.extract(k2.b, scmp_r, 0);
            let m_full = k2.m.bin(k2.b, Bin::Mul, rsq, scmp);
            let c_a = k2.m.cmp(k2.b, pred::OEQ, rsq, f0);
            let c_b = k2.m.cmp(k2.b, pred::OEQ, scmp, f0);
            let c_or = k2.m.bin(k2.b, Bin::Or, c_a, c_b);
            let sel_full = k2.m.select(k2.b, c_or, f0, m_full);

            let out0 = k2.m.cast(k2.b, Cast::Bitcast, sel_half, i32t);
            let out1 = k2.m.cast(k2.b, Cast::Bitcast, sel_full, i32t);
            k2.m.call(k2.b, k2.writes, vec![out0, out1]);
            k2.m.terminate(k2.b, Term::Ret);
            k2.m.optimise(ALL);
            let selects = k2.m.blocks[k2.b]
                .body
                .iter()
                .filter(|&&id| matches!(k2.m.insts[id as usize].op, Op::Select(..)))
                .count();
            let cmps = k2.m.blocks[k2.b]
                .body
                .iter()
                .filter(|&&id| matches!(k2.m.insts[id as usize].op, Op::Cmp(..)))
                .count();
            k2.m.write();
            (k2.m, selects, cmps)
        };

        // At bits=0: half-finite nonzero-finite folds unconditionally (0 selects for it),
        // while finite*finite (rsqrt * sampleCmp) keeps its 1 select + 2 cmps.
        let (_, sel0, cmp0) = build_legacy_mul_case(0);
        assert_eq!(sel0, 1, "at bits=0, nonzero-finite half-finite folds, finite*finite stays guarded");
        assert_eq!(cmp0, 2);

        // At bits=2 the same: finite factors of unknown sign keep both compares, as
        // `-3 * 0` would be -0 where the select gives +0.
        let (_, sel2, cmp2) = build_legacy_mul_case(2);
        assert_eq!(sel2, 1, "at bits=2, finite*finite of unknown sign must stay guarded");
        assert_eq!(cmp2, 2);
        let _ = f_unk2;
    }
}
