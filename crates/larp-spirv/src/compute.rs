//! A console compute program's lane form ([`Structured`]) as one SPIR-V
//! `GLCompute` entry point.
//!
//! **Memory.** Every access to title memory is a pointer: the 64-bit title
//! address the program computes (from a scalar pair, a buffer descriptor's
//! base and offsets, or a VGPR pair) plus the push constant `va_base`, cast
//! to a `PhysicalStorageBuffer` pointer and loaded or stored once. With the
//! title's GPU memory placed at one constant offset from its console
//! addresses (`docs/vulkan-unified-memory-rfc.md`) that is the whole
//! translation: no page directory, no descriptor heap, no host copy. Buffer
//! descriptors (V#) are read as the hardware reads them: base, stride and
//! record count from their dwords, out-of-range loads give 0 and
//! out-of-range stores are dropped.
//!
//! **Lanes.** A console wave of 32 lanes is one host subgroup of 32 (the
//! pipeline asks for `requiredSubgroupSize` 32 and full subgroups), so lane
//! operations (`v_readlane`, `v_readfirstlane`, DPP, `v_permlanex16`,
//! `ds_swizzle`, `ds_bpermute`, ballots) are subgroup operations on the same
//! lanes. Lane masks are per-lane booleans from [`Structured`]; a mask read
//! as data is a ballot.
//!
//! **Control flow.** Blocks run in reverse post-order, each under a per-lane
//! "reached" flag, and each natural loop is one structured `OpLoop` whose
//! lanes leave when nothing sends them back to its header: the console's
//! own EXEC-masked order, so lanes that run an instruction together on the
//! console run it together here. Values that cross blocks, and the reached
//! flags, are SSA values joined by `OpPhi` at each structured merge and loop
//! header that changes them: no function variables.
//!
//! **Register pressure.** A block's `if` stays open over the blocks it
//! dominates, so what it defines reaches them with no join in between (a scalar
//! value stays one value, not a phi at a divergent merge). Where a join is still
//! made, the lanes that skipped the block carry an undefined value unless
//! something outside the defining block's loop reads it, and a phi's value
//! starts each trip round a loop undefined when only that loop reads it: no
//! loop-carried copies of values every lane makes again before it reads them.
//! Phis nothing but dead phis read are not set at all. [`super::opt`] then
//! folds single-valued phis and removes what nothing reads.

use std::collections::{HashMap, HashSet};

use super::builder::{self as sb, Body, Builder, Id, builtin, cap, decoration, op, storage};
use crate::Stats;
use larp_shader::ir::{Program, Reg, Value};
use larp_shader::native::{HwStage, NativeProgram, StageIo};
use larp_shader::structure::{Atom, Bool, LaneExit, Structured};

pub type Why = &'static str;

/// Where an id may be used: everywhere, or in one IR block.
const GLOBAL: usize = usize::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    /// A register dword's value as data.
    Data(Value),
    /// The lane's bit of a lane mask a VALU instruction wrote.
    Bit(Value),
    /// An SCC value.
    Scc(Value),
    /// The lane's bit of a lane mask joined at a block entry.
    MaskPhi(Value),
    /// The title address a scalar load read from (low and high dword), by the load's first
    /// loaded value: where a descriptor lies ([`image`]).
    AddrLo(Value),
    AddrHi(Value),
}

/// A value that crosses blocks (by its key) or a block's reached flag: kept as the SSA value
/// current at each point of the structured function, joined at merges and loop headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Var {
    Key(KeyOrd),
    Reach(usize),
}

/// [`Key`] with an order, for the loop headers' phis in a fixed order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct KeyOrd(u8, Value);

impl From<Key> for KeyOrd {
    fn from(k: Key) -> Self {
        match k {
            Key::Data(v) => KeyOrd(0, v),
            Key::Bit(v) => KeyOrd(1, v),
            Key::Scc(v) => KeyOrd(2, v),
            Key::MaskPhi(v) => KeyOrd(3, v),
            Key::AddrLo(v) => KeyOrd(4, v),
            Key::AddrHi(v) => KeyOrd(5, v),
        }
    }
}

impl KeyOrd {
    fn is_bool(self) -> bool {
        matches!(self.0, 1..=3)
    }
}

/// An open `if`: the block before it, its merge block, and where the SSA log stood.
pub(super) struct Scope {
    before: Id,
    merge: Id,
    mark: usize,
    casts: usize,
    cse: usize,
}

impl Key {
    fn is_bool(self) -> bool {
        matches!(self, Key::Bit(_) | Key::Scc(_) | Key::MaskPhi(_))
    }
}

struct Types {
    void: Id,
    bool_: Id,
    u32_: Id,
    u64_: Id,
    f32_: Id,
    f16_: Id,
    v2f16: Id,
    v2f32: Id,
    v2u32: Id,
    v3u32: Id,
    v4u32: Id,
    /// `PhysicalStorageBuffer` pointers to 1 to 4 dwords.
    psb: [Id; 4],
    wg_u32: Id,
    push_u32: Id,
    push_u64: Id,
}

/// The loops of a reducible control-flow graph.
struct Loops {
    /// Blocks in reverse post-order.
    rpo: Vec<usize>,
    /// Per block: the header of the innermost loop holding it (a header is in its own loop).
    inner: Vec<Option<usize>>,
    /// Per loop header: the header of the loop around it.
    parent: HashMap<usize, Option<usize>>,
    /// Per block: the blocks it immediately dominates, in reverse post-order.
    kids: Vec<Vec<usize>>,
    /// Per block: its immediate dominator (`usize::MAX` for the entry and unreached blocks).
    idom: Vec<usize>,
}

impl Loops {
    /// Whether block `b` is in the loop headed by `h` (`None`: the whole function).
    fn within(&self, b: usize, h: Option<usize>) -> bool {
        let Some(h) = h else { return true };
        let mut x = self.inner[b];
        while let Some(l) = x {
            if l == h {
                return true;
            }
            x = self.parent.get(&l).copied().flatten();
        }
        false
    }
}

fn successors(st: &Structured, b: usize) -> Vec<usize> {
    match st.exits[b] {
        LaneExit::Jump(t) => vec![t],
        LaneExit::Branch {
            taken, not_taken, ..
        } => vec![taken, not_taken],
        LaneExit::End | LaneExit::Indirect => vec![],
    }
}

fn loops(st: &Structured, n: usize) -> Result<Loops, Why> {
    // Reverse post-order from block 0.
    let mut order = Vec::new();
    let mut seen = vec![false; n];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(&mut (b, ref mut k)) = stack.last_mut() {
        let succ = successors(st, b);
        if *k < succ.len() {
            let s = succ[*k];
            *k += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            order.push(b);
            stack.pop();
        }
    }
    order.reverse();
    let mut pos = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        pos[b] = i;
    }
    let mut preds = vec![Vec::new(); n];
    for &b in &order {
        for s in successors(st, b) {
            preds[s].push(b);
        }
    }
    // Immediate dominators (Cooper, Harvey, Kennedy).
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().skip(1) {
            let mut new = usize::MAX;
            for &p in &preds[b] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while pos[x] > pos[y] {
                            x = idom[x];
                        }
                        while pos[y] > pos[x] {
                            y = idom[y];
                        }
                    }
                    x
                };
            }
            if new != idom[b] {
                idom[b] = new;
                changed = true;
            }
        }
    }
    let dominates = |h: usize, mut b: usize| loop {
        if b == h {
            return true;
        }
        if b == 0 || idom[b] == usize::MAX {
            return false;
        }
        b = idom[b];
    };
    // Natural loops by header.
    let mut bodies: HashMap<usize, HashSet<usize>> = HashMap::new();
    for &u in &order {
        for h in successors(st, u) {
            if pos[h] > pos[u] {
                continue;
            }
            if !dominates(h, u) {
                return Err("an irreducible loop");
            }
            let body = bodies.entry(h).or_insert_with(|| HashSet::from([h]));
            let mut work = vec![u];
            while let Some(x) = work.pop() {
                if body.insert(x) {
                    work.extend(preds[x].iter().copied());
                }
            }
        }
    }
    let mut inner = vec![None; n];
    let mut headers: Vec<usize> = bodies.keys().copied().collect();
    // Outer loops first (larger bodies), so inner ones overwrite.
    headers.sort_by_key(|h| std::cmp::Reverse(bodies[h].len()));
    for &h in &headers {
        for &b in &bodies[&h] {
            inner[b] = Some(h);
        }
    }
    let mut parent = HashMap::new();
    for &h in &headers {
        let p = headers
            .iter()
            .copied()
            .filter(|&o| o != h && bodies[&o].contains(&h))
            .min_by_key(|o| bodies[o].len());
        parent.insert(h, p);
    }
    let mut kids = vec![Vec::new(); n];
    for &b in order.iter().skip(1) {
        if idom[b] != usize::MAX {
            kids[idom[b]].push(b);
        }
    }
    let mut idom = idom;
    idom[0] = usize::MAX;
    Ok(Loops {
        rpo: order,
        inner,
        parent,
        kids,
        idom,
    })
}

pub(super) struct Emit<'a> {
    /// [`crate::set_scaffold_model`]: the DXIL path's lookups put back (a measurement model).
    model: bool,
    m: Builder,
    t: Types,
    p: &'a Program,
    st: &'a Structured,
    native: &'a NativeProgram,
    glsl: Id,
    lds: Option<(Id, u32)>,
    push: Id,
    in_wg_id: Id,
    in_local_id: Id,
    in_lane: Id,
    user_sgprs: u8,
    // Per attempt.
    body: Body,
    spill: HashSet<Key>,
    wanted: HashSet<Key>,
    vars: HashSet<Key>,
    /// The SSA value of each [`Var`] where the emission stands.
    cur_def: HashMap<Var, Id>,
    /// (var, value before) per change, for the merges of open `if`s and loops.
    ssa_log: Vec<(Var, Id)>,
    /// Per loop header: the vars changed in its loop, from the attempts so far.
    loop_vars: HashMap<usize, Vec<Var>>,
    /// A loop changed a var its header has no phi for: another attempt is needed.
    loop_missing: bool,
    /// Keys an edge sets (phis and what is joined with them): their value from before an
    /// edge that is not taken is the one a lane still reads.
    edge_keys: HashSet<KeyOrd>,
    /// Per var key defined by an instruction: the block that defines it, this attempt.
    def_block: HashMap<KeyOrd, usize>,
    /// Per var key: the blocks it is read in this attempt (`GLOBAL`: outside any block).
    readers: HashMap<KeyOrd, HashSet<usize>>,
    /// Var keys every read of which is in the innermost loop of the defining block (from
    /// the attempt before): a lane that does not run the defining block reads nothing of it
    /// before it runs that block again, so the value a block's merge carries for the lanes
    /// that skip the block is undefined, not the one from before ([`Self::end_if`]).
    local_keys: HashSet<KeyOrd>,
    /// The block whose reached-`if` is being closed.
    closing: Option<usize>,
    /// Blocks emitted this attempt.
    emitted: HashSet<usize>,
    /// Per key an edge sets: the block of its phi.
    phi_block: HashMap<KeyOrd, usize>,
    /// Per key an edge sets: its phi's value.
    phi_of: HashMap<KeyOrd, Value>,
    /// The phi whose argument on an edge is being read, if one is.
    edge_ctx: Option<Value>,
    /// Reading the phis' values at their block's entry (not a use).
    entry_copy: bool,
    /// This attempt: phis read by something other than a phi's argument, and per phi the
    /// phis it is an argument of.
    real_reads: HashSet<Value>,
    feeds: HashMap<Value, HashSet<Value>>,
    /// Phis (from the attempt before) nothing but dead phis read: not set on any edge.
    dead_phis: HashSet<Value>,
    /// (key, loop header) where the key is a phi's of a block of the loop other than its
    /// header, read only inside the loop (from the attempt before): every lane that reads it
    /// came to its block by an edge of the same trip round the loop, so the trip starts with
    /// it undefined rather than carried round ([`Self::emit_loop`]).
    trip_keys: HashSet<(KeyOrd, usize)>,
    ids: HashMap<Key, (Id, usize)>,
    loaded: HashMap<Key, Id>,
    memo: HashMap<Bool, Id>,
    evaluating: HashSet<Value>,
    /// Joined lane masks with an argument that has no data form, and those read as data.
    phi_no_data: HashSet<Value>,
    phi_data_read: HashSet<Value>,
    phi_values: HashSet<Value>,
    /// The buffer-format table, once a typed access needs it.
    format_table: Option<Id>,
    /// The shared typed-buffer decoder and encoder, once needed.
    unpack_fn: Option<Id>,
    pack_fn: Option<Id>,
    /// The words of helper functions, after the entry point's.
    helpers: Vec<u32>,
    /// Bitcasts between u32 and f32 made where the emission stands ([`Self::cast`]), and
    /// the order they were made in, to forget those of a closed `if`.
    casts: HashMap<(Id, bool), Id>,
    cast_log: Vec<(Id, bool)>,
    /// 32-bit constants made: bits, and whether an f32.
    constant_bits: HashMap<Id, (u32, bool)>,
    constant64_bits: HashMap<Id, u64>,
    /// Pure instructions made where the emission stands, by (opcode, type, operands), and
    /// the order they were made in, to forget those of a closed `if` (as `casts`).
    cse: HashMap<(u16, Id, Vec<Id>), Id>,
    cse_log: Vec<(u16, Id, Vec<Id>)>,
    /// `LogicalNot` results: the value each negates.
    not_of: HashMap<Id, Id>,
    /// Module variables beyond the fixed ones, for the entry point's interface.
    interface_extra: Vec<Id>,
    /// Per value a scalar load wrote: the load's first value and the dword's place in it.
    origins: HashMap<Value, (Value, u8)>,
    /// Loads (by first value) whose address an image instruction needs.
    addr_needed: HashSet<Value>,
    /// Scalar loads (by instruction offset) of the constant table after the program's code,
    /// with the dwords they read ([`code_constants`]); empty when the program's code address
    /// is used for anything else.
    code_loads: HashMap<usize, Vec<u32>>,
    /// Joined descriptors (by the phi of their first dword) and each edge's first dword.
    desc_phis: HashMap<Value, Vec<Value>>,
    image_arrays: HashMap<(image::Class, image::Num), (Id, Id)>,
    sampler_arrays: HashMap<u32, (Id, Id)>,
    /// Values scalar moves set to constants.
    constants: HashMap<Value, u32>,
    pub static_samplers: Vec<[u32; 4]>,
    /// Float operations the driver may not contract (decorated NoContraction if they survive).
    no_contract: HashSet<Id>,
    /// Whether a sample takes its level from derivatives.
    derivatives: bool,
    cur: usize,
    entry_label: Id,
    current_label: Id,
    lane: Id,
    va_base: Id,
    pub stats: Stats,
}

impl<'a> Emit<'a> {
    pub fn new(native: &'a NativeProgram, p: &'a Program, st: &'a Structured) -> Result<Self, Why> {
        let StageIo::Cs(cs) = &native.io else {
            return Err("a program that is not compute");
        };
        if native.stage != HwStage::Cs {
            return Err("a program that is not compute");
        }
        if native.wave64 {
            return Err("a wave64 program");
        }
        let mut m = Builder::new();
        for c in [
            cap::SHADER,
            cap::INT64,
            cap::FLOAT16,
            cap::GROUP_NON_UNIFORM,
            cap::GROUP_NON_UNIFORM_VOTE,
            cap::GROUP_NON_UNIFORM_BALLOT,
            cap::GROUP_NON_UNIFORM_SHUFFLE,
            cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES,
        ] {
            m.capability(c);
        }
        let glsl_id = m.glsl();
        // PhysicalStorageBuffer64, GLSL450.
        m.memory_model(5348, 1);
        let void = m.type_void();
        let bool_ = m.type_bool();
        let u32_ = m.type_int(32, false);
        let u64_ = m.type_int(64, false);
        let f32_ = m.type_float(32);
        let f16_ = m.type_float(16);
        let v2f16 = m.type_vector(f16_, 2);
        let v2f32 = m.type_vector(f32_, 2);
        let v2u32 = m.type_vector(u32_, 2);
        let v3u32 = m.type_vector(u32_, 3);
        let v4u32 = m.type_vector(u32_, 4);
        let psb = [u32_, v2u32, v3u32, v4u32]
            .map(|ty| m.type_pointer(storage::PHYSICAL_STORAGE_BUFFER, ty));
        let t = Types {
            void,
            bool_,
            u32_,
            u64_,
            f32_,
            f16_,
            v2f16,
            v2f32,
            v2u32,
            v3u32,
            v4u32,
            psb,
            wg_u32: m.type_pointer(storage::WORKGROUP, u32_),
            push_u32: m.type_pointer(storage::PUSH_CONSTANT, u32_),
            push_u64: m.type_pointer(storage::PUSH_CONSTANT, u64_),
        };
        // Push constants: the title-to-device address offset, then the user SGPRs.
        let user_sgprs = cs.user_sgprs();
        let n = m.constant(u32_, u32::from(user_sgprs.max(1)));
        let user = m.type_array(u32_, n);
        m.decorate(user, decoration::ARRAY_STRIDE, &[4]);
        // va_base, the view heap's and the sampler heap's title addresses, the program's code
        // address (`s_getpc_b64`), the user SGPRs.
        let model = crate::scaffold_model();
        let block = if model {
            let six = m.constant(u32_, 6);
            let bases = m.type_array(u64_, six);
            m.decorate(bases, decoration::ARRAY_STRIDE, &[8]);
            m.type_struct(&[u64_, u64_, u64_, u64_, user, bases])
        } else {
            m.type_struct(&[u64_, u64_, u64_, u64_, user])
        };
        m.decorate(block, decoration::BLOCK, &[]);
        for (k, off) in [0, 8, 16, 24, 32].into_iter().enumerate() {
            m.member_decorate(block, k as u32, decoration::OFFSET, &[off]);
        }
        if model {
            m.member_decorate(block, 5, decoration::OFFSET, &[crate::MODEL_PUSH_OFFSET]);
        }
        m.name(block, "Title");
        let pb = m.type_pointer(storage::PUSH_CONSTANT, block);
        let push = m.global_variable(pb, storage::PUSH_CONSTANT);
        m.name(push, "title");
        let in_v3 = m.type_pointer(storage::INPUT, v3u32);
        let in_u32 = m.type_pointer(storage::INPUT, u32_);
        let in_wg_id = m.global_variable(in_v3, storage::INPUT);
        m.decorate(in_wg_id, decoration::BUILTIN, &[builtin::WORKGROUP_ID]);
        let in_local_id = m.global_variable(in_v3, storage::INPUT);
        m.decorate(
            in_local_id,
            decoration::BUILTIN,
            &[builtin::LOCAL_INVOCATION_ID],
        );
        let in_lane = m.global_variable(in_u32, storage::INPUT);
        m.decorate(
            in_lane,
            decoration::BUILTIN,
            &[builtin::SUBGROUP_LOCAL_INVOCATION_ID],
        );
        let lds = match cs.lds_bytes() {
            0 => None,
            bytes => {
                let dwords = bytes / 4;
                let n = m.constant(u32_, dwords);
                let arr = m.type_array(u32_, n);
                let ptr = m.type_pointer(storage::WORKGROUP, arr);
                let var = m.global_variable(ptr, storage::WORKGROUP);
                m.name(var, "lds");
                Some((var, dwords))
            }
        };
        // Scalar loads and the descriptors image instructions take from them.
        let mut origins = HashMap::new();
        for b in &p.blocks {
            for inst in &b.insts {
                if let larp_shader::gfx10::Fields::Smem {
                    data: Some(larp_shader::gfx10::Operand::Scalar { code, dwords }),
                    ..
                } = inst.fields
                {
                    if !inst.name().starts_with("s_load_dword") {
                        continue;
                    }
                    let Some(first) = inst.write(Reg::S(code)) else {
                        continue;
                    };
                    for k in 0..dwords {
                        if let Some(v) = inst.write(Reg::S(code + k)) {
                            origins.insert(v, (first, k));
                        }
                    }
                }
            }
        }
        // Descriptors joined at a block entry (the same descriptor loaded on each path in):
        // dword k of a phi is dword k of the phi of its first register, where on every edge
        // the arguments are dwords k and 0 of one load (or of such a phi).
        let mut desc_phis: HashMap<Value, Vec<Value>> = HashMap::new();
        loop {
            let mut changed = false;
            for b in &p.blocks {
                for phi in &b.phis {
                    let Reg::S(r) = phi.reg else { continue };
                    if origins.contains_key(&phi.value) {
                        continue;
                    }
                    let Some(&(_, k)) = phi.args.first().and_then(|a| origins.get(a)) else {
                        continue;
                    };
                    let Some(base) = r.checked_sub(k) else {
                        continue;
                    };
                    let Some(head) = b.phis.iter().find(|h| h.reg == Reg::S(base)) else {
                        continue;
                    };
                    let firsts: Option<Vec<Value>> = phi
                        .args
                        .iter()
                        .zip(&head.args)
                        .map(|(a, h)| match (origins.get(a), origins.get(h)) {
                            (Some(&(f, j)), Some(&(g, 0))) if j == k && f == g && f == *h => {
                                Some(f)
                            }
                            _ => None,
                        })
                        .collect();
                    let Some(firsts) = firsts else { continue };
                    origins.insert(phi.value, (head.value, k));
                    if k == 0 {
                        desc_phis.insert(phi.value, firsts);
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut constants = HashMap::new();
        for b in &p.blocks {
            for inst in &b.insts {
                let larp_shader::gfx10::Fields::Sop {
                    dst: Some(larp_shader::gfx10::Operand::Scalar { code, .. }),
                    src,
                    imm,
                } = &inst.fields
                else {
                    continue;
                };
                let x = match (inst.name(), src.first(), imm) {
                    ("s_mov_b32", Some(larp_shader::gfx10::Operand::Literal(x)), _) => *x,
                    ("s_mov_b32", Some(larp_shader::gfx10::Operand::Const(c @ 128..=208)), _) => {
                        if *c <= 192 {
                            u32::from(*c) - 128
                        } else {
                            (192 - i32::from(*c)) as u32
                        }
                    }
                    ("s_movk_i32", _, Some(k)) => *k as i16 as i32 as u32,
                    ("s_brev_b32" | "s_not_b32", Some(o), _) => {
                        let x = match o {
                            larp_shader::gfx10::Operand::Literal(x) => *x,
                            larp_shader::gfx10::Operand::Const(c @ 128..=192) => {
                                u32::from(*c) - 128
                            }
                            larp_shader::gfx10::Operand::Const(c @ 193..=208) => {
                                (192 - i32::from(*c)) as u32
                            }
                            _ => continue,
                        };
                        if inst.name() == "s_brev_b32" {
                            x.reverse_bits()
                        } else {
                            !x
                        }
                    }
                    _ => continue,
                };
                if let Some(v) = inst.write(Reg::S(*code)) {
                    constants.insert(v, x);
                }
            }
        }
        let code_loads = code_constants(p, &native.code, &mut constants);
        let mut addr_needed = HashSet::new();
        for b in &p.blocks {
            for inst in &b.insts {
                if let larp_shader::gfx10::Fields::Image { rsrc, sampler, .. } = &inst.fields {
                    for o in std::iter::once(rsrc).chain(sampler.as_ref()) {
                        if let larp_shader::gfx10::Operand::Scalar { code, .. } = *o
                            && let Some((first, _)) =
                                inst.read(Reg::S(code)).and_then(|v| origins.get(&v))
                        {
                            let mut work = vec![*first];
                            while let Some(f) = work.pop() {
                                if addr_needed.insert(f)
                                    && let Some(args) = desc_phis.get(&f)
                                {
                                    work.extend(args.iter().copied());
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(Emit {
            model,
            m,
            t,
            p,
            st,
            native,
            glsl: glsl_id,
            lds,
            push,
            in_wg_id,
            in_local_id,
            in_lane,
            user_sgprs,
            body: Body::default(),
            spill: HashSet::new(),
            wanted: HashSet::new(),
            vars: HashSet::new(),
            cur_def: HashMap::new(),
            ssa_log: Vec::new(),
            loop_vars: HashMap::new(),
            loop_missing: false,
            edge_keys: HashSet::new(),
            def_block: HashMap::new(),
            readers: HashMap::new(),
            local_keys: HashSet::new(),
            closing: None,
            emitted: HashSet::new(),
            phi_block: HashMap::new(),
            phi_of: HashMap::new(),
            edge_ctx: None,
            entry_copy: false,
            real_reads: HashSet::new(),
            feeds: HashMap::new(),
            dead_phis: HashSet::new(),
            trip_keys: HashSet::new(),
            ids: HashMap::new(),
            loaded: HashMap::new(),
            memo: HashMap::new(),
            evaluating: HashSet::new(),
            phi_no_data: HashSet::new(),
            phi_data_read: HashSet::new(),
            phi_values: p
                .blocks
                .iter()
                .flat_map(|b| b.phis.iter().map(|ph| ph.value))
                .collect(),
            format_table: None,
            unpack_fn: None,
            pack_fn: None,
            helpers: Vec::new(),
            casts: HashMap::new(),
            cast_log: Vec::new(),
            constant_bits: HashMap::new(),
            constant64_bits: HashMap::new(),
            cse: HashMap::new(),
            cse_log: Vec::new(),
            not_of: HashMap::new(),
            interface_extra: Vec::new(),
            origins,
            addr_needed,
            code_loads,
            desc_phis,
            image_arrays: HashMap::new(),
            sampler_arrays: HashMap::new(),
            constants,
            static_samplers: Vec::new(),
            no_contract: HashSet::new(),
            derivatives: false,
            cur: GLOBAL,
            entry_label: 0,
            current_label: 0,
            lane: 0,
            va_base: 0,
            stats: Stats::default(),
        })
    }

    /// The module's words.
    pub fn run(
        mut self,
        options: &crate::Options,
    ) -> Result<(Vec<u32>, Stats, Vec<[u32; 4]>), (usize, Why)> {
        let StageIo::Cs(cs) = &self.native.io else {
            unreachable!()
        };
        let threads = cs.threads;
        let loops = loops(self.st, self.p.blocks.len()).map_err(|w| (0, w))?;
        // Where a joined descriptor lies is joined with it.
        for f in self.desc_phis.keys() {
            if self.addr_needed.contains(f) {
                self.spill.insert(Key::AddrLo(*f));
                self.spill.insert(Key::AddrHi(*f));
            }
        }
        // Every phi lives in a variable.
        for (b, block) in self.p.blocks.iter().enumerate() {
            for phi in &block.phis {
                let k = self.phi_key(phi.reg, phi.value);
                self.spill.insert(k);
                for key in [
                    k,
                    Key::Data(phi.value),
                    Key::AddrLo(phi.value),
                    Key::AddrHi(phi.value),
                ] {
                    self.edge_keys.insert(key.into());
                    self.phi_block.insert(key.into(), b);
                    self.phi_of.insert(key.into(), phi.value);
                }
                // A joined lane mask may also be read as data.
                if let Key::MaskPhi(v) = k {
                    self.spill.insert(Key::Data(v));
                }
            }
        }
        let fn_ty = self.m.type_function(self.t.void, &[]);
        let function = self.m.id();
        let mut attempts = 0;
        let code = loop {
            attempts += 1;
            let no_data_before = self.phi_no_data.len();
            self.phi_data_read.clear();
            self.attempt(&loops)?;
            let new: Vec<Key> = self.wanted.difference(&self.spill).copied().collect();
            let local = self.local_keys(&loops);
            let trip = self.trip_keys(&loops);
            let dead = self.dead_phis();
            let local_same =
                local == self.local_keys && trip == self.trip_keys && dead == self.dead_phis;
            self.dead_phis = dead;
            self.local_keys = local;
            self.trip_keys = trip;
            let settled =
                self.phi_no_data.len() == no_data_before && !self.loop_missing && local_same;
            if new.is_empty() && settled {
                if let Some(v) = self.phi_data_read.intersection(&self.phi_no_data).next() {
                    let _ = v;
                    return Err((0, "a joined lane mask read as data"));
                }
                break std::mem::take(&mut self.body);
            }
            if attempts > 12 {
                return Err((0, "values that cross blocks did not settle"));
            }
            self.spill.extend(new);
        };
        let mut code = code;
        super::opt::phis(&mut code.code);
        super::opt::dead(&mut code.code);
        if !self.no_contract.is_empty() {
            let mut at = 0;
            while at < code.code.len() {
                let w = code.code[at];
                let n = (w >> 16) as usize;
                if n == 0 {
                    break;
                }
                let opcode = (w & 0xFFFF) as u16;
                if matches!(opcode, op::F_ADD | op::F_SUB | op::F_MUL)
                    && self.no_contract.contains(&code.code[at + 2])
                {
                    // NoContraction.
                    self.m.decorate(code.code[at + 2], 42, &[]);
                }
                at += n;
            }
        }
        let mut words = Vec::new();
        let mut put = |opcode: u16, ops: &[u32]| {
            words.push(((ops.len() as u32 + 1) << 16) | u32::from(opcode));
            words.extend_from_slice(ops);
        };
        put(op::FUNCTION, &[self.t.void, function, 0, fn_ty]);
        put(op::LABEL, &[self.entry_label]);
        words.extend_from_slice(&code.code);
        words.push((1 << 16) | u32::from(op::RETURN));
        words.push((1 << 16) | u32::from(op::FUNCTION_END));
        words.extend_from_slice(&self.helpers);
        let mut interface = vec![self.push, self.in_wg_id, self.in_local_id, self.in_lane];
        if let Some((lds, _)) = self.lds {
            interface.push(lds);
        }
        interface.extend(self.interface_extra.iter().copied());
        self.m.entry_point(5, function, "main", &interface);
        // LocalSize.
        self.m.execution_mode(function, 17, &threads);
        if self.derivatives {
            if threads.iter().product::<u32>() % 4 != 0 {
                return Err((0, "derivatives in a group not of whole quads"));
            }
            self.m.extension("SPV_KHR_compute_shader_derivatives");
            self.m.capability(cap::COMPUTE_DERIVATIVE_GROUP_LINEAR);
            // DerivativeGroupLinearKHR.
            self.m.execution_mode(function, 5290, &[]);
        }
        // The console's float mode (`inst::FLOAT_MODE`): (execution mode, capability, width).
        let controls = [
            (options.shader_denorm_flush_to_zero_float32, 4460, 4465, 32),
            (options.shader_denorm_preserve_float16, 4459, 4464, 16),
            (options.shader_rounding_mode_rte_float32, 4462, 4467, 32),
            (options.shader_rounding_mode_rte_float16, 4462, 4467, 16),
        ];
        for (on, mode, capability, width) in controls {
            if on {
                self.m.capability(capability);
                self.m.execution_mode(function, mode, &[width]);
            }
        }
        self.m.name(function, "main");
        self.stats.spirv_function_insts = sb::instructions(
            &[0, 0, 0, 0, 0]
                .iter()
                .copied()
                .chain(words.iter().copied())
                .collect::<Vec<_>>(),
        )
        .map_or(0, |v| v.len());
        self.stats.blocks = self.p.blocks.len();
        self.stats.loops = loops.parent.len();
        self.stats.crossing_values = self.spill.len();
        Ok((self.m.finish(&words), self.stats, self.static_samplers))
    }

    /// The var keys of this attempt read only inside the innermost loop of the block that
    /// defines them (anywhere, for a block outside loops).
    fn local_keys(&self, loops: &Loops) -> HashSet<KeyOrd> {
        let within = |mut x: Option<usize>, h: Option<usize>| {
            let Some(h) = h else { return true };
            while let Some(l) = x {
                if l == h {
                    return true;
                }
                x = loops.parent.get(&l).copied().flatten();
            }
            false
        };
        self.def_block
            .iter()
            .filter(|(k, _)| !self.edge_keys.contains(k))
            .filter(|&(k, &d)| {
                let h = loops.inner[d];
                self.readers.get(k).is_none_or(|rs| {
                    rs.iter()
                        .all(|&r| r != GLOBAL && within(loops.inner[r], h))
                })
            })
            .map(|(&k, _)| k)
            .collect()
    }

    /// The phis of this attempt that nothing reads but as an argument of such phis.
    fn dead_phis(&self) -> HashSet<Value> {
        let mut live: HashSet<Value> = self.real_reads.clone();
        let mut work: Vec<Value> = live.iter().copied().collect();
        // `feeds`: argument -> phis it feeds; walk back from the live phis.
        let mut fed_by: HashMap<Value, Vec<Value>> = HashMap::new();
        for (&a, qs) in &self.feeds {
            for &q in qs {
                fed_by.entry(q).or_default().push(a);
            }
        }
        while let Some(q) = work.pop() {
            for &a in fed_by.get(&q).into_iter().flatten() {
                if live.insert(a) {
                    work.push(a);
                }
            }
        }
        self.phi_of
            .values()
            .copied()
            .filter(|v| !live.contains(v))
            .collect()
    }

    /// The phi keys of this attempt that each loop holding their block (but as its header)
    /// may start a trip with undefined: read only inside that loop.
    fn trip_keys(&self, loops: &Loops) -> HashSet<(KeyOrd, usize)> {
        let within = |mut x: Option<usize>, h: usize| {
            while let Some(l) = x {
                if l == h {
                    return true;
                }
                x = loops.parent.get(&l).copied().flatten();
            }
            false
        };
        let mut out = HashSet::new();
        for (&k, &s) in &self.phi_block {
            let mut h = loops.inner[s];
            while let Some(l) = h {
                if l != s {
                    let inside = self
                        .readers
                        .get(&k)
                        .is_none_or(|rs| rs.iter().all(|&r| r != GLOBAL && within(loops.inner[r], l)));
                    if inside {
                        out.insert((k, l));
                    }
                }
                h = loops.parent.get(&l).copied().flatten();
            }
        }
        out
    }

    fn phi_key(&self, reg: Reg, value: Value) -> Key {
        if reg == Reg::Scc {
            Key::Scc(value)
        } else if self.st.phi_masks.contains_key(&value) {
            Key::MaskPhi(value)
        } else {
            Key::Data(value)
        }
    }

    fn attempt(&mut self, loops: &Loops) -> Result<(), (usize, Why)> {
        self.body = Body::default();
        self.casts.clear();
        self.cast_log.clear();
        self.cse.clear();
        self.cse_log.clear();
        self.not_of.clear();
        self.wanted.clear();
        self.vars.clear();
        self.ids.clear();
        self.loaded.clear();
        self.memo.clear();
        self.stats = Stats::default();
        self.static_samplers.clear();
        self.cur = GLOBAL;
        self.entry_label = self.m.id();
        self.current_label = self.entry_label;
        self.cur_def.clear();
        self.ssa_log.clear();
        self.loop_missing = false;
        self.def_block.clear();
        self.readers.clear();
        self.real_reads.clear();
        self.feeds.clear();
        self.edge_ctx = None;
        self.entry_copy = false;
        self.closing = None;
        self.emitted.clear();
        let spilled: Vec<Key> = self.spill.iter().copied().collect();
        for k in spilled {
            let zero = if k.is_bool() {
                self.c_bool(false)
            } else {
                self.c_u32(0)
            };
            self.vars.insert(k);
            self.cur_def.insert(Var::Key(k.into()), zero);
        }
        let (t, f) = (self.c_bool(true), self.c_bool(false));
        for b in 0..self.p.blocks.len() {
            self.cur_def
                .insert(Var::Reach(b), if b == 0 { t } else { f });
        }
        self.entry().map_err(|w| (0, w))?;
        self.region(loops, None, 0)?;
        if self.emitted.len() != loops.rpo.len() {
            return Err((0, "a block the emission did not reach"));
        }
        Ok(())
    }

    // ---- small helpers -------------------------------------------------

    fn c_u32(&mut self, x: u32) -> Id {
        let id = self.m.constant(self.t.u32_, x);
        self.constant_bits.insert(id, (x, false));
        id
    }
    fn c_u64(&mut self, x: u64) -> Id {
        let id = self.m.constant64(self.t.u64_, x);
        self.constant64_bits.insert(id, x);
        id
    }
    fn c_f32(&mut self, x: f32) -> Id {
        let id = self.m.constant(self.t.f32_, x.to_bits());
        self.constant_bits.insert(id, (x.to_bits(), true));
        id
    }
    /// The bits of a 32-bit constant this emission made, and whether it is an f32.
    fn constant_of(&self, x: Id) -> Option<(u32, bool)> {
        self.constant_bits.get(&x).copied()
    }
    fn c_bool(&mut self, x: bool) -> Id {
        self.m.constant_bool(self.t.bool_, x)
    }

    fn i(&mut self, opcode: u16, ty: Id, args: &[Id]) -> Id {
        if let Some(x) = self.fold(opcode, ty, args) {
            return x;
        }
        let pure = pure(opcode);
        let key = (opcode, ty, args.to_vec());
        if pure && let Some(&id) = self.cse.get(&key) {
            return id;
        }
        let id = self.m.id();
        let mut ops = vec![ty, id];
        ops.extend_from_slice(args);
        self.body.put(opcode, &ops);
        if pure {
            self.cse.insert(key.clone(), id);
            self.cse_log.push(key);
        }
        id
    }
    fn ext(&mut self, ty: Id, inst: u32, args: &[Id]) -> Id {
        let mut k = vec![inst];
        k.extend_from_slice(args);
        let key = (op::EXT_INST, ty, k);
        if let Some(&id) = self.cse.get(&key) {
            return id;
        }
        let id = self.m.id();
        let mut ops = vec![ty, id, self.glsl, inst];
        ops.extend_from_slice(args);
        self.body.put(op::EXT_INST, &ops);
        self.cse.insert(key.clone(), id);
        self.cse_log.push(key);
        id
    }

    /// `opcode` on `args` worked out here where its operands are constants, or where it
    /// gives one of them back (`x + 0`, `x & ~0`, `false || x`, ...).
    fn fold(&mut self, opcode: u16, ty: Id, args: &[Id]) -> Option<Id> {
        let (t, f) = (self.c_bool(true), self.c_bool(false));
        let k = |e: &Self, x: Id| e.constant_bits.get(&x).filter(|c| !c.1).map(|c| c.0);
        let k64 = |e: &Self, x: Id| e.constant64_bits.get(&x).copied();
        match (opcode, args) {
            (op::LOGICAL_NOT, &[a]) => {
                if a == t {
                    return Some(f);
                }
                if a == f {
                    return Some(t);
                }
                return self.not_of.get(&a).copied();
            }
            (op::LOGICAL_AND, &[a, b]) => {
                return match (a, b) {
                    _ if a == f || b == f => Some(f),
                    _ if a == t => Some(b),
                    _ if b == t || a == b => Some(a),
                    _ => None,
                };
            }
            (op::LOGICAL_OR, &[a, b]) => {
                return match (a, b) {
                    _ if a == t || b == t => Some(t),
                    _ if a == f => Some(b),
                    _ if b == f || a == b => Some(a),
                    _ => None,
                };
            }
            (op::SELECT, &[c, a, b]) => {
                return match () {
                    _ if c == t || a == b => Some(a),
                    _ if c == f => Some(b),
                    _ => None,
                };
            }
            _ => {}
        }
        if ty == self.t.u32_ {
            if let &[a, b] = args {
                let (ka, kb) = (k(self, a), k(self, b));
                if let (Some(x), Some(y)) = (ka, kb) {
                    let r = match opcode {
                        op::I_ADD => x.wrapping_add(y),
                        op::I_SUB => x.wrapping_sub(y),
                        op::I_MUL => x.wrapping_mul(y),
                        op::BITWISE_AND => x & y,
                        op::BITWISE_OR => x | y,
                        op::BITWISE_XOR => x ^ y,
                        op::SHIFT_LEFT_LOGICAL if y < 32 => x << y,
                        op::SHIFT_RIGHT_LOGICAL if y < 32 => x >> y,
                        op::SHIFT_RIGHT_ARITHMETIC if y < 32 => ((x as i32) >> y) as u32,
                        _ => return None,
                    };
                    return Some(self.c_u32(r));
                }
                return match (opcode, ka, kb) {
                    (op::I_ADD | op::BITWISE_OR | op::BITWISE_XOR, Some(0), _) => Some(b),
                    (
                        op::I_ADD
                        | op::I_SUB
                        | op::BITWISE_OR
                        | op::BITWISE_XOR
                        | op::SHIFT_LEFT_LOGICAL
                        | op::SHIFT_RIGHT_LOGICAL
                        | op::SHIFT_RIGHT_ARITHMETIC,
                        _,
                        Some(0),
                    ) => Some(a),
                    (op::BITWISE_AND, Some(u32::MAX), _) | (op::I_MUL, Some(1), _) => Some(b),
                    (op::BITWISE_AND, _, Some(u32::MAX)) | (op::I_MUL, _, Some(1)) => Some(a),
                    (op::BITWISE_AND | op::I_MUL, Some(0), _)
                    | (op::BITWISE_AND | op::I_MUL, _, Some(0)) => Some(self.c_u32(0)),
                    _ => None,
                };
            }
            if let (op::NOT, &[a]) = (opcode, args)
                && let Some(x) = k(self, a)
            {
                return Some(self.c_u32(!x));
            }
            return None;
        }
        if ty == self.t.u64_ {
            match (opcode, args) {
                (op::U_CONVERT, &[a]) => return k(self, a).map(|x| self.c_u64(u64::from(x))),
                (_, &[a, b]) => {
                    let (ka, kb) = (k64(self, a), k64(self, b));
                    if let (Some(x), Some(y)) = (ka, kb) {
                        let r = match opcode {
                            op::I_ADD => x.wrapping_add(y),
                            op::BITWISE_AND => x & y,
                            _ => return None,
                        };
                        return Some(self.c_u64(r));
                    }
                    return match (opcode, ka, kb) {
                        (op::I_ADD, Some(0), _) | (op::BITWISE_AND, Some(u64::MAX), _) => Some(b),
                        (op::I_ADD, _, Some(0)) | (op::BITWISE_AND, _, Some(u64::MAX)) => Some(a),
                        _ => None,
                    };
                }
                _ => return None,
            }
        }
        if ty == self.t.bool_
            && let &[a, b] = args
            && let (Some(x), Some(y)) = (k(self, a), k(self, b))
        {
            let r = match opcode {
                op::I_EQUAL => x == y,
                op::I_NOT_EQUAL => x != y,
                op::U_LESS_THAN => x < y,
                op::U_GREATER_THAN => x > y,
                op::U_LESS_THAN_EQUAL => x <= y,
                op::U_GREATER_THAN_EQUAL => x >= y,
                _ => return None,
            };
            return Some(self.c_bool(r));
        }
        None
    }
    fn u(&mut self, opcode: u16, a: Id, b: Id) -> Id {
        self.i(opcode, self.t.u32_, &[a, b])
    }
    fn f(&mut self, opcode: u16, a: Id, b: Id) -> Id {
        self.i(opcode, self.t.f32_, &[a, b])
    }
    fn cmp(&mut self, opcode: u16, a: Id, b: Id) -> Id {
        self.i(opcode, self.t.bool_, &[a, b])
    }
    fn sel(&mut self, ty: Id, c: Id, a: Id, b: Id) -> Id {
        self.i(op::SELECT, ty, &[c, a, b])
    }
    fn not(&mut self, a: Id) -> Id {
        let r = self.i(op::LOGICAL_NOT, self.t.bool_, &[a]);
        if self.not_of.get(&a) != Some(&r) {
            self.not_of.insert(r, a);
        }
        r
    }
    fn and(&mut self, a: Id, b: Id) -> Id {
        self.i(op::LOGICAL_AND, self.t.bool_, &[a, b])
    }
    fn or(&mut self, a: Id, b: Id) -> Id {
        self.i(op::LOGICAL_OR, self.t.bool_, &[a, b])
    }
    fn as_f(&mut self, x: Id) -> Id {
        self.cast(x, true)
    }
    fn as_u(&mut self, x: Id) -> Id {
        self.cast(x, false)
    }
    /// `x` as an f32 (or from one as a u32): one bitcast per value where it dominates, and
    /// none for a value that is itself the other way's bitcast.
    fn cast(&mut self, x: Id, to_float: bool) -> Id {
        if let Some(&y) = self.casts.get(&(x, to_float)) {
            return y;
        }
        if let Some((bits, float)) = self.constant_of(x)
            && float != to_float
        {
            return if to_float {
                self.c_f32(f32::from_bits(bits))
            } else {
                self.c_u32(bits)
            };
        }
        let ty = if to_float { self.t.f32_ } else { self.t.u32_ };
        let y = self.i(op::BITCAST, ty, &[x]);
        self.casts.insert((x, to_float), y);
        self.casts.insert((y, !to_float), x);
        self.cast_log.push((x, to_float));
        self.cast_log.push((y, !to_float));
        y
    }
    fn bit(&mut self, c: Id) -> Id {
        let (one, zero) = (self.c_u32(1), self.c_u32(0));
        self.sel(self.t.u32_, c, one, zero)
    }
    fn nonzero(&mut self, x: Id) -> Id {
        let zero = self.c_u32(0);
        self.cmp(op::I_NOT_EQUAL, x, zero)
    }
    fn label(&mut self, id: Id) {
        self.body.put(op::LABEL, &[id]);
        self.current_label = id;
    }
    fn branch(&mut self, to: Id) {
        self.body.put(op::BRANCH, &[to]);
    }

    /// Opens `if c { ... }`.
    fn begin_if(&mut self, c: Id) -> Scope {
        let (then, merge) = (self.m.id(), self.m.id());
        let before = self.current_label;
        self.body.put(op::SELECTION_MERGE, &[merge, 0]);
        self.body.put(op::BRANCH_CONDITIONAL, &[c, then, merge]);
        self.label(then);
        Scope {
            before,
            merge,
            mark: self.ssa_log.len(),
            casts: self.cast_log.len(),
            cse: self.cse_log.len(),
        }
    }

    /// Closes it; `values` are (type, made inside, otherwise) merged into one each. The vars
    /// changed inside are joined with their values from before.
    fn end_if(&mut self, scope: Scope, values: &[(Id, Id, Id)]) -> Vec<Id> {
        let Scope {
            before,
            merge,
            mark,
            casts,
            cse,
        } = scope;
        for k in self.cast_log.split_off(casts) {
            self.casts.remove(&k);
        }
        for k in self.cse_log.split_off(cse) {
            self.cse.remove(&k);
        }
        let inside = self.current_label;
        self.branch(merge);
        self.label(merge);
        let out = values
            .iter()
            .map(|&(ty, made, otherwise)| self.i(op::PHI, ty, &[made, inside, otherwise, before]))
            .collect();
        let log = self.ssa_log.split_off(mark);
        let mut seen = HashSet::new();
        for (v, old) in log {
            if !seen.insert(v) {
                continue;
            }
            let now = self.cur_def[&v];
            if now == old {
                continue;
            }
            let ty = self.var_ty(v);
            let old = match (v, self.closing) {
                (Var::Key(k), Some(b))
                    if self.def_block.get(&k) == Some(&b) && self.local_keys.contains(&k) =>
                {
                    self.m.undef(ty)
                }
                _ => old,
            };
            let phi = self.i(op::PHI, ty, &[now, inside, old, before]);
            self.cur_def.insert(v, phi);
            self.ssa_log.push((v, old));
        }
        out
    }

    /// A function of its own (pure arithmetic, no control flow), made by `build` from its
    /// parameters, for code too large to repeat at every use.
    fn helper(&mut self, ret: Id, params: &[Id], build: impl FnOnce(&mut Self, &[Id]) -> Id) -> Id {
        let saved = std::mem::take(&mut self.body);
        let saved_label = self.current_label;
        let saved_casts = std::mem::take(&mut self.casts);
        let saved_log = std::mem::take(&mut self.cast_log);
        let saved_cse = std::mem::take(&mut self.cse);
        let saved_cse_log = std::mem::take(&mut self.cse_log);
        let fn_ty = self.m.type_function(ret, params);
        let f = self.m.id();
        self.body.put(op::FUNCTION, &[ret, f, 0, fn_ty]);
        let ps: Vec<Id> = params
            .iter()
            .map(|&t| {
                let id = self.m.id();
                self.body.put(op::FUNCTION_PARAMETER, &[t, id]);
                id
            })
            .collect();
        let entry = self.m.id();
        self.label(entry);
        let r = build(self, &ps);
        self.body.put(op::RETURN_VALUE, &[r]);
        self.body.put(op::FUNCTION_END, &[]);
        let words = std::mem::replace(&mut self.body, saved).code;
        self.current_label = saved_label;
        self.casts = saved_casts;
        self.cast_log = saved_log;
        self.cse = saved_cse;
        self.cse_log = saved_cse_log;
        self.helpers.extend(words);
        f
    }

    fn var_ty(&self, v: Var) -> Id {
        match v {
            Var::Reach(_) => self.t.bool_,
            Var::Key(k) if k.is_bool() => self.t.bool_,
            Var::Key(_) => self.t.u32_,
        }
    }

    fn set_var(&mut self, v: Var, x: Id) {
        let old = self
            .cur_def
            .insert(v, x)
            .expect("a var with a value from the entry");
        self.ssa_log.push((v, old));
    }

    // ---- values ---------------------------------------------------------

    fn define(&mut self, k: Key, id: Id) {
        self.ids.insert(k, (id, self.cur));
        if self.cur != GLOBAL {
            self.def_block.entry(k.into()).or_insert(self.cur);
        }
        if self.vars.contains(&k) {
            self.set_var(Var::Key(k.into()), id);
        }
    }

    fn get(&mut self, k: Key) -> Result<Id, Why> {
        if !self.entry_copy
            && let Some(&p) = self.phi_of.get(&k.into())
        {
            match self.edge_ctx {
                Some(q) => {
                    self.feeds.entry(p).or_default().insert(q);
                }
                None => {
                    self.real_reads.insert(p);
                }
            }
        }
        if let Some(&id) = self.loaded.get(&k) {
            return Ok(id);
        }
        match self.ids.get(&k) {
            Some(&(id, b)) if b == self.cur || b == GLOBAL => return Ok(id),
            _ => {}
        }
        if self.vars.contains(&k) {
            self.readers.entry(k.into()).or_default().insert(self.cur);
            return Ok(self.cur_def[&Var::Key(k.into())]);
        }
        if self.ids.contains_key(&k) {
            self.wanted.insert(k);
            return Ok(if k.is_bool() {
                self.c_bool(false)
            } else {
                self.c_u32(0)
            });
        }
        Err("a value read before it is made")
    }

    /// A register value as data.
    fn data(&mut self, v: Value) -> Result<Id, Why> {
        let k = Key::Data(v);
        if self.phi_values.contains(&v) {
            self.phi_data_read.insert(v);
        }
        if self.ids.contains_key(&k) || self.vars.contains(&k) || self.loaded.contains_key(&k) {
            return self.get(k);
        }
        let Some(&b) = self.st.masks.get(&v) else {
            return self.get(k);
        };
        // A lane mask as data: the ballot of its bit, exact where every lane
        // that may hold a set bit is running.
        let input = self.p.inputs.iter().any(|&(_, x)| x == v);
        if !(self.st.active.contains(&v) || input || b == Bool::TRUE || b == Bool::FALSE) {
            return Err("a lane mask read as data where lanes outside it may be set");
        }
        let c = self.eval(b)?;
        let sg = self.scope_subgroup();
        let ballot = self.i(op::GROUP_NON_UNIFORM_BALLOT, self.t.v4u32, &[sg, c]);
        let x = self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[ballot, 0]);
        self.stats.subgroup_ops += 1;
        self.loaded.insert(k, x);
        Ok(x)
    }

    fn scope_subgroup(&mut self) -> Id {
        self.c_u32(sb::SCOPE_SUBGROUP)
    }

    /// The lane's bit of `x`.
    fn lane_bit(&mut self, x: Id) -> Id {
        let s = self.u(op::SHIFT_RIGHT_LOGICAL, x, self.lane);
        let one = self.c_u32(1);
        let b = self.u(op::BITWISE_AND, s, one);
        self.nonzero(b)
    }

    fn atom(&mut self, a: Atom) -> Result<Id, Why> {
        match a {
            Atom::Lane(v) => self.get(Key::Bit(v)),
            Atom::Uniform(v) => self.get(Key::Scc(v)),
            Atom::Phi(v) => self.get(Key::MaskPhi(v)),
            Atom::Opaque(lo, _) => {
                if !self.evaluating.insert(lo) {
                    return Err("a lane mask defined by itself");
                }
                // The lane's own bit: from the mask's lane condition where the lane form has
                // one (exact for this lane whatever other lanes hold), else from its data.
                let r = match self.st.masks.get(&lo) {
                    Some(&b)
                        if !self.ids.contains_key(&Key::Data(lo))
                            && !self.vars.contains(&Key::Data(lo)) =>
                    {
                        self.eval(b)
                    }
                    _ => self.data(lo).map(|x| self.lane_bit(x)),
                };
                self.evaluating.remove(&lo);
                r
            }
            Atom::Constant(m) => {
                let x = self.c_u32(m as u32);
                Ok(self.lane_bit(x))
            }
            Atom::Quad(_) | Atom::QuadLive(_) => Err("a quad mask"),
        }
    }

    fn eval(&mut self, b: Bool) -> Result<Id, Why> {
        if b == Bool::TRUE {
            return Ok(self.c_bool(true));
        }
        if b == Bool::FALSE {
            return Ok(self.c_bool(false));
        }
        if let Some(&id) = self.memo.get(&b) {
            return Ok(id);
        }
        let (atom, low, high) = self.st.bools.node(b).ok_or("a lane condition")?;
        let a = self.atom(atom)?;
        let id = match (low, high) {
            (Bool::FALSE, Bool::TRUE) => a,
            (Bool::TRUE, Bool::FALSE) => self.not(a),
            (Bool::FALSE, h) => {
                let h = self.eval(h)?;
                self.and(a, h)
            }
            (l, Bool::FALSE) => {
                let l = self.eval(l)?;
                let na = self.not(a);
                self.and(na, l)
            }
            (l, Bool::TRUE) => {
                let l = self.eval(l)?;
                self.or(a, l)
            }
            (Bool::TRUE, h) => {
                let h = self.eval(h)?;
                let na = self.not(a);
                self.or(na, h)
            }
            (l, h) => {
                let (l, h) = (self.eval(l)?, self.eval(h)?);
                self.sel(self.t.bool_, a, h, l)
            }
        };
        self.memo.insert(b, id);
        Ok(id)
    }

    // ---- program structure ----------------------------------------------

    fn entry(&mut self) -> Result<(), Why> {
        let lane = self.i(op::LOAD, self.t.u32_, &[self.in_lane]);
        self.lane = lane;
        let pu64 = self.t.push_u64;
        let zero = self.c_u32(0);
        let at = self.i(op::ACCESS_CHAIN, pu64, &[self.push, zero]);
        self.va_base = self.i(op::LOAD, self.t.u64_, &[at]);
        let StageIo::Cs(cs) = &self.native.io else {
            unreachable!()
        };
        let (ids, info) = cs.system_sgprs();
        let wg = self.i(op::LOAD, self.t.v3u32, &[self.in_wg_id]);
        let local = self.i(op::LOAD, self.t.v3u32, &[self.in_local_id]);
        let inputs = self.p.inputs.clone();
        for (reg, v) in inputs {
            let id = match reg {
                Reg::S(s) if s < self.user_sgprs => {
                    let one = self.c_u32(4);
                    let k = self.c_u32(u32::from(s));
                    let at = self.i(op::ACCESS_CHAIN, self.t.push_u32, &[self.push, one, k]);
                    self.i(op::LOAD, self.t.u32_, &[at])
                }
                Reg::S(s) if ids.contains(&Some(s)) => {
                    let c = ids.iter().position(|&x| x == Some(s)).expect("checked") as u32;
                    self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[wg, c])
                }
                Reg::S(s) if info == Some(s) => return Err("the thread-group information SGPR"),
                Reg::V(r) if u32::from(r) < u32::from(cs.thread_id_vgprs()) => {
                    self.i(op::COMPOSITE_EXTRACT, self.t.u32_, &[local, u32::from(r)])
                }
                Reg::Scc => {
                    let f = self.c_bool(false);
                    self.ids.insert(Key::Scc(v), (f, GLOBAL));
                    continue;
                }
                _ => self.c_u32(0),
            };
            self.ids.insert(Key::Data(v), (id, GLOBAL));
        }
        Ok(())
    }

    /// The blocks of `region` (a loop by its header, or the function) from `b` down, each
    /// inside the `if` of the block that dominates it: what a block defines is defined for
    /// every block it dominates, with no join in between. A loop of the region is emitted
    /// where its header is, then the blocks after it that something in it dominates.
    fn region(&mut self, loops: &Loops, region: Option<usize>, b: usize) -> Result<(), (usize, Why)> {
        if loops.parent.contains_key(&b) && Some(b) != region {
            self.emit_loop(loops, b)?;
            let after: Vec<usize> = loops
                .rpo
                .iter()
                .copied()
                .filter(|&e| {
                    loops.inner[e] == region
                        || loops.parent.get(&e).is_some_and(|&p| p == region)
                })
                .filter(|&e| {
                    let d = loops.idom[e];
                    d != usize::MAX && loops.within(d, Some(b)) && !loops.within(e, Some(b))
                })
                .collect();
            for e in after {
                self.region(loops, region, e)?;
            }
            return Ok(());
        }
        let scope = self.open_block(b)?;
        for c in loops.kids[b].clone() {
            let here = if loops.parent.contains_key(&c) {
                loops.parent[&c] == region
            } else {
                loops.inner[c] == region
            };
            if here {
                self.region(loops, region, c)?;
            }
        }
        self.close_block(b, scope);
        Ok(())
    }

    fn emit_loop(&mut self, loops: &Loops, h: usize) -> Result<(), (usize, Why)> {
        let (header, body, cont, merge) = (self.m.id(), self.m.id(), self.m.id(), self.m.id());
        let pre = self.current_label;
        self.branch(header);
        self.label(header);
        let mark = self.ssa_log.len();
        let vars = self.loop_vars.get(&h).cloned().unwrap_or_default();
        let mut back = Vec::new();
        for &v in &vars {
            let ty = self.var_ty(v);
            if let Var::Key(k) = v
                && self.trip_keys.contains(&(k, h))
            {
                let u = self.m.undef(ty);
                self.set_var(v, u);
                continue;
            }
            let phi = self.m.id();
            let at = self.body.code.len() + 5;
            // The value round the loop is filled in at its continue block.
            self.body
                .put(op::PHI, &[ty, phi, self.cur_def[&v], pre, 0, cont]);
            back.push((v, at));
            self.set_var(v, phi);
        }
        self.body.put(op::LOOP_MERGE, &[merge, cont, 0]);
        self.branch(body);
        self.label(body);
        self.region(loops, Some(h), h)?;
        self.branch(cont);
        self.label(cont);
        self.cur = GLOBAL;
        self.loaded.clear();
        self.memo.clear();
        let again = self.cur_def[&Var::Reach(h)];
        for (v, at) in back {
            self.body.code[at] = self.cur_def[&v];
        }
        let mut changed: Vec<Var> = self.ssa_log[mark..].iter().map(|&(v, _)| v).collect();
        changed.sort();
        changed.dedup();
        if changed.iter().any(|v| !vars.contains(v)) {
            self.loop_missing = true;
            let all = self.loop_vars.entry(h).or_default();
            all.extend(changed);
            all.sort();
            all.dedup();
        }
        self.body
            .put(op::BRANCH_CONDITIONAL, &[again, header, merge]);
        self.label(merge);
        Ok(())
    }

    /// Block `b`'s instructions and edges, inside the `if` of its reached flag (left open for
    /// the blocks it dominates: [`Self::close_block`]).
    fn open_block(&mut self, b: usize) -> Result<Option<Scope>, (usize, Why)> {
        let at = |w: Why| (self_offset(self.p, b), w);
        self.emitted.insert(b);
        self.cur = b;
        self.loaded.clear();
        self.memo.clear();
        let reached = self.cur_def[&Var::Reach(b)];
        let (t, f) = (self.c_bool(true), self.c_bool(false));
        self.set_var(Var::Reach(b), f);
        let scope = (reached != t).then(|| self.begin_if(reached));
        let phis = self.p.blocks[b].phis.clone();
        self.entry_copy = true;
        for phi in &phis {
            let k = self.phi_key(phi.reg, phi.value);
            let id = self.get(k);
            self.entry_copy = id.is_ok();
            self.ids.insert(k, (id.map_err(at)?, b));
        }
        self.entry_copy = false;
        for i in 0..self.p.blocks[b].insts.len() {
            self.inst(b, i)
                .map_err(|w| (self.p.blocks[b].insts[i].machine.offset, w))?;
        }
        self.leave(b).map_err(at)?;
        self.cur = GLOBAL;
        self.loaded.clear();
        self.memo.clear();
        Ok(scope)
    }

    fn close_block(&mut self, b: usize, scope: Option<Scope>) {
        if let Some(scope) = scope {
            self.closing = Some(b);
            self.end_if(scope, &[]);
            self.closing = None;
        }
    }

    /// The block's edges: phi arguments, then the successors' reached flags.
    fn leave(&mut self, b: usize) -> Result<(), Why> {
        let edges: Vec<(usize, Id)> = match self.st.exits[b] {
            LaneExit::Jump(t) => vec![(t, self.c_bool(true))],
            LaneExit::Branch {
                taken, not_taken, ..
            } if taken == not_taken => {
                vec![(taken, self.c_bool(true))]
            }
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => {
                let c = self.eval(when)?;
                let n = self.not(c);
                vec![(taken, c), (not_taken, n)]
            }
            LaneExit::End => vec![],
            LaneExit::Indirect => return Err("an indirect jump"),
        };
        for &(s, cond) in &edges {
            let k = self.p.blocks[s]
                .preds
                .iter()
                .position(|&p| p == b)
                .ok_or("an edge its target does not list")?;
            let phis = self.p.blocks[s].phis.clone();
            let mut stores = Vec::new();
            // A phi's argument is read under its phi (`edge_ctx`); `memo` is cleared round
            // it so that no read made under one phi is reused under another or outside.
            self.memo.clear();
            for phi in &phis {
                if self.dead_phis.contains(&phi.value) {
                    continue;
                }
                if let Some(args) = self.desc_phis.get(&phi.value)
                    && self.addr_needed.contains(&phi.value)
                {
                    let f = args[k];
                    self.edge_ctx = Some(phi.value);
                    stores.push((Key::AddrLo(phi.value), self.get(Key::AddrLo(f))?));
                    stores.push((Key::AddrHi(phi.value), self.get(Key::AddrHi(f))?));
                    self.edge_ctx = None;
                }
            }
            for phi in &phis {
                if self.dead_phis.contains(&phi.value) {
                    continue;
                }
                self.memo.clear();
                self.edge_ctx = Some(phi.value);
                let key = self.phi_key(phi.reg, phi.value);
                let new = match key {
                    Key::MaskPhi(v) => {
                        let bit = self.st.phi_masks[&v][k];
                        // Its data, where the argument has one.
                        match self.data(phi.args[k]) {
                            Ok(x) => stores.push((Key::Data(v), x)),
                            Err(_) => {
                                self.phi_no_data.insert(v);
                            }
                        }
                        self.eval(bit)?
                    }
                    Key::Scc(_) => self.get(Key::Scc(phi.args[k]))?,
                    // A register phi whose argument is a lane mask with no data form here
                    // (a saved EXEC carried round a loop): only its lane bits are used, unless
                    // something reads it as data, which `run` refuses.
                    _ if self.phi_no_data.contains(&phi.args[k]) => {
                        self.phi_no_data.insert(phi.value);
                        continue;
                    }
                    _ => match self.data(phi.args[k]) {
                        Ok(x) => x,
                        Err(_) => {
                            self.phi_no_data.insert(phi.value);
                            continue;
                        }
                    },
                };
                stores.push((key, new));
            }
            self.edge_ctx = None;
            self.memo.clear();
            let always = self.c_bool(true);
            for (key, new) in stores {
                let var = Var::Key(key.into());
                let x = if cond == always {
                    new
                } else {
                    let old = self.cur_def[&var];
                    let ty = self.var_ty(var);
                    self.sel(ty, cond, new, old)
                };
                self.set_var(var, x);
            }
            let r = if cond == always {
                always
            } else {
                let r = self.cur_def[&Var::Reach(s)];
                self.or(r, cond)
            };
            self.set_var(Var::Reach(s), r);
        }
        Ok(())
    }
}

/// The program's scalar reads of the constant table its compiler appended to the code: an
/// `s_getpc_b64` address (the next instruction's, as a byte offset in `code`), offset by
/// `s_add_u32`/`s_addc_u32` constants, as the base of `s_load_dword*`. Returns those loads
/// with their dwords (also entered in `constants`): the code does not change, so they are
/// constants. Other uses of the address (a per-lane index into the table, say) read title
/// memory at the code's own address, from the push constants.
fn code_constants(
    p: &Program,
    code: &[u8],
    constants: &mut HashMap<Value, u32>,
) -> HashMap<usize, Vec<u32>> {
    use larp_shader::gfx10::{Fields, Operand};
    let konst =
        |o: &Operand, inst: &larp_shader::ir::Inst, constants: &HashMap<Value, u32>| match *o {
            Operand::Literal(x) => Some(x),
            Operand::Const(c @ 128..=192) => Some(u32::from(c) - 128),
            Operand::Const(c @ 193..=208) => Some((192 - i32::from(c)) as u32),
            Operand::Scalar { code, .. } => inst
                .read(Reg::S(code))
                .and_then(|v| constants.get(&v).copied()),
            _ => None,
        };
    let mut lo: HashMap<Value, i64> = HashMap::new();
    let mut hi: HashSet<Value> = HashSet::new();
    // Instructions (by offset) that only carry code addresses.
    let mut carriers: HashSet<usize> = HashSet::new();
    loop {
        let before = lo.len() + hi.len();
        for b in &p.blocks {
            for phi in &b.phis {
                if phi.args.iter().all(|a| hi.contains(a)) {
                    hi.insert(phi.value);
                }
                if let Some(&x) = phi.args.first().and_then(|a| lo.get(a))
                    && phi.args.iter().all(|a| lo.get(a) == Some(&x))
                {
                    lo.insert(phi.value, x);
                }
            }
            for inst in &b.insts {
                let Fields::Sop {
                    dst: Some(Operand::Scalar { code: d, .. }),
                    src,
                    ..
                } = &inst.fields
                else {
                    continue;
                };
                let w = |k: u8| inst.write(Reg::S(d + k));
                let r = |o: &Operand| match *o {
                    Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
                    _ => None,
                };
                let at = inst.machine.offset;
                match inst.name() {
                    "s_getpc_b64" => {
                        if let (Some(l), Some(h)) = (w(0), w(1)) {
                            lo.insert(l, at as i64 + 4);
                            hi.insert(h);
                            carriers.insert(at);
                        }
                    }
                    "s_add_u32" | "s_add_i32" if src.len() == 2 => {
                        for (a, c) in [(&src[0], &src[1]), (&src[1], &src[0])] {
                            if let (Some(&x), Some(k)) =
                                (r(a).and_then(|v| lo.get(&v)), konst(c, inst, constants))
                                && let Some(l) = w(0)
                            {
                                lo.insert(l, x + i64::from(k as i32));
                                carriers.insert(at);
                            }
                        }
                    }
                    "s_addc_u32" if src.len() == 2 => {
                        for (a, c) in [(&src[0], &src[1]), (&src[1], &src[0])] {
                            if r(a).is_some_and(|v| hi.contains(&v))
                                && konst(c, inst, constants) == Some(0)
                                && let Some(h) = w(0)
                            {
                                hi.insert(h);
                                carriers.insert(at);
                            }
                        }
                    }
                    "s_mov_b32" | "s_mov_b64" => {
                        for k in 0..if inst.name() == "s_mov_b64" { 2 } else { 1 } {
                            let Some(&Operand::Scalar { code: s, .. }) = src.first() else {
                                continue;
                            };
                            let Some(v) = inst.read(Reg::S(s + k)) else {
                                continue;
                            };
                            if let (Some(&x), Some(t)) = (lo.get(&v), w(k)) {
                                lo.insert(t, x);
                                carriers.insert(at);
                            }
                            if hi.contains(&v)
                                && let Some(t) = w(k)
                            {
                                hi.insert(t);
                                carriers.insert(at);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if lo.len() + hi.len() == before {
            break;
        }
    }
    if lo.is_empty() {
        return HashMap::new();
    }
    let mut loads = HashMap::new();
    let mut found = Vec::new();
    for b in &p.blocks {
        for inst in &b.insts {
            let code_reads: Vec<Value> = inst
                .reads
                .iter()
                .map(|r| r.1)
                .filter(|v| lo.contains_key(v) || hi.contains(v))
                .collect();
            if code_reads.is_empty() || carriers.contains(&inst.machine.offset) {
                continue;
            }
            let Fields::Smem {
                data: Some(Operand::Scalar { code: d, dwords }),
                base: Operand::Scalar { code: s, .. },
                offset,
                soffset,
                ..
            } = &inst.fields
            else {
                continue;
            };
            if !inst.name().starts_with("s_load_dword") {
                continue;
            }
            let (Some(Some(&x)), Some(true)) = (
                inst.read(Reg::S(*s)).map(|v| lo.get(&v)),
                inst.read(Reg::S(s + 1)).map(|v| hi.contains(&v)),
            ) else {
                continue;
            };
            let so = match soffset {
                Operand::Scalar {
                    code: larp_shader::gfx10::NULL,
                    ..
                } => Some(0),
                o => konst(o, inst, constants),
            };
            let Some(so) = so else {
                continue;
            };
            let at = (x + i64::from(*offset) + i64::from(so)) & !3;
            let words: Option<Vec<u32>> = (0..i64::from(*dwords))
                .map(|k| {
                    usize::try_from(at + 4 * k)
                        .ok()
                        .and_then(|o| code.get(o..o + 4))
                        .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
                })
                .collect();
            if let Some(words) = words {
                found.push((inst, *d, words));
            }
        }
    }
    for (inst, d, words) in found {
        for (k, &w) in words.iter().enumerate() {
            if let Some(v) = inst.write(Reg::S(d + k as u8)) {
                constants.insert(v, w);
            }
        }
        loads.insert(inst.machine.offset, words);
    }
    loads
}

/// Instructions with no effect and no dependence on which lanes run them: one made where
/// the emission stands serves every later use it dominates.
fn pure(opcode: u16) -> bool {
    matches!(
        opcode,
        65 // OpAccessChain
        | 77..=82 // vector and composite access
        | 109..=124 // conversions, bitcasts
        | 126..=153 // arithmetic
        | 156..=157 // IsNan, IsInf
        | 164..=191 // logic and comparisons
        | 194..=205 // bits
    )
}

fn self_offset(p: &Program, b: usize) -> usize {
    p.blocks[b].offset
}

// The instruction lowering is in a file of its own.
#[path = "bvh.rs"]
mod bvh;
#[path = "model.rs"]
mod model;
#[path = "image.rs"]
mod image;
#[path = "inst.rs"]
mod inst;
#[path = "typed.rs"]
mod typed;
