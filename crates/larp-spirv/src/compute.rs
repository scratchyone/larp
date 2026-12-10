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
//! console run it together here. Values that cross blocks live in function
//! variables (an optimizer's mem2reg makes them registers again).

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
    fn_u32: Id,
    fn_bool: Id,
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
    Ok(Loops {
        rpo: order,
        inner,
        parent,
    })
}

pub(super) struct Emit<'a> {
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
    vars: HashMap<Key, Id>,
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
    /// Module variables beyond the fixed ones, for the entry point's interface.
    interface_extra: Vec<Id>,
    /// Per value a scalar load wrote: the load's first value and the dword's place in it.
    origins: HashMap<Value, (Value, u8)>,
    /// Loads (by first value) whose address an image instruction needs.
    addr_needed: HashSet<Value>,
    image_arrays: HashMap<image::Class, (Id, Id)>,
    sampler_arrays: HashMap<u32, (Id, Id)>,
    /// Values scalar moves set to constants.
    constants: HashMap<Value, u32>,
    pub static_samplers: Vec<[u32; 4]>,
    /// Whether a sample takes its level from derivatives.
    derivatives: bool,
    reach: Vec<Id>,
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
            fn_u32: m.type_pointer(storage::FUNCTION, u32_),
            fn_bool: m.type_pointer(storage::FUNCTION, bool_),
            wg_u32: m.type_pointer(storage::WORKGROUP, u32_),
            push_u32: m.type_pointer(storage::PUSH_CONSTANT, u32_),
            push_u64: m.type_pointer(storage::PUSH_CONSTANT, u64_),
        };
        // Push constants: the title-to-device address offset, then the user SGPRs.
        let user_sgprs = cs.user_sgprs();
        let n = m.constant(u32_, u32::from(user_sgprs.max(1)));
        let user = m.type_array(u32_, n);
        m.decorate(user, decoration::ARRAY_STRIDE, &[4]);
        // va_base, the view heap's and the sampler heap's title addresses, the user SGPRs.
        let block = m.type_struct(&[u64_, u64_, u64_, user]);
        m.decorate(block, decoration::BLOCK, &[]);
        for (k, off) in [0, 8, 16, 24].into_iter().enumerate() {
            m.member_decorate(block, k as u32, decoration::OFFSET, &[off]);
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
        let mut addr_needed = HashSet::new();
        for b in &p.blocks {
            for inst in &b.insts {
                if let larp_shader::gfx10::Fields::Image { rsrc, sampler, .. } = &inst.fields {
                    for o in std::iter::once(rsrc).chain(sampler.as_ref()) {
                        if let larp_shader::gfx10::Operand::Scalar { code, .. } = *o
                            && let Some((first, _)) =
                                inst.read(Reg::S(code)).and_then(|v| origins.get(&v))
                        {
                            addr_needed.insert(*first);
                        }
                    }
                }
            }
        }
        Ok(Emit {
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
            vars: HashMap::new(),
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
            interface_extra: Vec::new(),
            origins,
            addr_needed,
            image_arrays: HashMap::new(),
            sampler_arrays: HashMap::new(),
            constants,
            static_samplers: Vec::new(),
            derivatives: false,
            reach: Vec::new(),
            cur: GLOBAL,
            entry_label: 0,
            current_label: 0,
            lane: 0,
            va_base: 0,
            stats: Stats::default(),
        })
    }

    /// The module's words.
    pub fn run(mut self) -> Result<(Vec<u32>, Stats, Vec<[u32; 4]>), (usize, Why)> {
        let StageIo::Cs(cs) = &self.native.io else {
            unreachable!()
        };
        let threads = cs.threads;
        let loops = loops(self.st, self.p.blocks.len()).map_err(|w| (0, w))?;
        // Every phi lives in a variable.
        for b in &self.p.blocks {
            for phi in &b.phis {
                let k = self.phi_key(phi.reg, phi.value);
                self.spill.insert(k);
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
            let settled = self.phi_no_data.len() == no_data_before;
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
        let mut words = Vec::new();
        let mut put = |opcode: u16, ops: &[u32]| {
            words.push(((ops.len() as u32 + 1) << 16) | u32::from(opcode));
            words.extend_from_slice(ops);
        };
        put(op::FUNCTION, &[self.t.void, function, 0, fn_ty]);
        put(op::LABEL, &[self.entry_label]);
        words.extend_from_slice(&code.variables);
        words.extend_from_slice(&code.code);
        words.push((1 << 16) | u32::from(op::RETURN));
        words.push((1 << 16) | u32::from(op::FUNCTION_END));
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
        let spilled: Vec<Key> = self.spill.iter().copied().collect();
        for k in spilled {
            let id = self.m.id();
            let ty = if k.is_bool() {
                self.t.fn_bool
            } else {
                self.t.fn_u32
            };
            self.body.variable(ty, id);
            self.vars.insert(k, id);
        }
        self.reach.clear();
        let (t, f) = (self.c_bool(true), self.c_bool(false));
        for b in 0..self.p.blocks.len() {
            let id = self.m.id();
            self.body.variable(self.t.fn_bool, id);
            self.body.put(op::STORE, &[id, if b == 0 { t } else { f }]);
            self.reach.push(id);
        }
        self.entry().map_err(|w| (0, w))?;
        self.region(loops, None)?;
        Ok(())
    }

    // ---- small helpers -------------------------------------------------

    fn c_u32(&mut self, x: u32) -> Id {
        self.m.constant(self.t.u32_, x)
    }
    fn c_u64(&mut self, x: u64) -> Id {
        self.m.constant64(self.t.u64_, x)
    }
    fn c_f32(&mut self, x: f32) -> Id {
        self.m.constant(self.t.f32_, x.to_bits())
    }
    fn c_bool(&mut self, x: bool) -> Id {
        self.m.constant_bool(self.t.bool_, x)
    }

    fn i(&mut self, opcode: u16, ty: Id, args: &[Id]) -> Id {
        let id = self.m.id();
        let mut ops = vec![ty, id];
        ops.extend_from_slice(args);
        self.body.put(opcode, &ops);
        id
    }
    fn ext(&mut self, ty: Id, inst: u32, args: &[Id]) -> Id {
        let id = self.m.id();
        let mut ops = vec![ty, id, self.glsl, inst];
        ops.extend_from_slice(args);
        self.body.put(op::EXT_INST, &ops);
        id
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
        self.i(op::LOGICAL_NOT, self.t.bool_, &[a])
    }
    fn and(&mut self, a: Id, b: Id) -> Id {
        self.i(op::LOGICAL_AND, self.t.bool_, &[a, b])
    }
    fn or(&mut self, a: Id, b: Id) -> Id {
        self.i(op::LOGICAL_OR, self.t.bool_, &[a, b])
    }
    fn as_f(&mut self, x: Id) -> Id {
        self.i(op::BITCAST, self.t.f32_, &[x])
    }
    fn as_u(&mut self, x: Id) -> Id {
        self.i(op::BITCAST, self.t.u32_, &[x])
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

    /// Opens `if c { ... }`: returns (the block before, the merge block).
    fn begin_if(&mut self, c: Id) -> (Id, Id) {
        let (then, merge) = (self.m.id(), self.m.id());
        let before = self.current_label;
        self.body.put(op::SELECTION_MERGE, &[merge, 0]);
        self.body.put(op::BRANCH_CONDITIONAL, &[c, then, merge]);
        self.label(then);
        (before, merge)
    }

    /// Closes it; `values` are (made inside, otherwise) pairs merged into one each.
    fn end_if(&mut self, (before, merge): (Id, Id), values: &[(Id, Id, Id)]) -> Vec<Id> {
        let inside = self.current_label;
        self.branch(merge);
        self.label(merge);
        values
            .iter()
            .map(|&(ty, made, otherwise)| self.i(op::PHI, ty, &[made, inside, otherwise, before]))
            .collect()
    }

    // ---- values ---------------------------------------------------------

    fn define(&mut self, k: Key, id: Id) {
        self.ids.insert(k, (id, self.cur));
        if let Some(&var) = self.vars.get(&k) {
            self.body.put(op::STORE, &[var, id]);
        }
    }

    fn get(&mut self, k: Key) -> Result<Id, Why> {
        if let Some(&id) = self.loaded.get(&k) {
            return Ok(id);
        }
        match self.ids.get(&k) {
            Some(&(id, b)) if b == self.cur || b == GLOBAL => return Ok(id),
            _ => {}
        }
        if let Some(&var) = self.vars.get(&k) {
            let ty = if k.is_bool() {
                self.t.bool_
            } else {
                self.t.u32_
            };
            let id = self.i(op::LOAD, ty, &[var]);
            self.loaded.insert(k, id);
            return Ok(id);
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
        if self.ids.contains_key(&k) || self.vars.contains_key(&k) || self.loaded.contains_key(&k) {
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
                            && !self.vars.contains_key(&Key::Data(lo)) =>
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
                    let one = self.c_u32(3);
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

    fn region(&mut self, loops: &Loops, region: Option<usize>) -> Result<(), (usize, Why)> {
        for &b in &loops.rpo {
            match loops.parent.get(&b) {
                Some(&parent) if parent == region => self.emit_loop(loops, b)?,
                Some(_) => {}
                None if loops.inner[b] == region => self.block(b)?,
                None => {}
            }
        }
        Ok(())
    }

    fn emit_loop(&mut self, loops: &Loops, h: usize) -> Result<(), (usize, Why)> {
        let (header, body, cont, merge) = (self.m.id(), self.m.id(), self.m.id(), self.m.id());
        self.branch(header);
        self.label(header);
        self.body.put(op::LOOP_MERGE, &[merge, cont, 0]);
        self.branch(body);
        self.label(body);
        self.block(h)?;
        self.region(loops, Some(h))?;
        self.branch(cont);
        self.label(cont);
        self.cur = GLOBAL;
        self.loaded.clear();
        self.memo.clear();
        let again = self.i(op::LOAD, self.t.bool_, &[self.reach[h]]);
        self.body
            .put(op::BRANCH_CONDITIONAL, &[again, header, merge]);
        self.label(merge);
        Ok(())
    }

    fn block(&mut self, b: usize) -> Result<(), (usize, Why)> {
        let at = |w: Why| (self_offset(self.p, b), w);
        self.cur = b;
        self.loaded.clear();
        self.memo.clear();
        let reached = self.i(op::LOAD, self.t.bool_, &[self.reach[b]]);
        let f = self.c_bool(false);
        self.body.put(op::STORE, &[self.reach[b], f]);
        let scope = self.begin_if(reached);
        let phis = self.p.blocks[b].phis.clone();
        for phi in &phis {
            let k = self.phi_key(phi.reg, phi.value);
            let id = self.get(k).map_err(at)?;
            self.ids.insert(k, (id, b));
        }
        for i in 0..self.p.blocks[b].insts.len() {
            self.inst(b, i)
                .map_err(|w| (self.p.blocks[b].insts[i].machine.offset, w))?;
        }
        self.leave(b).map_err(at)?;
        self.end_if(scope, &[]);
        self.cur = GLOBAL;
        self.loaded.clear();
        self.memo.clear();
        Ok(())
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
            for phi in &phis {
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
            for (key, new) in stores {
                let var = self.vars[&key];
                let ty = if key.is_bool() {
                    self.t.bool_
                } else {
                    self.t.u32_
                };
                let old = self.i(op::LOAD, ty, &[var]);
                let x = self.sel(ty, cond, new, old);
                self.body.put(op::STORE, &[var, x]);
            }
            let r = self.i(op::LOAD, self.t.bool_, &[self.reach[s]]);
            let r = self.or(r, cond);
            self.body.put(op::STORE, &[self.reach[s], r]);
        }
        Ok(())
    }
}

fn self_offset(p: &Program, b: usize) -> usize {
    p.blocks[b].offset
}

// The instruction lowering is in a file of its own.
#[path = "image.rs"]
mod image;
#[path = "inst.rs"]
mod inst;
#[path = "typed.rs"]
mod typed;
