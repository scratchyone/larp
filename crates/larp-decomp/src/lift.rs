//! ISA → DIR (T1). Inputs are larp-shader's machine SSA ([`Program`]) and its lane form
//! ([`Structured`]); `io`/`resources`/`native` refine inputs and resource ops when given.
//!
//! What the lift does:
//! - Register dwords become typed values: an op's result has the op's natural type (f32 for
//!   float math, i32 for integer, i1 for compares and SCC, `<N x i32>` for wide loads), and
//!   a use that wants another type of the same width gets a `Bitcast` (per block, cached).
//!   A 64-bit pair or tuple read whose dwords are the elements of one earlier wide value in
//!   order reads that value again instead of re-packing.
//! - Copies (`s_mov`, `v_mov` without modifiers) make no code: the destination is the
//!   source value.
//! - EXEC is gone. Lane masks are I1 values (the lane's bit, from [`Structured`]'s lane
//!   booleans); masks that are read as numbers are ballots where they are written, when
//!   the lane form says that is exact (`Structured::active`). Instructions that only move
//!   EXEC and masks around make no code.
//! - A vector instruction with a guard (`Structured::guards`: lanes that reach it but are
//!   not in EXEC) writes `select(guard, new, old)` when it is pure, and runs inside an `If`
//!   on the guard (old values through variables) when it has an effect.
//! - Control flow is the lane form's, structured by [`crate::structurize`].
//! - Anything else becomes [`Op::Machine`] with its register dwords as I32 args and
//!   results, so the lift is total over instructions.

use std::collections::{HashMap, HashSet};

use larp_shader::NativeProgram;
use larp_shader::gfx10::{Dpp, Fields, Operand, Valu};
use larp_shader::io::Io;
use larp_shader::ir::{EXEC, Program, Reg, Value};
use larp_shader::resource::Resources;
use larp_shader::structure::{Atom, Bool, LaneExit, Structured};

use crate::ir::{
    Addr, AtomicOp, Cc, DescRef, ExpTarget, Function, ImageInfo, Inst, LaneShuffle, Op, Origin, Piece, Region, Round,
    SampRef, SampleMode, Scalar, Space, SysVal, Ty, Uniformity, V, Var, VarKind,
};
use crate::structurize::{self, CBlock, Cfg, Emit, Term};

pub struct LiftInput<'a> {
    pub program: &'a Program,
    pub structured: &'a Structured,
    pub native: Option<&'a NativeProgram>,
    pub io: Option<&'a Io>,
    pub resources: Option<&'a Resources>,
}

/// Counts of what the lift did, for coverage tables.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiftStats {
    pub machine_insts: usize,
    /// ISA instructions lifted semantically (copies and mask bookkeeping included).
    pub lifted_insts: usize,
    /// Machine opcode names left as [`crate::ir::Op::Machine`], with counts, most first.
    pub machine_by_name: Vec<(&'static str, usize)>,
    /// Why instructions became `Machine` (reason, count), most first.
    pub machine_by_reason: Vec<(&'static str, usize)>,
    pub structure: structurize::Report,
}

pub struct Lifted {
    pub function: Function,
    pub stats: LiftStats,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiftError {
    /// The CFG is irreducible or has an exit the structuriser does not handle.
    Unstructured(String),
    /// A lane condition (branch or guard) the lift cannot express.
    Lanes(String),
}

impl std::fmt::Display for LiftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LiftError::Unstructured(s) => write!(f, "unstructured: {s}"),
            LiftError::Lanes(s) => write!(f, "lanes: {s}"),
        }
    }
}

type Why = &'static str;

/// Lifts a program. Total over instructions (unknown ones become `Op::Machine`); fails
/// only on control flow or lane conditions it cannot express.
pub fn lift(input: &LiftInput<'_>) -> Result<Lifted, LiftError> {
    let p = input.program;
    let st = input.structured;
    if !st.left.is_empty() || !st.leaks.is_empty() || !st.revived.is_empty() {
        return Err(LiftError::Lanes("a stripped form's left-out branches".into()));
    }
    let mut l = L::new(p, st);
    // the graph the lane runs
    let n = p.blocks.len();
    let mut reached = vec![false; n];
    let mut work = vec![0usize];
    while let Some(b) = work.pop() {
        if std::mem::replace(&mut reached[b], true) {
            continue;
        }
        match st.exits[b] {
            LaneExit::Jump(t) => work.push(t),
            LaneExit::Branch { taken, not_taken, .. } => work.extend([taken, not_taken]),
            LaneExit::End => {}
            LaneExit::Indirect => return Err(LiftError::Unstructured(format!("b{b}: an indirect jump"))),
        }
    }
    let cfg = Cfg {
        blocks: (0..n)
            .map(|b| CBlock {
                term: reached[b].then_some(match st.exits[b] {
                    LaneExit::Jump(t) => Term::Br(t),
                    LaneExit::Branch { taken, not_taken, .. } => Term::CondBr(taken, not_taken),
                    _ => Term::Ret,
                }),
                empty: p.blocks[b].insts.is_empty() && p.blocks[b].phis.is_empty(),
            })
            .collect(),
    };
    let fixes = divergent_loops(p, st).map_err(|b| LiftError::Lanes(format!("b{b}: a scalar value out of a divergent loop")))?;
    l.pixel = input.native.is_some_and(|n| n.stage == larp_shader::HwStage::Ps);
    if l.pixel {
        // which blocks every way into has already made its final (done) export, in reverse
        // postorder as today's path decides it: a lane that ends elsewhere was killed
        let done = |b: usize| p.blocks[b].insts.iter().any(|i| matches!(i.fields, Fields::Exp { done: true, .. }));
        let mut post = Vec::new();
        let mut seen = vec![false; n];
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(&mut (b, ref mut k)) = stack.last_mut() {
            let ss: Vec<usize> = match st.exits[b] {
                LaneExit::Jump(t) => vec![t],
                LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
                _ => vec![],
            };
            if *k < ss.len() {
                let x = ss[*k];
                *k += 1;
                if !seen[x] {
                    seen[x] = true;
                    stack.push((x, 0));
                }
            } else {
                post.push(b);
                stack.pop();
            }
        }
        let mut exported = vec![false; n];
        for &b in post.iter().rev() {
            let preds: Vec<usize> = p.blocks[b].preds.iter().copied().filter(|&q| reached[q]).collect();
            exported[b] = !preds.is_empty() && preds.iter().all(|&q| exported[q] || done(q));
        }
        l.exported = (0..n).map(|b| exported[b] || done(b)).collect();
    }
    l.classify_wave_phis();
    for fx in fixes {
        let cnt = l.f.new_var(Ty::I32, VarKind::Flag);
        let z = l.k32(0);
        l.entry.push(Inst { op: Op::VarSet(cnt), ty: Ty::VOID, dst: None, args: vec![z], origin: Origin::NONE });
        l.loop_count.insert(fx.header, cnt);
        for ph in &p.blocks[fx.exit].phis {
            l.wave_phis.remove(&ph.value);
        }
        l.loop_exit.insert(fx.exit, (cnt, fx.values));
    }
    l.entry_inputs();
    let (body, report) = structurize::structurize(&mut l, &cfg).map_err(|e| {
        if let Some(e) = e.strip_prefix("lanes: ") { LiftError::Lanes(e.to_string()) } else { LiftError::Unstructured(e) }
    })?;
    let mut entry = std::mem::take(&mut l.entry);
    let mut full = Vec::new();
    entry.shrink_to_fit();
    full.push(Region::Block(entry));
    full.extend(body);
    l.f.body = full;
    l.f.mark_invariant();
    let mut stats = l.stats;
    stats.structure = report;
    let mut by: Vec<_> = l.machine_names.into_iter().collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    stats.machine_by_name = by;
    let mut by: Vec<_> = l.machine_reasons.into_iter().collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    stats.machine_by_reason = by;
    Ok(Lifted { function: l.f, stats })
}

struct L<'a> {
    p: &'a Program,
    st: &'a Structured,
    wave64: bool,
    f: Function,
    /// Code at the function's start: inputs, constants of no block, undefined values.
    entry: Vec<Inst>,
    /// The block being lifted: its code so far.
    code: Vec<Inst>,
    out: Vec<Region>,
    origin: Origin,
    /// Each register dword's value (32 bits; I1 for SCC).
    data: HashMap<Value, V>,
    /// Dwords that are an element of a wider value: (value, element of its `<N x i32>` view).
    wide: HashMap<Value, (V, u8)>,
    /// VALU-written lane masks: the lane's bit before EXEC masking (`Atom::Lane`).
    lanebit: HashMap<Value, V>,
    /// Mask phis (`Atom::Phi`): the variable holding the lane's bit, and its value in the
    /// block.
    mask_vars: HashMap<Value, Var>,
    phi_bits: HashMap<Value, V>,
    phi_vars: HashMap<Value, Var>,
    /// Dword values with no data form (masks never ballot-able).
    nodata: HashSet<Value>,
    /// Values some instruction or phi reads as data (not as a lane mask).
    data_reads: HashSet<Value>,
    casts: HashMap<(V, Ty), V>,
    /// Divergent loops with escaping scalars (by header): the lane's iteration count.
    loop_count: HashMap<usize, Var>,
    /// Their exit blocks: the count and the escaping scalars, made the wave's there.
    loop_exit: HashMap<usize, (Var, Vec<Value>)>,
    /// Scalar phis at divergent joins: the variable each edge sets to its way's rank.
    wave_phis: HashMap<Value, Var>,
    /// A pixel program (kills follow today's path's whole-quad rule).
    pixel: bool,
    /// Pixel: per block, every way through it has made the final (done) export.
    exported: Vec<bool>,
    /// The index of the instruction being lifted in its block.
    cur_inst: usize,
    /// Per block, whether a quad's lanes are in it together.
    quad_whole: Option<Vec<bool>>,
    /// The block each value is written in, and the block being lifted.
    def_block: HashMap<Value, usize>,
    cur_block: usize,
    /// The guard of the instruction being lifted.
    cur_guard: Option<V>,
    /// The DPP permutation of the VALU instruction being lifted (its src0).
    dpp: Option<LaneShuffle>,
    /// Masks whose lane bit is being made ([`Self::mask_bit`]), against cycles.
    in_mask: HashSet<Value>,
    /// The SDWA fields of the VALU instruction being lifted.
    sdwa: Option<larp_shader::gfx10::Sdwa>,
    /// Halves of dwords read in this block: (dword, high) → i16.
    halves: HashMap<(V, bool), V>,
    /// Tuples of dwords packed in this block.
    vectors: HashMap<Vec<Value>, V>,
    bools: HashMap<Bool, V>,
    consts: HashMap<(Ty, Vec<u64>), V>,
    lane_id: Option<V>,
    stats: LiftStats,
    machine_names: HashMap<&'static str, usize>,
    machine_reasons: HashMap<&'static str, usize>,
}

fn is_exec(r: Reg) -> bool {
    matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1)
}

impl<'a> L<'a> {
    fn new(p: &'a Program, st: &'a Structured) -> Self {
        L {
            p,
            st,
            wave64: p.wave64,
            f: Function::new(p.wave64),
            entry: Vec::new(),
            code: Vec::new(),
            out: Vec::new(),
            origin: Origin::NONE,
            data: HashMap::new(),
            wide: HashMap::new(),
            lanebit: HashMap::new(),
            mask_vars: HashMap::new(),
            phi_bits: HashMap::new(),
            phi_vars: HashMap::new(),
            nodata: HashSet::new(),
            data_reads: data_reads(p, st),
            casts: HashMap::new(),
            vectors: HashMap::new(),
            halves: HashMap::new(),
            sdwa: None,
            in_mask: HashSet::new(),
            dpp: None,
            cur_guard: None,
            pixel: false,
            exported: Vec::new(),
            cur_inst: 0,
            quad_whole: larp_shader::emit::decomp_quad_blocks(st),
            def_block: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, blk)| {
                    blk.phis.iter().map(|ph| ph.value).chain(blk.insts.iter().flat_map(|i| i.writes.iter().map(|w| w.1))).map(move |v| (v, b))
                })
                .collect(),
            cur_block: 0,
            wave_phis: HashMap::new(),
            loop_count: HashMap::new(),
            loop_exit: HashMap::new(),
            bools: HashMap::new(),
            consts: HashMap::new(),
            lane_id: None,
            stats: LiftStats::default(),
            machine_names: HashMap::new(),
            machine_reasons: HashMap::new(),
        }
    }

    // ---------------------------------------------------------------- building

    fn uniformity(&self, op: &Op, args: &[V]) -> Uniformity {
        match op {
            Op::ReadFirstLane | Op::ReadLane | Op::Ballot | Op::WaveAny | Op::WaveAll | Op::WaveMax | Op::ReadFirstWhere | Op::Const(_) => {
                Uniformity::Uniform
            }
            Op::LaneId | Op::IsHelper | Op::Lanes(_) | Op::DppWrites(_) | Op::Derivative { .. } | Op::Interp { .. } | Op::Undef | Op::Machine(_) => {
                Uniformity::Varying
            }
            Op::VarGet(_) => Uniformity::Varying,
            Op::Load { space: Space::ScalarBuffer | Space::ScalarGlobal, .. } => Uniformity::Uniform,
            _ if op.has_effect() => Uniformity::Varying,
            _ => {
                if args.iter().all(|a| self.f.values[a.0 as usize].uniformity == Uniformity::Uniform) {
                    Uniformity::Uniform
                } else {
                    Uniformity::Varying
                }
            }
        }
    }

    fn inst(&mut self, op: Op, ty: Ty, args: Vec<V>) -> Inst {
        let dst = (!ty.is_void()).then(|| {
            let u = self.uniformity(&op, &args);
            self.f.new_value(ty, u)
        });
        Inst { op, ty, dst, args, origin: self.origin }
    }

    fn emit(&mut self, op: Op, ty: Ty, args: Vec<V>) -> V {
        let i = self.inst(op, ty, args);
        let d = i.dst.expect("a result");
        self.code.push(i);
        d
    }

    fn effect(&mut self, op: Op, args: Vec<V>) {
        let i = self.inst(op, Ty::VOID, args);
        self.code.push(i);
    }

    fn konst(&mut self, ty: Ty, bits: Vec<u64>) -> V {
        if let Some(&v) = self.consts.get(&(ty, bits.clone())) {
            return v;
        }
        let i = Inst {
            op: Op::Const(bits.clone()),
            ty,
            dst: Some(self.f.new_value(ty, Uniformity::Uniform)),
            args: Vec::new(),
            origin: Origin::NONE,
        };
        let d = i.dst.expect("a result");
        self.entry.push(i);
        self.consts.insert((ty, bits), d);
        d
    }

    fn k32(&mut self, x: u32) -> V {
        self.konst(Ty::I32, vec![u64::from(x)])
    }

    fn k64(&mut self, x: u64) -> V {
        self.konst(Ty::I64, vec![x])
    }

    fn kf32(&mut self, x: f32) -> V {
        self.konst(Ty::F32, vec![u64::from(x.to_bits())])
    }

    fn k1(&mut self, x: bool) -> V {
        self.konst(Ty::I1, vec![u64::from(x)])
    }

    fn lane_id(&mut self) -> V {
        if let Some(v) = self.lane_id {
            return v;
        }
        let i = Inst {
            op: Op::LaneId,
            ty: Ty::I32,
            dst: Some(self.f.new_value(Ty::I32, Uniformity::Varying)),
            args: Vec::new(),
            origin: Origin::NONE,
        };
        let d = i.dst.expect("a result");
        self.entry.push(i);
        self.lane_id = Some(d);
        d
    }

    fn cast(&mut self, v: V, ty: Ty) -> V {
        let have = self.f.ty(v);
        if have == ty {
            return v;
        }
        if let Some(&c) = self.casts.get(&(v, ty)) {
            return c;
        }
        debug_assert_eq!(have.bits(), ty.bits(), "bitcast of {have} to {ty}");
        let c = self.emit(Op::Bitcast, ty, vec![v]);
        self.casts.insert((v, ty), c);
        c
    }

    fn entry_inputs(&mut self) {
        for &(reg, value) in &self.p.inputs {
            let u = if matches!(reg, Reg::V(_)) { Uniformity::Varying } else { Uniformity::Uniform };
            let ty = if reg == Reg::Scc { Ty::I1 } else { Ty::I32 };
            let i = Inst {
                op: Op::SysVal(SysVal::Input { reg }),
                ty,
                dst: Some(self.f.new_value(ty, u)),
                args: Vec::new(),
                origin: Origin::NONE,
            };
            let d = i.dst.expect("a result");
            self.entry.push(i);
            self.data.insert(value, d);
            self.f.map.values.insert(value.0, Piece { value: d, elem: 0 });
        }
    }

    /// A dword's value as `ty` (32 bits, or I1 for an SCC).
    fn dword(&mut self, v: Value) -> Result<V, Why> {
        if self.nodata.contains(&v) {
            return Err("a lane mask read as data where it is no ballot");
        }
        if let Some(&d) = self.data.get(&v) {
            return Ok(d);
        }
        if let Some(&(w, k)) = self.wide.get(&v) {
            if let Some(&d) = self.vectors.get(&vec![v]) {
                return Ok(d);
            }
            let n = (self.f.ty(w).bits() / 32) as u8;
            let as_vec = self.cast(w, Ty::v(Scalar::I32, n));
            let e = self.emit(Op::Extract(k), Ty::I32, vec![as_vec]);
            self.vectors.insert(vec![v], e);
            return Ok(e);
        }
        // never written: undefined
        let i = Inst {
            op: Op::Undef,
            ty: Ty::I32,
            dst: Some(self.f.new_value(Ty::I32, Uniformity::Varying)),
            args: Vec::new(),
            origin: Origin::NONE,
        };
        let d = i.dst.expect("a result");
        self.entry.push(i);
        self.data.insert(v, d);
        Ok(d)
    }

    fn dword_as(&mut self, v: Value, ty: Ty) -> Result<V, Why> {
        let d = self.dword(v)?;
        Ok(self.cast(d, ty))
    }

    /// `n` dwords as one value of `ty` (`ty.bits() == 32 * n`).
    fn dwords_as(&mut self, vs: &[Value], ty: Ty) -> Result<V, Why> {
        if vs.len() == 1 {
            return self.dword_as(vs[0], ty);
        }
        if let Some(&(w, 0)) = self.wide.get(&vs[0])
            && self.f.ty(w).bits() == 32 * vs.len() as u32
            && vs.iter().enumerate().all(|(k, v)| self.wide.get(v) == Some(&(w, k as u8)))
        {
            return Ok(self.cast(w, ty));
        }
        if let Some(&vec) = self.vectors.get(vs) {
            return Ok(self.cast(vec, ty));
        }
        let mut parts = Vec::with_capacity(vs.len());
        for &v in vs {
            parts.push(self.dword_as(v, Ty::I32)?);
        }
        let vec = self.emit(Op::Vector, Ty::v(Scalar::I32, vs.len() as u8), parts);
        self.vectors.insert(vs.to_vec(), vec);
        Ok(self.cast(vec, ty))
    }

    /// Records `v` (of `n` dwords) as the new values of `values`.
    fn define(&mut self, values: &[Value], v: V) {
        let ty = self.f.ty(v);
        if values.len() == 1 && ty.bits() == 32 || ty == Ty::I1 {
            self.data.insert(values[0], v);
            self.f.map.values.insert(values[0].0, Piece { value: v, elem: 0 });
            return;
        }
        // dwords are extracted where they are read alone ([`Self::dword`])
        for (k, &x) in values.iter().enumerate() {
            self.data.remove(&x);
            self.wide.insert(x, (v, k as u8));
            self.f.map.values.insert(x.0, Piece { value: v, elem: k as u8 });
        }
    }

    // ---------------------------------------------------------------- lane booleans

    fn atom(&mut self, a: Atom) -> Result<V, Why> {
        match a {
            Atom::Lane(v) => self.lanebit.get(&v).copied().ok_or("a lane bit of a mask the lift did not see written"),
            Atom::Uniform(v) => {
                let d = self.dword(v)?;
                if self.f.ty(d) == Ty::I1 {
                    Ok(d)
                } else {
                    let z = self.k32(0);
                    let d = self.cast(d, Ty::I32);
                    Ok(self.emit(Op::ICmp(Cc::Ne), Ty::I1, vec![d, z]))
                }
            }
            Atom::Phi(v) => self.phi_bits.get(&v).copied().ok_or("a mask phi without its variable"),
            Atom::Opaque(lo, hi) => {
                let lo = self.dword_as(lo, Ty::I32)?;
                let hi = self.dword_as(hi, Ty::I32)?;
                Ok(self.lane_bit_of(lo, hi))
            }
            Atom::Constant(c) => {
                let lo = self.k32(c as u32);
                let hi = self.k32((c >> 32) as u32);
                Ok(self.lane_bit_of(lo, hi))
            }
            Atom::Quad(v) => {
                let b = self.mask_bit(v)?;
                Ok(self.emit(Op::QuadAny, Ty::I1, vec![b]))
            }
            // A kill's way on, as today's path has it: asked of the quad (some lane live,
            // helpers not) only in the block that kills, where the quad is together; true
            // everywhere else (a lane that got past the kill went on, and killed lanes of a
            // quad with a live lane run on as helpers until their export discards them).
            Atom::QuadLive(v) => {
                let at_kill = self.pixel
                    && self.def_block.get(&v) == Some(&self.cur_block)
                    && self.quad_whole.as_ref().is_some_and(|w| w.get(self.cur_block).copied().unwrap_or(false));
                let Some(&live) = self.st.masks.get(&v).filter(|_| at_kill) else {
                    return Ok(self.k1(true));
                };
                if !self.in_mask.insert(v) {
                    return Ok(self.k1(true));
                }
                let own = self.boolean(live);
                self.in_mask.remove(&v);
                let own = own?;
                let helper = self.emit(Op::IsHelper, Ty::I1, vec![]);
                let own = self.emit(Op::AndNot, Ty::I1, vec![own, helper]);
                Ok(self.emit(Op::QuadAny, Ty::I1, vec![own]))
            }
        }
    }

    /// The lane's bit of a mask value: as written by a VALU, as the lane form knows it,
    /// or read from its data.
    fn mask_bit(&mut self, v: Value) -> Result<V, Why> {
        if let Some(&b) = self.lanebit.get(&v) {
            return Ok(b);
        }
        if let Some(&b) = self.st.masks.get(&v)
            && self.in_mask.insert(v)
        {
            let r = self.boolean(b);
            self.in_mask.remove(&v);
            return r;
        }
        // (a mask whose lane boolean is made of whole-quad tests of itself: its data)
        let lo = self.dword_as(v, Ty::I32)?;
        let hi = match self.st.highs.iter().find(|&(_, &l)| l == v) {
            Some((&h, _)) => self.dword_as(h, Ty::I32)?,
            None => self.k32(0),
        };
        Ok(self.lane_bit_of(lo, hi))
    }

    /// The lane's bit of the 64-bit mask `hi:lo`, in 32-bit integers (as today's path:
    /// no 64-bit integer ops, which the container's feature flags would have to declare).
    /// A wave32 program's lanes are 0..32, so its bit is in `lo`.
    fn lane_bit_of(&mut self, lo: V, hi: V) -> V {
        let lane = self.lane_id();
        let w = if self.wave64 {
            let k = self.k32(32);
            let low = self.emit(Op::ICmp(Cc::Lt), Ty::I1, vec![lane, k]);
            self.emit(Op::Select, Ty::I32, vec![low, lo, hi])
        } else {
            lo
        };
        // (the shift is masked to 0..32: lane - 32 for the high half)
        let s = self.emit(Op::LShr, Ty::I32, vec![w, lane]);
        self.emit(Op::Trunc, Ty::I1, vec![s])
    }

    fn boolean(&mut self, b: Bool) -> Result<V, Why> {
        // post-order over the diagram without recursion (diagrams can be thousands deep)
        let mut stack = vec![(b, false)];
        while let Some((x, expanded)) = stack.pop() {
            if x == Bool::TRUE || x == Bool::FALSE || self.bools.contains_key(&x) {
                continue;
            }
            let (atom, lo, hi) = self.st.bools.node(x).ok_or("a lane boolean")?;
            if !expanded {
                stack.push((x, true));
                stack.push((lo, false));
                stack.push((hi, false));
                continue;
            }
            let a = self.atom(atom)?;
            let k = |l: &mut Self, y: Bool| -> V {
                if y == Bool::TRUE {
                    l.k1(true)
                } else if y == Bool::FALSE {
                    l.k1(false)
                } else {
                    l.bools[&y]
                }
            };
            let r = match (lo, hi) {
                (Bool::FALSE, Bool::TRUE) => a,
                (Bool::TRUE, Bool::FALSE) => self.emit(Op::Not, Ty::I1, vec![a]),
                (Bool::FALSE, h) => {
                    let h = k(self, h);
                    self.emit(Op::And, Ty::I1, vec![a, h])
                }
                (l, Bool::TRUE) => {
                    let l = k(self, l);
                    self.emit(Op::Or, Ty::I1, vec![a, l])
                }
                (l, Bool::FALSE) => {
                    let l = k(self, l);
                    self.emit(Op::AndNot, Ty::I1, vec![l, a])
                }
                (Bool::TRUE, h) => {
                    let h = k(self, h);
                    self.emit(Op::OrNot, Ty::I1, vec![h, a])
                }
                (l, h) => {
                    let l = k(self, l);
                    let h = k(self, h);
                    self.emit(Op::Select, Ty::I1, vec![a, h, l])
                }
            };
            self.bools.insert(x, r);
        }
        Ok(if b == Bool::TRUE {
            self.k1(true)
        } else if b == Bool::FALSE {
            self.k1(false)
        } else {
            self.bools[&b]
        })
    }

    /// The lane's bit of the mask an operand names.
    fn mask_operand(&mut self, inst: &larp_shader::ir::Inst, op: &Operand) -> Result<V, Why> {
        let Operand::Scalar { code, dwords } = *op else {
            return match *op {
                Operand::Const(128) => Ok(self.k1(false)),
                Operand::Const(193) => Ok(self.k1(true)),
                _ => Err("a lane mask operand that is not a register"),
            };
        };
        let lo = inst.read(Reg::S(code)).ok_or("an unread mask")?;
        if let Some(&b) = self.lanebit.get(&lo)
            && (dwords == 1 || self.st.highs.get(&inst.read(Reg::S(code + 1)).ok_or("an unread mask")?) == Some(&lo))
        {
            return Ok(b);
        }
        let hi = if dwords == 2 { Some(inst.read(Reg::S(code + 1)).ok_or("an unread mask")?) } else { None };
        let known = match self.st.mask_of(lo, hi) {
            Some(b) => Some(b),
            None => self.st.masks.get(&lo).copied().filter(|_| hi.is_none()),
        };
        match known {
            Some(b) => self.boolean(b),
            None => {
                // the lane's bit of the register as read
                let lo = self.dword_as(lo, Ty::I32)?;
                let hi = match hi {
                    Some(h) => self.dword_as(h, Ty::I32)?,
                    None => self.k32(0),
                };
                Ok(self.lane_bit_of(lo, hi))
            }
        }
    }

    // ---------------------------------------------------------------- operands

    fn regs(op: &Operand) -> Vec<Reg> {
        match *op {
            Operand::Scalar { code, dwords } => (0..dwords).map(|k| Reg::S(code + k)).collect(),
            Operand::Vector { reg, dwords } => (0..dwords).map(|k| Reg::V(reg.wrapping_add(k))).collect(),
            _ => Vec::new(),
        }
    }

    fn inline(&mut self, c: u8, ty: Ty) -> Result<V, Why> {
        let int: Option<i64> = match c {
            128..=192 => Some(i64::from(c) - 128),
            193..=208 => Some(192 - i64::from(c)),
            _ => None,
        };
        let fl: Option<f64> = match c {
            240 => Some(0.5),
            241 => Some(-0.5),
            242 => Some(1.0),
            243 => Some(-1.0),
            244 => Some(2.0),
            245 => Some(-2.0),
            246 => Some(4.0),
            247 => Some(-4.0),
            _ => None,
        };
        let bits: u64 = match (ty.scalar, int, fl, c) {
            (_, Some(i), _, _) => match ty.scalar {
                Scalar::I64 | Scalar::F64 => i as u64,
                Scalar::I16 | Scalar::F16 => (i as u64) & 0xFFFF,
                _ => (i as u64) & 0xFFFF_FFFF,
            },
            (Scalar::F32 | Scalar::I32, _, Some(f), _) => u64::from((f as f32).to_bits()),
            (Scalar::F64 | Scalar::I64, _, Some(f), _) => f.to_bits(),
            (Scalar::F32 | Scalar::I32, _, _, 248) => 0x3E22_F983,
            (Scalar::F64 | Scalar::I64, _, _, 248) => 0x3FC4_5F30_6DC9_C882,
            _ => return Err("a special or 16-bit inline constant"),
        };
        if ty.lanes != 1 {
            return Err("an inline constant as a vector");
        }
        let ty = if ty.scalar == Scalar::I1 { return Err("an inline constant as a lane bit") } else { ty };
        Ok(self.konst(ty, vec![bits]))
    }

    /// An operand as `ty` (no modifiers).
    fn src(&mut self, inst: &larp_shader::ir::Inst, op: &Operand, ty: Ty) -> Result<V, Why> {
        match *op {
            Operand::Scalar { code: 125, .. } => {
                let z = self.konst(Ty::s(if ty.bits() == 64 { Scalar::I64 } else { Scalar::I32 }), vec![0]);
                if ty.bits() == 64 || ty.bits() == 32 { Ok(self.cast(z, ty)) } else { Err("null as a narrow operand") }
            }
            Operand::Scalar { .. } | Operand::Vector { .. } => {
                let regs = Self::regs(op);
                let need = (ty.bits() as usize).div_ceil(32);
                if regs.len() < need || ty.bits() % 32 != 0 {
                    return Err("an operand narrower than its use");
                }
                let mut vs = Vec::with_capacity(need);
                let regs: Vec<Reg> = regs.into_iter().take(need).collect();
                if regs.iter().any(|&r| is_exec(r)) {
                    // EXEC as a number: the lanes running here (under the guard)
                    if !regs.iter().all(|&r| is_exec(r)) {
                        return Err("EXEC read as data with other registers");
                    }
                    let b = match self.cur_guard {
                        Some(g) => g,
                        None => self.k1(true),
                    };
                    let wty = if self.wave64 { Ty::I64 } else { Ty::I32 };
                    let m = self.emit(Op::Ballot, wty, vec![b]);
                    if !self.wave64 {
                        // a wave32 mask's high half is 0 (in 32-bit integers, as today's path)
                        let x = match (regs.len(), regs[0]) {
                            (2, _) => {
                                let z = self.k32(0);
                                self.emit(Op::Vector, Ty::v(Scalar::I32, 2), vec![m, z])
                            }
                            (_, Reg::S(c)) if c == EXEC => m,
                            _ => self.k32(0),
                        };
                        return Ok(self.cast(x, ty));
                    }
                    let x = match (regs.len(), regs[0]) {
                        (2, _) => m,
                        (_, Reg::S(c)) if c == EXEC => self.emit(Op::Trunc, Ty::I32, vec![m]),
                        _ => {
                            let k = self.k64(32);
                            let h = self.emit(Op::LShr, Ty::I64, vec![m, k]);
                            self.emit(Op::Trunc, Ty::I32, vec![h])
                        }
                    };
                    return Ok(self.cast(x, ty));
                }
                for r in regs {
                    vs.push(inst.read(r).ok_or("an unread operand")?);
                }
                self.dwords_as(&vs, ty)
            }
            Operand::Const(c) => self.inline(c, ty),
            Operand::Literal(x) => match ty.bits() {
                32 => Ok(self.konst(ty, vec![u64::from(x)])),
                _ => Err("a literal of a 64-bit operand"),
            },
            Operand::Attr { .. } => Err("an attribute operand"),
        }
    }

    fn src_k(&mut self, inst: &larp_shader::ir::Inst, srcs: &[Operand], k: usize, ty: Ty) -> Result<V, Why> {
        let op = srcs.get(k).ok_or("a missing operand")?;
        if let Some(sh) = self.dpp
            && k == 0
        {
            if ty.bits() != 32 {
                return Err("DPP on a wide operand");
            }
            let x = self.src(inst, op, Ty::I32)?;
            let z = self.k32(0);
            let s = self.emit(Op::Lanes(sh), Ty::I32, vec![x, z]);
            return Ok(self.cast(s, ty));
        }
        if let Some(sd) = self.sdwa
            && k < 2
            && sd.src_sel[k] < 6
        {
            if ty.bits() != 32 {
                return Err("SDWA on a wide operand");
            }
            let sel = sd.src_sel[k];
            let x = self.src(inst, op, Ty::I32)?;
            let (w, at) = if sel < 4 { (8, 8 * u32::from(sel)) } else { (16, 16 * u32::from(sel - 4)) };
            let (at, w) = (self.k32(at), self.k32(w));
            let x = self.emit(Op::Bfe { signed: sd.sext >> k & 1 != 0 }, Ty::I32, vec![x, at, w]);
            return Ok(self.cast(x, ty));
        }
        self.src(inst, op, ty)
    }

    /// Float source `k` with its abs/neg modifiers.
    fn fsrc(&mut self, inst: &larp_shader::ir::Inst, v: &Valu, k: usize, ty: Ty) -> Result<V, Why> {
        let mut x = self.src_k(inst, &v.src, k, ty)?;
        if v.abs >> k & 1 != 0 {
            x = self.emit(Op::FAbs, ty, vec![x]);
        }
        if v.neg >> k & 1 != 0 {
            x = self.emit(Op::FNeg, ty, vec![x]);
        }
        Ok(x)
    }

    fn isrc(&mut self, inst: &larp_shader::ir::Inst, v: &Valu, k: usize, ty: Ty) -> Result<V, Why> {
        if (v.abs | v.neg) >> k & 1 != 0 {
            return Err("an integer operand with float modifiers");
        }
        self.src_k(inst, &v.src, k, ty)
    }

    // ---------------------------------------------------------------- results

    /// Writes `x` to the destination registers `regs` of `inst`, under its guard for VGPRs.
    fn write(&mut self, inst: &larp_shader::ir::Inst, regs: &[Reg], x: V, guard: Option<V>) -> Result<(), Why> {
        let mut values = Vec::with_capacity(regs.len());
        for &r in regs {
            values.push(inst.write(r).ok_or("an unwritten destination")?);
        }
        let ty = self.f.ty(x);
        if ty.bits() != 32 * regs.len() as u32 {
            return Err("a result of another width than its registers");
        }
        for (k, v) in values.iter().enumerate() {
            self.f.map.results.insert(v.0, Piece { value: x, elem: k as u8 });
        }
        match guard {
            Some(g) if regs.iter().any(|r| matches!(r, Reg::V(_))) => {
                let n = regs.len() as u8;
                let as_vec = if n == 1 { self.cast(x, Ty::I32) } else { self.cast(x, Ty::v(Scalar::I32, n)) };
                for (k, (&r, &v)) in regs.iter().zip(&values).enumerate() {
                    let new = if n == 1 { as_vec } else { self.emit(Op::Extract(k as u8), Ty::I32, vec![as_vec]) };
                    let old = inst.read(r).ok_or("a guarded write without its old value")?;
                    let old = self.dword_as(old, Ty::I32)?;
                    let s = self.emit(Op::Select, Ty::I32, vec![g, new, old]);
                    self.data.insert(v, s);
                    self.wide.remove(&v);
                    self.f.map.values.insert(v.0, Piece { value: s, elem: 0 });
                }
                Ok(())
            }
            _ => {
                self.define(&values, x);
                Ok(())
            }
        }
    }

    fn write_op(&mut self, inst: &larp_shader::ir::Inst, op: &Option<Operand>, x: V, guard: Option<V>) -> Result<(), Why> {
        let op = op.as_ref().ok_or("no destination")?;
        let regs = Self::regs(op);
        if regs.iter().any(|&r| is_exec(r)) {
            return Err("a data write to EXEC");
        }
        if matches!(op, Operand::Scalar { code: 125, .. }) {
            return Ok(());
        }
        let x = match (self.dpp, *op) {
            (Some(sh), Operand::Vector { reg, dwords: 1 }) => {
                let w = self.emit(Op::DppWrites(sh), Ty::I1, vec![]);
                let old = inst.read(Reg::V(reg)).ok_or("an old value")?;
                let old = self.dword_as(old, Ty::I32)?;
                let x = self.cast(x, Ty::I32);
                self.emit(Op::Select, Ty::I32, vec![w, x, old])
            }
            _ => x,
        };
        let x = match self.sdwa {
            Some(sd) if sd.dst_sel < 6 => {
                let Operand::Vector { reg, dwords: 1 } = *op else {
                    return Err("an SDWA destination");
                };
                let r = self.cast(x, Ty::I32);
                let sel = sd.dst_sel;
                let (w, at) = if sel < 4 { (8u32, 8 * u32::from(sel)) } else { (16, 16 * u32::from(sel - 4)) };
                let (z, wk, atk) = (self.k32(0), self.k32(w), self.k32(at));
                let field = self.emit(Op::Bfe { signed: sd.dst_unused == 1 }, Ty::I32, vec![r, z, wk]);
                let placed = self.emit(Op::Shl, Ty::I32, vec![field, atk]);
                match sd.dst_unused {
                    2 => {
                        let old = inst.read(Reg::V(reg)).ok_or("an old value")?;
                        let old = self.dword_as(old, Ty::I32)?;
                        let keep = self.k32(!(((1u64 << w) - 1) as u32).rotate_left(at));
                        let kept = self.emit(Op::And, Ty::I32, vec![old, keep]);
                        let field = self.emit(Op::Bfe { signed: false }, Ty::I32, vec![r, z, wk]);
                        let placed = self.emit(Op::Shl, Ty::I32, vec![field, atk]);
                        self.emit(Op::Or, Ty::I32, vec![kept, placed])
                    }
                    _ => placed,
                }
            }
            _ => x,
        };
        self.write(inst, &regs, x, guard)
    }

    fn write_scc(&mut self, inst: &larp_shader::ir::Inst, c: V) {
        if let Some(v) = inst.write(Reg::Scc) {
            self.data.insert(v, c);
            self.f.map.values.insert(v.0, Piece { value: c, elem: 0 });
        }
    }

    /// A VALU-written lane mask: the lane's bit `bit` (before EXEC), its data a ballot
    /// where the lane form says that is exact.
    fn write_mask(&mut self, inst: &larp_shader::ir::Inst, op: &Operand, bit: V, guard: Option<V>) -> Result<(), Why> {
        let regs = Self::regs(op);
        if regs.is_empty() || matches!(op, Operand::Scalar { code: 125, .. }) {
            return Ok(());
        }
        let lo = inst.write(regs[0]).ok_or("an unwritten mask")?;
        for &r in &regs {
            if let Some(x) = inst.write(r) {
                self.lanebit.insert(x, bit);
            }
        }
        self.f.map.masks.insert(lo.0, bit);
        if regs.iter().any(|&r| is_exec(r)) {
            // v_cmpx: EXEC itself is the lane form's
            return Ok(());
        }
        let values: Vec<Value> = regs.iter().map(|&r| inst.write(r)).collect::<Option<_>>().ok_or("an unwritten mask")?;
        if !values.iter().any(|v| self.data_reads.contains(v)) {
            self.nodata.extend(values);
        } else if self.st.active.contains(&lo) {
            let b = match guard {
                Some(g) => self.emit(Op::And, Ty::I1, vec![g, bit]),
                None => bit,
            };
            let ty = if self.wave64 { Ty::I64 } else { Ty::I32 };
            let m = self.emit(Op::Ballot, ty, vec![b]);
            if values.len() == 2 && !self.wave64 {
                let z = self.k32(0);
                let v = self.emit(Op::Vector, Ty::v(Scalar::I32, 2), vec![m, z]);
                self.define(&values, v);
            } else if values.len() * 32 == ty.bits() as usize {
                self.define(&values, m);
            } else {
                return Err("a mask of another width than the wave");
            }
        } else {
            self.nodata.extend(values);
        }
        Ok(())
    }

    /// Scalar phis lanes reach by different ways: each edge also records its way, so the
    /// join can pick the wave's value ([`Op::ReadFirstWhere`]).
    fn classify_wave_phis(&mut self) {
        for b in 0..self.p.blocks.len() {
            let block = &self.p.blocks[b];
            for ph in &block.phis {
                if !self.scalar_phi(ph) || ph.args.iter().all(|&a| a == ph.args[0]) {
                    continue;
                }
                if block.preds.iter().any(|&p| self.divergent_edge(p, b)) {
                    let ord = self.f.new_var(Ty::I32, VarKind::Flag);
                    self.wave_phis.insert(ph.value, ord);
                }
            }
        }
    }

    /// A phi of a wave (scalar) register that holds data (not EXEC, not a lane mask).
    fn scalar_phi(&self, ph: &larp_shader::ir::Phi) -> bool {
        !matches!(ph.reg, Reg::V(_))
            && !is_exec(ph.reg)
            && !self.st.masks.contains_key(&ph.value)
            && !self.st.highs.contains_key(&ph.value)
            && !self.nodata.contains(&ph.value)
    }

    /// Whether lanes that come along `from` -> `to` are set apart from the others that
    /// reach `to` by a lane condition that is not the wave's (a non-uniform atom).
    fn divergent_edge(&self, from: usize, to: usize) -> bool {
        let uniform = |b: Bool| self.st.bools.support(b).into_iter().all(|a| matches!(a, Atom::Uniform(_) | Atom::Constant(0)));
        let edge = match self.st.exits[from] {
            LaneExit::Branch { when, .. } if !self.st.wide.contains(&from) => !uniform(when),
            _ => false,
        };
        let reach = self.st.reach.get(from).copied().unwrap_or(Bool::TRUE);
        let at = self.st.reach.get(to).copied().unwrap_or(Bool::TRUE);
        edge || reach != at && !uniform(reach)
    }

    // ---------------------------------------------------------------- instructions

    fn lift_block(&mut self, b: usize) -> Result<Option<V>, String> {
        self.cur_block = b;
        self.casts.clear();
        self.vectors.clear();
        self.halves.clear();
        self.bools.clear();
        let block = &self.p.blocks[b];
        // a divergent loop's header: one more iteration for the lanes here
        if let Some(&cnt) = self.loop_count.get(&b) {
            let g = self.inst(Op::VarGet(cnt), Ty::I32, vec![]);
            let gv = g.dst.expect("a result");
            self.code.push(g);
            let one = self.k32(1);
            let n = self.emit(Op::IAdd, Ty::I32, vec![gv, one]);
            let set = self.inst(Op::VarSet(cnt), Ty::VOID, vec![n]);
            self.code.push(set);
        }
        // its exit: the escaping scalars of the lanes that left last are the wave's
        let fix = self.loop_exit.get(&b).cloned();
        let last = match &fix {
            Some((cnt, values)) => {
                let g = self.inst(Op::VarGet(*cnt), Ty::I32, vec![]);
                let gv = g.dst.expect("a result");
                self.code.push(g);
                let m = self.emit(Op::WaveMax, Ty::I32, vec![gv]);
                let last = self.emit(Op::ICmp(Cc::Eq), Ty::I1, vec![gv, m]);
                for &v in values {
                    if let Ok(x) = self.dword(v) {
                        let ty = self.f.ty(x);
                        let w = self.emit(Op::ReadFirstWhere, ty, vec![last, x]);
                        self.data.insert(v, w);
                        self.wide.remove(&v);
                    }
                }
                Some(last)
            }
            None => None,
        };
        // phis
        for ph in &block.phis {
            if let Some(&var) = self.mask_vars.get(&ph.value).or(self.phi_vars.get(&ph.value)) {
                let _ = var;
            }
            if self.st.phi_masks.contains_key(&ph.value) {
                let var = *self.mask_vars.entry(ph.value).or_insert_with(|| self.f.new_var(Ty::I1, VarKind::Phi { block: b as u32 }));
                let i = self.inst(Op::VarGet(var), Ty::I1, vec![]);
                let d = i.dst.expect("a result");
                self.code.push(i);
                self.phi_bits.insert(ph.value, d);
            }
            let ty = if ph.reg == Reg::Scc { Ty::I1 } else { Ty::I32 };
            let var = *self.phi_vars.entry(ph.value).or_insert_with(|| self.f.new_var(ty, VarKind::Phi { block: b as u32 }));
            let i = self.inst(Op::VarGet(var), ty, vec![]);
            let d = i.dst.expect("a result");
            if let Some(dst) = i.dst {
                self.f.values[dst.0 as usize].uniformity =
                    if matches!(ph.reg, Reg::V(_)) { Uniformity::Varying } else { Uniformity::Uniform };
            }
            self.code.push(i);
            let d = match self.wave_phis.get(&ph.value).copied() {
                // a scalar through a divergent join: the wave's value is the one of the
                // way it took last, the arriving way latest in the code
                Some(ord) => {
                    if let Some(dst) = Some(d) {
                        self.f.values[dst.0 as usize].uniformity = Uniformity::Varying;
                    }
                    let o = self.inst(Op::VarGet(ord), Ty::I32, vec![]);
                    let ov = o.dst.expect("a result");
                    self.code.push(o);
                    let last = self.emit(Op::WaveMax, Ty::I32, vec![ov]);
                    let mine = self.emit(Op::ICmp(Cc::Eq), Ty::I1, vec![ov, last]);
                    self.emit(Op::ReadFirstWhere, ty, vec![mine, d])
                }
                None => d,
            };
            let d = match last {
                Some(last) if self.scalar_phi(ph) => self.emit(Op::ReadFirstWhere, ty, vec![last, d]),
                _ => d,
            };
            self.data.insert(ph.value, d);
            self.f.map.values.insert(ph.value.0, Piece { value: d, elem: 0 });
        }
        for (k, inst) in block.insts.iter().enumerate() {
            self.origin = Origin::new(b, k);
            self.cur_inst = k;
            let guard = self.st.guards.get(b).and_then(|g| g.get(k)).copied().flatten();
            let mark = self.code.len();
            let outs = self.out.len();
            let made = self.f.values.len();
            let r = match guard {
                Some(g) => self.boolean(g).and_then(|g| {
                    self.cur_guard = Some(g);
                    let r = self.one(inst, Some(g));
                    self.cur_guard = None;
                    r
                }),
                None => self.one(inst, None),
            };
            match r {
                Ok(()) => self.stats.lifted_insts += 1,
                Err(why) => {
                    if guard.is_some() && self.boolean(guard.expect("some")).is_err() {
                        return Err(format!("lanes: b{b}.{k}: a guard: {why}"));
                    }
                    self.code.truncate(mark);
                    self.out.truncate(outs);
                    // forget what the failed attempt made: its code is gone
                    let live = |v: &V| (v.0 as usize) < made;
                    self.casts.retain(|_, v| live(v));
                    self.vectors.retain(|_, v| live(v));
                    self.halves.retain(|_, v| live(v));
                    self.bools.retain(|_, v| live(v));
                    self.lanebit.retain(|_, v| live(v));
                    self.data.retain(|_, v| live(v));
                    self.wide.retain(|_, (v, _)| live(v));
                    self.machine(inst, why);
                }
            }
        }
        self.origin = Origin::new(b, block.insts.len());
        if self.pixel && self.st.exits[b] == LaneExit::End && !self.exported.get(b).copied().unwrap_or(false) {
            // a pixel lane that leaves without its final export was killed (today's path
            // discards it here)
            let t = self.k1(true);
            self.effect(Op::Kill, vec![t]);
        }
        let cond = match self.st.exits[b] {
            LaneExit::Branch { when, .. } => {
                let w = self.boolean(when).map_err(|e| format!("lanes: b{b}: branch: {e}"))?;
                Some(if self.st.wide.contains(&b) {
                    let any = self.st.wave_any.get(b).copied().flatten().unwrap_or(false);
                    self.emit(if any { Op::WaveAny } else { Op::WaveAll }, Ty::I1, vec![w])
                } else {
                    w
                })
            }
            _ => None,
        };
        Ok(cond)
    }

    /// An instruction as `Op::Machine`: every register dword it reads as an I32 arg (EXEC
    /// and masks without data left out), every one it writes an I32 result.
    fn machine(&mut self, inst: &larp_shader::ir::Inst, why: Why) {
        self.stats.machine_insts += 1;
        *self.machine_names.entry(inst.name()).or_default() += 1;
        *self.machine_reasons.entry(why).or_default() += 1;
        let mut args = Vec::new();
        for &(r, v) in &inst.reads {
            if is_exec(r) {
                continue;
            }
            if let Ok(d) = self.dword(v) {
                let d = if self.f.ty(d) == Ty::I1 { d } else { self.cast(d, Ty::I32) };
                args.push(d);
            }
        }
        let writes: Vec<(Reg, Value)> = inst.writes.iter().copied().filter(|&(r, _)| !is_exec(r)).collect();
        let n = writes.len() as u8;
        let ty = match n {
            0 => Ty::VOID,
            1 if writes[0].0 == Reg::Scc => Ty::I1,
            1 => Ty::I32,
            _ => Ty::v(Scalar::I32, n),
        };
        let i = self.inst(Op::Machine(Box::new(inst.machine.clone())), ty, args);
        let d = i.dst;
        self.code.push(i);
        if let Some(d) = d {
            if n == 1 {
                self.data.insert(writes[0].1, d);
            } else {
                for (k, &(r, v)) in writes.iter().enumerate() {
                    let e = self.emit(Op::Extract(k as u8), if r == Reg::Scc { Ty::I32 } else { Ty::I32 }, vec![d]);
                    let e = if r == Reg::Scc {
                        let z = self.k32(0);
                        self.emit(Op::ICmp(Cc::Ne), Ty::I1, vec![e, z])
                    } else {
                        e
                    };
                    self.data.insert(v, e);
                }
            }
        }
    }

    fn one(&mut self, inst: &larp_shader::ir::Inst, guard: Option<V>) -> Result<(), Why> {
        let name = inst.name();
        match &inst.fields {
            Fields::Sopp { imm } => self.sopp(name, *imm),
            Fields::Sop { dst, src, imm } => self.sop(inst, name, dst, src, *imm),
            Fields::Valu(v) => self.valu(inst, name, v, guard),
            Fields::Smem { data, base, offset, soffset, cache } => {
                let n = data.as_ref().map_or(0, |d| Self::regs(d).len());
                if n == 0 || !name.starts_with("s_load_") && !name.starts_with("s_buffer_load_") {
                    return match name {
                        "s_dcache_inv" | "s_gl1_inv" => {
                            self.effect(Op::Fence(name), vec![]);
                            Ok(())
                        }
                        _ => Err("a scalar memory op"),
                    };
                }
                let buffer = name.starts_with("s_buffer_");
                let b = if buffer { self.src(inst, base, Ty::v(Scalar::I32, 4))? } else { self.src(inst, base, Ty::I64)? };
                let so = self.src(inst, soffset, Ty::I32)?;
                let ty = if n == 1 { Ty::I32 } else { Ty::v(Scalar::I32, n as u8) };
                let x = self.emit(
                    Op::Load {
                        space: if buffer { Space::ScalarBuffer } else { Space::ScalarGlobal },
                        name,
                        addr: Addr { offset: *offset, idxen: false, offen: false },
                        format: None,
                        glc: cache.glc,
                        slc: cache.slc,
                        dlc: cache.dlc,
                    },
                    ty,
                    vec![b, so],
                );
                self.write_op(inst, data, x, None)
            }
            Fields::Buffer { data, addr, rsrc, soffset, offset, offen, idxen, format, lds, tfe, cache } => {
                if *lds || *tfe || name.contains("_lds") || name.contains("d16") && name.contains("atomic") {
                    return Err("a buffer op with lds/tfe/d16");
                }
                let desc = self.src(inst, rsrc, Ty::v(Scalar::I32, 4))?;
                let mut args = vec![desc];
                let na = usize::from(*idxen) + usize::from(*offen);
                let regs = Self::regs(addr);
                for r in regs.iter().take(na) {
                    let v = inst.read(*r).ok_or("an unread address")?;
                    args.push(self.dword_as(v, Ty::I32)?);
                }
                args.push(self.src(inst, soffset, Ty::I32)?);
                let a = Addr { offset: i32::from(*offset), idxen: *idxen, offen: *offen };
                let space = Space::Buffer;
                self.memory(inst, name, space, a, *format, *cache, data, args, guard)
            }
            Fields::Flat { dst, addr, data, saddr, offset, lds, cache } => {
                if *lds || name.contains("d16") {
                    return Err("a flat op with lds/d16");
                }
                let space = if name.starts_with("scratch_") {
                    Space::Scratch
                } else if name.starts_with("global_") {
                    Space::Global
                } else {
                    return Err("a flat-address op");
                };
                let mut args = Vec::new();
                match saddr {
                    Some(s @ Operand::Scalar { code, .. }) if *code != 125 && *code != 124 => {
                        args.push(self.src(inst, s, if space == Space::Global { Ty::I64 } else { Ty::I32 })?);
                        if let Some(a) = addr {
                            args.push(self.src(inst, a, Ty::I32)?);
                        }
                    }
                    _ => {
                        if let Some(a) = addr {
                            let ty = if space == Space::Global { Ty::I64 } else { Ty::I32 };
                            args.push(self.src(inst, a, ty)?);
                        }
                    }
                }
                let a = Addr { offset: i32::from(*offset), idxen: false, offen: false };
                if let Some(d) = data {
                    let n = Self::regs(d).len() as u8;
                    let ty = if n == 1 { Ty::I32 } else { Ty::v(Scalar::I32, n) };
                    args.push(self.src(inst, d, ty)?);
                }
                if name.contains("atomic") {
                    let op = atomic_op(name).ok_or("an atomic op")?;
                    let ret = cache.glc;
                    return self.effectful(inst, Op::Atomic { space, name, addr: a, op, ret }, args, dst.as_ref().filter(|_| ret), guard);
                }
                if name.contains("store") {
                    return self.effectful(
                        inst,
                        Op::Store { space, name, addr: a, format: None, glc: cache.glc, slc: cache.slc, dlc: cache.dlc },
                        args,
                        None,
                        guard,
                    );
                }
                if !name.contains("load") {
                    return Err("a flat op");
                }
                self.effectful(
                    inst,
                    Op::Load { space, name, addr: a, format: None, glc: cache.glc, slc: cache.slc, dlc: cache.dlc },
                    args,
                    dst.as_ref(),
                    guard,
                )
            }
            Fields::Ds { dst, addr, data, offset0, offset1, gds } => {
                if *gds {
                    return Err("GDS");
                }
                match name {
                    "ds_swizzle_b32" => {
                        // under a guard: inside `if (guard)`, so the lanes the swizzle sees
                        // active are EXEC's
                        let x = self.src(inst, data.first().or(addr.as_ref()).ok_or("an operand")?, Ty::I32)?;
                        let old = self.old_dst(inst, dst.as_ref())?;
                        let pattern = u16::from(*offset0) | u16::from(*offset1) << 8;
                        self.effectful(inst, Op::Lanes(LaneShuffle::Swizzle { pattern }), vec![x, old], dst.as_ref(), guard)
                    }
                    "ds_permute_b32" | "ds_bpermute_b32" => {
                        let a = self.src(inst, addr.as_ref().ok_or("an address")?, Ty::I32)?;
                        let x = self.src(inst, data.first().ok_or("data")?, Ty::I32)?;
                        let off = self.k32(u32::from(*offset0) | u32::from(*offset1) << 8);
                        let a = self.emit(Op::IAdd, Ty::I32, vec![a, off]);
                        let old = self.old_dst(inst, dst.as_ref())?;
                        let op = Op::Lanes(LaneShuffle::Permute { backward: name == "ds_bpermute_b32" });
                        self.effectful(inst, op, vec![x, a, old], dst.as_ref(), guard)
                    }
                    _ => {
                        let a = self.src(inst, addr.as_ref().ok_or("an address")?, Ty::I32)?;
                        let mut args = vec![a];
                        for d in data {
                            let n = Self::regs(d).len() as u8;
                            let ty = if n == 1 { Ty::I32 } else { Ty::v(Scalar::I32, n) };
                            args.push(self.src(inst, d, ty)?);
                        }
                        let addr = Addr { offset: i32::from(u16::from(*offset0) | u16::from(*offset1) << 8), idxen: false, offen: false };
                        let space = Space::Lds;
                        if name.starts_with("ds_read") || name.starts_with("ds_load") {
                            self.effectful(
                                inst,
                                Op::Load { space, name, addr, format: None, glc: false, slc: false, dlc: false },
                                args,
                                dst.as_ref(),
                                guard,
                            )
                        } else if name.starts_with("ds_write") || name.starts_with("ds_store") {
                            self.effectful(
                                inst,
                                Op::Store { space, name, addr, format: None, glc: false, slc: false, dlc: false },
                                args,
                                None,
                                guard,
                            )
                        } else if let Some(op) = atomic_op(name) {
                            let ret = name.contains("_rtn_");
                            self.effectful(inst, Op::Atomic { space, name, addr, op, ret }, args, dst.as_ref().filter(|_| ret), guard)
                        } else {
                            Err("an LDS op")
                        }
                    }
                }
            }
            Fields::Image { data, addr, rsrc, sampler, dmask, dim, unorm, r128, a16, d16, tfe, lwe, cache } => {
                if *tfe || *lwe || *r128 || *d16 && name.starts_with("image_atomic") {
                    return Err("an image op with d16/tfe/lwe/r128");
                }
                let rn = Self::regs(rsrc).len() as u8;
                let desc = self.src(inst, rsrc, Ty::v(Scalar::I32, rn))?;
                let mut args = vec![desc];
                if let Some(s) = sampler {
                    args.push(self.src(inst, s, Ty::v(Scalar::I32, 4))?);
                }
                for a in addr {
                    for r in Self::regs(a) {
                        let v = inst.read(r).ok_or("an unread address")?;
                        args.push(self.dword_as(v, Ty::I32)?);
                    }
                }
                let info = ImageInfo { dim: *dim, dmask: *dmask, unorm: *unorm, a16: *a16, d16: *d16, glc: cache.glc, slc: cache.slc, dlc: cache.dlc };
                let mode = sample_mode(name);
                let op = if name.starts_with("image_sample") {
                    Op::Sample { desc: DescRef::Dwords, samp: SampRef::Dwords, mode, info }
                } else if name.starts_with("image_gather4") {
                    Op::Gather { desc: DescRef::Dwords, samp: SampRef::Dwords, mode, info }
                } else if name.starts_with("image_load") {
                    Op::ImageLoad { desc: DescRef::Dwords, mip: name.contains("_mip"), info }
                } else if name.starts_with("image_store") {
                    let n = Self::regs(data).len() as u8;
                    let ty = if n == 1 { Ty::I32 } else { Ty::v(Scalar::I32, n) };
                    args.push(self.src(inst, data, ty)?);
                    return self.effectful(inst, Op::ImageStore { desc: DescRef::Dwords, mip: name.contains("_mip"), info }, args, None, guard);
                } else if name.starts_with("image_atomic") {
                    let op = atomic_op(name).ok_or("an image atomic")?;
                    let n = Self::regs(data).len() as u8;
                    let ty = if n == 1 { Ty::I32 } else { Ty::v(Scalar::I32, n) };
                    args.push(self.src(inst, data, ty)?);
                    let ret = cache.glc;
                    let d = Some(*data).filter(|_| ret);
                    return self.effectful(inst, Op::ImageAtomic { desc: DescRef::Dwords, op, ret, info }, args, d.as_ref(), guard);
                } else if name == "image_get_resinfo" || name == "image_get_lod" {
                    Op::Query { name, info }
                } else {
                    return Err("an image op");
                };
                self.effectful(inst, op, args, Some(data), guard)?;
                if *d16 && !name.starts_with("image_get") {
                    let comps = if name.starts_with("image_gather4") { 4 } else { dmask.count_ones() as usize };
                    self.d16_halves(inst, Some(data), comps, false)?;
                }
                Ok(())
            }
            Fields::Exp { target, src, compr, done, vm } => {
                let mut args = Vec::new();
                let mut en = 0u8;
                for (k, s) in src.iter().enumerate() {
                    match s {
                        Some(op) => {
                            en |= 1 << k;
                            args.push(self.src(inst, op, Ty::I32)?);
                        }
                        None => {
                            let u = self.undef(Ty::I32);
                            args.push(u);
                        }
                    }
                }
                let op = Op::Export { target: ExpTarget(*target), en, compr: *compr, done: *done, vm: *vm };
                if self.pixel
                    && let Some(g) = guard
                {
                    // the lanes outside a pixel's final export's EXEC are discarded (also at
                    // an export before it under the same EXEC), as today's path does
                    let (b, k) = (self.cur_block, self.cur_inst);
                    let blk = &self.p.blocks[b];
                    let same = self.st.guards[b][k];
                    let later_done = (k + 1..blk.insts.len()).any(|j| {
                        matches!(blk.insts[j].fields, Fields::Exp { done: true, .. }) && self.st.guards[b][j] == same
                    });
                    if *done || later_done {
                        let off = self.emit(Op::Not, Ty::I1, vec![g]);
                        self.effect(Op::Kill, vec![off]);
                    }
                }
                self.effectful(inst, op, args, None, guard)
            }
            Fields::Vintrp { dst, src, attr } => {
                let Operand::Attr { index, chan, .. } = *attr else {
                    return Err("an interpolation without an attribute");
                };
                let mode: &'static str = match name {
                    "v_interp_p1_f32" => "p1",
                    "v_interp_p2_f32" => "p2",
                    "v_interp_mov_f32" => "mov",
                    _ => return Err("an f16 interpolation"),
                };
                let mut args = Vec::new();
                match mode {
                    "mov" => {
                        if !matches!(src, Operand::Const(_) | Operand::Scalar { .. }) {
                            return Err("an interpolation source");
                        }
                    }
                    _ => {
                        args.push(self.src(inst, src, Ty::F32)?);
                        if mode == "p2" {
                            let old = self.old_dst(inst, Some(dst))?;
                            let old = self.cast(old, Ty::F32);
                            args.push(old);
                        }
                    }
                }
                let mode = if mode == "mov" {
                    match *src {
                        Operand::Const(c) | Operand::Scalar { code: c, .. } => match c & 3 {
                            0 => "p10",
                            1 => "p20",
                            _ => "p0",
                        },
                        _ => "p0",
                    }
                } else {
                    mode
                };
                let r = self.emit(Op::Interp { attr: index, chan, mode }, Ty::F32, args);
                self.write_op(inst, &Some(*dst), r, guard)
            }
        }
    }

    fn undef(&mut self, ty: Ty) -> V {
        let i = Inst { op: Op::Undef, ty, dst: Some(self.f.new_value(ty, Uniformity::Varying)), args: Vec::new(), origin: Origin::NONE };
        let d = i.dst.expect("a result");
        self.entry.push(i);
        d
    }

    /// The old value of a single-dword VGPR destination (what disabled or out-of-range
    /// lanes keep).
    fn old_dst(&mut self, inst: &larp_shader::ir::Inst, dst: Option<&Operand>) -> Result<V, Why> {
        let Some(Operand::Vector { reg, .. }) = dst else {
            return Err("a destination that is not a VGPR");
        };
        let old = inst.read(Reg::V(*reg)).ok_or("an old value")?;
        self.dword_as(old, Ty::I32)
    }

    #[allow(clippy::too_many_arguments)]
    fn memory(
        &mut self,
        inst: &larp_shader::ir::Inst,
        name: &'static str,
        space: Space,
        addr: Addr,
        format: Option<u8>,
        cache: larp_shader::gfx10::Cache,
        data: &Option<Operand>,
        mut args: Vec<V>,
        guard: Option<V>,
    ) -> Result<(), Why> {
        let (glc, slc, dlc) = (cache.glc, cache.slc, cache.dlc);
        if name.contains("atomic") {
            let op = atomic_op(name).ok_or("an atomic op")?;
            let d = data.as_ref().ok_or("atomic data")?;
            let n = Self::regs(d).len() as u8;
            let n_in = if op == AtomicOp::CmpSwap { n } else { n };
            let ty = if n_in == 1 { Ty::I32 } else { Ty::v(Scalar::I32, n_in) };
            args.push(self.src(inst, d, ty)?);
            let ret = glc;
            if ret && op == AtomicOp::CmpSwap {
                return Err("a returning compare-swap (half its data register is the result)");
            }
            return self.effectful(inst, Op::Atomic { space, name, addr, op, ret }, args, data.as_ref().filter(|_| ret), guard);
        }
        if name.contains("store") {
            let d = data.as_ref().ok_or("store data")?;
            let n = Self::regs(d).len() as u8;
            let ty = if n == 1 { Ty::I32 } else { Ty::v(Scalar::I32, n) };
            args.push(self.src(inst, d, ty)?);
            return self.effectful(inst, Op::Store { space, name, addr, format, glc, slc, dlc }, args, None, guard);
        }
        if !name.contains("load") {
            return Err("a buffer op");
        }
        self.effectful(inst, Op::Load { space, name, addr, format, glc, slc, dlc }, args, data.as_ref(), guard)?;
        if name.contains("d16") {
            let comps = match name.rsplit('_').next() {
                Some("x") => 1,
                Some("xy") => 2,
                Some("xyz") => 3,
                Some("xyzw") => 4,
                _ => return Err("a d16 load"),
            };
            self.d16_halves(inst, data.as_ref(), comps, name.contains("_hi_"))?;
        }
        Ok(())
    }

    /// After a d16 load of `comps` 16-bit components (two per dword, low first): a last
    /// half-filled dword keeps its register's other half (`hi`: the components fill high
    /// halves, one per dword, as `_d16_hi_` loads do).
    fn d16_halves(&mut self, inst: &larp_shader::ir::Inst, data: Option<&Operand>, comps: usize, hi: bool) -> Result<(), Why> {
        let regs = data.map(Self::regs).unwrap_or_default();
        let (last, keep) = if hi {
            if comps != 1 {
                return Err("a d16_hi load of several components");
            }
            (0, 0xFFFFu32)
        } else if comps % 2 == 1 {
            (comps / 2, 0xFFFF_0000)
        } else {
            return Ok(());
        };
        let r = *regs.get(last).ok_or("a d16 destination")?;
        let new = inst.write(r).ok_or("an unwritten destination")?;
        let old = inst.read(r).ok_or("an old value")?;
        let (newv, oldv) = (self.dword_as(new, Ty::I32)?, self.dword_as(old, Ty::I32)?);
        let (k, nk) = (self.k32(keep), self.k32(!keep));
        let a = self.emit(Op::And, Ty::I32, vec![oldv, k]);
        let b = self.emit(Op::And, Ty::I32, vec![newv, nk]);
        let m = self.emit(Op::Or, Ty::I32, vec![a, b]);
        self.data.insert(new, m);
        self.wide.remove(&new);
        self.f.map.values.insert(new.0, Piece { value: m, elem: 0 });
        Ok(())
    }

    /// An op with an effect (or a load), its result written to `dst`: at block level when
    /// unguarded, else inside `if (guard)` with the destination's old values through
    /// variables.
    fn effectful(
        &mut self,
        inst: &larp_shader::ir::Inst,
        op: Op,
        args: Vec<V>,
        dst: Option<&Operand>,
        guard: Option<V>,
    ) -> Result<(), Why> {
        let regs = dst.map(Self::regs).unwrap_or_default();
        if regs.iter().any(|r| !matches!(r, Reg::V(_))) {
            return Err("an effect with a scalar result");
        }
        let n = regs.len() as u8;
        let ty = match n {
            0 => Ty::VOID,
            1 => Ty::I32,
            _ => Ty::v(Scalar::I32, n),
        };
        // An image read (sample, gather, load, query) runs in every lane and its result is
        // merged under the guard, as the reference lowers it: under a branch the implicit
        // derivatives of a quad whose lanes split would be undefined.
        let read = matches!(op, Op::Sample { .. } | Op::Gather { .. } | Op::ImageLoad { .. } | Op::Query { .. });
        if guard.is_none() || read && !regs.is_empty() {
            let i = self.inst(op, ty, args);
            let d = i.dst;
            self.code.push(i);
            if let Some(d) = d {
                self.write(inst, &regs, d, guard)?;
            }
            return Ok(());
        }
        let g = guard.expect("guarded");
        // old values into variables, the op under the guard
        let mut vars = Vec::new();

        for &r in &regs {
            let old = inst.read(r).ok_or("a guarded write without its old value")?;
            let old = self.dword_as(old, Ty::I32)?;
            let var = self.f.new_var(Ty::I32, VarKind::Flag);
            let set = self.inst(Op::VarSet(var), Ty::VOID, vec![old]);
            self.code.push(set);
            vars.push(var);
        }
        let before = std::mem::take(&mut self.code);
        let i = self.inst(op, ty, args);
        let d = i.dst;
        self.code.push(i);
        if let Some(d) = d {
            for (k, &r) in regs.iter().enumerate() {
                if let Some(v) = inst.write(r) {
                    self.f.map.results.insert(v.0, Piece { value: d, elem: k as u8 });
                }
            }
        }
        if let Some(d) = d {
            for (k, &var) in vars.iter().enumerate() {
                let e = if n == 1 { d } else { self.emit(Op::Extract(k as u8), Ty::I32, vec![d]) };
                let set = self.inst(Op::VarSet(var), Ty::VOID, vec![e]);
                self.code.push(set);
            }
        }
        let then = std::mem::replace(&mut self.code, Vec::new());
        self.out.push(Region::Block(before));
        self.out.push(Region::If { cond: g, then: vec![Region::Block(then)], els: Vec::new() });
        // after the if: a fresh block; casts made inside the arm are not visible here
        self.casts.clear();
        self.vectors.clear();
        self.halves.clear();
        self.vectors.clear();
        for (&r, &var) in regs.iter().zip(&vars) {
            let v = inst.write(r).ok_or("an unwritten destination")?;
            let get = self.emit(Op::VarGet(var), Ty::I32, vec![]);
            self.data.insert(v, get);
            self.wide.remove(&v);
            self.f.map.values.insert(v.0, Piece { value: get, elem: 0 });
        }
        Ok(())
    }

    fn sopp(&mut self, name: &'static str, imm: u16) -> Result<(), Why> {
        match name {
            "s_barrier" => {
                self.effect(Op::Barrier, vec![]);
                Ok(())
            }
            "s_sendmsg" | "s_sendmsghalt" => {
                self.effect(Op::Message { name, imm }, vec![]);
                Ok(())
            }
            n if n.starts_with("s_cbranch") || n == "s_branch" || n.starts_with("s_endpgm") => Ok(()),
            "s_nop" | "s_setprio" | "s_sleep" | "s_icache_inv" | "s_code_end" | "s_inst_prefetch" | "s_clause"
            | "s_ttracedata" | "s_ttracedata_imm" | "s_waitcnt" | "s_waitcnt_depctr" => Ok(()),
            _ => Err("a program-control op"),
        }
    }

    // ---------------------------------------------------------------- scalar ALU

    fn sop(
        &mut self,
        inst: &larp_shader::ir::Inst,
        name: &'static str,
        dst: &Option<Operand>,
        src: &[Operand],
        imm: Option<u16>,
    ) -> Result<(), Why> {
        // EXEC and lane-mask bookkeeping: the lane form has it
        let writes_exec = inst.writes.iter().any(|&(r, _)| is_exec(r));
        let writes_mask = inst
            .writes
            .iter()
            .any(|&(r, v)| r != Reg::Scc && !is_exec(r) && (self.st.masks.contains_key(&v) || self.st.highs.contains_key(&v)));
        if writes_exec || writes_mask {
            return self.mask_bookkeeping(inst);
        }
        if name.starts_with("s_waitcnt") {
            return Ok(());
        }
        match name {
            // the vertex fetch call: its results are the program's inputs (as for today's
            // path); its return address is no data
            "s_swappc_b64" => {
                for &(_, v) in &inst.writes {
                    self.nodata.insert(v);
                }
                return Ok(());
            }
            // the code address, as today's path has it: the next instruction's offset
            "s_getpc_b64" => {
                let at = self.k32(inst.machine.offset as u32 + 4);
                let z = self.k32(0);
                let pair = self.emit(Op::Vector, Ty::v(Scalar::I32, 2), vec![at, z]);
                return self.write_op(inst, dst, pair, None);
            }
            "s_setreg_imm32_b32" | "s_setreg_b32" => {
                let mut args = Vec::new();
                for op in src {
                    args.push(self.src(inst, op, Ty::I32)?);
                }
                self.effect(Op::Message { name, imm: imm.unwrap_or(0) }, args);
                return Ok(());
            }
            "s_version" => return Ok(()),
            _ => {}
        }
        let wide = name.ends_with("_b64") || name.ends_with("_i64") || name.ends_with("_u64");
        let t = if wide { Ty::I64 } else { Ty::I32 };
        // copies
        if matches!(name, "s_mov_b32" | "s_mov_b64") {
            let s = src.first().ok_or("a source")?;
            let x = self.src(inst, s, t)?;
            return self.write_op(inst, dst, x, None);
        }
        if name == "s_movk_i32" {
            let k = self.k32(i32::from(imm.ok_or("an immediate")? as i16) as u32);
            return self.write_op(inst, dst, k, None);
        }
        let ksrc = |l: &mut Self| -> Result<V, Why> { Ok(l.k32(i32::from(imm.ok_or("an immediate")? as i16) as u32)) };
        let s = |l: &mut Self, k: usize, ty: Ty| l.src_k(inst, src, k, ty);
        let scc_ne0 = |l: &mut Self, r: V| {
            let ty = l.f.ty(r);
            let z = l.konst(ty, vec![0]);
            let c = l.emit(Op::ICmp(Cc::Ne), Ty::I1, vec![r, z]);
            l.write_scc(inst, c);
        };
        let scc_in = |l: &mut Self| -> Result<V, Why> {
            let v = inst.read(Reg::Scc).ok_or("an unread SCC")?;
            let d = l.dword(v)?;
            if l.f.ty(d) == Ty::I1 {
                Ok(d)
            } else {
                let z = l.k32(0);
                let d = l.cast(d, Ty::I32);
                Ok(l.emit(Op::ICmp(Cc::Ne), Ty::I1, vec![d, z]))
            }
        };
        let bin = |op: Op| -> Op { op };
        match name {
            "s_and_b32" | "s_and_b64" | "s_or_b32" | "s_or_b64" | "s_xor_b32" | "s_xor_b64" | "s_andn2_b32"
            | "s_andn2_b64" | "s_orn2_b32" | "s_orn2_b64" | "s_nand_b32" | "s_nand_b64" | "s_nor_b32" | "s_nor_b64"
            | "s_xnor_b32" | "s_xnor_b64" => {
                let op = match &name[2..name.len() - 4] {
                    "and" => Op::And,
                    "or" => Op::Or,
                    "xor" => Op::Xor,
                    "andn2" => Op::AndNot,
                    "orn2" => Op::OrNot,
                    "nand" => Op::Nand,
                    "nor" => Op::Nor,
                    _ => Op::Xnor,
                };
                let (a, b) = (s(self, 0, t)?, s(self, 1, t)?);
                let r = self.emit(bin(op), t, vec![a, b]);
                scc_ne0(self, r);
                self.write_op(inst, dst, r, None)
            }
            "s_not_b32" | "s_not_b64" => {
                let a = s(self, 0, t)?;
                let r = self.emit(Op::Not, t, vec![a]);
                scc_ne0(self, r);
                self.write_op(inst, dst, r, None)
            }
            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" | "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                let a = s(self, 0, t)?;
                let b = s(self, 1, Ty::I32)?;
                let m = self.k32(if wide { 63 } else { 31 });
                let b = self.emit(Op::And, Ty::I32, vec![b, m]);
                let b = if wide { self.emit(Op::Ext { signed: false }, Ty::I64, vec![b]) } else { b };
                let op = match &name[2..6] {
                    "lshl" => Op::Shl,
                    "lshr" => Op::LShr,
                    _ => Op::AShr,
                };
                let r = self.emit(op, t, vec![a, b]);
                scc_ne0(self, r);
                self.write_op(inst, dst, r, None)
            }
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let k = u32::from(name.as_bytes()[6] - b'0');
                let (a, b) = (s(self, 0, Ty::I32)?, s(self, 1, Ty::I32)?);
                let kk = self.k32(k);
                let sh = self.emit(Op::Shl, Ty::I32, vec![a, kk]);
                let r = self.emit(Op::IAdd, Ty::I32, vec![sh, b]);
                // SCC: unsigned overflow of the shift or the add
                let c = self.emit(Op::AddCarry, Ty::I1, vec![sh, b]);
                let back = self.emit(Op::LShr, Ty::I32, vec![sh, kk]);
                let lost = self.emit(Op::ICmp(Cc::Ne), Ty::I1, vec![back, a]);
                let scc = self.emit(Op::Or, Ty::I1, vec![c, lost]);
                self.write_scc(inst, scc);
                self.write_op(inst, dst, r, None)
            }
            "s_add_u32" | "s_sub_u32" | "s_addc_u32" | "s_subb_u32" => {
                let (a, b) = (s(self, 0, Ty::I32)?, s(self, 1, Ty::I32)?);
                let (r, c) = match name {
                    "s_add_u32" => (self.emit(Op::IAdd, Ty::I32, vec![a, b]), self.emit(Op::AddCarry, Ty::I1, vec![a, b])),
                    "s_sub_u32" => (self.emit(Op::ISub, Ty::I32, vec![a, b]), self.emit(Op::SubBorrow, Ty::I1, vec![a, b])),
                    "s_addc_u32" => {
                        let ci = scc_in(self)?;
                        (self.emit(Op::IAddC, Ty::I32, vec![a, b, ci]), self.emit(Op::AddCarry, Ty::I1, vec![a, b, ci]))
                    }
                    _ => {
                        let ci = scc_in(self)?;
                        (self.emit(Op::ISubB, Ty::I32, vec![a, b, ci]), self.emit(Op::SubBorrow, Ty::I1, vec![a, b, ci]))
                    }
                };
                self.write_scc(inst, c);
                self.write_op(inst, dst, r, None)
            }
            "s_add_i32" | "s_sub_i32" | "s_addk_i32" => {
                let (a, b) = if name == "s_addk_i32" {
                    let old = dst.as_ref().ok_or("a destination")?;
                    (self.src(inst, old, Ty::I32)?, ksrc(self)?)
                } else {
                    (s(self, 0, Ty::I32)?, s(self, 1, Ty::I32)?)
                };
                let sub = name == "s_sub_i32";
                let r = self.emit(if sub { Op::ISub } else { Op::IAdd }, Ty::I32, vec![a, b]);
                // signed overflow: add: (a^r)&(b^r) < 0; sub: (a^b)&(a^r) < 0
                let x1 = self.emit(Op::Xor, Ty::I32, vec![a, r]);
                let x2 = if sub { self.emit(Op::Xor, Ty::I32, vec![a, b]) } else { self.emit(Op::Xor, Ty::I32, vec![b, r]) };
                let both = self.emit(Op::And, Ty::I32, vec![x1, x2]);
                let z = self.k32(0);
                let o = self.emit(Op::ICmp(Cc::SLt), Ty::I1, vec![both, z]);
                self.write_scc(inst, o);
                self.write_op(inst, dst, r, None)
            }
            "s_mul_i32" | "s_mulk_i32" => {
                let (a, b) = if name == "s_mulk_i32" {
                    let old = dst.as_ref().ok_or("a destination")?;
                    (self.src(inst, old, Ty::I32)?, ksrc(self)?)
                } else {
                    (s(self, 0, Ty::I32)?, s(self, 1, Ty::I32)?)
                };
                let r = self.emit(Op::IMul { hi: false, signed: false }, Ty::I32, vec![a, b]);
                self.write_op(inst, dst, r, None)
            }
            "s_mul_hi_u32" | "s_mul_hi_i32" => {
                let (a, b) = (s(self, 0, Ty::I32)?, s(self, 1, Ty::I32)?);
                let r = self.emit(Op::IMul { hi: true, signed: name.ends_with("i32") }, Ty::I32, vec![a, b]);
                self.write_op(inst, dst, r, None)
            }
            "s_min_i32" | "s_min_u32" | "s_max_i32" | "s_max_u32" => {
                let (a, b) = (s(self, 0, Ty::I32)?, s(self, 1, Ty::I32)?);
                let signed = name.ends_with("i32");
                let max = name.starts_with("s_max");
                let r = self.emit(if max { Op::IMax { signed } } else { Op::IMin { signed } }, Ty::I32, vec![a, b]);
                // SCC: src0 was picked (a < b for min, a > b for max)
                let cc = match (max, signed) {
                    (false, true) => Cc::SLt,
                    (false, false) => Cc::Lt,
                    (true, true) => Cc::SGt,
                    (true, false) => Cc::Gt,
                };
                let c = self.emit(Op::ICmp(cc), Ty::I1, vec![a, b]);
                self.write_scc(inst, c);
                self.write_op(inst, dst, r, None)
            }
            "s_abs_i32" => {
                let a = s(self, 0, Ty::I32)?;
                let r = self.emit(Op::IAbs, Ty::I32, vec![a]);
                scc_ne0(self, r);
                self.write_op(inst, dst, r, None)
            }
            "s_cselect_b32" | "s_cselect_b64" => {
                let c = scc_in(self)?;
                let (a, b) = (s(self, 0, t)?, s(self, 1, t)?);
                let r = self.emit(Op::Select, t, vec![c, a, b]);
                self.write_op(inst, dst, r, None)
            }
            "s_cmov_b32" | "s_cmov_b64" | "s_cmovk_i32" => {
                let c = scc_in(self)?;
                let a = if name == "s_cmovk_i32" { ksrc(self)? } else { s(self, 0, t)? };
                let old = self.src(inst, dst.as_ref().ok_or("a destination")?, t)?;
                let r = self.emit(Op::Select, t, vec![c, a, old]);
                self.write_op(inst, dst, r, None)
            }
            n if n.starts_with("s_cmp_") || n.starts_with("s_cmpk_") => {
                let k = n.starts_with("s_cmpk_");
                let rest = &n[if k { 7 } else { 6 }..];
                let (cond, ty) = rest.split_once('_').ok_or("a compare")?;
                let t = if ty.ends_with("64") { Ty::I64 } else { Ty::I32 };
                let signed = ty.starts_with('i');
                let cc = int_cc(cond, signed).ok_or("a compare")?;
                let (a, b) = if k {
                    let a = s(self, 0, Ty::I32)?;
                    let b = if signed { ksrc(self)? } else { self.k32(u32::from(imm.ok_or("an immediate")?)) };
                    (a, b)
                } else {
                    (s(self, 0, t)?, s(self, 1, t)?)
                };
                let c = self.emit(Op::ICmp(cc), Ty::I1, vec![a, b]);
                self.write_scc(inst, c);
                Ok(())
            }
            "s_bitcmp0_b32" | "s_bitcmp1_b32" | "s_bitcmp0_b64" | "s_bitcmp1_b64" => {
                let a = s(self, 0, t)?;
                let b = s(self, 1, Ty::I32)?;
                let m = self.k32(if wide { 63 } else { 31 });
                let b = self.emit(Op::And, Ty::I32, vec![b, m]);
                let b = if wide { self.emit(Op::Ext { signed: false }, Ty::I64, vec![b]) } else { b };
                let sh = self.emit(Op::LShr, t, vec![a, b]);
                let bit = self.emit(Op::Trunc, Ty::I1, vec![sh]);
                let c = if name.contains("cmp0") { self.emit(Op::Not, Ty::I1, vec![bit]) } else { bit };
                self.write_scc(inst, c);
                Ok(())
            }
            "s_bfe_u32" | "s_bfe_i32" | "s_bfe_u64" | "s_bfe_i64" => {
                let a = s(self, 0, t)?;
                let b = s(self, 1, Ty::I32)?;
                let k16 = self.k32(16);
                let mask = self.k32(0x7F);
                let off_m = self.k32(if wide { 63 } else { 31 });
                let off = self.emit(Op::And, Ty::I32, vec![b, off_m]);
                let w = self.emit(Op::LShr, Ty::I32, vec![b, k16]);
                let w = self.emit(Op::And, Ty::I32, vec![w, mask]);
                let r = self.emit(Op::Bfe { signed: name.contains("_i") }, t, vec![a, off, w]);
                scc_ne0(self, r);
                self.write_op(inst, dst, r, None)
            }
            "s_bfm_b32" | "s_bfm_b64" => {
                let (a, b) = (s(self, 0, Ty::I32)?, s(self, 1, Ty::I32)?);
                let r = self.emit(Op::Bfm, t, vec![a, b]);
                self.write_op(inst, dst, r, None)
            }
            "s_bcnt1_i32_b32" | "s_bcnt1_i32_b64" | "s_bcnt0_i32_b32" | "s_bcnt0_i32_b64" => {
                let st = if name.ends_with("b64") { Ty::I64 } else { Ty::I32 };
                let mut a = s(self, 0, st)?;
                if name.contains("bcnt0") {
                    a = self.emit(Op::Not, st, vec![a]);
                }
                let r = self.emit(Op::BitCount, Ty::I32, vec![a]);
                scc_ne0(self, r);
                self.write_op(inst, dst, r, None)
            }
            "s_ff1_i32_b32" | "s_ff1_i32_b64" | "s_flbit_i32_b32" | "s_flbit_i32_b64" | "s_flbit_i32" | "s_flbit_i32_i64" => {
                let st = if name.ends_with("64") { Ty::I64 } else { Ty::I32 };
                let a = s(self, 0, st)?;
                let msb = name.contains("flbit");
                let signed = name == "s_flbit_i32" || name == "s_flbit_i32_i64";
                let r = self.emit(Op::FirstBit { msb, signed }, Ty::I32, vec![a]);
                self.write_op(inst, dst, r, None)
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let b = s(self, 0, Ty::I32)?;
                let old = self.src(inst, dst.as_ref().ok_or("a destination")?, Ty::I32)?;
                let (m, one) = (self.k32(31), self.k32(1));
                let b = self.emit(Op::And, Ty::I32, vec![b, m]);
                let bit = self.emit(Op::Shl, Ty::I32, vec![one, b]);
                let r = if name == "s_bitset1_b32" { self.emit(Op::Or, Ty::I32, vec![old, bit]) } else { self.emit(Op::AndNot, Ty::I32, vec![old, bit]) };
                self.write_op(inst, dst, r, None)
            }
            "s_brev_b32" | "s_brev_b64" => {
                let a = s(self, 0, t)?;
                let r = self.emit(Op::BitRev, t, vec![a]);
                self.write_op(inst, dst, r, None)
            }
            "s_sext_i32_i8" | "s_sext_i32_i16" => {
                let a = s(self, 0, Ty::I32)?;
                let z = self.k32(0);
                let w = self.k32(if name.ends_with("i8") { 8 } else { 16 });
                let r = self.emit(Op::Bfe { signed: true }, Ty::I32, vec![a, z, w]);
                self.write_op(inst, dst, r, None)
            }
            "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hh_b32_b16" => {
                let (a, b) = (s(self, 0, Ty::I32)?, s(self, 1, Ty::I32)?);
                let (k16, m) = (self.k32(16), self.k32(0xFFFF));
                let lo = if name == "s_pack_hh_b32_b16" { self.emit(Op::LShr, Ty::I32, vec![a, k16]) } else { self.emit(Op::And, Ty::I32, vec![a, m]) };
                let hi = if name == "s_pack_ll_b32_b16" {
                    self.emit(Op::Shl, Ty::I32, vec![b, k16])
                } else {
                    let mh = self.k32(0xFFFF_0000);
                    self.emit(Op::And, Ty::I32, vec![b, mh])
                };
                let r = self.emit(Op::Or, Ty::I32, vec![lo, hi]);
                self.write_op(inst, dst, r, None)
            }
            _ => Err("a scalar ALU op"),
        }
    }

    /// An instruction that moves EXEC or lane masks: no code. Written masks keep their lane
    /// bits (the lane form's); their data is a ballot where exact; SCC is "some lane has
    /// it" where the lane form says so.
    fn mask_bookkeeping(&mut self, inst: &larp_shader::ir::Inst) -> Result<(), Why> {
        let mut pending = Vec::new();
        for &(r, v) in &inst.writes {
            if is_exec(r) {
                continue;
            }
            if r == Reg::Scc {
                let b = self.st.scc_some.get(&v).copied().ok_or("an SCC of a mask op the lane form does not know")?;
                pending.push((v, Some(b), true));
                continue;
            }
            if self.st.highs.contains_key(&v) {
                continue;
            }
            let b = self.st.masks.get(&v).copied();
            pending.push((v, b, false));
        }
        for (v, b, scc) in pending {
            let Some(b) = b else {
                self.nodata.insert(v);
                continue;
            };
            let bit = self.boolean(b)?;
            if scc {
                let any = self.emit(Op::WaveAny, Ty::I1, vec![bit]);
                self.data.insert(v, any);
                continue;
            }
            self.lanebit.insert(v, bit);
            self.f.map.masks.insert(v.0, bit);
            let hi = self.st.highs.iter().find(|&(_, &lo)| lo == v).map(|(&h, _)| h);
            let read = self.data_reads.contains(&v) || hi.is_some_and(|h| self.data_reads.contains(&h));
            if read && self.st.active.contains(&v) {
                let ty = if self.wave64 { Ty::I64 } else { Ty::I32 };
                let m = self.emit(Op::Ballot, ty, vec![bit]);
                match hi {
                    Some(h) if self.wave64 => self.define(&[v, h], m),
                    _ if !self.wave64 => self.define(&[v], m),
                    _ => self.nodata.insert(v).then_some(()).map_or((), |_| ()),
                }
            } else {
                self.nodata.insert(v);
                if let Some(h) = hi {
                    self.nodata.insert(h);
                }
            }
        }
        Ok(())
    }

    // ---------------------------------------------------------------- vector ALU

    /// Half `high` of a source as f16 (or i16), with abs/neg for floats.
    fn half_src(&mut self, inst: &larp_shader::ir::Inst, v: &Valu, k: usize, high: bool, neg: bool, ty: Ty) -> Result<V, Why> {
        let op = v.src.get(k).ok_or("a missing operand")?;
        let x = match *op {
            Operand::Const(c @ 240..=248) => {
                let bits = [0x3800u64, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118][usize::from(c - 240)];
                self.konst(Ty::I16, vec![bits])
            }
            Operand::Literal(x) => self.konst(Ty::I16, vec![u64::from(x & 0xFFFF)]),
            _ => {
                let d = self.src(inst, op, Ty::I32)?;
                if let Some(&x) = self.halves.get(&(d, high)) {
                    x
                } else {
                let d0 = d;
                let d = if high {
                    let k16 = self.k32(16);
                    self.emit(Op::LShr, Ty::I32, vec![d, k16])
                } else {
                    d
                };
                let t = self.emit(Op::Trunc, Ty::I16, vec![d]);
                self.halves.insert((d0, high), t);
                t
                }
            }
        };
        let mut x = self.cast(x, ty);
        if ty == Ty::F16 {
            if v.abs >> k & 1 != 0 {
                x = self.emit(Op::FAbs, ty, vec![x]);
            }
            if neg {
                x = self.emit(Op::FNeg, ty, vec![x]);
            }
        } else if neg || v.abs >> k & 1 != 0 {
            return Err("an integer operand with float modifiers");
        }
        Ok(x)
    }

    /// A 16-bit result into half of its VGPR (op_sel bit 3: the high half); GFX10 keeps
    /// the other half.
    fn write_half(&mut self, inst: &larp_shader::ir::Inst, v: &Valu, r: V, guard: Option<V>) -> Result<(), Why> {
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let old = inst.read(Reg::V(reg)).ok_or("an old value")?;
        let old = self.dword_as(old, Ty::I32)?;
        let bits = self.cast(r, Ty::I16);
        let bits = self.emit(Op::Ext { signed: false }, Ty::I32, vec![bits]);
        let high = v.opsel >> 3 & 1 != 0;
        let (keep, sh) = if high { (0xFFFFu32, 16) } else { (0xFFFF_0000, 0) };
        let keep = self.k32(keep);
        let kept = self.emit(Op::And, Ty::I32, vec![old, keep]);
        let bits = if sh != 0 {
            let k = self.k32(sh);
            self.emit(Op::Shl, Ty::I32, vec![bits, k])
        } else {
            bits
        };
        let x = self.emit(Op::Or, Ty::I32, vec![kept, bits]);
        self.write_op(inst, &v.dst, x, guard)
    }

    fn half(&mut self, inst: &larp_shader::ir::Inst, name: &'static str, v: &Valu, guard: Option<V>) -> Result<(), Why> {
        let h = Ty::F16;
        let sel = |k: usize| v.opsel >> k & 1 != 0;
        macro_rules! hf {
            ($k:expr) => {
                self.half_src(inst, v, $k, sel($k), v.neg >> $k & 1 != 0, h)?
            };
        }
        let clamp = |l: &mut Self, r: V| if v.clamp { l.emit(Op::Clamp, l.f.ty(r), vec![r]) } else { r };
        match name {
            "v_cvt_f32_f16" => {
                let a = hf!(0);
                let r = self.emit(Op::FCvt { round: Round::Nearest }, Ty::F32, vec![a]);
                let r = clamp(self, r);
                self.write_op(inst, &v.dst, r, guard)
            }
            "v_cvt_f16_f32" => {
                if v.opsel & 7 != 0 {
                    return Err("op_sel on an f32 source");
                }
                let a = self.fsrc(inst, v, 0, Ty::F32)?;
                let r = self.emit(Op::FCvt { round: Round::Nearest }, h, vec![a]);
                let r = clamp(self, r);
                self.write_half(inst, v, r, guard)
            }
            "v_add_f16" | "v_sub_f16" | "v_subrev_f16" | "v_mul_f16" | "v_min_f16" | "v_max_f16" | "v_ldexp_f16" => {
                let a = hf!(0);
                if name == "v_ldexp_f16" {
                    let b = self.isrc(inst, v, 1, Ty::I32)?;
                    let r = self.emit(Op::Ldexp, h, vec![a, b]);
                    let r = clamp(self, r);
                    return self.write_half(inst, v, r, guard);
                }
                let b = hf!(1);
                let (op, a, b) = match name {
                    "v_add_f16" => (Op::FAdd, a, b),
                    "v_sub_f16" => (Op::FSub, a, b),
                    "v_subrev_f16" => (Op::FSub, b, a),
                    "v_mul_f16" => (Op::FMul, a, b),
                    "v_min_f16" => (Op::FMin { ieee: true }, a, b),
                    _ => (Op::FMax { ieee: true }, a, b),
                };
                let r = self.emit(op, h, vec![a, b]);
                let r = clamp(self, r);
                self.write_half(inst, v, r, guard)
            }
            "v_fma_f16" | "v_mad_f16" | "v_med3_f16" | "v_min3_f16" | "v_max3_f16" | "v_fmac_f16" | "v_mac_f16" => {
                let (a, b) = (hf!(0), hf!(1));
                let c = if name == "v_fmac_f16" || name == "v_mac_f16" {
                    let Some(Operand::Vector { reg, .. }) = v.dst else { return Err("a destination") };
                    let old = inst.read(Reg::V(reg)).ok_or("an old value")?;
                    let old = self.dword_as(old, Ty::I32)?;
                    let t = self.emit(Op::Trunc, Ty::I16, vec![old]);
                    self.cast(t, h)
                } else {
                    hf!(2)
                };
                let r = match name {
                    "v_fma_f16" | "v_fmac_f16" => self.emit(Op::Fma, h, vec![a, b, c]),
                    "v_mad_f16" | "v_mac_f16" => self.emit(Op::FMad, h, vec![a, b, c]),
                    "v_med3_f16" => self.emit(Op::FMed3 { ieee: true }, h, vec![a, b, c]),
                    "v_min3_f16" => {
                        let t = self.emit(Op::FMin { ieee: true }, h, vec![a, b]);
                        self.emit(Op::FMin { ieee: true }, h, vec![t, c])
                    }
                    _ => {
                        let t = self.emit(Op::FMax { ieee: true }, h, vec![a, b]);
                        self.emit(Op::FMax { ieee: true }, h, vec![t, c])
                    }
                };
                let r = clamp(self, r);
                self.write_half(inst, v, r, guard)
            }
            "v_rcp_f16" | "v_rsq_f16" | "v_sqrt_f16" | "v_exp_f16" | "v_log_f16" | "v_sin_f16" | "v_cos_f16"
            | "v_fract_f16" | "v_trunc_f16" | "v_floor_f16" | "v_ceil_f16" | "v_rndne_f16" => {
                let a = hf!(0);
                let op = match name {
                    "v_rcp_f16" => Op::Rcp,
                    "v_rsq_f16" => Op::Rsq,
                    "v_sqrt_f16" => Op::Sqrt,
                    "v_exp_f16" => Op::Exp2,
                    "v_log_f16" => Op::Log2,
                    "v_sin_f16" => Op::Sin,
                    "v_cos_f16" => Op::Cos,
                    "v_fract_f16" => Op::Frac,
                    "v_trunc_f16" => Op::FRound(Round::Zero),
                    "v_floor_f16" => Op::FRound(Round::Down),
                    "v_ceil_f16" => Op::FRound(Round::Up),
                    _ => Op::FRound(Round::Nearest),
                };
                let r = self.emit(op, h, vec![a]);
                let r = clamp(self, r);
                self.write_half(inst, v, r, guard)
            }
            "v_lshrrev_b16" | "v_lshlrev_b16" | "v_ashrrev_i16" | "v_add_nc_u16" | "v_sub_nc_u16" | "v_subrev_nc_u16"
            | "v_mul_lo_u16" | "v_min_u16" | "v_max_u16" | "v_min_i16" | "v_max_i16" | "v_add_u16" | "v_sub_u16" => {
                if v.clamp {
                    return Err("a clamped 16-bit integer op");
                }
                let i16 = Ty::I16;
                let a = self.half_src(inst, v, 0, sel(0), false, i16)?;
                let b = self.half_src(inst, v, 1, sel(1), false, i16)?;
                let shift = |l: &mut Self, x: V, by: V, op: Op| {
                    let m = l.konst(i16, vec![15]);
                    let by = l.emit(Op::And, i16, vec![by, m]);
                    l.emit(op, i16, vec![x, by])
                };
                let r = match name {
                    "v_lshrrev_b16" => shift(self, b, a, Op::LShr),
                    "v_lshlrev_b16" => shift(self, b, a, Op::Shl),
                    "v_ashrrev_i16" => shift(self, b, a, Op::AShr),
                    "v_add_nc_u16" | "v_add_u16" => self.emit(Op::IAdd, i16, vec![a, b]),
                    "v_sub_nc_u16" | "v_sub_u16" => self.emit(Op::ISub, i16, vec![a, b]),
                    "v_subrev_nc_u16" => self.emit(Op::ISub, i16, vec![b, a]),
                    "v_mul_lo_u16" => self.emit(Op::IMul { hi: false, signed: false }, i16, vec![a, b]),
                    "v_min_u16" => self.emit(Op::IMin { signed: false }, i16, vec![a, b]),
                    "v_max_u16" => self.emit(Op::IMax { signed: false }, i16, vec![a, b]),
                    "v_min_i16" => self.emit(Op::IMin { signed: true }, i16, vec![a, b]),
                    _ => self.emit(Op::IMax { signed: true }, i16, vec![a, b]),
                };
                self.write_half(inst, v, r, guard)
            }
            "v_pack_b32_f16" => {
                let (a, b) = (hf!(0), hf!(1));
                let r = self.emit(Op::Vector, Ty::v(Scalar::F16, 2), vec![a, b]);
                let r = self.cast(r, Ty::I32);
                self.write_op(inst, &v.dst, r, guard)
            }
            _ => Err("a 16-bit op"),
        }
    }

    /// `v_fma_mix_f32` / `v_fma_mixlo_f16` / `v_fma_mixhi_f16`: each source an f32, or with
    /// op_sel_hi an f16 half (op_sel: the high one) widened exactly; one fused rounding to
    /// the result type.
    fn fma_mix(&mut self, inst: &larp_shader::ir::Inst, name: &'static str, v: &Valu, guard: Option<V>) -> Result<(), Why> {
        if v.omod != 0 {
            return Err("an output modifier");
        }
        let mut args = Vec::new();
        for k in 0..3 {
            let x = if v.opsel_hi >> k & 1 != 0 {
                let h = self.half_src(inst, v, k, v.opsel >> k & 1 != 0, false, Ty::F16)?;
                let mut x = self.emit(Op::FCvt { round: Round::Nearest }, Ty::F32, vec![h]);
                if v.neg >> k & 1 != 0 {
                    x = self.emit(Op::FNeg, Ty::F32, vec![x]);
                }
                x
            } else {
                self.fsrc(inst, v, k, Ty::F32)?
            };
            args.push(x);
        }
        match name {
            "v_fma_mix_f32" => {
                let mut r = self.emit(Op::Fma, Ty::F32, args);
                if v.clamp {
                    r = self.emit(Op::Clamp, Ty::F32, vec![r]);
                }
                self.write_op(inst, &v.dst, r, guard)
            }
            "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                let mut r = self.emit(Op::Fma, Ty::F16, args);
                if v.clamp {
                    r = self.emit(Op::Clamp, Ty::F16, vec![r]);
                }
                let mut w = v.clone();
                w.opsel = if name == "v_fma_mixhi_f16" { 8 } else { 0 };
                self.write_half(inst, &w, r, guard)
            }
            _ => Err("an fma_mix op"),
        }
    }

    /// The VOP3-encoded 16-bit interpolations: `p1ll`/`p1lv` give an f32, `p2` an f16
    /// into half of its VGPR (op_sel bit 3). The attribute operand names the input and its
    /// half; the other sources are the barycentric and the first step's value.
    fn interp16(&mut self, inst: &larp_shader::ir::Inst, name: &'static str, v: &Valu, guard: Option<V>) -> Result<(), Why> {
        let mut attr = None;
        let mut args = Vec::new();
        for (k, op) in v.src.iter().enumerate() {
            match *op {
                Operand::Attr { index, chan, high } => attr = Some((index, chan, high)),
                _ => args.push(self.fsrc(inst, v, k, Ty::F32)?),
            }
        }
        let (index, chan, high) = attr.ok_or("an interpolation without an attribute")?;
        let mode: &'static str = match (name, high) {
            ("v_interp_p1ll_f16", false) => "p1ll_f16",
            ("v_interp_p1ll_f16", true) => "p1ll_f16_hi",
            ("v_interp_p1lv_f16", false) => "p1lv_f16",
            ("v_interp_p1lv_f16", true) => "p1lv_f16_hi",
            ("v_interp_p2_f16", false) => "p2_f16",
            ("v_interp_p2_f16", true) => "p2_f16_hi",
            _ => return Err("an interpolation op"),
        };
        if name == "v_interp_p2_f16" {
            let mut r = self.emit(Op::Interp { attr: index, chan, mode }, Ty::F32, args);
            if v.omod != 0 {
                let k = self.kf32([1.0f32, 2.0, 4.0, 0.5][usize::from(v.omod & 3)]);
                r = self.emit(Op::FMul, Ty::F32, vec![r, k]);
            }
            if v.clamp {
                r = self.emit(Op::Clamp, Ty::F32, vec![r]);
            }
            let h = self.emit(Op::FCvt { round: Round::Nearest }, Ty::F16, vec![r]);
            return self.write_half(inst, v, h, guard);
        }
        if v.omod != 0 || v.clamp {
            return Err("an output modifier on an interpolation");
        }
        let r = self.emit(Op::Interp { attr: index, chan, mode }, Ty::F32, args);
        self.write_op(inst, &v.dst, r, guard)
    }

    /// VOP3P: two 16-bit lanes; source halves by op_sel (low lane) and op_sel_hi (high
    /// lane), negation by neg_lo/neg_hi.
    fn packed(&mut self, inst: &larp_shader::ir::Inst, name: &'static str, v: &Valu, guard: Option<V>) -> Result<(), Why> {
        let (n, op, float): (usize, Op, bool) = match name {
            "v_pk_add_f16" => (2, Op::FAdd, true),
            "v_pk_mul_f16" => (2, Op::FMul, true),
            "v_pk_min_f16" => (2, Op::FMin { ieee: true }, true),
            "v_pk_max_f16" => (2, Op::FMax { ieee: true }, true),
            "v_pk_fma_f16" => (3, Op::Fma, true),
            "v_pk_add_u16" | "v_pk_add_i16" => (2, Op::IAdd, false),
            "v_pk_sub_u16" | "v_pk_sub_i16" => (2, Op::ISub, false),
            "v_pk_mul_lo_u16" => (2, Op::IMul { hi: false, signed: false }, false),
            "v_pk_min_u16" => (2, Op::IMin { signed: false }, false),
            "v_pk_max_u16" => (2, Op::IMax { signed: false }, false),
            "v_pk_min_i16" => (2, Op::IMin { signed: true }, false),
            "v_pk_max_i16" => (2, Op::IMax { signed: true }, false),
            _ => return Err("a packed 16-bit op"),
        };
        if v.clamp {
            return Err("a packed clamp");
        }
        let ty = if float { Ty::F16 } else { Ty::I16 };
        let mut srcs = Vec::new();
        for k in 0..n {
            let plain = v.opsel >> k & 1 == 0 && v.opsel_hi >> k & 1 != 0 && (v.neg | v.neg_hi | v.abs) >> k & 1 == 0;
            if plain && matches!(v.src.get(k), Some(Operand::Vector { .. } | Operand::Scalar { .. })) {
                let x = self.src_k(inst, &v.src, k, Ty::I32)?;
                srcs.push(self.cast(x, Ty::v(ty.scalar, 2)));
                continue;
            }
            let lo = self.half_src(inst, v, k, v.opsel >> k & 1 != 0, v.neg >> k & 1 != 0, ty)?;
            let hi = self.half_src(inst, v, k, v.opsel_hi >> k & 1 != 0, v.neg_hi >> k & 1 != 0, ty)?;
            srcs.push(self.emit(Op::Vector, Ty::v(ty.scalar, 2), vec![lo, hi]));
        }
        let r = self.emit(op, Ty::v(ty.scalar, 2), srcs);
        let r = self.cast(r, Ty::I32);
        self.write_op(inst, &v.dst, r, guard)
    }

    fn valu(&mut self, inst: &larp_shader::ir::Inst, name: &'static str, v: &Valu, guard: Option<V>) -> Result<(), Why> {
        self.sdwa = v.sdwa;
        let r = self.valu_inner(inst, name, v, guard);
        self.sdwa = None;
        r
    }

    fn valu_inner(&mut self, inst: &larp_shader::ir::Inst, name: &'static str, v: &Valu, guard: Option<V>) -> Result<(), Why> {
        if name.starts_with("v_interp_") {
            return self.interp16(inst, name, v, guard);
        }
        let float_result = name.ends_with("_f32") || name.ends_with("_f64") || name.starts_with("v_cvt_f32_") || name.starts_with("v_cvt_f64_");
        if v.omod != 0 && !float_result || v.omod != 0 && name.starts_with("v_cvt_pk") {
            return Err("an output modifier");
        }
        if name.starts_with("v_fma_mix") {
            return self.fma_mix(inst, name, v, guard);
        }
        if v.opsel != 0 && !name.starts_with("v_pk_") && !is_half(name) && !name.starts_with("v_permlane") && !(name.starts_with("v_cmp") && name.contains("16")) {
            return Err("op_sel");
        }
        if name.starts_with("v_pk_") {
            return self.packed(inst, name, v, guard);
        }
        if is_half(name) {
            return self.half(inst, name, v, guard);
        }
        if let Some(d) = v.dpp {
            if name == "v_mov_b32" && v.neg == 0 && v.abs == 0 && !v.clamp {
                let x = self.src_k(inst, &v.src, 0, Ty::I32)?;
                let old = self.old_dst(inst, v.dst.as_ref())?;
                let sh = match d {
                    Dpp::Row { ctrl, row_mask, bank_mask, bound_ctrl, fi } => {
                        LaneShuffle::Dpp { ctrl, row_mask, bank_mask, bound_ctrl, fi }
                    }
                    Dpp::Lanes { sel, fi } => LaneShuffle::Dpp8 { sel, fi },
                };
                // under a guard: inside `if (guard)`, so the active source lanes are EXEC's
                return self.effectful(inst, Op::Lanes(sh), vec![x, old], v.dst.as_ref(), guard);
            }
            // an ALU op with DPP: src0 through the permutation (0 where it reads no lane),
            // the write only where DPP lets the lane write (the old value elsewhere)
            if guard.is_some() {
                return Err("a guarded DPP op");
            }
            if !matches!(v.dst, Some(Operand::Vector { dwords: 1, .. })) {
                return Err("DPP with a wide or scalar result");
            }
            let sh = match d {
                Dpp::Row { ctrl, row_mask, bank_mask, bound_ctrl, fi } => LaneShuffle::Dpp { ctrl, row_mask, bank_mask, bound_ctrl, fi },
                Dpp::Lanes { sel, fi } => LaneShuffle::Dpp8 { sel, fi },
            };
            self.dpp = Some(sh);
            let r = self.valu_plain(inst, name, v, guard);
            self.dpp = None;
            return r;
        }
        self.valu_plain(inst, name, v, guard)
    }

    fn valu_plain(&mut self, inst: &larp_shader::ir::Inst, name: &'static str, v: &Valu, guard: Option<V>) -> Result<(), Why> {
        let clamp = v.clamp;
        let f32 = Ty::F32;
        let i32 = Ty::I32;
        let omod = v.omod;
        let fin = |l: &mut Self, r: V, is_float: bool| -> Result<V, Why> {
            let r = if omod != 0 {
                if !is_float {
                    return Err("an output modifier on an integer result");
                }
                let ty = l.f.ty(r);
                let factor = [1.0f64, 2.0, 4.0, 0.5][usize::from(omod & 3)];
                let k = if ty == Ty::F64 { l.konst(ty, vec![factor.to_bits()]) } else { l.kf32(factor as f32) };
                l.emit(Op::FMul, ty, vec![r, k])
            } else {
                r
            };
            if clamp {
                if is_float {
                    Ok(l.emit(Op::Clamp, l.f.ty(r), vec![r]))
                } else {
                    Err("an integer clamp")
                }
            } else {
                Ok(r)
            }
        };
        macro_rules! out {
            ($r:expr, $float:expr) => {{
                let r = fin(self, $r, $float)?;
                self.write_op(inst, &v.dst, r, guard)
            }};
        }
        macro_rules! f {
            ($k:expr) => {
                self.fsrc(inst, v, $k, f32)?
            };
        }
        macro_rules! i {
            ($k:expr) => {
                self.isrc(inst, v, $k, i32)?
            };
        }
        match name {
            "v_mov_b32" if v.neg == 0 && v.abs == 0 && !clamp => {
                let x = self.src_k(inst, &v.src, 0, i32)?;
                self.write_op(inst, &v.dst, x, guard)
            }
            "v_mov_b32" => {
                let x = f!(0);
                out!(x, true)
            }
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32" | "v_min_f32" | "v_max_f32" => {
                let (a, b) = (f!(0), f!(1));
                let (op, a, b) = match name {
                    "v_add_f32" => (Op::FAdd, a, b),
                    "v_sub_f32" => (Op::FSub, a, b),
                    "v_subrev_f32" => (Op::FSub, b, a),
                    "v_mul_f32" => (Op::FMul, a, b),
                    "v_mul_legacy_f32" => (Op::MulLegacy, a, b),
                    "v_min_f32" => (Op::FMin { ieee: true }, a, b),
                    _ => (Op::FMax { ieee: true }, a, b),
                };
                let r = self.emit(op, f32, vec![a, b]);
                out!(r, true)
            }
            "v_fma_f32" | "v_mad_f32" | "v_fma_legacy_f32" | "v_mad_legacy_f32" | "v_med3_f32" | "v_min3_f32"
            | "v_max3_f32" => {
                let (a, b, c) = (f!(0), f!(1), f!(2));
                let r = match name {
                    "v_fma_f32" => self.emit(Op::Fma, f32, vec![a, b, c]),
                    "v_mad_f32" => self.emit(Op::FMad, f32, vec![a, b, c]),
                    "v_fma_legacy_f32" => self.emit(Op::MadLegacy { fused: true }, f32, vec![a, b, c]),
                    "v_mad_legacy_f32" => self.emit(Op::MadLegacy { fused: false }, f32, vec![a, b, c]),
                    "v_med3_f32" => self.emit(Op::FMed3 { ieee: true }, f32, vec![a, b, c]),
                    "v_min3_f32" => {
                        let t = self.emit(Op::FMin { ieee: true }, f32, vec![a, b]);
                        self.emit(Op::FMin { ieee: true }, f32, vec![t, c])
                    }
                    _ => {
                        let t = self.emit(Op::FMax { ieee: true }, f32, vec![a, b]);
                        self.emit(Op::FMax { ieee: true }, f32, vec![t, c])
                    }
                };
                out!(r, true)
            }
            "v_mac_f32" | "v_fmac_f32" | "v_mac_legacy_f32" | "v_fmac_legacy_f32" => {
                let (a, b) = (f!(0), f!(1));
                let c = self.src(inst, v.dst.as_ref().ok_or("a destination")?, f32)?;
                let op = match name {
                    "v_mac_f32" => Op::FMad,
                    "v_fmac_f32" => Op::Fma,
                    "v_mac_legacy_f32" => Op::MadLegacy { fused: false },
                    _ => Op::MadLegacy { fused: true },
                };
                let r = self.emit(op, f32, vec![a, b, c]);
                out!(r, true)
            }
            "v_madak_f32" | "v_fmaak_f32" | "v_madmk_f32" | "v_fmamk_f32" => {
                let fused = name.starts_with("v_fma");
                let (a, b, k) = (f!(0), f!(1), self.src_k(inst, &v.src, 2, f32)?);
                let args = if name.ends_with("ak_f32") { vec![a, b, k] } else { vec![a, k, b] };
                let r = self.emit(if fused { Op::Fma } else { Op::FMad }, f32, args);
                out!(r, true)
            }
            "v_rcp_f32" | "v_rsq_f32" | "v_sqrt_f32" | "v_exp_f32" | "v_log_f32" | "v_sin_f32" | "v_cos_f32"
            | "v_fract_f32" | "v_trunc_f32" | "v_floor_f32" | "v_ceil_f32" | "v_rndne_f32" | "v_rcp_iflag_f32"
            | "v_frexp_mant_f32" => {
                let a = f!(0);
                let op = match name {
                    "v_rcp_f32" => Op::Rcp,
                    "v_rsq_f32" => Op::Rsq,
                    "v_sqrt_f32" => Op::Sqrt,
                    "v_exp_f32" => Op::Exp2,
                    "v_log_f32" => Op::Log2,
                    "v_sin_f32" => Op::Sin,
                    "v_cos_f32" => Op::Cos,
                    "v_fract_f32" => Op::Frac,
                    "v_trunc_f32" => Op::FRound(Round::Zero),
                    "v_floor_f32" => Op::FRound(Round::Down),
                    "v_ceil_f32" => Op::FRound(Round::Up),
                    "v_rndne_f32" => Op::FRound(Round::Nearest),
                    "v_frexp_mant_f32" => Op::FrexpMant,
                    _ => Op::RcpVariant(name),
                };
                let r = self.emit(op, f32, vec![a]);
                out!(r, true)
            }
            "v_frexp_exp_i32_f32" => {
                let a = f!(0);
                let r = self.emit(Op::FrexpExp, i32, vec![a]);
                out!(r, false)
            }
            "v_ldexp_f32" => {
                let a = f!(0);
                let b = i!(1);
                let r = self.emit(Op::Ldexp, f32, vec![a, b]);
                out!(r, true)
            }
            "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
                let (a, b, c) = (f!(0), f!(1), f!(2));
                let op = match name {
                    "v_cubeid_f32" => Op::CubeId,
                    "v_cubesc_f32" => Op::CubeSc,
                    "v_cubetc_f32" => Op::CubeTc,
                    _ => Op::CubeMa,
                };
                let r = self.emit(op, f32, vec![a, b, c]);
                out!(r, true)
            }
            "v_cvt_f32_u32" | "v_cvt_f32_i32" => {
                let a = i!(0);
                let r = self.emit(Op::IToF { signed: name.ends_with("i32") }, f32, vec![a]);
                out!(r, true)
            }
            "v_cvt_u32_f32" | "v_cvt_i32_f32" => {
                let a = f!(0);
                let r = self.emit(Op::FToI { signed: name.starts_with("v_cvt_i32") }, i32, vec![a]);
                out!(r, false)
            }
            "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => {
                let a = f!(0);
                let a = if name.contains("rpi") {
                    let h = self.kf32(0.5);
                    self.emit(Op::FAdd, f32, vec![a, h])
                } else {
                    a
                };
                let fl = self.emit(Op::FRound(Round::Down), f32, vec![a]);
                let r = self.emit(Op::FToI { signed: true }, i32, vec![fl]);
                out!(r, false)
            }
            "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let a = i!(0);
                let k = u32::from(name.as_bytes()[name.len() - 1] - b'0');
                let (o, w) = (self.k32(8 * k), self.k32(8));
                let b = self.emit(Op::Bfe { signed: false }, i32, vec![a, o, w]);
                let r = self.emit(Op::IToF { signed: false }, f32, vec![b]);
                out!(r, true)
            }
            "v_cvt_pkrtz_f16_f32" => {
                if omod != 0 || clamp {
                    return Err("an output modifier on a pack");
                }
                let (a, b) = (f!(0), f!(1));
                let r = self.emit(Op::CvtPkRtz, i32, vec![a, b]);
                self.write_op(inst, &v.dst, r, guard)
            }
            "v_cvt_pknorm_i16_f32" | "v_cvt_pknorm_u16_f32" | "v_cvt_pk_u16_u32" | "v_cvt_pk_i16_i32" | "v_cvt_pk_u8_f32" => {
                let n = if name == "v_cvt_pk_u8_f32" { 3 } else { 2 };
                let mut args = Vec::new();
                for k in 0..n {
                    let ty = if name.ends_with("f32") && k < 1 || name.contains("norm") { f32 } else { i32 };
                    args.push(if ty == f32 { f!(k) } else { i!(k) });
                }
                let r = self.emit(Op::CvtPk(name), i32, args);
                self.write_op(inst, &v.dst, r, guard)
            }
            "v_add_nc_u32" | "v_add_u32" | "v_sub_nc_u32" | "v_sub_u32" | "v_subrev_nc_u32" | "v_subrev_u32"
            | "v_and_b32" | "v_or_b32" | "v_xor_b32" | "v_xnor_b32" | "v_lshlrev_b32" | "v_lshrrev_b32"
            | "v_ashrrev_i32" | "v_min_u32" | "v_min_i32" | "v_max_u32" | "v_max_i32" | "v_mul_lo_u32"
            | "v_mul_hi_u32" | "v_mul_hi_i32" | "v_mul_u32_u24" | "v_mul_i32_i24" | "v_mul_hi_u32_u24"
            | "v_mul_hi_i32_i24" | "v_bfm_b32" | "v_bcnt_u32_b32" | "v_lshl_b32" | "v_lshr_b32" | "v_ashr_i32" => {
                let (a, b) = (i!(0), i!(1));
                let sh = |l: &mut Self, x: V, b: V, op: Op| {
                    let m = l.k32(31);
                    let s = l.emit(Op::And, i32, vec![b, m]);
                    l.emit(op, i32, vec![x, s])
                };
                let r = match name {
                    "v_add_nc_u32" | "v_add_u32" => self.emit(Op::IAdd, i32, vec![a, b]),
                    "v_sub_nc_u32" | "v_sub_u32" => self.emit(Op::ISub, i32, vec![a, b]),
                    "v_subrev_nc_u32" | "v_subrev_u32" => self.emit(Op::ISub, i32, vec![b, a]),
                    "v_and_b32" => self.emit(Op::And, i32, vec![a, b]),
                    "v_or_b32" => self.emit(Op::Or, i32, vec![a, b]),
                    "v_xor_b32" => self.emit(Op::Xor, i32, vec![a, b]),
                    "v_xnor_b32" => self.emit(Op::Xnor, i32, vec![a, b]),
                    "v_lshlrev_b32" => sh(self, b, a, Op::Shl),
                    "v_lshrrev_b32" => sh(self, b, a, Op::LShr),
                    "v_ashrrev_i32" => sh(self, b, a, Op::AShr),
                    "v_lshl_b32" => sh(self, a, b, Op::Shl),
                    "v_lshr_b32" => sh(self, a, b, Op::LShr),
                    "v_ashr_i32" => sh(self, a, b, Op::AShr),
                    "v_min_u32" => self.emit(Op::IMin { signed: false }, i32, vec![a, b]),
                    "v_min_i32" => self.emit(Op::IMin { signed: true }, i32, vec![a, b]),
                    "v_max_u32" => self.emit(Op::IMax { signed: false }, i32, vec![a, b]),
                    "v_max_i32" => self.emit(Op::IMax { signed: true }, i32, vec![a, b]),
                    "v_mul_lo_u32" => self.emit(Op::IMul { hi: false, signed: false }, i32, vec![a, b]),
                    "v_mul_hi_u32" => self.emit(Op::IMul { hi: true, signed: false }, i32, vec![a, b]),
                    "v_mul_hi_i32" => self.emit(Op::IMul { hi: true, signed: true }, i32, vec![a, b]),
                    "v_mul_u32_u24" => self.emit(Op::IMul24 { hi: false, signed: false }, i32, vec![a, b]),
                    "v_mul_i32_i24" => self.emit(Op::IMul24 { hi: false, signed: true }, i32, vec![a, b]),
                    "v_mul_hi_u32_u24" => self.emit(Op::IMul24 { hi: true, signed: false }, i32, vec![a, b]),
                    "v_mul_hi_i32_i24" => self.emit(Op::IMul24 { hi: true, signed: true }, i32, vec![a, b]),
                    "v_bfm_b32" => self.emit(Op::Bfm, i32, vec![a, b]),
                    _ => {
                        let c = self.emit(Op::BitCount, i32, vec![a]);
                        self.emit(Op::IAdd, i32, vec![c, b])
                    }
                };
                if clamp && name.contains("add") || clamp && name.contains("sub") {
                    return Err("a saturating integer add");
                }
                out!(r, false)
            }
            "v_not_b32" | "v_bfrev_b32" | "v_ffbh_u32" | "v_ffbl_b32" | "v_ffbh_i32" | "v_cvt_off_f32_i4" => {
                let a = i!(0);
                let r = match name {
                    "v_not_b32" => self.emit(Op::Not, i32, vec![a]),
                    "v_bfrev_b32" => self.emit(Op::BitRev, i32, vec![a]),
                    "v_ffbh_u32" => self.emit(Op::FirstBit { msb: true, signed: false }, i32, vec![a]),
                    "v_ffbh_i32" => self.emit(Op::FirstBit { msb: true, signed: true }, i32, vec![a]),
                    "v_ffbl_b32" => self.emit(Op::FirstBit { msb: false, signed: false }, i32, vec![a]),
                    _ => return Err("v_cvt_off_f32_i4"),
                };
                out!(r, false)
            }
            "v_bfe_u32" | "v_bfe_i32" | "v_bfi_b32" | "v_alignbit_b32" | "v_alignbyte_b32" | "v_perm_b32"
            | "v_mad_u32_u24" | "v_mad_i32_i24" | "v_min3_u32" | "v_min3_i32" | "v_max3_u32" | "v_max3_i32"
            | "v_med3_u32" | "v_med3_i32" | "v_lshl_add_u32" | "v_add_lshl_u32" | "v_lshl_or_b32" | "v_and_or_b32"
            | "v_or3_b32" | "v_xor3_b32" | "v_add3_u32" | "v_xad_u32" | "v_mullit_f32" | "v_sad_u32" | "v_sad_u8"
            | "v_sad_hi_u8" | "v_sad_u16" | "v_msad_u8" => {
                if name == "v_mullit_f32" {
                    return Err("v_mullit_f32");
                }
                let (a, b, c) = (i!(0), i!(1), i!(2));
                let r = match name {
                    "v_bfe_u32" | "v_bfe_i32" => {
                        let m = self.k32(31);
                        let o = self.emit(Op::And, i32, vec![b, m]);
                        let w = self.emit(Op::And, i32, vec![c, m]);
                        self.emit(Op::Bfe { signed: name == "v_bfe_i32" }, i32, vec![a, o, w])
                    }
                    "v_bfi_b32" => self.emit(Op::Bfi, i32, vec![a, b, c]),
                    "v_alignbit_b32" => self.emit(Op::AlignBit { bytes: false }, i32, vec![a, b, c]),
                    "v_alignbyte_b32" => self.emit(Op::AlignBit { bytes: true }, i32, vec![a, b, c]),
                    "v_perm_b32" => self.emit(Op::BytePerm, i32, vec![a, b, c]),
                    "v_mad_u32_u24" => self.emit(Op::IMad24 { signed: false }, i32, vec![a, b, c]),
                    "v_mad_i32_i24" => self.emit(Op::IMad24 { signed: true }, i32, vec![a, b, c]),
                    "v_med3_u32" | "v_med3_i32" => self.emit(Op::IMed3 { signed: name.ends_with("i32") }, i32, vec![a, b, c]),
                    "v_min3_u32" | "v_min3_i32" | "v_max3_u32" | "v_max3_i32" => {
                        let signed = name.ends_with("i32");
                        let op = if name.starts_with("v_min") { Op::IMin { signed } } else { Op::IMax { signed } };
                        let t = self.emit(op.clone(), i32, vec![a, b]);
                        self.emit(op, i32, vec![t, c])
                    }
                    "v_sad_u32" | "v_sad_u8" | "v_sad_hi_u8" | "v_sad_u16" | "v_msad_u8" => self.emit(Op::Sad(name), i32, vec![a, b, c]),
                    _ => self.emit(Op::Fused3(name), i32, vec![a, b, c]),
                };
                if clamp {
                    return Err("an integer clamp");
                }
                out!(r, false)
            }
            "v_cndmask_b32" => {
                let (a, b) = (f!(0), f!(1));
                let mask = match v.src.get(2) {
                    Some(m) => *m,
                    None => Operand::Scalar { code: larp_shader::ir::VCC, dwords: if self.wave64 { 2 } else { 1 } },
                };
                let bit = self.mask_operand(inst, &mask)?;
                // modifiers only apply when present: with none, the select is of the bits
                let (a, b) = if v.neg == 0 && v.abs == 0 { (self.cast(a, i32), self.cast(b, i32)) } else { (a, b) };
                let r = self.emit(Op::Select, self.f.ty(a), vec![bit, b, a]);
                self.write_op(inst, &v.dst, r, guard)
            }
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                let (mut a, mut b) = (i!(0), i!(1));
                if name.contains("subrev") {
                    std::mem::swap(&mut a, &mut b);
                }
                let sub = name.contains("sub");
                let ci = if name.contains("_ci_") {
                    let m = match v.src.get(2) {
                        Some(m) => *m,
                        None => Operand::Scalar { code: larp_shader::ir::VCC, dwords: if self.wave64 { 2 } else { 1 } },
                    };
                    Some(self.mask_operand(inst, &m)?)
                } else {
                    None
                };
                let mut args = vec![a, b];
                args.extend(ci);
                let (r, c) = if sub {
                    let op = if ci.is_some() { Op::ISubB } else { Op::ISub };
                    (self.emit(op, i32, args.clone()), self.emit(Op::SubBorrow, Ty::I1, args))
                } else {
                    let op = if ci.is_some() { Op::IAddC } else { Op::IAdd };
                    (self.emit(op, i32, args.clone()), self.emit(Op::AddCarry, Ty::I1, args))
                };
                if clamp {
                    return Err("a saturating integer add");
                }
                let carry = match v.carry {
                    Some(c) => c,
                    None => Operand::Scalar { code: larp_shader::ir::VCC, dwords: if self.wave64 { 2 } else { 1 } },
                };
                self.write_mask(inst, &carry, c, guard)?;
                self.write_op(inst, &v.dst, r, guard)
            }
            "v_readfirstlane_b32" => {
                let a = self.src_k(inst, &v.src, 0, i32)?;
                // under a guard, EXEC's first lane is the first that reaches here with it
                let r = match guard {
                    Some(g) => self.emit(Op::ReadFirstWhere, i32, vec![g, a]),
                    None => self.emit(Op::ReadFirstLane, i32, vec![a]),
                };
                self.write_op(inst, &v.dst, r, None)
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                let x = self.src_k(inst, &v.src, 0, i32)?;
                let (s1, s2) = (self.src_k(inst, &v.src, 1, i32)?, self.src_k(inst, &v.src, 2, i32)?);
                let old = self.old_dst(inst, v.dst.as_ref())?;
                let sh = LaneShuffle::Permlane16 { x: name == "v_permlanex16_b32", fi: v.opsel & 1 != 0, bound_ctrl: v.opsel & 2 != 0 };
                self.effectful(inst, Op::Lanes(sh), vec![x, s1, s2, old], v.dst.as_ref(), guard)
            }
            "v_readlane_b32" => {
                let a = self.src_k(inst, &v.src, 0, i32)?;
                let l = self.src_k(inst, &v.src, 1, i32)?;
                let m = self.k32(if self.wave64 { 63 } else { 31 });
                let l = self.emit(Op::And, i32, vec![l, m]);
                let r = self.emit(Op::ReadLane, i32, vec![a, l]);
                self.write_op(inst, &v.dst, r, None)
            }
            "v_writelane_b32" => {
                let a = self.src_k(inst, &v.src, 0, i32)?;
                let l = self.src_k(inst, &v.src, 1, i32)?;
                let m = self.k32(if self.wave64 { 63 } else { 31 });
                let l = self.emit(Op::And, i32, vec![l, m]);
                let old = self.old_dst(inst, v.dst.as_ref())?;
                let r = self.emit(Op::WriteLane, i32, vec![a, l, old]);
                self.write_op(inst, &v.dst, r, None)
            }
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                let (m, acc) = (i!(0), i!(1));
                let lane = self.lane_id();
                if !self.wave64 {
                    // lanes 0..32: the bits below the lane are all in the low half, in
                    // 32-bit integers (no 64-bit integer ops, as today's path)
                    let r = if name.contains("_hi_") {
                        acc
                    } else {
                        let one = self.k32(1);
                        let bit = self.emit(Op::Shl, i32, vec![one, lane]);
                        let below = self.emit(Op::ISub, i32, vec![bit, one]);
                        let x = self.emit(Op::And, i32, vec![m, below]);
                        let c = self.emit(Op::BitCount, i32, vec![x]);
                        self.emit(Op::IAdd, i32, vec![c, acc])
                    };
                    return self.write_op(inst, &v.dst, r, guard);
                }
                let lane = self.emit(Op::Ext { signed: false }, Ty::I64, vec![lane]);
                let m64 = self.emit(Op::Ext { signed: false }, Ty::I64, vec![m]);
                let m64 = if name.contains("_hi_") {
                    let k = self.k64(32);
                    self.emit(Op::Shl, Ty::I64, vec![m64, k])
                } else {
                    m64
                };
                let one = self.k64(1);
                let bit = self.emit(Op::Shl, Ty::I64, vec![one, lane]);
                let below = self.emit(Op::ISub, Ty::I64, vec![bit, one]);
                let x = self.emit(Op::And, Ty::I64, vec![m64, below]);
                let c = self.emit(Op::BitCount, i32, vec![x]);
                let r = self.emit(Op::IAdd, i32, vec![c, acc]);
                self.write_op(inst, &v.dst, r, guard)
            }
            n if n.starts_with("v_cmp_") || n.starts_with("v_cmpx_") => {
                let x = n.starts_with("v_cmpx_");
                let rest = &n[if x { 7 } else { 6 }..];
                let (cond, ty) = rest.rsplit_once('_').ok_or("a compare")?;
                let t = match ty {
                    "f32" => f32,
                    "f64" => Ty::F64,
                    "i32" | "u32" => i32,
                    "i64" | "u64" => Ty::I64,
                    "f16" => Ty::F16,
                    "i16" | "u16" => Ty::I16,
                    _ => return Err("a compare type"),
                };
                let half = t.bits() == 16;
                let bit = if half {
                    let sel = |k: usize| v.opsel >> k & 1 != 0;
                    let a = self.half_src(inst, v, 0, sel(0), v.neg & 1 != 0, t)?;
                    if cond == "class" {
                        let m = self.isrc(inst, v, 1, i32)?;
                        self.emit(Op::FCmp(Cc::Class), Ty::I1, vec![a, m])
                    } else {
                        let b = self.half_src(inst, v, 1, sel(1), v.neg >> 1 & 1 != 0, t)?;
                        if t == Ty::F16 {
                            self.emit(Op::FCmp(float_cc(cond).ok_or("a compare")?), Ty::I1, vec![a, b])
                        } else {
                            self.emit(Op::ICmp(int_cc(cond, ty.starts_with('i')).ok_or("a compare")?), Ty::I1, vec![a, b])
                        }
                    }
                } else if cond == "class" {
                    let a = self.fsrc(inst, v, 0, t)?;
                    let m = self.isrc(inst, v, 1, i32)?;
                    self.emit(Op::FCmp(Cc::Class), Ty::I1, vec![a, m])
                } else if t.scalar.is_float() {
                    let cc = float_cc(cond).ok_or("a compare")?;
                    let (a, b) = (self.fsrc(inst, v, 0, t)?, self.fsrc(inst, v, 1, t)?);
                    self.emit(Op::FCmp(cc), Ty::I1, vec![a, b])
                } else {
                    let cc = int_cc(cond, ty.starts_with('i')).ok_or("a compare")?;
                    let (a, b) = (self.isrc(inst, v, 0, t)?, self.isrc(inst, v, 1, t)?);
                    self.emit(Op::ICmp(cc), Ty::I1, vec![a, b])
                };
                let dst = match v.dst {
                    Some(d) => d,
                    None if x => return Ok(()),
                    None => Operand::Scalar { code: larp_shader::ir::VCC, dwords: if self.wave64 { 2 } else { 1 } },
                };
                self.write_mask(inst, &dst, bit, guard)
            }
            "v_add_f64" | "v_mul_f64" | "v_fma_f64" | "v_min_f64" | "v_max_f64" => {
                let t = Ty::F64;
                let n = if name == "v_fma_f64" { 3 } else { 2 };
                let mut a = Vec::new();
                for k in 0..n {
                    a.push(self.fsrc(inst, v, k, t)?);
                }
                let op = match name {
                    "v_add_f64" => Op::FAdd,
                    "v_mul_f64" => Op::FMul,
                    "v_fma_f64" => Op::Fma,
                    "v_min_f64" => Op::FMin { ieee: true },
                    _ => Op::FMax { ieee: true },
                };
                let r = self.emit(op, t, a);
                out!(r, true)
            }
            "v_cvt_f64_f32" | "v_cvt_f32_f64" | "v_cvt_f64_i32" | "v_cvt_f64_u32" | "v_cvt_i32_f64" | "v_cvt_u32_f64" => {
                let r = match name {
                    "v_cvt_f64_f32" => {
                        let a = f!(0);
                        self.emit(Op::FCvt { round: Round::Nearest }, Ty::F64, vec![a])
                    }
                    "v_cvt_f32_f64" => {
                        let a = self.fsrc(inst, v, 0, Ty::F64)?;
                        self.emit(Op::FCvt { round: Round::Nearest }, f32, vec![a])
                    }
                    "v_cvt_f64_i32" | "v_cvt_f64_u32" => {
                        let a = i!(0);
                        self.emit(Op::IToF { signed: name.ends_with("i32") }, Ty::F64, vec![a])
                    }
                    _ => {
                        let a = self.fsrc(inst, v, 0, Ty::F64)?;
                        self.emit(Op::FToI { signed: name.starts_with("v_cvt_i32") }, i32, vec![a])
                    }
                };
                out!(r, self.f.ty(r).scalar.is_float())
            }
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
                let s = i!(0);
                let x = self.isrc(inst, v, 1, Ty::I64)?;
                let m = self.k32(63);
                let s = self.emit(Op::And, i32, vec![s, m]);
                let s = self.emit(Op::Ext { signed: false }, Ty::I64, vec![s]);
                let op = match name {
                    "v_lshlrev_b64" => Op::Shl,
                    "v_lshrrev_b64" => Op::LShr,
                    _ => Op::AShr,
                };
                let r = self.emit(op, Ty::I64, vec![x, s]);
                self.write_op(inst, &v.dst, r, guard)
            }
            "v_mad_u64_u32" | "v_mad_i64_i32" => {
                let (a, b) = (i!(0), i!(1));
                let c = self.isrc(inst, v, 2, Ty::I64)?;
                let r = self.emit(Op::IMad64 { signed: name == "v_mad_i64_i32" }, Ty::I64, vec![a, b, c]);
                if let Some(carry) = v.carry.filter(|c| !matches!(c, Operand::Scalar { code: 125, .. })) {
                    if name == "v_mad_i64_i32" {
                        return Err("a signed 64-bit mad's carry");
                    }
                    // a*b < 2^64, so the sum wraps exactly when it ends below c
                    let o = self.emit(Op::ICmp(Cc::Lt), Ty::I1, vec![r, c]);
                    self.write_mask(inst, &carry, o, guard)?;
                }
                self.write_op(inst, &v.dst, r, guard)
            }
            _ => Err("a vector ALU op"),
        }
    }
}

impl Emit for L<'_> {
    fn block(&mut self, b: usize) -> Result<(Vec<Region>, Option<V>), String> {
        let cond = self.lift_block(b)?;
        let code = std::mem::take(&mut self.code);
        let mut out = std::mem::take(&mut self.out);
        out.push(Region::Block(code));
        Ok((out, cond))
    }

    fn edge(&mut self, from: usize, to: usize) -> Result<Vec<Inst>, String> {
        let block = &self.p.blocks[to];
        let Some(k) = block.preds.iter().position(|&p| p == from) else {
            return Ok(Vec::new());
        };
        let saved = std::mem::take(&mut self.code);
        let saved_bools = std::mem::take(&mut self.bools);
        let saved_casts = std::mem::take(&mut self.casts);
        let saved_vectors = std::mem::take(&mut self.vectors);
        let saved_halves = std::mem::take(&mut self.halves);
        self.origin = Origin::NONE;
        let r = (|| -> Result<(), String> {
            for ph in &block.phis {
                if let Some(bits) = self.st.phi_masks.get(&ph.value) {
                    let var = *self.mask_vars.entry(ph.value).or_insert_with(|| self.f.new_var(Ty::I1, VarKind::Phi { block: to as u32 }));
                    let b = bits.get(k).copied().ok_or("lanes: a mask phi without its edge")?;
                    let x = self.boolean(b).map_err(|e| format!("lanes: a mask phi: {e}"))?;
                    let i = self.inst(Op::VarSet(var), Ty::VOID, vec![x]);
                    self.code.push(i);
                }
                let ty = if ph.reg == Reg::Scc { Ty::I1 } else { Ty::I32 };
                let var = *self.phi_vars.entry(ph.value).or_insert_with(|| self.f.new_var(ty, VarKind::Phi { block: to as u32 }));
                let arg = ph.args[k];
                // A scalar is the wave's: where lanes reach the join by different ways (not
                // by uniform conditions), the console's wave ran the scalar code of every
                // way some lane took, so a lane's own way does not give the value.
                if self.scalar_phi(ph) && ph.args.iter().any(|&a| a != arg) && self.divergent_edge(from, to) {
                    // a join the lift has not seen yet (a loop header's back edge): its
                    // phis were classified when the header was lifted
                    if !self.wave_phis.contains_key(&ph.value) {
                        return Err(format!("lanes: b{to}: a scalar value through a divergent join"));
                    }
                }
                if let Some(&ord) = self.wave_phis.get(&ph.value) {
                    let rank = (self.p.blocks[from].offset as u32).wrapping_mul(1024).wrapping_add(from.min(1023) as u32);
                    let k = self.k32(rank);
                    let i = self.inst(Op::VarSet(ord), Ty::VOID, vec![k]);
                    self.code.push(i);
                }
                match self.dword(arg) {
                    Ok(x) => {
                        let x = if ty == Ty::I1 {
                            if self.f.ty(x) == Ty::I1 {
                                x
                            } else {
                                let z = self.k32(0);
                                let x = self.cast(x, Ty::I32);
                                self.emit(Op::ICmp(Cc::Ne), Ty::I1, vec![x, z])
                            }
                        } else if self.f.ty(x) == Ty::I1 {
                            self.emit(Op::Ext { signed: false }, Ty::I32, vec![x])
                        } else {
                            self.cast(x, Ty::I32)
                        };
                        let i = self.inst(Op::VarSet(var), Ty::VOID, vec![x]);
                        self.code.push(i);
                    }
                    Err(_) => {
                        // a mask without data: the phi has none either
                        self.nodata.insert(ph.value);
                    }
                }
            }
            Ok(())
        })();
        let code = std::mem::replace(&mut self.code, saved);
        self.bools = saved_bools;
        self.casts = saved_casts;
        self.vectors = saved_vectors;
        self.halves = saved_halves;
        r.map(|()| code)
    }

    fn new_flag(&mut self) -> Var {
        self.f.new_var(Ty::I1, VarKind::Flag)
    }

    fn set_flag(&mut self, v: Var, on: bool) -> Inst {
        let k = self.k1(on);
        Inst { op: Op::VarSet(v), ty: Ty::VOID, dst: None, args: vec![k], origin: Origin::NONE }
    }

    fn get_flag(&mut self, v: Var) -> (Inst, V) {
        let d = self.f.new_value(Ty::I1, Uniformity::Varying);
        (Inst { op: Op::VarGet(v), ty: Ty::I1, dst: Some(d), args: Vec::new(), origin: Origin::NONE }, d)
    }
}

/// A loop lanes leave at different iterations whose scalar (wave) values are read after
/// it: on the console the wave computed them until the last lane left. With one exit
/// block, reached only from the loop, and each escaping value made in a block every exit
/// passes, the lanes that left last hold the wave's value ([`L::lift_block`] picks it
/// there); anything else is refused.
struct LoopFix {
    header: usize,
    exit: usize,
    values: Vec<Value>,
}

fn divergent_loops(p: &Program, st: &Structured) -> Result<Vec<LoopFix>, usize> {
    let n = p.blocks.len();
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            _ => vec![],
        }
    };
    let mut preds = vec![Vec::new(); n];
    for b in 0..n {
        for s in succ(b) {
            preds[s].push(b);
        }
    }
    // back edges (to a block on the DFS stack) and a reverse postorder
    let mut state = vec![0u8; n];
    let mut back = Vec::new();
    let mut post = Vec::new();
    let mut stack = vec![(0usize, 0usize)];
    state[0] = 1;
    while let Some(&mut (b, ref mut k)) = stack.last_mut() {
        let ss = succ(b);
        if *k < ss.len() {
            let x = ss[*k];
            *k += 1;
            match state[x] {
                0 => {
                    state[x] = 1;
                    stack.push((x, 0));
                }
                1 => back.push((b, x)),
                _ => {}
            }
        } else {
            state[b] = 2;
            post.push(b);
            stack.pop();
        }
    }
    let rpo: Vec<usize> = post.iter().rev().copied().collect();
    let mut index = vec![usize::MAX; n];
    for (k, &b) in rpo.iter().enumerate() {
        index[b] = k;
    }
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new = usize::MAX;
            for &q in &preds[b] {
                if idom[q] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    q
                } else {
                    let (mut x, mut y) = (q, new);
                    while x != y {
                        while index[x] > index[y] {
                            x = idom[x];
                        }
                        while index[y] > index[x] {
                            y = idom[y];
                        }
                    }
                    x
                };
            }
            if new != usize::MAX && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        if b == 0 || idom[b] == usize::MAX {
            return false;
        }
        b = idom[b];
    };
    let uniform = |b: Bool| st.bools.support(b).into_iter().all(|a| matches!(a, Atom::Uniform(_) | Atom::Constant(_)));
    let scalar_reg = |r: Reg| !matches!(r, Reg::V(_)) && !is_exec(r);
    let mut fixes = Vec::new();
    for &(latch, h) in &back {
        let mut body = vec![false; n];
        body[h] = true;
        let mut work = vec![latch];
        while let Some(x) = work.pop() {
            if std::mem::replace(&mut body[x], true) {
                continue;
            }
            work.extend(preds[x].iter().copied());
        }
        let divergent = (0..n).filter(|&b| body[b]).any(|b| match st.exits[b] {
            LaneExit::Branch { when, taken, not_taken } => {
                (!body[taken] || !body[not_taken]) && !st.wide.contains(&b) && !uniform(when)
            }
            _ => false,
        });
        if !divergent {
            continue;
        }
        // scalar values made in the loop: value -> block
        let mut made: HashMap<Value, usize> = HashMap::new();
        for b in (0..n).filter(|&b| body[b]) {
            for ph in &p.blocks[b].phis {
                if scalar_reg(ph.reg) {
                    made.insert(ph.value, b);
                }
            }
            for inst in &p.blocks[b].insts {
                for &(r, v) in &inst.writes {
                    if scalar_reg(r) && !st.masks.contains_key(&v) && !st.highs.contains_key(&v) {
                        made.insert(v, b);
                    }
                }
            }
        }
        let mut escaping: Vec<Value> = Vec::new();
        for b in (0..n).filter(|&b| !body[b]) {
            let blk = &p.blocks[b];
            let phi_reads = blk.phis.iter().filter(|ph| !st.phi_masks.contains_key(&ph.value)).flat_map(|ph| ph.args.iter());
            let inst_reads = blk.insts.iter().flat_map(|i| i.reads.iter().map(|r| &r.1));
            for v in phi_reads.chain(inst_reads) {
                if made.contains_key(v) && !escaping.contains(v) {
                    escaping.push(*v);
                }
            }
        }
        if escaping.is_empty() {
            continue;
        }
        let exits: Vec<(usize, usize)> =
            (0..n).filter(|&b| body[b]).flat_map(|b| succ(b).into_iter().filter(|&t| !body[t]).map(move |t| (b, t))).collect();
        let exit = exits[0].1;
        let fixable = exits.iter().all(|&(_, t)| t == exit)
            && preds[exit].iter().all(|&q| body[q])
            && escaping.iter().all(|v| exits.iter().all(|&(src, _)| dominates(made[v], src)));
        if !fixable {
            return Err(h);
        }
        fixes.push(LoopFix { header: h, exit, values: escaping });
    }
    Ok(fixes)
}

/// Values read as data: by any instruction but the mask moves (which the lane form
/// follows) and the lane-mask operands of `v_cndmask`/carry-ins, and by data phis.
fn data_reads(p: &Program, st: &Structured) -> HashSet<Value> {
    let mut out = HashSet::new();
    for b in &p.blocks {
        for ph in &b.phis {
            if !st.phi_masks.contains_key(&ph.value) {
                out.extend(ph.args.iter().copied());
            }
        }
        for inst in &b.insts {
            let mask_move = matches!(inst.fields, Fields::Sop { .. })
                && inst.writes.iter().any(|&(r, v)| {
                    is_exec(r) || r != Reg::Scc && (st.masks.contains_key(&v) || st.highs.contains_key(&v))
                });
            if mask_move {
                continue;
            }
            let name = inst.name();
            let mask_regs: Vec<Reg> = match &inst.fields {
                Fields::Valu(v) if name == "v_cndmask_b32" || name.contains("_co_ci_") => match v.src.get(2) {
                    Some(op) => L::regs(op),
                    None => vec![Reg::S(larp_shader::ir::VCC), Reg::S(larp_shader::ir::VCC + 1)],
                },
                _ => Vec::new(),
            };
            for &(r, v) in &inst.reads {
                if !mask_regs.contains(&r) && !is_exec(r) {
                    out.insert(v);
                }
            }
        }
    }
    out
}

/// A non-packed 16-bit VALU op (or a conversion with a 16-bit side).
fn is_half(name: &str) -> bool {
    !name.starts_with("v_pk_")
        && !name.starts_with("v_cmp")
        && (name.ends_with("_f16") || name.ends_with("_b16") || name.ends_with("_u16") || name.ends_with("_i16")
            || matches!(name, "v_cvt_f32_f16" | "v_cvt_f16_f32" | "v_pack_b32_f16"))
}

fn float_cc(c: &str) -> Option<Cc> {
    Some(match c {
        "f" => Cc::F,
        "lt" => Cc::Lt,
        "eq" => Cc::Eq,
        "le" => Cc::Le,
        "gt" => Cc::Gt,
        "lg" => Cc::Ne,
        "ge" => Cc::Ge,
        "o" => Cc::O,
        "u" => Cc::Uo,
        "nge" => Cc::ULt,
        "nlg" => Cc::UEq,
        "ngt" => Cc::ULe,
        "nle" => Cc::UGt,
        "neq" => Cc::UNe,
        "nlt" => Cc::UGe,
        "tru" | "t" => Cc::T,
        _ => return None,
    })
}

fn int_cc(c: &str, signed: bool) -> Option<Cc> {
    Some(match (c, signed) {
        ("f", _) => Cc::F,
        ("t", _) => Cc::T,
        ("eq", _) => Cc::Eq,
        ("ne" | "lg", _) => Cc::Ne,
        ("lt", false) => Cc::Lt,
        ("le", false) => Cc::Le,
        ("gt", false) => Cc::Gt,
        ("ge", false) => Cc::Ge,
        ("lt", true) => Cc::SLt,
        ("le", true) => Cc::SLe,
        ("gt", true) => Cc::SGt,
        ("ge", true) => Cc::SGe,
        _ => return None,
    })
}

fn atomic_op(name: &str) -> Option<AtomicOp> {
    let after = name.split("atomic_").nth(1).or_else(|| name.strip_prefix("ds_"))?;
    let after = after.strip_suffix("_rtn_u32").or(after.strip_suffix("_rtn_b32")).unwrap_or(after);
    let base = after.split('_').next()?;
    let base = base.strip_suffix("_rtn").unwrap_or(base);
    Some(match base {
        "swap" | "wrxchg" | "wrxchg2" => AtomicOp::Swap,
        "cmpswap" | "cmpst" => AtomicOp::CmpSwap,
        "add" => AtomicOp::Add,
        "sub" => AtomicOp::Sub,
        "smin" | "min" if !name.contains("_u") => AtomicOp::SMin,
        "umin" | "min" => AtomicOp::UMin,
        "smax" | "max" if !name.contains("_u") => AtomicOp::SMax,
        "umax" | "max" => AtomicOp::UMax,
        "and" => AtomicOp::And,
        "or" => AtomicOp::Or,
        "xor" => AtomicOp::Xor,
        "inc" => AtomicOp::Inc,
        "dec" => AtomicOp::Dec,
        "fmin" => AtomicOp::FMin,
        "fmax" => AtomicOp::FMax,
        "fadd" => AtomicOp::FAdd,
        _ => return None,
    })
}

fn sample_mode(name: &str) -> SampleMode {
    let parts: Vec<&str> = name.split('_').skip(2).collect();
    let has = |s: &str| parts.contains(&s);
    SampleMode {
        bias: has("b"),
        lod: has("l"),
        lz: has("lz"),
        derivs: has("d") || has("cd"),
        compare: has("c"),
        offset: has("o"),
        clamp: has("cl"),
        coarse_derivs: has("cd"),
    }
}
