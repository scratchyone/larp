//! The tree into SPIR-V 1.6 for Vulkan 1.3, through `larp-spirv`'s builder.
//!
//! Control flow is the tree's: each `If` a selection construct with its
//! merge block, each `Loop` a loop construct with a continue block of its
//! own, `break`/`continue`/`return` the only other edges. Joins are the
//! flags the structurizer made (no unstructured edge is left to need one
//! here). Variables become SSA again (phis), as for DXIL.
//!
//! Vector operations stay vectors (`OpFMul` on `vec3`, `OpExtInst NClamp`
//! on `vec4`, ...). Resources keep D3D12's model the DXIL names, in the
//! descriptor-heap layout vkd3d-proton uses: set 0 holds one runtime array
//! per descriptor type, indexed by the heap slot (`createHandleFromHeap`),
//! set 1 the sampler heap; a binding the DXIL names (`createHandleFromBinding`)
//! is set `2 + space`, binding `class * 256 + register`. Raw buffers are
//! `uint[]` storage buffers, typed buffers texel buffers, constant buffers
//! `uvec4[4096]` uniform blocks.
//!
//! Exactness: every operation maps to one with the same per-lane result,
//! with three counted exceptions (`approximations`): `legacyF16ToF32` and
//! `legacyF32ToF16` through `UnpackHalf2x16`/`PackHalf2x16` (rounding of
//! the packing is the implementation's), and `FMad` as `Fma` (DXIL lets
//! `mad` fuse; SPIR-V's `Fma` always does).

use std::collections::HashMap;

use larp_spirv::builder::{self as sb, Body, Builder, Id, op};

use crate::bridge::{ConstDef, TyDef};
use crate::ir::{Arg, DxOp, Func, Op, Ty};
use crate::linear::{Construct, LCfg, LTerm, Ssa, linearize};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stats {
    pub words: usize,
    /// Instructions of the entry point (labels and merges included).
    pub function_insts: usize,
    /// Of those, ones whose result is a vector.
    pub vector_insts: usize,
    pub approximations: usize,
}

const STORAGE_BUFFER: u32 = 12;
const UNIFORM: u32 = 2;
const UNIFORM_CONSTANT: u32 = 0;
const INPUT: u32 = 1;
const WORKGROUP: u32 = 4;

/// What a resource handle stands for (no SPIR-V value of its own).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Src {
    /// Heap slot (a value) and whether it may differ between lanes; sampler heap or not.
    Heap(Arg, bool, bool),
    /// (space, class, register).
    Bind(u32, u32, u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Handle {
    src: Src,
    kind: u32,
    uav: bool,
    /// DXIL component type and count (typed resources), or a constant buffer's size.
    comp: u32,
    cmp_sampler: bool,
}

#[derive(Debug, Clone)]
enum Val {
    Id(Id),
    Handle(Handle),
    /// A raw handle before `annotateHandle`.
    Raw(Src),
    /// A struct result: its fields, or a vector to take them from (and
    /// whether the struct's fields are floats, `bitcast` from it when not).
    Multi { fields: HashMap<u32, Id>, vec: Option<(Id, bool)> },
}

struct E<'a> {
    f: &'a Func,
    b: Builder,
    body: Body,
    glsl: Id,
    vals: HashMap<u32, Val>,
    labels: Vec<Id>,
    types: HashMap<(u32, u8), Id>,
    vars: HashMap<String, Id>,
    interface: Vec<Id>,
    caps: std::collections::BTreeSet<u32>,
    stats: Stats,
    splats: HashMap<(Id, u8, usize), Id>,
    nonuniform: std::collections::HashSet<Id>,
    lanes: HashMap<u32, (u32, u8)>,
    scalar_use: std::collections::HashSet<u32>,
    cur_block: usize,
    globals: HashMap<u32, Id>,
}

fn image_dim(kind: u32) -> Option<(u32, bool, bool)> {
    // (SPIR-V Dim, arrayed, multisampled)
    Some(match kind {
        1 => (0, false, false),
        2 => (1, false, false),
        3 => (1, false, true),
        4 => (2, false, false),
        5 => (3, false, false),
        6 => (0, true, false),
        7 => (1, true, false),
        8 => (1, true, true),
        9 => (3, true, false),
        10 => (5, false, false),
        _ => return None,
    })
}

fn coord_count(kind: u32) -> usize {
    match kind {
        1 | 10 => 1,
        2 | 3 | 6 => 2,
        4 | 5 | 7 | 8 => 3,
        9 => 4,
        _ => 1,
    }
}

impl E<'_> {
    fn u32t(&mut self) -> Id {
        self.b.type_int(32, false)
    }
    fn f32t(&mut self) -> Id {
        self.b.type_float(32)
    }
    fn k(&mut self, x: u32) -> Id {
        let t = self.u32t();
        self.b.constant(t, x)
    }
    fn vec(&mut self, scalar: Id, n: u32) -> Id {
        if n == 1 { scalar } else { self.b.type_vector(scalar, n) }
    }

    fn scalar_type(&mut self, base: u32) -> Result<Id, String> {
        Ok(match self.f.types.get(base as usize) {
            Some(TyDef::Int(1)) => self.b.type_bool(),
            Some(TyDef::Int(b)) => {
                if *b == 64 {
                    self.caps.insert(sb::cap::INT64);
                }
                if *b == 16 {
                    self.caps.insert(22);
                }
                if *b == 8 {
                    self.caps.insert(39);
                }
                self.b.type_int(*b, false)
            }
            Some(TyDef::Half) => {
                self.caps.insert(sb::cap::FLOAT16);
                self.b.type_float(16)
            }
            Some(TyDef::Float) => self.b.type_float(32),
            Some(TyDef::Double) => {
                self.caps.insert(10);
                self.b.type_float(64)
            }
            Some(TyDef::Void) => self.b.type_void(),
            t => return Err(format!("no SPIR-V type for {t:?}")),
        })
    }

    fn ty(&mut self, t: Ty) -> Result<Id, String> {
        if let Some(&x) = self.types.get(&(t.base, t.lanes)) {
            return Ok(x);
        }
        let s = self.scalar_type(t.base)?;
        let x = self.vec(s, u32::from(t.lanes));
        self.types.insert((t.base, t.lanes), x);
        Ok(x)
    }

    fn put(&mut self, opcode: u16, ops: &[u32]) {
        self.stats.function_insts += 1;
        self.body.put(opcode, ops);
    }

    /// An instruction with a result: (type, operands) -> id.
    fn make(&mut self, opcode: u16, ty: Id, ops: &[u32]) -> Id {
        let id = self.b.id();
        let mut all = vec![ty, id];
        all.extend_from_slice(ops);
        self.put(opcode, &all);
        id
    }

    fn ext(&mut self, ty: Id, inst: u32, ops: &[u32]) -> Id {
        let mut all = vec![self.glsl, inst];
        all.extend_from_slice(ops);
        self.make(op::EXT_INST, ty, &all)
    }

    fn konst(&mut self, c: u32) -> Result<Id, String> {
        let (t, d) = self.f.consts[c as usize].clone();
        let ty = self.ty(Ty::scalar(t))?;
        Ok(match (self.f.types.get(t as usize), d) {
            (_, ConstDef::Undef) => self.b.undef(ty),
            (Some(TyDef::Int(1)), ConstDef::Int(x)) => self.b.constant_bool(ty, x != 0),
            (Some(TyDef::Int(64)), ConstDef::Int(x)) => self.b.constant64(ty, x as u64),
            (Some(TyDef::Int(b)), ConstDef::Int(x)) => {
                let mask = if *b >= 32 { u32::MAX } else { (1u32 << b) - 1 };
                self.b.constant(ty, x as u32 & mask)
            }
            (Some(TyDef::Double), ConstDef::Float(x)) => self.b.constant64(ty, f64::from(f32::from_bits(x)).to_bits()),
            (_, ConstDef::Float(x)) => self.b.constant(ty, x),
            (_, ConstDef::Half(x)) => self.b.constant(ty, u32::from(x)),
            (Some(TyDef::Double), ConstDef::Int(x)) => self.b.constant64(ty, x as u64),
            (t, d) => return Err(format!("constant {d:?} of {t:?}")),
        })
    }

    fn int_const(&self, a: Arg) -> Option<i64> {
        self.f.const_int(a)
    }

    fn val(&mut self, ssa: &Ssa, a: Arg) -> Result<Val, String> {
        match ssa.resolve(a) {
            Arg::I(i) if !self.vals.contains_key(&i) && self.lanes.contains_key(&i) => {
                // a lane nothing else needed as a scalar: taken out here, for this use
                let x = self.extract_lane(i)?;
                Ok(Val::Id(x))
            }
            Arg::I(i) => self.vals.get(&i).cloned().ok_or_else(|| format!("%{i} used before it is made")),
            Arg::C(c) => Ok(Val::Id(self.konst(c)?)),
            Arg::X(x) => match x {
                crate::bridge::Val::Global(g) => self.globals.get(&g).map(|&v| Val::Id(v)).ok_or_else(|| "global".into()),
                _ => Err("function as a value".into()),
            },
        }
    }

    fn id(&mut self, ssa: &Ssa, a: Arg) -> Result<Id, String> {
        match self.val(ssa, a)? {
            Val::Id(x) => Ok(x),
            v => Err(format!("{a:?} is not a plain value ({v:?})")),
        }
    }

    /// `a` as a vector of `n` lanes (a scalar is splat).
    fn vid(&mut self, ssa: &Ssa, a: Arg, n: u8) -> Result<Id, String> {
        let x = self.id(ssa, a)?;
        let t = self.f.ty_of(ssa.resolve(a));
        if n == 1 || t.lanes == n {
            return Ok(x);
        }
        let vt = self.ty(t.vec(n))?;
        let parts = vec![x; n as usize];
        if matches!(ssa.resolve(a), Arg::C(_)) {
            return Ok(self.b.constant_composite(vt, &parts));
        }
        if let Some(&s) = self.splats.get(&(x, n, self.cur_block)) {
            return Ok(s);
        }
        let s = self.make(op::COMPOSITE_CONSTRUCT, vt, &parts);
        self.stats.vector_insts += 1;
        self.splats.insert((x, n, self.cur_block), s);
        Ok(s)
    }

    fn global(&mut self, key: &str, make: impl FnOnce(&mut Self) -> Id) -> Id {
        if let Some(&v) = self.vars.get(key) {
            return v;
        }
        let v = make(self);
        self.vars.insert(key.into(), v);
        self.interface.push(v);
        v
    }

    fn builtin(&mut self, which: u32, vector: bool) -> Id {
        let u = self.u32t();
        let t = if vector { self.b.type_vector(u, 3) } else { u };
        let key = format!("builtin{which}");
        let var = self.global(&key, |e| {
            let p = e.b.type_pointer(INPUT, t);
            let v = e.b.global_variable(p, INPUT);
            e.b.decorate(v, sb::decoration::BUILTIN, &[which]);
            v
        });
        let x = self.make(op::LOAD, t, &[var]);
        if vector { x } else { x }
    }

    fn set_binding(&mut self, v: Id, set: u32, binding: u32) {
        self.b.decorate(v, sb::decoration::DESCRIPTOR_SET, &[set]);
        self.b.decorate(v, sb::decoration::BINDING, &[binding]);
    }

    /// Set and binding of a handle's descriptor (heap arrays by type).
    fn place(&self, h: &Handle, heap_binding: u32) -> (u32, u32) {
        match h.src {
            Src::Heap(_, _, sampler) => (u32::from(sampler), heap_binding),
            Src::Bind(space, class, reg) => (2 + space, class * 256 + reg),
        }
    }

    /// A pointer to the handle's descriptor of type `elem` in `storage`;
    /// heap handles index a runtime array.
    fn descriptor(&mut self, ssa: &Ssa, h: &Handle, elem: Id, storage: u32, heap_binding: u32, key: &str) -> Result<(Id, Option<Id>), String> {
        let (set, binding) = self.place(h, heap_binding);
        let heap = matches!(h.src, Src::Heap(..));
        let name = format!("{key}/{set}/{binding}/{heap}");
        let var = self.global(&name, |e| {
            let t = if heap {
                e.caps.insert(sb::cap::RUNTIME_DESCRIPTOR_ARRAY);
                e.b.type_runtime_array(elem)
            } else {
                elem
            };
            let p = e.b.type_pointer(storage, t);
            let v = e.b.global_variable(p, storage);
            e.set_binding(v, set, binding);
            v
        });
        match h.src {
            Src::Heap(i, nonuniform, _) => {
                let idx = self.id(ssa, i)?;
                Ok((var, Some(idx)).map_nonuniform(self, nonuniform))
            }
            Src::Bind(..) => Ok((var, None)),
        }
    }

    fn image_type(&mut self, h: &Handle, depth: bool) -> Result<(Id, Id, bool), String> {
        let (dim, arrayed, ms) = image_dim(h.kind).ok_or_else(|| format!("resource kind {} as an image", h.kind))?;
        let ct = h.comp & 0xff;
        let float = !matches!(ct, 2 | 3 | 4 | 5 | 6 | 7);
        let comp = if float { self.f32t() } else { self.u32t() };
        let sampled = if h.uav { 2 } else { 1 };
        if dim == 0 {
            self.caps.insert(if h.uav { sb::cap::IMAGE_1D } else { sb::cap::SAMPLED_1D });
        }
        if dim == 5 {
            self.caps.insert(if h.uav { 47 } else { 46 });
        }
        if dim == 3 && arrayed {
            self.caps.insert(if h.uav { 34 } else { 45 });
        }
        if h.uav {
            self.caps.insert(sb::cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
            self.caps.insert(55);
        }
        let t = self.b.type_image_full(comp, dim, u32::from(depth), arrayed, ms, sampled, 0);
        Ok((t, comp, float))
    }

    /// The image of a handle, loaded.
    fn image(&mut self, ssa: &Ssa, h: &Handle, depth: bool) -> Result<(Id, Id, bool), String> {
        let (t, comp, float) = self.image_type(h, depth)?;
        let binding = 16 + h.kind * 4 + u32::from(h.uav) * 2 + u32::from(depth);
        let (var, idx) = self.descriptor(ssa, h, t, UNIFORM_CONSTANT, binding, &format!("img{t}"))?;
        let p = self.b.type_pointer(UNIFORM_CONSTANT, t);
        let ptr = match idx {
            Some(i) => self.make(op::ACCESS_CHAIN, p, &[var, i]),
            None => var,
        };
        let img = self.make(op::LOAD, t, &[ptr]);
        Ok((img, comp, float))
    }

    fn sampler(&mut self, ssa: &Ssa, h: &Handle) -> Result<Id, String> {
        let t = self.b.type_sampler();
        let (var, idx) = self.descriptor(ssa, h, t, UNIFORM_CONSTANT, 0, "sampler")?;
        let p = self.b.type_pointer(UNIFORM_CONSTANT, t);
        let ptr = match idx {
            Some(i) => self.make(op::ACCESS_CHAIN, p, &[var, i]),
            None => var,
        };
        Ok(self.make(op::LOAD, t, &[ptr]))
    }

    /// A pointer to dword `word` of a raw buffer handle.
    fn raw_dword(&mut self, ssa: &Ssa, h: &Handle, word: Id) -> Result<Id, String> {
        let u = self.u32t();
        let key = format!("raw{}", h.uav);
        let elem = match self.vars.get(&format!("rawtype{}", h.uav)) {
            Some(&t) => t,
            None => {
                let arr = self.b.type_runtime_array(u);
                if !self.vars.contains_key("rawarr") {
                    self.b.decorate(arr, sb::decoration::ARRAY_STRIDE, &[4]);
                    self.vars.insert("rawarr".into(), arr);
                }
                let st = self.b.type_struct(&[arr]);
                self.b.decorate(st, sb::decoration::BLOCK, &[]);
                self.b.member_decorate(st, 0, sb::decoration::OFFSET, &[0]);
                self.vars.insert(format!("rawtype{}", h.uav), st);
                st
            }
        };
        let (var, idx) = self.descriptor(ssa, h, elem, STORAGE_BUFFER, 2 + u32::from(h.uav), &key)?;
        let p = self.b.type_pointer(STORAGE_BUFFER, u);
        let zero = self.k(0);
        Ok(match idx {
            Some(i) => self.make(op::ACCESS_CHAIN, p, &[var, i, zero, word]),
            None => self.make(op::ACCESS_CHAIN, p, &[var, zero, word]),
        })
    }

    fn cbuffer_row(&mut self, ssa: &Ssa, h: &Handle, row: Id) -> Result<Id, String> {
        let u = self.u32t();
        let v4 = self.b.type_vector(u, 4);
        let elem = match self.vars.get("cbtype") {
            Some(&t) => t,
            None => {
                let n = self.k(4096);
                let arr = self.b.type_array(v4, n);
                self.b.decorate(arr, sb::decoration::ARRAY_STRIDE, &[16]);
                let st = self.b.type_struct(&[arr]);
                self.b.decorate(st, sb::decoration::BLOCK, &[]);
                self.b.member_decorate(st, 0, sb::decoration::OFFSET, &[0]);
                self.vars.insert("cbtype".into(), st);
                st
            }
        };
        let (var, idx) = self.descriptor(ssa, h, elem, UNIFORM, 1, "cb")?;
        let p = self.b.type_pointer(UNIFORM, v4);
        let zero = self.k(0);
        let ptr = match idx {
            Some(i) => self.make(op::ACCESS_CHAIN, p, &[var, i, zero, row]),
            None => self.make(op::ACCESS_CHAIN, p, &[var, zero, row]),
        };
        Ok(self.make(op::LOAD, v4, &[ptr]))
    }

    fn handle(&mut self, ssa: &Ssa, a: Arg) -> Result<Handle, String> {
        match self.val(ssa, a)? {
            Val::Handle(h) => Ok(h),
            v => Err(format!("{a:?} is not a resource handle ({v:?})")),
        }
    }

    /// A vector of `n` coordinates from scalar arguments.
    fn coords(&mut self, ssa: &Ssa, args: &[Arg], n: usize, float: bool) -> Result<Id, String> {
        let mut ids = Vec::new();
        for &a in &args[..n] {
            ids.push(self.id(ssa, a)?);
        }
        if n == 1 {
            return Ok(ids[0]);
        }
        let s = if float { self.f32t() } else { self.u32t() };
        let t = self.b.type_vector(s, n as u32);
        self.stats.vector_insts += 1;
        Ok(self.make(op::COMPOSITE_CONSTRUCT, t, &ids))
    }

    /// Constant texel offsets, when any is non-zero.
    fn offsets(&mut self, args: &[Arg], n: usize) -> Result<Option<Id>, String> {
        let mut vals = Vec::new();
        for &a in &args[..n] {
            if self.f.is_undef(a) {
                vals.push(0);
                continue;
            }
            vals.push(self.int_const(a).ok_or("a texel offset that is not a constant")? as i32);
        }
        if vals.iter().all(|&v| v == 0) {
            return Ok(None);
        }
        let i = self.b.type_int(32, true);
        let ks: Vec<Id> = vals.iter().map(|&v| self.b.constant(i, v as u32)).collect();
        if n == 1 {
            return Ok(Some(ks[0]));
        }
        let t = self.b.type_vector(i, n as u32);
        Ok(Some(self.b.constant_composite(t, &ks)))
    }

    /// The source vector of a lane: (id, width, components are floats).
    fn lane_source(&mut self, src: u32) -> Option<(Id, u8, bool)> {
        match self.vals.get(&src)? {
            Val::Id(x) => {
                let t = self.f.insts[src as usize].ty;
                Some((*x, t.lanes, self.f.is_float(t)))
            }
            Val::Multi { vec: Some((v, fl)), .. } => Some((*v, 4, *fl)),
            _ => None,
        }
    }

    fn extract_lane(&mut self, i: u32) -> Result<Id, String> {
        let (src, k) = self.lanes[&i];
        if let Some(Val::Multi { fields, .. }) = self.vals.get(&src)
            && let Some(&x) = fields.get(&u32::from(k))
        {
            return Ok(x);
        }
        let (v, _, vfloat) = self.lane_source(src).ok_or_else(|| format!("lane {k} of %{src} without a vector"))?;
        let ty = self.f.insts[i as usize].ty;
        let st = if vfloat { self.f32t() } else { self.u32t() };
        let st = if self.f.insts[src as usize].ty.lanes > 1 { self.ty(self.f.insts[src as usize].ty.elem())? } else { st };
        let x = self.make(op::COMPOSITE_EXTRACT, st, &[v, u32::from(k)]);
        let rt = self.ty(ty)?;
        Ok(if rt != st { self.make(op::BITCAST, rt, &[x]) } else { x })
    }

    /// Scalars that are lanes `0..n` (in some order) of one vector: that vector, or a shuffle of it.
    fn as_vector(&mut self, ssa: &Ssa, parts: &[Arg], want: Id) -> Result<Option<Id>, String> {
        let mut src = None;
        let mut ks = Vec::new();
        for &p in parts {
            let Arg::I(x) = ssa.resolve(p) else { return Ok(None) };
            let Some(&(s, k)) = self.lanes.get(&x) else { return Ok(None) };
            if src.is_some_and(|q| q != s) {
                return Ok(None);
            }
            src = Some(s);
            ks.push(u32::from(k));
        }
        let Some(s) = src else { return Ok(None) };
        let Some((v, w, _)) = self.lane_source(s) else { return Ok(None) };
        let vt = if self.f.insts[s as usize].ty.lanes > 1 { self.ty(self.f.insts[s as usize].ty)? } else { 0 };
        let et_ok = vt == want || {
            // a vec4 result: compare component types
            let n = parts.len() as u32;
            let (_, _, fl) = self.lane_source(s).expect("source");
            let c = if fl { self.f32t() } else { self.u32t() };
            self.b.type_vector(c, n) == want || (n == 1 && c == want)
        };
        if !et_ok {
            return Ok(None);
        }
        if parts.len() as u8 == w && ks.iter().enumerate().all(|(j, &k)| k == j as u32) {
            return Ok(Some(v));
        }
        let mut ops = vec![v, v];
        ops.extend(ks);
        self.stats.vector_insts += 1;
        Ok(Some(self.make(79, want, &ops)))
    }

    fn multi(&mut self, i: u32, vec: Id, float: bool) {
        self.vals.insert(i, Val::Multi { fields: HashMap::new(), vec: Some((vec, float)) });
    }
}

trait NonUniform {
    fn map_nonuniform(self, e: &mut E<'_>, on: bool) -> Self;
}

impl NonUniform for (Id, Option<Id>) {
    fn map_nonuniform(self, e: &mut E<'_>, on: bool) -> Self {
        if on && let Some(i) = self.1 && e.nonuniform.insert(i) {
            e.caps.insert(5301);
            e.b.decorate(i, 5300, &[]);
        }
        self
    }
}

/// SPIR-V block order: reached blocks in reverse post-order, then merge and
/// continue blocks nothing reaches (they must still exist), unreachable.
fn order(c: &LCfg) -> (LCfg, Vec<bool>) {
    let n = c.blocks.len();
    let mut ord = Vec::new();
    let mut seen = vec![false; n];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(&mut (b, ref mut k)) = stack.last_mut() {
        let s = c.succ(b);
        if *k < s.len() {
            let x = s[*k];
            *k += 1;
            if !seen[x] {
                seen[x] = true;
                stack.push((x, 0));
            }
        } else {
            ord.push(b);
            stack.pop();
        }
    }
    ord.reverse();
    let reached = ord.len();
    // blocks a reached construct names
    let mut keep = vec![false; n];
    for k in &c.constructs {
        let (h, ms) = match *k {
            Construct::Selection { header, merge } => (header, vec![merge]),
            Construct::Loop { header, merge, cont } => (header, vec![merge, cont]),
        };
        if seen[h] {
            for m in ms {
                if !seen[m] {
                    keep[m] = true;
                }
            }
        }
    }
    for (b, &k) in keep.iter().enumerate() {
        if k {
            ord.push(b);
        }
    }
    let mut new = vec![usize::MAX; n];
    for (i, &b) in ord.iter().enumerate() {
        new[b] = i;
    }
    let live: Vec<bool> = (0..ord.len()).map(|i| i < reached).collect();
    let blocks = ord
        .iter()
        .enumerate()
        .map(|(i, &b)| crate::linear::LBlock {
            insts: if live[i] { c.blocks[b].insts.clone() } else { Vec::new() },
            term: if live[i] {
                c.blocks[b].term.map(|t| match t {
                    LTerm::Br(x) => LTerm::Br(new[x]),
                    LTerm::CondBr(a, x, y) => LTerm::CondBr(a, new[x], new[y]),
                    LTerm::Ret => LTerm::Ret,
                })
            } else {
                None
            },
        })
        .collect();
    let constructs = c
        .constructs
        .iter()
        .filter_map(|k| match *k {
            Construct::Selection { header, merge } if seen[header] => Some(Construct::Selection { header: new[header], merge: new[merge] }),
            Construct::Loop { header, merge, cont } if seen[header] => Some(Construct::Loop { header: new[header], merge: new[merge], cont: new[cont] }),
            _ => None,
        })
        .collect();
    (LCfg { blocks, constructs }, live)
}

/// SPIR-V words of the program, and counts.
pub fn lower(f: &Func, threads: [u32; 3]) -> Result<(Vec<u32>, Stats), String> {
    let mut f = f.clone();
    let (c, live) = order(&linearize(&f, true, false));
    let mut ssa = Ssa::new(&mut f, &c);
    let mut args: HashMap<u32, Vec<Arg>> = HashMap::new();
    let mut conds: Vec<Option<Arg>> = vec![None; c.blocks.len()];
    for (b, bl) in c.blocks.iter().enumerate() {
        for (k, &i) in bl.insts.iter().enumerate() {
            let op = f.insts[i as usize].op.clone();
            if matches!(op, Op::VarGet(_) | Op::VarSet(..)) {
                continue;
            }
            let a: Vec<Arg> = Func::args(&op).into_iter().map(|a| ssa.read(&mut f, a, b, k)).collect();
            args.insert(i, a);
        }
        if let Some(LTerm::CondBr(a, ..)) = bl.term {
            conds[b] = Some(ssa.read(&mut f, a, b, bl.insts.len()));
        }
    }
    ssa.prune(&f);
    // the new phis as instructions, so their types can be asked
    assert_eq!(f.insts.len() as u32, ssa.phi_base);
    for p in &ssa.phis {
        f.insts.push(crate::ir::Inst { ty: p.1, op: Op::Pack(Vec::new()) });
    }
    let mut e = E {
        f: &f,
        b: Builder::new(),
        body: Body::default(),
        glsl: 0,
        vals: HashMap::new(),
        labels: Vec::new(),
        types: HashMap::new(),
        vars: HashMap::new(),
        interface: Vec::new(),
        caps: Default::default(),
        stats: Stats::default(),
        splats: HashMap::new(),
        nonuniform: Default::default(),
        lanes: HashMap::new(),
        scalar_use: Default::default(),
        cur_block: 0,
        globals: HashMap::new(),
    };
    e.glsl = e.b.glsl();
    // lanes some use needs as scalars (a pack of one vector's lanes, or a
    // texel of them, takes the vector instead)
    for (&u, ua) in &args {
        let packs = matches!(f.insts[u as usize].op, Op::Pack(_) | Op::Call { op: DxOp::TextureStore | DxOp::BufferStore, .. });
        for &x in ua {
            if let Arg::I(v) = ssa.resolve(x)
                && matches!(f.insts[v as usize].op, Op::Lane(..) | Op::Field(..))
                && !packs
            {
                e.scalar_use.insert(v);
            }
        }
    }
    for c in conds.iter().flatten() {
        if let Arg::I(v) = ssa.resolve(*c) {
            e.scalar_use.insert(v);
        }
    }
    for p in &ssa.phis {
        for &o in &p.2 {
            if let Arg::I(v) = ssa.resolve(o) {
                e.scalar_use.insert(v);
            }
        }
    }
    e.caps.insert(sb::cap::SHADER);
    // group-shared memory
    for (g, gl) in f.snapshot.globals.iter().enumerate() {
        if gl.space != 3 {
            let Some(init) = gl.init else { continue };
            let t = arr_type(&mut e, gl.ty)?;
            let k = const_tree(&mut e, init, gl.ty)?;
            let p = e.b.type_pointer(6, t);
            let v = e.b.global_variable_init(p, 6, k);
            e.interface.push(v);
            e.globals.insert(g as u32, v);
            continue;
        }
        let t = arr_type(&mut e, gl.ty)?;
        let p = e.b.type_pointer(WORKGROUP, t);
        let v = e.b.global_variable(p, WORKGROUP);
        e.interface.push(v);
        e.globals.insert(g as u32, v);
    }
    let labels: Vec<Id> = (0..c.blocks.len()).map(|_| e.b.id()).collect();
    e.labels = labels.clone();
    // phis get their ids first (a phi may name a value made later)
    let mut phi_ids: HashMap<u32, Id> = HashMap::new();
    for (k, _) in ssa.phis.iter().enumerate() {
        let id = ssa.phi_base + k as u32;
        if !ssa.alias.contains_key(&id) {
            let x = e.b.id();
            phi_ids.insert(id, x);
            e.vals.insert(id, Val::Id(x));
        }
    }
    let void = e.b.type_void();
    let fnty = e.b.type_function(void, &[]);
    let main = e.b.id();
    e.body.put(op::FUNCTION, &[void, main, 0, fnty]);
    // values defined in a block may be used by phis of blocks before it in
    // order (loop back edges): pre-assign every result id
    for &i in args.keys() {
        let ty = f.insts[i as usize].ty;
        if is_value(&f, ty) && !e.vals.contains_key(&i) {
            // filled in when made
        }
    }
    let mut pending_phis: Vec<(usize, Vec<u32>)> = Vec::new();
    for (b, bl) in c.blocks.iter().enumerate() {
        e.cur_block = b;
        e.put(op::LABEL, &[labels[b]]);
        if !live[b] {
            e.put(255, &[]);
            continue;
        }
        // phis: operands filled after every block is made
        for (k, p) in ssa.phis.iter().enumerate() {
            let id = ssa.phi_base + k as u32;
            if p.0 != b || ssa.alias.contains_key(&id) {
                continue;
            }
            let t = e.ty(p.1)?;
            let mut words = vec![t, phi_ids[&id]];
            for (j, &o) in p.2.iter().enumerate() {
                words.push(o_placeholder(o));
                words.push(labels[ssa.preds[b][j]]);
            }
            let _ = &mut words;
            pending_phis.push((e.body.code.len(), words.clone()));
            e.put(op::PHI, &words);
        }
        for &i in &bl.insts {
            let Some(a) = args.get(&i).cloned() else { continue };
            emit(&mut e, &ssa, i, &a)?;
        }
        if let Some(Construct::Selection { merge, .. }) = c.constructs.iter().find(|k| matches!(k, Construct::Selection { header, .. } if *header == b)) {
            e.put(op::SELECTION_MERGE, &[labels[*merge], 0]);
        }
        if let Some(Construct::Loop { merge, cont, .. }) = c.constructs.iter().find(|k| matches!(k, Construct::Loop { header, .. } if *header == b)) {
            e.put(op::LOOP_MERGE, &[labels[*merge], labels[*cont], 0]);
        }
        match bl.term.expect("ends") {
            LTerm::Br(x) => e.put(op::BRANCH, &[labels[x]]),
            LTerm::CondBr(_, x, y) => {
                let cnd = e.id(&ssa, conds[b].expect("cond"))?;
                e.put(op::BRANCH_CONDITIONAL, &[cnd, labels[x], labels[y]]);
            }
            LTerm::Ret => e.put(op::RETURN, &[]),
        }
    }
    e.put(op::FUNCTION_END, &[]);
    // fill phi operands
    for (k, p) in ssa.phis.iter().enumerate() {
        let id = ssa.phi_base + k as u32;
        if ssa.alias.contains_key(&id) {
            continue;
        }
        let mut ops = Vec::new();
        for &o in &p.2 {
            ops.push(e.id(&ssa, o)?);
        }
        // find this phi's words: [count|op, type, id, v, l, ...]
        let want = phi_ids[&id];
        let code = &mut e.body.code;
        let mut at = 0;
        while at < code.len() {
            let n = (code[at] >> 16) as usize;
            if code[at] & 0xffff == u32::from(op::PHI) && code[at + 2] == want {
                for (j, &v) in ops.iter().enumerate() {
                    code[at + 3 + 2 * j] = v;
                }
                break;
            }
            at += n;
        }
    }
    let _ = pending_phis;
    // module
    let stats_insts = e.stats.function_insts;
    for &c in &e.caps.clone() {
        e.b.capability(c);
    }
    e.b.memory_model(0, 1);
    let iface = e.interface.clone();
    e.b.entry_point(5, main, "main", &iface);
    e.b.execution_mode(main, 17, &threads);
    let mut stats = e.stats.clone();
    stats.function_insts = stats_insts;
    let words = e.b.finish(&e.body.code);
    stats.words = words.len();
    Ok((words, stats))
}

fn o_placeholder(_: Arg) -> u32 {
    0
}

fn is_value(f: &Func, t: Ty) -> bool {
    !matches!(f.types.get(t.base as usize), Some(TyDef::Void | TyDef::Struct(..) | TyDef::Ptr(..) | TyDef::Func(..) | TyDef::Array(..)) | None)
}

/// A constant (aggregate or scalar) as a SPIR-V constant of the type `t`.
fn const_tree(e: &mut E<'_>, c: u32, t: u32) -> Result<Id, String> {
    match (e.f.consts[c as usize].1.clone(), e.f.types.get(t as usize).cloned()) {
        (ConstDef::Aggregate(parts), Some(TyDef::Array(_, el))) => {
            let mut ids = Vec::new();
            for p in parts {
                ids.push(const_tree(e, p, el)?);
            }
            let at = arr_type(e, t)?;
            Ok(e.b.constant_composite(at, &ids))
        }
        _ => e.konst(c),
    }
}

fn arr_type(e: &mut E<'_>, t: u32) -> Result<Id, String> {
    if let Some(&x) = e.types.get(&(t, 0)) {
        return Ok(x);
    }
    match e.f.types.get(t as usize).cloned() {
        Some(TyDef::Array(n, el)) => {
            let el = arr_type(e, el)?;
            let k = e.k(n);
            let x = e.b.type_array(el, k);
            e.types.insert((t, 0), x);
            Ok(x)
        }
        _ => e.ty(Ty::scalar(t)),
    }
}

/// The SPIR-V of one instruction.
fn emit(e: &mut E<'_>, ssa: &Ssa, i: u32, a: &[Arg]) -> Result<(), String> {
    let f = e.f;
    let inst = &f.insts[i as usize];
    let ty = inst.ty;
    let n = ty.lanes;
    let rt = if is_value(f, ty) { Some(e.ty(ty)?) } else { None };
    let float = f.is_float(ty);
    let bool_ = f.int_bits(ty) == Some(1);
    let res = |e: &mut E<'_>, x: Id| {
        if n > 1 {
            e.stats.vector_insts += 1;
        }
        e.vals.insert(i, Val::Id(x));
    };
    match &inst.op {
        Op::Bin(code, ..) => {
            let (x, y) = (e.vid(ssa, a[0], n)?, e.vid(ssa, a[1], n)?);
            let rt = rt.expect("value");
            let opc = match (*code, float, bool_) {
                (0, true, _) => op::F_ADD,
                (0, false, _) => op::I_ADD,
                (1, true, _) => op::F_SUB,
                (1, false, _) => op::I_SUB,
                (2, true, _) => op::F_MUL,
                (2, false, _) => op::I_MUL,
                (3, true, _) | (4, true, _) => op::F_DIV,
                (3, false, _) => 134,
                (4, false, _) => 135,
                (5, false, _) => 137,
                (5, true, _) => 140,
                (7, ..) => op::SHIFT_LEFT_LOGICAL,
                (8, ..) => op::SHIFT_RIGHT_LOGICAL,
                (9, ..) => op::SHIFT_RIGHT_ARITHMETIC,
                (10, _, true) => op::LOGICAL_AND,
                (11, _, true) => op::LOGICAL_OR,
                (12, _, true) => 165,
                (10, ..) => op::BITWISE_AND,
                (11, ..) => op::BITWISE_OR,
                (12, ..) => op::BITWISE_XOR,
                c => return Err(format!("binary {c:?}")),
            };
            // DXIL shifts take the count modulo the width; SPIR-V leaves an
            // oversized count undefined: mask a count that is not a constant
            let y = if matches!(*code, 7..=9) && e.int_const(a[1]).is_none_or(|k| !(0..i64::from(f.int_bits(ty).unwrap_or(32))).contains(&k)) {
                let bits = f.int_bits(ty).unwrap_or(32);
                let st = e.ty(ty)?;
                let et = e.ty(Ty::scalar(ty.base))?;
                let m = if bits == 64 { e.b.constant64(et, 63) } else { e.b.constant(et, bits - 1) };
                let m = if n > 1 { let parts = vec![m; n as usize]; e.b.constant_composite(st, &parts) } else { m };
                e.make(op::BITWISE_AND, st, &[y, m])
            } else {
                y
            };
            let r = e.make(opc, rt, &[x, y]);
            res(e, r);
        }
        Op::Cmp(p, ..) => {
            let ot = f.ty_of(ssa.resolve(a[0]));
            let (x, y) = (e.vid(ssa, a[0], n)?, e.vid(ssa, a[1], n)?);
            let opf = f.is_float(ot);
            let obool = f.int_bits(ot) == Some(1);
            let opc = match (*p, opf, obool) {
                (32, _, true) => 164,
                (33, _, true) => 165,
                (1, ..) => op::F_ORD_EQUAL,
                (2, ..) => op::F_ORD_GREATER_THAN,
                (3, ..) => op::F_ORD_GREATER_THAN_EQUAL,
                (4, ..) => op::F_ORD_LESS_THAN,
                (5, ..) => op::F_ORD_LESS_THAN_EQUAL,
                (6, ..) => op::F_ORD_NOT_EQUAL,
                (9, ..) => op::F_UNORD_EQUAL,
                (10, ..) => op::F_UNORD_GREATER_THAN,
                (11, ..) => op::F_UNORD_GREATER_THAN_EQUAL,
                (12, ..) => op::F_UNORD_LESS_THAN,
                (13, ..) => op::F_UNORD_LESS_THAN_EQUAL,
                (14, ..) => op::F_UNORD_NOT_EQUAL,
                (7, ..) | (8, ..) => {
                    // ordered / unordered: neither / either is NaN
                    let bt = rt.expect("bool");
                    let nx = e.make(op::IS_NAN, bt, &[x]);
                    let ny = e.make(op::IS_NAN, bt, &[y]);
                    let any = e.make(op::LOGICAL_OR, bt, &[nx, ny]);
                    let r = if *p == 8 { any } else { e.make(op::LOGICAL_NOT, bt, &[any]) };
                    res(e, r);
                    return Ok(());
                }
                (32, ..) => op::I_EQUAL,
                (33, ..) => op::I_NOT_EQUAL,
                (34, ..) => op::U_GREATER_THAN,
                (35, ..) => op::U_GREATER_THAN_EQUAL,
                (36, ..) => op::U_LESS_THAN,
                (37, ..) => op::U_LESS_THAN_EQUAL,
                (38, ..) => op::S_GREATER_THAN,
                (39, ..) => op::S_GREATER_THAN_EQUAL,
                (40, ..) => op::S_LESS_THAN,
                (41, ..) => op::S_LESS_THAN_EQUAL,
                c => return Err(format!("compare {c:?}")),
            };
            let r = e.make(opc, rt.expect("bool"), &[x, y]);
            res(e, r);
        }
        Op::Select(..) => {
            let c = if f.ty_of(ssa.resolve(a[0])).lanes == n { e.id(ssa, a[0])? } else { e.id(ssa, a[0])? };
            let (x, y) = (e.vid(ssa, a[1], n)?, e.vid(ssa, a[2], n)?);
            let r = e.make(op::SELECT, rt.expect("value"), &[c, x, y]);
            res(e, r);
        }
        Op::Cast(code, _) => {
            let src = f.ty_of(ssa.resolve(a[0]));
            let x = e.id(ssa, a[0])?;
            let rt = rt.expect("value");
            let sbool = f.int_bits(src) == Some(1);
            let r = match *code {
                0 if bool_ => {
                    let et = e.ty(src.elem())?;
                    let one = e.b.constant(et, 1);
                    let zero = e.b.constant(et, 0);
                    let st = e.ty(src)?;
                    let (one, zero) = if n > 1 { let o = vec![one; n as usize]; let z = vec![zero; n as usize]; (e.b.constant_composite(st, &o), e.b.constant_composite(st, &z)) } else { (one, zero) };
                    let m = e.make(op::BITWISE_AND, st, &[x, one]);
                    e.make(op::I_NOT_EQUAL, rt, &[m, zero])
                }
                1 | 2 | 5 | 6 if sbool => {
                    let et = e.ty(ty.elem())?;
                    let (t1, t0) = match *code {
                        1 => (e.b.constant(et, 1), e.b.constant(et, 0)),
                        2 => (e.b.constant(et, u32::MAX), e.b.constant(et, 0)),
                        5 => (e.b.constant(et, 1f32.to_bits()), e.b.constant(et, 0)),
                        _ => (e.b.constant(et, (-1f32).to_bits()), e.b.constant(et, 0)),
                    };
                    let (t1, t0) = if n > 1 { let o = vec![t1; n as usize]; let z = vec![t0; n as usize]; (e.b.constant_composite(rt, &o), e.b.constant_composite(rt, &z)) } else { (t1, t0) };
                    e.make(op::SELECT, rt, &[x, t1, t0])
                }
                0 | 1 => e.make(op::U_CONVERT, rt, &[x]),
                2 => e.make(114, rt, &[x]),
                3 => e.make(op::CONVERT_F_TO_U, rt, &[x]),
                4 => e.make(op::CONVERT_F_TO_S, rt, &[x]),
                5 => e.make(op::CONVERT_U_TO_F, rt, &[x]),
                6 => e.make(op::CONVERT_S_TO_F, rt, &[x]),
                7 | 8 => e.make(op::F_CONVERT, rt, &[x]),
                11 => e.make(op::BITCAST, rt, &[x]),
                c => return Err(format!("cast {c}")),
            };
            res(e, r);
        }
        Op::Pack(_) => {
            let want = rt.expect("vector");
            if let Some(v) = e.as_vector(ssa, a, want)? {
                e.vals.insert(i, Val::Id(v));
                return Ok(());
            }
            let mut ids = Vec::new();
            for &p in a {
                ids.push(e.id(ssa, p)?);
            }
            let r = e.make(op::COMPOSITE_CONSTRUCT, want, &ids);
            res(e, r);
        }
        Op::Lane(_, k) => {
            let Arg::I(src) = ssa.resolve(a[0]) else { return Err("a lane of a constant".into()) };
            e.lanes.insert(i, (src, *k));
            if e.scalar_use.contains(&i) {
                let x = e.extract_lane(i)?;
                e.vals.insert(i, Val::Id(x));
            }
        }
        Op::Field(_, k) => {
            let Arg::I(src) = ssa.resolve(a[0]) else { return Err("a field of a constant".into()) };
            match e.val(ssa, a[0])? {
                Val::Multi { fields, vec } => {
                    if let Some(&x) = fields.get(k) {
                        e.vals.insert(i, Val::Id(x));
                    } else if vec.is_some() {
                        e.lanes.insert(i, (src, *k as u8));
                        if e.scalar_use.contains(&i) {
                            let x = e.extract_lane(i)?;
                            e.vals.insert(i, Val::Id(x));
                        }
                    } else {
                        return Err(format!("field {k} of a result without it"));
                    }
                }
                v => return Err(format!("field of {v:?}")),
            }
        }
        Op::Gep(_, _, _) => {
            let base = e.id(ssa, a[0])?;
            let mut idx = Vec::new();
            for &x in &a[2..] {
                idx.push(e.id(ssa, x)?);
            }
            let et = e.ty(Ty::scalar(pointee_scalar(f, ssa, a[0])?))?;
            let sc = match ssa.resolve(a[0]) {
                Arg::X(crate::bridge::Val::Global(g)) if f.snapshot.globals[g as usize].space != 3 => 6,
                _ => WORKGROUP,
            };
            let p = e.b.type_pointer(sc, et);
            let mut ops = vec![base];
            ops.extend(idx);
            let r = e.make(op::ACCESS_CHAIN, p, &ops);
            e.vals.insert(i, Val::Id(r));
        }
        Op::Load(_) => {
            let p = e.id(ssa, a[0])?;
            let r = e.make(op::LOAD, rt.expect("value"), &[p]);
            res(e, r);
        }
        Op::Store(..) => {
            let (p, v) = (e.id(ssa, a[0])?, e.id(ssa, a[1])?);
            e.put(op::STORE, &[p, v]);
        }
        Op::Rmw(r, ..) => {
            let (p, v) = (e.id(ssa, a[0])?, e.id(ssa, a[1])?);
            let opc = rmw_op(*r)?;
            let sc = e.k(sb::SCOPE_WORKGROUP);
            let sem = e.k(0);
            let x = e.make(opc, rt.expect("value"), &[p, sc, sem, v]);
            res(e, x);
        }
        Op::CmpXchg(..) => {
            let (p, x, y) = (e.id(ssa, a[0])?, e.id(ssa, a[1])?, e.id(ssa, a[2])?);
            let u = e.u32t();
            let sc = e.k(sb::SCOPE_WORKGROUP);
            let sem = e.k(0);
            let old = e.make(op::ATOMIC_COMPARE_EXCHANGE, u, &[p, sc, sem, sem, y, x]);
            let bt = e.b.type_bool();
            let ok = e.make(op::I_EQUAL, bt, &[old, x]);
            e.vals.insert(i, Val::Multi { fields: HashMap::from([(0, old), (1, ok)]), vec: None });
        }
        Op::Call { op: dop, func, .. } => call(e, ssa, i, *dop, *func, a, rt, n)?,
        o => return Err(format!("{o:?} in the SPIR-V lowering")),
    }
    Ok(())
}

fn pointee_scalar(f: &Func, ssa: &Ssa, p: Arg) -> Result<u32, String> {
    // a group-shared array's element type
    let t = match ssa.resolve(p) {
        Arg::X(crate::bridge::Val::Global(g)) => f.snapshot.globals[g as usize].ty,
        _ => return Err("a pointer that is not a group-shared array".into()),
    };
    let mut t = t;
    while let Some(TyDef::Array(_, el)) = f.types.get(t as usize) {
        t = *el;
    }
    Ok(t)
}

fn rmw_op(r: u8) -> Result<u16, String> {
    Ok(match r {
        0 => op::ATOMIC_EXCHANGE,
        1 => op::ATOMIC_I_ADD,
        2 => op::ATOMIC_I_SUB,
        3 => op::ATOMIC_AND,
        5 => op::ATOMIC_OR,
        6 => op::ATOMIC_XOR,
        7 => op::ATOMIC_S_MAX,
        8 => op::ATOMIC_S_MIN,
        9 => op::ATOMIC_U_MAX,
        10 => op::ATOMIC_U_MIN,
        x => return Err(format!("atomic {x}")),
    })
}

#[allow(clippy::too_many_arguments)]
fn call(e: &mut E<'_>, ssa: &Ssa, i: u32, dop: DxOp, func: u32, a: &[Arg], rt: Option<Id>, n: u8) -> Result<(), String> {
    use sb::glsl as g;
    let f = e.f;
    let one = |e: &mut E<'_>, inst: u32| -> Result<(), String> {
        let x = e.vid(ssa, a[0], n)?;
        let r = e.ext(rt.expect("value"), inst, &[x]);
        if n > 1 {
            e.stats.vector_insts += 1;
        }
        e.vals.insert(i, Val::Id(r));
        Ok(())
    };
    let two = |e: &mut E<'_>, inst: u32| -> Result<(), String> {
        let (x, y) = (e.vid(ssa, a[0], n)?, e.vid(ssa, a[1], n)?);
        let r = e.ext(rt.expect("value"), inst, &[x, y]);
        if n > 1 {
            e.stats.vector_insts += 1;
        }
        e.vals.insert(i, Val::Id(r));
        Ok(())
    };
    match dop {
        DxOp::FAbs => one(e, g::F_ABS)?,
        DxOp::Saturate => {
            let x = e.vid(ssa, a[0], n)?;
            let st = e.ty(Ty::scalar(f.ty_of(ssa.resolve(a[0])).base))?;
            let (z, o) = if f.types.get(f.ty_of(ssa.resolve(a[0])).base as usize) == Some(&TyDef::Half) {
                (e.b.constant(st, 0), e.b.constant(st, 0x3c00))
            } else {
                (e.b.constant(st, 0), e.b.constant(st, 1f32.to_bits()))
            };
            let rtt = rt.expect("value");
            let (z, o) = if n > 1 { let zz = vec![z; n as usize]; let oo = vec![o; n as usize]; (e.b.constant_composite(rtt, &zz), e.b.constant_composite(rtt, &oo)) } else { (z, o) };
            let r = e.ext(rtt, g::N_CLAMP, &[x, z, o]);
            if n > 1 {
                e.stats.vector_insts += 1;
            }
            e.vals.insert(i, Val::Id(r));
        }
        DxOp::Sqrt => one(e, g::SQRT)?,
        DxOp::Rsqrt => one(e, g::INVERSE_SQRT)?,
        DxOp::Frc => one(e, g::FRACT)?,
        DxOp::Exp => one(e, g::EXP2)?,
        DxOp::Log => one(e, g::LOG2)?,
        DxOp::Sin => one(e, g::SIN)?,
        DxOp::Cos => one(e, g::COS)?,
        DxOp::RoundNe => one(e, g::ROUND_EVEN)?,
        DxOp::RoundNi => one(e, g::FLOOR)?,
        DxOp::RoundPi => one(e, g::CEIL)?,
        DxOp::RoundZ => one(e, g::TRUNC)?,
        DxOp::FMax => two(e, g::N_MAX)?,
        DxOp::FMin => two(e, g::N_MIN)?,
        DxOp::IMax => two(e, g::S_MAX)?,
        DxOp::IMin => two(e, g::S_MIN)?,
        DxOp::UMax => two(e, g::U_MAX)?,
        DxOp::UMin => two(e, g::U_MIN)?,
        DxOp::FMad | DxOp::Fma => {
            let (x, y, z) = (e.vid(ssa, a[0], n)?, e.vid(ssa, a[1], n)?, e.vid(ssa, a[2], n)?);
            let r = e.ext(rt.expect("value"), g::FMA, &[x, y, z]);
            if dop == DxOp::FMad {
                e.stats.approximations += 1;
            }
            if n > 1 {
                e.stats.vector_insts += 1;
            }
            e.vals.insert(i, Val::Id(r));
        }
        DxOp::IMad | DxOp::UMad => {
            let (x, y, z) = (e.vid(ssa, a[0], n)?, e.vid(ssa, a[1], n)?, e.vid(ssa, a[2], n)?);
            let t = rt.expect("value");
            let m = e.make(op::I_MUL, t, &[x, y]);
            let r = e.make(op::I_ADD, t, &[m, z]);
            e.vals.insert(i, Val::Id(r));
        }
        DxOp::Ubfe | DxOp::Ibfe | DxOp::Bfi => {
            // DXIL: width and offset modulo 32; an extract of width 0 is 0, one
            // past bit 31 is a plain shift; an insert of width w at o replaces
            // those bits
            let t = rt.expect("value");
            let et = e.ty(Ty::scalar(f.insts[i as usize].ty.base))?;
            let splat = |e: &mut E<'_>, x: Id| if n > 1 { let v = vec![x; n as usize]; e.b.constant_composite(t, &v) } else { x };
            let consts = (e.int_const(a[0]), e.int_const(a[1]));
            if let (Some(w), Some(o)) = consts {
                let (w, o) = ((w & 31) as u32, (o & 31) as u32);
                let r = if dop == DxOp::Bfi {
                    let (src, dst) = (e.vid(ssa, a[2], n)?, e.vid(ssa, a[3], n)?);
                    let w = w.min(32 - o);
                    let (ko, kw) = (e.k(o), e.k(w));
                    e.make(201, t, &[dst, src, ko, kw])
                } else {
                    let v = e.vid(ssa, a[2], n)?;
                    if w == 0 {
                        let z = e.b.constant(et, 0);
                        splat(e, z)
                    } else if w + o < 32 {
                        let (ko, kw) = (e.k(o), e.k(w));
                        e.make(if dop == DxOp::Ubfe { 203 } else { 202 }, t, &[v, ko, kw])
                    } else {
                        let ko = e.b.constant(et, o);
                        let ko = splat(e, ko);
                        e.make(if dop == DxOp::Ubfe { op::SHIFT_RIGHT_LOGICAL } else { op::SHIFT_RIGHT_ARITHMETIC }, t, &[v, ko])
                    }
                };
                e.vals.insert(i, Val::Id(r));
                return Ok(());
            }
            let (w, o) = (e.vid(ssa, a[0], n)?, e.vid(ssa, a[1], n)?);
            let k31 = e.b.constant(et, 31);
            let k31 = splat(e, k31);
            let wm = e.make(op::BITWISE_AND, t, &[w, k31]);
            let om = e.make(op::BITWISE_AND, t, &[o, k31]);
            let r = if dop == DxOp::Bfi {
                let (src, dst) = (e.vid(ssa, a[2], n)?, e.vid(ssa, a[3], n)?);
                let one = e.b.constant(et, 1);
                let one = splat(e, one);
                let m0 = e.make(op::SHIFT_LEFT_LOGICAL, t, &[one, wm]);
                let m1 = e.make(op::I_SUB, t, &[m0, one]);
                let m = e.make(op::SHIFT_LEFT_LOGICAL, t, &[m1, om]);
                let s = e.make(op::SHIFT_LEFT_LOGICAL, t, &[src, om]);
                let s = e.make(op::BITWISE_AND, t, &[s, m]);
                let nm = e.make(op::NOT, t, &[m]);
                let d = e.make(op::BITWISE_AND, t, &[dst, nm]);
                e.make(op::BITWISE_OR, t, &[s, d])
            } else {
                let v = e.vid(ssa, a[2], n)?;
                let bt = e.b.type_bool();
                let bt = if n > 1 { e.b.type_vector(bt, u32::from(n)) } else { bt };
                let sum = e.make(op::I_ADD, t, &[wm, om]);
                let k32 = e.b.constant(et, 32);
                let k32 = splat(e, k32);
                let lt = e.make(op::U_LESS_THAN, bt, &[sum, k32]);
                let ex = e.make(if dop == DxOp::Ubfe { 203 } else { 202 }, t, &[v, om, wm]);
                let sh = e.make(if dop == DxOp::Ubfe { op::SHIFT_RIGHT_LOGICAL } else { op::SHIFT_RIGHT_ARITHMETIC }, t, &[v, om]);
                let r1 = e.make(op::SELECT, t, &[lt, ex, sh]);
                let z = e.b.constant(et, 0);
                let z = splat(e, z);
                let is0 = e.make(op::I_EQUAL, bt, &[wm, z]);
                e.make(op::SELECT, t, &[is0, z, r1])
            };
            e.vals.insert(i, Val::Id(r));
        }
        DxOp::CountBits => {
            let x = e.vid(ssa, a[0], n)?;
            let r = e.make(op::BIT_COUNT, rt.expect("value"), &[x]);
            e.vals.insert(i, Val::Id(r));
        }
        DxOp::FirstbitLo => one(e, g::FIND_I_LSB)?,
        DxOp::FirstbitHi => {
            // counted from the top; -1 for no bit
            let x = e.vid(ssa, a[0], n)?;
            let t = rt.expect("value");
            let m = e.ext(t, g::FIND_U_MSB, &[x]);
            let k31 = e.k(31);
            let s = e.make(op::I_SUB, t, &[k31, m]);
            let none = e.k(u32::MAX);
            let bt = e.b.type_bool();
            let z = e.make(op::I_EQUAL, bt, &[m, none]);
            let r = e.make(op::SELECT, t, &[z, none, s]);
            e.vals.insert(i, Val::Id(r));
        }
        DxOp::Other(30) => {
            let x = e.vid(ssa, a[0], n)?;
            let r = e.make(op::BIT_REVERSE, rt.expect("value"), &[x]);
            e.vals.insert(i, Val::Id(r));
        }
        DxOp::LegacyF16ToF32 => {
            let x = e.id(ssa, a[0])?;
            let f32t = e.f32t();
            let v2 = e.b.type_vector(f32t, 2);
            let u = e.ext(v2, 62, &[x]);
            let r = e.make(op::COMPOSITE_EXTRACT, f32t, &[u, 0]);
            e.stats.approximations += 1;
            e.vals.insert(i, Val::Id(r));
        }
        DxOp::LegacyF32ToF16 => {
            let x = e.id(ssa, a[0])?;
            let f32t = e.f32t();
            let v2 = e.b.type_vector(f32t, 2);
            let z = e.b.constant(f32t, 0);
            let p = e.make(op::COMPOSITE_CONSTRUCT, v2, &[x, z]);
            let u = e.u32t();
            let r = e.ext(u, g::PACK_HALF_2X16, &[p]);
            e.stats.approximations += 1;
            e.vals.insert(i, Val::Id(r));
        }
        DxOp::CreateHandleFromHeap => {
            let sampler = e.int_const(a[1]).unwrap_or(0) != 0;
            let nonuniform = e.int_const(a[2]).unwrap_or(0) != 0;
            e.vals.insert(i, Val::Raw(Src::Heap(a[0], nonuniform, sampler)));
        }
        DxOp::CreateHandleFromBinding => {
            let bind: Vec<i64> = match ssa.resolve(a[0]) {
                Arg::C(c) => match &f.consts[c as usize].1 {
                    ConstDef::Aggregate(parts) => parts
                        .iter()
                        .map(|&p| match f.consts[p as usize].1 {
                            ConstDef::Int(x) => x,
                            _ => 0,
                        })
                        .collect(),
                    _ => return Err("a binding that is not a constant".into()),
                },
                _ => return Err("a binding that is not a constant".into()),
            };
            let idx = e.int_const(a[1]).ok_or("a binding index that is not a constant")?;
            let reg = (idx as u32).max(bind[0] as u32);
            e.vals.insert(i, Val::Raw(Src::Bind(bind[2] as u32, bind.get(3).copied().unwrap_or(0) as u32, reg)));
        }
        DxOp::AnnotateHandle => {
            let Val::Raw(src) = e.val(ssa, a[0])? else { return Err("annotating a value that is not a handle".into()) };
            let props: Vec<i64> = match ssa.resolve(a[1]) {
                Arg::C(c) => match &f.consts[c as usize].1 {
                    ConstDef::Aggregate(parts) => parts
                        .iter()
                        .map(|&p| match f.consts[p as usize].1 {
                            ConstDef::Int(x) => x,
                            _ => 0,
                        })
                        .collect(),
                    _ => return Err("handle properties that are not constant".into()),
                },
                _ => return Err("handle properties that are not constant".into()),
            };
            let p0 = props[0] as u32;
            e.vals.insert(
                i,
                Val::Handle(Handle {
                    src,
                    kind: p0 & 0xff,
                    uav: p0 & 0x1000 != 0,
                    comp: props.get(1).copied().unwrap_or(0) as u32,
                    cmp_sampler: p0 & 0x8000 != 0,
                }),
            );
        }
        DxOp::RawBufferLoad => {
            let h = e.handle(ssa, a[0])?;
            let mask = e.int_const(a[3]).unwrap_or(15) as u32;
            let base = e.id(ssa, a[1])?;
            let u = e.u32t();
            let base = if h.kind == 12 {
                // structured: element * stride + offset
                let stride = e.k(h.comp);
                let m = e.make(op::I_MUL, u, &[base, stride]);
                let off = if f.is_undef(a[2]) { e.k(0) } else { e.id(ssa, a[2])? };
                e.make(op::I_ADD, u, &[m, off])
            } else {
                base
            };
            let two = e.k(2);
            let word = e.make(op::SHIFT_RIGHT_LOGICAL, u, &[base, two]);
            let float = matches!(f.types.get(field_base(f, i) as usize), Some(TyDef::Float));
            let mut fields = HashMap::new();
            for k in 0..4u32 {
                if mask >> k & 1 == 0 || !field_used(f, i, k) {
                    continue;
                }
                let w = if k == 0 {
                    word
                } else {
                    let kk = e.k(k);
                    e.make(op::I_ADD, u, &[word, kk])
                };
                let p = e.raw_dword(ssa, &h, w)?;
                let x = e.make(op::LOAD, u, &[p]);
                let x = if float {
                    let ft = e.f32t();
                    e.make(op::BITCAST, ft, &[x])
                } else {
                    x
                };
                fields.insert(k, x);
            }
            e.vals.insert(i, Val::Multi { fields, vec: None });
        }
        DxOp::RawBufferStore => {
            let h = e.handle(ssa, a[0])?;
            let mask = e.int_const(a[7]).unwrap_or(15) as u32;
            let base = e.id(ssa, a[1])?;
            let u = e.u32t();
            let base = if h.kind == 12 {
                let stride = e.k(h.comp);
                let m = e.make(op::I_MUL, u, &[base, stride]);
                let off = if f.is_undef(a[2]) { e.k(0) } else { e.id(ssa, a[2])? };
                e.make(op::I_ADD, u, &[m, off])
            } else {
                base
            };
            let two = e.k(2);
            let word = e.make(op::SHIFT_RIGHT_LOGICAL, u, &[base, two]);
            for k in 0..4u32 {
                if mask >> k & 1 == 0 {
                    continue;
                }
                let w = if k == 0 {
                    word
                } else {
                    let kk = e.k(k);
                    e.make(op::I_ADD, u, &[word, kk])
                };
                let p = e.raw_dword(ssa, &h, w)?;
                let v = e.id(ssa, a[3 + k as usize])?;
                let v = if f.is_float(f.ty_of(ssa.resolve(a[3 + k as usize]))) { e.make(op::BITCAST, u, &[v]) } else { v };
                e.put(op::STORE, &[p, v]);
            }
        }
        DxOp::CbufferLoadLegacy => {
            let h = e.handle(ssa, a[0])?;
            let row = e.id(ssa, a[1])?;
            let v = e.cbuffer_row(ssa, &h, row)?;
            e.multi(i, v, false);
        }
        DxOp::BufferLoad | DxOp::TextureLoad => {
            let h = e.handle(ssa, a[0])?;
            let (img, comp, float) = e.image(ssa, &h, false)?;
            let v4 = e.b.type_vector(comp, 4);
            let (coord, lod) = if dop == DxOp::BufferLoad {
                (e.id(ssa, a[1])?, None)
            } else {
                let c = e.coords(ssa, &a[2..], coord_count(h.kind), false)?;
                let lod = if h.uav || h.kind == 10 || f.is_undef(a[1]) { None } else { Some(e.id(ssa, a[1])?) };
                (c, lod)
            };
            let r = if h.uav {
                e.make(98, v4, &[img, coord])
            } else {
                match lod {
                    Some(l) => e.make(op::IMAGE_FETCH, v4, &[img, coord, sb::IMAGE_OPERANDS_LOD, l]),
                    None => e.make(op::IMAGE_FETCH, v4, &[img, coord]),
                }
            };
            e.stats.vector_insts += 1;
            e.multi(i, r, float);
        }
        DxOp::BufferStore | DxOp::TextureStore => {
            let h = e.handle(ssa, a[0])?;
            let (img, comp, float) = e.image(ssa, &h, false)?;
            let (coord, vals) = if dop == DxOp::BufferStore { (e.id(ssa, a[1])?, &a[3..7]) } else { (e.coords(ssa, &a[1..], coord_count(h.kind), false)?, &a[4..8]) };
            let v4 = e.b.type_vector(comp, 4);
            let texel = match e.as_vector(ssa, vals, v4)? {
                Some(t) => t,
                None => {
                    let mut ids = Vec::new();
                    for &v in vals {
                        let x = e.id(ssa, v)?;
                        let vf = f.is_float(f.ty_of(ssa.resolve(v)));
                        ids.push(if vf != float { e.make(op::BITCAST, comp, &[x]) } else { x });
                    }
                    e.stats.vector_insts += 1;
                    e.make(op::COMPOSITE_CONSTRUCT, v4, &ids)
                }
            };
            e.put(op::IMAGE_WRITE, &[img, coord, texel]);
        }
        DxOp::SampleLevel | DxOp::SampleGrad | DxOp::SampleCmpLevelZero | DxOp::TextureGather => {
            let h = e.handle(ssa, a[0])?;
            let s = e.handle(ssa, a[1])?;
            let depth = dop == DxOp::SampleCmpLevelZero;
            let (img, comp, float) = e.image(ssa, &h, depth)?;
            let smp = e.sampler(ssa, &s)?;
            let (it, _, _) = e.image_type(&h, depth)?;
            let sit = e.b.type_sampled_image(it);
            let si = e.make(op::SAMPLED_IMAGE, sit, &[img, smp]);
            let nc = coord_count(h.kind);
            let coord = e.coords(ssa, &a[2..], nc, true)?;
            let dims = match h.kind {
                1 | 6 => 1,
                4 => 3,
                5 | 9 => 0,
                _ => 2,
            };
            let off = if dims > 0 { e.offsets(&a[6..], dims)? } else { None };
            let v4 = e.b.type_vector(comp, 4);
            let r = match dop {
                DxOp::SampleLevel => {
                    let lod = e.id(ssa, a[9])?;
                    let mut ops = vec![si, coord, sb::IMAGE_OPERANDS_LOD | if off.is_some() { 0x8 } else { 0 }, lod];
                    ops.extend(off);
                    e.make(op::IMAGE_SAMPLE_EXPLICIT_LOD, v4, &ops)
                }
                DxOp::SampleGrad => {
                    let gx = e.coords(ssa, &a[9..], dims.max(1), true)?;
                    let gy = e.coords(ssa, &a[12..], dims.max(1), true)?;
                    let mut ops = vec![si, coord, 0x4 | if off.is_some() { 0x8 } else { 0 }, gx, gy];
                    ops.extend(off);
                    e.make(op::IMAGE_SAMPLE_EXPLICIT_LOD, v4, &ops)
                }
                DxOp::SampleCmpLevelZero => {
                    let dref = e.id(ssa, a[9])?;
                    let zero = e.b.constant(comp, 0);
                    let mut ops = vec![si, coord, dref, sb::IMAGE_OPERANDS_LOD | if off.is_some() { 0x8 } else { 0 }, zero];
                    ops.extend(off);
                    let r = e.make(op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD, comp, &ops);
                    e.vals.insert(i, Val::Multi { fields: HashMap::from([(0, r)]), vec: None });
                    return Ok(());
                }
                _ => {
                    let off2 = if dims > 0 { e.offsets(&a[6..], 2)? } else { None };
                    let ch = e.int_const(a[8]).unwrap_or(0) as u32;
                    let ch = e.k(ch);
                    let mut ops = vec![si, coord, ch];
                    if let Some(o) = off2 {
                        ops.push(0x8);
                        ops.push(o);
                    }
                    e.make(op::IMAGE_GATHER, v4, &ops)
                }
            };
            e.stats.vector_insts += 1;
            e.multi(i, r, float);
        }
        DxOp::GetDimensions => {
            let h = e.handle(ssa, a[0])?;
            e.caps.insert(sb::cap::IMAGE_QUERY);
            let (img, _, _) = e.image(ssa, &h, false)?;
            let u = e.u32t();
            let n = coord_count(h.kind) - usize::from(h.kind == 5 || h.kind == 9);
            let st = e.vec(u, n as u32);
            let size = if h.uav || h.kind == 10 || h.kind == 3 || h.kind == 8 {
                e.make(104, st, &[img])
            } else {
                let lod = if f.is_undef(a[1]) { e.k(0) } else { e.id(ssa, a[1])? };
                e.make(op::IMAGE_QUERY_SIZE_LOD, st, &[img, lod])
            };
            let mut fields = HashMap::new();
            for k in 0..n as u32 {
                let x = if n == 1 { size } else { e.make(op::COMPOSITE_EXTRACT, u, &[size, k]) };
                fields.insert(k, x);
            }
            if field_used(f, i, 3) && !(h.uav || h.kind == 10) {
                let l = e.make(op::IMAGE_QUERY_LEVELS, u, &[img]);
                fields.insert(3, l);
            }
            e.vals.insert(i, Val::Multi { fields, vec: None });
        }
        DxOp::ThreadId | DxOp::GroupId | DxOp::ThreadIdInGroup => {
            let which = match dop {
                DxOp::ThreadId => 28,
                DxOp::GroupId => 26,
                _ => 27,
            };
            let v = e.builtin(which, true);
            let k = e.int_const(a[0]).ok_or("a thread id component that is not a constant")? as u32;
            let u = e.u32t();
            let r = e.make(op::COMPOSITE_EXTRACT, u, &[v, k]);
            e.vals.insert(i, Val::Id(r));
        }
        DxOp::FlattenedThreadIdInGroup => {
            let v = e.builtin(29, false);
            e.vals.insert(i, Val::Id(v));
        }
        DxOp::WaveGetLaneIndex => {
            e.caps.insert(sb::cap::GROUP_NON_UNIFORM);
            let v = e.builtin(41, false);
            e.vals.insert(i, Val::Id(v));
        }
        DxOp::Barrier => {
            let mode = e.int_const(a[0]).unwrap_or(0) as u32;
            let sc = e.k(sb::SCOPE_WORKGROUP);
            let mem = if mode & 2 != 0 { e.k(sb::SCOPE_DEVICE) } else { e.k(sb::SCOPE_WORKGROUP) };
            let sem = e.k(0x8 | 0x100 | if mode & 2 != 0 { 0x40 | 0x800 } else { 0 });
            if mode & 1 != 0 {
                e.put(op::CONTROL_BARRIER, &[sc, mem, sem]);
            } else {
                e.put(225, &[mem, sem]);
            }
        }
        DxOp::WaveReadLaneFirst | DxOp::WaveReadLaneAt | DxOp::WaveActiveBit | DxOp::WaveActiveOp | DxOp::WaveAllTrue | DxOp::WaveAnyTrue | DxOp::WaveActiveBallot | DxOp::Other(121) => {
            e.caps.insert(sb::cap::GROUP_NON_UNIFORM);
            let sg = e.k(sb::SCOPE_SUBGROUP);
            let x = e.id(ssa, a[0])?;
            match dop {
                DxOp::WaveReadLaneFirst => {
                    e.caps.insert(sb::cap::GROUP_NON_UNIFORM_BALLOT);
                    let r = e.make(op::GROUP_NON_UNIFORM_BROADCAST_FIRST, rt.expect("value"), &[sg, x]);
                    e.vals.insert(i, Val::Id(r));
                }
                DxOp::WaveReadLaneAt => {
                    e.caps.insert(sb::cap::GROUP_NON_UNIFORM_SHUFFLE);
                    let l = e.id(ssa, a[1])?;
                    let r = e.make(op::GROUP_NON_UNIFORM_SHUFFLE, rt.expect("value"), &[sg, x, l]);
                    e.vals.insert(i, Val::Id(r));
                }
                DxOp::WaveAllTrue | DxOp::WaveAnyTrue => {
                    e.caps.insert(sb::cap::GROUP_NON_UNIFORM_VOTE);
                    let r = e.make(if dop == DxOp::WaveAllTrue { 334 } else { op::GROUP_NON_UNIFORM_ANY }, rt.expect("bool"), &[sg, x]);
                    e.vals.insert(i, Val::Id(r));
                }
                DxOp::WaveActiveBallot => {
                    e.caps.insert(sb::cap::GROUP_NON_UNIFORM_BALLOT);
                    let u = e.u32t();
                    let v4 = e.b.type_vector(u, 4);
                    let r = e.make(op::GROUP_NON_UNIFORM_BALLOT, v4, &[sg, x]);
                    e.multi(i, r, false);
                }
                _ => {
                    e.caps.insert(63);
                    let kind = e.int_const(a[1]).unwrap_or(0) as u32;
                    let signed = e.int_const(*a.get(2).unwrap_or(&a[1])).unwrap_or(0) == 0;
                    let fl = f.is_float(f.ty_of(ssa.resolve(a[0])));
                    let (opc, group) = match (dop, kind) {
                        (DxOp::WaveActiveBit, 0) => (359, 0),
                        (DxOp::WaveActiveBit, 1) => (360, 0),
                        (DxOp::WaveActiveBit, _) => (361, 0),
                        (_, 0) => (if fl { 350 } else { 349 }, 0),
                        (_, 1) => (if fl { 352 } else { 351 }, 0),
                        (_, 2) => (if fl { 355 } else if signed { 353 } else { 354 }, 0),
                        (_, _) => (if fl { 358 } else if signed { 356 } else { 357 }, 0),
                    };
                    let group = if dop == DxOp::Other(121) { 2 } else { group };
                    let r = e.make(opc, rt.expect("value"), &[sg, group, x]);
                    e.vals.insert(i, Val::Id(r));
                }
            }
        }
        DxOp::AtomicBinOp => {
            let h = e.handle(ssa, a[0])?;
            if h.kind != 11 {
                return Err(format!("atomic on resource kind {}", h.kind));
            }
            let base = e.id(ssa, a[2])?;
            let u = e.u32t();
            let two = e.k(2);
            let word = e.make(op::SHIFT_RIGHT_LOGICAL, u, &[base, two]);
            let p = e.raw_dword(ssa, &h, word)?;
            let opc = match e.int_const(a[1]).unwrap_or(0) {
                0 => op::ATOMIC_I_ADD,
                1 => op::ATOMIC_AND,
                2 => op::ATOMIC_OR,
                3 => op::ATOMIC_XOR,
                4 => op::ATOMIC_S_MIN,
                5 => op::ATOMIC_S_MAX,
                6 => op::ATOMIC_U_MIN,
                7 => op::ATOMIC_U_MAX,
                _ => op::ATOMIC_EXCHANGE,
            };
            let v = e.id(ssa, a[5])?;
            let sc = e.k(sb::SCOPE_DEVICE);
            let sem = e.k(0);
            let r = e.make(opc, u, &[p, sc, sem, v]);
            e.vals.insert(i, Val::Id(r));
        }
        other => return Err(format!("dx.op {other:?} ({}) not lowered to SPIR-V", f.snapshot.funcs[func as usize].name)),
    }
    Ok(())
}

/// The type of a struct result's fields (`ResRet.f32` -> float).
fn field_base(f: &Func, i: u32) -> u32 {
    match f.types.get(f.insts[i as usize].ty.base as usize) {
        Some(TyDef::Struct(_, fs)) => fs[0],
        _ => f.insts[i as usize].ty.base,
    }
}

fn field_used(f: &Func, i: u32, k: u32) -> bool {
    thread_local! {
        static USED: std::cell::RefCell<(usize, std::collections::HashSet<(u32, u32)>)> = Default::default();
    }
    USED.with(|u| {
        let mut u = u.borrow_mut();
        let key = f as *const Func as usize ^ f.insts.len();
        if u.0 != key {
            u.1 = f.walk().iter().filter_map(|&x| match f.insts[x as usize].op { Op::Field(Arg::I(s), kk) => Some((s, kk)), _ => None }).collect();
            u.0 = key;
        }
        u.1.contains(&(i, k))
    })
}
