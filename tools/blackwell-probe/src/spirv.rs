//! Minimal SPIR-V reflection (what a pipeline layout and a partner stage
//! need) and a tiny emitter for those partner stages.

use std::collections::{BTreeMap, HashMap};

pub const MAGIC: u32 = 0x0723_0203;

mod op {
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const EXTENSION: u32 = 10;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_MATRIX: u32 = 24;
    pub const TYPE_IMAGE: u32 = 25;
    pub const TYPE_SAMPLER: u32 = 26;
    pub const TYPE_SAMPLED_IMAGE: u32 = 27;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const CONSTANT: u32 = 43;
    pub const CONSTANT_NULL: u32 = 46;
    pub const SPEC_CONSTANT: u32 = 50;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const COMPOSITE_CONSTRUCT: u32 = 80;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const BITCAST: u32 = 124;
    pub const FADD: u32 = 129;
    pub const LABEL: u32 = 248;
    pub const RETURN: u32 = 253;
    pub const TYPE_ACCELERATION_STRUCTURE: u32 = 5341;
    pub const SET_MESH_OUTPUTS: u32 = 5295;
}

mod dec {
    pub const BUFFER_BLOCK: u32 = 3;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILTIN: u32 = 11;
    pub const FLAT: u32 = 14;
    pub const LOCATION: u32 = 30;
    pub const COMPONENT: u32 = 31;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
    pub const PER_PRIMITIVE: u32 = 5271;
}

pub mod sc {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const INPUT: u32 = 1;
    pub const UNIFORM: u32 = 2;
    pub const OUTPUT: u32 = 3;
    pub const WORKGROUP: u32 = 4;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const STORAGE_BUFFER: u32 = 12;
}

pub mod builtin {
    pub const POSITION: u32 = 0;
    pub const FRAG_DEPTH: u32 = 22;
    pub const PRIMITIVE_TRIANGLE_INDICES: u32 = 5296;
    pub const FRAG_STENCIL_REF: u32 = 5014;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Vertex,
    Fragment,
    Compute,
    Task,
    Mesh,
    Other(u32),
}

impl Model {
    fn from(v: u32) -> Model {
        match v {
            0 => Model::Vertex,
            4 => Model::Fragment,
            5 => Model::Compute,
            5364 => Model::Task,
            5365 => Model::Mesh,
            v => Model::Other(v),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DescKind {
    Sampler,
    CombinedImageSampler,
    SampledImage,
    StorageImage,
    UniformTexelBuffer,
    StorageTexelBuffer,
    UniformBuffer,
    StorageBuffer,
    InputAttachment,
    AccelerationStructure,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binding {
    pub set: u32,
    pub binding: u32,
    pub kind: DescKind,
    /// `None`: a runtime-sized (bindless) array.
    pub count: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scalar {
    F32,
    I32,
    U32,
}

/// A user (non-built-in) stage input or output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Io {
    pub location: u32,
    pub component: u32,
    pub scalar: Scalar,
    pub comps: u32,
    /// Array length (locations used), 0 for a plain scalar/vector.
    pub array: u32,
    pub per_primitive: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Reflection {
    pub model: Option<Model>,
    pub local_size: Option<[u32; 3]>,
    pub bindings: Vec<Binding>,
    pub push_constant_bytes: u32,
    pub workgroup_bytes: u32,
    pub inputs: Vec<Io>,
    pub outputs: Vec<Io>,
    pub output_builtins: Vec<u32>,
    pub input_builtins: Vec<u32>,
    pub mesh_max_vertices: u32,
    pub mesh_max_primitives: u32,
}

#[derive(Clone, Debug)]
enum Ty {
    Void,
    Bool,
    Int { width: u32, signed: bool },
    Float { width: u32 },
    Vector { elem: u32, n: u32 },
    Matrix { col: u32, n: u32 },
    Image { dim: u32, sampled: u32 },
    Sampler,
    SampledImage,
    Array { elem: u32, len: u32 },
    RuntimeArray { elem: u32 },
    Struct { members: Vec<u32> },
    Pointer { pointee: u32 },
    Accel,
    Other,
}

pub fn reflect(w: &[u32]) -> Result<Reflection, String> {
    if w.len() < 5 || w[0] != MAGIC {
        return Err("not SPIR-V".into());
    }
    let mut types: HashMap<u32, Ty> = HashMap::new();
    let mut consts: HashMap<u32, u32> = HashMap::new();
    let mut decos: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    let mut member_offsets: HashMap<(u32, u32), u32> = HashMap::new();
    let mut member_builtin: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut strides: HashMap<u32, u32> = HashMap::new();
    let mut vars: Vec<(u32, u32, u32)> = Vec::new(); // (id, pointer type, storage)
    let mut r = Reflection::default();
    let mut entry: Option<u32> = None;

    let mut i = 5;
    while i < w.len() {
        let op = w[i] & 0xffff;
        let n = (w[i] >> 16) as usize;
        if n == 0 || i + n > w.len() {
            return Err(format!("malformed instruction at word {i}"));
        }
        let a = &w[i + 1..i + n];
        match op {
            op::ENTRY_POINT if entry.is_none() => {
                r.model = Some(Model::from(a[0]));
                entry = Some(a[1]);
            }
            op::EXECUTION_MODE => match a[1] {
                17 if a.len() >= 5 => r.local_size = Some([a[2], a[3], a[4]]),
                26 => r.mesh_max_vertices = a[2],
                5270 => r.mesh_max_primitives = a[2],
                _ => {}
            },
            op::DECORATE => decos
                .entry(a[0])
                .or_default()
                .push((a[1], a.get(2).copied().unwrap_or(0))),
            op::MEMBER_DECORATE => {
                if a[2] == dec::OFFSET {
                    member_offsets.insert((a[0], a[1]), a[3]);
                } else if a[2] == dec::BUILTIN {
                    member_builtin.entry(a[0]).or_default().push(a[3]);
                }
            }
            op::TYPE_VOID => {
                types.insert(a[0], Ty::Void);
            }
            op::TYPE_BOOL => {
                types.insert(a[0], Ty::Bool);
            }
            op::TYPE_INT => {
                types.insert(
                    a[0],
                    Ty::Int {
                        width: a[1],
                        signed: a[2] != 0,
                    },
                );
            }
            op::TYPE_FLOAT => {
                types.insert(a[0], Ty::Float { width: a[1] });
            }
            op::TYPE_VECTOR => {
                types.insert(
                    a[0],
                    Ty::Vector {
                        elem: a[1],
                        n: a[2],
                    },
                );
            }
            op::TYPE_MATRIX => {
                types.insert(a[0], Ty::Matrix { col: a[1], n: a[2] });
            }
            op::TYPE_IMAGE => {
                types.insert(
                    a[0],
                    Ty::Image {
                        dim: a[2],
                        sampled: a[6],
                    },
                );
            }
            op::TYPE_SAMPLER => {
                types.insert(a[0], Ty::Sampler);
            }
            op::TYPE_SAMPLED_IMAGE => {
                types.insert(a[0], Ty::SampledImage);
            }
            op::TYPE_ARRAY => {
                types.insert(
                    a[0],
                    Ty::Array {
                        elem: a[1],
                        len: a[2],
                    },
                );
            }
            op::TYPE_RUNTIME_ARRAY => {
                types.insert(a[0], Ty::RuntimeArray { elem: a[1] });
            }
            op::TYPE_STRUCT => {
                types.insert(
                    a[0],
                    Ty::Struct {
                        members: a[1..].to_vec(),
                    },
                );
            }
            op::TYPE_POINTER => {
                types.insert(a[0], Ty::Pointer { pointee: a[2] });
            }
            op::TYPE_ACCELERATION_STRUCTURE => {
                types.insert(a[0], Ty::Accel);
            }
            op::TYPE_FUNCTION | 4472 => {
                types.insert(a[0], Ty::Other);
            }
            op::CONSTANT | op::SPEC_CONSTANT if a.len() >= 3 => {
                consts.insert(a[1], a[2]);
            }
            op::VARIABLE => vars.push((a[1], a[0], a[2])),
            op::FUNCTION => break,
            _ => {}
        }
        i += n;
    }
    for (id, d) in &decos {
        for &(k, v) in d {
            if k == dec::ARRAY_STRIDE {
                strides.insert(*id, v);
            }
        }
    }
    let has = |id: u32, k: u32| decos.get(&id).is_some_and(|d| d.iter().any(|x| x.0 == k));
    let get = |id: u32, k: u32| {
        decos
            .get(&id)
            .and_then(|d| d.iter().find(|x| x.0 == k).map(|x| x.1))
    };
    let array_len = |len_id: u32| consts.get(&len_id).copied().unwrap_or(1);

    fn size_of(
        t: u32,
        types: &HashMap<u32, Ty>,
        consts: &HashMap<u32, u32>,
        offsets: &HashMap<(u32, u32), u32>,
        strides: &HashMap<u32, u32>,
    ) -> u32 {
        match types.get(&t) {
            Some(Ty::Bool) => 4,
            Some(Ty::Int { width, .. }) | Some(Ty::Float { width }) => width / 8,
            Some(Ty::Vector { elem, n }) => n * size_of(*elem, types, consts, offsets, strides),
            Some(Ty::Matrix { col, n }) => n * size_of(*col, types, consts, offsets, strides),
            Some(Ty::Array { elem, len }) => {
                let l = consts.get(len).copied().unwrap_or(1);
                let s = strides
                    .get(&t)
                    .copied()
                    .unwrap_or_else(|| size_of(*elem, types, consts, offsets, strides));
                l * s
            }
            Some(Ty::Struct { members }) => {
                let mut end = 0;
                let mut sum = 0;
                for (m, &mt) in members.iter().enumerate() {
                    let s = size_of(mt, types, consts, offsets, strides);
                    sum += s;
                    if let Some(&o) = offsets.get(&(t, m as u32)) {
                        end = end.max(o + s);
                    }
                }
                end.max(sum)
            }
            Some(Ty::Pointer { .. }) => 8,
            _ => 0,
        }
    }
    let size = |t: u32| size_of(t, &types, &consts, &member_offsets, &strides);

    // Scalar kind + component count of a user IO type.
    let io_shape = |t: u32| -> Option<(Scalar, u32)> {
        let scalar = |s: u32| match types.get(&s)? {
            Ty::Float { width: 32 } => Some(Scalar::F32),
            Ty::Int {
                width: 32,
                signed: true,
            } => Some(Scalar::I32),
            Ty::Int {
                width: 32,
                signed: false,
            } => Some(Scalar::U32),
            _ => None,
        };
        match types.get(&t)? {
            Ty::Vector { elem, n } => Some((scalar(*elem)?, *n)),
            _ => Some((scalar(t)?, 1)),
        }
    };

    for &(id, ptr, storage) in &vars {
        let Some(Ty::Pointer { pointee, .. }) = types.get(&ptr) else {
            continue;
        };
        let pointee = *pointee;
        match storage {
            sc::PUSH_CONSTANT => r.push_constant_bytes = r.push_constant_bytes.max(size(pointee)),
            sc::WORKGROUP => r.workgroup_bytes += size(pointee),
            sc::INPUT | sc::OUTPUT => {
                let is_out = storage == sc::OUTPUT;
                if let Some(b) = get(id, dec::BUILTIN) {
                    if is_out {
                        r.output_builtins.push(b)
                    } else {
                        r.input_builtins.push(b)
                    }
                    continue;
                }
                let mut t = pointee;
                // Mesh outputs are arrays over vertices/primitives: strip that level.
                if is_out
                    && r.model == Some(Model::Mesh)
                    && let Some(Ty::Array { elem, .. }) = types.get(&t)
                {
                    t = *elem;
                }
                if let Some(Ty::Struct { members }) = types.get(&t) {
                    // gl_PerVertex-style blocks hold built-ins only.
                    if member_builtin.contains_key(&t) || members.is_empty() {
                        continue;
                    }
                }
                let Some(location) = get(id, dec::LOCATION) else {
                    continue;
                };
                let (elem, array) = match types.get(&t) {
                    Some(Ty::Array { elem, len }) => (*elem, array_len(*len)),
                    _ => (t, 0),
                };
                let Some((scalar, comps)) = io_shape(elem) else {
                    return Err(format!("unsupported stage IO type at location {location}"));
                };
                let io = Io {
                    location,
                    component: get(id, dec::COMPONENT).unwrap_or(0),
                    scalar,
                    comps,
                    array,
                    per_primitive: has(id, dec::PER_PRIMITIVE),
                };
                if is_out {
                    r.outputs.push(io)
                } else {
                    r.inputs.push(io)
                }
            }
            sc::UNIFORM_CONSTANT | sc::UNIFORM | sc::STORAGE_BUFFER => {
                let (Some(set), Some(binding)) =
                    (get(id, dec::DESCRIPTOR_SET), get(id, dec::BINDING))
                else {
                    continue;
                };
                let (inner, count) = match types.get(&pointee) {
                    Some(Ty::Array { elem, len }) => (*elem, Some(array_len(*len))),
                    Some(Ty::RuntimeArray { elem }) => (*elem, None),
                    _ => (pointee, Some(1)),
                };
                let kind = match types.get(&inner) {
                    Some(Ty::Sampler) => DescKind::Sampler,
                    Some(Ty::SampledImage) => DescKind::CombinedImageSampler,
                    Some(Ty::Image { dim: 5, sampled: 2 }) => DescKind::StorageTexelBuffer,
                    Some(Ty::Image { dim: 5, .. }) => DescKind::UniformTexelBuffer,
                    Some(Ty::Image { dim: 6, .. }) => DescKind::InputAttachment,
                    Some(Ty::Image { sampled: 2, .. }) => DescKind::StorageImage,
                    Some(Ty::Image { .. }) => DescKind::SampledImage,
                    Some(Ty::Accel) => DescKind::AccelerationStructure,
                    Some(Ty::Struct { .. })
                        if storage == sc::STORAGE_BUFFER || has(inner, dec::BUFFER_BLOCK) =>
                    {
                        DescKind::StorageBuffer
                    }
                    Some(Ty::Struct { .. }) => DescKind::UniformBuffer,
                    _ => {
                        return Err(format!(
                            "unsupported descriptor type at set {set} binding {binding}"
                        ));
                    }
                };
                r.bindings.push(Binding {
                    set,
                    binding,
                    kind,
                    count,
                });
            }
            _ => {}
        }
    }
    // Several variables may alias one binding (one per image type): keep one,
    // the widest count.
    let mut merged: BTreeMap<(u32, u32), Binding> = BTreeMap::new();
    for b in r.bindings.drain(..) {
        match merged.get_mut(&(b.set, b.binding)) {
            Some(old) if old.kind != b.kind => {
                return Err(format!(
                    "set {} binding {} is used as both {:?} and {:?}",
                    b.set, b.binding, old.kind, b.kind
                ));
            }
            Some(old) => {
                old.count = match (old.count, b.count) {
                    (Some(x), Some(y)) => Some(x.max(y)),
                    _ => None,
                }
            }
            None => {
                merged.insert((b.set, b.binding), b);
            }
        }
    }
    r.bindings = merged.into_values().collect();
    r.inputs.sort_by_key(|io| (io.location, io.component));
    r.outputs.sort_by_key(|io| (io.location, io.component));
    Ok(r)
}

/// A small SPIR-V module writer for the partner stages.
struct Writer {
    next: u32,
    head: Vec<u32>,
    annotations: Vec<u32>,
    globals: Vec<u32>,
    body: Vec<u32>,
    type_cache: HashMap<Vec<u32>, u32>,
}

fn inst(out: &mut Vec<u32>, op: u32, args: &[u32]) {
    out.push(((args.len() as u32 + 1) << 16) | op);
    out.extend_from_slice(args);
}

fn str_words(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    b.chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

impl Writer {
    fn new() -> Writer {
        Writer {
            next: 1,
            head: Vec::new(),
            annotations: Vec::new(),
            globals: Vec::new(),
            body: Vec::new(),
            type_cache: HashMap::new(),
        }
    }
    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }
    /// Declare a type or constant once (keyed by opcode + operands).
    fn ty(&mut self, op: u32, args: &[u32]) -> u32 {
        let mut key = vec![op];
        key.extend_from_slice(args);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.id();
        let mut full = vec![id];
        full.extend_from_slice(args);
        inst(&mut self.globals, op, &full);
        self.type_cache.insert(key, id);
        id
    }
    fn constant(&mut self, ty: u32, v: u32) -> u32 {
        let mut key = vec![op::CONSTANT, ty, v];
        key.push(u32::MAX);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.id();
        inst(&mut self.globals, op::CONSTANT, &[ty, id, v]);
        self.type_cache.insert(key, id);
        id
    }
    fn null(&mut self, ty: u32) -> u32 {
        let mut key = vec![op::CONSTANT_NULL, ty];
        key.push(u32::MAX);
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.id();
        inst(&mut self.globals, op::CONSTANT_NULL, &[ty, id]);
        self.type_cache.insert(key, id);
        id
    }
    fn scalar(&mut self, s: Scalar) -> u32 {
        match s {
            Scalar::F32 => self.ty(op::TYPE_FLOAT, &[32]),
            Scalar::I32 => self.ty(op::TYPE_INT, &[32, 1]),
            Scalar::U32 => self.ty(op::TYPE_INT, &[32, 0]),
        }
    }
    fn io_type(&mut self, io: &Io, outer: Option<u32>) -> u32 {
        let s = self.scalar(io.scalar);
        let mut t = if io.comps > 1 {
            self.ty(op::TYPE_VECTOR, &[s, io.comps])
        } else {
            s
        };
        if io.array > 0 {
            let u = self.ty(op::TYPE_INT, &[32, 0]);
            let len = self.constant(u, io.array);
            t = self.ty(op::TYPE_ARRAY, &[t, len]);
        }
        if let Some(n) = outer {
            let u = self.ty(op::TYPE_INT, &[32, 0]);
            let len = self.constant(u, n);
            t = self.ty(op::TYPE_ARRAY, &[t, len]);
        }
        t
    }
    fn decorate(&mut self, id: u32, d: u32, v: &[u32]) {
        let mut a = vec![id, d];
        a.extend_from_slice(v);
        inst(&mut self.annotations, op::DECORATE, &a);
    }
    fn finish(
        mut self,
        caps: &[u32],
        exts: &[&str],
        model: u32,
        main: u32,
        interface: &[u32],
        modes: &[(u32, Vec<u32>)],
    ) -> Vec<u32> {
        let mut out = vec![MAGIC, 0x0001_0400, 0, 0, 0];
        for &c in caps {
            inst(&mut out, op::CAPABILITY, &[c]);
        }
        for e in exts {
            inst(&mut out, op::EXTENSION, &str_words(e));
        }
        inst(&mut out, op::MEMORY_MODEL, &[0, 1]);
        let mut ep = vec![model, main];
        ep.extend(str_words("main"));
        ep.extend_from_slice(interface);
        inst(&mut out, op::ENTRY_POINT, &ep);
        for (mode, lits) in modes {
            let mut a = vec![main, *mode];
            a.extend_from_slice(lits);
            inst(&mut out, op::EXECUTION_MODE, &a);
        }
        out.append(&mut self.head);
        out.append(&mut self.annotations);
        out.append(&mut self.globals);
        out.append(&mut self.body);
        out[3] = self.next;
        out
    }
}

const CAP_SHADER: u32 = 1;
const CAP_MESH_EXT: u32 = 5283;

/// A pre-rasterization stage that writes every user input `fs_inputs`
/// reads: a vertex shader, or a one-triangle mesh shader when any input is
/// per-primitive. Values are zero; the pixel shader cannot tell.
pub fn producer_for(fs_inputs: &[Io]) -> (Vec<u32>, bool) {
    let mesh = fs_inputs.iter().any(|io| io.per_primitive);
    let mut w = Writer::new();
    let void = w.ty(op::TYPE_VOID, &[]);
    let fnty = w.ty(op::TYPE_FUNCTION, &[void]);
    let f32t = w.scalar(Scalar::F32);
    let vec4 = w.ty(op::TYPE_VECTOR, &[f32t, 4]);
    let mut interface = Vec::new();
    let mut stores = Vec::new();

    let (verts, prims) = (3u32, 1u32);
    let pos_ty = if mesh {
        let u = w.ty(op::TYPE_INT, &[32, 0]);
        let n = w.constant(u, verts);
        w.ty(op::TYPE_ARRAY, &[vec4, n])
    } else {
        vec4
    };
    let pos_ptr = w.ty(op::TYPE_POINTER, &[sc::OUTPUT, pos_ty]);
    let pos = w.id();
    inst(&mut w.globals, op::VARIABLE, &[pos_ptr, pos, sc::OUTPUT]);
    w.decorate(pos, dec::BUILTIN, &[builtin::POSITION]);
    interface.push(pos);
    let pos_null = w.null(pos_ty);
    stores.push((pos, pos_null));

    if mesh {
        let u = w.ty(op::TYPE_INT, &[32, 0]);
        let uvec3 = w.ty(op::TYPE_VECTOR, &[u, 3]);
        let n = w.constant(u, prims);
        let arr = w.ty(op::TYPE_ARRAY, &[uvec3, n]);
        let ptr = w.ty(op::TYPE_POINTER, &[sc::OUTPUT, arr]);
        let idx = w.id();
        inst(&mut w.globals, op::VARIABLE, &[ptr, idx, sc::OUTPUT]);
        w.decorate(idx, dec::BUILTIN, &[builtin::PRIMITIVE_TRIANGLE_INDICES]);
        interface.push(idx);
        let z = w.null(arr);
        stores.push((idx, z));
    }
    for io in fs_inputs {
        let outer = mesh.then_some(if io.per_primitive { prims } else { verts });
        let t = w.io_type(io, outer);
        let ptr = w.ty(op::TYPE_POINTER, &[sc::OUTPUT, t]);
        let v = w.id();
        inst(&mut w.globals, op::VARIABLE, &[ptr, v, sc::OUTPUT]);
        w.decorate(v, dec::LOCATION, &[io.location]);
        if io.component != 0 {
            w.decorate(v, dec::COMPONENT, &[io.component]);
        }
        if io.per_primitive {
            w.decorate(v, dec::PER_PRIMITIVE, &[]);
        }
        interface.push(v);
        let z = w.null(t);
        stores.push((v, z));
    }
    let main = w.id();
    let label = w.id();
    inst(&mut w.body, op::FUNCTION, &[void, main, 0, fnty]);
    inst(&mut w.body, op::LABEL, &[label]);
    if mesh {
        let u = w.ty(op::TYPE_INT, &[32, 0]);
        let cv = w.constant(u, verts);
        let cp = w.constant(u, prims);
        inst(&mut w.body, op::SET_MESH_OUTPUTS, &[cv, cp]);
    }
    for (v, z) in stores {
        inst(&mut w.body, op::STORE, &[v, z]);
    }
    inst(&mut w.body, op::RETURN, &[]);
    inst(&mut w.body, op::FUNCTION_END, &[]);
    let spirv = if mesh {
        w.finish(
            &[CAP_SHADER, CAP_MESH_EXT],
            &["SPV_EXT_mesh_shader"],
            5365,
            main,
            &interface,
            &[
                (17, vec![1, 1, 1]),
                (26, vec![verts]),
                (5270, vec![prims]),
                (5298, vec![]),
            ],
        )
    } else {
        w.finish(&[CAP_SHADER], &[], 0, main, &interface, &[])
    };
    (spirv, mesh)
}

/// A pixel shader that reads every user output of `outputs` (so the
/// driver keeps them all) and writes their float sum to location 0.
pub fn consumer_for(outputs: &[Io]) -> Vec<u32> {
    let mut w = Writer::new();
    let void = w.ty(op::TYPE_VOID, &[]);
    let fnty = w.ty(op::TYPE_FUNCTION, &[void]);
    let f32t = w.scalar(Scalar::F32);
    let vec4 = w.ty(op::TYPE_VECTOR, &[f32t, 4]);
    let any_prim = outputs.iter().any(|io| io.per_primitive);
    let mut interface = Vec::new();
    let mut inputs = Vec::new();
    for io in outputs {
        let t = w.io_type(io, None);
        let ptr = w.ty(op::TYPE_POINTER, &[sc::INPUT, t]);
        let v = w.id();
        inst(&mut w.globals, op::VARIABLE, &[ptr, v, sc::INPUT]);
        w.decorate(v, dec::LOCATION, &[io.location]);
        if io.component != 0 {
            w.decorate(v, dec::COMPONENT, &[io.component]);
        }
        if io.scalar != Scalar::F32 {
            w.decorate(v, dec::FLAT, &[]);
        }
        if io.per_primitive {
            w.decorate(v, dec::PER_PRIMITIVE, &[]);
        }
        interface.push(v);
        inputs.push((v, io.clone()));
    }
    let out_ptr = w.ty(op::TYPE_POINTER, &[sc::OUTPUT, vec4]);
    let color = w.id();
    inst(&mut w.globals, op::VARIABLE, &[out_ptr, color, sc::OUTPUT]);
    w.decorate(color, dec::LOCATION, &[0]);
    interface.push(color);

    let zero = w.null(f32t);
    let uint = w.ty(op::TYPE_INT, &[32, 0]);
    // Pre-declare everything the body needs, so globals come before code.
    let mut plan = Vec::new();
    for (v, io) in &inputs {
        let s = w.scalar(io.scalar);
        let elem = if io.comps > 1 {
            w.ty(op::TYPE_VECTOR, &[s, io.comps])
        } else {
            s
        };
        let elem_ptr = w.ty(op::TYPE_POINTER, &[sc::INPUT, elem]);
        let idx: Vec<u32> = (0..io.array).map(|i| w.constant(uint, i)).collect();
        plan.push((*v, io.clone(), s, elem, elem_ptr, idx));
    }
    let main = w.id();
    let label = w.id();
    let mut body = Vec::new();
    inst(&mut body, op::FUNCTION, &[void, main, 0, fnty]);
    inst(&mut body, op::LABEL, &[label]);
    let mut acc = zero;
    for (v, io, s, elem, elem_ptr, idx) in plan {
        let ptrs: Vec<u32> = if io.array == 0 {
            vec![v]
        } else {
            idx.iter()
                .map(|&i| {
                    let p = w.id();
                    inst(&mut body, op::ACCESS_CHAIN, &[elem_ptr, p, v, i]);
                    p
                })
                .collect()
        };
        for p in ptrs {
            let val = w.id();
            inst(&mut body, op::LOAD, &[elem, val, p]);
            for c in 0..io.comps {
                let comp = if io.comps > 1 {
                    let x = w.id();
                    inst(&mut body, op::COMPOSITE_EXTRACT, &[s, x, val, c]);
                    x
                } else {
                    val
                };
                let f = if io.scalar == Scalar::F32 {
                    comp
                } else {
                    let x = w.id();
                    inst(&mut body, op::BITCAST, &[f32t, x, comp]);
                    x
                };
                let sum = w.id();
                inst(&mut body, op::FADD, &[f32t, sum, acc, f]);
                acc = sum;
            }
        }
    }
    let out = w.id();
    inst(
        &mut body,
        op::COMPOSITE_CONSTRUCT,
        &[vec4, out, acc, acc, acc, acc],
    );
    inst(&mut body, op::STORE, &[color, out]);
    inst(&mut body, op::RETURN, &[]);
    inst(&mut body, op::FUNCTION_END, &[]);
    w.body = body;
    let (caps, exts): (Vec<u32>, Vec<&str>) = if any_prim {
        (vec![CAP_SHADER, CAP_MESH_EXT], vec!["SPV_EXT_mesh_shader"])
    } else {
        (vec![CAP_SHADER], vec![])
    };
    w.finish(&caps, &exts, 4, main, &interface, &[(7, vec![])])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn io(location: u32, scalar: Scalar, comps: u32) -> Io {
        Io {
            location,
            component: 0,
            scalar,
            comps,
            array: 0,
            per_primitive: false,
        }
    }

    #[test]
    fn producer_round_trips_through_reflection() {
        let inputs = vec![
            io(0, Scalar::F32, 4),
            io(1, Scalar::U32, 2),
            Io {
                array: 2,
                ..io(2, Scalar::F32, 3)
            },
        ];
        let (spv, mesh) = producer_for(&inputs);
        assert!(!mesh);
        let r = reflect(&spv).unwrap();
        assert_eq!(r.model, Some(Model::Vertex));
        assert_eq!(r.outputs, inputs);
        assert_eq!(r.output_builtins, vec![builtin::POSITION]);
    }

    #[test]
    fn per_primitive_inputs_get_a_mesh_producer() {
        let inputs = vec![
            io(0, Scalar::F32, 4),
            Io {
                per_primitive: true,
                ..io(1, Scalar::U32, 1)
            },
        ];
        let (spv, mesh) = producer_for(&inputs);
        assert!(mesh);
        let r = reflect(&spv).unwrap();
        assert_eq!(r.model, Some(Model::Mesh));
        assert_eq!(r.outputs, inputs);
        assert_eq!((r.mesh_max_vertices, r.mesh_max_primitives), (3, 1));
        assert_eq!(r.local_size, Some([1, 1, 1]));
    }

    #[test]
    fn consumer_reads_everything() {
        let outs = vec![
            io(0, Scalar::F32, 4),
            Io {
                component: 2,
                ..io(3, Scalar::I32, 2)
            },
        ];
        let spv = consumer_for(&outs);
        let r = reflect(&spv).unwrap();
        assert_eq!(r.model, Some(Model::Fragment));
        assert_eq!(r.inputs, outs);
        assert_eq!(r.outputs, vec![io(0, Scalar::F32, 4)]);
    }

    #[test]
    fn writer_ids_are_bounded() {
        let spv = consumer_for(&[io(0, Scalar::F32, 1)]);
        let bound = spv[3];
        let mut i = 5;
        while i < spv.len() {
            let n = (spv[i] >> 16) as usize;
            assert!(n > 0);
            i += n;
        }
        assert_eq!(i, spv.len());
        assert!(bound > 5);
    }
}
