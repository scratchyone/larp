//! The host-op tape: everything a program asks of a [`Device`], as data.
//!
//! [`Recorder`] wraps any device: it is a [`Device`] itself, forwards every
//! call, and appends each one to a tape with its objects as numbers. The
//! CPU's writes into mapped buffers are caught at each submission (any
//! mapped buffer whose bytes changed since the last one is written to the
//! tape whole), and every mapped buffer's bytes are hashed into the tape
//! when it is dropped ([`Op::Check`]). [`play`] runs a tape on any device
//! and compares those hashes, so a tape recorded on one backend replays on
//! the other and says, byte for byte, whether it came out the same.
//!
//! The layer's frames are marked with [`Recorder::frame`] (the replay lab's
//! frame counter), so a tape and the title-level capture line up.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, anyhow, bail, ensure};

use crate::*;

/// The tape file's first bytes.
pub const MAGIC: &[u8; 8] = b"LRHITAP2";

// ---------------------------------------------------------------- wire ----

pub struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Reader { b, at: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self.b.get(self.at..self.at + n).ok_or_else(|| anyhow!("tape ends at {}", self.at))?;
        self.at += n;
        Ok(s)
    }
    pub fn done(&self) -> bool {
        self.at >= self.b.len()
    }
}

pub trait Wire: Sized {
    fn put(&self, w: &mut Vec<u8>);
    fn get(r: &mut Reader) -> Result<Self>;
}

macro_rules! wire_num {
    ($($t:ty),*) => {$(
        impl Wire for $t {
            fn put(&self, w: &mut Vec<u8>) { w.extend_from_slice(&self.to_le_bytes()) }
            fn get(r: &mut Reader) -> Result<Self> { Ok(<$t>::from_le_bytes(r.take(size_of::<$t>())?.try_into().unwrap())) }
        }
    )*};
}
wire_num!(u8, u16, u32, u64, i32, f32);

impl Wire for bool {
    fn put(&self, w: &mut Vec<u8>) {
        w.push(*self as u8)
    }
    fn get(r: &mut Reader) -> Result<Self> {
        Ok(u8::get(r)? != 0)
    }
}

impl<T: Wire> Wire for Vec<T> {
    fn put(&self, w: &mut Vec<u8>) {
        (self.len() as u32).put(w);
        for x in self {
            x.put(w);
        }
    }
    fn get(r: &mut Reader) -> Result<Self> {
        let n = u32::get(r)? as usize;
        (0..n).map(|_| T::get(r)).collect()
    }
}

impl<T: Wire> Wire for Option<T> {
    fn put(&self, w: &mut Vec<u8>) {
        match self {
            None => w.push(0),
            Some(x) => {
                w.push(1);
                x.put(w)
            }
        }
    }
    fn get(r: &mut Reader) -> Result<Self> {
        Ok(if u8::get(r)? == 0 { None } else { Some(T::get(r)?) })
    }
}

impl<T: Wire + Copy + Default, const N: usize> Wire for [T; N] {
    fn put(&self, w: &mut Vec<u8>) {
        for x in self {
            x.put(w);
        }
    }
    fn get(r: &mut Reader) -> Result<Self> {
        let mut a = [T::default(); N];
        for x in a.iter_mut() {
            *x = T::get(r)?;
        }
        Ok(a)
    }
}

impl<A: Wire, B: Wire> Wire for (A, B) {
    fn put(&self, w: &mut Vec<u8>) {
        self.0.put(w);
        self.1.put(w);
    }
    fn get(r: &mut Reader) -> Result<Self> {
        Ok((A::get(r)?, B::get(r)?))
    }
}

impl<A: Wire, B: Wire, C: Wire> Wire for (A, B, C) {
    fn put(&self, w: &mut Vec<u8>) {
        self.0.put(w);
        self.1.put(w);
        self.2.put(w);
    }
    fn get(r: &mut Reader) -> Result<Self> {
        Ok((A::get(r)?, B::get(r)?, C::get(r)?))
    }
}

impl<A: Wire, B: Wire, C: Wire, E: Wire> Wire for (A, B, C, E) {
    fn put(&self, w: &mut Vec<u8>) {
        self.0.put(w);
        self.1.put(w);
        self.2.put(w);
        self.3.put(w);
    }
    fn get(r: &mut Reader) -> Result<Self> {
        Ok((A::get(r)?, B::get(r)?, C::get(r)?, E::get(r)?))
    }
}

impl Wire for String {
    fn put(&self, w: &mut Vec<u8>) {
        self.as_bytes().to_vec().put(w)
    }
    fn get(r: &mut Reader) -> Result<Self> {
        Ok(String::from_utf8_lossy(&Vec::<u8>::get(r)?).into_owned())
    }
}

macro_rules! wire_flags {
    ($($t:ident),*) => {$(
        impl Wire for $t {
            fn put(&self, w: &mut Vec<u8>) { self.0.put(w) }
            fn get(r: &mut Reader) -> Result<Self> { Ok($t(Wire::get(r)?)) }
        }
    )*};
}
wire_flags!(BufferUsage, TextureUsage, Stage, Access, ShadingRate);

macro_rules! wire_enum {
    ($t:ident { $($v:ident),* $(,)? }) => {
        impl Wire for $t {
            fn put(&self, w: &mut Vec<u8>) {
                let all = [$($t::$v),*];
                w.push(all.iter().position(|x| x == self).unwrap() as u8)
            }
            fn get(r: &mut Reader) -> Result<Self> {
                let all = [$($t::$v),*];
                let i = u8::get(r)? as usize;
                all.get(i).copied().ok_or_else(|| anyhow!(concat!("bad ", stringify!($t), " {}"), i))
            }
        }
    };
}
wire_enum!(QueueKind { Graphics, Compute, Copy });
wire_enum!(MemKind { Device, Upload, Readback, Shared, GpuUpload });
wire_enum!(HeapUse { Buffers, Textures, RenderTargets });
wire_enum!(TextureDim { D2, D3, D1 });
wire_enum!(DescriptorHeapKind { Resource, Sampler, Title });
wire_enum!(Filter { Point, Linear });
wire_enum!(AddressMode { Wrap, Clamp, Mirror });
wire_enum!(Topology { TriangleList, TriangleStrip, LineList, PointList });
wire_enum!(Cull { None, Front, Back });
wire_enum!(Compare { Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always });
wire_enum!(BlendFactor { Zero, One, SrcAlpha, InvSrcAlpha, DstAlpha, InvDstAlpha, SrcColor, InvSrcColor });
wire_enum!(BlendOp { Add, Subtract, RevSubtract, Min, Max });
wire_enum!(QueryKind { Timestamp, Occlusion });
wire_enum!(IndexFormat { U16, U32 });
wire_enum!(Layout { Undefined, Common, RenderTarget, UnorderedAccess, DepthWrite, DepthRead, ShaderResource, CopySource, CopyDest, Present, ShadingRate });
wire_enum!(Primitive { PointList, LineList, LineStrip, TriangleList, TriangleStrip, LineListAdj, LineStripAdj, TriangleListAdj, TriangleStripAdj });
wire_enum!(ShadingCombiner { Passthrough, Override, Min, Max, Sum });
wire_enum!(Residency { Low, Normal, Elevated, Critical });
wire_enum!(Plane { Color, Depth, Stencil });
wire_enum!(ViewShape { Auto, D1, D1Array, D2, D2Array, D3, Cube, CubeArray });
wire_enum!(ResolveMode { Average, Min, Max });

const NAMED_FORMATS: [Format; 16] = [
    Format::Rgba8Unorm,
    Format::Bgra8Unorm,
    Format::Rgba8Srgb,
    Format::Rgb10A2Unorm,
    Format::Rg11B10Float,
    Format::Rgba16Float,
    Format::Rgba32Float,
    Format::R32Float,
    Format::R32Uint,
    Format::R16Float,
    Format::Rg16Float,
    Format::R8Unorm,
    Format::R8Uint,
    Format::D32Float,
    Format::D24UnormS8Uint,
    Format::D32FloatS8Uint,
];

impl Wire for Format {
    fn put(&self, w: &mut Vec<u8>) {
        match NAMED_FORMATS.iter().position(|f| f == self) {
            Some(i) => w.push(i as u8),
            None => {
                w.push(255);
                self.dxgi().put(w)
            }
        }
    }
    fn get(r: &mut Reader) -> Result<Self> {
        Ok(match u8::get(r)? {
            255 => Format::Dxgi(u32::get(r)?),
            i => *NAMED_FORMATS.get(i as usize).ok_or_else(|| anyhow!("bad format {i}"))?,
        })
    }
}

impl Wire for Casts {
    fn put(&self, w: &mut Vec<u8>) {
        self.as_slice().to_vec().put(w)
    }
    fn get(r: &mut Reader) -> Result<Self> {
        Ok(Casts::of(&Vec::<Format>::get(r)?))
    }
}

macro_rules! wire_struct {
    ($t:ident { $($f:ident),* $(,)? }) => {
        impl Wire for $t {
            fn put(&self, w: &mut Vec<u8>) { $(self.$f.put(w);)* }
            fn get(r: &mut Reader) -> Result<Self> { Ok($t { $($f: Wire::get(r)?),* }) }
        }
    };
}
wire_struct!(HeapDesc { size, mem, usage });
wire_struct!(BufferDesc { size, usage, mem });
wire_struct!(TextureDesc { dim, format, width, height, depth_or_layers, mips, usage, samples, cube, casts });
wire_struct!(SamplerDesc { filter, address });
wire_struct!(Blend { src, dst, op, src_alpha, dst_alpha, op_alpha });
wire_struct!(ColorTarget { format, blend, write_mask });
wire_struct!(DepthState { format, test, write, compare });
wire_struct!(BufferLayout { offset, row_pitch, rows });
wire_struct!(TexRegion { plane, mip, layer, x, y, z, width, height, depth });
wire_struct!(Viewport { x, y, width, height, min_depth, max_depth });
wire_struct!(Rect { x, y, width, height });
wire_struct!(GlobalBarrier { sync_before, sync_after, access_before, access_after });
wire_struct!(SubRange { mip, mips, layer, layers });

impl Wire for LoadOp {
    fn put(&self, w: &mut Vec<u8>) {
        match self {
            LoadOp::Load => w.push(0),
            LoadOp::Clear(c) => {
                w.push(1);
                c.put(w)
            }
            LoadOp::Discard => w.push(2),
        }
    }
    fn get(r: &mut Reader) -> Result<Self> {
        Ok(match u8::get(r)? {
            0 => LoadOp::Load,
            1 => LoadOp::Clear(Wire::get(r)?),
            _ => LoadOp::Discard,
        })
    }
}

impl Wire for DepthLoad {
    fn put(&self, w: &mut Vec<u8>) {
        match self {
            DepthLoad::Load => w.push(0),
            DepthLoad::Clear(z, s) => {
                w.push(1);
                z.put(w);
                s.put(w)
            }
            DepthLoad::Discard => w.push(2),
        }
    }
    fn get(r: &mut Reader) -> Result<Self> {
        Ok(match u8::get(r)? {
            0 => DepthLoad::Load,
            1 => DepthLoad::Clear(Wire::get(r)?, Wire::get(r)?),
            _ => DepthLoad::Discard,
        })
    }
}

impl Wire for ClearValue {
    fn put(&self, w: &mut Vec<u8>) {
        match self {
            ClearValue::Float(v) => {
                w.push(0);
                v.put(w)
            }
            ClearValue::Uint(v) => {
                w.push(1);
                v.put(w)
            }
            ClearValue::DepthStencil(z, s) => {
                w.push(2);
                z.put(w);
                s.put(w)
            }
        }
    }
    fn get(r: &mut Reader) -> Result<Self> {
        Ok(match u8::get(r)? {
            0 => ClearValue::Float(Wire::get(r)?),
            1 => ClearValue::Uint(Wire::get(r)?),
            _ => ClearValue::DepthStencil(Wire::get(r)?, Wire::get(r)?),
        })
    }
}

/// A texture view by number.
#[derive(Clone, Copy, Debug)]
pub struct ViewRec {
    pub texture: u32,
    pub format: Option<Format>,
    pub plane: Plane,
    pub mip: u32,
    pub mips: u32,
    pub layer: u32,
    pub layers: u32,
    pub shape: ViewShape,
}
wire_struct!(ViewRec { texture, format, plane, mip, mips, layer, layers, shape });

/// A descriptor by numbers.
#[derive(Clone, Debug)]
pub enum DescRec {
    Sampled(ViewRec),
    Storage(ViewRec),
    Buffer(u32, u64, u64),
    Sampler(SamplerDesc),
    Null,
}

impl Wire for DescRec {
    fn put(&self, w: &mut Vec<u8>) {
        match self {
            DescRec::Sampled(v) => {
                w.push(0);
                v.put(w)
            }
            DescRec::Storage(v) => {
                w.push(1);
                v.put(w)
            }
            DescRec::Buffer(b, o, s) => {
                w.push(2);
                (*b, *o, *s).put(w)
            }
            DescRec::Sampler(s) => {
                w.push(3);
                s.put(w)
            }
            DescRec::Null => w.push(4),
        }
    }
    fn get(r: &mut Reader) -> Result<Self> {
        Ok(match u8::get(r)? {
            0 => DescRec::Sampled(Wire::get(r)?),
            1 => DescRec::Storage(Wire::get(r)?),
            2 => {
                let (b, o, s) = Wire::get(r)?;
                DescRec::Buffer(b, o, s)
            }
            3 => DescRec::Sampler(Wire::get(r)?),
            _ => DescRec::Null,
        })
    }
}

/// Where a resource's memory is: 0 committed, 1 placed (heap, offset), 2 reserved.
#[derive(Clone, Copy, Debug, Default)]
pub struct PlaceRec(pub u8, pub u32, pub u64);

impl Wire for PlaceRec {
    fn put(&self, w: &mut Vec<u8>) {
        (self.0, self.1, self.2).put(w)
    }
    fn get(r: &mut Reader) -> Result<Self> {
        let (a, b, c) = Wire::get(r)?;
        Ok(PlaceRec(a, b, c))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TexBarrierRec {
    pub sync: (Stage, Stage),
    pub access: (Access, Access),
    pub layout: (Layout, Layout),
    pub texture: u32,
    pub range: SubRange,
    pub discard: bool,
}
wire_struct!(TexBarrierRec { sync, access, layout, texture, range, discard });

macro_rules! ops {
    ($($name:ident { $($f:ident : $t:ty),* $(,)? }),* $(,)?) => {
        /// One host op.
        #[derive(Clone, Debug)]
        pub enum Op { $($name { $($f: $t),* }),* }
        impl Op {
            pub fn put(&self, w: &mut Vec<u8>) {
                let mut tag = 0u8;
                $(
                    #[allow(unused_variables)]
                    if let Op::$name { $($f),* } = self { w.push(tag); $($f.put(w);)* return; }
                    tag += 1;
                )*
                let _ = tag;
            }
            pub fn get(r: &mut Reader) -> Result<Op> {
                let t = u8::get(r)?;
                let mut tag = 0u8;
                $(
                    if t == tag { return Ok(Op::$name { $($f: <$t as Wire>::get(r)?),* }); }
                    tag += 1;
                )*
                let _ = tag;
                bail!("bad op {t}")
            }
        }
    };
}

ops! {
    Frame { n: u64 },
    Blob { id: u32, dxil: Vec<u8>, spirv: Vec<u8> },
    CreateHeap { id: u32, desc: HeapDesc, capture: Option<u64> },
    CreateBuffer { id: u32, desc: BufferDesc, at: PlaceRec, capture: Option<[u64; 2]>, address: u64 },
    CreateTexture { id: u32, desc: TextureDesc, at: PlaceRec },
    CreateDescriptorHeap { id: u32, kind: DescriptorHeapKind, slots: u32 },
    WriteDescriptor { heap: u32, slot: u32, view: DescRec },
    CreateCompute { id: u32, code: u32, subgroup: Option<u32> },
    CreateGraphics { id: u32, vs: u32, ps: Option<u32>, topology: Topology, cull: Cull, front_ccw: bool, depth_clip: bool, targets: Vec<ColorTarget>, depth: Option<DepthState> },
    CreateTimeline { id: u32, initial: u64 },
    HostWait { timeline: u32, value: u64 },
    HostSignal { timeline: u32, value: u64 },
    CreateQueryPool { id: u32, kind: QueryKind, count: u32 },
    ResetQueriesHost { pool: u32, first: u32, count: u32 },
    CreateList { id: u32, queue: QueueKind },
    Submit { queue: QueueKind, lists: Vec<u32>, waits: Vec<(u32, u64)>, signals: Vec<(u32, u64)> },
    BindSparse { queue: QueueKind, buffer: u32, binds: Vec<(u64, u64, Option<(u32, u64)>)>, waits: Vec<(u32, u64)>, signals: Vec<(u32, u64)> },
    Fill { buffer: u32, bytes: Vec<u8> },
    Check { buffer: u32, hash: [u8; 32] },
    HeapResidency { heap: u32, residency: Residency },
    BufferResidency { buffer: u32, residency: Residency },
    WaitIdle {},
    Destroy { id: u32 },
    AddressTaken { buffer: u32 },
    Begin { list: u32 },
    End { list: u32 },
    Barriers { list: u32, globals: Vec<GlobalBarrier>, buffers: Vec<((Stage, Stage), (Access, Access), u32)>, textures: Vec<TexBarrierRec> },
    CopyBuffer { list: u32, src: u32, src_offset: u64, dst: u32, dst_offset: u64, size: u64 },
    CopyBufferToTexture { list: u32, src: u32, layout: BufferLayout, dst: u32, region: TexRegion },
    CopyTextureToBuffer { list: u32, src: u32, region: TexRegion, dst: u32, layout: BufferLayout },
    CopyTexture { list: u32, src: u32, region: TexRegion, dst: u32, dst_region: TexRegion },
    SetHeaps { list: u32, resources: u32, samplers: u32 },
    SetPipeline { list: u32, pipeline: u32 },
    Push { list: u32, offset: u32, data: Vec<u32> },
    Dispatch { list: u32, x: u32, y: u32, z: u32 },
    DispatchIndirect { list: u32, args: u32, offset: u64 },
    BeginRender { list: u32, colors: Vec<(ViewRec, LoadOp, bool)>, depth: Option<(ViewRec, DepthLoad, (bool, bool))>, size: (u32, u32), rate_image: Option<u32> },
    EndRender { list: u32 },
    SetViewport { list: u32, viewport: Viewport },
    SetScissor { list: u32, rect: Rect },
    SetIndexBuffer { list: u32, buffer: u32, offset: u64, format: IndexFormat },
    Draw { list: u32, a: [u32; 4] },
    DrawIndexed { list: u32, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32 },
    DrawIndirect { list: u32, indexed: bool, args: u32, offset: u64, count: u32 },
    DrawIndirectCount { list: u32, kind: u8, args: u32, offset: u64, max: u32, stride: u32, count: Option<(u32, u64)> },
    DrawMesh { list: u32, x: u32, y: u32, z: u32 },
    SetVertexBuffers { list: u32, first: u32, views: Vec<(u32, u64, u64, u32)> },
    SetPrimitive { list: u32, primitive: Primitive },
    SetStencilRef { list: u32, reference: u32 },
    SetBlendFactor { list: u32, factor: [f32; 4] },
    SetDepthBounds { list: u32, min: f32, max: f32 },
    ResetQueries { list: u32, pool: u32, first: u32, count: u32 },
    SetShadingRate { list: u32, rate: ShadingRate, combiners: (ShadingCombiner, ShadingCombiner) },
    Timestamp { list: u32, pool: u32, index: u32 },
    ResolveQueries { list: u32, pool: u32, first: u32, count: u32, dst: u32, offset: u64 },
    BeginMarker { list: u32, text: String },
    EndMarker { list: u32 },
    ClearTexture { list: u32, view: ViewRec, layout: Layout, value: ClearValue, rects: Vec<Rect> },
    ResolveTexture { list: u32, src: ViewRec, dst: ViewRec, mode: ResolveMode, rect: Option<Rect> },
    CreateTitleCompute { id: u32, code: u32, subgroup: Option<u32>, static_samplers: Vec<SamplerDesc> },
    SetTitleHeap { list: u32, heap: u32 },
}

// ------------------------------------------------------------ recorder ----

struct Mapped {
    ptr: usize,
    len: usize,
    /// Written by the CPU (upload-like): its bytes go on the tape at submissions.
    cpu_writes: bool,
    last: Option<[u8; 32]>,
}

pub struct Sink {
    bytes: Mutex<Vec<u8>>,
    next: AtomicU32,
    blobs: Mutex<HashMap<[u8; 32], u32>>,
    mapped: Mutex<HashMap<u32, Mapped>>,
    heap_mem: Mutex<HashMap<u32, MemKind>>,
    /// Buffers whose device address the program asked for.
    taken: Mutex<std::collections::HashSet<u32>>,
    ops: AtomicU32,
}

impl Sink {
    fn push(&self, op: Op) {
        let mut b = self.bytes.lock().unwrap();
        op.put(&mut b);
        self.ops.fetch_add(1, Ordering::Relaxed);
    }
    fn id(&self) -> u32 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }
    fn blob(&self, code: ShaderCode<'_>) -> u32 {
        let mut h = blake3::Hasher::new();
        h.update(&(code.dxil.len() as u64).to_le_bytes());
        h.update(code.dxil);
        h.update(code.spirv);
        let key = *h.finalize().as_bytes();
        let mut blobs = self.blobs.lock().unwrap();
        if let Some(id) = blobs.get(&key) {
            return *id;
        }
        let id = self.id();
        blobs.insert(key, id);
        drop(blobs);
        self.push(Op::Blob { id, dxil: code.dxil.to_vec(), spirv: code.spirv.to_vec() });
        id
    }
    /// The bytes of every CPU-written mapped buffer that changed, onto the tape.
    fn flush_mapped(&self) {
        let mut fills = Vec::new();
        {
            let mut m = self.mapped.lock().unwrap();
            for (id, b) in m.iter_mut() {
                if !b.cpu_writes {
                    continue;
                }
                let bytes = unsafe { std::slice::from_raw_parts(b.ptr as *const u8, b.len) };
                let h = *blake3::hash(bytes).as_bytes();
                if b.last != Some(h) {
                    b.last = Some(h);
                    fills.push(Op::Fill { buffer: *id, bytes: bytes.to_vec() });
                }
            }
        }
        for f in fills {
            self.push(f);
        }
    }
    pub fn op_count(&self) -> u32 {
        self.ops.load(Ordering::Relaxed)
    }
}

/// An object of the recorded device with its tape number.
pub struct Rec<T> {
    pub id: u32,
    pub inner: T,
    sink: Arc<Sink>,
}

impl<T> Drop for Rec<T> {
    fn drop(&mut self) {
        if let Some(m) = self.sink.mapped.lock().unwrap().remove(&self.id) {
            let bytes = unsafe { std::slice::from_raw_parts(m.ptr as *const u8, m.len) };
            self.sink.push(Op::Check { buffer: self.id, hash: *blake3::hash(bytes).as_bytes() });
        }
        self.sink.push(Op::Destroy { id: self.id });
    }
}

/// A device that records every call onto a tape.
pub struct Recorder<D: Device> {
    pub inner: D,
    sink: Arc<Sink>,
}

impl<D: Device> Recorder<D> {
    pub fn new(inner: D) -> Self {
        let sink = Arc::new(Sink {
            bytes: Mutex::new(MAGIC.to_vec()),
            next: AtomicU32::new(1),
            blobs: Mutex::new(HashMap::new()),
            mapped: Mutex::new(HashMap::new()),
            heap_mem: Mutex::new(HashMap::new()),
            taken: Mutex::new(Default::default()),
            ops: AtomicU32::new(0),
        });
        Recorder { inner, sink }
    }

    /// Marks the start of frame `n` (the replay lab's frame counter).
    pub fn frame(&self, n: u64) {
        self.sink.push(Op::Frame { n });
    }

    /// The tape so far.
    pub fn tape(&self) -> Vec<u8> {
        self.sink.bytes.lock().unwrap().clone()
    }

    pub fn op_count(&self) -> u32 {
        self.sink.op_count()
    }

    fn rec<T>(&self, id: u32, inner: T) -> Rec<T> {
        Rec { id, inner, sink: self.sink.clone() }
    }
}

fn view_rec<D: Device>(v: &TextureView<'_, Recorder<D>>) -> ViewRec {
    ViewRec {
        texture: v.texture.id,
        format: v.format,
        plane: v.plane,
        mip: v.mip,
        mips: v.mips,
        layer: v.layer,
        layers: v.layers,
        shape: v.shape,
    }
}

fn view_inner<'a, D: Device>(v: &TextureView<'a, Recorder<D>>) -> TextureView<'a, D> {
    TextureView {
        texture: &v.texture.inner,
        format: v.format,
        plane: v.plane,
        mip: v.mip,
        mips: v.mips,
        layer: v.layer,
        layers: v.layers,
        shape: v.shape,
    }
}

fn place<'a, D: Device>(at: &Placement<'a, Rec<D::Heap>>) -> (PlaceRec, Placement<'a, D::Heap>) {
    match at {
        Placement::Committed => (PlaceRec(0, 0, 0), Placement::Committed),
        Placement::Placed(h, o) => (PlaceRec(1, h.id, *o), Placement::Placed(&h.inner, *o)),
        Placement::Reserved => (PlaceRec(2, 0, 0), Placement::Reserved),
    }
}

fn tl_recs<'a, D: Device>(list: &[(&'a Rec<D::Timeline>, u64)]) -> (Vec<(u32, u64)>, Vec<(&'a D::Timeline, u64)>) {
    (list.iter().map(|(t, v)| (t.id, *v)).collect(), list.iter().map(|(t, v)| (&t.inner, *v)).collect())
}

impl<D: Device> Device for Recorder<D> {
    type Buffer = Rec<D::Buffer>;
    type Texture = Rec<D::Texture>;
    type Heap = Rec<D::Heap>;
    type Timeline = Rec<D::Timeline>;
    type Pipeline = Rec<D::Pipeline>;
    type DescriptorHeap = Rec<D::DescriptorHeap>;
    type QueryPool = Rec<D::QueryPool>;
    type List = RecList<D>;

    fn backend(&self) -> &'static str {
        self.inner.backend()
    }
    fn caps(&self) -> &Caps {
        self.inner.caps()
    }
    fn create_heap(&self, desc: &HeapDesc) -> Result<Self::Heap> {
        let h = self.inner.create_heap(desc)?;
        let id = self.sink.id();
        self.sink.push(Op::CreateHeap { id, desc: *desc, capture: self.inner.heap_capture(&h) });
        self.sink.heap_mem.lock().unwrap().insert(id, desc.mem);
        Ok(self.rec(id, h))
    }
    fn buffer_footprint(&self, desc: &BufferDesc) -> (u64, u64) {
        self.inner.buffer_footprint(desc)
    }
    fn texture_footprint(&self, desc: &TextureDesc) -> (u64, u64) {
        self.inner.texture_footprint(desc)
    }
    fn create_buffer(&self, desc: &BufferDesc, at: Placement<'_, Self::Heap>) -> Result<Self::Buffer> {
        let mem = match &at {
            Placement::Placed(h, _) => *self.sink.heap_mem.lock().unwrap().get(&h.id).unwrap_or(&desc.mem),
            _ => desc.mem,
        };
        let (pr, at) = place::<D>(&at);
        let b = self.inner.create_buffer(desc, at)?;
        let id = self.sink.id();
        self.sink.push(Op::CreateBuffer { id, desc: *desc, at: pr, capture: self.inner.address_capture(&b), address: self.inner.device_address(&b) });
        if let Some(p) = self.inner.mapped(&b) {
            let cpu_writes = matches!(mem, MemKind::Upload | MemKind::Shared | MemKind::GpuUpload);
            // The bytes a mapped buffer starts with are part of the state:
            // bytes nobody writes (row padding of a readback) must come out
            // the same on replay.
            let bytes = unsafe { std::slice::from_raw_parts(p as *const u8, desc.size as usize) };
            let last = *blake3::hash(bytes).as_bytes();
            self.sink.push(Op::Fill { buffer: id, bytes: bytes.to_vec() });
            self.sink.mapped.lock().unwrap().insert(id, Mapped { ptr: p as usize, len: desc.size as usize, cpu_writes, last: Some(last) });
        }
        Ok(self.rec(id, b))
    }
    fn create_texture(&self, desc: &TextureDesc, at: Placement<'_, Self::Heap>) -> Result<Self::Texture> {
        let (pr, at) = place::<D>(&at);
        let t = self.inner.create_texture(desc, at)?;
        let id = self.sink.id();
        self.sink.push(Op::CreateTexture { id, desc: *desc, at: pr });
        Ok(self.rec(id, t))
    }
    fn device_address(&self, buffer: &Self::Buffer) -> u64 {
        if self.sink.taken.lock().unwrap().insert(buffer.id) {
            self.sink.push(Op::AddressTaken { buffer: buffer.id });
        }
        self.inner.device_address(&buffer.inner)
    }
    fn mapped(&self, buffer: &Self::Buffer) -> Option<*mut u8> {
        self.inner.mapped(&buffer.inner)
    }
    fn create_descriptor_heap(&self, kind: DescriptorHeapKind, slots: u32) -> Result<Self::DescriptorHeap> {
        let h = self.inner.create_descriptor_heap(kind, slots)?;
        let id = self.sink.id();
        self.sink.push(Op::CreateDescriptorHeap { id, kind, slots });
        Ok(self.rec(id, h))
    }
    fn write_descriptor(&self, heap: &Self::DescriptorHeap, slot: u32, view: View<'_, Self>) {
        let (rec, inner) = match view {
            View::SampledTexture(v) => (DescRec::Sampled(view_rec(&v)), View::SampledTexture(view_inner(&v))),
            View::StorageTexture(v) => (DescRec::Storage(view_rec(&v)), View::StorageTexture(view_inner(&v))),
            View::StorageBuffer { buffer, offset, size } => {
                (DescRec::Buffer(buffer.id, offset, size), View::StorageBuffer { buffer: &buffer.inner, offset, size })
            }
            View::Sampler(s) => (DescRec::Sampler(s), View::Sampler(s)),
            View::Null => (DescRec::Null, View::Null),
        };
        self.sink.push(Op::WriteDescriptor { heap: heap.id, slot, view: rec });
        self.inner.write_descriptor(&heap.inner, slot, inner);
    }
    fn create_compute_pipeline(&self, desc: &ComputeDesc<'_>) -> Result<Self::Pipeline> {
        let p = self.inner.create_compute_pipeline(desc)?;
        let code = self.sink.blob(desc.code);
        let id = self.sink.id();
        self.sink.push(Op::CreateCompute { id, code, subgroup: desc.subgroup });
        Ok(self.rec(id, p))
    }
    fn create_graphics_pipeline(&self, desc: &GraphicsDesc<'_>) -> Result<Self::Pipeline> {
        let p = self.inner.create_graphics_pipeline(desc)?;
        let vs = self.sink.blob(desc.vs);
        let ps = desc.ps.map(|c| self.sink.blob(c));
        let id = self.sink.id();
        self.sink.push(Op::CreateGraphics {
            id,
            vs,
            ps,
            topology: desc.topology,
            cull: desc.cull,
            front_ccw: desc.front_ccw,
            depth_clip: desc.depth_clip,
            targets: desc.targets.to_vec(),
            depth: desc.depth,
        });
        Ok(self.rec(id, p))
    }
    fn create_timeline(&self, initial: u64) -> Result<Self::Timeline> {
        let t = self.inner.create_timeline(initial)?;
        let id = self.sink.id();
        self.sink.push(Op::CreateTimeline { id, initial });
        Ok(self.rec(id, t))
    }
    fn timeline_value(&self, t: &Self::Timeline) -> u64 {
        self.inner.timeline_value(&t.inner)
    }
    fn wait_timeline(&self, t: &Self::Timeline, value: u64, timeout_ms: u32) -> Result<bool> {
        let r = self.inner.wait_timeline(&t.inner, value, timeout_ms)?;
        if r {
            self.sink.push(Op::HostWait { timeline: t.id, value });
        }
        Ok(r)
    }
    fn signal_timeline(&self, t: &Self::Timeline, value: u64) -> Result<()> {
        self.sink.flush_mapped();
        self.sink.push(Op::HostSignal { timeline: t.id, value });
        self.inner.signal_timeline(&t.inner, value)
    }
    fn create_query_pool(&self, kind: QueryKind, count: u32) -> Result<Self::QueryPool> {
        let p = self.inner.create_query_pool(kind, count)?;
        let id = self.sink.id();
        self.sink.push(Op::CreateQueryPool { id, kind, count });
        Ok(self.rec(id, p))
    }
    fn reset_queries_host(&self, pool: &Self::QueryPool, first: u32, count: u32) {
        self.sink.push(Op::ResetQueriesHost { pool: pool.id, first, count });
        self.inner.reset_queries_host(&pool.inner, first, count)
    }
    fn calibrate(&self, queue: QueueKind) -> Option<(u64, u64)> {
        self.inner.calibrate(queue)
    }
    fn create_list(&self, queue: QueueKind) -> Result<Self::List> {
        let l = self.inner.create_list(queue)?;
        let id = self.sink.id();
        self.sink.push(Op::CreateList { id, queue });
        Ok(RecList { id, inner: l, sink: self.sink.clone() })
    }
    fn submit(
        &self,
        queue: QueueKind,
        lists: &[&Self::List],
        waits: &[(&Self::Timeline, u64)],
        signals: &[(&Self::Timeline, u64)],
    ) -> Result<()> {
        self.sink.flush_mapped();
        let (wr, wi) = tl_recs::<D>(waits);
        let (sr, si) = tl_recs::<D>(signals);
        self.sink.push(Op::Submit { queue, lists: lists.iter().map(|l| l.id).collect(), waits: wr, signals: sr });
        let inner: Vec<&D::List> = lists.iter().map(|l| &l.inner).collect();
        self.inner.submit(queue, &inner, &wi, &si)
    }
    fn bind_sparse(
        &self,
        queue: QueueKind,
        buffer: &Self::Buffer,
        binds: &[SparseBind<'_, Self::Heap>],
        waits: &[(&Self::Timeline, u64)],
        signals: &[(&Self::Timeline, u64)],
    ) -> Result<()> {
        self.sink.flush_mapped();
        let (wr, wi) = tl_recs::<D>(waits);
        let (sr, si) = tl_recs::<D>(signals);
        self.sink.push(Op::BindSparse {
            queue,
            buffer: buffer.id,
            binds: binds.iter().map(|b| (b.offset, b.size, b.memory.map(|(h, o)| (h.id, o)))).collect(),
            waits: wr,
            signals: sr,
        });
        let inner: Vec<SparseBind<'_, D::Heap>> = binds
            .iter()
            .map(|b| SparseBind { offset: b.offset, size: b.size, memory: b.memory.map(|(h, o)| (&h.inner, o)) })
            .collect();
        self.inner.bind_sparse(queue, &buffer.inner, &inner, &wi, &si)
    }
    fn memory_budget(&self) -> Option<MemoryBudget> {
        self.inner.memory_budget()
    }
    fn set_heap_residency(&self, heap: &Self::Heap, residency: Residency) {
        self.sink.push(Op::HeapResidency { heap: heap.id, residency });
        self.inner.set_heap_residency(&heap.inner, residency)
    }
    fn set_buffer_residency(&self, buffer: &Self::Buffer, residency: Residency) {
        self.sink.push(Op::BufferResidency { buffer: buffer.id, residency });
        self.inner.set_buffer_residency(&buffer.inner, residency)
    }
    fn create_title_compute_pipeline(&self, desc: &ComputeDesc<'_>, static_samplers: &[SamplerDesc]) -> Result<Self::Pipeline> {
        let p = self.inner.create_title_compute_pipeline(desc, static_samplers)?;
        let code = self.sink.blob(desc.code);
        let id = self.sink.id();
        self.sink.push(Op::CreateTitleCompute { id, code, subgroup: desc.subgroup, static_samplers: static_samplers.to_vec() });
        Ok(self.rec(id, p))
    }
    fn wait_idle(&self) -> Result<()> {
        self.inner.wait_idle()?;
        self.sink.push(Op::WaitIdle {});
        Ok(())
    }
}

pub struct RecList<D: Device> {
    pub id: u32,
    pub inner: D::List,
    sink: Arc<Sink>,
}

impl<D: Device> Drop for RecList<D> {
    fn drop(&mut self) {
        self.sink.push(Op::Destroy { id: self.id });
    }
}

impl<D: Device> CommandList<Recorder<D>> for RecList<D> {
    fn begin(&mut self) -> Result<()> {
        self.sink.push(Op::Begin { list: self.id });
        self.inner.begin()
    }
    fn end(&mut self) -> Result<()> {
        self.sink.push(Op::End { list: self.id });
        self.inner.end()
    }
    fn barriers(
        &mut self,
        globals: &[GlobalBarrier],
        buffers: &[BufferBarrier<'_, Recorder<D>>],
        textures: &[TextureBarrier<'_, Recorder<D>>],
    ) {
        self.sink.push(Op::Barriers {
            list: self.id,
            globals: globals.to_vec(),
            buffers: buffers
                .iter()
                .map(|b| ((b.sync_before, b.sync_after), (b.access_before, b.access_after), b.buffer.id))
                .collect(),
            textures: textures
                .iter()
                .map(|b| TexBarrierRec {
                    sync: (b.sync_before, b.sync_after),
                    access: (b.access_before, b.access_after),
                    layout: (b.layout_before, b.layout_after),
                    texture: b.texture.id,
                    range: b.range,
                    discard: b.discard,
                })
                .collect(),
        });
        let bb: Vec<BufferBarrier<'_, D>> = buffers
            .iter()
            .map(|b| BufferBarrier {
                sync_before: b.sync_before,
                sync_after: b.sync_after,
                access_before: b.access_before,
                access_after: b.access_after,
                buffer: &b.buffer.inner,
            })
            .collect();
        let tb: Vec<TextureBarrier<'_, D>> = textures
            .iter()
            .map(|b| TextureBarrier {
                sync_before: b.sync_before,
                sync_after: b.sync_after,
                access_before: b.access_before,
                access_after: b.access_after,
                layout_before: b.layout_before,
                layout_after: b.layout_after,
                texture: &b.texture.inner,
                range: b.range,
                discard: b.discard,
            })
            .collect();
        self.inner.barriers(globals, &bb, &tb)
    }
    fn copy_buffer(&mut self, src: &Rec<D::Buffer>, src_offset: u64, dst: &Rec<D::Buffer>, dst_offset: u64, size: u64) {
        self.sink.push(Op::CopyBuffer { list: self.id, src: src.id, src_offset, dst: dst.id, dst_offset, size });
        self.inner.copy_buffer(&src.inner, src_offset, &dst.inner, dst_offset, size)
    }
    fn copy_buffer_to_texture(&mut self, src: &Rec<D::Buffer>, layout: BufferLayout, dst: &Rec<D::Texture>, region: TexRegion) {
        self.sink.push(Op::CopyBufferToTexture { list: self.id, src: src.id, layout, dst: dst.id, region });
        self.inner.copy_buffer_to_texture(&src.inner, layout, &dst.inner, region)
    }
    fn copy_texture_to_buffer(&mut self, src: &Rec<D::Texture>, region: TexRegion, dst: &Rec<D::Buffer>, layout: BufferLayout) {
        self.sink.push(Op::CopyTextureToBuffer { list: self.id, src: src.id, region, dst: dst.id, layout });
        self.inner.copy_texture_to_buffer(&src.inner, region, &dst.inner, layout)
    }
    fn copy_texture(&mut self, src: &Rec<D::Texture>, region: TexRegion, dst: &Rec<D::Texture>, dst_region: TexRegion) {
        self.sink.push(Op::CopyTexture { list: self.id, src: src.id, region, dst: dst.id, dst_region });
        self.inner.copy_texture(&src.inner, region, &dst.inner, dst_region)
    }
    fn set_descriptor_heaps(&mut self, resources: &Rec<D::DescriptorHeap>, samplers: &Rec<D::DescriptorHeap>) {
        self.sink.push(Op::SetHeaps { list: self.id, resources: resources.id, samplers: samplers.id });
        self.inner.set_descriptor_heaps(&resources.inner, &samplers.inner)
    }
    fn set_pipeline(&mut self, p: &Rec<D::Pipeline>) {
        self.sink.push(Op::SetPipeline { list: self.id, pipeline: p.id });
        self.inner.set_pipeline(&p.inner)
    }
    fn push(&mut self, offset: u32, data: &[u32]) {
        self.sink.push(Op::Push { list: self.id, offset, data: data.to_vec() });
        self.inner.push(offset, data)
    }
    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.sink.push(Op::Dispatch { list: self.id, x, y, z });
        self.inner.dispatch(x, y, z)
    }
    fn dispatch_indirect(&mut self, args: &Rec<D::Buffer>, offset: u64) {
        self.sink.push(Op::DispatchIndirect { list: self.id, args: args.id, offset });
        self.inner.dispatch_indirect(&args.inner, offset)
    }
    fn begin_render(&mut self, desc: &RenderDesc<'_, Recorder<D>>) {
        self.sink.push(Op::BeginRender {
            list: self.id,
            colors: desc.colors.iter().map(|c| (view_rec(&c.view), c.load, c.store)).collect(),
            depth: desc.depth.as_ref().map(|d| (view_rec(&d.view), d.load, (d.store, d.read_only))),
            size: (desc.width, desc.height),
            rate_image: desc.shading_rate_image.map(|t| t.id),
        });
        let colors: Vec<RenderTarget<'_, D>> =
            desc.colors.iter().map(|c| RenderTarget { view: view_inner(&c.view), load: c.load, store: c.store }).collect();
        let depth = desc
            .depth
            .as_ref()
            .map(|d| DepthTarget { view: view_inner(&d.view), load: d.load, store: d.store, read_only: d.read_only });
        self.inner.begin_render(&RenderDesc {
            colors: &colors,
            depth,
            width: desc.width,
            height: desc.height,
            shading_rate_image: desc.shading_rate_image.map(|t| &t.inner),
        })
    }
    fn end_render(&mut self) {
        self.sink.push(Op::EndRender { list: self.id });
        self.inner.end_render()
    }
    fn set_viewport(&mut self, viewport: Viewport) {
        self.sink.push(Op::SetViewport { list: self.id, viewport });
        self.inner.set_viewport(viewport)
    }
    fn set_scissor(&mut self, rect: Rect) {
        self.sink.push(Op::SetScissor { list: self.id, rect });
        self.inner.set_scissor(rect)
    }
    fn set_index_buffer(&mut self, b: &Rec<D::Buffer>, offset: u64, format: IndexFormat) {
        self.sink.push(Op::SetIndexBuffer { list: self.id, buffer: b.id, offset, format });
        self.inner.set_index_buffer(&b.inner, offset, format)
    }
    fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        self.sink.push(Op::Draw { list: self.id, a: [vertices, instances, first_vertex, first_instance] });
        self.inner.draw(vertices, instances, first_vertex, first_instance)
    }
    fn draw_indexed(&mut self, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32) {
        self.sink.push(Op::DrawIndexed { list: self.id, indices, instances, first_index, base_vertex, first_instance });
        self.inner.draw_indexed(indices, instances, first_index, base_vertex, first_instance)
    }
    fn draw_indirect(&mut self, args: &Rec<D::Buffer>, offset: u64, count: u32) {
        self.sink.push(Op::DrawIndirect { list: self.id, indexed: false, args: args.id, offset, count });
        self.inner.draw_indirect(&args.inner, offset, count)
    }
    fn draw_indexed_indirect(&mut self, args: &Rec<D::Buffer>, offset: u64, count: u32) {
        self.sink.push(Op::DrawIndirect { list: self.id, indexed: true, args: args.id, offset, count });
        self.inner.draw_indexed_indirect(&args.inner, offset, count)
    }
    fn draw_indirect_count(
        &mut self,
        args: &Rec<D::Buffer>,
        offset: u64,
        max: u32,
        stride: u32,
        count: Option<IndirectCount<'_, Recorder<D>>>,
    ) {
        self.sink.push(Op::DrawIndirectCount {
            list: self.id,
            kind: 0,
            args: args.id,
            offset,
            max,
            stride,
            count: count.as_ref().map(|c| (c.buffer.id, c.offset)),
        });
        self.inner.draw_indirect_count(&args.inner, offset, max, stride, count.map(|c| IndirectCount { buffer: &c.buffer.inner, offset: c.offset }))
    }
    fn draw_indexed_indirect_count(
        &mut self,
        args: &Rec<D::Buffer>,
        offset: u64,
        max: u32,
        stride: u32,
        count: Option<IndirectCount<'_, Recorder<D>>>,
    ) {
        self.sink.push(Op::DrawIndirectCount {
            list: self.id,
            kind: 1,
            args: args.id,
            offset,
            max,
            stride,
            count: count.as_ref().map(|c| (c.buffer.id, c.offset)),
        });
        self.inner.draw_indexed_indirect_count(
            &args.inner,
            offset,
            max,
            stride,
            count.map(|c| IndirectCount { buffer: &c.buffer.inner, offset: c.offset }),
        )
    }
    fn draw_mesh(&mut self, x: u32, y: u32, z: u32) {
        self.sink.push(Op::DrawMesh { list: self.id, x, y, z });
        self.inner.draw_mesh(x, y, z)
    }
    fn draw_mesh_indirect_count(
        &mut self,
        args: &Rec<D::Buffer>,
        offset: u64,
        max: u32,
        stride: u32,
        count: Option<IndirectCount<'_, Recorder<D>>>,
    ) {
        self.sink.push(Op::DrawIndirectCount {
            list: self.id,
            kind: 2,
            args: args.id,
            offset,
            max,
            stride,
            count: count.as_ref().map(|c| (c.buffer.id, c.offset)),
        });
        self.inner.draw_mesh_indirect_count(
            &args.inner,
            offset,
            max,
            stride,
            count.map(|c| IndirectCount { buffer: &c.buffer.inner, offset: c.offset }),
        )
    }
    fn set_vertex_buffers(&mut self, first: u32, views: &[VertexBuffer<'_, Recorder<D>>]) {
        self.sink.push(Op::SetVertexBuffers {
            list: self.id,
            first,
            views: views.iter().map(|v| (v.buffer.id, v.offset, v.size, v.stride)).collect(),
        });
        let inner: Vec<VertexBuffer<'_, D>> =
            views.iter().map(|v| VertexBuffer { buffer: &v.buffer.inner, offset: v.offset, size: v.size, stride: v.stride }).collect();
        self.inner.set_vertex_buffers(first, &inner)
    }
    fn set_primitive(&mut self, primitive: Primitive) {
        self.sink.push(Op::SetPrimitive { list: self.id, primitive });
        self.inner.set_primitive(primitive)
    }
    fn set_stencil_ref(&mut self, reference: u32) {
        self.sink.push(Op::SetStencilRef { list: self.id, reference });
        self.inner.set_stencil_ref(reference)
    }
    fn set_blend_factor(&mut self, factor: [f32; 4]) {
        self.sink.push(Op::SetBlendFactor { list: self.id, factor });
        self.inner.set_blend_factor(factor)
    }
    fn set_depth_bounds(&mut self, min: f32, max: f32) {
        self.sink.push(Op::SetDepthBounds { list: self.id, min, max });
        self.inner.set_depth_bounds(min, max)
    }
    fn reset_queries(&mut self, pool: &Rec<D::QueryPool>, first: u32, count: u32) {
        self.sink.push(Op::ResetQueries { list: self.id, pool: pool.id, first, count });
        self.inner.reset_queries(&pool.inner, first, count)
    }
    fn set_shading_rate(&mut self, rate: ShadingRate, combiners: [ShadingCombiner; 2]) {
        self.sink.push(Op::SetShadingRate { list: self.id, rate, combiners: (combiners[0], combiners[1]) });
        self.inner.set_shading_rate(rate, combiners)
    }
    fn timestamp(&mut self, pool: &Rec<D::QueryPool>, index: u32) {
        self.sink.push(Op::Timestamp { list: self.id, pool: pool.id, index });
        self.inner.timestamp(&pool.inner, index)
    }
    fn resolve_queries(&mut self, pool: &Rec<D::QueryPool>, first: u32, count: u32, dst: &Rec<D::Buffer>, offset: u64) {
        self.sink.push(Op::ResolveQueries { list: self.id, pool: pool.id, first, count, dst: dst.id, offset });
        self.inner.resolve_queries(&pool.inner, first, count, &dst.inner, offset)
    }
    fn begin_marker(&mut self, text: &str) {
        self.sink.push(Op::BeginMarker { list: self.id, text: text.to_owned() });
        self.inner.begin_marker(text)
    }
    fn end_marker(&mut self) {
        self.sink.push(Op::EndMarker { list: self.id });
        self.inner.end_marker()
    }
    fn set_title_heap(&mut self, heap: &Rec<D::DescriptorHeap>) {
        self.sink.push(Op::SetTitleHeap { list: self.id, heap: heap.id });
        self.inner.set_title_heap(&heap.inner)
    }
    fn clear_texture(&mut self, view: TextureView<'_, Recorder<D>>, layout: Layout, value: ClearValue, rects: &[Rect]) {
        self.sink.push(Op::ClearTexture { list: self.id, view: view_rec(&view), layout, value, rects: rects.to_vec() });
        self.inner.clear_texture(view_inner(&view), layout, value, rects)
    }
    fn resolve_texture(&mut self, src: TextureView<'_, Recorder<D>>, dst: TextureView<'_, Recorder<D>>, mode: ResolveMode, rect: Option<Rect>) {
        self.sink.push(Op::ResolveTexture { list: self.id, src: view_rec(&src), dst: view_rec(&dst), mode, rect });
        self.inner.resolve_texture(view_inner(&src), view_inner(&dst), mode, rect)
    }
}

// -------------------------------------------------------------- player ----

/// What a replay found.
#[derive(Debug, Default)]
pub struct Report {
    pub ops: u64,
    pub frames: u64,
    pub submits: u64,
    pub checks: u64,
    /// Buffers made at another device address than the recording's: a
    /// program that keeps addresses in its data reads wrong there.
    pub relocated: u64,
    moved: Vec<u32>,
    /// Relocated buffers whose address the program had asked for.
    pub moved_taken: u64,
    /// The last frame mark seen.
    pub frame: u64,
    pub mismatches: Vec<String>,
    /// Ops the device refused (with why), counted, first few kept.
    pub failures: Vec<String>,
}

enum Obj<D: Device> {
    Buffer(D::Buffer, BufferDesc),
    Texture(D::Texture),
    Heap(D::Heap),
    Timeline(D::Timeline),
    Pipeline(D::Pipeline),
    Descriptors(D::DescriptorHeap),
    Queries(D::QueryPool),
    List(D::List),
    Blob(Vec<u8>, Vec<u8>),
}

struct Objects<D: Device>(HashMap<u32, Obj<D>>);

macro_rules! getter {
    ($name:ident, $variant:ident, $t:ty) => {
        fn $name(&self, id: u32) -> Result<&$t> {
            match self.0.get(&id) {
                Some(Obj::$variant(x, ..)) => Ok(x),
                _ => bail!(concat!("no ", stringify!($variant), " {}"), id),
            }
        }
    };
}

impl<D: Device> Objects<D> {
    getter!(buffer, Buffer, D::Buffer);
    getter!(texture, Texture, D::Texture);
    getter!(heap, Heap, D::Heap);
    getter!(timeline, Timeline, D::Timeline);
    getter!(pipeline, Pipeline, D::Pipeline);
    getter!(descriptors, Descriptors, D::DescriptorHeap);
    getter!(queries, Queries, D::QueryPool);
    fn blob(&self, id: u32) -> Result<ShaderCode<'_>> {
        match self.0.get(&id) {
            Some(Obj::Blob(d, s)) => Ok(ShaderCode { dxil: d, spirv: s }),
            _ => bail!("no shader {id}"),
        }
    }
    fn view(&self, v: &ViewRec) -> Result<TextureView<'_, D>> {
        Ok(TextureView {
            texture: self.texture(v.texture)?,
            format: v.format,
            plane: v.plane,
            mip: v.mip,
            mips: v.mips,
            layer: v.layer,
            layers: v.layers,
            shape: v.shape,
        })
    }
    fn tls(&self, l: &[(u32, u64)]) -> Result<Vec<(&D::Timeline, u64)>> {
        l.iter().map(|(t, v)| Ok((self.timeline(*t)?, *v))).collect()
    }
}

/// Plays a tape on `dev`. Every op must succeed; checks that differ are
/// reported, not fatal.
pub fn play<D: Device>(dev: &D, tape: &[u8]) -> Result<Report> {
    ensure!(tape.starts_with(MAGIC), "not a larp-rhi tape");
    let mut r = Reader::new(&tape[MAGIC.len()..]);
    let mut o = Objects::<D>(HashMap::new());
    let mut report = Report::default();
    // List ops are recorded into the list by its number: take it out of the
    // map for the call (the other objects stay borrowable).
    while !r.done() {
        let op = Op::get(&mut r).with_context(|| format!("op {}", report.ops))?;
        report.ops += 1;
        let at = report.ops;
        step(dev, &mut o, op, &mut report).with_context(|| format!("op {at}"))?;
    }
    Ok(report)
}

fn with_list<D: Device>(o: &mut Objects<D>, id: u32, f: impl FnOnce(&Objects<D>, &mut D::List) -> Result<()>) -> Result<()> {
    let mut l = match o.0.remove(&id) {
        Some(Obj::List(l)) => l,
        _ => bail!("no list {id}"),
    };
    let r = f(o, &mut l);
    o.0.insert(id, Obj::List(l));
    r
}

fn step<D: Device>(dev: &D, o: &mut Objects<D>, op: Op, report: &mut Report) -> Result<()> {
    match op {
        Op::Frame { n } => {
            report.frames += 1;
            report.frame = n;
        }
        Op::Blob { id, dxil, spirv } => {
            o.0.insert(id, Obj::Blob(dxil, spirv));
        }
        Op::CreateHeap { id, desc, capture } => {
            let h = match capture {
                Some(c) => dev.create_heap_replaying(&desc, c)?,
                None => dev.create_heap(&desc)?,
            };
            o.0.insert(id, Obj::Heap(h));
        }
        Op::CreateBuffer { id, desc, at, capture, address } => {
            let place = match at.0 {
                0 => Placement::Committed,
                1 => Placement::Placed(o.heap(at.1)?, at.2),
                _ => Placement::Reserved,
            };
            let b = match capture {
                Some(c) => dev.create_buffer_replaying(&desc, place, c)?,
                None => dev.create_buffer(&desc, place)?,
            };
            if dev.device_address(&b) != address {
                report.relocated += 1;
                report.moved.push(id);
            }
            o.0.insert(id, Obj::Buffer(b, desc));
        }
        Op::CreateTexture { id, desc, at } => {
            let t = match at.0 {
                0 => dev.create_texture(&desc, Placement::Committed)?,
                1 => dev.create_texture(&desc, Placement::Placed(o.heap(at.1)?, at.2))?,
                _ => dev.create_texture(&desc, Placement::Reserved)?,
            };
            o.0.insert(id, Obj::Texture(t));
        }
        Op::CreateDescriptorHeap { id, kind, slots } => {
            let h = dev.create_descriptor_heap(kind, slots)?;
            o.0.insert(id, Obj::Descriptors(h));
        }
        Op::WriteDescriptor { heap, slot, view } => {
            let v = match &view {
                DescRec::Sampled(v) => View::SampledTexture(o.view(v)?),
                DescRec::Storage(v) => View::StorageTexture(o.view(v)?),
                DescRec::Buffer(b, off, size) => View::StorageBuffer { buffer: o.buffer(*b)?, offset: *off, size: *size },
                DescRec::Sampler(s) => View::Sampler(*s),
                DescRec::Null => View::Null,
            };
            dev.write_descriptor(o.descriptors(heap)?, slot, v);
        }
        Op::CreateCompute { id, code, subgroup } => {
            let p = dev.create_compute_pipeline(&ComputeDesc { code: o.blob(code)?, subgroup, label: "tape" })?;
            o.0.insert(id, Obj::Pipeline(p));
        }
        Op::CreateGraphics { id, vs, ps, topology, cull, front_ccw, depth_clip, targets, depth } => {
            let ps = ps.map(|p| o.blob(p)).transpose()?;
            let p = dev.create_graphics_pipeline(&GraphicsDesc {
                vs: o.blob(vs)?,
                ps,
                topology,
                cull,
                front_ccw,
                depth_clip,
                targets: &targets,
                depth,
                label: "tape",
            })?;
            o.0.insert(id, Obj::Pipeline(p));
        }
        Op::CreateTimeline { id, initial } => {
            let t = dev.create_timeline(initial)?;
            o.0.insert(id, Obj::Timeline(t));
        }
        Op::HostWait { timeline, value } => {
            ensure!(dev.wait_timeline(o.timeline(timeline)?, value, 60_000)?, "timeline {timeline} not at {value} in 60 s");
        }
        Op::HostSignal { timeline, value } => dev.signal_timeline(o.timeline(timeline)?, value)?,
        Op::CreateQueryPool { id, kind, count } => {
            let p = dev.create_query_pool(kind, count)?;
            o.0.insert(id, Obj::Queries(p));
        }
        Op::ResetQueriesHost { pool, first, count } => dev.reset_queries_host(o.queries(pool)?, first, count),
        Op::CreateList { id, queue } => {
            let l = dev.create_list(queue)?;
            o.0.insert(id, Obj::List(l));
        }
        Op::Submit { queue, lists, waits, signals } => {
            let mut taken = Vec::new();
            for id in &lists {
                match o.0.remove(id) {
                    Some(Obj::List(l)) => taken.push((*id, l)),
                    _ => bail!("no list {id}"),
                }
            }
            let refs: Vec<&D::List> = taken.iter().map(|(_, l)| l).collect();
            let r = dev.submit(queue, &refs, &o.tls(&waits)?, &o.tls(&signals)?);
            for (id, l) in taken {
                o.0.insert(id, Obj::List(l));
            }
            r?;
            report.submits += 1;
        }
        Op::BindSparse { queue, buffer, binds, waits, signals } => {
            let b: Vec<SparseBind<'_, D::Heap>> = binds
                .iter()
                .map(|(off, size, m)| {
                    Ok(SparseBind {
                        offset: *off,
                        size: *size,
                        memory: match m {
                            Some((h, ho)) => Some((o.heap(*h)?, *ho)),
                            None => None,
                        },
                    })
                })
                .collect::<Result<_>>()?;
            dev.bind_sparse(queue, o.buffer(buffer)?, &b, &o.tls(&waits)?, &o.tls(&signals)?)?;
        }
        Op::Fill { buffer, bytes } => {
            let p = dev.mapped(o.buffer(buffer)?).ok_or_else(|| anyhow!("buffer {buffer} is not mapped"))?;
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
        }
        Op::Check { buffer, hash } => {
            let (b, desc) = match o.0.get(&buffer) {
                Some(Obj::Buffer(b, d)) => (b, *d),
                _ => bail!("no buffer {buffer}"),
            };
            let p = dev.mapped(b).ok_or_else(|| anyhow!("buffer {buffer} is not mapped"))?;
            let got = blake3::hash(unsafe { std::slice::from_raw_parts(p, desc.size as usize) });
            report.checks += 1;
            if got.as_bytes() != &hash {
                report.mismatches.push(format!("frame {} buffer {buffer} ({} bytes, {:?})", report.frame, desc.size, desc.mem));
            }
        }
        Op::HeapResidency { heap, residency } => dev.set_heap_residency(o.heap(heap)?, residency),
        Op::BufferResidency { buffer, residency } => dev.set_buffer_residency(o.buffer(buffer)?, residency),
        Op::WaitIdle {} => dev.wait_idle()?,
        Op::AddressTaken { buffer } => {
            // The address was asked for while recording and this device made the
            // buffer elsewhere (no bufferDeviceAddressCaptureReplay): if the
            // program kept it in its data, the replay reads wrong there.
            if report.moved.contains(&buffer) {
                report.moved_taken += 1;
            }
        }
        Op::Destroy { id } => {
            o.0.remove(&id);
        }
        Op::Begin { list } => with_list(o, list, |_, l| l.begin())?,
        Op::End { list } => with_list(o, list, |_, l| l.end())?,
        Op::Barriers { list, globals, buffers, textures } => with_list(o, list, |o, l| {
            let bb: Vec<BufferBarrier<'_, D>> = buffers
                .iter()
                .map(|(s, a, b)| {
                    Ok(BufferBarrier { sync_before: s.0, sync_after: s.1, access_before: a.0, access_after: a.1, buffer: o.buffer(*b)? })
                })
                .collect::<Result<_>>()?;
            let tb: Vec<TextureBarrier<'_, D>> = textures
                .iter()
                .map(|t| {
                    Ok(TextureBarrier {
                        sync_before: t.sync.0,
                        sync_after: t.sync.1,
                        access_before: t.access.0,
                        access_after: t.access.1,
                        layout_before: t.layout.0,
                        layout_after: t.layout.1,
                        texture: o.texture(t.texture)?,
                        range: t.range,
                        discard: t.discard,
                    })
                })
                .collect::<Result<_>>()?;
            l.barriers(&globals, &bb, &tb);
            Ok(())
        })?,
        Op::CopyBuffer { list, src, src_offset, dst, dst_offset, size } => with_list(o, list, |o, l| {
            l.copy_buffer(o.buffer(src)?, src_offset, o.buffer(dst)?, dst_offset, size);
            Ok(())
        })?,
        Op::CopyBufferToTexture { list, src, layout, dst, region } => with_list(o, list, |o, l| {
            l.copy_buffer_to_texture(o.buffer(src)?, layout, o.texture(dst)?, region);
            Ok(())
        })?,
        Op::CopyTextureToBuffer { list, src, region, dst, layout } => with_list(o, list, |o, l| {
            l.copy_texture_to_buffer(o.texture(src)?, region, o.buffer(dst)?, layout);
            Ok(())
        })?,
        Op::CopyTexture { list, src, region, dst, dst_region } => with_list(o, list, |o, l| {
            l.copy_texture(o.texture(src)?, region, o.texture(dst)?, dst_region);
            Ok(())
        })?,
        Op::SetHeaps { list, resources, samplers } => with_list(o, list, |o, l| {
            l.set_descriptor_heaps(o.descriptors(resources)?, o.descriptors(samplers)?);
            Ok(())
        })?,
        Op::SetPipeline { list, pipeline } => with_list(o, list, |o, l| {
            l.set_pipeline(o.pipeline(pipeline)?);
            Ok(())
        })?,
        Op::Push { list, offset, data } => with_list(o, list, |_, l| {
            l.push(offset, &data);
            Ok(())
        })?,
        Op::Dispatch { list, x, y, z } => with_list(o, list, |_, l| {
            l.dispatch(x, y, z);
            Ok(())
        })?,
        Op::DispatchIndirect { list, args, offset } => with_list(o, list, |o, l| {
            l.dispatch_indirect(o.buffer(args)?, offset);
            Ok(())
        })?,
        Op::BeginRender { list, colors, depth, size, rate_image } => with_list(o, list, |o, l| {
            let c: Vec<RenderTarget<'_, D>> =
                colors.iter().map(|(v, load, store)| Ok(RenderTarget { view: o.view(v)?, load: *load, store: *store })).collect::<Result<_>>()?;
            let d = match &depth {
                Some((v, load, (store, ro))) => Some(DepthTarget { view: o.view(v)?, load: *load, store: *store, read_only: *ro }),
                None => None,
            };
            let rate = match rate_image {
                Some(t) => Some(o.texture(t)?),
                None => None,
            };
            l.begin_render(&RenderDesc { colors: &c, depth: d, width: size.0, height: size.1, shading_rate_image: rate });
            Ok(())
        })?,
        Op::EndRender { list } => with_list(o, list, |_, l| {
            l.end_render();
            Ok(())
        })?,
        Op::SetViewport { list, viewport } => with_list(o, list, |_, l| {
            l.set_viewport(viewport);
            Ok(())
        })?,
        Op::SetScissor { list, rect } => with_list(o, list, |_, l| {
            l.set_scissor(rect);
            Ok(())
        })?,
        Op::SetIndexBuffer { list, buffer, offset, format } => with_list(o, list, |o, l| {
            l.set_index_buffer(o.buffer(buffer)?, offset, format);
            Ok(())
        })?,
        Op::Draw { list, a } => with_list(o, list, |_, l| {
            l.draw(a[0], a[1], a[2], a[3]);
            Ok(())
        })?,
        Op::DrawIndexed { list, indices, instances, first_index, base_vertex, first_instance } => with_list(o, list, |_, l| {
            l.draw_indexed(indices, instances, first_index, base_vertex, first_instance);
            Ok(())
        })?,
        Op::DrawIndirect { list, indexed, args, offset, count } => with_list(o, list, |o, l| {
            if indexed {
                l.draw_indexed_indirect(o.buffer(args)?, offset, count)
            } else {
                l.draw_indirect(o.buffer(args)?, offset, count)
            }
            Ok(())
        })?,
        Op::DrawIndirectCount { list, kind, args, offset, max, stride, count } => with_list(o, list, |o, l| {
            let c = match count {
                Some((b, off)) => Some(IndirectCount { buffer: o.buffer(b)?, offset: off }),
                None => None,
            };
            let a = o.buffer(args)?;
            match kind {
                0 => l.draw_indirect_count(a, offset, max, stride, c),
                1 => l.draw_indexed_indirect_count(a, offset, max, stride, c),
                _ => l.draw_mesh_indirect_count(a, offset, max, stride, c),
            }
            Ok(())
        })?,
        Op::DrawMesh { list, x, y, z } => with_list(o, list, |_, l| {
            l.draw_mesh(x, y, z);
            Ok(())
        })?,
        Op::SetVertexBuffers { list, first, views } => with_list(o, list, |o, l| {
            let v: Vec<VertexBuffer<'_, D>> = views
                .iter()
                .map(|(b, off, size, stride)| Ok(VertexBuffer { buffer: o.buffer(*b)?, offset: *off, size: *size, stride: *stride }))
                .collect::<Result<_>>()?;
            l.set_vertex_buffers(first, &v);
            Ok(())
        })?,
        Op::SetPrimitive { list, primitive } => with_list(o, list, |_, l| {
            l.set_primitive(primitive);
            Ok(())
        })?,
        Op::SetStencilRef { list, reference } => with_list(o, list, |_, l| {
            l.set_stencil_ref(reference);
            Ok(())
        })?,
        Op::SetBlendFactor { list, factor } => with_list(o, list, |_, l| {
            l.set_blend_factor(factor);
            Ok(())
        })?,
        Op::SetDepthBounds { list, min, max } => with_list(o, list, |_, l| {
            l.set_depth_bounds(min, max);
            Ok(())
        })?,
        Op::ResetQueries { list, pool, first, count } => with_list(o, list, |o, l| {
            l.reset_queries(o.queries(pool)?, first, count);
            Ok(())
        })?,
        Op::SetShadingRate { list, rate, combiners } => with_list(o, list, |_, l| {
            l.set_shading_rate(rate, [combiners.0, combiners.1]);
            Ok(())
        })?,
        Op::Timestamp { list, pool, index } => with_list(o, list, |o, l| {
            l.timestamp(o.queries(pool)?, index);
            Ok(())
        })?,
        Op::ResolveQueries { list, pool, first, count, dst, offset } => with_list(o, list, |o, l| {
            l.resolve_queries(o.queries(pool)?, first, count, o.buffer(dst)?, offset);
            Ok(())
        })?,
        Op::BeginMarker { list, text } => with_list(o, list, |_, l| {
            l.begin_marker(&text);
            Ok(())
        })?,
        Op::EndMarker { list } => with_list(o, list, |_, l| {
            l.end_marker();
            Ok(())
        })?,
        Op::ClearTexture { list, view, layout, value, rects } => with_list(o, list, |o, l| {
            l.clear_texture(o.view(&view)?, layout, value, &rects);
            Ok(())
        })?,
        Op::CreateTitleCompute { id, code, subgroup, static_samplers } => {
            let p = dev.create_title_compute_pipeline(&ComputeDesc { code: o.blob(code)?, subgroup, label: "tape" }, &static_samplers)?;
            o.0.insert(id, Obj::Pipeline(p));
        }
        Op::SetTitleHeap { list, heap } => with_list(o, list, |o, l| {
            l.set_title_heap(o.descriptors(heap)?);
            Ok(())
        })?,
        Op::ResolveTexture { list, src, dst, mode, rect } => with_list(o, list, |o, l| {
            l.resolve_texture(o.view(&src)?, o.view(&dst)?, mode, rect);
            Ok(())
        })?,
    }
    Ok(())
}
