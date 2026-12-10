//! The host GPU boundary.
//!
//! `larp-gpu` translates the console's D3D12.X onto a host GPU API. Today that
//! is host D3D12 only, called directly. This crate is the boundary a second
//! host API needs: one [`Device`] / [`CommandList`] pair of traits, shaped
//! after what the layer records (enhanced-barrier-style barriers, placed
//! resources for aliasing, reserved resources for sparse binding, timeline
//! fences, timestamp queries, one bindless descriptor model), with two
//! implementations:
//!
//! - [`d3d12`] (Windows only): the same `windows` COM calls the layer makes;
//! - [`vk`]: Vulkan 1.3 through `ash`, on any platform (lavapipe on the boats,
//!   the RTX 5070 Ti on windy).
//!
//! [`tape`] is the host-op tape: a frame's host commands as data, recorded
//! once and replayed on either backend. [`conformance`] holds the checks both
//! backends must pass byte for byte.
//!
//! Nothing in `larp-gpu` depends on this crate yet: the shipping D3D12 path is
//! untouched (`docs/backend-rhi.md`).

pub mod accel;
pub mod accel_check;
pub mod bench;
pub mod conformance;
pub mod legacy;
#[cfg(windows)]
pub mod d3d12;
pub mod tape;
pub mod vk;

pub use anyhow::Result;

/// Bytes of push data (root constants on D3D12) every pipeline sees: the
/// most a D3D12 root signature holds beside the two descriptor tables
/// (64 DWORDs, one each for the tables).
pub const PUSH_BYTES: u32 = 248;

/// The queues a device has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueueKind {
    Graphics = 0,
    Compute = 1,
    Copy = 2,
}

impl QueueKind {
    pub const ALL: [QueueKind; 3] = [QueueKind::Graphics, QueueKind::Compute, QueueKind::Copy];
}

/// Where memory lives, as D3D12's heap types name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemKind {
    /// Card memory the CPU never maps.
    Device,
    /// CPU-written, GPU-read (write-combined system memory).
    Upload,
    /// GPU-written, CPU-read (cached system memory).
    Readback,
    /// System memory the CPU maps write-back and shaders read and write
    /// (D3D12 CUSTOM / WRITE_BACK / L0: the layer's host copies of title
    /// memory). Mapped for its life; storage usage legal.
    Shared,
    /// Card memory the CPU maps write-combined (D3D12 GPU_UPLOAD, a large
    /// BAR on Vulkan). Only where [`Caps::gpu_upload`].
    GpuUpload,
}

impl MemKind {
    /// The CPU maps buffers of this kind (coherent, for their life).
    pub const fn mapped(self) -> bool {
        !matches!(self, MemKind::Device)
    }
}

/// What a heap may hold (D3D12's heap tier 1 split).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HeapUse {
    Buffers,
    Textures,
    RenderTargets,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HeapDesc {
    pub size: u64,
    pub mem: MemKind,
    pub usage: HeapUse,
}

/// Where a resource gets its memory.
pub enum Placement<'a, H> {
    /// Memory of its own.
    Committed,
    /// At `offset` in a heap; resources placed over the same bytes alias.
    Placed(&'a H, u64),
    /// No memory until [`Device::bind_sparse`] (buffers) or [`Device::bind_sparse_texture`] (textures) binds some.
    Reserved,
}

macro_rules! flags {
    ($(#[$m:meta])* $name:ident: $($flag:ident = $bit:expr),* $(,)?) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub struct $name(pub u32);
        #[allow(non_upper_case_globals)]
        impl $name {
            pub const NONE: Self = Self(0);
            $(pub const $flag: Self = Self($bit);)*
            pub const fn contains(self, other: Self) -> bool { self.0 & other.0 == other.0 && other.0 != 0 }
            pub const fn intersects(self, other: Self) -> bool { self.0 & other.0 != 0 }
            pub const fn union(self, other: Self) -> Self { Self(self.0 | other.0) }
            pub const fn is_empty(self) -> bool { self.0 == 0 }
        }
        impl std::ops::BitOr for $name {
            type Output = Self;
            fn bitor(self, o: Self) -> Self { Self(self.0 | o.0) }
        }
        impl std::ops::BitOrAssign for $name {
            fn bitor_assign(&mut self, o: Self) { self.0 |= o.0 }
        }
    };
}

flags!(
    /// How a buffer is used.
    BufferUsage:
    COPY_SRC = 1,
    COPY_DST = 2,
    STORAGE = 4,
    INDEX = 8,
    VERTEX = 16,
    INDIRECT = 32,
    UNIFORM = 64,
    ACCEL_STORAGE = 128,
    ACCEL_INPUT = 256,
);

flags!(
    /// How a texture is used.
    TextureUsage:
    SAMPLED = 1,
    STORAGE = 2,
    RENDER_TARGET = 4,
    DEPTH_STENCIL = 8,
    COPY_SRC = 16,
    COPY_DST = 32,
    SHADING_RATE = 64,
);

flags!(
    /// Pipeline stages a barrier orders (D3D12_BARRIER_SYNC / VkPipelineStageFlags2).
    Stage:
    ALL = 1,
    DRAW = 2,
    INDEX_INPUT = 4,
    VERTEX_SHADING = 8,
    PIXEL_SHADING = 16,
    DEPTH_STENCIL = 32,
    RENDER_TARGET = 64,
    COMPUTE_SHADING = 128,
    COPY = 256,
    EXECUTE_INDIRECT = 512,
    ALL_SHADING = 1024,
    SHADING_RATE = 2048,
);

flags!(
    /// Memory accesses a barrier makes visible (D3D12_BARRIER_ACCESS / VkAccessFlags2).
    /// `NONE` is "no access" (D3D12_BARRIER_ACCESS_NO_ACCESS).
    Access:
    COMMON = 1,
    VERTEX_BUFFER = 2,
    CONSTANT_BUFFER = 4,
    INDEX_BUFFER = 8,
    RENDER_TARGET = 16,
    UNORDERED_ACCESS = 32,
    DEPTH_WRITE = 64,
    DEPTH_READ = 128,
    SHADER_RESOURCE = 256,
    INDIRECT_ARGUMENT = 512,
    COPY_DEST = 1024,
    COPY_SOURCE = 2048,
    SHADING_RATE_SOURCE = 4096,
);

/// Texture layouts (D3D12_BARRIER_LAYOUT / VkImageLayout).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layout {
    /// Contents may be dropped (only as a barrier's `before`).
    Undefined,
    /// Any access (D3D12 COMMON, Vulkan GENERAL).
    Common,
    RenderTarget,
    UnorderedAccess,
    DepthWrite,
    DepthRead,
    ShaderResource,
    CopySource,
    CopyDest,
    Present,
    /// The shading-rate image of a render pass (D3D12 SHADING_RATE_SOURCE,
    /// VK FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL).
    ShadingRate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalBarrier {
    pub sync_before: Stage,
    pub sync_after: Stage,
    pub access_before: Access,
    pub access_after: Access,
}

pub struct BufferBarrier<'a, D: Device> {
    pub sync_before: Stage,
    pub sync_after: Stage,
    pub access_before: Access,
    pub access_after: Access,
    pub buffer: &'a D::Buffer,
}

/// Mips `mip..mip + mips`, layers `layer..layer + layers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SubRange {
    pub mip: u32,
    pub mips: u32,
    pub layer: u32,
    pub layers: u32,
}

impl SubRange {
    pub const ALL: SubRange = SubRange { mip: 0, mips: u32::MAX, layer: 0, layers: u32::MAX };
    pub const fn one(mip: u32, layer: u32) -> Self {
        SubRange { mip, mips: 1, layer, layers: 1 }
    }
}

pub struct TextureBarrier<'a, D: Device> {
    pub sync_before: Stage,
    pub sync_after: Stage,
    pub access_before: Access,
    pub access_after: Access,
    pub layout_before: Layout,
    pub layout_after: Layout,
    pub texture: &'a D::Texture,
    pub range: SubRange,
    /// The texture's contents before the barrier may be dropped.
    pub discard: bool,
}

/// Texel formats the layer's own host resources use (a subset, grown as
/// subsystems move onto the boundary).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    Rgba8Unorm,
    Bgra8Unorm,
    Rgba8Srgb,
    Rgb10A2Unorm,
    Rg11B10Float,
    Rgba16Float,
    Rgba32Float,
    R32Float,
    R32Uint,
    R16Float,
    Rg16Float,
    R8Unorm,
    /// The shading-rate image's format.
    R8Uint,
    D32Float,
    D24UnormS8Uint,
    D32FloatS8Uint,
    /// Any DXGI format by number: the title's textures (larp-gpu creates
    /// them in the title's formats). [`larp_vkfmt::table`] has the Vulkan
    /// format with the same bits, block size and planes for each.
    Dxgi(u32),
}

impl Format {
    /// Bytes per texel (per block for block-compressed formats; 0 for a DXGI
    /// format Vulkan has no layout for).
    pub const fn bytes(self) -> u32 {
        match self {
            Format::Dxgi(d) => match larp_vkfmt::table::info(d) {
                Some(i) => i.bytes,
                None => 0,
            },
            Format::R8Unorm | Format::R8Uint => 1,
            Format::R16Float => 2,
            Format::Rgba8Unorm
            | Format::Bgra8Unorm
            | Format::Rgba8Srgb
            | Format::Rgb10A2Unorm
            | Format::Rg11B10Float
            | Format::R32Float
            | Format::R32Uint
            | Format::Rg16Float
            | Format::D32Float
            | Format::D24UnormS8Uint => 4,
            Format::Rgba16Float | Format::D32FloatS8Uint => 8,
            Format::Rgba32Float => 16,
        }
    }
    /// Texels per block side (4 for block compression).
    pub const fn block(self) -> u32 {
        match self {
            Format::Dxgi(d) => match larp_vkfmt::table::info(d) {
                Some(i) => i.block,
                None => 1,
            },
            _ => 1,
        }
    }
    pub const fn is_depth(self) -> bool {
        match self {
            Format::Dxgi(d) => match larp_vkfmt::table::info(d) {
                Some(i) => i.is_depth(),
                None => false,
            },
            f => matches!(f, Format::D32Float | Format::D24UnormS8Uint | Format::D32FloatS8Uint),
        }
    }
    pub const fn has_stencil(self) -> bool {
        match self {
            Format::Dxgi(d) => match larp_vkfmt::table::info(d) {
                Some(i) => i.aspects().contains(ash::vk::ImageAspectFlags::STENCIL),
                None => false,
            },
            f => matches!(f, Format::D24UnormS8Uint | Format::D32FloatS8Uint),
        }
    }
    /// The DXGI format number (the D3D12 backend's format, and the key into
    /// [`larp_vkfmt::table`]).
    pub const fn dxgi(self) -> u32 {
        match self {
            Format::Rgba8Unorm => 28,
            Format::Bgra8Unorm => 87,
            Format::Rgba8Srgb => 29,
            Format::Rgb10A2Unorm => 24,
            Format::Rg11B10Float => 26,
            Format::Rgba16Float => 10,
            Format::Rgba32Float => 2,
            Format::R32Float => 41,
            Format::R32Uint => 42,
            Format::R16Float => 54,
            Format::Rg16Float => 34,
            Format::R8Unorm => 61,
            Format::R8Uint => 62,
            Format::D32Float => 40,
            Format::D24UnormS8Uint => 45,
            Format::D32FloatS8Uint => 20,
            Format::Dxgi(d) => d,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferDesc {
    pub size: u64,
    pub usage: BufferUsage,
    pub mem: MemKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureDim {
    D2,
    D3,
    D1,
}

/// Formats a texture's views may have besides its own (D3D12's castable
/// formats, `CreateCommittedResource3`; Vulkan's MUTABLE_FORMAT with a
/// format list). A typeless DXGI format implies its whole family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Casts {
    len: u8,
    formats: [Format; Casts::MAX],
}

impl Casts {
    pub const MAX: usize = 6;
    pub const NONE: Casts = Casts { len: 0, formats: [Format::R8Unorm; Casts::MAX] };
    /// The first [`Casts::MAX`] of `formats`.
    pub fn of(formats: &[Format]) -> Self {
        let mut c = Casts::NONE;
        for &f in formats.iter().take(Casts::MAX) {
            c.formats[c.len as usize] = f;
            c.len += 1;
        }
        c
    }
    pub fn as_slice(&self) -> &[Format] {
        &self.formats[..self.len as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureDesc {
    pub dim: TextureDim,
    pub format: Format,
    pub width: u32,
    pub height: u32,
    /// Depth for 3D textures, array layers for 2D.
    pub depth_or_layers: u32,
    pub mips: u32,
    pub usage: TextureUsage,
    /// Samples per texel (1: not multisampled).
    pub samples: u32,
    /// A 2D texture of 6n layers viewed as cubes.
    pub cube: bool,
    pub casts: Casts,
}

impl TextureDesc {
    pub fn d2(format: Format, width: u32, height: u32, usage: TextureUsage) -> Self {
        TextureDesc {
            dim: TextureDim::D2,
            format,
            width,
            height,
            depth_or_layers: 1,
            mips: 1,
            usage,
            samples: 1,
            cube: false,
            casts: Casts::NONE,
        }
    }
}

/// Which plane of a depth-stencil texture a view shows. `Color` is the
/// texture's only plane, or for a depth texture the depth plane (shader
/// views) or both (depth targets).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Plane {
    Color,
    Depth,
    /// Read as D3D12's X24_TYPELESS_G8_UINT / X32_TYPELESS_G8X24_UINT do:
    /// (0, stencil, 0, 1).
    Stencil,
}

/// The shape a view has (D3D12's view dimension).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViewShape {
    /// The texture's own: 1D/2D (or arrays, by the layer count), 3D.
    Auto,
    D1,
    D1Array,
    D2,
    D2Array,
    D3,
    Cube,
    CubeArray,
}

/// A view of a texture: sampled, storage, render or depth target, clear or
/// resolve operand.
pub struct TextureView<'a, D: Device + ?Sized> {
    pub texture: &'a D::Texture,
    /// The view's format; `None` for the texture's own. Another format must
    /// be in the texture's [`Casts`] (or its typeless family).
    pub format: Option<Format>,
    pub plane: Plane,
    pub mip: u32,
    /// Mips from `mip`; `u32::MAX` for the rest of the chain.
    pub mips: u32,
    /// First layer (cubes: first face; volumes as targets: first W slice).
    pub layer: u32,
    /// Layers from `layer` (cube shapes: cubes); `u32::MAX` for the rest.
    pub layers: u32,
    pub shape: ViewShape,
}

impl<D: Device + ?Sized> Clone for TextureView<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<D: Device + ?Sized> Copy for TextureView<'_, D> {}

impl<'a, D: Device + ?Sized> TextureView<'a, D> {
    /// Every mip and layer, in the texture's own format and shape.
    pub fn all(texture: &'a D::Texture) -> Self {
        TextureView { texture, format: None, plane: Plane::Color, mip: 0, mips: u32::MAX, layer: 0, layers: u32::MAX, shape: ViewShape::Auto }
    }
    /// Mips `mip..mip + mips`, every layer.
    pub fn mips(texture: &'a D::Texture, mip: u32, mips: u32) -> Self {
        TextureView { mip, mips, ..Self::all(texture) }
    }
    /// One mip and layer (a render or depth target).
    pub fn target(texture: &'a D::Texture, mip: u32, layer: u32) -> Self {
        TextureView { mip, mips: 1, layer, layers: 1, ..Self::all(texture) }
    }
}

/// Which descriptor heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DescriptorHeapKind {
    /// Images and buffer views, one slot each.
    Resource,
    Sampler,
    /// The title's view heap mirrored for translated programs (V1-abi v3 §3c,
    /// Vulkan only): one set, sampled images (binding 0, every image type
    /// aliased), storage images (1) and samplers (2), all indexed by title
    /// slot; UAV textures get both descriptors. Static samplers are per pipeline
    /// ([`Device::create_title_compute_pipeline`]).
    Title,
}

/// What a descriptor slot shows. The bindless shader interface is fixed
/// (`docs/backend-rhi.md` "Descriptors"):
///
/// | view | HLSL | D3D12 | Vulkan |
/// |---|---|---|---|
/// | sampled texture | `Texture2D t[] : register(t0, space0)` | SRV range 0 | set 0 binding 0 |
/// | storage texture | `RWTexture2D u[] : register(u0, space1)` | UAV range 1 | set 0 binding 1 |
/// | storage buffer | `RWByteAddressBuffer b[] : register(u0, space2)` | UAV range 2 | set 0 binding 2 |
/// | sampler | `SamplerState s[] : register(s0, space0)` | sampler table | set 1 binding 0 |
///
/// All three resource ranges start at heap slot 0, so one slot number means
/// the same place on both APIs.
pub enum View<'a, D: Device + ?Sized> {
    SampledTexture(TextureView<'a, D>),
    /// One mip (`mips` is ignored).
    StorageTexture(TextureView<'a, D>),
    /// Raw bytes `offset..offset + size` (multiples of 4).
    StorageBuffer { buffer: &'a D::Buffer, offset: u64, size: u64 },
    Sampler(SamplerDesc),
    Null,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Filter {
    Point,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AddressMode {
    Wrap,
    Clamp,
    Mirror,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerDesc {
    pub filter: Filter,
    pub address: AddressMode,
}

/// A shader for every backend: each uses its own form.
#[derive(Clone, Copy, Debug)]
pub struct ShaderCode<'a> {
    pub dxil: &'a [u8],
    pub spirv: &'a [u8],
}

pub struct ComputeDesc<'a> {
    pub code: ShaderCode<'a>,
    /// Vulkan's `requiredSubgroupSize`, when the program needs one.
    pub subgroup: Option<u32>,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Topology {
    TriangleList,
    TriangleStrip,
    LineList,
    PointList,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cull {
    None,
    Front,
    Back,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Compare {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendFactor {
    Zero,
    One,
    SrcAlpha,
    InvSrcAlpha,
    DstAlpha,
    InvDstAlpha,
    SrcColor,
    InvSrcColor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendOp {
    Add,
    Subtract,
    RevSubtract,
    Min,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Blend {
    pub src: BlendFactor,
    pub dst: BlendFactor,
    pub op: BlendOp,
    pub src_alpha: BlendFactor,
    pub dst_alpha: BlendFactor,
    pub op_alpha: BlendOp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorTarget {
    pub format: Format,
    pub blend: Option<Blend>,
    /// RGBA bits.
    pub write_mask: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthState {
    pub format: Format,
    pub test: bool,
    pub write: bool,
    pub compare: Compare,
}

pub struct GraphicsDesc<'a> {
    pub vs: ShaderCode<'a>,
    pub ps: Option<ShaderCode<'a>>,
    pub topology: Topology,
    pub cull: Cull,
    pub front_ccw: bool,
    pub depth_clip: bool,
    pub targets: &'a [ColorTarget],
    pub depth: Option<DepthState>,
    pub label: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueryKind {
    Timestamp,
    Occlusion,
}

/// A buffer's bytes as rows of a texture region (row pitch a multiple of
/// 256, offset of 512, as D3D12 requires).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferLayout {
    pub offset: u64,
    pub row_pitch: u32,
    /// Rows per image (3D slices or layers).
    pub rows: u32,
}

/// A box of one subresource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TexRegion {
    /// 0, or 1 for the stencil plane of a depth-stencil texture (D3D12's
    /// plane slice; Vulkan's stencil aspect).
    pub plane: u8,
    pub mip: u32,
    pub layer: u32,
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

impl TexRegion {
    pub fn whole(desc: &TextureDesc, mip: u32, layer: u32) -> Self {
        let d = if desc.dim == TextureDim::D3 { (desc.depth_or_layers >> mip).max(1) } else { 1 };
        TexRegion {
            plane: 0,
            mip,
            layer,
            x: 0,
            y: 0,
            z: 0,
            width: (desc.width >> mip).max(1),
            height: (desc.height >> mip).max(1),
            depth: d,
        }
    }
}

/// The smallest row pitch D3D12 accepts for `width` texels of `format`.
pub const fn aligned_row_pitch(format: Format, width: u32) -> u32 {
    let raw = format.bytes() * width.div_ceil(format.block());
    raw.div_ceil(256) * 256
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoadOp {
    Load,
    Clear([f32; 4]),
    Discard,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DepthLoad {
    Load,
    Clear(f32, u8),
    Discard,
}

pub struct RenderTarget<'a, D: Device> {
    /// One mip; `layers` layers (or W slices of a volume).
    pub view: TextureView<'a, D>,
    pub load: LoadOp,
    pub store: bool,
}

pub struct DepthTarget<'a, D: Device> {
    pub view: TextureView<'a, D>,
    pub load: DepthLoad,
    pub store: bool,
    pub read_only: bool,
}

pub struct RenderDesc<'a, D: Device> {
    pub colors: &'a [RenderTarget<'a, D>],
    pub depth: Option<DepthTarget<'a, D>>,
    pub width: u32,
    pub height: u32,
    /// An R8_UINT image of `Caps::vrs.tile`-pixel tiles, each a
    /// [`ShadingRate`] (D3D12 RSSetShadingRateImage). Layout [`Layout::ShadingRate`].
    pub shading_rate_image: Option<&'a D::Texture>,
}

/// A coarse shading rate: D3D12_SHADING_RATE's bits, which are also
/// VkFragmentShadingRate's attachment texel encoding: `(log2 w << 2) | log2 h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShadingRate(pub u8);

impl ShadingRate {
    pub const R1X1: Self = Self(0x0);
    pub const R1X2: Self = Self(0x1);
    pub const R2X1: Self = Self(0x4);
    pub const R2X2: Self = Self(0x5);
    pub const R2X4: Self = Self(0x6);
    pub const R4X2: Self = Self(0x9);
    pub const R4X4: Self = Self(0xa);
    /// Fragment size in pixels.
    pub const fn size(self) -> (u32, u32) {
        (1 << ((self.0 >> 2) & 3), 1 << (self.0 & 3))
    }
}

/// How two shading rates combine (D3D12_SHADING_RATE_COMBINER /
/// VkFragmentShadingRateCombinerOpKHR). Combiner 0 combines the list's
/// rate with the primitive's (SV_ShadingRate), combiner 1 that with the
/// image's, on both APIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShadingCombiner {
    /// Keep the left side (VK KEEP).
    Passthrough,
    /// Take the right side (VK REPLACE).
    Override,
    Min,
    Max,
    /// D3D12 SUM of log2 sizes = VK MUL of sizes.
    Sum,
}

/// Variable rate shading of a device (D3D12 VRS tier 2 / VK_KHR_fragment_shading_rate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrsCaps {
    /// Pixels per side of a shading-rate image texel (square).
    pub tile: u32,
    /// 2x4, 4x2 and 4x4 (D3D12 AdditionalShadingRatesSupported).
    pub rates_4x: bool,
    /// [`ShadingCombiner::Sum`] may be used.
    pub sum_combiner: bool,
    /// A shading-rate image may be bound.
    pub image: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexFormat {
    U16,
    U32,
}

/// Primitive topologies set per draw (`IASetPrimitiveTopology`), beside the
/// pipeline's [`Topology`] class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Primitive {
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
    LineListAdj,
    LineStripAdj,
    TriangleListAdj,
    TriangleStripAdj,
}

impl Primitive {
    /// From a `D3D_PRIMITIVE_TOPOLOGY` (patch lists are not here).
    pub const fn from_d3d(v: u32) -> Option<Self> {
        Some(match v {
            1 => Primitive::PointList,
            2 => Primitive::LineList,
            3 => Primitive::LineStrip,
            4 => Primitive::TriangleList,
            5 => Primitive::TriangleStrip,
            10 => Primitive::LineListAdj,
            11 => Primitive::LineStripAdj,
            12 => Primitive::TriangleListAdj,
            13 => Primitive::TriangleStripAdj,
            _ => return None,
        })
    }
}

/// One vertex buffer binding: `size` bytes from `offset`, `stride` bytes a
/// record (`D3D12_VERTEX_BUFFER_VIEW`; Vulkan's stride is dynamic).
pub struct VertexBuffer<'a, D: Device> {
    pub buffer: &'a D::Buffer,
    pub offset: u64,
    pub size: u64,
    pub stride: u32,
}

/// An indirect count: the dword at `offset` of `buffer` bounds the records
/// run to `min(max, count)` (D3D12's `pCountBuffer`, Vulkan's `*IndirectCount`).
pub struct IndirectCount<'a, D: Device> {
    pub buffer: &'a D::Buffer,
    pub offset: u64,
}

/// What [`CommandList::clear_texture`] writes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClearValue {
    /// ClearRenderTargetView / ClearUnorderedAccessViewFloat: converted to
    /// the view's format (integer formats: saturated and truncated).
    Float([f32; 4]),
    /// ClearUnorderedAccessViewUint: the low bits of each value, unconverted.
    Uint([u32; 4]),
    /// ClearDepthStencilView: the planes given.
    DepthStencil(Option<f32>, Option<u8>),
}

/// D3D12_RESOLVE_MODE (minus DECOMPRESS, which is nothing on the host).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResolveMode {
    Average,
    Min,
    Max,
}

/// One range of a reserved buffer: bound to heap memory, or unbound.
pub struct SparseBind<'a, H> {
    pub offset: u64,
    pub size: u64,
    pub memory: Option<(&'a H, u64)>,
}

/// How the backend's descriptor heaps are implemented.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DescriptorModel {
    D3d12,
    /// VK_EXT_descriptor_heap.
    VkHeap,
    /// VK_EXT_descriptor_buffer.
    VkBuffer,
}

/// What a device can do, as the layer asks for it.
#[derive(Clone, Debug)]
pub struct Caps {
    pub adapter: String,
    pub driver: String,
    pub descriptors: DescriptorModel,
    /// Bytes of a resource and of a sampler descriptor.
    pub descriptor_sizes: (u32, u32),
    /// Granule of sparse binding (queried, never assumed).
    pub sparse_granule: u64,
    pub sparse_buffers: bool,
    /// Unbound sparse buffer pages read zero and drop writes (Vulkan
    /// residencyNonResidentStrict, D3D12 tiled resources tier 2).
    pub sparse_unbound_zero: bool,
    pub mesh_shaders: bool,
    pub shader_objects: bool,
    pub subgroup_sizes: (u32, u32),
    /// Ticks per second of each queue's timestamps (`QueueKind` order).
    pub timestamp_hz: [u64; 3],
    pub queues: [bool; 3],
    /// [`MemKind::GpuUpload`] exists (D3D12 `GPUUploadHeapSupported`; on
    /// Vulkan a DEVICE_LOCAL | HOST_VISIBLE type on a heap past 256 MiB),
    /// and the bytes of the heap it is on.
    pub gpu_upload: bool,
    pub gpu_upload_bytes: u64,
    /// Reserved (sparse-resident) 2D / 3D textures.
    pub sparse_textures: (bool, bool),
    /// Bits of each queue's timestamps that count (VK timestampValidBits; 64 on D3D12).
    pub timestamp_bits: [u32; 3],
    /// Variable rate shading, when the device has tier 2 (image and combiners).
    pub vrs: Option<VrsCaps>,
    /// Driver limits worth printing (descriptor counts and the like), by name.
    pub limits: Vec<(&'static str, u64)>,
    /// Occlusion queries count samples exactly (D3D12 OCCLUSION; VK occlusionQueryPrecise).
    /// Without it a Vulkan count is only zero or not.
    pub occlusion_precise: bool,
}

/// How a reserved texture is tiled ([`Device::texture_tiles`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileShape {
    /// Texels of one tile (width, height, depth).
    pub tile: [u32; 3],
    /// Bytes of one tile.
    pub tile_bytes: u64,
    /// Mips bound tile by tile; the rest are the packed tail.
    pub standard_mips: u32,
    /// The tail's offset in the texture's opaque range, and its bytes.
    pub tail_offset: u64,
    pub tail_bytes: u64,
    /// The tail is per layer (`tail_offset + layer * tail_stride`).
    pub tail_per_layer: bool,
    pub tail_stride: u64,
}

/// Tiles of one subresource of a reserved texture, bound to heap memory
/// (`memory`: heap and byte offset) or unbound. `at` and `size` in tiles.
pub struct TextureSparseBind<'a, H> {
    pub mip: u32,
    pub layer: u32,
    pub at: [u32; 3],
    pub size: [u32; 3],
    pub memory: Option<(&'a H, u64)>,
}

/// Bytes of a reserved texture's packed mip tail (offset into its opaque
/// range, from [`TileShape::tail_offset`]), bound or unbound.
pub struct TailBind<'a, H> {
    pub offset: u64,
    pub size: u64,
    pub memory: Option<(&'a H, u64)>,
}

/// How much the system wants an allocation kept in the card's memory
/// under pressure (`crate::residency` of larp-gpu: D3D12 residency
/// priorities LOW / NORMAL / midpoint / HIGH).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Residency {
    Low,
    Normal,
    Elevated,
    Critical,
}

/// The card's memory as the system accounts it to this process
/// (DXGI QueryVideoMemoryInfo LOCAL / NON_LOCAL; VK_EXT_memory_budget over
/// device-local and other heaps), bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryBudget {
    pub local_budget: u64,
    pub local_usage: u64,
    pub shared_budget: u64,
    pub shared_usage: u64,
}

/// A host device.
pub trait Device: Sized + Send + Sync + 'static {
    type Buffer: Send + Sync;
    type Texture: Send + Sync;
    type Heap: Send + Sync;
    type Timeline: Send + Sync;
    type Pipeline: Send + Sync;
    type DescriptorHeap: Send + Sync;
    type QueryPool: Send + Sync;
    type List: CommandList<Self>;

    fn backend(&self) -> &'static str;
    fn caps(&self) -> &Caps;

    fn create_heap(&self, desc: &HeapDesc) -> Result<Self::Heap>;
    /// Size and alignment of a buffer/texture placed in a heap.
    fn buffer_footprint(&self, desc: &BufferDesc) -> (u64, u64);
    fn texture_footprint(&self, desc: &TextureDesc) -> (u64, u64);
    fn create_buffer(&self, desc: &BufferDesc, at: Placement<'_, Self::Heap>) -> Result<Self::Buffer>;
    fn create_texture(&self, desc: &TextureDesc, at: Placement<'_, Self::Heap>) -> Result<Self::Texture>;
    /// The buffer's GPU address (D3D12 GPU virtual address, Vulkan BDA).
    fn device_address(&self, buffer: &Self::Buffer) -> u64;
    /// The CPU pointer of an upload or readback buffer, mapped for its life.
    fn mapped(&self, buffer: &Self::Buffer) -> Option<*mut u8>;

    fn create_descriptor_heap(&self, kind: DescriptorHeapKind, slots: u32) -> Result<Self::DescriptorHeap>;
    fn write_descriptor(&self, heap: &Self::DescriptorHeap, slot: u32, view: View<'_, Self>);

    fn create_compute_pipeline(&self, desc: &ComputeDesc<'_>) -> Result<Self::Pipeline>;
    fn create_graphics_pipeline(&self, desc: &GraphicsDesc<'_>) -> Result<Self::Pipeline>;

    fn create_timeline(&self, initial: u64) -> Result<Self::Timeline>;
    fn timeline_value(&self, timeline: &Self::Timeline) -> u64;
    /// True when the value was reached before `timeout_ms`.
    fn wait_timeline(&self, timeline: &Self::Timeline, value: u64, timeout_ms: u32) -> Result<bool>;
    fn signal_timeline(&self, timeline: &Self::Timeline, value: u64) -> Result<()>;

    fn create_query_pool(&self, kind: QueryKind, count: u32) -> Result<Self::QueryPool>;
    /// Makes queries `first..first + count` writable again from the CPU, outside
    /// any list (VK hostQueryReset; D3D12 needs none). Only for queries no list
    /// in flight writes.
    fn reset_queries_host(&self, pool: &Self::QueryPool, first: u32, count: u32);
    /// One reading of `queue`'s timestamp counter and the CPU's performance
    /// counter (QueryPerformanceCounter ticks on Windows, CLOCK_MONOTONIC ns
    /// elsewhere) at one moment (D3D12 GetClockCalibration,
    /// VK_KHR_calibrated_timestamps); None if the device cannot.
    fn calibrate(&self, queue: QueueKind) -> Option<(u64, u64)>;

    fn create_list(&self, queue: QueueKind) -> Result<Self::List>;
    fn submit(
        &self,
        queue: QueueKind,
        lists: &[&Self::List],
        waits: &[(&Self::Timeline, u64)],
        signals: &[(&Self::Timeline, u64)],
    ) -> Result<()>;
    /// Binds (or unbinds) ranges of a reserved buffer, ordered on `queue`.
    fn bind_sparse(
        &self,
        queue: QueueKind,
        buffer: &Self::Buffer,
        binds: &[SparseBind<'_, Self::Heap>],
        waits: &[(&Self::Timeline, u64)],
        signals: &[(&Self::Timeline, u64)],
    ) -> Result<()>;
    /// How a reserved texture of `desc` is tiled; `None` where the device
    /// cannot reserve it.
    fn texture_tiles(&self, desc: &TextureDesc) -> Option<TileShape> {
        let _ = desc;
        None
    }
    /// Binds (or unbinds) tiles and tail bytes of a reserved texture,
    /// ordered on `queue` only by `waits`/`signals` (as [`Device::bind_sparse`]).
    fn bind_sparse_texture(
        &self,
        queue: QueueKind,
        texture: &Self::Texture,
        binds: &[TextureSparseBind<'_, Self::Heap>],
        tail: &[TailBind<'_, Self::Heap>],
        waits: &[(&Self::Timeline, u64)],
        signals: &[(&Self::Timeline, u64)],
    ) -> Result<()> {
        let _ = (queue, texture, binds, tail, waits, signals);
        anyhow::bail!("{}: no reserved textures", self.backend())
    }
    /// The process's memory budget and use, where the device reports it.
    fn memory_budget(&self) -> Option<MemoryBudget> {
        None
    }
    /// Residency priority of a heap (and every resource placed in it).
    fn set_heap_residency(&self, heap: &Self::Heap, residency: Residency) {
        let _ = (heap, residency);
    }
    /// Residency priority of a committed buffer (no effect on placed ones,
    /// as on D3D12: set the heap's).
    fn set_buffer_residency(&self, buffer: &Self::Buffer, residency: Residency) {
        let _ = (buffer, residency);
    }
    fn wait_idle(&self) -> Result<()>;

    /// Opaque capture addresses of a buffer and of its own memory (0 when it has
    /// none), so a replay makes it at the same device address
    /// (bufferDeviceAddressCaptureReplay). None when the device was not made
    /// for capture.
    fn address_capture(&self, buffer: &Self::Buffer) -> Option<[u64; 2]> {
        let _ = buffer;
        None
    }
    /// [`Device::create_buffer`] at the device address `capture` stood for.
    fn create_buffer_replaying(&self, desc: &BufferDesc, at: Placement<'_, Self::Heap>, capture: [u64; 2]) -> Result<Self::Buffer> {
        let _ = capture;
        self.create_buffer(desc, at)
    }
    fn heap_capture(&self, heap: &Self::Heap) -> Option<u64> {
        let _ = heap;
        None
    }
    fn create_heap_replaying(&self, desc: &HeapDesc, capture: u64) -> Result<Self::Heap> {
        let _ = capture;
        self.create_heap(desc)
    }

    /// A compute pipeline over the title layout ([`DescriptorHeapKind::Title`],
    /// V1-abi v3): set 0 the title heap, set 1 the program's static samplers
    /// (embedded, binding 0, in order), push data [`PUSH_BYTES`]. Vulkan only.
    fn create_title_compute_pipeline(&self, desc: &ComputeDesc<'_>, static_samplers: &[SamplerDesc]) -> Result<Self::Pipeline> {
        let _ = (desc, static_samplers);
        anyhow::bail!("{}: no title layout", self.backend())
    }
}

/// Recording into one command list.
pub trait CommandList<D: Device>: Send {
    /// Resets the list and opens it for recording.
    fn begin(&mut self) -> Result<()>;
    fn end(&mut self) -> Result<()>;

    fn barriers(&mut self, globals: &[GlobalBarrier], buffers: &[BufferBarrier<'_, D>], textures: &[TextureBarrier<'_, D>]);

    fn copy_buffer(&mut self, src: &D::Buffer, src_offset: u64, dst: &D::Buffer, dst_offset: u64, size: u64);
    fn copy_buffer_to_texture(&mut self, src: &D::Buffer, layout: BufferLayout, dst: &D::Texture, region: TexRegion);
    fn copy_texture_to_buffer(&mut self, src: &D::Texture, region: TexRegion, dst: &D::Buffer, layout: BufferLayout);
    /// Copies `region` of `src` to the same-sized box at `dst_region`'s origin.
    fn copy_texture(&mut self, src: &D::Texture, region: TexRegion, dst: &D::Texture, dst_region: TexRegion);

    fn set_descriptor_heaps(&mut self, resources: &D::DescriptorHeap, samplers: &D::DescriptorHeap);
    fn set_pipeline(&mut self, pipeline: &D::Pipeline);
    /// Writes push data at `offset` bytes (a multiple of 4).
    fn push(&mut self, offset: u32, data: &[u32]);

    fn dispatch(&mut self, x: u32, y: u32, z: u32);
    fn dispatch_indirect(&mut self, args: &D::Buffer, offset: u64);

    /// Clears `rects` (all of it if empty) of one mip of `view`, whose
    /// texture is in `layout` (RenderTarget, DepthWrite, UnorderedAccess or
    /// Common), and leaves it there.
    fn clear_texture(&mut self, view: TextureView<'_, D>, layout: Layout, value: ClearValue, rects: &[Rect]);
    /// Resolves one mip and layer of multisampled `src` (in CopySource) into
    /// `dst` (in CopyDest), through `src.format`; `rect` of `src` to the same
    /// place in `dst` (all of it if `None`).
    fn resolve_texture(&mut self, src: TextureView<'_, D>, dst: TextureView<'_, D>, mode: ResolveMode, rect: Option<Rect>);

    fn begin_render(&mut self, desc: &RenderDesc<'_, D>);
    fn end_render(&mut self);
    fn set_viewport(&mut self, viewport: Viewport);
    fn set_scissor(&mut self, rect: Rect);
    fn set_index_buffer(&mut self, buffer: &D::Buffer, offset: u64, format: IndexFormat);
    fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32);
    fn draw_indexed(&mut self, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32);
    fn draw_indirect(&mut self, args: &D::Buffer, offset: u64, count: u32);
    fn draw_indexed_indirect(&mut self, args: &D::Buffer, offset: u64, count: u32);
    /// Up to `max` draw records of `stride` bytes from `offset`, bounded by `count` when given.
    fn draw_indirect_count(&mut self, args: &D::Buffer, offset: u64, max: u32, stride: u32, count: Option<IndirectCount<'_, D>>);
    fn draw_indexed_indirect_count(&mut self, args: &D::Buffer, offset: u64, max: u32, stride: u32, count: Option<IndirectCount<'_, D>>);
    /// `DispatchMesh` (needs [`Caps::mesh_shaders`]).
    fn draw_mesh(&mut self, x: u32, y: u32, z: u32);
    /// Mesh dispatch records (3 dwords each) as [`CommandList::draw_indirect_count`].
    fn draw_mesh_indirect_count(&mut self, args: &D::Buffer, offset: u64, max: u32, stride: u32, count: Option<IndirectCount<'_, D>>);
    /// `IASetVertexBuffers(first, views)`.
    fn set_vertex_buffers(&mut self, first: u32, views: &[VertexBuffer<'_, D>]);
    /// `IASetPrimitiveTopology` (within the pipeline's topology class).
    fn set_primitive(&mut self, primitive: Primitive);
    /// `OMSetStencilRef`.
    fn set_stencil_ref(&mut self, reference: u32);
    /// `OMSetBlendFactor`.
    fn set_blend_factor(&mut self, factor: [f32; 4]);
    /// `OMSetDepthBounds`.
    fn set_depth_bounds(&mut self, min: f32, max: f32);

    fn reset_queries(&mut self, pool: &D::QueryPool, first: u32, count: u32);
    /// The list's shading rate and combiners from here on (D3D12
    /// RSSetShadingRate; VK vkCmdSetFragmentShadingRateKHR). Only with
    /// `Caps::vrs`, on a graphics list.
    fn set_shading_rate(&mut self, rate: ShadingRate, combiners: [ShadingCombiner; 2]);
    fn timestamp(&mut self, pool: &D::QueryPool, index: u32);
    /// Starts occlusion query `index` of an occlusion `pool` (D3D12 BeginQuery
    /// OCCLUSION; VK vkCmdBeginQuery, PRECISE when `Caps::occlusion_precise`).
    /// On Vulkan a query begins and ends inside one render pass, or both outside one;
    /// it must have been reset since it was last written.
    fn begin_query(&mut self, pool: &D::QueryPool, index: u32) {
        let _ = (pool, index);
        unimplemented!("occlusion queries on this list");
    }
    fn end_query(&mut self, pool: &D::QueryPool, index: u32) {
        let _ = (pool, index);
        unimplemented!("occlusion queries on this list");
    }
    /// Writes `count` u64 results to `dst` at `offset`.
    fn resolve_queries(&mut self, pool: &D::QueryPool, first: u32, count: u32, dst: &D::Buffer, offset: u64);

    fn begin_marker(&mut self, text: &str);
    fn end_marker(&mut self);

    /// Binds a [`DescriptorHeapKind::Title`] heap for title pipelines.
    fn set_title_heap(&mut self, heap: &D::DescriptorHeap) {
        let _ = heap;
        panic!("this backend has no title layout");
    }
}

/// Runtime backend choice (`LARP_BACKEND`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    D3d12,
    Vulkan,
}

impl BackendKind {
    /// `LARP_BACKEND=vulkan` picks Vulkan; anything else (or unset) D3D12.
    pub fn from_env() -> Self {
        match std::env::var("LARP_BACKEND") {
            Ok(v) if v.eq_ignore_ascii_case("vulkan") || v.eq_ignore_ascii_case("vk") => BackendKind::Vulkan,
            _ => BackendKind::D3d12,
        }
    }
}
