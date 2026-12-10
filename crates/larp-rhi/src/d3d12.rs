//! The D3D12 backend: the calls `larp-gpu` makes today (enhanced barriers,
//! resources made in a layout, shader-visible heaps, fences, ExecuteIndirect),
//! behind the boundary's traits.
//!
//! One root signature serves every pipeline (`docs/backend-rhi.md`): 62 root
//! constants at b0 space0, a CBV/SRV/UAV table whose three unbounded ranges
//! (t0 space0, u0 space1, u0 space2) all start at heap slot 0, and a sampler
//! table (s0 space3).

use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::sync::Mutex;

use anyhow::{Context, anyhow, bail};
use windows::Win32::Foundation::{CloseHandle, HANDLE, RECT, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

use crate::*;

mod accel;
pub use accel::{Accel, Probe};

#[derive(Clone, Debug, Default)]
pub struct Options {
    /// DXGI adapter index; the first hardware adapter otherwise.
    pub adapter: Option<u32>,
    /// The D3D12 debug layer.
    pub debug: bool,
}

const ROOT_CONSTANTS: u32 = PUSH_BYTES / 4;
const KIND_GRAPHICS: usize = 0;
const KIND_COMPUTE: usize = 1;

pub struct D3d12Device {
    device: ID3D12Device,
    queues: [ID3D12CommandQueue; 3],
    root: ID3D12RootSignature,
    signatures: Mutex<HashMap<(u8, u32), ID3D12CommandSignature>>,
    view_size: u32,
    sampler_size: u32,
    idle: ID3D12Fence,
    idle_value: Mutex<u64>,
    adapter: Option<IDXGIAdapter3>,
    caps: Caps,
}

unsafe impl Send for D3d12Device {}
unsafe impl std::marker::Sync for D3d12Device {}

pub struct Buffer {
    pub raw: ID3D12Resource,
    mapped: *mut u8,
    address: u64,
    pub desc: BufferDesc,
}
unsafe impl Send for Buffer {}
unsafe impl std::marker::Sync for Buffer {}

pub struct Texture {
    pub raw: ID3D12Resource,
    pub desc: TextureDesc,
    /// Render target or depth views by (format, mip, layer, layers, read-only), each in a heap of its own.
    targets: Mutex<HashMap<(i32, u32, u32, u32, bool), (ID3D12DescriptorHeap, D3D12_CPU_DESCRIPTOR_HANDLE)>>,
    /// UAVs for ClearUnorderedAccessView* by (format, mip, layer, layers): a
    /// shader-visible heap and a CPU-only one, one slot each.
    clears: Mutex<HashMap<(i32, u32, u32, u32), (ID3D12DescriptorHeap, ID3D12DescriptorHeap)>>,
}
unsafe impl Send for Texture {}
unsafe impl std::marker::Sync for Texture {}

pub struct Heap {
    pub raw: ID3D12Heap,
    pub desc: HeapDesc,
}
unsafe impl Send for Heap {}
unsafe impl std::marker::Sync for Heap {}

pub struct Timeline {
    pub raw: ID3D12Fence,
}
unsafe impl Send for Timeline {}
unsafe impl std::marker::Sync for Timeline {}

pub struct Pipeline {
    pub raw: ID3D12PipelineState,
    kind: usize,
    topology: D3D_PRIMITIVE_TOPOLOGY,
}
unsafe impl Send for Pipeline {}
unsafe impl std::marker::Sync for Pipeline {}

pub struct DescriptorHeap {
    pub raw: ID3D12DescriptorHeap,
    kind: DescriptorHeapKind,
    slots: u32,
    cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
}
unsafe impl Send for DescriptorHeap {}
unsafe impl std::marker::Sync for DescriptorHeap {}

pub struct QueryPool {
    pub raw: ID3D12QueryHeap,
    kind: QueryKind,
}
unsafe impl Send for QueryPool {}
unsafe impl std::marker::Sync for QueryPool {}

pub struct List {
    allocator: ID3D12CommandAllocator,
    pub list: ID3D12GraphicsCommandList7,
    queue: QueueKind,
    root: ID3D12RootSignature,
    /// Root signature set per bind point (graphics, compute) since `begin`.
    rooted: [bool; 2],
    heaps: Option<(D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE)>,
    /// The heaps `set_descriptor_heaps` set, to set again after a UAV clear.
    bound: Option<(ID3D12DescriptorHeap, ID3D12DescriptorHeap)>,
    push: [u32; ROOT_CONSTANTS as usize],
    pushed: u32,
    kind: usize,
    primitive_set: bool,
    /// A shading-rate image is bound.
    rate_image: bool,
    /// Command signatures, shared with the device.
    signatures: *const Mutex<HashMap<(u8, u32), ID3D12CommandSignature>>,
    device: ID3D12Device,
}
unsafe impl Send for List {}

fn borrow<T: Interface>(t: &T) -> ManuallyDrop<Option<T>> {
    // A non-owning copy for the API's descriptor structs: never dropped.
    unsafe { std::mem::transmute_copy(t) }
}

pub fn dxgi(f: Format) -> DXGI_FORMAT {
    match f {
        Format::Rgba8Unorm => DXGI_FORMAT_R8G8B8A8_UNORM,
        Format::Bgra8Unorm => DXGI_FORMAT_B8G8R8A8_UNORM,
        Format::Rgba8Srgb => DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        Format::Rgb10A2Unorm => DXGI_FORMAT_R10G10B10A2_UNORM,
        Format::Rg11B10Float => DXGI_FORMAT_R11G11B10_FLOAT,
        Format::Rgba16Float => DXGI_FORMAT_R16G16B16A16_FLOAT,
        Format::Rgba32Float => DXGI_FORMAT_R32G32B32A32_FLOAT,
        Format::R32Float => DXGI_FORMAT_R32_FLOAT,
        Format::R32Uint => DXGI_FORMAT_R32_UINT,
        Format::R16Float => DXGI_FORMAT_R16_FLOAT,
        Format::Rg16Float => DXGI_FORMAT_R16G16_FLOAT,
        Format::R8Unorm => DXGI_FORMAT_R8_UNORM,
        Format::R8Uint => DXGI_FORMAT_R8_UINT,
        Format::D32Float => DXGI_FORMAT_D32_FLOAT,
        Format::D24UnormS8Uint => DXGI_FORMAT_D24_UNORM_S8_UINT,
        Format::D32FloatS8Uint => DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        Format::Dxgi(d) => DXGI_FORMAT(d as i32),
    }
}

/// The SRV format of a depth format (the depth plane read as colour).
fn srv_format(f: Format) -> DXGI_FORMAT {
    match f.dxgi() {
        40 => DXGI_FORMAT_R32_FLOAT,
        45 => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        20 => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        55 => DXGI_FORMAT_R16_UNORM,
        _ => dxgi(f),
    }
}

/// The SRV format of a depth-stencil format's stencil plane (read in `.g`).
fn stencil_format(f: Format) -> DXGI_FORMAT {
    match f.dxgi() {
        20 | 19 => DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
        _ => DXGI_FORMAT_X24_TYPELESS_G8_UINT,
    }
}

/// Whether a view of `t` shows its stencil plane.
fn stencil_view(t: &Texture, v: &TextureView<'_, D3d12Device>) -> bool {
    t.desc.format.has_stencil()
        && (v.plane == Plane::Stencil
            || matches!(v.format, Some(Format::Dxgi(d)) if matches!(larp_vkfmt::table::info(d), Some(i) if i.kind == larp_vkfmt::table::Kind::StencilPlane)))
}

/// The format of a shader view `v`, and its plane slice.
fn shader_view_format(v: &TextureView<'_, D3d12Device>) -> (DXGI_FORMAT, u32) {
    let t = v.texture;
    let own = t.desc.format;
    if own.is_depth() {
        if stencil_view(t, v) {
            return (stencil_format(own), 1);
        }
        return (srv_format(own), 0);
    }
    (dxgi(v.format.unwrap_or(own)), 0)
}

/// A view's first layer and layer count (cubes: faces), clamped to the texture.
fn view_layers(v: &TextureView<'_, D3d12Device>, mip: u32) -> (u32, u32) {
    let d = &v.texture.desc;
    let total = if d.dim == TextureDim::D3 { (d.depth_or_layers >> mip).max(1) } else { d.depth_or_layers };
    let first = v.layer.min(total - 1);
    let n = if matches!(v.shape, ViewShape::Cube | ViewShape::CubeArray) { v.layers.saturating_mul(6) } else { v.layers };
    (first, n.min(total - first))
}

fn srv_desc(v: &TextureView<'_, D3d12Device>) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let d = &v.texture.desc;
    let mip = v.mip.min(d.mips - 1);
    let mips = v.mips.min(d.mips - mip);
    let (format, plane) = shader_view_format(v);
    let (first, n) = view_layers(v, mip);
    let mut sd = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: format, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default() };
    let shape = match (v.shape, d.dim, n) {
        (ViewShape::Auto, TextureDim::D3, _) => ViewShape::D3,
        (ViewShape::Auto, TextureDim::D1, 1) => ViewShape::D1,
        (ViewShape::Auto, TextureDim::D1, _) => ViewShape::D1Array,
        (ViewShape::Auto, TextureDim::D2, 1) => ViewShape::D2,
        (ViewShape::Auto, TextureDim::D2, _) => ViewShape::D2Array,
        (s, ..) => s,
    };
    match shape {
        _ if d.samples > 1 => {
            sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
            sd.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_SRV { FirstArraySlice: first, ArraySize: n };
        }
        ViewShape::D3 => {
            sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            sd.Anonymous.Texture3D = D3D12_TEX3D_SRV { MostDetailedMip: mip, MipLevels: mips, ResourceMinLODClamp: 0.0 };
        }
        ViewShape::D1 => {
            sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
            sd.Anonymous.Texture1D = D3D12_TEX1D_SRV { MostDetailedMip: mip, MipLevels: mips, ResourceMinLODClamp: 0.0 };
        }
        ViewShape::D1Array => {
            sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
            sd.Anonymous.Texture1DArray =
                D3D12_TEX1D_ARRAY_SRV { MostDetailedMip: mip, MipLevels: mips, FirstArraySlice: first, ArraySize: n, ResourceMinLODClamp: 0.0 };
        }
        ViewShape::D2 => {
            sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            sd.Anonymous.Texture2D = D3D12_TEX2D_SRV { MostDetailedMip: mip, MipLevels: mips, PlaneSlice: plane, ResourceMinLODClamp: 0.0 };
        }
        ViewShape::Cube => {
            sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
            sd.Anonymous.TextureCube = D3D12_TEXCUBE_SRV { MostDetailedMip: mip, MipLevels: mips, ResourceMinLODClamp: 0.0 };
        }
        ViewShape::CubeArray => {
            sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
            sd.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV {
                MostDetailedMip: mip,
                MipLevels: mips,
                First2DArrayFace: first,
                NumCubes: n / 6,
                ResourceMinLODClamp: 0.0,
            };
        }
        _ => {
            sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            sd.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: mip,
                MipLevels: mips,
                FirstArraySlice: first,
                ArraySize: n,
                PlaneSlice: plane,
                ResourceMinLODClamp: 0.0,
            };
        }
    }
    sd
}

fn uav_desc(v: &TextureView<'_, D3d12Device>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let d = &v.texture.desc;
    let mip = v.mip.min(d.mips - 1);
    let (first, n) = view_layers(v, mip);
    let mut ud = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: dxgi(v.format.unwrap_or(d.format)), ..Default::default() };
    match (d.dim, v.shape, n) {
        (TextureDim::D3, ..) => {
            ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            ud.Anonymous.Texture3D = D3D12_TEX3D_UAV { MipSlice: mip, FirstWSlice: first, WSize: n };
        }
        (TextureDim::D1, ViewShape::Auto | ViewShape::D1, 1) => {
            ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
            ud.Anonymous.Texture1D = D3D12_TEX1D_UAV { MipSlice: mip };
        }
        (TextureDim::D1, ..) => {
            ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            ud.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV { MipSlice: mip, FirstArraySlice: first, ArraySize: n };
        }
        (TextureDim::D2, ViewShape::Auto | ViewShape::D2, 1) => {
            ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            ud.Anonymous.Texture2D = D3D12_TEX2D_UAV { MipSlice: mip, PlaneSlice: 0 };
        }
        (TextureDim::D2, ..) => {
            ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            ud.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { MipSlice: mip, FirstArraySlice: first, ArraySize: n, PlaneSlice: 0 };
        }
    }
    ud
}

fn sync(s: Stage) -> D3D12_BARRIER_SYNC {
    if s.is_empty() {
        return D3D12_BARRIER_SYNC_NONE;
    }
    if s.contains(Stage::ALL) {
        return D3D12_BARRIER_SYNC_ALL;
    }
    let map = [
        (Stage::DRAW, D3D12_BARRIER_SYNC_DRAW),
        (Stage::INDEX_INPUT, D3D12_BARRIER_SYNC_INDEX_INPUT),
        (Stage::VERTEX_SHADING, D3D12_BARRIER_SYNC_VERTEX_SHADING),
        (Stage::PIXEL_SHADING, D3D12_BARRIER_SYNC_PIXEL_SHADING),
        (Stage::DEPTH_STENCIL, D3D12_BARRIER_SYNC_DEPTH_STENCIL),
        (Stage::RENDER_TARGET, D3D12_BARRIER_SYNC_RENDER_TARGET),
        (Stage::COMPUTE_SHADING, D3D12_BARRIER_SYNC_COMPUTE_SHADING),
        (Stage::COPY, D3D12_BARRIER_SYNC_COPY),
        (Stage::EXECUTE_INDIRECT, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT),
        (Stage::ALL_SHADING, D3D12_BARRIER_SYNC_ALL_SHADING),
        (Stage::SHADING_RATE, D3D12_BARRIER_SYNC_PIXEL_SHADING),
    ];
    let mut out = D3D12_BARRIER_SYNC(0);
    for (k, v) in map {
        if s.contains(k) {
            out.0 |= v.0;
        }
    }
    out
}

fn access(a: Access, allowed: Access) -> D3D12_BARRIER_ACCESS {
    let a = Access(a.0 & allowed.0);
    if a.is_empty() {
        return D3D12_BARRIER_ACCESS_NO_ACCESS;
    }
    let map = [
        (Access::VERTEX_BUFFER, D3D12_BARRIER_ACCESS_VERTEX_BUFFER),
        (Access::CONSTANT_BUFFER, D3D12_BARRIER_ACCESS_CONSTANT_BUFFER),
        (Access::INDEX_BUFFER, D3D12_BARRIER_ACCESS_INDEX_BUFFER),
        (Access::RENDER_TARGET, D3D12_BARRIER_ACCESS_RENDER_TARGET),
        (Access::UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
        (Access::DEPTH_WRITE, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE),
        (Access::DEPTH_READ, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ),
        (Access::SHADER_RESOURCE, D3D12_BARRIER_ACCESS_SHADER_RESOURCE),
        (Access::INDIRECT_ARGUMENT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT),
        (Access::COPY_DEST, D3D12_BARRIER_ACCESS_COPY_DEST),
        (Access::COPY_SOURCE, D3D12_BARRIER_ACCESS_COPY_SOURCE),
        (Access::SHADING_RATE_SOURCE, D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE),
    ];
    let mut out = D3D12_BARRIER_ACCESS(0);
    for (k, v) in map {
        if a.contains(k) {
            out.0 |= v.0;
        }
    }
    // COMMON is 0: it only stands alone.
    out
}

fn layout(l: Layout) -> D3D12_BARRIER_LAYOUT {
    match l {
        Layout::Undefined => D3D12_BARRIER_LAYOUT_UNDEFINED,
        Layout::Common => D3D12_BARRIER_LAYOUT_COMMON,
        Layout::RenderTarget => D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        Layout::UnorderedAccess => D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        Layout::DepthWrite => D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        Layout::DepthRead => D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
        Layout::ShaderResource => D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        Layout::CopySource => D3D12_BARRIER_LAYOUT_COPY_SOURCE,
        Layout::CopyDest => D3D12_BARRIER_LAYOUT_COPY_DEST,
        Layout::Present => D3D12_BARRIER_LAYOUT_PRESENT,
        Layout::ShadingRate => D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
    }
}

fn compare(c: Compare) -> D3D12_COMPARISON_FUNC {
    match c {
        Compare::Never => D3D12_COMPARISON_FUNC_NEVER,
        Compare::Less => D3D12_COMPARISON_FUNC_LESS,
        Compare::Equal => D3D12_COMPARISON_FUNC_EQUAL,
        Compare::LessEqual => D3D12_COMPARISON_FUNC_LESS_EQUAL,
        Compare::Greater => D3D12_COMPARISON_FUNC_GREATER,
        Compare::NotEqual => D3D12_COMPARISON_FUNC_NOT_EQUAL,
        Compare::GreaterEqual => D3D12_COMPARISON_FUNC_GREATER_EQUAL,
        Compare::Always => D3D12_COMPARISON_FUNC_ALWAYS,
    }
}

fn blend(b: BlendFactor) -> D3D12_BLEND {
    match b {
        BlendFactor::Zero => D3D12_BLEND_ZERO,
        BlendFactor::One => D3D12_BLEND_ONE,
        BlendFactor::SrcAlpha => D3D12_BLEND_SRC_ALPHA,
        BlendFactor::InvSrcAlpha => D3D12_BLEND_INV_SRC_ALPHA,
        BlendFactor::DstAlpha => D3D12_BLEND_DEST_ALPHA,
        BlendFactor::InvDstAlpha => D3D12_BLEND_INV_DEST_ALPHA,
        BlendFactor::SrcColor => D3D12_BLEND_SRC_COLOR,
        BlendFactor::InvSrcColor => D3D12_BLEND_INV_SRC_COLOR,
    }
}

fn blend_op(b: BlendOp) -> D3D12_BLEND_OP {
    match b {
        BlendOp::Add => D3D12_BLEND_OP_ADD,
        BlendOp::Subtract => D3D12_BLEND_OP_SUBTRACT,
        BlendOp::RevSubtract => D3D12_BLEND_OP_REV_SUBTRACT,
        BlendOp::Min => D3D12_BLEND_OP_MIN,
        BlendOp::Max => D3D12_BLEND_OP_MAX,
    }
}

fn primitive(p: Primitive) -> D3D_PRIMITIVE_TOPOLOGY {
    match p {
        Primitive::PointList => D3D_PRIMITIVE_TOPOLOGY_POINTLIST,
        Primitive::LineList => D3D_PRIMITIVE_TOPOLOGY_LINELIST,
        Primitive::LineStrip => D3D_PRIMITIVE_TOPOLOGY_LINESTRIP,
        Primitive::TriangleList => D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        Primitive::TriangleStrip => D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
        Primitive::LineListAdj => D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ,
        Primitive::LineStripAdj => D3D_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ,
        Primitive::TriangleListAdj => D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ,
        Primitive::TriangleStripAdj => D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ,
    }
}

fn queue_type(q: QueueKind) -> D3D12_COMMAND_LIST_TYPE {
    match q {
        QueueKind::Graphics => D3D12_COMMAND_LIST_TYPE_DIRECT,
        QueueKind::Compute => D3D12_COMMAND_LIST_TYPE_COMPUTE,
        QueueKind::Copy => D3D12_COMMAND_LIST_TYPE_COPY,
    }
}

fn heap_props(mem: MemKind) -> D3D12_HEAP_PROPERTIES {
    match mem {
        MemKind::Device => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        MemKind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
        MemKind::Readback => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
        MemKind::Shared => D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
        MemKind::GpuUpload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() },
    }
}

fn buffer_desc(desc: &BufferDesc) -> D3D12_RESOURCE_DESC {
    let uav = desc.usage.contains(BufferUsage::STORAGE) && !matches!(desc.mem, MemKind::Upload | MemKind::Readback);
    // Structures need UAV and, under enhanced barriers, the structure flag.
    let accel = desc.usage.contains(BufferUsage::ACCEL_STORAGE);
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: desc.size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if accel {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE
        } else if uav {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
    }
}

fn texture_desc(desc: &TextureDesc, reserved: bool) -> D3D12_RESOURCE_DESC {
    let mut flags = D3D12_RESOURCE_FLAG_NONE;
    if desc.usage.contains(TextureUsage::STORAGE) {
        flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    }
    if desc.usage.contains(TextureUsage::RENDER_TARGET) {
        flags |= D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    }
    if desc.usage.contains(TextureUsage::DEPTH_STENCIL) {
        flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        if !desc.usage.contains(TextureUsage::SAMPLED) {
            flags |= D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
        }
    }
    D3D12_RESOURCE_DESC {
        Dimension: match desc.dim {
            TextureDim::D1 => D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            TextureDim::D2 => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            TextureDim::D3 => D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        },
        Alignment: 0,
        Width: desc.width as u64,
        Height: desc.height,
        DepthOrArraySize: desc.depth_or_layers as u16,
        MipLevels: desc.mips as u16,
        Format: dxgi(desc.format),
        SampleDesc: DXGI_SAMPLE_DESC { Count: desc.samples.max(1), Quality: 0 },
        Layout: if reserved { D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE } else { D3D12_TEXTURE_LAYOUT_UNKNOWN },
        Flags: flags,
    }
}

fn layers(desc: &TextureDesc) -> u32 {
    if desc.dim == TextureDim::D3 { 1 } else { desc.depth_or_layers }
}

fn subresource(desc: &TextureDesc, mip: u32, layer: u32) -> u32 {
    mip + layer * desc.mips
}

fn bytecode(code: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() }
}

impl D3d12Device {
    pub fn new(options: &Options) -> Result<Self> {
        unsafe {
            if options.debug {
                let mut debug: Option<ID3D12Debug> = None;
                if D3D12GetDebugInterface(&mut debug).is_ok()
                    && let Some(d) = debug
                {
                    d.EnableDebugLayer();
                }
            }
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).context("CreateDXGIFactory2")?;
            let mut chosen: Option<(IDXGIAdapter1, String)> = None;
            let mut i = 0;
            while let Ok(a) = factory.EnumAdapters1(i) {
                let desc = a.GetDesc1()?;
                let name = String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').to_owned();
                let software = desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0;
                let pick = match options.adapter {
                    Some(n) => n == i,
                    None => !software,
                };
                if pick {
                    chosen = Some((a, name));
                    break;
                }
                i += 1;
            }
            let (adapter, adapter_name) = chosen.ok_or_else(|| anyhow!("no DXGI adapter"))?;
            let mut device: Option<ID3D12Device> = None;
            if let Err(e) = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device) {
                // Some layers (vkd3d-proton over DXVK's DXGI) only take the default adapter.
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device)
                    .with_context(|| format!("D3D12CreateDevice on {adapter_name}: {e}; default adapter"))?;
            }
            let device = device.ok_or_else(|| anyhow!("no device"))?;

            let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            let ok = device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, (&raw mut o12).cast(), size_of_val(&o12) as u32)
                .is_ok();
            if !ok || !o12.EnhancedBarriersSupported.as_bool() {
                bail!("no D3D12 enhanced barriers");
            }
            let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            let _ = device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut o).cast(), size_of_val(&o) as u32);
            let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            let _ = device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32);
            let mut o7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let _ = device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, (&raw mut o7).cast(), size_of_val(&o7) as u32);
            let mut o6 = D3D12_FEATURE_DATA_D3D12_OPTIONS6::default();
            let _ = device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS6, (&raw mut o6).cast(), size_of_val(&o6) as u32);
            // SUM is optional (OPTIONS10), as larp-gpu's vrs asks it.
            let mut o10 = D3D12_FEATURE_DATA_D3D12_OPTIONS10::default();
            let sum = device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS10, (&raw mut o10).cast(), size_of_val(&o10) as u32)
                .is_ok()
                && o10.VariableRateShadingSumCombinerSupported.as_bool();
            let vrs = (o6.VariableShadingRateTier.0 >= D3D12_VARIABLE_SHADING_RATE_TIER_2.0).then(|| VrsCaps {
                tile: o6.ShadingRateImageTileSize,
                rates_4x: o6.AdditionalShadingRatesSupported.as_bool(),
                sum_combiner: sum,
                image: true,
            });
            let mut o16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            let gpu_upload = device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, (&raw mut o16).cast(), size_of_val(&o16) as u32)
                .is_ok()
                && o16.GPUUploadHeapSupported.as_bool();

            let queues = [QueueKind::Graphics, QueueKind::Compute, QueueKind::Copy].map(|q| {
                let desc = D3D12_COMMAND_QUEUE_DESC { Type: queue_type(q), ..Default::default() };
                device.CreateCommandQueue::<ID3D12CommandQueue>(&desc)
            });
            let [g, c, k] = queues;
            let queues = [g.context("graphics queue")?, c.context("compute queue")?, k.context("copy queue")?];
            let mut timestamp_hz = [0u64; 3];
            for (n, q) in queues.iter().enumerate() {
                timestamp_hz[n] = q.GetTimestampFrequency().unwrap_or(0);
            }

            let root = Self::make_root(&device)?;
            let caps = Caps {
                adapter: adapter_name,
                driver: "D3D12".to_owned(),
                descriptors: DescriptorModel::D3d12,
                descriptor_sizes: (
                    device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
                    device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER),
                ),
                sparse_granule: 65536,
                sparse_buffers: o.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_1.0,
                sparse_unbound_zero: o.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_2.0,
                mesh_shaders: o7.MeshShaderTier.0 >= D3D12_MESH_SHADER_TIER_1.0,
                shader_objects: false,
                subgroup_sizes: (o1.WaveLaneCountMin, o1.WaveLaneCountMax),
                timestamp_hz,
                queues: [true, true, true],
                gpu_upload,
                gpu_upload_bytes: 0,
                sparse_textures: (o.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_2.0, o.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_3.0),
                timestamp_bits: [64; 3],
                vrs,
                limits: Vec::new(),
                occlusion_precise: true,
            };
            let idle = device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)?;
            Ok(D3d12Device {
                view_size: caps.descriptor_sizes.0,
                sampler_size: caps.descriptor_sizes.1,
                device,
                queues,
                root,
                signatures: Mutex::new(HashMap::new()),
                idle,
                idle_value: Mutex::new(0),
                adapter: adapter.cast().ok(),
                caps,
            })
        }
    }

    pub fn raw(&self) -> &ID3D12Device {
        &self.device
    }

    pub fn queue(&self, q: QueueKind) -> &ID3D12CommandQueue {
        &self.queues[q as usize]
    }

    unsafe fn make_root(device: &ID3D12Device) -> Result<ID3D12RootSignature> {
        let volatile = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
        let range = |ty, space| D3D12_DESCRIPTOR_RANGE1 {
            RangeType: ty,
            NumDescriptors: u32::MAX,
            BaseShaderRegister: 0,
            RegisterSpace: space,
            Flags: volatile,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let views = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2),
        ];
        let samplers = [D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
            NumDescriptors: u32::MAX,
            BaseShaderRegister: 0,
            RegisterSpace: 3,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE,
            OffsetInDescriptorsFromTableStart: 0,
        }];
        let params = [
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: ROOT_CONSTANTS },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: 3, pDescriptorRanges: views.as_ptr() },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 { NumDescriptorRanges: 1, pDescriptorRanges: samplers.as_ptr() },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: params.len() as u32,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: 0,
                    pStaticSamplers: std::ptr::null(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
                },
            },
        };
        let mut blob = None;
        let mut error = None;
        if let Err(e) = unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) } {
            let text = error
                .map(|b: windows::Win32::Graphics::Direct3D::ID3DBlob| unsafe {
                    String::from_utf8_lossy(std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())).into_owned()
                })
                .unwrap_or_default();
            bail!("root signature: {e} {text}");
        }
        let blob = blob.ok_or_else(|| anyhow!("no root signature blob"))?;
        let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
        Ok(unsafe { device.CreateRootSignature::<ID3D12RootSignature>(0, bytes) }?)
    }

    fn create_resource(
        &self,
        desc: &D3D12_RESOURCE_DESC,
        mem: MemKind,
        at: Placement<'_, Heap>,
        texture: bool,
        casts: &[DXGI_FORMAT],
    ) -> Result<ID3D12Resource> {
        let casts = (!casts.is_empty()).then_some(casts);
        let dev10: ID3D12Device10 = self.device.cast()?;
        let initial = if texture { D3D12_BARRIER_LAYOUT_COMMON } else { D3D12_BARRIER_LAYOUT_UNDEFINED };
        let desc1 = D3D12_RESOURCE_DESC1 {
            Dimension: desc.Dimension,
            Alignment: desc.Alignment,
            Width: desc.Width,
            Height: desc.Height,
            DepthOrArraySize: desc.DepthOrArraySize,
            MipLevels: desc.MipLevels,
            Format: desc.Format,
            SampleDesc: desc.SampleDesc,
            Layout: desc.Layout,
            Flags: desc.Flags,
            SamplerFeedbackMipRegion: Default::default(),
        };
        let mut out: Option<ID3D12Resource> = None;
        unsafe {
            match at {
                Placement::Committed => dev10.CreateCommittedResource3(
                    &heap_props(mem),
                    D3D12_HEAP_FLAG_NONE,
                    &desc1,
                    initial,
                    None,
                    None,
                    casts,
                    &mut out,
                )?,
                Placement::Placed(h, off) => dev10.CreatePlacedResource2(&h.raw, off, &desc1, initial, None, casts, &mut out)?,
                Placement::Reserved => dev10.CreateReservedResource2(desc, initial, None, None, casts, &mut out)?,
            }
        }
        out.ok_or_else(|| anyhow!("no resource"))
    }

    fn signature(&self, kind: u8, stride: u32) -> Result<ID3D12CommandSignature> {
        signature(&self.device, &self.signatures, kind, stride)
    }
}

/// Command signatures by (kind, stride): 0 draw, 1 indexed draw, 2 dispatch, 3 mesh.
fn signature(
    device: &ID3D12Device,
    cache: &Mutex<HashMap<(u8, u32), ID3D12CommandSignature>>,
    kind: u8,
    stride: u32,
) -> Result<ID3D12CommandSignature> {
    let mut map = cache.lock().unwrap();
    if let Some(s) = map.get(&(kind, stride)) {
        return Ok(s.clone());
    }
    let ty = match kind {
        0 => D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
        1 => D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
        2 => D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        _ => D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
    };
    let arg = [D3D12_INDIRECT_ARGUMENT_DESC { Type: ty, ..Default::default() }];
    let desc = D3D12_COMMAND_SIGNATURE_DESC { ByteStride: stride, NumArgumentDescs: 1, pArgumentDescs: arg.as_ptr(), NodeMask: 0 };
    let mut out: Option<ID3D12CommandSignature> = None;
    unsafe { device.CreateCommandSignature(&desc, None, &mut out) }?;
    let s = out.ok_or_else(|| anyhow!("no command signature"))?;
    map.insert((kind, stride), s.clone());
    Ok(s)
}

impl Device for D3d12Device {
    type Buffer = Buffer;
    type Texture = Texture;
    type Heap = Heap;
    type Timeline = Timeline;
    type Pipeline = Pipeline;
    type DescriptorHeap = DescriptorHeap;
    type QueryPool = QueryPool;
    type List = List;

    fn backend(&self) -> &'static str {
        "d3d12"
    }

    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn create_heap(&self, desc: &HeapDesc) -> Result<Heap> {
        let flags = match desc.usage {
            HeapUse::Buffers => D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            HeapUse::Textures => D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
            HeapUse::RenderTargets => D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
        };
        let hd = D3D12_HEAP_DESC { SizeInBytes: desc.size, Properties: heap_props(desc.mem), Alignment: 65536, Flags: flags };
        let mut out: Option<ID3D12Heap> = None;
        unsafe { self.device.CreateHeap(&hd, &mut out) }.context("CreateHeap")?;
        Ok(Heap { raw: out.ok_or_else(|| anyhow!("no heap"))?, desc: *desc })
    }

    fn buffer_footprint(&self, desc: &BufferDesc) -> (u64, u64) {
        let i = unsafe { self.device.GetResourceAllocationInfo(0, &[buffer_desc(desc)]) };
        (i.SizeInBytes, i.Alignment)
    }

    fn texture_footprint(&self, desc: &TextureDesc) -> (u64, u64) {
        let i = unsafe { self.device.GetResourceAllocationInfo(0, &[texture_desc(desc, false)]) };
        (i.SizeInBytes, i.Alignment)
    }

    fn create_buffer(&self, desc: &BufferDesc, at: Placement<'_, Heap>) -> Result<Buffer> {
        let mem = match &at {
            Placement::Placed(h, _) => h.desc.mem,
            _ => desc.mem,
        };
        let raw = self.create_resource(&buffer_desc(desc), mem, at, false, &[])?;
        let mapped = if mem.mapped() {
            let mut p = std::ptr::null_mut();
            let none = D3D12_RANGE { Begin: 0, End: 0 };
            let read = if mem == MemKind::Upload || mem == MemKind::GpuUpload { Some(&raw const none) } else { None };
            unsafe { raw.Map(0, read, Some(&mut p)) }.context("Map")?;
            p as *mut u8
        } else {
            std::ptr::null_mut()
        };
        let address = unsafe { raw.GetGPUVirtualAddress() };
        Ok(Buffer { raw, mapped, address, desc: *desc })
    }

    fn create_texture(&self, desc: &TextureDesc, at: Placement<'_, Heap>) -> Result<Texture> {
        let reserved = matches!(at, Placement::Reserved);
        let casts: Vec<DXGI_FORMAT> = desc.casts.as_slice().iter().map(|&f| dxgi(f)).collect();
        let raw = self.create_resource(&texture_desc(desc, reserved), MemKind::Device, at, true, &casts)?;
        Ok(Texture { raw, desc: *desc, targets: Mutex::new(HashMap::new()), clears: Mutex::new(HashMap::new()) })
    }

    fn device_address(&self, buffer: &Buffer) -> u64 {
        buffer.address
    }

    fn mapped(&self, buffer: &Buffer) -> Option<*mut u8> {
        (!buffer.mapped.is_null()).then_some(buffer.mapped)
    }

    fn create_descriptor_heap(&self, kind: DescriptorHeapKind, slots: u32) -> Result<DescriptorHeap> {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: match kind {
                DescriptorHeapKind::Resource => D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                DescriptorHeapKind::Sampler => D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                // larp-gpu's own D3D12 title path serves translated programs on D3D12.
                DescriptorHeapKind::Title => bail!("d3d12: no title layout"),
            },
            NumDescriptors: slots,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        let raw: ID3D12DescriptorHeap = unsafe { self.device.CreateDescriptorHeap(&desc) }.context("CreateDescriptorHeap")?;
        let (cpu, gpu) = unsafe { (raw.GetCPUDescriptorHandleForHeapStart(), raw.GetGPUDescriptorHandleForHeapStart()) };
        let heap = DescriptorHeap { raw, kind, slots, cpu, gpu };
        for s in 0..slots {
            self.write_descriptor(&heap, s, View::Null);
        }
        Ok(heap)
    }

    fn write_descriptor(&self, heap: &DescriptorHeap, slot: u32, view: View<'_, Self>) {
        assert!(slot < heap.slots, "slot {slot} of {}", heap.slots);
        let size = if heap.kind == DescriptorHeapKind::Resource { self.view_size } else { self.sampler_size };
        let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap.cpu.ptr + (slot * size) as usize };
        unsafe {
            match view {
                View::SampledTexture(v) => {
                    self.device.CreateShaderResourceView(&v.texture.raw, Some(&srv_desc(&v)), at);
                }
                View::StorageTexture(v) => {
                    self.device.CreateUnorderedAccessView(&v.texture.raw, None, Some(&uav_desc(&v)), at);
                }
                View::StorageBuffer { buffer, offset, size } => {
                    let mut ud = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_TYPELESS,
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        ..Default::default()
                    };
                    ud.Anonymous.Buffer = D3D12_BUFFER_UAV {
                        FirstElement: offset / 4,
                        NumElements: (size / 4) as u32,
                        StructureByteStride: 0,
                        CounterOffsetInBytes: 0,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    };
                    self.device.CreateUnorderedAccessView(&buffer.raw, None, Some(&ud), at);
                }
                View::Sampler(s) => {
                    let f = match s.filter {
                        Filter::Point => D3D12_FILTER_MIN_MAG_MIP_POINT,
                        Filter::Linear => D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                    };
                    let m = match s.address {
                        AddressMode::Wrap => D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                        AddressMode::Clamp => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressMode::Mirror => D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
                    };
                    let sd = D3D12_SAMPLER_DESC {
                        Filter: f,
                        AddressU: m,
                        AddressV: m,
                        AddressW: m,
                        MipLODBias: 0.0,
                        MaxAnisotropy: 1,
                        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                        BorderColor: [0.0; 4],
                        MinLOD: 0.0,
                        MaxLOD: f32::MAX,
                    };
                    self.device.CreateSampler(&sd, at);
                }
                View::Null => match heap.kind {
                    DescriptorHeapKind::Resource => {
                        let sd = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
                            },
                        };
                        self.device.CreateShaderResourceView(None, Some(&sd), at);
                    }
                    DescriptorHeapKind::Sampler => {
                        self.write_descriptor(heap, slot, View::Sampler(SamplerDesc { filter: Filter::Point, address: AddressMode::Clamp }))
                    }
                    DescriptorHeapKind::Title => unreachable!(),
                },
            }
        }
    }

    fn create_compute_pipeline(&self, desc: &ComputeDesc<'_>) -> Result<Pipeline> {
        let pd = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: borrow(&self.root),
            CS: bytecode(desc.code.dxil),
            NodeMask: 0,
            CachedPSO: Default::default(),
            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        };
        let raw: ID3D12PipelineState =
            unsafe { self.device.CreateComputePipelineState(&pd) }.with_context(|| format!("CreateComputePipelineState({})", desc.label))?;
        Ok(Pipeline { raw, kind: KIND_COMPUTE, topology: D3D_PRIMITIVE_TOPOLOGY_UNDEFINED })
    }

    fn create_graphics_pipeline(&self, desc: &GraphicsDesc<'_>) -> Result<Pipeline> {
        let mut blend_desc = D3D12_BLEND_DESC { AlphaToCoverageEnable: false.into(), IndependentBlendEnable: true.into(), ..Default::default() };
        let mut formats = [DXGI_FORMAT_UNKNOWN; 8];
        for (i, t) in desc.targets.iter().enumerate() {
            formats[i] = dxgi(t.format);
            let b = &mut blend_desc.RenderTarget[i];
            b.RenderTargetWriteMask = t.write_mask;
            b.LogicOp = D3D12_LOGIC_OP_NOOP;
            match t.blend {
                None => {
                    b.BlendEnable = false.into();
                    b.SrcBlend = D3D12_BLEND_ONE;
                    b.DestBlend = D3D12_BLEND_ZERO;
                    b.BlendOp = D3D12_BLEND_OP_ADD;
                    b.SrcBlendAlpha = D3D12_BLEND_ONE;
                    b.DestBlendAlpha = D3D12_BLEND_ZERO;
                    b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
                }
                Some(x) => {
                    b.BlendEnable = true.into();
                    b.SrcBlend = blend(x.src);
                    b.DestBlend = blend(x.dst);
                    b.BlendOp = blend_op(x.op);
                    b.SrcBlendAlpha = blend(x.src_alpha);
                    b.DestBlendAlpha = blend(x.dst_alpha);
                    b.BlendOpAlpha = blend_op(x.op_alpha);
                }
            }
        }
        let raster = D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: match desc.cull {
                Cull::None => D3D12_CULL_MODE_NONE,
                Cull::Front => D3D12_CULL_MODE_FRONT,
                Cull::Back => D3D12_CULL_MODE_BACK,
            },
            FrontCounterClockwise: desc.front_ccw.into(),
            DepthBias: 0,
            DepthBiasClamp: 0.0,
            SlopeScaledDepthBias: 0.0,
            DepthClipEnable: desc.depth_clip.into(),
            MultisampleEnable: false.into(),
            AntialiasedLineEnable: false.into(),
            ForcedSampleCount: 0,
            ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF,
        };
        let depth = match desc.depth {
            Some(d) => D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: d.test.into(),
                DepthWriteMask: if d.write { D3D12_DEPTH_WRITE_MASK_ALL } else { D3D12_DEPTH_WRITE_MASK_ZERO },
                DepthFunc: compare(d.compare),
                ..Default::default()
            },
            None => D3D12_DEPTH_STENCIL_DESC { DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS, ..Default::default() },
        };
        let (topo_type, topology) = match desc.topology {
            Topology::TriangleList => (D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST),
            Topology::TriangleStrip => (D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP),
            Topology::LineList => (D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, D3D_PRIMITIVE_TOPOLOGY_LINELIST),
            Topology::PointList => (D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT, D3D_PRIMITIVE_TOPOLOGY_POINTLIST),
        };
        let pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: borrow(&self.root),
            VS: bytecode(desc.vs.dxil),
            PS: desc.ps.map(|p| bytecode(p.dxil)).unwrap_or_default(),
            BlendState: blend_desc,
            SampleMask: u32::MAX,
            RasterizerState: raster,
            DepthStencilState: depth,
            PrimitiveTopologyType: topo_type,
            NumRenderTargets: desc.targets.len() as u32,
            RTVFormats: formats,
            DSVFormat: desc.depth.map(|d| dxgi(d.format)).unwrap_or(DXGI_FORMAT_UNKNOWN),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let raw: ID3D12PipelineState =
            unsafe { self.device.CreateGraphicsPipelineState(&pd) }.with_context(|| format!("CreateGraphicsPipelineState({})", desc.label))?;
        Ok(Pipeline { raw, kind: KIND_GRAPHICS, topology })
    }

    fn create_timeline(&self, initial: u64) -> Result<Timeline> {
        Ok(Timeline { raw: unsafe { self.device.CreateFence(initial, D3D12_FENCE_FLAG_NONE) }? })
    }

    fn timeline_value(&self, t: &Timeline) -> u64 {
        unsafe { t.raw.GetCompletedValue() }
    }

    fn wait_timeline(&self, t: &Timeline, value: u64, timeout_ms: u32) -> Result<bool> {
        unsafe {
            if t.raw.GetCompletedValue() >= value {
                return Ok(true);
            }
            let event: HANDLE = CreateEventW(None, false, false, None)?;
            t.raw.SetEventOnCompletion(value, event)?;
            let r = WaitForSingleObject(event, timeout_ms);
            let _ = CloseHandle(event);
            Ok(r == WAIT_OBJECT_0 || t.raw.GetCompletedValue() >= value)
        }
    }

    fn signal_timeline(&self, t: &Timeline, value: u64) -> Result<()> {
        Ok(unsafe { t.raw.Signal(value) }?)
    }

    fn create_query_pool(&self, kind: QueryKind, count: u32) -> Result<QueryPool> {
        let desc = D3D12_QUERY_HEAP_DESC {
            Type: match kind {
                QueryKind::Timestamp => D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                QueryKind::Occlusion => D3D12_QUERY_HEAP_TYPE_OCCLUSION,
            },
            Count: count,
            NodeMask: 0,
        };
        let mut out: Option<ID3D12QueryHeap> = None;
        unsafe { self.device.CreateQueryHeap(&desc, &mut out) }?;
        Ok(QueryPool { raw: out.ok_or_else(|| anyhow!("no query heap"))?, kind })
    }

    fn create_list(&self, queue: QueueKind) -> Result<List> {
        unsafe {
            let ty = queue_type(queue);
            let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(ty)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(0, ty, &allocator, None)?;
            list.Close()?;
            Ok(List {
                allocator,
                list: list.cast()?,
                queue,
                root: self.root.clone(),
                rooted: [false; 2],
                heaps: None,
                bound: None,
                push: [0; ROOT_CONSTANTS as usize],
                pushed: 0,
                kind: KIND_COMPUTE,
                primitive_set: false,
                rate_image: false,
                signatures: &self.signatures,
                device: self.device.clone(),
            })
        }
    }

    fn submit(
        &self,
        queue: QueueKind,
        lists: &[&List],
        waits: &[(&Timeline, u64)],
        signals: &[(&Timeline, u64)],
    ) -> Result<()> {
        let q = &self.queues[queue as usize];
        unsafe {
            for (t, v) in waits {
                q.Wait(&t.raw, *v)?;
            }
            let raw: Vec<Option<ID3D12CommandList>> = lists.iter().map(|l| Some(l.list.cast().unwrap())).collect();
            q.ExecuteCommandLists(&raw);
            for (t, v) in signals {
                q.Signal(&t.raw, *v)?;
            }
        }
        Ok(())
    }

    fn texture_tiles(&self, desc: &TextureDesc) -> Option<TileShape> {
        let ok = match desc.dim {
            TextureDim::D2 => self.caps.sparse_textures.0,
            TextureDim::D3 => self.caps.sparse_textures.1,
            TextureDim::D1 => false,
        };
        if !ok {
            return None;
        }
        let mut probe: Option<ID3D12Resource> = None;
        unsafe {
            self.device
                .CreateReservedResource(&texture_desc(desc, true), D3D12_RESOURCE_STATE_COMMON, None, &mut probe)
                .ok()?;
        }
        let probe = probe?;
        let (tiles, packed, shape) = d3d12_tiling(&self.device, &probe);
        let per_layer = (tiles as u64 / layers(desc).max(1) as u64) * 65536;
        Some(TileShape {
            tile: [shape.WidthInTexels, shape.HeightInTexels, shape.DepthInTexels],
            tile_bytes: 65536,
            standard_mips: packed.NumStandardMips as u32,
            tail_offset: packed.StartTileIndexInOverallResource as u64 * 65536,
            tail_bytes: packed.NumTilesForPackedMips as u64 * 65536,
            tail_per_layer: packed.NumPackedMips > 0 && layers(desc) > 1,
            tail_stride: per_layer,
        })
    }

    fn bind_sparse_texture(
        &self,
        queue: QueueKind,
        texture: &Texture,
        binds: &[TextureSparseBind<'_, Heap>],
        tail: &[TailBind<'_, Heap>],
        waits: &[(&Timeline, u64)],
        signals: &[(&Timeline, u64)],
    ) -> Result<()> {
        const TILE: u64 = 65536;
        let shape = self.texture_tiles(&texture.desc).ok_or_else(|| anyhow!("texture is not reservable"))?;
        let q = &self.queues[queue as usize];
        let mips = texture.desc.mips;
        let map = |coord: D3D12_TILED_RESOURCE_COORDINATE, size: D3D12_TILE_REGION_SIZE, memory: Option<(&Heap, u64)>| unsafe {
            let n = size.NumTiles;
            match memory {
                Some((h, off)) => {
                    if off % TILE != 0 {
                        return Err(anyhow!("heap offset {off:#x} not on a 64 KiB tile"));
                    }
                    let flags = [D3D12_TILE_RANGE_FLAG_NONE];
                    let starts = [(off / TILE) as u32];
                    q.UpdateTileMappings(&texture.raw, 1, Some(&coord), Some(&size), &h.raw, 1, Some(flags.as_ptr()), Some(starts.as_ptr()), Some([n].as_ptr()), D3D12_TILE_MAPPING_FLAG_NONE);
                }
                None => {
                    let flags = [D3D12_TILE_RANGE_FLAG_NULL];
                    q.UpdateTileMappings(&texture.raw, 1, Some(&coord), Some(&size), None, 1, Some(flags.as_ptr()), None, Some([n].as_ptr()), D3D12_TILE_MAPPING_FLAG_NONE);
                }
            }
            Ok(())
        };
        unsafe {
            for (t, v) in waits {
                q.Wait(&t.raw, *v)?;
            }
        }
        for b in binds {
            let coord = D3D12_TILED_RESOURCE_COORDINATE { X: b.at[0], Y: b.at[1], Z: b.at[2], Subresource: b.mip + b.layer * mips };
            let size = D3D12_TILE_REGION_SIZE {
                NumTiles: b.size[0] * b.size[1] * b.size[2],
                UseBox: true.into(),
                Width: b.size[0],
                Height: b.size[1] as u16,
                Depth: b.size[2] as u16,
            };
            map(coord, size, b.memory)?;
        }
        for t in tail {
            if t.offset < shape.tail_offset || t.offset % TILE != 0 || t.size % TILE != 0 {
                bail!("tail bind {:#x}+{:#x} not in the packed tail on 64 KiB tiles", t.offset, t.size);
            }
            let rel = t.offset - shape.tail_offset;
            let (layer, within) = if shape.tail_per_layer && shape.tail_stride > 0 {
                (rel / shape.tail_stride, rel % shape.tail_stride)
            } else {
                (0, rel)
            };
            let coord = D3D12_TILED_RESOURCE_COORDINATE {
                X: (within / TILE) as u32,
                Y: 0,
                Z: 0,
                Subresource: shape.standard_mips + layer as u32 * mips,
            };
            let size = D3D12_TILE_REGION_SIZE { NumTiles: (t.size / TILE) as u32, UseBox: false.into(), Width: 0, Height: 0, Depth: 0 };
            map(coord, size, t.memory)?;
        }
        unsafe {
            for (t, v) in signals {
                q.Signal(&t.raw, *v)?;
            }
        }
        Ok(())
    }

    fn bind_sparse(
        &self,
        queue: QueueKind,
        buffer: &Buffer,
        binds: &[SparseBind<'_, Heap>],
        waits: &[(&Timeline, u64)],
        signals: &[(&Timeline, u64)],
    ) -> Result<()> {
        let q = &self.queues[queue as usize];
        const TILE: u64 = 65536;
        unsafe {
            for (t, v) in waits {
                q.Wait(&t.raw, *v)?;
            }
            for b in binds {
                if b.offset % TILE != 0 || b.size % TILE != 0 {
                    bail!("sparse bind {:#x}+{:#x} not on 64 KiB tiles", b.offset, b.size);
                }
                let tiles = (b.size / TILE) as u32;
                let start = D3D12_TILED_RESOURCE_COORDINATE { X: (b.offset / TILE) as u32, Y: 0, Z: 0, Subresource: 0 };
                let size = D3D12_TILE_REGION_SIZE { NumTiles: tiles, UseBox: false.into(), Width: 0, Height: 0, Depth: 0 };
                match b.memory {
                    Some((h, off)) => {
                        let flags = [D3D12_TILE_RANGE_FLAG_NONE];
                        let starts = [(off / TILE) as u32];
                        let counts = [tiles];
                        q.UpdateTileMappings(
                            &buffer.raw,
                            1,
                            Some(&start),
                            Some(&size),
                            &h.raw,
                            1,
                            Some(flags.as_ptr()),
                            Some(starts.as_ptr()),
                            Some(counts.as_ptr()),
                            D3D12_TILE_MAPPING_FLAG_NONE,
                        );
                    }
                    None => {
                        let flags = [D3D12_TILE_RANGE_FLAG_NULL];
                        let counts = [tiles];
                        q.UpdateTileMappings(
                            &buffer.raw,
                            1,
                            Some(&start),
                            Some(&size),
                            None,
                            1,
                            Some(flags.as_ptr()),
                            None,
                            Some(counts.as_ptr()),
                            D3D12_TILE_MAPPING_FLAG_NONE,
                        );
                    }
                }
            }
            for (t, v) in signals {
                q.Signal(&t.raw, *v)?;
            }
        }
        Ok(())
    }

    fn reset_queries_host(&self, _pool: &QueryPool, _first: u32, _count: u32) {}

    fn calibrate(&self, queue: QueueKind) -> Option<(u64, u64)> {
        let mut gpu = 0u64;
        let mut cpu = 0u64;
        unsafe { self.queues[queue as usize].GetClockCalibration(&mut gpu, &mut cpu) }.ok()?;
        // vkd3d-proton without calibrated timestamps answers zeros.
        (gpu != 0).then_some((gpu, cpu))
    }

    fn memory_budget(&self) -> Option<MemoryBudget> {
        let a = self.adapter.as_ref()?;
        let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        unsafe {
            a.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local).ok()?;
            a.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared).ok()?;
        }
        Some(MemoryBudget {
            local_budget: local.Budget,
            local_usage: local.CurrentUsage,
            shared_budget: shared.Budget,
            shared_usage: shared.CurrentUsage,
        })
    }

    fn set_heap_residency(&self, heap: &Heap, residency: Residency) {
        set_priority(&self.device, &heap.raw.cast::<ID3D12Pageable>().expect("pageable"), residency);
    }

    fn set_buffer_residency(&self, buffer: &Buffer, residency: Residency) {
        set_priority(&self.device, &buffer.raw.cast::<ID3D12Pageable>().expect("pageable"), residency);
    }

    fn wait_idle(&self) -> Result<()> {
        let mut v = self.idle_value.lock().unwrap();
        for q in &self.queues {
            *v += 1;
            unsafe { q.Signal(&self.idle, *v) }?;
        }
        let t = Timeline { raw: self.idle.clone() };
        if !self.wait_timeline(&t, *v, 60_000)? {
            bail!("device not idle after 60 s");
        }
        Ok(())
    }
}

fn set_priority(device: &ID3D12Device, object: &ID3D12Pageable, residency: Residency) {
    let p = match residency {
        Residency::Low => D3D12_RESIDENCY_PRIORITY_LOW,
        Residency::Normal => D3D12_RESIDENCY_PRIORITY_NORMAL,
        Residency::Elevated => D3D12_RESIDENCY_PRIORITY_HIGH,
        Residency::Critical => D3D12_RESIDENCY_PRIORITY_MAXIMUM,
    };
    if let Ok(d1) = device.cast::<ID3D12Device1>() {
        let _ = unsafe { d1.SetResidencyPriority(1, &Some(object.clone()), &p) };
    }
}

impl Texture {
    /// The render target or depth view of one mip of `v` (layers `v.layer..`).
    fn target(&self, device: &ID3D12Device, v: &TextureView<'_, D3d12Device>, read_only: bool) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let d = &self.desc;
        let depth = d.format.is_depth();
        let format = if depth { dxgi(d.format) } else { dxgi(v.format.unwrap_or(d.format)) };
        let mip = v.mip.min(d.mips - 1);
        let (layer, layers) = view_layers(v, mip);
        let key = (format.0, mip, layer, layers, read_only);
        let mut t = self.targets.lock().unwrap();
        if let Some((_, h)) = t.get(&key) {
            return *h;
        }
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: if depth { D3D12_DESCRIPTOR_HEAP_TYPE_DSV } else { D3D12_DESCRIPTOR_HEAP_TYPE_RTV },
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc) }.expect("target view heap");
        let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        let ms = d.samples > 1;
        unsafe {
            if depth {
                let mut dd = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: format, ..Default::default() };
                if read_only {
                    dd.Flags = D3D12_DSV_FLAG_READ_ONLY_DEPTH;
                    if d.format.has_stencil() {
                        dd.Flags |= D3D12_DSV_FLAG_READ_ONLY_STENCIL;
                    }
                }
                if ms {
                    dd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY;
                    dd.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_DSV { FirstArraySlice: layer, ArraySize: layers };
                } else if d.depth_or_layers > 1 {
                    dd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
                    dd.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_DSV { MipSlice: mip, FirstArraySlice: layer, ArraySize: layers };
                } else {
                    dd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
                    dd.Anonymous.Texture2D = D3D12_TEX2D_DSV { MipSlice: mip };
                }
                device.CreateDepthStencilView(&self.raw, Some(&dd), at);
            } else {
                let mut rd = D3D12_RENDER_TARGET_VIEW_DESC { Format: format, ..Default::default() };
                match (d.dim, d.depth_or_layers) {
                    _ if ms => {
                        rd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
                        rd.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_RTV { FirstArraySlice: layer, ArraySize: layers };
                    }
                    (TextureDim::D3, _) => {
                        rd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                        rd.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: mip, FirstWSlice: layer, WSize: layers };
                    }
                    (TextureDim::D1, _) => {
                        rd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                        rd.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: layer, ArraySize: layers };
                    }
                    (TextureDim::D2, 1) => {
                        rd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
                        rd.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 };
                    }
                    (TextureDim::D2, _) => {
                        rd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                        rd.Anonymous.Texture2DArray =
                            D3D12_TEX2D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: layer, ArraySize: layers, PlaneSlice: 0 };
                    }
                }
                device.CreateRenderTargetView(&self.raw, Some(&rd), at);
            }
        }
        t.insert(key, (heap, at));
        at
    }

    /// The shader-visible and CPU-only heaps holding the UAV of `v` that
    /// ClearUnorderedAccessView* takes.
    fn clear_uav(&self, device: &ID3D12Device, v: &TextureView<'_, D3d12Device>) -> (ID3D12DescriptorHeap, ID3D12DescriptorHeap) {
        let ud = uav_desc(v);
        let mip = v.mip.min(self.desc.mips - 1);
        let (layer, layers) = view_layers(v, mip);
        let key = (ud.Format.0, mip, layer, layers);
        let mut c = self.clears.lock().unwrap();
        if let Some(h) = c.get(&key) {
            return h.clone();
        }
        let make = |flags| {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1, Flags: flags, NodeMask: 0 };
            let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc) }.expect("clear view heap");
            unsafe { device.CreateUnorderedAccessView(&self.raw, None, Some(&ud), heap.GetCPUDescriptorHandleForHeapStart()) };
            heap
        };
        let h = (make(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE), make(D3D12_DESCRIPTOR_HEAP_FLAG_NONE));
        c.insert(key, h.clone());
        h
    }
}

impl List {
    /// What accesses this list's queue type allows.
    fn allowed(&self) -> Access {
        match self.queue {
            QueueKind::Graphics => Access(u32::MAX),
            QueueKind::Compute => Access(
                Access::COMMON.0
                    | Access::CONSTANT_BUFFER.0
                    | Access::UNORDERED_ACCESS.0
                    | Access::SHADER_RESOURCE.0
                    | Access::INDIRECT_ARGUMENT.0
                    | Access::COPY_DEST.0
                    | Access::COPY_SOURCE.0,
            ),
            QueueKind::Copy => Access(Access::COMMON.0 | Access::COPY_DEST.0 | Access::COPY_SOURCE.0),
        }
    }

    fn sync_for(&self, s: Stage) -> D3D12_BARRIER_SYNC {
        match self.queue {
            QueueKind::Graphics => sync(s),
            QueueKind::Compute => {
                let keep = Stage(s.0 & (Stage::ALL.0 | Stage::COMPUTE_SHADING.0 | Stage::COPY.0 | Stage::EXECUTE_INDIRECT.0 | Stage::ALL_SHADING.0));
                if keep.is_empty() && !s.is_empty() { D3D12_BARRIER_SYNC_ALL } else { sync(keep) }
            }
            QueueKind::Copy => {
                if s.is_empty() { D3D12_BARRIER_SYNC_NONE } else { D3D12_BARRIER_SYNC_ALL }
            }
        }
    }

    fn root_for(&mut self, kind: usize) {
        if self.rooted[kind] {
            return;
        }
        self.rooted[kind] = true;
        unsafe {
            if kind == KIND_GRAPHICS {
                self.list.SetGraphicsRootSignature(&self.root);
                if self.pushed > 0 {
                    self.list.SetGraphicsRoot32BitConstants(0, self.pushed, self.push.as_ptr().cast(), 0);
                }
                if let Some((r, s)) = self.heaps {
                    self.list.SetGraphicsRootDescriptorTable(1, r);
                    self.list.SetGraphicsRootDescriptorTable(2, s);
                }
            } else {
                self.list.SetComputeRootSignature(&self.root);
                if self.pushed > 0 {
                    self.list.SetComputeRoot32BitConstants(0, self.pushed, self.push.as_ptr().cast(), 0);
                }
                if let Some((r, s)) = self.heaps {
                    self.list.SetComputeRootDescriptorTable(1, r);
                    self.list.SetComputeRootDescriptorTable(2, s);
                }
            }
        }
    }

    fn sig(&self, kind: u8, stride: u32) -> ID3D12CommandSignature {
        signature(&self.device, unsafe { &*self.signatures }, kind, stride).expect("command signature")
    }

    fn indirect(&mut self, kind: u8, args: &Buffer, offset: u64, max: u32, stride: u32, count: Option<IndirectCount<'_, D3d12Device>>) {
        let sig = self.sig(kind, stride);
        unsafe {
            match count {
                Some(c) => self.list.ExecuteIndirect(&sig, max, &args.raw, offset, &c.buffer.raw, c.offset),
                None => self.list.ExecuteIndirect(&sig, max, &args.raw, offset, None, 0),
            }
        }
    }
}

fn texture_location(t: &Texture, mip: u32, layer: u32, plane: u8) -> D3D12_TEXTURE_COPY_LOCATION {
    let layer = if t.desc.dim == TextureDim::D3 { 0 } else { layer };
    let index = subresource(&t.desc, mip, layer) + u32::from(plane) * t.desc.mips * layers(&t.desc);
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: borrow(&t.raw),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
    }
}

/// A copy footprint's format: a depth-stencil texture's planes copy as R32
/// and R8 typeless (what GetCopyableFootprints gives for them).
fn footprint_format(t: &Texture, plane: u8) -> DXGI_FORMAT {
    match (t.desc.format.has_stencil(), plane) {
        (true, 0) => DXGI_FORMAT_R32_TYPELESS,
        (true, _) => DXGI_FORMAT_R8_TYPELESS,
        _ => dxgi(t.desc.format),
    }
}

fn buffer_location(b: &Buffer, t: &Texture, layout: BufferLayout, region: TexRegion) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: borrow(&b.raw),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: layout.offset,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: footprint_format(t, region.plane),
                    // Whole blocks: a block-compressed mip's edge may be part of one.
                    Width: region.width.div_ceil(t.desc.format.block()) * t.desc.format.block(),
                    Height: region.height.div_ceil(t.desc.format.block()) * t.desc.format.block(),
                    Depth: region.depth,
                    RowPitch: layout.row_pitch,
                },
            },
        },
    }
}

fn region_box(r: TexRegion) -> D3D12_BOX {
    D3D12_BOX { left: r.x, top: r.y, front: r.z, right: r.x + r.width, bottom: r.y + r.height, back: r.z + r.depth }
}

impl CommandList<D3d12Device> for List {
    fn begin(&mut self) -> Result<()> {
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
        }
        self.rooted = [false; 2];
        self.heaps = None;
        self.pushed = 0;
        self.primitive_set = false;
        self.rate_image = false;
        Ok(())
    }

    fn end(&mut self) -> Result<()> {
        Ok(unsafe { self.list.Close() }?)
    }

    fn barriers(
        &mut self,
        globals: &[GlobalBarrier],
        buffers: &[BufferBarrier<'_, D3d12Device>],
        textures: &[TextureBarrier<'_, D3d12Device>],
    ) {
        let allowed = self.allowed();
        let g: Vec<D3D12_GLOBAL_BARRIER> = globals
            .iter()
            .map(|b| D3D12_GLOBAL_BARRIER {
                SyncBefore: self.sync_for(b.sync_before),
                SyncAfter: self.sync_for(b.sync_after),
                AccessBefore: access(b.access_before, allowed),
                AccessAfter: access(b.access_after, allowed),
            })
            .collect();
        let bb: Vec<D3D12_BUFFER_BARRIER> = buffers
            .iter()
            .map(|b| D3D12_BUFFER_BARRIER {
                SyncBefore: self.sync_for(b.sync_before),
                SyncAfter: self.sync_for(b.sync_after),
                AccessBefore: access(b.access_before, allowed),
                AccessAfter: access(b.access_after, allowed),
                pResource: borrow(&b.buffer.raw),
                Offset: 0,
                Size: u64::MAX,
            })
            .collect();
        let tb: Vec<D3D12_TEXTURE_BARRIER> = textures
            .iter()
            .map(|b| {
                let d = &b.texture.desc;
                let all = b.range.mip == 0 && b.range.layer == 0 && b.range.mips == u32::MAX && b.range.layers == u32::MAX;
                let subresources = if all {
                    D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: u32::MAX, ..Default::default() }
                } else {
                    D3D12_BARRIER_SUBRESOURCE_RANGE {
                        IndexOrFirstMipLevel: b.range.mip,
                        NumMipLevels: b.range.mips.min(d.mips - b.range.mip),
                        FirstArraySlice: b.range.layer,
                        NumArraySlices: b.range.layers.min(layers(d) - b.range.layer),
                        FirstPlane: 0,
                        NumPlanes: if d.format.has_stencil() { 2 } else { 1 },
                    }
                };
                D3D12_TEXTURE_BARRIER {
                    SyncBefore: self.sync_for(b.sync_before),
                    SyncAfter: self.sync_for(b.sync_after),
                    AccessBefore: if b.discard || b.layout_before == Layout::Undefined {
                        D3D12_BARRIER_ACCESS_NO_ACCESS
                    } else {
                        access(b.access_before, allowed)
                    },
                    AccessAfter: access(b.access_after, allowed),
                    LayoutBefore: if b.discard { D3D12_BARRIER_LAYOUT_UNDEFINED } else { layout(b.layout_before) },
                    LayoutAfter: layout(b.layout_after),
                    pResource: borrow(&b.texture.raw),
                    Subresources: subresources,
                    Flags: if b.discard { D3D12_TEXTURE_BARRIER_FLAG_DISCARD } else { D3D12_TEXTURE_BARRIER_FLAGS(0) },
                }
            })
            .collect();
        let mut groups = Vec::with_capacity(3);
        if !g.is_empty() {
            groups.push(D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: g.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: g.as_ptr() },
            });
        }
        if !bb.is_empty() {
            groups.push(D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: bb.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: bb.as_ptr() },
            });
        }
        if !tb.is_empty() {
            groups.push(D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: tb.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: tb.as_ptr() },
            });
        }
        if !groups.is_empty() {
            unsafe { self.list.Barrier(&groups) };
        }
    }

    fn copy_buffer(&mut self, src: &Buffer, src_offset: u64, dst: &Buffer, dst_offset: u64, size: u64) {
        unsafe { self.list.CopyBufferRegion(&dst.raw, dst_offset, &src.raw, src_offset, size) };
    }

    fn copy_buffer_to_texture(&mut self, src: &Buffer, layout: BufferLayout, dst: &Texture, region: TexRegion) {
        let to = texture_location(dst, region.mip, region.layer, region.plane);
        let from = buffer_location(src, dst, layout, region);
        let bx = D3D12_BOX { left: 0, top: 0, front: 0, right: region.width, bottom: region.height, back: region.depth };
        unsafe { self.list.CopyTextureRegion(&to, region.x, region.y, region.z, &from, Some(&bx)) };
    }

    fn copy_texture_to_buffer(&mut self, src: &Texture, region: TexRegion, dst: &Buffer, layout: BufferLayout) {
        let from = texture_location(src, region.mip, region.layer, region.plane);
        let to = buffer_location(dst, src, layout, region);
        let bx = region_box(region);
        unsafe { self.list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&bx)) };
    }

    fn copy_texture(&mut self, src: &Texture, region: TexRegion, dst: &Texture, dst_region: TexRegion) {
        let from = texture_location(src, region.mip, region.layer, region.plane);
        let to = texture_location(dst, dst_region.mip, dst_region.layer, dst_region.plane);
        let bx = region_box(region);
        unsafe { self.list.CopyTextureRegion(&to, dst_region.x, dst_region.y, dst_region.z, &from, Some(&bx)) };
    }

    fn set_descriptor_heaps(&mut self, resources: &DescriptorHeap, samplers: &DescriptorHeap) {
        unsafe { self.list.SetDescriptorHeaps(&[Some(resources.raw.clone()), Some(samplers.raw.clone())]) };
        self.heaps = Some((resources.gpu, samplers.gpu));
        self.bound = Some((resources.raw.clone(), samplers.raw.clone()));
        unsafe {
            if self.rooted[KIND_GRAPHICS] {
                self.list.SetGraphicsRootDescriptorTable(1, resources.gpu);
                self.list.SetGraphicsRootDescriptorTable(2, samplers.gpu);
            }
            if self.rooted[KIND_COMPUTE] {
                self.list.SetComputeRootDescriptorTable(1, resources.gpu);
                self.list.SetComputeRootDescriptorTable(2, samplers.gpu);
            }
        }
    }

    fn set_pipeline(&mut self, p: &Pipeline) {
        self.kind = p.kind;
        self.root_for(p.kind);
        unsafe {
            self.list.SetPipelineState(&p.raw);
            if p.kind == KIND_GRAPHICS && !self.primitive_set {
                self.list.IASetPrimitiveTopology(p.topology);
            }
        }
    }

    fn push(&mut self, offset: u32, data: &[u32]) {
        let at = (offset / 4) as usize;
        self.push[at..at + data.len()].copy_from_slice(data);
        self.pushed = self.pushed.max((at + data.len()) as u32);
        unsafe {
            if self.rooted[KIND_GRAPHICS] {
                self.list.SetGraphicsRoot32BitConstants(0, data.len() as u32, data.as_ptr().cast(), at as u32);
            }
            if self.rooted[KIND_COMPUTE] {
                self.list.SetComputeRoot32BitConstants(0, data.len() as u32, data.as_ptr().cast(), at as u32);
            }
        }
    }

    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        unsafe { self.list.Dispatch(x, y, z) };
    }

    fn dispatch_indirect(&mut self, args: &Buffer, offset: u64) {
        self.indirect(2, args, offset, 1, 12, None);
    }

    fn clear_texture(&mut self, v: TextureView<'_, D3d12Device>, at: Layout, value: ClearValue, rects: &[Rect]) {
        let t = v.texture;
        let r: Vec<RECT> =
            rects.iter().map(|r| RECT { left: r.x, top: r.y, right: r.x + r.width as i32, bottom: r.y + r.height as i32 }).collect();
        let r = (!r.is_empty()).then_some(&r[..]);
        unsafe {
            match (at, value) {
                (_, ClearValue::DepthStencil(z, s)) => {
                    let mut flags = D3D12_CLEAR_FLAGS(0);
                    if z.is_some() {
                        flags |= D3D12_CLEAR_FLAG_DEPTH;
                    }
                    if s.is_some() && t.desc.format.has_stencil() {
                        flags |= D3D12_CLEAR_FLAG_STENCIL;
                    }
                    let h = t.target(&self.device, &v, false);
                    self.list.ClearDepthStencilView(h, flags, z.unwrap_or(0.0), s.unwrap_or(0), r);
                }
                (Layout::RenderTarget, ClearValue::Float(c)) => {
                    let h = t.target(&self.device, &v, false);
                    self.list.ClearRenderTargetView(h, &c, r);
                }
                (_, value) => {
                    // UAV clears take the view in a bound shader-visible heap:
                    // bind the view's own for the clear, then the list's again.
                    let (gpu_heap, cpu_heap) = t.clear_uav(&self.device, &v);
                    self.list.SetDescriptorHeaps(&[Some(gpu_heap.clone())]);
                    let (g, c) = (gpu_heap.GetGPUDescriptorHandleForHeapStart(), cpu_heap.GetCPUDescriptorHandleForHeapStart());
                    match value {
                        ClearValue::Uint(u) => self.list.ClearUnorderedAccessViewUint(g, c, &t.raw, &u, r.unwrap_or(&[])),
                        ClearValue::Float(f) => self.list.ClearUnorderedAccessViewFloat(g, c, &t.raw, &f, r.unwrap_or(&[])),
                        ClearValue::DepthStencil(..) => {}
                    }
                    if let Some((res, smp)) = self.bound.clone() {
                        self.list.SetDescriptorHeaps(&[Some(res), Some(smp)]);
                        if let Some((rg, sg)) = self.heaps {
                            if self.rooted[KIND_GRAPHICS] {
                                self.list.SetGraphicsRootDescriptorTable(1, rg);
                                self.list.SetGraphicsRootDescriptorTable(2, sg);
                            }
                            if self.rooted[KIND_COMPUTE] {
                                self.list.SetComputeRootDescriptorTable(1, rg);
                                self.list.SetComputeRootDescriptorTable(2, sg);
                            }
                        }
                    }
                }
            }
        }
    }

    fn resolve_texture(&mut self, src: TextureView<'_, D3d12Device>, dst: TextureView<'_, D3d12Device>, mode: ResolveMode, rect: Option<Rect>) {
        let (s, d) = (src.texture, dst.texture);
        let format = dxgi(src.format.unwrap_or(s.desc.format));
        let sub = |v: &TextureView<'_, D3d12Device>| subresource(&v.texture.desc, v.mip.min(v.texture.desc.mips - 1), v.layer);
        let mode = match mode {
            ResolveMode::Average => D3D12_RESOLVE_MODE_AVERAGE,
            ResolveMode::Min => D3D12_RESOLVE_MODE_MIN,
            ResolveMode::Max => D3D12_RESOLVE_MODE_MAX,
        };
        unsafe {
            match rect {
                None if mode == D3D12_RESOLVE_MODE_AVERAGE => self.list.ResolveSubresource(&d.raw, sub(&dst), &s.raw, sub(&src), format),
                _ => {
                    let w = (s.desc.width >> src.mip).max(1);
                    let h = (s.desc.height >> src.mip).max(1);
                    let r = rect.unwrap_or(Rect { x: 0, y: 0, width: w, height: h });
                    let mut rr = RECT { left: r.x, top: r.y, right: r.x + r.width as i32, bottom: r.y + r.height as i32 };
                    self.list.ResolveSubresourceRegion(&d.raw, sub(&dst), r.x as u32, r.y as u32, &s.raw, sub(&src), Some(&mut rr), format, mode);
                }
            }
        }
    }

    fn begin_render(&mut self, desc: &RenderDesc<'_, D3d12Device>) {
        let rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = desc.colors.iter().map(|c| c.view.texture.target(&self.device, &c.view, false)).collect();
        let dsv = desc.depth.as_ref().map(|d| d.view.texture.target(&self.device, &d.view, d.read_only));
        unsafe {
            self.list.OMSetRenderTargets(rtvs.len() as u32, Some(rtvs.as_ptr()), false, dsv.as_ref().map(|d| d as *const _));
            for (c, h) in desc.colors.iter().zip(&rtvs) {
                if let LoadOp::Clear(v) = c.load {
                    self.list.ClearRenderTargetView(*h, &v, None);
                }
            }
            if let (Some(d), Some(h)) = (desc.depth.as_ref(), dsv)
                && let DepthLoad::Clear(z, s) = d.load
            {
                let mut flags = D3D12_CLEAR_FLAG_DEPTH;
                if d.view.texture.desc.format.has_stencil() {
                    flags |= D3D12_CLEAR_FLAG_STENCIL;
                }
                self.list.ClearDepthStencilView(h, flags, z, s, None);
            }
            if let Some(t) = desc.shading_rate_image {
                self.list.RSSetShadingRateImage(&t.raw);
                self.rate_image = true;
            } else if self.rate_image {
                self.list.RSSetShadingRateImage(None);
                self.rate_image = false;
            }
        }
    }

    fn end_render(&mut self) {}

    fn set_viewport(&mut self, v: Viewport) {
        let vp = D3D12_VIEWPORT {
            TopLeftX: v.x,
            TopLeftY: v.y,
            Width: v.width,
            Height: v.height,
            MinDepth: v.min_depth,
            MaxDepth: v.max_depth,
        };
        unsafe { self.list.RSSetViewports(&[vp]) };
    }

    fn set_scissor(&mut self, r: Rect) {
        let rc = RECT { left: r.x, top: r.y, right: r.x + r.width as i32, bottom: r.y + r.height as i32 };
        unsafe { self.list.RSSetScissorRects(&[rc]) };
    }

    fn set_index_buffer(&mut self, b: &Buffer, offset: u64, f: IndexFormat) {
        let v = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: b.address + offset,
            SizeInBytes: (b.desc.size - offset) as u32,
            Format: match f {
                IndexFormat::U16 => DXGI_FORMAT_R16_UINT,
                IndexFormat::U32 => DXGI_FORMAT_R32_UINT,
            },
        };
        unsafe { self.list.IASetIndexBuffer(Some(&v)) };
    }

    fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        unsafe { self.list.DrawInstanced(vertices, instances, first_vertex, first_instance) };
    }

    fn draw_indexed(&mut self, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32) {
        unsafe { self.list.DrawIndexedInstanced(indices, instances, first_index, base_vertex, first_instance) };
    }

    fn draw_indirect(&mut self, args: &Buffer, offset: u64, count: u32) {
        self.indirect(0, args, offset, count, 16, None);
    }

    fn draw_indexed_indirect(&mut self, args: &Buffer, offset: u64, count: u32) {
        self.indirect(1, args, offset, count, 20, None);
    }

    fn draw_indirect_count(&mut self, args: &Buffer, offset: u64, max: u32, stride: u32, count: Option<IndirectCount<'_, D3d12Device>>) {
        self.indirect(0, args, offset, max, stride, count);
    }

    fn draw_indexed_indirect_count(
        &mut self,
        args: &Buffer,
        offset: u64,
        max: u32,
        stride: u32,
        count: Option<IndirectCount<'_, D3d12Device>>,
    ) {
        self.indirect(1, args, offset, max, stride, count);
    }

    fn draw_mesh(&mut self, x: u32, y: u32, z: u32) {
        unsafe { self.list.DispatchMesh(x, y, z) };
    }

    fn draw_mesh_indirect_count(
        &mut self,
        args: &Buffer,
        offset: u64,
        max: u32,
        stride: u32,
        count: Option<IndirectCount<'_, D3d12Device>>,
    ) {
        self.indirect(3, args, offset, max, stride, count);
    }

    fn set_vertex_buffers(&mut self, first: u32, views: &[VertexBuffer<'_, D3d12Device>]) {
        let v: Vec<D3D12_VERTEX_BUFFER_VIEW> = views
            .iter()
            .map(|b| D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: b.buffer.address + b.offset,
                SizeInBytes: b.size as u32,
                StrideInBytes: b.stride,
            })
            .collect();
        unsafe { self.list.IASetVertexBuffers(first, Some(&v)) };
    }

    fn set_primitive(&mut self, p: Primitive) {
        self.primitive_set = true;
        unsafe { self.list.IASetPrimitiveTopology(primitive(p)) };
    }

    fn set_stencil_ref(&mut self, reference: u32) {
        unsafe { self.list.OMSetStencilRef(reference) };
    }

    fn set_blend_factor(&mut self, factor: [f32; 4]) {
        unsafe { self.list.OMSetBlendFactor(Some(&factor)) };
    }

    fn set_depth_bounds(&mut self, min: f32, max: f32) {
        unsafe { self.list.OMSetDepthBounds(min, max) };
    }

    fn reset_queries(&mut self, _pool: &QueryPool, _first: u32, _count: u32) {}

    fn set_shading_rate(&mut self, rate: ShadingRate, combiners: [ShadingCombiner; 2]) {
        let c = combiners.map(|c| match c {
            ShadingCombiner::Passthrough => D3D12_SHADING_RATE_COMBINER_PASSTHROUGH,
            ShadingCombiner::Override => D3D12_SHADING_RATE_COMBINER_OVERRIDE,
            ShadingCombiner::Min => D3D12_SHADING_RATE_COMBINER_MIN,
            ShadingCombiner::Max => D3D12_SHADING_RATE_COMBINER_MAX,
            ShadingCombiner::Sum => D3D12_SHADING_RATE_COMBINER_SUM,
        });
        unsafe { self.list.RSSetShadingRate(D3D12_SHADING_RATE(rate.0 as i32), Some(c.as_ptr())) };
    }

    fn begin_query(&mut self, pool: &QueryPool, index: u32) {
        debug_assert_eq!(pool.kind, QueryKind::Occlusion);
        unsafe { self.list.BeginQuery(&pool.raw, D3D12_QUERY_TYPE_OCCLUSION, index) };
    }

    fn end_query(&mut self, pool: &QueryPool, index: u32) {
        unsafe { self.list.EndQuery(&pool.raw, D3D12_QUERY_TYPE_OCCLUSION, index) };
    }

    fn timestamp(&mut self, pool: &QueryPool, index: u32) {
        debug_assert_eq!(pool.kind, QueryKind::Timestamp);
        unsafe { self.list.EndQuery(&pool.raw, D3D12_QUERY_TYPE_TIMESTAMP, index) };
    }

    fn resolve_queries(&mut self, pool: &QueryPool, first: u32, count: u32, dst: &Buffer, offset: u64) {
        let ty = match pool.kind {
            QueryKind::Timestamp => D3D12_QUERY_TYPE_TIMESTAMP,
            QueryKind::Occlusion => D3D12_QUERY_TYPE_OCCLUSION,
        };
        unsafe { self.list.ResolveQueryData(&pool.raw, ty, first, count, &dst.raw, offset) };
    }

    fn begin_marker(&mut self, text: &str) {
        let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe { self.list.BeginEvent(1, Some(wide.as_ptr().cast()), (wide.len() * 2) as u32) };
    }

    fn end_marker(&mut self) {
        unsafe { self.list.EndEvent() };
    }
}

/// `GetResourceTiling` of a reserved resource: its tiles, packed mips and
/// standard tile shape.
fn d3d12_tiling(device: &ID3D12Device, resource: &ID3D12Resource) -> (u32, D3D12_PACKED_MIP_INFO, D3D12_TILE_SHAPE) {
    let mut tiles = 0u32;
    let mut packed = D3D12_PACKED_MIP_INFO::default();
    let mut shape = D3D12_TILE_SHAPE::default();
    let mut count = 0u32;
    unsafe {
        device.GetResourceTiling(resource, Some(&mut tiles), Some(&mut packed), Some(&mut shape), Some(&mut count), 0, std::ptr::null_mut());
    }
    (tiles, packed, shape)
}
