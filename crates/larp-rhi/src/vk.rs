//! The Vulkan backend: Vulkan 1.3 core (dynamic rendering, synchronization2,
//! timeline semaphores, buffer device address) plus VK_EXT_descriptor_buffer
//! for the bindless heaps.
//!
//! D3D12 conventions are kept where they reach the picture: the viewport is
//! flipped (negative height) so NDC +Y is up, front faces are clockwise
//! unless asked otherwise, depth is 0..1. Every buffer has a device address.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char};
use std::sync::{Arc, Mutex};

use anyhow::{Context, anyhow, bail};
use ash::vk;

use crate::*;

mod accel;
mod title;
pub use accel::{Accel, Probe};


/// Options for making the device. The extension lists are what Streamline
/// (`slGetFeatureRequirements`) or another layer asks for on top.
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Adapter index in enumeration order; the first discrete GPU otherwise.
    pub adapter: Option<usize>,
    pub validation: bool,
    pub instance_extensions: Vec<CString>,
    pub device_extensions: Vec<CString>,
    /// Slots of every resource heap and sampler heap (0: 65,536 and 2,048).
    /// The set layouts are made with exactly these counts, and every heap
    /// covers them all: drivers may read the whole binding range.
    pub resource_slots: u32,
    pub sampler_slots: u32,
    /// View and sampler slots of the title layout (V1-abi): 0 for none.
    pub title_slots: (u32, u32),
    /// Make buffers and memory replayable at the same device addresses
    /// (tapes of programs that keep device addresses in their data).
    pub capture_replay: bool,
}

struct QueueSlot {
    queue: vk::Queue,
    family: u32,
    flags: vk::QueueFlags,
    lock: Mutex<()>,
    /// A timeline every submission on the queue signals, so sparse binds
    /// (which Vulkan does not order against submissions) can be ordered
    /// on it, as D3D12 orders UpdateTileMappings (HOME-3124 H2).
    order: vk::Semaphore,
    /// The last value signalled on `order`, and binds later submissions must wait for.
    state: Mutex<(u64, Vec<(vk::Semaphore, u64)>)>,
}

impl QueueSlot {
    /// The next submission's ordering: what it waits for and the value it signals.
    fn next_submit(&self) -> (Vec<(vk::Semaphore, u64)>, u64) {
        let mut st = self.state.lock().unwrap();
        st.0 += 1;
        (std::mem::take(&mut st.1), st.0)
    }
    /// A bind ordered on this queue and run on `exec`: it waits for everything
    /// submitted here so far, and what is submitted here next waits for it.
    fn order_bind(&self, exec: &QueueSlot) -> ((vk::Semaphore, u64), (vk::Semaphore, u64)) {
        let wait = {
            let st = self.state.lock().unwrap();
            (self.order, st.0)
        };
        let signal = if std::ptr::eq(self, exec) {
            let mut st = self.state.lock().unwrap();
            st.0 += 1;
            (self.order, st.0)
        } else {
            let mut st = exec.state.lock().unwrap();
            st.0 += 1;
            (exec.order, st.0)
        };
        self.state.lock().unwrap().1.push(signal);
        (wait, signal)
    }
}

pub(crate) struct Inner {
    _entry: ash::Entry,
    instance: ash::Instance,
    pdev: vk::PhysicalDevice,
    device: ash::Device,
    db: ash::ext::descriptor_buffer::Device,
    debug: Option<ash::ext::debug_utils::Device>,
    /// VK_EXT_mesh_shader, enabled when the card has it.
    mesh: Option<ash::ext::mesh_shader::Device>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    /// VK_EXT_memory_budget enabled.
    budget: bool,
    /// VK_EXT_pageable_device_local_memory (with VK_EXT_memory_priority).
    pageable: Option<ash::ext::pageable_device_local_memory::Device>,
    queues: [Arc<QueueSlot>; 3],
    /// The distinct queue families in use: every resource is shared across
    /// them (CONCURRENT), so no ownership transfers are needed between kinds.
    families: Vec<u32>,
    set_layouts: [vk::DescriptorSetLayout; 4],
    layout: vk::PipelineLayout,
    /// Bytes of a sampled image, storage image, storage buffer and sampler descriptor.
    desc_sizes: [usize; 4],
    desc_align: u64,
    /// Slots per binding of the set layouts (resource, sampler).
    slots: [u32; 2],
    shader_stages: vk::ShaderStageFlags,
    capture_replay: bool,
    /// The title layout, when the device was asked for one.
    title: Option<title::Title>,
    /// What an empty slot holds, per set: a null descriptor (a point/clamp sampler for samplers).
    null_descriptors: [Vec<u8>; 4],
    /// Where each set's binding 0 starts in the set (sampled, storage image, storage buffer, sampler).
    binding_offsets: [u64; 4],
    buffer_type_bits: u32,
    texture_type_bits: u32,
    samplers: Mutex<HashMap<SamplerDesc, vk::Sampler>>,
    /// VK_KHR_acceleration_structure + VK_KHR_ray_query, when both are there.
    accel: Option<ash::khr::acceleration_structure::Device>,
    accel_scratch_align: u64,
    /// VK_KHR_fragment_shading_rate (pipeline + attachment rates), when the card has it.
    vrs: Option<ash::khr::fragment_shading_rate::Device>,
    /// Pixels per side of a shading-rate image texel (0 without the attachment).
    vrs_tile: u32,
    /// occlusionQueryPrecise is on: occlusion queries begin PRECISE.
    occlusion_precise: bool,
    /// vkGetCalibratedTimestamps (VK_KHR_ or VK_EXT_calibrated_timestamps) and the CPU
    /// time domain it pairs with the device's.
    calibrated: Option<(vk::PFN_vkGetCalibratedTimestampsKHR, vk::TimeDomainKHR)>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for (_, s) in self.samplers.lock().unwrap().drain() {
                self.device.destroy_sampler(s, None);
            }
            self.device.destroy_pipeline_layout(self.layout, None);
            for l in self.set_layouts {
                self.device.destroy_descriptor_set_layout(l, None);
            }
            let mut done: Vec<vk::Semaphore> = Vec::new();
            for q in &self.queues {
                if !done.contains(&q.order) {
                    done.push(q.order);
                    self.device.destroy_semaphore(q.order, None);
                }
            }
            if let Some(t) = self.title.take() {
                self.device.destroy_pipeline_layout(t.layout, None);
                self.device.destroy_descriptor_set_layout(t.set, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// A Vulkan device.
pub struct VkDevice {
    inner: Arc<Inner>,
    caps: Caps,
}

/// The raw handles, for code that must call Vulkan itself (Streamline).
pub struct Native {
    pub instance: vk::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: vk::Device,
    /// (family, queue) per `QueueKind`.
    pub queues: [(u32, vk::Queue); 3],
    pub get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
}

pub struct Buffer {
    inner: Arc<Inner>,
    raw: vk::Buffer,
    own: Option<vk::DeviceMemory>,
    mapped: *mut u8,
    address: u64,
    pub desc: BufferDesc,
}
unsafe impl Send for Buffer {}
unsafe impl std::marker::Sync for Buffer {}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.inner.device.destroy_buffer(self.raw, None);
            if let Some(m) = self.own {
                self.inner.device.free_memory(m, None);
            }
        }
    }
}

impl Buffer {
    pub fn raw(&self) -> vk::Buffer {
        self.raw
    }
}

/// What a view is for: the usage it is made with (VkImageViewUsageCreateInfo).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Role {
    Sampled,
    Storage,
    Target,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ViewKey {
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    swizzle: larp_vkfmt::table::Swizzle,
    ty: vk::ImageViewType,
    usage: vk::ImageUsageFlags,
    mip: u32,
    mips: u32,
    layer: u32,
    layers: u32,
}

pub struct Texture {
    inner: Arc<Inner>,
    raw: vk::Image,
    own: Option<vk::DeviceMemory>,
    pub desc: TextureDesc,
    views: Mutex<HashMap<ViewKey, vk::ImageView>>,
}

impl Drop for Texture {
    fn drop(&mut self) {
        unsafe {
            for (_, v) in self.views.lock().unwrap().drain() {
                self.inner.device.destroy_image_view(v, None);
            }
            self.inner.device.destroy_image(self.raw, None);
            if let Some(m) = self.own {
                self.inner.device.free_memory(m, None);
            }
        }
    }
}

impl Texture {
    pub fn raw(&self) -> vk::Image {
        self.raw
    }

    fn aspect(&self) -> vk::ImageAspectFlags {
        aspect_of(self.desc.format)
    }

    /// The view `v` names, for `role`.
    fn key(&self, v: &TextureView<'_, VkDevice>, role: Role) -> ViewKey {
        use larp_vkfmt::table::{Kind, Swizzle};
        let own = self.desc.format;
        let fmt = v.format.unwrap_or(own);
        let mip = v.mip.min(self.desc.mips - 1);
        let mips = if role == Role::Sampled { v.mips.min(self.desc.mips - mip) } else { 1 };
        let (format, aspect, swizzle) = if own.is_depth() {
            let stencil = v.plane == Plane::Stencil
                || matches!(fmt, Format::Dxgi(d) if matches!(larp_vkfmt::table::info(d), Some(i) if matches!(i.kind, Kind::StencilPlane)));
            let aspect = match (role, stencil, v.plane) {
                (_, true, _) => vk::ImageAspectFlags::STENCIL,
                (Role::Target, false, Plane::Color) => aspect_of(own),
                _ => vk::ImageAspectFlags::DEPTH,
            };
            let swizzle = if stencil && role != Role::Target { Swizzle::StencilInGreen } else { Swizzle::Identity };
            (format(own), aspect, swizzle)
        } else {
            let swizzle = match (role, fmt) {
                (Role::Sampled, Format::Dxgi(d)) => larp_vkfmt::table::info(d).map_or(Swizzle::Identity, |i| i.swizzle),
                _ => Swizzle::Identity,
            };
            (format(fmt), vk::ImageAspectFlags::COLOR, swizzle)
        };
        // Layers of the view's mip (a volume's W slices for targets).
        let (total, volume) = match self.desc.dim {
            TextureDim::D3 => ((self.desc.depth_or_layers >> mip).max(1), true),
            _ => (self.desc.depth_or_layers, false),
        };
        let layer = v.layer.min(total - 1);
        let cube = matches!(v.shape, ViewShape::Cube | ViewShape::CubeArray);
        let layers = if cube { v.layers.saturating_mul(6) } else { v.layers }.min(total - layer);
        use vk::ImageViewType as T;
        let (ty, layer, layers) = match (v.shape, self.desc.dim) {
            (ViewShape::Auto, TextureDim::D3) if role == Role::Target => (T::TYPE_2D_ARRAY, layer, layers),
            (ViewShape::Auto, TextureDim::D3) => (T::TYPE_3D, 0, 1),
            (ViewShape::Auto, TextureDim::D2) if layers == 1 => (T::TYPE_2D, layer, 1),
            (ViewShape::Auto, TextureDim::D2) => (T::TYPE_2D_ARRAY, layer, layers),
            (ViewShape::Auto, TextureDim::D1) if layers == 1 => (T::TYPE_1D, layer, 1),
            (ViewShape::Auto, TextureDim::D1) => (T::TYPE_1D_ARRAY, layer, layers),
            (ViewShape::D1, _) => (T::TYPE_1D, layer, 1),
            (ViewShape::D1Array, _) => (T::TYPE_1D_ARRAY, layer, layers),
            (ViewShape::D2, _) => (T::TYPE_2D, layer, 1),
            (ViewShape::D2Array, _) => (T::TYPE_2D_ARRAY, layer, layers),
            (ViewShape::D3, _) if !volume => (T::TYPE_2D_ARRAY, layer, layers),
            (ViewShape::D3, _) => (T::TYPE_3D, 0, 1),
            (ViewShape::Cube, _) => (T::CUBE, layer, 6),
            (ViewShape::CubeArray, _) => (T::CUBE_ARRAY, layer, layers),
        };
        let usage = match role {
            Role::Sampled => vk::ImageUsageFlags::SAMPLED,
            Role::Storage => vk::ImageUsageFlags::STORAGE,
            Role::Target if own.is_depth() => vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            Role::Target => vk::ImageUsageFlags::COLOR_ATTACHMENT,
        };
        ViewKey { format, aspect, swizzle, ty, usage, mip, mips, layer, layers }
    }

    fn view(&self, key: ViewKey) -> vk::ImageView {
        let mut views = self.views.lock().unwrap();
        if let Some(v) = views.get(&key) {
            return *v;
        }
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(key.usage);
        let info = vk::ImageViewCreateInfo::default()
            .image(self.raw)
            .view_type(key.ty)
            .format(key.format)
            .components(key.swizzle.mapping())
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: key.aspect,
                base_mip_level: key.mip,
                level_count: key.mips,
                base_array_layer: key.layer,
                layer_count: key.layers,
            })
            .push_next(&mut usage);
        let v = unsafe { self.inner.device.create_image_view(&info, None) }.expect("vkCreateImageView");
        views.insert(key, v);
        v
    }

}

pub struct Heap {
    inner: Arc<Inner>,
    memory: vk::DeviceMemory,
    /// The whole heap, mapped once for its life (mapped kinds): a
    /// VkDeviceMemory may be mapped only once at a time, so the buffers
    /// placed in it point into this mapping.
    mapped: *mut u8,
    pub desc: HeapDesc,
}
unsafe impl Send for Heap {}
unsafe impl std::marker::Sync for Heap {}

impl Drop for Heap {
    fn drop(&mut self) {
        unsafe { self.inner.device.free_memory(self.memory, None) }
    }
}

pub struct Timeline {
    inner: Arc<Inner>,
    raw: vk::Semaphore,
}

impl Drop for Timeline {
    fn drop(&mut self) {
        unsafe { self.inner.device.destroy_semaphore(self.raw, None) }
    }
}

impl Timeline {
    pub fn raw(&self) -> vk::Semaphore {
        self.raw
    }
}

pub struct Pipeline {
    inner: Arc<Inner>,
    raw: vk::Pipeline,
    point: vk::PipelineBindPoint,
    /// A title pipeline's own layout and its embedded static samplers' set
    /// (set 1), bound with the pipeline.
    owned: Option<(vk::PipelineLayout, vk::DescriptorSetLayout)>,
    /// The topology a graphics pipeline was made for: set on bind while the
    /// list has had no `set_primitive` (the topology is dynamic state).
    topology: vk::PrimitiveTopology,
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe {
            self.inner.device.destroy_pipeline(self.raw, None);
            if let Some((layout, set)) = self.owned.take() {
                self.inner.device.destroy_pipeline_layout(layout, None);
                self.inner.device.destroy_descriptor_set_layout(set, None);
            }
        }
    }
}

pub struct DescriptorHeap {
    buffer: Buffer,
    kind: DescriptorHeapKind,
    slots: u32,
    /// Byte offset of each region (sampled, storage image, storage buffer).
    regions: [u64; 3],
}

pub struct QueryPool {
    inner: Arc<Inner>,
    raw: vk::QueryPool,
    kind: QueryKind,
}

impl Drop for QueryPool {
    fn drop(&mut self) {
        unsafe { self.inner.device.destroy_query_pool(self.raw, None) }
    }
}

pub struct List {
    inner: Arc<Inner>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    graphics: bool,
    point: vk::PipelineBindPoint,
    /// `set_primitive` was called since `begin`.
    primitive_set: bool,
    /// Query pools of compacted sizes recorded on this list (freed at the next begin).
    accel_queries: Vec<vk::QueryPool>,
}
unsafe impl Send for List {}

impl Drop for List {
    fn drop(&mut self) {
        self.free_accel_queries();
        unsafe { self.inner.device.destroy_command_pool(self.pool, None) }
    }
}

impl List {
    pub fn raw(&self) -> vk::CommandBuffer {
        self.cmd
    }
}

fn aspect_of(f: Format) -> vk::ImageAspectFlags {
    if f.has_stencil() {
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    } else if f.is_depth() {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

pub fn format(f: Format) -> vk::Format {
    match f {
        Format::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        Format::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        Format::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
        Format::Rgb10A2Unorm => vk::Format::A2B10G10R10_UNORM_PACK32,
        Format::Rg11B10Float => vk::Format::B10G11R11_UFLOAT_PACK32,
        Format::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        Format::Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
        Format::R32Float => vk::Format::R32_SFLOAT,
        Format::R32Uint => vk::Format::R32_UINT,
        Format::R16Float => vk::Format::R16_SFLOAT,
        Format::Rg16Float => vk::Format::R16G16_SFLOAT,
        Format::R8Unorm => vk::Format::R8_UNORM,
        Format::R8Uint => vk::Format::R8_UINT,
        Format::D32Float => vk::Format::D32_SFLOAT,
        Format::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
        Format::D32FloatS8Uint => vk::Format::D32_SFLOAT_S8_UINT,
        Format::Dxgi(d) => larp_vkfmt::table::info(d).map_or(vk::Format::UNDEFINED, |i| i.vk),
    }
}

fn stages(s: Stage, graphics: bool) -> vk::PipelineStageFlags2 {
    use vk::PipelineStageFlags2 as P;
    if s.is_empty() {
        return P::NONE;
    }
    if s.contains(Stage::ALL) {
        return P::ALL_COMMANDS;
    }
    let mut f = P::NONE;
    let g = |f: &mut P, bits: P| {
        if graphics {
            *f |= bits
        }
    };
    if s.contains(Stage::DRAW) {
        g(&mut f, P::ALL_GRAPHICS);
    }
    if s.contains(Stage::INDEX_INPUT) {
        g(&mut f, P::INDEX_INPUT);
    }
    if s.contains(Stage::VERTEX_SHADING) {
        g(&mut f, P::PRE_RASTERIZATION_SHADERS);
    }
    if s.contains(Stage::PIXEL_SHADING) {
        g(&mut f, P::FRAGMENT_SHADER);
    }
    if s.contains(Stage::DEPTH_STENCIL) {
        g(&mut f, P::EARLY_FRAGMENT_TESTS | P::LATE_FRAGMENT_TESTS);
    }
    if s.contains(Stage::RENDER_TARGET) {
        g(&mut f, P::COLOR_ATTACHMENT_OUTPUT);
    }
    if s.contains(Stage::COMPUTE_SHADING) {
        f |= P::COMPUTE_SHADER;
    }
    if s.contains(Stage::COPY) {
        f |= P::ALL_TRANSFER;
    }
    if s.contains(Stage::EXECUTE_INDIRECT) {
        f |= P::DRAW_INDIRECT;
    }
    if s.contains(Stage::SHADING_RATE) {
        g(&mut f, P::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR);
    }
    if s.contains(Stage::ALL_SHADING) {
        f |= P::COMPUTE_SHADER;
        g(&mut f, P::PRE_RASTERIZATION_SHADERS | P::FRAGMENT_SHADER);
    }
    if f == P::NONE { P::ALL_COMMANDS } else { f }
}

fn access(a: Access) -> vk::AccessFlags2 {
    use vk::AccessFlags2 as A;
    let mut f = A::NONE;
    let map = [
        (Access::COMMON, A::MEMORY_READ | A::MEMORY_WRITE),
        (Access::VERTEX_BUFFER, A::VERTEX_ATTRIBUTE_READ),
        (Access::CONSTANT_BUFFER, A::UNIFORM_READ),
        (Access::INDEX_BUFFER, A::INDEX_READ),
        (Access::RENDER_TARGET, A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE),
        (Access::UNORDERED_ACCESS, A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE),
        (Access::DEPTH_WRITE, A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE),
        (Access::DEPTH_READ, A::DEPTH_STENCIL_ATTACHMENT_READ),
        (Access::SHADER_RESOURCE, A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ),
        (Access::INDIRECT_ARGUMENT, A::INDIRECT_COMMAND_READ),
        (Access::COPY_DEST, A::TRANSFER_WRITE),
        (Access::COPY_SOURCE, A::TRANSFER_READ),
        (Access::SHADING_RATE_SOURCE, A::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR),
    ];
    for (k, v) in map {
        if a.contains(k) {
            f |= v;
        }
    }
    f
}

fn layout(l: Layout) -> vk::ImageLayout {
    match l {
        Layout::Undefined => vk::ImageLayout::UNDEFINED,
        Layout::Common | Layout::UnorderedAccess => vk::ImageLayout::GENERAL,
        Layout::RenderTarget | Layout::DepthWrite => vk::ImageLayout::ATTACHMENT_OPTIMAL,
        Layout::DepthRead | Layout::ShaderResource => vk::ImageLayout::READ_ONLY_OPTIMAL,
        Layout::CopySource => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        Layout::CopyDest => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        Layout::Present => vk::ImageLayout::PRESENT_SRC_KHR,
        Layout::ShadingRate => vk::ImageLayout::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
    }
}

fn compare(c: Compare) -> vk::CompareOp {
    match c {
        Compare::Never => vk::CompareOp::NEVER,
        Compare::Less => vk::CompareOp::LESS,
        Compare::Equal => vk::CompareOp::EQUAL,
        Compare::LessEqual => vk::CompareOp::LESS_OR_EQUAL,
        Compare::Greater => vk::CompareOp::GREATER,
        Compare::NotEqual => vk::CompareOp::NOT_EQUAL,
        Compare::GreaterEqual => vk::CompareOp::GREATER_OR_EQUAL,
        Compare::Always => vk::CompareOp::ALWAYS,
    }
}

fn blend_factor(b: BlendFactor) -> vk::BlendFactor {
    match b {
        BlendFactor::Zero => vk::BlendFactor::ZERO,
        BlendFactor::One => vk::BlendFactor::ONE,
        BlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        BlendFactor::InvSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstAlpha => vk::BlendFactor::DST_ALPHA,
        BlendFactor::InvDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        BlendFactor::SrcColor => vk::BlendFactor::SRC_COLOR,
        BlendFactor::InvSrcColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
    }
}

fn blend_op(b: BlendOp) -> vk::BlendOp {
    match b {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::RevSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
    }
}

impl Inner {
    /// Fills a new buffer with zeros on the graphics queue and waits.
    fn zero_buffer(&self, buffer: vk::Buffer, size: u64) -> Result<()> {
        let slot = &self.queues[QueueKind::Graphics as usize];
        let d = &self.device;
        unsafe {
            let pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(slot.family).flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
            )?[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            d.cmd_fill_buffer(cmd, buffer, 0, vk::WHOLE_SIZE, 0);
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b));
            d.end_command_buffer(cmd)?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let r = {
                let _g = slot.lock.lock().unwrap();
                d.queue_submit2(slot.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cmds)], fence)
            };
            let w = r.and_then(|()| d.wait_for_fences(&[fence], true, u64::MAX));
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            w.with_context(|| format!("zeroing a {size}-byte buffer"))?;
        }
        Ok(())
    }

    fn share_buffer<'a>(&'a self, info: vk::BufferCreateInfo<'a>) -> vk::BufferCreateInfo<'a> {
        if self.families.len() > 1 {
            info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.families)
        } else {
            info
        }
    }

    fn share_image<'a>(&'a self, info: vk::ImageCreateInfo<'a>) -> vk::ImageCreateInfo<'a> {
        if self.families.len() > 1 {
            info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.families)
        } else {
            info
        }
    }

    /// VK_EXT_pageable_device_local_memory priority for D3D12's tiers
    /// (LOW 0x5000_0000, NORMAL 0x7800_0000, midpoint 0x9000_0000, HIGH
    /// 0xA001_0000 out of the u32 range), so the order and spacing match.
    fn set_priority(&self, memory: vk::DeviceMemory, residency: Residency) {
        let Some(p) = &self.pageable else { return };
        let v = match residency {
            Residency::Low => 0x5000_0000u32,
            Residency::Normal => 0x7800_0000,
            Residency::Elevated => 0x9000_0000,
            Residency::Critical => 0xA001_0000,
        } as f32
            / u32::MAX as f32;
        unsafe { (p.fp().set_device_memory_priority_ext)(p.device(), memory, v) };
    }

    /// The image a texture is made as (`larp_vkfmt::image`): the title's
    /// DXGI formats, castable formats as a MUTABLE_FORMAT list, the UINT twin
    /// exact UAV clears go through, EXTENDED_USAGE where a view format has a
    /// usage the image's own lacks.
    fn plan(&self, desc: &TextureDesc) -> Result<larp_vkfmt::image::ImagePlan> {
        use larp_vkfmt::image::{Dim, ImageAsk, flags};
        let u = desc.usage;
        let mut f = 0;
        if u.contains(TextureUsage::RENDER_TARGET) {
            f |= flags::RENDER_TARGET;
        }
        if u.contains(TextureUsage::DEPTH_STENCIL) {
            f |= flags::DEPTH_STENCIL;
        }
        if u.contains(TextureUsage::STORAGE) {
            f |= flags::UNORDERED_ACCESS;
        }
        if !u.contains(TextureUsage::SAMPLED) {
            f |= flags::DENY_SHADER_RESOURCE;
        }
        let casts: Vec<u32> = desc.casts.as_slice().iter().map(|c| c.dxgi()).collect();
        let ask = ImageAsk {
            format: desc.format.dxgi(),
            dim: match desc.dim {
                TextureDim::D1 => Dim::D1,
                TextureDim::D2 => Dim::D2,
                TextureDim::D3 => Dim::D3,
            },
            cube: desc.cube,
            width: desc.width,
            height: desc.height,
            depth_or_layers: desc.depth_or_layers,
            mips: desc.mips,
            samples: desc.samples,
            flags: f,
            casts: &casts,
        };
        let features = |fmt: vk::Format| unsafe { self.instance.get_physical_device_format_properties(self.pdev, fmt) }.optimal_tiling_features;
        let mut plan = larp_vkfmt::image::plan(&ask, &features).map_err(|e| anyhow!("texture {desc:?}: {e}"))?;
        if u.contains(TextureUsage::SHADING_RATE) {
            plan.usage |= vk::ImageUsageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR;
        }
        Ok(plan)
    }

    fn memory_type(&self, bits: u32, mem: MemKind) -> Result<u32> {
        use vk::MemoryPropertyFlags as M;
        let wants: &[M] = match mem {
            MemKind::Device => &[M::DEVICE_LOCAL],
            MemKind::Upload => &[M::HOST_VISIBLE | M::HOST_COHERENT],
            MemKind::Readback | MemKind::Shared => {
                &[M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED, M::HOST_VISIBLE | M::HOST_COHERENT]
            }
            MemKind::GpuUpload => {
                let big = gpu_upload_type(&self.mem_props).map(|(t, _)| t).filter(|t| bits & (1 << t) != 0);
                return big.ok_or_else(|| anyhow!("no large-BAR memory type in {bits:#x}"));
            }
        };
        let avoid = if matches!(mem, MemKind::Upload | MemKind::Shared) { M::DEVICE_LOCAL } else { M::empty() };
        for pass in 0..2 {
            for want in wants {
                for i in 0..self.mem_props.memory_type_count {
                    let f = self.mem_props.memory_types[i as usize].property_flags;
                    if bits & (1 << i) != 0 && f.contains(*want) && (pass == 1 || !f.intersects(avoid)) {
                        return Ok(i);
                    }
                }
            }
        }
        bail!("no memory type for {mem:?} in {bits:#x}")
    }

    fn allocate(&self, req: vk::MemoryRequirements, mem: MemKind, address: bool) -> Result<vk::DeviceMemory> {
        self.allocate_at(req, mem, address, None)
    }

    fn allocate_at(&self, req: vk::MemoryRequirements, mem: MemKind, address: bool, replay: Option<u64>) -> Result<vk::DeviceMemory> {
        let ty = self.memory_type(req.memory_type_bits, mem)?;
        let mut f = vk::MemoryAllocateFlags::DEVICE_ADDRESS;
        if self.capture_replay {
            f |= vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
        }
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(f);
        let mut opaque = vk::MemoryOpaqueCaptureAddressAllocateInfo::default().opaque_capture_address(replay.unwrap_or(0));
        let mut info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
        if address {
            info = info.push_next(&mut flags);
            if replay.is_some_and(|r| r != 0) {
                info = info.push_next(&mut opaque);
            }
        }
        Ok(unsafe { self.device.allocate_memory(&info, None) }.context("vkAllocateMemory")?)
    }

    fn sampler(&self, d: SamplerDesc) -> vk::Sampler {
        let mut map = self.samplers.lock().unwrap();
        *map.entry(d).or_insert_with(|| {
            let f = match d.filter {
                Filter::Point => vk::Filter::NEAREST,
                Filter::Linear => vk::Filter::LINEAR,
            };
            let m = match d.address {
                AddressMode::Wrap => vk::SamplerAddressMode::REPEAT,
                AddressMode::Clamp => vk::SamplerAddressMode::CLAMP_TO_EDGE,
                AddressMode::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
            };
            let mip = if d.filter == Filter::Linear { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST };
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(f)
                .min_filter(f)
                .mipmap_mode(mip)
                .address_mode_u(m)
                .address_mode_v(m)
                .address_mode_w(m)
                .max_lod(vk::LOD_CLAMP_NONE);
            unsafe { self.device.create_sampler(&info, None) }.expect("vkCreateSampler")
        })
    }

    fn shader(&self, spirv: &[u8]) -> Result<vk::ShaderModule> {
        if spirv.len() % 4 != 0 || spirv.is_empty() {
            bail!("SPIR-V of {} bytes", spirv.len());
        }
        let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let info = vk::ShaderModuleCreateInfo::default().code(&words);
        Ok(unsafe { self.device.create_shader_module(&info, None) }.context("vkCreateShaderModule")?)
    }
}

impl VkDevice {
    pub fn new(options: &Options) -> Result<Self> {
        let entry = unsafe { ash::Entry::load() }.context("loading the Vulkan loader")?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"larp")
            .engine_name(c"larp-rhi")
            .api_version(vk::API_VERSION_1_3);
        let available: Vec<CString> = unsafe { entry.enumerate_instance_extension_properties(None) }?
            .iter()
            .map(|e| e.extension_name_as_c_str().unwrap_or_default().to_owned())
            .collect();
        let mut inst_exts: Vec<CString> = options.instance_extensions.clone();
        let debug_utils = available.iter().any(|e| e.as_c_str() == ash::ext::debug_utils::NAME);
        if debug_utils {
            inst_exts.push(ash::ext::debug_utils::NAME.to_owned());
        }
        let layers: Vec<CString> =
            if options.validation { vec![CString::new("VK_LAYER_KHRONOS_validation").unwrap()] } else { vec![] };
        let ext_ptrs: Vec<*const c_char> = inst_exts.iter().map(|e| e.as_ptr()).collect();
        let layer_ptrs: Vec<*const c_char> = layers.iter().map(|e| e.as_ptr()).collect();
        let info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&ext_ptrs)
            .enabled_layer_names(&layer_ptrs);
        let instance = unsafe { entry.create_instance(&info, None) }.context("vkCreateInstance")?;

        let pdevs = unsafe { instance.enumerate_physical_devices() }?;
        if pdevs.is_empty() {
            bail!("no Vulkan devices");
        }
        let pdev = match options.adapter {
            Some(i) => *pdevs.get(i).ok_or_else(|| anyhow!("no adapter {i}"))?,
            None => *pdevs
                .iter()
                .find(|p| {
                    unsafe { instance.get_physical_device_properties(**p) }.device_type
                        == vk::PhysicalDeviceType::DISCRETE_GPU
                })
                .unwrap_or(&pdevs[0]),
        };

        let mut db_props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut sg_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut db_props)
            .push_next(&mut sg_props)
            .push_next(&mut driver);
        unsafe { instance.get_physical_device_properties2(pdev, &mut props2) };
        let props = props2.properties;
        let dev_exts: Vec<CString> = unsafe { instance.enumerate_device_extension_properties(pdev) }?
            .iter()
            .map(|e| e.extension_name_as_c_str().unwrap_or_default().to_owned())
            .collect();
        let has = |n: &CStr| dev_exts.iter().any(|e| e.as_c_str() == n);
        if !has(ash::ext::descriptor_buffer::NAME) {
            bail!("VK_EXT_descriptor_buffer missing");
        }
        let mesh = has(ash::ext::mesh_shader::NAME);
        let shader_object = has(ash::ext::shader_object::NAME);

        // Features: ask for what is there of what we use.
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut fdb = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        let mut fr2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut fas = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut frq = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f12)
            .push_next(&mut f13)
            .push_next(&mut fdb)
            .push_next(&mut fr2)
            .push_next(&mut fas)
            .push_next(&mut frq);
        unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
        let core = f2.features;
        // Variable rate shading: pipeline rates and the attachment (D3D12 tier 2).
        let mut fsr = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default();
        let mut fsr_props = vk::PhysicalDeviceFragmentShadingRatePropertiesKHR::default();
        if has(ash::khr::fragment_shading_rate::NAME) {
            let mut f = vk::PhysicalDeviceFeatures2::default().push_next(&mut fsr);
            unsafe { instance.get_physical_device_features2(pdev, &mut f) };
            let mut p = vk::PhysicalDeviceProperties2::default().push_next(&mut fsr_props);
            unsafe { instance.get_physical_device_properties2(pdev, &mut p) };
        }
        let vrs = fsr.pipeline_fragment_shading_rate == vk::TRUE;
        let vrs_image = vrs && fsr.attachment_fragment_shading_rate == vk::TRUE;
        // Calibrated timestamps: the KHR extension, else the EXT one (lavapipe).
        let calibrated_ext = if has(ash::khr::calibrated_timestamps::NAME) {
            Some(ash::khr::calibrated_timestamps::NAME)
        } else if has(ash::ext::calibrated_timestamps::NAME) {
            Some(ash::ext::calibrated_timestamps::NAME)
        } else {
            None
        };
        let calibrated_domain = calibrated_ext.and_then(|name| {
            let domains = if name == ash::khr::calibrated_timestamps::NAME {
                unsafe { ash::khr::calibrated_timestamps::Instance::new(&entry, &instance).get_physical_device_calibrateable_time_domains(pdev) }
            } else {
                unsafe { ash::ext::calibrated_timestamps::Instance::new(&entry, &instance).get_physical_device_calibrateable_time_domains(pdev) }
            }
            .unwrap_or_default();
            let cpu = if cfg!(windows) { vk::TimeDomainKHR::QUERY_PERFORMANCE_COUNTER } else { vk::TimeDomainKHR::CLOCK_MONOTONIC };
            (domains.contains(&vk::TimeDomainKHR::DEVICE) && domains.contains(&cpu)).then_some((name, cpu))
        });
        let mut fms = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        if mesh {
            let mut f = vk::PhysicalDeviceFeatures2::default().push_next(&mut fms);
            unsafe { instance.get_physical_device_features2(pdev, &mut f) };
        }
        let mesh = mesh && fms.mesh_shader == vk::TRUE;
        let need = |ok: vk::Bool32, what: &str| if ok == vk::TRUE { Ok(()) } else { Err(anyhow!("{what} missing")) };
        need(f12.buffer_device_address, "bufferDeviceAddress")?;
        // Asked for and missing (lavapipe): buffers land where they land, and
        // a tape replay says so (`tape::Report::relocated`).
        let capture_replay_supported = f12.buffer_device_address_capture_replay == vk::TRUE;
        let capture_replay = options.capture_replay && capture_replay_supported;
        need(f12.timeline_semaphore, "timelineSemaphore")?;
        need(f12.runtime_descriptor_array, "runtimeDescriptorArray")?;
        need(f13.dynamic_rendering, "dynamicRendering")?;
        need(f13.synchronization2, "synchronization2")?;
        need(fdb.descriptor_buffer, "descriptorBuffer")?;
        // Empty heap slots hold null descriptors: some drivers read every slot of a bound set.
        need(fr2.null_descriptor, "nullDescriptor (VK_EXT_robustness2)")?;
        if !has(ash::ext::robustness2::NAME) {
            bail!("VK_EXT_robustness2 missing");
        }

        let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .buffer_device_address_capture_replay(capture_replay)
            .timeline_semaphore(true)
            .draw_indirect_count(f12.draw_indirect_count == vk::TRUE)
            .descriptor_indexing(f12.descriptor_indexing == vk::TRUE)
            .runtime_descriptor_array(true)
            .shader_sampled_image_array_non_uniform_indexing(f12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE)
            .shader_storage_image_array_non_uniform_indexing(f12.shader_storage_image_array_non_uniform_indexing == vk::TRUE)
            .shader_storage_buffer_array_non_uniform_indexing(f12.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE)
            .descriptor_binding_partially_bound(f12.descriptor_binding_partially_bound == vk::TRUE)
            .host_query_reset(f12.host_query_reset == vk::TRUE)
            .scalar_block_layout(f12.scalar_block_layout == vk::TRUE)
            .shader_float16(f12.shader_float16 == vk::TRUE)
            .storage_buffer8_bit_access(f12.storage_buffer8_bit_access == vk::TRUE)
            .vulkan_memory_model(f12.vulkan_memory_model == vk::TRUE)
            .vulkan_memory_model_device_scope(f12.vulkan_memory_model_device_scope == vk::TRUE);
        let mut e13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .maintenance4(f13.maintenance4 == vk::TRUE)
            .subgroup_size_control(f13.subgroup_size_control == vk::TRUE)
            .compute_full_subgroups(f13.compute_full_subgroups == vk::TRUE)
            .shader_demote_to_helper_invocation(f13.shader_demote_to_helper_invocation == vk::TRUE);
        let mut edb = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);
        let mut er2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default().null_descriptor(true);
        let ecore = vk::PhysicalDeviceFeatures::default()
            .shader_int64(core.shader_int64 == vk::TRUE)
            .shader_int16(core.shader_int16 == vk::TRUE)
            .sparse_binding(core.sparse_binding == vk::TRUE)
            .sparse_residency_buffer(core.sparse_residency_buffer == vk::TRUE)
            .sparse_residency_image2_d(core.sparse_residency_image2_d == vk::TRUE)
            .sparse_residency_image3_d(core.sparse_residency_image3_d == vk::TRUE)
            .shader_storage_image_write_without_format(core.shader_storage_image_write_without_format == vk::TRUE)
            .shader_storage_image_read_without_format(core.shader_storage_image_read_without_format == vk::TRUE)
            .fragment_stores_and_atomics(core.fragment_stores_and_atomics == vk::TRUE)
            .multi_draw_indirect(core.multi_draw_indirect == vk::TRUE)
            .independent_blend(core.independent_blend == vk::TRUE)
            .depth_clamp(core.depth_clamp == vk::TRUE)
            .depth_bounds(core.depth_bounds == vk::TRUE)
            .occlusion_query_precise(core.occlusion_query_precise == vk::TRUE)
            .image_cube_array(core.image_cube_array == vk::TRUE);

        // Queues: graphics; a compute family of its own if there is one; a
        // transfer family of its own if there is one. Kinds without one share.
        let families = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let gfx = families
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
            .ok_or_else(|| anyhow!("no graphics queue family"))? as u32;
        let compute = families
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .map(|i| i as u32);
        let copy = families
            .iter()
            .position(|f| {
                f.queue_flags.contains(vk::QueueFlags::TRANSFER)
                    && !f.queue_flags.intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .map(|i| i as u32);
        // (family, index) per kind.
        let mut picks: [(u32, u32); 3] = [(gfx, 0); 3];
        let gfx_count = families[gfx as usize].queue_count;
        picks[1] = match compute {
            Some(f) => (f, 0),
            None => (gfx, 1.min(gfx_count - 1)),
        };
        picks[2] = match copy {
            Some(f) => (f, 0),
            None => match compute {
                Some(f) if families[f as usize].queue_count > 1 => (f, 1),
                Some(f) => (f, 0),
                None => (gfx, 2.min(gfx_count - 1)),
            },
        };
        let mut per_family: HashMap<u32, u32> = HashMap::new();
        for (f, i) in picks {
            let e = per_family.entry(f).or_insert(0);
            *e = (*e).max(i + 1);
        }
        let priorities = [1.0f32; 4];
        let queue_infos: Vec<vk::DeviceQueueCreateInfo> = per_family
            .iter()
            .map(|(f, n)| vk::DeviceQueueCreateInfo::default().queue_family_index(*f).queue_priorities(&priorities[..*n as usize]))
            .collect();

        let mut want_exts: Vec<CString> = vec![ash::ext::descriptor_buffer::NAME.to_owned(), ash::ext::robustness2::NAME.to_owned()];
        // VK_EXT_mutable_descriptor_type: V1-abi §11's DXIL-path heap mirror.
        let mutable = has(ash::ext::mutable_descriptor_type::NAME) && {
            let mut fm = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut fm);
            unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
            fm.mutable_descriptor_type == vk::TRUE
        };
        if mutable {
            want_exts.push(ash::ext::mutable_descriptor_type::NAME.to_owned());
        }
        let mut emut = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default().mutable_descriptor_type(true);
        if mesh {
            want_exts.push(ash::ext::mesh_shader::NAME.to_owned());
        }
        for e in &options.device_extensions {
            want_exts.push(e.clone());
        }
        let mut ems = vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(true).task_shader(fms.task_shader == vk::TRUE);
        let ray_query = has(ash::khr::acceleration_structure::NAME)
            && has(ash::khr::ray_query::NAME)
            && has(ash::khr::deferred_host_operations::NAME)
            && fas.acceleration_structure == vk::TRUE
            && frq.ray_query == vk::TRUE;
        if ray_query {
            want_exts.push(ash::khr::acceleration_structure::NAME.to_owned());
            want_exts.push(ash::khr::ray_query::NAME.to_owned());
            want_exts.push(ash::khr::deferred_host_operations::NAME.to_owned());
        }
        if vrs {
            want_exts.push(ash::khr::fragment_shading_rate::NAME.to_owned());
        }
        if let Some((name, _)) = calibrated_domain {
            want_exts.push(name.to_owned());
        }
        let mut efsr = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default()
            .pipeline_fragment_shading_rate(true)
            .primitive_fragment_shading_rate(fsr.primitive_fragment_shading_rate == vk::TRUE)
            .attachment_fragment_shading_rate(vrs_image);
        // Graphics pipeline libraries, for title pipelines made as parts and linked (vk/pipe.rs).
        let gpl = has(ash::khr::pipeline_library::NAME) && has(ash::ext::graphics_pipeline_library::NAME) && {
            let mut fg = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut fg);
            unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
            fg.graphics_pipeline_library == vk::TRUE
        };
        if gpl {
            want_exts.push(ash::khr::pipeline_library::NAME.to_owned());
            want_exts.push(ash::ext::graphics_pipeline_library::NAME.to_owned());
        }
        let mut egpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default().graphics_pipeline_library(true);
        let budget = has(ash::ext::memory_budget::NAME);
        if budget {
            want_exts.push(ash::ext::memory_budget::NAME.to_owned());
        }
        let pageable = has(ash::ext::pageable_device_local_memory::NAME) && has(ash::ext::memory_priority::NAME) && {
            let mut fp = vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut fp);
            unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
            fp.pageable_device_local_memory == vk::TRUE
        };
        if pageable {
            want_exts.push(ash::ext::memory_priority::NAME.to_owned());
            want_exts.push(ash::ext::pageable_device_local_memory::NAME.to_owned());
        }
        let mut emp = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);
        let mut epg = vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default().pageable_device_local_memory(true);
        let mut eas = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default().acceleration_structure(true);
        let mut erq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let dev_ext_ptrs: Vec<*const c_char> = want_exts.iter().map(|e| e.as_ptr()).collect();
        let dinfo = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&dev_ext_ptrs)
            .enabled_features(&ecore)
            .push_next(&mut e12)
            .push_next(&mut e13)
            .push_next(&mut edb)
            .push_next(&mut er2);
        let dinfo = if mesh { dinfo.push_next(&mut ems) } else { dinfo };
        let dinfo = if mutable { dinfo.push_next(&mut emut) } else { dinfo };
        let dinfo = if ray_query { dinfo.push_next(&mut eas).push_next(&mut erq) } else { dinfo };
        let dinfo = if gpl { dinfo.push_next(&mut egpl) } else { dinfo };
        let dinfo = if vrs { dinfo.push_next(&mut efsr) } else { dinfo };
        let dinfo = if pageable { dinfo.push_next(&mut emp).push_next(&mut epg) } else { dinfo };
        let device = unsafe { instance.create_device(pdev, &dinfo, None) }.context("vkCreateDevice")?;
        let accel = ray_query.then(|| ash::khr::acceleration_structure::Device::new(&instance, &device));
        let accel_scratch_align = if ray_query {
            let mut ap = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut ap);
            unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
            u64::from(ap.min_acceleration_structure_scratch_offset_alignment).max(1)
        } else {
            256
        };
        let pageable_fns = pageable.then(|| ash::ext::pageable_device_local_memory::Device::new(&instance, &device));
        let mesh_fns = mesh.then(|| ash::ext::mesh_shader::Device::new(&instance, &device));
        let vrs_fns = vrs.then(|| ash::khr::fragment_shading_rate::Device::new(&instance, &device));
        let calibrated_fns = calibrated_domain.map(|(name, cpu)| {
            let f = if name == ash::khr::calibrated_timestamps::NAME {
                ash::khr::calibrated_timestamps::Device::new(&instance, &device).fp().get_calibrated_timestamps_khr
            } else {
                ash::ext::calibrated_timestamps::Device::new(&instance, &device).fp().get_calibrated_timestamps_ext
            };
            (f, cpu)
        });
        // The rates the card has for one sample: 4x ones only when all three are there,
        // as D3D12's AdditionalShadingRatesSupported says.
        let vrs_caps = if vrs {
            let fi = ash::khr::fragment_shading_rate::Instance::new(&entry, &instance);
            let rates = unsafe {
                let mut n = 0u32;
                let f = fi.fp().get_physical_device_fragment_shading_rates_khr;
                let _ = f(pdev, &mut n, std::ptr::null_mut());
                let mut v = vec![vk::PhysicalDeviceFragmentShadingRateKHR::default(); n as usize];
                if f(pdev, &mut n, v.as_mut_ptr()) == vk::Result::SUCCESS { v.truncate(n as usize) } else { v.clear() }
                v
            };
            let has_rate = |w: u32, h: u32| {
                rates.iter().any(|r| {
                    r.fragment_size.width == w
                        && r.fragment_size.height == h
                        && r.sample_counts.contains(vk::SampleCountFlags::TYPE_1)
                })
            };
            let tile = fsr_props.max_fragment_shading_rate_attachment_texel_size;
            Some(VrsCaps {
                // Square tiles only (D3D12 has one tile size); the largest the card takes.
                tile: if vrs_image { tile.width.min(tile.height) } else { 0 },
                rates_4x: has_rate(2, 4) && has_rate(4, 2) && has_rate(4, 4),
                // D3D12's SUM adds log2 sizes, which is a true multiply: VK MUL is one
                // only with fragmentShadingRateStrictMultiplyCombiner (else it may add
                // sizes, so 1x1 MUL 1x1 = 2x2).
                sum_combiner: fsr_props.fragment_shading_rate_non_trivial_combiner_ops == vk::TRUE
                    && fsr_props.fragment_shading_rate_strict_multiply_combiner == vk::TRUE,
                image: vrs_image,
            })
        } else {
            None
        };
        let db = ash::ext::descriptor_buffer::Device::new(&instance, &device);
        let debug = debug_utils.then(|| ash::ext::debug_utils::Device::new(&instance, &device));

        let mut slots: HashMap<(u32, u32), Arc<QueueSlot>> = HashMap::new();
        let queues = picks.map(|(f, i)| {
            slots
                .entry((f, i))
                .or_insert_with(|| {
                    let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
                    let order = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None) }
                        .expect("queue order timeline");
                    Arc::new(QueueSlot {
                        queue: unsafe { device.get_device_queue(f, i) },
                        family: f,
                        flags: families[f as usize].queue_flags,
                        lock: Mutex::new(()),
                        order,
                        state: Mutex::new((0, Vec::new())),
                    })
                })
                .clone()
        });

        let desc_sizes = [
            db_props.sampled_image_descriptor_size,
            db_props.storage_image_descriptor_size,
            db_props.storage_buffer_descriptor_size,
            db_props.sampler_descriptor_size,
        ];

        // The bindless sets: one binding each, so each heap region starts at
        // the binding's offset 0.
        // The title's view heap is 606,783 slots on Build #13 (V1-abi).
        let rs = if options.resource_slots == 0 { 606_784 } else { options.resource_slots };
        let ss = if options.sampler_slots == 0 { 2048 } else { options.sampler_slots };
        let l = &props.limits;
        for (have, want, what) in [
            (l.max_per_stage_descriptor_sampled_images, rs, "sampled images"),
            (l.max_per_stage_descriptor_storage_images, rs, "storage images"),
            (l.max_per_stage_descriptor_storage_buffers, rs, "storage buffers"),
            (l.max_per_stage_descriptor_samplers, ss, "samplers"),
        ] {
            if have < want {
                bail!("{want} {what} asked, the device allows {have}");
            }
        }
        let counts = [rs, rs, rs, ss];
        let types = [
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::SAMPLER,
        ];
        // Name the stages: some drivers walk every bit of ShaderStageFlags::ALL.
        let mut shader_stages = vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE;
        if mesh {
            shader_stages |= vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::TASK_EXT;
        }
        let mut set_layouts = [vk::DescriptorSetLayout::null(); 4];
        for k in 0..4 {
            let binding = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(types[k])
                .descriptor_count(counts[k])
                .stage_flags(shader_stages)];
            let info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
                .bindings(&binding);
            set_layouts[k] = unsafe { device.create_descriptor_set_layout(&info, None) }.context("set layout")?;
        }
        let db_tmp = ash::ext::descriptor_buffer::Device::new(&instance, &device);
        let mut binding_offsets = [0u64; 4];
        for k in 0..4 {
            binding_offsets[k] = unsafe { db_tmp.get_descriptor_set_layout_binding_offset(set_layouts[k], 0) };
        }
        if std::env::var_os("LARP_RHI_DEBUG").is_some() {
            eprintln!("vk: desc sizes {desc_sizes:?} binding offsets {binding_offsets:?} align {}", db_props.descriptor_buffer_offset_alignment);
        }
        let push = [vk::PushConstantRange::default().stage_flags(shader_stages).offset(0).size(PUSH_BYTES)];
        let linfo = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&push);
        let layout = unsafe { device.create_pipeline_layout(&linfo, None) }.context("pipeline layout")?;


        // Memory type bits of buffers and of optimal textures, for heaps.
        let probe_buf = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default().size(65536).usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                ),
                None,
            )
        }?;
        let buffer_type_bits = unsafe { device.get_buffer_memory_requirements(probe_buf) }.memory_type_bits;
        unsafe { device.destroy_buffer(probe_buf, None) };
        let probe_img = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D { width: 64, height: 64, depth: 1 })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST),
                None,
            )
        }?;
        let texture_type_bits = unsafe { device.get_image_memory_requirements(probe_img) }.memory_type_bits;
        unsafe { device.destroy_image(probe_img, None) };

        // Sparse granule: asked of the driver, never assumed.
        let mut sparse_granule = 0;
        let sparse_buffers = core.sparse_binding == vk::TRUE
            && core.sparse_residency_buffer == vk::TRUE
            && families.iter().any(|f| f.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING));
        if sparse_buffers {
            let b = unsafe {
                device.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(64 << 20)
                        .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
                        .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS),
                    None,
                )
            }?;
            sparse_granule = unsafe { device.get_buffer_memory_requirements(b) }.alignment;
            unsafe { device.destroy_buffer(b, None) };
        }

        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
        let ts_hz = (1e9 / props.limits.timestamp_period as f64).round() as u64;
        let ts = |k: usize| {
            let f = &families[picks[k].0 as usize];
            if f.timestamp_valid_bits > 0 { ts_hz } else { 0 }
        };
        let caps = Caps {
            adapter: props.device_name_as_c_str().unwrap_or_default().to_string_lossy().into_owned(),
            driver: format!(
                "{} {}",
                driver.driver_name_as_c_str().unwrap_or_default().to_string_lossy(),
                driver.driver_info_as_c_str().unwrap_or_default().to_string_lossy()
            ),
            descriptors: DescriptorModel::VkBuffer,
            descriptor_sizes: (desc_sizes[0].max(desc_sizes[1]).max(desc_sizes[2]) as u32, desc_sizes[3] as u32),
            sparse_granule,
            sparse_buffers,
            sparse_unbound_zero: sparse_buffers && props.sparse_properties.residency_non_resident_strict == vk::TRUE,
            mesh_shaders: mesh,
            shader_objects: shader_object,
            subgroup_sizes: (sg_props.min_subgroup_size, sg_props.max_subgroup_size),
            timestamp_hz: [ts(0), ts(1), ts(2)],
            queues: [true, compute.is_some(), copy.is_some()],
            gpu_upload: gpu_upload_type(&mem_props).is_some(),
            gpu_upload_bytes: gpu_upload_type(&mem_props).map_or(0, |(_, b)| b),
            sparse_textures: (
                sparse_buffers && core.sparse_residency_image2_d == vk::TRUE,
                sparse_buffers && core.sparse_residency_image3_d == vk::TRUE,
            ),
            timestamp_bits: [0, 1, 2].map(|k| families[picks[k].0 as usize].timestamp_valid_bits),
            vrs: vrs_caps,
            limits: {
                let l = &props.limits;
                vec![
                    ("maxPerStageDescriptorSampledImages", l.max_per_stage_descriptor_sampled_images as u64),
                    ("maxPerStageDescriptorStorageImages", l.max_per_stage_descriptor_storage_images as u64),
                    ("maxPerStageDescriptorSamplers", l.max_per_stage_descriptor_samplers as u64),
                    ("maxPerStageDescriptorStorageBuffers", l.max_per_stage_descriptor_storage_buffers as u64),
                    ("maxPerStageResources", l.max_per_stage_resources as u64),
                    ("maxDescriptorSetSampledImages", l.max_descriptor_set_sampled_images as u64),
                    ("maxDescriptorSetStorageImages", l.max_descriptor_set_storage_images as u64),
                    ("maxDescriptorSetSamplers", l.max_descriptor_set_samplers as u64),
                    ("maxPushConstantsSize", l.max_push_constants_size as u64),
                    ("descriptorBufferOffsetAlignment", db_props.descriptor_buffer_offset_alignment),
                    ("maxResourceDescriptorBufferRange", db_props.max_resource_descriptor_buffer_range),
                    ("resourceDescriptorBufferAddressSpaceSize", db_props.resource_descriptor_buffer_address_space_size),
                    ("sampledImageDescriptorSize", db_props.sampled_image_descriptor_size as u64),
                    ("storageImageDescriptorSize", db_props.storage_image_descriptor_size as u64),
                    ("samplerDescriptorSize", db_props.sampler_descriptor_size as u64),
                    ("bufferDeviceAddressCaptureReplay", capture_replay_supported as u64),
                ]
            },
            occlusion_precise: core.occlusion_query_precise == vk::TRUE,
        };
        let inner = Arc::new(Inner {
            _entry: entry,
            instance,
            pdev,
            device,
            db,
            debug,
            mem_props,
            budget,
            pageable: pageable_fns,
            families: {
                let mut f: Vec<u32> = picks.iter().map(|p| p.0).collect();
                f.sort();
                f.dedup();
                f
            },
            queues,
            set_layouts,
            layout,
            desc_sizes,
            desc_align: db_props.descriptor_buffer_offset_alignment,
            slots: [rs, ss],
            binding_offsets,
            shader_stages,
            mesh: mesh_fns,
            buffer_type_bits,
            texture_type_bits,
            samplers: Mutex::new(HashMap::new()),
            accel,
            accel_scratch_align,
            vrs: vrs_fns,
            vrs_tile: vrs_caps.map_or(0, |v| v.tile),
            occlusion_precise: core.occlusion_query_precise == vk::TRUE,
            calibrated: calibrated_fns,
            null_descriptors: Default::default(),
            title: None,
            capture_replay,
        });
        let null_descriptors = {
            let i = &inner;
            let get = |ty: vk::DescriptorType, data: vk::DescriptorDataEXT, set: usize| {
                let mut out = vec![0u8; i.desc_sizes[set]];
                let info = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
                unsafe { i.db.get_descriptor(&info, &mut out) };
                out
            };
            let s = i.sampler(SamplerDesc { filter: Filter::Point, address: AddressMode::Clamp });
            let no_image = vk::DescriptorImageInfo::default();
            let no_buffer = vk::DescriptorAddressInfoEXT::default().address(0).range(vk::WHOLE_SIZE);
            [
                get(vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorDataEXT { p_sampled_image: &no_image }, 0),
                get(vk::DescriptorType::STORAGE_IMAGE, vk::DescriptorDataEXT { p_storage_image: &no_image }, 1),
                get(vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorDataEXT { p_storage_buffer: &no_buffer }, 2),
                get(vk::DescriptorType::SAMPLER, vk::DescriptorDataEXT { p_sampler: &s }, 3),
            ]
        };
        let mut inner = inner;
        Arc::get_mut(&mut inner).expect("fresh").null_descriptors = null_descriptors;
        if options.title_slots.0 > 0 {
            let t = title::Title::new(&inner, options.title_slots, &props.limits)?;
            Arc::get_mut(&mut inner).expect("fresh").title = Some(t);
        }
        Ok(VkDevice { inner, caps })
    }

    fn create_heap_at(&self, desc: &HeapDesc, replay: Option<u64>) -> Result<Heap> {
        let bits = match desc.usage {
            HeapUse::Buffers => self.inner.buffer_type_bits,
            _ => self.inner.texture_type_bits,
        };
        let req = vk::MemoryRequirements { size: desc.size, alignment: 65536, memory_type_bits: bits };
        let memory = self.inner.allocate_at(req, desc.mem, desc.usage == HeapUse::Buffers, replay)?;
        let mapped = if desc.mem.mapped() {
            match unsafe { self.inner.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) } {
                Ok(p) => p as *mut u8,
                Err(e) => {
                    unsafe { self.inner.device.free_memory(memory, None) };
                    return Err(e).context("vkMapMemory");
                }
            }
        } else {
            std::ptr::null_mut()
        };
        Ok(Heap { inner: self.inner.clone(), memory, mapped, desc: *desc })
    }

    fn create_buffer_at(&self, desc: &BufferDesc, at: Placement<'_, Heap>, replay: Option<[u64; 2]>) -> Result<Buffer> {
        let reserved = matches!(at, Placement::Reserved);
        let d = &self.inner.device;
        let mut opaque = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(replay.map_or(0, |r| r[0]));
        let mut info = self.inner.share_buffer(buffer_info(desc, reserved));
        if self.inner.capture_replay {
            info.flags |= vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
            if replay.is_some() {
                info = info.push_next(&mut opaque);
            }
        }
        let raw = unsafe { d.create_buffer(&info, None) }.context("vkCreateBuffer")?;
        let req = unsafe { d.get_buffer_memory_requirements(raw) };
        let (own, mem_kind, memory, offset) = match at {
            Placement::Committed => {
                let m = self.inner.allocate_at(req, desc.mem, true, replay.map(|r| r[1]))?;
                (Some(m), desc.mem, Some(m), 0)
            }
            Placement::Placed(h, off) => {
                if off % req.alignment != 0 {
                    bail!("placed buffer at {off:#x}, alignment {:#x}", req.alignment);
                }
                (None, h.desc.mem, Some(h.memory), off)
            }
            Placement::Reserved => (None, desc.mem, None, 0),
        };
        if let Some(m) = memory {
            unsafe { d.bind_buffer_memory(raw, m, offset) }.context("vkBindBufferMemory")?;
        }
        let mapped = match (&at, memory) {
            (Placement::Placed(h, off), _) if !h.mapped.is_null() => unsafe { h.mapped.add(*off as usize) },
            (Placement::Committed, Some(m)) if mem_kind.mapped() => unsafe {
                d.map_memory(m, offset, desc.size, vk::MemoryMapFlags::empty()).context("vkMapMemory")? as *mut u8
            },
            _ => std::ptr::null_mut(),
        };
        let address = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(raw)) };
        if own.is_some() && desc.mem == MemKind::Device {
            // D3D12 hands out committed resources zeroed; programs (and
            // tapes) may rely on it.
            self.inner.zero_buffer(raw, desc.size)?;
        }
        Ok(Buffer { inner: self.inner.clone(), raw, own, mapped, address, desc: *desc })
    }

    /// V1-abi §11's question: can a DESCRIPTOR_BUFFER set layout hold one
    /// MUTABLE_EXT binding of `count` descriptors over every view kind (and how
    /// big is one)? Returns (layout bytes, bytes per descriptor).
    pub fn probe_mutable(&self, count: u32) -> Result<(u64, u64)> {
        let i = &self.inner;
        let types = [
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            vk::DescriptorType::UNIFORM_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
        ];
        let lists = [vk::MutableDescriptorTypeListEXT::default().descriptor_types(&types)];
        let mut mut_info = vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(&lists);
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::MUTABLE_EXT)
            .descriptor_count(count)
            .stage_flags(i.shader_stages)];
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .bindings(&binding)
            .push_next(&mut mut_info);
        let set = unsafe { i.device.create_descriptor_set_layout(&info, None) }.context("MUTABLE_EXT set layout")?;
        let size = unsafe { i.db.get_descriptor_set_layout_size(set) };
        unsafe { i.device.destroy_descriptor_set_layout(set, None) };
        Ok((size, size / count.max(1) as u64))
    }

    pub fn native(&self) -> Native {
        let i = &self.inner;
        Native {
            instance: i.instance.handle(),
            physical_device: i.pdev,
            device: i.device.handle(),
            queues: [0, 1, 2].map(|k| (i.queues[k].family, i.queues[k].queue)),
            get_instance_proc_addr: i._entry.static_fn().get_instance_proc_addr,
        }
    }

    pub fn ash(&self) -> &ash::Device {
        &self.inner.device
    }

    fn timeline_infos<'a>(
        list: &[(&'a Timeline, u64)],
        stage: vk::PipelineStageFlags2,
    ) -> Vec<vk::SemaphoreSubmitInfo<'a>> {
        list.iter()
            .map(|(t, v)| vk::SemaphoreSubmitInfo::default().semaphore(t.raw).value(*v).stage_mask(stage))
            .collect()
    }
}

impl Device for VkDevice {
    type Buffer = Buffer;
    type Texture = Texture;
    type Heap = Heap;
    type Timeline = Timeline;
    type Pipeline = Pipeline;
    type DescriptorHeap = DescriptorHeap;
    type QueryPool = QueryPool;
    type List = List;

    fn backend(&self) -> &'static str {
        "vulkan"
    }

    fn caps(&self) -> &Caps {
        &self.caps
    }

    fn create_heap(&self, desc: &HeapDesc) -> Result<Heap> {
        self.create_heap_at(desc, None)
    }

    fn heap_capture(&self, heap: &Heap) -> Option<u64> {
        self.inner.capture_replay.then(|| unsafe {
            self.inner.device.get_device_memory_opaque_capture_address(&vk::DeviceMemoryOpaqueCaptureAddressInfo::default().memory(heap.memory))
        })
    }

    fn create_heap_replaying(&self, desc: &HeapDesc, capture: u64) -> Result<Heap> {
        self.create_heap_at(desc, Some(capture))
    }

    fn address_capture(&self, buffer: &Buffer) -> Option<[u64; 2]> {
        if !self.inner.capture_replay {
            return None;
        }
        let d = &self.inner.device;
        let b = unsafe { d.get_buffer_opaque_capture_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer.raw)) };
        let m = buffer
            .own
            .map(|m| unsafe { d.get_device_memory_opaque_capture_address(&vk::DeviceMemoryOpaqueCaptureAddressInfo::default().memory(m)) })
            .unwrap_or(0);
        Some([b, m])
    }

    fn create_buffer_replaying(&self, desc: &BufferDesc, at: Placement<'_, Heap>, capture: [u64; 2]) -> Result<Buffer> {
        self.create_buffer_at(desc, at, Some(capture))
    }

    fn create_buffer(&self, desc: &BufferDesc, at: Placement<'_, Heap>) -> Result<Buffer> {
        self.create_buffer_at(desc, at, None)
    }

    fn buffer_footprint(&self, desc: &BufferDesc) -> (u64, u64) {
        let b = unsafe { self.inner.device.create_buffer(&self.inner.share_buffer(buffer_info(desc, false)), None) }.expect("vkCreateBuffer");
        let r = unsafe { self.inner.device.get_buffer_memory_requirements(b) };
        unsafe { self.inner.device.destroy_buffer(b, None) };
        (r.size, r.alignment)
    }

    fn texture_footprint(&self, desc: &TextureDesc) -> (u64, u64) {
        let plan = self.inner.plan(desc).expect("texture plan");
        let mut list = vk::ImageFormatListCreateInfo::default();
        let i = unsafe { self.inner.device.create_image(&self.inner.share_image(plan.create_info(&mut list)), None) }.expect("vkCreateImage");
        let r = unsafe { self.inner.device.get_image_memory_requirements(i) };
        unsafe { self.inner.device.destroy_image(i, None) };
        (r.size, r.alignment)
    }


    fn create_texture(&self, desc: &TextureDesc, at: Placement<'_, Heap>) -> Result<Texture> {
        let d = &self.inner.device;
        let reserved = matches!(at, Placement::Reserved);
        if reserved {
            let ok = match desc.dim {
                TextureDim::D2 => self.caps.sparse_textures.0,
                TextureDim::D3 => self.caps.sparse_textures.1,
                TextureDim::D1 => false,
            };
            if !ok {
                bail!("no reserved {:?} textures on this device", desc.dim);
            }
        }
        let raw = if reserved {
            unsafe { d.create_image(&self.inner.share_image(sparse_image_info(desc)), None) }
        } else {
            let plan = self.inner.plan(desc)?;
            let mut list = vk::ImageFormatListCreateInfo::default();
            unsafe { d.create_image(&self.inner.share_image(plan.create_info(&mut list)), None) }
        }
        .context("vkCreateImage")?;
        let req = unsafe { d.get_image_memory_requirements(raw) };
        let own = match at {
            Placement::Committed => {
                let m = self.inner.allocate(req, MemKind::Device, false)?;
                unsafe { d.bind_image_memory(raw, m, 0) }?;
                Some(m)
            }
            Placement::Placed(h, off) => {
                unsafe { d.bind_image_memory(raw, h.memory, off) }?;
                None
            }
            Placement::Reserved => None,
        };
        Ok(Texture { inner: self.inner.clone(), raw, own, desc: *desc, views: Mutex::new(HashMap::new()) })
    }

    fn device_address(&self, buffer: &Buffer) -> u64 {
        buffer.address
    }

    fn mapped(&self, buffer: &Buffer) -> Option<*mut u8> {
        (!buffer.mapped.is_null()).then_some(buffer.mapped)
    }

    fn create_descriptor_heap(&self, kind: DescriptorHeapKind, slots: u32) -> Result<DescriptorHeap> {
        let i = &self.inner;
        if kind == DescriptorHeapKind::Title {
            return title::create_heap(self, slots);
        }
        let cap = i.slots[if kind == DescriptorHeapKind::Resource { 0 } else { 1 }];
        if slots > cap {
            bail!("{slots} {kind:?} slots asked, the device was made with {cap}");
        }
        let slots = cap;
        let align = |x: u64| x.div_ceil(i.desc_align) * i.desc_align;
        let (regions, size, usage) = match kind {
            DescriptorHeapKind::Resource => {
                let size = |k: usize| unsafe { i.db.get_descriptor_set_layout_size(i.set_layouts[k]) };
                let r0 = 0;
                let r1 = align(r0 + size(0));
                let r2 = align(r1 + size(1));
                let end = align(r2 + size(2));
                ([r0, r1, r2], end, vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT)
            }
            DescriptorHeapKind::Sampler => {
                let size = unsafe { i.db.get_descriptor_set_layout_size(i.set_layouts[3]) };
                ([0; 3], align(size), vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT)
            }
            DescriptorHeapKind::Title => unreachable!(),
        };
        let info = vk::BufferCreateInfo::default()
            .size(size.max(256))
            .usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let raw = unsafe { i.device.create_buffer(&i.share_buffer(info), None) }?;
        let req = unsafe { i.device.get_buffer_memory_requirements(raw) };
        let m = i.allocate(req, MemKind::Upload, true)?;
        unsafe { i.device.bind_buffer_memory(raw, m, 0) }?;
        let mapped = unsafe { i.device.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }? as *mut u8;
        unsafe { std::ptr::write_bytes(mapped, 0, size.max(256) as usize) };
        let fill = |region: u64, set: usize, template: &[u8]| {
            let n = template.len() as u64;
            for s in 0..slots as u64 {
                let off = region + i.binding_offsets[set] + s * n;
                unsafe { std::ptr::copy_nonoverlapping(template.as_ptr(), mapped.add(off as usize), n as usize) };
            }
        };
        match kind {
            DescriptorHeapKind::Resource => {
                for (r, region) in regions.iter().enumerate() {
                    fill(*region, r, &i.null_descriptors[r]);
                }
            }
            DescriptorHeapKind::Sampler => fill(0, 3, &i.null_descriptors[3]),
            DescriptorHeapKind::Title => unreachable!(),
        }
        let address = unsafe { i.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(raw)) };
        let buffer = Buffer {
            inner: i.clone(),
            raw,
            own: Some(m),
            mapped,
            address,
            desc: BufferDesc { size, usage: BufferUsage::NONE, mem: MemKind::Upload },
        };
        Ok(DescriptorHeap { buffer, kind, slots, regions })
    }

    fn write_descriptor(&self, heap: &DescriptorHeap, slot: u32, view: View<'_, Self>) {
        if heap.kind == DescriptorHeapKind::Title {
            return title::write(self, heap, slot, view);
        }
        assert!(slot < heap.slots, "slot {slot} of {}", heap.slots);
        let i = &self.inner;
        // Region `r` of the heap holds set `set`'s binding 0, an array of `size`-byte descriptors.
        let at = |region: usize, set: usize| unsafe {
            let size = i.desc_sizes[set];
            let off = heap.regions[region] + i.binding_offsets[set] + slot as u64 * size as u64;
            std::slice::from_raw_parts_mut(heap.buffer.mapped.add(off as usize), size)
        };
        match view {
            View::SampledTexture(v) => {
                assert_eq!(heap.kind, DescriptorHeapKind::Resource);
                let info = vk::DescriptorImageInfo::default()
                    .image_view(v.texture.view(v.texture.key(&v, Role::Sampled)))
                    .image_layout(vk::ImageLayout::READ_ONLY_OPTIMAL);
                let get = vk::DescriptorGetInfoEXT::default()
                    .ty(vk::DescriptorType::SAMPLED_IMAGE)
                    .data(vk::DescriptorDataEXT { p_sampled_image: &info });
                unsafe { i.db.get_descriptor(&get, at(0, 0)) };
            }
            View::StorageTexture(v) => {
                assert_eq!(heap.kind, DescriptorHeapKind::Resource);
                let info = vk::DescriptorImageInfo::default()
                    .image_view(v.texture.view(v.texture.key(&v, Role::Storage)))
                    .image_layout(vk::ImageLayout::GENERAL);
                let get = vk::DescriptorGetInfoEXT::default()
                    .ty(vk::DescriptorType::STORAGE_IMAGE)
                    .data(vk::DescriptorDataEXT { p_storage_image: &info });
                unsafe { i.db.get_descriptor(&get, at(1, 1)) };
            }
            View::StorageBuffer { buffer, offset, size } => {
                assert_eq!(heap.kind, DescriptorHeapKind::Resource);
                let info = vk::DescriptorAddressInfoEXT::default().address(buffer.address + offset).range(size);
                let get = vk::DescriptorGetInfoEXT::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .data(vk::DescriptorDataEXT { p_storage_buffer: &info });
                unsafe { i.db.get_descriptor(&get, at(2, 2)) };
            }
            View::Sampler(d) => {
                assert_eq!(heap.kind, DescriptorHeapKind::Sampler);
                let s = i.sampler(d);
                let get = vk::DescriptorGetInfoEXT::default()
                    .ty(vk::DescriptorType::SAMPLER)
                    .data(vk::DescriptorDataEXT { p_sampler: &s });
                unsafe { i.db.get_descriptor(&get, at(0, 3)) };
            }
            View::Null => match heap.kind {
                DescriptorHeapKind::Resource => {
                    for r in 0..3 {
                        at(r, r).copy_from_slice(&i.null_descriptors[r]);
                    }
                }
                DescriptorHeapKind::Sampler => at(0, 3).copy_from_slice(&i.null_descriptors[3]),
                DescriptorHeapKind::Title => unreachable!(),
            },
        }
    }

    fn create_compute_pipeline(&self, desc: &ComputeDesc<'_>) -> Result<Pipeline> {
        let i = &self.inner;
        let module = i.shader(desc.code.spirv)?;
        let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if let Some(n) = desc.subgroup {
            if n < self.caps.subgroup_sizes.0 || n > self.caps.subgroup_sizes.1 {
                unsafe { i.device.destroy_shader_module(module, None) };
                bail!("subgroup size {n} outside {:?}", self.caps.subgroup_sizes);
            }
            sg = sg.required_subgroup_size(n);
            stage = stage.push_next(&mut sg);
        }
        let info = vk::ComputePipelineCreateInfo::default()
            .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .stage(stage)
            .layout(i.layout);
        let r = unsafe { i.device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        unsafe { i.device.destroy_shader_module(module, None) };
        let raw = r.map_err(|(_, e)| anyhow!("vkCreateComputePipelines({}): {e:?}", desc.label))?[0];
        Ok(Pipeline { inner: i.clone(), owned: None, raw, point: vk::PipelineBindPoint::COMPUTE, topology: vk::PrimitiveTopology::TRIANGLE_LIST })
    }

    fn create_graphics_pipeline(&self, desc: &GraphicsDesc<'_>) -> Result<Pipeline> {
        let i = &self.inner;
        let vs = i.shader(desc.vs.spirv)?;
        let ps = desc.ps.map(|p| i.shader(p.spirv)).transpose()?;
        let mut stages = vec![vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main")];
        if let Some(ps) = ps {
            stages.push(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(ps).name(c"main"));
        }
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let topo = match desc.topology {
            Topology::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
            Topology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
            Topology::LineList => vk::PrimitiveTopology::LINE_LIST,
            Topology::PointList => vk::PrimitiveTopology::POINT_LIST,
        };
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topo);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(match desc.cull {
                Cull::None => vk::CullModeFlags::NONE,
                Cull::Front => vk::CullModeFlags::FRONT,
                Cull::Back => vk::CullModeFlags::BACK,
            })
            // The viewport is flipped (D3D's +Y up), which keeps D3D's winding.
            .front_face(if desc.front_ccw { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE })
            .depth_clamp_enable(!desc.depth_clip)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = match desc.depth {
            Some(d) => vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(d.test)
                .depth_write_enable(d.write)
                .depth_compare_op(compare(d.compare)),
            None => vk::PipelineDepthStencilStateCreateInfo::default(),
        };
        let attachments: Vec<vk::PipelineColorBlendAttachmentState> = desc
            .targets
            .iter()
            .map(|t| {
                let a = vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::from_raw(t.write_mask as u32));
                match t.blend {
                    None => a,
                    Some(b) => a
                        .blend_enable(true)
                        .src_color_blend_factor(blend_factor(b.src))
                        .dst_color_blend_factor(blend_factor(b.dst))
                        .color_blend_op(blend_op(b.op))
                        .src_alpha_blend_factor(blend_factor(b.src_alpha))
                        .dst_alpha_blend_factor(blend_factor(b.dst_alpha))
                        .alpha_blend_op(blend_op(b.op_alpha)),
                }
            })
            .collect();
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        // The per-draw state of a D3D12 list, set on the list (`CommandList::set_*`).
        let mut dyn_states = vec![
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::DEPTH_BOUNDS,
            vk::DynamicState::PRIMITIVE_TOPOLOGY,
        ];
        if i.vrs.is_some() {
            dyn_states.push(vk::DynamicState::FRAGMENT_SHADING_RATE_KHR);
        }
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let formats: Vec<vk::Format> = desc.targets.iter().map(|t| format(t.format)).collect();
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        if let Some(d) = desc.depth {
            rendering = rendering.depth_attachment_format(format(d.format));
            if d.format.has_stencil() {
                rendering = rendering.stencil_attachment_format(format(d.format));
            }
        }
        let info = vk::GraphicsPipelineCreateInfo::default()
            .flags(if i.vrs_tile > 0 {
                vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
                    | vk::PipelineCreateFlags::RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_KHR
            } else {
                vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
            })
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(i.layout)
            .push_next(&mut rendering);
        let r = unsafe { i.device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
        unsafe {
            i.device.destroy_shader_module(vs, None);
            if let Some(ps) = ps {
                i.device.destroy_shader_module(ps, None);
            }
        }
        let raw = r.map_err(|(_, e)| anyhow!("vkCreateGraphicsPipelines({}): {e:?}", desc.label))?[0];
        Ok(Pipeline { inner: i.clone(), owned: None, raw, point: vk::PipelineBindPoint::GRAPHICS, topology: topo })
    }

    fn create_timeline(&self, initial: u64) -> Result<Timeline> {
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(initial);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut ty);
        let raw = unsafe { self.inner.device.create_semaphore(&info, None) }?;
        Ok(Timeline { inner: self.inner.clone(), raw })
    }

    fn timeline_value(&self, t: &Timeline) -> u64 {
        unsafe { self.inner.device.get_semaphore_counter_value(t.raw) }.unwrap_or(0)
    }

    fn wait_timeline(&self, t: &Timeline, value: u64, timeout_ms: u32) -> Result<bool> {
        let sems = [t.raw];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&values);
        match unsafe { self.inner.device.wait_semaphores(&info, timeout_ms as u64 * 1_000_000) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(anyhow!("vkWaitSemaphores: {e:?}")),
        }
    }

    fn signal_timeline(&self, t: &Timeline, value: u64) -> Result<()> {
        let info = vk::SemaphoreSignalInfo::default().semaphore(t.raw).value(value);
        Ok(unsafe { self.inner.device.signal_semaphore(&info) }?)
    }

    fn create_query_pool(&self, kind: QueryKind, count: u32) -> Result<QueryPool> {
        let ty = match kind {
            QueryKind::Timestamp => vk::QueryType::TIMESTAMP,
            QueryKind::Occlusion => vk::QueryType::OCCLUSION,
        };
        let info = vk::QueryPoolCreateInfo::default().query_type(ty).query_count(count);
        let raw = unsafe { self.inner.device.create_query_pool(&info, None) }?;
        Ok(QueryPool { inner: self.inner.clone(), raw, kind })
    }

    fn reset_queries_host(&self, pool: &QueryPool, first: u32, count: u32) {
        unsafe { self.inner.device.reset_query_pool(pool.raw, first, count) };
    }

    fn calibrate(&self, queue: QueueKind) -> Option<(u64, u64)> {
        let (get, cpu) = self.inner.calibrated?;
        if self.caps.timestamp_hz[queue as usize] == 0 {
            return None;
        }
        // The device domain is the counter vkCmdWriteTimestamp reads on every queue.
        let infos = [
            vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE),
            vk::CalibratedTimestampInfoKHR::default().time_domain(cpu),
        ];
        let (mut t, mut deviation) = ([0u64; 2], 0u64);
        let r = unsafe { get(self.inner.device.handle(), 2, infos.as_ptr(), t.as_mut_ptr(), &mut deviation) };
        (r == vk::Result::SUCCESS).then_some((t[0], t[1]))
    }

    fn create_list(&self, queue: QueueKind) -> Result<List> {
        let slot = &self.inner.queues[queue as usize];
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(slot.family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let pool = unsafe { self.inner.device.create_command_pool(&info, None) }?;
        let ainfo = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.inner.device.allocate_command_buffers(&ainfo) }?[0];
        Ok(List {
            inner: self.inner.clone(),
            pool,
            cmd,
            graphics: slot.flags.contains(vk::QueueFlags::GRAPHICS),
            point: vk::PipelineBindPoint::COMPUTE,
            primitive_set: false,
            accel_queries: Vec::new(),
        })
    }

    fn submit(
        &self,
        queue: QueueKind,
        lists: &[&List],
        waits: &[(&Timeline, u64)],
        signals: &[(&Timeline, u64)],
    ) -> Result<()> {
        let slot = &self.inner.queues[queue as usize];
        let cmds: Vec<vk::CommandBufferSubmitInfo> =
            lists.iter().map(|l| vk::CommandBufferSubmitInfo::default().command_buffer(l.cmd)).collect();
        let mut w = Self::timeline_infos(waits, vk::PipelineStageFlags2::ALL_COMMANDS);
        let mut s = Self::timeline_infos(signals, vk::PipelineStageFlags2::ALL_COMMANDS);
        let _g = slot.lock.lock().unwrap();
        let (binds, value) = slot.next_submit();
        for (sem, v) in binds {
            w.push(vk::SemaphoreSubmitInfo::default().semaphore(sem).value(v).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
        }
        s.push(vk::SemaphoreSubmitInfo::default().semaphore(slot.order).value(value).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
        let info = vk::SubmitInfo2::default().command_buffer_infos(&cmds).wait_semaphore_infos(&w).signal_semaphore_infos(&s);
        unsafe { self.inner.device.queue_submit2(slot.queue, &[info], vk::Fence::null()) }.context("vkQueueSubmit2")?;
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
        let asked = &self.inner.queues[queue as usize];
        let mut slot = asked;
        if !slot.flags.contains(vk::QueueFlags::SPARSE_BINDING) {
            slot = &self.inner.queues[QueueKind::Graphics as usize];
            if !slot.flags.contains(vk::QueueFlags::SPARSE_BINDING) {
                bail!("no sparse binding queue");
            }
        }
        let g = self.caps.sparse_granule;
        let mut raw = Vec::with_capacity(binds.len());
        for b in binds {
            if b.offset % g != 0 || b.size % g != 0 {
                bail!("sparse bind {:#x}+{:#x} not on the {g:#x} granule", b.offset, b.size);
            }
            let (memory, memory_offset) = match b.memory {
                Some((h, o)) => (h.memory, o),
                None => (vk::DeviceMemory::null(), 0),
            };
            raw.push(vk::SparseMemoryBind { resource_offset: b.offset, size: b.size, memory, memory_offset, flags: Default::default() });
        }
        let buf_binds = [vk::SparseBufferMemoryBindInfo::default().buffer(buffer.raw).binds(&raw)];
        let _g = slot.lock.lock().unwrap();
        let (after, done) = asked.order_bind(slot);
        let mut wsem: Vec<vk::Semaphore> = waits.iter().map(|(t, _)| t.raw).collect();
        let mut wval: Vec<u64> = waits.iter().map(|(_, v)| *v).collect();
        let mut ssem: Vec<vk::Semaphore> = signals.iter().map(|(t, _)| t.raw).collect();
        let mut sval: Vec<u64> = signals.iter().map(|(_, v)| *v).collect();
        if after.1 > 0 {
            wsem.push(after.0);
            wval.push(after.1);
        }
        ssem.push(done.0);
        sval.push(done.1);
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wval).signal_semaphore_values(&sval);
        let info = vk::BindSparseInfo::default()
            .wait_semaphores(&wsem)
            .signal_semaphores(&ssem)
            .buffer_binds(&buf_binds)
            .push_next(&mut tl);
        unsafe { self.inner.device.queue_bind_sparse(slot.queue, &[info], vk::Fence::null()) }.context("vkQueueBindSparse")?;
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
        let d = &self.inner.device;
        let raw = unsafe { d.create_image(&self.inner.share_image(sparse_image_info(desc)), None) }.ok()?;
        let reqs = unsafe { d.get_image_sparse_memory_requirements(raw) };
        let alignment = unsafe { d.get_image_memory_requirements(raw) }.alignment;
        unsafe { d.destroy_image(raw, None) };
        let r = reqs.iter().find(|r| r.format_properties.aspect_mask.intersects(
            vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH,
        ))?;
        let g = r.format_properties.image_granularity;
        let single = r.format_properties.flags.contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
        Some(TileShape {
            tile: [g.width, g.height, g.depth],
            tile_bytes: alignment,
            standard_mips: r.image_mip_tail_first_lod.min(desc.mips),
            tail_offset: r.image_mip_tail_offset,
            tail_bytes: r.image_mip_tail_size,
            tail_per_layer: !single && r.image_mip_tail_size > 0,
            tail_stride: r.image_mip_tail_stride,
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
        let asked = &self.inner.queues[queue as usize];
        let mut slot = asked;
        if !slot.flags.contains(vk::QueueFlags::SPARSE_BINDING) {
            slot = &self.inner.queues[QueueKind::Graphics as usize];
            if !slot.flags.contains(vk::QueueFlags::SPARSE_BINDING) {
                bail!("no sparse binding queue");
            }
        }
        let shape = self.texture_tiles(&texture.desc).ok_or_else(|| anyhow!("texture is not reservable"))?;
        let aspect = texture.aspect();
        let mut image = Vec::with_capacity(binds.len());
        for b in binds {
            let (memory, memory_offset) = b.memory.map_or((vk::DeviceMemory::null(), 0), |(h, o)| (h.memory, o));
            let [tw, th, td] = shape.tile;
            let (mw, mh, md) = (
                (texture.desc.width >> b.mip).max(1),
                (texture.desc.height >> b.mip).max(1),
                if texture.desc.dim == TextureDim::D3 { (texture.desc.depth_or_layers >> b.mip).max(1) } else { 1 },
            );
            let offset = vk::Offset3D { x: (b.at[0] * tw) as i32, y: (b.at[1] * th) as i32, z: (b.at[2] * td) as i32 };
            // Whole tiles, but clipped to the mip's edge (Vulkan wants the
            // extent to end at the edge where a tile passes it).
            let extent = vk::Extent3D {
                width: (b.size[0] * tw).min(mw - offset.x as u32),
                height: (b.size[1] * th).min(mh - offset.y as u32),
                depth: (b.size[2] * td).min(md - offset.z as u32),
            };
            image.push(vk::SparseImageMemoryBind {
                subresource: vk::ImageSubresource { aspect_mask: aspect, mip_level: b.mip, array_layer: b.layer },
                offset,
                extent,
                memory,
                memory_offset,
                flags: vk::SparseMemoryBindFlags::empty(),
            });
        }
        let opaque: Vec<vk::SparseMemoryBind> = tail
            .iter()
            .map(|t| {
                let (memory, memory_offset) = t.memory.map_or((vk::DeviceMemory::null(), 0), |(h, o)| (h.memory, o));
                vk::SparseMemoryBind { resource_offset: t.offset, size: t.size, memory, memory_offset, flags: Default::default() }
            })
            .collect();
        let image_binds = [vk::SparseImageMemoryBindInfo::default().image(texture.raw).binds(&image)];
        let opaque_binds = [vk::SparseImageOpaqueMemoryBindInfo::default().image(texture.raw).binds(&opaque)];
        let _g = slot.lock.lock().unwrap();
        let (after, done) = asked.order_bind(slot);
        let mut wsem: Vec<vk::Semaphore> = waits.iter().map(|(t, _)| t.raw).collect();
        let mut wval: Vec<u64> = waits.iter().map(|(_, v)| *v).collect();
        let mut ssem: Vec<vk::Semaphore> = signals.iter().map(|(t, _)| t.raw).collect();
        let mut sval: Vec<u64> = signals.iter().map(|(_, v)| *v).collect();
        if after.1 > 0 {
            wsem.push(after.0);
            wval.push(after.1);
        }
        ssem.push(done.0);
        sval.push(done.1);
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wval).signal_semaphore_values(&sval);
        let mut info = vk::BindSparseInfo::default().wait_semaphores(&wsem).signal_semaphores(&ssem).push_next(&mut tl);
        if !image.is_empty() {
            info = info.image_binds(&image_binds);
        }
        if !opaque.is_empty() {
            info = info.image_opaque_binds(&opaque_binds);
        }
        unsafe { self.inner.device.queue_bind_sparse(slot.queue, &[info], vk::Fence::null()) }.context("vkQueueBindSparse")?;
        Ok(())
    }

    fn memory_budget(&self) -> Option<MemoryBudget> {
        if !self.inner.budget {
            return None;
        }
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe { self.inner.instance.get_physical_device_memory_properties2(self.inner.pdev, &mut p2) };
        let props = p2.memory_properties;
        let mut out = MemoryBudget::default();
        for i in 0..props.memory_heap_count as usize {
            let local = props.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
            let (budget, usage) = (b.heap_budget[i], b.heap_usage[i]);
            if local {
                out.local_budget += budget;
                out.local_usage += usage;
            } else {
                out.shared_budget += budget;
                out.shared_usage += usage;
            }
        }
        Some(out)
    }

    fn set_heap_residency(&self, heap: &Heap, residency: Residency) {
        self.inner.set_priority(heap.memory, residency);
    }

    fn set_buffer_residency(&self, buffer: &Buffer, residency: Residency) {
        if let Some(m) = buffer.own {
            self.inner.set_priority(m, residency);
        }
    }

    fn create_title_compute_pipeline(&self, desc: &ComputeDesc<'_>, static_samplers: &[SamplerDesc]) -> Result<Pipeline> {
        title::compute(self, desc, static_samplers)
    }

    fn wait_idle(&self) -> Result<()> {
        // Hold every queue's lock: vkDeviceWaitIdle needs them all.
        // Kinds may share one queue (lavapipe): lock each slot once.
        let mut slots: Vec<&Arc<QueueSlot>> = Vec::new();
        for q in &self.inner.queues {
            if !slots.iter().any(|s| Arc::ptr_eq(s, q)) {
                slots.push(q);
            }
        }
        let locks: Vec<_> = slots.iter().map(|q| q.lock.lock().unwrap()).collect();
        let r = unsafe { self.inner.device.device_wait_idle() };
        drop(locks);
        Ok(r?)
    }
}

fn buffer_info(desc: &BufferDesc, reserved: bool) -> vk::BufferCreateInfo<'static> {
    use vk::BufferUsageFlags as U;
    let mut usage = U::TRANSFER_SRC | U::TRANSFER_DST | U::SHADER_DEVICE_ADDRESS;
    if desc.usage.contains(BufferUsage::STORAGE) {
        usage |= U::STORAGE_BUFFER;
    }
    if desc.usage.contains(BufferUsage::INDEX) {
        usage |= U::INDEX_BUFFER;
    }
    if desc.usage.contains(BufferUsage::VERTEX) {
        usage |= U::VERTEX_BUFFER;
    }
    if desc.usage.contains(BufferUsage::INDIRECT) {
        usage |= U::INDIRECT_BUFFER;
    }
    if desc.usage.contains(BufferUsage::UNIFORM) {
        usage |= U::UNIFORM_BUFFER;
    }
    if desc.usage.contains(BufferUsage::ACCEL_STORAGE) {
        usage |= U::ACCELERATION_STRUCTURE_STORAGE_KHR;
    }
    if desc.usage.contains(BufferUsage::ACCEL_INPUT) {
        usage |= U::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    }
    let mut info = vk::BufferCreateInfo::default().size(desc.size).usage(usage);
    if reserved {
        info = info.flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);
    }
    info
}

fn image_info(desc: &TextureDesc) -> vk::ImageCreateInfo<'static> {
    use vk::ImageUsageFlags as U;
    let mut usage = U::empty();
    let u = desc.usage;
    if u.contains(TextureUsage::SAMPLED) {
        usage |= U::SAMPLED;
    }
    if u.contains(TextureUsage::STORAGE) {
        usage |= U::STORAGE;
    }
    if u.contains(TextureUsage::RENDER_TARGET) {
        usage |= U::COLOR_ATTACHMENT;
    }
    if u.contains(TextureUsage::DEPTH_STENCIL) {
        usage |= U::DEPTH_STENCIL_ATTACHMENT;
    }
    if u.contains(TextureUsage::SHADING_RATE) {
        usage |= U::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR;
    }
    // D3D12 lets every texture be copied; so does this backend.
    usage |= U::TRANSFER_SRC | U::TRANSFER_DST;
    let (ty, extent, layers) = match desc.dim {
        TextureDim::D2 => (
            vk::ImageType::TYPE_2D,
            vk::Extent3D { width: desc.width, height: desc.height, depth: 1 },
            desc.depth_or_layers,
        ),
        TextureDim::D3 => (
            vk::ImageType::TYPE_3D,
            vk::Extent3D { width: desc.width, height: desc.height, depth: desc.depth_or_layers },
            1,
        ),
        TextureDim::D1 => (vk::ImageType::TYPE_1D, vk::Extent3D { width: desc.width, height: 1, depth: 1 }, desc.depth_or_layers),
    };
    vk::ImageCreateInfo::default()
        .image_type(ty)
        .format(format(desc.format))
        .extent(extent)
        .mip_levels(desc.mips)
        .array_layers(layers)
        .samples(vk::SampleCountFlags::from_raw(desc.samples.max(1)))
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .initial_layout(vk::ImageLayout::UNDEFINED)
}

fn subresource_layers(t: &Texture, mip: u32, layer: u32, plane: u8) -> vk::ImageSubresourceLayers {
    let aspect = if !t.desc.format.is_depth() {
        vk::ImageAspectFlags::COLOR
    } else if plane == 1 {
        vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::DEPTH
    };
    vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: mip, base_array_layer: layer, layer_count: 1 }
}

fn buffer_image_copy(t: &Texture, layout: BufferLayout, r: TexRegion) -> vk::BufferImageCopy {
    // D3D12 copies a depth-stencil texture plane by plane: depth as 4 bytes
    // a texel (D24 in the low 24 bits), stencil as 1, as Vulkan's aspects do.
    let f = t.desc.format;
    let (bytes, block) = match (f.has_stencil(), r.plane) {
        (true, 1) => (1, 1),
        (true, _) => (4, 1),
        _ => (f.bytes(), f.block()),
    };
    let (layer, z) = if t.desc.dim == TextureDim::D3 { (0, r.z) } else { (r.layer, 0) };
    vk::BufferImageCopy {
        buffer_offset: layout.offset,
        buffer_row_length: layout.row_pitch / bytes * block,
        buffer_image_height: layout.rows,
        image_subresource: subresource_layers(t, r.mip, layer, r.plane),
        image_offset: vk::Offset3D { x: r.x as i32, y: r.y as i32, z: z as i32 },
        image_extent: vk::Extent3D { width: r.width, height: r.height, depth: r.depth },
    }
}

impl CommandList<VkDevice> for List {
    fn begin(&mut self) -> Result<()> {
        self.free_accel_queries();
        let d = &self.inner.device;
        unsafe {
            d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
            d.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            // A reset D3D12 list's state (as vkd3d-proton's reset): stencil
            // reference 0, blend factor D3D12_DEFAULT_BLEND_FACTOR_* (1.0),
            // depth bounds 0..1.
            if self.graphics {
                d.cmd_set_stencil_reference(self.cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
                d.cmd_set_blend_constants(self.cmd, &[1.0; 4]);
                d.cmd_set_depth_bounds(self.cmd, 0.0, 1.0);
                // A list starts at 1x1 with both combiners passing through, as on D3D12.
                if let Some(f) = &self.inner.vrs {
                    (f.fp().cmd_set_fragment_shading_rate_khr)(
                        self.cmd,
                        &vk::Extent2D { width: 1, height: 1 },
                        &[vk::FragmentShadingRateCombinerOpKHR::KEEP; 2],
                    );
                }
            }
        }
        self.primitive_set = false;
        Ok(())
    }

    fn end(&mut self) -> Result<()> {
        Ok(unsafe { self.inner.device.end_command_buffer(self.cmd) }?)
    }

    fn barriers(
        &mut self,
        globals: &[GlobalBarrier],
        buffers: &[BufferBarrier<'_, VkDevice>],
        textures: &[TextureBarrier<'_, VkDevice>],
    ) {
        let g = self.graphics;
        let mem: Vec<vk::MemoryBarrier2> = globals
            .iter()
            .map(|b| {
                vk::MemoryBarrier2::default()
                    .src_stage_mask(stages(b.sync_before, g))
                    .dst_stage_mask(stages(b.sync_after, g))
                    .src_access_mask(access(b.access_before))
                    .dst_access_mask(access(b.access_after))
            })
            .collect();
        let buf: Vec<vk::BufferMemoryBarrier2> = buffers
            .iter()
            .map(|b| {
                vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(stages(b.sync_before, g))
                    .dst_stage_mask(stages(b.sync_after, g))
                    .src_access_mask(access(b.access_before))
                    .dst_access_mask(access(b.access_after))
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(b.buffer.raw)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)
            })
            .collect();
        let img: Vec<vk::ImageMemoryBarrier2> = textures
            .iter()
            .map(|b| {
                let t = b.texture;
                let before = if b.discard { vk::ImageLayout::UNDEFINED } else { layout(b.layout_before) };
                let mips = if b.range.mips == u32::MAX { vk::REMAINING_MIP_LEVELS } else { b.range.mips };
                let layers = if b.range.layers == u32::MAX { vk::REMAINING_ARRAY_LAYERS } else { b.range.layers };
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(stages(b.sync_before, g))
                    .dst_stage_mask(stages(b.sync_after, g))
                    .src_access_mask(access(b.access_before))
                    .dst_access_mask(access(b.access_after))
                    .old_layout(before)
                    .new_layout(layout(b.layout_after))
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(t.raw)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: t.aspect(),
                        base_mip_level: b.range.mip,
                        level_count: mips,
                        base_array_layer: b.range.layer,
                        layer_count: layers,
                    })
            })
            .collect();
        let dep = vk::DependencyInfo::default().memory_barriers(&mem).buffer_memory_barriers(&buf).image_memory_barriers(&img);
        unsafe { self.inner.device.cmd_pipeline_barrier2(self.cmd, &dep) };
    }

    fn copy_buffer(&mut self, src: &Buffer, src_offset: u64, dst: &Buffer, dst_offset: u64, size: u64) {
        let r = [vk::BufferCopy { src_offset, dst_offset, size }];
        unsafe { self.inner.device.cmd_copy_buffer(self.cmd, src.raw, dst.raw, &r) };
    }

    fn copy_buffer_to_texture(&mut self, src: &Buffer, layout: BufferLayout, dst: &Texture, region: TexRegion) {
        let r = [buffer_image_copy(dst, layout, region)];
        unsafe {
            self.inner.device.cmd_copy_buffer_to_image(self.cmd, src.raw, dst.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &r)
        };
    }

    fn copy_texture_to_buffer(&mut self, src: &Texture, region: TexRegion, dst: &Buffer, layout: BufferLayout) {
        let r = [buffer_image_copy(src, layout, region)];
        unsafe {
            self.inner.device.cmd_copy_image_to_buffer(self.cmd, src.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst.raw, &r)
        };
    }

    fn copy_texture(&mut self, src: &Texture, region: TexRegion, dst: &Texture, dst_region: TexRegion) {
        let r = [vk::ImageCopy {
            src_subresource: subresource_layers(src, region.mip, region.layer, region.plane),
            src_offset: vk::Offset3D { x: region.x as i32, y: region.y as i32, z: region.z as i32 },
            dst_subresource: subresource_layers(dst, dst_region.mip, dst_region.layer, dst_region.plane),
            dst_offset: vk::Offset3D { x: dst_region.x as i32, y: dst_region.y as i32, z: dst_region.z as i32 },
            extent: vk::Extent3D { width: region.width, height: region.height, depth: region.depth },
        }];
        unsafe {
            self.inner.device.cmd_copy_image(
                self.cmd,
                src.raw,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst.raw,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &r,
            )
        };
    }

    fn set_title_heap(&mut self, heap: &DescriptorHeap) {
        title::bind_heap(self, heap);
    }

    fn set_descriptor_heaps(&mut self, resources: &DescriptorHeap, samplers: &DescriptorHeap) {
        let i = &self.inner;
        let infos = [
            vk::DescriptorBufferBindingInfoEXT::default()
                .address(resources.buffer.address)
                .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
            vk::DescriptorBufferBindingInfoEXT::default()
                .address(samplers.buffer.address)
                .usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
        ];
        let indices = [0u32, 0, 0, 1];
        let offsets = [resources.regions[0], resources.regions[1], resources.regions[2], 0];
        unsafe {
            i.db.cmd_bind_descriptor_buffers(self.cmd, &infos);
            i.db.cmd_set_descriptor_buffer_offsets(self.cmd, vk::PipelineBindPoint::COMPUTE, i.layout, 0, &indices, &offsets);
            if self.graphics {
                i.db.cmd_set_descriptor_buffer_offsets(self.cmd, vk::PipelineBindPoint::GRAPHICS, i.layout, 0, &indices, &offsets);
            }
        }
    }

    fn set_pipeline(&mut self, p: &Pipeline) {
        self.point = p.point;
        unsafe { self.inner.device.cmd_bind_pipeline(self.cmd, p.point, p.raw) };
        if let Some((layout, _)) = p.owned {
            title::bind_static_samplers(self, p.point, layout);
        }
        if p.point == vk::PipelineBindPoint::GRAPHICS && !self.primitive_set {
            unsafe { self.inner.device.cmd_set_primitive_topology(self.cmd, p.topology) };
        }
    }

    fn push(&mut self, offset: u32, data: &[u32]) {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        unsafe {
            self.inner.device.cmd_push_constants(self.cmd, self.inner.layout, self.inner.shader_stages, offset, bytes)
        };
    }

    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        unsafe { self.inner.device.cmd_dispatch(self.cmd, x, y, z) };
    }

    fn dispatch_indirect(&mut self, args: &Buffer, offset: u64) {
        unsafe { self.inner.device.cmd_dispatch_indirect(self.cmd, args.raw, offset) };
    }

    fn clear_texture(&mut self, v: TextureView<'_, VkDevice>, at: Layout, value: ClearValue, rects: &[Rect]) {
        use larp_vkfmt::clear;
        let t = v.texture;
        let d = &self.inner.device;
        let image_layout = match at {
            Layout::RenderTarget | Layout::DepthWrite => vk::ImageLayout::ATTACHMENT_OPTIMAL,
            _ => vk::ImageLayout::GENERAL,
        };
        let mut key = t.key(&TextureView { mips: 1, ..v }, Role::Target);
        let (w, h) = ((t.desc.width >> key.mip).max(1), (t.desc.height >> key.mip).max(1));
        let (attachment, color) = if t.desc.format.is_depth() {
            let ClearValue::DepthStencil(z, s) = value else { return };
            let mut aspect = vk::ImageAspectFlags::empty();
            if z.is_some() {
                aspect |= vk::ImageAspectFlags::DEPTH;
            }
            if s.is_some() && t.desc.format.has_stencil() {
                aspect |= vk::ImageAspectFlags::STENCIL;
            }
            let ds = clear::depth(z.unwrap_or(0.0), s.unwrap_or(0));
            (vk::ClearAttachment { aspect_mask: aspect, color_attachment: 0, clear_value: vk::ClearValue { depth_stencil: ds } }, false)
        } else {
            let fmt = v.format.unwrap_or(t.desc.format).dxgi();
            // Integer render targets convert floats as D3D12 does; UAV clears
            // write raw bits through the format's UINT twin.
            let c = match (value, at) {
                (ClearValue::Float(f), Layout::RenderTarget) => clear::rtv(fmt, f),
                (ClearValue::Float(f), _) => clear::uav(fmt, clear::Value::Float(f)),
                (ClearValue::Uint(u), _) => clear::uav(fmt, clear::Value::Uint(u)),
                (ClearValue::DepthStencil(..), _) => None,
            };
            let Some(c) = c else { return };
            key.format = c.vk_format;
            key.swizzle = larp_vkfmt::table::Swizzle::Identity;
            (
                vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::COLOR, color_attachment: 0, clear_value: vk::ClearValue { color: c.value } },
                true,
            )
        };
        let view = t.view(key);
        let att = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(image_layout)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } };
        let mut info = vk::RenderingInfo::default().render_area(area).layer_count(key.layers);
        if color {
            info = info.color_attachments(&att);
        } else {
            if attachment.aspect_mask.contains(vk::ImageAspectFlags::DEPTH) || t.desc.format.is_depth() {
                info = info.depth_attachment(&att[0]);
            }
            if t.desc.format.has_stencil() {
                info = info.stencil_attachment(&att[0]);
            }
        }
        let whole = [Rect { x: 0, y: 0, width: w, height: h }];
        let rects: Vec<vk::ClearRect> = (if rects.is_empty() { &whole[..] } else { rects })
            .iter()
            .map(|r| vk::ClearRect {
                rect: vk::Rect2D { offset: vk::Offset2D { x: r.x, y: r.y }, extent: vk::Extent2D { width: r.width, height: r.height } },
                base_array_layer: 0,
                layer_count: key.layers,
            })
            .collect();
        unsafe {
            d.cmd_begin_rendering(self.cmd, &info);
            if !attachment.aspect_mask.is_empty() {
                d.cmd_clear_attachments(self.cmd, &[attachment], &rects);
            }
            d.cmd_end_rendering(self.cmd);
        }
    }

    fn resolve_texture(&mut self, src: TextureView<'_, VkDevice>, dst: TextureView<'_, VkDevice>, mode: ResolveMode, rect: Option<Rect>) {
        use larp_vkfmt::resolve::{How, Mode, how};
        let d = &self.inner.device;
        let (s, t) = (src.texture, dst.texture);
        let fmt = src.format.unwrap_or(s.desc.format);
        let m = match mode {
            ResolveMode::Average => Mode::Average,
            ResolveMode::Min => Mode::Min,
            ResolveMode::Max => Mode::Max,
        };
        let sk = s.key(&TextureView { mips: 1, layers: 1, format: Some(fmt), ..src }, Role::Target);
        let dk = t.key(&TextureView { mips: 1, layers: 1, format: Some(dst.format.unwrap_or(fmt)), ..dst }, Role::Target);
        let (w, h) = ((s.desc.width >> sk.mip).max(1), (s.desc.height >> sk.mip).max(1));
        let r = rect.unwrap_or(Rect { x: 0, y: 0, width: w, height: h });
        match how(s.desc.format.dxgi(), fmt.dxgi(), m) {
            How::ResolveImage => {
                let sub = |k: &ViewKey| vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: k.mip, base_array_layer: k.layer, layer_count: 1 };
                let region = vk::ImageResolve {
                    src_subresource: sub(&sk),
                    src_offset: vk::Offset3D { x: r.x, y: r.y, z: 0 },
                    dst_subresource: sub(&dk),
                    dst_offset: vk::Offset3D { x: r.x, y: r.y, z: 0 },
                    extent: vk::Extent3D { width: r.width, height: r.height, depth: 1 },
                };
                unsafe {
                    d.cmd_resolve_image(self.cmd, s.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, t.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region])
                };
            }
            How::Attachment(mode) => {
                // A rendering pass with no draws whose end resolves `src`
                // into `dst`; both in GENERAL for it, then back.
                let depth = s.desc.format.is_depth();
                let aspect = if depth { sk.aspect } else { vk::ImageAspectFlags::COLOR };
                let swap = |img: vk::Image, k: &ViewKey, from: vk::ImageLayout, to: vk::ImageLayout| {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                        .old_layout(from)
                        .new_layout(to)
                        .image(img)
                        .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: k.mip, level_count: 1, base_array_layer: k.layer, layer_count: 1 })
                };
                let to_general = [
                    swap(s.raw, &sk, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL),
                    swap(t.raw, &dk, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL),
                ];
                let back = [
                    swap(s.raw, &sk, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
                    swap(t.raw, &dk, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
                ];
                let att = [vk::RenderingAttachmentInfo::default()
                    .image_view(s.view(sk))
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .resolve_mode(mode)
                    .resolve_image_view(t.view(dk))
                    .resolve_image_layout(vk::ImageLayout::GENERAL)];
                let area = vk::Rect2D { offset: vk::Offset2D { x: r.x, y: r.y }, extent: vk::Extent2D { width: r.width, height: r.height } };
                let mut info = vk::RenderingInfo::default().render_area(area).layer_count(1);
                info = if depth { info.depth_attachment(&att[0]) } else { info.color_attachments(&att) };
                unsafe {
                    d.cmd_pipeline_barrier2(self.cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_general));
                    d.cmd_begin_rendering(self.cmd, &info);
                    d.cmd_end_rendering(self.cmd);
                    d.cmd_pipeline_barrier2(self.cmd, &vk::DependencyInfo::default().image_memory_barriers(&back));
                }
            }
            // Average of depth samples needs a shader pass (not ported yet);
            // integer averages are invalid on D3D12 too; DECOMPRESS is nothing.
            How::Shader | How::Invalid | How::Nothing => {}
        }
    }

    fn begin_render(&mut self, desc: &RenderDesc<'_, VkDevice>) {
        let colors: Vec<vk::RenderingAttachmentInfo> = desc
            .colors
            .iter()
            .map(|c| {
                let (load, clear) = match c.load {
                    LoadOp::Load => (vk::AttachmentLoadOp::LOAD, [0.0; 4]),
                    LoadOp::Clear(v) => (vk::AttachmentLoadOp::CLEAR, v),
                    LoadOp::Discard => (vk::AttachmentLoadOp::DONT_CARE, [0.0; 4]),
                };
                vk::RenderingAttachmentInfo::default()
                    .image_view(c.view.texture.view(c.view.texture.key(&c.view, Role::Target)))
                    .image_layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
                    .load_op(load)
                    .store_op(if c.store { vk::AttachmentStoreOp::STORE } else { vk::AttachmentStoreOp::DONT_CARE })
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: clear } })
            })
            .collect();
        let depth = desc.depth.as_ref().map(|d| {
            let (load, clear) = match d.load {
                DepthLoad::Load => (vk::AttachmentLoadOp::LOAD, (0.0, 0)),
                DepthLoad::Clear(z, s) => (vk::AttachmentLoadOp::CLEAR, (z, s)),
                DepthLoad::Discard => (vk::AttachmentLoadOp::DONT_CARE, (0.0, 0)),
            };
            vk::RenderingAttachmentInfo::default()
                .image_view(d.view.texture.view(d.view.texture.key(&d.view, Role::Target)))
                .image_layout(if d.read_only { vk::ImageLayout::READ_ONLY_OPTIMAL } else { vk::ImageLayout::ATTACHMENT_OPTIMAL })
                .load_op(load)
                .store_op(if d.store { vk::AttachmentStoreOp::STORE } else { vk::AttachmentStoreOp::DONT_CARE })
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue { depth: clear.0, stencil: clear.1 as u32 },
                })
        });
        let stencil = desc.depth.as_ref().filter(|d| d.view.texture.desc.format.has_stencil()).and(depth);
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: desc.width, height: desc.height } })
            .layer_count(1)
            .color_attachments(&colors);
        if let Some(d) = depth.as_ref() {
            info = info.depth_attachment(d);
        }
        if let Some(s) = stencil.as_ref() {
            info = info.stencil_attachment(s);
        }
        let tile = self.inner.vrs_tile;
        let mut rate = desc.shading_rate_image.map(|t| {
            vk::RenderingFragmentShadingRateAttachmentInfoKHR::default()
                .image_view(t.view(ViewKey {
                    usage: vk::ImageUsageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR,
                    ..t.key(&TextureView::target(t, 0, 0), Role::Target)
                }))
                .image_layout(vk::ImageLayout::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR)
                .shading_rate_attachment_texel_size(vk::Extent2D { width: tile, height: tile })
        });
        if let Some(r) = rate.as_mut() {
            info = info.push_next(r);
        }
        unsafe { self.inner.device.cmd_begin_rendering(self.cmd, &info) };
    }

    fn end_render(&mut self) {
        unsafe { self.inner.device.cmd_end_rendering(self.cmd) };
    }

    fn set_viewport(&mut self, v: Viewport) {
        // D3D's +Y up: flip with a negative height (Vulkan 1.1 core).
        let vp = [vk::Viewport {
            x: v.x,
            y: v.y + v.height,
            width: v.width,
            height: -v.height,
            min_depth: v.min_depth,
            max_depth: v.max_depth,
        }];
        unsafe { self.inner.device.cmd_set_viewport(self.cmd, 0, &vp) };
    }

    fn set_scissor(&mut self, r: Rect) {
        let s = [vk::Rect2D { offset: vk::Offset2D { x: r.x, y: r.y }, extent: vk::Extent2D { width: r.width, height: r.height } }];
        unsafe { self.inner.device.cmd_set_scissor(self.cmd, 0, &s) };
    }

    fn set_index_buffer(&mut self, b: &Buffer, offset: u64, f: IndexFormat) {
        let t = match f {
            IndexFormat::U16 => vk::IndexType::UINT16,
            IndexFormat::U32 => vk::IndexType::UINT32,
        };
        unsafe { self.inner.device.cmd_bind_index_buffer(self.cmd, b.raw, offset, t) };
    }

    fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        unsafe { self.inner.device.cmd_draw(self.cmd, vertices, instances, first_vertex, first_instance) };
    }

    fn draw_indexed(&mut self, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32) {
        unsafe { self.inner.device.cmd_draw_indexed(self.cmd, indices, instances, first_index, base_vertex, first_instance) };
    }

    fn draw_indirect(&mut self, args: &Buffer, offset: u64, count: u32) {
        unsafe { self.inner.device.cmd_draw_indirect(self.cmd, args.raw, offset, count, 16) };
    }

    fn draw_indexed_indirect(&mut self, args: &Buffer, offset: u64, count: u32) {
        unsafe { self.inner.device.cmd_draw_indexed_indirect(self.cmd, args.raw, offset, count, 20) };
    }

    fn draw_indirect_count(&mut self, args: &Buffer, offset: u64, max: u32, stride: u32, count: Option<IndirectCount<'_, VkDevice>>) {
        let d = &self.inner.device;
        unsafe {
            match count {
                None => d.cmd_draw_indirect(self.cmd, args.raw, offset, max, stride),
                Some(c) => d.cmd_draw_indirect_count(self.cmd, args.raw, offset, c.buffer.raw, c.offset, max, stride),
            }
        }
    }

    fn draw_indexed_indirect_count(
        &mut self,
        args: &Buffer,
        offset: u64,
        max: u32,
        stride: u32,
        count: Option<IndirectCount<'_, VkDevice>>,
    ) {
        let d = &self.inner.device;
        unsafe {
            match count {
                None => d.cmd_draw_indexed_indirect(self.cmd, args.raw, offset, max, stride),
                Some(c) => d.cmd_draw_indexed_indirect_count(self.cmd, args.raw, offset, c.buffer.raw, c.offset, max, stride),
            }
        }
    }

    fn draw_mesh(&mut self, x: u32, y: u32, z: u32) {
        let m = self.inner.mesh.as_ref().expect("a mesh draw without VK_EXT_mesh_shader");
        unsafe { m.cmd_draw_mesh_tasks(self.cmd, x, y, z) };
    }

    fn draw_mesh_indirect_count(
        &mut self,
        args: &Buffer,
        offset: u64,
        max: u32,
        stride: u32,
        count: Option<IndirectCount<'_, VkDevice>>,
    ) {
        let m = self.inner.mesh.as_ref().expect("a mesh draw without VK_EXT_mesh_shader");
        unsafe {
            match count {
                None => m.cmd_draw_mesh_tasks_indirect(self.cmd, args.raw, offset, max, stride),
                Some(c) => m.cmd_draw_mesh_tasks_indirect_count(self.cmd, args.raw, offset, c.buffer.raw, c.offset, max, stride),
            }
        }
    }

    fn set_vertex_buffers(&mut self, first: u32, views: &[VertexBuffer<'_, VkDevice>]) {
        let buffers: Vec<vk::Buffer> = views.iter().map(|v| v.buffer.raw).collect();
        let offsets: Vec<u64> = views.iter().map(|v| v.offset).collect();
        let sizes: Vec<u64> = views.iter().map(|v| v.size).collect();
        let strides: Vec<u64> = views.iter().map(|v| u64::from(v.stride)).collect();
        unsafe { self.inner.device.cmd_bind_vertex_buffers2(self.cmd, first, &buffers, &offsets, Some(&sizes), Some(&strides)) };
    }

    fn set_primitive(&mut self, p: Primitive) {
        let t = match p {
            Primitive::PointList => vk::PrimitiveTopology::POINT_LIST,
            Primitive::LineList => vk::PrimitiveTopology::LINE_LIST,
            Primitive::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
            Primitive::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
            Primitive::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
            Primitive::LineListAdj => vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY,
            Primitive::LineStripAdj => vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY,
            Primitive::TriangleListAdj => vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY,
            Primitive::TriangleStripAdj => vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY,
        };
        self.primitive_set = true;
        unsafe { self.inner.device.cmd_set_primitive_topology(self.cmd, t) };
    }

    fn set_stencil_ref(&mut self, reference: u32) {
        unsafe { self.inner.device.cmd_set_stencil_reference(self.cmd, vk::StencilFaceFlags::FRONT_AND_BACK, reference) };
    }

    fn set_blend_factor(&mut self, factor: [f32; 4]) {
        unsafe { self.inner.device.cmd_set_blend_constants(self.cmd, &factor) };
    }

    fn set_depth_bounds(&mut self, min: f32, max: f32) {
        unsafe { self.inner.device.cmd_set_depth_bounds(self.cmd, min, max) };
    }

    fn reset_queries(&mut self, pool: &QueryPool, first: u32, count: u32) {
        unsafe { self.inner.device.cmd_reset_query_pool(self.cmd, pool.raw, first, count) };
    }

    fn set_shading_rate(&mut self, rate: ShadingRate, combiners: [ShadingCombiner; 2]) {
        let Some(f) = &self.inner.vrs else {
            return;
        };
        let (width, height) = rate.size();
        let op = |c: ShadingCombiner| match c {
            ShadingCombiner::Passthrough => vk::FragmentShadingRateCombinerOpKHR::KEEP,
            ShadingCombiner::Override => vk::FragmentShadingRateCombinerOpKHR::REPLACE,
            ShadingCombiner::Min => vk::FragmentShadingRateCombinerOpKHR::MIN,
            ShadingCombiner::Max => vk::FragmentShadingRateCombinerOpKHR::MAX,
            ShadingCombiner::Sum => vk::FragmentShadingRateCombinerOpKHR::MUL,
        };
        unsafe { (f.fp().cmd_set_fragment_shading_rate_khr)(self.cmd, &vk::Extent2D { width, height }, &combiners.map(op)) };
    }

    fn begin_query(&mut self, pool: &QueryPool, index: u32) {
        debug_assert_eq!(pool.kind, QueryKind::Occlusion);
        let flags = if self.inner.occlusion_precise { vk::QueryControlFlags::PRECISE } else { vk::QueryControlFlags::empty() };
        unsafe { self.inner.device.cmd_begin_query(self.cmd, pool.raw, index, flags) };
    }

    fn end_query(&mut self, pool: &QueryPool, index: u32) {
        unsafe { self.inner.device.cmd_end_query(self.cmd, pool.raw, index) };
    }

    fn timestamp(&mut self, pool: &QueryPool, index: u32) {
        debug_assert_eq!(pool.kind, QueryKind::Timestamp);
        unsafe {
            self.inner.device.cmd_write_timestamp2(self.cmd, vk::PipelineStageFlags2::ALL_COMMANDS, pool.raw, index)
        };
    }

    fn resolve_queries(&mut self, pool: &QueryPool, first: u32, count: u32, dst: &Buffer, offset: u64) {
        unsafe {
            self.inner.device.cmd_copy_query_pool_results(
                self.cmd,
                pool.raw,
                first,
                count,
                dst.raw,
                offset,
                8,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        };
    }

    fn begin_marker(&mut self, text: &str) {
        if let Some(d) = &self.inner.debug {
            let c = CString::new(text).unwrap_or_default();
            let label = vk::DebugUtilsLabelEXT::default().label_name(&c);
            unsafe { d.cmd_begin_debug_utils_label(self.cmd, &label) };
        }
    }

    fn end_marker(&mut self) {
        if let Some(d) = &self.inner.debug {
            unsafe { d.cmd_end_debug_utils_label(self.cmd) };
        }
    }
}


/// The DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT memory type on the
/// largest heap, if that heap is past 256 MiB (a resizable BAR, not the
/// legacy 256 MiB window): the type and its heap's bytes.
fn gpu_upload_type(p: &vk::PhysicalDeviceMemoryProperties) -> Option<(u32, u64)> {
    use vk::MemoryPropertyFlags as M;
    let want = M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT;
    (0..p.memory_type_count)
        .filter(|&i| p.memory_types[i as usize].property_flags.contains(want))
        .map(|i| (i, p.memory_heaps[p.memory_types[i as usize].heap_index as usize].size))
        .filter(|&(_, bytes)| bytes > 256 << 20)
        .max_by_key(|&(_, bytes)| bytes)
}

fn sparse_image_info(desc: &TextureDesc) -> vk::ImageCreateInfo<'static> {
    image_info(desc).flags(vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY)
}

/// Title pipelines from D3D12 stream subobjects (P2/V2).
pub mod pipe;
