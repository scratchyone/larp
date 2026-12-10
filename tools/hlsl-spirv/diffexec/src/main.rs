//! Differential execution of two SPIR-V compute modules that share one
//! interface (the same descriptor sets and bindings): each runs on the same
//! deterministic inputs, and every resource the shaders can write is read
//! back and compared bit for bit.
//!
//! `diffexec <a.spv> <b.spv> <a.reflect.json> [seeds, default 16]`
//!
//! The interface comes from `spirv-cross --reflect` of module a. Inputs are
//! chosen to keep the passes' loops short and their maths finite: constant
//! buffers hold 0, 1 or small integers where a member is an integer (so flags
//! take both sides across seeds) and values in
//! [0, 2) where it is a float; raw and structured buffers hold small integers;
//! float images and texel buffers hold values in [0, 1), integer ones small
//! integers. The grid covers 64 x 64 x 1 threads.
//!
//! Prints `same <bytes>` (exit 0), `differ ...` (exit 1), `error ...` (exit 2) or
//! `nondeterministic ...` (exit 3: module a disagrees with itself).

use std::collections::BTreeMap;

use anyhow::{Context, Result, anyhow, bail};
use ash::vk;
use serde_json::Value;

const IMG: u32 = 64;
const LAYERS: u32 = 4;
const TEXELS: u64 = 1 << 16;
const SSBO: u64 = 1 << 20;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn small(&mut self) -> u32 {
        self.next() % 64
    }
    /// A constant's integer: 0 three times in eight, 1 once, else small, so
    /// flags and modes take both sides across seeds.
    fn knob(&mut self) -> u32 {
        match self.next() % 8 {
            0..=2 => 0,
            3 => 1,
            _ => self.small(),
        }
    }
    fn unit(&mut self) -> u32 {
        ((self.next() >> 8) as f32 / (1u32 << 24) as f32).to_bits()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Ubo,
    Ssbo,
    StorageImage,
    SampledImage,
    StorageTexel,
    UniformTexel,
    Sampler,
}

#[derive(Clone, Debug)]
struct Res {
    set: u32,
    binding: u32,
    kind: Kind,
    count: u32,
    dim: u32,
    layered: bool,
    format: vk::Format,
    block: u64,
    ty: String,
}

fn parse(refl: &Value) -> Result<Vec<Res>> {
    if refl["acceleration_structures"].as_array().is_some_and(|a| !a.is_empty()) {
        bail!("acceleration structure (not covered)");
    }
    if refl["textures"].as_array().is_some_and(|a| !a.is_empty()) {
        bail!("combined image sampler (not covered)");
    }
    let mut out = Vec::new();
    for (key, kind) in [
        ("ubos", Kind::Ubo),
        ("ssbos", Kind::Ssbo),
        ("images", Kind::StorageImage),
        ("separate_images", Kind::SampledImage),
        ("separate_samplers", Kind::Sampler),
    ] {
        for r in refl[key].as_array().into_iter().flatten() {
            let ty = r["type"].as_str().unwrap_or("").to_string();
            let buffer = ty.contains("Buffer");
            let kind = match (kind, buffer) {
                (Kind::StorageImage, true) => Kind::StorageTexel,
                (Kind::SampledImage, true) => Kind::UniformTexel,
                (k, _) => k,
            };
            let count = r["array"].as_array().and_then(|a| a.first()).and_then(Value::as_u64).unwrap_or(1) as u32;
            if count == 0 {
                bail!("runtime descriptor array (not covered)");
            }
            let int = ty.starts_with('u') || ty.starts_with('i');
            let dim = if buffer {
                0
            } else if ty.contains("1D") {
                1
            } else if ty.contains("3D") {
                3
            } else if ty.contains("Cube") {
                bail!("cube image (not covered)")
            } else {
                2
            };
            let format = match (kind, r["format"].as_str()) {
                (Kind::StorageImage | Kind::StorageTexel, Some(f)) => storage_format(f)?,
                (Kind::StorageImage | Kind::StorageTexel, None) => {
                    if int { vk::Format::R32_UINT } else { vk::Format::R32G32B32A32_SFLOAT }
                }
                _ if int => vk::Format::R32G32B32A32_UINT,
                (Kind::UniformTexel, _) => vk::Format::R32G32B32A32_SFLOAT,
                _ => vk::Format::R16G16B16A16_SFLOAT,
            };
            out.push(Res {
                set: r["set"].as_u64().unwrap_or(0) as u32,
                binding: r["binding"].as_u64().unwrap_or(0) as u32,
                kind,
                count,
                dim,
                layered: ty.contains("Array"),
                format,
                block: r["block_size"].as_u64().unwrap_or(0),
                ty,
            });
        }
    }
    out.sort_by_key(|r| (r.set, r.binding));
    Ok(out)
}

fn storage_format(f: &str) -> Result<vk::Format> {
    Ok(match f {
        "rgba32f" => vk::Format::R32G32B32A32_SFLOAT,
        "rgba16f" => vk::Format::R16G16B16A16_SFLOAT,
        "rg32f" => vk::Format::R32G32_SFLOAT,
        "rg16f" => vk::Format::R16G16_SFLOAT,
        "r32f" => vk::Format::R32_SFLOAT,
        "r16f" => vk::Format::R16_SFLOAT,
        "r11f_g11f_b10f" => vk::Format::B10G11R11_UFLOAT_PACK32,
        "rgba8" => vk::Format::R8G8B8A8_UNORM,
        "rgb10_a2" => vk::Format::A2B10G10R10_UNORM_PACK32,
        "r8" => vk::Format::R8_UNORM,
        "rg8" => vk::Format::R8G8_UNORM,
        "r32ui" => vk::Format::R32_UINT,
        "rg32ui" => vk::Format::R32G32_UINT,
        "rgba32ui" => vk::Format::R32G32B32A32_UINT,
        "r32i" => vk::Format::R32_SINT,
        "r16ui" => vk::Format::R16_UINT,
        "r8ui" => vk::Format::R8_UINT,
        "rgba16ui" => vk::Format::R16G16B16A16_UINT,
        _ => bail!("storage format {f} (not covered)"),
    })
}

fn texel_bytes(f: vk::Format) -> u64 {
    match f {
        vk::Format::R32G32B32A32_SFLOAT | vk::Format::R32G32B32A32_UINT => 16,
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32_SFLOAT | vk::Format::R32G32_UINT | vk::Format::R16G16B16A16_UINT => 8,
        vk::Format::R8_UNORM | vk::Format::R8_UINT => 1,
        vk::Format::R16_SFLOAT | vk::Format::R16_UINT | vk::Format::R8G8_UNORM => 2,
        _ => 4,
    }
}

/// Texels of `f`: float formats from [0, 1), integer ones small.
fn texel_fill(f: vk::Format, rng: &mut Rng, bytes: &mut [u8]) {
    let half = |x: f32| -> u16 {
        let b = x.to_bits();
        let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
        if x == 0.0 || e <= 0 { 0 } else { ((e as u32) << 10 | ((b >> 13) & 0x3ff)) as u16 }
    };
    match f {
        vk::Format::R32G32B32A32_SFLOAT | vk::Format::R32G32_SFLOAT | vk::Format::R32_SFLOAT => {
            for c in bytes.chunks_mut(4) {
                c.copy_from_slice(&rng.unit().to_le_bytes());
            }
        }
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::R16G16_SFLOAT | vk::Format::R16_SFLOAT => {
            for c in bytes.chunks_mut(2) {
                c.copy_from_slice(&half(f32::from_bits(rng.unit())).to_le_bytes());
            }
        }
        vk::Format::R32G32B32A32_UINT | vk::Format::R32G32_UINT | vk::Format::R32_UINT | vk::Format::R32_SINT => {
            for c in bytes.chunks_mut(4) {
                c.copy_from_slice(&rng.small().to_le_bytes());
            }
        }
        vk::Format::R16_UINT | vk::Format::R16G16B16A16_UINT => {
            for c in bytes.chunks_mut(2) {
                c.copy_from_slice(&(rng.small() as u16).to_le_bytes());
            }
        }
        _ => {
            for b in bytes.iter_mut() {
                *b = rng.next() as u8;
            }
        }
    }
}

/// A constant buffer: each member's words by its type (recursing into structs).
fn fill_block(refl: &Value, ty: &str, base: u64, end: u64, rng: &mut Rng, out: &mut [u8]) {
    let t = &refl["types"][ty];
    if let Some(members) = t["members"].as_array() {
        for (i, m) in members.iter().enumerate() {
            let off = base + m["offset"].as_u64().unwrap_or(0);
            let next = members.get(i + 1).and_then(|n| n["offset"].as_u64()).map_or(end, |o| base + o);
            fill_block(refl, m["type"].as_str().unwrap_or("float"), off, next.min(end), rng, out);
        }
        return;
    }
    let int = ty.starts_with('u') || ty.starts_with('i') || ty.starts_with('b');
    let mut o = base & !3;
    while o + 4 <= end.min(out.len() as u64) {
        let w = if int { rng.knob() } else { (f32::from_bits(rng.unit()) * 2.0).to_bits() };
        out[o as usize..o as usize + 4].copy_from_slice(&w.to_le_bytes());
        o += 4;
    }
}

struct Gpu {
    _entry: ash::Entry,
    _instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    mem: vk::PhysicalDeviceMemoryProperties,
}

impl Gpu {
    fn new() -> Result<Gpu> {
        let entry = unsafe { ash::Entry::load() }?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }?;
        let pdev = *unsafe { instance.enumerate_physical_devices() }?.first().ok_or_else(|| anyhow!("no device"))?;
        let family = unsafe { instance.get_physical_device_queue_family_properties(pdev) }
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| anyhow!("no compute queue"))? as u32;
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
        unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
        let core = f2.features;
        let t = |b: vk::Bool32| b == vk::TRUE;
        let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
            .scalar_block_layout(t(f12.scalar_block_layout))
            .uniform_buffer_standard_layout(t(f12.uniform_buffer_standard_layout))
            .shader_float16(t(f12.shader_float16))
            .storage_buffer8_bit_access(t(f12.storage_buffer8_bit_access))
            .vulkan_memory_model(t(f12.vulkan_memory_model))
            .vulkan_memory_model_device_scope(t(f12.vulkan_memory_model_device_scope))
            .shader_sampled_image_array_non_uniform_indexing(t(f12.shader_sampled_image_array_non_uniform_indexing))
            .shader_storage_image_array_non_uniform_indexing(t(f12.shader_storage_image_array_non_uniform_indexing))
            .shader_storage_buffer_array_non_uniform_indexing(t(f12.shader_storage_buffer_array_non_uniform_indexing))
            .shader_uniform_texel_buffer_array_non_uniform_indexing(t(f12.shader_uniform_texel_buffer_array_non_uniform_indexing))
            .shader_storage_texel_buffer_array_non_uniform_indexing(t(f12.shader_storage_texel_buffer_array_non_uniform_indexing))
            .runtime_descriptor_array(t(f12.runtime_descriptor_array));
        let mut e13 = vk::PhysicalDeviceVulkan13Features::default()
            .maintenance4(t(f13.maintenance4))
            .shader_demote_to_helper_invocation(t(f13.shader_demote_to_helper_invocation))
            .subgroup_size_control(t(f13.subgroup_size_control));
        let ecore = vk::PhysicalDeviceFeatures::default()
            .shader_int64(t(core.shader_int64))
            .shader_int16(t(core.shader_int16))
            .shader_float64(t(core.shader_float64))
            .shader_storage_image_read_without_format(t(core.shader_storage_image_read_without_format))
            .shader_storage_image_write_without_format(t(core.shader_storage_image_write_without_format))
            .shader_image_gather_extended(t(core.shader_image_gather_extended));
        let prio = [1.0];
        let qi = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&qi).enabled_features(&ecore).push_next(&mut e12).push_next(&mut e13);
        let device = unsafe { instance.create_device(pdev, &info, None) }?;
        let queue = unsafe { device.get_device_queue(family, 0) };
        let mem = unsafe { instance.get_physical_device_memory_properties(pdev) };
        Ok(Gpu { _entry: entry, _instance: instance, device, queue, family, mem })
    }

    fn memory(&self, req: vk::MemoryRequirements, host: bool) -> Result<vk::DeviceMemory> {
        let want = if host { vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT } else { vk::MemoryPropertyFlags::empty() };
        let idx = (0..self.mem.memory_type_count)
            .find(|&i| req.memory_type_bits & (1 << i) != 0 && self.mem.memory_types[i as usize].property_flags.contains(want))
            .ok_or_else(|| anyhow!("no memory type"))?;
        Ok(unsafe { self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(idx), None) }?)
    }

    fn buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, *mut u8)> {
        let b = unsafe { self.device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None) }?;
        let req = unsafe { self.device.get_buffer_memory_requirements(b) };
        let m = self.memory(req, true)?;
        unsafe { self.device.bind_buffer_memory(b, m, 0) }?;
        let p = unsafe { self.device.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }? as *mut u8;
        Ok((b, p))
    }
}

enum Obj {
    Buf { buf: vk::Buffer, ptr: *mut u8, size: u64, view: Option<vk::BufferView>, written: bool },
    Img { img: vk::Image, view: vk::ImageView, staging: vk::Buffer, ptr: *mut u8, size: u64, extent: vk::Extent3D, layers: u32, written: bool },
    Smp(vk::Sampler),
}

fn dtype(k: Kind) -> vk::DescriptorType {
    match k {
        Kind::Ubo => vk::DescriptorType::UNIFORM_BUFFER,
        Kind::Ssbo => vk::DescriptorType::STORAGE_BUFFER,
        Kind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
        Kind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        Kind::StorageTexel => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        Kind::UniformTexel => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        Kind::Sampler => vk::DescriptorType::SAMPLER,
    }
}

/// The writable resources after the dispatch, each with its bytes before it.
fn run(gpu: &Gpu, spv: &[u8], res: &[Res], refl: &Value, seed: u64) -> Result<Vec<(String, Vec<u8>, Vec<u8>)>> {
    let d = &gpu.device;
    let words: Vec<u32> = spv.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }?;
    let mut sets: BTreeMap<u32, Vec<vk::DescriptorSetLayoutBinding>> = BTreeMap::new();
    for r in res {
        sets.entry(r.set).or_default().push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(r.binding)
                .descriptor_type(dtype(r.kind))
                .descriptor_count(r.count)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        );
    }
    let max_set = sets.keys().copied().max().unwrap_or(0);
    let mut layouts = Vec::new();
    for s in 0..=max_set {
        let b = sets.get(&s).cloned().unwrap_or_default();
        layouts.push(unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b), None) }?);
    }
    let playout = unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None) }?;
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    let pipe = unsafe {
        d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(playout)], None)
    }
    .map_err(|(_, e)| anyhow!("pipeline: {e:?}"))?[0];

    let sizes: Vec<vk::DescriptorPoolSize> = [
        Kind::Ubo,
        Kind::Ssbo,
        Kind::StorageImage,
        Kind::SampledImage,
        Kind::StorageTexel,
        Kind::UniformTexel,
        Kind::Sampler,
    ]
    .iter()
    .map(|&k| vk::DescriptorPoolSize { ty: dtype(k), descriptor_count: 512 })
    .collect();
    let pool = unsafe { d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(64).pool_sizes(&sizes), None) }?;
    let dsets = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)) }?;
    let cpool = unsafe { d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None) }?;
    let cmd = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cpool).command_buffer_count(1)) }?[0];
    unsafe { d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()) }?;
    let all = vk::PipelineStageFlags::ALL_COMMANDS;

    let mut rng = Rng(seed);
    let mut objs: Vec<(String, Obj, Vec<u8>)> = Vec::new();
    for r in res {
        for e in 0..r.count {
            let name = format!("set{} binding{}[{e}] {:?} {}", r.set, r.binding, r.kind, r.ty);
            let obj = match r.kind {
                Kind::Ubo => {
                    let size = r.block.max(16).next_multiple_of(256);
                    let (buf, ptr) = gpu.buffer(size, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
                    let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, size as usize) };
                    bytes.fill(0);
                    fill_block(refl, &r.ty, 0, r.block, &mut rng, bytes);
                    Obj::Buf { buf, ptr, size, view: None, written: false }
                }
                Kind::Ssbo => {
                    let (buf, ptr) = gpu.buffer(SSBO, vk::BufferUsageFlags::STORAGE_BUFFER)?;
                    let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, SSBO as usize) };
                    for c in bytes.chunks_mut(4) {
                        c.copy_from_slice(&rng.small().to_le_bytes());
                    }
                    Obj::Buf { buf, ptr, size: SSBO, view: None, written: true }
                }
                Kind::StorageTexel | Kind::UniformTexel => {
                    let size = TEXELS * texel_bytes(r.format);
                    let usage = if r.kind == Kind::StorageTexel {
                        vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
                    } else {
                        vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
                    };
                    let (buf, ptr) = gpu.buffer(size, usage)?;
                    texel_fill(r.format, &mut rng, unsafe { std::slice::from_raw_parts_mut(ptr, size as usize) });
                    let view = unsafe { d.create_buffer_view(&vk::BufferViewCreateInfo::default().buffer(buf).format(r.format).range(vk::WHOLE_SIZE), None) }
                        .with_context(|| format!("texel view {:?}", r.format))?;
                    Obj::Buf { buf, ptr, size, view: Some(view), written: r.kind == Kind::StorageTexel }
                }
                Kind::StorageImage | Kind::SampledImage => {
                    let e2 = vk::Extent3D { width: IMG, height: IMG, depth: 1 };
                    let (ty, vty, extent, layers) = match (r.dim, r.layered) {
                        (1, false) => (vk::ImageType::TYPE_1D, vk::ImageViewType::TYPE_1D, vk::Extent3D { width: IMG, height: 1, depth: 1 }, 1),
                        (1, true) => (vk::ImageType::TYPE_1D, vk::ImageViewType::TYPE_1D_ARRAY, vk::Extent3D { width: IMG, height: 1, depth: 1 }, LAYERS),
                        (3, _) => (vk::ImageType::TYPE_3D, vk::ImageViewType::TYPE_3D, vk::Extent3D { width: IMG, height: IMG, depth: LAYERS }, 1),
                        (_, true) => (vk::ImageType::TYPE_2D, vk::ImageViewType::TYPE_2D_ARRAY, e2, LAYERS),
                        _ => (vk::ImageType::TYPE_2D, vk::ImageViewType::TYPE_2D, e2, 1),
                    };
                    let usage = if r.kind == Kind::StorageImage { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::SAMPLED }
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::TRANSFER_SRC;
                    let img = unsafe {
                        d.create_image(
                            &vk::ImageCreateInfo::default()
                                .image_type(ty)
                                .format(r.format)
                                .extent(extent)
                                .mip_levels(1)
                                .array_layers(layers)
                                .samples(vk::SampleCountFlags::TYPE_1)
                                .tiling(vk::ImageTiling::OPTIMAL)
                                .usage(usage),
                            None,
                        )
                    }
                    .with_context(|| format!("image {:?}", r.format))?;
                    let req = unsafe { d.get_image_memory_requirements(img) };
                    let m = gpu.memory(req, false)?;
                    unsafe { d.bind_image_memory(img, m, 0) }?;
                    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: layers };
                    let view = unsafe { d.create_image_view(&vk::ImageViewCreateInfo::default().image(img).view_type(vty).format(r.format).subresource_range(range), None) }?;
                    let size = u64::from(extent.width * extent.height * extent.depth * layers) * texel_bytes(r.format);
                    let (staging, ptr) = gpu.buffer(size, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)?;
                    texel_fill(r.format, &mut rng, unsafe { std::slice::from_raw_parts_mut(ptr, size as usize) });
                    let layout = if r.kind == Kind::StorageImage { vk::ImageLayout::GENERAL } else { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL };
                    let to = |old, new| {
                        vk::ImageMemoryBarrier::default()
                            .image(img)
                            .old_layout(old)
                            .new_layout(new)
                            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                            .subresource_range(range)
                    };
                    let copy = vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: layers })
                        .image_extent(extent);
                    unsafe {
                        d.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &[], &[], &[to(vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL)]);
                        d.cmd_copy_buffer_to_image(cmd, staging, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[copy]);
                        d.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &[], &[], &[to(vk::ImageLayout::TRANSFER_DST_OPTIMAL, layout)]);
                    }
                    Obj::Img { img, view, staging, ptr, size, extent, layers, written: r.kind == Kind::StorageImage }
                }
                Kind::Sampler => Obj::Smp(unsafe {
                    d.create_sampler(
                        &vk::SamplerCreateInfo::default()
                            .mag_filter(vk::Filter::LINEAR)
                            .min_filter(vk::Filter::LINEAR)
                            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                            .max_lod(16.0),
                        None,
                    )
                }?),
            };
            let set = dsets[r.set as usize];
            let w = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(r.binding).dst_array_element(e).descriptor_type(dtype(r.kind));
            match &obj {
                Obj::Buf { buf, view: None, size, .. } => {
                    let bi = [vk::DescriptorBufferInfo { buffer: *buf, offset: 0, range: *size }];
                    unsafe { d.update_descriptor_sets(&[w.buffer_info(&bi)], &[]) };
                }
                Obj::Buf { view: Some(v), .. } => {
                    let tv = [*v];
                    unsafe { d.update_descriptor_sets(&[w.texel_buffer_view(&tv)], &[]) };
                }
                Obj::Img { view, .. } => {
                    let layout = if r.kind == Kind::StorageImage { vk::ImageLayout::GENERAL } else { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL };
                    let ii = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: *view, image_layout: layout }];
                    unsafe { d.update_descriptor_sets(&[w.image_info(&ii)], &[]) };
                }
                Obj::Smp(s) => {
                    let ii = [vk::DescriptorImageInfo { sampler: *s, ..Default::default() }];
                    unsafe { d.update_descriptor_sets(&[w.image_info(&ii)], &[]) };
                }
            }
            let before = match &obj {
                Obj::Buf { ptr, size, written: true, .. } | Obj::Img { ptr, size, written: true, .. } => {
                    unsafe { std::slice::from_raw_parts(*ptr, *size as usize) }.to_vec()
                }
                _ => Vec::new(),
            };
            objs.push((name, obj, before));
        }
    }

    let wg = refl["entryPoints"][0]["workgroup_size"].as_array().ok_or_else(|| anyhow!("no workgroup size"))?;
    let wg: Vec<u32> = wg.iter().map(|v| v.as_u64().unwrap_or(1) as u32).collect();
    let groups = [64u32.div_ceil(wg[0].max(1)), 64u32.div_ceil(wg[1].max(1)), 1];
    unsafe {
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
        d.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &mb, &[], &[]);
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, playout, 0, &dsets, &[]);
        d.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
        d.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &mb, &[], &[]);
        for (_, o, _) in &objs {
            if let Obj::Img { img, staging, extent, layers, written: true, .. } = o {
                let copy = vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: *layers })
                    .image_extent(*extent);
                d.cmd_copy_image_to_buffer(cmd, *img, vk::ImageLayout::GENERAL, *staging, &[copy]);
            }
        }
        d.cmd_pipeline_barrier(cmd, all, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &mb, &[], &[]);
        d.end_command_buffer(cmd)?;
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        let cb = [cmd];
        d.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cb)], fence)?;
        d.wait_for_fences(&[fence], true, 120_000_000_000)?;
    }
    let mut out = Vec::new();
    for (name, o, before) in objs {
        match o {
            Obj::Buf { ptr, size, written: true, .. } | Obj::Img { ptr, size, written: true, .. } => {
                out.push((name, unsafe { std::slice::from_raw_parts(ptr, size as usize) }.to_vec(), before));
            }
            _ => {}
        }
    }
    Ok(out)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let code = match (|| -> Result<i32> {
        if args.len() < 4 {
            bail!("usage: diffexec a.spv b.spv a.reflect.json [seed]");
        }
        let a = std::fs::read(&args[1])?;
        let b = std::fs::read(&args[2])?;
        let refl: Value = serde_json::from_slice(&std::fs::read(&args[3])?)?;
        let seeds: u64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(16);
        let res = parse(&refl)?;
        let gpu = Gpu::new()?;
        let (mut total, mut changed, mut bad) = (0usize, 0usize, Vec::new());
        for seed in 1..=seeds {
            let seed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let ra = run(&gpu, &a, &res, &refl, seed).context("module a")?;
            let rb = run(&gpu, &b, &res, &refl, seed).context("module b")?;
            // Module a again: a pass whose writes race on these inputs is not
            // deterministic, and then a difference says nothing of b.
            let ra2 = run(&gpu, &a, &res, &refl, seed).context("module a, again")?;
            if ra.iter().zip(&ra2).any(|(x, y)| x.1 != y.1) {
                println!("nondeterministic: module a differs from itself on seed {seed:#x} (racing writes on these inputs)");
                return Ok(3);
            }
            if ra.is_empty() {
                println!("error nothing writable");
                return Ok(2);
            }
            for ((name, x, x0), (_, y, _)) in ra.iter().zip(&rb) {
                total += x.len();
                changed += (0..x.len() / 4).filter(|&i| x[i * 4..i * 4 + 4] != x0[i * 4..i * 4 + 4]).count();
                let diff: Vec<usize> = (0..x.len() / 4).filter(|&i| x[i * 4..i * 4 + 4] != y[i * 4..i * 4 + 4]).collect();
                if let Some(&first) = diff.first() {
                    let w = |v: &[u8]| u32::from_le_bytes(v[first * 4..first * 4 + 4].try_into().unwrap());
                    bad.push(format!("seed {seed:#x} {name}: {} words differ, first at byte {} ({:#010x} vs {:#010x})", diff.len(), first * 4, w(x), w(y)));
                }
            }
        }
        if bad.is_empty() {
            // `written`: words the dispatches changed (0 means the inputs exercised nothing).
            println!("same {total} written {changed} seeds {seeds}");
            Ok(0)
        } else {
            println!("differ written {changed} seeds {seeds}: {}", bad.join("; "));
            Ok(1)
        }
    })() {
        Ok(c) => c,
        Err(e) => {
            println!("error {e:#}");
            2
        }
    };
    std::process::exit(code);
}
