//! The title layout (V1-abi v2 §3a/§6): what translated programs bind.
//!
//! Set 0, one descriptor buffer: an array of images per class (larp-spirv's
//! `image::Class`, bindings 0-9) and numeric type (+16 unsigned, +32 signed),
//! and samplers at binding 10, every array indexed by title slot. Set 1: a
//! pipeline's static samplers, embedded in its own set layout (binding 0, in
//! the order the program lists them), so they take no buffer space and need
//! no per-pipeline writes. Push data: one range of [`PUSH_BYTES`] over every
//! stage; V1-abi §4b's per-stage blocks are offsets inside it.

use anyhow::{Context, anyhow, bail};
use ash::vk;

use super::{Buffer, DescriptorHeap, List, Pipeline, Role, VkDevice};
use crate::*;

/// larp-spirv's image classes: (binding, view type, storage).
const CLASSES: [(u32, vk::ImageViewType, bool); 10] = [
    (0, vk::ImageViewType::TYPE_2D, false),
    (1, vk::ImageViewType::TYPE_2D_ARRAY, false),
    (2, vk::ImageViewType::TYPE_3D, false),
    (3, vk::ImageViewType::TYPE_2D, true),
    (4, vk::ImageViewType::TYPE_2D_ARRAY, true),
    (5, vk::ImageViewType::TYPE_3D, true),
    (6, vk::ImageViewType::TYPE_1D, false),
    (7, vk::ImageViewType::TYPE_1D_ARRAY, false),
    (8, vk::ImageViewType::TYPE_1D, true),
    (9, vk::ImageViewType::TYPE_1D_ARRAY, true),
];
pub(crate) const SAMPLER_BINDING: u32 = 10;
pub(crate) const STATIC_SAMPLER_SET: u32 = 1;

pub(crate) struct Title {
    pub(crate) set: vk::DescriptorSetLayout,
    /// Set 0 only: the layout heaps are bound through.
    pub(crate) layout: vk::PipelineLayout,
    /// Offset of each binding in the set (by binding number, 0..42).
    offsets: Vec<u64>,
    size: u64,
    slots: (u32, u32),
}

impl Title {
    pub(crate) fn new(i: &super::Inner, slots: (u32, u32), limits: &vk::PhysicalDeviceLimits) -> Result<Self> {
        let (views, samplers) = slots;
        let samplers = samplers.max(1);
        // 15 sampled and 15 storage arrays of `views` each, in one stage's reach.
        let need_sampled = views as u64 * 15;
        let need_storage = views as u64 * 15;
        if need_sampled > limits.max_per_stage_descriptor_sampled_images as u64
            || need_storage > limits.max_per_stage_descriptor_storage_images as u64
            || need_sampled + need_storage + samplers as u64 > limits.max_per_stage_resources as u64
        {
            bail!(
                "title layout of {views} view slots needs {need_sampled} sampled + {need_storage} storage images per stage; \
                 the device allows {} + {} ({} resources)",
                limits.max_per_stage_descriptor_sampled_images,
                limits.max_per_stage_descriptor_storage_images,
                limits.max_per_stage_resources
            );
        }
        let mut bindings = Vec::new();
        for num in 0..3u32 {
            for (b, _, storage) in CLASSES {
                bindings.push(
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b + 16 * num)
                        .descriptor_type(if storage { vk::DescriptorType::STORAGE_IMAGE } else { vk::DescriptorType::SAMPLED_IMAGE })
                        .descriptor_count(views)
                        .stage_flags(i.shader_stages),
                );
            }
        }
        bindings.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(SAMPLER_BINDING)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(samplers)
                .stage_flags(i.shader_stages),
        );
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .bindings(&bindings);
        let set = unsafe { i.device.create_descriptor_set_layout(&info, None) }.context("title set layout")?;
        let push = [vk::PushConstantRange::default().stage_flags(i.shader_stages).offset(0).size(PUSH_BYTES)];
        let sets = [set];
        let layout = unsafe {
            i.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None)
        }
        .context("title pipeline layout")?;
        let mut offsets = vec![0u64; 48];
        for b in &bindings {
            offsets[b.binding as usize] = unsafe { i.db.get_descriptor_set_layout_binding_offset(set, b.binding) };
        }
        let size = unsafe { i.db.get_descriptor_set_layout_size(set) };
        Ok(Title { set, layout, offsets, size, slots: (views, samplers) })
    }
}

fn title(dev: &VkDevice) -> &Title {
    dev.inner.title.as_ref().expect("the device was made without title_slots")
}

pub(crate) fn create_heap(dev: &VkDevice, slots: u32) -> Result<DescriptorHeap> {
    let i = &dev.inner;
    let t = i.title.as_ref().ok_or_else(|| anyhow!("the device was made without title_slots"))?;
    if slots > t.slots.0 {
        bail!("{slots} title slots asked, the device was made with {}", t.slots.0);
    }
    let usage = vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
        | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let raw = unsafe { i.device.create_buffer(&i.share_buffer(vk::BufferCreateInfo::default().size(t.size).usage(usage)), None) }?;
    let req = unsafe { i.device.get_buffer_memory_requirements(raw) };
    let m = i.allocate(req, MemKind::Upload, true)?;
    unsafe { i.device.bind_buffer_memory(raw, m, 0) }?;
    let mapped = unsafe { i.device.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }? as *mut u8;
    let address = unsafe { i.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(raw)) };
    let heap = DescriptorHeap {
        buffer: Buffer {
            inner: i.clone(),
            raw,
            own: Some(m),
            mapped,
            address,
            desc: BufferDesc { size: t.size, usage: BufferUsage::NONE, mem: MemKind::Upload },
        },
        kind: DescriptorHeapKind::Title,
        slots: t.slots.0,
        regions: [0; 3],
    };
    // Every slot of every array starts as a null descriptor (samplers: point/clamp).
    for b in 0..48u32 {
        let (set_kind, count) = match b {
            SAMPLER_BINDING => (3, t.slots.1),
            b if CLASSES.iter().any(|c| c.0 == b % 16) && b % 16 < 10 => (if CLASSES[(b % 16) as usize].2 { 1 } else { 0 }, t.slots.0),
            _ => continue,
        };
        let template = &i.null_descriptors[set_kind];
        let n = template.len() as u64;
        for s in 0..count as u64 {
            let off = t.offsets[b as usize] + s * n;
            unsafe { std::ptr::copy_nonoverlapping(template.as_ptr(), mapped.add(off as usize), n as usize) };
        }
    }
    Ok(heap)
}

/// The numeric type a view's format reads as: 0 float, 1 unsigned, 2 signed.
fn num(f: Format) -> u32 {
    use larp_vkfmt::table::Kind;
    let d = f.dxgi();
    match larp_vkfmt::table::info(d).map(|i| i.kind) {
        Some(Kind::Uint) | Some(Kind::StencilPlane) => 1,
        Some(Kind::Sint) => 2,
        _ => match f {
            Format::R32Uint | Format::R8Uint => 1,
            _ => 0,
        },
    }
}

pub(crate) fn write(dev: &VkDevice, heap: &DescriptorHeap, slot: u32, view: View<'_, VkDevice>) {
    let i = &dev.inner;
    let t = title(dev);
    let put = |binding: u32, set_kind: usize, get: vk::DescriptorGetInfoEXT<'_>| {
        let size = i.desc_sizes[set_kind];
        let off = t.offsets[binding as usize] + slot as u64 * size as u64;
        let dst = unsafe { std::slice::from_raw_parts_mut(heap.buffer.mapped.add(off as usize), size) };
        unsafe { i.db.get_descriptor(&get, dst) };
    };
    let image = |v: &TextureView<'_, VkDevice>, storage_only: bool| {
        let tex = v.texture;
        let n = num(v.format.unwrap_or(tex.desc.format));
        let dims: &[vk::ImageViewType] = match (tex.desc.dim, v.shape) {
            (TextureDim::D3, _) => &[vk::ImageViewType::TYPE_3D],
            (TextureDim::D1, _) => &[vk::ImageViewType::TYPE_1D, vk::ImageViewType::TYPE_1D_ARRAY],
            // A cube is read as its six-layer 2D array (larp-spirv).
            (TextureDim::D2, ViewShape::Cube | ViewShape::CubeArray | ViewShape::D2Array) => &[vk::ImageViewType::TYPE_2D_ARRAY],
            (TextureDim::D2, _) => &[vk::ImageViewType::TYPE_2D, vk::ImageViewType::TYPE_2D_ARRAY],
        };
        let uav = tex.desc.usage.contains(TextureUsage::STORAGE);
        for (b, ty, storage) in CLASSES {
            if !dims.contains(&ty) || (storage && !uav) || (!storage && storage_only) {
                continue;
            }
            let shape = match ty {
                vk::ImageViewType::TYPE_2D => ViewShape::D2,
                vk::ImageViewType::TYPE_2D_ARRAY => ViewShape::D2Array,
                vk::ImageViewType::TYPE_3D => ViewShape::D3,
                vk::ImageViewType::TYPE_1D => ViewShape::D1,
                _ => ViewShape::D1Array,
            };
            let mut tv = TextureView { shape, ..*v };
            if matches!(v.shape, ViewShape::Cube | ViewShape::CubeArray) {
                tv.layers = v.layers.saturating_mul(6);
            }
            let (role, layout, kind, ty) = if storage {
                (Role::Storage, vk::ImageLayout::GENERAL, 1usize, vk::DescriptorType::STORAGE_IMAGE)
            } else {
                (Role::Sampled, vk::ImageLayout::READ_ONLY_OPTIMAL, 0usize, vk::DescriptorType::SAMPLED_IMAGE)
            };
            let info = vk::DescriptorImageInfo::default().image_view(tex.view(tex.key(&tv, role))).image_layout(layout);
            let data = if storage {
                vk::DescriptorDataEXT { p_storage_image: &info }
            } else {
                vk::DescriptorDataEXT { p_sampled_image: &info }
            };
            put(b + 16 * n, kind, vk::DescriptorGetInfoEXT::default().ty(ty).data(data));
        }
    };
    match view {
        View::SampledTexture(v) => image(&v, false),
        View::StorageTexture(v) => image(&v, true),
        View::StorageBuffer { .. } => panic!("buffers are not in the title heap: V#s are read by pointer (V1-abi §2)"),
        View::Sampler(s) => {
            assert!(slot < t.slots.1, "sampler slot {slot} of {}", t.slots.1);
            let smp = i.sampler(s);
            put(SAMPLER_BINDING, 3, vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::SAMPLER).data(vk::DescriptorDataEXT { p_sampler: &smp }));
        }
        View::Null => {
            for num in 0..3u32 {
                for (b, _, storage) in CLASSES {
                    let k = if storage { 1 } else { 0 };
                    let size = i.desc_sizes[k];
                    let off = t.offsets[(b + 16 * num) as usize] + slot as u64 * size as u64;
                    unsafe {
                        std::ptr::copy_nonoverlapping(i.null_descriptors[k].as_ptr(), heap.buffer.mapped.add(off as usize), size)
                    };
                }
            }
        }
    }
}

pub(crate) fn compute(dev: &VkDevice, desc: &ComputeDesc<'_>, static_samplers: &[SamplerDesc]) -> Result<Pipeline> {
    let i = &dev.inner;
    let t = i.title.as_ref().ok_or_else(|| anyhow!("the device was made without title_slots"))?;
    // Set 1: the program's static samplers, embedded.
    let samplers: Vec<vk::Sampler> = static_samplers.iter().map(|s| i.sampler(*s)).collect();
    let set1 = {
        let n = samplers.len().max(1) as u32;
        let fallback = [i.sampler(SamplerDesc { filter: Filter::Point, address: AddressMode::Clamp })];
        let immutable: &[vk::Sampler] = if samplers.is_empty() { &fallback } else { &samplers };
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(n)
            .stage_flags(i.shader_stages)
            .immutable_samplers(immutable)];
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT | vk::DescriptorSetLayoutCreateFlags::EMBEDDED_IMMUTABLE_SAMPLERS_EXT)
            .bindings(&binding);
        unsafe { i.device.create_descriptor_set_layout(&info, None) }.context("static sampler set")?
    };
    let push = [vk::PushConstantRange::default().stage_flags(i.shader_stages).offset(0).size(PUSH_BYTES)];
    let sets = [t.set, set1];
    let layout = unsafe {
        i.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None)
    }
    .context("title pipeline layout")?;
    let module = i.shader(desc.code.spirv)?;
    let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    if let Some(n) = desc.subgroup {
        sg = sg.required_subgroup_size(n);
        stage = stage.push_next(&mut sg);
    }
    let info = vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT).stage(stage).layout(layout);
    let r = unsafe { i.device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
    unsafe { i.device.destroy_shader_module(module, None) };
    let raw = match r {
        Ok(p) => p[0],
        Err((_, e)) => {
            unsafe {
                i.device.destroy_pipeline_layout(layout, None);
                i.device.destroy_descriptor_set_layout(set1, None);
            }
            bail!("vkCreateComputePipelines({}): {e:?}", desc.label);
        }
    };
    Ok(Pipeline {
        inner: i.clone(),
        owned: Some((layout, set1)),
        raw,
        point: vk::PipelineBindPoint::COMPUTE,
        topology: vk::PrimitiveTopology::TRIANGLE_LIST,
    })
}

pub(crate) fn bind_heap(list: &mut List, heap: &DescriptorHeap) {
    assert_eq!(heap.kind, DescriptorHeapKind::Title);
    let i = &list.inner;
    let t = i.title.as_ref().expect("title layout");
    let infos = [vk::DescriptorBufferBindingInfoEXT::default().address(heap.buffer.address).usage(
        vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT,
    )];
    unsafe {
        i.db.cmd_bind_descriptor_buffers(list.cmd, &infos);
        i.db.cmd_set_descriptor_buffer_offsets(list.cmd, vk::PipelineBindPoint::COMPUTE, t.layout, 0, &[0], &[0]);
        if list.graphics {
            i.db.cmd_set_descriptor_buffer_offsets(list.cmd, vk::PipelineBindPoint::GRAPHICS, t.layout, 0, &[0], &[0]);
        }
    }
}

pub(crate) fn bind_static_samplers(list: &mut List, point: vk::PipelineBindPoint, layout: vk::PipelineLayout) {
    unsafe { list.inner.db.cmd_bind_descriptor_buffer_embedded_samplers(list.cmd, point, layout, STATIC_SAMPLER_SET) };
}
