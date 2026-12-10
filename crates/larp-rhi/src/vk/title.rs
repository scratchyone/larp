//! The title layout (V1-abi v3 §3c): what translated programs bind.
//!
//! Set 0, one descriptor buffer: binding 0 an array of sampled images,
//! binding 1 of storage images, binding 2 of samplers, all indexed by title
//! slot. Every image type a program reads aliases binding 0 (or 1): one
//! sampled descriptor per slot, viewed as the T#'s own type (a cube as its
//! 6n-layer 2D array), plus a storage descriptor at the same index for UAVs.
//! Set 1: a pipeline's static samplers, embedded in its own set layout
//! (binding 0, in the order the program lists them). Push data: one range of
//! [`PUSH_BYTES`] over every stage; V1-abi §4b's per-stage blocks are offsets
//! inside it.

use anyhow::{Context, anyhow, bail};
use ash::vk;

use super::{Buffer, DescriptorHeap, List, Pipeline, Role, VkDevice};
use crate::*;

pub(crate) const SAMPLED_BINDING: u32 = 0;
pub(crate) const STORAGE_BINDING: u32 = 1;
pub(crate) const SAMPLER_BINDING: u32 = 2;
pub(crate) const STATIC_SAMPLER_SET: u32 = 1;

pub(crate) struct Title {
    pub(crate) set: vk::DescriptorSetLayout,
    /// Set 0 only: the layout heaps are bound through.
    pub(crate) layout: vk::PipelineLayout,
    /// Offset of each binding in the set (sampled, storage, sampler).
    offsets: [u64; 3],
    size: u64,
    slots: (u32, u32),
}

impl Title {
    pub(crate) fn new(i: &super::Inner, slots: (u32, u32), limits: &vk::PhysicalDeviceLimits) -> Result<Self> {
        let (views, samplers) = slots;
        let samplers = samplers.max(1);
        let total = views as u64 * 2 + samplers as u64;
        if views > limits.max_per_stage_descriptor_sampled_images
            || views > limits.max_per_stage_descriptor_storage_images
            || samplers > limits.max_per_stage_descriptor_samplers
            || total > limits.max_per_stage_resources as u64
        {
            bail!(
                "title layout of {views} view and {samplers} sampler slots; the device allows {} sampled, {} storage, {} samplers, {} resources per stage",
                limits.max_per_stage_descriptor_sampled_images,
                limits.max_per_stage_descriptor_storage_images,
                limits.max_per_stage_descriptor_samplers,
                limits.max_per_stage_resources
            );
        }
        let binding = |b: u32, ty: vk::DescriptorType, n: u32| {
            vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(ty).descriptor_count(n).stage_flags(i.shader_stages)
        };
        let bindings = [
            binding(SAMPLED_BINDING, vk::DescriptorType::SAMPLED_IMAGE, views),
            binding(STORAGE_BINDING, vk::DescriptorType::STORAGE_IMAGE, views),
            binding(SAMPLER_BINDING, vk::DescriptorType::SAMPLER, samplers),
        ];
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
        let offsets = [0, 1, 2].map(|b| unsafe { i.db.get_descriptor_set_layout_binding_offset(set, b) });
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
    for (b, kind, count) in [(0usize, 0usize, t.slots.0), (1, 1, t.slots.0), (2, 3, t.slots.1)] {
        let template = &i.null_descriptors[kind];
        let n = template.len() as u64;
        for s in 0..count as u64 {
            let off = t.offsets[b] + s * n;
            unsafe { std::ptr::copy_nonoverlapping(template.as_ptr(), mapped.add(off as usize), n as usize) };
        }
    }
    Ok(heap)
}

pub(crate) fn write(dev: &VkDevice, heap: &DescriptorHeap, slot: u32, view: View<'_, VkDevice>) {
    let i = &dev.inner;
    let t = title(dev);
    let put = |binding: usize, kind: usize, get: vk::DescriptorGetInfoEXT<'_>| {
        let size = i.desc_sizes[kind];
        let off = t.offsets[binding] + slot as u64 * size as u64;
        let dst = unsafe { std::slice::from_raw_parts_mut(heap.buffer.mapped.add(off as usize), size) };
        unsafe { i.db.get_descriptor(&get, dst) };
    };
    // The view as the T#'s own type; a cube as its 6n-layer 2D array (larp-spirv).
    fn as_title<'a>(v: &TextureView<'a, VkDevice>) -> TextureView<'a, VkDevice> {
        let mut tv = *v;
        if matches!(v.shape, ViewShape::Cube | ViewShape::CubeArray) {
            tv.shape = ViewShape::D2Array;
            tv.layers = v.layers.saturating_mul(6);
        }
        tv
    }
    let image = |v: &TextureView<'_, VkDevice>, storage: bool| {
        let tex = v.texture;
        let tv = as_title(v);
        let (role, layout, kind, ty, binding) = if storage {
            (Role::Storage, vk::ImageLayout::GENERAL, 1usize, vk::DescriptorType::STORAGE_IMAGE, STORAGE_BINDING)
        } else {
            (Role::Sampled, vk::ImageLayout::READ_ONLY_OPTIMAL, 0usize, vk::DescriptorType::SAMPLED_IMAGE, SAMPLED_BINDING)
        };
        let info = vk::DescriptorImageInfo::default().image_view(tex.view(tex.key(&tv, role))).image_layout(layout);
        let data = if storage { vk::DescriptorDataEXT { p_storage_image: &info } } else { vk::DescriptorDataEXT { p_sampled_image: &info } };
        put(binding as usize, kind, vk::DescriptorGetInfoEXT::default().ty(ty).data(data));
    };
    match view {
        // A texture's slot: its sampled descriptor, and its storage one when it is a UAV.
        View::SampledTexture(v) => {
            image(&v, false);
            if v.texture.desc.usage.contains(TextureUsage::STORAGE) {
                image(&v, true);
            }
        }
        View::StorageTexture(v) => image(&v, true),
        View::StorageBuffer { .. } => panic!("buffers are not in the title heap: V#s are read by pointer (V1-abi §2)"),
        View::Sampler(s) => {
            assert!(slot < t.slots.1, "sampler slot {slot} of {}", t.slots.1);
            let smp = i.sampler(s);
            put(SAMPLER_BINDING as usize, 3, vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::SAMPLER).data(vk::DescriptorDataEXT { p_sampler: &smp }));
        }
        View::Null => {
            for (b, k) in [(0usize, 0usize), (1, 1)] {
                let size = i.desc_sizes[k];
                let off = t.offsets[b] + slot as u64 * size as u64;
                unsafe { std::ptr::copy_nonoverlapping(i.null_descriptors[k].as_ptr(), heap.buffer.mapped.add(off as usize), size) };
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
