//! Title pipelines on Vulkan (lane P2/V2, `handoffs/vulkan/DESIGN.md`): the title's D3D12
//! pipeline-state stream subobjects, exactly as larp builds them for `CreatePipelineState`,
//! made through `larp-vkpipe` in this device's pipeline layout.
//!
//! On a device made with title slots, a pipeline's layout is the title layout's set 0 (V4's
//! `vk/title.rs`, H3) plus its own set 1 of embedded static samplers, owned by the pipeline;
//! otherwise the device's general layout.
//!
//! A [`TitleLibrary`] belongs to the caller and holds what pipelines share: the
//! `VkPipelineCache` (persisted per driver) and the graphics-pipeline-library parts, so each
//! distinct vertex-input, pre-rasterization, fragment-shader and fragment-output part is made
//! once however many pipelines combine it.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Result, anyhow, bail};
use ash::vk;
use larp_vkpipe::build::{self, Builder, Part};
use larp_vkpipe::d3d::{self, Title};
use larp_vkpipe::root::StaticSampler;
use larp_vkpipe::{cache, map};

use super::{Pipeline, VkDevice};
use crate::PUSH_BYTES;

/// How a title graphics pipeline is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TitleForm {
    /// One `vkCreateGraphicsPipelines` with every stage and all state.
    Monolithic,
    /// Four graphics-pipeline-library parts, each made once, and a fast link.
    FastLink,
    /// The same parts (kept with link-time-optimisation info) and an optimised link, for a
    /// background upgrade of a fast-linked pipeline.
    OptimisedLink,
}

pub struct TitleDesc<'a, 's> {
    /// `(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, bytes)` as larp's stream builder holds them.
    pub subobjects: &'a [(i32, &'a [u8])],
    /// A stage's SPIR-V by its key (`larp_vkpipe::d3d::shader_key` of its subobject).
    pub spirv: &'a dyn Fn(u64) -> Option<&'s [u32]>,
    /// The root signature's static samplers, in its order (set 1, binding 0, element `i`).
    pub static_samplers: &'a [StaticSampler],
    pub label: &'a str,
}

/// The pipeline cache and the library parts title pipelines share.
pub struct TitleLibrary {
    cache: vk::PipelineCache,
    parts: Mutex<HashMap<(u8, u64), vk::Pipeline>>,
    samplers: Mutex<HashMap<StaticSampler, vk::Sampler>>,
    device: ash::Device,
    props: vk::PhysicalDeviceProperties,
}

impl Drop for TitleLibrary {
    fn drop(&mut self) {
        unsafe {
            for (_, p) in self.parts.get_mut().unwrap().drain() {
                self.device.destroy_pipeline(p, None);
            }
            for (_, s) in self.samplers.get_mut().unwrap().drain() {
                self.device.destroy_sampler(s, None);
            }
            self.device.destroy_pipeline_cache(self.cache, None);
        }
    }
}

impl TitleLibrary {
    /// Writes the pipeline cache to `dir` under this driver's name. Returns the bytes written.
    pub fn save(&self, dir: &Path) -> std::io::Result<usize> {
        unsafe { cache::save(&self.device, self.cache, &cache::pipeline_cache_path(dir, &self.props)) }
    }
}

fn part_index(p: Part) -> u8 {
    match p {
        Part::Whole => 0,
        Part::VertexInput => 1,
        Part::PreRaster => 2,
        Part::Fragment => 3,
        Part::Output => 4,
    }
}

impl VkDevice {
    /// A library seeded from the pipeline cache this driver wrote in `dir` (empty when there is
    /// none, or it is another driver's).
    pub fn title_library(&self, dir: Option<&Path>) -> Result<TitleLibrary> {
        let i = &self.inner;
        let props = unsafe { i.instance.get_physical_device_properties(i.pdev) };
        let cache = match dir {
            Some(d) => unsafe { cache::open(&i.device, &props, &cache::pipeline_cache_path(d, &props)) }.map(|(c, _)| c),
            None => unsafe { i.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) },
        }
        .map_err(|e| anyhow!("vkCreatePipelineCache: {e:?}"))?;
        Ok(TitleLibrary { cache, parts: Mutex::new(HashMap::new()), samplers: Mutex::new(HashMap::new()), device: i.device.clone(), props })
    }

    fn title_builder<'a>(&'a self, lib: &TitleLibrary, layout: vk::PipelineLayout, retain_lto: bool) -> Builder<'a> {
        let i = &self.inner;
        Builder {
            device: &i.device,
            shader_object: None,
            layout,
            set_layouts: &i.set_layouts,
            push_ranges: &[],
            cache: lib.cache,
            flags: vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT,
            retain_lto,
            logic_op: true,
            inputs: larp_vkpipe::state::Inputs::ByElement,
        }
    }

    /// The layout a title pipeline is made in: the title layout's set 0 and an embedded set 1 of
    /// `samplers` (owned by the pipeline), or the general layout on a device without title slots.
    fn title_layout(&self, lib: &TitleLibrary, samplers: &[StaticSampler]) -> Result<(vk::PipelineLayout, Option<(vk::PipelineLayout, vk::DescriptorSetLayout)>)> {
        let i = &self.inner;
        let Some(t) = i.title.as_ref() else { return Ok((i.layout, None)) };
        let mut made = Vec::with_capacity(samplers.len());
        {
            let mut cache = lib.samplers.lock().unwrap();
            for s in samplers {
                let v = match cache.get(s) {
                    Some(&v) => v,
                    None => {
                        let (info, reduction) = map::sampler(s);
                        let mut r = vk::SamplerReductionModeCreateInfo::default().reduction_mode(reduction.unwrap_or_default());
                        let info = if reduction.is_some() { info.push_next(&mut r) } else { info };
                        let v = unsafe { i.device.create_sampler(&info, None) }.map_err(|e| anyhow!("vkCreateSampler: {e:?}"))?;
                        cache.insert(*s, v);
                        v
                    }
                };
                made.push(v);
            }
        }
        let fallback = [i.sampler(crate::SamplerDesc { filter: crate::Filter::Point, address: crate::AddressMode::Clamp })];
        let immutable: &[vk::Sampler] = if made.is_empty() { &fallback } else { &made };
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(immutable.len() as u32)
            .stage_flags(i.shader_stages)
            .immutable_samplers(immutable)];
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT | vk::DescriptorSetLayoutCreateFlags::EMBEDDED_IMMUTABLE_SAMPLERS_EXT)
            .bindings(&binding);
        let set1 = unsafe { i.device.create_descriptor_set_layout(&info, None) }.map_err(|e| anyhow!("static sampler set: {e:?}"))?;
        let sets = [t.set, set1];
        let push = [vk::PushConstantRange::default().stage_flags(i.shader_stages).offset(0).size(PUSH_BYTES)];
        let layout = match unsafe { i.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None) } {
            Ok(l) => l,
            Err(e) => {
                unsafe { i.device.destroy_descriptor_set_layout(set1, None) };
                bail!("title pipeline layout: {e:?}");
            }
        };
        Ok((layout, Some((layout, set1))))
    }

    /// Makes one title pipeline (compute or graphics) in `form`.
    pub fn create_title_pipeline(&self, lib: &TitleLibrary, desc: &TitleDesc<'_, '_>, form: TitleForm) -> Result<Pipeline> {
        let t = Title::from_subobjects(desc.subobjects);
        let fail = |e: String| anyhow!("title pipeline {}: {e}", desc.label);
        let (layout, owned) = self.title_layout(lib, desc.static_samplers)?;
        let made = self.make_title(lib, &t, desc, form, layout);
        match made {
            Ok((raw, point, topology)) => Ok(Pipeline { inner: self.inner.clone(), raw, point, owned, topology }),
            Err(e) => {
                if let Some((l, s)) = owned {
                    unsafe {
                        self.inner.device.destroy_pipeline_layout(l, None);
                        self.inner.device.destroy_descriptor_set_layout(s, None);
                    }
                }
                Err(fail(e))
            }
        }
    }

    fn make_title(&self, lib: &TitleLibrary, t: &Title, desc: &TitleDesc<'_, '_>, form: TitleForm, layout: vk::PipelineLayout) -> Result<(vk::Pipeline, vk::PipelineBindPoint, vk::PrimitiveTopology), String> {
        // Parts made in one layout serve only pipelines of the same static samplers.
        let samplers_key = d3d::key(&[format!("{:?}", desc.static_samplers).as_bytes()]);
        if let Some(cs) = t.shader(vk::ShaderStageFlags::COMPUTE) {
            let b = self.title_builder(lib, layout, false);
            let words = (desc.spirv)(cs).ok_or("no SPIR-V for the compute shader")?;
            let raw = unsafe { build::compute(&b, words) }?;
            return Ok((raw, vk::PipelineBindPoint::COMPUTE, vk::PrimitiveTopology::TRIANGLE_LIST));
        }
        if t.stages.is_empty() {
            return Err("no shader stages".into());
        }
        let topology = map::topology(t.topo);
        let raw = match form {
            TitleForm::Monolithic => {
                let b = self.title_builder(lib, layout, false);
                unsafe { build::graphics(&b, t, desc.spirv, Part::Whole, &[]) }?
            }
            TitleForm::FastLink | TitleForm::OptimisedLink => {
                let optimise = form == TitleForm::OptimisedLink;
                let b = self.title_builder(lib, layout, true);
                let mut parts = Vec::with_capacity(4);
                for (part, key) in [(Part::VertexInput, t.vi_key), (Part::PreRaster, t.pre_key), (Part::Fragment, t.fs_key), (Part::Output, t.fo_key)] {
                    if part == Part::VertexInput && t.is_mesh() {
                        continue;
                    }
                    let slot = (part_index(part), key ^ samplers_key);
                    if let Some(&p) = lib.parts.lock().unwrap().get(&slot) {
                        parts.push(p);
                        continue;
                    }
                    let made = unsafe { build::graphics(&b, t, desc.spirv, part, &[]) }?;
                    let mut map = lib.parts.lock().unwrap();
                    match map.get(&slot) {
                        // Another thread made the same part meanwhile: keep the first.
                        Some(&p) => {
                            unsafe { self.inner.device.destroy_pipeline(made, None) };
                            parts.push(p);
                        }
                        None => {
                            map.insert(slot, made);
                            parts.push(made);
                        }
                    }
                }
                unsafe { build::link(&b, &parts, optimise) }?
            }
        };
        Ok((raw, vk::PipelineBindPoint::GRAPHICS, topology))
    }
}
