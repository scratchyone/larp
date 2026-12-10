//! Title pipelines on Vulkan (lane P2/V2, `handoffs/vulkan/DESIGN.md`): the title's D3D12
//! pipeline-state stream subobjects, exactly as larp builds them for `CreatePipelineState`,
//! made through `larp-vkpipe` in this device's pipeline layout.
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
use larp_vkpipe::d3d::Title;
use larp_vkpipe::{cache, map};

use super::{Pipeline, VkDevice};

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
    pub label: &'a str,
}

/// The pipeline cache and the library parts title pipelines share.
pub struct TitleLibrary {
    cache: vk::PipelineCache,
    parts: Mutex<HashMap<(u8, u64), vk::Pipeline>>,
    device: ash::Device,
    props: vk::PhysicalDeviceProperties,
}

impl Drop for TitleLibrary {
    fn drop(&mut self) {
        unsafe {
            for (_, p) in self.parts.get_mut().unwrap().drain() {
                self.device.destroy_pipeline(p, None);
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
        Ok(TitleLibrary { cache, parts: Mutex::new(HashMap::new()), device: i.device.clone(), props })
    }

    fn title_builder<'a>(&'a self, lib: &TitleLibrary, retain_lto: bool) -> Builder<'a> {
        let i = &self.inner;
        Builder {
            device: &i.device,
            shader_object: None,
            layout: i.layout,
            set_layouts: &i.set_layouts,
            push_ranges: &[],
            cache: lib.cache,
            flags: vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT,
            retain_lto,
            logic_op: true,
            inputs: larp_vkpipe::state::Inputs::ByElement,
        }
    }

    /// Makes one title pipeline (compute or graphics) in `form`.
    pub fn create_title_pipeline(&self, lib: &TitleLibrary, desc: &TitleDesc<'_, '_>, form: TitleForm) -> Result<Pipeline> {
        let t = Title::from_subobjects(desc.subobjects);
        let fail = |e: String| anyhow!("title pipeline {}: {e}", desc.label);
        if let Some(cs) = t.shader(vk::ShaderStageFlags::COMPUTE) {
            let b = self.title_builder(lib, false);
            let words = (desc.spirv)(cs).ok_or_else(|| fail("no SPIR-V for the compute shader".into()))?;
            let raw = unsafe { build::compute(&b, words) }.map_err(fail)?;
            return Ok(self.adopt(raw, vk::PipelineBindPoint::COMPUTE, vk::PrimitiveTopology::TRIANGLE_LIST));
        }
        if t.stages.is_empty() {
            bail!("title pipeline {}: no shader stages", desc.label);
        }
        let topology = map::topology(t.topo);
        let raw = match form {
            TitleForm::Monolithic => {
                let b = self.title_builder(lib, false);
                unsafe { build::graphics(&b, &t, desc.spirv, Part::Whole, &[]) }.map_err(fail)?
            }
            TitleForm::FastLink | TitleForm::OptimisedLink => {
                let optimise = form == TitleForm::OptimisedLink;
                let b = self.title_builder(lib, true);
                let mut parts = Vec::with_capacity(4);
                for (part, key) in [(Part::VertexInput, t.vi_key), (Part::PreRaster, t.pre_key), (Part::Fragment, t.fs_key), (Part::Output, t.fo_key)] {
                    if part == Part::VertexInput && t.is_mesh() {
                        continue;
                    }
                    let slot = (part_index(part), key);
                    if let Some(&p) = lib.parts.lock().unwrap().get(&slot) {
                        parts.push(p);
                        continue;
                    }
                    let made = unsafe { build::graphics(&b, &t, desc.spirv, part, &[]) }.map_err(fail)?;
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
                unsafe { build::link(&b, &parts, optimise) }.map_err(fail)?
            }
        };
        Ok(self.adopt(raw, vk::PipelineBindPoint::GRAPHICS, topology))
    }

    fn adopt(&self, raw: vk::Pipeline, point: vk::PipelineBindPoint, topology: vk::PrimitiveTopology) -> Pipeline {
        Pipeline { inner: self.inner.clone(), raw, point, owned: None, topology }
    }
}
