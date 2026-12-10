//! A translated compute program as a Vulkan compute pipeline, with the driver's statistics
//! (`VK_KHR_pipeline_executable_properties`) and a theoretical occupancy from them.

use crate::caps::Probe;
use ash::vk;
use std::ffi::c_void;

/// One statistic as the driver names it, with its value as text and as a number.
pub struct Stat {
    pub name: String,
    pub value: f64,
}

pub struct Compiled {
    pub ms: f64,
    pub stats: Vec<Stat>,
    /// Internal representations (`--ir`): (name, text).
    pub ir: Vec<(String, String)>,
    /// `REQUIRE_FULL_SUBGROUPS` was asked for (only legal when the group's X size is a
    /// multiple of 32).
    pub full_subgroups: bool,
}

/// What the host gives a translated program (`larp-spirv` `compute/image.rs`): the image
/// arrays by binding (integer views' arrays 16 and 32 past their float ones), the sampler
/// heap and the static samplers.
fn binding_type(b: u32) -> vk::DescriptorType {
    match if b >= 16 { b % 16 } else { b } {
        0..=2 | 6 | 7 => vk::DescriptorType::SAMPLED_IMAGE,
        3..=5 | 8 | 9 => vk::DescriptorType::STORAGE_IMAGE,
        _ => vk::DescriptorType::SAMPLER,
    }
}

/// The bindings a module's variables are decorated with.
fn bindings(words: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let n = (words[at] >> 16) as usize;
        if n == 0 {
            break;
        }
        // OpDecorate <target> Binding <n>
        if words[at] & 0xFFFF == 71 && n == 4 && words[at + 2] == 33 {
            out.push(words[at + 3]);
        }
        at += n;
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Makes the pipeline of `words` (a GLCompute module, entry `main`) and reads its statistics.
pub fn compile(
    p: &Probe,
    words: &[u32],
    local_size: [u32; 3],
    push_bytes: u32,
    static_samplers: usize,
    ir: bool,
) -> Result<Compiled, String> {
    let d = &p.device;
    // SAFETY: valid structures throughout; every object made is destroyed before returning.
    unsafe {
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
            .map_err(|e| format!("vkCreateShaderModule: {e}"))?;
        let used = bindings(words);
        let mut layout_bindings = Vec::new();
        let mut flags = Vec::new();
        for &b in &used {
            let count = match b {
                11 => static_samplers.max(1) as u32,
                10 => 4096,
                _ => 16384,
            };
            layout_bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(binding_type(b))
                    .descriptor_count(count)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            );
            flags.push(vk::DescriptorBindingFlags::PARTIALLY_BOUND);
        }
        let mut binding_flags =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let set_layout = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .bindings(&layout_bindings)
                    .push_next(&mut binding_flags),
                None,
            )
            .map_err(|e| format!("vkCreateDescriptorSetLayout: {e}"))?;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(push_bytes)];
        let set_layouts = [set_layout];
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&ranges),
                None,
            )
            .map_err(|e| format!("vkCreatePipelineLayout: {e}"))?;
        let full = p.subgroup32 && local_size[0].is_multiple_of(32);
        let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(32);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if full {
            stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        if p.subgroup32 {
            stage = stage.push_next(&mut required);
        }
        let mut pflags = vk::PipelineCreateFlags::empty();
        if p.stats {
            pflags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
            if ir {
                pflags |= vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;
            }
        }
        let info = [vk::ComputePipelineCreateInfo::default()
            .flags(pflags)
            .stage(stage)
            .layout(layout)];
        let t = std::time::Instant::now();
        let made = d.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let cleanup = |pipeline: Option<vk::Pipeline>| {
            if let Some(pl) = pipeline {
                d.destroy_pipeline(pl, None);
            }
            d.destroy_pipeline_layout(layout, None);
            d.destroy_descriptor_set_layout(set_layout, None);
            d.destroy_shader_module(module, None);
        };
        let pipeline = match made {
            Ok(v) => v[0],
            Err((_, e)) => {
                cleanup(None);
                return Err(format!("vkCreateComputePipelines: {e}"));
            }
        };
        let mut stats = Vec::new();
        let mut irs = Vec::new();
        if p.stats {
            let pe = ash::khr::pipeline_executable_properties::Device::new(&p.instance, d);
            let execs = pe
                .get_pipeline_executable_properties(
                    &vk::PipelineInfoKHR::default().pipeline(pipeline),
                )
                .unwrap_or_default();
            for i in 0..execs.len() as u32 {
                let ei = vk::PipelineExecutableInfoKHR::default()
                    .pipeline(pipeline)
                    .executable_index(i);
                for s in pe
                    .get_pipeline_executable_statistics(&ei)
                    .unwrap_or_default()
                {
                    let name = s
                        .name_as_c_str()
                        .map(|c| c.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let value = match s.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => f64::from(s.value.b32),
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64 as f64,
                        vk::PipelineExecutableStatisticFormatKHR::UINT64 => s.value.u64 as f64,
                        _ => s.value.f64,
                    };
                    let name = if execs.len() > 1 {
                        format!("{i}:{name}")
                    } else {
                        name
                    };
                    stats.push(Stat { name, value });
                }
                if ir {
                    irs.extend(internal(&pe, &ei));
                }
            }
        }
        cleanup(Some(pipeline));
        Ok(Compiled {
            ms,
            stats,
            ir: irs,
            full_subgroups: full,
        })
    }
}

/// The executable's internal representations as text (a count query, then sizes, then data).
///
/// # Safety
/// `ei` names a pipeline made with `CAPTURE_INTERNAL_REPRESENTATIONS`.
unsafe fn internal(
    pe: &ash::khr::pipeline_executable_properties::Device,
    ei: &vk::PipelineExecutableInfoKHR,
) -> Vec<(String, String)> {
    let f = pe.fp().get_pipeline_executable_internal_representations_khr;
    let dev = pe.device();
    let mut n = 0u32;
    // SAFETY: a count query.
    if unsafe { f(dev, ei, &mut n, std::ptr::null_mut()) } != vk::Result::SUCCESS {
        return Vec::new();
    }
    let mut reps = vec![vk::PipelineExecutableInternalRepresentationKHR::default(); n as usize];
    // SAFETY: sizes only (data pointers null).
    if unsafe { f(dev, ei, &mut n, reps.as_mut_ptr()) } != vk::Result::SUCCESS {
        return Vec::new();
    }
    let mut bufs: Vec<Vec<u8>> = reps.iter().map(|r| vec![0u8; r.data_size]).collect();
    for (r, b) in reps.iter_mut().zip(bufs.iter_mut()) {
        r.p_data = b.as_mut_ptr().cast::<c_void>();
    }
    // SAFETY: each entry's data pointer holds its size.
    let res = unsafe { f(dev, ei, &mut n, reps.as_mut_ptr()) };
    if res != vk::Result::SUCCESS && res != vk::Result::INCOMPLETE {
        return Vec::new();
    }
    reps.iter()
        .zip(bufs)
        .map(|(r, b)| {
            let name = r
                .name_as_c_str()
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default();
            let text = if r.is_text != 0 {
                String::from_utf8_lossy(b.split(|&c| c == 0).next().unwrap_or(&[])).into_owned()
            } else {
                format!("({} bytes of binary)", b.len())
            };
            (name, text)
        })
        .collect()
}

/// An SM's limits for the theoretical occupancy. The defaults are Blackwell's consumer
/// parts (compute capability 12.0, the RTX 50 series, from NVIDIA's CUDA occupancy tables):
/// they are assumptions of the probe, printed in the report, not read from the driver.
#[derive(Clone, Copy, Debug)]
pub struct Sm {
    pub regs: u32,
    pub max_warps: u32,
    pub max_groups: u32,
    pub shared_bytes: u32,
    /// Registers are given out per warp in units of this many.
    pub reg_unit: u32,
    pub shared_unit: u32,
    /// Shared memory the hardware keeps per thread group.
    pub shared_reserved: u32,
}

pub const BLACKWELL_CONSUMER: Sm = Sm {
    regs: 65536,
    max_warps: 48,
    max_groups: 32,
    shared_bytes: 102_400,
    reg_unit: 256,
    shared_unit: 128,
    shared_reserved: 1024,
};

/// Warps resident per SM (of `sm.max_warps`) for a group of `threads` lanes using `regs`
/// registers per lane and `shared` bytes of shared memory, and what limits it.
pub fn occupancy(sm: Sm, threads: u32, regs: u32, shared: u32) -> (u32, &'static str) {
    let warps = threads.div_ceil(32).max(1);
    let per_warp = (regs.max(1) * 32).div_ceil(sm.reg_unit) * sm.reg_unit;
    let by_regs = (sm.regs / per_warp) / warps;
    let by_warps = sm.max_warps / warps;
    let need = (shared + sm.shared_reserved).div_ceil(sm.shared_unit) * sm.shared_unit;
    let by_shared = if shared == 0 {
        u32::MAX
    } else {
        sm.shared_bytes / need
    };
    let groups = by_regs.min(by_warps).min(by_shared).min(sm.max_groups);
    let why = if groups == by_regs && by_regs < by_warps {
        "registers"
    } else if groups == by_shared && by_shared < by_warps {
        "shared memory"
    } else if groups == sm.max_groups && sm.max_groups < by_warps {
        "groups per SM"
    } else {
        "warps"
    };
    (groups * warps, why)
}

/// A statistic whose name holds all of `words` (any case), the first one.
pub fn find(stats: &[Stat], words: &[&str], not: &[&str]) -> Option<f64> {
    stats
        .iter()
        .find(|s| {
            let n = s.name.to_lowercase();
            words.iter().all(|w| n.contains(w)) && !not.iter().any(|w| n.contains(w))
        })
        .map(|s| s.value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn occupancy_matches_cuda_tables() {
        // 256 threads at 32 registers: 8 warps per group, 1024 registers per warp, 64 warps'
        // worth of registers, capped at 48 warps (6 groups).
        assert_eq!(occupancy(BLACKWELL_CONSUMER, 256, 32, 0), (48, "warps"));
        // 64 registers: 2048 per warp, 32 warps of registers = 4 groups of 8.
        assert_eq!(occupancy(BLACKWELL_CONSUMER, 256, 64, 0), (32, "registers"));
        // 255 registers round to 8192 per warp: 8 warps, one group of 8.
        assert_eq!(occupancy(BLACKWELL_CONSUMER, 256, 255, 0), (8, "registers"));
        // 48 KiB of shared memory: (48 KiB + 1 KiB) fits twice in 100 KiB.
        assert_eq!(
            occupancy(BLACKWELL_CONSUMER, 256, 32, 48 * 1024),
            (16, "shared memory")
        );
    }

    #[test]
    fn finds_bindings() {
        // header, then OpDecorate %7 Binding 3, OpDecorate %8 DescriptorSet 0.
        let w = [
            0x0723_0203,
            0x0001_0600,
            0,
            10,
            0,
            4 << 16 | 71,
            7,
            33,
            3,
            4 << 16 | 71,
            8,
            34,
            0,
        ];
        assert_eq!(bindings(&w), vec![3]);
    }
}
