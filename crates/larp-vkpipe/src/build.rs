//! Making title pipelines on Vulkan: monolithic, as graphics pipeline libraries (four parts and a
//! fast or optimised link), or as unlinked shader objects.

use ash::vk;

use crate::d3d::Title;
use crate::state::{DYNAMIC, state};

/// What every create call shares: the device, one pipeline layout, the cache, and flags.
pub struct Builder<'a> {
    pub device: &'a ash::Device,
    pub shader_object: Option<&'a ash::ext::shader_object::Device>,
    pub layout: vk::PipelineLayout,
    /// The layout's sets and push ranges, for shader objects.
    pub set_layouts: &'a [vk::DescriptorSetLayout],
    pub push_ranges: &'a [vk::PushConstantRange],
    pub cache: vk::PipelineCache,
    /// Added to every create (e.g. CAPTURE_STATISTICS).
    pub flags: vk::PipelineCreateFlags,
    /// Libraries keep link-time-optimisation info, so an optimised link can follow.
    pub retain_lto: bool,
    /// The device has the logicOp feature.
    pub logic_op: bool,
    pub inputs: crate::state::Inputs,
}

/// # Safety
/// `d` must be a live device.
unsafe fn module(d: &ash::Device, words: &[u32]) -> Result<vk::ShaderModule, String> {
    unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None).map_err(|e| format!("vkCreateShaderModule: {e}")) }
}

/// Which parts of a graphics pipeline a create call makes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Part {
    Whole,
    VertexInput,
    PreRaster,
    Fragment,
    Output,
}

/// Makes the `part` of title pipeline `p` (`Whole` links `libraries` when given). `spv` gives a
/// stage's SPIR-V by its key.
///
/// # Safety
/// `b`'s handles must be live objects of `b.device`.
pub unsafe fn graphics<'s>(b: &Builder<'_>, p: &Title, spv: &dyn Fn(u64) -> Option<&'s [u32]>, part: Part, libraries: &[vk::Pipeline]) -> Result<vk::Pipeline, String> {
    let d = b.device;
    let get = |h: u64| spv(h).ok_or_else(|| "shader did not convert".to_string());
    let vs = p.shader(vk::ShaderStageFlags::VERTEX).map(get).transpose()?;
    let st = state(p, vs, b.inputs, b.logic_op);
    let wants = |s: vk::ShaderStageFlags| match part {
        Part::Whole => true,
        Part::PreRaster => s != vk::ShaderStageFlags::FRAGMENT,
        Part::Fragment => s == vk::ShaderStageFlags::FRAGMENT,
        _ => false,
    };
    unsafe {
        let mut modules = Vec::new();
        let mut stages = Vec::new();
        for &(s, h) in &p.stages {
            if !wants(s) {
                continue;
            }
            let m = module(d, get(h)?)?;
            modules.push(m);
            stages.push(vk::PipelineShaderStageCreateInfo::default().stage(s).module(m).name(c"main"));
        }
        let vi = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&st.bindings).vertex_attribute_descriptions(&st.attributes);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(st.topology);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(st.samples).sample_mask(&st.mask).alpha_to_coverage_enable(st.a2c);
        let mut cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&st.blends);
        if let Some(op) = st.logic {
            cb = cb.logic_op_enable(true).logic_op(op);
        }
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(if p.is_mesh() { &DYNAMIC[..5] } else { &DYNAMIC[..] });
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        if matches!(part, Part::Whole | Part::Output) {
            rendering = rendering.color_attachment_formats(&st.colors).depth_attachment_format(st.depth_format).stencil_attachment_format(st.stencil_format);
        }
        let lib_flags = vk::PipelineCreateFlags::LIBRARY_KHR
            | b.flags
            | if b.retain_lto { vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT } else { vk::PipelineCreateFlags::empty() };
        let mut info = vk::GraphicsPipelineCreateInfo::default().flags(b.flags).layout(b.layout).dynamic_state(&dynamic).push_next(&mut rendering);
        let mesh = p.is_mesh();
        let mut lib = vk::GraphicsPipelineLibraryCreateInfoEXT::default();
        let mut link = vk::PipelineLibraryCreateInfoKHR::default().libraries(libraries);
        match part {
            Part::Whole => {
                info = info.stages(&stages).viewport_state(&vp).rasterization_state(&st.raster).multisample_state(&ms).depth_stencil_state(&st.depth).color_blend_state(&cb);
                if !mesh {
                    info = info.vertex_input_state(&vi).input_assembly_state(&ia);
                }
                if !libraries.is_empty() {
                    info = info.push_next(&mut link);
                }
            }
            Part::VertexInput => {
                lib = lib.flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
                info = info.flags(lib_flags).vertex_input_state(&vi).input_assembly_state(&ia).push_next(&mut lib);
            }
            Part::PreRaster => {
                lib = lib.flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
                info = info.flags(lib_flags).stages(&stages).viewport_state(&vp).rasterization_state(&st.raster).push_next(&mut lib);
            }
            Part::Fragment => {
                lib = lib.flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
                info = info.flags(lib_flags).stages(&stages).multisample_state(&ms).depth_stencil_state(&st.depth).push_next(&mut lib);
            }
            Part::Output => {
                lib = lib.flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
                info = info.flags(lib_flags).multisample_state(&ms).color_blend_state(&cb).push_next(&mut lib);
            }
        }
        let made = d.create_graphics_pipelines(b.cache, &[info], None);
        for m in modules {
            d.destroy_shader_module(m, None);
        }
        match made {
            Ok(v) => Ok(v[0]),
            Err((_, e)) => Err(format!("vkCreateGraphicsPipelines: {e}")),
        }
    }
}

///
/// # Safety
/// `b`'s handles must be live objects of `b.device`.
pub unsafe fn compute(b: &Builder<'_>, words: &[u32]) -> Result<vk::Pipeline, String> {
    unsafe {
        let m = module(b.device, words)?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main");
        let made = b.device.create_compute_pipelines(b.cache, &[vk::ComputePipelineCreateInfo::default().flags(b.flags).stage(stage).layout(b.layout)], None);
        b.device.destroy_shader_module(m, None);
        made.map(|v| v[0]).map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))
    }
}

/// One unlinked `VK_EXT_shader_object` for a stage, from SPIR-V or from a binary
/// `vkGetShaderBinaryDataEXT` gave on the same driver.
///
/// # Safety
/// `b`'s handles must be live objects of `b.device`.
pub unsafe fn shader_object(b: &Builder<'_>, stage: vk::ShaderStageFlags, words: &[u32], no_task: bool, binary: Option<&[u8]>) -> Result<vk::ShaderEXT, String> {
    let so = b.shader_object.ok_or("no VK_EXT_shader_object")?;
    let next = match stage {
        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::TESSELLATION_EVALUATION | vk::ShaderStageFlags::GEOMETRY => {
            vk::ShaderStageFlags::FRAGMENT
        }
        vk::ShaderStageFlags::TASK_EXT => vk::ShaderStageFlags::MESH_EXT,
        _ => vk::ShaderStageFlags::empty(),
    };
    let mut flags = vk::ShaderCreateFlagsEXT::empty();
    if stage == vk::ShaderStageFlags::MESH_EXT && no_task {
        flags |= vk::ShaderCreateFlagsEXT::NO_TASK_SHADER;
    }
    let spirv: &[u8] = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 4) };
    let (ty, bytes) = match binary {
        Some(b) => (vk::ShaderCodeTypeEXT::BINARY, b),
        None => (vk::ShaderCodeTypeEXT::SPIRV, spirv),
    };
    let info = vk::ShaderCreateInfoEXT::default()
        .flags(flags)
        .stage(stage)
        .next_stage(next)
        .code_type(ty)
        .code(bytes)
        .name(c"main")
        .set_layouts(b.set_layouts)
        .push_constant_ranges(b.push_ranges);
    unsafe {
        match so.create_shaders(&[info], None) {
            Ok(v) => Ok(v[0]),
            Err((_, e)) => Err(format!("vkCreateShadersEXT: {e}")),
        }
    }
}

/// A link of graphics pipeline libraries: fast (no link-time optimisation), or optimised
/// (`LINK_TIME_OPTIMIZATION`, from libraries made with `RETAIN_LINK_TIME_OPTIMIZATION_INFO`).
///
/// # Safety
/// `b`'s handles must be live objects of `b.device`.
pub unsafe fn link(b: &Builder<'_>, libraries: &[vk::Pipeline], optimise: bool) -> Result<vk::Pipeline, String> {
    let mut li = vk::PipelineLibraryCreateInfoKHR::default().libraries(libraries);
    let flags = b.flags | if optimise { vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT } else { vk::PipelineCreateFlags::empty() };
    let info = vk::GraphicsPipelineCreateInfo::default().flags(flags).layout(b.layout).push_next(&mut li);
    unsafe {
        b.device
            .create_graphics_pipelines(b.cache, &[info], None)
            .map(|v| v[0])
            .map_err(|(_, e)| format!("link vkCreateGraphicsPipelines: {e}"))
    }
}

