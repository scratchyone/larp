//! The measurement: make a Vulkan pipeline from the converted shader with
//! `CAPTURE_STATISTICS` / `CAPTURE_INTERNAL_REPRESENTATIONS` and read back
//! what the driver's compiler reports (`VK_KHR_pipeline_executable_properties`).

use std::ffi::{CStr, c_char, c_void};
use std::sync::Mutex;

use ash::vk;

/// Validation-layer messages since the last drain (`--validate`).
static MESSAGES: Mutex<Vec<String>> = Mutex::new(Vec::new());

unsafe extern "system" fn on_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the layer hands a valid callback-data struct for the call.
    let msg = unsafe { (*data).message_as_c_str() }
        .map(|m| m.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tag = if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        "error"
    } else {
        "warning"
    };
    if let Ok(mut m) = MESSAGES.lock() {
        m.push(format!("{tag}: {msg}"));
    }
    vk::FALSE
}

pub fn drain_messages() -> Vec<String> {
    MESSAGES
        .lock()
        .map(|mut m| std::mem::take(&mut *m))
        .unwrap_or_default()
}

use crate::spirv::{self, DescKind, Io, Model, Reflection, Scalar};

pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub device: ash::Device,
    pexec: Option<ash::khr::pipeline_executable_properties::Device>,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver: String,
    pub api_version: String,
    limits: vk::PhysicalDeviceLimits,
    subgroup_range: (u32, u32),
    pub has_mesh: bool,
    pub robust: bool,
    /// Build each pipeline through a fresh `VkPipelineCache` and return its
    /// data (`Measured::cache_blob`): the driver's own compiled code.
    pub dump_cache: bool,
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub driver: String,
    pub pipeline_executable_properties: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Stat {
    pub name: String,
    pub description: String,
    pub value: serde_json::Value,
}

#[derive(Clone, Debug, Default)]
pub struct Executable {
    pub name: String,
    pub description: String,
    pub stages: vk::ShaderStageFlags,
    pub subgroup_size: u32,
    pub stats: Vec<Stat>,
    /// (name, text) of each textual internal representation.
    pub irs: Vec<(String, String)>,
}

#[derive(Clone, Debug, Default)]
pub struct Measured {
    /// The executable for the stage under test.
    pub target: Executable,
    /// Partner stages the probe made up (not reported, kept for debugging).
    pub partners: Vec<Executable>,
    pub pipeline_kind: &'static str,
    pub compile_ms: f64,
    /// `vkGetPipelineCacheData` of a cache that held only this pipeline.
    pub cache_blob: Option<Vec<u8>>,
}

fn cstr(s: &[c_char]) -> String {
    // SAFETY: Vulkan fixed-size strings are NUL-terminated.
    unsafe { CStr::from_ptr(s.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn driver_version(vendor: u32, v: u32) -> String {
    if vendor == 0x10de {
        // NVIDIA packs 10.8.8.6 bits.
        format!("{}.{:02}", v >> 22, (v >> 14) & 0xff)
    } else {
        format!(
            "{}.{}.{}",
            vk::api_version_major(v),
            vk::api_version_minor(v),
            vk::api_version_patch(v)
        )
    }
}

const WANTED_EXTENSIONS: &[&CStr] = &[
    ash::khr::pipeline_executable_properties::NAME,
    ash::ext::mesh_shader::NAME,
    ash::ext::robustness2::NAME,
    ash::khr::deferred_host_operations::NAME,
    ash::khr::acceleration_structure::NAME,
    ash::khr::ray_query::NAME,
    ash::ext::shader_atomic_float::NAME,
    ash::ext::shader_atomic_float2::NAME,
    ash::ext::shader_image_atomic_int64::NAME,
    ash::nv::compute_shader_derivatives::NAME,
    ash::khr::fragment_shader_barycentric::NAME,
    ash::ext::fragment_shader_interlock::NAME,
    ash::ext::shader_stencil_export::NAME,
    ash::khr::shader_maximal_reconvergence::NAME,
    ash::khr::shader_quad_control::NAME,
    ash::khr::workgroup_memory_explicit_layout::NAME,
    ash::khr::shader_subgroup_uniform_control_flow::NAME,
    ash::nv::shader_subgroup_partitioned::NAME,
    ash::khr::fragment_shading_rate::NAME,
];

fn load(validate: bool) -> Result<(ash::Entry, ash::Instance), String> {
    // SAFETY: loading the system Vulkan loader.
    let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("no Vulkan loader: {e}"))?;
    let app = vk::ApplicationInfo::default()
        .application_name(c"blackwell-probe")
        .api_version(vk::make_api_version(0, 1, 3, 0));
    let layers = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
    let exts = [ash::ext::debug_utils::NAME.as_ptr()];
    let mut info = vk::InstanceCreateInfo::default().application_info(&app);
    if validate {
        info = info
            .enabled_layer_names(&layers)
            .enabled_extension_names(&exts);
    }
    // SAFETY: valid create info.
    let instance = unsafe { entry.create_instance(&info, None) }
        .map_err(|e| format!("vkCreateInstance: {e}"))?;
    Ok((entry, instance))
}

fn extensions(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Vec<String> {
    // SAFETY: valid physical device.
    unsafe { instance.enumerate_device_extension_properties(pd) }
        .unwrap_or_default()
        .iter()
        .map(|e| cstr(&e.extension_name))
        .collect()
}

pub fn list_devices() -> Result<Vec<DeviceInfo>, String> {
    let (_entry, instance) = load(false)?;
    // SAFETY: valid instance.
    let pds = unsafe { instance.enumerate_physical_devices() }.map_err(|e| e.to_string())?;
    let out = pds
        .iter()
        .enumerate()
        .map(|(index, &pd)| {
            // SAFETY: valid physical device.
            let p = unsafe { instance.get_physical_device_properties(pd) };
            let exts = extensions(&instance, pd);
            DeviceInfo {
                index,
                name: cstr(&p.device_name),
                vendor_id: p.vendor_id,
                driver: driver_version(p.vendor_id, p.driver_version),
                pipeline_executable_properties: exts.iter().any(|e| {
                    e.as_bytes() == ash::khr::pipeline_executable_properties::NAME.to_bytes()
                }),
            }
        })
        .collect();
    // SAFETY: nothing else uses the instance.
    unsafe { instance.destroy_instance(None) };
    Ok(out)
}

impl Gpu {
    /// `select`: a device index or a substring of its name; by default the
    /// first NVIDIA device, else the first device with the extension.
    pub fn open(select: Option<&str>, robust: bool, validate: bool) -> Result<Gpu, String> {
        let (entry, instance) = load(validate)?;
        let messenger = if validate {
            let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL,
                )
                .pfn_user_callback(Some(on_message));
            // SAFETY: valid create info.
            let m = unsafe { du.create_debug_utils_messenger(&info, None) }
                .map_err(|e| e.to_string())?;
            Some((du, m))
        } else {
            None
        };
        // SAFETY: valid instance.
        let pds = unsafe { instance.enumerate_physical_devices() }.map_err(|e| e.to_string())?;
        let props: Vec<_> = pds
            .iter()
            .map(|&pd| unsafe { instance.get_physical_device_properties(pd) })
            .collect();
        let has_pexec = |i: usize| {
            extensions(&instance, pds[i])
                .iter()
                .any(|e| e.as_bytes() == ash::khr::pipeline_executable_properties::NAME.to_bytes())
        };
        let pick = match select {
            Some(s) => match s.parse::<usize>() {
                Ok(i) if i < pds.len() => Some(i),
                _ => (0..pds.len()).find(|&i| {
                    cstr(&props[i].device_name)
                        .to_lowercase()
                        .contains(&s.to_lowercase())
                }),
            },
            None => (0..pds.len())
                .find(|&i| props[i].vendor_id == 0x10de && has_pexec(i))
                .or_else(|| (0..pds.len()).find(|&i| has_pexec(i))),
        };
        let pick = pick.or((select.is_none() && !pds.is_empty()).then_some(0));
        let Some(pi) = pick else {
            return Err("no such Vulkan device (try `devices`)".into());
        };
        let pd = pds[pi];
        let p = props[pi];
        let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
        {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p13);
            // SAFETY: valid physical device; the chain is a core 1.3 struct.
            unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
        }
        let subgroup_range = (p13.min_subgroup_size, p13.max_subgroup_size);
        let available = extensions(&instance, pd);
        let has = |n: &CStr| available.iter().any(|e| e.as_bytes() == n.to_bytes());
        let stats_ext = has(ash::khr::pipeline_executable_properties::NAME);
        let mut enabled: Vec<*const c_char> = Vec::new();
        for &e in WANTED_EXTENSIONS {
            if has(e) {
                enabled.push(e.as_ptr());
            }
        }
        let has_accel = has(ash::khr::acceleration_structure::NAME)
            && has(ash::khr::deferred_host_operations::NAME);
        if !has_accel {
            enabled.retain(|&e| {
                // SAFETY: pointers into the static CStr list.
                let n = unsafe { CStr::from_ptr(e) };
                n != ash::khr::acceleration_structure::NAME && n != ash::khr::ray_query::NAME
            });
        }
        let on = |n: &CStr| enabled.iter().any(|&e| unsafe { CStr::from_ptr(e) } == n);

        // Query every feature the device has for the extensions we enable,
        // then enable them all (minus robustness, which is the caller's call).
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut pexec = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut af = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
        let mut af2 = vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT::default();
        let mut i64img = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut deriv = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
        let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
        let mut maxrec = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
        let mut quad = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
        let mut wgml = vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default();
        let mut ucf = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default();
        let mut fsr = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default();
        macro_rules! chain {
            ($head:expr) => {{
                let mut h = $head
                    .push_next(&mut f11)
                    .push_next(&mut f12)
                    .push_next(&mut f13);
                if stats_ext {
                    h = h.push_next(&mut pexec);
                }
                if on(ash::ext::mesh_shader::NAME) {
                    h = h.push_next(&mut mesh);
                }
                if on(ash::ext::robustness2::NAME) {
                    h = h.push_next(&mut rob2);
                }
                if on(ash::khr::acceleration_structure::NAME) {
                    h = h.push_next(&mut accel);
                }
                if on(ash::khr::ray_query::NAME) {
                    h = h.push_next(&mut rq);
                }
                if on(ash::ext::shader_atomic_float::NAME) {
                    h = h.push_next(&mut af);
                }
                if on(ash::ext::shader_atomic_float2::NAME) {
                    h = h.push_next(&mut af2);
                }
                if on(ash::ext::shader_image_atomic_int64::NAME) {
                    h = h.push_next(&mut i64img);
                }
                if on(ash::nv::compute_shader_derivatives::NAME) {
                    h = h.push_next(&mut deriv);
                }
                if on(ash::khr::fragment_shader_barycentric::NAME) {
                    h = h.push_next(&mut bary);
                }
                if on(ash::ext::fragment_shader_interlock::NAME) {
                    h = h.push_next(&mut interlock);
                }
                if on(ash::khr::shader_maximal_reconvergence::NAME) {
                    h = h.push_next(&mut maxrec);
                }
                if on(ash::khr::shader_quad_control::NAME) {
                    h = h.push_next(&mut quad);
                }
                if on(ash::khr::workgroup_memory_explicit_layout::NAME) {
                    h = h.push_next(&mut wgml);
                }
                if on(ash::khr::shader_subgroup_uniform_control_flow::NAME) {
                    h = h.push_next(&mut ucf);
                }
                if on(ash::khr::fragment_shading_rate::NAME) {
                    h = h.push_next(&mut fsr);
                }
                h
            }};
        }
        let mut base = vk::PhysicalDeviceFeatures2::default();
        {
            let mut q = chain!(vk::PhysicalDeviceFeatures2::default());
            // SAFETY: the chain holds only structs of enabled extensions.
            unsafe { instance.get_physical_device_features2(pd, &mut q) };
            base.features = q.features;
        }
        // Unlink everything before re-chaining for device creation.
        macro_rules! unlink {
            ($($s:ident),*) => { $( $s.p_next = std::ptr::null_mut(); )* };
        }
        unlink!(
            f11, f12, f13, pexec, mesh, rob2, accel, rq, af, af2, i64img, deriv, bary, interlock,
            maxrec, quad, wgml, ucf, fsr
        );
        pexec.pipeline_executable_info = vk::TRUE;
        // Shading-rate features drag in attachment rules we do not set up.
        mesh.primitive_fragment_shading_rate_mesh_shader = vk::FALSE;
        accel.acceleration_structure_capture_replay = vk::FALSE;
        let has_mesh = on(ash::ext::mesh_shader::NAME) && mesh.mesh_shader == vk::TRUE;
        // D3D12 semantics: out-of-bounds buffer views read 0 and write
        // nothing; vkd3d-proton gets that from robustBufferAccess(2).
        let rba = base.features.robust_buffer_access;
        base.features.robust_buffer_access = if robust { rba } else { vk::FALSE };
        f13.robust_image_access = if robust {
            f13.robust_image_access
        } else {
            vk::FALSE
        };
        rob2.robust_buffer_access2 = if robust {
            rob2.robust_buffer_access2
        } else {
            vk::FALSE
        };
        rob2.robust_image_access2 = vk::FALSE;
        if rob2.robust_buffer_access2 == vk::TRUE {
            base.features.robust_buffer_access = vk::TRUE;
        }

        let features = chain!(base);
        // SAFETY: valid physical device.
        let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let family = families
            .iter()
            .position(|f| {
                f.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .or_else(|| {
                families
                    .iter()
                    .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
            })
            .ok_or("no compute queue")? as u32;
        let prio = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&prio)];
        let mut features = features;
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&enabled)
            .push_next(&mut features);
        // SAFETY: valid create info; every chained struct outlives the call.
        let device = unsafe { instance.create_device(pd, &info, None) }
            .map_err(|e| format!("vkCreateDevice: {e}"))?;
        let pexec_fn = stats_ext
            .then(|| ash::khr::pipeline_executable_properties::Device::new(&instance, &device));
        let robust_on = robust && rba == vk::TRUE;
        Ok(Gpu {
            name: cstr(&p.device_name),
            vendor_id: p.vendor_id,
            device_id: p.device_id,
            driver: driver_version(p.vendor_id, p.driver_version),
            api_version: format!(
                "{}.{}.{}",
                vk::api_version_major(p.api_version),
                vk::api_version_minor(p.api_version),
                vk::api_version_patch(p.api_version)
            ),
            limits: p.limits,
            subgroup_range,
            has_mesh,
            robust: robust_on,
            dump_cache: false,
            _entry: entry,
            instance,
            device,
            pexec: pexec_fn,
            messenger,
        })
    }

    pub fn max_push_constants(&self) -> u32 {
        self.limits.max_push_constants_size.min(256)
    }

    fn descriptor_count(&self, kind: DescKind) -> u32 {
        let l = &self.limits;
        let per_stage = match kind {
            DescKind::Sampler => l.max_per_stage_descriptor_samplers,
            DescKind::SampledImage
            | DescKind::UniformTexelBuffer
            | DescKind::CombinedImageSampler => l.max_per_stage_descriptor_sampled_images,
            DescKind::StorageImage | DescKind::StorageTexelBuffer => {
                l.max_per_stage_descriptor_storage_images
            }
            DescKind::StorageBuffer => l.max_per_stage_descriptor_storage_buffers,
            DescKind::UniformBuffer => l.max_per_stage_descriptor_uniform_buffers,
            DescKind::InputAttachment => l.max_per_stage_descriptor_input_attachments,
            DescKind::AccelerationStructure => 1024,
        };
        // Two bindless arrays may share one per-stage budget (texel buffers
        // and images, SRV and UAV buffers): give each a quarter.
        (per_stage / 4).clamp(1, 65_536)
    }

    fn set_layouts(&self, r: &Reflection) -> Result<Vec<vk::DescriptorSetLayout>, String> {
        let max_set = r.bindings.iter().map(|b| b.set).max();
        let mut out = Vec::new();
        let Some(max_set) = max_set else {
            return Ok(out);
        };
        for set in 0..=max_set {
            let binds: Vec<vk::DescriptorSetLayoutBinding> = r
                .bindings
                .iter()
                .filter(|b| b.set == set)
                .map(|b| {
                    let ty = match b.kind {
                        DescKind::Sampler => vk::DescriptorType::SAMPLER,
                        DescKind::CombinedImageSampler => {
                            vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                        }
                        DescKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
                        DescKind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
                        DescKind::UniformTexelBuffer => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                        DescKind::StorageTexelBuffer => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                        DescKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
                        DescKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
                        DescKind::InputAttachment => vk::DescriptorType::INPUT_ATTACHMENT,
                        DescKind::AccelerationStructure => {
                            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR
                        }
                    };
                    let count = b.count.unwrap_or_else(|| self.descriptor_count(b.kind));
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b.binding)
                        .descriptor_type(ty)
                        .descriptor_count(count)
                        .stage_flags(vk::ShaderStageFlags::ALL)
                })
                .collect();
            let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds);
            // SAFETY: valid create info.
            let l = unsafe { self.device.create_descriptor_set_layout(&info, None) }
                .map_err(|e| format!("descriptor set {set}: {e}"))?;
            out.push(l);
        }
        Ok(out)
    }

    fn module(&self, words: &[u32]) -> Result<vk::ShaderModule, String> {
        let info = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: valid SPIR-V words.
        unsafe { self.device.create_shader_module(&info, None) }
            .map_err(|e| format!("vkCreateShaderModule: {e}"))
    }

    /// Compile `spirv` (already reflected as `r`) in a pipeline of its own and
    /// read the driver's statistics.
    pub fn measure(
        &self,
        spirv: &[u32],
        r: &Reflection,
        wave_size: u32,
    ) -> Result<Measured, String> {
        let layouts = self.set_layouts(r)?;
        let pc = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::ALL)
            .offset(0)
            .size(r.push_constant_bytes.div_ceil(4) * 4)];
        let mut pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
        if r.push_constant_bytes > 0 {
            pl_info = pl_info.push_constant_ranges(&pc);
        }
        let mut cleanup_modules = Vec::new();
        // SAFETY: valid create info.
        let layout = unsafe { self.device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| e.to_string());
        let cache = if self.dump_cache {
            // SAFETY: valid create info.
            unsafe { self.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .unwrap_or(vk::PipelineCache::null())
        } else {
            vk::PipelineCache::null()
        };
        let result = layout.clone().and_then(|layout| {
            let flags = if self.pexec.is_some() {
                vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR
                    | vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR
            } else {
                vk::PipelineCreateFlags::empty()
            };
            let main = self.module(spirv)?;
            cleanup_modules.push(main);
            let start = std::time::Instant::now();
            let mut make = |flags: vk::PipelineCreateFlags, cache: vk::PipelineCache| -> Result<(vk::Pipeline, &'static str, vk::ShaderStageFlags), String> { Ok(match r.model {
                Some(Model::Compute) => {
                    let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                        .required_subgroup_size(wave_size);
                    let mut stage = vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(main)
                        .name(c"main");
                    let (lo, hi) = self.subgroup_range;
                    if wave_size != 0 && (wave_size < lo || wave_size > hi) {
                        return Err(format!(
                            "shader requires wave size {wave_size}; this device runs {lo}..{hi}"
                        ));
                    }
                    if wave_size != 0 {
                        stage = stage.push_next(&mut req);
                    }
                    let info = vk::ComputePipelineCreateInfo::default()
                        .flags(flags)
                        .stage(stage)
                        .layout(layout);
                    // SAFETY: valid create info.
                    let p = unsafe {
                        self.device.create_compute_pipelines(
                            cache,
                            &[info],
                            None,
                        )
                    }
                    .map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))?[0];
                    (p, "compute", vk::ShaderStageFlags::COMPUTE)
                }
                Some(Model::Fragment) => {
                    let (prod, is_mesh) = spirv::producer_for(&r.inputs);
                    if is_mesh && !self.has_mesh {
                        return Err(
                            "pixel shader reads per-primitive inputs; device has no mesh shaders"
                                .into(),
                        );
                    }
                    let pm = self.module(&prod)?;
                    cleanup_modules.push(pm);
                    let pre = if is_mesh {
                        vk::ShaderStageFlags::MESH_EXT
                    } else {
                        vk::ShaderStageFlags::VERTEX
                    };
                    let p = self.graphics(
                        &[(pre, pm), (vk::ShaderStageFlags::FRAGMENT, main)],
                        r,
                        None,
                        layout,
                        flags,
                        cache,
                    )?;
                    (
                        p,
                        if is_mesh {
                            "mesh+pixel (made-up mesh)"
                        } else {
                            "vertex+pixel (made-up vertex)"
                        },
                        vk::ShaderStageFlags::FRAGMENT,
                    )
                }
                Some(Model::Vertex) => {
                    let fs = spirv::consumer_for(&r.outputs);
                    let fm = self.module(&fs)?;
                    cleanup_modules.push(fm);
                    let fr = spirv::reflect(&fs)?;
                    let p = self.graphics(
                        &[
                            (vk::ShaderStageFlags::VERTEX, main),
                            (vk::ShaderStageFlags::FRAGMENT, fm),
                        ],
                        &fr,
                        Some(&r.inputs),
                        layout,
                        flags,
                        cache,
                    )?;
                    (
                        p,
                        "vertex+pixel (made-up pixel)",
                        vk::ShaderStageFlags::VERTEX,
                    )
                }
                Some(Model::Mesh) => {
                    if !self.has_mesh {
                        return Err("device has no mesh shaders".into());
                    }
                    let fs = spirv::consumer_for(&r.outputs);
                    let fm = self.module(&fs)?;
                    cleanup_modules.push(fm);
                    let fr = spirv::reflect(&fs)?;
                    let p = self.graphics(
                        &[
                            (vk::ShaderStageFlags::MESH_EXT, main),
                            (vk::ShaderStageFlags::FRAGMENT, fm),
                        ],
                        &fr,
                        None,
                        layout,
                        flags,
                        cache,
                    )?;
                    (
                        p,
                        "mesh+pixel (made-up pixel)",
                        vk::ShaderStageFlags::MESH_EXT,
                    )
                }
                other => return Err(format!("stage {other:?} is not supported yet")),
            }) };
            let (pipeline, kind, target_stage) = make(flags, vk::PipelineCache::null())?;
            // Drivers may skip caching pipelines built with CAPTURE_* flags: the
            // cached copy is a plain build of the same pipeline.
            let cached = if cache != vk::PipelineCache::null() {
                make(vk::PipelineCreateFlags::empty(), cache).map(|(p, _, _)| p).ok()
            } else {
                None
            };
            let compile_ms = start.elapsed().as_secs_f64() * 1e3;
            let execs = self.executables(pipeline);
            // SAFETY: the pipelines are ours and idle.
            unsafe {
                self.device.destroy_pipeline(pipeline, None);
                if let Some(p) = cached {
                    self.device.destroy_pipeline(p, None);
                }
            }
            let execs = execs?;
            let (target, partners): (Vec<_>, Vec<_>) = execs
                .into_iter()
                .partition(|e| e.stages.intersects(target_stage));
            let target = match (target.into_iter().next(), &self.pexec) {
                (Some(t), _) => t,
                (None, None) => Executable::default(),
                (None, Some(_)) => return Err("driver reported no executable for the stage".into()),
            };
            let cache_blob = (cache != vk::PipelineCache::null())
                // SAFETY: the cache is ours.
                .then(|| unsafe { self.device.get_pipeline_cache_data(cache) }.ok())
                .flatten();
            Ok(Measured {
                target,
                partners,
                pipeline_kind: kind,
                compile_ms,
                cache_blob,
            })
        });
        // SAFETY: nothing uses these any more.
        unsafe {
            for m in cleanup_modules {
                self.device.destroy_shader_module(m, None);
            }
            if let Ok(l) = layout {
                self.device.destroy_pipeline_layout(l, None);
            }
            if cache != vk::PipelineCache::null() {
                self.device.destroy_pipeline_cache(cache, None);
            }
            for l in layouts {
                self.device.destroy_descriptor_set_layout(l, None);
            }
        }
        result
    }

    fn graphics(
        &self,
        stages: &[(vk::ShaderStageFlags, vk::ShaderModule)],
        fs: &Reflection,
        vertex_inputs: Option<&[Io]>,
        layout: vk::PipelineLayout,
        flags: vk::PipelineCreateFlags,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, String> {
        let infos: Vec<_> = stages
            .iter()
            .map(|&(s, m)| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(s)
                    .module(m)
                    .name(c"main")
            })
            .collect();
        let is_mesh = stages.iter().any(|s| s.0 == vk::ShaderStageFlags::MESH_EXT);

        // Vertex inputs: one packed buffer, each attribute at its own offset.
        let mut attrs = Vec::new();
        let mut offset = 0u32;
        for io in vertex_inputs.unwrap_or(&[]) {
            let fmt = match (io.scalar, io.comps) {
                (Scalar::F32, 1) => vk::Format::R32_SFLOAT,
                (Scalar::F32, 2) => vk::Format::R32G32_SFLOAT,
                (Scalar::F32, 3) => vk::Format::R32G32B32_SFLOAT,
                (Scalar::F32, _) => vk::Format::R32G32B32A32_SFLOAT,
                (Scalar::I32, 1) => vk::Format::R32_SINT,
                (Scalar::I32, 2) => vk::Format::R32G32_SINT,
                (Scalar::I32, 3) => vk::Format::R32G32B32_SINT,
                (Scalar::I32, _) => vk::Format::R32G32B32A32_SINT,
                (Scalar::U32, 1) => vk::Format::R32_UINT,
                (Scalar::U32, 2) => vk::Format::R32G32_UINT,
                (Scalar::U32, 3) => vk::Format::R32G32B32_UINT,
                (Scalar::U32, _) => vk::Format::R32G32B32A32_UINT,
            };
            for l in 0..io.array.max(1) {
                attrs.push(
                    vk::VertexInputAttributeDescription::default()
                        .location(io.location + l)
                        .binding(0)
                        .format(fmt)
                        .offset(offset),
                );
                offset += 16;
            }
        }
        let vb = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(offset.max(16))
            .input_rate(vk::VertexInputRate::VERTEX)];
        let mut vi = vk::PipelineVertexInputStateCreateInfo::default();
        if !attrs.is_empty() {
            vi = vi
                .vertex_binding_descriptions(&vb)
                .vertex_attribute_descriptions(&attrs);
        }
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        // Colour targets: one per pixel-shader output location, in a format
        // of the output's kind (16-bit float for floats, 32-bit for ints).
        let max_loc = fs
            .outputs
            .iter()
            .map(|o| o.location + o.array.max(1) - 1)
            .max();
        let mut formats = vec![vk::Format::UNDEFINED; max_loc.map_or(0, |m| m as usize + 1)];
        for o in &fs.outputs {
            for l in 0..o.array.max(1) {
                formats[(o.location + l) as usize] = match o.scalar {
                    Scalar::F32 => vk::Format::R16G16B16A16_SFLOAT,
                    Scalar::I32 => vk::Format::R32G32B32A32_SINT,
                    Scalar::U32 => vk::Format::R32G32B32A32_UINT,
                };
            }
        }
        let blends: Vec<_> = formats
            .iter()
            .map(|_| {
                vk::PipelineColorBlendAttachmentState::default()
                    .color_write_mask(vk::ColorComponentFlags::RGBA)
            })
            .collect();
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        let writes_depth = fs.output_builtins.contains(&spirv::builtin::FRAG_DEPTH);
        let writes_stencil = fs
            .output_builtins
            .contains(&spirv::builtin::FRAG_STENCIL_REF);
        let depth_format = if writes_stencil {
            vk::Format::D32_SFLOAT_S8_UINT
        } else if writes_depth {
            vk::Format::D32_SFLOAT
        } else {
            vk::Format::UNDEFINED
        };
        let dss = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(writes_depth || writes_stencil)
            .depth_write_enable(writes_depth)
            .depth_compare_op(vk::CompareOp::ALWAYS)
            .stencil_test_enable(writes_stencil);
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&formats)
            .depth_attachment_format(depth_format);
        if writes_stencil {
            rendering = rendering.stencil_attachment_format(depth_format);
        }
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .stages(&infos)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&dss)
            .color_blend_state(&cb)
            .dynamic_state(&ds)
            .layout(layout)
            .push_next(&mut rendering);
        if !is_mesh {
            info = info.vertex_input_state(&vi).input_assembly_state(&ia);
        }
        // SAFETY: valid create info; everything referenced lives to the end of the call.
        let p = unsafe {
            self.device
                .create_graphics_pipelines(cache, &[info], None)
        }
        .map_err(|(_, e)| format!("vkCreateGraphicsPipelines: {e}"))?;
        Ok(p[0])
    }

    pub fn has_stats(&self) -> bool {
        self.pexec.is_some()
    }

    fn executables(&self, pipeline: vk::Pipeline) -> Result<Vec<Executable>, String> {
        let Some(pexec) = &self.pexec else {
            return Ok(Vec::new());
        };
        let info = vk::PipelineInfoKHR::default().pipeline(pipeline);
        // SAFETY: valid pipeline made with the capture flags.
        let props = unsafe { pexec.get_pipeline_executable_properties(&info) }
            .map_err(|e| format!("vkGetPipelineExecutablePropertiesKHR: {e}"))?;
        let mut out = Vec::new();
        for (i, p) in props.iter().enumerate() {
            let ei = vk::PipelineExecutableInfoKHR::default()
                .pipeline(pipeline)
                .executable_index(i as u32);
            // SAFETY: as above.
            let stats = unsafe { pexec.get_pipeline_executable_statistics(&ei) }
                .map_err(|e| format!("vkGetPipelineExecutableStatisticsKHR: {e}"))?;
            let stats = stats
                .iter()
                .map(|s| {
                    // SAFETY: the union member matches the format the driver set.
                    let value = unsafe {
                        match s.format {
                            vk::PipelineExecutableStatisticFormatKHR::BOOL32 => {
                                serde_json::json!(s.value.b32 != 0)
                            }
                            vk::PipelineExecutableStatisticFormatKHR::INT64 => {
                                serde_json::json!(s.value.i64)
                            }
                            vk::PipelineExecutableStatisticFormatKHR::UINT64 => {
                                serde_json::json!(s.value.u64)
                            }
                            vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => {
                                serde_json::json!(s.value.f64)
                            }
                            _ => serde_json::Value::Null,
                        }
                    };
                    Stat {
                        name: cstr(&s.name),
                        description: cstr(&s.description),
                        value,
                    }
                })
                .collect();
            out.push(Executable {
                name: cstr(&p.name),
                description: cstr(&p.description),
                stages: p.stages,
                subgroup_size: p.subgroup_size,
                stats,
                irs: self.irs(pexec, &ei),
            });
        }
        Ok(out)
    }

    fn irs(
        &self,
        pexec: &ash::khr::pipeline_executable_properties::Device,
        ei: &vk::PipelineExecutableInfoKHR,
    ) -> Vec<(String, String)> {
        let f = pexec
            .fp()
            .get_pipeline_executable_internal_representations_khr;
        let dev = self.device.handle();
        let mut count = 0u32;
        // SAFETY: standard two-call enumeration, then a third call with buffers.
        unsafe {
            if f(dev, ei, &mut count, std::ptr::null_mut()) != vk::Result::SUCCESS || count == 0 {
                return Vec::new();
            }
            let mut reps =
                vec![vk::PipelineExecutableInternalRepresentationKHR::default(); count as usize];
            let r = f(dev, ei, &mut count, reps.as_mut_ptr());
            if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
                return Vec::new();
            }
            let mut bufs: Vec<Vec<u8>> =
                reps.iter().map(|r| vec![0u8; r.data_size.max(1)]).collect();
            for (rep, buf) in reps.iter_mut().zip(bufs.iter_mut()) {
                rep.p_data = buf.as_mut_ptr().cast();
                rep.data_size = buf.len();
            }
            let r = f(dev, ei, &mut count, reps.as_mut_ptr());
            if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
                return Vec::new();
            }
            reps.iter()
                .zip(bufs)
                .filter(|(rep, _)| rep.is_text == vk::TRUE)
                .map(|(rep, buf)| {
                    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                    (
                        cstr(&rep.name),
                        String::from_utf8_lossy(&buf[..end]).into_owned(),
                    )
                })
                .collect()
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: nothing else holds the device or instance.
        unsafe {
            self.device.destroy_device(None);
            if let Some((du, m)) = self.messenger.take() {
                du.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}
