//! The Vulkan arm: device made by hand with Streamline's and NGX's
//! requirements (manual hooking, `slSetVulkanInfo`), swap chain through the
//! interposer's proxies, DLSS SR or RR via the NGX core's Vulkan exports,
//! DLSS-G 2x + Reflex via Streamline, HDR10 swap chain, and larp's input
//! rings (depth/MV 8 slots, HUD-less/UI 6 slots) guarded by DLSS-G's
//! inputs-processing fence.

use crate::json::Json;
use crate::scene;
use crate::sl;
use crate::sl_abi as abi;
use crate::stats;
use crate::{Opts, say};
use ash::vk;
use std::ffi::{CStr, CString, c_char, c_void};

const GEN_SPV: &[u8] = include_bytes!("../shaders/out/gen.spv");
const ENCODE_SPV: &[u8] = include_bytes!("../shaders/out/encode.spv");
const LOAD_SPV: &[u8] = include_bytes!("../shaders/out/load.spv");

const DEPTH_RING: usize = 8;
const HUD_RING: usize = 6;
const IN_FLIGHT: usize = 3;
const TS_PER_FRAME: u32 = 8;

struct Img {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    format: vk::Format,
    w: u32,
    h: u32,
    usage: vk::ImageUsageFlags,
}

struct Ctx {
    entry: ash::Entry,
    instance: ash::Instance,
    pd: vk::PhysicalDevice,
    device: ash::Device,
    mem_props: vk::PhysicalDeviceMemoryProperties,
}

fn find_mem(c: &Ctx, bits: u32, want: vk::MemoryPropertyFlags) -> u32 {
    (0..c.mem_props.memory_type_count)
        .find(|&i| bits & (1 << i) != 0 && c.mem_props.memory_types[i as usize].property_flags.contains(want))
        .expect("memory type")
}

fn image(c: &Ctx, w: u32, h: u32, format: vk::Format, usage: vk::ImageUsageFlags) -> Img {
    unsafe {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = c.device.create_image(&info, None).unwrap();
        let req = c.device.get_image_memory_requirements(image);
        let mem = c
            .device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(find_mem(c, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)),
                None,
            )
            .unwrap();
        c.device.bind_image_memory(image, mem, 0).unwrap();
        let view = c
            .device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(color_range()),
                None,
            )
            .unwrap();
        Img { image, memory: mem, view, format, w, h, usage }
    }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}

struct Buf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    ptr: *mut u8,
}

fn buffer(c: &Ctx, size: u64, usage: vk::BufferUsageFlags, host: bool) -> Buf {
    unsafe {
        let b = c.device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None).unwrap();
        let req = c.device.get_buffer_memory_requirements(b);
        let flags = if host {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        let ti = (0..c.mem_props.memory_type_count)
            .find(|&i| req.memory_type_bits & (1 << i) != 0 && c.mem_props.memory_types[i as usize].property_flags.contains(flags))
            .unwrap_or_else(|| {
                find_mem(c, req.memory_type_bits, if host { vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT } else { vk::MemoryPropertyFlags::DEVICE_LOCAL })
            });
        let m = c.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ti), None).unwrap();
        c.device.bind_buffer_memory(b, m, 0).unwrap();
        let ptr = if host { c.device.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u8 } else { std::ptr::null_mut() };
        Buf { buffer: b, memory: m, size, ptr }
    }
}

fn barrier(d: &ash::Device, cb: vk::CommandBuffer, img: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout) {
    let b = vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::MEMORY_READ)
        .dst_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::MEMORY_READ)
        .old_layout(from)
        .new_layout(to)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(img)
        .subresource_range(color_range());
    unsafe {
        d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
    }
}

fn full_barrier(d: &ash::Device, cb: vk::CommandBuffer) {
    let m = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::MEMORY_READ)
        .dst_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::MEMORY_READ);
    unsafe { d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[m], &[], &[]) };
}

struct Pipe {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    set_layout: vk::DescriptorSetLayout,
}

fn pipe(c: &Ctx, spv: &[u8], kinds: &[vk::DescriptorType], push: u32) -> Pipe {
    unsafe {
        let words: Vec<u32> = spv.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let module = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).unwrap();
        let bindings: Vec<_> = kinds
            .iter()
            .enumerate()
            .map(|(i, &k)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(k).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
            .collect();
        let set_layout = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).unwrap();
        let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: push }];
        let sls = [set_layout];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&ranges), None).unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipeline = c
            .device
            .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
            .map_err(|e| e.1)
            .unwrap()[0];
        Pipe { layout, pipeline, set_layout }
    }
}

fn storage_set(c: &Ctx, pool: vk::DescriptorPool, p: &Pipe, views: &[vk::ImageView]) -> vk::DescriptorSet {
    unsafe {
        let sls = [p.set_layout];
        let set = c.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sls)).unwrap()[0];
        let infos: Vec<[vk::DescriptorImageInfo; 1]> =
            views.iter().map(|&v| [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: v, image_layout: vk::ImageLayout::GENERAL }]).collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(info))
            .collect();
        c.device.update_descriptor_sets(&writes, &[]);
        set
    }
}

fn ngx_res(img: &Img, rw: bool) -> NgxResourceVk {
    NgxResourceVk {
        image_view: img.view.as_raw(),
        image: img.image.as_raw(),
        range: color_range(),
        format: img.format.as_raw(),
        width: img.w,
        height: img.h,
        kind: 0,
        read_write: rw,
    }
}

use ash::vk::Handle;

/// `NVSDK_NGX_Resource_VK` (image-view arm of its union).
#[repr(C)]
struct NgxResourceVk {
    image_view: u64,
    image: u64,
    range: vk::ImageSubresourceRange,
    format: i32,
    width: u32,
    height: u32,
    kind: u32,
    read_write: bool,
}

fn sl_res(img: &Img, layout: vk::ImageLayout) -> abi::Resource {
    let mut r = abi::Resource::texture(img.image.as_raw() as *mut c_void, layout.as_raw() as u32);
    r.memory = img.memory.as_raw() as *mut c_void;
    r.view = img.view.as_raw() as *mut c_void;
    r.width = img.w;
    r.height = img.h;
    r.native_format = img.format.as_raw() as u32;
    r.mip_levels = 1;
    r.array_layers = 1;
    r.usage = img.usage.as_raw();
    r
}

fn set_feature_bits12(f: &mut vk::PhysicalDeviceVulkan12Features, names: &[String]) -> Vec<String> {
    let mut unknown = Vec::new();
    for n in names {
        macro_rules! m { ($($k:literal => $f:ident),* $(,)?) => { match n.as_str() { $($k => f.$f = vk::TRUE,)* _ => unknown.push(n.clone()) } } }
        m!(
            "samplerMirrorClampToEdge" => sampler_mirror_clamp_to_edge, "drawIndirectCount" => draw_indirect_count,
            "storageBuffer8BitAccess" => storage_buffer8_bit_access, "uniformAndStorageBuffer8BitAccess" => uniform_and_storage_buffer8_bit_access,
            "storagePushConstant8" => storage_push_constant8, "shaderBufferInt64Atomics" => shader_buffer_int64_atomics,
            "shaderSharedInt64Atomics" => shader_shared_int64_atomics, "shaderFloat16" => shader_float16, "shaderInt8" => shader_int8,
            "descriptorIndexing" => descriptor_indexing,
            "shaderInputAttachmentArrayDynamicIndexing" => shader_input_attachment_array_dynamic_indexing,
            "shaderUniformTexelBufferArrayDynamicIndexing" => shader_uniform_texel_buffer_array_dynamic_indexing,
            "shaderStorageTexelBufferArrayDynamicIndexing" => shader_storage_texel_buffer_array_dynamic_indexing,
            "shaderUniformBufferArrayNonUniformIndexing" => shader_uniform_buffer_array_non_uniform_indexing,
            "shaderSampledImageArrayNonUniformIndexing" => shader_sampled_image_array_non_uniform_indexing,
            "shaderStorageBufferArrayNonUniformIndexing" => shader_storage_buffer_array_non_uniform_indexing,
            "shaderStorageImageArrayNonUniformIndexing" => shader_storage_image_array_non_uniform_indexing,
            "shaderInputAttachmentArrayNonUniformIndexing" => shader_input_attachment_array_non_uniform_indexing,
            "shaderUniformTexelBufferArrayNonUniformIndexing" => shader_uniform_texel_buffer_array_non_uniform_indexing,
            "shaderStorageTexelBufferArrayNonUniformIndexing" => shader_storage_texel_buffer_array_non_uniform_indexing,
            "descriptorBindingUniformBufferUpdateAfterBind" => descriptor_binding_uniform_buffer_update_after_bind,
            "descriptorBindingSampledImageUpdateAfterBind" => descriptor_binding_sampled_image_update_after_bind,
            "descriptorBindingStorageImageUpdateAfterBind" => descriptor_binding_storage_image_update_after_bind,
            "descriptorBindingStorageBufferUpdateAfterBind" => descriptor_binding_storage_buffer_update_after_bind,
            "descriptorBindingUniformTexelBufferUpdateAfterBind" => descriptor_binding_uniform_texel_buffer_update_after_bind,
            "descriptorBindingStorageTexelBufferUpdateAfterBind" => descriptor_binding_storage_texel_buffer_update_after_bind,
            "descriptorBindingUpdateUnusedWhilePending" => descriptor_binding_update_unused_while_pending,
            "descriptorBindingPartiallyBound" => descriptor_binding_partially_bound,
            "descriptorBindingVariableDescriptorCount" => descriptor_binding_variable_descriptor_count,
            "runtimeDescriptorArray" => runtime_descriptor_array, "samplerFilterMinmax" => sampler_filter_minmax,
            "scalarBlockLayout" => scalar_block_layout, "imagelessFramebuffer" => imageless_framebuffer,
            "uniformBufferStandardLayout" => uniform_buffer_standard_layout, "shaderSubgroupExtendedTypes" => shader_subgroup_extended_types,
            "separateDepthStencilLayouts" => separate_depth_stencil_layouts, "hostQueryReset" => host_query_reset,
            "timelineSemaphore" => timeline_semaphore, "bufferDeviceAddress" => buffer_device_address,
            "bufferDeviceAddressCaptureReplay" => buffer_device_address_capture_replay,
            "bufferDeviceAddressMultiDevice" => buffer_device_address_multi_device, "vulkanMemoryModel" => vulkan_memory_model,
            "vulkanMemoryModelDeviceScope" => vulkan_memory_model_device_scope,
            "vulkanMemoryModelAvailabilityVisibilityChains" => vulkan_memory_model_availability_visibility_chains,
            "shaderOutputViewportIndex" => shader_output_viewport_index, "shaderOutputLayer" => shader_output_layer,
            "subgroupBroadcastDynamicId" => subgroup_broadcast_dynamic_id,
        );
    }
    unknown
}

fn set_feature_bits13(f: &mut vk::PhysicalDeviceVulkan13Features, names: &[String]) -> Vec<String> {
    let mut unknown = Vec::new();
    for n in names {
        macro_rules! m { ($($k:literal => $f:ident),* $(,)?) => { match n.as_str() { $($k => f.$f = vk::TRUE,)* _ => unknown.push(n.clone()) } } }
        m!(
            "robustImageAccess" => robust_image_access, "inlineUniformBlock" => inline_uniform_block,
            "descriptorBindingInlineUniformBlockUpdateAfterBind" => descriptor_binding_inline_uniform_block_update_after_bind,
            "pipelineCreationCacheControl" => pipeline_creation_cache_control, "privateData" => private_data,
            "shaderDemoteToHelperInvocation" => shader_demote_to_helper_invocation, "shaderTerminateInvocation" => shader_terminate_invocation,
            "subgroupSizeControl" => subgroup_size_control, "computeFullSubgroups" => compute_full_subgroups,
            "synchronization2" => synchronization2, "textureCompressionASTC_HDR" => texture_compression_astc_hdr,
            "shaderZeroInitializeWorkgroupMemory" => shader_zero_initialize_workgroup_memory, "dynamicRendering" => dynamic_rendering,
            "shaderIntegerDotProduct" => shader_integer_dot_product, "maintenance4" => maintenance4,
        );
    }
    unknown
}

struct Swap {
    loader_fns: SwapFns,
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::SurfaceFormatKHR,
    extent: vk::Extent2D,
}

/// The swap-chain functions, from the interposer's `vkGetDeviceProcAddr`
/// (Streamline's proxies) when Streamline is on, else the driver's.
struct SwapFns {
    create_win32_surface: vk::PFN_vkCreateWin32SurfaceKHR,
    destroy_surface: vk::PFN_vkDestroySurfaceKHR,
    create_swapchain: vk::PFN_vkCreateSwapchainKHR,
    destroy_swapchain: vk::PFN_vkDestroySwapchainKHR,
    get_images: vk::PFN_vkGetSwapchainImagesKHR,
    acquire: vk::PFN_vkAcquireNextImageKHR,
    present: vk::PFN_vkQueuePresentKHR,
    device_wait_idle: vk::PFN_vkDeviceWaitIdle,
}

type Gipa = unsafe extern "system" fn(vk::Instance, *const c_char) -> vk::PFN_vkVoidFunction;
type Gdpa = unsafe extern "system" fn(vk::Device, *const c_char) -> vk::PFN_vkVoidFunction;

fn swap_fns(instance: vk::Instance, device: vk::Device, gipa: Gipa, gdpa: Gdpa) -> SwapFns {
    unsafe {
        macro_rules! d { ($n:literal) => { std::mem::transmute(gdpa(device, $n.as_ptr()).expect($n.to_str().unwrap())) } }
        macro_rules! i { ($n:literal) => { std::mem::transmute(gipa(instance, $n.as_ptr()).expect($n.to_str().unwrap())) } }
        SwapFns {
            create_win32_surface: i!(c"vkCreateWin32SurfaceKHR"),
            destroy_surface: i!(c"vkDestroySurfaceKHR"),
            create_swapchain: d!(c"vkCreateSwapchainKHR"),
            destroy_swapchain: d!(c"vkDestroySwapchainKHR"),
            get_images: d!(c"vkGetSwapchainImagesKHR"),
            acquire: d!(c"vkAcquireNextImageKHR"),
            present: d!(c"vkQueuePresentKHR"),
            device_wait_idle: d!(c"vkDeviceWaitIdle"),
        }
    }
}

pub struct Run {
    pub report: Json,
    pub output: Option<Vec<u8>>,
    pub input_hash: Option<u64>,
    pub encoded_hash: Option<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Upscaler {
    Sr,
    Rr,
    None,
}

pub struct Arm {
    pub upscaler: Upscaler,
    pub fg: bool,
    pub queue_mode: u32,
    pub reflex: bool,
    pub frames: u32,
    pub load_ms: f64,
    pub readback_frame: u32,
    pub hdr: bool,
    pub dynamic_fps: f32,
}

pub fn run(o: &Opts, arm: &Arm) -> Result<Run, String> {
    let mut rep = Json::obj()
        .set("api", Json::from("vulkan"))
        .set("upscaler", Json::from(format!("{:?}", arm.upscaler)))
        .set("fg", Json::from(arm.fg))
        .set("queue_mode", Json::from(if arm.queue_mode == sl::QUEUE_BLOCK_NONE { "eBlockNoClientQueues" } else { "eBlockPresentingClientQueue" }))
        .set("reflex", Json::from(arm.reflex))
        .set("frames", Json::from(arm.frames));
    let use_sl = arm.fg || arm.reflex;
    let window = crate::win::Window::new(o.output[0] as i32, o.output[1] as i32, o.onscreen)?;
    rep.put("window", Json::from(format!("{:?} monitor {:?}", window.rect, window.monitor_rect())));

    // --- Streamline: slInit before any Vulkan call.
    let slx = if use_sl {
        let s = sl::load(&o.sl_dir)?;
        let dirs: Vec<&std::path::Path> = vec![o.sl_dir.as_path(), o.dlss_dir.as_path()];
        sl::init(&s, &dirs, sl::RENDER_API_VULKAN, o.sl_log.as_deref())?;
        Some(s)
    } else {
        None
    };
    let mut reqs = Json::obj();
    let mut sl_inst_exts: Vec<String> = Vec::new();
    let mut sl_dev_exts: Vec<String> = Vec::new();
    let mut f12: Vec<String> = Vec::new();
    let mut f13: Vec<String> = Vec::new();
    let (mut sl_gfx_q, mut sl_cmp_q, mut sl_of_q) = (0u32, 0u32, 0u32);
    if let Some(s) = &slx {
        for (feat, name) in [(abi::FEATURE_DLSS_G, "dlss_g"), (abi::FEATURE_REFLEX, "reflex"), (abi::FEATURE_PCL, "pcl")] {
            match sl::requirements(s, feat) {
                Ok(r) => {
                    for e in &r.instance_exts {
                        if !sl_inst_exts.contains(e) {
                            sl_inst_exts.push(e.clone());
                        }
                    }
                    for e in &r.device_exts {
                        if !sl_dev_exts.contains(e) {
                            sl_dev_exts.push(e.clone());
                        }
                    }
                    f12.extend(r.features12.iter().cloned());
                    f13.extend(r.features13.iter().cloned());
                    sl_gfx_q = sl_gfx_q.max(r.graphics_queues);
                    sl_cmp_q = sl_cmp_q.max(r.compute_queues);
                    sl_of_q = sl_of_q.max(r.optical_flow_queues);
                    reqs.put(name, r.json());
                }
                Err(e) => reqs.put(name, Json::from(e)),
            }
        }
    }
    rep.put("sl_requirements", reqs);

    // --- NGX core: its Vulkan exports and required extensions.
    let core = if arm.upscaler != Upscaler::None { Some(crate::ngx::load_core()?) } else { None };
    let mut ngx_rep = Json::obj().set("core", Json::from(core.as_ref().map(|c| c.path.clone()).unwrap_or_default()));
    let vk_names = [
        c"NVSDK_NGX_VULKAN_RequiredExtensions",
        c"NVSDK_NGX_VULKAN_Init_ProjectID",
        c"NVSDK_NGX_VULKAN_GetCapabilityParameters",
        c"NVSDK_NGX_VULKAN_AllocateParameters",
        c"NVSDK_NGX_VULKAN_DestroyParameters",
        c"NVSDK_NGX_VULKAN_CreateFeature",
        c"NVSDK_NGX_VULKAN_CreateFeature1",
        c"NVSDK_NGX_VULKAN_EvaluateFeature",
        c"NVSDK_NGX_VULKAN_ReleaseFeature",
        c"NVSDK_NGX_VULKAN_Shutdown1",
        c"NVSDK_NGX_VULKAN_GetFeatureRequirements",
    ];
    let mut present = Vec::new();
    if let Some(core) = &core {
        for n in vk_names {
            present.push(format!("{}={}", n.to_str().unwrap(), crate::ngx::export(core.module, n).is_some()));
        }
    }
    ngx_rep.put("vk_exports", Json::strs(&present));
    let mut ngx_inst_exts: Vec<String> = Vec::new();
    let mut ngx_dev_exts: Vec<String> = Vec::new();
    if let Some(f) = core.as_ref().and_then(|c| crate::ngx::export(c.module, c"NVSDK_NGX_VULKAN_RequiredExtensions")) {
        let f: crate::ngx::VkRequiredExtensions = unsafe { std::mem::transmute(f) };
        let (mut ni, mut nd) = (0u32, 0u32);
        let (mut pi, mut pd) = (std::ptr::null(), std::ptr::null());
        let r = unsafe { f(&mut ni, &mut pi, &mut nd, &mut pd) };
        let rd = |n: u32, p: *const *const i8| -> Vec<String> {
            if p.is_null() { return vec![] }
            (0..n as usize).map(|i| unsafe { CStr::from_ptr(*p.add(i)) }.to_string_lossy().into_owned()).collect()
        };
        ngx_inst_exts = rd(ni, pi);
        ngx_dev_exts = rd(nd, pd);
        ngx_rep.put("required_extensions_result", Json::from(crate::ngx::result_text(r)));
        ngx_rep.put("instance_extensions", Json::strs(&ngx_inst_exts));
        ngx_rep.put("device_extensions", Json::strs(&ngx_dev_exts));
    }

    // --- Instance (driver's loader; manual hooking: SL is told via slSetVulkanInfo).
    let vulkan1 = unsafe { ash::Entry::load() }.map_err(|e| format!("vulkan-1.dll: {e}"))?;
    let entry = vulkan1;
    let avail_inst: Vec<String> = unsafe { entry.enumerate_instance_extension_properties(None) }
        .unwrap_or_default()
        .iter()
        .map(|e| e.extension_name_as_c_str().unwrap().to_string_lossy().into_owned())
        .collect();
    let mut inst_exts: Vec<String> = vec!["VK_KHR_surface".into(), "VK_KHR_win32_surface".into(), "VK_KHR_get_surface_capabilities2".into()];
    if avail_inst.iter().any(|e| e == "VK_EXT_swapchain_colorspace") {
        inst_exts.push("VK_EXT_swapchain_colorspace".into());
    }
    for e in sl_inst_exts.iter().chain(ngx_inst_exts.iter()) {
        if !inst_exts.contains(e) {
            inst_exts.push(e.clone());
        }
    }
    let missing_inst: Vec<String> = inst_exts.iter().filter(|e| !avail_inst.contains(e)).cloned().collect();
    inst_exts.retain(|e| avail_inst.contains(e));
    rep.put("instance_extensions_enabled", Json::strs(&inst_exts));
    rep.put("instance_extensions_missing", Json::strs(&missing_inst));
    let inst_c: Vec<CString> = inst_exts.iter().map(|s| CString::new(s.as_str()).unwrap()).collect();
    let inst_p: Vec<*const c_char> = inst_c.iter().map(|s| s.as_ptr()).collect();
    let app = vk::ApplicationInfo::default().application_name(c"sl-vk-probe").engine_name(c"larp").api_version(vk::make_api_version(0, 1, 3, 0));
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&inst_p), None) }
        .map_err(|e| format!("vkCreateInstance: {e}"))?;

    let pds = unsafe { instance.enumerate_physical_devices() }.map_err(|e| e.to_string())?;
    let pd = *pds
        .iter()
        .find(|&&p| unsafe { instance.get_physical_device_properties(p) }.vendor_id == 0x10de)
        .or(pds.first())
        .ok_or("no Vulkan device")?;
    let props = unsafe { instance.get_physical_device_properties(pd) };
    let dname = props.device_name_as_c_str().unwrap().to_string_lossy().into_owned();
    let dv = props.driver_version;
    rep.put("device", Json::from(format!("{dname} (driver {}.{}, api {}.{}.{})", dv >> 22, (dv >> 14) & 0xff, vk::api_version_major(props.api_version), vk::api_version_minor(props.api_version), vk::api_version_patch(props.api_version))));
    let ts_period = props.limits.timestamp_period as f64;

    let avail_dev: Vec<String> = unsafe { instance.enumerate_device_extension_properties(pd) }
        .unwrap_or_default()
        .iter()
        .map(|e| e.extension_name_as_c_str().unwrap().to_string_lossy().into_owned())
        .collect();
    let interesting = [
        "VK_NV_low_latency2", "VK_KHR_present_id", "VK_KHR_present_wait", "VK_KHR_present_id2", "VK_KHR_present_wait2",
        "VK_EXT_hdr_metadata", "VK_NV_optical_flow", "VK_EXT_full_screen_exclusive", "VK_EXT_swapchain_maintenance1",
        "VK_KHR_swapchain_maintenance1", "VK_NVX_binary_import", "VK_NVX_image_view_handle", "VK_EXT_descriptor_buffer",
        "VK_EXT_shader_object", "VK_NV_cooperative_vector", "VK_KHR_cooperative_matrix", "VK_KHR_external_memory_win32",
        "VK_KHR_external_semaphore_win32", "VK_EXT_present_mode_fifo_latest_ready", "VK_KHR_present_mode_fifo_latest_ready",
    ];
    rep.put(
        "device_extension_support",
        Json::strs(&interesting.iter().map(|e| format!("{e}={}", avail_dev.iter().any(|a| a == e))).collect::<Vec<_>>()),
    );

    // queues
    let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    let gfx = qf.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)).ok_or("no graphics queue")? as u32;
    let cmp = qf
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .map(|i| i as u32)
        .unwrap_or(gfx);
    let of = qf.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::from_raw(0x100))).map(|i| i as u32);
    rep.put(
        "queue_families",
        Json::strs(&qf.iter().enumerate().map(|(i, q)| format!("{i}: {:?} x{}", q.queue_flags, q.queue_count)).collect::<Vec<_>>()),
    );
    let mut counts = vec![0u32; qf.len()];
    counts[gfx as usize] += 1; // title queue, index 0
    let sl_gfx_index = counts[gfx as usize];
    counts[gfx as usize] += sl_gfx_q;
    let sl_cmp_index = counts[cmp as usize];
    counts[cmp as usize] += sl_cmp_q;
    let (sl_of_family, sl_of_index) = match of {
        Some(f) if sl_of_q > 0 => {
            let i = counts[f as usize];
            counts[f as usize] += sl_of_q;
            (f, i)
        }
        _ => (0, 0),
    };
    for (i, c) in counts.iter_mut().enumerate() {
        *c = (*c).min(qf[i].queue_count);
    }
    let prios = [1.0f32; 16];
    let qinfos: Vec<vk::DeviceQueueCreateInfo> = counts
        .iter()
        .enumerate()
        .filter(|(_, c)| **c > 0)
        .map(|(i, &c)| vk::DeviceQueueCreateInfo::default().queue_family_index(i as u32).queue_priorities(&prios[..c as usize]))
        .collect();
    rep.put("queues", Json::from(format!("title {gfx}/0; SL graphics {gfx}/{sl_gfx_index} x{sl_gfx_q}; SL compute {cmp}/{sl_cmp_index} x{sl_cmp_q}; SL optical flow {sl_of_family}/{sl_of_index} x{sl_of_q}")));

    // device extensions + features
    let mut dev_exts: Vec<String> = vec!["VK_KHR_swapchain".into()];
    for e in sl_dev_exts.iter().chain(ngx_dev_exts.iter()) {
        if !dev_exts.contains(e) {
            dev_exts.push(e.clone());
        }
    }
    if arm.reflex && avail_dev.iter().any(|e| e == "VK_NV_low_latency2") && !dev_exts.iter().any(|e| e == "VK_NV_low_latency2") {
        dev_exts.push("VK_NV_low_latency2".into());
    }
    let missing_dev: Vec<String> = dev_exts.iter().filter(|e| !avail_dev.contains(e)).cloned().collect();
    dev_exts.retain(|e| avail_dev.contains(e));
    rep.put("device_extensions_enabled", Json::strs(&dev_exts));
    rep.put("device_extensions_missing", Json::strs(&missing_dev));
    let dev_c: Vec<CString> = dev_exts.iter().map(|s| CString::new(s.as_str()).unwrap()).collect();
    let dev_p: Vec<*const c_char> = dev_c.iter().map(|s| s.as_ptr()).collect();
    let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut unknown = set_feature_bits12(&mut v12, &f12);
    unknown.extend(set_feature_bits13(&mut v13, &f13));
    v12.timeline_semaphore = vk::TRUE;
    v12.host_query_reset = vk::TRUE;
    v12.buffer_device_address = vk::TRUE;
    v13.synchronization2 = vk::TRUE;
    rep.put("sl_feature_names_unmapped", Json::strs(&unknown));
    let f10 = vk::PhysicalDeviceFeatures::default().shader_storage_image_write_without_format(true).shader_storage_image_read_without_format(true).shader_int64(true);
    let mut pid = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
    let mut pwait = vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
    let mut dci = vk::DeviceCreateInfo::default().queue_create_infos(&qinfos).enabled_extension_names(&dev_p).enabled_features(&f10).push_next(&mut v12).push_next(&mut v13);
    if dev_exts.iter().any(|e| e == "VK_KHR_present_id") {
        dci = dci.push_next(&mut pid);
    }
    if dev_exts.iter().any(|e| e == "VK_KHR_present_wait") {
        dci = dci.push_next(&mut pwait);
    }
    let device = unsafe { instance.create_device(pd, &dci, None) }.map_err(|e| format!("vkCreateDevice: {e}"))?;
    let queue = unsafe { device.get_device_queue(gfx, 0) };
    let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
    let c = Ctx { entry: entry.clone(), instance: instance.clone(), pd, device: device.clone(), mem_props };

    // --- slSetVulkanInfo + feature functions
    let mut slf = None;
    if let Some(s) = &slx {
        let info = sl::VulkanInfo {
            base: abi::BaseStructure::new(sl::VULKAN_INFO, 3),
            device: device.handle().as_raw(),
            instance: instance.handle().as_raw(),
            physical_device: pd.as_raw(),
            compute_queue_index: sl_cmp_index,
            compute_queue_family: cmp,
            graphics_queue_index: sl_gfx_index,
            graphics_queue_family: gfx,
            optical_flow_queue_index: sl_of_index,
            optical_flow_queue_family: sl_of_family,
            use_native_optical_flow_mode: false,
            compute_queue_create_flags: 0,
            graphics_queue_create_flags: 0,
            optical_flow_queue_create_flags: 0,
        };
        let f = s.set_vulkan_info.ok_or("sl.interposer has no slSetVulkanInfo")?;
        let code = unsafe { f(&info) };
        rep.put("slSetVulkanInfo", Json::from(abi::result_name(code)));
        if code != 0 {
            return Err(format!("slSetVulkanInfo: {}", abi::result_name(code)));
        }
        let mut sup = Json::obj();
        for (feat, name) in [(abi::FEATURE_DLSS_G, "dlss_g"), (abi::FEATURE_REFLEX, "reflex"), (abi::FEATURE_PCL, "pcl")] {
            let code = sl::supported_vk(s, feat, pd.as_raw());
            sup.put(name, Json::from(format!("{} / {}", abi::result_name(code), sl::version(s, feat))));
        }
        rep.put("sl_supported", sup);
        slf = Some(sl::features(s)?);
    }

    // --- NGX init on this device
    let gipa_native: Gipa = entry.static_fn().get_instance_proc_addr;
    let gdpa_native: Gdpa = instance.fp_v1_0().get_device_proc_addr;
    let ngx_fns = if arm.upscaler != Upscaler::None {
        Some(ngx_init(core.as_ref().unwrap(), &instance, pd, &device, gipa_native, gdpa_native, &o.dlss_dir, &mut ngx_rep)?)
    } else {
        None
    };
    rep.put("ngx", ngx_rep);

    // --- swap chain (through SL proxies when SL is on)
    let (gipa, gdpa): (Gipa, Gdpa) = match &slx {
        Some(s) => unsafe {
            (
                std::mem::transmute::<usize, Gipa>(s.vk_get_instance_proc_addr.ok_or("interposer has no vkGetInstanceProcAddr")?),
                std::mem::transmute::<usize, Gdpa>(s.vk_get_device_proc_addr.ok_or("interposer has no vkGetDeviceProcAddr")?),
            )
        },
        None => (gipa_native, gdpa_native),
    };
    let fns = swap_fns(instance.handle(), device.handle(), gipa, gdpa);
    let surface_i = ash::khr::surface::Instance::new(&entry, &instance);
    let mut surface = vk::SurfaceKHR::null();
    let sci = vk::Win32SurfaceCreateInfoKHR::default().hinstance(window.hinstance).hwnd(window.hwnd.0 as isize);
    let r = unsafe { (fns.create_win32_surface)(instance.handle(), &sci, std::ptr::null(), &mut surface) };
    if r != vk::Result::SUCCESS {
        return Err(format!("vkCreateWin32SurfaceKHR: {r}"));
    }
    let formats = unsafe { surface_i.get_physical_device_surface_formats(pd, surface) }.unwrap_or_default();
    rep.put("surface_formats", Json::strs(&formats.iter().map(|f| format!("{:?}/{:?}", f.format, f.color_space)).collect::<Vec<_>>()));
    let modes = unsafe { surface_i.get_physical_device_surface_present_modes(pd, surface) }.unwrap_or_default();
    rep.put("present_modes", Json::strs(&modes.iter().map(|m| format!("{m:?}")).collect::<Vec<_>>()));
    let caps = unsafe { surface_i.get_physical_device_surface_capabilities(pd, surface) }.map_err(|e| e.to_string())?;
    rep.put("surface_caps", Json::from(format!("images {}..{} extent {:?} usage {:?}", caps.min_image_count, caps.max_image_count, caps.current_extent, caps.supported_usage_flags)));
    let hdr10 = formats.iter().find(|f| f.format == vk::Format::A2B10G10R10_UNORM_PACK32 && f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT).copied();
    let scrgb = formats.iter().find(|f| f.format == vk::Format::R16G16B16A16_SFLOAT && f.color_space == vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT).copied();
    rep.put("hdr10_offered", Json::from(hdr10.is_some()));
    rep.put("scrgb_offered", Json::from(scrgb.is_some()));
    let sdr10 = formats.iter().find(|f| f.format == vk::Format::A2B10G10R10_UNORM_PACK32).copied();
    let format = if arm.hdr { hdr10.or(sdr10) } else { sdr10 }.unwrap_or(formats[0]);
    rep.put("swapchain_format", Json::from(format!("{:?}/{:?}", format.format, format.color_space)));
    let present_mode = if modes.contains(&vk::PresentModeKHR::IMMEDIATE) { vk::PresentModeKHR::IMMEDIATE } else { vk::PresentModeKHR::FIFO };
    rep.put("present_mode", Json::from(format!("{present_mode:?}")));
    let extent = if caps.current_extent.width != u32::MAX { caps.current_extent } else { vk::Extent2D { width: o.output[0], height: o.output[1] } };
    let swci = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(4u32.max(caps.min_image_count).min(if caps.max_image_count == 0 { 8 } else { caps.max_image_count }))
        .image_format(format.format)
        .image_color_space(format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .present_mode(present_mode)
        .clipped(true);
    let mut swapchain = vk::SwapchainKHR::null();
    let r = unsafe { (fns.create_swapchain)(device.handle(), &swci, std::ptr::null(), &mut swapchain) };
    if r != vk::Result::SUCCESS {
        return Err(format!("vkCreateSwapchainKHR: {r}"));
    }
    let mut n = 0u32;
    unsafe { (fns.get_images)(device.handle(), swapchain, &mut n, std::ptr::null_mut()) };
    let mut sc_images = vec![vk::Image::null(); n as usize];
    unsafe { (fns.get_images)(device.handle(), swapchain, &mut n, sc_images.as_mut_ptr()) };
    rep.put("swapchain_images", Json::from(n));
    let swap = Swap { loader_fns: fns, surface, swapchain, images: sc_images, format, extent };

    // --- resources
    let [rw, rh] = o.render;
    let th = o.tex_h;
    let [ow, oh] = o.output;
    let st = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    let color = image(&c, rw, th, vk::Format::R16G16B16A16_SFLOAT, st);
    let depth = image(&c, rw, th, vk::Format::R32_SFLOAT, st);
    let mv = image(&c, rw, th, vk::Format::R16G16_SFLOAT, st);
    let albedo = image(&c, rw, th, vk::Format::R8G8B8A8_UNORM, st);
    let specular = image(&c, rw, th, vk::Format::R8G8B8A8_UNORM, st);
    let normals = image(&c, rw, th, vk::Format::R16G16B16A16_SFLOAT, st);
    let hitd = image(&c, rw, th, vk::Format::R16_SFLOAT, st);
    let out = image(&c, ow, oh, vk::Format::R16G16B16A16_SFLOAT, st);
    let final_ = image(&c, ow, oh, vk::Format::A2B10G10R10_UNORM_PACK32, st);
    let depth_ring: Vec<Img> = (0..DEPTH_RING).map(|_| image(&c, rw, th, vk::Format::R32_SFLOAT, st)).collect();
    let mv_ring: Vec<Img> = (0..DEPTH_RING).map(|_| image(&c, rw, th, vk::Format::R16G16_SFLOAT, st)).collect();
    let hud_ring: Vec<Img> = (0..HUD_RING).map(|_| image(&c, ow, oh, vk::Format::A2B10G10R10_UNORM_PACK32, st)).collect();
    let ui_ring: Vec<Img> = (0..HUD_RING).map(|_| image(&c, ow, oh, vk::Format::R8G8B8A8_UNORM, st)).collect();
    let load_threads = 128 * 1024u32;
    let load_buf = buffer(&c, load_threads as u64 * 4, vk::BufferUsageFlags::STORAGE_BUFFER, false);
    let readback = buffer(&c, ow as u64 * oh as u64 * 8, vk::BufferUsageFlags::TRANSFER_DST, true);
    let in_readback = buffer(&c, rw as u64 * th as u64 * (8 + 4 + 4), vk::BufferUsageFlags::TRANSFER_DST, true);
    let enc_readback = buffer(&c, ow as u64 * oh as u64 * 4, vk::BufferUsageFlags::TRANSFER_DST, true);

    let s = vk::DescriptorType::STORAGE_IMAGE;
    let gen_p = pipe(&c, GEN_SPV, &[s; 7], size_of::<scene::GenParams>() as u32);
    let enc_p = pipe(&c, ENCODE_SPV, &[s; 4], size_of::<scene::EncodeParams>() as u32);
    let load_p = pipe(&c, LOAD_SPV, &[vk::DescriptorType::STORAGE_BUFFER], 16);
    let pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default().max_sets(16).pool_sizes(&[
                vk::DescriptorPoolSize { ty: s, descriptor_count: 64 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 4 },
            ]),
            None,
        )
    }
    .unwrap();
    let gen_set = storage_set(&c, pool, &gen_p, &[color.view, depth.view, mv.view, albedo.view, specular.view, normals.view, hitd.view]);
    let enc_sets: Vec<vk::DescriptorSet> = (0..HUD_RING).map(|i| storage_set(&c, pool, &enc_p, &[out.view, ui_ring[i].view, hud_ring[i].view, final_.view])).collect();
    let load_set = unsafe {
        let sls = [load_p.set_layout];
        let set = device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sls)).unwrap()[0];
        let bi = [vk::DescriptorBufferInfo { buffer: load_buf.buffer, offset: 0, range: vk::WHOLE_SIZE }];
        device.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi)], &[]);
        set
    };

    let cmd_pool = unsafe { device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gfx).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }.unwrap();
    let cbs = unsafe { device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cmd_pool).command_buffer_count(IN_FLIGHT as u32 + 1)) }.unwrap();
    let qpool = unsafe { device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(TS_PER_FRAME * IN_FLIGHT as u32), None) }.unwrap();
    let mut tl_type = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
    let timeline = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl_type), None) }.unwrap();
    let acq: Vec<vk::Semaphore> = (0..IN_FLIGHT).map(|_| unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.unwrap()).collect();
    let rel: Vec<vk::Semaphore> = (0..swap.images.len()).map(|_| unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.unwrap()).collect();

    // initial layouts
    let one = |f: &mut dyn FnMut(vk::CommandBuffer)| submit_once(&device, queue, cbs[IN_FLIGHT], f);
    one(&mut |cb| {
        for i in [&color, &depth, &mv, &albedo, &specular, &normals, &hitd, &out, &final_].into_iter().chain(depth_ring.iter()).chain(mv_ring.iter()).chain(hud_ring.iter()).chain(ui_ring.iter()) {
            barrier(&device, cb, i.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        }
        unsafe { device.cmd_reset_query_pool(cb, qpool, 0, TS_PER_FRAME * IN_FLIGHT as u32) };
    });

    // --- load calibration: iterations for load_ms
    let mut iters = 0u32;
    if arm.load_ms > 0.0 {
        let mut probe_iters = 4096u32;
        for _ in 0..3 {
            let ms = time_load(&c, queue, cbs[IN_FLIGHT], qpool, &load_p, load_set, probe_iters, load_threads, ts_period);
            let it = (probe_iters as f64 * arm.load_ms / ms.max(0.01)) as u32;
            probe_iters = it.clamp(16, 1 << 24);
        }
        iters = probe_iters;
        let ms = time_load(&c, queue, cbs[IN_FLIGHT], qpool, &load_p, load_set, iters, load_threads, ts_period);
        rep.put("load_calibration", Json::from(format!("{iters} iterations = {ms:.2} ms (target {:.1})", arm.load_ms)));
        unsafe { device.reset_query_pool(qpool, 0, TS_PER_FRAME * IN_FLIGHT as u32) };
    }

    // --- NGX feature
    let mut feature: *mut c_void = std::ptr::null_mut();
    if let Some(n) = &ngx_fns {
        let mut params = std::ptr::null_mut();
        unsafe { (n.allocate)(&mut params) };
        let map = crate::ngx::Map { params, layout: n.layout };
        let flags = crate::ngx::DLSS_IS_HDR | crate::ngx::DLSS_MV_LOW_RES | crate::ngx::DLSS_DEPTH_INVERTED | crate::ngx::DLSS_AUTO_EXPOSURE;
        let rr = arm.upscaler == Upscaler::Rr;
        crate::ngx::set_create(&map, [rw, rh], [ow, oh], flags, rr.then_some(true), if rr { crate::ngx::PRESET_E } else { crate::ngx::PRESET_M });
        let t0 = std::time::Instant::now();
        let mut r = 0u32;
        one(&mut |cb| unsafe {
            let feat = if rr { crate::ngx::FEATURE_SUPER_SAMPLING_DENOISING } else { crate::ngx::FEATURE_SUPER_SAMPLING };
            r = (n.create)(cb.as_raw() as *mut c_void, feat, params, &mut feature);
        });
        rep.put("ngx_create", Json::from(format!("{} in {:.1} ms", crate::ngx::result_text(r), t0.elapsed().as_secs_f64() * 1000.0)));
        unsafe { (n.destroy)(params) };
        if !crate::ngx::succeeded(r) || feature.is_null() {
            return Err(format!("NGX CreateFeature: {}", crate::ngx::result_text(r)));
        }
    }

    // --- Streamline options
    let viewport = abi::ViewportHandle::new(0);
    if let (Some(f), Some(_)) = (&slf, &slx) {
        if arm.reflex {
            let code = sl::reflex_options(f, abi::REFLEX_LOW_LATENCY, o.frame_limit_us);
            rep.put("reflex_set_options", Json::from(abi::result_name(code)));
        }
        if arm.fg {
            let mut opt = abi::DlssgOptions::new(if arm.dynamic_fps > 0.0 { abi::DLSSG_DYNAMIC } else { abi::DLSSG_ON });
            opt.dynamic_target_frame_rate = arm.dynamic_fps;
            opt.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
            opt.enable_user_interface_recomposition = abi::TRUE;
            opt.num_frames_to_generate = 1;
            opt.num_back_buffers = swap.images.len() as u32;
            opt.mvec_depth_width = rw;
            opt.mvec_depth_height = rh;
            opt.color_width = ow;
            opt.color_height = oh;
            opt.color_buffer_format = swap.format.format.as_raw() as u32;
            opt.mvec_buffer_format = vk::Format::R16G16_SFLOAT.as_raw() as u32;
            opt.depth_buffer_format = vk::Format::R32_SFLOAT.as_raw() as u32;
            opt.hud_less_buffer_format = vk::Format::A2B10G10R10_UNORM_PACK32.as_raw() as u32;
            opt.ui_buffer_format = vk::Format::R8G8B8A8_UNORM.as_raw() as u32;
            opt.queue_parallelism_mode = arm.queue_mode;
            let code = unsafe { (f.dlssg_set_options)(&viewport, &opt) };
            rep.put("dlssg_set_options", Json::from(abi::result_name(code)));
            let mut stt = abi::DlssgState::default();
            let mut vo = opt;
            vo.flags |= 1 << 2; // eRequestVRAMEstimate
            unsafe { (f.dlssg_get_state)(&viewport, &mut stt, &vo) };
            rep.put("dlssg_vram_estimate_mb", Json::from(stt.estimated_vram_usage_in_bytes as f64 / 1048576.0));
            rep.put("dlssg_vsync_support_available", Json::from(stt.is_vsync_support_available != 0));
            rep.put("dlssg_max_generated", Json::from(stt.num_frames_to_generate_max));
            rep.put("dlssg_dynamic_mfg_supported", Json::from(stt.is_dynamic_mfg_supported != 0));
        }
    }

    // --- frame loop
    let mut ts_load = Vec::new();
    let mut ts_gen = Vec::new();
    let mut ts_ngx = Vec::new();
    let mut ts_enc = Vec::new();
    let mut ts_frame = Vec::new();
    let mut ts_gap = Vec::new(); // GPU idle/blocked between our frames on the title queue
    let mut cpu_frame = Vec::new();
    let mut acquire_ms = Vec::new();
    let mut present_ms = Vec::new();
    let mut dlssg_shown = Vec::new();
    let mut dlssg_status = std::collections::BTreeMap::<u32, u32>::new();
    let mut ring_fence: Vec<(u64, u64)> = vec![(0, 0); DEPTH_RING]; // (vk semaphore, value)
    let mut hud_fence: Vec<(u64, u64)> = vec![(0, 0); HUD_RING];
    let mut fence_waits = 0u64;
    let mut last_end_ts: Option<u64> = None;
    let mut output_bytes = None;
    let mut input_hash = None;
    let mut encoded_hash = None;
    let tsd = |a: u64, b: u64| (b.wrapping_sub(a)) as f64 * ts_period / 1.0e6;
    let start = std::time::Instant::now();
    let mut last = std::time::Instant::now();
    let frame_dt = 1.0e6 / o.frame_limit_us.max(1) as f64;
    for i in 0..arm.frames {
        window.pump();
        let slot = i as usize % IN_FLIGHT;
        let fr = scene::frame(i, frame_dt.max(1.0), rw, rh);
        let token = slx.as_ref().map(|s| sl::frame_token(s, i)).unwrap_or(std::ptr::null_mut());
        if let (Some(f), true) = (&slf, arm.reflex) {
            unsafe { (f.reflex_sleep)(token) };
            unsafe { (f.pcl_set_marker)(abi::SIMULATION_START, token) };
            unsafe { (f.pcl_set_marker)(abi::SIMULATION_END, token) };
            unsafe { (f.pcl_set_marker)(abi::RENDER_SUBMIT_START, token) };
        } else if !arm.reflex {
            let target = std::time::Duration::from_micros(o.frame_limit_us as u64);
            let el = last.elapsed();
            if el < target {
                std::thread::sleep(target - el);
            }
        }
        cpu_frame.push(last.elapsed().as_secs_f64() * 1000.0);
        last = std::time::Instant::now();
        // reuse of this in-flight slot: wait the frame IN_FLIGHT ago
        if i as usize >= IN_FLIGHT {
            let v = [i as u64 - IN_FLIGHT as u64 + 1];
            let sems = [timeline];
            unsafe { device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&v), u64::MAX) }.unwrap();
            let mut ts = [0u64; TS_PER_FRAME as usize];
            unsafe { device.get_query_pool_results(qpool, slot as u32 * TS_PER_FRAME, &mut ts, vk::QueryResultFlags::TYPE_64) }.ok();
            if i as usize > IN_FLIGHT + 8 {
                ts_load.push(tsd(ts[0], ts[1]));
                ts_gen.push(tsd(ts[1], ts[2]));
                ts_ngx.push(tsd(ts[2], ts[3]));
                ts_enc.push(tsd(ts[3], ts[4]));
                ts_frame.push(tsd(ts[0], ts[5]));
                if let Some(e) = last_end_ts {
                    ts_gap.push(tsd(e, ts[0]));
                }
            }
            last_end_ts = Some(ts[5]);
        }
        let t_acq = std::time::Instant::now();
        let mut index = 0u32;
        let r = unsafe { (swap.loader_fns.acquire)(device.handle(), swap.swapchain, u64::MAX, acq[slot], vk::Fence::null(), &mut index) };
        acquire_ms.push(t_acq.elapsed().as_secs_f64() * 1000.0);
        if r != vk::Result::SUCCESS && r != vk::Result::SUBOPTIMAL_KHR {
            return Err(format!("acquire frame {i}: {r}"));
        }
        let ring = i as usize % DEPTH_RING;
        let hud = i as usize % HUD_RING;
        let cb = cbs[slot];
        let qbase = slot as u32 * TS_PER_FRAME;
        unsafe {
            device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).unwrap();
            device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            device.cmd_reset_query_pool(cb, qpool, qbase, TS_PER_FRAME);
            device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qpool, qbase);
            if iters > 0 {
                device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, load_p.pipeline);
                device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, load_p.layout, 0, &[load_set], &[]);
                let pc = [iters, load_threads, 0, 0];
                device.cmd_push_constants(cb, load_p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&pc));
                device.cmd_dispatch(cb, load_threads / 64, 1, 1);
            }
            device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, qbase + 1);
            full_barrier(&device, cb);
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, gen_p.pipeline);
            device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, gen_p.layout, 0, &[gen_set], &[]);
            let gp = scene::gen_params(&fr, i, [rw, rh], th);
            device.cmd_push_constants(cb, gen_p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&gp));
            device.cmd_dispatch(cb, rw.div_ceil(8), th.div_ceil(8), 1);
            full_barrier(&device, cb);
            device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, qbase + 2);
            if let Some(n) = &ngx_fns {
                for im in [&color, &depth, &mv, &albedo, &specular, &normals, &hitd] {
                    barrier(&device, cb, im.image, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                }
                let r_color = ngx_res(&color, false);
                let r_out = ngx_res(&out, true);
                let r_depth = ngx_res(&depth, false);
                let r_mv = ngx_res(&mv, false);
                let r_alb = ngx_res(&albedo, false);
                let r_spec = ngx_res(&specular, false);
                let r_nrm = ngx_res(&normals, false);
                let r_hit = ngx_res(&hitd, false);
                let mut params = std::ptr::null_mut();
                (n.allocate)(&mut params);
                let map = crate::ngx::Map { params, layout: n.layout };
                let p = |r: &NgxResourceVk| r as *const NgxResourceVk as *const c_void;
                map.set_pointer(c"Color", p(&r_color));
                map.set_pointer(c"Output", p(&r_out));
                map.set_pointer(c"Depth", p(&r_depth));
                map.set_pointer(c"MotionVectors", p(&r_mv));
                map.set_pointer(c"ExposureTexture", std::ptr::null());
                crate::ngx::set_eval_scalars(&map, [fr.jitter[0] as f32, fr.jitter[1] as f32], [1.0, 1.0], [rw, rh], frame_dt.recip() as f32 * 1000.0, i == 0);
                let wtv = scene::f32m(&scene::transpose(&fr.view));
                let vtc = scene::f32m(&scene::transpose(&fr.proj));
                if arm.upscaler == Upscaler::Rr {
                    map.set_pointer(c"DLSS.Input.DiffuseAlbedo", p(&r_alb));
                    map.set_pointer(c"DLSS.Input.SpecularAlbedo", p(&r_spec));
                    map.set_pointer(c"GBuffer.Normals", p(&r_nrm));
                    map.set_pointer(c"GBuffer.Roughness", std::ptr::null());
                    map.set_pointer(c"DLSSD.SpecularHitDistance", p(&r_hit));
                    map.set_pointer(c"GBuffer.SpecularMvec", std::ptr::null());
                    map.set_pointer(c"WorldToViewMatrix", wtv.as_ptr().cast());
                    map.set_pointer(c"ViewToClipMatrix", vtc.as_ptr().cast());
                }
                let r = (n.evaluate)(cb.as_raw() as *mut c_void, feature, params, std::ptr::null());
                (n.destroy)(params);
                if !crate::ngx::succeeded(r) {
                    return Err(format!("NGX evaluate frame {i}: {}", crate::ngx::result_text(r)));
                }
                for im in [&color, &depth, &mv, &albedo, &specular, &normals, &hitd] {
                    barrier(&device, cb, im.image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL);
                }
            }
            full_barrier(&device, cb);
            device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, qbase + 3);
            // ring copies of depth/MV (larp copies them where the upscaler dispatch stands)
            for (src, dst) in [(&depth, &depth_ring[ring]), (&mv, &mv_ring[ring])] {
                let reg = vk::ImageCopy {
                    src_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                    src_offset: vk::Offset3D::default(),
                    dst_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                    dst_offset: vk::Offset3D::default(),
                    extent: vk::Extent3D { width: rw, height: th, depth: 1 },
                };
                device.cmd_copy_image(cb, src.image, vk::ImageLayout::GENERAL, dst.image, vk::ImageLayout::GENERAL, &[reg]);
            }
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, enc_p.pipeline);
            device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, enc_p.layout, 0, &[enc_sets[hud]], &[]);
            let ep = scene::EncodeParams { size: [ow, oh, i, 0], nits: [100.0, 1000.0, 200.0, 0.0] };
            device.cmd_push_constants(cb, enc_p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&ep));
            device.cmd_dispatch(cb, ow.div_ceil(8), oh.div_ceil(8), 1);
            full_barrier(&device, cb);
            device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, qbase + 4);
            let sc = swap.images[index as usize];
            barrier(&device, cb, sc, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let reg = vk::ImageCopy {
                src_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                src_offset: vk::Offset3D::default(),
                dst_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                dst_offset: vk::Offset3D::default(),
                extent: vk::Extent3D { width: ow.min(swap.extent.width), height: oh.min(swap.extent.height), depth: 1 },
            };
            if swap.format.format == vk::Format::A2B10G10R10_UNORM_PACK32 {
                device.cmd_copy_image(cb, final_.image, vk::ImageLayout::GENERAL, sc, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[reg]);
            }
            if i == arm.readback_frame {
                // swap-chain bytes as presented (HDR10 PQ) and the upscaled output
                barrier(&device, cb, sc, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                let bc = vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: ow, height: oh, depth: 1 },
                };
                device.cmd_copy_image_to_buffer(cb, sc, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, enc_readback.buffer, &[bc]);
                device.cmd_copy_image_to_buffer(cb, out.image, vk::ImageLayout::GENERAL, readback.buffer, &[bc]);
                let mut off = 0u64;
                for (im, bpp) in [(&color, 8u64), (&depth, 4), (&mv, 4)] {
                    let bc = vk::BufferImageCopy {
                        buffer_offset: off,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                        image_offset: vk::Offset3D::default(),
                        image_extent: vk::Extent3D { width: rw, height: th, depth: 1 },
                    };
                    device.cmd_copy_image_to_buffer(cb, im.image, vk::ImageLayout::GENERAL, in_readback.buffer, &[bc]);
                    off += rw as u64 * th as u64 * bpp;
                }
                barrier(&device, cb, sc, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            }
            barrier(&device, cb, sc, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR);
            device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, qbase + 5);
            device.end_command_buffer(cb).unwrap();
        }

        // tags (frame based), constants
        if let (Some(s), true) = (&slx, arm.fg) {
            let mut r_depth = sl_res(&depth_ring[ring], vk::ImageLayout::GENERAL);
            let mut r_mv = sl_res(&mv_ring[ring], vk::ImageLayout::GENERAL);
            let mut r_hud = sl_res(&hud_ring[hud], vk::ImageLayout::GENERAL);
            let mut r_ui = sl_res(&ui_ring[hud], vk::ImageLayout::GENERAL);
            let tags = [
                abi::ResourceTag::new(&mut r_depth, abi::BUFFER_DEPTH, abi::VALID_UNTIL_PRESENT, abi::Extent::sized([rw, rh])),
                abi::ResourceTag::new(&mut r_mv, abi::BUFFER_MOTION_VECTORS, abi::VALID_UNTIL_PRESENT, abi::Extent::sized([rw, rh])),
                abi::ResourceTag::new(&mut r_hud, abi::BUFFER_HUDLESS_COLOR, abi::VALID_UNTIL_PRESENT, abi::Extent::sized([ow, oh])),
                abi::ResourceTag::new(&mut r_ui, abi::BUFFER_UI_COLOR_AND_ALPHA, abi::VALID_UNTIL_PRESENT, abi::Extent::sized([ow, oh])),
                abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_BACKBUFFER, abi::ONLY_VALID_NOW, abi::Extent::sized([ow, oh])),
            ];
            let code = unsafe { (s.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, cb.as_raw() as *mut c_void) };
            if code != 0 && i < 3 {
                say!("slSetTagForFrame frame {i}: {}", abi::result_name(code));
            }
            let k = scene::sl_constants(&fr, [rw, rh], i == 0);
            let code = unsafe { (s.set_constants)(&k, token, &viewport) };
            if code != 0 && i < 3 {
                say!("slSetConstants frame {i}: {}", abi::result_name(code));
            }
        }

        // submit: wait acquire; wait DLSS-G's input fence for the ring slots we rewrite
        let mut wait_sems = vec![acq[slot]];
        let mut wait_vals = vec![0u64];
        let mut wait_stages = vec![vk::PipelineStageFlags::ALL_COMMANDS];
        for (sem, val) in [ring_fence[ring], hud_fence[hud]] {
            if sem != 0 && val != 0 {
                wait_sems.push(vk::Semaphore::from_raw(sem));
                wait_vals.push(val);
                wait_stages.push(vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER);
                fence_waits += 1;
            }
        }
        let sig = [rel[index as usize], timeline];
        let sig_vals = [0u64, i as u64 + 1];
        let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_vals).signal_semaphore_values(&sig_vals);
        let cbv = [cb];
        let submit = vk::SubmitInfo::default().wait_semaphores(&wait_sems).wait_dst_stage_mask(&wait_stages).command_buffers(&cbv).signal_semaphores(&sig).push_next(&mut tsi);
        unsafe { device.queue_submit(queue, &[submit], vk::Fence::null()) }.map_err(|e| format!("submit frame {i}: {e}"))?;
        if let (Some(f), true) = (&slf, arm.reflex) {
            unsafe { (f.pcl_set_marker)(abi::RENDER_SUBMIT_END, token) };
            unsafe { (f.pcl_set_marker)(abi::PRESENT_START, token) };
        }
        let t_pr = std::time::Instant::now();
        let waits = [rel[index as usize]];
        let scs = [swap.swapchain];
        let idx = [index];
        let pi = vk::PresentInfoKHR::default().wait_semaphores(&waits).swapchains(&scs).image_indices(&idx);
        let r = unsafe { (swap.loader_fns.present)(queue, &pi) };
        present_ms.push(t_pr.elapsed().as_secs_f64() * 1000.0);
        if let (Some(f), true) = (&slf, arm.reflex) {
            unsafe { (f.pcl_set_marker)(abi::PRESENT_END, token) };
        }
        if r != vk::Result::SUCCESS && r != vk::Result::SUBOPTIMAL_KHR {
            return Err(format!("present frame {i}: {r}"));
        }
        if let (Some(f), true) = (&slf, arm.fg) {
            let mut stt = abi::DlssgState::default();
            unsafe { (f.dlssg_get_state)(&viewport, &mut stt, std::ptr::null()) };
            *dlssg_status.entry(stt.status).or_default() += 1;
            dlssg_shown.push(stt.num_frames_actually_presented as f64);
            let fence = (stt.inputs_processing_completion_fence as u64, stt.last_present_inputs_processing_completion_fence_value);
            ring_fence[ring] = fence;
            hud_fence[hud] = fence;
        }
        if i == arm.readback_frame {
            let v = [i as u64 + 1];
            let sems = [timeline];
            unsafe { device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&v), u64::MAX) }.unwrap();
            let outb = unsafe { std::slice::from_raw_parts(readback.ptr, readback.size as usize) }.to_vec();
            let inb = unsafe { std::slice::from_raw_parts(in_readback.ptr, in_readback.size as usize) };
            input_hash = Some(stats::fnv(inb));
            let enb = unsafe { std::slice::from_raw_parts(enc_readback.ptr, enc_readback.size as usize) };
            encoded_hash = Some(stats::fnv(enb));
            if let Some(dir) = &o.dump_dir {
                let _ = std::fs::write(dir.join(format!("vk_{:?}_out.rgba16f", arm.upscaler)), &outb);
                let _ = std::fs::write(dir.join(format!("vk_{:?}_swap.a2b10g10r10", arm.upscaler)), enb);
            }
            output_bytes = Some(outb);
        }
    }
    let wall = start.elapsed().as_secs_f64();
    unsafe { device.device_wait_idle() }.ok();

    let gpu = Json::obj()
        .set("load_ms", stats::summary(&mut ts_load))
        .set("gen_ms", stats::summary(&mut ts_gen))
        .set("ngx_eval_ms", stats::summary(&mut ts_ngx))
        .set("encode_ms", stats::summary(&mut ts_enc))
        .set("title_frame_ms", stats::summary(&mut ts_frame))
        .set("title_queue_gap_ms", stats::summary(&mut ts_gap));
    rep.put("gpu", gpu);
    rep.put(
        "cpu",
        Json::obj()
            .set("frame_ms", stats::summary(&mut cpu_frame))
            .set("acquire_ms", stats::summary(&mut acquire_ms))
            .set("present_call_ms", stats::summary(&mut present_ms))
            .set("wall_s", Json::from(wall))
            .set("title_fps", Json::from(arm.frames as f64 / wall)),
    );
    if arm.fg {
        rep.put(
            "dlssg",
            Json::obj()
                .set("frames_presented_per_title_frame", stats::summary(&mut dlssg_shown))
                .set("status_counts", Json::strs(&dlssg_status.iter().map(|(k, v)| format!("0x{k:x}: {v}")).collect::<Vec<_>>()))
                .set("input_fence_waits", Json::from(fence_waits)),
        );
    }
    if let (Some(f), true) = (&slf, arm.reflex) {
        rep.put("reflex_state", sl::reflex_summary(f));
    }
    if let (Some(n), false) = (&ngx_fns, feature.is_null()) {
        unsafe { (n.release)(feature) };
    }
    unsafe {
        (swap.loader_fns.destroy_swapchain)(device.handle(), swap.swapchain, std::ptr::null());
        (swap.loader_fns.destroy_surface)(instance.handle(), swap.surface, std::ptr::null());
    }
    if let Some(s) = &slx {
        unsafe { (s.shutdown)() };
    }
    let _ = (&c.entry, c.pd, swap.loader_fns.device_wait_idle);
    Ok(Run { report: rep, output: output_bytes, input_hash, encoded_hash })
}

fn submit_once(device: &ash::Device, queue: vk::Queue, cb: vk::CommandBuffer, f: &mut dyn FnMut(vk::CommandBuffer)) {
    unsafe {
        device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).unwrap();
        device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        f(cb);
        device.end_command_buffer(cb).unwrap();
        let cbv = [cb];
        device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbv)], vk::Fence::null()).unwrap();
        device.queue_wait_idle(queue).unwrap();
    }
}

fn bytes_of<T>(t: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(t as *const T as *const u8, size_of::<T>()) }
}

#[allow(clippy::too_many_arguments)]
fn time_load(c: &Ctx, q: vk::Queue, cb: vk::CommandBuffer, qp: vk::QueryPool, p: &Pipe, set: vk::DescriptorSet, iters: u32, threads: u32, period: f64) -> f64 {
    unsafe {
        let d = &c.device;
        d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        d.cmd_reset_query_pool(cb, qp, 0, 2);
        d.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p.pipeline);
        d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, p.layout, 0, &[set], &[]);
        let pc = [iters, threads, 0, 0];
        d.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes_of(&pc));
        d.cmd_dispatch(cb, threads / 64, 1, 1);
        d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
        d.end_command_buffer(cb).unwrap();
        let cbv = [cb];
        d.queue_submit(q, &[vk::SubmitInfo::default().command_buffers(&cbv)], vk::Fence::null()).unwrap();
        d.queue_wait_idle(q).unwrap();
        let mut ts = [0u64; 2];
        d.get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap();
        (ts[1].wrapping_sub(ts[0])) as f64 * period / 1.0e6
    }
}

struct NgxVk {
    allocate: crate::ngx::GetParams,
    destroy: crate::ngx::DestroyParams,
    create: crate::ngx::CreateFeature,
    evaluate: crate::ngx::EvaluateFeature,
    release: crate::ngx::ReleaseFeature,
    layout: crate::ngx::Layout,
}

#[allow(clippy::too_many_arguments)]
fn ngx_init(core: &crate::ngx::Core, instance: &ash::Instance, pd: vk::PhysicalDevice, device: &ash::Device, gipa: Gipa, gdpa: Gdpa, dlss_dir: &std::path::Path, rep: &mut Json) -> Result<NgxVk, String> {
    use crate::ngx::*;
    let e = |n: &CStr| export(core.module, n).ok_or(format!("NGX core has no {}", n.to_string_lossy()));
    let init: VkInitProjectId = unsafe { std::mem::transmute(e(c"NVSDK_NGX_VULKAN_Init_ProjectID")?) };
    let caps: GetParams = unsafe { std::mem::transmute(e(c"NVSDK_NGX_VULKAN_GetCapabilityParameters")?) };
    let allocate: GetParams = unsafe { std::mem::transmute(e(c"NVSDK_NGX_VULKAN_AllocateParameters")?) };
    let destroy: DestroyParams = unsafe { std::mem::transmute(e(c"NVSDK_NGX_VULKAN_DestroyParameters")?) };
    let create: CreateFeature = unsafe { std::mem::transmute(e(c"NVSDK_NGX_VULKAN_CreateFeature")?) };
    let evaluate: EvaluateFeature = unsafe { std::mem::transmute(e(c"NVSDK_NGX_VULKAN_EvaluateFeature")?) };
    let release: ReleaseFeature = unsafe { std::mem::transmute(e(c"NVSDK_NGX_VULKAN_ReleaseFeature")?) };
    let dir = wide(&dlss_dir.to_string_lossy());
    let paths = [dir.as_ptr()];
    let info = CommonInfo { paths: paths.as_ptr(), path_count: 1, internal: std::ptr::null_mut(), log: None, log_level: 0, other_sinks_off: false };
    let data = wide(&std::env::temp_dir().to_string_lossy());
    let r = unsafe {
        init(
            c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10".as_ptr().cast(),
            0,
            c"1.0".as_ptr().cast(),
            data.as_ptr(),
            instance.handle().as_raw(),
            pd.as_raw(),
            device.handle().as_raw(),
            gipa as *const c_void,
            gdpa as *const c_void,
            VERSION_API,
            &info,
        )
    };
    rep.put("vk_init", Json::from(result_text(r)));
    if !succeeded(r) {
        return Err(format!("NVSDK_NGX_VULKAN_Init_ProjectID: {}", result_text(r)));
    }
    let layout = probe(allocate, destroy).ok_or("NGX parameter map layout unknown")?;
    rep.put("param_layout", Json::from(layout.name));
    let mut cp = std::ptr::null_mut();
    unsafe { caps(&mut cp) };
    if !cp.is_null() {
        let m = Map { params: cp, layout };
        rep.put("sr_available", Json::from(format!("{:?}", m.get_i32(c"SuperSampling.Available"))));
        rep.put("rr_available", Json::from(format!("{:?}", m.get_i32(c"SuperSamplingDenoising.Available"))));
        rep.put("fg_available", Json::from(format!("{:?}", m.get_i32(c"FrameGeneration.Available"))));
        unsafe { destroy(cp) };
    }
    Ok(NgxVk { allocate, destroy, create, evaluate, release, layout })
}
