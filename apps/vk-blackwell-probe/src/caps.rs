//! What the driver offers the flat-memory Vulkan path (`docs/vulkan-unified-memory-rfc.md`):
//! extensions, features and limits, each written to the report as `name: value`, plus live
//! checks (a sparse buffer's page size and binding, a placed host mapping).

use crate::raw;
use ash::vk;
use std::collections::BTreeSet;
use std::ffi::{CStr, c_void};
use std::fmt::Write as _;

/// Extensions the report names, present or not.
const WATCHED: &[&str] = &[
    "VK_EXT_descriptor_heap",
    "VK_EXT_descriptor_buffer",
    "VK_EXT_map_memory_placed",
    "VK_KHR_map_memory2",
    "VK_KHR_buffer_device_address",
    "VK_KHR_pipeline_executable_properties",
    "VK_EXT_subgroup_size_control",
    "VK_KHR_shader_float_controls",
    "VK_KHR_shader_float_controls2",
    "VK_KHR_compute_shader_derivatives",
    "VK_NV_compute_shader_derivatives",
    "VK_KHR_cooperative_matrix",
    "VK_NV_cooperative_matrix2",
    "VK_NV_cooperative_vector",
    "VK_EXT_cooperative_vector",
    "VK_KHR_shader_bfloat16",
    "VK_EXT_shader_float8",
    "VK_KHR_shader_maximal_reconvergence",
    "VK_KHR_shader_subgroup_uniform_control_flow",
    "VK_KHR_shader_quad_control",
    "VK_EXT_mutable_descriptor_type",
    "VK_EXT_shader_object",
    "VK_EXT_memory_budget",
    "VK_EXT_external_memory_host",
    "VK_KHR_maintenance5",
    "VK_KHR_maintenance6",
    "VK_KHR_maintenance7",
    "VK_KHR_maintenance8",
    "VK_KHR_maintenance9",
    "VK_KHR_ray_query",
    "VK_NV_low_latency2",
    "VK_KHR_unified_image_layouts",
    "VK_EXT_pipeline_robustness",
    "VK_EXT_robustness2",
];

/// The device the pipelines are made on, and what they may use.
pub struct Probe {
    pub instance: ash::Instance,
    pub pd: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue_family: u32,
    pub exts: BTreeSet<String>,
    /// Statistics can be captured (`VK_KHR_pipeline_executable_properties`).
    pub stats: bool,
    /// `requiredSubgroupSize` 32 may be asked for in compute.
    pub subgroup32: bool,
    pub float_controls: larp_spirv::Options,
    pub max_push_constants: u32,
    pub nvidia: bool,
    _entry: ash::Entry,
}

fn yes(b: vk::Bool32) -> &'static str {
    if b != 0 { "yes" } else { "no" }
}

fn cstr(s: Result<&CStr, std::ffi::FromBytesUntilNulError>) -> String {
    s.map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// NVIDIA packs its driver version as 10.8.8.6 bits (major, minor, sub, build).
fn driver_version(vendor: u32, v: u32) -> String {
    if vendor == 0x10DE {
        format!("{}.{:02}", v >> 22, v >> 14 & 0xFF)
    } else {
        format!(
            "{}.{}.{}",
            vk::api_version_major(v),
            vk::api_version_minor(v),
            vk::api_version_patch(v)
        )
    }
}

/// Opens the instance, picks a device (`want`, else the first discrete GPU, else the first)
/// and writes everything it offers to `r`; then makes the device with every feature it
/// has (robustness off, as the title's pointers have none on the console).
pub fn probe(want: Option<usize>, r: &mut String) -> Result<Probe, String> {
    // SAFETY: loads the system's Vulkan loader.
    let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("no Vulkan loader: {e}"))?;
    // SAFETY: plain queries and creation with valid structures throughout.
    unsafe {
        let loader = entry
            .try_enumerate_instance_version()
            .ok()
            .flatten()
            .unwrap_or(vk::API_VERSION_1_0);
        let app = vk::ApplicationInfo::default()
            .application_name(c"vk-blackwell-probe")
            .api_version(vk::API_VERSION_1_3);
        let instance = entry
            .create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
            .map_err(|e| format!("vkCreateInstance: {e}"))?;
        let pds = instance
            .enumerate_physical_devices()
            .map_err(|e| format!("vkEnumeratePhysicalDevices: {e}"))?;
        writeln!(r, "## Devices").ok();
        writeln!(
            r,
            "loader: {}.{}.{}",
            vk::api_version_major(loader),
            vk::api_version_minor(loader),
            vk::api_version_patch(loader)
        )
        .ok();
        let mut pick = None;
        for (i, &pd) in pds.iter().enumerate() {
            let p = instance.get_physical_device_properties(pd);
            writeln!(
                r,
                "device {i}: {} (vendor {:#06x}, device {:#06x}, {:?})",
                cstr(p.device_name_as_c_str()),
                p.vendor_id,
                p.device_id,
                p.device_type
            )
            .ok();
            if pick.is_none() && p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                pick = Some(i);
            }
        }
        let index = want.or(pick).unwrap_or(0);
        let pd = *pds.get(index).ok_or("no Vulkan device")?;
        writeln!(r, "picked: device {index}\n").ok();

        let exts: BTreeSet<String> = instance
            .enumerate_device_extension_properties(pd)
            .map_err(|e| format!("extensions: {e}"))?
            .iter()
            .map(|e| cstr(e.extension_name_as_c_str()))
            .collect();
        let has = |n: &str| exts.contains(n);

        // ---- properties --------------------------------------------------
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut v11p = vk::PhysicalDeviceVulkan11Properties::default();
        let mut v12p = vk::PhysicalDeviceVulkan12Properties::default();
        let mut v13p = vk::PhysicalDeviceVulkan13Properties::default();
        let mut placed_p = vk::PhysicalDeviceMapMemoryPlacedPropertiesEXT::default();
        let mut dbuf_p = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut heap_p = raw::DescriptorHeapProperties::default();
        let mut cm2_p = raw::CooperativeMatrix2Properties::default();
        let mut cv_p = raw::CooperativeVectorDeviceProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut driver)
            .push_next(&mut v11p)
            .push_next(&mut v12p)
            .push_next(&mut v13p);
        if has("VK_EXT_map_memory_placed") {
            p2 = p2.push_next(&mut placed_p);
        }
        if has("VK_EXT_descriptor_buffer") {
            p2 = p2.push_next(&mut dbuf_p);
        }
        if has("VK_EXT_descriptor_heap") {
            p2 = p2.push_next(&mut heap_p);
        }
        if has("VK_NV_cooperative_matrix2") {
            p2 = p2.push_next(&mut cm2_p);
        }
        if has("VK_NV_cooperative_vector") || has("VK_EXT_cooperative_vector") {
            p2 = p2.push_next(&mut cv_p);
        }
        instance.get_physical_device_properties2(pd, &mut p2);
        let p = p2.properties;
        let nvidia = p.vendor_id == 0x10DE;
        writeln!(r, "## Driver").ok();
        writeln!(r, "device: {}", cstr(p.device_name_as_c_str())).ok();
        writeln!(r, "driver name: {}", cstr(driver.driver_name_as_c_str())).ok();
        writeln!(r, "driver info: {}", cstr(driver.driver_info_as_c_str())).ok();
        writeln!(
            r,
            "driver version: {} (raw {:#x})",
            driver_version(p.vendor_id, p.driver_version),
            p.driver_version
        )
        .ok();
        writeln!(
            r,
            "api version: {}.{}.{}",
            vk::api_version_major(p.api_version),
            vk::api_version_minor(p.api_version),
            vk::api_version_patch(p.api_version)
        )
        .ok();
        writeln!(
            r,
            "conformance: {}.{}.{}.{}\n",
            driver.conformance_version.major,
            driver.conformance_version.minor,
            driver.conformance_version.subminor,
            driver.conformance_version.patch
        )
        .ok();

        writeln!(r, "## Extensions the RFC needs or would use").ok();
        for n in WATCHED {
            writeln!(r, "{n}: {}", if has(n) { "yes" } else { "no" }).ok();
        }
        writeln!(
            r,
            "(all {} device extensions are listed at the end)\n",
            exts.len()
        )
        .ok();

        // ---- features ----------------------------------------------------
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut pexec = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
        let mut deriv = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
        let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut placed = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default();
        let mut dbuf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        let mut heap = raw::DescriptorHeapFeatures::default();
        let mut cm2 = raw::CooperativeMatrix2Features::default();
        let mut cv = raw::CooperativeVectorFeatures::default();
        let mut bf16 = raw::ShaderBfloat16Features::default();
        let mut fp8 = raw::ShaderFloat8Features::default();
        let deriv_ext =
            has("VK_KHR_compute_shader_derivatives") || has("VK_NV_compute_shader_derivatives");
        let cv_ext = has("VK_NV_cooperative_vector");
        {
            let mut f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut v11)
                .push_next(&mut v12)
                .push_next(&mut v13);
            if has("VK_KHR_pipeline_executable_properties") {
                f2 = f2.push_next(&mut pexec);
            }
            if deriv_ext {
                f2 = f2.push_next(&mut deriv);
            }
            if has("VK_KHR_cooperative_matrix") {
                f2 = f2.push_next(&mut coop);
            }
            if has("VK_EXT_map_memory_placed") {
                f2 = f2.push_next(&mut placed);
            }
            if has("VK_EXT_descriptor_buffer") {
                f2 = f2.push_next(&mut dbuf);
            }
            if has("VK_EXT_descriptor_heap") {
                f2 = f2.push_next(&mut heap);
            }
            if has("VK_NV_cooperative_matrix2") {
                f2 = f2.push_next(&mut cm2);
            }
            if cv_ext {
                f2 = f2.push_next(&mut cv);
            }
            if has("VK_KHR_shader_bfloat16") {
                f2 = f2.push_next(&mut bf16);
            }
            if has("VK_EXT_shader_float8") {
                f2 = f2.push_next(&mut fp8);
            }
            instance.get_physical_device_features2(pd, &mut f2);
            let f = f2.features;
            writeln!(r, "## Flat GPU memory (buffer device address, sparse)").ok();
            writeln!(r, "bufferDeviceAddress: {}", yes(v12.buffer_device_address)).ok();
            writeln!(
                r,
                "bufferDeviceAddressCaptureReplay: {}",
                yes(v12.buffer_device_address_capture_replay)
            )
            .ok();
            writeln!(r, "shaderInt64: {}", yes(f.shader_int64)).ok();
            writeln!(r, "shaderFloat16: {}", yes(v12.shader_float16)).ok();
            writeln!(r, "shaderInt16: {}", yes(f.shader_int16)).ok();
            writeln!(r, "sparseBinding: {}", yes(f.sparse_binding)).ok();
            writeln!(
                r,
                "sparseResidencyBuffer: {}",
                yes(f.sparse_residency_buffer)
            )
            .ok();
            writeln!(
                r,
                "sparseResidencyAliased: {}",
                yes(f.sparse_residency_aliased)
            )
            .ok();
            writeln!(
                r,
                "sparseResidencyImage2D: {}",
                yes(f.sparse_residency_image2_d)
            )
            .ok();
            let sp = p.sparse_properties;
            writeln!(
                r,
                "residencyNonResidentStrict: {}",
                yes(sp.residency_non_resident_strict)
            )
            .ok();
            writeln!(
                r,
                "residencyStandard2DBlockShape: {}",
                yes(sp.residency_standard2_d_block_shape)
            )
            .ok();
            writeln!(
                r,
                "residencyAlignedMipSize: {}",
                yes(sp.residency_aligned_mip_size)
            )
            .ok();
            writeln!(
                r,
                "sparseAddressSpaceSize: {:#x}",
                p.limits.sparse_address_space_size
            )
            .ok();
            writeln!(
                r,
                "robustBufferAccess (turned off for the pipelines): {}",
                yes(f.robust_buffer_access)
            )
            .ok();
            writeln!(r).ok();

            writeln!(r, "## VK_EXT_map_memory_placed").ok();
            writeln!(r, "memoryMapPlaced: {}", yes(placed.memory_map_placed)).ok();
            writeln!(
                r,
                "memoryMapRangePlaced: {}",
                yes(placed.memory_map_range_placed)
            )
            .ok();
            writeln!(
                r,
                "memoryUnmapReserve: {}",
                yes(placed.memory_unmap_reserve)
            )
            .ok();
            writeln!(
                r,
                "minPlacedMemoryMapAlignment: {:#x}\n",
                placed_p.min_placed_memory_map_alignment
            )
            .ok();

            writeln!(
                r,
                "## Descriptors (VK_EXT_descriptor_heap / descriptor_buffer)"
            )
            .ok();
            writeln!(r, "descriptorHeap: {}", yes(heap.descriptor_heap)).ok();
            writeln!(
                r,
                "descriptorHeapCaptureReplay: {}",
                yes(heap.descriptor_heap_capture_replay)
            )
            .ok();
            if has("VK_EXT_descriptor_heap") {
                let h = heap_p;
                writeln!(
                    r,
                    "heap descriptor sizes: image {} / buffer {} / sampler {} bytes (alignment {} / {} / {})",
                    h.image_descriptor_size,
                    h.buffer_descriptor_size,
                    h.sampler_descriptor_size,
                    h.image_descriptor_alignment,
                    h.buffer_descriptor_alignment,
                    h.sampler_descriptor_alignment
                )
                .ok();
                writeln!(
                    r,
                    "max heap size: resource {:#x}, sampler {:#x}; reserved range: resource {:#x}, sampler {:#x} ({:#x} with embedded)",
                    h.max_resource_heap_size,
                    h.max_sampler_heap_size,
                    h.min_resource_heap_reserved_range,
                    h.min_sampler_heap_reserved_range,
                    h.min_sampler_heap_reserved_range_with_embedded
                )
                .ok();
                writeln!(
                    r,
                    "heap alignment: resource {:#x}, sampler {:#x}; maxPushDataSize {}; embedded samplers {}; sparseDescriptorHeaps {}",
                    h.resource_heap_alignment,
                    h.sampler_heap_alignment,
                    h.max_push_data_size,
                    h.max_descriptor_heap_embedded_samplers,
                    yes(h.sparse_descriptor_heaps)
                )
                .ok();
            }
            writeln!(r, "descriptorBuffer: {}", yes(dbuf.descriptor_buffer)).ok();
            if has("VK_EXT_descriptor_buffer") {
                writeln!(
                    r,
                    "descriptor buffer sizes: sampled image {} / storage image {} / sampler {} / storage buffer {} bytes",
                    dbuf_p.sampled_image_descriptor_size,
                    dbuf_p.storage_image_descriptor_size,
                    dbuf_p.sampler_descriptor_size,
                    dbuf_p.storage_buffer_descriptor_size
                )
                .ok();
            }
            writeln!(
                r,
                "runtimeDescriptorArray: {}, descriptorBindingPartiallyBound: {}",
                yes(v12.runtime_descriptor_array),
                yes(v12.descriptor_binding_partially_bound)
            )
            .ok();
            writeln!(
                r,
                "maxPerStageDescriptorSampledImages: {}, maxPushConstantsSize: {}\n",
                p.limits.max_per_stage_descriptor_sampled_images, p.limits.max_push_constants_size
            )
            .ok();

            writeln!(r, "## Subgroups (console wave32 as one subgroup)").ok();
            writeln!(r, "subgroupSize: {}", v11p.subgroup_size).ok();
            writeln!(
                r,
                "minSubgroupSize: {}, maxSubgroupSize: {}",
                v13p.min_subgroup_size, v13p.max_subgroup_size
            )
            .ok();
            writeln!(
                r,
                "requiredSubgroupSizeStages: {:?}",
                v13p.required_subgroup_size_stages
            )
            .ok();
            writeln!(
                r,
                "subgroupSizeControl: {}, computeFullSubgroups: {}",
                yes(v13.subgroup_size_control),
                yes(v13.compute_full_subgroups)
            )
            .ok();
            writeln!(
                r,
                "subgroupSupportedOperations: {:?}\n",
                v11p.subgroup_supported_operations
            )
            .ok();

            writeln!(r, "## Float controls (console FLOAT_MODE 0xC0)").ok();
            writeln!(
                r,
                "denormBehaviorIndependence: {:?}, roundingModeIndependence: {:?}",
                v12p.denorm_behavior_independence, v12p.rounding_mode_independence
            )
            .ok();
            writeln!(
                r,
                "shaderDenormFlushToZeroFloat32: {}, shaderDenormPreserveFloat16: {}, shaderDenormPreserveFloat32: {}",
                yes(v12p.shader_denorm_flush_to_zero_float32),
                yes(v12p.shader_denorm_preserve_float16),
                yes(v12p.shader_denorm_preserve_float32)
            )
            .ok();
            writeln!(
                r,
                "shaderRoundingModeRTEFloat16: {}, shaderRoundingModeRTEFloat32: {}, shaderRoundingModeRTZFloat16: {}\n",
                yes(v12p.shader_rounding_mode_rte_float16),
                yes(v12p.shader_rounding_mode_rte_float32),
                yes(v12p.shader_rounding_mode_rtz_float16)
            )
            .ok();

            writeln!(r, "## Compute derivatives and statistics").ok();
            writeln!(
                r,
                "computeDerivativeGroupLinear: {} (VK_KHR: {}, VK_NV: {})",
                yes(deriv.compute_derivative_group_linear),
                has("VK_KHR_compute_shader_derivatives"),
                has("VK_NV_compute_shader_derivatives")
            )
            .ok();
            writeln!(
                r,
                "pipelineExecutableInfo: {}\n",
                yes(pexec.pipeline_executable_info)
            )
            .ok();

            writeln!(
                r,
                "## Tensor cores (VK_KHR_cooperative_matrix and NVIDIA's follow-ons)"
            )
            .ok();
            writeln!(
                r,
                "cooperativeMatrix: {}, cooperativeMatrixRobustBufferAccess: {}",
                yes(coop.cooperative_matrix),
                yes(coop.cooperative_matrix_robust_buffer_access)
            )
            .ok();
            writeln!(
                r,
                "shaderBFloat16Type: {}, shaderBFloat16CooperativeMatrix: {}, shaderFloat8: {}, shaderFloat8CooperativeMatrix: {}",
                yes(bf16.shader_bfloat16_type),
                yes(bf16.shader_bfloat16_cooperative_matrix),
                yes(fp8.shader_float8),
                yes(fp8.shader_float8_cooperative_matrix)
            )
            .ok();
        }
        if has("VK_KHR_cooperative_matrix") {
            let cm = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
            match cm.get_physical_device_cooperative_matrix_properties(pd) {
                Ok(list) => {
                    writeln!(
                        r,
                        "cooperative matrix shapes ({}), M x N x K: A, B, C -> result [scope]:",
                        list.len()
                    )
                    .ok();
                    for c in &list {
                        writeln!(
                            r,
                            "  {}x{}x{}: {}, {}, {} -> {}{} [{}]",
                            c.m_size,
                            c.n_size,
                            c.k_size,
                            raw::component(c.a_type.as_raw()),
                            raw::component(c.b_type.as_raw()),
                            raw::component(c.c_type.as_raw()),
                            raw::component(c.result_type.as_raw()),
                            if c.saturating_accumulation != 0 {
                                " (saturating)"
                            } else {
                                ""
                            },
                            raw::scope(c.scope.as_raw())
                        )
                        .ok();
                    }
                    let types: BTreeSet<String> = list
                        .iter()
                        .map(|c| raw::component(c.a_type.as_raw()))
                        .collect();
                    writeln!(
                        r,
                        "input types with a shape: {}",
                        types.into_iter().collect::<Vec<_>>().join(", ")
                    )
                    .ok();
                }
                Err(e) => {
                    writeln!(r, "cooperative matrix shapes: query failed: {e}").ok();
                }
            }
        }
        if has("VK_NV_cooperative_matrix2") {
            writeln!(
                r,
                "cooperativeMatrixFlexibleDimensions: {}, workgroup scope: {}, tensor addressing: {}, block loads: {}",
                yes(cm2.cooperative_matrix_flexible_dimensions),
                yes(cm2.cooperative_matrix_workgroup_scope),
                yes(cm2.cooperative_matrix_tensor_addressing),
                yes(cm2.cooperative_matrix_block_loads)
            )
            .ok();
            writeln!(
                r,
                "workgroup scope max size {}, flexible max dimension {}, reserved shared memory {}",
                cm2_p.workgroup_scope_max_workgroup_size,
                cm2_p.flexible_dimensions_max_dimension,
                cm2_p.workgroup_scope_reserved_shared_memory
            )
            .ok();
            if let Some(f) = instance_fn::<raw::GetList<raw::FlexibleDimensions>>(
                &entry,
                &instance,
                c"vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV",
            ) {
                match raw::list(f, pd) {
                    Ok(list) => {
                        writeln!(
                            r,
                            "flexible dimensions ({}), granularity M x N x K:",
                            list.len()
                        )
                        .ok();
                        for c in list {
                            writeln!(
                                r,
                                "  {}x{}x{}: {}, {}, {} -> {} [{}, {} invocations]",
                                c.m_granularity,
                                c.n_granularity,
                                c.k_granularity,
                                raw::component(c.a_type),
                                raw::component(c.b_type),
                                raw::component(c.c_type),
                                raw::component(c.result_type),
                                raw::scope(c.scope),
                                c.workgroup_invocations
                            )
                            .ok();
                        }
                    }
                    Err(e) => {
                        writeln!(r, "flexible dimensions: query failed: {e}").ok();
                    }
                }
            }
        }
        if has("VK_NV_cooperative_vector") || has("VK_EXT_cooperative_vector") {
            writeln!(
                r,
                "cooperativeVector: {}, cooperativeVectorTraining: {}, max components {}, training f16/f32 accumulation {}/{}",
                yes(cv.cooperative_vector),
                yes(cv.cooperative_vector_training),
                cv_p.max_components,
                yes(cv_p.training_float16_accumulation),
                yes(cv_p.training_float32_accumulation)
            )
            .ok();
            let name = if has("VK_EXT_cooperative_vector") {
                c"vkGetPhysicalDeviceCooperativeVectorPropertiesEXT"
            } else {
                c"vkGetPhysicalDeviceCooperativeVectorPropertiesNV"
            };
            if let Some(f) = instance_fn::<raw::GetList<raw::CooperativeVectorProperties>>(
                &entry, &instance, name,
            ) {
                match raw::list(f, pd) {
                    Ok(list) => {
                        writeln!(r, "cooperative vector combinations ({}): input (as) x matrix + bias -> result:", list.len()).ok();
                        for c in list {
                            writeln!(
                                r,
                                "  {} (as {}) x {} + {} -> {}{}",
                                raw::component(c.input_type),
                                raw::component(c.input_interpretation),
                                raw::component(c.matrix_interpretation),
                                raw::component(c.bias_interpretation),
                                raw::component(c.result_type),
                                if c.transpose != 0 { " (transpose)" } else { "" }
                            )
                            .ok();
                        }
                    }
                    Err(e) => {
                        writeln!(r, "cooperative vector combinations: query failed: {e}").ok();
                    }
                }
            }
        }
        writeln!(r).ok();

        // ---- the device --------------------------------------------------
        let families = instance.get_physical_device_queue_family_properties(pd);
        let queue_family = families
            .iter()
            .position(|q| {
                q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    && q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)
            })
            .or_else(|| {
                families
                    .iter()
                    .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            })
            .ok_or("no compute queue")? as u32;
        let mut enable: Vec<&CStr> = Vec::new();
        for (name, c) in [
            (
                "VK_KHR_pipeline_executable_properties",
                c"VK_KHR_pipeline_executable_properties",
            ),
            (
                "VK_KHR_compute_shader_derivatives",
                c"VK_KHR_compute_shader_derivatives",
            ),
            ("VK_KHR_map_memory2", c"VK_KHR_map_memory2"),
            ("VK_EXT_map_memory_placed", c"VK_EXT_map_memory_placed"),
        ] {
            if has(name) {
                enable.push(c);
            }
        }
        if !has("VK_KHR_compute_shader_derivatives") && has("VK_NV_compute_shader_derivatives") {
            enable.push(c"VK_NV_compute_shader_derivatives");
        }
        let ptrs: Vec<*const i8> = enable.iter().map(|c| c.as_ptr()).collect();
        // Every core feature the device has, robustness off.
        let mut f = {
            let mut q = vk::PhysicalDeviceFeatures2::default();
            instance.get_physical_device_features2(pd, &mut q);
            q.features
        };
        f.robust_buffer_access = 0;
        let mut e11 = v11;
        e11.p_next = std::ptr::null_mut();
        let mut e12 = v12;
        e12.p_next = std::ptr::null_mut();
        let mut e13 = v13;
        e13.p_next = std::ptr::null_mut();
        e13.robust_image_access = 0;
        let mut ep = pexec;
        ep.p_next = std::ptr::null_mut();
        let mut ed = deriv;
        ed.p_next = std::ptr::null_mut();
        let mut epl = placed;
        epl.p_next = std::ptr::null_mut();
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .features(f)
            .push_next(&mut e11)
            .push_next(&mut e12)
            .push_next(&mut e13);
        if has("VK_KHR_pipeline_executable_properties") {
            f2 = f2.push_next(&mut ep);
        }
        if deriv_ext {
            f2 = f2.push_next(&mut ed);
        }
        if has("VK_EXT_map_memory_placed") {
            f2 = f2.push_next(&mut epl);
        }
        let prio = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&prio)];
        let device = instance
            .create_device(
                pd,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .enabled_extension_names(&ptrs)
                    .push_next(&mut f2),
                None,
            )
            .map_err(|e| format!("vkCreateDevice: {e}"))?;
        let stats =
            has("VK_KHR_pipeline_executable_properties") && pexec.pipeline_executable_info != 0;
        let subgroup32 = v13.subgroup_size_control != 0
            && v13p.min_subgroup_size <= 32
            && v13p.max_subgroup_size >= 32
            && v13p
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE);
        let float_controls = larp_spirv::Options {
            shader_denorm_flush_to_zero_float32: v12p.shader_denorm_flush_to_zero_float32 != 0,
            shader_denorm_preserve_float16: v12p.shader_denorm_preserve_float16 != 0,
            shader_rounding_mode_rte_float32: v12p.shader_rounding_mode_rte_float32 != 0,
            shader_rounding_mode_rte_float16: v12p.shader_rounding_mode_rte_float16 != 0,
        };
        let probe = Probe {
            instance,
            pd,
            device,
            queue_family,
            exts,
            stats,
            subgroup32,
            float_controls,
            max_push_constants: p.limits.max_push_constants_size,
            nvidia,
            _entry: entry,
        };
        writeln!(r, "## Live checks").ok();
        sparse_check(&probe, r);
        placed_check(
            &probe,
            r,
            placed.memory_map_placed != 0,
            placed_p.min_placed_memory_map_alignment,
        );
        writeln!(r).ok();
        Ok(probe)
    }
}

/// An instance-level function by name.
///
/// # Safety
/// `F` must be the function's type.
unsafe fn instance_fn<F: Copy>(
    entry: &ash::Entry,
    instance: &ash::Instance,
    name: &CStr,
) -> Option<F> {
    // SAFETY: a valid instance and name.
    let f =
        unsafe { (entry.static_fn().get_instance_proc_addr)(instance.handle(), name.as_ptr()) }?;
    // SAFETY: the caller names the type.
    Some(unsafe { std::mem::transmute_copy::<_, F>(&f) })
}

/// A sparse, device-addressable buffer of 1 GiB as the title's window would be: its page
/// size (the requirement's alignment), its device address, and one page bound and unbound.
fn sparse_check(p: &Probe, r: &mut String) {
    let d = &p.device;
    // SAFETY: creation and queries with valid structures; everything made is destroyed.
    unsafe {
        let info = vk::BufferCreateInfo::default()
            .size(1 << 30)
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::TRANSFER_SRC,
            );
        let buffer = match d.create_buffer(&info, None) {
            Ok(b) => b,
            Err(e) => {
                writeln!(r, "sparse 1 GiB device-address buffer: not created ({e})").ok();
                return;
            }
        };
        let req = d.get_buffer_memory_requirements(buffer);
        let addr =
            d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
        writeln!(
            r,
            "sparse 1 GiB device-address buffer: page size (alignment) {:#x}, memory types {:#x}, device address {:#x}",
            req.alignment, req.memory_type_bits, addr
        )
        .ok();
        let mem_props = p.instance.get_physical_device_memory_properties(p.pd);
        let ty = (0..mem_props.memory_type_count).find(|&i| {
            req.memory_type_bits >> i & 1 != 0
                && mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        });
        let Some(ty) = ty else {
            writeln!(r, "sparse bind: no device-local memory type").ok();
            d.destroy_buffer(buffer, None);
            return;
        };
        let memory = match d.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.alignment)
                .memory_type_index(ty),
            None,
        ) {
            Ok(m) => m,
            Err(e) => {
                writeln!(r, "sparse bind: allocation failed ({e})").ok();
                d.destroy_buffer(buffer, None);
                return;
            }
        };
        let queue = d.get_device_queue(p.queue_family, 0);
        let bind_at = |offset: u64, mem: vk::DeviceMemory| -> Result<(), vk::Result> {
            let binds = [vk::SparseMemoryBind::default()
                .resource_offset(offset)
                .size(req.alignment)
                .memory(mem)];
            let buffers = [vk::SparseBufferMemoryBindInfo::default()
                .buffer(buffer)
                .binds(&binds)];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let r = d
                .queue_bind_sparse(
                    queue,
                    &[vk::BindSparseInfo::default().buffer_binds(&buffers)],
                    fence,
                )
                .and_then(|()| d.wait_for_fences(&[fence], true, 5_000_000_000));
            d.destroy_fence(fence, None);
            r
        };
        let page = 256 * req.alignment;
        let t = std::time::Instant::now();
        let bound = bind_at(page, memory);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let unbound = bind_at(page, vk::DeviceMemory::null());
        writeln!(
            r,
            "sparse bind of one page at +{page:#x}: {} ({ms:.2} ms to a signalled fence); unbind: {}",
            match bound {
                Ok(()) => "ok".to_string(),
                Err(e) => e.to_string(),
            },
            match unbound {
                Ok(()) => "ok".to_string(),
                Err(e) => e.to_string(),
            }
        )
        .ok();
        d.free_memory(memory, None);
        d.destroy_buffer(buffer, None);
    }
}

/// A host-visible device-local (ReBAR) allocation mapped at an address the probe chose, as
/// the title's CPU view of its GPU memory would be (`VK_EXT_map_memory_placed`).
fn placed_check(p: &Probe, r: &mut String, supported: bool, align: u64) {
    if !supported {
        writeln!(r, "placed map: memoryMapPlaced not offered").ok();
        return;
    }
    let d = &p.device;
    // SAFETY: valid handles throughout; the mapping is undone and the reservation freed.
    unsafe {
        let get = |n: &CStr| (p.instance.fp_v1_0().get_device_proc_addr)(d.handle(), n.as_ptr());
        let (Some(map), Some(unmap)) = (get(c"vkMapMemory2KHR"), get(c"vkUnmapMemory2KHR")) else {
            writeln!(r, "placed map: vkMapMemory2KHR not found").ok();
            return;
        };
        let map: raw::MapMemory2 = std::mem::transmute(map);
        let unmap: raw::UnmapMemory2 = std::mem::transmute(unmap);
        let mem_props = p.instance.get_physical_device_memory_properties(p.pd);
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let Some(ty) = (0..mem_props.memory_type_count).find(|&i| {
            mem_props.memory_types[i as usize]
                .property_flags
                .contains(want)
        }) else {
            writeln!(
                r,
                "placed map: no host-visible device-local (ReBAR) memory type"
            )
            .ok();
            return;
        };
        let size = (64u64 << 20).max(align);
        let memory = match d.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(size)
                .memory_type_index(ty),
            None,
        ) {
            Ok(m) => m,
            Err(e) => {
                writeln!(r, "placed map: 64 MiB ReBAR allocation failed ({e})").ok();
                return;
            }
        };
        let Some(at) = reserve(size, align) else {
            writeln!(r, "placed map: could not reserve an address range").ok();
            d.free_memory(memory, None);
            return;
        };
        let mut placed = vk::MemoryMapPlacedInfoEXT::default().placed_address(at);
        let mut info = raw::MemoryMapInfo {
            flags: 0x1, // VK_MEMORY_MAP_PLACED_BIT_EXT
            memory,
            offset: 0,
            size: vk::WHOLE_SIZE,
            ..Default::default()
        };
        info.p_next = (&raw mut placed).cast();
        let mut out: *mut c_void = std::ptr::null_mut();
        let res = map(d.handle(), &info, &mut out);
        if res == vk::Result::SUCCESS && out == at {
            let w = out.cast::<u32>();
            w.write_volatile(0x5EED_CAFE);
            let back = w.read_volatile();
            writeln!(
                r,
                "placed map: 64 MiB ReBAR (memory type {ty}) mapped at the chosen {at:p}: ok, write/read {}",
                if back == 0x5EED_CAFE { "ok" } else { "MISMATCH" }
            )
            .ok();
            let un = raw::MemoryUnmapInfo {
                flags: 0x1, // VK_MEMORY_UNMAP_RESERVE_BIT_EXT
                memory,
                ..Default::default()
            };
            let ur = unmap(d.handle(), &un);
            writeln!(r, "placed unmap keeping the reservation: {ur:?}").ok();
        } else {
            writeln!(r, "placed map at {at:p}: {res:?} (returned {out:p})").ok();
        }
        release(at, size);
        d.free_memory(memory, None);
    }
}

/// An address range for a placed mapping, reserved as a placeholder (Windows: the driver
/// replaces the placeholder with the mapping).
#[cfg(windows)]
fn reserve(size: u64, align: u64) -> Option<*mut c_void> {
    use windows_sys::Win32::System::Memory::{
        MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2,
    };
    let _ = align;
    // SAFETY: a fresh reservation of `size` bytes anywhere.
    let p = unsafe {
        VirtualAlloc2(
            std::ptr::null_mut(),
            std::ptr::null(),
            size as usize,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        )
    };
    (!p.is_null()).then_some(p)
}

#[cfg(windows)]
fn release(at: *mut c_void, _size: u64) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // SAFETY: the reservation `reserve` made (the mapping is gone or still a placeholder).
    unsafe {
        VirtualFree(at, 0, MEM_RELEASE);
    }
}

#[cfg(not(windows))]
fn reserve(_size: u64, _align: u64) -> Option<*mut c_void> {
    None
}

#[cfg(not(windows))]
fn release(_at: *mut c_void, _size: u64) {}

/// Every device extension, for the end of the report.
pub fn all_extensions(p: &Probe, r: &mut String) {
    writeln!(r, "## All device extensions ({})", p.exts.len()).ok();
    for e in &p.exts {
        writeln!(r, "{e}").ok();
    }
}
