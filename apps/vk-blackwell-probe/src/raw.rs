//! Structures of extensions newer than the `ash` release (Vulkan 1.3.281), laid out as
//! `vk.xml` has them, with their structure types.

use ash::vk;
use std::ffi::c_void;

pub const S_DESCRIPTOR_HEAP_PROPERTIES: i32 = 1_000_135_008;
pub const S_DESCRIPTOR_HEAP_FEATURES: i32 = 1_000_135_009;
pub const S_COOPERATIVE_MATRIX_2_FEATURES_NV: i32 = 1_000_593_000;
pub const S_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV: i32 = 1_000_593_001;
pub const S_COOPERATIVE_MATRIX_2_PROPERTIES_NV: i32 = 1_000_593_002;
pub const S_COOPERATIVE_VECTOR_FEATURES_NV: i32 = 1_000_491_000;
pub const S_COOPERATIVE_VECTOR_PROPERTIES_DEVICE: i32 = 1_000_491_001;
pub const S_COOPERATIVE_VECTOR_PROPERTIES: i32 = 1_000_491_002;
pub const S_SHADER_BFLOAT16_FEATURES: i32 = 1_000_141_000;
pub const S_SHADER_FLOAT8_FEATURES: i32 = 1_000_567_000;
pub const S_MEMORY_MAP_INFO: i32 = 1_000_271_000;
pub const S_MEMORY_UNMAP_INFO: i32 = 1_000_271_001;

macro_rules! raw_struct {
    ($name:ident, $stype:expr, { $($field:ident : $ty:ty),* $(,)? }) => {
        #[repr(C)]
        #[derive(Clone, Copy, Debug)]
        pub struct $name {
            pub s_type: vk::StructureType,
            pub p_next: *mut c_void,
            $(pub $field: $ty,)*
        }
        impl Default for $name {
            fn default() -> Self {
                // SAFETY: every field is plain data or a pointer, for which zero is valid.
                let mut x: Self = unsafe { std::mem::zeroed() };
                x.s_type = vk::StructureType::from_raw($stype);
                x
            }
        }
    };
}

raw_struct!(DescriptorHeapFeatures, S_DESCRIPTOR_HEAP_FEATURES, {
    descriptor_heap: vk::Bool32,
    descriptor_heap_capture_replay: vk::Bool32,
});
raw_struct!(DescriptorHeapProperties, S_DESCRIPTOR_HEAP_PROPERTIES, {
    sampler_heap_alignment: u64,
    resource_heap_alignment: u64,
    max_sampler_heap_size: u64,
    max_resource_heap_size: u64,
    min_sampler_heap_reserved_range: u64,
    min_sampler_heap_reserved_range_with_embedded: u64,
    min_resource_heap_reserved_range: u64,
    sampler_descriptor_size: u64,
    image_descriptor_size: u64,
    buffer_descriptor_size: u64,
    sampler_descriptor_alignment: u64,
    image_descriptor_alignment: u64,
    buffer_descriptor_alignment: u64,
    max_push_data_size: u64,
    image_capture_replay_opaque_data_size: usize,
    max_descriptor_heap_embedded_samplers: u32,
    sampler_ycbcr_conversion_count: u32,
    sparse_descriptor_heaps: vk::Bool32,
    protected_descriptor_heaps: vk::Bool32,
});
raw_struct!(CooperativeMatrix2Features, S_COOPERATIVE_MATRIX_2_FEATURES_NV, {
    cooperative_matrix_workgroup_scope: vk::Bool32,
    cooperative_matrix_flexible_dimensions: vk::Bool32,
    cooperative_matrix_reductions: vk::Bool32,
    cooperative_matrix_conversions: vk::Bool32,
    cooperative_matrix_per_element_operations: vk::Bool32,
    cooperative_matrix_tensor_addressing: vk::Bool32,
    cooperative_matrix_block_loads: vk::Bool32,
});
raw_struct!(CooperativeMatrix2Properties, S_COOPERATIVE_MATRIX_2_PROPERTIES_NV, {
    workgroup_scope_max_workgroup_size: u32,
    flexible_dimensions_max_dimension: u32,
    workgroup_scope_reserved_shared_memory: u32,
});
raw_struct!(FlexibleDimensions, S_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV, {
    m_granularity: u32,
    n_granularity: u32,
    k_granularity: u32,
    a_type: i32,
    b_type: i32,
    c_type: i32,
    result_type: i32,
    saturating_accumulation: vk::Bool32,
    scope: i32,
    workgroup_invocations: u32,
});
raw_struct!(CooperativeVectorFeatures, S_COOPERATIVE_VECTOR_FEATURES_NV, {
    cooperative_vector: vk::Bool32,
    cooperative_vector_training: vk::Bool32,
});
raw_struct!(CooperativeVectorDeviceProperties, S_COOPERATIVE_VECTOR_PROPERTIES_DEVICE, {
    supported_stages: u32,
    training_float16_accumulation: vk::Bool32,
    training_float32_accumulation: vk::Bool32,
    max_components: u32,
});
raw_struct!(CooperativeVectorProperties, S_COOPERATIVE_VECTOR_PROPERTIES, {
    input_type: i32,
    input_interpretation: i32,
    matrix_interpretation: i32,
    bias_interpretation: i32,
    result_type: i32,
    transpose: vk::Bool32,
});
raw_struct!(ShaderBfloat16Features, S_SHADER_BFLOAT16_FEATURES, {
    shader_bfloat16_type: vk::Bool32,
    shader_bfloat16_dot_product: vk::Bool32,
    shader_bfloat16_cooperative_matrix: vk::Bool32,
});
raw_struct!(ShaderFloat8Features, S_SHADER_FLOAT8_FEATURES, {
    shader_float8: vk::Bool32,
    shader_float8_cooperative_matrix: vk::Bool32,
});
raw_struct!(MemoryMapInfo, S_MEMORY_MAP_INFO, {
    flags: u32,
    memory: vk::DeviceMemory,
    offset: u64,
    size: u64,
});
raw_struct!(MemoryUnmapInfo, S_MEMORY_UNMAP_INFO, {
    flags: u32,
    memory: vk::DeviceMemory,
});

// SAFETY: each structure begins with sType and pNext and extends the structure named.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for DescriptorHeapFeatures {}
unsafe impl vk::ExtendsPhysicalDeviceProperties2 for DescriptorHeapProperties {}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for CooperativeMatrix2Features {}
unsafe impl vk::ExtendsPhysicalDeviceProperties2 for CooperativeMatrix2Properties {}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for CooperativeVectorFeatures {}
unsafe impl vk::ExtendsPhysicalDeviceProperties2 for CooperativeVectorDeviceProperties {}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for ShaderBfloat16Features {}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for ShaderFloat8Features {}

/// `vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV` and
/// `vkGetPhysicalDeviceCooperativeVectorPropertiesNV` share this shape.
pub type GetList<T> = unsafe extern "system" fn(vk::PhysicalDevice, *mut u32, *mut T) -> vk::Result;
/// `vkMapMemory2KHR`.
pub type MapMemory2 =
    unsafe extern "system" fn(vk::Device, *const MemoryMapInfo, *mut *mut c_void) -> vk::Result;
/// `vkUnmapMemory2KHR`.
pub type UnmapMemory2 = unsafe extern "system" fn(vk::Device, *const MemoryUnmapInfo) -> vk::Result;

/// A `VkComponentTypeKHR` by name (`vk.xml`).
pub fn component(t: i32) -> String {
    match t {
        0 => "FP16",
        1 => "FP32",
        2 => "FP64",
        3 => "SINT8",
        4 => "SINT16",
        5 => "SINT32",
        6 => "SINT64",
        7 => "UINT8",
        8 => "UINT16",
        9 => "UINT32",
        10 => "UINT64",
        1_000_141_000 => "BF16",
        1_000_491_000 => "SINT8_PACKED",
        1_000_491_001 => "UINT8_PACKED",
        1_000_491_002 => "FP8_E4M3",
        1_000_491_003 => "FP8_E5M2",
        1_000_672_000 => "FP6_E2M3",
        1_000_672_001 => "FP6_E3M2",
        1_000_672_002 => "FP4_E2M1",
        1_000_672_003 => "FP8_UE8M0",
        1_000_672_004 => "MXINT8",
        _ => return format!("type{t}"),
    }
    .to_string()
}

/// A `VkScopeKHR` by name.
pub fn scope(s: i32) -> &'static str {
    match s {
        1 => "device",
        2 => "workgroup",
        3 => "subgroup",
        5 => "queue-family",
        _ => "?",
    }
}

/// The entries a `GetList` function returns (a count query, then the entries).
///
/// # Safety
/// `f` must be the device-level query for `T`.
pub unsafe fn list<T: Default + Copy>(
    f: GetList<T>,
    pd: vk::PhysicalDevice,
) -> Result<Vec<T>, vk::Result> {
    let mut n = 0u32;
    // SAFETY: a count query.
    let r = unsafe { f(pd, &mut n, std::ptr::null_mut()) };
    if r != vk::Result::SUCCESS {
        return Err(r);
    }
    let mut v = vec![T::default(); n as usize];
    // SAFETY: `v` holds `n` entries with their structure types set.
    let r = unsafe { f(pd, &mut n, v.as_mut_ptr()) };
    if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
        return Err(r);
    }
    v.truncate(n as usize);
    Ok(v)
}
