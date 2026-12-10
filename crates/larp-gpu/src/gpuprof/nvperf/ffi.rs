//! The few Nsight Perf SDK calls `super` makes, written by hand from
//! NVIDIA's Apache-2.0 headers (github.com/NVIDIA/nvperf-core, 2026.4.1:
//! `nvperf_common.h`, `nvperf_host.h`, `nvperf_target.h`,
//! `nvperf_d3d12_host.h`, `nvperf_d3d12_target.h`). No bindgen.
//!
//! Every call takes one parameter struct whose first field is its size up
//! to and including its last field (`NVPA_STRUCT_SIZE`), which is how the
//! library tells versions apart; [`params!`] writes that size beside each
//! struct and the tests check it against the header's `*_STRUCT_SIZE`.
//! The runtime (`nvperf_grfx_host.dll`) is NVIDIA's own and is loaded at
//! run time only ([`Api::load`]).

#![allow(dead_code)]

use std::ffi::{c_char, c_void};

pub(crate) type Status = u32;
pub(crate) type Bool = u8;

pub(crate) const STATUS_SUCCESS: Status = 0;
pub(crate) const STATUS_INSUFFICIENT_PRIVILEGE: Status = 17;
pub(crate) const STATUS_PROFILING_NOT_ALLOWED: Status = 25;

/// `NVPA_Status` by value, for the log.
pub(crate) fn status_name(s: Status) -> &'static str {
    const NAMES: [&str; 26] = [
        "SUCCESS",
        "ERROR",
        "INTERNAL_ERROR",
        "NOT_INITIALIZED",
        "NOT_LOADED",
        "FUNCTION_NOT_FOUND",
        "NOT_SUPPORTED",
        "NOT_IMPLEMENTED",
        "INVALID_ARGUMENT",
        "INVALID_METRIC_ID",
        "DRIVER_NOT_LOADED",
        "OUT_OF_MEMORY",
        "INVALID_THREAD_STATE",
        "FAILED_CONTEXT_ALLOC",
        "UNSUPPORTED_GPU",
        "INSUFFICIENT_DRIVER_VERSION",
        "OBJECT_NOT_REGISTERED",
        "INSUFFICIENT_PRIVILEGE",
        "INVALID_CONTEXT_STATE",
        "INVALID_OBJECT_STATE",
        "RESOURCE_UNAVAILABLE",
        "DRIVER_LOADED_TOO_LATE",
        "INSUFFICIENT_SPACE",
        "OBJECT_MISMATCH",
        "VIRTUALIZED_DEVICE_NOT_SUPPORTED",
        "PROFILING_NOT_ALLOWED",
    ];
    NAMES.get(s as usize).copied().unwrap_or("UNKNOWN")
}

/// `NVPA_ACTIVITY_KIND_PROFILER`.
pub(crate) const ACTIVITY_KIND_PROFILER: u32 = 1;
/// `NVPW_RAW_COUNTER_DOMAIN_INVALID`: the scheduler picks the domain.
pub(crate) const RAW_COUNTER_DOMAIN_INVALID: u32 = 0;
/// `NVPW_API_SET_D3D12_PROFILER`, for [`QueryVersionNumber`].
pub(crate) const API_SET_D3D12_PROFILER: u64 = 0xc0c2d46dd7c7ad78;
/// `NVPW_GPU_ARCHITECTURE_SUPPORT_LEVEL_SUPPORTED` and the like.
pub(crate) const SUPPORT_LEVEL_UNSUPPORTED: u32 = 1;

/// A parameter struct with `structSize` first (filled by `new`) and its
/// size to the end of `@ last`.
macro_rules! params {
    ($($name:ident { $($f:ident : $t:ty,)* @ $lf:ident : $lt:ty })*) => {$(
        #[repr(C)]
        pub(crate) struct $name {
            pub(crate) struct_size: usize,
            $(pub(crate) $f: $t,)*
            pub(crate) $lf: $lt,
        }

        impl $name {
            /// `NVPA_STRUCT_SIZE` of the header's struct.
            pub(crate) const SIZE: usize = std::mem::offset_of!($name, $lf) + std::mem::size_of::<$lt>();

            pub(crate) fn new() -> Self {
                // SAFETY: integers, raw pointers and bools only: all zero is
                // the header's "assign to NULL / 0".
                let mut p: Self = unsafe { std::mem::zeroed() };
                p.struct_size = Self::SIZE;
                p
            }
        }
    )*};
}

/// A struct without `structSize` of its own, sized the same way.
macro_rules! plain {
    ($($(#[$m:meta])* $name:ident { $($f:ident : $t:ty,)* @ $lf:ident : $lt:ty })*) => {$(
        $(#[$m])*
        #[repr(C)]
        #[derive(Clone, Copy)]
        pub(crate) struct $name {
            $(pub(crate) $f: $t,)*
            pub(crate) $lf: $lt,
        }

        impl $name {
            pub(crate) const SIZE: usize = std::mem::offset_of!($name, $lf) + std::mem::size_of::<$lt>();

            pub(crate) fn zeroed() -> Self {
                // SAFETY: integers and raw pointers only.
                unsafe { std::mem::zeroed() }
            }
        }
    )*};
}

type P = *mut c_void;
type Name = *const c_char;
type Bytes = *const u8;
type BytesMut = *mut u8;

plain! {
    /// `NVPW_MetricEvalRequest`.
    MetricEvalRequest { metric_index: usize, metric_type: u8, rollup_op: u8, @ submetric: u16 }
    /// `NVPW_RawCounterRequest`.
    RawCounterRequest { p_priv: P, raw_counter_name: Name, domain: u32, @ keep_instances: Bool }
}

params! {
    InitializeHost { @ p_priv: P }
    InitializeTarget { @ p_priv: P }
    QueryVersionNumber {
        p_priv: P, api_set: u64, major: u32, minor: u32, patch: u32,
        rel_major: u32, rel_minor: u32, @ rel_patch: u32
    }
    DeviceGetNames { p_priv: P, device_index: usize, device_name: Name, @ chip_name: Name }

    D3D12LoadDriver { @ p_priv: P }
    D3D12DeviceGetDeviceIndex { p_priv: P, device: P, sli_index: usize, @ device_index: usize }
    D3D12IsGpuSupported {
        p_priv: P, device_index: usize, is_supported: Bool,
        gpu_architecture_support_level: u32, sli_support_level: u32, cmp_support_level: u32,
        wsl_support_level: u32, @ sku_support_level: u32
    }

    CounterDataImageOptions {
        counter_data_prefix: Bytes, counter_data_prefix_size: usize, max_num_ranges: u32,
        max_num_range_tree_nodes: u32, @ max_range_name_length: u32
    }
    CounterDataImageCalculateSize {
        p_priv: P, counter_data_image_options_size: usize,
        options: *const CounterDataImageOptions, @ counter_data_image_size: usize
    }
    CounterDataImageInitialize {
        p_priv: P, counter_data_image_options_size: usize,
        options: *const CounterDataImageOptions, counter_data_image_size: usize,
        @ counter_data_image: BytesMut
    }
    CounterDataImageCalculateScratchBufferSize {
        p_priv: P, counter_data_image_size: usize, counter_data_image: BytesMut,
        @ counter_data_scratch_buffer_size: usize
    }
    CounterDataImageInitializeScratchBuffer {
        p_priv: P, counter_data_image_size: usize, counter_data_image: BytesMut,
        counter_data_scratch_buffer_size: usize, @ counter_data_scratch_buffer: BytesMut
    }
    CalcTraceBufferSize {
        p_priv: P, max_ranges_per_pass: usize, avg_range_name_length: usize,
        @ trace_buffer_size: usize
    }
    QueueBeginSession {
        p_priv: P, command_queue: P, num_trace_buffers: usize, trace_buffer_size: usize,
        max_ranges_per_pass: usize, @ max_launches_per_pass: usize
    }
    QueueEndSession { p_priv: P, command_queue: P, timeout: u32, @ timeout_expired: Bool }
    QueueServicePendingGpuOperations {
        p_priv: P, command_queue: P, num_operations: u32, timeout: u32, @ timeout_expired: Bool
    }
    QueueSetConfig {
        p_priv: P, command_queue: P, config: Bytes, config_size: usize, min_nesting_level: u16,
        num_nesting_levels: u16, pass_index: usize, @ target_nesting_level: u16
    }
    QueueBeginPass { p_priv: P, @ command_queue: P }
    QueueEndPass {
        p_priv: P, command_queue: P, pass_index: usize, target_nesting_level: u16,
        @ all_passes_submitted: Bool
    }
    CommandListPushRange { p_priv: P, command_list: P, range_name: Name, @ range_name_length: usize }
    CommandListPopRange { p_priv: P, @ command_list: P }
    QueueDecodeCounters {
        p_priv: P, command_queue: P, counter_data_image_size: usize, counter_data_image: BytesMut,
        counter_data_scratch_buffer_size: usize, counter_data_scratch_buffer: BytesMut,
        num_ranges_dropped: usize, num_trace_bytes_dropped: usize, one_pass_collected: Bool,
        all_passes_collected: Bool, config_decoded: Bytes, @ pass_index_decoded: usize
    }
    QueueGetCounterAvailability {
        p_priv: P, command_queue: P, counter_availability_image_size: usize,
        @ counter_availability_image: BytesMut
    }

    D3D12RawCounterConfigCreate { p_priv: P, chip_name: Name, activity_kind: u32, @ raw_counter_config: P }
    D3D12MetricsEvaluatorCalculateScratchBufferSize {
        p_priv: P, chip_name: Name, scratch_buffer_size: usize, @ max_cached_metrics: usize
    }
    D3D12MetricsEvaluatorInitialize {
        p_priv: P, scratch_buffer: BytesMut, scratch_buffer_size: usize, chip_name: Name,
        counter_data_image: Bytes, counter_data_image_size: usize, metrics_evaluator: P,
        max_cached_metrics: usize, counter_availability_image: Bytes,
        @ counter_availability_image_size: usize
    }

    RawCounterConfigDestroy { p_priv: P, @ raw_counter_config: P }
    RawCounterConfigSetCounterAvailability { p_priv: P, raw_counter_config: P, @ counter_availability_image: Bytes }
    RawCounterConfigGetAllAvailableRawCounterDomains {
        p_priv: P, raw_counter_config: P, num_available_domains: usize, @ available_domains: *mut u32
    }
    RawCounterConfigBeginPassGroup { p_priv: P, raw_counter_config: P, num_domains: usize, @ domains: *const u32 }
    RawCounterConfigEndPassGroup { p_priv: P, raw_counter_config: P, num_domains: usize, @ domains: *const u32 }
    RawCounterConfigAddRawCounters {
        p_priv: P, raw_counter_config: P, raw_counter_request_struct_size: usize,
        num_raw_counter_requests: usize, @ raw_counter_requests: *const RawCounterRequest
    }
    RawCounterConfigGenerateConfigImage { p_priv: P, @ raw_counter_config: P }
    RawCounterConfigGetConfigImage {
        p_priv: P, raw_counter_config: P, bytes_allocated: usize, buffer: BytesMut, @ bytes_copied: usize
    }
    RawCounterConfigGetNumPasses { p_priv: P, raw_counter_config: P, @ num_passes: usize }

    CounterDataBuilderCreate { p_priv: P, counter_data_builder: P, @ chip_name: Name }
    CounterDataBuilderDestroy { p_priv: P, @ counter_data_builder: P }
    CounterDataBuilderAddRawCounters {
        p_priv: P, counter_data_builder: P, raw_counter_request_struct_size: usize,
        num_raw_counter_requests: usize, @ raw_counter_requests: *const RawCounterRequest
    }
    CounterDataBuilderGetCounterDataPrefix {
        p_priv: P, counter_data_builder: P, bytes_allocated: usize, buffer: BytesMut, @ bytes_copied: usize
    }

    MetricsEvaluatorDestroy { p_priv: P, @ metrics_evaluator: P }
    MetricsEvaluatorConvertMetricNameToMetricEvalRequest {
        p_priv: P, metrics_evaluator: P, metric_name: Name,
        metric_eval_request: *mut MetricEvalRequest, @ metric_eval_request_struct_size: usize
    }
    MetricsEvaluatorGetMetricRawDependencies {
        p_priv: P, metrics_evaluator: P, metric_eval_requests: *const MetricEvalRequest,
        num_metric_eval_requests: usize, metric_eval_request_struct_size: usize,
        metric_eval_request_stride_size: usize, raw_dependencies: *mut Name,
        num_raw_dependencies: usize, optional_raw_dependencies: *mut Name,
        @ num_optional_raw_dependencies: usize
    }
    MetricsEvaluatorSetDeviceAttributes {
        p_priv: P, metrics_evaluator: P, counter_data_image: Bytes, @ counter_data_image_size: usize
    }
    MetricsEvaluatorEvaluateToGpuValues {
        p_priv: P, metrics_evaluator: P, metric_eval_requests: *const MetricEvalRequest,
        num_metric_eval_requests: usize, metric_eval_request_struct_size: usize,
        metric_eval_request_stride_size: usize, counter_data_image: Bytes,
        counter_data_image_size: usize, range_index: usize, rsvd0050: Bool, @ metric_values: *mut f64
    }
    CounterDataGetNumRanges { p_priv: P, counter_data_image: Bytes, @ num_ranges: usize }
    CounterDataGetRangeDescriptions {
        p_priv: P, counter_data_image: Bytes, range_index: usize, num_descriptions: usize,
        @ descriptions: *mut Name
    }
}

/// The entry points, by their exported names.
macro_rules! api {
    ($($field:ident : $params:ident = $export:literal,)*) => {
        pub(crate) struct Api {
            $(pub(crate) $field: unsafe extern "C" fn(*mut $params) -> Status,)*
        }

        impl Api {
            /// The exports of the loaded `module`; the first one missing is named.
            pub(crate) fn resolve(module: usize) -> Result<Api, String> {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                Ok(Api {$(
                    $field: {
                        // SAFETY: a loaded module and a terminated name.
                        let f = unsafe { GetProcAddress(module as _, concat!($export, "\0").as_ptr()) }
                            .ok_or(concat!("no export ", $export))?;
                        // SAFETY: the export of this name has this signature
                        // (the header this file follows).
                        unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, unsafe extern "C" fn(*mut $params) -> Status>(f) }
                    },
                )*})
            }
        }
    };
}

api! {
    initialize_host: InitializeHost = "NVPW_InitializeHost",
    initialize_target: InitializeTarget = "NVPW_InitializeTarget",
    query_version_number: QueryVersionNumber = "NVPW_QueryVersionNumber",
    device_get_names: DeviceGetNames = "NVPW_Device_GetNames",
    d3d12_load_driver: D3D12LoadDriver = "NVPW_D3D12_LoadDriver",
    d3d12_device_get_device_index: D3D12DeviceGetDeviceIndex = "NVPW_D3D12_Device_GetDeviceIndex",
    d3d12_is_gpu_supported: D3D12IsGpuSupported = "NVPW_D3D12_Profiler_IsGpuSupported",
    counter_data_image_calculate_size: CounterDataImageCalculateSize = "NVPW_D3D12_Profiler_CounterDataImage_CalculateSize",
    counter_data_image_initialize: CounterDataImageInitialize = "NVPW_D3D12_Profiler_CounterDataImage_Initialize",
    counter_data_image_calculate_scratch_buffer_size: CounterDataImageCalculateScratchBufferSize = "NVPW_D3D12_Profiler_CounterDataImage_CalculateScratchBufferSize",
    counter_data_image_initialize_scratch_buffer: CounterDataImageInitializeScratchBuffer = "NVPW_D3D12_Profiler_CounterDataImage_InitializeScratchBuffer",
    calc_trace_buffer_size: CalcTraceBufferSize = "NVPW_D3D12_Profiler_CalcTraceBufferSize",
    queue_begin_session: QueueBeginSession = "NVPW_D3D12_Profiler_Queue_BeginSession",
    queue_end_session: QueueEndSession = "NVPW_D3D12_Profiler_Queue_EndSession",
    queue_service_pending_gpu_operations: QueueServicePendingGpuOperations = "NVPW_D3D12_Queue_ServicePendingGpuOperations",
    queue_set_config: QueueSetConfig = "NVPW_D3D12_Profiler_Queue_SetConfig",
    queue_begin_pass: QueueBeginPass = "NVPW_D3D12_Profiler_Queue_BeginPass",
    queue_end_pass: QueueEndPass = "NVPW_D3D12_Profiler_Queue_EndPass",
    command_list_push_range: CommandListPushRange = "NVPW_D3D12_Profiler_CommandList_PushRange",
    command_list_pop_range: CommandListPopRange = "NVPW_D3D12_Profiler_CommandList_PopRange",
    queue_decode_counters: QueueDecodeCounters = "NVPW_D3D12_Profiler_Queue_DecodeCounters",
    queue_get_counter_availability: QueueGetCounterAvailability = "NVPW_D3D12_Profiler_Queue_GetCounterAvailability",
    d3d12_raw_counter_config_create: D3D12RawCounterConfigCreate = "NVPW_D3D12_RawCounterConfig_Create",
    d3d12_metrics_evaluator_calculate_scratch_buffer_size: D3D12MetricsEvaluatorCalculateScratchBufferSize = "NVPW_D3D12_MetricsEvaluator_CalculateScratchBufferSize",
    d3d12_metrics_evaluator_initialize: D3D12MetricsEvaluatorInitialize = "NVPW_D3D12_MetricsEvaluator_Initialize",
    raw_counter_config_destroy: RawCounterConfigDestroy = "NVPW_RawCounterConfig_Destroy",
    raw_counter_config_set_counter_availability: RawCounterConfigSetCounterAvailability = "NVPW_RawCounterConfig_SetCounterAvailability",
    raw_counter_config_get_all_available_raw_counter_domains: RawCounterConfigGetAllAvailableRawCounterDomains = "NVPW_RawCounterConfig_GetAllAvailableRawCounterDomains",
    raw_counter_config_begin_pass_group: RawCounterConfigBeginPassGroup = "NVPW_RawCounterConfig_BeginPassGroup",
    raw_counter_config_end_pass_group: RawCounterConfigEndPassGroup = "NVPW_RawCounterConfig_EndPassGroup",
    raw_counter_config_add_raw_counters: RawCounterConfigAddRawCounters = "NVPW_RawCounterConfig_AddRawCounters",
    raw_counter_config_generate_config_image: RawCounterConfigGenerateConfigImage = "NVPW_RawCounterConfig_GenerateConfigImage",
    raw_counter_config_get_config_image: RawCounterConfigGetConfigImage = "NVPW_RawCounterConfig_GetConfigImage",
    raw_counter_config_get_num_passes: RawCounterConfigGetNumPasses = "NVPW_RawCounterConfig_GetNumPasses",
    counter_data_builder_create: CounterDataBuilderCreate = "NVPW_CounterDataBuilder_Create",
    counter_data_builder_destroy: CounterDataBuilderDestroy = "NVPW_CounterDataBuilder_Destroy",
    counter_data_builder_add_raw_counters: CounterDataBuilderAddRawCounters = "NVPW_CounterDataBuilder_AddRawCounters",
    counter_data_builder_get_counter_data_prefix: CounterDataBuilderGetCounterDataPrefix = "NVPW_CounterDataBuilder_GetCounterDataPrefix",
    metrics_evaluator_destroy: MetricsEvaluatorDestroy = "NVPW_MetricsEvaluator_Destroy",
    metrics_evaluator_convert_metric_name_to_metric_eval_request: MetricsEvaluatorConvertMetricNameToMetricEvalRequest = "NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest",
    metrics_evaluator_get_metric_raw_dependencies: MetricsEvaluatorGetMetricRawDependencies = "NVPW_MetricsEvaluator_GetMetricRawDependencies",
    metrics_evaluator_set_device_attributes: MetricsEvaluatorSetDeviceAttributes = "NVPW_MetricsEvaluator_SetDeviceAttributes",
    metrics_evaluator_evaluate_to_gpu_values: MetricsEvaluatorEvaluateToGpuValues = "NVPW_MetricsEvaluator_EvaluateToGpuValues",
    counter_data_get_num_ranges: CounterDataGetNumRanges = "NVPW_CounterData_GetNumRanges",
    counter_data_get_range_descriptions: CounterDataGetRangeDescriptions = "NVPW_CounterData_GetRangeDescriptions",
}

// SAFETY: plain function pointers into a module that is never unloaded.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each `*_STRUCT_SIZE` of the 2026.4.1 headers, as the C compiler
    /// works it out for x64 (`NVPA_STRUCT_SIZE(type, last)`, i.e. the
    /// offset of the last field plus its size, without tail padding).
    #[test]
    fn nvperf_ffi_struct_sizes_match_header_macros() {
        let sizes: &[(&str, usize, usize)] = &[
            ("NVPW_InitializeHost_Params", InitializeHost::SIZE, 16),
            ("NVPW_InitializeTarget_Params", InitializeTarget::SIZE, 16),
            ("NVPW_QueryVersionNumber_Params", QueryVersionNumber::SIZE, 48),
            ("NVPW_Device_GetNames_Params", DeviceGetNames::SIZE, 40),
            ("NVPW_D3D12_LoadDriver_Params", D3D12LoadDriver::SIZE, 16),
            ("NVPW_D3D12_Device_GetDeviceIndex_Params", D3D12DeviceGetDeviceIndex::SIZE, 40),
            ("NVPW_D3D12_Profiler_IsGpuSupported_Params", D3D12IsGpuSupported::SIZE, 48),
            ("NVPW_D3D12_Profiler_CounterDataImageOptions", CounterDataImageOptions::SIZE, 36),
            ("NVPW_D3D12_Profiler_CounterDataImage_CalculateSize_Params", CounterDataImageCalculateSize::SIZE, 40),
            ("NVPW_D3D12_Profiler_CounterDataImage_Initialize_Params", CounterDataImageInitialize::SIZE, 48),
            ("NVPW_D3D12_Profiler_CounterDataImage_CalculateScratchBufferSize_Params", CounterDataImageCalculateScratchBufferSize::SIZE, 40),
            ("NVPW_D3D12_Profiler_CounterDataImage_InitializeScratchBuffer_Params", CounterDataImageInitializeScratchBuffer::SIZE, 48),
            ("NVPW_D3D12_Profiler_CalcTraceBufferSize_Params", CalcTraceBufferSize::SIZE, 40),
            ("NVPW_D3D12_Profiler_Queue_BeginSession_Params", QueueBeginSession::SIZE, 56),
            ("NVPW_D3D12_Profiler_Queue_EndSession_Params", QueueEndSession::SIZE, 29),
            ("NVPW_D3D12_Queue_ServicePendingGpuOperations_Params", QueueServicePendingGpuOperations::SIZE, 33),
            ("NVPW_D3D12_Profiler_Queue_SetConfig_Params", QueueSetConfig::SIZE, 58),
            ("NVPW_D3D12_Profiler_Queue_BeginPass_Params", QueueBeginPass::SIZE, 24),
            ("NVPW_D3D12_Profiler_Queue_EndPass_Params", QueueEndPass::SIZE, 35),
            ("NVPW_D3D12_Profiler_CommandList_PushRange_Params", CommandListPushRange::SIZE, 40),
            ("NVPW_D3D12_Profiler_CommandList_PopRange_Params", CommandListPopRange::SIZE, 24),
            ("NVPW_D3D12_Profiler_Queue_DecodeCounters_Params", QueueDecodeCounters::SIZE, 96),
            ("NVPW_D3D12_Profiler_Queue_GetCounterAvailability_Params", QueueGetCounterAvailability::SIZE, 40),
            ("NVPW_D3D12_RawCounterConfig_Create_Params", D3D12RawCounterConfigCreate::SIZE, 40),
            ("NVPW_D3D12_MetricsEvaluator_CalculateScratchBufferSize_Params", D3D12MetricsEvaluatorCalculateScratchBufferSize::SIZE, 40),
            ("NVPW_D3D12_MetricsEvaluator_Initialize_Params", D3D12MetricsEvaluatorInitialize::SIZE, 88),
            ("NVPW_RawCounterConfig_Destroy_Params", RawCounterConfigDestroy::SIZE, 24),
            ("NVPW_RawCounterConfig_SetCounterAvailability_Params", RawCounterConfigSetCounterAvailability::SIZE, 32),
            ("NVPW_RawCounterConfig_GetAllAvailableRawCounterDomains_Params", RawCounterConfigGetAllAvailableRawCounterDomains::SIZE, 40),
            ("NVPW_RawCounterConfig_BeginPassGroup_Params", RawCounterConfigBeginPassGroup::SIZE, 40),
            ("NVPW_RawCounterConfig_EndPassGroup_Params", RawCounterConfigEndPassGroup::SIZE, 40),
            ("NVPW_RawCounterConfig_AddRawCounters_Params", RawCounterConfigAddRawCounters::SIZE, 48),
            ("NVPW_RawCounterConfig_GenerateConfigImage_Params", RawCounterConfigGenerateConfigImage::SIZE, 24),
            ("NVPW_RawCounterConfig_GetConfigImage_Params", RawCounterConfigGetConfigImage::SIZE, 48),
            ("NVPW_RawCounterConfig_GetNumPasses_Params", RawCounterConfigGetNumPasses::SIZE, 32),
            ("NVPW_CounterDataBuilder_Create_Params", CounterDataBuilderCreate::SIZE, 32),
            ("NVPW_CounterDataBuilder_Destroy_Params", CounterDataBuilderDestroy::SIZE, 24),
            ("NVPW_CounterDataBuilder_AddRawCounters_Params", CounterDataBuilderAddRawCounters::SIZE, 48),
            ("NVPW_CounterDataBuilder_GetCounterDataPrefix_Params", CounterDataBuilderGetCounterDataPrefix::SIZE, 48),
            ("NVPW_MetricsEvaluator_Destroy_Params", MetricsEvaluatorDestroy::SIZE, 24),
            ("NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest_Params", MetricsEvaluatorConvertMetricNameToMetricEvalRequest::SIZE, 48),
            ("NVPW_MetricsEvaluator_GetMetricRawDependencies_Params", MetricsEvaluatorGetMetricRawDependencies::SIZE, 88),
            ("NVPW_MetricsEvaluator_SetDeviceAttributes_Params", MetricsEvaluatorSetDeviceAttributes::SIZE, 40),
            ("NVPW_MetricsEvaluator_EvaluateToGpuValues_Params", MetricsEvaluatorEvaluateToGpuValues::SIZE, 96),
            ("NVPW_CounterData_GetNumRanges_Params", CounterDataGetNumRanges::SIZE, 32),
            ("NVPW_CounterData_GetRangeDescriptions_Params", CounterDataGetRangeDescriptions::SIZE, 48),
            ("NVPW_MetricEvalRequest_STRUCT_SIZE", MetricEvalRequest::SIZE, 12),
            ("NVPW_RAW_COUNTER_REQUEST_STRUCT_SIZE", RawCounterRequest::SIZE, 21),
        ];
        let wrong: Vec<String> = sizes
            .iter()
            .filter(|(_, ours, header)| ours != header)
            .map(|(name, ours, header)| format!("{name}: ours {ours}, header {header}"))
            .collect();
        assert!(wrong.is_empty(), "{wrong:#?}");
        // The array strides the evaluator is told are the full C sizes.
        assert_eq!(std::mem::size_of::<MetricEvalRequest>(), 16);
        assert_eq!(std::mem::size_of::<RawCounterRequest>(), 24);
        assert_eq!(std::mem::size_of::<CounterDataImageOptions>(), 40);
        assert_eq!(InitializeHost::new().struct_size, 16);
    }
}
