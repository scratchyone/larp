//! Streamline loader for the probe: the same exports larp's `slfg.rs` takes,
//! plus the Vulkan pieces (`slSetVulkanInfo`, `sl::VulkanInfo`, the
//! interposer's `vkGetInstanceProcAddr`/`vkGetDeviceProcAddr`).
#![allow(dead_code)]

use crate::sl_abi as abi;
use crate::json::Json;
use std::ffi::{CStr, c_char, c_void};
use std::path::Path;

pub const RENDER_API_D3D12: u32 = 1;
pub const RENDER_API_VULKAN: u32 = 2;

pub const QUEUE_BLOCK_PRESENTING: u32 = 0;
pub const QUEUE_BLOCK_NONE: u32 = 1;

/// `sl::VulkanInfo` (version 3, `sl_helpers_vk.h`).
pub const VULKAN_INFO: abi::StructType = abi::StructType {
    data1: 0x0eed_6fd5,
    data2: 0x82cd,
    data3: 0x43a9,
    data4: [0xbd, 0xb5, 0x47, 0xa5, 0xba, 0x2f, 0x45, 0xd6],
};

#[repr(C)]
pub struct VulkanInfo {
    pub base: abi::BaseStructure,
    pub device: u64,
    pub instance: u64,
    pub physical_device: u64,
    pub compute_queue_index: u32,
    pub compute_queue_family: u32,
    pub graphics_queue_index: u32,
    pub graphics_queue_family: u32,
    pub optical_flow_queue_index: u32,
    pub optical_flow_queue_family: u32,
    pub use_native_optical_flow_mode: bool,
    pub compute_queue_create_flags: u32,
    pub graphics_queue_create_flags: u32,
    pub optical_flow_queue_create_flags: u32,
}

pub type SlSetVulkanInfo = unsafe extern "C" fn(*const VulkanInfo) -> i32;

pub struct Sl {
    pub module: usize,
    pub init: abi::SlInit,
    pub shutdown: abi::SlShutdown,
    pub is_feature_supported: abi::SlIsFeatureSupported,
    pub set_tag_for_frame: abi::SlSetTagForFrame,
    pub get_feature_requirements: abi::SlGetFeatureRequirements,
    pub get_feature_version: abi::SlGetFeatureVersion,
    pub set_constants: abi::SlSetConstants,
    pub get_feature_function: abi::SlGetFeatureFunction,
    pub get_new_frame_token: abi::SlGetNewFrameToken,
    pub set_d3d_device: Option<abi::SlSetD3DDevice>,
    pub set_vulkan_info: Option<SlSetVulkanInfo>,
    pub upgrade_interface: abi::SlUpgradeInterface,
    pub get_native_interface: abi::SlGetNativeInterface,
    pub vk_get_instance_proc_addr: Option<usize>,
    pub vk_get_device_proc_addr: Option<usize>,
}

pub struct Features {
    pub dlssg_set_options: abi::SlDlssgSetOptions,
    pub dlssg_get_state: abi::SlDlssgGetState,
    pub reflex_set_options: abi::SlReflexSetOptions,
    pub reflex_sleep: abi::SlReflexSleep,
    pub reflex_get_state: abi::SlReflexGetState,
    pub pcl_set_marker: abi::SlPclSetMarker,
}

fn wide(p: &Path) -> Vec<u16> {
    let s = p.to_string_lossy();
    s.encode_utf16().chain(Some(0)).collect()
}

pub fn load(dir: &Path) -> Result<Sl, String> {
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW, LOAD_WITH_ALTERED_SEARCH_PATH};
    use windows::core::{PCSTR, PCWSTR};
    let path = dir.join("sl.interposer.dll");
    let w = wide(&path);
    let m = unsafe { LoadLibraryExW(PCWSTR(w.as_ptr()), None, LOAD_WITH_ALTERED_SEARCH_PATH) }
        .map_err(|e| format!("loading {}: {e}", path.display()))?;
    let get = |name: &CStr| unsafe { GetProcAddress(m, PCSTR(name.as_ptr().cast())) }.map(|f| f as usize);
    macro_rules! req {
        ($n:expr, $t:ty) => {
            unsafe { std::mem::transmute::<usize, $t>(get($n).ok_or(format!("sl.interposer has no {:?}", $n))?) }
        };
    }
    Ok(Sl {
        module: m.0 as usize,
        init: req!(c"slInit", abi::SlInit),
        shutdown: req!(c"slShutdown", abi::SlShutdown),
        is_feature_supported: req!(c"slIsFeatureSupported", abi::SlIsFeatureSupported),
        set_tag_for_frame: req!(c"slSetTagForFrame", abi::SlSetTagForFrame),
        get_feature_requirements: req!(c"slGetFeatureRequirements", abi::SlGetFeatureRequirements),
        get_feature_version: req!(c"slGetFeatureVersion", abi::SlGetFeatureVersion),
        set_constants: req!(c"slSetConstants", abi::SlSetConstants),
        get_feature_function: req!(c"slGetFeatureFunction", abi::SlGetFeatureFunction),
        get_new_frame_token: req!(c"slGetNewFrameToken", abi::SlGetNewFrameToken),
        upgrade_interface: req!(c"slUpgradeInterface", abi::SlUpgradeInterface),
        get_native_interface: req!(c"slGetNativeInterface", abi::SlGetNativeInterface),
        set_d3d_device: get(c"slSetD3DDevice").map(|f| unsafe { std::mem::transmute::<usize, abi::SlSetD3DDevice>(f) }),
        set_vulkan_info: get(c"slSetVulkanInfo").map(|f| unsafe { std::mem::transmute::<usize, SlSetVulkanInfo>(f) }),
        vk_get_instance_proc_addr: get(c"vkGetInstanceProcAddr"),
        vk_get_device_proc_addr: get(c"vkGetDeviceProcAddr"),
    })
}

unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    if kind >= abi::LOG_WARN {
        crate::log::line(&format!("[sl {}] {text}", if kind == abi::LOG_ERROR { "error" } else { "warn" }));
    } else if crate::log::verbose() {
        crate::log::line(&format!("[sl] {text}"));
    }
}

/// slInit for `render_api` with DLSS-G, Reflex and PCL, flags as larp sets
/// them (manual hooking, no OTA, no CL state tracking, frame-based tags).
pub fn init(sl: &Sl, dirs: &[&Path], render_api: u32, log_dir: Option<&Path>) -> Result<(), String> {
    let wide_dirs: Vec<Vec<u16>> = dirs.iter().map(|p| wide(p)).collect();
    let paths: Vec<*const u16> = wide_dirs.iter().map(|w| w.as_ptr()).collect();
    let log_wide = log_dir.map(wide);
    let features = [abi::FEATURE_DLSS_G, abi::FEATURE_REFLEX, abi::FEATURE_PCL];
    let mut flags = abi::DISABLE_CL_STATE_TRACKING | abi::DISABLE_DEBUG_TEXT | abi::USE_MANUAL_HOOKING | abi::USE_FRAME_BASED_RESOURCE_TAGGING;
    if render_api == RENDER_API_D3D12 {
        flags |= abi::USE_DXGI_FACTORY_PROXY;
    }
    let prefs = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if log_dir.is_some() { abi::LOG_VERBOSE } else { abi::LOG_DEFAULT },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: paths.len() as u32,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        flags,
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: abi::ENGINE_CUSTOM,
        engine_version: c"1.0".as_ptr(),
        project_id: c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10".as_ptr(),
        render_api,
    };
    let code = unsafe { (sl.init)(&prefs, abi::SDK_VERSION) };
    if code != 0 {
        return Err(format!("slInit: {} ({code})", abi::result_name(code)));
    }
    Ok(())
}

fn strings(n: u32, p: *const *const c_char) -> Vec<String> {
    if p.is_null() {
        return Vec::new();
    }
    (0..n as usize)
        .map(|i| unsafe { CStr::from_ptr(*p.add(i)) }.to_string_lossy().into_owned())
        .collect()
}

pub struct Requirements {
    pub flags: u32,
    pub instance_exts: Vec<String>,
    pub device_exts: Vec<String>,
    pub features12: Vec<String>,
    pub features13: Vec<String>,
    pub graphics_queues: u32,
    pub compute_queues: u32,
    pub optical_flow_queues: u32,
    pub driver_required: String,
    pub driver_detected: String,
    pub os_required: String,
}

pub fn requirements(sl: &Sl, feature: u32) -> Result<Requirements, String> {
    let mut r: abi::FeatureRequirements = unsafe { std::mem::zeroed() };
    r.base = abi::BaseStructure::new(abi::FEATURE_REQUIREMENTS, 2);
    let code = unsafe { (sl.get_feature_requirements)(feature, &mut r) };
    if code != 0 {
        return Err(format!("slGetFeatureRequirements({feature}): {} ({code})", abi::result_name(code)));
    }
    Ok(Requirements {
        flags: r.flags,
        instance_exts: strings(r.vk_num_instance_extensions, r.vk_instance_extensions),
        device_exts: strings(r.vk_num_device_extensions, r.vk_device_extensions),
        features12: strings(r.vk_num_features12, r.vk_features12),
        features13: strings(r.vk_num_features13, r.vk_features13),
        graphics_queues: r.vk_num_graphics_queues_required,
        compute_queues: r.vk_num_compute_queues_required,
        optical_flow_queues: r.vk_num_optical_flow_queues_required,
        driver_required: r.driver_version_required.to_string(),
        driver_detected: r.driver_version_detected.to_string(),
        os_required: r.os_version_required.to_string(),
    })
}

impl Requirements {
    pub fn json(&self) -> Json {
        Json::obj()
            .set("flags", Json::from(format!("0x{:x}", self.flags)))
            .set("vulkan_supported", Json::from(self.flags & (1 << 2) != 0))
            .set("d3d12_supported", Json::from(self.flags & (1 << 1) != 0))
            .set("vsync_off_required", Json::from(self.flags & (1 << 3) != 0))
            .set("hws_required", Json::from(self.flags & (1 << 4) != 0))
            .set("instance_extensions", Json::strs(&self.instance_exts))
            .set("device_extensions", Json::strs(&self.device_exts))
            .set("features12", Json::strs(&self.features12))
            .set("features13", Json::strs(&self.features13))
            .set("graphics_queues", Json::from(self.graphics_queues as f64))
            .set("compute_queues", Json::from(self.compute_queues as f64))
            .set("optical_flow_queues", Json::from(self.optical_flow_queues as f64))
            .set("driver_required", Json::from(self.driver_required.clone()))
            .set("driver_detected", Json::from(self.driver_detected.clone()))
            .set("os_required", Json::from(self.os_required.clone()))
    }
}

pub fn version(sl: &Sl, feature: u32) -> String {
    let mut v = abi::FeatureVersion {
        base: abi::BaseStructure::new(abi::FEATURE_VERSION, 1),
        version_sl: abi::Version::default(),
        version_ngx: abi::Version::default(),
    };
    let code = unsafe { (sl.get_feature_version)(feature, &mut v) };
    if code != 0 {
        return format!("? ({})", abi::result_name(code));
    }
    format!("sl {} ngx {}", v.version_sl, v.version_ngx)
}

pub fn supported_vk(sl: &Sl, feature: u32, physical_device: u64) -> i32 {
    let info = abi::AdapterInfo {
        base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
        device_luid: std::ptr::null(),
        device_luid_size: 0,
        vk_physical_device: physical_device as *mut c_void,
    };
    unsafe { (sl.is_feature_supported)(feature, &info) }
}

pub fn supported_luid(sl: &Sl, feature: u32, luid: &[u8; 8]) -> i32 {
    let info = abi::AdapterInfo {
        base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
        device_luid: luid.as_ptr(),
        device_luid_size: 8,
        vk_physical_device: std::ptr::null_mut(),
    };
    unsafe { (sl.is_feature_supported)(feature, &info) }
}

pub fn features(sl: &Sl) -> Result<Features, String> {
    macro_rules! f {
        ($feat:expr, $n:expr, $t:ty) => {{
            let mut p = std::ptr::null_mut();
            let code = unsafe { (sl.get_feature_function)($feat, $n.as_ptr(), &mut p) };
            if code != 0 || p.is_null() {
                return Err(format!("slGetFeatureFunction {:?}: {} ({code})", $n, abi::result_name(code)));
            }
            unsafe { std::mem::transmute::<*mut c_void, $t>(p) }
        }};
    }
    Ok(Features {
        dlssg_set_options: f!(abi::FEATURE_DLSS_G, c"slDLSSGSetOptions", abi::SlDlssgSetOptions),
        dlssg_get_state: f!(abi::FEATURE_DLSS_G, c"slDLSSGGetState", abi::SlDlssgGetState),
        reflex_set_options: f!(abi::FEATURE_REFLEX, c"slReflexSetOptions", abi::SlReflexSetOptions),
        reflex_sleep: f!(abi::FEATURE_REFLEX, c"slReflexSleep", abi::SlReflexSleep),
        reflex_get_state: f!(abi::FEATURE_REFLEX, c"slReflexGetState", abi::SlReflexGetState),
        pcl_set_marker: f!(abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker),
    })
}

pub fn frame_token(sl: &Sl, index: u32) -> *mut abi::FrameToken {
    let mut t = std::ptr::null_mut();
    let code = unsafe { (sl.get_new_frame_token)(&mut t, &index) };
    if code != 0 { std::ptr::null_mut() } else { t }
}

pub fn reflex_options(f: &Features, mode: u32, frame_limit_us: u32) -> i32 {
    let o = abi::ReflexOptions {
        base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
        mode,
        frame_limit_us,
        use_markers_to_optimize: true,
        virtual_key: 0,
        id_thread: 0,
    };
    unsafe { (f.reflex_set_options)(&o) }
}

/// Reflex latency report summary: (frames, median sim-start -> gpu-render-end
/// us, median present-start -> present-end us, low latency available).
pub fn reflex_summary(f: &Features) -> Json {
    let mut st: Box<abi::ReflexState> = Box::default();
    let code = unsafe { (f.reflex_get_state)(&mut *st) };
    if code != 0 {
        return Json::obj().set("error", Json::from(abi::result_name(code).to_string()));
    }
    let mut lat = Vec::new();
    let mut gpu = Vec::new();
    for r in st.frame_report.iter() {
        if r.frame_id != 0 && r.gpu_render_end_time > r.sim_start_time && r.sim_start_time != 0 {
            lat.push((r.gpu_render_end_time - r.sim_start_time) as f64 / 1000.0);
        }
        if r.gpu_render_end_time > r.gpu_render_start_time && r.gpu_render_start_time != 0 {
            gpu.push((r.gpu_render_end_time - r.gpu_render_start_time) as f64 / 1000.0);
        }
    }
    Json::obj()
        .set("low_latency_available", Json::from(st.low_latency_available))
        .set("latency_report_available", Json::from(st.latency_report_available))
        .set("flash_indicator_driver_controlled", Json::from(st.flash_indicator_driver_controlled))
        .set("reports", Json::from(lat.len() as f64))
        .set("sim_start_to_gpu_end_ms", crate::stats::summary(&mut lat))
        .set("gpu_render_ms", crate::stats::summary(&mut gpu))
}

