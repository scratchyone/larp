//! NGX (DLSS SR / RR) through the driver's core `_nvngx.dll`, called by
//! function pointer exactly as larp's `crates/larp-gpu/src/dlss.rs` does for
//! D3D12, plus the core's Vulkan exports (names and signatures as the core
//! exports them; OptiScaler's `NVNGX_Proxy.h` lists the same).
#![allow(dead_code)]

use std::ffi::{CStr, c_void};

pub const FEATURE_SUPER_SAMPLING: i32 = 1;
pub const FEATURE_SUPER_SAMPLING_DENOISING: i32 = 13;

pub const DLSS_IS_HDR: i32 = 1 << 0;
pub const DLSS_MV_LOW_RES: i32 = 1 << 1;
pub const DLSS_MV_JITTERED: i32 = 1 << 2;
pub const DLSS_DEPTH_INVERTED: i32 = 1 << 3;
pub const DLSS_AUTO_EXPOSURE: i32 = 1 << 6;

pub const PRESET_E: u32 = 5;
pub const PRESET_M: u32 = 13;

pub const VERSION_API: u32 = 0x0000015;

#[repr(C)]
pub struct Params {
    vtable: *const usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    set_u32: usize,
    set_i32: usize,
    set_f32: usize,
    set_d3d12: usize,
    set_pointer: usize,
    get_u32: usize,
    get_i32: usize,
    get_f32: usize,
    pub name: &'static str,
}

const LAYOUTS: [Layout; 2] = [
    Layout { set_u32: 4, set_i32: 3, set_f32: 6, set_d3d12: 1, set_pointer: 0, get_u32: 12, get_i32: 11, get_f32: 14, name: "overloads in reverse order" },
    Layout { set_u32: 3, set_i32: 4, set_f32: 1, set_d3d12: 6, set_pointer: 7, get_u32: 11, get_i32: 12, get_f32: 9, name: "overloads in declared order" },
];

#[derive(Clone, Copy)]
pub struct Map {
    pub params: *mut Params,
    pub layout: Layout,
}

impl Map {
    fn slot(&self, index: usize) -> usize {
        unsafe { (*self.params).vtable.add(index).read() }
    }
    pub fn set_u32(&self, name: &CStr, value: u32) {
        let f: unsafe extern "C" fn(*mut Params, *const u8, u32) = unsafe { std::mem::transmute(self.slot(self.layout.set_u32)) };
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }
    pub fn set_i32(&self, name: &CStr, value: i32) {
        let f: unsafe extern "C" fn(*mut Params, *const u8, i32) = unsafe { std::mem::transmute(self.slot(self.layout.set_i32)) };
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }
    pub fn set_f32(&self, name: &CStr, value: f32) {
        let f: unsafe extern "C" fn(*mut Params, *const u8, f32) = unsafe { std::mem::transmute(self.slot(self.layout.set_f32)) };
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }
    /// `Set(name, ID3D12Resource*)`.
    pub fn set_d3d12(&self, name: &CStr, value: *mut c_void) {
        let f: unsafe extern "C" fn(*mut Params, *const u8, *mut c_void) = unsafe { std::mem::transmute(self.slot(self.layout.set_d3d12)) };
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }
    /// `Set(name, void*)`: matrices, and on Vulkan every resource
    /// (`NVSDK_NGX_Resource_VK*`, `NVSDK_NGX_Parameter_SetVoidPointer`).
    pub fn set_pointer(&self, name: &CStr, value: *const c_void) {
        let f: unsafe extern "C" fn(*mut Params, *const u8, *const c_void) = unsafe { std::mem::transmute(self.slot(self.layout.set_pointer)) };
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }
    fn get(&self, index: usize, name: &CStr) -> Option<u64> {
        let mut out = 0u64;
        let f: unsafe extern "C" fn(*const Params, *const u8, *mut u64) -> u32 = unsafe { std::mem::transmute(self.slot(index)) };
        let r = unsafe { f(self.params, name.as_ptr().cast(), &mut out) };
        succeeded(r).then_some(out)
    }
    pub fn get_i32(&self, name: &CStr) -> Option<i32> {
        self.get(self.layout.get_i32, name).map(|v| v as u32 as i32)
    }
    pub fn get_u32(&self, name: &CStr) -> Option<u32> {
        self.get(self.layout.get_u32, name).map(|v| v as u32)
    }
}

pub fn succeeded(r: u32) -> bool {
    r & 0xFFF0_0000 != 0xBAD0_0000
}

pub fn result_text(r: u32) -> String {
    let name = match r {
        0x1 => "Success",
        0xBAD00000 => "Fail",
        0xBAD00001 => "FeatureNotSupported",
        0xBAD00002 => "PlatformError",
        0xBAD00003 => "FeatureAlreadyExists",
        0xBAD00004 => "FeatureNotFound",
        0xBAD00005 => "InvalidParameter",
        0xBAD00006 => "ScratchBufferTooSmall",
        0xBAD00007 => "NotInitialized",
        0xBAD00008 => "UnsupportedInputFormat",
        0xBAD00009 => "RWFlagMissing",
        0xBAD0000A => "MissingInput",
        0xBAD0000B => "UnableToInitializeFeature",
        0xBAD0000C => "OutOfDate",
        0xBAD0000D => "OutOfGPUMemory",
        0xBAD0000E => "UnsupportedFormat",
        0xBAD0000F => "UnableToWriteToAppDataPath",
        0xBAD00010 => "UnsupportedParameter",
        0xBAD00011 => "Denied",
        0xBAD00012 => "NotImplemented",
        _ => "?",
    };
    format!("0x{r:08x} ({name})")
}

#[repr(C)]
pub struct CommonInfo {
    pub paths: *const *const u16,
    pub path_count: u32,
    pub internal: *mut c_void,
    pub log: Option<unsafe extern "C" fn(*const u8, u32, i32)>,
    pub log_level: u32,
    pub other_sinks_off: bool,
}

pub type GetParams = unsafe extern "C" fn(*mut *mut Params) -> u32;
pub type DestroyParams = unsafe extern "C" fn(*mut Params) -> u32;
pub type ReleaseFeature = unsafe extern "C" fn(*mut c_void) -> u32;
/// D3D12 and Vulkan share these shapes: (command list / command buffer, ...).
pub type CreateFeature = unsafe extern "C" fn(*mut c_void, i32, *mut Params, *mut *mut c_void) -> u32;
pub type EvaluateFeature = unsafe extern "C" fn(*mut c_void, *const c_void, *const Params, *const c_void) -> u32;

pub type D3d12InitProjectId =
    unsafe extern "C" fn(*const u8, i32, *const u8, *const u16, *mut c_void, u32, *const CommonInfo) -> u32;
pub type VkInitProjectId = unsafe extern "C" fn(
    *const u8,
    i32,
    *const u8,
    *const u16,
    u64, // VkInstance
    u64, // VkPhysicalDevice
    u64, // VkDevice
    *const c_void,
    *const c_void,
    u32,
    *const CommonInfo,
) -> u32;
pub type VkRequiredExtensions =
    unsafe extern "C" fn(*mut u32, *mut *const *const i8, *mut u32, *mut *const *const i8) -> u32;

pub struct Core {
    pub module: usize,
    pub path: String,
}

#[cfg(windows)]
pub fn load_core() -> Result<Core, String> {
    use windows::Win32::System::LibraryLoader::LoadLibraryW;
    use windows::core::PCWSTR;
    let mut tried = Vec::new();
    let named = core_folders().into_iter().map(|f| format!(r"{}\_nvngx.dll", f.trim_end_matches('\\')));
    for path in named.chain(["_nvngx.dll".to_owned(), "nvngx.dll".to_owned()]) {
        let w = wide(&path);
        if let Ok(m) = unsafe { LoadLibraryW(PCWSTR(w.as_ptr())) } {
            return Ok(Core { module: m.0 as usize, path });
        }
        tried.push(path);
    }
    Err(format!("no NGX core ({})", tried.join(", ")))
}

#[cfg(windows)]
fn core_folders() -> Vec<String> {
    use windows::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    use windows::core::PCWSTR;
    let mut out = Vec::new();
    for (key, value) in [
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\Parameters\NGXCore", "NGXPath"),
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\NGXCore", "NGXPath"),
        (r"SOFTWARE\NVIDIA Corporation\Global\NGXCore", "FullPath"),
    ] {
        let k = wide(key);
        let v = wide(value);
        let mut buf = vec![0u16; 1024];
        let mut bytes = (buf.len() * 2) as u32;
        let r = unsafe {
            RegGetValueW(HKEY_LOCAL_MACHINE, PCWSTR(k.as_ptr()), PCWSTR(v.as_ptr()), RRF_RT_REG_SZ, None, Some(buf.as_mut_ptr().cast()), Some(&mut bytes))
        };
        if r.is_ok() {
            let n = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            out.push(String::from_utf16_lossy(&buf[..n]));
        }
    }
    out
}

#[cfg(windows)]
pub fn export(module: usize, name: &CStr) -> Option<usize> {
    use windows::Win32::Foundation::HMODULE;
    use windows::Win32::System::LibraryLoader::GetProcAddress;
    use windows::core::PCSTR;
    unsafe { GetProcAddress(HMODULE(module as _), PCSTR(name.as_ptr().cast())) }.map(|f| f as usize)
}

pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

/// Which `Set`/`Get` table layout the core has (larp's `dlss::probe`).
pub fn probe(allocate: GetParams, destroy: DestroyParams) -> Option<Layout> {
    for layout in LAYOUTS {
        let mut params = std::ptr::null_mut();
        if !succeeded(unsafe { allocate(&mut params) }) || params.is_null() {
            return None;
        }
        let map = Map { params, layout };
        map.set_u32(c"larp.probe.u32", 0x1234_5678);
        map.set_f32(c"larp.probe.f32", 2.5);
        let whole = map.get_u32(c"larp.probe.u32") == Some(0x1234_5678)
            && map.get(layout.get_f32, c"larp.probe.f32").map(|v| v as u32) == Some(2.5f32.to_bits());
        unsafe { destroy(params) };
        if whole {
            return Some(layout);
        }
    }
    None
}

/// The create-time parameters larp sets (`dlss.rs` create), for SR (preset
/// for every mode) or RR (preset for every mode, denoise mode 1, HW depth).
pub fn set_create(map: &Map, render: [u32; 2], output: [u32; 2], flags: i32, rr: Option<bool>, preset: u32) {
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", render[0]);
    map.set_u32(c"Height", render[1]);
    map.set_u32(c"OutWidth", output[0]);
    map.set_u32(c"OutHeight", output[1]);
    map.set_i32(c"PerfQualityValue", 0); // MaxPerf: 1080p -> 4K
    map.set_i32(c"DLSS.Feature.Create.Flags", flags);
    map.set_i32(c"DLSS.Enable.Output.Subrects", 0);
    map.set_i32(c"FreeMemOnReleaseFeature", 1);
    if let Some(packed) = rr {
        map.set_i32(c"DLSS.Denoise.Mode", 1);
        map.set_i32(c"DLSS.Roughness.Mode", i32::from(packed));
        map.set_i32(c"DLSS.Use.HW.Depth", 1);
        for hint in [
            c"RayReconstruction.Hint.Render.Preset.DLAA",
            c"RayReconstruction.Hint.Render.Preset.Quality",
            c"RayReconstruction.Hint.Render.Preset.Balanced",
            c"RayReconstruction.Hint.Render.Preset.Performance",
            c"RayReconstruction.Hint.Render.Preset.UltraPerformance",
            c"RayReconstruction.Hint.Render.Preset.UltraQuality",
        ] {
            map.set_u32(hint, preset);
        }
    } else {
        for hint in [
            c"DLSS.Hint.Render.Preset.DLAA",
            c"DLSS.Hint.Render.Preset.Quality",
            c"DLSS.Hint.Render.Preset.Balanced",
            c"DLSS.Hint.Render.Preset.Performance",
            c"DLSS.Hint.Render.Preset.UltraPerformance",
            c"DLSS.Hint.Render.Preset.UltraQuality",
        ] {
            map.set_u32(hint, preset);
        }
    }
}

/// The evaluate-time scalars larp sets (`dlss.rs` `set_eval_common`).
pub fn set_eval_scalars(map: &Map, jitter: [f32; 2], scale: [f32; 2], render: [u32; 2], frame_ms: f32, reset: bool) {
    map.set_f32(c"Jitter.Offset.X", jitter[0]);
    map.set_f32(c"Jitter.Offset.Y", jitter[1]);
    map.set_f32(c"MV.Scale.X", scale[0]);
    map.set_f32(c"MV.Scale.Y", scale[1]);
    map.set_i32(c"Reset", i32::from(reset));
    map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render[0]);
    map.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render[1]);
    map.set_f32(c"DLSS.Pre.Exposure", 1.0);
    map.set_f32(c"DLSS.Exposure.Scale", 1.0);
    map.set_f32(c"FrameTimeDeltaInMsec", frame_ms);
    map.set_f32(c"Sharpness", 0.0);
}
