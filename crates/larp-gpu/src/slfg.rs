//! DLSS Frame Generation and Reflex through NVIDIA Streamline: the second
//! frame generation backend, ported from Darner (`darner-gpu::streamline`,
//! its Linux/NVIDIA fork "ultimate"), where it is the path that shows
//! generated frames under Proton.
//!
//! `LARP_FG_BACKEND` picks the backend of DLSS frame generation:
//!
//! - `streamline` (opt-in, never the default): Streamline's `sl.interposer.dll`
//!   and its plugins (`sl.dlss_g.dll`, `sl.reflex.dll`, `sl.pcl.dll`,
//!   `sl.common.dll`, `nvngx_dlssg.dll`) are loaded from a folder
//!   ([`dir`]) when the host device is made; the direct queue is made through
//!   Streamline's device proxy and the swap chain through its DXGI factory
//!   proxy, so the swap chain is Streamline's and DLSS-G generates and paces
//!   the frames itself at each of our presents. Every present is tagged with
//!   the copies of the frame's depth and motion vectors that
//!   [`crate::dlssfg`] takes at the title's upscaler dispatch, and with
//!   constants made from the same camera. Reflex's sleep and PCL markers
//!   ([`crate::reflex`]) go through Streamline (DLSS-G needs them).
//! - `ngx` (the default, on Windows and under Wine alike): larp's own path, NGX's frame generation
//!   evaluated by the layer and paced by its own thread ([`crate::dlssfg`]).
//!
//! `LARP_STREAMLINE_DIR` names the folder; without it the first of
//! `<exe>\streamline` and `<exe>\dlss` that
//! holds `sl.interposer.dll`. `LARP_STREAMLINE_VERIFY=0` skips the
//! signature check of the interposer. `LARP_STREAMLINE_LOG=<folder>`:
//! Streamline's own verbose log there. `LARP_SL_BUFFERS` (2..8, default 4):
//! back buffers of the swap chain while Streamline owns it.
//!
//! How many frames are generated follows the layer's frame generation
//! setting (its menu: 2x to 6x), within what DLSS-G says this card gives.
//! Anything missing leaves our plain present as it was, with a warning.
//!
//! With MFG Unlocker asked for (`LARP_MFG_UNLOCKER`), `LARP_FG_BACKEND` not
//! set and Streamline's files found ([`find_runtime`]), `larp run` picks
//! this backend itself ([`prefer`]): the unlocker lets DLSS frame generation
//! through only once Streamline has started (`slInit`, `slSetD3DDevice`),
//! and refuses every creation on the `ngx` path (`0xBAD00001`).
//!
//! Without `LARP_FG_BACKEND=streamline` (or that pick) nothing of this module runs:
//! [`init`] is not called, nothing is loaded, and every hook in
//! `crate::host`, `crate::dlssfg` and `crate::reflex` sees it as off.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod abi;

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

const INTERPOSER: &str = "sl.interposer.dll";
/// The project id NGX is given (engine "custom", no NVIDIA application id).
const PROJECT_ID: &CStr = c"4e1b7a3c-52d9-4f60-8c2e-91a7d3b5f04c";
const ENGINE_VERSION: &CStr = c"larp 0.1";
/// Frame generation wants viewport 0.
const VIEWPORT_FG: u32 = 0;
/// `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`: the state of rest of
/// the input copies of `crate::dlssfg`.
const INPUT_STATE: u32 = 0x40;

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

/// Whether DLSS frame generation goes through Streamline: only with
/// `LARP_FG_BACKEND=streamline` (or `sl`), or when `larp run` picked it for
/// MFG Unlocker ([`prefer`]). Else larp's own NGX path, on Windows and
/// under Wine alike.
pub fn backend_streamline() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = asks_streamline(larp_core::switch::var_os("LARP_FG_BACKEND").as_deref());
        if on {
            tracing::info!("frame generation: Streamline backend asked for (LARP_FG_BACKEND=streamline)");
        }
        on || PREFERRED.load(Acquire)
    })
}

/// `LARP_FG_BACKEND` names Streamline (`streamline` or `sl`), as
/// [`larp_core::switch::word`] reads it.
fn asks_streamline(value: Option<&std::ffi::OsStr>) -> bool {
    let backends = ["ngx", "streamline", "sl"];
    let backend = larp_core::switch::word_in("LARP_FG_BACKEND", value, &backends);
    matches!(backend, Some("streamline" | "sl"))
}

/// [`prefer`] was called.
static PREFERRED: AtomicBool = AtomicBool::new(false);

/// Picks the Streamline backend without `LARP_FG_BACKEND`: `larp run` does
/// when MFG Unlocker is asked for, the variable is not set and
/// [`find_runtime`] found Streamline (the unlocker lets DLSS frame
/// generation through only after Streamline's start). Call before the host
/// device is made; later it changes nothing.
pub fn prefer() {
    PREFERRED.store(true, Release);
}

struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this owns the reference LoadLibraryExW took.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

// SAFETY: a module handle.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

struct Sl {
    _library: Library,
    init: abi::SlInit,
    is_feature_supported: abi::SlIsFeatureSupported,
    set_tag_for_frame: abi::SlSetTagForFrame,
    get_feature_requirements: abi::SlGetFeatureRequirements,
    get_feature_version: abi::SlGetFeatureVersion,
    upgrade_interface: abi::SlUpgradeInterface,
    set_constants: abi::SlSetConstants,
    get_native_interface: abi::SlGetNativeInterface,
    get_feature_function: abi::SlGetFeatureFunction,
    get_new_frame_token: abi::SlGetNewFrameToken,
    set_d3d_device: abi::SlSetD3DDevice,
}

static SL: OnceLock<Sl> = OnceLock::new();

#[derive(Default)]
struct Functions {
    dlssg_set_options: Option<abi::SlDlssgSetOptions>,
    dlssg_get_state: Option<abi::SlDlssgGetState>,
    reflex_set_options: Option<abi::SlReflexSetOptions>,
    reflex_sleep: Option<abi::SlReflexSleep>,
    pcl_set_marker: Option<abi::SlPclSetMarker>,
}

static FUNCTIONS: OnceLock<Functions> = OnceLock::new();
/// slInit said DLSS-G and Reflex are supported on this adapter.
static SUPPORTED: AtomicBool = AtomicBool::new(false);
/// The device was handed over and the functions found.
static FG_READY: AtomicBool = AtomicBool::new(false);
static REFLEX_READY: AtomicBool = AtomicBool::new(false);
/// Our swap chain is Streamline's proxy.
static SWAP_CHAIN_PROXIED: AtomicBool = AtomicBool::new(false);
/// Why Streamline is not in, for the menu's status.
static WHY_NOT: OnceLock<String> = OnceLock::new();
/// The card Streamline's support was checked on ([`default_adapter`]).
static CHECKED_ON: OnceLock<windows::Win32::Foundation::LUID> = OnceLock::new();

struct Proxies {
    _device: ID3D12Device,
    queue: ID3D12CommandQueue,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Proxies {}
// SAFETY: as above.
unsafe impl Sync for Proxies {}

static PROXIES: OnceLock<Proxies> = OnceLock::new();

/// Frame generation through Streamline can run: device and swap chain are
/// its proxies.
pub(crate) fn live() -> bool {
    FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire)
}

/// The device was handed to Streamline for frame generation (its swap chain
/// is made through it when the presenter is made).
pub(crate) fn ready() -> bool {
    FG_READY.load(Acquire)
}

/// Reflex goes through Streamline ([`crate::reflex`]).
pub(crate) fn reflex_ready() -> bool {
    REFLEX_READY.load(Acquire)
}

/// The back buffers of a swap chain Streamline owns.
pub(crate) fn buffers() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        larp_core::switch::var("LARP_SL_BUFFERS").ok().and_then(|v| v.trim().parse::<u32>().ok()).filter(|n| (2..=8).contains(n)).unwrap_or(4)
    })
}

/// The folder Streamline is loaded from: `LARP_STREAMLINE_DIR`, else the
/// first of the usual places that holds the interposer.
pub fn dir() -> Option<PathBuf> {
    if let Some(v) = larp_core::config::env_path("LARP_STREAMLINE_DIR") {
        return Some(v);
    }
    usual_dirs().into_iter().find(|d| d.join(INTERPOSER).is_file())
}

/// The usual places of Streamline's folder, in the order they are tried.
fn usual_dirs() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(exe_dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        candidates.push(exe_dir.join("streamline"));
        candidates.push(exe_dir.join("dlss"));
    }
    if let Some(dlss) = larp_core::config::env_path("LARP_DLSS_PATH") {
        candidates.push(dlss);
    }
    candidates
}

/// What Streamline loads from its folder for frame generation, besides the
/// interposer: the plugins of the features [`init`] asks for.
const PLUGINS: [&str; 4] = ["sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll"];

/// A file of Streamline's that is not there, and the folders it was looked
/// for in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingFile {
    pub file: &'static str,
    pub searched: Vec<PathBuf>,
}

/// The folder [`dir`] gives if the interposer and every plugin of frame
/// generation are in it, else the first file missing. Nothing is loaded or
/// verified here: [`init`] does both.
pub fn find_runtime() -> Result<PathBuf, MissingFile> {
    let Some(dir) = dir().filter(|d| d.join(INTERPOSER).is_file()) else {
        let searched = match larp_core::config::env_path("LARP_STREAMLINE_DIR") {
            Some(v) => vec![v],
            None => usual_dirs(),
        };
        return Err(MissingFile { file: INTERPOSER, searched });
    };
    match PLUGINS.iter().find(|file| !dir.join(file).is_file()) {
        Some(&file) => Err(MissingFile { file, searched: vec![dir] }),
        None => Ok(dir),
    }
}

/// Loads Streamline and asks for DLSS-G, Reflex and PCL; call once, before
/// the host device is made, and only with [`backend_streamline`] (the
/// caller checks; this checks again). Fails soft: logged, and the plain
/// present stays.
pub(crate) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if !backend_streamline() {
            return;
        }
        match load_and_init() {
            Ok(()) => {}
            Err(why) => {
                tracing::warn!("Streamline frame generation (LARP_FG_BACKEND=streamline): {why}; larp's own present stays");
                let _ = WHY_NOT.set(why);
            }
        }
    });
}

fn load_and_init() -> Result<(), String> {
    let dir = dir().ok_or_else(|| {
        format!("no {INTERPOSER} found (LARP_STREAMLINE_DIR, <exe>\\streamline, <exe>\\dlss)")
    })?;
    let path = std::path::absolute(dir.join(INTERPOSER)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!("no {INTERPOSER} in {}", dir.display()));
    }
    if larp_core::switch::var("LARP_STREAMLINE_VERIFY").is_ok_and(|v| v.trim() == "0") {
        tracing::warn!("Streamline: the interposer's signature is not checked (LARP_STREAMLINE_VERIFY=0)");
    } else {
        verify_signature(&path)?;
    }
    let loaded = load(&path)?;
    let _ = SL.set(loaded);
    let sl = SL.get().ok_or("Streamline was loaded twice")?;
    let dlss_dir = crate::dlss::model_folder().map(PathBuf::from).filter(|d| d.is_dir());
    let search_dirs = plugin_search_paths(&dir, dlss_dir.as_deref());
    let wide_dirs: Vec<Vec<u16>> = search_dirs.iter().map(|p| wide(p)).collect();
    let paths: Vec<*const u16> = wide_dirs.iter().map(|w| w.as_ptr()).collect();
    let log_dir = larp_core::switch::var_os("LARP_STREAMLINE_LOG").filter(|v| !v.is_empty() && v != "0").map(PathBuf::from);
    let log_wide = log_dir.as_deref().map(wide);
    let features = [abi::FEATURE_DLSS_G, abi::FEATURE_REFLEX, abi::FEATURE_PCL];
    let preferences = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if log_dir.is_some() { abi::LOG_VERBOSE } else { abi::LOG_DEFAULT },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: paths.len() as u32,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        // No downloads (OTA): only what is in the folder runs.
        flags: abi::DISABLE_CL_STATE_TRACKING
            | abi::DISABLE_DEBUG_TEXT
            | abi::USE_MANUAL_HOOKING
            | abi::USE_DXGI_FACTORY_PROXY
            | abi::USE_FRAME_BASED_RESOURCE_TAGGING,
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: abi::ENGINE_CUSTOM,
        engine_version: ENGINE_VERSION.as_ptr(),
        project_id: PROJECT_ID.as_ptr(),
        render_api: abi::RENDER_API_D3D12,
    };
    // SAFETY: a filled preferences structure; the library copies what it keeps.
    let code = unsafe { (sl.init)(&preferences, abi::SDK_VERSION) };
    if code != 0 {
        return Err(format!("slInit failed: {} ({code})", abi::result_name(code)));
    }
    let adapter = default_adapter();
    let luid = adapter.as_ref().map(|a| a.1);
    if let Some(luid) = luid {
        let _ = CHECKED_ON.set(luid);
    }
    let supported = |feature: u32, name: &str| -> bool {
        let Some(luid) = luid else { return false };
        let info = abi::AdapterInfo {
            base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
            device_luid: std::ptr::from_ref(&luid).cast(),
            device_luid_size: size_of_val(&luid) as u32,
            vk_physical_device: std::ptr::null_mut(),
        };
        // SAFETY: an adapter description that lives through the call.
        let code = unsafe { (sl.is_feature_supported)(feature, &info) };
        let needs = requirements(sl, feature);
        if code == abi::RESULT_OK {
            tracing::info!(requirements = needs, "Streamline: {name} is supported on this GPU");
            true
        } else {
            tracing::warn!(requirements = needs, "Streamline: {name} is not supported here: {} ({code})", abi::result_name(code));
            false
        }
    };
    let framegen = supported(abi::FEATURE_DLSS_G, "DLSS Frame Generation");
    let reflex = supported(abi::FEATURE_REFLEX, "Reflex");
    tracing::info!(
        library = %path.display(),
        adapter = adapter.as_ref().map_or("?", |a| a.0.as_str()),
        framegen,
        reflex,
        "Streamline loaded (manual hooking, no downloads)"
    );
    if !(framegen && reflex) {
        return Err("DLSS Frame Generation or Reflex is not supported on this adapter (see above)".into());
    }
    SUPPORTED.store(true, Release);
    Ok(())
}

fn requirements(sl: &Sl, feature: u32) -> String {
    // SAFETY: plain data; pointers null, counts zero.
    let mut r: abi::FeatureRequirements = unsafe { std::mem::zeroed() };
    r.base = abi::BaseStructure::new(abi::FEATURE_REQUIREMENTS, 2);
    // SAFETY: a structure to fill.
    if unsafe { (sl.get_feature_requirements)(feature, &mut r) } != 0 {
        return "?".into();
    }
    format!(
        "OS {} (needs {}), driver {} (needs {}){}{}",
        r.os_version_detected,
        r.os_version_required,
        r.driver_version_detected,
        r.driver_version_required,
        if r.flags & abi::REQUIRES_HARDWARE_SCHEDULING != 0 { ", hardware GPU scheduling" } else { "" },
        if r.flags & abi::REQUIRES_VSYNC_OFF != 0 { ", v-sync off" } else { "" },
    )
}

/// The card the host device is made on first (`host::create_host_device`,
/// #852): the first hardware card of DXGI's high-performance order, else
/// DXGI's first card. On a hybrid laptop DXGI's first card is often the
/// integrated GPU, which Streamline was asked about before (#617).
fn default_adapter() -> Option<(String, windows::Win32::Foundation::LUID)> {
    // SAFETY: plain factory and adapter queries.
    unsafe {
        let mut listed = Vec::new();
        if let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) {
            // As in create_host_device: the order ends at the first error.
            while let Ok(adapter) = factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                listed.len() as u32,
                DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
            ) {
                listed.push(adapter.GetDesc1().ok());
            }
        }
        let desc = match first_tried(&listed) {
            // A card without a description is tried there too; it has no
            // LUID to check here.
            Some(at) => listed[at]?,
            None => CreateDXGIFactory1::<IDXGIFactory1>()
                .ok()?
                .EnumAdapters1(0)
                .ok()?
                .GetDesc1()
                .ok()?,
        };
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        Some((String::from_utf16_lossy(&desc.Description[..len]), desc.AdapterLuid))
    }
}

/// The place of the first card of `listed` that `create_host_device` tries:
/// not a software adapter (a card without a description is tried too).
fn first_tried(listed: &[Option<DXGI_ADAPTER_DESC1>]) -> Option<usize> {
    listed.iter().position(|desc| {
        desc.is_none_or(|desc| desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0)
    })
}

/// Matches Streamline's per-present `setDynamicMFGParams failed` log line on
/// Wine/dxvk-nvapi, which lacks `NvAPI_D3D_SetReflexSync`.
fn is_wine_rsync_mfg_noise(text: &str) -> bool {
    text.contains("setDynamicMFGParams failed")
}

unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: a NUL-terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    // (Every plugin in the folder that was not asked for says so.)
    if text.contains("since it is was not requested by the host") {
        return;
    }
    if is_wine_rsync_mfg_noise(text) && crate::host::on_wine() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                target: "streamline",
                "{text} (suppressed on subsequent presents: Wine/dxvk-nvapi lacks NvAPI_D3D_SetReflexSync)"
            );
        });
        return;
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    match kind {
        abi::LOG_ERROR | abi::LOG_WARN => {
            // A bound: Streamline repeats itself every frame when unhappy.
            let n = SAID.fetch_add(1, Relaxed);
            if n < 200 || n.is_multiple_of(1000) {
                if kind == abi::LOG_ERROR {
                    tracing::error!(target: "streamline", "{text}");
                } else {
                    tracing::warn!(target: "streamline", "{text}");
                }
            }
        }
        _ => tracing::debug!(target: "streamline", "{text}"),
    }
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// Plugin and NGX feature search folders passed to `slInit`: Streamline's own
/// folder always comes first (so Streamline loads its plugins from there),
/// followed by the DLSS model folder (`LARP_DLSS_PATH` / `<exe>\dlss`) when
/// distinct. Streamline's `sl.common` forwards all `paths_to_plugins` entries
/// to `NVSDK_NGX_FeatureCommonInfo::PathListInfo` on `slSetD3DDevice`, so
/// omitting the DLSS folder causes larp's subsequent NGX DLSS Super Resolution
/// init to fail with `0xBAD00004` (`FeatureNotFound`) unless `nvngx_dlss.dll`
/// is duplicated into `<exe>\streamline` (issue #1080).
fn plugin_search_paths(streamline_dir: &Path, dlss_dir: Option<&Path>) -> Vec<PathBuf> {
    let primary = std::path::absolute(streamline_dir).unwrap_or_else(|_| streamline_dir.to_path_buf());
    let mut dirs = vec![primary.clone()];
    if let Some(dlss) = dlss_dir {
        let secondary = std::path::absolute(dlss).unwrap_or_else(|_| dlss.to_path_buf());
        if !same_path(&primary, &secondary) {
            dirs.push(secondary);
        }
    }
    dirs
}

fn same_path(a: &Path, b: &Path) -> bool {
    if let (Ok(ca), Ok(cb)) = (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        return ca == cb;
    }
    let norm = |p: &Path| {
        p.to_string_lossy()
            .trim_end_matches(['\\', '/'])
            .replace('/', "\\")
            .to_ascii_lowercase()
    };
    norm(a) == norm(b)
}

/// The interposer is NVIDIA's, by its Authenticode signature.
fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through both calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: as above; closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    if code == 0 {
        Ok(())
    } else {
        Err(format!(
            "{} is not validly signed ({:#x}; LARP_STREAMLINE_VERIFY=0 skips the check)",
            path.display(),
            code as u32
        ))
    }
}

fn load(path: &Path) -> Result<Sl, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let file = wide(path);
    // Its own folder and System32 only, never the current folder.
    // SAFETY: a NUL-terminated full path.
    let module =
        unsafe { LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(format!("{INTERPOSER} did not load ({})", std::io::Error::last_os_error()));
    }
    let library = Library(module);
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{INTERPOSER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Sl {
        init: get!(c"slInit", abi::SlInit),
        is_feature_supported: get!(c"slIsFeatureSupported", abi::SlIsFeatureSupported),
        set_tag_for_frame: get!(c"slSetTagForFrame", abi::SlSetTagForFrame),
        get_feature_requirements: get!(c"slGetFeatureRequirements", abi::SlGetFeatureRequirements),
        get_feature_version: get!(c"slGetFeatureVersion", abi::SlGetFeatureVersion),
        upgrade_interface: get!(c"slUpgradeInterface", abi::SlUpgradeInterface),
        set_constants: get!(c"slSetConstants", abi::SlSetConstants),
        get_native_interface: get!(c"slGetNativeInterface", abi::SlGetNativeInterface),
        get_feature_function: get!(c"slGetFeatureFunction", abi::SlGetFeatureFunction),
        get_new_frame_token: get!(c"slGetNewFrameToken", abi::SlGetNewFrameToken),
        set_d3d_device: get!(c"slSetD3DDevice", abi::SlSetD3DDevice),
        _library: library,
    })
}

fn log_version(sl: &Sl, feature: u32, name: &str) {
    let mut version = abi::FeatureVersion {
        base: abi::BaseStructure::new(abi::FEATURE_VERSION, 1),
        version_sl: abi::Version::default(),
        version_ngx: abi::Version::default(),
    };
    // SAFETY: a structure to fill.
    let code = unsafe { (sl.get_feature_version)(feature, &mut version) };
    if code == 0 {
        tracing::info!(streamline = %version.version_sl, ngx = %version.version_ngx, "Streamline: {name} loaded");
    }
}

/// Why Streamline stays out: the host device was made on another card than
/// its support was checked on (that card could not make the device the
/// layer needs, and `create_host_device` went on to the next one).
fn another_card(
    checked: Option<windows::Win32::Foundation::LUID>,
    made: windows::Win32::Foundation::LUID,
) -> Option<String> {
    let checked = checked?;
    (checked != made)
        .then(|| "the device was made on a different card from the one checked".to_owned())
}

#[cfg(test)]
mod card_tests {
    use super::{another_card, first_tried};
    use windows::Win32::Foundation::LUID;
    use windows::Win32::Graphics::Dxgi::{DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE};

    fn luid(low: u32) -> LUID {
        LUID {
            LowPart: low,
            HighPart: 0,
        }
    }

    fn card(low: u32, software: bool) -> DXGI_ADAPTER_DESC1 {
        DXGI_ADAPTER_DESC1 {
            AdapterLuid: luid(low),
            Flags: if software {
                DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32
            } else {
                0
            },
            ..Default::default()
        }
    }

    /// #617: checked on the integrated GPU, device made on the dedicated one.
    #[test]
    fn streamline_stays_out_when_the_device_is_on_another_card() {
        assert_eq!(another_card(Some(luid(1)), luid(1)), None);
        assert_eq!(another_card(None, luid(1)), None);
        assert!(
            another_card(Some(luid(2)), luid(1)).is_some_and(|why| why.contains("different card"))
        );
    }

    #[test]
    fn the_first_hardware_card_of_the_order_is_checked() {
        let order = [
            Some(card(9, true)),
            Some(card(1, false)),
            Some(card(2, false)),
        ];
        assert_eq!(first_tried(&order), Some(1));
        // A card without a description is tried, as create_host_device does.
        assert_eq!(first_tried(&[Some(card(9, true)), None]), Some(1));
        assert_eq!(first_tried(&[Some(card(9, true))]), None);
        assert_eq!(first_tried(&[]), None);
    }
}

/// The host device is made: it is handed to Streamline, and the direct
/// queue is made through Streamline's device proxy. The native queue behind
/// that proxy is returned for the host's own submissions (the swap chain is
/// made on the proxy, [`swap_chain_factory`]); `None`: the host makes its
/// queue as before.
pub(crate) fn device_made(device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    if !SUPPORTED.load(Acquire) {
        return None;
    }
    // SAFETY: a plain query of the device.
    let made = unsafe { device.GetAdapterLuid() };
    if let Some(why) = another_card(CHECKED_ON.get().copied(), made) {
        SUPPORTED.store(false, Release);
        tracing::warn!("Streamline frame generation: {why}; larp's own present stays");
        let _ = WHY_NOT.set(why);
        return None;
    }
    let sl = SL.get()?;
    // SAFETY: the native device.
    let code = unsafe { (sl.set_d3d_device)(device.as_raw()) };
    if code != 0 {
        tracing::warn!("Streamline: slSetD3DDevice failed: {} ({code}); frame generation through it stays off", abi::result_name(code));
        return None;
    }
    let function = |feature: u32, name: &CStr| -> Option<*mut c_void> {
        let mut f = std::ptr::null_mut();
        // SAFETY: a NUL-terminated name and an out pointer.
        let code = unsafe { (sl.get_feature_function)(feature, name.as_ptr(), &mut f) };
        if code != 0 || f.is_null() {
            tracing::warn!("Streamline: no {} ({}, {code})", name.to_string_lossy(), abi::result_name(code));
            return None;
        }
        Some(f)
    };
    macro_rules! f {
        ($feature:expr, $name:literal, $t:ty) => {
            // SAFETY: the function of that name has the header's signature.
            function($feature, $name).map(|f| unsafe { std::mem::transmute::<*mut c_void, $t>(f) })
        };
    }
    let functions = Functions {
        dlssg_set_options: f!(abi::FEATURE_DLSS_G, c"slDLSSGSetOptions", abi::SlDlssgSetOptions),
        dlssg_get_state: f!(abi::FEATURE_DLSS_G, c"slDLSSGGetState", abi::SlDlssgGetState),
        reflex_set_options: f!(abi::FEATURE_REFLEX, c"slReflexSetOptions", abi::SlReflexSetOptions),
        reflex_sleep: f!(abi::FEATURE_REFLEX, c"slReflexSleep", abi::SlReflexSleep),
        pcl_set_marker: f!(abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker),
    };
    log_version(sl, abi::FEATURE_DLSS_G, "DLSS Frame Generation");
    log_version(sl, abi::FEATURE_REFLEX, "Reflex");
    let reflex = functions.reflex_set_options.is_some() && functions.reflex_sleep.is_some() && functions.pcl_set_marker.is_some();
    let have = reflex && functions.dlssg_set_options.is_some() && functions.dlssg_get_state.is_some();
    let _ = FUNCTIONS.set(functions);
    REFLEX_READY.store(reflex, Release);
    let queue = if have { proxied_queue(sl, device) } else { None };
    FG_READY.store(queue.is_some(), Release);
    if queue.is_none() {
        tracing::warn!("Streamline: DLSS Frame Generation stays off: the device hand-over did not complete");
    }
    queue
}

fn proxied_queue(sl: &Sl, device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    let mut raw = device.as_raw();
    // SAFETY: an owned reference of ours; on success `raw` is a new proxy
    // that holds its own reference to the device.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == device.as_raw() {
        tracing::warn!("Streamline: the device was not upgraded: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the proxy's one reference, now ours.
    let proxy_device = unsafe { ID3D12Device::from_raw(raw) };
    let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
    // SAFETY: plain queue creation through the proxy.
    let proxy_queue: ID3D12CommandQueue = match unsafe { proxy_device.CreateCommandQueue(&desc) } {
        Ok(q) => q,
        Err(e) => {
            tracing::warn!(error = %e, "Streamline: no queue from the device proxy");
            return None;
        }
    };
    let mut native = std::ptr::null_mut();
    // SAFETY: a proxy queue; the native one comes back with a reference.
    let code = unsafe { (sl.get_native_interface)(proxy_queue.as_raw(), &mut native) };
    if code != 0 || native.is_null() {
        tracing::warn!("Streamline: no native queue behind the proxy: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the reference slGetNativeInterface added.
    let native = unsafe { ID3D12CommandQueue::from_raw(native) };
    tracing::info!("Streamline: the direct queue was made through the device proxy (frame generation)");
    let _ = PROXIES.set(Proxies { _device: proxy_device, queue: proxy_queue });
    Some(native)
}

/// Streamline's proxy of `factory` and its proxy of the direct queue, for
/// the swap chain; `None` where frame generation through it is not ready.
pub(crate) fn swap_chain_factory(factory: &IDXGIFactory2) -> Option<(IDXGIFactory2, ID3D12CommandQueue)> {
    if !FG_READY.load(Acquire) {
        return None;
    }
    let sl = SL.get()?;
    let queue = PROXIES.get()?.queue.clone();
    let mut raw = factory.as_raw();
    // SAFETY: as for the device: a new proxy with its own reference.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == factory.as_raw() {
        tracing::warn!("Streamline: the DXGI factory was not upgraded: {} ({code})", abi::result_name(code));
        FG_READY.store(false, Release);
        return None;
    }
    // SAFETY: the proxy's reference, now ours.
    Some((unsafe { IDXGIFactory2::from_raw(raw) }, queue))
}

pub(crate) fn swap_chain_made(proxied: bool, error: Option<&windows::core::Error>) {
    SWAP_CHAIN_PROXIED.store(proxied, Release);
    if proxied {
        tracing::info!(buffers = buffers(), "Streamline: our swap chain is Streamline's proxy; DLSS Frame Generation runs on its presents");
    } else {
        FG_READY.store(false, Release);
        tracing::warn!(
            error = error.map(|e| e.to_string()).unwrap_or_default(),
            "Streamline: the swap chain could not be made through the proxy; made as before, frame generation off"
        );
    }
}

fn frame_token(sl: &Sl, index: u32) -> Option<*mut abi::FrameToken> {
    let mut token = std::ptr::null_mut();
    // SAFETY: an out pointer and an index.
    let code = unsafe { (sl.get_new_frame_token)(&mut token, &index) };
    (code == 0 && !token.is_null()).then_some(token)
}

/// Frame numbers given to Streamline are 32-bit and never 0.
fn index(frame: u64) -> u32 {
    (frame as u32).max(1)
}

// Reflex through Streamline, for `crate::reflex` (same frame numbers, same
// marker kinds: SL's PCL markers are NVAPI's).

/// Reflex's frame limit (`sl::ReflexOptions::frameLimitUs`), in
/// microseconds between frames shown: 0 none. Given with every
/// `slReflexSetOptions`, which takes it anew each call.
static REFLEX_LIMIT_US: AtomicU32 = AtomicU32::new(0);

/// The Reflex mode last given to Streamline (none before the first), under
/// the lock every `slReflexSetOptions` of ours is made with.
static REFLEX_GIVEN: Mutex<Option<u32>> = Mutex::new(None);

/// `slReflexSetOptions`: 0 off, 1 low latency, 2 with boost, with the frame
/// limit [`hold_reflex_limit`] last kept. The SL result.
pub(crate) fn reflex_set(mode: u32) -> i32 {
    let mut given = REFLEX_GIVEN.lock().unwrap_or_else(|e| e.into_inner());
    let code = reflex_options(mode, REFLEX_LIMIT_US.load(Relaxed));
    if code == 0 {
        *given = Some(mode);
    }
    code
}

fn reflex_options(mode: u32, frame_limit_us: u32) -> i32 {
    let Some(set) = FUNCTIONS.get().and_then(|f| f.reflex_set_options) else { return -1 };
    let options = abi::ReflexOptions {
        base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
        mode,
        frame_limit_us,
        use_markers_to_optimize: false,
        virtual_key: 0,
        id_thread: 0,
    };
    // SAFETY: filled options.
    unsafe { set(&options) }
}

/// `LARP_FG_REFLEX_LIMIT=1`: Dynamic Multi Frame Generation is given
/// Reflex's frame limit at its target ([`dynamic_frame_limit_us`]). Off by
/// default until measured on hardware: the limit counts frames shown, so
/// where DLSS-G steps up its multiplier on a dip the title renders fewer
/// frames (an output cap of 60 at 3x renders 20 a second).
fn reflex_limit_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_FG_REFLEX_LIMIT");
        if on {
            tracing::info!("Streamline: Reflex's frame limit holds Dynamic Multi Frame Generation at its target (LARP_FG_REFLEX_LIMIT=1)");
        }
        on
    })
}

/// The frame limit Reflex is given while DLSS-G generates: with Dynamic
/// Multi Frame Generation on, one frame shown per period of the frame rate
/// it aims at (`target`, else the display's refresh rate where known), as
/// Streamline's guide has it ("Dynamic MFG is designed to work with the
/// Reflex frame rate limiter"; other limiters "may not work"). Reflex's
/// limit counts the frames shown, generated ones among them, so it is the
/// output's period, not the title's. 0 (no limit) otherwise: the fixed
/// count, frame generation off, or no rate known.
fn dynamic_frame_limit_us(dynamic_on: bool, target: f32, display_hz: u32) -> u32 {
    if !dynamic_on {
        return 0;
    }
    let fps = if target > 0.0 { target } else { display_hz as f32 };
    if !fps.is_finite() || fps < 1.0 {
        return 0;
    }
    (1_000_000.0 / f64::from(fps)).round() as u32
}

/// Keeps Reflex's frame limit at `limit` microseconds: given to Streamline
/// at once where a Reflex mode was given already, else with the first.
fn hold_reflex_limit(limit: u32) {
    if REFLEX_LIMIT_US.load(Relaxed) == limit {
        return;
    }
    let given = REFLEX_GIVEN.lock().unwrap_or_else(|e| e.into_inner());
    if REFLEX_LIMIT_US.swap(limit, Relaxed) == limit {
        return;
    }
    let code = (*given).map(|mode| reflex_options(mode, limit));
    tracing::info!(
        frame_limit_us = limit,
        shown_fps = if limit == 0 { "-".to_owned() } else { format!("{:.1}", 1e6 / f64::from(limit)) },
        code = code.map_or_else(|| "with the first Reflex mode".to_owned(), |c| c.to_string()),
        "Streamline: Reflex frame limit for Dynamic Multi Frame Generation (0: none)"
    );
}

/// `slReflexSleep` for frame `frame`.
pub(crate) fn reflex_sleep(frame: u64) -> i32 {
    let (Some(sl), Some(sleep)) = (SL.get(), FUNCTIONS.get().and_then(|f| f.reflex_sleep)) else { return -1 };
    let Some(token) = frame_token(sl, index(frame)) else { return -1 };
    // SAFETY: a live frame token.
    unsafe { sleep(token) }
}

/// `slPCLSetMarker` of `kind` (NVAPI's numbering) for frame `frame`.
pub(crate) fn pcl_marker(frame: u64, kind: u32) -> i32 {
    let (Some(sl), Some(marker)) = (SL.get(), FUNCTIONS.get().and_then(|f| f.pcl_set_marker)) else { return -1 };
    let Some(token) = frame_token(sl, index(frame)) else { return -1 };
    // SAFETY: a live frame token.
    unsafe { marker(kind, token) }
}

// Frame generation at the present.

#[derive(Default)]
struct State {
    /// Frame generation on, and the frames generated to each it was asked.
    on: bool,
    generated: u32,
    /// The most the card generates natively, as DLSS-G reported (0 not asked yet).
    native_most: u32,
    /// The most the card generates, within DLSS-G and MFG unlocker limits (0 not asked yet).
    most: u32,
    /// True after `slDLSSGSetOptions` stepped down from a rejected higher count.
    stepped_down: bool,
    /// Dynamic Multi Frame Generation on, and the frame rate it was given
    /// (an `f32`'s bits; 0 the display's refresh rate).
    dynamic: bool,
    target: u32,
    /// DLSS-G offers Dynamic Multi Frame Generation here (asked with
    /// [`State::most`]).
    dynamic_offered: bool,
    /// Whether `enable_user_interface_recomposition` was set on the last options call.
    ui_recomp: bool,
    /// Back-buffer size given on the last `slDLSSGSetOptions` call.
    color_size: [u32; 2],
    /// The input copies tagged last: kept until a later present.
    kept: Vec<Box<dyn std::any::Any + Send>>,
    /// Render, motion-vector and output sizes of the last usable present.
    previous_sizes: Option<[[u32; 2]; 3]>,
}

fn tag_backbuffer_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        larp_core::switch::var("LARP_SL_TAG_BACKBUFFER")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
    })
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static FG_PER: AtomicU32 = AtomicU32::new(1);
static FG_STATUS: AtomicU32 = AtomicU32::new(0);
static TAGGED: AtomicU64 = AtomicU64::new(0);
static UNTAGGED: AtomicU64 = AtomicU64::new(0);
static SHOWN: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static HUDLESS_TAGGED: AtomicU64 = AtomicU64::new(0);

/// The refresh rate of the display the window is on, in Hz (0: not known),
/// looked at again every two seconds while the dynamic mode is asked for.
static DISPLAY_HZ: AtomicU32 = AtomicU32::new(0);
static DISPLAY_LOOKED: Mutex<Option<std::time::Instant>> = Mutex::new(None);

fn look_at_display(window: windows::Win32::Foundation::HWND) {
    let mut looked = DISPLAY_LOOKED.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if looked.is_some_and(|at| now.duration_since(at) < std::time::Duration::from_secs(2)) {
        return;
    }
    *looked = Some(now);
    drop(looked);
    let hz = refresh_hz(window).unwrap_or(0);
    if DISPLAY_HZ.swap(hz, Relaxed) != hz {
        tracing::info!(hz, "Streamline: the window's display refreshes at this rate (bounds the dynamic frame generation target)");
    }
}

/// The current refresh rate of the display that holds `window`.
fn refresh_hz(window: windows::Win32::Foundation::HWND) -> Option<u32> {
    use windows::Win32::Graphics::Gdi::{
        DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW, GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO,
        MONITORINFOEXW, MonitorFromWindow,
    };
    // SAFETY: a window handle (a stale one gives the nearest display), and
    // structures sized as the calls expect.
    unsafe {
        let monitor = MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST);
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
        if !GetMonitorInfoW(monitor, (&raw mut info).cast::<MONITORINFO>()).as_bool() {
            return None;
        }
        let mut mode = DEVMODEW { dmSize: size_of::<DEVMODEW>() as u16, ..Default::default() };
        if !EnumDisplaySettingsW(windows::core::PCWSTR(info.szDevice.as_ptr()), ENUM_CURRENT_SETTINGS, &mut mode).as_bool() {
            return None;
        }
        Some(mode.dmDisplayFrequency).filter(|&hz| hz > 1)
    }
}

/// The frame rate the dynamic mode is given: the one asked for, at most the
/// display's refresh rate where that is known (a target above it would only
/// make frames the display drops, or tear); 0 (the display's rate) as asked.
fn dynamic_target() -> f32 {
    let asked = crate::dlssfg::target_fps();
    let hz = DISPLAY_HZ.load(Relaxed);
    if asked > 0.0 && hz > 0 && asked > hz as f32 + 0.5 {
        once!(
            warn,
            asked,
            display_hz = hz,
            "Streamline: the dynamic frame generation target is above the display's refresh rate; the refresh rate is aimed at"
        );
        return hz as f32;
    }
    asked
}

/// Whether the frame's colour without the interface (`desc`, a texture of
/// `crate::hudless`'s ring) is tagged as DLSS-G's `HUDLessColor` as it is,
/// on a present whose back buffer is a plain copy of the shown texture
/// (`whole` in `crate::host`): with the back buffer's `size` and `format`
/// it is laid on the back buffer exactly as the shown texture is, so
/// [`Hudless::record`]'s 4K pass, which decodes and encodes it again (PQ
/// and both gamut matrices with HDR10 output) into a texture of its own,
/// only makes a less exact copy of it. `LARP_SL_HUDLESS_COMPOSE=1` keeps
/// that pass.
pub(crate) fn hudless_as_is(desc: &D3D12_RESOURCE_DESC, size: [u32; 2], format: DXGI_FORMAT) -> bool {
    static COMPOSE: OnceLock<bool> = OnceLock::new();
    let compose = *COMPOSE.get_or_init(|| {
        let on = larp_core::switch::on("LARP_SL_HUDLESS_COMPOSE");
        if on {
            tracing::info!("Streamline: the colour without the interface is drawn into a texture of its own at every present (LARP_SL_HUDLESS_COMPOSE=1)");
        }
        on
    });
    !compose && laid_as_is(desc, size, format)
}

fn laid_as_is(desc: &D3D12_RESOURCE_DESC, size: [u32; 2], format: DXGI_FORMAT) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.Width == u64::from(size[0])
        && desc.Height == size[1]
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1
        && desc.Format == format
}

/// The HUD-free picture in swap-chain coordinates. Each presenter list
/// slot owns one and reuses it after its previous GPU submission finishes.
#[derive(Default)]
pub(crate) struct Hudless {
    composer: Option<crate::planes::Composer>,
    output: Option<([u32; 2], DXGI_FORMAT, ID3D12Resource)>,
    /// The interface's colour and alpha ([`Hudless::interface`]).
    interface: Option<([u32; 2], ID3D12Resource)>,
    /// The back buffer's rectangles under the layer's panels, copied for
    /// the panels' pass to read ([`Hudless::interface`]): the back buffer's
    /// size and format, resting in NON_PIXEL_SHADER_RESOURCE; made at the
    /// first present with a panel shown.
    panels_shown: Option<([u32; 2], DXGI_FORMAT, ID3D12Resource)>,
}

impl Hudless {
    /// Apply the scene's crop, placement, exposure and color space exactly
    /// as in the presented picture. The caller supplies a pixel-readable
    /// source and submits this list before tagging the result for Streamline.
    /// The output rests in NON_PIXEL_SHADER_RESOURCE after this recording.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        size: [u32; 2],
        format: DXGI_FORMAT,
        output_color_space: DXGI_COLOR_SPACE_TYPE,
        base: crate::planes::Plane<'_>,
    ) -> Option<ID3D12Resource> {
        if self.composer.is_none() {
            self.composer = Some(crate::planes::Composer::new(&host.device)
                .inspect_err(|error| once!(warn, %error, "Streamline: could not create the HUD-free composer"))
                .ok()?);
        }
        let state = if self.output.as_ref().is_none_or(|(old_size, old_format, _)| (*old_size, *old_format) != (size, format)) {
            let mut texture = None;
            // SAFETY: a new render target owned by this completed list slot.
            unsafe {
                host.device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(size[0]),
                        Height: size[1],
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: format,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    None,
                    &mut texture,
                )
            }
            .inspect_err(|error| once!(warn, %error, "Streamline: could not allocate the HUD-free output"))
            .ok()?;
            let texture = texture?;
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &texture);
            self.output = Some((size, format, texture));
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
        } else {
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        };
        let (_, _, texture) = self.output.as_ref()?;
        // SAFETY: this slot's output has the state left by its previous
        // submitted recording, or the initial state when just allocated.
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(texture, state, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        }
        let recorded = self.composer.as_mut()?.record(host, list, texture, size, format, output_color_space, base, &[]);
        // SAFETY: the compositor leaves the output in render-target state.
        // Restore its state even when no draw was recorded; the caller still
        // submits the main presentation list when the optional tag is absent.
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(
                texture, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
        recorded.then(|| texture.clone())
    }

    /// The interface's colour and alpha of the frame (DLSS-G's
    /// `UIColorAndAlpha`, `crate::uicolour`), of the back buffer's `size`:
    /// from `shown` (the frame as shown, which is the back buffer, in a
    /// layout a shader reads), `bare` (this slot's output of
    /// [`Hudless::record`]) and `under` (what the interface composite left
    /// of what lies under the interface, `crate::hudless::Taken::under`;
    /// `None`: the frame drew no interface composite, and the interface is
    /// nothing). `panels`: the back buffer with the layer's own panels on
    /// it, and where they stand (`crate::overlay::Placed`), put into the
    /// interface over the title's (`crate::uicolour::merge`); the back
    /// buffer in the copy-source state, its panels' rectangles copied.
    /// Recorded on `list`; the output rests in NON_PIXEL_SHADER_RESOURCE
    /// after it. None where it is not made.
    pub(crate) fn interface(
        &mut self,
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        size: [u32; 2],
        shown: &ID3D12Resource,
        bare: &ID3D12Resource,
        under: Option<&ID3D12Resource>,
        panels: Option<(&ID3D12Resource, &[crate::overlay::Placed])>,
    ) -> Option<ID3D12Resource> {
        if self.interface.as_ref().is_none_or(|(made, _)| *made != size) {
            let mut texture = None;
            // SAFETY: a new texture owned by this completed list slot.
            unsafe {
                host.device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(size[0]),
                        Height: size[1],
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: crate::uicolour::FORMAT,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    None,
                    &mut texture,
                )
            }
            .inspect_err(|error| once!(warn, %error, "Streamline: could not allocate the interface's colour and alpha"))
            .ok()?;
            let texture = texture?;
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &texture);
            self.interface = Some((size, texture));
        }
        let output = &self.interface.as_ref()?.1.clone();
        // SAFETY: an open list; the output rests in NON_PIXEL_SHADER_RESOURCE
        // (as made, or as its previous recording left it).
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(
                output,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        let recorded = crate::uicolour::record(list, size, shown, bare, under, output);
        let panels = panels.filter(|_| recorded).and_then(|(back, placed)| {
            self.panels_shown(host, list, size, back, placed).map(|copy| (copy, placed))
        });
        if let Some((back, placed)) = panels {
            // SAFETY: an open list; the interface's writes before the
            // panels' pass reads and writes it.
            unsafe {
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            // SAFETY: borrowed for the call, never released.
                            pResource: std::mem::transmute_copy(output),
                        }),
                    },
                }]);
            }
            crate::uicolour::merge(list, size, &back, bare, output, placed);
        }
        // SAFETY: as above; back to its resting state either way.
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(
                output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
        recorded.then(|| output.clone())
    }

    /// The back buffer's rectangles under `placed` (the layer's panels on
    /// it, `back` in the copy-source state, of `size`) copied into this
    /// slot's texture of its size and format, which is left in
    /// NON_PIXEL_SHADER_RESOURCE for the panels' pass and returned. Only
    /// the panels' rectangles are copied. None where it cannot be made.
    fn panels_shown(
        &mut self,
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        size: [u32; 2],
        back: &ID3D12Resource,
        placed: &[crate::overlay::Placed],
    ) -> Option<ID3D12Resource> {
        // SAFETY: a live texture.
        let format = unsafe { back.GetDesc() }.Format;
        if self.panels_shown.as_ref().is_none_or(|(made, f, _)| *made != size || *f != format) {
            let mut texture = None;
            // SAFETY: a new texture owned by this completed list slot.
            unsafe {
                host.device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(size[0]),
                        Height: size[1],
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: format,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    None,
                    &mut texture,
                )
            }
            .inspect_err(|error| once!(warn, %error, "Streamline: could not allocate the copy of the layer's panels"))
            .ok()?;
            let texture = texture?;
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &texture);
            self.panels_shown = Some((size, format, texture));
        }
        let (_, _, copy) = self.panels_shown.as_ref()?;
        let location = |resource: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let (to, from) = (location(copy), location(back));
        // SAFETY: an open list; ours goes to a copy's destination and back;
        // `back` is a copy source of the same size and format; each box is
        // inside both.
        unsafe {
            list.ResourceBarrier(&[crate::host::transition(
                copy,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            for p in placed {
                let right = (p.at.0 + p.size.0).min(size[0]);
                let bottom = (p.at.1 + p.size.1).min(size[1]);
                if p.at.0 >= right || p.at.1 >= bottom {
                    continue;
                }
                let area = D3D12_BOX { left: p.at.0, top: p.at.1, front: 0, right, bottom, back: 1 };
                list.CopyTextureRegion(&to, p.at.0, p.at.1, 0, &from, Some(&area));
            }
            list.ResourceBarrier(&[crate::host::transition(
                copy,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
        Some(copy.clone())
    }
}

/// Presents in a row with frame generation on at which DLSS-G said it showed
/// no generated frame ([`quiet_step`]).
static QUIET: AtomicU32 = AtomicU32::new(0);

/// So many presents in a row with frame generation on and no generated frame
/// shown: the generator did not start (about ten seconds of play; DLSS-G
/// shows generated frames from its first presents on).
const QUIET_PRESENTS: u32 = 600;

/// The count of presents in a row without a generated frame after one more
/// at which `shown` frames were shown for the title's one, and whether this
/// present is the one at which it is said ([`QUIET_PRESENTS`], once until a
/// generated frame is shown again).
fn quiet_step(quiet: u32, shown: u32) -> (u32, bool) {
    if shown > 1 {
        return (0, false);
    }
    let quiet = quiet.saturating_add(1);
    (quiet, quiet == QUIET_PRESENTS)
}

/// Frame generation is on through Streamline, yet no generated frame has
/// been shown for [`QUIET_PRESENTS`] presents: whatever answers for DLSS-G
/// accepted the options and generates nothing. That is what MFG Unlocker
/// does on RTX 20/30 when its own start fails ("DLSS frame generation could
/// not start on this GPU", #4478): Streamline says supported, the options
/// are taken, and every present shows the title's frame alone. Never said
/// with OptiScaler beside `larp.exe`: the frames are then its generator's,
/// and DLSS-G's count of them is not its account.
fn refused(quiet: u32, optiscaler: bool) -> bool {
    quiet >= QUIET_PRESENTS && !optiscaler
}

/// What to do about [`refused`], for the log and the menu's status.
const REFUSED_ADVICE: &str = "with MFG Unlocker on an RTX 20/30 card add OptiScaler (FGInput=dlssg, FGOutput=xefg), or set the frame generator to FSR and remove the unlocker: docs/frame-generation.md";

/// Where the picture is in a back buffer of `size`: the part `bars` (the
/// window's aspect viewport) covers, or all of it where there are no bars.
fn picture_in(bars: Option<D3D12_VIEWPORT>, size: [u32; 2]) -> abi::Extent {
    bars.map_or(abi::Extent::sized(size), |v| picture_extent(&v))
}

/// The back buffer's pixels a viewport covers (the pixels whose centres
/// are inside it), as Streamline's extent.
fn picture_extent(v: &D3D12_VIEWPORT) -> abi::Extent {
    let edge = |x: f32| (x - 0.5).ceil().max(0.0) as u32;
    let (left, top) = (edge(v.TopLeftX), edge(v.TopLeftY));
    abi::Extent {
        top,
        left,
        width: edge(v.TopLeftX + v.Width).saturating_sub(left),
        height: edge(v.TopLeftY + v.Height).saturating_sub(top),
    }
}

/// Before the present of frame `frame` (its Reflex number) of a picture of
/// `size` (the back buffer's): the frame's constants and tags (depth, motion
/// vectors, and optional HUD-free / UI buffers), and frame generation
/// switched as the layer's setting asks. Call only on a swap chain that is
/// Streamline's ([`live`]).
///
/// `hudless`: the frame's colour without the title's interface, of the
/// back buffer's size and encoding and laid on it as it is (with its
/// resource state), tagged as DLSS-G's `HUDLessColor` so the interface is
/// not moved with the scene; `None`: DLSS-G generates from the back buffer
/// alone. `ui_color`: the interface plane, where it is one of the
/// present's, tagged as `UIColorAndAlpha`.
///
/// `window`: the window shown in, whose display's refresh rate bounds
/// the dynamic mode's target ([`display_hz`]).
pub(crate) fn before_present(
    frame: u64,
    size: [u32; 2],
    hudless: Option<(ID3D12Resource, u32)>,
    ui_color: Option<(ID3D12Resource, u32)>,
    window: windows::Win32::Foundation::HWND,
) {
    if !live() {
        return;
    }
    if crate::dlssfg::dynamic_asked() {
        look_at_display(window);
    }
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else { return };
    PRESENTS.fetch_add(1, Relaxed);
    let wanted = crate::dlssfg::asked_count();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = state.get_or_insert_with(State::default);
    let inputs = crate::dlssfg::for_streamline(wanted != 0 && frame != 0);
    let previous_sizes = state.previous_sizes.take();
    if frame == 0 {
        // Reflex is not active: no frame number, no markers, no generation.
        if wanted != 0 {
            once!(warn, "Streamline: a present without a Reflex frame number (Reflex refused?): frame generation needs Reflex");
        }
        switch(functions, state, false, wanted, size, false);
        return;
    }
    let Some(token) = frame_token(sl, index(frame)) else {
        once!(warn, frame, "Streamline: no frame token");
        switch(functions, state, false, wanted, size, false);
        return;
    };
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    let sizes = inputs.as_ref().map(|f| [f.render, f.vectors_size, size]);
    let has_hudless = hudless.is_some();
    let has_ui = ui_color.is_some();
    let tag_bb = tag_backbuffer_enabled();
    let tagged = inputs.as_ref().is_some_and(|f| {
        let constants = f.constants(previous_sizes != sizes);
        // SAFETY: constants for this frame and viewport.
        let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
        if code != 0 {
            once!(warn, "Streamline: slSetConstants: {} ({code})", abi::result_name(code));
            return false;
        }
        let mut depth = abi::Resource::texture(f.depth.as_raw(), INPUT_STATE);
        let mut vectors = abi::Resource::texture(f.vectors.as_raw(), INPUT_STATE);
        // Where the picture is in the back buffer: all of it, or the middle
        // with bars where the window's aspect differs (`planes::aspect_viewport`).
        // Untold, DLSS-G lays the depth and vectors over the whole buffer, the
        // bars included, so they miss the picture and every edge that moves
        // gets a halo in the generated frames.
        let picture = picture_in(crate::planes::aspect_viewport(size), size);
        let mut bare = hudless.as_ref().map(|(t, state)| abi::Resource::texture(t.as_raw(), *state));
        let mut ui = ui_color.as_ref().map(|(t, state)| abi::Resource::texture(t.as_raw(), *state));
        // A null HUD-less or UI tag says this frame has none (a menu over
        // the frame, a copy not made): one tagged earlier is not used.
        let optional = |r: Option<&mut abi::Resource>, kind| match r {
            Some(r) => abi::ResourceTag::new(r, kind, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)),
            None => abi::ResourceTag::new(std::ptr::null_mut(), kind, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)),
        };
        let mut tags = [
            abi::ResourceTag::new(&mut depth, abi::BUFFER_DEPTH, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.render)),
            abi::ResourceTag::new(&mut vectors, abi::BUFFER_MOTION_VECTORS, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(f.vectors_size)),
            optional(bare.as_mut(), abi::BUFFER_HUDLESS_COLOR),
            optional(ui.as_mut(), abi::BUFFER_UI_COLOR_AND_ALPHA),
            abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_BACKBUFFER, abi::ONLY_VALID_NOW, picture),
        ];
        let tag_count = if tag_bb { 5 } else { 4 };
        // SAFETY: tags of live textures of ours in their state of rest;
        // the lists that wrote them were submitted before this present.
        let code = unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_mut_ptr(), tag_count, std::ptr::null_mut()) };
        if code != 0 {
            once!(warn, "Streamline: slSetTagForFrame: {} ({code})", abi::result_name(code));
            return false;
        }
        once!(
            info,
            render = ?f.render,
            motion_vectors = ?f.vectors_size,
            back_buffer = ?size,
            hudless = has_hudless,
            ui_color = has_ui,
            camera = f.has_camera(),
            near = constants.camera_near,
            far = constants.camera_far,
            fov = constants.camera_fov,
            aspect = constants.camera_aspect_ratio,
            depth_inverted = constants.depth_inverted,
            jitter = ?constants.jitter_offset,
            mvec_scale = ?constants.mvec_scale,
            picture = ?picture,
            "Streamline: the first frame with depth and motion vectors tagged"
        );
        if has_hudless {
            HUDLESS_TAGGED.fetch_add(1, Relaxed);
            once!(info, back_buffer = ?size, "Streamline: the first frame with its colour without the interface tagged (HUDLessColor)");
        }
        true
    });
    if !tagged && state.on {
        // A menu, load or rejected input invalidates the previous tags.
        let tags = [
            abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_DEPTH, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)),
            abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_MOTION_VECTORS, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)),
            abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_HUDLESS_COLOR, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)),
            abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_UI_COLOR_AND_ALPHA, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)),
            abi::ResourceTag::new(std::ptr::null_mut(), abi::BUFFER_BACKBUFFER, abi::ONLY_VALID_NOW, abi::Extent::sized(size)),
        ];
        let tag_count = if tag_bb { 5 } else { 4 };
        // SAFETY: null tags.
        unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tag_count, std::ptr::null_mut()) };
    }
    if tagged { &TAGGED } else { &UNTAGGED }.fetch_add(1, Relaxed);
    if let Some(f) = inputs {
        state.kept.push(Box::new((f.keep, hudless, ui_color)));
        let keep_limit = kept_limit(buffers()).max(5);
        while state.kept.len() > keep_limit {
            // Retired, not dropped: DLSS-G may still read an evicted input
            // on the card until the lists before it have run.
            let old = state.kept.remove(0);
            crate::host::retire(old);
        }
    }
    let recompose = keep_recomposing(has_hudless && has_ui, state.ui_recomp);
    switch(functions, state, tagged, wanted, size, recompose);
    if tagged && state.on {
        state.previous_sizes = sizes;
    }
}

/// Whether DLSS-G recomposes the interface for this present: `both` the
/// colour without the interface and the interface are tagged; `on` it
/// recomposes now. Once on, it stays on as long as frame generation does
/// (until it is switched off, or the swap chain is resized): every change
/// of it is a `slDLSSGSetOptions` call, and DLSS-G can stall the presents
/// around one (in play: two calls 327 ms apart with frame generation's mode
/// and count unchanged, next to a 363 ms and a 773 ms frame). A present
/// without them tags none (null tags), which DLSS-G takes as that frame
/// having none, as it did through the runs of such presents before.
fn keep_recomposing(both: bool, on: bool) -> bool {
    both || on
}

/// Keeps enough prior tagged input textures alive to cover the proxy
/// swapchain depth plus two frames in flight.
fn kept_limit(swapchain_buffers: u32) -> usize {
    (swapchain_buffers as usize).saturating_add(2)
}

fn switch(
    functions: &Functions,
    state: &mut State,
    on: bool,
    wanted: u32,
    size: [u32; 2],
    ui_recomp: bool,
) {
    let Some(set_options) = functions.dlssg_set_options else { return };
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    let on = on && wanted != 0;
    if on && state.native_most == 0 {
        crate::mfg::try_unlock_loaded_providers();
        let mut options = abi::DlssgOptions::new(abi::DLSSG_ON);
        options.num_back_buffers = buffers();
        options.color_width = size[0];
        options.color_height = size[1];
        let mut s = abi::DlssgState::default();
        // SAFETY: a structure to fill, options informing the estimate.
        let code = functions.dlssg_get_state.map_or(-1, |get| unsafe { get(&viewport, &mut s, &options) });
        crate::mfg::try_unlock_loaded_providers();
        let native_most = if code == 0 { s.num_frames_to_generate_max.clamp(1, 5) } else { 1 };
        state.native_most = native_most;
        state.most = crate::mfg::effective_max_generated(native_most).clamp(1, 5);
        state.dynamic_offered = code == 0 && s.is_dynamic_mfg_supported == abi::TRUE;
        tracing::info!(
            most = state.most,
            native_most,
            dynamic = state.dynamic_offered,
            code,
            "Streamline: DLSS Frame Generation: most frames generated to each on this card, and whether Dynamic Multi \
             Frame Generation is offered (Streamline 2.11+, driver 595.41+, a multi frame generation card)"
        );
    } else if on && state.native_most != 0 && !state.stepped_down {
        let refreshed = crate::mfg::effective_max_generated(state.native_most).clamp(1, 5);
        if refreshed != state.most {
            state.most = refreshed;
        }
    }
    let generated = if on { wanted.min(state.most.max(1)) } else { 0 };
    let dynamic = on && state.dynamic_offered && crate::dlssfg::dynamic_asked();
    let target = if dynamic { dynamic_target().to_bits() } else { 0 };
    let ui_recomp = on && ui_recomp;
    let limit = if reflex_limit_wanted() { dynamic_frame_limit_us(dynamic, f32::from_bits(target), DISPLAY_HZ.load(Relaxed)) } else { 0 };
    hold_reflex_limit(limit);
    if on && !state.dynamic_offered && crate::dlssfg::dynamic_asked() {
        once!(
            warn,
            fixed = generated + 1,
            "Streamline: Dynamic Multi Frame Generation asked for but not offered here (DLSS-G's state says so: an older \
             driver than 595.41, a card without multi frame generation, or an older Streamline); the fixed count generates"
        );
    }
    if on == state.on
        && generated == state.generated
        && dynamic == state.dynamic
        && target == state.target
        && ui_recomp == state.ui_recomp
        && (!on || size == state.color_size)
    {
        return;
    }
    if on {
        crate::mfg::try_unlock_loaded_providers();
    }
    let try_set = |mode: u32, gen_count: u32| -> i32 {
        let mut options = abi::DlssgOptions::new(mode);
        // Ignored by the dynamic mode, which picks its own count.
        options.num_frames_to_generate = gen_count.max(1);
        options.dynamic_target_frame_rate = if mode == abi::DLSSG_DYNAMIC { f32::from_bits(target) } else { 0.0 };
        options.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
        options.num_back_buffers = buffers();
        options.color_width = size[0];
        options.color_height = size[1];
        options.enable_user_interface_recomposition = abi::boolean(ui_recomp);
        options.on_error_callback = Some(present_error);
        // SAFETY: filled options for viewport 0, on the presenting thread.
        unsafe { set_options(&viewport, &options) }
    };
    let mode = match (on, dynamic) {
        (false, _) => abi::DLSSG_OFF,
        (true, true) => abi::DLSSG_DYNAMIC,
        (true, false) => abi::DLSSG_ON,
    };
    let was_on = state.on;
    let code = try_set(mode, generated);
    tracing::info!(
        on,
        dynamic,
        target_fps = if dynamic { format!("{}", f32::from_bits(target)) } else { "-".to_owned() },
        times = if on { generated + 1 } else { 1 },
        recompose = ui_recomp,
        back_buffer = ?size,
        code,
        result = abi::result_name(code),
        "Streamline: DLSS Frame Generation switched (times: the fixed count, or the fallback while dynamic)"
    );
    if code == abi::RESULT_OK || code == abi::RESULT_WARN_OUT_OF_VRAM {
        if on && !was_on {
            crate::mfg::try_unlock_loaded_providers();
        }
        state.on = on;
        state.generated = generated;
        state.dynamic = dynamic;
        state.target = target;
        state.ui_recomp = ui_recomp;
        state.color_size = if on { size } else { [0, 0] };
        if on && !crate::mfg::gate_patched() {
            crate::mfg::try_unlock_loaded_providers();
            let unlocked = crate::mfg::effective_max_generated(state.native_most.max(1)).clamp(1, 5);
            if unlocked > state.most {
                state.most = unlocked;
                tracing::info!(most = state.most, "Streamline: DLSS Frame Generation: Ada MFG gate unlocked after provider load");
            }
        }
        if !on {
            FG_PER.store(1, Relaxed);
            QUIET.store(0, Relaxed);
        }
        return;
    }
    if dynamic {
        // Refused in the dynamic mode: the fixed count from the next present
        // (which steps down from there as below if that is refused too).
        tracing::warn!(code, "Streamline: DLSS-G refused Dynamic Multi Frame Generation; the fixed count generates from the next present");
        state.dynamic_offered = false;
        return;
    }
    if on && generated > 1 {
        let mut fallbacks = Vec::with_capacity(2);
        let native = state.native_most.clamp(1, 5);
        if generated > native {
            fallbacks.push(native);
        }
        let last = fallbacks.last().copied().unwrap_or(generated);
        if last > 1 {
            fallbacks.push(1);
        }
        for fallback in fallbacks {
            let code = try_set(abi::DLSSG_ON, fallback);
            tracing::warn!(
                requested_times = generated + 1,
                fallback_times = fallback + 1,
                code,
                result = abi::result_name(code),
                "Streamline: slDLSSGSetOptions stepped down generated frames"
            );
            if code == abi::RESULT_OK || code == abi::RESULT_WARN_OUT_OF_VRAM {
                state.on = true;
                state.generated = fallback;
                state.dynamic = false;
                state.target = 0;
                state.ui_recomp = ui_recomp;
                state.color_size = size;
                state.most = state.most.min(fallback);
                state.stepped_down = true;
                return;
            }
        }
    }
}

unsafe extern "C" fn present_error(error: *const i32) {
    // SAFETY: the error for the call.
    let code = unsafe { error.as_ref() }.copied().unwrap_or(0);
    once!(warn, hresult = format_args!("{:#x}", code as u32), "Streamline: DLSS Frame Generation: a present failed");
}

/// After the present: what DLSS-G says it showed.
pub(crate) fn after_present() {
    if !live() {
        return;
    }
    let Some(get_state) = FUNCTIONS.get().and_then(|f| f.dlssg_get_state) else { return };
    let on = STATE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| s.on);
    if !on {
        return;
    }
    let mut state = abi::DlssgState::default();
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    // SAFETY: a structure to fill, no options.
    let code = unsafe { get_state(&viewport, &mut state, std::ptr::null()) };
    if code != 0 {
        return;
    }
    FG_PER.store(state.num_frames_actually_presented.max(1), Relaxed);
    let (quiet, say) = quiet_step(QUIET.load(Relaxed), state.num_frames_actually_presented);
    QUIET.store(quiet, Relaxed);
    if say && refused(quiet, crate::mfg::optiscaler().is_some()) {
        tracing::warn!(
            presents = quiet,
            external_unlocker = crate::mfg::external_loaded(),
            "Streamline: DLSS Frame Generation is on, but no generated frame was shown: the generator did not start; {REFUSED_ADVICE}"
        );
    }
    SHOWN.fetch_add(u64::from(state.num_frames_actually_presented), Relaxed);
    let before = FG_STATUS.swap(state.status, Relaxed);
    if state.status != before {
        tracing::warn!(
            status = format_args!("{:#x}", state.status),
            "Streamline: DLSS Frame Generation status changed (0 ok, 1 output too small, 2 Reflex not seen, 4 HDR format, 8 constants invalid, 16 back buffer index not asked)"
        );
    }
}

/// Before the swap chain's buffers are made again: frame generation off
/// (asked on again at the next present).
pub(crate) fn resizing() {
    if !live() {
        return;
    }
    crate::dlssfg::clear_streamline_history();
    let Some(set_options) = FUNCTIONS.get().and_then(|f| f.dlssg_set_options) else { return };
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = state.as_mut().filter(|s| s.on) {
        let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
        let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
        // SAFETY: filled options.
        unsafe { set_options(&viewport, &options) };
        s.on = false;
        s.generated = 0;
        s.dynamic = false;
        s.target = 0;
        s.ui_recomp = false;
        s.color_size = [0, 0];
        s.previous_sizes = None;
        FG_PER.store(1, Relaxed);
        QUIET.store(0, Relaxed);
    }
}

/// Frames shown for each of the title's, as DLSS-G last said (1: none
/// generated).
pub fn shown_per_frame() -> u32 {
    if live() { FG_PER.load(Relaxed) } else { 1 }
}

/// Streamline's frame generation as the performance overlay shows it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Generating {
    /// Not asked for, or Streamline is not in.
    Off,
    /// Asked for, but DLSS-G is off for now (a menu, a load, frames
    /// without inputs) or showed only the title's frame at the last present.
    Paused,
    /// DLSS-G shows generated frames.
    On,
}

/// What Streamline's frame generation does now.
pub(crate) fn generating() -> Generating {
    if !live() || crate::dlssfg::asked_count() == 0 {
        return Generating::Off;
    }
    let on = STATE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| s.on);
    if on && FG_PER.load(Relaxed) > 1 { Generating::On } else { Generating::Paused }
}

/// The GPU-profile name of the timestamp bracket around the swap chain's
/// Present. With Streamline's DLSS-G on, its frame generation runs inside
/// that Present on our queue, so the bracket is frame generation (native
/// DLSS-G work and its queue waits), not larp's present or overlay; those
/// are the separate "layer: the present's copy" list.
pub(crate) const PRESENT_MARK: &str = "present: swap chain Present";
pub(crate) const PRESENT_MARK_DLSSG: &str = "frame generation: DLSS-G inside Streamline's swap chain Present";

pub(crate) fn present_mark_for(dlssg_on: bool) -> &'static str {
    if dlssg_on { PRESENT_MARK_DLSSG } else { PRESENT_MARK }
}

/// The bracket's name for the present about to be made.
pub(crate) fn present_mark() -> &'static str {
    let on = live()
        && crate::dlssfg::asked_count() != 0
        && STATE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| s.on);
    present_mark_for(on)
}

/// DLSS-G's status after the last present, as `after_present` read it.
pub(crate) fn last_status() -> u32 {
    FG_STATUS.load(Relaxed)
}

/// The frames DLSS-G showed so far, the title's own among them.
pub(crate) fn shown() -> u64 {
    SHOWN.load(Relaxed)
}

/// For the layer's menu: what Streamline does, or why it does not.
pub(crate) fn status() -> Option<String> {
    if !backend_streamline() {
        return None;
    }
    if let Some(why) = WHY_NOT.get() {
        return Some(format!("Streamline: {why}."));
    }
    if !live() {
        return Some("Streamline: not in (see the log).".to_owned());
    }
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let mut said = match state.as_ref() {
        Some(s) if s.on && s.dynamic => {
            let target = f32::from_bits(s.target);
            let asked = crate::dlssfg::target_fps();
            let hz = DISPLAY_HZ.load(Relaxed);
            let aim = match (target > 0.0, hz) {
                (true, _) if asked > target + 0.5 => format!("{target:.0} fps (asked {asked:.0}; the display refreshes at {hz} Hz)"),
                (true, _) => format!("{target:.0} fps"),
                (false, 0) => "the display's refresh rate".to_owned(),
                (false, hz) => format!("the display's refresh rate ({hz} Hz)"),
            };
            format!("DLSS-G through Streamline: dynamic, aiming at {aim} (shown {}x).", FG_PER.load(Relaxed))
        }
        Some(s) if s.on && refused(QUIET.load(Relaxed), crate::mfg::optiscaler().is_some()) => format!(
            "DLSS-G through Streamline: {}x asked, but no generated frame is shown (the generator did not start: {REFUSED_ADVICE}).",
            s.generated + 1
        ),
        Some(s) if s.on => format!(
            "DLSS-G through Streamline: {}x{} (shown {}x).",
            s.generated + 1,
            if crate::dlssfg::dynamic_asked() { ", fixed: dynamic not offered here" } else { "" },
            FG_PER.load(Relaxed)
        ),
        _ => "DLSS-G through Streamline: off (on at the next frame with the upscaler's inputs).".to_owned(),
    };
    drop(state);
    if let Some(note) = crate::mfg::status_note() {
        said.push(' ');
        said.push_str(&note);
    }
    Some(said)
}

/// A line for the frame-rate report.
#[allow(dead_code)]
pub(crate) fn line(frames: f64) {
    if !live() {
        return;
    }
    let presents = PRESENTS.swap(0, Relaxed);
    if presents == 0 {
        return;
    }
    tracing::debug!(
        "  Streamline frame generation: {presents} presents ({:.2} per title frame), {} tagged ({} with HUDLessColor), {} without inputs, {} frames shown by DLSS-G, status {:#x}",
        presents as f64 / frames.max(1.0),
        TAGGED.swap(0, Relaxed),
        HUDLESS_TAGGED.swap(0, Relaxed),
        UNTAGGED.swap(0, Relaxed),
        SHOWN.swap(0, Relaxed),
        FG_STATUS.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_plain_texture_of_the_back_buffers_size_and_format_is_tagged_as_it_is() {
        let size = [3840, 2160];
        let format = DXGI_FORMAT_R10G10B10A2_UNORM;
        let ring = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 3840,
            Height: 2160,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        assert!(laid_as_is(&ring, size, format));
        assert!(laid_as_is(&D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..ring }, size, format), "a copy's");
        let others = [
            D3D12_RESOURCE_DESC { Width: 1920, ..ring },
            D3D12_RESOURCE_DESC { Height: 2176, ..ring },
            D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R16G16B16A16_FLOAT, ..ring },
            D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R10G10B10A2_TYPELESS, ..ring },
            D3D12_RESOURCE_DESC { MipLevels: 2, ..ring },
            D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..ring },
            D3D12_RESOURCE_DESC { SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 }, ..ring },
            D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..ring },
        ];
        for other in others {
            assert!(!laid_as_is(&other, size, format), "{other:?}");
        }
        let sdr = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ..ring };
        assert!(laid_as_is(&sdr, size, DXGI_FORMAT_R8G8B8A8_UNORM));
        assert!(!laid_as_is(&sdr, size, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB));
    }

    #[test]
    fn the_dynamic_mode_is_limited_at_the_period_of_its_target() {
        // A 40 fps title at 3x and 4x: 120 and 160 shown, a rendered frame
        // every 25 ms, the title's own interval at a cap of 40.
        assert_eq!(dynamic_frame_limit_us(true, 120.0, 0), 8_333);
        assert_eq!(dynamic_frame_limit_us(true, 160.0, 0), 6_250);
        assert_eq!(dynamic_frame_limit_us(true, 160.0, 0) * 4, 25_000);
        // 60 fps at 2x.
        assert_eq!(dynamic_frame_limit_us(true, 120.0, 144), 8_333);
        // No target: the display's refresh rate, where it is known.
        assert_eq!(dynamic_frame_limit_us(true, 0.0, 144), 6_944);
        assert_eq!(dynamic_frame_limit_us(true, 0.0, 165), 6_061);
        assert_eq!(dynamic_frame_limit_us(true, 0.0, 0), 0);
        // The fixed count, or frame generation off: no limit of ours.
        assert_eq!(dynamic_frame_limit_us(false, 160.0, 144), 0);
        assert_eq!(dynamic_frame_limit_us(false, 0.0, 0), 0);
        assert_eq!(dynamic_frame_limit_us(true, f32::NAN, 0), 0);
        assert_eq!(dynamic_frame_limit_us(true, -60.0, 0), 0);
    }

    #[test]
    fn the_reflex_limit_waits_for_a_mode_and_follows_every_change() {
        hold_reflex_limit(6_250);
        assert_eq!(REFLEX_LIMIT_US.load(Relaxed), 6_250);
        // Without Streamline's functions the call fails, and no mode stands given.
        assert_eq!(reflex_set(1), -1);
        assert_eq!(*REFLEX_GIVEN.lock().unwrap(), None);
        hold_reflex_limit(8_333);
        assert_eq!(REFLEX_LIMIT_US.load(Relaxed), 8_333);
        hold_reflex_limit(0);
        assert_eq!(REFLEX_LIMIT_US.load(Relaxed), 0);
    }

    #[test]
    fn recomposition_outlasts_a_few_frames_without_the_interface() {
        assert!(keep_recomposing(true, false));
        assert!(!keep_recomposing(false, false));
        assert!(keep_recomposing(false, true));
        assert!(keep_recomposing(true, true));
    }

    /// Presents as in play: a third of them without the interface tagged,
    /// spread out, then a long run without it (a cut, a menu over the
    /// frame), then with it again. Recomposition changes once, when it
    /// first can: DLSS-G's options are set once, not on every run.
    #[test]
    fn recomposition_changes_once_through_runs_of_frames_without_the_interface() {
        let mut tagged: Vec<bool> = (0..3000).map(|i| (i * 7919) % 100 >= 31).collect();
        tagged.splice(1000..1000, std::iter::repeat_n(false, 600));
        tagged.extend(std::iter::repeat_n(true, 50));
        let mut on = false;
        let mut changes = 0;
        for both in tagged {
            let next = keep_recomposing(both, on);
            changes += u32::from(next != on);
            on = next;
        }
        assert!(on);
        assert_eq!(changes, 1);
    }

    #[test]
    fn a_barred_picture_is_its_part_of_the_back_buffer() {
        // 2560x1440 shown on 3440x1440: 1905.1 wide, centred.
        let w = 2560.0 * (2560.0 / 1440.0) / (3440.0 / 1440.0);
        let v = D3D12_VIEWPORT { TopLeftX: (2560.0 - w) / 2.0, TopLeftY: 0.0, Width: w, Height: 1440.0, MinDepth: 0.0, MaxDepth: 1.0 };
        let e = picture_extent(&v);
        assert_eq!((e.top, e.height), (0, 1440));
        assert!(e.width == 1905 || e.width == 1906, "{e:?}");
        assert!(e.left.abs_diff(2560 - e.left - e.width) <= 1, "{e:?}");
        // 2560x1440 shown on 1920x1200: 1296 high, 72 rows of bar above and below.
        let v = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 72.0, Width: 2560.0, Height: 1296.0, MinDepth: 0.0, MaxDepth: 1.0 };
        assert_eq!(picture_extent(&v), abi::Extent { top: 72, left: 0, width: 2560, height: 1296 });
        // No bars (a matching aspect, or LARP_STRETCH=1): the whole buffer, not an empty extent.
        assert_eq!(picture_in(None, [2560, 1440]), abi::Extent::sized([2560, 1440]));
        assert_eq!(picture_in(Some(v), [2560, 1440]), picture_extent(&v));
        // A viewport over all of it: the whole buffer too.
        let whole = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: 2560.0, Height: 1440.0, MinDepth: 0.0, MaxDepth: 1.0 };
        assert_eq!(picture_extent(&whole), abi::Extent::sized([2560, 1440]));
    }

    #[test]
    fn backend_variable_asks_streamline_only_by_its_names() {
        let asks = |v: &str| asks_streamline(Some(std::ffi::OsStr::new(v)));
        assert!(asks("streamline"));
        assert!(asks("sl"));
        assert!(asks("SL"));
        assert!(asks(" Streamline\r"));
        assert!(!asks_streamline(None), "unset");
        for v in ["ngx", "NGX", "", "streamlin", "1"] {
            assert!(!asks(v), "{v:?}");
        }
    }
    #[test]
    fn present_mark_names_dlssg_as_frame_generation_not_present() {
        use crate::gpuprof::report::Category;
        assert_eq!(Category::of(None, present_mark_for(true)), Category::FrameGeneration);
        assert_eq!(Category::of(None, present_mark_for(false)), Category::Present);
        assert_eq!(Category::of(None, "layer: the present's copy"), Category::Present);
    }

    /// #4478: MFG Unlocker's own start failed on an RTX 3070; Streamline
    /// took the options and every present showed the title's frame alone.
    #[test]
    fn a_generator_that_never_shows_a_frame_is_said_once_and_not_with_optiscaler() {
        let mut quiet = 0;
        let mut said = 0;
        for _ in 0..QUIET_PRESENTS * 3 {
            let (next, say) = quiet_step(quiet, 1);
            quiet = next;
            said += u32::from(say);
        }
        assert_eq!(said, 1, "said once");
        assert!(refused(quiet, false));
        assert!(!refused(quiet, true), "OptiScaler's frames are not in DLSS-G's count");
        assert!(!refused(QUIET_PRESENTS - 1, false));
        // DLSS-G says 0 before its first present: counted like 1.
        assert_eq!(quiet_step(5, 0), (6, false));
        // A generated frame shown starts the count anew, and it is said again later.
        assert_eq!(quiet_step(quiet, 3), (0, false));
        assert_eq!(quiet_step(QUIET_PRESENTS - 1, 1), (QUIET_PRESENTS, true));
        assert_eq!(quiet_step(u32::MAX, 1), (u32::MAX, false));
    }

    #[test]
    fn plugin_search_paths_includes_distinct_dlss_folder_second() {
        let sl = Path::new(r"C:\Larp\bin\streamline");
        let dlss = Path::new(r"C:\Larp\bin\dlss");
        let paths = plugin_search_paths(sl, Some(dlss));
        assert_eq!(paths.len(), 2);
        assert!(same_path(&paths[0], sl));
        assert!(same_path(&paths[1], dlss));
    }

    #[test]
    fn plugin_search_paths_deduplicates_same_folder_and_omits_none() {
        let sl = Path::new(r"C:\Larp\bin\streamline");
        let sl_variant = Path::new(r"c:/larp/bin/streamline/");
        assert_eq!(plugin_search_paths(sl, Some(sl_variant)).len(), 1);
        assert_eq!(plugin_search_paths(sl, None).len(), 1);
    }

    #[test]
    fn kept_limit_scales_with_swapchain_buffers_and_saturates() {
        assert_eq!(kept_limit(0), 2);
        assert_eq!(kept_limit(2), 4);
        assert_eq!(kept_limit(4), 6);
        assert_eq!(kept_limit(u32::MAX), (u32::MAX as usize).saturating_add(2));
    }

    #[test]
    fn suppresses_only_wine_rsync_dynamic_mfg_noise() {
        assert!(is_wine_rsync_mfg_noise(
            "[20-14-47][streamline][error][tid:612][3s:687ms:391us]rsync.cpp:660[setDynamicMFGParams] RSYNC: setDynamicMFGParams failed with status 1"
        ));
        assert!(!is_wine_rsync_mfg_noise(
            "generic.cpp:1408[setReflexSyncFG] NvAPI_D3D_SetReflexSync(...) failed error -3"
        ));
        assert!(!is_wine_rsync_mfg_noise(
            "sl.dlss_g: DLSS Frame Generation present failed"
        ));
    }
}
