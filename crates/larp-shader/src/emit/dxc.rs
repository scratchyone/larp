//! DXC's LLVM optimizer over the emitted module, opt-in
//! (`LARP_OPT_DXC_O3=1`, [`DXC_O3`]): those of the passes `dxc -O3` runs
//! on DXIL once it is generated that pay off here ([`PIPELINE`]), in
//! process through `IDxcOptimizer`
//! (`dxcompiler.dll`, or `libdxcompiler.so` off Windows), before the
//! container is hashed. The module goes in as [`Module::write_for_dxc`]
//! writes it (the wave, quad and implicit-derivative operations
//! `convergent` and `noduplicate`).
//! The result is kept only when DXC's own validator accepts the container
//! it makes; otherwise, or without the library, the shader is the one the
//! lowering made.
//!
//! The library is `LARP_DXCOMPILER` if set, else `dxcompiler.dll`
//! (`libdxcompiler.so`) wherever the loader finds it, else (Windows) the
//! newest Windows SDK's.
//!
//! [`DXC_O3`]: super::bitcode::opt::DXC_O3
//! [`Module::write_for_dxc`]: super::bitcode::Module::write_for_dxc

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::Instant;

use super::validator::{Blob, Guid, Hresult, Object, method, release};

/// The passes: of those `dxc -O3` runs once the module is DXIL (`dxc
/// -Odump`, DXC 1.10), the ones that pay off on what the lowering and its
/// own clean-up leave, measured pass by pass on the hottest shaders:
/// instruction combining without sinking and control flow simplification,
/// twice, with constant propagation between. Left out: value numbering
/// (`-gvn`, `-early-cse`) and loop-invariant code motion, which only keep
/// values live longer than the lowering's rematerialization does;
/// instruction sinking, which moves work into control flow fewer lanes
/// take; and the passes that find nothing here. Last, loop
/// simplification gives every loop one latch again where control flow
/// simplification merged a loop's back edges (dxil-spirv needs one,
/// `Module::single_latches`).
pub const PIPELINE: &[&str] = &[
    "-targetlibinfo",
    "-instcombine,NoSink=1",
    "-simplifycfg",
    "-sccp",
    "-instcombine,NoSink=1",
    "-simplifycfg",
    "-dce",
    "-loop-simplify",
];

/// `IDxcOptimizer` and its class, and the validator's.
const CLSID_DXC_OPTIMIZER: Guid = Guid(
    0xae2c_d79f,
    0xcc22,
    0x453f,
    [0x9b, 0x6b, 0xb1, 0x24, 0xe7, 0xa5, 0x20, 0x4c],
);
const IID_IDXC_OPTIMIZER: Guid = Guid(
    0x2574_0e2e,
    0x9cba,
    0x401b,
    [0x91, 0x19, 0x4f, 0xb4, 0x2f, 0x39, 0xf2, 0x70],
);
const CLSID_DXC_VALIDATOR: Guid = Guid(
    0x8ca3_e215,
    0xf728,
    0x4cf3,
    [0x8c, 0xdd, 0x88, 0xaf, 0x91, 0x75, 0x87, 0xa1],
);
const IID_IDXC_VALIDATOR: Guid = Guid(
    0xa6e8_2bd2,
    0x1fd7,
    0x4826,
    [0x98, 0x11, 0x28, 0x57, 0xe7, 0x97, 0xf4, 0x9a],
);

type CreateInstance = unsafe extern "system" fn(*const Guid, *const Guid, *mut *mut c_void) -> Hresult;

/// `wchar_t`: what `LPCWSTR` points at.
#[cfg(windows)]
type WChar = u16;
#[cfg(not(windows))]
type WChar = u32;

fn wide(s: &str) -> Vec<WChar> {
    #[cfg(windows)]
    let w: Vec<WChar> = s.encode_utf16().chain([0]).collect();
    #[cfg(not(windows))]
    let w: Vec<WChar> = s.chars().map(u32::from).chain([0]).collect();
    w
}

struct Library {
    create: CreateInstance,
    path: String,
}

/// The library, loaded once.
fn library() -> Result<&'static Library, &'static str> {
    static LIBRARY: OnceLock<Result<Library, String>> = OnceLock::new();
    LIBRARY.get_or_init(load).as_ref().map_err(String::as_str)
}

fn candidates() -> Vec<String> {
    let mut names = Vec::new();
    if let Some(p) = std::env::var_os("LARP_DXCOMPILER").filter(|p| !p.is_empty()) {
        names.push(p.to_string_lossy().into_owned());
    }
    #[cfg(windows)]
    {
        names.push("dxcompiler.dll".into());
        let kits = std::path::Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut versions: Vec<_> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .map(|e| e.path().join(r"x64\dxcompiler.dll"))
            .filter(|p| p.exists())
            .collect();
        versions.sort();
        names.extend(versions.pop().map(|p| p.display().to_string()));
    }
    #[cfg(not(windows))]
    names.push("libdxcompiler.so".into());
    names
}

#[cfg(windows)]
fn open(name: &str) -> Option<*const c_void> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    let w: Vec<u16> = name.encode_utf16().chain([0]).collect();
    // SAFETY: plain Win32 calls with NUL-terminated names.
    unsafe {
        let module = LoadLibraryW(w.as_ptr());
        if module.is_null() {
            return None;
        }
        GetProcAddress(module, c"DxcCreateInstance".as_ptr().cast()).map(|f| f as *const c_void)
    }
}

#[cfg(not(windows))]
fn open(name: &str) -> Option<*const c_void> {
    use std::ffi::{CString, c_char, c_int};
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: c_int = 2;
    let name = CString::new(name).ok()?;
    // SAFETY: dlopen and dlsym with NUL-terminated names; the library stays loaded.
    unsafe {
        let handle = dlopen(name.as_ptr(), RTLD_NOW);
        if handle.is_null() {
            return None;
        }
        let f = dlsym(handle, c"DxcCreateInstance".as_ptr());
        (!f.is_null()).then_some(f.cast_const())
    }
}

fn load() -> Result<Library, String> {
    let names = candidates();
    for name in &names {
        if let Some(f) = open(name) {
            // SAFETY: `DxcCreateInstance`'s signature.
            let create: CreateInstance = unsafe { std::mem::transmute(f) };
            return Ok(Library {
                create,
                path: name.clone(),
            });
        }
    }
    Err(format!("no DXC compiler library ({})", names.join(", ")))
}

/// Where the library was loaded from, or why it was not.
pub fn library_status() -> Result<&'static str, &'static str> {
    library().map(|l| l.path.as_str())
}

/// One thread's optimizer and validator.
struct Objects {
    optimizer: Object,
    validator: Object,
}

impl Drop for Objects {
    fn drop(&mut self) {
        // SAFETY: we own one reference of each.
        unsafe {
            release(self.optimizer);
            release(self.validator);
        }
    }
}

fn create(lib: &Library, clsid: &Guid, iid: &Guid) -> Result<Object, String> {
    let mut object = std::ptr::null_mut();
    // SAFETY: `DxcCreateInstance` with valid GUIDs and an out pointer.
    let hr = unsafe { (lib.create)(clsid, iid, &mut object) };
    if hr < 0 || object.is_null() {
        return Err(format!("DxcCreateInstance failed: {hr:#x}"));
    }
    Ok(object.cast())
}

thread_local! {
    static OBJECTS: RefCell<Option<Objects>> = const { RefCell::new(None) };
}

fn with_objects<T>(f: impl FnOnce(&Objects) -> Result<T, String>) -> Result<T, String> {
    OBJECTS.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let lib = library().map_err(str::to_owned)?;
            let optimizer = create(lib, &CLSID_DXC_OPTIMIZER, &IID_IDXC_OPTIMIZER)?;
            let validator = match create(lib, &CLSID_DXC_VALIDATOR, &IID_IDXC_VALIDATOR) {
                Ok(v) => v,
                Err(e) => {
                    // SAFETY: we own the optimizer's reference.
                    unsafe { release(optimizer) };
                    return Err(e);
                }
            };
            *slot = Some(Objects {
                optimizer,
                validator,
            });
        }
        f(slot.as_ref().expect("created"))
    })
}

/// The bytes of an `IDxcBlob` the caller owns, which it then releases.
unsafe fn take_blob(blob: Object) -> Vec<u8> {
    // SAFETY: IDxcBlob GetBufferPointer (3) and GetBufferSize (4).
    unsafe {
        let ptr: unsafe extern "system" fn(Object) -> *const u8 = method(blob, 3);
        let len: unsafe extern "system" fn(Object) -> usize = method(blob, 4);
        let (p, n) = (ptr(blob), len(blob));
        let bytes = if p.is_null() { Vec::new() } else { std::slice::from_raw_parts(p, n).to_vec() };
        release(blob);
        bytes
    }
}

/// The passes [`optimized`] runs: [`PIPELINE`] unless a benchmark set
/// others ([`set_passes`]).
static PASSES: RwLock<Option<Vec<String>>> = RwLock::new(None);

/// Runs `passes` in place of [`PIPELINE`] from now on (benchmarks and
/// pass-by-pass comparisons; the translation itself never calls it).
pub fn set_passes(passes: Option<Vec<String>>) {
    *PASSES.write().unwrap_or_else(|e| e.into_inner()) = passes;
}

/// How many passes the optimizer offers (`IDxcOptimizer::GetAvailablePassCount`).
pub fn available_passes() -> Result<u32, String> {
    with_objects(|o| {
        let mut n = 0u32;
        // SAFETY: GetAvailablePassCount (3) with an out pointer.
        let hr = unsafe {
            let count: unsafe extern "system" fn(Object, *mut u32) -> Hresult = method(o.optimizer, 3);
            count(o.optimizer, &mut n)
        };
        if hr < 0 { Err(format!("GetAvailablePassCount failed: {hr:#x}")) } else { Ok(n) }
    })
}

/// DXC's optimizer over a DXIL program part (header and bitcode): the
/// bitcode it gives back.
pub fn run_optimizer(program: &[u8], passes: &[&str]) -> Result<Vec<u8>, String> {
    let options: Vec<Vec<WChar>> = passes.iter().map(|p| wide(p)).collect();
    let pointers: Vec<*const WChar> = options.iter().map(|o| o.as_ptr()).collect();
    let mut input = program.to_vec();
    with_objects(|o| {
        let mut blob = Blob::new(&mut input);
        let mut module: Object = std::ptr::null_mut();
        // SAFETY: IDxcOptimizer::RunOptimizer (5): our blob, the options,
        // their count, the module out and no text out.
        let hr = unsafe {
            let run: unsafe extern "system" fn(Object, *mut Blob, *const *const WChar, u32, *mut Object, *mut Object) -> Hresult =
                method(o.optimizer, 5);
            run(o.optimizer, &mut blob, pointers.as_ptr(), pointers.len() as u32, &mut module, std::ptr::null_mut())
        };
        if hr < 0 || module.is_null() {
            if !module.is_null() {
                // SAFETY: we own the reference it gave.
                unsafe { release(module) };
            }
            return Err(format!("RunOptimizer failed: {hr:#x}"));
        }
        // SAFETY: the module blob is ours.
        Ok(unsafe { take_blob(module) })
    })
}

/// DXC's validator over a container: the error text if it rejects it.
pub fn validate(container: &[u8]) -> Result<(), String> {
    let mut bytes = container.to_vec();
    with_objects(|o| {
        let mut blob = Blob::new(&mut bytes);
        // SAFETY: IDxcValidator::Validate (3) without editing; then
        // IDxcOperationResult GetStatus (3) and GetErrorBuffer (5).
        unsafe {
            let mut result: Object = std::ptr::null_mut();
            let run: unsafe extern "system" fn(Object, *mut Blob, u32, *mut Object) -> Hresult = method(o.validator, 3);
            let hr = run(o.validator, &mut blob, 0, &mut result);
            if hr < 0 || result.is_null() {
                return Err(format!("Validate failed: {hr:#x}"));
            }
            let mut status = 0;
            let get_status: unsafe extern "system" fn(Object, *mut Hresult) -> Hresult = method(result, 3);
            get_status(result, &mut status);
            let mut text = String::new();
            if status < 0 {
                let mut errors: Object = std::ptr::null_mut();
                let get_errors: unsafe extern "system" fn(Object, *mut Object) -> Hresult = method(result, 5);
                if get_errors(result, &mut errors) >= 0 && !errors.is_null() {
                    text = String::from_utf8_lossy(&take_blob(errors)).trim_end_matches('\0').trim().into();
                }
                if text.is_empty() {
                    text = format!("rejected ({status:#x})");
                }
            }
            release(result);
            if status < 0 { Err(text) } else { Ok(()) }
        }
    })
}

/// Counts of [`optimized`]'s outcomes and the time it took, since start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    /// Shaders whose optimized container was kept.
    pub kept: u64,
    /// Shaders the validator rejected after optimization (the lowering's kept).
    pub rejected: u64,
    /// Shaders the optimizer failed on, or no library.
    pub failed: u64,
    /// Nanoseconds in the optimizer and in the validator.
    pub optimize_ns: u64,
    pub validate_ns: u64,
}

static KEPT: AtomicU64 = AtomicU64::new(0);
static REJECTED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static OPTIMIZE_NS: AtomicU64 = AtomicU64::new(0);
static VALIDATE_NS: AtomicU64 = AtomicU64::new(0);

/// The validator's first rejections (at most 64), one line each.
static REJECTIONS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// What the validator said of the first containers it rejected.
pub fn rejections() -> Vec<String> {
    REJECTIONS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn stats() -> Stats {
    Stats {
        kept: KEPT.load(Relaxed),
        rejected: REJECTED.load(Relaxed),
        failed: FAILED.load(Relaxed),
        optimize_ns: OPTIMIZE_NS.load(Relaxed),
        validate_ns: VALIDATE_NS.load(Relaxed),
    }
}

/// The container `build` makes of DXC's optimization of `program` (a DXIL
/// program part), when the optimizer runs and the validator accepts it.
pub(crate) fn optimized(program: &[u8], build: impl Fn(&[u8]) -> Vec<u8>) -> Option<Vec<u8>> {
    let _zone = larp_tracy::zone!("shader: dxc optimize");
    let custom = PASSES.read().unwrap_or_else(|e| e.into_inner()).clone();
    let passes: Vec<&str> = match &custom {
        Some(p) => p.iter().map(String::as_str).collect(),
        None => PIPELINE.to_vec(),
    };
    let t = Instant::now();
    let bitcode = run_optimizer(program, &passes);
    OPTIMIZE_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    let Ok(bitcode) = bitcode else {
        FAILED.fetch_add(1, Relaxed);
        return None;
    };
    let kind = u32::from_le_bytes(program.get(..4)?.try_into().ok()?);
    let container = build(&super::container::program(kind, &bitcode));
    let t = Instant::now();
    let valid = validate(&container);
    VALIDATE_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    match valid {
        Ok(()) => {
            KEPT.fetch_add(1, Relaxed);
            Some(container)
        }
        Err(text) => {
            REJECTED.fetch_add(1, Relaxed);
            let mut seen = REJECTIONS.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 64 {
                seen.push(text.lines().map(str::trim).collect::<Vec<_>>().join(" | "));
            }
            None
        }
    }
}
