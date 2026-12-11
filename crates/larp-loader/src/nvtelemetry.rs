//! NVIDIA's telemetry library in this process: `LARP_NV_TELEMETRY`.
//!
//! The DLSS runtime loads `NvTelemetryAPI64.dll` (and with it
//! `NvTelemetryBridge64.dll`) into the game. On a machine where its pipe's
//! server is not there, one of its threads spins on connecting to it
//! (`WaitNamedPipeW` and `CreateFileW` of the pipe, back to back): measured
//! on windy at 0.68 of a logical core for as long as the game runs.
//!
//! - `idle`: that thread (any thread that starts in `NvTelemetryAPI64.dll`)
//!   runs at idle priority, so it takes only time no other thread wants. A
//!   watcher looks for such threads every two seconds.
//! - `block`: loads of the two libraries are refused in this process
//!   (`LdrLoadDll` answers `STATUS_DLL_NOT_FOUND`), so the thread is never
//!   made. Placed only over the `LdrLoadDll` code it knows; elsewhere it says
//!   so and the switch does nothing.
//! - unset (the default): nothing.
//!
//! Neither touches anything outside this process.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::Threading::{
    GetThreadPriority, OpenThread, SetThreadPriority, THREAD_PRIORITY_IDLE,
    THREAD_QUERY_INFORMATION, THREAD_SET_INFORMATION,
};

/// What `LARP_NV_TELEMETRY` asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Idle,
    Block,
}

/// `LARP_NV_TELEMETRY`'s value; `None` for unset, empty or another word.
pub(crate) fn mode_of(value: Option<&str>) -> Option<Mode> {
    match value?.trim().to_ascii_lowercase().as_str() {
        "idle" => Some(Mode::Idle),
        "block" => Some(Mode::Block),
        _ => None,
    }
}

/// The libraries `block` refuses, by file name (any case, any folder).
const BLOCKED: [&str; 2] = ["nvtelemetryapi64.dll", "nvtelemetrybridge64.dll"];

/// Whether `name` (a path or a file name, UTF-16) is one of [`BLOCKED`].
pub(crate) fn blocked_name(name: &[u16]) -> bool {
    let file = match name
        .iter()
        .rposition(|&c| c == u16::from(b'\\') || c == u16::from(b'/'))
    {
        Some(at) => &name[at + 1..],
        None => name,
    };
    BLOCKED.iter().any(|b| {
        b.len() == file.len()
            && b.bytes()
                .zip(file)
                .all(|(b, &c)| u8::try_from(c).is_ok_and(|c| c.to_ascii_lowercase() == b))
    })
}

/// Reads `LARP_NV_TELEMETRY` and does what it asks. Call it before anything
/// loads the DLSS runtime.
pub fn nv_telemetry_from_env() {
    let value = std::env::var("LARP_NV_TELEMETRY").ok();
    match mode_of(value.as_deref()) {
        Some(Mode::Idle) => start_idle_watcher(),
        Some(Mode::Block) => place_block(),
        None => {
            if let Some(v) = value.filter(|v| !v.trim().is_empty()) {
                tracing::warn!(
                    value = v,
                    "nv telemetry: LARP_NV_TELEMETRY is idle or block; nothing done"
                );
            }
        }
    }
}

// ----------------------------------------------------------------------------
// idle

/// Threads set to idle priority so far.
static IDLED: AtomicU32 = AtomicU32::new(0);

fn start_idle_watcher() {
    tracing::info!(
        "nv telemetry: threads of NvTelemetryAPI64.dll run at idle priority (LARP_NV_TELEMETRY=idle)"
    );
    let spawned = std::thread::Builder::new()
        .name("larp nv telemetry watch".into())
        .spawn(|| {
            let mut done = std::collections::HashSet::new();
            loop {
                idle_threads_of("nvtelemetryapi64.dll", &mut done);
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "nv telemetry: the watcher could not start");
    }
}

/// Sets every thread that starts in the module named `module` (lower case)
/// and is not in `done` to idle priority; returns the threads it set.
pub(crate) fn idle_threads_of(module: &str, done: &mut std::collections::HashSet<u32>) -> Vec<u32> {
    let mut set = Vec::new();
    for tid in crate::sampler::thread_ids(0) {
        if done.contains(&tid) {
            continue;
        }
        // SAFETY: opens a thread of this process.
        let thread: HANDLE =
            unsafe { OpenThread(THREAD_QUERY_INFORMATION | THREAD_SET_INFORMATION, 0, tid) };
        if thread.is_null() {
            continue;
        }
        let start = crate::stacks::start_of(thread);
        let in_module = crate::crash::locate(start)
            .split('+')
            .next()
            .is_some_and(|m| m.eq_ignore_ascii_case(module));
        if in_module {
            done.insert(tid);
            // SAFETY: an open thread handle with THREAD_SET_INFORMATION.
            let ok = unsafe { SetThreadPriority(thread, THREAD_PRIORITY_IDLE) } != 0;
            // SAFETY: as above, with THREAD_QUERY_INFORMATION.
            let now = unsafe { GetThreadPriority(thread) };
            if ok {
                set.push(tid);
                IDLED.fetch_add(1, Ordering::Relaxed);
            }
            tracing::info!(
                tid,
                start = %crate::crash::locate(start),
                priority = now,
                ok,
                "nv telemetry: a thread of {module} set to idle priority"
            );
        }
        // SAFETY: opened above.
        unsafe { CloseHandle(thread) };
    }
    set
}

// ----------------------------------------------------------------------------
// block

/// `LdrLoadDll`'s first instructions on the builds `block` knows:
/// `mov r11, rsp; mov [r11+0x10], rbx` (Windows 11 24H2/25H2 ntdll, windy's).
const LDR_LOAD_DLL_ENTRY: [u8; 7] = [0x4c, 0x8b, 0xdc, 0x49, 0x89, 0x5b, 0x10];

/// `STATUS_DLL_NOT_FOUND`.
const DLL_NOT_FOUND: i32 = 0xC000_0135_u32 as i32;

/// `UNICODE_STRING`.
#[repr(C)]
pub(crate) struct UnicodeString {
    pub(crate) length: u16,
    pub(crate) maximum: u16,
    pub(crate) buffer: *const u16,
}

type LdrLoadDll = unsafe extern "system" fn(
    path: *const u16,
    characteristics: *const u32,
    name: *const UnicodeString,
    handle: *mut *mut c_void,
) -> i32;

/// The function as it was (`crate::detour`'s copy).
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// Loads refused so far.
static REFUSED: AtomicU32 = AtomicU32::new(0);

/// The words of a `UNICODE_STRING`, if it has any.
///
/// # Safety
/// `name` is null or points at a `UNICODE_STRING` whose buffer holds
/// `length` bytes.
unsafe fn words<'a>(name: *const UnicodeString) -> Option<&'a [u16]> {
    // SAFETY: by contract.
    let name = unsafe { name.as_ref() }?;
    if name.buffer.is_null() {
        return None;
    }
    // SAFETY: by contract.
    Some(unsafe { std::slice::from_raw_parts(name.buffer, usize::from(name.length) / 2) })
}

/// What `LdrLoadDll` answers with `block` placed: a refusal for the
/// telemetry libraries, else `original`'s answer.
///
/// # Safety
/// `LdrLoadDll`'s contract; `original` is `LdrLoadDll` as it was.
pub(crate) unsafe fn load_or_refuse(
    original: LdrLoadDll,
    path: *const u16,
    characteristics: *const u32,
    name: *const UnicodeString,
    handle: *mut *mut c_void,
) -> i32 {
    // SAFETY: the loader's own argument.
    if unsafe { words(name) }.is_some_and(blocked_name) {
        if !handle.is_null() {
            // SAFETY: the caller's out pointer.
            unsafe { *handle = std::ptr::null_mut() };
        }
        // Nothing that allocates or logs here: the loader lock may be held.
        REFUSED.fetch_add(1, Ordering::Relaxed);
        return DLL_NOT_FOUND;
    }
    // SAFETY: forwarded.
    unsafe { original(path, characteristics, name, handle) }
}

unsafe extern "system" fn hook(
    path: *const u16,
    characteristics: *const u32,
    name: *const UnicodeString,
    handle: *mut *mut c_void,
) -> i32 {
    // SAFETY: set before the detour was placed; `LdrLoadDll`'s signature.
    let original: LdrLoadDll = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    // SAFETY: forwarded.
    unsafe { load_or_refuse(original, path, characteristics, name, handle) }
}

fn place_block() {
    let ntdll: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
    // SAFETY: ntdll is always loaded; plain look-ups.
    let target = unsafe {
        let module = GetModuleHandleW(ntdll.as_ptr());
        GetProcAddress(module, c"LdrLoadDll".as_ptr().cast())
    };
    let Some(target) = target else {
        tracing::warn!("nv telemetry: LdrLoadDll not found; LARP_NV_TELEMETRY=block does nothing");
        return;
    };
    // SAFETY: LdrLoadDll's start, whose first seven bytes on the builds named
    // are two whole instructions with no branch and nothing RIP-relative;
    // `hook` has its signature and lives as long as the process. Placed at the
    // start of the run, before the DLSS runtime or the title load anything.
    let placed = unsafe {
        crate::detour::detour(
            target as usize,
            &LDR_LOAD_DLL_ENTRY,
            &[],
            hook as *const () as usize,
            &ORIGINAL,
        )
    };
    match placed {
        Ok(()) => {
            tracing::info!(
                "nv telemetry: loads of NvTelemetryAPI64.dll and NvTelemetryBridge64.dll are refused (LARP_NV_TELEMETRY=block)"
            );
            std::thread::Builder::new()
                .name("larp nv telemetry say".into())
                .spawn(|| {
                    let mut said = 0;
                    loop {
                        std::thread::sleep(std::time::Duration::from_secs(5));
                        let now = REFUSED.load(Ordering::Relaxed);
                        if now != said {
                            tracing::info!(refused = now, "nv telemetry: loads refused so far");
                            said = now;
                        }
                    }
                })
                .ok();
        }
        Err(e) => {
            tracing::warn!(error = %e, "nv telemetry: LdrLoadDll is not the code block knows; LARP_NV_TELEMETRY=block does nothing")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    #[test]
    fn mode_reads_its_two_words_in_any_case() {
        assert_eq!(mode_of(Some("idle")), Some(Mode::Idle));
        assert_eq!(mode_of(Some(" BLOCK ")), Some(Mode::Block));
        for other in [
            None,
            Some(""),
            Some("1"),
            Some("on"),
            Some("off"),
            Some("blocked"),
        ] {
            assert_eq!(mode_of(other), None, "{other:?}");
        }
    }

    #[test]
    fn blocked_name_matches_the_two_libraries_by_file_name_only() {
        for yes in [
            r"C:\Program Files\NVIDIA Corporation\NvTelemetry\NvTelemetryAPI64.dll",
            r"NVTELEMETRYAPI64.DLL",
            r"c:/x/nvtelemetrybridge64.dll",
            r"\??\C:\Program Files\NVIDIA Corporation\NvTelemetry\NvTelemetryBridge64.dll",
        ] {
            assert!(blocked_name(&w(yes)), "{yes}");
        }
        for no in [
            r"C:\Windows\System32\nvapi64.dll",
            r"NvTelemetryAPI64.dll.bak",
            r"C:\NvTelemetryAPI64.dll\other.dll",
            r"NvTelemetryAPI32.dll",
            r"xNvTelemetryAPI64.dll",
            "",
        ] {
            assert!(!blocked_name(&w(no)), "{no}");
        }
    }

    static FORWARDED: AtomicU32 = AtomicU32::new(0);

    unsafe extern "system" fn fake(
        _: *const u16,
        _: *const u32,
        _: *const UnicodeString,
        handle: *mut *mut c_void,
    ) -> i32 {
        FORWARDED.fetch_add(1, Ordering::SeqCst);
        // SAFETY: the test's out pointer.
        unsafe { *handle = 0x1234 as *mut c_void };
        0
    }

    fn call(name: &str) -> (i32, usize) {
        let words = w(name);
        let s = UnicodeString {
            length: (words.len() * 2) as u16,
            maximum: (words.len() * 2) as u16,
            buffer: words.as_ptr(),
        };
        let mut handle = 0x9999 as *mut c_void;
        // SAFETY: a valid UNICODE_STRING and out pointer; `fake` has the signature.
        let status =
            unsafe { load_or_refuse(fake, std::ptr::null(), std::ptr::null(), &s, &mut handle) };
        (status, handle as usize)
    }

    #[test]
    fn refused_loads_never_reach_the_loader_and_others_pass_through() {
        let before = FORWARDED.load(Ordering::SeqCst);
        assert_eq!(
            call(r"C:\Program Files\NVIDIA Corporation\NvTelemetry\NvTelemetryAPI64.dll"),
            (DLL_NOT_FOUND, 0)
        );
        assert_eq!(call("NvTelemetryBridge64.dll"), (DLL_NOT_FOUND, 0));
        assert_eq!(FORWARDED.load(Ordering::SeqCst), before);
        assert_eq!(call(r"C:\Windows\System32\nvapi64.dll"), (0, 0x1234));
        assert_eq!(FORWARDED.load(Ordering::SeqCst), before + 1);
    }

    #[test]
    fn a_null_name_passes_through() {
        let before = FORWARDED.load(Ordering::SeqCst);
        let mut handle = std::ptr::null_mut();
        // SAFETY: a null name (the loader's own check answers it) and an out pointer.
        let status = unsafe {
            load_or_refuse(
                fake,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &mut handle,
            )
        };
        assert_eq!(status, 0);
        assert_eq!(FORWARDED.load(Ordering::SeqCst), before + 1);
    }

    /// A busy thread started in this test's own module is found by its start
    /// module and set to idle priority, once.
    #[test]
    fn a_thread_starting_in_the_named_module_goes_to_idle_priority_once() {
        let module = crate::crash::locate(
            a_thread_starting_in_the_named_module_goes_to_idle_priority_once as *const () as usize,
        )
        .split('+')
        .next()
        .unwrap()
        .to_ascii_lowercase();
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = {
            let stop = std::sync::Arc::clone(&stop);
            std::thread::spawn(move || {
                // SAFETY: plain query.
                tx.send(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() })
                    .unwrap();
                while !stop.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                // SAFETY: the current thread's pseudo handle.
                unsafe {
                    GetThreadPriority(windows_sys::Win32::System::Threading::GetCurrentThread())
                }
            })
        };
        let tid = rx.recv().unwrap();
        let mut done = std::collections::HashSet::new();
        let set = idle_threads_of(&module, &mut done);
        assert!(
            done.contains(&tid),
            "the worker (start in {module}) was not found"
        );
        assert!(set.contains(&tid));
        assert!(
            !idle_threads_of(&module, &mut done).contains(&tid),
            "a thread is set once"
        );
        stop.store(true, Ordering::Relaxed);
        assert_eq!(worker.join().unwrap(), THREAD_PRIORITY_IDLE);
    }
}
