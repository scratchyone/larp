//! `LARP_BENCH_SEED=<u64>` (decimal or `0x` hex; off without it): the
//! randomness GTA VI 1.0.2.1 takes from outside itself, and its wall clock,
//! made the same on every boot, for A/B runs of a bench route in a live
//! world.
//!
//! What the title draws on (read from the 1.0.2.1 executable: its imports,
//! the call sites of each, and every `rdrand`, `rdseed`, `rdtsc` and
//! `rdtscp` in its code, of which there are none):
//!
//! - `srand(_time64(NULL))`, once, at `+0x23cefb0`: the C runtime's `rand`
//!   (28 calls in 26 functions) on that thread. Here `srand` is given a
//!   value made from the seed instead of the time.
//! - `std::random_device` (`MSVCP140!?_Random_device@std@@YAIXZ`), once,
//!   at `+0x415e794`: the seed of a global `std::mt19937` (`+0x99fd808`)
//!   whose draws become uniform doubles (`+0x1cc3e30`, `+0x5a093d0`). Here
//!   it comes from the seed.
//! - `BCryptGenRandom`, one place (`+0x216b40b`), and `CoCreateGuid`, two
//!   (`+0x3db73f5`, `+0x55f385f`): from the seed.
//! - The wall clock: `_time64` (9 places), `GetSystemTimeAsFileTime` (2),
//!   `GetSystemTimePreciseAsFileTime` (1), `GetSystemTime` (2),
//!   `GetLocalTime` (2), `_ftime64` (1), MSVCP140's `_Xtime_get_ticks` (1),
//!   and `GetTickCount64` (1): they start at [`ANCHOR_UNIX`] (UTC; local
//!   time is UTC too) and at [`ANCHOR_TICKS`], and run on from the moment
//!   this module was made.
//!
//! The streams are made from the seed, the function, the place in the
//! title that asks (its offset in the image) and how many times it has
//! asked, so the order the title's threads ask in does not matter. The
//! first request from each place is logged (`bench seed: <function> from
//! title+<offset>`).
//!
//! The world's clock under hot A/B laps ([`clock`]): only while
//! `crate::benchroute` flies laps for a hot A/B session (`LARP_HOTAB_DIR`
//! with a frame lock), and never otherwise, the places in the title that
//! read `QueryPerformanceCounter` exactly once a game frame read a clock
//! that steps by the same amount every frame, from where each lap starts.
//!
//! Otherwise left alone: `QueryPerformanceCounter` (285 calls in 186 functions, the
//! frame timer, larp's pacing and its game-time watch among them). None of
//! the functions that hold a random generator's constants (the 1664525 and
//! 48271 linear congruential generators, the Mersenne twister's) reads it,
//! or calls a function that does, so it seeds nothing; it does set how far
//! the world steps each frame, which no seed can pin. The world's own
//! generators keep their state in its objects. So the same seed makes the
//! title's inputs the same, and two boots' traffic still drifts apart as
//! their frame times and streaming differ.

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows_sys::Win32::Foundation::{FILETIME, SYSTEMTIME};

use crate::{HleExport, HleModule, hle_export, runtime};

/// The wall clock's start under a seed: 2026-06-01 12:00:00 UTC.
pub(crate) const ANCHOR_UNIX: i64 = 1_780_315_200;
/// `GetTickCount64`'s start under a seed (ms): an hour after "boot".
pub(crate) const ANCHOR_TICKS: u64 = 3_600_000;
/// Seconds from 1601-01-01 (FILETIME's epoch) to 1970-01-01.
const FILETIME_TO_UNIX: i64 = 11_644_473_600;

/// The module's name in the registry.
pub(crate) const NAME: &str = "benchseed";

/// The title's imports bound to this module, by name.
static BOUND: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Notes an import (or a GetProcAddress) the registry gave this module.
pub(crate) fn note_bound(name: &'static str) {
    let mut bound = BOUND.lock().unwrap_or_else(|e| e.into_inner());
    if !bound.contains(&name) {
        bound.push(name);
        tracing::debug!("bench seed: {name} bound");
    }
}

/// How many of this module's functions the title has been bound to.
pub fn bound() -> usize {
    BOUND.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// The seed, when `LARP_BENCH_SEED` gives one.
pub fn seed() -> Option<u64> {
    static SEED: OnceLock<Option<u64>> = OnceLock::new();
    *SEED.get_or_init(|| {
        let value = std::env::var("LARP_BENCH_SEED").ok()?;
        let parsed = parse_seed(&value);
        if parsed.is_none() && !value.trim().is_empty() {
            tracing::warn!(
                "LARP_BENCH_SEED={value:?} is not a whole number (decimal or 0x hex), not used"
            );
        }
        parsed
    })
}

fn parse_seed(value: &str) -> Option<u64> {
    let v = value.trim().replace('_', "");
    match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => v.parse().ok(),
    }
}

/// When the seeded clocks started.
fn start() -> Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    *START.get_or_init(Instant::now)
}

/// SplitMix64's finaliser.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// FNV-1a of a name, to keep each function's streams apart.
fn name_hash(name: &str) -> u64 {
    name.bytes().fold(0xCBF2_9CE4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    })
}

/// The bytes for the `n`th request of `what` from `site` under `seed`.
pub(crate) fn stream(seed: u64, what: &str, site: u64, n: u64, out: &mut [u8]) {
    let mut state = mix(seed ^ mix(name_hash(what) ^ mix(site ^ mix(n))));
    for chunk in out.chunks_mut(8) {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let word = mix(state).to_le_bytes();
        chunk.copy_from_slice(&word[..chunk.len()]);
    }
}

/// The title's place (its offset in the main image) that called the
/// function calling this; 0 when no caller is in the image.
fn site() -> u64 {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    let Some(base) = runtime::main_image() else {
        return 0;
    };
    let size = runtime::image_size(base);
    let mut frames = [std::ptr::null_mut::<c_void>(); 8];
    // SAFETY: fills at most `frames.len()` return addresses.
    let n = unsafe {
        RtlCaptureStackBackTrace(
            0,
            frames.len() as u32,
            frames.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    frames[..usize::from(n)]
        .iter()
        .map(|&f| f as usize)
        .find(|&f| (base..base + size).contains(&f))
        .map_or(0, |f| (f - base) as u64)
}

/// How many times each function was asked from each place (the streams'
/// counts).
static ASKED: Mutex<Option<HashMap<(&'static str, u64), u64>>> = Mutex::new(None);
/// The thread the title called `srand` on (0: not yet), and the value the
/// host's `srand` was given.
static SRAND_THREAD: AtomicU32 = AtomicU32::new(0);
static SRAND_GIVEN: AtomicU32 = AtomicU32::new(0);

/// A hot A/B lap starts (`crate::benchroute`, on the route's script
/// thread): every stream starts again from its first draw, and the C
/// runtime's `rand` is seeded again with the value the title's `srand` got,
/// when this is the thread it seeded (`rand`'s state is per thread). What
/// was done, for the log. The title's own generators' state (the global
/// `std::mt19937` among them) is not touched.
pub fn restart_for_lap() -> String {
    if seed().is_none() {
        return "no LARP_BENCH_SEED: nothing restarted".into();
    }
    let streams = ASKED.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map_or(0, |a| {
        let n = a.len();
        a.clear();
        n
    });
    let seeded = SRAND_THREAD.load(Relaxed);
    // SAFETY: no arguments.
    let here = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let rand = if seeded == 0 {
        "rand: the title has not called srand".to_owned()
    } else if seeded == here {
        match host_srand() {
            Some(host) => {
                let given = SRAND_GIVEN.load(Relaxed);
                host(given);
                format!("rand restarted (srand({given}) on thread {here})")
            }
            None => "rand not restarted: no host srand".to_owned(),
        }
    } else {
        // `rand`'s state is the seeding thread's: restarted there, at its
        // next QueryPerformanceCounter.
        let missed = RESEED.swap(true, Relaxed);
        format!(
            "rand to be restarted on thread {seeded} (the title's srand thread) at its next clock read{}",
            if missed { "; the last lap's restart never ran there" } else { "" }
        )
    };
    clock::lap_start();
    format!("{streams} seeded streams restarted; {rand}; {}; {}", mt_restart(), clock::state())
}

/// The title's global `std::mt19937` (its `std::random_device` seeds it):
/// MSVC's engine is a `_Circ_buf` of a 32-bit index then `2 * 624` words.
const MT_RVA: usize = 0x99f_d808;
const MT_BYTES: usize = 4 + 2 * 624 * 4;
/// The engine as it was when the first hot lap started.
static MT_KEPT: Mutex<Option<Vec<u8>>> = Mutex::new(None);

/// A hot lap starts: the title's `std::mt19937` kept at the first, put back
/// as it was then at every one after, so its draws repeat lap for lap. Only
/// where the first word is an index the engine can hold and the memory is
/// writable; what was done, for the log.
fn mt_restart() -> String {
    use windows_sys::Win32::System::Memory::{
        MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualQuery,
    };
    let Some(base) = runtime::main_image() else {
        return "mt19937: no title image".into();
    };
    let at = base + MT_RVA;
    if MT_RVA + MT_BYTES > runtime::image_size(base) {
        return "mt19937: outside the image".into();
    }
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query of our own process's memory.
    let got = unsafe { VirtualQuery(at as *const c_void, &mut info, std::mem::size_of_val(&info)) };
    let end = info.BaseAddress as usize + info.RegionSize;
    if got == 0 || end < at + MT_BYTES || !matches!(info.Protect, PAGE_READWRITE | PAGE_EXECUTE_READWRITE) {
        return format!("mt19937: title+{MT_RVA:#x} is not writable data (protect {:#x})", info.Protect);
    }
    // SAFETY: committed, writable memory of the title's image (checked above).
    let index = unsafe { (at as *const u32).read_unaligned() };
    if index as usize > 2 * 624 {
        return format!("mt19937: title+{MT_RVA:#x} starts with {index}, not an index; left alone");
    }
    let mut kept = MT_KEPT.lock().unwrap_or_else(|e| e.into_inner());
    match kept.as_ref() {
        None => {
            let mut bytes = vec![0u8; MT_BYTES];
            // SAFETY: as above; the engine's bytes.
            unsafe { std::ptr::copy_nonoverlapping(at as *const u8, bytes.as_mut_ptr(), MT_BYTES) };
            *kept = Some(bytes);
            format!("mt19937 kept (index {index})")
        }
        Some(bytes) => {
            // SAFETY: as above.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, MT_BYTES) };
            let was = u32::from_le_bytes(bytes[..4].try_into().unwrap_or_default());
            format!("mt19937 put back (index {index} -> {was})")
        }
    }
}

/// `rand` is to be seeded again on [`SRAND_THREAD`] ([`restart_for_lap`]).
static RESEED: AtomicBool = AtomicBool::new(false);

type Srand = extern "C" fn(u32);

fn host_srand() -> Option<Srand> {
    static HOST: OnceLock<Option<usize>> = OnceLock::new();
    // SAFETY: the host C runtime's `srand`.
    (*HOST.get_or_init(|| crate::host::function("ucrtbase.dll", "srand")))
        .map(|f| unsafe { std::mem::transmute::<usize, Srand>(f) })
}

/// Fills `out` for a request of `what` from the title.
fn fill(what: &'static str, out: &mut [u8]) {
    let Some(seed) = seed() else {
        return;
    };
    let site = site();
    let n = {
        let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
        let count = asked
            .get_or_insert_with(HashMap::new)
            .entry((what, site))
            .or_insert(0);
        *count += 1;
        *count - 1
    };
    if n == 0 {
        tracing::info!(
            "bench seed: {what} from title+{site:#x} ({} bytes): from the seed",
            out.len()
        );
    }
    stream(seed, what, site, n, out);
}

/// Logs the first use of a seeded clock.
fn clock_used(what: &'static str, first: &AtomicBool) {
    if !first.swap(true, Relaxed) {
        tracing::info!("bench seed: the title reads {what}: anchored");
    }
}

/// 100 ns units since the seeded clocks started.
fn elapsed_100ns() -> i64 {
    (start().elapsed().as_nanos() / 100) as i64
}

/// The seeded wall clock as a FILETIME count (100 ns since 1601, UTC).
pub(crate) fn filetime_at(elapsed_100ns: i64) -> u64 {
    ((ANCHOR_UNIX + FILETIME_TO_UNIX) * 10_000_000 + elapsed_100ns) as u64
}

/// The civil UTC date and time of a FILETIME count.
pub(crate) fn system_time(filetime: u64) -> SYSTEMTIME {
    let ms_total = filetime / 10_000;
    let secs = (ms_total / 1000) as i64 - FILETIME_TO_UNIX;
    let days = secs.div_euclid(86_400);
    let of_day = secs.rem_euclid(86_400);
    // Howard Hinnant's days_from_civil inverse.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    SYSTEMTIME {
        wYear: year as u16,
        wMonth: month as u16,
        // 1970-01-01 was a Thursday (4).
        wDayOfWeek: (days + 4).rem_euclid(7) as u16,
        wDay: day as u16,
        wHour: (of_day / 3600) as u16,
        wMinute: (of_day / 60 % 60) as u16,
        wSecond: (of_day % 60) as u16,
        wMilliseconds: (ms_total % 1000) as u16,
    }
}

fn now_filetime() -> u64 {
    filetime_at(elapsed_100ns())
}

fn write_filetime(out: *mut FILETIME, value: u64) {
    if out.is_null() {
        return;
    }
    // SAFETY: the caller passes a FILETIME to fill.
    unsafe {
        out.write(FILETIME {
            dwLowDateTime: value as u32,
            dwHighDateTime: (value >> 32) as u32,
        })
    };
}

const STATUS_INVALID_PARAMETER: i32 = 0xC000_000D_u32 as i32;

/// `BCryptGenRandom`: the seeded stream, whatever the algorithm or flags.
extern "system" fn BCryptGenRandom(
    _alg: *mut c_void,
    buffer: *mut u8,
    len: u32,
    _flags: u32,
) -> i32 {
    if buffer.is_null() && len != 0 {
        return STATUS_INVALID_PARAMETER;
    }
    if len != 0 {
        // SAFETY: the caller passes `len` writable bytes.
        fill("BCryptGenRandom", unsafe {
            std::slice::from_raw_parts_mut(buffer, len as usize)
        });
    }
    0
}

extern "system" fn GetSystemTimeAsFileTime(out: *mut FILETIME) {
    static FIRST: AtomicBool = AtomicBool::new(false);
    clock_used("GetSystemTimeAsFileTime", &FIRST);
    write_filetime(out, now_filetime());
}

extern "system" fn GetSystemTimePreciseAsFileTime(out: *mut FILETIME) {
    static FIRST: AtomicBool = AtomicBool::new(false);
    clock_used("GetSystemTimePreciseAsFileTime", &FIRST);
    write_filetime(out, now_filetime());
}

extern "system" fn GetSystemTime(out: *mut SYSTEMTIME) {
    static FIRST: AtomicBool = AtomicBool::new(false);
    clock_used("GetSystemTime", &FIRST);
    if !out.is_null() {
        // SAFETY: the caller passes a SYSTEMTIME to fill.
        unsafe { out.write(system_time(now_filetime())) };
    }
}

/// Local time is the seeded UTC: the same on every machine.
extern "system" fn GetLocalTime(out: *mut SYSTEMTIME) {
    static FIRST: AtomicBool = AtomicBool::new(false);
    clock_used("GetLocalTime", &FIRST);
    if !out.is_null() {
        // SAFETY: the caller passes a SYSTEMTIME to fill.
        unsafe { out.write(system_time(now_filetime())) };
    }
}

fn unix_now() -> i64 {
    ANCHOR_UNIX + elapsed_100ns() / 10_000_000
}

extern "C" fn _time64(out: *mut i64) -> i64 {
    static FIRST: AtomicBool = AtomicBool::new(false);
    clock_used("_time64", &FIRST);
    let t = unix_now();
    if !out.is_null() {
        // SAFETY: the caller passes a time to fill.
        unsafe { out.write_unaligned(t) };
    }
    t
}

fn ticks_now() -> u64 {
    ANCHOR_TICKS + start().elapsed().as_millis() as u64
}

extern "system" fn GetTickCount64() -> u64 {
    static FIRST: AtomicBool = AtomicBool::new(false);
    clock_used("GetTickCount64", &FIRST);
    ticks_now()
}

/// The C runtime's `srand`: the title seeds it with the time; the value
/// given to the host's is made from the seed (and the place and count).
extern "C" fn srand(value: u32) {
    let mut bytes = [0u8; 4];
    fill("srand", &mut bytes);
    let seeded = u32::from_le_bytes(bytes);
    static FIRST: AtomicBool = AtomicBool::new(false);
    if !FIRST.swap(true, Relaxed) {
        // SAFETY: no arguments.
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        SRAND_THREAD.store(thread, Relaxed);
        SRAND_GIVEN.store(seeded, Relaxed);
        tracing::info!("bench seed: srand({value}) from the title is srand({seeded}) (thread {thread})");
    }
    if let Some(host) = host_srand() {
        host(seeded);
    }
}

/// `std::random_device`'s draw (`MSVCP140!?_Random_device@std@@YAIXZ`).
extern "C" fn random_device() -> u32 {
    let mut bytes = [0u8; 4];
    fill("std::random_device", &mut bytes);
    u32::from_le_bytes(bytes)
}

/// `CoCreateGuid`: a version 4 GUID from the seed.
extern "system" fn CoCreateGuid(out: *mut [u8; 16]) -> i32 {
    const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
    if out.is_null() {
        return E_INVALIDARG;
    }
    let mut g = [0u8; 16];
    fill("CoCreateGuid", &mut g);
    // Data3's high nibble (little-endian bytes 6..8) is the version; byte 8 the variant.
    g[7] = (g[7] & 0x0f) | 0x40;
    g[8] = (g[8] & 0x3f) | 0x80;
    // SAFETY: the caller passes a GUID to fill.
    unsafe { out.write_unaligned(g) };
    0
}

/// MSVCP140's `_Xtime_get_ticks`: 100 ns units since 1970 (UTC).
extern "C" fn _Xtime_get_ticks() -> i64 {
    static FIRST: AtomicBool = AtomicBool::new(false);
    clock_used("_Xtime_get_ticks", &FIRST);
    ANCHOR_UNIX * 10_000_000 + elapsed_100ns()
}

/// The C runtime's `__timeb64`.
#[repr(C)]
struct Timeb64 {
    time: i64,
    millitm: u16,
    timezone: i16,
    dstflag: i16,
}

extern "C" fn _ftime64(out: *mut Timeb64) {
    static FIRST: AtomicBool = AtomicBool::new(false);
    clock_used("_ftime64", &FIRST);
    if out.is_null() {
        return;
    }
    let e = elapsed_100ns();
    // SAFETY: the caller passes a __timeb64 to fill.
    unsafe {
        out.write(Timeb64 {
            time: ANCHOR_UNIX + e / 10_000_000,
            millitm: (e / 10_000 % 1000) as u16,
            timezone: 0,
            dstflag: 0,
        })
    };
}

/// The seeded sources, when `LARP_BENCH_SEED` is set (else not listed at
/// all, and every import goes to the host as before).
pub(crate) fn module() -> Option<HleModule> {
    let seed = seed()?;
    start();
    tracing::info!(
        seed,
        anchor_unix = ANCHOR_UNIX,
        "bench seed: the title's srand, std::random_device, BCryptGenRandom and CoCreateGuid come from the seed, its wall clock starts at 2026-06-01 12:00:00 UTC and its tick count at 1 h (QueryPerformanceCounter is not changed); do not save or go online"
    );
    Some(HleModule {
        name: NAME,
        dlls: &[
            "bcrypt.dll",
            "msvcp140.dll",
            "ole32.dll",
            "combase.dll",
            "api-ms-win-core-com-*",
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-sysinfo-*",
            "api-ms-win-core-profile-*",
            "api-ms-win-crt-time-*",
            "api-ms-win-crt-utility-*",
            "ucrtbase.dll",
        ],
        exports: vec![
            hle_export!(BCryptGenRandom),
            hle_export!(srand),
            HleExport {
                name: "?_Random_device@std@@YAIXZ",
                address: random_device as *const () as usize,
            },
            hle_export!(CoCreateGuid),
            hle_export!(_Xtime_get_ticks),
            hle_export!(_ftime64),
            hle_export!(GetSystemTimeAsFileTime),
            hle_export!(GetSystemTimePreciseAsFileTime),
            hle_export!(GetSystemTime),
            hle_export!(GetLocalTime),
            hle_export!(_time64),
            hle_export!(GetTickCount64),
            HleExport {
                name: "QueryPerformanceCounter",
                address: clock::larp_bench_qpc as *const () as usize,
            },
        ],
    })
}

/// The world's clock under hot A/B laps (the module's doc).
///
/// The title steps its world by the time between its frame timer's reads,
/// which the wall clock sets, so two laps flown alike drift apart. While
/// `crate::benchroute` flies hot laps, every title call of
/// `QueryPerformanceCounter` is counted by the place it comes from for
/// [`DETECT_FRAMES`] game frames ([`frame`] gives the game frame); the
/// places that read it exactly once in every one of those frames (the
/// frame timer among them) are pinned. A pinned place's `n`th read since a
/// lap started returns the lap's anchor (the clock when the lap was asked
/// for) plus `n` steps, a step being the mean game frame over those frames.
/// Every other read is the clock's own, so waits, budgets and spins run as
/// before; a pinned read and a real one can be apart by what a lap's frame
/// times add up to past their mean.
pub mod clock {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, Ordering::Relaxed};

    use windows_sys::Win32::System::Performance::QueryPerformanceCounter;

    /// Game frames counted before the places are chosen.
    pub const DETECT_FRAMES: i64 = 150;
    /// Places pinned at most.
    const MAX_PINNED: usize = 16;

    /// 0: the clock's own; 1: counting places; 2: pinned.
    static MODE: AtomicU8 = AtomicU8::new(0);
    static GAME_FRAME: AtomicI64 = AtomicI64::new(-1);
    static ANCHOR: AtomicI64 = AtomicI64::new(0);
    static STEP: AtomicI64 = AtomicI64::new(0);
    static PINNED: [AtomicI64; MAX_PINNED] = [const { AtomicI64::new(-1) }; MAX_PINNED];
    static READS: [AtomicI64; MAX_PINNED] = [const { AtomicI64::new(0) }; MAX_PINNED];
    static ASKED: AtomicBool = AtomicBool::new(false);

    /// Per place: reads, frames it read in, the last such frame.
    #[derive(Default)]
    struct Counts {
        places: HashMap<u64, (u64, u64, i64)>,
        first: Option<(i64, i64)>,
        last: (i64, i64),
    }
    static COUNTS: Mutex<Option<Counts>> = Mutex::new(None);

    fn real() -> i64 {
        let mut now = 0i64;
        // SAFETY: writes one i64.
        unsafe { QueryPerformanceCounter(&mut now) };
        now
    }

    /// The hook for the title's `QueryPerformanceCounter`: reads the
    /// caller's return address and goes on to [`read`].
    unsafe extern "system" {
        pub fn larp_bench_qpc(out: *mut i64) -> i32;
    }
    std::arch::global_asm!(
        ".globl larp_bench_qpc",
        "larp_bench_qpc:",
        "mov rdx, qword ptr [rsp]",
        "jmp {read}",
        read = sym read,
    );

    extern "system" fn read(out: *mut i64, ret: usize) -> i32 {
        if out.is_null() {
            return 0;
        }
        let mut now = real();
        if super::RESEED.load(Relaxed) {
            super::reseed_here();
        }
        match MODE.load(Relaxed) {
            1 => count(place(ret)),
            2 => {
                let at = place(ret) as i64;
                if let Some(i) = PINNED.iter().position(|p| p.load(Relaxed) == at) {
                    let n = READS[i].fetch_add(1, Relaxed);
                    now = ANCHOR.load(Relaxed) + n * STEP.load(Relaxed);
                }
            }
            _ => {}
        }
        // SAFETY: the caller's out parameter (checked not null).
        unsafe { out.write_unaligned(now) };
        1
    }

    /// The caller's offset in the title's image (0: not in it).
    fn place(ret: usize) -> u64 {
        static IMAGE: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
        let Some((base, size)) =
            *IMAGE.get_or_init(|| crate::runtime::main_image().map(|b| (b, crate::runtime::image_size(b))))
        else {
            return 0;
        };
        if (base..base + size).contains(&ret) { (ret - base) as u64 } else { 0 }
    }

    fn count(at: u64) {
        if at == 0 {
            return;
        }
        let frame = GAME_FRAME.load(Relaxed);
        let mut c = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(c) = c.as_mut() else {
            return;
        };
        let e = c.places.entry(at).or_insert((0, 0, -1));
        e.0 += 1;
        if e.2 != frame {
            e.1 += 1;
            e.2 = frame;
        }
    }

    /// Hot laps start (the first lap asked for): places are counted from
    /// the next game frame. Off with `LARP_BENCH_PIN_CLOCK=0`.
    pub fn start() {
        if super::seed().is_none() || ASKED.swap(true, Relaxed) {
            return;
        }
        if std::env::var("LARP_BENCH_PIN_CLOCK").is_ok_and(|v| matches!(v.trim(), "0" | "off")) {
            tracing::info!("bench seed: the world's clock is left alone (LARP_BENCH_PIN_CLOCK=0)");
            return;
        }
        *COUNTS.lock().unwrap_or_else(|e| e.into_inner()) = Some(Counts::default());
        MODE.store(1, Relaxed);
        tracing::info!("bench seed: counting the title's clock reads by place for {DETECT_FRAMES} game frames");
    }

    /// Each game frame of the route (its tick): the frame the reads are
    /// counted under; after [`DETECT_FRAMES`] the places are chosen.
    pub fn frame(game_frame: i64) {
        GAME_FRAME.store(game_frame, Relaxed);
        if MODE.load(Relaxed) != 1 {
            return;
        }
        let mut held = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(c) = held.as_mut() else {
            return;
        };
        let now = real();
        let first = *c.first.get_or_insert((game_frame, now));
        c.last = (game_frame, now);
        // The first frame's reads were partly before counting began.
        let frames = game_frame - first.0;
        if frames < DETECT_FRAMES {
            return;
        }
        let counted = (frames - 1) as u64;
        let mut once: Vec<u64> = c
            .places
            .iter()
            .filter(|(_, &(reads, seen, _))| seen >= counted && reads == seen)
            .map(|(&at, _)| at)
            .collect();
        once.sort_unstable();
        let mut by_rate: Vec<(f64, u64)> =
            c.places.iter().map(|(&at, &(reads, _, _))| (reads as f64 / frames as f64, at)).collect();
        by_rate.sort_by(|a, b| b.0.total_cmp(&a.0));
        let busiest: Vec<String> =
            by_rate.iter().take(12).map(|(r, at)| format!("title+{at:#x} {r:.2}/frame")).collect();
        let step = (now - first.1) / frames.max(1);
        *held = None;
        drop(held);
        if once.is_empty() || once.len() > MAX_PINNED || step <= 0 {
            MODE.store(0, Relaxed);
            tracing::warn!(
                places = once.len(),
                "bench seed: the world's clock is left alone: no usable place reads it once a frame; busiest: {}",
                busiest.join(", ")
            );
            return;
        }
        for (slot, at) in PINNED.iter().zip(&once) {
            slot.store(*at as i64, Relaxed);
        }
        STEP.store(step, Relaxed);
        let anchor = real();
        ANCHOR.store(anchor, Relaxed);
        for r in &READS {
            r.store(0, Relaxed);
        }
        MODE.store(2, Relaxed);
        let list: Vec<String> = once.iter().map(|at| format!("title+{at:#x}")).collect();
        tracing::info!(
            step_ticks = step,
            "bench seed: the world's clock pinned at {} places read once a frame ({}), a step of {step} ticks a frame; busiest places: {}",
            once.len(),
            list.join(", "),
            busiest.join(", ")
        );
    }

    /// A hot lap starts: pinned reads count again from now.
    pub fn lap_start() {
        if MODE.load(Relaxed) != 2 {
            return;
        }
        ANCHOR.store(real(), Relaxed);
        for r in &READS {
            r.store(0, Relaxed);
        }
    }

    /// For the lap's log line.
    pub fn state() -> String {
        match MODE.load(Relaxed) {
            2 => format!("world clock pinned ({} ticks a frame)", STEP.load(Relaxed)),
            1 => "world clock: counting places".to_owned(),
            _ => "world clock: its own".to_owned(),
        }
    }
}

/// Seeds `rand` again if this is the title's srand thread and a lap asked.
fn reseed_here() {
    // SAFETY: no arguments.
    let here = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    if here != SRAND_THREAD.load(Relaxed) || !RESEED.swap(false, Relaxed) {
        return;
    }
    if let Some(host) = host_srand() {
        let given = SRAND_GIVEN.load(Relaxed);
        host(given);
        tracing::info!("bench seed: rand restarted for the lap (srand({given}) on thread {here})");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seed_is_decimal_or_hex() {
        assert_eq!(parse_seed("42"), Some(42));
        assert_eq!(parse_seed(" 0xDEAD_beef "), Some(0xDEAD_BEEF));
        assert_eq!(parse_seed("18446744073709551615"), Some(u64::MAX));
        assert_eq!(parse_seed("seed"), None);
        assert_eq!(parse_seed(""), None);
        assert_eq!(parse_seed("-1"), None);
    }

    #[test]
    fn the_stream_depends_on_the_seed_the_function_the_place_and_the_count_only() {
        let get = |seed, what, site, n| {
            let mut b = [0u8; 13];
            stream(seed, what, site, n, &mut b);
            b
        };
        let a = get(7, "BCryptGenRandom", 0x1234, 0);
        assert_eq!(
            a,
            get(7, "BCryptGenRandom", 0x1234, 0),
            "the same on every boot"
        );
        for other in [
            get(8, "BCryptGenRandom", 0x1234, 0),
            get(7, "srand", 0x1234, 0),
            get(7, "BCryptGenRandom", 0x1238, 0),
            get(7, "BCryptGenRandom", 0x1234, 1),
        ] {
            assert_ne!(a, other);
        }
        // A longer request starts with a shorter one's bytes.
        let mut long = [0u8; 32];
        stream(7, "BCryptGenRandom", 0x1234, 0, &mut long);
        assert_eq!(long[..13], a);
        assert!(long.iter().any(|&b| b != 0));
    }

    #[test]
    fn the_wall_clock_starts_at_the_anchor_and_runs_on() {
        let st = system_time(filetime_at(0));
        assert_eq!(
            (
                st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond
            ),
            (2026, 6, 1, 12, 0, 0)
        );
        assert_eq!(st.wDayOfWeek, 1, "2026-06-01 is a Monday");
        // 1 h 2 min 3.456 s later.
        let later = system_time(filetime_at(37_234_560_000));
        assert_eq!(
            (
                later.wHour,
                later.wMinute,
                later.wSecond,
                later.wMilliseconds
            ),
            (13, 2, 3, 456)
        );
        // Back across three months, and a leap day.
        let leap = system_time(filetime_at(0) - 92 * 86_400 * 10_000_000);
        assert_eq!((leap.wYear, leap.wMonth, leap.wDay), (2026, 3, 1));
        let epoch = system_time(FILETIME_TO_UNIX as u64 * 10_000_000);
        assert_eq!(
            (epoch.wYear, epoch.wMonth, epoch.wDay, epoch.wDayOfWeek),
            (1970, 1, 1, 4)
        );
        let feb29 = system_time((FILETIME_TO_UNIX + 951_782_400) as u64 * 10_000_000);
        assert_eq!((feb29.wYear, feb29.wMonth, feb29.wDay), (2000, 2, 29));
    }

    #[test]
    fn a_guid_is_version_4_and_ftime_is_the_crts_layout() {
        let mut g = [0xffu8; 16];
        assert_eq!(CoCreateGuid(&mut g), 0);
        assert_eq!(g[7] >> 4, 4, "version 4");
        assert_eq!(g[8] >> 6, 0b10, "RFC 4122 variant");
        assert_eq!(std::mem::size_of::<Timeb64>(), 16);
        let mut t = Timeb64 {
            time: 0,
            millitm: 0,
            timezone: 5,
            dstflag: 1,
        };
        _ftime64(&mut t);
        assert!(t.time >= ANCHOR_UNIX && t.timezone == 0 && t.dstflag == 0);
        assert!(_Xtime_get_ticks() >= ANCHOR_UNIX * 10_000_000);
    }

    #[test]
    fn without_a_seed_nothing_is_bound() {
        if std::env::var_os("LARP_BENCH_SEED").is_none() {
            assert!(module().is_none());
        }
    }
}
