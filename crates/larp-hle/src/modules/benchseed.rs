//! `LARP_BENCH_SEED=<u64>` (decimal or `0x` hex; off without it): the
//! randomness the title asks the system for and its wall clock made the
//! same on every boot, for A/B runs of a bench route in a live world.
//!
//! With the seed set, the title's imports of the system's random sources
//! (`BCryptGenRandom`, `RtlGenRandom` as `SystemFunction036`, `ProcessPrng`
//! and the C runtime's `rand_s`) are bound here and give a stream made from
//! the seed and the place in the title that asks (its offset in the image,
//! and how many times that place has asked), so that two boots give each
//! caller the same bytes whatever order the title's threads ask in. The
//! first request from each place is logged (`bench seed: <function> from
//! title+<offset>`), which is also the audit of what the title draws on.
//!
//! The wall clock (`GetSystemTime[Precise]AsFileTime`, `GetSystemTime`,
//! `GetLocalTime`, `_time64`, `_time32`) starts at a fixed moment,
//! [`ANCHOR_UNIX`] (UTC; local time is UTC too, so the machine's time zone
//! makes no difference) and runs on from the moment the module was made;
//! `GetTickCount[64]` starts at [`ANCHOR_TICKS`] the same way, not at the
//! machine's uptime. The date, the day of the week and anything the title
//! derives from them are the same on every boot.
//!
//! What this does not pin: `QueryPerformanceCounter` is left as it is (the
//! title's frame timer, larp's pacing and its game-time watch read it, and
//! moving it would gain nothing: a seed taken from a running clock differs
//! between boots by however long the start took), and instructions in the
//! title's own code (`rdtsc`, `rdrand`) are not calls the loader binds. A
//! seed the title derives from elapsed time, and the world's own
//! simulation, which steps with the measured frame time and streams in as
//! fast as the disk allows, still differ between boots: the same seed
//! makes the inputs the same, not the traffic frame for frame.

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows_sys::Win32::Foundation::{FILETIME, SYSTEMTIME};

use crate::{HleModule, hle_export, runtime};

/// The wall clock's start under a seed: 2026-06-01 12:00:00 UTC.
pub(crate) const ANCHOR_UNIX: i64 = 1_780_315_200;
/// `GetTickCount[64]`'s start under a seed (ms): an hour after "boot".
pub(crate) const ANCHOR_TICKS: u64 = 3_600_000;
/// Seconds from 1601-01-01 (FILETIME's epoch) to 1970-01-01.
const FILETIME_TO_UNIX: i64 = 11_644_473_600;

/// The seed, when `LARP_BENCH_SEED` gives one.
pub(crate) fn seed() -> Option<u64> {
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

/// Fills `out` for a request of `what` from the title.
fn fill(what: &'static str, out: &mut [u8]) {
    static ASKED: Mutex<Option<HashMap<(&'static str, u64), u64>>> = Mutex::new(None);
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
const EINVAL: i32 = 22;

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

/// `RtlGenRandom` (`advapi32!SystemFunction036`).
extern "system" fn SystemFunction036(buffer: *mut u8, len: u32) -> u8 {
    if buffer.is_null() && len != 0 {
        return 0;
    }
    if len != 0 {
        // SAFETY: the caller passes `len` writable bytes.
        fill("RtlGenRandom", unsafe {
            std::slice::from_raw_parts_mut(buffer, len as usize)
        });
    }
    1
}

/// `bcryptprimitives!ProcessPrng`.
extern "system" fn ProcessPrng(buffer: *mut u8, len: usize) -> i32 {
    if !buffer.is_null() && len != 0 {
        // SAFETY: the caller passes `len` writable bytes.
        fill("ProcessPrng", unsafe {
            std::slice::from_raw_parts_mut(buffer, len)
        });
    }
    1
}

/// The C runtime's `rand_s`.
extern "C" fn rand_s(out: *mut u32) -> i32 {
    if out.is_null() {
        return EINVAL;
    }
    let mut bytes = [0u8; 4];
    fill("rand_s", &mut bytes);
    // SAFETY: the caller passes a u32 to fill.
    unsafe { out.write_unaligned(u32::from_le_bytes(bytes)) };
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

extern "C" fn _time32(out: *mut i32) -> i32 {
    static FIRST: AtomicBool = AtomicBool::new(false);
    clock_used("_time32", &FIRST);
    let t = unix_now() as i32;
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

extern "system" fn GetTickCount() -> u32 {
    static FIRST: AtomicBool = AtomicBool::new(false);
    clock_used("GetTickCount", &FIRST);
    ticks_now() as u32
}

/// The seeded sources, when `LARP_BENCH_SEED` is set (else not listed at
/// all, and every import goes to the host as before).
pub(crate) fn module() -> Option<HleModule> {
    let seed = seed()?;
    start();
    tracing::info!(
        seed,
        anchor_unix = ANCHOR_UNIX,
        "bench seed: the title's system randomness comes from the seed, its wall clock starts at 2026-06-01 12:00:00 UTC and its tick count at 1 h (QueryPerformanceCounter, rdtsc and rdrand are not changed); do not save or go online"
    );
    Some(HleModule {
        name: "benchseed",
        dlls: &[
            "bcrypt.dll",
            "bcryptprimitives.dll",
            "advapi32.dll",
            "cryptbase.dll",
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-sysinfo-*",
            "api-ms-win-crt-time-*",
            "api-ms-win-crt-utility-*",
            "ucrtbase.dll",
        ],
        exports: vec![
            hle_export!(BCryptGenRandom),
            hle_export!(SystemFunction036),
            hle_export!(ProcessPrng),
            hle_export!(rand_s),
            hle_export!(GetSystemTimeAsFileTime),
            hle_export!(GetSystemTimePreciseAsFileTime),
            hle_export!(GetSystemTime),
            hle_export!(GetLocalTime),
            hle_export!(_time64),
            hle_export!(_time32),
            hle_export!(GetTickCount64),
            hle_export!(GetTickCount),
        ],
    })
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
            get(7, "rand_s", 0x1234, 0),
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
    fn without_a_seed_nothing_is_bound() {
        if std::env::var_os("LARP_BENCH_SEED").is_none() {
            assert!(module().is_none());
        }
    }
}
