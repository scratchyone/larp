//! Where the process's CPU time goes: `LARP_CPU_SAMPLE=<dir>` starts a
//! sampler thread that writes `<dir>/cpusample-<pid>-<unix>.bin`.
//!
//! Every tick (`LARP_CPU_SAMPLE_HZ`, 1000 by default) it reads each
//! thread's cycle count (`QueryThreadCycleTime`, no suspend) and the
//! present and title-frame counters, so a thread's busy time per frame is
//! known for every thread of the process. Threads that run title code
//! (marked by [`mark_title_thread`], or all with `LARP_CPU_SAMPLE_ALL=1`)
//! that ran since the last tick are also suspended for a moment: their
//! context and the top of their stack (`LARP_CPU_SAMPLE_STACK` bytes,
//! 16 KiB by default) are copied as [`crate::stacks`] does, and unwound
//! after the resume. Nothing between a suspend and its resume allocates or
//! takes a lock.
//!
//! `LARP_CPU_SAMPLE_AB=<seconds>` switches the stack samples off and on
//! every that many seconds (cycle counts stay on), so one run measures the
//! sampler's own cost.
//!
//! The file is a sequence of records, little-endian, each led by a tag byte:
//! - `H`: magic `LCPU1`, QPC frequency u64, pid u32, hz u32, unix seconds u64
//! - `M`: module base u64, size u32, name length u16, name (UTF-8)
//! - `T`: thread index u16, tid u32, start address u64, title u8, name length u16, name
//! - `K`: QPC u64, presents u64, title frames u64, stacks on u8, count u16,
//!   then count × (thread index u16, cycles since the last tick u64)
//! - `S`: thread index u16, cycles since the last tick u64, waiting u8 (1: just past a
//!   `syscall`), frame count u8, frames u64 each
//! - `X`: thread index u16 (the thread ended)

use std::ffi::c_void;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

use windows_sys::Wdk::System::Threading::{NtQueryInformationThread, ThreadBasicInformation};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT_FULL_AMD64, GetThreadContext, ReadProcessMemory,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, MODULEENTRY32W, Module32FirstW, Module32NextW, TH32CS_SNAPMODULE,
    TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::Threading::{
    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, GetCurrentProcess,
    GetCurrentProcessId, GetCurrentThreadId, INFINITE, OpenThread,
    ResumeThread, SetWaitableTimer, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION,
    THREAD_SUSPEND_RESUME, TIMER_ALL_ACCESS, WaitForSingleObject,
};

use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;

use crate::crash::{MAX_FRAMES, unwind_copy};
use crate::stacks::{Aligned, BasicInfo, name_of, read_stack_bounds, start_of};

/// Threads that run title code, by id (0 = free).
static TITLE: [AtomicU32; 512] = [const { AtomicU32::new(0) }; 512];

/// Marks the calling thread as one that runs title code, for the sampler's
/// stack samples. Lock-free; a full table drops the mark.
pub fn mark_title_thread() {
    // SAFETY: a plain query.
    let me = unsafe { GetCurrentThreadId() };
    for slot in &TITLE {
        match slot.compare_exchange(0, me, Relaxed, Relaxed) {
            Ok(_) => return,
            Err(v) if v == me => return,
            Err(_) => {}
        }
    }
}

/// A thread whose cycle count has not moved for this many ticks, and that
/// was last found waiting, is not suspended for samples until it moves.
/// (Windows may update a running thread's cycle count only at clock
/// interrupts and switches, so an unmoved count does not mean idle.)
const IDLE_TICKS: u32 = 100;

/// Ends the sampler (tests).
static STOP: AtomicBool = AtomicBool::new(false);

fn is_title(tid: u32) -> bool {
    TITLE.iter().any(|s| s.load(Relaxed) == tid)
}

struct Thread {
    tid: u32,
    handle: HANDLE,
    teb: *const usize,
    cycles: u64,
    title: bool,
    seen: bool,
    /// Ticks since it last ran (cycles moved, or a sample found it outside a system call).
    idle: u32,
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// Reads `LARP_CPU_SAMPLE` and, if set, starts the sampler.
pub fn sample_cpu_if_asked() {
    let Ok(dir) = std::env::var("LARP_CPU_SAMPLE") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let _ = std::fs::create_dir_all(&dir);
    // SAFETY: a plain query.
    let pid = unsafe { GetCurrentProcessId() };
    let unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let path = dir.join(format!("cpusample-{pid}-{unix}.bin"));
    let file = match std::fs::File::create(&path) {
        Ok(f) => f,
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "cpu sampler: cannot create its file; not sampling");
            return;
        }
    };
    let hz = env_u64("LARP_CPU_SAMPLE_HZ", 1000).clamp(10, 10_000) as u32;
    let stack_bytes = env_u64("LARP_CPU_SAMPLE_STACK", 16 << 10).clamp(1 << 10, 512 << 10) as usize;
    let ab = env_u64("LARP_CPU_SAMPLE_AB", 0);
    let all = std::env::var("LARP_CPU_SAMPLE_ALL").is_ok_and(|v| v.trim() == "1");
    tracing::info!(path = %path.display(), hz, stack_bytes, ab, all, "cpu sampler: on");
    let _ = std::thread::Builder::new()
        .name("larp cpu sampler".into())
        .spawn(move || run(BufWriter::with_capacity(4 << 20, file), pid, unix, hz, stack_bytes, ab, all));
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    let b = &s.as_bytes()[..s.len().min(u16::MAX as usize)];
    out.extend_from_slice(&(b.len() as u16).to_le_bytes());
    out.extend_from_slice(b);
}

fn qpc() -> u64 {
    let mut t = 0i64;
    // SAFETY: writes one i64.
    unsafe { QueryPerformanceCounter(&mut t) };
    t as u64
}

fn modules(known: &mut Vec<u64>, out: &mut Vec<u8>) {
    // SAFETY: a snapshot of this process's modules.
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0) };
    if snap == INVALID_HANDLE_VALUE {
        return;
    }
    // SAFETY: zeroed is valid; the size is set before use.
    let mut e: MODULEENTRY32W = unsafe { std::mem::zeroed() };
    e.dwSize = size_of::<MODULEENTRY32W>() as u32;
    // SAFETY: `snap` is open, `e` sized.
    let mut more = unsafe { Module32FirstW(snap, &mut e) } != 0;
    while more {
        let base = e.modBaseAddr as u64;
        if !known.contains(&base) {
            known.push(base);
            let len = e.szModule.iter().position(|&c| c == 0).unwrap_or(e.szModule.len());
            out.push(b'M');
            out.extend_from_slice(&base.to_le_bytes());
            out.extend_from_slice(&e.modBaseSize.to_le_bytes());
            put_str(out, &String::from_utf16_lossy(&e.szModule[..len]));
        }
        // SAFETY: as above.
        more = unsafe { Module32NextW(snap, &mut e) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snap) };
}

/// Opens threads not seen before and drops ended ones.
fn refresh(threads: &mut Vec<Option<Thread>>, me: u32, pid: u32, all: bool, out: &mut Vec<u8>) {
    // SAFETY: a snapshot of the system's threads.
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snap == INVALID_HANDLE_VALUE {
        return;
    }
    for t in threads.iter_mut().flatten() {
        t.seen = false;
    }
    // SAFETY: zeroed is valid; the size is set before use.
    let mut e: THREADENTRY32 = unsafe { std::mem::zeroed() };
    e.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snap` is open, `e` sized.
    let mut more = unsafe { Thread32First(snap, &mut e) } != 0;
    while more {
        let tid = e.th32ThreadID;
        if e.th32OwnerProcessID == pid && tid != me {
            if let Some(t) = threads.iter_mut().flatten().find(|t| t.tid == tid) {
                t.seen = true;
                if !t.title && is_title(tid) {
                    t.title = true;
                    write_thread(threads_index(threads, tid), threads, out);
                }
            } else {
                // SAFETY: opens a thread of our own process.
                let handle = unsafe {
                    OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, tid)
                };
                if !handle.is_null() {
                    let mut info = BasicInfo {
                        exit_status: 0,
                        teb: std::ptr::null(),
                        client_id: [0; 2],
                        affinity: 0,
                        priority: 0,
                        base_priority: 0,
                    };
                    // SAFETY: writes `info`, sized as the system's.
                    unsafe {
                        NtQueryInformationThread(
                            handle,
                            ThreadBasicInformation,
                            (&raw mut info).cast(),
                            size_of::<BasicInfo>() as u32,
                            std::ptr::null_mut(),
                        )
                    };
                    let mut cycles = 0u64;
                    // SAFETY: writes one u64.
                    unsafe { QueryThreadCycleTime(handle, &mut cycles) };
                    let t = Thread { tid, handle, teb: info.teb, cycles, title: all || is_title(tid), seen: true, idle: 0 };
                    let at = match threads.iter().position(Option::is_none) {
                        Some(i) => {
                            threads[i] = Some(t);
                            i
                        }
                        None => {
                            threads.push(Some(t));
                            threads.len() - 1
                        }
                    };
                    write_thread(at, threads, out);
                }
            }
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snap, &mut e) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snap) };
    for (i, slot) in threads.iter_mut().enumerate() {
        if slot.as_ref().is_some_and(|t| !t.seen) {
            let t = slot.take().unwrap();
            // SAFETY: we opened it.
            unsafe { CloseHandle(t.handle) };
            out.push(b'X');
            out.extend_from_slice(&(i as u16).to_le_bytes());
        }
    }
}

fn threads_index(threads: &[Option<Thread>], tid: u32) -> usize {
    threads.iter().position(|t| t.as_ref().is_some_and(|t| t.tid == tid)).unwrap_or(0)
}

fn write_thread(i: usize, threads: &[Option<Thread>], out: &mut Vec<u8>) {
    let Some(t) = &threads[i] else { return };
    out.push(b'T');
    out.extend_from_slice(&(i as u16).to_le_bytes());
    out.extend_from_slice(&t.tid.to_le_bytes());
    out.extend_from_slice(&(start_of(t.handle) as u64).to_le_bytes());
    out.push(t.title as u8);
    put_str(out, &name_of(t.handle));
}

/// One stack sample of a suspended-then-resumed thread into `frames`.
/// Whether `rip` is just past a `syscall` (the thread is blocked in, or
/// entering, a system call: waiting, not running its own code).
fn after_syscall(rip: u64) -> bool {
    let mut b = [0u8; 2];
    let mut read = 0usize;
    // SAFETY: reads our own process through the kernel; fails cleanly.
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), (rip.wrapping_sub(2)) as *const c_void, b.as_mut_ptr().cast(), 2, &mut read)
    } != 0;
    ok && read == 2 && b == [0x0F, 0x05]
}

fn sample(t: &Thread, copy: &mut [u8], frames: &mut Vec<u64>) -> bool {
    frames.clear();
    // SAFETY: zeroed is a valid CONTEXT.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_FULL_AMD64;
    let mut len = 0usize;
    // SAFETY: suspends, reads and resumes a thread that is not this one;
    // nothing between suspend and resume allocates or takes a lock.
    unsafe {
        if SuspendThread(t.handle) == u32::MAX {
            return false;
        }
        let ok = GetThreadContext(t.handle, &mut context.0) != 0;
        if ok && let Some((high, low)) = read_stack_bounds(t.teb) {
            let rsp = context.0.Rsp as usize;
            let want = high.saturating_sub(rsp).min(copy.len() - 4096);
            if rsp >= low && want > 0 {
                let mut read = 0usize;
                if ReadProcessMemory(GetCurrentProcess(), rsp as *const c_void, copy.as_mut_ptr().cast(), want, &mut read)
                    != 0
                {
                    len = read;
                }
            }
        }
        ResumeThread(t.handle);
        if !ok {
            return false;
        }
    }
    if len == 0 {
        frames.push(context.0.Rip);
        return true;
    }
    copy[len..].fill(0);
    unwind_copy(context.0, copy, len, frames);
    true
}

fn run(mut file: BufWriter<std::fs::File>, pid: u32, unix: u64, hz: u32, stack_bytes: usize, ab: u64, all: bool) {
    // SAFETY: a plain query.
    let me = unsafe { GetCurrentThreadId() };
    let mut freq = 0i64;
    // SAFETY: writes one i64.
    unsafe { QueryPerformanceFrequency(&mut freq) };
    let mut out: Vec<u8> = Vec::with_capacity(1 << 20);
    out.push(b'H');
    out.extend_from_slice(b"LCPU1");
    out.extend_from_slice(&(freq as u64).to_le_bytes());
    out.extend_from_slice(&pid.to_le_bytes());
    out.extend_from_slice(&hz.to_le_bytes());
    out.extend_from_slice(&unix.to_le_bytes());
    let mut known = Vec::new();
    let mut threads: Vec<Option<Thread>> = Vec::new();
    let mut copy = vec![0u8; stack_bytes + 4096];
    let mut frames: Vec<u64> = Vec::with_capacity(MAX_FRAMES);
    let mut ticked: Vec<(u16, u64)> = Vec::with_capacity(512);
    // SAFETY: an unnamed high-resolution timer of our own.
    let mut timer = unsafe {
        CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS)
    };
    if timer.is_null() {
        // SAFETY: as above, without high resolution (older hosts).
        timer = unsafe { CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), 0, TIMER_ALL_ACCESS) };
    }
    let period = Duration::from_secs(1) / hz;
    let start = Instant::now();
    let mut last_refresh = Instant::now() - Duration::from_secs(10);
    let mut last_modules = Instant::now() - Duration::from_secs(10);
    let mut last_flush = Instant::now();
    while !STOP.load(Relaxed) {
        if last_modules.elapsed() >= Duration::from_secs(5) {
            modules(&mut known, &mut out);
            last_modules = Instant::now();
        }
        if last_refresh.elapsed() >= Duration::from_millis(250) {
            refresh(&mut threads, me, pid, all, &mut out);
            last_refresh = Instant::now();
        }
        let stacks_on = ab == 0 || (start.elapsed().as_secs() / ab).is_multiple_of(2);
        let now = qpc();
        let presents = larp_tracy::PRESENTS.load(Relaxed);
        let title_frames = larp_tracy::TITLE_FRAMES.load(Relaxed);
        ticked.clear();
        for (i, slot) in threads.iter_mut().enumerate() {
            let Some(t) = slot else { continue };
            let mut c = 0u64;
            // SAFETY: writes one u64.
            if unsafe { QueryThreadCycleTime(t.handle, &mut c) } == 0 {
                // (Not every host keeps cycle counts: the thread is still sampled.)
                c = t.cycles;
            }
            let d = c.wrapping_sub(t.cycles);
            t.cycles = c;
            t.idle = if d != 0 { 0 } else { t.idle.saturating_add(1) };
            if d != 0 || t.idle < IDLE_TICKS {
                ticked.push((i as u16, d));
            }
        }
        out.push(b'K');
        out.extend_from_slice(&now.to_le_bytes());
        out.extend_from_slice(&presents.to_le_bytes());
        out.extend_from_slice(&title_frames.to_le_bytes());
        out.push(stacks_on as u8);
        out.extend_from_slice(&(ticked.iter().filter(|t| t.1 != 0).count() as u16).to_le_bytes());
        for &(i, d) in ticked.iter().filter(|t| t.1 != 0) {
            out.extend_from_slice(&i.to_le_bytes());
            out.extend_from_slice(&d.to_le_bytes());
        }
        if stacks_on {
            for &(i, d) in &ticked {
                let Some(t) = &mut threads[i as usize] else { continue };
                if !t.title || !sample(t, &mut copy, &mut frames) {
                    continue;
                }
                let waiting = frames.first().is_some_and(|&rip| after_syscall(rip));
                if !waiting {
                    t.idle = 0;
                }
                out.push(b'S');
                out.extend_from_slice(&i.to_le_bytes());
                out.extend_from_slice(&d.to_le_bytes());
                out.push(waiting as u8);
                out.push(frames.len() as u8);
                for f in &frames {
                    out.extend_from_slice(&f.to_le_bytes());
                }
            }
        }
        if out.len() >= 1 << 20 {
            if file.write_all(&out).is_err() {
                return;
            }
            out.clear();
        }
        // Flush now and then so a crash loses little.
        if last_flush.elapsed() >= Duration::from_secs(1) {
            let _ = file.write_all(&out);
            out.clear();
            let _ = file.flush();
            last_flush = Instant::now();
        }
        let due: i64 = -((period.as_nanos() / 100) as i64).max(1);
        // SAFETY: our timer; a relative due time in 100 ns units.
        unsafe {
            if !timer.is_null() && SetWaitableTimer(timer, &due, 0, None, std::ptr::null(), 0) != 0 {
                WaitForSingleObject(timer, INFINITE);
            } else {
                std::thread::sleep(period);
            }
        }
    }
    let _ = file.write_all(&out);
    let _ = file.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_busy_title_threads() {
        let dir = std::env::temp_dir().join(format!("larp-cpusample-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.bin");
        let file = BufWriter::new(std::fs::File::create(&path).unwrap());
        let spin = std::sync::Arc::new(AtomicBool::new(true));
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let spin = spin.clone();
                std::thread::spawn(move || {
                    mark_title_thread();
                    let mut x = 1u64;
                    while spin.load(Relaxed) {
                        x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
                    }
                    x
                })
            })
            .collect();
        std::thread::sleep(Duration::from_millis(100));
        // SAFETY: a plain query.
        let pid = unsafe { GetCurrentProcessId() };
        let sampler = std::thread::spawn(move || run(file, pid, 0, 500, 16 << 10, 0, false));
        std::thread::sleep(Duration::from_millis(1500));
        STOP.store(true, Relaxed);
        sampler.join().unwrap();
        spin.store(false, Relaxed);
        for w in workers {
            w.join().unwrap();
        }
        let b = std::fs::read(&path).unwrap();
        assert_eq!(&b[0..6], b"HLCPU1");
        let ticks = b.windows(1).filter(|w| w[0] == b'K').count();
        let samples = b.windows(1).filter(|w| w[0] == b'S').count();
        let _ = samples;
        let threads = b.windows(1).filter(|w| w[0] == b'T').count();
        assert!(ticks > 100 && samples > 100 && threads >= 3, "ticks {ticks} samples {samples} threads {threads}");
        if let Ok(keep) = std::env::var("LARP_CPU_SAMPLE_TEST_KEEP") {
            std::fs::copy(&path, keep).unwrap();
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
