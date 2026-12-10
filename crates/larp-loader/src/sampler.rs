//! A sampling CPU profile of the whole process, for finding where frame time
//! goes on the CPU: `LARP_CPU_SAMPLE=<start s>[,<seconds>[,<hz>]]` samples
//! from `start` seconds after the title is loaded, for `seconds` (60 by
//! default), at `hz` ticks a second (200 by default, 1 to 2000). With
//! `route+<start s>` the start counts from a bench route's start
//! ([`route_started`]) instead, so the window lands on the same part of the
//! route however long the boot took.
//!
//! At each tick every thread of the process has its CPU cycles read
//! (`QueryThreadCycleTime`). A thread that ran since the last tick is
//! suspended just long enough for its context and the top of its stack to
//! be copied ([`crate::stacks`]), then unwound in the copy, and the cycles it
//! ran are charged to that stack: the profile is weighted by CPU time, not
//! by sample count, and a thread that waited the whole tick is not touched.
//!
//! Every ten seconds, and at the end, a block is appended to
//! `cpu-samples-<pid>.txt` beside `crashes.log` (`LARP_CPU_SAMPLE_OUT` names
//! another file), tab-separated:
//! - `W  <first s>  <last s>  <unix s at the end>  <cycles a second>`: the
//!   block's window, from when sampling began, and the clock it was read in;
//! - `T  <tid>  <cpu ms>  <stacks taken>  <name>  <start address>`: each
//!   thread that ran;
//! - `S  <tid>  <cpu us>  <frame;frame;...>`: a stack, outermost frame first
//!   (the folded form flame graph tools read), each frame `module+rva`.
//!
//! Nothing runs unless the variable is set.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, GetThreadTimes, OpenThread, THREAD_GET_CONTEXT,
    THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
};
use windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime;

use crate::crash::locate;
use crate::stacks::{frames_of_capped, name_of, start_of};

/// When sampling starts and ends, and how often it ticks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Schedule {
    /// Whether `start` counts from a bench route's start.
    pub(crate) after_route: bool,
    pub(crate) start: Duration,
    pub(crate) length: Duration,
    pub(crate) hz: u32,
}

/// How long a block of the output covers.
const BLOCK: Duration = Duration::from_secs(10);
/// The most of a stack copied for a sample: the frames near the top.
const STACK_CAP: usize = 128 << 10;
/// How often the list of threads is taken again.
const REFRESH: Duration = Duration::from_secs(2);
/// Cycles a thread must have run since the last tick to be sampled.
const MIN_CYCLES: u64 = 20_000;

/// `LARP_CPU_SAMPLE`'s value: `<start>[,<seconds>[,<hz>]]`.
pub(crate) fn parse(value: &str) -> Option<Schedule> {
    let mut parts = value.split(',').map(str::trim);
    let seconds = |text: &str| {
        text.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
    };
    let first = parts.next()?;
    let (after_route, first) = match first.strip_prefix("route+") {
        Some(rest) => (true, rest),
        None => (false, first),
    };
    let start = seconds(first)?;
    let length = match parts.next() {
        Some(text) if !text.is_empty() => seconds(text).filter(|&v| v > 0.0)?,
        _ => 60.0,
    };
    let hz = match parts.next() {
        Some(text) if !text.is_empty() => text
            .parse::<u32>()
            .ok()
            .filter(|h| (1..=2000).contains(h))?,
        _ => 200,
    };
    if parts.next().is_some() {
        return None;
    }
    Some(Schedule {
        after_route,
        start: Duration::from_secs_f64(start.min(1e9)),
        length: Duration::from_secs_f64(length.min(1e9)),
        hz,
    })
}

/// Reads `LARP_CPU_SAMPLE` and, if it is set, starts the sampling thread.
/// `beside` is a file whose folder the output goes to (`crashes.log`).
pub fn sample_cpu_on_schedule(beside: &Path) {
    let Ok(value) = larp_core::switch::var("LARP_CPU_SAMPLE") else {
        return;
    };
    let Some(schedule) = parse(&value) else {
        tracing::warn!(
            value,
            "cpu samples: LARP_CPU_SAMPLE is <start s>[,<seconds>[,<hz>]]; not sampling"
        );
        return;
    };
    let out = larp_core::switch::var_os("LARP_CPU_SAMPLE_OUT")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            beside.with_file_name(format!("cpu-samples-{}.txt", std::process::id()))
        });
    let begun = Instant::now();
    let spawned = std::thread::Builder::new()
        .name("larp cpu sampler".into())
        .spawn(move || {
            let begun = if schedule.after_route {
                wait_for_route()
            } else {
                begun
            };
            std::thread::sleep(schedule.start.saturating_sub(begun.elapsed()));
            run(schedule, &out);
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "cpu samples: the sampling thread could not start");
    }
}

/// Whether a bench route has started, and the sampler's wake.
static ROUTE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

/// A bench route started: a `route+` schedule counts from now (the first
/// call; later ones change nothing).
pub fn route_started() {
    let (started, wake) = &ROUTE;
    let mut started = started.lock().unwrap_or_else(PoisonError::into_inner);
    if !*started {
        *started = true;
        wake.notify_all();
    }
}

/// Waits until [`route_started`] and returns when it was seen.
fn wait_for_route() -> Instant {
    let (started, wake) = &ROUTE;
    let mut started = started.lock().unwrap_or_else(PoisonError::into_inner);
    while !*started {
        started = wake.wait(started).unwrap_or_else(PoisonError::into_inner);
    }
    tracing::info!("cpu samples: the bench route started; the window counts from now");
    Instant::now()
}

fn run(schedule: Schedule, out: &Path) {
    tracing::info!(
        path = %out.display(),
        seconds = schedule.length.as_secs_f64(),
        hz = schedule.hz,
        "cpu samples: sampling every thread's stack, weighted by its CPU cycles"
    );
    let period = Duration::from_secs_f64(1.0 / f64::from(schedule.hz));
    let began = Instant::now();
    let end = began + schedule.length;
    let mut sampler = Sampler::new();
    let mut block_from = Duration::ZERO;
    let mut next = began;
    let mut names = HashMap::new();
    let mut totals: HashMap<u32, (String, u64)> = HashMap::new();
    let mut cycles_per_second = 0.0;
    loop {
        sampler.tick();
        let now = Instant::now();
        let done = now >= end;
        if done || now.duration_since(began) - block_from >= BLOCK {
            let block = sampler.take();
            cycles_per_second = sampler.cycles_per_second();
            for (tid, used) in &block.threads {
                let total = totals.entry(*tid).or_insert_with(|| (used.label(), 0));
                total.1 += used.cycles;
            }
            let at = now.duration_since(began);
            let text = block_text(
                &block,
                block_from,
                at,
                unix_now(),
                cycles_per_second,
                &mut |pc| {
                    names
                        .entry(pc)
                        .or_insert_with(|| locate(pc as usize))
                        .clone()
                },
            );
            if let Err(e) = append(out, &text) {
                tracing::warn!(path = %out.display(), error = %e, "cpu samples: not written");
                return;
            }
            block_from = at;
        }
        if done {
            break;
        }
        next += period;
        let now = Instant::now();
        if next > now {
            std::thread::sleep(next - now);
        } else {
            next = now;
        }
    }
    let mut top: Vec<_> = totals.into_values().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1));
    let seconds = schedule.length.as_secs_f64().max(1e-3);
    let busiest: Vec<String> = top
        .iter()
        .take(8)
        .map(|(label, cycles)| {
            format!(
                "{label} {:.0}%",
                *cycles as f64 / cycles_per_second.max(1.0) / seconds * 100.0
            )
        })
        .collect();
    tracing::info!(path = %out.display(), busiest = %busiest.join(", "), "cpu samples: done (share of one core each)");
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn append(path: &Path, text: &str) -> std::io::Result<()> {
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?
        .write_all(text.as_bytes())
}

/// What one thread ran in a block.
#[derive(Debug, Default, Clone)]
pub(crate) struct Used {
    pub(crate) name: String,
    pub(crate) start: String,
    pub(crate) cycles: u64,
    pub(crate) stacks: u32,
}

impl Used {
    fn label(&self) -> String {
        if self.name.is_empty() {
            self.start.clone()
        } else {
            self.name.clone()
        }
    }
}

/// A block's samples: each thread's use, and the cycles charged to each
/// stack (innermost frame first).
#[derive(Debug, Default)]
pub(crate) struct Block {
    pub(crate) threads: HashMap<u32, Used>,
    pub(crate) stacks: HashMap<(u32, Vec<u64>), u64>,
}

/// The block's lines ([module docs](self)); `name` says a frame.
pub(crate) fn block_text(
    block: &Block,
    from: Duration,
    to: Duration,
    unix: f64,
    cycles_per_second: f64,
    name: &mut dyn FnMut(u64) -> String,
) -> String {
    let per_us = (cycles_per_second / 1e6).max(1e-9);
    let mut text = format!(
        "W\t{:.3}\t{:.3}\t{unix:.3}\t{cycles_per_second:.0}\n",
        from.as_secs_f64(),
        to.as_secs_f64()
    );
    let mut threads: Vec<_> = block.threads.iter().collect();
    threads.sort_by(|a, b| b.1.cycles.cmp(&a.1.cycles).then(a.0.cmp(b.0)));
    for (tid, used) in threads {
        text += &format!(
            "T\t{tid}\t{:.3}\t{}\t{}\t{}\n",
            used.cycles as f64 / per_us / 1000.0,
            used.stacks,
            used.name.replace(['\t', '\n'], " "),
            used.start
        );
    }
    let mut stacks: Vec<_> = block.stacks.iter().collect();
    stacks.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for ((tid, frames), cycles) in stacks {
        let folded: Vec<String> = frames.iter().rev().map(|&pc| name(pc)).collect();
        text += &format!(
            "S\t{tid}\t{:.0}\t{}\n",
            *cycles as f64 / per_us,
            folded.join(";")
        );
    }
    text
}

struct Watched {
    handle: HANDLE,
    cycles: u64,
    used: Used,
}

/// The sampling state: the threads watched and the block being gathered.
pub(crate) struct Sampler {
    me: u32,
    threads: HashMap<u32, Watched>,
    refreshed: Option<Instant>,
    block: Block,
    clock: (Instant, u64),
    rate: f64,
}

// SAFETY: the thread handles are process-wide and used by one thread at once.
unsafe impl Send for Sampler {}

impl Sampler {
    pub(crate) fn new() -> Sampler {
        Sampler {
            // SAFETY: plain query.
            me: unsafe { GetCurrentThreadId() },
            threads: HashMap::new(),
            refreshed: None,
            block: Block::default(),
            clock: (Instant::now(), tsc()),
            rate: 0.0,
        }
    }

    /// The cycle counter's rate, measured over the time sampled so far.
    pub(crate) fn cycles_per_second(&mut self) -> f64 {
        let seconds = self.clock.0.elapsed().as_secs_f64();
        if seconds > 0.05 {
            self.rate = tsc().wrapping_sub(self.clock.1) as f64 / seconds;
        }
        self.rate
    }

    /// The block gathered so far; a new one starts.
    pub(crate) fn take(&mut self) -> Block {
        std::mem::take(&mut self.block)
    }

    /// One tick: every thread that ran since the last has its stack taken
    /// and the cycles it ran charged to it.
    pub(crate) fn tick(&mut self) {
        if self.refreshed.is_none_or(|at| at.elapsed() >= REFRESH) {
            self.refresh();
        }
        for (&tid, watched) in &mut self.threads {
            let Some(cycles) = cycles_of(watched.handle) else {
                continue;
            };
            let ran = cycles.saturating_sub(watched.cycles);
            watched.cycles = cycles;
            if ran < MIN_CYCLES {
                continue;
            }
            let used = self.block.threads.entry(tid).or_insert_with(|| Used {
                name: watched.used.name.clone(),
                start: watched.used.start.clone(),
                ..Used::default()
            });
            used.cycles += ran;
            let (frames, _) = frames_of_capped(watched.handle, STACK_CAP);
            if frames.is_empty() {
                continue;
            }
            used.stacks += 1;
            *self.block.stacks.entry((tid, frames)).or_insert(0) += ran;
        }
    }

    /// Takes the list of the process's threads again: new ones are opened
    /// (their cycles so far are not charged), gone ones closed.
    fn refresh(&mut self) {
        self.refreshed = Some(Instant::now());
        let ids = thread_ids(self.me);
        self.threads.retain(|tid, watched| {
            let keep = ids.contains(tid);
            if !keep {
                // SAFETY: opened in `refresh`.
                unsafe { CloseHandle(watched.handle) };
            }
            keep
        });
        for tid in ids {
            if self.threads.contains_key(&tid) {
                continue;
            }
            // SAFETY: opens a thread of this process.
            let handle = unsafe {
                OpenThread(
                    THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                    0,
                    tid,
                )
            };
            if handle.is_null() {
                continue;
            }
            let cycles = cycles_of(handle).unwrap_or(0);
            let used = Used {
                name: name_of(handle),
                start: locate(start_of(handle)),
                ..Used::default()
            };
            self.threads.insert(
                tid,
                Watched {
                    handle,
                    cycles,
                    used,
                },
            );
        }
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        for watched in self.threads.values() {
            // SAFETY: opened in `refresh`.
            unsafe { CloseHandle(watched.handle) };
        }
    }
}

/// The CPU cycles `thread` has run: its cycle count, or where the system
/// does not keep one (Wine), its CPU time at a nominal 3 GHz.
fn cycles_of(thread: HANDLE) -> Option<u64> {
    let mut cycles = 0u64;
    // SAFETY: an open thread handle and a u64 to write.
    if unsafe { QueryThreadCycleTime(thread, &mut cycles) } != 0 {
        return Some(cycles);
    }
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: an open thread handle and four FILETIMEs to write.
    if unsafe { GetThreadTimes(thread, &mut created, &mut exited, &mut kernel, &mut user) } == 0 {
        return None;
    }
    let hundreds = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    let seconds = (hundreds(kernel) + hundreds(user)) as f64 * 1e-7;
    Some((seconds * 3e9) as u64)
}

fn tsc() -> u64 {
    // SAFETY: reads the time-stamp counter; every x86-64 has it.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// The ids of this process's threads but `except`.
fn thread_ids(except: u32) -> Vec<u32> {
    // SAFETY: plain queries and a snapshot of the threads.
    let (process, snapshot) = unsafe {
        (
            GetCurrentProcessId(),
            CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
        )
    };
    let mut ids = Vec::new();
    if snapshot == INVALID_HANDLE_VALUE {
        return ids;
    }
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process && entry.th32ThreadID != except {
            ids.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: opened above.
    unsafe { CloseHandle(snapshot) };
    ids
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    #[test]
    fn parse_reads_start_seconds_and_rate() {
        let at = |s: f64| Duration::from_secs_f64(s);
        let plain = |start, length, hz| {
            Some(Schedule {
                after_route: false,
                start: at(start),
                length: at(length),
                hz,
            })
        };
        assert_eq!(parse("90"), plain(90.0, 60.0, 200));
        assert_eq!(parse("30.5, 20"), plain(30.5, 20.0, 200));
        assert_eq!(parse("0,10,1000"), plain(0.0, 10.0, 1000));
        assert_eq!(parse("5,,50"), plain(5.0, 60.0, 50));
        assert_eq!(
            parse("route+60,30,100"),
            Some(Schedule {
                after_route: true,
                start: at(60.0),
                length: at(30.0),
                hz: 100
            })
        );
    }

    #[test]
    fn parse_refuses_what_it_cannot_honour() {
        for bad in [
            "",
            "x",
            "-1",
            "inf",
            "5,0",
            "5,-2",
            "5,10,0",
            "5,10,5000",
            "5,10,abc",
            "1,2,3,4",
            "route+",
            "route+-1",
            "bench+5",
        ] {
            assert_eq!(parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn block_text_lists_threads_then_stacks_outermost_first_in_cpu_time() {
        let mut block = Block::default();
        block.threads.insert(
            7,
            Used {
                name: "render".into(),
                start: "game.exe+0x10".into(),
                cycles: 3_000_000,
                stacks: 2,
            },
        );
        block.threads.insert(
            9,
            Used {
                name: String::new(),
                start: "larp_engine.dll+0x20".into(),
                cycles: 1_000_000,
                stacks: 1,
            },
        );
        block.stacks.insert((7, vec![0x30, 0x20, 0x10]), 2_000_000);
        block.stacks.insert((7, vec![0x31, 0x10]), 1_000_000);
        block.stacks.insert((9, vec![0x40]), 1_000_000);
        let mut name = |pc: u64| format!("m+{pc:#x}");
        // 1e9 cycles a second: 1000 cycles a microsecond.
        let text = block_text(
            &block,
            Duration::from_secs(10),
            Duration::from_secs(20),
            1.5,
            1e9,
            &mut name,
        );
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "W\t10.000\t20.000\t1.500\t1000000000");
        assert_eq!(lines[1], "T\t7\t3.000\t2\trender\tgame.exe+0x10");
        assert_eq!(lines[2], "T\t9\t1.000\t1\t\tlarp_engine.dll+0x20");
        assert_eq!(lines[3], "S\t7\t2000\tm+0x10;m+0x20;m+0x30");
        assert_eq!(lines[4], "S\t7\t1000\tm+0x10;m+0x31");
        assert_eq!(lines[5], "S\t9\t1000\tm+0x40");
        assert_eq!(lines.len(), 6);
    }

    #[inline(never)]
    fn spin(stop: &AtomicBool, turns: &AtomicU32) {
        while !stop.load(Ordering::Relaxed) {
            turns.fetch_add(1, Ordering::Relaxed);
            std::hint::spin_loop();
        }
    }

    #[test]
    fn a_busy_thread_is_charged_and_an_idle_one_is_not_sampled() {
        let stop = Arc::new(AtomicBool::new(false));
        let turns = Arc::new(AtomicU32::new(0));
        let (tx, rx) = std::sync::mpsc::channel();
        let busy = {
            let (stop, turns, tx) = (Arc::clone(&stop), Arc::clone(&turns), tx.clone());
            std::thread::spawn(move || {
                // SAFETY: plain query.
                tx.send(unsafe { GetCurrentThreadId() }).unwrap();
                spin(&stop, &turns);
            })
        };
        let (idle_stop_tx, idle_stop_rx) = std::sync::mpsc::channel::<()>();
        let idle = std::thread::spawn(move || {
            // SAFETY: plain query.
            tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            let _ = idle_stop_rx.recv();
        });
        let (a, b) = (rx.recv().unwrap(), rx.recv().unwrap());
        while turns.load(Ordering::Relaxed) == 0 {
            std::hint::spin_loop();
        }
        let mut sampler = Sampler::new();
        let began = Instant::now();
        while began.elapsed() < Duration::from_millis(300) {
            sampler.tick();
            std::thread::sleep(Duration::from_millis(5));
        }
        let block = sampler.take();
        stop.store(true, Ordering::Relaxed);
        drop(idle_stop_tx);
        busy.join().unwrap();
        idle.join().unwrap();
        let (busy_id, idle_id) = if block.threads.get(&a).is_some_and(|u| u.stacks > 0) {
            (a, b)
        } else {
            (b, a)
        };
        let used = block
            .threads
            .get(&busy_id)
            .expect("the busy thread was charged");
        assert!(
            used.stacks >= 5,
            "busy thread sampled {} times",
            used.stacks
        );
        assert!(used.cycles >= 5 * MIN_CYCLES);
        assert!(
            block.threads.get(&idle_id).is_none_or(|u| u.stacks == 0),
            "the idle thread was sampled"
        );
        let charged: u64 = block
            .stacks
            .iter()
            .filter(|((tid, _), _)| *tid == busy_id)
            .map(|(_, c)| c)
            .sum();
        assert!(charged > 0);
        assert!(
            block
                .stacks
                .keys()
                .filter(|(tid, _)| *tid == busy_id)
                .all(|(_, frames)| !frames.is_empty())
        );
    }
}
