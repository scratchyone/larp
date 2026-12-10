//! `LARP_RECORD_COST`: what recording the title's command lists costs on
//! the CPU, and how much of the draw stream recurs, as one info line every
//! 5 s. Off by default; nothing is timed or kept when off (one relaxed load
//! per title list call).
//!
//! `LARP_RECORD_COST=1` times the layer's work in every title list call
//! (`crate::list::with_state`), the part of it spent in `State::bind`, and
//! each recording's span from its reset to its close (the title's own CPU
//! work between the calls included), by the TSC, per recording thread.
//!
//! `LARP_RECORD_COST=census` also keeps, per bound draw or dispatch, four
//! fingerprints of the title state it ran with, each the one before plus:
//! - `pipe`: the title pipeline, kind, heaps, targets, topology;
//! - `tables`: the descriptor table handles of every root parameter, and
//!   which parameters are constants or root views;
//! - `views`: the root view addresses and sizes, the vertex and index
//!   buffer views;
//! - `consts`: the root constants.
//!
//! At each close the recording's fingerprints go to a worker thread, which
//! counts the runs of consecutive equal fingerprints (the indirect calls a
//! no-reorder `ExecuteIndirect` conversion needs at best: within a run only
//! what `ExecuteIndirect` can change differs, the run's first state is set
//! directly) and aligns the recording with the last recording of the same
//! title list (or, failing that, the last with the same first fingerprints)
//! by a longest common subsequence (Myers): the share of draws that recur
//! frame to frame with the same structure, which a recorded-once,
//! patched-per-frame host stream could replay.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, mpsc};

const OFF: u8 = 1;
const TIMES: u8 = 2;
const CENSUS: u8 = 3;

static MODE: AtomicU8 = AtomicU8::new(0);

#[cold]
fn mode_init() -> u8 {
    let v = std::env::var("LARP_RECORD_COST").unwrap_or_default();
    let m = match v.trim().to_ascii_lowercase().as_str() {
        "census" => CENSUS,
        "1" | "on" | "true" | "times" => TIMES,
        _ => OFF,
    };
    tracing::info!(
        value = v.as_str(),
        times = m >= TIMES,
        census = m == CENSUS,
        "perf: record cost of title lists on the CPU (LARP_RECORD_COST, opt-in)"
    );
    MODE.store(m, Relaxed);
    m
}

#[inline]
fn mode() -> u8 {
    match MODE.load(Relaxed) {
        0 => mode_init(),
        m => m,
    }
}

#[inline]
pub(crate) fn on() -> bool {
    mode() >= TIMES
}

#[inline]
pub(crate) fn census_on() -> bool {
    mode() == CENSUS
}

#[inline]
pub(crate) fn ticks() -> u64 {
    // SAFETY: rdtsc is on every x86_64 CPU.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// One recording thread's totals, written by that thread alone (relaxed
/// load and store), read by the reporter.
#[derive(Default)]
struct Totals {
    calls: AtomicU64,
    call_ticks: AtomicU64,
    binds: AtomicU64,
    bind_ticks: AtomicU64,
    lists: AtomicU64,
    span_ticks: AtomicU64,
}

impl Totals {
    #[inline]
    fn add(field: &AtomicU64, n: u64) {
        field.store(field.load(Relaxed).wrapping_add(n), Relaxed);
    }
}

static THREADS: Mutex<Vec<Arc<Totals>>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: Arc<Totals> = {
        let t = Arc::new(Totals::default());
        THREADS.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
        t
    };
    /// Depth of nested title list calls on this thread: only the outermost
    /// is timed.
    static DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// A title list call's layer work, from `start` (a [`ticks`] value).
#[inline]
pub(crate) fn call_begin() -> u64 {
    DEPTH.with(|d| d.set(d.get() + 1));
    ticks()
}

#[inline]
pub(crate) fn call_end(start: u64) {
    let dt = ticks().wrapping_sub(start);
    let outer = DEPTH.with(|d| {
        let n = d.get().saturating_sub(1);
        d.set(n);
        n == 0
    });
    if outer {
        MINE.with(|t| {
            Totals::add(&t.calls, 1);
            Totals::add(&t.call_ticks, dt);
        });
    }
}

#[inline]
pub(crate) fn bind_end(start: u64) {
    let dt = ticks().wrapping_sub(start);
    MINE.with(|t| {
        Totals::add(&t.binds, 1);
        Totals::add(&t.bind_ticks, dt);
    });
}

static OPEN: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

/// A title list's recording began (its reset).
pub(crate) fn list_reset(list: usize) {
    if !on() {
        return;
    }
    let now = ticks();
    OPEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(list, now);
}

/// A title list's recording ended (its close); `census`: its fingerprints.
pub(crate) fn list_close(list: usize, census: Vec<[u64; 4]>) {
    if !on() {
        return;
    }
    let now = ticks();
    let began = OPEN.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|m| m.remove(&list));
    if let Some(b) = began {
        MINE.with(|t| {
            Totals::add(&t.lists, 1);
            Totals::add(&t.span_ticks, now.wrapping_sub(b));
        });
    }
    if census_on()
        && !census.is_empty()
        && let Some(tx) = worker()
    {
        let _ = tx.lock().unwrap_or_else(|e| e.into_inner()).send((list, census));
    }
}

/// The fingerprints of the state a draw or dispatch is bound with.
#[derive(Clone, Copy)]
pub(crate) struct Mix(u64);

impl Mix {
    pub(crate) fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    #[inline]
    pub(crate) fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    pub(crate) fn get(self) -> u64 {
        // Never 0: 0 marks nothing in the alignment.
        (self.0 ^ self.0 >> 29) | 1
    }
}

// ---- census worker ----

#[derive(Default, Clone, Copy)]
struct Window {
    recordings: u64,
    commands: u64,
    /// Runs of consecutive equal fingerprints, per level.
    runs: [u64; 4],
    /// Recordings that found an earlier recording to align with.
    matched_lists: u64,
    /// Commands of those recordings.
    matched_commands: u64,
    /// Commands aligned per level (an LCS over that level's fingerprint).
    aligned: [u64; 4],
    /// Alignments that gave up (too different) per level.
    gave_up: [u64; 4],
}

static WINDOW: Mutex<Window> = Mutex::new(Window {
    recordings: 0,
    commands: 0,
    runs: [0; 4],
    matched_lists: 0,
    matched_commands: 0,
    aligned: [0; 4],
    gave_up: [0; 4],
});

type Msg = (usize, Vec<[u64; 4]>);

fn worker() -> Option<&'static Mutex<mpsc::Sender<Msg>>> {
    static TX: OnceLock<Option<Mutex<mpsc::Sender<Msg>>>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Msg>();
        std::thread::Builder::new()
            .name("larp record census".into())
            .spawn(move || census_loop(&rx))
            .ok()?;
        Some(Mutex::new(tx))
    })
    .as_ref()
}

/// The longest alignment cost Myers is allowed (edit distance); past it the
/// recording counts as not aligned at that level.
const MAX_D: usize = 2048;

fn census_loop(rx: &mpsc::Receiver<Msg>) {
    let mut by_list: HashMap<usize, Vec<[u64; 4]>> = HashMap::new();
    let mut by_head: HashMap<u64, Vec<[u64; 4]>> = HashMap::new();
    let mut scratch = Vec::new();
    while let Ok((list, seq)) = rx.recv() {
        let mut w = Window { recordings: 1, commands: seq.len() as u64, ..Window::default() };
        for (level, runs) in w.runs.iter_mut().enumerate() {
            *runs = runs_of(&seq, level);
        }
        let head = head_key(&seq);
        let own = by_list.get(&list);
        let prev = match own {
            Some(p) if head_key(p) == head => Some(p),
            _ => by_head.get(&head).or(own),
        };
        if let Some(prev) = prev {
            w.matched_lists = 1;
            w.matched_commands = seq.len() as u64;
            for level in 0..4 {
                match lcs(prev, &seq, level, &mut scratch) {
                    Some(n) => w.aligned[level] = n as u64,
                    None => w.gave_up[level] = 1,
                }
            }
        }
        {
            let mut g = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
            g.recordings += w.recordings;
            g.commands += w.commands;
            g.matched_lists += w.matched_lists;
            g.matched_commands += w.matched_commands;
            for i in 0..4 {
                g.runs[i] += w.runs[i];
                g.aligned[i] += w.aligned[i];
                g.gave_up[i] += w.gave_up[i];
            }
        }
        if by_head.len() > 8192 {
            by_head.clear();
        }
        if by_list.len() > 8192 {
            by_list.clear();
        }
        by_head.insert(head, seq.clone());
        by_list.insert(list, seq);
    }
}

fn head_key(seq: &[[u64; 4]]) -> u64 {
    let mut m = Mix::new();
    for f in seq.iter().take(8) {
        m.add(f[0]);
    }
    m.add(seq.len().min(8) as u64);
    m.get()
}

/// Runs of consecutive commands with the same fingerprint at `level`.
fn runs_of(seq: &[[u64; 4]], level: usize) -> u64 {
    let mut runs = 0;
    let mut last = 0;
    for f in seq {
        if f[level] != last {
            runs += 1;
            last = f[level];
        }
    }
    runs
}

/// The length of a longest common subsequence of `a` and `b` at `level`
/// (Myers' greedy O((N+M)D)); None past [`MAX_D`] edits.
fn lcs(a: &[[u64; 4]], b: &[[u64; 4]], level: usize, v: &mut Vec<isize>) -> Option<usize> {
    let (n, m) = (a.len() as isize, b.len() as isize);
    let max = (n + m) as usize;
    let dmax = max.min(MAX_D);
    let off = dmax as isize + 1;
    v.clear();
    v.resize(2 * dmax + 3, 0);
    for d in 0..=dmax as isize {
        let mut k = -d;
        while k <= d {
            let i = (k + off) as usize;
            let mut x = if k == -d || (k != d && v[i - 1] < v[i + 1]) { v[i + 1] } else { v[i - 1] + 1 };
            let mut y = x - k;
            while x < n && y < m && a[x as usize][level] == b[y as usize][level] {
                x += 1;
                y += 1;
            }
            v[i] = x;
            if x >= n && y >= m {
                // d edits: d = (n - lcs) + (m - lcs).
                return Some(((n + m - d) / 2) as usize);
            }
            k += 2;
        }
    }
    None
}

// ---- report ----

struct Last {
    at: std::time::Instant,
    tsc: u64,
    sums: [u64; 6],
}

static LAST: Mutex<Option<Last>> = Mutex::new(None);

/// The 5 s line (`crate::host`), over `frames` frames.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let now = std::time::Instant::now();
    let tsc = ticks();
    let (sums, threads) = {
        let g = THREADS.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = [0u64; 6];
        let mut busy = 0;
        for t in g.iter() {
            let v = [
                t.calls.load(Relaxed),
                t.call_ticks.load(Relaxed),
                t.binds.load(Relaxed),
                t.bind_ticks.load(Relaxed),
                t.lists.load(Relaxed),
                t.span_ticks.load(Relaxed),
            ];
            if v[0] > 0 {
                busy += 1;
            }
            for i in 0..6 {
                s[i] = s[i].wrapping_add(v[i]);
            }
        }
        (s, busy)
    };
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(prev) = last.replace(Last { at: now, tsc, sums }) else {
        return;
    };
    let ns = now.saturating_duration_since(prev.at).as_nanos() as f64;
    let dt = tsc.wrapping_sub(prev.tsc) as f64;
    if dt <= 0.0 || ns <= 0.0 {
        return;
    }
    let ns_per_tick = ns / dt;
    let d: [f64; 6] = std::array::from_fn(|i| sums[i].wrapping_sub(prev.sums[i]) as f64);
    let ms = |ticks: f64| ticks * ns_per_tick / 1e6 / frames;
    let per = |ticks: f64, n: f64| if n > 0.0 { ticks * ns_per_tick / n } else { 0.0 };
    tracing::info!(
        "record cost: the layer's work in title list calls {:.2} ms CPU a frame ({:.0} calls, {:.0} ns each), \
         of it bind {:.2} ms ({:.0} draws+dispatches bound, {:.0} ns each; layer work per bound command all-in {:.0} ns); \
         {:.0} recordings a frame span {:.2} ms CPU reset to close (title and layer); {} recording threads",
        ms(d[1]),
        d[0] / frames,
        per(d[1], d[0]),
        ms(d[3]),
        d[2] / frames,
        per(d[3], d[2]),
        per(d[1], d[2]),
        d[4] / frames,
        ms(d[5]),
        threads,
    );
    if census_on() {
        let w = std::mem::take(&mut *WINDOW.lock().unwrap_or_else(|e| e.into_inner()));
        let c = w.commands as f64;
        let mc = w.matched_commands as f64;
        let pct = |x: u64, of: f64| if of > 0.0 { 100.0 * x as f64 / of } else { 0.0 };
        tracing::info!(
            "record census: {:.0} bound commands a frame in {:.0} recordings; runs of equal state (no reorder): \
             pipeline {:.0} ({:.1} a run), +tables {:.0} ({:.1}), +views {:.0} ({:.1}), +constants {:.0} ({:.1}); \
             recur vs the list's last recording ({:.1}% of recordings, {:.1}% of commands, matched): \
             pipeline {:.1}%, +tables {:.1}%, +views {:.1}%, +constants {:.1}% of matched commands aligned \
             (gave up {}/{}/{}/{})",
            c / frames,
            w.recordings as f64 / frames,
            w.runs[0] as f64 / frames,
            c / w.runs[0].max(1) as f64,
            w.runs[1] as f64 / frames,
            c / w.runs[1].max(1) as f64,
            w.runs[2] as f64 / frames,
            c / w.runs[2].max(1) as f64,
            w.runs[3] as f64 / frames,
            c / w.runs[3].max(1) as f64,
            pct(w.matched_lists, w.recordings as f64),
            pct(w.matched_commands, c),
            pct(w.aligned[0], mc),
            pct(w.aligned[1], mc),
            pct(w.aligned[2], mc),
            pct(w.aligned[3], mc),
            w.gave_up[0],
            w.gave_up[1],
            w.gave_up[2],
            w.gave_up[3],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(xs: &[u64]) -> Vec<[u64; 4]> {
        xs.iter().map(|&x| [x, x, x, x]).collect()
    }

    #[test]
    fn lcs_counts_common_subsequence() {
        let mut v = Vec::new();
        assert_eq!(lcs(&seq(&[1, 2, 3, 4]), &seq(&[1, 2, 3, 4]), 0, &mut v), Some(4));
        assert_eq!(lcs(&seq(&[1, 2, 3, 4]), &seq(&[1, 3, 4]), 0, &mut v), Some(3));
        assert_eq!(lcs(&seq(&[1, 2, 3, 4]), &seq(&[5, 1, 9, 2, 4]), 0, &mut v), Some(3));
        assert_eq!(lcs(&seq(&[]), &seq(&[1]), 0, &mut v), Some(0));
        assert_eq!(lcs(&seq(&[7, 8]), &seq(&[1, 2]), 0, &mut v), Some(0));
    }

    #[test]
    fn runs_count_changes() {
        assert_eq!(runs_of(&seq(&[1, 1, 2, 2, 2, 1]), 0), 3);
        assert_eq!(runs_of(&seq(&[]), 0), 0);
    }
}
