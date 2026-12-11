//! `LARP_RESET_PROFILE=1`: where the title's frame reset spends its time
//! (HOME-3143). The reset (a change of render scale, shadow map size, GI,
//! ray-tracing structure quality, volumetrics) runs every registered
//! callback in a row on one thread and the frame waits for all of it. With
//! the variable set, `apps/larp` times each callback (by its function's
//! offset in the image) and the reset's pre- and post-steps, and the layer
//! entries the title reaches during the reset sum their time here by class:
//! resource creation, releases, heaps, title memory, views, pipelines,
//! ray-tracing structures, the title's sleeps (its polls of fences and
//! pools) and the upscaler's feature. The frames after the reset are summed
//! the same way ([`AFTER_FRAMES`]): what the reset leaves for them.
//!
//! One line per reset, one per callback that took [`CALLBACK_LINE_MS`] or
//! more, one for the frames after. Off by default; off, every timer is a
//! relaxed load.

use std::cell::Cell;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// What a timed layer entry does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// A resource made (committed, placed or at an address).
    Resource,
    /// A resource or heap released.
    Release,
    /// A resource or descriptor heap made.
    Heap,
    /// The title's virtual memory (reserve, commit, free).
    Memory,
    /// A view or sampler written.
    View,
    /// A pipeline state made.
    Pipeline,
    /// A ray-tracing structure's sizes asked or its build recorded.
    Bvh,
    /// The title's `Sleep` (its polls of a fence's value or a pool).
    Wait,
    /// The upscaler's or frame generation's feature made.
    Upscaler,
    /// The title's physical pages allocated, freed or mapped (larp's
    /// placeholder and section views). Counted inside other timers too.
    Map,
    /// The alias pool's host layout and its heap made (`crate::poolheap`).
    /// Counted inside other timers too.
    Layout,
}

const CLASSES: usize = 11;

impl Class {
    const ALL: [Class; CLASSES] = [
        Class::Resource,
        Class::Release,
        Class::Heap,
        Class::Memory,
        Class::View,
        Class::Pipeline,
        Class::Bvh,
        Class::Wait,
        Class::Upscaler,
        Class::Map,
        Class::Layout,
    ];

    /// Whether it is counted inside another class's timer (and does not
    /// hide the timers inside it): work under other entries that the
    /// profile is after.
    fn inner(self) -> bool {
        matches!(self, Class::Map | Class::Layout)
    }

    fn name(self) -> &'static str {
        match self {
            Class::Resource => "resource",
            Class::Release => "release",
            Class::Heap => "heap",
            Class::Memory => "memory",
            Class::View => "view",
            Class::Pipeline => "pipeline",
            Class::Bvh => "bvh",
            Class::Wait => "wait",
            Class::Upscaler => "upscaler",
            Class::Map => "map",
            Class::Layout => "layout",
        }
    }
}

/// Frames after a reset whose layer work is summed as what it left.
pub const AFTER_FRAMES: u64 = 3;

/// A callback's own line from this many ms.
pub const CALLBACK_LINE_MS: f64 = 0.1;

/// Time and count per class.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Sums {
    pub ns: [u64; CLASSES],
    pub n: [u64; CLASSES],
}

impl Sums {
    fn minus(&self, before: &Sums) -> Sums {
        let mut d = Sums::default();
        for i in 0..CLASSES {
            d.ns[i] = self.ns[i].saturating_sub(before.ns[i]);
            d.n[i] = self.n[i].saturating_sub(before.n[i]);
        }
        d
    }

    fn total_ns(&self) -> u64 {
        self.ns.iter().sum()
    }

    /// `class=count/ms` for every class that was reached.
    fn fields(&self) -> String {
        let mut out = String::new();
        for c in Class::ALL {
            let i = c as usize;
            if self.n[i] == 0 {
                continue;
            }
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(&format!("{}={}/{:.2}ms", c.name(), self.n[i], ms(self.ns[i])));
        }
        if out.is_empty() {
            out.push_str("none");
        }
        out
    }
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

struct AtomicSums {
    ns: [AtomicU64; CLASSES],
    n: [AtomicU64; CLASSES],
}

impl AtomicSums {
    const fn new() -> Self {
        Self { ns: [const { AtomicU64::new(0) }; CLASSES], n: [const { AtomicU64::new(0) }; CLASSES] }
    }

    fn add(&self, class: Class, ns: u64) {
        self.ns[class as usize].fetch_add(ns, Relaxed);
        self.n[class as usize].fetch_add(1, Relaxed);
    }

    fn get(&self) -> Sums {
        let mut s = Sums::default();
        for i in 0..CLASSES {
            s.ns[i] = self.ns[i].load(Relaxed);
            s.n[i] = self.n[i].load(Relaxed);
        }
        s
    }
}

/// One timed callback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Callback {
    pub index: usize,
    /// Its function's offset in the image.
    pub rva: usize,
    pub ns: u64,
    /// What the layer did for it, on the reset's thread.
    pub work: Sums,
}

/// Where a reset is.
const IDLE: u8 = 0;
const RESETTING: u8 = 1;
const AFTER: u8 = 2;

/// One profiler: the process has one ([`PROFILE`]); tests make their own.
pub struct Profile {
    state: AtomicU8,
    /// On the reset's thread, and on every other thread, while it runs.
    on: AtomicSums,
    off: AtomicSums,
    /// The frames after it, every thread.
    after: AtomicSums,
    after_until: AtomicU64,
    resets: AtomicU64,
    record: Mutex<Record>,
}

#[derive(Default)]
struct Record {
    started: Option<Instant>,
    callbacks: Vec<Callback>,
    pre_ns: u64,
    post_ns: u64,
    place_ns: u64,
    after_from: Option<Instant>,
}

/// What [`Profile::end`] says of one reset.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub reset: u64,
    pub total_ns: u64,
    pub pre_ns: u64,
    pub post_ns: u64,
    /// Of `post_ns`: the title's placement of its pools' items
    /// (`frame_reset_post_place_q`), the rest is their objects made.
    pub place_ns: u64,
    pub callbacks: Vec<Callback>,
    pub on: Sums,
    pub off: Sums,
}

impl Report {
    /// The reset's own line.
    pub fn line(&self) -> String {
        let cb_ns: u64 = self.callbacks.iter().map(|c| c.ns).sum();
        let mut top: Vec<&Callback> = self.callbacks.iter().collect();
        top.sort_by(|a, b| b.ns.cmp(&a.ns));
        let top: Vec<String> = top.iter().take(5).map(|c| format!("#{}@{:#x}={:.2}", c.index, c.rva, ms(c.ns))).collect();
        format!(
            "reset profile: reset {} total={:.2}ms callbacks={} in {:.2}ms pre={:.2}ms post={:.2}ms (place {:.2}ms) other={:.2}ms | reset thread: {} | other threads: {} | top: {}",
            self.reset,
            ms(self.total_ns),
            self.callbacks.len(),
            ms(cb_ns),
            ms(self.pre_ns),
            ms(self.post_ns),
            ms(self.place_ns),
            ms(self.total_ns.saturating_sub(cb_ns + self.pre_ns + self.post_ns)),
            self.on.fields(),
            self.off.fields(),
            top.join(" "),
        )
    }

    /// A line for each callback that took [`CALLBACK_LINE_MS`] or more.
    pub fn callback_lines(&self) -> Vec<String> {
        self.callbacks
            .iter()
            .filter(|c| ms(c.ns) >= CALLBACK_LINE_MS)
            .map(|c| {
                format!(
                    "reset profile:   reset {} cb #{} title+{:#x} {:.2}ms (layer {:.2}ms: {})",
                    self.reset,
                    c.index,
                    c.rva,
                    ms(c.ns),
                    ms(c.work.total_ns()),
                    c.work.fields()
                )
            })
            .collect()
    }
}

thread_local! {
    static ON_RESET_THREAD: Cell<bool> = const { Cell::new(false) };
    /// Nested timers count once, at the outermost.
    static DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// A running timer; its time is added as it drops.
pub struct Timed<'a>(Option<(&'a Profile, Class, Instant)>);

impl Drop for Timed<'_> {
    fn drop(&mut self) {
        if let Some((profile, class, start)) = self.0.take() {
            if !class.inner() {
                DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
            }
            profile.add(class, start.elapsed().as_nanos() as u64);
        }
    }
}

impl Profile {
    pub const fn new() -> Self {
        Self {
            state: AtomicU8::new(IDLE),
            on: AtomicSums::new(),
            off: AtomicSums::new(),
            after: AtomicSums::new(),
            after_until: AtomicU64::new(0),
            resets: AtomicU64::new(0),
            record: Mutex::new(Record { started: None, callbacks: Vec::new(), pre_ns: 0, post_ns: 0, place_ns: 0, after_from: None }),
        }
    }

    fn record(&self) -> std::sync::MutexGuard<'_, Record> {
        self.record.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Times a layer entry of `class` if a reset or the frames after one
    /// are being profiled.
    pub fn time(&self, class: Class) -> Timed<'_> {
        if self.state.load(Relaxed) == IDLE {
            return Timed(None);
        }
        if class.inner() {
            return Timed(Some((self, class, Instant::now())));
        }
        let outer = DEPTH.with(|d| {
            let depth = d.get();
            d.set(depth + 1);
            depth == 0
        });
        if !outer {
            DEPTH.with(|d| d.set(d.get() - 1));
            return Timed(None);
        }
        Timed(Some((self, class, Instant::now())))
    }

    fn add(&self, class: Class, ns: u64) {
        match self.state.load(Relaxed) {
            RESETTING => {
                if ON_RESET_THREAD.with(Cell::get) {
                    self.on.add(class, ns);
                } else {
                    self.off.add(class, ns);
                }
            }
            AFTER => self.after.add(class, ns),
            _ => {}
        }
    }

    /// The reset begins on this thread. Gives the line of the frames after
    /// the reset before, if they were not told yet.
    pub fn begin(&self) -> Option<String> {
        let after = self.after_line();
        ON_RESET_THREAD.with(|t| t.set(true));
        let mut r = self.record();
        r.started = Some(Instant::now());
        r.callbacks.clear();
        r.pre_ns = 0;
        r.post_ns = 0;
        r.place_ns = 0;
        self.state.store(RESETTING, Relaxed);
        after
    }

    /// What the layer did on the reset's thread so far (a callback's start).
    pub fn mark(&self) -> Sums {
        self.on.get()
    }

    /// A callback returned.
    pub fn callback(&self, index: usize, rva: usize, ns: u64, before: &Sums) {
        let work = self.on.get().minus(before);
        self.record().callbacks.push(Callback { index, rva, ns, work });
    }

    /// The pre-step (`pre`) or the post-step took `ns`.
    pub fn step(&self, pre: bool, ns: u64) {
        let mut r = self.record();
        if pre {
            r.pre_ns += ns;
        } else {
            r.post_ns += ns;
        }
    }

    /// The post-step's placement of its pools' items took `ns`.
    pub fn place(&self, ns: u64) {
        self.record().place_ns += ns;
    }

    /// Whether a reset is being profiled now.
    pub fn resetting(&self) -> bool {
        self.state.load(Relaxed) == RESETTING
    }

    /// The reset ends at `frame`; its report if it ran any callback or took
    /// a millisecond or more. The frames up to `frame + AFTER_FRAMES` are
    /// summed as its aftermath.
    pub fn end(&self, frame: u64) -> Option<Report> {
        ON_RESET_THREAD.with(|t| t.set(false));
        let on = self.on.get();
        let off = self.off.get();
        for s in [&self.on, &self.off, &self.after] {
            for i in 0..CLASSES {
                s.ns[i].store(0, Relaxed);
                s.n[i].store(0, Relaxed);
            }
        }
        let mut r = self.record();
        let total_ns = r.started.take().map(|s| s.elapsed().as_nanos() as u64).unwrap_or(0);
        let callbacks = std::mem::take(&mut r.callbacks);
        if callbacks.is_empty() && total_ns < 1_000_000 {
            self.state.store(IDLE, Relaxed);
            return None;
        }
        r.after_from = Some(Instant::now());
        self.after_until.store(frame + AFTER_FRAMES, Relaxed);
        self.state.store(AFTER, Relaxed);
        let reset = self.resets.fetch_add(1, Relaxed) + 1;
        Some(Report { reset, total_ns, pre_ns: r.pre_ns, post_ns: r.post_ns, place_ns: r.place_ns, callbacks, on, off })
    }

    /// A frame begins: the line of the frames after the last reset once
    /// they are over.
    pub fn frame(&self, frame: u64) -> Option<String> {
        if self.state.load(Relaxed) != AFTER || frame <= self.after_until.load(Relaxed) {
            return None;
        }
        self.after_line()
    }

    fn after_line(&self) -> Option<String> {
        if self.state.compare_exchange(AFTER, IDLE, Relaxed, Relaxed).is_err() {
            return None;
        }
        let sums = self.after.get();
        for i in 0..CLASSES {
            self.after.ns[i].store(0, Relaxed);
            self.after.n[i].store(0, Relaxed);
        }
        let from = self.record().after_from.take();
        let span = from.map(|f| f.elapsed()).unwrap_or(Duration::ZERO);
        Some(format!(
            "reset profile: reset {} after ({} frames, {:.1}ms): {}",
            self.resets.load(Relaxed),
            AFTER_FRAMES,
            span.as_secs_f64() * 1e3,
            sums.fields()
        ))
    }
}

impl Default for Profile {
    fn default() -> Self {
        Self::new()
    }
}

/// The process's profiler.
pub static PROFILE: Profile = Profile::new();

static ENABLED: OnceLock<bool> = OnceLock::new();

/// Whether `LARP_RESET_PROFILE` asks for it.
pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| larp_core::switch::on("LARP_RESET_PROFILE"))
}

/// Times a layer entry of `class` during a profiled reset or its
/// aftermath (nothing otherwise).
#[inline]
pub fn time(class: Class) -> Timed<'static> {
    PROFILE.time(class)
}

/// The render thread begins a frame (the aftermath's end).
pub fn frame_begins() {
    if let Some(line) = PROFILE.frame(crate::frame::current()) {
        tracing::info!("{line}");
    }
}

/// The reset begins on this thread.
pub fn begin() {
    if let Some(line) = PROFILE.begin() {
        tracing::info!("{line}");
    }
}

/// The reset ended: its lines.
pub fn end() {
    if let Some(report) = PROFILE.end(crate::frame::current()) {
        tracing::info!("{}", report.line());
        for line in report.callback_lines() {
            tracing::info!("{line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spin(d: Duration) {
        let t = Instant::now();
        while t.elapsed() < d {}
    }

    #[test]
    fn nothing_is_timed_outside_a_reset() {
        let p = Profile::new();
        {
            let _t = p.time(Class::Resource);
        }
        assert_eq!(p.mark(), Sums::default());
        assert!(p.end(10).is_none());
        assert!(p.frame(100).is_none());
    }

    #[test]
    fn a_callbacks_work_is_its_own_and_other_threads_apart() {
        let p = Profile::new();
        assert!(p.begin().is_none());
        let before = p.mark();
        {
            let _t = p.time(Class::Resource);
            let _nested = p.time(Class::View);
            spin(Duration::from_micros(200));
        }
        std::thread::scope(|s| {
            s.spawn(|| {
                let _t = p.time(Class::Pipeline);
            });
        });
        p.callback(3, 0x1234, 400_000, &before);
        let before = p.mark();
        p.callback(4, 0x5678, 50_000, &before);
        p.step(true, 1_000);
        let r = p.end(7).expect("a reset with callbacks reports");
        assert_eq!(r.reset, 1);
        assert_eq!(r.pre_ns, 1_000);
        assert_eq!(r.callbacks.len(), 2);
        let first = r.callbacks[0];
        assert_eq!((first.index, first.rva), (3, 0x1234));
        assert_eq!(first.work.n[Class::Resource as usize], 1);
        assert_eq!(first.work.n[Class::View as usize], 0, "a nested timer counts once");
        assert!(first.work.ns[Class::Resource as usize] >= 200_000);
        assert_eq!(r.callbacks[1].work, Sums::default());
        assert_eq!(r.on.n[Class::Pipeline as usize], 0);
        assert_eq!(r.off.n[Class::Pipeline as usize], 1);
        let line = r.line();
        assert!(line.contains("callbacks=2"), "{line}");
        assert!(line.contains("#3@0x1234=0.40"), "{line}");
        let lines = r.callback_lines();
        assert_eq!(lines.len(), 1, "only the callback over the line's threshold: {lines:?}");
        assert!(lines[0].contains("title+0x1234") && lines[0].contains("resource=1/"), "{}", lines[0]);
    }

    #[test]
    fn the_frames_after_a_reset_are_summed_until_they_are_over() {
        let p = Profile::new();
        p.begin();
        let before = p.mark();
        p.callback(0, 0x10, 10, &before);
        p.end(20).unwrap();
        {
            let _t = p.time(Class::Upscaler);
        }
        assert!(p.frame(20 + AFTER_FRAMES).is_none());
        let line = p.frame(21 + AFTER_FRAMES).expect("the aftermath's line once its frames are over");
        assert!(line.contains("reset 1 after") && line.contains("upscaler=1/"), "{line}");
        assert!(p.frame(30).is_none(), "told once");
        {
            let _t = p.time(Class::Upscaler);
        }
        assert_eq!(p.after.get(), Sums::default(), "nothing is summed once idle");
    }

    #[test]
    fn a_new_reset_tells_the_aftermath_of_the_one_before() {
        let p = Profile::new();
        p.begin();
        let before = p.mark();
        p.callback(0, 0x10, 10, &before);
        p.end(5).unwrap();
        let line = p.begin().expect("the aftermath cut short by the next reset");
        assert!(line.contains("reset 1 after") && line.contains("none"), "{line}");
        assert!(p.resetting());
    }

    #[test]
    fn inner_classes_count_inside_other_timers_and_hide_nothing() {
        let p = Profile::new();
        p.begin();
        let before = p.mark();
        {
            let _post = p.time(Class::Resource);
            {
                let _map = p.time(Class::Map);
                let _hidden = p.time(Class::View);
            }
            let _layout = p.time(Class::Layout);
        }
        {
            let _after_inner = p.time(Class::Heap);
        }
        p.callback(0, 0x10, 10, &before);
        p.step(false, 2_000);
        p.place(500);
        let r = p.end(1).unwrap();
        let n = r.on.n;
        assert_eq!(n[Class::Resource as usize], 1);
        assert_eq!(n[Class::Map as usize], 1, "an inner class counts inside another timer");
        assert_eq!(n[Class::Layout as usize], 1);
        assert_eq!(n[Class::View as usize], 0, "an inner timer does not make room for nested ones");
        assert_eq!(n[Class::Heap as usize], 1, "the depth is back to zero after inner timers");
        assert_eq!((r.post_ns, r.place_ns), (2_000, 500));
        assert!(r.line().contains("(place 0.00ms)"), "{}", r.line());
    }

    #[test]
    fn an_empty_quick_run_says_nothing() {
        let p = Profile::new();
        p.begin();
        assert!(p.end(1).is_none());
        assert!(!p.resetting());
        assert!(p.frame(100).is_none());
    }
}
