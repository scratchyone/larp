<<<<<<< HEAD
//! The performance panel, in a corner of the output: the title's frame rate and frame time over
//! the last second (with the rate frame generation presents at, while it runs, in brackets after
//! the title's) and a graph of the last frames' times, the same pair for the slowest hundredth and
//! thousandth of the last minute's frames and for its longest frame, how busy the card is and what
//! a frame copies, the process's and the card's memory (the card's as use / the limit of the kept
//! textures / budget), what of the card's memory each of the layer's pools holds
//! (`crate::hostmem`), and the host pipelines made and being made. F9 (`larp_hle`'s gameinput)
//! goes through its sizes: small (one line painted by [`super::painted`]: the rate, the frame time
//! and the 1 % low), medium (this panel, as text) and off. Shown from the start with
//! `LARP_PERF_OVERLAY` (`mini`, or `1` or `medium`). The settings menu, in the middle, shows
//! beside it.
||||||| eae4837
//! The performance panel, in the output's top left corner
//! ([`super::show_in_corner`]): the title's frame rate and frame time over
//! the last second (with the rate frame generation presents at, while it
//! runs, in brackets after the title's) and a graph of the last frames'
//! times, the same pair
//! for the slowest hundredth and thousandth of the last minute's frames and
//! for its longest frame, how busy the card is and what a frame copies, the
//! process's and the card's memory (the card's as use / the limit of the
//! kept textures / budget), what of the card's memory each of the layer's
//! pools holds (`crate::hostmem`), and the host pipelines made and being
//! made. Toggled with F9 (`larp_hle`'s
//! gameinput), shown from the start with `LARP_PERF_OVERLAY=1`. The
//! settings menu, in the middle, shows beside it.
=======
//! The performance overlay, in a top corner of the output
//! ([`super::show_in_corner`], the right one unless
//! `LARP_PERF_OVERLAY_CORNER=left`), on a see-through dark backdrop. F9
//! (`larp_hle`'s gameinput) cycles it through three modes ([`Mode`]):
>>>>>>> origin/stage2-v20
//!
<<<<<<< HEAD
//! Hidden, a present reads one atomic here (and, at most every 50 ms, F9: [`poll_key`]). Shown, each of the title's frames at the host's present
//! notes its time ([`frame`]), and four times a second the panel is made anew from counts kept
//! elsewhere: atomics, the frame line's per-second figures ([`second`]) and the system's memory
//! queries; no lock of the submission path is taken.
||||||| eae4837
//! Hidden, a present reads one atomic here. Shown, each of the title's
//! frames at the host's present notes its time ([`frame`]), and four times a
//! second the panel is made anew from counts kept elsewhere: atomics, the
//! frame line's per-second figures ([`second`]) and the system's memory
//! queries; no lock of the submission path is taken.
=======
//! - **Off.**
//! - **Compact:** a two-line strip: the title's frame rate and frame time
//!   with the 99th percentile, frame generation's multiplier and the rate
//!   it presents at; the card's busy share and busy time, its memory in use
//!   against the budget, and the process's CPU share and the CPU's time
//!   preparing a frame. Frame generation reads `FG off`, `FG paused`
//!   (Streamline's DLSS-G asked for but showing no generated frames now)
//!   or `FG <multiplier>x <presented fps>`.
//! - **Detailed:** a small panel: the same head and a graph of the last
//!   frames' times, the 95th/99th percentile and the 1%/0.1% lows of the
//!   last minute, frame generation; the GPU's busy share and time, the
//!   upscaler (DLSS RR and its preset or DLSS SR, with the render and output
//!   size), the card's memory by the layer's pools against the budget, the
//!   PC's memory shared with the card, Reflex's sleep; the CPU's: the
//!   process's share of the machine and its memory, preparing (recording
//!   and submitting), copies and copies back (ms and MB a frame), waiting
//!   for the card, draws a frame and those dropped without a pipeline,
//!   pipelines compiling, and the rolling upgrade's progress.
//!
//! `LARP_PERF_OVERLAY=off|compact|detailed` picks the mode at the start
//! (`1`, or any other value, is compact; default off).
//!
//! Colour accents read at a glance: green, amber and red for the frame
//! pacing (the 99th percentile against the mean), the card's busy share
//! (a card under 85% busy waits for the CPU) and the card's memory against
//! its budget.
//!
//! Off, a present reads one atomic here. On, each of the title's frames
//! at the host's present notes its time ([`frame`]: an `Instant` and a
//! push under an uncontended lock), and four times a second the panel is
//! made anew from counts kept elsewhere: atomics, the frame line's
//! per-second figures ([`second`]), the process's times (twice a second)
//! and the system's memory queries; nothing is counted per draw, and no
//! lock of the submission path is taken.
>>>>>>> origin/stage2-v20

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

<<<<<<< HEAD
/// The panel's size: off, small or medium.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Size {
    Off = 0,
    Small = 1,
    Medium = 2,
}

impl Size {
    pub fn of(n: u32) -> Size {
        match n % 3 {
            1 => Size::Small,
            2 => Size::Medium,
            _ => Size::Off,
        }
    }
}

/// Presses of F9 so far (the size is this modulo 3, [`Size::of`]), with the environment's start
/// size; [`UNREAD`] until the environment was read.
static TOGGLES: AtomicU32 = AtomicU32::new(UNREAD);
const UNREAD: u32 = u32::MAX;

/// [`TOGGLES`], read from the environment the first time.
fn toggles() -> u32 {
    let t = TOGGLES.load(Ordering::Acquire);
    if t != UNREAD {
        return t;
    }
    let start = match std::env::var("LARP_PERF_OVERLAY").unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" => Size::Off,
        "mini" | "small" => Size::Small,
        _ => Size::Medium,
    };
    let _ = TOGGLES.compare_exchange(UNREAD, start as u32, Ordering::AcqRel, Ordering::Acquire);
    TOGGLES.load(Ordering::Acquire)
||||||| eae4837
/// Toggles of the panel so far, odd while it shows; [`UNREAD`] until the
/// environment was read.
static TOGGLES: AtomicU32 = AtomicU32::new(UNREAD);
const UNREAD: u32 = u32::MAX;

/// [`TOGGLES`], read from the environment the first time.
fn toggles() -> u32 {
    let t = TOGGLES.load(Ordering::Acquire);
    if t != UNREAD {
        return t;
    }
    let on = std::env::var("LARP_PERF_OVERLAY").is_ok_and(|v| !matches!(v.trim(), "" | "0"));
    let _ = TOGGLES.compare_exchange(UNREAD, u32::from(on), Ordering::AcqRel, Ordering::Acquire);
    TOGGLES.load(Ordering::Acquire)
=======
/// What the overlay shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Off = 0,
    Compact = 1,
    Detailed = 2,
>>>>>>> origin/stage2-v20
}

<<<<<<< HEAD
/// The panel's size now.
pub fn size() -> Size {
    Size::of(toggles())
}

/// Whether F9 is held, as last seen.
static HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// F9 seen held or not (by the title's input or by [`poll_key`]): a press shows the next size.
pub fn key(held: bool) {
    if HELD.swap(held, Ordering::AcqRel) != held && held {
        toggle();
    }
}

/// F9 read while the game's window has the focus, at most every [`POLL_EVERY_MS`]: the title does not
/// poll its input at every moment (at the start, while it loads), and a press then was lost. (A
/// press is held for longer than that, and the queries are system calls: not made at each present.)
fn poll_key() {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1;
    let last = LAST.load(Ordering::Relaxed);
    if last != 0 && now - last < POLL_EVERY_MS {
        return;
    }
    LAST.store(now, Ordering::Relaxed);
    use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
    let mut pid = 0u32;
    // SAFETY: plain queries of the foreground window and the key's state.
    let ours = unsafe {
        let window = GetForegroundWindow();
        !window.is_invalid() && GetWindowThreadProcessId(window, Some(&mut pid)) != 0 && pid == std::process::id()
    };
    if ours {
        // SAFETY: as above.
        key(unsafe { GetAsyncKeyState(0x78) } as u16 & 0x8000 != 0);
    }
}

/// The time between two readings of F9 by [`poll_key`].
const POLL_EVERY_MS: u64 = 50;

/// The next size: small, medium, off, and small again.
pub fn toggle() {
    toggles();
    // Under the sampler's lock, so that a panel being made as it is hidden
    // is not shown after.
||||||| eae4837
/// Shows the panel if it is hidden, hides it if it shows.
pub fn toggle() {
    toggles();
    // Under the sampler's lock, so that a panel being made as it is hidden
    // is not shown after.
=======
impl Mode {
    /// The mode `LARP_PERF_OVERLAY` asks for: off when unset, empty, `0`,
    /// `off`, `false` or `no`; detailed for `detailed` (`2`, `full`);
    /// compact for anything else (`compact`, `1`, `on`).
    pub fn parse(value: Option<&str>) -> Mode {
        let Some(value) = value else { return Mode::Off };
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "false" | "no" => Mode::Off,
            "2" | "detailed" | "detail" | "full" => Mode::Detailed,
            _ => Mode::Compact,
        }
    }

    /// The mode F9 moves to: off, compact, detailed, off again.
    pub fn next(self) -> Mode {
        match self {
            Mode::Off => Mode::Compact,
            Mode::Compact => Mode::Detailed,
            Mode::Detailed => Mode::Off,
        }
    }

    fn of(bits: u32) -> Mode {
        match bits & 3 {
            1 => Mode::Compact,
            2 => Mode::Detailed,
            _ => Mode::Off,
        }
    }
}

/// The mode in the low two bits, and above them the times it was turned
/// on from off (a sampler of an earlier showing starts anew); [`UNREAD`]
/// until the environment was read.
static STATE: AtomicU32 = AtomicU32::new(UNREAD);
const UNREAD: u32 = u32::MAX;

/// [`STATE`], read from the environment the first time.
fn state() -> u32 {
    let s = STATE.load(Ordering::Acquire);
    if s != UNREAD {
        return s;
    }
    let mode = Mode::parse(std::env::var("LARP_PERF_OVERLAY").ok().as_deref());
    let _ = STATE.compare_exchange(UNREAD, mode as u32, Ordering::AcqRel, Ordering::Acquire);
    STATE.load(Ordering::Acquire)
}

/// The state after one press of the key in `state`.
fn cycled(state: u32) -> u32 {
    let mode = Mode::of(state);
    let showings = (state >> 2) + u32::from(mode == Mode::Off);
    (showings << 2) | mode.next() as u32
}

/// The mode shown now.
pub fn mode() -> Mode {
    Mode::of(state())
}

/// Moves the overlay to its next mode (F9) and returns it.
pub fn cycle() -> Mode {
    state();
    // Under the sampler's lock, so that a panel being made as the overlay
    // is turned off is not shown after.
>>>>>>> origin/stage2-v20
    let _sampler = sampler::lock();
<<<<<<< HEAD
    let now = Size::of(TOGGLES.fetch_add(1, Ordering::AcqRel).wrapping_add(1));
    if now == Size::Off {
||||||| eae4837
    if TOGGLES.fetch_add(1, Ordering::AcqRel).wrapping_add(1) % 2 == 0 {
=======
    let next = cycled(STATE.load(Ordering::Acquire));
    STATE.store(next, Ordering::Release);
    let mode = Mode::of(next);
    if mode == Mode::Off {
>>>>>>> origin/stage2-v20
        super::hide_corner();
    }
    super::painted::sized(now);
}

/// Shows the panel at `size` from now on (the settings menu): as F9 would after enough presses.
pub fn set_size(size: Size) {
    let t = toggles();
    let _sampler = sampler::lock();
    let ahead = (size as u32 + 3 - t % 3) % 3;
    if ahead == 0 {
        return;
    }
    TOGGLES.store(t + ahead, Ordering::Release);
    if size == Size::Off {
        super::hide_corner();
    }
    super::painted::sized(size);
}

/// Sessions of the panel so far: one more each time it shows after being off, so that its history
/// starts anew then but not from size to size.
fn session(t: u32) -> u32 {
    // Each round of three presses is one session; the start size counts as the first round's.
    t / 3
}

/// Frame generation now: frames shown for each of the title's (0: off), its name, whether it is
/// AMD's (one added to each), and whether Streamline presents the generated frames (our presents
/// then count only the title's).
pub(super) fn generation() -> (u32, &'static str, bool, bool) {
    if crate::slfg::live() {
        let n = crate::slfg::shown_per_frame();
        return if n > 1 { (n, "DLSS", false, true) } else { (0, "", false, true) };
    }
    match crate::dlssfg::running() {
        Some(g) => (
            crate::dlssfg::generated_each() + 1,
            g.name(),
            matches!(g, crate::dlssfg::Generator::Fsr | crate::dlssfg::Generator::Ditto),
            false,
        ),
        None => (0, "", false, false),
    }
    tracing::info!(?mode, "performance overlay (F9)");
    mode
}

/// Swap chain presents so far, on either path (the title's frames, and
/// frame generation's own with them).
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// A swap chain present was made.
pub(crate) fn presented() {
    PRESENTS.fetch_add(1, Ordering::Relaxed);
}

/// The frame line's figures of its last second (`host`'s meter): each a
/// frame's, but the busy share.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Second {
    /// The card's busy share in percent, if the card's clock is watched.
    pub(crate) busy_percent: Option<f64>,
    /// The title's mean frame time.
    pub(crate) frame_ms: f64,
    /// Preparing the host's submissions: recording and submitting.
    pub(crate) prep_ms: f64,
    /// The submitting thread waiting for the card.
    pub(crate) wait_ms: f64,
    /// Title memory copied for the card, and copied back from it.
    pub(crate) copy_ms: f64,
    pub(crate) copy_mb: f64,
    pub(crate) back_ms: f64,
    pub(crate) back_mb: f64,
    pub(crate) draws: f64,
    /// Draws dropped without a host pipeline.
    pub(crate) dropped: f64,
}

/// [`Second`]'s figures as f32 bits (NaN: not known yet), in its fields'
/// order.
static SECOND: [AtomicU32; 10] = [const { AtomicU32::new(u32::MAX) }; 10];

/// The frame line's figures of the second just counted.
pub(crate) fn second(s: Second) {
    let figures = [
        s.busy_percent.unwrap_or(f64::NAN),
        s.frame_ms,
        s.prep_ms,
        s.wait_ms,
        s.copy_ms,
        s.copy_mb,
        s.back_ms,
        s.back_mb,
        s.draws,
        s.dropped,
    ];
    for (to, v) in SECOND.iter().zip(figures) {
        to.store((v as f32).to_bits(), Ordering::Relaxed);
    }
}

/// The last [`second`]'s figures; none before the first.
fn last_second() -> Option<Second> {
    let f = SECOND.each_ref().map(|v| f64::from(f32::from_bits(v.load(Ordering::Relaxed))));
    if f[1].is_nan() {
        return None;
    }
    Some(Second {
        busy_percent: (!f[0].is_nan()).then_some(f[0]),
        frame_ms: f[1],
        prep_ms: f[2],
        wait_ms: f[3],
        copy_ms: f[4],
        copy_mb: f[5],
        back_ms: f[6],
        back_mb: f[7],
        draws: f[8],
        dropped: f[9],
    })
}

pub(crate) use sampler::frame;

<<<<<<< HEAD
/// Frame times (ms) for the 1% low, 0.1% low, and longest frame. Both F9
/// panels use the mean duration of the slowest fraction of title frames.
pub(super) fn frame_lows(times: impl ExactSizeIterator<Item = f32>) -> Option<[f32; 3]> {
    let count = times.len();
    if count < 100 {
        return None;
    }
    let mut samples: Vec<_> = times.collect();
    let one = count.div_ceil(100);
    let tenth = count.div_ceil(1000);
    let descending = |a: &f32, b: &f32| b.total_cmp(a);
    samples.select_nth_unstable_by(one - 1, descending);
    let tail = &mut samples[..one];
    tail.sort_unstable_by(descending);
    Some([tail.iter().sum::<f32>() / one as f32, tail[..tenth].iter().sum::<f32>() / tenth as f32, tail[0]])
}

#[cfg(test)]
#[test]
fn frame_lows_match_the_sorted_tail_across_cutoffs_and_ties() {
    for n in [0usize, 99, 100, 101, 200, 999, 1000, 1001, 3600] {
        let mut times: Vec<_> = (0..n).map(|i| (i * 37 % 53 + 5) as f32).collect();
        let got = frame_lows(times.iter().copied());
        if n < 100 {
            assert_eq!(got, None);
            continue;
        }
        times.sort_by(|a, b| b.total_cmp(a));
        let mean = |k: usize| times[..k].iter().sum::<f32>() / k as f32;
        assert_eq!(got, Some([mean(n.div_ceil(100)), mean(n.div_ceil(1000)), times[0]]));
    }
}

||||||| eae4837
=======
/// The arithmetic of the figures, apart from where they come from.
mod figures {
    /// The lows and percentiles have a figure from this many frames on.
    pub(super) const LOWS_LEAST: usize = 100;

    /// A window of frames' times summed up, all in milliseconds.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub(super) struct FrameStats {
        pub(super) mean: f32,
        /// The time 95% (99%) of the frames are no longer than.
        pub(super) p95: f32,
        pub(super) p99: f32,
        /// The mean time of the slowest hundredth (thousandth) of the
        /// frames, at least one: the "1% low" ("0.1% low") as a time.
        pub(super) low1: f32,
        pub(super) low01: f32,
        pub(super) longest: f32,
    }

    /// `times` (milliseconds, reordered) summed up; none under
    /// [`LOWS_LEAST`] frames. Linear in the frames: only the slowest
    /// twentieth is sorted.
    pub(super) fn frame_stats(times: &mut [f32]) -> Option<FrameStats> {
        let n = times.len();
        if n < LOWS_LEAST {
            return None;
        }
        let mean = times.iter().sum::<f32>() / n as f32;
        // The k slowest frames for a share: at least one.
        let slowest = |share: f64| ((n as f64 * share).ceil() as usize).clamp(1, n);
        let k95 = slowest(0.05);
        times.select_nth_unstable_by(k95 - 1, |a, b| b.total_cmp(a));
        let top = &mut times[..k95];
        top.sort_unstable_by(|a, b| b.total_cmp(a));
        let low = |k: usize| top[..k].iter().sum::<f32>() / k as f32;
        Some(FrameStats {
            mean,
            p95: top[k95 - 1],
            p99: top[slowest(0.01) - 1],
            low1: low(slowest(0.01)),
            low01: low(slowest(0.001)),
            longest: top[0],
        })
    }

    /// The newest frames of `times` (milliseconds, oldest first) that make
    /// up `over_ms`: their rate and mean time.
    pub(super) fn recent_rate(times: impl DoubleEndedIterator<Item = f32>, over_ms: f32) -> Option<(f32, f32)> {
        let (mut n, mut sum) = (0u32, 0.0f32);
        for ms in times.rev() {
            if sum >= over_ms {
                break;
            }
            (n, sum) = (n + 1, sum + ms);
        }
        (n > 0 && sum > 0.0).then(|| (n as f32 * 1000.0 / sum, sum / n as f32))
    }

    /// The process's share of the machine in percent, from the CPU time
    /// its threads took (`busy_100ns`, kernel and user, in the 100 ns units
    /// of `GetProcessTimes`) over `wall_s` seconds on `cpus` logical
    /// processors.
    pub(super) fn cpu_percent(busy_100ns: u64, wall_s: f64, cpus: u32) -> Option<f32> {
        (wall_s > 0.0 && cpus > 0).then(|| (busy_100ns as f64 * 1e-7 / (wall_s * f64::from(cpus)) * 100.0).min(100.0) as f32)
    }

    /// How a figure stands: fine, worth a look, or a problem.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Health {
        Good,
        Warn,
        Bad,
    }

    /// Frame pacing: the 99th percentile against the mean frame time.
    pub(super) fn pacing(p99: f32, mean: f32) -> Health {
        let ratio = p99 / mean.max(0.001);
        if ratio < 1.6 {
            Health::Good
        } else if ratio < 2.5 {
            Health::Warn
        } else {
            Health::Bad
        }
    }

    /// The card's busy share: a card that is not kept busy waits for the
    /// CPU (the title's, or the layer's).
    pub(super) fn gpu_busy(percent: f32) -> Health {
        if percent >= 85.0 {
            Health::Good
        } else if percent >= 60.0 {
            Health::Warn
        } else {
            Health::Bad
        }
    }

    /// The card's memory in use against the system's budget for it.
    pub(super) fn vram(used: u64, budget: u64) -> Health {
        if budget == 0 {
            return Health::Good;
        }
        let share = used as f64 / budget as f64;
        if share < 0.85 {
            Health::Good
        } else if share < 0.97 {
            Health::Warn
        } else {
            Health::Bad
        }
    }

    /// The upscaler as the panel names it, and the render and output size
    /// of its last dispatch (none before the first): `DLSS RR` with the
    /// preset asked for (unless the default), `DLSS SR`, or the
    /// upscaler's own name.
    pub(super) fn upscaler(name: &str, rr: Option<bool>, rr_preset: &str, sizes: [u32; 4]) -> (String, Option<String>) {
        let named = match (name, rr) {
            ("DLSS", Some(true)) if rr_preset != "default" => format!("DLSS RR  preset {rr_preset}"),
            ("DLSS", Some(true)) => "DLSS RR".to_owned(),
            ("DLSS", _) => "DLSS SR".to_owned(),
            (other, _) => other.to_owned(),
        };
        let [rw, rh, ow, oh] = sizes;
        let size = (rw > 0 && rh > 0 && ow > 0 && oh > 0).then(|| format!("{rw}x{rh} -> {ow}x{oh}"));
        (named, size)
    }

    /// A count a frame, short: `850`, `8.1k`, `12k`.
    pub(super) fn count(n: f64) -> String {
        if n < 999.5 {
            format!("{n:.0}")
        } else if n < 9_950.0 {
            format!("{:.1}k", n / 1e3)
        } else {
            format!("{:.0}k", n / 1e3)
        }
    }

    /// A time in milliseconds, a decimal under 100 ms.
    pub(super) fn ms(ms: f32) -> String {
        if ms < 99.95 { format!("{ms:.1}") } else { format!("{ms:.0}") }
    }

    /// Streamline's frame generation over a window of present samples
    /// (the title's presents and the frames DLSS-G showed, `seconds`
    /// apart): its multiplier (`last` when no title frame was presented)
    /// and the rate it presented at.
    pub(super) fn streamline_rate(presents: u64, shown: u64, seconds: f64, last: u32) -> (u32, Option<f32>) {
        let times = if presents > 0 { ((shown as f64 / presents as f64).round() as u32).max(1) } else { last.max(1) };
        let rate = (seconds > 0.0 && shown > 0).then(|| (shown as f64 / seconds) as f32);
        (times, rate)
    }

    /// Bytes as GB with a decimal.
    pub(super) fn gb(bytes: u64) -> f64 {
        bytes as f64 / f64::from(1u32 << 30)
    }
}

>>>>>>> origin/stage2-v20
mod sampler {
    use std::collections::VecDeque;
    use std::sync::{Mutex, MutexGuard, OnceLock};
    use std::time::{Duration, Instant};

    use super::super::{Band, CornerStyle, Panel, Row, Span, Tone};
    use super::figures::{self, FrameStats, Health, gb};
    use super::{Mode, Ordering, PRESENTS, STATE, Second, last_second, state};
    use crate::hostmem::{Place, Pool};
    use super::{BUSY, COPIED, Ordering, PRESENTS, Size, TOGGLES, session, toggles};

    /// The detailed panel's width in characters with English labels: its
    /// values are laid against it, and [`Panel::fit`] widens the panel when
    /// a translated label needs more. The graph has a bar for each three
    /// pixels of the width before scaling ([`graph`] frames).
    const COLUMNS: u16 = 30;
    /// The frames the graph has bars for at a panel `columns` wide.
    fn graph(columns: u16) -> usize {
        usize::from(columns) * 4
    }
    /// How often the panel is made anew.
    const REFRESH: Duration = Duration::from_millis(250);
    /// How often the process's CPU time is read (2 Hz).
    const CPU_EVERY: Duration = Duration::from_millis(500);
    /// The frames the rate and the time are of: the last second's.
    const RATE_OVER_MS: f32 = 1000.0;
    /// The frames the percentiles and the lows are of: the last minute's.
    const LOWS_OVER_MS: f32 = 60_000.0;
    /// The samples of the presents' count the presented rate is over (the
    /// last second's, at [`REFRESH`]).
    const PRESENT_SAMPLES: usize = 5;

    /// What the panel is made from, kept while it shows.
    pub(super) struct Sampler {
<<<<<<< HEAD
        /// The [`session`] it was started in: shown again, it starts anew.
        session: u32,
||||||| eae4837
        /// The [`TOGGLES`] it was started at: shown again, it starts anew.
        toggles: u32,
=======
        /// The showing it was started in ([`STATE`] above the mode): shown
        /// again, it starts anew.
        showing: u32,
        /// The mode the last panel was made for.
        mode: Mode,
>>>>>>> origin/stage2-v20
        last: Instant,
        /// The last frames' times, milliseconds, oldest first.
        times: VecDeque<f32>,
        /// The times of the last [`LOWS_OVER_MS`] of frames, oldest first,
        /// and their sum.
        minute: VecDeque<f32>,
        minute_ms: f32,
        /// A buffer the minute's times are summed up in, kept.
        scratch: Vec<f32>,
        refreshed: Option<Instant>,
        /// The presents' count and the frames Streamline's frame generation
        /// showed at the last refreshes, oldest first.
        presents: VecDeque<(Instant, u64, u64)>,
        /// The process's CPU time at the last reading (100 ns), and its
        /// share of the machine over the reading before.
        cpu: Option<(Instant, u64)>,
        cpu_percent: Option<f32>,
        /// The widest the panel was made in this mode: it does not narrow
        /// again as a row comes and goes or a figure loses a digit, which
        /// would move every value at the refresh.
        columns: u16,
    }

    static SAMPLER: Mutex<Option<Sampler>> = Mutex::new(None);

    pub(super) fn lock() -> MutexGuard<'static, Option<Sampler>> {
        SAMPLER.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// One of the title's frames reached the host's present (on either
    /// path).
    pub(crate) fn frame() {
<<<<<<< HEAD
        super::poll_key();
        let size = Size::of(toggles());
        if size == Size::Off {
            return;
        }
        if size == Size::Small {
            // (The small panel is painted: its record is `painted`'s.)
            super::super::painted::frame(PRESENTS.load(Ordering::Relaxed));
||||||| eae4837
        if toggles() % 2 == 0 {
=======
        if state() & 3 == Mode::Off as u32 {
>>>>>>> origin/stage2-v20
            return;
        }
        let mut held = lock();
<<<<<<< HEAD
        let t = TOGGLES.load(Ordering::Acquire);
        if Size::of(t) != Size::Medium {
||||||| eae4837
        let t = TOGGLES.load(Ordering::Acquire);
        if t % 2 == 0 {
=======
        let s = STATE.load(Ordering::Acquire);
        let mode = Mode::of(s);
        if mode == Mode::Off {
>>>>>>> origin/stage2-v20
            return;
        }
        let now = Instant::now();
<<<<<<< HEAD
        if held.as_ref().is_none_or(|s| s.session != session(t)) {
||||||| eae4837
        if held.as_ref().is_none_or(|s| s.toggles != t) {
=======
        if held.as_ref().is_none_or(|h| h.showing != s >> 2) {
>>>>>>> origin/stage2-v20
            *held = Some(Sampler {
<<<<<<< HEAD
                session: session(t),
||||||| eae4837
                toggles: t,
=======
                showing: s >> 2,
                mode,
>>>>>>> origin/stage2-v20
                last: now,
                times: VecDeque::with_capacity(graph(COLUMNS) + 1),
                minute: VecDeque::new(),
                minute_ms: 0.0,
                scratch: Vec::new(),
                refreshed: None,
                presents: VecDeque::with_capacity(PRESENT_SAMPLES + 1),
                cpu: None,
                cpu_percent: None,
                columns: 0,
            });
        }
        let h = held.as_mut().expect("made above");
        if h.refreshed.is_some() {
            let ms = now.duration_since(h.last).as_secs_f32() * 1000.0;
            h.times.push_back(ms);
            while h.times.len() > graph(COLUMNS.max(h.columns)) {
                h.times.pop_front();
            }
            h.minute.push_back(ms);
            h.minute_ms += ms;
            while h.minute.len() > 1 && h.minute_ms - h.minute[0] >= LOWS_OVER_MS {
                h.minute_ms -= h.minute.pop_front().unwrap_or(0.0);
            }
        }
        h.last = now;
        let switched = h.mode != mode;
        if !switched && h.refreshed.is_some_and(|at| now.duration_since(at) < REFRESH) {
            return;
        }
        if switched {
            (h.mode, h.columns) = (mode, 0);
        }
        h.refreshed = Some(now);
        h.presents.push_back((now, PRESENTS.load(Ordering::Relaxed), crate::slfg::shown()));
        if h.presents.len() > PRESENT_SAMPLES {
            h.presents.pop_front();
        }
        if h.cpu.is_none_or(|(at, _)| now.duration_since(at) >= CPU_EVERY) {
            let busy = process_cpu_time();
            if let (Some((at, before)), Some(busy)) = (h.cpu, busy) {
                h.cpu_percent =
                    figures::cpu_percent(busy.saturating_sub(before), now.duration_since(at).as_secs_f64(), cpus());
            }
            h.cpu = busy.map(|b| (now, b));
        }
        let figures = h.figures();
        let (panel, style) = match mode {
            Mode::Compact => (compact(&figures), CornerStyle { right: right(), compact: true }),
            _ => (detailed(&figures, &h.times), CornerStyle { right: right(), compact: false }),
        };
        let panel = panel.fit(h.columns);
        h.columns = panel.columns;
        super::super::show_in_corner(panel, style);
    }

    /// The overlay is against the output's right edge, unless
    /// `LARP_PERF_OVERLAY_CORNER=left`.
    fn right() -> bool {
        static RIGHT: OnceLock<bool> = OnceLock::new();
        *RIGHT.get_or_init(|| {
            !std::env::var("LARP_PERF_OVERLAY_CORNER").is_ok_and(|v| v.trim().eq_ignore_ascii_case("left"))
        })
    }

    /// The machine's logical processors.
    fn cpus() -> u32 {
        static CPUS: OnceLock<u32> = OnceLock::new();
        *CPUS.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get() as u32))
    }

    /// The CPU time the process's threads took so far, kernel and user, in
    /// 100 ns units (`GetProcessTimes`: a read of the process's counts).
    fn process_cpu_time() -> Option<u64> {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        let [mut created, mut exited, mut kernel, mut user] = [FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 }; 4];
        // SAFETY: our own process and four times to fill.
        let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) };
        let t = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
        (ok != 0).then(|| t(kernel) + t(user))
    }

    /// Everything a panel shows, read at a refresh.
    pub(super) struct Figures {
        /// The title's rate over the last second and its mean frame time.
        rate: Option<(f32, f32)>,
        /// Frame generation: off, paused, or what the swap chain is given
        /// while it runs.
        generated: Generation,
        stats: Option<FrameStats>,
        second: Option<Second>,
        cpu_percent: Option<f32>,
        /// The card's memory groups (`Host::video_memory_groups`).
        memory: Option<[[u64; 4]; 2]>,
        process: (u64, u64),
        upscaler: Option<(String, Option<String>)>,
        reflex_ms: Option<f32>,
        /// Host pipelines: made and loaded, being made, queued.
        pipelines: [u64; 4],
        rolling: Option<[u64; 2]>,
    }

    /// Frame generation as a panel shows it.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub(super) enum Generation {
        Off,
        /// Asked for but generating nothing now (Streamline's DLSS-G
        /// between frames with inputs).
        Paused,
        /// The generator, its multiplier and the rate presented.
        On(&'static str, u32, Option<f32>),
    }

    impl Sampler {
        fn generation(&self) -> Generation {
            let window = match (self.presents.front(), self.presents.back()) {
                (Some(&(t0, c0, s0)), Some(&(t1, c1, s1))) if t1 > t0 => {
                    Some((c1 - c0, s1 - s0, t1.duration_since(t0).as_secs_f64()))
                }
                _ => None,
            };
            let each = crate::dlssfg::generated_each();
            if each > 0 {
                let name = crate::dlssfg::running().map_or("FG", |g| g.name());
                return Generation::On(name, each + 1, window.map(|(presents, _, s)| (presents as f64 / s) as f32));
            }
            match crate::slfg::generating() {
                crate::slfg::Generating::Off => Generation::Off,
                crate::slfg::Generating::Paused => Generation::Paused,
                crate::slfg::Generating::On => {
                    let last = crate::slfg::shown_per_frame();
                    let (times, rate) = window
                        .map_or((last, None), |(presents, shown, s)| figures::streamline_rate(presents, shown, s, last));
                    Generation::On("DLSS", times, rate)
                }
            }
        }

        fn figures(&mut self) -> Figures {
            let generated = self.generation();
            self.scratch.clear();
            self.scratch.extend(self.minute.iter().copied());
            let upscaler = crate::dlss::answering().map(|(name, sizes)| {
                let preset = crate::rr::preset_name(crate::rr::preset());
                figures::upscaler(name, crate::rr::last_took_rr(), &preset, sizes)
            });
            Figures {
                rate: figures::recent_rate(self.times.iter().copied(), RATE_OVER_MS),
                generated,
                stats: figures::frame_stats(&mut self.scratch),
                second: last_second(),
                cpu_percent: self.cpu_percent,
                memory: crate::host::host().and_then(|h| h.video_memory_groups()),
                process: crate::host::process_memory(),
                upscaler,
                reflex_ms: crate::reflex::line_sleep_ms(),
                pipelines: crate::pipeline::host_counts(),
                rolling: crate::pipeline::rolling_progress(),
            }
        }
    }

    const GOOD: [u8; 3] = [112, 214, 142];
    const WARN: [u8; 3] = [240, 190, 84];
    const BAD: [u8; 3] = [255, 104, 104];

    fn health(h: Health) -> Tone {
        Tone::Rgb(match h {
            Health::Good => GOOD,
            Health::Warn => WARN,
            Health::Bad => BAD,
        })
    }

    /// The rate frame generation presents at.
    const GENERATED: [u8; 3] = [132, 204, 148];

    fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
        Span { column, text: text.into(), tone }
    }

    /// A span that ends at the detailed panel's right edge.
    fn right_span(text: impl Into<String>, tone: Tone) -> Span {
        let text = text.into();
        span(COLUMNS.saturating_sub(larp_core::i18n::display_width(&text) as u16), text, tone)
    }

    /// A row of a label at the left and its value at the right.
    fn line(label: &str, value: impl Into<String>, tone: Tone) -> Row {
        Row { band: Band::Plain, spans: vec![span(0, label, Tone::Dim), right_span(value, tone)] }
    }

    /// A section's first row: its name bright, its value at the right.
    fn section(name: &str, value: impl Into<String>, tone: Tone) -> Row {
        Row { band: Band::Plain, spans: vec![span(0, name, Tone::Heading), right_span(value, tone)] }
    }

    fn rule() -> Row {
        Row { band: Band::Rule, spans: Vec::new() }
    }

    /// A row of pieces of text laid one after the other.
    fn strip(pieces: &[(String, Tone)]) -> Row {
        let mut column = 0u16;
        let spans = pieces
            .iter()
            .map(|(text, tone)| {
                let s = span(column, text.clone(), *tone);
                column += larp_core::i18n::display_width(text) as u16;
                s
            })
            .collect();
        Row { band: Band::Plain, spans }
    }

    fn width(row: &Row) -> u16 {
        row.spans.last().map_or(0, |s| s.column + larp_core::i18n::display_width(&s.text) as u16)
    }

    /// The pacing's colour of the frame time figures (dim before enough
    /// frames).
    fn pacing(f: &Figures) -> Tone {
        f.stats.map_or(Tone::Dim, |s| health(figures::pacing(s.p99, s.mean)))
    }

    /// The card's busy share and busy time a frame (the share of the frame
    /// line's mean frame time).
    fn gpu(second: Option<Second>) -> Option<(f32, f32)> {
        let s = second?;
        let busy = s.busy_percent? as f32;
        Some((busy, busy / 100.0 * s.frame_ms as f32))
    }

    /// The two lines of the compact strip.
    pub(super) fn compact(f: &Figures) -> Panel {
        let p = pacing(f);
        let mut first = Vec::new();
        match f.rate {
            Some((fps, ms)) => {
                first.push((format!("{fps:>3.0}"), Tone::Heading));
                first.push((" fps".to_owned(), Tone::Dim));
                first.push((format!(" {:>5} ms", figures::ms(ms)), Tone::Value));
            }
            None => first.push(("  - fps".to_owned(), Tone::Dim)),
        }
        match f.stats {
            Some(s) => {
                first.push(("  p99".to_owned(), Tone::Dim));
                first.push((format!(" {:>5}", figures::ms(s.p99)), p));
            }
            None => first.push(("  p99     -".to_owned(), Tone::Dim)),
        }
        match f.generated {
            Generation::On(_, times, shown) => {
                first.push((format!("  FG {times}x"), Tone::Dim));
                first.push((shown.map_or("   -".to_owned(), |r| format!(" {r:>3.0}")), Tone::Rgb(GENERATED)));
            }
            Generation::Paused => {
                first.push(("  FG".to_owned(), Tone::Dim));
                first.push((" paused".to_owned(), Tone::Rgb(WARN)));
            }
            Generation::Off => first.push(("  FG off".to_owned(), Tone::Dim)),
        }
        let mut second = vec![("GPU".to_owned(), Tone::Dim)];
        match gpu(f.second) {
            Some((busy, ms)) => {
                second.push((format!(" {busy:>3.0}%"), health(figures::gpu_busy(busy))));
                second.push((format!(" {:>4}ms", figures::ms(ms)), Tone::Value));
            }
            None => second.push(("    -".to_owned(), Tone::Dim)),
        }
        if let Some(g) = f.memory {
            let [budget, used, ..] = g[0];
            second.push(("  VRAM".to_owned(), Tone::Dim));
            second.push((format!(" {:.1}/{:.1}G", gb(used), gb(budget)), health(figures::vram(used, budget))));
        }
        second.push(("  CPU".to_owned(), Tone::Dim));
        second.push((f.cpu_percent.map_or("    -".to_owned(), |c| format!(" {c:>3.0}%")), Tone::Value));
        second.push((f.second.map_or("   -".to_owned(), |s| format!(" {:>4}ms", figures::ms(s.prep_ms as f32))), Tone::Value));
        let rows = vec![strip(&first), strip(&second)];
        let columns = rows.iter().map(width).max().unwrap_or(0);
        Panel { columns, rows }
    }

    /// A pool's colour, distinct from the others' on the panel's dark
    /// ground.
    fn colour(pool: Pool) -> [u8; 3] {
        match pool {
            Pool::Streamed => [86, 156, 255],
            Pool::Textures => [255, 146, 72],
            Pool::Copies => [96, 206, 124],
            Pool::FedHeap => [236, 206, 76],
            Pool::Geometry => [184, 124, 255],
            Pool::RayTracing => [255, 98, 124],
            Pool::Bind => [80, 214, 214],
            Pool::FrameGen => [244, 124, 206],
            Pool::Sharpen => [140, 232, 176],
            Pool::Upload => [168, 196, 92],
            Pool::ReadBack => [204, 164, 126],
            Pool::Diagnostics => [164, 164, 196],
            Pool::AliasPool => [226, 232, 120],
        }
    }

    /// The free space of the layer's heaps, and the card's memory no pool
    /// names.
    const FREE: [u8; 3] = [112, 132, 162];
    const UNNAMED: [u8; 3] = [84, 92, 110];

    /// The card's memory by the layer's pools, one bar under the `VRAM`
    /// row: the pools and the free space of the layer's heaps stacked,
    /// largest first, and the memory no pool names after them, on a scale
    /// whose whole width is the larger of `budget` and `used` (or of what
    /// the pools hold), with a mark at the budget.
    fn memory_bar(budget: u64, used: u64) -> Row {
        let a = crate::hostmem::now();
        let mut parts: Vec<(u64, [u8; 3])> = a.largest(Place::Card).into_iter().map(|(p, bytes)| (bytes, colour(p))).collect();
        if a.free[Place::Card as usize] > 0 {
            parts.push((a.free[Place::Card as usize], FREE));
        }
        parts.sort_by_key(|&(bytes, _)| std::cmp::Reverse(bytes));
        let named = a.total(Place::Card);
        let scale = budget.max(used).max(named).max(1);
        let share = |bytes: u64| (u128::from(bytes) * u128::from(u16::MAX) / u128::from(scale)) as u16;
        let stacked = parts.iter().map(|&(bytes, c)| (share(bytes), c)).chain([(share(used.saturating_sub(named)), UNNAMED)]).collect();
        Row { band: Band::Meter { parts: stacked, mark: Some(share(budget)), thick: 3 }, spans: Vec::new() }
    }

<<<<<<< HEAD
    impl Sampler {
        fn panel(&self) -> Panel {
            // The title's frames: the last second's rate, large, and its
            // frame time; after the rate, in brackets, what the swap chain
            // was given while frame generation runs.
            let (mut n, mut sum) = (0u32, 0.0f32);
            for &ms in self.times.iter().rev() {
                if sum >= RATE_OVER_MS {
                    break;
                }
                (n, sum) = (n + 1, sum + ms);
            }
            let (each, _, _, streamline) = super::generation();
            let shown = if streamline {
                // (Streamline presents the generated frames itself: the title's rate times them.)
                (each > 1 && n > 0).then(|| f64::from(n) * 1000.0 / f64::from(sum) * f64::from(each))
            } else {
                match (self.presents.front(), self.presents.back()) {
                    (Some(&(t0, c0)), Some(&(t1, c1))) if each > 0 && t1 > t0 => {
                        Some((c1 - c0) as f64 / t1.duration_since(t0).as_secs_f64())
                    }
                    _ => None,
                }
            };
            let longest = self.times.iter().copied().fold(0.0f32, f32::max);
            let mut head = Vec::new();
            if n > 0 {
                let rate = format!("{:.0}", n as f32 * 1000.0 / sum);
||||||| eae4837
    impl Sampler {
        fn panel(&self) -> Panel {
            // The title's frames: the last second's rate, large, and its
            // frame time; after the rate, in brackets, what the swap chain
            // was given while frame generation runs.
            let each = crate::dlssfg::generated_each();
            let shown = match (self.presents.front(), self.presents.back()) {
                (Some(&(t0, c0)), Some(&(t1, c1))) if each > 0 && t1 > t0 => {
                    Some((c1 - c0) as f64 / t1.duration_since(t0).as_secs_f64())
                }
                _ => None,
            };
            let (mut n, mut sum) = (0u32, 0.0f32);
            for &ms in self.times.iter().rev() {
                if sum >= RATE_OVER_MS {
                    break;
                }
                (n, sum) = (n + 1, sum + ms);
            }
            let longest = self.times.iter().copied().fold(0.0f32, f32::max);
            let mut head = Vec::new();
            if n > 0 {
                let rate = format!("{:.0}", n as f32 * 1000.0 / sum);
=======
    /// The detailed panel; `times` the graph's frames.
    pub(super) fn detailed(f: &Figures, times: &VecDeque<f32>) -> Panel {
        let p = pacing(f);
        // The head: the title's rate, large, and after it, in brackets,
        // what the swap chain was given while frame generation runs; its
        // mean frame time at the right.
        let mut head = Vec::new();
        match f.rate {
            Some((fps, ms)) => {
                let rate = format!("{fps:.0}");
>>>>>>> origin/stage2-v20
                let mut after = rate.chars().count() as u16 * 2 + 1;
                head.push(span(0, rate, Tone::Heading));
                if let Generation::On(_, _, Some(shown)) = f.generated {
                    let shown = format!("({shown:.0})");
                    let width = shown.chars().count() as u16;
                    head.push(span(after, shown, Tone::Rgb(GENERATED)));
                    after += width + 1;
                }
                head.push(span(after, "fps", Tone::Dim));
                head.push(right_span(format!("{} ms", figures::ms(ms)), Tone::Value));
            }
            None => {
                head.push(span(0, "-", Tone::Dim));
                head.push(span(3, "fps", Tone::Dim));
            }
<<<<<<< HEAD
            let mut rows = vec![Row { band: Band::Head, spans: head }];
            // The frames' times, a bar each, the top of the graph the
            // longest (at least 33.3 ms, a frame at 30 fps); one more than
            // half again as long as the median is a hitch.
            let mut sorted: Vec<f32> = self.times.iter().copied().collect();
            sorted.sort_by(f32::total_cmp);
            let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
            let top = longest.max(1000.0 / 30.0);
            let bars = self
                .times
                .iter()
                .map(|&ms| {
                    let tone = if ms > 1.5 * median { Tone::Fixed } else { Tone::Value };
                    ((ms / top * 255.0).clamp(0.0, 255.0) as u8, tone)
                })
                .collect();
            rows.push(Row {
                band: Band::Bars(bars),
                spans: Vec::new(),
            });
            // The last minute's frames: the slowest hundredth and the
            // slowest thousandth of them, each as the mean of those
            // frames' times (at least one frame), and the longest.
            if let Some([one, tenth, longest]) = super::frame_lows(self.minute.iter().copied()) {
                rows.push(line(larp_core::i18n::text("perf.1pct_low"), rate_and_time(one), Tone::Value));
                rows.push(line(larp_core::i18n::text("perf.01pct_low"), rate_and_time(tenth), Tone::Value));
                rows.push(line(larp_core::i18n::text("perf.longest"), rate_and_time(longest), Tone::Dim));
            } else {
                for key in ["perf.1pct_low", "perf.01pct_low", "perf.longest"] {
                    rows.push(line(larp_core::i18n::text(key), "-", Tone::Dim));
                }
            }
            // The card's last second, from the frame line.
            let [busy, copied] =
                [&BUSY, &COPIED].map(|v| f32::from_bits(v.load(Ordering::Relaxed)));
            if !copied.is_nan() {
                let busy = if busy.is_nan() {
                    "-".to_owned()
||||||| eae4837
            let mut rows = vec![Row { band: Band::Head, spans: head }];
            // The frames' times, a bar each, the top of the graph the
            // longest (at least 33.3 ms, a frame at 30 fps); one more than
            // half again as long as the median is a hitch.
            let mut sorted: Vec<f32> = self.times.iter().copied().collect();
            sorted.sort_by(f32::total_cmp);
            let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
            let top = longest.max(1000.0 / 30.0);
            let bars = self
                .times
                .iter()
                .map(|&ms| {
                    let tone = if ms > 1.5 * median { Tone::Fixed } else { Tone::Value };
                    ((ms / top * 255.0).clamp(0.0, 255.0) as u8, tone)
                })
                .collect();
            rows.push(Row {
                band: Band::Bars(bars),
                spans: Vec::new(),
            });
            // The last minute's frames: the slowest hundredth and the
            // slowest thousandth of them, each as the mean of those
            // frames' times (at least one frame), and the longest.
            let mut slowest: Vec<f32> = self.minute.iter().copied().collect();
            slowest.sort_by(|a, b| b.total_cmp(a));
            let low = |share: f32| {
                let k = ((slowest.len() as f32 * share).ceil() as usize).max(1);
                slowest[..k].iter().sum::<f32>() / k as f32
            };
            if slowest.len() >= LOWS_LEAST {
                rows.push(line(larp_core::i18n::text("perf.1pct_low"), rate_and_time(low(0.01)), Tone::Value));
                rows.push(line(larp_core::i18n::text("perf.01pct_low"), rate_and_time(low(0.001)), Tone::Value));
                rows.push(line(larp_core::i18n::text("perf.longest"), rate_and_time(slowest[0]), Tone::Dim));
            } else {
                for key in ["perf.1pct_low", "perf.01pct_low", "perf.longest"] {
                    rows.push(line(larp_core::i18n::text(key), "-", Tone::Dim));
                }
            }
            // The card's last second, from the frame line.
            let [busy, copied] =
                [&BUSY, &COPIED].map(|v| f32::from_bits(v.load(Ordering::Relaxed)));
            if !copied.is_nan() {
                let busy = if busy.is_nan() {
                    "-".to_owned()
=======
        }
        let mut rows = vec![Row { band: Band::Head, spans: head }];
        // The frames' times, a bar each, the top of the graph the longest
        // (at least 33.3 ms, a frame at 30 fps); one more than half again
        // as long as the median is a hitch, more than twice and a half a
        // bad one.
        let mut sorted: Vec<f32> = times.iter().copied().collect();
        let median = if sorted.is_empty() {
            0.0
        } else {
            let mid = sorted.len() / 2;
            *sorted.select_nth_unstable_by(mid, f32::total_cmp).1
        };
        let top = times.iter().copied().fold(1000.0f32 / 30.0, f32::max);
        let bars = times
            .iter()
            .map(|&ms| {
                let tone = if ms > 2.5 * median {
                    Tone::Rgb(BAD)
                } else if ms > 1.5 * median {
                    Tone::Rgb(WARN)
>>>>>>> origin/stage2-v20
                } else {
                    Tone::Value
                };
                ((ms / top * 255.0).clamp(0.0, 255.0) as u8, tone)
            })
            .collect();
        rows.push(Row { band: Band::Bars(bars), spans: Vec::new() });
        // The last minute's frames.
        match f.stats {
            Some(s) => {
                rows.push(line("p95 / p99", format!("{} / {} ms", figures::ms(s.p95), figures::ms(s.p99)), p));
                rows.push(line(
                    "1% / 0.1% low",
                    format!("{:.0} / {:.0} fps", 1000.0 / s.low1.max(0.001), 1000.0 / s.low01.max(0.001)),
                    Tone::Value,
                ));
            }
            None => {
                rows.push(line("p95 / p99", "-", Tone::Dim));
                rows.push(line("1% / 0.1% low", "-", Tone::Dim));
            }
        }
        rows.push(match f.generated {
            Generation::On(name, times, shown) => line(
                "frame gen",
                format!("{name} {times}x {}", shown.map_or("-".to_owned(), |r| format!("{r:.0} fps"))),
                Tone::Rgb(GENERATED),
            ),
            Generation::Paused => line("frame gen", "paused", Tone::Rgb(WARN)),
            Generation::Off => line("frame gen", "off", Tone::Dim),
        });
        // The card.
        rows.push(rule());
        rows.push(match gpu(f.second) {
            Some((busy, ms)) => section("GPU", format!("{busy:.0}%  {} ms", figures::ms(ms)), health(figures::gpu_busy(busy))),
            None => section("GPU", "-", Tone::Dim),
        });
        match &f.upscaler {
            Some((name, size)) => {
                rows.push(line("upscaler", name.clone(), Tone::Value));
                if let Some(size) = size {
                    rows.push(line("render", size.clone(), Tone::Value));
                }
            }
            None => rows.push(line("upscaler", "title's own", Tone::Dim)),
        }
        if let Some(g) = f.memory {
            let [budget, used, ..] = g[0];
            rows.push(line("VRAM", format!("{:.1} / {:.1} GB", gb(used), gb(budget)), health(figures::vram(used, budget))));
            rows.push(memory_bar(budget, used));
            if g[1][1] >= 1 << 29 {
                rows.push(line(larp_core::i18n::text("perf.shared"), format!("{:.1} GB", gb(g[1][1])), Tone::Value));
            }
        }
        if let Some(ms) = f.reflex_ms {
            rows.push(line("reflex sleep", format!("{} ms", figures::ms(ms)), Tone::Value));
        }
        // The CPU.
        rows.push(rule());
        let (working, commit) = f.process;
        let cpu = f.cpu_percent.map_or("-".to_owned(), |c| format!("{c:.0}%"));
        rows.push(section("CPU", format!("{cpu}  RAM {:.1} GB", gb(working)), Tone::Value));
        match f.second {
            Some(s) => {
                rows.push(line("prep (rec+submit)", format!("{} ms", figures::ms(s.prep_ms as f32)), Tone::Value));
                rows.push(line("copies", format!("{} ms {:>4.0} MB", figures::ms(s.copy_ms as f32), s.copy_mb), Tone::Value));
                rows.push(line("readbacks", format!("{} ms {:>4.0} MB", figures::ms(s.back_ms as f32), s.back_mb), Tone::Value));
                rows.push(line("GPU wait", format!("{} ms", figures::ms(s.wait_ms as f32)), Tone::Value));
                let dropped = if s.dropped >= 0.5 { Tone::Rgb(WARN) } else { Tone::Value };
                rows.push(line("draws / dropped", format!("{} / {}", figures::count(s.draws), figures::count(s.dropped)), dropped));
            }
            None => rows.push(line("prep (rec+submit)", "-", Tone::Dim)),
        }
        rows.push(line("commit", format!("{:.1} GB", gb(commit)), Tone::Value));
        let [made, loaded, making, waiting] = f.pipelines;
        if waiting > 0 {
            let queued = waiting.saturating_sub(making);
            rows.push(line(
                larp_core::i18n::text("perf.compiling"),
                larp_core::i18n::format("perf.compiling_detail", &[&making, &queued]),
                Tone::Rgb(WARN),
            ));
        } else {
            rows.push(line(larp_core::i18n::text("perf.pipelines"), format!("{}", made + loaded), Tone::Value));
        }
        if let Some([upgraded, drawn]) = f.rolling {
            let tone = if upgraded >= drawn { Tone::Rgb(GOOD) } else { Tone::Value };
            rows.push(line("rolling upgrade", format!("{upgraded} / {drawn}"), tone));
        }
        Panel { columns: COLUMNS, rows }
    }

    #[cfg(test)]
    pub(super) mod testing {
        use super::*;

        /// Figures as a refresh in game might read them.
        pub(in super::super) fn figures(stats: bool) -> Figures {
            let mut minute: Vec<f32> = (0..600).map(|i| if i % 100 == 0 { 40.0 } else { 14.0 }).collect();
            Figures {
                rate: Some((71.4, 14.0)),
                generated: Generation::On("DLSS", 2, Some(142.6)),
                stats: if stats { figures::frame_stats(&mut minute) } else { None },
                second: Some(Second {
                    busy_percent: Some(96.0),
                    frame_ms: 14.0,
                    prep_ms: 6.2,
                    wait_ms: 2.0,
                    copy_ms: 1.1,
                    copy_mb: 42.0,
                    back_ms: 0.3,
                    back_mb: 3.0,
                    draws: 8_123.0,
                    dropped: 0.0,
                }),
                cpu_percent: Some(23.0),
                memory: Some([[12 << 30, 10 << 30, 0, 0], [16 << 30, 1 << 30, 0, 0]]),
                process: (7 << 30, 9 << 30),
                upscaler: Some(figures::upscaler("DLSS", Some(true), "D", [1704, 960, 2560, 1440])),
                reflex_ms: Some(1.3),
                pipelines: [1200, 30, 2, 5],
                rolling: Some([812, 1034]),
            }
        }

        /// The same figures with frame generation `generated`.
        pub(in super::super) fn generating(generated: Generation) -> Figures {
            Figures { generated, ..figures(true) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::figures::{self, Health};
    use super::sampler::{Generation, compact, testing};
    use super::{Mode, cycled};
    use crate::overlay::{Band, Row};

    fn text(row: &Row) -> String {
        let mut line = String::new();
        for s in &row.spans {
            while line.len() < usize::from(s.column) {
                line.push(' ');
            }
            line.push_str(&s.text);
        }
        line
    }

    #[test]
    fn the_environment_picks_the_mode_and_defaults_to_off() {
        assert_eq!(Mode::parse(None), Mode::Off);
        for off in ["", " ", "0", "off", "OFF", "false", "no"] {
            assert_eq!(Mode::parse(Some(off)), Mode::Off, "{off:?}");
        }
        for compact in ["1", "on", "compact", "Compact ", "yes"] {
            assert_eq!(Mode::parse(Some(compact)), Mode::Compact, "{compact:?}");
        }
        for detailed in ["2", "detailed", "DETAILED", "full"] {
            assert_eq!(Mode::parse(Some(detailed)), Mode::Detailed, "{detailed:?}");
        }
    }

    #[test]
    fn the_key_cycles_off_compact_detailed_and_counts_each_showing() {
        assert_eq!(Mode::Off.next(), Mode::Compact);
        assert_eq!(Mode::Compact.next(), Mode::Detailed);
        assert_eq!(Mode::Detailed.next(), Mode::Off);
        let mut s = Mode::Off as u32;
        let mut seen = Vec::new();
        for _ in 0..6 {
            s = cycled(s);
            seen.push((Mode::of(s), s >> 2));
        }
        assert_eq!(
            seen,
            [
                (Mode::Compact, 1),
                (Mode::Detailed, 1),
                (Mode::Off, 1),
                (Mode::Compact, 2),
                (Mode::Detailed, 2),
                (Mode::Off, 2)
            ]
        );
        // Started on from the environment: the first press goes on to detailed in the same showing.
        assert_eq!(cycled(Mode::Compact as u32), Mode::Detailed as u32);
    }

    #[test]
    fn frame_stats_give_percentiles_and_lows_of_the_window() {
        // 1000 frames: 980 of 10 ms, 15 of 20 ms, 4 of 30 ms, one of 100 ms.
        let mut times: Vec<f32> = std::iter::repeat_n(10.0, 980)
            .chain(std::iter::repeat_n(20.0, 15))
            .chain(std::iter::repeat_n(30.0, 4))
            .chain([100.0])
            .collect();
        times.reverse();
        let s = figures::frame_stats(&mut times).expect("enough frames");
        assert!((s.mean - 10.32).abs() < 1e-3, "{}", s.mean);
        assert_eq!(s.p95, 10.0);
        assert_eq!(s.p99, 20.0);
        assert_eq!(s.longest, 100.0);
        // The slowest ten: 100, four of 30, five of 20.
        assert!((s.low1 - 32.0).abs() < 1e-4, "{}", s.low1);
        assert_eq!(s.low01, 100.0);
        assert!(figures::frame_stats(&mut [16.0; 99]).is_none());
    }

    #[test]
    fn the_rate_is_of_the_newest_second() {
        let times = [50.0f32, 50.0, 10.0, 10.0, 10.0];
        let (fps, ms) = figures::recent_rate(times.iter().copied(), 25.0).expect("frames");
        assert_eq!((fps, ms), (100.0, 10.0));
        let (fps, ms) = figures::recent_rate(times.iter().copied(), 1000.0).expect("frames");
        assert!((fps - 1000.0 * 5.0 / 130.0).abs() < 1e-3 && (ms - 26.0).abs() < 1e-4, "{fps} {ms}");
        assert!(figures::recent_rate(std::iter::empty(), 1000.0).is_none());
    }

    #[test]
    fn cpu_share_is_of_the_whole_machine() {
        // 0.5 s of wall time, 16 processors, 2 s of CPU time between them: a quarter.
        assert_eq!(figures::cpu_percent(20_000_000, 0.5, 16), Some(25.0));
        assert_eq!(figures::cpu_percent(1, 0.0, 16), None);
        assert_eq!(figures::cpu_percent(u64::MAX / 2, 0.5, 1), Some(100.0));
    }

    #[test]
    fn health_thresholds() {
        assert_eq!(figures::pacing(20.0, 14.0), Health::Good);
        assert_eq!(figures::pacing(30.0, 14.0), Health::Warn);
        assert_eq!(figures::pacing(40.0, 14.0), Health::Bad);
        assert_eq!(figures::gpu_busy(97.0), Health::Good);
        assert_eq!(figures::gpu_busy(70.0), Health::Warn);
        assert_eq!(figures::gpu_busy(40.0), Health::Bad);
        assert_eq!(figures::vram(8 << 30, 12 << 30), Health::Good);
        assert_eq!(figures::vram(11 << 30, 12 << 30), Health::Warn);
        assert_eq!(figures::vram(12 << 30, 12 << 30), Health::Bad);
        assert_eq!(figures::vram(1, 0), Health::Good);
    }

    #[test]
    fn upscaler_names_and_sizes() {
        let size = [1704, 960, 2560, 1440];
        assert_eq!(
            figures::upscaler("DLSS", Some(true), "D", size),
            ("DLSS RR  preset D".to_owned(), Some("1704x960 -> 2560x1440".to_owned()))
        );
        assert_eq!(figures::upscaler("DLSS", Some(true), "default", size).0, "DLSS RR");
        assert_eq!(figures::upscaler("DLSS", Some(false), "D", size).0, "DLSS SR");
        assert_eq!(figures::upscaler("DLSS", None, "D", [0; 4]), ("DLSS SR".to_owned(), None));
        assert_eq!(figures::upscaler("FSR", None, "D", size).0, "FSR");
    }

    #[test]
    fn counts_and_times_are_short() {
        assert_eq!(figures::count(850.2), "850");
        assert_eq!(figures::count(8_123.0), "8.1k");
        assert_eq!(figures::count(12_400.0), "12k");
        assert_eq!(figures::ms(13.94), "13.9");
        assert_eq!(figures::ms(123.4), "123");
    }

    #[test]
    fn the_compact_strip_is_two_aligned_ascii_lines() {
        let panel = compact(&testing::figures(true));
        assert_eq!(panel.rows.len(), 2);
        let lines: Vec<String> = panel.rows.iter().map(text).collect();
        assert_eq!(lines[0], " 71 fps  14.0 ms  p99  40.0  FG 2x 143");
        assert_eq!(lines[1], "GPU  96% 13.4ms  VRAM 10.0/12.0G  CPU  23%  6.2ms");
        assert!(lines.iter().all(|l| l.is_ascii()));
        assert_eq!(usize::from(panel.columns), lines.iter().map(String::len).max().unwrap());
        // Before a minute's frames, the percentile is a dash, the line as wide.
        let early = compact(&testing::figures(false));
        assert_eq!(text(&early.rows[0]).len(), lines[0].len());
    }

    #[test]
    fn the_compact_strip_says_whether_frame_generation_is_on_paused_or_off() {
        let first = |g| text(&compact(&testing::generating(g)).rows[0]);
        assert!(first(Generation::On("DLSS", 3, Some(240.4))).ends_with("FG 3x 240"));
        assert!(first(Generation::On("DLSS", 2, None)).ends_with("FG 2x   -"));
        assert!(first(Generation::Paused).ends_with("FG paused"));
        assert!(first(Generation::Off).ends_with("FG off"));
    }

    #[test]
    fn streamline_frame_generation_is_read_from_what_dlss_g_showed() {
        // A second of 70 title presents, DLSS-G showing two frames for each.
        assert_eq!(figures::streamline_rate(70, 140, 1.0, 2), (2, Some(140.0)));
        // Dynamic: 3x for most frames, 4x for some.
        assert_eq!(figures::streamline_rate(50, 160, 1.0, 4), (3, Some(160.0)));
        // No title present in the window: the count DLSS-G said last.
        assert_eq!(figures::streamline_rate(0, 0, 0.0, 2), (2, None));
    }

    #[test]
    fn the_detailed_panel_has_every_section_and_fits_its_width() {
        let times = std::collections::VecDeque::from(vec![14.0f32; 50]);
        let panel = super::sampler::detailed(&testing::figures(true), &times);
        let lines: Vec<String> = panel.rows.iter().map(text).collect();
        let has = |s: &str| lines.iter().any(|l| l.contains(s));
        for want in [
            "p95 / p99",
            "1% / 0.1% low",
            "DLSS 2x 143 fps",
            "96%  13.4 ms",
            "DLSS RR  preset D",
            "1704x960 -> 2560x1440",
            "10.0 / 12.0 GB",
            "reflex sleep",
            "23%  RAM 7.0 GB",
            "1.1 ms   42 MB",
            "8.1k / 0",
            "812 / 1034",
        ] {
            assert!(has(want), "{want:?} in {lines:#?}");
        }
        assert!(panel.rows.iter().any(|r| matches!(r.band, Band::Bars(_))));
        assert!(panel.rows.iter().any(|r| matches!(r.band, Band::Meter { .. })));
        let fitted = panel.clone().fit(0);
        assert_eq!(fitted.columns, panel.columns, "English labels fit the panel's width");
    }
}
