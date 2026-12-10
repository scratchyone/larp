//! The measures auto quality runs on (`larp_game::autoq`,
//! `larp_hle::autoq`): for each of the title's presents, the time since the
//! one before and the card's busy time in it, by the card's clock of every
//! run (`host` [`CARD_CLOCK_US`](crate::host)): the time with something of
//! ours queued on either host queue. That counts what the card runs for the
//! frame, ours included (DLSS, frame generation on the graphics queue), and
//! nothing of the wait at the frame-rate cap.
//!
//! An idle stretch is counted when it ends, at the next send, so a frame's
//! figure can carry a little of the one before: the controller smooths.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Microseconds the card had nothing of ours queued, since the start
/// (never reset, unlike the frame line's sums).
static IDLE_US: AtomicU64 = AtomicU64::new(0);

/// Upscaler evaluations since the start: a present with none since the one
/// before showed no world (a loading screen, a menu).
static UPSCALED: AtomicU64 = AtomicU64::new(0);

/// A present's measures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    /// From the present before to this one, ms.
    pub interval_ms: f64,
    /// The card's time with something of ours queued in that interval, ms.
    pub busy_ms: f64,
    /// The world was upscaled in the interval (it was drawn).
    pub world: bool,
    /// Pipelines were queued and not made at the present (the frame line's
    /// "being made"): the frame may
    /// have waited for one or dropped draws, so it says little of the
    /// scene's card cost (SCR-1707's in-play compiles).
    pub pipelines: bool,
}

struct Last {
    at: Instant,
    idle_us: u64,
    upscaled: u64,
}

static LAST: Mutex<Option<Last>> = Mutex::new(None);
static SAMPLES: Mutex<VecDeque<Sample>> = Mutex::new(VecDeque::new());
/// Samples kept for the controller at most (it takes them every frame).
const KEEP: usize = 32;

/// The card's clock counted `us` with nothing of ours queued.
pub(crate) fn idle(us: u64) {
    IDLE_US.fetch_add(us, Relaxed);
}

/// The card's idle microseconds and the upscaler's evaluations since the
/// start (`crate::drsdiag`'s per-side card time).
pub(crate) fn totals() -> (u64, u64) {
    (IDLE_US.load(Relaxed), UPSCALED.load(Relaxed))
}

/// The upscaler evaluated a frame.
pub(crate) fn upscaled() {
    UPSCALED.fetch_add(1, Relaxed);
}

/// The title presented: its frame's measures are kept for the controller.
/// Nothing while the card's clock does not watch both queues (its idle
/// time is then 0, which is no busy card).
pub(crate) fn presented() {
    if !crate::host::card_clock_watched() {
        return;
    }
    let now = Instant::now();
    let idle_us = IDLE_US.load(Relaxed);
    let upscaled = UPSCALED.load(Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(l) = last.as_ref() {
        let interval_us = now.duration_since(l.at).as_micros() as u64;
        let idle = idle_us.saturating_sub(l.idle_us).min(interval_us);
        let sample = Sample {
            interval_ms: interval_us as f64 / 1000.0,
            busy_ms: (interval_us - idle) as f64 / 1000.0,
            world: upscaled != l.upscaled,
            pipelines: crate::pipeline::making() > 0,
        };
        let mut samples = SAMPLES.lock().unwrap_or_else(|e| e.into_inner());
        if samples.len() == KEEP {
            samples.pop_front();
        }
        samples.push_back(sample);
    }
    *last = Some(Last {
        at: now,
        idle_us,
        upscaled,
    });
}

/// The samples since the last take, oldest first.
pub fn take() -> Vec<Sample> {
    SAMPLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .drain(..)
        .collect()
}

/// The frame rate the title is paced to now (its cap's).
pub fn paced_fps() -> f64 {
    f64::from(crate::frame::target_fps())
}
