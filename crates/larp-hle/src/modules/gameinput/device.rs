//! Which device the prompts show (`LARP_PROMPTS=auto`), with hysteresis.
//!
//! A pad takes the prompts back at once: any button, or a stick or trigger
//! off its rest. The keyboard and mouse take them only from a pad player who
//! keeps using them: activity with no gap longer than [`GAP_US`] that has
//! lasted [`SUSTAIN_US`], or [`PRESSES`] key or button presses inside one
//! such run. A nudged mouse, one key tap or a click while the pad is in hand
//! leaves the pad's prompts on screen. With no pad connected the keyboard
//! and mouse take the prompts at once.
//!
//! Only the prompts follow this. The camera takes the mouse and the right
//! stick together whatever the prompts show.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use super::LastInput;

/// The longest pause inside one run of keyboard and mouse use.
const GAP_US: u64 = 300_000;
/// How long a run must last before the keyboard and mouse take the prompts
/// from a pad.
const SUSTAIN_US: u64 = 500_000;
/// Presses inside one run that take the prompts from a pad.
const PRESSES: u32 = 3;
/// The fewest presses that count as deliberate at all: more than one, so a
/// single tap or click never switches while a pad is connected.
const _: () = assert!(PRESSES >= 2);

/// What the keyboard or mouse just did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kbm {
    /// A key or mouse button went down, or the wheel turned.
    Press,
    /// A key or button is held, or the mouse moved deliberately.
    Activity,
}

#[derive(Debug)]
pub(crate) struct Arbiter {
    shown: Option<LastInput>,
    /// The run of keyboard and mouse use under way: its start, its latest
    /// sample and its presses.
    run: Option<(u64, u64, u32)>,
}

impl Arbiter {
    pub(crate) const fn new() -> Self {
        Self { shown: None, run: None }
    }

    pub(crate) fn shown(&self) -> Option<LastInput> {
        self.shown
    }

    /// A pad was used: it takes the prompts now, and ends any keyboard run.
    pub(crate) fn pad(&mut self, kind: LastInput) {
        debug_assert!(kind != LastInput::KeyboardMouse);
        self.shown = Some(kind);
        self.run = None;
    }

    /// The keyboard or mouse did `what` at `now` (µs); `pad_present`: a
    /// pad is connected. Returns whether the prompts switched.
    pub(crate) fn kbm(&mut self, what: Kbm, now: u64, pad_present: bool) -> bool {
        let pressed = u32::from(what == Kbm::Press);
        let (start, presses) = match self.run {
            Some((start, last, presses)) if now.saturating_sub(last) <= GAP_US => (start, presses + pressed),
            _ => (now, pressed),
        };
        self.run = Some((start, now, presses));
        if self.shown == Some(LastInput::KeyboardMouse) {
            return false;
        }
        let take = self.shown.is_none()
            || !pad_present
            || now.saturating_sub(start) >= SUSTAIN_US
            || presses >= PRESSES;
        if take {
            self.shown = Some(LastInput::KeyboardMouse);
        }
        take
    }
}

static ARBITER: Mutex<Arbiter> = Mutex::new(Arbiter::new());
static PAD_PRESENT: AtomicBool = AtomicBool::new(false);
/// A cheap copy of whether the keyboard and mouse have the prompts, so the
/// mouse's packets do not take the lock while they already do.
static KBM_SHOWN: AtomicBool = AtomicBool::new(false);

fn arbiter() -> std::sync::MutexGuard<'static, Arbiter> {
    ARBITER.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(crate) fn set_pad_present(present: bool) {
    PAD_PRESENT.store(present, Ordering::Relaxed);
}

pub(crate) fn note_pad(kind: LastInput) {
    let mut arbiter = arbiter();
    if arbiter.shown() != Some(kind) {
        tracing::debug!(?kind, "prompts: a pad was used, its prompts show");
    }
    arbiter.pad(kind);
    KBM_SHOWN.store(false, Ordering::Relaxed);
}

pub(crate) fn note_kbm(what: Kbm, now: u64) {
    if KBM_SHOWN.load(Ordering::Relaxed) && what == Kbm::Activity {
        return;
    }
    let mut arbiter = arbiter();
    if arbiter.kbm(what, now, PAD_PRESENT.load(Ordering::Relaxed)) {
        tracing::debug!("prompts: keyboard and mouse in use, key caps show");
    }
    KBM_SHOWN.store(arbiter.shown() == Some(LastInput::KeyboardMouse), Ordering::Relaxed);
}

pub(crate) fn shown() -> Option<LastInput> {
    arbiter().shown()
}

#[cfg(test)]
mod tests {
    use super::{Arbiter, Kbm, LastInput, GAP_US, SUSTAIN_US};

    const MS: u64 = 1_000;

    fn pad_player() -> Arbiter {
        let mut a = Arbiter::new();
        a.pad(LastInput::Pad);
        a
    }

    #[test]
    fn with_no_pad_the_keyboard_takes_the_prompts_at_once() {
        let mut a = Arbiter::new();
        assert!(a.kbm(Kbm::Activity, 10 * MS, false));
        assert_eq!(a.shown(), Some(LastInput::KeyboardMouse));
        let mut a = pad_player();
        assert!(a.kbm(Kbm::Press, 10 * MS, false), "the pad was unplugged");
    }

    #[test]
    fn nothing_used_yet_takes_the_first_device() {
        let mut a = Arbiter::new();
        assert!(a.kbm(Kbm::Press, 10 * MS, true));
    }

    #[test]
    fn a_mouse_nudge_a_tap_or_a_click_leave_the_pad_prompts() {
        let mut a = pad_player();
        // A nudge: 120 ms of packets.
        for t in (0..=120).step_by(4) {
            assert!(!a.kbm(Kbm::Activity, 1_000 * MS + t * MS, true));
        }
        // A key tap, held 150 ms, a second later.
        assert!(!a.kbm(Kbm::Press, 2_500 * MS, true));
        for t in (8..=150).step_by(8) {
            assert!(!a.kbm(Kbm::Activity, 2_500 * MS + t * MS, true));
        }
        // A click, much later.
        assert!(!a.kbm(Kbm::Press, 9_000 * MS, true));
        assert_eq!(a.shown(), Some(LastInput::Pad));
    }

    #[test]
    fn sustained_use_takes_the_prompts() {
        let mut a = pad_player();
        let t0 = 5_000 * MS;
        let mut switched_at = None;
        for t in (0..=800).step_by(4) {
            if a.kbm(Kbm::Activity, t0 + t * MS, true) {
                switched_at = Some(t * MS);
                break;
            }
        }
        assert_eq!(switched_at, Some(SUSTAIN_US));
        assert_eq!(a.shown(), Some(LastInput::KeyboardMouse));
    }

    #[test]
    fn a_pause_longer_than_the_gap_starts_the_run_again() {
        let mut a = pad_player();
        let t0 = 5_000 * MS;
        assert!(!a.kbm(Kbm::Activity, t0, true));
        assert!(!a.kbm(Kbm::Activity, t0 + 400 * MS, true));
        assert!(!a.kbm(Kbm::Activity, t0 + 400 * MS + GAP_US + 1, true));
        assert!(!a.kbm(Kbm::Activity, t0 + 900 * MS + GAP_US, true));
    }

    #[test]
    fn three_quick_presses_take_the_prompts() {
        let mut a = pad_player();
        assert!(!a.kbm(Kbm::Press, 0, true));
        assert!(!a.kbm(Kbm::Press, 200 * MS, true));
        assert!(a.kbm(Kbm::Press, 400 * MS, true));
    }

    #[test]
    fn the_pad_takes_them_back_at_once_and_ends_the_run() {
        let mut a = pad_player();
        assert!(!a.kbm(Kbm::Press, 0, true));
        assert!(!a.kbm(Kbm::Press, 100 * MS, true));
        a.pad(LastInput::Pad);
        assert!(!a.kbm(Kbm::Press, 200 * MS, true), "the run restarted at the pad");
        let t1 = 1_000 * MS;
        for t in (0..SUSTAIN_US).step_by(4_000) {
            assert!(!a.kbm(Kbm::Activity, t1 + t, true));
        }
        assert!(a.kbm(Kbm::Activity, t1 + SUSTAIN_US, true));
        a.pad(LastInput::PlayStationPad);
        assert_eq!(a.shown(), Some(LastInput::PlayStationPad));
    }
}
