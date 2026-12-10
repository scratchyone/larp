//! The submit path's zones in the profiler (builds that are its client,
//! `larp_tracy::ON`; nothing otherwise): the title's queue calls and
//! present, the frame event wait, the layer's places around a submission
//! ([`enter`]), the stages of a submission one after another inside it
//! ([`submission`], [`to`]), and the waits and host calls inside those
//! ([`within`], [`host`]).
//!
//! A place entered is a zone until its guard goes; a stage is a zone from
//! its [`to`] until the next one or the end of the place it is in. A place
//! entered inside a stage is a zone inside the stage's, its own stages end
//! with it, and the stage goes on after it: zones end in the order they
//! began.
//! A reader of the trace finds the frames by "the title's present".
//!
//! In every build, the stages of `Host::submit` are also timed on the CPU
//! ([`stages_line`]): one clock read at each stage change, summed per stage,
//! so the frame line says where the layer's preparing goes (the card's idle
//! time "waiting on the layer" is that preparing while the queue is drained).

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use larp_tracy::Zone;

/// A place or stage that has a zone.
#[derive(Clone, Copy)]
pub(crate) enum Place {
    // `Host::submit`, stage by stage.
    /// Waiting for the submission lock.
    Lock,
    /// `plan_card_order`.
    Plan,
    /// `late_blocked` and the settle or wait it asks for.
    Blocked,
    /// The sweep, with the settle made for it.
    Sweep,
    /// `make_waiting`, `shadow::preparing`.
    Begin,
    /// The one write-watch asking, its rechecks and the settles they ask for.
    AskOnce,
    /// `run_deferred` of each list (with its planned fills' wait).
    Steps,
    /// `prelude` of each list.
    Preludes,
    /// `Batch::flush`.
    Flush,
    /// `ask_once_end`, `take_snapshots`, the settle for card results.
    Snapshots,
    PiecesSend,
    TextureSend,
    SmallSend,
    CardBefore,
    /// The host's `ExecuteCommandLists` of the lists, its `Signal`, the
    /// card clock's signal.
    Execute,
    /// After the send: the ranges the flight declares, until the return.
    After,
    /// A submission that is waited for: from its execute to the return.
    Sync,
    // Outside `Host::submit`.
    /// The title's `ExecuteCommandLists`, outside what is below.
    Queue,
    /// `execute_late` around its submission: joining the line of flights.
    Join,
    /// `execute_late` after the join: the settle or wait it asks for
    /// (fewer than 256 lists in the air; bottom-of-pipe writes).
    Most,
    /// `land`: landed flights' lists reset and kept.
    Land,
    /// `queue::release_held`, outside the submissions it makes.
    Release,
    /// The title's present, outside the above.
    Present,
    /// The title's queue `Signal`.
    Signal,
    /// The title's queue `Wait`.
    Wait,
    /// The frame event wait (`frame::wait`, sleeping to the tick).
    FrameWait,
}

/// A wait or host call inside a place ([`within`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Waiting for flights to land, or for the card.
    Landings,
    /// Waiting for the submission lock outside a submission.
    Lock,
    /// A host call of the layer's own: list resets and closes,
    /// `ExecuteCommandLists`, `UpdateTileMappings`, signals.
    Host,
}

/// The stages of `Host::submit` that [`stages_line`] times, in its order.
const STAGES: [(Place, &str); 17] = [
    (Place::Sweep, "sweep"),
    (Place::Lock, "lock"),
    (Place::Plan, "plan"),
    (Place::Blocked, "blocked"),
    (Place::Begin, "begin"),
    (Place::AskOnce, "write-watch asking"),
    (Place::Steps, "steps"),
    (Place::Preludes, "preludes"),
    (Place::Flush, "flush"),
    (Place::Snapshots, "snapshots"),
    (Place::PiecesSend, "pieces send"),
    (Place::TextureSend, "texture send"),
    (Place::SmallSend, "small send"),
    (Place::CardBefore, "card before"),
    (Place::Execute, "execute"),
    (Place::After, "after"),
    (Place::Sync, "sync"),
];

impl Place {
    /// Its index in [`STAGES`]; None for a place outside `Host::submit`.
    fn stage(self) -> Option<usize> {
        Some(match self {
            Place::Sweep => 0,
            Place::Lock => 1,
            Place::Plan => 2,
            Place::Blocked => 3,
            Place::Begin => 4,
            Place::AskOnce => 5,
            Place::Steps => 6,
            Place::Preludes => 7,
            Place::Flush => 8,
            Place::Snapshots => 9,
            Place::PiecesSend => 10,
            Place::TextureSend => 11,
            Place::SmallSend => 12,
            Place::CardBefore => 13,
            Place::Execute => 14,
            Place::After => 15,
            Place::Sync => 16,
            _ => return None,
        })
    }
}

/// Microseconds spent in each of [`STAGES`] since the last [`stages_line`].
static STAGE_US: [AtomicU64; STAGES.len()] = [const { AtomicU64::new(0) }; STAGES.len()];

/// Adds the time since `since` to stage `stage` ([`STAGE_US`]).
fn charge(stage: usize, since: Instant, now: Instant) {
    STAGE_US[stage].fetch_add(now.saturating_duration_since(since).as_micros() as u64, Ordering::Relaxed);
}

thread_local! {
    /// The timed stage this thread is in and since when ([`STAGE_US`]).
    static TIMED: Cell<Option<(usize, Instant)>> = const { Cell::new(None) };
}

/// The frame line's continuation on the layer's preparing: each stage of a
/// submission ([`STAGES`]) in ms a frame over `frames` frames, the largest
/// first, those under 0.05 ms left out. Takes the sums. None with nothing
/// timed.
pub(crate) fn stages_line(frames: f64) -> Option<String> {
    let us = STAGE_US.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    stages_text(us, frames)
}

/// [`stages_line`]'s words for the sums `us`.
fn stages_text(us: [u64; STAGES.len()], frames: f64) -> Option<String> {
    let frames = frames.max(1.0);
    let total: u64 = us.iter().sum();
    if total == 0 {
        return None;
    }
    let mut order: Vec<usize> = (0..STAGES.len()).collect();
    order.sort_by(|&a, &b| us[b].cmp(&us[a]).then(a.cmp(&b)));
    let parts: Vec<String> = order
        .into_iter()
        .map(|i| (STAGES[i].1, us[i] as f64 / 1000.0 / frames))
        .filter(|&(_, ms)| ms >= 0.05)
        .map(|(name, ms)| format!("{name} {ms:.2}"))
        .collect();
    Some(format!(
        "  the layer's submissions on the CPU, {:.2} ms a frame, by stage: {}",
        total as f64 / 1000.0 / frames,
        if parts.is_empty() { "each under 0.05".to_owned() } else { parts.join(", ") }
    ))
}

/// Parts inside the sends of a submission ([`part`]), timed in every
/// build so the frame line says where "small send" and "texture send" go.
#[derive(Clone, Copy)]
pub(crate) enum Part {
    PiecesTake,
    OwnedTake,
    HeapTake,
    TilesAhead,
    CopyRuns,
    CopyList,
    CopyRecord,
    CopyExecute,
    Retire,
    Readback,
    SignalCopies,
    Tiles,
    Mips,
    TexUploads,
    TexMirrors,
    TexLinger,
    Objects,
    AsyncPush,
    AsyncDrain,
    Sender,
    ExecBehind,
    ExecSend,
    CardSent,
    Prelude,
    ListBookkeeping,
}

const PARTS: [&str; 25] = [
    "pieces take",
    "owned take",
    "heap take",
    "tiles ahead",
    "copy runs",
    "copy list",
    "copy record",
    "copy close+execute",
    "retire",
    "readback list",
    "signal copies",
    "tiles",
    "mips",
    "texture uploads",
    "texture mirrors",
    "texture linger",
    "objects",
    "copy sender push",
    "wait for the copy sender",
    "copy sender (its thread)",
    "execute: behind copies",
    "execute: ExecuteCommandLists+signals",
    "execute: card clock",
    "prelude lists",
    "list bookkeeping",
];

/// Microseconds and entries of each of [`PARTS`] since the last [`parts_line`].
static PART_US: [AtomicU64; PARTS.len()] = [const { AtomicU64::new(0) }; PARTS.len()];
static PART_N: [AtomicU64; PARTS.len()] = [const { AtomicU64::new(0) }; PARTS.len()];

/// Counts beside the parts.
#[derive(Clone, Copy)]
pub(crate) enum Count {
    Copies,
    CopyBytes,
    CopyLists,
    Sends,
    /// The first of four classes' (copies, KB) pairs ([`count_class`]).
    HeapCopies,
}
const COUNTS: [&str; 12] = [
    "copies",
    "copy KB",
    "copy lists",
    "owned sends",
    "fed heap copies",
    "fed heap KB",
    "object copies",
    "object KB",
    "taken copies",
    "taken KB",
    "pieces copies",
    "pieces KB",
];

/// [`count_class`] for each (class, bytes).
pub(crate) fn count_classes(copies: impl Iterator<Item = (usize, u64)>) {
    if !parts_on() {
        return;
    }
    for (class, len) in copies {
        count_class(class, len);
    }
}

/// [`Count`]'s copies and KB of a copy class (`crate::host::CopyClass` order).
pub(crate) fn count_class(class: usize, len: u64) {
    if !parts_on() {
        return;
    }
    let i = Count::HeapCopies as usize + 2 * class.min(3);
    COUNT_N[i].fetch_add(1, Ordering::Relaxed);
    COUNT_N[i + 1].fetch_add(len, Ordering::Relaxed);
}
static COUNT_N: [AtomicU64; COUNTS.len()] = [const { AtomicU64::new(0) }; COUNTS.len()];

/// [`count`] of `n()`, worked out only with the parts on.
pub(crate) fn count_with(c: Count, n: impl FnOnce() -> u64) {
    if parts_on() {
        count(c, n());
    }
}

pub(crate) fn count(c: Count, n: u64) {
    if !parts_on() {
        return;
    }
    COUNT_N[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// Whether the sends' parts are timed and said (`LARP_SUBMIT_PARTS` an on
/// word; off by default).
fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parts_said(larp_core::switch::var_os("LARP_SUBMIT_PARTS").as_deref()))
}

/// `LARP_SUBMIT_PARTS`'s value read with the shared switch words
/// (`larp_core::switch`).
fn parts_said(value: Option<&std::ffi::OsStr>) -> bool {
    larp_core::switch::value_on("LARP_SUBMIT_PARTS", value)
}

/// Times a part until it goes (nothing with the parts off).
#[must_use]
pub(crate) struct PartTimer(Option<(usize, Instant)>);

impl Drop for PartTimer {
    fn drop(&mut self) {
        if let Some((i, since)) = self.0 {
            PART_US[i].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            PART_N[i].fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub(crate) fn part(p: Part) -> PartTimer {
    PartTimer(parts_on().then(|| (p as usize, Instant::now())))
}

/// The frame line's continuation on the sends' parts: ms a frame (entries
/// a frame), the largest first, then the counts a frame. Takes the sums.
pub(crate) fn parts_line(frames: f64) -> Option<String> {
    if !parts_on() {
        return None;
    }
    let frames = frames.max(1.0);
    let us = PART_US.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let n = PART_N.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let counts = COUNT_N.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if n.iter().sum::<u64>() == 0 && counts.iter().sum::<u64>() == 0 {
        return None;
    }
    let mut order: Vec<usize> = (0..PARTS.len()).collect();
    order.sort_by(|&a, &b| us[b].cmp(&us[a]).then(a.cmp(&b)));
    let parts: Vec<String> = order
        .into_iter()
        .filter(|&i| n[i] != 0)
        .map(|i| format!("{} {:.3} ({:.1})", PARTS[i], us[i] as f64 / 1000.0 / frames, n[i] as f64 / frames))
        .collect();
    let counts: Vec<String> = (0..COUNTS.len())
        .map(|i| {
            let kb = i == Count::CopyBytes as usize
                || (i >= Count::HeapCopies as usize && (i - Count::HeapCopies as usize) % 2 == 1);
            let v = if kb { counts[i] as f64 / 1024.0 } else { counts[i] as f64 };
            format!("{} {:.1}", COUNTS[i], v / frames)
        })
        .collect();
    Some(format!(
        "  the sends' parts, ms a frame (times a frame): {}; a frame: {}",
        parts.join(", "),
        counts.join(", ")
    ))
}

thread_local! {
    /// The zone of the stage this thread is in.
    static STAGE: RefCell<Option<Zone>> = const { RefCell::new(None) };
}

fn of(place: Place) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match place {
        Place::Lock => at!("submit: the submission lock"),
        Place::Plan => at!("submit: plan_card_order"),
        Place::Blocked => at!("submit: late_blocked"),
        Place::Sweep => at!("submit: sweep"),
        Place::Begin => at!("submit: make_waiting"),
        Place::AskOnce => at!("submit: the write-watch asking"),
        Place::Steps => at!("submit: steps (copies, refreshes, fills)"),
        Place::Preludes => at!("submit: preludes"),
        Place::Flush => at!("submit: flushes"),
        Place::Snapshots => at!("submit: snapshots"),
        Place::PiecesSend => at!("submit: pieces_send"),
        Place::TextureSend => at!("submit: texture_send"),
        Place::SmallSend => at!("submit: small_send"),
        Place::CardBefore => at!("submit: card_before"),
        Place::Execute => at!("submit: execute and signal"),
        Place::After => at!("submit: after the send"),
        Place::Sync => at!("submit: waited-for submission"),
        Place::Queue => at!("the title's ExecuteCommandLists"),
        Place::Join => at!("execute_late: join the line"),
        Place::Most => at!("execute_late: the wait under 256 lists"),
        Place::Land => at!("land: lists reset"),
        Place::Release => at!("release_held"),
        Place::Present => at!("the title's present"),
        Place::Signal => at!("the title's queue Signal"),
        Place::Wait => at!("the title's queue Wait"),
        Place::FrameWait => at!("frame event wait"),
    })
}

/// A place's zone and the stage it interrupts, until the guard goes.
#[must_use]
pub(crate) struct Opened {
    zone: Option<Zone>,
    outer: Option<Zone>,
    /// For a submission: the timed stage it interrupted ([`TIMED`]).
    timed: Option<Option<(usize, Instant)>>,
}

/// In `place` until the guard goes.
pub(crate) fn enter(place: Place) -> Opened {
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, timed: None };
    }
    let zone = of(place);
    let outer = STAGE.with(|s| s.take());
    Opened { zone: Some(zone), outer, timed: None }
}

/// `Host::submit` until the guard goes: its first stage is the lock.
pub(crate) fn submission() -> Opened {
    let now = Instant::now();
    let timed = TIMED.with(|t| t.replace(Some((STAGES_LOCK, now))));
    if let Some((stage, since)) = timed {
        charge(stage, since, now);
    }
    if !larp_tracy::ON {
        return Opened { zone: None, outer: None, timed: Some(timed) };
    }
    let zone = larp_tracy::zone!("submission");
    let outer = STAGE.with(|s| s.replace(Some(of(Place::Lock))));
    Opened { zone: Some(zone), outer, timed: Some(timed) }
}

/// [`Place::Lock`]'s index in [`STAGES`]: a submission's first stage.
const STAGES_LOCK: usize = 1;

impl Drop for Opened {
    fn drop(&mut self) {
        // A submission's last stage ends; the one it interrupted goes on
        // from now (the submission's time is not counted twice).
        if let Some(outer) = self.timed.take() {
            let now = Instant::now();
            let ended = TIMED.with(|t| t.replace(outer.map(|(stage, _)| (stage, now))));
            if let Some((stage, since)) = ended {
                charge(stage, since, now);
            }
        }
        if !larp_tracy::ON {
            return;
        }
        // Its last stage, then itself, then the stage it interrupted
        // goes on: zones end in the order they began.
        drop(STAGE.with(|s| s.take()));
        drop(self.zone.take());
        let outer = self.outer.take();
        STAGE.with(|s| *s.borrow_mut() = outer);
    }
}

/// The next stage of a submission (or the next part of a place).
pub(crate) fn to(place: Place) {
    // (Outside a submission, nothing is timed.)
    if let Some(next) = place.stage() {
        TIMED.with(|t| {
            if let Some((stage, since)) = t.get() {
                let now = Instant::now();
                charge(stage, since, now);
                t.set(Some((next, now)));
            }
        });
    }
    if !larp_tracy::ON {
        return;
    }
    drop(STAGE.with(|s| s.take()));
    let next = of(place);
    STAGE.with(|s| *s.borrow_mut() = Some(next));
}

/// A wait or host call, a zone until it goes.
pub(crate) fn within(kind: Kind) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match kind {
        Kind::Landings => at!("wait: landings or the card"),
        Kind::Lock => at!("wait: the submission lock"),
        Kind::Host => at!("host call"),
    })
}

/// `f`, a host call of the layer's own ([`Kind::Host`]).
pub(crate) fn host<R>(f: impl FnOnce() -> R) -> R {
    let _host = within(Kind::Host);
    f()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `LARP_SUBMIT_PARTS` reads the shared switch words: `off`/`false`/`no` are off,
    /// `true`/`yes`/`on`/`1` on, unset off (HOME-3118).
    #[test]
    fn submit_parts_reads_the_shared_switch_words() {
        use std::ffi::OsStr;
        for off in ["0", "off", "OFF", "false", "no", " 0 ", ""] {
            assert!(!parts_said(Some(OsStr::new(off))), "{off:?} should read off");
        }
        for on in ["1", "on", "true", "TRUE", "yes", " 1 "] {
            assert!(parts_said(Some(OsStr::new(on))), "{on:?} should read on");
        }
        assert!(!parts_said(None), "unset is off");
    }

    #[test]
    fn stages_text_lists_the_largest_first_and_leaves_out_the_small() {
        let mut us = [0u64; STAGES.len()];
        us[6] = 60_000; // steps: 2.00 ms over 30 frames
        us[9] = 24_000; // snapshots: 0.80
        us[1] = 1_000; // lock: 0.03, left out
        let text = stages_text(us, 30.0).unwrap();
        assert_eq!(
            text,
            "  the layer's submissions on the CPU, 2.83 ms a frame, by stage: steps 2.00, snapshots 0.80"
        );
        assert_eq!(stages_text([0; STAGES.len()], 30.0), None);
    }

    #[test]
    fn every_stage_has_its_index_and_no_other_place_does() {
        for (i, &(place, _)) in STAGES.iter().enumerate() {
            assert_eq!(place.stage(), Some(i));
        }
        assert_eq!(STAGES[STAGES_LOCK].1, "lock");
        for place in [Place::Queue, Place::Join, Place::Most, Place::Land, Place::Release, Place::Present] {
            assert_eq!(place.stage(), None);
        }
    }

    #[test]
    fn a_submission_charges_its_stages_and_resumes_the_one_it_interrupted() {
        // Thread-local timing; the sums are shared, so only growth is checked.
        let before = STAGE_US.each_ref().map(|c| c.load(Ordering::Relaxed));
        {
            let _outer = submission();
            to(Place::Steps);
            std::thread::sleep(std::time::Duration::from_millis(3));
            {
                let _inner = submission();
                to(Place::Execute);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            assert_eq!(TIMED.with(|t| t.get()).map(|(s, _)| s), Some(6));
            to(Place::Queue);
            assert_eq!(TIMED.with(|t| t.get()).map(|(s, _)| s), Some(6));
        }
        assert_eq!(TIMED.with(|t| t.get()), None);
        let after = STAGE_US.each_ref().map(|c| c.load(Ordering::Relaxed));
        assert!(after[6] - before[6] >= 3_000);
        assert!(after[14] - before[14] >= 2_000);
        to(Place::Steps);
        assert_eq!(TIMED.with(|t| t.get()), None);
    }
}
