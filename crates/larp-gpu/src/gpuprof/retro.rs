//! The retrospective ring: what each of the last frames cost on the CPU
//! side, kept for when the profile key is pressed a few seconds after a
//! lag spike ([`Ring`]). Each frame gives one fixed-size [`Record`] built
//! from counters the submission path bumps anyway (relaxed atomic adds, no
//! locks, no allocation, no timestamp queries on the card); the ring is
//! the present thread's own (`crate::host`'s frame meter holds it), so
//! pushing a record takes no lock either. Only when the key is pressed is
//! the ring copied out ([`Ring::snapshot`]) and its worst frames written
//! at the top of `gpu-profile-latest.txt` ([`render`]).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Frames the ring holds: six seconds at 60 presents a second.
pub(crate) const CAPACITY: usize = 360;
/// How far back the retrospective looks.
pub(crate) const WINDOW: Duration = Duration::from_secs(6);
/// Frames the retrospective details.
pub(crate) const WORST: usize = 5;
/// Submission starts a record keeps the times of (later ones are counted).
pub(crate) const STARTS: usize = 24;
/// Places of the settle reasons (`crate::host`'s `WHY_` numbers).
pub(crate) const WHYS: usize = 11;

/// What a settle waited for, by `crate::host`'s `WHY_` number.
pub(crate) fn why_name(why: usize) -> &'static str {
    match why {
        2 => "synchronous submission or present",
        4 => "memory value",
        5 => "title memory changed under shader writes",
        6 => "title memory read",
        7 => "a step of ours",
        8 => "lists in the air",
        10 => "blocking fence wait",
        _ => "other",
    }
}

/// One frame, from the present before to its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Record {
    /// The host's frame count at its present.
    pub(crate) frame: u64,
    /// `crate::host::now_us` at its present.
    pub(crate) at_us: u64,
    /// From the present before to this one.
    pub(crate) total_us: u32,
    /// Preparing submissions on the CPU (title memory copies, detiling).
    pub(crate) prep_us: u32,
    /// Waiting for the card: settles and synchronous submissions.
    pub(crate) wait_us: u32,
    /// The submitting thread's own waits for its fences (`apps/larp`
    /// `hooks.rs` fence wait detour) that did not find the value reached
    /// at once: time it stood still for the card outside our settles.
    pub(crate) title_wait_us: u32,
    pub(crate) title_waits: u16,
    /// The submitting thread's `Sleep` calls (`larp_hle` `waits.rs`).
    pub(crate) title_sleep_us: u32,
    pub(crate) title_sleeps: u16,
    /// Settles, by reason.
    pub(crate) settles: [u16; WHYS],
    pub(crate) submissions: u16,
    /// Title lists in those submissions.
    pub(crate) lists: u16,
    pub(crate) draws: u32,
    pub(crate) dispatches: u32,
    /// Rolling upgrades swapped in during the frame, and queued and not
    /// done at its present.
    pub(crate) upgraded: u16,
    pub(crate) upgrades_pending: u32,
    /// A pipeline library (`.plib`) or rolling index flush ran during it.
    pub(crate) flush: bool,
    /// Card and shared memory in use as of the last look the layer took.
    pub(crate) vram_mb: u32,
    pub(crate) shared_mb: u32,
    /// Submission starts, microseconds after the present before (the first
    /// [`STARTS`] of [`Record::submissions`], in the order taken).
    pub(crate) starts: [u32; STARTS],
}

impl Record {
    pub(crate) const ZERO: Record = Record {
        frame: 0,
        at_us: 0,
        total_us: 0,
        prep_us: 0,
        wait_us: 0,
        title_wait_us: 0,
        title_waits: 0,
        title_sleep_us: 0,
        title_sleeps: 0,
        settles: [0; WHYS],
        submissions: 0,
        lists: 0,
        draws: 0,
        dispatches: 0,
        upgraded: 0,
        upgrades_pending: 0,
        flush: false,
        vram_mb: 0,
        shared_mb: 0,
        starts: [0; STARTS],
    };

    pub(crate) fn settle_count(&self) -> u32 {
        self.settles.iter().map(|&n| u32::from(n)).sum()
    }

    /// The longest stretch with no submission starting: from the present
    /// before to the first, between two, or from the last to the present.
    /// The start of the stretch and its length, in microseconds.
    pub(crate) fn longest_gap(&self) -> (u32, u32) {
        let n = usize::from(self.submissions).min(STARTS);
        let mut starts = self.starts;
        let starts = &mut starts[..n];
        starts.sort_unstable();
        let mut from = 0u32;
        let mut best = (0u32, 0u32);
        for at in starts.iter().copied().chain(std::iter::once(self.total_us)) {
            let at = at.min(self.total_us).max(from);
            if at - from > best.1 {
                best = (from, at - from);
            }
            from = at;
        }
        best
    }
}

// ----------------------------------------------------------------------------
// The counters, bumped where the work happens and taken at each present

static PREP_US: AtomicU64 = AtomicU64::new(0);
static WAIT_US: AtomicU64 = AtomicU64::new(0);
static TITLE_WAIT_US: AtomicU64 = AtomicU64::new(0);
static TITLE_WAITS: AtomicU32 = AtomicU32::new(0);
static TITLE_SLEEP_US: AtomicU64 = AtomicU64::new(0);
static TITLE_SLEEPS: AtomicU32 = AtomicU32::new(0);

thread_local! {
    /// This thread has started a submission: the title's thread that
    /// submits, whose own waits the retrospective counts.
    static SUBMITS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn on_submitting_thread() -> bool {
    SUBMITS.with(std::cell::Cell::get)
}
static SETTLES: [AtomicU32; WHYS] = [const { AtomicU32::new(0) }; WHYS];
static SUBMISSIONS: AtomicU32 = AtomicU32::new(0);
static LISTS: AtomicU32 = AtomicU32::new(0);
static STARTED: [AtomicU32; STARTS] = [const { AtomicU32::new(0) }; STARTS];
/// `crate::host::now_us` at the last present.
static PRESENTED_US: AtomicU64 = AtomicU64::new(0);
static FLUSHING: AtomicU32 = AtomicU32::new(0);
static FLUSHED: AtomicBool = AtomicBool::new(false);

/// Microseconds preparing a submission on the CPU.
#[inline(always)]
pub(crate) fn prepared(us: u64) {
    PREP_US.fetch_add(us, Relaxed);
}

/// Microseconds waiting for the card outside a settle.
#[inline(always)]
pub(crate) fn waited(us: u64) {
    WAIT_US.fetch_add(us, Relaxed);
}

/// One wait of the title's own for its fence that took `us`, counted when
/// on a thread that submits.
#[inline(always)]
pub(crate) fn title_fence_waited(us: u64) {
    if on_submitting_thread() {
        TITLE_WAIT_US.fetch_add(us, Relaxed);
        TITLE_WAITS.fetch_add(1, Relaxed);
    }
}

/// One `Sleep` of the title's that took `us`, counted when on a thread that
/// submits.
#[inline(always)]
pub(crate) fn title_slept(us: u64) {
    if on_submitting_thread() {
        TITLE_SLEEP_US.fetch_add(us, Relaxed);
        TITLE_SLEEPS.fetch_add(1, Relaxed);
    }
}

/// A settle for `why` that waited `us`.
#[inline(always)]
pub(crate) fn settled(why: usize, us: u64) {
    SETTLES[why.min(WHYS - 1)].fetch_add(1, Relaxed);
    WAIT_US.fetch_add(us, Relaxed);
}

/// A submission of `lists` title lists starts.
#[inline(always)]
pub(crate) fn submission(lists: usize) {
    SUBMITS.with(|s| s.set(true));
    let n = SUBMISSIONS.fetch_add(1, Relaxed) as usize;
    LISTS.fetch_add(lists as u32, Relaxed);
    if n < STARTS {
        let since = crate::host::now_us().saturating_sub(PRESENTED_US.load(Relaxed));
        STARTED[n].store(since.min(u64::from(u32::MAX)) as u32, Relaxed);
    }
}

/// A pipeline library or rolling index flush, for as long as it lives.
pub(crate) struct Flushing(());

impl Flushing {
    pub(crate) fn begin() -> Flushing {
        FLUSHING.fetch_add(1, Relaxed);
        FLUSHED.store(true, Relaxed);
        Flushing(())
    }
}

impl Drop for Flushing {
    fn drop(&mut self) {
        FLUSHING.fetch_sub(1, Relaxed);
    }
}

fn us32(us: u64) -> u32 {
    us.min(u64::from(u32::MAX)) as u32
}

fn u16_of(n: u64) -> u16 {
    n.min(u64::from(u16::MAX)) as u16
}

// ----------------------------------------------------------------------------
// The ring

/// The last [`CAPACITY`] frames' records, oldest overwritten first.
pub(crate) struct Ring {
    records: Box<[Record; CAPACITY]>,
    /// Where the next record goes.
    next: usize,
    len: usize,
    /// Monotonic counts at the last present: draws, dispatches, rolling
    /// upgrades swapped in.
    last: [u64; 3],
}

impl Ring {
    pub(crate) fn new() -> Ring {
        Ring {
            records: Box::new([Record::ZERO; CAPACITY]),
            next: 0,
            len: 0,
            last: [
                crate::draw::drawn(),
                crate::draw::dispatched(),
                crate::pipeline::rolling_totals()[0],
            ],
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn push(&mut self, r: Record) {
        self.records[self.next] = r;
        self.next = (self.next + 1) % CAPACITY;
        self.len = (self.len + 1).min(CAPACITY);
    }

    /// The newest record (none before the second present).
    pub(crate) fn newest(&self) -> Option<&Record> {
        (self.len > 0).then(|| &self.records[(self.next + CAPACITY - 1) % CAPACITY])
    }

    /// The records held, oldest first.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &Record> {
        let start = (self.next + CAPACITY - self.len) % CAPACITY;
        (0..self.len).map(move |i| &self.records[(start + i) % CAPACITY])
    }

    /// At a present: the frame's counters into a record (no lock, no
    /// allocation). `total` is from the present before (none for the first).
    pub(crate) fn frame(&mut self, frame: u64, now_us: u64, total: Option<Duration>) {
        let submissions = SUBMISSIONS.swap(0, Relaxed);
        let mut starts = [0u32; STARTS];
        for (s, at) in starts.iter_mut().zip(&STARTED).take(submissions as usize) {
            *s = at.load(Relaxed);
        }
        PRESENTED_US.store(now_us, Relaxed);
        let counts = [crate::draw::drawn(), crate::draw::dispatched()];
        let [upgraded, queued, _] = crate::pipeline::rolling_totals();
        let [vram, shared] = crate::host::video_memory_seen();
        let flush = FLUSHED.swap(false, Relaxed) | (FLUSHING.load(Relaxed) > 0);
        let r = Record {
            frame,
            at_us: now_us,
            total_us: total.map_or(0, |d| us32(d.as_micros() as u64)),
            prep_us: us32(PREP_US.swap(0, Relaxed)),
            wait_us: us32(WAIT_US.swap(0, Relaxed)),
            title_wait_us: us32(TITLE_WAIT_US.swap(0, Relaxed)),
            title_waits: u16_of(u64::from(TITLE_WAITS.swap(0, Relaxed))),
            title_sleep_us: us32(TITLE_SLEEP_US.swap(0, Relaxed)),
            title_sleeps: u16_of(u64::from(TITLE_SLEEPS.swap(0, Relaxed))),
            settles: std::array::from_fn(|i| u16_of(u64::from(SETTLES[i].swap(0, Relaxed)))),
            submissions: u16_of(u64::from(submissions)),
            lists: u16_of(u64::from(LISTS.swap(0, Relaxed))),
            draws: us32(counts[0].wrapping_sub(self.last[0])),
            dispatches: us32(counts[1].wrapping_sub(self.last[1])),
            upgraded: u16_of(upgraded.wrapping_sub(self.last[2])),
            upgrades_pending: us32(queued.saturating_sub(upgraded)),
            flush,
            vram_mb: us32(vram >> 20),
            shared_mb: us32(shared >> 20),
            starts,
        };
        self.last = [counts[0], counts[1], upgraded];
        if total.is_some() {
            self.push(r);
        }
    }

    /// The frames of the last [`WINDOW`] before `now_us`, oldest first
    /// (allocates: only when the key is pressed).
    pub(crate) fn snapshot(&self, now_us: u64) -> Snapshot {
        let window = WINDOW.as_micros() as u64;
        Snapshot {
            taken_us: now_us,
            taken_wall: SystemTime::now(),
            frames: self
                .iter()
                .filter(|r| now_us.saturating_sub(r.at_us) <= window)
                .copied()
                .collect(),
        }
    }
}

/// The ring's frames of the last [`WINDOW`], as the key found them.
#[derive(Debug, Clone)]
pub(crate) struct Snapshot {
    pub(crate) taken_us: u64,
    pub(crate) taken_wall: SystemTime,
    /// Oldest first.
    pub(crate) frames: Vec<Record>,
}

impl Snapshot {
    /// The `n` slowest frames, slowest first (the later of two as slow).
    pub(crate) fn worst(&self, n: usize) -> Vec<Record> {
        let mut by = self.frames.clone();
        by.sort_by(|a, b| b.total_us.cmp(&a.total_us).then(b.frame.cmp(&a.frame)));
        by.truncate(n);
        by
    }

    fn median_us(&self) -> u32 {
        percentile(&self.frames, 0.5)
    }
}

fn percentile(frames: &[Record], share: f64) -> u32 {
    let mut t: Vec<u32> = frames.iter().map(|r| r.total_us).collect();
    if t.is_empty() {
        return 0;
    }
    t.sort_unstable();
    t[((t.len() - 1) as f64 * share).round() as usize]
}

fn ms(us: u32) -> f64 {
    f64::from(us) / 1e3
}

/// `HH:MM:SS.mmm` UTC of a wall time.
fn utc(at: SystemTime) -> String {
    let ms = at.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis()) % 86_400_000;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

/// The retrospective section that heads `gpu-profile-latest.txt`.
pub(crate) fn render(s: &Snapshot) -> String {
    let mut o = String::new();
    let _ = writeln!(
        o,
        "-- Retrospective: last 6 seconds (worst lag spikes before F11) --"
    );
    let (Some(first), Some(last)) = (s.frames.first(), s.frames.last()) else {
        let _ = writeln!(
            o,
            "no frames presented in the {} s before the key",
            WINDOW.as_secs()
        );
        let _ = writeln!(o);
        return o;
    };
    let median = s.median_us();
    let spikes = s
        .frames
        .iter()
        .filter(|r| median > 0 && r.total_us >= median.saturating_mul(2))
        .count();
    let _ = writeln!(
        o,
        "{} frames (frames {}..{}) in the {} s before the key: present-to-present median {:.1} ms, 95th percentile {:.1}, \
         worst {:.1}; {} frame(s) took twice the median or more",
        s.frames.len(),
        first.frame,
        last.frame,
        WINDOW.as_secs(),
        ms(median),
        ms(percentile(&s.frames, 0.95)),
        ms(percentile(&s.frames, 1.0)),
        spikes,
    );
    let _ = writeln!(
        o,
        "(CPU-side counters only: no card timestamps are taken outside a capture; times are the host's at each present; \
         VRAM is the layer's last look at the card's memory)"
    );
    for (rank, r) in s.worst(WORST).iter().enumerate() {
        let before = Duration::from_micros(s.taken_us.saturating_sub(r.at_us));
        let wall = s.taken_wall.checked_sub(before).unwrap_or(s.taken_wall);
        let ratio = if median > 0 {
            f64::from(r.total_us) / f64::from(median)
        } else {
            0.0
        };
        let _ = writeln!(
            o,
            "#{} frame {}, {:.2} s before F11 ({} UTC): {:.1} ms present-to-present ({:.1}x the median)",
            rank + 1,
            r.frame,
            before.as_secs_f64(),
            utc(wall),
            ms(r.total_us),
            ratio,
        );
        let reasons: Vec<String> = r
            .settles
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n > 0)
            .map(|(why, n)| format!("{} {n}", why_name(why)))
            .collect();
        let _ = writeln!(
            o,
            "   CPU prep {:.1} ms, GPU wait {:.1} ms; settles {}{}; submitting thread: fence waits {} ({:.1} ms), \
             sleeps {} ({:.1} ms)",
            ms(r.prep_us),
            ms(r.wait_us),
            r.settle_count(),
            if reasons.is_empty() {
                String::new()
            } else {
                format!(" ({})", reasons.join(", "))
            },
            r.title_waits,
            ms(r.title_wait_us),
            r.title_sleeps,
            ms(r.title_sleep_us),
        );
        let (gap_at, gap) = r.longest_gap();
        let _ = writeln!(
            o,
            "   {} submissions, {} lists, {} draws, {} dispatches; longest stretch with no submission starting {:.1} ms \
             (from +{:.1} ms)",
            r.submissions,
            r.lists,
            r.draws,
            r.dispatches,
            ms(gap),
            ms(gap_at),
        );
        let _ = writeln!(
            o,
            "   rolling_upgrade: {} swapped in, {} pending; .plib flush: {}; VRAM {} MB card, {} MB shared",
            r.upgraded,
            r.upgrades_pending,
            if r.flush { "active" } else { "no" },
            r.vram_mb,
            r.shared_mb,
        );
    }
    let _ = writeln!(o);
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(frame: u64, at_us: u64, total_ms: u32) -> Record {
        Record {
            frame,
            at_us,
            total_us: total_ms * 1000,
            ..Record::ZERO
        }
    }

    fn ring_of(totals: impl IntoIterator<Item = u32>) -> Ring {
        let mut ring = Ring {
            records: Box::new([Record::ZERO; CAPACITY]),
            next: 0,
            len: 0,
            last: [0; 3],
        };
        let mut at = 0u64;
        for (i, t) in totals.into_iter().enumerate() {
            at += u64::from(t) * 1000;
            ring.push(record(i as u64, at, t));
        }
        ring
    }

    #[test]
    fn the_ring_keeps_the_newest_frames_in_order_when_it_wraps() {
        let ring = ring_of((0..CAPACITY as u32 + 75).map(|_| 10));
        assert_eq!(ring.len(), CAPACITY);
        let frames: Vec<u64> = ring.iter().map(|r| r.frame).collect();
        let first = 75u64;
        assert_eq!(frames, (first..first + CAPACITY as u64).collect::<Vec<_>>());
    }

    #[test]
    fn a_ring_not_yet_full_holds_what_was_pushed() {
        let ring = ring_of([10, 20, 30]);
        assert_eq!(ring.len(), 3);
        assert_eq!(ring.iter().map(|r| r.frame).collect::<Vec<_>>(), [0, 1, 2]);
    }

    #[test]
    fn the_snapshot_keeps_only_the_last_six_seconds_and_finds_the_worst() {
        // 300 frames of 33 ms (9.9 s), spikes at frames 50 (outside the
        // window), 200, 250, 260, 270, 280, 290 (one larger than the rest).
        let mut totals = vec![33u32; 300];
        totals[50] = 900;
        for (i, t) in [
            (200, 120),
            (250, 150),
            (260, 90),
            (270, 300),
            (280, 110),
            (290, 80),
        ] {
            totals[i] = t;
        }
        let ring = ring_of(totals.iter().copied());
        let now = ring.iter().last().unwrap().at_us + 400_000;
        let snap = ring.snapshot(now);
        assert!(
            snap.frames
                .iter()
                .all(|r| now - r.at_us <= WINDOW.as_micros() as u64)
        );
        assert!(snap.frames.iter().all(|r| r.frame != 50));
        assert!(snap.frames.windows(2).all(|w| w[0].frame < w[1].frame));
        let worst: Vec<u64> = snap.worst(WORST).iter().map(|r| r.frame).collect();
        assert_eq!(worst, [270, 250, 200, 280, 260]);
    }

    #[test]
    fn worst_selection_survives_wraparound() {
        let mut totals = vec![16u32; CAPACITY * 2 + 7];
        totals[3] = 500;
        let n = totals.len();
        totals[n - 1] = 70;
        totals[n - 2] = 60;
        let ring = ring_of(totals.iter().copied());
        let now = ring.iter().last().unwrap().at_us;
        let worst = ring.snapshot(now).worst(2);
        assert_eq!(
            worst.iter().map(|r| r.frame).collect::<Vec<_>>(),
            [n as u64 - 1, n as u64 - 2]
        );
    }

    #[test]
    fn the_longest_gap_counts_the_ends_of_the_frame() {
        let mut r = Record {
            total_us: 100_000,
            submissions: 3,
            ..Record::ZERO
        };
        r.starts[..3].copy_from_slice(&[50_000, 2_000, 60_000]);
        assert_eq!(r.longest_gap(), (2_000, 48_000));
        r.starts[..3].copy_from_slice(&[1_000, 2_000, 3_000]);
        assert_eq!(r.longest_gap(), (3_000, 97_000));
        let none = Record {
            total_us: 40_000,
            ..Record::ZERO
        };
        assert_eq!(none.longest_gap(), (0, 40_000));
    }

    #[test]
    fn the_section_names_the_worst_frames_with_their_breakdown() {
        let mut ring = ring_of([33, 33, 33, 33]);
        let mut spike = record(9, ring.iter().last().unwrap().at_us + 250_000, 250);
        spike.prep_us = 180_000;
        spike.wait_us = 40_000;
        spike.settles[6] = 2;
        spike.settles[8] = 1;
        spike.lists = 37;
        spike.draws = 5812;
        spike.dispatches = 412;
        spike.upgraded = 12;
        spike.flush = true;
        spike.vram_mb = 9812;
        ring.push(spike);
        let text = render(&ring.snapshot(spike.at_us + 1_500_000));
        assert!(
            text.starts_with("-- Retrospective: last 6 seconds (worst lag spikes before F11) --\n")
        );
        let first = text.lines().find(|l| l.starts_with("#1 ")).unwrap();
        assert!(
            first.starts_with("#1 frame 9, 1.50 s before F11 ("),
            "{first}"
        );
        assert!(first.contains("250.0 ms present-to-present"), "{first}");
        assert!(text.contains("CPU prep 180.0 ms, GPU wait 40.0 ms; settles 3 (title memory read 2, lists in the air 1)"));
        assert!(text.contains("37 lists, 5812 draws, 412 dispatches"));
        assert!(text.contains(
            "rolling_upgrade: 12 swapped in, 0 pending; .plib flush: active; VRAM 9812 MB card"
        ));
        assert_eq!(text.lines().filter(|l| l.starts_with('#')).count(), WORST);
    }

    #[test]
    fn a_spike_says_how_long_the_submitting_thread_waited_and_slept() {
        let mut ring = ring_of([33, 33, 33, 33]);
        let mut spike = record(9, ring.iter().last().unwrap().at_us + 62_700, 63);
        spike.prep_us = 10_300;
        spike.title_wait_us = 18_200;
        spike.title_waits = 3;
        spike.title_sleep_us = 1_100;
        spike.title_sleeps = 2;
        ring.push(spike);
        let text = render(&ring.snapshot(spike.at_us + 1_000_000));
        assert!(
            text.contains(
                "CPU prep 10.3 ms, GPU wait 0.0 ms; settles 0; submitting thread: fence waits 3 (18.2 ms), sleeps 2 (1.1 ms)"
            ),
            "{text}"
        );
        let calm = ring.iter().next().copied().unwrap();
        assert_eq!((calm.title_waits, calm.title_wait_us, calm.title_sleeps), (0, 0, 0));
    }

    #[test]
    fn only_a_thread_that_submits_has_its_waits_counted() {
        std::thread::spawn(|| {
            title_fence_waited(5_000);
            title_slept(7_000);
            assert!(!on_submitting_thread());
            SUBMITS.with(|s| s.set(true));
            assert!(on_submitting_thread());
        })
        .join()
        .unwrap();
        assert!(std::thread::spawn(on_submitting_thread).join().is_ok_and(|on| !on));
    }

    #[test]
    fn an_empty_window_says_so() {
        let snap = Snapshot {
            taken_us: 0,
            taken_wall: SystemTime::now(),
            frames: Vec::new(),
        };
        assert!(render(&snap).contains("no frames presented"));
    }

    #[test]
    fn a_record_stays_small() {
        assert!(
            std::mem::size_of::<Record>() <= 192,
            "{}",
            std::mem::size_of::<Record>()
        );
    }
}
