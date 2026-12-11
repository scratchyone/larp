//! What a replay writes besides the oracle (HOME-3059): the card's time of
//! each frame by list and pass (`timing.csv`, [`super::timing`]) and the
//! presented picture (`present/<frame>.png`, `present.tsv`).
//!
//! `larp replay` opens one ([`start`]) before the player runs; the player
//! tells it where frames end ([`presented`], after each present it plays),
//! and each frame in the asked window is timed from its first call to its
//! present, then its values read once the card has done it.
//!
//! A replay's output folder:
//! - `timing.csv`: every frame of every repeat.
//! - `present/<frame>.png`: the picture the frame presented, from the
//!   first repeat, as `crate::screenshot` takes it (full size, 8-bit sRGB;
//!   an HDR frame tone-mapped).
//! - `present/<frame>.bin` + `.json`: the same frame as read back,
//!   unconverted, with its format, size, row pitch and colour space
//!   (HOME-3061's `perc-verify` input).
//! - `present.tsv`: `frame, repeat, width, height, blake3 of the PNG's
//!   pixels`, for every repeat (a later repeat that differs is the
//!   player's own nondeterminism).
//! - `oracle.tsv` ([`super::oracle`]): per frame, the card's state of the
//!   title's resources hashed (`super::card::snapshot` into a hashing
//!   sink) and the picture (kind [`super::oracle::PRESENT_KIND`]).

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// How long a frame's end waits for its lists' timestamps and its picture
/// once the card is done (they land on threads of their own).
const PATIENCE: Duration = Duration::from_secs(5);

/// Whether frames' oracles hash the card's state of every title resource:
/// always in a capture (its golden oracle), in a replay only with
/// `LARP_REPLAY_CARD=1`.
fn card_hashes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !super::replaying() || std::env::var("LARP_REPLAY_CARD").is_ok_and(|v| v == "1")
    })
}

/// How long a frame's end waits for its lists' times. The title records a
/// frame's lists up to a present ahead, so some of a frame's lists are
/// submitted only in the next: waiting the full patience for them cost
/// 5 s a frame (cap2rep1). `LARP_REPLAY_TIMING_WAIT_MS`, default 250.
fn timing_patience() -> Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("LARP_REPLAY_TIMING_WAIT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(250)
    }))
}

/// What a replay is for (`LARP_REPLAY_MODE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Pictures, the oracle and the card's state where asked
    /// ([`shots`]); each timed frame waits for its lists' times.
    Correctness,
    /// Speed: no pictures, oracle or card reads unless `LARP_REPLAY_SHOTS`
    /// names frames, and nothing waits on the card. A timed frame's times
    /// are read at the next present (its lists the title submits after its
    /// present have landed by then), so every other frame is timed.
    Timing,
}

/// `LARP_REPLAY_MODE=timing|correctness` (default correctness). A live
/// capture's golden oracle is always correctness.
pub fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("LARP_REPLAY_MODE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("timing") => Mode::Timing,
            Some("correctness" | "") | None => Mode::Correctness,
            Some(other) => {
                tracing::warn!(
                    value = other,
                    "replay: LARP_REPLAY_MODE is timing or correctness; correctness"
                );
                Mode::Correctness
            }
        }
    })
}

fn timing_mode() -> bool {
    super::replaying() && mode() == Mode::Timing
}

/// A live capture's golden oracle times its frames too
/// (`LARP_REPLAY_LIVE_TIMING`, default on): its `timing.csv` is the live
/// side of a pass-by-pass compare with a replay. As in timing mode a
/// frame's times are read at the next present, never waited for, so every
/// other frame of the window is timed.
fn live_timing_asked() -> bool {
    std::env::var("LARP_REPLAY_LIVE_TIMING").map_or(true, |v| v.trim() != "0")
}

static LIVE_TIMING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a live capture's oracle owns `crate::gpuprof`'s captures (its
/// presents leave a settling capture to [`Bench`]).
pub(crate) fn live_timing() -> bool {
    LIVE_TIMING.load(std::sync::atomic::Ordering::Relaxed)
}

/// Frames' times are read at the next present (timing mode, a live
/// capture's oracle).
fn pipelined() -> bool {
    timing_mode() || live_timing()
}

/// Which frames get a picture, its raw read-back and its oracle lines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Shots {
    All,
    None,
    /// `[first, end)` ranges.
    Some(Vec<(u64, u64)>),
}

impl Shots {
    /// `all`, `none`, or frames and `a:b` ranges (end not taken), comma
    /// separated.
    pub fn parse(text: &str) -> Result<Shots, String> {
        let text = text.trim();
        match text {
            "all" => return Ok(Shots::All),
            "none" | "" => return Ok(Shots::None),
            _ => {}
        }
        let mut ranges = Vec::new();
        for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let bad = || format!("LARP_REPLAY_SHOTS: {part:?} is not a frame or `a:b`");
            let (a, b) = match part.split_once(':') {
                Some((a, b)) => (
                    a.trim().parse::<u64>().map_err(|_| bad())?,
                    b.trim().parse::<u64>().map_err(|_| bad())?,
                ),
                None => {
                    let a = part.parse::<u64>().map_err(|_| bad())?;
                    (a, a + 1)
                }
            };
            if a >= b {
                return Err(bad());
            }
            ranges.push((a, b));
        }
        Ok(Shots::Some(ranges))
    }

    pub fn takes(&self, frame: u64) -> bool {
        match self {
            Shots::All => true,
            Shots::None => false,
            Shots::Some(r) => r.iter().any(|&(a, b)| (a..b).contains(&frame)),
        }
    }
}

/// `LARP_REPLAY_SHOTS` of a replay; unset: every frame in correctness
/// mode, none in timing mode.
pub fn shots() -> &'static Shots {
    static SHOTS: std::sync::OnceLock<Shots> = std::sync::OnceLock::new();
    SHOTS.get_or_init(|| match std::env::var("LARP_REPLAY_SHOTS") {
        Ok(v) => Shots::parse(&v).unwrap_or_else(|e| {
            tracing::warn!(error = %e, "replay: no frame's picture is taken");
            Shots::None
        }),
        Err(_) if mode() == Mode::Timing => Shots::None,
        Err(_) => Shots::All,
    })
}

/// Whether frame `frame` gets its picture and oracle: in a replay as
/// [`shots`] says, in a live capture's oracle every frame of its window.
fn shot_taken(frame: u64) -> bool {
    !super::replaying() || shots().takes(frame)
}

/// Where a frame's end spent its wall time, for the frame's line.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EndTimes {
    pub timing: Duration,
    pub card: Duration,
    pub shot: Duration,
}

/// The timing and picture writer of one replay.
pub struct Bench {
    out: PathBuf,
    timing: std::fs::File,
    present: std::fs::File,
    oracle: std::fs::File,
    shot: Option<u64>,
    timed: bool,
    /// The frames' lists are timed (not in a live capture: the title's own
    /// profiler keys and settling own `crate::gpuprof` there).
    timing_on: bool,
    /// Timing mode: the frame (and repeat) whose capture closed at its
    /// present and is read at the next one.
    settling: Option<(u64, u32)>,
    /// What the last frame's end spent.
    spent: EndTimes,
}

impl Bench {
    /// Makes the output folder and its files (any earlier run's there are
    /// replaced).
    pub fn open(out: &Path) -> anyhow::Result<Bench> {
        use anyhow::Context;
        std::fs::create_dir_all(out.join("present"))
            .with_context(|| format!("making {}", out.display()))?;
        let mut timing = std::fs::File::create(out.join("timing.csv")).context("timing.csv")?;
        writeln!(timing, "{}", super::timing::HEADER)?;
        let mut present = std::fs::File::create(out.join("present.tsv")).context("present.tsv")?;
        writeln!(present, "frame\trepeat\twidth\theight\tpixels_blake3")?;
        let mut oracle = std::fs::File::create(out.join("oracle.tsv")).context("oracle.tsv")?;
        writeln!(oracle, "{}", super::oracle::HEADER)?;
        Ok(Bench {
            out: out.to_path_buf(),
            timing,
            present,
            oracle,
            shot: None,
            timed: false,
            timing_on: true,
            settling: None,
            spent: EndTimes::default(),
        })
    }

    /// Before frame `frame`'s calls play, time `repeat`.
    pub fn frame_begin(&mut self, frame: u64, repeat: u32) {
        // Timing mode: the frame after a timed one plays, untimed, while
        // that one's times settle.
        if self.timing_on && self.settling.is_some() {
            self.timed = false;
        } else {
            self.timed = self.timing_on && crate::gpuprof::replay_frame_begin();
            if self.timing_on && !self.timed {
                tracing::warn!(
                    frame,
                    repeat,
                    "replay: the frame's lists are not timed (no device yet, a capture under way, or no timestamp heap)"
                );
            }
        }
        self.shot = shot_taken(frame).then(crate::screenshot::request);
    }

    /// Timing mode: the settling frame's times (waiting at most the
    /// patience for lists still on the card), as rows.
    fn read_settled(&mut self) -> anyhow::Result<()> {
        let Some((frame, repeat)) = self.settling.take() else {
            return Ok(());
        };
        let started = std::time::Instant::now();
        if let Some(capture) = crate::gpuprof::replay_frame_end(timing_patience()) {
            self.timing_rows(&capture, frame, repeat)?;
        }
        self.spent.timing += started.elapsed();
        Ok(())
    }

    fn timing_rows(
        &mut self,
        capture: &crate::gpuprof::report::Capture,
        frame: u64,
        repeat: u32,
    ) -> anyhow::Result<()> {
        if capture.lists_missing != 0 || capture.marks_dropped != 0 {
            tracing::warn!(
                frame,
                repeat,
                lists_missing = capture.lists_missing,
                marks_dropped = capture.marks_dropped,
                "replay: the frame's timing is not whole"
            );
        }
        let rows = super::timing::rows(capture, frame, repeat);
        self.timing
            .write_all(super::timing::csv(&rows).as_bytes())?;
        Ok(())
    }

    /// Once frame `frame`'s work is done on the card: its timing rows and
    /// its picture.
    pub fn frame_end(&mut self, frame: u64, repeat: u32) -> anyhow::Result<()> {
        self.spent = EndTimes::default();
        if pipelined() {
            self.read_settled()?;
            if self.timed {
                self.settling = Some((frame, repeat));
            }
        } else {
            let started = std::time::Instant::now();
            if self.timed
                && let Some(capture) = crate::gpuprof::replay_frame_end(timing_patience())
            {
                self.timing_rows(&capture, frame, repeat)?;
            }
            self.spent.timing = started.elapsed();
        }
        self.timed = false;
        let started = std::time::Instant::now();
        let mut checked: Vec<super::oracle::Entry> = Vec::new();
        // The card's state of every title resource (hundreds of MB read
        // back, a second a frame) only where asked: `LARP_REPLAY_CARD=1`, or
        // a capture's golden oracle.
        if repeat == 0 && card_hashes() && shot_taken(frame) {
            let mut sink = super::card::HashSink::default();
            match super::card::snapshot(&mut sink) {
                Ok(()) => {
                    let hex = |h: &[u8; 32]| blake3::Hash::from_bytes(*h).to_hex().to_string();
                    let entries: Vec<super::oracle::Entry> = sink
                        .hashes
                        .iter()
                        .map(|(k, (_, data, meta))| super::oracle::Entry {
                            frame,
                            kind: k.kind,
                            address: k.address,
                            sub: k.sub,
                            variant: k.variant,
                            hash: hex(data),
                            meta_hash: hex(meta),
                            checkpoint: String::new(),
                        })
                        .collect();
                    self.oracle
                        .write_all(super::oracle::lines(&entries).as_bytes())?;
                    checked = entries;
                }
                Err(e) => {
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| tracing::warn!(error = %e, "replay: no card state in the oracle (said once)"));
                }
            }
        }
        self.spent.card = started.elapsed();
        let started = std::time::Instant::now();
        if let Some(ticket) = self.shot.take() {
            match crate::screenshot::wait(ticket, PATIENCE) {
                Ok(shot) => {
                    let hash = super::png::pixels_hash(&shot.png).unwrap_or_default();
                    writeln!(
                        self.present,
                        "{frame}\t{repeat}\t{}\t{}\t{hash}",
                        shot.width, shot.height
                    )?;
                    if repeat == 0 {
                        if let Some(raw) = crate::screenshot::take_raw(ticket) {
                            write_raw(&self.out.join("present"), frame, &raw, &hash)?;
                        }
                        let e = super::oracle::Entry {
                            frame,
                            kind: super::oracle::PRESENT_KIND,
                            address: 0,
                            sub: 0,
                            variant: 0,
                            hash,
                            meta_hash: "-".into(),
                            checkpoint: String::new(),
                        };
                        self.oracle
                            .write_all(super::oracle::lines(std::slice::from_ref(&e)).as_bytes())?;
                        checked.push(e);
                        let path = self.out.join("present").join(format!("{frame:06}.png"));
                        std::fs::write(&path, &shot.png)?;
                        // A line at once per frame, for a smoke check that
                        // stops at its first verdict.
                        if let Ok(image) = super::png::decode(&shot.png) {
                            println!(
                                "replay: frame {frame} png={} nonblack={:.1}% trivial={}",
                                path.display(),
                                image.nonblack_share() * 100.0,
                                if image.trivial().is_some() { "y" } else { "n" }
                            );
                        }
                    }
                }
                Err(e) => {
                    crate::screenshot::cancel(ticket);
                    tracing::warn!(frame, repeat, error = %e, "replay: no picture of the frame");
                }
            }
        }
        self.spent.shot = started.elapsed();
        if repeat == 0 && shot_taken(frame) {
            super::verify::frame(frame, &checked);
        }
        Ok(())
    }

    /// Writes what is buffered (timing mode: the last timed frame's rows
    /// first).
    pub fn finish(mut self) -> anyhow::Result<()> {
        self.read_settled()?;
        self.timing.flush()?;
        self.present.flush()?;
        self.oracle.flush()?;
        Ok(())
    }
}

/// The colour space's name as `perc-verify` (HOME-3061) reads it.
pub fn color_space_name(space: i32) -> &'static str {
    match space {
        crate::screenshot::SPACE_SCRGB => "scrgb",
        crate::screenshot::SPACE_HDR10 => "pq2020",
        _ => "srgb",
    }
}

/// The presented frame as read back, unconverted: `<frame>.bin` (its rows,
/// `row_pitch` apart) and `<frame>.json` (what they are), for
/// `perc-verify`. `pixels_blake3` is the PNG's pixel hash (`present.tsv`);
/// `blake3` is the raw bytes'.
fn write_raw(
    dir: &Path,
    frame: u64,
    raw: &crate::screenshot::Raw,
    pixels: &str,
) -> anyhow::Result<()> {
    std::fs::write(dir.join(format!("{frame:06}.bin")), &raw.bytes)?;
    std::fs::write(
        dir.join(format!("{frame:06}.json")),
        raw_json(frame, raw, pixels),
    )?;
    Ok(())
}

pub(crate) fn raw_json(frame: u64, raw: &crate::screenshot::Raw, pixels: &str) -> String {
    format!(
        "{{\"frame\": {frame}, \"resource\": \"present\", \"subresource\": 0, \"format\": {}, \"width\": {}, \"height\": {}, \"row_pitch\": {}, \"color_space\": \"{}\", \"blake3\": \"{}\", \"pixels_blake3\": \"{pixels}\"}}\n",
        raw.format,
        raw.width,
        raw.height,
        raw.row_pitch,
        color_space_name(raw.color_space),
        blake3::hash(&raw.bytes).to_hex()
    )
}

/// The bench of this process's play, and the window it times.
struct Active {
    bench: Bench,
    frames: Option<(u64, u64)>,
    repeat: u32,
    /// The frame being played (presents so far) and whether it is timed.
    frame: u64,
    open: bool,
    failed: Option<String>,
    /// The frames are the window's, set when it opens (a live capture's
    /// `LARP_REPLAY_ORACLE=window`).
    follows_window: bool,
    /// Of the window's frames, the most taken.
    window_most: Option<u64>,
    /// The frames' wall clock ([`Clock`]).
    clock: Clock,
}

/// Frames per second of a play, and each frame's wall time by where it
/// went.
#[derive(Default)]
struct Clock {
    last: Option<std::time::Instant>,
    /// Since the pass began: frames, and when the first of them began.
    frames: u64,
    since: Option<std::time::Instant>,
}

impl Clock {
    /// A present: frame `frame` of `repeat` ended, its end having spent
    /// `end`.
    fn presented(&mut self, frame: u64, repeat: u32, end: EndTimes, end_wall: Duration) {
        let now = std::time::Instant::now();
        let cpu = super::play::frame_cpu();
        if let Some(last) = self.last {
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            let wall = now - last;
            tracing::info!(
                "replay: frame {frame} repeat {repeat}: {:.1} ms; calls {:.1} ms ({} calls, longest {:.1} ms {}), title memory {:.1} ms ({:.1} MB), side events {:.1} ms, the frame's end {:.1} ms (times {:.1}, card state {:.1}, picture {:.1}), between {:.1} ms",
                ms(wall),
                ms(cpu.calls.saturating_sub(end_wall)),
                cpu.count,
                ms(cpu.longest),
                cpu.longest_name,
                ms(cpu.memory),
                cpu.memory_bytes as f64 / 1e6,
                ms(cpu.side),
                ms(end_wall),
                ms(end.timing),
                ms(end.card),
                ms(end.shot),
                ms(wall.saturating_sub(cpu.calls + cpu.memory + cpu.side)),
            );
            self.frames += 1;
        }
        self.since.get_or_insert(now);
        self.last = Some(now);
    }

    /// The frames per second since the pass began, then a new pass.
    fn pass_line(&mut self, what: &str) {
        if let (Some(since), Some(last)) = (self.since, self.last)
            && self.frames > 0
        {
            let s = (last - since).as_secs_f64();
            let n = self.frames.saturating_sub(1).max(1);
            tracing::info!(
                frames = self.frames,
                seconds = format_args!("{s:.3}"),
                "replay: {what}: {:.1} frames/s ({:.2} ms a frame)",
                n as f64 / s.max(1e-9),
                s * 1e3 / n as f64
            );
            println!(
                "replay: {what}: {} frames in {s:.3} s, {:.1} frames/s",
                self.frames,
                n as f64 / s.max(1e-9)
            );
        }
        self.frames = 0;
        self.since = None;
    }
}

/// A live capture's oracle frames (`LARP_REPLAY_ORACLE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LiveFrames {
    /// `<first>:<end>` of the run.
    Range(u64, u64),
    /// The window's frames, once it opens; with `most`, its first that many.
    Window { most: Option<u64> },
}

static ACTIVE: std::sync::Mutex<Option<Active>> = std::sync::Mutex::new(None);

fn active() -> std::sync::MutexGuard<'static, Option<Active>> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner())
}

impl Active {
    fn wanted(&self, frame: u64) -> bool {
        self.frames.is_none_or(|(a, b)| (a..b).contains(&frame))
    }

    fn begin(&mut self) {
        if self.wanted(self.frame) {
            self.bench.frame_begin(self.frame, self.repeat);
            self.open = true;
        }
    }
}

/// Opens the output in `out` for a play that times `frames` (all when
/// `None`) as repeat `repeat`, and begins frame 0. Before the player runs.
pub fn start(out: &Path, frames: Option<(u64, u64)>, repeat: u32) -> anyhow::Result<()> {
    let mut a = Active {
        bench: Bench::open(out)?,
        frames,
        repeat,
        frame: 0,
        open: false,
        failed: None,
        follows_window: false,
        window_most: None,
        clock: Clock::default(),
    };
    a.begin();
    *active() = Some(a);
    Ok(())
}

/// A live capture's golden oracle (`LARP_REPLAY_ORACLE`): the frames
/// `frames` of the run, or (`None`) the window's, from when it opens
/// ([`window_opens`]). Not timed. Frames count presents from the first
/// call into the layer, as a play counts them.
pub(crate) fn start_live(out: &Path, live: LiveFrames) -> anyhow::Result<()> {
    let (frames, window_most) = match live {
        LiveFrames::Range(a, b) => (Some((a, b)), None),
        LiveFrames::Window { most } => (None, most),
    };
    let mut bench = Bench::open(out)?;
    bench.timing_on = live_timing_asked();
    LIVE_TIMING.store(bench.timing_on, std::sync::atomic::Ordering::Relaxed);
    let mut a = Active {
        bench,
        frames: Some(frames.unwrap_or((u64::MAX, u64::MAX))),
        repeat: 0,
        frame: 0,
        open: false,
        failed: None,
        follows_window: frames.is_none(),
        window_most,
        clock: Clock::default(),
    };
    a.begin();
    *active() = Some(a);
    LIVE.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

static LIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a live capture's golden oracle runs (the present keeps the raw
/// frame for it, `crate::screenshot`).
pub(crate) fn live() -> bool {
    LIVE.load(std::sync::atomic::Ordering::Relaxed)
}

/// In a live capture: the window opened after the present that ended frame
/// `frame - 1`; with `LARP_REPLAY_ORACLE=window` the oracle takes frames
/// `frame .. frame + count`, from this one.
pub(crate) fn window_opens(frame: u64, count: u64) {
    let mut guard = active();
    let Some(a) = guard.as_mut() else { return };
    if !a.follows_window {
        return;
    }
    let count = a.window_most.map_or(count, |most| most.min(count));
    a.frames = Some((frame, frame.saturating_add(count)));
    tracing::info!(
        first = frame,
        end = frame.saturating_add(count),
        "replay capture: the golden oracle takes the window's frames"
    );
    if !a.open && a.frame == frame {
        a.begin();
    }
}

/// Whether the present now ending a frame reads the card's state (the
/// frame is one the oracle takes).
pub(crate) fn reads_at_present() -> bool {
    active().as_ref().is_some_and(|a| a.open)
}

/// A trimmed play starts at `frame` (the window's): no frame before it is
/// played; the one after it begins.
pub(crate) fn at_frame(frame: u64) {
    let mut guard = active();
    let Some(a) = guard.as_mut() else { return };
    if a.open {
        a.open = false;
        crate::screenshot::cancel(a.bench.shot.take().unwrap_or(0));
        let _ = crate::gpuprof::replay_frame_end(Duration::ZERO);
    }
    a.frame = frame;
    a.begin();
}

/// The player played a present: the frame it ended is read, the next
/// begun.
pub(crate) fn presented() {
    let mut guard = active();
    let Some(a) = guard.as_mut() else { return };
    let started = std::time::Instant::now();
    let mut spent = EndTimes::default();
    if a.open {
        a.open = false;
        if let Err(e) = a.bench.frame_end(a.frame, a.repeat) {
            a.failed.get_or_insert(format!("frame {}: {e:#}", a.frame));
        }
        spent = a.bench.spent;
    } else if let Err(e) = a.bench.read_settled() {
        // The window's last timed frame, read at the first present after it.
        a.failed.get_or_insert(format!("frame {}: {e:#}", a.frame));
    }
    if super::replaying() {
        a.clock
            .presented(a.frame, a.repeat, spent, started.elapsed());
    }
    a.frame += 1;
    a.begin();
}

/// A loop of the played window ([`super::play::Options::loops`]) begins
/// again at `frame` as repeat `repeat`: the last pass's frames per second.
pub(crate) fn pass_begins(frame: u64, repeat: u32) {
    let mut guard = active();
    let Some(a) = guard.as_mut() else { return };
    let what = if a.repeat == 0 {
        "the first pass of the loop".to_owned()
    } else {
        format!("loop pass {}", a.repeat)
    };
    a.clock.pass_line(&what);
    a.frame = frame;
    a.repeat = repeat;
    a.begin();
}

/// The window's first frame is about to play: frames per second count
/// from here.
pub(crate) fn window_begins() {
    let mut guard = active();
    let Some(a) = guard.as_mut() else { return };
    a.clock.pass_line("before the window");
}

/// After the player: ends a frame left open (no present came), writes
/// what is buffered; an error if any frame's output could not be written.
pub fn finish() -> anyhow::Result<()> {
    LIVE.store(false, std::sync::atomic::Ordering::Relaxed);
    LIVE_TIMING.store(false, std::sync::atomic::Ordering::Relaxed);
    let Some(mut a) = active().take() else {
        return Ok(());
    };
    let what = if a.repeat == 0 {
        "the play".to_owned()
    } else {
        format!("loop pass {}", a.repeat)
    };
    a.clock.pass_line(&what);
    if a.open {
        crate::screenshot::cancel(a.bench.shot.take().unwrap_or(0));
        // A frame cut short is not timed; one that settles is read below.
        if a.bench.timed {
            let _ = crate::gpuprof::replay_frame_end(Duration::ZERO);
        }
    }
    a.bench.finish()?;
    match a.failed {
        Some(e) => anyhow::bail!("replay: output not written: {e}"),
        None => Ok(()),
    }
}

/// The open PIX events of a title list, outermost first, as the pass a
/// replayed stretch is under (`crate::cardzones::list_records`): one
/// name kept for the process per distinct path.
pub(crate) fn pass_scope(open: &[String]) -> Option<&'static &'static str> {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static NAMES: Mutex<Option<HashMap<&'static str, &'static &'static str>>> = Mutex::new(None);
    if open.is_empty() {
        return None;
    }
    let path = open.join("/");
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let names = names.get_or_insert_with(HashMap::new);
    if let Some(&kept) = names.get(path.as_str()) {
        return Some(kept);
    }
    let name: &'static str = Box::leak(path.into_boxed_str());
    let kept: &'static &'static str = Box::leak(Box::new(name));
    names.insert(name, kept);
    Some(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_raw_frame_is_described_as_perc_verify_reads_it() {
        let raw = crate::screenshot::Raw {
            format: 24,
            width: 2,
            height: 1,
            row_pitch: 256,
            color_space: crate::screenshot::SPACE_HDR10,
            bytes: vec![0; 256],
        };
        let json = raw_json(7, &raw, "ab");
        assert!(json.starts_with("{\"frame\": 7, \"resource\": \"present\", \"subresource\": 0, \"format\": 24, \"width\": 2, \"height\": 1, \"row_pitch\": 256, \"color_space\": \"pq2020\", \"blake3\": \""), "{json}");
        assert!(json.ends_with("\"pixels_blake3\": \"ab\"}\n"));
        assert_eq!(color_space_name(crate::screenshot::SPACE_SCRGB), "scrgb");
        assert_eq!(color_space_name(crate::screenshot::SPACE_SDR), "srgb");
    }

    #[test]
    fn shots_are_all_none_or_frames_and_ranges() {
        assert_eq!(Shots::parse("all"), Ok(Shots::All));
        assert_eq!(Shots::parse(" none "), Ok(Shots::None));
        assert_eq!(Shots::parse(""), Ok(Shots::None));
        let s = Shots::parse("3, 10:12").unwrap();
        assert_eq!(s, Shots::Some(vec![(3, 4), (10, 12)]));
        assert!(s.takes(3) && s.takes(10) && s.takes(11));
        assert!(!s.takes(2) && !s.takes(4) && !s.takes(12));
        assert!(Shots::parse("5:5").is_err());
        assert!(Shots::parse("x").is_err());
    }

    #[test]
    fn a_pass_is_its_open_events_joined_and_kept_once() {
        assert_eq!(pass_scope(&[]), None);
        let a = pass_scope(&["Frame".into(), "Shadows".into()]).unwrap();
        assert_eq!(*a, "Frame/Shadows");
        let b = pass_scope(&["Frame".into(), "Shadows".into()]).unwrap();
        assert!(
            std::ptr::eq(*a, *b),
            "one name per path: marks tell scopes apart by address"
        );
        assert!(std::ptr::eq(a, b));
    }
}
