//! The shader warm-up a first start (or the first start after a driver or
//! translator update) shows while the title is held at its menu
//! ([`super::holding_input`]): a card at the top of the picture with the
//! share made, an estimate of the time left from the rate measured in this
//! run, and how to go on playing while the rest is made in the background.
//!
//! What is made first: the pipelines a draw asks for now, then the title's
//! compute pipelines, then the start set ([`START_FILE`]): the pipelines
//! drawn in the first minutes of the last run's world and in its last
//! minutes (a save loads where the last run ended), then the rest in the
//! order the title created them.
//!
//! `LARP_SHADER_WARMUP` (start option `shader_warmup`) chooses how long the
//! title is held:
//! - `full` (default): until every listed pipeline is made, as before;
//! - `start`: until those asked for, the compute pipelines and the start set
//!   are made; the rest is made beside the title, below its threads'
//!   priority. With no start set yet (a first run), as `full`;
//! - `off`: not held at all.
//!
//! Holding Enter, Space, A or Menu for [`SKIP_HOLD`] ends a hold in any
//! mode, and the wait of the title's loading screen for pipelines nothing
//! has asked for yet ([`super::wait_until_all_made`]).

use std::collections::{HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The start set's file, beside the other lists (`super::super::blobs::dir`).
pub(super) const START_FILE: &str = "start-pipelines.txt";

/// A start set smaller than this is not taken to cover the start: the run
/// that wrote it ended before its world drew (or it is the first run).
const START_SET_LEAST: usize = 200;

/// How long the skip keys are held to end a hold: long enough that a press
/// meant for the title's menu does not end it.
pub(super) const SKIP_HOLD: Duration = Duration::from_millis(900);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Full,
    Start,
    Off,
}

pub(super) fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("start" | "background" | "1") => Mode::Start,
        Some("off" | "none" | "0") => Mode::Off,
        _ => Mode::Full,
    }
}

/// The mode asked for (`LARP_SHADER_WARMUP`), `Start` falling back to
/// `Full` with no usable start set.
pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = parse_mode(larp_core::switch::var("LARP_SHADER_WARMUP").ok().as_deref());
        let set = start_set().len();
        let mode = if asked == Mode::Start && set < START_SET_LEAST { Mode::Full } else { asked };
        tracing::info!(?asked, ?mode, start_set = set, "pipelines: shader warm-up");
        mode
    })
}

/// The start set the last run wrote ([`START_FILE`]), read once.
pub(super) fn start_set() -> &'static HashSet<String> {
    static SET: OnceLock<HashSet<String>> = OnceLock::new();
    SET.get_or_init(|| {
        super::super::blobs::dir()
            .and_then(|dir| std::fs::read_to_string(dir.join(START_FILE)).ok())
            .map(|text| read_keys(&text))
            .unwrap_or_default()
    })
}

pub(super) fn in_start_set(key: &str) -> bool {
    start_set().contains(key)
}

fn read_keys(text: &str) -> HashSet<String> {
    text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).map(str::to_owned).collect()
}

// ---------------------------------------------------------------- skipping

static SKIPPED: AtomicBool = AtomicBool::new(false);
/// When the skip keys went down, as ms since [`epoch`] plus one; 0: up.
static SKIP_DOWN_MS: AtomicU64 = AtomicU64::new(0);

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

fn now_ms() -> u64 {
    epoch().elapsed().as_millis() as u64
}

/// The skip keys' state at an input poll, while a hold or the loading
/// screen's wait is on (`waiting`).
pub(super) fn skip_input(held: bool, waiting: bool) {
    let now = now_ms() + 1;
    if !held || !waiting {
        SKIP_DOWN_MS.store(0, Ordering::Relaxed);
        return;
    }
    let down = match SKIP_DOWN_MS.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => now,
        Err(down) => down,
    };
    if skip_due(down, now) && !SKIPPED.swap(true, Ordering::Relaxed) {
        tracing::info!("pipelines: the player chose to play now, the rest is made in the background");
    }
}

fn skip_due(down_ms: u64, now_ms: u64) -> bool {
    down_ms != 0 && now_ms.saturating_sub(down_ms) >= SKIP_HOLD.as_millis() as u64
}

/// How far the skip keys are held, 0 to 1 (for the hint's meter).
fn skip_held_share() -> f32 {
    let down = SKIP_DOWN_MS.load(Ordering::Relaxed);
    if down == 0 {
        return 0.0;
    }
    ((now_ms() + 1).saturating_sub(down) as f32 / SKIP_HOLD.as_millis() as f32).min(1.0)
}

pub(super) fn skipped() -> bool {
    SKIPPED.load(Ordering::Relaxed)
}

/// Whether what is left after the essential pipelines may be made beside
/// the title: `Start`/`Off`, or the player skipped.
pub(super) fn backlog_allowed() -> bool {
    skipped() || mode() != Mode::Full
}

// ---------------------------------------------------------------- the rate

/// What a pipeline is, for its cost: compute, mesh, vertex/pixel.
pub(super) const CLASSES: usize = 3;

/// The share an EWMA gives a new cost.
const COST_ALPHA: f64 = 0.02;
/// The window the done work's rate is measured over.
const RATE_WINDOW: Duration = Duration::from_secs(20);
/// Samples of a class before its own cost is trusted.
const LEAST_SAMPLES: u64 = 24;

struct Rates {
    /// Worker time per pipeline made, per class (EWMA), in seconds.
    cost: [f64; CLASSES],
    samples: [u64; CLASSES],
    /// Worker seconds done, as they ended.
    done: VecDeque<(Instant, f64)>,
    began: Option<Instant>,
}

static RATES: Mutex<Rates> =
    Mutex::new(Rates { cost: [0.0; CLASSES], samples: [0; CLASSES], done: VecDeque::new(), began: None });

/// A pipeline of `class` made in `took` of a worker's (or title thread's) time.
pub(super) fn note_made(class: usize, took: Duration) {
    let now = Instant::now();
    let secs = took.as_secs_f64();
    let mut r = RATES.lock().unwrap_or_else(|e| e.into_inner());
    r.began.get_or_insert(now);
    let n = r.samples[class];
    r.cost[class] = if n == 0 { secs } else { r.cost[class] + (secs - r.cost[class]) * COST_ALPHA.max(1.0 / (n + 1) as f64) };
    r.samples[class] = n + 1;
    r.done.push_back((now, secs));
    while r.done.front().is_some_and(|&(t, _)| now.duration_since(t) > RATE_WINDOW) {
        r.done.pop_front();
    }
}

/// Seconds left to make `left` pipelines per class, from the cost of each
/// class (a class with too few samples takes the mean of those with enough)
/// and the worker time done per second of the window: none before the rate
/// is known.
pub(super) fn eta_secs(
    left: [u64; CLASSES],
    cost: [f64; CLASSES],
    samples: [u64; CLASSES],
    done_secs: f64,
    window_secs: f64,
) -> Option<f64> {
    if left.iter().all(|&n| n == 0) {
        return Some(0.0);
    }
    let known: Vec<f64> = (0..CLASSES).filter(|&c| samples[c] >= LEAST_SAMPLES).map(|c| cost[c]).collect();
    if known.is_empty() || window_secs < 5.0 || done_secs <= 0.0 {
        return None;
    }
    let mean = known.iter().sum::<f64>() / known.len() as f64;
    let work: f64 =
        (0..CLASSES).map(|c| left[c] as f64 * if samples[c] >= LEAST_SAMPLES { cost[c] } else { mean }).sum();
    Some(work / (done_secs / window_secs))
}

fn eta_now(left: [u64; CLASSES]) -> Option<f64> {
    let r = RATES.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let began = r.began?;
    let window = now.duration_since(began).min(RATE_WINDOW).as_secs_f64();
    let done: f64 = r.done.iter().filter(|&&(t, _)| now.duration_since(t) <= RATE_WINDOW).map(|&(_, s)| s).sum();
    eta_secs(left, r.cost, r.samples, done, window)
}

/// The estimate shown, eased towards each new one so that it does not
/// jump: down at once by a little, up only past a fifth more.
pub(super) fn smooth(shown: Option<f64>, raw: f64) -> f64 {
    match shown {
        None => raw,
        Some(s) if raw > s * 1.2 => s + (raw - s) * 0.25,
        Some(s) if raw > s => s,
        Some(s) => s + (raw - s) * 0.15,
    }
}

/// The estimate in words: under a minute, whole minutes to 10, then fives.
pub(super) fn eta_text(secs: Option<f64>) -> String {
    use larp_core::i18n;
    match secs {
        None => i18n::text("warmup.eta.estimating").to_owned(),
        Some(s) if s < 60.0 => i18n::text("warmup.eta.under_minute").to_owned(),
        Some(s) => {
            let min = (s / 60.0).ceil() as u64;
            let min = if min > 10 { min.div_ceil(5) * 5 } else { min };
            i18n::format("warmup.eta.minutes", &[&min])
        }
    }
}

// ---------------------------------------------------------------- the card

/// What the card shows: the pipelines the wait is for (all of them, or in
/// `Start` mode the essential ones), and those made beside the title after.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Shown {
    pub(super) made: u64,
    pub(super) of: u64,
    /// Left of those waited for, per class: what the estimate is of.
    pub(super) left: [u64; CLASSES],
    /// Made in the background once the wait is over.
    pub(super) later: u64,
    pub(super) loading_cache: bool,
}

/// The card during the hold (and the loading screen's wait), each tick of
/// the progress thread: `eta` is the estimate shown, kept between calls.
pub(super) fn card(s: Shown, eta: &mut Option<f64>) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    use larp_core::i18n;
    const COLUMNS: u16 = 56;
    *eta = eta_now(s.left).map(|raw| smooth(*eta, raw));
    let pct = if s.of == 0 { 100 } else { (s.made * 100 / s.of).min(100) };
    let filled = if s.of == 0 { u16::MAX } else { (s.made.min(s.of) * u64::from(u16::MAX) / s.of) as u16 };
    let right = |text: String, tone: Tone| {
        let w = i18n::display_width(&text) as u16;
        Span { column: COLUMNS.saturating_sub(w), text, tone }
    };
    let line = |text: String, tone: Tone| Row { band: Band::Plain, spans: vec![Span { column: 0, text, tone }] };
    let title = if s.loading_cache { "warmup.title.loading" } else { "warmup.title" };
    let mut rows = vec![
        Row {
            band: Band::Head,
            spans: vec![
                Span { column: 0, text: i18n::text(title).into(), tone: Tone::Heading },
                right(format!("{pct}%"), Tone::Value),
            ],
        },
        line(i18n::text(if s.loading_cache { "warmup.why.loading" } else { "warmup.why" }).into(), Tone::Dim),
        Row { band: Band::Meter { parts: vec![(filled, [120, 170, 255])], mark: None, thick: 6 }, spans: Vec::new() },
        Row {
            band: Band::Plain,
            spans: vec![
                Span { column: 0, text: i18n::format("warmup.count", &[&group(s.made), &group(s.of)]), tone: Tone::Text },
                right(eta_text(*eta), Tone::Value),
            ],
        },
    ];
    if s.later > 0 {
        rows.push(line(i18n::format("warmup.later", &[&group(s.later)]), Tone::Dim));
    }
    rows.push(Row { band: Band::Rule, spans: Vec::new() });
    rows.push(line(i18n::text("warmup.skip").into(), Tone::Dim));
    let held = skip_held_share();
    if held > 0.0 {
        let part = (held * f32::from(u16::MAX)) as u16;
        rows.push(Row { band: Band::Meter { parts: vec![(part, [132, 204, 148])], mark: None, thick: 3 }, spans: Vec::new() });
    }
    Panel { columns: COLUMNS, rows }.fit(COLUMNS)
}

/// The one-line note in play while the rest is made: shown for a few
/// seconds after the hold ends and after a draw waited for a pipeline.
pub(super) fn note_in_play(made: u64, of: u64) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    use larp_core::i18n;
    let pct = if of == 0 { 100 } else { (made * 100 / of).min(100) };
    let text = i18n::format("warmup.in_play", &[&pct]);
    let columns = i18n::display_width(&text) as u16;
    let filled = if of == 0 { u16::MAX } else { (made.min(of) * u64::from(u16::MAX) / of) as u16 };
    Panel {
        columns,
        rows: vec![
            Row { band: Band::Plain, spans: vec![Span { column: 0, text, tone: Tone::Dim }] },
            Row { band: Band::Meter { parts: vec![(filled, [120, 170, 255])], mark: None, thick: 2 }, spans: Vec::new() },
        ],
    }
    .fit(columns)
}

/// How long the in-play note shows after the hold and after a wait.
pub(super) const NOTE_AFTER_HOLD: Duration = Duration::from_secs(8);
pub(super) const NOTE_AFTER_WAIT: Duration = Duration::from_secs(4);

/// `n` with its thousands grouped by commas.
fn group(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

// ---------------------------------------------------------- the start set

/// How long after the world's start the pipelines drawn are the start's.
const FIRST_MINUTES: Duration = Duration::from_secs(180);
/// How far back the last minutes reach.
const LAST_MINUTES: Duration = Duration::from_secs(300);
/// How often the start set is written in play.
const WRITE_EVERY: Duration = Duration::from_secs(60);

/// Starts the thread that writes the start set while the world runs: the
/// keys used from the world's start for [`FIRST_MINUTES`], and those used
/// in the last [`LAST_MINUTES`], rewritten every [`WRITE_EVERY`] (a run
/// that is killed keeps the last one written). `tick` is the pipelines'
/// use clock now, `used_since` the keys used at or after a tick.
pub(super) fn start_recorder(tick: fn() -> u64, used_since: fn(u64) -> Vec<String>) {
    let Some(dir) = super::super::blobs::dir() else { return };
    let path = dir.join(START_FILE);
    let spawned = std::thread::Builder::new().name("larp-pipelines-start-set".into()).spawn(move || {
        let world_began = tick();
        let began = Instant::now();
        let mut first: Option<HashSet<String>> = None;
        let mut marks: VecDeque<(Instant, u64)> = VecDeque::new();
        loop {
            std::thread::sleep(WRITE_EVERY);
            let now = Instant::now();
            marks.push_back((now, tick()));
            while marks.len() > 1 && marks.get(1).is_some_and(|&(t, _)| now.duration_since(t) >= LAST_MINUTES) {
                marks.pop_front();
            }
            if first.is_none() && now.duration_since(began) >= FIRST_MINUTES {
                first = Some(used_since(world_began).into_iter().collect());
            }
            let recent_from = if now.duration_since(began) < LAST_MINUTES { world_began } else { marks.front().map_or(world_began, |m| m.1) };
            let mut keys: HashSet<String> = used_since(recent_from).into_iter().collect();
            if let Some(first) = &first {
                keys.extend(first.iter().cloned());
            }
            if let Err(e) = write_keys(&path, &keys) {
                tracing::warn!(error = %e, "pipelines: the start set was not written");
                return;
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread for the start set");
    }
}

/// Writes `keys` sorted to `path` by way of a file beside it, so that a
/// kill never leaves half a set.
pub(super) fn write_keys(path: &Path, keys: &HashSet<String>) -> std::io::Result<()> {
    let mut sorted: Vec<&String> = keys.iter().collect();
    sorted.sort();
    let mut text = String::with_capacity(sorted.len() * 33);
    for k in sorted {
        text.push_str(k);
        text.push('\n');
    }
    let part = path.with_extension("txt.part");
    std::fs::write(&part, text)?;
    std::fs::rename(&part, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_parse_and_default_to_full() {
        assert_eq!(parse_mode(None), Mode::Full);
        assert_eq!(parse_mode(Some("")), Mode::Full);
        assert_eq!(parse_mode(Some(" Start ")), Mode::Start);
        assert_eq!(parse_mode(Some("off")), Mode::Off);
        assert_eq!(parse_mode(Some("full")), Mode::Full);
    }

    #[test]
    fn skip_needs_the_keys_held_long_enough() {
        assert!(!skip_due(0, 10_000));
        assert!(!skip_due(1_000, 1_000 + SKIP_HOLD.as_millis() as u64 - 1));
        assert!(skip_due(1_000, 1_000 + SKIP_HOLD.as_millis() as u64));
    }

    #[test]
    fn eta_weighs_each_class_by_its_cost_and_the_measured_rate() {
        // 4 workers' worth of work done per second over 20 s; compute 0.8 s,
        // mesh 0.2 s, vertex/pixel 0.05 s each.
        let cost = [0.8, 0.2, 0.05];
        let samples = [100, 100, 100];
        let eta = eta_secs([100, 1000, 10_000], cost, samples, 80.0, 20.0).unwrap();
        assert!((eta - (80.0 + 200.0 + 500.0) / 4.0).abs() < 1e-9);
        // Nothing left: done.
        assert_eq!(eta_secs([0; CLASSES], cost, samples, 0.0, 0.0), Some(0.0));
        // No rate yet, or no class known: no estimate.
        assert_eq!(eta_secs([1, 1, 1], cost, samples, 80.0, 2.0), None);
        assert_eq!(eta_secs([1, 1, 1], cost, [0, 3, 0], 80.0, 20.0), None);
        // A class with too few samples takes the known classes' mean.
        let eta = eta_secs([10, 0, 0], cost, [0, 100, 100], 20.0, 20.0).unwrap();
        assert!((eta - 10.0 * 0.125).abs() < 1e-9);
    }

    #[test]
    fn the_shown_estimate_eases_and_does_not_creep_up() {
        assert_eq!(smooth(None, 300.0), 300.0);
        assert_eq!(smooth(Some(300.0), 330.0), 300.0);
        assert!(smooth(Some(300.0), 600.0) > 300.0);
        assert!(smooth(Some(300.0), 200.0) < 300.0);
    }

    #[test]
    fn thousands_are_grouped() {
        assert_eq!(group(0), "0");
        assert_eq!(group(999), "999");
        assert_eq!(group(89_130), "89,130");
        assert_eq!(group(1_234_567), "1,234,567");
    }

    #[test]
    fn the_start_set_round_trips_through_its_file() {
        let dir = std::env::temp_dir().join(format!("larp-warmup-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(START_FILE);
        let keys: HashSet<String> = ["b", "a", "c"].iter().map(|s| s.to_string()).collect();
        write_keys(&path, &keys).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text, "a\nb\nc\n");
        assert_eq!(read_keys(&text), keys);
        assert!(!path.with_extension("txt.part").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
