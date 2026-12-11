//! The built-in benchmark's measurement and its results screen.
//!
//! `larp_hle`'s benchmark run (the F10 menu's "Run benchmark", or
//! `LARP_BENCHMARK=<route>` at the start) flies one of the fixed routes and
//! calls [`begin`] once the warm-up is over and [`finish`] at the end of the
//! measured stretch. In between, each of the title's frames at the host's
//! present gives one [`Sample`] ([`frame`]): the time from the present
//! before, and from the counters the present fills anyway
//! (`crate::gpuprof::retro`'s record) the CPU's preparing, its waits for the
//! card, the title's own sleeps, and how long the card had nothing of ours
//! to run (`crate::host`'s card clock). Not recording, a present reads one
//! flag here.
//!
//! [`finish`] sums the run up ([`summarize`]): the average rate (frames
//! over time), the 1 % and 0.1 % lows (the mean time of the slowest
//! hundredth and thousandth of the frames, as the performance panel counts
//! them), and what held each frame back ([`Bound`]). It writes a JSON and a
//! CSV (`benchmarks/` beside the log), logs a `bench result:` line and shows
//! the results screen ([`panel`]) in the middle of the output until
//! [`close`].

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::overlay::perf::figures;
use crate::overlay::{self, Band, Panel, Row, Span, Tone};

/// The JSON's schema name.
pub const SCHEMA: &str = "larp-bench-1";

/// What a run is of, given by the benchmark run at [`begin`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Meta {
    /// The route's name (`downtown`) and its description.
    pub route: String,
    pub about: String,
    /// Seconds of the flight left out before the measurement.
    pub warmup_s: f32,
    /// Seconds measured, as asked.
    pub measure_s: f32,
    /// `LARP_BENCH_SEED`, if set.
    pub seed: Option<u64>,
    /// The run started with the game (`LARP_BENCHMARK`), not from the menu
    /// mid-session: the world's state before it is the same on every run.
    pub from_start: bool,
    /// The settings in force, as the F10 menu names them: label and value.
    pub settings: Vec<(String, String)>,
}

/// One of the title's frames while recording, in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Sample {
    /// From the start of the measurement to this frame's present.
    pub at_ms: f32,
    /// From the present before to this one.
    pub frame_ms: f32,
    /// The CPU preparing submissions (title memory copies, detiling).
    pub prep_ms: f32,
    /// The submitting thread waiting for the card: our settles and
    /// synchronous submissions, and the title's own fence waits.
    pub wait_ms: f32,
    /// The title's `Sleep` calls on its submitting thread (a frame limiter).
    pub sleep_ms: f32,
    /// The card had nothing of ours to run.
    pub idle_ms: f32,
    pub draws: u32,
    /// Host pipelines being made at the present.
    pub compiling: u32,
}

/// What held a frame back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    /// The card was busy for at least [`GPU_BUSY`] of the frame.
    Gpu,
    /// The card stood idle longer than that, waiting for work: the title's
    /// CPU side or ours.
    Cpu,
    /// The title slept at least [`CAP_SLEEP`] of the frame: a frame limiter.
    Cap,
}

impl Bound {
    pub fn name(self) -> &'static str {
        match self {
            Bound::Gpu => "gpu",
            Bound::Cpu => "cpu",
            Bound::Cap => "cap",
        }
    }
}

/// The least share of a frame the card is busy for it to count as
/// GPU-bound.
pub const GPU_BUSY: f32 = 0.9;
/// The least share of a frame the title sleeps for it to count as capped.
pub const CAP_SLEEP: f32 = 0.2;

/// What held `s` back.
pub fn bound(s: &Sample) -> Bound {
    let frame = s.frame_ms.max(0.001);
    if s.sleep_ms >= CAP_SLEEP * frame {
        Bound::Cap
    } else if s.idle_ms <= (1.0 - GPU_BUSY) * frame {
        Bound::Gpu
    } else {
        Bound::Cpu
    }
}

/// A run summed up.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Summary {
    pub frames: usize,
    pub seconds: f32,
    pub avg_fps: f32,
    pub low1_fps: f32,
    pub low01_fps: f32,
    pub mean_ms: f32,
    pub median_ms: f32,
    pub p99_ms: f32,
    pub longest_ms: f32,
    /// Frames longer than [`HITCH_TIMES`] the median and [`HITCH_LEAST_MS`].
    pub hitches: usize,
    /// Shares of the frames, in percent, by what held them back.
    pub gpu_pct: f32,
    pub cpu_pct: f32,
    pub cap_pct: f32,
    /// The card's busy share over the whole run, in percent.
    pub card_busy_pct: f32,
    /// Means per frame.
    pub prep_ms: f32,
    pub wait_ms: f32,
    pub draws: f32,
    /// Frames presented while host pipelines were being made.
    pub compiling_frames: usize,
    /// The rate of each whole [`WINDOW_S`] of the run (frames that ended
    /// in it): its 5th and 25th percentiles and median, as a play log's
    /// frame-rate lines (one each five seconds) count them.
    pub fps_5s_p5: f32,
    pub fps_5s_p25: f32,
    pub fps_5s_median: f32,
    /// Draws a frame: median, 86th percentile, and the share of frames
    /// over [`HEAVY_DRAWS`] (percent).
    pub draws_median: f32,
    pub draws_p86: f32,
    pub heavy_pct: f32,
}

/// Draws a frame from which a frame counts as heavy (the heaviest seventh
/// of one long play session had more).
pub const HEAVY_DRAWS: u32 = 7_500;

/// The value at `share` (0 to 1) of `sorted` (nearest rank).
fn at_share(sorted: &[f32], share: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f32 * share).round() as usize]
}

/// The windows the rate's percentiles are over: the play log's frame-rate
/// line's, so a run and a session compare like for like.
pub const WINDOW_S: f32 = 5.0;

/// Each whole window's rate ([`WINDOW_S`]): frames whose present fell in it.
pub fn window_fps(samples: &[Sample]) -> Vec<f32> {
    per_window_fps(samples, WINDOW_S)
}

/// Each whole `window_s`' rate: frames whose present fell in it.
pub fn per_window_fps(samples: &[Sample], window_s: f32) -> Vec<f32> {
    let w = window_s * 1000.0;
    let Some(start) = samples.first().map(|s| s.at_ms - s.frame_ms) else { return Vec::new() };
    let mut counts: Vec<u32> = Vec::new();
    for s in samples {
        // A present at a second's end counts in that second.
        let i = ((s.at_ms - start - 1e-3) / w).floor().max(0.0) as usize;
        if counts.len() <= i {
            counts.resize(i + 1, 0);
        }
        counts[i] += 1;
    }
    let whole = ((samples.last().map_or(0.0, |s| s.at_ms) - start) / w).floor() as usize;
    counts.truncate(whole);
    counts.into_iter().map(|c| c as f32 / window_s).collect()
}

/// A hitch is a frame this many times the median, and at least
/// [`HITCH_LEAST_MS`].
pub const HITCH_TIMES: f32 = 2.5;
pub const HITCH_LEAST_MS: f32 = 25.0;

/// `samples` summed up; none under [`figures::LOWS_LEAST`] frames.
pub fn summarize(samples: &[Sample]) -> Option<Summary> {
    let mut times: Vec<f32> = samples.iter().map(|s| s.frame_ms).collect();
    let stats = figures::frame_stats(&mut times)?;
    let n = samples.len();
    let total: f32 = samples.iter().map(|s| s.frame_ms).sum();
    let mut sorted: Vec<f32> = samples.iter().map(|s| s.frame_ms).collect();
    sorted.sort_unstable_by(f32::total_cmp);
    let median = sorted[n / 2];
    let hitch = (median * HITCH_TIMES).max(HITCH_LEAST_MS);
    let mut by = [0usize; 3];
    for s in samples {
        by[bound(s) as usize] += 1;
    }
    let pct = |k: usize| 100.0 * k as f32 / n as f32;
    let mean = |f: fn(&Sample) -> f32| samples.iter().map(f).sum::<f32>() / n as f32;
    let idle: f32 = samples.iter().map(|s| s.idle_ms.min(s.frame_ms)).sum();
    let fps = |ms: f32| 1000.0 / ms.max(0.001);
    let mut seconds = window_fps(samples);
    seconds.sort_unstable_by(f32::total_cmp);
    let mut draws: Vec<f32> = samples.iter().map(|s| s.draws as f32).collect();
    draws.sort_unstable_by(f32::total_cmp);
    Some(Summary {
        frames: n,
        seconds: total / 1000.0,
        avg_fps: fps(total / n as f32),
        low1_fps: fps(stats.low1),
        low01_fps: fps(stats.low01),
        mean_ms: stats.mean,
        median_ms: median,
        p99_ms: stats.p99,
        longest_ms: stats.longest,
        hitches: samples.iter().filter(|s| s.frame_ms > hitch).count(),
        gpu_pct: pct(by[Bound::Gpu as usize]),
        cpu_pct: pct(by[Bound::Cpu as usize]),
        cap_pct: pct(by[Bound::Cap as usize]),
        card_busy_pct: (100.0 * (1.0 - idle / total.max(0.001))).clamp(0.0, 100.0),
        prep_ms: mean(|s| s.prep_ms),
        wait_ms: mean(|s| s.wait_ms),
        draws: mean(|s| s.draws as f32),
        compiling_frames: samples.iter().filter(|s| s.compiling > 0).count(),
        fps_5s_p5: at_share(&seconds, 0.05),
        fps_5s_p25: at_share(&seconds, 0.25),
        fps_5s_median: at_share(&seconds, 0.5),
        draws_median: at_share(&draws, 0.5),
        draws_p86: at_share(&draws, 0.86),
        heavy_pct: pct(samples.iter().filter(|s| s.draws > HEAVY_DRAWS).count()),
    })
}

// ----------------------------------------------------------------------------
// Recording

struct Run {
    meta: Meta,
    began: Instant,
    began_wall: SystemTime,
    /// The card's idle total at the last frame (`crate::host`).
    idle_at: u64,
    samples: Vec<Sample>,
}

static RECORDING: AtomicBool = AtomicBool::new(false);
static RUN: Mutex<Option<Run>> = Mutex::new(None);
/// The results screen shows.
static SHOWING: AtomicBool = AtomicBool::new(false);

fn run() -> std::sync::MutexGuard<'static, Option<Run>> {
    RUN.lock().unwrap_or_else(|e| e.into_inner())
}

/// The folder the runs are written to: `benchmarks` beside the log.
pub fn folder() -> PathBuf {
    crate::gpuprof::folder().join("benchmarks")
}

/// Whether a run is being recorded (one load: read at every present).
#[inline(always)]
pub fn recording() -> bool {
    RECORDING.load(Relaxed)
}

/// Starts recording a run of `meta` from the next present on, in place of
/// one under way.
pub fn begin(meta: Meta) {
    let capacity = (meta.measure_s.max(1.0) * 240.0) as usize;
    *run() = Some(Run {
        meta,
        began: Instant::now(),
        began_wall: SystemTime::now(),
        idle_at: crate::host::card_idle_total_us(),
        samples: Vec::with_capacity(capacity.min(1 << 20)),
    });
    RECORDING.store(true, Relaxed);
}

/// A frame's record at its present, while recording.
pub(crate) fn frame(r: &crate::gpuprof::retro::Record) {
    let mut held = run();
    let Some(run) = held.as_mut() else { return };
    let idle = crate::host::card_idle_total_us();
    let idle_us = idle.saturating_sub(run.idle_at);
    run.idle_at = idle;
    let ms = |us: u32| us as f32 / 1000.0;
    run.samples.push(Sample {
        at_ms: run.began.elapsed().as_secs_f32() * 1000.0,
        frame_ms: ms(r.total_us),
        prep_ms: ms(r.prep_us),
        wait_ms: ms(r.wait_us.saturating_add(r.title_wait_us)),
        sleep_ms: ms(r.title_sleep_us),
        idle_ms: idle_us as f32 / 1000.0,
        draws: r.draws,
        compiling: crate::pipeline::making().min(u64::from(u32::MAX)) as u32,
    });
}

/// Drops the run under way, recording nothing.
pub fn cancel() {
    RECORDING.store(false, Relaxed);
    *run() = None;
}

/// What a finished run gave: its summary and where it was written.
#[derive(Debug, Clone)]
pub struct Finished {
    pub summary: Option<Summary>,
    pub json: Option<PathBuf>,
}

/// Ends the run under way: sums it up, writes it, logs it and shows the
/// results screen. Writing and drawing happen on a thread of their own.
pub fn finish() {
    RECORDING.store(false, Relaxed);
    let Some(run) = run().take() else { return };
    let output = crate::dlss::answering().map(|(name, sizes)| {
        let preset = crate::rr::preset_name(crate::rr::preset());
        figures::upscaler(name, crate::rr::last_took_rr(), &preset, sizes)
    });
    let generation = generation();
    let _ = std::thread::Builder::new().name("larp benchmark results".into()).spawn(move || {
        let done = report(run, output, generation);
        if let Some(s) = &done.summary {
            tracing::info!(
                "bench result: avg {:.1} fps, 1% low {:.1}, 0.1% low {:.1}, frames {}, {:.1} s, GPU-bound {:.0}%, CPU-bound {:.0}%, capped {:.0}%, card busy {:.0}%, hitches {}, 5-s window fps median {:.1} p25 {:.1} p5 {:.1}, draws median {:.0} p86 {:.0}, over {} draws {:.0}%, written {}",
                s.avg_fps,
                s.low1_fps,
                s.low01_fps,
                s.frames,
                s.seconds,
                s.gpu_pct,
                s.cpu_pct,
                s.cap_pct,
                s.card_busy_pct,
                s.hitches,
                s.fps_5s_median,
                s.fps_5s_p25,
                s.fps_5s_p5,
                s.draws_median,
                s.draws_p86,
                HEAVY_DRAWS,
                s.heavy_pct,
                done.json.as_deref().map_or_else(|| "nothing".to_owned(), |p| p.display().to_string()),
            );
        }
    });
}

/// Frame generation as the results name it.
fn generation() -> String {
    let each = crate::dlssfg::generated_each();
    if each > 0 {
        let name = crate::dlssfg::running().map_or("FG", |g| g.name());
        return format!("{name} {}x", each + 1);
    }
    match crate::slfg::generating() {
        crate::slfg::Generating::Off => "off".to_owned(),
        crate::slfg::Generating::Paused => "DLSS FG (paused)".to_owned(),
        crate::slfg::Generating::On => format!("DLSS FG {}x", crate::slfg::shown_per_frame()),
    }
}

/// The status line's toast at the top (its number, 0: none) and its text.
static STATUS: Mutex<(u64, String)> = Mutex::new((0, String::new()));

/// A line at the top of the output while a run gets ready (`None` takes
/// it away). Not shown while the measurement runs (it would be in the
/// frames measured), nor over the pipelines' progress.
pub fn status(text: Option<&str>) {
    let mut held = STATUS.lock().unwrap_or_else(|e| e.into_inner());
    match text {
        Some(text) if held.0 != 0 && held.1 == text => {}
        Some(text) => {
            if held.0 != 0 {
                overlay::hide_top_if(held.0);
            }
            *held = (overlay::toast_at_top(text).unwrap_or(0), text.to_owned());
        }
        None => {
            if held.0 != 0 {
                overlay::hide_top_if(held.0);
            }
            *held = (0, String::new());
        }
    }
}

/// Whether the results screen shows.
pub fn showing() -> bool {
    SHOWING.load(Relaxed)
}

/// Shows a note in place of the results (a run that could not finish).
pub fn show_note(title: &str, text: &str) {
    let mut rows = vec![head(title, ""), rule()];
    for line in wrap(text, (COLUMNS - 4) as usize) {
        rows.push(plain(vec![span(2, line, Tone::Text)]));
    }
    rows.push(rule());
    rows.push(plain(vec![span(2, t("bench.results.close"), Tone::Dim)]));
    overlay::show(Panel { columns: COLUMNS, rows }.fit(COLUMNS));
    SHOWING.store(true, Relaxed);
}

/// Takes the results screen away.
pub fn close() {
    if SHOWING.swap(false, Relaxed) {
        overlay::hide();
    }
}

// ----------------------------------------------------------------------------
// Writing

/// The previous run of a route, as `last-<route>.txt` keeps it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Previous {
    pub when: String,
    pub avg_fps: f32,
    pub low1_fps: f32,
    pub low01_fps: f32,
    /// A hash of the settings it ran with.
    pub settings: u64,
}

fn settings_hash(meta: &Meta, output: &Option<(String, Option<String>)>, generation: &str) -> u64 {
    // FNV-1a: stable across builds (std's hasher is not).
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |s: &str| {
        for b in s.bytes().chain(std::iter::once(0)) {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    for (k, v) in &meta.settings {
        eat(k);
        eat(v);
    }
    if let Some((name, size)) = output {
        eat(name);
        eat(size.as_deref().unwrap_or(""));
    }
    eat(generation);
    h
}

fn previous_text(p: &Previous) -> String {
    format!(
        "when = {}\navg_fps = {:.3}\nlow1_fps = {:.3}\nlow01_fps = {:.3}\nsettings = {:016x}\n",
        p.when, p.avg_fps, p.low1_fps, p.low01_fps, p.settings
    )
}

/// `last-<route>.txt` read back.
pub fn parse_previous(text: &str) -> Option<Previous> {
    let mut p = Previous::default();
    let mut seen = 0;
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else { continue };
        let v = v.trim();
        match k.trim() {
            "when" => p.when = v.to_owned(),
            "avg_fps" => p.avg_fps = v.parse().ok()?,
            "low1_fps" => p.low1_fps = v.parse().ok()?,
            "low01_fps" => p.low01_fps = v.parse().ok()?,
            "settings" => p.settings = u64::from_str_radix(v, 16).ok()?,
            _ => continue,
        }
        seen += 1;
    }
    (seen == 5).then_some(p)
}

/// The UTC date and time of `t`: `2026-12-10T21:04:05Z`, and a form for a
/// file name, `20261210-210405`.
pub fn utc(t: SystemTime) -> (String, String) {
    let secs = t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    let (hh, mm, ss) = (rem / 3600, rem / 60 % 60, rem % 60);
    (
        format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z"),
        format!("{y:04}{m:02}{d:02}-{hh:02}{mm:02}{ss:02}"),
    )
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn num(v: f32) -> String {
    if v.is_finite() { format!("{v:.3}") } else { "null".to_owned() }
}

/// The run as JSON ([`SCHEMA`]).
pub fn json(
    meta: &Meta,
    started: &str,
    s: Option<&Summary>,
    output: &Option<(String, Option<String>)>,
    generation: &str,
    settings_hash: u64,
    previous: Option<&Previous>,
) -> String {
    let mut o = String::new();
    o.push_str("{\n");
    o.push_str(&format!("  \"schema\": {},\n", json_str(SCHEMA)));
    o.push_str(&format!("  \"started_utc\": {},\n", json_str(started)));
    o.push_str(&format!("  \"larp_version\": {},\n", json_str(env!("CARGO_PKG_VERSION"))));
    o.push_str(&format!("  \"route\": {},\n", json_str(&meta.route)));
    o.push_str(&format!("  \"about\": {},\n", json_str(&meta.about)));
    o.push_str(&format!("  \"warmup_s\": {},\n", num(meta.warmup_s)));
    o.push_str(&format!("  \"measure_s\": {},\n", num(meta.measure_s)));
    o.push_str(&format!(
        "  \"seed\": {},\n",
        meta.seed.map_or_else(|| "null".to_owned(), |v| v.to_string())
    ));
    o.push_str(&format!("  \"from_start\": {},\n", meta.from_start));
    o.push_str(&format!(
        "  \"upscaler\": {},\n",
        output.as_ref().map_or_else(|| "null".to_owned(), |(n, _)| json_str(n))
    ));
    o.push_str(&format!(
        "  \"render_size\": {},\n",
        output.as_ref().and_then(|(_, s)| s.as_deref()).map_or_else(|| "null".to_owned(), json_str)
    ));
    o.push_str(&format!("  \"frame_generation\": {},\n", json_str(generation)));
    o.push_str(&format!("  \"settings_hash\": \"{settings_hash:016x}\",\n"));
    o.push_str("  \"settings\": {");
    for (i, (k, v)) in meta.settings.iter().enumerate() {
        o.push_str(if i == 0 { "\n" } else { ",\n" });
        o.push_str(&format!("    {}: {}", json_str(k), json_str(v)));
    }
    o.push_str(if meta.settings.is_empty() { "},\n" } else { "\n  },\n" });
    o.push_str(&format!(
        "  \"classification\": {{\"gpu_busy_share\": {GPU_BUSY}, \"cap_sleep_share\": {CAP_SLEEP}, \"hitch_times_median\": {HITCH_TIMES}, \"hitch_least_ms\": {HITCH_LEAST_MS}, \"lows\": \"mean frame time of the slowest 1% / 0.1% of frames\"}},\n"
    ));
    match s {
        Some(s) => {
            o.push_str("  \"summary\": {\n");
            let fields: [(&str, String); 25] = [
                ("frames", s.frames.to_string()),
                ("seconds", num(s.seconds)),
                ("avg_fps", num(s.avg_fps)),
                ("low1_fps", num(s.low1_fps)),
                ("low01_fps", num(s.low01_fps)),
                ("mean_ms", num(s.mean_ms)),
                ("median_ms", num(s.median_ms)),
                ("p99_ms", num(s.p99_ms)),
                ("longest_ms", num(s.longest_ms)),
                ("hitches", s.hitches.to_string()),
                ("gpu_bound_pct", num(s.gpu_pct)),
                ("cpu_bound_pct", num(s.cpu_pct)),
                ("capped_pct", num(s.cap_pct)),
                ("card_busy_pct", num(s.card_busy_pct)),
                ("cpu_prep_ms", num(s.prep_ms)),
                ("cpu_wait_for_gpu_ms", num(s.wait_ms)),
                ("draws_per_frame", num(s.draws)),
                ("compiling_frames", s.compiling_frames.to_string()),
                ("fps_5s_p5", num(s.fps_5s_p5)),
                ("fps_5s_p25", num(s.fps_5s_p25)),
                ("fps_5s_median", num(s.fps_5s_median)),
                ("draws_median", num(s.draws_median)),
                ("draws_p86", num(s.draws_p86)),
                ("heavy_frames_pct", num(s.heavy_pct)),
                ("valid", "true".to_owned()),
            ];
            for (i, (k, v)) in fields.iter().enumerate() {
                o.push_str(&format!("    \"{k}\": {v}{}\n", if i + 1 < fields.len() { "," } else { "" }));
            }
            o.push_str("  },\n");
        }
        None => o.push_str("  \"summary\": null,\n"),
    }
    match previous {
        Some(p) => o.push_str(&format!(
            "  \"previous\": {{\"started_utc\": {}, \"avg_fps\": {}, \"low1_fps\": {}, \"low01_fps\": {}, \"same_settings\": {}}}\n",
            json_str(&p.when),
            num(p.avg_fps),
            num(p.low1_fps),
            num(p.low01_fps),
            p.settings == settings_hash
        )),
        None => o.push_str("  \"previous\": null\n"),
    }
    o.push_str("}\n");
    o
}

/// The run's frames as CSV, one row a frame.
pub fn csv(samples: &[Sample]) -> String {
    let mut o = String::with_capacity(samples.len() * 64 + 128);
    o.push_str("frame,at_ms,frame_ms,cpu_prep_ms,cpu_wait_for_gpu_ms,title_sleep_ms,card_idle_ms,bound,draws,pipelines_compiling\n");
    for (i, s) in samples.iter().enumerate() {
        o.push_str(&format!(
            "{i},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{}\n",
            s.at_ms,
            s.frame_ms,
            s.prep_ms,
            s.wait_ms,
            s.sleep_ms,
            s.idle_ms,
            bound(s).name(),
            s.draws,
            s.compiling
        ));
    }
    o
}

/// A route's name as a file name takes it.
fn file_safe(name: &str) -> String {
    name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect()
}

fn report(run: Run, output: Option<(String, Option<String>)>, generation: String) -> Finished {
    let summary = summarize(&run.samples);
    let (started, stamp) = utc(run.began_wall);
    let hash = settings_hash(&run.meta, &output, &generation);
    let dir = folder();
    let route = file_safe(&run.meta.route);
    let last_path = dir.join(format!("last-{route}.txt"));
    let previous = std::fs::read_to_string(&last_path).ok().and_then(|t| parse_previous(&t));
    let json_text = json(&run.meta, &started, summary.as_ref(), &output, &generation, hash, previous.as_ref());
    let stem = format!("bench-{route}-{stamp}");
    let written = write_files(&dir, &stem, &json_text, &csv(&run.samples));
    if let (Some(s), Some(_)) = (&summary, &written) {
        let now = Previous {
            when: started.clone(),
            avg_fps: s.avg_fps,
            low1_fps: s.low1_fps,
            low01_fps: s.low01_fps,
            settings: hash,
        };
        let _ = std::fs::write(&last_path, previous_text(&now));
    }
    let shown = Results {
        meta: &run.meta,
        summary: summary.as_ref(),
        samples: &run.samples,
        output: &output,
        generation: &generation,
        previous: previous.as_ref().map(|p| (p, p.settings == hash)),
        saved: written.as_ref().map(|p| p.file_name().unwrap_or_default().to_string_lossy().into_owned()),
    };
    overlay::show(panel(&shown));
    SHOWING.store(true, Relaxed);
    Finished { summary, json: written }
}

/// Writes `<stem>.json` and `<stem>.csv` into `dir`: the JSON's path.
fn write_files(dir: &Path, stem: &str, json_text: &str, csv_text: &str) -> Option<PathBuf> {
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!(dir = %dir.display(), error = %e, "bench result: folder not made");
        return None;
    }
    let json_path = dir.join(format!("{stem}.json"));
    let csv_path = dir.join(format!("{stem}.csv"));
    for (path, text) in [(&json_path, json_text), (&csv_path, csv_text)] {
        if let Err(e) = std::fs::write(path, text) {
            tracing::warn!(path = %path.display(), error = %e, "bench result: not written");
            return None;
        }
    }
    Some(json_path)
}

// ----------------------------------------------------------------------------
// The results screen

/// The screen's width in characters with English labels.
const COLUMNS: u16 = 64;
/// Rows of bars the frame-time graph is drawn in (each `Band::Bars`, two
/// text rows high): its height.
pub const GRAPH_ROWS: usize = 4;
/// Bars of the graph: one each three pixels of the panel's width (a
/// column is twelve).
fn graph_bars(columns: u16) -> usize {
    usize::from(columns) * 4
}

const GREEN: [u8; 3] = [110, 200, 120];
const AMBER: [u8; 3] = [235, 175, 70];
const RED: [u8; 3] = [230, 90, 80];
const BLUE: [u8; 3] = [110, 160, 235];

/// What the results screen shows.
pub struct Results<'a> {
    pub meta: &'a Meta,
    pub summary: Option<&'a Summary>,
    pub samples: &'a [Sample],
    pub output: &'a Option<(String, Option<String>)>,
    pub generation: &'a str,
    /// The route's previous run, and whether its settings were the same.
    pub previous: Option<(&'a Previous, bool)>,
    /// The JSON's file name, once written.
    pub saved: Option<String>,
}

/// The graph's scale: the frame time its top stands for, a round number
/// over the slowest bucket and at least twice the median (spikes past it
/// are cut, and red).
pub fn graph_top(median_ms: f32, slowest_ms: f32) -> f32 {
    let want = slowest_ms.min(median_ms * 4.0).max(median_ms * 2.0).max(1.0);
    for top in [5.0, 10.0, 16.7, 20.0, 25.0, 33.3, 40.0, 50.0, 66.7, 100.0, 150.0, 200.0, 300.0, 500.0] {
        if want <= top {
            return top;
        }
    }
    1000.0
}

/// The frame times as `buckets` bars over the run's time: each the slowest
/// frame of its stretch (spikes stay seen), in milliseconds.
pub fn buckets(samples: &[Sample], buckets: usize) -> Vec<f32> {
    let Some(end) = samples.last().map(|s| s.at_ms) else { return Vec::new() };
    let start = samples.first().map_or(0.0, |s| s.at_ms);
    let span = (end - start).max(0.001);
    let mut out = vec![f32::NAN; buckets.max(1)];
    for s in samples {
        let i = (((s.at_ms - start) / span) * buckets as f32) as usize;
        let b = &mut out[i.min(buckets - 1)];
        *b = if b.is_nan() { s.frame_ms } else { b.max(s.frame_ms) };
    }
    // A stretch without a frame (a long one ended past it) shows the frame
    // that spans it.
    let mut carry = 0.0;
    for b in out.iter_mut().rev() {
        if b.is_nan() {
            *b = carry;
        } else {
            carry = *b;
        }
    }
    out
}

/// The graph's rows, top to bottom: each bar's height split over
/// [`GRAPH_ROWS`] rows of bars.
pub fn graph_rows(bars: &[f32], top_ms: f32, median_ms: f32) -> Vec<Vec<(u8, Tone)>> {
    let rows = GRAPH_ROWS;
    let mut out = vec![Vec::with_capacity(bars.len()); rows];
    for &ms in bars {
        let tone = if ms > top_ms {
            Tone::Rgb(RED)
        } else if ms > (median_ms * HITCH_TIMES).max(HITCH_LEAST_MS) {
            Tone::Rgb(AMBER)
        } else {
            Tone::Rgb(GREEN)
        };
        let height = (ms / top_ms).clamp(0.0, 1.0) * (rows * 255) as f32;
        for (r, row) in out.iter_mut().enumerate() {
            // Row `r` from the top holds the part of the bar above `below`.
            let below = ((rows - 1 - r) * 255) as f32;
            row.push(((height - below).clamp(0.0, 255.0).round() as u8, tone));
        }
    }
    out
}

fn t(key: &str) -> &str {
    larp_core::i18n::text(key)
}

fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
    Span { column, text: text.into(), tone }
}

fn right(text: impl Into<String>, tone: Tone) -> Span {
    let text = text.into();
    let w = larp_core::i18n::display_width(&text) as u16;
    Span { column: COLUMNS.saturating_sub(w), text, tone }
}

fn plain(spans: Vec<Span>) -> Row {
    Row { band: Band::Plain, spans }
}

fn rule() -> Row {
    Row { band: Band::Rule, spans: Vec::new() }
}

fn head(title: &str, side: &str) -> Row {
    let mut spans = vec![span(1, title, Tone::Heading)];
    if !side.is_empty() {
        spans.push(right(side, Tone::Dim));
    }
    Row { band: Band::Title, spans }
}

fn line(label: &str, value: impl Into<String>, tone: Tone) -> Row {
    plain(vec![span(2, label, Tone::Text), right(value, tone)])
}

fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for word in text.split_whitespace() {
        if !cur.is_empty() && larp_core::i18n::display_width(&cur) + 1 + larp_core::i18n::display_width(word) > width {
            out.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(word);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn fps_and_ms(fps: f32) -> String {
    format!("{fps:.0} fps  ({:.1} ms)", 1000.0 / fps.max(0.001))
}

fn delta(now: f32, then: f32) -> String {
    let d = 100.0 * (now - then) / then.max(0.001);
    format!("{d:+.1}%")
}

/// The results screen.
pub fn panel(r: &Results<'_>) -> Panel {
    let mut rows = vec![head(t("bench.results.title"), &r.meta.route)];
    for l in wrap(&r.meta.about, (COLUMNS - 4) as usize).into_iter().take(2) {
        rows.push(plain(vec![span(2, l, Tone::Dim)]));
    }
    rows.push(rule());
    let Some(s) = r.summary else {
        rows.push(plain(vec![span(2, t("bench.results.too_short"), Tone::Text)]));
        rows.push(rule());
        rows.push(plain(vec![span(2, t("bench.results.close"), Tone::Dim)]));
        return Panel { columns: COLUMNS, rows }.fit(COLUMNS);
    };
    rows.push(Row {
        band: Band::Head,
        spans: vec![
            span(2, format!("{:.0}", s.avg_fps), Tone::Value),
            span(14, t("bench.results.avg_fps"), Tone::Text),
            right(format!("{:.1} ms", 1000.0 / s.avg_fps.max(0.001)), Tone::Dim),
        ],
    });
    rows.push(line(t("bench.results.low1"), fps_and_ms(s.low1_fps), Tone::Value));
    rows.push(line(t("bench.results.low01"), fps_and_ms(s.low01_fps), Tone::Value));
    rows.push(line(
        t("bench.results.longest"),
        format!("{:.1} ms  ·  {} {}", s.longest_ms, s.hitches, t("bench.results.hitches")),
        if s.hitches == 0 { Tone::Value } else { Tone::Rgb(AMBER) },
    ));
    if let Some((p, same)) = r.previous {
        let tone = if same { Tone::Value } else { Tone::Dim };
        rows.push(line(
            if same { t("bench.results.previous") } else { t("bench.results.previous_other") },
            format!(
                "{} avg  {} 1%  {} 0.1%",
                delta(s.avg_fps, p.avg_fps),
                delta(s.low1_fps, p.low1_fps),
                delta(s.low01_fps, p.low01_fps)
            ),
            tone,
        ));
    }
    rows.push(rule());
    let bars = buckets(r.samples, graph_bars(COLUMNS));
    let slowest = bars.iter().copied().fold(0.0f32, f32::max);
    let top = graph_top(s.median_ms, slowest);
    rows.push(plain(vec![
        span(2, t("bench.results.graph"), Tone::Text),
        right(format!("{top:.0} ms"), Tone::Dim),
    ]));
    for bars in graph_rows(&bars, top, s.median_ms) {
        rows.push(Row { band: Band::Bars(bars), spans: Vec::new() });
    }
    rows.push(plain(vec![
        span(2, "0 s", Tone::Dim),
        right(format!("{:.0} s", s.seconds), Tone::Dim),
    ]));
    rows.push(rule());
    let part = |pct: f32| (pct / 100.0 * 65_535.0).round() as u16;
    rows.push(plain(vec![
        span(2, t("bench.results.limited_by"), Tone::Text),
        right(format!("{} {:.0}%", t("bench.results.card_busy"), s.card_busy_pct), Tone::Dim),
    ]));
    rows.push(Row {
        band: Band::Meter {
            parts: vec![(part(s.gpu_pct), GREEN), (part(s.cpu_pct), AMBER), (part(s.cap_pct), BLUE)],
            mark: None,
            thick: 6,
        },
        spans: Vec::new(),
    });
    rows.push(plain(vec![
        span(2, format!("{} {:.0}%", t("bench.results.gpu"), s.gpu_pct), Tone::Rgb(GREEN)),
        span(24, format!("{} {:.0}%", t("bench.results.cpu"), s.cpu_pct), Tone::Rgb(AMBER)),
        span(44, format!("{} {:.0}%", t("bench.results.cap"), s.cap_pct), Tone::Rgb(BLUE)),
    ]));
    rows.push(line(
        t("bench.results.cpu_times"),
        format!("{:.1} / {:.1} ms", s.prep_ms, s.wait_ms),
        Tone::Value,
    ));
    if s.compiling_frames > 0 {
        rows.push(line(t("bench.results.compiling"), s.compiling_frames.to_string(), Tone::Rgb(AMBER)));
    }
    rows.push(rule());
    rows.push(plain(vec![span(2, t("bench.results.settings"), Tone::Text)]));
    let mut settings: Vec<(String, String)> = Vec::new();
    if let Some((name, size)) = r.output {
        settings.push((t("bench.results.upscaler").to_owned(), match size {
            Some(size) => format!("{name}  {size}"),
            None => name.clone(),
        }));
    }
    settings.push((t("bench.results.frame_generation").to_owned(), r.generation.to_owned()));
    settings.extend(r.meta.settings.iter().cloned());
    // Two columns of label and value.
    let half = COLUMNS / 2;
    for pair in settings.chunks(2) {
        let mut spans = Vec::new();
        for (i, (k, v)) in pair.iter().enumerate() {
            let at = 2 + i as u16 * half;
            let room = (half - 3) as usize;
            let mut text = format!("{k}: {v}");
            if larp_core::i18n::display_width(&text) > room {
                text = text.chars().take(room.saturating_sub(1)).collect::<String>() + "…";
            }
            spans.push(span(at, text, Tone::Value));
        }
        rows.push(plain(spans));
    }
    rows.push(rule());
    let world = match (r.meta.seed, r.meta.from_start) {
        (Some(seed), true) => larp_core::i18n::format("bench.results.world_seeded", &[&seed]),
        (Some(_), false) | (None, false) => t("bench.results.world_session").to_owned(),
        (None, true) => t("bench.results.world_start").to_owned(),
    };
    for l in wrap(&world, (COLUMNS - 4) as usize) {
        rows.push(plain(vec![span(2, l, Tone::Dim)]));
    }
    if let Some(saved) = &r.saved {
        for l in wrap(&larp_core::i18n::format("bench.results.saved", &[saved]), (COLUMNS - 4) as usize) {
            rows.push(plain(vec![span(2, l, Tone::Dim)]));
        }
    }
    rows.push(plain(vec![span(2, t("bench.results.close"), Tone::Dim)]));
    let mut panel = Panel { columns: COLUMNS, rows }.fit(COLUMNS);
    // A panel widened for its text (a long translated label, a value) gets
    // a graph as wide: drawn against the right margin, a narrower one left
    // its left part empty.
    if panel.columns > COLUMNS {
        let bars = buckets(r.samples, graph_bars(panel.columns));
        let slowest = bars.iter().copied().fold(0.0f32, f32::max);
        let mut wide = graph_rows(&bars, graph_top(s.median_ms, slowest), s.median_ms).into_iter();
        for row in panel.rows.iter_mut().filter(|row| matches!(row.band, Band::Bars(_))) {
            if let Some(bars) = wide.next() {
                row.band = Band::Bars(bars);
            }
        }
    }
    panel
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(at_ms: f32, frame_ms: f32, idle_ms: f32, sleep_ms: f32) -> Sample {
        Sample { at_ms, frame_ms, idle_ms, sleep_ms, prep_ms: 2.0, wait_ms: 1.0, draws: 5000, compiling: 0 }
    }

    /// 1000 frames at 10 ms, the last ten at 50 ms.
    fn run() -> Vec<Sample> {
        let mut at = 0.0;
        (0..1000)
            .map(|i| {
                let ms = if i >= 990 { 50.0 } else { 10.0 };
                at += ms;
                // A quarter of the frames leave the card idle for 4 ms of 10; a
                // tenth sleep 5 ms.
                let idle = if i % 4 == 0 { 4.0 } else { 0.5 };
                let sleep = if i % 10 == 1 { 5.0 } else { 0.0 };
                sample(at, ms, idle, sleep)
            })
            .collect()
    }

    #[test]
    fn a_frame_is_held_back_by_the_card_the_cpu_or_a_limiter() {
        assert_eq!(bound(&sample(0.0, 10.0, 0.5, 0.0)), Bound::Gpu);
        assert_eq!(bound(&sample(0.0, 10.0, 1.0, 0.0)), Bound::Gpu);
        assert_eq!(bound(&sample(0.0, 10.0, 1.5, 0.0)), Bound::Cpu);
        assert_eq!(bound(&sample(0.0, 10.0, 6.0, 2.0)), Bound::Cap);
        assert_eq!(bound(&sample(0.0, 0.0, 0.0, 0.0)), Bound::Gpu);
    }

    #[test]
    fn the_summary_gives_the_rate_the_lows_and_the_split() {
        let s = summarize(&run()).unwrap();
        assert_eq!(s.frames, 1000);
        assert!((s.seconds - 10.4).abs() < 1e-3, "{}", s.seconds);
        // 1000 frames over 10.4 s.
        assert!((s.avg_fps - 96.153_85).abs() < 0.01, "{}", s.avg_fps);
        // The slowest ten are the 50 ms frames, the slowest one too.
        assert!((s.low1_fps - 20.0).abs() < 1e-3, "{}", s.low1_fps);
        assert!((s.low01_fps - 20.0).abs() < 1e-3, "{}", s.low01_fps);
        assert_eq!(s.median_ms, 10.0);
        assert_eq!(s.longest_ms, 50.0);
        assert_eq!(s.hitches, 10);
        // Frames 1, 11, 21... sleep 5 ms: half of a 10 ms frame (99 of
        // them), a tenth of a 50 ms one (991: not capped). Every fourth
        // leaves the card idle 4 ms: CPU-bound at 10 ms (248), GPU-bound at
        // 50 ms (992 and 996). i % 4 == 0 and i % 10 == 1 never meet.
        assert!((s.cap_pct - 9.9).abs() < 1e-3, "{}", s.cap_pct);
        assert!((s.cpu_pct - 24.8).abs() < 1e-3, "{}", s.cpu_pct);
        assert!((s.gpu_pct - 65.3).abs() < 1e-3, "{}", s.gpu_pct);
        assert!((s.gpu_pct + s.cpu_pct + s.cap_pct - 100.0).abs() < 1e-3);
        // Idle 250 * 4 + 750 * 0.5 = 1375 ms of 10400.
        assert!((s.card_busy_pct - (100.0 * (1.0 - 1375.0 / 10_400.0))).abs() < 0.01, "{}", s.card_busy_pct);
        assert!((s.prep_ms - 2.0).abs() < 1e-4 && (s.wait_ms - 1.0).abs() < 1e-4);
    }

    #[test]
    fn the_seconds_and_the_draws_are_summed_up_as_a_play_log_counts_them() {
        // 10 s at 10 ms then 50 frames of 20 ms: 100 a second, then 50.
        let mut at = 0.0;
        let samples: Vec<Sample> = (0..1050)
            .map(|i| {
                let ms = if i < 1000 { 10.0 } else { 20.0 };
                at += ms;
                Sample { draws: if i % 10 == 0 { 9000 } else { 5000 }, ..sample(at, ms, 0.0, 0.0) }
            })
            .collect();
        let per = per_window_fps(&samples, 1.0);
        assert_eq!(per.len(), 11);
        assert!(per[..10].iter().all(|&f| f == 100.0), "{per:?}");
        assert_eq!(per[10], 50.0);
        // Five-second windows: 100, 100 (the 0.5 s of slow frames is past
        // the last whole window).
        assert_eq!(per_window_fps(&samples, 5.0), [100.0, 100.0]);
        let s = summarize(&samples).unwrap();
        assert_eq!(s.fps_5s_median, 100.0);
        assert_eq!(s.fps_5s_p5, 100.0);
        assert_eq!(s.draws_median, 5000.0);
        assert_eq!(s.draws_p86, 5000.0);
        assert!((s.heavy_pct - 10.0).abs() < 0.01, "{}", s.heavy_pct);
    }

    /// A recorded run's CSV ([`csv`]) read back into its frames.
    fn read_csv(text: &str) -> Vec<Sample> {
        text.lines()
            .skip(1)
            .filter_map(|l| {
                let c: Vec<&str> = l.split(',').collect();
                let f = |i: usize| c.get(i)?.parse::<f32>().ok();
                Some(Sample {
                    at_ms: f(1)?,
                    frame_ms: f(2)?,
                    prep_ms: f(3)?,
                    wait_ms: f(4)?,
                    sleep_ms: f(5)?,
                    idle_ms: f(6)?,
                    draws: c.get(8)?.parse().ok()?,
                    compiling: c.get(9)?.parse().ok()?,
                })
            })
            .collect()
    }

    /// `LARP_BENCH_CSV=<a run's .csv>`: the summary of a real run, printed
    /// (ignored without it; run with `--ignored --nocapture`).
    #[test]
    #[ignore]
    fn a_recorded_run_is_summed_up() {
        let Ok(path) = std::env::var("LARP_BENCH_CSV") else { return };
        let samples = read_csv(&std::fs::read_to_string(path).unwrap());
        let s = summarize(&samples).unwrap();
        println!("{s:#?}");
        assert_eq!(s.frames, samples.len());
        assert!(s.fps_5s_p5 <= s.fps_5s_p25 && s.fps_5s_p25 <= s.fps_5s_median);
    }

    #[test]
    fn too_few_frames_give_no_summary() {
        assert!(summarize(&run()[..50]).is_none());
        assert!(summarize(&[]).is_none());
    }

    #[test]
    fn the_graph_keeps_each_stretchs_slowest_frame() {
        let samples = run();
        let bars = buckets(&samples, 52);
        assert_eq!(bars.len(), 52);
        assert_eq!(*bars.last().unwrap(), 50.0);
        assert_eq!(bars[0], 10.0);
        // A gap with no frame shows the frame that spans it.
        let gap = [sample(0.0, 10.0, 0.0, 0.0), sample(100.0, 100.0, 0.0, 0.0)];
        let b = buckets(&gap, 10);
        assert_eq!(b[0], 10.0);
        assert!(b[1..].iter().all(|&v| v == 100.0), "{b:?}");
        assert!(buckets(&[], 10).is_empty());
    }

    #[test]
    fn the_graph_is_split_over_its_rows_and_cut_at_the_top() {
        let rows = graph_rows(&[10.0, 20.0, 40.0, 5.0], 20.0, 10.0);
        assert_eq!(rows.len(), GRAPH_ROWS);
        // 10 of 20 ms: half the height, the lower two of four rows full.
        let col = |i: usize| rows.iter().map(|r| r[i].0).collect::<Vec<_>>();
        assert_eq!(col(0), [0, 0, 255, 255]);
        assert_eq!(col(1), [255, 255, 255, 255]);
        assert_eq!(col(2), [255, 255, 255, 255]);
        assert_eq!(col(3), [0, 0, 0, 255]);
        assert_eq!(rows[0][2].1, Tone::Rgb(RED));
        assert_eq!(rows[0][1].1, Tone::Rgb(GREEN));
        assert_eq!(graph_top(10.0, 12.0), 20.0);
        assert_eq!(graph_top(6.2, 80.0), 25.0);
        assert_eq!(graph_top(16.0, 16.9), 33.3);
    }

    #[test]
    fn the_previous_run_is_read_back() {
        let p = Previous { when: "2026-12-10T21:00:00Z".into(), avg_fps: 96.5, low1_fps: 70.25, low01_fps: 50.0, settings: 0xdead_beef };
        assert_eq!(parse_previous(&previous_text(&p)), Some(p));
        assert_eq!(parse_previous("avg_fps = 3\n"), None);
    }

    #[test]
    fn dates_are_utc() {
        let t = UNIX_EPOCH + std::time::Duration::from_secs(1_796_936_645);
        assert_eq!(utc(t), ("2026-12-10T21:04:05Z".to_owned(), "20261210-210405".to_owned()));
        assert_eq!(utc(UNIX_EPOCH).0, "1970-01-01T00:00:00Z");
    }

    #[test]
    fn the_json_and_csv_hold_the_run() {
        let meta = Meta {
            route: "downtown".into(),
            about: "a \"square\"".into(),
            warmup_s: 15.0,
            measure_s: 150.0,
            seed: Some(1),
            from_start: true,
            settings: vec![("Shadows".into(), "High".into())],
        };
        let samples = run();
        let s = summarize(&samples).unwrap();
        let out = Some(("DLSS SR".to_owned(), Some("1920x1080 -> 3840x2160".to_owned())));
        let j = json(&meta, "2026-12-10T21:04:05Z", Some(&s), &out, "off", 7, None);
        assert!(j.contains("\"schema\": \"larp-bench-1\""));
        assert!(j.contains("\"about\": \"a \\\"square\\\"\""));
        assert!(j.contains("\"Shadows\": \"High\""));
        assert!(j.contains("\"avg_fps\": 96.154"));
        assert!(j.contains("\"seed\": 1,"));
        assert!(j.contains("\"previous\": null"));
        let c = csv(&samples);
        assert_eq!(c.lines().count(), 1001);
        assert!(c.lines().nth(1).unwrap().ends_with(",gpu,5000,0") || c.lines().nth(1).unwrap().contains(",cpu,"));
    }

    #[test]
    fn the_results_screen_shows_the_figures_and_the_graph() {
        let meta = Meta { route: "downtown".into(), about: "x".into(), settings: vec![("A".into(), "1".into()); 3], ..Meta::default() };
        // A real run's upscaler line (DLSS RR with its preset and sizes) is long.
        let real_output = Some(("DLSS RR  preset E".to_owned(), Some("1920x1088 -> 3840x2160".to_owned())));
        let samples = run();
        let s = summarize(&samples).unwrap();
        let prev = Previous { avg_fps: 90.0, low1_fps: 21.0, low01_fps: 19.0, ..Previous::default() };
        let p = panel(&Results {
            meta: &meta,
            summary: Some(&s),
            samples: &samples,
            output: &real_output,
            generation: "DLSS FG 3x",
            previous: Some((&prev, true)),
            saved: Some("bench-downtown-20261211-054738.json".into()),
        });
        assert_eq!(p.rows.iter().filter(|r| matches!(r.band, Band::Bars(_))).count(), GRAPH_ROWS);
        // The graph spans the panel's width, however wide its text made it.
        for row in &p.rows {
            if let Band::Bars(bars) = &row.band {
                assert_eq!(bars.len(), graph_bars(p.columns), "{} columns", p.columns);
            }
        }
        assert!(p.rows.iter().any(|r| matches!(r.band, Band::Meter { .. })));
        let text: String = p.rows.iter().flat_map(|r| r.spans.iter().map(|s| s.text.clone() + "\n")).collect();
        assert!(text.contains("96\n"), "{text}");
        assert!(text.contains("+6.8% avg"), "{text}");
        assert!(text.contains("bench-downtown-20261211-054738.json"), "{text}");
        // A real run's file name and settings no longer widen the panel.
        assert_eq!(p.columns, COLUMNS, "{text}");
        // Against a run of other settings the comparison row is wider than
        // the panel: it widens, and the graph with it.
        let wide = panel(&Results {
            meta: &meta,
            summary: Some(&s),
            samples: &samples,
            output: &real_output,
            generation: "DLSS FG 3x",
            previous: Some((&Previous { avg_fps: 90.0, low1_fps: 30.0, low01_fps: 25.0, ..Previous::default() }, false)),
            saved: None,
        });
        assert!(wide.columns > COLUMNS, "{}", wide.columns);
        let graphs: Vec<usize> =
            wide.rows.iter().filter_map(|r| if let Band::Bars(b) = &r.band { Some(b.len()) } else { None }).collect();
        assert_eq!(graphs, vec![graph_bars(wide.columns); GRAPH_ROWS]);
    }
}
