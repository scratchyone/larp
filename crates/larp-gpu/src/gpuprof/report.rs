//! The one-frame capture's tables ([`render`]): plain data in, text out,
//! nothing of the card's, so that the sums and the layout are tested on
//! their own.

use std::collections::HashMap;
use std::fmt::Write as _;

/// Rows each "top" table shows unless `LARP_GPU_PROFILE_TOP` asks for more.
pub(crate) const TOP: usize = 30;
/// The most rows `LARP_GPU_PROFILE_TOP` may ask of each "top" table.
const TOP_MOST: usize = 2000;

/// `LARP_GPU_PROFILE_TOP`: a row count from [`TOP`] to [`TOP_MOST`]
/// (clamped); unset or not a number keeps [`TOP`].
fn parse_rows(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok()).map_or(TOP, |n| n.clamp(TOP, TOP_MOST))
}

/// Rows each "top" table shows in this run, read once.
fn rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| parse_rows(std::env::var("LARP_GPU_PROFILE_TOP").ok().as_deref()))
}

/// What a pipeline's work is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    /// Draws through vertex input (vertex, pixel and the optional stages).
    Vertex,
    /// Draws through a mesh (and amplification) stage.
    Mesh,
    Compute,
}

/// What a stretch of a queue's time is counted under in the breakdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Category {
    Graphics,
    Mesh,
    Compute,
    RayTracing,
    Copies,
    Upscale,
    FrameGeneration,
    Present,
    Other,
}

impl Category {
    pub(crate) const ALL: [Category; 9] = [
        Category::Graphics,
        Category::Mesh,
        Category::Compute,
        Category::RayTracing,
        Category::Copies,
        Category::Upscale,
        Category::FrameGeneration,
        Category::Present,
        Category::Other,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Category::Graphics => "Graphics draws (vertex + pixel)",
            Category::Mesh => "Mesh draws (mesh + pixel)",
            Category::Compute => "Compute dispatches",
            Category::RayTracing => "Ray tracing / AS builds",
            Category::Copies => "Copies, clears, resolves, uploads",
            Category::Upscale => "DLSS SR / DLSS RR / sharpening",
            Category::FrameGeneration => "Frame generation (DLSS-G / FSR)",
            Category::Present => "Present + overlay",
            Category::Other => "Other (list starts, barriers, waits)",
        }
    }

    /// A stretch's category: by its pipeline's kind, else by the name of
    /// the layer's or title's work it was marked for.
    pub(crate) fn of(kind: Option<Kind>, name: &str) -> Category {
        match kind {
            Some(Kind::Vertex) => return Category::Graphics,
            Some(Kind::Mesh) => return Category::Mesh,
            Some(Kind::Compute) => return Category::Compute,
            None => {}
        }
        // The title's own commands after its upscaler dispatch, named for
        // where they stand: no DLSS work (the name would read as one).
        if name == crate::cardzones::AFTER_UPSCALER {
            return Category::Other;
        }
        let n = name.to_ascii_lowercase();
        if n.starts_with("present") {
            Category::Present
        } else if n.contains("ray-tracing")
            || n.contains("for the builds")
            || n.contains("acceleration")
        {
            Category::RayTracing
        } else if n.contains("frame generation") || n.contains("dlss-g") {
            Category::FrameGeneration
        } else if n.contains("upscaler") || n.contains("dlss") || n.contains("sharpening") {
            Category::Upscale
        } else if n.contains("present") || n.contains("overlay") {
            Category::Present
        } else if n.starts_with("copy")
            || n.starts_with("clear")
            || n.starts_with("resolve")
            || n.contains("upload")
            || n.contains("copies")
            || n.contains("bytes up")
        {
            Category::Copies
        } else {
            Category::Other
        }
    }
}

/// The time between two timestamps of a list: what was marked there.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Stretch {
    /// The mark's name (a pipeline's programs, or the work's name).
    pub(crate) name: String,
    /// The pipeline's kind, for a draw or dispatch.
    pub(crate) kind: Option<Kind>,
    /// The bound targets of draws: their size and count.
    pub(crate) pass: Option<String>,
    /// The pipeline's programs: stage tag (`vs`, `ps`, `ms`, `cs`, ...) and hash.
    pub(crate) programs: Vec<(&'static str, String)>,
    /// Draws, dispatches or commands recorded under the mark.
    pub(crate) calls: u32,
    pub(crate) start: u64,
    pub(crate) end: u64,
    /// The card's pipeline statistics for it (`LARP_GPU_PROFILE_STATS`).
    pub(crate) stats: Option<super::Stats>,
    /// A draw's early-depth facts (with the statistics).
    pub(crate) raster: Option<std::sync::Arc<super::Raster>>,
    /// The translator generation of the pipeline it was marked for.
    pub(crate) generation: Option<super::provenance::Generation>,
    /// Of `calls`: those through a fallback (old-gen) pipeline, by its
    /// programs (the mark's own, or another's recorded under it).
    pub(crate) fallback: Vec<(String, u32)>,
    /// The work recorded under the mark (`super::export::Work`).
    pub(crate) work: super::export::Work,
}

impl Stretch {
    fn ticks(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    fn category(&self) -> Category {
        Category::of(self.kind, &self.name)
    }
}

/// One host list as the card ran it, or a bracket of the layer's own
/// (one stretch).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Run {
    /// Host queue: 0 the direct (graphics) queue, 1 the async compute queue.
    pub(crate) queue: usize,
    /// The work the list was recorded for (the layer's own lists).
    pub(crate) list: &'static str,
    pub(crate) stretches: Vec<Stretch>,
}

/// Everything one capture gathered.
#[derive(Debug, Clone, Default)]
pub(crate) struct Capture {
    /// The frame presented when the capture began (the host's count).
    pub(crate) frame: u64,
    pub(crate) runs: Vec<Run>,
    /// Timestamp ticks per second, per host queue.
    pub(crate) hz: [u64; 2],
    /// Captured lists that did not land in time (or were run and waited
    /// for at once, which reads nothing back).
    pub(crate) lists_missing: u64,
    /// Marks no timestamp was left for (their work is in the mark before).
    pub(crate) marks_dropped: u64,
    /// Timestamps used of those the heap holds.
    pub(crate) stamps_used: u32,
    pub(crate) stamps_cap: u32,
    /// The frames before the key, headed first in the text.
    pub(crate) retro: Option<super::retro::Snapshot>,
    /// Per host queue, one `GetClockCalibration` pair: its timestamp
    /// counter and the CPU's performance counter at the same moment.
    pub(crate) calibration: [Option<(u64, u64)>; 2],
    /// The CPU's performance counter ticks per second.
    pub(crate) cpu_hz: u64,
    /// Host pipelines made or swapped in from the retrospective's start to
    /// the captured frame's end.
    pub(crate) window: Option<super::provenance::Changes>,
}

/// How long both host queues ran lists at once, on one clock.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Overlap {
    /// Time covered by lists of both queues at once.
    pub(crate) both_ms: f64,
    /// Time covered by lists of either queue.
    pub(crate) either_ms: f64,
}

/// A queue's stretches as nanoseconds on the CPU's performance counter,
/// through its calibration pair `(card, cpu)`.
fn on_cpu_clock(spans: &[(u64, u64)], hz: u64, (card, cpu): (u64, u64), cpu_hz: u64) -> Vec<(i128, i128)> {
    let at = |t: u64| {
        (i128::from(cpu) * 1_000_000_000 / i128::from(cpu_hz.max(1)))
            + (i128::from(t) - i128::from(card)) * 1_000_000_000 / i128::from(hz.max(1))
    };
    spans.iter().filter(|(a, b)| b > a).map(|&(a, b)| (at(a), at(b))).collect()
}

/// Sorted, disjoint cover of `spans`.
fn merged(mut spans: Vec<(i128, i128)>) -> Vec<(i128, i128)> {
    spans.retain(|(a, b)| b > a);
    spans.sort_unstable();
    let mut out: Vec<(i128, i128)> = Vec::with_capacity(spans.len());
    for (a, b) in spans {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Length covered by both `a` and `b`, and by either.
pub(crate) fn both_and_either(a: Vec<(i128, i128)>, b: Vec<(i128, i128)>) -> (i128, i128) {
    let (a, b) = (merged(a), merged(b));
    let (mut i, mut j, mut both) = (0, 0, 0i128);
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if hi > lo {
            both += hi - lo;
        }
        if a[i].1 < b[j].1 { i += 1 } else { j += 1 }
    }
    let len = |v: &[(i128, i128)]| v.iter().map(|(x, y)| y - x).sum::<i128>();
    (both, len(&a) + len(&b) - both)
}

/// [`Overlap`] of a capture, where both queues ran lists and were
/// calibrated (each queue's timestamps count on a clock of its own).
pub(crate) fn overlap(c: &Capture) -> Option<Overlap> {
    let [Some(cal0), Some(cal1)] = c.calibration else { return None };
    if c.cpu_hz == 0 || c.hz.contains(&0) {
        return None;
    }
    let spans = |queue: usize| -> Vec<(u64, u64)> {
        c.runs
            .iter()
            .filter(|r| r.queue == queue)
            .flat_map(|r| r.stretches.iter().map(|x| (x.start, x.end)))
            .collect()
    };
    let (both, either) = both_and_either(
        on_cpu_clock(&spans(0), c.hz[0], cal0, c.cpu_hz),
        on_cpu_clock(&spans(1), c.hz[1], cal1, c.cpu_hz),
    );
    Some(Overlap { both_ms: both as f64 / 1e6, either_ms: either as f64 / 1e6 })
}

pub(crate) const QUEUES: [&str; 2] = ["direct", "compute"];

fn ms(ticks: u64, hz: u64) -> f64 {
    ticks as f64 * 1e3 / hz.max(1) as f64
}

/// Milliseconds the intervals cover together.
pub(crate) fn union_ticks(mut spans: Vec<(u64, u64)>) -> u64 {
    spans.retain(|(a, b)| b > a);
    spans.sort_unstable();
    let (mut total, mut reach) = (0u64, 0u64);
    for (a, b) in spans {
        let a = a.max(reach);
        if b > a {
            total += b - a;
            reach = b;
        }
    }
    total
}

/// A row of the shader table.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ShaderRow {
    pub(crate) stage: &'static str,
    pub(crate) hash: String,
    pub(crate) pipelines: usize,
    pub(crate) calls: u64,
    pub(crate) ms: f64,
}

/// A row of the pipeline table.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct PipelineRow {
    pub(crate) kind: Option<Kind>,
    pub(crate) programs: String,
    pub(crate) calls: u64,
    pub(crate) stretches: u64,
    pub(crate) ms: f64,
}

/// A row of the pass table: consecutive stretches of one list into the
/// same targets (draws), or one stretch of anything else.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct PassRow {
    pub(crate) queue: usize,
    pub(crate) category: Option<Category>,
    pub(crate) what: String,
    pub(crate) calls: u64,
    pub(crate) pipelines: usize,
    /// The heaviest pipeline's programs in it (or the mark's name).
    pub(crate) heaviest: String,
    pub(crate) ms: f64,
}

/// An idle bubble between consecutive command-list runs on one queue.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct GapRow {
    pub(crate) queue: usize,
    pub(crate) ms: f64,
    pub(crate) before: String,
    pub(crate) after: String,
}

/// The sums [`render`] lays out.
#[derive(Debug, Clone, Default)]
pub(crate) struct Sums {
    /// Per queue: time covered by its lists, and from its first timestamp to its last.
    pub(crate) busy_ms: [f64; 2],
    pub(crate) wall_ms: [f64; 2],
    pub(crate) gap_ms: [f64; 2],
    pub(crate) lists: [usize; 2],
    /// All stretches of both queues.
    pub(crate) measured_ms: f64,
    pub(crate) categories: Vec<(Category, [f64; 2], u64)>,
    pub(crate) shaders: Vec<ShaderRow>,
    pub(crate) pipelines: Vec<PipelineRow>,
    pub(crate) passes: Vec<PassRow>,
    pub(crate) gaps: Vec<GapRow>,
    pub(crate) draws: u64,
    pub(crate) dispatches: u64,
}

fn run_edge_label(run: &Run, last: bool) -> String {
    if !run.list.is_empty() {
        return run.list.to_owned();
    }
    let stretch = if last { run.stretches.last() } else { run.stretches.first() };
    match stretch {
        Some(st) => st.pass.clone().unwrap_or_else(|| st.name.clone()),
        None => "-".to_owned(),
    }
}

pub(crate) fn programs_text(programs: &[(&'static str, String)]) -> String {
    programs
        .iter()
        .map(|(stage, hash)| format!("{stage} {hash}"))
        .collect::<Vec<_>>()
        .join(" + ")
}

pub(crate) fn sum(c: &Capture) -> Sums {
    let mut s = Sums::default();
    let mut categories: HashMap<Category, ([f64; 2], u64)> = HashMap::new();
    let mut shaders: HashMap<(&'static str, &str), (ShaderRow, Vec<&str>)> = HashMap::new();
    let mut pipelines: HashMap<&str, PipelineRow> = HashMap::new();
    for queue in 0..2 {
        let runs: Vec<&Run> = c
            .runs
            .iter()
            .filter(|r| r.queue == queue && !r.stretches.is_empty())
            .collect();
        let hz = c.hz[queue];
        let mut timed: Vec<(u64, u64, &Run)> = runs
            .iter()
            .filter_map(|&r| {
                let a = r.stretches.iter().map(|x| x.start).min()?;
                let b = r.stretches.iter().map(|x| x.end).max()?;
                (b > a).then_some((a, b, r))
            })
            .collect();
        let spans: Vec<(u64, u64)> = timed.iter().map(|&(a, b, _)| (a, b)).collect();
        s.lists[queue] = runs.len();
        s.busy_ms[queue] = ms(union_ticks(spans.clone()), hz);
        if let (Some(a), Some(b)) = (
            spans.iter().map(|x| x.0).min(),
            spans.iter().map(|x| x.1).max(),
        ) {
            s.wall_ms[queue] = ms(b.saturating_sub(a), hz);
        }
        timed.sort_unstable_by_key(|&(a, b, _)| (a, b));
        let mut reach_end: Option<(u64, &Run)> = None;
        let mut total_gap_ticks = 0u64;
        for (a, b, run) in timed {
            if let Some((prev_end, prev_run)) = reach_end {
                if a > prev_end {
                    let gap = a - prev_end;
                    total_gap_ticks += gap;
                    s.gaps.push(GapRow {
                        queue,
                        ms: ms(gap, hz),
                        before: run_edge_label(prev_run, true),
                        after: run_edge_label(run, false),
                    });
                }
                if b > prev_end {
                    reach_end = Some((b, run));
                }
            } else {
                reach_end = Some((b, run));
            }
        }
        s.gap_ms[queue] = ms(total_gap_ticks, hz);
        for run in runs {
            let mut i = 0;
            while i < run.stretches.len() {
                // Consecutive draws into the same targets are one pass.
                let first = &run.stretches[i];
                let mut j = i + 1;
                if first.pass.is_some() {
                    while j < run.stretches.len() && run.stretches[j].pass == first.pass {
                        j += 1;
                    }
                }
                let group = &run.stretches[i..j];
                let mut row = PassRow {
                    queue,
                    what: first.pass.clone().unwrap_or_else(|| first.name.clone()),
                    ..Default::default()
                };
                let mut by_pipeline: HashMap<&str, f64> = HashMap::new();
                for x in group {
                    let t = ms(x.ticks(), hz);
                    let category = x.category();
                    row.category = match row.category {
                        None => Some(category),
                        Some(c) if c == category => Some(c),
                        Some(c) => Some(c.min(category)),
                    };
                    row.calls += u64::from(x.calls);
                    row.ms += t;
                    *by_pipeline.entry(x.name.as_str()).or_default() += t;
                    s.measured_ms += t;
                    let e = categories.entry(category).or_default();
                    e.0[queue] += t;
                    e.1 += u64::from(x.calls);
                    match x.kind {
                        Some(Kind::Compute) => s.dispatches += u64::from(x.calls),
                        Some(_) => s.draws += u64::from(x.calls),
                        None => {}
                    }
                    if x.kind.is_some() {
                        let p = pipelines
                            .entry(x.name.as_str())
                            .or_insert_with(|| PipelineRow {
                                kind: x.kind,
                                programs: if x.programs.is_empty() {
                                    x.name.clone()
                                } else {
                                    programs_text(&x.programs)
                                },
                                ..Default::default()
                            });
                        p.calls += u64::from(x.calls);
                        p.stretches += 1;
                        p.ms += t;
                        for (stage, hash) in &x.programs {
                            let (row, seen) =
                                shaders.entry((stage, hash.as_str())).or_insert_with(|| {
                                    (
                                        ShaderRow {
                                            stage,
                                            hash: hash.clone(),
                                            ..Default::default()
                                        },
                                        Vec::new(),
                                    )
                                });
                            row.calls += u64::from(x.calls);
                            row.ms += t;
                            if !seen.contains(&x.name.as_str()) {
                                seen.push(x.name.as_str());
                                row.pipelines += 1;
                            }
                        }
                    }
                }
                row.pipelines = by_pipeline.len();
                row.heaviest = by_pipeline
                    .into_iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(a.0)))
                    .map(|(name, _)| {
                        group
                            .iter()
                            .find(|x| x.name == name)
                            .map(|x| {
                                if x.programs.is_empty() {
                                    x.name.clone()
                                } else {
                                    programs_text(&x.programs)
                                }
                            })
                            .unwrap_or_default()
                    })
                    .unwrap_or_default();
                s.passes.push(row);
                i = j;
            }
        }
    }
    s.categories = Category::ALL
        .iter()
        .filter_map(|c| categories.get(c).map(|(t, n)| (*c, *t, *n)))
        .collect();
    s.shaders = shaders.into_values().map(|(row, _)| row).collect();
    s.shaders.sort_by(|a, b| {
        b.ms.total_cmp(&a.ms)
            .then_with(|| a.hash.cmp(&b.hash))
            .then_with(|| a.stage.cmp(b.stage))
    });
    s.pipelines = pipelines.into_values().collect();
    s.pipelines.sort_by(|a, b| {
        b.ms.total_cmp(&a.ms)
            .then_with(|| a.programs.cmp(&b.programs))
    });
    s.passes
        .sort_by(|a, b| b.ms.total_cmp(&a.ms).then_with(|| a.what.cmp(&b.what)));
    s.gaps
        .sort_by(|a, b| b.ms.total_cmp(&a.ms).then_with(|| a.before.cmp(&b.before)));
    s
}

fn pct(part: f64, whole: f64) -> f64 {
    if whole > 0.0 {
        part * 100.0 / whole
    } else {
        0.0
    }
}

fn kind_tag(kind: Option<Kind>) -> &'static str {
    match kind {
        Some(Kind::Vertex) => "graphics",
        Some(Kind::Mesh) => "mesh",
        Some(Kind::Compute) => "compute",
        None => "-",
    }
}

pub(crate) fn cut(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        text.to_owned()
    } else {
        let mut t: String = text.chars().take(width.saturating_sub(1)).collect();
        t.push('~');
        t
    }
}

/// The capture as the text the log and `gpu-profile-latest.txt` take.
pub(crate) fn render(c: &Capture) -> String {
    render_rows(c, rows())
}

/// [`render`] with `top` rows in each "top" table.
fn render_rows(c: &Capture, top: usize) -> String {
    let s = sum(c);
    let total = s.measured_ms;
    let mut o = c.retro.as_ref().map(super::retro::render).unwrap_or_default();
    let _ = writeln!(
        o,
        "=== gpu_profile: one-frame GPU timestamp capture (frame {}) ===",
        c.frame
    );
    let _ = writeln!(
        o,
        "GPU frame: direct queue {:.3} ms busy ({:.3} ms first-to-last timestamp, {} lists); compute queue {:.3} ms busy ({} lists)",
        s.busy_ms[0], s.wall_ms[0], s.lists[0], s.busy_ms[1], s.lists[1]
    );
    match overlap(c) {
        Some(v) if s.lists[1] > 0 => {
            let _ = writeln!(
                o,
                "queue overlap: {:.3} ms with both queues running lists ({:.0}% of the compute queue's busy time); \
                 {:.3} ms with either; {:.3} ms of the two queues' busy time saved by running at once",
                v.both_ms,
                pct(v.both_ms, s.busy_ms[1]),
                v.either_ms,
                (s.busy_ms[0] + s.busy_ms[1] - v.either_ms).max(0.0)
            );
        }
        Some(_) => {
            let _ = writeln!(o, "queue overlap: none (the compute queue ran no lists)");
        }
        None => {
            let _ = writeln!(o, "queue overlap: unknown (no clock calibration of both queues)");
        }
    }
    let _ = writeln!(
        o,
        "measured {:.3} ms in all stretches of both queues (the % columns are of this); {} draws, {} dispatches; \
         timestamps {} of {}; marks dropped (heap full) {}; lists not read back {}",
        total, s.draws, s.dispatches, c.stamps_used, c.stamps_cap, c.marks_dropped, c.lists_missing
    );
    o.push_str(&super::provenance::Summary::of(c).render());
    let _ = writeln!(o);
    let _ = writeln!(o, "-- Breakdown by category --");
    let _ = writeln!(
        o,
        "{:<38} {:>10} {:>10} {:>10} {:>7} {:>8}",
        "category", "direct ms", "compute ms", "total ms", "%", "calls"
    );
    for (category, t, n) in &s.categories {
        let sum = t[0] + t[1];
        let _ = writeln!(
            o,
            "{:<38} {:>10.3} {:>10.3} {:>10.3} {:>6.1}% {:>8}",
            category.label(),
            t[0],
            t[1],
            sum,
            pct(sum, total),
            n
        );
    }
    let _ = writeln!(o);
    let _ = writeln!(
        o,
        "-- Top {top} shaders by GPU ms (a stretch's time is credited to every stage of its pipeline, so vs and ps of one draw both carry it) --"
    );
    let _ = writeln!(
        o,
        "{:>3} {:<5} {:<18} {:>5} {:>7} {:>10} {:>10} {:>7}",
        "#", "stage", "hash", "psos", "calls", "total ms", "avg us", "%"
    );
    for (i, r) in s.shaders.iter().take(top).enumerate() {
        let avg = if r.calls > 0 {
            r.ms * 1e3 / r.calls as f64
        } else {
            0.0
        };
        let _ = writeln!(
            o,
            "{:>3} {:<5} {:<18} {:>5} {:>7} {:>10.3} {:>10.2} {:>6.1}%",
            i + 1,
            r.stage,
            r.hash,
            r.pipelines,
            r.calls,
            r.ms,
            avg,
            pct(r.ms, total)
        );
    }
    let _ = writeln!(o);
    let _ = writeln!(o, "-- Top {top} pipelines (PSOs) by GPU ms --");
    let _ = writeln!(
        o,
        "{:>3} {:<8} {:>7} {:>6} {:>10} {:>10} {:>7}  programs",
        "#", "kind", "calls", "runs", "total ms", "avg us", "%"
    );
    for (i, r) in s.pipelines.iter().take(top).enumerate() {
        let avg = if r.calls > 0 {
            r.ms * 1e3 / r.calls as f64
        } else {
            0.0
        };
        let _ = writeln!(
            o,
            "{:>3} {:<8} {:>7} {:>6} {:>10.3} {:>10.2} {:>6.1}%  {}",
            i + 1,
            kind_tag(r.kind),
            r.calls,
            r.stretches,
            r.ms,
            avg,
            pct(r.ms, total),
            r.programs
        );
    }
    compute_by_calls(&mut o, &s);
    let _ = writeln!(o);
    let _ = writeln!(
        o,
        "-- Top {top} individual passes / dispatches by GPU ms --"
    );
    let _ = writeln!(
        o,
        "{:>3} {:<7} {:<10} {:<40} {:>6} {:>5} {:>9} {:>7}  heaviest pipeline",
        "#", "queue", "category", "pass / work", "calls", "psos", "ms", "%"
    );
    for (i, r) in s.passes.iter().take(top).enumerate() {
        let category = r.category.map_or("-", |c| match c {
            Category::Graphics => "graphics",
            Category::Mesh => "mesh",
            Category::Compute => "compute",
            Category::RayTracing => "rt/as",
            Category::Copies => "copies",
            Category::Upscale => "dlss/rr",
            Category::FrameGeneration => "fg",
            Category::Present => "present",
            Category::Other => "other",
        });
        let _ = writeln!(
            o,
            "{:>3} {:<7} {:<10} {:<40} {:>6} {:>5} {:>9.3} {:>6.1}%  {}",
            i + 1,
            QUEUES[r.queue.min(1)],
            category,
            cut(&r.what, 40),
            r.calls,
            r.pipelines,
            r.ms,
            pct(r.ms, total),
            r.heaviest
        );
    }
    if !s.gaps.is_empty() {
        let _ = writeln!(o);
        let _ = writeln!(
            o,
            "-- Top 15 inter-list GPU gaps (direct total {:.3} ms across {} gaps; compute total {:.3} ms) --",
            s.gap_ms[0],
            s.gaps.iter().filter(|g| g.queue == 0).count(),
            s.gap_ms[1],
        );
        let _ = writeln!(
            o,
            "{:>3} {:<7} {:>9}  {:<36} -> {}",
            "#", "queue", "gap ms", "before", "after"
        );
        for (i, g) in s.gaps.iter().take(15).enumerate() {
            let _ = writeln!(
                o,
                "{:>3} {:<7} {:>9.3}  {:<36} -> {}",
                i + 1,
                QUEUES[g.queue.min(1)],
                g.ms,
                cut(&g.before, 36),
                cut(&g.after, 36),
            );
        }
    }
    super::raster::render(&mut o, c, top);
    let _ = writeln!(o, "=== gpu_profile: end ===");
    o
}

/// The compute pipelines that dispatched most often, however short: the
/// by-ms tables hide a long tail of ~1 us dispatches, which costs the CPU
/// per call (`draw::State::bind`) more than it costs the card.
const BY_CALLS: usize = 15;

fn compute_by_calls(o: &mut String, s: &Sums) {
    let mut by_calls: Vec<&PipelineRow> = s.pipelines.iter().filter(|r| r.kind == Some(Kind::Compute)).collect();
    if by_calls.is_empty() {
        return;
    }
    let all: u64 = by_calls.iter().map(|r| r.calls).sum();
    by_calls.sort_by(|a, b| b.calls.cmp(&a.calls).then(b.ms.total_cmp(&a.ms)));
    let _ = writeln!(o);
    let _ = writeln!(
        o,
        "-- Top {BY_CALLS} compute pipelines by dispatch count ({all} dispatches across {} compute pipelines) --",
        by_calls.len()
    );
    let _ = writeln!(o, "{:>3} {:>7} {:>6} {:>6} {:>10} {:>10}  programs", "#", "calls", "%", "runs", "total ms", "avg us");
    for (i, r) in by_calls.iter().take(BY_CALLS).enumerate() {
        let avg = if r.calls > 0 { r.ms * 1e3 / r.calls as f64 } else { 0.0 };
        let share = if all > 0 { r.calls as f64 * 100.0 / all as f64 } else { 0.0 };
        let _ = writeln!(
            o,
            "{:>3} {:>7} {:>5.1}% {:>6} {:>10.3} {:>10.2}  {}",
            i + 1,
            r.calls,
            share,
            r.stretches,
            r.ms,
            avg,
            r.programs
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layers_own_passes_named_since_build_13_go_where_their_work_is() {
        assert_eq!(Category::of(None, crate::hudless::CARD_HDR_SCENE), Category::FrameGeneration);
        assert_eq!(Category::of(None, crate::texture::CARD_ALIAS), Category::Copies);
        assert_eq!(Category::of(None, crate::host::TWIN_IN), Category::Other);
        assert_eq!(Category::of(None, crate::host::TWIN_OUT), Category::Other);
        assert_eq!(Category::of(None, crate::host::CARD_INTERFACE), Category::Present);
    }

    #[test]
    fn the_titles_work_after_its_upscaler_is_not_counted_as_dlss() {
        assert_eq!(Category::of(None, crate::cardzones::AFTER_UPSCALER), Category::Other);
        assert_eq!(Category::of(None, "layer: upscaler (DLSS-RR)"), Category::Upscale);
        assert_eq!(Category::of(None, crate::dlss::CARD_UPSCALING), Category::Upscale);
    }

    fn draw(pass: &str, ps: &str, calls: u32, start: u64, end: u64) -> Stretch {
        Stretch {
            name: format!("draws: vs aaaa + ps {ps}"),
            kind: Some(Kind::Vertex),
            pass: Some(pass.to_owned()),
            programs: vec![("vs", "aaaa".to_owned()), ("ps", ps.to_owned())],
            calls,
            start,
            end,
            ..Default::default()
        }
    }

    fn dispatch(cs: &str, calls: u32, start: u64, end: u64) -> Stretch {
        Stretch {
            name: format!("cs {cs}"),
            kind: Some(Kind::Compute),
            pass: None,
            programs: vec![("cs", cs.to_owned())],
            calls,
            start,
            end,
            ..Default::default()
        }
    }

    fn own(name: &str, start: u64, end: u64) -> Stretch {
        Stretch {
            name: name.to_owned(),
            kind: None,
            pass: None,
            programs: Vec::new(),
            calls: 1,
            start,
            end,
            ..Default::default()
        }
    }

    /// 1 MHz: a tick is a microsecond.
    fn capture(runs: Vec<Run>) -> Capture {
        Capture {
            frame: 7,
            runs,
            hz: [1_000_000; 2],
            stamps_cap: crate::gpuprof::STAMPS,
            ..Default::default()
        }
    }

    #[test]
    fn heap_holds_a_ten_thousand_mark_frame() {
        use crate::gpuprof::{CHUNK, STAMPS};
        assert_eq!(u64::from(STAMPS) * 8, 128 * 1024);
        let (marks, lists, brackets) = (10_000u32, 100u32, 4u32);
        assert!(marks + lists * (1 + CHUNK) + brackets * CHUNK <= STAMPS);
    }

    #[test]
    fn union_merges_overlaps_and_gaps() {
        assert_eq!(
            union_ticks(vec![(0, 10), (5, 15), (20, 30), (25, 26), (40, 40)]),
            25
        );
        assert_eq!(union_ticks(Vec::new()), 0);
    }

    #[test]
    fn categories_by_kind_and_name() {
        assert_eq!(Category::of(Some(Kind::Mesh), "anything"), Category::Mesh);
        assert_eq!(
            Category::of(None, "layer: ray-tracing structure builds"),
            Category::RayTracing
        );
        assert_eq!(
            Category::of(None, "layer: position copies for the builds"),
            Category::RayTracing
        );
        assert_eq!(
            Category::of(None, "layer: upscaler (DLSS-RR)"),
            Category::Upscale
        );
        assert_eq!(
            Category::of(None, "layer: NIS sharpening of DLSS's picture"),
            Category::Upscale
        );
        assert_eq!(
            Category::of(None, "frame generation (larp DLSS-G / FSR)"),
            Category::FrameGeneration
        );
        assert_eq!(
            Category::of(None, "layer: the present's copy"),
            Category::Present
        );
        assert_eq!(Category::of(None, "copy: texture region"), Category::Copies);
        assert_eq!(
            Category::of(None, "layer: texture uploads"),
            Category::Copies
        );
        assert_eq!(
            Category::of(None, "list start, before a draw or dispatch"),
            Category::Other
        );
    }

    #[test]
    fn sums_shaders_pipelines_and_passes() {
        let c = capture(vec![
            Run {
                queue: 0,
                list: "title",
                stretches: vec![
                    own("list start, before a draw or dispatch", 0, 10),
                    draw("draws 3840x2160, 4 targets and depth", "p1", 100, 10, 1010),
                    draw("draws 3840x2160, 4 targets and depth", "p2", 50, 1010, 1510),
                    draw("draws 1920x1080, 1 target", "p1", 10, 1510, 1610),
                    dispatch("c1", 3, 1610, 2610),
                ],
            },
            Run {
                queue: 1,
                list: "title",
                stretches: vec![
                    dispatch("c1", 2, 500, 1500),
                    own("layer: upscaler (DLSS)", 1500, 1700),
                ],
            },
        ]);
        let s = sum(&c);
        assert!((s.measured_ms - 3.81).abs() < 1e-9);
        assert!((s.busy_ms[0] - 2.61).abs() < 1e-9);
        assert!((s.busy_ms[1] - 1.2).abs() < 1e-9);
        assert_eq!((s.draws, s.dispatches), (160, 5));
        // The compute program on both queues: 1 + 1 ms, 5 dispatches.
        assert_eq!(s.shaders[0].stage, "cs");
        assert!((s.shaders[0].ms - 2.0).abs() < 1e-9);
        assert_eq!(s.shaders[0].calls, 5);
        // The vertex program is in both draw pipelines: 1.6 ms, 160 draws, 2 pipelines.
        let vs = s.shaders.iter().find(|r| r.stage == "vs").unwrap();
        assert!((vs.ms - 1.6).abs() < 1e-9);
        assert_eq!((vs.calls, vs.pipelines), (160, 2));
        let p1 = s.shaders.iter().find(|r| r.hash == "p1").unwrap();
        assert!((p1.ms - 1.1).abs() < 1e-9);
        // The G-buffer pass is two pipelines into one set of targets.
        let first = &s.passes[0];
        assert_eq!(first.what, "draws 3840x2160, 4 targets and depth");
        assert_eq!((first.calls, first.pipelines), (150, 2));
        assert!((first.ms - 1.5).abs() < 1e-9);
        assert_eq!(first.heaviest, "vs aaaa + ps p1");
        assert_eq!(first.category, Some(Category::Graphics));
        // Categories, in their fixed order.
        let cats: Vec<Category> = s.categories.iter().map(|x| x.0).collect();
        assert_eq!(
            cats,
            vec![
                Category::Graphics,
                Category::Compute,
                Category::Upscale,
                Category::Other
            ]
        );
        let compute = s
            .categories
            .iter()
            .find(|x| x.0 == Category::Compute)
            .unwrap();
        assert!((compute.1[0] - 1.0).abs() < 1e-9 && (compute.1[1] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn top_tables_are_capped_and_sorted() {
        let stretches: Vec<Stretch> = (0..100u64)
            .map(|i| dispatch(&format!("c{i:03}"), 1, i * 1000, i * 1000 + i + 1))
            .collect();
        let s = sum(&capture(vec![Run {
            queue: 0,
            list: "title",
            stretches,
        }]));
        assert_eq!(s.shaders.len(), 100);
        assert_eq!(s.shaders[0].hash, "c099");
        assert!(s.shaders.windows(2).all(|w| w[0].ms >= w[1].ms));
        let text = render(&capture(vec![Run {
            queue: 0,
            list: "title",
            stretches: (0..100u64)
                .map(|i| dispatch(&format!("c{i:03}"), 1, i * 1000, i * 1000 + i + 1))
                .collect(),
        }]));
        let shader_rows = text
            .lines()
            .skip_while(|l| !l.starts_with("-- Top 30 shaders"))
            .skip(2)
            .take_while(|l| !l.is_empty())
            .count();
        assert_eq!(shader_rows, TOP);
    }

    /// `LARP_GPU_PROFILE_TOP` widens every "top" table (to see the title's
    /// one-dispatch passes under the default cut, e.g. its RT denoisers).
    #[test]
    fn profile_rows_parse_clamp_and_widen_every_top_table() {
        assert_eq!(parse_rows(None), TOP);
        assert_eq!(parse_rows(Some("")), TOP);
        assert_eq!(parse_rows(Some("lots")), TOP);
        assert_eq!(parse_rows(Some("5")), TOP);
        assert_eq!(parse_rows(Some(" 300 ")), 300);
        assert_eq!(parse_rows(Some("999999")), TOP_MOST);
        let c = capture(vec![Run {
            queue: 0,
            list: "title",
            stretches: (0..100u64)
                .map(|i| dispatch(&format!("c{i:03}"), 1, i * 1000, i * 1000 + i + 1))
                .collect(),
        }]);
        let text = render_rows(&c, 80);
        let rows_under = |head: &str| {
            text.lines()
                .skip_while(|l| !l.starts_with(head))
                .skip(2)
                .take_while(|l| l.trim_start().starts_with(|c: char| c.is_ascii_digit()))
                .count()
        };
        assert_eq!(rows_under("-- Top 80 shaders"), 80);
        assert_eq!(rows_under("-- Top 80 pipelines"), 80);
        assert_eq!(rows_under("-- Top 80 individual passes"), 80);
        assert_eq!(render_rows(&c, TOP), render(&c));
    }

    #[test]
    fn render_lays_out_every_section() {
        let c = capture(vec![Run {
            queue: 0,
            list: "title",
            stretches: vec![
                draw("draws 1920x1080, 1 target", "p1", 4, 0, 2500),
                own("Present (incl. Streamline DLSS-G)", 2500, 3000),
            ],
        }]);
        let text = render(&c);
        for needle in [
            "=== gpu_profile: one-frame GPU timestamp capture (frame 7) ===",
            "GPU frame: direct queue 3.000 ms busy",
            "-- Breakdown by category --",
            "Graphics draws (vertex + pixel)",
            "Present + overlay",
            "-- Top 30 shaders by GPU ms",
            "-- Top 30 pipelines (PSOs) by GPU ms --",
            "-- Top 30 individual passes / dispatches by GPU ms --",
            "draws 1920x1080, 1 target",
            "vs aaaa + ps p1",
            "=== gpu_profile: end ===",
        ] {
            assert!(text.contains(needle), "missing {needle:?} in\n{text}");
        }
        // 2.5 ms over 4 draws: 625 us each, 83.3% of the measured 3 ms.
        let row = text
            .lines()
            .find(|l| l.contains(" ps ") && l.contains("p1") && l.contains("625.00"))
            .unwrap();
        assert!(row.contains("83.3%"), "{row}");
    }

    #[test]
    fn compute_table_by_calls_names_the_tail_the_ms_tables_hide() {
        let mut stretches = vec![dispatch("heavy", 1, 0, 5_000)];
        // 40 runs of 25 ~1 us dispatches each: 1,000 calls, 1 ms.
        for i in 0..40u64 {
            let at = 10_000 + i * 100;
            stretches.push(dispatch("tiny", 25, at, at + 25));
        }
        stretches.push(dispatch("mid", 7, 20_000, 20_070));
        stretches.push(draw("draws 1920x1080, 1 target", "p1", 5_000, 30_000, 31_000));
        let text = render(&capture(vec![Run { queue: 0, list: "title", stretches }]));
        let rows: Vec<&str> = text
            .lines()
            .skip_while(|l| !l.starts_with("-- Top 15 compute pipelines by dispatch count"))
            .take_while(|l| !l.is_empty())
            .collect();
        assert!(
            rows[0].contains("(1008 dispatches across 3 compute pipelines)"),
            "{text}"
        );
        assert_eq!(rows.len(), 2 + 3, "{text}");
        assert!(rows[2].contains("1000") && rows[2].contains("99.2%") && rows[2].contains(" 40 ") && rows[2].ends_with("cs tiny"), "{}", rows[2]);
        assert!(rows[2].contains("1.00"), "{}", rows[2]);
        assert!(rows[3].contains("cs mid"), "{}", rows[3]);
        assert!(rows[4].contains("cs heavy"), "{}", rows[4]);
        // Draws stay out of it.
        assert!(!rows.iter().any(|l| l.contains("p1")));
    }

    #[test]
    fn cut_marks_long_names() {
        assert_eq!(cut("abcdef", 4), "abc~");
        assert_eq!(cut("abc", 4), "abc");
    }

    #[test]
    fn inter_list_gaps_sorted_and_rendered() {
        let c = capture(vec![
            Run {
                queue: 0,
                list: "list-a",
                stretches: vec![draw("pass-a", "p1", 1, 1_000, 2_000)],
            },
            Run {
                queue: 0,
                list: "list-b",
                stretches: vec![draw("pass-b", "p2", 1, 5_000, 6_000)],
            },
            Run {
                queue: 0,
                list: "list-c",
                stretches: vec![draw("pass-c", "p3", 1, 7_000, 8_000)],
            },
        ]);
        let s = sum(&c);
        assert_eq!(s.gaps.len(), 2);
        assert!((s.gap_ms[0] - 4.0).abs() < 1e-6);
        assert_eq!(s.gaps[0].before, "list-a");
        assert_eq!(s.gaps[0].after, "list-b");
        assert!((s.gaps[0].ms - 3.0).abs() < 1e-6);
        let text = render(&c);
        assert!(text.contains("-- Top 15 inter-list GPU gaps (direct total 4.000 ms across 2 gaps"));
        assert!(text.contains("list-a"));
        assert!(text.contains("list-b"));
    }

    #[test]
    fn overlap_is_measured_on_one_clock_across_queues() {
        // Direct 0..10 ms; compute 5..15 ms but its counter runs 3,000
        // ticks ahead of the direct queue's, at 2 MHz instead of 1 MHz.
        let mut c = capture(vec![
            Run { queue: 0, list: "g", stretches: vec![draw("pass", "p1", 1, 0, 10_000)] },
            Run { queue: 1, list: "c", stretches: vec![dispatch("cs", 1, 16_000, 36_000)] },
        ]);
        c.hz = [1_000_000, 2_000_000];
        // Both counters read at CPU tick 0 (10 MHz): direct 0, compute 6,000.
        c.calibration = [Some((0, 0)), Some((6_000, 0))];
        c.cpu_hz = 10_000_000;
        let v = overlap(&c).unwrap();
        assert!((v.both_ms - 5.0).abs() < 1e-9, "{v:?}");
        assert!((v.either_ms - 15.0).abs() < 1e-9, "{v:?}");
        let text = render(&c);
        assert!(text.contains("queue overlap: 5.000 ms with both queues running lists (50% of the compute queue's busy time)"), "{text}");
        assert!(text.contains("15.000 ms with either; 5.000 ms of the two queues' busy time saved"), "{text}");
    }

    #[test]
    fn overlap_merges_each_queue_first_and_needs_both_calibrations() {
        let a = vec![(0, 10), (5, 12), (20, 30)];
        let b = vec![(8, 22), (25, 26), (40, 41)];
        // a covers 0..12, 20..30; b 8..22, 25..26, 40..41.
        assert_eq!(both_and_either(a, b), (4 + 2 + 1, 12 + 10 + 14 + 1 + 1 - 7));
        assert_eq!(both_and_either(vec![], vec![(1, 2)]), (0, 1));
        let mut c = capture(vec![Run { queue: 0, list: "g", stretches: vec![draw("pass", "p1", 1, 0, 10)] }]);
        assert_eq!(overlap(&c), None);
        assert!(render(&c).contains("queue overlap: unknown"));
        c.calibration = [Some((0, 0)); 2];
        c.cpu_hz = 1_000_000;
        assert_eq!(overlap(&c), Some(Overlap { both_ms: 0.0, either_ms: 0.01 }));
        assert!(render(&c).contains("queue overlap: none (the compute queue ran no lists)"));
    }
}
