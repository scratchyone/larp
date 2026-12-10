//! The one-frame capture's tables ([`render`]): plain data in, text out,
//! nothing of the card's, so that the sums and the layout are tested on
//! their own.

use std::collections::HashMap;
use std::fmt::Write as _;

/// Rows each "top" table shows.
pub(crate) const TOP: usize = 30;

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
#[derive(Debug, Clone, PartialEq)]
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

/// How a captured list's submission came to its queue
/// (`crate::cardzones::Sending`): the submission's own number (0: not
/// known); the queue's clock just before the call that sent its first
/// lists (0: not read); the waits put on the queue ahead of it
/// (`crate::cardzones::WAIT_` bits); and on the sending thread, from the
/// layer's taking of the submission to that call, the microseconds in all,
/// of them those it stood waiting for flights to land and for what (the
/// longest wait's reason); and the layer's own reads that waited for the
/// card since the queue's send before.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Sent {
    pub(crate) submission: u64,
    pub(crate) clock: u64,
    pub(crate) behind: u8,
    pub(crate) prep_us: u32,
    pub(crate) blocked_us: u32,
    pub(crate) blocked_why: &'static str,
    pub(crate) reads: u32,
    pub(crate) read_us: u32,
}

/// Everything one capture gathered.
#[derive(Debug, Clone, Default)]
pub(crate) struct Capture {
    /// The frame presented when the capture began (the host's count).
    pub(crate) frame: u64,
    pub(crate) runs: Vec<Run>,
    /// How each of `runs` came to its queue, in their order (missing or
    /// default: not known, as for the brackets of the layer's own).
    pub(crate) sent: Vec<Sent>,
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
    /// Of `ms`, how the next list came to the queue ([`gap_cause`]).
    pub(crate) cause: GapCause,
}

/// What a gap before a list was ([`gap_cause`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct GapCause {
    /// When the list's submission was sent is known.
    pub(crate) known: bool,
    /// The two lists are of one submission: the queue had the next.
    pub(crate) inside: bool,
    /// The queue had nothing: the next submission was not sent yet.
    pub(crate) unsent_ms: f64,
    /// Of `unsent_ms`, the layer's preparing of the submission (no more
    /// than all of it), and of that its waits for flights to land.
    pub(crate) layer_ms: f64,
    pub(crate) blocked_ms: f64,
    pub(crate) blocked_why: &'static str,
    /// The layer's own reads that waited for the card meanwhile.
    pub(crate) reads: u32,
    pub(crate) read_ms: f64,
    /// The queue had the list and did not begin it, and the waits it was
    /// told to make ahead of it (`crate::cardzones::WAIT_` bits).
    pub(crate) had_ms: f64,
    pub(crate) behind: u8,
}

impl GapCause {
    /// Of the time the queue had nothing: the time before the layer took
    /// the submission (the title's own, and the layer's calls for it
    /// other than the submission).
    pub(crate) fn before_layer_ms(&self) -> f64 {
        (self.unsent_ms - self.layer_ms).max(0.0)
    }

    fn text(&self) -> String {
        if !self.known {
            return "when it was sent not read".to_owned();
        }
        if self.inside {
            return "lists of one submission: the queue had it".to_owned();
        }
        let mut parts: Vec<String> = Vec::new();
        if self.unsent_ms > 0.0 {
            let mut t = format!("not sent {:.3}: layer preparing {:.3}", self.unsent_ms, self.layer_ms);
            if self.blocked_ms > 0.0 {
                let _ = write!(t, " (waited {:.3} for flights: {})", self.blocked_ms, self.blocked_why);
            }
            let _ = write!(t, ", before the layer's call {:.3}", self.before_layer_ms());
            if self.reads > 0 {
                let _ = write!(t, ", {} own read-back(s) waited {:.3}", self.reads, self.read_ms);
            }
            parts.push(t);
        }
        if self.had_ms > 0.0 {
            parts.push(format!("queue had it {:.3}, {}", self.had_ms, crate::cardzones::behind_name(self.behind)));
        }
        parts.join("; ")
    }
}

/// How the gap from `prev_end` (the end of the list that reached
/// furthest, of submission `prev`) to `start` (the next list's first
/// timestamp, of submission `next`) came about, at `hz` ticks a second:
/// split where the next submission was sent (its clock, clamped into the
/// gap) into the time the queue had nothing and the time it had the list,
/// and the first by the layer's preparing of it.
pub(crate) fn gap_cause(prev: &Sent, next: &Sent, prev_end: u64, start: u64, hz: u64) -> GapCause {
    let gap = start.saturating_sub(prev_end);
    if next.submission != 0 && next.submission == prev.submission {
        return GapCause { known: true, inside: true, had_ms: ms(gap, hz), ..Default::default() };
    }
    if next.clock == 0 {
        return GapCause::default();
    }
    let cut = next.clock.clamp(prev_end, start.max(prev_end));
    let unsent_ms = ms(cut - prev_end, hz);
    let had_ms = ms(start.max(prev_end) - cut, hz);
    let layer_ms = (f64::from(next.prep_us) / 1e3).min(unsent_ms);
    let blocked_ms = (f64::from(next.blocked_us) / 1e3).min(layer_ms);
    GapCause {
        known: true,
        inside: false,
        unsent_ms,
        layer_ms,
        blocked_ms,
        blocked_why: if blocked_ms > 0.0 { next.blocked_why } else { "" },
        reads: next.reads,
        read_ms: f64::from(next.read_us) / 1e3,
        had_ms,
        behind: next.behind,
    }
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

fn programs_text(programs: &[(&'static str, String)]) -> String {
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
        let sent_of = |r: &Run| -> Sent {
            let at = (r as *const Run as usize).wrapping_sub(c.runs.as_ptr() as usize) / std::mem::size_of::<Run>().max(1);
            c.sent.get(at).copied().unwrap_or_default()
        };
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
                        cause: gap_cause(&sent_of(prev_run), &sent_of(run), prev_end, a, hz),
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

fn cut(text: &str, width: usize) -> String {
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
    let s = sum(c);
    let total = s.measured_ms;
    let mut o = String::new();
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
    let _ = writeln!(
        o,
        "measured {:.3} ms in all stretches of both queues (the % columns are of this); {} draws, {} dispatches; \
         timestamps {} of {}; marks dropped (heap full) {}; lists not read back {}",
        total, s.draws, s.dispatches, c.stamps_used, c.stamps_cap, c.marks_dropped, c.lists_missing
    );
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
        "-- Top {TOP} shaders by GPU ms (a stretch's time is credited to every stage of its pipeline, so vs and ps of one draw both carry it) --"
    );
    let _ = writeln!(
        o,
        "{:>3} {:<5} {:<18} {:>5} {:>7} {:>10} {:>10} {:>7}",
        "#", "stage", "hash", "psos", "calls", "total ms", "avg us", "%"
    );
    for (i, r) in s.shaders.iter().take(TOP).enumerate() {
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
    let _ = writeln!(o, "-- Top {TOP} pipelines (PSOs) by GPU ms --");
    let _ = writeln!(
        o,
        "{:>3} {:<8} {:>7} {:>6} {:>10} {:>10} {:>7}  programs",
        "#", "kind", "calls", "runs", "total ms", "avg us", "%"
    );
    for (i, r) in s.pipelines.iter().take(TOP).enumerate() {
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
    let _ = writeln!(o);
    let _ = writeln!(
        o,
        "-- Top {TOP} individual passes / dispatches by GPU ms --"
    );
    let _ = writeln!(
        o,
        "{:>3} {:<7} {:<10} {:<40} {:>6} {:>5} {:>9} {:>7}  heaviest pipeline",
        "#", "queue", "category", "pass / work", "calls", "psos", "ms", "%"
    );
    for (i, r) in s.passes.iter().take(TOP).enumerate() {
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
        for queue in 0..2 {
            let gaps: Vec<&GapRow> = s.gaps.iter().filter(|g| g.queue == queue).collect();
            if gaps.is_empty() {
                continue;
            }
            let sum = |f: &dyn Fn(&GapCause) -> f64| gaps.iter().map(|g| f(&g.cause)).sum::<f64>();
            let unknown: f64 = gaps.iter().filter(|g| !g.cause.known).map(|g| g.ms).sum();
            let _ = writeln!(
                o,
                "{} queue gaps by how the next list came: no submission sent yet {:.3} ms (the layer preparing it {:.3}, of that \
                 waiting for flights to land {:.3}; before the layer took it {:.3}); the queue had the list {:.3} ms (lists of one \
                 submission {:.3}); when it was sent not read {:.3} ms",
                QUEUES[queue],
                sum(&|c| c.unsent_ms),
                sum(&|c| c.layer_ms),
                sum(&|c| c.blocked_ms),
                sum(&|c| c.before_layer_ms()),
                sum(&|c| c.had_ms),
                sum(&|c| if c.inside { c.had_ms } else { 0.0 }),
                unknown,
            );
        }
        let _ = writeln!(
            o,
            "{:>3} {:<7} {:>9}  {:<36} -> {:<36}  {}",
            "#", "queue", "gap ms", "before", "after", "how the next list came (ms)"
        );
        for (i, g) in s.gaps.iter().take(15).enumerate() {
            let _ = writeln!(
                o,
                "{:>3} {:<7} {:>9.3}  {:<36} -> {:<36}  {}",
                i + 1,
                QUEUES[g.queue.min(1)],
                g.ms,
                cut(&g.before, 36),
                cut(&g.after, 36),
                g.cause.text(),
            );
        }
    }
    let _ = writeln!(o, "=== gpu_profile: end ===");
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(pass: &str, ps: &str, calls: u32, start: u64, end: u64) -> Stretch {
        Stretch {
            name: format!("draws: vs aaaa + ps {ps}"),
            kind: Some(Kind::Vertex),
            pass: Some(pass.to_owned()),
            programs: vec![("vs", "aaaa".to_owned()), ("ps", ps.to_owned())],
            calls,
            start,
            end,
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

    fn sent(submission: u64, clock: u64) -> Sent {
        Sent { submission, clock, ..Default::default() }
    }

    #[test]
    fn gap_split_where_the_next_submission_was_sent() {
        // Gap 1000..2200 us; sent at 1900: 0.9 ms with nothing on the queue,
        // 0.3 ms the queue had it behind a wait for the copy queue.
        let next = Sent {
            behind: crate::cardzones::WAIT_COPY,
            prep_us: 700,
            blocked_us: 500,
            blocked_why: "title memory read",
            ..sent(2, 1_900)
        };
        let c = gap_cause(&sent(1, 500), &next, 1_000, 2_200, 1_000_000);
        assert!(c.known && !c.inside);
        assert!((c.unsent_ms - 0.9).abs() < 1e-9);
        assert!((c.had_ms - 0.3).abs() < 1e-9);
        assert!((c.layer_ms - 0.7).abs() < 1e-9);
        assert!((c.blocked_ms - 0.5).abs() < 1e-9);
        assert!((c.before_layer_ms() - 0.2).abs() < 1e-9);
        assert_eq!(c.blocked_why, "title memory read");
        let text = c.text();
        assert!(text.contains("not sent 0.900: layer preparing 0.700 (waited 0.500 for flights: title memory read)"));
        assert!(text.contains("queue had it 0.300, behind a wait for the copy queue"));
    }

    #[test]
    fn gap_layer_time_is_capped_by_the_idle_time() {
        // The layer took the submission long before the queue ran dry: only
        // the idle part is the layer's, and nothing is left for the title.
        let next = Sent { prep_us: 5_000, blocked_us: 4_000, blocked_why: "x", ..sent(3, 1_400) };
        let c = gap_cause(&sent(2, 10), &next, 1_000, 1_400, 1_000_000);
        assert!((c.unsent_ms - 0.4).abs() < 1e-9);
        assert!((c.layer_ms - 0.4).abs() < 1e-9);
        assert!((c.blocked_ms - 0.4).abs() < 1e-9);
        assert_eq!(c.before_layer_ms(), 0.0);
        assert_eq!(c.had_ms, 0.0);
    }

    #[test]
    fn gap_sent_before_the_queue_ran_dry_is_all_had() {
        // Sent at 800, before the list ahead ended at 1000: the clock is
        // clamped into the gap, and the whole gap is the queue's to explain.
        let next = Sent { behind: crate::cardzones::WAIT_OTHER, ..sent(4, 800) };
        let c = gap_cause(&sent(3, 1), &next, 1_000, 1_250, 1_000_000);
        assert_eq!(c.unsent_ms, 0.0);
        assert!((c.had_ms - 0.25).abs() < 1e-9);
        assert_eq!(c.text(), "queue had it 0.250, behind a wait for the other queue");
    }

    #[test]
    fn gap_inside_one_submission_and_unknown() {
        let inside = gap_cause(&sent(5, 100), &sent(5, 100), 1_000, 1_100, 1_000_000);
        assert!(inside.known && inside.inside);
        assert!((inside.had_ms - 0.1).abs() < 1e-9);
        let unknown = gap_cause(&sent(5, 100), &Sent::default(), 1_000, 1_100, 1_000_000);
        assert!(!unknown.known);
        assert_eq!(unknown.text(), "when it was sent not read");
    }

    #[test]
    fn gaps_carry_their_runs_sends_and_render_the_split() {
        let mut c = capture(vec![
            Run {
                queue: 0,
                list: "layer: copies back behind the lists",
                stretches: vec![own("layer: copies back behind the lists", 1_000, 2_000)],
            },
            Run {
                queue: 0,
                list: "layer: uploads into texture objects",
                stretches: vec![own("layer: uploads into texture objects", 2_176, 2_200)],
            },
        ]);
        c.sent = vec![
            sent(10, 900),
            Sent { prep_us: 1_100, blocked_us: 1_000, blocked_why: "title memory read", ..sent(11, 2_150) },
        ];
        let s = sum(&c);
        assert_eq!(s.gaps.len(), 1);
        let g = &s.gaps[0].cause;
        assert!((g.unsent_ms - 1.150).abs() < 1e-9);
        assert!((g.layer_ms - 1.100).abs() < 1e-9);
        assert!((g.had_ms - 0.026).abs() < 1e-9);
        let text = render(&c);
        assert!(text.contains("direct queue gaps by how the next list came: no submission sent yet 1.150 ms"));
        assert!(text.contains("waited 1.000 for flights: title memory read"));
        assert!(text.contains("queue had it 0.026, no wait put on the queue"));
    }
}
