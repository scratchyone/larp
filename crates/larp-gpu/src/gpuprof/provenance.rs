//! Which translator generation made the work of a captured frame.
//!
//! Every host pipeline carries its [`Provenance`]: made from the running
//! translator's code ([`Generation::NewGen`], keyed by that translator's id,
//! `crate::shader_cache::translator_id`), or served from an older
//! translator's ABI-compatible `.plib` entry while its new code compiles in
//! the background ([`Generation::FallbackOldGen`], keyed by that entry's
//! name; `crate::pipeline::rolling`).
//!
//! A capture counts, for each draw and dispatch it records, the generation
//! of the pipeline bound for it (`crate::cardzones::draw`): a stretch keeps
//! the generation of the pipeline it was marked for and the calls of any
//! fallback pipeline recorded under it ([`super::report::Stretch`]). Every
//! host pipeline that came into use (made, or swapped in place of another)
//! is written down with the time ([`came_live`]), so the capture also says
//! what changed in the retrospective's window and its own frame
//! ([`changes_between`]). [`Summary`] sums it all and decides whether the
//! frame provably ran on new-gen code alone ([`Summary::valid`]).

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use super::report::Capture;

/// Fallback pipelines the summary line names.
pub(crate) const TOP: usize = 10;
/// Created or swapped pipelines the detail lines name.
pub(crate) const LISTED: usize = 100;
/// How long changes are kept: twice the retrospective's window.
const KEEP_US: u64 = 2 * super::retro::WINDOW.as_micros() as u64;
/// Changes kept at most (older ones beyond it are counted as lost).
const CAP: usize = 1 << 16;

/// The translator generation of a host pipeline's code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Generation {
    /// The running translator's code.
    NewGen,
    /// An older translator's PSO, served until the rolling upgrade swaps in
    /// the new one.
    FallbackOldGen,
}

impl Generation {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Generation::NewGen => "new-gen",
            Generation::FallbackOldGen => "fallback-old-gen",
        }
    }
}

/// A host pipeline's generation and what identifies its code's maker: the
/// running translator's id for new-gen, the old `.plib` entry's name for a
/// fallback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Provenance {
    pub(crate) generation: Generation,
    pub(crate) key: Arc<str>,
}

impl Provenance {
    /// Made from the running translator's code.
    pub(crate) fn new_gen() -> Provenance {
        Provenance {
            generation: Generation::NewGen,
            key: crate::shader_cache::translator_id(),
        }
    }

    /// Served from an older translator's `.plib` entry `plib_name` (its
    /// name kept only while [`tracking`]).
    pub(crate) fn old_gen(plib_name: &str) -> Provenance {
        static NONE: OnceLock<Arc<str>> = OnceLock::new();
        Provenance {
            generation: Generation::FallbackOldGen,
            key: if tracking() {
                Arc::from(format!("plib:{plib_name}"))
            } else {
                NONE.get_or_init(|| Arc::from("plib")).clone()
            },
        }
    }

    pub(crate) fn is_new_gen(&self) -> bool {
        self.generation == Generation::NewGen
    }
}

/// A host pipeline's programs as the report names them (`cs 1234...`,
/// `vs ... + ps ...`), or its name when it has none.
pub(crate) fn programs_of(p: &crate::pipeline::host::HostPipeline) -> String {
    if p.stages.is_empty() {
        return p.name.to_string();
    }
    p.stages
        .iter()
        .map(|s| format!("{} {}", super::tag(s.shader.stage), s.shader.hash))
        .collect::<Vec<_>>()
        .join(" + ")
}

// ----------------------------------------------------------------------------
// Pipelines coming into use

/// How a host pipeline came into use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Change {
    /// Made where there was none (first make, again after an eviction, or a
    /// variant).
    Created,
    /// Put in place of a live one (a rolling upgrade or a reload).
    Swapped,
}

/// One host pipeline coming into use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Event {
    /// `crate::host::now_us` when it did.
    pub(crate) at_us: u64,
    pub(crate) change: Change,
    pub(crate) generation: Generation,
    pub(crate) programs: String,
}

static EVENTS: Mutex<VecDeque<Event>> = Mutex::new(VecDeque::new());
/// Changes pushed out by [`CAP`] while younger than [`KEEP_US`], and the
/// time of the last of them.
static LOST: AtomicU64 = AtomicU64::new(0);
static LOST_AT_US: AtomicU64 = AtomicU64::new(0);

/// `LARP_GPU_PROFILE_PROVENANCE=1` (opt-in): pipelines coming into use are
/// written down for the captures' provenance line. Off, nothing is kept and
/// a capture's window says nothing of them (its line is not VALID).
pub(crate) fn tracking() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    TRACKING_ASKED.load(Relaxed)
        || *ON.get_or_init(|| std::env::var("LARP_GPU_PROFILE_PROVENANCE").is_ok_and(|v| v.trim() == "1"))
}

/// [`tracking`] on whatever the environment says (tests).
static TRACKING_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
pub(crate) fn track() {
    TRACKING_ASKED.store(true, Relaxed);
}

/// `p` came into use now.
pub(crate) fn came_live(change: Change, p: &crate::pipeline::host::HostPipeline) {
    if !tracking() {
        return;
    }
    note(Event {
        at_us: crate::host::now_us(),
        change,
        generation: p.provenance.generation,
        programs: programs_of(p),
    });
}

fn note(event: Event) {
    let mut events = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    let stale = event.at_us.saturating_sub(KEEP_US);
    while events.front().is_some_and(|e| e.at_us < stale) {
        events.pop_front();
    }
    if events.len() >= CAP
        && let Some(lost) = events.pop_front()
    {
        LOST.fetch_add(1, Relaxed);
        LOST_AT_US.fetch_max(lost.at_us, Relaxed);
    }
    events.push_back(event);
}

/// What came into use between `from_us` and `to_us` (both included).
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Changes {
    pub(crate) from_us: u64,
    pub(crate) to_us: u64,
    pub(crate) created: Vec<Event>,
    pub(crate) swapped: Vec<Event>,
    /// Changes pushed out of the record since the start, when the last of
    /// them fell in the window (0 otherwise).
    pub(crate) lost: u64,
}

pub(crate) fn changes_between(from_us: u64, to_us: u64) -> Changes {
    let events = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    let lost = LOST.load(Relaxed);
    let mut out = Changes {
        from_us,
        to_us,
        lost: if lost > 0 && LOST_AT_US.load(Relaxed) >= from_us {
            lost
        } else {
            0
        },
        ..Default::default()
    };
    for e in events
        .iter()
        .filter(|e| (from_us..=to_us).contains(&e.at_us))
    {
        match e.change {
            Change::Created => out.created.push(e.clone()),
            Change::Swapped => out.swapped.push(e.clone()),
        }
    }
    out
}

// ----------------------------------------------------------------------------
// The sums

/// A fallback pipeline whose draws or dispatches ran in the frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct FallbackRow {
    pub(crate) programs: String,
    pub(crate) calls: u64,
    /// The GPU time of the stretches marked for it.
    pub(crate) ms: f64,
}

/// The capture's provenance.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Summary {
    pub(crate) new_calls: u64,
    pub(crate) total_calls: u64,
    /// Stretches of a new-gen pipeline with no fallback call recorded under them.
    pub(crate) new_ms: f64,
    /// All draw and dispatch stretches, both queues.
    pub(crate) total_ms: f64,
    /// Of `total_ms - new_ms`: stretches of a new-gen pipeline that also
    /// hold fallback calls (marks past a full heap), or with no generation.
    pub(crate) mixed_ms: f64,
    /// Every fallback pipeline that ran, most GPU time first.
    pub(crate) fallback: Vec<FallbackRow>,
    pub(crate) changes: Option<Changes>,
    /// Marks dropped and lists not read back: work the sums cannot see.
    pub(crate) marks_dropped: u64,
    pub(crate) lists_missing: u64,
}

impl Summary {
    pub(crate) fn of(c: &Capture) -> Summary {
        let mut s = Summary {
            changes: c.window.clone(),
            marks_dropped: c.marks_dropped,
            lists_missing: c.lists_missing,
            ..Default::default()
        };
        let mut rows: HashMap<String, FallbackRow> = HashMap::new();
        for run in &c.runs {
            let hz = c.hz[run.queue.min(1)];
            for x in run.stretches.iter().filter(|x| x.kind.is_some()) {
                let t = x.end.saturating_sub(x.start) as f64 * 1e3 / hz.max(1) as f64;
                let calls = u64::from(x.calls);
                let old: u64 = x
                    .fallback
                    .iter()
                    .map(|(_, n)| u64::from(*n))
                    .sum::<u64>()
                    .min(calls);
                s.total_calls += calls;
                s.new_calls += calls - old;
                s.total_ms += t;
                match x.generation {
                    Some(Generation::NewGen) if old == 0 => s.new_ms += t,
                    Some(Generation::FallbackOldGen) => {}
                    _ => s.mixed_ms += t,
                }
                let own = (x.generation == Some(Generation::FallbackOldGen)).then(|| {
                    if x.programs.is_empty() {
                        x.name.clone()
                    } else {
                        super::report::programs_text(&x.programs)
                    }
                });
                if let Some(own) = own {
                    let row = rows.entry(own.clone()).or_insert_with(|| FallbackRow {
                        programs: own,
                        ..Default::default()
                    });
                    row.ms += t;
                }
                for (programs, n) in &x.fallback {
                    let row = rows.entry(programs.clone()).or_insert_with(|| FallbackRow {
                        programs: programs.clone(),
                        ..Default::default()
                    });
                    row.calls += u64::from(*n);
                }
            }
        }
        s.fallback = rows.into_values().collect();
        s.fallback.sort_by(|a, b| {
            b.ms.total_cmp(&a.ms)
                .then_with(|| b.calls.cmp(&a.calls))
                .then_with(|| a.programs.cmp(&b.programs))
        });
        s
    }

    fn created(&self) -> usize {
        self.changes.as_ref().map_or(0, |c| c.created.len())
    }

    fn swapped(&self) -> usize {
        self.changes.as_ref().map_or(0, |c| c.swapped.len())
    }

    /// Every draw and dispatch and all their GPU time on new-gen pipelines,
    /// none made or swapped in the window, and nothing the sums cannot see.
    pub(crate) fn valid(&self) -> bool {
        self.reasons().is_empty()
    }

    /// Why the frame is not [`Summary::valid`].
    pub(crate) fn reasons(&self) -> Vec<String> {
        let mut why = Vec::new();
        if self.total_calls == 0 {
            why.push("no draws or dispatches captured".to_owned());
        }
        if !self.fallback.is_empty() {
            let named: Vec<String> = self
                .fallback
                .iter()
                .take(TOP)
                .map(|r| {
                    format!(
                        "{} ({} calls, {:.3} ms, {} of shader ms)",
                        r.programs,
                        r.calls,
                        r.ms,
                        pct_text(r.ms, self.total_ms)
                    )
                })
                .collect();
            let more = self.fallback.len().saturating_sub(TOP);
            why.push(format!(
                "fallback_hashes={}{}",
                named.join(", "),
                if more > 0 {
                    format!(" (+{more} more)")
                } else {
                    String::new()
                }
            ));
        }
        if self.new_calls != self.total_calls && self.fallback.is_empty() {
            why.push(format!(
                "{} calls not on new-gen",
                self.total_calls - self.new_calls
            ));
        }
        if self.mixed_ms > 0.0 {
            why.push(format!(
                "{:.3} ms in stretches not wholly new-gen",
                self.mixed_ms
            ));
        }
        if let Some(c) = &self.changes {
            if !c.created.is_empty() {
                why.push(format!("created_hashes={}", events_text(&c.created, TOP)));
            }
            if !c.swapped.is_empty() {
                why.push(format!("swapped_hashes={}", events_text(&c.swapped, TOP)));
            }
            if c.lost > 0 {
                why.push(format!("{} pipeline changes not kept", c.lost));
            }
        } else {
            why.push("no mid-window record".to_owned());
        }
        if self.marks_dropped > 0 || self.lists_missing > 0 {
            why.push(format!(
                "incomplete capture (marks dropped {}, lists not read back {})",
                self.marks_dropped, self.lists_missing
            ));
        }
        why
    }

    /// The one line `gpu-profile-latest.txt` gives it.
    pub(crate) fn line(&self) -> String {
        let reasons = self.reasons();
        format!(
            "provenance: new-gen {}/{} calls ({}), {:.3}/{:.3} ms ({}); mid-window created={} swapped={} [{}]",
            self.new_calls,
            self.total_calls,
            pct_text_exact(self.new_calls, self.total_calls),
            self.new_ms,
            self.total_ms,
            pct_text(self.new_ms, self.total_ms),
            self.created(),
            self.swapped(),
            if reasons.is_empty() {
                "VALID".to_owned()
            } else {
                format!("INVALID: {}", reasons.join("; "))
            }
        )
    }

    /// The line and, under it, every fallback pipeline and change in full.
    pub(crate) fn render(&self) -> String {
        let mut o = String::new();
        let _ = writeln!(o, "{}", self.line());
        if let Some(c) = &self.changes {
            let _ = writeln!(
                o,
                "  window: {:.3} s (the retrospective's {} s and the captured frame)",
                c.to_us.saturating_sub(c.from_us) as f64 / 1e6,
                super::retro::WINDOW.as_secs()
            );
        }
        for (i, r) in self.fallback.iter().enumerate() {
            let _ = writeln!(
                o,
                "  fallback #{} {}: {} calls, {:.3} ms ({} of shader ms)",
                i + 1,
                r.programs,
                r.calls,
                r.ms,
                pct_text(r.ms, self.total_ms)
            );
        }
        if let Some(c) = &self.changes {
            for (what, list) in [("created", &c.created), ("swapped", &c.swapped)] {
                for e in list.iter().take(LISTED) {
                    let _ = writeln!(
                        o,
                        "  {what} {:.3} s before the window's end: {} ({})",
                        c.to_us.saturating_sub(e.at_us) as f64 / 1e6,
                        e.programs,
                        e.generation.label()
                    );
                }
                if list.len() > LISTED {
                    let _ = writeln!(o, "  {what}: {} more not listed", list.len() - LISTED);
                }
            }
        }
        o
    }
}

fn events_text(events: &[Event], top: usize) -> String {
    let mut named: Vec<&str> = Vec::new();
    for e in events {
        if !named.contains(&e.programs.as_str()) {
            named.push(&e.programs);
        }
    }
    let more = named.len().saturating_sub(top);
    format!(
        "{}{}",
        named[..named.len().min(top)].join(", "),
        if more > 0 {
            format!(" (+{more} more)")
        } else {
            String::new()
        }
    )
}

/// A share with one decimal that reads 100.0% only when it is whole.
fn pct_text(part: f64, whole: f64) -> String {
    if whole <= 0.0 {
        return "0.0%".to_owned();
    }
    let p = part * 100.0 / whole;
    if part >= whole {
        "100.0%".to_owned()
    } else {
        format!("{:.1}%", p.min(99.9))
    }
}

fn pct_text_exact(part: u64, whole: u64) -> String {
    if whole == 0 {
        return "0.0%".to_owned();
    }
    if part == whole {
        return "100.0%".to_owned();
    }
    format!("{:.1}%", (part as f64 * 100.0 / whole as f64).min(99.9))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpuprof::report::{Kind, Run, Stretch};

    fn stretch(
        kind: Kind,
        programs: &str,
        generation: Generation,
        calls: u32,
        start: u64,
        end: u64,
    ) -> Stretch {
        let programs: Vec<(&'static str, String)> = programs
            .split(" + ")
            .map(|p| {
                let (stage, hash) = p.split_once(' ').unwrap();
                let stage: &'static str = match stage {
                    "cs" => "cs",
                    "vs" => "vs",
                    "ps" => "ps",
                    "ms" => "ms",
                    _ => unreachable!(),
                };
                (stage, hash.to_owned())
            })
            .collect();
        let fallback = if generation == Generation::FallbackOldGen {
            vec![(crate::gpuprof::report::programs_text(&programs), calls)]
        } else {
            Vec::new()
        };
        Stretch {
            name: programs
                .iter()
                .map(|(s, h)| format!("{s} {h}"))
                .collect::<Vec<_>>()
                .join(" + "),
            kind: Some(kind),
            pass: None,
            programs,
            calls,
            start,
            end,
            generation: Some(generation),
            fallback,
            ..Default::default()
        }
    }

    fn own(name: &str, start: u64, end: u64) -> Stretch {
        Stretch {
            name: name.to_owned(),
            kind: None,
            calls: 1,
            start,
            end,
            ..Default::default()
        }
    }

    /// 1 MHz: a tick is a microsecond.
    fn capture(stretches: Vec<Stretch>, changes: Changes) -> Capture {
        Capture {
            frame: 7,
            runs: vec![Run {
                queue: 0,
                list: "title",
                stretches,
            }],
            hz: [1_000_000; 2],
            stamps_cap: crate::gpuprof::STAMPS,
            window: Some(changes),
            ..Default::default()
        }
    }

    fn quiet() -> Changes {
        Changes {
            from_us: 0,
            to_us: 6_033_000,
            ..Default::default()
        }
    }

    #[test]
    fn all_new_gen_and_nothing_changed_is_valid() {
        let c = capture(
            vec![
                stretch(Kind::Compute, "cs 1111", Generation::NewGen, 3, 0, 1000),
                stretch(
                    Kind::Mesh,
                    "ms 2222 + ps 3333",
                    Generation::NewGen,
                    40,
                    1000,
                    3000,
                ),
                own("Present (incl. Streamline DLSS-G)", 3000, 4000),
            ],
            quiet(),
        );
        let s = Summary::of(&c);
        assert_eq!((s.new_calls, s.total_calls), (43, 43));
        assert_eq!((s.new_ms, s.total_ms), (3.0, 3.0));
        assert!(s.valid(), "{:?}", s.reasons());
        assert_eq!(
            s.line(),
            "provenance: new-gen 43/43 calls (100.0%), 3.000/3.000 ms (100.0%); mid-window created=0 swapped=0 [VALID]"
        );
        let text = crate::gpuprof::report::render(&c);
        assert!(text.contains("[VALID]"), "{text}");
    }

    #[test]
    fn one_fallback_draw_is_invalid_and_named_with_its_share() {
        let c = capture(
            vec![
                stretch(Kind::Compute, "cs 1111", Generation::NewGen, 999, 0, 3000),
                stretch(
                    Kind::Vertex,
                    "vs aaaa + ps bbbb",
                    Generation::FallbackOldGen,
                    1,
                    3000,
                    4000,
                ),
            ],
            quiet(),
        );
        let s = Summary::of(&c);
        assert_eq!((s.new_calls, s.total_calls), (999, 1000));
        assert_eq!((s.new_ms, s.total_ms), (3.0, 4.0));
        assert!(!s.valid());
        assert_eq!(
            s.fallback,
            vec![FallbackRow {
                programs: "vs aaaa + ps bbbb".to_owned(),
                calls: 1,
                ms: 1.0
            }]
        );
        let line = s.line();
        assert!(
            line.starts_with(
                "provenance: new-gen 999/1000 calls (99.9%), 3.000/4.000 ms (75.0%); mid-window created=0 swapped=0 [INVALID: "
            ),
            "{line}"
        );
        assert!(
            line.contains(
                "fallback_hashes=vs aaaa + ps bbbb (1 calls, 1.000 ms, 25.0% of shader ms)"
            ),
            "{line}"
        );
    }

    #[test]
    fn calls_folded_under_a_new_gen_mark_still_count_as_fallback() {
        let mut lead = stretch(Kind::Compute, "cs 1111", Generation::NewGen, 5, 0, 2000);
        lead.fallback.push(("cs dead".to_owned(), 1));
        let s = Summary::of(&capture(vec![lead], quiet()));
        assert_eq!((s.new_calls, s.total_calls), (4, 5));
        assert_eq!((s.new_ms, s.mixed_ms), (0.0, 2.0));
        assert_eq!(s.fallback[0].programs, "cs dead");
        assert_eq!(s.fallback[0].calls, 1);
        assert!(!s.valid());
        assert!(s.line().contains("0.000/2.000 ms (0.0%)"), "{}", s.line());
    }

    #[test]
    fn a_share_short_of_whole_never_reads_100_percent() {
        assert_eq!(pct_text_exact(99_999, 100_000), "99.9%");
        assert_eq!(pct_text(9.9999, 10.0), "99.9%");
        assert_eq!(pct_text_exact(5, 5), "100.0%");
    }

    fn event(at_us: u64, change: Change, programs: &str) -> Event {
        Event {
            at_us,
            change,
            generation: Generation::NewGen,
            programs: programs.to_owned(),
        }
    }

    #[test]
    fn a_pipeline_created_or_swapped_in_the_window_is_invalid() {
        let all_new = || {
            vec![stretch(
                Kind::Compute,
                "cs 1111",
                Generation::NewGen,
                3,
                0,
                1000,
            )]
        };
        let created = Changes {
            created: vec![event(10, Change::Created, "cs 4444")],
            ..quiet()
        };
        let s = Summary::of(&capture(all_new(), created));
        assert!(!s.valid());
        let line = s.line();
        assert!(
            line.contains("mid-window created=1 swapped=0 [INVALID: created_hashes=cs 4444]"),
            "{line}"
        );

        let swapped = Changes {
            swapped: vec![event(20, Change::Swapped, "ms 5555 + ps 6666")],
            ..quiet()
        };
        let s = Summary::of(&capture(all_new(), swapped));
        assert!(!s.valid());
        let line = s.line();
        assert!(
            line.contains(
                "mid-window created=0 swapped=1 [INVALID: swapped_hashes=ms 5555 + ps 6666]"
            ),
            "{line}"
        );
        assert!(s.render().contains("swapped "), "{}", s.render());
    }

    #[test]
    fn an_incomplete_capture_or_none_at_all_is_not_valid() {
        let mut c = capture(
            vec![stretch(
                Kind::Compute,
                "cs 1111",
                Generation::NewGen,
                3,
                0,
                1000,
            )],
            quiet(),
        );
        c.marks_dropped = 2;
        assert!(!Summary::of(&c).valid());
        let empty = capture(Vec::new(), quiet());
        assert!(
            Summary::of(&empty)
                .line()
                .contains("INVALID: no draws or dispatches captured")
        );
    }

    #[test]
    fn changes_kept_are_found_by_their_window() {
        let base = crate::host::now_us();
        note(event(base, Change::Created, "cs window-test-a"));
        note(event(base + 500, Change::Swapped, "cs window-test-b"));
        note(event(base + 9_000, Change::Created, "cs window-test-c"));
        let c = changes_between(base, base + 1_000);
        let names = |l: &[Event]| {
            l.iter()
                .map(|e| e.programs.clone())
                .filter(|p| p.contains("window-test"))
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&c.created), vec!["cs window-test-a"]);
        assert_eq!(names(&c.swapped), vec!["cs window-test-b"]);
    }
}
