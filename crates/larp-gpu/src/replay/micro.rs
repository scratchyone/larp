//! The micro-bench (HOME-3151, SCR-1744): one title draw or dispatch of a
//! capture, timed and compared on its own.
//!
//! `larp replay <cap> --micro <selectors>` plays the capture as `larp
//! replay` does, up to the selected call. The call is then run where the
//! frame has it, in the title's own host list, with the pipeline, root
//! signature, heaps, root arguments, targets and resource contents of that
//! moment in the frame. Nothing is copied out and bound again: the
//! capture's prefix *is* the snapshot. So a program that picks views from
//! the heap by index, or reads title memory by address, sees exactly what
//! it saw in the frame.
//!
//! Which call ([`Selector`], `;` between several):
//! - `frame=F,nth=N`: the call with index N (from 0) among the title calls
//!   that reach the host in frame F (frames counted as `larp replay` does:
//!   presents played so far). With `kind=dispatch|draw|indexed|mesh`, N
//!   counts only that kind.
//! - `program=<16 hex>` (or a bare hash), with `occurrence=K` (default 0)
//!   and `frame=F` (counting from frame F on): the K-th call whose pipeline
//!   runs that program in any stage.
//!
//! What is done at the call (`--micro-arm`, [`Arm`]):
//! - `time` (default): the call once with a timestamp on either side
//!   (in the frame, not isolated: the first sample), then a global barrier,
//!   then `--micro-reps` times the call, each followed by a global barrier
//!   and a timestamp. A sample is the time between two timestamps: one
//!   call, run alone, plus the barrier's drain. `micro.tsv` gets the
//!   median, p10, p90, min, max, mean and deviation in µs;
//!   `micro-samples.tsv` every sample. The repeats change what a
//!   read-modify-write program leaves, so the frame's work after the call
//!   sees N + 1 runs of it: timing only.
//! - `pre`: the call is not run. `run`: the call runs once. With either,
//!   the call's list is cut right after it: the list's later records play
//!   only their close, and the submission that holds it is played with its
//!   lists after it left out. Then the player stops, the card drains and
//!   every piece of title state the card holds is hashed
//!   (`micro-oracle.tsv`, as `super::card::snapshot` sees it). With
//!   `--micro-base <pre's output>`, the pieces whose hash differs from the
//!   base's are also written whole into `micro.pack`: the call's writes.
//! - `list`: no call is touched; `calls.tsv` lists every call of the frames
//!   played (frame, index, kind, programs, arguments, queue), to pick from.
//!
//! A shader to swap in (`--micro-variant <folder>`, laid out as the
//! replacement folder, `crate::shader_replace`): at a selected call whose
//! pipeline runs one of the folder's programs, its pipeline is made again
//! with the folder's replacements (`crate::pipeline::hotreload`), which are
//! then taken back, so the rest of the frame runs as before. The variant's
//! pipeline must have the bound root signature (a replacement binds a part
//! of the translation's interface, so it does). In `time` the call runs A
//! and B in turn, in blocks of `--micro-block`, `--micro-reps` each: one
//! replay times every selector and its variant. In `run` the call runs B.
//! `larp replay-micro-diff` compares outputs ([`compare`], [`timing_compare`]).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface as _;

use super::card::{self, Key, Sink};
use crate::host::HostList;

/// What kind of call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Dispatch = 0,
    Draw = 1,
    Indexed = 2,
    Mesh = 3,
}

impl Kind {
    pub const ALL: [Kind; 4] = [Kind::Dispatch, Kind::Draw, Kind::Indexed, Kind::Mesh];

    pub fn name(self) -> &'static str {
        match self {
            Kind::Dispatch => "dispatch",
            Kind::Draw => "draw",
            Kind::Indexed => "indexed",
            Kind::Mesh => "mesh",
        }
    }

    pub fn parse(text: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.name() == text)
    }
}

/// Which call to take.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Selector {
    /// With `nth`: the frame. With `program`: the first frame counted.
    pub frame: Option<u64>,
    pub nth: Option<u64>,
    pub kind: Option<Kind>,
    /// A program's hash (16 hex digits, lower case).
    pub program: Option<String>,
    pub occurrence: u64,
}

impl Selector {
    /// The selector as it is written.
    pub fn text(&self) -> String {
        let mut parts = Vec::new();
        if let Some(p) = &self.program {
            parts.push(format!("program={p}"));
        }
        if let Some(f) = self.frame {
            parts.push(format!("frame={f}"));
        }
        if let Some(k) = self.kind {
            parts.push(format!("kind={}", k.name()));
        }
        if let Some(n) = self.nth {
            parts.push(format!("nth={n}"));
        }
        if self.program.is_some() && self.occurrence != 0 {
            parts.push(format!("occurrence={}", self.occurrence));
        }
        parts.join(",")
    }

    /// The last frame the selector can be met in, if it says.
    pub fn last_frame(&self) -> Option<u64> {
        if self.nth.is_some() { self.frame } else { None }
    }
}

fn is_hash(text: &str) -> bool {
    text.len() == 16 && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Parses `sel;sel;...`, each `key=value,...` or a bare program hash.
pub fn parse_selectors(text: &str) -> anyhow::Result<Vec<Selector>> {
    let mut out = Vec::new();
    for part in text.split([';', '\n']).map(str::trim).filter(|p| !p.is_empty()) {
        let mut s = Selector::default();
        for field in part.split(',').map(str::trim).filter(|f| !f.is_empty()) {
            let (k, v) = match field.split_once('=') {
                Some((k, v)) => (k.trim(), v.trim()),
                None if is_hash(field) => ("program", field),
                None => anyhow::bail!("micro: {field:?} is not key=value (frame, nth, kind, program, occurrence)"),
            };
            let num = |v: &str| v.parse::<u64>().map_err(|_| anyhow::anyhow!("micro: {k}={v:?} is not a number"));
            match k {
                "frame" => s.frame = Some(num(v)?),
                "nth" => s.nth = Some(num(v)?),
                "occurrence" => s.occurrence = num(v)?,
                "kind" => s.kind = Some(Kind::parse(v).ok_or_else(|| anyhow::anyhow!("micro: no kind {v:?} (dispatch, draw, indexed, mesh)"))?),
                "program" => {
                    let v = v.strip_prefix("0x").unwrap_or(v).to_ascii_lowercase();
                    anyhow::ensure!(is_hash(&v), "micro: program={v:?} is not 16 hex digits");
                    s.program = Some(v);
                }
                _ => anyhow::bail!("micro: no field {k:?} (frame, nth, kind, program, occurrence)"),
            }
        }
        match (&s.program, s.nth, s.frame) {
            (None, Some(_), Some(_)) | (Some(_), None, _) => {}
            (None, _, _) => anyhow::bail!("micro: {part:?} needs frame= and nth=, or program="),
            (Some(_), Some(_), _) => anyhow::bail!("micro: {part:?}: program= counts with occurrence=, not nth="),
        }
        out.push(s);
    }
    anyhow::ensure!(!out.is_empty(), "micro: no selector");
    Ok(out)
}

/// What is done at the selected calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    List,
    Time,
    Pre,
    Run,
}

impl Arm {
    pub fn parse(text: &str) -> Option<Arm> {
        match text {
            "list" => Some(Arm::List),
            "time" => Some(Arm::Time),
            "pre" => Some(Arm::Pre),
            "run" => Some(Arm::Run),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Arm::List => "list",
            Arm::Time => "time",
            Arm::Pre => "pre",
            Arm::Run => "run",
        }
    }
}

/// A micro-bench's settings.
#[derive(Clone, Debug)]
pub struct Plan {
    pub selectors: Vec<Selector>,
    pub arm: Arm,
    pub reps: u32,
    /// A `pre` arm's output: `micro.pack` holds the pieces that differ from it.
    pub base: Option<PathBuf>,
    /// A folder of replacements laid out as the replacement folder
    /// (`crate::shader_replace`): the variant (B) of each selected call whose
    /// pipeline runs one of its programs, made in this process.
    pub variant: Option<PathBuf>,
    /// `time` with a variant: repeats in blocks of this many, A and B in turn.
    pub block: u32,
}

impl Plan {
    /// The frame the player can stop after: every selector is met by then,
    /// with a few frames for lists the title submits a present late.
    pub fn last_frame(&self) -> Option<u64> {
        if self.arm == Arm::List {
            return None;
        }
        let mut last = 0;
        for s in &self.selectors {
            last = last.max(s.last_frame()?);
        }
        Some(last + 3)
    }
}

/// One title call as the bench sees it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Call {
    pub frame: u64,
    pub nth: u64,
    pub kind_nth: u64,
    pub kind: Option<Kind>,
    /// (stage tag, program hash), in the pipeline's order.
    pub programs: Vec<(String, String)>,
    pub args: [u32; 5],
    pub compute_queue: bool,
    /// The title list's object in the run, and the record played.
    pub list: u64,
    pub seq: u64,
}

impl Call {
    pub fn programs_text(&self) -> String {
        if self.programs.is_empty() {
            return "-".into();
        }
        self.programs.iter().map(|(s, h)| format!("{s} {h}")).collect::<Vec<_>>().join(" + ")
    }

    fn args_text(&self) -> String {
        let n = match self.kind {
            Some(Kind::Dispatch) => 3,
            Some(Kind::Mesh) => 1,
            Some(Kind::Draw) => 4,
            _ => 5,
        };
        self.args[..n].iter().map(|a| (*a as i32).to_string()).collect::<Vec<_>>().join("x")
    }
}

/// Counts calls and finds the selected ones (no card work: testable).
#[derive(Debug, Default)]
pub struct Matcher {
    pub selectors: Vec<Selector>,
    met: Vec<bool>,
    seen: Vec<u64>,
    frame: u64,
    nth: u64,
    kind_nth: [u64; 4],
}

impl Matcher {
    pub fn new(selectors: Vec<Selector>) -> Matcher {
        let n = selectors.len();
        Matcher { selectors, met: vec![false; n], seen: vec![0; n], ..Default::default() }
    }

    /// The next call's place in frame `frame`: (nth, nth of its kind).
    pub fn count(&mut self, frame: u64, kind: Kind) -> (u64, u64) {
        if frame != self.frame {
            self.frame = frame;
            self.nth = 0;
            self.kind_nth = [0; 4];
        }
        let at = (self.nth, self.kind_nth[kind as usize]);
        self.nth += 1;
        self.kind_nth[kind as usize] += 1;
        at
    }

    /// The selector this call meets, if any (each is met once).
    pub fn find(&mut self, call: &Call) -> Option<usize> {
        let mut hit = None;
        for (i, s) in self.selectors.iter().enumerate() {
            if self.met[i] {
                continue;
            }
            if s.kind.is_some() && s.kind != call.kind {
                continue;
            }
            let found = match (&s.program, s.nth) {
                (Some(p), _) => {
                    if call.frame < s.frame.unwrap_or(0) || !call.programs.iter().any(|(_, h)| h == p) {
                        continue;
                    }
                    self.seen[i] += 1;
                    self.seen[i] - 1 == s.occurrence
                }
                (None, Some(n)) => {
                    let at = if s.kind.is_some() { call.kind_nth } else { call.nth };
                    Some(call.frame) == s.frame && at == n
                }
                (None, None) => false,
            };
            if found && hit.is_none() {
                self.met[i] = true;
                hit = Some(i);
            }
        }
        hit
    }

    pub fn all_met(&self) -> bool {
        self.met.iter().all(|m| *m)
    }

    pub fn unmet(&self) -> Vec<&Selector> {
        self.selectors.iter().zip(&self.met).filter(|(_, m)| !**m).map(|(s, _)| s).collect()
    }
}

/// The numbers of a set of samples (µs).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub n: usize,
    pub min: f64,
    pub p10: f64,
    pub median: f64,
    pub p90: f64,
    pub max: f64,
    pub mean: f64,
    pub sd: f64,
}

/// The `q` quantile of sorted `v`, linear between the nearest ranks.
fn quantile(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let at = q * (v.len() - 1) as f64;
    let (lo, hi) = (at.floor() as usize, at.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (at - lo as f64)
}

pub fn stats(samples: &[f64]) -> Stats {
    let mut v: Vec<f64> = samples.iter().copied().filter(|x| x.is_finite()).collect();
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return Stats::default();
    }
    let n = v.len();
    let mean = v.iter().sum::<f64>() / n as f64;
    let var = if n > 1 { v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1) as f64 } else { 0.0 };
    Stats {
        n,
        min: v[0],
        p10: quantile(&v, 0.10),
        median: quantile(&v, 0.5),
        p90: quantile(&v, 0.90),
        max: v[n - 1],
        mean,
        sd: var.sqrt(),
    }
}

/// Timestamps (ticks) to samples (µs): `stamps[0..2]` bracket the call in
/// the frame; from `stamps[2]` on, each gap is one isolated run.
pub fn samples_of(stamps: &[u64], hz: u64) -> (Option<f64>, Vec<f64>) {
    let us = |a: u64, b: u64| (b.wrapping_sub(a)) as f64 * 1e6 / hz.max(1) as f64;
    let first = (stamps.len() >= 2 && stamps[0] != 0 && stamps[1] >= stamps[0]).then(|| us(stamps[0], stamps[1]));
    let reps = if stamps.len() > 3 { stamps[2..].windows(2).map(|w| us(w[0], w[1])).collect() } else { Vec::new() };
    (first, reps)
}

/// `micro.tsv`'s header.
pub const TSV_HEADER: &str = "selector\tarm\tframe\tnth\tkind\tkind_nth\tprograms\targs\tqueue\treps\tmedian_us\tp10_us\tp90_us\tmin_us\tmax_us\tmean_us\tsd_us\tin_frame_us\tlist\tseq\tnote";

/// `calls.tsv`'s header.
pub const CALLS_HEADER: &str = "frame\tnth\tkind\tkind_nth\tprograms\targs\tqueue\tlist\tseq";

/// One `micro.tsv` row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Row {
    pub selector: String,
    pub arm: String,
    pub call: Option<Call>,
    pub stats: Stats,
    pub in_frame_us: Option<f64>,
    pub note: String,
}

impl Row {
    pub fn line(&self) -> String {
        let f = |x: f64| if x.is_finite() && self.stats.n > 0 { format!("{x:.3}") } else { "-".into() };
        let c = self.call.clone().unwrap_or_default();
        let (frame, nth, kind, knth, programs, args, queue, list, seq) = match &self.call {
            Some(_) => (
                c.frame.to_string(),
                c.nth.to_string(),
                c.kind.map_or("-", Kind::name).to_string(),
                c.kind_nth.to_string(),
                c.programs_text(),
                c.args_text(),
                if c.compute_queue { "compute" } else { "direct" }.to_string(),
                format!("{:#x}", c.list),
                c.seq.to_string(),
            ),
            None => Default::default(),
        };
        format!(
            "{}\t{}\t{frame}\t{nth}\t{kind}\t{knth}\t{programs}\t{args}\t{queue}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{list}\t{seq}\t{}",
            self.selector,
            self.arm,
            self.stats.n,
            f(self.stats.median),
            f(self.stats.p10),
            f(self.stats.p90),
            f(self.stats.min),
            f(self.stats.max),
            f(self.stats.mean),
            f(self.stats.sd),
            self.in_frame_us.map_or("-".into(), |x| format!("{x:.3}")),
            if self.note.is_empty() { "-" } else { &self.note },
        )
    }

    /// Reads a `micro.tsv` line (what [`Row::line`] writes) back: the
    /// selector, arm, programs, the numbers.
    pub fn parse(line: &str) -> Option<Row> {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 21 || f[0] == "selector" {
            return None;
        }
        let num = |s: &str| s.parse::<f64>().unwrap_or(f64::NAN);
        let call = Call {
            frame: f[2].parse().unwrap_or(0),
            nth: f[3].parse().unwrap_or(0),
            kind: Kind::parse(f[4]),
            kind_nth: f[5].parse().unwrap_or(0),
            programs: f[6]
                .split(" + ")
                .filter_map(|p| p.split_once(' ').map(|(s, h)| (s.to_string(), h.to_string())))
                .collect(),
            compute_queue: f[8] == "compute",
            ..Default::default()
        };
        Some(Row {
            selector: f[0].to_string(),
            arm: f[1].to_string(),
            call: (!f[2].is_empty()).then_some(call),
            stats: Stats {
                n: f[9].parse().unwrap_or(0),
                median: num(f[10]),
                p10: num(f[11]),
                p90: num(f[12]),
                min: num(f[13]),
                max: num(f[14]),
                mean: num(f[15]),
                sd: num(f[16]),
            },
            in_frame_us: f[17].parse().ok(),
            note: if f[20] == "-" { String::new() } else { f[20].to_string() },
        })
    }
}

// ----------------------------------------------------------------------------
// While playing

static ON: AtomicBool = AtomicBool::new(false);

/// The title list the record being played is on (the run's object) and
/// the record's number: set by the player.
static PLAYING: Mutex<(u64, u64)> = Mutex::new((0, 0));

/// A selected call done: what reads its timestamps once the card has run it.
struct Hit {
    selector: usize,
    call: Call,
    stamps: Option<(ID3D12QueryHeap, ID3D12Resource, u32)>,
    /// With a variant: which repeat ran B (`time`), or that the call ran B
    /// (`run`); the variant's programs.
    b_slots: Vec<bool>,
    variant: Option<String>,
    note: String,
}

struct Active {
    plan: Plan,
    matcher: Matcher,
    calls: Option<std::io::BufWriter<std::fs::File>>,
    hits: Vec<Hit>,
    /// The list to cut (the run's object), once every selector is met in a
    /// `pre` or `run` arm.
    cut: Option<u64>,
    /// The variant folder's changes, read at the first selected call (the
    /// replacements are open by then), or why they could not be.
    variant: Option<Result<Vec<crate::shader_replace::Change>, String>>,
}

static ACTIVE: Mutex<Option<Active>> = Mutex::new(None);

fn active() -> std::sync::MutexGuard<'static, Option<Active>> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a micro-bench runs in this process (one relaxed load).
#[inline(always)]
pub(crate) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Opens a micro-bench for the play about to start (before the player runs).
pub fn start(plan: Plan, out: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(out)?;
    let calls = if plan.arm == Arm::List {
        let mut w = std::io::BufWriter::new(std::fs::File::create(out.join("calls.tsv"))?);
        writeln!(w, "{CALLS_HEADER}")?;
        Some(w)
    } else {
        None
    };
    let matcher = Matcher::new(plan.selectors.clone());
    *active() = Some(Active { plan, matcher, calls, hits: Vec::new(), cut: None, variant: None });
    ON.store(true, Ordering::Relaxed);
    Ok(())
}

/// The player: the record it plays next is `seq`, on title list `list`
/// (the run's object), or on none (0).
pub(crate) fn playing(list: u64, seq: u64) {
    *PLAYING.lock().unwrap_or_else(|e| e.into_inner()) = (list, seq);
}

/// What the player does with a record while a list is being cut.
pub(crate) enum Step {
    Play,
    Skip,
    /// Play this payload (the submission, its list count cut), then stop.
    Last(Vec<u8>),
}

/// The player, before each record of a list or queue (`table`, `slot`).
pub(crate) fn step(table: u8, slot: u16, payload: &[u8]) -> Step {
    use super::rec::{T_LIST, T_NEWER_LIST, T_NEWER_QUEUE, T_QUEUE};
    let guard = active();
    let Some(cut) = guard.as_ref().and_then(|a| a.cut) else { return Step::Play };
    drop(guard);
    let this = payload.get(..8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap_or_default()));
    match table {
        T_LIST | T_NEWER_LIST if this == cut && slot != 9 => Step::Skip,
        T_QUEUE | T_NEWER_QUEUE if matches!((table, slot), (T_QUEUE, 10 | 33) | (T_NEWER_QUEUE, 10 | 35)) => {
            cut_submission(payload, cut).map_or(Step::Play, Step::Last)
        }
        _ => Step::Play,
    }
}

/// A submission's payload (queue, count, lists...) with its count cut to
/// end at `list`; `None` when it does not hold `list`.
pub fn cut_submission(payload: &[u8], list: u64) -> Option<Vec<u8>> {
    // queue u64, count u32, present u8, bytes u32, the lists.
    let count = u32::from_le_bytes(payload.get(8..12)?.try_into().ok()?);
    if *payload.get(12)? == 0 {
        return None;
    }
    let n = u32::from_le_bytes(payload.get(13..17)?.try_into().ok()?) as usize;
    let lists = payload.get(17..17 + n)?;
    let at = lists.chunks_exact(8).take(count as usize).position(|c| u64::from_le_bytes(c.try_into().unwrap_or_default()) == list)?;
    let mut out = payload.to_vec();
    out[8..12].copy_from_slice(&(at as u32 + 1).to_le_bytes());
    Some(out)
}

/// A title call reaching the host: `emit` records it into `list`. With no
/// micro-bench it is recorded as always.
#[inline(always)]
pub(crate) fn call(list: &HostList, pipeline: usize, kind: Kind, args: [u32; 5], emit: impl Fn()) {
    if !on() {
        emit();
        return;
    }
    at_call(list, pipeline, kind, args, &emit);
}

fn programs_of(pipeline: usize) -> Vec<(String, String)> {
    crate::pipeline::host_pipeline(pipeline as crate::object::This)
        .map(|p| p.stages.iter().map(|s| (s.shader.stage.to_string(), s.shader.hash.to_ascii_lowercase())).collect())
        .unwrap_or_default()
}

#[cold]
fn at_call(list: &HostList, pipeline: usize, kind: Kind, args: [u32; 5], emit: &dyn Fn()) {
    let mut guard = active();
    let Some(a) = guard.as_mut() else {
        emit();
        return;
    };
    let frame = super::play::frames();
    let (nth, kind_nth) = a.matcher.count(frame, kind);
    let (list_run, seq) = *PLAYING.lock().unwrap_or_else(|e| e.into_inner());
    let call = Call {
        frame,
        nth,
        kind_nth,
        kind: Some(kind),
        programs: programs_of(pipeline),
        args,
        compute_queue: list.is_compute(),
        list: list_run,
        seq,
    };
    if a.plan.arm == Arm::List {
        if let Some(w) = a.calls.as_mut() {
            let _ = writeln!(
                w,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:#x}\t{}",
                call.frame,
                call.nth,
                kind.name(),
                call.kind_nth,
                call.programs_text(),
                call.args_text(),
                if call.compute_queue { "compute" } else { "direct" },
                call.list,
                call.seq
            );
        }
        emit();
        return;
    }
    if a.cut.is_some() {
        emit();
        return;
    }
    let Some(selector) = a.matcher.find(&call) else {
        emit();
        return;
    };
    tracing::info!(
        selector = %a.plan.selectors[selector].text(),
        frame,
        nth,
        kind = kind.name(),
        programs = %call.programs_text(),
        arm = a.plan.arm.name(),
        "replay micro: the selected call"
    );
    let mut note = String::new();
    let variant = variant_for(a, pipeline, &call, &mut note);
    let (pso_a, pso_b, variant_name) = match &variant {
        Some((pa, pb, name)) => (Some(pa.clone()), Some(pb.clone()), Some(name.clone())),
        None => (None, None, None),
    };
    if let Some(b) = &pso_b {
        list.keep(b);
    }
    let set = |pso: &Option<ID3D12PipelineState>| {
        if let Some(pso) = pso {
            // SAFETY: an open list; the variant's pipeline has the bound root signature.
            unsafe { list.list.SetPipelineState(pso) };
        }
    };
    let mut b_slots = Vec::new();
    let stamps = match a.plan.arm {
        Arm::Time => {
            let runs = if pso_b.is_some() { 2 * a.plan.reps } else { a.plan.reps };
            let n = runs + 3;
            match stamp_heap(n) {
                Some((heap, back)) => {
                    let l = &list.list;
                    let ts = D3D12_QUERY_TYPE_TIMESTAMP;
                    let block = a.plan.block.max(1);
                    // SAFETY: an open list with the call's state set; our heap and read-back buffer.
                    unsafe {
                        l.EndQuery(&heap, ts, 0);
                        emit();
                        l.EndQuery(&heap, ts, 1);
                        l.ResourceBarrier(&[uav_all()]);
                        l.EndQuery(&heap, ts, 2);
                        let mut on_b = false;
                        for i in 0..runs {
                            let want_b = pso_b.is_some() && (i / block) % 2 == 1;
                            if want_b != on_b {
                                set(if want_b { &pso_b } else { &pso_a });
                                on_b = want_b;
                            }
                            b_slots.push(want_b);
                            emit();
                            l.ResourceBarrier(&[uav_all()]);
                            l.EndQuery(&heap, ts, 3 + i);
                        }
                        if on_b {
                            set(&pso_a);
                        }
                        l.ResolveQueryData(&heap, ts, 0, n, &back, 0);
                    }
                    list.keep(&heap);
                    list.keep(&back);
                    Some((heap, back, n))
                }
                None => {
                    note = "no timestamp heap could be made; the call ran once, untimed".into();
                    emit();
                    None
                }
            }
        }
        Arm::Pre | Arm::Run => {
            if a.plan.arm == Arm::Run {
                set(&pso_b);
                emit();
                if pso_b.is_some() {
                    set(&pso_a);
                    b_slots.push(true);
                }
            }
            match stamp_heap(1) {
                Some((heap, back)) => {
                    // SAFETY: as above: the stamp says the list ran up to here.
                    unsafe {
                        list.list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                        list.list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 1, &back, 0);
                    }
                    list.keep(&heap);
                    list.keep(&back);
                    Some((heap, back, 1))
                }
                None => {
                    note = "no timestamp heap: whether the list ran is not known".into();
                    None
                }
            }
        }
        Arm::List => None,
    };
    a.hits.push(Hit { selector, call: call.clone(), stamps, b_slots, variant: variant_name, note });
    if a.matcher.all_met() && matches!(a.plan.arm, Arm::Pre | Arm::Run) {
        a.cut = Some(list_run);
    }
}

/// The call's variant: its pipeline made with the variant folder's
/// replacements for its programs, then those taken back, so the frame's
/// later work runs as before. (A's pipeline state, B's, the programs.)
/// `None`, with why in `note`, when there is no variant folder, none of its
/// replacements is for the call's programs, or B cannot be put on the bound
/// root signature.
fn variant_for(
    a: &mut Active,
    pipeline: usize,
    call: &Call,
    note: &mut String,
) -> Option<(ID3D12PipelineState, ID3D12PipelineState, String)> {
    use crate::pipeline::hotreload;
    let dir = a.plan.variant.clone()?;
    let changes = a.variant.get_or_insert_with(|| {
        crate::shader_replace::changes_from(&dir).map(|scan| {
            for e in &scan.errors {
                tracing::warn!(error = %e, "replay micro: a variant file is refused");
            }
            scan.changes
        })
    });
    let changes = match changes {
        Ok(c) => c,
        Err(why) => {
            *note = format!("variant folder not read: {why}");
            return None;
        }
    };
    let ours: Vec<&crate::shader_replace::Change> =
        changes.iter().filter(|c| call.programs.iter().any(|(_, h)| *h == c.hash)).collect();
    if ours.is_empty() {
        *note = "no variant for its programs".into();
        return None;
    }
    let name = ours.iter().map(|c| format!("{}.{}", c.hash, c.stage)).collect::<Vec<_>>().join("+");
    let pa = crate::pipeline::host_pipeline(pipeline as crate::object::This)?;
    let put = hotreload::put_changes(&ours);
    let pb = crate::pipeline::host_pipeline(pipeline as crate::object::This);
    let undo: Vec<crate::shader_replace::Change> = ours.iter().map(|c| c.undo()).collect();
    let back = hotreload::put_changes(&undo.iter().collect::<Vec<_>>());
    if !back.errors.is_empty() {
        tracing::warn!(errors = ?back.errors, "replay micro: taking the variant back reported errors");
    }
    let Some(pb) = pb else {
        *note = format!("variant {name}: no pipeline made ({})", put.errors.join("; "));
        return None;
    };
    if pb.pso.as_raw() == pa.pso.as_raw() {
        *note = format!("variant {name}: not put in use ({})", put.errors.join("; "));
        return None;
    }
    if pb.root.as_raw() != pa.root.as_raw() {
        *note = format!("variant {name}: its root signature is not the bound one; not run");
        return None;
    }
    tracing::info!(variant = %name, pipelines = put.pipelines, "replay micro: the variant's pipeline made");
    Some((pa.pso.clone(), pb.pso.clone(), name))
}

fn uav_all() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }
}

fn stamp_heap(count: u32) -> Option<(ID3D12QueryHeap, ID3D12Resource)> {
    let device = &crate::host::host()?.device;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(count) * 8,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    // SAFETY: plain object creation.
    unsafe {
        device
            .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 }, &mut heap)
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
    }
    Some((heap?, back?))
}

fn read_stamps(back: &ID3D12Resource, count: u32) -> Option<Vec<u64>> {
    let len = count as usize * 8;
    let mut at = std::ptr::null_mut();
    // SAFETY: our read-back buffer of `count` stamps, read after the card ran it.
    unsafe {
        back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: len }), Some(&mut at)).ok()?;
        let v = std::slice::from_raw_parts(at.cast::<u64>(), count as usize).to_vec();
        back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        Some(v)
    }
}

/// Hashes every piece, and writes the pieces that differ from `base` (all
/// when there is no base) into `pack`, when there is one.
struct Tee {
    hashes: card::HashSink,
    pack: Option<card::Pack>,
    base: Option<HashMap<(u16, u64, u32, u64), String>>,
    packed: (u64, u64),
}

impl Sink for Tee {
    fn put(&mut self, key: &Key, meta: &[u8], bytes: &[u8]) -> anyhow::Result<()> {
        self.hashes.put(key, meta, bytes)?;
        if let Some(pack) = self.pack.as_mut() {
            let hash = blake3::hash(bytes).to_hex().to_string();
            let differs = self
                .base
                .as_ref()
                .is_none_or(|b| b.get(&(key.kind, key.address, key.sub, key.variant)) != Some(&hash));
            if differs {
                pack.put(key, meta, bytes)?;
                self.packed.0 += 1;
                self.packed.1 += bytes.len() as u64;
            }
        }
        Ok(())
    }
}

/// What a micro-bench did.
#[derive(Debug, Default)]
pub struct Summary {
    pub rows: Vec<Row>,
    pub text: String,
    /// Every selector was met and its call ran.
    pub ok: bool,
}

/// After the play: the card drained, each selected call's samples read
/// (`time`), or the card's state hashed (`pre`, `run`); the output written
/// into `out`.
pub fn finish(out: &Path) -> anyhow::Result<Summary> {
    ON.store(false, Ordering::Relaxed);
    let Some(mut a) = active().take() else { anyhow::bail!("micro: no bench was started") };
    if let Some(mut w) = a.calls.take() {
        w.flush()?;
    }
    let host = crate::host::host().ok_or_else(|| anyhow::anyhow!("micro: no host device"))?;
    host.replay_drain();
    let mut summary = Summary { ok: true, ..Default::default() };
    let arm = a.plan.arm;
    let mut samples = String::from("selector\tarm\trep\tus\n");
    let mut variant_rows = Vec::new();
    for hit in &a.hits {
        let selector = a.plan.selectors[hit.selector].text();
        let mut row = Row { selector: selector.clone(), arm: arm.name().into(), call: Some(hit.call.clone()), note: hit.note.clone(), ..Default::default() };
        let hz = host.queue_clock(if hit.call.compute_queue { crate::queues::COMPUTE } else { crate::queues::GRAPHICS }).map_or(0, |c| c.1);
        if let Some((_, back, n)) = &hit.stamps {
            match read_stamps(back, *n) {
                Some(stamps) if stamps.iter().any(|s| *s != 0) => {
                    if arm == Arm::Time {
                        let (first, reps) = samples_of(&stamps, hz);
                        let is_b = |i: usize| hit.b_slots.get(i).copied().unwrap_or(false);
                        for (i, us) in reps.iter().enumerate() {
                            let _ = writeln!(samples, "{selector}\t{}\t{i}\t{us:.3}", if is_b(i) { "B" } else { "A" });
                        }
                        let (a_us, b_us): (Vec<(usize, f64)>, Vec<(usize, f64)>) = reps.iter().copied().enumerate().partition(|(i, _)| !is_b(*i));
                        row.stats = stats(&a_us.iter().map(|x| x.1).collect::<Vec<_>>());
                        row.in_frame_us = first;
                        if let Some(v) = &hit.variant {
                            variant_rows.push(Row {
                                selector: selector.clone(),
                                arm: format!("time-variant:{v}"),
                                call: Some(hit.call.clone()),
                                stats: stats(&b_us.iter().map(|x| x.1).collect::<Vec<_>>()),
                                ..Default::default()
                            });
                        }
                    }
                }
                _ => {
                    summary.ok = false;
                    row.note = "the call's list never ran on the card (its submission was held or not played)".into();
                }
            }
        }
        if arm == Arm::Run && let Some(v) = &hit.variant {
            row.arm = format!("run-variant:{v}");
        }
        summary.rows.push(row);
    }
    summary.rows.extend(variant_rows);
    for s in a.matcher.unmet() {
        summary.ok = false;
        summary.rows.push(Row { selector: s.text(), arm: arm.name().into(), note: "not reached in the frames played".into(), ..Default::default() });
    }
    if matches!(arm, Arm::Pre | Arm::Run) && !a.hits.is_empty() {
        let base = match &a.plan.base {
            Some(dir) => Some(read_oracle(&dir.join("micro-oracle.tsv"))?),
            None => None,
        };
        let pack = (arm == Arm::Run && base.is_some()).then(|| card::Pack::create(&out.join("micro.pack"))).transpose()?;
        let mut tee = Tee { hashes: card::HashSink::default(), pack, base, packed: (0, 0) };
        let tally = card::snapshot_counted(&mut tee)?;
        let frame = a.hits[0].call.frame;
        let checkpoint = format!("micro:{}", a.plan.selectors[a.hits[0].selector].text());
        let hex = |h: &[u8; 32]| blake3::Hash::from_bytes(*h).to_hex().to_string();
        let entries: Vec<super::oracle::Entry> = tee
            .hashes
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
                checkpoint: checkpoint.clone(),
            })
            .collect();
        std::fs::write(out.join("micro-oracle.tsv"), format!("{}\n{}", super::oracle::HEADER, super::oracle::lines(&entries)))?;
        let _ = writeln!(
            summary.text,
            "card state at the call: {} pieces hashed ({}); {} pieces, {:.1} MB written to micro.pack",
            entries.len(),
            tally.line(),
            tee.packed.0,
            tee.packed.1 as f64 / 1e6
        );
    }
    let mut tsv = format!("{TSV_HEADER}\n");
    for r in &summary.rows {
        let _ = writeln!(tsv, "{}", r.line());
    }
    std::fs::write(out.join("micro.tsv"), &tsv)?;
    if arm == Arm::Time {
        std::fs::write(out.join("micro-samples.tsv"), samples)?;
    }
    for r in &summary.rows {
        let what = r.call.as_ref().map_or(String::new(), |c| {
            format!(" frame {} #{} {} {} [{}]", c.frame, c.nth, c.kind.map_or("-", Kind::name), c.programs_text(), c.args_text())
        });
        let _ = write!(summary.text, "{} ({}):{what}", r.selector, r.arm);
        if arm == Arm::Time && r.stats.n > 0 {
            let _ = write!(
                summary.text,
                ": median {:.2} µs, p10 {:.2}, p90 {:.2} over {} runs; in the frame {}",
                r.stats.median,
                r.stats.p10,
                r.stats.p90,
                r.stats.n,
                r.in_frame_us.map_or("-".into(), |x| format!("{x:.2} µs"))
            );
        }
        if r.arm.starts_with("time-variant")
            && let Some(a_row) = summary.rows.iter().find(|x| x.selector == r.selector && x.arm == "time")
            && a_row.stats.median > 0.0
        {
            let _ = write!(summary.text, "; {:+.2}% against A", (r.stats.median - a_row.stats.median) * 100.0 / a_row.stats.median);
        }
        if !r.note.is_empty() {
            let _ = write!(summary.text, " ({})", r.note);
        }
        summary.text.push('\n');
    }
    std::fs::write(out.join("micro.txt"), &summary.text)?;
    Ok(summary)
}

// ----------------------------------------------------------------------------
// Comparing outputs

type OracleMap = HashMap<(u16, u64, u32, u64), String>;

/// A `micro-oracle.tsv`: piece → hash.
pub fn read_oracle(path: &Path) -> anyhow::Result<OracleMap> {
    let text = std::fs::read_to_string(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
    Ok(super::oracle::parse(&text)?.into_iter().map(|e| ((e.kind, e.address, e.sub, e.variant), e.hash)).collect())
}

fn key_text(k: &(u16, u64, u32, u64)) -> String {
    format!("{} {:#x} sub {} variant {:#x}", card::kind::name(k.0), k.1, k.2, k.3)
}

/// The pieces whose hashes differ between two oracles (or that one lacks).
pub fn differing(a: &OracleMap, b: &OracleMap) -> Vec<(u16, u64, u32, u64)> {
    let mut out: Vec<_> = a.iter().filter(|(k, h)| b.get(*k) != Some(*h)).map(|(k, _)| *k).collect();
    out.extend(b.keys().filter(|k| !a.contains_key(*k)).copied());
    out.sort_unstable();
    out
}

/// Two pieces' bytes: how many differ, and the first that does.
pub fn byte_diff(a: &[u8], b: &[u8]) -> (u64, Option<usize>) {
    let mut n = a.len().abs_diff(b.len()) as u64;
    let mut first = (a.len() != b.len()).then_some(a.len().min(b.len()));
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x != y {
            n += 1;
            first = Some(first.map_or(i, |f| f.min(i)));
        }
    }
    (n, first)
}

/// `pre`, then one or more `run` outputs (the first is the reference): what
/// each run wrote (pieces that differ from `pre`), and whether each run
/// left the same card state as the first, byte for byte where both packs
/// hold a piece. Text and whether all are the same.
pub fn compare(pre: &Path, runs: &[PathBuf]) -> anyhow::Result<(String, bool)> {
    use card::Source as _;
    anyhow::ensure!(!runs.is_empty(), "micro diff: a pre output and at least one run output");
    let base = read_oracle(&pre.join("micro-oracle.tsv"))?;
    let oracles: Vec<OracleMap> = runs.iter().map(|r| read_oracle(&r.join("micro-oracle.tsv"))).collect::<anyhow::Result<_>>()?;
    let mut t = String::new();
    let mut same = true;
    for (r, o) in runs.iter().zip(&oracles) {
        let w = differing(&base, o);
        let _ = writeln!(t, "{}: wrote {} pieces", r.display(), w.len());
        for k in w.iter().take(40) {
            let _ = writeln!(t, "  {}", key_text(k));
        }
        if w.len() > 40 {
            let _ = writeln!(t, "  ({} more)", w.len() - 40);
        }
    }
    let (ra, oa) = (&runs[0], &oracles[0]);
    let pack_a = card::Pack::open(&ra.join("micro.pack")).ok();
    for (rb, ob) in runs.iter().zip(&oracles).skip(1) {
        let d = differing(oa, ob);
        if d.is_empty() {
            let _ = writeln!(t, "\n{} vs {}: SAME (every piece of title state the card holds is equal)", ra.display(), rb.display());
            continue;
        }
        same = false;
        let _ = writeln!(t, "\n{} vs {}: DIFFERENT in {} pieces", ra.display(), rb.display(), d.len());
        let pack_b = card::Pack::open(&rb.join("micro.pack")).ok();
        for k in &d {
            let key = Key { kind: k.0, address: k.1, sub: k.2, variant: k.3 };
            let (wa, wb) = (base.get(k) != oa.get(k), base.get(k) != ob.get(k));
            let detail = match (pack_a.as_ref().and_then(|p| p.get(&key).ok()), pack_b.as_ref().and_then(|p| p.get(&key).ok())) {
                (Some((_, x)), Some((_, y))) => {
                    let (n, first) = byte_diff(&x, &y);
                    format!("{n} of {} bytes differ, first at {}", x.len().max(y.len()), first.map_or("-".into(), |f| f.to_string()))
                }
                _ => format!("written by {}", match (wa, wb) {
                    (true, true) => "both (no bytes to compare: run with --micro-base)",
                    (true, false) => "the first only",
                    (false, true) => "the second only",
                    (false, false) => "neither (only the hashes differ)",
                }),
            };
            let _ = writeln!(t, "  {}: {detail}", key_text(k));
        }
    }
    Ok((t, same))
}

/// `time` outputs side by side, per selector: median, p10, p90, and the
/// median's change from the first output.
pub fn timing_compare(runs: &[PathBuf]) -> anyhow::Result<String> {
    let mut by: BTreeMap<String, Vec<(usize, Row)>> = BTreeMap::new();
    for (i, r) in runs.iter().enumerate() {
        let text = std::fs::read_to_string(r.join("micro.tsv")).map_err(|e| anyhow::anyhow!("{}: {e}", r.display()))?;
        for row in text.lines().filter_map(Row::parse) {
            by.entry(row.selector.clone()).or_default().push((i, row));
        }
    }
    let mut t = String::new();
    for (i, r) in runs.iter().enumerate() {
        let _ = writeln!(t, "[{i}] {}", r.display());
    }
    for (sel, rows) in &by {
        let _ = writeln!(t, "\n{sel}  {}", rows.first().and_then(|r| r.1.call.as_ref()).map_or(String::new(), Call::programs_text));
        let first = rows.iter().find(|r| r.0 == 0 && r.1.arm == "time").map(|r| r.1.stats.median);
        for (i, row) in rows {
            let s = &row.stats;
            let delta = first.filter(|f| *f > 0.0 && (*i != 0 || row.arm != "time")).map_or(String::new(), |f| format!("  {:+.2}%", (s.median - f) * 100.0 / f));
            let spread = if s.median > 0.0 { (s.p90 - s.p10) * 100.0 / s.median } else { f64::NAN };
            let _ = writeln!(
                t,
                "  [{i}] {:<12} median {:>9.3} µs  p10 {:>9.3}  p90 {:>9.3}  (p90-p10 {spread:.1}% of median, n {}){delta}",
                row.arm, s.median, s.p10, s.p90, s.n
            );
        }
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selectors_parse_by_frame_and_index_or_by_program() {
        let s = parse_selectors("frame=3,nth=17; frame=2,kind=dispatch,nth=0;0123456789ABCDEF,occurrence=2;program=0x00000000deadbeef,frame=4").unwrap();
        assert_eq!(s.len(), 4);
        assert_eq!(s[0], Selector { frame: Some(3), nth: Some(17), ..Default::default() });
        assert_eq!(s[1].kind, Some(Kind::Dispatch));
        assert_eq!(s[2].program.as_deref(), Some("0123456789abcdef"));
        assert_eq!(s[2].occurrence, 2);
        assert_eq!(s[3].frame, Some(4));
        assert_eq!(parse_selectors(&s[2].text()).unwrap()[0], s[2]);
        assert!(parse_selectors("nth=3").is_err());
        assert!(parse_selectors("frame=1,nth=x").is_err());
        assert!(parse_selectors("program=123").is_err());
        assert!(parse_selectors("0123456789abcdef,nth=1").is_err());
    }

    fn call(frame: u64, kind: Kind, m: &mut Matcher, programs: &[&str]) -> Call {
        let (nth, kind_nth) = m.count(frame, kind);
        Call {
            frame,
            nth,
            kind_nth,
            kind: Some(kind),
            programs: programs.iter().map(|h| ("cs".to_string(), h.to_string())).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn the_nth_call_of_a_frame_and_the_kth_call_of_a_program_are_found_once() {
        let p = "00000000000000aa";
        let mut m = Matcher::new(parse_selectors("frame=1,nth=2;frame=1,kind=draw,nth=1;program=00000000000000aa,occurrence=1").unwrap());
        let mut hits = Vec::new();
        let plan: [(u64, Kind, &[&str]); 7] = [
            (0, Kind::Dispatch, &[p]),
            (1, Kind::Draw, &[]),
            (1, Kind::Dispatch, &[]),
            (1, Kind::Dispatch, &[p]),
            (1, Kind::Draw, &[]),
            (1, Kind::Draw, &[p]),
            (2, Kind::Dispatch, &[]),
        ];
        for (f, k, progs) in plan {
            let c = call(f, k, &mut m, progs);
            hits.push(m.find(&c));
        }
        // frame 1: draw(0) dispatch(1) dispatch(2, p: 2nd p overall) draw(3, draw #1) draw(4, p)
        assert_eq!(hits, vec![None, None, None, Some(0), Some(1), None, None]);
        assert!(!m.all_met());
        assert_eq!(m.unmet().len(), 1);
    }

    #[test]
    fn a_program_selector_counts_only_from_its_frame() {
        let mut m = Matcher::new(parse_selectors("program=00000000000000bb,frame=2").unwrap());
        let c = call(1, Kind::Mesh, &mut m, &["00000000000000bb"]);
        assert_eq!(m.find(&c), None);
        let c = call(2, Kind::Mesh, &mut m, &["00000000000000bb"]);
        assert_eq!(m.find(&c), Some(0));
        assert!(m.all_met());
    }

    #[test]
    fn stats_take_quantiles_between_ranks() {
        let v: Vec<f64> = (1..=11).map(f64::from).collect();
        let s = stats(&v);
        assert_eq!((s.n, s.min, s.max), (11, 1.0, 11.0));
        assert!((s.median - 6.0).abs() < 1e-9);
        assert!((s.p10 - 2.0).abs() < 1e-9);
        assert!((s.p90 - 10.0).abs() < 1e-9);
        assert!((s.mean - 6.0).abs() < 1e-9);
        assert_eq!(stats(&[]).n, 0);
    }

    #[test]
    fn samples_are_gaps_between_stamps_after_the_first_pair() {
        // 1 MHz: one tick is one µs.
        let (first, reps) = samples_of(&[100, 130, 140, 150, 165, 175], 1_000_000);
        assert_eq!(first, Some(30.0));
        assert_eq!(reps, vec![10.0, 15.0, 10.0]);
    }

    #[test]
    fn a_submission_is_cut_after_the_list() {
        let mut p = Vec::new();
        p.extend_from_slice(&7u64.to_le_bytes());
        p.extend_from_slice(&3u32.to_le_bytes());
        p.push(1);
        p.extend_from_slice(&24u32.to_le_bytes());
        for l in [0x10u64, 0x20, 0x30] {
            p.extend_from_slice(&l.to_le_bytes());
        }
        p.extend_from_slice(&[9, 9]);
        let cut = cut_submission(&p, 0x20).unwrap();
        assert_eq!(u32::from_le_bytes(cut[8..12].try_into().unwrap()), 2);
        assert_eq!(&cut[12..], &p[12..]);
        assert!(cut_submission(&p, 0x40).is_none());
    }

    #[test]
    fn rows_round_trip_and_bytes_compare() {
        let r = Row {
            selector: "frame=1,nth=2".into(),
            arm: "time".into(),
            call: Some(Call { frame: 1, nth: 2, kind: Some(Kind::Dispatch), programs: vec![("cs".into(), "00000000000000aa".into())], args: [8, 4, 1, 0, 0], ..Default::default() }),
            stats: stats(&[1.0, 2.0, 3.0]),
            in_frame_us: Some(4.5),
            note: String::new(),
        };
        let back = Row::parse(&r.line()).unwrap();
        assert_eq!(back.selector, r.selector);
        assert!((back.stats.median - 2.0).abs() < 1e-9);
        assert_eq!(back.call.unwrap().programs, r.call.unwrap().programs);
        assert_eq!(byte_diff(&[1, 2, 3], &[1, 9, 3, 4]), (2, Some(1)));
        assert_eq!(byte_diff(&[1, 2], &[1, 2]), (0, None));
    }

    #[test]
    fn written_pieces_are_those_whose_hash_moved() {
        let a: OracleMap = [((1, 0x10, 0, 0), "x".to_string()), ((1, 0x20, 0, 0), "y".to_string())].into();
        let b: OracleMap = [((1, 0x10, 0, 0), "x".to_string()), ((1, 0x20, 0, 0), "z".to_string()), ((8, 0x30, 0, 0), "w".to_string())].into();
        assert_eq!(differing(&a, &b), vec![(1, 0x20, 0, 0), (8, 0x30, 0, 0)]);
    }
}
