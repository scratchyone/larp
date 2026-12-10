//! The capture as data (`gpu-profile-latest.json` beside the text report,
//! and `gpu-profile-<frame>.json`), for tools that join its timestamps with
//! samples taken elsewhere (a GPU-metrics trace): every stretch with its raw
//! card ticks, the work recorded under it ([`Work`]), each queue's clock
//! against the CPU's taken when the capture starts and when it is read
//! ([`Calibration`]), and the CPU's clock against UTC ([`Clock`]).
//!
//! The JSON is written by hand (the workspace has no JSON crate); its
//! schema is [`SCHEMA`], documented at [`render`].
//!
//! Captures can also be asked for without the key ([`second`]): a file
//! named [`ARM_FILE`] in the folder the reports go to, or
//! `LARP_GPU_PROFILE_ARM_AFTER_S` seconds after the first present.

use super::report::{self, Category, Kind};
use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The JSON's `schema`.
pub(crate) const SCHEMA: &str = "larp-gpuprof-1";

/// The file whose appearance in the reports' folder arms a capture.
pub(crate) const ARM_FILE: &str = "gpuprof.arm";

/// The variable naming the seconds after the first present a capture is
/// armed at, once.
pub(crate) const ARM_AFTER_VAR: &str = "LARP_GPU_PROFILE_ARM_AFTER_S";
/// Arm again every so many seconds (from [`ARM_AFTER_VAR`]'s, or the first
/// present), [`ARM_COUNT_VAR`] times in all: with counters on, each capture
/// takes the next metric group (`super::nvperf`).
pub(crate) const ARM_EVERY_VAR: &str = "LARP_GPU_PROFILE_ARM_EVERY_S";
/// How many captures [`ARM_EVERY_VAR`] arms ([`ARM_COUNT_DEFAULT`] if unset).
pub(crate) const ARM_COUNT_VAR: &str = "LARP_GPU_PROFILE_ARM_COUNT";
pub(crate) const ARM_COUNT_DEFAULT: u32 = 8;

// ----------------------------------------------------------------------------
// Work

/// The work recorded under a mark of a captured list, as the host was asked
/// for it. Indirect executions read their counts on the card: only how many
/// there were and the most records they may run are known.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Work {
    /// Compute dispatches (direct).
    pub(crate) dispatches: u64,
    /// Their thread groups, x × y × z, summed (the title's groups).
    pub(crate) groups: u64,
    /// Their threads, of the dispatches whose program's group size is known.
    pub(crate) threads: u64,
    /// Dispatches whose program's group size is not known (not in `threads`).
    pub(crate) threads_unknown: u64,
    /// Draws through vertex input (direct).
    pub(crate) draws: u64,
    /// Vertices of the draws without indices, × instances.
    pub(crate) vertices: u64,
    /// Indices of the indexed draws, × instances.
    pub(crate) indices: u64,
    /// Instances of all the draws.
    pub(crate) instances: u64,
    /// Mesh dispatches (direct): their first stage's groups (amplification
    /// when the pipeline has one, else mesh).
    pub(crate) mesh_dispatches: u64,
    pub(crate) mesh_groups: u64,
    /// Indirect executions, whose arguments the CPU does not see.
    pub(crate) indirect: u64,
    /// The records they may run at most (their max counts), summed.
    pub(crate) indirect_max: u64,
    /// Of `indirect`: those whose records were read back and decoded
    /// (`super::args`). Their records' groups, threads, vertices, indices
    /// and instances are in the counts above; `dispatches`, `draws` and
    /// `mesh_dispatches` count direct calls only.
    pub(crate) indirect_decoded: u64,
    /// The records the decoded ones ran (their counts, at most their max).
    pub(crate) indirect_records: u64,
    /// Of `indirect`: those not read back (the capture's arguments buffer
    /// full or missing, or a signature not decoded).
    pub(crate) indirect_undecoded: u64,
}

impl Work {
    /// A dispatch of `groups`, of a program of `group_threads` threads a
    /// group if known.
    pub(crate) fn dispatch(groups: [u32; 3], group_threads: Option<u64>) -> Work {
        let groups = product(groups);
        Work {
            dispatches: 1,
            groups,
            threads: group_threads.map_or(0, |t| groups.saturating_mul(t)),
            threads_unknown: u64::from(group_threads.is_none()),
            ..Work::default()
        }
    }

    /// A draw of `count` vertices or indices (`indexed`), `instances` times.
    pub(crate) fn draw(count: u32, instances: u32, indexed: bool) -> Work {
        let n = u64::from(count) * u64::from(instances);
        Work {
            draws: 1,
            vertices: if indexed { 0 } else { n },
            indices: if indexed { n } else { 0 },
            instances: u64::from(instances),
            ..Work::default()
        }
    }

    /// A mesh dispatch of `groups`.
    pub(crate) fn mesh(groups: [u32; 3]) -> Work {
        Work {
            mesh_dispatches: 1,
            mesh_groups: product(groups),
            ..Work::default()
        }
    }

    /// An indirect execution of at most `max` records.
    pub(crate) fn indirect(max: u32) -> Work {
        Work {
            indirect: 1,
            indirect_max: u64::from(max),
            ..Work::default()
        }
    }

    pub(crate) fn add(&mut self, o: &Work) {
        self.dispatches += o.dispatches;
        self.groups = self.groups.saturating_add(o.groups);
        self.threads = self.threads.saturating_add(o.threads);
        self.threads_unknown += o.threads_unknown;
        self.draws += o.draws;
        self.vertices = self.vertices.saturating_add(o.vertices);
        self.indices = self.indices.saturating_add(o.indices);
        self.instances = self.instances.saturating_add(o.instances);
        self.mesh_dispatches += o.mesh_dispatches;
        self.mesh_groups = self.mesh_groups.saturating_add(o.mesh_groups);
        self.indirect += o.indirect;
        self.indirect_max = self.indirect_max.saturating_add(o.indirect_max);
        self.indirect_decoded += o.indirect_decoded;
        self.indirect_records = self.indirect_records.saturating_add(o.indirect_records);
        self.indirect_undecoded += o.indirect_undecoded;
    }

    pub(crate) fn fields(&self) -> [(&'static str, u64); 15] {
        [
            ("dispatches", self.dispatches),
            ("groups", self.groups),
            ("threads", self.threads),
            ("threads_unknown", self.threads_unknown),
            ("draws", self.draws),
            ("vertices", self.vertices),
            ("indices", self.indices),
            ("instances", self.instances),
            ("mesh_dispatches", self.mesh_dispatches),
            ("mesh_groups", self.mesh_groups),
            ("indirect", self.indirect),
            ("indirect_max", self.indirect_max),
            ("indirect_decoded", self.indirect_decoded),
            ("indirect_records", self.indirect_records),
            ("indirect_undecoded", self.indirect_undecoded),
        ]
    }
}

fn product(n: [u32; 3]) -> u64 {
    n.iter().fold(1u64, |a, &n| a.saturating_mul(u64::from(n)))
}

/// Threads a console group of the compute pipeline `p`'s program runs
/// (its `numthreads`), if its program says.
pub(crate) fn group_threads(p: &crate::pipeline::host::HostPipeline) -> Option<u64> {
    let threads = p.stages.first()?.translated().threads?;
    (!threads.contains(&0)).then(|| product(threads))
}

// ----------------------------------------------------------------------------
// Clocks

/// When a [`Calibration`] was taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum When {
    /// As the capture started (the present after the arm).
    Before,
    /// As its values were read.
    After,
}

impl When {
    fn label(self) -> &'static str {
        match self {
            When::Before => "before",
            When::After => "after",
        }
    }
}

/// A host queue's clock and the CPU's (QPC) at one moment
/// (`ID3D12CommandQueue::GetClockCalibration`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Calibration {
    pub(crate) queue: usize,
    pub(crate) gpu_ticks: u64,
    pub(crate) qpc: u64,
    pub(crate) qpc_hz: u64,
    pub(crate) when: When,
}

/// The CPU's clock against UTC: QPC read on either side of the UTC read,
/// their midpoint kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Clock {
    pub(crate) qpc: u64,
    pub(crate) qpc_hz: u64,
    /// Nanoseconds since the Unix epoch.
    pub(crate) utc_ns: u64,
}

fn qpc() -> u64 {
    let mut n = 0i64;
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut n) };
    n as u64
}

fn qpc_hz() -> u64 {
    let mut n = 0i64;
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut n) };
    n as u64
}

/// FILETIME's 100 ns since 1601 at the Unix epoch.
const FILETIME_UNIX: u64 = 116_444_736_000_000_000;

fn utc_ns() -> u64 {
    let mut t = windows_sys::Win32::Foundation::FILETIME::default();
    // SAFETY: a plain query into a local.
    unsafe {
        windows_sys::Win32::System::SystemInformation::GetSystemTimePreciseAsFileTime(&mut t)
    };
    let ft = (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    ft.saturating_sub(FILETIME_UNIX).saturating_mul(100)
}

impl Clock {
    pub(crate) fn now() -> Clock {
        let a = qpc();
        let utc_ns = utc_ns();
        let b = qpc();
        Clock {
            qpc: a + (b - a) / 2,
            qpc_hz: qpc_hz(),
            utc_ns,
        }
    }
}

/// The direct and the async compute queue's [`Calibration`]s now.
fn calibrate(when: When) -> Vec<Calibration> {
    let Some(host) = crate::host::host() else {
        return Vec::new();
    };
    let hz = qpc_hz();
    [crate::queues::GRAPHICS, crate::queues::COMPUTE]
        .into_iter()
        .filter_map(|queue| {
            let (gpu_ticks, qpc, _) = host.queue_calibration(queue)?;
            Some(Calibration {
                queue,
                gpu_ticks,
                qpc,
                qpc_hz: hz,
                when,
            })
        })
        .collect()
}

/// `utc_ns` as ISO 8601 UTC with microseconds.
pub(crate) fn iso(utc_ns: u64) -> String {
    let secs = utc_ns / 1_000_000_000;
    let micros = (utc_ns % 1_000_000_000) / 1000;
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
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
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{micros:06}Z",
        rem / 3600,
        rem / 60 % 60,
        rem % 60
    )
}

// ----------------------------------------------------------------------------
// What a capture keeps beside its stretches

/// What asked for a capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Source {
    /// The key (F11 by default).
    Key,
    /// [`ARM_FILE`] appeared.
    File,
    /// [`ARM_AFTER_VAR`]'s seconds passed.
    After,
    /// [`ARM_EVERY_VAR`]'s interval came round.
    Every,
}

impl Source {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Source::Key => "key",
            Source::File => "file",
            Source::After => "after_s",
            Source::Every => "every_s",
        }
    }
}

/// An arm: what asked, the label the arm file gave, and the CPU's clock
/// (QPC) at the arm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Trigger {
    pub(crate) source: Source,
    pub(crate) label: Option<String>,
    pub(crate) qpc: u64,
}

impl Trigger {
    pub(crate) fn now(source: Source, label: Option<String>) -> Trigger {
        Trigger {
            source,
            label,
            qpc: qpc(),
        }
    }
}

/// A capture's clocks and trigger.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Taken {
    pub(crate) trigger: Option<Trigger>,
    pub(crate) clock: Option<Clock>,
    pub(crate) calibration: Vec<Calibration>,
}

impl Taken {
    /// As the capture starts.
    pub(crate) fn start(trigger: Option<Trigger>) -> Taken {
        Taken {
            trigger,
            clock: Some(Clock::now()),
            calibration: calibrate(When::Before),
        }
    }

    /// As its values are read.
    pub(crate) fn finish(&mut self) {
        self.calibration.extend(calibrate(When::After));
    }
}

// ----------------------------------------------------------------------------
// The JSON

/// The capture `c` as JSON:
///
/// ```text
/// {schema: "larp-gpuprof-1", frame, wall_utc: ISO text | null,
///  clock: {qpc, qpc_hz, utc_ns} | null,
///  trigger: {source: "key"|"file"|"after_s", label, qpc} | null,
///  hz: [direct, compute],
///  calibration: [{queue, gpu_ticks, qpc, qpc_hz, when: "before"|"after"}],
///  lists_missing, marks_dropped, stamps_used, stamps_cap,
///  runs: [{queue, list, stretches: [{name, kind: "vertex"|"mesh"|"compute"|null,
///    category, pass, programs: [[tag, hash]], calls, start, end,
///    generation: "new-gen"|"fallback-old-gen"|null, fallback: [[programs, calls]],
///    work: {dispatches, groups, threads, threads_unknown, draws, vertices,
///      indices, instances, mesh_dispatches, mesh_groups, indirect, indirect_max,
///      indirect_decoded, indirect_records, indirect_undecoded},
///    range, counters: {metric: value} | null  (counters captures only)}]}]}
/// ```
///
/// A counters capture (`LARP_GPU_PROFILE_COUNTERS=1`, `super::nvperf`) also
/// has, before `runs`, `counters_meta: {status, sdk_version, chip, metrics,
/// group: {index, of, metrics} | null, metrics_left_out: [[metric, why]],
/// passes, full_list_passes, queue, isolation:
/// "range-profiler", ranges_pushed, ranges_decoded, ranges_dropped,
/// stretches_with_counters, note}`, and each stretch its `range` name and
/// `counters`; without it neither key is written.
///
/// `queue` is the host queue (0 direct, 1 async compute); `start` and `end`
/// are the queue's raw card ticks (`hz` a second).
pub(crate) fn render(c: &report::Capture, t: &Taken) -> String {
    let mut o = String::with_capacity(
        256 + c
            .runs
            .iter()
            .map(|r| r.stretches.len() * 400)
            .sum::<usize>(),
    );
    o.push('{');
    let _ = write!(o, "\"schema\":{},\"frame\":{}", string(SCHEMA), c.frame);
    match t.clock {
        Some(k) => {
            let _ = write!(
                o,
                ",\"wall_utc\":{},\"clock\":{{\"qpc\":{},\"qpc_hz\":{},\"utc_ns\":{}}}",
                string(&iso(k.utc_ns)),
                k.qpc,
                k.qpc_hz,
                k.utc_ns
            );
        }
        None => o.push_str(",\"wall_utc\":null,\"clock\":null"),
    }
    match &t.trigger {
        Some(g) => {
            let _ = write!(
                o,
                ",\"trigger\":{{\"source\":{},\"label\":{},\"qpc\":{}}}",
                string(g.source.label()),
                g.label.as_deref().map_or("null".to_owned(), string),
                g.qpc
            );
        }
        None => o.push_str(",\"trigger\":null"),
    }
    let _ = write!(o, ",\"hz\":[{},{}],\"calibration\":[", c.hz[0], c.hz[1]);
    for (i, k) in t.calibration.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let _ = write!(
            o,
            "{{\"queue\":{},\"gpu_ticks\":{},\"qpc\":{},\"qpc_hz\":{},\"when\":{}}}",
            k.queue,
            k.gpu_ticks,
            k.qpc,
            k.qpc_hz,
            string(k.when.label())
        );
    }
    let _ = write!(
        o,
        "],\"lists_missing\":{},\"marks_dropped\":{},\"stamps_used\":{},\"stamps_cap\":{},",
        c.lists_missing, c.marks_dropped, c.stamps_used, c.stamps_cap
    );
    if let Some(meta) = &c.counters {
        counters_meta(&mut o, meta);
    }
    o.push_str("\"runs\":[");
    for (i, run) in c.runs.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let _ = write!(
            o,
            "{{\"queue\":{},\"list\":{},\"stretches\":[",
            run.queue,
            string(run.list)
        );
        for (j, s) in run.stretches.iter().enumerate() {
            if j > 0 {
                o.push(',');
            }
            stretch(&mut o, s, c.counters.is_some());
        }
        o.push_str("]}");
    }
    o.push_str("]}\n");
    o
}

fn stretch(o: &mut String, s: &report::Stretch, counters: bool) {
    let kind = match s.kind {
        Some(Kind::Vertex) => "\"vertex\"",
        Some(Kind::Mesh) => "\"mesh\"",
        Some(Kind::Compute) => "\"compute\"",
        None => "null",
    };
    let _ = write!(
        o,
        "{{\"name\":{},\"kind\":{kind},\"category\":{},\"pass\":{},\"programs\":[",
        string(&s.name),
        string(category(Category::of(s.kind, &s.name))),
        s.pass.as_deref().map_or("null".to_owned(), string)
    );
    for (i, (tag, hash)) in s.programs.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let _ = write!(o, "[{},{}]", string(tag), string(hash));
    }
    let _ = write!(
        o,
        "],\"calls\":{},\"start\":{},\"end\":{},\"generation\":{},\"fallback\":[",
        s.calls,
        s.start,
        s.end,
        s.generation
            .map_or("null".to_owned(), |g| string(g.label()))
    );
    for (i, (programs, n)) in s.fallback.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let _ = write!(o, "[{},{n}]", string(programs));
    }
    o.push_str("],\"work\":{");
    for (i, (name, n)) in s.work.fields().iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let _ = write!(o, "\"{name}\":{n}");
    }
    o.push('}');
    if counters {
        let _ = write!(o, ",\"range\":{},\"counters\":", s.range.as_deref().map_or("null".to_owned(), string));
        match &s.counters {
            Some(values) => {
                o.push('{');
                for (i, (metric, v)) in values.iter().enumerate() {
                    if i > 0 {
                        o.push(',');
                    }
                    let _ = write!(o, "{}:{}", string(metric), number(*v));
                }
                o.push('}');
            }
            None => o.push_str("null"),
        }
    }
    o.push('}');
}

/// `v` as a JSON number (`null` when not finite).
fn number(v: f64) -> String {
    if v.is_finite() { format!("{v}") } else { "null".to_owned() }
}

/// The capture's `counters_meta` (`super::nvperf`).
fn counters_meta(o: &mut String, m: &super::nvperf::Meta) {
    let opt = |s: &Option<String>| s.as_deref().map_or("null".to_owned(), string);
    let _ = write!(
        o,
        "\"counters_meta\":{{\"status\":{},\"sdk_version\":{},\"chip\":{},\"metrics\":[",
        string(&m.status),
        opt(&m.sdk_version),
        opt(&m.chip)
    );
    for (i, metric) in m.metrics.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push_str(&string(metric));
    }
    o.push_str("],\"group\":");
    match m.group {
        Some((index, of)) => {
            let _ = write!(o, "{{\"index\":{index},\"of\":{of},\"metrics\":[");
            for (i, metric) in m.metrics.iter().enumerate() {
                if i > 0 {
                    o.push(',');
                }
                o.push_str(&string(metric));
            }
            o.push_str("]}");
        }
        None => o.push_str("null"),
    }
    o.push_str(",\"metrics_left_out\":[");
    for (i, (metric, why)) in m.left_out.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let _ = write!(o, "[{},{}]", string(metric), string(why));
    }
    let _ = write!(
        o,
        "],\"passes\":{},\"full_list_passes\":{},\"queue\":{},\"isolation\":\"range-profiler\",\"ranges_pushed\":{},\"ranges_decoded\":{},\"ranges_dropped\":{},\"stretches_with_counters\":{},\"note\":{}}},",
        m.passes,
        m.full_list_passes.map_or("null".to_owned(), |n| n.to_string()),
        string(m.queue),
        m.ranges_pushed,
        m.ranges_decoded,
        m.ranges_dropped,
        m.stretches_with_counters,
        string(super::nvperf::NOTE)
    );
}

/// A category's name in the JSON.
fn category(c: Category) -> &'static str {
    match c {
        Category::Graphics => "graphics",
        Category::Mesh => "mesh",
        Category::Compute => "compute",
        Category::RayTracing => "ray_tracing",
        Category::Copies => "copies",
        Category::Upscale => "upscale",
        Category::FrameGeneration => "frame_generation",
        Category::Present => "present",
        Category::Other => "other",
    }
}

/// `s` as a JSON string.
fn string(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// Writes the capture's JSON into `folder` as `gpu-profile-latest.json` and
/// `gpu-profile-<frame>.json`.
pub(crate) fn write(folder: &std::path::Path, c: &report::Capture, t: &Taken) {
    let json = render(c, t);
    for name in [
        "gpu-profile-latest.json".to_owned(),
        format!("gpu-profile-{}.json", c.frame),
    ] {
        let path = folder.join(name);
        match std::fs::write(&path, &json) {
            Ok(()) => tracing::info!(path = %path.display(), "gpu_profile: written"),
            Err(e) => {
                tracing::warn!(path = %path.display(), error = %e, "gpu_profile: not written")
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Arming without the key

/// The first present.
static FIRST: OnceLock<Instant> = OnceLock::new();
/// [`ARM_AFTER_VAR`] armed its capture.
static AFTER_DONE: AtomicBool = AtomicBool::new(false);
/// [`ARM_EVERY_VAR`]'s arms taken so far, and when the last was.
static EVERY: std::sync::Mutex<(u32, Option<Instant>)> = std::sync::Mutex::new((0, None));

/// [`ARM_EVERY_VAR`]'s schedule: whether an arm is due at `now`, with
/// `done` taken (the last at `last`) of `count`, starting `after` past the
/// first present `first`.
pub(crate) fn every_due(
    first: Instant,
    now: Instant,
    after: Duration,
    every: Duration,
    count: u32,
    done: u32,
    last: Option<Instant>,
) -> bool {
    done < count
        && now.saturating_duration_since(first) >= after
        && last.is_none_or(|l| now.saturating_duration_since(l) >= every)
}

/// [`ARM_COUNT_VAR`]'s value: a whole number of captures.
pub(crate) fn parse_count(value: &str) -> Option<u32> {
    value.trim().parse().ok()
}

/// At each present.
#[inline(always)]
pub(crate) fn presented(now: Instant) {
    FIRST.get_or_init(|| now);
}

/// [`ARM_AFTER_VAR`]'s value: seconds, not negative.
pub(crate) fn parse_after(value: &str) -> Option<Duration> {
    let s: f64 = value.trim().parse().ok()?;
    (s.is_finite() && s >= 0.0).then(|| Duration::from_secs_f64(s))
}

/// The label an arm file gives: its first line that is not blank, with a
/// `label=` before it dropped (at most 200 characters); none for an empty file.
pub(crate) fn parse_arm_file(text: &str) -> Option<String> {
    let line = text.lines().map(str::trim).find(|l| !l.is_empty())?;
    let line = line.strip_prefix("label=").unwrap_or(line).trim();
    (!line.is_empty()).then(|| line.chars().take(200).collect())
}

/// About once a second, at a present: arms a capture if [`ARM_FILE`] is in
/// `folder` (deleting it once the arm is taken; one that comes while a
/// capture is still read stays for the next second), or once when
/// [`ARM_AFTER_VAR`]'s seconds since the first present have passed.
pub(crate) fn second(now: Instant, folder: impl FnOnce() -> std::path::PathBuf) {
    static AFTER: OnceLock<Option<Duration>> = OnceLock::new();
    let after = *AFTER.get_or_init(|| {
        let value = std::env::var(ARM_AFTER_VAR).ok()?;
        let parsed = parse_after(&value);
        if parsed.is_none() {
            tracing::warn!(
                value,
                "gpu_profile: {ARM_AFTER_VAR} is not a number of seconds; ignored"
            );
        }
        parsed
    });
    static REPEAT: OnceLock<Option<(Duration, u32)>> = OnceLock::new();
    let repeat = *REPEAT.get_or_init(|| {
        let every = parse_after(&std::env::var(ARM_EVERY_VAR).ok()?).filter(|d| !d.is_zero());
        if every.is_none() {
            tracing::warn!("gpu_profile: {ARM_EVERY_VAR} is not a positive number of seconds; ignored");
        }
        let count = std::env::var(ARM_COUNT_VAR)
            .ok()
            .and_then(|v| parse_count(&v))
            .unwrap_or(ARM_COUNT_DEFAULT);
        every.map(|e| (e, count))
    });
    if let (Some((every, count)), Some(first)) = (repeat, FIRST.get()) {
        let mut state = EVERY.lock().unwrap_or_else(|e| e.into_inner());
        let (done, last) = *state;
        if every_due(*first, now, after.unwrap_or_default(), every, count, done, last)
            && super::arm_as(Trigger::now(
                Source::Every,
                Some(format!("{ARM_EVERY_VAR}={} #{}/{count}", every.as_secs_f64(), done + 1)),
            ))
        {
            *state = (done + 1, Some(now));
        }
    } else if let (Some(after), Some(first)) = (after, FIRST.get())
        && !AFTER_DONE.load(Relaxed)
        && now.saturating_duration_since(*first) >= after
        && super::arm_as(Trigger::now(
            Source::After,
            Some(format!("{}={}", ARM_AFTER_VAR, after.as_secs_f64())),
        ))
    {
        AFTER_DONE.store(true, Relaxed);
    }
    let path = folder().join(ARM_FILE);
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    if super::arm_as(Trigger::now(Source::File, parse_arm_file(&text)))
        && let Err(e) = std::fs::remove_file(&path)
    {
        tracing::warn!(path = %path.display(), error = %e, "gpu_profile: the arm file could not be deleted");
    }
}

#[cfg(test)]
mod tests;
