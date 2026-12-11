//! Hot A/B: one session of the game, the arms flipped inside it.
//!
//! `LARP_HOTAB_DIR=<folder>` (off without it) turns the control channel on.
//! The folder is the run's own scratch folder; one under `C:\larp\cache`,
//! `C:\larp\data`, `LARP_DATA_DIR` or `LARP_CACHE_DIR` is refused. In it:
//!
//! - `hotab.cmd`: commands, one per line, `<seq> <command>`, appended by a
//!   driver (`tools/hotab/hotab.ps1`). A thread reads what was appended
//!   every 20 ms; the commands are carried out in order at the next frame
//!   boundary (a present), each waiting for the one before to finish.
//! - `hotab.out`: one line per command done (`<seq> ok ...` or
//!   `<seq> refused <why>`), and the segments' summaries, for the driver.
//! - `frames.csv`: one row per presented frame inside a segment.
//! - `passes.csv`: per segment, the card's time by what ran (the sums of
//!   `LARP_CARD_TIMES`, the F11 profile's per-pass kinds over the whole
//!   segment), per queue.
//! - `shots/`: screenshots asked for (`shot`, or a lap's `shots=`).
//!
//! The commands:
//!
//! - `set <SWITCH>=<value>` / `unset <SWITCH>`: a registered switch
//!   ([`REGISTRY`]) whose flip is safe at a frame boundary takes the value
//!   from the next frame on, logged as `hotab: set <SWITCH>=<v> at frame
//!   <n>`. Any other switch is refused, with the reason the registry gives.
//! - `reload <label>`: the shader replacements read again from their folder
//!   (Ctrl+F9's reload); done when the reload is, logged as `hotab: set
//!   LARP_SHADER_REPLACE=<label> at frame <n>`. The driver puts the arm's
//!   files in the folder first.
//! - `lap <label> [from=<s>] [len=<s>] [settle=<frames>] [shots=<k,k>]`: the
//!   bench route (`LARP_BENCH_ROUTE`, frame-locked) flies its path from
//!   `from` to `from + len` seconds again: it goes back to `from`, puts the
//!   world back (clock, weather, traffic and pedestrians cleared and filled
//!   again, the seeded generators restarted), holds there `settle` frames,
//!   then flies; the frames of the flight are the segment. Between laps the
//!   camera holds at `from`.
//! - `seg <label> [settle=<frames>] [frames=<n>] [shots=<k,k>]`: a segment
//!   of `frames` frames after `settle` frames, wherever the camera is (the
//!   parked mode: `LARP_BENCH_HOLD_S`).
//! - `shot <label>`: a screenshot of the next frame.
//! - `mark <text>`: logged.
//!
//! The registry keeps a switch's flip semantics with its name. A switch is
//! flip-safe here only where its reader reads it again every frame through
//! [`on`] / [`Hot`] and nothing it decided earlier outlives the flip.

use std::collections::{HashMap, VecDeque};
use std::ffi::OsStr;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

/// How a switch flips inside a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flip {
    /// At a frame boundary: its reader reads it again every frame.
    Frame,
    /// Through a reload of what it names (the shader replacement folder).
    Reload,
    /// Not inside a session; why.
    Refused(&'static str),
}

/// A switch the control channel knows.
#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub name: &'static str,
    pub flip: Flip,
}

/// The switches tonight's A/Bs use, and how each may flip. Only `Frame`
/// and `Reload` entries can be set; the rest say why not, and keep the
/// boot-per-arm ABBA.
pub const REGISTRY: &[Spec] = &[
    Spec {
        name: "LARP_MESH_SPLIT_DRAW",
        flip: Flip::Frame,
        // larp_gpu::meshsplit reads it once a frame at the frame's class
        // decision ("0": every mesh dispatch on the mesh path); the split
        // pipelines stay made either way. Needs LARP_MESH_AS_VS=1 at boot.
    },
    Spec {
        name: "LARP_SHADER_REPLACE",
        flip: Flip::Reload,
        // The folder's files, not the variable: `reload <label>`.
    },
    Spec {
        name: "LARP_SL_PRESENT_QUEUE",
        flip: Flip::Refused(
            "the swap chain's present queue is chosen when Streamline makes the swap chain, so a flip means a new swap \
             chain; and the switch is not in this build (HOME-3053's branch)",
        ),
    },
    Spec {
        name: "LARP_SL_BUFFERS",
        flip: Flip::Refused(
            "the swap chain's buffer count is fixed when Streamline makes it; ResizeBuffers needs every back buffer \
             reference given back, which the title holds",
        ),
    },
    Spec {
        name: "LARP_FEED_DIRECT",
        flip: Flip::Refused(
            "the fed heap's memory (D3D12 GPU upload heap or copies) is chosen when the heap is made, and the switch is \
             not in this build (HOME-3033's branch)",
        ),
    },
    Spec {
        name: "LARP_FRAMEC_SCHED",
        flip: Flip::Refused(
            "not in this build (HOME-3004's branch). A per-list recording choice, so flip-safe at a frame boundary once \
             its reader reads larp_core::hotab::on each frame instead of a OnceLock",
        ),
    },
    Spec {
        name: "LARP_GEOMETRY_TILED",
        flip: Flip::Refused(
            "its effect accumulates: streamed geometry is mapped as it streams in, so a flip only changes what streams \
             later; judge it by a full-run ABBA on the moving route",
        ),
    },
    Spec {
        name: "LARP_RT_FAST_TRACE",
        flip: Flip::Refused(
            "acceleration structures are sized from prebuild info taken with the old flags, and an in-place update \
             must keep its source build's flags; a flip needs every structure rebuilt and re-sized",
        ),
    },
];

/// The registry's entry for `name`.
pub fn spec(name: &str) -> Option<&'static Spec> {
    REGISTRY.iter().find(|s| s.name.eq_ignore_ascii_case(name))
}

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------

/// Bumped at every flip: a [`Hot`] reads its switch again after one.
static GENERATION: AtomicU64 = AtomicU64::new(1);
/// The flipped switches' values (`None`: unset).
static VALUES: Mutex<Vec<(&'static str, Option<String>)>> = Mutex::new(Vec::new());

/// A switch's value: as last flipped, otherwise the environment's.
pub fn var(name: &str) -> Option<String> {
    let values = VALUES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, v)) = values.iter().find(|(n, _)| *n == name) {
        return v.clone();
    }
    drop(values);
    crate::switch::var(name).ok()
}

/// An on/off switch, as [`crate::switch::on`] reads it, flipped values first.
pub fn on(name: &str) -> bool {
    crate::switch::value_on(name, var(name).as_deref().map(OsStr::new))
}

/// A reader's cached value of a flip-safe switch: read again only after a
/// flip (one load to check).
pub struct Hot(AtomicU64);

impl Hot {
    pub const fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    /// The value, `read` again after a flip.
    pub fn get(&self, read: impl FnOnce() -> u8) -> u8 {
        let generation = GENERATION.load(Relaxed);
        let held = self.0.load(Relaxed);
        if held >> 8 == generation {
            return held as u8;
        }
        let value = read();
        self.0.store(generation << 8 | u64::from(value), Relaxed);
        value
    }
}

impl Default for Hot {
    fn default() -> Self {
        Self::new()
    }
}

fn flip(name: &'static str, value: Option<String>) {
    let mut values = VALUES.lock().unwrap_or_else(|e| e.into_inner());
    match values.iter_mut().find(|(n, _)| *n == name) {
        Some(slot) => slot.1 = value,
        None => values.push((name, value)),
    }
    GENERATION.fetch_add(1, Relaxed);
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

/// A command of the control channel (the module's doc).
#[derive(Clone, Debug, PartialEq)]
pub enum Cmd {
    Set { name: String, value: Option<String> },
    Reload { label: String },
    Lap(Lap),
    Seg { label: String, settle: u32, frames: u32, shots: Vec<u32> },
    Shot { label: String },
    Mark { text: String },
}

/// A lap asked for: its label, the stretch of the route, the frames held
/// still before it, the lap frames screenshotted.
#[derive(Clone, Debug, PartialEq)]
pub struct Lap {
    pub label: String,
    pub from_s: f32,
    pub len_s: f32,
    pub settle: u32,
    pub shots: Vec<u32>,
}

/// Default settle frames before a lap or a segment.
pub const SETTLE: u32 = 90;
/// Default segment length (frames).
pub const SEG_FRAMES: u32 = 150;

fn label_ok(label: &str) -> bool {
    !label.is_empty() && label.len() <= 32 && label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Parses `<seq> <command> ...`.
pub fn parse(line: &str) -> Result<(u64, Cmd), String> {
    let mut words = line.split_whitespace();
    let seq = words
        .next()
        .and_then(|w| w.parse::<u64>().ok())
        .ok_or_else(|| format!("no sequence number: {line:?}"))?;
    let verb = words.next().ok_or("no command")?;
    let rest: Vec<&str> = words.collect();
    let label = |rest: &[&str]| -> Result<String, String> {
        let l = rest.first().ok_or("no label")?;
        if label_ok(l) { Ok((*l).to_owned()) } else { Err(format!("bad label {l:?} (letters, digits, _ and -)")) }
    };
    let opts = |rest: &[&str]| -> Result<HashMap<String, String>, String> {
        rest.iter()
            .map(|w| {
                w.split_once('=')
                    .map(|(k, v)| (k.to_ascii_lowercase(), v.to_owned()))
                    .ok_or_else(|| format!("expected key=value, got {w:?}"))
            })
            .collect()
    };
    let num = |o: &HashMap<String, String>, k: &str, d: f32| -> Result<f32, String> {
        o.get(k).map_or(Ok(d), |v| v.parse::<f32>().map_err(|_| format!("{k}={v:?} is not a number")))
    };
    let frames = |o: &HashMap<String, String>, k: &str, d: u32| -> Result<u32, String> {
        o.get(k).map_or(Ok(d), |v| v.parse::<u32>().map_err(|_| format!("{k}={v:?} is not a frame count")))
    };
    let shots = |o: &HashMap<String, String>| -> Result<Vec<u32>, String> {
        o.get("shots").map_or(Ok(Vec::new()), |v| {
            v.split(',').filter(|s| !s.is_empty()).map(|s| s.parse::<u32>().map_err(|_| format!("shots: {s:?}"))).collect()
        })
    };
    let cmd = match verb.to_ascii_lowercase().as_str() {
        "set" => {
            let what = rest.first().ok_or("set: no NAME=VALUE")?;
            let (name, value) = what.split_once('=').ok_or("set: expected NAME=VALUE")?;
            if rest.len() > 1 {
                return Err("set: one NAME=VALUE (no spaces in the value)".into());
            }
            Cmd::Set { name: name.to_owned(), value: Some(value.to_owned()) }
        }
        "unset" => Cmd::Set { name: (*rest.first().ok_or("unset: no NAME")?).to_owned(), value: None },
        "reload" => Cmd::Reload { label: label(&rest)? },
        "lap" => {
            let o = opts(&rest[1.min(rest.len())..])?;
            let lap = Lap {
                label: label(&rest)?,
                from_s: num(&o, "from", 0.0)?,
                len_s: num(&o, "len", 20.0)?,
                settle: frames(&o, "settle", SETTLE)?,
                shots: shots(&o)?,
            };
            if !(lap.from_s >= 0.0 && lap.len_s > 0.0 && lap.len_s <= 600.0) {
                return Err("lap: from >= 0 and 0 < len <= 600".into());
            }
            Cmd::Lap(lap)
        }
        "seg" => {
            let o = opts(&rest[1.min(rest.len())..])?;
            let n = frames(&o, "frames", SEG_FRAMES)?;
            if n == 0 {
                return Err("seg: frames > 0".into());
            }
            Cmd::Seg { label: label(&rest)?, settle: frames(&o, "settle", SETTLE)?, frames: n, shots: shots(&o)? }
        }
        "shot" => Cmd::Shot { label: label(&rest)? },
        "mark" => Cmd::Mark { text: rest.join(" ") },
        other => return Err(format!("unknown command {other:?}")),
    };
    Ok((seq, cmd))
}

// ---------------------------------------------------------------------------
// The session
// ---------------------------------------------------------------------------

/// A frame's figures at its present (`larp_gpu`'s frame record).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Figures {
    /// The host's present count (`larp_gpu::queue::presented`), for the log.
    pub presented: u64,
    pub frame_ms: f32,
    pub prep_ms: f32,
    pub wait_ms: f32,
    pub sleep_ms: f32,
    /// The card had nothing of ours queued.
    pub idle_ms: f32,
    pub draws: u32,
    pub dispatches: u32,
    /// Host pipelines being made at the present.
    pub compiling: u32,
}

/// What the present's side does for the session.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// Read the shader replacements again (no toast).
    Reload,
    /// A screenshot of the next frame, written to this file name (in `shots/`).
    Shot(String),
}

/// What the route's side tells and asks (one tick a game frame).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RouteAt {
    /// Seconds into the route at this game frame.
    pub t: f32,
    pub game_frame: i64,
}

/// Where the session writes.
pub trait Sink: Send {
    fn out(&mut self, line: &str);
    fn frames(&mut self, line: &str);
    fn passes(&mut self, line: &str);
}

#[derive(Debug)]
enum Busy {
    Reload { seq: u64, label: String, base: u64 },
    /// Asked of the route; the segment opens when it says the flight began.
    Lap { seq: u64, lap: Lap, seg: Option<usize> },
    Seg { seq: u64, seg: usize },
}

#[derive(Debug)]
struct Segment {
    label: String,
    kind: &'static str,
    /// Its first and (once ended) last frame, in session frames.
    first: u64,
    last: Option<u64>,
    /// Frames to take before it opens (a `seg`'s settle).
    shots: Vec<u32>,
    /// For a `seg`: its length.
    frames: u32,
    flushed: bool,
    /// The sums of its frames: frame ms, idle ms, card ms per queue.
    sums: [f64; 4],
    count: u64,
}

#[derive(Debug, Clone)]
struct Row {
    frame: u64,
    seg: usize,
    k: u64,
    figures: Figures,
    route: RouteAt,
    shot: bool,
    card: [f64; 2],
}

/// The frames after a frame's present when its card time is taken as all
/// landed (lists land a few frames behind; `crate`'s profile gives up at 30).
pub const LANDED_AFTER: u64 = 30;

/// The session's state: pure, so tests drive it frame by frame.
pub struct Session {
    sink: Box<dyn Sink>,
    frame: u64,
    queue: VecDeque<(u64, Cmd)>,
    busy: Option<Busy>,
    segments: Vec<Segment>,
    rows: VecDeque<Row>,
    /// Card time by (segment, queue, name): ms and stretches.
    passes: HashMap<(usize, usize, String), (f64, u64)>,
    /// Lap asked of the route, not yet taken.
    lap_ask: Option<Lap>,
    /// The route said the flight began / ended (since the last frame).
    began: bool,
    ended: bool,
    route: RouteAt,
    route_flying: bool,
    seg_waiting: Option<(u64, usize)>,
}

impl Session {
    pub fn new(mut sink: Box<dyn Sink>) -> Self {
        sink.frames(
            "seg,label,kind,k,frame,presented,route_t,game_frame,frame_ms,prep_ms,wait_ms,sleep_ms,idle_ms,busy_ms,\
             card_gfx_ms,card_compute_ms,draws,dispatches,compiling,shot",
        );
        sink.passes("seg,label,kind,frames,queue,name,ms_per_frame,stretches_per_frame");
        Self {
            sink,
            frame: 0,
            queue: VecDeque::new(),
            busy: None,
            segments: Vec::new(),
            rows: VecDeque::new(),
            passes: HashMap::new(),
            lap_ask: None,
            began: false,
            ended: false,
            route: RouteAt::default(),
            route_flying: false,
            seg_waiting: None,
        }
    }

    /// Session frames presented so far: a list closed now belongs to the
    /// frame after.
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// A line read from `hotab.cmd`.
    pub fn command(&mut self, line: &str) {
        match parse(line) {
            Ok(c) => self.queue.push_back(c),
            Err(why) => {
                let seq = line.split_whitespace().next().unwrap_or("?").to_owned();
                tracing::warn!("hotab: refused {line:?}: {why}");
                self.sink.out(&format!("{seq} refused {why}"));
            }
        }
    }

    /// The route can fly laps (a frame-locked path flight is up).
    pub fn route_ready(&mut self, flying: bool) {
        self.route_flying = flying;
    }

    /// The route takes the lap asked for, if any.
    pub fn take_lap(&mut self) -> Option<Lap> {
        self.lap_ask.take()
    }

    pub fn route_at(&mut self, at: RouteAt) {
        self.route = at;
    }

    /// The lap's flight began (its first measured frame comes next).
    pub fn lap_began(&mut self) {
        self.began = true;
    }

    /// The lap's flight reached its end.
    pub fn lap_ended(&mut self) {
        self.ended = true;
    }

    /// The route stopped: a lap under way cannot finish.
    pub fn route_stopped(&mut self, why: &str) {
        self.route_flying = false;
        if let Some(Busy::Lap { seq, .. }) = &self.busy {
            let seq = *seq;
            self.sink.out(&format!("{seq} failed the route stopped: {why}"));
            self.busy = None;
            if let Some(seg) = self.segments.last_mut()
                && seg.last.is_none()
            {
                seg.last = Some(self.frame);
            }
        }
    }

    fn open(&mut self, label: &str, kind: &'static str, first: u64, shots: Vec<u32>, frames: u32) -> usize {
        self.segments.push(Segment {
            label: label.to_owned(),
            kind,
            first,
            last: None,
            shots,
            frames,
            flushed: false,
            sums: [0.0; 4],
            count: 0,
        });
        self.segments.len() - 1
    }

    /// The segment frame `frame` (a session frame) belongs to.
    fn segment_of(&self, frame: u64) -> Option<usize> {
        self.segments.iter().rposition(|s| frame >= s.first && s.last.is_none_or(|l| frame <= l))
    }

    /// The card time of a list closed when the session was at frame
    /// `tag` (so of frame `tag + 1`), on `queue`, `ms` in all.
    pub fn card(&mut self, tag: u64, queue: usize, ms: f64) {
        let frame = tag + 1;
        if let Some(row) = self.rows.iter_mut().find(|r| r.frame == frame) {
            row.card[queue.min(1)] += ms;
        }
    }

    /// One stretch of a landed list's card time, under its kind's name.
    pub fn pass(&mut self, tag: u64, queue: usize, name: &str, ms: f64) {
        let Some(seg) = self.segment_of(tag + 1) else {
            return;
        };
        if self.segments[seg].flushed {
            return;
        }
        let entry = match self.passes.get_mut(&(seg, queue, name.to_owned())) {
            Some(e) => e,
            None => self.passes.entry((seg, queue, name.to_owned())).or_default(),
        };
        entry.0 += ms;
        entry.1 += 1;
    }

    /// A frame boundary: the frame just presented, with its figures, and
    /// how many shader replacement reloads have finished.
    pub fn present(&mut self, figures: Figures, reloads_done: u64) -> Vec<Action> {
        self.frame += 1;
        let frame = self.frame;
        let mut actions = Vec::new();

        // The frame just presented, in its segment.
        if let Some(seg) = self.segment_of(frame).filter(|&s| self.segments[s].first <= frame) {
            let k = frame - self.segments[seg].first;
            let shot = self.segments[seg].shots.contains(&(k as u32));
            if shot {
                let s = &self.segments[seg];
                actions.push(Action::Shot(format!("{:03}-{}-k{k}.png", seg, s.label)));
            }
            self.rows.push_back(Row { frame, seg, k, figures, route: self.route, shot, card: [0.0; 2] });
        }

        // Lap progress, as the route told it since the last present.
        if std::mem::take(&mut self.began)
            && let Some(Busy::Lap { lap, seg: None, .. }) = &self.busy
        {
            let (label, shots) = (lap.label.clone(), lap.shots.clone());
            let opened = self.open(&label, "lap", frame + 1, shots, 0);
            if let Some(Busy::Lap { seg, .. }) = &mut self.busy {
                *seg = Some(opened);
            }
            tracing::info!(
                "hotab: lap {label} began at frame {} (presented {})",
                frame + 1,
                figures.presented + 1
            );
        }
        if std::mem::take(&mut self.ended)
            && let Some(Busy::Lap { seq, seg: Some(seg), lap, .. }) = &self.busy
        {
            let (seq, seg, label) = (*seq, *seg, lap.label.clone());
            self.segments[seg].last = Some(frame);
            let n = frame + 1 - self.segments[seg].first;
            tracing::info!("hotab: lap {label} ended at frame {frame} ({n} frames)");
            self.sink.out(&format!("{seq} ok lap {label} seg={seg} frames={n} frame={frame}"));
            self.busy = None;
        }

        // A `seg` waiting out its settle, or running out its frames.
        if let Some((open_at, seg)) = self.seg_waiting
            && frame + 1 >= open_at
        {
            self.seg_waiting = None;
            self.segments[seg].first = open_at;
        }
        if let Some(Busy::Seg { seq, seg }) = &self.busy {
            let (seq, seg) = (*seq, *seg);
            let (first, frames) = (self.segments[seg].first, self.segments[seg].frames);
            if self.seg_waiting.is_none() && frame + 1 >= first + u64::from(frames) {
                self.segments[seg].last = Some(frame);
                let label = self.segments[seg].label.clone();
                tracing::info!("hotab: segment {label} ended at frame {frame}");
                self.sink.out(&format!("{seq} ok seg {label} seg={seg} frames={frames} frame={frame}"));
                self.busy = None;
            }
        }

        // A reload finished.
        if let Some(Busy::Reload { seq, label, base }) = &self.busy
            && reloads_done > *base
        {
            tracing::info!("hotab: set LARP_SHADER_REPLACE={label} at frame {frame} (presented {})", figures.presented);
            self.sink.out(&format!("{seq} ok reload {label} frame={frame}"));
            self.busy = None;
        }

        // The next commands, while none is under way.
        while self.busy.is_none() {
            let Some((seq, cmd)) = self.queue.pop_front() else {
                break;
            };
            match cmd {
                Cmd::Set { name, value } => match spec(&name).map(|s| (s.name, s.flip)) {
                    Some((name, Flip::Frame)) => {
                        flip(name, value.clone());
                        let v = value.as_deref().unwrap_or("<unset>");
                        tracing::info!("hotab: set {name}={v} at frame {frame} (presented {})", figures.presented);
                        self.sink.out(&format!("{seq} ok set {name}={v} frame={frame}"));
                    }
                    Some((name, Flip::Reload)) => {
                        self.refuse(seq, &format!("{name}: put the arm's files in the folder and send `reload <label>`"))
                    }
                    Some((name, Flip::Refused(why))) => self.refuse(seq, &format!("{name} is not flip-safe: {why}")),
                    None => self.refuse(seq, &format!("{name} is not a registered switch")),
                },
                Cmd::Reload { label } => {
                    actions.push(Action::Reload);
                    self.busy = Some(Busy::Reload { seq, label, base: reloads_done });
                }
                Cmd::Lap(lap) => {
                    if !self.route_flying {
                        self.refuse(seq, "lap: no frame-locked path flight (LARP_BENCH_ROUTE + LARP_BENCH_FRAME_LOCK)");
                        continue;
                    }
                    self.lap_ask = Some(lap.clone());
                    self.busy = Some(Busy::Lap { seq, lap, seg: None });
                }
                Cmd::Seg { label, settle, frames, shots } => {
                    let open_at = frame + 1 + u64::from(settle);
                    let seg = self.open(&label, "seg", u64::MAX, shots, frames);
                    self.seg_waiting = Some((open_at, seg));
                    self.busy = Some(Busy::Seg { seq, seg });
                }
                Cmd::Shot { label } => {
                    actions.push(Action::Shot(format!("shot-{label}-f{}.png", frame + 1)));
                    self.sink.out(&format!("{seq} ok shot {label} frame={}", frame + 1));
                }
                Cmd::Mark { text } => {
                    tracing::info!("hotab: mark at frame {frame}: {text}");
                    self.sink.out(&format!("{seq} ok mark frame={frame}"));
                }
            }
        }
        self.flush(frame, false);
        actions
    }

    fn refuse(&mut self, seq: u64, why: &str) {
        tracing::warn!("hotab: refused command {seq}: {why}");
        self.sink.out(&format!("{seq} refused {why}"));
    }

    /// Writes the rows whose card time has landed, and the segments ended
    /// long enough ago (all of it with `all`).
    pub fn flush(&mut self, frame: u64, all: bool) {
        while let Some(row) = self.rows.front() {
            if !all && row.frame + LANDED_AFTER > frame {
                break;
            }
            let r = self.rows.pop_front().expect("front");
            let s = &mut self.segments[r.seg];
            let f = r.figures;
            let busy = (f.frame_ms - f.idle_ms).max(0.0);
            if !r.shot {
                for (sum, v) in s.sums.iter_mut().zip([f.frame_ms as f64, busy as f64, r.card[0], r.card[1]]) {
                    *sum += v;
                }
                s.count += 1;
            }
            let line = format!(
                "{},{},{},{},{},{},{:.4},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{}",
                r.seg,
                s.label,
                s.kind,
                r.k,
                r.frame,
                f.presented,
                r.route.t,
                r.route.game_frame,
                f.frame_ms,
                f.prep_ms,
                f.wait_ms,
                f.sleep_ms,
                f.idle_ms,
                busy,
                r.card[0],
                r.card[1],
                f.draws,
                f.dispatches,
                f.compiling,
                u8::from(r.shot),
            );
            self.sink.frames(&line);
        }
        for seg in 0..self.segments.len() {
            let s = &self.segments[seg];
            let Some(last) = s.last else {
                continue;
            };
            if s.flushed || (!all && last + LANDED_AFTER > frame) {
                continue;
            }
            let frames = (last + 1).saturating_sub(s.first).max(1);
            let mut rows: Vec<(&(usize, usize, String), &(f64, u64))> =
                self.passes.iter().filter(|((g, _, _), _)| *g == seg).collect();
            rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
            let mut lines = Vec::new();
            for ((_, queue, name), (ms, n)) in rows {
                let name = name.replace(['"', '\n', '\r'], " ");
                lines.push(format!(
                    "{seg},{},{},{frames},{},\"{name}\",{:.4},{:.2}",
                    s.label,
                    s.kind,
                    ["graphics", "compute"][(*queue).min(1)],
                    ms / frames as f64,
                    *n as f64 / frames as f64
                ));
            }
            let n = s.count.max(1) as f64;
            let summary = format!(
                "summary seg={seg} label={} kind={} frames={} frame_ms={:.3} busy_ms={:.3} card_gfx_ms={:.3} card_compute_ms={:.3}",
                s.label,
                s.kind,
                s.count,
                s.sums[0] / n,
                s.sums[1] / n,
                s.sums[2] / n,
                s.sums[3] / n
            );
            for l in lines {
                self.sink.passes(&l);
            }
            self.passes.retain(|(g, _, _), _| *g != seg);
            self.segments[seg].flushed = true;
            tracing::info!("hotab: {summary}");
            self.sink.out(&summary);
        }
    }
}

// ---------------------------------------------------------------------------
// The live session (one per process)
// ---------------------------------------------------------------------------

/// 0: not looked at yet; 1: off; 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);
static SESSION: Mutex<Option<Session>> = Mutex::new(None);
static INBOX: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// The session's frame count, for tagging lists without the lock.
static FRAME: AtomicU64 = AtomicU64::new(0);
/// A lap is asked of the route (checked without the lock each tick).
static LAP_ASKED: AtomicBool = AtomicBool::new(false);
static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Whether a folder is one the session may write in: not the game's cache
/// or data (nor `LARP_DATA_DIR` / `LARP_CACHE_DIR`).
pub fn dir_allowed(dir: &Path, others: &[PathBuf]) -> Result<(), String> {
    let norm = |p: &Path| p.to_string_lossy().replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase();
    let d = norm(dir);
    if d.is_empty() {
        return Err("empty".into());
    }
    let mut banned = vec![r"c:\larp\cache".to_owned(), r"c:\larp\data".to_owned()];
    banned.extend(others.iter().map(|p| norm(p)).filter(|p| !p.is_empty()));
    for b in banned {
        if d == b || d.starts_with(&format!("{b}\\")) {
            return Err(format!("{} is inside {b}; use the run's own scratch folder", dir.display()));
        }
    }
    Ok(())
}

struct Files {
    out: std::fs::File,
    frames: std::io::BufWriter<std::fs::File>,
    passes: std::fs::File,
}

impl Sink for Files {
    fn out(&mut self, line: &str) {
        let _ = self.frames.flush();
        let _ = writeln!(self.out, "{line}");
        let _ = self.out.flush();
    }
    fn frames(&mut self, line: &str) {
        let _ = writeln!(self.frames, "{line}");
    }
    fn passes(&mut self, line: &str) {
        let _ = writeln!(self.passes, "{line}");
        let _ = self.passes.flush();
        let _ = self.frames.flush();
    }
}

fn start() -> bool {
    let Some(dir) = crate::switch::var_os("LARP_HOTAB_DIR").filter(|d| !d.is_empty()) else {
        return false;
    };
    let dir = PathBuf::from(dir);
    let others: Vec<PathBuf> =
        ["LARP_DATA_DIR", "LARP_CACHE_DIR"].iter().filter_map(crate::switch::var_os).map(PathBuf::from).collect();
    if let Err(why) = dir_allowed(&dir, &others) {
        tracing::warn!("hotab: off: LARP_HOTAB_DIR refused: {why}");
        return false;
    }
    let open = || -> std::io::Result<Files> {
        std::fs::create_dir_all(dir.join("shots"))?;
        let create = |n: &str| std::fs::File::create(dir.join(n));
        Ok(Files { out: create("hotab.out")?, frames: std::io::BufWriter::new(create("frames.csv")?), passes: create("passes.csv")? })
    };
    let files = match open() {
        Ok(f) => f,
        Err(e) => {
            tracing::warn!("hotab: off: {}: {e}", dir.display());
            return false;
        }
    };
    let cmd = dir.join("hotab.cmd");
    if !cmd.exists() {
        let _ = std::fs::write(&cmd, b"");
    }
    let _ = DIR.set(dir.clone());
    *SESSION.lock().unwrap_or_else(|e| e.into_inner()) = Some(Session::new(Box::new(files)));
    if let Err(e) = std::thread::Builder::new().name("larp-hotab".into()).spawn(move || read_commands(&cmd)) {
        tracing::warn!("hotab: off: no reader thread: {e}");
        return false;
    }
    let names: Vec<String> = REGISTRY
        .iter()
        .map(|s| format!("{}{}", s.name, if matches!(s.flip, Flip::Refused(_)) { " (refused)" } else { "" }))
        .collect();
    tracing::info!("hotab: on, folder {}; switches: {}", dir.display(), names.join(", "));
    true
}

/// The reader thread: what is appended to `hotab.cmd`, line by line.
fn read_commands(path: &Path) {
    use std::io::{Read, Seek, SeekFrom};
    let mut at = 0u64;
    let mut partial = String::new();
    loop {
        std::thread::sleep(std::time::Duration::from_millis(20));
        let Ok(mut f) = std::fs::File::open(path) else {
            continue;
        };
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        if len < at {
            at = 0;
            partial.clear();
        }
        if len == at || f.seek(SeekFrom::Start(at)).is_err() {
            continue;
        }
        let mut buf = Vec::new();
        if f.take(len - at).read_to_end(&mut buf).is_err() {
            continue;
        }
        at += buf.len() as u64;
        partial.push_str(&String::from_utf8_lossy(&buf));
        let mut lines = Vec::new();
        while let Some(n) = partial.find('\n') {
            let line: String = partial.drain(..=n).collect();
            let line = line.trim().trim_start_matches('\u{feff}').to_owned();
            if !line.is_empty() {
                lines.push(line);
            }
        }
        if !lines.is_empty() {
            INBOX.lock().unwrap_or_else(|e| e.into_inner()).extend(lines);
        }
    }
}

/// Whether the session is on (`LARP_HOTAB_DIR`); looked at once.
#[inline]
pub fn active() -> bool {
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| STATE.store(if start() { 2 } else { 1 }, Relaxed));
            STATE.load(Relaxed) == 2
        }
    }
}

/// The session's folder, when on.
pub fn dir() -> Option<&'static Path> {
    DIR.get().map(PathBuf::as_path)
}

fn with<R>(f: impl FnOnce(&mut Session) -> R) -> Option<R> {
    if !active() {
        return None;
    }
    SESSION.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(f)
}

/// At each present (the frame boundary).
pub fn present(figures: Figures, reloads_done: u64) -> Vec<Action> {
    let lines = std::mem::take(&mut *INBOX.lock().unwrap_or_else(|e| e.into_inner()));
    with(|s| {
        for l in &lines {
            s.command(l);
        }
        let actions = s.present(figures, reloads_done);
        FRAME.store(s.frame(), Relaxed);
        LAP_ASKED.store(s.lap_ask.is_some(), Relaxed);
        actions
    })
    .unwrap_or_default()
}

/// The session frame a list closing now is tagged with.
#[inline]
pub fn frame_tag() -> u64 {
    FRAME.load(Relaxed)
}

/// A landed list's card time (`tag` from [`frame_tag`] at its close).
pub fn card(tag: u64, queue: usize, ms: f64, stretches: &[(&str, f64)]) {
    with(|s| {
        s.card(tag, queue, ms);
        for (name, ms) in stretches {
            s.pass(tag, queue, name, *ms);
        }
    });
}

/// The route: whether a frame-locked path flight is up.
pub fn route_ready(flying: bool) {
    with(|s| s.route_ready(flying));
}

/// The route: the lap asked for, if any (one atomic load when none).
pub fn take_lap() -> Option<Lap> {
    if !LAP_ASKED.load(Relaxed) {
        return None;
    }
    LAP_ASKED.store(false, Relaxed);
    with(Session::take_lap).flatten()
}

pub fn route_at(t: f32, game_frame: i64) {
    with(|s| s.route_at(RouteAt { t, game_frame }));
}

pub fn lap_began() {
    with(Session::lap_began);
}

pub fn lap_ended() {
    with(Session::lap_ended);
}

pub fn route_stopped(why: &str) {
    with(|s| s.route_stopped(why));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[derive(Clone, Default)]
    struct Mem(Arc<Mutex<(Vec<String>, Vec<String>, Vec<String>)>>);
    impl Sink for Mem {
        fn out(&mut self, l: &str) {
            self.0.lock().unwrap().0.push(l.into());
        }
        fn frames(&mut self, l: &str) {
            self.0.lock().unwrap().1.push(l.into());
        }
        fn passes(&mut self, l: &str) {
            self.0.lock().unwrap().2.push(l.into());
        }
    }
    impl Mem {
        fn out(&self) -> Vec<String> {
            self.0.lock().unwrap().0.clone()
        }
        fn frames(&self) -> Vec<String> {
            self.0.lock().unwrap().1.clone()
        }
        fn passes(&self) -> Vec<String> {
            self.0.lock().unwrap().2.clone()
        }
    }

    fn fig(ms: f32) -> Figures {
        Figures { frame_ms: ms, idle_ms: 1.0, draws: 100, ..Default::default() }
    }

    #[test]
    fn commands_parse() {
        assert_eq!(
            parse("3 set LARP_FRAMEC_SCHED=1").unwrap(),
            (3, Cmd::Set { name: "LARP_FRAMEC_SCHED".into(), value: Some("1".into()) })
        );
        assert_eq!(parse("4 unset LARP_X").unwrap().1, Cmd::Set { name: "LARP_X".into(), value: None });
        assert_eq!(
            parse("5 lap A1 from=12.5 len=20 settle=60 shots=10,300").unwrap().1,
            Cmd::Lap(Lap { label: "A1".into(), from_s: 12.5, len_s: 20.0, settle: 60, shots: vec![10, 300] })
        );
        assert_eq!(
            parse("6 seg B settle=30 frames=150").unwrap().1,
            Cmd::Seg { label: "B".into(), settle: 30, frames: 150, shots: vec![] }
        );
        assert_eq!(parse("7 reload B").unwrap().1, Cmd::Reload { label: "B".into() });
        for bad in ["set X=1", "8 lap", "9 lap A len=0", "10 seg A frames=0", "11 lap A/../x", "12 fly", "13 set X 1"] {
            assert!(parse(bad).is_err(), "{bad:?} should be refused");
        }
    }

    #[test]
    fn the_registry_refuses_what_is_not_flip_safe_and_says_why() {
        let names: Vec<&str> = REGISTRY.iter().map(|s| s.name).collect();
        for n in [
            "LARP_SL_PRESENT_QUEUE",
            "LARP_SL_BUFFERS",
            "LARP_FEED_DIRECT",
            "LARP_FRAMEC_SCHED",
            "LARP_GEOMETRY_TILED",
            "LARP_RT_FAST_TRACE",
            "LARP_SHADER_REPLACE",
        ] {
            assert!(names.contains(&n), "{n} is in the registry");
        }
        let mem = Mem::default();
        let mut s = Session::new(Box::new(mem.clone()));
        s.command("1 set LARP_RT_FAST_TRACE=tlas");
        s.command("2 set LARP_NOT_A_SWITCH=1");
        s.command("3 set LARP_SHADER_REPLACE=x");
        s.present(fig(30.0), 0);
        let out = mem.out();
        assert!(out[0].starts_with("1 refused LARP_RT_FAST_TRACE is not flip-safe: "), "{out:?}");
        assert!(out[1].starts_with("2 refused LARP_NOT_A_SWITCH is not a registered switch"), "{out:?}");
        assert!(out[2].starts_with("3 refused LARP_SHADER_REPLACE: put the arm's files"), "{out:?}");
        assert_eq!(var("LARP_RT_FAST_TRACE"), std::env::var("LARP_RT_FAST_TRACE").ok(), "a refused set changes nothing");
    }

    #[test]
    fn the_mesh_split_arm_sets_at_a_frame_boundary() {
        let mem = Mem::default();
        let mut s = Session::new(Box::new(mem.clone()));
        s.command("1 set LARP_MESH_SPLIT_DRAW=0");
        assert_eq!(var("LARP_MESH_SPLIT_DRAW"), std::env::var("LARP_MESH_SPLIT_DRAW").ok(), "not before the present");
        s.present(fig(30.0), 0);
        assert!(mem.out()[0].starts_with("1 ok"), "{:?}", mem.out());
        assert_eq!(var("LARP_MESH_SPLIT_DRAW").as_deref(), Some("0"));
        flip("LARP_MESH_SPLIT_DRAW", None);
    }

    #[test]
    fn a_flip_reaches_hot_readers_once() {
        static READER: Hot = Hot::new();
        let mut reads = 0;
        let mut read = || {
            reads += 1;
            u8::from(on("LARP_HOTAB_TEST_SWITCH"))
        };
        assert_eq!(READER.get(&mut read), 0);
        assert_eq!(READER.get(&mut read), 0);
        flip("LARP_HOTAB_TEST_SWITCH", Some("1".into()));
        assert_eq!(READER.get(&mut read), 1);
        assert_eq!(READER.get(&mut read), 1);
        flip("LARP_HOTAB_TEST_SWITCH", None);
        assert_eq!(READER.get(&mut read), 0);
        assert_eq!(reads, 3, "read again only after a flip");
    }

    #[test]
    fn a_reload_waits_for_its_end_and_the_next_command_waits_for_it() {
        let mem = Mem::default();
        let mut s = Session::new(Box::new(mem.clone()));
        s.command("1 reload B");
        s.command("2 mark after");
        assert_eq!(s.present(fig(30.0), 5), vec![Action::Reload]);
        assert!(mem.out().is_empty(), "the mark waits for the reload");
        assert!(s.present(fig(30.0), 5).is_empty());
        s.present(fig(30.0), 6);
        assert_eq!(mem.out(), vec!["1 ok reload B frame=3", "2 ok mark frame=3"]);
    }

    #[test]
    fn a_lap_is_a_segment_from_the_flight_s_start_to_its_end() {
        let mem = Mem::default();
        let mut s = Session::new(Box::new(mem.clone()));
        s.command("1 lap A len=10 shots=1");
        s.present(fig(30.0), 0);
        assert!(mem.out()[0].starts_with("1 refused lap: no frame-locked path flight"), "{:?}", mem.out());
        s.route_ready(true);
        s.command("2 lap A len=10 shots=1");
        s.present(fig(30.0), 0); // frame 2: asked
        let lap = s.take_lap().expect("the route takes the lap");
        assert_eq!(lap.label, "A");
        s.present(fig(30.0), 0); // frame 3: settling
        s.lap_began();
        s.present(fig(30.0), 0); // frame 4: the lap opens at frame 5
        let mut shots = Vec::new();
        for (i, ms) in [33.0, 34.0, 35.0].into_iter().enumerate() {
            s.route_at(RouteAt { t: i as f32 / 30.0, game_frame: 100 + i as i64 });
            shots.extend(s.present(fig(ms), 0)); // frames 5, 6, 7
            s.card(4 + i as u64, 0, 20.0);
            s.pass(4 + i as u64, 0, "draws: x", 12.0);
            s.pass(4 + i as u64, 1, "dispatch: y", 3.0);
        }
        assert_eq!(shots, vec![Action::Shot("000-A-k1.png".into())]);
        s.lap_ended();
        s.present(fig(30.0), 0); // frame 8: ended (frame 8 is its last)
        s.card(7, 0, 20.0);
        s.pass(7, 0, "draws: x", 12.0);
        assert_eq!(mem.out()[1], "2 ok lap A seg=0 frames=4 frame=8");
        s.present(fig(30.0), 0);
        s.pass(8, 0, "draws: x", 99.0); // after the lap: not counted
        s.flush(1000, false);
        let frames = mem.frames();
        assert_eq!(frames.len(), 1 + 4, "header + four lap frames: {frames:?}");
        assert!(frames[1].starts_with("0,A,lap,0,5,"), "{}", frames[1]);
        assert!(frames[2].ends_with(",1"), "k=1 was screenshotted: {}", frames[2]);
        let passes = mem.passes();
        assert_eq!(passes[1], "0,A,lap,4,graphics,\"draws: x\",12.0000,1.00");
        assert_eq!(passes[2], "0,A,lap,4,compute,\"dispatch: y\",2.2500,0.75");
        let summary = mem.out().into_iter().find(|l| l.starts_with("summary")).unwrap();
        // k=1 (34 ms) was the shot frame: left out of the means.
        assert!(summary.contains("frames=3 frame_ms=32.667"), "{summary}");
        assert!(summary.contains("card_gfx_ms=20.000"), "{summary}");
    }

    #[test]
    fn a_seg_skips_its_settle_frames() {
        let mem = Mem::default();
        let mut s = Session::new(Box::new(mem.clone()));
        s.command("1 seg B settle=2 frames=3");
        for _ in 0..8 {
            s.present(fig(30.0), 0);
        }
        // Asked at frame 1; frames 2-3 settle; 4-6 the segment.
        assert_eq!(mem.out(), vec!["1 ok seg B seg=0 frames=3 frame=6"]);
        s.flush(1000, true);
        let ks: Vec<String> = mem.frames().iter().skip(1).map(|l| l.split(',').take(5).collect::<Vec<_>>().join(",")).collect();
        assert_eq!(ks, ["0,B,seg,0,4", "0,B,seg,1,5", "0,B,seg,2,6"]);
    }

    #[test]
    fn the_folder_may_not_be_the_game_s_cache_or_data() {
        assert!(dir_allowed(Path::new(r"C:\larp\scratch\h3176\run1"), &[]).is_ok());
        assert!(dir_allowed(Path::new(r"C:\larp\cache\x"), &[]).is_err());
        assert!(dir_allowed(Path::new("c:/LARP/data"), &[]).is_err());
        assert!(dir_allowed(Path::new(r"D:\larpdata\x"), &[PathBuf::from(r"D:\larpdata")]).is_err());
        assert!(dir_allowed(Path::new(r"C:\larp\cachey"), &[]).is_ok());
    }
}
