// SPDX-License-Identifier: GPL-3.0-or-later
//! Frame tapes: one gzipped JSON-lines file per
//! captured frame, `tape-<frame>.jsonl.gz` (plain `.jsonl` also read), plus
//! an optional `meta.json`. Parsing is lenient: unknown line types and
//! fields are counted and skipped, so a newer recorder still loads.

use crate::spanmap::Span;
use serde_json::Value;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Queue {
    Direct,
    Compute,
    Copy,
    /// The CPU: per-frame dirty spans and presents are host pseudo nodes.
    Host,
}

impl Queue {
    pub fn parse(s: &str) -> Queue {
        match s {
            "compute" => Queue::Compute,
            "copy" => Queue::Copy,
            "host" | "cpu" => Queue::Host,
            _ => Queue::Direct,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Queue::Direct => "direct",
            Queue::Compute => "compute",
            Queue::Copy => "copy",
            Queue::Host => "host",
        }
    }

    /// Index into a fence vector clock (GPU queues only).
    pub fn slot(self) -> usize {
        match self {
            Queue::Direct => 0,
            Queue::Compute => 1,
            Queue::Copy => 2,
            Queue::Host => 3,
        }
    }
}

/// One `cmd` line.
#[derive(Clone, Debug, Default)]
pub struct Cmd {
    pub list: u64,
    pub i: u64,
    pub q: Option<Queue>,
    pub kind: String,
    pub src: String,
    pub progs: Vec<String>,
    /// Canonical text of `shape`, for keys.
    pub shape: String,
    /// Dispatch grid when `shape` is `[x,y,z]`.
    pub grid: Option<[u64; 3]>,
    pub r: Vec<Span>,
    pub w: Vec<Span>,
    pub u: bool,
    /// Must-write spans, if the tape gives them (`"mw"`); otherwise derived from the kind.
    pub mw: Option<Vec<Span>>,
    pub rt: Vec<Span>,
    pub ds: Option<Span>,
    pub rc: Option<String>,
    pub rh: Vec<(usize, String)>,
    /// Output content hashes after the command (`"oh"`, or `"wh"`), per write-span index
    /// (`usize::MAX`: one hash for all writes), optionally per `[mip, slice]`.
    pub oh: Vec<OutHash>,
    pub key_static: Option<String>,
    pub key_dyn: Option<String>,
    pub bar: Option<String>,
    pub ts: Option<(u64, u64)>,
    /// `"det": false` marks a program known not to be deterministic.
    pub det: Option<bool>,
    /// Position of the line in its file, for evidence.
    pub line: usize,
    /// Every field this parser does not consume, verbatim (oh_at, oh_cut, oht, rtd, dsd, wd, ...).
    pub extra: serde_json::Map<String, Value>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OutHash {
    pub w: usize,
    pub h: String,
    pub sub: Option<[u64; 2]>,
}

#[derive(Clone, Debug, Default)]
pub struct Submit {
    pub q: Option<Queue>,
    pub lists: Vec<u64>,
    /// Lists submitted but not on tape (v0.1 `untaped`): their accesses are unknown.
    pub untaped: Vec<u64>,
    pub waits: Vec<(u64, u64)>,
    pub signals: Vec<(u64, u64)>,
    pub seq: Option<u64>,
    pub line: usize,
}

/// A `wait` or `signal` line (v0.1): a queue waits for / signals a fence value.
#[derive(Clone, Debug, Default)]
pub struct Sync {
    pub seq: Option<u64>,
    pub q: Option<Queue>,
    pub wait: bool,
    pub fence: u64,
    pub v: u64,
    pub line: usize,
}

/// A `list` line (v0.1).
#[derive(Clone, Debug, Default)]
pub struct ListInfo {
    pub l: u64,
    pub seq: Option<u64>,
    pub q: Option<Queue>,
    pub n: Option<u64>,
    pub ts: Option<(u64, u64)>,
}

#[derive(Clone, Debug, Default)]
pub struct FrameTape {
    pub f: u64,
    pub cpu_ms: Option<f64>,
    pub dirty: Vec<Span>,
    pub present_ns: Option<u64>,
    pub submits: Vec<Submit>,
    pub syncs: Vec<Sync>,
    pub lists: Vec<ListInfo>,
    pub jitter: Vec<Value>,
    pub cmds: Vec<Cmd>,
    pub presents: Vec<Span>,
    /// Memory the CPU can read during this frame, beyond meta's.
    pub cpu_readable: Vec<Span>,
    pub unknown_lines: usize,
    /// `oh` lines naming no command of the frame.
    pub unmatched_oh: usize,
    /// `oh` lines not yet joined (joined by [`FrameTape::finish`]).
    pub pending_oh: Vec<Value>,
    /// Lines from `late.jsonl.gz` merged into this frame.
    pub late_lines: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Tape {
    pub meta: Option<Value>,
    pub frames: Vec<FrameTape>,
    /// Memory the CPU can read (meta `cpu_readable`): always live.
    pub cpu_readable: Vec<Span>,
    /// Presented image spans from meta (`present`), added to every frame's.
    pub present: Vec<Span>,
    pub source: PathBuf,
    /// Loader notes (which capture was picked, skipped late lines).
    pub notes: Vec<String>,
}

fn span(v: &Value) -> Option<Span> {
    let a = v.as_array()?;
    let s = a.first()?.as_u64()?;
    let e = a.get(1)?.as_u64()?;
    Some((s, e))
}

fn spans(v: Option<&Value>) -> Vec<Span> {
    v.and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(span).collect())
        .unwrap_or_default()
}

fn pairs(v: Option<&Value>) -> Vec<(u64, u64)> {
    spans(v)
}

fn text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        o => o.to_string(),
    }
}

fn index(v: &Value) -> Option<usize> {
    match v {
        Value::Number(n) => n.as_u64().map(|n| n as usize),
        Value::String(s) => s.parse().ok(),
        _ => None,
    }
}

/// `[[idx, hash], ...]`, or a single hash for the whole access.
fn hashes(v: Option<&Value>) -> Vec<(usize, String)> {
    match v {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|p| {
                let p = p.as_array()?;
                Some((index(p.first()?)?, text(p.get(1)?)))
            })
            .collect(),
        Some(o) => vec![(usize::MAX, text(o))],
    }
}

fn shape(v: Option<&Value>) -> (String, Option<[u64; 3]>) {
    match v {
        None | Some(Value::Null) => (String::new(), None),
        Some(Value::Array(a)) => {
            let n: Vec<u64> = a.iter().map(|x| x.as_u64().unwrap_or(0)).collect();
            let grid = [
                n.first().copied().unwrap_or(1),
                n.get(1).copied().unwrap_or(1),
                n.get(2).copied().unwrap_or(1),
            ];
            (format!("{n:?}"), Some(grid))
        }
        Some(o) => (o.to_string(), None),
    }
}

/// Must-write spans implied by a command kind: commands that overwrite every
/// byte of their write spans. Draws and dispatches only may write (pixels a
/// draw covers, elements a shader chooses to store).
pub fn kind_must_writes(kind: &str) -> bool {
    kind.starts_with("clear")
        || kind.starts_with("copy")
        || kind == "resolve"
        || kind == "write_value"
}

/// `oh`: `[[w_idx,"hex"],...]`, `[[w_idx,"hex",[mip,slice]],...]`, or one hash.
fn out_hashes(v: Option<&Value>) -> Vec<OutHash> {
    match v {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|p| {
                let p = p.as_array()?;
                let sub = p.get(2).and_then(|x| x.as_array()).map(|m| {
                    [
                        m.first().and_then(|x| x.as_u64()).unwrap_or(0),
                        m.get(1).and_then(|x| x.as_u64()).unwrap_or(0),
                    ]
                });
                Some(OutHash {
                    w: index(p.first()?)?,
                    h: text(p.get(1)?),
                    sub,
                })
            })
            .collect(),
        Some(o) => vec![OutHash {
            w: usize::MAX,
            h: text(o),
            sub: None,
        }],
    }
}

const CONSUMED: &[&str] = &[
    "t",
    "l",
    "i",
    "q",
    "k",
    "src",
    "p",
    "shape",
    "r",
    "w",
    "u",
    "wf",
    "mw",
    "rt",
    "ds",
    "rc",
    "rh",
    "oh",
    "wh",
    "key_static",
    "ks",
    "key_dyn",
    "kd",
    "bar",
    "ts",
    "det",
];

pub fn parse_cmd(o: &Value, line: usize) -> Cmd {
    let g = |k: &str| o.get(k);
    let (shape, grid) = shape(g("shape"));
    Cmd {
        list: g("l").and_then(|v| v.as_u64()).unwrap_or(0),
        i: g("i").and_then(|v| v.as_u64()).unwrap_or(line as u64),
        q: g("q").and_then(|v| v.as_str()).map(Queue::parse),
        kind: g("k").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        src: g("src")
            .and_then(|v| v.as_str())
            .unwrap_or("title")
            .to_string(),
        progs: g("p")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(text).collect())
            .unwrap_or_default(),
        shape,
        grid,
        r: spans(g("r")),
        w: spans(g("w")),
        u: g("u").and_then(|v| v.as_bool()).unwrap_or(false),
        mw: g("wf").or(g("mw")).map(|v| spans(Some(v))),
        rt: spans(g("rt")),
        ds: g("ds").and_then(span),
        rc: g("rc").filter(|v| !v.is_null()).map(text),
        rh: hashes(g("rh")),
        oh: {
            let mut h = out_hashes(g("oh"));
            if h.is_empty() {
                h = out_hashes(g("wh"));
            }
            h
        },
        key_static: g("key_static")
            .or(g("ks"))
            .filter(|v| !v.is_null())
            .map(text),
        key_dyn: g("key_dyn").or(g("kd")).filter(|v| !v.is_null()).map(text),
        bar: g("bar").filter(|v| !v.is_null()).map(|v| v.to_string()),
        ts: g("ts").and_then(span),
        det: g("det").and_then(|v| v.as_bool()),
        line,
        extra: o
            .as_object()
            .map(|m| {
                m.iter()
                    .filter(|(k, _)| !CONSUMED.contains(&k.as_str()))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            })
            .unwrap_or_default(),
    }
}

/// Joins a separate `{"t":"oh","l":..,"i":..}` line onto its command: its
/// hashes and every other field it carries.
fn join_oh(cmd: &mut Cmd, o: &Value) {
    let h = out_hashes(o.get("oh").or(o.get("wh")));
    if !h.is_empty() {
        cmd.oh = h;
    }
    if let Some(m) = o.as_object() {
        for (k, v) in m {
            if !matches!(k.as_str(), "t" | "l" | "i" | "oh" | "wh") {
                cmd.extra.insert(k.clone(), v.clone());
            }
        }
    }
}

fn u64_of(v: Option<&Value>) -> Option<u64> {
    v.and_then(|v| {
        v.as_u64()
            .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
    })
}

impl FrameTape {
    /// Takes one parsed line.
    pub fn apply(&mut self, o: Value, line: usize) {
        let ft = self;
        match o.get("t").and_then(|v| v.as_str()).unwrap_or("") {
            "frame" => {
                ft.f = o.get("f").and_then(|v| v.as_u64()).unwrap_or(0);
                ft.cpu_ms = o.get("cpu_ms").and_then(|v| v.as_f64());
                ft.present_ns = o.get("present_ns").and_then(|v| v.as_u64());
            }
            "dirty" => ft.dirty.extend(spans(o.get("spans"))),
            "submit" => ft.submits.push(Submit {
                q: o.get("q").and_then(|v| v.as_str()).map(Queue::parse),
                lists: o
                    .get("lists")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
                    .unwrap_or_default(),
                untaped: o
                    .get("untaped")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
                    .unwrap_or_default(),
                waits: pairs(o.get("waits")),
                signals: pairs(o.get("signals")),
                seq: o.get("seq").and_then(|v| v.as_u64()),
                line,
            }),
            t @ ("wait" | "signal") => ft.syncs.push(Sync {
                seq: o.get("seq").and_then(|v| v.as_u64()),
                q: o.get("q").and_then(|v| v.as_str()).map(Queue::parse),
                wait: t == "wait",
                fence: u64_of(o.get("fence")).unwrap_or(0),
                v: u64_of(o.get("v")).unwrap_or(0),
                line,
            }),
            "list" => ft.lists.push(ListInfo {
                l: o.get("l").and_then(|v| v.as_u64()).unwrap_or(0),
                seq: o.get("seq").and_then(|v| v.as_u64()),
                q: o.get("q").and_then(|v| v.as_str()).map(Queue::parse),
                n: o.get("n").and_then(|v| v.as_u64()),
                ts: o.get("ts").and_then(span),
            }),
            "jitter" => ft.jitter.push(o),
            "cmd" => ft.cmds.push(parse_cmd(&o, line)),
            "present" => {
                ft.presents.extend(spans(o.get("spans")));
                if let Some(s) = o.get("span").and_then(span) {
                    ft.presents.push(s);
                }
            }
            "cpu_readable" => ft.cpu_readable.extend(spans(o.get("spans"))),
            "oh" => ft.pending_oh.push(o),
            _ => ft.unknown_lines += 1,
        }
    }

    /// Joins pending `oh` lines onto their commands.
    pub fn finish(&mut self) {
        let pending = std::mem::take(&mut self.pending_oh);
        if pending.is_empty() {
            return;
        }
        let mut at: std::collections::HashMap<(u64, u64), usize> = std::collections::HashMap::new();
        for (n, c) in self.cmds.iter().enumerate() {
            at.insert((c.list, c.i), n);
        }
        for o in pending {
            let key = (
                o.get("l").and_then(|v| v.as_u64()).unwrap_or(0),
                o.get("i").and_then(|v| v.as_u64()).unwrap_or(0),
            );
            match at.get(&key) {
                Some(&n) => join_oh(&mut self.cmds[n], &o),
                None => self.unmatched_oh += 1,
            }
        }
    }
}

/// Parses one frame's lines.
pub fn parse_frame(reader: impl BufRead) -> Result<FrameTape, String> {
    let mut ft = FrameTape::default();
    for (n, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("line {}: {e}", n + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        let o: Value = serde_json::from_str(&line).map_err(|e| format!("line {}: {e}", n + 1))?;
        ft.apply(o, n + 1);
    }
    ft.finish();
    Ok(ft)
}

fn open_lines(p: &Path) -> Result<Box<dyn BufRead>, String> {
    let file = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let reader: Box<dyn Read> = if p.to_string_lossy().ends_with(".gz") {
        Box::new(flate2::read::MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    };
    Ok(Box::new(BufReader::with_capacity(1 << 20, reader)))
}

fn frame_number(p: &Path) -> Option<u64> {
    let name = p.file_name()?.to_str()?;
    let rest = name.strip_prefix("tape-")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn tape_files(dir: &Path) -> Vec<(u64, PathBuf)> {
    let mut files: Vec<(u64, PathBuf)> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    let n = p.to_string_lossy();
                    p.is_file() && (n.ends_with(".jsonl.gz") || n.ends_with(".jsonl"))
                })
                .filter_map(|p| frame_number(&p).map(|f| (f, p)))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    files
}

/// Loads a tape directory: every `tape-<n>.jsonl[.gz]` in frame order,
/// `late.jsonl[.gz]` merged by each line's `f`, and `meta.json`. Given a
/// folder of captures (`tape-<first>-<unixtime>/` subfolders), loads the
/// newest and says so in `Tape::notes`.
pub fn load_dir(dir: &Path) -> Result<Tape, String> {
    let mut dir = dir.to_path_buf();
    let mut notes = Vec::new();
    let mut files = tape_files(&dir);
    if files.is_empty() {
        let mut subs: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("tape-"))
                    && !tape_files(p).is_empty()
            })
            .collect();
        subs.sort_by_key(|p| {
            let n = p.file_name().unwrap().to_string_lossy().to_string();
            (
                n.rsplit('-')
                    .next()
                    .and_then(|x| x.parse::<u64>().ok())
                    .unwrap_or(0),
                n,
            )
        });
        if let Some(last) = subs.pop() {
            if !subs.is_empty() {
                notes.push(format!(
                    "{} captures in {}; using the newest, {}",
                    subs.len() + 1,
                    dir.display(),
                    last.display()
                ));
            }
            dir = last;
            files = tape_files(&dir);
        }
    }
    if files.is_empty() {
        return Err(format!(
            "{}: no tape-<frame>.jsonl[.gz] files",
            dir.display()
        ));
    }
    let mut tape = Tape {
        source: dir.clone(),
        notes,
        ..Tape::default()
    };
    let meta_path = dir.join("meta.json");
    if meta_path.exists() {
        let text = std::fs::read_to_string(&meta_path)
            .map_err(|e| format!("{}: {e}", meta_path.display()))?;
        let meta: Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", meta_path.display()))?;
        tape.cpu_readable = spans(meta.get("cpu_readable"));
        tape.present = spans(meta.get("present"));
        tape.meta = Some(meta);
    }
    for (f, p) in files {
        let mut ft = FrameTape::default();
        for (n, line) in open_lines(&p)?.lines().enumerate() {
            let line = line.map_err(|e| format!("{}: line {}: {e}", p.display(), n + 1))?;
            if line.trim().is_empty() {
                continue;
            }
            let o: Value = serde_json::from_str(&line)
                .map_err(|e| format!("{}: line {}: {e}", p.display(), n + 1))?;
            ft.apply(o, n + 1);
        }
        if ft.f == 0 {
            ft.f = f;
        }
        tape.frames.push(ft);
    }
    tape.frames.sort_by_key(|f| f.f);
    for name in ["late.jsonl.gz", "late.jsonl"] {
        let p = dir.join(name);
        if !p.exists() {
            continue;
        }
        let mut stray = 0usize;
        for (n, line) in open_lines(&p)?.lines().enumerate() {
            let line = line.map_err(|e| format!("{}: line {}: {e}", p.display(), n + 1))?;
            if line.trim().is_empty() {
                continue;
            }
            let o: Value = serde_json::from_str(&line)
                .map_err(|e| format!("{}: line {}: {e}", p.display(), n + 1))?;
            let f = o.get("f").and_then(|v| v.as_u64());
            match f.and_then(|f| tape.frames.iter_mut().find(|ft| ft.f == f)) {
                Some(ft) => {
                    ft.late_lines += 1;
                    ft.apply(o, 1_000_000 + n);
                }
                None => stray += 1,
            }
        }
        if stray > 0 {
            tape.notes.push(format!(
                "{name}: {stray} lines for frames not on tape, skipped"
            ));
        }
    }
    for ft in &mut tape.frames {
        ft.finish();
    }
    Ok(tape)
}
