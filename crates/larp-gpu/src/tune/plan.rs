//! The timing lane's decisions that need no card (`crate::tune`): the
//! variant pack's manifest, the order of the runs, where the bytes a
//! command may write lie on the host and which of them are saved, the
//! layouts of a texture's subresources at a point of a list, the read-back
//! budget, and the lines of `results.jsonl`.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

// ----------------------------------------------------------------------------
// JSON (the manifest): just what the pack's format uses.

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub(crate) fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub(crate) fn str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn arr(&self) -> &[Json] {
        match self {
            Json::Arr(items) => items,
            _ => &[],
        }
    }

    /// The value as JSON text again (compact).
    pub(crate) fn text(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Num(n) => out.push_str(&number(*n)),
            Json::Str(s) => out.push_str(&quoted(s)),
            Json::Arr(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write(out);
                }
                out.push(']');
            }
            Json::Obj(members) => {
                out.push('{');
                for (i, (k, v)) in members.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&quoted(k));
                    out.push(':');
                    v.write(out);
                }
                out.push('}');
            }
        }
    }
}

fn number(n: f64) -> String {
    if n.fract() == 0.0 && n.abs() < 9.0e15 { format!("{}", n as i64) } else { format!("{n}") }
}

/// `s` as a JSON string.
pub(crate) fn quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(crate) fn parse_json(text: &str) -> Result<Json, String> {
    let mut p = Parser { b: text.as_bytes(), at: 0 };
    let v = p.value()?;
    p.space();
    if p.at != p.b.len() {
        return Err(format!("trailing bytes at {}", p.at));
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn space(&mut self) {
        while self.at < self.b.len() && matches!(self.b[self.at], b' ' | b'\t' | b'\n' | b'\r') {
            self.at += 1;
        }
    }

    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.space();
        if self.b.get(self.at) == Some(&c) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at {}", c as char, self.at))
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        self.space();
        match self.b.get(self.at) {
            None => Err("unexpected end".into()),
            Some(b'{') => {
                self.at += 1;
                let mut members = Vec::new();
                self.space();
                if self.b.get(self.at) == Some(&b'}') {
                    self.at += 1;
                    return Ok(Json::Obj(members));
                }
                loop {
                    self.space();
                    let k = self.string()?;
                    self.eat(b':')?;
                    let v = self.value()?;
                    members.push((k, v));
                    self.space();
                    match self.b.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b'}') => {
                            self.at += 1;
                            return Ok(Json::Obj(members));
                        }
                        _ => return Err(format!("expected ',' or '}}' at {}", self.at)),
                    }
                }
            }
            Some(b'[') => {
                self.at += 1;
                let mut items = Vec::new();
                self.space();
                if self.b.get(self.at) == Some(&b']') {
                    self.at += 1;
                    return Ok(Json::Arr(items));
                }
                loop {
                    items.push(self.value()?);
                    self.space();
                    match self.b.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b']') => {
                            self.at += 1;
                            return Ok(Json::Arr(items));
                        }
                        _ => return Err(format!("expected ',' or ']' at {}", self.at)),
                    }
                }
            }
            Some(b'"') => self.string().map(Json::Str),
            Some(b't') => self.word("true", Json::Bool(true)),
            Some(b'f') => self.word("false", Json::Bool(false)),
            Some(b'n') => self.word("null", Json::Null),
            Some(_) => {
                let start = self.at;
                while self.at < self.b.len() && matches!(self.b[self.at], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    self.at += 1;
                }
                std::str::from_utf8(&self.b[start..self.at])
                    .ok()
                    .and_then(|s| s.parse::<f64>().ok())
                    .map(Json::Num)
                    .ok_or_else(|| format!("bad value at {start}"))
            }
        }
    }

    fn word(&mut self, w: &str, v: Json) -> Result<Json, String> {
        if self.b[self.at..].starts_with(w.as_bytes()) {
            self.at += w.len();
            Ok(v)
        } else {
            Err(format!("bad word at {}", self.at))
        }
    }

    fn string(&mut self) -> Result<String, String> {
        if self.b.get(self.at) != Some(&b'"') {
            return Err(format!("expected a string at {}", self.at));
        }
        self.at += 1;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let Some(&c) = self.b.get(self.at) else { return Err("unterminated string".into()) };
            self.at += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let Some(&e) = self.b.get(self.at) else { return Err("unterminated escape".into()) };
                    self.at += 1;
                    match e {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let hex = self.b.get(self.at..self.at + 4).ok_or("short \\u escape")?;
                            self.at += 4;
                            let code = u32::from_str_radix(std::str::from_utf8(hex).map_err(|e| e.to_string())?, 16)
                                .map_err(|e| e.to_string())?;
                            let c = char::from_u32(code).unwrap_or('\u{fffd}');
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return Err(format!("bad escape at {}", self.at)),
                    }
                }
                c => out.push(c),
            }
        }
        String::from_utf8(out).map_err(|e| e.to_string())
    }
}

// ----------------------------------------------------------------------------
// The pack's manifest (`handoffs/SCR-1651/PACK.md`).

pub(crate) const PACK_FORMAT: &str = "larp-tune-pack v0";

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Variant {
    /// sha16 of its DXIL: `dxil/<id>.dxil`.
    pub(crate) id: String,
    pub(crate) tier: String,
    pub(crate) invariant_slice: String,
    /// The knobs, as JSON text (for the PSO line).
    pub(crate) knobs: String,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Program {
    /// `<stage>:<hash16>`, lowercase.
    pub(crate) program: String,
    pub(crate) interface: String,
    pub(crate) reference: String,
    pub(crate) variants: Vec<Variant>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Manifest {
    pub(crate) translator: String,
    pub(crate) programs: Vec<Program>,
}

impl Manifest {
    pub(crate) fn parse(text: &str) -> Result<Manifest, String> {
        let j = parse_json(text)?;
        let format = j.get("format").and_then(Json::str).unwrap_or("");
        if format != PACK_FORMAT {
            return Err(format!("format {format:?}, not {PACK_FORMAT:?}"));
        }
        let translator = j.get("translator").and_then(Json::str).unwrap_or("").to_owned();
        let mut programs = Vec::new();
        for p in j.get("programs").map(Json::arr).unwrap_or(&[]) {
            let field = |k: &str| p.get(k).and_then(Json::str).map(str::to_owned).ok_or(format!("a program has no {k}"));
            let mut variants = Vec::new();
            for v in p.get("variants").map(Json::arr).unwrap_or(&[]) {
                let id = v.get("id").and_then(Json::str).ok_or("a variant has no id")?.to_owned();
                variants.push(Variant {
                    id,
                    tier: v.get("tier").and_then(Json::str).unwrap_or("").to_owned(),
                    invariant_slice: v.get("invariant_slice").and_then(Json::str).unwrap_or("").to_owned(),
                    knobs: v.get("knobs").map_or_else(|| "null".to_owned(), Json::text),
                });
            }
            programs.push(Program {
                program: field("program")?.to_ascii_lowercase(),
                interface: field("interface")?,
                reference: field("reference")?,
                variants,
            });
        }
        Ok(Manifest { translator, programs })
    }

    /// Keeps at most `most` variants of each program (0: all), none with
    /// the reference's own DXIL and none twice.
    pub(crate) fn trimmed(mut self, most: usize) -> Manifest {
        for p in &mut self.programs {
            let reference = p.reference.clone();
            p.variants.retain(|v| v.id != reference);
            let mut seen = HashSet::new();
            p.variants.retain(|v| seen.insert(v.id.clone()));
            if most > 0 {
                p.variants.truncate(most);
            }
        }
        self
    }
}

// ----------------------------------------------------------------------------
// The order of the runs.

/// One execution of the command: `slot` 0 is the reference, `n` the pack's
/// variant `n - 1`; `rep` counts from 0, `None` for a warm-up round
/// (written with `"warm":true`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    pub(crate) rep: Option<u32>,
    pub(crate) slot: usize,
}

/// Rounds of every pipeline in turn (reference, variant 1, 2, ...), first
/// `warm` warm-up rounds, then `reps` timed ones: drift of the card's clock
/// or heat lands on all alike.
pub(crate) fn run_order(variants: usize, reps: u32, warm: u32) -> Vec<Run> {
    let mut runs = Vec::with_capacity((variants + 1) * (reps + warm) as usize);
    for round in 0..warm + reps {
        let rep = round.checked_sub(warm);
        for slot in 0..=variants {
            runs.push(Run { rep, slot });
        }
    }
    runs
}

/// One step of what the lane records ahead of the title's dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// Copy every byte the command may write aside.
    Save,
    /// Copy the saved bytes back.
    Restore,
    /// Set run `i`'s pipeline and dispatch it between two timestamps.
    Run(usize),
    /// Copy what run `i` wrote to its read-back slot.
    ReadOut(usize),
    /// Set the live pipeline again (the title's dispatch follows).
    Live,
}

/// The steps for `runs` runs: save; per run restore, run, read out; restore
/// and the live pipeline last, so the title's dispatch finds every byte as
/// it was and its own pipeline bound.
pub(crate) fn script(runs: usize) -> Vec<Step> {
    let mut steps = Vec::with_capacity(3 * runs + 3);
    steps.push(Step::Save);
    for i in 0..runs {
        steps.push(Step::Restore);
        steps.push(Step::Run(i));
        steps.push(Step::ReadOut(i));
    }
    steps.push(Step::Restore);
    steps.push(Step::Live);
    steps
}

// ----------------------------------------------------------------------------
// Where the bytes a command may write lie on the host.

/// What answers a title address (`crate::shadow::find`): a host buffer
/// (any key the caller tells buffers apart by), the address's offset in
/// it, and the bytes from there to the buffer's end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Held {
    pub(crate) buffer: usize,
    pub(crate) offset: u64,
    pub(crate) left: u64,
}

/// Bytes of a host buffer to save and restore.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    pub(crate) buffer: usize,
    pub(crate) offset: u64,
    pub(crate) len: u64,
}

/// The host buffer regions that hold the write spans `writes` (title
/// memory, `[start, end)`; an end past the buffer is a view with no size:
/// everything to the buffer's end), less the spans of textures
/// (`textures`, saved as textures). Regions of one buffer are joined where
/// they overlap or touch. `Err`: a span no host buffer holds (its start).
pub(crate) fn buffer_regions(
    writes: &[(u64, u64)],
    textures: &[(u64, u64)],
    mut held: impl FnMut(u64, u64) -> Option<Held>,
) -> Result<Vec<Region>, u64> {
    let mut regions: Vec<Region> = Vec::new();
    for &(start, end) in writes {
        if textures.iter().any(|&(s, e)| s <= start && end <= e) {
            continue;
        }
        let len = end.saturating_sub(start).max(1);
        let Some(h) = held(start, len) else { return Err(start) };
        regions.push(Region { buffer: h.buffer, offset: h.offset, len: len.min(h.left) });
    }
    regions.sort_by_key(|r| (r.buffer, r.offset));
    let mut joined: Vec<Region> = Vec::with_capacity(regions.len());
    for r in regions {
        if let Some(last) = joined.last_mut()
            && last.buffer == r.buffer
            && r.offset <= last.offset + last.len
        {
            let end = (last.offset + last.len).max(r.offset + r.len);
            last.len = end - last.offset;
            continue;
        }
        joined.push(r);
    }
    Ok(joined)
}

// ----------------------------------------------------------------------------
// Texture subresources.

/// `D3D12_UAV_DIMENSION_*`.
pub(crate) const UAV_TEXTURE1D: i32 = 2;
pub(crate) const UAV_TEXTURE1DARRAY: i32 = 3;
pub(crate) const UAV_TEXTURE2D: i32 = 4;
pub(crate) const UAV_TEXTURE2DARRAY: i32 = 5;
pub(crate) const UAV_TEXTURE3D: i32 = 8;

/// What an unordered access view of a texture names: its dimension, mip,
/// first array slice, array size (0 or `u32::MAX`: to the end) and plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UavRange {
    pub(crate) dimension: i32,
    pub(crate) mip: u32,
    pub(crate) first_slice: u32,
    pub(crate) slices: u32,
    pub(crate) plane: u32,
}

/// The subresource indices (mip + slice * mips + plane * mips * slices) an
/// unordered access view writes, of a texture of `mips` mips, `array`
/// array slices (1 for a volume) and `planes` planes. `None`: a kind the
/// lane does not save (a buffer, multisampled) or a range outside the
/// texture.
pub(crate) fn uav_subresources(v: UavRange, mips: u32, array: u32, planes: u32) -> Option<Vec<u32>> {
    let (first, count) = match v.dimension {
        UAV_TEXTURE1D | UAV_TEXTURE2D | UAV_TEXTURE3D => (0, 1),
        UAV_TEXTURE1DARRAY | UAV_TEXTURE2DARRAY => {
            let n = if v.slices == u32::MAX || v.slices == 0 { array.checked_sub(v.first_slice)? } else { v.slices };
            (v.first_slice, n)
        }
        _ => return None,
    };
    if v.mip >= mips || v.plane >= planes.max(1) || count == 0 || first + count > array {
        return None;
    }
    Some((first..first + count).map(|slice| v.mip + slice * mips + v.plane * mips * array).collect())
}

/// Whether a barrier's `D3D12_BARRIER_SUBRESOURCE_RANGE` (`[index or first
/// mip, mips, first slice, slices, first plane, planes]`; mips 0: one
/// subresource by index, `u32::MAX` all) holds subresource `sub` of a
/// texture of `mips` mips and `array` slices.
pub(crate) fn range_holds(range: [u32; 6], sub: u32, mips: u32, array: u32) -> bool {
    if range[1] == 0 {
        return range[0] == u32::MAX || range[0] == sub;
    }
    let mips = mips.max(1);
    let array = array.max(1);
    let mip = sub % mips;
    let slice = (sub / mips) % array;
    let plane = sub / (mips * array);
    let inside = |at: u32, first: u32, n: u32| at >= first && at - first < n;
    inside(mip, range[0], range[1]) && inside(slice, range[2], range[3]) && inside(plane, range[4], range[5])
}

/// The layout subresource `sub` is in at this point of a list: the last of
/// the list's own entries (`(range, layout)`, in recording order) that
/// holds it, else the layout the lists submitted left it in (`start`).
/// `None`: neither says.
pub(crate) fn layout_now(
    sub: u32,
    mips: u32,
    array: u32,
    start: &[([u32; 6], u32)],
    entries: &[([u32; 6], u32)],
) -> Option<u32> {
    let last = |of: &[([u32; 6], u32)]| of.iter().rev().find(|(r, _)| range_holds(*r, sub, mips, array)).map(|&(_, l)| l);
    last(entries).or_else(|| last(start))
}

/// How a command writes a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    Unordered,
    Target,
    Depth,
}

/// Whether a subresource in `layout` (`D3D12_BARRIER_LAYOUT`) may be one a
/// command writes as `role`: UNORDERED_ACCESS, RENDER_TARGET or
/// DEPTH_STENCIL_WRITE, COMMON, or their direct and compute queue forms.
pub(crate) fn writable_layout(role: Role, layout: u32) -> bool {
    match role {
        Role::Unordered => matches!(layout, 0 | 3 | 18 | 20 | 24 | 26),
        Role::Target => matches!(layout, 0 | 2 | 18),
        Role::Depth => matches!(layout, 0 | 4 | 18),
    }
}

/// The view a texture's own description stands for (no view description):
/// mip 0, every array slice.
pub(crate) fn whole_view(volume: bool, array: u32) -> UavRange {
    if !volume && array > 1 {
        UavRange { dimension: UAV_TEXTURE2DARRAY, mip: 0, first_slice: 0, slices: u32::MAX, plane: 0 }
    } else {
        UavRange { dimension: if volume { UAV_TEXTURE3D } else { UAV_TEXTURE2D }, mip: 0, first_slice: 0, slices: 1, plane: 0 }
    }
}

/// Whether `layout` holds a copy's access without a barrier: its read
/// (`dest` false) or its write.
pub(crate) fn copy_held(layout: u32, dest: bool) -> bool {
    if dest { matches!(layout, 0 | 8 | 18 | 23 | 24 | 29) } else { matches!(layout, 0 | 1 | 7 | 18 | 19 | 22 | 24 | 25 | 28) }
}

// ----------------------------------------------------------------------------
// Which commands a frame takes.

/// The lane's frames: for each program, the how-manyth command of it in
/// the frame each one is, which of those were timed, and the read-back
/// bytes left this frame.
#[derive(Debug, Default)]
pub(crate) struct Frames {
    frame: u64,
    seen: HashMap<String, u32>,
    done: HashSet<(String, u32)>,
    left: u64,
    budget: u64,
    /// The most commands of one program timed (0: all).
    most: u32,
}

/// What [`Frames::take`] answers for one command.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Take {
    /// Time it: the how-manyth of its program in the frame.
    Yes(u32),
    /// Timed in an earlier frame, or past the most per program.
    Done,
    /// Its read-backs do not fit what is left of this frame's budget; a
    /// later frame takes it.
    Later,
    /// Its read-backs are more than a whole frame's budget.
    TooBig,
}

impl Frames {
    pub(crate) fn new(budget: u64, most: u32) -> Frames {
        Frames { frame: u64::MAX, budget, most, left: budget, ..Default::default() }
    }

    /// A command of `program` in frame `frame` whose runs read back
    /// `bytes`.
    pub(crate) fn take(&mut self, frame: u64, program: &str, bytes: u64) -> Take {
        if frame != self.frame {
            self.frame = frame;
            self.seen.clear();
            self.left = self.budget;
        }
        let n = self.seen.entry(program.to_owned()).or_insert(0);
        let k = *n;
        *n += 1;
        if (self.most > 0 && k >= self.most) || self.done.contains(&(program.to_owned(), k)) {
            return Take::Done;
        }
        if bytes > self.budget {
            self.done.insert((program.to_owned(), k));
            return Take::TooBig;
        }
        if bytes > self.left {
            return Take::Later;
        }
        self.left -= bytes;
        self.done.insert((program.to_owned(), k));
        Take::Yes(k)
    }

    /// A command [`Frames::take`] said yes to turned out not to be timed
    /// (skipped later): its bytes go back.
    pub(crate) fn give_back(&mut self, bytes: u64) {
        self.left = (self.left + bytes).min(self.budget);
    }
}

// ----------------------------------------------------------------------------
// Hashes and results.

/// Feeds `hasher` the bytes of a placed footprint read back: `rows` rows
/// of `row_bytes` at `pitch` apart, `depth` times (the padding between
/// rows is no byte of the texture's).
pub(crate) fn hash_rows(hasher: &mut blake3::Hasher, data: &[u8], row_bytes: u64, pitch: u64, rows: u32, depth: u32) {
    for z in 0..u64::from(depth) {
        for y in 0..u64::from(rows) {
            let at = ((z * u64::from(rows) + y) * pitch) as usize;
            let end = (at + row_bytes as usize).min(data.len());
            if at < end {
                hasher.update(&data[at..end]);
            }
        }
    }
}

/// The first 8 bytes of the hash, as 16 hex digits.
pub(crate) fn hash16(hasher: &blake3::Hasher) -> String {
    let h = hasher.finalize();
    h.as_bytes()[..8].iter().fold(String::with_capacity(16), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// FNV-1a 64 of `bytes`, as 16 hex digits.
pub(crate) fn fnv16(bytes: &[u8]) -> String {
    let h = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3));
    format!("{h:016x}")
}

/// Nanoseconds between two card timestamps at `frequency` ticks a second.
pub(crate) fn ticks_ns(begin: u64, end: u64, frequency: u64) -> Option<u64> {
    let ticks = end.checked_sub(begin)?;
    (frequency > 0).then(|| (u128::from(ticks) * 1_000_000_000 / u128::from(frequency)) as u64)
}

/// The hashes of one command's runs, in run order: whether each equals
/// the reference's of the same round (`same_as_ref`), and whether the
/// reference's own rounds all agree.
pub(crate) fn compare(runs: &[Run], outs: &[Option<String>]) -> (Vec<bool>, bool) {
    let mut reference: HashMap<Option<u32>, Option<&String>> = HashMap::new();
    for (r, o) in runs.iter().zip(outs) {
        if r.slot == 0 {
            reference.insert(r.rep, o.as_ref());
        }
    }
    let same = runs
        .iter()
        .zip(outs)
        .map(|(r, o)| o.is_some() && reference.get(&r.rep).copied().flatten() == o.as_ref())
        .collect();
    let mut refs = reference.values().copied();
    let first = refs.next().flatten();
    let stable = first.is_some() && refs.all(|o| o == first);
    (same, stable)
}

/// One run's line of `results.jsonl`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_line(
    program: &str,
    variant: Option<&str>,
    frame: u64,
    cmd: (u64, u32),
    run: Run,
    ns: Option<u64>,
    out: Option<&str>,
    same_as_ref: bool,
    shape: &str,
) -> String {
    let mut s = String::with_capacity(200);
    let _ = write!(
        s,
        "{{\"program\":{},\"variant\":{},\"frame\":{frame},\"cmd\":[{},{}],\"rep\":{},\"ns\":{},\"out\":{},\"same_as_ref\":{same_as_ref},\"shape\":{shape}",
        quoted(program),
        quoted(variant.unwrap_or("ref")),
        cmd.0,
        cmd.1,
        run.rep.map_or_else(|| "null".to_owned(), |r| r.to_string()),
        ns.map_or_else(|| "null".to_owned(), |n| n.to_string()),
        out.map_or_else(|| "null".to_owned(), quoted),
    );
    if run.rep.is_none() {
        s.push_str(",\"warm\":true");
    }
    s.push('}');
    s
}

/// The line after a command's runs: what was saved and whether the
/// reference agreed with itself.
pub(crate) fn cmd_line(program: &str, frame: u64, cmd: (u64, u32), saved: u64, regions: usize, ref_stable: bool) -> String {
    format!(
        "{{\"t\":\"cmd\",\"program\":{},\"frame\":{frame},\"cmd\":[{},{}],\"saved_bytes\":{saved},\"regions\":{regions},\"ref_stable\":{ref_stable}}}",
        quoted(program),
        cmd.0,
        cmd.1
    )
}

pub(crate) fn pso_line(program: &str, variant: &str, compile_ms: f64, ok: bool, knobs: &str) -> String {
    format!(
        "{{\"t\":\"pso\",\"program\":{},\"variant\":{},\"compile_ms\":{:.3},\"ok\":{ok},\"knobs\":{knobs}}}",
        quoted(program),
        quoted(variant),
        compile_ms
    )
}

pub(crate) fn skip_line(program: &str, frame: u64, cmd: (u64, u32), why: &str) -> String {
    format!(
        "{{\"t\":\"skip\",\"program\":{},\"frame\":{frame},\"cmd\":[{},{}],\"why\":{}}}",
        quoted(program),
        cmd.0,
        cmd.1,
        quoted(why)
    )
}

pub(crate) fn done_line(runs: u64, skipped: &[(String, u64)]) -> String {
    let mut s = format!("{{\"t\":\"done\",\"runs\":{runs},\"skipped\":[");
    for (i, (why, n)) in skipped.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&quoted(&format!("{why}: {n}")));
    }
    s.push_str("]}");
    s
}
