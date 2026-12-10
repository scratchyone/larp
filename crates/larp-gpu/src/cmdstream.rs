//! `LARP_CMDSTREAM=<dir>`: records what the title records into its command
//! lists, for offline study of how its command stream recurs from frame to
//! frame (`tools/cmdstream/analyze.py`).
//!
//! Each title list recorded in the window (from frame `LARP_CMDSTREAM_START`,
//! default 600, or from the first frame `LARP_CMDSTREAM_AT_S` seconds after
//! the first list, if that is set; for `LARP_CMDSTREAM_FRAMES`, default 8)
//! is kept as a compact
//! op stream: pipeline binds (by a per-run id), root constants with their
//! words, root views, tables, heaps, vertex and index buffers, targets,
//! fixed-function state, draws, dispatches, indirect executes, and a mark
//! for everything that cuts a segment (barriers, copies, clears, queries,
//! waits). Ids are given in first-seen order and mean nothing across runs.
//! The file is written once the window is over: `<dir>/cmdstream-<pid>.bin`.
//! A capture is the title's own data: it stays on private machines.
//!
//! Off (the default), a recording list pays one `Option` test per call.

use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::object::This;

/// The file's magic and version.
pub(crate) const MAGIC: &[u8; 8] = b"LARPCS01";

/// One op of a recorded list (the byte that starts it).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    Pipeline = 1,
    Constants = 2,
    View = 3,
    Table = 4,
    Heaps = 5,
    VertexBuffers = 6,
    IndexBuffer = 7,
    Targets = 8,
    Viewports = 9,
    Scissors = 10,
    Topology = 11,
    Fixed = 12,
    Draw = 13,
    DrawIndexed = 14,
    Dispatch = 15,
    DispatchMesh = 16,
    ExecuteIndirect = 17,
    Break = 18,
    PipelineInfo = 19,
}

/// What cut the stream at a [`Op::Break`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Break {
    Barrier = 1,
    Copy = 2,
    Clear = 3,
    Query = 4,
    Wait = 5,
    Write = 6,
    Resolve = 7,
    Other = 8,
}

struct Config {
    dir: std::path::PathBuf,
    start: u64,
    frames: u64,
    /// `LARP_CMDSTREAM_AT_S`: the window opens by time instead.
    at: Option<(std::time::Instant, std::time::Duration)>,
}

/// The first frame of the window (`u64::MAX`: not known yet).
static START: AtomicU64 = AtomicU64::new(u64::MAX);

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let dir = std::env::var_os("LARP_CMDSTREAM").filter(|d| !d.is_empty())?;
            let num = |var: &str, default: u64| std::env::var(var).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default);
            let at = std::env::var("LARP_CMDSTREAM_AT_S")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .map(|s| (std::time::Instant::now(), std::time::Duration::from_secs_f64(s.max(0.0))));
            let c = Config { dir: dir.into(), start: num("LARP_CMDSTREAM_START", 600), frames: num("LARP_CMDSTREAM_FRAMES", 8).max(1), at };
            if at.is_none() {
                START.store(c.start, Ordering::Relaxed);
            }
            tracing::info!(dir = %c.dir.display(), start = c.start, frames = c.frames, "cmdstream: recording the title's command lists");
            Some(c)
        })
        .as_ref()
}

static WRITTEN: AtomicBool = AtomicBool::new(false);
static LISTS: AtomicU64 = AtomicU64::new(0);
static OUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static IDS: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);

/// A stable small id for an object (pipeline, heap) for this run.
fn id(object: usize) -> u64 {
    if object == 0 {
        return 0;
    }
    let mut ids = IDS.lock().unwrap_or_else(|e| e.into_inner());
    let ids = ids.get_or_insert_with(HashMap::new);
    let next = ids.len() as u32 + 1;
    u64::from(*ids.entry(object).or_insert(next))
}

/// Whether frames are being recorded now (a list reset now is recorded).
fn recording(frame: u64) -> bool {
    let Some(c) = config() else { return false };
    let start = window_start(c, frame);
    frame >= start && frame < start.saturating_add(c.frames) && !WRITTEN.load(Ordering::Relaxed)
}

/// The window's first frame: by time, the frame after the one in which
/// the time came.
fn window_start(c: &Config, frame: u64) -> u64 {
    let start = START.load(Ordering::Relaxed);
    if start != u64::MAX {
        return start;
    }
    match c.at {
        Some((t0, after)) if t0.elapsed() >= after => {
            let first = frame + 1;
            match START.compare_exchange(u64::MAX, first, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => {
                    tracing::info!(frame = first, "cmdstream: recording from this frame");
                    first
                }
                Err(set) => set,
            }
        }
        _ => u64::MAX,
    }
}

/// One title list's recording.
pub(crate) struct Rec {
    frame: u64,
    list: u64,
    buf: Vec<u8>,
    /// Pipelines this recording has described ([`Rec::pipeline_info`]).
    described: Vec<u64>,
}

/// A recording for a title list reset now, if the window is open.
pub(crate) fn begin(list: usize) -> Option<Box<Rec>> {
    if config().is_none() {
        return None;
    }
    let frame = frame_now();
    if !recording(frame) {
        write_if_done(frame);
        return None;
    }
    LISTS.fetch_add(1, Ordering::Relaxed);
    Some(Box::new(Rec { frame, list: id(list), buf: Vec::with_capacity(4096), described: Vec::new() }))
}

/// Keeps a closed list's recording; writes the file once the window is over.
pub(crate) fn end(rec: Box<Rec>) {
    let mut head = Vec::with_capacity(24);
    put(&mut head, rec.frame);
    put(&mut head, rec.list);
    put(&mut head, thread_id());
    put(&mut head, rec.buf.len() as u64);
    {
        let mut out = OUT.lock().unwrap_or_else(|e| e.into_inner());
        if out.is_empty() {
            out.extend_from_slice(MAGIC);
        }
        out.extend_from_slice(&head);
        out.extend_from_slice(&rec.buf);
    }
    write_if_done(frame_now());
}

/// The frame lists are counted in: the layer's, or the benchmark's own.
fn frame_now() -> u64 {
    match TEST_FRAME.load(Ordering::Relaxed) {
        u64::MAX => crate::frame::current(),
        f => f,
    }
}

static TEST_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// The benchmark's frame count (`draw::command_bench`), for a capture of
/// its workload.
#[cfg(test)]
pub(crate) fn set_test_frame(frame: u64) {
    TEST_FRAME.store(frame, Ordering::Relaxed);
}

fn thread_id() -> u64 {
    thread_local! {
        static ID: u64 = {
            static NEXT: AtomicU64 = AtomicU64::new(1);
            NEXT.fetch_add(1, Ordering::Relaxed)
        };
    }
    ID.with(|i| *i)
}

fn write_if_done(frame: u64) {
    let Some(c) = config() else { return };
    if frame < window_start(c, frame).saturating_add(c.frames) {
        return;
    }
    write_now();
}

/// Writes what was kept now (once), whatever the frame.
pub(crate) fn write_now() {
    let Some(c) = config() else { return };
    if WRITTEN.swap(true, Ordering::Relaxed) {
        return;
    }
    let out = std::mem::take(&mut *OUT.lock().unwrap_or_else(|e| e.into_inner()));
    let path = c.dir.join(format!("cmdstream-{}.bin", std::process::id()));
    let wrote = std::fs::create_dir_all(&c.dir).and_then(|()| std::fs::File::create(&path)).and_then(|mut f| f.write_all(&out));
    match wrote {
        Ok(()) => tracing::info!(path = %path.display(), bytes = out.len(), lists = LISTS.load(Ordering::Relaxed), "cmdstream: written"),
        Err(e) => tracing::warn!(path = %path.display(), error = %e, "cmdstream: not written"),
    }
}

/// LEB128.
fn put(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            buf.push(b);
            return;
        }
        buf.push(b | 0x80);
    }
}

impl Rec {
    fn op(&mut self, op: Op, args: &[u64]) {
        self.buf.push(op as u8);
        for &a in args {
            put(&mut self.buf, a);
        }
    }

    pub(crate) fn pipeline(&mut self, pipeline: This) {
        let p = id(pipeline as usize);
        self.op(Op::Pipeline, &[p]);
    }

    pub(crate) fn constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        self.op(Op::Constants, &[u64::from(compute), u64::from(slot), u64::from(offset), values.len() as u64]);
        for &v in values {
            put(&mut self.buf, u64::from(v));
        }
    }

    pub(crate) fn view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        self.op(Op::View, &[u64::from(compute), u64::from(slot), address, size]);
    }

    pub(crate) fn table(&mut self, compute: bool, slot: u32, handle: u64) {
        self.op(Op::Table, &[u64::from(compute), u64::from(slot), handle]);
    }

    pub(crate) fn heaps(&mut self, heaps: &[This]) {
        let ids: Vec<u64> = heaps.iter().map(|&h| id(h as usize)).collect();
        self.op(Op::Heaps, &[ids.len() as u64]);
        for i in ids {
            put(&mut self.buf, i);
        }
    }

    /// Vertex buffers from `start`: (address, size, stride) each, or none
    /// (`count` cleared).
    pub(crate) fn vertex_buffers(&mut self, start: u32, count: u32, views: &[(u64, u32, u32)]) {
        self.op(Op::VertexBuffers, &[u64::from(start), u64::from(count), views.len() as u64]);
        for &(a, s, t) in views {
            for v in [a, u64::from(s), u64::from(t)] {
                put(&mut self.buf, v);
            }
        }
    }

    pub(crate) fn index_buffer(&mut self, view: Option<(u64, u32, u32)>) {
        match view {
            Some((a, s, f)) => self.op(Op::IndexBuffer, &[1, a, u64::from(s), u64::from(f)]),
            None => self.op(Op::IndexBuffer, &[0]),
        }
    }

    pub(crate) fn targets(&mut self, handles: &[u64], depth: u64) {
        self.op(Op::Targets, &[handles.len() as u64, depth]);
        for &h in handles {
            put(&mut self.buf, h);
        }
    }

    /// Viewports or scissors, as raw words (`f32` bits or `i32`s).
    pub(crate) fn rects(&mut self, op: Op, words: &[u32]) {
        self.op(op, &[words.len() as u64]);
        for &w in words {
            put(&mut self.buf, u64::from(w));
        }
    }

    pub(crate) fn topology(&mut self, topology: u32) {
        self.op(Op::Topology, &[u64::from(topology)]);
    }

    /// Other fixed-function state (`kind`: 1 blend factor, 2 stencil
    /// reference, 3 depth bounds, 4 shading rate, 5 shading rate image).
    pub(crate) fn fixed(&mut self, kind: u32, words: &[u64]) {
        self.op(Op::Fixed, &[u64::from(kind), words.len() as u64]);
        for &w in words {
            put(&mut self.buf, w);
        }
    }

    pub(crate) fn draw(&mut self, vertices: u32, instances: u32, first: u32, first_instance: u32) {
        self.op(Op::Draw, &[u64::from(vertices), u64::from(instances), u64::from(first), u64::from(first_instance)]);
    }

    pub(crate) fn draw_indexed(&mut self, indices: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
        self.op(
            Op::DrawIndexed,
            &[u64::from(indices), u64::from(instances), u64::from(first), u64::from(base as u32), u64::from(first_instance)],
        );
    }

    pub(crate) fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.op(Op::Dispatch, &[u64::from(x), u64::from(y), u64::from(z)]);
    }

    pub(crate) fn dispatch_mesh(&mut self, x: u32) {
        self.op(Op::DispatchMesh, &[u64::from(x)]);
    }

    pub(crate) fn execute_indirect(&mut self, kind: u32, stride: u32, max: u32, arguments: u64, count: Option<u64>) {
        self.op(
            Op::ExecuteIndirect,
            &[u64::from(kind), u64::from(stride), u64::from(max), arguments, count.map_or(0, |c| c.wrapping_add(1))],
        );
    }

    /// What keeps a pipeline's bind from being compiled
    /// (`crate::draw::impure` bits; 0: compiled), once per recording.
    pub(crate) fn pipeline_info(&mut self, pipeline: This, impure: u32) {
        let p = id(pipeline as usize);
        if self.described.contains(&p) {
            return;
        }
        self.described.push(p);
        self.op(Op::PipelineInfo, &[p, u64::from(impure)]);
    }

    pub(crate) fn cut(&mut self, why: Break) {
        self.op(Op::Break, &[why as u64]);
    }
}

/// Marks a cut in title list `this`'s recording (a barrier, copy, clear,
/// query or wait the title recorded), if it is being recorded.
pub(crate) fn mark(this: This, why: Break) {
    if config().is_none() {
        return;
    }
    crate::list::with_state(this, |_, s| s.stream_cut(why));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb128_round_trips() {
        let mut b = Vec::new();
        for v in [0u64, 1, 127, 128, 300, u64::from(u32::MAX), u64::MAX] {
            b.clear();
            put(&mut b, v);
            let (mut x, mut shift) = (0u64, 0);
            for &byte in &b {
                x |= u64::from(byte & 0x7f) << shift;
                shift += 7;
            }
            assert_eq!(x, v);
        }
    }
}
