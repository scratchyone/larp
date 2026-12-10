//! The one-frame GPU profile: a key (F11 by default, `larp_hle`'s
//! gameinput; `LARP_GPU_PROFILE_KEY` names another or `none`) arms it
//! ([`arm`]), and the lists recorded between the next two presents take
//! card timestamps wherever their work becomes another kind: draws into
//! another set of targets or through another pipeline, dispatches of
//! another program, the title's copies, clears and resolves, and the
//! layer's own work (ray-tracing structure builds, DLSS SR and RR, NIS,
//! uploads, the present's copy). They are `crate::cardzones`' marks,
//! taken by pipeline and targets together for the capture, on the
//! direct and the async compute queue (the copy queue takes none: see
//! `crate::cardzones`). The present call itself, which under Streamline
//! holds its frame generation, and larp's own frame generation lists are
//! bracketed by a timestamp on the direct queue before and after
//! ([`around`]).
//!
//! The timestamps go into one query heap of [`STAMPS`] and one read-back
//! buffer, made at the first capture and kept: lists take them in
//! [`CHUNK`]s, so a list's run of them stays whole for its resolve. A
//! frame with more marks than that keeps the work of the marks past it in
//! the mark before (counted). Nothing waits: each list's values are read
//! when its flight lands (`crate::cardzones::landed`), and a few frames
//! later ([`SETTLE`], or [`GIVE_UP`] with lists still out) the tables
//! ([`report`]) go to the log and to `gpu-profile-latest.txt` beside it.
//!
//! The report opens with the retrospective of the seconds before the key
//! ([`retro`]): a ring of each frame's CPU-side counters, which the
//! present fills whether or not a capture runs.
//!
//! Off, a mark reads [`active`] once (behind `crate::cardzones`' own
//! check) and a present reads one flag ([`frame`]).

pub(crate) mod raster;
pub(crate) mod export;
pub(crate) mod provenance;
pub(crate) mod report;
pub(crate) mod retro;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// Timestamps of a capture: 16384 two-ended spans' worth, or 32767 marks
/// in a row (256 KiB of read-back). A gameplay frame of 14.8k draws filled
/// 16384 and dropped 1043 marks, the frame's end (the layer's upscaler,
/// frame generation and present work) folded into the mark before them.
pub(crate) const STAMPS: u32 = 32_768;
/// Timestamps a list takes of the heap at a time.
pub(crate) const CHUNK: u32 = 32;
/// Presents after the captured frame before its values are read, when
/// every captured list has landed.
const SETTLE: u64 = 3;
/// Presents after which the values are read whatever is still out.
const GIVE_UP: u64 = 30;
/// How long the toast shows.
const TOAST: Duration = Duration::from_secs(2);

/// A capture is asked for at the next present.
static ARMED: AtomicBool = AtomicBool::new(false);
/// Lists whose first mark comes now are captured.
static RECORDING: AtomicBool = AtomicBool::new(false);
/// From the capture's start until its values are read: marks are taken.
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// Something for [`frame`] to do at a present.
static WAKE: AtomicBool = AtomicBool::new(false);
/// The capture's number: lists of an earlier one are told apart.
static GENERATION: AtomicU64 = AtomicU64::new(0);
/// The next free timestamp of the heap.
static NEXT: AtomicU32 = AtomicU32::new(0);
/// Captured lists not yet landed, nor dropped.
static OPEN: AtomicU64 = AtomicU64::new(0);
/// Marks no timestamp was left for.
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Whether marks are taken for a capture (from its start until it is read).
#[inline(always)]
pub(crate) fn active() -> bool {
    ACTIVE.load(Relaxed)
}

/// Whether a list starting now is captured.
#[inline(always)]
pub(crate) fn recording() -> bool {
    RECORDING.load(Relaxed)
}

/// Whether the key asked for a capture the next present starts: the
/// present takes the retrospective ring's snapshot first ([`keep_retro`]).
#[inline(always)]
pub(crate) fn armed() -> bool {
    ARMED.load(Relaxed)
}

/// The retrospective of the frames before the key, for the capture it
/// starts (written at the top of its report).
pub(crate) fn keep_retro(snapshot: retro::Snapshot) {
    lock().retro = Some(snapshot);
}

/// The title's own wait for one of its fences (the fence wait detour in
/// `apps/larp`) took `us`: kept with the frame for the retrospective when
/// on the submitting thread, so a spike says whether that thread stood
/// still for the card.
#[inline]
pub fn title_fence_waited(us: u64) {
    retro::title_fence_waited(us);
}

/// The title's `Sleep` took `us`: kept with the frame for the retrospective
/// when on the submitting thread.
#[inline]
pub fn title_slept(us: u64) {
    retro::title_slept(us);
}

/// Asks for the next frame to be captured (the key). Ignored while a
/// capture is still being read back.
pub fn arm() {
    arm_as(export::Trigger::now(export::Source::Key, None));
}

/// [`arm`] by `trigger`: whether the arm was taken.
pub(crate) fn arm_as(trigger: export::Trigger) -> bool {
    let source = trigger.source.label();
    if ACTIVE.load(Relaxed) || ARMED.swap(true, Relaxed) {
        tracing::info!(source, "gpu_profile: a capture is still being read back; arm ignored");
        return false;
    }
    let (qpc, label) = (trigger.qpc, trigger.label.clone().unwrap_or_default());
    lock().trigger = Some(trigger);
    WAKE.store(true, Relaxed);
    tracing::info!(source, qpc, label = %label, "gpu_profile: armed for next frame");
    toast("gpu_profile: armed for next frame");
    true
}

// ----------------------------------------------------------------------------
// The heap

struct Pool {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// `back`, mapped for as long as it lives.
    at: *mut u64,
}

// SAFETY: the pointer is into a mapped buffer the pool owns; it is
// written by the card and read once a list that resolved into it ran.
unsafe impl Send for Pool {}
unsafe impl Sync for Pool {}

static POOL: OnceLock<Option<Pool>> = OnceLock::new();

/// The pool, made at the first capture only.
fn made() -> Option<&'static Pool> {
    POOL.get().and_then(Option::as_ref)
}

fn make_pool() -> Option<&'static Pool> {
    POOL.get_or_init(|| {
        let made = new_pool();
        if made.is_none() {
            tracing::warn!("gpu_profile: no timestamp heap could be made; nothing is captured");
        }
        made
    })
    .as_ref()
}

fn new_pool() -> Option<Pool> {
    let device = &crate::host::host()?.device;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(STAMPS) * 8,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut at = std::ptr::null_mut();
    // SAFETY: plain object creation; a read-back buffer may stay mapped.
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: STAMPS,
                    NodeMask: 0,
                },
                &mut heap,
            )
            .ok()?;
        device
            .CreateCommittedResource(
                &readback,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut back,
            )
            .ok()?;
        back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
    }
    crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &readback, back.as_ref()?);
    Some(Pool {
        heap: heap?,
        back: back?,
        at: at.cast(),
    })
}

// ----------------------------------------------------------------------------
// Pipeline statistics (`LARP_GPU_PROFILE_STATS`)

/// Whether a capture also takes the card's pipeline statistics for each of
/// its stretches on the direct queue (`LARP_GPU_PROFILE_STATS` set and not
/// `0`): pixel program invocations, primitives in and out of the clipper,
/// vertex and mesh program invocations. They say how many pixels each
/// pipeline shaded, against its targets' size (the report's raster
/// tables): the overdraw by pass, and the pixels shaded by draws whose
/// pixel program runs before the depth test. One query is open at a time on
/// a list, from one mark to the next, so nothing nests. Off, nothing.
/// `LARP_GPU_PROFILE_STATS_CAPTURES=N` keeps them to the boot's first `N`
/// captures, so later captures time the frame without the queries.
/// Decided once per capture, at its start ([`stats_latch`]).
pub(crate) fn stats_on() -> bool {
    STATS_NOW.load(Relaxed)
}

/// This capture takes statistics.
static STATS_NOW: AtomicBool = AtomicBool::new(false);
/// Captures that took statistics so far.
static STATS_TAKEN: AtomicU32 = AtomicU32::new(0);

/// How many captures take statistics: `None` off, else at most that many.
fn stats_captures() -> Option<u32> {
    static ON: OnceLock<Option<u32>> = OnceLock::new();
    *ON.get_or_init(|| {
        stats_captures_from(
            std::env::var("LARP_GPU_PROFILE_STATS").ok().as_deref(),
            std::env::var("LARP_GPU_PROFILE_STATS_CAPTURES").ok().as_deref(),
        )
    })
}

fn stats_captures_from(on: Option<&str>, captures: Option<&str>) -> Option<u32> {
    on.filter(|v| *v != "0")?;
    Some(captures.and_then(|n| n.trim().parse().ok()).unwrap_or(u32::MAX))
}

/// At a capture's start: whether it takes statistics.
fn stats_latch() {
    let take = stats_captures().is_some_and(|n| STATS_TAKEN.load(Relaxed) < n);
    if take {
        STATS_TAKEN.fetch_add(1, Relaxed);
    }
    STATS_NOW.store(take, Relaxed);
}

#[cfg(test)]
#[test]
fn stats_captures_parse() {
    assert_eq!(stats_captures_from(None, Some("3")), None);
    assert_eq!(stats_captures_from(Some("0"), None), None);
    assert_eq!(stats_captures_from(Some("1"), None), Some(u32::MAX));
    assert_eq!(stats_captures_from(Some("1"), Some(" 3 ")), Some(3));
    assert_eq!(stats_captures_from(Some("1"), Some("x")), Some(u32::MAX));
}

/// A stretch's pipeline statistics, D3D12's `PIPELINE_STATISTICS1` order
/// (the mesh counts are 0 where the card has only the older kind).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) ia_vertices: u64,
    pub(crate) ia_primitives: u64,
    pub(crate) vs_invocations: u64,
    pub(crate) gs_invocations: u64,
    pub(crate) gs_primitives: u64,
    pub(crate) c_invocations: u64,
    pub(crate) c_primitives: u64,
    pub(crate) ps_invocations: u64,
    pub(crate) hs_invocations: u64,
    pub(crate) ds_invocations: u64,
    pub(crate) cs_invocations: u64,
    pub(crate) as_invocations: u64,
    pub(crate) ms_invocations: u64,
    pub(crate) ms_primitives: u64,
}

impl Stats {
    fn from_words(w: &[u64]) -> Stats {
        let at = |i: usize| w.get(i).copied().unwrap_or(0);
        Stats {
            ia_vertices: at(0),
            ia_primitives: at(1),
            vs_invocations: at(2),
            gs_invocations: at(3),
            gs_primitives: at(4),
            c_invocations: at(5),
            c_primitives: at(6),
            ps_invocations: at(7),
            hs_invocations: at(8),
            ds_invocations: at(9),
            cs_invocations: at(10),
            as_invocations: at(11),
            ms_invocations: at(12),
            ms_primitives: at(13),
        }
    }

    pub(crate) fn add(&mut self, o: &Stats) {
        self.ia_vertices += o.ia_vertices;
        self.ia_primitives += o.ia_primitives;
        self.vs_invocations += o.vs_invocations;
        self.gs_invocations += o.gs_invocations;
        self.gs_primitives += o.gs_primitives;
        self.c_invocations += o.c_invocations;
        self.c_primitives += o.c_primitives;
        self.ps_invocations += o.ps_invocations;
        self.hs_invocations += o.hs_invocations;
        self.ds_invocations += o.ds_invocations;
        self.cs_invocations += o.cs_invocations;
        self.as_invocations += o.as_invocations;
        self.ms_invocations += o.ms_invocations;
        self.ms_primitives += o.ms_primitives;
    }
}

/// The statistics heap: one query per timestamp slot of the capture's
/// heap (a stretch's query is at its first timestamp's slot).
struct StatsPool {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    at: *mut u64,
    /// `PIPELINE_STATISTICS1` (with the mesh counts), else the older kind.
    mesh: bool,
}

// SAFETY: as [`Pool`].
unsafe impl Send for StatsPool {}
unsafe impl Sync for StatsPool {}

static STATS_POOL: OnceLock<Option<StatsPool>> = OnceLock::new();

impl StatsPool {
    fn kind(&self) -> D3D12_QUERY_TYPE {
        if self.mesh { D3D12_QUERY_TYPE_PIPELINE_STATISTICS1 } else { D3D12_QUERY_TYPE_PIPELINE_STATISTICS }
    }

    fn words(&self) -> usize {
        if self.mesh { 14 } else { 11 }
    }
}

fn stats_pool() -> Option<&'static StatsPool> {
    if !stats_on() {
        return None;
    }
    STATS_POOL
        .get_or_init(|| {
            let made = new_stats_pool();
            match &made {
                Some(p) => tracing::info!(mesh = p.mesh, "gpu_profile: pipeline statistics on"),
                None => tracing::warn!("gpu_profile: no pipeline statistics heap could be made"),
            }
            made
        })
        .as_ref()
}

fn new_stats_pool() -> Option<StatsPool> {
    let device = &crate::host::host()?.device;
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
    // SAFETY: a plain feature query into a local of its size.
    let mesh = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS9,
                (&raw mut options).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS9>() as u32,
            )
            .is_ok()
    } && options.MeshShaderPipelineStatsSupported.as_bool();
    let words: u64 = if mesh { 14 } else { 11 };
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(STAMPS) * 8 * words,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut at = std::ptr::null_mut();
    // SAFETY: plain object creation; a read-back buffer may stay mapped.
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: if mesh {
                        D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1
                    } else {
                        D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS
                    },
                    Count: STAMPS,
                    NodeMask: 0,
                },
                &mut heap,
            )
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        back.as_ref()?.Map(0, None, Some(&mut at)).ok()?;
    }
    Some(StatsPool {
        heap: heap?,
        back: back?,
        at: at.cast(),
        mesh,
    })
}

/// Whether `list` takes statistics: a direct list with them on.
fn takes_stats(list: &ID3D12GraphicsCommandList) -> bool {
    // SAFETY: a plain getter.
    stats_on() && unsafe { list.GetType() } == D3D12_COMMAND_LIST_TYPE_DIRECT
}

/// A captured list's timestamps: its `i`-th is at `chunks[i / CHUNK] + i % CHUNK`.
#[derive(Default)]
pub(crate) struct Slots {
    generation: u64,
    chunks: Vec<u32>,
    landed: bool,
    /// The list took pipeline statistics ([`Slots::stats`]).
    stats: bool,
}

impl Slots {
    /// For a list whose first mark comes during the capture.
    pub(crate) fn open() -> Slots {
        OPEN.fetch_add(1, Relaxed);
        Slots {
            generation: GENERATION.load(Relaxed),
            chunks: Vec::new(),
            landed: false,
            stats: false,
        }
    }

    /// Whether the capture the list was taken for is still the one read.
    pub(crate) fn current(&self) -> bool {
        ACTIVE.load(Relaxed) && self.generation == GENERATION.load(Relaxed)
    }

    fn slot(&self, i: u32) -> u32 {
        self.chunks[(i / CHUNK) as usize] + i % CHUNK
    }

    /// Room for timestamp `i` (taking chunks of the heap); false when the
    /// heap is used up (the mark is counted as dropped).
    pub(crate) fn room(&mut self, i: u32) -> bool {
        while self.chunks.len() as u32 * CHUNK <= i {
            let base = NEXT.fetch_add(CHUNK, Relaxed);
            if base.saturating_add(CHUNK) > STAMPS {
                DROPPED.fetch_add(1, Relaxed);
                return false;
            }
            self.chunks.push(base);
        }
        true
    }

    /// Timestamp `i` into the open `list` (after [`Slots::room`]).
    pub(crate) fn stamp(&self, list: &ID3D12GraphicsCommandList, i: u32) {
        if let Some(pool) = made() {
            // SAFETY: an open list and the pool's heap, at a slot of this list's own.
            unsafe { list.EndQuery(&pool.heap, D3D12_QUERY_TYPE_TIMESTAMP, self.slot(i)) };
        }
    }

    /// At timestamp `i` of a direct list with statistics on: the query of
    /// the stretch before it ends, and with `begin` that of the stretch from
    /// it begins (not at the list's close).
    pub(crate) fn stats(&mut self, list: &ID3D12GraphicsCommandList, i: u32, begin: bool) {
        // A list that began its queries ends them, whatever the latch says now.
        let open = i > 0 && self.stats;
        if !open && (i > 0 || !takes_stats(list)) {
            return;
        }
        let pool = if open { STATS_POOL.get().and_then(Option::as_ref) } else { stats_pool() };
        let Some(pool) = pool else {
            return;
        };
        // SAFETY: an open list and the pool's heap, at slots of this list's own.
        unsafe {
            if i > 0 {
                list.EndQuery(&pool.heap, pool.kind(), self.slot(i - 1));
            }
            if begin {
                list.BeginQuery(&pool.heap, pool.kind(), self.slot(i));
            }
        }
        self.stats = true;
    }

    /// The statistics of the list's first `count` stretches into their
    /// read-back buffer (direct lists with them on).
    pub(crate) fn resolve_stats(&self, list: &ID3D12GraphicsCommandList, count: u32) {
        if !self.stats {
            return;
        }
        let Some(pool) = STATS_POOL.get().and_then(Option::as_ref) else {
            return;
        };
        let size = 8 * pool.words() as u64;
        for (c, &base) in self.chunks.iter().enumerate() {
            let used = count.saturating_sub(c as u32 * CHUNK).min(CHUNK);
            if used == 0 {
                break;
            }
            // SAFETY: an open list, the pool's heap and read-back buffer,
            // queries of this list's own that it ended.
            unsafe {
                list.ResolveQueryData(&pool.heap, pool.kind(), base, used, &pool.back, u64::from(base) * size);
            }
        }
    }

    /// The statistics of the first `count` stretches once the list ran
    /// (none where the list took none).
    pub(crate) fn read_stats(&self, count: u32) -> Vec<Option<Stats>> {
        let Some(pool) = STATS_POOL.get().and_then(Option::as_ref).filter(|_| self.stats) else {
            return vec![None; count as usize];
        };
        let words = pool.words();
        (0..count)
            .map(|i| {
                let at = self.slot(i) as usize * words;
                // SAFETY: inside the mapped buffer; the list that resolved into it ran.
                let w: Vec<u64> = (0..words).map(|k| unsafe { pool.at.add(at + k).read_volatile() }).collect();
                Some(Stats::from_words(&w))
            })
            .collect()
    }

    /// The list's first `count` timestamps into the read-back buffer, at
    /// their slots, chunk by chunk.
    pub(crate) fn resolve(&self, list: &ID3D12GraphicsCommandList, count: u32) {
        let Some(pool) = made() else {
            return;
        };
        for (c, &base) in self.chunks.iter().enumerate() {
            let used = count.saturating_sub(c as u32 * CHUNK).min(CHUNK);
            if used == 0 {
                break;
            }
            // SAFETY: an open list, the pool's heap and read-back buffer,
            // slots of this list's own that it wrote.
            unsafe {
                list.ResolveQueryData(
                    &pool.heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    base,
                    used,
                    &pool.back,
                    u64::from(base) * 8,
                );
            }
        }
    }

    /// The first `count` values, once the list ran; `None` if one was not
    /// written (still zero).
    pub(crate) fn read(&self, count: u32) -> Option<Vec<u64>> {
        let pool = made()?;
        let t: Vec<u64> = (0..count)
            // SAFETY: inside the mapped buffer; the list that resolved into it ran.
            .map(|i| unsafe { pool.at.add(self.slot(i) as usize).read_volatile() })
            .collect();
        t.iter().all(|&v| v != 0).then_some(t)
    }

    /// The list landed ([`landed`]) or will not: whether this is the
    /// first time it is told.
    pub(crate) fn done(&mut self) -> bool {
        if self.landed {
            return false;
        }
        self.landed = true;
        if self.generation == GENERATION.load(Relaxed) {
            let _ = OPEN.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1));
        }
        true
    }
}

impl Drop for Slots {
    fn drop(&mut self) {
        let _ = self.done();
    }
}

/// What a draw's or dispatch's mark holds beside its name.
pub(crate) struct Info {
    pub(crate) kind: report::Kind,
    pub(crate) pass: Option<String>,
    pub(crate) programs: Vec<(&'static str, String)>,
    /// A draw's: what decides where its pixel program runs against the
    /// depth test (with statistics on).
    pub(crate) raster: Option<std::sync::Arc<Raster>>,
    pub(crate) generation: provenance::Generation,
}

/// What decides whether a draw's pixel program runs before or after the
/// depth test on the host, for the report's raster table: the pipeline's
/// depth, stencil and blend state, and of its pixel program the console's
/// depth control (`DB_SHADER_CONTROL`) and whether the translation stores
/// to memory (the card must then test after the program unless it is
/// declared to test first).
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Raster {
    pub(crate) state: String,
    /// The console's `DB_SHADER_CONTROL` of the pixel program (none: no
    /// pixel stage, or one that is not a console program).
    pub(crate) db_shader_control: Option<u32>,
    /// The translation stores to memory or images.
    pub(crate) stores: bool,
    /// The stage runs the quad mask variant (killing pixels first, tested
    /// after).
    pub(crate) quad: bool,
}

impl Raster {
    fn of(p: &crate::pipeline::host::HostPipeline) -> Raster {
        let ps = p.stages.iter().find(|s| s.shader.stage == "pixel");
        Raster {
            state: p.state.clone(),
            db_shader_control: ps.and_then(|s| s.shader.db_shader_control()),
            stores: ps.is_some_and(|s| {
                let t = s.override_translated.as_deref().or_else(|| s.shader.translated());
                t.is_some_and(|t| t.stores || t.stores_images || t.stores_by_address)
            }),
            quad: ps.is_some_and(|s| s.quad) || p.quad_stage,
        }
    }

    /// Made once per pipeline for the capture's marks.
    fn cached(p: &crate::pipeline::host::HostPipeline) -> std::sync::Arc<Raster> {
        static MADE: Mutex<Option<std::collections::HashMap<usize, std::sync::Arc<Raster>>>> = Mutex::new(None);
        let key = windows::core::Interface::as_raw(&p.pso) as usize;
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        made.get_or_insert_with(Default::default)
            .entry(key)
            .or_insert_with(|| std::sync::Arc::new(Raster::of(p)))
            .clone()
    }
}

impl Info {
    pub(crate) fn of(p: &crate::pipeline::host::HostPipeline, pass: Option<String>) -> Info {
        let kind = if p.compute {
            report::Kind::Compute
        } else if p.mesh {
            report::Kind::Mesh
        } else {
            report::Kind::Vertex
        };
        let programs = p
            .stages
            .iter()
            .map(|s| (tag(s.shader.stage), s.shader.hash.clone()))
            .collect();
        let raster = (stats_on() && !p.compute).then(|| Raster::cached(p));
        Info {
            kind,
            pass,
            programs,
            raster,
            generation: p.provenance.generation,
        }
    }
}

/// A stage's short name.
pub(crate) fn tag(stage: &str) -> &'static str {
    match stage {
        "vertex" => "vs",
        "pixel" => "ps",
        "mesh" => "ms",
        "amplification" => "as",
        "compute" => "cs",
        "hull" => "hs",
        "domain" => "ds",
        "geometry" => "gs",
        _ => "?",
    }
}

/// A captured list landed on host queue `queue`: its stretches.
pub(crate) fn landed(queue: usize, list: &'static str, stretches: Vec<report::Stretch>) {
    let mut state = lock();
    if state.phase != Phase::Idle {
        state.runs.push(report::Run {
            queue,
            list,
            stretches,
        });
    }
}

// ----------------------------------------------------------------------------
// Brackets of the direct queue

/// Runs `f`, which sends work to the direct queue `queue`, between two
/// timestamps on it when the frame is captured; the stretch goes under
/// `name`.
pub(crate) fn around<R>(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    name: &'static str,
    f: impl FnOnce() -> R,
) -> R {
    if !RECORDING.load(Relaxed) {
        return f();
    }
    let mut slots = Slots {
        generation: GENERATION.load(Relaxed),
        chunks: Vec::new(),
        landed: true,
        stats: false,
    };
    let pairs = if slots.room(1) {
        [stamp_list(device, &slots, 0), stamp_list(device, &slots, 1)]
    } else {
        [None, None]
    };
    let send = |pair: &Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>| {
        if let Some((_, list)) = pair
            && let Ok(list) = windows::core::Interface::cast::<ID3D12CommandList>(list)
        {
            // SAFETY: a closed list and our queue.
            unsafe { queue.ExecuteCommandLists(&[Some(list)]) };
        }
    };
    send(&pairs[0]);
    let out = f();
    send(&pairs[1]);
    if pairs.iter().all(Option::is_some) {
        lock().brackets.push(Bracket {
            name,
            slots,
            lists: pairs.into_iter().flatten().collect(),
        });
    }
    out
}

fn stamp_list(
    device: &ID3D12Device,
    slots: &Slots,
    i: u32,
) -> Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation and recording into the new list.
    unsafe {
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .ok()?;
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .ok()?;
        let pool = made()?;
        let slot = slots.slot(i);
        list.EndQuery(&pool.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot);
        list.ResolveQueryData(
            &pool.heap,
            D3D12_QUERY_TYPE_TIMESTAMP,
            slot,
            1,
            &pool.back,
            u64::from(slot) * 8,
        );
        list.Close().ok()?;
        Some((allocator, list))
    }
}

/// Two timestamps around work sent to the direct queue, and the lists
/// that took them (kept until they are read).
struct Bracket {
    name: &'static str,
    slots: Slots,
    lists: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
}

// ----------------------------------------------------------------------------
// The capture

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    /// Lists starting now are captured, until the next present.
    Recording,
    /// Waiting for the captured lists to land.
    Settling,
}

struct State {
    phase: Phase,
    frame: u64,
    presents: u64,
    runs: Vec<report::Run>,
    brackets: Vec<Bracket>,
    /// Bracket lists not read back when their capture was: kept alive
    /// rather than released while the card may still run them.
    unread: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
    toast: Option<(u64, Instant)>,
    /// The frames before the key ([`keep_retro`]), for the capture.
    retro: Option<retro::Snapshot>,
    /// `crate::host::now_us` when the captured frame began and ended.
    recorded_us: (u64, u64),
    /// What armed the next capture.
    trigger: Option<export::Trigger>,
    /// The capture's clocks and trigger, for its JSON.
    taken: Option<export::Taken>,
}

// SAFETY: the COM objects are free-threaded.
unsafe impl Send for State {}

static STATE: Mutex<State> = Mutex::new(State {
    phase: Phase::Idle,
    frame: 0,
    presents: 0,
    runs: Vec::new(),
    brackets: Vec::new(),
    unread: Vec::new(),
    toast: None,
    retro: None,
    recorded_us: (0, 0),
    trigger: None,
    taken: None,
});

fn lock() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn toast(text: &str) {
    let mut state = lock();
    if let Some((shown, _)) = state.toast.take() {
        crate::overlay::hide_top_if(shown);
    }
    let number = crate::overlay::toast_at_top(text);
    state.toast = number.map(|n| (n, Instant::now()));
    if number.is_some() {
        WAKE.store(true, Relaxed);
    }
}

/// At each present.
#[inline(always)]
pub(crate) fn frame() {
    if WAKE.load(Relaxed) {
        turn(crate::frame::current());
    }
}

fn turn(frame: u64) {
    let mut state = lock();
    if let Some((number, at)) = state.toast
        && at.elapsed() >= TOAST
    {
        crate::overlay::hide_top_if(number);
        state.toast = None;
    }
    match state.phase {
        Phase::Idle if ARMED.swap(false, Relaxed) => {
            let Some(pool) = make_pool() else {
                return;
            };
            // SAFETY: the mapped read-back buffer; no list of a capture
            // writes into it now.
            unsafe { std::ptr::write_bytes(pool.at, 0, STAMPS as usize) };
            GENERATION.fetch_add(1, Relaxed);
            NEXT.store(0, Relaxed);
            OPEN.store(0, Relaxed);
            DROPPED.store(0, Relaxed);
            state.runs.clear();
            state.brackets.clear();
            (state.phase, state.frame, state.presents) = (Phase::Recording, frame, 0);
            let now = crate::host::now_us();
            state.recorded_us = (now, now);
            state.taken = Some(export::Taken::start(state.trigger.take()));
            stats_latch();
            ACTIVE.store(true, Relaxed);
            RECORDING.store(true, Relaxed);
        }
        Phase::Idle => {}
        Phase::Recording => {
            RECORDING.store(false, Relaxed);
            state.recorded_us.1 = crate::host::now_us();
            state.phase = Phase::Settling;
        }
        Phase::Settling => {
            state.presents += 1;
            let open = OPEN.load(Relaxed);
            if (state.presents >= SETTLE && open == 0) || state.presents >= GIVE_UP {
                ACTIVE.store(false, Relaxed);
                state.phase = Phase::Idle;
                let capture = finish(&mut state, open);
                let mut taken = state.taken.take().unwrap_or_default();
                taken.finish();
                std::thread::Builder::new()
                    .name("larp gpu_profile".into())
                    .spawn(move || write(&capture, &taken))
                    .ok();
            }
        }
    }
    if state.phase == Phase::Idle && state.toast.is_none() && !ARMED.load(Relaxed) {
        WAKE.store(false, Relaxed);
    }
}

/// The capture's values, read: the landed lists and the brackets.
fn finish(state: &mut State, open: u64) -> report::Capture {
    let host = crate::host::host();
    let hz = [0, 1].map(|q| host.and_then(|h| h.queue_clock(q)).map_or(0, |(_, hz)| hz));
    let calibration = [0, 1].map(|q| host.and_then(|h| h.queue_calibration(q)).map(|(card, cpu, _)| (card, cpu)));
    let mut cpu_hz = 0i64;
    // SAFETY: a plain query into a local.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut cpu_hz) };
    let mut runs = std::mem::take(&mut state.runs);
    for b in std::mem::take(&mut state.brackets) {
        match b.slots.read(2) {
            Some(t) => runs.push(report::Run {
                queue: crate::queues::GRAPHICS,
                list: b.name,
                stretches: vec![report::Stretch {
                    name: b.name.to_owned(),
                    kind: None,
                    pass: None,
                    programs: Vec::new(),
                    calls: 1,
                    start: t[0],
                    end: t[1],
                    ..Default::default()
                }],
            }),
            None => state.unread.extend(b.lists),
        }
    }
    // From the retrospective's first moment to the captured frame's end.
    let window = retro::WINDOW.as_micros() as u64;
    let from = state
        .retro
        .as_ref()
        .map_or(state.recorded_us.0, |r| r.taken_us)
        .saturating_sub(window);
    report::Capture {
        window: Some(provenance::changes_between(from, state.recorded_us.1)),
        frame: state.frame,
        runs,
        hz,
        lists_missing: open,
        marks_dropped: DROPPED.load(Relaxed),
        stamps_used: NEXT.load(Relaxed).min(STAMPS),
        stamps_cap: STAMPS,
        retro: state.retro.take(),
        calibration,
        cpu_hz: u64::try_from(cpu_hz).unwrap_or(0),
    }
}

/// About once a second, at a present: the arms that need no key
/// ([`export::second`]).
pub(crate) fn second(now: Instant) {
    export::second(now, folder);
}

/// The folder `last.log` is in: `logs` beside larp's folder or in it, else
/// `LARP_DATA_DIR`'s `logs` or the folder itself, else the working folder.
fn folder() -> PathBuf {
    let exe = std::env::current_exe().ok();
    let bin = exe.as_deref().and_then(std::path::Path::parent);
    let mut tried: Vec<PathBuf> = Vec::new();
    if let Some(bin) = bin {
        if let Some(root) = bin.parent() {
            tried.push(root.join("logs"));
        }
        tried.push(bin.join("logs"));
    }
    if let Some(data) = std::env::var_os("LARP_DATA_DIR").filter(|v| !v.is_empty()) {
        let data = PathBuf::from(data);
        tried.push(data.join("logs"));
        tried.push(data);
    }
    tried
        .into_iter()
        .find(|d| d.is_dir())
        .unwrap_or_else(|| PathBuf::from("."))
}

fn write(capture: &report::Capture, taken: &export::Taken) {
    let text = report::render(capture);
    for line in text.lines() {
        tracing::info!("{line}");
    }
    let path = folder().join("gpu-profile-latest.txt");
    match std::fs::write(&path, &text) {
        Ok(()) => tracing::info!(path = %path.display(), "gpu_profile: written"),
        Err(e) => tracing::warn!(path = %path.display(), error = %e, "gpu_profile: not written"),
    }
    export::write(&folder(), capture, taken);
    let s = report::sum(capture);
    let valid = provenance::Summary::of(capture).valid();
    toast(&format!(
        "gpu_profile: {:.2} ms GPU, provenance {}, saved gpu-profile-latest.txt",
        s.busy_ms[0],
        if valid { "VALID" } else { "INVALID" }
    ));
}

#[cfg(test)]
mod tests {
    use super::{TOAST, lock, toast, turn};
    use std::time::Instant;

    #[test]
    fn a_toast_while_one_shows_replaces_it_and_the_last_clears_when_it_expires() {
        toast("gpu_profile: armed for next frame");
        let armed = lock().toast.expect("the first toast shows").0;
        assert_eq!(crate::overlay::top_shown(), Some(armed));

        toast("gpu_profile: 1.00 ms GPU, saved gpu-profile-latest.txt");
        let written = lock().toast.expect("the second toast replaces the first").0;
        assert_ne!(written, armed);
        assert_eq!(crate::overlay::top_shown(), Some(written));

        turn(0);
        assert_eq!(crate::overlay::top_shown(), Some(written));

        lock().toast = Some((written, Instant::now() - TOAST));
        turn(0);
        assert_eq!(crate::overlay::top_shown(), None);
        assert!(lock().toast.is_none());
    }
}
