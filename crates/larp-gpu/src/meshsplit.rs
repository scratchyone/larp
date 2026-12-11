//! Mesh dispatches drawn as vertex-split indexed draws (`LARP_MESH_AS_VS`).
//!
//! The title's template mesh programs are vertex programs keyed by group
//! and lane plus a small index program
//! (`larp_shader::emit::translate_mesh_split`). A mesh pipeline whose
//! program splits gets two host pipelines more when it is made
//! (`crate::pipeline::host`): a compute pipeline of the index program and
//! a graphics pipeline of the vertex program with the title's pixel stage
//! and fixed-function state. A `DispatchMesh(x, 1, 1)` through it is drawn
//! (`crate::draw`) as:
//!
//! 1. the graphics pipeline bound as the mesh pipeline would be (the same
//!    root parameters in the same order; the mesh program's are visible to
//!    the vertex stage);
//! 2. the graphics root arguments of the mesh program's parameters set
//!    again at the compute bind point, the list's index place as the index
//!    program's root UAV, and `Dispatch(x, 1, 1)` of the index program;
//! 3. a barrier from its writes to the index fetch;
//! 4. `DrawIndexedInstanced(x * max_prims * 3, 1, 0, 0, 0)` of 32-bit
//!    indices, a triangle list;
//! 5. what the title set put back: the compute root signature and pipeline
//!    are set again by its next dispatch, the index buffer and topology by
//!    its next draw.
//!
//! Anything else (dispatches over more than one row of groups, indirect
//! mesh dispatches, a pipeline whose split was refused or not made) runs
//! the mesh pipeline as before.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// Mesh programs whose split translated, and those it refused.
pub(crate) static TRANSLATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Mesh pipelines that got their split pipelines, and those whose split
/// pipelines the host did not make.
pub(crate) static MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Mesh dispatches drawn split; through a split pipeline but run as mesh
/// dispatches (see [`Fallback`]).
pub(crate) static DRAWN: AtomicU64 = AtomicU64::new(0);
pub(crate) static FELL_BACK: [AtomicU64; Fallback::COUNT] = [const { AtomicU64::new(0) }; Fallback::COUNT];

/// Why a mesh dispatch through a pipeline with a split ran as a mesh
/// dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fallback {
    /// More than one row of groups (the vertex program numbers groups by x alone).
    Rows = 0,
    /// The index count passes 32 bits.
    TooMany,
    /// No index place on the list.
    NoPlace,
    /// A root argument of the mesh program not known on the list.
    Unknown,
    /// An indirect mesh dispatch.
    Indirect,
}

impl Fallback {
    pub(crate) const COUNT: usize = 5;
}

/// Invariance classes of mesh programs (`Shader::mesh_class`: the key of
/// the computation of their position and depth outputs, else the program's
/// own hash) whose programs run as mesh programs for the rest of the run, in
/// every pipeline: some pipeline or dispatch of a program of the class could
/// not be drawn split. A class is drawn one way only, so what its pipelines
/// write for a position (a depth pre-pass and the pass after it, a shadow
/// pass) stays the same bits whichever pipeline and program draws it: the
/// split is proven equal to the mesh program on the DXIL, not in the
/// driver's code for the two stages.
static MESH_ONLY: std::sync::RwLock<Vec<u64>> = std::sync::RwLock::new(Vec::new());
static MESH_ONLY_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The class of a mesh program `hash` that has no position key ([`MESH_ONLY`]).
pub(crate) fn class_of(hash: &str) -> u64 {
    u64::from_str_radix(hash.get(..16).unwrap_or(hash), 16).unwrap_or_else(|_| {
        let h = blake3::hash(hash.as_bytes());
        u64::from_le_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
    })
}

/// Mesh program `class` runs as a mesh program from here on, in every
/// pipeline (said once a program).
pub(crate) fn mesh_only(class: u64, ms: &str, why: &str) {
    let mut set = MESH_ONLY.write().unwrap_or_else(|e| e.into_inner());
    let first = !set.contains(&class);
    if first {
        set.push(class);
        MESH_ONLY_ANY.store(true, Relaxed);
    }
    drop(set);
    let members = member(class, ms);
    if first {
        tracing::info!(
            program = format!("{class:016x}"),
            ms,
            why,
            members = members.join(","),
            "mesh as vs: program kept on the mesh path in every pipeline"
        );
    }
}

/// The mesh programs (`Shader::hash`) seen in each class, for the log.
static MEMBERS: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<u64, Vec<String>>>> =
    std::sync::LazyLock::new(Default::default);

/// Mesh program `ms` is of `class`: the class's members known now. A program
/// new to a class kept on the mesh path is said (so a log names every mesh
/// program a refusal keeps there).
pub(crate) fn member(class: u64, ms: &str) -> Vec<String> {
    let mut members = MEMBERS.lock().unwrap_or_else(|e| e.into_inner());
    let list = members.entry(class).or_default();
    if !list.iter().any(|m| m == ms) {
        list.push(ms.to_owned());
        if list.len() > 1 && MESH_ONLY.read().unwrap_or_else(|e| e.into_inner()).contains(&class) {
            tracing::info!(program = format!("{class:016x}"), ms, "mesh as vs: program joins a class kept on the mesh path");
        }
    }
    list.clone()
}

/// Whether mesh program `class` runs as a mesh program everywhere.
#[inline]
#[cfg(test)]
pub(crate) fn is_mesh_only(class: u64) -> bool {
    MESH_ONLY_ANY.load(Relaxed) && MESH_ONLY.read().unwrap_or_else(|e| e.into_inner()).contains(&class)
}

/// Why a mesh pipeline's split was not made, by step ([`refused_at`]).
pub(crate) const REFUSAL_STEPS: [&str; 8] = [
    "no translation",
    "outputs over the limit",
    "pixel stage",
    "split translation",
    "not waves of 32",
    "root signature",
    "index program",
    "graphics pipeline",
];
pub(crate) static REFUSED_AT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// A mesh pipeline's split was not made at step `step` ([`REFUSAL_STEPS`]):
/// counted, and the first of each step said at warn with `detail` (and the
/// host's debug messages, when its debug layer is on).
pub(crate) fn refused_at(step: usize, detail: &dyn std::fmt::Display) {
    if REFUSED_AT[step].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(step = REFUSAL_STEPS[step], %detail, "mesh as vs: a split refused (said once a step)");
        if let Some(messages) = crate::host::host().and_then(|h| h.log_messages()) {
            tracing::warn!(%messages, "mesh as vs: the host's messages at that refusal");
        }
    } else {
        tracing::debug!(step = REFUSAL_STEPS[step], %detail, "mesh as vs: a split refused");
    }
}

/// Counts a mesh dispatch run as one for `why`, said once a reason.
pub(crate) fn fell_back(why: Fallback) {
    let n = FELL_BACK[why as usize].fetch_add(1, Relaxed);
    if n == 0 {
        tracing::info!(?why, "mesh as vs: a dispatch through a split pipeline ran as a mesh dispatch");
    }
}

/// The split of the mesh program `hash` translated (`Ok`) or was refused.
pub(crate) fn translated(hash: &str, result: Result<(), &larp_shader::ShaderError>) {
    match result {
        Ok(()) => {
            TRANSLATED[0].fetch_add(1, Relaxed);
            tracing::debug!(hash, "mesh as vs: split");
        }
        Err(e) => {
            TRANSLATED[1].fetch_add(1, Relaxed);
            tracing::debug!(hash, error = %e, "mesh as vs: not split");
        }
    }
}

/// The split of the mesh program `hash` was refused for `why` (from a
/// translation or the disk).
pub(crate) fn refused(hash: &str, why: &str) {
    TRANSLATED[1].fetch_add(1, Relaxed);
    refused_at(3, &format!("{hash}: {why}"));
}

/// A split mesh dispatch was drawn: said at the first and every power of
/// two after, with the counts so far.
pub(crate) fn drawn() {
    let n = DRAWN.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        let fell: Vec<u64> = FELL_BACK.iter().map(|c| c.load(Relaxed)).collect();
        tracing::info!(
            drawn = n,
            programs_split = TRANSLATED[0].load(Relaxed),
            programs_refused = TRANSLATED[1].load(Relaxed),
            pipelines_split = MADE[0].load(Relaxed),
            pipelines_unmade = MADE[1].load(Relaxed),
            ?fell,
            pairs = ?PAIRS.iter().map(|c| c.load(Relaxed)).collect::<Vec<_>>(),
            "mesh as vs: split dispatches drawn (pairs: another index program, same arguments, user data only, views)"
        );
    }
}

/// A mesh program's split as the host keeps it (`Shader::split_code`): the
/// vertex and index programs' code and their shape. Their bindings are the
/// mesh program's (`larp_shader::emit::mesh_split`'s contract).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SplitCode {
    pub(crate) vs: Vec<u8>,
    pub(crate) cs: Vec<u8>,
    pub(crate) lanes: u32,
    pub(crate) max_prims: u32,
}

/// What the disk keeps for a mesh program's split: the split, or why there is none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SplitRecord {
    Split(SplitCode),
    Refused(String),
}

const RECORD_MAGIC: &[u8; 8] = b"VICMSPL1";

impl SplitRecord {
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = RECORD_MAGIC.to_vec();
        let put = |out: &mut Vec<u8>, b: &[u8]| {
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        };
        match self {
            SplitRecord::Split(c) => {
                out.push(1);
                out.extend_from_slice(&c.lanes.to_le_bytes());
                out.extend_from_slice(&c.max_prims.to_le_bytes());
                put(&mut out, &c.vs);
                put(&mut out, &c.cs);
            }
            SplitRecord::Refused(why) => {
                out.push(2);
                put(&mut out, why.as_bytes());
            }
        }
        out
    }

    pub(crate) fn decode(b: &[u8]) -> Option<SplitRecord> {
        let rest = b.strip_prefix(RECORD_MAGIC)?;
        let (&kind, mut rest) = rest.split_first()?;
        let word = |rest: &mut &[u8]| -> Option<u32> {
            let (w, r) = rest.split_at_checked(4)?;
            *rest = r;
            Some(u32::from_le_bytes(w.try_into().ok()?))
        };
        let take = |rest: &mut &[u8], n: u32| -> Option<Vec<u8>> {
            let (v, r) = rest.split_at_checked(n as usize)?;
            *rest = r;
            Some(v.to_vec())
        };
        let record = match kind {
            1 => {
                let lanes = word(&mut rest)?;
                let max_prims = word(&mut rest)?;
                let n = word(&mut rest)?;
                let vs = take(&mut rest, n)?;
                let n = word(&mut rest)?;
                let cs = take(&mut rest, n)?;
                SplitRecord::Split(SplitCode { vs, cs, lanes, max_prims })
            }
            2 => {
                let n = word(&mut rest)?;
                SplitRecord::Refused(String::from_utf8(take(&mut rest, n)?).ok()?)
            }
            _ => return None,
        };
        rest.is_empty().then_some(record)
    }
}

/// What a kept split follows from besides its program: the translator's
/// and the split's sources (each whole, key-neutral regions included) and
/// the host's translation settings. Made once.
fn split_digest() -> &'static [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    DIGEST.get_or_init(|| {
        use larp_shader::emit as e;
        let mut h = blake3::Hasher::new();
        h.update(b"mesh-split-cache-v1");
        for s in larp_shader::sources().iter().chain(larp_shader::split_sources()) {
            h.update(&(s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
        h.update(&e::loop_limit().to_le_bytes());
        h.update(&e::view_heap_limit().to_le_bytes());
        h.update(&e::view_title_limit().to_le_bytes());
        h.update(&[u8::from(e::host_uses_wave32()), u8::from(e::host_uses_hw_f16_rtz())]);
        h.update(&[u8::from(e::host_native16()), u8::from(e::host_nvidia())]);
        h.update(&e::host_float_bits().to_le_bytes());
        h.update(&e::shader_opt().to_le_bytes());
        for name in larp_shader::SWITCHES {
            h.update(name.as_bytes());
            h.update(b"=");
            if let Some(v) = std::env::var_os(name) {
                h.update(v.as_encoded_bytes());
            }
            h.update(&[0]);
        }
        *h.finalize().as_bytes()
    })
}

/// The file a kept split (`kind` "split", with the pixel stage's code
/// digest) or position class (`kind` "class") of the program `program`
/// (its container's digest) is in, under the pipeline cache's folder.
pub(crate) fn cache_path(kind: &str, program: &[u8; 32], pixel: Option<&[u8; 32]>) -> Option<std::path::PathBuf> {
    let dir = crate::pipeline::cache_dir()?;
    let mut h = blake3::Hasher::new();
    h.update(split_digest());
    h.update(kind.as_bytes());
    h.update(program);
    h.update(pixel.unwrap_or(&[0; 32]));
    Some(dir.join("mesh-split-v2").join(format!("{}.bin", &h.finalize().to_hex()[..32])))
}

/// The bytes kept at `path`, if any.
pub(crate) fn cache_read(path: &std::path::Path) -> Option<Vec<u8>> {
    std::fs::read(path).ok()
}

/// Keeps `bytes` at `path` (written beside and renamed over, so a reader
/// never sees half a file). A failure is said at debug level only.
pub(crate) fn cache_write(path: &std::path::Path, bytes: &[u8]) {
    let write = || -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, path)
    };
    match write() {
        Ok(()) => {
            KEPT.fetch_add(1, Relaxed);
        }
        Err(e) => tracing::debug!(error = %e, path = %path.display(), "mesh as vs: a split not kept"),
    }
}

/// Splits and classes written to the disk, and found there.
pub(crate) static KEPT: AtomicU64 = AtomicU64::new(0);
pub(crate) static FOUND: AtomicU64 = AtomicU64::new(0);

/// The host pipelines of a mesh pipeline's split.
pub(crate) struct SplitHost {
    /// The vertex program, the title's pixel stage and its state, bound as
    /// the mesh pipeline binds (its stages are the mesh pipeline's).
    pub(crate) gfx: crate::pipeline::host::HostPipeline,
    /// The index program and its root signature: the mesh program's root
    /// parameters `0..mirrored`, visible to it, and the index place's root
    /// UAV at `out_param`.
    pub(crate) cs: ID3D12PipelineState,
    pub(crate) cs_root: ID3D12RootSignature,
    pub(crate) cs_unk: Option<windows::core::IUnknown>,
    pub(crate) cs_root_unk: Option<windows::core::IUnknown>,
    pub(crate) mirrored: u32,
    pub(crate) out_param: u32,
    /// The graphics root signature's parameters.
    pub(crate) params: u32,
    /// The triangle slots a group writes.
    pub(crate) max_prims: u32,
    /// The mesh program's class ([`class_of`]).
    pub(crate) class: u64,
    /// The index program for runs of dispatches (one dispatch a run,
    /// [`Segment::plan_with`]), when the split has one.
    pub(crate) batched: Option<Batched>,
    /// The root parameter of the mesh program's user data.
    pub(crate) user_param: Option<u32>,
}

/// A split's batched index program: its pipeline and root signature (the
/// per-dispatch one's parameters, then the batch constants and the table's
/// two views).
pub(crate) struct Batched {
    pub(crate) cs: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    pub(crate) cs_unk: Option<windows::core::IUnknown>,
    pub(crate) root_unk: Option<windows::core::IUnknown>,
}

// SAFETY: D3D12 pipeline states and root signatures are free-threaded.
unsafe impl Send for SplitHost {}
// SAFETY: as above.
unsafe impl Sync for SplitHost {}

impl SplitHost {
    /// The indices a dispatch of `groups` draws and the bytes of its index
    /// place, or why it runs as a mesh dispatch.
    pub(crate) fn plan(&self, groups: [u32; 3]) -> Result<(u32, u64), Fallback> {
        plan(groups, self.max_prims)
    }
}

/// [`SplitHost::plan`] for `max_prims` slots a group.
pub(crate) fn plan(groups: [u32; 3], max_prims: u32) -> Result<(u32, u64), Fallback> {
    if groups[1] != 1 || groups[2] != 1 {
        return Err(Fallback::Rows);
    }
    let count = u64::from(groups[0]) * u64::from(max_prims) * 3;
    let count = u32::try_from(count).map_err(|_| Fallback::TooMany)?;
    // Root UAV addresses are 4-byte aligned; places are 256-aligned anyway.
    Ok((count, (u64::from(count) * 4).next_multiple_of(256)))
}

/// The view of `bytes` of the index place at `gpu`, 32-bit indices.
pub(crate) fn index_view(gpu: u64, count: u32) -> D3D12_INDEX_BUFFER_VIEW {
    D3D12_INDEX_BUFFER_VIEW {
        BufferLocation: gpu,
        SizeInBytes: count.saturating_mul(4),
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
    }
}

/// A root argument the graphics bind point has for a mesh program's
/// parameter, set again at the compute bind point for the index program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mirror<'a> {
    Constants(&'a [u32]),
    Srv(u64),
    Cbv(u64),
    Uav(u64),
    Table(u64),
}

/// The root parameter visibility a mesh program's parameter takes in the
/// split's graphics root signature: the vertex stage's for the mesh
/// stage's, others as they were.
pub(crate) fn vertex_visibility(v: i32) -> i32 {
    if v == D3D12_SHADER_VISIBILITY_MESH.0 { D3D12_SHADER_VISIBILITY_VERTEX.0 } else { v }
}

/// The blend state of a pipeline made without its pixel stage
/// (`LARP_MESH_NULL_PS`): no target written.
pub(crate) fn null_blend(mut blend: D3D12_BLEND_DESC) -> D3D12_BLEND_DESC {
    for rt in &mut blend.RenderTarget {
        rt.RenderTargetWriteMask = 0;
    }
    blend
}

/// A mesh pipeline with a split, held by a segment entry until the segment
/// is recorded.
pub(crate) struct Held(pub(crate) std::sync::Arc<crate::pipeline::host::HostPipeline>);

// SAFETY: a host pipeline is not changed after it is made, and its D3D12
// objects (pipelines, root signatures and their `IUnknown`s) are
// free-threaded; the segment that holds it is used under its list's lock.
unsafe impl Send for Held {}
// SAFETY: as above.
unsafe impl Sync for Held {}

/// Consecutive split dispatches of recorded segments, by [`Pair`]: what one
/// index dispatch for a run of them would have to take per dispatch.
pub(crate) static PAIRS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// How a split dispatch's index program and arguments differ from the one
/// before it in a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pair {
    /// Another index program (pipeline or root signature).
    Program = 0,
    /// The same program and the same mirrored arguments.
    Same,
    /// The same program; only root constants (user data) differ.
    UserData,
    /// The same program; a root view or table differs.
    Views,
}

/// Work for the split builder, off the pipeline makers and the recording
/// threads ([`queue`]).
type Job = Box<dyn FnOnce() + Send>;

/// Builder jobs queued and not finished.
pub(crate) static PENDING: AtomicU64 = AtomicU64::new(0);

/// Runs `job` on the split builder's threads (two, below normal priority,
/// made at the first job).
pub(crate) fn queue(job: Job) {
    static SEND: std::sync::OnceLock<std::sync::Mutex<std::sync::mpsc::Sender<Job>>> = std::sync::OnceLock::new();
    let send = SEND.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        for n in 0..2 {
            let rx = rx.clone();
            let _ = std::thread::Builder::new().name(format!("larp mesh split {n}")).spawn(move || {
                // SAFETY: this thread's own priority.
                unsafe {
                    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                loop {
                    let job = rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                    let Ok(job) = job else { return };
                    job();
                    PENDING.fetch_sub(1, Relaxed);
                }
            });
        }
        std::sync::Mutex::new(tx)
    });
    PENDING.fetch_add(1, Relaxed);
    if send.lock().unwrap_or_else(|e| e.into_inner()).send(job).is_err() {
        PENDING.fetch_sub(1, Relaxed);
    }
}

/// Frames a mesh program drawn through an old translator's pipeline keeps
/// its class on the mesh path ([`Classes::frame`]).
pub(crate) const OLD_GEN_FRAMES: u64 = 120;

/// What the classes of mesh programs are drawn as: the record the draws
/// keep and the decision each frame takes from it. A class is drawn split
/// in a frame when, at that frame's start, no pipeline of it drawn in the
/// last [`OLD_GEN_FRAMES`] frames was an old translator's (the split equals
/// the current translator's mesh program only), no old translator's mesh
/// pipeline of a class not yet known was (it may be any class's), and no
/// pipeline or dispatch of it refused the split ([`mesh_only`]). The
/// decision holds the whole frame, so every draw of a class in a frame
/// goes one way, but for a pipeline drawn first in that frame: its draws
/// there take the mesh path (counted, [`Classes::mixed`]).
#[derive(Default)]
pub(crate) struct Classes {
    /// The frame now (presents seen).
    pub(crate) frame: u64,
    /// The last frame an old translator's pipeline of each class was drawn.
    old_drawn: std::collections::HashMap<u64, u64>,
    /// The last frame an old translator's pipeline of a class not yet known
    /// was drawn.
    unknown_old: Option<u64>,
    /// The last frame a direct dispatch of each class was drawn (direct
    /// dispatches are always drawn as their mesh program).
    direct: std::collections::HashMap<u64, u64>,
    /// This frame's decision: classes kept on the mesh path, and whether all are.
    kept: std::collections::HashSet<u64>,
    hold: bool,
    /// A draw of this frame took the mesh path in a class drawn split.
    mixed_now: bool,
    /// Frames with such a draw.
    pub(crate) mixed: u64,
}

impl Classes {
    /// An old translator's pipeline of `class` (None: not yet known) was drawn.
    pub(crate) fn old_gen_drawn(&mut self, class: Option<u64>) {
        match class {
            Some(c) => {
                self.old_drawn.insert(c, self.frame);
                if !self.hold && !self.kept.contains(&c) {
                    self.mixed_now = true;
                }
            }
            None => {
                self.unknown_old = Some(self.frame);
                if !self.hold {
                    self.mixed_now = true;
                }
            }
        }
    }

    /// A direct dispatch of `class` was drawn (as its mesh program).
    pub(crate) fn direct_drawn(&mut self, class: u64) {
        if self.direct.insert(class, self.frame).is_none() {
            DIRECT_NEW.store(true, Relaxed);
        }
        if self.split(class) {
            self.mixed_now = true;
        }
    }

    /// Classes kept on the mesh path by a direct dispatch now.
    pub(crate) fn direct_classes(&self) -> Vec<u64> {
        self.direct.keys().copied().collect()
    }

    /// A pipeline of `class` without its split yet was drawn (as a mesh program).
    pub(crate) fn unsplit_drawn(&mut self, class: u64) {
        if self.split(class) {
            self.mixed_now = true;
        }
    }

    /// Whether `class` is drawn split this frame.
    pub(crate) fn split(&self, class: u64) -> bool {
        !self.hold && !self.kept.contains(&class)
    }

    /// A frame begins: its decision, from what was drawn up to now and the
    /// classes refused (`refused`).
    pub(crate) fn frame(&mut self, refused: &[u64]) {
        if std::mem::take(&mut self.mixed_now) {
            self.mixed += 1;
        }
        self.frame += 1;
        let recent = |at: u64| self.frame.saturating_sub(at) <= OLD_GEN_FRAMES;
        self.old_drawn.retain(|_, at| self.frame.saturating_sub(*at) <= OLD_GEN_FRAMES);
        self.direct.retain(|_, at| self.frame.saturating_sub(*at) <= OLD_GEN_FRAMES);
        self.kept = self.old_drawn.keys().chain(self.direct.keys()).copied().chain(refused.iter().copied()).collect();
        self.hold = self.unknown_old.is_some_and(recent);
    }

    /// Classes kept on the mesh path by an old translator's pipeline now.
    pub(crate) fn old_gen_classes(&self) -> usize {
        self.old_drawn.len()
    }

    /// Whether every class is held on the mesh path now.
    pub(crate) fn held(&self) -> bool {
        self.hold
    }
}

/// The run's [`Classes`].
pub(crate) static CLASSES: std::sync::LazyLock<std::sync::Mutex<Classes>> = std::sync::LazyLock::new(Default::default);

/// Old translators' mesh pipelines drawn (by address) and their classes,
/// once known.
static OLD_GEN: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<usize, Option<u64>>>> =
    std::sync::LazyLock::new(Default::default);

/// Mesh pipelines of the current translator drawn, those of an old one,
/// splits made and refused (pipelines).
pub(crate) static SEEN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A mesh pipeline `p` drawn: queues its split's making at its first draw,
/// keeps an old translator's pipeline's draw for [`Classes`], and gives the
/// split once made and the program's class once known.
fn see<'a>(
    p: &'a std::sync::Arc<crate::pipeline::host::HostPipeline>,
    classes: &mut Classes,
) -> (Option<&'a SplitHost>, Option<u64>) {
    match p.mesh_split.as_deref() {
        Some(lazy) => {
            if lazy.queue_once() {
                SEEN[0].fetch_add(1, Relaxed);
                let held = Held(p.clone());
                queue(Box::new(move || {
                    let held = held;
                    if let Some(lazy) = held.0.mesh_split.as_deref() {
                        lazy.build();
                    }
                }));
            }
            let split = lazy.ready();
            (split, split.map(|s| s.class).or_else(|| lazy.known_class()))
        }
        None => {
            let id = std::sync::Arc::as_ptr(p) as usize;
            let mut old = OLD_GEN.lock().unwrap_or_else(|e| e.into_inner());
            let class = match old.get(&id) {
                Some(class) => *class,
                None => {
                    old.insert(id, None);
                    SEEN[1].fetch_add(1, Relaxed);
                    let held = Held(p.clone());
                    queue(Box::new(move || {
                        let held = held;
                        let class = held.0.stages.first().map(|s| {
                            let class = s.shader.mesh_class();
                            member(class, &s.shader.hash);
                            class
                        });
                        OLD_GEN.lock().unwrap_or_else(|e| e.into_inner()).insert(id, class);
                    }));
                    None
                }
            };
            drop(old);
            classes.old_gen_drawn(class);
            (None, class)
        }
    }
}

/// Whether direct mesh dispatches are split (segments of index programs
/// and draws, `crate::draw`): never; only the title's indirect executions are.
pub(crate) const DIRECT_SPLIT: bool = false;

/// A direct mesh dispatch through `p`: always drawn as its mesh program
/// (only the title's indirect executions are split), and its class kept on
/// the mesh path while such dispatches of it are drawn ([`Classes`]).
pub(crate) fn direct(p: &std::sync::Arc<crate::pipeline::host::HostPipeline>) {
    let mut classes = CLASSES.lock().unwrap_or_else(|e| e.into_inner());
    if let (_, Some(class)) = see(p, &mut classes) {
        classes.direct_drawn(class);
    }
}

/// How an indirect mesh execution through `p` is drawn: its split, when the
/// split is made and its class is drawn split this frame; else None (the
/// mesh pipeline).
pub(crate) fn indirect(p: &std::sync::Arc<crate::pipeline::host::HostPipeline>) -> Option<&SplitHost> {
    let mut classes = CLASSES.lock().unwrap_or_else(|e| e.into_inner());
    match see(p, &mut classes) {
        (Some(split), _) if classes.split(split.class) => Some(split),
        (Some(_), _) => None,
        (None, class) => {
            if p.mesh_split.is_some() {
                EI[6].fetch_add(1, Relaxed);
                if let Some(class) = class {
                    classes.unsplit_drawn(class);
                }
            }
            None
        }
    }
}

/// `LARP_MESH_EI_DUMP=<folder>` (a diagnostic): the records of the first
/// [`EI_DUMP_CALLS`] title indirect mesh executions, one of each (program,
/// stride, records asked for), copied on the card where the execution reads
/// them, and written to `<folder>/ei-dump.csv` once the card is surely past
/// them, with what the split of each makes of them.
struct EiDump {
    dir: std::path::PathBuf,
    buffer: ID3D12Resource,
    mapped: *const u8,
    used: u64,
    seen: std::collections::HashSet<(String, u32, u32)>,
    /// Calls copied and not yet written: (frame, line head, bytes at, args length, count at).
    pending: Vec<(u64, String, u64, u64, Option<u64>)>,
    calls: usize,
}

// SAFETY: the readback buffer is free-threaded and its mapping is only read
// under the lock.
unsafe impl Send for EiDump {}

/// Calls the dump keeps.
pub(crate) const EI_DUMP_CALLS: usize = 64;
const EI_DUMP_BYTES: u64 = 8 << 20;
/// Frames after its copy a call's bytes are read.
const EI_DUMP_LAG: u64 = 300;

static EI_DUMP: std::sync::LazyLock<Option<std::sync::Mutex<EiDump>>> = std::sync::LazyLock::new(|| {
    let dir = std::path::PathBuf::from(std::env::var_os("LARP_MESH_EI_DUMP")?);
    let device = &crate::host::host()?.device;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: EI_DUMP_BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    let mut mapped = std::ptr::null_mut();
    // SAFETY: a plain readback buffer, mapped once for the run.
    unsafe {
        if let Err(e) = device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut buffer) {
            tracing::warn!(error = %e, "mesh split: no indirect dump buffer");
            return None;
        }
        let buffer = buffer?;
        buffer.Map(0, None, Some(&mut mapped)).ok()?;
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(
            dir.join("ei-dump.csv"),
            "n,frame,ms,class,stride,max,count_buffer,count,max_prims,records\n",
        );
        tracing::info!(dir = %dir.display(), "mesh split: dumping the first {EI_DUMP_CALLS} title indirect mesh executions");
        Some(std::sync::Mutex::new(EiDump {
            dir,
            buffer,
            mapped: mapped.cast_const().cast(),
            used: 0,
            seen: Default::default(),
            pending: Vec::new(),
            calls: 0,
        }))
    }
});

/// [`EiDump`]: copies a title indirect mesh execution's records (`args`,
/// `stride` × `max` bytes) and count (`count`) where the execution reads
/// them, before it, on `list`.
pub(crate) fn ei_dump(
    list: &crate::host::HostList,
    p: &crate::pipeline::host::HostPipeline,
    (stride, max): (u32, u32),
    args: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
) {
    let Some(dump) = EI_DUMP.as_ref() else { return };
    let frame = CLASSES.lock().unwrap_or_else(|e| e.into_inner()).frame;
    let mut d = dump.lock().unwrap_or_else(|e| e.into_inner());
    let Some(stage) = p.stages.first() else { return };
    let hash = stage.shader.hash.to_string();
    if d.calls >= EI_DUMP_CALLS || !d.seen.insert((hash.clone(), stride, max)) {
        return;
    }
    let len = u64::from(stride) * u64::from(max.max(1));
    let at = d.used;
    let count_at = count.map(|_| (at + len).next_multiple_of(4));
    let end = count_at.map_or(at + len, |c| c + 4).next_multiple_of(16);
    if end > EI_DUMP_BYTES {
        return;
    }
    d.used = end;
    d.calls += 1;
    let split = p.mesh_split.as_deref().and_then(|l| l.ready());
    let class = split.map(|s| s.class).or_else(|| p.mesh_split.as_deref().and_then(|l| l.known_class()));
    let head = format!(
        "{},{frame},{hash},{},{stride},{max},{}",
        d.calls,
        class.map_or_else(String::new, |c| format!("{c:016x}")),
        u8::from(count.is_some()),
    );
    let max_prims = split.map_or(0, |s| s.max_prims);
    d.pending.push((frame, format!("{head}|{max_prims}"), at, len, count_at));
    crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    // SAFETY: an open list; both buffers outlive it (the dump's for the run,
    // the title's host copy is kept by the list).
    unsafe {
        list.list.CopyBufferRegion(&d.buffer, at, args.0, args.1, len);
        if let (Some((buffer, offset)), Some(count_at)) = (count, count_at) {
            list.list.CopyBufferRegion(&d.buffer, count_at, buffer, offset, 4);
        }
    }
    crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
    list.note_gpu_work();
}

/// Writes the dumped calls the card is surely past (at each present).
fn ei_dump_write(frame: u64) {
    let Some(dump) = EI_DUMP.as_ref() else { return };
    let mut d = dump.lock().unwrap_or_else(|e| e.into_inner());
    let (ready, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut d.pending).into_iter().partition(|c| c.0 + EI_DUMP_LAG <= frame);
    d.pending = waiting;
    if ready.is_empty() {
        return;
    }
    let mut out = String::new();
    for (_, head, at, len, count_at) in ready {
        let (head, max_prims) = head.split_once('|').unwrap_or((&head, "0"));
        // SAFETY: inside the mapped readback buffer, written by the card
        // [`EI_DUMP_LAG`] frames ago.
        let bytes = unsafe { std::slice::from_raw_parts(d.mapped.add(at as usize), len as usize) };
        let count = count_at.map(|c| {
            // SAFETY: as above.
            let w = unsafe { std::slice::from_raw_parts(d.mapped.add(c as usize), 4) };
            u32::from_le_bytes([w[0], w[1], w[2], w[3]])
        });
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        out.push_str(&format!("{head},{},{max_prims},{hex}\n", count.map_or_else(String::new, |c| c.to_string())));
    }
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(d.dir.join("ei-dump.csv")) {
        let _ = f.write_all(out.as_bytes());
    }
}

/// A direct dispatch drew a class not seen so drawn before (for the log).
static DIRECT_NEW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The title's indirect mesh executions: calls, records asked for (sum,
/// least, most), calls with a count buffer, calls drawn split, calls whose
/// pipeline's split was not made yet.
pub(crate) static EI: [AtomicU64; 7] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(u64::MAX),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// An indirect mesh execution of `max` records (`counted`: with a count
/// buffer), drawn split or not.
pub(crate) fn ei_seen(max: u32, counted: bool, split: bool) {
    EI[0].fetch_add(1, Relaxed);
    EI[1].fetch_add(u64::from(max), Relaxed);
    EI[2].fetch_min(u64::from(max), Relaxed);
    EI[3].fetch_max(u64::from(max), Relaxed);
    if counted {
        EI[4].fetch_add(1, Relaxed);
    }
    if split {
        EI[5].fetch_add(1, Relaxed);
    }
}

/// At each present (`crate::host`): the next frame's decision of the
/// classes ([`Classes::frame`]), and every 10 s the line a warm-up waits
/// on (`pending_split=0`, `pending_upgrade=0`).
pub(crate) fn frame() {
    if !crate::perf_flags::mesh_as_vs() {
        return;
    }
    let refused: Vec<u64> = MESH_ONLY.read().unwrap_or_else(|e| e.into_inner()).clone();
    let mut classes = CLASSES.lock().unwrap_or_else(|e| e.into_inner());
    classes.frame(&refused);
    let now = classes.frame;
    drop(classes);
    ei_dump_write(now);
    static SAID: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.is_some_and(|at| at.elapsed() < std::time::Duration::from_secs(10)) {
        return;
    }
    *said = Some(std::time::Instant::now());
    let classes = CLASSES.lock().unwrap_or_else(|e| e.into_inner());
    let old_now = classes.old_gen_classes();
    let (held, mixed) = (classes.held(), classes.mixed);
    let direct = classes.direct_classes();
    drop(classes);
    tracing::info!(
        "mesh_split: drawn_mesh={} new_gen={} old_gen={} split_made={} split_refused={} ms_classes={} \
         refused_classes={} held={} pending_split={} pending_upgrade={} mixed_frames={} kept={} found={} \
         split_pso={} split_pso_refused={} refused_at={} ei_calls={} ei_split={} ei_unmade={} ei_counted={} \
         ei_records={}/{}/{} ei_held_by_direct={}",
        SEEN[0].load(Relaxed) + SEEN[1].load(Relaxed),
        SEEN[0].load(Relaxed),
        SEEN[1].load(Relaxed),
        SEEN[2].load(Relaxed),
        SEEN[3].load(Relaxed),
        old_now,
        refused.len(),
        held,
        PENDING.load(Relaxed),
        old_now,
        mixed,
        KEPT.load(Relaxed),
        FOUND.load(Relaxed),
        MADE[0].load(Relaxed),
        MADE[1].load(Relaxed),
        REFUSAL_STEPS
            .iter()
            .zip(&REFUSED_AT)
            .map(|(step, n)| format!("{}:{}", step.replace(' ', "_"), n.load(Relaxed)))
            .collect::<Vec<_>>()
            .join(","),
        EI[0].load(Relaxed),
        EI[5].load(Relaxed),
        EI[6].load(Relaxed),
        EI[4].load(Relaxed),
        if EI[0].load(Relaxed) == 0 { 0 } else { EI[2].load(Relaxed) },
        EI[1].load(Relaxed).checked_div(EI[0].load(Relaxed)).unwrap_or(0),
        EI[3].load(Relaxed),
        direct.len(),
    );
    if DIRECT_NEW.swap(false, Relaxed) {
        let members = MEMBERS.lock().unwrap_or_else(|e| e.into_inner());
        let named: Vec<String> = direct
            .iter()
            .map(|c| format!("{c:016x}:{}", members.get(c).map(|m| m.join("+")).unwrap_or_default()))
            .collect();
        tracing::info!("mesh as vs: classes held on the mesh path by direct dispatches: {}", named.join(","));
    }
}

/// Split dispatches a segment holds at most before it is recorded.
pub(crate) const SEGMENT_DRAWS: usize = 1024;
/// Index bytes a segment holds at most before it is recorded.
pub(crate) const SEGMENT_BYTES: u64 = 64 << 20;

/// What a split mesh dispatch does with the open segment
/// ([`boundary`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Boundary {
    /// Joins the segment.
    Defer,
    /// The segment is recorded first, then the dispatch opens a new one.
    FlushThenDefer,
    /// The segment is recorded first, then the dispatch is recorded alone
    /// (a segment of one).
    Alone,
}

/// What [`boundary`] looks at for a split mesh dispatch.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DrawFacts {
    /// The open segment is another host list's (a cut list's).
    pub(crate) other_list: bool,
    /// The descriptor heaps change at this dispatch: the segment's tables
    /// are the heaps the list has now.
    pub(crate) heaps_change: bool,
    /// Work of the layer's own left the list with state of its own.
    pub(crate) pass_state_left: bool,
    /// A query is open: its draws stay where the title put them.
    pub(crate) queries_open: bool,
    /// A stage of the split's graphics pipeline can store to memory: the
    /// index programs of the dispatches after it, recorded ahead of it,
    /// would not see its writes.
    pub(crate) stores: bool,
    /// Diagnostics, which note each draw where it is recorded.
    pub(crate) diagnostics: bool,
    pub(crate) segment_draws: usize,
    pub(crate) segment_bytes: u64,
    /// The dispatch's own index bytes.
    pub(crate) bytes: u64,
}

/// The segment rule: a split mesh dispatch joins the open segment unless
/// something between the segment's dispatches and it, or it itself, makes
/// recording its index program ahead of the dispatches before it (or theirs
/// ahead of their draws) change what the card does. Everything that is not
/// a split mesh dispatch (barriers, copies, clears, resolves, dispatches,
/// other draws, indirect executions, state setters, the list's close or
/// cut) records the segment first ([`crate::draw::State::flush_batch`]).
pub(crate) fn boundary(f: DrawFacts) -> Boundary {
    if f.queries_open || f.stores || f.diagnostics {
        return Boundary::Alone;
    }
    let full = f.segment_draws >= SEGMENT_DRAWS || f.segment_bytes.saturating_add(f.bytes) > SEGMENT_BYTES;
    if f.segment_draws > 0 && (f.other_list || f.heaps_change || f.pass_state_left || full) {
        return Boundary::FlushThenDefer;
    }
    Boundary::Defer
}

/// A root argument a split dispatch's graphics bind point had, kept for
/// its draw (and, for the mesh program's parameters, its index program).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Saved {
    Unknown,
    /// Words `start..start + len` of the segment's words.
    Constants { start: u32, len: u32 },
    Srv(u64),
    Cbv(u64),
    Uav(u64),
    Table(u64),
}

/// One split mesh dispatch of a segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Entry {
    /// Identities (addresses) of its split's objects, to set each only when
    /// it changes.
    pub(crate) gfx_root: usize,
    pub(crate) gfx: usize,
    pub(crate) cs_root: usize,
    pub(crate) cs: usize,
    pub(crate) mirrored: u32,
    pub(crate) out_param: u32,
    pub(crate) x: u32,
    pub(crate) count: u32,
    /// Its index place: bytes from the segment's place's start.
    pub(crate) at: u64,
    /// Its arguments: the segment's saved `args`.
    pub(crate) args: std::ops::Range<usize>,
    /// Its split's batched index program (root signature and pipeline
    /// identities), when there is one ([`Segment::batched`]).
    pub(crate) batched: Option<[usize; 2]>,
    /// The root parameter of the mesh program's user data.
    pub(crate) user_param: Option<u32>,
}

/// Groups one batched index dispatch takes at most (D3D12's limit).
pub(crate) const BATCH_GROUPS: u32 = 65_535;
/// Dispatches one batched index dispatch takes at most.
pub(crate) const BATCH_DRAWS: usize = 1024;

/// Split mesh dispatches whose index programs are recorded together,
/// behind one barrier, before their draws.
#[derive(Debug, Default)]
pub(crate) struct Segment {
    pub(crate) list_id: u64,
    pub(crate) entries: Vec<Entry>,
    pub(crate) saved: Vec<Saved>,
    pub(crate) words: Vec<u32>,
    /// Index bytes of its places, each a multiple of 256.
    pub(crate) bytes: u64,
}

/// One call of a segment's recording ([`Segment::plan`]); `e` is the entry
/// whose objects or arguments it sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cmd {
    ComputeRoot(usize),
    ComputePipeline(usize),
    ComputeArg { e: usize, param: u32, arg: Saved },
    /// The entry's index place as its root UAV `param`.
    ComputeOut { e: usize, param: u32, at: u64 },
    Dispatch { x: u32 },
    /// The batched index program of entry `e` and its root signature.
    BatchRoot(usize),
    BatchPipeline(usize),
    /// Entries `first..first + count` drawn by one batched index dispatch of
    /// `groups` groups: their draw table and user words (`words` of the
    /// segment's table memory from `at`), set with the index place, before
    /// the [`Cmd::Dispatch`] that follows. The batched root signature is the
    /// per-dispatch one plus, after its index place's UAV `out`, the batch
    /// constants (`out + 1`) and the table's two views (`out + 2`, `out + 3`).
    Batch { first: usize, count: usize, groups: u32, at: usize, words: usize },
    /// From the index programs' writes to the index fetch.
    Barrier,
    /// The segment's place as the index buffer, 32-bit indices, triangle list.
    Indices { bytes: u64 },
    GraphicsRoot(usize),
    GraphicsPipeline(usize),
    GraphicsArg { e: usize, param: u32, arg: Saved },
    Draw { count: u32, start: u32 },
}

impl Segment {
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.list_id = 0;
        self.entries.clear();
        self.saved.clear();
        self.words.clear();
        self.bytes = 0;
    }

    /// Adds a dispatch whose arguments are `args` (each the kind, value
    /// and words as `crate::draw`'s `Sent` has them; `None` not known).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push<'a>(
        &mut self,
        list_id: u64,
        ids: [usize; 4],
        (mirrored, out_param): (u32, u32),
        (x, count, bytes): (u32, u32, u64),
        args: impl Iterator<Item = Option<Mirror<'a>>>,
    ) {
        self.list_id = list_id;
        let start = self.saved.len();
        for a in args {
            let saved = match a {
                None => Saved::Unknown,
                Some(Mirror::Constants(w)) => {
                    let at = self.words.len() as u32;
                    self.words.extend_from_slice(w);
                    Saved::Constants { start: at, len: w.len() as u32 }
                }
                Some(Mirror::Srv(v)) => Saved::Srv(v),
                Some(Mirror::Cbv(v)) => Saved::Cbv(v),
                Some(Mirror::Uav(v)) => Saved::Uav(v),
                Some(Mirror::Table(v)) => Saved::Table(v),
            };
            self.saved.push(saved);
        }
        let [gfx_root, gfx, cs_root, cs] = ids;
        self.entries.push(Entry {
            gfx_root,
            gfx,
            cs_root,
            cs,
            mirrored,
            out_param,
            x,
            count,
            at: self.bytes,
            args: start..self.saved.len(),
            batched: None,
            user_param: None,
        });
        self.bytes += bytes;
    }

    /// Gives the last entry its split's batched index program (`ids`: root
    /// signature and pipeline) and the root parameter of its user data.
    pub(crate) fn batched(&mut self, ids: [usize; 2], user_param: Option<u32>) {
        if let Some(e) = self.entries.last_mut() {
            e.batched = Some(ids);
            e.user_param = user_param;
        }
    }

    /// The user words of entry `e` (none when it has no user data).
    fn user_words(&self, e: &Entry) -> &[u32] {
        match e.user_param.and_then(|p| self.saved[e.args.clone()].get(p as usize).copied()) {
            Some(arg) => self.words(arg),
            None => &[],
        }
    }

    /// The draw table of entries `first..first + count` for their batched
    /// index dispatch, into `out`: `group_start[count]`, `index_base[count]`,
    /// `user_base[count]`, then the user words of each (`user_base` counts
    /// dwords from the user words' start).
    pub(crate) fn batch_table(&self, first: usize, count: usize, out: &mut Vec<u32>) {
        let run = &self.entries[first..first + count];
        let mut group = 0;
        for e in run {
            out.push(group);
            group += e.x;
        }
        out.extend(run.iter().map(|e| (e.at / 4) as u32));
        let mut user = 0;
        for e in run {
            out.push(user);
            user += self.user_words(e).len() as u32;
        }
        for e in run {
            out.extend_from_slice(self.user_words(e));
        }
    }

    /// The words of a saved argument (empty for others).
    pub(crate) fn words(&self, arg: Saved) -> &[u32] {
        match arg {
            Saved::Constants { start, len } => &self.words[start as usize..(start + len) as usize],
            _ => &[],
        }
    }

    /// How entry `b` differs from entry `a` ([`Pair`]).
    pub(crate) fn pair(&self, a: &Entry, b: &Entry) -> Pair {
        if (a.cs_root, a.cs) != (b.cs_root, b.cs) {
            return Pair::Program;
        }
        let (x, y) = (&self.saved[a.args.clone()], &self.saved[b.args.clone()]);
        let mut user = false;
        for i in 0..b.mirrored as usize {
            let (p, q) = (x.get(i).copied().unwrap_or(Saved::Unknown), y.get(i).copied().unwrap_or(Saved::Unknown));
            if self.same(p, q) {
                continue;
            }
            match (p, q) {
                (Saved::Constants { .. }, Saved::Constants { .. }) => user = true,
                _ => return Pair::Views,
            }
        }
        if user { Pair::UserData } else { Pair::Same }
    }

    /// Counts the segment's consecutive dispatches by [`Pair`] ([`PAIRS`]).
    pub(crate) fn count_pairs(&self) {
        for w in self.entries.windows(2) {
            PAIRS[self.pair(&w[0], &w[1]) as usize].fetch_add(1, Relaxed);
        }
    }

    fn same(&self, a: Saved, b: Saved) -> bool {
        match (a, b) {
            (Saved::Constants { .. }, Saved::Constants { .. }) => self.words(a) == self.words(b),
            _ => a == b,
        }
    }

    /// The segment's recording: every index program in the title's order
    /// (each root signature and pipeline set where it changes, the mesh
    /// program's arguments of each dispatch, its place), one barrier, the
    /// index buffer, then every draw in the title's order (root signature
    /// and pipeline where they change; all known arguments at the first
    /// draw and after a root signature change, else those that differ from
    /// the draw before).
    #[cfg(test)]
    pub(crate) fn plan(&self) -> Vec<Cmd> {
        self.plan_with(false)
    }

    /// [`Self::plan`], with runs of consecutive dispatches through the same
    /// batched index program whose mirrored arguments differ in user data
    /// alone ([`Pair::Same`], [`Pair::UserData`]) drawn by one batched index
    /// dispatch when `batch` ([`Cmd::Batch`]; a run of one stays per
    /// dispatch). The draws are recorded as by [`Self::plan`].
    pub(crate) fn plan_with(&self, batch: bool) -> Vec<Cmd> {
        let mut out = Vec::with_capacity(self.entries.len() * 6 + 2);
        let (mut root, mut pso) = (usize::MAX, usize::MAX);
        let (mut i, mut words) = (0, 0);
        let n = self.entries.len();
        while i < n {
            let e = &self.entries[i];
            if batch && let Some([b_root, b_cs]) = e.batched {
                let (mut j, mut groups) = (i + 1, e.x);
                while j < n
                    && j - i < BATCH_DRAWS
                    && self.entries[j].batched == e.batched
                    && matches!(self.pair(&self.entries[j - 1], &self.entries[j]), Pair::Same | Pair::UserData)
                    && groups + self.entries[j].x <= BATCH_GROUPS
                {
                    groups += self.entries[j].x;
                    j += 1;
                }
                if j - i >= 2 {
                    if b_root != root {
                        out.push(Cmd::BatchRoot(i));
                        root = b_root;
                    }
                    if b_cs != pso {
                        out.push(Cmd::BatchPipeline(i));
                        pso = b_cs;
                    }
                    for (param, &arg) in self.saved[e.args.clone()].iter().enumerate().take(e.mirrored as usize) {
                        if arg != Saved::Unknown {
                            out.push(Cmd::ComputeArg { e: i, param: param as u32, arg });
                        }
                    }
                    let count = j - i;
                    let len = 3 * count + self.entries[i..j].iter().map(|e| self.user_words(e).len()).sum::<usize>();
                    out.push(Cmd::Batch { first: i, count, groups, at: words, words: len });
                    words += len;
                    out.push(Cmd::Dispatch { x: groups });
                    i = j;
                    continue;
                }
            }
            if e.cs_root != root {
                out.push(Cmd::ComputeRoot(i));
                root = e.cs_root;
            }
            if e.cs != pso {
                out.push(Cmd::ComputePipeline(i));
                pso = e.cs;
            }
            for (param, &arg) in self.saved[e.args.clone()].iter().enumerate().take(e.mirrored as usize) {
                if arg != Saved::Unknown {
                    out.push(Cmd::ComputeArg { e: i, param: param as u32, arg });
                }
            }
            out.push(Cmd::ComputeOut { e: i, param: e.out_param, at: e.at });
            out.push(Cmd::Dispatch { x: e.x });
            i += 1;
        }
        if self.entries.is_empty() {
            return out;
        }
        out.push(Cmd::Barrier);
        out.push(Cmd::Indices { bytes: self.bytes });
        let (mut root, mut pso) = (usize::MAX, usize::MAX);
        let mut before: Option<&Entry> = None;
        for (i, e) in self.entries.iter().enumerate() {
            let new_root = e.gfx_root != root;
            if new_root {
                out.push(Cmd::GraphicsRoot(i));
                root = e.gfx_root;
            }
            if e.gfx != pso {
                out.push(Cmd::GraphicsPipeline(i));
                pso = e.gfx;
            }
            let prev = before.filter(|_| !new_root).map(|b| &self.saved[b.args.clone()]);
            for (param, &arg) in self.saved[e.args.clone()].iter().enumerate() {
                if arg == Saved::Unknown {
                    continue;
                }
                if let Some(prev) = prev
                    && prev.get(param).is_some_and(|&p| self.same(p, arg))
                {
                    continue;
                }
                out.push(Cmd::GraphicsArg { e: i, param: param as u32, arg });
            }
            out.push(Cmd::Draw { count: e.count, start: (e.at / 4) as u32 });
            before = Some(e);
        }
        out
    }
}

/// Sets the saved argument `arg` of `segment` at root parameter `param` of
/// the compute or graphics bind point of `l`.
///
/// # Safety
/// An open list whose root signature at that bind point has `param` of the
/// argument's kind; a view's address or a table's handle that is live.
pub(crate) unsafe fn set_arg(l: &ID3D12GraphicsCommandList, segment: &Segment, compute: bool, param: u32, arg: Saved) {
    // SAFETY: the caller's.
    unsafe {
        match (arg, compute) {
            (Saved::Unknown, _) => {}
            (Saved::Constants { .. }, _) => {
                let w = segment.words(arg);
                if compute {
                    l.SetComputeRoot32BitConstants(param, w.len() as u32, w.as_ptr().cast(), 0);
                } else {
                    l.SetGraphicsRoot32BitConstants(param, w.len() as u32, w.as_ptr().cast(), 0);
                }
            }
            (Saved::Srv(v), true) => l.SetComputeRootShaderResourceView(param, v),
            (Saved::Srv(v), false) => l.SetGraphicsRootShaderResourceView(param, v),
            (Saved::Cbv(v), true) => l.SetComputeRootConstantBufferView(param, v),
            (Saved::Cbv(v), false) => l.SetGraphicsRootConstantBufferView(param, v),
            (Saved::Uav(v), true) => l.SetComputeRootUnorderedAccessView(param, v),
            (Saved::Uav(v), false) => l.SetGraphicsRootUnorderedAccessView(param, v),
            (Saved::Table(v), true) => l.SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: v }),
            (Saved::Table(v), false) => l.SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: v }),
        }
    }
}

/// The objects of a segment entry's split.
pub(crate) struct Objects<'a> {
    pub(crate) cs_root: &'a ID3D12RootSignature,
    pub(crate) cs: &'a ID3D12PipelineState,
    pub(crate) gfx_root: &'a ID3D12RootSignature,
    pub(crate) gfx: &'a ID3D12PipelineState,
    /// The batched index program's root signature and pipeline.
    pub(crate) batched: Option<(&'a ID3D12RootSignature, &'a ID3D12PipelineState)>,
}

/// The words of table memory a plan's batched dispatches take.
pub(crate) fn table_words(plan: &[Cmd]) -> usize {
    plan.iter().map(|c| if let Cmd::Batch { words, .. } = c { *words } else { 0 }).sum()
}

/// Records `segment` into `l` by `plan` ([`Segment::plan_with`]): entry
/// `e`'s objects are `objects(e)`, the segment's index place starts at
/// `base`, the batched dispatches' tables go to `table` (upload memory of
/// [`table_words`] words: its GPU address and where the CPU writes it), and
/// `barrier` records the barrier from the index programs' writes to the
/// index fetch.
///
/// # Safety
/// An open direct list; live objects whose root signatures fit the saved
/// arguments; `base` a place of the segment's bytes the list owns; `table`
/// mapped memory of the plan's words that lives until the list has run.
pub(crate) unsafe fn execute<'a>(
    l: &ID3D12GraphicsCommandList,
    segment: &Segment,
    plan: &[Cmd],
    objects: impl Fn(usize) -> Objects<'a>,
    base: u64,
    table: Option<(u64, *mut u32)>,
    mut barrier: impl FnMut(),
) {
    let mut words = Vec::new();
    for &cmd in plan {
        // SAFETY: the caller's.
        unsafe {
            match cmd {
                Cmd::ComputeRoot(e) => l.SetComputeRootSignature(objects(e).cs_root),
                Cmd::ComputePipeline(e) => l.SetPipelineState(objects(e).cs),
                Cmd::BatchRoot(e) => l.SetComputeRootSignature(objects(e).batched.expect("a batched program").0),
                Cmd::BatchPipeline(e) => l.SetPipelineState(objects(e).batched.expect("a batched program").1),
                Cmd::ComputeArg { param, arg, .. } => set_arg(l, segment, true, param, arg),
                Cmd::ComputeOut { param, at, .. } => l.SetComputeRootUnorderedAccessView(param, base + at),
                Cmd::Batch { first, count, groups, at, words: len } => {
                    let (gpu, cpu) = table.expect("table memory for a batched dispatch");
                    words.clear();
                    segment.batch_table(first, count, &mut words);
                    debug_assert_eq!(words.len(), len);
                    std::ptr::copy_nonoverlapping(words.as_ptr(), cpu.add(at), words.len());
                    let t0 = gpu + at as u64 * 4;
                    let out = segment.entries[first].out_param;
                    l.SetComputeRootUnorderedAccessView(out, base);
                    let consts = [count as u32, groups];
                    l.SetComputeRoot32BitConstants(out + 1, 2, consts.as_ptr().cast(), 0);
                    l.SetComputeRootShaderResourceView(out + 2, t0);
                    l.SetComputeRootShaderResourceView(out + 3, t0 + 3 * count as u64 * 4);
                }
                Cmd::Dispatch { x } => l.Dispatch(x, 1, 1),
                Cmd::Barrier => barrier(),
                Cmd::Indices { bytes } => {
                    l.IASetIndexBuffer(Some(&index_view(base, (bytes / 4) as u32)));
                    l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                }
                Cmd::GraphicsRoot(e) => l.SetGraphicsRootSignature(objects(e).gfx_root),
                Cmd::GraphicsPipeline(e) => l.SetPipelineState(objects(e).gfx),
                Cmd::GraphicsArg { param, arg, .. } => set_arg(l, segment, false, param, arg),
                Cmd::Draw { count, start } => l.DrawIndexedInstanced(count, 1, start, 0, 0),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_split_plan_sizes_one_row_of_groups() {
        assert_eq!(plan([1, 1, 1], 128), Ok((384, 1536)));
        assert_eq!(plan([3, 1, 1], 1), Ok((9, 256)));
        assert_eq!(plan([0, 1, 1], 128), Ok((0, 0)));
        assert_eq!(plan([65_535, 1, 1], 128), Ok((65_535 * 384, (65_535u64 * 384 * 4).next_multiple_of(256))));
    }

    #[test]
    fn mesh_split_plan_refuses_rows_and_overflow() {
        assert_eq!(plan([4, 2, 1], 128), Err(Fallback::Rows));
        assert_eq!(plan([4, 1, 3], 128), Err(Fallback::Rows));
        assert_eq!(plan([u32::MAX, 1, 1], 128), Err(Fallback::TooMany));
    }

    #[test]
    fn mesh_split_visibility_moves_mesh_to_vertex_only() {
        assert_eq!(vertex_visibility(D3D12_SHADER_VISIBILITY_MESH.0), D3D12_SHADER_VISIBILITY_VERTEX.0);
        assert_eq!(vertex_visibility(D3D12_SHADER_VISIBILITY_PIXEL.0), D3D12_SHADER_VISIBILITY_PIXEL.0);
        assert_eq!(vertex_visibility(D3D12_SHADER_VISIBILITY_ALL.0), D3D12_SHADER_VISIBILITY_ALL.0);
    }

    #[test]
    fn mesh_split_null_blend_writes_no_target() {
        let mut b = D3D12_BLEND_DESC::default();
        for rt in &mut b.RenderTarget {
            rt.RenderTargetWriteMask = 0xf;
            rt.BlendEnable = true.into();
        }
        let n = null_blend(b);
        assert!(n.RenderTarget.iter().all(|rt| rt.RenderTargetWriteMask == 0));
        assert!(n.RenderTarget.iter().all(|rt| rt.BlendEnable.as_bool()));
    }

    fn facts() -> DrawFacts {
        DrawFacts { bytes: 1536, ..Default::default() }
    }

    #[test]
    fn mesh_split_segment_opens_and_joins_by_default() {
        assert_eq!(boundary(facts()), Boundary::Defer);
        let open = DrawFacts { segment_draws: 5, segment_bytes: 5 * 1536, ..facts() };
        assert_eq!(boundary(open), Boundary::Defer);
    }

    #[test]
    fn mesh_split_segment_closes_before_heaps_list_pass_state_and_when_full() {
        let open = DrawFacts { segment_draws: 3, segment_bytes: 4608, ..facts() };
        for f in [
            DrawFacts { heaps_change: true, ..open },
            DrawFacts { other_list: true, ..open },
            DrawFacts { pass_state_left: true, ..open },
            DrawFacts { segment_draws: SEGMENT_DRAWS, ..open },
            DrawFacts { segment_bytes: SEGMENT_BYTES - 1535, ..open },
        ] {
            assert_eq!(boundary(f), Boundary::FlushThenDefer, "{f:?}");
        }
        assert_eq!(boundary(DrawFacts { segment_bytes: SEGMENT_BYTES - 1536, ..open }), Boundary::Defer);
        // Nothing open: nothing to close.
        for f in [
            DrawFacts { heaps_change: true, ..facts() },
            DrawFacts { other_list: true, ..facts() },
            DrawFacts { pass_state_left: true, ..facts() },
        ] {
            assert_eq!(boundary(f), Boundary::Defer, "{f:?}");
        }
    }

    #[test]
    fn mesh_split_segment_records_queries_stores_and_diagnostics_alone() {
        for open in [0, 7] {
            let base = DrawFacts { segment_draws: open, segment_bytes: open as u64 * 1536, ..facts() };
            for f in [
                DrawFacts { queries_open: true, ..base },
                DrawFacts { stores: true, ..base },
                DrawFacts { diagnostics: true, ..base },
            ] {
                assert_eq!(boundary(f), Boundary::Alone, "{f:?}");
            }
        }
    }

    const IDS: [usize; 4] = [0x10, 0x20, 0x30, 0x40];

    fn two(second: [usize; 4], second_user: &[u32]) -> Segment {
        let mut s = Segment::default();
        let a = [Some(Mirror::Constants(&[4, 3, 0])), Some(Mirror::Constants(&[1])), Some(Mirror::Uav(0x9000)), None];
        s.push(7, IDS, (1, 1), (2, 18, 256), a.into_iter());
        let b = [Some(Mirror::Constants(second_user)), Some(Mirror::Constants(&[1])), Some(Mirror::Uav(0x9000)), None];
        s.push(7, second, (1, 1), (1, 9, 256), b.into_iter());
        s
    }

    #[test]
    fn mesh_split_segment_plan_is_index_programs_one_barrier_then_draws_in_order() {
        let s = two(IDS, &[4, 3, 2]);
        assert_eq!(s.bytes, 512);
        assert_eq!(s.entries[1].at, 256);
        let c = |start, len| Saved::Constants { start, len };
        assert_eq!(
            s.plan(),
            vec![
                Cmd::ComputeRoot(0),
                Cmd::ComputePipeline(0),
                Cmd::ComputeArg { e: 0, param: 0, arg: c(0, 3) },
                Cmd::ComputeOut { e: 0, param: 1, at: 0 },
                Cmd::Dispatch { x: 2 },
                Cmd::ComputeArg { e: 1, param: 0, arg: c(4, 3) },
                Cmd::ComputeOut { e: 1, param: 1, at: 256 },
                Cmd::Dispatch { x: 1 },
                Cmd::Barrier,
                Cmd::Indices { bytes: 512 },
                Cmd::GraphicsRoot(0),
                Cmd::GraphicsPipeline(0),
                Cmd::GraphicsArg { e: 0, param: 0, arg: c(0, 3) },
                Cmd::GraphicsArg { e: 0, param: 1, arg: c(3, 1) },
                Cmd::GraphicsArg { e: 0, param: 2, arg: Saved::Uav(0x9000) },
                Cmd::Draw { count: 18, start: 0 },
                Cmd::GraphicsArg { e: 1, param: 0, arg: c(4, 3) },
                Cmd::Draw { count: 9, start: 64 },
            ]
        );
    }

    #[test]
    fn mesh_split_segment_plan_sets_everything_again_after_a_root_change() {
        let s = two([0x11, 0x21, 0x31, 0x41], &[4, 3, 0]);
        let plan = s.plan();
        let c = |start, len| Saved::Constants { start, len };
        let after_barrier = &plan[plan.iter().position(|c| *c == Cmd::Barrier).unwrap()..];
        assert_eq!(
            &after_barrier[after_barrier.iter().position(|c| *c == Cmd::Draw { count: 18, start: 0 }).unwrap() + 1..],
            &[
                Cmd::GraphicsRoot(1),
                Cmd::GraphicsPipeline(1),
                Cmd::GraphicsArg { e: 1, param: 0, arg: c(4, 3) },
                Cmd::GraphicsArg { e: 1, param: 1, arg: c(7, 1) },
                Cmd::GraphicsArg { e: 1, param: 2, arg: Saved::Uav(0x9000) },
                Cmd::Draw { count: 9, start: 64 },
            ]
        );
        assert!(plan.contains(&Cmd::ComputeRoot(1)) && plan.contains(&Cmd::ComputePipeline(1)));
    }

    #[test]
    fn mesh_split_segment_plan_changes_only_the_pipeline_and_differing_arguments() {
        let s = two([0x10, 0x21, 0x30, 0x41], &[4, 3, 0]);
        let plan = s.plan();
        let tail = &plan[plan.iter().position(|c| *c == Cmd::Draw { count: 18, start: 0 }).unwrap() + 1..];
        assert_eq!(tail, &[Cmd::GraphicsPipeline(1), Cmd::Draw { count: 9, start: 64 }]);
        assert!(!plan.contains(&Cmd::ComputeRoot(1)));
        assert!(plan.contains(&Cmd::ComputePipeline(1)));
    }

    #[test]
    fn mesh_split_segment_plan_mirrors_only_the_mesh_programs_known_arguments() {
        let mut s = Segment::default();
        let a = [None, Some(Mirror::Srv(0x100)), Some(Mirror::Table(0x200))];
        s.push(1, IDS, (2, 2), (3, 27, 256), a.into_iter());
        let plan = s.plan();
        let compute: Vec<_> = plan.iter().filter(|c| matches!(c, Cmd::ComputeArg { .. })).copied().collect();
        assert_eq!(compute, vec![Cmd::ComputeArg { e: 0, param: 1, arg: Saved::Srv(0x100) }]);
        let graphics: Vec<_> = plan.iter().filter(|c| matches!(c, Cmd::GraphicsArg { .. })).copied().collect();
        assert_eq!(
            graphics,
            vec![
                Cmd::GraphicsArg { e: 0, param: 1, arg: Saved::Srv(0x100) },
                Cmd::GraphicsArg { e: 0, param: 2, arg: Saved::Table(0x200) },
            ]
        );
        assert!(Segment::default().plan().is_empty());
    }

    #[test]
    fn mesh_split_program_once_refused_runs_as_mesh_everywhere() {
        let c = class_of("0123456789abcdef");
        assert_eq!(c, 0x0123_4567_89ab_cdef);
        assert_ne!(class_of("not a hash"), class_of("not a hash either"));
        assert!(!is_mesh_only(c));
        mesh_only(c, "a", "test");
        mesh_only(c, "b", "test again");
        assert!(is_mesh_only(c));
        assert!(!is_mesh_only(c ^ 1));
        let kept = MESH_ONLY.read().unwrap().iter().filter(|&&k| k == c).count();
        assert_eq!(kept, 1);
    }

    #[test]
    fn mesh_split_segment_pairs_tell_user_data_from_views_and_programs() {
        let mut s = Segment::default();
        let push = |s: &mut Segment, ids: [usize; 4], user: &[u32], view: u64| {
            let a = [Some(Mirror::Constants(user)), Some(Mirror::Srv(view)), Some(Mirror::Constants(&[9]))];
            s.push(1, ids, (2, 2), (1, 9, 256), a.into_iter());
        };
        push(&mut s, IDS, &[1, 2], 0x100);
        push(&mut s, IDS, &[1, 2], 0x100);
        push(&mut s, IDS, &[1, 3], 0x100);
        push(&mut s, IDS, &[1, 3], 0x200);
        push(&mut s, [0x10, 0x20, 0x30, 0x41], &[1, 3], 0x200);
        let e = &s.entries;
        assert_eq!(s.pair(&e[0], &e[1]), Pair::Same);
        assert_eq!(s.pair(&e[1], &e[2]), Pair::UserData);
        assert_eq!(s.pair(&e[2], &e[3]), Pair::Views);
        assert_eq!(s.pair(&e[3], &e[4]), Pair::Program);
        // Parameters past the mesh program's (the pixel stage's) do not count.
        let mut t = Segment::default();
        for last in [&[1u32][..], &[2][..]] {
            let a = [Some(Mirror::Constants(&[5])), Some(Mirror::Srv(0x100)), Some(Mirror::Constants(last))];
            t.push(1, IDS, (2, 2), (1, 9, 256), a.into_iter());
        }
        assert_eq!(t.pair(&t.entries[0], &t.entries[1]), Pair::Same);
    }

    const BATCH_IDS: [usize; 2] = [0x50, 0x60];

    fn two_batched(second: [usize; 4], second_user: &[u32]) -> Segment {
        let mut s = two(second, second_user);
        for e in &mut s.entries {
            e.batched = Some(BATCH_IDS);
            e.user_param = Some(0);
        }
        s
    }

    #[test]
    fn mesh_split_batched_plan_takes_one_dispatch_for_a_run_differing_in_user_data() {
        let s = two_batched(IDS, &[4, 3, 2]);
        let c = |start, len| Saved::Constants { start, len };
        let plan = s.plan_with(true);
        let barrier = plan.iter().position(|c| *c == Cmd::Barrier).unwrap();
        assert_eq!(
            &plan[..barrier],
            &[
                Cmd::BatchRoot(0),
                Cmd::BatchPipeline(0),
                Cmd::ComputeArg { e: 0, param: 0, arg: c(0, 3) },
                Cmd::Batch { first: 0, count: 2, groups: 3, at: 0, words: 12 },
                Cmd::Dispatch { x: 3 },
            ]
        );
        // The draws are recorded as without the batch.
        let unbatched = s.plan_with(false);
        assert_eq!(&plan[barrier..], &unbatched[unbatched.iter().position(|c| *c == Cmd::Barrier).unwrap()..]);
        assert_eq!(table_words(&plan), 12);
        let mut table = Vec::new();
        s.batch_table(0, 2, &mut table);
        // group_start, index_base (indices from the place's start), user_base, then the user words.
        assert_eq!(table, vec![0, 2, 0, 64, 0, 3, 4, 3, 0, 4, 3, 2]);
    }

    #[test]
    fn mesh_split_batched_plan_keeps_per_dispatch_where_views_programs_or_limits_differ() {
        let per_dispatch = |s: &Segment| !s.plan_with(true).iter().any(|c| matches!(c, Cmd::Batch { .. }));
        // A root view differs.
        let mut s = Segment::default();
        for view in [0x100, 0x200] {
            let a = [Some(Mirror::Constants(&[4, 3, 0])), Some(Mirror::Srv(view))];
            s.push(1, IDS, (2, 2), (1, 9, 256), a.into_iter());
            s.batched(BATCH_IDS, Some(0));
        }
        assert!(per_dispatch(&s));
        // Another index program.
        assert!(per_dispatch(&two_batched([0x10, 0x20, 0x30, 0x41], &[4, 3, 0])));
        // No batched program.
        assert!(per_dispatch(&two(IDS, &[4, 3, 2])));
        // Past the groups one dispatch takes.
        let mut s = Segment::default();
        for x in [40_000, 30_000] {
            let a = [Some(Mirror::Constants(&[4, 3, 0]))];
            s.push(1, IDS, (1, 1), (x, 9, 256), a.into_iter());
            s.batched(BATCH_IDS, Some(0));
        }
        assert!(per_dispatch(&s));
        // Without table memory nothing batches.
        assert!(!two_batched(IDS, &[4, 3, 2]).plan_with(false).iter().any(|c| matches!(c, Cmd::Batch { .. })));
    }

    #[test]
    fn mesh_split_classes_decide_per_frame_from_old_gen_draws_unknown_old_gen_and_refusals() {
        let mut c = Classes::default();
        c.frame(&[]);
        assert!(c.split(7) && c.split(8));
        // An old translator's pipeline of class 7 drawn mid-frame: the frame
        // keeps its decision (and counts the mix), the next keeps 7 on the mesh path.
        c.old_gen_drawn(Some(7));
        assert!(c.split(7));
        c.frame(&[]);
        assert_eq!(c.mixed, 1);
        assert!(!c.split(7) && c.split(8));
        // Upgraded: no old draw of 7 for OLD_GEN_FRAMES frames frees it.
        for _ in 1..OLD_GEN_FRAMES {
            c.frame(&[]);
            assert!(!c.split(7));
        }
        c.frame(&[]);
        assert!(c.split(7));
        // An old pipeline of a class not yet known holds every class from the next frame.
        c.old_gen_drawn(None);
        c.frame(&[]);
        assert!(!c.split(8) && c.held());
        for _ in 0..=OLD_GEN_FRAMES {
            c.frame(&[]);
        }
        assert!(c.split(8) && !c.held());
        // A refused class stays on the mesh path.
        c.frame(&[8]);
        assert!(!c.split(8) && c.split(9));
        // A pipeline of a split class drawn before its split is made: a mix, counted.
        let before = c.mixed;
        c.unsplit_drawn(9);
        c.frame(&[8]);
        assert_eq!(c.mixed, before + 1);
        // Not counted when the class is on the mesh path anyway.
        c.unsplit_drawn(8);
        c.frame(&[8]);
        assert_eq!(c.mixed, before + 1);
    }

    #[test]
    fn mesh_split_a_direct_dispatch_holds_its_class_on_the_mesh_path() {
        let mut c = Classes::default();
        c.frame(&[]);
        assert!(c.split(7) && c.split(8));
        // A direct dispatch of class 7 mid-frame: the frame keeps its
        // decision (counted as a mix), the next keeps 7 on the mesh path.
        c.direct_drawn(7);
        assert!(c.split(7));
        c.frame(&[]);
        assert_eq!(c.mixed, 1);
        assert!(!c.split(7) && c.split(8));
        assert_eq!(c.direct_classes(), vec![7]);
        // Held while direct dispatches of it go on, counted once kept.
        for _ in 0..OLD_GEN_FRAMES {
            c.direct_drawn(7);
            c.frame(&[]);
            assert!(!c.split(7));
        }
        assert_eq!(c.mixed, 1);
        // Freed OLD_GEN_FRAMES frames after the last one.
        for _ in 1..OLD_GEN_FRAMES {
            c.frame(&[]);
            assert!(!c.split(7));
        }
        c.frame(&[]);
        assert!(c.split(7) && c.direct_classes().is_empty());
    }

    fn records(r: &[[u32; 3]], stride: u32) -> Vec<u8> {
        let mut out = vec![0xeeu8; r.len() * stride as usize];
        for (i, g) in r.iter().enumerate() {
            for (k, w) in g.iter().enumerate() {
                out[i * stride as usize + k * 4..][..4].copy_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn mesh_split_ei_plan_tiles_the_records_in_order() {
        let args = records(&[[3, 1, 1], [0, 1, 1], [2, 1, 1], [5, 0, 1]], 16);
        let plan = ei_plan(&args, 16, 4, None, 10, 1 << 20);
        assert_eq!((plan.split, plan.mesh), (4, 0));
        assert_eq!(plan.dispatches, vec![(0, 3), (360, 0), (360, 2), (600, 0)]);
        assert_eq!(plan.draws, vec![(90, 0), (0, 90), (60, 90), (0, 150)]);
        // Each record's indices follow the one before it, with nothing between.
        for w in plan.dispatches.windows(2).zip(plan.draws.windows(2)) {
            let ((d0, d1), (r0, r1)) = ((w.0[0], w.0[1]), (w.1[0], w.1[1]));
            assert_eq!(d1.0, d0.0 + u64::from(d0.1) * 10 * 12);
            assert_eq!(r1.1, r0.1 + r0.0);
        }
    }

    #[test]
    fn mesh_split_ei_plan_takes_the_count_and_falls_back_whole() {
        let args = records(&[[3, 1, 1], [2, 1, 1], [9, 1, 1]], 12);
        // The count bounds the records; past it nothing is read.
        assert_eq!(ei_plan(&args, 12, 3, Some(2), 10, 1 << 20).split, 2);
        assert_eq!(ei_plan(&args, 12, 3, Some(7), 10, 1 << 20).split, 3);
        assert_eq!(ei_plan(&args, 12, 3, Some(0), 10, 1 << 20), EiPlan { split: 0, mesh: 0, dispatches: vec![], draws: vec![] });
        // A place one group short: the whole execution as mesh dispatches.
        let full = 14 * 10 * 12;
        assert_eq!(ei_plan(&args, 12, 3, None, 10, full).split, 3);
        let short = ei_plan(&args, 12, 3, None, 10, full - 1);
        assert_eq!((short.split, short.mesh, short.dispatches.len()), (0, 3, 0));
        // Rows (y or z past 1): the whole execution as mesh dispatches.
        let rows = records(&[[3, 1, 1], [2, 2, 1]], 12);
        assert_eq!(ei_plan(&rows, 12, 2, None, 10, 1 << 20).mesh, 2);
    }

    #[test]
    fn mesh_split_records_round_trip_and_refuse_damage() {
        let split = SplitRecord::Split(SplitCode { vs: vec![1, 2, 3], cs: vec![4; 9], lanes: 128, max_prims: 124 });
        let refused = SplitRecord::Refused("a wave op".into());
        for r in [&split, &refused] {
            assert_eq!(SplitRecord::decode(&r.encode()).as_ref(), Some(r));
        }
        let bytes = split.encode();
        assert_eq!(SplitRecord::decode(&bytes[..bytes.len() - 1]), None);
        let mut extra = bytes.clone();
        extra.push(0);
        assert_eq!(SplitRecord::decode(&extra), None);
        assert_eq!(SplitRecord::decode(b"VICMSPL0\x01"), None);
    }
}
// ---------------------------------------------------------------------------
// The title's indirect mesh executions, split
// ---------------------------------------------------------------------------

/// Bytes of a split indirect execution's prep output before its records:
/// the records to draw split, the records to draw as mesh dispatches.
pub(crate) const EI_HEAD: u64 = 16;
/// Bytes of one index-program record (its output's root view, then a
/// dispatch's three counts) and of one indexed draw's record.
pub(crate) const EI_DISPATCH_STRIDE: u32 = 20;
pub(crate) const EI_DRAW_STRIDE: u32 = 20;

/// Groups a split indirect execution's index place holds, over all its
/// records (`LARP_MESH_SPLIT_EI_GROUPS`, default 1024): more, and the whole
/// execution is drawn as the title's mesh dispatches.
pub(crate) fn ei_groups() -> u32 {
    static GROUPS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *GROUPS.get_or_init(|| {
        std::env::var("LARP_MESH_SPLIT_EI_GROUPS").ok().and_then(|v| v.trim().parse().ok()).filter(|&g| g > 0).unwrap_or(1024)
    })
}

/// What a split indirect execution's prep program makes of its records:
/// per record drawn split, the index program's record (the index place's
/// byte offset of its indices, its groups) and the indexed draw's (its index
/// count, its first index); and how many records go each way.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EiPlan {
    pub(crate) split: u32,
    pub(crate) mesh: u32,
    /// (byte offset, groups) a record.
    pub(crate) dispatches: Vec<(u64, u32)>,
    /// (index count, first index) a record.
    pub(crate) draws: Vec<(u32, u32)>,
}

/// The prep program's computation ([`EI_PREP`]), on the CPU, for the proof
/// and the tests: `args` the title's records (`stride` bytes each, `max` of
/// them, the first `count` executed when there is a count), `max_prims`
/// triangle slots a group, `place` bytes of index place. Every record's
/// groups are `x` when its `y` and `z` are 1, none when any is 0; a record
/// with other `y`, `z`, or records that need more than `place`, draw the
/// whole execution as its mesh dispatches (`mesh` = the records, `split` 0).
pub(crate) fn ei_plan(args: &[u8], stride: u32, max: u32, count: Option<u32>, max_prims: u32, place: u64) -> EiPlan {
    let n = count.map_or(max, |c| c.min(max));
    let word = |at: usize| args.get(at..at + 4).map_or(0, |w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
    let per_group = u64::from(max_prims) * 12;
    let mut at = 0u64;
    let mut whole = true;
    let mut plan = EiPlan { split: 0, mesh: 0, dispatches: Vec::new(), draws: Vec::new() };
    for i in 0..n as usize {
        let r = i * stride as usize;
        let (x, y, z) = (word(r), word(r + 4), word(r + 8));
        let groups = if x == 0 || y == 0 || z == 0 {
            0
        } else if y == 1 && z == 1 {
            x
        } else {
            whole = false;
            0
        };
        let bytes = u64::from(groups) * per_group;
        if at + bytes > place {
            whole = false;
        }
        plan.dispatches.push((at, groups));
        plan.draws.push((groups.saturating_mul(max_prims).saturating_mul(3), (at / 4) as u32));
        at += bytes;
    }
    if whole {
        plan.split = n;
    } else {
        plan.mesh = n;
        plan.dispatches.clear();
        plan.draws.clear();
    }
    plan
}

/// The prep program: one thread walks the records in order ([`ei_plan`]).
/// `b0`: stride, records asked for, whether there is a count, triangle
/// slots a group, the place's bytes, the place's address (low, high).
/// `t0` the records, `t1` the count, `u0` the output (`EI_HEAD` bytes of
/// counts, then the index program's records, then the draws'), `u1` the
/// run's counts (executions, drawn split, drawn as mesh dispatches).
pub(crate) const EI_PREP: &str = r"
cbuffer C : register(b0) { uint stride; uint maxRecords; uint counted; uint maxPrims; uint place; uint baseLo; uint baseHi; uint pad; };
ByteAddressBuffer records : register(t0);
ByteAddressBuffer countBuf : register(t1);
RWByteAddressBuffer outp : register(u0);
RWByteAddressBuffer stats : register(u1);
[numthreads(1, 1, 1)]
void main() {
    uint n = maxRecords;
    if (counted != 0) { n = min(n, countBuf.Load(0)); }
    uint perGroup = maxPrims * 12;
    uint at = 0;
    bool whole = true;
    uint dispatches = 16;
    uint draws = 16 + maxRecords * 20;
    for (uint i = 0; i < n; ++i) {
        uint3 g = records.Load3(i * stride);
        uint groups = 0;
        if (g.x != 0 && g.y != 0 && g.z != 0) {
            if (g.y == 1 && g.z == 1) { groups = g.x; } else { whole = false; }
        }
        uint room = (place - min(at, place)) / max(perGroup, 1u);
        if (groups > room) { whole = false; }
        uint bytes = whole ? groups * perGroup : 0;
        uint lo = baseLo + at;
        uint hi = baseHi + (lo < baseLo ? 1u : 0u);
        outp.Store(dispatches + i * 20, lo);
        outp.Store(dispatches + i * 20 + 4, hi);
        outp.Store3(dispatches + i * 20 + 8, uint3(groups, 1, 1));
        outp.Store4(draws + i * 20, uint4(groups * maxPrims * 3, 1, at / 4, 0));
        outp.Store(draws + i * 20 + 16, 0);
        at += bytes;
    }
    outp.Store2(0, whole ? uint2(n, 0) : uint2(0, n));
    uint ignored;
    stats.InterlockedAdd(0, 1, ignored);
    stats.InterlockedAdd(whole ? 4 : 8, 1, ignored);
}
";

/// The prep program's root signature and pipeline, and the run's counts
/// (a buffer the CPU reads where it is).
pub(crate) struct EiPrep {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) stats: ID3D12Resource,
    stats_at: *const u32,
}

// SAFETY: D3D12 objects are free-threaded; the counts are only read.
unsafe impl Send for EiPrep {}
// SAFETY: as above.
unsafe impl Sync for EiPrep {}

impl EiPrep {
    /// The run's counts: executions prepared, drawn split, drawn as mesh dispatches.
    pub(crate) fn counts(&self) -> [u32; 3] {
        // SAFETY: three words of the mapped buffer, written by the card.
        unsafe { std::array::from_fn(|i| std::ptr::read_volatile(self.stats_at.add(i))) }
    }
}

/// [`EiPrep`], made once.
pub(crate) fn ei_prep() -> Option<&'static EiPrep> {
    static PREP: std::sync::OnceLock<Option<EiPrep>> = std::sync::OnceLock::new();
    PREP.get_or_init(|| {
        let device = &crate::host::host()?.device;
        match ei_prep_for(device) {
            Ok(p) => Some(p),
            Err(e) => {
                tracing::warn!(error = %e, "mesh split: no prep program: indirect executions stay mesh dispatches");
                None
            }
        }
    })
    .as_ref()
}

/// [`EiPrep`] on `device`.
pub(crate) fn ei_prep_for(device: &ID3D12Device) -> windows::core::Result<EiPrep> {
    use windows::Win32::Graphics::Direct3D::{Fxc::D3DCompile, ID3DBlob};
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call.
    let compiled = unsafe {
        D3DCompile(
            EI_PREP.as_ptr().cast(),
            EI_PREP.len(),
            windows::core::s!("mesh split prep"),
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe { std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize()) };
            tracing::warn!("mesh split: the prep program did not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    let root = crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 8),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )?;
    // SAFETY: the blob's own bytes; a plain buffer on a heap the CPU reads.
    unsafe {
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
            ..Default::default()
        })?;
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut stats: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut stats)?;
        let stats = stats.ok_or_else(windows::core::Error::empty)?;
        let mut at = std::ptr::null_mut();
        stats.Map(0, None, Some(&mut at))?;
        std::ptr::write_bytes(at.cast::<u8>(), 0, 256);
        Ok(EiPrep { root, pso, stats, stats_at: at.cast_const().cast() })
    }
}

/// The command signature of a split's index program run by records of
/// [`EI_DISPATCH_STRIDE`] bytes: its output's root view (`out_param` of
/// `root`), then a dispatch. One a root signature.
pub(crate) fn ei_index_signature(device: &ID3D12Device, root: &ID3D12RootSignature, out_param: u32) -> Option<ID3D12CommandSignature> {
    use windows::core::Interface;
    static MADE: std::sync::Mutex<Vec<(usize, u32, ID3D12CommandSignature)>> = std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let key = root.as_raw() as usize;
    if let Some((_, _, s)) = made.iter().find(|(r, p, _)| *r == key && *p == out_param) {
        return Some(s.clone());
    }
    let args = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                UnorderedAccessView: D3D12_INDIRECT_ARGUMENT_DESC_0_4 { RootParameterIndex: out_param },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() },
    ];
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: EI_DISPATCH_STRIDE,
        NumArgumentDescs: args.len() as u32,
        pArgumentDescs: args.as_ptr(),
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of live arguments for a live root signature.
    if let Err(e) = unsafe { device.CreateCommandSignature(&desc, root, &mut signature) } {
        tracing::warn!(error = %e, "mesh split: no index program command signature");
        return None;
    }
    let signature = signature?;
    made.push((key, out_param, signature.clone()));
    Some(signature)
}

/// The global barriers of a split indirect execution: before the prep
/// program reads the title's records (made ready for the execution by the
/// title's own barrier: chained from there), after it (its records read
/// by the index program's execution and the draw's), after the index
/// program (its indices read by the draw).
pub(crate) fn ei_barrier(list7: &ID3D12GraphicsCommandList7, which: u8) {
    use windows::Win32::Graphics::Direct3D12 as d;
    let (sync, access) = match which {
        0 => (
            [d::D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, d::D3D12_BARRIER_SYNC_COMPUTE_SHADING],
            [d::D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, d::D3D12_BARRIER_ACCESS_SHADER_RESOURCE],
        ),
        1 => (
            [d::D3D12_BARRIER_SYNC_COMPUTE_SHADING, d::D3D12_BARRIER_SYNC_EXECUTE_INDIRECT],
            [d::D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, d::D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT],
        ),
        _ => (
            [d::D3D12_BARRIER_SYNC_COMPUTE_SHADING, d::D3D12_BARRIER_SYNC_INDEX_INPUT],
            [d::D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, d::D3D12_BARRIER_ACCESS_INDEX_BUFFER],
        ),
    };
    let g = D3D12_GLOBAL_BARRIER { SyncBefore: sync[0], SyncAfter: sync[1], AccessBefore: access[0], AccessAfter: access[1] };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &g },
    };
    // SAFETY: one global barrier of a group on the stack.
    unsafe { list7.Barrier(&[group]) };
}
