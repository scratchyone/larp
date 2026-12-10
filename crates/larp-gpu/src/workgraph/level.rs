//! `LARP_FRAMEC_WG=1` (with `LARP_FRAMEC_SCHED=1`; default off): a
//! dependence level of held dispatches (`crate::framec`) recorded as one
//! work graph launch, `DispatchGraph` with one CPU record per dispatch, in
//! place of a `Dispatch` each.
//!
//! Exact by construction:
//! - **The same code.** Each dispatch's node is made from the very
//!   container its pipeline was made of (`larp_wgnode::node_of`: the same
//!   bitcode with only the entry metadata switched to a `lib_6_8`
//!   broadcasting node). Code it cannot rewrite (a replacement's, compiled
//!   by another compiler; quad mask variants; anything after a reload) gets
//!   no node and keeps its dispatches.
//! - **The same bindings.** The node's local root signature is its
//!   pipeline's root signature with the local flag (the heaps directly
//!   indexed move to the graph's global root signature, which has no
//!   parameters); its record of the local root argument table holds the
//!   root arguments the dispatch's bind left (`framec::Node::args`), laid
//!   out as DirectX-Specs Raytracing.md "Shader table memory
//!   initialization" says (constants packed, root views and tables at the
//!   next 8 bytes), which the work graph spec takes over for local root
//!   arguments.
//! - **The same groups.** Broadcasting launch "is generated when input is
//!   present - one grid of thread groups launched per input" with the same
//!   system values (WorkGraphs.md, "Broadcasting launch nodes"); the input
//!   record carries the dispatch's grid (`SV_DispatchGrid`).
//! - **No new ordering, none lost.** A level holds only dispatches with no
//!   hazard between them (`render_graph::sched`), which a list may already
//!   run at once; the level's barriers before and after are recorded by
//!   `framec` as for plain dispatches. "There is no implicit barrier between
//!   `DispatchGraph()` calls (similar to other `Dispatch*()` APIs)", and a
//!   compute barrier after the graph syncs "around the full graph execution
//!   bounds" (WorkGraphs.md, "DispatchGraph").
//!
//! Guarded JIT: a level's *structure* is the sorted list of its nodes'
//! programs. A structure seen [`RECUR`] times is compiled into a state
//! object on a background thread; until then, and whenever anything about a
//! level does not fit (a node without a program node, a grid past the
//! node's maximum, a dispatch in parts, different descriptor heaps), the
//! level is recorded as plain dispatches by `framec`, exactly as without
//! this switch.

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::exec::{self, GraphDesc, Library, LocalRoot, NodeId, ShaderNode};
use crate::framec::{Node, RootArg};
use crate::pipeline::host::HostPipeline;

/// A structure is compiled once seen this many times.
const RECUR: u32 = 2;
/// Levels with fewer dispatches stay plain.
const FEWEST: usize = 2;
/// The most nodes in one graph.
const MOST: usize = 4096;
/// The most structures kept compiled.
const MOST_GRAPHS: usize = 2048;
/// Bytes of a record: the grid.
const RECORD: u32 = larp_wgnode::RECORD_BYTES;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !std::env::var("LARP_FRAMEC_WG").is_ok_and(|v| v == "1") {
            return false;
        }
        let tier = crate::host::host().map(|h| exec::tier(&h.device));
        let on = tier.is_some_and(|t| t != D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED);
        tracing::info!("framec: LARP_FRAMEC_WG=1, work graphs tier {:?}: levels as work graphs {}", tier.map(|t| t.0), if on { "where compiled" } else { "off" });
        on
    })
}

/// A program's node, ready for graphs.
struct Program {
    id: u32,
    /// Its pipeline's name, for the verify line.
    name: Arc<str>,
    /// The `lib_6_8` node library.
    library: Vec<u8>,
    local: ID3D12RootSignature,
    /// Each root parameter's place in a record: (offset, kind, dwords).
    params: Vec<(u32, Param)>,
    /// Bytes of a record's arguments.
    size: u32,
}

// SAFETY: D3D12 root signatures are free-threaded and immutable.
unsafe impl Send for Program {}
// SAFETY: as above.
unsafe impl Sync for Program {}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Param {
    Constants(u32),
    View,
    Table,
}

enum Made<T> {
    Pending,
    Ready(Arc<T>),
    Never,
}

/// A compiled level structure.
struct Graph {
    object: exec::StateObject,
    /// Entry index of node `i` (the `i`-th dispatch in structure order).
    entries: Vec<u32>,
    stride: u32,
    max_grid: [u32; 3],
    backing: Vec<ID3D12Resource>,
    next: std::sync::atomic::AtomicUsize,
    /// The programs, by node.
    programs: Vec<Arc<Program>>,
}

// SAFETY: D3D12 objects are free-threaded; the graph is read-only once made.
unsafe impl Send for Graph {}
// SAFETY: as above.
unsafe impl Sync for Graph {}

#[derive(Default)]
struct Seen {
    count: u32,
    made: Option<Made<Graph>>,
}

#[derive(Default)]
struct State {
    /// By pipeline address; the pipeline is held, so the address stays its.
    programs: HashMap<usize, (Arc<HostPipeline>, Made<Program>)>,
    next_program: u32,
    graphs: HashMap<(Vec<u32>, u8), Seen>,
    jobs: Option<Sender<Job>>,
    stats: Stats,
    /// Programs whose graph result differed from their dispatches'
    /// (`LARP_FRAMEC_WG_VERIFY`): never in a graph again this run.
    blacklist: std::collections::HashSet<u32>,
    verify: VerifyStats,
}

#[derive(Default)]
struct VerifyStats {
    levels: u64,
    dispatches: u64,
    bytes: u64,
    /// Levels left plain: a write that is not a whole-dword span of a host
    /// buffer copy (a texture, say), or too much to copy.
    skipped: u64,
    /// Mismatched dwords by program: its name and count.
    mismatches: HashMap<u32, (Arc<str>, u64)>,
    checked_ranges: u64,
}

// SAFETY: the pipelines held are only read (their programs' containers and
// translations, their root signatures), and D3D12 objects are free-threaded;
// the state is under its lock.
unsafe impl Send for State {}

#[derive(Default, Clone, Copy)]
struct Stats {
    levels: u64,
    launched: u64,
    dispatches: u64,
    no_program: u64,
    pending: u64,
    not_fit: u64,
    compiled: u64,
    failed: u64,
    compile_ms: f64,
}

enum Job {
    Program(usize, Arc<HostPipeline>),
    Graph((Vec<u32>, u8), Vec<Arc<Program>>, [u32; 3]),
}

// SAFETY: the pipeline and programs are shared read-only with the worker.
unsafe impl Send for Job {}

fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(|| {
        let (tx, rx) = channel();
        let _ = std::thread::Builder::new().name("larp-wg-jit".into()).spawn(move || worker(rx));
        Mutex::new(State { jobs: Some(tx), ..Default::default() })
    })
}

/// The global root signature of every graph: no parameters, the heaps
/// directly indexed (as every translated program's root signature has).
fn global_root() -> Option<&'static ID3D12RootSignature> {
    static ROOT: OnceLock<Option<SyncRoot>> = OnceLock::new();
    ROOT.get_or_init(|| {
        let device = &crate::host::host()?.device;
        serialize(device, &[], &[], D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED)
            .map(SyncRoot)
    })
    .as_ref()
    .map(|r| &r.0)
}

struct SyncRoot(ID3D12RootSignature);
// SAFETY: D3D12 root signatures are free-threaded and immutable.
unsafe impl Send for SyncRoot {}
// SAFETY: as above.
unsafe impl Sync for SyncRoot {}

fn serialize(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> Option<ID3D12RootSignature> {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: if params.is_empty() { std::ptr::null() } else { params.as_ptr() },
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: if samplers.is_empty() { std::ptr::null() } else { samplers.as_ptr() },
                Flags: flags,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read whole while held.
    unsafe {
        let mut blob = None;
        let mut error = None;
        if D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)).is_err() {
            if let Some(error) = error {
                let error: windows::Win32::Graphics::Direct3D::ID3DBlob = error;
                let text = std::slice::from_raw_parts(error.GetBufferPointer().cast::<u8>(), error.GetBufferSize());
                tracing::warn!("framec wg: root signature not serialized: {}", String::from_utf8_lossy(text));
            }
            return None;
        }
        let blob: windows::Win32::Graphics::Direct3D::ID3DBlob = blob?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes).ok()
    }
}

/// The node of `p`'s compute program, its local root signature and its
/// record layout; `None` where the node would not be the pipeline's code.
fn make_program(id: u32, p: &HostPipeline) -> Option<Program> {
    if !p.compute || p.stages.len() != 1 || crate::shader_replace::generation() != 0 {
        return None;
    }
    let stage = &p.stages[0];
    if stage.quad {
        return None;
    }
    // The code the pipeline was made of: an older translation it serves
    // while the new one is made, else the program's translation.
    let code = match &stage.override_translated {
        Some(t) => &t.host.dxil,
        None => &stage.shader.translated()?.host.dxil,
    };
    let library = match larp_wgnode::node_of(code) {
        Ok(l) => l,
        Err(why) => {
            tracing::debug!("framec wg: {} has no node: {why}", p.name);
            return None;
        }
    };

    let blob = crate::pipeline::host::root_blob(&p.root)?;
    let device = &crate::host::host()?.device;
    // SAFETY: a whole serialized root signature; the description it gives is
    // read while the deserializer is held.
    unsafe {
        let mut de: Option<ID3D12VersionedRootSignatureDeserializer> = None;
        D3D12CreateVersionedRootSignatureDeserializer(
            blob.as_ptr().cast(),
            blob.len(),
            &ID3D12VersionedRootSignatureDeserializer::IID,
            (&raw mut de).cast(),
        )
        .ok()?;
        let de = de?;
        let desc = &*de.GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1).ok()?;
        let d = desc.Anonymous.Desc_1_1;
        // Static samplers in local root signatures must be the same for an
        // s# across a state object (Raytracing.md, "Note about static
        // samplers"): left to plain dispatches.
        if d.NumStaticSamplers != 0 {
            return None;
        }
        let params = std::slice::from_raw_parts(d.pParameters, d.NumParameters as usize);
        let (layout, at) = layout(params.iter().map(|p| match p.ParameterType {
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => Param::Constants(p.Anonymous.Constants.Num32BitValues),
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => Param::Table,
            _ => Param::View,
        }));
        let local = serialize(device, params, &[], D3D12_ROOT_SIGNATURE_FLAG_LOCAL_ROOT_SIGNATURE)?;
        Some(Program { id, name: p.name.clone(), library, local, params: layout, size: at })
    }
}

/// Each root parameter's place in a local root argument record, and the
/// record's size: constants packed by the dword, root views and descriptor
/// tables (8 bytes each) at the next multiple of 8 (Raytracing.md, "Shader
/// table memory initialization").
fn layout(params: impl Iterator<Item = Param>) -> (Vec<(u32, Param)>, u32) {
    let mut at = 0u32;
    let mut out = Vec::new();
    for kind in params {
        if let Param::Constants(n) = kind {
            out.push((at, kind));
            at += 4 * n;
        } else {
            at = at.next_multiple_of(8);
            out.push((at, kind));
            at += 8;
        }
    }
    (out, at)
}

/// Writes a dispatch's root arguments `args` into its record `rec`
/// (zeroed, of the layout's size); false if they are not what the layout
/// takes.
fn write_record(layout: &[(u32, Param)], args: &[RootArg], rec: &mut [u8]) -> bool {
    for (param, &(at, kind)) in layout.iter().enumerate() {
        let at = at as usize;
        match (args.get(param).unwrap_or(&RootArg::None), kind) {
            (RootArg::None, _) => {}
            (RootArg::Constants(w), Param::Constants(n)) if w.len() as u32 == n => {
                for (k, v) in w.iter().enumerate() {
                    rec[at + 4 * k..at + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            (RootArg::Srv(v) | RootArg::Cbv(v) | RootArg::Uav(v), Param::View) | (RootArg::Table(v), Param::Table) => {
                rec[at..at + 8].copy_from_slice(&v.to_le_bytes());
            }
            _ => return false,
        }
    }
    true
}

/// The largest grid a graph's node takes: x up to 65535 with y up to 255,
/// or a cube, as the dispatch first seen needs (the product stays below
/// 2^24, `NodeMaxDispatchGrid`).
fn grid_class(groups: [u32; 3]) -> Option<u8> {
    GRID_CLASSES.iter().position(|c| groups.iter().zip(c).all(|(g, m)| g <= m)).map(|i| i as u8)
}

const GRID_CLASSES: [[u32; 3]; 2] = [[65535, 255, 1], [4095, 64, 64]];

fn make_graph(programs: &[Arc<Program>], max_grid: [u32; 3]) -> Option<Graph> {
    let host = crate::host::host()?;
    let device: ID3D12Device5 = host.device.cast().ok()?;
    let global = global_root()?;
    let mut distinct: Vec<&Arc<Program>> = Vec::new();
    for p in programs {
        if !distinct.iter().any(|d| d.id == p.id) {
            distinct.push(p);
        }
    }
    let libraries: Vec<Library> =
        distinct.iter().map(|p| Library { dxil: &p.library, exports: vec![(format!("p{}", p.id), "main".to_owned())] }).collect();
    let locals: Vec<LocalRoot> =
        distinct.iter().map(|p| LocalRoot { root: p.local.clone(), exports: vec![format!("p{}", p.id)] }).collect();
    let graph = GraphDesc {
        program: "level".into(),
        entrypoints: (0..programs.len()).map(|i| NodeId::new(&format!("n{i}"), 0)).collect(),
        nodes: programs
            .iter()
            .enumerate()
            .map(|(i, p)| ShaderNode {
                shader: format!("p{}", p.id),
                rename: Some(NodeId::new(&format!("n{i}"), 0)),
                outputs: Vec::new(),
                local_root_index: Some(i as u32),
                max_grid: Some(max_grid),
            })
            .collect(),
    };
    let object = match exec::create_with(&device, &libraries, global, &locals, std::slice::from_ref(&graph)) {
        Ok(o) => o,
        Err(e) => {
            tracing::warn!("framec wg: a level of {} nodes did not compile: {e}", programs.len());
            return None;
        }
    };
    let g = object.graphs.first()?;
    let entries: Option<Vec<u32>> =
        (0..programs.len()).map(|i| g.entry(&NodeId::new(&format!("n{i}"), 0)).map(|(e, _)| e)).collect();
    let entries = entries?;
    let size = g.memory.MinSizeInBytes.max(256);
    let mut backing = Vec::new();
    for _ in 0..BACKINGS {
        backing.push(uav_buffer(&host.device, size)?);
    }
    let stride = programs.iter().map(|p| p.size).max().unwrap_or(8).max(8).next_multiple_of(8);
    Some(Graph { object, entries, stride, max_grid, backing, next: Default::default(), programs: programs.to_vec() })
}

/// A default-heap buffer for unordered access, `size` bytes.
fn uav_buffer(device: &ID3D12Device, size: u64) -> Option<ID3D12Resource> {
    buffer(device, D3D12_HEAP_TYPE_DEFAULT, size, true)
}

/// A buffer of `size` bytes in `heap`.
fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, size: u64, uav: bool) -> Option<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let state = match heap {
        D3D12_HEAP_TYPE_READBACK => D3D12_RESOURCE_STATE_COPY_DEST,
        _ if uav => D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        _ => D3D12_RESOURCE_STATE_COMMON,
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain descriptions.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out) }.ok()?;
    out
}

/// Backing memories a graph rotates through, so that a launch never takes
/// the memory of the one before it.
const BACKINGS: usize = 4;

fn worker(rx: Receiver<Job>) {
    for job in rx {
        match job {
            Job::Program(key, pipeline) => {
                let id = {
                    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
                    s.next_program += 1;
                    s.next_program
                };
                let made = make_program(id, &pipeline);
                let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
                if let Some(e) = s.programs.get_mut(&key) {
                    e.1 = made.map_or(Made::Never, |p| Made::Ready(Arc::new(p)));
                }
            }
            Job::Graph(key, programs, max_grid) => {
                let started = std::time::Instant::now();
                let made = make_graph(&programs, max_grid);
                let ms = started.elapsed().as_secs_f64() * 1e3;
                let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
                if made.is_some() {
                    s.stats.compiled += 1;
                } else {
                    s.stats.failed += 1;
                }
                s.stats.compile_ms += ms;
                if let Some(seen) = s.graphs.get_mut(&key) {
                    seen.made = Some(made.map_or(Made::Never, |g| Made::Ready(Arc::new(g))));
                }
            }
        }
    }
}

/// Upload memory a list's launches take their tables from, held until the
/// list is cleared (after its submissions ran: `crate::host::HostList`).
#[derive(Default)]
pub(crate) struct ListArena {
    inner: Mutex<Vec<(ID3D12Resource, u64, *mut u8, u64)>>,
    /// `LARP_FRAMEC_WG_VERIFY`: the list's mismatch counters and what they
    /// count.
    verify: Mutex<Counters>,
}

/// A list's mismatch counters: a buffer of [`SLOTS`] dwords the compare
/// adds into, its read-back copy, and the program each used slot counts.
#[derive(Default)]
struct Counters {
    made: Option<(ID3D12Resource, ID3D12Resource, *const u32)>,
    /// Program of each slot used since the list was cleared.
    programs: Vec<(u32, Arc<str>)>,
    /// Buffers the list's verified levels copied to, held until it ran.
    held: Vec<ID3D12Resource>,
}

const SLOTS: usize = 1024;

// SAFETY: the mapped pointers are only written under the lock, by the
// list's recording thread.
unsafe impl Send for ListArena {}
// SAFETY: as above.
unsafe impl Sync for ListArena {}

const CHUNK: u64 = 256 << 10;

impl ListArena {
    /// `len` bytes (256-aligned): the GPU address and the CPU pointer.
    fn take(&self, len: u64) -> Option<(u64, *mut u8)> {
        let mut chunks = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.next_multiple_of(256);
        if let Some((_, gpu, cpu, used)) = chunks.last_mut()
            && *used + len <= CHUNK.max(len)
            && *used != u64::MAX
        {
            let at = *used;
            *used += len;
            // SAFETY: inside the chunk, mapped whole.
            return Some((*gpu + at, unsafe { cpu.add(at as usize) }));
        }
        let host = crate::host::host()?;
        let size = CHUNK.max(len);
        let (buffer, cpu) = crate::host::upload_buffer_on(&host.device, crate::hostmem::Pool::Upload, size)?;
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        chunks.push((buffer, gpu, cpu, len));
        Some((gpu, cpu))
    }

    /// The list ran: its tables go, and what its verified levels counted
    /// is read.
    pub(crate) fn clear(&self) {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let mut c = self.verify.lock().unwrap_or_else(|e| e.into_inner());
        if c.programs.is_empty() {
            c.held.clear();
            return;
        }
        let Some((_, _, back)) = &c.made else { return };
        let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
        for (slot, (program, name)) in c.programs.iter().enumerate() {
            // SAFETY: the read-back buffer of `SLOTS` dwords, mapped whole;
            // the list's submissions ran.
            let n = u64::from(unsafe { back.add(slot).read_volatile() });
            if n > 0 {
                let e = s.verify.mismatches.entry(*program).or_insert_with(|| (name.clone(), 0));
                e.1 += n;
                if s.blacklist.insert(*program) {
                    tracing::warn!("framec wg verify: {name}: {n} dwords differ between its graph node and its dispatch; no more graphs for it");
                }
            }
        }
        drop(s);
        c.programs.clear();
        c.held.clear();
    }

    /// A counter slot for `program`, and the counters' buffer: made, and
    /// zeroed, by the list's first verified level.
    fn slot(&self, list: &ID3D12GraphicsCommandList, program: &Program) -> Option<(u32, u64)> {
        let mut c = self.verify.lock().unwrap_or_else(|e| e.into_inner());
        if c.programs.len() >= SLOTS {
            return None;
        }
        if c.made.is_none() {
            let device = &crate::host::host()?.device;
            let counters = buffer(device, D3D12_HEAP_TYPE_DEFAULT, 4 * SLOTS as u64, true)?;
            let back = buffer(device, D3D12_HEAP_TYPE_READBACK, 4 * SLOTS as u64, false)?;
            let mut p = std::ptr::null_mut();
            // SAFETY: a read-back buffer, mapped whole for the run.
            unsafe { back.Map(0, None, Some(&mut p)) }.ok()?;
            c.made = Some((counters, back, p.cast()));
        }
        let (counters, _, _) = c.made.as_ref()?;
        if c.programs.is_empty() {
            // Zeroed from upload memory of the list's.
            drop(c);
            let (_, cpu) = self.take(4 * SLOTS as u64)?;
            let zeros = self.chunk_of(cpu)?;
            c = self.verify.lock().unwrap_or_else(|e| e.into_inner());
            let (counters, _, _) = c.made.as_ref()?;
            // SAFETY: an open list; both buffers live until it ran.
            unsafe {
                std::ptr::write_bytes(cpu, 0, 4 * SLOTS);
                list.CopyBufferRegion(counters, 0, &zeros.0, zeros.1, 4 * SLOTS as u64);
            }
        }
        let (counters, _, _) = c.made.as_ref()?;
        // SAFETY: a live buffer.
        let gpu = unsafe { counters.GetGPUVirtualAddress() };
        c.programs.push((program.id, program.name.clone()));
        Some(((c.programs.len() - 1) as u32, gpu))
    }

    /// The upload buffer and offset a pointer [`ListArena::take`] gave lies in.
    fn chunk_of(&self, cpu: *mut u8) -> Option<(ID3D12Resource, u64)> {
        let chunks = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        chunks.iter().find_map(|(b, _, base, used)| {
            let at = (cpu as usize).checked_sub(*base as usize)? as u64;
            (at < *used).then(|| (b.clone(), at))
        })
    }

    fn hold(&self, r: ID3D12Resource) {
        self.verify.lock().unwrap_or_else(|e| e.into_inner()).held.push(r);
    }

    fn read_back(&self, list: &ID3D12GraphicsCommandList, slots: std::ops::Range<u32>) {
        let c = self.verify.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((counters, back, _)) = &c.made {
            let (at, len) = (u64::from(slots.start) * 4, u64::from(slots.end - slots.start) * 4);
            // SAFETY: an open list; both buffers live until it ran.
            unsafe { list.CopyBufferRegion(back, at, counters, at, len) };
        }
    }
}

/// Records `nodes` (one dependence level) as one work graph launch on
/// `list`, with its tables from `arena`: true if recorded (the list's
/// heaps, compute root signature and pipeline state are then the graph's),
/// false if nothing was recorded (the caller records plain dispatches).
pub(crate) fn launch(list: &ID3D12GraphicsCommandList, list7: &ID3D12GraphicsCommandList7, arena: &ListArena, nodes: &[Node]) -> Launch {
    let Some((graph, order)) = prepare(nodes) else { return Launch::Plain };
    if verifying() {
        return verify_begin(list, list7, arena, &graph, nodes, &order);
    }
    if record(list, arena, &graph, nodes, &order) { Launch::Graph } else { Launch::Plain }
}

/// What [`launch`] recorded.
pub(crate) enum Launch {
    /// Nothing: the caller records the level's dispatches.
    Plain,
    /// The level, as one work graph launch.
    Graph,
    /// The level as a graph whose results were kept aside, the level's
    /// memory as it was before it: the caller records the dispatches, then
    /// [`verify_end`] compares.
    Verify(Verify),
}

/// The compiled graph for `nodes`, with the nodes in its order; `None` to
/// record them plain (and why, in the census).
fn prepare(nodes: &[Node]) -> Option<(Arc<Graph>, Vec<(Arc<Program>, usize)>)> {
    if !enabled() || nodes.len() < FEWEST || nodes.len() > MOST {
        return None;
    }
    let heaps = [raw(&nodes[0].heaps[0]), raw(&nodes[0].heaps[1])];
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    s.stats.levels += 1;
    report(&mut s);
    let blacklist = s.blacklist.clone();
    // Every node's program, and what does not fit a graph.
    let mut programs: Vec<(Arc<Program>, usize)> = Vec::with_capacity(nodes.len());
    let mut missing = false;
    for (i, n) in nodes.iter().enumerate() {
        if [raw(&n.heaps[0]), raw(&n.heaps[1])] != heaps
            || n.parts.is_some_and(|_| n.groups[0] > crate::indirect::PART)
            || n.groups.contains(&0)
        {
            s.stats.not_fit += 1;
            return None;
        }
        let key = Arc::as_ptr(&n.pipeline) as usize;
        let jobs = s.jobs.clone();
        match s.programs.entry(key).or_insert_with(|| {
            if let Some(jobs) = &jobs {
                let _ = jobs.send(Job::Program(key, Arc::clone(&n.pipeline)));
            }
            (Arc::clone(&n.pipeline), Made::Pending)
        }) {
            (_, Made::Ready(p)) if !blacklist.contains(&p.id) => programs.push((Arc::clone(p), i)),
            (_, Made::Ready(_)) => {
                s.stats.no_program += 1;
                return None;
            }
            (_, Made::Pending) => missing = true,
            (_, Made::Never) => {
                s.stats.no_program += 1;
                return None;
            }
        }
    }
    if missing {
        s.stats.pending += 1;
        return None;
    }
    // The structure: the programs in order of their ids (the level's order
    // is free: no two of its dispatches have a hazard).
    programs.sort_by_key(|(p, i)| (p.id, *i));
    let Some(class) = nodes.iter().map(|n| grid_class(n.groups)).try_fold(0u8, |c, g| g.map(|k| c.max(k))) else {
        s.stats.not_fit += 1;
        return None;
    };
    let key = (programs.iter().map(|(p, _)| p.id).collect::<Vec<_>>(), class);
    if !s.graphs.contains_key(&key) {
        if s.graphs.len() >= MOST_GRAPHS {
            s.stats.not_fit += 1;
            return None;
        }
        s.graphs.insert(key.clone(), Seen::default());
    }
    let jobs = s.jobs.clone();
    let Some(seen) = s.graphs.get_mut(&key) else { return None };
    seen.count += 1;
    let graph = match &seen.made {
        Some(Made::Ready(g)) => Arc::clone(g),
        Some(Made::Never) => return None,
        Some(Made::Pending) => {
            s.stats.pending += 1;
            return None;
        }
        None => {
            if seen.count >= RECUR {
                seen.made = Some(Made::Pending);
                if let Some(jobs) = jobs {
                    let _ = jobs.send(Job::Graph(key, programs.iter().map(|(p, _)| Arc::clone(p)).collect(), GRID_CLASSES[class as usize]));
                }
            }
            s.stats.pending += 1;
            return None;
        }
    };
    s.stats.launched += 1;
    s.stats.dispatches += nodes.len() as u64;
    drop(s);
    Some((graph, programs))
}

fn raw<T: Interface>(o: &Option<T>) -> usize {
    o.as_ref().map_or(0, |o| o.as_raw() as usize)
}

/// Writes the level's table and records the launch.
fn record(list: &ID3D12GraphicsCommandList, arena: &ListArena, graph: &Graph, nodes: &[Node], order: &[(Arc<Program>, usize)]) -> bool {
    let Ok(list10) = list.cast::<ID3D12GraphicsCommandList10>() else { return false };
    let Some(global) = global_root() else { return false };
    let n = order.len();
    if order.iter().zip(&graph.programs).any(|((p, _), g)| p.id != g.id) {
        return false;
    }
    if nodes.iter().any(|node| node.groups.iter().zip(&graph.max_grid).any(|(g, m)| g > m)) {
        return false;
    }
    let stride = u64::from(graph.stride);
    let Some((table, cpu)) = arena.take(stride * n as u64) else { return false };
    let mut records: Vec<[u32; 3]> = Vec::with_capacity(n);
    // SAFETY: `cpu` is `stride * n` bytes of mapped upload memory of ours,
    // written only here.
    let table_bytes = unsafe { std::slice::from_raw_parts_mut(cpu, (stride * n as u64) as usize) };
    table_bytes.fill(0);
    for (k, (program, i)) in order.iter().enumerate() {
        let node = &nodes[*i];
        let rec = &mut table_bytes[k * stride as usize..(k + 1) * stride as usize];
        if !write_record(&program.params, &node.args, rec) {
            // Not what the root signature says: the level stays plain.
            return false;
        }
        records.push(node.groups);
    }
    let g = &graph.object.graphs[0];
    let backing = &graph.backing[graph.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % graph.backing.len()];
    // SAFETY: an open list; the heaps are the nodes' (held by them and the
    // list), the graph's state object lives for the run, its backing memory
    // is a UAV buffer of its size, the table is upload memory the list holds,
    // and the records are read by the call.
    unsafe {
        let heaps: Vec<Option<ID3D12DescriptorHeap>> = nodes[0].heaps.iter().flatten().cloned().map(Some).collect();
        list.SetDescriptorHeaps(&heaps);
        list.SetComputeRootSignature(global);
        // The backing memory's last launch is done with it.
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::transmute_copy(backing) }),
            },
        };
        list.ResourceBarrier(&[uav]);
        exec::set_program(
            &list10,
            g,
            D3D12_GPU_VIRTUAL_ADDRESS_RANGE { StartAddress: backing.GetGPUVirtualAddress(), SizeInBytes: g.memory.MinSizeInBytes },
            D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE { StartAddress: table, SizeInBytes: stride * n as u64, StrideInBytes: stride },
            true,
        );
        let inputs: Vec<exec::CpuInput> = records
            .iter()
            .zip(&graph.entries)
            .map(|(r, &entry)| exec::CpuInput { entry, records: r.as_ptr().cast(), count: 1, stride: RECORD })
            .collect();
        exec::dispatch_cpu(&list10, &inputs);
    }
    true
}

pub(crate) fn verifying() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_FRAMEC_WG_VERIFY").is_ok_and(|v| v == "1");
        if on {
            tracing::info!("framec wg: LARP_FRAMEC_WG_VERIFY=1, every graph level is run plain as well and compared; the plain result is kept");
        }
        on
    })
}

/// A written range of a verified level: the host buffer copy it lies in,
/// its offset there and GPU address, its bytes, where it is kept aside, and
/// the counter it is compared into.
struct Range {
    buffer: ID3D12Resource,
    offset: u64,
    gpu: u64,
    len: u64,
    aside: u64,
    slot: u32,
}

/// A level being verified ([`Launch::Verify`]).
pub(crate) struct Verify {
    ranges: Vec<Range>,
    /// The graph's results, kept aside.
    results: ID3D12Resource,
    counters: u64,
    slots: std::ops::Range<u32>,
    dispatches: u64,
}

/// The most bytes a level's writes may be for it to be verified.
const MOST_VERIFIED: u64 = 64 << 20;

/// One barrier over all memory, between copies and compute work on the
/// same buffers.
fn barrier_all(list7: &ID3D12GraphicsCommandList7) {
    let access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
        | D3D12_BARRIER_ACCESS_COPY_SOURCE
        | D3D12_BARRIER_ACCESS_COPY_DEST
        | D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    let global = [D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: access,
        AccessAfter: access,
    }];
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: global.as_ptr() },
    };
    // SAFETY: an open list; the group points at `global`.
    unsafe { list7.Barrier(&[group]) };
}

/// The level's writes, each in a host buffer copy: `None` (the level stays
/// plain) if a write is not a dword-aligned span of one copy.
fn written(nodes: &[Node], order: &[(Arc<Program>, usize)], arena: &ListArena, list: &ID3D12GraphicsCommandList) -> Option<(Vec<Range>, u64)> {
    let mut ranges: Vec<Range> = Vec::new();
    let mut counters = 0;
    let mut aside = 0u64;
    for (program, i) in order {
        for &(start, end) in &nodes[*i].writes {
            let len = end.checked_sub(start)?;
            if len == 0 || start % 4 != 0 || len % 4 != 0 {
                return None;
            }
            let copy = crate::shadow::find(start, len)?;
            if copy.left(start) < len {
                return None;
            }
            let gpu = copy.gpu(start);
            let buffer = copy.buffer.clone();
            // SAFETY: a live buffer.
            let offset = gpu.checked_sub(unsafe { buffer.GetGPUVirtualAddress() })?;
            if ranges.iter().any(|r| r.gpu == gpu && r.len == len) {
                continue;
            }
            aside += len.next_multiple_of(256);
            if aside > MOST_VERIFIED {
                return None;
            }
            let (slot, at) = arena.slot(list, program)?;
            counters = at;
            ranges.push(Range { buffer, offset, gpu, len, aside: aside - len.next_multiple_of(256), slot });
        }
    }
    (!ranges.is_empty()).then_some((ranges, counters))
}

/// Records, for `nodes`: their writes kept aside (as before the level), the
/// graph, its results kept aside, and the writes put back as before; the
/// caller then records the dispatches plain and [`verify_end`].
fn verify_begin(
    list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    arena: &ListArena,
    graph: &Graph,
    nodes: &[Node],
    order: &[(Arc<Program>, usize)],
) -> Launch {
    let skip = || {
        state().lock().unwrap_or_else(|e| e.into_inner()).verify.skipped += 1;
        Launch::Plain
    };
    let Some((ranges, counters)) = written(nodes, order, arena, list) else { return skip() };
    let Some(device) = crate::host::host().map(|h| &h.device) else { return skip() };
    let size = ranges.iter().map(|r| r.aside + r.len.next_multiple_of(256)).max().unwrap_or(256);
    let (Some(before), Some(results)) =
        (buffer(device, D3D12_HEAP_TYPE_DEFAULT, size, false), buffer(device, D3D12_HEAP_TYPE_DEFAULT, size, false))
    else {
        return skip();
    };
    let first = ranges.iter().map(|r| r.slot).min().unwrap_or(0);
    let end = ranges.iter().map(|r| r.slot).max().unwrap_or(0) + 1;
    // SAFETY: an open list; every buffer is live until the list ran (the
    // copies are held by the shadow table and the list, ours by the arena).
    unsafe {
        barrier_all(list7);
        for r in &ranges {
            list.CopyBufferRegion(&before, r.aside, &r.buffer, r.offset, r.len);
        }
        barrier_all(list7);
    }
    if !record(list, arena, graph, nodes, order) {
        // Nothing launched: the level's memory is as it was.
        return skip();
    }
    // SAFETY: as above.
    unsafe {
        barrier_all(list7);
        for r in &ranges {
            list.CopyBufferRegion(&results, r.aside, &r.buffer, r.offset, r.len);
        }
        barrier_all(list7);
        for r in &ranges {
            list.CopyBufferRegion(&r.buffer, r.offset, &before, r.aside, r.len);
        }
        barrier_all(list7);
    }
    arena.hold(before);
    arena.hold(results.clone());
    Launch::Verify(Verify { ranges, results, counters, slots: first..end, dispatches: nodes.len() as u64 })
}

/// After the level's plain dispatches: compares the graph's results with
/// theirs, word for word, into the list's counters (read when the list ran).
pub(crate) fn verify_end(list: &ID3D12GraphicsCommandList, list7: &ID3D12GraphicsCommandList7, arena: &ListArena, v: Verify) {
    let Some(compare) = compare() else { return };
    barrier_all(list7);
    // SAFETY: an open list; the compare's root signature and pipeline live
    // for the run; the buffers are held until the list ran.
    unsafe {
        list.SetComputeRootSignature(&compare.0);
        list.SetPipelineState(&compare.1);
        let results = v.results.GetGPUVirtualAddress();
        for r in &v.ranges {
            let words = r.len / 4;
            let mut done = 0u64;
            while done < words {
                let n = (words - done).min(64 * 65535);
                let k = [n as u32, r.slot];
                list.SetComputeRoot32BitConstants(0, 2, k.as_ptr().cast(), 0);
                list.SetComputeRootShaderResourceView(1, results + r.aside + 4 * done);
                list.SetComputeRootShaderResourceView(2, r.gpu + 4 * done);
                list.SetComputeRootUnorderedAccessView(3, v.counters);
                list.Dispatch(n.div_ceil(64) as u32, 1, 1);
                done += n;
            }
        }
    }
    barrier_all(list7);
    arena.read_back(list, v.slots.clone());
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    s.verify.levels += 1;
    s.verify.dispatches += v.dispatches;
    s.verify.bytes += v.ranges.iter().map(|r| r.len).sum::<u64>();
    s.verify.checked_ranges += v.ranges.len() as u64;
}

/// The compare: word `i` of the two root views differs: count it in
/// counter `slot`.
fn compare() -> Option<&'static (ID3D12RootSignature, ID3D12PipelineState)> {
    struct Compare((ID3D12RootSignature, ID3D12PipelineState));
    // SAFETY: D3D12 root signatures and pipelines are free-threaded.
    unsafe impl Send for Compare {}
    // SAFETY: as above.
    unsafe impl Sync for Compare {}
    static MADE: OnceLock<Option<Compare>> = OnceLock::new();
    const SOURCE: &str = "
        cbuffer K : register(b0) { uint words; uint slot; };
        ByteAddressBuffer a : register(t0);
        ByteAddressBuffer b : register(t1);
        RWByteAddressBuffer counts : register(u0);
        [numthreads(64, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID) {
            if (id.x < words && a.Load(id.x * 4) != b.Load(id.x * 4)) {
                uint was;
                counts.InterlockedAdd(slot * 4, 1, was);
            }
        }";
    MADE.get_or_init(|| {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::core::s;
        let device = &crate::host::host()?.device;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call.
        unsafe {
            D3DCompile(SOURCE.as_ptr().cast(), SOURCE.len(), s!("wgverify"), None, None, s!("main"), s!("cs_5_0"), 0, 0, &mut code, None)
        }
        .ok()?;
        let code = code?;
        let root = crate::host::root_signature_from_params(
            device,
            &[
                crate::host::root_param_constants(0, 2),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            ],
        )
        .ok()?;
        // SAFETY: the blob's own bytes.
        let pso: ID3D12PipelineState = unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })
        }
        .ok()?;
        Some(Compare((root, pso)))
    })
    .as_ref()
    .map(|c| &c.0)
}

/// The census line, every ten seconds.
fn report(st: &mut State) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(since) = *last else {
        *last = Some(now);
        return;
    };
    let secs = now.duration_since(since).as_secs_f64();
    if secs < 10.0 {
        return;
    }
    *last = Some(now);
    if verifying() {
        let v = std::mem::take(&mut st.verify);
        let mut worst: Vec<_> = v.mismatches.values().cloned().collect();
        worst.sort_by(|a, b| b.1.cmp(&a.1));
        let names: Vec<String> = worst.iter().take(8).map(|(n, c)| format!("{n}: {c}")).collect();
        tracing::info!(
            "framec wg verify, over {secs:.1} s: {} levels ({} dispatches, {} ranges, {} bytes) run as graph and plain and compared; \
             {} levels left plain (a write not in a host buffer copy, or too large); mismatched dwords by program: [{}]",
            v.levels,
            v.dispatches,
            v.checked_ranges,
            v.bytes,
            v.skipped,
            names.join(", "),
        );
    }
    let t = std::mem::take(&mut st.stats);
    let per = |n: u64| n as f64 / secs;
    tracing::info!(
        "framec wg (LARP_FRAMEC_WG), per second over {secs:.1} s: {:.0} levels, {:.0} launched as graphs ({:.0} dispatches); \
         plain: {:.0} a program without a node, {:.0} waiting for a node or graph, {:.0} not fitting; graphs compiled {} ({} failed), {:.1} ms compiling",
        per(t.levels),
        per(t.launched),
        per(t.dispatches),
        per(t.no_program),
        per(t.pending),
        per(t.not_fit),
        t.compiled,
        t.failed,
        t.compile_ms,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_pack_constants_and_align_views_and_tables_to_eight_bytes() {
        let (l, size) = layout([Param::Constants(3), Param::View, Param::Constants(1), Param::Table, Param::Constants(2)].into_iter());
        let at: Vec<u32> = l.iter().map(|(a, _)| *a).collect();
        assert_eq!(at, [0, 16, 24, 32, 40]);
        assert_eq!(size, 48);
        let mut rec = vec![0u8; size as usize];
        let args = [
            RootArg::Constants(vec![1, 2, 3]),
            RootArg::Srv(0x1122_3344_5566_7788),
            RootArg::None,
            RootArg::Table(0xAB),
            RootArg::Constants(vec![7, 8]),
        ];
        assert!(write_record(&l, &args, &mut rec));
        let word = |at: usize| u32::from_le_bytes(rec[at..at + 4].try_into().unwrap());
        assert_eq!([word(0), word(4), word(8), word(12)], [1, 2, 3, 0]);
        assert_eq!(u64::from_le_bytes(rec[16..24].try_into().unwrap()), 0x1122_3344_5566_7788);
        assert_eq!(word(24), 0, "an argument the bind left unset stays zero");
        assert_eq!(u64::from_le_bytes(rec[32..40].try_into().unwrap()), 0xAB);
        assert_eq!([word(40), word(44)], [7, 8]);
    }

    #[test]
    fn arguments_that_do_not_fit_the_root_signature_keep_the_level_plain() {
        let (l, size) = layout([Param::Constants(4), Param::View].into_iter());
        let mut rec = vec![0u8; size as usize];
        assert!(!write_record(&l, &[RootArg::Constants(vec![1, 2])], &mut rec), "short constants");
        assert!(!write_record(&l, &[RootArg::None, RootArg::Table(1)], &mut rec), "a table for a view");
        assert!(!write_record(&l, &[RootArg::Srv(1)], &mut rec), "a view for constants");
    }

    #[test]
    fn grids_fall_in_a_class_below_the_node_maximum() {
        assert_eq!(grid_class([65535, 1, 1]), Some(0));
        assert_eq!(grid_class([1, 255, 1]), Some(0));
        assert_eq!(grid_class([1, 1, 2]), Some(1));
        assert_eq!(grid_class([4096, 1, 2]), None);
        for c in GRID_CLASSES {
            assert!(c.iter().all(|&n| n <= 65535));
            assert!(c.iter().map(|&n| u64::from(n)).product::<u64>() < 1 << 24);
        }
    }
}
