//! `LARP_FRAMEC_WG=1` (with `LARP_FRAMEC_SCHED=1`; default off): a
//! dependence level of held dispatches (`crate::framec`) recorded as one
//! work graph launch, `DispatchGraph` with one CPU record per dispatch, in
//! place of a `Dispatch` each.
//!
//! Exact by construction:
//! - **The same code.** Each dispatch's node is its compute program's own
//!   work graph node (`larp_shader::emit::node`): the translator writes it
//!   from the same module as the compute container, with only the entry
//!   metadata changed, and it is taken only when the compute container that
//!   comes with it is byte for byte the one the dispatch's pipeline was made
//!   of. Programs whose pipeline code is not the plain translation's
//!   (replacements, older translations served while the new one compiles,
//!   quad mask variants, a reload) get no node and keep their dispatches.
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
const RECORD: u32 = larp_shader::emit::node::RECORD_BYTES;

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
    if stage.quad || stage.override_translated.is_some() {
        return None;
    }
    let translated = stage.shader.translated()?;
    if translated.replaced {
        return None;
    }
    let (made, nodes) =
        larp_shader::emit::node::capture(|| larp_shader::emit::translate(stage.shader.container()));
    let made = made.ok()?;
    // The pipeline's code is the translation's, and the node is that
    // translation's node.
    if made.dxil != translated.host.dxil {
        return None;
    }
    let library = larp_shader::emit::node::node_for(&translated.host.dxil, &nodes)?.to_vec();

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
        Some(Program { id, library, local, params: layout, size: at })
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
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain descriptions.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut out) }.ok()?;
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
}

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

    /// The list ran: its tables go.
    pub(crate) fn clear(&self) {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

/// Records `nodes` (one dependence level) as one work graph launch on
/// `list`, with its tables from `arena`: true if recorded (the list's
/// heaps, compute root signature and pipeline state are then the graph's),
/// false if nothing was recorded (the caller records plain dispatches).
pub(crate) fn launch(list: &ID3D12GraphicsCommandList, arena: &ListArena, nodes: &[Node]) -> bool {
    if !enabled() || nodes.len() < FEWEST || nodes.len() > MOST {
        return false;
    }
    let heaps = [raw(&nodes[0].heaps[0]), raw(&nodes[0].heaps[1])];
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    s.stats.levels += 1;
    report(&mut s.stats);
    // Every node's program, and what does not fit a graph.
    let mut programs: Vec<(Arc<Program>, usize)> = Vec::with_capacity(nodes.len());
    let mut missing = false;
    for (i, n) in nodes.iter().enumerate() {
        if [raw(&n.heaps[0]), raw(&n.heaps[1])] != heaps
            || n.parts.is_some_and(|_| n.groups[0] > crate::indirect::PART)
            || n.groups.contains(&0)
        {
            s.stats.not_fit += 1;
            return false;
        }
        let key = Arc::as_ptr(&n.pipeline) as usize;
        let jobs = s.jobs.clone();
        match s.programs.entry(key).or_insert_with(|| {
            if let Some(jobs) = &jobs {
                let _ = jobs.send(Job::Program(key, Arc::clone(&n.pipeline)));
            }
            (Arc::clone(&n.pipeline), Made::Pending)
        }) {
            (_, Made::Ready(p)) => programs.push((Arc::clone(p), i)),
            (_, Made::Pending) => missing = true,
            (_, Made::Never) => {
                s.stats.no_program += 1;
                return false;
            }
        }
    }
    if missing {
        s.stats.pending += 1;
        return false;
    }
    // The structure: the programs in order of their ids (the level's order
    // is free: no two of its dispatches have a hazard).
    programs.sort_by_key(|(p, i)| (p.id, *i));
    let Some(class) = nodes.iter().map(|n| grid_class(n.groups)).try_fold(0u8, |c, g| g.map(|k| c.max(k))) else {
        s.stats.not_fit += 1;
        return false;
    };
    let key = (programs.iter().map(|(p, _)| p.id).collect::<Vec<_>>(), class);
    if !s.graphs.contains_key(&key) {
        if s.graphs.len() >= MOST_GRAPHS {
            s.stats.not_fit += 1;
            return false;
        }
        s.graphs.insert(key.clone(), Seen::default());
    }
    let jobs = s.jobs.clone();
    let Some(seen) = s.graphs.get_mut(&key) else { return false };
    seen.count += 1;
    let graph = match &seen.made {
        Some(Made::Ready(g)) => Arc::clone(g),
        Some(Made::Never) => return false,
        Some(Made::Pending) => {
            s.stats.pending += 1;
            return false;
        }
        None => {
            if seen.count >= RECUR {
                seen.made = Some(Made::Pending);
                if let Some(jobs) = jobs {
                    let _ = jobs.send(Job::Graph(key, programs.iter().map(|(p, _)| Arc::clone(p)).collect(), GRID_CLASSES[class as usize]));
                }
            }
            s.stats.pending += 1;
            return false;
        }
    };
    s.stats.launched += 1;
    s.stats.dispatches += nodes.len() as u64;
    drop(s);
    record(list, arena, &graph, nodes, &programs)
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

/// The census line, every ten seconds.
fn report(stats: &mut Stats) {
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
    let t = std::mem::take(stats);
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
