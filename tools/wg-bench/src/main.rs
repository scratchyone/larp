//! wg-bench: thousands of tiny compute dispatches, as D3D12 `Dispatch()`
//! calls and as one work graph launch (`DispatchGraph()`), on the same
//! work, timed on the GPU and checked against a CPU reference.
//!
//! The work: `--dispatches` (3,000) dispatches of 1-4 groups of 64 threads
//! over `--pipelines` (32) programs, switching program every 1-7 calls (as
//! the title's compute tail does). Each thread does a few dozen integer ops
//! and writes one word. Modes:
//!
//! - `dispatch`: one `Dispatch` each, program set on change, the
//!   dispatch's arguments as root constants; no barrier.
//! - `dispatch-uav`: the same with a UAV barrier after every dispatch
//!   (dispatches that each wait for the last).
//! - `graph-multi`: one `DispatchGraph` with a CPU record per dispatch
//!   (grid and arguments) into the entry node of its program.
//! - `graph-fanout`: one `DispatchGraph` with one record into a root node
//!   that reads the dispatch table on the GPU and sends each dispatch to
//!   its program's node.
//! - `dispatch-chain` / `graph-chain`: `--levels` (15) levels; every
//!   dispatch reads a dispatch of the level before. Dispatches with a UAV
//!   barrier between levels, against one graph whose levels join on the GPU
//!   (the last group of a level launches the next).
//!
//! Options: `--iters N` (20 timed after 3 warm-up), `--warp` (WARP),
//! `--adapter N`, `--debug` (debug layer), `--only MODE`.
//!
//! Needs the Agility SDK (1.613 or later; 620 exported) in `.\D3D12\`
//! next to the program.

#[path = "../../../crates/larp-gpu/src/workgraph/exec.rs"]
#[allow(dead_code)]
mod exec;

use std::mem::ManuallyDrop;
use std::time::Instant;

use exec::{CpuInput, GraphDesc, NodeId, ShaderNode};
use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{Interface, Result};

#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKVersion: u32 = 620;

#[repr(transparent)]
pub struct SdkPath(*const u8);
// SAFETY: it points to a constant.
unsafe impl Sync for SdkPath {}

#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKPath: SdkPath = SdkPath(c".\\D3D12\\".as_ptr().cast());

const CS: [&[u8]; 32] = [
    include_bytes!("../shaders/bin/cs0.dxil"),
    include_bytes!("../shaders/bin/cs1.dxil"),
    include_bytes!("../shaders/bin/cs2.dxil"),
    include_bytes!("../shaders/bin/cs3.dxil"),
    include_bytes!("../shaders/bin/cs4.dxil"),
    include_bytes!("../shaders/bin/cs5.dxil"),
    include_bytes!("../shaders/bin/cs6.dxil"),
    include_bytes!("../shaders/bin/cs7.dxil"),
    include_bytes!("../shaders/bin/cs8.dxil"),
    include_bytes!("../shaders/bin/cs9.dxil"),
    include_bytes!("../shaders/bin/cs10.dxil"),
    include_bytes!("../shaders/bin/cs11.dxil"),
    include_bytes!("../shaders/bin/cs12.dxil"),
    include_bytes!("../shaders/bin/cs13.dxil"),
    include_bytes!("../shaders/bin/cs14.dxil"),
    include_bytes!("../shaders/bin/cs15.dxil"),
    include_bytes!("../shaders/bin/cs16.dxil"),
    include_bytes!("../shaders/bin/cs17.dxil"),
    include_bytes!("../shaders/bin/cs18.dxil"),
    include_bytes!("../shaders/bin/cs19.dxil"),
    include_bytes!("../shaders/bin/cs20.dxil"),
    include_bytes!("../shaders/bin/cs21.dxil"),
    include_bytes!("../shaders/bin/cs22.dxil"),
    include_bytes!("../shaders/bin/cs23.dxil"),
    include_bytes!("../shaders/bin/cs24.dxil"),
    include_bytes!("../shaders/bin/cs25.dxil"),
    include_bytes!("../shaders/bin/cs26.dxil"),
    include_bytes!("../shaders/bin/cs27.dxil"),
    include_bytes!("../shaders/bin/cs28.dxil"),
    include_bytes!("../shaders/bin/cs29.dxil"),
    include_bytes!("../shaders/bin/cs30.dxil"),
    include_bytes!("../shaders/bin/cs31.dxil"),
];
const GRAPH: &[u8] = include_bytes!("../shaders/bin/graph.dxil");

const GROUP: u32 = 64;
const SLOT: u32 = 256;
const NO_PARENT: u32 = u32::MAX;
const VARIANTS: u32 = 32;

// ---------------------------------------------------------------- workload

/// One dispatch: as the dispatch table (t0) holds it (`Desc` in graph.hlsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Desc {
    variant: u32,
    groups: u32,
    dispatch: u32,
    seed: u32,
    parent: u32,
    level: u32,
    pad: [u32; 2],
}

/// A leaf node's record (`LeafRec`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LeafRec {
    grid: [u32; 3],
    dispatch: u32,
    seed: u32,
    parent: u32,
    level: u32,
}

/// A fan-out node's record (`FanRec`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FanRec {
    grid: [u32; 3],
    first: u32,
    count: u32,
    level: u32,
}

/// A chain level (`Level`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Level {
    first: u32,
    count: u32,
    groups: u32,
    levels: u32,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

struct Workload {
    descs: Vec<Desc>,
    levels: Vec<Level>,
}

/// `n` dispatches over `pipelines` programs in runs of 1-7; with
/// `levels` > 1, cut into that many levels, each dispatch reading one of
/// the level before.
fn workload(n: u32, pipelines: u32, levels: u32, seed: u64) -> Workload {
    let mut r = Rng(seed);
    let mut descs = Vec::with_capacity(n as usize);
    let per = n.div_ceil(levels);
    let mut variant = 0;
    let mut left = 0;
    for i in 0..n {
        if left == 0 {
            variant = r.below(pipelines);
            left = 1 + r.below(7);
        }
        left -= 1;
        let groups = [1, 1, 1, 2, 4][r.below(5) as usize];
        let level = i / per;
        let parent = if level == 0 { NO_PARENT } else { (level - 1) * per + r.below(per) };
        descs.push(Desc { variant, groups, dispatch: i, seed: r.next(), parent, level, pad: [0; 2] });
    }
    let levels = (0..levels)
        .map(|l| {
            let first = l * per;
            let count = per.min(n - first);
            let groups = descs[first as usize..(first + count) as usize].iter().map(|d| d.groups).sum();
            Level { first, count, groups, levels }
        })
        .collect();
    Workload { descs, levels }
}

fn mix(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// `Work` of common.hlsli.
fn work(variant: u32, seed: u32, prev: u32, t: u32) -> u32 {
    let mut v = prev ^ seed.wrapping_add(t.wrapping_mul(0x9e37_79b9)) ^ variant.wrapping_mul(0x85eb_ca6b);
    for i in 0..4 + (variant & 7) {
        v = mix(v.wrapping_add(i.wrapping_mul(variant | 1)));
    }
    v
}

/// What the output buffer holds after `w` ran (dispatches in order, which
/// every level's dependencies allow).
fn reference(w: &Workload) -> Vec<u32> {
    let mut out = vec![0u32; w.descs.len() * SLOT as usize];
    for d in &w.descs {
        for t in 0..d.groups * GROUP {
            let prev = if d.parent == NO_PARENT { 0 } else { out[(d.parent * SLOT + t) as usize] };
            out[(d.dispatch * SLOT + t) as usize] = work(d.variant, d.seed, prev, t);
        }
    }
    out
}

// ---------------------------------------------------------------- D3D12

fn buffer(device: &ID3D12Device, size: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, uav: bool) -> Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain descriptors.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)? };
    Ok(out.unwrap())
}

fn upload<T: Copy>(device: &ID3D12Device, data: &[T]) -> Result<ID3D12Resource> {
    let bytes = size_of_val(data);
    let b = buffer(device, bytes as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
    let mut p = std::ptr::null_mut();
    // SAFETY: an upload buffer of at least `bytes`.
    unsafe {
        b.Map(0, None, Some(&mut p))?;
        std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), p.cast::<u8>(), bytes);
        b.Unmap(0, None);
    }
    Ok(b)
}

fn root_signature(device: &ID3D12Device) -> Result<ID3D12RootSignature> {
    let descriptor = |kind, register| D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: register, RegisterSpace: 0 } },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 4 } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
        descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut blob: Option<ID3DBlob> = None;
    let mut error: Option<ID3DBlob> = None;
    // SAFETY: plain descriptors; the blobs are read while held.
    unsafe {
        if let Err(e) = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(error.GetBufferPointer().cast::<u8>(), error.GetBufferSize());
                eprintln!("root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.unwrap();
        device.CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()))
    }
}

struct Gpu {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    list10: ID3D12GraphicsCommandList10,
    fence: ID3D12Fence,
    value: u64,
    event: windows::Win32::Foundation::HANDLE,
    stamps: ID3D12QueryHeap,
    stamp_back: ID3D12Resource,
    frequency: u64,
}

impl Gpu {
    fn begin(&self) -> Result<()> {
        // SAFETY: the list's last run finished ([`Gpu::run`] waits).
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None::<&ID3D12PipelineState>)
        }
    }

    /// Closes, runs and waits for the list.
    fn run(&mut self) -> Result<()> {
        // SAFETY: an open list of ours.
        unsafe {
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value)?;
            if self.fence.GetCompletedValue() < self.value {
                self.fence.SetEventOnCompletion(self.value, self.event)?;
                WaitForSingleObject(self.event, INFINITE);
            }
        }
        // SAFETY: a plain query.
        if let Err(e) = unsafe { self.device.GetDeviceRemovedReason() } {
            eprintln!("device removed: {e}");
            return Err(e);
        }
        Ok(())
    }

    fn stamp(&self, i: u32) {
        // SAFETY: an open list; our heap of two.
        unsafe { self.list.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, i) };
    }

    /// The milliseconds between the two stamps of the list that ran.
    fn stamps_ms(&self) -> Result<f64> {
        let mut p = std::ptr::null_mut();
        // SAFETY: a read-back buffer of two stamps, resolved by the list that ran.
        let t = unsafe {
            self.stamp_back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }), Some(&mut p))?;
            let t = std::slice::from_raw_parts(p.cast::<u64>(), 2).to_vec();
            self.stamp_back.Unmap(0, Some(&D3D12_RANGE::default()));
            t
        };
        Ok(t[1].wrapping_sub(t[0]) as f64 * 1e3 / self.frequency as f64)
    }

    fn resolve(&self) {
        // SAFETY: an open list; our heap and read-back buffer.
        unsafe { self.list.ResolveQueryData(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self.stamp_back, 0) };
    }

    fn uav_barrier(&self) {
        let b = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
        // SAFETY: an open list; a global UAV barrier names no resource.
        unsafe { self.list.ResourceBarrier(&[b]) };
    }
}

fn device(args: &Args) -> Result<(ID3D12Device, String)> {
    // SAFETY: plain factory and device calls.
    unsafe {
        if args.debug {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_ok()
                && let Some(d) = debug
            {
                d.EnableDebugLayer();
                println!("debug layer: on");
            }
        }
        let factory: IDXGIFactory4 = CreateDXGIFactory1()?;
        let adapter: IDXGIAdapter1 = if args.warp { factory.EnumWarpAdapter()? } else { factory.EnumAdapters1(args.adapter)? };
        let desc = adapter.GetDesc1()?;
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..len]);
        let mut device: Option<ID3D12Device> = None;
        // (11_0: a device under translation layers that report no 12_0;
        // work graphs need no feature level of their own.)
        if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
        }
        Ok((device.unwrap(), name))
    }
}

fn shader_model(device: &ID3D12Device) -> String {
    for sm in [0x69, 0x68, 0x67, 0x66, 0x65] {
        let mut d = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL(sm) };
        // SAFETY: a plain query.
        if unsafe { device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut d).cast(), size_of_val(&d) as u32) }.is_ok() {
            return format!("{}.{}", d.HighestShaderModel.0 >> 4, d.HighestShaderModel.0 & 15);
        }
    }
    "unknown".into()
}

// ---------------------------------------------------------------- graphs

fn graphs(pipelines: u32, levels: u32) -> Vec<GraphDesc> {
    let multi = GraphDesc {
        program: "multi".into(),
        entrypoints: (0..pipelines).map(|v| NodeId::new("Leaf", v)).collect(),
        nodes: Vec::new(),
    };
    let fanout = GraphDesc { program: "fanout".into(), entrypoints: vec![NodeId::new("root", 0)], nodes: Vec::new() };
    // Each level's nodes under names of their own (`Fan3`, `CLeaf3[v]`), not
    // indices of one name: the runtime takes the nodes of one name as one
    // node array, so `Fan[l]` -> `CLeaf[32 l + v]` -> `Fan[l + 1]` was a
    // cycle `Fan` -> `CLeaf` -> `Fan` (debug layer on WARP: "ExplicitlyDefinedNode[33]
    // "Fan[1]" is in a cycle"), and the state object E_INVALIDARG.
    let fan = |l: u32| NodeId::new(&format!("Fan{l}"), 0);
    let mut nodes = Vec::new();
    for l in 0..levels {
        let leaves = format!("CLeaf{l}");
        nodes.push(ShaderNode {
            shader: "fan".into(),
            rename: Some(fan(l)),
            outputs: vec![(0, NodeId::new(&leaves, 0))],
            local_root_index: None,
        });
        let next = if l + 1 < levels { fan(l + 1) } else { NodeId::new("Sink", 0) };
        for v in 0..VARIANTS {
            nodes.push(ShaderNode {
                shader: format!("cleaf_{v}"),
                rename: Some(NodeId::new(&leaves, v)),
                outputs: vec![(0, next.clone())],
                local_root_index: None,
            });
        }
    }
    let chain = GraphDesc { program: "chain".into(), entrypoints: vec![fan(0)], nodes };
    vec![multi, fanout, chain]
}

// ---------------------------------------------------------------- bench

struct Args {
    dispatches: u32,
    pipelines: u32,
    levels: u32,
    iters: u32,
    warp: bool,
    adapter: u32,
    debug: bool,
    only: Option<String>,
}

fn args() -> Args {
    let mut a = Args { dispatches: 3000, pipelines: 32, levels: 15, iters: 20, warp: false, adapter: 0, debug: false, only: None };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut num = || it.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| panic!("{k}: a number"));
        match k.as_str() {
            "--dispatches" => a.dispatches = num(),
            "--pipelines" => a.pipelines = num().clamp(1, VARIANTS),
            "--levels" => a.levels = num().clamp(1, 15),
            "--iters" => a.iters = num().max(1),
            "--adapter" => a.adapter = num(),
            "--warp" => a.warp = true,
            "--debug" => a.debug = true,
            "--only" => a.only = it.next(),
            _ => panic!("unknown option {k}"),
        }
    }
    a.dispatches = a.dispatches.clamp(a.levels.max(2), 64 * GROUP);
    a
}

struct Bufs {
    out: ID3D12Resource,
    zero: ID3D12Resource,
    back: ID3D12Resource,
    counters: ID3D12Resource,
    flat_table: ID3D12Resource,
    chain_table: ID3D12Resource,
    flat_levels: ID3D12Resource,
    chain_levels: ID3D12Resource,
    backing: Vec<ID3D12Resource>,
    out_bytes: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Dispatch,
    DispatchUav,
    GraphMulti,
    GraphFanout,
    DispatchChain,
    GraphChain,
}

impl Mode {
    const ALL: [Mode; 6] = [Mode::Dispatch, Mode::DispatchUav, Mode::GraphMulti, Mode::GraphFanout, Mode::DispatchChain, Mode::GraphChain];
    fn name(self) -> &'static str {
        match self {
            Mode::Dispatch => "dispatch",
            Mode::DispatchUav => "dispatch-uav",
            Mode::GraphMulti => "graph-multi",
            Mode::GraphFanout => "graph-fanout",
            Mode::DispatchChain => "dispatch-chain",
            Mode::GraphChain => "graph-chain",
        }
    }
    fn chain(self) -> bool {
        matches!(self, Mode::DispatchChain | Mode::GraphChain)
    }
    fn graph(self) -> Option<usize> {
        match self {
            Mode::GraphMulti => Some(0),
            Mode::GraphFanout => Some(1),
            Mode::GraphChain => Some(2),
            _ => None,
        }
    }
}

struct Bench<'a> {
    gpu: Gpu,
    root: ID3D12RootSignature,
    psos: Vec<ID3D12PipelineState>,
    so: exec::StateObject,
    bufs: Bufs,
    flat: &'a Workload,
    chain: &'a Workload,
    initialized: [bool; 3],
}

impl Bench<'_> {
    /// Records, runs and times one go of `mode`: (GPU ms, CPU µs to record).
    fn go(&mut self, mode: Mode) -> Result<(f64, f64)> {
        let g = &self.gpu;
        let b = &self.bufs;
        let w = if mode.chain() { self.chain } else { self.flat };
        g.begin()?;
        let list = &g.list;
        // SAFETY: an open list; every resource is ours and alive until the
        // list ran.
        unsafe {
            list.CopyBufferRegion(&b.out, 0, &b.zero, 0, b.out_bytes);
            list.CopyBufferRegion(&b.counters, 0, &b.zero, 0, 256);
            let to_uav = [&b.out, &b.counters].map(|r| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: ManuallyDrop::new(Some(r.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
                ..Default::default()
            });
            list.ResourceBarrier(&to_uav);
            for b in to_uav {
                let t = ManuallyDrop::into_inner(b.Anonymous.Transition);
                drop(ManuallyDrop::into_inner(t.pResource));
            }
            list.SetComputeRootSignature(&self.root);
            list.SetComputeRootUnorderedAccessView(1, b.out.GetGPUVirtualAddress());
            let (table, levels) = if mode.chain() { (&b.chain_table, &b.chain_levels) } else { (&b.flat_table, &b.flat_levels) };
            list.SetComputeRootShaderResourceView(2, table.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(3, levels.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(4, b.counters.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(5, b.out.GetGPUVirtualAddress());
        }
        g.stamp(0);
        let started = Instant::now();
        match mode.graph() {
            None => {
                let mut bound = u32::MAX;
                let mut level = 0;
                for d in &w.descs {
                    // SAFETY: as above.
                    unsafe {
                        if d.level != level {
                            g.uav_barrier();
                            level = d.level;
                        }
                        if d.variant != bound {
                            list.SetPipelineState(&self.psos[d.variant as usize]);
                            bound = d.variant;
                        }
                        let c = [d.dispatch, d.seed, d.parent, d.level];
                        list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                        list.Dispatch(d.groups, 1, 1);
                        if mode == Mode::DispatchUav {
                            g.uav_barrier();
                        }
                    }
                }
            }
            Some(i) => {
                let graph = &self.so.graphs[i];
                let backing = &b.backing[i];
                // SAFETY: as above; the backing buffer is the graph's.
                unsafe {
                    let range = D3D12_GPU_VIRTUAL_ADDRESS_RANGE { StartAddress: backing.GetGPUVirtualAddress(), SizeInBytes: backing.GetDesc().Width };
                    exec::set_program(&g.list10, graph, range, D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE::default(), !self.initialized[i]);
                }
                self.initialized[i] = true;
                match mode {
                    Mode::GraphMulti => {
                        let mut by: Vec<Vec<LeafRec>> = vec![Vec::new(); VARIANTS as usize];
                        for d in &w.descs {
                            by[d.variant as usize].push(LeafRec { grid: [d.groups, 1, 1], dispatch: d.dispatch, seed: d.seed, parent: d.parent, level: d.level });
                        }
                        let inputs: Vec<CpuInput> = by
                            .iter()
                            .enumerate()
                            .filter(|(_, r)| !r.is_empty())
                            .map(|(v, r)| {
                                let (entry, _) = graph.entry(&NodeId::new("Leaf", v as u32)).expect("Leaf is an entry");
                                CpuInput { entry, records: r.as_ptr().cast(), count: r.len() as u32, stride: size_of::<LeafRec>() as u32 }
                            })
                            .collect();
                        // SAFETY: the records live across the call.
                        unsafe { exec::dispatch_cpu(&g.list10, &inputs) };
                    }
                    _ => {
                        let n = if mode == Mode::GraphChain { w.levels[0].count } else { w.descs.len() as u32 };
                        let rec = FanRec { grid: [n.div_ceil(GROUP), 1, 1], first: 0, count: n, level: 0 };
                        let entry = if mode == Mode::GraphChain { NodeId::new("Fan0", 0) } else { NodeId::new("root", 0) };
                        let (entry, _) = graph.entry(&entry).expect("an entry");
                        let input = CpuInput { entry, records: (&raw const rec).cast(), count: 1, stride: size_of::<FanRec>() as u32 };
                        // SAFETY: the record lives across the call.
                        unsafe { exec::dispatch_cpu(&g.list10, &[input]) };
                    }
                }
            }
        }
        let cpu_us = started.elapsed().as_secs_f64() * 1e6;
        g.stamp(1);
        g.resolve();
        // SAFETY: as above.
        unsafe {
            let back = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: ManuallyDrop::new(Some(b.out.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
                ..Default::default()
            };
            list.ResourceBarrier(std::slice::from_ref(&back));
            let t = ManuallyDrop::into_inner(back.Anonymous.Transition);
            drop(ManuallyDrop::into_inner(t.pResource));
            list.CopyBufferRegion(&b.back, 0, &b.out, 0, b.out_bytes);
            let counters_back = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: ManuallyDrop::new(Some(b.counters.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_DEST,
                    }),
                },
                ..Default::default()
            };
            let out_back = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: ManuallyDrop::new(Some(b.out.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_DEST,
                    }),
                },
                ..Default::default()
            };
            let both = [counters_back, out_back];
            list.ResourceBarrier(&both);
            for b in both {
                let t = ManuallyDrop::into_inner(b.Anonymous.Transition);
                drop(ManuallyDrop::into_inner(t.pResource));
            }
        }
        self.gpu.run()?;
        Ok((self.gpu.stamps_ms()?, cpu_us))
    }

    fn check(&self, expected: &[u32]) -> Result<usize> {
        let mut p = std::ptr::null_mut();
        // SAFETY: the read-back buffer the last run copied into.
        let got = unsafe {
            self.bufs.back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: self.bufs.out_bytes as usize }), Some(&mut p))?;
            let got = std::slice::from_raw_parts(p.cast::<u32>(), expected.len()).to_vec();
            self.bufs.back.Unmap(0, Some(&D3D12_RANGE::default()));
            got
        };
        Ok(got.iter().zip(expected).filter(|(a, b)| a != b).count())
    }
}

/// Says which step failed, and every message the debug layer (`--debug`)
/// stored about it: an HRESULT alone does not say what was wrong.
fn failed(device: &ID3D12Device, step: &str, e: windows::core::Error) -> windows::core::Error {
    eprintln!("failed: {step}: {e}");
    let Ok(queue) = device.cast::<ID3D12InfoQueue>() else {
        eprintln!("  (no debug layer messages: run with --debug)");
        return e;
    };
    // SAFETY: plain queries of the queue; each message is read into a
    // buffer of the size the first call gives.
    unsafe {
        for i in 0..queue.GetNumStoredMessages() {
            let mut len = 0usize;
            if queue.GetMessage(i, None, &mut len).is_err() || len < size_of::<D3D12_MESSAGE>() {
                continue;
            }
            let mut buf = vec![0u64; len.div_ceil(8)];
            let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
            if queue.GetMessage(i, Some(m), &mut len).is_ok() {
                let m = &*m;
                let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                eprintln!(
                    "  d3d12 (severity {}, id {}): {}",
                    m.Severity.0,
                    m.ID.0,
                    String::from_utf8_lossy(text).trim_end_matches('\0')
                );
            }
        }
        queue.ClearStoredMessages();
    }
    e
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() -> Result<()> {
    let a = args();
    let (device, adapter) = device(&a)?;
    let tier = exec::tier(&device);
    println!("adapter: {adapter}");
    println!("shader model: {}; work graphs tier: {} (10 = 1.0)", shader_model(&device), tier.0);
    if tier.0 < D3D12_WORK_GRAPHS_TIER_1_0.0 {
        println!("work graphs: not supported on this device (needs the Agility SDK in .\\D3D12\\ and a driver with tier 1.0)");
        std::process::exit(2);
    }
    let flat = workload(a.dispatches, a.pipelines, 1, 0x5eed_1234_abcd_0001);
    let chain = workload(a.dispatches, a.pipelines, a.levels, 0x5eed_1234_abcd_0002);
    let switches = flat.descs.windows(2).filter(|p| p[0].variant != p[1].variant).count();
    println!(
        "work: {} dispatches, {} programs, {} program switches, {} groups of {GROUP}; chain: {} levels",
        a.dispatches,
        a.pipelines,
        switches,
        flat.descs.iter().map(|d| d.groups).sum::<u32>(),
        a.levels
    );

    let dev = &device;
    let step = |what: &'static str| move |e| failed(dev, what, e);
    let root = root_signature(&device).map_err(step("making the root signature"))?;
    let psos = CS[..a.pipelines as usize]
        .iter()
        .map(|cs| {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr().cast(), BytecodeLength: cs.len() },
                ..Default::default()
            };
            // SAFETY: plain descriptors.
            let p = unsafe { device.CreateComputePipelineState(&desc) };
            drop(ManuallyDrop::into_inner(desc.pRootSignature));
            p
        })
        .collect::<Result<Vec<ID3D12PipelineState>>>()
        .map_err(step("making the compute pipelines"))?;
    let device5: ID3D12Device5 = device.cast()?;
    let made = Instant::now();
    let so = exec::create(&device5, &[GRAPH], &root, &graphs(a.pipelines, a.levels))
        .map_err(step("making the work graph state object"))?;
    println!("state object: {} graphs made in {:.1} ms", so.graphs.len(), made.elapsed().as_secs_f64() * 1e3);
    let mut backing = Vec::new();
    for (g, name) in so.graphs.iter().zip(["multi", "fanout", "chain"]) {
        println!(
            "  {name}: backing memory min {} KiB, max {} KiB; {} entry points",
            g.memory.MinSizeInBytes >> 10,
            g.memory.MaxSizeInBytes >> 10,
            g.entrypoints.len()
        );
        let size = if g.memory.MaxSizeInBytes <= 64 << 20 { g.memory.MaxSizeInBytes } else { g.memory.MinSizeInBytes };
        backing.push(
            buffer(&device, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)
                .map_err(step("making a graph's backing memory"))?,
        );
    }

    let out_bytes = u64::from(a.dispatches) * u64::from(SLOT) * 4;
    let bufs = Bufs {
        out: buffer(&device, out_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?,
        zero: upload(&device, &vec![0u32; (out_bytes / 4) as usize])?,
        back: buffer(&device, out_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?,
        counters: buffer(&device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true)?,
        flat_table: upload(&device, &flat.descs)?,
        chain_table: upload(&device, &chain.descs)?,
        flat_levels: upload(&device, &flat.levels)?,
        chain_levels: upload(&device, &chain.levels)?,
        backing,
        out_bytes,
    };
    // SAFETY: plain object creation.
    let gpu = unsafe {
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None::<&ID3D12PipelineState>)?;
        list.Close()?;
        let list10: ID3D12GraphicsCommandList10 = list.cast()?;
        let mut stamps: Option<ID3D12QueryHeap> = None;
        device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut stamps)?;
        Gpu {
            frequency: queue.GetTimestampFrequency()?,
            fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
            event: CreateEventW(None, false, false, None)?,
            stamp_back: buffer(&device, 256, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?,
            stamps: stamps.unwrap(),
            value: 0,
            device: device.clone(),
            queue,
            allocator,
            list,
            list10,
        }
    };
    // Every buffer the runs copy into starts in the copy destination
    // state (counters and output: common decays to it on first copy).
    let expected_flat = reference(&flat);
    let expected_chain = reference(&chain);
    let mut bench = Bench { gpu, root, psos, so, bufs, flat: &flat, chain: &chain, initialized: [false; 3] };

    println!("mode,dispatches,gpu_ms_median,gpu_ms_min,cpu_record_us_median,wrong_words");
    let mut results = Vec::new();
    for mode in Mode::ALL {
        if a.only.as_deref().is_some_and(|o| o != mode.name()) {
            continue;
        }
        let expected = if mode.chain() { &expected_chain } else { &expected_flat };
        let mut gpu_ms = Vec::new();
        let mut cpu_us = Vec::new();
        let mut wrong = 0;
        for i in 0..3 + a.iters {
            let (g, c) = bench.go(mode).map_err(|e| failed(&device, mode.name(), e))?;
            if i == 0 || i == 2 + a.iters {
                wrong = wrong.max(bench.check(expected)?);
            }
            if i >= 3 {
                gpu_ms.push(g);
                cpu_us.push(c);
            }
        }
        let min = gpu_ms.iter().copied().fold(f64::INFINITY, f64::min);
        let med = median(&mut gpu_ms);
        let cpu = median(&mut cpu_us);
        println!("{},{},{med:.4},{min:.4},{cpu:.1},{wrong}", mode.name(), a.dispatches);
        results.push((mode, med, wrong));
    }
    let ms = |m: Mode| results.iter().find(|r| r.0 == m).map(|r| r.1);
    if let (Some(d), Some(g)) = (ms(Mode::Dispatch), ms(Mode::GraphMulti)) {
        println!("summary: independent: {} Dispatch() {d:.3} ms vs one DispatchGraph() {g:.3} ms ({:.2}x)", a.dispatches, d / g);
    }
    if let (Some(d), Some(g)) = (ms(Mode::Dispatch), ms(Mode::GraphFanout)) {
        println!("summary: independent, GPU fan-out: {d:.3} ms vs {g:.3} ms ({:.2}x)", d / g);
    }
    if let (Some(d), Some(g)) = (ms(Mode::DispatchChain), ms(Mode::GraphChain)) {
        println!("summary: {} levels: Dispatch() + UAV barriers {d:.3} ms vs one DispatchGraph() {g:.3} ms ({:.2}x)", a.levels, d / g);
    }
    let bad = results.iter().filter(|r| r.2 != 0).count();
    println!("verify: {} of {} modes match the CPU reference", results.len() - bad, results.len());
    // SAFETY: our event.
    unsafe { CloseHandle(bench.gpu.event)? };
    if bad != 0 {
        std::process::exit(1);
    }
    Ok(())
}
