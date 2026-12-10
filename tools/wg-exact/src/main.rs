//! wg-exact: the same set of independent dispatches of translated compute
//! programs, run as plain `Dispatch` calls and as one work graph launch
//! (`DispatchGraph` with a CPU record per dispatch into its own entry node),
//! and the two outputs compared bit for bit, and with a CPU model.
//!
//! The programs are synthetic console compute programs
//! (`crates/larp-wgnode/tests/support/programs.rs`) translated by larp's translator;
//! the nodes are made from the same containers (`larp_wgnode::node_of`),
//! bound exactly as the dispatches are: each
//! program's root signature serves as the local root signature of its
//! nodes, each dispatch's root arguments are its node's record in the local
//! root argument table, and the grid is the node's input record.
//!
//! Every dispatch writes one word per thread into a region of its own, so
//! the dispatches are independent (a dependence level). Also times both
//! ways with two GPU timestamps around the whole set (no per-dispatch
//! stamps), and the state object's creation on the CPU.
//!
//! Options: `--warp`, `--adapter N`, `--debug` (debug layer),
//! `--dispatches N` (400), `--iters N` (20), `--max-groups X` (8),
//! `--seed N`.
//!
//! `--tail P` times the shape of a frame's compute tail instead (no
//! correctness check: see [`tail`]): `P` distinct programs, each run 1 to 7
//! times in a row, mostly 1 to 8 groups (up to 64), and for levels of 8, 32,
//! 128 and 512 of those dispatches: the plain dispatches against one graph
//! with ONE node per program (its dispatches its records), the state
//! object's creation and backing memory. Exit 0: every word equal; 1: a mismatch; 2: no work graphs.
//! Opens no window. Needs the Agility SDK (1.613+; 620 exported) in
//! `.\D3D12\` next to the program.

use larp_shader as ls;

#[path = "../../../crates/larp-wgnode/tests/support/programs.rs"]
#[allow(dead_code)]
mod programs;

#[path = "../../../crates/larp-gpu/src/workgraph/exec.rs"]
#[allow(dead_code)]
mod exec;

use std::time::Instant;

use exec::{CpuInput, GraphDesc, Library, LocalRoot, NodeId, ShaderNode};
use ls::emit::HostShader;
use ls::native::RootType;
use programs::Kind;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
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

struct Args {
    warp: bool,
    adapter: u32,
    debug: bool,
    dispatches: u32,
    iters: u32,
    max_groups: u32,
    seed: u64,
    /// The tail timing instead: this many programs.
    tail: u32,
}

fn args() -> Args {
    let mut a = Args { warp: false, adapter: 0, debug: false, dispatches: 400, iters: 20, max_groups: 8, seed: 1, tail: 0 };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut num = || it.next().and_then(|v| v.parse::<u64>().ok()).expect("a number");
        match arg.as_str() {
            "--warp" => a.warp = true,
            "--debug" => a.debug = true,
            "--adapter" => a.adapter = num() as u32,
            "--dispatches" => a.dispatches = num() as u32,
            "--iters" => a.iters = num() as u32,
            "--max-groups" => a.max_groups = num() as u32,
            "--seed" => a.seed = num(),
            "--tail" => a.tail = num() as u32,
            other => panic!("unknown option {other}"),
        }
    }
    a
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

/// A program of the set: its kind, group, console wave, translation and node.
struct Program {
    name: String,
    kind: Kind,
    threads: [u32; 3],
    shader: HostShader,
    node: Vec<u8>,
}

/// One dispatch: its program, groups, key and output region (heap slot =
/// its index).
struct Dispatch {
    program: usize,
    groups: [u32; 3],
    key: u32,
    offset: u64,
    words: u64,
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
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain descriptors.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)? };
    Ok(out.unwrap())
}

/// The root parameters translated compute programs expect (as
/// `larp_shader::emit::host::Host::root_signature_for` declares them):
/// user data as root constants, then the root views by slot and kind.
fn params(s: &HostShader) -> Vec<D3D12_ROOT_PARAMETER1> {
    let mut params = vec![D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: ls::emit::USER_DATA_SPACE, Num32BitValues: s.user_data_dwords().max(1) },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    for (slot, kind) in views(s) {
        params.push(D3D12_ROOT_PARAMETER1 {
            ParameterType: match kind {
                1 => D3D12_ROOT_PARAMETER_TYPE_SRV,
                2 => D3D12_ROOT_PARAMETER_TYPE_UAV,
                _ => D3D12_ROOT_PARAMETER_TYPE_CBV,
            },
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 { ShaderRegister: u32::from(slot), RegisterSpace: ls::emit::ROOT_CBV_SPACE, Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        });
    }
    params
}

/// Root views (slot, kind: 0 CBV, 1 SRV, 2 UAV) by slot, then kind.
fn views(s: &HostShader) -> Vec<(u8, u8)> {
    let mut v: Vec<(u8, u8)> = s
        .root_cbvs
        .iter()
        .map(|&r| (r, 0))
        .chain(s.root_srvs.iter().map(|&r| (r, 1)))
        .chain(s.root_uavs.iter().map(|&r| (r, 2)))
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

fn root_signature(device: &ID3D12Device, params: &[D3D12_ROOT_PARAMETER1], flags: D3D12_ROOT_SIGNATURE_FLAGS) -> Result<ID3D12RootSignature> {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: if params.is_empty() { std::ptr::null() } else { params.as_ptr() },
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: flags,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    let mut error: Option<ID3DBlob> = None;
    // SAFETY: plain descriptors; the blobs are read while held.
    unsafe {
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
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

const HEAPS: D3D12_ROOT_SIGNATURE_FLAGS =
    D3D12_ROOT_SIGNATURE_FLAGS(D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED.0 | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED.0);

/// A local root argument: its byte offset in a record and what it is.
#[derive(Clone, Copy)]
enum Local {
    /// User data: `dwords` constants.
    Constants { at: u32, dwords: u32 },
    /// A root view: an 8-byte GPU address.
    View { at: u32, kind: u8, slot: u8 },
}

/// The record layout of a local root signature of `params`: in order, root
/// constants packed by the dword, root views (and descriptor tables) at the
/// next multiple of 8 bytes (DirectX-Specs Raytracing.md, "Shader table
/// memory initialization", which work graphs' local root arguments follow).
fn layout(s: &HostShader) -> (Vec<Local>, u32) {
    let mut at = 0u32;
    let dwords = s.user_data_dwords().max(1);
    let mut out = vec![Local::Constants { at, dwords }];
    at += 4 * dwords;
    for (slot, kind) in views(s) {
        at = at.next_multiple_of(8);
        out.push(Local::View { at, kind, slot });
        at += 8;
    }
    (out, at)
}

struct Gpu {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    value: u64,
    event: windows::Win32::Foundation::HANDLE,
    stamps: ID3D12QueryHeap,
    stamp_back: ID3D12Resource,
    frequency: u64,
}

impl Gpu {
    fn new(device: ID3D12Device) -> Result<Gpu> {
        // SAFETY: plain object creation.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.Close()?;
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            let mut stamps: Option<ID3D12QueryHeap> = None;
            device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut stamps)?;
            let stamp_back = buffer(&device, 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?;
            let frequency = queue.GetTimestampFrequency()?;
            Ok(Gpu { device, queue, allocator, list, fence, value: 0, event, stamps: stamps.unwrap(), stamp_back, frequency })
        }
    }

    fn begin(&self) -> Result<()> {
        // SAFETY: the list's last run finished (`run` waits).
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)
        }
    }

    fn run(&mut self) -> Result<()> {
        // SAFETY: a recorded list on its own queue; waited for in full.
        unsafe {
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value)?;
            if self.fence.GetCompletedValue() < self.value {
                self.fence.SetEventOnCompletion(self.value, self.event)?;
                WaitForSingleObject(self.event, INFINITE);
            }
            self.device.GetDeviceRemovedReason()
        }
    }

    fn stamp(&self, i: u32) {
        // SAFETY: an open list; our heap of two.
        unsafe { self.list.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, i) };
    }

    fn resolve(&self) {
        // SAFETY: an open list; our heap and read-back buffer.
        unsafe { self.list.ResolveQueryData(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self.stamp_back, 0) };
    }

    fn stamps_ms(&self) -> Result<f64> {
        let mut p = std::ptr::null_mut();
        // SAFETY: a read-back buffer of two stamps resolved by the list that ran.
        let t = unsafe {
            self.stamp_back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }), Some(&mut p))?;
            let t = std::slice::from_raw_parts(p.cast::<u64>(), 2).to_vec();
            self.stamp_back.Unmap(0, Some(&D3D12_RANGE::default()));
            t
        };
        Ok(t[1].wrapping_sub(t[0]) as f64 * 1e3 / self.frequency as f64)
    }

    /// Debug layer messages stored since the last call.
    fn messages(&self) -> Vec<String> {
        let mut out = Vec::new();
        let Ok(queue) = self.device.cast::<ID3D12InfoQueue>() else { return out };
        // SAFETY: each message is read into a buffer of the size the queue asks for.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut len = 0usize;
                let _ = queue.GetMessage(i, None, &mut len);
                let mut buf = vec![0u64; len.div_ceil(8)];
                let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(m), &mut len).is_ok() {
                    let m = &*m;
                    let bytes = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength.saturating_sub(1));
                    out.push(String::from_utf8_lossy(bytes).into_owned());
                }
            }
            queue.ClearStoredMessages();
        }
        out
    }
}

fn device(a: &Args) -> Result<(ID3D12Device, String)> {
    // SAFETY: plain factory and device calls.
    unsafe {
        if a.debug {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_ok()
                && let Some(d) = debug
            {
                d.EnableDebugLayer();
                println!("debug layer: on");
            }
        }
        let factory: IDXGIFactory4 = CreateDXGIFactory1()?;
        let adapter: IDXGIAdapter1 = if a.warp { factory.EnumWarpAdapter()? } else { factory.EnumAdapters1(a.adapter)? };
        let desc = adapter.GetDesc1()?;
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..len]);
        let mut device: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
        }
        Ok((device.unwrap(), name))
    }
}

/// The widest wave the device runs (`D3D12_OPTIONS1`).
fn max_wave(device: &ID3D12Device) -> u32 {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: a plain query.
    let ok = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o).cast(), size_of_val(&o) as u32) };
    if ok.is_ok() { o.WaveLaneCountMax } else { 32 }
}

// ---------------------------------------------------------------- the runs

struct Shared {
    heap: ID3D12DescriptorHeap,
    /// An empty sampler heap: translated programs' root signatures index
    /// the sampler heap directly, so one must be bound.
    samplers: ID3D12DescriptorHeap,
    /// The table lists (`SLOT_TABLES`): dword `i` is heap slot `i`.
    lists: ID3D12Resource,
    out: ID3D12Resource,
    back: ID3D12Resource,
    zeros: ID3D12Resource,
    scratch: ID3D12Resource,
    total: u64,
}

impl Shared {
    fn view_address(&self, kind: u8, slot: u8) -> u64 {
        // SAFETY: plain queries of live buffers.
        unsafe {
            match kind {
                2 => self.scratch.GetGPUVirtualAddress(),
                1 if slot == ls::emit::SLOT_TABLES => self.lists.GetGPUVirtualAddress(),
                1 if slot == ls::emit::SLOT_STRIDES => self.zeros.GetGPUVirtualAddress(),
                _ => self.zeros.GetGPUVirtualAddress(),
            }
        }
    }

    /// The output buffer zeroed (from `zeros`), before a run.
    fn clear(&self, list: &ID3D12GraphicsCommandList) {
        // SAFETY: an open list; both buffers live; `out` in UAV state, `zeros` in COMMON.
        unsafe {
            list.ResourceBarrier(&[transition(&self.out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)]);
            let mut at = 0;
            while at < self.total * 4 {
                let n = (self.total * 4 - at).min(1 << 16);
                list.CopyBufferRegion(&self.out, at, &self.zeros, 0, n);
                at += n;
            }
            list.ResourceBarrier(&[transition(&self.out, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        }
    }

    fn read_back(&self, list: &ID3D12GraphicsCommandList) {
        // SAFETY: an open list; both buffers live.
        unsafe {
            list.ResourceBarrier(&[transition(&self.out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&self.back, 0, &self.out, 0, self.total * 4);
            list.ResourceBarrier(&[transition(&self.out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        }
    }

    fn words(&self) -> Result<Vec<u32>> {
        let mut p = std::ptr::null_mut();
        // SAFETY: a read-back buffer of `total` words, written by the list that ran.
        unsafe {
            self.back.Map(0, None, Some(&mut p))?;
            let w = std::slice::from_raw_parts(p.cast::<u32>(), self.total as usize).to_vec();
            self.back.Unmap(0, Some(&D3D12_RANGE::default()));
            Ok(w)
        }
    }
}

fn transition(r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer the barrier never releases.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: from,
                StateAfter: to,
            }),
        },
    }
}

/// The user data dwords of dispatch `d` of program `p`, its view at heap
/// slot `slot`. A view table's dword is the byte offset of the table's list
/// in `t<SLOT_TABLES>` times 8 (`larp_shader::emit::SLOT_TABLES`); dispatch
/// `slot`'s list is dword `slot` of [`Shared::lists`].
fn user_data(p: &Program, d: &Dispatch, slot: u32) -> Vec<u32> {
    let mut ud = vec![0u32; p.shader.user_data_dwords().max(1) as usize];
    let values = programs::user_data(d.groups, d.key, slot);
    for u in &p.shader.user_data {
        ud[u.index as usize] = match (u.root, u.slot) {
            (RootType::Constants, 0) => values[u.dword as usize],
            (RootType::Table, 1) => slot * 4 * 8,
            _ => 0,
        };
    }
    ud
}

fn main() {
    std::process::exit(match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            3
        }
    });
}

fn run() -> Result<i32> {
    let a = args();
    let (device, name) = device(&a)?;
    println!("adapter: {name}");
    let tier = {
        let d5: ID3D12Device5 = device.cast()?;
        let _ = d5;
        exec::tier(&device)
    };
    println!("work graphs tier: {}", tier.0);
    if tier == D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED {
        return Ok(2);
    }
    let wave = max_wave(&device);
    ls::emit::set_host_max_wave(wave);
    println!("host wave: {wave}");
    if a.tail > 0 {
        return tail(&a, &device);
    }

    // The programs, translated with their nodes.
    let started = Instant::now();
    let mut progs = Vec::new();
    for (kind, kname) in [(Kind::Plain, "plain"), (Kind::Lds, "lds"), (Kind::Wave, "wave"), (Kind::Float, "float")] {
        for (threads, wave64) in [([64, 1, 1], false), ([8, 8, 1], false), ([4, 4, 4], false), ([256, 1, 1], false), ([32, 1, 1], false), ([64, 1, 1], true)] {
            let shader = programs::translate(&programs::program(kind, threads, wave64));
            let [x, y, z] = threads;
            let name = format!("{kname}_{x}x{y}x{z}{}", if wave64 { "_w64" } else { "" });
            let node = match larp_wgnode::node_of(&shader.dxil) {
                Ok(n) => n,
                Err(e) => {
                    println!("{name}: no node ({e}); left out");
                    continue;
                }
            };
            progs.push(Program { name, kind, threads, shader, node });
        }
    }
    println!("programs: {} translated with their nodes in {:.1} ms", progs.len(), started.elapsed().as_secs_f64() * 1e3);

    // The dispatches: each a program, a grid, a key and a region of its own.
    let mut rng = Rng(a.seed);
    let mut dispatches = Vec::new();
    let mut total = 0u64;
    for _ in 0..a.dispatches {
        let program = rng.below(progs.len() as u32) as usize;
        let groups = [1 + rng.below(a.max_groups), 1 + rng.below(3), 1 + rng.below(2)];
        let t: u32 = progs[program].threads.iter().product();
        let words = u64::from(groups.iter().product::<u32>() * t);
        dispatches.push(Dispatch { program, groups, key: rng.next(), offset: total, words });
        total += words.next_multiple_of(64);
    }
    println!("dispatches: {} over {} programs, {} words", dispatches.len(), progs.len(), total);

    // Shared resources: one raw UAV per dispatch over its region.
    let shared = {
        let out = buffer(&device, total * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true)?;
        let back = buffer(&device, total * 4, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?;
        let zeros = buffer(&device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false)?;
        let scratch = buffer(&device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true)?;
        // SAFETY: plain creation; the views name live buffers.
        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: dispatches.len() as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?
        };
        // SAFETY: as above.
        unsafe {
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            for (i, d) in dispatches.iter().enumerate() {
                let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV { FirstElement: d.offset, NumElements: d.words as u32, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                    },
                };
                device.CreateUnorderedAccessView(&out, None, Some(&uav), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + i * step });
            }
        }
        // SAFETY: plain creation.
        let samplers: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 16,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?
        };
        let slots: Vec<u32> = (0..dispatches.len() as u32).collect();
        let lists = buffer(&device, 4 * slots.len() as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
        // SAFETY: an upload buffer of a dword per slot.
        unsafe {
            let mut p = std::ptr::null_mut();
            lists.Map(0, None, Some(&mut p))?;
            std::ptr::copy_nonoverlapping(slots.as_ptr(), p.cast::<u32>(), slots.len());
            lists.Unmap(0, None);
        }
        Shared { heap, samplers, lists, out, back, zeros, scratch, total }
    };

    // Plain dispatches: the program's root signature (heaps directly
    // indexed), as larp binds a translated program.
    let mut pipes = Vec::new();
    for p in &progs {
        let root = root_signature(&device, &params(&p.shader), HEAPS)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: p.shader.dxil.as_ptr().cast(), BytecodeLength: p.shader.dxil.len() },
            ..Default::default()
        };
        // SAFETY: the description points at live data.
        let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&desc) }?;
        pipes.push((root, pso));
    }

    // The graph: one entry node per dispatch, a renamed copy of its
    // program's node, with the program's root signature as its local root
    // signature and its root arguments as its record of the table.
    let started = Instant::now();
    let global = root_signature(&device, &[], HEAPS)?;
    let mut libraries = Vec::new();
    let mut locals = Vec::new();
    let mut layouts = Vec::new();
    for (k, p) in progs.iter().enumerate() {
        let export = format!("p{k}");
        libraries.push(Library { dxil: &p.node, exports: vec![(export.clone(), "main".to_owned())] });
        let local = root_signature(&device, &params(&p.shader), D3D12_ROOT_SIGNATURE_FLAG_LOCAL_ROOT_SIGNATURE)?;
        locals.push(LocalRoot { root: local, exports: vec![export] });
        layouts.push(layout(&p.shader));
    }
    let stride = layouts.iter().map(|(_, size)| *size).max().unwrap_or(8).next_multiple_of(32);
    let max_grid = [a.max_groups, 3, 2];
    let graph = GraphDesc {
        program: "level".into(),
        entrypoints: (0..dispatches.len()).map(|i| NodeId::new(&format!("n{i}"), 0)).collect(),
        nodes: dispatches
            .iter()
            .enumerate()
            .map(|(i, d)| ShaderNode {
                shader: format!("p{}", d.program),
                rename: Some(NodeId::new(&format!("n{i}"), 0)),
                outputs: Vec::new(),
                local_root_index: Some(i as u32),
                max_grid: Some(max_grid),
                program_entry: true,
            })
            .collect(),
    };
    let d5: ID3D12Device5 = device.cast()?;
    let gpu_probe = Gpu::new(device.clone())?;
    let made = exec::create_with(&d5, &libraries, &global, &locals, std::slice::from_ref(&graph));
    let object = match made {
        Ok(o) => o,
        Err(e) => {
            eprintln!("state object: {e}");
            for m in gpu_probe.messages() {
                eprintln!("  debug: {m}");
            }
            return Err(e);
        }
    };
    let create_ms = started.elapsed().as_secs_f64() * 1e3;
    let g = &object.graphs[0];
    println!(
        "state object: {} nodes in {create_ms:.1} ms; backing memory {}..{} bytes; entries {}",
        dispatches.len(),
        g.memory.MinSizeInBytes,
        g.memory.MaxSizeInBytes,
        g.entrypoints.len()
    );
    if g.entrypoints.len() != dispatches.len() {
        eprintln!("entry points: {} of {}", g.entrypoints.len(), dispatches.len());
        return Ok(1);
    }
    let backing = buffer(&device, g.memory.MinSizeInBytes.max(256), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true)?;
    let table = buffer(&device, u64::from(stride) * dispatches.len() as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
    // SAFETY: an upload buffer of `stride` bytes per dispatch, written once here.
    unsafe {
        let mut p = std::ptr::null_mut();
        table.Map(0, None, Some(&mut p))?;
        let base = p.cast::<u8>();
        std::ptr::write_bytes(base, 0, stride as usize * dispatches.len());
        for (i, d) in dispatches.iter().enumerate() {
            let rec = base.add(i * stride as usize);
            let prog = &progs[d.program];
            for l in &layouts[d.program].0 {
                match *l {
                    Local::Constants { at, dwords } => {
                        let ud = user_data(prog, d, i as u32);
                        std::ptr::copy_nonoverlapping(ud.as_ptr().cast::<u8>(), rec.add(at as usize), 4 * dwords as usize);
                    }
                    Local::View { at, kind, slot } => rec.add(at as usize).cast::<u64>().write_unaligned(shared.view_address(kind, slot)),
                }
            }
        }
        table.Unmap(0, None);
    }
    let records: Vec<[u32; 3]> = dispatches.iter().map(|d| d.groups).collect();
    let entries: Vec<u32> = (0..dispatches.len())
        .map(|i| g.entry(&NodeId::new(&format!("n{i}"), 0)).map(|(e, _)| e).expect("an entry"))
        .collect();

    let mut gpu = gpu_probe;
    let heaps = [Some(shared.heap.clone()), Some(shared.samplers.clone())];
    let mut plain_ms = Vec::new();
    let mut graph_ms = Vec::new();
    let mut plain_words = Vec::new();
    let mut graph_words = Vec::new();
    for iter in 0..a.iters.max(1) + 1 {
        // Plain dispatches.
        gpu.begin()?;
        shared.clear(&gpu.list);
        // SAFETY: an open list; everything bound lives until the run ends.
        unsafe {
            gpu.list.SetDescriptorHeaps(&heaps);
            gpu.stamp(0);
            for (i, d) in dispatches.iter().enumerate() {
                let p = &progs[d.program];
                let (root, pso) = &pipes[d.program];
                gpu.list.SetComputeRootSignature(root);
                gpu.list.SetPipelineState(pso);
                let ud = user_data(p, d, i as u32);
                gpu.list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                for (k, (slot, kind)) in views(&p.shader).into_iter().enumerate() {
                    let param = 1 + k as u32;
                    let va = shared.view_address(kind, slot);
                    match kind {
                        0 => gpu.list.SetComputeRootConstantBufferView(param, va),
                        1 => gpu.list.SetComputeRootShaderResourceView(param, va),
                        _ => gpu.list.SetComputeRootUnorderedAccessView(param, va),
                    }
                }
                let [x, y, z] = d.groups;
                gpu.list.Dispatch(x, y, z);
            }
            gpu.stamp(1);
        }
        gpu.resolve();
        shared.read_back(&gpu.list);
        gpu.run()?;
        if iter > 0 {
            plain_ms.push(gpu.stamps_ms()?);
        }
        let words = shared.words()?;
        if iter == 0 {
            plain_words = words;
        } else if words != plain_words {
            println!("plain run {iter}: different words from the first run");
        }

        // One work graph launch.
        gpu.begin()?;
        shared.clear(&gpu.list);
        let list10: ID3D12GraphicsCommandList10 = gpu.list.cast()?;
        // SAFETY: an open list; the program's state object, backing memory
        // and table live until the run ends; the records are read by the call.
        unsafe {
            gpu.list.SetDescriptorHeaps(&heaps);
            gpu.list.SetComputeRootSignature(&global);
            gpu.stamp(0);
            exec::set_program(
                &list10,
                g,
                D3D12_GPU_VIRTUAL_ADDRESS_RANGE { StartAddress: backing.GetGPUVirtualAddress(), SizeInBytes: g.memory.MinSizeInBytes },
                D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE {
                    StartAddress: table.GetGPUVirtualAddress(),
                    SizeInBytes: u64::from(stride) * dispatches.len() as u64,
                    StrideInBytes: u64::from(stride),
                },
                true,
            );
            let inputs: Vec<CpuInput> = records
                .iter()
                .zip(&entries)
                .map(|(r, &entry)| CpuInput { entry, records: r.as_ptr().cast(), count: 1, stride: 12 })
                .collect();
            exec::dispatch_cpu(&list10, &inputs);
            gpu.stamp(1);
        }
        gpu.resolve();
        shared.read_back(&gpu.list);
        if let Err(e) = gpu.run() {
            for m in gpu.messages() {
                eprintln!("  debug: {m}");
            }
            return Err(e);
        }
        if iter > 0 {
            graph_ms.push(gpu.stamps_ms()?);
        }
        let words = shared.words()?;
        // The first run's words are compared (and every later run's must be
        // the same).
        if iter == 0 {
            graph_words = words;
        } else if words != graph_words {
            println!("graph run {iter}: different words from the first run");
        }
    }
    for m in gpu.messages() {
        println!("debug: {m}");
    }

    // Compare: the graph with the dispatches, word for word; the dispatches
    // with the CPU model where it is exact (not the wave program, whose
    // value takes the host's wave packing, nor the float one).
    let mut bad = 0u64;
    let mut model_bad = 0u64;
    // Per program: dispatches, words, graph != dispatch, dispatch != model.
    let mut per: Vec<[u64; 4]> = vec![[0; 4]; progs.len()];
    for d in &dispatches {
        let p = &progs[d.program];
        per[d.program][0] += 1;
        per[d.program][1] += d.words;
        let range = d.offset as usize..(d.offset + d.words) as usize;
        let (pw, gw) = (&plain_words[range.clone()], &graph_words[range]);
        let diff = pw.iter().zip(gw).filter(|(x, y)| x != y).count() as u64;
        if diff > 0 && bad == 0 {
            let first = pw.iter().zip(gw).position(|(x, y)| x != y).unwrap_or(0);
            eprintln!("MISMATCH {} groups {:?}: word {first}: dispatch {:#010x}, graph {:#010x}", p.name, d.groups, pw[first], gw[first]);
        }
        bad += diff;
        per[d.program][2] += diff;
        if !matches!(p.kind, Kind::Wave | Kind::Float) {
            let want = programs::expected(p.kind, p.threads, d.groups, d.key, wave);
            let m = want.iter().zip(pw).filter(|(x, y)| x != y).count() as u64;
            if m > 0 && model_bad == 0 {
                let first = want.iter().zip(pw).position(|(x, y)| x != y).unwrap_or(0);
                eprintln!("MODEL {} groups {:?}: word {first}: want {:#010x}, dispatch {:#010x}", p.name, d.groups, want[first], pw[first]);
            }
            model_bad += m;
            per[d.program][3] += m;
        }
    }
    for (p, [n, words, g, m]) in progs.iter().zip(&per) {
        let model = if matches!(p.kind, Kind::Wave | Kind::Float) { "-".to_owned() } else { m.to_string() };
        println!("program {:<20} dispatches {n:>4} words {words:>8} graph!=dispatch {g:>7} dispatch!=model {model:>7}", p.name);
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
    };
    let (pm, gm) = (median(&mut plain_ms), median(&mut graph_ms));
    let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "timing: {} dispatches: plain median {pm:.4} ms (min {:.4}), graph median {gm:.4} ms (min {:.4}), ratio {:.2}x",
        dispatches.len(),
        min(&plain_ms),
        min(&graph_ms),
        pm / gm
    );
    println!("verify: {} words, graph != dispatch: {bad}, dispatch != model: {model_bad}", shared.total);
    Ok(if bad == 0 && model_bad == 0 { 0 } else { 1 })
}

/// `--tail`: the design with one node per program in a level, timed on the
/// shape of the title's compute tail. Each node's local root arguments are
/// those of its program's first dispatch in the level (the per-dispatch
/// arguments in the record need the record-argument rewrite), so the
/// graph's dispatches share their program's output and key: a timing, not
/// a check of the words.
fn tail(a: &Args, device: &ID3D12Device) -> Result<i32> {
    let mut rng = Rng(a.seed);
    let kinds = [Kind::Plain, Kind::Lds, Kind::Float, Kind::Wave];
    let groups_of = [[64, 1, 1], [32, 1, 1], [8, 8, 1], [128, 1, 1], [256, 1, 1], [4, 4, 4]];
    let started = Instant::now();
    let mut progs = Vec::new();
    for v in 0..a.tail {
        let kind = kinds[(v % 4) as usize];
        let threads = groups_of[((v / 4) % 6) as usize];
        let shader = programs::translate(&programs::variant(kind, threads, false, v + 1));
        let Ok(node) = larp_wgnode::node_of(&shader.dxil) else { continue };
        progs.push(Program { name: format!("t{v}"), kind, threads, shader, node });
    }
    println!("tail: {} programs translated with their nodes in {:.0} ms", progs.len(), started.elapsed().as_secs_f64() * 1e3);
    // The dispatches: programs in turn, each 1 to 7 times; groups mostly 1
    // to 8, a fifth up to 64.
    let mut dispatches: Vec<(usize, [u32; 3])> = Vec::new();
    for (k, _) in progs.iter().enumerate() {
        for _ in 0..1 + rng.below(7) {
            let x = if rng.below(5) == 0 { 1 + rng.below(64) } else { 1 + rng.below(8) };
            dispatches.push((k, [x, 1 + rng.below(2), 1]));
        }
    }
    println!("tail: {} dispatches", dispatches.len());
    let heap_n = 1024u32;
    // SAFETY: plain creation.
    let (heap, samplers): (ID3D12DescriptorHeap, ID3D12DescriptorHeap) = unsafe {
        (
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: heap_n,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?,
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 16,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?,
        )
    };
    // Each heap slot a raw view of its own 1 MiB of one buffer.
    let region = 1u64 << 18;
    let out = buffer(device, region * 4 * u64::from(heap_n), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true)?;
    // SAFETY: views of a live buffer in our heap.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        for i in 0..heap_n as usize {
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV { FirstElement: i as u64 * region, NumElements: region as u32, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
                },
            };
            device.CreateUnorderedAccessView(&out, None, Some(&uav), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + i * step });
        }
    }
    let slots: Vec<u32> = (0..heap_n).collect();
    let lists = buffer(device, 4 * u64::from(heap_n), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
    let zeros = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false)?;
    let scratch = buffer(device, 1 << 16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true)?;
    // SAFETY: an upload buffer of a dword per slot.
    unsafe {
        let mut p = std::ptr::null_mut();
        lists.Map(0, None, Some(&mut p))?;
        std::ptr::copy_nonoverlapping(slots.as_ptr(), p.cast::<u32>(), slots.len());
        lists.Unmap(0, None);
    }
    let view = |kind: u8, slot: u8| -> u64 {
        // SAFETY: plain queries of live buffers.
        unsafe {
            match kind {
                2 => scratch.GetGPUVirtualAddress(),
                1 if slot == ls::emit::SLOT_TABLES => lists.GetGPUVirtualAddress(),
                _ => zeros.GetGPUVirtualAddress(),
            }
        }
    };
    let args = |p: &Program, groups: [u32; 3], i: usize| -> Vec<u32> {
        let d = Dispatch { program: 0, groups, key: i as u32 * 2_654_435_761, offset: 0, words: 0 };
        user_data(p, &d, i as u32 % heap_n)
    };
    let mut pipes = Vec::new();
    for p in &progs {
        let root = root_signature(device, &params(&p.shader), HEAPS)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: p.shader.dxil.as_ptr().cast(), BytecodeLength: p.shader.dxil.len() },
            ..Default::default()
        };
        // SAFETY: the description points at live data.
        let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&desc) }?;
        let local = root_signature(device, &params(&p.shader), D3D12_ROOT_SIGNATURE_FLAG_LOCAL_ROOT_SIGNATURE)?;
        pipes.push((root, pso, local, layout(&p.shader)));
    }
    let global = root_signature(device, &[], HEAPS)?;
    let d5: ID3D12Device5 = device.cast()?;
    let mut gpu = Gpu::new(device.clone())?;
    let heaps = [Some(heap.clone()), Some(samplers.clone())];
    for width in [8usize, 32, 128, 512] {
        let level = &dispatches[..width.min(dispatches.len())];
        // The level's programs in order of first use, each with its dispatches.
        let mut order: Vec<usize> = Vec::new();
        for (k, _) in level {
            if !order.contains(k) {
                order.push(*k);
            }
        }
        let started = Instant::now();
        let libraries: Vec<Library> = order
            .iter()
            .map(|&k| Library { dxil: &progs[k].node, exports: vec![(format!("p{k}"), "main".to_owned())] })
            .collect();
        let locals: Vec<LocalRoot> =
            order.iter().map(|&k| LocalRoot { root: pipes[k].2.clone(), exports: vec![format!("p{k}")] }).collect();
        let max_grid = [64, 2, 1];
        let graph = GraphDesc {
            program: "tail".into(),
            entrypoints: order.iter().map(|k| NodeId::new(&format!("q{k}"), 0)).collect(),
            nodes: order
                .iter()
                .enumerate()
                .map(|(n, &k)| ShaderNode {
                    shader: format!("p{k}"),
                    rename: Some(NodeId::new(&format!("q{k}"), 0)),
                    outputs: Vec::new(),
                    local_root_index: Some(n as u32),
                    max_grid: Some(max_grid),
                    program_entry: true,
                })
                .collect(),
        };
        let object = match exec::create_with(&d5, &libraries, &global, &locals, std::slice::from_ref(&graph)) {
            Ok(o) => o,
            Err(e) => {
                println!("tail width {width}: state object: {e}");
                for m in gpu.messages() {
                    println!("  debug: {m}");
                }
                continue;
            }
        };
        let create_ms = started.elapsed().as_secs_f64() * 1e3;
        let g = &object.graphs[0];
        let backing = buffer(device, g.memory.MinSizeInBytes.max(256), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true)?;
        let stride = order.iter().map(|&k| pipes[k].3.1).max().unwrap_or(8).next_multiple_of(32);
        let table = buffer(device, u64::from(stride) * order.len() as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
        // SAFETY: an upload buffer of `stride` bytes per node, written once here.
        unsafe {
            let mut p = std::ptr::null_mut();
            table.Map(0, None, Some(&mut p))?;
            let base = p.cast::<u8>();
            std::ptr::write_bytes(base, 0, stride as usize * order.len());
            for (n, &k) in order.iter().enumerate() {
                let rec = base.add(n * stride as usize);
                let first = level.iter().position(|(j, _)| *j == k).unwrap_or(0);
                for l in &pipes[k].3.0 {
                    match *l {
                        Local::Constants { at, dwords } => {
                            let ud = args(&progs[k], level[first].1, first);
                            std::ptr::copy_nonoverlapping(ud.as_ptr().cast::<u8>(), rec.add(at as usize), 4 * dwords as usize);
                        }
                        Local::View { at, kind, slot } => rec.add(at as usize).cast::<u64>().write_unaligned(view(kind, slot)),
                    }
                }
            }
            table.Unmap(0, None);
        }
        // Records by node, contiguous.
        let mut records: Vec<Vec<[u32; 3]>> = vec![Vec::new(); order.len()];
        for (k, groups) in level {
            let n = order.iter().position(|o| o == k).unwrap_or(0);
            records[n].push(*groups);
        }
        let entries: Vec<u32> = order.iter().map(|k| g.entry(&NodeId::new(&format!("q{k}"), 0)).map(|(e, _)| e).expect("an entry")).collect();
        let (mut plain_ms, mut graph_ms) = (Vec::new(), Vec::new());
        for iter in 0..a.iters.max(1) + 1 {
            gpu.begin()?;
            // SAFETY: an open list; everything bound lives until the run ends.
            unsafe {
                gpu.list.SetDescriptorHeaps(&heaps);
                gpu.stamp(0);
                let mut last = usize::MAX;
                for (i, (k, groups)) in level.iter().enumerate() {
                    let p = &progs[*k];
                    if *k != last {
                        gpu.list.SetComputeRootSignature(&pipes[*k].0);
                        gpu.list.SetPipelineState(&pipes[*k].1);
                        for (v, (slot, kind)) in views(&p.shader).into_iter().enumerate() {
                            let param = 1 + v as u32;
                            match kind {
                                0 => gpu.list.SetComputeRootConstantBufferView(param, view(kind, slot)),
                                1 => gpu.list.SetComputeRootShaderResourceView(param, view(kind, slot)),
                                _ => gpu.list.SetComputeRootUnorderedAccessView(param, view(kind, slot)),
                            }
                        }
                        last = *k;
                    }
                    let ud = args(p, *groups, i);
                    gpu.list.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
                    let [x, y, z] = *groups;
                    gpu.list.Dispatch(x, y, z);
                }
                gpu.stamp(1);
            }
            gpu.resolve();
            gpu.run()?;
            if iter > 0 {
                plain_ms.push(gpu.stamps_ms()?);
            }
            gpu.begin()?;
            let list10: ID3D12GraphicsCommandList10 = gpu.list.cast()?;
            // SAFETY: an open list; the state object, backing memory and table
            // live until the run ends; the records are read by the call.
            unsafe {
                gpu.list.SetDescriptorHeaps(&heaps);
                gpu.list.SetComputeRootSignature(&global);
                gpu.stamp(0);
                exec::set_program(
                    &list10,
                    g,
                    D3D12_GPU_VIRTUAL_ADDRESS_RANGE { StartAddress: backing.GetGPUVirtualAddress(), SizeInBytes: g.memory.MinSizeInBytes },
                    D3D12_GPU_VIRTUAL_ADDRESS_RANGE_AND_STRIDE {
                        StartAddress: table.GetGPUVirtualAddress(),
                        SizeInBytes: u64::from(stride) * order.len() as u64,
                        StrideInBytes: u64::from(stride),
                    },
                    true,
                );
                let inputs: Vec<CpuInput> = records
                    .iter()
                    .zip(&entries)
                    .map(|(r, &entry)| CpuInput { entry, records: r.as_ptr().cast(), count: r.len() as u32, stride: 12 })
                    .collect();
                exec::dispatch_cpu(&list10, &inputs);
                gpu.stamp(1);
            }
            gpu.resolve();
            if let Err(e) = gpu.run() {
                for m in gpu.messages() {
                    println!("  debug: {m}");
                }
                return Err(e);
            }
            if iter > 0 {
                graph_ms.push(gpu.stamps_ms()?);
            }
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
        };
        let (pm, gm) = (median(&mut plain_ms), median(&mut graph_ms));
        println!(
            "tail width {:>3}: {:>3} programs; plain median {pm:.4} ms, graph median {gm:.4} ms, ratio {:.2}x; state object {create_ms:.0} ms; backing {}..{} bytes",
            level.len(),
            order.len(),
            pm / gm,
            g.memory.MinSizeInBytes,
            g.memory.MaxSizeInBytes,
        );
    }
    for m in gpu.messages() {
        println!("debug: {m}");
    }
    Ok(0)
}
