//! bar-probe: is writing title data straight into card memory through the
//! BAR (D3D12 GPU upload heaps) faster or slower than the copy path, on this
//! machine? Headless D3D12, no window, a few seconds.
//!
//! The workload mirrors larp's fed graphics heap in the city (HOME-2977's
//! parts run on windy): 9,300 pieces of 3,200 bytes a frame at scattered
//! 256-byte-aligned offsets of a 174 MiB heap. Measured:
//! - CPU: writing them into upload memory (the copy path's staging), and
//!   into a GPU upload heap with `rep movsb` (what larpcity/larp#1931 does)
//!   and with 64-byte-line non-temporal stores; peak sequential writes; the
//!   same with the card busy (an idle card can drop its link speed); a
//!   CPU read of the BAR (which larp must never do), for scale.
//! - Copy path: recording 9,300 CopyBufferRegion calls on a copy list, and
//!   the copy queue's time to run them.
//! - GPU: a compute pass reading a default-heap buffer and a GPU upload
//!   heap buffer, sequentially and in scattered 4 KiB chunks, idle and
//!   while the CPU streams into the BAR.
//!
//! It never touches larp's files or caches. Run: `bar-probe.exe` with the
//! Agility `D3D12\` folder beside it (or without it, on the inbox runtime).

use std::time::Instant;

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{Interface, PCSTR, s};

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

const HEAP: usize = 0xae0_0000; // 174 MiB, the fed heap's size on windy
const PIECES: usize = 9300;
const PIECE: usize = 3200;
const REPS: usize = 9;

const SHADER: &str = r#"
RWByteAddressBuffer buf : register(u0);
RWByteAddressBuffer outb : register(u1);
cbuffer C : register(b0) { uint len; uint mode; uint groups; uint iters; };
[numthreads(256, 1, 1)]
void main(uint3 g : SV_GroupID, uint gi : SV_GroupIndex) {
    uint4 acc = 0;
    if (mode == 0) {
        uint stride = groups * 256 * 16;
        for (uint off = (g.x * 256 + gi) * 16; off < len; off += stride) {
            acc ^= buf.Load4(off);
        }
    } else {
        uint chunks = len / 4096;
        for (uint i = 0; i < iters; i++) {
            uint h = (g.x * iters + i) * 2654435761u;
            h ^= h >> 15;
            h *= 2246822519u;
            h ^= h >> 13;
            acc ^= buf.Load4((h % chunks) * 4096 + gi * 16);
        }
    }
    if (acc.x == 0x9e3779b9u && acc.y == 1u) {
        outb.Store(0, acc.z);
    }
}
"#;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn line(name: &str, ms: &[f64], bytes: usize) {
    let m = median(ms.to_vec());
    let best = ms.iter().cloned().fold(f64::INFINITY, f64::min);
    println!(
        "{name:<58} median {m:8.3} ms  best {best:8.3} ms  {:7.2} GB/s (median)",
        bytes as f64 / (m / 1e3) / 1e9
    );
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// `rep movsb`, as larp's in-place title read (`safecopy`) does it.
unsafe fn movsb(dst: *mut u8, src: *const u8, len: usize) {
    // SAFETY: the caller's ranges.
    unsafe {
        std::arch::asm!("rep movsb", inout("rdi") dst => _, inout("rsi") src => _, inout("rcx") len => _, options(nostack));
    }
}

/// Whole 64-byte lines with non-temporal stores (the destination and the
/// length 64-byte aligned), no read of the destination.
unsafe fn stream(dst: *mut u8, src: *const u8, len: usize) {
    use std::arch::x86_64::*;
    let mut i = 0;
    while i < len {
        // SAFETY: the caller's ranges; `dst + i` 16-byte aligned.
        unsafe {
            let a = _mm_loadu_si128(src.add(i).cast());
            let b = _mm_loadu_si128(src.add(i + 16).cast());
            let c = _mm_loadu_si128(src.add(i + 32).cast());
            let d = _mm_loadu_si128(src.add(i + 48).cast());
            _mm_stream_si128(dst.add(i).cast(), a);
            _mm_stream_si128(dst.add(i + 16).cast(), b);
            _mm_stream_si128(dst.add(i + 32).cast(), c);
            _mm_stream_si128(dst.add(i + 48).cast(), d);
        }
        i += 64;
    }
}

fn sfence() {
    // SAFETY: SSE.
    unsafe { std::arch::x86_64::_mm_sfence() };
}

fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, size: usize, uav: bool) -> (ID3D12Resource, *mut u8) {
    let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let state = match kind {
        D3D12_HEAP_TYPE_UPLOAD => D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_HEAP_TYPE_READBACK => D3D12_RESOURCE_STATE_COPY_DEST,
        _ => D3D12_RESOURCE_STATE_COMMON,
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }
        .unwrap_or_else(|e| panic!("buffer {kind:?} {size}: {e}"));
    let r = r.unwrap();
    let mut p = std::ptr::null_mut();
    if kind != D3D12_HEAP_TYPE_DEFAULT {
        let range = D3D12_RANGE { Begin: 0, End: 0 };
        let read = if kind == D3D12_HEAP_TYPE_READBACK { None } else { Some(&range as *const _) };
        // SAFETY: a mappable heap.
        unsafe { r.Map(0, read, Some(&mut p)) }.expect("Map");
    }
    (r, p.cast())
}

struct Gpu {
    device: ID3D12Device,
    direct: ID3D12CommandQueue,
    copy: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: std::cell::Cell<u64>,
}

impl Gpu {
    fn wait(&self, queue: &ID3D12CommandQueue) {
        let v = self.value.get() + 1;
        self.value.set(v);
        // SAFETY: our queue and fence.
        unsafe { queue.Signal(&self.fence, v) }.unwrap();
        // SAFETY: a plain query.
        while unsafe { self.fence.GetCompletedValue() } < v {
            std::hint::spin_loop();
        }
    }
    fn list(&self, kind: D3D12_COMMAND_LIST_TYPE) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
        // SAFETY: plain creation.
        unsafe {
            let a: ID3D12CommandAllocator = self.device.CreateCommandAllocator(kind).unwrap();
            let l: ID3D12GraphicsCommandList = self.device.CreateCommandList(0, kind, &a, None).unwrap();
            l.Close().unwrap();
            (a, l)
        }
    }
}

fn main() {
    let mut dev: Option<ID3D12Device> = None;
    // SAFETY: the default adapter.
    unsafe { windows::Win32::Graphics::Direct3D12::D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }
        .expect("D3D12CreateDevice");
    let device = dev.unwrap();
    let mut o16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    // SAFETY: a query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS16, (&raw mut o16).cast(), size_of_val(&o16) as u32)
    };
    let mut o3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
    // SAFETY: as above.
    let _ = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, (&raw mut o3).cast(), size_of_val(&o3) as u32) };
    println!(
        "bar-probe: GPUUploadHeapSupported={} (query {}), copy queue timestamps={}",
        o16.GPUUploadHeapSupported.as_bool(),
        if asked.is_ok() { "ok" } else { "failed" },
        o3.CopyQueueTimestampQueriesSupported.as_bool()
    );
    if !o16.GPUUploadHeapSupported.as_bool() {
        println!("no GPU upload heaps on this device/runtime: nothing to measure");
        return;
    }
    // SAFETY: plain creation.
    let (direct, copy, fence) = unsafe {
        (
            device
                .CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap(),
            device
                .CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
                .unwrap(),
            device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).unwrap(),
        )
    };
    let gpu = Gpu { device: device.clone(), direct, copy, fence, value: std::cell::Cell::new(0) };

    // Title memory stand-in and the pieces of a frame.
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut title = vec![0u8; HEAP];
    for c in title.chunks_mut(8) {
        let v = rng.next().to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
    let pieces: Vec<usize> = (0..PIECES).map(|_| (rng.next() as usize % ((HEAP - 4096) / 256)) * 256).collect();
    let frame_bytes = PIECES * PIECE;

    let (bar, bar_at) = buffer(&device, D3D12_HEAP_TYPE_GPU_UPLOAD, HEAP, true);
    let (card, _) = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, HEAP, true);
    let (up, up_at) = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, frame_bytes.next_multiple_of(1 << 16), false);
    let (out, _) = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 1 << 16, true);
    let t = title.as_ptr();

    println!("\n-- CPU writes, one frame of the fed heap: {PIECES} pieces x {PIECE} B = {:.1} MB, card idle --", frame_bytes as f64 / 1e6);
    let cpu_tests = |label: &str| {
        let mut ms = Vec::new();
        for _ in 0..REPS {
            let s = Instant::now();
            let mut at = 0;
            for &o in &pieces {
                // SAFETY: inside both buffers.
                unsafe { movsb(up_at.add(at), t.add(o), PIECE) };
                at += PIECE;
            }
            sfence();
            ms.push(s.elapsed().as_secs_f64() * 1e3);
        }
        line(&format!("{label}copy path: into UPLOAD heap (rep movsb)"), &ms, frame_bytes);
        let mut ms = Vec::new();
        for _ in 0..REPS {
            let s = Instant::now();
            for &o in &pieces {
                // SAFETY: inside both buffers.
                unsafe { movsb(bar_at.add(o), t.add(o), PIECE) };
            }
            sfence();
            ms.push(s.elapsed().as_secs_f64() * 1e3);
        }
        line(&format!("{label}direct: into GPU_UPLOAD BAR (rep movsb, #1931)"), &ms, frame_bytes);
        let mut ms = Vec::new();
        for _ in 0..REPS {
            let s = Instant::now();
            for &o in &pieces {
                // SAFETY: inside both buffers; 64-byte aligned.
                unsafe { stream(bar_at.add(o), t.add(o), PIECE) };
            }
            sfence();
            ms.push(s.elapsed().as_secs_f64() * 1e3);
        }
        line(&format!("{label}direct: into GPU_UPLOAD BAR (NT 64 B lines)"), &ms, frame_bytes);
        // A quarter of each piece's lines, scattered (a delta's writes).
        let mut ms = Vec::new();
        for _ in 0..REPS {
            let s = Instant::now();
            for (k, &o) in pieces.iter().enumerate() {
                for l in (0..PIECE / 64).filter(|l| (l + k) % 4 == 0) {
                    // SAFETY: as above.
                    unsafe { stream(bar_at.add(o + l * 64), t.add(o + l * 64), 64) };
                }
            }
            sfence();
            ms.push(s.elapsed().as_secs_f64() * 1e3);
        }
        line(&format!("{label}direct delta: 1/4 of lines scattered (NT 64 B)"), &ms, frame_bytes / 4);
    };
    cpu_tests("");

    println!("\n-- CPU sequential peak, 64 MiB --");
    let seq = 64 << 20;
    for (name, dst, nt) in [("UPLOAD heap, rep movsb", up_at, false), ("GPU_UPLOAD BAR, rep movsb", bar_at, false), ("GPU_UPLOAD BAR, NT", bar_at, true)] {
        let n = if dst == up_at { frame_bytes.min(seq) / 64 * 64 } else { seq };
        let mut ms = Vec::new();
        for _ in 0..REPS {
            let s = Instant::now();
            // SAFETY: inside both buffers.
            unsafe {
                if nt {
                    stream(dst, t, n)
                } else {
                    movsb(dst, t, n)
                }
            };
            sfence();
            ms.push(s.elapsed().as_secs_f64() * 1e3);
        }
        line(name, &ms, n);
    }
    {
        let n = 4 << 20;
        let mut sink = vec![0u8; n];
        let mut ms = Vec::new();
        for _ in 0..3 {
            let s = Instant::now();
            // SAFETY: inside both.
            unsafe { movsb(sink.as_mut_ptr(), bar_at, n) };
            ms.push(s.elapsed().as_secs_f64() * 1e3);
        }
        line("CPU READ of GPU_UPLOAD BAR, 4 MiB (larp never does this)", &ms, n);
        std::hint::black_box(&sink);
    }

    println!("\n-- copy path on the card: {PIECES} CopyBufferRegion UPLOAD -> DEFAULT on one copy list --");
    {
        let (alloc, list) = gpu.list(D3D12_COMMAND_LIST_TYPE_COPY);
        // SAFETY: plain creation.
        let qh: ID3D12QueryHeap = unsafe {
            let mut q: Option<ID3D12QueryHeap> = None;
            device
                .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut q)
                .ok();
            q
        }
        .unwrap_or_else(|| panic!("no copy queue timestamp heap"));
        let (rb, rb_at) = buffer(&device, D3D12_HEAP_TYPE_READBACK, 16, false);
        let freq = unsafe { gpu.copy.GetTimestampFrequency() }.unwrap() as f64;
        let (mut rec, mut exec, mut card_ms) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..REPS {
            // SAFETY: an idle allocator and list; live buffers.
            unsafe {
                alloc.Reset().unwrap();
                list.Reset(&alloc, None).unwrap();
                let s = Instant::now();
                list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                let mut at = 0u64;
                for &o in &pieces {
                    list.CopyBufferRegion(&card, o as u64, &up, at, PIECE as u64);
                    at += PIECE as u64;
                }
                list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                rec.push(s.elapsed().as_secs_f64() * 1e3);
                list.ResolveQueryData(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &rb, 0);
                let s = Instant::now();
                list.Close().unwrap();
                gpu.copy.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                exec.push(s.elapsed().as_secs_f64() * 1e3);
                gpu.wait(&gpu.copy);
                let ts = std::slice::from_raw_parts(rb_at.cast::<u64>(), 2);
                let mut p = std::ptr::null_mut();
                rb.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }), Some(&mut p)).unwrap();
                let ts2 = std::slice::from_raw_parts(p.cast::<u64>(), 2);
                card_ms.push((ts2[1].wrapping_sub(ts2[0])) as f64 / freq * 1e3);
                rb.Unmap(0, None);
                let _ = ts;
            }
        }
        line("CPU: record 9,300 CopyBufferRegion", &rec, frame_bytes);
        line("CPU: Close + ExecuteCommandLists", &exec, frame_bytes);
        line("card: the copy queue running them", &card_ms, frame_bytes);
    }

    println!("\n-- GPU reads: compute pass over {} MiB --", HEAP >> 20);
    let code = {
        let mut blob: Option<ID3DBlob> = None;
        let mut err: Option<ID3DBlob> = None;
        // SAFETY: the source lives through the call.
        let r = unsafe {
            D3DCompile(SHADER.as_ptr().cast(), SHADER.len(), PCSTR::null(), None, None, s!("main"), s!("cs_5_0"), 0, 0, &mut blob, Some(&mut err))
        };
        if let Err(e) = r {
            let msg = err
                .map(|b| unsafe { String::from_utf8_lossy(std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())).into_owned() })
                .unwrap_or_default();
            panic!("compile: {e} {msg}");
        }
        let b = blob.unwrap();
        // SAFETY: the blob's bytes.
        unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()).to_vec() }
    };
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 4 } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 1, RegisterSpace: 0 } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    // SAFETY: plain creation from live descriptions.
    let (root, pso) = unsafe {
        let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 3, pParameters: params.as_ptr(), ..Default::default() };
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
        let b = blob.unwrap();
        let root: ID3D12RootSignature =
            device.CreateRootSignature(0, std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())).unwrap();
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
            .unwrap();
        (root, pso)
    };
    // SAFETY: plain creation.
    let qh: ID3D12QueryHeap = unsafe {
        let mut q: Option<ID3D12QueryHeap> = None;
        device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut q).unwrap();
        q.unwrap()
    };
    let (rb, _) = buffer(&device, D3D12_HEAP_TYPE_READBACK, 16, false);
    let freq = unsafe { gpu.direct.GetTimestampFrequency() }.unwrap() as f64;
    let (alloc, list) = gpu.list(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let pass = |target: &ID3D12Resource, mode: u32, repeat: u32| -> f64 {
        let groups = 4096u32;
        let iters = 16u32;
        // SAFETY: an idle allocator and list; live objects.
        unsafe {
            alloc.Reset().unwrap();
            list.Reset(&alloc, None).unwrap();
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            let c = [HEAP as u32, mode, groups, iters];
            list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
            list.SetComputeRootUnorderedAccessView(1, target.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
            list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            for _ in 0..repeat {
                list.Dispatch(groups, 1, 1);
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
            }
            list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &rb, 0);
            list.Close().unwrap();
            gpu.direct.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            gpu.wait(&gpu.direct);
            let mut p = std::ptr::null_mut();
            rb.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }), Some(&mut p)).unwrap();
            let ts = std::slice::from_raw_parts(p.cast::<u64>(), 2);
            let ms = ts[1].wrapping_sub(ts[0]) as f64 / freq * 1e3 / f64::from(repeat);
            rb.Unmap(0, None);
            ms
        }
    };
    let random_bytes = 4096usize * 16 * 4096;
    for (name, target) in [("DEFAULT heap", &card), ("GPU_UPLOAD heap", &bar)] {
        pass(target, 0, 1);
        let seq: Vec<f64> = (0..REPS).map(|_| pass(target, 0, 4)).collect();
        line(&format!("card: sequential read, {name}"), &seq, HEAP);
        let rnd: Vec<f64> = (0..REPS).map(|_| pass(target, 1, 4)).collect();
        line(&format!("card: scattered 4 KiB reads, {name}"), &rnd, random_bytes);
    }

    println!("\n-- both at once: the CPU streams frames into the BAR while the card reads --");
    {
        let stop = std::sync::atomic::AtomicBool::new(false);
        let bar_addr = bar_at as usize;
        let t_addr = t as usize;
        let p2 = pieces.clone();
        std::thread::scope(|sc| {
            let stop = &stop;
            let h = sc.spawn(move || {
                let mut frames = Vec::new();
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let s = Instant::now();
                    for &o in &p2 {
                        // SAFETY: inside both buffers.
                        unsafe { stream((bar_addr + o) as *mut u8, (t_addr + o) as *const u8, PIECE) };
                    }
                    sfence();
                    frames.push(s.elapsed().as_secs_f64() * 1e3);
                }
                frames
            });
            for (name, target) in [("DEFAULT heap", &card), ("GPU_UPLOAD heap", &bar)] {
                let seq: Vec<f64> = (0..REPS).map(|_| pass(target, 0, 8)).collect();
                line(&format!("card: sequential read, {name}, CPU writing BAR"), &seq, HEAP);
                let rnd: Vec<f64> = (0..REPS).map(|_| pass(target, 1, 8)).collect();
                line(&format!("card: scattered 4 KiB reads, {name}, CPU writing BAR"), &rnd, random_bytes);
            }
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let frames = h.join().unwrap();
            if !frames.is_empty() {
                line("CPU: direct NT frame into BAR while the card reads", &frames, frame_bytes);
            }
        });
    }
    println!("\nbar-probe: done");
    let _ = (&gpu.device, &up);
}
