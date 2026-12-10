//! sass-probe: what does the host driver make of a compute program's DXIL?
//!
//! For each DXIL container named (its root signature embedded, layout
//! `UAV(u0), RootConstants(num32BitConstants=4, b0)`), the probe makes a
//! compute pipeline, saves the driver's `GetCachedBlob` beside the output
//! (`<out>/<name>.blob`: on NVIDIA it carries the compiled machine code), and
//! times `--reps` dispatches of `--groups` 64-thread groups with GPU
//! timestamps. The root constants are `ka kb kc iters`.
//!
//! `sass-probe <out-dir> [--groups N] [--iters N] [--reps N] file.dxil...`
//! prints one CSV line per file: name, pipeline ms, blob bytes, median and
//! minimum GPU ms per dispatch.
//!
//! The driver keys its disk cache by the executable: run a fresh copy of
//! the probe under a new name for cold compiles.

use std::time::Instant;

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, bytes: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions; the out pointer is live.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }.expect("CreateCommittedResource");
    r.expect("a buffer")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = "sass-probe <out-dir> [--groups N] [--iters N] [--reps N] file.dxil...";
    let Some(out) = args.get(1).cloned() else {
        eprintln!("{usage}");
        std::process::exit(2);
    };
    let mut groups: u32 = 8192;
    let mut iters: u32 = 4096;
    let mut reps: u32 = 15;
    let mut files = Vec::new();
    let mut i = 2;
    while i < args.len() {
        let next = |i: usize| args.get(i + 1).and_then(|v| v.parse().ok()).expect(usage);
        match args[i].as_str() {
            "--groups" => (groups, i) = (next(i), i + 1),
            "--iters" => (iters, i) = (next(i), i + 1),
            "--reps" => (reps, i) = (next(i), i + 1),
            f => files.push(f.to_string()),
        }
        i += 1;
    }
    std::fs::create_dir_all(&out).expect("out dir");

    let mut dev: Option<ID3D12Device> = None;
    // SAFETY: the default adapter.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.expect("D3D12CreateDevice");
    let device = dev.expect("a device");
    // SAFETY: plain D3D12 object creation and recording with valid descriptions.
    unsafe {
        let qdesc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&qdesc).expect("queue");
        let freq = queue.GetTimestampFrequency().expect("timestamp frequency") as f64;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        list.Close().expect("close");
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let event = CreateEventW(None, false, false, None).expect("event");
        let mut fence_value = 0u64;

        let threads = u64::from(groups) * 64;
        let uav = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, threads * 4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let slots = 2 * (reps + 1);
        let qh_desc = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: slots, NodeMask: 0 };
        let mut qh: Option<ID3D12QueryHeap> = None;
        device.CreateQueryHeap(&qh_desc, &mut qh).expect("query heap");
        let qh = qh.expect("a query heap");
        let readback = buffer(&device, D3D12_HEAP_TYPE_READBACK, u64::from(slots) * 8, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

        let adapter = device.GetAdapterLuid();
        println!("device,luid={:x}:{:x},timestamp_hz={freq}", adapter.HighPart, adapter.LowPart);
        println!("name,pipeline_ms,blob_bytes,median_ms,min_ms,groups={groups},iters={iters},reps={reps}");
        for file in &files {
            let name = std::path::Path::new(file).file_stem().and_then(|s| s.to_str()).unwrap_or("x").to_string();
            let code = std::fs::read(file).expect("read dxil");
            let root: ID3D12RootSignature = match device.CreateRootSignature(0, &code) {
                Ok(r) => r,
                Err(e) => {
                    println!("{name},error root signature {:#010x}", e.code().0 as u32);
                    continue;
                }
            };
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            let start = Instant::now();
            let made: windows::core::Result<ID3D12PipelineState> = device.CreateComputePipelineState(&desc);
            let pipeline_ms = start.elapsed().as_secs_f64() * 1e3;
            let pso = match made {
                Ok(p) => p,
                Err(e) => {
                    println!("{name},error pipeline {:#010x}", e.code().0 as u32);
                    continue;
                }
            };
            let blob_len = match pso.GetCachedBlob() {
                Ok(b) => {
                    let bytes = std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize());
                    std::fs::write(format!("{out}/{name}.blob"), bytes).expect("write blob");
                    bytes.len()
                }
                Err(_) => 0,
            };

            alloc.Reset().expect("allocator reset");
            list.Reset(&alloc, &pso).expect("list reset");
            list.SetComputeRootSignature(&root);
            list.SetComputeRootUnorderedAccessView(0, uav.GetGPUVirtualAddress());
            let k: [u32; 4] = [0.75f32.to_bits(), 0.25f32.to_bits(), 1.0001f32.to_bits(), iters];
            list.SetComputeRoot32BitConstants(1, 4, k.as_ptr().cast(), 0);
            let barrier = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(Some(uav.clone())) }),
                },
                ..Default::default()
            };
            for r in 0..=reps {
                list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 2 * r);
                list.Dispatch(groups, 1, 1);
                list.ResourceBarrier(std::slice::from_ref(&barrier));
                list.EndQuery(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 2 * r + 1);
            }
            list.ResolveQueryData(&qh, D3D12_QUERY_TYPE_TIMESTAMP, 0, slots, &readback, 0);
            list.Close().expect("close");
            queue.ExecuteCommandLists(&[Some(list.cast().expect("list"))]);
            fence_value += 1;
            queue.Signal(&fence, fence_value).expect("signal");
            fence.SetEventOnCompletion(fence_value, event).expect("event");
            WaitForSingleObject(event, INFINITE);
            if let Err(e) = device.GetDeviceRemovedReason() {
                println!("{name},error device removed {:#010x}", e.code().0 as u32);
                return;
            }
            let mut p = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut p)).expect("map");
            let ts = std::slice::from_raw_parts(p.cast::<u64>(), slots as usize).to_vec();
            readback.Unmap(0, None);
            // Rep 0 is a warm-up.
            let mut ms: Vec<f64> = (1..=reps as usize).map(|r| (ts[2 * r + 1] - ts[2 * r]) as f64 / freq * 1e3).collect();
            ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("{name},{pipeline_ms:.2},{blob_len},{:.4},{:.4}", ms[ms.len() / 2], ms[0]);
        }
        let _ = CloseHandle(event);
    }
}
