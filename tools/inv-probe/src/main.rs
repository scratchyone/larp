//! inv-probe (SCR-1655 red team): does the host GPU compute the same bits a
//! compile-time folder (or the console's rule) would? Synthetic kernels only.
//!
//! Two questions, each answered by bit-comparing the card's output with a
//! CPU reference over `--n` inputs:
//! - fold invariance (spec-jit, HOME-2987): a specialised pipeline whose
//!   driver folds `sqrt`, `rsqrt`, `1/x`, `x/y`, `exp2`, `log2`, `sin` of a
//!   literal on the CPU (correctly rounded, or near it) gets other bits than
//!   its unspecialised sibling that runs the op on the card, wherever the
//!   card's op is not correctly rounded. Every mismatch below is such a case.
//! - FMax/FMin zero order and NaN in context (`LARP_HOST_FLOAT`, HOME-3023):
//!   the kernels `maxz minz maxs clamp01 rcpmax` take inputs from
//!   {+0, -0, NaN, 1, -1, 2, -denorm, +denorm} and are compared with the
//!   console's rule (-0 orders below +0; a NaN operand gives the other one).
//!
//! `inv-probe <out-dir> [--n N] file.dxil...` (root signature embedded:
//! `UAV(u0), RootConstants(num32BitConstants=4, b0)`, constants
//! `ka=0.75 kb=0.25 kc=1.0001 n`). Prints one line per kernel; writes the raw
//! output to `<out-dir>/<name>.out`. Headless: no window.

use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

const ZT: [u32; 8] = [0x0000_0000, 0x8000_0000, 0x7fc0_0000, 0x3f80_0000, 0xbf80_0000, 0x4000_0000, 0x8000_0001, 0x0000_0001];

fn spread(id: u32) -> f32 {
    f32::from_bits(id.wrapping_mul(2_654_435_761) & 0x7fff_ffff)
}
fn spread2(id: u32) -> f32 {
    f32::from_bits((id ^ 0x9e37_79b9).wrapping_mul(40503) & 0x7fff_ffff)
}
fn tz(i: u32) -> f32 {
    f32::from_bits(ZT[(i & 7) as usize])
}
/// The console's maximum: a NaN operand gives the other; -0 below +0.
fn cmax(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == 0.0 && b == 0.0 {
        return f32::from_bits(a.to_bits() & b.to_bits());
    }
    if a > b { a } else { b }
}
fn cmin(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a == 0.0 && b == 0.0 {
        return f32::from_bits(a.to_bits() | b.to_bits());
    }
    if a < b { a } else { b }
}
fn r(x: f64) -> f32 {
    x as f32
}

/// The reference for kernel `name` at thread `id`; `None`: no reference.
fn reference(name: &str, id: u32) -> Option<f32> {
    let x = spread(id);
    Some(match name {
        "sqrt" => x.sqrt(),
        "rsqrt" => r(1.0 / f64::from(x).sqrt()),
        "rcp" => 1.0 / x,
        "div" => x / spread2(id),
        "divk" => x / 1.0001f32,
        "exp2" => r(f64::from(f32::from_bits(id.wrapping_mul(2_654_435_761) & 0x42ff_ffff)).exp2()),
        "log2" => r(f64::from(x).log2()),
        "sin" => r(f64::from(f32::from_bits(id.wrapping_mul(2_654_435_761) & 0x41ff_ffff)).sin()),
        "maxz" => cmax(tz(id), tz(id >> 3)),
        "minz" => cmin(tz(id), tz(id >> 3)),
        "maxs" => cmax(tz(id) * 0.75, tz(id >> 3) * 0.75),
        "clamp01" => {
            // med3(x, 0, 1) on the console: with a NaN, the least of the three.
            let v = tz(id);
            if v.is_nan() { 0.0 } else { cmin(cmax(v, 0.0), 1.0) }
        }
        "rcpmax" => 1.0 / cmax(tz(id), tz(id >> 3)),
        _ => return None,
    })
}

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
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions; the out pointer is live.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res) }.expect("CreateCommittedResource");
    res.expect("a buffer")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = "inv-probe <out-dir> [--n N] file.dxil...";
    let Some(out) = args.get(1).cloned() else {
        eprintln!("{usage}");
        std::process::exit(2);
    };
    let mut n: u32 = 1 << 22;
    let mut files = Vec::new();
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--n" {
            n = args.get(i + 1).and_then(|v| v.parse().ok()).expect(usage);
            i += 1;
        } else {
            files.push(args[i].clone());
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
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        list.Close().expect("close");
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let event = CreateEventW(None, false, false, None).expect("event");
        let mut fence_value = 0u64;
        let bytes = u64::from(n) * 4;
        let uav = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let readback = buffer(&device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        println!("kernel,inputs,compared,mismatches,examples(id:x->card/ref)");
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
            let pso: ID3D12PipelineState = match device.CreateComputePipelineState(&desc) {
                Ok(p) => p,
                Err(e) => {
                    println!("{name},error pipeline {:#010x}", e.code().0 as u32);
                    continue;
                }
            };
            alloc.Reset().expect("allocator reset");
            list.Reset(&alloc, &pso).expect("list reset");
            list.SetComputeRootSignature(&root);
            list.SetComputeRootUnorderedAccessView(0, uav.GetGPUVirtualAddress());
            let k: [u32; 4] = [0.75f32.to_bits(), 0.25f32.to_bits(), 1.0001f32.to_bits(), n];
            list.SetComputeRoot32BitConstants(1, 4, k.as_ptr().cast(), 0);
            list.Dispatch(n.div_ceil(64), 1, 1);
            let to_copy = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(uav.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
                ..Default::default()
            };
            list.ResourceBarrier(std::slice::from_ref(&to_copy));
            list.CopyBufferRegion(&readback, 0, &uav, 0, bytes);
            let back = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(uav.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
                ..Default::default()
            };
            list.ResourceBarrier(std::slice::from_ref(&back));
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
            let got = std::slice::from_raw_parts(p.cast::<u32>(), n as usize).to_vec();
            readback.Unmap(0, None);
            let raw: Vec<u8> = got.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(format!("{out}/{name}.out"), raw).expect("write out");
            let (mut compared, mut bad, mut ex) = (0u64, 0u64, Vec::new());
            for id in 0..n {
                let Some(want) = reference(&name, id) else { break };
                let card = f32::from_bits(got[id as usize]);
                if want.is_nan() && card.is_nan() {
                    compared += 1;
                    continue;
                }
                compared += 1;
                if card.to_bits() != want.to_bits() {
                    bad += 1;
                    if ex.len() < 6 {
                        ex.push(format!("{id}:{:08x}/{:08x}", card.to_bits(), want.to_bits()));
                    }
                }
            }
            println!("{name},{n},{compared},{bad},{}", ex.join(" "));
        }
        let _ = CloseHandle(event);
    }
}
