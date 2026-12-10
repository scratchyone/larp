//! `samplertest`: do cached blobs keep the static samplers they were made
//! with when another process created its samplers in another order?
//!
//! One graphics pipeline samples a 2x1, two-mip R32_FLOAT texture (mip 0:
//! 0 and 1; mip 1: 4) at uv (0.375, 0.5), lod 0.25, through three static
//! samplers: point (0), linear (0.25) and trilinear (1.1875), into a 1x1
//! RGBA32F target that is read back. `write <dir>` makes it cold and keeps
//! its `GetCachedBlob` blob and a serialized pipeline library; `read <dir>`
//! makes it cold, from the blob and from the library, after `--perturb N`
//! other static samplers if asked, and prints what each sampled.

use std::time::Instant;

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{HSTRING, Interface, PCSTR, s};

const HLSL: &str = r#"
Texture2D<float> t : register(t0);
SamplerState p : register(s0);
SamplerState l : register(s1);
SamplerState tri : register(s2);
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 xy = float2((id << 1) & 2, id & 2);
    return float4(xy * float2(2, -2) + float2(-1, 1), 0, 1);
}
float4 ps() : SV_Target {
    float2 uv = float2(0.375, 0.5);
    return float4(t.SampleLevel(p, uv, 0.25), t.SampleLevel(l, uv, 0.25), t.SampleLevel(tri, uv, 0.25), 1);
}
"#;

fn compile(entry: PCSTR, target: PCSTR) -> Vec<u8> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: a source string and live out pointers.
    unsafe {
        let r = D3DCompile(HLSL.as_ptr().cast(), HLSL.len(), None, None, None, entry, target, 0, 0, &mut code, Some(&mut errors));
        if let Err(e) = r {
            let text = errors
                .map(|b| String::from_utf8_lossy(std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())).into_owned())
                .unwrap_or_default();
            panic!("D3DCompile: {e} {text}");
        }
        let b = code.unwrap();
        std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()).to_vec()
    }
}

fn sampler(filter: D3D12_FILTER, register: u32) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: filter,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MipLODBias: 0.0,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        BorderColor: D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK,
        MinLOD: 0.0,
        MaxLOD: 1000.0,
        ShaderRegister: register,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }
}

fn root_signature(device: &ID3D12Device) -> ID3D12RootSignature {
    let range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        ..Default::default()
    };
    let params = [D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }];
    let samplers = [
        sampler(D3D12_FILTER_MIN_MAG_MIP_POINT, 0),
        sampler(D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT, 1),
        sampler(D3D12_FILTER_MIN_MAG_MIP_LINEAR, 2),
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 1,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 3,
        pStaticSamplers: samplers.as_ptr(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut blob = None;
    // SAFETY: a description of live arrays.
    unsafe {
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).expect("root signature");
        let b = blob.unwrap();
        device
            .CreateRootSignature(0, std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()))
            .expect("CreateRootSignature")
    }
}

struct Gpu {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: u64,
    event: HANDLE,
}

impl Gpu {
    fn wait(&mut self) {
        self.value += 1;
        // SAFETY: a live queue, fence and event.
        unsafe {
            self.queue.Signal(&self.fence, self.value).unwrap();
            self.fence.SetEventOnCompletion(self.value, self.event).unwrap();
            WaitForSingleObject(self.event, INFINITE);
        }
    }
}

fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain descriptions.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: size,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                state,
                None,
                &mut r,
            )
            .unwrap();
    }
    r.unwrap()
}

fn barrier(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: borrowed for the call, not released.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Draws once with `pso` and returns the four floats of the target.
fn draw(gpu: &mut Gpu, root: &ID3D12RootSignature, pso: &ID3D12PipelineState) -> [f32; 4] {
    let d = gpu.device.clone();
    // SAFETY: standard D3D12 setup and one draw, waited for.
    unsafe {
        let alloc: ID3D12CommandAllocator = d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = d.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        // The texture: 2x1, 2 mips.
        let mut tex: Option<ID3D12Resource> = None;
        let tdesc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 2,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 2,
            Format: DXGI_FORMAT_R32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        d.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &tdesc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut tex,
        )
        .unwrap();
        let tex = tex.unwrap();
        let upload = buffer(&d, D3D12_HEAP_TYPE_UPLOAD, 1024, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).unwrap();
        let f = p.cast::<f32>();
        *f = 0.0;
        *f.add(1) = 1.0;
        *f.add(128) = 4.0; // mip 1 at offset 512
        upload.Unmap(0, None);
        for (mip, offset, width) in [(0u32, 0u64, 2u32), (1, 512, 1)] {
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: offset,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R32_FLOAT,
                            Width: width,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: mip },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        list.ResourceBarrier(&[barrier(&tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)]);
        // The view.
        let heap: ID3D12DescriptorHeap = d
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap();
        d.CreateShaderResourceView(&tex, None, heap.GetCPUDescriptorHandleForHeapStart());
        // The target.
        let mut rt: Option<ID3D12Resource> = None;
        d.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 1,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            None,
            &mut rt,
        )
        .unwrap();
        let rt = rt.unwrap();
        let rtv_heap: ID3D12DescriptorHeap = d
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })
            .unwrap();
        let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
        d.CreateRenderTargetView(&rt, None, rtv);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetGraphicsRootSignature(root);
        list.SetPipelineState(pso);
        list.SetGraphicsRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
        list.RSSetViewports(&[D3D12_VIEWPORT { Width: 1.0, Height: 1.0, MaxDepth: 1.0, ..Default::default() }]);
        list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: 1, bottom: 1 }]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.DrawInstanced(3, 1, 0, 0);
        list.ResourceBarrier(&[barrier(&rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let back = buffer(&d, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_STATE_COPY_DEST);
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&rt),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&back),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        list.Close().unwrap();
        gpu.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        gpu.wait();
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).unwrap();
        let v = *p.cast::<[f32; 4]>();
        back.Unmap(0, None);
        v
    }
}

fn pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    vs: &[u8],
    ps: &[u8],
    cached: Option<&[u8]>,
) -> windows::core::Result<ID3D12PipelineState> {
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: borrowed for the call.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
        PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
    desc.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    if let Some(b) = cached {
        desc.CachedPSO = D3D12_CACHED_PIPELINE_STATE { pCachedBlob: b.as_ptr().cast(), CachedBlobSizeInBytes: b.len() };
    }
    // SAFETY: a description of live data.
    let r = unsafe { device.CreateGraphicsPipelineState(&desc) };
    std::mem::forget(desc.pRootSignature.take());
    r
}

pub fn run(device: &ID3D12Device, args: &[String], perturb: Option<ID3D12RootSignature>) {
    let (Some(step), Some(dir)) = (args.first(), args.get(1)) else {
        eprintln!("samplertest write|read <dir>");
        return;
    };
    let _ = std::fs::create_dir_all(dir);
    // SAFETY: plain object creation.
    let mut gpu = unsafe {
        Gpu {
            device: device.clone(),
            queue: device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap(),
            fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(),
            value: 0,
            event: CreateEventW(None, false, false, None).unwrap(),
        }
    };
    let vs = compile(s!("vs"), s!("vs_5_1"));
    let ps = compile(s!("ps"), s!("ps_5_1"));
    let root = root_signature(device);
    let expect = [0.0f32, 0.25, 1.1875];
    let say = |what: &str, ms: f64, r: windows::core::Result<[f32; 4]>| match r {
        Ok(v) => {
            let ok = (0..3).all(|i| (v[i] - expect[i]).abs() < 1e-3);
            println!(
                "samplertest,{what},{ms:.2} ms,point {:.4} linear {:.4} trilinear {:.4},{}",
                v[0],
                v[1],
                v[2],
                if ok { "correct" } else { "WRONG" }
            );
        }
        Err(e) => println!("samplertest,{what},{ms:.2} ms,{:#010x},refused", e.code().0 as u32),
    };
    let blob_file = format!("{dir}/sampler.blob");
    let lib_file = format!("{dir}/sampler.plib");
    let name = HSTRING::from("samplertest");
    let mut timed = |what: &str, cached: Option<&[u8]>, lib: Option<&ID3D12PipelineLibrary1>| {
        let t = Instant::now();
        let made = match lib {
            Some(lib) => pipeline_from_library(lib, &name, device, &root, &vs, &ps),
            None => pipeline(device, &root, &vs, &ps, cached),
        };
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let out = made.as_ref().map(|p| draw(&mut gpu, &root, p)).map_err(|e| e.clone());
        say(what, ms, out);
        made.ok()
    };
    match step.as_str() {
        "write" => {
            let pso = timed("cold (writer)", None, None).expect("the pipeline");
            // SAFETY: plain calls on live objects.
            unsafe {
                let b = pso.GetCachedBlob().unwrap();
                std::fs::write(&blob_file, std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())).unwrap();
                let lib = super::empty_library(device);
                lib.StorePipeline(&name, &pso).unwrap();
                let mut buf = vec![0u8; lib.GetSerializedSize()];
                lib.Serialize(&mut buf).unwrap();
                std::fs::write(&lib_file, buf).unwrap();
            }
            println!("samplertest,written,{dir}");
        }
        "read" => {
            println!("samplertest,perturbed,{}", perturb.is_some());
            let blob = std::fs::read(&blob_file).expect("the blob (run write first)");
            timed("from CachedPSO blob", Some(&blob), None);
            let lib_bytes = std::fs::read(&lib_file).expect("the library");
            // SAFETY: the bytes outlive the library.
            let lib: windows::core::Result<ID3D12PipelineLibrary1> =
                unsafe { device.cast::<ID3D12Device1>().unwrap().CreatePipelineLibrary(&lib_bytes) };
            match lib {
                Ok(lib) => {
                    timed("from pipeline library", None, Some(&lib));
                }
                Err(e) => println!("samplertest,library refused,{:#010x}", e.code().0 as u32),
            }
            timed("cold (reader control)", None, None);
        }
        _ => eprintln!("samplertest write|read <dir>"),
    }
    drop(perturb);
    // SAFETY: our own event.
    unsafe {
        let _ = CloseHandle(gpu.event);
    }
}

fn pipeline_from_library(
    lib: &ID3D12PipelineLibrary1,
    name: &HSTRING,
    _device: &ID3D12Device,
    root: &ID3D12RootSignature,
    vs: &[u8],
    ps: &[u8],
) -> windows::core::Result<ID3D12PipelineState> {
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: borrowed for the call.
        pRootSignature: unsafe { std::mem::transmute_copy(root) },
        VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
        PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
    desc.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    // SAFETY: a description of live data.
    let r = unsafe { lib.LoadGraphicsPipeline(name, &desc) };
    std::mem::forget(desc.pRootSignature.take());
    r
}
