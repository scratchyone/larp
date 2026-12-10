//! The shipping D3D12 composite, as the reference for matched captures.
//!
//! Every piece that decides the pixels is `larp-gpu`'s own: the HLSL text of
//! `planes.rs` compiled at run time by the system's `d3dcompiler_47`
//! (`D3DCompile`, name "larp", flags 0, `vs_5_1` / `ps_5_1`), `Pass::new`'s
//! root signature and static sampler, `Pass::make`'s pipeline state, and
//! `Composer::record` / `draw`'s descriptors, constants, clears, viewports
//! and intermediate fp16 targets. Only the device set-up around it (an
//! off-screen back buffer, upload and readback) is this module's.

use anyhow::{Context, Result, anyhow, bail};
use windows::Win32::Foundation::{CloseHandle, RECT};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_DESC1, IDXGIAdapter1, IDXGIFactory4};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{Interface, PCSTR, s};

use crate::conform::{Case, PlaneFormat, PlaneSpec, cases, texels};
use crate::planes::{self, Placement, aspect_viewport_for};

const CONSTANTS: u32 = 22;

fn dxgi(f: PlaneFormat) -> DXGI_FORMAT {
    DXGI_FORMAT(f.dxgi() as i32)
}

fn blob(b: &ID3DBlob) -> &[u8] {
    unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()) }
}

/// `larp-gpu` `host::compile`, unchanged.
fn compile(source: &str, entry: PCSTR, target: PCSTR) -> Result<Vec<u8>> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    let r = unsafe {
        D3DCompile(source.as_ptr().cast(), source.len(), s!("larp"), None, None, entry, target, 0, 0, &mut code, Some(&mut errors))
    };
    if let Err(e) = r {
        let text = errors.as_ref().map(|e| String::from_utf8_lossy(blob(e)).into_owned()).unwrap_or_default();
        bail!("D3DCompile: {e} {text}");
    }
    Ok(blob(&code.context("no code")?).to_vec())
}

fn uav_barrier(r: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: unsafe { std::mem::transmute_copy(r) } }),
        },
    }
}

fn transition(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

struct Gpu {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    value: u64,
    root: ID3D12RootSignature,
    vs: Vec<u8>,
    ps: Vec<u8>,
    rtv: ID3D12DescriptorHeap,
    rtv_step: u32,
    srv_step: u32,
}

fn tex_desc(format: DXGI_FORMAT, w: u32, h: u32, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(w),
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    }
}

fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    }
}

impl Gpu {
    fn new() -> Result<(Self, String)> {
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1()?;
            let adapter: IDXGIAdapter1 = if std::env::var("PRESENT_REF_WARP").is_ok_and(|v| v == "1") {
                factory.EnumWarpAdapter()?
            } else {
                factory.EnumAdapters1(0)?
            };
            let ad: DXGI_ADAPTER_DESC1 = adapter.GetDesc1()?;
            let len = ad.Description.iter().position(|&c| c == 0).unwrap_or(ad.Description.len());
            let name = String::from_utf16_lossy(&ad.Description[..len]);
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
            let device = device.context("no device")?;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            list.Close()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let root = root_signature(&device)?;
            let source = crate::shaders::planes_source().context("planes.rs SOURCE")?;
            let vs = compile(source, s!("corner"), s!("vs_5_1"))?;
            let ps = compile(source, s!("texel"), s!("ps_5_1"))?;
            let rtv: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 4,
                ..Default::default()
            })?;
            let rtv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
            let srv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            Ok((Self { device, queue, alloc, list, fence, value: 0, root, vs, ps, rtv, rtv_step, srv_step }, name))
        }
    }

    fn pipeline(&self, format: DXGI_FORMAT) -> Result<ID3D12PipelineState> {
        let code = |b: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr().cast(), BytecodeLength: b.len() };
        let mut blending = D3D12_BLEND_DESC::default();
        blending.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        let mut targets = [DXGI_FORMAT_UNKNOWN; 8];
        targets[0] = format;
        Ok(unsafe {
            self.device.CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                VS: code(&self.vs),
                PS: code(&self.ps),
                BlendState: blending,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: targets,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            })?
        })
    }

    fn committed(&self, heap: D3D12_HEAP_TYPE, desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES, clear: Option<&D3D12_CLEAR_VALUE>) -> Result<ID3D12Resource> {
        let mut r: Option<ID3D12Resource> = None;
        unsafe {
            self.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                desc,
                state,
                clear.map(|c| c as *const _),
                &mut r,
            )?;
        }
        r.context("no resource")
    }

    fn submit(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList) -> Result<()>) -> Result<()> {
        unsafe {
            self.alloc.Reset()?;
            self.list.Reset(&self.alloc, None)?;
            record(&self.list)?;
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value)?;
            if self.fence.GetCompletedValue() < self.value {
                let event = CreateEventW(None, false, false, None)?;
                self.fence.SetEventOnCompletion(self.value, event)?;
                WaitForSingleObject(event, INFINITE);
                CloseHandle(event)?;
            }
        }
        Ok(())
    }

    fn upload_plane(&mut self, p: &PlaneSpec) -> Result<ID3D12Resource> {
        self.upload_plane_bytes(p, &texels(p))
    }

    /// A texture holding `data`, read back after `state` (left in COPY_SOURCE).
    fn read_texture(&mut self, t: &ID3D12Resource, desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES, bpt: u32) -> Result<Vec<u8>> {
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0;
        unsafe { self.device.GetCopyableFootprints(desc, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total)) };
        let rb = self.committed(D3D12_HEAP_TYPE_READBACK, &buffer_desc(total), D3D12_RESOURCE_STATE_COPY_DEST, None)?;
        self.submit(|l| unsafe {
            l.ResourceBarrier(&[transition(t, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&rb),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(t),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            Ok(())
        })?;
        let row = (desc.Width as u32 * bpt) as usize;
        let mut bytes = Vec::with_capacity(row * desc.Height as usize);
        unsafe {
            let mut ptr = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut ptr))?;
            for y in 0..desc.Height as usize {
                bytes.extend_from_slice(std::slice::from_raw_parts(ptr.cast::<u8>().add(fp.Offset as usize + y * fp.Footprint.RowPitch as usize), row));
            }
            rb.Unmap(0, None);
        }
        Ok(bytes)
    }

    fn upload_plane_bytes(&mut self, p: &PlaneSpec, data: &[u8]) -> Result<ID3D12Resource> {
        let desc = tex_desc(dxgi(p.format), p.width, p.height, D3D12_RESOURCE_FLAG_NONE);
        let tex = self.committed(D3D12_HEAP_TYPE_DEFAULT, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None)?;
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0;
        unsafe { self.device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total)) };
        let up = self.committed(D3D12_HEAP_TYPE_UPLOAD, &buffer_desc(total), D3D12_RESOURCE_STATE_GENERIC_READ, None)?;
        let row = (p.width * p.format.bytes()) as usize;
        unsafe {
            let mut ptr = std::ptr::null_mut();
            up.Map(0, None, Some(&mut ptr))?;
            for y in 0..p.height as usize {
                std::ptr::copy_nonoverlapping(data[y * row..].as_ptr(), ptr.cast::<u8>().add(fp.Offset as usize + y * fp.Footprint.RowPitch as usize), row);
            }
            up.Unmap(0, None);
        }
        self.submit(|l| unsafe {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&up),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[transition(&tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE)]);
            Ok(())
        })?;
        Ok(tex)
    }

    fn rtv(&self, index: usize, r: &ID3D12Resource) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let h = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: unsafe { self.rtv.GetCPUDescriptorHandleForHeapStart() }.ptr + index * self.rtv_step as usize,
        };
        unsafe { self.device.CreateRenderTargetView(r, None, h) };
        h
    }
}

/// `larp-gpu` `planes::Pass::new`'s root signature, unchanged.
fn root_signature(device: &ID3D12Device) -> Result<ID3D12RootSignature> {
    let range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 2,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    };
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: CONSTANTS },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
    ];
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        MaxLOD: f32::MAX,
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        ..Default::default()
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 1,
        pStaticSamplers: &sampler,
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    unsafe {
        let mut b: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut b, None)?;
        Ok(device.CreateRootSignature(0, blob(&b.context("no root blob")?))?)
    }
}

struct Src<'a> {
    tex: &'a ID3D12Resource,
    spec: PlaneSpec,
}

fn capture(gpu: &mut Gpu, case: &Case) -> Result<Vec<u8>> {
    let [w, h] = case.size;
    let out = dxgi(case.out);
    let back_desc = tex_desc(out, w, h, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let back = gpu.committed(D3D12_HEAP_TYPE_DEFAULT, &back_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let base_tex = gpu.upload_plane(&case.base)?;
    let overlay_tex = case.overlays.iter().map(|o| gpu.upload_plane(o)).collect::<Result<Vec<_>>>()?;
    let last = gpu.pipeline(out)?;
    let mid = if case.overlays.len() > 1 { Some(gpu.pipeline(DXGI_FORMAT_R16G16B16A16_FLOAT)?) } else { None };
    // Composer::prepare: one SRV pair per draw, at most two fp16 scratch targets.
    let draws = case.overlays.len().max(1);
    let views: ID3D12DescriptorHeap = unsafe {
        gpu.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: (draws * 2) as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?
    };
    let scratch = (0..case.overlays.len().saturating_sub(1).min(2))
        .map(|_| {
            gpu.committed(
                D3D12_HEAP_TYPE_DEFAULT,
                &tex_desc(DXGI_FORMAT_R16G16B16A16_FLOAT, w, h, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                None,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0;
    unsafe { gpu.device.GetCopyableFootprints(&back_desc, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total)) };
    let rb = gpu.committed(D3D12_HEAP_TYPE_READBACK, &buffer_desc(total), D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    let output_space = case.output_space;
    let intermediate_space = u32::from(output_space != 0);
    let window_viewport = case.window.and_then(|win| aspect_viewport_for(case.size, win));
    let g = &*gpu;
    let record = |l: &ID3D12GraphicsCommandList| -> Result<()> {
        unsafe {
            // The same starting image as the Vulkan capture.
            let target0 = g.rtv(3, &back);
            l.ClearRenderTargetView(target0, &[0.25, 0.5, 0.75, 1.0], None);
            for draw in 0..draws {
                let final_draw = draw + 1 == draws;
                let source = if draw == 0 {
                    Src { tex: &base_tex, spec: case.base }
                } else {
                    Src {
                        tex: &scratch[(draw - 1) % 2],
                        spec: PlaneSpec {
                            format: PlaneFormat::Rgba16Float,
                            width: w,
                            height: h,
                            fill: case.base.fill,
                            placement: Placement::WHOLE,
                            color_space: Some(intermediate_space),
                        },
                    }
                };
                let target_res = if final_draw { &back } else { &scratch[draw % 2] };
                let pipeline = if final_draw { &last } else { mid.as_ref().unwrap_or(&last) };
                if !final_draw {
                    l.ResourceBarrier(&[transition(target_res, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
                }
                // Composer::draw.
                let start = views.GetCPUDescriptorHandleForHeapStart();
                let gpu_handle = D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: views.GetGPUDescriptorHandleForHeapStart().ptr + (draw * 2) as u64 * u64::from(g.srv_step),
                };
                let overlay = case.overlays.get(draw).map(|o| Src { tex: &overlay_tex[draw], spec: *o });
                for (index, plane) in [Some(&source), overlay.as_ref()].into_iter().enumerate() {
                    let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + (draw * 2 + index) * g.srv_step as usize };
                    let (texture, format) = plane.map_or((None, DXGI_FORMAT_R8G8B8A8_UNORM), |p| (Some(p.tex), dxgi(p.spec.format)));
                    let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                        },
                    };
                    g.device.CreateShaderResourceView(texture, Some(&view), cpu);
                }
                let plane = |s: &Src<'_>| crate::planes::PlaneInfo {
                    width: s.spec.width,
                    height: s.spec.height,
                    dxgi_format: s.spec.format.dxgi(),
                    placement: s.spec.placement,
                    color_space: s.spec.color_space,
                };
                let ov = overlay.as_ref().map(plane);
                let constants = planes::constants(
                    &plane(&source),
                    ov.as_ref(),
                    if final_draw { output_space } else { intermediate_space },
                    if draw == 0 { case.exposure_mul } else { 1.0 },
                    case.paper_white,
                    case.center_legacy_ui,
                    case.size,
                );
                let target = g.rtv(draw % 3, target_res);
                let viewport = if final_draw { window_viewport } else { None };
                if viewport.is_some() {
                    l.ClearRenderTargetView(target, &[0.0, 0.0, 0.0, 1.0], None);
                }
                l.SetDescriptorHeaps(&[Some(views.clone())]);
                l.SetGraphicsRootSignature(&g.root);
                l.SetPipelineState(pipeline);
                l.SetGraphicsRootDescriptorTable(0, gpu_handle);
                l.SetGraphicsRoot32BitConstants(1, CONSTANTS, constants.as_ptr().cast(), 0);
                l.OMSetRenderTargets(1, Some(&target), false, None);
                l.RSSetViewports(&[viewport.map_or(
                    D3D12_VIEWPORT { Width: w as f32, Height: h as f32, MaxDepth: 1.0, ..Default::default() },
                    |v| D3D12_VIEWPORT { TopLeftX: v.x, TopLeftY: v.y, Width: v.width, Height: v.height, MinDepth: 0.0, MaxDepth: 1.0 },
                )]);
                l.RSSetScissorRects(&[RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 }]);
                l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                l.DrawInstanced(3, 1, 0, 0);
                if !final_draw {
                    l.ResourceBarrier(&[transition(target_res, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)]);
                }
            }
            l.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&rb),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        Ok(())
    };
    // `submit` needs `&mut`, the recording only `&`: record through a raw split.
    let list = gpu.list.clone();
    unsafe {
        gpu.alloc.Reset()?;
        list.Reset(&gpu.alloc, None)?;
    }
    record(&list)?;
    unsafe { list.Close()? };
    gpu.submit_recorded()?;
    let row = (w * case.out.bytes()) as usize;
    let mut bytes = Vec::with_capacity(row * h as usize);
    unsafe {
        let mut ptr = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut ptr))?;
        for y in 0..h as usize {
            bytes.extend_from_slice(std::slice::from_raw_parts(ptr.cast::<u8>().add(fp.Offset as usize + y * fp.Footprint.RowPitch as usize), row));
        }
        rb.Unmap(0, None);
    }
    Ok(bytes)
}

impl Gpu {
    fn submit_recorded(&mut self) -> Result<()> {
        unsafe {
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value)?;
            if self.fence.GetCompletedValue() < self.value {
                let event = CreateEventW(None, false, false, None)?;
                self.fence.SetEventOnCompletion(self.value, event)?;
                WaitForSingleObject(event, INFINITE);
                CloseHandle(event)?;
            }
            if let Err(e) = self.device.GetDeviceRemovedReason() {
                return Err(anyhow!("device removed: {e}"));
            }
        }
        Ok(())
    }
}

/// `larp-gpu` `uicolour::Shared::new`'s root signature: 6 root constants
/// at b0, then one table of three SRVs and one UAV, all stages.
fn ui_root(device: &ID3D12Device) -> Result<ID3D12RootSignature> {
    let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
        RangeType: kind,
        NumDescriptors: count,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: at,
    };
    let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 3)];
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 6 },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 2, pDescriptorRanges: ranges.as_ptr() },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 2,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    unsafe {
        let mut b: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut b, None)?;
        Ok(device.CreateRootSignature(0, blob(&b.context("no root blob")?))?)
    }
}

fn capture_ui(gpu: &mut Gpu, root: &ID3D12RootSignature, pso: &ID3D12PipelineState, merge: &ID3D12PipelineState, case: &crate::conform_ui::UiCase) -> Result<Vec<u8>> {
    let [w, h] = case.size;
    let shown = gpu.upload_plane(&case.shown)?;
    let bare = gpu.upload_plane(&case.bare)?;
    let under = case.under.as_ref().map(|u| gpu.upload_plane(u)).transpose()?;
    let out_desc = tex_desc(DXGI_FORMAT_R16G16B16A16_FLOAT, w, h, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let out = gpu.committed(D3D12_HEAP_TYPE_DEFAULT, &out_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None)?;
    let views: ID3D12DescriptorHeap = unsafe {
        gpu.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 4 * 3,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?
    };
    let step = gpu.srv_step as usize;
    // `uicolour::merge`'s tables, one a panel inside the output: t0 the back
    // buffer with the panels, t1 the frame without the interface, t2 the
    // panel's picture as raw words (or none), u0 the interface.
    let final_ = case.merge.as_ref().map(|m| gpu.upload_plane(m)).transpose()?;
    let mut merges = Vec::new();
    if let Some(f) = &final_ {
        for (k, ((at, size, seed), slot)) in crate::conform_ui::PANELS.iter().zip([4usize, 8]).enumerate() {
            let _ = k;
            let wide = size.0.min(w.saturating_sub(at.0));
            let high = size.1.min(h.saturating_sub(at.1));
            if wide == 0 || high == 0 {
                continue;
            }
            let cpu_m = |at: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: unsafe { views.GetCPUDescriptorHandleForHeapStart() }.ptr + at * step };
            for (j, (t, fmt)) in [(f, case.merge.as_ref().map_or(PlaneFormat::Rgba8, |m| m.format)), (&bare, case.bare.format)].into_iter().enumerate() {
                let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: dxgi(fmt),
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() } },
                };
                unsafe { gpu.device.CreateShaderResourceView(t, Some(&srv), cpu_m(slot + j)) };
            }
            let picture = match seed {
                Some(seed) => {
                    let (bytes, pitch) = crate::conform_ui::panel_bytes(*size, *seed);
                    let b = gpu.committed(D3D12_HEAP_TYPE_UPLOAD, &buffer_desc(bytes.len() as u64), D3D12_RESOURCE_STATE_GENERIC_READ, None)?;
                    unsafe {
                        let mut ptr = std::ptr::null_mut();
                        b.Map(0, None, Some(&mut ptr))?;
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
                        b.Unmap(0, None);
                    }
                    Some((b, bytes.len() as u64 / 4, pitch))
                }
                None => None,
            };
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: picture.as_ref().map_or(1, |(_, n, _)| (*n).max(1) as u32),
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            unsafe { gpu.device.CreateShaderResourceView(picture.as_ref().map(|(b, _, _)| b), Some(&raw), cpu_m(slot + 2)) };
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
            };
            unsafe { gpu.device.CreateUnorderedAccessView(&out, None::<&ID3D12Resource>, Some(&uav), cpu_m(slot + 3)) };
            let pitch = picture.as_ref().map_or(0, |(_, _, p)| *p);
            merges.push((slot, [at.0, at.1, wide, high, pitch, u32::from(picture.is_none())], picture));
        }
    }
    let cpu = |at: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: unsafe { views.GetCPUDescriptorHandleForHeapStart() }.ptr + at * step };
    let pictures = [(&shown, case.shown.format), (&bare, case.bare.format), under.as_ref().map_or((&shown, case.shown.format), |u| (u, PlaneFormat::R16Float))];
    for (k, (t, f)) in pictures.iter().enumerate() {
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: dxgi(*f),
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() } },
        };
        unsafe { gpu.device.CreateShaderResourceView(*t, Some(&srv), cpu(k)) };
    }
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    unsafe { gpu.device.CreateUnorderedAccessView(&out, None::<&ID3D12Resource>, Some(&uav), cpu(3)) };
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0;
    unsafe { gpu.device.GetCopyableFootprints(&out_desc, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total)) };
    let rb = gpu.committed(D3D12_HEAP_TYPE_READBACK, &buffer_desc(total), D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    gpu.submit(|l| unsafe {
        l.SetDescriptorHeaps(&[Some(views.clone())]);
        l.SetComputeRootSignature(root);
        l.SetPipelineState(pso);
        let constants = [w, h, u32::from(case.under.is_none()), 0, 0, 0];
        l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.GetGPUDescriptorHandleForHeapStart());
        l.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
        if !merges.is_empty() {
            l.ResourceBarrier(&[uav_barrier(&out)]);
            l.SetPipelineState(merge);
            for (k, (slot, constants, _)) in merges.iter().enumerate() {
                if k > 0 {
                    l.ResourceBarrier(&[uav_barrier(&out)]);
                }
                l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                l.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: views.GetGPUDescriptorHandleForHeapStart().ptr + (*slot * step) as u64 });
                l.Dispatch(constants[2].div_ceil(8), constants[3].div_ceil(8), 1);
            }
        }
        l.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&rb),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&out),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        Ok(())
    })?;
    let row = (w * 8) as usize;
    let mut bytes = Vec::with_capacity(row * h as usize);
    unsafe {
        let mut ptr = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut ptr))?;
        for y in 0..h as usize {
            bytes.extend_from_slice(std::slice::from_raw_parts(ptr.cast::<u8>().add(fp.Offset as usize + y * fp.Footprint.RowPitch as usize), row));
        }
        rb.Unmap(0, None);
    }
    Ok(bytes)
}

/// `larp-gpu` `overlay::blend`: root signature from the pixel shader's
/// `[RootSignature]`, its blend state, root SRVs by address.
fn overlay_pipeline(gpu: &Gpu, root: &ID3D12RootSignature, vs: &[u8], ps: &[u8], format: DXGI_FORMAT) -> Result<ID3D12PipelineState> {
    let code = |b: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: b.as_ptr().cast(), BytecodeLength: b.len() };
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
        BlendEnable: true.into(),
        SrcBlend: D3D12_BLEND_SRC_ALPHA,
        DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
        BlendOp: D3D12_BLEND_OP_ADD,
        SrcBlendAlpha: D3D12_BLEND_ZERO,
        DestBlendAlpha: D3D12_BLEND_ONE,
        BlendOpAlpha: D3D12_BLEND_OP_ADD,
        RenderTargetWriteMask: 0x7,
        ..Default::default()
    };
    let mut formats = [DXGI_FORMAT(0); 8];
    formats[0] = format;
    Ok(unsafe {
        gpu.device.CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            VS: code(vs),
            PS: code(ps),
            BlendState: blend,
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: formats,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        })?
    })
}

fn capture_overlay(gpu: &mut Gpu, root: &ID3D12RootSignature, vs: &[u8], ps: &[u8], c: &crate::conform_overlay::OverlayCase) -> Result<Vec<u8>> {
    let [w, h] = c.size;
    let format = dxgi(c.back.format);
    let pipeline = overlay_pipeline(gpu, root, vs, ps, format)?;
    let back_desc = tex_desc(format, w, h, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let back = gpu.committed(D3D12_HEAP_TYPE_DEFAULT, &back_desc, D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    // The back buffer's starting image, uploaded as the planes are.
    let start = gpu.upload_plane(&c.back)?;
    let (pic, pic_pitch) = crate::conform_overlay::picture_bytes(c);
    let picture = gpu.committed(D3D12_HEAP_TYPE_UPLOAD, &buffer_desc(pic.len() as u64), D3D12_RESOURCE_STATE_GENERIC_READ, None)?;
    unsafe {
        let mut ptr = std::ptr::null_mut();
        picture.Map(0, None, Some(&mut ptr))?;
        std::ptr::copy_nonoverlapping(pic.as_ptr(), ptr.cast::<u8>(), pic.len());
        picture.Unmap(0, None);
    }
    let at = c.at;
    let size = (c.picture.width, c.picture.height);
    let hdr = c.hdr;
    let float = format == DXGI_FORMAT_R16G16B16A16_FLOAT;
    let linear = if float && hdr { 2 } else { u32::from(float) };
    let hdr10 = format == DXGI_FORMAT_R10G10B10A2_UNORM && hdr;
    let pq = hdr10 && c.exact;
    let rect = RECT { left: at.0 as i32, top: at.1 as i32, right: (at.0 + size.0).min(w) as i32, bottom: (at.1 + size.1).min(h) as i32 };
    let region = ((rect.right - rect.left) as u32, (rect.bottom - rect.top) as u32);
    let under_pitch = (region.0 * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let under = if pq {
        Some(gpu.committed(D3D12_HEAP_TYPE_DEFAULT, &buffer_desc(u64::from(under_pitch) * u64::from(region.1)), D3D12_RESOURCE_STATE_COPY_DEST, None)?)
    } else {
        None
    };
    let words = [at.0, at.1, pic_pitch, linear, size.0.max(1), size.1.max(1), if pq { 1 } else if hdr10 { 2 } else { 0 }, c.paper_white.to_bits(), under_pitch];
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0;
    unsafe { gpu.device.GetCopyableFootprints(&back_desc, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total)) };
    let rb = gpu.committed(D3D12_HEAP_TYPE_READBACK, &buffer_desc(total), D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    let rtv = gpu.rtv(0, &back);
    gpu.submit(|list| unsafe {
        list.ResourceBarrier(&[transition(&start, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyResource(&back, &start);
        if let Some(under) = &under {
            list.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(under),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: region.0, Height: region.1, Depth: 1, RowPitch: under_pitch },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let area = D3D12_BOX { left: rect.left as u32, top: rect.top as u32, front: 0, right: rect.right as u32, bottom: rect.bottom as u32, back: 1 };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&area));
            list.ResourceBarrier(&[
                transition(under, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                transition(&back, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
            ]);
        } else {
            list.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        }
        list.SetGraphicsRootSignature(root);
        list.SetPipelineState(&pipeline);
        list.SetGraphicsRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        list.SetGraphicsRootShaderResourceView(1, picture.GetGPUVirtualAddress());
        list.SetGraphicsRootShaderResourceView(2, under.as_ref().unwrap_or(&picture).GetGPUVirtualAddress());
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: w as f32, Height: h as f32, MinDepth: 0.0, MaxDepth: 1.0 }]);
        list.RSSetScissorRects(&[rect]);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.DrawInstanced(3, 1, 0, 0);
        list.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&rb),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&back),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        Ok(())
    })?;
    let row = (w * c.back.format.bytes()) as usize;
    let mut bytes = Vec::with_capacity(row * h as usize);
    unsafe {
        let mut ptr = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut ptr))?;
        for y in 0..h as usize {
            bytes.extend_from_slice(std::slice::from_raw_parts(ptr.cast::<u8>().add(fp.Offset as usize + y * fp.Footprint.RowPitch as usize), row));
        }
        rb.Unmap(0, None);
    }
    Ok(bytes)
}

/// `larp-gpu` `sharpen::Pass::new`'s root signature: 28 root constants at
/// b0, a table of t0 and u0, a linear clamp static sampler, all stages.
fn nis_root(device: &ID3D12Device) -> Result<ID3D12RootSignature> {
    let range = |kind, at| D3D12_DESCRIPTOR_RANGE {
        RangeType: kind,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: at,
    };
    let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1)];
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 28 } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 2, pDescriptorRanges: ranges.as_ptr() },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        MaxLOD: f32::MAX,
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        ..Default::default()
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 2,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 1,
        pStaticSamplers: &sampler,
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    unsafe {
        let mut b: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut b, None)?;
        Ok(device.CreateRootSignature(0, blob(&b.context("no root blob")?))?)
    }
}

fn capture_sharpen(gpu: &mut Gpu, root: &ID3D12RootSignature, psos: &[ID3D12PipelineState; 2], c: &crate::conform_sharpen::SharpenCase) -> Result<Vec<u8>> {
    let p = &c.picture;
    let (w, h) = (p.width, p.height);
    let format = dxgi(p.format);
    let start = gpu.upload_plane(p)?;
    let out_desc = tex_desc(format, w, h, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let output = gpu.committed(D3D12_HEAP_TYPE_DEFAULT, &out_desc, D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    let copy = gpu.committed(D3D12_HEAP_TYPE_DEFAULT, &tex_desc(format, w, h, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON, None)?;
    let views: ID3D12DescriptorHeap = unsafe {
        gpu.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?
    };
    let step = gpu.srv_step as usize;
    let cpu = |at: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: unsafe { views.GetCPUDescriptorHandleForHeapStart() }.ptr + at * step };
    unsafe {
        let read = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() } },
        };
        gpu.device.CreateShaderResourceView(&copy, Some(&read), cpu(0));
        let write = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
        };
        gpu.device.CreateUnorderedAccessView(&output, None::<&ID3D12Resource>, Some(&write), cpu(1));
    }
    let constants = crate::sharpen::config_words(c.strength, w, h, c.hdr);
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0;
    unsafe { gpu.device.GetCopyableFootprints(&out_desc, 0, 1, 0, Some(&mut fp), None, None, Some(&mut total)) };
    let rb = gpu.committed(D3D12_HEAP_TYPE_READBACK, &buffer_desc(total), D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    gpu.submit(|l| unsafe {
        l.ResourceBarrier(&[transition(&start, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        l.CopyResource(&output, &start);
        // The title hands DLSS's output in unordered access; copied, then written.
        l.ResourceBarrier(&[
            transition(&output, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&copy, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        l.CopyResource(&copy, &output);
        l.ResourceBarrier(&[
            transition(&output, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&copy, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        ]);
        l.SetDescriptorHeaps(&[Some(views.clone())]);
        l.SetComputeRootSignature(root);
        l.SetPipelineState(&psos[usize::from(c.hdr)]);
        l.SetComputeRoot32BitConstants(0, 28, constants.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.GetGPUDescriptorHandleForHeapStart());
        l.Dispatch(w.div_ceil(32), h.div_ceil(32), 1);
        l.ResourceBarrier(&[transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&rb),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&output),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        Ok(())
    })?;
    let row = (w * p.format.bytes()) as usize;
    let mut bytes = Vec::with_capacity(row * h as usize);
    unsafe {
        let mut ptr = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut ptr))?;
        for y in 0..h as usize {
            bytes.extend_from_slice(std::slice::from_raw_parts(ptr.cast::<u8>().add(fp.Offset as usize + y * fp.Footprint.RowPitch as usize), row));
        }
        rb.Unmap(0, None);
    }
    Ok(bytes)
}

/// `larp-gpu` `mvfg::Shared::new`'s root signature: 16 constants at b0, a
/// table of t0-t5 then u0-u9, a linear clamp static sampler.
fn mvfg_root(device: &ID3D12Device) -> Result<ID3D12RootSignature> {
    let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
        RangeType: kind,
        NumDescriptors: count,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: at,
    };
    let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 6, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 10, 6)];
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 16 } },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 2, pDescriptorRanges: ranges.as_ptr() },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        MaxLOD: f32::MAX,
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        ..Default::default()
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 2, pParameters: params.as_ptr(), NumStaticSamplers: 1, pStaticSamplers: &sampler, Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE };
    unsafe {
        let mut b: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut b, None)?;
        Ok(device.CreateRootSignature(0, blob(&b.context("no root blob")?))?)
    }
}

/// `larp-gpu` `mvfg::Context::{make, generate}` and `mvfg::interface` for one case, literally.
fn capture_mvfg(gpu: &mut Gpu, root: &ID3D12RootSignature, psos: &[ID3D12PipelineState], c: &crate::conform_mvfg::MvfgCase) -> Result<Vec<u8>> {
    use crate::conform_mvfg::{OUTPUTS, hudless_bytes, inputs};
    let [w, h] = c.size;
    let format = dxgi(c.format);
    let render = c.size;
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let ua = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let rest = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let tex = |gpu: &Gpu, s: [u32; 2], f: DXGI_FORMAT, flags, state| gpu.committed(D3D12_HEAP_TYPE_DEFAULT, &tex_desc(f, s[0].max(1), s[1].max(1), flags), state, None);
    let dilated = tex(gpu, render, DXGI_FORMAT_R16G16B16A16_FLOAT, uav, ua)?;
    let elements = u64::from(render[0].max(1)) * u64::from(render[1].max(1));
    let mut keys_desc = buffer_desc(elements * 4);
    keys_desc.Flags = uav;
    let keys = gpu.committed(D3D12_HEAP_TYPE_DEFAULT, &keys_desc, ua, None)?;
    let mut levels = Vec::new();
    let mut level_size = Vec::new();
    let mut s = render;
    for l in 0..=6 {
        if l > 0 {
            s = [s[0].div_ceil(2).max(1), s[1].div_ceil(2).max(1)];
        }
        levels.push(tex(gpu, s, DXGI_FORMAT_R16G16B16A16_FLOAT, uav, ua)?);
        level_size.push(s);
    }
    let hist_picture = tex(gpu, c.size, format, D3D12_RESOURCE_FLAG_NONE, rest)?;
    let hist_depth = tex(gpu, render, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, rest)?;
    let hist_vectors = tex(gpu, render, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, rest)?;
    let outs = (0..3).map(|_| tex(gpu, c.size, format, uav, ua)).collect::<Result<Vec<_>>>()?;
    // Inputs, in the state of a shader's read outside the pixel stage.
    let mut frames = Vec::new();
    for k in 0..2 {
        let i = inputs(c, k);
        let picture = gpu.upload_plane(&i.picture)?;
        let hudless = gpu.upload_plane_bytes(&i.hudless, &hudless_bytes(&i))?;
        let depth = gpu.upload_plane(&i.depth)?;
        let vectors = gpu.upload_plane(&i.vectors)?;
        frames.push((picture, hudless, depth, vectors));
    }
    // `mvfg::Frame`'s inputs rest in a shader's read outside the pixel stage.
    gpu.submit(|l| unsafe {
        for (a, b, c2, d) in &frames {
            l.ResourceBarrier(&[a, b, c2, d].map(|r| transition(r, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, rest)));
        }
        Ok(())
    })?;
    let views: ID3D12DescriptorHeap = unsafe {
        gpu.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 16 * 8,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?
    };
    let step = gpu.srv_step as usize;
    let cpu_at = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: unsafe { views.GetCPUDescriptorHandleForHeapStart() }.ptr + slot * step };
    let gpu_at = |slot: usize| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: unsafe { views.GetGPUDescriptorHandleForHeapStart() }.ptr + (slot * step) as u64 };
    let device = gpu.device.clone();
    let srv = |r: &ID3D12Resource, f: DXGI_FORMAT, at| unsafe {
        let d = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: f,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() } },
        };
        device.CreateShaderResourceView(r, Some(&d), at)
    };
    let uav_tex = |r: &ID3D12Resource, f: DXGI_FORMAT, at| unsafe {
        let d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: f,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
        };
        device.CreateUnorderedAccessView(r, None::<&ID3D12Resource>, Some(&d), at)
    };
    let all_uav = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    };
    let mut table = 0usize;
    let mut next_out = 0usize;
    let mut valid = false;
    let (mut h_render, mut h_scale) = ([0u32; 2], [0f32; 2]);
    for (k, (picture, hudless, depth, vectors)) in frames.iter().enumerate() {
        let count = OUTPUTS[k];
        let targets: Vec<&ID3D12Resource> = outs[next_out..next_out + count].iter().collect();
        next_out += count;
        let reset = k == 1 && c.reset_second;
        let show_b = !valid || reset;
        let mut flags = crate::mvfg::switches() | crate::mvfg::color_flags(c.color_space);
        if c.depth_inverted {
            flags |= 1;
        }
        if show_b {
            flags |= 4;
        }
        let scale = [w as f32, h as f32];
        let a_render = if valid { h_render } else { render };
        let a_scale = if valid { h_scale } else { scale };
        let mut tables = Vec::new();
        for o in &targets {
            let base = table * 16;
            table += 1;
            srv(&hist_picture, format, cpu_at(base));
            srv(picture, format, cpu_at(base + 1));
            srv(depth, DXGI_FORMAT_R32_FLOAT, cpu_at(base + 2));
            srv(vectors, DXGI_FORMAT_R16G16B16A16_FLOAT, cpu_at(base + 3));
            srv(&hist_depth, DXGI_FORMAT_R32_FLOAT, cpu_at(base + 4));
            srv(&hist_vectors, DXGI_FORMAT_R16G16B16A16_FLOAT, cpu_at(base + 5));
            uav_tex(&dilated, DXGI_FORMAT_R16G16B16A16_FLOAT, cpu_at(base + 6));
            unsafe {
                let kd = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_UINT,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: (elements) as u32, ..Default::default() } },
                };
                device.CreateUnorderedAccessView(&keys, None::<&ID3D12Resource>, Some(&kd), cpu_at(base + 7));
            }
            for (l, level) in levels.iter().enumerate() {
                uav_tex(level, DXGI_FORMAT_R16G16B16A16_FLOAT, cpu_at(base + 8 + l));
            }
            uav_tex(o, format, cpu_at(base + 15));
            tables.push(gpu_at(base));
        }
        let inter = if k == 1 {
            let mut t = Vec::new();
            for o in &targets {
                let base = table * 16;
                table += 1;
                srv(picture, format, cpu_at(base));
                srv(hudless, format, cpu_at(base + 1));
                uav_tex(o, format, cpu_at(base + 15));
                t.push(gpu_at(base));
            }
            t
        } else {
            Vec::new()
        };
        let planes = c.planes;
        gpu.submit(|l| unsafe {
            let dispatch = |pass: usize, t: D3D12_GPU_DESCRIPTOR_HANDLE, cs: &[u32; 16], size: [u32; 2]| {
                l.SetPipelineState(&psos[pass]);
                l.SetComputeRoot32BitConstants(0, 16, cs.as_ptr().cast(), 0);
                l.SetComputeRootDescriptorTable(1, t);
                l.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
                l.ResourceBarrier(std::slice::from_ref(&all_uav));
            };
            l.SetDescriptorHeaps(&[Some(views.clone())]);
            l.SetComputeRootSignature(root);
            let cons = |t: f32, level: u32| crate::mvfg::constants(render, a_render, c.size, scale, a_scale, t, level, flags, planes);
            if !show_b {
                dispatch(1, tables[0], &cons(0.5, 0), render);
            }
            for (j, &t) in tables.iter().enumerate() {
                let tt = (j + 1) as f32 / (count + 1) as f32;
                if !show_b {
                    dispatch(0, t, &cons(tt, 0), render);
                    dispatch(2, t, &cons(tt, 0), render);
                    dispatch(3, t, &cons(tt, 0), render);
                    for lv in 0..6 {
                        dispatch(4, t, &cons(tt, lv as u32), level_size[lv + 1]);
                    }
                    for lv in (0..6).rev() {
                        dispatch(5, t, &cons(tt, lv as u32), level_size[lv]);
                    }
                }
                dispatch(6, t, &cons(tt, 0), c.size);
            }
            let copy = |from: &ID3D12Resource, to: &ID3D12Resource| {
                l.ResourceBarrier(&[transition(from, rest, D3D12_RESOURCE_STATE_COPY_SOURCE), transition(to, rest, D3D12_RESOURCE_STATE_COPY_DEST)]);
                l.CopyResource(to, from);
                l.ResourceBarrier(&[transition(from, D3D12_RESOURCE_STATE_COPY_SOURCE, rest), transition(to, D3D12_RESOURCE_STATE_COPY_DEST, rest)]);
            };
            copy(picture, &hist_picture);
            copy(depth, &hist_depth);
            copy(vectors, &hist_vectors);
            if !inter.is_empty() {
                let ic = crate::mvfg::interface_constants(c.size, c.color_space);
                l.ResourceBarrier(std::slice::from_ref(&all_uav));
                l.SetPipelineState(&psos[7]);
                l.SetComputeRoot32BitConstants(0, 16, ic.as_ptr().cast(), 0);
                for t in &inter {
                    l.SetComputeRootDescriptorTable(1, *t);
                    l.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
                }
                l.ResourceBarrier(std::slice::from_ref(&all_uav));
            }
            Ok(())
        })?;
        valid = true;
        h_render = render;
        h_scale = scale;
    }
    let mut bytes = Vec::new();
    for o in &outs {
        bytes.extend(gpu.read_texture(o, &tex_desc(format, w, h, uav), ua, c.format.bytes())?);
    }
    Ok(bytes)
}

/// `larp-gpu` `rr::convert::record` for one case: root signature from the
/// program's `[RootSignature]`, 5 SRVs then 4 UAVs, 16 root constants.
fn capture_rr(gpu: &mut Gpu, c: &crate::conform_rr::RrCase) -> Result<Vec<u8>> {
    let code = compile(&crate::rr_convert::source(c.kinds), s!("main"), s!("cs_5_1"))?;
    let root: ID3D12RootSignature = unsafe { gpu.device.CreateRootSignature(0, &code)? };
    let pso: ID3D12PipelineState = unsafe {
        gpu.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })?
    };
    let (g, hit) = crate::conform_rr::inputs(c);
    let ins = g.iter().map(|p| gpu.upload_plane(p)).collect::<Result<Vec<_>>>()?;
    let hit_tex = hit.as_ref().map(|p| gpu.upload_plane(p)).transpose()?;
    let [w, h] = c.render;
    let formats = [DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16_FLOAT];
    let outs = formats
        .iter()
        .map(|f| gpu.committed(D3D12_HEAP_TYPE_DEFAULT, &tex_desc(*f, w, h, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_COMMON, None))
        .collect::<Result<Vec<_>>>()?;
    let views: ID3D12DescriptorHeap = unsafe {
        gpu.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 9,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?
    };
    let step = gpu.srv_step as usize;
    let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: unsafe { views.GetCPUDescriptorHandleForHeapStart() }.ptr + i * step };
    let srv = |f: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: f,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
    };
    unsafe {
        for (i, (t, p)) in ins.iter().zip(&g).enumerate() {
            gpu.device.CreateShaderResourceView(t, Some(&srv(dxgi(p.format))), at(i));
        }
        let hit_format = hit.as_ref().map_or(DXGI_FORMAT_R32_FLOAT, |p| dxgi(p.format));
        gpu.device.CreateShaderResourceView(hit_tex.as_ref(), Some(&srv(hit_format)), at(4));
        for (i, o) in outs.iter().enumerate() {
            let d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: formats[i],
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
            };
            gpu.device.CreateUnorderedAccessView(o, None::<&ID3D12Resource>, Some(&d), at(5 + i));
        }
    }
    let words = crate::rr_convert::constants(c.render, c.camera, c.hit.map_or(crate::rr_convert::HIT_NONE, |(_, k)| k));
    gpu.submit(|l| unsafe {
        let ins_rest: Vec<_> = ins.iter().chain(hit_tex.iter()).map(|t| transition(t, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)).collect();
        l.ResourceBarrier(&ins_rest);
        let to_uav: Vec<_> = outs.iter().map(|o| transition(o, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)).collect();
        l.ResourceBarrier(&to_uav);
        l.SetDescriptorHeaps(&[Some(views.clone())]);
        l.SetComputeRootSignature(&root);
        l.SetPipelineState(&pso);
        l.SetComputeRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, views.GetGPUDescriptorHandleForHeapStart());
        l.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
        Ok(())
    })?;
    let mut bytes = Vec::new();
    for (i, o) in outs.iter().enumerate() {
        bytes.extend(gpu.read_texture(o, &tex_desc(formats[i], w, h, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, if i == 3 { 2 } else { 8 })?);
    }
    Ok(bytes)
}

/// Runs every case on the first adapter (`PRESENT_REF_WARP=1`: WARP).
pub fn run_all(filter: Option<&str>) -> Result<(String, Vec<(&'static str, Result<Vec<u8>>)>)> {
    let (mut gpu, name) = Gpu::new()?;
    let mut out = Vec::new();
    for case in cases().into_iter().filter(|c| filter.is_none_or(|f| c.name.contains(f))) {
        out.push((case.name, capture(&mut gpu, &case)));
    }
    let ui: Vec<_> = crate::conform_ui::cases().into_iter().filter(|c| filter.is_none_or(|f| c.name.contains(f))).collect();
    if !ui.is_empty() {
        let root = ui_root(&gpu.device)?;
        let code = compile(crate::shaders::hlsl("uicolour.rs", "SOURCE").context("uicolour.rs SOURCE")?, s!("main"), s!("cs_5_1"))?;
        let pso: ID3D12PipelineState = unsafe {
            gpu.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?
        };
        let mcode = compile(crate::shaders::hlsl("uicolour.rs", "MERGE_SOURCE").context("uicolour.rs MERGE_SOURCE")?, s!("main"), s!("cs_5_1"))?;
        let merge: ID3D12PipelineState = unsafe {
            gpu.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: mcode.as_ptr().cast(), BytecodeLength: mcode.len() },
                ..Default::default()
            })?
        };
        for case in ui {
            out.push((case.name, capture_ui(&mut gpu, &root, &pso, &merge, &case)));
        }
    }
    let panels: Vec<_> = crate::conform_overlay::cases().into_iter().filter(|c| filter.is_none_or(|f| c.name.contains(f))).collect();
    if !panels.is_empty() {
        let source = crate::shaders::hlsl("overlay.rs", "SOURCE").context("overlay.rs SOURCE")?;
        let vs = compile(source, s!("corner"), s!("vs_5_1"))?;
        let ps = compile(source, s!("shade"), s!("ps_5_1"))?;
        let root: ID3D12RootSignature = unsafe { gpu.device.CreateRootSignature(0, &ps[..])? };
        for c in panels {
            out.push((c.name, capture_overlay(&mut gpu, &root, &vs, &ps, &c)));
        }
    }
    let nis: Vec<_> = crate::conform_sharpen::cases().into_iter().filter(|c| filter.is_none_or(|f| c.name.contains(f))).collect();
    if !nis.is_empty() {
        let root = nis_root(&gpu.device)?;
        let psos = [false, true].map(|hdr| -> Result<ID3D12PipelineState> {
            let code = compile(&crate::sharpen::source(hdr), s!("main"), s!("cs_5_1"))?;
            Ok(unsafe {
                gpu.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })?
            })
        });
        let [sdr, hdr] = psos;
        let psos = [sdr?, hdr?];
        for c in nis {
            out.push((c.name, capture_sharpen(&mut gpu, &root, &psos, &c)));
        }
    }
    let mv: Vec<_> = crate::conform_mvfg::cases().into_iter().filter(|c| filter.is_none_or(|f| c.name.contains(f))).collect();
    if !mv.is_empty() {
        let root = mvfg_root(&gpu.device)?;
        let psos = (0..8)
            .map(|pass| -> Result<ID3D12PipelineState> {
                let code = compile(&crate::mvfg::source(pass), s!("main"), s!("cs_5_1"))?;
                Ok(unsafe {
                    gpu.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                        ..Default::default()
                    })?
                })
            })
            .collect::<Result<Vec<_>>>()?;
        for c in mv {
            out.push((c.name, capture_mvfg(&mut gpu, &root, &psos, &c)));
        }
    }
    for c in crate::conform_rr::cases().into_iter().filter(|c| filter.is_none_or(|f| c.name.contains(f))) {
        out.push((c.name, capture_rr(&mut gpu, &c)));
    }
    Ok((name, out))
}
