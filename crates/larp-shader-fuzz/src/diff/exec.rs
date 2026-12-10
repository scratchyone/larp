//! Runs a translated compute shader on a D3D12 device against a [`Plan`]
//! and returns every writable buffer's bytes afterwards.
//!
//! Built for Windows (`--features exec`); on Linux it runs under Wine with
//! vkd3d-proton's `d3d12.dll` over Mesa's lavapipe (a CPU Vulkan driver),
//! the same D3D12-on-Vulkan path Proton users run larp on. The root
//! signature is larp's own (`emit::host::Host::compute_pipeline`).

use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use larp_shader::emit::HostShader;
use larp_shader::emit::host::Host;

use super::world::{Arena, BufKey, Plan, RootKind, Span, View, ZERO_BYTES};

pub struct Exec {
    pub host: Host,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    fence: ID3D12Fence,
    fence_value: std::cell::Cell<u64>,
    zero: ID3D12Resource,
    strides: ID3D12Resource,
    /// The view heap (its size, and the slots the last run wrote) and the
    /// sampler heap, made once: null views, rewritten where a run puts views.
    heaps: std::cell::RefCell<Option<(u32, ID3D12DescriptorHeap, Vec<u32>, ID3D12DescriptorHeap)>>,
    pub lanes: [u32; 2],
}

/// Cumulative nanoseconds (from the start of each run) at the end of each
/// phase of [`Exec::run`]: buffers, views, recording, execution, readback.
pub static PHASES: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub struct Pipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn err(e: windows::core::Error) -> String {
    format!("{:#x} {}", e.code().0, e.message())
}

fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, uav: bool) -> Result<ID3D12Resource, String> {
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions and out pointer.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r) }.map_err(err)?;
    r.ok_or_else(|| "no buffer".into())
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

fn raw_srv(first: u64, n: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: n, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
        },
    }
}

fn raw_uav(first: u64, n: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: n,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    }
}

fn typed_srv(format: u32, first: u64, n: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT(format as i32),
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: n, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_NONE },
        },
    }
}

fn typed_uav(format: u32, first: u64, n: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT(format as i32),
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV { FirstElement: first, NumElements: n, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_NONE },
        },
    }
}

fn format_bytes(format: u32) -> u64 {
    u64::from(super::world::format_bytes(format))
}

/// An image's resource: (dimension, depth or array size).
fn image_desc(dim: u8, [w, h, d]: [u32; 3], format: u32, uav: bool) -> D3D12_RESOURCE_DESC {
    let (dimension, height) = match dim {
        0 | 4 => (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 1),
        2 => (D3D12_RESOURCE_DIMENSION_TEXTURE3D, h),
        _ => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, h),
    };
    let layers = if dim == 4 { h } else { d };
    D3D12_RESOURCE_DESC {
        Dimension: dimension,
        Width: u64::from(w),
        Height: height,
        DepthOrArraySize: layers as u16,
        MipLevels: 1,
        Format: DXGI_FORMAT(format as i32),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    }
}

fn image_srv(dim: u8, layers: u32, format: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT(format as i32),
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    match dim {
        0 => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
            d.Anonymous.Texture1D = D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() };
        }
        2 => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            d.Anonymous.Texture3D = D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() };
        }
        3 => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
            d.Anonymous.TextureCube = D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() };
        }
        4 => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
            d.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV { MipLevels: 1, ArraySize: layers, ..Default::default() };
        }
        5 => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            d.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: layers, ..Default::default() };
        }
        _ => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            d.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() };
        }
    }
    d
}

fn image_uav(dim: u8, layers: u32, format: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut d = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT(format as i32), ..Default::default() };
    match dim {
        0 => d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D,
        2 => {
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            d.Anonymous.Texture3D = D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: layers };
        }
        4 => {
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            d.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV { MipSlice: 0, FirstArraySlice: 0, ArraySize: layers };
        }
        3 | 5 => {
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            d.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { ArraySize: layers, ..Default::default() };
        }
        _ => d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
    }
    d
}

/// The copies between an image and its bytes at `offset` of `buffer`: one
/// per array layer (a 3D image in one), rows of 16-byte texels.
fn image_copies(image: &ID3D12Resource, buffer: &ID3D12Resource, offset: u64, dim: u8, [w, h, d]: [u32; 3], format: u32) -> Vec<(D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION)> {
    let texel = super::world::format_bytes(format);
    let (rows, depth, layers) = match dim {
        0 => (1, 1, 1),
        4 => (1, 1, h),
        2 => (h, d, 1),
        3 | 5 => (h, 1, d),
        _ => (h, 1, 1),
    };
    let layer_bytes = u64::from(w * texel * rows * depth);
    (0..layers)
        .map(|l| {
            let tex = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(image) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: l },
            };
            let buf = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: offset + u64::from(l) * layer_bytes,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT(format as i32),
                            Width: w,
                            Height: rows,
                            Depth: depth,
                            RowPitch: (w * texel).next_multiple_of(256),
                        },
                    },
                },
            };
            (tex, buf)
        })
        .collect()
}

impl Exec {
    /// The default D3D12 device (no software-adapter refusal: on Linux the
    /// device is lavapipe's, a CPU one, on purpose).
    pub fn new() -> Result<Self, String> {
        // SAFETY: plain D3D12 calls with valid out pointers.
        unsafe {
            // Shader model 6.6 does not need feature level 12_0; lavapipe
            // under vkd3d-proton reaches 11_x only.
            let mut device: Option<ID3D12Device> = None;
            let mut made = Err(String::new());
            for level in [D3D_FEATURE_LEVEL_12_0, D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0] {
                made = D3D12CreateDevice(None, level, &mut device).map_err(err);
                if made.is_ok() {
                    break;
                }
            }
            made?;
            let device = device.ok_or("no device")?;
            let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
            device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
                .map_err(err)?;
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(err)?;
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(err)?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(err)?;
            // Committed resources start zeroed.
            let zero = buffer(&device, ZERO_BYTES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, false)?;
            let n = u64::from(larp_shader::emit::SLOT_STRIDES_COUNT) * 4;
            let strides = buffer(&device, n, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
            let mut ptr = std::ptr::null_mut();
            strides.Map(0, None, Some(&mut ptr)).map_err(err)?;
            let words = std::slice::from_raw_parts_mut(ptr.cast::<u32>(), n as usize / 4);
            words.fill(4);
            words[0] = 0;
            strides.Unmap(0, None);
            Ok(Exec {
                host: Host { device },
                queue,
                alloc,
                fence,
                fence_value: std::cell::Cell::new(0),
                zero,
                strides,
                heaps: std::cell::RefCell::new(None),
                lanes: [o1.WaveLaneCountMin, o1.WaveLaneCountMax],
            })
        }
    }

    pub fn pipeline(&self, s: &HostShader) -> Result<Pipeline, String> {
        let (root, pso) = self.host.compute_pipeline(s)?;
        Ok(Pipeline { root, pso })
    }

    /// Runs `p` once against `plan`; each output's bytes afterwards.
    pub fn run(&self, p: &Pipeline, plan: &Plan) -> Result<Vec<(BufKey, Vec<u8>)>, String> {
        let device = &self.host.device;
        let t0 = std::time::Instant::now();
        let lap = |i: usize| {
            let now = t0.elapsed().as_nanos() as u64;
            PHASES[i].fetch_add(now, std::sync::atomic::Ordering::Relaxed);
        };
        let (rlen, wlen) = (plan.read.len() as u64, plan.write.len() as u64);
        // SAFETY: D3D12 calls on live objects with valid descriptions; the
        // list's resources outlive its execution (waited for below).
        unsafe {
            let read = buffer(device, rlen, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, false)?;
            let write = buffer(device, wlen, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST, true)?;
            let upload = buffer(device, rlen + wlen, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false)?;
            let back = buffer(device, wlen, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false)?;
            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).map_err(err)?;
            std::ptr::copy_nonoverlapping(plan.read.as_ptr(), ptr.cast::<u8>(), plan.read.len());
            std::ptr::copy_nonoverlapping(plan.write.as_ptr(), ptr.cast::<u8>().add(plan.read.len()), plan.write.len());
            upload.Unmap(0, None);

            lap(0);
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let null = raw_srv(0, 1);
            let mut heaps = self.heaps.borrow_mut();
            if heaps.as_ref().is_none_or(|h| h.0 != plan.heap_size) {
                let heap: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: plan.heap_size,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .map_err(err)?;
                let base = heap.GetCPUDescriptorHandleForHeapStart();
                for i in 0..plan.heap_size as usize {
                    device.CreateShaderResourceView(None, Some(&null), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base.ptr + i * step });
                }
                let samplers: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                        NumDescriptors: 16,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .map_err(err)?;
                let sstep = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
                let sbase = samplers.GetCPUDescriptorHandleForHeapStart();
                for i in 0..16usize {
                    let d = D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    };
                    device.CreateSampler(&d, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: sbase.ptr + i * sstep });
                }
                *heaps = Some((plan.heap_size, heap, Vec::new(), samplers));
            }
            let (_, heap, dirty, samplers) = heaps.as_mut().unwrap();
            let (heap, samplers) = (heap.clone(), samplers.clone());
            let base = heap.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base.ptr + i as usize * step };
            for &i in dirty.iter() {
                device.CreateShaderResourceView(None, Some(&null), at(i));
            }
            *dirty = plan.heap.iter().map(|h| h.0).collect();
            drop(heaps);
            // Images: (resource, span, dim, size).
            let mut images: Vec<(ID3D12Resource, Span, u8, [u32; 3], u32)> = Vec::new();
            for &(slot, span, view) in &plan.heap {
                let n = (span.len / 4) as u32;
                let w = span.arena == Arena::Write;
                let res = match span.arena {
                    Arena::Read => &read,
                    Arena::Write => &write,
                    Arena::Zero => &self.zero,
                    Arena::Strides => &self.strides,
                };
                match view {
                    View::Raw { .. } if w => device.CreateUnorderedAccessView(res, None, Some(&raw_uav(span.offset / 4, n)), at(slot)),
                    View::Raw { .. } => device.CreateShaderResourceView(res, Some(&raw_srv(span.offset / 4, n)), at(slot)),
                    View::Typed { format } => {
                        let e = format_bytes(format);
                        let (first, n) = (span.offset / e, (span.len / e) as u32);
                        if w {
                            device.CreateUnorderedAccessView(res, None, Some(&typed_uav(format, first, n)), at(slot));
                        } else {
                            device.CreateShaderResourceView(res, Some(&typed_srv(format, first, n)), at(slot));
                        }
                    }
                    View::Image { dim, size, format } => {
                        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                        let mut image: Option<ID3D12Resource> = None;
                        device
                            .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &image_desc(dim, size, format, w), D3D12_RESOURCE_STATE_COPY_DEST, None, &mut image)
                            .map_err(err)?;
                        let image = image.ok_or("no image")?;
                        let layers = if dim == 4 { size[1] } else { size[2] };
                        if w {
                            device.CreateUnorderedAccessView(&image, None, Some(&image_uav(dim, layers, format)), at(slot));
                        } else {
                            device.CreateShaderResourceView(&image, Some(&image_srv(dim, layers, format)), at(slot));
                        }
                        images.push((image, span, dim, size, format));
                    }
                }
            }
            {
                let mut ptr = std::ptr::null_mut();
                self.strides.Map(0, None, Some(&mut ptr)).map_err(err)?;
                std::ptr::copy_nonoverlapping(plan.strides.as_ptr(), ptr.cast::<u32>(), plan.strides.len());
                self.strides.Unmap(0, None);
            }

            lap(1);
            self.alloc.Reset().map_err(err)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &self.alloc, None).map_err(err)?;
            if rlen > 0 {
                list.CopyBufferRegion(&read, 0, &upload, 0, rlen);
            }
            if wlen > 0 {
                list.CopyBufferRegion(&write, 0, &upload, rlen, wlen);
            }
            let mut barriers = vec![
                transition(&read, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                transition(&write, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ];
            for (image, span, dim, size, format) in &images {
                let base = if span.arena == Arena::Write { rlen } else { 0 };
                for (tex, buf) in image_copies(image, &upload, base + span.offset, *dim, *size, *format) {
                    list.CopyTextureRegion(&tex, 0, 0, 0, &buf, None);
                }
                let to = if span.arena == Arena::Write {
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                } else {
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                };
                barriers.push(transition(image, D3D12_RESOURCE_STATE_COPY_DEST, to));
            }
            list.ResourceBarrier(&barriers);
            list.SetDescriptorHeaps(&[Some(heap.clone()), Some(samplers.clone())]);
            list.SetComputeRootSignature(&p.root);
            list.SetPipelineState(&p.pso);
            if !plan.user_data.is_empty() {
                list.SetComputeRoot32BitConstants(0, plan.user_data.len() as u32, plan.user_data.as_ptr().cast(), 0);
            }
            let va = |s: Span| {
                let r = match s.arena {
                    Arena::Read => &read,
                    Arena::Write => &write,
                    Arena::Zero => &self.zero,
                    Arena::Strides => &self.strides,
                };
                r.GetGPUVirtualAddress() + s.offset
            };
            for (i, &(kind, _, span)) in plan.root_views.iter().enumerate() {
                let param = i as u32 + 1;
                match kind {
                    RootKind::Cbv => list.SetComputeRootConstantBufferView(param, va(span)),
                    RootKind::Srv => list.SetComputeRootShaderResourceView(param, va(span)),
                    RootKind::Uav => list.SetComputeRootUnorderedAccessView(param, va(span)),
                }
            }
            let [x, y, z] = plan.groups;
            list.Dispatch(x, y, z);
            list.ResourceBarrier(&[transition(&write, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            if wlen > 0 {
                list.CopyBufferRegion(&back, 0, &write, 0, wlen);
            }
            for (image, span, dim, size, format) in images.iter().filter(|i| i.1.arena == Arena::Write) {
                list.ResourceBarrier(&[transition(image, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                for (tex, buf) in image_copies(image, &back, span.offset, *dim, *size, *format) {
                    list.CopyTextureRegion(&buf, 0, 0, 0, &tex, None);
                }
            }
            list.Close().map_err(err)?;
            lap(2);
            self.queue.ExecuteCommandLists(&[Some(list.cast().map_err(err)?)]);
            let v = self.fence_value.get() + 1;
            self.fence_value.set(v);
            self.queue.Signal(&self.fence, v).map_err(err)?;
            self.fence.SetEventOnCompletion(v, HANDLE::default()).map_err(err)?;
            lap(3);
            if self.fence.GetCompletedValue() == u64::MAX {
                return Err("device removed".into());
            }
            if let Err(e) = device.GetDeviceRemovedReason() {
                return Err(format!("device removed: {}", err(e)));
            }
            let mut ptr = std::ptr::null_mut();
            back.Map(0, None, Some(&mut ptr)).map_err(err)?;
            let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), wlen as usize);
            let out = plan
                .outputs
                .iter()
                .map(|&(k, s)| (k, bytes[s.offset as usize..(s.offset + s.len) as usize].to_vec()))
                .collect();
            back.Unmap(0, None);
            lap(4);
            Ok(out)
        }
    }
}
