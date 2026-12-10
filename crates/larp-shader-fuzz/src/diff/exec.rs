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

use super::world::{Arena, BufKey, Plan, RootKind, Span, ZERO_BYTES};

pub struct Exec {
    pub host: Host,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    fence: ID3D12Fence,
    fence_value: std::cell::Cell<u64>,
    zero: ID3D12Resource,
    strides: ID3D12Resource,
    pub lanes: [u32; 2],
}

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

            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: plan.heap_size,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(err)?;
            let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let base = heap.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: base.ptr + i as usize * step };
            let null = raw_srv(0, 1);
            for i in 0..plan.heap_size {
                device.CreateShaderResourceView(None, Some(&null), at(i));
            }
            for &(slot, span) in &plan.heap {
                let n = (span.len / 4) as u32;
                match span.arena {
                    Arena::Read => device.CreateShaderResourceView(&read, Some(&raw_srv(span.offset / 4, n)), at(slot)),
                    Arena::Zero => device.CreateShaderResourceView(&self.zero, Some(&raw_srv(span.offset / 4, n)), at(slot)),
                    Arena::Strides => device.CreateShaderResourceView(&self.strides, Some(&raw_srv(span.offset / 4, n)), at(slot)),
                    Arena::Write => device.CreateUnorderedAccessView(&write, None, Some(&raw_uav(span.offset / 4, n)), at(slot)),
                }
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

            self.alloc.Reset().map_err(err)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &self.alloc, None).map_err(err)?;
            if rlen > 0 {
                list.CopyBufferRegion(&read, 0, &upload, 0, rlen);
            }
            if wlen > 0 {
                list.CopyBufferRegion(&write, 0, &upload, rlen, wlen);
            }
            list.ResourceBarrier(&[
                transition(&read, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                transition(&write, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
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
            list.Close().map_err(err)?;
            self.queue.ExecuteCommandLists(&[Some(list.cast().map_err(err)?)]);
            let v = self.fence_value.get() + 1;
            self.fence_value.set(v);
            self.queue.Signal(&self.fence, v).map_err(err)?;
            self.fence.SetEventOnCompletion(v, HANDLE::default()).map_err(err)?;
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
            Ok(out)
        }
    }
}
