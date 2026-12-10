//! [`crate::accel`] on host DXR: the calls `larp-gpu`'s `rt.rs` makes today.
//! A structure is its GPU address; the object only keeps its buffer alive.

use anyhow::{Context, anyhow, bail};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::{Buffer, D3d12Device, List};
use crate::accel::*;
use crate::*;

pub struct Accel {
    address: u64,
    pub kind: AccelKind,
    pub size: u64,
    _buffer: ID3D12Resource,
}
unsafe impl Send for Accel {}
unsafe impl std::marker::Sync for Accel {}

fn ty(kind: AccelKind) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE {
    match kind {
        AccelKind::Top => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        AccelKind::Bottom => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
    }
}

fn vertex_format(f: VertexFormat) -> DXGI_FORMAT {
    match f {
        VertexFormat::R32G32B32Float => DXGI_FORMAT_R32G32B32_FLOAT,
        VertexFormat::R32G32Float => DXGI_FORMAT_R32G32_FLOAT,
        VertexFormat::R16G16B16A16Float => DXGI_FORMAT_R16G16B16A16_FLOAT,
        VertexFormat::R16G16Float => DXGI_FORMAT_R16G16_FLOAT,
        VertexFormat::R16G16B16A16Snorm => DXGI_FORMAT_R16G16B16A16_SNORM,
        VertexFormat::R16G16Snorm => DXGI_FORMAT_R16G16_SNORM,
    }
}

fn geometry(t: &Triangles) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    let index_format = match t.index_format {
        None => DXGI_FORMAT_UNKNOWN,
        Some(IndexFormat::U16) => DXGI_FORMAT_R16_UINT,
        Some(IndexFormat::U32) => DXGI_FORMAT_R32_UINT,
    };
    D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(t.flags as i32),
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: t.transform,
                IndexFormat: index_format,
                VertexFormat: vertex_format(t.format),
                IndexCount: t.index_count,
                VertexCount: t.vertex_count,
                IndexBuffer: t.indices,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: t.vertices,
                    StrideInBytes: t.stride,
                },
            },
        },
    }
}

/// The inputs; `geoms` must outlive them.
fn inputs(
    kind: AccelKind,
    flags: u32,
    i: &AccelInputs<'_>,
    geoms: &mut Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    let (count, anon) = match i {
        AccelInputs::Bottom(tris) => {
            *geoms = tris.iter().map(geometry).collect();
            (
                geoms.len() as u32,
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: geoms.as_ptr(),
                },
            )
        }
        AccelInputs::Top { instances, count } => (
            *count,
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: *instances,
            },
        ),
    };
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: ty(kind),
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS((flags & flags::ALL) as i32),
        NumDescs: count,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: anon,
    }
}

impl D3d12Device {
    fn device5(&self) -> ID3D12Device5 {
        self.device.cast().expect("ID3D12Device5 (ray tracing)")
    }
}

impl AccelDevice for D3d12Device {
    type Accel = Accel;

    fn ray_query(&self) -> bool {
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        let ok = unsafe {
            self.device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS5,
                    (&raw mut o5).cast(),
                    size_of_val(&o5) as u32,
                )
                .is_ok()
        };
        ok && o5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0
    }

    fn accel_sizes(&self, kind: AccelKind, flags: u32, i: &AccelInputs<'_>) -> AccelSizes {
        let mut geoms = Vec::new();
        let inputs = inputs(kind, flags, i, &mut geoms);
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe {
            self.device5()
                .GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info)
        };
        AccelSizes {
            result: info.ResultDataMaxSizeInBytes,
            build_scratch: info.ScratchDataSizeInBytes,
            update_scratch: info.UpdateScratchDataSizeInBytes,
        }
    }

    fn create_accel(
        &self,
        kind: AccelKind,
        buffer: &Buffer,
        offset: u64,
        size: u64,
    ) -> Result<Accel> {
        if !offset.is_multiple_of(ACCEL_ALIGN) {
            bail!("structure offset {offset:#x} is not a multiple of {ACCEL_ALIGN}");
        }
        if offset + size > buffer.desc.size {
            bail!(
                "structure {offset:#x}+{size:#x} past its buffer ({:#x})",
                buffer.desc.size
            );
        }
        if !buffer.desc.usage.contains(BufferUsage::ACCEL_STORAGE) {
            bail!("a structure in a buffer made without ACCEL_STORAGE");
        }
        Ok(Accel {
            address: buffer.address + offset,
            kind,
            size,
            _buffer: buffer.raw.clone(),
        })
    }

    fn accel_address(&self, accel: &Accel) -> u64 {
        accel.address
    }

    fn accel_scratch_align(&self) -> u64 {
        u64::from(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT)
    }
}

impl AccelList<D3d12Device> for List {
    fn build_accel(
        &mut self,
        dst: &Accel,
        src: Option<&Accel>,
        kind: AccelKind,
        flags: u32,
        i: &AccelInputs<'_>,
        scratch: u64,
        compacted_size_to: Option<(&Buffer, u64)>,
    ) {
        let mut geoms = Vec::new();
        let mut inputs = inputs(kind, flags, i, &mut geoms);
        if src.is_some() {
            inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        }
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: dst.address,
            Inputs: inputs,
            SourceAccelerationStructureData: src.map_or(0, |s| s.address),
            ScratchAccelerationStructureData: scratch,
        };
        let post = compacted_size_to.map(|(b, off)| {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: b.address + off,
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            }
        });
        unsafe {
            self.list.BuildRaytracingAccelerationStructure(
                &desc,
                post.as_ref().map(std::slice::from_ref),
            )
        };
    }

    fn copy_accel(&mut self, dst: &Accel, src: &Accel, compact: bool) {
        let mode = if compact {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE
        };
        unsafe {
            self.list
                .CopyRaytracingAccelerationStructure(dst.address, src.address, mode)
        };
    }

    fn accel_barrier(&mut self) {
        let sync = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
            | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE
            | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO
            | D3D12_BARRIER_SYNC_COMPUTE_SHADING
            | D3D12_BARRIER_SYNC_COPY;
        let sync = if self.queue == QueueKind::Graphics {
            sync | D3D12_BARRIER_SYNC_ALL_SHADING
        } else {
            sync
        };
        let access = D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
            | D3D12_BARRIER_ACCESS_COPY_SOURCE
            | D3D12_BARRIER_ACCESS_COPY_DEST;
        let g = [D3D12_GLOBAL_BARRIER {
            SyncBefore: sync,
            SyncAfter: sync,
            AccessBefore: access,
            AccessAfter: access,
        }];
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pGlobalBarriers: g.as_ptr(),
            },
        };
        unsafe { self.list.Barrier(&[group]) };
    }
}

/// The probe's own root signature: t0 a root SRV (the top level), u0 a
/// root UAV, b0 four constants.
pub struct Probe {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}
unsafe impl Send for Probe {}
unsafe impl std::marker::Sync for Probe {}

impl RayQueryProbe for D3d12Device {
    type Probe = Probe;

    fn create_probe(&self) -> Result<Probe> {
        let descriptor = |register| D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: register,
                RegisterSpace: 0,
            },
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: descriptor(0),
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: descriptor(0),
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: 4,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            ..Default::default()
        };
        let mut blob = None;
        unsafe {
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
        }
        .context("probe root signature")?;
        let blob = blob.ok_or_else(|| anyhow!("no root signature blob"))?;
        let bytes = unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
        };
        let root: ID3D12RootSignature = unsafe { self.device.CreateRootSignature(0, bytes) }?;
        let pd = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: super::borrow(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: CS_RAYQUERY.dxil.as_ptr().cast(),
                BytecodeLength: CS_RAYQUERY.dxil.len(),
            },
            ..Default::default()
        };
        let pso: ID3D12PipelineState =
            unsafe { self.device.CreateComputePipelineState(&pd) }.context("probe pipeline")?;
        Ok(Probe { root, pso })
    }

    fn trace_probe(
        &self,
        list: &mut List,
        probe: &Probe,
        tlas: &Accel,
        out: &Buffer,
        params: [u32; 4],
        groups: u32,
    ) {
        unsafe {
            list.list.SetComputeRootSignature(&probe.root);
            list.list.SetPipelineState(&probe.pso);
            list.list.SetComputeRootShaderResourceView(0, tlas.address);
            list.list.SetComputeRootUnorderedAccessView(1, out.address);
            list.list
                .SetComputeRoot32BitConstants(2, 4, params.as_ptr().cast(), 0);
            list.list.Dispatch(groups, 1, 1);
        }
        // The list's own root signature goes back on at its next pipeline.
        list.rooted = [false; 2];
    }
}
