//! [`crate::accel`] on VK_KHR_acceleration_structure.
//!
//! D3D12 names a structure by a GPU address; Vulkan needs a
//! `VkAccelerationStructureKHR` over a buffer range, and instances name it by
//! its own device address. [`Accel`] is that object; the layer keeps one per
//! structure range it builds into.

use std::sync::Arc;

use anyhow::{Context, bail};
use ash::vk;

use super::{Buffer, Inner, List, VkDevice};
use crate::accel::*;
use crate::*;

pub struct Accel {
    inner: Arc<Inner>,
    raw: vk::AccelerationStructureKHR,
    address: u64,
    pub kind: AccelKind,
    pub size: u64,
}

impl Drop for Accel {
    fn drop(&mut self) {
        if let Some(a) = &self.inner.accel {
            unsafe { a.destroy_acceleration_structure(self.raw, None) };
        }
    }
}

impl Accel {
    pub fn raw(&self) -> vk::AccelerationStructureKHR {
        self.raw
    }
}

fn ty(kind: AccelKind) -> vk::AccelerationStructureTypeKHR {
    match kind {
        AccelKind::Top => vk::AccelerationStructureTypeKHR::TOP_LEVEL,
        AccelKind::Bottom => vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
    }
}

pub fn vertex_format(f: VertexFormat) -> vk::Format {
    match f {
        VertexFormat::R32G32B32Float => vk::Format::R32G32B32_SFLOAT,
        VertexFormat::R32G32Float => vk::Format::R32G32_SFLOAT,
        VertexFormat::R16G16B16A16Float => vk::Format::R16G16B16A16_SFLOAT,
        VertexFormat::R16G16Float => vk::Format::R16G16_SFLOAT,
        VertexFormat::R16G16B16A16Snorm => vk::Format::R16G16B16A16_SNORM,
        VertexFormat::R16G16Snorm => vk::Format::R16G16_SNORM,
    }
}

/// The build flags as Vulkan takes them: D3D12's bits minus `PERFORM_UPDATE`.
fn build_flags(flags: u32) -> vk::BuildAccelerationStructureFlagsKHR {
    vk::BuildAccelerationStructureFlagsKHR::from_raw(flags & flags::ALL)
}

/// The geometries and primitive counts of `inputs`.
fn geometries(
    inputs: &AccelInputs<'_>,
) -> (Vec<vk::AccelerationStructureGeometryKHR<'static>>, Vec<u32>) {
    match inputs {
        AccelInputs::Bottom(tris) => tris
            .iter()
            .map(|t| {
                let index_type = match t.index_format {
                    None => vk::IndexType::NONE_KHR,
                    Some(IndexFormat::U16) => vk::IndexType::UINT16,
                    Some(IndexFormat::U32) => vk::IndexType::UINT32,
                };
                let data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                    .vertex_format(vertex_format(t.format))
                    .vertex_data(vk::DeviceOrHostAddressConstKHR {
                        device_address: t.vertices,
                    })
                    .vertex_stride(t.stride)
                    // D3D12 VertexCount is a count; Vulkan maxVertex the highest index.
                    .max_vertex(t.vertex_count.saturating_sub(1))
                    .index_type(index_type)
                    .index_data(vk::DeviceOrHostAddressConstKHR {
                        device_address: t.indices,
                    })
                    .transform_data(vk::DeviceOrHostAddressConstKHR {
                        device_address: t.transform,
                    });
                let g = vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: data })
                    .flags(vk::GeometryFlagsKHR::from_raw(t.flags & 0x3));
                (g, t.primitives())
            })
            .unzip(),
        AccelInputs::Top { instances, count } => {
            let data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .array_of_pointers(false)
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: *instances,
                });
            let g = vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .geometry(vk::AccelerationStructureGeometryDataKHR { instances: data });
            (vec![g], vec![*count])
        }
    }
}

impl VkDevice {
    fn accel_fns(&self) -> &ash::khr::acceleration_structure::Device {
        self.inner
            .accel
            .as_ref()
            .expect("ray tracing is not enabled on this device (AccelDevice::ray_query)")
    }
}

impl AccelDevice for VkDevice {
    type Accel = Accel;

    fn ray_query(&self) -> bool {
        self.inner.accel.is_some()
    }

    fn accel_sizes(&self, kind: AccelKind, flags: u32, inputs: &AccelInputs<'_>) -> AccelSizes {
        let (geoms, counts) = geometries(inputs);
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(ty(kind))
            .flags(build_flags(flags))
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geoms);
        let mut out = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            self.accel_fns().get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &info,
                &counts,
                &mut out,
            )
        };
        AccelSizes {
            result: out.acceleration_structure_size,
            build_scratch: out.build_scratch_size,
            update_scratch: out.update_scratch_size,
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
        let a = self.accel_fns();
        let info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buffer.raw)
            .offset(offset)
            .size(size)
            .ty(ty(kind));
        let raw = unsafe { a.create_acceleration_structure(&info, None) }
            .context("vkCreateAccelerationStructureKHR")?;
        let address = unsafe {
            a.get_acceleration_structure_device_address(
                &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                    .acceleration_structure(raw),
            )
        };
        Ok(Accel {
            inner: self.inner.clone(),
            raw,
            address,
            kind,
            size,
        })
    }

    fn accel_address(&self, accel: &Accel) -> u64 {
        accel.address
    }

    fn accel_scratch_align(&self) -> u64 {
        self.inner.accel_scratch_align
    }
}

impl List {
    pub(super) fn free_accel_queries(&mut self) {
        for q in self.accel_queries.drain(..) {
            unsafe { self.inner.device.destroy_query_pool(q, None) };
        }
    }

    fn accel(&self) -> &ash::khr::acceleration_structure::Device {
        self.inner
            .accel
            .as_ref()
            .expect("ray tracing is not enabled on this device")
    }

    fn accel_memory_barrier(
        &self,
        src: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(src)
            .src_access_mask(src_access)
            .dst_stage_mask(dst)
            .dst_access_mask(dst_access)];
        unsafe {
            self.inner
                .device
                .cmd_pipeline_barrier2(self.cmd, &vk::DependencyInfo::default().memory_barriers(&b))
        };
    }
}

impl AccelList<VkDevice> for List {
    fn build_accel(
        &mut self,
        dst: &Accel,
        src: Option<&Accel>,
        kind: AccelKind,
        flags: u32,
        inputs: &AccelInputs<'_>,
        scratch: u64,
        compacted_size_to: Option<(&Buffer, u64)>,
    ) {
        debug_assert_eq!(dst.kind, kind);
        let (geoms, counts) = geometries(inputs);
        let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(ty(kind))
            .flags(build_flags(flags))
            .dst_acceleration_structure(dst.raw)
            .geometries(&geoms)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch,
            });
        info = match src {
            Some(s) => info
                .mode(vk::BuildAccelerationStructureModeKHR::UPDATE)
                .src_acceleration_structure(s.raw),
            None => info.mode(vk::BuildAccelerationStructureModeKHR::BUILD),
        };
        let ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR> = counts
            .iter()
            .map(|&n| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(n))
            .collect();
        unsafe {
            self.accel().cmd_build_acceleration_structures(
                self.cmd,
                std::slice::from_ref(&info),
                &[&ranges],
            )
        };
        let Some((buffer, offset)) = compacted_size_to else {
            return;
        };
        // D3D12 writes the post-build size into a buffer; Vulkan has it only as a
        // query, copied out to the same place.
        let d = &self.inner.device;
        let pool = match unsafe {
            d.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
                    .query_count(1),
                None,
            )
        } {
            Ok(p) => p,
            Err(_) => return,
        };
        self.accel_queries.push(pool);
        unsafe {
            d.cmd_reset_query_pool(self.cmd, pool, 0, 1);
            self.accel_memory_barrier(
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR,
            );
            self.accel().cmd_write_acceleration_structures_properties(
                self.cmd,
                &[dst.raw],
                vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                pool,
                0,
            );
            d.cmd_copy_query_pool_results(
                self.cmd,
                pool,
                0,
                1,
                buffer.raw,
                offset,
                8,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            );
        }
    }

    fn copy_accel(&mut self, dst: &Accel, src: &Accel, compact: bool) {
        let mode = if compact {
            vk::CopyAccelerationStructureModeKHR::COMPACT
        } else {
            vk::CopyAccelerationStructureModeKHR::CLONE
        };
        let info = vk::CopyAccelerationStructureInfoKHR::default()
            .src(src.raw)
            .dst(dst.raw)
            .mode(mode);
        unsafe {
            self.accel()
                .cmd_copy_acceleration_structure(self.cmd, &info)
        };
    }

    fn accel_barrier(&mut self) {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as P;
        // A D3D12 UAV barrier on a structure orders builds, copies, the
        // compacted-size copy-out and shader reads, both ways.
        // (copies run in the build stage without VK_KHR_ray_tracing_maintenance1)
        let stages = P::ACCELERATION_STRUCTURE_BUILD_KHR
            | P::COMPUTE_SHADER
            | P::COPY
            | if self.graphics {
                P::ALL_GRAPHICS
            } else {
                P::NONE
            };
        let access = A::ACCELERATION_STRUCTURE_READ_KHR
            | A::ACCELERATION_STRUCTURE_WRITE_KHR
            | A::SHADER_READ
            | A::SHADER_WRITE
            | A::TRANSFER_READ
            | A::TRANSFER_WRITE;
        self.accel_memory_barrier(stages, access, stages, access);
    }
}

pub struct Probe {
    inner: Arc<Inner>,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    sets: std::sync::Mutex<u32>,
}

impl Drop for Probe {
    fn drop(&mut self) {
        let d = &self.inner.device;
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

const PROBE_SETS: u32 = 64;

impl RayQueryProbe for VkDevice {
    type Probe = Probe;

    fn create_probe(&self) -> Result<Probe> {
        let i = &self.inner;
        let d = &i.device;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let set_layout = unsafe {
            d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }?;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(16)];
        let sl = [set_layout];
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sl)
                    .push_constant_ranges(&push),
                None,
            )
        }?;
        let module = i.shader(CS_RAYQUERY.spirv)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let r = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        unsafe { d.destroy_shader_module(module, None) };
        let pipeline = r.map_err(|(_, e)| anyhow::anyhow!("ray-query probe pipeline: {e:?}"))?[0];
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .descriptor_count(PROBE_SETS),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(PROBE_SETS),
        ];
        let pool = unsafe {
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(PROBE_SETS)
                    .pool_sizes(&sizes),
                None,
            )
        }?;
        Ok(Probe {
            inner: i.clone(),
            set_layout,
            layout,
            pipeline,
            pool,
            sets: std::sync::Mutex::new(0),
        })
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
        let d = &self.inner.device;
        {
            let mut n = probe.sets.lock().unwrap();
            assert!(
                *n < PROBE_SETS,
                "ray-query probe: more than {PROBE_SETS} traces"
            );
            *n += 1;
        }
        let sl = [probe.set_layout];
        let set = unsafe {
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(probe.pool)
                    .set_layouts(&sl),
            )
        }
        .expect("ray-query probe descriptor set")[0];
        let structures = [tlas.raw];
        let mut asw = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&structures);
        let bi = [vk::DescriptorBufferInfo::default()
            .buffer(out.raw)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let mut w0 = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .push_next(&mut asw);
        w0.descriptor_count = 1;
        let w1 = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&bi);
        unsafe {
            d.update_descriptor_sets(&[w0, w1], &[]);
            d.cmd_bind_pipeline(list.cmd, vk::PipelineBindPoint::COMPUTE, probe.pipeline);
            d.cmd_bind_descriptor_sets(
                list.cmd,
                vk::PipelineBindPoint::COMPUTE,
                probe.layout,
                0,
                &[set],
                &[],
            );
            let bytes: Vec<u8> = params.iter().flat_map(|p| p.to_le_bytes()).collect();
            d.cmd_push_constants(
                list.cmd,
                probe.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &bytes,
            );
            d.cmd_dispatch(list.cmd, groups, 1, 1);
        }
    }
}
