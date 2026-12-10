//! Ray-tracing acceleration structures: what `larp-gpu`'s `rt.rs` does with
//! host D3D12 DXR (prebuild sizes, bottom- and top-level builds, in-place
//! updates, the post-build compacted size, clone and compacting copies, a
//! structure's view) as an extension of [`Device`] and [`CommandList`].
//!
//! Proposed to V4 (HOME-3068) as additions to the core traits; kept in its own
//! file until V4 folds it in.
//!
//! The layouts the title and the layer write as bytes are the same on both
//! APIs, so no pass changes:
//!
//! - an instance is `D3D12_RAYTRACING_INSTANCE_DESC` ==
//!   `VkAccelerationStructureInstanceKHR` (64 bytes: 3x4 row-major transform,
//!   24-bit id + 8-bit mask, 24-bit hit-group offset + 8-bit flags, u64
//!   structure address). Its address is [`AccelDevice::accel_address`], which
//!   on Vulkan is the structure's device address, not its buffer's;
//! - build flags, geometry flags and instance flags have the same bit values
//!   (D3D12 `FRONT_COUNTERCLOCKWISE` is Vulkan `TRIANGLE_FLIP_FACING`, the same
//!   bit with the same meaning: both APIs call clockwise front-facing);
//! - a geometry's transform is a 3x4 row-major float matrix on both.
//!
//! D3D12's `PERFORM_UPDATE` (0x20) is not a flag here: an update is a build
//! with `src`. Vulkan requires the update's flags to equal the source build's
//! (VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03759), so callers keep
//! `ALLOW_COMPACTION` on updates (upstream larp#1690).

use crate::*;

/// Build flag bits (D3D12 values == Vulkan values).
pub mod flags {
    pub const ALLOW_UPDATE: u32 = 0x1;
    pub const ALLOW_COMPACTION: u32 = 0x2;
    pub const PREFER_FAST_TRACE: u32 = 0x4;
    pub const PREFER_FAST_BUILD: u32 = 0x8;
    pub const MINIMIZE_MEMORY: u32 = 0x10;
    /// D3D12 only; callers strip it and pass `src` instead.
    pub const PERFORM_UPDATE: u32 = 0x20;
    /// The bits both APIs share.
    pub const ALL: u32 = 0x1f;
}

/// Geometry flag bits (same on both).
pub mod geometry_flags {
    pub const OPAQUE: u32 = 0x1;
    pub const NO_DUPLICATE_ANYHIT: u32 = 0x2;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AccelKind {
    Top,
    Bottom,
}

/// The vertex formats DXR tier 1.0 builds from (what `rt.rs` passes after its
/// decode passes is `R32G32B32Float`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexFormat {
    R32G32B32Float,
    R32G32Float,
    R16G16B16A16Float,
    R16G16Float,
    R16G16B16A16Snorm,
    R16G16Snorm,
}

/// One triangle geometry, by device addresses (D3D12 GPU VAs, Vulkan buffer
/// device addresses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Triangles {
    pub vertices: u64,
    pub stride: u64,
    pub format: VertexFormat,
    /// Vertices in the buffer (D3D12 `VertexCount`).
    pub vertex_count: u32,
    /// 0 with `index_format: None`.
    pub indices: u64,
    pub index_format: Option<IndexFormat>,
    pub index_count: u32,
    /// A 3x4 row-major matrix's address; 0 for none.
    pub transform: u64,
    pub flags: u32,
}

impl Triangles {
    /// The triangles built (D3D12 counts primitive indices below this).
    pub fn primitives(&self) -> u32 {
        if self.vertex_count == 0 || self.vertices == 0 {
            0
        } else if self.index_format.is_none() {
            self.vertex_count / 3
        } else {
            self.index_count / 3
        }
    }
}

pub enum AccelInputs<'a> {
    Bottom(&'a [Triangles]),
    /// `count` 64-byte instances at device address `instances` (array layout).
    Top {
        instances: u64,
        count: u32,
    },
}

/// D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO /
/// VkAccelerationStructureBuildSizesInfoKHR.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccelSizes {
    pub result: u64,
    pub build_scratch: u64,
    pub update_scratch: u64,
}

/// Placement alignment of a structure in its buffer (both APIs: 256).
pub const ACCEL_ALIGN: u64 = 256;
/// Bytes of one instance.
pub const INSTANCE_BYTES: u64 = 64;

pub trait AccelDevice: Device {
    type Accel: Send + Sync;

    /// Whether structures and ray queries work at all.
    fn ray_query(&self) -> bool;
    /// Sizes of a build of `inputs` (no buffer is read).
    fn accel_sizes(&self, kind: AccelKind, flags: u32, inputs: &AccelInputs<'_>) -> AccelSizes;
    /// A structure at `offset..offset + size` of `buffer`. `buffer` must not
    /// be sparse (`Placement::Reserved`): Vulkan forbids structures in sparse
    /// residency buffers (VUID-VkAccelerationStructureCreateInfoKHR-buffer-03615).
    fn create_accel(
        &self,
        kind: AccelKind,
        buffer: &Self::Buffer,
        offset: u64,
        size: u64,
    ) -> Result<Self::Accel>;
    /// What instances and shaders name the structure by.
    fn accel_address(&self, accel: &Self::Accel) -> u64;
    /// Alignment of a build's scratch address (D3D12: 256).
    fn accel_scratch_align(&self) -> u64;
}

pub trait AccelList<D: AccelDevice>: CommandList<D> {
    /// Builds `dst` from `inputs`, or updates `src` into `dst` (they may be the
    /// same structure). `scratch` is a device address, aligned to
    /// [`AccelDevice::accel_scratch_align`]. With `compacted_size_to`, the
    /// structure's compacted size is written there as a u64 once the build is
    /// done (D3D12's post-build `COMPACTED_SIZE`); `flags` must then hold
    /// `ALLOW_COMPACTION`, and the buffer must be device memory made with
    /// `STORAGE` (D3D12 writes it as unordered access: a readback buffer
    /// gets nothing).
    #[allow(clippy::too_many_arguments)]
    fn build_accel(
        &mut self,
        dst: &D::Accel,
        src: Option<&D::Accel>,
        kind: AccelKind,
        flags: u32,
        inputs: &AccelInputs<'_>,
        scratch: u64,
        compacted_size_to: Option<(&D::Buffer, u64)>,
    );
    /// A clone of `src` into `dst`, or its compaction (`dst` made with at least
    /// the compacted size).
    fn copy_accel(&mut self, dst: &D::Accel, src: &D::Accel, compact: bool);
    /// Orders structure builds and copies against each other and against
    /// shader reads and the compacted-size copy-out (a D3D12 UAV barrier on
    /// the structure's buffer).
    fn accel_barrier(&mut self);
}

/// Test-only: one dispatch of the ray-query probe (`shaders/cs_rayquery.hlsl`)
/// with a top level bound as `t0` and `out` as `u0`. Each backend binds it its
/// own way until the bindless model has a structure slot (V1/V4).
pub trait RayQueryProbe: AccelDevice {
    type Probe;
    fn create_probe(&self) -> Result<Self::Probe>;
    /// `params`: grid width, ray mask, origin z (f32 bits), flip; `groups` of 32 rays.
    fn trace_probe(
        &self,
        list: &mut Self::List,
        probe: &Self::Probe,
        tlas: &Self::Accel,
        out: &Self::Buffer,
        params: [u32; 4],
        groups: u32,
    );
}

pub const CS_RAYQUERY: ShaderCode<'static> = ShaderCode {
    dxil: include_bytes!("../shaders/cs_rayquery.dxil"),
    spirv: include_bytes!("../shaders/cs_rayquery.spv"),
};

/// What `rt.rs` already builds, read as Vulkan takes it: one
/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes, the `windows` crate's layout)
/// as a [`Triangles`]. `None` for what DXR tier 1.0 has and Vulkan builds
/// differently or `rt.rs` never makes: procedural (AABB) geometry, or a vertex
/// or index format outside the tier-1.0 set.
pub fn triangles_from_d3d12(desc: &[u8; 56]) -> Option<Triangles> {
    let u32_at = |o: usize| u32::from_le_bytes(desc[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(desc[o..o + 8].try_into().unwrap());
    // Type, Flags, then the triangles: Transform3x4, IndexFormat, VertexFormat,
    // IndexCount, VertexCount, IndexBuffer, VertexBuffer { StartAddress, StrideInBytes }.
    if u32_at(0) != 0 {
        return None;
    }
    let format = match u32_at(20) {
        6 => VertexFormat::R32G32B32Float,
        16 => VertexFormat::R32G32Float,
        10 => VertexFormat::R16G16B16A16Float,
        34 => VertexFormat::R16G16Float,
        13 => VertexFormat::R16G16B16A16Snorm,
        37 => VertexFormat::R16G16Snorm,
        _ => return None,
    };
    let index_format = match u32_at(16) {
        0 => None,
        57 => Some(IndexFormat::U16),
        42 => Some(IndexFormat::U32),
        _ => return None,
    };
    Some(Triangles {
        vertices: u64_at(40),
        stride: u64_at(48),
        format,
        vertex_count: u32_at(28),
        indices: if index_format.is_some() {
            u64_at(32)
        } else {
            0
        },
        index_format,
        index_count: if index_format.is_some() {
            u32_at(24)
        } else {
            0
        },
        transform: u64_at(8),
        flags: u32_at(4),
    })
}

/// D3D12 build flags as a Vulkan build takes them (`rt.rs`
/// `normalize_update_flags`, larp#1690): `PERFORM_UPDATE` becomes an update
/// only when an updatable source exists, and every other bit stays, so an
/// update's flags equal its source build's (VUID-...-pInfos-03759).
/// Returns (flags for the build, update?, fell back to a full build?).
pub fn split_update(flags: u32, can_update: bool) -> (u32, bool, bool) {
    let asked = flags & flags::PERFORM_UPDATE != 0;
    (
        flags & flags::ALL,
        asked && can_update,
        asked && !can_update,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3d12_geometry_desc_reads_as_triangles() {
        let mut d = [0u8; 56];
        let put32 =
            |d: &mut [u8; 56], o: usize, v: u32| d[o..o + 4].copy_from_slice(&v.to_le_bytes());
        let put64 =
            |d: &mut [u8; 56], o: usize, v: u64| d[o..o + 8].copy_from_slice(&v.to_le_bytes());
        put32(&mut d, 4, geometry_flags::OPAQUE);
        put64(&mut d, 8, 0x1000);
        put32(&mut d, 16, 57);
        put32(&mut d, 20, 6);
        put32(&mut d, 24, 384);
        put32(&mut d, 28, 81);
        put64(&mut d, 32, 0x2000);
        put64(&mut d, 40, 0x3000);
        put64(&mut d, 48, 12);
        let t = triangles_from_d3d12(&d).unwrap();
        assert_eq!(
            t,
            Triangles {
                vertices: 0x3000,
                stride: 12,
                format: VertexFormat::R32G32B32Float,
                vertex_count: 81,
                indices: 0x2000,
                index_format: Some(IndexFormat::U16),
                index_count: 384,
                transform: 0x1000,
                flags: geometry_flags::OPAQUE,
            }
        );
        assert_eq!(t.primitives(), 128);
        put32(&mut d, 16, 0);
        let n = triangles_from_d3d12(&d).unwrap();
        assert_eq!(
            (n.index_format, n.indices, n.index_count, n.primitives()),
            (None, 0, 0, 27)
        );
        put32(&mut d, 0, 1);
        assert!(triangles_from_d3d12(&d).is_none());
    }

    #[test]
    fn updates_keep_allow_compaction() {
        let source = flags::ALLOW_UPDATE | flags::ALLOW_COMPACTION;
        assert_eq!(
            split_update(source | flags::PERFORM_UPDATE, true),
            (source, true, false)
        );
        assert_eq!(
            split_update(source | flags::PERFORM_UPDATE, false),
            (source, false, true)
        );
        assert_eq!(split_update(source, true), (source, false, false));
    }
}
