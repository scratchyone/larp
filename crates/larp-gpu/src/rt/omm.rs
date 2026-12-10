//! Opacity micromaps (DXR tier 1.2, D3D12 "Opacity micromaps"), opt-in with
//! `LARP_OPT_DXR_OMM=1`.
//!
//! What is here is the host's side of them, without any opacity data of the title's:
//!
//! - the device's support: ray-tracing tier 1.2 and shader model 6.9 ([`Support`]);
//! - the OC1 encoding: a micro-triangle's index on the space-filling curve ([`index_of`], the
//!   reference code of Vulkan's `VK_EXT_opacity_micromap` appendix, CC-BY-4.0) and the
//!   4-state packing ([`pack_4_state`]);
//! - an opacity micromap array's inputs ([`ArrayPlan`]) and its build ([`build_array`],
//!   `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_ARRAY`);
//! - the bottom levels' linkage ([`Linked`]): each non-opaque triangle geometry the host builds
//!   becomes an OMM triangle geometry whose triangles all take the special index
//!   `FULLY_UNKNOWN_OPAQUE` (a candidate goes to the shader as now), built with
//!   `ALLOW_DISABLE_OMMS`; every instance the host writes carries `DISABLE_OMMS`
//!   ([`INSTANCE_DISABLE_OMMS`]).
//!
//! The title's ray queries declare no `RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS` (their shaders
//! are below shader model 6.9), and traversing a micromap without it is undefined; with
//! `DISABLE_OMMS` on every instance no query meets one. So nothing a shader sees changes: the
//! switch measures what the linkage costs (structure sizes, build and trace time) and whether
//! the driver takes it in the title's builds, updates, compactions and rehydrates. Opacity
//! data from the title's alpha textures is not here: which texture and which UVs a triangle
//! takes is only known where the title's candidate body reads its record (by the instance's
//! contribution and the geometry index), not at a bottom level's build
//! (`reports/HOME-<code>.md`, "Architectural barrier").
//!
//! The D3D12 types are not in the `windows` crate this builds with (0.62: no tier 1.2, no
//! OMM types), so they are declared here as the DirectX-Specs `Raytracing.md` states them.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// `D3D12_RAYTRACING_TIER_1_2`.
pub(super) const TIER_1_2: i32 = 12;
/// `D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES`.
const GEOMETRY_TYPE_OMM_TRIANGLES: i32 = 2;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_ARRAY`.
const TYPE_OPACITY_MICROMAP_ARRAY: i32 = 2;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_DISABLE_OMMS`.
pub(super) const BUILD_ALLOW_DISABLE_OMMS: u32 = 0x80;
/// `D3D12_RAYTRACING_INSTANCE_FLAG_DISABLE_OMMS` where the instance description's last-but-one
/// dword has it (the flags byte is its top byte).
pub(super) const INSTANCE_DISABLE_OMMS: u32 = 0x20 << 24;
/// `D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT_OC1_4_STATE`.
pub(super) const FORMAT_OC1_4_STATE: u32 = 2;
/// `D3D12_RAYTRACING_OPACITY_MICROMAP_OC1_MAX_SUBDIVISION_LEVEL`.
pub(super) const MAX_LEVEL: u32 = 12;
/// `D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_BYTE_ALIGNMENT`.
pub(super) const ARRAY_ALIGNMENT: u64 = 128;

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_STATE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum State {
    Transparent = 0,
    Opaque = 1,
    UnknownTransparent = 2,
    UnknownOpaque = 3,
}

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_SPECIAL_INDEX`: a triangle's index for a micromap of one
/// state, as an R32_UINT index buffer holds it.
pub(super) const fn special_index(state: State) -> u32 {
    match state {
        State::Transparent => -1i32 as u32,
        State::Opaque => -2i32 as u32,
        State::UnknownTransparent => -3i32 as u32,
        State::UnknownOpaque => -4i32 as u32,
    }
}

/// `D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Linkage {
    index_buffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE,
    index_format: DXGI_FORMAT,
    base_location: u32,
    array: u64,
}

/// `D3D12_RAYTRACING_GEOMETRY_OMM_TRIANGLES_DESC`.
#[repr(C)]
#[derive(Clone, Copy)]
struct OmmTriangles {
    triangles: *const D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
    linkage: *const Linkage,
}

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct HistogramEntry {
    pub count: u32,
    pub level: u32,
    pub format: u32,
}

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC`.
#[repr(C)]
struct ArrayDesc {
    histogram_entries: u32,
    histogram: *const HistogramEntry,
    input: u64,
    per_omm: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE,
}

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_DESC`: the byte offset of its data in the input buffer,
/// then `SubdivisionLevel : 16` and `Format : 16` in one dword.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct MicromapDesc {
    pub byte_offset: u32,
    pub level_and_format: u32,
}

const _: () = {
    assert!(size_of::<Linkage>() == 32);
    assert!(size_of::<OmmTriangles>() == 16);
    assert!(size_of::<HistogramEntry>() == 12);
    assert!(size_of::<ArrayDesc>() == 40);
    assert!(size_of::<MicromapDesc>() == 8);
    // The OMM triangles' description sits in the geometry description's union, which is
    // larger (the triangles' 48 bytes) and starts at byte 8.
    assert!(size_of::<D3D12_RAYTRACING_GEOMETRY_DESC>() == 56);
    assert!(std::mem::offset_of!(D3D12_RAYTRACING_GEOMETRY_DESC, Anonymous) == 8);
};

/// `LARP_OPT_DXR_OMM=1` (default off).
pub(super) fn opted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_OPT_DXR_OMM");
        tracing::info!(
            on,
            "perf: opacity micromap linkage, DXR 1.2 (LARP_OPT_DXR_OMM, opt-in)"
        );
        on
    })
}

/// What the device says of opacity micromaps: its ray-tracing tier
/// (`D3D12_OPTIONS5::RaytracingTier`) and highest shader model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Support {
    pub tier: i32,
    pub model: i32,
}

impl Support {
    /// The device's answers.
    pub(super) fn of(device: &ID3D12Device) -> Support {
        let tier = crate::host::raytracing_tier(device).unwrap_or(0);
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_9,
        };
        // SAFETY: a plain query into a struct of its size.
        let asked = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut model).cast(),
                size_of_val(&model) as u32,
            )
        };
        Support {
            tier,
            model: if asked.is_ok() {
                model.HighestShaderModel.0
            } else {
                0
            },
        }
    }

    /// Opacity micromap arrays and linkage: tier 1.2.
    pub(super) fn micromaps(self) -> bool {
        self.tier >= TIER_1_2
    }

    /// `RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS` in a shader: shader model 6.9.
    pub(super) fn ray_query_flag(self) -> bool {
        self.model >= D3D_SHADER_MODEL_6_9.0
    }
}

/// The index on the OC1 space-filling curve of the micro-triangle that holds barycentrics
/// `(u, v)` (D3D12's: weight of vertex 1, of vertex 2) at subdivision `level`. The reference
/// code of the Vulkan specification's `VK_EXT_opacity_micromap` appendix (CC-BY-4.0), which
/// D3D12's OC1 order is the same as: into the sub-triangle by vertex 0, then the middle one
/// flipped, then the one by vertex 1, then the one by vertex 2 flipped.
pub(super) fn index_of(u: f32, v: f32, level: u32) -> u32 {
    let u = u.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0);
    let n = 1u32 << level;
    let fu = u * n as f32;
    let fv = v * n as f32;
    let mut iu = fu as u32;
    let mut iv = fv as u32;
    let uf = fu - iu as f32;
    let vf = fv - iv as f32;
    if iu >= n {
        iu = n - 1;
    }
    if iv >= n {
        iv = n - 1;
    }
    let iuv = iu + iv;
    if iuv >= n {
        iu -= iuv - n + 1;
    }
    let mut iw = !(iu + iv);
    if uf + vf >= 1.0 && iuv < n - 1 {
        iw = iw.wrapping_sub(1);
    }
    let mut b0 = !(iu ^ iw);
    b0 &= n - 1;
    let t = (iu ^ iv) & b0;
    let mut f = t;
    f ^= f >> 1;
    f ^= f >> 2;
    f ^= f >> 4;
    f ^= f >> 8;
    let mut b1 = ((f ^ iu) & !b0) | t;
    let spread = |mut x: u32| {
        x = (x | (x << 8)) & 0x00ff_00ff;
        x = (x | (x << 4)) & 0x0f0f_0f0f;
        x = (x | (x << 2)) & 0x3333_3333;
        (x | (x << 1)) & 0x5555_5555
    };
    b0 = spread(b0);
    b1 = spread(b1);
    b0 | (b1 << 1)
}

/// The micro-triangles of `level` as (curve index, the barycentrics of its three corners),
/// in curve order: the upright ones at (i, j), i + j < n, corners (i, j), (i + 1, j),
/// (i, j + 1); the flipped ones at (i, j), i + j < n - 1, corners (i + 1, j), (i, j + 1),
/// (i + 1, j + 1); all over n. A bake samples the texture over each.
pub(super) fn micro_triangles(level: u32) -> Vec<[[f32; 2]; 3]> {
    let n = 1u32 << level;
    let s = 1.0 / n as f32;
    let mut out = vec![[[0.0; 2]; 3]; 1 << (2 * level)];
    for i in 0..n {
        for j in 0..n - i {
            let (a, b) = (i as f32 * s, j as f32 * s);
            let up = [[a, b], [a + s, b], [a, b + s]];
            out[index_of(a + s / 3.0, b + s / 3.0, level) as usize] = up;
            if i + j + 1 < n {
                let down = [[a + s, b], [a, b + s], [a + s, b + s]];
                out[index_of(a + 2.0 * s / 3.0, b + 2.0 * s / 3.0, level) as usize] = down;
            }
        }
    }
    out
}

/// `states` (curve order) as OC1 4-state data: two bits each, the first in the low bits of
/// the first byte.
pub(super) fn pack_4_state(states: &[State]) -> Vec<u8> {
    let mut out = vec![0u8; states.len().div_ceil(4)];
    for (i, s) in states.iter().enumerate() {
        out[i / 4] |= (*s as u8) << (2 * (i % 4));
    }
    out
}

/// The bytes of one OC1 micromap's data (at least one byte).
pub(super) fn data_bytes(level: u32, format: u32) -> u32 {
    ((format << (2 * level)).div_ceil(8)).max(1)
}

/// An opacity micromap array's inputs: the micromaps' data packed one after another, their
/// descriptions (offset, level and format) and the histogram of (level, format).
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct ArrayPlan {
    pub data: Vec<u8>,
    pub descs: Vec<MicromapDesc>,
    pub histogram: Vec<HistogramEntry>,
}

impl ArrayPlan {
    /// Appends a 4-state micromap of `states` (4^level of them, curve order); its index in the
    /// array.
    pub(super) fn push_4_state(&mut self, level: u32, states: &[State]) -> u32 {
        assert!(level <= MAX_LEVEL && states.len() == 1 << (2 * level));
        let at = self.data.len() as u32;
        let mut bytes = pack_4_state(states);
        bytes.resize(data_bytes(level, FORMAT_OC1_4_STATE) as usize, 0);
        self.data.extend_from_slice(&bytes);
        self.descs.push(MicromapDesc {
            byte_offset: at,
            level_and_format: level | (FORMAT_OC1_4_STATE << 16),
        });
        match self
            .histogram
            .iter_mut()
            .find(|h| h.level == level && h.format == FORMAT_OC1_4_STATE)
        {
            Some(h) => h.count += 1,
            None => self.histogram.push(HistogramEntry {
                count: 1,
                level,
                format: FORMAT_OC1_4_STATE,
            }),
        }
        self.descs.len() as u32 - 1
    }
}

/// The D3D12 inputs of an opacity micromap array of `plan`, its data at `input` (on 128
/// bytes) and descriptions at `descs`; `desc` is what the inputs point to.
fn array_inputs(
    plan: &ArrayPlan,
    input: u64,
    descs: u64,
    desc: &mut ArrayDesc,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    *desc = ArrayDesc {
        histogram_entries: plan.histogram.len() as u32,
        histogram: plan.histogram.as_ptr(),
        input,
        per_omm: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
            StartAddress: descs,
            StrideInBytes: size_of::<MicromapDesc>() as u64,
        },
    };
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE(TYPE_OPACITY_MICROMAP_ARRAY),
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        // `pOpacityMicromapArrayDesc`, a pointer in the same union.
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            InstanceDescs: (&raw const *desc) as u64,
        },
    }
}

/// The device's sizes of an opacity micromap array of `plan`.
pub(super) fn array_sizes(
    device: &ID3D12Device5,
    plan: &ArrayPlan,
) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
    let mut desc = ArrayDesc {
        histogram_entries: 0,
        histogram: std::ptr::null(),
        input: 0,
        per_omm: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE::default(),
    };
    let inputs = array_inputs(plan, 0, 0, &mut desc);
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: inputs whose description and histogram live through the call; no address is read.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    info
}

/// Records the build of an opacity micromap array of `plan` into `dest` (state
/// `RAYTRACING_ACCELERATION_STRUCTURE`, on 128 bytes), its data at `input` and descriptions at
/// `descs` (both readable by the build), with `scratch`.
pub(super) fn build_array(
    l4: &ID3D12GraphicsCommandList4,
    plan: &ArrayPlan,
    input: u64,
    descs: u64,
    dest: u64,
    scratch: u64,
) {
    debug_assert!(input.is_multiple_of(ARRAY_ALIGNMENT) && dest.is_multiple_of(ARRAY_ALIGNMENT));
    let mut desc = ArrayDesc {
        histogram_entries: 0,
        histogram: std::ptr::null(),
        input: 0,
        per_omm: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE::default(),
    };
    let inputs = array_inputs(plan, input, descs, &mut desc);
    let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: dest,
        Inputs: inputs,
        SourceAccelerationStructureData: 0,
        ScratchAccelerationStructureData: scratch,
    };
    // SAFETY: an open list; the description and histogram live through the call, the buffers
    // while the list holds them.
    unsafe { l4.BuildRaytracingAccelerationStructure(&build, None) };
}

/// The host's linkage: a buffer of [`special_index`]`(UnknownOpaque)` for `capacity`
/// triangles that every linked geometry's index buffer is.
pub(super) struct Omm {
    _special: ID3D12Resource,
    special_gpu: u64,
    capacity: u32,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub support: Support,
}

static OMM: OnceLock<Option<Omm>> = OnceLock::new();

/// Linked geometries, geometries left unlinked (more triangles than the index buffer
/// holds), since the last report.
static C_LINKED: AtomicU64 = AtomicU64::new(0);
static C_TOO_LONG: AtomicU64 = AtomicU64::new(0);

/// Triangles a linked geometry has at most: `LARP_OMM_TRIANGLES`, default 4 Mi (16 MiB of
/// index buffer in the card's memory).
fn capacity() -> u32 {
    std::env::var("LARP_OMM_TRIANGLES")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(4 << 20)
        .min(1 << 28)
}

/// The linkage when it is on: made by [`make`] at the host's ray-tracing set-up.
pub(super) fn on() -> Option<&'static Omm> {
    OMM.get().and_then(Option::as_ref)
}

/// Sets up the linkage when `LARP_OPT_DXR_OMM=1` and the device has tier 1.2: the index
/// buffer (filled on a list of ours run now, before any build can read it, as the empty top
/// level is) and a test array and bottom level ([`self_test`]). Says why when it is not.
pub(super) fn make(
    host: &'static crate::host::Host,
    device: &ID3D12Device5,
    buffer: impl Fn(u64, D3D12_RESOURCE_STATES, &'static str) -> Option<ID3D12Resource>,
) {
    OMM.get_or_init(|| {
        if !opted() {
            return None;
        }
        let support = Support::of(&host.device);
        tracing::info!(
            tier = %crate::host::tier_text(support.tier),
            shader_model = format_args!("{}.{}", support.model >> 4, support.model & 15),
            micromaps = support.micromaps(),
            ray_query_flag = support.ray_query_flag(),
            "host ray tracing: opacity micromaps, the device's support"
        );
        if !support.micromaps() {
            tracing::warn!("host ray tracing: LARP_OPT_DXR_OMM=1 needs ray-tracing tier 1.2; the linkage is off");
            return None;
        }
        let capacity = capacity();
        let bytes = u64::from(capacity) * 4;
        let (upload, data) = host.shared_buffer(crate::hostmem::Pool::RayTracing, bytes)?;
        // SAFETY: the mapping of `bytes` bytes, dword aligned.
        unsafe {
            std::slice::from_raw_parts_mut(data.cast::<u32>(), capacity as usize).fill(special_index(State::UnknownOpaque));
        }
        let special = buffer(bytes, D3D12_RESOURCE_STATE_COPY_DEST, "opacity micromap special indices")?;
        crate::host::name(&special, || "host ray tracing: opacity micromap special indices".into());
        let list = host.new_list().ok()?;
        // SAFETY: an open list of ours and live buffers of `bytes` bytes.
        unsafe {
            list.list.CopyBufferRegion(&special, 0, &upload, 0, bytes);
            list.list.ResourceBarrier(&[crate::host::transition(
                &special,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
        list.keep(&upload);
        let tested = self_test(host, device, &list, &buffer);
        list.close();
        host.execute(&[&list]);
        // SAFETY: a live buffer.
        let special_gpu = unsafe { special.GetGPUVirtualAddress() };
        tracing::info!(
            triangles = capacity,
            self_test = tested.as_deref().unwrap_or("not recorded"),
            "host ray tracing: opacity micromap linkage on (every non-opaque geometry FULLY_UNKNOWN_OPAQUE, every \
             instance DISABLE_OMMS)"
        );
        Some(Omm { _special: special, special_gpu, capacity, support })
    });
}

/// Records on `list` the build of a one-micromap array (level 3, 4-state: opaque where
/// u > 1/2, unknown elsewhere) and of a one-triangle bottom level linked to it, so that the
/// driver takes an array and a non-special index before the title's builds use the linkage.
/// The sizes it asked, as the log says them; `None` if a buffer could not be made.
fn self_test(
    host: &'static crate::host::Host,
    device: &ID3D12Device5,
    list: &crate::host::HostList,
    buffer: &impl Fn(u64, D3D12_RESOURCE_STATES, &'static str) -> Option<ID3D12Resource>,
) -> Option<String> {
    let level = 3;
    let states: Vec<State> = micro_triangles(level)
        .iter()
        .map(|t| {
            if t.iter().all(|c| c[0] >= 0.5) {
                State::Opaque
            } else {
                State::UnknownOpaque
            }
        })
        .collect();
    let mut plan = ArrayPlan::default();
    let index = plan.push_4_state(level, &states);
    let array_info = array_sizes(device, &plan);
    if array_info.ResultDataMaxSizeInBytes == 0 {
        return Some("the device sized the array at 0 bytes; not built".into());
    }
    // Inputs, one shared buffer: data at 0 (on 128), descriptions at 256, the triangle's
    // vertices at 512, its micromap index at 768.
    let (inputs, data) = host.shared_buffer(crate::hostmem::Pool::RayTracing, 1024)?;
    // SAFETY: the mapping of 1024 bytes; every write is inside it.
    unsafe {
        std::ptr::copy_nonoverlapping(plan.data.as_ptr(), data, plan.data.len());
        std::ptr::copy_nonoverlapping(
            plan.descs.as_ptr().cast::<u8>(),
            data.add(256),
            plan.descs.len() * 8,
        );
        let vertices: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        std::ptr::copy_nonoverlapping(vertices.as_ptr().cast::<u8>(), data.add(512), 36);
        std::ptr::copy_nonoverlapping((&raw const index).cast::<u8>(), data.add(768), 4);
    }
    // SAFETY: a live buffer.
    let base = unsafe { inputs.GetGPUVirtualAddress() };
    let array = buffer(
        array_info.ResultDataMaxSizeInBytes,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        "opacity micromap test array",
    )?;
    let triangles = [D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0,
                IndexFormat: DXGI_FORMAT_UNKNOWN,
                VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                IndexCount: 0,
                VertexCount: 3,
                IndexBuffer: 0,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: base + 512,
                    StrideInBytes: 12,
                },
            },
        },
    }];
    // SAFETY: a live buffer.
    let array_gpu = unsafe { array.GetGPUVirtualAddress() };
    let linked = Linked::with(&triangles, |_| {
        Some(Linkage {
            index_buffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                StartAddress: base + 768,
                StrideInBytes: 4,
            },
            index_format: DXGI_FORMAT_R32_UINT,
            base_location: 0,
            array: array_gpu,
        })
    });
    let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(BUILD_ALLOW_DISABLE_OMMS as i32),
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: linked.descs().as_ptr(),
        },
    };
    let mut blas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: inputs whose descriptions live through the call.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&blas_inputs, &mut blas_info) };
    let blas = buffer(
        blas_info.ResultDataMaxSizeInBytes,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        "opacity micromap test bottom level",
    )?;
    let scratch = buffer(
        array_info
            .ScratchDataSizeInBytes
            .max(blas_info.ScratchDataSizeInBytes)
            .max(256),
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        "opacity micromap test scratch",
    )?;
    let l4 = &list.list7;
    // SAFETY: an open list; the buffers are kept by it; the descriptions live through the calls.
    unsafe {
        let scratch_gpu = scratch.GetGPUVirtualAddress();
        build_array(l4, &plan, base, base + 256, array_gpu, scratch_gpu);
        // The bottom level reads the array, and reuses the scratch.
        l4.ResourceBarrier(&[
            super::uav_barrier_for(&array),
            super::uav_barrier_for(&scratch),
        ]);
        let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: blas.GetGPUVirtualAddress(),
            Inputs: blas_inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch_gpu,
        };
        l4.BuildRaytracingAccelerationStructure(&build, None);
    }
    for kept in [&inputs, &array, &blas, &scratch] {
        list.keep(kept);
    }
    Some(format!(
        "array {} B (scratch {} B), linked bottom level {} B (scratch {} B)",
        array_info.ResultDataMaxSizeInBytes,
        array_info.ScratchDataSizeInBytes,
        blas_info.ResultDataMaxSizeInBytes,
        blas_info.ScratchDataSizeInBytes
    ))
}

/// Geometry descriptions with their OMM linkage, as a build or a prebuild takes them: each
/// linked one an OMM triangle geometry pointing at its triangles and linkage held here (in
/// buffers that are not grown once pointed into).
pub(super) struct Linked {
    descs: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    _triangles: Vec<D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC>,
    _linkages: Vec<Linkage>,
}

impl Linked {
    /// `geometries` with each that `linkage` gives a linkage for linked.
    fn with(
        geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
        linkage: impl Fn(&D3D12_RAYTRACING_GEOMETRY_DESC) -> Option<Linkage>,
    ) -> Linked {
        let mut descs = geometries.to_vec();
        let mut triangles = Vec::with_capacity(geometries.len());
        let mut linkages = Vec::with_capacity(geometries.len());
        let mut which = Vec::with_capacity(geometries.len());
        for (g, d) in geometries.iter().enumerate() {
            if d.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                continue;
            }
            if let Some(l) = linkage(d) {
                // SAFETY: a triangle description.
                triangles.push(unsafe { d.Anonymous.Triangles });
                linkages.push(l);
                which.push(g);
            }
        }
        // (both are at their final length: the pointers below stay valid while `Linked` lives)
        for (k, &g) in which.iter().enumerate() {
            let omm = OmmTriangles {
                triangles: &raw const triangles[k],
                linkage: &raw const linkages[k],
            };
            let d = &mut descs[g];
            d.Type = D3D12_RAYTRACING_GEOMETRY_TYPE(GEOMETRY_TYPE_OMM_TRIANGLES);
            // SAFETY: the union is 48 bytes at byte 8 of the description; the OMM triangles'
            // description is its first 16.
            unsafe {
                d.Anonymous = std::mem::zeroed();
                std::ptr::write((&raw mut d.Anonymous).cast::<OmmTriangles>(), omm);
            }
        }
        Linked {
            descs,
            _triangles: triangles,
            _linkages: linkages,
        }
    }

    /// The descriptions as the D3D12 inputs take them.
    pub(super) fn descs(&self) -> &[D3D12_RAYTRACING_GEOMETRY_DESC] {
        &self.descs
    }
}

/// The triangles of a triangle description as a build counts them.
fn triangles(d: &D3D12_RAYTRACING_GEOMETRY_DESC) -> u32 {
    // SAFETY: a triangle description (the caller's).
    let t = unsafe { d.Anonymous.Triangles };
    if t.IndexFormat == DXGI_FORMAT_UNKNOWN {
        t.VertexCount / 3
    } else {
        t.IndexCount / 3
    }
}

impl Omm {
    /// A bottom level's `geometries` with each non-opaque triangle geometry linked to the
    /// special index buffer (every triangle `FULLY_UNKNOWN_OPAQUE`, no array): its candidates
    /// go to the shader as they do unlinked. A geometry with more triangles than the buffer
    /// holds stays as it is (counted).
    pub(super) fn link(&self, geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> Linked {
        Linked::with(geometries, |d| {
            if d.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 != 0 {
                return None;
            }
            if triangles(d) > self.capacity {
                C_TOO_LONG.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            C_LINKED.fetch_add(1, Ordering::Relaxed);
            Some(Linkage {
                index_buffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: self.special_gpu,
                    StrideInBytes: 4,
                },
                index_format: DXGI_FORMAT_R32_UINT,
                base_location: 0,
                array: 0,
            })
        })
    }
}

/// The linkage's counts since the last report, per frame.
#[cfg(feature = "diagnostics")]
pub(super) fn report(frames: f64) {
    let Some(omm) = on() else { return };
    let linked = C_LINKED.swap(0, Ordering::Relaxed) as f64 / frames;
    let too_long = C_TOO_LONG.swap(0, Ordering::Relaxed);
    tracing::debug!(
        "  host ray tracing: opacity micromaps (tier {}, ray-query flag {}): geometries linked (sizes and builds) per \
         frame {linked:.2}, left unlinked for length {too_long} (LARP_OMM_TRIANGLES)",
        crate::host::tier_text(omm.support.tier),
        omm.support.ray_query_flag(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_one_follows_the_curve() {
        // By vertex 0, the middle (flipped), by vertex 1, by vertex 2 (flipped).
        let t = 1.0 / 6.0;
        assert_eq!(index_of(t, t, 1), 0);
        assert_eq!(index_of(1.0 / 3.0, 1.0 / 3.0, 1), 1);
        assert_eq!(index_of(4.0 * t, t, 1), 2);
        assert_eq!(index_of(t, 4.0 * t, 1), 3);
    }

    #[test]
    fn level_zero_is_one_triangle() {
        assert_eq!(index_of(0.2, 0.3, 0), 0);
        assert_eq!(
            micro_triangles(0),
            vec![[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]
        );
    }

    #[test]
    fn indices_are_a_bijection() {
        for level in 0..=6 {
            let tris = micro_triangles(level);
            assert_eq!(tris.len(), 1 << (2 * level));
            // Every slot filled with a triangle of area 1 / (2 * 4^level), none twice.
            let mut seen = std::collections::HashSet::new();
            for t in &tris {
                let area = ((t[1][0] - t[0][0]) * (t[2][1] - t[0][1])
                    - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]))
                    .abs()
                    / 2.0;
                assert!(
                    (area - 0.5 / (1 << (2 * level)) as f32).abs() < 1e-6,
                    "level {level}"
                );
                let key: Vec<i64> = t
                    .iter()
                    .flatten()
                    .map(|c| (c * 4096.0).round() as i64)
                    .collect();
                assert!(seen.insert(key), "level {level}: a micro-triangle twice");
            }
        }
    }

    #[test]
    fn the_curve_is_hierarchical() {
        // A micro-triangle's index at level L + 1, shifted down two bits, is its parent's at L.
        for level in 0..6 {
            for (i, t) in micro_triangles(level + 1).iter().enumerate() {
                let c = [
                    (t[0][0] + t[1][0] + t[2][0]) / 3.0,
                    (t[0][1] + t[1][1] + t[2][1]) / 3.0,
                ];
                assert_eq!(
                    index_of(c[0], c[1], level) as usize,
                    i >> 2,
                    "level {}",
                    level + 1
                );
            }
        }
    }

    #[test]
    fn the_curve_is_connected() {
        // Consecutive micro-triangles touch: they share an edge, except at the step from the
        // sub-triangle by vertex 1 to the one by vertex 2 of every parent, where they share
        // the corner between them ((4^level - 1) / 3 such steps).
        for level in 1..=5 {
            let tris = micro_triangles(level);
            let mut corners_only = 0;
            for w in tris.windows(2) {
                let shared = w[0]
                    .iter()
                    .filter(|a| {
                        w[1].iter()
                            .any(|b| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6)
                    })
                    .count();
                assert!(shared >= 1, "level {level}");
                corners_only += usize::from(shared == 1);
            }
            assert_eq!(corners_only, ((1 << (2 * level)) - 1) / 3, "level {level}");
        }
    }

    #[test]
    fn packing_is_two_bits_low_first() {
        let s = [
            State::Opaque,
            State::Transparent,
            State::UnknownOpaque,
            State::UnknownTransparent,
            State::Opaque,
        ];
        assert_eq!(pack_4_state(&s), vec![0b10_11_00_01, 0b01]);
        assert_eq!(data_bytes(0, FORMAT_OC1_4_STATE), 1);
        assert_eq!(data_bytes(3, FORMAT_OC1_4_STATE), 16);
        assert_eq!(data_bytes(12, FORMAT_OC1_4_STATE), 1 << 22);
    }

    fn uniform(states: &[State]) -> Option<State> {
        let first = *states.first()?;
        states.iter().all(|s| *s == first).then_some(first)
    }

    #[test]
    fn special_indices() {
        assert_eq!(special_index(State::Transparent), 0xFFFF_FFFF);
        assert_eq!(special_index(State::UnknownOpaque), 0xFFFF_FFFC);
        assert_eq!(uniform(&[State::Opaque; 4]), Some(State::Opaque));
        assert_eq!(uniform(&[State::Opaque, State::Transparent]), None);
    }

    #[test]
    fn array_plan() {
        let mut plan = ArrayPlan::default();
        assert_eq!(plan.push_4_state(1, &[State::Opaque; 4]), 0);
        assert_eq!(plan.push_4_state(3, &[State::UnknownOpaque; 64]), 1);
        assert_eq!(plan.push_4_state(1, &[State::Transparent; 4]), 2);
        assert_eq!(plan.data.len(), 1 + 16 + 1);
        assert_eq!(
            plan.descs[1],
            MicromapDesc {
                byte_offset: 1,
                level_and_format: 3 | (2 << 16)
            }
        );
        assert_eq!(
            plan.histogram,
            vec![
                HistogramEntry {
                    count: 2,
                    level: 1,
                    format: 2
                },
                HistogramEntry {
                    count: 1,
                    level: 3,
                    format: 2
                }
            ]
        );
    }

    fn triangle(
        flags: D3D12_RAYTRACING_GEOMETRY_FLAGS,
        vertices: u32,
    ) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: flags,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    VertexCount: vertices,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: 0x1000,
                        StrideInBytes: 12,
                    },
                    ..Default::default()
                },
            },
        }
    }

    #[test]
    fn linkage_points_at_its_own_copies() {
        let g = [
            triangle(D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE, 3),
            triangle(D3D12_RAYTRACING_GEOMETRY_FLAG_NONE, 6),
        ];
        let linked = Linked::with(&g, |d| {
            (d.Flags.0 & 1 == 0).then_some(Linkage {
                index_format: DXGI_FORMAT_R32_UINT,
                ..Default::default()
            })
        });
        let d = linked.descs();
        assert_eq!(d[0].Type, D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES);
        assert_eq!(d[1].Type.0, GEOMETRY_TYPE_OMM_TRIANGLES);
        assert_eq!(d[1].Flags, D3D12_RAYTRACING_GEOMETRY_FLAG_NONE);
        // SAFETY: an OMM triangle description, as `Linked::with` wrote it.
        let omm = unsafe { std::ptr::read((&raw const d[1].Anonymous).cast::<OmmTriangles>()) };
        // SAFETY: pointers into `linked`, alive here.
        let (t, l) = unsafe { (*omm.triangles, *omm.linkage) };
        assert_eq!(t.VertexCount, 6);
        assert_eq!(t.VertexBuffer.StartAddress, 0x1000);
        assert_eq!(l.index_format, DXGI_FORMAT_R32_UINT);
        assert_eq!(triangles(&g[1]), 2);
    }
}
