//! Compute pass that converts the title's G-buffer targets into the linear guides
//! expected by DLSS Ray Reconstruction (`NVSDK_NGX_Feature_SuperSamplingDenoising`):
//! - Diffuse albedo (`RGBA16F`, linearized via sRGB SRV when the backing is typeless)
//! - Specular albedo (`RGBA16F`, integrated with `EnvBRDFApprox2` from F0 and N·V)
//! - Normals + packed roughness (`RGBA16F`, `oct24` decoded + normalized, `1 - gloss`)
//! - Optional hit distance (`R16F`, resampled from the title's reflection hit distance:
//!   full-res `abs(.x)` of `TemporalResolve2_Opaque`'s `t[s1+16]` with a `10000` miss
//!   sentinel, or half-res `.x` of `SpatialFilter_Std`'s `t[s1+16]` with `< 0` misses;
//!   misses, non-finite values and sky/unwritten G-buffer pixels without a ray hit become
//!   `FP16_MAX = 65504.0` per NVIDIA DLSS-RR Integration Guide §3.4.9)
//! - Non-finite guide values are replaced (albedo and specular by 0, normals by +Z)

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{Map, Normals, Roughness, Specular};
use crate::barriers::{Texture, record_textures, rr_guide_around};
use crate::host::HostList;

pub(super) const NOV: f32 = 0.5;
pub(super) const UNWRITTEN: f32 = 0.5;
/// `hit` constant: no hit distance bound.
pub(super) const HIT_NONE: u32 = 0;
/// `hit` constant: half-res `.x`, negative on ray misses.
pub(super) const HIT_SIGNED: u32 = 1;
/// `hit` constant: full-res `abs(.x)`, `10000` (or more) on ray misses.
pub(super) const HIT_ABS: u32 = 2;
/// The conversion's card zone (F11 profile, `LARP_CARD_TIMES`): a row of its
/// own under the upscaler's category, where it was before inside the stretch
/// of whichever title draw or dispatch the list recorded last.
pub(crate) const CARD_NAME: &str = "layer: DLSS-RR guide conversion";
const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
const HIT_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16_FLOAT;
const GROUP: u32 = 8;
const DESCRIPTORS_PER_PASS: u32 = 9;
const RING_SLOTS: u32 = 32;
const VIEWS: u32 = RING_SLOTS * DESCRIPTORS_PER_PASS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kinds {
    pub oct24: bool,
    pub rough_channel: u32,
    pub gloss: bool,
    pub specular: u32,
}

impl Kinds {
    pub(super) fn of(map: &Map) -> Kinds {
        Kinds {
            oct24: map.normals_kind == Normals::Oct24,
            rough_channel: if map.roughness == Roughness::Packed {
                3
            } else {
                0
            },
            gloss: matches!(map.roughness, Roughness::Gloss(_)),
            specular: match map.specular_kind {
                Specular::Albedo => 0,
                Specular::F0 => 1,
                Specular::F0Squared => 2,
            },
        }
    }

    fn defines(&self) -> String {
        format!(
            "#define OCT24 {}\n#define ROUGH_CHANNEL {}\n#define GLOSS {}\n#define SPECULAR {}\n#define UNWRITTEN {:?}\n#define HIT_ABS {HIT_ABS}\n",
            u32::from(self.oct24),
            self.rough_channel,
            u32::from(self.gloss),
            self.specular,
            UNWRITTEN
        )
    }
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=16, b0), DescriptorTable(SRV(t0, numDescriptors=5), UAV(u0, numDescriptors=4))"
cbuffer Constants : register(b0) {
    uint width;
    uint height;
    float nov;
    uint camera;
    float3 right;
    float scale_x;
    float3 up;
    float scale_y;
    float3 back;
    uint hit;
};
Texture2D<float4> albedo_in : register(t0);
Texture2D<float4> normals_in : register(t1);
Texture2D<float4> rough_in : register(t2);
Texture2D<float4> specular_in : register(t3);
Texture2D<float> hit_in : register(t4);
RWTexture2D<float4> albedo_out : register(u0);
RWTexture2D<float4> specular_out : register(u1);
RWTexture2D<float4> normals_out : register(u2);
RWTexture2D<float> hit_out : register(u3);

float3 oct24(float3 gba) {
    uint3 b = (uint3)round(saturate(gba) * 255.0);
    uint p = b.x | (b.y << 8) | (b.z << 16);
    float2 e = float2((float)(p & 0xfff), (float)((p >> 12) & 0xfff)) / 2047.5 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x -= n.x >= 0.0 ? t : -t;
    n.y -= n.y >= 0.0 ? t : -t;
    return n;
}

float3 EnvBRDFApprox2(float3 SpecularColor, float alpha, float NoV) {
    NoV = abs(NoV);
    float4 X;
    X.x = 1.f;
    X.y = NoV;
    X.z = NoV * NoV;
    X.w = NoV * X.z;
    float4 Y;
    Y.x = 1.f;
    Y.y = alpha;
    Y.z = alpha * alpha;
    Y.w = alpha * Y.z;
    float2x2 M1 = float2x2(0.99044f, -1.28514f, 1.29678f, -0.755907f);
    float3x3 M2 = float3x3(1.f, 2.92338f, 59.4188f, 20.3225f, -27.0302f, 222.592f, 121.563f, 626.13f, 316.627f);
    float2x2 M3 = float2x2(0.0365463f, 3.32707f, 9.0632f, -9.04756f);
    float3x3 M4 = float3x3(1.f, 3.59685f, -1.36772f, 9.04401f, -16.3174f, 9.22949f, 5.56589f, 19.7886f, -20.2123f);
    float bias = dot(mul(M1, X.xy), Y.xy) * rcp(dot(mul(M2, X.xyw), Y.xyw));
    float scale = dot(mul(M3, X.xy), Y.xy) * rcp(dot(mul(M4, X.xzw), Y.xyw));
    bias *= saturate(SpecularColor.g * 50);
    return mad(SpecularColor, max(0, scale), max(0, bias));
}

bool finite(float x) {
    return (asuint(x) & 0x7f800000) != 0x7f800000;
}

bool finite3(float3 v) {
    return finite(v.x) && finite(v.y) && finite(v.z);
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) {
        return;
    }
    float hit_distance = 0.0;
    if (hit != 0) {
        uint2 hit_size;
        hit_in.GetDimensions(hit_size.x, hit_size.y);
        float raw = hit_in[min(id.xy * hit_size / uint2(width, height), hit_size - 1)];
        bool miss = !finite(raw) || (hit == HIT_ABS ? abs(raw) >= 9999.0 : raw < 0.0);
        hit_distance = miss ? 65504.0 : min(abs(raw), 65504.0);
    }
    float4 normal_texel = normals_in[id.xy];
    float3 albedo = albedo_in[id.xy].rgb;
    float3 specular = specular_in[id.xy].rgb;
    albedo = finite3(albedo) ? albedo : 0.0;
    specular = finite3(specular) ? specular : 0.0;
    if (!any(normal_texel.rgb) && !any(albedo) && !any(specular)) {
        albedo_out[id.xy] = float4(UNWRITTEN, UNWRITTEN, UNWRITTEN, 1.0);
        specular_out[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        normals_out[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        hit_out[id.xy] = (hit != 0 && hit_distance > 0.0) ? hit_distance : 65504.0;
        return;
    }
    hit_out[id.xy] = hit_distance;
#if OCT24
    float3 n = oct24(normal_texel.gba);
#else
    float3 n = normal_texel.rgb;
#endif
    float length_squared = dot(n, n);
    n = finite(length_squared) && length_squared > 1e-12 ? n * rsqrt(length_squared) : float3(0.0, 0.0, 1.0);
    float roughness = saturate(rough_in[id.xy][ROUGH_CHANNEL]);
#if GLOSS
    roughness = 1.0 - roughness;
#endif
#if SPECULAR == 2
    float3 x2 = specular * specular;
    specular = x2 * (2.0 - x2);
#endif
    float n_dot_v = nov;
    if (camera != 0) {
        float2 ndc = float2(((float)id.x + 0.5) / width * 2.0 - 1.0, 1.0 - ((float)id.y + 0.5) / height * 2.0);
        float3 ray = normalize(ndc.x / scale_x * right + ndc.y / scale_y * up - back);
        n_dot_v = saturate(dot(n, -ray));
    }
#if SPECULAR != 0
    specular = EnvBRDFApprox2(specular, roughness * roughness, n_dot_v);
#endif
    specular = finite3(specular) ? max(specular, 0.0) : 0.0;
    albedo_out[id.xy] = float4(albedo, 1.0);
    specular_out[id.xy] = float4(specular, 1.0);
    normals_out[id.xy] = float4(n, roughness);
}
"#;

struct Made {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
}

unsafe impl Send for Made {}
unsafe impl Sync for Made {}

impl Made {
    fn new(device: &ID3D12Device, kinds: Kinds) -> Result<Made, String> {
        let source = format!("{}{SOURCE}", kinds.defines());
        let code = crate::host::compile(
            &source,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .map_err(|e| format!("HLSL compile: {e}"))?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: valid compiled DXBC blob containing `[RootSignature(RS)]`.
        unsafe {
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, &code)
                .map_err(|e| format!("CreateRootSignature: {e}"))?;
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .map_err(|e| format!("CreateComputePipelineState: {e}"))?;
            let views: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("CreateDescriptorHeap: {e}"))?;
            let cpu = views.GetCPUDescriptorHandleForHeapStart().ptr;
            let gpu = views.GetGPUDescriptorHandleForHeapStart().ptr;
            let step = device.GetDescriptorHandleIncrementSize(kind);
            Ok(Made {
                root,
                pso,
                views,
                cpu,
                gpu,
                step,
                next: AtomicU32::new(0),
            })
        }
    }
}

fn made(device: &ID3D12Device, kinds: Kinds) -> Result<&'static Made, String> {
    static MADE: OnceLock<Result<(Kinds, Made), String>> = OnceLock::new();
    let entry = MADE.get_or_init(|| {
        let res = Made::new(device, kinds).map(|m| (kinds, m));
        match &res {
            Ok(_) => tracing::info!(
                ?kinds,
                ring_slots = RING_SLOTS,
                "Ray Reconstruction: G-buffer conversion pass ready"
            ),
            Err(why) => tracing::warn!("Ray Reconstruction: conversion pass failed: {why}"),
        }
        res
    });
    match entry {
        Ok((k, m)) if *k == kinds => Ok(m),
        Ok((k, _)) => Err(format!("compiled for {k:?}, asked for {kinds:?}")),
        Err(why) => Err(why.clone()),
    }
}

pub(super) struct Input<'a> {
    pub texture: &'a ID3D12Resource,
    pub view_format: u32,
}

pub(super) fn view_format(input: &Input<'_>) -> DXGI_FORMAT {
    // SAFETY: live D3D12 resource.
    let own = unsafe { input.texture.GetDesc() }.Format;
    if super::typeless(own.0 as u32) {
        DXGI_FORMAT(input.view_format as i32)
    } else {
        own
    }
}

struct Targets {
    size: [u32; 2],
    textures: [ID3D12Resource; 4],
    first_use: bool,
}

unsafe impl Send for Targets {}
static TARGETS: Mutex<Option<Targets>> = Mutex::new(None);

fn create_texture(
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: committed texture starts in `D3D12_RESOURCE_STATE_COMMON` (`LAYOUT_COMMON`),
    // matching D3D12 Enhanced Barriers initial layout rules.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(size[0]),
                Height: size[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut texture,
        )?;
    }
    let texture =
        texture.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?;
    crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, &texture);
    crate::residency::set_resource(device, &texture, crate::residency::Priority::Critical);
    Ok(texture)
}

fn targets(device: &ID3D12Device, size: [u32; 2]) -> Result<([ID3D12Resource; 4], bool), String> {
    let mut guard = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = guard.as_mut()
        && t.size == size
    {
        let first = std::mem::replace(&mut t.first_use, false);
        return Ok((t.textures.clone(), first));
    }
    let made = (|| -> windows::core::Result<[ID3D12Resource; 4]> {
        Ok([
            create_texture(device, size, FORMAT)?,
            create_texture(device, size, FORMAT)?,
            create_texture(device, size, FORMAT)?,
            create_texture(device, size, HIT_FORMAT)?,
        ])
    })()
    .map_err(|e| {
        format!(
            "failed creating {}x{} RR guide textures: {e}",
            size[0], size[1]
        )
    })?;
    tracing::info!(
        ?size,
        "Ray Reconstruction: created 3x RGBA16F + R16F guide textures"
    );
    *guard = Some(Targets {
        size,
        textures: made.clone(),
        first_use: false,
    });
    Ok((made, true))
}

fn write_views(
    device: &ID3D12Device,
    pass: &Made,
    inputs: &[Input<'_>; 4],
    hit: Option<&ID3D12Resource>,
    outputs: &[ID3D12Resource; 4],
) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    let srv = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    let slot = (pass.next.fetch_add(1, Relaxed) % RING_SLOTS) * DESCRIPTORS_PER_PASS;
    let step = pass.step as usize;
    let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: pass.cpu + (slot as usize + i) * step,
    };
    // SAFETY: writes live descriptors into this pass's private ring-buffered shader-visible heap.
    unsafe {
        for (i, input) in inputs.iter().enumerate() {
            device.CreateShaderResourceView(input.texture, Some(&srv(view_format(input))), at(i));
        }
        let hit_format = hit.map_or(DXGI_FORMAT_R32_FLOAT, |h| h.GetDesc().Format);
        device.CreateShaderResourceView(hit, Some(&srv(hit_format)), at(4));
        for (i, output) in outputs.iter().enumerate() {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: if i == 3 { HIT_FORMAT } else { FORMAT },
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV::default(),
                },
            };
            device.CreateUnorderedAccessView(output, None, Some(&desc), at(5 + i));
        }
    }
    D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: pass.gpu + u64::from(slot) * u64::from(pass.step),
    }
}

fn constants(render: [u32; 2], view: Option<super::View>, hit: u32) -> [u32; 16] {
    let camera = view.filter(|v| v.scale[0] > 0.0 && v.scale[1] > 0.0);
    let mut words = [
        render[0],
        render[1],
        NOV.to_bits(),
        u32::from(camera.is_some()),
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        hit,
    ];
    if let Some(v) = camera {
        for (row, axis) in v.view_to_world.iter().take(3).enumerate() {
            words[4 + row * 4..7 + row * 4]
                .copy_from_slice(&[axis[0], axis[1], axis[2]].map(f32::to_bits));
        }
        (words[7], words[11]) = (v.scale[0].to_bits(), v.scale[1].to_bits());
    }
    words
}

fn barriers_for(outputs: &[ID3D12Resource; 4], first_use: bool) -> ([Texture; 4], [Texture; 4]) {
    let pairs: [[Texture; 2]; 4] = std::array::from_fn(|i| rr_guide_around(&outputs[i], first_use));
    let to_uav = std::array::from_fn(|i| pairs[i][0]);
    let to_srv = std::array::from_fn(|i| pairs[i][1]);
    (to_uav, to_srv)
}

pub(super) fn record(
    list: &HostList,
    render: [u32; 2],
    kinds: Kinds,
    inputs: &[Input<'_>; 4],
    hit: Option<(&ID3D12Resource, u32)>,
    view: Option<super::View>,
) -> Result<[ID3D12Resource; 4], String> {
    let Some(host) = crate::host::host() else {
        return Err("host device unavailable".to_owned());
    };
    let made = made(&host.device, kinds)?;
    let (outputs, first_use) = targets(&host.device, render)?;
    let gpu_table = write_views(&host.device, made, inputs, hit.map(|(t, _)| t), &outputs);
    let words = constants(render, view, hit.map_or(HIT_NONE, |(_, kind)| kind));
    for tex in &outputs {
        list.keep(tex);
    }

    let (to_uav, to_srv) = barriers_for(&outputs, first_use);
    crate::cardzones::own(list, CARD_NAME);
    record_textures(&list.list, &to_uav);
    // SAFETY: open command list, persistent ring-buffered shader-visible heap & compiled root signature/PSO.
    unsafe {
        list.list.SetDescriptorHeaps(&[Some(made.views.clone())]);
        list.list.SetComputeRootSignature(&made.root);
        list.list.SetPipelineState(&made.pso);
        list.list
            .SetComputeRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, gpu_table);
        list.list
            .Dispatch(render[0].div_ceil(GROUP), render[1].div_ceil(GROUP), 1);
    }
    list.note_gpu_work();
    record_textures(&list.list, &to_srv);
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_and_defines_match_built_in_map() {
        let map = Map::parse(super::super::BUILT_IN).unwrap();
        let kinds = Kinds::of(&map);
        assert_eq!(
            kinds,
            Kinds {
                oct24: true,
                rough_channel: 0,
                gloss: true,
                specular: 2
            }
        );
        let defs = kinds.defines();
        assert!(defs.contains("#define OCT24 1"));
        assert!(defs.contains("#define GLOSS 1"));
        assert!(defs.contains("#define SPECULAR 2"));
    }

    #[test]
    fn constants_pack_camera_axes_and_hit_flag() {
        let words = constants([2048, 1152], None, HIT_SIGNED);
        assert_eq!(
            (words[0], words[1], words[3], words[15]),
            (2048, 1152, 0, 1)
        );
        assert_eq!(constants([2048, 1152], None, HIT_ABS)[15], 2);
        let view = super::super::View {
            world_to_view: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            view_to_world: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            position: [0.0; 3],
            scale: [1.5, 2.5],
        };
        let words = constants([2048, 1152], Some(view), HIT_NONE);
        assert_eq!((words[3], words[15]), (1, 0));
        assert_eq!(f32::from_bits(words[7]), 1.5);
        assert_eq!(f32::from_bits(words[11]), 2.5);
    }

    /// The title's own unpack (`shaders/replace/17829ac71aab4e8d.compute.hlsl`,
    /// `002e93a6cc2aa355.compute.hlsl`): `4095u & p` is X, `(p >> 12u) & 4095u` is Y.
    #[test]
    fn oct24_extracts_x_from_low_12_bits_and_y_from_high_12_bits() {
        assert!(SOURCE.contains("float2((float)(p & 0xfff), (float)((p >> 12) & 0xfff))"));
        let decode = |gba: [u8; 3]| -> [f32; 3] {
            let p = u32::from(gba[0]) | (u32::from(gba[1]) << 8) | (u32::from(gba[2]) << 16);
            let ex = (p & 0xfff) as f32 / 2047.5 - 1.0;
            let ey = ((p >> 12) & 0xfff) as f32 / 2047.5 - 1.0;
            let mut n = [ex, ey, 1.0 - ex.abs() - ey.abs()];
            let t = (-n[2]).clamp(0.0, 1.0);
            n[0] -= if n[0] >= 0.0 { t } else { -t };
            n[1] -= if n[1] >= 0.0 { t } else { -t };
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            [n[0] / len, n[1] / len, n[2] / len]
        };
        let p = 3071u32 | (1024u32 << 12);
        let n = decode([
            (p & 0xff) as u8,
            ((p >> 8) & 0xff) as u8,
            ((p >> 16) & 0xff) as u8,
        ]);
        assert!(n[0] > 0.4 && n[1] < -0.4 && n[2] < 0.1, "{n:?}");
    }

    #[test]
    fn hit_kinds_and_sanitizing_are_in_the_shader() {
        let map = Map::parse(super::super::BUILT_IN).unwrap();
        assert!(
            Kinds::of(&map)
                .defines()
                .contains(&format!("#define HIT_ABS {HIT_ABS}"))
        );
        assert_ne!(HIT_SIGNED, HIT_ABS);
        assert_eq!(HIT_NONE, 0);
        assert!(SOURCE.contains("(hit == HIT_ABS ? abs(raw) >= 9999.0 : raw < 0.0)"));
        assert!(SOURCE.contains("specular = finite3(specular) ? max(specular, 0.0) : 0.0;"));
    }

    /// The conversion is timed under its own name, counted with the
    /// upscaler, and never folded into the RR evaluation's row.
    #[test]
    fn conversion_has_its_own_card_name_in_the_upscaler_category() {
        use crate::gpuprof::report::Category;
        assert_eq!(Category::of(None, CARD_NAME), Category::Upscale);
        assert_ne!(CARD_NAME, "layer: upscaler (DLSS-RR)");
        assert_ne!(CARD_NAME, crate::dlss::CARD_UPSCALING);
        assert_ne!(CARD_NAME, crate::cardzones::AFTER_UPSCALER);
    }

    #[test]
    fn convert_hlsl_compiles_for_default_kinds() {
        let map = Map::parse(super::super::BUILT_IN).unwrap();
        let source = format!("{}{SOURCE}", Kinds::of(&map).defines());
        let code = crate::host::compile(
            &source,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .expect("RR convert HLSL must compile under FXC cs_5_1");
        assert!(!code.is_empty());
    }
}
