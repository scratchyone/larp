//! PresentX planes composed into the window's back buffer.
//!
//! The HDR scene is selected as the base by `queue::base_plane`, including
//! when the title submits its SDR interface first. The remaining planes
//! are composed over the scene in their submission order.
//!
//! Source rectangles, destination placement and HDR linear-light composition
//! follow Darner's `compose.rs` (8758f2b32103ee0ffb894b66861fc922b7794788,
//! GPL-3.0-or-later). SDR interface colours are un-premultiplied before their
//! transfer function is decoded, then blended with the scene in linear light
//! for HDR10 and scRGB outputs. Each command-list slot owns its descriptors
//! and temporary targets until its GPU submission completes.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const CONSTANTS: u32 = 22;

const SOURCE: &str = r#"
Texture2D<float4> scene : register(t0);
Texture2D<float4> overlay : register(t1);
SamplerState stretch : register(s0);
cbuffer Params : register(b0) {
    float4 scene_source;
    float4 scene_place;
    float4 overlay_source;
    float4 overlay_place;
    uint has_overlay;
    uint scene_space;
    uint overlay_space;
    uint output_space;
    float exposure_mul;
    float paper_white_nits;
};
struct Corner {
    float4 at : SV_Position;
    float2 uv : TEXCOORD0;
};
Corner corner(uint i : SV_VertexID) {
    Corner c;
    c.uv = float2(float(i & 1), float(i >> 1)) * 2.0;
    c.at = float4(c.uv.x * 2.0 - 1.0, 1.0 - c.uv.y * 2.0, 0.0, 1.0);
    return c;
}
float4 sample_plane(Texture2D<float4> tex, float4 source, float4 place, float2 uv) {
    float2 position = (uv - place.xy) / (place.zw - place.xy);
    if (any(position < 0) || any(position > 1)) return 0;
    float2 sample_uv = lerp(source.xy, source.zw, position);
    if (any(source.xy != 0) || any(source.zw != 1)) {
        uint width, height;
        tex.GetDimensions(width, height);
        float2 half_texel = 0.5 / float2(width, height);
        sample_uv = clamp(sample_uv, source.xy + half_texel, source.zw - half_texel);
    }
    return tex.SampleLevel(stretch, sample_uv, 0);
}
// Keep NaNs from becoming black highlights. Float/scRGB values retain their
// finite range, including negative wide-gamut values and values above one.
float clean1(float value) {
    return (asuint(value) & 0x7fffffffu) > 0x7f800000u ? 1.0 : saturate(value);
}
float3 clean(float3 value) {
    return float3(clean1(value.r), clean1(value.g), clean1(value.b));
}
float finite1(float value) {
    uint bits = asuint(value) & 0x7fffffffu;
    if (bits > 0x7f800000u) return 1.0;
    if (bits == 0x7f800000u) return value < 0 ? -65504.0 : 65504.0;
    return value;
}
float3 finite_color(float3 value) {
    return float3(finite1(value.r), finite1(value.g), finite1(value.b));
}
float3 pq_to_linear(float3 pq) {
    float3 p = pow(clean(pq), 1.0 / 78.84375);
    float3 numerator = max(p - 0.8359375, 0.0);
    float3 denominator = max(18.8515625 - 18.6875 * p, 1e-6);
    return pow(numerator / denominator, 1.0 / 0.1593017578125) * 10000.0;
}
float3 linear_to_pq(float3 nits) {
    float3 p = pow(saturate(nits / 10000.0), 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);
}
static const float3x3 BT709_TO_BT2020 = {
    0.6274039, 0.3292830, 0.0433131,
    0.0690973, 0.9195404, 0.0113623,
    0.0163914, 0.0880133, 0.8955953,
};
static const float3x3 BT2020_TO_BT709 = {
     1.6604910, -0.5876411, -0.0728499,
    -0.1245505,  1.1328999, -0.0083494,
    -0.0181508, -0.1005789,  1.1187297,
};
// The working space is linear BT.709 with 1.0 = 80 nits, as in scRGB.
float3 decode_color(float3 value, uint space) {
    if (space == 12u) return mul(BT2020_TO_BT709, pq_to_linear(value)) / 80.0;
    if (space == 1u) return finite_color(value);
    return pow(clean(value), 2.2) * (paper_white_nits / 80.0);
}
float3 encode_color(float3 value) {
    if (output_space == 12u) return linear_to_pq(mul(BT709_TO_BT2020, value) * 80.0);
    if (output_space == 1u) return finite_color(value);
    return pow(saturate(value * (80.0 / paper_white_nits)), 1.0 / 2.2);
}
float4 texel(Corner c) : SV_Target {
    float4 s = sample_plane(scene, scene_source, scene_place, c.uv);
    float4 o = has_overlay != 0u
        ? sample_plane(overlay, overlay_source, overlay_place, c.uv) : 0;
    float alpha = clean1(o.a);
    if (output_space == 0u && scene_space == 0u && overlay_space == 0u) {
        // Preserve SDR's premultiplied display-space blend and exposure.
        if (exposure_mul != 1.0) {
            float3 scene_linear = pow(max(s.rgb, 0.0), 2.2) * exposure_mul;
            s.rgb = pow(clean(scene_linear), 1.0 / 2.2);
        }
        return float4(clean(o.rgb + s.rgb * (1.0 - alpha)), 1);
    }
    float3 background = decode_color(s.rgb, scene_space) * exposure_mul;
    // Decode straight colour, then apply coverage in linear light.
    float3 foreground = alpha > 0.0 ? decode_color(o.rgb / alpha, overlay_space) : 0;
    return float4(encode_color(foreground * alpha + background * (1.0 - alpha)), 1);
}
"#;

/// A plane's source rectangle in pixels and its destination in fractions of
/// the output. Missing rectangles select the whole texture or whole screen.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Placement {
    pub(crate) source: Option<[i32; 4]>,
    pub(crate) dest: Option<[f32; 4]>,
}

impl Placement {
    pub(crate) const WHOLE: Self = Self {
        source: None,
        dest: None,
    };

    pub(crate) fn is_whole(self, width: u64, height: u32) -> bool {
        self.uv(width, height) == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    }

    /// Keep a full-screen legacy 16:9 UI at its own aspect. An explicit
    /// destination from the title takes precedence.
    pub(crate) fn center_legacy_ui(self, surface: (u64, u32), size: (u32, u32)) -> Option<Self> {
        if self.dest.is_some_and(|dest| dest != [0.0, 0.0, 1.0, 1.0]) {
            return None;
        }
        let (source_width, source_height) =
            self.source.map_or(surface, |[left, top, right, bottom]| {
                ((right - left) as u64, (bottom - top) as u32)
            });
        let (width, height) = size;
        if source_height == 0
            || source_width * 9 != u64::from(source_height) * 16
            || width == 0
            || height == 0
        {
            return None;
        }
        let band = (u64::from(height) * 16 + 4) / 9;
        if band < u64::from(width) {
            let left = (u64::from(width) - band) / 2;
            return Some(Self {
                dest: Some([
                    left as f32 / width as f32,
                    0.0,
                    (left + band) as f32 / width as f32,
                    1.0,
                ]),
                ..self
            });
        }
        let band = (u64::from(width) * 9 + 8) / 16;
        if band >= u64::from(height) {
            return None;
        }
        let top = (u64::from(height) - band) / 2;
        Some(Self {
            dest: Some([
                0.0,
                top as f32 / height as f32,
                1.0,
                (top + band) as f32 / height as f32,
            ]),
            ..self
        })
    }

    fn uv(self, width: u64, height: u32) -> [f32; 8] {
        let source = self
            .source
            .map_or([0.0, 0.0, 1.0, 1.0], |[left, top, right, bottom]| {
                [
                    left as f32 / width as f32,
                    top as f32 / height as f32,
                    right as f32 / width as f32,
                    bottom as f32 / height as f32,
                ]
            });
        let dest = self.dest.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        [
            source[0], source[1], source[2], source[3], dest[0], dest[1], dest[2], dest[3],
        ]
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Plane<'a> {
    pub(crate) texture: &'a ID3D12Resource,
    pub(crate) format: DXGI_FORMAT,
    pub(crate) placement: Placement,
    pub(crate) color_space: Option<u32>,
}

impl Plane<'_> {
    fn color_space(self, output_space: u32) -> u32 {
        match self.color_space {
            Some(space @ (0 | 1 | 12)) => space,
            _ if output_space == 0 => 0,
            _ if self.format == DXGI_FORMAT_R10G10B10A2_UNORM => 12,
            _ if matches!(self.format.0, 10 | 26 | 67) => 1,
            _ => 0,
        }
    }
}

/// Live exposure offset in EV (`LARP_EXPOSURE`, -2.0 to +2.0, 0.0 = off), stored as f32 bits.
static EXPOSURE_EV: AtomicU32 = AtomicU32::new(0);

/// Sets the live exposure offset in EV (clamped to `-2.0..=2.0`, 0.0 = off).
pub fn ask_exposure(ev: f64) {
    let clamped = if ev.is_finite() {
        (ev as f32).clamp(-2.0, 2.0)
    } else {
        0.0
    };
    EXPOSURE_EV.store(clamped.to_bits(), Ordering::Relaxed);
}

/// Current exposure offset in EV.
pub fn exposure_ev() -> f32 {
    f32::from_bits(EXPOSURE_EV.load(Ordering::Relaxed))
}

/// Whether a non-zero exposure offset is currently active.
pub(crate) fn exposure_active() -> bool {
    exposure_ev().abs() > 1e-4
}

/// Status string for the F10 settings menu.
pub fn exposure_status() -> String {
    let ev = exposure_ev();
    if ev.abs() <= 1e-4 {
        String::new()
    } else {
        let sign_ev = format!("{ev:+.2}");
        let mul = format!("{:.2}", ev.exp2());
        larp_core::i18n::format("status.exposure_active", &[&sign_ev, &mul])
    }
}

/// Device-wide pipelines contain no per-frame descriptors or resources.
struct Pass {
    root: ID3D12RootSignature,
    made: Mutex<Vec<(i32, Option<ID3D12PipelineState>)>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| match Pass::new(device) {
        Ok(pass) => Some(pass),
        Err(error) => {
            tracing::warn!(%error, "present planes: could not create the compositor");
            None
        }
    })
    .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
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
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: CONSTANTS,
                    },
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
        // SAFETY: the signature description and serialized bytes remain live
        // throughout each call.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            crate::pipeline::samplers::know_desc(device, &sampler);
            let root = device.CreateRootSignature(0, bytes)?;
            Ok(Self {
                root,
                made: Mutex::default(),
            })
        }
    }

    fn pipeline(&self, device: &ID3D12Device, format: DXGI_FORMAT) -> Option<ID3D12PipelineState> {
        let mut made = self.made.lock().unwrap_or_else(|error| error.into_inner());
        if let Some((_, pipeline)) = made.iter().find(|entry| entry.0 == format.0) {
            return pipeline.clone();
        }
        let pipeline = match self.make(device, format) {
            Ok(pipeline) => Some(pipeline),
            Err(error) => {
                tracing::warn!(%error, format = format.0, "present planes: could not create the composite pipeline");
                None
            }
        };
        made.push((format.0, pipeline.clone()));
        pipeline
    }

    fn make(
        &self,
        device: &ID3D12Device,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::s;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1"))?;
        let ps = crate::host::compile(SOURCE, s!("texel"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blending = D3D12_BLEND_DESC::default();
        blending.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        let mut targets = [DXGI_FORMAT_UNKNOWN; 8];
        targets[0] = format;
        // SAFETY: the description points at live shaders and root signature.
        unsafe {
            device.CreateGraphicsPipelineState(&D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                VS: code(&vs),
                PS: code(&ps),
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
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            })
        }
    }
}

/// Owned by one presenter command-list slot. Reuse only after its previous
/// GPU submission completes; every draw within a submission gets distinct SRVs.
pub(crate) struct Composer {
    views: ID3D12DescriptorHeap,
    capacity: usize,
    step: u32,
    scratch: Vec<ID3D12Resource>,
    sources: Vec<ID3D12Resource>,
    size: [u32; 2],
}

impl Composer {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        Ok(Self {
            views: Self::views(device, 1)?,
            capacity: 1,
            // SAFETY: a live device and a defined heap type.
            step: unsafe {
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            },
            scratch: Vec::new(),
            sources: Vec::new(),
            size: [0, 0],
        })
    }

    fn views(device: &ID3D12Device, draws: usize) -> windows::core::Result<ID3D12DescriptorHeap> {
        let count = u32::try_from(draws)
            .ok()
            .and_then(|draws| draws.checked_mul(2))
            .ok_or_else(windows::core::Error::empty)?;
        // SAFETY: a new descriptor heap, owned by this command-list slot.
        unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: count,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
    }

    fn prepare(
        &mut self,
        device: &ID3D12Device,
        size: [u32; 2],
        overlays: usize,
    ) -> windows::core::Result<()> {
        let draws = overlays.max(1);
        if draws > self.capacity {
            self.views = Self::views(device, draws)?;
            self.capacity = draws;
        }
        if self.size != size {
            self.scratch.clear();
            self.size = size;
        }
        // Two-plane presents draw directly. Extra overlays use at most two
        // floating-point targets, alternating without sampling the destination.
        let targets = overlays.saturating_sub(1).min(2);
        while self.scratch.len() < targets {
            let mut texture = None;
            // SAFETY: a fresh single-sample render target of the output size.
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(size[0]),
                        Height: size[1],
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    None,
                    &mut texture,
                )?;
            }
            self.scratch
                .push(texture.ok_or_else(windows::core::Error::empty)?);
        }
        Ok(())
    }

    /// Compose readable source planes into `back`, already in render-target
    /// state. The slot retains its sources until its next completed reuse.
    /// A failed allocation or pipeline returns false before recording any draw.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        size: [u32; 2],
        format: DXGI_FORMAT,
        output_color_space: DXGI_COLOR_SPACE_TYPE,
        base: Plane<'_>,
        overlays: &[Plane<'_>],
    ) -> bool {
        if size.contains(&0) || !matches!(output_color_space.0, 0 | 1 | 12) {
            return false;
        }
        let Some(pass) = pass(&host.device) else {
            return false;
        };
        let Some(pipeline) = pass.pipeline(&host.device, format) else {
            return false;
        };
        let intermediate_pipeline = if overlays.len() > 1 {
            let Some(pipeline) = pass.pipeline(&host.device, DXGI_FORMAT_R16G16B16A16_FLOAT) else {
                return false;
            };
            Some(pipeline)
        } else {
            None
        };
        if let Err(error) = self.prepare(&host.device, size, overlays.len()) {
            tracing::warn!(%error, "present planes: could not allocate composition resources");
            return false;
        }
        self.sources.clear();
        self.sources.push(base.texture.clone());
        self.sources
            .extend(overlays.iter().map(|plane| plane.texture.clone()));
        let output_space = output_color_space.0 as u32;
        let intermediate_space = u32::from(output_space != 0);
        let draws = overlays.len().max(1);
        for draw in 0..draws {
            let final_draw = draw + 1 == draws;
            let source = if draw == 0 {
                base
            } else {
                Plane {
                    texture: &self.scratch[(draw - 1) % 2],
                    format: DXGI_FORMAT_R16G16B16A16_FLOAT,
                    placement: Placement::WHOLE,
                    color_space: Some(intermediate_space),
                }
            };
            let target = if final_draw {
                back
            } else {
                &self.scratch[draw % 2]
            };
            let target_pipeline = if final_draw {
                &pipeline
            } else {
                intermediate_pipeline.as_ref().unwrap()
            };
            // SAFETY: intermediate targets rest in shader-resource state;
            // the caller owns the back buffer's transitions.
            unsafe {
                if !final_draw {
                    list.ResourceBarrier(&[crate::host::transition(
                        target,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                    )]);
                }
            }
            self.draw(
                host,
                list,
                pass,
                target_pipeline,
                draw,
                target,
                size,
                if final_draw {
                    output_space
                } else {
                    intermediate_space
                },
                source,
                overlays.get(draw).copied(),
                if draw == 0 { exposure_ev().exp2() } else { 1.0 },
                final_draw,
            );
            // SAFETY: this draw has finished writing the intermediate target;
            // the next draw samples it, or it remains ready for the next frame.
            unsafe {
                if !final_draw {
                    list.ResourceBarrier(&[crate::host::transition(
                        target,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    )]);
                }
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &self,
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        pass: &Pass,
        pipeline: &ID3D12PipelineState,
        draw: usize,
        back: &ID3D12Resource,
        size: [u32; 2],
        output_space: u32,
        base: Plane<'_>,
        overlay: Option<Plane<'_>>,
        exposure: f32,
        final_draw: bool,
    ) {
        let mut constants = [0u32; CONSTANTS as usize];
        // SAFETY: this slot owns its heap and these sources remain live until
        // the caller's submission completes.
        unsafe {
            let start = self.views.GetCPUDescriptorHandleForHeapStart();
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: self.views.GetGPUDescriptorHandleForHeapStart().ptr
                    + (draw * 2) as u64 * u64::from(self.step),
            };
            for (index, plane) in [Some(base), overlay].into_iter().enumerate() {
                let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: start.ptr + (draw * 2 + index) * self.step as usize,
                };
                let (texture, format) = plane.map_or((None, DXGI_FORMAT_R8G8B8A8_UNORM), |plane| {
                    (Some(plane.texture), plane.format)
                });
                let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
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
                host.device
                    .CreateShaderResourceView(texture, Some(&view), cpu);
                crate::shows::wrote(cpu, texture, "as a pass's view of a plane");
                if let Some(plane) = plane {
                    let desc = plane.texture.GetDesc();
                    let mut placement = plane.placement;
                    if index == 1
                        && !crate::hud_layout::active()
                        && larp_core::NATIVE_OUTPUT.get() == Some(&(size[0], size[1]))
                    {
                        placement = placement
                            .center_legacy_ui((desc.Width, desc.Height), (size[0], size[1]))
                            .unwrap_or(placement);
                    }
                    for (offset, value) in placement
                        .uv(desc.Width, desc.Height)
                        .into_iter()
                        .enumerate()
                    {
                        constants[index * 8 + offset] = value.to_bits();
                    }
                }
            }
            constants[16] = u32::from(overlay.is_some());
            constants[17] = base.color_space(output_space);
            constants[18] = overlay.map_or(0, |plane| plane.color_space(output_space));
            constants[19] = output_space;
            constants[20] = exposure.to_bits();
            constants[21] = crate::hdr::paper_white().to_bits();
            let target = host.rtv(0, Some(back), None);
            let window_viewport = final_draw.then(|| aspect_viewport(size)).flatten();
            if window_viewport.is_some() {
                list.ClearRenderTargetView(target, &[0.0, 0.0, 0.0, 1.0], None);
            }
            list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            list.SetGraphicsRootSignature(&pass.root);
            list.SetPipelineState(pipeline);
            list.SetGraphicsRootDescriptorTable(0, gpu);
            list.SetGraphicsRoot32BitConstants(1, CONSTANTS, constants.as_ptr().cast(), 0);
            list.OMSetRenderTargets(1, Some(&target), false, None);
            list.RSSetViewports(&[window_viewport.unwrap_or(D3D12_VIEWPORT {
                Width: size[0] as f32,
                Height: size[1] as f32,
                MaxDepth: 1.0,
                ..Default::default()
            })]);
            list.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: size[0] as i32,
                bottom: size[1] as i32,
            }]);
            list.IASetPrimitiveTopology(
                windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            );
            list.DrawInstanced(3, 1, 0, 0);
        }
    }
}

/// A legal float-sampled view of a present plane. sRGB resources are read
/// as UNORM because their declared PresentX colour space controls decoding.
pub(crate) fn view(desc: &D3D12_RESOURCE_DESC) -> Option<DXGI_FORMAT> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc
            .Flags
            .contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
    {
        return None;
    }
    match desc.Format.0 {
        9 => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
        23 => Some(DXGI_FORMAT_R10G10B10A2_UNORM),
        27 | 29 => Some(DXGI_FORMAT_R8G8B8A8_UNORM),
        90 | 91 => Some(DXGI_FORMAT_B8G8R8A8_UNORM),
        92 | 93 => Some(DXGI_FORMAT_B8G8R8X8_UNORM),
        10 | 11 | 13 | 24 | 26 | 28 | 31 | 67 | 87 | 88 => Some(desc.Format),
        _ => None,
    }
}

/// Aspect-preserving viewport inside the swap chain when its client window
/// has another aspect. The existing LARP_STRETCH setting bypasses this.
fn aspect_viewport_for(buf: [u32; 2], win: [u32; 2]) -> Option<D3D12_VIEWPORT> {
    if buf[0] == 0 || buf[1] == 0 || win[0] == 0 || win[1] == 0 {
        return None;
    }
    let buf_ar = buf[0] as f32 / buf[1] as f32;
    let win_ar = win[0] as f32 / win[1] as f32;
    if (win_ar - buf_ar).abs() / buf_ar < 0.01 {
        return None;
    }
    let (bw, bh) = (buf[0] as f32, buf[1] as f32);
    let (x, y, w, h) = if win_ar < buf_ar {
        // Taller monitor (e.g. 1920x1200 16:10): letterbox top & bottom.
        let h = bh * (win_ar / buf_ar);
        (0.0, (bh - h) * 0.5, bw, h)
    } else {
        // Wider monitor (e.g. 3440x1440 21:9, 5120x1440 32:9): pillarbox left & right.
        let w = bw * (buf_ar / win_ar);
        ((bw - w) * 0.5, 0.0, w, bh)
    };
    Some(D3D12_VIEWPORT {
        TopLeftX: x,
        TopLeftY: y,
        Width: w,
        Height: h,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    })
}

pub(crate) fn aspect_viewport(buf: [u32; 2]) -> Option<D3D12_VIEWPORT> {
    static STRETCH: OnceLock<bool> = OnceLock::new();
    if *STRETCH.get_or_init(|| std::env::var("LARP_STRETCH").is_ok_and(|v| v.trim() == "1")) {
        return None;
    }
    let win = crate::host::shown_client_size()?;
    aspect_viewport_for(buf, win)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn present_compositor_shaders_compile() {
        use windows::core::s;
        crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1"))
            .expect("present compositor vertex shader");
        crate::host::compile(SOURCE, s!("texel"), s!("ps_5_1"))
            .expect("present compositor pixel shader");
    }

    #[test]
    fn aspect_viewport_matches_16_9_and_letterboxes_16_10_and_21_9() {
        assert!(aspect_viewport_for([3840, 2160], [1920, 1080]).is_none());
        assert!(aspect_viewport_for([3840, 2160], [2560, 1440]).is_none());
        // 1920x1200 (16:10): letterboxed vertically so displayed image is 1920x1080
        let vp = aspect_viewport_for([3840, 2160], [1920, 1200]).unwrap();
        assert_eq!(vp.TopLeftX, 0.0);
        assert!((vp.Height - 1944.0).abs() < 0.5);
        assert!((vp.TopLeftY - 108.0).abs() < 0.5);
        // 3440x1440 (21:9): pillarboxed horizontally so displayed image is 2560x1440
        let uw = aspect_viewport_for([3840, 2160], [3440, 1440]).unwrap();
        assert_eq!(uw.TopLeftY, 0.0);
        assert!((uw.Width - 2857.67).abs() < 1.0);
    }
}
