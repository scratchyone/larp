//! The title's interface as DLSS-G's `UIColorAndAlpha` asks for it, made
//! from what `crate::hudless` keeps with HDR10 output: the frame as shown,
//! the frame without the interface, and the interface composite replayed
//! over black and over white.
//!
//! The composite blends the interface over the linear scene as
//! `out = colour + (1 - alpha) * under`, so the replay over white less the
//! replay over black is `1 - alpha`, whatever the composite does to the
//! colour (its conversion and dither are in both). DLSS-G wants
//! `final = ui.rgb + (1 - ui.a) * hudless` in the back buffer's own
//! encoding: with `alpha` from the replays, `ui.rgb` is
//! `final - (1 - alpha) * hudless` there, which holds exactly for the frame
//! as shown and is zero where there is no interface (the two pictures
//! match there). Given both, DLSS-G interpolates the scene alone and puts
//! the interface back over the frames it generates (user interface
//! recomposition), instead of moving the interface with the scene.
//!
//! One compute pass on the present's list, with a root signature, pipeline
//! and shader-visible heap of its own; the shader is compiled by
//! `D3DCompile` at the first use (`crate::host::compile`, cs_5_1).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// t0 the frame as shown, t1 the frame without the interface, t2 and t3
/// the composite over black and over white; u0 the interface.
const SOURCE: &str = r"
Texture2D<float4> Shown : register(t0);
Texture2D<float4> Bare : register(t1);
Texture2D<float4> OverBlack : register(t2);
Texture2D<float4> OverWhite : register(t3);
RWTexture2D<float4> Interface : register(u0);
cbuffer Size : register(b0) { uint2 size; };

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= size)) {
        return;
    }
    float3 under = OverWhite[id.xy].rgb - OverBlack[id.xy].rgb;
    float alpha = saturate(1.0 - (under.r + under.g + under.b) / 3.0);
    if (alpha < 1.0 / 256.0) {
        Interface[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    float3 shown = Shown[id.xy].rgb;
    float3 bare = Bare[id.xy].rgb;
    Interface[id.xy] = float4(max(shown - (1.0 - alpha) * bare, 0.0), alpha);
}
";

/// The format of the interface picture: alpha with the precision DLSS-G
/// asks for (no 2-bit alpha), colour that holds what PQ encodes.
pub(crate) const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;

/// Descriptors in a table: four views, then the output.
const TABLE: u32 = 5;
/// Tables in our heap, used as a ring: each lasts until its list has run.
const TABLES: u32 = 32;

struct Shared {
    views: ID3D12DescriptorHeap,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

fn shared(device: &ID3D12Device) -> Result<&'static Shared, String> {
    static SHARED: OnceLock<Result<Shared, String>> = OnceLock::new();
    SHARED
        .get_or_init(|| {
            let made = Shared::new(device);
            if let Err(e) = &made {
                tracing::warn!(
                    error = %e,
                    "frame generation: the interface's colour and alpha cannot be made; DLSS-G is given the colour \
                     without the interface alone"
                );
            }
            made
        })
        .as_ref()
        .map_err(Clone::clone)
}

impl Shared {
    fn new(device: &ID3D12Device) -> Result<Shared, String> {
        let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: count,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        let ranges = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, TABLE - 1, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, TABLE - 1),
        ];
        let params = [
            crate::host::root_param_constants(0, 2),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let code = crate::host::compile(SOURCE, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .map_err(|e| format!("its shader did not compile ({e})"))?;
        // SAFETY: the descriptions point at live parameters, ranges and code
        // through the calls; the blob's bytes are used before it is dropped.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| format!("its root signature ({e})"))?;
            let blob = blob.ok_or("its root signature (no blob)")?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature =
                device.CreateRootSignature(0, bytes).map_err(|e| format!("its root signature ({e})"))?;
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .map_err(|e| format!("its pipeline ({e})"))?;
            let views: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: TABLE * TABLES,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("its heap ({e})"))?;
            Ok(Shared {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                root,
                pso,
                next: AtomicU32::new(0),
            })
        }
    }
}

/// Whether the pictures the pass reads are all of `size`: the frame as
/// shown, the one without the interface and the two replays (each
/// `[width, height]`).
pub(crate) fn sizes_match(size: [u32; 2], pictures: &[[u32; 2]]) -> bool {
    pictures.iter().all(|&p| p == size)
}

/// Records on `list` the interface of `size` into `output` (of [`FORMAT`],
/// in the unordered-access state): from `shown` (the frame as shown, in a
/// layout a shader reads), `bare` (the frame without the interface, in
/// the state of a non-pixel shader's read) and `replays` (the composite
/// over black and over white, in `crate::hudless::INTERFACE_REST`).
/// False, with nothing recorded, where the pass is not made or the
/// pictures are not all of `size`.
pub(crate) fn record(
    list: &ID3D12GraphicsCommandList,
    size: [u32; 2],
    shown: &ID3D12Resource,
    bare: &ID3D12Resource,
    replays: &[ID3D12Resource; 2],
    output: &ID3D12Resource,
) -> bool {
    let Some(host) = crate::host::host() else { return false };
    let device = &host.device;
    let Ok(shared) = shared(device) else { return false };
    let pictures = [shown, bare, &replays[0], &replays[1]];
    // SAFETY: live resources.
    let descs = pictures.map(|p| unsafe { p.GetDesc() });
    if !sizes_match(size, &descs.map(|d| [d.Width as u32, d.Height])) {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                size = ?size,
                sizes = ?descs.map(|d| [d.Width as u32, d.Height]),
                "frame generation: the interface's pictures are not of the back buffer's size; DLSS-G is given the \
                 colour without the interface alone (said once)"
            );
        }
        return false;
    }
    let slot = shared.next.fetch_add(1, Relaxed) % TABLES * TABLE;
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: shared.cpu + ((slot + at) * shared.step) as usize };
    for (k, (picture, desc)) in pictures.iter().zip(descs.iter()).enumerate() {
        let format = crate::planes::view(desc).unwrap_or(desc.Format);
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        // SAFETY: a live texture and a slot of our heap.
        unsafe { device.CreateShaderResourceView(*picture, Some(&srv), cpu(k as u32)) };
    }
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: FORMAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    // SAFETY: a live texture and a slot of our heap.
    unsafe { device.CreateUnorderedAccessView(output, None::<&ID3D12Resource>, Some(&uav), cpu(TABLE - 1)) };
    let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: shared.gpu + u64::from(slot * shared.step) };
    // SAFETY: an open list; our heap, root signature and pipeline live for
    // the run; the table was written above; the caller's resources live
    // until the list has run.
    unsafe {
        list.SetDescriptorHeaps(&[Some(shared.views.clone())]);
        list.SetComputeRootSignature(&shared.root);
        list.SetPipelineState(&shared.pso);
        list.SetComputeRoot32BitConstants(0, 2, size.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, table);
        list.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }
    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !ONCE.swap(true, Relaxed) {
        tracing::info!(
            size = ?size,
            "frame generation: the interface's colour and alpha are made for DLSS-G (UIColorAndAlpha) (first time)"
        );
    }
    true
}

/// The shader's sums for one pixel (for tests): the interface's colour
/// and alpha from the frame as shown, the frame without the interface and
/// the composite over black and over white.
#[cfg(test)]
fn interface_of(shown: [f32; 3], bare: [f32; 3], over_black: [f32; 3], over_white: [f32; 3]) -> [f32; 4] {
    let under: f32 = (0..3).map(|c| over_white[c] - over_black[c]).sum::<f32>() / 3.0;
    let alpha = (1.0 - under).clamp(0.0, 1.0);
    if alpha < 1.0 / 256.0 {
        return [0.0; 4];
    }
    let c = |k: usize| (shown[k] - (1.0 - alpha) * bare[k]).max(0.0);
    [c(0), c(1), c(2), alpha]
}

#[cfg(test)]
mod tests {
    use super::{interface_of, sizes_match};

    /// The composite: `out = colour + (1 - alpha) * under`.
    fn blend(colour: [f32; 3], alpha: f32, under: [f32; 3]) -> [f32; 3] {
        [0, 1, 2].map(|c| colour[c] + (1.0 - alpha) * under[c])
    }

    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn no_interface_gives_nothing() {
        let scene = [0.3, 0.6, 0.1];
        let ui = interface_of(scene, scene, blend([0.0; 3], 0.0, [0.0; 3]), blend([0.0; 3], 0.0, [1.0; 3]));
        assert_eq!(ui, [0.0; 4]);
    }

    #[test]
    fn opaque_text_is_the_shown_frame() {
        let (scene, text) = ([0.3, 0.6, 0.1], [0.9, 0.9, 0.9]);
        let shown = [0.95, 0.95, 0.95];
        let ui = interface_of(shown, scene, blend(text, 1.0, [0.0; 3]), blend(text, 1.0, [1.0; 3]));
        assert!(near(ui[3], 1.0));
        assert!((0..3).all(|c| near(ui[c], shown[c])));
    }

    #[test]
    fn half_covered_pixels_recompose_to_the_shown_frame() {
        let (bare, alpha, colour) = ([0.4, 0.2, 0.7], 0.5, [0.3, 0.3, 0.3]);
        let shown = [0.6, 0.45, 0.8];
        let ui = interface_of(shown, bare, blend(colour, alpha, [0.0; 3]), blend(colour, alpha, [1.0; 3]));
        assert!(near(ui[3], alpha));
        // DLSS-G's rule: final = ui.rgb + (1 - ui.a) * hudless.
        for c in 0..3 {
            assert!(near(ui[c] + (1.0 - ui[3]) * bare[c], shown[c]), "channel {c}");
        }
    }

    #[test]
    fn the_pass_reads_only_pictures_of_the_back_buffers_size() {
        assert!(sizes_match([3840, 2160], &[[3840, 2160]; 4]));
        assert!(!sizes_match([3840, 2160], &[[3840, 2160], [3840, 2160], [1920, 1080], [3840, 2160]]));
    }
}
