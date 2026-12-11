//! The title's interface as DLSS-G's `UIColorAndAlpha` asks for it, made
//! from what `crate::hudless` keeps (with HDR10 output, and without): the
//! frame as shown, the frame without the interface, and what the
//! interface composite leaves of what lies under the interface.
//!
//! The composite blends the interface over what lies under it as
//! `out = colour + (1 - alpha) * under`. Its replay with its source term
//! taken out of its blend (`crate::pipeline::under_pipeline`) over a target
//! cleared to one leaves `1 - alpha` there, whatever the composite does to
//! the colour (its conversion and dither are left out with it): exactly
//! what its replay over white less its replay over black leaves, in one
//! draw into one channel (`crate::pipeline::host::under_blend`). DLSS-G
//! wants `final = ui.rgb + (1 - ui.a) * hudless` in the back buffer's own
//! encoding: with `alpha` from the replay, `ui.rgb` is
//! `final - (1 - alpha) * hudless` there, which holds exactly for the frame
//! as shown wherever the interface has any alpha (the faintest too: the
//! replay's alpha has a 10-bit mantissa, down to 1/2048 next to one), and
//! the interface is nothing (zero, as DLSS-G asks) where its alpha is
//! none, where the pass reads nothing else. Given both, DLSS-G
//! interpolates the scene alone and puts the interface back over the
//! frames it generates (user interface recomposition), instead of moving
//! the interface with the scene.
//!
//! With HDR10 output the composite blends in the linear scene, and the
//! frame is encoded after it (tone curve, PQ): `alpha` is the same in both,
//! and `ui.rgb` is taken in the encoded frame. Without, the composite
//! blends into the texture the title presents, in its own encoding.
//!
//! One compute pass on the present's list, with a root signature, pipeline
//! and shader-visible heap of its own; the shader is compiled by
//! `D3DCompile` at the first use (`crate::host::compile`, cs_5_1).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// t0 the frame as shown, t1 the frame without the interface, t2 what the
/// composite left of what lies under the interface; u0 the interface; b0
/// the size and whether the frame drew no interface composite (`none`:
/// the interface is nothing, and nothing is read).
const SOURCE: &str = r"
Texture2D<float4> Shown : register(t0);
Texture2D<float4> Bare : register(t1);
Texture2D<float> Under : register(t2);
RWTexture2D<float4> Interface : register(u0);
cbuffer Size : register(b0) { uint2 size; uint none; };

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= size)) {
        return;
    }
    if (none != 0) {
        Interface[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    float under = saturate(Under[id.xy]);
    if (under >= 1.0) {
        Interface[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    float3 shown = Shown[id.xy].rgb;
    float3 bare = Bare[id.xy].rgb;
    Interface[id.xy] = float4(max(shown - under * bare, 0.0), 1.0 - under);
}
";

/// The layer's own panels (`crate::overlay`, drawn over the back buffer
/// after the title's frame) put into the interface ([`merge`]), one
/// dispatch a panel over its rectangle alone: t0 the back buffer with the
/// panels on it (a copy of their rectangles), t1 the frame without the interface, t2 the panel's
/// picture (RGBA8 rows `pitch` bytes apart, read where `opaque` is 0; a
/// copied panel covers all), u0 the interface made by [`record`]. Where the
/// panel covers anything, the interface takes its alpha over the title's
/// (`over + (1 - over) * title`) and its colour from the back buffer as
/// shown (`final - (1 - alpha) * hudless`); elsewhere it is left as it is.
const MERGE_SOURCE: &str = r"
Texture2D<float4> Final : register(t0);
Texture2D<float4> Bare : register(t1);
ByteAddressBuffer Picture : register(t2);
RWTexture2D<float4> Interface : register(u0);
cbuffer Panel : register(b0) { uint left; uint top; uint wide; uint high; uint pitch; uint opaque; };

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= uint2(wide, high))) {
        return;
    }
    float over = 1.0;
    if (opaque == 0) {
        over = float(Picture.Load(id.y * pitch + id.x * 4) >> 24) / 255.0;
    }
    if (over <= 0.0) {
        return;
    }
    uint2 p = id.xy + uint2(left, top);
    float alpha = over + (1.0 - over) * saturate(Interface[p].a);
    Interface[p] = float4(max(Final[p].rgb - (1.0 - alpha) * Bare[p].rgb, 0.0), alpha);
}
";

/// What the composite's replay draws into (`crate::hudless::under_replay`):
/// one channel, with a 10-bit mantissa for the alpha (the replays over
/// black and white into the linear scene's `R11G11B10_FLOAT` had 6, or 5
/// in blue).
pub(crate) const UNDER_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16_FLOAT;

/// The format of the interface picture: alpha with the precision DLSS-G
/// asks for (no 2-bit alpha), colour that holds what PQ encodes.
pub(crate) const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;

/// Descriptors in a table: three views, then the output.
const TABLE: u32 = 4;
/// Root constants, the most either shader takes ([`MERGE_SOURCE`]'s).
const CONSTANTS: u32 = 6;
/// Tables in our heap, used as a ring: each lasts until its list has run.
const TABLES: u32 = 32;

struct Shared {
    views: ID3D12DescriptorHeap,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// [`MERGE_SOURCE`]'s, under the same root signature; `None` where it
    /// did not compile (the panels are then left out of the interface).
    merge: Option<ID3D12PipelineState>,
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
            crate::host::root_param_constants(0, CONSTANTS),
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
        let code = crate::host::compile(
            SOURCE,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .map_err(|e| format!("its shader did not compile ({e})"))?;
        // SAFETY: the descriptions point at live parameters, ranges and code
        // through the calls; the blob's bytes are used before it is dropped.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| format!("its root signature ({e})"))?;
            let blob = blob.ok_or("its root signature (no blob)")?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, bytes)
                .map_err(|e| format!("its root signature ({e})"))?;
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .map_err(|e| format!("its pipeline ({e})"))?;
            let merge = crate::host::compile(MERGE_SOURCE, windows::core::s!("main"), windows::core::s!("cs_5_1"))
                .map_err(|e| e.to_string())
                .and_then(|code| {
                    device
                        .CreateComputePipelineState::<ID3D12PipelineState>(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                            pRootSignature: std::mem::transmute_copy(&root),
                            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                            ..Default::default()
                        })
                        .map_err(|e| e.to_string())
                })
                .inspect_err(|e| {
                    tracing::warn!(error = %e, "frame generation: the layer's panels cannot be put into DLSS-G's interface")
                })
                .ok();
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
                merge,
                next: AtomicU32::new(0),
            })
        }
    }
}

/// Whether the pictures the pass reads are all of `size`: the frame as
/// shown, the one without the interface and what the composite left under
/// the interface (each `[width, height]`).
pub(crate) fn sizes_match(size: [u32; 2], pictures: &[[u32; 2]]) -> bool {
    pictures.iter().all(|&p| p == size)
}

/// Records on `list` the interface of `size` into `output` (of [`FORMAT`],
/// in the unordered-access state): from `shown` (the frame as shown, in a
/// layout a shader reads), `bare` (the frame without the interface, in
/// the state of a non-pixel shader's read) and `under` (what the composite
/// left of what lies under the interface, of [`UNDER_FORMAT`], in
/// `crate::hudless::INTERFACE_REST`; `None` where the frame drew no
/// interface composite: the interface is nothing). False, with nothing
/// recorded, where the pass is not made or the pictures are not all of
/// `size`.
pub(crate) fn record(
    list: &ID3D12GraphicsCommandList,
    size: [u32; 2],
    shown: &ID3D12Resource,
    bare: &ID3D12Resource,
    under: Option<&ID3D12Resource>,
    output: &ID3D12Resource,
) -> bool {
    let Some(host) = crate::host::host() else {
        return false;
    };
    let device = &host.device;
    let Ok(shared) = shared(device) else {
        return false;
    };
    // With no interface, the view of what lies under it is never read: the
    // frame as shown stands in its place.
    let pictures = [shown, bare, under.unwrap_or(shown)];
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
    let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: shared.cpu + ((slot + at) * shared.step) as usize,
    };
    for (k, (picture, desc)) in pictures.iter().zip(descs.iter()).enumerate() {
        let format = crate::planes::view(desc).unwrap_or(desc.Format);
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a live texture and a slot of our heap.
        unsafe { device.CreateShaderResourceView(*picture, Some(&srv), cpu(k as u32)) };
    }
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: FORMAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };
    // SAFETY: a live texture and a slot of our heap.
    unsafe {
        device.CreateUnorderedAccessView(
            output,
            None::<&ID3D12Resource>,
            Some(&uav),
            cpu(TABLE - 1),
        )
    };
    let table = D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: shared.gpu + u64::from(slot * shared.step),
    };
    // SAFETY: an open list; our heap, root signature and pipeline live for
    // the run; the table was written above; the caller's resources live
    // until the list has run.
    unsafe {
        list.SetDescriptorHeaps(&[Some(shared.views.clone())]);
        list.SetComputeRootSignature(&shared.root);
        list.SetPipelineState(&shared.pso);
        let constants = [size[0], size[1], u32::from(under.is_none()), 0, 0, 0];
        list.SetComputeRoot32BitConstants(0, CONSTANTS, constants.as_ptr().cast(), 0);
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

/// Puts the layer's panels drawn over the back buffer this present
/// (`placed`, `crate::overlay::record_placed`) into the interface `output`
/// that [`record`] made on `list` just before (of `size`, in the
/// unordered-access state), each over its rectangle alone ([`MERGE_SOURCE`]):
/// from `final_` (the back buffer with the panels on it, of its size, of
/// which the panels' rectangles are read; in a state a non-pixel shader
/// reads) and `bare` (the frame without the interface, as
/// for [`record`]). With the panels in it, `final = ui + (1 - ui.a) *
/// hudless` holds for the back buffer as shown, so DLSS-G puts the panels
/// back unmoved over the frames it generates instead of moving them with
/// the scene. False, with nothing recorded, where there is no panel or the
/// pass is not made.
pub(crate) fn merge(
    list: &ID3D12GraphicsCommandList,
    size: [u32; 2],
    final_: &ID3D12Resource,
    bare: &ID3D12Resource,
    output: &ID3D12Resource,
    placed: &[crate::overlay::Placed],
) -> bool {
    let rects: Vec<_> = placed
        .iter()
        .filter_map(|p| clipped(p.at, p.size, size).map(|r| (r, p)))
        .collect();
    if rects.is_empty() {
        return false;
    }
    let Some(host) = crate::host::host() else {
        return false;
    };
    let device = &host.device;
    let Ok(shared) = shared(device) else {
        return false;
    };
    let Some(pso) = shared.merge.as_ref() else {
        return false;
    };
    // SAFETY: live resources.
    let descs = [final_, bare].map(|p| unsafe { p.GetDesc() });
    if !sizes_match(size, &descs.map(|d| [d.Width as u32, d.Height])) {
        return false;
    }
    // SAFETY: an open list; our heap, root signature and pipeline live for
    // the run.
    unsafe {
        list.SetDescriptorHeaps(&[Some(shared.views.clone())]);
        list.SetComputeRootSignature(&shared.root);
        list.SetPipelineState(pso);
    }
    for (k, ((left, top, wide, high), p)) in rects.into_iter().enumerate() {
        let slot = shared.next.fetch_add(1, Relaxed) % TABLES * TABLE;
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: shared.cpu + ((slot + at) * shared.step) as usize,
        };
        for (at, (picture, desc)) in [final_, bare].iter().zip(descs.iter()).enumerate() {
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: crate::planes::view(desc).unwrap_or(desc.Format),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        ..Default::default()
                    },
                },
            };
            // SAFETY: a live texture and a slot of our heap.
            unsafe { device.CreateShaderResourceView(*picture, Some(&srv), cpu(at as u32)) };
        }
        // The picture as raw words; a copied (opaque) panel reads none, and
        // its slot holds a null view.
        // SAFETY: a live buffer.
        let words = p
            .alpha
            .as_ref()
            .map(|(buffer, _)| (buffer, unsafe { buffer.GetDesc() }.Width / 4));
        let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: words.as_ref().map_or(1, |(_, n)| (*n).max(1) as u32),
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a live buffer (or none, a null view) and a slot of our heap.
        unsafe { device.CreateShaderResourceView(words.map(|(b, _)| b), Some(&raw), cpu(2)) };
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: FORMAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV {
                    MipSlice: 0,
                    PlaneSlice: 0,
                },
            },
        };
        // SAFETY: a live texture and a slot of our heap.
        unsafe {
            device.CreateUnorderedAccessView(
                output,
                None::<&ID3D12Resource>,
                Some(&uav),
                cpu(TABLE - 1),
            )
        };
        let table = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: shared.gpu + u64::from(slot * shared.step),
        };
        // The picture's rows start at the panel's top left: a cut at the
        // output's left or top edge does not happen (`clipped` keeps `at`).
        let pitch = p.alpha.as_ref().map_or(0, |(_, pitch)| *pitch);
        let constants = [left, top, wide, high, pitch, u32::from(p.alpha.is_none())];
        // SAFETY: an open list with our heap, root signature and pipeline
        // set; the table was written above; the caller's resources live
        // until the list has run. Panels that overlap are put in in turn.
        unsafe {
            if k > 0 {
                list.ResourceBarrier(&[uav_barrier(output)]);
            }
            list.SetComputeRoot32BitConstants(0, CONSTANTS, constants.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, table);
            list.Dispatch(wide.div_ceil(8), high.div_ceil(8), 1);
        }
    }
    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !ONCE.swap(true, Relaxed) {
        tracing::info!(
            panels = placed.len(),
            "frame generation: the layer's panels are put into DLSS-G's interface (UIColorAndAlpha) (first time)"
        );
    }
    true
}

/// A UAV barrier on `resource`: one dispatch's writes before the next's.
fn uav_barrier(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: a borrowed pointer for the `ResourceBarrier` call,
                // never released by the barrier.
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    }
}

/// A panel at `at` of `size` on an output of `output` (`[width, height]`):
/// its rectangle as `(left, top, width, height)`, cut at the output's right
/// and bottom edges; `None` where nothing of it is on the output.
fn clipped(at: (u32, u32), size: (u32, u32), output: [u32; 2]) -> Option<(u32, u32, u32, u32)> {
    let wide = size.0.min(output[0].checked_sub(at.0)?);
    let high = size.1.min(output[1].checked_sub(at.1)?);
    (wide > 0 && high > 0).then_some((at.0, at.1, wide, high))
}

/// The shader's sums for one pixel (for tests): the interface's colour
/// and alpha from the frame as shown, the frame without the interface and
/// what the composite left of what lies under the interface.
#[cfg(test)]
fn interface_of(shown: [f32; 3], bare: [f32; 3], under: f32) -> [f32; 4] {
    let under = under.clamp(0.0, 1.0);
    if under >= 1.0 {
        return [0.0; 4];
    }
    let c = |k: usize| (shown[k] - under * bare[k]).max(0.0);
    [c(0), c(1), c(2), 1.0 - under]
}

/// [`MERGE_SOURCE`]'s sums for one pixel of a panel's rectangle (for
/// tests): the interface `title` made by [`record`], with the panel's
/// coverage `over` (its picture's alpha, one where copied), from the back
/// buffer as shown with the panel on it and the frame without the
/// interface.
#[cfg(test)]
fn merged(shown: [f32; 3], bare: [f32; 3], title: [f32; 4], over: f32) -> [f32; 4] {
    if over <= 0.0 {
        return title;
    }
    let alpha = over + (1.0 - over) * title[3].clamp(0.0, 1.0);
    let c = |k: usize| (shown[k] - (1.0 - alpha) * bare[k]).max(0.0);
    [c(0), c(1), c(2), alpha]
}

#[cfg(test)]
mod tests {
    use super::{clipped, interface_of, merged, sizes_match};

    /// The composite: `out = colour + (1 - alpha) * under`.
    fn blend(colour: [f32; 3], alpha: f32, under: [f32; 3]) -> [f32; 3] {
        [0, 1, 2].map(|c| colour[c] + (1.0 - alpha) * under[c])
    }

    /// What the composite's replay with its source term taken out leaves
    /// over one (`crate::pipeline::host::under_blend`): `(1 - alpha) * 1`.
    fn under_of(alpha: f32) -> f32 {
        1.0 - alpha
    }

    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    /// DLSS-G's rule: final = ui.rgb + (1 - ui.a) * hudless.
    fn recomposes(ui: [f32; 4], bare: [f32; 3], shown: [f32; 3]) -> bool {
        (0..3).all(|c| near(ui[c] + (1.0 - ui[3]) * bare[c], shown[c]))
    }

    #[test]
    fn no_interface_gives_nothing() {
        let scene = [0.3, 0.6, 0.1];
        let shown = blend([0.0; 3], 0.0, scene);
        assert_eq!(interface_of(shown, scene, under_of(0.0)), [0.0; 4]);
    }

    #[test]
    fn opaque_text_is_the_shown_frame() {
        let (scene, text) = ([0.3, 0.6, 0.1], [0.9, 0.9, 0.9]);
        let shown = blend(text, 1.0, scene);
        let ui = interface_of(shown, scene, under_of(1.0));
        assert!(near(ui[3], 1.0));
        assert!((0..3).all(|c| near(ui[c], shown[c])));
    }

    #[test]
    fn half_covered_pixels_recompose_to_the_shown_frame() {
        let (bare, alpha, colour) = ([0.4, 0.2, 0.7], 0.5, [0.3, 0.3, 0.3]);
        let shown = blend(colour, alpha, bare);
        let ui = interface_of(shown, bare, under_of(alpha));
        assert!(near(ui[3], alpha));
        assert!(recomposes(ui, bare, shown));
    }

    /// Every alpha, faint ones too: the two-replay pass let those under
    /// 1/256 go, so a fading subtitle's last steps were not recomposed.
    #[test]
    fn every_alpha_recomposes_to_the_shown_frame() {
        let bare = [0.25, 0.5, 0.125];
        for alpha in [
            1.0 / 2048.0,
            1.0 / 1024.0,
            1.0 / 300.0,
            0.1,
            0.75,
            0.999,
            1.0,
        ] {
            let colour = [0.2 * alpha, 0.4 * alpha, 0.9 * alpha];
            let shown = blend(colour, alpha, bare);
            let ui = interface_of(shown, bare, under_of(alpha));
            assert!(near(ui[3], alpha), "alpha {alpha}");
            assert!(recomposes(ui, bare, shown), "alpha {alpha}");
        }
    }

    /// Where the composite leaves all of what lies under (no alpha), the
    /// interface is nothing, whatever else the composite adds there (its
    /// dither): DLSS-G asks for zero where there is no interface.
    #[test]
    fn no_alpha_is_no_interface_whatever_the_composite_adds() {
        let bare = [0.25, 0.5, 0.125];
        let shown = blend([0.001, 0.0, 0.002], 0.0, bare);
        assert_eq!(interface_of(shown, bare, under_of(0.0)), [0.0; 4]);
    }

    /// The layer's panel blended over the frame as `crate::overlay`'s
    /// blend state does it: `colour * over + (1 - over) * under`.
    fn panel(colour: [f32; 3], over: f32, under: [f32; 3]) -> [f32; 3] {
        [0, 1, 2].map(|c| colour[c] * over + (1.0 - over) * under[c])
    }

    /// The title's interface over `bare`, as [`record`] makes it.
    fn title_over(bare: [f32; 3], ui: [f32; 3], alpha: f32) -> ([f32; 3], [f32; 4]) {
        let shown = blend(ui, alpha, bare);
        (shown, interface_of(shown, bare, under_of(alpha)))
    }

    #[test]
    fn an_opaque_panel_over_the_scene_is_the_shown_frame() {
        let bare = [0.3, 0.6, 0.1];
        let (title_shown, title) = title_over(bare, [0.0; 3], 0.0);
        assert_eq!(title, [0.0; 4]);
        let text = [0.9, 0.85, 0.2];
        let shown = panel(text, 1.0, title_shown);
        let ui = merged(shown, bare, title, 1.0);
        assert_eq!(ui[3], 1.0);
        assert!((0..3).all(|c| near(ui[c], text[c])));
        assert!(recomposes(ui, bare, shown));
    }

    #[test]
    fn a_translucent_panel_over_the_scene_is_its_premultiplied_colour() {
        let bare = [0.3, 0.6, 0.1];
        let (title_shown, title) = title_over(bare, [0.0; 3], 0.0);
        let (backdrop, over) = ([0.05, 0.05, 0.08], 0.6);
        let shown = panel(backdrop, over, title_shown);
        let ui = merged(shown, bare, title, over);
        assert!(near(ui[3], over));
        assert!((0..3).all(|c| near(ui[c], backdrop[c] * over)));
        assert!(recomposes(ui, bare, shown));
    }

    /// Over the title's own interface the panel is laid alpha over it:
    /// colour `panel * over + (1 - over) * ui`, alpha `over + (1 - over) *
    /// ui.a`, and the frame as shown recomposes exactly.
    #[test]
    fn a_translucent_panel_over_the_titles_interface_is_laid_over_it() {
        let bare = [0.4, 0.2, 0.7];
        let (ui_colour, ui_alpha) = ([0.25, 0.25, 0.3], 0.5);
        let (title_shown, title) = title_over(bare, ui_colour, ui_alpha);
        assert!(recomposes(title, bare, title_shown));
        for (colour, over) in [
            ([0.9, 0.1, 0.1], 0.6),
            ([0.0, 0.0, 0.0], 0.35),
            ([1.0, 1.0, 1.0], 1.0),
            ([0.5, 0.5, 0.5], 1.0 / 255.0),
        ] {
            let shown = panel(colour, over, title_shown);
            let ui = merged(shown, bare, title, over);
            assert!(near(ui[3], over + (1.0 - over) * ui_alpha), "over {over}");
            for c in 0..3 {
                assert!(
                    near(ui[c], colour[c] * over + (1.0 - over) * ui_colour[c]),
                    "over {over} channel {c}"
                );
            }
            assert!(recomposes(ui, bare, shown), "over {over}");
        }
    }

    /// Where a panel covers nothing (its picture's alpha zero, or no panel
    /// shown at all), the title's interface is left exactly as it was.
    #[test]
    fn where_no_panel_covers_the_titles_interface_is_untouched() {
        let bare = [0.4, 0.2, 0.7];
        let (title_shown, title) = title_over(bare, [0.3, 0.3, 0.3], 0.5);
        assert_eq!(merged(title_shown, bare, title, 0.0), title);
        let (scene_shown, nothing) = title_over(bare, [0.0; 3], 0.0);
        assert_eq!(merged(scene_shown, bare, nothing, 0.0), [0.0; 4]);
    }

    #[test]
    fn a_panel_is_cut_at_the_outputs_edges() {
        assert_eq!(
            clipped((10, 20), (300, 40), [3840, 2160]),
            Some((10, 20, 300, 40))
        );
        assert_eq!(
            clipped((3800, 2150), (300, 40), [3840, 2160]),
            Some((3800, 2150, 40, 10))
        );
        assert_eq!(clipped((3840, 0), (300, 40), [3840, 2160]), None);
        assert_eq!(clipped((0, 0), (0, 40), [3840, 2160]), None);
    }

    #[test]
    fn the_pass_reads_only_pictures_of_the_back_buffers_size() {
        assert!(sizes_match([3840, 2160], &[[3840, 2160]; 3]));
        assert!(!sizes_match(
            [3840, 2160],
            &[[3840, 2160], [3840, 2160], [1920, 1080]]
        ));
    }
}
