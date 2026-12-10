//! GPU compute RDNA2 texture detiling (`LARP_GPU_DETILE=1`).
//!
//! Replaces the scalar CPU detile loop (`larp_formats::texture::Layout::detile`)
//! for streamed mip uploads by uploading the raw console-swizzled bytes into
//! upload memory via a single `memcpy`, running an internal `cs_5_1` compute
//! shader that decodes AMD GFX10/RDNA2 micro/macro tile swizzling directly into
//! a card-local UAV scratch buffer with exact D3D12 row-pitch footprints, and
//! issuing `CopyTextureRegion` from that scratch buffer into the destination
//! texture.
//!
//! Opt-in via `LARP_GPU_DETILE=1`. Linear, XOR-swizzled, CPU-read, hash-checked,
//! oversized (>4 GiB offset), or tiny mips (below `LARP_GPU_DETILE_MIN_BYTES`,
//! default 16 KiB) fall back transparently to the CPU detiler.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use larp_formats::texture::Layout;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::s;

/// Default minimum linear footprint size (in bytes) to offload to GPU compute.
/// Tiny mips below this threshold detile in <2 µs on CPU and avoid compute
/// dispatch + UAV scratch overhead.
pub(crate) const DEFAULT_MIN_BYTES: u64 = 16 * 1024;

/// Maximum D3D12 compute dispatch dimension per axis.
const MAX_GROUPS: u32 = 65535;

/// Internal `cs_5_1` HLSL compute shader implementing RDNA2 (GFX10.3) micro/macro
/// tile detiling for 1B, 2B, 4B, 8B, and 16B elements across 1D/2D/Array/Cube/3D
/// (thin and thick) layouts, including mip tails.
///
/// The intra-block coordinate bit positions for X, Y, and Z are packed into
/// 4-bit nibbles inside `x_bits`, `y_bits`, and `z_bits` directly from
/// `larp_formats::texture::Layout::gpu_subresource`, keeping CPU and GPU
/// addressing guaranteed bit-exact from a single source of truth.
pub(crate) const SHADER_SOURCE: &str = include_str!("gpu_detile.hlsl");

/// Root constants matching `cbuffer Params : register(b0)` (16 DWORDs).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DetileConstants {
    pub(crate) src_base: u32,
    pub(crate) src_slice_size: u32,
    pub(crate) dst_base: u32,
    pub(crate) dst_row_pitch: u32,
    pub(crate) dst_depth_pitch: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) pitch_blocks: u32,
    pub(crate) tail_xy: u32,
    pub(crate) pack_dims: u32,
    pub(crate) pack_mode: u32,
    pub(crate) x_bits: u32,
    pub(crate) y_bits: u32,
    pub(crate) z_bits: u32,
    pub(crate) linear_words_x: u32,
}

const _: () = assert!(size_of::<DetileConstants>() == 16 * 4);

/// One prepared GPU detile compute dispatch covering one `(mip, slice)` subresource
/// (or all depth slices of a 3D mip).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Dispatch {
    pub(crate) constants: DetileConstants,
    pub(crate) groups: [u32; 3],
}

/// Telemetry counters: GPU dispatches recorded, linear bytes detiled on GPU,
/// and fallback calls handled on CPU while enabled.
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static GPU_BYTES: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Returns `[dispatches, gpu_bytes, fallbacks]`.
pub(crate) fn stats() -> [u64; 3] {
    [DISPATCHES.load(Relaxed), GPU_BYTES.load(Relaxed), FALLBACKS.load(Relaxed)]
}

pub(crate) fn note_fallback() {
    FALLBACKS.fetch_add(1, Relaxed);
}

/// Parses an opt-in boolean env var (`1`, `true`, `on`, `yes`). Unset or
/// anything else returns `false`.
pub(crate) fn parse_opt_in(value: Option<&str>) -> bool {
    value
        .map(str::trim)
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("yes"))
}

/// Parses `LARP_GPU_DETILE_MIN_BYTES`, falling back to [`DEFAULT_MIN_BYTES`].
pub(crate) fn parse_min_bytes(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_MIN_BYTES)
}

/// Whether `LARP_GPU_DETILE=1` is enabled (opt-in, off by default).
#[inline]
pub(crate) fn is_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_opt_in(std::env::var("LARP_GPU_DETILE").ok().as_deref());
        if on {
            tracing::info!(min_bytes = min_bytes(), "gpu_detile: RDNA2 GPU compute texture detiling enabled (LARP_GPU_DETILE=1)");
        }
        on
    })
}

/// Minimum total linear upload bytes to use GPU compute detiling.
#[inline]
pub(crate) fn min_bytes() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| parse_min_bytes(std::env::var("LARP_GPU_DETILE_MIN_BYTES").ok().as_deref()))
}

struct Pipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 root signatures and pipeline states are free-threaded.
unsafe impl Send for Pipeline {}
// SAFETY: as above.
unsafe impl Sync for Pipeline {}

static PIPELINE: OnceLock<Option<Pipeline>> = OnceLock::new();

fn pipeline() -> Option<&'static Pipeline> {
    PIPELINE
        .get_or_init(|| {
            let host = crate::host::host()?;
            match build_pipeline(&host.device) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = ?e, "gpu_detile: compute pipeline creation failed; falling back to CPU detile");
                    None
                }
            }
        })
        .as_ref()
}

fn build_pipeline(device: &ID3D12Device) -> windows::core::Result<Pipeline> {
    let bytecode = crate::host::compile(SHADER_SOURCE, s!("main"), s!("cs_5_1"))?;
    let root = crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 16),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ],
    )?;
    // SAFETY: valid root signature and compiled DXBC bytecode.
    let pso = unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytecode.as_ptr().cast(),
                BytecodeLength: bytecode.len(),
            },
            ..Default::default()
        })?
    };
    crate::host::name(&pso, || "larp gpu rdna2 detile cs".into());
    Ok(Pipeline { root, pso })
}

/// Whether GPU detiling is enabled AND its compute pipeline is ready on the
/// active host device. Calling this before queuing `Op::GpuDetile` guarantees
/// lossless fallback to CPU detiling if pipeline compilation fails.
pub(crate) fn can_use() -> bool {
    is_enabled() && pipeline().is_some()
}

/// Plans one GPU detile compute dispatch for `(mip, slice)` of `layout` writing
/// into a linear footprint at `dst_offset` with `row_pitch` and `rows`, reading
/// from a raw tiled buffer of `src_len` bytes.
///
/// Returns `None` if the layout or footprint is unsupported (linear, XOR,
/// misaligned, out of bounds, or exceeds 32-bit buffer offsets / dispatch limits),
/// signaling the caller to fall back to CPU detiling.
pub(crate) fn plan_dispatch(
    layout: &Layout,
    mip: u32,
    slice: u32,
    dst_offset: u64,
    row_pitch: u32,
    rows: u32,
    src_len: u64,
) -> Option<Dispatch> {
    let g = layout.gpu_subresource(mip, slice)?;
    if g.width == 0 || g.height == 0 || g.depth == 0 || rows < g.height {
        return None;
    }
    let elem = g.element_bytes;
    if !matches!(elem, 1 | 2 | 4 | 8 | 16) {
        return None;
    }
    let dst_align = u64::from(elem.max(4));
    if !dst_offset.is_multiple_of(dst_align) || !u64::from(row_pitch).is_multiple_of(dst_align) {
        return None;
    }
    let min_row_bytes = g.width.checked_mul(elem)?;
    if row_pitch < min_row_bytes {
        return None;
    }
    if elem >= 4 && (!g.base_offset.is_multiple_of(u64::from(elem)) || !g.slice_size.is_multiple_of(u64::from(elem))) {
        return None;
    }
    if src_len < layout.bytes_from(mip) || src_len > u64::from(u32::MAX) {
        return None;
    }
    let src_base = u32::try_from(g.base_offset).ok()?;
    let src_slice_size = u32::try_from(g.slice_size).ok()?;
    let dst_base = u32::try_from(dst_offset).ok()?;
    let dst_depth_pitch = row_pitch.checked_mul(rows)?;
    let dst_end = dst_offset.checked_add(u64::from(dst_depth_pitch).checked_mul(u64::from(g.depth))?)?;
    if dst_end > u64::from(u32::MAX) {
        return None;
    }
    let max_off = g.element_offset(g.width - 1, g.height - 1, g.depth - 1);
    let max_end = max_off.checked_add(u64::from(elem))?;
    if max_end > src_len || max_end > u64::from(u32::MAX) {
        return None;
    }
    if g.tail_x > u32::from(u16::MAX) || g.tail_y > u32::from(u16::MAX) {
        return None;
    }
    let linear_words_x = match elem {
        1 => g.width.div_ceil(4),
        2 => g.width.div_ceil(2),
        _ => g.width,
    };
    let groups_x = linear_words_x.div_ceil(8);
    let groups_y = g.height.div_ceil(8);
    let groups_z = g.depth;
    if groups_x == 0 || groups_y == 0 || groups_z == 0 || groups_x > MAX_GROUPS || groups_y > MAX_GROUPS || groups_z > MAX_GROUPS {
        return None;
    }
    let constants = DetileConstants {
        src_base,
        src_slice_size,
        dst_base,
        dst_row_pitch: row_pitch,
        dst_depth_pitch,
        width: g.width,
        height: g.height,
        depth: g.depth,
        pitch_blocks: g.pitch_blocks,
        tail_xy: g.tail_x | (g.tail_y << 16),
        pack_dims: elem | (g.block_w_log2 << 8) | (g.block_h_log2 << 16) | (g.block_d_log2 << 24),
        pack_mode: g.block_log2 | (u32::from(g.thick) << 8),
        x_bits: g.x_bits,
        y_bits: g.y_bits,
        z_bits: g.z_bits,
        linear_words_x,
    };
    Some(Dispatch { constants, groups: [groups_x, groups_y, groups_z] })
}

/// Allocates a card-local UAV scratch buffer of at least `bytes` bytes for
/// linear detile output before `CopyTextureRegion`, preferring `crate::heaps`
/// placed allocation with committed fallback for buffers larger than 32 MiB.
pub(crate) fn alloc_scratch(device: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
    let size = bytes.max(256).next_multiple_of(256);
    if let Some(buf) = crate::heaps::buffer(
        device,
        crate::heaps::Kind::Card,
        crate::hostmem::Pool::Streamed,
        size,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    ) {
        return Some(buf);
    }
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: valid device and buffer description.
    let ok = unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
            &mut made,
        )
    };
    let buf = ok.ok().and(made)?;
    crate::hostmem::committed(crate::hostmem::Pool::Streamed, &heap, &buf);
    Some(buf)
}

/// Records all `dispatches` onto `list` reading raw tiled bytes from `src_va`
/// and writing linear footprints into `dst_va`.
///
/// # Safety
/// `list` is open for recording on a graphics or compute queue; `src_va` points
/// into a live resource in a shader-read state (e.g. upload heap) and `dst_va`
/// points into a live UAV resource in `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`.
pub(crate) unsafe fn record(
    list: &ID3D12GraphicsCommandList,
    src_va: u64,
    dst_va: u64,
    dispatches: &[Dispatch],
    dst_bytes: u64,
) -> bool {
    let Some(pipe) = pipeline() else { return false };
    // SAFETY: caller upholds command list and GPU VA invariants.
    unsafe {
        list.SetComputeRootSignature(&pipe.root);
        list.SetPipelineState(&pipe.pso);
        list.SetComputeRootShaderResourceView(1, src_va);
        list.SetComputeRootUnorderedAccessView(2, dst_va);
        for d in dispatches {
            list.SetComputeRoot32BitConstants(0, 16, (&raw const d.constants).cast::<c_void>(), 0);
            list.Dispatch(d.groups[0], d.groups[1], d.groups[2]);
        }
    }
    DISPATCHES.fetch_add(dispatches.len() as u64, Relaxed);
    GPU_BYTES.fetch_add(dst_bytes, Relaxed);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_formats::texture::{Desc, Dimension, Swizzle};

    /// 1:1 Rust simulation of `SHADER_SOURCE`'s `main()` function using exact
    /// 4-byte aligned `ByteAddressBuffer` / `RWByteAddressBuffer` loads & stores.
    fn simulate_shader(dispatch: &Dispatch, src: &[u8], dst: &mut [u8]) {
        let c = &dispatch.constants;

        let load_u32 = |off: u32| -> u32 {
            assert_eq!(off & 3, 0, "ByteAddressBuffer::Load requires 4-byte alignment (got {off})");
            let i = off as usize;
            u32::from_le_bytes(src[i..i + 4].try_into().unwrap())
        };
        let store_u32 = |buf: &mut [u8], off: u32, val: u32| {
            assert_eq!(off & 3, 0, "RWByteAddressBuffer::Store requires 4-byte alignment (got {off})");
            let i = off as usize;
            buf[i..i + 4].copy_from_slice(&val.to_le_bytes());
        };
        let spread8 = |coord: u32, bit_map: u32| -> u32 {
            let mut acc = 0u32;
            for i in 0..8u32 {
                let dst_bit = (bit_map >> (i * 4)) & 0xF;
                acc |= ((coord >> i) & 1) << dst_bit;
            }
            acc
        };
        let tiled_offset = |x: u32, y: u32, z: u32| -> u32 {
            let bw_log2 = (c.pack_dims >> 8) & 0xFF;
            let bh_log2 = (c.pack_dims >> 16) & 0xFF;
            let bd_log2 = (c.pack_dims >> 24) & 0xFF;
            let block_log2 = c.pack_mode & 0xFF;
            let thick = (c.pack_mode >> 8) & 1;
            let tail_x = c.tail_xy & 0xFFFF;
            let tail_y = c.tail_xy >> 16;

            let slab = if thick != 0 { z >> bd_log2 } else { z };
            let inner_z = if thick != 0 { z & ((1u32 << bd_log2) - 1) } else { 0 };
            let tx = x + tail_x;
            let ty = y + tail_y;
            let bx = tx >> bw_log2;
            let by = ty >> bh_log2;
            let ix = tx & ((1u32 << bw_log2) - 1);
            let iy = ty & ((1u32 << bh_log2) - 1);
            let macro_blocks = by.wrapping_mul(c.pitch_blocks).wrapping_add(bx);
            let intra = spread8(ix, c.x_bits) | spread8(iy, c.y_bits) | spread8(inner_z, c.z_bits);
            c.src_base
                .wrapping_add(slab.wrapping_mul(c.src_slice_size))
                .wrapping_add(macro_blocks << block_log2)
                .wrapping_add(intra)
        };

        let elem_bytes = c.pack_dims & 0xFF;
        for gz in 0..dispatch.groups[2] {
            for gy in 0..dispatch.groups[1] {
                for gx_g in 0..dispatch.groups[0] {
                    for ly in 0..8u32 {
                        for lx in 0..8u32 {
                            let gx = gx_g * 8 + lx;
                            let y = gy * 8 + ly;
                            let z = gz;
                            if gx >= c.linear_words_x || y >= c.height || z >= c.depth {
                                continue;
                            }
                            let row_off = c.dst_base + z * c.dst_depth_pitch + y * c.dst_row_pitch;
                            if elem_bytes == 16 {
                                let s = tiled_offset(gx, y, z);
                                for k in 0..4u32 {
                                    store_u32(dst, row_off + gx * 16 + k * 4, load_u32(s + k * 4));
                                }
                            } else if elem_bytes == 8 {
                                let s = tiled_offset(gx, y, z);
                                for k in 0..2u32 {
                                    store_u32(dst, row_off + gx * 8 + k * 4, load_u32(s + k * 4));
                                }
                            } else if elem_bytes == 4 {
                                let s = tiled_offset(gx, y, z);
                                store_u32(dst, row_off + gx * 4, load_u32(s));
                            } else if elem_bytes == 2 {
                                let x0 = gx * 2;
                                let s0 = tiled_offset(x0, y, z);
                                let w0 = (load_u32(s0 & !3) >> ((s0 & 3) * 8)) & 0xFFFF;
                                let mut w1 = 0u32;
                                if x0 + 1 < c.width {
                                    let s1 = tiled_offset(x0 + 1, y, z);
                                    w1 = (load_u32(s1 & !3) >> ((s1 & 3) * 8)) & 0xFFFF;
                                }
                                store_u32(dst, row_off + gx * 4, w0 | (w1 << 16));
                            } else {
                                let x0 = gx * 4;
                                let mut packed = 0u32;
                                for k in 0..4u32 {
                                    let xk = x0 + k;
                                    if xk < c.width {
                                        let sk = tiled_offset(xk, y, z);
                                        let b = (load_u32(sk & !3) >> ((sk & 3) * 8)) & 0xFF;
                                        packed |= b << (k * 8);
                                    }
                                }
                                store_u32(dst, row_off + gx * 4, packed);
                            }
                        }
                    }
                }
            }
        }
    }

    fn fill_pattern(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s & 0xFF) as u8
            })
            .collect()
    }

    fn assert_layout_bit_exact(desc: Desc, seed: u64) {
        let layout = Layout::new(&desc).expect("valid layout");
        let raw_len = (layout.size as usize).next_multiple_of(4);
        let tiled = fill_pattern(raw_len, seed);
        let slices = if desc.dimension == Dimension::Tex3d { 1 } else { layout.slices };
        for mip in 0..desc.mips {
            let m = &layout.mips[mip as usize];
            let row_bytes = m.width * desc.element_bytes;
            let row_pitch = row_bytes.next_multiple_of(256);
            let rows = m.height;
            let depth_pitch = row_pitch as usize * rows as usize;
            let total_bytes = depth_pitch * m.depth as usize;
            let dst_offset = if (mip & 1) == 1 { 512u64 } else { 0u64 };

            for slice in 0..slices {
                let mut cpu_out = vec![0xAAu8; dst_offset as usize + total_bytes];
                layout
                    .detile(
                        &tiled[..layout.size as usize],
                        mip,
                        slice,
                        &mut cpu_out[dst_offset as usize..],
                        row_pitch as usize,
                        depth_pitch,
                    )
                    .expect("CPU detile must succeed");

                let dispatch = plan_dispatch(&layout, mip, slice, dst_offset, row_pitch, rows, raw_len as u64)
                    .expect("GPU detile dispatch must plan cleanly");
                let mut gpu_out = vec![0x55u8; dst_offset as usize + total_bytes];
                simulate_shader(&dispatch, &tiled, &mut gpu_out);

                for z in 0..m.depth as usize {
                    for y in 0..m.height as usize {
                        let start = dst_offset as usize + z * depth_pitch + y * row_pitch as usize;
                        let end = start + row_bytes as usize;
                        assert_eq!(
                            &gpu_out[start..end],
                            &cpu_out[start..end],
                            "bit-exact mismatch for {desc:?} mip={mip} slice={slice} y={y} z={z}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn shader_source_structure_and_bindings_are_valid() {
        assert_eq!(size_of::<DetileConstants>(), 64);
        assert!(SHADER_SOURCE.contains("StructuredBuffer<uint> src : register(t0);"));
        assert!(SHADER_SOURCE.contains("RWStructuredBuffer<uint> dst : register(u0);"));
        assert!(SHADER_SOURCE.contains("cbuffer Params : register(b0)"));
        assert!(SHADER_SOURCE.contains("[numthreads(8, 8, 1)]"));
        assert!(SHADER_SOURCE.contains("void main(uint3 id : SV_DispatchThreadID)"));
    }

    #[test]
    fn shader_compiles_with_d3dcompile() {
        let res = crate::host::compile(SHADER_SOURCE, s!("main"), s!("cs_5_1"));
        match res {
            Ok(bytecode) => {
                assert!(bytecode.len() > 64, "compiled DXBC bytecode unexpectedly small: {} bytes", bytecode.len());
                assert_eq!(&bytecode[..4], b"DXBC", "expected DXBC container header");
            }
            // Ubuntu's stock Wine 9.0 d3dcompiler_47 (vkd3d 1.10) returns E_NOTIMPL
            // for every cs_5_1 shader; any actual syntax/compile error returns E_FAIL
            // and still fails this test. Native Windows / DXC validates cs_5_1/cs_6_0.
            Err(e) if crate::host::on_wine() && e.code() == windows::Win32::Foundation::E_NOTIMPL => {}
            Err(e) => panic!("RDNA2 GPU detile HLSL compute shader failed to compile via D3DCompile: {e:?}"),
        }
    }

    #[test]
    fn opt_in_flag_and_min_bytes_parsing() {
        assert!(!parse_opt_in(None));
        assert!(!parse_opt_in(Some("")));
        assert!(!parse_opt_in(Some("0")));
        assert!(!parse_opt_in(Some("off")));
        assert!(!parse_opt_in(Some("false")));
        assert!(parse_opt_in(Some("1")));
        assert!(parse_opt_in(Some(" 1 ")));
        assert!(parse_opt_in(Some("true")));
        assert!(parse_opt_in(Some("ON")));
        assert!(parse_opt_in(Some("yes")));

        assert_eq!(parse_min_bytes(None), DEFAULT_MIN_BYTES);
        assert_eq!(parse_min_bytes(Some("invalid")), DEFAULT_MIN_BYTES);
        assert_eq!(parse_min_bytes(Some("0")), 0);
        assert_eq!(parse_min_bytes(Some("65536")), 65536);
    }

    #[test]
    fn gpu_detile_shader_bit_exact_across_all_gta_formats_and_tile_modes() {
        let swizzles = [
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
        ];
        // All GTA VI DXGI format classes:
        // (1,1)=R8/A8, (2,1)=R16/RG8, (4,1)=RGBA8/R32/D32, (8,1)=RGBA16/RG32,
        // (16,1)=RGBA32, (8,4)=BC1/BC4, (16,4)=BC2/BC3/BC5/BC6H/BC7
        let formats = [(1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (8, 4), (16, 4)];
        let mut seed = 1u64;
        for swizzle in swizzles {
            for (element_bytes, block) in formats {
                // Power-of-two texture with full mip chain + mip tail
                assert_layout_bit_exact(
                    Desc {
                        dimension: Dimension::Tex2d,
                        width: 128,
                        height: 64,
                        depth: 2,
                        mips: 7,
                        element_bytes,
                        block,
                        samples: 1,
                        swizzle,
                    },
                    seed,
                );
                seed += 1;
                // Odd / non-power-of-two dimensions (exercises partial 1B/2B word packing & tail)
                assert_layout_bit_exact(
                    Desc {
                        dimension: Dimension::Tex2d,
                        width: 37,
                        height: 29,
                        depth: 1,
                        mips: 5,
                        element_bytes,
                        block,
                        samples: 1,
                        swizzle,
                    },
                    seed,
                );
                seed += 1;
            }
        }
    }

    #[test]
    fn gpu_detile_shader_bit_exact_for_cubemap_3d_thick_and_1d() {
        // Cubemap (6 slices) BC7 64KB_S
        assert_layout_bit_exact(
            Desc {
                dimension: Dimension::Tex2d,
                width: 128,
                height: 128,
                depth: 6,
                mips: 6,
                element_bytes: 16,
                block: 4,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            },
            0xC0BE,
        );
        // Thick 3D volumes (4KB_S and 64KB_S) across 1B, 2B, 4B, BC1, BC7
        for swizzle in [Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
            for (element_bytes, block) in [(1, 1), (2, 1), (4, 1), (8, 4), (16, 4)] {
                assert_layout_bit_exact(
                    Desc {
                        dimension: Dimension::Tex3d,
                        width: 32,
                        height: 24,
                        depth: 12,
                        mips: 4,
                        element_bytes,
                        block,
                        samples: 1,
                        swizzle,
                    },
                    0x3D00 + u64::from(swizzle.0) * 32 + u64::from(element_bytes),
                );
            }
        }
        // 1D texture array
        assert_layout_bit_exact(
            Desc {
                dimension: Dimension::Tex1d,
                width: 131,
                height: 1,
                depth: 3,
                mips: 5,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_4KB_S,
            },
            0x1D01,
        );
    }

    #[test]
    fn gpu_detile_shader_bit_exact_for_relocated_partial_mip_read() {
        let full = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth: 2,
            mips: 9,
            element_bytes: 16,
            block: 4,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .expect("valid BC7 array layout");
        let m0 = &full.mips[0];
        let mip0_start = full.slice_size + m0.offset;
        let mip0_len = u64::from(m0.pitch) * u64::from(m0.rows) * 16;
        let full_tiled = fill_pattern(full.size as usize, 0xABCD);
        let partial_bytes = &full_tiled[mip0_start as usize..(mip0_start + mip0_len) as usize];

        let mut relocated = full.clone();
        relocated.slices = 1;
        relocated.slice_size = mip0_len;
        relocated.size = mip0_len;
        for m in &mut relocated.mips {
            m.offset = 0;
        }

        let row_bytes = m0.width * 16;
        let row_pitch = row_bytes.next_multiple_of(256);
        let depth_pitch = row_pitch as usize * m0.height as usize;

        let mut cpu_out = vec![0u8; depth_pitch];
        full.detile(&full_tiled, 0, 1, &mut cpu_out, row_pitch as usize, depth_pitch)
            .expect("full CPU detile");

        let dispatch = plan_dispatch(&relocated, 0, 0, 0, row_pitch, m0.height, mip0_len)
            .expect("relocated GPU dispatch");
        let mut gpu_out = vec![0u8; depth_pitch];
        simulate_shader(&dispatch, partial_bytes, &mut gpu_out);

        for y in 0..m0.height as usize {
            let s = y * row_pitch as usize;
            assert_eq!(&gpu_out[s..s + row_bytes as usize], &cpu_out[s..s + row_bytes as usize]);
        }
    }

    #[test]
    fn linear_and_xor_layouts_fall_back_to_cpu() {
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_64KB_S_X, Swizzle::SW_64KB_D_X] {
            let layout = Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width: 64,
                height: 64,
                depth: 1,
                mips: 4,
                element_bytes: 16,
                block: 4,
                samples: 1,
                swizzle,
            })
            .expect("valid layout");
            assert!(plan_dispatch(&layout, 0, 0, 0, 256, 16, layout.size).is_none());
        }
    }
}

/// The Vulkan arm of [`record`] (lane P6): the same dispatches through
/// `larp_rhi_tex::Detiler`, whose SPIR-V is made from this file's HLSL with
/// only the bindings rewritten (root SRV/UAV as buffer addresses in push
/// data). `src` and `dst` are device addresses. False without a Vulkan
/// device or if the pipeline could not be made (the caller detiles on the CPU).
#[cfg(feature = "vulkan")]
#[allow(dead_code)]
pub(crate) fn record_vk(
    list: &mut larp_rhi::vk::List,
    src: u64,
    dst: u64,
    dispatches: &[Dispatch],
    dst_bytes: u64,
) -> bool {
    use larp_rhi::vk::VkDevice;
    static DETILER: OnceLock<Option<larp_rhi_tex::Detiler<VkDevice>>> = OnceLock::new();
    let Some(det) = DETILER
        .get_or_init(|| {
            let dev = crate::host_handle::vk_device()?;
            larp_rhi_tex::Detiler::new(&**dev)
                .inspect_err(|e| tracing::warn!(error = %e, "gpu_detile: no Vulkan detile pipeline (CPU detiling)"))
                .ok()
        })
        .as_ref()
    else {
        return false;
    };
    let d: Vec<larp_rhi_tex::Dispatch> = dispatches
        .iter()
        .map(|d| {
            let c = d.constants;
            larp_rhi_tex::Dispatch {
                constants: [
                    c.src_base,
                    c.src_slice_size,
                    c.dst_base,
                    c.dst_row_pitch,
                    c.dst_depth_pitch,
                    c.width,
                    c.height,
                    c.depth,
                    c.pitch_blocks,
                    c.tail_xy,
                    c.pack_dims,
                    c.pack_mode,
                    c.x_bits,
                    c.y_bits,
                    c.z_bits,
                    c.linear_words_x,
                ],
                groups: d.groups,
            }
        })
        .collect();
    det.record(list, src, dst, &d);
    DISPATCHES.fetch_add(dispatches.len() as u64, Relaxed);
    GPU_BYTES.fetch_add(dst_bytes, Relaxed);
    true
}

/// The Vulkan arm of [`alloc_scratch`]: a card buffer of `bytes` the
/// detiler writes and copies read.
#[cfg(feature = "vulkan")]
#[allow(dead_code)]
pub(crate) fn alloc_scratch_vk(bytes: u64) -> Option<larp_rhi::vk::Buffer> {
    use larp_rhi::{BufferDesc, BufferUsage, Device, MemKind, Placement};
    let dev = crate::host_handle::vk_device()?;
    dev.create_buffer(
        &BufferDesc {
            size: bytes.max(4),
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            mem: MemKind::Device,
        },
        Placement::Committed,
    )
    .ok()
}

#[cfg(all(test, feature = "vulkan"))]
mod vk_tests {
    /// The constants' order in the Vulkan push block is the struct's.
    #[test]
    fn detile_constants_are_sixteen_words_in_order() {
        assert_eq!(std::mem::offset_of!(super::DetileConstants, src_base), 0);
        assert_eq!(
            std::mem::offset_of!(super::DetileConstants, linear_words_x),
            60
        );
        assert_eq!(std::mem::offset_of!(super::DetileConstants, pack_dims), 40);
    }
}
