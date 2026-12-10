//! Clears with D3D12's exact results on Vulkan.
//!
//! - `ClearUnorderedAccessViewUint` writes the low bits of each value into
//!   each channel, whatever the format (no conversion). On Vulkan the clear
//!   goes through the format's UINT twin ([`crate::table::uint_twin`]): a
//!   per-channel twin (R8G8B8A8_UNORM through R8G8B8A8_UINT) with the
//!   values masked, or, for packed formats (R11G11B10, B5G6R5, BGRA8, ...),
//!   the texel packed on the CPU and written through R32_UINT / R16_UINT.
//!   The image plan puts the twin in the image's format list
//!   ([`crate::image::plan`]).
//! - `ClearRenderTargetView` on an integer format converts each float as
//!   vkd3d-proton does (NaN and negatives to 0, saturate at the channel's
//!   maximum, truncate).
//! - Float clears of float, UNORM, SNORM and sRGB formats pass the floats to
//!   Vulkan, which converts them in hardware as D3D12 does. Unverified on
//!   NVIDIA: see the windy check list in the lane handoff.

use ash::vk;

use crate::table::{self, Kind};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value {
    Float([f32; 4]),
    Uint([u32; 4]),
}

/// How to clear: through which view format, with which Vulkan value.
#[derive(Clone, Copy)]
pub struct Clear {
    /// DXGI format of the view to clear through (the view's own, or its UINT twin).
    pub format: u32,
    pub vk_format: vk::Format,
    pub value: vk::ClearColorValue,
}

impl std::fmt::Debug for Clear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Clear")
            .field("format", &self.format)
            .field("vk_format", &self.vk_format)
            .field("bits", &bits(&self.value))
            .finish()
    }
}

/// A clear value's raw words, for comparing.
pub fn bits(v: &vk::ClearColorValue) -> [u32; 4] {
    // SAFETY: every member of the union is 16 plain bytes.
    unsafe { v.uint32 }
}

fn mask(bits: u32) -> u32 {
    if bits >= 32 {
        u32::MAX
    } else {
        (1u32 << bits) - 1
    }
}

/// The clear of a UAV of `format` (a host DXGI format) with `value`.
pub fn uav(format: u32, value: Value) -> Option<Clear> {
    let info = table::info(format)?;
    match value {
        Value::Uint(v) => {
            let twin = table::uint_twin(format)?;
            let channel = table::channel_bits(format)?;
            let words = if table::twin_is_per_channel(format) {
                [0, 1, 2, 3].map(|i| v[i] & mask(channel[i]))
            } else {
                let off = table::packed_offsets(format)?;
                let mut t = 0u32;
                for i in 0..4 {
                    if channel[i] != 0 {
                        t |= (v[i] & mask(channel[i])) << off[i];
                    }
                }
                [t, 0, 0, 0]
            };
            Some(Clear {
                format: twin,
                vk_format: table::info(twin)?.vk,
                value: vk::ClearColorValue { uint32: words },
            })
        }
        Value::Float(f) => float(format, &info, f),
    }
}

/// The clear of a render target of `format` with `color`.
pub fn rtv(format: u32, color: [f32; 4]) -> Option<Clear> {
    let info = table::info(format)?;
    float(format, &info, color)
}

fn float(format: u32, info: &table::Info, f: [f32; 4]) -> Option<Clear> {
    let channel = table::channel_bits(format).unwrap_or([32; 4]);
    let value = match info.kind {
        Kind::Uint => vk::ClearColorValue {
            uint32: [0, 1, 2, 3].map(|i| float_to_uint(f[i], mask(channel[i].max(1)))),
        },
        Kind::Sint => vk::ClearColorValue {
            int32: [0, 1, 2, 3].map(|i| {
                let b = channel[i].max(1);
                let (lo, hi) = if b >= 32 {
                    (i32::MIN, i32::MAX)
                } else {
                    (-(1i32 << (b - 1)), (1i32 << (b - 1)) - 1)
                };
                float_to_sint(f[i], lo, hi)
            }),
        },
        Kind::Typeless | Kind::Depth | Kind::DepthPlane | Kind::StencilPlane => return None,
        _ => vk::ClearColorValue { float32: f },
    };
    Some(Clear {
        format,
        vk_format: info.vk,
        value,
    })
}

/// vkd3d-proton's `clamp_float_to_uint32`: NaN and negatives to 0, values at
/// or past the maximum to it, else truncated.
pub fn float_to_uint(v: f32, max: u32) -> u32 {
    let v = if v >= 0.0 { v } else { 0.0 };
    if v >= max as f32 { max } else { v as u32 }
}

/// The signed twin: NaN to 0, clamped to `lo..=hi`, truncated.
pub fn float_to_sint(v: f32, lo: i32, hi: i32) -> i32 {
    if v.is_nan() {
        return 0;
    }
    if v <= lo as f32 {
        lo
    } else if v >= hi as f32 {
        hi
    } else {
        v as i32
    }
}

/// A depth-stencil clear, as Vulkan takes it (D3D12 clamps nothing; neither
/// does vkCmdClearDepthStencilImage for a value in 0..=1, the only values
/// D3D12 allows on UNORM depth).
pub fn depth(depth: f32, stencil: u8) -> vk::ClearDepthStencilValue {
    vk::ClearDepthStencilValue {
        depth,
        stencil: u32::from(stencil),
    }
}
