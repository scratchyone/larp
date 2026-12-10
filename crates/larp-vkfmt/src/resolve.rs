//! Resolves (ResolveSubresource / ResolveSubresourceRegion) on Vulkan.
//!
//! D3D12 resolves colour by averaging (float, UNORM, SNORM, sRGB formats
//! only) and, with ResolveSubresourceRegion, depth by min, max or average.
//! On Vulkan:
//! - a colour average whose view format is the image's own is
//!   vkCmdResolveImage (same formats on both sides, as D3D12 requires);
//! - a colour average through another format of a castable image, and every
//!   depth or stencil resolve, is a dynamic-rendering pass with a resolve
//!   attachment (VK_KHR_depth_stencil_resolve modes MIN / MAX / SAMPLE_ZERO;
//!   Vulkan has no average depth resolve, so that one needs a shader).

use ash::vk;

use crate::table::{self, Kind};

/// D3D12_RESOLVE_MODE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Decompress,
    Min,
    Max,
    Average,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// Nothing to do: Vulkan images are never compressed in a way the title sees.
    Nothing,
    /// vkCmdResolveImage.
    ResolveImage,
    /// A dynamic-rendering resolve attachment with this mode.
    Attachment(vk::ResolveModeFlags),
    /// A compute or pixel shader (average of depth samples).
    Shader,
    /// D3D12 doesn't allow it (integer formats).
    Invalid,
}

/// How to resolve an image of `image` (host DXGI) through view format `view` (0 = own).
pub fn how(image: u32, view: u32, mode: Mode) -> How {
    if mode == Mode::Decompress {
        return How::Nothing;
    }
    let Some(img) = table::info(image) else {
        return How::Invalid;
    };
    let v = if view == 0 {
        img
    } else {
        match table::info(view) {
            Some(v) => v,
            None => return How::Invalid,
        }
    };
    if img.is_depth() || v.is_depth() {
        return match mode {
            Mode::Min => How::Attachment(vk::ResolveModeFlags::MIN),
            Mode::Max => How::Attachment(vk::ResolveModeFlags::MAX),
            _ => How::Shader,
        };
    }
    // Colour min / max (ResolveSubresourceRegion): Vulkan colour resolve
    // attachments only average or take sample 0.
    if mode != Mode::Average {
        return How::Shader;
    }
    match v.kind {
        Kind::Uint | Kind::Sint | Kind::Typeless => How::Invalid,
        _ if v.vk == img.vk => How::ResolveImage,
        _ => How::Attachment(vk::ResolveModeFlags::AVERAGE),
    }
}
