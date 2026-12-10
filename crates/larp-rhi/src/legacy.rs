//! The title's (and larp's) legacy D3D12 resource states as the RHI's
//! enhanced-barrier intent: the stages, accesses and texture layout a state
//! means. A legacy transition `before -> after` is then one barrier
//! `(stage, access, layout)(before) -> (stage, access, layout)(after)`, which
//! the vk backend turns into a VkImageMemoryBarrier2.
//!
//! Combined read states (GENERIC_READ, SRV + copy source, ...) have no
//! single optimal Vulkan layout, so they map to `Common` (GENERAL), which every
//! access may use. That never changes contents, only possibly speed.

use crate::{Access, Layout, Stage};

pub mod bits {
    pub const COMMON: u32 = 0;
    pub const VERTEX_AND_CONSTANT_BUFFER: u32 = 0x1;
    pub const INDEX_BUFFER: u32 = 0x2;
    pub const RENDER_TARGET: u32 = 0x4;
    pub const UNORDERED_ACCESS: u32 = 0x8;
    pub const DEPTH_WRITE: u32 = 0x10;
    pub const DEPTH_READ: u32 = 0x20;
    pub const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    pub const PIXEL_SHADER_RESOURCE: u32 = 0x80;
    pub const STREAM_OUT: u32 = 0x100;
    pub const INDIRECT_ARGUMENT: u32 = 0x200;
    pub const COPY_DEST: u32 = 0x400;
    pub const COPY_SOURCE: u32 = 0x800;
    pub const RESOLVE_DEST: u32 = 0x1000;
    pub const RESOLVE_SOURCE: u32 = 0x2000;
    pub const RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x40_0000;
    pub const SHADING_RATE_SOURCE: u32 = 0x100_0000;
    pub const GENERIC_READ: u32 = 0x1 | 0x2 | 0x40 | 0x80 | 0x200 | 0x800;
}

/// What a legacy state means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Intent {
    pub stage: Stage,
    pub access: Access,
    pub layout: Layout,
}

/// A state the translation does not take (stream out, video, ray-tracing
/// structures as textures, a shading-rate source mixed with other states).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsupported(pub u32);

/// The intent of legacy state `state` for a texture.
pub fn texture(state: u32) -> Result<Intent, Unsupported> {
    use bits::*;
    if state == SHADING_RATE_SOURCE {
        return Ok(Intent {
            stage: Stage::SHADING_RATE,
            access: Access::SHADING_RATE_SOURCE,
            layout: Layout::ShadingRate,
        });
    }
    if state & (STREAM_OUT | RAYTRACING_ACCELERATION_STRUCTURE | SHADING_RATE_SOURCE) != 0
        || state & !0x3fff != 0
    {
        return Err(Unsupported(state));
    }
    if state == COMMON {
        // COMMON (and PRESENT, the same bits): any access, decays and promotes
        // implicitly on D3D12. GENERAL on Vulkan holds for every access.
        return Ok(Intent {
            stage: Stage::ALL,
            access: Access::COMMON,
            layout: Layout::Common,
        });
    }
    let mut stage = Stage::NONE;
    let mut access = Access::NONE;
    let table: [(u32, Stage, Access); 13] = [
        (
            VERTEX_AND_CONSTANT_BUFFER,
            Stage::VERTEX_SHADING
                .union(Stage::PIXEL_SHADING)
                .union(Stage::COMPUTE_SHADING),
            Access::CONSTANT_BUFFER,
        ),
        (INDEX_BUFFER, Stage::INDEX_INPUT, Access::INDEX_BUFFER),
        (RENDER_TARGET, Stage::RENDER_TARGET, Access::RENDER_TARGET),
        (
            UNORDERED_ACCESS,
            Stage::ALL_SHADING,
            Access::UNORDERED_ACCESS,
        ),
        (DEPTH_WRITE, Stage::DEPTH_STENCIL, Access::DEPTH_WRITE),
        (DEPTH_READ, Stage::DEPTH_STENCIL, Access::DEPTH_READ),
        (
            NON_PIXEL_SHADER_RESOURCE,
            Stage::VERTEX_SHADING.union(Stage::COMPUTE_SHADING),
            Access::SHADER_RESOURCE,
        ),
        (
            PIXEL_SHADER_RESOURCE,
            Stage::PIXEL_SHADING,
            Access::SHADER_RESOURCE,
        ),
        (
            INDIRECT_ARGUMENT,
            Stage::EXECUTE_INDIRECT,
            Access::INDIRECT_ARGUMENT,
        ),
        (COPY_DEST, Stage::COPY, Access::COPY_DEST),
        (COPY_SOURCE, Stage::COPY, Access::COPY_SOURCE),
        // Resolves are transfer operations on Vulkan (vkCmdResolveImage).
        (RESOLVE_DEST, Stage::COPY, Access::COPY_DEST),
        (RESOLVE_SOURCE, Stage::COPY, Access::COPY_SOURCE),
    ];
    for (bit, s, a) in table {
        if state & bit != 0 {
            stage |= s;
            access |= a;
        }
    }
    let layout = layout_of(state);
    Ok(Intent {
        stage,
        access,
        layout,
    })
}

fn layout_of(state: u32) -> Layout {
    use bits::*;
    const SRV: u32 = NON_PIXEL_SHADER_RESOURCE | PIXEL_SHADER_RESOURCE;
    // States that need a layout of their own: alone, they get it.
    match state {
        RENDER_TARGET => Layout::RenderTarget,
        UNORDERED_ACCESS => Layout::UnorderedAccess,
        DEPTH_WRITE => Layout::DepthWrite,
        COPY_DEST | RESOLVE_DEST => Layout::CopyDest,
        COPY_SOURCE | RESOLVE_SOURCE => Layout::CopySource,
        // Depth read, alone or with shader reads: the read-only depth layout,
        // which shaders may sample.
        s if s & DEPTH_READ != 0 && s & !(DEPTH_READ | SRV) == 0 => Layout::DepthRead,
        s if s & SRV != 0 && s & !SRV == 0 => Layout::ShaderResource,
        // DEPTH_WRITE with DEPTH_READ is invalid on D3D12; anything combined
        // (GENERIC_READ, SRV + copy source, UAV + other bits): GENERAL.
        _ => Layout::Common,
    }
}

/// A UAV barrier (D3D12_RESOURCE_UAV_BARRIER): writes by shaders made
/// visible to shaders, layout unchanged.
pub fn uav() -> (Intent, Intent) {
    let i = Intent {
        stage: Stage::ALL_SHADING,
        access: Access::UNORDERED_ACCESS,
        layout: Layout::UnorderedAccess,
    };
    (i, i)
}

/// An aliasing barrier's `after` side: everything before finished, the
/// contents of the resource that becomes active are undefined (the
/// barrier's `discard` is set and `before` is `Undefined`).
pub fn aliasing() -> Intent {
    Intent {
        stage: Stage::ALL,
        access: Access::NONE,
        layout: Layout::Undefined,
    }
}

#[cfg(test)]
mod tests {
    use super::bits::*;
    use super::*;

    #[test]
    fn single_states_get_their_own_layouts() {
        assert_eq!(texture(RENDER_TARGET).unwrap().layout, Layout::RenderTarget);
        assert_eq!(
            texture(UNORDERED_ACCESS).unwrap().layout,
            Layout::UnorderedAccess
        );
        assert_eq!(texture(DEPTH_WRITE).unwrap().layout, Layout::DepthWrite);
        assert_eq!(texture(COPY_DEST).unwrap().layout, Layout::CopyDest);
        assert_eq!(texture(RESOLVE_SOURCE).unwrap().layout, Layout::CopySource);
        assert_eq!(
            texture(PIXEL_SHADER_RESOURCE).unwrap().layout,
            Layout::ShaderResource
        );
        assert_eq!(
            texture(COMMON).unwrap(),
            Intent {
                stage: Stage::ALL,
                access: Access::COMMON,
                layout: Layout::Common
            }
        );
    }

    #[test]
    fn combined_reads() {
        let srv = NON_PIXEL_SHADER_RESOURCE | PIXEL_SHADER_RESOURCE;
        assert_eq!(texture(srv).unwrap().layout, Layout::ShaderResource);
        let d = texture(DEPTH_READ | srv).unwrap();
        assert_eq!(d.layout, Layout::DepthRead);
        assert!(
            d.access
                .contains(Access::DEPTH_READ | Access::SHADER_RESOURCE)
        );
        assert!(
            d.stage
                .contains(Stage::DEPTH_STENCIL | Stage::PIXEL_SHADING | Stage::COMPUTE_SHADING)
        );
        // GENERIC_READ and SRV + copy source have no single read-only layout.
        assert_eq!(texture(GENERIC_READ).unwrap().layout, Layout::Common);
        assert_eq!(texture(srv | COPY_SOURCE).unwrap().layout, Layout::Common);
        assert!(texture(STREAM_OUT).is_err());
        assert_eq!(texture(SHADING_RATE_SOURCE).unwrap().layout, Layout::ShadingRate);
        assert!(texture(0x80_0000).is_err());
    }
}
