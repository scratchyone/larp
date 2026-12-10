//! Lane P6's part of P3's `VkWorld` (`draw::vk_sink`): render and depth
//! targets and resolve/clear operands as `larp_rhi::TextureView`s of the
//! Vulkan host textures (feature `vulkan`).
//!
//! The views come from the same D3D12 descriptions the D3D12 path makes its
//! views with (`crate::vk_views`), so a target names the same format, plane,
//! mip and layers on both backends. Title resource → host texture is a
//! function the world is made with (the resource side, P5's, owns the host
//! textures; until it has a Vulkan arm, nothing resolves and the hooks skip).

use larp_rhi::TextureView;
use larp_rhi::vk::{Texture, VkDevice};

use crate::descriptor::RtvRecord;
use crate::object::This;

/// The host texture of a title resource, alive while the resource is.
pub(crate) type HostTextureOf = fn(This) -> Option<&'static Texture>;

pub(crate) struct Targets {
    pub(crate) host_texture: HostTextureOf,
}

fn extent(t: &Texture, mip: u32) -> (u32, u32) {
    let m = mip.min(t.desc.mips.saturating_sub(1));
    ((t.desc.width >> m).max(1), (t.desc.height >> m).max(1))
}

impl Targets {
    /// `VkWorld::target`.
    pub(crate) fn target(&self, record: &RtvRecord) -> Option<(TextureView<'static, VkDevice>, u32, u32)> {
        let texture = (self.host_texture)(record.resource)?;
        let parts = crate::vk_views::rtv(&record.desc()?)?;
        let (w, h) = extent(texture, parts.mip);
        Some((parts.of(texture), w, h))
    }

    /// `VkWorld::depth`: the view of both planes, its size, and whether it
    /// is read-only. Only a view that writes neither plane is read-only (the
    /// RHI's depth target has one flag; a view writing one plane keeps the
    /// writable layout so no write is lost).
    pub(crate) fn depth(&self, record: &RtvRecord) -> Option<(TextureView<'static, VkDevice>, u32, u32, bool)> {
        let texture = (self.host_texture)(record.resource)?;
        let parts = crate::vk_views::dsv(&record.depth_desc()?)?;
        let (w, h) = extent(texture, parts.mip);
        let read_only = parts.read_only.0 && (parts.read_only.1 || !texture.desc.format.has_stencil());
        Some((parts.of(texture), w, h, read_only))
    }

    /// `VkWorld::texture` (clears and resolves): one mip and layer of a host
    /// texture, in its own format.
    pub(crate) fn texture<'a>(&self, host: &'a Texture, mip: u32, layer: u32) -> TextureView<'a, VkDevice> {
        TextureView::target(host, mip, layer)
    }
}

/// The one `VkWorld` (`draw::vk_sink::set_world`): each lane's part, each
/// method delegating to the part that answers it. Parts left `None` make
/// the hooks that need them skip. P4, P5 and V2 add their parts here.
#[derive(Default)]
pub(crate) struct World {
    /// P6: targets, clear and resolve operands.
    pub(crate) targets: Option<Targets>,
}

impl crate::draw::vk_sink::VkWorld for World {
    fn target(&self, record: &RtvRecord) -> Option<(TextureView<'_, VkDevice>, u32, u32)> {
        self.targets.as_ref()?.target(record)
    }

    fn depth(&self, record: &RtvRecord) -> Option<(TextureView<'_, VkDevice>, u32, u32, bool)> {
        self.targets.as_ref()?.depth(record)
    }

    // `texture` (resolves) takes the D3D12 resource; it needs the host
    // texture handle (`HostTexture::Vk`) to answer on Vulkan: left at its
    // default until the hook passes a `HostTexture` (asked of P3).
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_world_resolves_nothing() {
        let w = World::default();
        assert!(w.targets.is_none());
    }
}
