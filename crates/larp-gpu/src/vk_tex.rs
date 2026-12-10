//! The Vulkan arms of lane P6's host calls (feature `vulkan`): what the D3D12
//! path asks the host device about textures, answered for a Vulkan host.
//!
//! - [`footprints`] is `GetCopyableFootprints` with the same numbers
//!   (`larp_vkfmt::footprint`: D3D12's rule as vkd3d-proton checks it against
//!   NVIDIA's and WARP's drivers), so the layer's upload and readback buffers
//!   keep their layout on either backend;
//! - [`texture_desc`] is a D3D12 texture description as `larp_rhi::TextureDesc`;
//! - [`allocation_bytes`] is `GetResourceAllocationInfo` (`texture_footprint`
//!   of the image the description is made as).

use larp_rhi::{Casts, Device, Format, TextureDesc, TextureDim, TextureUsage};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// Whether the host is Vulkan.
pub(crate) fn on() -> bool {
    crate::host_handle::backend() == crate::host_handle::Backend::Vulkan
}

/// Mip levels a description has (0: the full chain).
fn mips(d: &D3D12_RESOURCE_DESC) -> u32 {
    match d.MipLevels {
        0 => {
            let depth = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                u64::from(d.DepthOrArraySize)
            } else {
                1
            };
            64 - d
                .Width
                .max(u64::from(d.Height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

fn vk_desc(d: &D3D12_RESOURCE_DESC) -> Option<larp_vkfmt::footprint::Desc> {
    if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        || d.Dimension == D3D12_RESOURCE_DIMENSION_UNKNOWN
    {
        return None;
    }
    Some(larp_vkfmt::footprint::Desc {
        format: d.Format.0 as u32,
        dim3: d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        width: u32::try_from(d.Width).ok()?,
        height: d.Height.max(1),
        depth_or_layers: u32::from(d.DepthOrArraySize).max(1),
        mips: mips(d),
    })
}

/// `GetCopyableFootprints(d, first, count, base)`: the footprints, rows, row
/// bytes and total bytes. `None` where D3D12 would answer `u64::MAX` (a
/// buffer, a range past the texture, a format with no copy layout).
pub(crate) fn footprints(
    d: &D3D12_RESOURCE_DESC,
    first: u32,
    count: u32,
    base: u64,
) -> Option<(
    Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    Vec<u32>,
    Vec<u64>,
    u64,
)> {
    let (placed, total) = larp_vkfmt::footprint::copyable(&vk_desc(d)?, first, count, base)?;
    let mut f = Vec::with_capacity(placed.len());
    let mut rows = Vec::with_capacity(placed.len());
    let mut row_bytes = Vec::with_capacity(placed.len());
    for p in placed {
        f.push(D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: p.offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(p.format as i32),
                Width: p.width,
                Height: p.height,
                Depth: p.depth,
                RowPitch: p.row_pitch,
            },
        });
        rows.push(p.rows);
        row_bytes.push(p.row_bytes);
    }
    Some((f, rows, row_bytes, total))
}

/// A D3D12 texture description (the host's, after `resource::pc_format` and
/// the stand-ins) as the RHI's, with `casts` its castable formats.
pub(crate) fn texture_desc(d: &D3D12_RESOURCE_DESC, casts: &[u32]) -> Option<TextureDesc> {
    let dim = match d.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => TextureDim::D1,
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => TextureDim::D2,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => TextureDim::D3,
        _ => return None,
    };
    let f = d.Flags;
    let mut usage = TextureUsage::COPY_SRC | TextureUsage::COPY_DST;
    if f.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0 {
        usage |= TextureUsage::SAMPLED;
    }
    if f.0 & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 != 0 {
        usage |= TextureUsage::RENDER_TARGET;
    }
    if f.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0 {
        usage |= TextureUsage::DEPTH_STENCIL;
    }
    if f.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 {
        usage |= TextureUsage::STORAGE;
    }
    let casts: Vec<Format> = casts.iter().map(|&c| Format::Dxgi(c)).collect();
    Some(TextureDesc {
        dim,
        format: Format::Dxgi(d.Format.0 as u32),
        width: u32::try_from(d.Width).ok()?,
        height: d.Height.max(1),
        depth_or_layers: u32::from(d.DepthOrArraySize).max(1),
        mips: mips(d),
        usage,
        samples: d.SampleDesc.Count.max(1),
        cube: false,
        casts: Casts::of(&casts),
    })
}

/// `GetResourceAllocationInfo(0, [d]).SizeInBytes` on the Vulkan host: the
/// bytes of the image `d` is made as. `None` without a Vulkan device or for
/// a description that makes no texture.
pub(crate) fn allocation_bytes(d: &D3D12_RESOURCE_DESC) -> Option<u64> {
    let dev = crate::host_handle::vk_device()?;
    let desc = texture_desc(d, &[])?;
    Some(dev.texture_footprint(&desc).0)
}

/// `D3D12_OPTIONS8.UnalignedBlockTexturesSupported` on Vulkan: always. A
/// block-compressed image's extent need not be a multiple of the block.
pub(crate) const UNALIGNED_BLOCKS: bool = true;

/// `TiledResourcesTier >= 4`'s Vulkan answer for `tiled_mips`: sparse
/// residency of 2D images (`Caps::sparse_textures`).
pub(crate) fn reserved_textures() -> bool {
    crate::host_handle::vk_device().is_some_and(|d| d.caps().sparse_textures.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn tex(
        format: DXGI_FORMAT,
        dim: D3D12_RESOURCE_DIMENSION,
        w: u64,
        h: u32,
        d: u16,
        mips: u16,
    ) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: dim,
            Width: w,
            Height: h,
            DepthOrArraySize: d,
            MipLevels: mips,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        }
    }

    #[test]
    fn footprints_are_d3d12_shaped() {
        // vkd3d-proton's planar case: 130x119, 2 layers, 3 mips, D24S8.
        let d = tex(
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            130,
            119,
            2,
            3,
        );
        let (f, rows, row_bytes, total) = footprints(&d, 0, 12, 0).unwrap();
        assert_eq!(
            (
                f[0].Footprint.Format,
                f[0].Footprint.RowPitch,
                rows[0],
                row_bytes[0]
            ),
            (DXGI_FORMAT_R32_TYPELESS, 1024, 119, 520)
        );
        assert_eq!(
            (f[6].Footprint.Format, f[6].Footprint.RowPitch),
            (DXGI_FORMAT_R8_TYPELESS, 512)
        );
        let last = f[11];
        assert_eq!(
            total,
            last.Offset
                + u64::from(rows[11] - 1) * u64::from(last.Footprint.RowPitch)
                + row_bytes[11]
        );
        // A base offset moves every footprint, and 0 mips is the full chain.
        let d = tex(
            DXGI_FORMAT_BC1_UNORM,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            37,
            19,
            1,
            0,
        );
        let (f, rows, _, _) = footprints(&d, 0, 6, 1000).unwrap();
        assert_eq!(
            (f.len(), f[0].Offset, f[0].Footprint.Width, rows[0]),
            (6, 1000, 40, 5)
        );
        assert!(footprints(&d, 5, 2, 0).is_none());
        let b = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 64,
            ..Default::default()
        };
        assert!(footprints(&b, 0, 1, 0).is_none());
    }

    #[test]
    fn descriptions_carry_usage_samples_and_casts() {
        let mut d = tex(
            DXGI_FORMAT_R32_UINT,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            64,
            32,
            6,
            1,
        );
        d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let t = texture_desc(&d, &[67]).unwrap();
        assert_eq!(
            (t.format, t.depth_or_layers, t.samples, t.casts.as_slice()),
            (Format::Dxgi(42), 6, 1, &[Format::Dxgi(67)][..])
        );
        assert!(
            t.usage
                .contains(TextureUsage::STORAGE | TextureUsage::SAMPLED)
        );
        d.Flags =
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
        d.Format = DXGI_FORMAT_D32_FLOAT;
        let t = texture_desc(&d, &[]).unwrap();
        assert!(
            t.usage.contains(TextureUsage::DEPTH_STENCIL)
                && !t.usage.contains(TextureUsage::SAMPLED)
        );
    }
}
