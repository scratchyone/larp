//! D3D12's copyable footprints without a D3D12 device, and footprint copies
//! as Vulkan buffer-image copies.
//!
//! `larp-gpu` lays its upload and readback buffers out with
//! `GetCopyableFootprints` (mips, texevents, texture, the depth twins). The
//! Vulkan backend must place the same bytes at the same offsets, so the
//! rule here is D3D12's, as vkd3d-proton implements it and checks it
//! against NVIDIA's and WARP's drivers (`d3d12_device_GetCopyableFootprints1`,
//! test_get_copyable_footprints_planar): rows 256-byte aligned (512 for
//! depth-stencil, `256 * planes`), subresources 512-byte aligned, a
//! subresource's size ending at its last row's bytes, not its pitch.

use ash::vk;

use crate::table;

pub const PITCH_ALIGNMENT: u64 = 256;
pub const PLACEMENT_ALIGNMENT: u64 = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Desc {
    /// Host DXGI format of the resource.
    pub format: u32,
    pub dim3: bool,
    pub width: u32,
    pub height: u32,
    pub depth_or_layers: u32,
    pub mips: u32,
}

/// D3D12_PLACED_SUBRESOURCE_FOOTPRINT, with the row count and row size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    pub offset: u64,
    /// The footprint's DXGI format (the plane's for depth-stencil).
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
    pub rows: u32,
    pub row_bytes: u64,
    /// Subresource index, and its plane, mip and layer.
    pub index: u32,
    pub plane: u32,
    pub mip: u32,
    pub layer: u32,
}

/// Planes of a format: (footprint DXGI format, block texels, bytes per block).
fn planes(format: u32) -> Option<Vec<(u32, u32, u32)>> {
    let i = table::info(format)?;
    Some(
        if i.aspects() == (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
            // Depth as R32 typeless (D24 in the low 24 bits of 4 bytes, as both
            // APIs copy it), stencil as R8 typeless.
            vec![(39, 1, 4), (60, 1, 1)]
        } else {
            vec![(format, i.block, i.bytes)]
        },
    )
}

fn align(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// GetCopyableFootprints: the footprints of subresources `first..first+count`
/// placed from `base`, and the total bytes. `None` for a format Vulkan lacks
/// or a range past the resource.
pub fn copyable(desc: &Desc, first: u32, count: u32, base: u64) -> Option<(Vec<Placed>, u64)> {
    let planes = planes(desc.format)?;
    let layers = if desc.dim3 {
        1
    } else {
        desc.depth_or_layers.max(1)
    };
    let per_plane = desc.mips * layers;
    let all = per_plane * planes.len() as u32;
    if first >= all || count > all - first {
        return None;
    }
    let n_planes = planes.len() as u64;
    let mut out = Vec::with_capacity(count as usize);
    let (mut offset, mut total) = (0u64, 0u64);
    for index in first..first + count {
        let plane = index / per_plane;
        let mip = index % desc.mips;
        let layer = (index % per_plane) / desc.mips;
        let (pf, block, bytes) = planes[plane as usize];
        let block = u64::from(block);
        let w = align(u64::from((desc.width >> mip).max(1)), block);
        let h = align(u64::from((desc.height >> mip).max(1)), block);
        let d = if desc.dim3 {
            u64::from((desc.depth_or_layers >> mip).max(1))
        } else {
            1
        };
        let rows = h / block;
        let row_bytes = w / block * u64::from(bytes);
        let row_pitch = align(row_bytes, PITCH_ALIGNMENT * n_planes);
        let mut size = rows.saturating_sub(1) * row_pitch + row_bytes;
        size += d.saturating_sub(1) * align(size, PITCH_ALIGNMENT * n_planes);
        out.push(Placed {
            offset: base + offset,
            format: pf,
            width: w as u32,
            height: h as u32,
            depth: d as u32,
            row_pitch: row_pitch as u32,
            rows: rows as u32,
            row_bytes,
            index,
            plane,
            mip,
            layer,
        });
        total = offset + size;
        offset = align(total, PLACEMENT_ALIGNMENT);
    }
    Some((out, total))
}

/// The Vulkan copies that move a footprint's bytes (buffer side) to or from
/// its subresource (image side), for a box of `width x height x depth`
/// texels at `(x, y, z)` of the subresource and the footprint at `p`.
///
/// One region when the row pitch is a whole number of texel blocks (every
/// format but the 12-byte R32G32B32 ones); otherwise one region per row,
/// since Vulkan's buffer row length is counted in texels.
pub fn regions(
    desc: &Desc,
    p: &Placed,
    (x, y, z): (u32, u32, u32),
    (width, height, depth): (u32, u32, u32),
) -> Option<Vec<vk::BufferImageCopy>> {
    let planes = planes(desc.format)?;
    let (_, block, bytes) = planes[p.plane as usize];
    let info = table::info(desc.format)?;
    let aspect = if info.aspects() == vk::ImageAspectFlags::COLOR {
        vk::ImageAspectFlags::COLOR
    } else if p.plane == 0 {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::STENCIL
    };
    let sub = vk::ImageSubresourceLayers {
        aspect_mask: aspect,
        mip_level: p.mip,
        base_array_layer: p.layer,
        layer_count: 1,
    };
    let pitch = p.row_pitch;
    if pitch.is_multiple_of(bytes) {
        return Some(vec![vk::BufferImageCopy {
            buffer_offset: p.offset,
            buffer_row_length: pitch / bytes * block,
            buffer_image_height: p.height,
            image_subresource: sub,
            image_offset: vk::Offset3D {
                x: x as i32,
                y: y as i32,
                z: z as i32,
            },
            image_extent: vk::Extent3D {
                width,
                height,
                depth,
            },
        }]);
    }
    // Rows one by one; each row starts at its pitch, slices at rows * pitch.
    let mut out = Vec::new();
    let block_rows = height.div_ceil(block);
    for s in 0..depth {
        for r in 0..block_rows {
            out.push(vk::BufferImageCopy {
                buffer_offset: p.offset
                    + u64::from(s) * u64::from(p.rows) * u64::from(pitch)
                    + u64::from(r) * u64::from(pitch),
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: sub,
                image_offset: vk::Offset3D {
                    x: x as i32,
                    y: (y + r * block) as i32,
                    z: (z + s) as i32,
                },
                image_extent: vk::Extent3D {
                    width,
                    height: block.min(height - r * block),
                    depth: 1,
                },
            });
        }
    }
    Some(out)
}
