//! Copies through a buffer (`larp-gpu` `texture::alias`, `host::record_twin_copy`).

use larp_rhi::{
    Access, BufferBarrier, BufferLayout, CommandList, Device, Stage, TexRegion, TextureDesc,
    TextureDim,
};
use larp_vkfmt::footprint::{self, Desc, Placed};

/// The most levels times layers `texture::alias` copies (a cube of nine levels).
pub const ALIAS_PARTS: u32 = 54;

/// Where each part of a copy lies in the buffer, and the bytes the buffer
/// needs: the source's footprints, used for both copies (as
/// `record_twin_copy` does). `texture::alias` takes each side's own, which
/// are the same for two single-plane formats of one width; a stencil plane's
/// rows are 512-byte aligned where its twin's own would be 256.
/// `.0` is the source's footprint, `.1` the destination's own (for its
/// subresource index; its offset and pitch are not used).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub parts: Vec<(Placed, Placed)>,
    pub bytes: u64,
}

fn desc(d: &TextureDesc) -> Desc {
    Desc {
        format: d.format.dxgi(),
        dim3: d.dim == TextureDim::D3,
        width: d.width,
        height: d.height,
        depth_or_layers: d.depth_or_layers,
        mips: d.mips,
    }
}

fn parts(d: &TextureDesc) -> u32 {
    d.mips
        * if d.dim == TextureDim::D3 {
            1
        } else {
            d.depth_or_layers
        }
}

/// The plan for copying plane `from_plane` of `from` (0 for colour; 1 for a
/// depth-stencil texture's stencil) into `to`, whole subresource by whole
/// subresource: `None` where `texture::alias` declines (different part
/// counts, more than [`ALIAS_PARTS`]) or a format has no copy layout.
pub fn plan(from: &TextureDesc, from_plane: u32, to: &TextureDesc) -> Option<Plan> {
    let n = parts(from);
    if n == 0 || n > ALIAS_PARTS || n != parts(to) {
        return None;
    }
    let (rows_from, bytes_from) = footprint::copyable(&desc(from), from_plane * n, n, 0)?;
    let (rows_to, bytes_to) = footprint::copyable(&desc(to), 0, n, 0)?;
    // Two layouts of one width: the same bytes per row, rows and parts.
    if rows_from
        .iter()
        .zip(&rows_to)
        .any(|(a, b)| a.row_bytes != b.row_bytes || a.rows != b.rows || a.depth != b.depth)
    {
        return None;
    }
    Some(Plan {
        parts: rows_from.into_iter().zip(rows_to).collect(),
        bytes: bytes_from.max(bytes_to),
    })
}

fn region(d: &TextureDesc, p: &Placed, plane: u8) -> TexRegion {
    TexRegion {
        plane,
        ..TexRegion::whole(d, p.mip, p.layer)
    }
}

fn layout(p: &Placed) -> BufferLayout {
    BufferLayout {
        offset: p.offset,
        row_pitch: p.row_pitch,
        rows: p.height,
    }
}

/// Records the copy: `from` (in CopySource) into `buffer` at the plan's
/// source footprints, then from the buffer into `to` (in CopyDest) at its
/// footprints, as `texture::alias` does. The buffer is at least
/// [`Plan::bytes`] and is free on entry and exit.
#[allow(clippy::too_many_arguments)]
pub fn record<D: Device>(
    list: &mut D::List,
    plan: &Plan,
    from: &D::Texture,
    from_desc: &TextureDesc,
    from_plane: u8,
    to: &D::Texture,
    to_desc: &TextureDesc,
    buffer: &D::Buffer,
) {
    let barrier = |before: Access, after: Access| BufferBarrier {
        sync_before: Stage::COPY,
        sync_after: Stage::COPY,
        access_before: before,
        access_after: after,
        buffer,
    };
    list.barriers(&[], &[barrier(Access::COPY_SOURCE, Access::COPY_DEST)], &[]);
    for (of_from, _) in &plan.parts {
        list.copy_texture_to_buffer(
            from,
            region(from_desc, of_from, from_plane),
            buffer,
            layout(of_from),
        );
    }
    list.barriers(&[], &[barrier(Access::COPY_DEST, Access::COPY_SOURCE)], &[]);
    for (of_from, of_to) in &plan.parts {
        list.copy_buffer_to_texture(buffer, layout(of_from), to, region(to_desc, of_to, 0));
    }
}
