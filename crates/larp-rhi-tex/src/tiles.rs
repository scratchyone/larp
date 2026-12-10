//! `larp-gpu` `tiled_mips` (LARP_TILED_MIPS=1) on the RHI: the D3D12 tiling
//! (`GetResourceTiling`) from the device's own tile shape, and D3D12's tile
//! runs (`UpdateTileMappings` with `UseBox = FALSE`: `n` tiles from a start
//! coordinate, row-major within the subresource, on consecutive heap tiles)
//! as the boxes `Device::bind_sparse_texture` takes.
//!
//! The tiling must come from the Vulkan device's own shape
//! (`Device::texture_tiles`): its tile size, standard mips and tail are not
//! D3D12's on the same card, and `tiled_mips::ResidencyState` only needs the
//! counts this gives.

use larp_rhi::{TailBind, TextureDesc, TextureDim, TextureSparseBind, TileShape};

/// A reserved texture's tiles (D3D12 `GetResourceTiling`'s numbers).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tiling {
    pub shape: TileShape,
    pub mips: u32,
    pub slices: u32,
    /// Tiles of each standard mip (width, height, depth in tiles).
    pub standard: Vec<[u32; 3]>,
    /// Tiles of one slice's packed tail (0 without one).
    pub tail_tiles: u32,
}

impl Tiling {
    pub fn new(desc: &TextureDesc, shape: TileShape) -> Self {
        let d3 = desc.dim == TextureDim::D3;
        let standard = (0..shape.standard_mips.min(desc.mips))
            .map(|m| {
                let w = (desc.width >> m).max(1);
                let h = (desc.height >> m).max(1);
                let d = if d3 {
                    (desc.depth_or_layers >> m).max(1)
                } else {
                    1
                };
                [
                    w.div_ceil(shape.tile[0]),
                    h.div_ceil(shape.tile[1]),
                    d.div_ceil(shape.tile[2]),
                ]
            })
            .collect();
        Tiling {
            mips: desc.mips,
            slices: if d3 { 1 } else { desc.depth_or_layers },
            standard,
            tail_tiles: shape.tail_bytes.div_ceil(shape.tile_bytes.max(1)) as u32,
            shape,
        }
    }

    /// Tiles of standard mip `mip` (`SubresourceTileDims`).
    pub fn tiles(&self, mip: u32) -> Option<[u32; 3]> {
        self.standard.get(mip as usize).copied()
    }
}

/// D3D12's run of `n` tiles from tile `start` (row-major index) of standard
/// mip `mip` of `layer`, on heap tiles from byte `memory.1` on (or unbound),
/// as boxes: a partial first row, whole rows, a partial last row, per depth
/// slab. Heap tiles follow in the run's order (x, then y, then z), as
/// Vulkan binds a box's tiles.
pub fn run<'a, H>(
    t: &Tiling,
    mip: u32,
    layer: u32,
    start: u32,
    n: u32,
    memory: Option<(&'a H, u64)>,
) -> Vec<TextureSparseBind<'a, H>> {
    let Some([w, h, d]) = t.tiles(mip) else {
        return Vec::new();
    };
    let total = w * h * d;
    let end = (start + n).min(total);
    let mut out = Vec::new();
    let mut i = start;
    while i < end {
        let (z, rem) = (i / (w * h), i % (w * h));
        let (y, x) = (rem / w, rem % w);
        let left = end - i;
        let (size, count) = if x != 0 || left < w {
            // Part of one row.
            let c = (w - x).min(left);
            ([c, 1, 1], c)
        } else {
            // Whole rows of this slab.
            let rows = (left / w).min(h - y);
            ([w, rows, 1], w * rows)
        };
        let memory =
            memory.map(|(heap, at)| (heap, at + u64::from(i - start) * t.shape.tile_bytes));
        out.push(TextureSparseBind {
            mip,
            layer,
            at: [x, y, z],
            size,
            memory,
        });
        i += count;
    }
    out
}

/// D3D12's run in a packed tail (`tiled_mips` addresses it as the first
/// packed mip with an X tile offset): bytes of the tail of `layer`.
pub fn tail_run<'a, H>(
    t: &Tiling,
    layer: u32,
    start: u32,
    n: u32,
    memory: Option<(&'a H, u64)>,
) -> Option<TailBind<'a, H>> {
    if t.tail_tiles == 0 || start >= t.tail_tiles {
        return None;
    }
    let s = &t.shape;
    let base = s.tail_offset
        + if s.tail_per_layer {
            u64::from(layer) * s.tail_stride
        } else {
            0
        };
    let from = u64::from(start) * s.tile_bytes;
    let size = (u64::from(n.min(t.tail_tiles - start)) * s.tile_bytes)
        .min(s.tail_bytes.saturating_sub(from));
    Some(TailBind {
        offset: base + from,
        size,
        memory,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_rhi::{Format, TextureUsage};

    fn tiling() -> Tiling {
        let desc = TextureDesc {
            mips: 4,
            depth_or_layers: 2,
            ..TextureDesc::d2(Format::Rgba8Unorm, 500, 300, TextureUsage::SAMPLED)
        };
        Tiling::new(
            &desc,
            TileShape {
                tile: [128, 128, 1],
                tile_bytes: 65536,
                standard_mips: 2,
                tail_offset: 1 << 20,
                tail_bytes: 3 * 65536 - 100,
                tail_per_layer: true,
                tail_stride: 1 << 18,
            },
        )
    }

    #[test]
    fn the_tiling_counts_tiles_as_d3d12() {
        let t = tiling();
        assert_eq!(t.standard, vec![[4, 3, 1], [2, 2, 1]]);
        assert_eq!(t.tail_tiles, 3);
        assert_eq!(t.tiles(2), None);
    }

    #[test]
    fn a_run_becomes_rows_on_consecutive_heap_tiles() {
        let t = tiling();
        let heap = ();
        let b = run(&t, 0, 1, 2, 7, Some((&heap, 1000)));
        let got: Vec<_> = b
            .iter()
            .map(|b| (b.at, b.size, b.memory.unwrap().1))
            .collect();
        assert_eq!(
            got,
            vec![
                ([2, 0, 0], [2, 1, 1], 1000),
                ([0, 1, 0], [4, 1, 1], 1000 + 2 * 65536),
                ([0, 2, 0], [1, 1, 1], 1000 + 6 * 65536)
            ]
        );
        // A whole mip is one box; a run past the end stops at it.
        let b = run::<()>(&t, 1, 0, 0, 99, None);
        assert_eq!(
            b.iter().map(|b| (b.at, b.size)).collect::<Vec<_>>(),
            vec![([0, 0, 0], [2, 2, 1])]
        );
        assert!(b[0].memory.is_none());
    }

    #[test]
    fn tail_runs_are_bytes_of_the_layers_tail() {
        let t = tiling();
        let b = tail_run::<()>(&t, 1, 1, 5, None).unwrap();
        assert_eq!(
            (b.offset, b.size),
            ((1 << 20) + (1 << 18) + 65536, 2 * 65536 - 100)
        );
        assert!(tail_run::<()>(&t, 0, 3, 1, None).is_none());
    }
}
