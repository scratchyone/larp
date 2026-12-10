//! The title's variable rate shading on the larp-rhi boundary: the same
//! decisions `larp-gpu`'s vrs makes on D3D12 (`decode_shading_rate`,
//! `decode_combiner`, `tile_downsample_factor`, `DOWNSAMPLE_HLSL`), as
//! [`ShadingRate`] and [`ShadingCombiner`], so a host's image is what
//! D3D12's would be on the same caps.
//!
//! On Vulkan the rate image is an attachment of the render pass
//! (`RenderDesc::shading_rate_image`), not list state: `larp-gpu` keeps the
//! image the title set and names it at each render pass it opens, until the
//! title sets another or none.

use larp_rhi::{ShadingCombiner, ShadingRate, VrsCaps};

/// The console's shading-rate image tiles (8x8 pixels).
pub const CONSOLE_TILE: u32 = 8;

/// A console/D3D12 `D3D12_SHADING_RATE`: 2x4, 4x2 and 4x4 become 2x2 without
/// `rates_4x`; an unknown encoding is 1x1.
pub const fn rate(raw: u32, rates_4x: bool) -> ShadingRate {
    match raw {
        0x0 => ShadingRate::R1X1,
        0x1 => ShadingRate::R1X2,
        0x4 => ShadingRate::R2X1,
        0x5 => ShadingRate::R2X2,
        0x6 if rates_4x => ShadingRate::R2X4,
        0x9 if rates_4x => ShadingRate::R4X2,
        0xa if rates_4x => ShadingRate::R4X4,
        0x6 | 0x9 | 0xa => ShadingRate::R2X2,
        _ => ShadingRate::R1X1,
    }
}

/// A `D3D12_SHADING_RATE_COMBINER`: SUM without `sum` is MAX (the coarser of
/// the two, never coarser than the sum asked for); unknown is passthrough.
pub const fn combiner(raw: u32, sum: bool) -> ShadingCombiner {
    match raw {
        0 => ShadingCombiner::Passthrough,
        1 => ShadingCombiner::Override,
        2 => ShadingCombiner::Min,
        3 => ShadingCombiner::Max,
        4 if sum => ShadingCombiner::Sum,
        4 => ShadingCombiner::Max,
        _ => ShadingCombiner::Passthrough,
    }
}

/// `RSSetShadingRate(rate, combiners)` as the host takes it; None without VRS
/// (the call is dropped, as on D3D12 below tier 2). No combiners is
/// passthrough twice, as D3D12 reads a null array.
pub fn set_rate(caps: Option<VrsCaps>, raw: u32, combiners: Option<[u32; 2]>) -> Option<(ShadingRate, [ShadingCombiner; 2])> {
    let caps = caps?;
    let c = combiners.map_or([ShadingCombiner::Passthrough; 2], |[a, b]| [combiner(a, caps.sum_combiner), combiner(b, caps.sum_combiner)]);
    Some((rate(raw, caps.rates_4x), c))
}

/// Console tiles per host tile along each axis: 1 binds the title's image as
/// it is; more needs the conservative downsample pass first.
pub const fn tile_scale(host_tile: u32) -> u32 {
    if host_tile <= CONSOLE_TILE || host_tile % CONSOLE_TILE != 0 {
        1
    } else {
        host_tile / CONSOLE_TILE
    }
}

/// One host tile from a block of console rate bytes: the finest rate along
/// each axis (clamped to the supported ones), never 4x1 or 1x4. The CPU twin
/// of the downsample pass, which runs on the card.
pub fn combine_block(rates: &[u8], rates_4x: bool) -> u8 {
    if rates.is_empty() {
        return ShadingRate::R1X1.0;
    }
    let max_shift: u8 = if rates_4x { 2 } else { 1 };
    let (mut x, mut y) = (max_shift, max_shift);
    for &raw in rates {
        let r = rate(u32::from(raw), rates_4x).0;
        x = x.min((r >> 2) & 3);
        y = y.min(r & 3);
    }
    if x == 2 && y == 0 {
        x = 1;
    } else if y == 2 && x == 0 {
        y = 1;
    }
    (x << 2) | y
}

/// The downsample pass's constants (`DOWNSAMPLE_HLSL`'s `Params`, in order).
pub fn downsample_params(src: (u32, u32), scale: u32, rates_4x: bool) -> [u32; 6] {
    [src.0, src.1, src.0.div_ceil(scale), src.1.div_ceil(scale), scale, if rates_4x { 2 } else { 1 }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_clamp_like_d3d12() {
        for raw in 0..32 {
            let r = rate(raw, true);
            assert!([0x0, 0x1, 0x4, 0x5, 0x6, 0x9, 0xa].contains(&r.0), "{raw}");
            let r2 = rate(raw, false);
            assert!([0x0, 0x1, 0x4, 0x5].contains(&r2.0), "{raw}");
        }
        assert_eq!(rate(0xa, true), ShadingRate::R4X4);
        assert_eq!(rate(0xa, false), ShadingRate::R2X2);
        assert_eq!(rate(0x2, true), ShadingRate::R1X1);
        assert_eq!(ShadingRate::R2X4.size(), (2, 4));
    }

    #[test]
    fn combiners_and_none() {
        let caps = VrsCaps { tile: 16, rates_4x: true, sum_combiner: false, image: true };
        assert_eq!(set_rate(None, 5, None), None);
        assert_eq!(set_rate(Some(caps), 5, None), Some((ShadingRate::R2X2, [ShadingCombiner::Passthrough; 2])));
        assert_eq!(set_rate(Some(caps), 5, Some([4, 1])).unwrap().1, [ShadingCombiner::Max, ShadingCombiner::Override]);
        let sum = VrsCaps { sum_combiner: true, ..caps };
        assert_eq!(set_rate(Some(sum), 5, Some([4, 9])).unwrap().1, [ShadingCombiner::Sum, ShadingCombiner::Passthrough]);
    }

    #[test]
    fn tiles_and_blocks() {
        assert_eq!(tile_scale(8), 1);
        assert_eq!(tile_scale(16), 2);
        assert_eq!(tile_scale(12), 1);
        assert_eq!(combine_block(&[0xa, 0xa, 0xa, 0xa], true), 0xa);
        assert_eq!(combine_block(&[0xa, 0x0, 0xa, 0xa], true), 0x0);
        // 4x2 and 2x4 meet at 2x2.
        assert_eq!(combine_block(&[0x9, 0x6], true), 0x5);
        // 4 wide but 1 high would be 4x1: 2x1.
        assert_eq!(combine_block(&[0x8], true), 0x0);
        assert_eq!(combine_block(&[0x9, 0x4], true), 0x4);
        assert_eq!(downsample_params((240, 135), 2, true), [240, 135, 120, 68, 2, 2]);
    }
}
