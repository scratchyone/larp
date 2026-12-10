//! Console buffer descriptors (GFX10 V#), as the console runtime writes them
//! into a view heap's slots (`docs/vulkan-unified-memory-rfc.md` 3.4).
//!
//! The layer's own heap slots hold its records (`larp-gpu` `descriptor`),
//! which the DXIL path turns into host views when it compiles. A program
//! that runs through the bridge reads its descriptors as the hardware does:
//! `s_load_dwordx4` from the slot's title address, then base, stride and
//! record count from the words (`larp-spirv`). So where such a program
//! reads a slot, the window holds the V# the console would have written
//! there, made here from the view's description; the title's own memory
//! keeps the layer's records.
//!
//! Layout (Mesa's `sid.h` for GFX10, as `larp-spirv` reads it):
//!
//! | dword | bits | field |
//! | --- | --- | --- |
//! | 0 | 0-31 | base address, low |
//! | 1 | 0-15 | base address, bits 32-47 |
//! | 1 | 16-29 | stride (0: raw, the record count is bytes) |
//! | 2 | 0-31 | record count |
//! | 3 | 0-11 | DST_SEL_X..W, three bits each |
//! | 3 | 12-18 | FORMAT (GFX10 unified buffer format) |
//! | 3 | 24 | RESOURCE_LEVEL (1 on GFX10) |
//! | 3 | 28-29 | OOB_SELECT |
//! | 3 | 30-31 | TYPE (0: buffer) |

use crate::window::Range;

/// Bytes of a view heap slot (`larp-gpu` `descriptor`: RDNA 2's image
/// descriptor size; a V# takes the first 16).
pub const SLOT_BYTES: u64 = 32;

/// `SQ_SEL_*`: what a destination channel reads.
pub mod sel {
    pub const ZERO: u8 = 0;
    pub const ONE: u8 = 1;
    pub const X: u8 = 4;
    pub const Y: u8 = 5;
    pub const Z: u8 = 6;
    pub const W: u8 = 7;
}

/// `OOB_SELECT`: structured (index checked against the records) or raw
/// (offset checked against the bytes).
const OOB_STRUCTURED: u32 = 0;
const OOB_RAW: u32 = 3;

/// The largest stride a V# holds (14 bits).
pub const MAX_STRIDE: u32 = 0x3FFF;

/// A buffer descriptor's fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDesc {
    /// Title address of the first byte (48 bits).
    pub base: u64,
    /// Bytes per record; 0 for a raw view, whose record count is bytes.
    pub stride: u32,
    pub records: u32,
    /// GFX10 buffer format (`buffer_load_format_*` reads it); 0 for none.
    pub format: u32,
    pub dst_sel: [u8; 4],
}

impl BufferDesc {
    /// A raw view of `bytes` bytes at `base` (byte address buffers,
    /// constant buffers): stride 0, 32-bit float format as the console's
    /// runtime gives raw views.
    pub fn raw(base: u64, bytes: u32) -> Self {
        Self {
            base,
            stride: 0,
            records: bytes,
            format: format::R32_FLOAT,
            dst_sel: [sel::X, sel::ZERO, sel::ZERO, sel::ONE],
        }
    }

    /// A structured view of `count` records of `stride` bytes.
    pub fn structured(base: u64, stride: u32, count: u32) -> Self {
        Self {
            base,
            stride,
            records: count,
            format: format::R32_FLOAT,
            dst_sel: [sel::X, sel::ZERO, sel::ZERO, sel::ONE],
        }
    }

    /// A typed view of `count` elements of `format`, with `channels`
    /// channels read and the rest 0 (alpha 1).
    pub fn typed(base: u64, format: u32, element: u32, channels: u8, count: u32) -> Self {
        let mut dst_sel = [sel::ZERO, sel::ZERO, sel::ZERO, sel::ONE];
        for (k, s) in dst_sel
            .iter_mut()
            .enumerate()
            .take(usize::from(channels.min(4)))
        {
            *s = sel::X + k as u8;
        }
        Self {
            base,
            stride: element,
            records: count,
            format,
            dst_sel,
        }
    }

    /// The four words, or `None` for a base past 48 bits or a stride past 14.
    pub fn words(&self) -> Option<[u32; 4]> {
        if self.base >> 48 != 0 || self.stride > MAX_STRIDE || self.format > 0x7F {
            return None;
        }
        let [x, y, z, w] = self.dst_sel.map(|s| u32::from(s & 7));
        let oob = if self.stride == 0 {
            OOB_RAW
        } else {
            OOB_STRUCTURED
        };
        Some([
            self.base as u32,
            (self.base >> 32) as u32 & 0xFFFF | self.stride << 16,
            self.records,
            x | y << 3 | z << 6 | w << 9 | self.format << 12 | 1 << 24 | oob << 28,
        ])
    }

    /// The fields of four words, as the buffer unit reads them.
    pub fn decode(w: [u32; 4]) -> Self {
        let sel = |k: u32| ((w[3] >> (3 * k)) & 7) as u8;
        Self {
            base: u64::from(w[0]) | u64::from(w[1] & 0xFFFF) << 32,
            stride: (w[1] >> 16) & MAX_STRIDE,
            records: w[2],
            format: (w[3] >> 12) & 0x7F,
            dst_sel: [sel(0), sel(1), sel(2), sel(3)],
        }
    }

    /// The title memory a program can reach through it (an access outside
    /// reads 0 and stores nothing).
    pub fn reach(&self) -> Range {
        let bytes = if self.stride == 0 {
            u64::from(self.records)
        } else {
            u64::from(self.records) * u64::from(self.stride)
        };
        Range::new(self.base, bytes)
    }

    /// The slot's 32 bytes: the V#, then zeros.
    pub fn slot(&self) -> Option<[u8; SLOT_BYTES as usize]> {
        let mut out = [0u8; SLOT_BYTES as usize];
        for (k, w) in self.words()?.into_iter().enumerate() {
            out[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
        Some(out)
    }
}

/// GFX10 unified buffer formats (LLVM's `UfmtGFX10`, Mesa's `ac_formats`),
/// the numbering `larp-spirv`'s typed accesses decode.
pub mod format {
    pub const R8_UNORM: u32 = 1;
    pub const R8_SNORM: u32 = 2;
    pub const R8_UINT: u32 = 5;
    pub const R8_SINT: u32 = 6;
    pub const R16_UNORM: u32 = 7;
    pub const R16_SNORM: u32 = 8;
    pub const R16_UINT: u32 = 11;
    pub const R16_SINT: u32 = 12;
    pub const R16_FLOAT: u32 = 13;
    pub const R8G8_UNORM: u32 = 14;
    pub const R8G8_SNORM: u32 = 15;
    pub const R8G8_UINT: u32 = 18;
    pub const R8G8_SINT: u32 = 19;
    pub const R32_UINT: u32 = 20;
    pub const R32_SINT: u32 = 21;
    pub const R32_FLOAT: u32 = 22;
    pub const R16G16_UNORM: u32 = 23;
    pub const R16G16_SNORM: u32 = 24;
    pub const R16G16_UINT: u32 = 27;
    pub const R16G16_SINT: u32 = 28;
    pub const R16G16_FLOAT: u32 = 29;
    /// `10_11_11` (most significant first): DXGI's R11G11B10.
    pub const R11G11B10_FLOAT: u32 = 36;
    /// `2_10_10_10` (most significant first): DXGI's R10G10B10A2.
    pub const R10G10B10A2_UNORM: u32 = 50;
    pub const R10G10B10A2_UINT: u32 = 54;
    pub const R8G8B8A8_UNORM: u32 = 56;
    pub const R8G8B8A8_SNORM: u32 = 57;
    pub const R8G8B8A8_UINT: u32 = 60;
    pub const R8G8B8A8_SINT: u32 = 61;
    pub const R32G32_UINT: u32 = 62;
    pub const R32G32_SINT: u32 = 63;
    pub const R32G32_FLOAT: u32 = 64;
    pub const R16G16B16A16_UNORM: u32 = 65;
    pub const R16G16B16A16_SNORM: u32 = 66;
    pub const R16G16B16A16_UINT: u32 = 69;
    pub const R16G16B16A16_SINT: u32 = 70;
    pub const R16G16B16A16_FLOAT: u32 = 71;
    pub const R32G32B32_UINT: u32 = 72;
    pub const R32G32B32_SINT: u32 = 73;
    pub const R32G32B32_FLOAT: u32 = 74;
    pub const R32G32B32A32_UINT: u32 = 75;
    pub const R32G32B32A32_SINT: u32 = 76;
    pub const R32G32B32A32_FLOAT: u32 = 77;
}

/// The buffer format, element bytes and channels of a (PC) DXGI format,
/// for the formats a typed buffer view can have; `None` for the others.
pub fn of_dxgi(dxgi: u32) -> Option<(u32, u32, u8)> {
    use format::*;
    Some(match dxgi {
        2 => (R32G32B32A32_FLOAT, 16, 4),
        3 => (R32G32B32A32_UINT, 16, 4),
        4 => (R32G32B32A32_SINT, 16, 4),
        6 => (R32G32B32_FLOAT, 12, 3),
        7 => (R32G32B32_UINT, 12, 3),
        8 => (R32G32B32_SINT, 12, 3),
        10 => (R16G16B16A16_FLOAT, 8, 4),
        11 => (R16G16B16A16_UNORM, 8, 4),
        12 => (R16G16B16A16_UINT, 8, 4),
        13 => (R16G16B16A16_SNORM, 8, 4),
        14 => (R16G16B16A16_SINT, 8, 4),
        16 => (R32G32_FLOAT, 8, 2),
        17 => (R32G32_UINT, 8, 2),
        18 => (R32G32_SINT, 8, 2),
        24 => (R10G10B10A2_UNORM, 4, 4),
        25 => (R10G10B10A2_UINT, 4, 4),
        26 => (R11G11B10_FLOAT, 4, 3),
        28 => (R8G8B8A8_UNORM, 4, 4),
        30 => (R8G8B8A8_UINT, 4, 4),
        31 => (R8G8B8A8_SNORM, 4, 4),
        32 => (R8G8B8A8_SINT, 4, 4),
        34 => (R16G16_FLOAT, 4, 2),
        35 => (R16G16_UNORM, 4, 2),
        36 => (R16G16_UINT, 4, 2),
        37 => (R16G16_SNORM, 4, 2),
        38 => (R16G16_SINT, 4, 2),
        41 => (R32_FLOAT, 4, 1),
        42 => (R32_UINT, 4, 1),
        43 => (R32_SINT, 4, 1),
        49 => (R8G8_UNORM, 2, 2),
        50 => (R8G8_UINT, 2, 2),
        51 => (R8G8_SNORM, 2, 2),
        52 => (R8G8_SINT, 2, 2),
        54 => (R16_FLOAT, 2, 1),
        56 => (R16_UNORM, 2, 1),
        57 => (R16_UINT, 2, 1),
        58 => (R16_SNORM, 2, 1),
        59 => (R16_SINT, 2, 1),
        61 => (R8_UNORM, 1, 1),
        62 => (R8_UINT, 1, 1),
        63 => (R8_SNORM, 1, 1),
        64 => (R8_SINT, 1, 1),
        _ => return None,
    })
}

/// A D3D12 buffer view as the console runtime's V#: `base` the title
/// address of element 0 of the view (first element applied), `count`
/// elements; `structure` the structure stride (0: none), `raw` a byte
/// address view, `dxgi` the (PC) format of a typed view. `None` for what a
/// V# cannot say (a typed view of a format no buffer format has, a stride
/// past 14 bits, a range past 32 bits of bytes).
pub fn of_view(base: u64, count: u64, structure: u32, raw: bool, dxgi: u32) -> Option<BufferDesc> {
    let records = |n: u64| u32::try_from(n).ok();
    if raw {
        return Some(BufferDesc::raw(base, records(count.checked_mul(4)?)?));
    }
    if structure > 0 {
        if structure > MAX_STRIDE {
            return None;
        }
        return Some(BufferDesc::structured(base, structure, records(count)?));
    }
    let (format, element, channels) = of_dxgi(dxgi)?;
    Some(BufferDesc::typed(
        base,
        format,
        element,
        channels,
        records(count)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_round_trip_as_the_buffer_unit_reads_them() {
        let d = BufferDesc::structured(0x0000_7F12_3456_7890, 48, 1000);
        let w = d.words().unwrap();
        // What larp-spirv computes from the words.
        assert_eq!(u64::from(w[0]) | u64::from(w[1] & 0xFFFF) << 32, d.base);
        assert_eq!((w[1] >> 16) & 0x3FFF, 48);
        assert_eq!(w[2], 1000);
        assert_eq!((w[3] >> 12) & 0x7F, format::R32_FLOAT);
        assert_eq!(w[3] >> 30, 0, "a buffer");
        assert_eq!(w[3] >> 24 & 1, 1, "RESOURCE_LEVEL is 1 on GFX10");
        assert_eq!(BufferDesc::decode(w), d);
        assert_eq!(d.reach(), Range::new(d.base, 48_000));
    }

    #[test]
    fn raw_views_count_bytes_and_select_raw_bounds() {
        let d = BufferDesc::raw(0x1000, 256);
        let w = d.words().unwrap();
        assert_eq!((w[1] >> 16) & 0x3FFF, 0);
        assert_eq!(w[2], 256);
        assert_eq!(w[3] >> 28 & 3, OOB_RAW);
        assert_eq!(d.reach(), Range::new(0x1000, 256));
        let s = BufferDesc::structured(0x1000, 4, 64).words().unwrap();
        assert_eq!(s[3] >> 28 & 3, OOB_STRUCTURED);
    }

    #[test]
    fn what_a_vsharp_cannot_hold_is_refused() {
        assert!(BufferDesc::raw(1 << 48, 4).words().is_none());
        assert!(
            BufferDesc::structured(0, MAX_STRIDE + 1, 1)
                .words()
                .is_none()
        );
        assert!(of_view(0, 1, MAX_STRIDE + 1, false, 0).is_none());
        assert!(of_view(0, 1 << 31, 0, true, 0).is_none(), "2^33 bytes");
        assert!(of_view(0, 4, 0, false, 9999).is_none());
    }

    #[test]
    fn views_become_the_descriptors_the_console_writes() {
        // Raw: four bytes an element.
        let raw = of_view(0x2000, 16, 0, true, 0).unwrap();
        assert_eq!((raw.stride, raw.records), (0, 64));
        // Structured: the structure stride, records counted in elements.
        let st = of_view(0x2000, 10, 24, false, 0).unwrap();
        assert_eq!((st.stride, st.records), (24, 10));
        // Typed: the element is the stride, the format the buffer format.
        let ty = of_view(0x2000, 10, 0, false, 2).unwrap();
        assert_eq!(
            (ty.stride, ty.records, ty.format),
            (16, 10, format::R32G32B32A32_FLOAT)
        );
        assert_eq!(ty.dst_sel, [sel::X, sel::Y, sel::Z, sel::W]);
        let two = of_view(0x2000, 10, 0, false, 34).unwrap();
        assert_eq!(two.dst_sel, [sel::X, sel::Y, sel::ZERO, sel::ONE]);
        let slot = ty.slot().unwrap();
        assert_eq!(&slot[16..], &[0u8; 16]);
        assert_eq!(
            u32::from_le_bytes(slot[8..12].try_into().unwrap()),
            10,
            "dword 2 is the record count"
        );
    }
}
