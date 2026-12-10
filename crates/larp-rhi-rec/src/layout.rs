//! Where each D3D12 root parameter of a pipeline lands in push data.
//!
//! On host D3D12 the layer sets root arguments with
//! `Set{Graphics,Compute}Root32BitConstants` / `Root*View` /
//! `RootDescriptorTable`. On Vulkan the same values go into the one push
//! range every larp-rhi pipeline layout has ([`larp_rhi::PUSH_BYTES`]):
//! root views as 64-bit device addresses, tables as a 32-bit slot of the
//! bound descriptor heap, constants as themselves. The pipeline side (V2,
//! dxil-spirv's root-signature remapping) must read the very offsets
//! [`PushLayout::packed`] gives, so both sides build it from the same list
//! of parameter kinds.

/// One root parameter as the layout needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParamKind {
    /// `dwords` root constants.
    Constants(u32),
    /// A root CBV, SRV or UAV (or an acceleration structure SRV): a 64-bit
    /// address.
    View,
    /// A descriptor table: one dword, the slot of its first descriptor.
    Table,
}

impl ParamKind {
    pub const fn bytes(self) -> u32 {
        match self {
            ParamKind::Constants(n) => 4 * n,
            ParamKind::View => 8,
            ParamKind::Table => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutError {
    /// The parameters need `needed` bytes and the push range has `limit`.
    TooBig { needed: u32, limit: u32 },
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LayoutError::TooBig { needed, limit } => {
                write!(f, "root parameters need {needed} bytes of push data, the range has {limit}")
            }
        }
    }
}

impl std::error::Error for LayoutError {}

/// Byte offsets of a root signature's parameters in push data.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PushLayout {
    kinds: Vec<ParamKind>,
    offsets: Vec<u32>,
    end: u32,
}

impl PushLayout {
    /// Packs `params` from byte `base`: views first (8-byte aligned, in
    /// parameter order), then constants and tables in parameter order. With
    /// D3D12's own costs (1 dword a table or constant, 2 a view) a root
    /// signature of at most 64 dwords packs into 256 bytes with no padding
    /// when `base` is a multiple of 8. Fails when the end passes `limit`.
    pub fn packed(params: &[ParamKind], base: u32, limit: u32) -> Result<Self, LayoutError> {
        let mut offsets = vec![0; params.len()];
        let mut at = if params.contains(&ParamKind::View) { base.next_multiple_of(8) } else { base };
        for (i, k) in params.iter().enumerate() {
            if *k == ParamKind::View {
                offsets[i] = at;
                at += 8;
            }
        }
        for (i, k) in params.iter().enumerate() {
            if *k != ParamKind::View {
                offsets[i] = at;
                at += k.bytes();
            }
        }
        if at > limit {
            return Err(LayoutError::TooBig { needed: at, limit });
        }
        Ok(PushLayout { kinds: params.to_vec(), offsets, end: at })
    }

    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    pub fn kind(&self, param: u32) -> Option<ParamKind> {
        self.kinds.get(param as usize).copied()
    }

    /// Byte offset of parameter `param`.
    pub fn offset(&self, param: u32) -> Option<u32> {
        self.offsets.get(param as usize).copied()
    }

    /// One past the last byte any parameter uses.
    pub fn end(&self) -> u32 {
        self.end
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ParamKind::*;

    #[test]
    fn views_first_then_the_rest_in_order() {
        let l = PushLayout::packed(&[Constants(3), View, Table, View, Constants(1)], 0, 256).unwrap();
        assert_eq!((0..5).map(|p| l.offset(p).unwrap()).collect::<Vec<_>>(), [16, 0, 28, 8, 32]);
        assert_eq!(l.end(), 36);
    }

    #[test]
    fn a_full_d3d12_root_signature_fits_256_bytes_but_not_248() {
        // 64 dwords: 20 views (40) + 24 table/constant dwords.
        let mut p = vec![View; 20];
        p.extend([Table; 12]);
        p.push(Constants(12));
        assert_eq!(PushLayout::packed(&p, 0, 256).unwrap().end(), 256);
        assert_eq!(PushLayout::packed(&p, 0, 248), Err(LayoutError::TooBig { needed: 256, limit: 248 }));
    }

    #[test]
    fn base_is_kept() {
        let l = PushLayout::packed(&[Table, View], 32, 248).unwrap();
        assert_eq!((l.offset(0), l.offset(1), l.end()), (Some(40), Some(32), 44));
        let e = PushLayout::packed(&[], 32, 248).unwrap();
        assert_eq!(e.end(), 32);
        let c = PushLayout::packed(&[Constants(2)], 4, 248).unwrap();
        assert_eq!((c.offset(0), c.end()), (Some(4), 12));
    }
}
