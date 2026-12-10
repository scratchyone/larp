//! A title pipeline's D3D12 root signature as the Vulkan side needs it: its parameters, where
//! each lands in push data, and its static samplers.
//!
//! Push data follows `larp_rhi_rec::PushLayout::packed` (HOME-3073, P3) byte for byte: root
//! views first as 64-bit device addresses (8-aligned, in parameter order), then root constants
//! (their dwords) and descriptor tables (one dword: the heap slot of the table's first
//! descriptor) in parameter order. The recorder pushes values at those offsets and the shaders
//! read them there, so both sides must build the layout from the same parameter list.
//! [`Root::parse`] reads it from the serialized root signature (`RTS0`, the bytes larp hands
//! `CreateRootSignature` and records in its probe pack).

/// One descriptor range of a table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Range {
    /// D3D12_DESCRIPTOR_RANGE_TYPE: 0 SRV, 1 UAV, 2 CBV, 3 sampler.
    pub kind: u32,
    /// `u32::MAX` for an unbounded range.
    pub count: u32,
    pub base_register: u32,
    pub space: u32,
    /// Descriptors from the table's start; `u32::MAX` appends after the previous range.
    pub offset: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Param {
    Constants { register: u32, space: u32, dwords: u32 },
    /// D3D12_ROOT_PARAMETER_TYPE: 2 CBV, 3 SRV, 4 UAV.
    View { kind: u32, register: u32, space: u32 },
    Table { ranges: Vec<Range> },
}

impl Param {
    fn bytes(&self) -> u32 {
        match self {
            Param::Constants { dwords, .. } => 4 * dwords,
            Param::View { .. } => 8,
            Param::Table { .. } => 4,
        }
    }
    fn is_view(&self) -> bool {
        matches!(self, Param::View { .. })
    }
}

/// A static sampler: D3D12_STATIC_SAMPLER_DESC's fields, floats as bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StaticSampler {
    pub filter: u32,
    pub address: [u32; 3],
    pub mip_lod_bias: u32,
    pub max_anisotropy: u32,
    pub compare: u32,
    pub border: u32,
    pub min_lod: u32,
    pub max_lod: u32,
    pub register: u32,
    pub space: u32,
    pub visibility: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Root {
    pub params: Vec<Param>,
    pub visibility: Vec<u32>,
    pub samplers: Vec<StaticSampler>,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutError {
    TooBig { needed: u32, limit: u32 },
}

/// Byte offsets of the parameters in push data, as P3's `PushLayout::packed` gives them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Push {
    pub offsets: Vec<u32>,
    pub end: u32,
    /// Root views, in parameter order: dxil-spirv's root descriptors, 8 bytes each from `base`.
    pub views: Vec<u32>,
}

impl Root {
    /// Packs the parameters from byte `base`, failing past `limit` (P3's `PushLayout::packed`).
    pub fn push(&self, base: u32, limit: u32) -> Result<Push, LayoutError> {
        let mut offsets = vec![0; self.params.len()];
        let mut at = if self.params.iter().any(Param::is_view) { base.next_multiple_of(8) } else { base };
        let mut views = Vec::new();
        for (i, p) in self.params.iter().enumerate() {
            if p.is_view() {
                offsets[i] = at;
                at += 8;
                views.push(i as u32);
            }
        }
        for (i, p) in self.params.iter().enumerate() {
            if !p.is_view() {
                offsets[i] = at;
                at += p.bytes();
            }
        }
        if at > limit {
            return Err(LayoutError::TooBig { needed: at, limit });
        }
        Ok(Push { offsets, end: at, views })
    }

    /// Reads a serialized root signature: a DXBC container with an `RTS0` part, or the bare
    /// `RTS0` data (versions 1.0, 1.1 and 1.2).
    pub fn parse(bytes: &[u8]) -> Option<Root> {
        let data = rts0(bytes)?;
        let u = |at: usize| data.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        let version = u(0)?;
        let (np, po, ns, so, flags) = (u(4)? as usize, u(8)? as usize, u(12)? as usize, u(16)? as usize, u(20)?);
        let mut params = Vec::with_capacity(np);
        let mut visibility = Vec::with_capacity(np);
        for i in 0..np {
            let at = po + 12 * i;
            let (ty, vis, payload) = (u(at)?, u(at + 4)?, u(at + 8)? as usize);
            visibility.push(vis);
            params.push(match ty {
                0 => {
                    let (n, ro) = (u(payload)? as usize, u(payload + 4)? as usize);
                    let stride = if version >= 2 { 24 } else { 20 };
                    let mut ranges = Vec::with_capacity(n);
                    for r in 0..n {
                        let a = ro + stride * r;
                        let offset = if version >= 2 { u(a + 20)? } else { u(a + 16)? };
                        ranges.push(Range { kind: u(a)?, count: u(a + 4)?, base_register: u(a + 8)?, space: u(a + 12)?, offset });
                    }
                    Param::Table { ranges }
                }
                1 => Param::Constants { register: u(payload)?, space: u(payload + 4)?, dwords: u(payload + 8)? },
                2..=4 => Param::View { kind: ty, register: u(payload)?, space: u(payload + 4)? },
                _ => return None,
            });
        }
        let stride = if version >= 3 { 56 } else { 52 };
        let mut samplers = Vec::with_capacity(ns);
        for i in 0..ns {
            let a = so + stride * i;
            samplers.push(StaticSampler {
                filter: u(a)?,
                address: [u(a + 4)?, u(a + 8)?, u(a + 12)?],
                mip_lod_bias: u(a + 16)?,
                max_anisotropy: u(a + 20)?,
                compare: u(a + 24)?,
                border: u(a + 28)?,
                min_lod: u(a + 32)?,
                max_lod: u(a + 36)?,
                register: u(a + 40)?,
                space: u(a + 44)?,
                visibility: u(a + 48)?,
            });
        }
        Some(Root { params, visibility, samplers, flags })
    }
}

/// The `RTS0` part of a DXBC container, or `bytes` itself when it is not one.
fn rts0(bytes: &[u8]) -> Option<&[u8]> {
    if !bytes.starts_with(b"DXBC") {
        return Some(bytes);
    }
    let u = |at: usize| bytes.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let parts = u(28)? as usize;
    for i in 0..parts {
        let off = u(32 + 4 * i)? as usize;
        if bytes.get(off..off + 4)? == b"RTS0" {
            let size = u(off + 4)? as usize;
            return bytes.get(off + 8..off + 8 + size);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// P3's own cases (larp-rhi-rec layout.rs tests), so the two layouts never drift apart.
    #[test]
    fn same_offsets_as_p3() {
        let c = |n| Param::Constants { register: 0, space: 0, dwords: n };
        let v = Param::View { kind: 2, register: 0, space: 0 };
        let t = Param::Table { ranges: vec![] };
        let root = |params| Root { params, visibility: vec![], samplers: vec![], flags: 0 };
        let l = root(vec![c(3), v.clone(), t.clone(), v.clone(), c(1)]).push(0, 256).unwrap();
        assert_eq!(l.offsets, [16, 0, 28, 8, 32]);
        assert_eq!(l.end, 36);
        let mut full = vec![v.clone(); 20];
        full.extend(std::iter::repeat_n(t.clone(), 12));
        full.push(c(12));
        assert_eq!(root(full.clone()).push(0, 256).unwrap().end, 256);
        assert_eq!(root(full).push(0, 248), Err(LayoutError::TooBig { needed: 256, limit: 248 }));
        let l = root(vec![t, v]).push(32, 248).unwrap();
        assert_eq!((l.offsets[0], l.offsets[1], l.end), (40, 32, 44));
    }

    #[test]
    fn parses_rts0_1_1() {
        // header, 3 params (constants, CBV, table with one UAV range), 1 static sampler
        let mut d = w(&[2, 3, 24, 1, 0, 0x60]);
        let params_at = d.len() as u32;
        let payload = params_at + 36;
        d.extend(w(&[1, 0, payload, 2, 0, payload + 12, 0, 5, payload + 24]));
        d.extend(w(&[0, 7, 4])); // constants b0 space7, 4 dwords
        d.extend(w(&[1, 9, 0])); // CBV b1 space9
        d.extend(w(&[1, payload + 32])); // table: 1 range at
        d.extend(w(&[1, u32::MAX, 3, 9, 0, 0])); // UAV u3.., unbounded, space 9
        let so = d.len() as u32;
        d.extend(w(&[0x15, 3, 3, 3, 0, 16, 4, 0, 0, f32::MAX.to_bits(), 0, 2, 0]));
        d[16..20].copy_from_slice(&so.to_le_bytes());
        let r = Root::parse(&d).unwrap();
        assert_eq!(r.params[0], Param::Constants { register: 0, space: 7, dwords: 4 });
        assert_eq!(r.params[1], Param::View { kind: 2, register: 1, space: 9 });
        assert_eq!(r.params[2], Param::Table { ranges: vec![Range { kind: 1, count: u32::MAX, base_register: 3, space: 9, offset: 0 }] });
        assert_eq!(r.visibility, [0, 0, 5]);
        assert_eq!(r.samplers.len(), 1);
        assert_eq!((r.samplers[0].filter, r.samplers[0].space, r.samplers[0].max_anisotropy), (0x15, 2, 16));
        assert_eq!(r.flags, 0x60);
        let p = r.push(0, 248).unwrap();
        assert_eq!((p.offsets.clone(), p.end, p.views), (vec![8, 0, 24], 28, vec![1]));
    }
}
