//! GFX10 encoders for the synthetic programs, and the opcode numbers by name,
//! taken from larp's own decoder (every encoded word is decoded back in
//! [`check`], so an encoder bug cannot pass silently).

use std::collections::HashMap;
use std::sync::OnceLock;

use larp_shader::gfx10::{self, Encoding};

pub const S_ENDPGM: u32 = 0xBF81_0000;
pub const VCC: u16 = 106;
pub const EXEC: u16 = 126;

pub const fn v(n: u8) -> u16 {
    256 + n as u16
}
pub const fn s(n: u8) -> u16 {
    n as u16
}
/// Inline integer constant 0..=64.
pub const fn ic(n: u8) -> u16 {
    128 + n as u16
}

/// Where an opcode lives: its encoding and number there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    pub enc: Encoding,
    pub op: u16,
}

fn probe(enc: Encoding, op: u16) -> Vec<u32> {
    let op = u32::from(op);
    match enc {
        Encoding::Sop2 => vec![0x8000_0000 | op << 23],
        Encoding::Sopk => vec![0xB000_0000 | op << 23],
        Encoding::Sop1 => vec![0xBE80_0000 | op << 8],
        Encoding::Sopc => vec![0xBF00_0000 | op << 16],
        Encoding::Sopp => vec![0xBF80_0000 | op << 16],
        Encoding::Vop2 => vec![op << 25 | 0x100],
        Encoding::Vop1 => vec![0x7E00_0000 | op << 9 | 0x100],
        Encoding::Vopc => vec![0x7C00_0000 | op << 17 | 0x100],
        Encoding::Vop3 => vec![0xD400_0000 | op << 16, 0x100],
        Encoding::Vop3p => vec![0xCC00_0000 | op << 16, 0x100],
        _ => vec![],
    }
}

/// Every name the decoder knows in the ALU encodings, with its place.
pub fn places() -> &'static HashMap<&'static str, Place> {
    static P: OnceLock<HashMap<&'static str, Place>> = OnceLock::new();
    P.get_or_init(|| {
        let mut m = HashMap::new();
        for (enc, n) in [
            (Encoding::Vop1, 256),
            (Encoding::Vop2, 64),
            (Encoding::Vopc, 256),
            (Encoding::Vop3, 1024),
            (Encoding::Vop3p, 128),
            (Encoding::Sop1, 256),
            (Encoding::Sop2, 128),
            (Encoding::Sopk, 32),
            (Encoding::Sopc, 128),
        ] {
            for op in 0..n {
                let mut words = probe(enc, op);
                if words.is_empty() {
                    continue;
                }
                words.push(S_ENDPGM);
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let Ok(list) = gfx10::decode(&bytes) else { continue };
                let Some(first) = list.first() else { continue };
                if first.encoding != enc {
                    continue;
                }
                if let Some(name) = first.name() {
                    // VOP3 keeps its own number for the e64 forms of VOP1/2/C ops; the
                    // short encodings win for the name, the e64 number is derived.
                    m.entry(name).or_insert(Place { enc, op });
                }
            }
        }
        m
    })
}

/// The VOP3 (e64) opcode of a VOP1/VOP2/VOPC/VOP3 op.
pub fn e64_op(p: Place) -> Option<u16> {
    match p.enc {
        Encoding::Vopc => Some(p.op),
        Encoding::Vop2 => Some(p.op + 0x100),
        Encoding::Vop1 => Some(p.op + 0x180),
        Encoding::Vop3 => Some(p.op),
        _ => None,
    }
}

pub fn vop1(op: u16, vdst: u8, src0: u16) -> Vec<u32> {
    vec![0x7E00_0000 | u32::from(vdst) << 17 | u32::from(op) << 9 | u32::from(src0 & 0x1FF)]
}
pub fn vop2(op: u16, vdst: u8, src0: u16, vsrc1: u8) -> Vec<u32> {
    vec![u32::from(op) << 25 | u32::from(vdst) << 17 | u32::from(vsrc1) << 9 | u32::from(src0 & 0x1FF)]
}
pub fn vopc(op: u16, src0: u16, vsrc1: u8) -> Vec<u32> {
    vec![0x7C00_0000 | u32::from(op) << 17 | u32::from(vsrc1) << 9 | u32::from(src0 & 0x1FF)]
}

/// Input and output modifiers of a VOP3/VOP3P form.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mods {
    pub abs: u8,
    pub neg: u8,
    pub clamp: bool,
    pub omod: u8,
    pub opsel: u8,
    /// VOP3P only.
    pub opsel_hi: u8,
    pub neg_hi: u8,
}

/// VOP3 (also VOP3b: `vdst` low byte, `sdst` in bits 14:8 when `sdst` is set).
pub fn vop3(op: u16, vdst: u8, sdst: Option<u8>, src: [u16; 3], m: Mods) -> Vec<u32> {
    let mut w0 = 0xD400_0000 | u32::from(op) << 16 | u32::from(vdst) | u32::from(m.clamp) << 15;
    match sdst {
        Some(sd) => w0 |= u32::from(sd) << 8,
        None => w0 |= u32::from(m.opsel & 0xF) << 11 | u32::from(m.abs & 7) << 8,
    }
    let w1 = u32::from(m.neg & 7) << 29
        | u32::from(m.omod & 3) << 27
        | u32::from(src[2] & 0x1FF) << 18
        | u32::from(src[1] & 0x1FF) << 9
        | u32::from(src[0] & 0x1FF);
    vec![w0, w1]
}

pub fn vop3p(op: u16, vdst: u8, src: [u16; 3], m: Mods) -> Vec<u32> {
    let w0 = 0xCC00_0000
        | u32::from(op) << 16
        | u32::from(m.clamp) << 15
        | u32::from(m.opsel_hi >> 2 & 1) << 14
        | u32::from(m.opsel & 7) << 11
        | u32::from(m.neg_hi & 7) << 8
        | u32::from(vdst);
    let w1 = u32::from(m.neg & 7) << 29
        | u32::from(m.opsel_hi & 3) << 27
        | u32::from(src[2] & 0x1FF) << 18
        | u32::from(src[1] & 0x1FF) << 9
        | u32::from(src[0] & 0x1FF);
    vec![w0, w1]
}

pub fn sop1(op: u16, sdst: u8, src0: u16) -> Vec<u32> {
    vec![0xBE80_0000 | u32::from(sdst) << 16 | u32::from(op) << 8 | u32::from(src0 & 0xFF)]
}
pub fn sop2(op: u16, sdst: u8, src0: u16, src1: u16) -> Vec<u32> {
    vec![0x8000_0000 | u32::from(op) << 23 | u32::from(sdst) << 16 | u32::from(src1 & 0xFF) << 8 | u32::from(src0 & 0xFF)]
}
pub fn sopc(op: u16, src0: u16, src1: u16) -> Vec<u32> {
    vec![0xBF00_0000 | u32::from(op) << 16 | u32::from(src1 & 0xFF) << 8 | u32::from(src0 & 0xFF)]
}
pub fn sopk(op: u16, sdst: u8, imm: u16) -> Vec<u32> {
    vec![0xB000_0000 | u32::from(op) << 23 | u32::from(sdst) << 16 | u32::from(imm)]
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0`.
pub fn s_load_dwordx4(dst: u8, base: u8) -> Vec<u32> {
    vec![0x3D << 26 | 0x02 << 18 | u32::from(dst) << 6 | u32::from(base >> 1), 125 << 25]
}

/// SMEM `s_buffer_load_dwordx8 s[dst:dst+7], s[base:base+3], 0`.
pub fn s_buffer_load_dwordx8(dst: u8, base: u8) -> Vec<u32> {
    vec![0x3D << 26 | 0x0B << 18 | u32::from(dst) << 6 | u32::from(base >> 1), 125 << 25]
}

/// MUBUF `op vdata, vaddr, s[srsrc:+3], 0 offen offset:off` (soffset inline 0).
pub fn mubuf_offen(op: u8, vdata: u8, vaddr: u8, srsrc: u8, off: u16) -> Vec<u32> {
    vec![
        0x38 << 26 | u32::from(op >> 7 & 1) << 25 | u32::from(op & 0x7F) << 18 | 1 << 12 | u32::from(off & 0xFFF),
        0x80 << 24 | u32::from(srsrc >> 2 & 0x1F) << 16 | u32::from(vdata) << 8 | u32::from(vaddr),
    ]
}

/// Decodes `words` (then `s_endpgm`) and returns each instruction's text, or the error.
pub fn check(words: &[u32], wave64: bool) -> Result<Vec<String>, String> {
    let mut w = words.to_vec();
    w.push(S_ENDPGM);
    let bytes: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
    let list = gfx10::decode(&bytes).map_err(|e| e.to_string())?;
    Ok(list.iter().map(|i| i.text(wave64)).collect())
}
