//! A small GFX10 assembler for the generator: opcode numbers by name (read
//! from larp's own opcode tables, which are Mesa-derived), the encodings,
//! labels and branch fixups. Operand shapes are learned from larp's decoder
//! ([`Shapes`]), so the decoder stays the one specification.

use std::collections::HashMap;
use std::sync::OnceLock;

use larp_shader::gfx10::{self, Encoding, Fields, Operand};

/// Source operand codes (9-bit VALU / 8-bit SALU).
pub const VCC_LO: u16 = 106;
pub const M0: u16 = 124;
pub const NULL: u16 = 125;
pub const EXEC_LO: u16 = 126;
pub const SCC: u16 = 253;
pub const LITERAL: u16 = 255;
pub const fn sgpr(n: u16) -> u16 {
    n
}
pub const fn vgpr(n: u16) -> u16 {
    256 + n
}
/// Inline integer constant `v` (-16..=64).
pub const fn int(v: i32) -> u16 {
    assert!(v >= -16 && v <= 64, "not an inline constant");
    if v >= 0 { 128 + v as u16 } else { (192 - v) as u16 }
}
/// The inline float constants: 0.5, -0.5, 1, -1, 2, -2, 4, -4, 1/(2pi).
pub const FLOATS: [u16; 9] = [240, 241, 242, 243, 244, 245, 246, 247, 248];

const TABLES: &str = include_str!("../../../larp-shader/src/gfx10/opcodes.rs");

fn table_encoding(name: &str) -> Option<Encoding> {
    Some(match name {
        "SOP2" => Encoding::Sop2,
        "SOPK" => Encoding::Sopk,
        "SOP1" => Encoding::Sop1,
        "SOPC" => Encoding::Sopc,
        "SOPP" => Encoding::Sopp,
        "SMEM" => Encoding::Smem,
        "VOP2" => Encoding::Vop2,
        "VOP1" => Encoding::Vop1,
        "VOPC" => Encoding::Vopc,
        "VOP3" => Encoding::Vop3,
        "VOP3P" => Encoding::Vop3p,
        "VINTRP" => Encoding::Vintrp,
        "DS" => Encoding::Ds,
        "MUBUF" => Encoding::Mubuf,
        "MTBUF" => Encoding::Mtbuf,
        "MIMG" => Encoding::Mimg,
        "FLAT" => Encoding::Flat,
        "GLOBAL" => Encoding::Global,
        "SCRATCH" => Encoding::Scratch,
        _ => return None,
    })
}

/// Every `(encoding, opcode, name)` of larp's tables.
pub fn opcodes() -> &'static [(Encoding, u16, &'static str)] {
    static ALL: OnceLock<Vec<(Encoding, u16, &'static str)>> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut out = Vec::new();
        let mut cur = None;
        for line in TABLES.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("pub(super) const ") {
                cur = rest.split(':').next().and_then(table_encoding);
                continue;
            }
            let (Some(enc), Some(body)) = (cur, t.strip_prefix("(0x")) else { continue };
            let Some((hex, rest)) = body.split_once(',') else { continue };
            let Some(name) = rest.split('"').nth(1) else { continue };
            if let Ok(op) = u16::from_str_radix(hex, 16) {
                out.push((enc, op, name));
            }
        }
        out
    })
}

pub fn opcode(enc: Encoding, name: &str) -> Option<u16> {
    static MAP: OnceLock<HashMap<(u8, &'static str), u16>> = OnceLock::new();
    MAP.get_or_init(|| opcodes().iter().map(|&(e, o, n)| ((e as u8, n), o)).collect())
        .get(&(enc as u8, name))
        .copied()
}

/// The encoding a name is found in, VALU names preferring their short form.
pub fn encoding_of(name: &str) -> Option<Encoding> {
    use Encoding::*;
    [Vop2, Vop1, Vopc, Vop3, Vop3p, Sop2, Sop1, Sopc, Sopk, Sopp, Smem, Ds, Mubuf, Mtbuf, Mimg, Global, Flat, Scratch, Vintrp]
        .into_iter()
        .find(|&e| opcode(e, name).is_some())
}

fn op(enc: Encoding, name: &str) -> u32 {
    u32::from(opcode(enc, name).unwrap_or_else(|| panic!("no opcode {name} in {enc:?}")))
}

// ---- encodings -------------------------------------------------------------

pub fn sop2(name: &str, sdst: u16, s0: u16, s1: u16) -> u32 {
    0b10 << 30 | op(Encoding::Sop2, name) << 23 | u32::from(sdst) << 16 | u32::from(s1) << 8 | u32::from(s0)
}
pub fn sop1(name: &str, sdst: u16, s0: u16) -> u32 {
    0b1_0111_1101 << 23 | u32::from(sdst) << 16 | op(Encoding::Sop1, name) << 8 | u32::from(s0)
}
pub fn sopc(name: &str, s0: u16, s1: u16) -> u32 {
    0b1_0111_1110 << 23 | op(Encoding::Sopc, name) << 16 | u32::from(s1) << 8 | u32::from(s0)
}
pub fn sopp(name: &str, imm: u16) -> u32 {
    0b1_0111_1111 << 23 | op(Encoding::Sopp, name) << 16 | u32::from(imm)
}
pub fn sopk(name: &str, sdst: u16, imm: u16) -> u32 {
    0b1011 << 28 | op(Encoding::Sopk, name) << 23 | u32::from(sdst) << 16 | u32::from(imm)
}
/// `s_load_*` / `s_buffer_load_*`: `sdata`, `sbase` (even SGPR), byte offset.
pub fn smem(name: &str, sdata: u16, sbase: u16, offset: u32, soffset: u16, glc: bool) -> [u32; 2] {
    [
        0b11_1101 << 26 | op(Encoding::Smem, name) << 18 | u32::from(glc) << 16 | u32::from(sdata) << 6 | u32::from(sbase >> 1),
        u32::from(soffset) << 25 | (offset & 0x1F_FFFF),
    ]
}
pub fn vop2(name: &str, vdst: u16, s0: u16, vs1: u16) -> u32 {
    op(Encoding::Vop2, name) << 25 | u32::from(vdst) << 17 | u32::from(vs1) << 9 | u32::from(s0)
}
pub fn vop1(name: &str, vdst: u16, s0: u16) -> u32 {
    0b011_1111 << 25 | u32::from(vdst) << 17 | op(Encoding::Vop1, name) << 9 | u32::from(s0)
}
pub fn vopc(name: &str, s0: u16, vs1: u16) -> u32 {
    0b011_1110 << 25 | op(Encoding::Vopc, name) << 17 | u32::from(vs1) << 9 | u32::from(s0)
}

/// VOP3 modifiers.
#[derive(Debug, Clone, Copy, Default)]
pub struct Mods {
    pub neg: u8,
    pub abs: u8,
    pub clamp: bool,
    pub omod: u8,
    pub opsel: u8,
}

/// The VOP3 opcode of `name`: VOP3-only, or the VOP3 form of a VOPC/VOP2/VOP1 op.
pub fn vop3_opcode(name: &str) -> Option<u32> {
    if let Some(o) = opcode(Encoding::Vop3, name) {
        return Some(u32::from(o));
    }
    if let Some(o) = opcode(Encoding::Vopc, name) {
        return Some(u32::from(o));
    }
    if let Some(o) = opcode(Encoding::Vop2, name) {
        return Some(0x100 + u32::from(o));
    }
    opcode(Encoding::Vop1, name).map(|o| 0x180 + u32::from(o))
}

/// VOP3a (`dst` a VGPR, or an SGPR for VOPC/readlane) or VOP3b (`sdst` the carry).
pub fn vop3(name: &str, dst: u16, sdst: Option<u16>, src: [u16; 3], m: Mods) -> [u32; 2] {
    let o = vop3_opcode(name).unwrap_or_else(|| panic!("no VOP3 form of {name}"));
    let mid = match sdst {
        Some(s) => u32::from(s) << 8 | u32::from(m.clamp) << 15,
        None => u32::from(m.clamp) << 15 | u32::from(m.opsel & 0xF) << 11 | u32::from(m.abs & 7) << 8,
    };
    [
        0b11_0101 << 26 | o << 16 | mid | u32::from(dst & 0xFF),
        u32::from(m.neg & 7) << 29 | u32::from(m.omod & 3) << 27 | u32::from(src[2]) << 18 | u32::from(src[1]) << 9 | u32::from(src[0]),
    ]
}

/// VOP3P: `opsel`/`opsel_hi` 3 bits each, `neg_lo`/`neg_hi`.
pub fn vop3p(name: &str, vdst: u16, src: [u16; 3], opsel: u8, opsel_hi: u8, neg_lo: u8, neg_hi: u8, clamp: bool) -> [u32; 2] {
    [
        0b1100_1100 << 24
            | op(Encoding::Vop3p, name) << 16
            | u32::from(clamp) << 15
            | u32::from(opsel_hi >> 2 & 1) << 14
            | u32::from(opsel & 7) << 11
            | u32::from(neg_hi & 7) << 8
            | u32::from(vdst & 0xFF),
        u32::from(neg_lo & 7) << 29 | u32::from(opsel_hi & 3) << 27 | u32::from(src[2]) << 18 | u32::from(src[1]) << 9 | u32::from(src[0]),
    ]
}

pub fn ds(name: &str, vdst: u8, addr: u8, data0: u8, data1: u8, offset0: u8, offset1: u8) -> [u32; 2] {
    [
        0b11_0110 << 26 | op(Encoding::Ds, name) << 18 | u32::from(offset1) << 8 | u32::from(offset0),
        u32::from(vdst) << 24 | u32::from(data1) << 16 | u32::from(data0) << 8 | u32::from(addr),
    ]
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BufferAddr {
    pub offen: bool,
    pub idxen: bool,
    pub offset: u16,
    pub glc: bool,
    pub slc: bool,
}

pub fn mubuf(name: &str, vdata: u8, vaddr: u8, srsrc: u16, soffset: u16, a: BufferAddr) -> [u32; 2] {
    [
        0b11_1000 << 26
            | op(Encoding::Mubuf, name) << 18
            | u32::from(a.glc) << 14
            | u32::from(a.idxen) << 13
            | u32::from(a.offen) << 12
            | u32::from(a.offset & 0xFFF),
        u32::from(soffset) << 24 | u32::from(a.slc) << 22 | u32::from(srsrc >> 2) << 16 | u32::from(vdata) << 8 | u32::from(vaddr),
    ]
}

pub fn mtbuf(name: &str, vdata: u8, vaddr: u8, srsrc: u16, soffset: u16, format: u8, a: BufferAddr) -> [u32; 2] {
    let o = op(Encoding::Mtbuf, name);
    [
        0b11_1010 << 26
            | u32::from(format & 0x7F) << 19
            | (o & 7) << 16
            | u32::from(a.glc) << 14
            | u32::from(a.idxen) << 13
            | u32::from(a.offen) << 12
            | u32::from(a.offset & 0xFFF),
        u32::from(soffset) << 24
            | u32::from(a.slc) << 22
            | (o >> 3 & 1) << 21
            | u32::from(srsrc >> 2) << 16
            | u32::from(vdata) << 8
            | u32::from(vaddr),
    ]
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ImageArgs {
    pub dmask: u8,
    pub dim: u8,
    pub unorm: bool,
    pub glc: bool,
    pub a16: bool,
    pub d16: bool,
}

/// A non-NSA MIMG: address registers contiguous from `vaddr`.
pub fn mimg(name: &str, vdata: u8, vaddr: u8, srsrc: u16, ssamp: u16, a: ImageArgs) -> [u32; 2] {
    let o = op(Encoding::Mimg, name);
    [
        0b11_1100 << 26
            | (o & 0x7F) << 18
            | u32::from(a.glc) << 13
            | u32::from(a.unorm) << 12
            | u32::from(a.dmask & 0xF) << 8
            | u32::from(a.dim & 7) << 3
            | (o >> 7 & 1),
        u32::from(a.d16) << 31
            | u32::from(a.a16) << 30
            | u32::from(ssamp >> 2) << 21
            | u32::from(srsrc >> 2) << 16
            | u32::from(vdata) << 8
            | u32::from(vaddr),
    ]
}

pub fn global(name: &str, vdst: u8, addr: u8, data: u8, saddr: u16, offset: i16) -> [u32; 2] {
    [
        0b11_0111 << 26 | op(Encoding::Global, name) << 18 | 2 << 14 | (offset as u32 & 0xFFF),
        u32::from(vdst) << 24 | u32::from(saddr) << 16 | u32::from(data) << 8 | u32::from(addr),
    ]
}

pub fn exp(target: u8, en: u8, src: [u8; 4], done: bool, vm: bool, compr: bool) -> [u32; 2] {
    [
        0b11_1110 << 26 | u32::from(vm) << 12 | u32::from(done) << 11 | u32::from(compr) << 10 | u32::from(target) << 4 | u32::from(en & 0xF),
        u32::from(src[3]) << 24 | u32::from(src[2]) << 16 | u32::from(src[1]) << 8 | u32::from(src[0]),
    ]
}

pub fn vintrp(name: &str, vdst: u8, vsrc: u8, attr: u8, chan: u8) -> u32 {
    0b11_0010 << 26 | u32::from(vdst) << 18 | op(Encoding::Vintrp, name) << 16 | u32::from(attr) << 10 | u32::from(chan) << 8 | u32::from(vsrc)
}

/// DPP16 as src0 = 0xFA: the extra dword.
pub fn dpp16(src0_vgpr: u8, ctrl: u16, row_mask: u8, bank_mask: u8, bound_ctrl: bool) -> u32 {
    u32::from(row_mask & 0xF) << 28 | u32::from(bank_mask & 0xF) << 24 | u32::from(bound_ctrl) << 19 | u32::from(ctrl & 0x1FF) << 8 | u32::from(src0_vgpr)
}
/// DPP8 as src0 = 0xE9: the extra dword.
pub fn dpp8(src0_vgpr: u8, sel: [u8; 8]) -> u32 {
    let mut w = u32::from(src0_vgpr);
    for (i, s) in sel.iter().enumerate() {
        w |= u32::from(s & 7) << (8 + 3 * i);
    }
    w
}
/// SDWA as src0 = 0xF9 (VOP1/VOP2): the extra dword.
pub fn sdwa(src0_vgpr: u8, dst_sel: u8, dst_unused: u8, src0_sel: u8, src1_sel: u8) -> u32 {
    u32::from(src1_sel & 7) << 24 | u32::from(src0_sel & 7) << 16 | u32::from(dst_unused & 3) << 11 | u32::from(dst_sel & 7) << 8 | u32::from(src0_vgpr)
}

// ---- shapes, learned from larp's decoder -------------------------------------

/// What larp's decoder reports for an instruction of `name` with every
/// register operand a VGPR (VALU) or SGPR (SALU): the operand widths.
#[derive(Debug, Clone, Default)]
pub struct Shape {
    /// Dword width of the destination (0: none).
    pub dst: u8,
    /// Whether the destination is an SGPR (readlane, VOPC in VOP3, ...).
    pub dst_sgpr: bool,
    /// Dword widths of the sources, in order.
    pub src: Vec<u8>,
    /// A VOP3b carry-out / second scalar destination.
    pub carry: bool,
}

/// The shape of a VOP3-encodable `name`, from decoding a probe.
pub fn vop3_shape(name: &str) -> Option<Shape> {
    static CACHE: OnceLock<std::sync::Mutex<HashMap<String, Option<Shape>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(s) = cache.lock().unwrap().get(name) {
        return s.clone();
    }
    let shape = probe_vop3(name);
    cache.lock().unwrap().insert(name.to_string(), shape.clone());
    shape
}

fn probe_vop3(name: &str) -> Option<Shape> {
    let o = vop3_opcode(name)?;
    let w = [0b11_0101 << 26 | o << 16 | 8, 2 << 18 | 1 << 9 | 256];
    let bytes: Vec<u8> = w.iter().chain(&[sopp("s_endpgm", 0)]).flat_map(|x| x.to_le_bytes()).collect();
    let insts = gfx10::decode(&bytes).ok()?;
    let f = insts.first()?.fields(false);
    let Fields::Valu(v) = f else { return None };
    let width = |o: &Operand| match *o {
        Operand::Vector { dwords, .. } | Operand::Scalar { dwords, .. } => dwords,
        _ => 1,
    };
    Some(Shape {
        dst: v.dst.as_ref().map_or(0, width),
        dst_sgpr: matches!(v.dst, Some(Operand::Scalar { .. })),
        src: v.src.iter().map(width).collect(),
        carry: v.carry.is_some(),
    })
}

/// SALU shape (dst and source widths) from decoding a probe.
pub fn salu_shape(enc: Encoding, name: &str) -> Option<Shape> {
    let w = match enc {
        Encoding::Sop2 => sop2(name, 8, 10, 12),
        Encoding::Sop1 => sop1(name, 8, 10),
        Encoding::Sopc => sopc(name, 10, 12),
        _ => return None,
    };
    let bytes: Vec<u8> = [w, sopp("s_endpgm", 0)].iter().flat_map(|x| x.to_le_bytes()).collect();
    let insts = gfx10::decode(&bytes).ok()?;
    let Fields::Sop { dst, src, .. } = insts.first()?.fields(true) else { return None };
    let width = |o: &Operand| match *o {
        Operand::Scalar { dwords, .. } => dwords,
        _ => 1,
    };
    Some(Shape {
        dst: dst.as_ref().map_or(0, width),
        dst_sgpr: true,
        src: src.iter().map(width).collect(),
        carry: false,
    })
}

// ---- assembly with labels ----------------------------------------------------

#[derive(Debug, Clone)]
pub enum Item {
    Words(Vec<u32>),
    Label(u32),
    /// An `s_branch` / `s_cbranch_*` to a label.
    Branch(&'static str, u32),
    /// A literal dword: the byte distance from label `.1` to label `.0`.
    Distance(u32, u32),
}

#[derive(Debug, Default, Clone)]
pub struct Asm {
    pub items: Vec<Item>,
    next_label: u32,
}

impl Asm {
    pub fn label(&mut self) -> u32 {
        self.next_label += 1;
        self.next_label
    }
    pub fn place(&mut self, l: u32) {
        self.items.push(Item::Label(l));
    }
    pub fn w(&mut self, words: &[u32]) {
        self.items.push(Item::Words(words.to_vec()));
    }
    pub fn branch(&mut self, name: &'static str, l: u32) {
        self.items.push(Item::Branch(name, l));
    }
    pub fn distance(&mut self, to: u32, from: u32) {
        self.items.push(Item::Distance(to, from));
    }
    pub fn len_words(&self) -> usize {
        self.items
            .iter()
            .map(|i| match i {
                Item::Words(w) => w.len(),
                Item::Label(_) => 0,
                Item::Branch(..) | Item::Distance(..) => 1,
            })
            .sum()
    }
    /// The code, branches resolved.
    pub fn finish(&self) -> Vec<u8> {
        let mut at = HashMap::new();
        let mut pc = 0usize;
        for i in &self.items {
            match i {
                Item::Words(w) => pc += w.len(),
                Item::Label(l) => {
                    at.insert(*l, pc);
                }
                Item::Branch(..) | Item::Distance(..) => pc += 1,
            }
        }
        let mut out = Vec::with_capacity(pc);
        for i in &self.items {
            match i {
                Item::Words(w) => out.extend_from_slice(w),
                Item::Label(_) => {}
                Item::Branch(name, l) => {
                    let target = at[l] as i64;
                    let rel = target - (out.len() as i64 + 1);
                    out.push(sopp(name, rel as i16 as u16));
                }
                Item::Distance(to, from) => out.push((4 * (at[to] as i64 - at[from] as i64)) as u32),
            }
        }
        out.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}
