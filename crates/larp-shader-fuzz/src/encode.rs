// SPDX-License-Identifier: GPL-3.0-or-later
//! GFX10 (RDNA2) instruction encoder: the inverse of larp's decoder.
//!
//! The specification is `larp_shader::gfx10` itself. [`encode`] packs a
//! [`Fields`] into dwords and then decodes them again with larp: it returns
//! the words only when `decode(words)[0]` has the same encoding, opcode and
//! name and `fields(wave64)` equals the input exactly. Anything larp would
//! read back differently (a wrong register width, an implicit operand that
//! does not match, two different literals, a field that does not fit) is an
//! `Err`, so a caller can never emit an instruction whose meaning to larp
//! differs from what it asked for. There is no silent canonicalisation; the
//! one place the decoder reshapes input (an SDWA compare reports
//! `dst_sel: 6, dst_unused: 0`) is a rule the caller follows, and
//! [`template`] always produces it.
//!
//! [`shape`] tells a generator, per opcode, which operand slots exist, which
//! register files and widths each takes, the implicit SCC/VCC/EXEC/M0
//! traffic, and which modifiers and alternative forms (VOP3, SDWA, DPP) are
//! legal. Operand widths come from probing larp's decoder (so they cannot
//! drift from it); register-file, implicit-register and modifier rules are
//! from the RDNA ISA reference and are cross-checked against LLVM's
//! disassembler by `encode-llvm-check`.
//!
//! Cross-check with LLVM (`encode-llvm-check 256 out` then
//! `scripts/encode_llvm_check.py out - gfx1030 out/not_rdna2.tsv`, LLVM 18):
//! every opcode with random legal operands, wave32 and wave64, must
//! disassemble as exactly one instruction of the same length and name.
//! Known differences, all documented in [`OpShape`]:
//! - [`rdna2`] is false for 105 GFX10.1-only opcodes larp's Mesa table also
//!   names (scalar stores/atomics, DS `_src2_`, `v_mac_f32`, `v_mad_f32`,
//!   `v_madmk/madak_f32`, `v_mul_lo_i32`...; LLVM accepts them on gfx1010)
//!   and 6 LLVM does not know on GFX10 (`ds_gws_init/barrier/sema_br`,
//!   which LLVM encodes with data0 in the ADDR field where larp reads
//!   DATA0; `buffer_{load,store}_format_d16_hi_x`; `s_mov_fed_b32`).
//! - [`rdna2_name`]: gfx1030 calls `v_mac_legacy_f32`/`v_mad_legacy_f32`
//!   `v_fmac_legacy_f32`/`v_fma_legacy_f32` (fused).
//! - LLVM always reads a MIMG resource as 256-bit (it ignores `r128`), and
//!   reads `image_gather4*` `d16` data as a 128-bit register class, so
//!   `v253`+ data is out of range for it; `s_atc_probe_buffer` larp reads
//!   with a 64-bit base where LLVM wants 128-bit.

mod tables;

use std::sync::OnceLock;

use larp_shader::gfx10::{self, Cache, Dpp, Encoding, Fields, Operand, Sdwa, Valu};

/// Operand codes of the special scalar registers (8/9-bit source codes).
pub mod code {
    pub const VCC_LO: u8 = 106;
    pub const VCC_HI: u8 = 107;
    pub const TTMP0: u8 = 108;
    pub const M0: u8 = 124;
    pub const NULL: u8 = 125;
    pub const EXEC_LO: u8 = 126;
    pub const EXEC_HI: u8 = 127;
    /// Inline integer 0; 129..=192 are 1..=64, 193..=208 are -1..=-16.
    pub const ZERO: u8 = 128;
    /// 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 1/(2*pi).
    pub const FLOATS: [u8; 9] = [240, 241, 242, 243, 244, 245, 246, 247, 248];
    pub const INV_2PI: u8 = 248;
    pub const VCCZ: u8 = 251;
    pub const EXECZ: u8 = 252;
    pub const SCC: u8 = 253;
    pub const LDS_DIRECT: u8 = 254;
    pub const LITERAL: u8 = 255;
    /// Highest ordinary SGPR (s0..s105).
    pub const MAX_SGPR: u8 = 105;
}

const SOPP_ENDPGM: u32 = 0xBF81_0000;

// ---------------------------------------------------------------------------
// Opcode tables
// ---------------------------------------------------------------------------

/// VOP2 opcodes with no VOP3 (e64) form.
const VOP2_ONLY: &[&str] = &[
    "v_madmk_f32",
    "v_madak_f32",
    "v_fmamk_f32",
    "v_fmaak_f32",
    "v_madmk_f16",
    "v_madak_f16",
    "v_fmamk_f16",
    "v_fmaak_f16",
    // No VOP3 form in LLVM for GFX10 either.
    "v_dot2c_f32_f16",
    "v_dot4c_i32_i8",
    "v_pk_fmac_f16",
];

/// VOP1 opcodes with no VOP3 (e64) form.
const VOP1_ONLY: &[&str] = &["v_swap_b32", "v_swaprel_b32", "v_readfirstlane_b32"];

fn table(encoding: Encoding) -> &'static [(u16, &'static str)] {
    use tables::*;
    match encoding {
        Encoding::Sop2 => SOP2,
        Encoding::Sopk => SOPK,
        Encoding::Sop1 => SOP1,
        Encoding::Sopc => SOPC,
        Encoding::Sopp => SOPP,
        Encoding::Smem => SMEM,
        Encoding::Vop2 => VOP2,
        Encoding::Vop1 => VOP1,
        Encoding::Vopc => VOPC,
        Encoding::Vop3 => VOP3,
        Encoding::Vop3p => VOP3P,
        Encoding::Vintrp => VINTRP,
        Encoding::Ds => DS,
        Encoding::Mubuf => MUBUF,
        Encoding::Mtbuf => MTBUF,
        Encoding::Mimg => MIMG,
        Encoding::Exp => &[(0, "exp")],
        Encoding::Flat => FLAT,
        Encoding::Global => GLOBAL,
        Encoding::Scratch => SCRATCH,
    }
}

pub const ENCODINGS: [Encoding; 20] = [
    Encoding::Sop2,
    Encoding::Sopk,
    Encoding::Sop1,
    Encoding::Sopc,
    Encoding::Sopp,
    Encoding::Smem,
    Encoding::Vop2,
    Encoding::Vop1,
    Encoding::Vopc,
    Encoding::Vop3,
    Encoding::Vop3p,
    Encoding::Vintrp,
    Encoding::Ds,
    Encoding::Mubuf,
    Encoding::Mtbuf,
    Encoding::Mimg,
    Encoding::Exp,
    Encoding::Flat,
    Encoding::Global,
    Encoding::Scratch,
];

/// Every opcode larp's decoder names, in every encoding. VOP3 lists the
/// VOP3-only opcodes and the VOP3 (e64) forms of VOPC (`op`), VOP2
/// (`0x100 + op`) and VOP1 (`0x180 + op`) opcodes, under the same names.
pub fn opcodes() -> &'static [(Encoding, u16, &'static str)] {
    static ALL: OnceLock<Vec<(Encoding, u16, &'static str)>> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut all = Vec::new();
        for encoding in ENCODINGS {
            if encoding == Encoding::Vop3 {
                for &(op, name) in tables::VOPC {
                    all.push((encoding, op, name));
                }
                for &(op, name) in tables::VOP2 {
                    if !VOP2_ONLY.contains(&name) {
                        all.push((encoding, 0x100 + op, name));
                    }
                }
                for &(op, name) in tables::VOP1 {
                    if !VOP1_ONLY.contains(&name) {
                        all.push((encoding, 0x180 + op, name));
                    }
                }
            }
            for &(op, name) in table(encoding) {
                all.push((encoding, op, name));
            }
        }
        all
    })
}

/// AMD's name for `opcode` in `encoding`, as larp's decoder prints it.
pub fn name(encoding: Encoding, opcode: u16) -> Option<&'static str> {
    opcodes()
        .iter()
        .find(|&&(e, op, _)| e == encoding && op == opcode)
        .map(|&(_, _, n)| n)
}

/// The opcode of `name` in `encoding` (VOP3 also takes VOPC/VOP2/VOP1 names
/// and gives their e64 opcode).
pub fn opcode(encoding: Encoding, name: &str) -> Option<u16> {
    opcodes()
        .iter()
        .find(|&&(e, _, n)| e == encoding && n == name)
        .map(|&(_, op, _)| op)
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

struct Lit(Option<u32>);

impl Lit {
    fn take(&mut self, value: u32) -> Result<(), String> {
        match self.0 {
            Some(v) if v != value => Err(format!(
                "two different literals 0x{v:08x} and 0x{value:08x}: one instruction has one literal dword"
            )),
            _ => {
                self.0 = Some(value);
                Ok(())
            }
        }
    }
}

/// A 9-bit VALU source code.
fn src9(op: &Operand, lit: &mut Lit) -> Result<u32, String> {
    Ok(match *op {
        Operand::Scalar { code, .. } if code <= 127 => code.into(),
        Operand::Scalar { code, .. } => {
            return Err(format!("scalar code {code} is not a register"));
        }
        Operand::Vector { reg, .. } => 256 + u32::from(reg),
        Operand::Const(c) if (128..=254).contains(&c) => c.into(),
        Operand::Const(c) => return Err(format!("constant code {c} out of range")),
        Operand::Literal(v) => {
            lit.take(v)?;
            255
        }
        Operand::Attr { .. } => return Err("an attribute is only a v_interp_* src0".into()),
    })
}

/// An 8-bit scalar source code.
fn src8(op: &Operand, lit: &mut Lit) -> Result<u32, String> {
    match op {
        Operand::Vector { .. } => Err("a VGPR in a scalar operand".into()),
        _ => src9(op, lit),
    }
}

fn sreg(op: &Operand) -> Result<u32, String> {
    match *op {
        Operand::Scalar { code, .. } if code <= 127 => Ok(code.into()),
        _ => Err(format!("{op:?} is not a scalar register")),
    }
}

fn vreg(op: &Operand) -> Result<u32, String> {
    match *op {
        Operand::Vector { reg, .. } => Ok(reg.into()),
        _ => Err(format!("{op:?} is not a VGPR")),
    }
}

fn opt<T: Copy>(
    op: Option<&Operand>,
    f: impl FnMut(&Operand) -> Result<T, String>,
    none: T,
) -> Result<T, String> {
    op.map_or(Ok(none), f)
}

fn bits(value: u32, width: u32, what: &str) -> Result<u32, String> {
    if value >> width != 0 {
        Err(format!("{what} {value} does not fit {width} bits"))
    } else {
        Ok(value)
    }
}

fn is_branch(encoding: Encoding, name: &str) -> bool {
    match encoding {
        Encoding::Sopp => name == "s_branch" || name.starts_with("s_cbranch_"),
        Encoding::Sopk => name == "s_call_b64",
        _ => false,
    }
}

/// Encodes one instruction. Verified against larp's decoder before it is
/// returned (see the module documentation).
pub fn encode(
    encoding: Encoding,
    opcode: u16,
    fields: &Fields,
    wave64: bool,
) -> Result<Vec<u32>, String> {
    let name = name(encoding, opcode)
        .ok_or_else(|| format!("{encoding:?} opcode 0x{opcode:x} is not one larp decodes"))?;
    let words = pack(encoding, opcode, name, fields)?;
    verify(encoding, opcode, name, &words, fields, wave64)?;
    Ok(words)
}

/// Decodes `words` (one instruction) the way larp does and returns it.
pub fn decode_one(words: &[u32]) -> Result<gfx10::Instruction, String> {
    let mut code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    code.extend(SOPP_ENDPGM.to_le_bytes());
    let list = gfx10::decode(&code).map_err(|e| format!("larp cannot decode it: {e}"))?;
    list.into_iter()
        .next()
        .ok_or_else(|| "larp decoded nothing".to_string())
}

fn verify(
    encoding: Encoding,
    opcode: u16,
    name: &str,
    words: &[u32],
    fields: &Fields,
    wave64: bool,
) -> Result<(), String> {
    // A branch is checked with offset 0 (its target is the next dword);
    // the offset itself is the raw 16-bit field.
    let mut probe = words.to_vec();
    let branch = is_branch(encoding, name);
    if branch {
        probe[0] &= 0xFFFF_0000;
    }
    let inst = decode_one(&probe)?;
    if inst.encoding != encoding || inst.opcode != opcode || inst.name() != Some(name) {
        return Err(format!(
            "larp decodes {:?} 0x{:x} {:?}, not {encoding:?} 0x{opcode:x} {name}",
            inst.encoding,
            inst.opcode,
            inst.name()
        ));
    }
    if inst.words.len() != words.len() {
        return Err(format!(
            "larp reads {} dwords, the encoding has {}",
            inst.words.len(),
            words.len()
        ));
    }
    let mut got = inst.fields(wave64);
    if branch {
        match &mut got {
            Fields::Sopp { imm } | Fields::Sop { imm: Some(imm), .. } => *imm = words[0] as u16,
            _ => {}
        }
    }
    if &got != fields {
        return Err(format!(
            "larp reads back different fields:\n  want {fields:?}\n  got  {got:?}"
        ));
    }
    Ok(())
}

fn pack(encoding: Encoding, op: u16, name: &str, fields: &Fields) -> Result<Vec<u32>, String> {
    let op = u32::from(op);
    let mut lit = Lit(None);
    let mut words = match (encoding, fields) {
        (Encoding::Sop2 | Encoding::Sop1 | Encoding::Sopc, Fields::Sop { dst, src, imm }) => {
            if imm.is_some() {
                return Err("SOP1/SOP2/SOPC take no immediate".into());
            }
            let sdst = opt(dst.as_ref(), sreg, 0)?;
            let s0 = opt(src.first(), |o| src8(o, &mut lit), 0)?;
            let s1 = opt(src.get(1), |o| src8(o, &mut lit), 0)?;
            vec![match encoding {
                Encoding::Sop2 => 0b10 << 30 | op << 23 | sdst << 16 | s1 << 8 | s0,
                Encoding::Sop1 => 0x17D << 23 | sdst << 16 | op << 8 | s0,
                _ => 0x17E << 23 | op << 16 | s1 << 8 | s0,
            }]
        }
        (Encoding::Sopk, Fields::Sop { dst, src, imm }) => {
            let reg = match (dst, src.first()) {
                (Some(d), _) => sreg(d)?,
                (None, Some(Operand::Literal(v))) => {
                    lit.take(*v)?;
                    0
                }
                (None, Some(s)) => sreg(s)?,
                (None, None) => 0,
            };
            vec![0b1011 << 28 | op << 23 | reg << 16 | u32::from(imm.unwrap_or(0))]
        }
        (Encoding::Sopp, Fields::Sopp { imm }) => vec![0x17F << 23 | op << 16 | u32::from(*imm)],
        (
            Encoding::Smem,
            Fields::Smem {
                data,
                base,
                offset,
                soffset,
                cache,
            },
        ) => {
            let sdata = opt(data.as_ref(), sreg, 0)?;
            let sbase = sreg(base)?;
            if sbase % 2 != 0 {
                return Err("SMEM base must be an even SGPR".into());
            }
            if !(-(1 << 20)..(1 << 20)).contains(offset) {
                return Err(format!("SMEM offset {offset} does not fit 21 signed bits"));
            }
            vec![
                0x3D << 26
                    | op << 18
                    | u32::from(cache.glc) << 16
                    | u32::from(cache.dlc) << 14
                    | sdata << 6
                    | sbase >> 1,
                sreg(soffset)? << 25 | (*offset as u32 & 0x1F_FFFF),
            ]
        }
        (Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc, Fields::Valu(v)) => {
            pack_vop12c(encoding, op, name, v, &mut lit)?
        }
        (Encoding::Vop3 | Encoding::Vop3p, Fields::Valu(v)) => {
            pack_vop3(encoding, op, name, v, &mut lit)?
        }
        (Encoding::Vintrp, Fields::Vintrp { dst, src, attr }) => {
            let vsrc = match *src {
                Operand::Const(p) if name == "v_interp_mov_f32" => u32::from(p),
                _ => vreg(src)?,
            };
            let Operand::Attr {
                index,
                chan,
                high: false,
            } = *attr
            else {
                return Err("VINTRP attr must be Attr without high".into());
            };
            vec![
                0x32 << 26
                    | vreg(dst)? << 18
                    | op << 16
                    | bits(index.into(), 6, "attr")? << 10
                    | bits(chan.into(), 2, "chan")? << 8
                    | vsrc,
            ]
        }
        (
            Encoding::Ds,
            Fields::Ds {
                dst,
                addr,
                data,
                offset0,
                offset1,
                gds,
            },
        ) => {
            if data.len() > 2 {
                return Err("DS takes at most two data operands".into());
            }
            vec![
                0x36 << 26
                    | op << 18
                    | u32::from(*gds) << 17
                    | u32::from(*offset1) << 8
                    | u32::from(*offset0),
                opt(dst.as_ref(), vreg, 0)? << 24
                    | opt(data.get(1), vreg, 0)? << 16
                    | opt(data.first(), vreg, 0)? << 8
                    | opt(addr.as_ref(), vreg, 0)?,
            ]
        }
        (
            Encoding::Mubuf | Encoding::Mtbuf,
            Fields::Buffer {
                data,
                addr,
                rsrc,
                soffset,
                offset,
                offen,
                idxen,
                format,
                lds,
                tfe,
                cache,
            },
        ) => {
            let rsrc = sreg(rsrc)?;
            if rsrc % 4 != 0 {
                return Err("buffer resource must start at a multiple of 4".into());
            }
            if matches!(soffset, Operand::Literal(_)) {
                return Err("buffer soffset cannot be a literal".into());
            }
            let soff = src8(soffset, &mut lit)?;
            let common0 = u32::from(cache.dlc) << 15
                | u32::from(cache.glc) << 14
                | u32::from(*idxen) << 13
                | u32::from(*offen) << 12
                | bits((*offset).into(), 12, "buffer offset")?;
            let w1 = soff << 24
                | u32::from(*tfe) << 23
                | u32::from(cache.slc) << 22
                | (rsrc >> 2) << 16
                | opt(data.as_ref(), vreg, 0)? << 8
                | vreg(addr)?;
            if encoding == Encoding::Mubuf {
                if format.is_some() {
                    return Err("MUBUF has no format".into());
                }
                vec![
                    0x38 << 26
                        | (op >> 7) << 25
                        | (op & 0x7F) << 18
                        | u32::from(*lds) << 16
                        | common0,
                    w1,
                ]
            } else {
                let Some(fmt) = format else {
                    return Err("MTBUF needs a format".into());
                };
                if *lds {
                    return Err("MTBUF has no lds bit".into());
                }
                vec![
                    0x3A << 26 | bits((*fmt).into(), 7, "format")? << 19 | (op & 7) << 16 | common0,
                    w1 | (op >> 3) << 21,
                ]
            }
        }
        (
            Encoding::Mimg,
            Fields::Image {
                data,
                addr,
                rsrc,
                sampler,
                dmask,
                dim,
                unorm,
                r128,
                a16,
                d16,
                tfe,
                lwe,
                cache,
            },
        ) => {
            let rsrc = sreg(rsrc)?;
            let samp = opt(sampler.as_ref(), sreg, 0)?;
            if rsrc % 4 != 0 || samp % 4 != 0 {
                return Err("image resource and sampler must start at a multiple of 4".into());
            }
            if addr.is_empty() {
                return Err("an image instruction needs an address".into());
            }
            let nsa = addr.len() > 1;
            let extra = if nsa { (addr.len() - 1).div_ceil(4) } else { 0 };
            if extra > 3 {
                return Err(format!(
                    "{} NSA addresses do not fit three extra dwords",
                    addr.len()
                ));
            }
            let mut words = vec![
                0x3C << 26
                    | u32::from(cache.slc) << 25
                    | (op & 0x7F) << 18
                    | u32::from(*lwe) << 17
                    | u32::from(*tfe) << 16
                    | u32::from(*r128) << 15
                    | u32::from(cache.glc) << 13
                    | u32::from(*unorm) << 12
                    | bits((*dmask).into(), 4, "dmask")? << 8
                    | u32::from(cache.dlc) << 7
                    | bits((*dim).into(), 3, "dim")? << 3
                    | (extra as u32) << 1
                    | op >> 7,
                u32::from(*d16) << 31
                    | u32::from(*a16) << 30
                    | (samp >> 2) << 21
                    | (rsrc >> 2) << 16
                    | vreg(data)? << 8
                    | vreg(&addr[0])?,
            ];
            words.resize(2 + extra, 0);
            for (i, a) in addr.iter().enumerate().skip(1) {
                words[2 + (i - 1) / 4] |= vreg(a)? << (8 * ((i - 1) % 4));
            }
            words
        }
        (
            Encoding::Flat | Encoding::Global | Encoding::Scratch,
            Fields::Flat {
                dst,
                addr,
                data,
                saddr,
                offset,
                lds,
                cache,
            },
        ) => {
            let (seg, off) = match encoding {
                Encoding::Flat => {
                    if !(0..2048).contains(offset) {
                        return Err(format!("FLAT offset {offset} is not in 0..2048"));
                    }
                    (0, *offset as u32)
                }
                _ => {
                    if !(-2048..2048).contains(offset) {
                        return Err(format!("offset {offset} does not fit 12 signed bits"));
                    }
                    (
                        if encoding == Encoding::Scratch { 1 } else { 2 },
                        *offset as u32 & 0xFFF,
                    )
                }
            };
            let saddr = match encoding {
                Encoding::Flat if saddr.is_some() => return Err("FLAT has no saddr".into()),
                Encoding::Flat => u32::from(code::NULL),
                _ => sreg(
                    saddr
                        .as_ref()
                        .ok_or("GLOBAL/SCRATCH need saddr (null for none)")?,
                )?,
            };
            vec![
                0x37 << 26
                    | (op & 0x7F) << 18
                    | u32::from(cache.slc) << 17
                    | u32::from(cache.glc) << 16
                    | seg << 14
                    | u32::from(*lds) << 13
                    | u32::from(cache.dlc) << 12
                    | off,
                opt(dst.as_ref(), vreg, 0)? << 24
                    | saddr << 16
                    | opt(data.as_ref(), vreg, 0)? << 8
                    | opt(addr.as_ref(), vreg, 0)?,
            ]
        }
        (
            Encoding::Exp,
            Fields::Exp {
                target,
                src,
                compr,
                done,
                vm,
            },
        ) => {
            let mut en = 0;
            let mut w1 = 0;
            for (i, s) in src.iter().enumerate() {
                if let Some(s) = s {
                    en |= 1 << i;
                    let slot = if *compr { i / 2 } else { i };
                    w1 |= vreg(s)? << (8 * slot);
                }
            }
            vec![
                0x3E << 26
                    | u32::from(*vm) << 12
                    | u32::from(*done) << 11
                    | u32::from(*compr) << 10
                    | bits((*target).into(), 6, "target")? << 4
                    | en,
                w1,
            ]
        }
        _ => return Err(format!("{encoding:?} cannot hold {fields:?}")),
    };
    if let Some(v) = lit.0 {
        words.push(v);
    }
    Ok(words)
}

fn pack_vop12c(
    encoding: Encoding,
    op: u32,
    name: &str,
    v: &Valu,
    lit: &mut Lit,
) -> Result<Vec<u32>, String> {
    if matches!(name, "v_nop" | "v_pipeflush" | "v_clrexcp") {
        return Ok(vec![match encoding {
            Encoding::Vop1 => 0x3F << 25 | op << 9,
            _ => return Err("v_nop/v_pipeflush/v_clrexcp are VOP1".into()),
        }]);
    }
    let mk = name.ends_with("mk_f32") || name.ends_with("mk_f16");
    let ak = name.ends_with("ak_f32") || name.ends_with("ak_f16");
    // The operands that are in the fields of the encoding.
    let (src0, src1) = match encoding {
        Encoding::Vop1 => (v.src.first(), None),
        _ if mk => {
            if let Some(Operand::Literal(k)) = v.src.get(1) {
                lit.take(*k)?;
            }
            (v.src.first(), v.src.get(2))
        }
        _ if ak => {
            if let Some(Operand::Literal(k)) = v.src.get(2) {
                lit.take(*k)?;
            }
            (v.src.first(), v.src.get(1))
        }
        _ => (v.src.first(), v.src.get(1)),
    };
    let src0 = src0.ok_or("missing src0")?;
    let mut ext = None;
    let (src0_field, vsrc1) = if let Some(s) = v.sdwa {
        let (s0, sgpr0) = match src0 {
            Operand::Vector { reg, .. } => (u32::from(*reg), 0),
            Operand::Literal(_) => return Err("SDWA takes no literal".into()),
            o => (src8(o, lit)?, 1),
        };
        let (s1, sgpr1) = match src1 {
            None => (0, 0),
            Some(Operand::Vector { reg, .. }) => (u32::from(*reg), 0),
            Some(Operand::Literal(_)) => return Err("SDWA takes no literal".into()),
            Some(o) => (src8(o, lit)?, 1),
        };
        let mut e = s0
            | sgpr0 << 23
            | sgpr1 << 31
            | bits(s.src_sel[0].into(), 3, "src0_sel")? << 16
            | bits(s.src_sel[1].into(), 3, "src1_sel")? << 24
            | u32::from(s.sext & 1) << 19
            | u32::from(s.sext >> 1 & 1) << 27
            | u32::from(v.neg & 1) << 20
            | u32::from(v.neg >> 1 & 1) << 28
            | u32::from(v.abs & 1) << 21
            | u32::from(v.abs >> 1 & 1) << 29;
        if encoding == Encoding::Vopc {
            let default = vopc_mask(name);
            match v.dst {
                Some(Operand::Scalar { code, .. }) if code == default => {}
                Some(d) => e |= sreg(&d)? << 8 | 1 << 15,
                None => {}
            }
        } else {
            e |= bits(s.dst_sel.into(), 3, "dst_sel")? << 8
                | bits(s.dst_unused.into(), 2, "dst_unused")? << 11
                | u32::from(v.clamp) << 13
                | bits(v.omod.into(), 2, "omod")? << 14;
        }
        ext = Some(e);
        (0xF9, s1)
    } else if let Some(d) = v.dpp {
        let s0 = vreg(src0)?;
        let s1 = opt(src1, vreg, 0)?;
        match d {
            Dpp::Row {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                fi,
            } => {
                ext = Some(
                    s0 | bits(ctrl.into(), 9, "dpp_ctrl")? << 8
                        | u32::from(fi) << 18
                        | u32::from(bound_ctrl) << 19
                        | u32::from(v.neg & 1) << 20
                        | u32::from(v.abs & 1) << 21
                        | u32::from(v.neg >> 1 & 1) << 22
                        | u32::from(v.abs >> 1 & 1) << 23
                        | bits(bank_mask.into(), 4, "bank_mask")? << 24
                        | bits(row_mask.into(), 4, "row_mask")? << 28,
                );
                (0xFA, s1)
            }
            Dpp::Lanes { sel, fi } => {
                ext = Some(s0 | bits(sel, 24, "dpp8 sel")? << 8);
                (if fi { 0xEA } else { 0xE9 }, s1)
            }
        }
    } else {
        let s0 = src9(src0, lit)?;
        let s1 = opt(src1, vreg, 0)?;
        (s0, s1)
    };
    if let Some(e) = ext {
        if lit.0.is_some() {
            return Err("SDWA/DPP forms take no literal".into());
        }
        lit.0 = Some(e);
    }
    let dst = || -> Result<u32, String> {
        match v.dst.as_ref() {
            Some(Operand::Scalar { code, .. }) if matches!(name, "v_readfirstlane_b32") => {
                Ok((*code).into())
            }
            Some(d) => vreg(d),
            None => Err("missing dst".into()),
        }
    };
    Ok(vec![match encoding {
        Encoding::Vop1 => 0x3F << 25 | dst()? << 17 | op << 9 | src0_field,
        Encoding::Vopc => 0x3E << 25 | op << 17 | vsrc1 << 9 | src0_field,
        _ => op << 25 | dst()? << 17 | vsrc1 << 9 | src0_field,
    }])
}

fn vopc_mask(name: &str) -> u8 {
    if name.starts_with("v_cmpx") {
        code::EXEC_LO
    } else {
        code::VCC_LO
    }
}

fn pack_vop3(
    encoding: Encoding,
    op: u32,
    name: &str,
    v: &Valu,
    lit: &mut Lit,
) -> Result<Vec<u32>, String> {
    if v.sdwa.is_some() || v.dpp.is_some() {
        return Err("VOP3 has no SDWA/DPP form".into());
    }
    if v.src.len() > 3 {
        return Err("VOP3 takes at most three sources".into());
    }
    let mut w1 = 0;
    for (i, s) in v.src.iter().enumerate() {
        let c = match *s {
            Operand::Attr { index, chan, high } if i == 0 => {
                bits(index.into(), 6, "attr")?
                    | bits(chan.into(), 2, "chan")? << 6
                    | u32::from(high) << 8
            }
            _ => src9(s, lit)?,
        };
        w1 |= c << (9 * i);
    }
    let vdst = match v.dst {
        None => 0,
        Some(Operand::Scalar { code, .. }) => code.into(),
        Some(Operand::Vector { reg, .. }) => reg.into(),
        Some(o) => return Err(format!("{o:?} is not a destination")),
    };
    let mut w0 = 0x35 << 26 | op << 16 | u32::from(v.clamp) << 15 | vdst;
    w1 |= bits(v.neg.into(), 3, "neg")? << 29;
    if encoding == Encoding::Vop3p {
        w0 = (w0 & !(0x3F << 26)) | 0x33 << 26;
        w0 |= bits(v.neg_hi.into(), 3, "neg_hi")? << 8
            | bits(v.opsel.into(), 3, "op_sel")? << 11
            | u32::from(v.opsel_hi >> 2 & 1) << 14;
        bits(v.opsel_hi.into(), 3, "op_sel_hi")?;
        w1 |= u32::from(v.opsel_hi & 3) << 27;
    } else {
        w1 |= bits(v.omod.into(), 2, "omod")? << 27;
        match v.carry {
            Some(c) if VOP3B.contains(&name) => w0 |= sreg(&c)? << 8,
            _ => {
                w0 |= bits(v.abs.into(), 3, "abs")? << 8 | bits(v.opsel.into(), 4, "op_sel")? << 11;
            }
        }
    }
    Ok(vec![w0, w1])
}

/// VOP3 opcodes whose bits 14:8 hold a scalar destination (VOP3B), as larp
/// decodes them.
pub const VOP3B: &[&str] = &[
    "v_add_co_u32",
    "v_sub_co_u32",
    "v_subrev_co_u32",
    "v_add_co_ci_u32",
    "v_sub_co_ci_u32",
    "v_subrev_co_ci_u32",
    "v_div_scale_f32",
    "v_div_scale_f64",
    "v_mad_u64_u32",
    "v_mad_i64_i32",
];

// ---------------------------------------------------------------------------
// Templates: a canonical valid instance of every opcode
// ---------------------------------------------------------------------------

/// Raw words of a canonical instance: every register field names a distinct,
/// suitably aligned register, so larp's read-back gives each slot's width.
fn template_words(encoding: Encoding, op: u16, name: &str) -> Vec<u32> {
    let op = u32::from(op);
    // s0.. for destinations, s8.. and s16.. for sources (aligned for 64-bit).
    match encoding {
        Encoding::Sop2 => vec![0b10 << 30 | op << 23 | 16 << 8 | 8],
        Encoding::Sop1 => vec![0x17D << 23 | op << 8 | 8],
        Encoding::Sopc => vec![0x17E << 23 | op << 16 | 16 << 8 | 8],
        Encoding::Sopk if name == "s_setreg_imm32_b32" => vec![0b1011 << 28 | op << 23, 0],
        Encoding::Sopk => vec![0b1011 << 28 | op << 23],
        Encoding::Sopp => vec![0x17F << 23 | op << 16],
        // sdata s0.., sbase s[20:..], soffset null.
        Encoding::Smem => vec![0x3D << 26 | op << 18 | 10, u32::from(code::NULL) << 25],
        Encoding::Vop1 => vec![0x3F << 25 | op << 9 | 264],
        Encoding::Vopc => vec![0x3E << 25 | op << 17 | 16 << 9 | 264],
        Encoding::Vop2 if VOP2_ONLY.contains(&name) => vec![op << 25 | 16 << 9 | 264, 0],
        Encoding::Vop2 => vec![op << 25 | 16 << 9 | 264],
        Encoding::Vop3 | Encoding::Vop3p => {
            let carry_in = name.ends_with("_co_ci_u32") || name == "v_cndmask_b32";
            let compare = encoding == Encoding::Vop3 && op < 0x100;
            let vdst = if compare {
                u32::from(vopc_mask(name))
            } else {
                0
            };
            let src2 = if carry_in {
                u32::from(code::VCC_LO)
            } else {
                256 + 24
            };
            let src0 = if name.starts_with("v_interp_") && encoding == Encoding::Vop3 {
                0
            } else {
                256 + 8
            };
            let mut w0 = (if encoding == Encoding::Vop3 {
                0x35
            } else {
                0x33
            }) << 26
                | op << 16
                | vdst;
            let mut w1 = src2 << 18 | (256 + 16) << 9 | src0;
            if VOP3B.contains(&name) {
                w0 |= u32::from(code::VCC_LO) << 8;
            }
            if encoding == Encoding::Vop3p && !name.starts_with("v_fma_mix") {
                // LLVM's default op_sel_hi: the high halves of all sources.
                w0 |= 1 << 14;
                w1 |= 3 << 27;
            }
            vec![w0, w1]
        }
        Encoding::Vintrp => vec![0x32 << 26 | op << 16 | 8],
        Encoding::Ds => {
            // GWS and ordered-count instructions always address GDS.
            let gds = name.starts_with("ds_gws") || name == "ds_ordered_count";
            vec![
                0x36 << 26 | op << 18 | u32::from(gds) << 17,
                24 << 16 | 16 << 8 | 8,
            ]
        }
        Encoding::Mubuf => vec![
            0x38 << 26 | (op >> 7) << 25 | (op & 0x7F) << 18,
            u32::from(code::ZERO) << 24 | 8,
        ],
        Encoding::Mtbuf => vec![
            0x3A << 26 | 1 << 19 | (op & 7) << 16,
            u32::from(code::ZERO) << 24 | (op >> 3) << 21 | 8,
        ],
        Encoding::Mimg => {
            let bvh = name.starts_with("image_bvh");
            let dmask = if bvh {
                0xF
            } else if name.contains("cmpswap") {
                3
            } else {
                1
            };
            vec![
                0x3C << 26
                    | (op & 0x7F) << 18
                    | u32::from(bvh) << 15
                    | u32::from(bvh) << 12
                    | dmask << 8
                    | op >> 7,
                2 << 21 | 8,
            ]
        }
        Encoding::Flat | Encoding::Global | Encoding::Scratch => {
            let seg = match encoding {
                Encoding::Flat => 0,
                Encoding::Scratch => 1,
                _ => 2,
            };
            vec![
                0x37 << 26 | (op & 0x7F) << 18 | seg << 14,
                u32::from(code::NULL) << 16 | 16 << 8 | 8,
            ]
        }
        // mrt0, all four channels from v0..v3.
        Encoding::Exp => vec![0x3E << 26 | 0xF, 0x0302_0100],
    }
}

/// A valid instance of `encoding`/`opcode` (registers v0/s0 for results,
/// v8/s8, v16/s16, v24 for sources), as larp decodes it, or `None` for an
/// opcode larp does not name. Every template passes [`encode`].
pub fn template(encoding: Encoding, opcode: u16, wave64: bool) -> Option<Fields> {
    let name = name(encoding, opcode)?;
    let inst = decode_one(&template_words(encoding, opcode, name)).ok()?;
    Some(inst.fields(wave64))
}

// ---------------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------------

/// Registers read or written without appearing in [`Fields`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Implicit {
    Scc,
    Vcc,
    Exec,
    M0,
}

/// Value type of an opcode's operands, from its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ty {
    F16,
    F32,
    F64,
    I16,
    U16,
    B16,
    I32,
    U32,
    B32,
    I64,
    U64,
    B64,
    /// Two 16-bit lanes (`v_pk_*`); the element type.
    Packed(PackedTy),
    /// No arithmetic type (memory, control, mixed).
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PackedTy {
    F16,
    I16,
    U16,
    B16,
}

impl Ty {
    fn from_token(t: &str) -> Ty {
        match t {
            "f16" => Ty::F16,
            "f32" => Ty::F32,
            "f64" => Ty::F64,
            "i16" => Ty::I16,
            "u16" => Ty::U16,
            "b16" => Ty::B16,
            "i32" | "i24" => Ty::I32,
            "u32" | "u24" => Ty::U32,
            "b32" => Ty::B32,
            "i64" => Ty::I64,
            "u64" => Ty::U64,
            "b64" => Ty::B64,
            _ => Ty::None,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(
            self,
            Ty::F16 | Ty::F32 | Ty::F64 | Ty::Packed(PackedTy::F16)
        )
    }

    pub fn is_16bit(self) -> bool {
        matches!(self, Ty::F16 | Ty::I16 | Ty::U16 | Ty::B16 | Ty::Packed(_))
    }
}

/// One operand slot of an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slot {
    /// Width in dwords (register range length), as larp decodes it.
    pub dwords: u8,
    /// May name a VGPR (`Operand::Vector`).
    pub vgpr: bool,
    /// May name an SGPR or special scalar register (`Operand::Scalar`:
    /// s0..s105, vcc, ttmp, m0, null, exec). A range of 2 starts at an even
    /// code, of 4 or more at a multiple of 4.
    pub sgpr: bool,
    /// May be an inline constant (`Operand::Const`, see [`code`]).
    pub inline_const: bool,
    /// May be the literal (`Operand::Literal`). One literal value per
    /// instruction (repeat the same value in two slots if needed).
    pub literal: bool,
    /// Fixed operand larp reports here (the implicit VCC of VOP2
    /// `v_cndmask_b32`, a VOPC's VCC/EXEC result...). Use exactly it.
    pub fixed: Option<Operand>,
    /// A lane mask: `dwords` is 1 in wave32 and 2 in wave64 (the shape
    /// shows wave32; [`template`] with `wave64` shows the other).
    pub lane_mask: bool,
}

impl Slot {
    fn vgpr(dwords: u8) -> Slot {
        Slot {
            dwords,
            vgpr: true,
            sgpr: false,
            inline_const: false,
            literal: false,
            fixed: None,
            lane_mask: false,
        }
    }
    fn sgpr(dwords: u8) -> Slot {
        Slot {
            dwords,
            vgpr: false,
            sgpr: true,
            inline_const: false,
            literal: false,
            fixed: None,
            lane_mask: false,
        }
    }
    fn ssrc(dwords: u8) -> Slot {
        Slot {
            dwords,
            vgpr: false,
            sgpr: true,
            inline_const: true,
            literal: true,
            fixed: None,
            lane_mask: false,
        }
    }
    fn vsrc(dwords: u8, literal: bool) -> Slot {
        Slot {
            dwords,
            vgpr: true,
            sgpr: true,
            inline_const: true,
            literal,
            fixed: None,
            lane_mask: false,
        }
    }
    fn fixed(op: Operand) -> Slot {
        let dwords = match op {
            Operand::Scalar { dwords, .. } | Operand::Vector { dwords, .. } => dwords,
            _ => 1,
        };
        Slot {
            dwords,
            vgpr: false,
            sgpr: false,
            inline_const: false,
            literal: false,
            fixed: Some(op),
            lane_mask: false,
        }
    }
}

/// What the 16-bit immediate of a SOPP/SOPK means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Imm {
    /// No immediate, or ignored.
    None,
    /// Signed branch offset in dwords from the next instruction.
    Branch,
    /// `s_waitcnt` counters (vmcnt/expcnt/lgkmcnt).
    Waitcnt,
    /// A hardware register selector (`hwreg(id, offset, size)`).
    Hwreg,
    /// `s_sendmsg` message.
    Sendmsg,
    /// Any 16-bit value (signed or unsigned constant, counts, modes).
    Simm16,
}

/// Memory-instruction details.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Mem {
    pub load: bool,
    pub store: bool,
    pub atomic: bool,
    /// Data/result dwords at the template's flags (MIMG: dmask 1, no d16;
    /// buffers: no tfe).
    pub data_dwords: u8,
    /// MIMG: sampled (has a sampler operand).
    pub sampled: bool,
    /// DS: two offsets (`ds_read2*`...).
    pub ds_pair: bool,
}

/// Everything a generator needs to build a valid [`Fields`] for an opcode.
/// Start from [`OpShape::template`] (a valid instance) and change operands
/// within the slots' rules; [`encode`] rejects anything larp would read
/// back differently.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpShape {
    pub encoding: Encoding,
    pub opcode: u16,
    pub name: &'static str,
    /// The destination (`Fields::*::dst`, or the SMEM data / VINTRP dst).
    pub dst: Option<Slot>,
    /// `Valu::carry`: VOP3B scalar result or the implicit VCC.
    pub carry: Option<Slot>,
    /// `Valu::src` / `Fields::Sop::src` in order.
    pub src: Vec<Slot>,
    pub reads: Vec<Implicit>,
    pub writes: Vec<Implicit>,
    /// Destination type and source type (differ for conversions).
    pub dst_ty: Ty,
    pub src_ty: Ty,
    /// For VOP1/VOP2/VOPC names: the VOP3 opcode of the e64 form.
    pub vop3: Option<u16>,
    /// The VOP1/VOP2/VOPC form has an SDWA / DPP16 / DPP8 variant.
    pub sdwa: bool,
    pub dpp: bool,
    /// Bit masks of `Valu::neg`, `abs`, `opsel`, `neg_hi`, `opsel_hi`
    /// (over sources, bit 3 of `opsel` is the destination) that are
    /// meaningful in this encoding.
    pub neg: u8,
    pub abs: u8,
    pub opsel: u8,
    pub neg_hi: u8,
    pub opsel_hi: u8,
    /// SDWA: sources that may be sign-extended (`Sdwa::sext`).
    pub sext: u8,
    pub clamp: bool,
    pub omod: bool,
    /// Scalar values (distinct SGPRs, literal) a VALU instruction may read.
    pub constant_bus: u8,
    pub imm: Imm,
    pub mem: Option<Mem>,
    /// Exists on RDNA2 (gfx1030, LLVM 18). False for the GFX10.1-only
    /// opcodes larp's Mesa-derived table also names (scalar stores and
    /// atomics, DS `_src2_`, `v_mac_f32`/`v_mad_f32`...) and for the few
    /// LLVM does not know on GFX10 at all; see [`rdna2`].
    pub rdna2: bool,
    /// The name LLVM gives this opcode on gfx1030 when it differs from
    /// larp's (GFX10.3 made the legacy MAD/MAC fused).
    pub rdna2_name: Option<&'static str>,
    /// A valid instance (wave32 lane masks; see [`template`] for wave64).
    pub template: Fields,
}

fn slot_width(op: &Operand) -> u8 {
    match *op {
        Operand::Scalar { dwords, .. } | Operand::Vector { dwords, .. } => dwords,
        _ => 1,
    }
}

const SCC_READERS: &[&str] = &[
    "s_addc_u32",
    "s_subb_u32",
    "s_cselect_b32",
    "s_cselect_b64",
    "s_cmov_b32",
    "s_cmov_b64",
    "s_cmovk_i32",
    "s_cbranch_scc0",
    "s_cbranch_scc1",
];

fn salu_writes_scc(encoding: Encoding, name: &str) -> bool {
    match encoding {
        Encoding::Sopc => true,
        Encoding::Sopk => name.starts_with("s_cmpk_") || name == "s_addk_i32",
        Encoding::Sop2 => {
            !(name.starts_with("s_cselect")
                || name.starts_with("s_mul_")
                || name.starts_with("s_bfm")
                || name.starts_with("s_pack_"))
        }
        Encoding::Sop1 => [
            "s_not",
            "s_wqm",
            "s_bcnt",
            "s_quadmask",
            "s_abs_",
            "s_and",
            "s_or",
            "s_xor",
            "s_nand",
            "s_nor",
            "s_xnor",
        ]
        .iter()
        .any(|p| name.starts_with(p)),
        _ => false,
    }
}

fn types(name: &str) -> (Ty, Ty) {
    let parts: Vec<&str> = name.split('_').collect();
    if let Some(rest) = name.strip_prefix("v_pk_") {
        let p = match rest.rsplit('_').next() {
            Some("f16") => PackedTy::F16,
            Some("i16") => PackedTy::I16,
            Some("u16") => PackedTy::U16,
            _ => PackedTy::B16,
        };
        return (Ty::Packed(p), Ty::Packed(p));
    }
    if parts.len() >= 4 && parts[1] == "cvt" {
        let d = Ty::from_token(parts[parts.len() - 2]);
        let s = Ty::from_token(parts[parts.len() - 1]);
        if d != Ty::None || s != Ty::None {
            return (d, s);
        }
    }
    if parts.len() >= 4 {
        // v_frexp_exp_i32_f32, v_dot2_f32_f16, v_mad_u64_u32...
        let d = Ty::from_token(parts[parts.len() - 2]);
        let s = Ty::from_token(parts[parts.len() - 1]);
        if d != Ty::None && s != Ty::None {
            return (d, s);
        }
    }
    let t = Ty::from_token(parts.last().copied().unwrap_or(""));
    (t, t)
}

fn sopp_imm(name: &str) -> Imm {
    match name {
        "s_branch" => Imm::Branch,
        n if n.starts_with("s_cbranch_") => Imm::Branch,
        "s_waitcnt" => Imm::Waitcnt,
        "s_sendmsg" | "s_sendmsghalt" => Imm::Sendmsg,
        "s_endpgm"
        | "s_endpgm_saved"
        | "s_endpgm_ordered_ps_done"
        | "s_code_end"
        | "s_barrier"
        | "s_wakeup"
        | "s_icache_inv"
        | "s_ttracedata"
        | "s_dcache_inv"
        | "s_wait_idle" => Imm::None,
        _ => Imm::Simm16,
    }
}

/// Shape of `name` in `encoding`. Panics on a name larp does not decode in
/// that encoding (use [`opcode`] to test first).
pub fn shape(encoding: Encoding, name: &str) -> OpShape {
    let op = opcode(encoding, name).unwrap_or_else(|| panic!("{encoding:?} has no opcode {name}"));
    let name = self::name(encoding, op).expect("named");
    let template =
        template(encoding, op, false).unwrap_or_else(|| panic!("no template for {name}"));
    let (dst_ty, src_ty) = types(name);
    let mut s = OpShape {
        encoding,
        opcode: op,
        name,
        dst: None,
        carry: None,
        src: vec![],
        reads: vec![],
        writes: vec![],
        dst_ty,
        src_ty,
        vop3: None,
        sdwa: false,
        dpp: false,
        neg: 0,
        abs: 0,
        opsel: 0,
        neg_hi: 0,
        opsel_hi: 0,
        sext: 0,
        clamp: false,
        omod: false,
        constant_bus: 0,
        imm: Imm::None,
        mem: None,
        rdna2: rdna2(encoding, name),
        rdna2_name: rdna2_name(name),
        template: template.clone(),
    };
    if SCC_READERS.contains(&name) {
        s.reads.push(Implicit::Scc);
    }
    match &template {
        Fields::Sop { dst, src, imm } => {
            s.dst = dst.as_ref().map(|d| Slot::sgpr(slot_width(d)));
            s.src = src
                .iter()
                .map(|o| match o {
                    Operand::Literal(_) => Slot {
                        literal: true,
                        ..Slot::fixed(Operand::Literal(0))
                    },
                    _ if encoding == Encoding::Sopk => Slot::sgpr(slot_width(o)),
                    _ => Slot::ssrc(slot_width(o)),
                })
                .collect();
            if let Some(l) = s
                .src
                .iter_mut()
                .find(|l| l.fixed == Some(Operand::Literal(0)))
            {
                l.fixed = None;
            }
            if imm.is_some() {
                s.imm = match name {
                    "s_call_b64" => Imm::Branch,
                    "s_getreg_b32" | "s_setreg_b32" | "s_setreg_imm32_b32" => Imm::Hwreg,
                    n if n.starts_with("s_waitcnt_") => Imm::Simm16,
                    _ => Imm::Simm16,
                };
            }
            if salu_writes_scc(encoding, name) {
                s.writes.push(Implicit::Scc);
            }
            if name.contains("saveexec") || name.contains("wrexec") {
                s.reads.push(Implicit::Exec);
                s.writes.push(Implicit::Exec);
            }
            if name.starts_with("s_movrel") {
                s.reads.push(Implicit::M0);
            }
            if name.starts_with("s_cbranch_vcc") {
                s.reads.push(Implicit::Vcc);
            }
        }
        Fields::Sopp { .. } => {
            s.imm = sopp_imm(name);
            if name.starts_with("s_cbranch_vcc") {
                s.reads.push(Implicit::Vcc);
            }
            if name.starts_with("s_cbranch_exec") {
                s.reads.push(Implicit::Exec);
            }
            if name.starts_with("s_sendmsg") {
                s.reads.push(Implicit::M0);
            }
        }
        Fields::Smem { data, base, .. } => {
            s.dst = data.as_ref().map(|d| Slot::sgpr(slot_width(d)));
            s.src = vec![Slot::sgpr(slot_width(base)), Slot::sgpr(1)];
            s.mem = Some(Mem {
                load: name.contains("load"),
                store: name.contains("store"),
                atomic: name.contains("atomic"),
                data_dwords: data.as_ref().map_or(0, slot_width),
                ..Mem::default()
            });
        }
        Fields::Valu(v) => valu_shape(&mut s, v),
        Fields::Vintrp { dst, .. } => {
            s.dst = Some(Slot::vgpr(slot_width(dst)));
            s.src = vec![
                if name == "v_interp_mov_f32" {
                    Slot {
                        inline_const: true,
                        ..Slot::fixed(Operand::Const(0))
                    }
                } else {
                    Slot::vgpr(1)
                },
                Slot::fixed(Operand::Attr {
                    index: 0,
                    chan: 0,
                    high: false,
                }),
            ];
            s.reads = vec![Implicit::M0, Implicit::Exec];
        }
        Fields::Ds {
            dst, addr, data, ..
        } => {
            s.dst = dst.as_ref().map(|d| Slot::vgpr(slot_width(d)));
            s.src = addr
                .iter()
                .chain(data)
                .map(|o| Slot::vgpr(slot_width(o)))
                .collect();
            s.reads.push(Implicit::Exec);
            if name.starts_with("ds_gws")
                || name.contains("ordered")
                || name.contains("addtid")
                || matches!(name, "ds_append" | "ds_consume")
            {
                s.reads.push(Implicit::M0);
            }
            s.mem = Some(Mem {
                load: name.contains("read"),
                store: name.contains("write"),
                atomic: dst.is_some() && !name.contains("read"),
                data_dwords: dst.as_ref().or(data.first()).map_or(0, slot_width),
                ds_pair: name.contains("read2")
                    || name.contains("write2")
                    || name.contains("wrxchg2"),
                ..Mem::default()
            });
        }
        Fields::Buffer { data, addr, .. } => {
            s.dst = data.as_ref().map(|d| Slot::vgpr(slot_width(d)));
            s.src = vec![
                Slot::vgpr(slot_width(addr)),
                Slot::sgpr(4),
                Slot {
                    literal: false,
                    ..Slot::ssrc(1)
                },
            ];
            s.reads.push(Implicit::Exec);
            if name.contains("lds") {
                s.reads.push(Implicit::M0);
            }
            s.mem = Some(Mem {
                load: name.contains("load"),
                store: name.contains("store"),
                atomic: name.contains("atomic"),
                data_dwords: data.as_ref().map_or(0, slot_width),
                ..Mem::default()
            });
        }
        Fields::Image {
            data,
            addr,
            sampler,
            rsrc,
            ..
        } => {
            s.dst = Some(Slot::vgpr(slot_width(data)));
            s.src = addr.iter().map(|a| Slot::vgpr(slot_width(a))).collect();
            s.src.push(Slot::sgpr(slot_width(rsrc)));
            if sampler.is_some() {
                s.src.push(Slot::sgpr(4));
            }
            s.reads.push(Implicit::Exec);
            s.mem = Some(Mem {
                load: !name.starts_with("image_store") && !name.starts_with("image_atomic"),
                store: name.starts_with("image_store"),
                atomic: name.starts_with("image_atomic"),
                data_dwords: slot_width(data),
                sampled: sampler.is_some(),
                ..Mem::default()
            });
        }
        Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            ..
        } => {
            s.dst = dst.as_ref().map(|d| Slot::vgpr(slot_width(d)));
            s.src = addr
                .iter()
                .chain(data)
                .map(|o| Slot::vgpr(slot_width(o)))
                .chain(saddr.iter().map(|o| Slot::sgpr(slot_width(o))))
                .collect();
            s.reads.push(Implicit::Exec);
            s.mem = Some(Mem {
                load: name.contains("_load_"),
                store: name.contains("_store_"),
                atomic: name.contains("_atomic_"),
                data_dwords: dst.as_ref().or(data.as_ref()).map_or(0, slot_width),
                ..Mem::default()
            });
        }
        Fields::Exp { .. } => {
            s.src = vec![Slot::vgpr(1); 4];
            s.reads.push(Implicit::Exec);
        }
    }
    s
}

fn valu_shape(s: &mut OpShape, v: &Valu) {
    let name = s.name;
    let enc = s.encoding;
    s.reads.push(Implicit::Exec);
    if matches!(name, "v_nop" | "v_pipeflush" | "v_clrexcp") {
        return;
    }
    let compare = enc == Encoding::Vopc || (enc == Encoding::Vop3 && s.opcode < 0x100);
    let vop3 = matches!(enc, Encoding::Vop3 | Encoding::Vop3p);
    let carry_in = name.ends_with("_co_ci_u32") || name == "v_cndmask_b32";
    let lanes = |s: Slot| Slot {
        lane_mask: true,
        ..s
    };
    let lanes_slot = |op: Option<Operand>| {
        op.map(|o| {
            lanes(if vop3 {
                Slot::sgpr(slot_width(&o))
            } else {
                Slot::fixed(o)
            })
        })
    };
    s.dst = v.dst.map(|d| match d {
        Operand::Scalar { .. } if compare && name.starts_with("v_cmpx") => lanes(Slot::fixed(d)),
        Operand::Scalar { dwords, .. } if compare && vop3 => lanes(Slot::sgpr(dwords)),
        Operand::Scalar { .. } if compare => lanes(Slot::fixed(d)),
        Operand::Scalar { dwords, .. } => Slot::sgpr(dwords),
        Operand::Vector { dwords, .. } => Slot::vgpr(dwords),
        _ => Slot::fixed(d),
    });
    s.carry = lanes_slot(v.carry);
    let mk_ak = VOP2_ONLY.contains(&name);
    s.src = v
        .src
        .iter()
        .enumerate()
        .map(|(i, o)| match *o {
            Operand::Literal(_) => Slot {
                literal: true,
                ..Slot::fixed(*o)
            },
            Operand::Attr { .. } => Slot::fixed(*o),
            Operand::Scalar { dwords, .. } if carry_in && i == 2 => lanes(if vop3 {
                Slot::sgpr(dwords)
            } else {
                Slot::fixed(*o)
            }),
            _ => {
                let w = slot_width(o);
                if vop3 || i == 0 {
                    // VOP3 on GFX10 takes a literal in any source.
                    Slot::vsrc(w, true)
                } else {
                    Slot::vgpr(w)
                }
            }
        })
        .collect();
    for slot in &mut s.src {
        if slot.literal && slot.fixed.is_some() {
            slot.fixed = None;
            slot.vgpr = false;
            slot.sgpr = false;
        }
    }
    match name {
        "v_readlane_b32" => {
            s.src[0] = Slot::vgpr(1);
            s.src[1] = Slot {
                vgpr: false,
                ..Slot::vsrc(1, false)
            };
        }
        "v_writelane_b32" => {
            s.src[0] = Slot {
                vgpr: false,
                ..Slot::vsrc(1, true)
            };
            s.src[1] = Slot {
                vgpr: false,
                ..Slot::vsrc(1, false)
            };
        }
        "v_readfirstlane_b32" => s.src[0] = Slot::vgpr(1),
        n if n.starts_with("v_movrel") || n == "v_swap_b32" || n == "v_swaprel_b32" => {
            s.src[0] = Slot::vgpr(slot_width(&v.src[0]));
        }
        _ => {}
    }
    if name.starts_with("v_movrel") || name == "v_swaprel_b32" || name.starts_with("v_interp_") {
        s.reads.push(Implicit::M0);
    }
    if name.starts_with("v_cmpx") {
        s.writes.push(Implicit::Exec);
    } else if compare && !vop3 {
        s.writes.push(Implicit::Vcc);
    }
    if !vop3 && (carry_in) {
        s.reads.push(Implicit::Vcc);
        if name.ends_with("_co_ci_u32") {
            s.writes.push(Implicit::Vcc);
        }
    }
    if name.starts_with("v_div_fmas") {
        s.reads.push(Implicit::Vcc);
    }
    if name.starts_with("v_div_scale") {
        // Result flag goes to the VOP3B sdst.
    }
    let n = v.src.len() as u8;
    let all = (1u8 << n) - 1;
    let fsrc = float_srcs(name, &v.src);
    s.constant_bus = match enc {
        Encoding::Vop3 | Encoding::Vop3p => {
            if matches!(name, "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64") {
                1
            } else {
                2
            }
        }
        _ => 1,
    };
    match enc {
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc => {
            s.vop3 = opcode(Encoding::Vop3, name);
            let wide = v
                .src
                .iter()
                .chain(v.dst.iter())
                .any(|o| slot_width(o) > 1 && !matches!(o, Operand::Scalar { .. }));
            let plain = !mk_ak
                && !wide
                && !name.starts_with("v_movrel")
                && !matches!(
                    name,
                    "v_readfirstlane_b32"
                        | "v_swap_b32"
                        | "v_swaprel_b32"
                        | "v_fmac_f32"
                        | "v_fmac_f16"
                        | "v_fmac_legacy_f32"
                        | "v_mac_legacy_f32"
                        | "v_pipeflush"
                );
            s.dpp = plain && !compare;
            s.sdwa = plain;
            // Input modifiers of the SDWA/DPP forms: neg/abs on float
            // sources, sext (SDWA) on integer ones.
            s.neg = fsrc & 3;
            s.abs = fsrc & 3;
            s.sext = !fsrc & all & 3;
            s.clamp = enc != Encoding::Vopc;
            // The VOP3 form's output modifier (SDWA on GFX10 has none).
            s.omod = s.dst_ty.is_float() && !s.dst_ty.is_16bit() && enc != Encoding::Vopc;
        }
        Encoding::Vop3 => {
            let vop3b = VOP3B.contains(&name);
            s.neg = fsrc;
            if !vop3b {
                s.abs = fsrc;
            }
            s.omod = s.dst_ty.is_float() && !s.dst_ty.is_16bit() && !compare;
            s.clamp = (s.dst_ty.is_float() && !compare)
                || (compare && s.src_ty.is_float() && !name.contains("class"))
                || INT_CLAMP.contains(&name);
            if !vop3b && (s.src_ty.is_16bit() || s.dst_ty.is_16bit()) {
                s.opsel = all | 8;
            }
        }
        Encoding::Vop3p => {
            s.neg = fsrc;
            s.neg_hi = fsrc;
            s.opsel = all;
            s.opsel_hi = all;
            s.clamp = true;
        }
        _ => {}
    }
}

/// Whether `name` in `encoding` exists on RDNA2 (gfx1030), per LLVM 18's
/// disassembler (scripts/encode_llvm_check.py, every opcode tried with
/// random legal operands on gfx1030 and gfx1010).
pub fn rdna2(encoding: Encoding, name: &str) -> bool {
    let gfx10_1_only = match encoding {
        Encoding::Ds => name.contains("_src2_"),
        Encoding::Smem => {
            [
                "s_atomic_",
                "s_buffer_atomic_",
                "s_store_",
                "s_buffer_store_",
                "s_scratch_",
                "s_dcache_discard",
            ]
            .iter()
            .any(|p| name.starts_with(p))
                || matches!(name, "s_dcache_wb" | "s_get_waveid_in_workgroup")
        }
        Encoding::Vop2 => matches!(name, "v_mac_f32" | "v_madak_f32" | "v_madmk_f32"),
        Encoding::Vop3 => matches!(name, "v_mac_f32" | "v_mad_f32" | "v_mul_lo_i32"),
        _ => false,
    };
    // Unknown to LLVM on GFX10. The GWS ones LLVM encodes with data0 in
    // the ADDR field (bits 7:0), where larp reads it from DATA0 (15:8).
    let llvm_unknown = matches!(
        name,
        "ds_gws_init"
            | "ds_gws_barrier"
            | "ds_gws_sema_br"
            | "buffer_load_format_d16_hi_x"
            | "buffer_store_format_d16_hi_x"
            | "s_mov_fed_b32"
    );
    !gfx10_1_only && !llvm_unknown
}

/// LLVM's gfx1030 name for an opcode larp names differently.
pub fn rdna2_name(name: &str) -> Option<&'static str> {
    match name {
        "v_mac_legacy_f32" => Some("v_fmac_legacy_f32"),
        "v_mad_legacy_f32" => Some("v_fma_legacy_f32"),
        _ => None,
    }
}

/// Integer VOP3 opcodes that take `clamp` (saturate), per LLVM's GFX10
/// definitions; float opcodes all do.
const INT_CLAMP: &[&str] = &[
    "v_add_co_ci_u32",
    "v_add_co_u32",
    "v_add_nc_i16",
    "v_add_nc_i32",
    "v_add_nc_u16",
    "v_add_nc_u32",
    "v_mad_i16",
    "v_mad_i32_i16",
    "v_mad_i32_i24",
    "v_mad_i64_i32",
    "v_mad_u16",
    "v_mad_u32_u16",
    "v_mad_u32_u24",
    "v_mad_u64_u32",
    "v_max3_i16",
    "v_max3_u16",
    "v_med3_i16",
    "v_med3_u16",
    "v_min3_i16",
    "v_min3_u16",
    "v_mqsad_pk_u16_u8",
    "v_mqsad_u32_u8",
    "v_msad_u8",
    "v_mul_i32_i24",
    "v_mul_u32_u24",
    "v_qsad_pk_u16_u8",
    "v_sad_hi_u8",
    "v_sad_u16",
    "v_sad_u32",
    "v_sad_u8",
    "v_sub_co_ci_u32",
    "v_sub_co_u32",
    "v_sub_nc_i16",
    "v_sub_nc_i32",
    "v_sub_nc_u16",
    "v_sub_nc_u32",
    "v_subrev_co_ci_u32",
    "v_subrev_co_u32",
    "v_subrev_nc_u32",
];

/// Mask of the sources that take float input modifiers (neg/abs).
fn float_srcs(name: &str, src: &[Operand]) -> u8 {
    let (_, src_ty) = types(name);
    let float = src_ty.is_float() || name == "v_cndmask_b32" || name.starts_with("v_fma_mix");
    let mut mask = 0;
    for (i, o) in src.iter().enumerate() {
        let int_arg = i >= 1
            && (name.contains("class") || name.contains("ldexp") || name.contains("trig_preop"));
        let carry = i == 2 && name == "v_cndmask_b32";
        if float && !int_arg && !carry && !matches!(o, Operand::Literal(_) | Operand::Attr { .. }) {
            mask |= 1 << i;
        }
    }
    mask
}

/// Address dwords larp expects for `image_*` opcode `name` at `dim`/`a16`
/// (one VGPR range, or this many NSA VGPRs).
pub fn image_addr_dwords(name: &str, dim: u8, a16: bool) -> Option<u8> {
    let op = u32::from(opcode(Encoding::Mimg, name)?);
    let w0 = 0x3C << 26 | (op & 0x7F) << 18 | u32::from(dim & 7) << 3 | 1 << 8 | op >> 7;
    let w1 = u32::from(a16) << 30;
    match decode_one(&[w0, w1]).ok()?.fields(false) {
        Fields::Image { addr, .. } => Some(slot_width(&addr[0])),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Random legal instances (tests, LLVM cross-check, generators)
// ---------------------------------------------------------------------------

/// A small deterministic PRNG (xorshift64*), so cases reproduce by seed.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn below(&mut self, n: u32) -> u32 {
        (self.next_u64() >> 32) as u32 % n.max(1)
    }
    pub fn chance(&mut self, num: u32, den: u32) -> bool {
        self.below(den) < num
    }
    pub fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u32) as usize]
    }
}

fn rand_sgpr(rng: &mut Rng, dwords: u8) -> u8 {
    let align = match dwords {
        1 => 1,
        2 => 2,
        _ => 4,
    };
    let specials: &[u8] = match dwords {
        1 => &[
            code::VCC_LO,
            code::VCC_HI,
            code::M0,
            code::NULL,
            code::EXEC_LO,
            code::EXEC_HI,
            code::TTMP0,
        ],
        2 => &[code::VCC_LO, code::EXEC_LO, code::TTMP0],
        _ => &[code::TTMP0],
    };
    if rng.chance(1, 5) {
        return rng.pick(specials);
    }
    let top = (u32::from(code::MAX_SGPR) + 1).saturating_sub(u32::from(dwords)) / align;
    (rng.below(top + 1) * align) as u8
}

fn rand_vgpr(rng: &mut Rng, dwords: u8) -> u8 {
    rng.below(257 - u32::from(dwords)) as u8
}

fn rand_const(rng: &mut Rng) -> u8 {
    match rng.below(3) {
        0 => 128 + rng.below(65) as u8,
        1 => 193 + rng.below(16) as u8,
        _ => rng.pick(&code::FLOATS),
    }
}

fn rand_operand(rng: &mut Rng, slot: &Slot, lit: &mut Option<u32>, bus: &mut u8) -> Operand {
    if let Some(f) = slot.fixed {
        return f;
    }
    let mut kinds = vec![];
    if slot.vgpr {
        kinds.extend([0, 0, 0]);
    }
    if slot.sgpr && *bus > 0 {
        kinds.extend([1, 1]);
    }
    if slot.inline_const {
        kinds.push(2);
    }
    if slot.literal && *bus > 0 {
        kinds.push(3);
    }
    if kinds.is_empty() {
        kinds.push(if slot.vgpr {
            0
        } else if slot.sgpr {
            1
        } else if slot.inline_const {
            2
        } else {
            3
        });
    }
    match rng.pick(&kinds) {
        0 => Operand::Vector {
            reg: rand_vgpr(rng, slot.dwords),
            dwords: slot.dwords,
        },
        1 => {
            *bus = bus.saturating_sub(1);
            Operand::Scalar {
                code: rand_sgpr(rng, slot.dwords),
                dwords: slot.dwords,
            }
        }
        2 => Operand::Const(rand_const(rng)),
        _ => {
            *bus = bus.saturating_sub(1);
            let v = *lit.get_or_insert_with(|| rng.next_u64() as u32);
            Operand::Literal(v)
        }
    }
}

/// A random instance of `shape` that [`encode`] accepts (registers, inline
/// constants, literals, modifiers, flags and forms all randomised within the
/// shape's rules), or `None` if this draw broke a rule larp enforces.
pub fn random_fields(shape: &OpShape, rng: &mut Rng, wave64: bool) -> Fields {
    let base = template(shape.encoding, shape.opcode, wave64).expect("template");
    let reg = |rng: &mut Rng, op: &Operand| -> Operand {
        match *op {
            Operand::Vector { dwords, .. } => Operand::Vector {
                reg: rand_vgpr(rng, dwords),
                dwords,
            },
            Operand::Scalar { dwords, .. } => Operand::Scalar {
                code: rand_sgpr(rng, dwords),
                dwords,
            },
            o => o,
        }
    };
    let cache = |rng: &mut Rng| Cache {
        glc: rng.chance(1, 2),
        slc: rng.chance(1, 2),
        dlc: rng.chance(1, 2),
    };
    match base {
        Fields::Sop { dst, src, imm } => {
            let mut lit = None;
            let mut bus = 2;
            let src = src
                .iter()
                .zip(&shape.src)
                .map(|(o, slot)| {
                    if let Operand::Literal(_) = o {
                        Operand::Literal(rng.next_u64() as u32)
                    } else {
                        rand_operand(rng, slot, &mut lit, &mut bus)
                    }
                })
                .collect();
            Fields::Sop {
                dst: dst.map(|d| reg(rng, &d)),
                src,
                imm: imm.map(|_| rng.next_u64() as u16),
            }
        }
        Fields::Sopp { .. } => Fields::Sopp {
            imm: if shape.imm == Imm::None {
                0
            } else {
                rng.next_u64() as u16
            },
        },
        Fields::Smem { data, base, .. } => {
            let b = match base {
                Operand::Scalar { dwords, .. } => {
                    let mut c = rand_sgpr(rng, dwords);
                    if !c.is_multiple_of(dwords.min(4)) {
                        c = 0;
                    }
                    Operand::Scalar { code: c, dwords }
                }
                o => o,
            };
            Fields::Smem {
                data: data.map(|d| reg(rng, &d)),
                base: b,
                offset: (rng.next_u64() as i32) >> 11,
                soffset: if rng.chance(1, 2) {
                    Operand::Scalar {
                        code: code::NULL,
                        dwords: 1,
                    }
                } else {
                    Operand::Scalar {
                        code: rand_sgpr(rng, 1),
                        dwords: 1,
                    }
                },
                cache: Cache {
                    glc: rng.chance(1, 2),
                    slc: false,
                    dlc: rng.chance(1, 2),
                },
            }
        }
        Fields::Valu(v) => Fields::Valu(random_valu(shape, v, rng, wave64)),
        Fields::Vintrp { dst, src, attr } => Fields::Vintrp {
            dst: reg(rng, &dst),
            src: match src {
                Operand::Const(_) => Operand::Const(rng.below(3) as u8),
                o => reg(rng, &o),
            },
            attr: match attr {
                Operand::Attr { .. } => Operand::Attr {
                    index: rng.below(33) as u8,
                    chan: rng.below(4) as u8,
                    high: false,
                },
                o => o,
            },
        },
        Fields::Ds { .. } if shape.name == "ds_nop" => base,
        Fields::Ds {
            dst, addr, data, ..
        } => Fields::Ds {
            dst: dst.map(|d| reg(rng, &d)),
            addr: addr.map(|a| reg(rng, &a)),
            data: data.iter().map(|d| reg(rng, d)).collect(),
            offset0: rng.next_u64() as u8,
            offset1: rng.next_u64() as u8,
            gds: match shape.name {
                n if n.starts_with("ds_gws") || n == "ds_ordered_count" => true,
                "ds_permute_b32" | "ds_bpermute_b32" => false,
                _ => rng.chance(1, 4),
            },
        },
        Fields::Buffer { .. } if shape.name.ends_with("_inv") => base,
        Fields::Buffer {
            data, format, lds, ..
        } => {
            let atomic = shape.mem.is_some_and(|m| m.atomic);
            let (offen, idxen) = (rng.chance(1, 2), rng.chance(1, 2));
            let tfe = data.is_some() && shape.mem.is_some_and(|m| m.load) && rng.chance(1, 4);
            let data = data.map(|d| {
                let w = slot_width(&d) + u8::from(tfe);
                Operand::Vector {
                    reg: rand_vgpr(rng, w),
                    dwords: w,
                }
            });
            let aw = 1 + u8::from(offen && idxen);
            Fields::Buffer {
                data,
                addr: Operand::Vector {
                    reg: rand_vgpr(rng, aw),
                    dwords: aw,
                },
                rsrc: Operand::Scalar {
                    code: rand_sgpr(rng, 4),
                    dwords: 4,
                },
                soffset: match rng.below(3) {
                    0 => Operand::Scalar {
                        code: rand_sgpr(rng, 1),
                        dwords: 1,
                    },
                    1 => Operand::Const(rand_const(rng)),
                    _ => Operand::Scalar {
                        code: code::NULL,
                        dwords: 1,
                    },
                },
                offset: rng.below(4096) as u16,
                offen,
                idxen,
                format: format.map(|_| rng.below(128) as u8),
                lds: lds && false,
                tfe,
                cache: Cache {
                    dlc: !atomic && rng.chance(1, 2),
                    ..cache(rng)
                },
            }
        }
        Fields::Image {
            data,
            sampler,
            r128,
            dmask,
            ..
        } => {
            let name = shape.name;
            let bvh = name.starts_with("image_bvh");
            let a16 = rng.chance(1, 3);
            // Sampling (and LOD queries) take no MSAA dims (6, 7).
            let sampled = sampler.is_some();
            let dim = if bvh {
                0
            } else {
                rng.below(if sampled { 6 } else { 8 }) as u8
            };
            let count = image_addr_dwords(name, dim, a16).unwrap_or(1);
            let dmask = if bvh {
                dmask
            } else if name.starts_with("image_gather4") {
                1 << rng.below(4)
            } else if shape.mem.is_some_and(|m| m.atomic) {
                dmask
            } else {
                1 + rng.below(15) as u8
            };
            let d16 = !bvh
                && !shape.mem.is_some_and(|m| m.atomic)
                && rng.chance(1, 4)
                && !name.contains("get_resinfo")
                && !name.contains("_pck")
                && name != "image_get_lod";
            let (tfe, lwe) = if bvh {
                (false, false)
            } else {
                (rng.chance(1, 6), rng.chance(1, 8))
            };
            let mut n = if name.starts_with("image_gather4") {
                4
            } else {
                dmask.count_ones().max(1) as u8
            };
            if bvh {
                n = slot_width(&data);
            } else {
                if d16 {
                    n = n.div_ceil(2);
                }
                n += u8::from(tfe || lwe);
            }
            let nsa = count > 1 && count <= 13 && rng.chance(1, 2);
            let addr = if nsa {
                (0..count)
                    .map(|_| Operand::Vector {
                        reg: rand_vgpr(rng, 1),
                        dwords: 1,
                    })
                    .collect()
            } else {
                vec![Operand::Vector {
                    reg: rand_vgpr(rng, count),
                    dwords: count,
                }]
            };
            let r128 = if bvh { r128 } else { rng.chance(1, 2) };
            Fields::Image {
                data: Operand::Vector {
                    reg: rand_vgpr(rng, n),
                    dwords: n,
                },
                addr,
                rsrc: Operand::Scalar {
                    // In range as 8 dwords even with r128: LLVM's GFX10
                    // disassembler always reads a 256-bit resource.
                    code: rand_sgpr(rng, 8),
                    dwords: if r128 { 4 } else { 8 },
                },
                sampler: sampler.map(|_| Operand::Scalar {
                    code: rand_sgpr(rng, 4) & !3,
                    dwords: 4,
                }),
                dmask,
                dim,
                unorm: bvh || rng.chance(1, 2),
                r128,
                a16,
                d16,
                tfe,
                lwe,
                cache: if bvh { Cache::default() } else { cache(rng) },
            }
        }
        Fields::Flat {
            dst, data, saddr, ..
        } => {
            let enc = shape.encoding;
            let atomic = shape.mem.is_some_and(|m| m.atomic);
            let glc = rng.chance(1, 2);
            let use_saddr = enc != Encoding::Flat && rng.chance(1, 2);
            let saddr_op = saddr.map(|s| {
                if use_saddr {
                    let w = slot_width(&s);
                    let mut c = rand_sgpr(rng, w);
                    if c == code::NULL || (w == 2 && !c.is_multiple_of(2)) {
                        c = 0;
                    }
                    Operand::Scalar { code: c, dwords: w }
                } else {
                    s
                }
            });
            let addr = match enc {
                Encoding::Flat => Some(Operand::Vector {
                    reg: rand_vgpr(rng, 2),
                    dwords: 2,
                }),
                Encoding::Global => {
                    let w = if use_saddr { 1 } else { 2 };
                    Some(Operand::Vector {
                        reg: rand_vgpr(rng, w),
                        dwords: w,
                    })
                }
                _ => (!use_saddr).then(|| Operand::Vector {
                    reg: rand_vgpr(rng, 1),
                    dwords: 1,
                }),
            };
            let dst = if atomic {
                if glc {
                    let w = match (dst, data) {
                        (Some(d), _) => slot_width(&d),
                        (None, Some(d)) if shape.name.contains("cmpswap") => slot_width(&d) / 2,
                        (None, Some(d)) => slot_width(&d),
                        _ => 1,
                    };
                    Some(Operand::Vector {
                        reg: rand_vgpr(rng, w),
                        dwords: w,
                    })
                } else {
                    None
                }
            } else {
                dst.map(|d| reg(rng, &d))
            };
            Fields::Flat {
                dst,
                addr,
                data: data.map(|d| reg(rng, &d)),
                saddr: saddr_op,
                offset: if enc == Encoding::Flat {
                    rng.below(2048) as i16
                } else {
                    rng.below(4096) as i16 - 2048
                },
                lds: false,
                cache: Cache {
                    glc,
                    slc: rng.chance(1, 2),
                    dlc: rng.chance(1, 2),
                },
            }
        }
        Fields::Exp { .. } => {
            let compr = rng.chance(1, 3);
            let mut src = [None; 4];
            if compr {
                for pair in 0..2 {
                    if rng.chance(2, 3) {
                        let r = Operand::Vector {
                            reg: rand_vgpr(rng, 1),
                            dwords: 1,
                        };
                        src[2 * pair] = Some(r);
                        src[2 * pair + 1] = Some(r);
                    }
                }
            } else {
                for s in &mut src {
                    if rng.chance(2, 3) {
                        *s = Some(Operand::Vector {
                            reg: rand_vgpr(rng, 1),
                            dwords: 1,
                        });
                    }
                }
            }
            Fields::Exp {
                // mrt0-7, mrtz, null, pos0-3, prim, param0-31.
                target: match rng.below(4) {
                    0 => rng.below(10) as u8,
                    1 => 12 + rng.below(4) as u8,
                    2 => 20,
                    _ => 32 + rng.below(32) as u8,
                },
                src,
                compr,
                done: rng.chance(1, 2),
                vm: rng.chance(1, 2),
            }
        }
    }
}

fn random_valu(shape: &OpShape, base: Valu, rng: &mut Rng, wave64: bool) -> Valu {
    if matches!(shape.name, "v_nop" | "v_pipeflush" | "v_clrexcp") {
        return base;
    }
    let _ = wave64;
    let mut v = base.clone();
    let enc = shape.encoding;
    let e32 = matches!(enc, Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc);
    let form = if e32 {
        match rng.below(6) {
            0 if shape.sdwa => 1,
            1 if shape.dpp => 2,
            2 if shape.dpp => 3,
            _ => 0,
        }
    } else {
        0
    };
    let mut lit = None;
    let mut bus = shape.constant_bus;
    v.src = base
        .src
        .iter()
        .zip(&shape.src)
        .enumerate()
        .map(|(i, (o, slot))| {
            let mut slot = *slot;
            slot.dwords = slot_width(o);
            if slot.fixed.is_some() {
                return *o;
            }
            if form == 1 {
                slot.literal = false;
                if i > 1 {
                    return *o;
                }
                if slot.fixed.is_none() {
                    slot.vgpr = true;
                    slot.sgpr = true;
                    slot.inline_const = true;
                }
            }
            if form >= 2 {
                slot = Slot::vgpr(slot.dwords);
            }
            if matches!(o, Operand::Literal(_)) {
                let x = *lit.get_or_insert_with(|| rng.next_u64() as u32);
                return Operand::Literal(x);
            }
            if form == 1 {
                let mut b = 1;
                return rand_operand(rng, &slot, &mut None, &mut b);
            }
            rand_operand(rng, &slot, &mut lit, &mut bus)
        })
        .collect();
    // A literal madmk/madak K and src0 literal must agree: already shared.
    if let Some(d) = shape.dst
        && d.fixed.is_none()
    {
        v.dst = Some(match v.dst.unwrap() {
            Operand::Scalar { dwords, .. } => {
                let mut c = rand_sgpr(rng, dwords);
                if c == code::NULL && !rng.chance(1, 2) {
                    c = 0;
                }
                Operand::Scalar { code: c, dwords }
            }
            Operand::Vector { dwords, .. } => Operand::Vector {
                reg: rand_vgpr(rng, dwords),
                dwords,
            },
            o => o,
        });
    }
    if let Some(c) = shape.carry
        && c.fixed.is_none()
        && let Some(Operand::Scalar { dwords, .. }) = v.carry
    {
        v.carry = Some(Operand::Scalar {
            code: rand_sgpr(rng, dwords),
            dwords,
        });
    }
    let m = |rng: &mut Rng, mask: u8| (rng.next_u64() as u8) & mask;
    v.neg = m(rng, shape.neg);
    v.abs = m(rng, shape.abs);
    v.clamp = shape.clamp && rng.chance(1, 4);
    v.omod = if shape.omod { rng.below(4) as u8 } else { 0 };
    if enc == Encoding::Vop3 {
        v.opsel = m(rng, shape.opsel);
    }
    if enc == Encoding::Vop3p {
        v.neg_hi = m(rng, shape.neg_hi);
        v.opsel = m(rng, shape.opsel);
        v.opsel_hi = m(rng, shape.opsel_hi);
    }
    let compare = enc == Encoding::Vopc;
    match form {
        1 => {
            v.dpp = None;
            v.sdwa = Some(Sdwa {
                dst_sel: if compare { 6 } else { rng.below(7) as u8 },
                dst_unused: if compare { 0 } else { rng.below(3) as u8 },
                src_sel: [rng.below(7) as u8, rng.below(7) as u8],
                sext: m(rng, shape.sext),
            });
            v.omod = 0;
            if compare {
                v.clamp = false;
                if !shape.name.starts_with("v_cmpx") && rng.chance(1, 2) {
                    let lanes = if wave64 { 2 } else { 1 };
                    v.dst = Some(Operand::Scalar {
                        code: rand_sgpr(rng, lanes),
                        dwords: lanes,
                    });
                }
            }
            if enc == Encoding::Vop1 || v.src.len() < 2 {
                v.sdwa.as_mut().unwrap().src_sel[1] = 0;
                v.sdwa.as_mut().unwrap().sext &= 1;
                v.neg &= 1;
                v.abs &= 1;
            }
        }
        2 | 3 => {
            v.clamp = false;
            v.omod = 0;
            if form == 2 {
                v.dpp = Some(Dpp::Row {
                    ctrl: rng.pick(&[
                        0x000, 0x0E4, 0x1B, 0x101, 0x10F, 0x111, 0x11F, 0x121, 0x12F, 0x140, 0x141,
                        0x150, 0x15F, 0x160, 0x16F,
                    ]),
                    row_mask: rng.below(16) as u8,
                    bank_mask: rng.below(16) as u8,
                    bound_ctrl: rng.chance(1, 2),
                    fi: rng.chance(1, 2),
                });
            } else {
                v.neg = 0;
                v.abs = 0;
                v.dpp = Some(Dpp::Lanes {
                    sel: rng.below(1 << 24),
                    fi: rng.chance(1, 2),
                });
            }
            if enc == Encoding::Vop1 {
                v.neg &= 1;
                v.abs &= 1;
            }
        }
        _ => {
            if e32 {
                v.neg = 0;
                v.abs = 0;
                v.clamp = false;
                v.omod = 0;
            }
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_template_round_trips() {
        let mut failures = vec![];
        for &(enc, op, name) in opcodes() {
            for wave64 in [false, true] {
                let Some(f) = template(enc, op, wave64) else {
                    failures.push(format!("{enc:?} {name}: no template"));
                    continue;
                };
                if let Err(e) = encode(enc, op, &f, wave64) {
                    failures.push(format!("{enc:?} {name}: {e}"));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{} failures:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn every_opcode_round_trips_random_operands() {
        let mut failures = vec![];
        let mut cases = 0;
        for &(enc, op, name) in opcodes() {
            let s = shape(enc, name);
            assert_eq!(s.opcode, op);
            let mut rng = Rng::new(u64::from(op) << 8 ^ enc as u64);
            for i in 0..64 {
                let wave64 = i % 2 == 1;
                let f = random_fields(&s, &mut rng, wave64);
                cases += 1;
                match encode(enc, op, &f, wave64) {
                    Ok(mut words) => {
                        if is_branch(enc, name) {
                            words[0] &= 0xFFFF_0000;
                        }
                        let inst = decode_one(&words).unwrap();
                        assert_eq!(inst.name(), Some(name));
                        if !is_branch(enc, name) {
                            assert_eq!(inst.fields(wave64), f);
                        }
                    }
                    Err(e) => {
                        if failures.len() < 400 {
                            failures.push(format!("{enc:?} {name}: {e}"));
                        }
                    }
                }
            }
        }
        eprintln!("{cases} cases over {} opcodes", opcodes().len());
        assert!(
            failures.is_empty(),
            "{} failures:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn rdna2_opcode_counts() {
        let not: Vec<_> = opcodes()
            .iter()
            .filter(|&&(e, _, n)| !rdna2(e, n))
            .collect();
        assert_eq!(not.len(), 111, "{not:?}");
        assert_eq!(opcodes().len(), 1542);
    }

    #[test]
    fn names_and_opcodes_agree() {
        for &(enc, op, name) in opcodes() {
            assert_eq!(opcode(enc, name), Some(op), "{name}");
        }
        assert_eq!(opcode(Encoding::Vop3, "v_add_f32"), Some(0x103));
        assert_eq!(opcode(Encoding::Vop2, "v_add_f32"), Some(0x03));
    }

    #[test]
    fn known_encodings() {
        // v_add_f32 v0, s0, v1
        let f = Fields::Valu(Valu {
            dst: Some(Operand::Vector { reg: 0, dwords: 1 }),
            src: vec![
                Operand::Scalar { code: 0, dwords: 1 },
                Operand::Vector { reg: 1, dwords: 1 },
            ],
            ..Valu::default()
        });
        assert_eq!(
            encode(Encoding::Vop2, 3, &f, false).unwrap(),
            vec![0x0600_0200]
        );
    }
}
