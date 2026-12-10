//! Synthetic GFX10 programs for buffer accesses whose lowering does not
//! match the RDNA2 ISA (HOME-3113 audit). These run on any host: each
//! program is lowered and the test asserts what a faithful lowering must do
//! (lower the access with every address term, or refuse it), not what the
//! translation does today.
//!
//! References: "RDNA 2" Instruction Set Architecture (AMD, Nov 2020),
//! section 8.1.5 Buffer Addressing: `ADDR = base + sgpr_offset +
//! buffer_offset`, the SGPR offset taken by every buffer instruction.

use super::lower;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

/// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 128..208 inline constants,
/// 256..511 = VGPR).
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], soffset [idxen] offset:byte_off`
/// (`soffset` an SGPR code, 125 null or 128 the inline constant 0).
const fn mubuf(
    op: u8,
    vdata: u8,
    vaddr: u8,
    srsrc: u8,
    soffset: u8,
    idxen: bool,
    byte_off: u16,
) -> [u32; 2] {
    [
        0x38 << 26
            | (op as u32 >> 7 & 1) << 25
            | (op as u32 & 0x7F) << 18
            | (idxen as u32) << 13
            | (byte_off as u32 & 0xFFF),
        (soffset as u32) << 24
            | ((srsrc as u32 >> 2) & 0x1F) << 16
            | (vdata as u32) << 8
            | vaddr as u32,
    ]
}

/// A one-thread compute program: root constants in `s0..s3` (copied to
/// `v1..v4`), the descriptor of a UAV from a table (user data `s4`) in
/// `s[8:11]`; `body`, then `buffer_store_dword v0` at byte 0.
fn cs_native(body: &[u32]) -> NativeProgram {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    for i in 0..4u8 {
        words.push(vop1(0x001, i + 1, u16::from(i)));
    }
    words.extend_from_slice(body);
    words.extend_from_slice(&mubuf(0x1C, 0, 0, 8, 128, false, 0));
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Lowers `body` once: its DXIL if it translated, else the refusal.
fn lowered(body: &[u32]) -> Result<Vec<u8>, String> {
    let native = cs_native(body);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .map(|l| l.dxil)
    .map_err(|e| format!("{e:?}"))
}

/// Lowers `body` once: `Ok` if it translated, else the refusal.
fn lowers(body: &[u32]) -> Result<(), String> {
    lowered(body).map(|_| ())
}

/// `s_mov_b32 s12, 16`, `v_mov_b32 v5, 0`, then `access` (which names
/// `v5` as its index and `s12` as its SGPR offset).
fn with_soffset_16(access: [u32; 2]) -> Vec<u32> {
    let mut body = vec![s_mov_b32(12, 128 + 16), vop1(0x001, 5, 128)];
    body.extend(access);
    body
}

/// The control: `buffer_load_format_xyzw v[0:3], v5, s[8:11], s12 idxen`
/// is refused (`lower.rs` "a typed buffer load at an offset"), because the
/// typed view's element cannot take the 16 bytes of `s12`.
#[test]
fn typed_buffer_load_with_an_sgpr_offset_is_refused() {
    let body = with_soffset_16(mubuf(0x03, 0, 5, 8, 12, true, 0));
    let why = lowers(&body).expect_err("the typed load dropped its SGPR offset");
    assert!(why.contains("a typed buffer load at an offset"), "{why}");
}

/// `buffer_store_format_xyzw v[1:4], v5, s[8:11], s12 idxen` writes at
/// `base + s12 + stride * v5` (ISA 8.1.5). The typed store's lowering
/// checks `offen` and the instruction offset but not `soffset`, and stores
/// at element `v5` of the host view with the 16 bytes of `s12` dropped: it
/// must refuse as the typed load does (or add the offset).
#[test]
fn typed_buffer_store_with_an_sgpr_offset_is_not_silently_dropped() {
    let body = with_soffset_16(mubuf(0x07, 1, 5, 8, 12, true, 0));
    assert!(
        lowers(&body).is_err(),
        "buffer_store_format_xyzw with soffset = s12 (16) lowered to a store at the element alone"
    );
}

/// MTBUF `op vdata, off, s[srsrc:srsrc+3], 0 format:format` (at byte 0).
const fn mtbuf(op: u8, vdata: u8, srsrc: u8, format: u8) -> [u32; 2] {
    [
        0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16,
        0x80 << 24
            | (op as u32 >> 3 & 1) << 21
            | (srsrc as u32 >> 2 & 0x1F) << 16
            | (vdata as u32) << 8,
    ]
}

/// `tbuffer_load_format_d16_xy v0, off, s[8:11], 0 format:16_16_FLOAT`
/// (MTBUF opcode 9) loads both channels, as halves, into `v0`: x in the
/// low 16 bits, y in the high (ISA 8.1.4, "D16 Instructions"). Its
/// translation must differ from `tbuffer_load_format_x` of the same format,
/// which puts x alone, as a 32-bit float, into `v0`. The lowering takes d16
/// only from names starting `buffer_` (`lower.rs` `buffer`, `let d16`), so
/// the tbuffer form becomes `tbuffer_load_format_xy`; its write of `v1` is
/// dropped (the instruction names one VGPR) and `v0` gets x as 32 bits:
/// the same program as `tbuffer_load_format_x`.
#[test]
fn tbuffer_d16_load_is_not_lowered_as_a_32_bit_load() {
    let d16_xy = lowered(&mtbuf(0x09, 0, 8, 29)).expect("tbuffer_load_format_d16_xy");
    let x = lowered(&mtbuf(0x00, 0, 8, 29)).expect("tbuffer_load_format_x");
    // The control: the stored `v0` does depend on what the load does.
    let x_uint = lowered(&mtbuf(0x00, 0, 8, 27)).expect("tbuffer_load_format_x of 16_16_UINT");
    assert_ne!(x, x_uint, "the stored v0 does not depend on the load");
    assert_ne!(
        d16_xy, x,
        "tbuffer_load_format_d16_xy lowered to the same DXIL as tbuffer_load_format_x"
    );
}
