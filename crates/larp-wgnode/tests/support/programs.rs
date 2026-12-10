//! Synthetic console compute programs for the work graph node checks: the
//! tests (`tests/nodes.rs`) and the GPU A/B tool (`tools/wg-exact`), which
//! include this file with `#[path]`; the including module names the
//! `larp_shader` crate `ls`.
//!
//! Each program writes one dword per thread of the whole dispatch, at the
//! thread's linear index in the grid, so a wrong group id, thread id, grid
//! or root constant shows as a wrong or missing word:
//!
//! - user data `s0` = groups in x, `s1` = groups in x times groups in y,
//!   `s2` = a key xored into every value, `s3` unused, `s4` = the heap slot
//!   of the raw UAV written (the table's dword);
//! - the group id in `s5..s7`, the thread id in `v0..v2`;
//! - word `(group linear << log2(threads)) | thread flat` gets
//!   `(gz << 24 | gy << 16 | gx << 8 | thread flat) ^ key`, with
//!   [`Kind::Lds`] the neighbour's (`thread flat ^ 1`) flat id through
//!   group memory behind a group barrier, and with [`Kind::Wave`] also
//!   xored with the wave's first lane's flat id (`v_readfirstlane_b32`);
//!   with [`Kind::Float`] the word is float arithmetic of the ids instead
//!   (`max(-0.0, rcp(f + 0.5) * sqrt((f + 0.5) * g + 1) - rsq((f + 0.5) * g + 1))`,
//!   `f` the flat id, `g` the group's linear index, as floats) xored with the key.

use super::ls::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Plain,
    Lds,
    Wave,
    /// Float arithmetic whose bits a driver could round differently if it
    /// compiled the node and the compute program differently: an unfused
    /// multiply then add, square root, reciprocal and reciprocal square
    /// root, a maximum with -0.0. No CPU model (the hardware's
    /// approximations); the node must give the dispatch's bits.
    Float,
}

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM0: u32 = 0xBF8C_C07F;
const S_BARRIER: u32 = 0xBF8A_0000;

const fn inline(n: u32) -> u16 {
    128 + n as u16
}

const fn v(n: u8) -> u16 {
    256 + n as u16
}

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn vop2(op: u32, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    op << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

const V_MOV: u16 = 0x001;
const V_READFIRSTLANE: u16 = 0x002;
const V_MUL_U32_U24: u32 = 0x00B;
const V_LSHLREV: u32 = 0x01A;
const V_OR: u32 = 0x01C;
const V_XOR: u32 = 0x01D;
const V_ADD_NC_U32: u32 = 0x025;
const V_CVT_F32_U32: u16 = 0x006;
const V_RCP_F32: u16 = 0x02A;
const V_RSQ_F32: u16 = 0x02E;
const V_SQRT_F32: u16 = 0x033;
const V_ADD_F32: u32 = 0x003;
const V_SUB_F32: u32 = 0x004;
const V_MUL_F32: u32 = 0x008;
const V_MAX_F32: u32 = 0x010;
/// Inline float constants as operands.
const HALF: u16 = 240;
const ONE: u16 = 242;
/// A literal operand (the next dword).
const LITERAL: u16 = 255;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0`.
const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
}

/// MUBUF `buffer_store_dword vdata, vaddr, s[srsrc:srsrc+3], 0 offen`.
const fn buffer_store_offen(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// DS `ds_write_b32 vaddr, vdata` and `ds_read_b32 vdst, vaddr`.
const fn ds_write_b32(addr: u8, data: u8) -> [u32; 2] {
    [0xD800_0000 | 0x0D << 18, (data as u32) << 8 | addr as u32]
}

const fn ds_read_b32(dst: u8, addr: u8) -> [u32; 2] {
    [0xD800_0000 | 0x36 << 18, (dst as u32) << 24 | addr as u32]
}

fn log2(n: u32) -> u32 {
    assert!(n.is_power_of_two(), "{n} threads: a power of two");
    n.trailing_zeros()
}

/// The console program of `kind` for a group of `threads` (each a power
/// of two), in console waves of 64 lanes with `wave64`, else 32.
pub fn program(kind: Kind, threads: [u32; 3], wave64: bool) -> NativeProgram {
    variant(kind, threads, wave64, 0)
}

/// [`program`], a distinct program for each `salt` (its value also xored
/// with `salt`; 0: none), for sets of many programs.
pub fn variant(kind: Kind, threads: [u32; 3], wave64: bool, salt: u32) -> NativeProgram {
    let [lx, ly, _] = threads.map(log2);
    let lt = log2(threads.iter().product());
    let mut w = vec![
        vop1(V_MOV, 3, 5),
        vop1(V_MOV, 4, 6),
        vop1(V_MOV, 5, 7),
        s_mov_b32(5, 0x80),
    ];
    w.extend(s_load_dwordx4(8, 4));
    w.extend([
        // v6 = flat thread id
        vop2(V_LSHLREV, 6, inline(lx), 1),
        vop2(V_OR, 6, v(0), 6),
        vop2(V_LSHLREV, 7, inline(lx + ly), 2),
        vop2(V_OR, 6, v(7), 6),
        // v7 = group linear
        vop2(V_MUL_U32_U24, 7, 0, 4),
        vop2(V_ADD_NC_U32, 7, v(3), 7),
        vop2(V_MUL_U32_U24, 8, 1, 5),
        vop2(V_ADD_NC_U32, 7, v(8), 7),
        // v9 = byte address of the thread's word
        vop2(V_LSHLREV, 8, inline(lt), 7),
        vop2(V_OR, 8, v(6), 8),
        vop2(V_LSHLREV, 9, inline(2), 8),
    ]);
    // v12 = the flat id the value carries
    match kind {
        Kind::Plain | Kind::Wave | Kind::Float => w.push(vop1(V_MOV, 12, v(6))),
        Kind::Lds => {
            w.push(vop2(V_LSHLREV, 13, inline(2), 6));
            w.extend(ds_write_b32(13, 6));
            w.extend([S_WAITCNT_LGKM0, S_BARRIER]);
            w.push(vop2(V_XOR, 14, inline(1), 6));
            w.push(vop2(V_LSHLREV, 14, inline(2), 14));
            w.extend(ds_read_b32(12, 14));
            w.push(S_WAITCNT_LGKM0);
        }
    }
    w.extend([
        vop2(V_LSHLREV, 10, inline(24), 5),
        vop2(V_LSHLREV, 11, inline(16), 4),
        vop2(V_OR, 10, v(11), 10),
        vop2(V_LSHLREV, 11, inline(8), 3),
        vop2(V_OR, 10, v(11), 10),
        vop2(V_OR, 10, v(12), 10),
        vop2(V_XOR, 10, 2, 10),
    ]);
    if kind == Kind::Float {
        w.extend([
            vop1(V_CVT_F32_U32, 20, v(6)),
            vop1(V_CVT_F32_U32, 21, v(7)),
            vop2(V_ADD_F32, 20, HALF, 20),
            vop2(V_MUL_F32, 22, v(20), 21),
            vop2(V_ADD_F32, 22, ONE, 22),
            vop1(V_SQRT_F32, 23, v(22)),
            vop1(V_RCP_F32, 24, v(20)),
            vop2(V_MUL_F32, 24, v(24), 23),
            vop1(V_RSQ_F32, 25, v(22)),
            vop2(V_SUB_F32, 24, v(24), 25),
            vop2(V_MAX_F32, 24, LITERAL, 24),
            0x8000_0000,
            vop2(V_XOR, 10, 2, 24),
        ]);
    }
    if kind == Kind::Wave {
        // s12 = the first active lane's flat id
        w.push(vop1(V_READFIRSTLANE, 12, v(6)));
        w.push(vop2(V_XOR, 10, 12, 10));
    }
    if salt != 0 {
        w.extend([vop2(V_XOR, 10, LITERAL, 10), salt]);
    }
    w.push(S_WAITCNT_LGKM0);
    w.extend(buffer_store_offen(10, 9, 8));
    w.push(S_ENDPGM);
    let lds_bytes: u32 = if kind == Kind::Lds { threads.iter().product::<u32>() * 4 } else { 0 };
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 32,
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
            // 5 user SGPRs, group id x, y, z, thread ids in v0..v2, LDS.
            rsrc2: 5 << 1 | 1 << 7 | 1 << 8 | 1 << 9 | 2 << 11 | lds_bytes.div_ceil(512) << 15,
            threads,
        }),
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The words a dispatch of `kind` with `threads` over `groups` writes, by
/// index, with `key` (the wave case taking host waves of `wave` lanes).
pub fn expected(kind: Kind, threads: [u32; 3], groups: [u32; 3], key: u32, wave: u32) -> Vec<u32> {
    let t: u32 = threads.iter().product();
    let n = (groups.iter().product::<u32>() * t) as usize;
    let mut out = vec![0; n];
    for gz in 0..groups[2] {
        for gy in 0..groups[1] {
            for gx in 0..groups[0] {
                let linear = gx + gy * groups[0] + gz * groups[0] * groups[1];
                for flat in 0..t {
                    let carried = if kind == Kind::Lds { flat ^ 1 } else { flat };
                    let mut value = (gz << 24 | gy << 16 | gx << 8 | carried) ^ key;
                    if kind == Kind::Wave {
                        value ^= flat / wave * wave;
                    }
                    out[(linear * t + flat) as usize] = value;
                }
            }
        }
    }
    out
}

/// The user data of one dispatch: groups in x, x times y, the key, 0, the
/// UAV's heap slot.
pub fn user_data(groups: [u32; 3], key: u32, slot: u32) -> [u32; 5] {
    [groups[0], groups[0] * groups[1], key, 0, slot]
}

/// A container with no parts, for translating a program built here.
pub fn no_container() -> super::ls::dxbc::Container<'static> {
    super::ls::dxbc::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] }
}

/// The program translated (as `emit::emit` makes it).
pub fn translate(native: &NativeProgram) -> super::ls::emit::HostShader {
    use super::ls::{emit, io, ir, resource, structure};
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    emit::emit(&no_container(), native, &p, &st, &io, &res).expect("emit")
}
