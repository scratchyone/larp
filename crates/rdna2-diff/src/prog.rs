//! The synthetic console programs: a compute group of [`LANES`] threads,
//! each reading its operands from its own 64-byte record of one raw buffer,
//! running one instruction, and storing what it wrote back into the record.
//!
//! Record (dwords): 0-1 src0, 2-3 src1, 4-5 src2 (low dword first; 32-bit
//! operands use the low dword), 6 the lane's VCC input bit (bit 0), 8-9 the
//! result `d`, 10 the lane's bit of a scalar result (VCC/SDST), 11 a marker
//! the program stores last (so a lane that ran is told from one that did
//! not).

use larp_shader::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};

use crate::enc::{self, Mods, VCC, ic, s, v};

pub const LANES: u32 = 64;
pub const RECORD_DWORDS: usize = 16;
pub const MARKER: u32 = 0x600D_F00D;

const BUFFER_LOAD_DWORD: u8 = 0x0C;
const BUFFER_STORE_DWORD: u8 = 0x1C;

/// Registers of the operands: v1/v2, v3/v4, v5/v6; result v8/v9.
pub const SRC: [u8; 3] = [1, 3, 5];
pub const DST: u8 = 8;
const ADDR: u8 = 20;
const BIT_IN: u8 = 7;
const BIT_OUT: u8 = 10;
const MARK: u8 = 11;

fn op(name: &str) -> u16 {
    enc::places().get(name).unwrap_or_else(|| panic!("no opcode {name}")).op
}

/// Loads every input dword into its register, and sets VCC from the bit input.
pub fn prologue() -> Vec<u32> {
    let mut w = enc::sop1(op("s_mov_b32"), 5, ic(0));
    w.extend(enc::s_load_dwordx4(8, 4));
    w.extend(enc::vop2(op("v_lshlrev_b32"), ADDR, ic(6), 0));
    for k in 0..7u8 {
        w.extend(enc::mubuf_offen(BUFFER_LOAD_DWORD, 1 + k, ADDR, 8, 4 * u16::from(k)));
    }
    w.extend(enc::vopc(op("v_cmp_ne_u32"), ic(0), BIT_IN));
    w
}

/// Stores the result registers: `d` (1 or 2 dwords), the VCC bit when `bit`, then the marker.
pub fn epilogue(d_dwords: u8, bit: bool) -> Vec<u32> {
    let mut w = Vec::new();
    for k in 0..d_dwords {
        w.extend(enc::mubuf_offen(BUFFER_STORE_DWORD, DST + k, ADDR, 8, 32 + 4 * u16::from(k)));
    }
    if bit {
        let cnd = enc::e64_op(*enc::places().get("v_cndmask_b32").expect("cndmask")).expect("e64");
        w.extend(enc::vop3(cnd, BIT_OUT, None, [ic(0), ic(1), VCC], Mods::default()));
        w.extend(enc::mubuf_offen(BUFFER_STORE_DWORD, BIT_OUT, ADDR, 8, 40));
    }
    w.extend(enc::sop1(op("s_mov_b32"), 12, 255));
    w.push(MARKER);
    w.extend(enc::vop1(op("v_mov_b32"), MARK, s(12)));
    w.extend(enc::mubuf_offen(BUFFER_STORE_DWORD, MARK, ADDR, 8, 44));
    w
}

/// The whole program around `body`.
pub fn program(body: &[u32], d_dwords: u8, bit: bool) -> Vec<u32> {
    let mut w = prologue();
    w.extend_from_slice(body);
    w.extend(epilogue(d_dwords, bit));
    w.push(enc::S_ENDPGM);
    w
}

/// The console program for `code`, as `buffer_tests::cs_native` lays one out:
/// root constants in s0..s3, the table of one raw UAV in s4.
pub fn native(code: &[u32], wave64: bool) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 32,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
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
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [LANES, 1, 1] }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

pub fn vsrc(k: usize) -> u16 {
    v(SRC[k])
}

/// Scalar operands: s[24:25], s[26:27], s[28:29] (low dword first), the SCC
/// input bit in s30; the result in s[16:17].
pub const SSRC: [u8; 3] = [24, 26, 28];
pub const SDST: u8 = 16;

/// The scalar program around `body`: the lane's record also read into SGPRs
/// (the group has one thread, so the record is lane 0's), SCC set from the
/// bit input; then `d` and SCC moved to VGPRs and stored like a vector result.
pub fn scalar_program(body: &[u32], d_dwords: u8, scc: bool) -> Vec<u32> {
    let mut w = prologue();
    w.extend(enc::s_buffer_load_dwordx8(24, 8));
    w.extend(enc::sopc(op("s_cmp_lg_u32"), s(30), ic(0)));
    w.extend_from_slice(body);
    let mov = op("v_mov_b32");
    for k in 0..d_dwords {
        w.extend(enc::vop1(mov, DST + k, s(SDST + k)));
    }
    if scc {
        w.extend(enc::sop2(op("s_cselect_b32"), 18, ic(1), ic(0)));
        w.extend(enc::vop1(mov, BIT_OUT, s(18)));
    }
    if scc {
        w.extend(enc::mubuf_offen(BUFFER_STORE_DWORD, BIT_OUT, ADDR, 8, 40));
    }
    w.extend(epilogue(d_dwords, false));
    w.push(enc::S_ENDPGM);
    w
}

/// [`native`] with a group of `threads` threads.
pub fn native_threads(code: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    let mut n = native(code, wave64);
    n.io = StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [threads, 1, 1] });
    n
}
