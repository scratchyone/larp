//! Synthetic RDNA2 programs for the SALU/SOPP control-flow audit (HOME-3112).
//!
//! Each test states the console's behaviour from the RDNA2 ISA reference guide
//! (AMD, 30 November 2020) and asserts the translator matches it. Tests marked
//! `#[ignore]` document a confirmed mismatch and fail today; run them with
//! `cargo test -p larp-shader isa_audit -- --ignored`.

use crate::ir;
use crate::structure::{self, LaneExit};

const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// VOPC e32 `v_cmp_eq_u32 vcc_lo, <src0>, v<vsrc1>` (op 0xC2).
const fn v_cmp_eq_u32(src0: u32, vsrc1: u32) -> u32 {
    (0x3E << 25) | (0xC2 << 17) | (vsrc1 << 9) | src0
}

/// SOP2 `s_andn2_b32 sdst, ssrc0, ssrc1` (op 0x14).
const fn s_andn2_b32(sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    (0b10 << 30) | (0x14 << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

/// VOP1 `v_mov_b32 v<vdst>, <src0>` (op 1).
const fn v_mov_b32(vdst: u32, src0: u32) -> u32 {
    (0x3F << 25) | (vdst << 17) | (1 << 9) | src0
}

/// SOPP with a 16-bit immediate.
const fn sopp(op: u32, simm: u16) -> u32 {
    0xBF80_0000 | (op << 16) | simm as u32
}

/// `s_cbranch_vccz` tests the whole VCC register, lanes outside EXEC included.
///
/// ISA 3.9 (printed p.19): "There is also a VCC summary bit (vccz) that is set to 1 when the
/// VCC result is zero"; S_CBRANCH_VCCZ (SOPP opcode 6): `if (VCC == 0) then PC = ...`.
/// EXEC plays no part. Here VCC is written while every lane runs, then EXEC is narrowed to
/// the lanes whose VCC bit is clear. On the console, in a wave where some lane has `v0 == 0`
/// VCC is not zero, the wave falls through, and the lanes still in EXEC (`v0 != 0`) run
/// `v_mov_b32 v1, 1`.
///
/// larp decides the branch per lane on the lane's own VCC bit (structure.rs `branch`,
/// `s_cbranch_vccz` arm; the branch reads no EXEC, so `exec` is TRUE there). Every lane
/// still in EXEC has its bit clear, so it takes the branch: the fall-through is reached only
/// by lanes with `v0 == 0`, whose EXEC bit is clear, so `v_mov_b32` runs in no lane at all.
/// This is decision 0003's assumption ("compiled code ... tests a value that is the same in
/// every lane") failing on a VCC that holds bits outside EXEC.
#[test]
#[ignore = "HOME-3112: per-lane vccz drops lanes outside EXEC from the VCC==0 test (decision 0003 assumption)"]
fn isa_audit_vccz_sees_lanes_outside_exec() {
    let words = [
        v_cmp_eq_u32(128, 0),                  // 0: v_cmp_eq_u32 vcc_lo, 0, v0
        s_andn2_b32(EXEC_LO, EXEC_LO, VCC_LO), // 1: s_andn2_b32 exec_lo, exec_lo, vcc_lo
        sopp(6, 1),                            // 2: s_cbranch_vccz +1 -> 4
        v_mov_b32(1, 129),                     // 3: v_mov_b32 v1, 1
        sopp(1, 0),                            // 4: s_endpgm
    ];
    let p = ir::build(&bytes(&words), false, 4).expect("ir::build");
    let mut st = structure::structure(&p).expect("structure");
    let fall = st
        .exits
        .iter()
        .find_map(|e| match *e {
            LaneExit::Branch { not_taken, .. } => Some(not_taken),
            _ => None,
        })
        .expect("the vccz branch");
    let at = p.blocks[fall].insts.iter().position(|i| i.name() == "v_mov_b32").expect("v_mov_b32");
    let guard = st.guards[fall][at].unwrap_or(structure::Bool::TRUE);
    let reach = st.reach[fall];
    let runs = st.bools.and(reach, guard);
    assert_ne!(
        runs,
        structure::Bool::FALSE,
        "on the console v_mov_b32 runs in the EXEC lanes of a wave where another lane set VCC; \
         larp's per-lane form never runs it"
    );
}

/// Control: VCC written under the EXEC the branch runs under (the usual compiler form). Here
/// the per-lane reading is exact, so the branch must not be decided statically.
#[test]
fn isa_audit_vccz_under_same_exec_is_per_lane() {
    let words = [
        v_cmp_eq_u32(128, 0), // 0: v_cmp_eq_u32 vcc_lo, 0, v0
        sopp(6, 1),           // 1: s_cbranch_vccz +1 -> 3
        v_mov_b32(1, 129),    // 2: v_mov_b32 v1, 1
        sopp(1, 0),           // 3: s_endpgm
    ];
    let p = ir::build(&bytes(&words), false, 4).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let branch = st
        .exits
        .iter()
        .find_map(|e| match *e {
            LaneExit::Branch { when, .. } => Some(when),
            _ => None,
        })
        .expect("the vccz branch");
    assert_ne!(branch, structure::Bool::TRUE);
    assert_ne!(branch, structure::Bool::FALSE);
}
