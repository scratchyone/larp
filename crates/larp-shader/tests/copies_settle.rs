//! `resource::track`'s copy propagation on scalar copies passed around three nested loops.
//!
//! The middle loop's phi takes the outer loop's value on entry and the inner loop's on its back
//! edge; the inner loop's phi takes a copy of the middle one's on entry and the same back-edge
//! value. Once the outer phi becomes its own origin, the two inner phis used to take turns
//! being a copy and their own origin, every round, until "copies that do not settle".

use larp_shader::{HwStage, ir, resource};

const S_ENDPGM: u32 = 0xBF81_0000;

/// SOP1 `s_mov_b32 s<sdst>, s<src0>`.
const fn s_mov_b32(sdst: u32, src0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | 0x03 << 8 | src0
}

/// SOP2 `s_add_u32 s<sdst>, s<src0>, 1`.
const fn s_add_u32_1(sdst: u32, src0: u32) -> u32 {
    0x8000_0000 | sdst << 16 | 129 << 8 | src0
}

/// SOPC `s_cmp_eq_u32 s<src0>, 0`.
const fn s_cmp_eq_u32_0(src0: u32) -> u32 {
    0xBF00_0000 | 0x06 << 16 | 128 << 8 | src0
}

/// SOPP `s_cbranch_scc1` by `rel` dwords from the next instruction.
const fn s_cbranch_scc1(rel: i16) -> u32 {
    0xBF80_0000 | 0x05 << 16 | rel as u16 as u32
}

#[test]
fn copies_through_nested_loop_phis_settle() {
    let words = [
        s_mov_b32(11, 0),
        // outer: s11 is the outer phi
        s_cmp_eq_u32_0(1),
        // middle: s11 is the middle phi (outer's value on entry)
        s_mov_b32(20, 11),
        s_mov_b32(11, 20),
        // inner: s11 is the inner phi (a copy of the middle one's on entry)
        s_mov_b32(20, 11),
        s_mov_b32(11, 20),
        s_cmp_eq_u32_0(1),
        s_cbranch_scc1(-4),
        s_cbranch_scc1(-7),
        s_add_u32_1(11, 11),
        s_cbranch_scc1(-10),
        S_ENDPGM,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, true, 8).expect("ir::build");
    assert!(
        p.blocks.iter().filter(|b| !b.phis.is_empty()).count() >= 3,
        "three loop headers with phis"
    );
    resource::track(&p, &[], HwStage::Cs, None).expect("resource::track");
}
