//! The whole-wave layer on synthetic GFX10 programs, encoded by hand below, at
//! wave32 and wave64. Expected values come from the RDNA2 ISA guide's definitions
//! and worked examples, written out here independently of `valu.rs`.

use rdna2_sem::bv::{Bv, C, S};
use rdna2_sem::valu::swizzle_lane;
use rdna2_sem::wave::{self, Flow, Wave, join_halves, split_halves};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Encoders (RDNA2 ISA §13).

const fn v(n: u32) -> u32 {
    256 + n
}
const ZERO: u32 = 128;
const fn int(k: u32) -> u32 {
    ZERO + k
}
const NEG1: u32 = 193;
const ONE_F: u32 = 242;
const LIT: u32 = 255;
const VCC: u32 = 106;
const M0: u32 = 124;
const NULL_CODE: u32 = 125;
const EXEC: u32 = 126;
const SCC_SRC: u32 = 253;

fn sopp(op: u32, imm: u16) -> u32 {
    0xBF80_0000 | op << 16 | imm as u32
}
fn endpgm() -> u32 {
    sopp(1, 0)
}
fn sop1(op: u32, sdst: u32, s0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | s0
}
fn sopk(op: u32, sdst: u32, imm: u16) -> u32 {
    0xB000_0000 | op << 23 | sdst << 16 | imm as u32
}
fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}
fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | (vsrc1 & 0xff) << 9 | src0
}
fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | (vsrc1 & 0xff) << 9 | src0
}
#[derive(Default, Clone, Copy)]
struct M {
    abs: u32,
    neg: u32,
    opsel: u32,
    clamp: bool,
    omod: u32,
}
fn vop3(op: u32, vdst: u32, s: [u32; 3], m: M) -> [u32; 2] {
    [
        0xD400_0000 | op << 16 | (m.clamp as u32) << 15 | m.opsel << 11 | m.abs << 8 | vdst,
        m.neg << 29 | m.omod << 27 | s[2] << 18 | s[1] << 9 | s[0],
    ]
}
fn dpp16(ctrl: u32, src0: u32, row: u32, bank: u32, bc: bool, fi: bool) -> u32 {
    src0 | ctrl << 8 | (fi as u32) << 18 | (bc as u32) << 19 | bank << 24 | row << 28
}
fn ds(op: u32, vdst: u32, addr: u32, data0: u32, offset: u16) -> [u32; 2] {
    [
        0xD800_0000 | op << 18 | offset as u32,
        vdst << 24 | data0 << 8 | addr,
    ]
}
fn sdwa(
    src0: u32,
    dst_sel: u32,
    dst_u: u32,
    sel0: u32,
    sext0: bool,
    sel1: u32,
    sext1: bool,
) -> u32 {
    src0 | dst_sel << 8
        | dst_u << 11
        | sel0 << 16
        | (sext0 as u32) << 19
        | sel1 << 24
        | (sext1 as u32) << 27
}

// opcodes (larp_shader::gfx10 tables)
const V_CNDMASK: u32 = 0x01;
const V_ADD_F32: u32 = 0x03;
const V_ADD_NC_U32: u32 = 0x25;
const V_SUBREV_NC_U32: u32 = 0x27;
const V_READFIRSTLANE: u32 = 0x02;
const V_MOVRELD: u32 = 0x42;
const V_MOVRELS: u32 = 0x43;
const V_SWAP: u32 = 0x65;
const V_CMP_LT_F32: u32 = 0x01;
const VOP3_ADD_F32: u32 = 0x100 + V_ADD_F32;
const V_READLANE: u32 = 0x360;
const V_WRITELANE: u32 = 0x361;
const V_MBCNT_LO: u32 = 0x365;
const V_MBCNT_HI: u32 = 0x366;
const V_PERMLANEX16: u32 = 0x378;
const DS_SWIZZLE: u32 = 0x35;
const DS_BPERMUTE: u32 = 0xb3;

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Runs `words` + s_endpgm on `w` (code at address 0x1000).
fn run(w: &mut Wave<C>, words: &[u32]) {
    let mut all = words.to_vec();
    all.push(endpgm());
    w.pc = 0x1000;
    wave::run(w, &bytes(&all), 0x1000, 10_000).unwrap_or_else(|e| panic!("{e:?}"));
}

/// A wave with `v0` = lane id and `v1` = lane id × 3 + 7 (distinct values).
fn wave(lanes: u32) -> Wave<C> {
    let mut w = Wave::new(lanes, 32, 0);
    for l in 0..lanes {
        w.set_v(0, l, C::u32(l)).unwrap();
        w.set_v(1, l, C::u32(l * 3 + 7)).unwrap();
    }
    w
}

fn set_exec(w: &mut Wave<C>, m: u64) {
    let lanes = w.lanes;
    w.set_exec(&C::new(lanes, m as u128 & rdna2_sem::bv::mask(lanes)));
}

fn fill(w: &mut Wave<C>, r: usize, x: u32) {
    for l in 0..w.lanes {
        w.set_v(r, l, C::u32(x)).unwrap();
    }
}

const F1: u32 = 0x3f80_0000;
const F2: u32 = 0x4000_0000;
const F3: u32 = 0x4040_0000;

// ---------------------------------------------------------------------------
// Operands and modifiers.

#[test]
fn inline_constants_and_literals() {
    for lanes in [32, 64] {
        let mut w = wave(lanes);
        run(
            &mut w,
            &[
                vop2(V_ADD_NC_U32, 2, NEG1, v(0)),
                vop2(V_ADD_NC_U32, 3, int(64), v(0)),
                vop2(V_ADD_NC_U32, 4, 208, v(0)),
                vop2(V_ADD_NC_U32, 5, LIT, v(0)),
                0x1234_0000,
                vop2(V_ADD_F32, 6, ONE_F, v(31)),
                vop2(V_ADD_F32, 7, 248, v(31)),
                vop2(V_ADD_F32, 8, LIT, v(31)),
                0x4049_0fdb,
            ],
        );
        for l in 0..lanes {
            assert_eq!(w.vu(2, l), l.wrapping_sub(1));
            assert_eq!(w.vu(3, l), l + 64);
            assert_eq!(w.vu(4, l), l.wrapping_sub(16));
            assert_eq!(w.vu(5, l), l + 0x1234_0000);
            assert_eq!(w.vu(6, l), F1);
            assert_eq!(w.vu(7, l), 0x3e22_f983);
            assert_eq!(w.vu(8, l), 0x4049_0fdb);
        }
    }
}

#[test]
fn scalar_sources_and_special_constants() {
    let mut w = wave(64);
    w.sgpr[5] = C::u32(100);
    w.sgpr[M0 as usize] = C::u32(7);
    w.scc = C::new(1, 1);
    run(
        &mut w,
        &[
            vop2(V_ADD_NC_U32, 2, 5, v(0)),
            vop2(V_ADD_NC_U32, 3, M0, v(0)),
            vop2(V_ADD_NC_U32, 4, SCC_SRC, v(0)),
            vop2(V_ADD_NC_U32, 5, 252, v(0)),
        ],
    );
    for l in 0..64 {
        assert_eq!(w.vu(2, l), 100 + l);
        assert_eq!(w.vu(3, l), 7 + l);
        assert_eq!(w.vu(4, l), 1 + l);
        assert_eq!(w.vu(5, l), l, "execz is 0 with lanes on");
    }
}

#[test]
fn vop3_neg_abs() {
    let mut w = wave(32);
    fill(&mut w, 2, F2 | 0x8000_0000);
    fill(&mut w, 3, F3);
    let m = |abs, neg| M {
        abs,
        neg,
        ..M::default()
    };
    let p: Vec<u32> = [
        vop3(VOP3_ADD_F32, 10, [v(2), v(3), 0], m(0, 0)),
        vop3(VOP3_ADD_F32, 11, [v(2), v(3), 0], m(1, 0)),
        vop3(VOP3_ADD_F32, 12, [v(2), v(3), 0], m(0, 1)),
        vop3(VOP3_ADD_F32, 13, [v(2), v(3), 0], m(1, 1)),
        vop3(VOP3_ADD_F32, 14, [v(2), v(3), 0], m(0, 2)),
    ]
    .concat();
    run(&mut w, &p);
    assert_eq!(w.vu(10, 0), F1, "-2 + 3");
    assert_eq!(w.vu(11, 0), 0x40a0_0000, "|-2| + 3");
    assert_eq!(w.vu(12, 0), 0x40a0_0000, "-(-2) + 3");
    assert_eq!(w.vu(13, 0), F1, "-|-2| + 3");
    assert_eq!(w.vu(14, 0), 0xc0a0_0000, "-2 - 3");
}

/// MODE from FLOAT_MODE 0xc0 with the f32 denormal field `den32`.
fn mode(ieee: bool, dx10: bool, den32: u32) -> u32 {
    rdna2_sem::mode::initial((0xc0 | den32 << 4) as u8, dx10, ieee)
}

#[test]
fn output_modifier_and_clamp() {
    let nan = 0x7fc0_1234u32;
    let cases: &[(u32, u32, bool, u32, bool, bool, u32)] = &[
        // (a, b, clamp, omod, ieee, dx10, a + b after modifiers)
        (F1, F1, false, 1, false, true, 0x4080_0000),
        (F1, F1, false, 2, false, true, 0x4100_0000),
        (F1, F1, false, 3, false, true, F1),
        (F1, F1, false, 1, true, true, F2),
        (F1, F1, true, 0, false, true, F1),
        (F1 | 0x8000_0000, 0xbf00_0000, true, 0, false, true, 0),
        (nan, F1, true, 0, false, true, 0),
        (nan, F1, true, 0, false, false, nan),
        (F1, F1, true, 1, false, true, F1),
    ];
    for &(a, b, clamp, omod, ieee, dx10, want) in cases {
        let mut w = wave(32);
        w.mode = C::u32(mode(ieee, dx10, 0));
        fill(&mut w, 2, a);
        fill(&mut w, 3, b);
        run(
            &mut w,
            &vop3(
                VOP3_ADD_F32,
                10,
                [v(2), v(3), 0],
                M {
                    clamp,
                    omod,
                    ..M::default()
                },
            ),
        );
        assert_eq!(
            w.vu(10, 5),
            want,
            "{a:#x}+{b:#x} clamp {clamp} omod {omod} ieee {ieee} dx10 {dx10}"
        );
    }
    let mut w = wave(32);
    w.mode = C::u32(mode(false, true, 3));
    fill(&mut w, 2, F1);
    run(
        &mut w,
        &vop3(
            VOP3_ADD_F32,
            10,
            [v(2), v(2), 0],
            M {
                omod: 1,
                ..M::default()
            },
        ),
    );
    assert_eq!(w.vu(10, 0), F2, "output denormals kept: omod ignored");
}

// ---------------------------------------------------------------------------
// EXEC and lane masks.

#[test]
fn exec_masks_vector_writes() {
    for lanes in [32u32, 64] {
        let mut w = wave(lanes);
        let m = 0x5a5a_5a5a_a5a5_a5a5u64 & rdna2_sem::bv::mask(lanes) as u64;
        set_exec(&mut w, m);
        fill(&mut w, 2, 0xdead);
        run(&mut w, &[vop2(V_ADD_NC_U32, 2, int(1), v(0))]);
        for l in 0..lanes {
            let want = if m >> l & 1 == 1 { l + 1 } else { 0xdead };
            assert_eq!(w.vu(2, l), want, "wave{lanes} lane {l}");
        }
    }
}

#[test]
fn vopc_writes_vcc_and_sgpr_masks() {
    for lanes in [32u32, 64] {
        let mut w = wave(lanes);
        for l in 0..lanes {
            w.set_v(2, l, C::u32(if l % 3 == 0 { F1 } else { F3 }))
                .unwrap();
        }
        fill(&mut w, 3, F2);
        let ex: u64 = 0xffff_0000_ffff_0fff & rdna2_sem::bv::mask(lanes) as u64;
        set_exec(&mut w, ex);
        w.sgpr[VCC as usize + 1] = C::u32(0x1234_5678);
        w.sgpr[21] = C::u32(0x55);
        let mut p = vec![vopc(V_CMP_LT_F32, v(2), 3)];
        p.extend(vop3(V_CMP_LT_F32, 20, [v(2), v(3), 0], M::default()));
        run(&mut w, &p);
        let want: u64 = (0..lanes)
            .filter(|l| l % 3 == 0 && ex >> l & 1 == 1)
            .map(|l| 1u64 << l)
            .sum();
        assert_eq!(w.vcc().v as u64, want, "wave{lanes}");
        assert_eq!(w.mask(20).v as u64, want);
        if lanes == 32 {
            assert_eq!(w.su(VCC as u8 + 1), 0x1234_5678, "wave32 leaves vcc_hi");
            assert_eq!(w.su(21), 0x55, "wave32 compare writes one SGPR");
        }
    }
}

#[test]
fn cndmask_reads_vcc_lane_bits() {
    let mut w = wave(64);
    let m = 0xf0f0_0000_0000_00ffu64;
    w.set_mask(VCC as u8, &C::u64(m)).unwrap();
    run(&mut w, &[vop2(V_CNDMASK, 2, int(9), v(0))]);
    for l in 0..64 {
        assert_eq!(w.vu(2, l), if m >> l & 1 == 1 { l } else { 9 });
    }
}

#[test]
fn saveexec_wrexec_wqm() {
    // (opcode, s0, exec, exec after, d after)
    let b64: &[(u32, u64, u64, u64, u64)] = &[
        (0x24, 0xff00, 0x0ff0, 0x0f00, 0x0ff0),
        (0x25, 0xff00, 0x0ff0, 0xfff0, 0x0ff0),
        (0x26, 0xff00, 0x0ff0, 0xf0f0, 0x0ff0),
        (0x27, 0xff00, 0x0ff0, 0xf000, 0x0ff0),
        (0x37, 0xff00, 0x0ff0, 0x00f0, 0x0ff0),
        (0x39, 0xff00, 0x0ff0, 0x00f0, 0x00f0),
        (0x3a, 0xff00, 0x0ff0, 0xf000, 0xf000),
    ];
    for &(op, s0, ex, want_exec, want_d) in b64 {
        let mut w = wave(64);
        w.set_s(10, &C::u64(s0)).unwrap();
        set_exec(&mut w, ex);
        run(&mut w, &[sop1(op, 20, 10)]);
        assert_eq!(w.exec_u(), want_exec, "op {op:#x}");
        assert_eq!(w.s_n(20, 2).unwrap().v as u64, want_d, "op {op:#x}");
        assert_eq!(w.scc.v, (want_exec != 0) as u128);
    }
    let mut w = wave(32);
    w.sgpr[10] = C::u32(0x0000_ff00);
    set_exec(&mut w, 0x0000_0ff0);
    run(&mut w, &[sop1(0x3c, 20, 10)]);
    assert_eq!(w.exec_u(), 0x0f00);
    assert_eq!(w.su(20), 0x0ff0);
    let mut w = wave(32);
    w.sgpr[10] = C::u32(0);
    set_exec(&mut w, 0x0ff0);
    run(&mut w, &[sop1(0x47, 20, 10)]);
    assert_eq!(w.exec_u(), 0);
    assert_eq!(w.su(20), 0);
    assert_eq!(w.scc.v, 0);
    let mut w = wave(64);
    w.set_s(10, &C::u64(0x8000_0000_0010_0201)).unwrap();
    run(&mut w, &[sop1(0x0a, 20, 10), sop1(0x09, 30, 10)]);
    assert_eq!(w.s_n(20, 2).unwrap().v as u64, 0xf000_0000_00f0_0f0f);
    assert_eq!(w.su(30), 0x00f0_0f0f);
    assert_eq!(w.scc.v, 1);
}

#[test]
fn whole_wave_section_in_wave32_is_32_bits() {
    let mut w = wave(32);
    w.sgpr[EXEC as usize + 1] = C::u32(0xabcd);
    set_exec(&mut w, 0x3);
    run(&mut w, &[sop1(0x3d, 20, NEG1)]); // s_or_saveexec_b32 s20, -1
    assert_eq!(w.exec_u(), 0xffff_ffff);
    assert_eq!(w.su(EXEC as u8 + 1), 0xabcd);
    assert_eq!(w.su(20), 3);
}

// ---------------------------------------------------------------------------
// Control flow.

#[test]
fn branches() {
    // s_cbranch_execz over a writelane (which ignores EXEC, so the skip shows)
    for ex in [0u64, 1] {
        let mut w = wave(32);
        w.sgpr[10] = C::u32(0x77);
        set_exec(&mut w, ex);
        let mut p = vec![sopp(8, 2)];
        p.extend(vop3(V_WRITELANE, 3, [10, ZERO, 0], M::default()));
        run(&mut w, &p);
        assert_eq!(w.vu(3, 0), if ex == 0 { 0 } else { 0x77 });
    }
    for (scc, op, taken) in [(0, 4, true), (1, 4, false), (1, 5, true), (0, 5, false)] {
        let mut w = wave(32);
        w.scc = C::new(1, scc);
        run(
            &mut w,
            &[
                sopp(op, 1),
                vop2(V_ADD_NC_U32, 2, int(1), v(0)),
                vop2(V_ADD_NC_U32, 3, int(2), v(0)),
            ],
        );
        assert_eq!(w.vu(2, 4), if taken { 0 } else { 5 });
        assert_eq!(w.vu(3, 4), 6);
    }
    for (hi, op, taken) in [(1u32, 6, false), (0, 6, true), (1, 7, true), (0, 7, false)] {
        let mut w = wave(64);
        w.sgpr[VCC as usize + 1] = C::u32(hi);
        run(&mut w, &[sopp(op, 1), vop2(V_ADD_NC_U32, 2, int(1), v(0))]);
        assert_eq!(w.vu(2, 40), if taken { 0 } else { 41 });
    }
    // s_branch forward over one instruction
    let mut w = wave(32);
    run(&mut w, &[sopp(2, 1), vop2(V_ADD_NC_U32, 2, int(1), v(0))]);
    assert_eq!(w.vu(2, 3), 0);
    // a backward loop: each pass adds 1 in live lanes, then turns off the lowest
    // live lane (s_andn1_wrexec_b32 with s_wqm-free bit masks), until EXEC is 0
    let mut w = wave(32);
    set_exec(&mut w, 0b111);
    let p = [
        vop2(V_ADD_NC_U32, 2, int(1), v(2)),
        vop1(V_READFIRSTLANE, 30, v(0)), // s30 = lowest live lane id
        vop2(V_ADD_NC_U32, 3, 30, v(31)),
        sop1(0x46, 20, 12),      // exec = ~s12 & exec (s12 is set below)
        sopp(9, (-5i16) as u16), // s_cbranch_execnz to the top
    ];
    // s12 must be the bit of the lowest live lane: build it with writelane/readlane
    // is overkill here; instead pass it in three steps by hand.
    let _ = p;
    let mut q = vec![];
    for bit in [1u32, 2, 4] {
        q.push(vop2(V_ADD_NC_U32, 2, int(1), v(2)));
        let _ = bit;
    }
    run(&mut w, &q);
    // the real loop
    let mut w = wave(32);
    set_exec(&mut w, 0b111);
    w.sgpr[12] = C::u32(1);
    w.sgpr[13] = C::u32(3);
    w.sgpr[14] = C::u32(7);
    // pass k clears s(12+k-1); s15 holds which: rotate s12..s14 by readlane of v4
    // Simpler, fully determined loop: clear one bit per pass via a writelane'd v4
    for l in 0..3 {
        w.set_v(4, l, C::u32(1 << l)).unwrap();
    }
    w.sgpr[16] = C::u32(0);
    let mut loop_ = vec![vop2(V_ADD_NC_U32, 2, int(1), v(2))]; // 0x00
    loop_.extend(vop3(V_READLANE, 12, [v(4), 16, 0], M::default())); // 0x04 s12 = v4[s16]
    loop_.extend(vop3(V_WRITELANE, 5, [16, 16, 0], M::default())); // 0x0c v5[s16] = s16
    loop_.push(sop1(0x46, 20, 12)); // 0x14 exec &= ~s12
    loop_.extend(vop3(V_READLANE, 16, [v(6), 12, 0], M::default())); // 0x18 s16 = v6[s12 & 31]
    loop_.push(sopp(9, (-9i16) as u16)); // 0x20 execnz -> 0x24 - 36 = 0
    for (l, nx) in [(1u32, 1u32), (2, 2), (4, 3)] {
        w.set_v(6, l, C::u32(nx)).unwrap();
    }
    run(&mut w, &loop_);
    assert_eq!(
        [w.vu(2, 0), w.vu(2, 1), w.vu(2, 2), w.vu(2, 3)],
        [1, 2, 3, 0]
    );
    assert_eq!([w.vu(5, 0), w.vu(5, 1), w.vu(5, 2)], [0, 1, 2]);
    assert_eq!(w.exec_u(), 0);
}

#[test]
fn getpc_setpc_swappc() {
    let mut w = wave(32);
    w.set_s(4, &C::u64(0x1010)).unwrap();
    let p = [
        sop1(0x1f, 0, 0),                    // 0x1000 s_getpc_b64 s[0:1]
        sop1(0x21, 2, 4),                    // 0x1004 s_swappc_b64 s[2:3], s[4:5]
        vop2(V_ADD_NC_U32, 2, int(1), v(0)), // 0x1008
        endpgm(),                            // 0x100c
        vop2(V_ADD_NC_U32, 3, int(2), v(0)), // 0x1010
        sop1(0x20, 0, 2),                    // 0x1014 s_setpc_b64 s[2:3]
    ];
    w.pc = 0x1000;
    let n = wave::run(&mut w, &bytes(&p), 0x1000, 100).unwrap();
    assert_eq!(n, 6);
    assert_eq!(w.s_n(0, 2).unwrap().v, 0x1004);
    assert_eq!(w.s_n(2, 2).unwrap().v, 0x1008);
    assert_eq!(w.vu(2, 3), 4);
    assert_eq!(w.vu(3, 3), 5);
}

#[test]
fn setreg_writes_mode_fields() {
    // the title's write: hwreg(MODE, 2, 2) = 1 (f16/f64 round toward +inf)
    let mut w = wave(32);
    w.mode = C::u32(0xc0);
    run(&mut w, &[sopk(0x15, 0, 0x881), 1]);
    assert_eq!(w.mode.v, 0xc4);
    // hwreg(MODE, 0, 2) = 3: f32 round toward zero
    let mut w = wave(32);
    w.mode = C::u32(0xc0);
    fill(&mut w, 2, F1);
    fill(&mut w, 3, 0x3380_0001);
    run(
        &mut w,
        &[
            vop2(V_ADD_F32, 4, v(2), 3),
            sopk(0x15, 0, 1 << 11 | 1),
            3,
            vop2(V_ADD_F32, 5, v(2), 3),
        ],
    );
    assert_eq!(w.vu(4, 0), F1 + 1, "nearest even rounds up");
    assert_eq!(w.vu(5, 0), F1, "toward zero");
    assert_eq!(w.mode.v, 0xc3);
    // the corpus' other setreg targets (hwreg 20 and 21, 32 bits) are kept aside
    let mut w = wave(32);
    run(
        &mut w,
        &[sopk(0x15, 0, 0xf814), 0xdead_beef, sopk(0x12, 7, 0xf814)],
    );
    assert_eq!(w.su(7), 0xdead_beef);
    assert_eq!(w.mode.v, 0);
}

#[test]
fn no_op_instructions() {
    let mut w = wave(64);
    let before = w.clone();
    run(
        &mut w,
        &[
            sopp(0, 3),
            sopp(0xc, 0),
            sopp(0xa, 0),
            sopp(0x10, 9),
            sopp(0x20, 3),
            sopk(0x17, NULL_CODE, 0),
            0x7E00_0000,
        ],
    );
    assert_eq!(w.vgpr, before.vgpr);
    assert_eq!(w.sgpr, before.sgpr);
    assert_eq!(w.scc, before.scc);
    assert_eq!(w.mode, before.mode);
}

// ---------------------------------------------------------------------------
// DPP and SDWA.

/// The ISA's DPP_CTRL table (§13.3.9) and LLVM's row_share/row_xmask, written
/// out independently of valu.rs.
fn dpp_ref(ctrl: u32, n: u32) -> Option<u32> {
    let c = ctrl & 0xf;
    match ctrl {
        0..=0xff => Some((n & 0x3c) + (ctrl >> ((n % 4) * 2) & 3)),
        0x101..=0x10f => ((n & 0xf) < 16 - c).then(|| n + c),
        0x111..=0x11f => ((n & 0xf) >= c).then(|| n - c),
        0x121..=0x12f => Some(if (n & 0xf) >= c { n - c } else { n + 16 - c }),
        0x140 => Some((n & !0xf) + 15 - (n & 0xf)),
        0x141 => Some((n & !0x7) + 7 - (n & 7)),
        0x150..=0x15f => Some((n & !0xf) + c),
        0x160..=0x16f => Some((n & !0xf) + ((n & 0xf) ^ c)),
        _ => unreachable!(),
    }
}

#[test]
fn dpp16_every_control() {
    let ctrls: Vec<u32> = [0x1b, 0x4e, 0xb1, 0xe4, 0x00, 0xff]
        .into_iter()
        .chain(0x101..=0x10f)
        .chain(0x111..=0x11f)
        .chain(0x121..=0x12f)
        .chain([0x140, 0x141])
        .chain(0x150..=0x15f)
        .chain(0x160..=0x16f)
        .collect();
    for lanes in [32u32, 64] {
        for &ctrl in &ctrls {
            for bc in [false, true] {
                let mut w = wave(lanes);
                fill(&mut w, 2, 0xdead);
                run(
                    &mut w,
                    &[
                        vop2(V_ADD_NC_U32, 2, 0xfa, 31),
                        dpp16(ctrl, 1, 0xf, 0xf, bc, false),
                    ],
                );
                for l in 0..lanes {
                    let want = match dpp_ref(ctrl, l) {
                        Some(s) => s * 3 + 7,
                        None if bc => 0,
                        None => 0xdead,
                    };
                    assert_eq!(
                        w.vu(2, l),
                        want,
                        "wave{lanes} ctrl {ctrl:#x} bc {bc} lane {l}"
                    );
                }
            }
        }
    }
}

#[test]
fn dpp16_row_and_bank_masks() {
    let mut w = wave(64);
    run(
        &mut w,
        &[
            vop2(V_ADD_NC_U32, 2, 0xfa, 31),
            dpp16(0xe4, 1, 0b1010, 0b0110, true, false),
        ],
    );
    for l in 0..64 {
        let on = (0b1010 >> (l / 16)) & 1 == 1 && (0b0110 >> ((l >> 2) & 3)) & 1 == 1;
        assert_eq!(w.vu(2, l), if on { l * 3 + 7 } else { 0 }, "lane {l}");
    }
}

#[test]
fn dpp_fetch_inactive() {
    for fi in [false, true] {
        let mut w = wave(32);
        set_exec(&mut w, !0b10u64);
        run(
            &mut w,
            &[
                vop2(V_ADD_NC_U32, 2, 0xfa, 31),
                dpp16(0xb1, 1, 0xf, 0xf, true, fi),
            ],
        );
        assert_eq!(
            w.vu(2, 0),
            if fi { 10 } else { 0 },
            "lane 0 reads masked-off lane 1"
        );
        assert_eq!(w.vu(2, 1), 0, "lane 1 is off");
        assert_eq!(w.vu(2, 2), 3 * 3 + 7);
    }
    // without bound_ctrl, a masked-off source lane leaves the destination alone
    let mut w = wave(32);
    fill(&mut w, 2, 0xdead);
    set_exec(&mut w, !0b10u64);
    run(
        &mut w,
        &[
            vop2(V_ADD_NC_U32, 2, 0xfa, 31),
            dpp16(0xb1, 1, 0xf, 0xf, false, false),
        ],
    );
    assert_eq!(w.vu(2, 0), 0xdead);
    assert_eq!(w.vu(2, 3), 2 * 3 + 7);
}

#[test]
fn dpp8() {
    for lanes in [32u32, 64] {
        for sel in [0x924u32, 0x93_6012, 0xde_54c1, 0xfa_c688] {
            let mut w = wave(lanes);
            run(&mut w, &[vop2(V_ADD_NC_U32, 2, 0xe9, 31), 1 | sel << 8]);
            for l in 0..lanes {
                let from = (l & !7) + (sel >> (3 * (l & 7)) & 7);
                assert_eq!(w.vu(2, l), from * 3 + 7, "sel {sel:#x} lane {l}");
            }
        }
    }
}

#[test]
fn dpp_on_reversed_integer_op_permutes_vsrc1() {
    if wave::find_op("v_subrev_nc_u32").is_none() {
        eprintln!("v_subrev_nc_u32 not registered (int family): skipped");
        return;
    }
    let mut w = wave(32);
    for l in 0..32 {
        w.set_v(31, l, C::u32(l * 1000)).unwrap();
    }
    // v_subrev_nc_u32 v2, v31 (DPP word's VGPR), v1: D = vsrc1 - src0, row_shr:1 on vsrc1
    run(
        &mut w,
        &[
            vop2(V_SUBREV_NC_U32, 2, 0xfa, 1),
            dpp16(0x111, 31, 0xf, 0xf, true, false),
        ],
    );
    for l in 0..32 {
        let s1 = if l % 16 == 0 { 0 } else { (l - 1) * 3 + 7 };
        assert_eq!(w.vu(2, l), s1.wrapping_sub(l * 1000), "lane {l}");
    }
}

#[test]
fn sdwa_selects_and_destinations() {
    let mut w = wave(32);
    for l in 0..32 {
        w.set_v(2, l, C::u32(0x80ff_7f01 ^ l)).unwrap();
    }
    fill(&mut w, 3, 0x0001_0002);
    for r in 4..7 {
        fill(&mut w, r, 0xaaaa_aaaa);
    }
    run(
        &mut w,
        &[
            vop2(V_ADD_NC_U32, 4, 0xf9, 3),
            sdwa(2, 6, 0, 3, true, 5, false), // sext byte3 (0x80) + word1 (1)
            vop2(V_ADD_NC_U32, 5, 0xf9, 3),
            sdwa(2, 5, 2, 1, false, 0, false), // byte1 0x7f + byte0 2 -> word1, keep rest
            vop2(V_ADD_NC_U32, 6, 0xf9, 3),
            sdwa(2, 2, 1, 1, false, 0, false), // same into byte2, sign-extended above
        ],
    );
    assert_eq!(w.vu(4, 0), 0xffff_ff81);
    assert_eq!(w.vu(5, 0), 0x0081_aaaa);
    assert_eq!(w.vu(6, 0), 0xff81_0000);
}

// ---------------------------------------------------------------------------
// Lane ops.

#[test]
fn readlane_writelane_readfirstlane() {
    for lanes in [32u32, 64] {
        let mut w = wave(lanes);
        w.sgpr[9] = C::u32(lanes + 5);
        w.sgpr[10] = C::u32(0xabc);
        set_exec(&mut w, 0b1100_0000);
        let mut p = vec![];
        p.extend(vop3(V_READLANE, 20, [v(1), 9, 0], M::default()));
        p.extend(vop3(V_READLANE, 21, [v(1), int(3), 0], M::default()));
        p.extend(vop3(V_WRITELANE, 1, [10, int(2), 0], M::default()));
        p.push(vop1(V_READFIRSTLANE, 22, v(1)));
        run(&mut w, &p);
        assert_eq!(w.su(20), 5 * 3 + 7, "lane select wraps");
        assert_eq!(w.su(21), 3 * 3 + 7);
        assert_eq!(w.vu(1, 2), 0xabc, "writelane ignores EXEC");
        assert_eq!(w.vu(1, 3), 3 * 3 + 7);
        assert_eq!(w.su(22), 6 * 3 + 7, "first active lane is 6");
        set_exec(&mut w, 0);
        run(&mut w, &[vop1(V_READFIRSTLANE, 23, v(1))]);
        assert_eq!(w.su(23), 7, "no active lane reads lane 0");
    }
}

#[test]
fn permlanex16() {
    for lanes in [32u32, 64] {
        for opsel in [0b01u32, 0b00, 0b10] {
            let (s1, s2) = (0x0765_4321u32, 0xfedc_ba98u32);
            let mut w = wave(lanes);
            w.sgpr[10] = C::u32(s1);
            w.sgpr[11] = C::u32(s2);
            fill(&mut w, 2, 0xdead);
            let ex = 0xfff7_fffe_ffff_fffeu64;
            set_exec(&mut w, ex);
            let ex = ex & rdna2_sem::bv::mask(lanes) as u64;
            run(
                &mut w,
                &vop3(
                    V_PERMLANEX16,
                    2,
                    [v(1), 10, 11],
                    M {
                        opsel,
                        ..M::default()
                    },
                ),
            );
            let sel = (s2 as u64) << 32 | s1 as u64;
            for l in 0..lanes {
                let from = ((l / 16) ^ 1) * 16 + (sel >> (4 * (l % 16)) & 0xf) as u32;
                let want = if ex >> l & 1 == 0 {
                    0xdead
                } else if opsel & 1 == 1 || ex >> from & 1 == 1 {
                    from * 3 + 7
                } else if opsel & 2 == 2 {
                    0
                } else {
                    0xdead
                };
                assert_eq!(w.vu(2, l), want, "wave{lanes} opsel {opsel} lane {l}");
            }
        }
    }
}

#[test]
fn mbcnt() {
    for lanes in [32u32, 64] {
        let mut w = wave(lanes);
        let m = 0xf0f0_f0f0_ffff_0000u64;
        w.set_s(10, &C::u64(m)).unwrap();
        let mut p = vec![];
        p.extend(vop3(V_MBCNT_LO, 2, [10, ZERO, 0], M::default()));
        p.extend(vop3(V_MBCNT_HI, 2, [11, v(2), 0], M::default()));
        run(&mut w, &p);
        for l in 0..lanes {
            let below = if l == 0 {
                0
            } else {
                m & (u64::MAX >> (64 - l))
            };
            assert_eq!(w.vu(2, l), below.count_ones(), "wave{lanes} lane {l}");
        }
    }
}

/// ISA §12.13.1's worked examples, inputs {1..0x20}.
#[test]
fn swizzle_matches_isa_examples() {
    let ex: &[(u16, [u32; 32])] = &[
        (
            0xe000,
            [
                0x1, 0x11, 0x9, 0x19, 0x5, 0x15, 0xd, 0x1d, 0x3, 0x13, 0xb, 0x1b, 0x7, 0x17, 0xf,
                0x1f, 0x2, 0x12, 0xa, 0x1a, 0x6, 0x16, 0xe, 0x1e, 0x4, 0x14, 0xc, 0x1c, 0x8, 0x18,
                0x10, 0x20,
            ],
        ),
        (
            0xe010,
            [
                0x1, 0x9, 0x5, 0xd, 0x3, 0xb, 0x7, 0xf, 0x2, 0xa, 0x6, 0xe, 0x4, 0xc, 0x8, 0x10,
                0x11, 0x19, 0x15, 0x1d, 0x13, 0x1b, 0x17, 0x1f, 0x12, 0x1a, 0x16, 0x1e, 0x14, 0x1c,
                0x18, 0x20,
            ],
        ),
        (
            0xc000 | 1 << 5,
            [
                0x2, 0x3, 0x4, 0x5, 0x6, 0x7, 0x8, 0x9, 0xa, 0xb, 0xc, 0xd, 0xe, 0xf, 0x10, 0x11,
                0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f,
                0x20, 0x1,
            ],
        ),
        (
            0xc000 | 1 << 10 | 1 << 5,
            [
                0x20, 0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7, 0x8, 0x9, 0xa, 0xb, 0xc, 0xd, 0xe, 0xf,
                0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d,
                0x1e, 0x1f,
            ],
        ),
    ];
    for (off, want) in ex {
        let got: Vec<u32> = (0..32).map(|i| swizzle_lane(*off, i) + 1).collect();
        assert_eq!(&got[..], &want[..], "offset {off:#x}");
    }
    for i in 0..64 {
        assert_eq!(swizzle_lane(0xe01f, i), i, "mask 0x1f: no swizzle");
    }
    // bitmask mode: ((i & and) | or) ^ xor within each 32
    assert_eq!(swizzle_lane(0x1f | 0x10 << 10, 3), 19);
    assert_eq!(swizzle_lane(0x1f | 0x10 << 10, 35), 51);
    assert_eq!(swizzle_lane(5 << 5, 40), 37);
    // quad mode
    assert_eq!(swizzle_lane(0x8000 | 0b00_01_10_11, 4), 7);
}

#[test]
fn ds_swizzle_modes_and_inactive_lanes() {
    for lanes in [32u32, 64] {
        for off in [
            0x2000u16 | 0x1f,
            0x8000 | 0b00_01_10_11,
            0xc000 | 1 << 10 | 3 << 5,
            5 << 5,
            0xe015,
        ] {
            let mut w = wave(lanes);
            fill(&mut w, 2, 0xdead);
            let ex = 0xffff_ffff_fff7_ff7fu64;
            set_exec(&mut w, ex);
            let ex = ex & rdna2_sem::bv::mask(lanes) as u64;
            run(&mut w, &ds(DS_SWIZZLE, 2, 1, 0, off));
            for l in 0..lanes {
                let j = swizzle_lane(off, l);
                let want = if ex >> l & 1 == 0 {
                    0xdead
                } else if ex >> j & 1 == 1 {
                    j * 3 + 7
                } else {
                    0
                };
                assert_eq!(w.vu(2, l), want, "wave{lanes} offset {off:#x} lane {l}");
            }
        }
    }
}

#[test]
fn ds_bpermute() {
    for lanes in [32u32, 64] {
        let mut w = wave(lanes);
        for l in 0..lanes {
            w.set_v(3, l, C::u32(((l * 7 + 3) % lanes) * 4 + lanes * 4 * 5))
                .unwrap();
        }
        set_exec(&mut w, 0xffff_fffe);
        run(&mut w, &ds(DS_BPERMUTE, 2, 3, 1, 0));
        for l in 1..32 {
            let j = (l * 7 + 3) % lanes;
            let want = if j == 0 || j >= 32 { 0 } else { j * 3 + 7 };
            assert_eq!(w.vu(2, l), want, "wave{lanes} lane {l}");
        }
        assert_eq!(w.vu(2, 0), 0);
    }
}

#[test]
fn movrel_and_swap() {
    let mut w = wave(32);
    for l in 0..32 {
        w.set_v(17, l, C::u32(1700 + l)).unwrap();
        w.set_v(7, l, C::u32(700 + l)).unwrap();
    }
    w.sgpr[M0 as usize] = C::u32(10);
    set_exec(&mut w, 0xffff_fff0);
    // ISA §12.8 examples: movrels v5, v7 reads v17; movreld v5, v7 writes v15
    run(
        &mut w,
        &[
            vop1(V_MOVRELS, 5, v(7)),
            vop1(V_MOVRELD, 5, v(7)),
            vop1(V_SWAP, 7, v(17)),
        ],
    );
    assert_eq!(w.vu(5, 4), 1704);
    assert_eq!(w.vu(5, 0), 0);
    assert_eq!(w.vu(15, 4), 704);
    assert_eq!(w.vu(7, 4), 1704);
    assert_eq!(w.vu(17, 4), 704);
    assert_eq!(w.vu(7, 0), 700, "swap is EXEC-masked");
}

// ---------------------------------------------------------------------------
// The symbolic reading, and wave64 against two wave32 halves.

fn decode(words: &[u32]) -> Vec<larp_shader::gfx10::Instruction> {
    let mut all = words.to_vec();
    all.push(endpgm());
    larp_shader::gfx10::decode(&bytes(&all)).unwrap()
}

fn rng(seed: u64) -> impl FnMut() -> u64 {
    let mut x = seed;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }
}

#[test]
fn symbolic_wave_equals_concrete() {
    let mut p = vec![
        vop2(V_ADD_NC_U32, 2, 0xfa, 3),
        dpp16(0x121, 1, 0xf, 0xb, false, false),
        vop2(V_ADD_NC_U32, 4, 0xe9, 2),
        1 | 0xde_54c1 << 8,
        vopc(V_CMP_LT_F32, v(1), 2),
        vop2(V_CNDMASK, 5, v(4), 1),
    ];
    p.extend(vop3(
        V_PERMLANEX16,
        6,
        [v(5), 10, 11],
        M {
            opsel: 0,
            ..M::default()
        },
    ));
    p.extend(vop3(V_READLANE, 12, [v(6), 13, 0], M::default()));
    p.extend(ds(DS_SWIZZLE, 7, 6, 0, 0xc000 | 7 << 5 | 3));
    p.extend(ds(DS_BPERMUTE, 8, 1, 7, 0));
    p.extend(vop3(V_MBCNT_LO, 9, [EXEC, v(8), 0], M::default()));
    p.push(sop1(0x3c, 20, 106));
    let prog = decode(&p);
    let mut next = rng(0x9e37_79b9_7f4a_7c15);
    let lanes = 32;
    rdna2_sem::bv::reset_terms();
    let mut sw = Wave::<S>::symbolic(lanes, 10, "");
    for i in &prog {
        if let Flow::End = wave::step(&mut sw, i).unwrap() {
            break;
        }
    }
    for _ in 0..4 {
        let mut cw = Wave::<C>::init(lanes, 10, |_, w| {
            C::new(w, (next() as u128) << 64 | next() as u128)
        });
        cw.sgpr[13] = C::u32((next() % 64) as u32);
        cw.mode = C::u32(0xc0);
        let mut env = HashMap::new();
        env.insert("mode".to_string(), cw.mode);
        env.insert("scc".to_string(), cw.scc);
        for c in 0..128u32 {
            env.insert(format!("s{c}"), cw.sgpr[c as usize]);
        }
        for r in 0..10 {
            for l in 0..lanes {
                env.insert(format!("v{r}_{l}"), cw.vgpr[r][l as usize]);
            }
        }
        for i in &prog {
            if let Flow::End = wave::step(&mut cw, i).unwrap() {
                break;
            }
        }
        for r in 0..10 {
            for l in 0..lanes as usize {
                assert_eq!(
                    rdna2_sem::smt::eval(&sw.vgpr[r][l], &env),
                    cw.vgpr[r][l],
                    "v{r} lane {l}"
                );
            }
        }
        for c in 0..128 {
            assert_eq!(rdna2_sem::smt::eval(&sw.sgpr[c], &env), cw.sgpr[c], "s{c}");
        }
        assert_eq!(rdna2_sem::smt::eval(&sw.scc, &env), cw.scc);
    }
}

#[test]
fn symbolic_branch_returns_the_condition() {
    let prog = decode(&[sopp(8, 1), vop2(V_ADD_NC_U32, 2, int(1), v(0))]);
    let mut sw = Wave::<S>::symbolic(32, 4, "");
    sw.pc = 0;
    match wave::step(&mut sw, &prog[0]).unwrap() {
        Flow::Branch { cond, taken, next } => {
            assert_eq!((taken, next), (8, 4));
            assert_eq!(sw.pc, 4);
            assert_eq!(cond.width(), 1);
        }
        f => panic!("{f:?}"),
    }
}

#[test]
fn wave64_lane_local_block_equals_two_wave32_halves() {
    let mut p = vec![
        vop2(V_ADD_NC_U32, 2, 0xfa, 3),
        dpp16(0x140, 1, 0xf, 0xf, true, true),
        vop2(V_ADD_NC_U32, 4, 0xe9, 2),
        1 | 0xde_54c1 << 8,
        vopc(V_CMP_LT_F32, v(1), 2),
        vop2(V_CNDMASK, 5, v(4), 1),
    ];
    p.extend(vop3(
        V_PERMLANEX16,
        6,
        [v(5), 10, 11],
        M {
            opsel: 1,
            ..M::default()
        },
    ));
    p.extend(ds(DS_SWIZZLE, 7, 6, 0, 0x8000 | 0b00_01_10_11));
    let prog = decode(&p);
    let mut next = rng(0x2545_f491_4f6c_dd1d);
    for _ in 0..16 {
        let mut w = Wave::<C>::init(64, 10, |_, w| {
            C::new(w, (next() as u128) << 64 | next() as u128)
        });
        w.set_exec(&C::u64(u64::MAX));
        w.mode = C::u32(0xc0);
        let (mut h0, mut h1) = split_halves(&w);
        for i in &prog {
            for x in [&mut w, &mut h0, &mut h1] {
                wave::step(x, i).unwrap();
            }
        }
        let j = join_halves(&h0, &h1);
        assert_eq!(j.vgpr, w.vgpr);
        assert_eq!(j.vcc(), w.vcc());
        assert_eq!(j.exec(), w.exec());
    }
}

#[test]
fn cmpx_writes_exec_only() {
    const V_CMPX_LT_F32: u32 = 0x11;
    for lanes in [32u32, 64] {
        for vop3_form in [false, true] {
            let mut w = wave(lanes);
            for l in 0..lanes {
                w.set_v(2, l, C::u32(if l % 3 == 0 { F1 } else { F3 }))
                    .unwrap();
            }
            fill(&mut w, 3, F2);
            let ex = 0xffff_0000_ffff_0fffu64;
            set_exec(&mut w, ex);
            w.set_mask(VCC as u8, &C::new(lanes, 0x1234)).unwrap();
            let p = if vop3_form {
                vop3(V_CMPX_LT_F32, EXEC, [v(2), v(3), 0], M::default()).to_vec()
            } else {
                vec![vopc(V_CMPX_LT_F32, v(2), 3)]
            };
            run(&mut w, &p);
            let want: u64 = (0..lanes)
                .filter(|l| l % 3 == 0 && ex >> l & 1 == 1)
                .map(|l| 1u64 << l)
                .sum();
            assert_eq!(w.exec_u(), want, "wave{lanes} vop3 {vop3_form}");
            assert_eq!(w.vcc().v, 0x1234, "VCC untouched");
        }
    }
    // the compares no family registers as v_cmp: u64 and u16
    const V_CMPX_LT_U64: u32 = 0xf1;
    const V_CMPX_NE_U16: u32 = 0xbd;
    let mut w = wave(32);
    for l in 0..32 {
        w.set_v(4, l, C::u32(l)).unwrap();
        w.set_v(5, l, C::u32(if l < 8 { 1 } else { 0 })).unwrap();
        w.set_v(6, l, C::u32(10)).unwrap();
        w.set_v(7, l, C::u32(0)).unwrap();
        w.set_v(8, l, C::u32(0x5_0007)).unwrap();
    }
    run(&mut w, &[vopc(V_CMPX_LT_U64, v(6), 4)]); // {v7:v6} = 10 < {v5:v4}
    assert_eq!(
        w.exec_u(),
        0xff | (0..32).filter(|l| *l > 10).map(|l| 1u64 << l).sum::<u64>()
    );
    set_exec(&mut w, u64::MAX);
    run(&mut w, &[vopc(V_CMPX_NE_U16, v(8), 0)]); // low half 7 != lane id
    assert_eq!(w.exec_u(), 0xffff_ffff & !(1 << 7));
}

// ---------------------------------------------------------------------------
// Memory through `memext::MemExt` (HOME-3030's mem semantics).

#[test]
fn memory_through_memext() {
    use rdna2_sem::mem::{MemState, Policy};
    use rdna2_sem::memext::MemExt;
    let mubuf = |op: u32, vdata: u32, vaddr: u32, srsrc: u32, offset: u32| -> [u32; 2] {
        [
            0xE000_0000 | op << 18 | 1 << 12 | offset,
            ZERO << 24 | (srsrc / 4) << 16 | vdata << 8 | vaddr,
        ]
    };
    let smem = |op: u32, sdata: u32, sbase: u32, offset: u32| -> [u32; 2] {
        [
            0xF400_0000 | op << 18 | sdata << 6 | (sbase / 2),
            NULL_CODE << 25 | offset,
        ]
    };
    let exp = |target: u32, en: u32, v: [u32; 4]| -> [u32; 2] {
        [
            0xF800_0000 | 1 << 11 | target << 4 | en,
            v[3] << 24 | v[2] << 16 | v[1] << 8 | v[0],
        ]
    };
    for lanes in [32u32, 64] {
        let mut w = wave(lanes);
        // V# at 0x1_0000 (raw buffer, num_records 0x1000, dword format) in s[4:7]
        for (i, x) in [0x0001_0000u32, 0, 0x1000, 0x3101_6fac]
            .into_iter()
            .enumerate()
        {
            w.sgpr[4 + i] = C::u32(x);
        }
        w.set_s(8, &C::u64(0x2_0000)).unwrap();
        set_exec(&mut w, 0xffff_fffe_ffff_ff7f);
        let mut p = vec![vop2(0x1a, 2, int(2), 0)]; // v_lshlrev_b32 v2, 2, v0 (byte offset)
        p.extend(mubuf(0x1c, 1, 2, 4, 0)); // buffer_store_dword v1, v2, s[4:7], 0 offen
        p.extend(mubuf(0x0c, 3, 2, 4, 0)); // buffer_load_dword v3, v2, s[4:7], 0 offen
        p.extend(smem(0, 20, 8, 4)); // s_load_dword s20, s[8:9], 4
        p.extend(exp(0, 0xf, [1, 3, 1, 3])); // exp mrt0 v1, v3, v1, v3 done
        let mut st = MemState::<C>::new(0x1000, Policy::RDNA2);
        st.global
            .write(&C::new(1, 1), &C::u64(0x2_0004), &C::u32(0xfeed_f00d));
        let mut ext = MemExt::new(st);
        if wave::find_op("v_lshlrev_b32").is_none() {
            eprintln!("v_lshlrev_b32 not registered (int family): skipped");
            return;
        }
        let mut all = p.clone();
        all.push(endpgm());
        w.pc = 0x1000;
        wave::run_ext(&mut w, &bytes(&all), 0x1000, 100, &mut ext).unwrap();
        let ex = w.exec_u();
        for l in 0..lanes {
            let on = ex >> l & 1 == 1;
            let stored = ext.st.global.read(&C::u64(0x1_0000 + 4 * l as u64), 4).v as u32;
            assert_eq!(stored == l * 3 + 7, on, "wave{lanes} lane {l} store");
            assert_eq!(
                w.vu(3, l),
                if on { l * 3 + 7 } else { 0 },
                "wave{lanes} lane {l} load"
            );
        }
        assert_eq!(w.su(20), 0xfeed_f00d);
        assert_eq!(ext.st.exports.len(), 1);
        assert_eq!(ext.st.exports[0].exec.v as u64, ex);
        let d = ext.st.exports[0].data[1].as_ref().unwrap();
        assert_eq!(d[0].v as u32, 7);
        assert!(
            ext.st
                .effects
                .iter()
                .filter(|e| e.op == "buffer_store_dword")
                .count() as u32
                >= lanes - 2
        );
    }
}

/// HOME-3032's hardware rows: v_alignbit op_sel picks the shift byte of S2 (AnyPS5
/// Vop3AlignOpSel, gfx1035); an inline float on an f16 v_fma_mix source reads as
/// f16 (Leonida test_alu_vop3_mods_hw.py, gfx1036).
#[test]
fn align_op_sel_and_fma_mix_inline_constants() {
    const V_ALIGNBIT_B32: u32 = 0x14e;
    let mut w = wave(32);
    fill(&mut w, 4, 0xc000_1234);
    fill(&mut w, 5, 0x73ab_4876);
    fill(&mut w, 6, 0x0408_2408);
    let mut p = vop3(
        V_ALIGNBIT_B32,
        11,
        [v(4), v(5), v(6)],
        M {
            opsel: 1,
            ..M::default()
        },
    )
    .to_vec();
    p.extend(vop3(
        V_ALIGNBIT_B32,
        12,
        [v(4), v(5), v(6)],
        M {
            opsel: 0b1001,
            ..M::default()
        },
    ));
    run(&mut w, &p);
    assert_eq!(w.vu(11, 0), 0x473a_b487);
    assert_eq!(w.vu(12, 0), 0xb487_0000);
    // v_fma_mix_f32 v4, 1.0, 1.0, -v1 op_sel_hi:[1,1,1] (VOP3P 0x20)
    let mix = |s: [u32; 3], neg: u32| -> [u32; 2] {
        [
            0xCC00_0000 | 0x20 << 16 | 1 << 14 | 4,
            neg << 29 | 3 << 27 | s[2] << 18 | s[1] << 9 | s[0],
        ]
    };
    let mut w = wave(32);
    w.mode = C::u32(0x1c0);
    fill(&mut w, 1, 0x4100_c380);
    w.sgpr[7] = C::u32(0x3c00);
    fill(&mut w, 2, 0x3c00);
    run(&mut w, &mix([ONE_F, ONE_F, v(1)], 0b100));
    assert_eq!(w.vu(4, 0), 0x4098_0000);
    let mut w = wave(32);
    w.mode = C::u32(0x1c0);
    fill(&mut w, 1, 0x4100_c380);
    w.sgpr[7] = C::u32(0x0000_0000);
    run(&mut w, &mix([v(1), 7, ONE_F], 0));
    assert_eq!(w.vu(4, 0), 0x3f80_0000);
}
