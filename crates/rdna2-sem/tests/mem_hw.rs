//! Hardware-measured vectors for the memory semantics.
//!
//! Source: the Leonida project's measurements on AMD RDNA2 GPUs (gfx1036 integrated,
//! RX 6800 gfx1030, RX 6700 gfx1031) and RDNA1 (gfx1011), as recorded in its
//! tests/semantic/ files and docs/buffer_bounds.md / docs/buffer_formats.md
//! (public mirror git.nite07.com/nite/leonida @ 0f0f268d). Only the measured facts
//! (inputs and results) are used here; no code is taken (Leonida is GPL-3.0).
//! Each test names the file the rows come from.

use rdna2_sem::bv::C;
use rdna2_sem::mem::{MemState, Policy, WaveIn, buffer, smem};

const BASE: u64 = 0x1_0000;

fn st() -> MemState<C> {
    MemState::new(0, Policy::RDNA2)
}

fn wave() -> WaveIn<C> {
    WaveIn {
        lanes: 1,
        exec: C::new(1, 1),
        m0: C::u32(0),
    }
}

/// V# at BASE, stride 0, `nr` bytes, format `fmt`, selectors (x, y, z, w), OOB mode.
fn vsharp(fmt: u32, nr: u32, sel: [u32; 4], oob: u32, stride: u32) -> [C; 4] {
    let s = sel[0] | sel[1] << 3 | sel[2] << 6 | sel[3] << 9;
    [
        C::u32(BASE as u32),
        C::u32((BASE >> 32) as u32 | stride << 16),
        C::u32(nr),
        C::u32(s | fmt << 12 | 1 << 24 | oob << 28),
    ]
}

const X001: [u32; 4] = [4, 0, 0, 1];
const XYZW: [u32; 4] = [4, 5, 6, 7];
const XY01: [u32; 4] = [4, 5, 0, 1];

fn run(
    st: &mut MemState<C>,
    name: &'static str,
    rs: &[C; 4],
    f: &buffer::BufFields,
    vaddr: Vec<C>,
    vdata: Vec<C>,
    soffset: u32,
) -> Vec<u32> {
    let r = buffer::buffer(
        st,
        &wave(),
        name,
        f,
        rs,
        &C::u32(soffset),
        &[buffer::BufLane { vaddr, vdata }],
    )
    .unwrap();
    r[0].iter().map(|c| c.v as u32).collect()
}

fn poke(st: &mut MemState<C>, a: u64, bytes: &[u8]) {
    for (i, b) in bytes.iter().enumerate() {
        st.global.write_byte(
            &C::new(1, 1),
            &C::new(64, (a + i as u64) as u128),
            &C::new(8, *b as u128),
        );
    }
}

fn peek(st: &MemState<C>, a: u64, n: u64) -> u64 {
    (0..n).fold(0, |acc, i| {
        acc | (st.global.read_byte(&C::new(64, (a + i) as u128)).v as u64) << (8 * i)
    })
}

/// test_buffer_f16_narrowing_hw.py (gfx1036): (f32, 16_FLOAT store / d16 load of 32_FLOAT result).
const NARROW: [(u32, u16); 45] = [
    (0x3F801000, 0x3C00),
    (0x3F803000, 0x3C01),
    (0x3F801800, 0x3C00),
    (0x3F800800, 0x3C00),
    (0xBF801000, 0xBC00),
    (0xBF803000, 0xBC01),
    (0xBF801800, 0xBC00),
    (0x477FE000, 0x7BFF),
    (0x477FEFFF, 0x7BFF),
    (0x477FF000, 0x7BFF),
    (0x477FF001, 0x7BFF),
    (0x47800000, 0x7BFF),
    (0x501502F9, 0x7BFF),
    (0xD01502F9, 0xFBFF),
    (0x7F800000, 0x7C00),
    (0xFF800000, 0xFC00),
    (0x7FC00000, 0x7E00),
    (0x7FA00000, 0x7D00),
    (0xFFC12345, 0xFE09),
    (0x33C00000, 0x0001),
    (0x33A00000, 0x0001),
    (0x33000000, 0x0000),
    (0x33000001, 0x0000),
    (0x38800000, 0x0400),
    (0x387FC000, 0x03FF),
    (0x387FE000, 0x03FF),
    (0x00000001, 0x0000),
    (0x80000000, 0x8000),
    (0x3EAAAAAB, 0x3555),
    (0x40490FDB, 0x4248),
    (0xC0490FDB, 0xC248),
    (0x3DCCCCCD, 0x2E66),
    (0x477FE001, 0x7BFF),
    (0xC77FF000, 0xFBFF),
    (0x337FFFFF, 0x0000),
    (0x32800000, 0x0000),
    (0x7F800001, 0x7C01),
    (0x7F801FFF, 0x7C01),
    (0x7F802000, 0x7C01),
    (0xFF800001, 0xFC01),
    (0x7FBFFFFF, 0x7DFF),
    (0x7FC00001, 0x7E00),
    (0xFFFFFFFF, 0xFFFF),
    (0x7FE00000, 0x7F00),
    (0x7F900000, 0x7C80),
];

#[test]
fn f16_narrowing_store_and_d16_load() {
    for (x, h) in NARROW {
        let mut s = st();
        poke(&mut s, BASE, &[0x00, 0x00, 0xad, 0xde]);
        let f = buffer::BufFields {
            offen: true,
            ..Default::default()
        };
        run(
            &mut s,
            "buffer_store_format_x",
            &vsharp(13, 0x1000, X001, 3, 0),
            &f,
            vec![C::u32(0)],
            vec![C::u32(x)],
            0,
        );
        assert_eq!(
            peek(&s, BASE, 4) as u32,
            0xDEAD_0000 | h as u32,
            "store {x:#x}"
        );
        let mut s = st();
        poke(&mut s, BASE, &x.to_le_bytes());
        let got = run(
            &mut s,
            "buffer_load_format_d16_x",
            &vsharp(22, 0x1000, X001, 3, 0),
            &f,
            vec![C::u32(0)],
            vec![C::u32(0xDEADBEEF)],
            0,
        );
        assert_eq!(got[0], 0xDEAD_0000 | h as u32, "d16 load {x:#x}");
    }
}

/// test_buffer_f16_widen_hw.py (gfx1036): (half, f32) through 16_FLOAT loads.
#[test]
fn f16_widening_load() {
    let rows = [
        (0x7DDBu16, 0x7FBB6000u32),
        (0x7FE6, 0x7FFCC000),
        (0x7FBB, 0x7FF76000),
        (0xFFB2, 0xFFF64000),
        (0x7FCB, 0x7FF96000),
        (0xFF96, 0xFFF2C000),
        (0x7C01, 0x7F802000),
        (0xFC01, 0xFF802000),
        (0x3C00, 0x3F800000),
        (0xC000, 0xC0000000),
    ];
    for (h, want) in rows {
        let mut s = st();
        poke(&mut s, BASE, &h.to_le_bytes());
        let f = buffer::BufFields {
            offen: true,
            ..Default::default()
        };
        let got = run(
            &mut s,
            "buffer_load_format_x",
            &vsharp(13, 0x1000, XYZW, 3, 0),
            &f,
            vec![C::u32(0)],
            vec![C::u32(0)],
            0,
        );
        assert_eq!(got[0], want, "{h:#x}");
        let ft = buffer::BufFields {
            offen: true,
            format: Some(13),
            ..Default::default()
        };
        let got = run(
            &mut s,
            "tbuffer_load_format_x",
            &vsharp(22, 0x1000, XYZW, 3, 0),
            &ft,
            vec![C::u32(0)],
            vec![C::u32(0)],
            0,
        );
        assert_eq!(got[0], want, "tbuffer {h:#x}");
    }
}

/// test_buffer_load_format.py, D16NormalizedRoundsOnce / D16NormalizedRounding (RX 6700 gfx1031,
/// gfx1036): d16 rounds the exact quotient once; a 32_FLOAT element narrows toward zero.
#[test]
fn d16_load_rounding() {
    let rows: [(u32, u32, u32); 9] = [
        (7, 0xFFEF, 0x3BFF),
        (7, 0xFFAF, 0x3BFD),
        (8, 0x7FF7, 0x3BFF),
        (8, 0x8009, 0xBBFF),
        (7, 0xFFEE, 0x3BFF),
        (7, 0xFFFF, 0x3C00),
        (1, 0xBE, 0x39F6),
        (22, 0x3F7FF000, 0x3BFF),
        (22, 0xBF7FB000, 0xBBFD),
    ];
    for (fmt, raw, want) in rows {
        let mut s = st();
        poke(&mut s, BASE, &raw.to_le_bytes());
        let f = buffer::BufFields {
            offen: true,
            ..Default::default()
        };
        let got = run(
            &mut s,
            "buffer_load_format_d16_x",
            &vsharp(fmt, 0x1000, X001, 3, 0),
            &f,
            vec![C::u32(0)],
            vec![C::u32(0x1234_5678)],
            0,
        );
        assert_eq!(got[0], 0x1234_0000 | want, "fmt {fmt} raw {raw:#x}");
    }
    // the f32 result of the same UNORM16 code
    let mut s = st();
    poke(&mut s, BASE, &0xFFEFu16.to_le_bytes());
    let f = buffer::BufFields {
        offen: true,
        ..Default::default()
    };
    let got = run(
        &mut s,
        "buffer_load_format_x",
        &vsharp(7, 0x1000, X001, 3, 0),
        &f,
        vec![C::u32(0)],
        vec![C::u32(0)],
        0,
    );
    assert_eq!(got[0], 0x3F7F_F000);
}

/// docs/buffer_formats.md "Stores (measured)" (gfx1036 and gfx1150): examples given there.
#[test]
fn format_store_examples() {
    let f = buffer::BufFields {
        offen: true,
        ..Default::default()
    };
    let store = |fmt: u32, sel: [u32; 4], name: &'static str, data: Vec<u32>| -> u64 {
        let mut s = st();
        poke(&mut s, BASE, &[0, 0, 0xad, 0xde, 0, 0, 0xad, 0xde]);
        run(
            &mut s,
            name,
            &vsharp(fmt, 0x1000, sel, 3, 0),
            &f,
            vec![C::u32(0)],
            data.into_iter().map(C::u32).collect(),
            0,
        );
        peek(&s, BASE, 8)
    };
    // 200.0 into 8_USCALED → 255; 0.5 into 8_SSCALED → 64
    assert_eq!(
        store(3, X001, "buffer_store_format_x", vec![200f32.to_bits()]) & 0xff,
        255
    );
    assert_eq!(
        store(4, X001, "buffer_store_format_x", vec![0.5f32.to_bits()]) & 0xff,
        64
    );
    // 0.3 × 65535 is 19660.5008: the exact product rounds to 19661
    assert_eq!(
        store(7, X001, "buffer_store_format_x", vec![0.3f32.to_bits()]) & 0xffff,
        19661
    );
    // 2-bit SNORM (W of 2_10_10_10_SNORM): 0.5 → 1, −0.5 → −1
    let w = |v: f32| {
        store(
            51,
            XYZW,
            "buffer_store_format_xyzw",
            vec![0, 0, 0, v.to_bits()],
        ) >> 30
            & 3
    };
    assert_eq!(w(0.5), 1);
    assert_eq!(w(-0.5), 3);
    // 16_FLOAT: toward zero, saturating, NaN payload 1
    for (x, h) in [
        (0x3EFF_FFFFu32, 0x37FFu64),
        (65520f32.to_bits(), 0x7BFF),
        (1e30f32.to_bits(), 0x7BFF),
        (0x7F80_0001, 0x7C01),
    ] {
        assert_eq!(
            store(13, X001, "buffer_store_format_x", vec![x]) & 0xffff,
            h,
            "{x:#x}"
        );
    }
    // 8_8_UINT through XYZW takes (x, w); `_xy` gives (x, 0); through XY01 (x, y)
    assert_eq!(
        store(
            18,
            XYZW,
            "buffer_store_format_xyzw",
            vec![0x11, 0x22, 0x33, 0x44]
        ) & 0xffff,
        0x4411
    );
    assert_eq!(
        store(18, XYZW, "buffer_store_format_xy", vec![0x11, 0x22]) & 0xffff,
        0x0011
    );
    assert_eq!(
        store(
            18,
            XY01,
            "buffer_store_format_xyzw",
            vec![0x11, 0x22, 0x33, 0x44]
        ) & 0xffff,
        0x2211
    );
    // the rest of the dword is untouched
    assert_eq!(
        store(18, XY01, "buffer_store_format_xy", vec![0x11, 0x22]) >> 16 & 0xffff,
        0xdead
    );
}

/// docs/buffer_bounds.md (gfx1036 732 cases; gfx1011 witnesses): the witnesses it lists.
#[test]
fn buffer_bounds_witnesses() {
    // (oob mode, stride, num_records, offset, soffset, out of range)
    let rows = [
        (0u32, 16u32, 4u32, 13u32, 0u32, true),
        (0, 16, 4, 12, 0, false),
        (3, 0, 18, 16, 0, true),
        (3, 0, 20, 16, 0, false),
        (3, 0, 3, 0, 0, true),
        (3, 0, 18, 8, 8, true),
        (3, 0, 20, 8, 8, false),
    ];
    for (oob, stride, nr, off, soff, want) in rows {
        let mut s = st();
        poke(
            &mut s,
            BASE + (off + soff) as u64,
            &0xA000_0001u32.to_le_bytes(),
        );
        let f = buffer::BufFields {
            offen: true,
            ..Default::default()
        };
        let got = run(
            &mut s,
            "buffer_load_dword",
            &vsharp(22, nr, XYZW, oob, stride),
            &f,
            vec![C::u32(off)],
            vec![C::u32(7)],
            soff,
        );
        assert_eq!(
            got[0] == 0,
            want,
            "mode {oob} stride {stride} N {nr} off {off} soff {soff}"
        );
        if !want {
            assert_eq!(got[0], 0xA000_0001);
        }
    }
    // raw mode: index × stride moves the address but is not checked
    let mut s = st();
    poke(&mut s, BASE + 2 * 16 + 4, &0xA000_0002u32.to_le_bytes());
    let f = buffer::BufFields {
        offen: true,
        idxen: true,
        ..Default::default()
    };
    let got = run(
        &mut s,
        "buffer_load_dword",
        &vsharp(22, 8, XYZW, 3, 16),
        &f,
        vec![C::u32(2), C::u32(4)],
        vec![C::u32(7)],
        0,
    );
    assert_eq!(got[0], 0xA000_0002);
}

/// test_scalar_mem_smem.py, SmemHardwareRuleTests (RX 6800 gfx1030): s_buffer_load bounds and offsets.
#[test]
fn smem_rules() {
    // (base low bits, imm, soffset, num_records, Some(region offset read) or None for 0)
    let rows: [(u32, i32, u32, u32, Option<u64>); 14] = [
        (0, 0x10, 0, 18, None),
        (0, 0x14, 0, 21, None),
        (0, 0x10, 0, 20, Some(0x10)),
        (0, 0x13, 0, 21, Some(0x10)),
        (0, 0x11, 0, 18, None),
        (0, 0x2, 0xE, 16, Some(0xC)),
        (0, 0x4, 0x10, 20, None),
        (0, 0x3, 3, 0x1000, Some(0)),
        (0, 0x6, 2, 0x1000, Some(4)),
        (0, 0, 0x13, 21, Some(0x10)),
        (0, 0, 0x14, 21, None),
        (1, 0x3, 0, 0x1000, Some(0)),
        (3, 0x10, 0, 20, Some(0x10)),
        (3, 0x13, 0, 20, Some(0x10)),
    ];
    let mut s = st();
    for i in 0..64u64 {
        poke(
            &mut s,
            BASE + 4 * i,
            &(0xB000_0000u32 | (i as u32 * 4)).to_le_bytes(),
        );
    }
    for (lo, imm, soff, nr, want) in rows {
        let v = [
            C::u32(BASE as u32 + lo),
            C::u32(0),
            C::u32(nr),
            C::u32(0x3101_6FAC),
        ];
        let got = smem::smem(&s, "s_buffer_load_dword", &v, imm, &C::u32(soff)).unwrap();
        let w = want.map(|o| 0xB000_0000 | o as u32).unwrap_or(0);
        assert_eq!(
            got[0].v as u32, w,
            "lo {lo} imm {imm:#x} soff {soff:#x} NR {nr}"
        );
    }
    // x4 at 0xc, NR 21: data, data, 0, 0
    let v = [
        C::u32(BASE as u32),
        C::u32(0),
        C::u32(21),
        C::u32(0x3101_6FAC),
    ];
    let got = smem::smem(&s, "s_buffer_load_dwordx4", &v, 0xc, &C::u32(0)).unwrap();
    let g: Vec<u32> = got.iter().map(|c| c.v as u32).collect();
    assert_eq!(g, vec![0xB000_000C, 0xB000_0010, 0, 0]);
}
