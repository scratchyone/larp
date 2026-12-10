//! The i=1544 shape, synthetic (no game data): an SDWA `dst_sel:WORD_1` `v_cvt_u32_f32` of a
//! med3-clamped value, merged into a dword with `v_and_or_b32` and stored. The lifted candidate
//! (lift + T2 + emitter + midir, `check::LiftEmit`) must store what the reference stores on
//! every differential seed. The compute container carries one root table with a UAV (s0).

use larp_decomp::check::{LiftEmit, Policy, Verdict, translate_measured_with};

const S_ENDPGM: u32 = 0xBF81_0000;

fn container(code: &[u32], vgprs: u16, rsrc2: u32, threads: [u32; 3], wave32: bool) -> Vec<u8> {
    fn word(bytes: &mut [u8], at: usize, value: u32) {
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn qword(bytes: &mut [u8], at: usize, value: u64) {
        bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    const COMPUTE_RECORD: usize = 0x68;
    const STAGE_DATA: usize = COMPUTE_RECORD + 0x54;
    const ROOT_LAYOUT: usize = STAGE_DATA + 0x34;
    const USED: usize = ROOT_LAYOUT + 20;
    const CODE: usize = USED + 20;
    let mut payload = vec![0; CODE];
    qword(&mut payload, 0, 6);
    for slot in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
        qword(&mut payload, slot, 0xDEAD_BEEF_DEAD_BEEF);
    }
    qword(&mut payload, 0x60, COMPUTE_RECORD as u64);
    qword(&mut payload, COMPUTE_RECORD, CODE as u64);
    qword(&mut payload, COMPUTE_RECORD + 8, (code.len() * 4) as u64);
    word(&mut payload, COMPUTE_RECORD + 0x14, u32::from(wave32) << 5);
    qword(&mut payload, COMPUTE_RECORD + 0x28, ROOT_LAYOUT as u64);
    word(&mut payload, COMPUTE_RECORD + 0x38, 1);
    word(&mut payload, COMPUTE_RECORD + 0x50, u32::from(vgprs));
    word(&mut payload, STAGE_DATA + 0x24, rsrc2);
    for (axis, size) in threads.into_iter().enumerate() {
        word(&mut payload, STAGE_DATA + 0x28 + 4 * axis, size);
    }
    // one root table in s0 holding a UAV at its start
    word(&mut payload, COMPUTE_RECORD + 0x3c, 1);
    qword(&mut payload, COMPUTE_RECORD + 0x30, USED as u64);
    word(&mut payload, ROOT_LAYOUT, 3);
    word(&mut payload, ROOT_LAYOUT + 8, 1);
    payload[USED] = 3;
    payload[USED + 1] = 3;
    payload[USED + 16] = 4;
    payload.extend(code.iter().flat_map(|w| w.to_le_bytes()));
    let mut fssm = b"FSSM".to_vec();
    fssm.extend(0x101_u32.to_le_bytes());
    fssm.extend((payload.len() as u64).to_le_bytes());
    fssm.extend(payload);
    let mut compressed = vec![0; zlib_rs::compress_bound(fssm.len())];
    let (packed, status) = zlib_rs::compress_slice(&mut compressed, &fssm, Default::default());
    assert_eq!(status, zlib_rs::ReturnCode::Ok);
    const DXIL_PART: usize = 36;
    const PART_DATA: usize = DXIL_PART + 8;
    const XDAT: usize = PART_DATA + 24;
    const NATIVE_BLOB: usize = XDAT + 24;
    let mut c = vec![0; NATIVE_BLOB];
    c[..4].copy_from_slice(b"DXBC");
    word(&mut c, 20, 1);
    word(&mut c, 28, 1);
    word(&mut c, 32, DXIL_PART as u32);
    c[DXIL_PART..DXIL_PART + 4].copy_from_slice(b"DXIL");
    word(&mut c, PART_DATA, 0x50066);
    c[PART_DATA + 8..PART_DATA + 12].copy_from_slice(b"DXIL");
    word(&mut c, PART_DATA + 12, 0x106);
    c[XDAT..XDAT + 4].copy_from_slice(b"XDAT");
    word(&mut c, XDAT + 4, 1);
    word(&mut c, XDAT + 8, 0x24);
    word(&mut c, XDAT + 12, 0x0d);
    word(&mut c, XDAT + 16, (NATIVE_BLOB - PART_DATA) as u32);
    word(&mut c, XDAT + 20, (24 + packed.len()) as u32);
    c.extend(b"XBCH");
    c.extend(3_u32.to_le_bytes());
    c.extend((packed.len() as u64).to_le_bytes());
    c.extend((fssm.len() as u64).to_le_bytes());
    c.extend_from_slice(packed);
    let size = c.len().next_multiple_of(4);
    c.resize(size, 0);
    word(&mut c, 24, size as u32);
    word(&mut c, DXIL_PART + 4, (size - PART_DATA) as u32);
    word(&mut c, PART_DATA + 4, ((size - PART_DATA) / 4) as u32);
    c
}

/// `v_cvt_u32_f32_sdwa vdst, vsrc dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:DWORD`.
const fn cvt_u32_word1(dst: u32, src: u32) -> [u32; 2] {
    [0x7E00_0EF9 | dst << 17, 0x0006_0500 | src]
}

/// `v_and_or_b32 vdst, vlo, 0xffff, vhi`.
const fn and_or_ffff(dst: u32, lo: u32, hi: u32) -> [u32; 3] {
    [
        0xD771_0000 | dst,
        (0x100 + hi) << 18 | 0xFF << 9 | (0x100 + lo),
        0xFFFF,
    ]
}

/// s_mov_b32 s4, s0; s_mov_b32 s5, 0; s_load_dwordx4 s[8:11], s[4:5], 0x0; s_waitcnt lgkmcnt(0)
/// v_add_nc_u32 v1, 1, v0; v_cvt_f32_u32 v1, v1; v_rcp_f32 v2, v1
/// v_sub_f32 v3, 60000.0, v1; v_mul_legacy_f32 v2, v2, v3; v_med3_f32 v2, v2, 0, 65535.0
/// (v2 in [~936, 59999]), then `tail`, then buffer_store_dwordx2 v[4:5], v0, s[8:11], 0 offen.
fn word1_program(tail: &[u32]) -> Vec<u32> {
    let mut w = vec![
        0xBE84_0300,
        0xBE85_0380,
        0xF408_0202,
        0xFA00_0000,
        0xBF8C_C07F,
        0x4A02_0081,
        0x7E02_0D01,
        0x7E04_5501,
        0x0806_02FF,
        0x476A_6000,
        0x0E04_0702,
        0xD557_0002,
        0x03FD_0102,
        0x477F_FF00,
    ];
    w.extend_from_slice(tail);
    w.extend_from_slice(&[0xE074_1000, 0x8002_0400, S_ENDPGM]);
    w
}

fn check(name: &str, tail: &[u32]) {
    for wave32 in [true, false] {
        check_in(name, tail, wave32);
    }
}

fn check_in(name: &str, tail: &[u32], wave32: bool) {
    let c = container(&word1_program(tail), 8, 1 << 1, [64, 1, 1], wave32);
    let policy = Policy {
        plan: larp_shader::emit::bitcode::check_bridge::Plan {
            seeds: 32,
            ..Default::default()
        },
        ..Policy::default()
    };
    let m = translate_measured_with(&c, &mut LiftEmit, &policy);
    eprintln!(
        "{name} wave32={wave32}: {:?}\n  rules {:?}",
        m.verdict, m.rules
    );
    assert!(
        m.reference.is_ok(),
        "{name}: reference {:?}",
        m.reference.err()
    );
    assert!(
        !matches!(m.verdict, Verdict::Failed(_) | Verdict::Fallback(_)),
        "{name}: {:?}",
        m.verdict
    );
}

fn cat(parts: &[&[u32]]) -> Vec<u32> {
    parts.concat()
}

/// The i=1544 shape: the cvt's result is the high half of a dword merged with v_and_or_b32.
#[test]
fn sdwa_word1_cvt_keeps_its_high_half() {
    let mut fails = Vec::new();
    let variants: Vec<(&str, Vec<u32>)> = vec![
        ("plain", cat(&[&cvt_u32_word1(4, 2), &and_or_ffff(5, 1, 4)])),
        (
            "in place",
            cat(&[&cvt_u32_word1(2, 2), &and_or_ffff(5, 1, 2), &[0x7E08_0302]]),
        ),
        (
            "and_or over hi",
            cat(&[&cvt_u32_word1(5, 2), &and_or_ffff(5, 1, 5), &[0x7E08_0302]]),
        ),
        (
            "in a uniform loop",
            cat(&[
                &[0xBE86_0380],
                &cvt_u32_word1(4, 2),
                &[0x0604_04F2, 0x8006_8106, 0xBF0A_8306, 0xBF85_FFFA],
                &and_or_ffff(5, 1, 4),
            ]),
        ),
        (
            "lo the plain cvt of the same value",
            cat(&[&[0x7E0C_0F02], &cvt_u32_word1(4, 2), &and_or_ffff(5, 6, 4)]),
        ),
        (
            "lo the plain cvt after",
            cat(&[&cvt_u32_word1(4, 2), &[0x7E0C_0F02], &and_or_ffff(5, 6, 4)]),
        ),
        (
            "and_or over lo",
            cat(&[&[0x7E0A_0301], &cvt_u32_word1(4, 2), &and_or_ffff(5, 5, 4)]),
        ),
    ];
    for (name, tail) in &variants {
        if std::panic::catch_unwind(|| check(name, tail)).is_err() {
            fails.push(*name);
        }
    }
    assert!(fails.is_empty(), "{fails:?}");
}
