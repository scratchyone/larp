//! Small console compute programs of GFX10 words through the SPIR-V emitter, checked by
//! structure and, where `spirv-val` is on the PATH, by the validator (Vulkan 1.3 rules).

use super::*;
use larp_shader::native::{ComputeIo, StageIo};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;
const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;

/// `s_load_dwordx4 s[sdata:+3], s[sbase:+1], 0`.
fn s_load_dwordx4(sdata: u32, sbase: u32) -> [u32; 2] {
    [0xF400_0000 | 2 << 18 | sdata << 6 | sbase >> 1, 0xFA00_0000]
}

fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

fn v(r: u32) -> u32 {
    256 + r
}

/// `buffer_load_dword` (op 0x0C) / `buffer_store_dword` (0x1C) `vdata, vaddr, s[srsrc:+3], 0 offen`.
fn mubuf(op: u32, vdata: u32, vaddr: u32, srsrc: u32) -> [u32; 2] {
    [
        0xE000_0000 | op << 18 | 1 << 12,
        0x80 << 24 | (srsrc / 4) << 16 | vdata << 8 | vaddr,
    ]
}

fn ds(op: u32, vdst: u32, addr: u32, data0: u32, offset: u32) -> [u32; 2] {
    [
        0xD800_0000 | op << 18 | offset,
        vdst << 24 | data0 << 8 | addr,
    ]
}

fn sopp(op: u32, imm: u16) -> u32 {
    0xBF80_0000 | op << 16 | u32::from(imm)
}

fn program(body: &[u32], lds_bytes: u32) -> NativeProgram {
    let mut words = body.to_vec();
    words.push(S_ENDPGM);
    // Four user SGPRs, the group id X, thread ids in v0.
    let rsrc2 = 4 << 1 | 1 << 7 | lds_bytes.div_ceil(512) << 15;
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `spirv-val`'s verdict, or `None` without the tool.
fn validate(s: &Spirv, name: &str) -> Option<Result<(), String>> {
    let path = std::env::temp_dir().join(format!("larp-spirv-{}-{name}.spv", std::process::id()));
    std::fs::write(&path, s.bytes()).ok()?;
    let out = std::process::Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&path)
        .output();
    let _ = std::fs::remove_file(&path);
    let out = out.ok()?;
    Some(if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    })
}

fn checked(body: &[u32], lds: u32, name: &str) -> Spirv {
    larp_shader::emit::set_host_max_wave(32);
    let s = compute_program(&program(body, lds)).expect("translates");
    assert_eq!(s.words[0], builder::MAGIC);
    assert_eq!(s.words[1], 0x0001_0600, "SPIR-V 1.6");
    let insts = builder::instructions(&s.words).expect("parses");
    assert!(insts.len() > 10);
    if let Some(r) = validate(&s, name) {
        r.unwrap_or_else(|e| panic!("spirv-val: {e}"));
    }
    s
}

/// `OpVariable`s of the Function storage class.
fn function_variables(s: &Spirv) -> usize {
    builder::instructions(&s.words)
        .expect("instructions")
        .iter()
        .filter(|&&(op, at)| op == builder::op::VARIABLE && s.words[at + 3] == 7)
        .count()
}

fn count(s: &Spirv, opcode: u16) -> usize {
    builder::instructions(&s.words)
        .expect("parses")
        .iter()
        .filter(|i| i.0 == opcode)
        .count()
}

/// Loads a buffer descriptor from the table at s[0:1], adds 1.0 to the lane's dword and
/// stores it back: three title-memory accesses, each one pointer cast and one load or store.
#[test]
fn buffer_round_trip_is_three_pointer_accesses() {
    let mut body = s_load_dwordx4(8, 0).to_vec();
    body.push(vop2(0x1A, 1, 0x82, 0)); // v_lshlrev_b32 v1, 2, v0
    body.extend(mubuf(0x0C, 2, 1, 8)); // buffer_load_dword v2, v1, s[8:11] offen
    body.push(vop2(0x03, 2, 0xF2, v(2))); // v_add_f32 v2, 1.0, v2
    body.extend(mubuf(0x1C, 2, 1, 8)); // buffer_store_dword v2, v1, s[8:11] offen
    let s = checked(&body, 0, "round-trip");
    assert_eq!(s.stats.direct_accesses, 3);
    assert_eq!(count(&s, builder::op::CONVERT_U_TO_PTR), 3);
    assert_eq!(s.local_size, [64, 1, 1]);
}

/// Lanes below s2 write LDS under a mask (`s_and_saveexec`, `s_cbranch_execz`), the group meets
/// at a barrier, and every lane reads a dword back, reads lane 1's copy, and stores.
#[test]
fn masked_lds_barrier_and_lane_reads() {
    let mut body = vec![
        0x7D88_0002,            // v_cmp_gt_u32 vcc_lo, s2, v0
        0xBE8C_3C00 | VCC_LO,   // s_and_saveexec_b32 s12, vcc_lo
        0,                      // s_cbranch_execz over the write (below)
        vop2(0x1A, 1, 0x82, 0), // v_lshlrev_b32 v1, 2, v0
    ];
    body.extend(ds(13, 0, 1, 0, 0)); // ds_write_b32 v1, v0
    let skip = body.len();
    body[2] = sopp(8, (skip - 3) as u16);
    body.push(0xBE80_030C | EXEC_LO << 16); // s_mov_b32 exec_lo, s12
    body.push(S_BARRIER);
    body.push(vop2(0x1A, 1, 0x82, 0)); // v_lshlrev_b32 v1, 2, v0
    body.extend(ds(54, 3, 1, 0, 4)); // ds_read_b32 v3, v1 offset:4
    body.extend([0xD760_0004, 0x0001_0303]); // v_readlane_b32 s4, v3, 1
    body.push(vop1(1, 3, 4)); // v_mov_b32 v3, s4
    body.extend(s_load_dwordx4(8, 0));
    body.extend(mubuf(0x1C, 3, 1, 8)); // buffer_store_dword v3, v1, s[8:11] offen
    let s = checked(&body, 512, "lds");
    assert_eq!(count(&s, builder::op::CONTROL_BARRIER), 1);
    assert!(s.stats.lds_accesses >= 2);
    assert!(
        s.stats.subgroup_ops >= 1,
        "v_readlane is a subgroup shuffle"
    );
}

/// A loop whose lanes leave on their own: v1 counts up to the lane's thread id.
#[test]
fn per_lane_loop() {
    let mut body = vec![
        vop1(1, 1, 0x80),                                                 // v_mov_b32 v1, 0
        0xBE8C_037E,                                                      // s_mov_b32 s12, exec_lo
        vop2(0x25, 1, 0x81, v(1) - 256), // head: v_add_nc_u32 v1, 1, v1
        0x7D88_0000 | v(0) | 1 << 9,     // v_cmp_gt_u32 vcc_lo, v0, v1
        0x8000_0000 | 0x0E << 23 | EXEC_LO << 16 | VCC_LO << 8 | EXEC_LO, // s_and_b32 exec_lo, exec_lo, vcc_lo
        sopp(9, (-4i16) as u16),                                          // s_cbranch_execnz head
        0xBE80_030C | EXEC_LO << 16,                                      // s_mov_b32 exec_lo, s12
    ];
    body.extend(s_load_dwordx4(8, 0));
    body.push(vop2(0x1A, 2, 0x82, 0)); // v_lshlrev_b32 v2, 2, v0
    body.extend(mubuf(0x1C, 1, 2, 8)); // buffer_store_dword v1, v2, s[8:11] offen
    let s = checked(&body, 0, "loop");
    assert_eq!(s.stats.loops, 1);
    assert_eq!(count(&s, builder::op::LOOP_MERGE), 1);
    // Values crossing blocks are SSA values: phis, no function variables.
    assert!(count(&s, builder::op::PHI) > 0);
    assert_eq!(function_variables(&s), 0);
}

/// What it does not cover is refused with its reason.
#[test]
fn refuses_wave64() {
    let mut p = program(&[vop1(1, 1, 0x80)], 0);
    p.wave64 = true;
    let e = compute_program(&p).unwrap_err();
    assert!(
        matches!(
            e,
            ShaderError::Unsupported {
                what: "a wave64 program",
                ..
            }
        ),
        "{e:?}"
    );
}

/// The emitter is no part of the DXIL translator or of its kept translations' key.
#[test]
fn not_part_of_the_dxil_translator() {
    let lists = [
        larp_shader::sources(),
        larp_shader::scoped_sources(),
        larp_shader::aux_sources(),
    ];
    for s in [
        include_str!("lib.rs"),
        include_str!("compute.rs"),
        include_str!("inst.rs"),
        include_str!("builder.rs"),
        include_str!("typed.rs"),
        include_str!("image.rs"),
        include_str!("opt.rs"),
    ] {
        assert!(lists.iter().all(|l| !l.contains(&s)));
    }
}
