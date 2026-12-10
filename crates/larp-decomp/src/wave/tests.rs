//! Synthetic GFX10 wave64 programs, one per class (hand-written, assembled with LLVM's
//! AMDGPU assembler for gfx1010 wave64; the encodings are inlined so the tests need no
//! assembler). Each stores `v1` through `s[8:11]` at `v0`.

use larp_shader::ir;
use larp_shader::structure;

use super::{Class, Info, Obligation, Verdict, plan, profile};

pub(super) const INDEPENDENT: &[u32] = &[
    0x4A020100, 0xE0701000, 0x80020100, 0xBF810000,
];
pub(super) const HALF_LOCAL: &[u32] = &[
    0x4A0200FA, 0xFF011100, 0xE0701000, 0x80020100, 0xBF810000,
];
pub(super) const ANY_GUARDED: &[u32] = &[
    0x7D880085, 0x87827E6A, 0xBF840005, 0xBE80246A, 0x7E020287, 0xE0701000, 0x80020100, 0x88FE007E, 0xBF810000,
];
pub(super) const ANY_UNGUARDED: &[u32] = &[
    0x7D880085, 0x87827E6A, 0xBF840003, 0x7E020287, 0xE0701000, 0x80020100, 0xBF810000,
];
pub(super) const COUNT_STORE: &[u32] = &[
    0xBE84107E, 0x7E020204, 0xE0701000, 0x80020100, 0xBF810000,
];
pub(super) const COUNT_ATOMIC: &[u32] = &[
    0xBE84107E, 0x7E020204, 0xE0C81000, 0x80020100, 0xBF810000,
];
pub(super) const READLANE: &[u32] = &[
    0xD7600004, 0x00015100, 0x7E020204, 0xE0701000, 0x80020100, 0xBF810000,
];
pub(super) const MBCNT: &[u32] = &[
    0xD7650001, 0x000100C1, 0xD7660001, 0x000202C1, 0xE0701000, 0x80020100, 0xBF810000,
];
pub(super) const PERMUTE: &[u32] = &[
    0xDAC80000, 0x01000000, 0xBF8CC07F, 0xE0701000, 0x80020100, 0xBF810000,
];
pub(super) const LDS: &[u32] = &[
    0xD8340000, 0x00000000, 0xD8D80004, 0x01000000, 0xBF8CC07F, 0xE0701000, 0x80020100, 0xBF810000,
];
pub(super) const SECTION: &[u32] = &[
    0xBE8025C1, 0x4A0000FA, 0xFF011100, 0xD7600004, 0x00017F00, 0xBEFE0400, 0x7E020204, 0xE0701000, 0x80020100, 0xBF810000,
];

fn run(words: &[u32], info: Info) -> (Class, Verdict) {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, true, 8).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let prof = profile(&p, &st, info);
    let v = plan(&p, &st, info, &prof);
    (prof.class(), v)
}

const ONE: Info = Info { group: 64, lds_bytes: 0, threads: [64, 1, 1] };

#[test]
fn independent() {
    assert_eq!(run(INDEPENDENT, ONE), (Class::Independent, Verdict::Plain32));
}

#[test]
fn half_local() {
    let (c, v) = run(HALF_LOCAL, ONE);
    assert_eq!(c, Class::HalfLocal);
    assert_eq!(v, Verdict::Wave32(vec![Obligation::LaneMap, Obligation::HalfLocal { reads: 1 }]));
}

/// `if (WaveActiveAnyTrue(x)) { if (x) store }`: a per-half branch, obligation discharged.
#[test]
fn any_guarded() {
    let (c, v) = run(ANY_GUARDED, ONE);
    assert_eq!(c, Class::BallotBranch);
    let Verdict::Wave32(o) = v else { panic!("{v:?}") };
    assert!(o.iter().any(|o| matches!(o, Obligation::HalfBranch { discharged: true, .. })), "{o:?}");
}

/// `if (WaveActiveAnyTrue(x)) store` in every active lane: a half with no `x` lane would skip
/// a store the console makes. Refused.
#[test]
fn any_unguarded() {
    let (c, v) = run(ANY_UNGUARDED, ONE);
    assert_eq!(c, Class::BallotBranch);
    assert!(matches!(v, Verdict::Refused(..)), "{v:?}");
}

#[test]
fn count_store() {
    let (c, v) = run(COUNT_STORE, ONE);
    assert_eq!(c, Class::Reduction);
    assert!(matches!(v, Verdict::Refused(..)), "{v:?}");
}

#[test]
fn count_atomic() {
    let (c, v) = run(COUNT_ATOMIC, ONE);
    assert_eq!(c, Class::Reduction);
    let Verdict::Wave32(o) = v else { panic!("{v:?}") };
    assert!(o.iter().any(|o| matches!(o, Obligation::HalfAtomic { .. })), "{o:?}");
}

#[test]
fn readlane() {
    let (c, v) = run(READLANE, ONE);
    assert_eq!(c, Class::LaneRead);
    assert!(matches!(v, Verdict::Refused(..)));
}

#[test]
fn mbcnt() {
    let (c, v) = run(MBCNT, ONE);
    assert_eq!(c, Class::Reduction);
    assert!(matches!(v, Verdict::Refused(..)));
}

#[test]
fn permute() {
    let (c, v) = run(PERMUTE, ONE);
    assert_eq!(c, Class::Permute);
    assert!(matches!(v, Verdict::Refused(..)));
}

/// LDS in a group of two console waves: the halves share LDS without a barrier.
#[test]
fn lds() {
    let (c, v) = run(LDS, Info { group: 128, lds_bytes: 512, threads: [128, 1, 1] });
    assert_eq!(c, Class::LdsExchange);
    assert!(matches!(v, Verdict::Refused(..)));
}

/// A whole-wave section (reduction by DPP + readlane 63) stored: refused (needs a combine).
#[test]
fn section() {
    let (c, v) = run(SECTION, ONE);
    assert_eq!(c, Class::Reduction);
    assert!(matches!(v, Verdict::Refused(..)), "{v:?}");
}


/// Today's lowering under `LARP_OPT_WAVE_NUMBER` (larp-shader `lower::wave_base`): a
/// half-local wave64 program in a group of 128 (four host waves of 32) numbers its host waves
/// without the entry barrier. The classifier and the plan agree that it needs a lane map and
/// nothing else; the translation with the option differs from the one without and both are
/// 32-lane. (Barrier counts are checked on DXIL with `dxc -dumpbin` in the corpus census.)
#[test]
fn wave_number_without_barrier() {
    use larp_shader::native::{ComputeIo, NativeProgram, StageIo};
    use larp_shader::{HwStage, ResourceType, RootParam, RootType, UsedResource};
    // s_mov s5, 0; s_load_dwordx4 s[8:11], s[4:5]; v1..v4 = s0..s3;
    // v_add_nc_u32_dpp v1, v0, v0 row_shr:1; buffer_store_dword v1, v0, s[8:11] offen
    const CODE: &[u32] = &[
        0xBE850380, 0xF4080202, 0xFA000000, 0x7E020200, 0x7E040201, 0x7E060202, 0x7E080203, 0x4A0200FA, 0xFF011100,
        0xBF8CC07F, 0xE0701000, 0x80020100, 0xBF810000,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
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
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [128, 1, 1] }),
        code: CODE.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, true, 8).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let prof = profile(&p, &st, Info { group: 128, lds_bytes: 0, threads: [128, 1, 1] });
    assert_eq!(prof.class(), Class::HalfLocal);
    let res = larp_shader::resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = larp_shader::io::raise(&p, &native).expect("io");
    let c = larp_shader::Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };
    larp_shader::emit::set_host_max_wave(32);
    use larp_shader::emit::bitcode::opt::{ALL, WAVE_NUMBER};
    let plain = larp_shader::emit::with_shader_opt(ALL, || larp_shader::emit::emit(&c, &native, &p, &st, &io, &res)).expect("emit");
    let numbered =
        larp_shader::emit::with_shader_opt(ALL | WAVE_NUMBER, || larp_shader::emit::emit(&c, &native, &p, &st, &io, &res)).expect("emit");
    assert_ne!(plain.dxil, numbered.dxil);
    if let Ok(dir) = std::env::var("WAVE_NUMBER_DXIL") {
        std::fs::write(format!("{dir}/plain.dxil"), &plain.dxil).unwrap();
        std::fs::write(format!("{dir}/numbered.dxil"), &numbered.dxil).unwrap();
    }
}

/// Each thread writes and reads LDS at `4 * tid`: no byte is shared, so LDS carries nothing
/// between the halves even in a group of two console waves.
#[test]
fn lds_private() {
    const LDS_PRIVATE: &[u32] = &[
        0x34020082, 0xD8340000, 0x00000001, 0xD8D80000, 0x02000001, 0xBF8CC07F, 0xE0701000, 0x80020200, 0xBF810000,
    ];
    let info = Info { group: 128, lds_bytes: 512, threads: [128, 1, 1] };
    let (c, v) = run(LDS_PRIVATE, info);
    assert_eq!(c, Class::Independent);
    assert_eq!(v, Verdict::Plain32);
}

/// Each thread reads its neighbour's dword (`4 * tid + 4`): lanes 31 and 32 share a byte.
#[test]
fn lds_neighbour_is_shared() {
    const LDS_NEIGHBOUR: &[u32] = &[
        0x34020082, 0xD8340000, 0x00000001, 0xD8D80004, 0x02000001, 0xBF8CC07F, 0xE0701000, 0x80020200, 0xBF810000,
    ];
    let (c, v) = run(LDS_NEIGHBOUR, Info { group: 128, lds_bytes: 512, threads: [128, 1, 1] });
    assert_eq!(c, Class::LdsExchange);
    assert!(matches!(v, Verdict::Refused(..)));
    let code: Vec<u8> = LDS_NEIGHBOUR.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, true, 8).expect("ir::build");
    assert!(!super::lds::private(&p, [128, 1, 1]));
}

/// The neighbour read with a console barrier between the write and the read: the barrier
/// orders the halves on the host too, so LDS passes nothing between them within an epoch.
#[test]
fn lds_neighbour_after_barrier_is_private() {
    const LDS_BARRIER: &[u32] = &[
        0x34020082, 0xD8340000, 0x00000001, 0xBF8CC07F, 0xBF8A0000, 0xD8D80004, 0x02000001, 0xBF8CC07F, 0xE0701000,
        0x80020200, 0xBF810000,
    ];
    let (c, v) = run(LDS_BARRIER, Info { group: 128, lds_bytes: 512, threads: [128, 1, 1] });
    assert_eq!(c, Class::Independent);
    assert_eq!(v, Verdict::Plain32);
}
