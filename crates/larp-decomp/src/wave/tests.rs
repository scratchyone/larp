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

const ONE: Info = Info { group: 64, lds_bytes: 0 };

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
    let (c, v) = run(LDS, Info { group: 128, lds_bytes: 512 });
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

