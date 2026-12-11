//! The translator epoch (`larp_shader::epoch`): the lint that a change to
//! the translator's sources comes with a recorded census or an epoch bump,
//! and the cases in which a kept translation is keyed by the sources, as
//! before epochs.

use larp_shader::epoch::{
    Covered, EpochInputs, EpochState, PROOF, Profile, ProofRow, TRANSLATOR_EPOCH, epoch_build, epoch_state, hex,
    proof_rows, source_digest,
};

const CACHE_SOURCE: &str = include_str!("../../larp-gpu/src/shader_cache.rs");

/// The lint: this translator's sources (and the shader cache's) are those
/// of a recorded census of this epoch. A change to them without one (or
/// with one of another epoch: a forgotten bump) fails here until
/// `census-gate` records it; a change of what translations make fails the
/// census itself, which then asks for a bump.
#[test]
fn epoch_proof_covers_this_source() {
    let rows = proof_rows(PROOF).unwrap();
    let source = source_digest(CACHE_SOURCE);
    assert!(
        rows.iter().any(|r| r.epoch == TRANSLATOR_EPOCH && r.source == source),
        "no recorded census of epoch {TRANSLATOR_EPOCH} for source digest {}: run census-gate on this commit \
         (it records a row, or tells you to bump TRANSLATOR_EPOCH)",
        hex(&source)
    );
}

/// Every row is well formed, of an epoch no later than this one, and the
/// rows of one epoch, source and profile agree on the corpus.
#[test]
fn proof_rows_are_well_formed() {
    let rows = proof_rows(PROOF).unwrap();
    for r in &rows {
        assert!(r.epoch <= TRANSLATOR_EPOCH, "a row of a later epoch: {r:?}");
    }
    assert!(proof_rows("row 1 00 11 22 33 44").is_err());
    assert!(proof_rows("# only a comment\n\n").unwrap().is_empty());
}

/// The source digest is the stream the shader cache's key hashed before
/// epochs (`shader_cache::build`'s first part).
#[test]
fn source_digest_is_the_length_prefixed_stream() {
    let mut h = blake3::Hasher::new();
    for s in larp_shader::sources().iter().copied().chain([CACHE_SOURCE]) {
        h.update(&(s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    }
    assert_eq!(source_digest(CACHE_SOURCE), *h.finalize().as_bytes());
    assert_ne!(source_digest(CACHE_SOURCE), source_digest("another cache source"));
}

const SOURCE: [u8; 32] = [1; 32];
const CORPUS: [u8; 32] = [2; 32];
const PROGRAM: &[u8] = b"a program of the corpus";
const UNSEEN: &[u8] = b"a program the census never saw";

fn profile() -> [u8; 32] {
    Profile {
        loop_limit: 10_000,
        view_heap_limit: 999_999,
        view_title_limit: 606_783,
        wave32: true,
        float_bits: 0,
        hw_f16_rtz: true,
        native16: true,
        nvidia: true,
        shader_opt: 127,
    }
    .digest()
}

fn row(epoch: u32, source: [u8; 32]) -> ProofRow {
    ProofRow { epoch, source, corpus: CORPUS, profile: profile(), baseline: [3; 32] }
}

fn covered() -> Covered {
    Covered::new(CORPUS, vec![larp_shader::epoch::container_id(PROGRAM), 7, 1])
}

/// The build key `container` gets with `rows` and the rest as a proven
/// process has them, but for what `change` changes.
fn key_with(rows: &[ProofRow], change: impl FnOnce(&mut EpochInputs), container: &[u8]) -> ([u8; 32], EpochState) {
    let covered = covered();
    key_covered(rows, Some(&covered), change, container)
}

fn key_covered<'a>(
    rows: &'a [ProofRow],
    covered: Option<&'a Covered>,
    change: impl FnOnce(&mut EpochInputs<'a>),
    container: &[u8],
) -> ([u8; 32], EpochState) {
    let mut i = EpochInputs {
        rows,
        epoch: 1,
        source: SOURCE,
        profile: profile(),
        switches_unset: true,
        diagnostics: false,
        covered,
        cache_source: "the shader cache",
    };
    change(&mut i);
    let state = epoch_state(&i);
    let source_build = [9; 32];
    (*epoch_build(&state, i.covered, &source_build, container), state)
}

const BY_SOURCE: [u8; 32] = [9; 32];

#[test]
fn a_proven_source_keys_a_covered_program_by_the_epoch() {
    let rows = [row(1, SOURCE), row(1, [5; 32])];
    let (a, state) = key_with(&rows, |_| {}, PROGRAM);
    assert!(matches!(state, EpochState::Proven(_)));
    assert_ne!(a, BY_SOURCE);
    // Another proven source of the same epoch keeps the key: the point.
    let (b, _) = key_with(&rows, |i| i.source = [5; 32], PROGRAM);
    assert_eq!(a, b);
    // A bump, proven too, changes it.
    let bumped = [row(2, [6; 32])];
    let (c, _) = key_with(&bumped, |i| {
        i.epoch = 2;
        i.source = [6; 32]
    }, PROGRAM);
    assert_ne!(a, c);
    // So does another shader cache (the entries' encoding).
    let (d, _) = key_with(&rows, |i| i.cache_source = "another shader cache", PROGRAM);
    assert_ne!(a, d);
}

#[test]
fn a_forgotten_bump_keys_by_the_sources() {
    // Sources changed, census never run: only the old source's row.
    let rows = [row(1, [5; 32])];
    let (k, state) = key_with(&rows, |_| {}, PROGRAM);
    assert_eq!((k, state), (BY_SOURCE, EpochState::Unproven));
}

#[test]
fn a_census_of_another_epoch_does_not_prove_this_one() {
    let rows = [row(2, SOURCE)];
    let (k, state) = key_with(&rows, |_| {}, PROGRAM);
    assert_eq!((k, state), (BY_SOURCE, EpochState::Unproven));
}

#[test]
fn an_unseen_container_keys_by_the_sources() {
    let rows = [row(1, SOURCE)];
    let (k, state) = key_with(&rows, |_| {}, UNSEEN);
    assert!(matches!(state, EpochState::Proven(_)));
    assert_eq!(k, BY_SOURCE);
}

#[test]
fn a_switch_set_keys_by_the_sources() {
    let rows = [row(1, SOURCE)];
    let (k, state) = key_with(&rows, |i| i.switches_unset = false, PROGRAM);
    assert_eq!((k, state), (BY_SOURCE, EpochState::SwitchSet));
}

#[test]
fn a_diagnostics_build_keys_by_the_sources() {
    let rows = [row(1, SOURCE)];
    let (k, state) = key_with(&rows, |i| i.diagnostics = true, PROGRAM);
    assert_eq!((k, state), (BY_SOURCE, EpochState::Diagnostics));
}

#[test]
fn another_host_profile_keys_by_the_sources() {
    let rows = [row(1, SOURCE)];
    let (k, state) = key_with(&rows, |i| i.profile = [4; 32], PROGRAM);
    assert_eq!((k, state), (BY_SOURCE, EpochState::OtherProfile));
}

#[test]
fn covered_programs_of_another_corpus_or_none_key_by_the_sources() {
    let rows = [row(1, SOURCE)];
    let (k, state) = key_covered(&rows, None, |_| {}, PROGRAM);
    assert_eq!((k, state), (BY_SOURCE, EpochState::NoCovered));
    let other = Covered::new([8; 32], vec![larp_shader::epoch::container_id(PROGRAM)]);
    let covered = covered();
    let (k, state) = key_covered(&rows, Some(&other), |_| {}, PROGRAM);
    assert_eq!((k, state), (BY_SOURCE, EpochState::NoCovered));
    assert!(covered.contains(PROGRAM) && !covered.contains(UNSEEN));
}

#[test]
fn covered_programs_round_trip_and_reject_damage() {
    let c = covered();
    let bytes = c.to_bytes();
    assert_eq!(Covered::parse(&bytes), Some(c));
    assert_eq!(Covered::parse(&bytes[..bytes.len() - 1]), None);
    let mut unsorted = bytes.clone();
    let n = unsorted.len();
    unsorted[n - 8..].copy_from_slice(&0u64.to_le_bytes());
    assert_eq!(Covered::parse(&unsorted), None);
    assert_eq!(Covered::parse(b"LCOV0"), None);
}

#[test]
fn every_profile_setting_changes_the_profile() {
    let base = Profile {
        loop_limit: 1,
        view_heap_limit: 2,
        view_title_limit: 3,
        wave32: false,
        float_bits: 4,
        hw_f16_rtz: false,
        native16: false,
        nvidia: false,
        shader_opt: 5,
    };
    let changes: [fn(&mut Profile); 9] = [
        |p| p.loop_limit += 1,
        |p| p.view_heap_limit += 1,
        |p| p.view_title_limit += 1,
        |p| p.wave32 = true,
        |p| p.float_bits += 1,
        |p| p.hw_f16_rtz = true,
        |p| p.native16 = true,
        |p| p.nvidia = true,
        |p| p.shader_opt += 1,
    ];
    for change in changes {
        let mut p = base;
        change(&mut p);
        assert_ne!(p.digest(), base.digest(), "{p:?}");
    }
}
