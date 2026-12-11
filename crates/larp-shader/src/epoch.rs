//! Translator epochs: what lets a kept translation outlive a change to the
//! translator's sources that does not change what it makes.
//!
//! A kept translation is keyed by the translator that made it. By default
//! that is the digest of the translator's sources ([`source_digest`]), so
//! any edit to them translates every program again. [`epoch_build`] keys by
//! [`TRANSLATOR_EPOCH`] instead, but only where a recorded corpus census
//! ([`PROOF`], `census/proof.txt`, made by the `census_gate` example) has
//! shown that this exact source digest translates every program of the
//! corpus as the epoch's first census did, under this exact host profile,
//! and only for programs of that corpus ([`Covered`]). In every other case
//! the key is the source digest as before: a stale translation is never
//! served for a change the census did not see.
//!
//! Change what a translation makes: bump [`TRANSLATOR_EPOCH`] (the census
//! of the new epoch starts its baseline). Change nothing it makes: run the
//! census, which refuses to record a row when any translation it saw before
//! differs.

/// The translator's epoch: bumped whenever what it makes is meant to change.
pub const TRANSLATOR_EPOCH: u32 = 1;

/// The recorded censuses, one row per line (see [`ProofRow`]).
pub const PROOF: &str = include_str!("../census/proof.txt");

/// The settings a translation runs with, as the shader cache's key takes
/// them in (`larp-gpu` `shader_cache::build`), but the switches: an epoch
/// key is used only with every switch unset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Profile {
    pub loop_limit: u32,
    pub view_heap_limit: u32,
    pub view_title_limit: u32,
    pub wave32: bool,
    pub float_bits: u32,
    pub hw_f16_rtz: bool,
    pub native16: bool,
    pub nvidia: bool,
    pub shader_opt: u32,
}

impl Profile {
    /// This process's settings (the view limits as last set: the host
    /// probes them first).
    pub fn current() -> Profile {
        use crate::emit;
        Profile {
            loop_limit: emit::loop_limit(),
            view_heap_limit: emit::view_heap_limit(),
            view_title_limit: emit::view_title_limit(),
            wave32: emit::host_uses_wave32(),
            float_bits: emit::host_float_bits(),
            hw_f16_rtz: emit::host_uses_hw_f16_rtz(),
            native16: emit::host_native16(),
            nvidia: emit::host_nvidia(),
            shader_opt: emit::shader_opt(),
        }
    }

    pub fn digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"larp translation profile 1\0");
        for v in [self.loop_limit, self.view_heap_limit, self.view_title_limit, self.float_bits, self.shader_opt] {
            h.update(&v.to_le_bytes());
        }
        h.update(&[u8::from(self.wave32), u8::from(self.hw_f16_rtz), u8::from(self.native16), u8::from(self.nvidia)]);
        *h.finalize().as_bytes()
    }
}

/// The digest of the translator's sources: each of [`crate::sources`] and
/// then `cache_source` (the shader cache's own source, which encodes the
/// entries), length-prefixed, as the shader cache's key hashes them first.
pub fn source_digest(cache_source: &str) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for s in crate::sources().iter().copied().chain([cache_source]) {
        h.update(&(s.len() as u64).to_le_bytes());
        h.update(s.as_bytes());
    }
    *h.finalize().as_bytes()
}

/// A census recorded in [`PROOF`]: `row <epoch> <source> <corpus> <profile>
/// <baseline>`, digests in hex. The census of `corpus` (its SHA-256) by the
/// translator of digest `source` under the profile of digest `profile`
/// translated every program as the epoch's baseline (digest `baseline`,
/// after this census) had it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProofRow {
    pub epoch: u32,
    pub source: [u8; 32],
    pub corpus: [u8; 32],
    pub profile: [u8; 32],
    pub baseline: [u8; 32],
}

/// The rows of a proof file; blank lines and lines from `#` are skipped.
pub fn proof_rows(text: &str) -> Result<Vec<ProofRow>, String> {
    let mut rows = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let bad = || format!("proof line {}: `{line}`", n + 1);
        if f.len() != 6 || f[0] != "row" {
            return Err(bad());
        }
        rows.push(ProofRow {
            epoch: f[1].parse().map_err(|_| bad())?,
            source: hex32(f[2]).ok_or_else(bad)?,
            corpus: hex32(f[3]).ok_or_else(bad)?,
            profile: hex32(f[4]).ok_or_else(bad)?,
            baseline: hex32(f[5]).ok_or_else(bad)?,
        });
    }
    Ok(rows)
}

pub fn hex32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 {
        return None;
    }
    let mut out = [0; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The programs a census covered: the id ([`container_id`]) of each
/// container of the corpus of SHA-256 `corpus`. Kept beside the engine, not
/// in the sources: `LCOV1`, the corpus's SHA-256, a little-endian `u32`
/// count, then the ids, sorted, little-endian `u64`s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Covered {
    pub corpus: [u8; 32],
    ids: Vec<u64>,
}

const COVERED_MAGIC: &[u8; 5] = b"LCOV1";

impl Covered {
    pub fn new(corpus: [u8; 32], mut ids: Vec<u64>) -> Covered {
        ids.sort_unstable();
        ids.dedup();
        Covered { corpus, ids }
    }

    pub fn parse(bytes: &[u8]) -> Option<Covered> {
        let rest = bytes.strip_prefix(COVERED_MAGIC)?;
        let corpus: [u8; 32] = rest.get(..32)?.try_into().ok()?;
        let n = u32::from_le_bytes(rest.get(32..36)?.try_into().ok()?) as usize;
        let body = rest.get(36..)?;
        if body.len() != n.checked_mul(8)? {
            return None;
        }
        let ids: Vec<u64> = body.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        ids.windows(2).all(|w| w[0] < w[1]).then_some(Covered { corpus, ids })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = COVERED_MAGIC.to_vec();
        out.extend_from_slice(&self.corpus);
        out.extend_from_slice(&(self.ids.len() as u32).to_le_bytes());
        for id in &self.ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn contains(&self, container: &[u8]) -> bool {
        self.ids.binary_search(&container_id(container)).is_ok()
    }
}

/// A container's id in [`Covered`]: the first 8 bytes of its BLAKE3.
pub fn container_id(container: &[u8]) -> u64 {
    u64::from_le_bytes(blake3::hash(container).as_bytes()[..8].try_into().unwrap())
}

/// What decides whether a translation is keyed by the epoch.
#[derive(Debug, Clone, Copy)]
pub struct EpochInputs<'a> {
    /// The recorded censuses ([`PROOF`]'s rows).
    pub rows: &'a [ProofRow],
    /// This translator's epoch ([`TRANSLATOR_EPOCH`]).
    pub epoch: u32,
    /// This translator's [`source_digest`].
    pub source: [u8; 32],
    /// This process's [`Profile::digest`].
    pub profile: [u8; 32],
    /// Whether every switch a translation reads (`crate::SWITCHES`) is unset.
    pub switches_unset: bool,
    /// Whether this is a build with the `diagnostics` feature.
    pub diagnostics: bool,
    /// The programs the census covered, when found beside the engine.
    pub covered: Option<&'a Covered>,
    /// The shader cache's own source (the entries' encoding).
    pub cache_source: &'a str,
}

/// Why a process keys its translations by the epoch or not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpochState {
    /// Every program of [`Covered`] is keyed by this build.
    Proven([u8; 32]),
    Diagnostics,
    SwitchSet,
    /// No census recorded for this epoch and source digest (a source change
    /// without a census, or a census with another epoch: a forgotten bump).
    Unproven,
    /// A census of this source, but not under this host's profile.
    OtherProfile,
    /// No covered programs beside the engine, or ones of another corpus.
    NoCovered,
}

/// Whether this process keys by the epoch, and with which build key.
pub fn epoch_state(i: &EpochInputs) -> EpochState {
    if i.diagnostics {
        return EpochState::Diagnostics;
    }
    if !i.switches_unset {
        return EpochState::SwitchSet;
    }
    let mut rows = i.rows.iter().filter(|r| r.epoch == i.epoch && r.source == i.source).peekable();
    if rows.peek().is_none() {
        return EpochState::Unproven;
    }
    let mut rows = rows.filter(|r| r.profile == i.profile).peekable();
    if rows.peek().is_none() {
        return EpochState::OtherProfile;
    }
    let Some(covered) = i.covered else { return EpochState::NoCovered };
    if !rows.any(|r| r.corpus == covered.corpus) {
        return EpochState::NoCovered;
    }
    let mut h = blake3::Hasher::new();
    h.update(b"larp translator epoch\0");
    h.update(&i.epoch.to_le_bytes());
    h.update(&i.profile);
    h.update(&covered.corpus);
    h.update(blake3::hash(i.cache_source.as_bytes()).as_bytes());
    EpochState::Proven(*h.finalize().as_bytes())
}

/// The build key of `container`'s translation: the epoch's when this
/// process is [`EpochState::Proven`] and the census covered `container`,
/// else `source_build` (the key by the sources).
pub fn epoch_build<'a>(state: &'a EpochState, covered: Option<&Covered>, source_build: &'a [u8; 32], container: &[u8]) -> &'a [u8; 32] {
    match (state, covered) {
        (EpochState::Proven(b), Some(c)) if c.contains(container) => b,
        _ => source_build,
    }
}

/// A translation's digest, as the census compares them: every field of
/// it (`None`: it did not translate).
pub fn output_digest(shader: Option<&crate::emit::HostShader>) -> [u8; 32] {
    match shader {
        Some(s) => *blake3::hash(format!("{s:?}").as_bytes()).as_bytes(),
        None => [0; 32],
    }
}
