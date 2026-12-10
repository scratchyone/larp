//! Zero-rebuild rolling shader/PSO upgrades (Layers 1 & 2):
//!
//! - **Layer 1 (Content-Addressed PSO Keys):** `.plib` and `VICBLOB1` entries are
//!   keyed strictly by `(kind, root_blob, emitted_dxil_stages..., state)` — never
//!   by `larp_shader::sources()` or translator version. Whenever a translator
//!   change leaves a shader's emitted DXIL byte-identical, it hits the existing
//!   `.plib` entry immediately (~0.2 ms) with zero driver recompilation.
//! - **Layer 2 (Rolling Background PSO Upgrades):** A compact persistent index
//!   (`rolling-fallback.bin`, `VICROLL1`) maps each title pipeline (`Pending::key`,
//!   invariant across translator versions) to its last-known-good `.plib` entry,
//!   its per-pipeline D3D12 host `abi_hash`, and the `shaders/` `VSH1` cache keys
//!   that produced it. When new-translator DXIL misses `.plib` and an
//!   `abi_hash`-compatible previous-gen PSO exists (from `rolling-fallback.bin`
//!   or an O(1) probe of a legacy `95bc573`/`bb09b20` shader cache), we load the
//!   old-gen PSO immediately (~0.2 ms), enqueue the pipeline on a below-normal
//!   priority background upgrade lane (active compute first, `CS_HOT` shaders
//!   ahead; then actively-drawn, hottest by draw/dispatch hit count first),
//!   and atomically swap
//!   `Arc<HostPipeline>` live once the new PSO finishes compiling.
//! - **Kill switch:** `LARP_ROLLING_SHADERS=0` (or `off`) disables Layer 2
//!   fallback & background upgrades and restores strict synchronous compilation.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

use larp_shader::emit::UserData;
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

#[cfg(test)]
#[path = "rolling/tests.rs"]
mod tests;

const MAGIC: &[u8; 8] = b"VICROLL1";
const HEADER_SIZE: usize = 8 + 4 + 16; // magic + entry_count + blake3_128
const FALLBACK_FILE: &str = "rolling-fallback.bin";

pub(super) const DOMAIN_COMPUTE: u8 = 0;
pub(super) const DOMAIN_GRAPHICS: u8 = 1;

/// Minimum orphaned `.plib` entries before rotating `.plib` -> `.prev.plib`.
pub(super) const COMPACT_MIN_ORPHANS: usize = 256;

/// `LARP_ROLLING_SHADERS`: enabled by default; `0` or `off` restores strict
/// synchronous compilation with no old-gen fallback or background upgrade lane.
pub(crate) fn parse_rolling_shaders(value: Option<&str>) -> bool {
    !value
        .map(str::trim)
        .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off"))
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_rolling_shaders(std::env::var("LARP_ROLLING_SHADERS").ok().as_deref());
        if !on {
            tracing::info!(
                "rolling shaders: off (LARP_ROLLING_SHADERS=0), strict synchronous PSO builds"
            );
        }
        on
    })
}

/// Upper bound on concurrent background rolling-upgrade workers for
/// `LARP_ROLLING_CONCURRENCY`.
pub(crate) const MAX_ROLLING_CONCURRENCY: usize = 4;
/// Concurrent background rolling-upgrade workers by default (fewer with
/// fewer than 4 logical processors).
pub(crate) const DEFAULT_ROLLING_CONCURRENCY: usize = 2;
/// Default breather (ms) after each background rolling PSO compile: a short
/// window for gameplay D3D12 submits/presents between the upgrade workers'
/// driver compiles.
pub(crate) const DEFAULT_ROLLING_PACE_MS: u64 = 5;

/// The compute shaders (larp hashes) the `CS_HOT` translation targets, the
/// most GPU time of the title's compute work: their pipelines upgrade
/// before any other (`super::make`, `take_active_compute`).
pub(crate) const CS_HOT_SHADERS: [&str; 6] = [
    "6d7fe7745ab9c6d8",
    "5cf00dc39042edaf",
    "2dc364df5d3278b8",
    "34fb51b8a0312e82",
    "915ed81ea580a276",
    "87df99711607dd60",
];

/// Whether the shader with larp hash `hash` is one of [`CS_HOT_SHADERS`].
pub(crate) fn is_cs_hot(hash: &str) -> bool {
    CS_HOT_SHADERS.contains(&hash)
}

/// Default concurrent background rolling-upgrade workers for `logical`
/// processors: half of them, 1 to [`DEFAULT_ROLLING_CONCURRENCY`]. They run
/// at `THREAD_PRIORITY_BELOW_NORMAL`: below the title's own threads, but
/// still scheduled under gameplay load, where `THREAD_PRIORITY_IDLE`
/// workers were starved (414 of 5,707 upgraded).
pub(crate) fn default_rolling_concurrency(logical: usize) -> usize {
    (logical / 2).clamp(1, DEFAULT_ROLLING_CONCURRENCY)
}

pub(crate) fn parse_rolling_concurrency(value: Option<&str>, logical: usize) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or_else(
            || default_rolling_concurrency(logical),
            |n| n.min(MAX_ROLLING_CONCURRENCY),
        )
}

pub(crate) fn bg_concurrency() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let env = std::env::var("LARP_ROLLING_CONCURRENCY").ok();
        let cap = parse_rolling_concurrency(env.as_deref(), logical);
        tracing::info!(
            concurrency = cap,
            logical,
            overridden = env.is_some(),
            pace_ms = pace_ms(),
            "rolling shaders: below-normal-priority upgrade workers, active compute (CS_HOT first) then hottest drawn pipelines first"
        );
        cap
    })
}

pub(crate) fn parse_rolling_pace_ms(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(DEFAULT_ROLLING_PACE_MS, |ms| ms.min(5_000))
}

pub(crate) fn pace_ms() -> u64 {
    static PACE: OnceLock<u64> = OnceLock::new();
    *PACE.get_or_init(|| {
        parse_rolling_pace_ms(std::env::var("LARP_ROLLING_PACE_MS").ok().as_deref())
    })
}

/// Content-addressed PSO name in `.plib` and `VICBLOB1`.
///
/// Keyed strictly by emitted DXIL stage bytes, serialized D3D12 root signature,
/// pipeline kind, and PSO state description — never by translator sources or
/// executable identity. Byte-identical to the `95bc573` `.plib` key format so
/// existing compiled caches hit directly with zero migration.
pub(crate) fn content_pso_name(
    kind: &str,
    root_blob: &[u8],
    dxil_stages: &[&[u8]],
    state: &str,
) -> String {
    super::blobs::name(kind, root_blob, dxil_stages, state)
}

/// Per-stage host D3D12 binding contract used to compute a pipeline's
/// per-pipeline `abi_hash`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StageAbi<'a> {
    pub(crate) stage: HwStage,
    pub(crate) user_data: &'a [UserData],
    pub(crate) root_cbvs: &'a [u8],
    pub(crate) root_srvs: &'a [u8],
    pub(crate) root_uavs: &'a [u8],
    pub(crate) root_indexed_views: &'a [RootIndexedView],
    pub(crate) half_views: &'a [(u8, u32)],
    pub(crate) half_accesses: u32,
    pub(crate) slot_views: &'a [(u8, u32)],
    /// `HostShader::table_cbvs`: hashed only when not empty, so every other
    /// pipeline's hash stays what it was.
    pub(crate) table_cbvs: &'a [(u8, u32)],
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) stores: bool,
    pub(crate) stores_by_address: bool,
    pub(crate) stores_images: bool,
    pub(crate) quad: bool,
}

fn root_type_tag(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6u32.saturating_add(x),
    }
}

fn hw_stage_tag(s: HwStage) -> u8 {
    match s {
        HwStage::Ls => 0,
        HwStage::Hs => 1,
        HwStage::Es => 2,
        HwStage::Gs => 3,
        HwStage::Vs => 4,
        HwStage::Ps => 5,
        HwStage::Ms => 6,
        HwStage::Cs => 7,
    }
}

/// Computes a **per-pipeline** 128-bit D3D12 host ABI hash from this pipeline's
/// actual root signature layout, descriptor/binding interface, and PSO state
/// shape.
///
/// Deliberately excludes emitted DXIL instructions, translator source hashes,
/// and global version constants:
/// - Two translator generations produce the same `abi_hash` for a pipeline iff
///   their host root signature, stage binding contract (`user_data`, root
///   CBV/SRV/UAV slots, `root_indexed_views`, `half_views`, `slot_views`,
///   compute threadgroup size, store capabilities), and PSO state shape match.
/// - If a future change alters only one class of pipelines (e.g. compute root
///   UAVs or RT shaders), ONLY those pipelines' `abi_hash` changes; every other
///   pipeline keeps its cached PSO untouched.
pub(crate) fn compute_pipeline_abi_hash(
    kind: &str,
    root_blob: &[u8],
    state: &str,
    quad_stage: bool,
    rects: bool,
    stages: &[StageAbi<'_>],
) -> [u8; 16] {
    let mut h = blake3::Hasher::new();
    h.update(b"LARP-PSO-ABI-V1\0");
    let feed_bytes = |h: &mut blake3::Hasher, b: &[u8]| {
        h.update(&(b.len() as u64).to_le_bytes());
        h.update(b);
    };
    feed_bytes(&mut h, kind.as_bytes());
    feed_bytes(&mut h, root_blob);
    feed_bytes(&mut h, state.as_bytes());
    h.update(&[u8::from(quad_stage), u8::from(rects)]);
    h.update(&(stages.len() as u32).to_le_bytes());
    for s in stages {
        h.update(&[
            hw_stage_tag(s.stage),
            u8::from(s.quad),
            u8::from(s.stores),
            u8::from(s.stores_by_address),
            u8::from(s.stores_images),
        ]);
        match s.threads {
            Some([x, y, z]) => {
                h.update(&[1]);
                h.update(&x.to_le_bytes());
                h.update(&y.to_le_bytes());
                h.update(&z.to_le_bytes());
            }
            None => {
                h.update(&[0]);
            }
        }
        h.update(&(s.user_data.len() as u32).to_le_bytes());
        for u in s.user_data {
            h.update(&u.index.to_le_bytes());
            h.update(&[u.slot]);
            h.update(&root_type_tag(u.root).to_le_bytes());
            h.update(&u.dword.to_le_bytes());
        }
        feed_bytes(&mut h, s.root_cbvs);
        feed_bytes(&mut h, s.root_srvs);
        feed_bytes(&mut h, s.root_uavs);
        h.update(&(s.root_indexed_views.len() as u32).to_le_bytes());
        for v in s.root_indexed_views {
            h.update(&[v.table_slot, v.constant_slot, v.shift]);
            h.update(&v.constant_dword.to_le_bytes());
            h.update(&v.byte_offset.to_le_bytes());
        }
        h.update(&(s.half_views.len() as u32).to_le_bytes());
        for &(slot, dword) in s.half_views {
            h.update(&[slot]);
            h.update(&dword.to_le_bytes());
        }
        h.update(&s.half_accesses.to_le_bytes());
        h.update(&(s.slot_views.len() as u32).to_le_bytes());
        for &(slot, entry) in s.slot_views {
            h.update(&[slot]);
            h.update(&entry.to_le_bytes());
        }
        if !s.table_cbvs.is_empty() {
            h.update(b"table cbvs");
            h.update(&(s.table_cbvs.len() as u32).to_le_bytes());
            for &(slot, dword) in s.table_cbvs {
                h.update(&[slot]);
                h.update(&dword.to_le_bytes());
            }
        }
    }
    let mut out = [0u8; 16];
    out.copy_from_slice(&h.finalize().as_bytes()[..16]);
    out
}

/// Persistent fallback record for one title pipeline (`Pending::key`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FallbackEntry {
    /// 16-byte parsed `.plib` / `VICBLOB1` entry name (32 hex chars).
    pub(crate) plib_name: [u8; 16],
    /// Per-pipeline D3D12 host ABI hash at the time `plib_name` was compiled.
    pub(crate) abi_hash: [u8; 16],
    /// `DOMAIN_COMPUTE` (0) or `DOMAIN_GRAPHICS` (1).
    pub(crate) domain: u8,
    /// `shaders/` `VSH1` cache keys for each stage (in pipeline stage order)
    /// that produced `plib_name`, allowing O(1) old-gen DXIL recovery for
    /// D3D12 `Load*Pipeline` validation.
    pub(crate) stage_shader_keys: Vec<[u8; 32]>,
}

impl FallbackEntry {
    pub(crate) fn plib_name_hex(&self) -> String {
        hex_16(&self.plib_name)
    }
}

pub(crate) fn hex_16(bytes: &[u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 32];
    for (i, &b) in bytes.iter().enumerate() {
        out[i * 2] = HEX[(b >> 4) as usize];
        out[i * 2 + 1] = HEX[(b & 0x0f) as usize];
    }
    std::str::from_utf8(&out).unwrap().to_owned()
}

/// Outcome of querying [`FallbackIndex`] for a pipeline under `expected_abi_hash`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FallbackLookup {
    /// An ABI-compatible previous-gen PSO entry exists.
    Compatible(FallbackEntry),
    /// A previous-gen entry exists, but its per-pipeline `abi_hash` differs:
    /// old-gen PSO MUST NOT be loaded.
    AbiMismatch { stored_abi: [u8; 16] },
    /// No previous-gen entry recorded for this pipeline yet.
    Missing,
}

pub(crate) fn encode_fallback_index(entries: &HashMap<[u8; 16], FallbackEntry>) -> Vec<u8> {
    let mut sorted: Vec<([u8; 16], &FallbackEntry)> =
        entries.iter().map(|(&k, v)| (k, v)).collect();
    sorted.sort_unstable_by_key(|(k, _)| *k);

    let mut payload = Vec::with_capacity(sorted.len() * 114);
    for (pending_key, entry) in &sorted {
        if entry.stage_shader_keys.len() > u8::MAX as usize {
            continue;
        }
        payload.extend_from_slice(pending_key);
        payload.extend_from_slice(&entry.plib_name);
        payload.extend_from_slice(&entry.abi_hash);
        payload.push(entry.domain);
        payload.push(entry.stage_shader_keys.len() as u8);
        for key in &entry.stage_shader_keys {
            payload.extend_from_slice(key);
        }
    }

    let count = sorted
        .iter()
        .filter(|(_, e)| e.stage_shader_keys.len() <= u8::MAX as usize)
        .count() as u32;
    let checksum = blake3::hash(&payload);
    let mut out = Vec::with_capacity(HEADER_SIZE + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&checksum.as_bytes()[..16]);
    out.extend_from_slice(&payload);
    out
}

pub(crate) fn decode_fallback_index(
    bytes: &[u8],
) -> Result<HashMap<[u8; 16], FallbackEntry>, &'static str> {
    if bytes.len() < HEADER_SIZE {
        return Err("fallback index shorter than header");
    }
    if &bytes[..8] != MAGIC {
        return Err("fallback index bad magic");
    }
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let expected_hash = &bytes[12..28];
    let payload = &bytes[HEADER_SIZE..];
    if blake3::hash(payload).as_bytes()[..16] != *expected_hash {
        return Err("fallback index checksum mismatch");
    }

    let mut map = HashMap::with_capacity(count.min(200_000));
    let mut pos = 0usize;
    for _ in 0..count {
        if pos + 50 > payload.len() {
            return Err("fallback index truncated entry");
        }
        let mut pending_key = [0u8; 16];
        pending_key.copy_from_slice(&payload[pos..pos + 16]);
        pos += 16;
        let mut plib_name = [0u8; 16];
        plib_name.copy_from_slice(&payload[pos..pos + 16]);
        pos += 16;
        let mut abi_hash = [0u8; 16];
        abi_hash.copy_from_slice(&payload[pos..pos + 16]);
        pos += 16;
        let domain = payload[pos];
        let stage_count = payload[pos + 1] as usize;
        pos += 2;
        if pos + stage_count * 32 > payload.len() {
            return Err("fallback index truncated stage keys");
        }
        let mut stage_shader_keys = Vec::with_capacity(stage_count);
        for _ in 0..stage_count {
            let mut sk = [0u8; 32];
            sk.copy_from_slice(&payload[pos..pos + 32]);
            pos += 32;
            stage_shader_keys.push(sk);
        }
        map.insert(
            pending_key,
            FallbackEntry {
                plib_name,
                abi_hash,
                domain,
                stage_shader_keys,
            },
        );
    }
    if pos != payload.len() {
        return Err("fallback index trailing bytes");
    }
    Ok(map)
}

/// Persistent thread-safe rolling fallback index stored beside `.plib` files.
pub(crate) struct FallbackIndex {
    dir: Option<PathBuf>,
    entries: RwLock<HashMap<[u8; 16], FallbackEntry>>,
    dirty: AtomicBool,
    write_lock: Mutex<()>,
    write_seq: AtomicU64,
}

impl FallbackIndex {
    pub(crate) fn open(dir: Option<PathBuf>) -> Self {
        let mut loaded = HashMap::new();
        if let Some(d) = &dir {
            let path = d.join(FALLBACK_FILE);
            match std::fs::read(&path) {
                Ok(bytes) => match decode_fallback_index(&bytes) {
                    Ok(map) => {
                        tracing::info!(
                            entries = map.len(),
                            path = %path.display(),
                            "rolling shaders: loaded fallback index"
                        );
                        loaded = map;
                    }
                    Err(reason) => {
                        tracing::warn!(
                            reason,
                            path = %path.display(),
                            "rolling shaders: fallback index corrupt, starting fresh"
                        );
                    }
                },
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    tracing::info!(
                        path = %path.display(),
                        "rolling shaders: active (no rolling-fallback.bin yet; probing legacy 95bc573 shader cache)"
                    );
                }
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        path = %path.display(),
                        "rolling shaders: failed reading fallback index, starting fresh"
                    );
                }
            }
        }
        Self {
            dir,
            entries: RwLock::new(loaded),
            dirty: AtomicBool::new(false),
            write_lock: Mutex::new(()),
            write_seq: AtomicU64::new(0),
        }
    }

    /// Returns the stored fallback entry for `pending_key` regardless of new-gen `abi_hash`.
    /// Used by the zero-translation startup fast path, which binds `Stage` directly from the
    /// old-gen `Translated` matching the old-gen PSO.
    pub(crate) fn lookup_any(&self, pending_key: &[u8; 16]) -> Option<FallbackEntry> {
        self.entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(pending_key)
            .cloned()
    }

    pub(crate) fn lookup(
        &self,
        pending_key: &[u8; 16],
        expected_abi_hash: &[u8; 16],
    ) -> FallbackLookup {
        let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
        match guard.get(pending_key) {
            Some(entry) if entry.abi_hash == *expected_abi_hash => {
                FallbackLookup::Compatible(entry.clone())
            }
            Some(entry) => FallbackLookup::AbiMismatch {
                stored_abi: entry.abi_hash,
            },
            None => FallbackLookup::Missing,
        }
    }

    pub(crate) fn record(&self, pending_key: [u8; 16], entry: FallbackEntry) {
        {
            let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
            if guard.get(&pending_key).is_some_and(|cur| *cur == entry) {
                return;
            }
        }
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        guard.insert(pending_key, entry);
        self.dirty.store(true, Ordering::Release);
    }

    pub(crate) fn active_plib_names(&self, domain: u8) -> HashSet<[u8; 16]> {
        let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
        guard
            .values()
            .filter(|e| e.domain == domain)
            .map(|e| e.plib_name)
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub(crate) fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    pub(crate) fn flush(&self) {
        let Some(dir) = &self.dir else { return };
        if !self.is_dirty() {
            return;
        }
        let _flushing = crate::gpuprof::retro::Flushing::begin();
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        if !self.is_dirty() {
            return;
        }
        let encoded = {
            let entries = self.entries.read().unwrap_or_else(|e| e.into_inner());
            self.dirty.store(false, Ordering::Release);
            encode_fallback_index(&entries)
        };
        if let Err(e) = self.write_atomic(dir, &encoded) {
            self.dirty.store(true, Ordering::Release);
            tracing::warn!(error = %e, "rolling shaders: failed flushing fallback index");
        }
    }

    fn write_atomic(&self, dir: &Path, encoded: &[u8]) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let seq = self.write_seq.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp = dir.join(format!("{FALLBACK_FILE}.{pid}.{seq}.tmp"));
        let dst = dir.join(FALLBACK_FILE);
        let write_res = (|| -> std::io::Result<()> {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(encoded)?;
            f.sync_data()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        // On Windows, `rename` fails if destination exists; remove or move aside safely.
        if let Err(e) = std::fs::rename(&tmp, &dst) {
            let old = dir.join(format!("{FALLBACK_FILE}.{pid}.{seq}.old"));
            let _ = std::fs::remove_file(&old);
            if dst.exists() && std::fs::rename(&dst, &old).is_ok() {
                if let Err(e2) = std::fs::rename(&tmp, &dst) {
                    let _ = std::fs::rename(&old, &dst);
                    let _ = std::fs::remove_file(&tmp);
                    return Err(e2);
                }
                let _ = std::fs::remove_file(&old);
            } else {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
        }
        Ok(())
    }
}

/// Decision made by `.plib` compaction to keep disk usage bounded across many
/// rolling shader upgrades without ever dropping a live PSO or forcing a
/// recompile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompactionPlan {
    /// No compaction action needed right now.
    None,
    /// Every live entry present in `.prev.plib` is already migrated into
    /// primary `.plib`: safe to delete `.prev.plib` and reclaim disk space.
    DeleteRedundantPrev,
    /// No `.prev.plib` exists and primary `.plib` has accumulated enough
    /// superseded dead entries (`orphans >= min_orphans` and `orphans >= 25%`):
    /// rotate primary `.plib` -> `.prev.plib` so subsequent loads lazily copy
    /// only live entries into a fresh compact `.plib`.
    RotatePrimaryToPrev { orphans: usize, stored: usize },
}

/// Evaluates whether a `.plib` domain should delete a fully-drained `.prev.plib`
/// or rotate a bloated primary `.plib` to `.prev.plib`.
pub(crate) fn compaction_decision(
    primary_stored: &HashSet<[u8; 16]>,
    prev_stored: &HashSet<[u8; 16]>,
    active_names: &HashSet<[u8; 16]>,
    min_orphans: usize,
) -> CompactionPlan {
    if !prev_stored.is_empty() {
        // Safe to delete `.prev.plib` iff every live active entry that lives in
        // `.prev.plib` has already been copied into primary `.plib`.
        let still_needed_in_prev = prev_stored
            .iter()
            .any(|name| active_names.contains(name) && !primary_stored.contains(name));
        if !still_needed_in_prev {
            return CompactionPlan::DeleteRedundantPrev;
        }
        return CompactionPlan::None;
    }

    if active_names.is_empty() || primary_stored.is_empty() {
        return CompactionPlan::None;
    }
    let stored = primary_stored.len();
    let orphans = primary_stored
        .iter()
        .filter(|name| !active_names.contains(*name))
        .count();
    if orphans >= min_orphans && orphans.saturating_mul(4) >= stored {
        CompactionPlan::RotatePrimaryToPrev { orphans, stored }
    } else {
        CompactionPlan::None
    }
}

static INDEX: OnceLock<FallbackIndex> = OnceLock::new();

pub(crate) fn index() -> Option<&'static FallbackIndex> {
    let dir = super::blobs::scoped_dir()?;
    Some(INDEX.get_or_init(|| FallbackIndex::open(Some(dir))))
}

pub(crate) fn record_compiled_or_loaded(
    pending_key_str: Option<&str>,
    plib_name_str: &str,
    abi_hash: [u8; 16],
    domain: u8,
    stage_shader_keys: Vec<[u8; 32]>,
) {
    if stage_shader_keys.is_empty() {
        return;
    }
    let Some(pending_key) = pending_key_str.and_then(super::blobs::parse_hex_key_16) else {
        return;
    };
    let Some(plib_name) = super::blobs::parse_hex_key_16(plib_name_str) else {
        return;
    };
    let Some(idx) = index() else {
        return;
    };
    idx.record(
        pending_key,
        FallbackEntry {
            plib_name,
            abi_hash,
            domain,
            stage_shader_keys,
        },
    );
}

pub(crate) fn any_dirty() -> bool {
    INDEX.get().is_some_and(FallbackIndex::is_dirty)
}

pub(crate) fn flush() {
    if let Some(idx) = INDEX.get() {
        idx.flush();
    }
}

pub(crate) fn flush_soon() {
    if !any_dirty() {
        return;
    }
    static SENDER: OnceLock<Option<std::sync::mpsc::SyncSender<()>>> = OnceLock::new();
    let sender = SENDER.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
        std::thread::Builder::new()
            .name("larp-rolling-flush".into())
            .spawn(move || {
                while rx.recv().is_ok() {
                    flush();
                }
            })
            .ok()
            .map(|_| tx)
    });
    if let Some(tx) = sender {
        let _ = tx.try_send(());
    }
}

pub(crate) fn active_plib_names(domain: u8) -> HashSet<[u8; 16]> {
    INDEX
        .get()
        .map_or_else(HashSet::new, |idx| idx.active_plib_names(domain))
}

/// Global counters for rolling shader/PSO upgrades.
pub(crate) struct Metrics {
    pub(crate) content_hits: AtomicU64,
    pub(crate) fallback_hits: AtomicU64,
    pub(crate) legacy_95bc573_hits: AtomicU64,
    pub(crate) abi_refused: AtomicU64,
    pub(crate) drawn_queued: AtomicU64,
    pub(crate) drawn_upgraded: AtomicU64,
    pub(crate) total_queued: AtomicU64,
    pub(crate) total_upgraded: AtomicU64,
    pub(crate) live_swapped: AtomicU64,
    /// Compute pipelines among [`Metrics::live_swapped`].
    pub(crate) compute_swapped: AtomicU64,
}

pub(crate) static METRICS: Metrics = Metrics {
    content_hits: AtomicU64::new(0),
    fallback_hits: AtomicU64::new(0),
    legacy_95bc573_hits: AtomicU64::new(0),
    abi_refused: AtomicU64::new(0),
    drawn_queued: AtomicU64::new(0),
    drawn_upgraded: AtomicU64::new(0),
    total_queued: AtomicU64::new(0),
    total_upgraded: AtomicU64::new(0),
    live_swapped: AtomicU64::new(0),
    compute_swapped: AtomicU64::new(0),
};
