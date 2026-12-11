//! The warm manifest: for each title pipeline made in an earlier run of the
//! same build, the name of its blob on disk (`super::blobs::name`), so that a
//! start after the first passes over a pipeline made only for its blob
//! (`super::make`, `Pending::make`) without translating its shaders or
//! describing its host pipeline (`HostPipeline::new`) to learn that name.
//!
//! A blob's name is a hash of the host description, which follows from the
//! title pipeline's key only for one build of everything between them: the
//! executable, the code that makes a description ([`codegen`]: the
//! translator's sources, `larp_shader::sources`, the shader cache's key
//! stream, and the larp-gpu sources a description is made by,
//! [`DESCRIPTION_SOURCES`], not the whole engine module, so a build that
//! changes only what runs keeps the manifest), the translation's settings ([`translation_settings`]), the
//! shader replacements, the driver, the static samplers' places
//! (`super::samplers`), the host's D3D12 runtime and the environment's
//! switches. The file holds a hash of all of them ([`Parts`]); a file of
//! another identity is not read, and the next save writes it anew. A name
//! with this run's own sampler places is never kept ([`note`]). A pipeline
//! passed over by the manifest still has its blob checked on disk
//! (`super::blobs::on_disk`), so a missing or deleted blob is made as before.
//!
//! A manifest written by another engine module of the same identity is
//! trusted only after a canary ([`Canary`]): the first pipelines of each
//! kind it would pass over are described and their names checked; one that
//! differs drops the manifest for the run.
//!
//! The file, `warm-manifest-v2.bin` beside the blobs: [`MAGIC`], the
//! identity (32 bytes), the engine module's hash that wrote it (32 bytes),
//! then records of 32 bytes: the title pipeline's key
//! and its blob's name, 16 bytes each (both are 32 hex digits). A torn last
//! record is ignored; of two records of one key the later wins. It is written
//! whole, to a temporary name renamed over it, by whoever saves the list of
//! creations (`super::blobs::save_created`), when something changed.
//!
//! `LARP_WARM_MANIFEST` (read as `larp_core::switch::word_in` reads a word):
//! unset, empty, `1`, `on`, `true` or `yes` on; `0`, `off`, `false` or `no`
//! off; `verify` makes each pipeline the manifest would pass over anyway and
//! warns of an entry whose name differs. Any other value warns and is on. Off
//! with the blobs off (`LARP_PIPELINE_BLOBS=0`) or kept in process.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const FILE: &str = "warm-manifest-v2.bin";
const MAGIC: &[u8; 8] = b"VICMAN02";
/// The first of the identity's parts: a change of the format or of what a
/// name follows from changes it.
const VERSION: &[u8] = b"warm-manifest-v2";
const IDENTITY: usize = 32;
const ENGINE: usize = 32;
const HEADER: usize = MAGIC.len() + IDENTITY + ENGINE;
const RECORD: usize = 32;
/// [`load`]'s word for a manifest of another identity.
const STALE: &str = "another build's, replaced at the next save";

/// Variables of these names change nothing a blob's name follows from:
/// runtime knobs, logging, stall and crash diagnostics, and this switch
/// itself.
const RUNTIME_ONLY: [&str; 37] = [
    "LARP_PRELOAD",
    "LARP_KEEP_GRAPHICS_PIPELINES",
    "LARP_KEEP_DRAWN_PIPELINES",
    "LARP_KEEP_WORLD_LOAD",
    "LARP_QUAD_PREWARM",
    "LARP_QUAD_VARIANT_WAIT",
    "LARP_PIPELINE_WAIT_MS",
    "LARP_PIPELINE_HOLD_PRIORITY",
    "LARP_PIPELINE_BLOBS_MEMORY_MB",
    "LARP_WORKER_STACK_MB",
    "LARP_LOG",
    "LARP_CARD_TIMES",
    "LARP_TRACY_FINE",
    "LARP_TRACY_WAIT",
    "LARP_WARM_MANIFEST",
    "LARP_STALL_S",
    "LARP_STACKS",
    "LARP_STACKS_AT_KILL",
    "LARP_TITLE_WATCHDOG",
    "LARP_DSP_REVERB",
    "LARP_SUBRENDER_WORKERS",
    "LARP_OPT_ASYNC_COPY",
    "LARP_SUBMIT_PARTS",
    "LARP_DRS_DIAG",
    "LARP_DRS_DIAG_AFTER",
    "LARP_DRS_DIAG_PERIOD",
    "LARP_PRESET_DUMP",
    "LARP_RESET_PROFILE",
    "LARP_STREAM_PRESSURE",
    "LARP_MOUSE_TARGETING",
    "LARP_TARGETING_DIAG",
    "LARP_LOOK_STAMP",
    "LARP_LOOKDIAG",
    "LARP_DETILE_BANDS",
    "LARP_RT_FAST_TRACE",
    "LARP_GEOMETRY_WHOLE_GUARD",
    "LARP_SHADER_WARMUP",
];
/// Nor do those with these prefixes (the bench routes move the player and
/// the clock, never a pipeline).
const RUNTIME_ONLY_PREFIXES: [&str; 4] = ["LARP_PRELOAD_", "LARP_LOG_", "LARP_BENCH_", "LARP_BENCHMARK"];
/// Nor do these folders and files, which say where larp keeps or finds
/// things outside the title's pipelines: its data, the blobs' folder (which
/// is in the identity as the folder itself), captures, the input script,
/// controls, and the upscaler, frame generation and pad libraries. Moving
/// one, or writing it with quotes, kept no manifest before. Also the shader
/// replacements' folder (`LARP_SHADER_REPLACE`): what a description is made
/// from there is its files, in the identity by their bytes
/// ([`Parts::replacements`]), not where the folder is; and the engine module
/// the launcher loads (`LARP_ENGINE_DLL`), whose pipeline code is in
/// [`codegen`]. Batch runs give each run its own copy of both. Not
/// `LARP_GAME_DIR`, the title itself.
const PLACES: [&str; 13] = [
    "LARP_DATA_DIR",
    "LARP_CACHE_DIR",
    "LARP_CAPTURE",
    "LARP_INPUT_SCRIPT",
    "LARP_CONTROLS_INI",
    "LARP_DLSS_PATH",
    "LARP_FSR_PATH",
    "LARP_DITTOSR_PATH",
    "LARP_STREAMLINE_DIR",
    "LARP_SDL_PATH",
    "LARP_MFG_UNLOCKER_DLL",
    "LARP_SHADER_REPLACE",
    "LARP_ENGINE_DLL",
];
/// The `LARP_` variables `larp-gpu` reads that do change, or have not been
/// shown not to change, what a pipeline is described as: what
/// [`affects_blobs`] already does with every `LARP_` variable not in
/// [`RUNTIME_ONLY`], [`RUNTIME_ONLY_PREFIXES`] or [`PLACES`]. Listing them
/// changes nothing; it makes each read a choice. A new read goes here or in
/// `RUNTIME_ONLY` (`crates/larp-core/tests/env_switches.rs` fails otherwise;
/// `docs/switches.md`). Moving one to `RUNTIME_ONLY` changes the identity of
/// every manifest made with it set, so it is a decision, not a tidy-up.
#[cfg_attr(not(test), allow(dead_code))]
const MANIFEST_AFFECTING: [&str; 173] = [
    "LARP_AFTERMATH",
    "LARP_AFTERMATH_PATH",
    "LARP_ALIAS_POOL_DUMP",
    "LARP_ALIAS_SHARE",
    "LARP_ALLOW_NO_RT",
    "LARP_AMD_GLASS_PREPASS",
    "LARP_ASK_WHY",
    "LARP_ASYNC_COMPUTE",
    "LARP_B8F3F797_REPLACE",
    "LARP_BLOB_COMPILER",
    "LARP_BORDERLESS_COMPOSED",
    "LARP_BORDERLESS_EXACT",
    "LARP_BUILD",
    "LARP_BYTE_VIEWS",
    "LARP_CAPTURE_FRAMES",
    "LARP_CAPTURE_WORLD",
    "LARP_CAPTURE_WORLD_EVERY",
    "LARP_COMPILER_CHILDREN",
    "LARP_COMPILER_MEM_MB",
    "LARP_COMPILER_RECYCLE",
    "LARP_COPY_MEMO",
    "LARP_COPY_QUEUE_MIPS",
    "LARP_CVV",
    "LARP_D3D12_DEBUG",
    "LARP_D3D12_DRED",
    "LARP_D3D12_GBV",
    "LARP_DESCRIPTOR_STRIPES",
    "LARP_DISPLAY_MODE",
    "LARP_DLSS_BIAS_MASK",
    "LARP_DLSS_CROP_PADDING",
    "LARP_DLSS_JITTER",
    "LARP_DLSS_LOG",
    "LARP_DLSS_PRESET",
    "LARP_DLSS_RR",
    "LARP_DLSS_RR_CAMERA",
    "LARP_DLSS_RR_GBUFFER",
    "LARP_DLSS_RR_HIT",
    "LARP_DLSS_RR_PRESET",
    "LARP_DLSS_RR_PROBE",
    "LARP_DLSS_RR_PROBE_DIR",
    "LARP_DLSS_RR_TRANSLATION",
    "LARP_DRIVER_CACHE_KINDS",
    "LARP_DUMP_DRAW_BYTES",
    "LARP_DUMP_TARGETS",
    "LARP_EXPERIMENTAL_VIRTUAL_HUD",
    "LARP_FAST_HEAP_TABLES",
    "LARP_FG_BACKEND",
    "LARP_FG_HUDLESS",
    "LARP_FG_HUDLESS_HASHES",
    "LARP_FG_MIDFRAME",
    "LARP_FG_PACE_MADE",
    "LARP_FG_REFLEX_LIMIT",
    "LARP_FORCE_ANISO",
    "LARP_FSR_AUTO_EXPOSURE",
    "LARP_FSR_FG_VERSION",
    "LARP_FSR_PRE_EXPOSURE",
    "LARP_GEOMETRY_TILED",
    "LARP_GPU_DETILE",
    "LARP_GPU_DETILE_MIN_BYTES",
    "LARP_GPU_PROFILE_TOP",
    "LARP_GPU_TIMING",
    "LARP_GUARD_HOT",
    "LARP_HDR",
    "LARP_HDR_MAX_NITS",
    "LARP_HDR_PAPER_WHITE",
    "LARP_HEAP_CHECK",
    "LARP_HEAP_COALESCE",
    "LARP_HOST_RAM_FLOOR_MB",
    "LARP_KEEP_MESH_PIPELINES",
    "LARP_KEPT_CHECK",
    "LARP_KEPT_MIPS_MB",
    "LARP_LATE_MOST",
    "LARP_LEAVE_OUT",
    "LARP_LIBRARY_MIGRATE",
    "LARP_MEMORY_ORPHANS",
    "LARP_MFG_UNLOCKER",
    "LARP_MIP_LOD_BIAS",
    "LARP_MVFG_OFF",
    "LARP_NAME_OBJECTS",
    "LARP_NOTE_BUFFERS",
    "LARP_NO_TEARING",
    "LARP_NVIDIA_SHADOW_REPLACE",
    "LARP_ONE_QUEUE",
    "LARP_OPT_ASYNC_COMPUTE",
    "LARP_OPT_ASYNC_SPLIT",
    "LARP_OPT_ASYNC_SPLIT_MIN_DISPATCHES",
    "LARP_OPT_ASYNC_SPLIT_MIN_DRAWS",
    "LARP_OPT_BARRIERS",
    "LARP_OPT_COALESCE_EXEC",
    "LARP_OPT_COALESCE_SUBMIT",
    "LARP_OPT_COPY_BATCH",
    "LARP_OPT_DRAW_BATCH",
    "LARP_OPT_DRAW_BATCH_DRAWS",
    "LARP_OPT_FENCE_WAIT",
    "LARP_OPT_LIST_REUSE",
    "LARP_OPT_MERGE_GROUPS",
    "LARP_OPT_RELEASE_HELD",
    "LARP_OPT_SKIP_UNTOUCHED_LISTS",
    "LARP_OPT_SPLIT_BLOCKED",
    "LARP_OPT_SPLIT_IDLE",
    "LARP_OPT_STATE_ELISION",
    "LARP_OPT_VIEW_MIRROR",
    "LARP_OWNERLESS_VIEWS",
    "LARP_PANEL_COLOR",
    "LARP_PANEL_CORNER",
    "LARP_PANEL_OPACITY",
    "LARP_PERF_OVERLAY",
    "LARP_PERF_OVERLAY_CORNER",
    "LARP_PIPELINE_BLOBS",
    "LARP_PIPELINE_LIBRARY",
    "LARP_PIPELINE_RAM_FIX",
    "LARP_PIPELINE_RESIDENT_MAX",
    "LARP_PIX",
    "LARP_PIX_MARKERS",
    "LARP_PLIB_FLUSH_QUIET_MS",
    "LARP_PSO_PROBE_DIR",
    "LARP_PSO_PROBE_MAX",
    "LARP_RECORD",
    "LARP_RECORD_BACKLOG_MB",
    "LARP_RECORD_CHUNK_MB",
    "LARP_RECORD_CONSTANTS",
    "LARP_RECORD_COPIES",
    "LARP_RECORD_CROP",
    "LARP_RECORD_DEPTH",
    "LARP_RECORD_FIRST",
    "LARP_RECORD_FLASH",
    "LARP_RECORD_POOL_MB",
    "LARP_RECORD_RING_MB",
    "LARP_RECORD_TOGGLE_GB",
    "LARP_REFLEX_SLEEP",
    "LARP_RESIDENCY_PRIORITY",
    "LARP_ROLLING_CONCURRENCY",
    "LARP_ROLLING_PACE_MS",
    "LARP_ROLLING_SHADERS",
    "LARP_RR",
    "LARP_RR_CAMERA",
    "LARP_RR_GBUFFER",
    "LARP_RR_HIT",
    "LARP_RR_PRESET",
    "LARP_RR_PROBE",
    "LARP_RR_PROBE_DIR",
    "LARP_RR_TRANSLATION",
    "LARP_RT_POSITIONS_MB",
    "LARP_RT_WHOLE",
    "LARP_SAMPLER_ORDER",
    "LARP_SER_RAYGEN",
    "LARP_SHADER_NAMES",
    "LARP_SHADER_REPLACE_WATCH",
    "LARP_SHADER_SAVE",
    "LARP_SKIP_PIPELINES",
    "LARP_SLFG_NO_CAMERA",
    "LARP_SL_BUFFERS",
    "LARP_SL_HUDLESS_COMPOSE",
    "LARP_SL_TAG_BACKBUFFER",
    "LARP_SPIN_PARK",
    "LARP_STATIC_SAMPLERS_ALL",
    "LARP_STREAMED_FINAL_CHECK",
    "LARP_STREAMLINE_LOG",
    "LARP_STREAMLINE_VERIFY",
    "LARP_STRETCH",
    "LARP_TEST_SKIP_COMPUTE_PSO",
    "LARP_TEXTURE_AT_CACHE",
    "LARP_THREAD_PRIORITY",
    "LARP_TILED_MIPS",
    "LARP_UPSCALER",
    "LARP_UPSCALER_EXACT_ASPECT",
    "LARP_VRS",
    "LARP_WARM_UNIQUE_MS",
    "LARP_WARM_UNIQUE_MS_PACE_MS",
    "LARP_WATCH_PICKS",
    "LARP_WCHEAP_FINAL_CHECK",
    "LARP_WINE_NO_SPARSE",
    "LARP_WRITERS",
];

/// `LARP_WARM_MANIFEST`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Verify,
}

/// The words `LARP_WARM_MANIFEST` takes.
const WORDS: [&str; 9] = ["0", "off", "false", "no", "1", "on", "true", "yes", "verify"];

/// `LARP_WARM_MANIFEST`'s mode: on unless an off word or `verify`; a value
/// that is none of [`WORDS`] warns (`larp_core::switch::word_in`) and is on.
fn parse_mode(value: Option<&OsStr>) -> Mode {
    match larp_core::switch::word_in("LARP_WARM_MANIFEST", value, &WORDS) {
        Some("0" | "off" | "false" | "no") => Mode::Off,
        Some("verify") => Mode::Verify,
        _ => Mode::On,
    }
}

/// What `Pending::make` does with a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Warm {
    /// Describes and makes it as without a manifest (`blobs::unless_on_disk`).
    Normal,
    /// Passes it over: its blob is on disk under the name the manifest has.
    Skip,
    /// Describes it as without a manifest and checks the name against it.
    Verify,
}

/// What `Pending::make` does with a pipeline made only for its blob
/// (`warming`), given whether the manifest has a name for it (`listed`) and
/// whether a blob of that name is on disk.
pub(crate) fn warm_decision(mode: Mode, warming: bool, listed: bool, on_disk: bool) -> Warm {
    if !warming || !listed || !on_disk {
        return Warm::Normal;
    }
    match mode {
        Mode::Off => Warm::Normal,
        Mode::On => Warm::Skip,
        Mode::Verify => Warm::Verify,
    }
}

/// Pipelines passed over by the manifest, and entries `verify` found wrong.
pub(crate) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(crate) static MISMATCHED: AtomicU64 = AtomicU64::new(0);

type Entries = HashMap<[u8; 16], [u8; 16]>;

struct Loaded {
    mode: Mode,
    path: PathBuf,
    identity: [u8; IDENTITY],
    /// This run's engine module's hash, written with the entries.
    engine: [u8; ENGINE],
    state: Mutex<State>,
}

struct State {
    entries: Entries,
    /// Changed since the file was read or written.
    dirty: bool,
}

static MANIFEST: OnceLock<Loaded> = OnceLock::new();
/// One save at a time, in the order their contents were taken.
static FLUSHING: Mutex<()> = Mutex::new(());

fn state(loaded: &Loaded) -> std::sync::MutexGuard<'_, State> {
    loaded.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Reads the manifest of this build, if it is on (`make::listed`, before
/// the listed pipelines are queued; until then every pipeline is made as
/// without one). Hashes the executable, on the calling thread.
pub(crate) fn load() {
    if MANIFEST.get().is_some() {
        return;
    }
    let mode = parse_mode(larp_core::switch::var_os("LARP_WARM_MANIFEST").as_deref());
    if mode == Mode::Off {
        tracing::info!("pipeline warm manifest: off (LARP_WARM_MANIFEST)");
        return;
    }
    let Some(dir) = super::blobs::entries_dir() else {
        tracing::debug!("pipeline warm manifest: off, the pipelines' blobs are not kept on disk");
        return;
    };
    let began = std::time::Instant::now();
    let Some((identity, engine)) = identity_now(dir) else { return };
    let path = dir.join(FILE);
    let mut other_engine = false;
    let (entries, found) = match std::fs::read(&path) {
        Ok(bytes) => match decode(&bytes, &identity) {
            Some((entries, written_by)) => {
                other_engine = written_by != engine;
                (entries, "this build's")
            }
            None => (Entries::new(), STALE),
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => (Entries::new(), "none"),
        Err(e) => {
            tracing::warn!(error = %e, path = %path.display(), "pipeline warm manifest: not read, written anew");
            (Entries::new(), "unreadable")
        }
    };
    let count = entries.len();
    // Another engine module's: rewritten under this one's once it is trusted.
    let dirty = other_engine && count > 0;
    // Armed before the manifest is seen, so nothing is passed over unchecked.
    let canary = dirty && mode == Mode::On;
    if canary {
        CANARY.arm();
    }
    let loaded = Loaded { mode, path, identity, engine, state: Mutex::new(State { entries, dirty }) };
    if MANIFEST.set(loaded).is_err() {
        return;
    }
    if canary {
        tracing::info!(
            entries = count,
            per_kind = CANARY_PER_KIND,
            "pipeline warm manifest: written by another engine module of the same pipeline code; \
             the first pipelines of each kind are described and checked before it passes any over"
        );
    }
    let ms = began.elapsed().as_millis() as u64;
    if count > 0 {
        tracing::info!(entries = count, ?mode, ms, "pipeline warm manifest: loaded, pipelines with a blob on disk are passed over undescribed");
    } else if found == STALE {
        // Every pipeline is then described again (a minute or more): say
        // so where a release build's log shows it.
        tracing::info!(
            ?mode,
            ms,
            "pipeline warm manifest: made under another build, driver or LARP_* variables that change a pipeline; not used, written anew"
        );
    } else {
        tracing::debug!(file = found, ?mode, ms, "pipeline warm manifest: no entries");
    }
}

/// The mode of a loaded manifest; [`Mode::Off`] without one.
pub(crate) fn mode() -> Mode {
    MANIFEST.get().map_or(Mode::Off, |loaded| loaded.mode)
}

/// [`mode`] for a pipeline of blob `kind` (`compute`, `graphics`, `mesh`),
/// under the [`Canary`]: `Verify` until it has checked enough of the kind,
/// `Off` once it found a name that differs.
pub(crate) fn mode_for(kind: &str) -> Mode {
    CANARY.mode(mode(), kind_index(kind))
}

/// Pipelines of each kind a manifest of another engine module must name
/// right before it passes any of that kind over.
const CANARY_PER_KIND: u64 = 24;

const KINDS: [&str; 3] = ["compute", "graphics", "mesh"];

fn kind_index(kind: &str) -> usize {
    KINDS.iter().position(|&k| k == kind).unwrap_or(1)
}

/// The check of a manifest that another engine module wrote: its identity
/// says the code that makes a description is the same ([`codegen`]); the
/// canary checks that on real pipelines, so a description input left out
/// of [`DESCRIPTION_SOURCES`] costs one run's manifest, never a pass over
/// for a stale blob.
struct Canary {
    armed: AtomicBool,
    distrusted: AtomicBool,
    named_right: [AtomicU64; KINDS.len()],
}

static CANARY: Canary = Canary::new();

impl Canary {
    const fn new() -> Self {
        Canary {
            armed: AtomicBool::new(false),
            distrusted: AtomicBool::new(false),
            named_right: [const { AtomicU64::new(0) }; KINDS.len()],
        }
    }

    fn arm(&self) {
        self.armed.store(true, Ordering::Relaxed);
    }

    fn mode(&self, mode: Mode, kind: usize) -> Mode {
        if mode != Mode::On || !self.armed.load(Ordering::Relaxed) {
            mode
        } else if self.distrusted.load(Ordering::Relaxed) {
            Mode::Off
        } else if self.named_right[kind].load(Ordering::Relaxed) < CANARY_PER_KIND {
            Mode::Verify
        } else {
            Mode::On
        }
    }

    /// A pipeline of `kind` checked: whether this is the first wrong name
    /// (the manifest is then dropped).
    fn checked(&self, kind: usize, right: bool) -> bool {
        if !self.armed.load(Ordering::Relaxed) {
            return false;
        }
        if right {
            let n = self.named_right[kind].fetch_add(1, Ordering::Relaxed) + 1;
            if n == CANARY_PER_KIND {
                tracing::info!(kind = KINDS[kind], checked = n, "pipeline warm manifest: the canary found every name right for this kind");
            }
            false
        } else {
            !self.distrusted.swap(true, Ordering::Relaxed)
        }
    }
}

/// The blob's name the manifest has for the title pipeline with `key`.
pub(crate) fn expected(key: &str) -> Option<String> {
    let loaded = MANIFEST.get()?;
    let key = hex16(key)?;
    let name = *state(loaded).entries.get(&key)?;
    Some(to_hex(&name))
}

/// The title pipeline with `key` was made, loaded or passed over under the
/// blob's name `name` (`blobs::take_last_name`). A key or name that is not
/// 32 lower-case hex digits is not kept. A name that holds this run's own
/// static sampler places (`run_own`, `super::samplers::take_run_own`) is not
/// kept either, and drops the key's entry: a later run never reads that blob,
/// and would pass the pipeline over for an older one of another name.
pub(crate) fn note(key: &str, name: Option<String>, run_own: bool) {
    let Some(loaded) = MANIFEST.get() else { return };
    let mut state = state(loaded);
    if described_into(&mut state.entries, key, name.as_deref(), run_own) {
        state.dirty = true;
    }
}

/// [`note`] in `entries`; whether that changed them.
fn described_into(entries: &mut Entries, key: &str, name: Option<&str>, run_own: bool) -> bool {
    if run_own {
        return hex16(key).is_some_and(|key| entries.remove(&key).is_some());
    }
    name.is_some_and(|name| note_into(entries, key, name))
}

/// Puts `key`'s `name` in `entries`; whether that changed them.
fn note_into(entries: &mut Entries, key: &str, name: &str) -> bool {
    let (Some(key), Some(name)) = (hex16(key), hex16(name)) else { return false };
    entries.insert(key, name) != Some(name)
}

/// Drops the entry of the title pipeline with `key`.
pub(crate) fn forget(key: &str) {
    let (Some(loaded), Some(key)) = (MANIFEST.get(), hex16(key)) else { return };
    let mut state = state(loaded);
    if state.entries.remove(&key).is_some() {
        state.dirty = true;
    }
}

/// `verify`: whether the name the pipeline with `key` was described under
/// (`actual`) is the one the manifest has; a mismatch is counted and said.
pub(crate) fn verified(key: &str, expected: &str, actual: Option<&str>, kind: &str) -> bool {
    let right = actual == Some(expected);
    if CANARY.checked(kind_index(kind), right) {
        tracing::warn!(
            pipeline = key,
            expected,
            actual = actual.unwrap_or("none"),
            "pipeline warm manifest: another engine module's manifest names another blob than this one describes; \
             not used this run, written anew"
        );
        if let Some(loaded) = MANIFEST.get() {
            let mut state = state(loaded);
            state.entries.clear();
            state.dirty = true;
        }
    }
    if right {
        return true;
    }
    let n = MISMATCHED.fetch_add(1, Ordering::Relaxed);
    if n < 16 {
        tracing::warn!(
            pipeline = key,
            expected,
            actual = actual.unwrap_or("none"),
            "pipeline warm manifest: an entry names another blob than the pipeline's (LARP_WARM_MANIFEST=verify), it is replaced"
        );
    }
    false
}

/// Writes the manifest if it changed (`blobs::save_created`): the number of
/// entries written, `None` without a manifest or a change. A failed write
/// is tried again at the next save.
pub(crate) fn flush() -> Option<io::Result<usize>> {
    let loaded = MANIFEST.get()?;
    let _one = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let entries: Vec<([u8; 16], [u8; 16])> = {
        let mut state = state(loaded);
        if !state.dirty {
            return None;
        }
        state.dirty = false;
        state.entries.iter().map(|(k, v)| (*k, *v)).collect()
    };
    let count = entries.len();
    let bytes = encode(&loaded.identity, &loaded.engine, entries);
    match write_whole(&loaded.path, &bytes) {
        Ok(()) => {
            tracing::debug!(
                entries = count,
                skipped = SKIPPED.load(Ordering::Relaxed),
                mismatched = MISMATCHED.load(Ordering::Relaxed),
                "pipeline warm manifest: written"
            );
            Some(Ok(count))
        }
        Err(e) => {
            state(loaded).dirty = true;
            Some(Err(e))
        }
    }
}

/// The file's entries and the engine module's hash that wrote it, if it is
/// a manifest of `identity`.
fn decode(bytes: &[u8], identity: &[u8; IDENTITY]) -> Option<(Entries, [u8; ENGINE])> {
    let id_end = MAGIC.len() + IDENTITY;
    if bytes.len() < HEADER || &bytes[..MAGIC.len()] != MAGIC || bytes[MAGIC.len()..id_end] != identity[..] {
        return None;
    }
    let engine: [u8; ENGINE] = bytes[id_end..HEADER].try_into().ok()?;
    let mut entries = Entries::new();
    // `chunks_exact` leaves a torn last record out.
    for record in bytes[HEADER..].chunks_exact(RECORD) {
        let (key, name) = record.split_at(16);
        if let (Ok(key), Ok(name)) = (key.try_into(), name.try_into()) {
            entries.insert(key, name);
        }
    }
    Some((entries, engine))
}

/// The file of `entries` (in sorted order, so that one content is one file).
fn encode(identity: &[u8; IDENTITY], engine: &[u8; ENGINE], mut entries: Vec<([u8; 16], [u8; 16])>) -> Vec<u8> {
    entries.sort_unstable();
    let mut bytes = Vec::with_capacity(HEADER + entries.len() * RECORD);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(identity);
    bytes.extend_from_slice(engine);
    for (key, name) in entries {
        bytes.extend_from_slice(&key);
        bytes.extend_from_slice(&name);
    }
    bytes
}

/// Writes `bytes` to a temporary name beside `path`, renamed over it when
/// whole: the file under `path` is always a whole one.
fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = path.with_file_name(format!("warm-manifest-v2.{}.tmp", std::process::id()));
    let written = File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_data()
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// 32 lower-case hex digits as 16 bytes; `None` for anything else.
fn hex16(text: &str) -> Option<[u8; 16]> {
    let digits = text.as_bytes();
    if digits.len() != 32 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut bytes = [0u8; 16];
    for (byte, pair) in bytes.iter_mut().zip(digits.chunks_exact(2)) {
        *byte = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(bytes)
}

fn to_hex(bytes: &[u8; 16]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(32), |mut text, b| {
        let _ = write!(text, "{b:02x}");
        text
    })
}

/// What a blob's name follows from, beyond the title pipeline's key.
#[derive(Clone)]
struct Parts {
    /// The blobs' folder's own name (adapter, driver and PIX mode, or
    /// vkd3d-proton's host), not the cache's place: a cache copied or moved
    /// elsewhere keeps its manifest ([`scope_of`]).
    dir: Vec<u8>,
    /// The executable's hash (`larp.exe`, a thin host that loads the
    /// engine).
    exe: [u8; 32],
    /// The code a description is made by ([`codegen`]): the translator's
    /// and the description's sources, not the whole engine module.
    codegen: [u8; 32],
    /// The translation's settings ([`translation_settings`]); its sources
    /// are in [`Parts::exe`].
    translation: [u8; 32],
    diagnostics: bool,
    /// The shader replacements (`crate::shader_replace::identity`).
    replacements: [u8; 32],
    /// The NVIDIA driver's version and whether the GPU is a Blackwell
    /// (they choose a replacement's variant).
    driver: Option<u32>,
    blackwell: bool,
    /// What the static samplers' places in a name are this run
    /// (`super::samplers::identity`): the list's, as many of them as were
    /// placed, or unordered.
    samplers: Vec<u8>,
    /// The loaded D3D12 runtime's modules, by their bytes ([`module`]).
    modules: [Vec<u8>; 2],
    /// The `LARP_` and `VKD3D_` variables that may change a description.
    env: Vec<(Vec<u8>, Vec<u8>)>,
}

impl Parts {
    fn identity(&self) -> [u8; IDENTITY] {
        let mut hash = blake3::Hasher::new();
        let mut part = |bytes: &[u8]| {
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        };
        part(VERSION);
        part(&self.dir);
        part(&self.exe);
        part(&self.codegen);
        part(&self.translation);
        part(&[u8::from(self.diagnostics)]);
        part(&self.replacements);
        let mut driver = vec![u8::from(self.driver.is_some())];
        driver.extend_from_slice(&self.driver.unwrap_or(0).to_le_bytes());
        driver.push(u8::from(self.blackwell));
        part(&driver);
        part(&self.samplers);
        for module in &self.modules {
            part(module);
        }
        part(&(self.env.len() as u64).to_le_bytes());
        for (key, value) in &self.env {
            part(key);
            part(value);
        }
        *hash.finalize().as_bytes()
    }
}

/// This run's identity and its engine module's hash, `None` (no manifest)
/// if the executable or the engine module cannot be read.
fn identity_now(dir: &Path) -> Option<([u8; IDENTITY], [u8; ENGINE])> {
    let exe = match exe_hash() {
        Ok(exe) => exe,
        Err(e) => {
            tracing::warn!(error = %e, "pipeline warm manifest: off, the executable cannot be read");
            return None;
        }
    };
    let engine = match engine_hash() {
        Ok(engine) => engine,
        Err(e) => {
            tracing::warn!(error = %e, "pipeline warm manifest: off, the engine module cannot be read");
            return None;
        }
    };
    let host = crate::host::host();
    let parts = Parts {
        dir: scope_of(dir),
        exe,
        codegen: codegen(),
        translation: translation_settings(),
        diagnostics: cfg!(feature = "diagnostics"),
        replacements: crate::shader_replace::identity(),
        driver: host.and_then(|h| h.nvidia_driver_version()),
        blackwell: host.is_some_and(|h| h.is_nvidia_blackwell()),
        // After the host is made: its device primes the samplers.
        samplers: super::samplers::identity(),
        modules: [module("d3d12.dll"), module("D3D12Core.dll")],
        env: blob_env(std::env::vars_os()),
    };
    Some((parts.identity(), engine))
}

/// The larp-gpu sources a host description is made by, beyond the
/// translator (`larp_shader::sources`): the title's pipelines and their
/// shaders (`pipeline.rs`), the description and its blob's name
/// (`pipeline/host.rs`, `blobs.rs`, `rolling.rs`), the static samplers'
/// places, the listed creations read back, the root signatures, the shader cache, the shader replacements, the halves and
/// the view heap's limits. A source a description comes to depend on is to
/// be added here; one left out is caught by the [`Canary`] (a run without
/// the manifest), never by a stale pass over. Not this file: its lists of
/// switches only sort the environment, whose values are in the identity
/// themselves ([`blob_env`]), and a change to what a name follows from
/// changes [`VERSION`].
const DESCRIPTION_SOURCES: [&str; 14] = [
    include_str!("../pipeline.rs"),
    include_str!("host.rs"),
    include_str!("blobs.rs"),
    include_str!("rolling.rs"),
    include_str!("samplers.rs"),
    include_str!("samplers/wine.rs"),
    include_str!("created.rs"),
    include_str!("../root.rs"),
    include_str!("../shader_cache.rs"),
    include_str!("../shader_cache/legacy.rs"),
    include_str!("../shader_replace.rs"),
    include_str!("../halves.rs"),
    include_str!("../descriptor/host.rs"),
    include_str!("../descriptor/host/stripes.rs"),
];

/// The code a description is made by: the translator's sources (the
/// stream the shader cache's key hashes) and [`DESCRIPTION_SOURCES`].
fn codegen() -> [u8; 32] {
    static CODEGEN: OnceLock<[u8; 32]> = OnceLock::new();
    *CODEGEN.get_or_init(|| codegen_of(larp_shader::sources(), &DESCRIPTION_SOURCES))
}

/// [`codegen`] of the streams given, each source length-delimited and each
/// stream counted, so a byte moved between sources or streams changes it.
fn codegen_of(translator: &[&str], description: &[&str]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    for stream in [translator, description] {
        hash.update(&(stream.len() as u64).to_le_bytes());
        for source in stream {
            hash.update(&(source.len() as u64).to_le_bytes());
            hash.update(source.as_bytes());
        }
    }
    *hash.finalize().as_bytes()
}

/// The settings a translation runs with, as the shader cache's identity
/// takes them in: `build` in `crate::shader_cache` hashes the translator's
/// sources (`larp_shader::sources`), its own source,
/// the loop limit (`larp_shader::emit::loop_limit`), the view heap's null
/// slot (`view_heap_limit`) and the end of the title's slots there
/// (`view_title_limit`), whether the host runs waves of 32
/// (`host_uses_wave32`), the host's float lowering mode
/// (`host_float_bits`), whether the host is NVIDIA's (`host_nvidia`),
/// every switch a translation reads
/// (`larp_shader::SWITCHES`) and the clean-up passes (`shader_opt`). This
/// hashes the same settings, by the same accessors, the switches by name
/// whatever their prefix, so none is left to [`blob_env`]; the sources and
/// that file are in [`codegen`]. Not `build`'s hash itself: that file is left as it is.
/// An input added to `build` is to be added here.
fn translation_settings() -> [u8; 32] {
    translation_settings_for(larp_shader::emit::host_float_bits())
}

/// [`translation_settings`], with the host's float bits given so a test can
/// prove they change the identity.
fn translation_settings_for(float_bits: u32) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&larp_shader::emit::loop_limit().to_le_bytes());
    // The view heap's limits follow from the host's regions, known once
    // they are probed (as the shader cache's identity probes them).
    crate::descriptor::host::probe_view_limit();
    hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
    hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
    // `LARP_HOST_FLOAT`: the shader cache hashes it, so a warm entry made
    // under another mode must not be reused.
    hash.update(&float_bits.to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);
    hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
    hash.update(&(larp_shader::SWITCHES.len() as u64).to_le_bytes());
    for name in larp_shader::SWITCHES {
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        match larp_core::switch::var_os(name) {
            Some(value) => {
                let value = value.as_encoded_bytes();
                hash.update(&[1]);
                hash.update(&(value.len() as u64).to_le_bytes());
                hash.update(value);
            }
            None => {
                hash.update(&[0]);
            }
        }
    }
    *hash.finalize().as_bytes()
}

fn exe_hash() -> io::Result<[u8; 32]> {
    let file = File::open(std::env::current_exe()?)?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(file)?;
    Ok(*hash.finalize().as_bytes())
}

/// The bytes of the module this code is linked into (`larp_engine.dll` in
/// a release, the test binary in a test), hashed.
fn engine_hash() -> io::Result<[u8; 32]> {
    module_bytes(&engine_path()?)
}

/// The path of the module this code is linked into.
fn engine_path() -> io::Result<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
        GetModuleHandleExW,
    };
    const ROOM: usize = 32_768;
    let mut module = std::ptr::null_mut();
    // SAFETY: an address inside this module; the handle is not counted, the
    // module holds this code and outlives the call.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            engine_path as *const () as *const u16,
            &mut module,
        )
    };
    if found == 0 || module.is_null() {
        return Err(io::Error::last_os_error());
    }
    let mut path = vec![0u16; ROOM];
    // SAFETY: a module's handle and a buffer of the length given.
    let length = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), ROOM as u32) } as usize;
    match path.get(..length).filter(|p| !p.is_empty() && p.len() < ROOM) {
        Some(path) => Ok(PathBuf::from(OsString::from_wide(path))),
        None => Err(io::Error::other("the engine module's path is not known")),
    }
}

/// What of the blobs' folder goes in the identity: its own name, which
/// holds the scope (adapter, driver, PIX, vkd3d-proton's host); the folders
/// above it are only where the cache is kept.
fn scope_of(dir: &Path) -> Vec<u8> {
    dir.file_name().unwrap_or(dir.as_os_str()).as_encoded_bytes().to_vec()
}

/// The loaded module `name`: the bytes of its file, or that it is not
/// loaded. Not its path: batch runs load the D3D12 runtime from a copy of
/// their own, the same runtime.
fn module(name: &str) -> Vec<u8> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const ROOM: usize = 32_768;
    let mut out = name.as_bytes().to_vec();
    let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
    // SAFETY: a terminated name; no reference is taken.
    let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
    if handle.is_null() {
        out.extend_from_slice(b": not loaded");
        return out;
    }
    let mut path = vec![0u16; ROOM];
    // SAFETY: a module's handle and a buffer of the length given.
    let length = unsafe { GetModuleFileNameW(handle, path.as_mut_ptr(), ROOM as u32) } as usize;
    // The whole buffer: a path cut short.
    let Some(path) = path.get(..length).filter(|p| !p.is_empty() && p.len() < ROOM) else {
        out.extend_from_slice(b": no path");
        return out;
    };
    let path = PathBuf::from(OsString::from_wide(path));
    loaded_module(out, module_bytes(&path))
}

/// [`module`]'s part for a loaded module whose file hashed to `bytes`.
fn loaded_module(mut out: Vec<u8>, bytes: io::Result<[u8; 32]>) -> Vec<u8> {
    out.extend_from_slice(b": loaded");
    match bytes {
        Ok(identity) => {
            out.push(1);
            out.extend_from_slice(&identity);
        }
        Err(e) => {
            out.push(0);
            out.extend_from_slice(format!(" unreadable {:?}", e.kind()).as_bytes());
        }
    }
    out
}

/// The bytes of the file at `path`, hashed: a replaced module changes this
/// even when its size and modification time are put back.
fn module_bytes(path: &Path) -> std::io::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(&mut file)?;
    Ok(*hash.finalize().as_bytes())
}

/// Whether the variable `key` may change what a pipeline is described as.
fn affects_blobs(key: &OsStr) -> bool {
    let key = key.to_string_lossy().to_ascii_uppercase();
    (key.starts_with("LARP_") || key.starts_with("VKD3D_"))
        && !RUNTIME_ONLY.contains(&key.as_str())
        && !PLACES.contains(&key.as_str())
        && !RUNTIME_ONLY_PREFIXES.iter().any(|prefix| key.starts_with(prefix))
}

/// Those of `vars` that [`affects_blobs`], sorted by name and value.
fn blob_env(vars: impl Iterator<Item = (OsString, OsString)>) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut env: Vec<_> = vars
        .filter(|(key, _)| affects_blobs(key))
        .map(|(key, value)| (key.as_encoded_bytes().to_vec(), value.as_encoded_bytes().to_vec()))
        .collect();
    env.sort();
    env
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts() -> Parts {
        Parts {
            dir: b"blobs-windows-v1-x".to_vec(),
            exe: [1; 32],
            codegen: [4; 32],
            translation: [2; 32],
            diagnostics: false,
            replacements: [3; 32],
            driver: Some(61664),
            blackwell: false,
            samplers: b"title places".to_vec(),
            modules: [b"d3d12.dll: C:/w/d3d12.dll".to_vec(), b"D3D12Core.dll: not loaded".to_vec()],
            env: vec![(b"LARP_X".to_vec(), b"1".to_vec())],
        }
    }

    #[test]
    fn a_host_float_mode_changes_the_translation_identity() {
        // `shader_cache::build` hashes the same bits; a warm entry made under
        // one mode must not be reused under another.
        assert_ne!(translation_settings_for(0), translation_settings_for(1));
        assert_ne!(translation_settings_for(1), translation_settings_for(0b111));
        assert_eq!(translation_settings_for(0b101), translation_settings_for(0b101));
    }

    /// A copy of the runtime elsewhere (a batch run's own `bin\\D3D12`) is
    /// the same runtime; other bytes are not.
    #[test]
    fn a_loaded_module_is_its_bytes_wherever_it_is() {
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-module-copy-{}-{nonce}", std::process::id()));
        let (a, b) = (root.join("run-a").join("D3D12Core.dll"), root.join("run-b").join("D3D12Core.dll"));
        for path in [&a, &b] {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"runtime").unwrap();
        }
        let part = |path: &Path| loaded_module(b"D3D12Core.dll".to_vec(), module_bytes(path));
        assert_eq!(part(&a), part(&b));
        std::fs::write(&b, b"runtime2").unwrap();
        assert_ne!(part(&a), part(&b));
        let missing = loaded_module(b"D3D12Core.dll".to_vec(), module_bytes(&root.join("none.dll")));
        assert_ne!(part(&a), missing);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_module_is_identified_by_its_bytes() {
        // A replaced module with the same size and time must change this.
        let dir = std::env::temp_dir().join(format!("larp-module-bytes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("module.dll");
        std::fs::write(&path, b"abcd").unwrap();
        let first = module_bytes(&path).unwrap();
        let before = std::fs::metadata(&path).unwrap();
        std::fs::write(&path, b"abce").unwrap();
        // The point of the test: the bytes change, the size and the time do
        // not, so the old path/size/mtime identity would not see it.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(before.modified().unwrap())
            .unwrap();
        let after = std::fs::metadata(&path).unwrap();
        assert_eq!(after.len(), before.len());
        assert_eq!(after.modified().unwrap(), before.modified().unwrap());
        let second = module_bytes(&path).unwrap();
        assert_ne!(first, second);
        std::fs::write(&path, b"abcd").unwrap();
        assert_eq!(first, module_bytes(&path).unwrap());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn every_part_changes_the_identity() {
        type Flip = fn(&mut Parts);
        let flips: [(&str, Flip); 16] = [
            ("dir", |p| p.dir.push(b'2')),
            ("exe", |p| p.exe[31] ^= 1),
            ("codegen", |p| p.codegen[0] ^= 1),
            ("translation settings", |p| p.translation[0] ^= 1),
            ("diagnostics", |p| p.diagnostics = true),
            ("replacements", |p| p.replacements[5] ^= 1),
            ("driver version", |p| p.driver = Some(61665)),
            ("driver unknown", |p| p.driver = None),
            ("blackwell", |p| p.blackwell = true),
            // The static samplers' places: part of the list, or no order kept.
            ("samplers in part", |p| {
                p.samplers.extend(25u32.to_le_bytes())
            }),
            ("samplers unordered", |p| p.samplers = b"unordered".to_vec()),
            ("d3d12", |p| p.modules[0].push(b'!')),
            ("d3d12core", |p| p.modules[1] = b"D3D12Core.dll: C:/w/D3D12Core.dll".to_vec()),
            ("env value", |p| p.env[0].1 = b"2".to_vec()),
            ("env added", |p| p.env.push((b"VKD3D_CONFIG".to_vec(), b"fault".to_vec()))),
            // Length prefixes: moving a byte between parts is a change.
            ("env split", |p| p.env[0] = (b"LARP_X1".to_vec(), Vec::new())),
        ];
        let base = parts().identity();
        assert_eq!(base, parts().identity(), "deterministic");
        let mut seen = std::collections::HashSet::from([base]);
        for (name, flip) in flips {
            let mut p = parts();
            flip(&mut p);
            assert!(seen.insert(p.identity()), "{name} did not change the identity");
        }
    }

    #[test]
    fn the_environment_leaves_out_runtime_knobs() {
        let vars = [
            "LARP_PRELOAD", "LARP_PRELOAD_FLUSH_S", "LARP_KEEP_GRAPHICS_PIPELINES", "LARP_KEEP_DRAWN_PIPELINES",
            "LARP_KEEP_WORLD_LOAD", "LARP_QUAD_PREWARM", "LARP_QUAD_VARIANT_WAIT", "LARP_PIPELINE_BLOBS_MEMORY_MB",
            "LARP_PIPELINE_WAIT_MS", "LARP_PIPELINE_HOLD_PRIORITY", "LARP_WORKER_STACK_MB", "LARP_LOG",
            "LARP_LOG_FILE", "LARP_CARD_TIMES", "LARP_WARM_MANIFEST", "LARP_DSP_REVERB",
            "LARP_SUBRENDER_WORKERS", "larp_log", "PATH", "LARPX",
            "LARP_SHADER_REPLACE", "VKD3D_CONFIG", "LARP_PRELOADX", "Larp_Pipeline_Blobs",
        ];
        let env = blob_env(vars.iter().rev().map(|k| (OsString::from(k), OsString::from("v"))));
        let names: Vec<&[u8]> = env.iter().map(|(k, _)| k.as_slice()).collect();
        assert_eq!(names, [&b"LARP_PRELOADX"[..], b"Larp_Pipeline_Blobs", b"VKD3D_CONFIG"]);
    }

    #[test]
    fn changing_runtime_knobs_reuses_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), &[0; ENGINE], vec![(name(1), name(2))]);
        for (key, value) in [
            ("LARP_TRACY_FINE", "1"),
            ("LARP_TRACY_WAIT", "10"),
            ("LARP_DSP_REVERB", "0"),
            ("LARP_SUBRENDER_WORKERS", "6"),
            ("LARP_BENCH_ROUTE", "reflections"),
            ("LARP_BENCH_SCENE_FILE", "D:\\scenes\\mine.ini"),
            ("LARP_BENCH_FRAME_LOCK", "60"),
        ] {
            let mut recording = base.clone();
            recording.env.extend(blob_env([(OsString::from(key), OsString::from(value))].into_iter()));
            let (entries, _) = decode(&bytes, &recording.identity())
                .unwrap_or_else(|| panic!("{key} invalidated the manifest"));
            assert_eq!(entries.get(&name(1)), Some(&name(2)));
        }
    }

    /// The stall, stack-dump and watchdog switches only change what a run
    /// reports or whether the title's watchdog may end it, so turning one on
    /// for a diagnostic run keeps the normal run's manifest, and the other
    /// way round. A description input still changes the identity.
    #[test]
    fn diagnostic_switches_keep_the_warm_manifest() {
        let with = |extra: Option<(&str, &str)>| {
            let mut p = parts();
            let vars = [("LARP_SHADER_REPLACE", "1")].into_iter().chain(extra);
            p.env = blob_env(vars.map(|(k, v)| (OsString::from(k), OsString::from(v))));
            p.identity()
        };
        let base = with(None);
        for (key, value) in [
            ("LARP_STALL_S", "20"),
            ("LARP_STALL_S", "0"),
            ("LARP_STACKS", "10,60"),
            ("LARP_STACKS_AT_KILL", "1"),
            ("LARP_TITLE_WATCHDOG", "0"),
        ] {
            assert_eq!(with(Some((key, value))), base, "{key}={value} changed the identity");
        }
        assert_ne!(with(Some(("LARP_RESOLUTION", "3840x2160"))), base);
    }

    /// No runtime knob, by name or prefix, leaves out of the identity a
    /// variable a blob's name follows from: the translator's switches or the
    /// blobs' own switch. (The shader replacements are in it by their files,
    /// `Parts::replacements`, not by their folder's path, a place.)
    #[test]
    fn runtime_knobs_never_name_a_description_input() {
        let inputs = larp_shader::SWITCHES.iter().copied().chain(["LARP_PIPELINE_BLOBS"]);
        for input in inputs {
            assert!(affects_blobs(OsStr::new(input)), "{input} is left out of the identity");
            assert!(!RUNTIME_ONLY.contains(&input), "{input} is listed as runtime-only");
        }
        for knob in RUNTIME_ONLY {
            assert!(!affects_blobs(OsStr::new(knob)), "{knob}");
        }
        for place in PLACES {
            assert!(!affects_blobs(OsStr::new(place)), "{place}");
        }
    }

    /// A run with its data, captures and input script somewhere else (as a
    /// test harness or a second install does) keeps the manifest.
    #[test]
    fn moving_larps_own_folders_reuses_the_warm_manifest() {
        let base = parts();
        let bytes = encode(&base.identity(), &[0; ENGINE], vec![(name(1), name(2))]);
        let mut moved = base.clone();
        moved.env.extend(blob_env(
            [
                ("LARP_DATA_DIR", "D:\\runs\\a\\data"),
                ("LARP_CAPTURE", "\"D:\\runs\\a\\cap\""),
                ("LARP_INPUT_SCRIPT", "0:A;3:A"),
                ("LARP_DLSS_PATH", "D:\\dlss"),
                // A batch run's own copies of the replacements and the engine.
                ("LARP_SHADER_REPLACE", "D:\\runs\\a\\bin\\shader-replace"),
                ("LARP_ENGINE_DLL", "D:\\runs\\a\\bin\\larp_engine.dll"),
            ]
            .into_iter()
            .map(|(k, v)| (OsString::from(k), OsString::from(v))),
        ));
        let (entries, _) = decode(&bytes, &moved.identity()).expect("a folder invalidated the manifest");
        assert_eq!(entries.get(&name(1)), Some(&name(2)));
        // The replacements' files still do.
        let mut replaced = base.clone();
        replaced.replacements[0] ^= 1;
        assert!(decode(&bytes, &replaced.identity()).is_none());
    }

    /// The menu hold's warm start (SCR-1550, HOME-2878): 89,696 listed
    /// pipelines, all but the \~8k kept resident made only for their blob,
    /// every blob on disk. Each was described (translated, its root
    /// signature and host description made) to learn its blob's name,
    /// because no run's manifest ever held a name; with the names noted the
    /// next start passes every blob-only one over from the manifest.
    #[test]
    fn a_warm_start_of_89696_pipelines_passes_every_blob_only_one_over() {
        const LISTED: u32 = 89_696;
        let hex = |tag: &str, i: u32| {
            let digest = blake3::hash(format!("{tag}{i}").as_bytes());
            to_hex(digest.as_bytes()[..16].try_into().unwrap())
        };
        let keys: Vec<String> = (0..LISTED).map(|i| hex("key", i)).collect();
        let names: Vec<String> = (0..LISTED).map(|i| hex("blob", i)).collect();

        // Before: every pass over reached `note` with no name.
        let mut before = Entries::new();
        for key in &keys {
            assert!(!described_into(&mut before, key, None, false));
        }
        assert!(before.is_empty());
        let normal = keys
            .iter()
            .filter(|key| {
                let listed = hex16(key).is_some_and(|k| before.contains_key(&k));
                warm_decision(Mode::On, true, listed, listed) == Warm::Normal
            })
            .count();
        assert_eq!(normal, LISTED as usize, "without names every pipeline is described");

        // After: the run that passed them over named each blob.
        let mut after = Entries::new();
        for (key, name) in keys.iter().zip(&names) {
            assert!(described_into(&mut after, key, Some(name), false));
        }
        let identity = parts().identity();
        let bytes = encode(&identity, &[0; ENGINE], after.into_iter().collect());
        let began = std::time::Instant::now();
        let (read, _) = decode(&bytes, &identity).expect("this build's manifest");
        let decoded = began.elapsed();
        let began = std::time::Instant::now();
        let mut skipped = 0u32;
        for (key, name) in keys.iter().zip(&names) {
            let expected = hex16(key).and_then(|k| read.get(&k)).map(to_hex);
            assert_eq!(expected.as_deref(), Some(name.as_str()));
            if warm_decision(Mode::On, true, expected.is_some(), true) == Warm::Skip {
                skipped += 1;
            }
        }
        let decided = began.elapsed();
        assert_eq!(skipped, LISTED);
        eprintln!(
            "warm manifest: {LISTED} pipelines, file {} bytes, read in {:.1} ms, all passed over in {:.1} ms",
            bytes.len(),
            decoded.as_secs_f64() * 1e3,
            decided.as_secs_f64() * 1e3
        );
        assert!(decoded + decided < std::time::Duration::from_secs(5));
    }

    #[test]
    fn a_cache_copied_elsewhere_keeps_its_manifest_but_another_scope_does_not() {
        let at = |dir: &str| {
            let mut p = parts();
            p.dir = scope_of(Path::new(dir));
            p.identity()
        };
        let home = at("C:\\larp\\cache\\pipelines\\blobs-windows-v1-3c49-002000000010084c-plain-so1");
        let copied = at("D:\\larp-ab\\scr1550\\cache\\pipelines\\blobs-windows-v1-3c49-002000000010084c-plain-so1");
        assert_eq!(home, copied, "copying the cache to another folder dropped its manifest");
        let other = at("C:\\larp\\cache\\pipelines\\blobs-windows-v1-3c49-002000000010084c-plain-so0");
        assert_ne!(home, other, "another scope's folder kept the manifest");
    }

    #[test]
    fn the_engine_is_the_module_this_code_is_linked_into() {
        // In a test that module is the test binary itself; in a release it
        // is `larp_engine.dll`, not the `larp.exe` host that loads it.
        let engine = engine_path().expect("the engine module's path");
        let exe = std::env::current_exe().unwrap();
        assert_eq!(
            engine.file_name().map(|n| n.to_ascii_lowercase()),
            exe.file_name().map(|n| n.to_ascii_lowercase())
        );
        assert_eq!(engine_hash().unwrap(), engine_hash().unwrap());
        assert_eq!(engine_hash().unwrap(), module_bytes(&exe).unwrap());
    }

    fn name(n: u8) -> [u8; 16] {
        [n; 16]
    }

    #[test]
    fn the_file_round_trips_and_reads_safely() {
        let identity = [7u8; IDENTITY];
        let engine = [5u8; ENGINE];
        let entries = vec![(name(1), name(2)), (name(3), name(4)), (name(5), name(6))];
        let bytes = encode(&identity, &engine, entries.clone());
        assert_eq!(bytes.len(), HEADER + 3 * RECORD);
        let expected: Entries = entries.iter().copied().collect();
        assert_eq!(decode(&bytes, &identity), Some((expected.clone(), engine)));
        // Sorted: one content is one file.
        assert_eq!(bytes, encode(&identity, &engine, entries.iter().rev().copied().collect()));
        // The engine module that wrote it is read back, and is not the identity.
        let other = encode(&identity, &[6u8; ENGINE], entries.clone());
        assert_eq!(decode(&other, &identity), Some((expected.clone(), [6u8; ENGINE])));

        // A torn last record is left out.
        let mut torn = bytes.clone();
        torn.extend_from_slice(&[9; RECORD - 1]);
        assert_eq!(decode(&torn, &identity), Some((expected.clone(), engine)));

        // Another build's, another format's, or no manifest at all.
        assert_eq!(decode(&bytes, &[8u8; IDENTITY]), None);
        let mut magic = bytes.clone();
        magic[0] ^= 1;
        assert_eq!(decode(&magic, &identity), None);
        assert_eq!(decode(&bytes[..HEADER - 1], &identity), None);
        assert_eq!(decode(&bytes[..HEADER], &identity), Some((Entries::new(), engine)));

        // Of two records of one key, the later wins.
        let mut twice = bytes.clone();
        twice.extend_from_slice(&name(3));
        twice.extend_from_slice(&name(9));
        assert_eq!(decode(&twice, &identity).unwrap().0.get(&name(3)), Some(&name(9)));

        // Written whole and read back.
        let nonce = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-manifest-test-{}-{nonce}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(FILE);
        write_whole(&path, &bytes).unwrap();
        write_whole(&path, &twice).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), twice);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no temporary file left");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_32_hex_digit_keys_and_names_are_kept() {
        let key = "0123456789abcdef0123456789abcdef";
        let name = "fedcba9876543210fedcba9876543210";
        assert_eq!(hex16(key).map(|b| to_hex(&b)).as_deref(), Some(key));
        let mut entries = Entries::new();
        assert!(note_into(&mut entries, key, name));
        assert!(!note_into(&mut entries, key, name), "the same entry is no change");
        for bad in [
            "",
            "abc",
            "0123456789abcdef0123456789abcde",
            "0123456789abcdef0123456789abcdef0",
            "0123456789ABCDEF0123456789abcdef",
            "0123456789abcdef0123456789abcdeg",
            "0123456789abcdef0123456789abcdé",
        ] {
            assert_eq!(hex16(bad), None, "{bad:?}");
            assert!(!note_into(&mut entries, bad, name));
            assert!(!note_into(&mut entries, key, bad));
        }
        assert_eq!(entries.len(), 1);
        assert_eq!(entries.get(&hex16(key).unwrap()).map(to_hex).as_deref(), Some(name));
    }

    /// A name with this run's own static sampler places (`super::samplers`)
    /// is never kept: the next run would find this run's blob on disk under
    /// it and pass over a pipeline whose name by then is another.
    #[test]
    fn a_name_of_this_runs_own_is_never_kept_and_drops_the_entry() {
        let key = "0123456789abcdef0123456789abcdef";
        let name = "fedcba9876543210fedcba9876543210";
        let later = "00112233445566778899aabbccddeeff";
        let mut entries = Entries::new();
        assert!(!described_into(&mut entries, key, Some(name), true), "nothing to drop");
        assert!(entries.is_empty());
        assert!(described_into(&mut entries, key, Some(name), false));
        assert!(!described_into(&mut entries, key, None, false), "no name leaves the entry");
        assert_eq!(entries.get(&hex16(key).unwrap()).map(to_hex).as_deref(), Some(name));
        // Described again under this run's own name: the older entry goes.
        assert!(described_into(&mut entries, key, Some(later), true));
        assert!(entries.is_empty());
        assert!(!described_into(&mut entries, key, None, true));
        assert!(!described_into(&mut entries, "not a key", Some(name), true));
    }

    #[test]
    fn the_decision_passes_over_only_a_listed_blob_only_pipeline_on_disk() {
        for mode in [Mode::Off, Mode::On, Mode::Verify] {
            for warming in [false, true] {
                for listed in [false, true] {
                    for on_disk in [false, true] {
                        let expected = match (mode, warming && listed && on_disk) {
                            (Mode::On, true) => Warm::Skip,
                            (Mode::Verify, true) => Warm::Verify,
                            _ => Warm::Normal,
                        };
                        assert_eq!(
                            warm_decision(mode, warming, listed, on_disk),
                            expected,
                            "{mode:?} warming={warming} listed={listed} on_disk={on_disk}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_switch_reads_off_verify_and_on() {
        let mode = |value: Option<&str>| parse_mode(value.map(OsStr::new));
        for off in ["0", "off", "OFF", " false ", "no", "No", "0\r"] {
            assert_eq!(mode(Some(off)), Mode::Off, "{off:?}");
        }
        assert_eq!(mode(Some("verify")), Mode::Verify);
        assert_eq!(mode(Some(" Verify")), Mode::Verify);
        for on in [None, Some("1"), Some(""), Some(" "), Some("on"), Some("TRUE"), Some("yes")] {
            assert_eq!(mode(on), Mode::On, "{on:?}");
        }
        // Not one of the words: warned of, and on.
        for bogus in ["2", "disabled", "verify-all", "\"0\""] {
            assert_eq!(mode(Some(bogus)), Mode::On, "{bogus:?}");
        }
    }

    #[test]
    fn manifest_affecting_names_affect_blobs() {
        for name in MANIFEST_AFFECTING {
            assert!(affects_blobs(OsStr::new(name)), "{name} is listed as manifest-affecting but affects_blobs skips it");
        }
    }

    /// Any change to what a description is made by, the translator's
    /// stream or one of the description's sources, is another identity; a
    /// build that changes neither keeps it whatever else it changes.
    #[test]
    fn any_change_to_the_pipeline_code_changes_the_identity_and_nothing_else_does() {
        let translator = larp_shader::sources();
        let description: Vec<&str> = DESCRIPTION_SOURCES.to_vec();
        let base = codegen_of(translator, &description);
        assert_eq!(base, codegen(), "codegen() is the translator's stream and the description's sources");
        assert_eq!(base, codegen_of(translator, &description), "deterministic");
        let mut seen = std::collections::HashSet::from([base]);
        for i in 0..translator.len() {
            let edited = format!("{} ", translator[i]);
            let mut t = translator.to_vec();
            t[i] = &edited;
            assert!(seen.insert(codegen_of(&t, &description)), "translator source {i} did not change it");
        }
        for i in 0..description.len() {
            let edited = format!("{} ", description[i]);
            let mut d = description.clone();
            d[i] = &edited;
            assert!(seen.insert(codegen_of(translator, &d)), "description source {i} did not change it");
        }
        // A source moved from one stream to the other is a change.
        let mut t = translator.to_vec();
        let moved = t.pop().unwrap();
        let mut d = vec![moved];
        d.extend(description.iter().copied());
        assert!(seen.insert(codegen_of(&t, &d)));
        // And through the identity.
        let mut p = parts();
        p.codegen = codegen_of(translator, &description);
        let mut q = p.clone();
        q.codegen = codegen_of(&t, &d);
        assert_ne!(p.identity(), q.identity());
        // The description's sources include the shader cache's own source,
        // whose bytes are in its key (the key stream HOME-3015 checks).
        assert!(DESCRIPTION_SOURCES.contains(&include_str!("../shader_cache.rs")));
        assert!(DESCRIPTION_SOURCES.contains(&include_str!("host.rs")));
        let distinct: std::collections::HashSet<&str> = DESCRIPTION_SOURCES.iter().copied().collect();
        assert_eq!(distinct.len(), DESCRIPTION_SOURCES.len(), "no source listed twice");
    }

    #[test]
    fn another_engines_manifest_is_checked_per_kind_before_it_passes_anything_over() {
        // Not armed (this engine wrote it, or no manifest): the mode as set.
        let c = Canary::new();
        for mode in [Mode::Off, Mode::On, Mode::Verify] {
            assert_eq!(c.mode(mode, 0), mode);
        }
        assert!(!c.checked(0, false), "a check without a canary drops nothing");

        let c = Canary::new();
        c.arm();
        for kind in 0..KINDS.len() {
            assert_eq!(c.mode(Mode::On, kind), Mode::Verify);
        }
        assert_eq!(c.mode(Mode::Off, 0), Mode::Off);
        assert_eq!(c.mode(Mode::Verify, 0), Mode::Verify);
        for n in 0..CANARY_PER_KIND {
            assert_eq!(c.mode(Mode::On, 0), Mode::Verify, "after {n}");
            assert!(!c.checked(0, true));
        }
        // Compute is trusted; the other kinds are still checked.
        assert_eq!(c.mode(Mode::On, 0), Mode::On);
        assert_eq!(c.mode(Mode::On, 1), Mode::Verify);
        assert_eq!(c.mode(Mode::On, 2), Mode::Verify);
        // One wrong name drops it for every kind, said once.
        assert!(c.checked(2, false));
        assert!(!c.checked(1, false));
        for kind in 0..KINDS.len() {
            assert_eq!(c.mode(Mode::On, kind), Mode::Off);
        }
        assert_eq!(kind_index("compute"), 0);
        assert_eq!(kind_index("graphics"), 1);
        assert_eq!(kind_index("mesh"), 2);
    }
}
