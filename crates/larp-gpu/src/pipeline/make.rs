//! Host pipelines are made by workers, from the start on: every pipeline
//! the list of an earlier run names ([`listed`], `super::created`) and
//! every one the title creates is queued at once, and the title is kept at
//! its menu until the queue is empty ([`holding_input`]), with the count
//! across the top of the picture ([`progress`]). Translating a shader and
//! the host driver's compile take from milliseconds to seconds each, and
//! the title draws with any of its 84,000 pipelines with no word before:
//! made at the first draw, each held the title's thread for its making
//! (one run: 1,050 first uses in 19 minutes of driving, 809 made by
//! title threads).
//!
//! A draw or dispatch whose pipeline is still not made (a first run has no
//! list, and the title creates its second batch 23 s before its world)
//! asks for it ahead of the queue and waits ([`ready`]).
//!
//! By default, a graphics pipeline made before any draw asked for it is released as
//! soon as it is made ([`Pending::make`]): what its making leaves is its
//! cached blob on disk (`super::blobs`), compiled if the host had none or
//! refused the one it had, and the first draw with it makes it again from
//! that blob, in milliseconds, on the thread that asks ([`claim`]). Kept
//! alive, each of the 95,000 held its own cache of the driver's code and
//! its SPIR-V in the host's memory for the whole run (11.7 GB resident in
//! one run, the size of the blobs on disk), for the few thousand a
//! session draws with. Set `keep_graphics_pipelines = on` or
//! `LARP_KEEP_GRAPHICS_PIPELINES=1` to retain those pipelines through first use.
//!
//! A compute pipeline is kept from its making on, as the title holds its
//! own: it creates each of its few thousand before its world. They are the
//! slowest to make again from a blob, a thread that dispatches with one not
//! made makes it itself, and a dispatch dropped meanwhile loses what later
//! passes and frames read ([`Pending::lasting`]).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{BuildMode, GraphicsState, HostPipeline};

/// Atomic mirror of `Pending::made` for lock-free `is_made` / `peek` fast paths.
const MADE_NONE: u8 = 0;
const MADE_SOME: u8 = 1;
const MADE_FAILED: u8 = 2;

/// Rolling background upgrade queue tiers (`Pending::rolling_state`):
/// higher numbers preempt lower numbers within the lowest-priority rolling lane.
const ROLLING_NONE: u8 = 0;
const ROLLING_LONG_TAIL: u8 = 1;
const ROLLING_MESH_COMPUTE: u8 = 2;
const ROLLING_DRAWN: u8 = 3;
/// Compute pipelines dispatched (or drawn-before, or `CS_HOT`): upgraded
/// first, `CS_HOT` shaders ahead of the rest ([`take_active_compute`]).
const ROLLING_ACTIVE_COMPUTE: u8 = 4;
const ROLLING_UPGRADING: u8 = 5;

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    /// The worker making it now, as its index plus one; 0 while no worker
    /// is (the worker sets it when it takes it and clears it when done):
    /// whose priority a thread that waits for it raises ([`boost_maker`]).
    maker: AtomicU32,
    made_state: AtomicU8,
    made: Mutex<Option<Option<Arc<HostPipeline>>>>,
    /// Changes (to a value no other pipeline ever had) with every change of
    /// `made`: what a recording's cache of host pipelines (`ReadyCache`)
    /// checks an entry by, lock-free.
    made_epoch: AtomicU64,
    /// Monotonic tick of the last draw/dispatch that used this pipeline.
    last_used: AtomicU64,
    /// Frame number of the last draw/dispatch/creation that used this pipeline.
    last_frame: AtomicU64,
    /// Whether this pipeline is currently tracked in [`RESIDENT`].
    in_resident: AtomicBool,
    /// What identifies it across runs (shader containers and state).
    key: String,
    /// The frame a draw or dispatch first asked for it in ([`first_ask`]).
    asked: AtomicU64,
    /// Whether a draw or dispatch has already noted this pipeline in
    /// `drawn-pipelines.txt` / `quad-pipelines.txt` ([`ready`]). Kept separate
    /// from [`asked`] so speculative [`ask_ahead`] keeps the pipeline resident
    /// once made without recording it until an actual draw asks for it.
    noted: AtomicBool,
    /// Created by the title during live gameplay (after render phases built)
    /// and therefore retained resident instead of released via
    /// [`release_if_unasked`].
    retain_in_play: AtomicBool,
    /// Currently counted against [`KEPT_PROACTIVE_MESH`].
    proactive_mesh: AtomicBool,
    /// It was made with nothing asking for it and released
    /// ([`Pending::make`]): the title's creation of it queues it no more
    /// ([`queue`]), the first draw or dispatch with it does.
    warmed: AtomicBool,
    /// Draws and dispatches dropped while it was being made: how many, the
    /// first and the last frame ([`note_dropped`]).
    #[cfg(feature = "diagnostics")]
    dropped: Mutex<Option<(u64, u64, u64)>>,
    /// First title frame in which a budgeted wait (`LARP_PIPELINE_WAIT_MS`)
    /// dropped a draw with this pipeline (`u64::MAX` while never dropped).
    /// Tracking the frame instead of a boolean prevents same-frame repeats
    /// (including zero-budget returns) from escalating immediately into an
    /// unbounded `wait_for` / inline `claim()` while a worker is building the
    /// PSO, while preserving next-frame full-wait protection (#335) for
    /// non-mesh graphics pipelines.
    dropped_frame: AtomicU64,
    /// Serving an ABI-compatible old-gen PSO (or passed over during warming via
    /// old-gen `.plib` fallback) and awaiting background upgrade to new DXIL.
    rolling_stale: AtomicBool,
    /// Current tier in the lowest-priority rolling background upgrade lane
    /// (`ROLLING_NONE` .. `ROLLING_UPGRADING`).
    rolling_state: AtomicU8,
    /// Whether this pipeline was counted in `ROLLING_DRAWN_QUEUED`.
    rolling_counted_drawn: AtomicBool,
    /// Draws and dispatches that used it while it awaited a rolling upgrade
    /// ([`ready`]): lock-free, and the order the drawn rolling tier upgrades in
    /// (hottest first, [`take_hottest`]).
    rolling_hits: AtomicU64,
    /// The quad mask variant of this one's pipeline ([`Pending::quad_of`]),
    /// made with its graphics state.
    base: Option<Arc<Pending>>,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let key = key_of(shaders.iter().map(|s| (s.stage, s.hash.as_str())), graphics.as_deref());
        Pending {
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            maker: AtomicU32::new(0),
            made_state: AtomicU8::new(MADE_NONE),
            made: Mutex::new(None),
            made_epoch: AtomicU64::new(next_made_epoch()),
            last_used: AtomicU64::new(0),
            last_frame: AtomicU64::new(0),
            in_resident: AtomicBool::new(false),
            key,
            asked: AtomicU64::new(u64::MAX),
            noted: AtomicBool::new(false),
            retain_in_play: AtomicBool::new(false),
            proactive_mesh: AtomicBool::new(false),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_frame: AtomicU64::new(u64::MAX),
            rolling_stale: AtomicBool::new(false),
            rolling_state: AtomicU8::new(ROLLING_NONE),
            rolling_counted_drawn: AtomicBool::new(false),
            rolling_hits: AtomicU64::new(0),
            base: None,
        }
    }

    /// What the quad mask variant of `base`'s host pipeline is made from
    /// (`super::quad_pipeline`): the same shaders and graphics state, and a key
    /// of its own.
    pub(crate) fn quad_of(base: &Arc<Pending>) -> Pending {
        Pending {
            shaders: base.shaders.clone(),
            graphics: None,
            queue_state: AtomicU8::new(NOT_QUEUED),
            maker: AtomicU32::new(0),
            made_state: AtomicU8::new(MADE_NONE),
            made: Mutex::new(None),
            made_epoch: AtomicU64::new(next_made_epoch()),
            last_used: AtomicU64::new(0),
            last_frame: AtomicU64::new(0),
            in_resident: AtomicBool::new(false),
            key: quad_key(&base.key),
            asked: AtomicU64::new(u64::MAX),
            noted: AtomicBool::new(false),
            retain_in_play: AtomicBool::new(false),
            proactive_mesh: AtomicBool::new(false),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            dropped_frame: AtomicU64::new(u64::MAX),
            rolling_stale: AtomicBool::new(false),
            rolling_state: AtomicU8::new(ROLLING_NONE),
            rolling_counted_drawn: AtomicBool::new(false),
            rolling_hits: AtomicU64::new(0),
            base: Some(base.clone()),
        }
    }

    /// What identifies it across runs ([`key_of`]).
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    fn is_made(&self) -> bool {
        self.made_state.load(Ordering::Acquire) != MADE_NONE
    }

    fn get_made(&self) -> Option<Arc<HostPipeline>> {
        if self.made_state.load(Ordering::Acquire) != MADE_SOME {
            return None;
        }
        self.made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|opt| opt.as_ref().cloned())
    }

    fn new_made_epoch(&self) {
        self.made_epoch.store(next_made_epoch(), Ordering::Release);
    }

    fn set_made(&self, val: Option<Arc<HostPipeline>>) {
        let state = if val.is_some() { MADE_SOME } else { MADE_FAILED };
        let mut guard = self.made.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(val);
        self.made_state.store(state, Ordering::Release);
        self.new_made_epoch();
    }

    /// Atomically replaces a live resident `Arc<HostPipeline>` in place after a
    /// rolling background upgrade compiles the new-translator PSO.
    ///
    /// Any in-flight GPU frame holding a cloned `Arc<HostPipeline>` keeps the
    /// old PSO alive until its fence completes (zero use-after-free). If this
    /// pipeline was warming-only or evicted, leaves residency untouched at 0 MB
    /// extra RAM while `.plib` + `rolling-fallback.bin` persist the upgraded PSO.
    fn swap_made(&self, val: Arc<HostPipeline>) -> bool {
        let old = {
            let mut guard = self.made.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(&*guard, Some(Some(_))) {
                let old = guard.replace(Some(val)).flatten();
                self.made_state.store(MADE_SOME, Ordering::Release);
                self.new_made_epoch();
                old
            } else {
                None
            }
        };
        self.rolling_stale.store(false, Ordering::Release);
        // Superseded or not resident, one PSO is let go here: the old one,
        // or the new one just built. The pipeline library that loaded or
        // stored it still holds it until a recycle (`library::recycle_soon`).
        super::library::note_let_go(1);
        match old {
            Some(old) => {
                crate::host::retire(old);
                true
            }
            None => false,
        }
    }

    /// Its shaders.
    pub(super) fn shaders(&self) -> &[Arc<Shader>] {
        &self.shaders
    }

    /// Whether it is a quad mask variant (`super::quad_pipeline`).
    pub(super) fn is_quad_variant(&self) -> bool {
        self.base.is_some()
    }

    /// Whether its host pipeline was made, or found not makeable.
    pub(super) fn made_or_failed(&self) -> bool {
        self.is_made()
    }

    /// Whether it is left out (`LARP_LEAVE_OUT`, ...): never made.
    pub(super) fn left_out(&self) -> bool {
        left_out(&self.shaders).is_some()
    }

    /// Makes its host pipeline again, from the translations in use now and
    /// never an older translator's (`super::hotreload`); nothing is swapped.
    pub(super) fn build_again(&self) -> Option<HostPipeline> {
        let (graphics, quad) = match &self.base {
            None => (self.graphics.as_deref(), false),
            Some(base) => (base.graphics.as_deref(), true),
        };
        HostPipeline::new_with_mode(&self.shaders, graphics, quad, BuildMode::ForceNewGen, Some(&self.key))
            .map(|b| b.host)
    }

    /// Puts `val` in place of its host pipeline (`None`: not makeable, its
    /// draws drop or, for a quad mask variant, are drawn whole), handing the
    /// one it replaces to the host's retirement (`super::hotreload::put_made_in`).
    pub(super) fn put_made(&self, val: Option<Arc<HostPipeline>>) {
        if self.get_made().is_some() {
            super::library::note_let_go(1);
        }
        super::hotreload::put_made_in(&self.made, &self.made_state, (MADE_SOME, MADE_FAILED), val);
        self.new_made_epoch();
        self.rolling_stale.store(false, Ordering::Release);
    }

    fn rolling_tier(&self, keep_drawn: bool, keep_mesh: bool) -> u8 {
        let active = keep_drawn
            || self.asked.load(Ordering::Relaxed) != u64::MAX
            || self.retain_in_play.load(Ordering::Relaxed);
        if self.computes() && (active || self.cs_hot()) {
            ROLLING_ACTIVE_COMPUTE
        } else if active {
            ROLLING_DRAWN
        } else if keep_mesh || self.is_mesh() || self.computes() {
            ROLLING_MESH_COMPUTE
        } else {
            ROLLING_LONG_TAIL
        }
    }

    fn evict(&self) {
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if self.queue_state.load(Ordering::Relaxed) == REQUESTED {
            return;
        }
        if !self.in_resident.swap(false, Ordering::Relaxed) {
            return;
        }
        let mut guard = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(&*guard, Some(Some(_))) {
            *guard = None;
            self.made_state.store(MADE_NONE, Ordering::Release);
            self.new_made_epoch();
            super::library::note_let_go(1);
            if self.proactive_mesh.swap(false, Ordering::Relaxed) {
                KEPT_PROACTIVE_MESH.fetch_sub(1, Ordering::Relaxed);
            }
            self.warmed.store(true, Ordering::Relaxed);
            self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        }
    }

    /// Makes the host pipeline, and keeps it if it is a compute pipeline
    /// (when the RAM fix is off), if a draw has asked for it, or if it cannot
    /// be made (which is kept as the answer); a pipeline nothing has asked
    /// for is released, its blob on disk, and stands as not queued again. That
    /// choice is made under the queue's lock, where a first ask queues it
    /// ([`start`]): an ask before the choice is seen by it, and one after
    /// finds the pipeline not queued.
    fn make(self: &Arc<Self>) {
        if self.is_made() {
            return;
        }
        let reloads = crate::shader_replace::generation();
        if let Some(why) = left_out(&self.shaders) {
            tracing::info!(pipeline = %self.key, reason = why, "pipeline: left out");
            self.set_made(None);
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
            return;
        }
        let host = || match &self.base {
            None => HostPipeline::new_with_mode(
                &self.shaders,
                self.graphics.as_deref(),
                false,
                BuildMode::Normal,
                Some(&self.key),
            ),
            Some(base) => {
                let made = HostPipeline::new_with_mode(
                    &self.shaders,
                    base.graphics.as_deref(),
                    true,
                    BuildMode::Normal,
                    Some(&self.key),
                );
                if let Some(p) = &made {
                    tracing::debug!(shaders = ?self.shaders, pixel_stage_added = p.host.quad_stage, "quad mask variant: made");
                    #[cfg(feature = "diagnostics")]
                    crate::draw::quad_variant_made(p.host.quad_stage);
                }
                made
            }
        };
        // A graphics pipeline nothing has asked for is made only for its blob
        // (released below) unless retained by one of our memory-bounded
        // residency policies:
        // - `keep_drawn`: pipelines draws/dispatches used in earlier runs (`drawn-pipelines.txt`),
        //   guarded by `DRAWN_COMMIT_LOW` (4 GiB commit floor).
        // - `keep_compute`: compute pipelines (guarded by `DRAWN_COMMIT_LOW`, disabled in
        //   `LARP_PRELOAD=1`), avoiding 37 s opening-cutscene stalls even when `ram_fix` is on.
        // - `keep_in_play`: pipelines created by the title during live gameplay (after render
        //   phases built), preventing workers from compiling a streaming pipeline only to drop
        //   it immediately before first draw.
        // - `keep_mesh`: load-time mesh/amplification pipelines (`LARP_KEEP_MESH_PIPELINES`),
        //   capped by RAM tier and guarded live by both Windows commit (8 GiB floor) and
        //   available physical RAM (6 GiB floor).
        let compute = self.computes();
        let mesh = self.is_mesh();
        let keep_drawn = keep_drawn_pipeline(&self.key);
        let keep_compute = compute && keep_compute_pipeline();
        let keep_in_play = self.retain_in_play.load(Ordering::Relaxed) && !DRAWN_COMMIT_LOW.load(Ordering::Relaxed);
        let keep_mesh =
            !keep_drawn && !keep_compute && !keep_in_play && !keep_graphics_pipelines() && keep_proactive_mesh(mesh);
        let keep_resident =
            keep_compute || keep_graphics_pipelines() || keep_drawn || keep_in_play || keep_mesh;
        let warming = self.needs_blob_only(keep_resident);
        // A pipeline made only for its blob, whose blob the warm manifest
        // names and is on disk, is passed over without being described
        // (`super::manifest`): no translation, no root signature.
        let expected = if warming { super::manifest::expected(&self.key) } else { None };
        let decision = super::manifest::warm_decision(
            super::manifest::mode(),
            warming,
            expected.is_some(),
            expected.as_deref().is_some_and(super::blobs::on_disk),
        );
        let skip = decision == super::manifest::Warm::Skip;
        let (mut built, passed, rolling_passed) = if skip {
            (None, true, false)
        } else {
            forget_described();
            let (built, passed) = super::blobs::unless_on_disk(warming, host);
            let rolling_passed = super::blobs::take_passed_over_by_rolling();
            let name = super::blobs::take_last_name();
            let checked = match (decision, expected.as_deref()) {
                (super::manifest::Warm::Verify, Some(expected)) => {
                    super::manifest::verified(&self.key, expected, name.as_deref())
                }
                _ => true,
            };
            if rolling_passed || built.as_ref().is_some_and(|b| b.used_old_gen) {
                // An older translator's blob stands in until the rolling
                // upgrade: never one the manifest passes the pipeline over for.
                super::manifest::forget(&self.key);
            } else if built.is_some() || passed {
                super::manifest::note(&self.key, name, super::samplers::take_run_own());
            } else if !checked {
                super::manifest::forget(&self.key);
            }
            (built, passed, rolling_passed)
        };
        if passed {
            if self.release_if_unasked(keep_resident) {
                if skip {
                    super::blobs::PASSED_OVER.fetch_add(1, Ordering::Relaxed);
                    super::manifest::SKIPPED.fetch_add(1, Ordering::Relaxed);
                }
                if rolling_passed {
                    self.rolling_stale.store(true, Ordering::Release);
                    enqueue_bg_rolling_upgrade(self, self.rolling_tier(keep_drawn, keep_mesh));
                } else if mesh && self.base.is_none() && claim_unique_mesh_warm(&self.shaders, false) {
                    enqueue_bg_warm_unique_ms(self);
                }
                let (lock, done) = &DONE;
                let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
                done.notify_all();
                return;
            }
            // A draw asked for it since the warming decision: made after all.
            forget_described();
            built = host();
            if let Some(b) = &built {
                let name = super::blobs::take_last_name();
                if b.used_old_gen || super::blobs::take_passed_over_by_rolling() {
                    super::manifest::forget(&self.key);
                } else {
                    super::manifest::note(&self.key, name, super::samplers::take_run_own());
                }
            }
        }
        let used_old_gen = built.as_ref().is_some_and(|b| b.used_old_gen);
        let made = built.map(|b| b.host);
        if mesh && self.base.is_none() && made.is_some() {
            // Already compiled or loaded in-process: driver's in-proc MS cache is warm.
            let _ = claim_unique_mesh_warm(&self.shaders, true);
        }
        if made.is_none() || !self.release_if_unasked(keep_resident) {
            let has_pso = made.is_some();
            if has_pso {
                let kept = if compute { &KEPT_COMPUTE } else { &KEPT_FOR_DRAWS };
                let prev = kept.fetch_add(1, Ordering::Relaxed);
                if (keep_drawn || keep_compute || keep_in_play)
                    && (prev + 1).is_multiple_of(DRAWN_COMMIT_CHECK_STRIDE)
                {
                    refresh_drawn_commit_guard();
                }
                if keep_mesh && !self.proactive_mesh.swap(true, Ordering::Relaxed) {
                    let mesh_kept = KEPT_PROACTIVE_MESH.fetch_add(1, Ordering::Relaxed) + 1;
                    if mesh_kept.is_multiple_of(PROACTIVE_MEM_CHECK_STRIDE) {
                        refresh_proactive_mem_guard();
                    }
                }
                self.last_used.store(USE_TICK.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
                self.last_frame.store(crate::frame::current(), Ordering::Relaxed);
            }
            if used_old_gen {
                self.rolling_stale.store(true, Ordering::Release);
            }
            self.set_made(made.map(Arc::new));
            // A reload of the replacements committed while it was made, and
            // missed it (`super::hotreload`): made again with them.
            if crate::shader_replace::generation() != reloads {
                super::hotreload::made_during_reload(self, reloads);
            }
            if used_old_gen {
                enqueue_bg_rolling_upgrade(self, self.rolling_tier(keep_drawn, keep_mesh));
            }
            // Pipelines kept by commit/RAM-bounded policies (`keep_drawn`,
            // `keep_compute`, `keep_mesh`) are governed by their headroom
            // guards rather than evicted by the hold-time resident LRU limit.
            if has_pso && !keep_drawn && !keep_compute && !keep_mesh {
                register_resident(self);
            }
        } else {
            RELEASED.fetch_add(1, Ordering::Relaxed);
            if made.is_some() {
                super::library::note_let_go(1);
            }
            drop(made);
            if used_old_gen {
                self.rolling_stale.store(true, Ordering::Release);
                enqueue_bg_rolling_upgrade(self, self.rolling_tier(keep_drawn, keep_mesh));
            }
        }
        {
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
        }
        #[cfg(feature = "diagnostics")]
        if let Some((count, first, last)) = self.dropped.lock().unwrap_or_else(|e| e.into_inner()).take() {
            tracing::debug!(
                count,
                first,
                last,
                shaders = %self.named(),
                "pipeline: made after draws or dispatches with it were dropped while it was being made"
            );
        }
    }

    /// Compiles this pipeline's new-translator DXIL on the lowest-priority
    /// rolling background upgrade lane, stores it into `.plib`, updates
    /// `rolling-fallback.bin`, and atomically swaps `Arc<HostPipeline>` live if
    /// resident (old `Arc` stays alive via refcount until in-flight GPU frames
    /// complete).
    fn upgrade_rolling_once(&self) -> (bool, bool) {
        if !self.rolling_stale.load(Ordering::Acquire) || left_out(&self.shaders).is_some() {
            self.rolling_stale.store(false, Ordering::Release);
            return (false, false);
        }
        let built = match &self.base {
            None => HostPipeline::new_with_mode(
                &self.shaders,
                self.graphics.as_deref(),
                false,
                BuildMode::ForceNewGen,
                Some(&self.key),
            ),
            Some(base) => HostPipeline::new_with_mode(
                &self.shaders,
                base.graphics.as_deref(),
                true,
                BuildMode::ForceNewGen,
                Some(&self.key),
            ),
        };
        match built {
            Some(built) => {
                let swapped = self.swap_made(Arc::new(built.host));
                (true, swapped)
            }
            None => {
                self.rolling_stale.store(false, Ordering::Release);
                (false, false)
            }
        }
    }

    /// Gently loads and immediately drops one unasked mesh PSO in the
    /// lowest-priority post-load background lane to warm NVIDIA's in-process
    /// shader cache (`AUTOMATIC_INPROC_CACHE`) at 0 MB retained PSO RAM.
    /// Skips immediately if a draw already asked for or built this pipeline.
    fn warm_unique_ms_once(&self) -> bool {
        if self.is_made() || self.asked.load(Ordering::Relaxed) != u64::MAX {
            return false;
        }
        if left_out(&self.shaders).is_some() {
            return false;
        }
        let made = HostPipeline::new(&self.shaders, self.graphics.as_deref(), false);
        let warmed = made.is_some();
        drop(made);
        if warmed {
            WARMED_UNIQUE_MS.fetch_add(1, Ordering::Relaxed);
            super::library::note_let_go(1);
        }
        warmed
    }

    /// Leaves a disk-warmed pipeline available to be queued by its first
    /// draw. An ask racing the warmup observes this change under QUEUE.
    pub(super) fn release_if_unasked(&self, keep_resident: bool) -> bool {
        if keep_resident {
            return false;
        }
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if self.asked.load(Ordering::Relaxed) != u64::MAX {
            return false;
        }
        self.warmed.store(true, Ordering::Relaxed);
        self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        true
    }

    pub(super) fn needs_blob_only(&self, keep_resident: bool) -> bool {
        !keep_resident && self.asked.load(Ordering::Relaxed) == u64::MAX
    }

    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    /// Whether it is one of the hot compute shaders `CS_HOT` targets
    /// ([`super::rolling::CS_HOT_SHADERS`]).
    fn cs_hot(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute" && super::rolling::is_cs_hot(&only.hash))
    }

    /// Whether it is a mesh/amplification graphics pipeline.
    fn is_mesh(&self) -> bool {
        self.shaders.iter().any(|s| s.stage == "mesh" || s.stage == "amplification")
    }

    /// Eviction protection tier (higher is protected ahead of lower):
    /// 0 = unasked VS/PS graphics pipeline,
    /// 1 = unasked proactively-retained mesh pipeline,
    /// 2 = asked by a draw/dispatch or created during live gameplay,
    /// 3 = compute or `lasting()` pipeline.
    fn eviction_tier(&self) -> u8 {
        if self.computes() || self.lasting() {
            3
        } else if self.asked.load(Ordering::Relaxed) != u64::MAX
            || self.retain_in_play.load(Ordering::Relaxed)
        {
            2
        } else if self.is_mesh() {
            1
        } else {
            0
        }
    }


    /// Whether what a draw or dispatch with it would have written can be
    /// lost for good when it is dropped ([`wait_lasting`]): a dispatch's
    /// results are read by later passes and frames, and the title's
    /// decoration bake draws its characters' skin once, while it loads.
    fn lasting(&self) -> bool {
        self.computes()
            || self.shaders.iter().any(|s| crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str()))
    }

    /// Its shaders with the title's names for them, from their containers
    /// (diagnostics).
    #[cfg(feature = "diagnostics")]
    fn named(&self) -> String {
        let named: Vec<String> = self
            .shaders
            .iter()
            .map(|s| format!("{} {} {}", s.stage, s.hash, entry_name(&s.container).unwrap_or("?")))
            .collect();
        named.join(", ")
    }
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and all its graphics state holds.
pub(crate) fn key_of<'a>(shaders: impl Iterator<Item = (&'a str, &'a str)>, graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for (stage, hash) in shaders {
        key.update(stage.as_bytes());
        key.update(hash.as_bytes());
    }
    key.update(graphics.map(GraphicsState::describe).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// The title's name of a shader (`PS_<name>_<hash>_Wrapped`), as its
/// container holds it (diagnostics).
#[cfg(feature = "diagnostics")]
fn entry_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END)? + END.len();
    let start = container[..end]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |i| i + 1);
    std::str::from_utf8(&container[start..end]).ok()
}

/// A draw or dispatch with `p` was dropped while it was being made
/// (diagnostics): its first such drop is said at once, with the shaders'
/// names; how many there were, and in which frames, when it is made. (The
/// frame lines' counts of drops by reason cover one second in five.)
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dropped(p: &Pending) {
    let frame = crate::frame::current();
    let mut dropped = p.dropped.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((count, _, last)) = dropped.as_mut() {
        *count += 1;
        *last = frame;
        return;
    }
    *dropped = Some((1, frame, frame));
    drop(dropped);
    tracing::debug!(
        frame,
        lasting = p.lasting(),
        shaders = %p.named(),
        "pipeline: a draw or dispatch dropped while it is being made (the first with this pipeline)"
    );
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match *p.made.lock().unwrap_or_else(|e| e.into_inner()) {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

static KEEP_GRAPHICS_PIPELINES: OnceLock<bool> = OnceLock::new();

// The resident gameplay run reached about 65 GiB of process private commit.
// Warn about comparable workloads at startup without imposing a hard limit.
const STARTUP_COMMIT_HEADROOM_BYTES: u64 = 64 << 30;
const LOW_COMMIT_HEADROOM_BYTES: u64 = 8 << 30;
/// Stop retaining additional previously-drawn graphics pipelines once Windows
/// commit headroom drops below 4 GiB so 16-32 GiB PCs cannot OOM.
const DRAWN_LOW_COMMIT_HEADROOM_BYTES: u64 = 4 << 30;
const DRAWN_COMMIT_CHECK_STRIDE: u64 = 64;
const COMMIT_SAMPLE_INTERVAL: Duration = Duration::from_secs(30);

static DRAWN_COMMIT_LOW: AtomicBool = AtomicBool::new(false);
static DRAWN_COMMIT_WARNED: AtomicBool = AtomicBool::new(false);

fn parse_keep_drawn_pipelines(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

fn keep_drawn_pipelines_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let preload = std::env::var_os("LARP_PRELOAD").is_some_and(|v| v != "0");
        !preload && parse_keep_drawn_pipelines(std::env::var("LARP_KEEP_DRAWN_PIPELINES").ok().as_deref())
    })
}

fn drawn_commit_headroom_low(headroom_bytes: u64) -> bool {
    headroom_bytes < DRAWN_LOW_COMMIT_HEADROOM_BYTES
}

fn refresh_drawn_commit_guard() {
    if DRAWN_COMMIT_LOW.load(Ordering::Relaxed) {
        return;
    }
    if let Some(commit) = SystemCommit::sample()
        && drawn_commit_headroom_low(commit.headroom())
    {
        DRAWN_COMMIT_LOW.store(true, Ordering::Relaxed);
        if !DRAWN_COMMIT_WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                used_mib = commit.used >> 20,
                limit_mib = commit.limit >> 20,
                headroom_mib = commit.headroom() >> 20,
                floor_mib = DRAWN_LOW_COMMIT_HEADROOM_BYTES >> 20,
                "pipelines: Windows commit headroom fell below 4 GiB; pausing drawn-pipeline retention to avoid OOM"
            );
        }
    }
}

fn drawn_before(key: &str) -> bool {
    static DRAWN: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    DRAWN
        .get_or_init(|| {
            refresh_drawn_commit_guard();
            let drawn = super::created::drawn();
            tracing::info!(
                count = drawn.len(),
                "pipelines: graphics and compute pipelines draws and dispatches asked for in earlier runs are kept resident (LARP_KEEP_DRAWN_PIPELINES=0 to disable)"
            );
            drawn
        })
        .contains(key)
}

/// Forgets what this thread's last description left for the warm manifest
/// (`super::blobs::take_last_name`, `super::samplers::take_run_own`), before
/// [`Pending::make`] describes a pipeline: what it notes is that pipeline's.
fn forget_described() {
    let _ = super::blobs::take_last_name();
    let _ = super::samplers::take_run_own();
}

/// Stop proactively retaining unasked mesh pipelines once Windows commit
/// headroom drops below 8 GiB or available physical RAM drops below 6 GiB,
/// preserving headroom above the 4 GiB floor used for drawn/active pipelines.
const PROACTIVE_LOW_COMMIT_HEADROOM_BYTES: u64 = 8 << 30;
const PROACTIVE_LOW_AVAIL_PHYS_BYTES: u64 = 6 << 30;
const PROACTIVE_MEM_CHECK_STRIDE: usize = 32;

static PROACTIVE_MEM_LOW: AtomicBool = AtomicBool::new(false);
static PROACTIVE_MEM_WARNED: AtomicBool = AtomicBool::new(false);
static KEPT_PROACTIVE_MESH: AtomicUsize = AtomicUsize::new(0);
static PHASES_DONE: AtomicBool = AtomicBool::new(false);

fn keep_drawn_pipeline(key: &str) -> bool {
    keep_drawn_pipelines_enabled() && !DRAWN_COMMIT_LOW.load(Ordering::Relaxed) && drawn_before(key)
}

fn keep_compute_pipeline() -> bool {
    static PRELOAD: OnceLock<bool> = OnceLock::new();
    let preload = *PRELOAD.get_or_init(|| preload_asked(std::env::var("LARP_PRELOAD").ok().as_deref()));
    if preload {
        return false;
    }
    !super::ram_fix_enabled() || !DRAWN_COMMIT_LOW.load(Ordering::Relaxed)
}

fn default_mesh_resident_cap(ram_gib: Option<u64>) -> usize {
    match ram_gib {
        Some(gb) if gb <= 16 => 0,
        Some(gb) if gb <= 24 => 1_024,
        Some(gb) if gb <= 32 => 3_072,
        Some(gb) if gb <= 64 => 12_288,
        Some(_) => usize::MAX,
        None => 1_024,
    }
}

fn parse_keep_mesh_pipelines(value: Option<&str>, ram_gib: Option<u64>) -> usize {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "auto" | "1" | "on" | "true" | "yes") => default_mesh_resident_cap(ram_gib),
        Some("0" | "off" | "false" | "no") => 0,
        Some("all" | "max") => usize::MAX,
        Some(raw) => raw.parse::<usize>().map_or_else(|_| default_mesh_resident_cap(ram_gib), |n| n.min(1_000_000)),
    }
}

fn keep_mesh_pipelines_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let preload = preload_asked(std::env::var("LARP_PRELOAD").ok().as_deref());
        let cap = if preload {
            0
        } else {
            parse_keep_mesh_pipelines(std::env::var("LARP_KEEP_MESH_PIPELINES").ok().as_deref(), total_ram_gib())
        };
        if cap > 0 {
            refresh_proactive_mem_guard();
        }
        tracing::info!(
            proactive_mesh_cap = cap,
            preload,
            "pipelines: load-time mesh retention configured (LARP_KEEP_MESH_PIPELINES=0 to disable)"
        );
        cap
    })
}

fn proactive_memory_low(commit_headroom: Option<u64>, avail_phys: Option<u64>) -> bool {
    commit_headroom.is_some_and(|h| h < PROACTIVE_LOW_COMMIT_HEADROOM_BYTES)
        || avail_phys.is_some_and(|a| a < PROACTIVE_LOW_AVAIL_PHYS_BYTES)
}

fn refresh_proactive_mem_guard() {
    if PROACTIVE_MEM_LOW.load(Ordering::Relaxed) {
        return;
    }
    let commit = SystemCommit::sample();
    let avail_phys = crate::host::available_physical_ram();
    if proactive_memory_low(commit.as_ref().map(SystemCommit::headroom), avail_phys) {
        PROACTIVE_MEM_LOW.store(true, Ordering::Relaxed);
        if !PROACTIVE_MEM_WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                commit_headroom_mib = commit.as_ref().map(|c| c.headroom() >> 20),
                avail_phys_mib = avail_phys.map(|a| a >> 20),
                kept_proactive_mesh = KEPT_PROACTIVE_MESH.load(Ordering::Relaxed),
                "pipelines: memory headroom reached proactive floor; pausing additional unasked mesh retention"
            );
        }
    }
}

fn keep_proactive_mesh(is_mesh: bool) -> bool {
    if !is_mesh
        || PROACTIVE_MEM_LOW.load(Ordering::Relaxed)
        || DRAWN_COMMIT_LOW.load(Ordering::Relaxed)
    {
        return false;
    }
    let cap = keep_mesh_pipelines_cap();
    cap > 0 && KEPT_PROACTIVE_MESH.load(Ordering::Relaxed) < cap
}

/// Unique mesh shader hashes already warmed into the host driver's in-process
/// shader cache during this run (`LARP_WARM_UNIQUE_MS`). On NVIDIA D3D12
/// (measured RTX 5070 Ti UMD 32.0.16.2124), loading and immediately dropping
/// one representative PSO per unique mesh shader warms `AUTOMATIC_INPROC_CACHE`
/// at 0 MB retained PSO RAM and cuts subsequent unseen-PS mesh loads ~15x
/// (302 ms -> 18-20 ms) even on a cold `.nvph`.
static WARMED_MESH_SHADERS: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
static WARMED_UNIQUE_MS: AtomicU64 = AtomicU64::new(0);
/// Of [`WARMED_UNIQUE_MS`], those warmed after the render phases were built.
static WARMED_IN_PLAY: AtomicU64 = AtomicU64::new(0);
static BG_WARM_STARTED: OnceLock<Instant> = OnceLock::new();

fn parse_warm_unique_ms(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

fn warm_unique_ms_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let preload = preload_asked(std::env::var("LARP_PRELOAD").ok().as_deref());
        let on = !crate::host::on_wine()
            && !preload
            && parse_warm_unique_ms(std::env::var("LARP_WARM_UNIQUE_MS").ok().as_deref());
        tracing::info!(
            warm_unique_ms = on,
            preload,
            "pipelines: post-load background unique-mesh-shader warm-and-drop configured (LARP_WARM_UNIQUE_MS=0 to disable)"
        );
        on
    })
}

fn bg_warm_concurrency(steady_workers: usize) -> usize {
    (steady_workers / 4).clamp(1, 2)
}

/// Background workers (rolling upgrades and unique-MS warms together) the
/// warm lane may fill during play: never every in-play worker, so a pipeline
/// a draw asks for is taken at once instead of waiting behind a warm (an
/// unseen `(MS, root)` costs NVIDIA's backend 100-300 ms) or being made on
/// the title's own thread ([`wait_for`]). With one in-play worker the warm
/// waits for the next run's menu instead.
fn bg_warm_cap_in_play(in_play: usize, steady: usize) -> usize {
    in_play.saturating_sub(1).min(bg_warm_concurrency(steady))
}

/// Workers the warm lane may fill between the end of the menu hold and the
/// title's render phases (`PHASES_DONE`): the title stands at its menu or
/// loading screen, so every steady worker but one (for the pipelines the
/// world load creates) warms there.
fn bg_warm_cap_before_play(steady: usize) -> usize {
    steady.saturating_sub(1).max(1)
}

/// Whether the warm lane may run before the title's render phases: once the
/// menu hold is over (the listed pipelines are made and the title has its
/// input), never during the hold itself.
fn warm_open_before_play(listed_queued: bool, holding: bool) -> bool {
    listed_queued && !holding
}

/// Sleep after each warm made during play (`LARP_WARM_UNIQUE_MS_PACE_MS`,
/// default [`DEFAULT_WARM_PACE_MS`], at most 5 s, 0 = unpaced): the slot
/// stays taken meanwhile, so the warm holds at most part of one core while
/// the title plays.
const DEFAULT_WARM_PACE_MS: u64 = 8;

fn parse_warm_pace_ms(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(DEFAULT_WARM_PACE_MS, |ms| ms.min(5_000))
}

fn warm_pace_ms() -> u64 {
    static PACE: OnceLock<u64> = OnceLock::new();
    *PACE.get_or_init(|| {
        parse_warm_pace_ms(std::env::var("LARP_WARM_UNIQUE_MS_PACE_MS").ok().as_deref())
    })
}

/// Whether the warm lane runs now ([`PHASES_DONE`] or
/// [`warm_open_before_play`]).
fn warm_lane_open() -> bool {
    PHASES_DONE.load(Ordering::Acquire)
        || warm_open_before_play(LISTED_QUEUED.load(Ordering::Relaxed), holding_input())
}

fn claim_unique_mesh_in(
    seen: &Mutex<std::collections::HashSet<String>>,
    ms_hash: &str,
    keep_resident: bool,
    enabled: bool,
) -> bool {
    let mut guard = seen.lock().unwrap_or_else(|e| e.into_inner());
    let first = guard.insert(ms_hash.to_owned());
    !keep_resident && enabled && first
}

fn claim_unique_mesh_warm(shaders: &[Arc<Shader>], keep_resident: bool) -> bool {
    let Some(ms) = shaders.iter().find(|s| s.stage == "mesh") else {
        return false;
    };
    let seen = WARMED_MESH_SHADERS.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    let enabled = warm_unique_ms_enabled();
    claim_unique_mesh_in(seen, &ms.hash, keep_resident, enabled)
}

/// Sets the startup policy before any host pipelines are created.
pub fn configure_graphics_pipeline_residency(keep: bool) {
    if KEEP_GRAPHICS_PIPELINES.set(keep).is_ok() {
        tracing::info!(keep_graphics_pipelines = keep, "pipelines: graphics pipeline residency");
        if keep {
            if let Some(commit) = SystemCommit::sample() {
                commit.report(STARTUP_COMMIT_HEADROOM_BYTES, "startup");
            } else {
                tracing::warn!("resident graphics pipelines: could not read Windows system commit");
            }
        }
    }
}

fn keep_graphics_pipelines() -> bool {
    KEEP_GRAPHICS_PIPELINES.get().copied().unwrap_or(false)
}

struct SystemCommit {
    used: u64,
    limit: u64,
}

impl SystemCommit {
    fn sample() -> Option<Self> {
        use windows_sys::Win32::System::ProcessStatus::{K32GetPerformanceInfo, PERFORMANCE_INFORMATION};
        let size = size_of::<PERFORMANCE_INFORMATION>() as u32;
        let mut info = PERFORMANCE_INFORMATION {
            cb: size,
            ..Default::default()
        };
        // SAFETY: the buffer and its size describe a writable PERFORMANCE_INFORMATION.
        if unsafe { K32GetPerformanceInfo(&mut info, size) } == 0 || info.PageSize == 0 || info.CommitLimit == 0 {
            return None;
        }
        Some(Self {
            used: (info.CommitTotal as u64).saturating_mul(info.PageSize as u64),
            limit: (info.CommitLimit as u64).saturating_mul(info.PageSize as u64),
        })
    }

    fn headroom(&self) -> u64 {
        self.limit.saturating_sub(self.used)
    }

    fn report(&self, threshold: u64, phase: &str) {
        let used_mib = self.used >> 20;
        let limit_mib = self.limit >> 20;
        let headroom_mib = self.headroom() >> 20;
        if self.headroom() < threshold {
            tracing::warn!(
                phase, used_mib, limit_mib, headroom_mib,
                warning_below_mib = threshold >> 20,
                "resident graphics pipelines: Windows commit headroom is low. Close other apps, check the Windows page file, or disable pipeline retention and restart."
            );
        } else {
            tracing::info!(phase, used_mib, limit_mib, headroom_mib, "resident graphics pipelines: Windows system commit");
        }
    }
}

/// Graphics pipelines kept for draws, including those retained at warmup, compute
/// pipelines (all kept), and the graphics pipelines released as soon as
/// made because nothing had asked ([`Pending::make`]).
static KEPT_FOR_DRAWS: AtomicU64 = AtomicU64::new(0);
static KEPT_COMPUTE: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static USE_TICK: AtomicU64 = AtomicU64::new(1);
/// The source of `Pending::made_epoch`s: never the same twice in a run, so
/// a pipeline released and another made at its address is told apart.
static MADE_EPOCHS: AtomicU64 = AtomicU64::new(1);

fn next_made_epoch() -> u64 {
    MADE_EPOCHS.fetch_add(1, Ordering::Relaxed)
}
static RESIDENT: Mutex<Vec<Arc<Pending>>> = Mutex::new(Vec::new());

fn parse_resident_max(raw: Option<&str>, fix_enabled: bool) -> usize {
    if !fix_enabled {
        return 0;
    }
    match raw.map(str::trim).and_then(|s| s.parse::<usize>().ok()) {
        Some(0) => 0,
        Some(n) => n.clamp(1, 1_000_000),
        None => 1024,
    }
}

/// Maximum number of resident host pipelines kept in RAM (`LARP_PIPELINE_RESIDENT_MAX`,
/// default 1024 when the RAM fix is enabled; 0 disables eviction).
fn resident_max() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        let fix = super::ram_fix_enabled();
        let max = parse_resident_max(std::env::var("LARP_PIPELINE_RESIDENT_MAX").ok().as_deref(), fix);
        tracing::info!(
            ram_fix = fix,
            resident_max = max,
            "pipelines: resident PSO limit configured"
        );
        max
    })
}

/// Number of recent frames protected from in-game PSO eviction.
const IN_GAME_RECENT_FRAMES: u64 = 300;
const RESIDENT_GIB: u64 = 1024 * 1024 * 1024;

/// Effective resident PSO limit: bounded during precompilation (`holding_input`),
/// and high / adaptive to free physical RAM once in-game.
fn effective_resident_max(base_max: usize, holding: bool, avail_phys: Option<u64>) -> usize {
    if base_max == 0 {
        return 0;
    }
    if holding {
        return base_max;
    }
    match avail_phys {
        Some(avail) if avail < 2 * RESIDENT_GIB => base_max.max(4_096),
        Some(avail) if avail < 4 * RESIDENT_GIB => base_max.max(16_384),
        _ => base_max.max(32_768),
    }
}

fn select_eviction_victims(
    list: &mut Vec<Arc<Pending>>,
    max: usize,
    protect_recent_from: Option<u64>,
) -> Vec<Arc<Pending>> {
    if max == 0 {
        return Vec::new();
    }
    let slack = (max / 4).max(16);
    if list.len() <= max + slack {
        return Vec::new();
    }
    list.sort_unstable_by(|a, b| {
        b.eviction_tier()
            .cmp(&a.eviction_tier())
            .then_with(|| {
                b.last_used
                    .load(Ordering::Relaxed)
                    .cmp(&a.last_used.load(Ordering::Relaxed))
            })
    });
    let tail = list.split_off(max);
    let Some(min_keep_frame) = protect_recent_from else {
        return tail;
    };
    let mut victims = Vec::new();
    for item in tail {
        if item.last_frame.load(Ordering::Relaxed) >= min_keep_frame {
            list.push(item);
        } else {
            victims.push(item);
        }
    }
    victims
}

fn register_resident(p: &Arc<Pending>) {
    let base_max = resident_max();
    if base_max == 0 || p.in_resident.swap(true, Ordering::Relaxed) {
        return;
    }
    let holding = holding_input();
    let protect_recent_from = (!holding).then(|| crate::frame::current().saturating_sub(IN_GAME_RECENT_FRAMES));
    let victims = {
        let mut list = RESIDENT.lock().unwrap_or_else(|e| e.into_inner());
        list.push(p.clone());
        let min_check = if holding { base_max } else { base_max.max(4_096) };
        let min_slack = (min_check / 4).max(16);
        if list.len() > min_check + min_slack {
            let max = effective_resident_max(
                base_max,
                holding,
                (!holding).then(crate::host::available_physical_ram).flatten(),
            );
            select_eviction_victims(&mut list, max, protect_recent_from)
        } else {
            Vec::new()
        }
    };
    for victim in victims {
        victim.evict();
        EVICTED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
const WAIT_BUDGET: Duration = Duration::from_millis(500);

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Non-blocking peek of `p`'s host pipeline: returns `Some` only if already
/// made, without queuing, waiting, marking `asked`/`noted`, or touching wait
/// budgets. Lock-free when `p` is cold or evicted (`made_state != MADE_SOME`).
pub(crate) fn peek(p: &Pending) -> Option<Arc<HostPipeline>> {
    p.get_made()
}

/// Whether `p`'s host pipeline is made (or known not to be makeable).
pub(crate) fn is_made(p: &Pending) -> bool {
    p.is_made()
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<Arc<HostPipeline>> {
    if p.rolling_stale.load(Ordering::Relaxed) {
        p.rolling_hits.fetch_add(1, Ordering::Relaxed);
    }
    if p.asked.load(Ordering::Relaxed) != u64::MAX
        && p.noted.load(Ordering::Relaxed)
        && let Some(hp) = p.get_made()
    {
        return Some(hp);
    }
    let frame = crate::frame::current();
    if p.asked.load(Ordering::Relaxed) == u64::MAX {
        let _ = p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed);
    }
    if !p.noted.load(Ordering::Relaxed) && !p.noted.swap(true, Ordering::Relaxed) {
        if let Some(base) = &p.base {
            // The next start makes the variant with its pipeline ([`listed`]).
            super::created::note_quad(&base.key);
        }
        // The next start keeps it resident once made ([`drawn_before`]).
        super::created::note_drawn(&p.key);
    }
    if !p.is_made() {
        start(p, REQUESTED);
        match run_budgeted_wait(
            p.lasting(),
            p.base.is_some(),
            p.is_mesh(),
            &p.dropped_frame,
            frame,
            pipeline_wait_budget(),
            |budget| wait_budgeted(p, frame, budget),
            || p.is_made(),
        ) {
            BudgetedWait::SkipQuadVariant => {
                // `quad_mask` variant: `draw::State::quad_pipeline` seamlessly falls
                // back to the already-compiled `base` pipeline while workers compile
                // this variant in the background. Spend 0 ms of the frame's wait
                // budget so normal pipelines keep the full budget.
            }
            BudgetedWait::SkipInFlight => {
                // Already queued and dropped earlier: return `None` immediately (0 us)
                // without burning another wait-budget slice or escalating into `wait_for`
                // / inline `claim()` while a background worker finishes the PSO.
            }
            BudgetedWait::Wait(_) => {
                // `run_budgeted_wait` already ran `wait_budgeted` and recorded
                // `dropped_frame` if `p.is_made()` is still false.
            }
            BudgetedWait::DefaultPath => {
                if waits_for_all() {
                    wait_for(p, frame);
                } else {
                    wait(p, frame);
                    if !p.is_made() && p.lasting() && p.asked.load(Ordering::Relaxed) == frame {
                        wait_lasting(p, frame);
                    }
                }
            }
        }
    }
    let out = p.get_made();
    if out.is_some() {
        note_used(p, frame);
    }
    out
}

/// A draw or dispatch in `frame` used `p`'s host pipeline: its place in the
/// order of eviction, taken at its first use in a frame (one shared tick per
/// pipeline and frame, not one per call: a frame's uses tie and the frames
/// order them), and its rolling upgrade queued if it awaits one.
#[inline]
fn note_used(p: &Arc<Pending>, frame: u64) {
    if p.last_frame.load(Ordering::Relaxed) != frame {
        p.last_used.store(USE_TICK.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
        p.last_frame.store(frame, Ordering::Relaxed);
    }
    if p.rolling_stale.load(Ordering::Acquire) {
        let tier = if p.computes() { ROLLING_ACTIVE_COMPUTE } else { ROLLING_DRAWN };
        if p.rolling_state.load(Ordering::Relaxed) < tier {
            enqueue_bg_rolling_upgrade(p, tier);
        }
    }
}

/// A recording's cache of the host pipelines [`ready`] gave it, by title
/// pipeline: a hit costs two atomic loads and no lock, no reference count
/// and no shared counter, where [`ready`] locks `made`, clones the pipeline
/// and takes a tick every call. An entry stands while its pipeline's
/// `made_epoch` does (any change of `made`, a rolling swap, an eviction or
/// a reload, gives it a new one, never seen before). Holding the host
/// pipelines keeps them alive no longer than the recording does: the
/// recording's list keeps every pipeline it bound anyway, and
/// [`ReadyCache::clear`] runs at each reset.
#[derive(Default)]
pub(crate) struct ReadyCache {
    slots: Vec<ReadySlot>,
}

// SAFETY: as `Pending`'s: host pipelines are free-threaded D3D12 objects,
// shared between threads through `Pending::made` already.
unsafe impl Send for ReadyCache {}

#[derive(Default)]
struct ReadySlot {
    key: usize,
    epoch: u64,
    made: Option<Arc<HostPipeline>>,
}

/// Two-way set associative, least recently used out: a frame's alternating
/// compute pipelines are a few dozen to a few hundred.
pub(crate) const READY_SLOTS: usize = 256;

impl ReadyCache {
    /// The first slot of `key`'s pair.
    #[inline]
    fn set_of(key: usize) -> usize {
        // Fibonacci hashing: heap addresses spread over every pair.
        ((key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - (READY_SLOTS / 2).trailing_zeros())) as usize * 2
    }

    /// [`ready`] for `p`, from the cache where its entry stands. The host
    /// pipeline is lent out of its slot (no reference count touched): give
    /// it back with [`ReadyCache::give_back`].
    #[inline]
    pub(crate) fn take(&mut self, p: &Arc<Pending>) -> Option<(usize, Arc<HostPipeline>)> {
        if self.slots.is_empty() {
            self.slots.resize_with(READY_SLOTS, ReadySlot::default);
        }
        let key = Arc::as_ptr(p) as usize;
        let at = Self::set_of(key);
        let epoch = p.made_epoch.load(Ordering::Acquire);
        for way in 0..2 {
            let slot = &mut self.slots[at + way];
            if slot.key == key
                && slot.epoch == epoch
                && let Some(made) = slot.made.take()
            {
                if way == 1 {
                    // The most recently used first.
                    self.slots.swap(at, at + 1);
                }
                if p.rolling_stale.load(Ordering::Relaxed) {
                    p.rolling_hits.fetch_add(1, Ordering::Relaxed);
                }
                note_used(p, crate::frame::current());
                return Some((at, made));
            }
        }
        // (The epoch read before `made` is: a change in between leaves an
        // entry that misses next time, never one that hits stale.)
        let made = ready(p)?;
        // The less recently used way goes; the new entry is the first.
        let first = std::mem::take(&mut self.slots[at]);
        self.slots[at + 1] = first;
        self.slots[at] = ReadySlot { key, epoch, made: None };
        Some((at, made))
    }

    /// Puts back what [`ReadyCache::take`] lent from slot `at`.
    #[inline]
    pub(crate) fn give_back(&mut self, at: usize, made: Arc<HostPipeline>) {
        if let Some(slot) = self.slots.get_mut(at) {
            slot.made = Some(made);
        }
    }

    /// Lets every host pipeline go (a recording's reset), keeping the room.
    pub(crate) fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = ReadySlot::default();
        }
    }
}

/// Starts making `p` for a draw about to ask for it ([`ready`]), without
/// waiting: a boosted worker makes it while the asking thread makes or waits
/// for what it needs first (for example a quad-masked draw's base pipeline).
/// Marked as asked so a worker keeps it once made rather than releasing it
/// ([`Pending::make`]); written down in `drawn-pipelines.txt` /
/// `quad-pipelines.txt` only when a real draw calls [`ready`].
pub(crate) fn ask_ahead(p: &Arc<Pending>) {
    if marked_ahead(p, crate::frame::current()) && workers() {
        start(p, REQUESTED);
    }
}

/// [`ask_ahead`]'s part before the queue: marks `p` asked in `frame`, not
/// noted; returns whether it should be queued on workers.
fn marked_ahead(p: &Pending, frame: u64) -> bool {
    if p.is_made() {
        return false;
    }
    if p.asked.load(Ordering::Relaxed) == u64::MAX {
        let _ = p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed);
    }
    super::skipped_shader(&p.shaders).is_none() && !p.shaders.is_empty()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BudgetedWait {
    SkipQuadVariant,
    SkipInFlight,
    Wait(Duration),
    DefaultPath,
}

/// Wait policy when `LARP_PIPELINE_WAIT_MS` is configured (larp#1643).
///
/// - Unset/zero budget or `lasting` pipelines always use `DefaultPath`.
/// - Non-lasting `quad_mask` variants take `SkipQuadVariant` (0 us).
/// - First miss (`dropped_frame == u64::MAX`) spends up to `budget` so fast
///   PSOs still complete in-frame with zero pop-in.
/// - Same-frame repeats (`frame <= dropped_frame`) and cross-frame retries
///   of in-flight mesh pipelines (`is_mesh`) take `SkipInFlight` at 0 us while
///   background workers finish `p.make()`.
/// - Later frames (`frame > dropped_frame`) of non-mesh graphics pipelines
///   fall back to `DefaultPath` to preserve Issue #335 protection.
fn budgeted_wait(
    lasting: bool,
    is_quad_variant: bool,
    is_mesh: bool,
    dropped_frame: u64,
    frame: u64,
    budget: Option<Duration>,
) -> BudgetedWait {
    match budget {
        Some(_) if !lasting && is_quad_variant => BudgetedWait::SkipQuadVariant,
        Some(d) if !lasting && dropped_frame == u64::MAX => BudgetedWait::Wait(d),
        Some(_) if !lasting && (frame <= dropped_frame || is_mesh) => BudgetedWait::SkipInFlight,
        _ => BudgetedWait::DefaultPath,
    }
}

fn record_budget_miss(dropped_frame: &AtomicU64, frame: u64) {
    dropped_frame.fetch_min(frame, Ordering::AcqRel);
}

fn run_budgeted_wait(
    lasting: bool,
    is_quad_variant: bool,
    is_mesh: bool,
    dropped_frame: &AtomicU64,
    frame: u64,
    budget: Option<Duration>,
    wait_fn: impl FnOnce(Duration),
    is_ready: impl FnOnce() -> bool,
) -> BudgetedWait {
    let action = budgeted_wait(
        lasting,
        is_quad_variant,
        is_mesh,
        dropped_frame.load(Ordering::Acquire),
        frame,
        budget,
    );
    if let BudgetedWait::Wait(d) = action {
        wait_fn(d);
        if !is_ready() {
            record_budget_miss(dropped_frame, frame);
        }
    }
    action
}

fn parse_wait_budget(raw: Option<&str>) -> Option<Duration> {
    let ms = raw?.trim().parse::<u64>().ok()?;
    (ms > 0).then(|| Duration::from_millis(ms))
}

/// Opt-in per-frame wait budget (`LARP_PIPELINE_WAIT_MS=<ms>`) for
/// non-lasting graphics pipelines. After an initial budgeted wait misses,
/// non-lasting mesh pipelines stay `SkipInFlight` across frames while
/// background workers complete them, whereas non-mesh graphics pipelines
/// still escalate to `DefaultPath` / `wait_for` on subsequent frames (#335).
/// Unset or 0 keeps the default wait path.
fn pipeline_wait_budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let budget = parse_wait_budget(std::env::var("LARP_PIPELINE_WAIT_MS").ok().as_deref());
        if let Some(d) = budget {
            tracing::info!(
                budget_ms = d.as_millis() as u64,
                "pipelines: graphics pipelines use opt-in per-frame wait budget (LARP_PIPELINE_WAIT_MS)"
            );
        }
        budget
    })
}

/// Whether a draw or dispatch whose pipeline is being made waits for it,
/// however long that takes: nothing is dropped for a pipeline that is
/// being made. On where the title's watchdog can be fed
/// ([`feed_watchdog_at`]: this build of the title); otherwise the frame's
/// budget ([`wait`]) and the waits past it ([`wait_lasting`]).
///
/// Two cold runs dropped the first frames of work the title
/// sets up once and then carries from frame to frame (hair strands, the
/// sky's and the lights' caches), and stayed wrong minutes after every
/// pipeline was made (hair broken, the scene darker); a warm run,
/// same build, dropped almost nothing and was right. A warm run's late
/// pipeline is rare (18 first drops in all of it) and costs one load or
/// compile (a tenth of a second mostly; graphics ones are made on the
/// waiting thread), so it is waited for too.
fn waits_for_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = HEARTBEAT.load(Ordering::Relaxed) != 0;
        tracing::info!(
            on,
            "pipelines: draws and dispatches wait for every pipeline being made, however long (where the title's \
             watchdog is fed)"
        );
        on
    })
}

/// The title's watchdog heartbeat (0: not known for this build).
static HEARTBEAT: AtomicUsize = AtomicUsize::new(0);

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`).
pub(crate) fn feed_watchdog_at(at: usize) {
    HEARTBEAT.store(at, Ordering::Relaxed);
    feeder();
}

/// Whether the watchdog is fed for the whole run and not only while a title
/// thread waits for a pipeline: with GPU-based validation on
/// (`LARP_D3D12_GBV` with the debug layer; `crate::host`). Validation
/// patches every shader, a pipeline's first use then takes a third of a
/// second to a second with no title thread in [`wait_for`], and the
/// world's first frame outlasts the watchdog's 30 seconds (one run
/// was ended by the watchdog). A frame's time under validation
/// says nothing the watchdog should judge.
fn feeds_always() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::host::parse_opt_in_flag(std::env::var_os("LARP_D3D12_DEBUG").as_deref())
            && crate::host::parse_opt_in_flag(std::env::var_os("LARP_D3D12_GBV").as_deref())
    })
}

/// Title threads waiting in [`wait_for`] now.
static IN_WAIT: AtomicU64 = AtomicU64::new(0);

/// A stretch of time in which title threads waited for pipelines
/// ([`wait_for`]), from the first wait to the last one's end with less
/// than a second between waits.
struct Episode {
    began: Instant,
    frame: u64,
    /// Library loads and compiles so far when it began, and those made by
    /// title threads ([`MADE_HERE`]).
    made: u64,
    here: u64,
    waits: u64,
    longest: Duration,
    /// When the last wait ended (`None` while one is under way).
    ended: Option<Instant>,
    /// When it was last said while under way ([`tell_episode`]).
    told: Option<Instant>,
}

static EPISODE: Mutex<Option<Episode>> = Mutex::new(None);

/// Library loads and compiles so far.
fn made_so_far() -> u64 {
    super::blobs::MADE.load(Ordering::Relaxed) + super::blobs::LOADED.load(Ordering::Relaxed)
}

/// Episodes under a second, and their milliseconds (said in the
/// "host pipelines: all made" line).
static SHORT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Waits for `p` until it is made: on this thread if no worker has taken
/// it, else until the worker is done. The watchdog is fed meanwhile
/// ([`feeder`]).
///
/// A compute pipeline is made here too, not put at the front of the queue
/// for a worker: in one cold run a thread that waited hid the title's next
/// dispatch, so one pipeline was made at a time (240 compute
/// pipelines, one or two in flight, 7 of the 8 workers idle). With every
/// pipeline queued at creation ([`created`]) the workers are all busy, and
/// a pipeline put at the front waited for one of them to come free; made
/// here, the title's next need is a compiler of its own beside the
/// workers. (The budgeted waits leave compute to the workers: a compile
/// can take many seconds, and those waits can end.)
fn wait_for(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait until made");
    feeder();
    if IN_WAIT.fetch_add(1, Ordering::Relaxed) == 0 {
        let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
        match episode.as_mut() {
            Some(e) => e.ended = None,
            None => {
                *episode = Some(Episode {
                    began: Instant::now(),
                    frame,
                    made: made_so_far(),
                    here: MADE_HERE.load(Ordering::Relaxed),
                    waits: 0,
                    longest: Duration::ZERO,
                    ended: None,
                    told: None,
                })
            }
        }
    }
    let started = Instant::now();
    let here = claim(p);
    if here {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineMake, frame);
        super::blobs::reset_how();
        make_here(p);
    } else {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineWait, frame);
        // A worker took it ([`claim`] saw it taken; the worker names itself
        // its maker as it takes it): it runs below normal, this thread does
        // not, so it is raised for as long as it makes it.
        boost_maker(p);
        let (lock, done) = &DONE;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut said = Duration::from_secs(60);
        while !p.is_made() {
            held = done.wait_timeout(held, Duration::from_secs(1)).unwrap_or_else(|e| e.into_inner()).0;
            if started.elapsed() >= said {
                said *= 2;
                tracing::warn!(
                    s = started.elapsed().as_secs(),
                    being_made = waiting(),
                    shaders = ?p.shaders,
                    "pipeline: a draw or dispatch is still waiting for it"
                );
            }
        }
    }
    let waited = started.elapsed();
    if long_in_play(waited, holding_input()) {
        // Said for the first 4,096 (then at each power of two): which
        // pipeline a frame of the world stood for, whether this thread made
        // it, and how (`super::blobs::how_made`).
        static SAID: AtomicU64 = AtomicU64::new(0);
        let nth = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if nth <= 4096 || nth.is_power_of_two() {
            tracing::info!(
                ms = waited.as_millis() as u64,
                made_by_this_thread = here,
                how = if here { super::blobs::how_made() } else { "on another thread" },
                compute = p.computes(),
                mesh = p.is_mesh(),
                lasting = p.lasting(),
                warmed = p.warmed.load(Ordering::Relaxed),
                shaders = ?p.shaders,
                nth,
                "pipeline: a draw or dispatch waited for its pipeline in play"
            );
        }
    }
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = episode.as_mut() {
        e.waits += 1;
        e.longest = e.longest.max(waited);
        if IN_WAIT.fetch_sub(1, Ordering::Relaxed) == 1 {
            e.ended = Some(Instant::now());
        }
    } else {
        IN_WAIT.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A wait for a pipeline long enough to be seen as a hitch.
const LONG_WAIT: Duration = Duration::from_millis(250);

/// Whether a wait of `waited` is said in the log ([`wait_for`]): a long one
/// once the title has its input (while it is held at its menu every draw
/// waits for the pipelines being made, and the count across the top says so).
fn long_in_play(waited: Duration, holding: bool) -> bool {
    !holding && waited >= LONG_WAIT
}

/// Ends the episode if no wait is under way and the last ended a second
/// ago or more: said in a line if it took a second or more.
fn end_episode() {
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_ref() else { return };
    let Some(ended) = e.ended else { return };
    if IN_WAIT.load(Ordering::Relaxed) != 0 || ended.elapsed() < Duration::from_secs(1) {
        return;
    }
    let took = ended.duration_since(e.began);
    if took >= Duration::from_secs(1) {
        tracing::debug!(
            frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
            first_frame = e.frame,
            s = format_args!("{:.1}", took.as_secs_f64()),
            pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
            waits = e.waits,
            longest_s = format_args!("{:.1}", e.longest.as_secs_f64()),
            still_being_made = waiting(),
            "pipelines: title threads waited for pipelines being made"
        );
    } else {
        SHORT[0].fetch_add(1, Ordering::Relaxed);
        SHORT[1].fetch_add(took.as_millis() as u64, Ordering::Relaxed);
    }
    *episode = None;
}

/// Says an episode under way every 30 s (its end is said by
/// [`end_episode`]; in one run it never ended, and no single wait reached
/// the minute that [`wait_for`] warns at): how long so far, the pipelines
/// made meanwhile (by anyone: loaded or compiled), and who is making what.
fn tell_episode() {
    const EVERY: Duration = Duration::from_secs(30);
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_mut() else { return };
    if e.told.unwrap_or(e.began).elapsed() < EVERY {
        return;
    }
    e.told = Some(Instant::now());
    let workers = WORKERS.load(Ordering::Relaxed);
    let busy = BUSY.load(Ordering::Relaxed);
    tracing::debug!(
        s = e.began.elapsed().as_secs(),
        first_frame = e.frame,
        frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
        pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
        made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
        waits_ended = e.waits,
        title_threads_waiting = IN_WAIT.load(Ordering::Relaxed),
        title_threads_making = HERE_NOW.load(Ordering::Relaxed),
        workers_making = busy,
        workers_idle = workers.saturating_sub(busy),
        being_made = waiting(),
        "pipelines: title threads are waiting for pipelines being made (every 30 s while it lasts)"
    );
}

/// Starts, once, the thread that feeds the title's watchdog twice a second
/// while pipelines are queued or being made ([`WAITING`]) or a title thread
/// waits for one, or all the time ([`feeds_always`]) (its heartbeat changes,
/// as when the title advances: the watchdog ends the title after 30 seconds
/// without a change), and ends the wait episodes ([`end_episode`]).
///
/// While the queue is not empty, and not only while a title thread waits
/// in here: at its start the title maps its memory pool for some hundred
/// frames' worth of time without ending a frame, in no call of ours, and
/// that stretch grows with what the workers compile beside it (2.3 s with
/// every pipeline loaded from its blob in one run; with the blobs refused
/// and compiled anew, 88 s in another, and three more were ended by
/// the watchdog 30 s into it with no wait of ours under way).
fn feeder() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("larp-watchdog-feed".into()).spawn(|| {
            let mut fed = false;
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let at = HEARTBEAT.load(Ordering::Relaxed);
                if at != 0
                    && (WAITING.load(Ordering::Relaxed) != 0
                        || IN_WAIT.load(Ordering::Relaxed) != 0
                        || AT_PHASES.load(Ordering::Relaxed)
                        || feeds_always())
                {
                    // SAFETY: the heartbeat of this build of the title
                    // (`larp_loader::watchdog_heartbeat`), an aligned
                    // 8-byte value in its mapped data; the title only
                    // stores times there and compares them.
                    unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
                    FEEDS.fetch_add(1, Ordering::Relaxed);
                    if !fed {
                        fed = true;
                        if feeds_always() {
                            tracing::info!("title's watchdog: fed for the whole run (GPU-based validation is on)");
                        } else {
                            tracing::info!("title's watchdog: fed while pipelines are being made");
                        }
                    }
                }
                end_episode();
                tell_episode();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "title's watchdog: no thread to feed it");
        }
    });
}

/// Times the watchdog was fed ([`feeder`]).
static FEEDS: AtomicU64 = AtomicU64::new(0);

/// The waits past the frame's budget ([`wait_lasting`]) go only to work
/// the title asks for once (as first made they did not):
///
/// - Only in the frame a pipeline is first asked for. A program the title
///   runs every frame asks again in the next one and loses one frame's
///   output; one it runs once has no next frame. At world entry in one cold run
///   753 pipelines' lasting work and 562 others
///   were dropped in one frame; "made after drops" showed most of them
///   running every frame (CS_ComputeImposterTransform: 16,294 dispatches
///   dropped over 54 frames), and 15 of the 17 waits were lost, at
///   4 s a frame, until the 60 s the run had were gone.
/// - The pipeline waited for goes to the front of the queue: it waited
///   behind the 1,145 asked for before it, which a 4 s wait cannot outlast.
/// - In place of 60 s per run: waits bank a quarter of the time that
///   passes, up to this, so later once-work (a character baked as it
///   streams in) still finds some, and frames are held for no more than a
///   quarter of any long stretch.
const LASTING_BANK: Duration = Duration::from_secs(8);

/// Puts `p`, asked for and not taken by a worker yet, at the front of the queue.
fn bump(p: &Arc<Pending>) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if p.queue_state.load(Ordering::Relaxed) == REQUESTED {
        // The entry further back is passed over once a worker has taken it.
        queue.requested.push_front(p.clone());
    }
}

/// A draw or dispatch keeps what it would write when its pipeline is still
/// being made:
///
/// - A graphics pipeline no worker has taken yet is made by the title's
///   thread that waits for it, within the frame's wait ([`wait`]), not
///   behind the queued ones. In one run the workers were
///   at the compute programs a change had made new (1,757 queued), and the
///   decoration bake's first draw (`PS_BakeDecorations`) waited
///   its 500 ms for one of them to come free and was dropped: its pipeline
///   was made 0.8 s after its first bind, the driver's part in 11 ms.
///   Graphics pipelines took a driver at most 2.1 s in those runs
///   (90% under 0.45 s); compute pipelines up to 14 s (90% under 2.6 s),
///   and are left to the workers.
/// - A draw or dispatch whose loss lasts ([`Pending::lasting`]) waits on
///   past the frame's wait ([`wait_lasting`]).
///
/// Takes `p` from the queue for the calling thread to make, if it is queued
/// and no worker has taken it ([`Queue::pop`] passes it over then); whether
/// it did.
fn claim(p: &Pending) -> bool {
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let state = p.queue_state.load(Ordering::Relaxed);
    if state != QUEUED && state != REQUESTED {
        return false;
    }
    p.queue_state.store(MAKING, Ordering::Relaxed);
    true
}

/// Makes `p` on this thread ([`claim`]ed): counted as a worker counts it,
/// and the last one made says the queue ran out as a worker would (in one run
/// title threads made the last ones of world entry, and the "all
/// made" line after it never came).
fn make_here(p: &Arc<Pending>) {
    HERE_NOW.fetch_add(1, Ordering::Relaxed);
    p.make();
    HERE_NOW.fetch_sub(1, Ordering::Relaxed);
    MADE_HERE.fetch_add(1, Ordering::Relaxed);
    finished();
}

/// Pipelines made by the title's threads that waited for them ([`claim`]).
static MADE_HERE: AtomicU64 = AtomicU64::new(0);
/// Title threads making a pipeline now ([`make_here`]), workers making one
/// now, and workers started ([`workers`]).
static HERE_NOW: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicU64 = AtomicU64::new(0);
static WORKERS: AtomicU64 = AtomicU64::new(0);

/// Pipelines being made now, by workers and by title threads.
pub(crate) fn making_now() -> u64 {
    BUSY.load(Ordering::Relaxed) + HERE_NOW.load(Ordering::Relaxed)
}

/// What all of a frame's waits past its budget may take ([`wait_lasting`]).
const LASTING_FRAME: Duration = Duration::from_secs(4);

/// Waits on for `p` after the frame's budget ([`wait`]) when what its draw
/// or dispatch writes would be lost for good: up to [`LASTING_FRAME`] for
/// all of a frame's such waits together, and what is banked
/// ([`LASTING_BANK`]), so no frame is held anywhere near the title's watchdog (about 30 s
/// without its main thread advancing, `larp-loader` `hooks`). A compute
/// pipeline is waited for, not made here: one can take a driver many
/// seconds, and a wait can end.
fn wait_lasting(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait past the frame's budget");
    /// The frame `frame_spent` is of; what was taken of it; what is
    /// banked ([`LASTING_BANK`]) and when that was last counted.
    struct Spent {
        frame: u64,
        frame_spent: Duration,
        bank: Option<(Duration, Instant)>,
    }
    static SPENT: Mutex<Spent> = Mutex::new(Spent {
        frame: u64::MAX,
        frame_spent: Duration::ZERO,
        bank: None,
    });
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame != frame {
            (spent.frame, spent.frame_spent) = (frame, Duration::ZERO);
        }
        let now = Instant::now();
        let (banked, at) = spent.bank.unwrap_or((LASTING_BANK, now));
        let room = (banked + now.duration_since(at) / 4).min(LASTING_BANK);
        spent.bank = Some((room, now));
        let left = LASTING_FRAME.saturating_sub(spent.frame_spent).min(room);
        spent.frame_spent += left;
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = banked.saturating_sub(left);
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    if !p.computes() && claim(p) {
        make_here(p);
    } else {
        bump(p);
        until_made(p, left);
    }
    let waited = started.elapsed().min(left);
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame == frame {
            spent.frame_spent = spent.frame_spent.saturating_sub(left - waited);
        }
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = (*banked + (left - waited)).min(LASTING_BANK);
        }
    }
    let kept = p.is_made();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::debug!(
            frame,
            ms = waited.as_millis() as u64,
            kept,
            "pipeline: a draw or dispatch whose loss would last waited for it past the frame's budget (the first)"
        );
    });
    KEPT[usize::from(!kept)].fetch_add(1, Ordering::Relaxed);
    KEPT_MS.fetch_add(waited.as_millis() as u64, Ordering::Relaxed);
}

/// Waits past the frames' budgets ([`wait_lasting`]) that ended with the
/// pipeline made, and those that did not; and their milliseconds.
static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static KEPT_MS: AtomicU64 = AtomicU64::new(0);

/// Waits until `p` is made or `left` has passed. At each wake the worker
/// making it, once one has taken it, is raised to normal priority
/// ([`boost_maker`]), outside `DONE`'s lock; `made` is looked at under the
/// lock before each wait, and set before the lock is taken to notify, so no
/// notification is missed. A pipeline still queued when the wait begins has
/// no maker to raise, and the next wake may be its own completion: the
/// worker that takes it runs at normal priority for an asked pipeline
/// ([`BoostGuard`], up to [`MAX_BOOSTED_REQUESTED`] workers at once).
fn until_made(p: &Pending, left: Duration) {
    let started = Instant::now();
    let (lock, done) = &DONE;
    loop {
        boost_maker(p);
        let held = lock.lock().unwrap_or_else(|e| e.into_inner());
        if p.is_made() {
            break;
        }
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        drop(done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0);
    }
}

/// The key of the quad mask variant of the pipeline with `key`.
fn quad_key(key: &str) -> String {
    blake3::hash(format!("{key} quad mask").as_bytes()).to_hex()[..32].to_owned()
}

/// Title pipelines by key: the title's creation of one the list named
/// gets the one queued or made already, and so does a second creation of
/// the same.
static SHARED: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);

/// Every title pipeline (and quad mask variant) for which `pick` holds.
pub(super) fn every_where(pick: impl Fn(&Pending) -> bool) -> Vec<Arc<Pending>> {
    let shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    shared.as_ref().map_or_else(Vec::new, |all| all.values().filter(|p| pick(p)).cloned().collect())
}

/// The one pipeline with `p`'s key.
pub(crate) fn shared(p: Pending) -> Arc<Pending> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    shared.get_or_insert_with(HashMap::new).entry(p.key.clone()).or_insert_with(|| Arc::new(p)).clone()
}

/// Hands `p` to the workers unless it is queued or made, or one of its
/// shaders is skipped (`LARP_SKIP_PIPELINES`).
fn queue(p: &Arc<Pending>) {
    // One made and released already has its blob: its first draw makes it.
    if p.warmed.load(Ordering::Relaxed) {
        return;
    }
    if super::skipped_shader(&p.shaders).is_none() && !p.shaders.is_empty() {
        start(p, QUEUED);
    }
}

/// Eagerly hands `p` to background workers even if an earlier warmup marked it
/// `warmed` and released its host PSO, so pipelines created during live
/// gameplay or retained world-load mesh pipelines compile before their first draw.
fn queue_eager(p: &Arc<Pending>) {
    if p.is_made() {
        return;
    }
    if super::skipped_shader(&p.shaders).is_none() && !p.shaders.is_empty() {
        start(p, QUEUED);
    }
}

/// At the title's creation of a pipeline: the one with its key, queued for
/// the workers. The first creation starts the listed ones ([`listed`]).
pub(crate) fn created(p: Pending) -> Arc<Pending> {
    static LISTED: std::sync::Once = std::sync::Once::new();
    LISTED.call_once(listed);
    CREATED[usize::from(p.computes())].fetch_add(1, Ordering::Relaxed);
    let p = shared(p);
    let in_play = PHASES_DONE.load(Ordering::Relaxed);
    if in_play && !DRAWN_COMMIT_LOW.load(Ordering::Relaxed) {
        p.retain_in_play.store(true, Ordering::Relaxed);
        queue_eager(&p);
    } else if !holding_input() && keep_proactive_mesh(p.is_mesh()) {
        queue_eager(&p);
    } else {
        queue(&p);
    }
    p
}

/// Queues every pipeline the list of earlier runs names
/// (`super::created`), on a thread of its own, and starts the progress
/// ([`progress`]). The title creates its first pipelines in its first
/// seconds, before its menu; from then the workers have the whole set, the
/// second batch included, which the title itself creates only when its
/// world loads.
///
/// Prewarm quad mask variants ([`Pending::quad_of`]) only for pipeline
/// keys a previous draw requested. Many pipelines share render targets
/// with fading draws but never use the mask. A first request for a new
/// variant is handled by [`ready`], including its usual cache lookup.
fn listed() {
    HOLD.store(true, Ordering::Relaxed);
    let spawned = std::thread::Builder::new().name("larp-pipelines-listed".into()).spawn(|| {
        let began = Instant::now();
        // Before any listed pipeline is queued: those it names are then
        // passed over undescribed (`Pending::make`).
        super::manifest::load();
        let bytes = super::created::container_bytes();
        let mut stored = super::created::ListedShaders::new(&bytes);
        let with_variant = super::created::quads();
        let [mut queued, mut variants, mut without_shader] = [0u64; 3];
        super::created::visit_list(|listed| {
            let shaders: Option<Vec<Arc<Shader>>> = listed
                .shaders
                .iter()
                .map(|(stage, hash)| stored.resolve(stage, hash))
                .collect();
            let Some(shaders) = shaders else {
                without_shader += 1;
                return;
            };
            let p = shared(Pending::new(shaders, listed.graphics()));
            queue(&p);
            queued += 1;
            if p.graphics.is_some() && with_variant.contains(p.key()) {
                queue(&shared(Pending::quad_of(&p)));
                variants += 1;
            }
        });
        tracing::info!(
            listed = queued + without_shader,
            queued,
            quad_mask_variants = variants,
            without_a_stored_shader = without_shader,
            ms = began.elapsed().as_millis() as u64,
            "pipelines: those of the title's creations in earlier runs are queued"
        );
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread to queue the listed ones");
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    }
    progress();
}

/// Whether [`listed`] has queued all it had.
static LISTED_QUEUED: AtomicBool = AtomicBool::new(false);

/// Whether the title is kept at its menu ([`holding_input`]).
static HOLD: AtomicBool = AtomicBool::new(false);

/// Whether the title gets no input yet: from its first creation of a
/// pipeline until the workers' queue has been empty for [`HOLD_EMPTY`]
/// with the listed pipelines queued. The title's menu shows and its world
/// does not start; the menu's own first batch is created within 4 s of
/// the first creation (58,003 graphics pipelines), far
/// faster than the workers make it, so a queue that long empty has no
/// more coming before a button is pressed. Held once: the pipelines the title creates
/// later (the second batch of a first run, with no list; tens in play)
/// are made beside the title.
pub fn holding_input() -> bool {
    HOLD.load(Ordering::Acquire)
}

const HOLD_EMPTY: Duration = Duration::from_secs(3);

/// Whether the title stands in [`wait_until_all_made`] (its watchdog is
/// fed meanwhile, [`feeder`]).
static AT_PHASES: AtomicBool = AtomicBool::new(false);

/// Returns when no pipeline is queued or being made: called on the
/// title's thread where the title itself waits for all its pipeline jobs,
/// at the end of the routine that builds its render phases
/// (`frame_render_phases_create`).
/// That routine's constructors create the
/// title's second batch, some 23,500 pipelines, after the start is
/// pressed, and then wait with no limit for the console's compiles; here
/// a creation returns at once, so that wait is over at once and the world
/// started 23 s later with the batch still being made. In a run whose
/// list named the batch ([`listed`]) the queue is empty by then, and this
/// returns at once; in a first run the title stands on its loading screen
/// until the batch is made, the count at the top ([`progress`]).
pub fn wait_until_all_made() {
    let began = Instant::now();
    let waiting = WAITING.load(Ordering::Relaxed);
    feeder();
    AT_PHASES.store(true, Ordering::Relaxed);
    while WAITING.load(Ordering::Relaxed) > 0 {
        std::thread::sleep(Duration::from_millis(50));
    }
    AT_PHASES.store(false, Ordering::Relaxed);
    publish_phase_flag(&QUEUE, &AVAILABLE, &PHASES_DONE, true);
    let (bg_warm_queued, bg_rolling_queued) = {
        let queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        (queue.bg_warm_unique_ms.len(), queue.bg_rolling_len())
    };
    if bg_rolling_queued > 0 {
        let _ = BG_ROLLING_STARTED.set(Instant::now());
    }
    if bg_warm_queued > 0 || bg_rolling_queued > 0 {
        AVAILABLE.notify_all();
    }
    tracing::info!(
        queued_at_its_start = waiting,
        kept_proactive_mesh = KEPT_PROACTIVE_MESH.load(Ordering::Relaxed),
        bg_warm_unique_ms_queued = bg_warm_queued,
        bg_rolling_upgrade_queued = bg_rolling_queued,
        rolling_content_hits = super::rolling::METRICS.content_hits.load(Ordering::Relaxed),
        rolling_fallback_hits = super::rolling::METRICS.fallback_hits.load(Ordering::Relaxed),
        rolling_legacy_95bc573_hits = super::rolling::METRICS.legacy_95bc573_hits.load(Ordering::Relaxed),
        rolling_abi_refused = super::rolling::METRICS.abi_refused.load(Ordering::Relaxed),
        ms = began.elapsed().as_millis() as u64,
        "pipelines: the title's render phases are built, it was held until every queued pipeline was made"
    );
}

/// Pipelines made of those ever queued (by workers and by title threads).
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// One left the queue made.
fn finished() {
    let n = FINISHED.fetch_add(1, Ordering::Relaxed) + 1;
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        say_drained();
    }
    if n.is_multiple_of(5000) || (n > 50_000 && n.is_multiple_of(500)) {
        let (q_len, q_bytes, written) = super::blobs::queue_stats();
        let shared_len = SHARED
            .try_lock()
            .ok()
            .and_then(|s| s.as_ref().map(|m| m.len()))
            .unwrap_or(0);
        let kept = super::kept();
        let noted = super::created::noted_stats().unwrap_or((0, 0, 0, 0));
        tracing::info!(
            finished = n,
            made = super::blobs::MADE.load(Ordering::Relaxed),
            loaded = super::blobs::LOADED.load(Ordering::Relaxed),
            waiting = WAITING.load(Ordering::Relaxed),
            private_mb = format_args!("{:.1}", crate::host::private_resident() as f64 / 1e6),
            host_alive = super::host::host_pipelines_alive(),
            kept_draws = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
            kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
            kept_proactive_mesh = KEPT_PROACTIVE_MESH.load(Ordering::Relaxed),
            released = RELEASED.load(Ordering::Relaxed),
            evicted = EVICTED.load(Ordering::Relaxed),
            blob_q = q_len,
            blob_q_mb = format_args!("{:.1}", q_bytes as f64 / 1e6),
            blobs_written = written,
            shared_len,
            shader_containers = kept[0],
            shader_containers_mb = format_args!("{:.1}", kept[1] as f64 / 1e6),
            shader_dxil = kept[2],
            shader_dxil_mb = format_args!("{:.1}", kept[3] as f64 / 1e6),
            noted_keys = noted.0,
            noted_fresh = noted.1,
            noted_shaders = noted.2,
            noted_fresh_shaders = noted.3,
            "pipeline ram sample"
        );
    }
}

/// Starts the thread that shows the queue's progress across the top of
/// the picture while pipelines are being made, a bar and "made / of" for
/// the batch since the queue was last empty (while the title is held, and
/// later for a batch of [`SHOWN_FROM`] or more), and that ends the hold.
fn progress() {
    /// A batch smaller than this after the hold is not shown: a handful
    /// made in play would flash the bar.
    const SHOWN_FROM: u64 = 10;
    let spawned = std::thread::Builder::new().name("larp-pipelines-progress".into()).spawn(|| {
        // What was finished when the batch began, and since when the queue is empty.
        let mut batch_from = FINISHED.load(Ordering::Relaxed);
        let mut batch_made_from = super::blobs::MADE.load(Ordering::Relaxed);
        let mut batch_loaded_from = super::blobs::LOADED.load(Ordering::Relaxed);
        let mut batch_passed_from = super::blobs::PASSED_OVER.load(Ordering::Relaxed);
        let mut last_rolling_log_made: u64 = 0;
        let mut empty_since: Option<Instant> = None;
        let mut shown: Option<(u64, u64, bool)> = None;
        let mut last_commit_sample = Instant::now();
        let mut commit_warning_active = false;
        loop {
            std::thread::sleep(Duration::from_millis(250));
            if (keep_graphics_pipelines() || keep_drawn_pipelines_enabled() || keep_mesh_pipelines_cap() > 0)
                && last_commit_sample.elapsed() >= COMMIT_SAMPLE_INTERVAL
            {
                last_commit_sample = Instant::now();
                if let Some(commit) = SystemCommit::sample() {
                    if keep_graphics_pipelines() {
                        let low = commit.headroom() < LOW_COMMIT_HEADROOM_BYTES;
                        if low && !commit_warning_active {
                            commit.report(LOW_COMMIT_HEADROOM_BYTES, "running");
                        }
                        commit_warning_active = low;
                    }
                    if keep_drawn_pipelines_enabled() && drawn_commit_headroom_low(commit.headroom()) {
                        refresh_drawn_commit_guard();
                    }
                }
                if keep_mesh_pipelines_cap() > 0 {
                    refresh_proactive_mem_guard();
                }
            }
            let waiting = WAITING.load(Ordering::Relaxed);
            let made = FINISHED.load(Ordering::Relaxed).saturating_sub(batch_from);
            let of = made + waiting;
            let compiled = super::blobs::MADE.load(Ordering::Relaxed).saturating_sub(batch_made_from);
            let loaded = super::blobs::LOADED.load(Ordering::Relaxed).saturating_sub(batch_loaded_from);
            let passed_over = super::blobs::PASSED_OVER.load(Ordering::Relaxed).saturating_sub(batch_passed_from);
            let loading_cache = (loaded + passed_over) > 0 && (loaded + passed_over) >= compiled;
            let hold = HOLD.load(Ordering::Relaxed);
            if hold && made >= last_rolling_log_made + 5_000 {
                last_rolling_log_made = made;
                tracing::info!(
                    made,
                    of,
                    loaded,
                    passed_over,
                    compiled,
                    rolling_content_hits = super::rolling::METRICS.content_hits.load(Ordering::Relaxed),
                    rolling_fallback_hits = super::rolling::METRICS.fallback_hits.load(Ordering::Relaxed),
                    rolling_legacy_95bc573_hits = super::rolling::METRICS.legacy_95bc573_hits.load(Ordering::Relaxed),
                    rolling_abi_refused = super::rolling::METRICS.abi_refused.load(Ordering::Relaxed),
                    "rolling shaders: menu-hold progress"
                );
            }
            if waiting == 0 {
                let since = *empty_since.get_or_insert_with(Instant::now);
                if hold && LISTED_QUEUED.load(Ordering::Relaxed) && since.elapsed() >= HOLD_EMPTY {
                    publish_phase_flag(&QUEUE, &AVAILABLE, &HOLD, false);
                    let (shader_cache_hits, shader_cache_misses) = crate::shader_cache::counts();
                    // The `_s` times are thread-seconds summed over every
                    // thread since the start, as in the "host pipelines: all
                    // made" line: they run past the wall time with workers
                    // side by side.
                    let secs = |ns: &AtomicU64| ns.load(Ordering::Relaxed) as f64 / 1e9;
                    tracing::info!(
                        made,
                        resident_graphics = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
                        kept_proactive_mesh = KEPT_PROACTIVE_MESH.load(Ordering::Relaxed),
                        warmed_unique_ms = WARMED_UNIQUE_MS.load(Ordering::Relaxed),
                        loaded_with_blob = super::blobs::LOADED.load(Ordering::Relaxed),
                        skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
                        created_without_blob = super::blobs::MADE.load(Ordering::Relaxed),
                        rolling_content_hits = super::rolling::METRICS.content_hits.load(Ordering::Relaxed),
                        rolling_fallback_hits = super::rolling::METRICS.fallback_hits.load(Ordering::Relaxed),
                        rolling_legacy_95bc573_hits = super::rolling::METRICS.legacy_95bc573_hits.load(Ordering::Relaxed),
                        rolling_abi_refused = super::rolling::METRICS.abi_refused.load(Ordering::Relaxed),
                        manifest_skipped = super::manifest::SKIPPED.load(Ordering::Relaxed),
                        translating_s = format_args!("{:.1}", secs(&super::TRANSLATION_NS[0])),
                        waiting_for_translations_s = format_args!("{:.1}", secs(&super::TRANSLATION_NS[1])),
                        workers_making_s = format_args!("{:.1}", secs(&WORKER_NS[1])),
                        pipeline_queue_peak = HOLD_PEAK.load(Ordering::Relaxed),
                        blob_writer_queue_peak = super::blobs::queue_peak(),
                        shader_cache_hits,
                        shader_cache_misses,
                        worker_priority_boosts = BOOSTS.load(Ordering::Relaxed),
                        "pipelines: every queued one is made, the title gets its input"
                    );
                    if preload_asked(std::env::var("LARP_PRELOAD").ok().as_deref()) {
                        preload_done(made);
                    } else {
                        super::blobs::flush_soon();
                    }
                }
                if !HOLD.load(Ordering::Relaxed) {
                    batch_from = FINISHED.load(Ordering::Relaxed);
                    batch_made_from = super::blobs::MADE.load(Ordering::Relaxed);
                    batch_loaded_from = super::blobs::LOADED.load(Ordering::Relaxed);
                    batch_passed_from = super::blobs::PASSED_OVER.load(Ordering::Relaxed);
                    if shown.take().is_some() {
                        crate::overlay::hide_top();
                    }
                    continue;
                }
            } else {
                empty_since = None;
            }
            if (hold || of >= SHOWN_FROM) && shown != Some((made, of, loading_cache)) {
                shown = Some((made, of, loading_cache));
                crate::overlay::show_at_top(progress_panel(made, of, loading_cache));
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread for their progress, the title is not held at its menu");
        publish_phase_flag(&QUEUE, &AVAILABLE, &HOLD, false);
    }
}

/// The progress panel: the count, and a bar under it, the panel widened
/// for a title longer than the English one ([`crate::overlay::Panel::fit`]).
fn progress_panel(made: u64, of: u64, loading_cache: bool) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    const COLUMNS: u16 = 40;
    let key = if loading_cache { "overlay.loading_pipelines" } else { "overlay.compiling_pipelines" };
    let title = larp_core::i18n::text(key);
    let count = format!("{made} / {of}");
    let count_w = larp_core::i18n::display_width(&count) as u16;
    let filled = if of == 0 { u16::MAX } else { (made * u64::from(u16::MAX) / of) as u16 };
    Panel {
        columns: COLUMNS,
        rows: vec![
            Row {
                band: Band::Plain,
                spans: vec![
                    Span { column: 0, text: title.into(), tone: Tone::Text },
                    Span { column: COLUMNS.saturating_sub(count_w), text: count, tone: Tone::Value },
                ],
            },
            Row { band: Band::Meter { parts: vec![(filled, [120, 170, 255])], mark: None, thick: 4 }, spans: Vec::new() },
        ],
    }
    .fit(COLUMNS)
}

/// Title pipelines created (with shaders): graphics and mesh, compute.
static CREATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The frame a wait budget belongs to (none before the first wait) and what
/// was waited of it, or is taken by a thread waiting now.
type FrameSpent = (Option<u64>, Duration);

/// Waits for `p` while frame `frame` has budget left ([`WAIT_BUDGET`]).
///
/// The frame's budget is one for all threads together: a thread that
/// waits takes what is left of it and gives back what it did not use.
/// Counted only when a wait had ended, the budget was one per thread: each
/// of the title's five recording threads began its first wait of a frame
/// with nothing counted yet and waited the whole half second, 2.5 s of
/// waiting in every frame in which pipelines were being made (several runs:
/// "2504 ms waiting for pipelines" in each such frame).
///
/// The budget is the newest frame's: a thread still recording an older
/// frame when a newer one has begun gets nothing. Reset for it, the count
/// went back to that older frame, the next thread on the newer frame reset
/// it again, and each of them waited a whole budget (#4270).
fn run_with_frame_budget(
    spent_lock: &Mutex<FrameSpent>,
    budget: Duration,
    frame: u64,
    f: impl FnOnce(Duration),
) {
    let left = {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        match spent.0 {
            Some(newest) if frame < newest => Duration::ZERO,
            Some(newest) if frame == newest => {
                let left = budget.saturating_sub(spent.1);
                spent.1 += left;
                left
            }
            // No frame yet, or a newer one: its budget begins, taken whole.
            _ => {
                *spent = (Some(frame), budget);
                budget
            }
        }
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    f(left);
    let waited = started.elapsed().min(left);
    {
        let mut spent = spent_lock.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == Some(frame) {
            spent.1 = spent.1.saturating_sub(left - waited);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

fn wait(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait in the frame's budget");
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
    run_with_frame_budget(&SPENT, WAIT_BUDGET, frame, |left| {
        // (A graphics pipeline takes a driver well under the budget mostly;
        // one made here can take longer, and the frame's budget is spent then.)
        if !p.computes() && claim(p) {
            make_here(p);
        } else {
            until_made(p, left);
        }
    });
}

/// Waits up to `budget` per title frame (shared across all threads) for a
/// worker to finish `p`, never calling `make_here()` on the title thread.
fn wait_budgeted(p: &Arc<Pending>, frame: u64, budget: Duration) {
    let _zone = larp_tracy::zone!("pipeline: budgeted worker wait");
    static SPENT: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
    run_with_frame_budget(&SPENT, budget, frame, |left| {
        until_made(p, left);
    });
}

/// Where a pipeline stands with the makers.
const NOT_QUEUED: u8 = 0;
/// Listed, or created by the title, and asked for by nothing yet.
const QUEUED: u8 = 1;
/// A draw or dispatch asks for it now ([`ready`]): ahead of the queued.
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

struct Queue {
    /// Compute pipelines, made ahead of the graphics variants: the slowest
    /// to make start with every worker free, not as the last few. (Each
    /// lane in the order queued: largest shaders first took a quarter
    /// longer, 2,164 s against 1,731 s for the whole set made anew.)
    compute_queued: VecDeque<Arc<Pending>>,
    /// Graphics/mesh pipelines drawn in earlier runs (`drawn-pipelines.txt`)
    /// or created during live gameplay (`retain_in_play`): loaded before
    /// unasked listed pipelines so they claim RAM/commit headroom first.
    drawn_queued: VecDeque<Arc<Pending>>,
    queued: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
    /// Queued compute pipelines being made while they are made in compiler
    /// children (`super::host::isolated_compute_slots`): no more than there
    /// are children, so the other workers make graphics pipelines instead
    /// of waiting for a child.
    compute_making: usize,
    /// Post-load rolling shader/PSO upgrade lanes (`LARP_ROLLING_SHADERS`),
    /// drained only after `PHASES_DONE` at `THREAD_PRIORITY_BELOW_NORMAL`
    /// with capped concurrency ([`super::rolling::bg_concurrency`],
    /// [`rolling_cap_for`]). Drawn/in-play graphics and mesh pipelines,
    /// hottest by draw hits first ([`take_hottest`]), then active compute
    /// pipelines (`CS_HOT` shaders first, [`take_active_compute`]) go right
    /// behind `requested`, ahead of unasked work; the others strictly behind
    /// `requested`, `compute_queued`, `drawn_queued`, and `queued`:
    /// proactive mesh/compute, then long-tail unasked pipelines.
    bg_rolling_active_compute: VecDeque<Arc<Pending>>,
    bg_rolling_drawn: VecDeque<Arc<Pending>>,
    bg_rolling_mesh_compute: VecDeque<Arc<Pending>>,
    bg_rolling_long_tail: VecDeque<Arc<Pending>>,
    bg_rolling_making: usize,
    /// Lowest-priority post-load unique-MS warm-and-drop lane (`LARP_WARM_UNIQUE_MS`).
    /// Never counted in `WAITING`, never blocks `HOLD` or `wait_until_all_made()`.
    /// Drained from the end of the menu hold on all but one steady worker
    /// while the title stands at its menu or loading screen
    /// ([`Queue::pop_before_play`]); what is left at `PHASES_DONE` drains
    /// paced, never on the last free in-play worker ([`bg_warm_cap_in_play`]).
    bg_warm_unique_ms: VecDeque<Arc<Pending>>,
    bg_warm_making: usize,
}

enum Work {
    Pipeline { p: Arc<Pending>, compute_slot: bool },
    BgRollingUpgrade { p: Arc<Pending>, is_drawn: bool },
    BgWarmUniqueMs(Arc<Pending>),
}

impl Queue {
    const fn new() -> Self {
        Self {
            compute_queued: VecDeque::new(),
            drawn_queued: VecDeque::new(),
            queued: VecDeque::new(),
            requested: VecDeque::new(),
            compute_making: 0,
            bg_rolling_active_compute: VecDeque::new(),
            bg_rolling_drawn: VecDeque::new(),
            bg_rolling_mesh_compute: VecDeque::new(),
            bg_rolling_long_tail: VecDeque::new(),
            bg_rolling_making: 0,
            bg_warm_unique_ms: VecDeque::new(),
            bg_warm_making: 0,
        }
    }

    /// Queues a pipeline, or puts a queued one among those asked for.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if p.computes() {
            self.compute_queued.push_back(p.clone());
        } else if p.retain_in_play.load(Ordering::Relaxed) || keep_drawn_pipeline(&p.key) {
            self.drawn_queued.push_back(p.clone());
        } else {
            self.queued.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    /// The next to make, and whether it holds one of the compute slots
    /// (`slots`, [`Queue::compute_making`]) until [`Queue::compute_made`].
    fn pop(&mut self, slots: Option<usize>) -> Option<(Arc<Pending>, bool)> {
        // A requested entry can have been claimed by a title thread ([`claim`]).
        let requested = std::iter::from_fn(|| self.requested.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED);
        if let Some(p) = requested {
            p.queue_state.store(MAKING, Ordering::Relaxed);
            return Some((p, false));
        }
        // A queued entry can have been asked for since, and claimed.
        let compute = slots
            .is_none_or(|n| self.compute_making < n)
            .then(|| {
                std::iter::from_fn(|| self.compute_queued.pop_front())
                    .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED)
            })
            .flatten();
        let (p, slot) = match compute {
            Some(p) => (p, slots.is_some()),
            None => {
                let drawn = std::iter::from_fn(|| self.drawn_queued.pop_front())
                    .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED);
                let next = drawn.or_else(|| {
                    std::iter::from_fn(|| self.queued.pop_front())
                        .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED)
                })?;
                (next, false)
            }
        };
        self.compute_making += usize::from(slot);
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some((p, slot))
    }

    /// A compute pipeline that held a slot ([`Queue::pop`]) is made.
    fn compute_made(&mut self) {
        self.compute_making = self.compute_making.saturating_sub(1);
    }

    fn push_bg_warm_unique_ms(&mut self, p: Arc<Pending>) {
        self.bg_warm_unique_ms.push_back(p);
    }

    fn bg_rolling_len(&self) -> usize {
        self.bg_rolling_active_compute.len()
            + self.bg_rolling_drawn.len()
            + self.bg_rolling_mesh_compute.len()
            + self.bg_rolling_long_tail.len()
    }

    /// Enqueues or promotes `p` into the rolling background upgrade lane at
    /// `tier` (`ROLLING_LONG_TAIL` < `ROLLING_MESH_COMPUTE` < `ROLLING_DRAWN`
    /// < `ROLLING_ACTIVE_COMPUTE`).
    /// Returns `Some(is_new)` if `p` was inserted or promoted.
    fn push_bg_rolling(&mut self, p: &Arc<Pending>, tier: u8) -> Option<bool> {
        let prev = p.rolling_state.load(Ordering::Relaxed);
        if prev >= tier || !p.rolling_stale.load(Ordering::Acquire) {
            return None;
        }
        p.rolling_state.store(tier, Ordering::Relaxed);
        match tier {
            ROLLING_ACTIVE_COMPUTE => self.bg_rolling_active_compute.push_back(p.clone()),
            ROLLING_DRAWN => self.bg_rolling_drawn.push_back(p.clone()),
            ROLLING_MESH_COMPUTE => self.bg_rolling_mesh_compute.push_back(p.clone()),
            _ => self.bg_rolling_long_tail.push_back(p.clone()),
        }
        Some(prev == ROLLING_NONE)
    }

    /// Pops draw-requested work first; then, once `allow_bg_warm`
    /// (`PHASES_DONE`) and below `bg_rolling_cap`, the rolling upgrade of the
    /// hottest drawn graphics/mesh pipeline ([`take_hottest`]) and, once none
    /// is left, of an active compute pipeline (`CS_HOT` first,
    /// [`take_active_compute`]), so visible geometry swaps live within
    /// seconds of gameplay instead of waiting behind every active compute
    /// shader, even while unasked pipelines are still queued; then the rest
    /// of the normal work (`compute` -> `drawn/in-play` -> `queued`), then
    /// the other rolling upgrades (`mesh/compute` -> `long_tail`) and unique-MS
    /// warm-and-drop only when all higher lanes are empty and active
    /// background jobs (rolling and warm together) are below `bg_warm_cap`
    /// ([`Queue::pop_bg_warm`]).
    fn pop_with_bg(
        &mut self,
        slots: Option<usize>,
        allow_bg_warm: bool,
        bg_rolling_cap: usize,
        bg_warm_cap: usize,
    ) -> Option<Work> {
        let requested = self.requested.iter().any(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED);
        if allow_bg_warm
            && !requested
            && bg_rolling_cap > 0
            && self.bg_rolling_making < bg_rolling_cap
            && let Some(p) = take_hottest(&mut self.bg_rolling_drawn)
                .or_else(|| take_active_compute(&mut self.bg_rolling_active_compute))
        {
            p.rolling_state.store(ROLLING_UPGRADING, Ordering::Relaxed);
            self.bg_rolling_making += 1;
            return Some(Work::BgRollingUpgrade { p, is_drawn: true });
        }
        if let Some((p, compute_slot)) = self.pop(slots) {
            return Some(Work::Pipeline { p, compute_slot });
        }
        if !allow_bg_warm {
            return None;
        }
        if bg_rolling_cap > 0 && self.bg_rolling_making < bg_rolling_cap {
            let next_rolling = take_hottest(&mut self.bg_rolling_drawn)
                .map(|p| (p, true))
                .or_else(|| {
                    std::iter::from_fn(|| self.bg_rolling_mesh_compute.pop_front())
                        .find(|p| {
                            p.rolling_stale.load(Ordering::Acquire)
                                && p.rolling_state.load(Ordering::Relaxed) == ROLLING_MESH_COMPUTE
                        })
                        .map(|p| (p, false))
                })
                .or_else(|| {
                    std::iter::from_fn(|| self.bg_rolling_long_tail.pop_front())
                        .find(|p| {
                            p.rolling_stale.load(Ordering::Acquire)
                                && p.rolling_state.load(Ordering::Relaxed) == ROLLING_LONG_TAIL
                        })
                        .map(|p| (p, false))
                });
            if let Some((p, is_drawn)) = next_rolling {
                p.rolling_state.store(ROLLING_UPGRADING, Ordering::Relaxed);
                self.bg_rolling_making += 1;
                return Some(Work::BgRollingUpgrade { p, is_drawn });
            }
        }
        self.pop_bg_warm(bg_warm_cap)
    }

    /// The next unique-MS warm-and-drop while fewer than `cap` background
    /// jobs (rolling upgrades included) are under way: a warm never takes
    /// the last worker the rolling lane left free. Skips pipelines a draw
    /// asked for or that are made since they were queued.
    fn pop_bg_warm(&mut self, cap: usize) -> Option<Work> {
        if self.bg_warm_making + self.bg_rolling_making >= cap {
            return None;
        }
        let p = std::iter::from_fn(|| self.bg_warm_unique_ms.pop_front())
            .find(|p| !p.is_made() && p.asked.load(Ordering::Relaxed) == u64::MAX)?;
        self.bg_warm_making += 1;
        Some(Work::BgWarmUniqueMs(p))
    }

    /// [`Queue::pop`]'s normal work, then a warm with up to `warm_cap`
    /// under way: between the menu hold and the render phases, when no
    /// rolling upgrade runs yet ([`warm_open_before_play`]).
    fn pop_before_play(&mut self, slots: Option<usize>, warm_cap: usize) -> Option<Work> {
        if let Some((p, compute_slot)) = self.pop(slots) {
            return Some(Work::Pipeline { p, compute_slot });
        }
        self.pop_bg_warm(warm_cap)
    }

    fn bg_rolling_done(&mut self) -> (usize, usize) {
        self.bg_rolling_making = self.bg_rolling_making.saturating_sub(1);
        (self.bg_rolling_len(), self.bg_rolling_making)
    }

    fn bg_warm_done(&mut self) -> (usize, usize) {
        self.bg_warm_making = self.bg_warm_making.saturating_sub(1);
        (self.bg_warm_unique_ms.len(), self.bg_warm_making)
    }
}
static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();
/// Takes the active compute pipeline to upgrade next: a `CS_HOT` shader
/// ([`Pending::cs_hot`]) ahead of any other, then the most dispatch hits so
/// far (the earliest queued among equals), dropping entries that were
/// upgraded or abandoned since they were queued.
fn take_active_compute(active: &mut VecDeque<Arc<Pending>>) -> Option<Arc<Pending>> {
    active.retain(|p| {
        p.rolling_stale.load(Ordering::Acquire)
            && p.rolling_state.load(Ordering::Relaxed) == ROLLING_ACTIVE_COMPUTE
    });
    let mut best: Option<(usize, (bool, u64))> = None;
    for (i, p) in active.iter().enumerate() {
        let rank = (p.cs_hot(), p.rolling_hits.load(Ordering::Relaxed));
        if best.is_none_or(|(_, most)| rank > most) {
            best = Some((i, rank));
        }
    }
    active.remove(best?.0)
}

/// Takes the drawn rolling upgrade with the most draw/dispatch hits so far
/// (the earliest queued among equals), dropping entries that were upgraded,
/// promoted or abandoned since they were queued. Counts keep growing while
/// pipelines wait, so each pop re-ranks the drawn tier (a few thousand
/// atomic loads at most, once per background compile).
fn take_hottest(drawn: &mut VecDeque<Arc<Pending>>) -> Option<Arc<Pending>> {
    drawn.retain(|p| {
        p.rolling_stale.load(Ordering::Acquire)
            && p.rolling_state.load(Ordering::Relaxed) == ROLLING_DRAWN
    });
    let mut best: Option<(usize, u64)> = None;
    for (i, p) in drawn.iter().enumerate() {
        let hits = p.rolling_hits.load(Ordering::Relaxed);
        if best.is_none_or(|(_, most)| hits > most) {
            best = Some((i, hits));
        }
    }
    drawn.remove(best?.0)
}

static BG_ROLLING_STARTED: OnceLock<Instant> = OnceLock::new();
static BG_ROLLING_LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);

fn enqueue_bg_rolling_upgrade(p: &Arc<Pending>, tier: u8) {
    if !super::rolling::enabled() {
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(is_new) = queue.push_bg_rolling(p, tier) {
        if is_new {
            super::rolling::METRICS
                .total_queued
                .fetch_add(1, Ordering::Relaxed);
        }
        if (tier == ROLLING_DRAWN || tier == ROLLING_ACTIVE_COMPUTE)
            && !p.rolling_counted_drawn.swap(true, Ordering::Relaxed)
        {
            super::rolling::METRICS
                .drawn_queued
                .fetch_add(1, Ordering::Relaxed);
        }
        if PHASES_DONE.load(Ordering::Acquire) {
            let _ = BG_ROLLING_STARTED.set(Instant::now());
            AVAILABLE.notify_one();
        }
    }
}

fn enqueue_bg_warm_unique_ms(p: &Arc<Pending>) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    queue.push_bg_warm_unique_ms(p.clone());
    if warm_lane_open() {
        AVAILABLE.notify_one();
    }
}

/// Queues `p`, or puts it ahead of the queued for a draw that asks. Queue
/// changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    // An ask looks under the lock ([`Queue::push`]): a worker may be about
    // to release the pipeline it is making ([`Pending::make`]).
    if priority != REQUESTED && p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            let waiting = WAITING.fetch_add(1, Ordering::Relaxed) + 1;
            PEAK.fetch_max(waiting, Ordering::Relaxed);
            HOLD_PEAK.fetch_max(waiting, Ordering::Relaxed);
        }
        AVAILABLE.notify_one();
    }
}

/// Waits on `available` under `queue` until either `should_retire()` is true
/// (returning `None` immediately without claiming work) or `pop(&mut q)` yields
/// an item. Checking `should_retire()` before every `pop` — including after
/// every condvar wake — ensures sleeping excess workers retire on a phase
/// transition instead of claiming a post-transition burst item or sleeping
/// indefinitely.
fn wait_or_retire<Q, T>(
    queue: &Mutex<Q>,
    available: &Condvar,
    mut should_retire: impl FnMut() -> bool,
    mut pop: impl FnMut(&mut Q) -> Option<T>,
) -> Option<T> {
    let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if should_retire() {
            return None;
        }
        if let Some(item) = pop(&mut q) {
            return Some(item);
        }
        q = available.wait(q).unwrap_or_else(|e| e.into_inner());
    }
}

/// Publishes `flag = value` while holding `queue` and wakes every worker
/// sleeping on `available` so no waiter can miss the phase transition before
/// entering `available.wait` (and no retiring worker can swallow a later
/// `notify_one()`).
fn publish_phase_flag<Q>(queue: &Mutex<Q>, available: &Condvar, flag: &AtomicBool, value: bool) {
    let _q = queue.lock().unwrap_or_else(|e| e.into_inner());
    flag.store(value, Ordering::Release);
    available.notify_all();
}

/// How many background jobs the unique-MS warm lane may keep under way in
/// each phase ([`bg_warm_cap_before_play`], [`bg_warm_cap_in_play`]).
#[derive(Clone, Copy)]
struct WarmCaps {
    before_play: usize,
    in_play: usize,
}

fn next_work(
    worker: usize,
    steady: usize,
    in_play: usize,
    bg_rolling_cap: usize,
    bg_warm_cap: WarmCaps,
) -> Option<Work> {
    wait_or_retire(
        &QUEUE,
        &AVAILABLE,
        || leaves_for_phase(worker, steady, in_play, holding_input(), PHASES_DONE.load(Ordering::Acquire)),
        |queue| {
            let slots = super::host::isolated_compute_slots();
            if PHASES_DONE.load(Ordering::Acquire) {
                queue.pop_with_bg(slots, true, bg_rolling_cap, bg_warm_cap.in_play)
            } else if warm_open_before_play(LISTED_QUEUED.load(Ordering::Relaxed), holding_input())
            {
                queue.pop_before_play(slots, bg_warm_cap.before_play)
            } else {
                queue.pop_with_bg(slots, false, bg_rolling_cap, bg_warm_cap.in_play)
            }
        },
    )
}

/// How many workers make pipelines: three quarters of the logical
/// processors, 2 to 24. A worker is busy for the whole of a compile (the
/// driver's compiler runs on the calling thread), and the whole set is
/// made while the title stands at its menu ([`holding_input`]), where it
/// has little to do itself. On a 32-thread PC (16 cores) the
/// driver's compiles run side by side, at a cost each: the 176 compute
/// pipelines over 0.2 s that one run made one or two at a time took 344 s
/// there, 427 s with eight in flight (1.24 times as long each)
/// and 710 s with 24 (an offline warm of that time on an empty cache, our
/// translation on the same threads, 2.06 times): 8 / 1.24 = 6.5 and
/// 24 / 2.06 = 11.7 compiles' worth at once. Offline, 32 threads made the
/// 83,579 listed pipelines anew in 253 s.
///
/// Fewer on a PC with less memory ([`default_workers_for`]), and more
/// while the title is held at its menu ([`hold_workers_for`]): the second
/// count, of which those past the first leave when the hold ends.
/// `LARP_PRELOAD_THREADS` (or `LARP_PRELOAD_CPU`) sets one count for both:
/// How many workers stay alive once world loading has finished
/// (`PHASES_DONE`). Keeping at most two `BELOW_NORMAL` compiler threads
/// during active gameplay avoids an 8-12 thread `nvgpucomp64.dll` CPU and
/// memory storm when newly encountered city pipelines compile in play.
fn in_play_workers_for(steady: usize) -> usize {
    steady.min(2)
}

/// How many workers make pipelines: `(steady, while_held, in_play)`.
///
/// `LARP_PRELOAD_THREADS` / `LARP_PRELOAD_CPU` set the startup/hold worker
/// count with `low`, `medium`, `high`, `max` or a number; the in-play count is
/// independently capped to at most 2 so bundled launchers with
/// `LARP_PRELOAD_THREADS=high` also retire excess compiler workers in play.
fn worker_count() -> (usize, usize, usize) {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    let ram_gib = total_ram_gib();
    let default = default_workers_for(logical, ram_gib);
    let env_val = std::env::var("LARP_PRELOAD_THREADS")
        .or_else(|_| std::env::var("LARP_PRELOAD_CPU"))
        .ok();
    let asked = match env_val.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("low") => Some((logical / 4).max(1)),
        Some("medium" | "med") => Some((logical / 2).max(2)),
        Some("high") => Some((logical * 3 / 4).clamp(2, 24)),
        Some("max" | "full") => Some(logical.clamp(2, 32)),
        Some(n) => n.parse::<usize>().ok().map(|v| v.clamp(1, 32)),
        None => None,
    };
    let (workers, while_held, in_play) = match asked {
        Some(n) => (n, n, in_play_workers_for(n)),
        None => (default, hold_workers_for(logical, ram_gib), in_play_workers_for(default)),
    };
    tracing::info!(workers, while_held, in_play, logical, ram_gib = ?ram_gib, "host pipeline workers: started");
    (workers, while_held, in_play)
}

/// Installed physical RAM in GiB (rounded down), or `None` if unavailable.
fn total_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..unsafe { std::mem::zeroed() }
    };
    // SAFETY: `dwLength` is initialized to the struct's exact size.
    if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 && mem.ullTotalPhys > 0 {
        Some(mem.ullTotalPhys >> 30)
    } else {
        None
    }
}

/// Default pipeline compiler worker count: scaled to CPU threads AND capped by
/// physical RAM so concurrent D3D12 driver compiles (~400–600 MB working set each)
/// do not exhaust system memory or thrash the pagefile on 16–32 GiB PCs.
///
/// Measured on 12 threads with 32 GiB, the whole set made anew (83,961
/// pipelines, the driver's own cache empty): 8 workers 2,104 s and 9.9 GB
/// private at most, 9 workers 1,854 s and 9.5 GB, 12 workers 1,723 s and
/// 11.5 GB with 13 GB of the PC's memory still free.
fn default_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    let cpu_target = (logical * 3 / 4).clamp(2, 24);
    cpu_target.min(memory_cap(ram_gib)).max(2)
}

/// Concurrent rolling upgrades with `workers` live in-play workers: `asked`,
/// leaving at least one worker free for pipelines gameplay asks for meanwhile.
fn rolling_cap_for(asked: usize, workers: usize) -> usize {
    asked.min(workers.saturating_sub(1).max(1))
}

/// Breather (ms) after each background rolling PSO compile: keeps hot
/// actively-drawn and active-compute pipelines upgrading at `base_ms`, while
/// pacing never-drawn long-tail compiles (`is_drawn == false`) gently so they
/// do not contend with gameplay CPU/driver locks. `base_ms == 0` honours an
/// explicit `LARP_ROLLING_PACE_MS=0` override.
fn rolling_pace_ms_for(base_ms: u64, is_drawn: bool) -> u64 {
    if base_ms == 0 {
        0
    } else if is_drawn {
        base_ms
    } else {
        base_ms.max(25)
    }
}

/// The most workers a PC's memory lets compile at once.
fn memory_cap(ram_gib: Option<u64>) -> usize {
    // (A PC sold with n GiB reports a little under it: 31 for 32.)
    match ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 12,
        Some(gb) if gb <= 64 => 16,
        Some(_) => 24,
        None => 8,
    }
}

/// How many workers make pipelines while the title is held at its menu
/// ([`holding_input`]): one for each logical processor, up to 24 and to what
/// the memory lets ([`memory_cap`]). The title draws its menu and nothing
/// else then, and the workers stay below its threads' priority.
fn hold_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    logical.clamp(2, 24).min(memory_cap(ram_gib)).max(default_workers_for(logical, ram_gib))
}

/// Whether worker `index` leaves: one of those only the hold has
/// ([`hold_workers_for`]), once the hold is over.
#[cfg_attr(not(test), allow(dead_code))]
fn leaves(index: usize, steady: usize, holding: bool) -> bool {
    index >= steady && !holding
}

/// Whether worker `index` leaves given the current phase:
/// - While `holding`: all `while_held` workers stay.
/// - While `!holding && !phases_done`: workers `>= steady` leave.
/// - Once `!holding && phases_done` (in play): workers `>= in_play` leave.
fn leaves_for_phase(index: usize, steady: usize, in_play: usize, holding: bool, phases_done: bool) -> bool {
    if holding {
        return false;
    }
    let cap = if phases_done { in_play } else { steady };
    index >= cap
}

/// The pipeline workers' stack size, if not the default (2 MiB).
///
/// The host driver compiles on these threads: under Wine, vkd3d-proton's
/// DXIL to SPIR-V translation recurses deep enough to pass 2 MiB on some of
/// the title's programs (taken from the Darner fork, `0a7cc751e`).
/// `LARP_WORKER_STACK_MB=<n>` sets it (`0`: the default); unset, 64 MiB
/// under Wine, the default elsewhere. Reserved, not committed: it costs
/// address space, not memory.
fn worker_stack() -> Option<usize> {
    let mb = std::env::var("LARP_WORKER_STACK_MB").ok().and_then(|v| v.trim().parse::<usize>().ok());
    match mb {
        Some(0) => None,
        Some(mb) => Some(mb.min(1024) << 20),
        None => crate::host::on_wine().then_some(64 << 20),
    }
}

/// Maximum concurrent workers temporarily raised to `THREAD_PRIORITY_NORMAL`
/// while building draw-requested (`asked != u64::MAX`) pipelines during play.
/// Capping at 4 avoids `BELOW_NORMAL` priority inversion against DirectStorage
/// and background threads on critical-path PSOs (including `ask_ahead` quad
/// variants) while leaving remaining workers at `BELOW_NORMAL` so background
/// compilation cannot starve recording threads.
const MAX_BOOSTED_REQUESTED: usize = 4;
static BOOSTED_REQUESTED: AtomicUsize = AtomicUsize::new(0);

/// RAII lease for one `THREAD_PRIORITY_NORMAL` worker slot; releases on drop
/// even if `Pending::make` unwinds.
struct BoostGuard<'a> {
    counter: &'a AtomicUsize,
}

impl<'a> BoostGuard<'a> {
    fn try_acquire(counter: &'a AtomicUsize, cap: usize) -> Option<Self> {
        counter
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < cap).then_some(n + 1)
            })
            .ok()
            .map(|_| Self { counter })
    }
}

impl Drop for BoostGuard<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Release);
    }
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum WorkerPrio {
            Normal,
            BelowNormal,
            Lowest,
        }
        let (steady, while_held, in_play) = worker_count();
        let bg_rolling_cap = rolling_cap_for(super::rolling::bg_concurrency(), in_play);
        let bg_rolling_pace_ms = super::rolling::pace_ms();
        let bg_warm_cap = WarmCaps {
            before_play: bg_warm_cap_before_play(steady),
            in_play: bg_warm_cap_in_play(in_play, steady),
        };
        let bg_warm_pace_ms = warm_pace_ms();
        if warm_unique_ms_enabled() {
            tracing::info!(
                before_play = bg_warm_cap.before_play,
                in_play = bg_warm_cap.in_play,
                in_play_pace_ms = bg_warm_pace_ms,
                "pipelines: unique-mesh-shader warm-and-drop runs from the end of the menu hold, \
                 at most this many at once before the render phases and in play \
                 (LARP_WARM_UNIQUE_MS_PACE_MS paces it in play)"
            );
        }
        for i in 0..while_held {
            let mut builder = std::thread::Builder::new().name(format!("larp-pipelines-{i}"));
            if let Some(stack) = worker_stack() {
                builder = builder.stack_size(stack);
            }
            let spawned = builder.spawn(move || {
                    register_worker(i);
                    // Its lock and mark ([`PRIORITY_LOCKS`], [`BOOSTED`]); a
                    // worker past them has its own, which no waiter raises by.
                    let spare = (Mutex::new(()), AtomicU8::new(BOOST_NONE));
                    let (lock, mark) = match (PRIORITY_LOCKS.get(i), BOOSTED.get(i)) {
                        (Some(lock), Some(mark)) => (lock, mark),
                        _ => (&spare.0, &spare.1),
                    };
                    let mut prio: Option<WorkerPrio> = None;
                    // Not over a raise a thread waiting for this worker's
                    // pipeline made meanwhile ([`boost_maker`]): raised, it
                    // stays so until [`after_made`] ([`set_own_priority`]).
                    let set_prio = |cur: &mut Option<WorkerPrio>, want: WorkerPrio| {
                        *cur = set_own_priority(lock, mark, *cur, want, |want| {
                            // SAFETY: a plain call on our own thread.
                            unsafe {
                                use windows::Win32::System::Threading::*;
                                let p = match want {
                                    WorkerPrio::Normal => THREAD_PRIORITY_NORMAL,
                                    WorkerPrio::BelowNormal => THREAD_PRIORITY_BELOW_NORMAL,
                                    WorkerPrio::Lowest => THREAD_PRIORITY_LOWEST,
                                };
                                let _ = SetThreadPriority(GetCurrentThread(), p);
                            }
                        });
                    };
                    loop {
                        let asked = Instant::now();
                        let Some(work) = next_work(i, steady, in_play, bg_rolling_cap, bg_warm_cap) else {
                            WORKERS.fetch_sub(1, Ordering::Relaxed);
                            return;
                        };
                        match work {
                            Work::Pipeline { p, compute_slot: slot } => {
                                // Named as its maker from here until it is done
                                // ([`Making`]), for a thread that waits for it
                                // to raise ([`boost_maker`]).
                                p.maker.store(worker_id(i), Ordering::SeqCst);
                                // Below the title's own threads (loading, recording),
                                // except while held at the menu (`raise_in_hold`), or
                                // for up to `MAX_BOOSTED_REQUESTED` workers serving a
                                // draw-requested pipeline during gameplay.
                                let hold_raise = raised_now(holding_input(), raise_in_hold());
                                let boost = (!hold_raise && p.asked.load(Ordering::Relaxed) != u64::MAX)
                                    .then(|| BoostGuard::try_acquire(&BOOSTED_REQUESTED, MAX_BOOSTED_REQUESTED))
                                    .flatten();
                                let want = if hold_raise || boost.is_some() {
                                    WorkerPrio::Normal
                                } else {
                                    WorkerPrio::BelowNormal
                                };
                                set_prio(&mut prio, want);
                                let began = Instant::now();
                                BUSY.fetch_add(1, Ordering::Relaxed);
                                {
                                    // Cleared however `make` ends: no stale maker
                                    // for a waiter to raise.
                                    let _making = Making::new(&p.maker, worker_id(i));
                                    p.make();
                                }
                                // Raised by a waiter meanwhile: only the worker
                                // sets itself back, at its next work ([`after_made`]).
                                if after_made(lock, mark, Some(true)).is_none() {
                                    prio = None;
                                }
                                if slot {
                                    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).compute_made();
                                    AVAILABLE.notify_all();
                                }
                                BUSY.fetch_sub(1, Ordering::Relaxed);
                                drop(boost);
                                let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
                                WORKER_NS[0].fetch_add(ns(began - asked), Ordering::Relaxed);
                                WORKER_NS[1].fetch_add(ns(began.elapsed()), Ordering::Relaxed);
                                finished();
                            }
                            Work::BgRollingUpgrade { p, is_drawn } => {
                                // Lowest normal-class priority post-load rolling PSO upgrade:
                                // strictly below both title threads (Normal) and DirectStorage
                                // streaming workers (BelowNormal), yet above `THREAD_PRIORITY_IDLE`
                                // so it never starves; never touches WAITING or the progress overlay.
                                set_prio(&mut prio, WorkerPrio::Lowest);
                                let (upgraded, swapped) = p.upgrade_rolling_once();
                                if upgraded && p.computes() {
                                    let cs_hot = p.cs_hot();
                                    if swapped || cs_hot {
                                        let n = super::rolling::METRICS
                                            .compute_swapped
                                            .fetch_add(u64::from(swapped), Ordering::Relaxed)
                                            + u64::from(swapped);
                                        let elapsed_s = BG_ROLLING_STARTED.get().map_or(0, |t| t.elapsed().as_secs());
                                        let shader = &p.shaders[0].hash;
                                        if swapped {
                                            tracing::info!(
                                                shader = %shader,
                                                cs_hot,
                                                compute_swapped = n,
                                                elapsed_s,
                                                "rolling_upgrade: compute pipeline live-swapped to the new translator's DXIL"
                                            );
                                        } else {
                                            tracing::info!(
                                                shader = %shader,
                                                cs_hot,
                                                elapsed_s,
                                                "rolling_upgrade: compute pipeline upgraded, not resident (its next dispatch loads the new PSO)"
                                            );
                                        }
                                    }
                                }
                                let pace_ms = rolling_pace_ms_for(bg_rolling_pace_ms, is_drawn);
                                if upgraded && pace_ms > 0 {
                                    std::thread::sleep(Duration::from_millis(pace_ms));
                                }
                                let (remaining, active) = {
                                    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                                    q.bg_rolling_done()
                                };
                                AVAILABLE.notify_all();
                                if upgraded {
                                    let total_up = super::rolling::METRICS
                                        .total_upgraded
                                        .fetch_add(1, Ordering::Relaxed)
                                        + 1;
                                    let drawn_up = if is_drawn || p.rolling_counted_drawn.load(Ordering::Relaxed) {
                                        super::rolling::METRICS
                                            .drawn_upgraded
                                            .fetch_add(1, Ordering::Relaxed)
                                            + 1
                                    } else {
                                        super::rolling::METRICS.drawn_upgraded.load(Ordering::Relaxed)
                                    };
                                    if swapped {
                                        super::rolling::METRICS
                                            .live_swapped
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                    let now_ms = crate::host::now_ms();
                                    let last_ms = BG_ROLLING_LAST_LOG_MS.load(Ordering::Relaxed);
                                    let periodic = total_up.is_multiple_of(100)
                                        || now_ms.saturating_sub(last_ms) >= 15_000;
                                    if periodic
                                        && BG_ROLLING_LAST_LOG_MS
                                            .compare_exchange(
                                                last_ms,
                                                now_ms,
                                                Ordering::Relaxed,
                                                Ordering::Relaxed,
                                            )
                                            .is_ok()
                                    {
                                        let drawn_q = super::rolling::METRICS
                                            .drawn_queued
                                            .load(Ordering::Relaxed);
                                        let total_q = super::rolling::METRICS
                                            .total_queued
                                            .load(Ordering::Relaxed);
                                        let swapped_n = super::rolling::METRICS
                                            .live_swapped
                                            .load(Ordering::Relaxed);
                                        let elapsed_s = BG_ROLLING_STARTED
                                            .get()
                                            .map_or(0, |t| t.elapsed().as_secs());
                                        tracing::info!(
                                            "rolling_upgrade: {drawn_up}/{drawn_q} drawn upgraded \
                                             (total {total_up}/{total_q}, live_swapped={swapped_n}, elapsed_s={elapsed_s})"
                                        );
                                    }
                                }
                                if remaining == 0 && active == 0 {
                                    let total_up = super::rolling::METRICS
                                        .total_upgraded
                                        .load(Ordering::Relaxed);
                                    if total_up > 0 {
                                        let drawn_up = super::rolling::METRICS
                                            .drawn_upgraded
                                            .load(Ordering::Relaxed);
                                        let drawn_q = super::rolling::METRICS
                                            .drawn_queued
                                            .load(Ordering::Relaxed);
                                        let total_q = super::rolling::METRICS
                                            .total_queued
                                            .load(Ordering::Relaxed);
                                        let swapped_n = super::rolling::METRICS
                                            .live_swapped
                                            .load(Ordering::Relaxed);
                                        let elapsed_s = BG_ROLLING_STARTED
                                            .get()
                                            .map_or(0, |t| t.elapsed().as_secs());
                                        tracing::info!(
                                            "rolling_upgrade: complete — {drawn_up}/{drawn_q} drawn upgraded \
                                             (total {total_up}/{total_q}, live_swapped={swapped_n}, elapsed_s={elapsed_s})"
                                        );
                                        super::blobs::flush_soon();
                                        super::library::evaluate_compaction();
                                        super::library::recycle_soon(true);
                                    }
                                }
                            }
                            Work::BgWarmUniqueMs(p) => {
                                // Lowest-priority post-load warm-and-drop: never competes
                                // with gameplay CPU, never touches WAITING or progress overlay.
                                set_prio(&mut prio, WorkerPrio::Lowest);
                                let _ = BG_WARM_STARTED.set(Instant::now());
                                let did_warm = p.warm_unique_ms_once();
                                if did_warm && PHASES_DONE.load(Ordering::Acquire) {
                                    WARMED_IN_PLAY.fetch_add(1, Ordering::Relaxed);
                                    if bg_warm_pace_ms > 0 {
                                        std::thread::sleep(Duration::from_millis(bg_warm_pace_ms));
                                    }
                                }
                                let (remaining, active) = {
                                    let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                                    q.bg_warm_done()
                                };
                                AVAILABLE.notify_all();
                                if remaining == 0 && active == 0 {
                                    let warmed = WARMED_UNIQUE_MS.load(Ordering::Relaxed);
                                    if warmed > 0 {
                                        let elapsed_s = BG_WARM_STARTED
                                            .get()
                                            .map_or(0, |t| t.elapsed().as_secs());
                                        tracing::info!(
                                            warmed_unique_ms = warmed,
                                            warmed_in_play = WARMED_IN_PLAY.load(Ordering::Relaxed),
                                            in_play = PHASES_DONE.load(Ordering::Acquire),
                                            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
                                            elapsed_s,
                                            "pipelines: post-load background unique-mesh-shader warm-and-drop complete"
                                        );
                                    }
                                }
                            }
                        }
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "host pipeline workers: one not started");
            } else {
                WORKERS.fetch_add(1, Ordering::Relaxed);
                running = true;
            }
        }
        running
    })
}

/// Whether the workers run at normal priority while the title is held at
/// its menu ([`holding_input`]), and below normal only from then on.
/// `LARP_PIPELINE_HOLD_PRIORITY=normal|below`.
fn raise_in_hold() -> bool {
    static RAISE: OnceLock<bool> = OnceLock::new();
    *RAISE.get_or_init(|| parse_raise_in_hold(std::env::var("LARP_PIPELINE_HOLD_PRIORITY").ok().as_deref()))
}

fn parse_raise_in_hold(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("normal" | "1") => true,
        Some("below" | "below_normal" | "0") => false,
        _ => RAISE_IN_HOLD_DEFAULT,
    }
}

const RAISE_IN_HOLD_DEFAULT: bool = false;

/// Whether a worker runs at normal priority for the pipeline it makes next.
fn raised_now(holding: bool, raise_in_hold: bool) -> bool {
    holding && raise_in_hold
}

/// Workers a waiting thread can raise ([`boost_maker`]); any past these
/// keep their own priority throughout.
const BOOSTABLE: usize = 64;

/// Each worker's thread, duplicated with only the rights to set and read
/// its priority ([`register_worker`]); 0 before it starts or if that
/// failed. Never closed: a waiter may hold one it just read, and a closed
/// handle's value can be reused for another object; a thread that left
/// keeps a valid handle its priority calls fail on.
static WORKER_HANDLES: [AtomicUsize; BOOSTABLE] = [const { AtomicUsize::new(0) }; BOOSTABLE];

/// Boost state per worker in [`BOOSTED`]: unboosted, provisionally
/// checking ownership under [`PRIORITY_LOCKS`], or raised to normal priority.
/// Separating `BOOST_CHECKING` from `BOOST_RAISED` keeps `after_made`
/// lock-free when unboosted without letting a stale waiter's provisional
/// check make a live waiter skip raising on its
/// lock-free fast path.
const BOOST_NONE: u8 = 0;
const BOOST_CHECKING: u8 = 1;
const BOOST_RAISED: u8 = 2;

/// Workers raised to normal priority by a thread waiting for the pipeline
/// they make ([`boost_maker`]), until they set themselves back
/// ([`after_made`]). Set and cleared only under the worker's lock
/// ([`PRIORITY_LOCKS`]); read without it only to skip taking it.
static BOOSTED: [AtomicU8; BOOSTABLE] = [const { AtomicU8::new(BOOST_NONE) }; BOOSTABLE];

/// Taken around each change of worker `i`'s priority and of its mark in
/// [`BOOSTED`], by the worker and by the threads that raise it: every
/// priority call on one worker is ordered by it, so a worker never sets
/// itself back over a raise it has not seen, and a raise never lands after
/// the worker is done with the pipeline it was for. Not taken by a worker
/// whose priority stays as it knows it, nor by a waiter that finds it marked.
static PRIORITY_LOCKS: [Mutex<()>; BOOSTABLE] = [const { Mutex::new(()) }; BOOSTABLE];

/// Worker `i`'s id in [`Pending::maker`]: its index plus one.
fn worker_id(i: usize) -> u32 {
    u32::try_from(i + 1).unwrap_or(u32::MAX)
}

/// Keeps worker `i`'s thread handle for [`boost_maker`] (on the worker's own thread).
fn register_worker(i: usize) {
    use windows_sys::Win32::Foundation::{DuplicateHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
    };
    let Some(slot) = WORKER_HANDLES.get(i) else { return };
    let mut handle: HANDLE = std::ptr::null_mut();
    // SAFETY: duplicates this thread's pseudo handle into a real one, for
    // this process, with no options.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentThread(),
            GetCurrentProcess(),
            &mut handle,
            THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION,
            0,
            0,
        )
    } != 0;
    if duplicated {
        slot.store(handle as usize, Ordering::Release);
    } else {
        tracing::debug!(worker = i, "host pipeline workers: no handle to raise one by, waits on it are not boosted");
    }
}

/// The worker a thread waiting for a pipeline raises: the one making it
/// (`maker`, its index plus one, [`Pending::maker`]), unless it is made or
/// past [`BOOSTABLE`].
fn boost_target(maker: u32, made: bool) -> Option<usize> {
    let i = usize::try_from(maker).ok()?.checked_sub(1)?;
    (!made && i < BOOSTABLE).then_some(i)
}

/// Raises a worker (`raise`) and marks it raised (`mark`), under its lock
/// (`lock`), if it is not marked yet and still makes the pipeline the raise
/// is for (`still_making`): whether it raised it. A `raise` that fails
/// (false) leaves it unmarked. Once at most, never retried: the worker
/// clears the mark and sets itself back only under the same lock
/// ([`after_made`], [`set_own_priority`]), so no raise lands unmarked after
/// it set itself back, and none outlasts the pipeline it was for.
///
/// `BOOST_CHECKING` is stored before `still_making` looks, as the worker
/// gives the pipeline up ([`Making`]) before it looks at the mark
/// ([`after_made`]), all sequentially consistent: either the worker sees
/// `!= BOOST_NONE` and waits for the lock to clear it, or `still_making`
/// sees the pipeline given up and the mark returns to `BOOST_NONE` with no
/// raise. Because the lock-free fast path only skips on `BOOST_RAISED`, a
/// stale waiter checking an already-finished pipeline never causes a
/// concurrent live waiter to skip raising.
fn raise_marked(
    lock: &Mutex<()>,
    mark: &AtomicU8,
    still_making: impl FnOnce() -> bool,
    raise: impl FnOnce() -> bool,
) -> bool {
    if mark.load(Ordering::Acquire) == BOOST_RAISED {
        return false;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.load(Ordering::Relaxed) == BOOST_RAISED {
        return false;
    }
    mark.store(BOOST_CHECKING, Ordering::SeqCst);
    if still_making() && raise() {
        mark.store(BOOST_RAISED, Ordering::SeqCst);
        return true;
    }
    mark.store(BOOST_NONE, Ordering::SeqCst);
    false
}

/// A worker's priority as it knows it (`raised`, [`raised_now`]) after a
/// pipeline: forgotten if a waiter raised it meanwhile (`mark`), so the
/// worker sets it again before its next pipeline. Waiters only raise; only
/// the worker lowers itself. Its lock (`lock`) is taken only when
/// `mark != BOOST_NONE`.
fn after_made(lock: &Mutex<()>, mark: &AtomicU8, raised: Option<bool>) -> Option<bool> {
    if mark.load(Ordering::SeqCst) == BOOST_NONE {
        return raised;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.swap(BOOST_NONE, Ordering::SeqCst) == BOOST_RAISED { None } else { raised }
}

/// Sets a worker's own priority (`set`) to `want` for its next work, unless
/// it has it already as it knows it (`raised`), or a waiter raised it
/// (`mark`): raised, it stays so until [`after_made`]. The priority it knows
/// then. Under its lock (`lock`) only to change it, so no waiter's raise
/// falls between the look at the mark and the change.
fn set_own_priority<T: Copy + PartialEq>(
    lock: &Mutex<()>,
    mark: &AtomicU8,
    raised: Option<T>,
    want: T,
    set: impl FnOnce(T),
) -> Option<T> {
    if raised == Some(want) {
        return raised;
    }
    let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
    if mark.load(Ordering::Relaxed) == BOOST_RAISED {
        return raised;
    }
    set(want);
    Some(want)
}

/// Raises the worker making `p` (`raise`, given its index), through its
/// lock and mark in `locks` and `marks` ([`raise_marked`]): whether it did.
/// Its maker is looked at again under the lock, so a worker that finished
/// `p` or gave it up to another meanwhile is left as it is.
fn boost_maker_in(p: &Pending, locks: &[Mutex<()>], marks: &[AtomicU8], raise: impl FnOnce(usize) -> bool) -> bool {
    let target = || boost_target(p.maker.load(Ordering::SeqCst), p.is_made());
    let Some(i) = target() else { return false };
    let (Some(lock), Some(mark)) = (locks.get(i), marks.get(i)) else { return false };
    raise_marked(lock, mark, || target() == Some(i), || raise(i))
}

/// Raises the worker making `p` to normal priority, for a thread that waits
/// for it: a below-normal worker is otherwise preempted by the title's own
/// threads while the title's render thread waits on it (priority
/// inversion). Once per worker until it sets itself back ([`after_made`]);
/// never one that is done with `p` ([`boost_maker_in`]).
fn boost_maker(p: &Pending) {
    let raised = boost_maker_in(p, &PRIORITY_LOCKS, &BOOSTED, |i| {
        let handle = WORKER_HANDLES[i].load(Ordering::Acquire);
        // SAFETY: a handle of ours with the right to set the priority, never closed.
        handle != 0
            && unsafe {
                use windows_sys::Win32::System::Threading::{SetThreadPriority, THREAD_PRIORITY_NORMAL};
                SetThreadPriority(handle as windows_sys::Win32::Foundation::HANDLE, THREAD_PRIORITY_NORMAL) != 0
            }
    });
    if raised {
        BOOSTS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Workers raised by a waiting thread ([`boost_maker`]), since the start.
static BOOSTS: AtomicU64 = AtomicU64::new(0);

/// Gives up a pipeline's maker (`slot`, [`Pending::maker`]) when the worker
/// whose id it holds (`id`, [`worker_id`]) is done with it, however
/// [`Pending::make`] ends. Left to another worker that took it since: one
/// released unasked ([`Pending::release_if_unasked`]) can be asked for,
/// queued and taken again before the worker that released it gets here.
struct Making<'a> {
    slot: &'a AtomicU32,
    id: u32,
}

impl<'a> Making<'a> {
    fn new(slot: &'a AtomicU32, id: u32) -> Self {
        Self { slot, id }
    }
}

impl Drop for Making<'_> {
    fn drop(&mut self) {
        // Sequentially consistent, before the worker looks at its mark
        // ([`raise_marked`]).
        let _ = self.slot.compare_exchange(self.id, 0, Ordering::SeqCst, Ordering::SeqCst);
    }
}

/// The workers' time since the start, in ns: waiting for a pipeline to
/// make, and making them (of which the translations' and the host's are
/// `TRANSLATION_NS` and the blobs' counts). Read by [`say_drained`].
static WORKER_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The most pipelines waiting at once since the start: never reset, unlike
/// [`PEAK`] ([`say_drained`]); said when the hold ends ([`progress`]).
static HOLD_PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: the "host pipelines: all made" line, after
/// a batch of 10 or more.
fn say_drained() {
    use super::blobs::{LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::debug!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
            kept_for_draws = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
            kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
            released_unasked = RELEASED.load(Ordering::Relaxed),
            not_made_blob_on_disk = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            lasting_waits_kept = KEPT[0].load(Ordering::Relaxed),
            lasting_waits_lost = KEPT[1].load(Ordering::Relaxed),
            lasting_wait_ms = KEPT_MS.load(Ordering::Relaxed),
            created_graphics = CREATED[0].load(Ordering::Relaxed),
            created_compute = CREATED[1].load(Ordering::Relaxed),
            short_wait_episodes = SHORT[0].load(Ordering::Relaxed),
            short_wait_episode_ms = SHORT[1].load(Ordering::Relaxed),
            watchdog_feeds = FEEDS.load(Ordering::Relaxed),
            resident_gb = format_args!("{:.1}", crate::host::private_resident() as f64 / 1e9),
            workers_waiting_s = WORKER_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            workers_making_s = WORKER_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            translating_s = super::TRANSLATION_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            waiting_for_translations_s =
                super::TRANSLATION_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            "host pipelines: all made"
        );
        super::host::log_failed_compute_pipelines();
    }
}

/// Breakable-glass alpha prepass pixel shader that crashes AMD's `amdxc64`
/// shader compiler on RX 9060 XT / 9070 XT (RDNA 3/4). Skipped automatically
/// on AMD GPUs unless `LARP_AMD_GLASS_PREPASS=1`.
const AMD_GLASS_PREPASS: &str = "cad3ecfdcdcf2a7d";

/// Shader hashes whose pipelines are skipped via `LARP_LEAVE_OUT=<hash>[,...]`.
fn leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        std::env::var("LARP_LEAVE_OUT")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .collect()
    })
}

fn amd_glass_left_out(shaders: &[Arc<Shader>]) -> bool {
    static KEEP: OnceLock<bool> = OnceLock::new();
    if *KEEP.get_or_init(|| std::env::var_os("LARP_AMD_GLASS_PREPASS").is_some_and(|v| v == "1")) {
        return false;
    }
    static IS_AMD: OnceLock<bool> = OnceLock::new();
    let is_amd = *IS_AMD.get_or_init(|| crate::host::host().is_some_and(|h| h.is_amd()));
    is_amd && shaders.iter().any(|s| s.hash.eq_ignore_ascii_case(AMD_GLASS_PREPASS))
}

fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    if !leave_out().is_empty() && shaders.iter().any(|s| leave_out().contains(&s.hash)) {
        return Some("named in LARP_LEAVE_OUT");
    }
    if amd_glass_left_out(shaders) {
        return Some("AMD amdxc64 breakable-glass prepass crash workaround (LARP_AMD_GLASS_PREPASS=1 keeps it)");
    }
    None
}

/// `LARP_PRELOAD=1` (off unless set): the run only makes the pipelines the
/// list of earlier runs names, then leaves before any input, once the
/// list and the blobs are on disk; the next start finds them all and its
/// hold at the menu is short. `LARP_PRELOAD_FLUSH_S` (default 120): how long
/// it waits at most for the blob writer before leaving.
fn preload_done(made: u64) {
    super::blobs::flush();
    super::blobs::save_created();
    // The blobs are written by their own thread: until it has none left.
    let limit = Duration::from_secs(flush_limit_s(std::env::var("LARP_PRELOAD_FLUSH_S").ok().as_deref()));
    let began = Instant::now();
    while !flushed(super::blobs::queued_writes(), began.elapsed(), limit) {
        std::thread::sleep(Duration::from_millis(100));
    }
    let not_written = super::blobs::queued_writes();
    tracing::info!(made, blobs_not_written = not_written, "pipelines: preload done, leaving");
    std::process::exit(0);
}

const PRELOAD_FLUSH_S: u64 = 120;

/// Whether `LARP_PRELOAD`'s value asks for a preload run, which leaves
/// before any input: only `1` (or `on`, `true`, `yes`), case and
/// surrounding whitespace ignored. Anything else, empty and `0 ` (cmd
/// keeps the space in `set LARP_PRELOAD=0 && ...`) among them, is a
/// normal run.
fn preload_asked(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// `LARP_PRELOAD_FLUSH_S`'s value in seconds, [`PRELOAD_FLUSH_S`] when unset or not a number.
fn flush_limit_s(value: Option<&str>) -> u64 {
    value.and_then(|s| s.trim().parse().ok()).unwrap_or(PRELOAD_FLUSH_S)
}

/// Whether a preload run leaves: the blob writer has none queued (and had
/// a moment to be handed the last), or `limit` has passed. With a fixed
/// wait of 10 s a run of 12 workers left 5,722 of 74,632 blobs unwritten.
fn flushed(queued: u64, waited: Duration, limit: Duration) -> bool {
    waited >= limit || (queued == 0 && waited >= Duration::from_secs(1).min(limit))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_headroom_saturates_at_zero() {
        let commit = SystemCommit { used: 60 << 30, limit: 64 << 30 };
        assert_eq!(commit.headroom(), 4 << 30);
        let over_limit = SystemCommit { used: 65 << 30, ..commit };
        assert_eq!(over_limit.headroom(), 0);
    }

    #[test]
    fn only_disk_warmed_unasked_pipelines_become_eligible_for_recreation() {
        let base = Arc::new(Pending::new(Vec::new(), None));
        let quad = Pending::quad_of(&base);
        for pipeline in [&*base, &quad] {
            pipeline.queue_state.store(MAKING, Ordering::Relaxed);
            assert!(!pipeline.release_if_unasked(true));
            assert!(!pipeline.warmed.load(Ordering::Relaxed));
            assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), MAKING);

            pipeline.asked.store(0, Ordering::Relaxed);
            assert!(!pipeline.release_if_unasked(false));
            assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), MAKING);

            pipeline.asked.store(u64::MAX, Ordering::Relaxed);
            assert!(pipeline.release_if_unasked(false));
            assert!(pipeline.warmed.load(Ordering::Relaxed));
            assert_eq!(pipeline.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        }
    }

    #[test]
    fn preload_runs_only_when_asked_for() {
        assert!(!preload_asked(None));
        // `set LARP_PRELOAD=0 && larp ...` in cmd keeps the space before `&&`.
        for off in ["0", "0 ", " 0", "", " ", "off", "OFF", "false", "no"] {
            assert!(!preload_asked(Some(off)), "{off:?}");
        }
        for on in ["1", " 1 ", "on", "True", "yes"] {
            assert!(preload_asked(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn flush_limit_reads_a_padded_number() {
        assert_eq!(flush_limit_s(None), PRELOAD_FLUSH_S);
        assert_eq!(flush_limit_s(Some("30")), 30);
        assert_eq!(flush_limit_s(Some("30 ")), 30);
        assert_eq!(flush_limit_s(Some("soon")), PRELOAD_FLUSH_S);
    }

    #[test]
    fn parse_wait_budget_handles_opt_in_values() {
        assert_eq!(parse_wait_budget(None), None);
        assert_eq!(parse_wait_budget(Some("")), None);
        assert_eq!(parse_wait_budget(Some("0")), None);
        assert_eq!(parse_wait_budget(Some(" 0 ")), None);
        assert_eq!(parse_wait_budget(Some("-5")), None);
        assert_eq!(parse_wait_budget(Some("invalid")), None);
        assert_eq!(parse_wait_budget(Some("8")), Some(Duration::from_millis(8)));
        assert_eq!(parse_wait_budget(Some(" 12 ")), Some(Duration::from_millis(12)));
    }

    #[test]
    fn default_workers_are_capped_by_memory_and_never_exceed_the_processors_share() {
        // 12 threads: 9 by the processors, 8 with 32 GiB (reported as 31).
        assert_eq!(default_workers_for(12, Some(31)), 9);
        assert_eq!(default_workers_for(12, Some(32)), 9);
        assert_eq!(default_workers_for(24, Some(31)), 12);
        assert_eq!(default_workers_for(12, Some(15)), 4);
        assert_eq!(default_workers_for(12, Some(23)), 6);
        assert_eq!(default_workers_for(12, Some(63)), 9);
        assert_eq!(default_workers_for(12, None), 8);
        // A large PC keeps what it had without the cap.
        assert_eq!(default_workers_for(32, Some(63)), 16);
        assert_eq!(default_workers_for(32, Some(127)), 24);
        assert_eq!(default_workers_for(64, Some(255)), 24);
        // Never fewer than 2, and memory never raises the count.
        assert_eq!(default_workers_for(1, Some(7)), 2);
        assert_eq!(default_workers_for(4, Some(127)), 3);
    }

    fn pending(stage: &'static str, name: &str) -> Arc<Pending> {
        let shader = Arc::new(Shader {
            stage,
            hash: name.to_owned(),
            container: Default::default(),
            builder_spilled: OnceLock::new(),
            translated: OnceLock::new(),
            quad: OnceLock::new(),
            cuts: Default::default(),
            legacy_host: OnceLock::new(),
            legacy_quad_host: OnceLock::new(),
            legacy_translated: OnceLock::new(),
            legacy_quad_translated: OnceLock::new(),
            base_tag: Default::default(),
            reloaded: Default::default(),
        });
        Arc::new(Pending::new(vec![shader], None))
    }

    fn drained(queue: &mut Queue) -> Vec<String> {
        std::iter::from_fn(|| queue.pop(None)).map(|(p, _)| p.shaders[0].hash.clone()).collect()
    }

    #[test]
    fn queue_makes_graphics_while_every_compute_slot_is_taken() {
        let mut queue = Queue::new();
        let [c1, c2, c3, v1, v2] = [
            pending("compute", "c1"),
            pending("compute", "c2"),
            pending("compute", "c3"),
            pending("vertex", "v1"),
            pending("vertex", "v2"),
        ];
        for p in [&c1, &c2, &c3, &v1, &v2] {
            queue.push(p, QUEUED);
        }
        let hash = |p: Option<(Arc<Pending>, bool)>| p.map(|(p, slot)| (p.shaders[0].hash.clone(), slot));
        let got = |s: &str, slot: bool| Some((s.to_owned(), slot));
        assert_eq!(hash(queue.pop(Some(2))), got("c1", true));
        assert_eq!(hash(queue.pop(Some(2))), got("c2", true));
        // Both children busy: the next worker makes a graphics pipeline.
        assert_eq!(hash(queue.pop(Some(2))), got("v1", false));
        queue.compute_made();
        assert_eq!(hash(queue.pop(Some(2))), got("c3", true));
        assert_eq!(hash(queue.pop(Some(2))), got("v2", false));
        assert_eq!(hash(queue.pop(Some(2))), None);
        // Made in this process: no slots, compute first as before.
        let mut queue = Queue::new();
        let [c4, v3] = [pending("compute", "c4"), pending("vertex", "v3")];
        queue.push(&v3, QUEUED);
        queue.push(&c4, QUEUED);
        assert_eq!(hash(queue.pop(None)), got("c4", false));
        assert_eq!(queue.compute_making, 0);
    }

    #[test]
    fn queue_makes_asked_first_then_compute_then_graphics() {
        let mut queue = Queue::new();
        let [v1, c1, v2, c2] =
            [pending("vertex", "v1"), pending("compute", "c1"), pending("vertex", "v2"), pending("compute", "c2")];
        for p in [&v1, &c1, &v2, &c2] {
            assert_eq!(queue.push(p, QUEUED), Some(true));
        }
        // Queued again changes nothing; asked for, it goes ahead of all.
        assert_eq!(queue.push(&v1, QUEUED), None);
        assert_eq!(queue.push(&v2, REQUESTED), Some(false));
        assert_eq!(drained(&mut queue), ["v2", "c1", "c2", "v1"]);
        assert_eq!(v1.queue_state.load(Ordering::Relaxed), MAKING);
    }

    #[test]
    fn queue_passes_over_one_a_title_thread_claimed() {
        let mut queue = Queue::new();
        let [a, b] = [pending("compute", "a"), pending("compute", "b")];
        queue.push(&a, QUEUED);
        queue.push(&b, QUEUED);
        a.queue_state.store(MAKING, Ordering::Relaxed);
        assert_eq!(drained(&mut queue), ["b"]);
    }

    #[test]
    fn hold_priority_switch_parses() {
        assert!(parse_raise_in_hold(Some("normal")));
        assert!(parse_raise_in_hold(Some(" 1 ")));
        assert!(!parse_raise_in_hold(Some("Below")));
        assert!(!parse_raise_in_hold(Some(" 0 ")));
        // The default is below normal on every host: `normal` is opt-in only.
        // Literals, not `RAISE_IN_HOLD_DEFAULT`, so flipping the default fails.
        assert!(!parse_raise_in_hold(None));
        assert!(!parse_raise_in_hold(Some("")));
        assert!(!parse_raise_in_hold(Some("other")));
        assert!(!raised_now(true, parse_raise_in_hold(None)));
    }

    #[test]
    fn the_hold_has_a_worker_for_each_processor_within_the_memory_and_the_extra_leave_after() {
        assert_eq!(hold_workers_for(12, Some(31)), 12);
        assert_eq!(hold_workers_for(12, Some(15)), 4);
        assert_eq!(hold_workers_for(12, Some(23)), 6);
        assert_eq!(hold_workers_for(16, Some(31)), 12);
        assert_eq!(hold_workers_for(32, Some(63)), 16);
        assert_eq!(hold_workers_for(64, Some(255)), 24);
        assert_eq!(hold_workers_for(1, None), 2);
        for (logical, ram) in [(1, None), (4, Some(7)), (12, Some(31)), (32, Some(127)), (128, Some(15))] {
            assert!(hold_workers_for(logical, ram) >= default_workers_for(logical, ram), "{logical} {ram:?}");
        }
        // Workers 0..9 stay; 9..12 leave once the hold is over, not before.
        assert!(!leaves(8, 9, false));
        assert!(!leaves(9, 9, true));
        assert!(leaves(9, 9, false));
        assert!(leaves(11, 9, false));
    }

    #[test]
    fn in_play_worker_cap_retires_extra_workers_only_after_phases_done() {
        assert_eq!(in_play_workers_for(1), 1);
        assert_eq!(in_play_workers_for(2), 2);
        assert_eq!(in_play_workers_for(9), 2);
        // While holding: all workers stay.
        assert!(!leaves_for_phase(11, 9, 2, true, false));
        assert!(!leaves_for_phase(11, 9, 2, true, true));
        // During world load (!holding && !phases_done): 0..9 stay, 9+ leave.
        assert!(!leaves_for_phase(2, 9, 2, false, false));
        assert!(!leaves_for_phase(8, 9, 2, false, false));
        assert!(leaves_for_phase(9, 9, 2, false, false));
        // In play (!holding && phases_done): only 0..2 stay, 2+ retire.
        assert!(!leaves_for_phase(0, 9, 2, false, true));
        assert!(!leaves_for_phase(1, 9, 2, false, true));
        assert!(leaves_for_phase(2, 9, 2, false, true));
        assert!(leaves_for_phase(8, 9, 2, false, true));
    }

    #[test]
    fn in_play_cap_applies_even_with_an_explicit_startup_override() {
        // Bundled launchers set LARP_PRELOAD_THREADS=high; the in-play count
        // must be capped independently of that startup override.
        assert_eq!(in_play_workers_for(12), 2);
        assert_eq!(in_play_workers_for(24), 2);
        assert_eq!(in_play_workers_for(1), 1);
    }

    #[test]
    fn sleeping_excess_workers_retire_on_phase_done_with_no_subsequent_work() {
        use std::collections::VecDeque;
        use std::sync::{Arc, Barrier, Condvar, Mutex};

        let queue = Arc::new(Mutex::new(VecDeque::<u32>::new()));
        let available = Arc::new(Condvar::new());
        let phases_done = Arc::new(AtomicBool::new(false));
        let stop_all = Arc::new(AtomicBool::new(false));
        let entered = Arc::new(Barrier::new(7)); // 6 workers + main
        let retired = Arc::new(Mutex::new(Vec::<usize>::new()));

        let mut handles = Vec::new();
        for idx in 0..6usize {
            let q = Arc::clone(&queue);
            let cv = Arc::clone(&available);
            let pd = Arc::clone(&phases_done);
            let sa = Arc::clone(&stop_all);
            let bar = Arc::clone(&entered);
            let ret = Arc::clone(&retired);
            handles.push(std::thread::spawn(move || {
                bar.wait();
                let claimed = wait_or_retire(
                    &q,
                    &cv,
                    || sa.load(Ordering::Acquire) || leaves_for_phase(idx, 6, 2, false, pd.load(Ordering::Acquire)),
                    |items| items.pop_front(),
                );
                assert_eq!(claimed, None, "no work was queued; worker {idx} must not claim anything");
                if idx >= 2 {
                    ret.lock().unwrap().push(idx);
                }
            }));
        }

        // Wait until all 6 workers have reached wait_or_retire and parked on the empty queue.
        entered.wait();
        std::thread::sleep(Duration::from_millis(30));

        // Publish phase transition with NO subsequent work queued.
        publish_phase_flag(&queue, &available, &phases_done, true);

        // Excess workers 2..6 must wake and retire promptly without any work arriving.
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let n = retired.lock().unwrap().len();
            if n == 4 {
                break;
            }
            assert!(Instant::now() < deadline, "expected 4 excess workers to retire, only {n} exited");
            std::thread::sleep(Duration::from_millis(5));
        }

        // Cleanly stop the 2 remaining eligible workers (0, 1) and join all threads.
        publish_phase_flag(&queue, &available, &stop_all, true);
        for h in handles {
            h.join().unwrap();
        }
        let mut r = retired.lock().unwrap().clone();
        r.sort_unstable();
        assert_eq!(r, vec![2, 3, 4, 5]);
    }

    #[test]
    fn hold_release_retires_hold_only_workers_so_notify_one_never_strands_work() {
        use std::collections::VecDeque;
        use std::sync::{Arc, Barrier, Condvar, Mutex};

        let queue = Arc::new(Mutex::new(VecDeque::<u32>::new()));
        let available = Arc::new(Condvar::new());
        let holding = Arc::new(AtomicBool::new(true));
        let stop_all = Arc::new(AtomicBool::new(false));
        let entered = Arc::new(Barrier::new(7)); // 6 workers (steady=3, while_held=6) + main
        let retired = Arc::new(Mutex::new(Vec::<usize>::new()));
        let claimed = Arc::new(Mutex::new(Vec::<(usize, u32)>::new()));

        let mut handles = Vec::new();
        for idx in 0..6usize {
            let q = Arc::clone(&queue);
            let cv = Arc::clone(&available);
            let h = Arc::clone(&holding);
            let sa = Arc::clone(&stop_all);
            let bar = Arc::clone(&entered);
            let ret = Arc::clone(&retired);
            let log = Arc::clone(&claimed);
            handles.push(std::thread::spawn(move || {
                bar.wait();
                while let Some(item) = wait_or_retire(
                    &q,
                    &cv,
                    || sa.load(Ordering::Acquire) || leaves_for_phase(idx, 3, 2, h.load(Ordering::Acquire), false),
                    |items| items.pop_front(),
                ) {
                    log.lock().unwrap().push((idx, item));
                }
                if idx >= 3 {
                    ret.lock().unwrap().push(idx);
                }
            }));
        }

        entered.wait();
        std::thread::sleep(Duration::from_millis(30));

        // Release menu hold under the queue mutex and broadcast to all sleepers.
        publish_phase_flag(&queue, &available, &holding, false);

        // All 3 hold-only workers (3..6) must exit promptly.
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if retired.lock().unwrap().len() == 3 {
                break;
            }
            assert!(Instant::now() < deadline, "hold-only workers did not retire on hold release");
            std::thread::sleep(Duration::from_millis(5));
        }

        // Now enqueue a single item with notify_one(): an eligible steady worker (0..3)
        // must claim it immediately without getting stranded by a retiring hold-only worker.
        {
            let mut q = queue.lock().unwrap();
            q.push_back(42);
            available.notify_one();
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if claimed.lock().unwrap().len() == 1 {
                break;
            }
            assert!(Instant::now() < deadline, "single notify_one() item was stranded after hold release");
            std::thread::sleep(Duration::from_millis(5));
        }

        publish_phase_flag(&queue, &available, &stop_all, true);
        for h in handles {
            h.join().unwrap();
        }
        let log = claimed.lock().unwrap();
        assert_eq!(log.len(), 1);
        assert!(log[0].0 < 3 && log[0].1 == 42);
    }

    #[test]
    fn post_transition_burst_is_claimed_only_by_in_play_workers() {
        use std::collections::VecDeque;
        use std::sync::{Arc, Barrier, Condvar, Mutex};

        let queue = Arc::new(Mutex::new(VecDeque::<u32>::new()));
        let available = Arc::new(Condvar::new());
        let phases_done = Arc::new(AtomicBool::new(false));
        let stop_all = Arc::new(AtomicBool::new(false));
        let entered = Arc::new(Barrier::new(7)); // 6 workers + main
        let claimed_by = Arc::new(Mutex::new(Vec::<(usize, u32)>::new()));

        let mut handles = Vec::new();
        for idx in 0..6usize {
            let q = Arc::clone(&queue);
            let cv = Arc::clone(&available);
            let pd = Arc::clone(&phases_done);
            let sa = Arc::clone(&stop_all);
            let bar = Arc::clone(&entered);
            let log = Arc::clone(&claimed_by);
            handles.push(std::thread::spawn(move || {
                bar.wait();
                while let Some(item) = wait_or_retire(
                    &q,
                    &cv,
                    || sa.load(Ordering::Acquire) || leaves_for_phase(idx, 6, 2, false, pd.load(Ordering::Acquire)),
                    |items| items.pop_front(),
                ) {
                    log.lock().unwrap().push((idx, item));
                }
            }));
        }

        // Park all 6 workers on the empty queue before the phase transition.
        entered.wait();
        std::thread::sleep(Duration::from_millis(30));

        // Transition to in-play and immediately enqueue a burst of 8 non-zero items.
        {
            let mut q = queue.lock().unwrap();
            phases_done.store(true, Ordering::Release);
            for item in 1..=8u32 {
                q.push_back(item);
            }
            available.notify_all();
        }

        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if claimed_by.lock().unwrap().len() == 8 {
                break;
            }
            assert!(Instant::now() < deadline, "burst was not drained in time");
            std::thread::sleep(Duration::from_millis(5));
        }

        publish_phase_flag(&queue, &available, &stop_all, true);
        for h in handles {
            h.join().unwrap();
        }

        let log = claimed_by.lock().unwrap();
        assert_eq!(log.len(), 8);
        for &(worker, item) in log.iter() {
            assert!(worker < 2, "retired worker {worker} must not claim post-transition item {item}");
        }
        let mut items: Vec<u32> = log.iter().map(|&(_, item)| item).collect();
        items.sort_unstable();
        assert_eq!(items, (1..=8).collect::<Vec<_>>());
    }

    #[test]
    fn a_preload_run_leaves_when_the_writer_has_none_queued_or_at_its_limit() {
        let s = Duration::from_secs;
        assert!(!flushed(5, s(0), s(120)));
        assert!(!flushed(5, s(119), s(120)));
        assert!(flushed(5, s(120), s(120)));
        // Not in its first second: the last blobs may not be queued yet.
        assert!(!flushed(0, Duration::from_millis(500), s(120)));
        assert!(flushed(0, s(1), s(120)));
        assert!(flushed(0, s(0), s(0)));
    }

    #[test]
    fn a_wait_is_said_only_when_long_and_in_play() {
        assert!(long_in_play(LONG_WAIT, false));
        assert!(long_in_play(Duration::from_secs(5), false));
        assert!(!long_in_play(LONG_WAIT - Duration::from_millis(1), false));
        assert!(!long_in_play(Duration::from_secs(5), true));
    }

    #[test]
    fn workers_are_raised_only_while_the_title_is_held_and_only_if_asked() {
        assert!(raised_now(true, true));
        assert!(!raised_now(false, true));
        assert!(!raised_now(true, false));
        assert!(!raised_now(false, false));
    }

    #[test]
    fn drawn_pipeline_residency_defaults_on_with_opt_out_and_commit_guard() {
        assert!(parse_keep_drawn_pipelines(None));
        assert!(parse_keep_drawn_pipelines(Some("")));
        assert!(parse_keep_drawn_pipelines(Some("1")));
        assert!(parse_keep_drawn_pipelines(Some("on")));
        assert!(!parse_keep_drawn_pipelines(Some("0")));
        assert!(!parse_keep_drawn_pipelines(Some("off")));
        assert!(!parse_keep_drawn_pipelines(Some("FALSE")));
        assert!(!parse_keep_drawn_pipelines(Some(" no ")));

        assert!(drawn_commit_headroom_low(DRAWN_LOW_COMMIT_HEADROOM_BYTES - 1));
        assert!(!drawn_commit_headroom_low(DRAWN_LOW_COMMIT_HEADROOM_BYTES));
        assert!(!drawn_commit_headroom_low(16 << 30));
    }

    #[test]
    fn parse_resident_max_respects_toggle_and_bounds() {
        assert_eq!(parse_resident_max(None, false), 0);
        assert_eq!(parse_resident_max(Some("512"), false), 0);
        assert_eq!(parse_resident_max(None, true), 1024);
        assert_eq!(parse_resident_max(Some("0"), true), 0);
        assert_eq!(parse_resident_max(Some(" 256 "), true), 256);
        assert_eq!(parse_resident_max(Some("99999999"), true), 1_000_000);
        assert_eq!(parse_resident_max(Some("bad"), true), 1024);
    }

    #[test]
    fn parse_ram_fix_defaults_on_and_accepts_off_tokens() {
        use super::super::parse_ram_fix;
        assert!(parse_ram_fix(None));
        assert!(parse_ram_fix(Some("")));
        assert!(parse_ram_fix(Some("1")));
        assert!(parse_ram_fix(Some("true")));
        assert!(!parse_ram_fix(Some("0")));
        assert!(!parse_ram_fix(Some("false")));
        assert!(!parse_ram_fix(Some("OFF")));
        assert!(!parse_ram_fix(Some("no")));
    }

    #[test]
    fn effective_resident_max_adapts_after_precompile() {
        assert_eq!(effective_resident_max(0, true, Some(10 * RESIDENT_GIB)), 0);
        assert_eq!(effective_resident_max(0, false, Some(10 * RESIDENT_GIB)), 0);
        assert_eq!(effective_resident_max(1024, true, Some(10 * RESIDENT_GIB)), 1024);
        assert_eq!(effective_resident_max(1024, false, Some(10 * RESIDENT_GIB)), 32_768);
        assert_eq!(effective_resident_max(1024, false, Some(3 * RESIDENT_GIB)), 16_384);
        assert_eq!(effective_resident_max(1024, false, Some(RESIDENT_GIB)), 4_096);
        assert_eq!(effective_resident_max(1024, false, None), 32_768);
        assert_eq!(effective_resident_max(50_000, false, Some(10 * RESIDENT_GIB)), 50_000);
    }

    #[test]
    fn select_eviction_victims_never_evicts_recent_frames() {
        let make_pending = |tick: u64, frame: u64| {
            let p = Arc::new(Pending::new(Vec::new(), None));
            p.last_used.store(tick, Ordering::Relaxed);
            p.last_frame.store(frame, Ordering::Relaxed);
            p
        };
        // max=2, slack=16 -> threshold is 18; create 20 items: 10 recent (frame >= 500), 10 old (frame < 500).
        let mut list = Vec::new();
        for i in 0..10u64 {
            list.push(make_pending(i + 1, 100 + i));
        }
        for i in 0..10u64 {
            list.push(make_pending(100 + i, 500 + i));
        }
        let victims = select_eviction_victims(&mut list, 2, Some(500));
        assert_eq!(victims.len(), 10);
        assert!(victims.iter().all(|v| v.last_frame.load(Ordering::Relaxed) < 500));
        assert_eq!(list.len(), 10);
        assert!(list.iter().all(|v| v.last_frame.load(Ordering::Relaxed) >= 500));
    }

    #[test]
    fn budgeted_wait_keeps_inflight_mesh_nonblocking_and_preserves_nonmesh_and_lasting_guards() {
        let b = Some(Duration::from_millis(8));
        // Unset budget always keeps the default path.
        for lasting in [false, true] {
            for is_quad in [false, true] {
                for is_mesh in [false, true] {
                    for dropped_frame in [u64::MAX, 10] {
                        assert_eq!(
                            budgeted_wait(lasting, is_quad, is_mesh, dropped_frame, 10, None),
                            BudgetedWait::DefaultPath
                        );
                    }
                }
            }
        }
        // Lasting pipelines always keep the default wait path.
        assert_eq!(budgeted_wait(true, false, false, u64::MAX, 10, b), BudgetedWait::DefaultPath);
        assert_eq!(budgeted_wait(true, false, true, 10, 11, b), BudgetedWait::DefaultPath);
        assert_eq!(budgeted_wait(true, true, true, 10, 11, b), BudgetedWait::DefaultPath);
        // Non-lasting quad_mask variants skip spending wait budget (base fallback).
        assert_eq!(budgeted_wait(false, true, false, u64::MAX, 10, b), BudgetedWait::SkipQuadVariant);
        assert_eq!(budgeted_wait(false, true, true, 10, 11, b), BudgetedWait::SkipQuadVariant);
        // First miss spends the budget for both mesh and non-mesh graphics.
        assert_eq!(
            budgeted_wait(false, false, false, u64::MAX, 10, b),
            BudgetedWait::Wait(Duration::from_millis(8))
        );
        assert_eq!(
            budgeted_wait(false, false, true, u64::MAX, 10, b),
            BudgetedWait::Wait(Duration::from_millis(8))
        );
        // Same-frame repeats skip without escalating for both mesh and non-mesh.
        assert_eq!(budgeted_wait(false, false, false, 10, 10, b), BudgetedWait::SkipInFlight);
        assert_eq!(budgeted_wait(false, false, true, 10, 10, b), BudgetedWait::SkipInFlight);
        // Cross-frame: non-mesh graphics escalates to DefaultPath (#335), while mesh stays SkipInFlight (#1643).
        assert_eq!(budgeted_wait(false, false, false, 10, 11, b), BudgetedWait::DefaultPath);
        assert_eq!(budgeted_wait(false, false, true, 10, 11, b), BudgetedWait::SkipInFlight);
        assert_eq!(budgeted_wait(false, false, true, 10, 25, b), BudgetedWait::SkipInFlight);
    }

    #[test]
    fn run_budgeted_wait_transitions_and_out_of_order_fetch_min_converge() {
        let b = Some(Duration::from_millis(16));
        let slow_mesh = pending("mesh", "m_slow");
        let mut mesh_waits = 0usize;
        assert_eq!(
            run_budgeted_wait(
                slow_mesh.lasting(),
                slow_mesh.base.is_some(),
                slow_mesh.is_mesh(),
                &slow_mesh.dropped_frame,
                10,
                b,
                |_| mesh_waits += 1,
                || false,
            ),
            BudgetedWait::Wait(Duration::from_millis(16))
        );
        assert_eq!(mesh_waits, 1);
        assert_eq!(slow_mesh.dropped_frame.load(Ordering::Acquire), 10);
        for frame in [10, 11, 25] {
            assert_eq!(
                run_budgeted_wait(
                    slow_mesh.lasting(),
                    slow_mesh.base.is_some(),
                    slow_mesh.is_mesh(),
                    &slow_mesh.dropped_frame,
                    frame,
                    b,
                    |_| mesh_waits += 1,
                    || false,
                ),
                BudgetedWait::SkipInFlight
            );
        }
        assert_eq!(mesh_waits, 1);

        // Out-of-order misses across an ORIGIN boundary converge to earliest frame via fetch_min.
        let gfx = pending("vertex", "v_race");
        record_budget_miss(&gfx.dropped_frame, 11);
        record_budget_miss(&gfx.dropped_frame, 10);
        assert_eq!(gfx.dropped_frame.load(Ordering::Acquire), 10);
        assert_eq!(
            run_budgeted_wait(
                gfx.lasting(),
                gfx.base.is_some(),
                gfx.is_mesh(),
                &gfx.dropped_frame,
                11,
                b,
                |_| panic!("should not wait"),
                || false,
            ),
            BudgetedWait::DefaultPath
        );
    }

    #[test]
    fn a_thread_still_on_an_older_frame_takes_none_of_a_newer_frames_budget() {
        let budget = Duration::from_millis(500);
        let spent: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
        // Frame 11 waits and uses nearly nothing: all but that is given back.
        let mut ran = 0;
        run_with_frame_budget(&spent, budget, 11, |left| {
            assert_eq!(left, budget);
            ran += 1;
        });
        let after_11 = *spent.lock().unwrap();
        assert_eq!(after_11.0, Some(11));
        assert!(after_11.1 < budget);
        // A late thread of frame 10 gets no wait and leaves frame 11's
        // count as it is (it used to reset it and wait a whole budget).
        run_with_frame_budget(&spent, budget, 10, |_| ran += 1);
        assert_eq!(ran, 1, "the older frame waited");
        assert_eq!(*spent.lock().unwrap(), after_11);
        // Frame 11 goes on with what it has left, not a fresh budget.
        run_with_frame_budget(&spent, budget, 11, |left| {
            assert_eq!(left, budget - after_11.1);
            ran += 1;
        });
        assert_eq!(ran, 2);
        // A newer frame begins with a whole budget.
        run_with_frame_budget(&spent, budget, 12, |left| {
            assert_eq!(left, budget);
            ran += 1;
        });
        assert_eq!(ran, 3);
        assert_eq!(spent.lock().unwrap().0, Some(12));
    }

    #[test]
    fn a_frame_whose_budget_is_taken_gives_a_second_thread_nothing() {
        let budget = Duration::from_millis(500);
        let spent: Mutex<FrameSpent> = Mutex::new((None, Duration::ZERO));
        // While one thread waits with the whole budget, another of the same
        // frame finds none left and does not wait.
        run_with_frame_budget(&spent, budget, 7, |left| {
            assert_eq!(left, budget);
            run_with_frame_budget(&spent, budget, 7, |_| panic!("a second budget in one frame"));
        });
    }

    #[test]
    fn boost_targets_only_a_worker_making_a_pipeline_not_yet_made() {
        // No worker (queued, or a title thread makes it).
        assert_eq!(boost_target(0, false), None);
        assert_eq!(boost_target(1, false), Some(0));
        assert_eq!(boost_target(BOOSTABLE as u32, false), Some(BOOSTABLE - 1));
        // Made already: nothing to wait for.
        assert_eq!(boost_target(3, true), None);
        // Past the handles kept: left at its own priority.
        assert_eq!(boost_target(BOOSTABLE as u32 + 1, false), None);
        assert_eq!(boost_target(u32::MAX, false), None);
    }

    /// One worker's lock and mark ([`PRIORITY_LOCKS`], [`BOOSTED`]).
    fn priority_slot() -> (Mutex<()>, AtomicU8) {
        (Mutex::new(()), AtomicU8::new(BOOST_NONE))
    }

    /// Runs `f` on another thread while `lock` is held here: what it
    /// returned, or `None` if it waited for the lock (5 s).
    fn without_lock<T: Send>(lock: &Mutex<()>, f: impl FnOnce() -> T + Send) -> Option<T> {
        let held = lock.lock().unwrap();
        std::thread::scope(|s| {
            let (sent, got) = std::sync::mpsc::channel();
            s.spawn(move || {
                let _ = sent.send(f());
            });
            let got = got.recv_timeout(Duration::from_secs(5)).ok();
            drop(held);
            got
        })
    }

    #[test]
    fn boost_is_raised_once_and_only_the_worker_sets_itself_back() {
        let (lock, mark) = priority_slot();
        // Not raised, and at the priority it knows: the worker keeps it,
        // without taking its lock.
        assert_eq!(without_lock(&lock, || after_made(&lock, &mark, Some(false))), Some(Some(false)));
        let kept = without_lock(&lock, || set_own_priority(&lock, &mark, Some(false), false, |_| panic!("kept")));
        assert_eq!(kept, Some(Some(false)));
        // The first waiter raises it; later ones find it marked, and leave
        // it without taking the lock.
        let mut raises = 0;
        assert!(raise_marked(&lock, &mark, || true, || {
            raises += 1;
            true
        }));
        assert_eq!(raises, 1);
        let later = without_lock(&lock, || raise_marked(&lock, &mark, || true, || panic!("raised already")));
        assert_eq!(later, Some(false));
        // Raised: the worker does not set itself back over it...
        assert_eq!(set_own_priority(&lock, &mark, None, false, |_| panic!("raised by a waiter")), None);
        // ...until done with the pipeline: forgotten, so set again before
        // the next, and only once.
        assert_eq!(after_made(&lock, &mark, Some(false)), None);
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);
        assert_eq!(after_made(&lock, &mark, Some(false)), Some(false));
        let mut set = Vec::new();
        assert_eq!(set_own_priority(&lock, &mark, None, false, |normal| set.push(normal)), Some(false));
        assert_eq!(set, [false]);
        // A raise that fails (the thread is gone) leaves it unmarked.
        assert!(!raise_marked(&lock, &mark, || true, || false));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);
    }

    /// Each place the worker's finishing can fall around a waiter's raise:
    /// the raise is made at most once (`raise` is `FnOnce`), never retried,
    /// and never left on a worker that no longer knows it is raised.
    #[test]
    fn a_raise_never_retries_or_outlasts_the_pipeline_it_was_for() {
        let id = worker_id(0);
        let still = |maker: &AtomicU32| boost_target(maker.load(Ordering::SeqCst), false) == Some(0);

        // Finished before the waiter took the lock: no raise, no mark.
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        drop(Making::new(&maker, id));
        assert!(!raise_marked(&lock, &mark, || still(&maker), || panic!("no raise for a pipeline given up")));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        // Finished between the waiter's mark and its look: the worker sees
        // the mark and waits for the lock; the look sees the pipeline given
        // up, so no raise, and the mark is taken back before the worker
        // gets the lock. The worker keeps the priority it knows.
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        let (did, after) = std::thread::scope(|s| {
            let mut worker = None;
            let did = raise_marked(
                &lock,
                &mark,
                || {
                    assert_eq!(mark.load(Ordering::SeqCst), BOOST_CHECKING, "checking before the look");
                    assert!(lock.try_lock().is_err(), "looked at under the lock");
                    drop(Making::new(&maker, id));
                    worker = Some(s.spawn(|| after_made(&lock, &mark, Some(false))));
                    still(&maker)
                },
                || panic!("no raise for a pipeline given up"),
            );
            (did, worker.unwrap().join().unwrap())
        });
        assert_eq!((did, after), (false, Some(false)));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        // Finished during the raise: the worker waits for the lock, then
        // clears the mark and forgets its priority, so it sets itself back
        // before its next pipeline. Raised once.
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(id);
        let mut raises = 0;
        let (did, after) = std::thread::scope(|s| {
            let mut worker = None;
            let did = raise_marked(&lock, &mark, || still(&maker), || {
                raises += 1;
                drop(Making::new(&maker, id));
                worker = Some(s.spawn(|| after_made(&lock, &mark, Some(false))));
                true
            });
            (did, worker.unwrap().join().unwrap())
        });
        assert_eq!((did, after, raises), (true, None, 1));
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE);

        // The worker setting itself below normal for a pipeline while a
        // waiter raises it for that pipeline: whichever takes the lock
        // first, it ends raised and marked.
        for worker_first in [true, false] {
            let (lock, mark) = priority_slot();
            let normal = AtomicBool::new(true);
            let set = |n: bool| normal.store(n, Ordering::SeqCst);
            let raise = || {
                normal.store(true, Ordering::SeqCst);
                true
            };
            let raised = if worker_first {
                let raised = set_own_priority(&lock, &mark, None, false, set);
                assert!(raise_marked(&lock, &mark, || true, raise));
                raised
            } else {
                assert!(raise_marked(&lock, &mark, || true, raise));
                set_own_priority(&lock, &mark, None, false, set)
            };
            assert!(
                normal.load(Ordering::SeqCst) && mark.load(Ordering::SeqCst) == BOOST_RAISED,
                "worker_first={worker_first}"
            );
            // Set back after that pipeline.
            assert_eq!(after_made(&lock, &mark, raised), None);
            assert_eq!(set_own_priority(&lock, &mark, None, false, set), Some(false));
            assert!(!normal.load(Ordering::SeqCst));
        }
    }

    /// A stale waiter provisionally checking a finished pipeline must not make
    /// a concurrent live waiter skip raising the worker for
    /// its new pipeline on the lock-free fast path.
    #[test]
    fn a_stale_waiter_checking_does_not_skip_a_live_waiter() {
        let (lock, mark) = priority_slot();
        let raises = AtomicU64::new(0);
        let (in_check_tx, in_check_rx) = std::sync::mpsc::channel();
        let (live_entered_tx, live_entered_rx) = std::sync::mpsc::channel();
        let (live_done_tx, live_done_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (stale_did, live_did) = std::thread::scope(|s| {
            let (lock, mark, raises) = (&lock, &mark, &raises);
            let stale = s.spawn(move || {
                raise_marked(
                    lock,
                    mark,
                    || {
                        in_check_tx.send(()).unwrap();
                        let _ = release_rx.recv_timeout(Duration::from_secs(5));
                        false
                    },
                    || panic!("stale waiter must not raise"),
                )
            });
            in_check_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(mark.load(Ordering::SeqCst), BOOST_CHECKING);
            let live = s.spawn(move || {
                live_entered_tx.send(()).unwrap();
                let did = raise_marked(
                    lock,
                    mark,
                    || true,
                    || {
                        raises.fetch_add(1, Ordering::SeqCst);
                        true
                    },
                );
                let _ = live_done_tx.send(did);
                did
            });
            live_entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            // While `stale` holds `lock` with `mark == BOOST_CHECKING`, `live` must wait on
            // `lock` rather than returning `false` on the lock-free fast path.
            assert_eq!(
                live_done_rx.recv_timeout(Duration::from_millis(30)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout),
                "live waiter returned early while stale waiter held BOOST_CHECKING"
            );
            release_tx.send(()).unwrap();
            let live_did = live_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(live.join().unwrap(), live_did);
            (stale.join().unwrap(), live_did)
        });
        assert!(!stale_did);
        assert!(live_did, "live waiter must raise once stale waiter rolls back");
        assert_eq!(raises.load(Ordering::SeqCst), 1);
    }

    /// A worker making pipelines one after another against a waiter that
    /// raises it all the time: while it makes one, it is marked or at the
    /// priority it knows (a raise it does not know of would be kept for
    /// good); and once nothing raises it, it is back below normal.
    #[test]
    fn raises_and_set_backs_on_one_worker_never_leave_it_raised() {
        let (lock, mark) = priority_slot();
        let maker = AtomicU32::new(0);
        let normal = AtomicBool::new(false);
        let stop = AtomicBool::new(false);
        let raises = AtomicU64::new(0);
        let started = std::sync::Barrier::new(2);
        let id = worker_id(0);
        let raised = std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                started.wait();
                while !stop.load(Ordering::SeqCst) {
                    let target = || boost_target(maker.load(Ordering::SeqCst), false);
                    if target() == Some(0)
                        && raise_marked(&lock, &mark, || target() == Some(0), || {
                            normal.store(true, Ordering::SeqCst);
                            true
                        })
                    {
                        raises.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
            started.wait();
            let mut raised = None;
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut iter = 0u32;
            while iter < 20_000 || (raises.load(Ordering::Relaxed) == 0 && Instant::now() < deadline) {
                maker.store(id, Ordering::Release);
                raised = set_own_priority(&lock, &mark, raised, false, |n| normal.store(n, Ordering::SeqCst));
                {
                    let _making = Making::new(&maker, id);
                    if iter >= 20_000 && raises.load(Ordering::Relaxed) == 0 {
                        std::thread::yield_now();
                    }
                    let _held = lock.lock().unwrap();
                    assert!(
                        mark.load(Ordering::SeqCst) == BOOST_RAISED || raised == Some(normal.load(Ordering::SeqCst)),
                        "raised without the worker knowing it"
                    );
                }
                raised = after_made(&lock, &mark, raised);
                iter += 1;
            }
            stop.store(true, Ordering::SeqCst);
            waiter.join().unwrap();
            assert!(raises.load(Ordering::Relaxed) > 0, "the waiter raised it at least once");
            raised
        });
        assert_eq!(mark.load(Ordering::SeqCst), BOOST_NONE, "no mark outlasts the last pipeline");
        set_own_priority(&lock, &mark, raised, false, |n| normal.store(n, Ordering::SeqCst));
        assert!(!normal.load(Ordering::SeqCst), "back below normal");
    }

    /// A waiter that looked at the maker of the pipeline it waits for, but
    /// takes the worker's lock only after that worker finished it or gave
    /// it up to another: it leaves the worker as it is.
    #[test]
    fn a_waiter_leaves_a_worker_that_finished_or_gave_up_its_pipeline() {
        let locks = [const { Mutex::new(()) }; 4];
        let marks = [const { AtomicU8::new(BOOST_NONE) }; 4];
        for switched in [false, true] {
            let p = pending("pixel", "awaited");
            p.maker.store(worker_id(2), Ordering::Release);
            let raised = Mutex::new(Vec::new());
            let did = std::thread::scope(|s| {
                let held = locks[2].lock().unwrap();
                let waiter = s.spawn(|| {
                    boost_maker_in(&p, &locks, &marks, |i| {
                        raised.lock().unwrap().push(i);
                        true
                    })
                });
                // Time for the waiter to look and wait for the lock; one that
                // looks later finds the same and leaves worker 2 as well.
                std::thread::sleep(Duration::from_millis(20));
                if switched {
                    // Released unasked, asked for and taken by worker 3
                    // before worker 2's guard drops.
                    let _making = Making::new(&p.maker, worker_id(2));
                    p.maker.store(worker_id(3), Ordering::Release);
                } else {
                    p.set_made(None);
                    drop(Making::new(&p.maker, worker_id(2)));
                }
                drop(held);
                waiter.join().unwrap()
            });
            let raised = raised.into_inner().unwrap();
            assert_eq!(marks[2].load(Ordering::SeqCst), BOOST_NONE, "switched={switched}: worker 2 not raised");
            // A waiter that looked after the switch raises worker 3, which makes `p` now.
            assert!(raised.iter().all(|&i| switched && i == 3), "switched={switched}: {raised:?}");
            assert_eq!(did, !raised.is_empty());
            assert_eq!(p.maker.load(Ordering::Acquire), if switched { worker_id(3) } else { 0 });
            marks.iter().for_each(|m| m.store(BOOST_NONE, Ordering::SeqCst));
        }
        // Made before the first look: nothing to raise.
        let p = pending("pixel", "made");
        p.maker.store(worker_id(1), Ordering::Release);
        p.set_made(None);
        assert!(!boost_maker_in(&p, &locks, &marks, |_| panic!("made already")));
        // Past the slots: never raised.
        let past = pending("pixel", "past the slots");
        past.maker.store(worker_id(9), Ordering::Release);
        assert!(!boost_maker_in(&past, &locks, &marks, |_| panic!("no slot, no raise")));
    }

    #[test]
    fn a_quad_variant_asked_ahead_goes_to_a_worker_while_the_drawing_thread_makes_its_base() {
        let base = pending("mesh", "b");
        let quad = Arc::new(Pending::quad_of(&base));
        let mut queue = Queue::new();
        queue.push(&base, QUEUED);
        base.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        base.warmed.store(true, Ordering::Relaxed);

        assert!(marked_ahead(&quad, 7));
        assert_eq!(quad.asked.load(Ordering::Relaxed), 7);
        assert!(!quad.noted.load(Ordering::Relaxed));
        assert!(!quad.needs_blob_only(false));
        assert_eq!(queue.push(&quad, REQUESTED), Some(true));

        // The draw asks for its base: it is requested, and the drawing
        // thread claims it while a worker takes the variant.
        assert_eq!(queue.push(&base, REQUESTED), Some(true));
        let (taken, _) = queue.pop(None).unwrap();
        assert!(Arc::ptr_eq(&taken, &quad));
        assert_eq!(quad.queue_state.load(Ordering::Relaxed), MAKING);
        assert_eq!(base.queue_state.load(Ordering::Relaxed), REQUESTED);
        base.queue_state.store(MAKING, Ordering::Relaxed);
        assert!(queue.pop(None).is_none());

        // Asked for again, being made: nothing is queued twice.
        assert_eq!(queue.push(&quad, REQUESTED), None);
        quad.set_made(None);
        assert!(!marked_ahead(&quad, 8));
        assert_eq!(quad.asked.load(Ordering::Relaxed), 7);
    }

    #[test]
    fn quad_mask_needs_variant_distinguishes_whole_zero_and_partial() {
        let g = GraphicsState::default();
        // Default 1-sample target with sample_mask = u32::MAX:
        // all-ones and bit-0-per-pixel both match Quad::Whole -> no variant.
        assert!(!g.quad_mask_needs_variant(u64::MAX));
        assert!(!g.quad_mask_needs_variant(0x0001_0001_0001_0001));
        // Zero mask disables all 4 pixels -> Quad::Pixels(0) -> no speculative variant.
        assert!(!g.quad_mask_needs_variant(0));
        // Partial pixel enable masks genuinely require the quad-mask variant.
        assert!(g.quad_mask_needs_variant(0x0000_0001_0000_0001));
        assert!(g.quad_mask_needs_variant(0x0000_0000_0000_0001));
    }

    #[test]
    fn peek_is_lock_free_on_cold_and_never_mutates_ask_or_queue_state() {
        let p = pending("mesh", "cold_peek");
        assert!(peek(&p).is_none());
        assert!(!is_made(&p));
        assert_eq!(p.asked.load(Ordering::Relaxed), u64::MAX);
        assert!(!p.noted.load(Ordering::Relaxed));
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);

        p.set_made(None);
        assert!(is_made(&p));
        assert!(peek(&p).is_none());
        assert_eq!(p.asked.load(Ordering::Relaxed), u64::MAX);
        assert!(!p.noted.load(Ordering::Relaxed));
    }

    #[test]
    fn proactive_mesh_cap_scales_with_ram_and_parses_overrides() {
        assert_eq!(parse_keep_mesh_pipelines(None, Some(16)), 0);
        assert_eq!(parse_keep_mesh_pipelines(None, Some(24)), 1_024);
        assert_eq!(parse_keep_mesh_pipelines(None, Some(31)), 3_072);
        assert_eq!(parse_keep_mesh_pipelines(None, Some(64)), 12_288);
        assert_eq!(parse_keep_mesh_pipelines(None, Some(128)), usize::MAX);
        assert_eq!(parse_keep_mesh_pipelines(None, None), 1_024);
        assert_eq!(parse_keep_mesh_pipelines(Some("off"), Some(64)), 0);
        assert_eq!(parse_keep_mesh_pipelines(Some("0"), Some(64)), 0);
        assert_eq!(parse_keep_mesh_pipelines(Some("all"), Some(16)), usize::MAX);
        assert_eq!(parse_keep_mesh_pipelines(Some("2048"), Some(16)), 2_048);

        // Proactive memory guard triggers below 8 GiB commit headroom or 6 GiB avail phys.
        assert!(!proactive_memory_low(Some(8 << 30), Some(6 << 30)));
        assert!(proactive_memory_low(Some((8 << 30) - 1), Some(16 << 30)));
        assert!(proactive_memory_low(Some(16 << 30), Some((6 << 30) - 1)));
        assert!(!proactive_memory_low(None, None));
    }

    #[test]
    fn pending_is_mesh_and_eviction_tiers_protect_active_mesh_and_compute() {
        let vs = pending("vertex", "v1");
        let ms = pending("mesh", "m1");
        let amp = pending("amplification", "a1");
        let cs = pending("compute", "c1");
        assert!(!vs.is_mesh());
        assert!(ms.is_mesh());
        assert!(amp.is_mesh());
        assert!(!cs.is_mesh());

        assert_eq!(vs.eviction_tier(), 0);
        assert_eq!(ms.eviction_tier(), 1);
        assert_eq!(cs.eviction_tier(), 3);

        // Asking or marking retain_in_play elevates to tier 2 (protected ahead of unasked mesh & VS/PS).
        let drawn_vs = pending("vertex", "v_drawn");
        drawn_vs.asked.store(10, Ordering::Relaxed);
        let in_play_vs = pending("vertex", "v_in_play");
        in_play_vs.retain_in_play.store(true, Ordering::Relaxed);
        assert_eq!(drawn_vs.eviction_tier(), 2);
        assert_eq!(in_play_vs.eviction_tier(), 2);

        // Build 20 items (max=4, slack=16 -> threshold 20, push 21 to trigger):
        // 17 unasked VS/PS with newer ticks, plus 1 mesh, 1 asked VS, 1 in-play VS, 1 compute with older ticks.
        let mut list = Vec::new();
        for i in 0..17u64 {
            let p = pending("vertex", &format!("vs_{i}"));
            p.last_used.store(1000 + i, Ordering::Relaxed);
            p.last_frame.store(1, Ordering::Relaxed);
            list.push(p);
        }
        ms.last_used.store(10, Ordering::Relaxed);
        drawn_vs.last_used.store(5, Ordering::Relaxed);
        in_play_vs.last_used.store(4, Ordering::Relaxed);
        cs.last_used.store(1, Ordering::Relaxed);
        list.push(ms.clone());
        list.push(drawn_vs.clone());
        list.push(in_play_vs.clone());
        list.push(cs.clone());

        let victims = select_eviction_victims(&mut list, 4, None);
        assert_eq!(victims.len(), 17);
        assert!(victims.iter().all(|v| v.eviction_tier() == 0));
        assert_eq!(list.len(), 4);
        assert!(list.iter().all(|v| v.eviction_tier() >= 1));
    }

    #[test]
    fn in_play_created_pipelines_queue_ahead_of_unasked_listed_pipelines() {
        let mut queue = Queue::new();
        let unasked = pending("vertex", "u1");
        let in_play = pending("mesh", "ip1");
        in_play.retain_in_play.store(true, Ordering::Relaxed);
        let comp = pending("compute", "c1");
        let req = pending("mesh", "r1");

        assert_eq!(queue.push(&unasked, QUEUED), Some(true));
        assert_eq!(queue.push(&in_play, QUEUED), Some(true));
        assert_eq!(queue.push(&comp, QUEUED), Some(true));
        assert_eq!(queue.push(&req, REQUESTED), Some(true));

        // Expected order: requested -> compute -> drawn/in-play -> unasked.
        assert_eq!(drained(&mut queue), ["r1", "c1", "ip1", "u1"]);
    }

    #[test]
    fn boost_guard_enforces_cap_and_releases_on_drop() {
        let counter = AtomicUsize::new(0);
        let g1 = BoostGuard::try_acquire(&counter, 2).expect("slot 1");
        let g2 = BoostGuard::try_acquire(&counter, 2).expect("slot 2");
        assert!(BoostGuard::try_acquire(&counter, 2).is_none());
        assert_eq!(counter.load(Ordering::Acquire), 2);
        drop(g1);
        let g3 = BoostGuard::try_acquire(&counter, 2).expect("reacquired slot");
        assert_eq!(counter.load(Ordering::Acquire), 2);
        drop(g2);
        drop(g3);
        assert_eq!(counter.load(Ordering::Acquire), 0);
    }

    #[test]
    fn unique_mesh_warm_claims_once_per_shader_and_respects_kill_switch() {
        assert!(parse_warm_unique_ms(None));
        assert!(parse_warm_unique_ms(Some("1")));
        assert!(parse_warm_unique_ms(Some("on")));
        assert!(!parse_warm_unique_ms(Some("0")));
        assert!(!parse_warm_unique_ms(Some("off")));
        assert!(!parse_warm_unique_ms(Some("FALSE")));
        assert!(!parse_warm_unique_ms(Some(" no ")));

        let seen = Mutex::new(std::collections::HashSet::new());
        // Resident PSO records its MS hash without triggering warm-and-drop.
        assert!(!claim_unique_mesh_in(&seen, "ms_resident", true, true));
        // Subsequent unasked PSO sharing that resident MS hash is skipped.
        assert!(!claim_unique_mesh_in(&seen, "ms_resident", false, true));

        // First unasked PSO for a new MS hash warms once; second is skipped.
        assert!(claim_unique_mesh_in(&seen, "ms_unseen", false, true));
        assert!(!claim_unique_mesh_in(&seen, "ms_unseen", false, true));

        // Disabled kill switch never warms.
        assert!(!claim_unique_mesh_in(&seen, "ms_disabled", false, false));
    }

    #[test]
    fn bg_warm_unique_ms_lane_is_lowest_priority_gated_by_phases_done_and_concurrency_capped() {
        assert_eq!(bg_warm_concurrency(2), 1);
        assert_eq!(bg_warm_concurrency(6), 1);
        assert_eq!(bg_warm_concurrency(8), 2);
        assert_eq!(bg_warm_concurrency(12), 2);
        assert_eq!(bg_warm_concurrency(24), 2);

        let mut queue = Queue::new();
        let bg1 = pending("mesh", "bg1");
        let bg2 = pending("mesh", "bg2");
        let bg_asked = pending("mesh", "bg_asked");
        bg_asked.asked.store(42, Ordering::Relaxed);
        let bg_made = pending("mesh", "bg_made");
        bg_made.set_made(None);
        queue.push_bg_warm_unique_ms(bg_asked.clone());
        queue.push_bg_warm_unique_ms(bg_made.clone());
        queue.push_bg_warm_unique_ms(bg1.clone());
        queue.push_bg_warm_unique_ms(bg2.clone());

        // Before wait_until_all_made() completes (allow_bg_warm = false): never pops.
        assert!(queue.pop_with_bg(None, false, 1, 2).is_none());

        // Higher-priority lanes always preempt bg_warm_unique_ms even after PHASES_DONE.
        let normal = pending("vertex", "v1");
        let req = pending("mesh", "r1");
        assert_eq!(queue.push(&normal, QUEUED), Some(true));
        assert_eq!(queue.push(&req, REQUESTED), Some(true));
        match queue.pop_with_bg(None, true, 1, 2) {
            Some(Work::Pipeline { p, .. }) => assert_eq!(p.shaders[0].hash, "r1"),
            _ => panic!("expected requested pipeline ahead of bg_warm"),
        }
        match queue.pop_with_bg(None, true, 1, 2) {
            Some(Work::Pipeline { p, .. }) => assert_eq!(p.shaders[0].hash, "v1"),
            _ => panic!("expected queued pipeline ahead of bg_warm"),
        }

        // Once higher lanes are empty and PHASES_DONE is true: skips already-asked/made,
        // pops bg1, and respects bg_warm_cap = 1 until bg_warm_done().
        match queue.pop_with_bg(None, true, 1, 1) {
            Some(Work::BgWarmUniqueMs(p)) => assert_eq!(p.shaders[0].hash, "bg1"),
            _ => panic!("expected bg1 from bg_warm lane"),
        }
        assert!(queue.pop_with_bg(None, true, 1, 1).is_none());
        assert_eq!(queue.bg_warm_done(), (1, 0));

        match queue.pop_with_bg(None, true, 1, 1) {
            Some(Work::BgWarmUniqueMs(p)) => assert_eq!(p.shaders[0].hash, "bg2"),
            _ => panic!("expected bg2 after slot freed"),
        }
        assert_eq!(queue.bg_warm_done(), (0, 0));
        assert!(queue.pop_with_bg(None, true, 1, 2).is_none());
    }

    #[test]
    fn bg_warm_caps_leave_an_in_play_worker_free_and_use_the_menu_before_play() {
        // windy: 12 logical, 31 GiB -> steady 9, in play 2. The old cap
        // (`bg_warm_concurrency(9)` = 2) took both in-play workers.
        assert_eq!(bg_warm_cap_in_play(2, 9), 1);
        assert_eq!(bg_warm_cap_in_play(2, 2), 1);
        assert_eq!(bg_warm_cap_in_play(1, 1), 0);
        assert_eq!(bg_warm_cap_in_play(1, 9), 0);
        for (in_play, steady) in [(1, 1), (2, 2), (2, 4), (2, 9), (2, 24)] {
            assert!(bg_warm_cap_in_play(in_play, steady) < in_play);
        }
        assert_eq!(bg_warm_cap_before_play(9), 8);
        assert_eq!(bg_warm_cap_before_play(2), 1);
        assert_eq!(bg_warm_cap_before_play(1), 1);

        // Never during the hold, and not before the listed pipelines are queued.
        assert!(!warm_open_before_play(false, false));
        assert!(!warm_open_before_play(true, true));
        assert!(!warm_open_before_play(false, true));
        assert!(warm_open_before_play(true, false));

        assert_eq!(parse_warm_pace_ms(None), DEFAULT_WARM_PACE_MS);
        assert_eq!(parse_warm_pace_ms(Some("0")), 0);
        assert_eq!(parse_warm_pace_ms(Some(" 25 ")), 25);
        assert_eq!(parse_warm_pace_ms(Some("99999")), 5_000);
        assert_eq!(parse_warm_pace_ms(Some("fast")), DEFAULT_WARM_PACE_MS);
    }

    #[test]
    fn bg_warm_before_play_stays_behind_normal_work_and_counts_rolling_against_its_cap() {
        let mut queue = Queue::new();
        let w1 = pending("mesh", "w1");
        let w2 = pending("mesh", "w2");
        let w3 = pending("mesh", "w3");
        for p in [&w1, &w2, &w3] {
            queue.push_bg_warm_unique_ms(p.clone());
        }

        // Normal work (world load creations) goes first.
        let normal = pending("vertex", "load");
        assert_eq!(queue.push(&normal, QUEUED), Some(true));
        match queue.pop_before_play(None, 2) {
            Some(Work::Pipeline { p, .. }) => assert_eq!(p.shaders[0].hash, "load"),
            _ => panic!("expected the world load's pipeline ahead of warms"),
        }

        // Up to the cap at once before play.
        assert!(matches!(queue.pop_before_play(None, 2), Some(Work::BgWarmUniqueMs(_))));
        assert!(matches!(queue.pop_before_play(None, 2), Some(Work::BgWarmUniqueMs(_))));
        assert!(queue.pop_before_play(None, 2).is_none());
        let _ = queue.bg_warm_done();
        let _ = queue.bg_warm_done();

        // In play a rolling upgrade under way fills the warm's only slot: the
        // second in-play worker stays free for a draw's pipeline.
        let stale = pending("vertex", "stale");
        stale.rolling_stale.store(true, Ordering::Release);
        assert_eq!(queue.push_bg_rolling(&stale, ROLLING_LONG_TAIL), Some(true));
        assert!(matches!(
            queue.pop_with_bg(None, true, 2, bg_warm_cap_in_play(2, 9)),
            Some(Work::BgRollingUpgrade { .. })
        ));
        assert!(queue.pop_with_bg(None, true, 2, bg_warm_cap_in_play(2, 9)).is_none());
        let req = pending("vertex", "asked");
        assert_eq!(queue.push(&req, REQUESTED), Some(true));
        match queue.pop_with_bg(None, true, 2, bg_warm_cap_in_play(2, 9)) {
            Some(Work::Pipeline { p, .. }) => assert_eq!(p.shaders[0].hash, "asked"),
            _ => panic!("expected the asked pipeline on the free worker"),
        }
        let _ = queue.bg_rolling_done();
        assert!(matches!(
            queue.pop_with_bg(None, true, 2, bg_warm_cap_in_play(2, 9)),
            Some(Work::BgWarmUniqueMs(_))
        ));
        assert!(queue.pop_with_bg(None, true, 2, bg_warm_cap_in_play(2, 9)).is_none());
    }

    #[test]
    fn bg_rolling_upgrade_lane_prioritizes_drawn_first_promotes_live_and_stays_behind_normal_work() {
        let mut queue = Queue::new();
        let tail = pending("vertex", "tail");
        let mesh = pending("mesh", "mesh");
        let drawn = pending("vertex", "drawn");
        let promoted = pending("vertex", "promoted");
        let warm = pending("mesh", "warm");

        for p in [&tail, &mesh, &drawn, &promoted] {
            p.rolling_stale.store(true, Ordering::Release);
        }
        assert_eq!(queue.push_bg_rolling(&tail, ROLLING_LONG_TAIL), Some(true));
        assert_eq!(queue.push_bg_rolling(&promoted, ROLLING_LONG_TAIL), Some(true));
        assert_eq!(queue.push_bg_rolling(&mesh, ROLLING_MESH_COMPUTE), Some(true));
        assert_eq!(queue.push_bg_rolling(&drawn, ROLLING_DRAWN), Some(true));
        queue.push_bg_warm_unique_ms(warm.clone());

        // Live draw promotes `promoted` from long-tail to drawn tier ahead of mesh/tail!
        assert_eq!(queue.push_bg_rolling(&promoted, ROLLING_DRAWN), Some(false));
        // Duplicate push at same/lower tier is ignored.
        assert_eq!(queue.push_bg_rolling(&promoted, ROLLING_DRAWN), None);
        assert_eq!(queue.push_bg_rolling(&promoted, ROLLING_MESH_COMPUTE), None);

        // Before PHASES_DONE (allow_bg = false): never pops rolling upgrades.
        assert!(queue.pop_with_bg(None, false, 1, 2).is_none());

        // bg_rolling_cap = 0 pauses rolling upgrades completely (LARP_ROLLING_CONCURRENCY=0).
        assert!(queue.pop_with_bg(None, true, 0, 0).is_none());

        // Higher-priority normal work always preempts rolling upgrades even after PHASES_DONE.
        let normal_req = pending("vertex", "req");
        assert_eq!(queue.push(&normal_req, REQUESTED), Some(true));
        match queue.pop_with_bg(None, true, 1, 2) {
            Some(Work::Pipeline { p, .. }) => assert_eq!(p.shaders[0].hash, "req"),
            _ => panic!("expected requested pipeline ahead of rolling upgrades"),
        }

        // Now rolling upgrades drain strictly in order: drawn -> promoted -> mesh -> tail,
        // respecting concurrency cap = 1!
        match queue.pop_with_bg(None, true, 1, 2) {
            Some(Work::BgRollingUpgrade { p, is_drawn }) => {
                assert_eq!(p.shaders[0].hash, "drawn");
                assert!(is_drawn);
            }
            _ => panic!("expected drawn rolling upgrade first"),
        }
        // Concurrency cap = 1 blocks a second rolling upgrade until bg_rolling_done(),
        // even when bg_warm_cap = 2:
        assert_eq!(queue.bg_rolling_making, 1);
        assert!(queue.pop_with_bg(None, true, 1, 0).is_none());
        let _ = queue.bg_rolling_done();

        match queue.pop_with_bg(None, true, 1, 1) {
            Some(Work::BgRollingUpgrade { p, is_drawn }) => {
                assert_eq!(p.shaders[0].hash, "promoted");
                assert!(is_drawn);
            }
            _ => panic!("expected promoted drawn pipeline ahead of mesh/tail"),
        }
        let _ = queue.bg_rolling_done();

        match queue.pop_with_bg(None, true, 1, 1) {
            Some(Work::BgRollingUpgrade { p, is_drawn }) => {
                assert_eq!(p.shaders[0].hash, "mesh");
                assert!(!is_drawn);
            }
            _ => panic!("expected mesh rolling upgrade after drawn"),
        }
        let _ = queue.bg_rolling_done();

        match queue.pop_with_bg(None, true, 1, 1) {
            Some(Work::BgRollingUpgrade { p, is_drawn }) => {
                assert_eq!(p.shaders[0].hash, "tail");
                assert!(!is_drawn);
            }
            _ => panic!("expected long-tail rolling upgrade last"),
        }
        let _ = queue.bg_rolling_done();

        // After rolling upgrades drain, unique-MS warm runs next.
        match queue.pop_with_bg(None, true, 1, 1) {
            Some(Work::BgWarmUniqueMs(p)) => assert_eq!(p.shaders[0].hash, "warm"),
            _ => panic!("expected bg_warm_unique_ms after rolling upgrades"),
        }
        let _ = queue.bg_warm_done();
        assert!(queue.pop_with_bg(None, true, 1, 2).is_none());
    }

    #[test]
    fn bg_rolling_drawn_tier_upgrades_hottest_first_with_up_to_four_idle_workers() {
        let mut queue = Queue::new();
        let names = [
            "cold", "warm", "hottest", "hot", "tied_a", "tied_b", "upgraded",
        ];
        let all: Vec<_> = names.iter().map(|n| pending("vertex", n)).collect();
        for p in &all {
            p.rolling_stale.store(true, Ordering::Release);
            assert_eq!(queue.push_bg_rolling(p, ROLLING_DRAWN), Some(true));
        }
        let tail = pending("vertex", "tail");
        tail.rolling_stale.store(true, Ordering::Release);
        tail.rolling_hits.store(1_000_000, Ordering::Relaxed);
        assert_eq!(queue.push_bg_rolling(&tail, ROLLING_LONG_TAIL), Some(true));

        for (p, hits) in all.iter().zip([0u64, 40, 90_000, 7_000, 15, 15, 1_000_000]) {
            p.rolling_hits.store(hits, Ordering::Relaxed);
        }
        // Upgraded (no longer stale) entries are dropped however hot they were.
        all[6].rolling_stale.store(false, Ordering::Release);

        let pop = |queue: &mut Queue, cap: usize| match queue.pop_with_bg(None, true, cap, 0) {
            Some(Work::BgRollingUpgrade { p, is_drawn }) => {
                assert!(is_drawn || p.shaders[0].hash == "tail");
                Some(p.shaders[0].hash.clone())
            }
            Some(_) => panic!("expected a rolling upgrade"),
            None => None,
        };

        // Four idle workers take the four hottest at once; equal counts keep queue order.
        let first: Vec<_> = (0..4).map_while(|_| pop(&mut queue, 4)).collect();
        assert_eq!(first, ["hottest", "hot", "warm", "tied_a"]);
        assert_eq!(queue.bg_rolling_making, 4);
        assert!(
            pop(&mut queue, 4).is_none(),
            "cap of 4 concurrent rolling upgrades"
        );

        // Counts keep growing while waiting: `cold` overtakes `tied_b`.
        all[0].rolling_hits.store(500, Ordering::Relaxed);
        let _ = queue.bg_rolling_done();
        assert_eq!(pop(&mut queue, 4).as_deref(), Some("cold"));
        let _ = queue.bg_rolling_done();
        assert_eq!(pop(&mut queue, 4).as_deref(), Some("tied_b"));
        let _ = queue.bg_rolling_done();
        // The long tail only after every drawn pipeline, whatever its count.
        assert_eq!(pop(&mut queue, 4).as_deref(), Some("tail"));
        for _ in 0..5 {
            let _ = queue.bg_rolling_done();
        }
        assert!(pop(&mut queue, 4).is_none());
        assert_eq!(queue.bg_rolling_len(), 0);
    }

    #[test]
    fn active_compute_upgrades_cs_hot_first_ahead_of_unasked_work_but_behind_requested() {
        let mut queue = Queue::new();
        let hot = pending("compute", super::super::rolling::CS_HOT_SHADERS[3]);
        let busy = pending("compute", "busy compute");
        let quiet = pending("compute", "quiet compute");
        let drawn = pending("mesh", "drawn mesh");
        for p in [&hot, &busy, &quiet, &drawn] {
            p.rolling_stale.store(true, Ordering::Release);
        }
        assert!(hot.cs_hot() && !busy.cs_hot() && !drawn.cs_hot());
        // A CS_HOT pipeline is active compute even before it is dispatched.
        assert_eq!(hot.rolling_tier(false, false), ROLLING_ACTIVE_COMPUTE);
        assert_eq!(quiet.rolling_tier(false, false), ROLLING_MESH_COMPUTE);
        assert_eq!(quiet.rolling_tier(true, false), ROLLING_ACTIVE_COMPUTE);
        assert_eq!(drawn.rolling_tier(true, false), ROLLING_DRAWN);
        busy.rolling_hits.store(9_000, Ordering::Relaxed);
        quiet.rolling_hits.store(10, Ordering::Relaxed);
        drawn.rolling_hits.store(1_000_000, Ordering::Relaxed);
        assert_eq!(queue.push_bg_rolling(&drawn, ROLLING_DRAWN), Some(true));
        assert_eq!(queue.push_bg_rolling(&quiet, ROLLING_ACTIVE_COMPUTE), Some(true));
        assert_eq!(queue.push_bg_rolling(&busy, ROLLING_ACTIVE_COMPUTE), Some(true));
        assert_eq!(queue.push_bg_rolling(&hot, ROLLING_ACTIVE_COMPUTE), Some(true));
        // Promoted from drawn to active compute, never back down.
        assert_eq!(queue.push_bg_rolling(&busy, ROLLING_DRAWN), None);

        let unasked = pending("vertex", "unasked");
        assert_eq!(queue.push(&unasked, QUEUED), Some(true));
        let asked = pending("vertex", "asked");
        assert_eq!(queue.push(&asked, REQUESTED), Some(true));

        let name = |w: Option<Work>| match w {
            Some(Work::Pipeline { p, .. }) => format!("make {}", p.shaders[0].hash),
            Some(Work::BgRollingUpgrade { p, is_drawn }) => {
                assert!(is_drawn);
                format!("upgrade {}", p.shaders[0].hash)
            }
            Some(Work::BgWarmUniqueMs(p)) => format!("warm {}", p.shaders[0].hash),
            None => "none".to_owned(),
        };
        // Before the phases are done: no upgrade at all.
        assert_eq!(name(queue.pop_with_bg(None, false, 2, 0)), "make asked");
        assert_eq!(name(queue.pop_with_bg(None, false, 2, 0)), "make unasked");
        assert_eq!(name(queue.pop_with_bg(None, false, 2, 0)), "none");

        let later = pending("vertex", "later unasked");
        assert_eq!(queue.push(&later, QUEUED), Some(true));
        let asked_again = pending("vertex", "asked again");
        assert_eq!(queue.push(&asked_again, REQUESTED), Some(true));
        // A draw's request first; then the drawn mesh pipeline (visible
        // geometry), then CS_HOT, ahead of unasked work, up to the cap of two.
        assert_eq!(name(queue.pop_with_bg(None, true, 2, 0)), "make asked again");
        assert_eq!(name(queue.pop_with_bg(None, true, 2, 0)), "upgrade drawn mesh");
        assert_eq!(name(queue.pop_with_bg(None, true, 2, 0)), format!("upgrade {}", super::super::rolling::CS_HOT_SHADERS[3]));
        assert_eq!(queue.bg_rolling_making, 2);
        assert_eq!(name(queue.pop_with_bg(None, true, 2, 0)), "make later unasked");
        assert_eq!(name(queue.pop_with_bg(None, true, 2, 0)), "none");
        let _ = queue.bg_rolling_done();
        assert_eq!(name(queue.pop_with_bg(None, true, 2, 0)), "upgrade busy compute");
        let _ = queue.bg_rolling_done();
        assert_eq!(name(queue.pop_with_bg(None, true, 2, 0)), "upgrade quiet compute");
        let _ = queue.bg_rolling_done();
        let _ = queue.bg_rolling_done();
        assert_eq!(queue.bg_rolling_len(), 0);
    }

    #[test]
    fn rolling_cap_leaves_a_worker_for_gameplay_pipelines() {
        assert_eq!(rolling_cap_for(4, 24), 4);
        assert_eq!(rolling_cap_for(4, 4), 3);
        assert_eq!(rolling_cap_for(3, 3), 2);
        assert_eq!(rolling_cap_for(2, 2), 1);
        assert_eq!(rolling_cap_for(1, 2), 1);
        assert_eq!(rolling_cap_for(0, 24), 0);
        // With the in-play worker cap (steady.min(2) == 2), rolling upgrades
        // use at most 1 worker, leaving 1 worker always free for gameplay PSOs.
        assert_eq!(rolling_cap_for(2, in_play_workers_for(9)), 1);
    }

    #[test]
    fn rolling_pace_keeps_drawn_fast_and_throttles_unasked_long_tail() {
        assert_eq!(rolling_pace_ms_for(5, true), 5);
        assert_eq!(rolling_pace_ms_for(5, false), 25);
        assert_eq!(rolling_pace_ms_for(40, false), 40);
        assert_eq!(rolling_pace_ms_for(0, true), 0);
        assert_eq!(rolling_pace_ms_for(0, false), 0);
    }
}

#[cfg(test)]
mod ready_cache_tests {
    use super::*;
    use std::ffi::c_void;
    use windows::core::{GUID, HRESULT, IUnknown, Interface};

    /// A COM object that answers nothing and counts nothing: what a host
    /// pipeline's PSO and root signature stand for where no call reaches
    /// them (no D3D12 device under Wine).
    #[repr(C)]
    struct Inert {
        methods: &'static InertMethods,
    }

    #[repr(C)]
    struct InertMethods {
        query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
        add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
    }

    unsafe extern "system" fn inert_query(_: *mut c_void, _: *const GUID, out: *mut *mut c_void) -> HRESULT {
        // SAFETY: COM contract: `out` is valid.
        unsafe { *out = std::ptr::null_mut() };
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn inert_count(_: *mut c_void) -> u32 {
        1
    }

    static INERT_METHODS: InertMethods = InertMethods { query: inert_query, add_ref: inert_count, release: inert_count };
    static INERT: Inert = Inert { methods: &INERT_METHODS };

    fn inert<T: Interface>() -> T {
        // SAFETY: a static COM object whose reference counting does nothing.
        unsafe { T::from_raw(std::ptr::from_ref(&INERT).cast_mut().cast()) }
    }

    fn host(name: &str) -> Arc<HostPipeline> {
        Arc::new(HostPipeline {
            compute: true,
            mesh: false,
            pso: inert(),
            root: inert(),
            pso_unk: Some(inert::<IUnknown>()),
            root_unk: Some(inert::<IUnknown>()),
            split_signature: OnceLock::new(),
            stages: Vec::new(),
            slots: 0,
            inputs: Vec::new(),
            rects: false,
            name: Arc::from(name),
            state: String::new(),
            samples: 1,
            sample_mask: u32::MAX,
            quad_stage: false,
            card_name: OnceLock::new(),
            group_base: None,
        })
    }

    /// A pipeline a dispatch already asked for, made: what [`ready`] answers
    /// without waiting or writing anything down.
    fn made(name: &str) -> Arc<Pending> {
        let p = Arc::new(Pending::new(Vec::new(), None));
        p.asked.store(0, Ordering::Relaxed);
        p.noted.store(true, Ordering::Relaxed);
        p.set_made(Some(host(name)));
        p
    }

    fn name_of(cache: &mut ReadyCache, p: &Arc<Pending>) -> Option<String> {
        let (at, hp) = cache.take(p)?;
        let name = hp.name.to_string();
        cache.give_back(at, hp);
        Some(name)
    }

    #[test]
    fn ready_cache_answers_as_ready_does_and_follows_every_change_of_made() {
        let a = made("a");
        let b = made("b");
        let mut cache = ReadyCache::default();
        for _ in 0..3 {
            assert_eq!(name_of(&mut cache, &a).as_deref(), Some("a"));
            assert_eq!(name_of(&mut cache, &b).as_deref(), Some("b"));
        }
        // A hit lends the very host pipeline `ready` gives.
        let (at, lent) = cache.take(&a).unwrap();
        assert!(Arc::ptr_eq(&lent, &ready(&a).unwrap()));
        cache.give_back(at, lent);

        // A rolling swap: the next take sees the new one.
        assert!(a.swap_made(host("a2")));
        assert_eq!(name_of(&mut cache, &a).as_deref(), Some("a2"));
        // A reload's put.
        a.put_made(Some(host("a3")));
        assert_eq!(name_of(&mut cache, &a).as_deref(), Some("a3"));
        // Not makeable any more: no host pipeline, as `ready` says.
        b.set_made(None);
        assert_eq!(name_of(&mut cache, &b), None);
        assert!(ready(&b).is_none());

        // Cleared, it holds no host pipeline, and answers as before.
        cache.clear();
        assert!(cache.slots.iter().all(|s| s.made.is_none() && s.key == 0));
        assert_eq!(name_of(&mut cache, &a).as_deref(), Some("a3"));
    }

    #[test]
    fn a_pipeline_made_again_at_the_same_address_is_another_entry() {
        let mut cache = ReadyCache::default();
        let a = made("old");
        assert_eq!(name_of(&mut cache, &a).as_deref(), Some("old"));
        let key = Arc::as_ptr(&a) as usize;
        let epoch = a.made_epoch.load(Ordering::Relaxed);
        drop(a);
        // Whatever lands at the address, its epoch was never seen before.
        let b = made("new");
        assert_ne!(b.made_epoch.load(Ordering::Relaxed), epoch);
        if Arc::as_ptr(&b) as usize == key {
            assert_eq!(name_of(&mut cache, &b).as_deref(), Some("new"));
        }
        assert_eq!(name_of(&mut cache, &b).as_deref(), Some("new"));
    }

    #[test]
    fn colliding_pipelines_share_a_slot_and_still_answer_right() {
        let mut cache = ReadyCache::default();
        let pipes: Vec<_> = (0..4 * READY_SLOTS).map(|i| made(&format!("p{i}"))).collect();
        for round in 0..2 {
            for (i, p) in pipes.iter().enumerate() {
                assert_eq!(name_of(&mut cache, p), Some(format!("p{i}")), "round {round}");
            }
        }
    }

    #[test]
    fn use_ticks_once_per_pipeline_and_frame() {
        let p = made("p");
        p.last_frame.store(0, Ordering::Relaxed);
        note_used(&p, 10);
        let first = p.last_used.load(Ordering::Relaxed);
        for _ in 0..100 {
            note_used(&p, 10);
        }
        assert_eq!(p.last_used.load(Ordering::Relaxed), first);
        assert_eq!(p.last_frame.load(Ordering::Relaxed), 10);
        note_used(&p, 11);
        assert!(p.last_used.load(Ordering::Relaxed) > first);
        assert_eq!(p.last_frame.load(Ordering::Relaxed), 11);
    }

    /// `ready`'s tail before the cache: a use tick per call.
    fn ready_ticking_every_call(p: &Arc<Pending>) -> Option<Arc<HostPipeline>> {
        if p.rolling_stale.load(Ordering::Relaxed) {
            p.rolling_hits.fetch_add(1, Ordering::Relaxed);
        }
        if p.asked.load(Ordering::Relaxed) != u64::MAX && p.noted.load(Ordering::Relaxed) {
            let out = p.get_made();
            if out.is_some() {
                p.last_used.store(USE_TICK.fetch_add(1, Ordering::Relaxed), Ordering::Relaxed);
                p.last_frame.store(crate::frame::current(), Ordering::Relaxed);
                let tier = if p.computes() { ROLLING_ACTIVE_COMPUTE } else { ROLLING_DRAWN };
                if p.rolling_stale.load(Ordering::Acquire) && p.rolling_state.load(Ordering::Relaxed) < tier {
                    enqueue_bg_rolling_upgrade(p, tier);
                }
            }
            return out;
        }
        ready(p)
    }

    /// ns per dispatch for the host pipeline look-up of 10,000 dispatches
    /// alternating over `n` compute pipelines, on `threads` recording
    /// threads at once (each its own recording's cache, the pipelines
    /// shared), best of `reps`.
    fn per_dispatch(n: usize, threads: usize, how: u8) -> f64 {
        const DISPATCHES: usize = 10_000;
        let reps = 30;
        let pipes: Arc<Vec<Arc<Pending>>> = Arc::new((0..n).map(|i| made(&format!("cs{i}"))).collect());
        let barrier = Arc::new(std::sync::Barrier::new(threads));
        let runs: Vec<_> = (0..threads)
            .map(|t| {
                let (pipes, barrier) = (Arc::clone(&pipes), Arc::clone(&barrier));
                std::thread::spawn(move || {
                    let mut cache = ReadyCache::default();
                    let mut best = f64::MAX;
                    for _ in 0..reps {
                        barrier.wait();
                        let start = Instant::now();
                        let mut sink = 0usize;
                        for i in 0..DISPATCHES {
                            // Alternating, a stride apart per thread.
                            let p = &pipes[(i * 7 + t) % pipes.len()];
                            match how {
                                0 => {
                                    let hp = ready_ticking_every_call(p).unwrap();
                                    sink ^= std::hint::black_box(&*hp).slots as usize;
                                }
                                1 => {
                                    let hp = ready(p).unwrap();
                                    sink ^= std::hint::black_box(&*hp).slots as usize;
                                }
                                _ => {
                                    let (at, hp) = cache.take(p).unwrap();
                                    sink ^= std::hint::black_box(&*hp).slots as usize;
                                    cache.give_back(at, hp);
                                }
                            }
                        }
                        std::hint::black_box(sink);
                        best = best.min(start.elapsed().as_nanos() as f64 / DISPATCHES as f64);
                    }
                    best
                })
            })
            .collect();
        let all: Vec<f64> = runs.into_iter().map(|r| r.join().unwrap()).collect();
        all.iter().sum::<f64>() / all.len() as f64
    }

    #[test]
    #[ignore = "microbenchmark: run explicitly with --release --ignored --nocapture"]
    fn bench_ready_cache_10k_alternating_dispatches() {
        println!("host pipeline look-up per dispatch, 10,000 dispatches alternating over N compute pipelines (ns, best of 30, mean over threads)");
        println!("{:>4} {:>8} {:>12} {:>14} {:>12} {:>8}", "N", "threads", "before", "ready (tick)", "cache", "cut");
        for &(n, threads) in &[(16, 1), (64, 1), (128, 1), (16, 4), (64, 4), (128, 4), (16, 8)] {
            let before = per_dispatch(n, threads, 0);
            let now = per_dispatch(n, threads, 1);
            let cached = per_dispatch(n, threads, 2);
            println!(
                "{n:>4} {threads:>8} {before:>12.1} {now:>14.1} {cached:>12.1} {:>7.0}%",
                (1.0 - cached / before) * 100.0
            );
        }
    }
}
