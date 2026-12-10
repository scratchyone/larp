//! Moving compute-only spans of the title's graphics lists to the host's
//! async compute queue (`LARP_OPT_ASYNC_SPLIT`, opt-in, off by default).
//!
//! With more than five recording threads the title's own async compute is
//! switched off (`apps/larp/src/subrender.rs`), so every dispatch it records
//! lands in its graphics lists and runs on host queue [`GRAPHICS`]. A run of
//! dispatches in such a list (a *span*) can run on host queue [`COMPUTE`]
//! beside the draws recorded after it, where nothing orders the two.
//!
//! # What is moved
//!
//! A span starts at a dispatch and holds only what a compute list runs as
//! the title recorded it: dispatches, compute root arguments, heaps, the
//! pipeline, and title barrier calls each of whose entries is legal on a
//! compute list with no help from the layer ([`BarrierClass::compute_ok`]:
//! compute-legal host layouts on both sides, no depth texture with a colour
//! twin, no discard-to-zero). Anything else ends it. The recording is cut
//! there (`crate::list`): the parts before and after are direct host lists,
//! the span a compute host list, given the draw state again
//! (`crate::draw::State::replay`).
//!
//! # Order (why it is safe)
//!
//! Three rules, each a fence on the host queues (`crate::host::Host`'s
//! `execute_late` splits a submission into segments by host queue):
//!
//! 1. A span starts behind everything sent to [`GRAPHICS`] before it: the
//!    whole of the title's list up to the span, and every list before.
//!    Nothing the span reads or overwrites is still being written or read
//!    by earlier graphics work, whatever its barriers say.
//! 2. After a span, the direct list runs on unjoined (beside the span) only
//!    while the title itself does not order its work behind the span's: up
//!    to the first barrier entry whose SyncBefore names a stage the span
//!    may run ([`SPAN_SYNC`], with the title's malformed NONE widened to
//!    ALL), or any command that is not a draw, a state setter, or a barrier
//!    call (copies, clears, queries, value writes and waits, pipeline syncs,
//!    indirect execution, legacy barriers, the layer's foreign work, the
//!    list's end): there the direct list is cut and its next part waits
//!    for the compute queue (a *join*). A span whose own barriers order
//!    work after them beyond compute ([`BarrierClass::orders_beyond_compute`])
//!    is joined right at its end. Under the D3D12 contract every hazard
//!    between two commands of one queue is named by such a barrier, so
//!    what runs unjoined beside the span shares nothing with it.
//! 3. Every title list ends joined, so the fence the title's next
//!    submission or signal goes behind covers the span.
//!
//! The layer's own cross-queue machinery (`crate::queues`: what both queues'
//! flights touch, the sends, the relay, `WHY_UNTOLD`'s bracketing) applies
//! to the segments as it does to the title's own compute submissions, and
//! only adds waits.
//!
//! # Layouts
//!
//! A texture a span's shaders read through a view picked from a heap is not
//! known to the layer. A texture left by a barrier in a `DIRECT_QUEUE_*`
//! layout may not be used on a compute queue (DirectX-Specs
//! `D3D12EnhancedBarriers.md`, "Queue type specific layouts"), and the
//! title takes depth read with shader read to `DIRECT_QUEUE_GENERIC_READ`.
//! With splitting on, every queue-specific direct layout is given its
//! queue-agnostic twin (`crate::barriers` `queue_agnostic`), which both
//! queues may use and which allows every access the direct one does: depth
//! read with shader read goes to
//! `DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE` (Agility SDK 1.618
//! on, [`SHARED_READ_SDK`]), not `GENERIC_READ`, which has no depth read
//! (that made every such barrier invalid and the list's `Close` fail with
//! `E_INVALIDARG`). The direct queue's `COMMON` has none: `COMMON` lacks
//! unordered access, so it stays, and a barrier naming it is not a span's.
//! That costs a decompression at the transition on hardware that keeps
//! compressed data a compute queue cannot read.
//!
//! # Which spans
//!
//! A span that is joined at once overlaps nothing and costs two
//! `ExecuteCommandLists` boundaries and two fence waits. Each span is
//! measured as if split (its dispatches, the draws run unjoined after it)
//! and keyed by the title pipeline of its first dispatch; one is split only
//! when the last span of its key reached [`min_dispatches`] and
//! [`min_draws`]. `LARP_OPT_ASYNC_SPLIT=census` measures and splits none.
//!
//! [`GRAPHICS`]: crate::queues::GRAPHICS
//! [`COMPUTE`]: crate::queues::COMPUTE

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What `LARP_OPT_ASYNC_SPLIT` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Unset, `0`, `off`: nothing is measured or moved.
    Off,
    /// `census`: spans are measured (logged), none is moved.
    Census,
    /// `1`, `on`: spans that qualify are moved.
    Split,
}

/// The mode a value of `LARP_OPT_ASYNC_SPLIT` asks for.
pub(crate) fn parse_mode(value: Option<&std::ffi::OsStr>) -> Mode {
    let Some(value) = value else { return Mode::Off };
    let text = value.to_string_lossy();
    let text = text.trim();
    if text.eq_ignore_ascii_case("census") || text.eq_ignore_ascii_case("measure") {
        return Mode::Census;
    }
    if text == "1" || text.eq_ignore_ascii_case("on") || text.eq_ignore_ascii_case("true") {
        Mode::Split
    } else {
        Mode::Off
    }
}

/// The value that picks the mode: `LARP_OPT_ASYNC_SPLIT` when set, else
/// its alias `LARP_OPT_ASYNC_COMPUTE`.
pub(crate) fn requested<'a>(
    split: Option<&'a std::ffi::OsStr>,
    compute: Option<&'a std::ffi::OsStr>,
) -> Option<&'a std::ffi::OsStr> {
    split.or(compute)
}

/// The first Agility SDK whose runtime has the layout
/// `DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE`
/// (`crate::barriers::LAYOUT_SHARED_READ`), which a split run takes the
/// title's direct-queue read layout to.
pub(crate) const SHARED_READ_SDK: u32 = 618;

/// The mode of this run: [`Mode::Split`] needs host queue `COMPUTE` to be a
/// true compute queue (`crate::queues::async_compute`) and an Agility SDK
/// runtime of [`SHARED_READ_SDK`] or later; without them a split request
/// measures only.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = parse_mode(requested(
            std::env::var_os("LARP_OPT_ASYNC_SPLIT").as_deref(),
            std::env::var_os("LARP_OPT_ASYNC_COMPUTE").as_deref(),
        ));
        let sdk = crate::pipeline::library::agility_sdk_version();
        let mode = if asked == Mode::Split && !crate::queues::async_compute() {
            tracing::warn!(
                "async split: LARP_OPT_ASYNC_SPLIT=1 needs the async compute queue (LARP_ASYNC_COMPUTE on, \
                 LARP_ONE_QUEUE off, late submission); measuring only"
            );
            Mode::Census
        } else if asked == Mode::Split && !sdk.is_some_and(|v| v >= SHARED_READ_SDK) {
            tracing::warn!(
                sdk = ?sdk,
                "async split: LARP_OPT_ASYNC_SPLIT=1 needs the Agility SDK runtime {SHARED_READ_SDK} or later \
                 (the depth-read layout a compute queue may also read); measuring only"
            );
            Mode::Census
        } else {
            asked
        };
        tracing::info!(
            ?mode,
            min_dispatches = min_dispatches(),
            min_draws = min_draws(),
            "perf: compute-only spans of graphics lists on the async compute queue (LARP_OPT_ASYNC_SPLIT, opt-in)"
        );
        mode
    })
}

/// Whether spans are tracked at all.
#[inline]
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// Whether direct layouts are made queue-agnostic ([`Mode::Split`] only).
#[inline]
pub(crate) fn agnostic_layouts() -> bool {
    mode() == Mode::Split
}

fn env_count(name: &str, default: u32) -> u32 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// The fewest dispatches a key's last span had for its next to be moved
/// (`LARP_OPT_ASYNC_SPLIT_MIN_DISPATCHES`, default 2).
pub(crate) fn min_dispatches() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| env_count("LARP_OPT_ASYNC_SPLIT_MIN_DISPATCHES", 2).max(1))
}

/// The fewest draws a key's last span ran unjoined beside
/// (`LARP_OPT_ASYNC_SPLIT_MIN_DRAWS`, default 16).
pub(crate) fn min_draws() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| env_count("LARP_OPT_ASYNC_SPLIT_MIN_DRAWS", 16).max(1))
}

// D3D12_BARRIER_SYNC bits.
const SYNC_NONE: u32 = 0;
const SYNC_ALL: u32 = 0x1;
const SYNC_COMPUTE_SHADING: u32 = 0x80;
const SYNC_RAYTRACING: u32 = 0x100;
const SYNC_COPY: u32 = 0x200;
const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
const SYNC_ALL_SHADING: u32 = 0x1000;
const SYNC_NON_PIXEL_SHADING: u32 = 0x2000;
const SYNC_EMIT_POSTBUILD: u32 = 0x4000;
const SYNC_CLEAR_UAV: u32 = 0x8000;
const SYNC_BUILD_RTAS: u32 = 0x80_0000;
const SYNC_COPY_RTAS: u32 = 0x100_0000;
const SYNC_SPLIT: u32 = 0x8000_0000;
/// D3D12_BARRIER_ACCESS_NO_ACCESS.
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;

/// The sync scopes that name work a span may run (its dispatches, the
/// layer's copies and clears inside them, ray queries), and those that name
/// everything (ALL, ALL_SHADING, NON_PIXEL_SHADING) or are split.
pub(crate) const SPAN_SYNC: u32 = SYNC_ALL
    | SYNC_COMPUTE_SHADING
    | SYNC_RAYTRACING
    | SYNC_COPY
    | SYNC_EXECUTE_INDIRECT
    | SYNC_ALL_SHADING
    | SYNC_NON_PIXEL_SHADING
    | SYNC_EMIT_POSTBUILD
    | SYNC_CLEAR_UAV
    | SYNC_BUILD_RTAS
    | SYNC_COPY_RTAS
    | SYNC_SPLIT;

/// The SyncAfter scopes whose work only a compute queue runs in a span.
const COMPUTE_ONLY_AFTER: u32 =
    SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_EMIT_POSTBUILD;

/// A title sync value as it orders: NONE with an access is malformed and
/// taken as ALL (as `crate::barriers` records it).
pub(crate) const fn effective_sync(sync: u32, access: u32) -> u32 {
    if sync == SYNC_NONE && access != ACCESS_NO_ACCESS { SYNC_ALL } else { sync }
}

/// An entry with this SyncBefore waits for work a span may have run.
pub(crate) const fn waits_span(sync_before: u32) -> bool {
    sync_before & SPAN_SYNC != 0
}

/// An entry with this SyncAfter orders work after it that is not a span's.
pub(crate) const fn orders_beyond_compute(sync_after: u32) -> bool {
    sync_after != SYNC_NONE && sync_after & !COMPUTE_ONLY_AFTER != 0
}

/// What a title barrier call is to the splitter (`crate::barriers`
/// `split_class`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BarrierClass {
    /// Every entry may stand in a compute list as the layer records it,
    /// with nothing of the layer's moved to the graphics queue for it.
    pub(crate) compute_ok: bool,
    /// An entry waits for work a span may run ([`waits_span`]).
    pub(crate) waits_span: bool,
    /// An entry orders work after it that a span does not run
    /// ([`orders_beyond_compute`]).
    pub(crate) orders_beyond_compute: bool,
}

impl BarrierClass {
    /// A call the splitter cannot read: never in a span, always a join.
    pub(crate) const UNKNOWN: Self = Self { compute_ok: false, waits_span: true, orders_beyond_compute: true };

    /// Adds one entry: its two syncs and accesses, and whether it may
    /// stand in a compute list.
    pub(crate) fn entry(&mut self, sync: [u32; 2], access: [u32; 2], compute_ok: bool) {
        let before = effective_sync(sync[0], access[0]);
        let after = effective_sync(sync[1], access[1]);
        // (An entry with SyncBefore NONE orders nothing and is dropped,
        // as is one with SyncAfter NONE: `crate::barriers::read`.)
        if before == SYNC_NONE || after == SYNC_NONE {
            self.compute_ok &= compute_ok;
            return;
        }
        self.compute_ok &= compute_ok;
        self.waits_span |= waits_span(before);
        self.orders_beyond_compute |= orders_beyond_compute(after);
    }

    /// A call with no entries yet: compute-legal, ordering nothing.
    pub(crate) const fn empty() -> Self {
        Self { compute_ok: true, waits_span: false, orders_beyond_compute: false }
    }
}

/// What an [`Op::Other`] is, for the census of why spans were joined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Other {
    /// Copies, resolves, uploads by address.
    Copy = 0,
    /// Render-target and depth clears.
    Clear = 1,
    /// Query begin, end and resolve.
    Query = 2,
    /// Value writes and waits, pipeline syncs.
    Sync = 3,
    /// Indirect execution of dispatches (and of a signature not read).
    Indirect = 4,
    /// Legacy (`ResourceBarrier`) barriers.
    LegacyBarrier = 5,
    /// The layer's own work in the list (upscalers, ray-tracing hooks).
    Foreign = 6,
}
const OTHERS: usize = 7;

/// The op an `ExecuteIndirect` of the title's signature argument `kind` is:
/// indirect draws (`D3D12_INDIRECT_ARGUMENT_TYPE` draw 0, indexed draw 1,
/// mesh dispatch 10) are draws.
/// Their arguments, and the count, are read at `SYNC_EXECUTE_INDIRECT`: a
/// span that wrote them is waited for by a barrier entry naming its work
/// ([`waits_span`]) before them, as for any other draw. Dispatches, and
/// whatever is not read, join.
pub(crate) const fn indirect_op(kind: Option<u32>) -> Op {
    match kind {
        Some(0 | 1 | 10) => Op::Draw,
        _ => Op::Other(Other::Indirect),
    }
}

/// A title list command, as the splitter sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    /// State kept by the draw state and recorded by the next draw or
    /// dispatch (root arguments, heaps, the pipeline, upload blocks), or
    /// nothing at all.
    Neutral,
    /// Graphics state recorded at once (viewports, targets, buffers, the
    /// shading rate): never in a compute list, orders no work.
    GraphicsState,
    /// A dispatch, by the title pipeline it runs (the span's key).
    Dispatch(usize),
    /// A draw or a mesh dispatch.
    Draw,
    /// A title barrier call (`BarrierX` groups).
    Barrier(BarrierClass),
    /// Anything else: copies, clears, resolves, queries, value writes and
    /// waits, pipeline syncs, indirect dispatches, legacy barriers, the
    /// layer's foreign work (upscalers, ray-tracing hooks).
    Other(Other),
    /// The title closes the list.
    End,
}

/// A cut the splitter asks of the recording (`crate::list`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cut {
    /// Close the direct part; record on in a compute host list.
    OpenSpan,
    /// Close the span; record on in a direct host list that runs beside it.
    CloseSpan,
    /// Close the span; record on in a direct host list behind it.
    CloseAndJoin,
    /// Close the direct part that runs beside the span; record on in a
    /// direct host list behind it.
    Join,
}

/// A cut and whether it is made: a span not moved is measured only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub(crate) cut: Cut,
    pub(crate) apply: bool,
}

/// At most two cuts per command (a join, then a span opened).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Steps([Option<Step>; 2]);

impl Steps {
    fn push(&mut self, cut: Cut, apply: bool) {
        let slot = self.0.iter_mut().find(|s| s.is_none()).expect("at most two cuts per command");
        *slot = Some(Step { cut, apply });
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = Step> + '_ {
        self.0.iter().flatten().copied()
    }
}

/// Why a span's unjoined run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ended {
    /// Its own barriers order later graphics work behind it.
    OwnBarrier,
    /// A barrier entry waits for work it ran.
    Barrier,
    /// A command that is not a draw, state or barrier.
    Other(Other),
    /// The next dispatch (a span opens behind it).
    Dispatch,
    /// The list's end.
    End,
}

impl Ended {
    /// Its slot in the census.
    const fn index(self) -> usize {
        match self {
            Self::OwnBarrier => 0,
            Self::Barrier => 1,
            Self::Dispatch => 2,
            Self::End => 3,
            Self::Other(o) => 4 + o as usize,
        }
    }
}
const ENDED: usize = 4 + OTHERS;

/// A finished span, as measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub(crate) key: usize,
    pub(crate) apply: bool,
    pub(crate) dispatches: u32,
    /// Draws recorded after it before its join.
    pub(crate) draws: u32,
    must_join: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Phase {
    #[default]
    Direct,
    /// Recording the span.
    Span(Span),
    /// The span is closed; the direct list runs beside it.
    Beside(Span),
}

/// The splitter of one title list: where its recording is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Splitter {
    phase: Phase,
}

impl Splitter {
    /// Back to the start (the title resets the list).
    pub(crate) fn reset(&mut self) {
        self.phase = Phase::Direct;
    }

    /// The span just opened stays in the direct list (no compute list to
    /// record it in): it is measured only.
    pub(crate) fn unapply(&mut self) {
        if let Phase::Span(span) = &mut self.phase {
            span.apply = false;
        }
    }

    /// Whether the list records into a span now.
    #[cfg(test)]
    pub(crate) fn in_span(&self) -> bool {
        matches!(self.phase, Phase::Span(_))
    }

    /// Whether a span recorded in this list may still be running beside
    /// it (a span or its unjoined run).
    #[cfg(test)]
    pub(crate) fn unjoined(&self) -> bool {
        !matches!(self.phase, Phase::Direct)
    }

    /// The cuts `op` asks for, before it is recorded. `can_open`: a span
    /// may open now (no query open in the list); `decide`: whether a span
    /// of this key is moved; `ended`: told of each span finished.
    pub(crate) fn step(
        &mut self,
        op: Op,
        can_open: bool,
        decide: impl FnOnce(usize) -> bool,
        mut ended: impl FnMut(Span, Ended),
    ) -> Steps {
        let mut steps = Steps::default();
        match &mut self.phase {
            Phase::Direct => {}
            Phase::Span(span) => match op {
                Op::Neutral => return steps,
                Op::Dispatch(_) => {
                    span.dispatches += 1;
                    return steps;
                }
                Op::Barrier(class) if class.compute_ok => {
                    span.must_join |= class.orders_beyond_compute;
                    return steps;
                }
                _ => {
                    let span = *span;
                    let join_now = match op {
                        Op::Draw | Op::GraphicsState => false,
                        Op::Barrier(class) => class.waits_span,
                        _ => true,
                    };
                    if span.must_join || join_now {
                        let why = if span.must_join {
                            Ended::OwnBarrier
                        } else {
                            match op {
                                Op::Barrier(_) => Ended::Barrier,
                                Op::End => Ended::End,
                                Op::Other(o) => Ended::Other(o),
                                _ => unreachable!("only barriers and other commands join a span at once"),
                            }
                        };
                        ended(span, why);
                        steps.push(Cut::CloseAndJoin, span.apply);
                        self.phase = Phase::Direct;
                        return steps;
                    }
                    steps.push(Cut::CloseSpan, span.apply);
                    let mut beside = span;
                    if op == Op::Draw {
                        beside.draws += 1;
                    }
                    self.phase = Phase::Beside(beside);
                    return steps;
                }
            },
            Phase::Beside(span) => {
                let why = match op {
                    Op::Draw => {
                        span.draws += 1;
                        return steps;
                    }
                    Op::Neutral | Op::GraphicsState => return steps,
                    Op::Barrier(class) if !class.waits_span => return steps,
                    Op::Barrier(_) => Ended::Barrier,
                    Op::Dispatch(_) => Ended::Dispatch,
                    Op::End => Ended::End,
                    Op::Other(o) => Ended::Other(o),
                };
                let span = *span;
                ended(span, why);
                steps.push(Cut::Join, span.apply);
                self.phase = Phase::Direct;
            }
        }
        if let (Phase::Direct, Op::Dispatch(key)) = (self.phase, op)
            && can_open
        {
            let apply = decide(key);
            self.phase = Phase::Span(Span { key, apply, dispatches: 1, draws: 0, must_join: false });
            steps.push(Cut::OpenSpan, apply);
        }
        steps
    }
}

/// The last span of each key: its dispatches and the draws beside it.
static LEARNED: std::sync::Mutex<Option<std::collections::HashMap<usize, (u32, u32)>>> = std::sync::Mutex::new(None);

/// Whether a span keyed `key` is moved now.
pub(crate) fn decide(key: usize) -> bool {
    if mode() != Mode::Split {
        return false;
    }
    let learned = LEARNED.lock().unwrap_or_else(|e| e.into_inner());
    learned
        .as_ref()
        .and_then(|m| m.get(&key))
        .is_some_and(|&(dispatches, draws)| qualifies(dispatches, draws, min_dispatches(), min_draws()))
}

/// Whether a span of `dispatches` with `draws` beside it is worth moving.
pub(crate) const fn qualifies(dispatches: u32, draws: u32, min_dispatches: u32, min_draws: u32) -> bool {
    dispatches >= min_dispatches && draws >= min_draws
}

/// Totals since the last census line: spans, moved, dispatches in spans,
/// draws beside them, spans of at least [`min_dispatches`], the most draws
/// beside one of those, then spans by [`Ended`].
static CENSUS: [AtomicU64; 6 + ENDED] = [const { AtomicU64::new(0) }; 6 + ENDED];
/// The spans between census lines.
const CENSUS_EVERY: u64 = 4096;

/// A span finished: it is learned and counted, and every
/// [`CENSUS_EVERY`] spans a line is logged.
pub(crate) fn finished(span: Span, why: Ended) {
    LEARNED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(span.key, (span.dispatches, span.draws));
    CENSUS[1].fetch_add(u64::from(span.apply), Relaxed);
    CENSUS[2].fetch_add(u64::from(span.dispatches), Relaxed);
    CENSUS[3].fetch_add(u64::from(span.draws), Relaxed);
    if span.dispatches >= min_dispatches() {
        CENSUS[4].fetch_add(1, Relaxed);
        CENSUS[5].fetch_max(u64::from(span.draws), Relaxed);
    }
    CENSUS[6 + why.index()].fetch_add(1, Relaxed);
    if CENSUS[0].fetch_add(1, Relaxed) + 1 >= CENSUS_EVERY {
        let take = |i: usize| CENSUS[i].swap(0, Relaxed);
        let spans = take(0);
        let [moved, dispatches, draws, long, most_draws] = [1, 2, 3, 4, 5].map(take);
        let ended: [u64; ENDED] = std::array::from_fn(|i| take(6 + i));
        let other = |o: Other| ended[Ended::Other(o).index()];
        let qualified = LEARNED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |m| m.values().filter(|&&(d, w)| qualifies(d, w, min_dispatches(), min_draws())).count());
        tracing::info!(
            mode = ?mode(),
            spans,
            moved,
            dispatches,
            draws_beside = draws,
            spans_of_min_dispatches = long,
            most_draws_beside_one = most_draws,
            joined_by_own_barrier = ended[Ended::OwnBarrier.index()],
            joined_by_barrier = ended[Ended::Barrier.index()],
            joined_by_next_dispatch = ended[Ended::Dispatch.index()],
            joined_at_list_end = ended[Ended::End.index()],
            joined_by_copy = other(Other::Copy),
            joined_by_clear = other(Other::Clear),
            joined_by_query = other(Other::Query),
            joined_by_sync = other(Other::Sync),
            joined_by_indirect_dispatch = other(Other::Indirect),
            joined_by_legacy_barrier = other(Other::LegacyBarrier),
            joined_by_layer_work = other(Other::Foreign),
            keys_qualified = qualified,
            min_dispatches = min_dispatches(),
            min_draws = min_draws(),
            submissions_split = crate::host::ASYNC_SPLIT_STATS[0].swap(0, Relaxed),
            segments_sent = crate::host::ASYNC_SPLIT_STATS[1].swap(0, Relaxed),
            "async split: census"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PIXEL: u32 = 0x10;
    const RT: u32 = 0x40;
    const DEPTH: u32 = 0x20;
    const DRAW: u32 = 0x2;

    fn compute_barrier() -> Op {
        let mut c = BarrierClass::empty();
        c.entry([SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], [0x10, 0x80], true);
        Op::Barrier(c)
    }

    fn run(ops: &[Op], decide: bool) -> (Vec<Step>, Vec<(Span, Ended)>) {
        let mut s = Splitter::default();
        let mut steps = Vec::new();
        let mut ended = Vec::new();
        for &op in ops {
            steps.extend(s.step(op, true, |_| decide, |span, why| ended.push((span, why))).iter());
        }
        assert!(!s.unjoined(), "every list ends joined");
        (steps, ended)
    }

    fn cuts(steps: &[Step]) -> Vec<Cut> {
        steps.iter().map(|s| s.cut).collect()
    }

    #[test]
    fn mode_parsing() {
        use std::ffi::OsStr;
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some(OsStr::new("0"))), Mode::Off);
        assert_eq!(parse_mode(Some(OsStr::new("off"))), Mode::Off);
        assert_eq!(parse_mode(Some(OsStr::new(""))), Mode::Off);
        assert_eq!(parse_mode(Some(OsStr::new("1"))), Mode::Split);
        assert_eq!(parse_mode(Some(OsStr::new("on"))), Mode::Split);
        assert_eq!(parse_mode(Some(OsStr::new("census"))), Mode::Census);
        assert_eq!(parse_mode(Some(OsStr::new(" CENSUS "))), Mode::Census);
    }

    #[test]
    fn the_split_flag_wins_over_its_async_compute_alias() {
        use std::ffi::OsStr;
        let (one, zero) = (Some(OsStr::new("1")), Some(OsStr::new("0")));
        assert_eq!(parse_mode(requested(None, one)), Mode::Split);
        assert_eq!(parse_mode(requested(None, Some(OsStr::new("census")))), Mode::Census);
        assert_eq!(parse_mode(requested(zero, one)), Mode::Off);
        assert_eq!(parse_mode(requested(one, zero)), Mode::Split);
        assert_eq!(parse_mode(requested(None, None)), Mode::Off);
    }

    #[test]
    fn sync_scopes() {
        for s in [SYNC_ALL, SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING, SYNC_NON_PIXEL_SHADING, SYNC_COPY, SYNC_RAYTRACING, SYNC_SPLIT] {
            assert!(waits_span(s), "{s:#x} names span work");
        }
        for s in [SYNC_NONE, PIXEL, RT, DEPTH, DRAW, 0x4, 0x8, 0x400] {
            assert!(!waits_span(s), "{s:#x} names graphics work only");
        }
        assert!(!orders_beyond_compute(SYNC_COMPUTE_SHADING));
        assert!(!orders_beyond_compute(SYNC_COMPUTE_SHADING | SYNC_RAYTRACING));
        assert!(!orders_beyond_compute(SYNC_NONE));
        for s in [SYNC_ALL, PIXEL, SYNC_ALL_SHADING, SYNC_NON_PIXEL_SHADING, SYNC_COPY, SYNC_EXECUTE_INDIRECT, DRAW] {
            assert!(orders_beyond_compute(s), "{s:#x} orders work a span does not run");
        }
        // NONE with an access is malformed: it orders everything.
        assert_eq!(effective_sync(SYNC_NONE, 0x80), SYNC_ALL);
        assert_eq!(effective_sync(SYNC_NONE, ACCESS_NO_ACCESS), SYNC_NONE);
    }

    #[test]
    fn barrier_class_entries() {
        let mut c = BarrierClass::empty();
        c.entry([PIXEL, SYNC_COMPUTE_SHADING], [0x80, 0x80], true);
        assert_eq!(c, BarrierClass { compute_ok: true, waits_span: false, orders_beyond_compute: false });
        c.entry([SYNC_COMPUTE_SHADING, PIXEL], [0x10, 0x80], true);
        assert!(c.waits_span && c.orders_beyond_compute);
        let mut d = BarrierClass::empty();
        d.entry([RT, PIXEL], [0x4, 0x80], false);
        assert!(!d.compute_ok && !d.waits_span);
        // Dropped entries order nothing but still need a compute list.
        let mut e = BarrierClass::empty();
        e.entry([SYNC_NONE, SYNC_ALL], [ACCESS_NO_ACCESS, 0x80], false);
        assert!(!e.compute_ok && !e.waits_span && !e.orders_beyond_compute);
        // Malformed NONE with an access is ALL.
        let mut f = BarrierClass::empty();
        f.entry([SYNC_NONE, SYNC_COMPUTE_SHADING], [0x80, 0x80], true);
        assert!(f.waits_span);
    }

    #[test]
    fn a_span_with_draws_beside_it_joins_at_the_first_barrier_that_waits_for_it() {
        let mut waits = BarrierClass::empty();
        waits.entry([SYNC_COMPUTE_SHADING, PIXEL], [0x10, 0x80], false);
        let mut unrelated = BarrierClass::empty();
        unrelated.entry([RT, PIXEL], [0x4, 0x80], false);
        let ops = [
            Op::Draw,
            Op::Dispatch(7),
            Op::Neutral,
            Op::Dispatch(7),
            compute_barrier(),
            Op::Dispatch(8),
            Op::GraphicsState,
            Op::Draw,
            Op::Barrier(unrelated),
            Op::Draw,
            Op::Draw,
            Op::Barrier(waits),
            Op::Draw,
            Op::End,
        ];
        let (steps, ended) = run(&ops, true);
        assert_eq!(cuts(&steps), [Cut::OpenSpan, Cut::CloseSpan, Cut::Join]);
        assert!(steps.iter().all(|s| s.apply));
        assert_eq!(ended.len(), 1);
        let (span, why) = ended[0];
        assert_eq!((span.key, span.dispatches, span.draws, why), (7, 3, 3, Ended::Barrier));
    }

    #[test]
    fn never_a_draw_or_graphics_state_inside_a_span() {
        for leave in [Op::Draw, Op::GraphicsState] {
            let mut s = Splitter::default();
            let none = |_: Span, _: Ended| {};
            let open = s.step(Op::Dispatch(1), true, |_| true, none);
            assert_eq!(cuts(&open.iter().collect::<Vec<_>>()), [Cut::OpenSpan]);
            assert!(s.in_span());
            let out = s.step(leave, true, |_| true, none);
            assert_eq!(cuts(&out.iter().collect::<Vec<_>>()), [Cut::CloseSpan]);
            assert!(!s.in_span(), "{leave:?} is recorded in a direct list");
        }
    }

    #[test]
    fn a_barrier_not_legal_on_a_compute_list_never_stays_in_a_span() {
        // RENDER_TARGET / DEPTH_STENCIL_WRITE / PIXEL_SHADER_RESOURCE-style
        // entries (`crate::barriers` marks them not compute_ok).
        for sync in [[RT, PIXEL], [DEPTH, DEPTH], [PIXEL, PIXEL], [SYNC_COMPUTE_SHADING, PIXEL]] {
            let mut c = BarrierClass::empty();
            c.entry(sync, [0x80, 0x80], false);
            let mut s = Splitter::default();
            s.step(Op::Dispatch(1), true, |_| true, |_, _| {});
            let out: Vec<_> = s.step(Op::Barrier(c), true, |_| true, |_, _| {}).iter().collect();
            assert!(!s.in_span());
            let expect = if c.waits_span { Cut::CloseAndJoin } else { Cut::CloseSpan };
            assert_eq!(cuts(&out), [expect], "{sync:?}");
        }
    }

    #[test]
    fn a_span_whose_barrier_orders_graphics_is_joined_at_its_end() {
        let mut to_pixel = BarrierClass::empty();
        to_pixel.entry([SYNC_COMPUTE_SHADING, PIXEL | SYNC_COMPUTE_SHADING], [0x10, 0x80], true);
        assert!(to_pixel.compute_ok && to_pixel.orders_beyond_compute);
        let (steps, ended) = run(&[Op::Dispatch(1), Op::Barrier(to_pixel), Op::Dispatch(1), Op::Draw, Op::End], true);
        assert_eq!(cuts(&steps), [Cut::OpenSpan, Cut::CloseAndJoin]);
        assert_eq!(ended[0].1, Ended::OwnBarrier);
        assert_eq!(ended[0].0.draws, 0);
    }

    const EVERY_OTHER: [Other; OTHERS] = [
        Other::Copy,
        Other::Clear,
        Other::Query,
        Other::Sync,
        Other::Indirect,
        Other::LegacyBarrier,
        Other::Foreign,
    ];

    #[test]
    fn every_other_command_joins() {
        for o in EVERY_OTHER {
            let (steps, ended) = run(&[Op::Dispatch(1), Op::Other(o), Op::Draw, Op::End], true);
            assert_eq!(cuts(&steps), [Cut::OpenSpan, Cut::CloseAndJoin]);
            assert_eq!(ended[0].1, Ended::Other(o));
            let (steps, ended) = run(&[Op::Dispatch(1), Op::Draw, Op::Other(o), Op::Draw, Op::End], true);
            assert_eq!(cuts(&steps), [Cut::OpenSpan, Cut::CloseSpan, Cut::Join]);
            assert_eq!(ended[0].1, Ended::Other(o));
        }
    }

    #[test]
    fn the_census_counts_each_join_in_its_own_slot() {
        let all: Vec<Ended> = [Ended::OwnBarrier, Ended::Barrier, Ended::Dispatch, Ended::End]
            .into_iter()
            .chain(EVERY_OTHER.map(Ended::Other))
            .collect();
        let mut slots: Vec<usize> = all.iter().map(|e| e.index()).collect();
        slots.sort_unstable();
        assert_eq!(slots, (0..ENDED).collect::<Vec<_>>());
    }

    #[test]
    fn indirect_draws_are_draws_and_indirect_dispatches_join() {
        assert_eq!(indirect_op(Some(0)), Op::Draw);
        assert_eq!(indirect_op(Some(1)), Op::Draw);
        assert_eq!(indirect_op(Some(10)), Op::Draw);
        for kind in [Some(2), Some(105), Some(3), Some(5), Some(9), None] {
            assert_eq!(indirect_op(kind), Op::Other(Other::Indirect), "{kind:?}");
        }
    }

    /// The title's draws after a run of dispatches are indirect: they run
    /// beside the span, and its key qualifies to be moved next time.
    #[test]
    fn a_span_beside_indirect_draws_qualifies() {
        let mut ops = vec![Op::Dispatch(5), Op::Dispatch(5), Op::Neutral];
        ops.extend(std::iter::repeat_n(indirect_op(Some(10)), 16));
        ops.push(Op::End);
        let (steps, ended) = run(&ops, true);
        assert_eq!(cuts(&steps), [Cut::OpenSpan, Cut::CloseSpan, Cut::Join]);
        let (span, why) = ended[0];
        assert_eq!((span.key, span.dispatches, span.draws, why), (5, 2, 16, Ended::End));
        assert!(qualifies(span.dispatches, span.draws, 2, 16));
        // Before: each indirect draw joined the span, which never qualified.
        let mut ops = vec![Op::Dispatch(5), Op::Dispatch(5)];
        ops.extend(std::iter::repeat_n(Op::Other(Other::Indirect), 16));
        ops.push(Op::End);
        let (_, ended) = run(&ops, true);
        assert_eq!((ended[0].0.draws, ended[0].1), (0, Ended::Other(Other::Indirect)));
    }

    #[test]
    fn the_list_end_joins_a_span_and_its_unjoined_run() {
        let (steps, ended) = run(&[Op::Dispatch(1), Op::End], true);
        assert_eq!(cuts(&steps), [Cut::OpenSpan, Cut::CloseAndJoin]);
        assert_eq!(ended[0].1, Ended::End);
        let (steps, ended) = run(&[Op::Dispatch(1), Op::Draw, Op::End], true);
        assert_eq!(cuts(&steps), [Cut::OpenSpan, Cut::CloseSpan, Cut::Join]);
        assert_eq!(ended[0].1, Ended::End);
    }

    #[test]
    fn a_dispatch_after_an_unjoined_run_joins_then_opens_the_next_span() {
        let (steps, ended) = run(&[Op::Dispatch(1), Op::Draw, Op::Dispatch(2), Op::End], true);
        assert_eq!(cuts(&steps), [Cut::OpenSpan, Cut::CloseSpan, Cut::Join, Cut::OpenSpan, Cut::CloseAndJoin]);
        assert_eq!(ended.iter().map(|e| (e.0.key, e.1)).collect::<Vec<_>>(), [(1, Ended::Dispatch), (2, Ended::End)]);
    }

    #[test]
    fn no_span_opens_while_a_query_is_open() {
        let mut s = Splitter::default();
        let out = s.step(Op::Dispatch(1), false, |_| true, |_, _| {});
        assert_eq!(out, Steps::default());
        assert!(!s.unjoined());
    }

    #[test]
    fn measured_spans_carry_apply_false_through_every_cut() {
        let (steps, ended) = run(&[Op::Dispatch(1), Op::Draw, Op::Draw, Op::End], false);
        assert_eq!(cuts(&steps), [Cut::OpenSpan, Cut::CloseSpan, Cut::Join]);
        assert!(steps.iter().all(|s| !s.apply));
        assert_eq!((ended[0].0.draws, ended[0].0.apply), (2, false));
    }

    /// Every sequence of commands keeps the invariants: a span holds only
    /// what a compute list may hold, nothing that waits for a span runs
    /// before its join, and the list ends joined.
    #[test]
    fn exhaustive_short_sequences_keep_the_invariants() {
        let mut waits = BarrierClass::empty();
        waits.entry([SYNC_COMPUTE_SHADING, PIXEL], [0x10, 0x80], false);
        let mut quiet = BarrierClass::empty();
        quiet.entry([RT, PIXEL], [0x4, 0x80], false);
        let mut own = BarrierClass::empty();
        own.entry([SYNC_COMPUTE_SHADING, PIXEL], [0x10, 0x80], true);
        let alphabet = [
            Op::Neutral,
            Op::GraphicsState,
            Op::Dispatch(1),
            Op::Draw,
            compute_barrier(),
            Op::Barrier(waits),
            Op::Barrier(quiet),
            Op::Barrier(own),
            Op::Other(Other::Copy),
        ];
        let n = alphabet.len();
        let len = 6;
        for mut code in 0..n.pow(len) {
            let mut ops = Vec::new();
            for _ in 0..len {
                ops.push(alphabet[code % n]);
                code /= n;
            }
            ops.push(Op::End);
            let mut s = Splitter::default();
            // Where each command is recorded: 0 direct joined, 1 span, 2 direct beside a span.
            let mut must_join_pending = false;
            for &op in &ops {
                let steps: Vec<Step> = s.step(op, true, |_| true, |_, _| {}).iter().collect();
                for st in &steps {
                    if st.cut == Cut::CloseAndJoin || st.cut == Cut::Join {
                        must_join_pending = false;
                    }
                }
                if s.in_span() {
                    assert!(
                        matches!(op, Op::Neutral | Op::Dispatch(_)) || matches!(op, Op::Barrier(c) if c.compute_ok),
                        "{op:?} recorded in a span ({ops:?})"
                    );
                    if let Op::Barrier(c) = op
                        && c.orders_beyond_compute
                    {
                        must_join_pending = true;
                    }
                } else if s.unjoined() {
                    assert!(!must_join_pending, "{op:?} beside a span whose barrier orders it ({ops:?})");
                    match op {
                        Op::Barrier(c) => assert!(!c.waits_span, "{op:?} beside the span it waits for ({ops:?})"),
                        Op::Draw | Op::GraphicsState | Op::Neutral => {}
                        _ => panic!("{op:?} recorded beside a span ({ops:?})"),
                    }
                }
            }
            assert!(!s.unjoined(), "{ops:?} ends unjoined");
        }
    }
}
