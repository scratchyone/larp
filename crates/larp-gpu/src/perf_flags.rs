//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(larp_core::switch::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_OPT_COPY_BATCH=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

/// The copy queue's batch of a submission (fed heap, taken buffers and
/// buffer objects, pieces) planned, recorded and sent by the copy sender
/// thread (`crate::host`'s `copy_async`), not the submitting thread.
/// On by default (Rachel, 2026-12-10, after the visual smoke A/B);
/// `LARP_OPT_ASYNC_COPY=0` sends the batch from the submitting thread.
#[inline]
pub(crate) fn opt_async_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_copy_batch()
        && *ON.get_or_init(|| {
            let on = async_copy_said(larp_core::switch::var_os("LARP_OPT_ASYNC_COPY").as_deref());
            tracing::info!(on, "perf: copy-queue batch sent from its own thread (LARP_OPT_ASYNC_COPY)");
            on
        })
}

/// `LARP_OPT_ASYNC_COPY`'s value read with the shared switch words
/// (`larp_core::switch`): unset or empty on, `0`/`off`/`false`/`no` off.
fn async_copy_said(value: Option<&std::ffi::OsStr>) -> bool {
    larp_core::switch::value_flag("LARP_OPT_ASYNC_COPY", value, true)
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

/// Whether to install the title's native fence wait detour on supported builds.
pub fn opt_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_FENCE_WAIT", "title fence wait")
}

#[inline]
pub(crate) fn opt_skip_untouched_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_SKIP_UNTOUCHED_LISTS",
        "skip submitting untouched title command lists",
    )
}

#[inline]
pub(crate) fn async_compute() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_ASYNC_COMPUTE",
        "native D3D12_COMMAND_LIST_TYPE_COMPUTE async compute queue",
    )
}

#[inline]
pub(crate) fn copy_queue_mips() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_COPY_QUEUE_MIPS",
        "copy-queue streamed mip texture uploads",
    )
}

#[inline]
pub(crate) fn vrs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_VRS",
        "hardware Tier 2 Variable Rate Shading (VRS)",
    )
}

#[inline]
pub(crate) fn opt_spin_park() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_SPIN_PARK",
        "park sustained Sleep(0) fence-poll loops after 32 yields",
    )
}

pub(crate) const DEFAULT_LATE_MOST: usize = 640;

pub(crate) fn parse_late_most(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(DEFAULT_LATE_MOST, |n| n.clamp(32, 4096))
}

#[inline]
pub(crate) fn late_most() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = parse_late_most(larp_core::switch::var("LARP_LATE_MOST").ok().as_deref());
        tracing::info!(cap, "perf: in-flight host list cap (LARP_LATE_MOST)");
        cap
    })
}

#[inline]
pub(crate) fn opt_coalesce_submit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_COALESCE_SUBMIT",
        "coalesce consecutive ready held queue submissions",
    )
}

#[inline]
pub(crate) fn opt_coalesce_exec() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_COALESCE_EXEC",
        "coalesce pre-submission graphics lists into ExecuteCommandLists",
    )
}

#[inline]
pub(crate) fn opt_barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_BARRIERS",
        "barrier subsumption, back-to-back elision, and targeted UAV barriers",
    )
}

#[inline]
pub(crate) fn opt_state_elision() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_STATE_ELISION",
        "redundant state elision (RTV/IA/VRS) and minimal-delta root constants",
    )
}

#[inline]
pub(crate) fn env_bool_default_off(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on_default_off(larp_core::switch::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether an opt-in (default-OFF) flag is turned on (`1` / `on` / `true`,
/// trimmed). Unset, empty, `0`, or `off` keep it disabled.
fn flag_on_default_off(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true"))
}

#[inline]
pub(crate) fn opt_draw_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool_default_off(
        &ON,
        "LARP_OPT_DRAW_BATCH",
        "coalesce consecutive same-PSO DispatchMesh/Dispatch/DrawInstanced/DrawIndexedInstanced via ExecuteIndirect, opt-in",
    )
}

/// With [`opt_draw_batch`] on: whether title `DrawInstanced` /
/// `DrawIndexedInstanced` calls join batches too (default on;
/// `LARP_OPT_DRAW_BATCH_DRAWS=0` keeps batching to mesh dispatches and
/// dispatches, for an A/B of the draw kinds alone).
#[inline]
pub(crate) fn opt_draw_batch_draws() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_draw_batch() && env_bool(&ON, "LARP_OPT_DRAW_BATCH_DRAWS", "draw batching covers DrawInstanced/DrawIndexedInstanced")
}

/// `LARP_MESH_AS_VS=1`: a mesh pipeline whose mesh program splits into a
/// vertex program and an index program (`larp_shader::emit::translate_mesh_split`)
/// draws its mesh dispatches as an index dispatch and an indexed draw
/// (`crate::meshsplit`).
#[inline]
pub(crate) fn mesh_as_vs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_in(&ON, "LARP_MESH_AS_VS", "mesh dispatches drawn as vertex-split indexed draws")
}

/// `LARP_MESH_NULL_PS=1` (diagnostic, never for play): mesh pipelines, and
/// their vertex-split twins, are made without their pixel stage and with
/// every target's writes off, so a capture times the geometry stage and the
/// rasterizer alone.
#[inline]
pub(crate) fn mesh_null_ps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_in(&ON, "LARP_MESH_NULL_PS", "DIAGNOSTIC: mesh pipelines without their pixel stage")
}

#[inline]
fn opt_in(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = larp_core::switch::on(var);
        tracing::info!(on, "perf: {label} ({var}, opt-in)");
        on
    })
}

/// `LARP_OPT_SPLIT_BLOCKED=1`: a submission sent ahead whose preparation
/// must wait for flights in the air to land (it reads on the CPU what they
/// write) first sends its lists ahead of the first one that waits, so the
/// card runs them during the wait instead of standing idle.
#[inline]
pub(crate) fn opt_split_blocked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_in(&ON, "LARP_OPT_SPLIT_BLOCKED", "send a blocked submission's unblocked lists ahead of its wait")
}

/// `LARP_OPT_SPLIT_IDLE=1`: a submission sent ahead that finds its host
/// queue drained (the card has run everything of ours sent to it) sends
/// its first lists, about a third of its preparing, at once, so the card
/// runs them while the layer prepares the rest instead of standing idle
/// through the whole preparing.
#[inline]
pub(crate) fn opt_split_idle() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_in(&ON, "LARP_OPT_SPLIT_IDLE", "send a submission's first lists ahead while its queue is drained")
}

/// `LARP_OPT_MERGE_GROUPS=1`: a submission's lists go to the card in one
/// `ExecuteCommandLists` and one fence signal, instead of a call and a
/// signal behind every list that ends at a bottom-of-pipe write, while the
/// other host queue has nothing in the air (the marks between groups only
/// let that queue start earlier).
#[inline]
pub(crate) fn opt_merge_groups() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_in(&ON, "LARP_OPT_MERGE_GROUPS", "one ExecuteCommandLists per submission while the other queue is idle")
}

#[cfg(test)]
mod tests {
    use super::{flag_on, flag_on_default_off};
    use std::ffi::OsStr;

    /// `LARP_OPT_ASYNC_COPY` is on by default and reads the shared switch
    /// words: `off`/`false`/`no`/`0` off, `true`/`yes`/`on`/`1` on.
    #[test]
    fn async_copy_reads_the_shared_switch_words() {
        for off in ["0", "off", "OFF", "false", "no", " 0 "] {
            assert!(!super::async_copy_said(Some(OsStr::new(off))), "{off:?} should read off");
        }
        for on in ["1", "on", "true", "TRUE", "yes", " 1 ", ""] {
            assert!(super::async_copy_said(Some(OsStr::new(on))), "{on:?} should read on");
        }
        assert!(super::async_copy_said(None), "unset is on (the default)");
    }

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(
                !flag_on(Some(OsStr::new(v))),
                "{v:?} should turn the flag off"
            );
        }
    }

    #[test]
    fn default_off_flag_requires_explicit_enable() {
        assert!(!flag_on_default_off(None));
        for v in ["", "0", "off", "OFF", "false", " 0 "] {
            assert!(!flag_on_default_off(Some(OsStr::new(v))));
        }
        for v in ["1", " 1 ", "on", "ON", "true", "TRUE"] {
            assert!(flag_on_default_off(Some(OsStr::new(v))));
        }
    }
}
