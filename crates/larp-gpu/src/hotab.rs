//! The present's side of the hot A/B session (`larp_core::hotab`): each
//! presented frame's figures go to the session at the frame boundary, the
//! session's actions (a shader replacement reload, a screenshot) are done
//! here, and each landed list's card time (`crate::cardzones`, with
//! `LARP_CARD_TIMES` on) is given to the segment of the frame it was
//! recorded for. Off (`LARP_HOTAB_DIR` unset), a present and a landing
//! read one flag.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The card idle total at the frame before (`crate::host`'s card clock).
static IDLE_AT: AtomicU64 = AtomicU64::new(0);

/// At each present, after the frame's record (`r`) is made.
pub(crate) fn frame(r: &crate::gpuprof::retro::Record) {
    if !larp_core::hotab::active() {
        return;
    }
    let idle = crate::host::card_idle_total_us();
    let before = IDLE_AT.swap(idle, Relaxed);
    let ms = |us: u32| us as f32 / 1000.0;
    let figures = larp_core::hotab::Figures {
        presented: crate::queue::presented(),
        frame_ms: ms(r.total_us),
        prep_ms: ms(r.prep_us),
        wait_ms: ms(r.wait_us.saturating_add(r.title_wait_us)),
        sleep_ms: ms(r.title_sleep_us),
        idle_ms: if before == 0 { 0.0 } else { idle.saturating_sub(before) as f32 / 1000.0 },
        draws: r.draws,
        dispatches: r.dispatches,
        compiling: crate::pipeline::making().min(u64::from(u32::MAX)) as u32,
    };
    for action in larp_core::hotab::present(figures, crate::shader_reload::reloads_done()) {
        match action {
            larp_core::hotab::Action::Reload => crate::shader_reload::request_quiet(),
            larp_core::hotab::Action::Shot(name) => shot(name),
        }
    }
}

/// A screenshot of the next frame, written on a thread of its own.
fn shot(name: String) {
    let Some(dir) = larp_core::hotab::dir() else {
        return;
    };
    let path = dir.join("shots").join(name);
    let ticket = crate::screenshot::request();
    let spawned = std::thread::Builder::new().name("larp-hotab-shot".into()).spawn(move || {
        match crate::screenshot::wait(ticket, std::time::Duration::from_secs(10)) {
            Ok(shot) => match std::fs::write(&path, &shot.png) {
                Ok(()) => tracing::info!("hotab: screenshot {}", path.display()),
                Err(e) => tracing::warn!("hotab: screenshot {}: {e}", path.display()),
            },
            Err(e) => tracing::warn!("hotab: screenshot {}: {e}", path.display()),
        }
    });
    if let Err(e) = spawned {
        tracing::warn!("hotab: no screenshot thread: {e}");
    }
}

/// Ticks per second of each host queue's timestamps (asked once).
static HZ: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn hz(queue: usize) -> Option<u64> {
    let queue = queue.min(1);
    let held = HZ[queue].load(Relaxed);
    if held != 0 {
        return Some(held);
    }
    let hz = crate::host::host_if_initialized()?.queue_clock(queue)?.1;
    HZ[queue].store(hz, Relaxed);
    (hz != 0).then_some(hz)
}

/// The session frame a list closing now belongs to (one less than it).
#[inline]
pub(crate) fn tag() -> u64 {
    if larp_core::hotab::active() { larp_core::hotab::frame_tag() } else { 0 }
}

/// A landed list on `queue`: its marks' names and timestamps (`t[k]` to
/// `t[k + 1]` is mark `k`'s stretch), closed at session frame `tag`.
pub(crate) fn landed<'a>(queue: usize, tag: u64, names: impl Iterator<Item = &'a str>, t: &[u64]) {
    if !larp_core::hotab::active() {
        return;
    }
    let Some(hz) = hz(queue) else {
        return;
    };
    let ms = |ticks: u64| ticks as f64 * 1e3 / hz as f64;
    let stretches: Vec<(&str, f64)> =
        names.zip(t.windows(2)).map(|(name, w)| (name, ms(w[1].saturating_sub(w[0])))).collect();
    let all = stretches.iter().map(|s| s.1).sum();
    larp_core::hotab::card(tag, queue, all, &stretches);
}
