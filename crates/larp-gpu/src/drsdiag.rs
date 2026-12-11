//! `LARP_DRS_DIAG=<scale>`: a diagnostic of a per-frame render size below
//! the one the title's frame reset made its targets at (HOME-3110). The
//! title has no dynamic resolution of its own: its render size (two
//! globals) is written only by its frame reset, which then makes the
//! render-size targets and sets the render phases' viewports from it. Here,
//! on the render thread as it begins a frame, the two globals are written
//! down to `scale` of the reset's size (on the title's 16-pixel grid) and
//! the title's own refresh of the phases' viewports (the reset's callback
//! body, which reads the globals) is called again, so that the frame draws
//! into the top-left part of the full-size targets; DLSS is evaluated on
//! that part ([`current`]). The size alternates between full and scaled
//! every period, so one boot shows both, with a picture and a GPU profile
//! armed once on each side and one line per side of the card's busy time.
//!
//! Off by default; only where `apps/larp` has the title's addresses
//! ([`install`]). Nothing of this is a fix: it answers whether the title's
//! passes follow the globals frame by frame.

use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The title's side: where its render size lives and its viewports' refresh.
#[derive(Clone, Copy)]
pub struct Title {
    /// Address of the render width (`u32`); the height is the next `u32`.
    pub size: usize,
    /// The refresh of every render phase's viewport from the globals
    /// (takes nothing, returns nothing).
    pub refresh: extern "system" fn(),
}

struct Config {
    title: Title,
    scale: f64,
    after: Duration,
    period: Duration,
}

static CONFIG: OnceLock<Config> = OnceLock::new();

/// The render size the frame was set to below its targets' (`w << 32 |
/// h`), 0 while full: what DLSS evaluates instead of the texture's size.
static CURRENT: AtomicU64 = AtomicU64::new(0);

/// Grid of the title's render sizes (`dlss::GRID`).
const GRID: u32 = 16;

/// The scale asked for in `LARP_DRS_DIAG`, if it is one in (0.25, 1).
pub fn asked() -> Option<f64> {
    let v = larp_core::switch::var("LARP_DRS_DIAG").ok()?;
    let s: f64 = v.trim().parse().ok()?;
    (s.is_finite() && (0.25..1.0).contains(&s)).then_some(s)
}

fn seconds(name: &str, default: f64) -> Duration {
    let s = larp_core::switch::var(name).ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|s| s.is_finite() && *s > 0.0);
    Duration::from_secs_f64(s.unwrap_or(default))
}

/// Takes the title's addresses when `LARP_DRS_DIAG` asks for a scale; true
/// if the diagnostic runs.
pub fn install(title: Title) -> bool {
    let Some(scale) = asked() else { return false };
    let after = seconds("LARP_DRS_DIAG_AFTER", 30.0);
    let period = seconds("LARP_DRS_DIAG_PERIOD", 5.0);
    let ok = CONFIG.set(Config { title, scale, after, period }).is_ok();
    if ok {
        tracing::info!(
            scale,
            after_s = after.as_secs_f64(),
            period_s = period.as_secs_f64(),
            "drs diag: on; full and scaled render size alternate once the world is upscaled"
        );
    }
    ok
}

/// The scaled render size DLSS evaluates this frame, if any.
pub(crate) fn current() -> Option<[u32; 2]> {
    match CURRENT.load(Relaxed) {
        0 => None,
        v => Some([(v >> 32) as u32, v as u32]),
    }
}

fn scaled(full: [u32; 2], scale: f64) -> [u32; 2] {
    full.map(|n| {
        let lines = (f64::from(n) * scale / f64::from(GRID) + 0.5).floor() as u32;
        (lines.max(1) * GRID).min(n)
    })
}

/// One side's measures since it began.
struct Side {
    scaled: bool,
    size: [u32; 2],
    at: Instant,
    idle_us: u64,
    upscaled: u64,
    frames: u64,
}

struct State {
    /// When the side alternation starts (after the first upscaled frame).
    start: Option<Instant>,
    /// The reset's size, as read from the globals when they are not ours.
    full: [u32; 2],
    /// What was last written to the globals.
    written: [u32; 2],
    side: Option<Side>,
    /// Picture and profile armed on the full and on the scaled side.
    armed: [bool; 2],
    resets: u64,
}

static STATE: Mutex<State> = Mutex::new(State {
    start: None,
    full: [0; 2],
    written: [0; 2],
    side: None,
    armed: [false; 2],
    resets: 0,
});

fn read(size: usize) -> [u32; 2] {
    // SAFETY: the title's two render-size globals in its mapped image
    // (`install`), plain `u32`s its frame reset writes.
    unsafe { [(size as *const u32).read_volatile(), ((size + 4) as *const u32).read_volatile()] }
}

fn write(size: usize, v: [u32; 2]) {
    // SAFETY: as `read`; written on the render thread between frames.
    unsafe {
        (size as *mut u32).write_volatile(v[0]);
        ((size + 4) as *mut u32).write_volatile(v[1]);
    }
}

fn close(side: &Side) {
    let (idle_us, upscaled) = crate::autoq::totals();
    let wall_us = side.at.elapsed().as_micros() as u64;
    let idle = idle_us.saturating_sub(side.idle_us).min(wall_us);
    let frames = upscaled.saturating_sub(side.upscaled).max(1);
    tracing::info!(
        side = if side.scaled { "scaled" } else { "full" },
        size = format_args!("{}x{}", side.size[0], side.size[1]),
        seconds = wall_us as f64 / 1e6,
        frames_begun = side.frames,
        frames_upscaled = frames,
        frame_ms = wall_us as f64 / 1000.0 / frames as f64,
        card_busy_ms = (wall_us - idle) as f64 / 1000.0 / frames as f64,
        card_clock_watched = crate::host::card_clock_watched(),
        "drs diag: side measured"
    );
}

/// The render thread begins a frame (`apps/larp`'s detour of its token
/// post, after `dlss::render_frame_begins`).
pub fn frame_begins() {
    let Some(cfg) = CONFIG.get() else { return };
    let now = Instant::now();
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let st = &mut *st;
    let start = match st.start {
        Some(s) => s,
        None => {
            if crate::autoq::totals().1 == 0 {
                return;
            }
            let s = now + cfg.after;
            st.start = Some(s);
            tracing::info!(after_s = cfg.after.as_secs_f64(), "drs diag: the world is upscaled; sides alternate after");
            s
        }
    };
    if now < start {
        return;
    }
    let globals = read(cfg.title.size);
    let resets = crate::dlss::frame_resets();
    let mut retake = false;
    if globals != st.written || resets != st.resets {
        if globals != st.full {
            tracing::info!(
                was = format_args!("{}x{}", st.full[0], st.full[1]),
                now = format_args!("{}x{}", globals[0], globals[1]),
                resets,
                "drs diag: the title set its render size (a frame reset); taken as full"
            );
        }
        st.full = globals;
        st.written = globals;
        st.resets = resets;
        retake = true;
    }
    if st.full[0] == 0 || st.full[1] == 0 {
        return;
    }
    let n = (now - start).as_nanos() / cfg.period.as_nanos().max(1);
    let is_scaled = n % 2 == 1;
    let want = if is_scaled { scaled(st.full, cfg.scale) } else { st.full };
    let changed = retake || st.side.as_ref().is_none_or(|s| s.scaled != is_scaled || s.size != want);
    if changed {
        if let Some(side) = st.side.take() {
            close(&side);
        }
        if globals != want {
            write(cfg.title.size, want);
        }
        (cfg.title.refresh)();
        st.written = want;
        CURRENT.store(if is_scaled { (u64::from(want[0]) << 32) | u64::from(want[1]) } else { 0 }, Relaxed);
        tracing::info!(
            side = if is_scaled { "scaled" } else { "full" },
            written = format_args!("{}x{}", want[0], want[1]),
            full = format_args!("{}x{}", st.full[0], st.full[1]),
            "drs diag: render size written, viewports refreshed"
        );
        let (idle_us, upscaled) = crate::autoq::totals();
        st.side = Some(Side { scaled: is_scaled, size: want, at: now, idle_us, upscaled, frames: 0 });
    }
    let side = st.side.as_mut().expect("set above");
    side.frames += 1;
    let i = usize::from(is_scaled);
    if !st.armed[i] && now.duration_since(side.at) >= cfg.period / 2 {
        st.armed[i] = true;
        crate::capture::picture();
        crate::gpuprof::arm();
        tracing::info!(side = if is_scaled { "scaled" } else { "full" }, "drs diag: picture and GPU profile armed");
    }
}

#[cfg(test)]
mod tests {
    use super::scaled;

    #[test]
    fn scaled_snaps_to_the_grid_and_stays_within_full() {
        assert_eq!(scaled([1920, 1088], 0.75), [1440, 816]);
        assert_eq!(scaled([2560, 1440], 0.5), [1280, 720]);
        assert_eq!(scaled([16, 16], 0.3), [16, 16]);
    }
}
