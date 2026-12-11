//! Reloading the shader replacements (`crate::shader_replace`) without
//! starting the game again: a key (`larp_hle`'s input, Ctrl+F9 by default),
//! the F10 menu's row, or, while watching is on, a change of the folder's
//! files. The work is done on a thread of its own
//! (`crate::pipeline::hotreload`); what it did is said in a line at the top
//! of the picture for a few seconds, and in the log.
//!
//! Watching (`LARP_SHADER_REPLACE_WATCH=1`, or the menu's row) looks at the
//! folder's files (names, sizes, times of change) once a second on that
//! thread, and reloads when they changed and stayed the same for a second
//! (a file still being written is not read half-done). Off, nothing runs:
//! the thread sleeps until asked, and a present reads one flag.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How often watching looks at the folder.
const TICK: Duration = Duration::from_secs(1);
/// How long the line shows; one with errors longer.
const TOAST: Duration = Duration::from_secs(3);
const TOAST_ERRORS: Duration = Duration::from_secs(6);
/// How long a line waits for the top of the picture to be free.
const TOAST_WAIT: Duration = Duration::from_secs(5);
/// The longest line shown.
const TOAST_CHARS: usize = 110;

/// What the thread is asked: a reload, a change of watching.
struct Asked {
    reload: bool,
    /// The reload is the hot A/B session's (`crate::hotab`): no line shown.
    quiet: bool,
    watch_changed: bool,
}

static ASKED: (Mutex<Asked>, Condvar) =
    (Mutex::new(Asked { reload: false, quiet: false, watch_changed: false }), Condvar::new());
/// Reloads finished (done or failed), for the hot A/B session.
static RELOADS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHING: AtomicBool = AtomicBool::new(false);
static THREAD: OnceLock<()> = OnceLock::new();

/// The last reload's line, for the menu.
static LAST: Mutex<Option<String>> = Mutex::new(None);

/// A line waiting to be shown, or shown: its text, how long it shows, when
/// it was asked for, and once shown its panel's number and when.
struct Toast {
    text: String,
    lasts: Duration,
    asked: Instant,
    shown: Option<(u64, Instant)>,
}
static TOAST_NOW: Mutex<Option<Toast>> = Mutex::new(None);
/// Something for [`frame`] to do at a present.
static WAKE: AtomicBool = AtomicBool::new(false);

/// At the start of `larp run`: watching on with `LARP_SHADER_REPLACE_WATCH`
/// (`1`, `on`, `true`).
pub fn start() {
    if watch_from(larp_core::switch::var("LARP_SHADER_REPLACE_WATCH").ok().as_deref()) {
        tracing::info!("shader replacements: watching the folder (LARP_SHADER_REPLACE_WATCH)");
        set_watching(true);
    }
}

fn watch_from(value: Option<&str>) -> bool {
    value.map(str::trim).is_some_and(|v| ["1", "on", "true", "yes"].iter().any(|w| v.eq_ignore_ascii_case(w)))
}

/// Asks for a reload (the key, the menu): done on the reload thread, said
/// at the top of the picture.
pub fn request() {
    let (asked, wake) = &ASKED;
    asked.lock().unwrap_or_else(|e| e.into_inner()).reload = true;
    spawn();
    wake.notify_all();
}

/// Asks for a reload without the line at the top of the picture (the hot
/// A/B session, `crate::hotab`): [`reloads_done`] counts it when done.
pub(crate) fn request_quiet() {
    let (asked, wake) = &ASKED;
    {
        let mut a = asked.lock().unwrap_or_else(|e| e.into_inner());
        a.reload = true;
        a.quiet = true;
    }
    spawn();
    wake.notify_all();
}

/// Reloads finished so far (done or failed).
pub(crate) fn reloads_done() -> u64 {
    RELOADS.load(Relaxed)
}

/// Turns watching the folder on or off.
pub fn set_watching(on: bool) {
    if WATCHING.swap(on, Relaxed) == on {
        return;
    }
    let (asked, wake) = &ASKED;
    asked.lock().unwrap_or_else(|e| e.into_inner()).watch_changed = true;
    if on {
        spawn();
    }
    wake.notify_all();
}

/// Whether the folder is watched.
pub fn watching() -> bool {
    WATCHING.load(Relaxed)
}

/// The last reload's line (`None` before the first).
pub fn last() -> Option<String> {
    LAST.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn spawn() {
    THREAD.get_or_init(|| {
        if let Err(e) = std::thread::Builder::new().name("larp-shader-reload".to_owned()).spawn(run) {
            tracing::warn!(error = %e, "shader replacements: no reload thread");
        }
    });
}

/// The reload thread.
fn run() {
    let (asked, wake) = &ASKED;
    // The folder as last reloaded or first watched, and as seen last tick.
    let mut base: Option<u64> = None;
    let mut seen: Option<u64> = None;
    loop {
        let (reload, quiet, watch_changed) = {
            let mut a = asked.lock().unwrap_or_else(|e| e.into_inner());
            if !a.reload && !a.watch_changed {
                a = if WATCHING.load(Relaxed) {
                    wake.wait_timeout(a, TICK).unwrap_or_else(|e| e.into_inner()).0
                } else {
                    wake.wait(a).unwrap_or_else(|e| e.into_inner())
                };
            }
            (std::mem::take(&mut a.reload), std::mem::take(&mut a.quiet), std::mem::take(&mut a.watch_changed))
        };
        if reload {
            reload_now(if quiet { "hot A/B" } else { "key or menu" }, quiet);
            base = crate::shader_replace::stamp();
            seen = base;
            continue;
        }
        if watch_changed {
            base = crate::shader_replace::stamp();
            seen = base;
            continue;
        }
        if !WATCHING.load(Relaxed) {
            continue;
        }
        let now = crate::shader_replace::stamp();
        match watch_step(base, seen, now) {
            Watch::Reload => {
                reload_now("the folder changed", false);
                base = crate::shader_replace::stamp();
                seen = base;
            }
            Watch::Wait => seen = now,
            Watch::Same => {}
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Watch {
    /// As at the last reload.
    Same,
    /// Changed since the last tick: waits for it to settle.
    Wait,
    /// Changed, and the same as the last tick.
    Reload,
}

/// What a tick of watching does, given the folder's stamp at the last reload
/// (`base`), at the last tick (`seen`) and now.
fn watch_step(base: Option<u64>, seen: Option<u64>, now: Option<u64>) -> Watch {
    if now == base {
        Watch::Same
    } else if now == seen {
        Watch::Reload
    } else {
        Watch::Wait
    }
}

fn reload_now(why: &str, quiet: bool) {
    let began = Instant::now();
    let result = crate::pipeline::hotreload::reload();
    let ms = began.elapsed().as_millis();
    let (line, errors) = match &result {
        Ok(out) => {
            for e in &out.errors {
                tracing::warn!("shader replacements reload: {e}");
            }
            tracing::info!(
                why,
                added = out.added,
                modified = out.modified,
                removed = out.removed,
                pipelines = out.pipelines,
                kept = out.kept,
                errors = out.errors.len(),
                ms,
                "shader replacements: reloaded"
            );
            (line(out), !out.errors.is_empty())
        }
        Err(e) => {
            tracing::warn!(why, error = %e, "shader replacements: reload failed");
            (format!("shader-replace: reload failed: {e}"), true)
        }
    };
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(line.clone());
    RELOADS.fetch_add(1, Relaxed);
    if !quiet {
        toast(line, errors);
    }
}

/// The line for a reload's outcome.
fn line(out: &crate::pipeline::hotreload::Outcome) -> String {
    let plural = |n: usize, one: &str, many: &str| format!("{n} {}", if n == 1 { one } else { many });
    let mut parts = Vec::new();
    if out.shaders() > 0 || out.errors.is_empty() {
        parts.push(format!(
            "reloaded {} ({})",
            plural(out.shaders(), "shader", "shaders"),
            plural(out.pipelines, "PSO", "PSOs")
        ));
    }
    if let Some(first) = out.errors.first() {
        let more = if out.errors.len() > 1 { format!(" (+{} more, see log)", out.errors.len() - 1) } else { String::new() };
        parts.push(format!("{}{more}", first));
    }
    let text = format!("shader-replace: {}", parts.join("; "));
    if text.chars().count() > TOAST_CHARS {
        let cut: String = text.chars().take(TOAST_CHARS - 1).collect();
        format!("{cut}…")
    } else {
        text
    }
}

fn toast(text: String, errors: bool) {
    let mut t = TOAST_NOW.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(Toast { shown: Some((number, _)), .. }) = t.take() {
        crate::overlay::hide_top_if(number);
    }
    *t = Some(Toast { text, lasts: if errors { TOAST_ERRORS } else { TOAST }, asked: Instant::now(), shown: None });
    WAKE.store(true, Relaxed);
}

/// At each present: shows the waiting line, takes it away when its time is up.
#[inline(always)]
pub(crate) fn frame() {
    if WAKE.load(Relaxed) {
        turn();
    }
}

fn turn() {
    let mut slot = TOAST_NOW.lock().unwrap_or_else(|e| e.into_inner());
    let Some(t) = slot.as_mut() else {
        WAKE.store(false, Relaxed);
        return;
    };
    match t.shown {
        None => {
            if let Some(number) = crate::overlay::toast_at_top(&t.text) {
                t.shown = Some((number, Instant::now()));
            } else if t.asked.elapsed() >= TOAST_WAIT {
                *slot = None;
                WAKE.store(false, Relaxed);
            }
        }
        Some((number, at)) if at.elapsed() >= t.lasts => {
            crate::overlay::hide_top_if(number);
            *slot = None;
            WAKE.store(false, Relaxed);
        }
        Some(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::{Watch, watch_from, watch_step};
    use crate::pipeline::hotreload::Outcome;

    #[test]
    fn watching_reloads_only_once_the_folder_settles() {
        // Nothing changed since the last reload.
        assert_eq!(watch_step(Some(1), Some(1), Some(1)), Watch::Same);
        // A change seen for the first time waits a tick (a file being written).
        assert_eq!(watch_step(Some(1), Some(1), Some(2)), Watch::Wait);
        // Still changing.
        assert_eq!(watch_step(Some(1), Some(2), Some(3)), Watch::Wait);
        // Settled: reload.
        assert_eq!(watch_step(Some(1), Some(3), Some(3)), Watch::Reload);
        // Changed and changed back before it settled: nothing to do.
        assert_eq!(watch_step(Some(1), Some(2), Some(1)), Watch::Same);
        // The folder went away: once settled, the reload says why it cannot read it.
        assert_eq!(watch_step(Some(1), Some(1), None), Watch::Wait);
        assert_eq!(watch_step(Some(1), None, None), Watch::Reload);
    }

    #[test]
    fn watching_is_off_unless_asked() {
        assert!(!watch_from(None));
        assert!(!watch_from(Some("")));
        assert!(!watch_from(Some("0")));
        assert!(!watch_from(Some("off")));
        for on in ["1", "on", "ON", " true ", "yes"] {
            assert!(watch_from(Some(on)), "{on}");
        }
    }

    #[test]
    fn the_line_says_shaders_pipelines_and_the_first_error() {
        let out = Outcome { modified: 2, added: 1, pipelines: 7, ..Outcome::default() };
        assert_eq!(super::line(&out), "shader-replace: reloaded 3 shaders (7 PSOs)");
        let one = Outcome { removed: 1, pipelines: 1, ..Outcome::default() };
        assert_eq!(super::line(&one), "shader-replace: reloaded 1 shader (1 PSO)");
        assert_eq!(super::line(&Outcome::default()), "shader-replace: reloaded 0 shaders (0 PSOs)");
        let bad = Outcome {
            kept: 1,
            errors: vec!["0123456789abcdef.pixel.dxil: its container does not parse".into(), "b".into()],
            ..Outcome::default()
        };
        assert_eq!(
            super::line(&bad),
            "shader-replace: 0123456789abcdef.pixel.dxil: its container does not parse (+1 more, see log)"
        );
        let long = Outcome { errors: vec!["x".repeat(400)], ..Outcome::default() };
        assert_eq!(super::line(&long).chars().count(), super::TOAST_CHARS);
    }
}
