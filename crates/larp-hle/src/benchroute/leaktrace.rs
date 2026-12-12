//! `LARP_CLOCK_TRACE`: a log-only tracer of who stops the clock and holds
//! the weather in 1.0.2.1 (`larp_game::weather`: what holds there are and
//! who releases them). On by default for 1.0.2.1; `off` hooks nothing for
//! it. It changes nothing in the game: every hook only reads its call's
//! arguments and passes the call on.
//!
//! Traced, at the entry of their handlers: `PAUSE_CLOCK`,
//! `SET_WEATHER_TYPE` (its persisting path), `_SET_WEATHER_TYPE_FROZEN`,
//! `CLEAR_WEATHER_TYPE_PERSIST`, `CLEAR_OVERRIDE_WEATHER` and the
//! time-of-day directive native 0x9E1672BF38BA217A; each line names the
//! calling script (the hash of its name, `GET_HASH_OF_THIS_SCRIPT_NAME`)
//! and thread. Once a frame, from the route's PLAYER_PED_ID hook, the hold
//! globals are read and the threads that set a hold are asked whether they
//! still run (`IS_THREAD_ACTIVE`): a hold that went away with no traced
//! call is named with its setter, an engine-side change (the stop-at
//! latch, a directive's pause) with the last directive, and a thread that
//! ended with its hold still in force is a `LEAK` line, at warn.

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use larp_game::weather::{Caller, ClockWeather, Global, Holds, Kind, Ledger, Line, When, persists};
use larp_loader::callhook::{self, Regs};

use super::benchmark::{CLEAR_WEATHER_TYPE_PERSIST, GET_CLOCK_HOURS, GET_CLOCK_MINUTES};
use super::{
    GET_FRAME_COUNT, GET_ID_OF_THIS_THREAD, Native, NativeContext, PAUSE_CLOCK, SET_WEATHER_TYPE,
    Step, call, flag, int, int_result, read_bytes,
};

const SET_WEATHER_TYPE_FROZEN: Native = Native {
    name: "_SET_WEATHER_TYPE_FROZEN",
    id: 0x247E_EB50_28B5_3208,
    rva: 0x3E9_1FC0,
};
const CLEAR_OVERRIDE_WEATHER: Native = Native {
    name: "CLEAR_OVERRIDE_WEATHER",
    id: 0x9001_C33C_7F5C_670E,
    rva: 0x3E8_30B0,
};
/// `(scene hash, mode)`: sets the calling program's time-of-day directive
/// (title+0x33489D0), which may pause the clock or stop it at a time.
const TOD_DIRECTIVE: Native = Native {
    name: "_0x9E1672BF38BA217A (time-of-day directive)",
    id: 0x9E16_72BF_38BA_217A,
    rva: 0x3E8_2630,
};
const GET_HASH_OF_THIS_SCRIPT_NAME: Native = Native {
    name: "GET_HASH_OF_THIS_SCRIPT_NAME",
    id: 0xA3D9_B69F_43D3_6D80,
    rva: 0x445_E0B0,
};
const IS_THREAD_ACTIVE: Native = Native {
    name: "IS_THREAD_ACTIVE",
    id: 0x2705_9BE8_B916_51C9,
    rva: 0x446_9A40,
};

/// push rsi; push rdi; sub rsp, imm8; cmp dword [rcx+10h], 0; mov rsi, rcx.
const fn wide(frame: u8) -> [u8; 13] {
    [
        0x56, 0x57, 0x48, 0x83, 0xEC, frame, 0x83, 0x79, 0x10, 0x00, 0x48, 0x89, 0xCE,
    ]
}
/// push rsi; sub rsp, 20h; cmp dword [rcx+10h], 0.
const NARROW: [u8; 9] = [0x56, 0x48, 0x83, 0xEC, 0x20, 0x83, 0x79, 0x10, 0x00];
const WIDE_28: [u8; 13] = wide(0x28);
const WIDE_38: [u8; 13] = wide(0x38);

/// What each traced handler means to the tracer.
#[derive(Clone, Copy)]
enum Traced {
    PauseClock,
    SetWeatherType,
    Frozen,
    ClearPersist,
    ClearOverride,
    Directive,
}

/// The traced handlers: the native, its first instructions, what it is.
const HOOKS: [(Native, &[u8], Traced); 6] = [
    (PAUSE_CLOCK, &WIDE_28, Traced::PauseClock),
    (SET_WEATHER_TYPE, &WIDE_38, Traced::SetWeatherType),
    (SET_WEATHER_TYPE_FROZEN, &WIDE_28, Traced::Frozen),
    (CLEAR_WEATHER_TYPE_PERSIST, &NARROW, Traced::ClearPersist),
    (CLEAR_OVERRIDE_WEATHER, &NARROW, Traced::ClearOverride),
    (TOD_DIRECTIVE, &WIDE_28, Traced::Directive),
];

/// The natives the tracer checks at install: the traced ones and those it
/// calls. Ids and offsets from ViceHook's 1.0.2.1 NativeDB; each handler's
/// first instructions were read from the exe.
pub(super) const NATIVES: &[Native] = &[
    PAUSE_CLOCK,
    SET_WEATHER_TYPE,
    SET_WEATHER_TYPE_FROZEN,
    CLEAR_WEATHER_TYPE_PERSIST,
    CLEAR_OVERRIDE_WEATHER,
    TOD_DIRECTIVE,
    GET_HASH_OF_THIS_SCRIPT_NAME,
    IS_THREAD_ACTIVE,
    GET_CLOCK_HOURS,
    GET_CLOCK_MINUTES,
];

/// `LARP_CLOCK_TRACE`: on unless `off` (`0`, `false`, `no`).
pub(super) fn wanted() -> bool {
    !matches!(
        std::env::var("LARP_CLOCK_TRACE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "off" | "0" | "false" | "no"
    )
}

static TABLE: OnceLock<&'static ClockWeather> = OnceLock::new();
static BASE: AtomicUsize = AtomicUsize::new(0);
static ON: AtomicBool = AtomicBool::new(false);
static LEDGER: Mutex<Option<Ledger>> = Mutex::new(None);
static LAST_FRAME: AtomicI64 = AtomicI64::new(-1);
/// A traced hook is under way on some thread (its own native calls pass
/// through untraced).
static IN_HOOK: AtomicBool = AtomicBool::new(false);

/// The hold globals of this build, each checked against the instruction
/// of the title's that addresses it; why not, otherwise.
pub(super) fn table(
    blake3_hex: &str,
    base: usize,
    size: usize,
) -> Result<&'static ClockWeather, String> {
    let table = larp_game::hooks::hooks(blake3_hex)
        .and_then(|h| h.clock_weather.as_ref())
        .ok_or("no table for this game build")?;
    for (name, g) in table.globals() {
        let in_image = |rva: usize, len: usize| rva.checked_add(len).is_some_and(|end| end <= size);
        if !in_image(g.site, g.len) || !in_image(g.rva, 4) {
            return Err(format!("the {name} global is outside the image"));
        }
        let mut code = [0u8; 16];
        let code = &mut code[..g.len];
        if !read_bytes((base + g.site) as u64, code) || !g.matches(code) {
            return Err(format!(
                "the {name} global is not where 1.0.2.1 has it (title+{:#x})",
                g.site
            ));
        }
    }
    Ok(table)
}

/// Places the traced hooks (natives checked by the caller).
///
/// # Safety
/// `base` is the mapped title image, its handlers checked to be these
/// natives', and no title thread runs yet.
pub(super) unsafe fn install(table: &'static ClockWeather, base: usize) {
    if TABLE.set(table).is_err() {
        return;
    }
    BASE.store(base, Relaxed);
    *LEDGER.lock().unwrap_or_else(|e| e.into_inner()) = Some(Ledger::new());
    for (n, prologue, _) in HOOKS {
        // SAFETY: the handler's head, compared by hook_entry; as the caller promises.
        if let Err(e) = unsafe { callhook::hook_entry(base + n.rva, prologue, hook_for(n.rva)) } {
            tracing::warn!("clock trace: off: {} not hooked: {e}", n.name);
            return;
        }
    }
    ON.store(true, Relaxed);
    tracing::info!(
        "clock trace: on (log only): PAUSE_CLOCK, SET_WEATHER_TYPE, _SET_WEATHER_TYPE_FROZEN, CLEAR_WEATHER_TYPE_PERSIST, \
         CLEAR_OVERRIDE_WEATHER and the time-of-day directives are logged with their script; a thread that ends \
         holding the clock or the weather is a LEAK line"
    );
}

pub(super) fn on() -> bool {
    ON.load(Relaxed)
}

fn hook_for(rva: usize) -> callhook::Before {
    match HOOKS.iter().position(|h| h.0.rva == rva) {
        Some(0) => on_pause_clock,
        Some(1) => on_set_weather_type,
        Some(2) => on_frozen,
        Some(3) => on_clear_persist,
        Some(4) => on_clear_override,
        _ => on_directive,
    }
}

unsafe extern "C" fn on_pause_clock(regs: *mut Regs) {
    // SAFETY: the thunk passes the saved registers.
    unsafe { traced(regs, Traced::PauseClock) }
}
unsafe extern "C" fn on_set_weather_type(regs: *mut Regs) {
    // SAFETY: as above.
    unsafe { traced(regs, Traced::SetWeatherType) }
}
unsafe extern "C" fn on_frozen(regs: *mut Regs) {
    // SAFETY: as above.
    unsafe { traced(regs, Traced::Frozen) }
}
unsafe extern "C" fn on_clear_persist(regs: *mut Regs) {
    // SAFETY: as above.
    unsafe { traced(regs, Traced::ClearPersist) }
}
unsafe extern "C" fn on_clear_override(regs: *mut Regs) {
    // SAFETY: as above.
    unsafe { traced(regs, Traced::ClearOverride) }
}
unsafe extern "C" fn on_directive(regs: *mut Regs) {
    // SAFETY: as above.
    unsafe { traced(regs, Traced::Directive) }
}

/// Clears [`IN_HOOK`] on every exit.
struct InHook;

impl Drop for InHook {
    fn drop(&mut self) {
        IN_HOOK.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// A traced handler is about to run: its arguments are read and logged,
/// nothing is changed.
///
/// # Safety
/// `regs` are the saved registers of a call of the handler; rcx is the
/// title's native context.
unsafe fn traced(regs: *mut Regs, what: Traced) {
    if !ON.load(Relaxed) {
        return;
    }
    // SAFETY: as the caller promises.
    let ctx = unsafe { (*regs).rcx } as *const NativeContext;
    // SAFETY: the title's native context, mapped for the call.
    if ctx.is_null() || unsafe { (*ctx).argc } < 0 {
        return;
    }
    if IN_HOOK
        .compare_exchange(false, true, std::sync::atomic::Ordering::Acquire, Relaxed)
        .is_err()
    {
        return;
    }
    let _in = InHook;
    // SAFETY: as above; the cells the handler is about to read.
    let (args, argc) = unsafe { ((*ctx).args, (*ctx).argc.max(0) as usize) };
    let cell = |i: usize| -> u64 {
        if i < argc && !args.is_null() {
            // SAFETY: one of the call's `argc` cells.
            unsafe { args.add(i).read() }
        } else {
            0
        }
    };
    let result =
        std::panic::catch_unwind(|| record(what, cell(0), cell(1), cell(2), cell(3), cell(4)));
    match result {
        Ok(Ok(())) => {}
        Ok(Err(e)) => stop(&e.to_string()),
        Err(_) => stop("a trace panicked"),
    }
}

fn stop(why: &str) {
    if ON.swap(false, Relaxed) {
        tracing::warn!("clock trace: stopped: {why}");
    }
}

fn caller() -> Step<Caller> {
    Ok(Caller {
        thread: int_result(GET_ID_OF_THIS_THREAD)? as i32,
        script: int_result(GET_HASH_OF_THIS_SCRIPT_NAME)? as u32,
    })
}

fn when() -> Step<When> {
    Ok(When {
        frame: int_result(GET_FRAME_COUNT)?,
        clock: (
            int_result(GET_CLOCK_HOURS)? as i32,
            int_result(GET_CLOCK_MINUTES)? as i32,
        ),
    })
}

fn global(g: Global) -> usize {
    BASE.load(Relaxed) + g.rva
}

fn byte(g: Global) -> bool {
    // SAFETY: a byte global of the mapped image, checked at install.
    unsafe { (global(g) as *const u8).read_volatile() != 0 }
}

fn holds() -> Holds {
    let Some(t) = TABLE.get() else {
        return Holds::default();
    };
    Holds {
        clock_paused: byte(t.clock_paused),
        clock_paused_too: byte(t.clock_paused_too),
        clock_stopped_at: byte(t.clock_stop_at) && byte(t.clock_stopped_at),
        // SAFETY: an i32 global of the mapped image, checked at install.
        weather_persist: unsafe { (global(t.weather_persist) as *const i32).read_volatile() } >= 0,
        weather_frozen: byte(t.weather_frozen),
    }
}

fn record(what: Traced, a0: u64, a1: u64, a2: u64, a3: u64, a4: u64) -> Step<()> {
    let before = holds();
    let by = caller()?;
    let at = when()?;
    let truth = |c: u64| c as u32 != 0;
    let line = {
        let mut ledger = LEDGER.lock().unwrap_or_else(|e| e.into_inner());
        let Some(l) = ledger.as_mut() else {
            return Ok(());
        };
        match what {
            Traced::PauseClock => l.call(Kind::ClockPause, truth(a0), by, before, at),
            Traced::SetWeatherType => {
                let seconds = f32::from_bits(a4 as u32);
                if persists(truth(a1), truth(a2), truth(a3), seconds) {
                    l.call(Kind::WeatherPersist, true, by, before, at)
                } else {
                    None
                }
            }
            Traced::Frozen => l.call(Kind::WeatherFrozen, truth(a0), by, before, at),
            Traced::ClearPersist | Traced::ClearOverride => {
                l.call(Kind::WeatherPersist, false, by, before, at)
            }
            Traced::Directive => Some(l.directive(by, a0 as u32, a1 as u32, at)),
        }
    };
    if let Some(line) = line {
        log(&line);
    }
    Ok(())
}

/// Once a frame, from the script tick (PLAYER_PED_ID; the route's step
/// guard held): the holds now, and the setters that no longer run.
pub(super) fn tick() {
    if !ON.load(Relaxed) || !due() {
        return;
    }
    if IN_HOOK
        .compare_exchange(false, true, std::sync::atomic::Ordering::Acquire, Relaxed)
        .is_err()
    {
        return;
    }
    let _in = InHook;
    if let Err(e) = frame() {
        stop(&e.to_string());
    }
}

/// PLAYER_PED_ID runs many times a frame: look at most every few
/// milliseconds (no native call before that), then once per game frame.
fn due() -> bool {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    static NEXT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros() as u64;
    let next = NEXT_US.load(Relaxed);
    now >= next
        && NEXT_US
            .compare_exchange(next, now + 4_000, Relaxed, Relaxed)
            .is_ok()
}

fn frame() -> Step<()> {
    let f = int_result(GET_FRAME_COUNT)?;
    if LAST_FRAME.swap(f, Relaxed) == f {
        return Ok(());
    }
    let now = holds();
    let threads = LEDGER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(Ledger::threads)
        .unwrap_or_default();
    let mut alive = Vec::with_capacity(threads.len());
    for t in threads {
        let r = call(IS_THREAD_ACTIVE, &[int(t), flag(false)])?;
        alive.push((t, r[0] & 0xff != 0));
    }
    let at = when()?;
    let lines = LEDGER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .map(|l| l.frame(now, at, |t| alive.iter().any(|&(a, on)| a == t && on)))
        .unwrap_or_default();
    for line in &lines {
        log(line);
    }
    Ok(())
}

fn who(c: Caller) -> String {
    format!("script {:#010x} (thread {})", c.script, c.thread)
}

fn time(w: When) -> String {
    format!("{:02}:{:02}, frame {}", w.clock.0, w.clock.1, w.frame)
}

fn log(line: &Line) {
    match *line {
        Line::Set { kind, by, at } => tracing::info!(
            "clock trace: {} set by {} at {}",
            kind.name(),
            who(by),
            time(at)
        ),
        Line::Cleared {
            kind,
            by,
            set_by,
            at,
        } => tracing::info!(
            "clock trace: {} cleared by {} at {} (set by {})",
            kind.name(),
            who(by),
            time(at),
            set_by.map_or_else(|| "no traced call".to_owned(), who)
        ),
        Line::Released { kind, set_by, at } => tracing::info!(
            "clock trace: {} released with no traced call (a thread's teardown, a directive, a store removal) at {} (set by {})",
            kind.name(),
            time(at),
            set_by.map_or_else(|| "no traced call".to_owned(), who)
        ),
        Line::Leak {
            kind,
            set_by,
            set_at,
            at,
        } => tracing::warn!(
            "clock trace: LEAK: {} ended at {} with the {} it set at {} still in force",
            who(set_by),
            time(at),
            kind.name(),
            time(set_at)
        ),
        Line::Engine {
            what,
            on,
            last_directive,
            at,
        } => tracing::info!(
            "clock trace: {what} {} by the engine at {} (last directive: {})",
            if on { "set" } else { "cleared" },
            time(at),
            last_directive.map_or_else(
                || "none".to_owned(),
                |(c, scene, mode)| format!("{} scene {scene:#010x} mode {mode}", who(c))
            )
        ),
        Line::Directive {
            by,
            scene,
            mode,
            at,
        } => tracing::info!(
            "clock trace: time-of-day directive scene {scene:#010x} mode {mode} by {} at {}",
            who(by),
            time(at)
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_traced_handler_has_its_own_hook_and_is_checked() {
        let names: Vec<&str> = HOOKS.iter().map(|h| h.0.name).collect();
        for (n, prologue, _) in HOOKS {
            assert!(
                NATIVES
                    .iter()
                    .any(|m| m.name == n.name && m.id == n.id && m.rva == n.rva),
                "{}",
                n.name
            );
            assert!(prologue.len() >= 5, "room for the jump");
            assert!(
                prologue.windows(4).any(|w| w == [0x83, 0x79, 0x10, 0x00]),
                "a handler's argument-count check"
            );
        }
        let mut hooks: Vec<usize> = HOOKS.iter().map(|h| hook_for(h.0.rva) as usize).collect();
        hooks.sort_unstable();
        hooks.dedup();
        assert_eq!(hooks.len(), HOOKS.len(), "{names:?}");
    }

    #[test]
    fn the_prologues_are_the_handlers_first_instructions() {
        // As dumped from 1.0.2.1: PAUSE_CLOCK and CLEAR_WEATHER_TYPE_PERSIST.
        assert_eq!(
            WIDE_28.to_vec(),
            vec![
                0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x83, 0x79, 0x10, 0x00, 0x48, 0x89, 0xCE
            ]
        );
        assert_eq!(
            NARROW.to_vec(),
            vec![0x56, 0x48, 0x83, 0xEC, 0x20, 0x83, 0x79, 0x10, 0x00]
        );
        assert_eq!(WIDE_38[5], 0x38);
    }
}
