//! `LARP_WEATHER_UNSTICK`: releases the free-roam clock and weather holds
//! of 1.0.2.1 that have outlived every mission (`larp_game::weather`: why
//! the launch build's weather and Chapter 2 clock stop, and when a hold
//! counts as stuck). On by default for 1.0.2.1; `log` says what it would
//! release and touches nothing; `off` hooks nothing for it.
//!
//! It rides the route's PLAYER_PED_ID hook: about once a second of game
//! time, between route steps and never while a route or a benchmark run
//! owns the clock and the weather, it samples the clock (natives), the
//! mission flag and the hold globals (read in place; each checked at
//! install against an instruction of the title's that addresses it), and
//! releases what [`Watch`] calls stuck with the title's own natives:
//! `PAUSE_CLOCK(false)`, `_SET_WEATHER_TYPE_FROZEN(false)`,
//! `CLEAR_WEATHER_TYPE_PERSIST()`. The stop-at-time latch has no native;
//! it is released by writing the two bytes the title's own
//! `clock_set_stop_at(false)` writes. Nothing is ever set or forced: the
//! cycle picks the weather once it runs again.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use larp_game::weather::{
    CLOCK_STILL_MS, Global, Release, Sample, StuckWeather, Verdict, WEATHER_HELD_MS, Watch,
};

use super::benchmark::{CLEAR_WEATHER_TYPE_PERSIST, GET_CLOCK_HOURS, GET_CLOCK_MINUTES};
use super::{Native, PAUSE_CLOCK, Step, call, flag, int_result, read_bytes};

const GET_GAME_TIMER: Native = Native {
    name: "GET_GAME_TIMER",
    id: 0x582C_0998_B098_1713,
    rva: 0x3E8_5810,
};
const GET_CLOCK_DAY_OF_MONTH: Native = Native {
    name: "GET_CLOCK_DAY_OF_MONTH",
    id: 0x3ABB_7F5A_20D0_2869,
    rva: 0x3CD_0D70,
};
const SET_WEATHER_TYPE_FROZEN: Native = Native {
    name: "_SET_WEATHER_TYPE_FROZEN",
    id: 0x247E_EB50_28B5_3208,
    rva: 0x3E9_1FC0,
};

/// The natives the watch needs beyond the route's, checked at install.
/// Ids and offsets from ViceHook's 1.0.2.1 NativeDB; each handler's impl
/// was read to be what the name says (`_SET_WEATHER_TYPE_FROZEN` writes the
/// byte the weather's update skips on).
pub(super) const NATIVES: &[Native] = &[
    GET_GAME_TIMER,
    GET_CLOCK_DAY_OF_MONTH,
    GET_CLOCK_HOURS,
    GET_CLOCK_MINUTES,
    PAUSE_CLOCK,
    CLEAR_WEATHER_TYPE_PERSIST,
    SET_WEATHER_TYPE_FROZEN,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Log,
    On,
}

fn mode_from(value: &str) -> Result<Mode, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "on" | "1" | "true" | "yes" => Ok(Mode::On),
        "log" => Ok(Mode::Log),
        "off" | "0" | "false" | "no" => Ok(Mode::Off),
        other => Err(format!(
            "LARP_WEATHER_UNSTICK={other:?} is not on, log or off"
        )),
    }
}

/// `LARP_WEATHER_UNSTICK`; an unknown value is off (said so).
pub(super) fn mode() -> Mode {
    mode_from(&std::env::var("LARP_WEATHER_UNSTICK").unwrap_or_default()).unwrap_or_else(|why| {
        tracing::warn!("weather unstick: off: {why}");
        Mode::Off
    })
}

static MODE: OnceLock<Mode> = OnceLock::new();
static TABLE: OnceLock<&'static StuckWeather> = OnceLock::new();
static BASE: AtomicUsize = AtomicUsize::new(0);
static ARMED: AtomicBool = AtomicBool::new(false);
/// The game timer at the last sample.
static LAST: AtomicU32 = AtomicU32::new(0);
static WATCH: Mutex<Option<Watch>> = Mutex::new(None);

/// The hold globals of this build, each checked against the instruction
/// of the title's that addresses it; why not, otherwise.
pub(super) fn table(
    blake3_hex: &str,
    base: usize,
    size: usize,
) -> Result<&'static StuckWeather, String> {
    let table = larp_game::hooks::hooks(blake3_hex)
        .and_then(|h| h.stuck_weather.as_ref())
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

/// Starts the watch, once the hook is placed and the natives checked.
pub(super) fn arm(table: &'static StuckWeather, base: usize, mode: Mode) {
    if mode == Mode::Off || TABLE.set(table).is_err() {
        return;
    }
    let _ = MODE.set(mode);
    BASE.store(base, Relaxed);
    *WATCH.lock().unwrap_or_else(|e| e.into_inner()) = Some(Watch::new());
    ARMED.store(true, Relaxed);
    tracing::info!(
        "weather unstick: {}: in free roam (no mission flag), a clock still {} s on a script's pause or stop-at-time, or weather \
         frozen or persisted {} s, is released with the title's own natives",
        if mode == Mode::Log { "log only" } else { "on" },
        CLOCK_STILL_MS / 1000,
        WEATHER_HELD_MS / 1000,
    );
}

pub(super) fn armed() -> bool {
    ARMED.load(Relaxed)
}

/// Stops the watch for the session.
pub(super) fn disarm(why: &str) {
    if ARMED.swap(false, Relaxed) {
        tracing::warn!("weather unstick: stopped: {why}");
    }
}

fn global(g: Global) -> usize {
    BASE.load(Relaxed) + g.rva
}

fn byte(g: Global) -> bool {
    // SAFETY: a global of the mapped image, checked at install.
    unsafe { (global(g) as *const u8).read_volatile() != 0 }
}

fn int(g: Global) -> i32 {
    // SAFETY: as `byte`; the title keeps it aligned.
    unsafe { (global(g) as *const i32).read_volatile() }
}

fn label(r: Release) -> &'static str {
    match r {
        Release::ClockPause => "the clock's script pause",
        Release::ClockStopAt => "the clock's stop-at-time latch",
        Release::WeatherFrozen => "the frozen weather",
        Release::WeatherPersist => "the persisted weather",
    }
}

/// One look, about once a second of game time (from the script tick,
/// holding the route's step guard).
pub(super) fn tick() {
    if let Err(e) = step() {
        disarm(&e.to_string());
    }
}

fn step() -> Step<()> {
    let Some(table) = TABLE.get().copied() else {
        return Ok(());
    };
    let now = int_result(GET_GAME_TIMER)? as u32;
    let last = LAST.load(Relaxed);
    if now >= last && now - last < 1000 {
        return Ok(());
    }
    LAST.store(now, Relaxed);
    let clock = (
        int_result(GET_CLOCK_DAY_OF_MONTH)? as i32,
        int_result(GET_CLOCK_HOURS)? as i32,
        int_result(GET_CLOCK_MINUTES)? as i32,
    );
    let s = Sample {
        timer_ms: now,
        clock,
        mission: byte(table.mission_flag),
        clock_paused: byte(table.clock_paused),
        clock_paused_too: byte(table.clock_paused_too),
        clock_stop_at: byte(table.clock_stop_at),
        clock_stopped_at: byte(table.clock_stopped_at),
        weather_persist: int(table.weather_persist) >= 0,
        weather_frozen: byte(table.weather_frozen),
    };
    let verdict = WATCH
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|w| w.sample(s));
    let log_only = MODE.get() == Some(&Mode::Log);
    let at = format!("{:02}:{:02}", clock.1, clock.2);
    match verdict {
        None => {}
        Some(Verdict::Release(r)) if log_only => {
            tracing::info!(
                "weather unstick: would release {} (log only; clock {at}, {s:?})",
                label(r)
            );
        }
        Some(Verdict::Release(r)) => {
            release(table, r)?;
            tracing::info!(
                "weather unstick: released {} in free roam (clock {at})",
                label(r)
            );
        }
        Some(Verdict::HeldByScript(_)) if log_only => {}
        Some(Verdict::HeldByScript(r)) => tracing::info!(
            "weather unstick: {} is back at once: a running script holds it; left alone until the next mission",
            label(r)
        ),
        Some(Verdict::ClockStillUnknown) => tracing::info!(
            "weather unstick: the free-roam clock has stood at {at} for {} s with none of the holds it knows set; left alone ({s:?})",
            CLOCK_STILL_MS / 1000
        ),
    }
    Ok(())
}

fn release(table: &StuckWeather, r: Release) -> Step<()> {
    match r {
        Release::ClockPause => call(PAUSE_CLOCK, &[flag(false), flag(false)]).map(drop),
        Release::ClockStopAt => {
            for g in [table.clock_stop_at, table.clock_stopped_at] {
                // SAFETY: a byte global of the mapped image, checked at install;
                // the title's clock_set_stop_at(false) writes these two.
                unsafe { (global(g) as *mut u8).write_volatile(0) };
            }
            Ok(())
        }
        Release::WeatherFrozen => call(SET_WEATHER_TYPE_FROZEN, &[flag(false)]).map(drop),
        Release::WeatherPersist => call(CLEAR_WEATHER_TYPE_PERSIST, &[]).map(drop),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_on_unless_turned_off_or_to_log() {
        assert_eq!(mode_from(""), Ok(Mode::On));
        assert_eq!(mode_from(" ON "), Ok(Mode::On));
        assert_eq!(mode_from("log"), Ok(Mode::Log));
        assert_eq!(mode_from("off"), Ok(Mode::Off));
        assert_eq!(mode_from("0"), Ok(Mode::Off));
        assert!(mode_from("rain").is_err());
    }

    #[test]
    fn the_natives_are_distinct_and_in_the_handler_range() {
        for (i, a) in NATIVES.iter().enumerate() {
            assert!((0x3C0_0000..0x4D0_0000).contains(&a.rva), "{}", a.name);
            for b in &NATIVES[i + 1..] {
                assert!(a.id != b.id && a.rva != b.rva, "{} and {}", a.name, b.name);
            }
        }
    }
}
