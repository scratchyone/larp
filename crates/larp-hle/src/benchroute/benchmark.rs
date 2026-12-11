//! The built-in benchmark: one measured flight of a fixed route, then the
//! results screen (`larp_gpu::benchrec`), and the player and the world put
//! back as they were.
//!
//! Asked for from the F10 menu ([`request`]; the native settings page's
//! "Run benchmark" calls the same), or at the start with
//! `LARP_BENCHMARK=<route>` (one run once the player is in the world; with
//! `LARP_BENCH_SEED` the world's randomness is pinned from the first frame,
//! so runs started that way are the ones to compare). `LARP_BENCHMARK=off`
//! takes it out of the menu and hooks nothing. `LARP_BENCHMARK=a,b,c` runs
//! a playlist, one run after another in the same session, and a name may be
//! a scene of `LARP_BENCH_SCENE_FILE` (unless `LARP_BENCH_ROUTE` is set,
//! which makes the file a lapping route's). `LARP_BENCHMARK_SHOTS=<s,...>`
//! asks for a picture (`LARP_CAPTURE`) at those seconds of each flight.
//!
//! A run: the route's setup as any route's (its time paused, its weather
//! held, no wanted level, the ground at its start streamed in), the path
//! camera's flight, [`warmup_s`] of it left out (the area's first
//! pipelines and textures), then [`measure_s`] measured. The flight's
//! clock is the wall's, so every run sees the same places at the same
//! seconds however fast it renders. Then the player goes back to where it
//! stood, facing as it faced, and the clock, the weather and the wanted
//! level are given back.
//!
//! For the menu's benchmark to be there, PLAYER_PED_ID's handler is hooked
//! from the start (its natives checked as a route's are), and until a run
//! is asked for the hook only reads a flag.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::{
    CAMERA, DONE, Driver, FOCUSED, HIDDEN, KEPT, LAST_FRAME, Native, PAUSE_CLOCK, REQUEST_COLLISION_AT_COORD,
    Route, SET_CLOCK_TIME, SET_ENTITY_HEADING, SET_ENTITY_INVINCIBLE, SET_MAX_WANTED_LEVEL, SET_WEATHER_TYPE,
    SETTLE, SETUP_BEGAN, STATE, Scene, Step, builtin, builtin_names, call, extra_natives, f, flag, freeze,
    ground_below, int, player, release_player, set_route, teleport, vector,
};

/// What hooked PLAYER_PED_ID at the start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Start {
    /// `LARP_BENCH_ROUTE` / `LARP_BENCH_SCENE_FILE`: a route of its own,
    /// lapping; no benchmark.
    Route,
    /// `LARP_BENCHMARK=<route>`: one benchmark run once in the world.
    Benchmark,
    /// Nothing asked: the menu's benchmark, idle until asked for.
    Menu,
    /// `LARP_BENCHMARK=off`: no benchmark; the hook is there only for the
    /// free-roam weather watch (`unstick`).
    Watch,
}

/// The route the menu's benchmark flies unless asked for another.
pub const DEFAULT_ROUTE: &str = "downtown";

pub(super) const GET_CLOCK_HOURS: Native = Native { name: "GET_CLOCK_HOURS", id: 0x3D4E_6E66_37D3_0DF7, rva: 0x3CD_0E10 };
pub(super) const GET_CLOCK_MINUTES: Native = Native { name: "GET_CLOCK_MINUTES", id: 0x47DC_2440_B1E9_DDCE, rva: 0x3CD_0E60 };
const GET_CLOCK_SECONDS: Native = Native { name: "GET_CLOCK_SECONDS", id: 0x9D4A_0F7F_49EF_E541, rva: 0x3CD_0F00 };
const GET_PREV_WEATHER: Native =
    Native { name: "GET_PREV_WEATHER_TYPE_HASH_NAME", id: 0x4358_CD16_B414_BD51, rva: 0x3E8_6EC0 };
const GET_MAX_WANTED_LEVEL: Native =
    Native { name: "GET_MAX_WANTED_LEVEL", id: 0x1D48_67B5_2FB3_052E, rva: 0x3E8_6760 };
pub(super) const CLEAR_WEATHER_TYPE_PERSIST: Native =
    Native { name: "CLEAR_WEATHER_TYPE_PERSIST", id: 0xECE1_B516_27A2_01A3, rva: 0x3E8_3470 };

/// The natives a benchmark needs beyond its route's, checked at install.
/// Ids and offsets from ViceHook's 1.0.2.1 NativeDB, as the route's
/// (`data/natives-1794606036.json`).
pub(super) const NATIVES: &[Native] = &[
    super::GET_ENTITY_COORDS,
    super::GET_ENTITY_HEADING,
    GET_CLOCK_HOURS,
    GET_CLOCK_MINUTES,
    GET_CLOCK_SECONDS,
    GET_PREV_WEATHER,
    GET_MAX_WANTED_LEVEL,
    CLEAR_WEATHER_TYPE_PERSIST,
];

const IDLE: u8 = 0;
/// Setting up, streaming in, flying the warm-up.
const PREPARING: u8 = 1;
const MEASURING: u8 = 2;
/// Putting the player and the world back.
const RETURNING: u8 = 3;

/// Where a run is ([`IDLE`] ...).
static STAGE: AtomicU8 = AtomicU8::new(IDLE);
/// The benchmark is in the menu (its hook placed).
static AVAILABLE: AtomicBool = AtomicBool::new(false);
/// A run is under way (asked for at the start or from the menu).
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// Asked from the menu mid-session (not at the start).
static FROM_MENU: AtomicBool = AtomicBool::new(false);
/// The run was cancelled: it goes back without results.
static CANCEL: AtomicBool = AtomicBool::new(false);
/// The settings in force when asked for (the menu's labels and values).
static SETTINGS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
/// The playlist's runs still to come (`LARP_BENCHMARK=a,b,c`), in order.
static QUEUE: Mutex<Vec<Scene>> = Mutex::new(Vec::new());
/// Runs measured from the start's playlist.
static RUNS: AtomicU32 = AtomicU32::new(0);
/// The playlist's length.
static PLAYLIST: AtomicU32 = AtomicU32::new(1);
/// The last run ended cancelled or stopped: the playlist ends with it.
static BROKEN: AtomicBool = AtomicBool::new(false);
/// The flight's shots taken so far (`LARP_BENCHMARK_SHOTS`).
static SHOTS_TAKEN: AtomicU32 = AtomicU32::new(0);
/// The world as it was before the run.
static SAVED: Mutex<Option<Saved>> = Mutex::new(None);

/// The world as it was before a run.
#[derive(Debug, Clone, Copy)]
struct Saved {
    at: (f32, f32, f32),
    heading: f32,
    clock: (i32, i32, i32),
    weather: u32,
    wanted: i32,
}

fn secs(key: &str, default: f32, range: std::ops::RangeInclusive<f32>) -> f32 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| range.contains(v))
        .unwrap_or(default)
}

/// `LARP_BENCHMARK_WARMUP_S`: the flight's seconds left out first (15).
pub fn warmup_s() -> f32 {
    secs("LARP_BENCHMARK_WARMUP_S", 15.0, 0.0..=600.0)
}

/// `LARP_BENCHMARK_SECONDS`: the seconds measured (150).
pub fn measure_s() -> f32 {
    secs("LARP_BENCHMARK_SECONDS", 150.0, 10.0..=3600.0)
}

/// The longest the player waits, held, for the ground where it stood.
const RETURN_WAIT: Duration = Duration::from_secs(20);

/// `LARP_BENCHMARK`, read at install: the menu's benchmark (unset), a run
/// or a playlist of runs at the start (route names, from `scenes` (the
/// scene file's) or the built-ins), or nothing (`off`). The playlist's
/// runs after the first are the third value.
pub(super) fn at_start(scenes: &[Scene]) -> Result<Option<(Route, Start, Vec<Scene>)>, String> {
    let value = std::env::var("LARP_BENCHMARK").unwrap_or_default();
    at_start_from(value.trim(), scenes)
}

/// Whether `LARP_BENCHMARK` names routes to run at the start.
pub(super) fn named() -> bool {
    let value = std::env::var("LARP_BENCHMARK").unwrap_or_default();
    !matches!(value.trim().to_ascii_lowercase().as_str(), "" | "off" | "0" | "false" | "no")
}

fn at_start_from(value: &str, scenes: &[Scene]) -> Result<Option<(Route, Start, Vec<Scene>)>, String> {
    match value.to_ascii_lowercase().as_str() {
        "off" | "0" | "false" | "no" => return Ok(None),
        "" => return Ok(builtin(DEFAULT_ROUTE).map(|s| (Route::Fly(s), Start::Menu, Vec::new()))),
        _ => {}
    }
    let mut runs = Vec::new();
    for name in value.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        if name.eq_ignore_ascii_case("scout") {
            return Err("scout is not a benchmark route".into());
        }
        let scene = scenes
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case(name))
            .cloned()
            .or_else(|| builtin(name))
            .ok_or_else(|| {
                let mut known: Vec<String> = scenes.iter().map(|s| s.name.clone()).collect();
                known.extend(flights());
                format!("LARP_BENCHMARK: {name:?} is not a route (the routes are {})", known.join(", "))
            })?;
        runs.push(scene);
    }
    if runs.is_empty() {
        return Err(format!("LARP_BENCHMARK={value:?} names no route"));
    }
    let first = runs.remove(0);
    Ok(Some((Route::Fly(first), Start::Benchmark, runs)))
}

/// The playlist's runs after the first (`at_start`'s third value), kept
/// for when each run before them is done.
pub(super) fn queue(rest: Vec<Scene>) {
    PLAYLIST.store(rest.len() as u32 + 1, Relaxed);
    *QUEUE.lock().unwrap_or_else(|e| e.into_inner()) = rest;
}

/// A run is done and the player back: the playlist's next scene, set up
/// as a run, or none (the playlist is over, or broken off).
pub(super) fn next() -> Option<Scene> {
    let total = PLAYLIST.load(Relaxed);
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if BROKEN.load(Relaxed) {
        if !queue.is_empty() {
            tracing::warn!("benchmark: playlist broken off; {} runs not run", queue.len());
            queue.clear();
        }
        return None;
    }
    if queue.is_empty() {
        if total > 1 {
            tracing::info!("benchmark: playlist done ({total} runs)");
        }
        return None;
    }
    let scene = queue.remove(0);
    let k = total - queue.len() as u32;
    drop(queue);
    STAGE.store(PREPARING, Relaxed);
    ACTIVE.store(true, Relaxed);
    larp_gpu::benchrec::close();
    larp_gpu::benchrec::status(Some(&larp_core::i18n::format("bench.status.preparing", &[&scene.name])));
    tracing::info!("benchmark: playlist: {} next ({k} of {total})", scene.name);
    Some(scene)
}

/// `LARP_BENCHMARK_SHOTS`: seconds of each flight a picture is asked for
/// at (`LARP_CAPTURE`'s on-demand frame), in order.
fn shots() -> &'static [f32] {
    static SHOTS: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    SHOTS.get_or_init(|| parse_shots(&std::env::var("LARP_BENCHMARK_SHOTS").unwrap_or_default()))
}

fn parse_shots(value: &str) -> Vec<f32> {
    let mut v: Vec<f32> = value
        .split(',')
        .filter_map(|s| s.trim().parse::<f32>().ok())
        .filter(|s| s.is_finite() && *s >= 0.0)
        .collect();
    v.sort_by(f32::total_cmp);
    v
}

/// The routes a benchmark flies: the built-ins but `scout`.
pub fn flights() -> Vec<String> {
    builtin_names().into_iter().filter(|n| n != "scout").collect()
}

/// The hook is placed for `start`, flying `name`.
pub(super) fn installed(start: Start, name: &str) {
    AVAILABLE.store(true, Relaxed);
    if start == Start::Benchmark {
        ACTIVE.store(true, Relaxed);
        STAGE.store(PREPARING, Relaxed);
        tracing::info!(
            "benchmark: {name}: one run once the player is in the world ({} s warm-up, {} s measured){}; it changes the time, the weather and the player's place, and gives them back after",
            warmup_s(),
            measure_s(),
            match crate::modules::benchseed::seed() {
                Some(seed) => format!(", world seed {seed}"),
                None => ", world not seeded (LARP_BENCH_SEED unset)".to_owned(),
            }
        );
    } else {
        tracing::info!("benchmark: in the menu ({name}, {} s warm-up, {} s measured)", warmup_s(), measure_s());
    }
}

/// Whether the menu can start a benchmark (game build 1.0.2.1, its natives
/// where expected, not turned off, no route of `LARP_BENCH_ROUTE`'s).
pub fn available() -> bool {
    AVAILABLE.load(Relaxed)
}

/// Whether a run is under way (until the player is back).
pub fn running() -> bool {
    STAGE.load(Relaxed) != IDLE
}

/// Asks for a run of `route_name` (the default's if none) from now, with
/// the menu's `settings` (label, value) to show beside the results.
/// Refused: the reason, for the menu to say.
pub fn request(route_name: Option<&str>, settings: Vec<(String, String)>) -> Result<(), String> {
    if !available() {
        return Err(larp_core::i18n::text("bench.refused.unavailable").to_owned());
    }
    let name = route_name.unwrap_or(DEFAULT_ROUTE);
    let scene = builtin(name).ok_or_else(|| format!("{name:?} is not a route ({})", flights().join(", ")))?;
    // Only natives checked at install: the default route's.
    let wanted = extra_natives(&Route::Fly(scene.clone()));
    let checked = builtin(DEFAULT_ROUTE).map(|d| extra_natives(&Route::Fly(d))).unwrap_or_default();
    if !wanted.iter().all(|n| checked.iter().any(|c| c.name == n.name)) {
        return Err(format!("{name} needs natives the start did not check"));
    }
    if STAGE.compare_exchange(IDLE, PREPARING, Relaxed, Relaxed).is_err() {
        return Err(larp_core::i18n::text("bench.refused.running").to_owned());
    }
    *SETTINGS.lock().unwrap_or_else(|e| e.into_inner()) = settings;
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    set_route(Route::Fly(scene));
    SETUP_BEGAN.store(false, Relaxed);
    LAST_FRAME.store(-1, Relaxed);
    CAMERA.store(-1, Relaxed);
    HIDDEN.store(false, Relaxed);
    FOCUSED.store(false, Relaxed);
    *KEPT.lock().unwrap_or_else(|e| e.into_inner()) = None;
    CANCEL.store(false, Relaxed);
    FROM_MENU.store(true, Relaxed);
    ACTIVE.store(true, Relaxed);
    *state = Some(Driver::new());
    drop(state);
    DONE.store(false, Relaxed);
    larp_gpu::benchrec::close();
    larp_gpu::benchrec::status(Some(&larp_core::i18n::format("bench.status.preparing", &[&name])));
    tracing::info!("benchmark: {name}: asked for from the menu");
    Ok(())
}

/// Cancels the run under way: it goes back without results.
pub fn cancel() {
    if running() {
        CANCEL.store(true, Relaxed);
        tracing::info!("benchmark: cancelled");
    }
}

/// The settling time before a run's setup: short when asked from the
/// menu (the player has long been in the world).
pub(super) fn settle() -> Duration {
    if ACTIVE.load(Relaxed) && (FROM_MENU.load(Relaxed) || RUNS.load(Relaxed) > 0) {
        Duration::from_secs(1)
    } else {
        SETTLE
    }
}

fn read_f32(cell: u64) -> f32 {
    f32::from_bits(cell as u32)
}

/// At the route's setup, before it changes anything: the world as it is
/// (a benchmark only).
pub(super) fn save_world() -> Step<()> {
    if !ACTIVE.load(Relaxed) {
        return Ok(());
    }
    let me = player()?;
    let r = call(super::GET_ENTITY_COORDS, &[me.0[0], me.0[1], flag(false)])?;
    let at = (read_f32(r[0]), read_f32(r[0] >> 32), read_f32(r[1]));
    let heading = read_f32(call(super::GET_ENTITY_HEADING, &[me.0[0], me.0[1]])?[0]);
    let int_of = |n: Native| -> Step<i32> { Ok(call(n, &[])?[0] as u32 as i32) };
    let saved = Saved {
        at,
        heading,
        clock: (int_of(GET_CLOCK_HOURS)?, int_of(GET_CLOCK_MINUTES)?, int_of(GET_CLOCK_SECONDS)?),
        weather: call(GET_PREV_WEATHER, &[])?[0] as u32,
        wanted: int_of(GET_MAX_WANTED_LEVEL)?,
    };
    tracing::info!(
        "benchmark: the player at ({:.1}, {:.1}, {:.1}) facing {:.0}, {:02}:{:02}, weather {:#010x}, wanted level up to {}: given back after",
        at.0,
        at.1,
        at.2,
        heading,
        saved.clock.0,
        saved.clock.1,
        saved.weather,
        saved.wanted
    );
    *SAVED.lock().unwrap_or_else(|e| e.into_inner()) = Some(saved);
    Ok(())
}

/// After each step of the flight, `elapsed` seconds into it: starts and
/// ends the measurement. Whether the run is over (measured, or cancelled).
pub(super) fn flown(scene: &Scene, elapsed: f32) -> bool {
    if !ACTIVE.load(Relaxed) {
        return false;
    }
    if CANCEL.load(Relaxed) {
        larp_gpu::benchrec::cancel();
        return true;
    }
    let (warmup, measure) = (warmup_s(), measure_s());
    let taken = SHOTS_TAKEN.load(Relaxed) as usize;
    if let Some(&at) = shots().get(taken)
        && elapsed >= at
    {
        SHOTS_TAKEN.store(taken as u32 + 1, Relaxed);
        larp_gpu::capture::key();
        tracing::info!(
            presented_frame = larp_gpu::queue::presented(),
            "benchmark: {}: shot {} at {elapsed:.2} s of the flight (asked for {at} s)",
            scene.name,
            taken + 1
        );
    }
    match STAGE.load(Relaxed) {
        PREPARING if elapsed >= warmup => {
            STAGE.store(MEASURING, Relaxed);
            larp_gpu::benchrec::status(None);
            let from_start = !FROM_MENU.load(Relaxed) && RUNS.fetch_add(1, Relaxed) == 0;
            let settings = std::mem::take(&mut *SETTINGS.lock().unwrap_or_else(|e| e.into_inner()));
            let settings = if settings.is_empty() { crate::settings::snapshot() } else { settings };
            tracing::info!("benchmark: {}: measuring {measure} s from {elapsed:.1} s of the flight", scene.name);
            larp_gpu::benchrec::begin(larp_gpu::benchrec::Meta {
                route: scene.name.clone(),
                about: scene.about.clone(),
                warmup_s: warmup,
                measure_s: measure,
                seed: crate::modules::benchseed::seed(),
                from_start,
                settings,
            });
            false
        }
        PREPARING => {
            larp_gpu::benchrec::status(Some(&larp_core::i18n::format(
                "bench.status.warming",
                &[&scene.name, &((warmup - elapsed).max(0.0).ceil() as u32)],
            )));
            false
        }
        MEASURING if elapsed >= warmup + measure => {
            tracing::info!("benchmark: {}: measured", scene.name);
            larp_gpu::benchrec::finish();
            true
        }
        _ => false,
    }
}

/// The flight is over: the picture back to the game's camera, the player
/// shown, and held where it stood until the ground there streams in.
pub(super) fn leave() -> Step<()> {
    STAGE.store(RETURNING, Relaxed);
    larp_gpu::benchrec::status(None);
    release_player();
    let saved = *SAVED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = saved {
        let me = player()?;
        freeze(me, true)?;
        teleport(me, s.at.0, s.at.1, s.at.2)?;
        call(SET_ENTITY_HEADING, &[me.0[0], me.0[1], f(s.heading)])?;
    }
    Ok(())
}

/// Each frame after [`leave`]: whether the player is back and the world
/// given back.
pub(super) fn returned(since: Instant) -> Step<bool> {
    let saved = *SAVED.lock().unwrap_or_else(|e| e.into_inner());
    let me = player()?;
    if let Some(s) = saved {
        let (x, y, z) = s.at;
        let v = vector(x, y, z);
        call(REQUEST_COLLISION_AT_COORD, &[v[0], v[1]])?;
        let ground = ground_below(x, y, z + 2.0)?;
        if ground.is_none() && since.elapsed() < RETURN_WAIT {
            return Ok(false);
        }
        teleport(me, x, y, z)?;
        call(SET_ENTITY_HEADING, &[me.0[0], me.0[1], f(s.heading)])?;
        give_back(&s)?;
    }
    freeze(me, false)?;
    call(SET_ENTITY_INVINCIBLE, &[me.0[0], me.0[1], flag(false)])?;
    end(if CANCEL.load(Relaxed) {
        "cancelled; the player and the world are back"
    } else {
        "done; the player and the world are back"
    });
    Ok(true)
}

/// The clock, the weather and the wanted level as they were.
fn give_back(s: &Saved) -> Step<()> {
    let (h, m, sec) = s.clock;
    call(SET_CLOCK_TIME, &[int(h), int(m), int(sec), flag(false)])?;
    call(PAUSE_CLOCK, &[flag(false), flag(false)])?;
    call(CLEAR_WEATHER_TYPE_PERSIST, &[])?;
    if s.weather != 0 {
        // As the route sets its own (at once), but not held.
        call(
            SET_WEATHER_TYPE,
            &[u64::from(s.weather), flag(true), flag(false), flag(false), f(0.0), flag(false), flag(false)],
        )?;
    }
    call(SET_MAX_WANTED_LEVEL, &[int(s.wanted)])?;
    Ok(())
}

/// The run is over (`how`): idle again.
fn end(how: &str) {
    tracing::info!("benchmark: {how}");
    BROKEN.store(CANCEL.load(Relaxed) || how == "stopped", Relaxed);
    SHOTS_TAKEN.store(0, Relaxed);
    *SAVED.lock().unwrap_or_else(|e| e.into_inner()) = None;
    ACTIVE.store(false, Relaxed);
    FROM_MENU.store(false, Relaxed);
    CANCEL.store(false, Relaxed);
    STAGE.store(IDLE, Relaxed);
}

/// The route stopped on an error (`why`) during a run: no results; the
/// player was released where it was (the route's own stop).
pub(super) fn stopped(why: &str) {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    larp_gpu::benchrec::cancel();
    larp_gpu::benchrec::status(None);
    larp_gpu::benchrec::show_note(
        larp_core::i18n::text("bench.results.title"),
        &larp_core::i18n::format("bench.results.failed", &[&why]),
    );
    // The player where it stood, and the world's time and weather as they
    // were, as far as can be (each call may fail as the route did).
    let saved = SAVED.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(s) = saved {
        if let Ok(me) = player()
            && me.valid()
        {
            let _ = teleport(me, s.at.0, s.at.1, s.at.2);
            let _ = call(SET_ENTITY_HEADING, &[me.0[0], me.0[1], f(s.heading)]);
            let _ = call(SET_ENTITY_INVINCIBLE, &[me.0[0], me.0[1], flag(false)]);
        }
        let _ = give_back(&s);
    }
    end("stopped");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_benchmark_flies_the_built_in_routes_but_scout() {
        let f = flights();
        assert!(f.iter().any(|n| n == "downtown"));
        assert!(!f.iter().any(|n| n == "scout"));
        assert!(matches!(at_start_from("", &[]), Ok(Some((Route::Fly(s), Start::Menu, _))) if s.name == DEFAULT_ROUTE));
        assert!(matches!(at_start_from("off", &[]), Ok(None)));
        assert!(matches!(at_start_from("Shadows", &[]), Ok(Some((Route::Fly(s), Start::Benchmark, rest))) if s.name == "shadows" && rest.is_empty()));
        assert!(at_start_from("scout", &[]).is_err());
        assert!(at_start_from("drive", &[]).unwrap_err().contains("downtown"));
    }

    #[test]
    fn a_playlist_runs_scene_file_scenes_and_built_ins_in_order() {
        let file = "[storm_walk]\nclock = 15:00\nweather = am_thunder_storm\ncamera = path\nheights = ground, 0\nlook = heading 80\nclosed = false\nwaypoint = 2002, 380, 1.7, 1.8\nwaypoint = 2022, 500, 1.7, 1.8\n\n[shadows]\nclock = 07:00\nweather = fog\ncamera = path\nheights = ground, 0\nlook = heading 80\nclosed = false\nwaypoint = 2002, 380, 1.7, 1.8\nwaypoint = 2022, 500, 1.7, 1.8\n";
        let scenes = super::super::scene::parse_file(file, "library").unwrap();
        let Ok(Some((Route::Fly(first), Start::Benchmark, rest))) =
            at_start_from(" Storm_Walk , downtown,shadows ,", &scenes)
        else {
            panic!("a playlist of three")
        };
        assert_eq!(first.name, "storm_walk");
        assert_eq!(rest.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["downtown", "shadows"]);
        // The file's scene of a built-in's name takes its place.
        assert_eq!(rest[1].weather, "fog");
        let err = at_start_from("storm_walk,nowhere", &scenes).unwrap_err();
        assert!(err.contains("nowhere") && err.contains("storm_walk") && err.contains("downtown"), "{err}");
        assert!(at_start_from("downtown,scout", &scenes).is_err());
        assert!(at_start_from(" , ", &scenes).is_err());
    }

    #[test]
    fn shots_are_seconds_in_order() {
        assert_eq!(parse_shots("40, 12.5,x,-1, 20"), [12.5, 20.0, 40.0]);
        assert!(parse_shots("").is_empty());
    }

    #[test]
    fn every_built_in_route_needs_only_the_natives_the_default_checks() {
        let checked = extra_natives(&Route::Fly(builtin(DEFAULT_ROUTE).unwrap()));
        for name in flights() {
            let wanted = extra_natives(&Route::Fly(builtin(&name).unwrap()));
            assert!(wanted.iter().all(|n| checked.iter().any(|c| c.name == n.name)), "{name}");
        }
    }

    #[test]
    fn the_benchmark_natives_are_new_and_unique() {
        let mut names: Vec<&str> = NATIVES.iter().map(|n| n.name).collect();
        names.sort_unstable();
        let n = names.len();
        names.dedup();
        assert_eq!(names.len(), n);
        for b in &NATIVES[2..] {
            assert!(!super::super::ALL.iter().any(|a| a.id == b.id), "{}", b.name);
        }
    }
}
