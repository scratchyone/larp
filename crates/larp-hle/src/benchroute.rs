//! Fixed benchmark routes, build 1.0.2.1 only: `LARP_BENCH_ROUTE=<route>`.
//! Off, and nothing hooked, without the variable (or a scene file).
//!
//! `downtown` flies the route's own camera around a 2400 m square over the
//! city (corner -2600, -1000), at 30 m/s, 40 m above the ground (followed
//! and smoothed), sweeping 60 degrees each way every 6 seconds. One lap is about 5 min 20 s and the flight goes on
//! lapping. Before it starts the clock is set to 12:00 and paused, the
//! weather to clear and held, the wanted level capped at zero (a chase would
//! make every run different) and the player made invincible. Every run, on
//! every machine, sees the same places from the same height at the same
//! time of day; only traffic and pedestrians differ.
//!
//! The showcase routes (`reflections`, `reflections_water`, `shadows`,
//! `lod_foliage`, `volumetrics`; `benchroute/showcases.ini`) move the same
//! way through a [`scene::Scene`], slowly and at eye level: their own time,
//! weather, place, a path of waypoints or an orbit, and a camera aimed at a
//! point or a heading, for picture A/B of one group of settings each. `LARP_BENCH_SCENE_FILE=<path>`
//! reads scenes from a file in the same format (one replaces a built-in of
//! its name), so a scene is added or moved without a build. `scout` changes
//! nothing and logs the player's place, to write scenes from.
//! `LARP_BENCH_FRAME_LOCK=<fps>` runs a flight on the game's frame count
//! instead of the wall clock, so frame n after the start is the same view on
//! every run (frame-matched captures for a wipe or a video).
//!
//! The built-in routes fly a path camera (`camera = path`): a script
//! camera that travels the path itself, so no car is made and nothing is
//! in the picture or has physics. The player goes along behind it hidden,
//! frozen and without collision, and the title's streaming focus is put on
//! the camera, so the world loads and fills with traffic and pedestrians
//! around it as around the player. Low (eye-level) paths look for the
//! ground just above the camera, so awnings, canopies and roofs above it
//! do not lift it.
//!
//! A scene may also be cinematic ([`cinema`]): a script camera of its own
//! apart from the car (fixed, orbiting or mounted on the subject, with its
//! field of view), the clock swept through the day on the flight's time,
//! and the player on foot, the player's own vehicle or another car model as
//! the subject. Presets: `benchroute/cinematic-presets.ini`. The camera
//! natives are checked only for a scene that has such a camera.
//!
//! The log says when the flight starts (`bench route: <route>: start`) and
//! when each lap ends; `tools/frame-report` takes the window from there.
//!
//! How. The title's scripts call natives through handlers
//! `void(NativeContext*)`, arguments and results in 8-byte cells (an entity
//! or a vector takes two). The handlers used here are found by their offsets
//! in 1.0.2.1, and each is checked to be the native expected: a handler
//! opens with `cmp dword [rcx+10h], 0` (the argument count) and a `js` to a
//! cold block that writes the native's 64-bit id with `mov r64, imm64`,
//! which must be the id asked for. One difference, or another build, places
//! nothing.
//!
//! The route runs on the title's script update path: PLAYER_PED_ID's handler
//! gets an entry hook ([`callhook::hook_entry`]), as nearly every script
//! calls it every frame. Once per game frame (GET_FRAME_COUNT changes), and
//! always in the same script thread (GET_ID_OF_THIS_THREAD; elected as the
//! one that calls on the most of 60 frames, as many entity flags belong to
//! the script thread that set them), the route takes one step. Every native
//! call goes through a guard with an exception handler of its own: a fault
//! in the title's code stops the route with a log line.
//!
//! A car (for a scene with the game's follow camera or a car subject) is
//! made with the title's asynchronous create native, held
//! strongly until the create task is done, then taken out of it.
//!
//! Credits. Ported from VIctory-xmem's `bench_route.rs` (GPL-3.0; the
//! downtown route as reviewed there). The script hook, the native-call
//! guard, the thread election and the spawn follow ViceHook
//! (<https://github.com/0x000NULL/vicehook>, MIT, Copyright (c) 2026 Ethan
//! Aldrich); the flight follows ViceMenu's `flybench`. The native ids and
//! argument layouts follow the NativeDB carried by ViceHook's
//! `sdk/inc/natives.h` (CC BY 4.0). See `docs/benchmark-route.md`.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

mod cinema;
mod scene;

use cinema::{Camera, Cinema, Placed, Subject, View};
use larp_loader::callhook::{self, Regs};
use scene::{Heights, Look, Scene, Waypoint};
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD, RtlUnwindEx};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
};

/// The retail build these offsets are for (1.0.2.1, the BLAKE3 of the exe).
const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// A native: its name, its id and its handler's offset in 1.0.2.1.
#[derive(Clone, Copy)]
struct Native {
    name: &'static str,
    id: u64,
    rva: usize,
}

macro_rules! natives {
    ($($konst:ident = $name:literal, $id:literal, $rva:literal;)*) => {
        $(const $konst: Native = Native { name: $name, id: $id, rva: $rva };)*
        const ALL: &[Native] = &[$($konst),*];
    };
}

natives! {
    PLAYER_PED_ID = "PLAYER_PED_ID", 0x6471_F11F_F69D_8A77, 0x450_4480;
    GET_FRAME_COUNT = "GET_FRAME_COUNT", 0x030E_FF3E_8820_56A7, 0x3E8_5700;
    GET_ID_OF_THIS_THREAD = "GET_ID_OF_THIS_THREAD", 0x9410_969F_AAAD_A3CB, 0x446_8FF0;
    SET_ENTITY_COORDS_NO_OFFSET = "SET_ENTITY_COORDS_NO_OFFSET", 0x53E2_5C7A_DC65_CCAE, 0x3C1_36D0;
    SET_ENTITY_HEADING = "SET_ENTITY_HEADING", 0xBA3B_9AE4_30D4_63F9, 0x3C1_3B80;
    SET_ENTITY_INVINCIBLE = "SET_ENTITY_INVINCIBLE", 0x3BD9_0347_5A3C_78C9, 0x3C1_4370;
    SET_ENTITY_COLLISION = "SET_ENTITY_COLLISION", 0xF6BA_C473_0990_7DF6, 0x3C1_34D0;
    FREEZE_ENTITY_POSITION = "FREEZE_ENTITY_POSITION", 0x294E_68AB_8261_0485, 0x3C0_8A00;
    GET_GROUND_Z = "GET_GROUND_Z_AND_NORMAL_FOR_3D_COORD", 0x9CE6_1954_D5D6_3565, 0x3E8_5910;
    SET_CAM_RELATIVE = "_0x19A22EB794602C16 (camera heading, pitch)", 0x19A2_2EB7_9460_2C16, 0x3CD_0020;
    SET_PED_INTO_VEHICLE = "SET_PED_INTO_VEHICLE", 0x61E3_F9C2_08A4_F29D, 0x4BF_8EA0;
    CREATE_VEHICLE = "CREATE_VEHICLE_ASYNC", 0xE964_9529_58DE_F7B3, 0x4A8_0260;
    SET_CLOCK_TIME = "SET_CLOCK_TIME", 0x04D2_1127_C5AD_3A60, 0x3CD_69A0;
    PAUSE_CLOCK = "PAUSE_CLOCK", 0x6D40_C881_B2E5_A6F3, 0x3CD_53C0;
    SET_WEATHER_TYPE = "SET_WEATHER_TYPE", 0x01F6_A4A5_A6E8_B0E5, 0x3E9_20D0;
    REQUEST_COLLISION_AT_COORD = "REQUEST_COLLISION_AT_COORD", 0x9D5F_CC36_F5C8_DF0E, 0x446_9E80;
    SET_MAX_WANTED_LEVEL = "SET_MAX_WANTED_LEVEL", 0x11DC_91E6_D75B_42D3, 0x3E9_0B70;
    PED_DENSITY = "SET_PED_DENSITY_MULTIPLIER_THIS_FRAME", 0x20E1_0293_D13A_DD21, 0x4BD_8960;
    SCENARIO_PED_DENSITY = "SET_SCENARIO_PED_DENSITY_MULTIPLIER_THIS_FRAME", 0x5E3F_C767_85AA_9EBC, 0x4BD_B5E0;
    VEHICLE_DENSITY = "SET_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME", 0x03D8_4ECC_9F9C_8B14, 0x4A9_2990;
    RANDOM_VEHICLE_DENSITY = "SET_RANDOM_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME", 0x6F1E_15F3_E06E_2BBB, 0x4A9_0FD0;
    PARKED_VEHICLE_DENSITY = "SET_PARKED_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME", 0xC729_E2B5_0120_5689, 0x4A9_08C0;
}

/// The natives only `scout` calls, checked only when it is asked for (the
/// flights do not need them). From the NativeDB as for the others.
const GET_ENTITY_COORDS: Native = Native {
    name: "GET_ENTITY_COORDS",
    id: 0x6C66_0BB2_5792_A0F9,
    rva: 0x3C0_9D00,
};
const GET_ENTITY_HEADING: Native = Native {
    name: "GET_ENTITY_HEADING",
    id: 0x91D0_AAF8_3DCF_226A,
    rva: 0x3C0_9ED0,
};
const SCOUT_NATIVES: &[Native] = &[GET_ENTITY_COORDS, GET_ENTITY_HEADING];

/// The script camera natives, checked only for a scene with a camera of its
/// own (`camera = free`, `orbit` or `car`). From the NativeDB as for the
/// others (its `CAM` namespace).
const CREATE_CAMERA: Native = Native {
    name: "CREATE_CAMERA",
    id: 0x15B9_93B9_A832_0786,
    rva: 0x3CC_FE80,
};
const DOES_CAM_EXIST: Native = Native {
    name: "DOES_CAM_EXIST",
    id: 0x89B0_28FB_EAC5_2BA8,
    rva: 0x3CD_0250,
};
const IS_CAM_RENDERING: Native = Native {
    name: "IS_CAM_RENDERING",
    id: 0x3AC9_2C60_BBEA_0759,
    rva: 0x3CD_3BA0,
};
const SET_CAM_ACTIVE: Native = Native {
    name: "SET_CAM_ACTIVE",
    id: 0x9EC7_FF37_78D6_A435,
    rva: 0x3CD_64A0,
};
const RENDER_SCRIPT_CAMS: Native = Native {
    name: "RENDER_SCRIPT_CAMS",
    id: 0x1B6B_D1B0_CCD7_EE98,
    rva: 0x3CD_5EE0,
};
const SET_CAM_COORD: Native = Native {
    name: "SET_CAM_COORD",
    id: 0x611B_6219_0611_82BE,
    rva: 0x3CD_6540,
};
const POINT_CAM_AT_COORD: Native = Native {
    name: "POINT_CAM_AT_COORD",
    id: 0xE3C5_BF3D_6B74_C6CB,
    rva: 0x3CD_5500,
};
const SET_CAM_FOV: Native = Native {
    name: "SET_CAM_FOV",
    id: 0x7726_2BD6_D899_91A6,
    rva: 0x3CD_6640,
};
const DESTROY_CAM: Native = Native {
    name: "DESTROY_CAM",
    id: 0x2802_AEBA_B198_1F49,
    rva: 0x3CD_00E0,
};
/// What a path camera needs beyond the camera natives, checked only for a
/// scene that has one: the player hidden while it goes along, and the
/// title's streaming focus on the camera (given back at the end).
const SET_ENTITY_VISIBLE: Native = Native {
    name: "SET_ENTITY_VISIBLE",
    id: 0x37B2_7ED0_E86B_4B03,
    rva: 0x3C1_4F80,
};
const SET_FOCUS_POS_AND_VEL: Native = Native {
    name: "SET_FOCUS_POS_AND_VEL",
    id: 0x99BA_BF1D_DA09_1077,
    rva: 0x446_A220,
};
const CLEAR_FOCUS: Native = Native {
    name: "CLEAR_FOCUS",
    id: 0x1B6C_1041_7933_5083,
    rva: 0x445_C750,
};
const PATH_NATIVES: &[Native] = &[SET_ENTITY_VISIBLE, SET_FOCUS_POS_AND_VEL, CLEAR_FOCUS];

/// `LARP_BENCH_POPULATION=off`'s natives beyond the density ones, checked
/// only when it is asked for: the area round the camera cleared of what
/// was already there, and no random boats or trains.
const CLEAR_AREA: Native = Native {
    name: "CLEAR_AREA",
    id: 0x1588_2A4E_C477_D569,
    rva: 0x3E8_2F40,
};
const SET_RANDOM_BOATS: Native = Native {
    name: "SET_RANDOM_BOATS",
    id: 0xB1C9_2478_0BB2_BB92,
    rva: 0x4A9_0F30,
};
const SET_RANDOM_TRAINS: Native = Native {
    name: "SET_RANDOM_TRAINS",
    id: 0x817D_5675_EEA9_3911,
    rva: 0x4A9_0F80,
};
const POPULATION_NATIVES: &[Native] = &[CLEAR_AREA, SET_RANDOM_BOATS, SET_RANDOM_TRAINS];
/// The radius (m) `LARP_BENCH_POPULATION=off` clears round the camera.
const CLEAR_RADIUS: f32 = 1500.0;

const CAMERA_NATIVES: &[Native] = &[
    CREATE_CAMERA,
    DOES_CAM_EXIST,
    IS_CAM_RENDERING,
    SET_CAM_ACTIVE,
    RENDER_SCRIPT_CAMS,
    SET_CAM_COORD,
    POINT_CAM_AT_COORD,
    SET_CAM_FOV,
    DESTROY_CAM,
];

/// The vehicle the player is in: checked for `subject = current_vehicle`,
/// and (with GET_ENTITY_MODEL) for `scout`, which then also logs the model
/// key of the player's vehicle for `car_model`.
const GET_VEHICLE_PED_IS_USING: Native = Native {
    name: "GET_VEHICLE_PED_IS_USING",
    id: 0xE5D1_5782_9F6B_52FE,
    rva: 0x4BF_5050,
};
const GET_ENTITY_MODEL: Native = Native {
    name: "GET_ENTITY_MODEL",
    id: 0x6DEF_2C9A_2589_560C,
    rva: 0x3C0_A460,
};
const VEHICLE_NATIVES: &[Native] = &[GET_VEHICLE_PED_IS_USING];
const MODEL_NATIVES: &[Native] = &[GET_VEHICLE_PED_IS_USING, GET_ENTITY_MODEL];

/// The natives a route needs beyond [`ALL`], each checked at install.
fn extra_natives(route: &Route) -> Vec<Native> {
    match route {
        Route::Scout => SCOUT_NATIVES.to_vec(),
        Route::Fly(scene) => {
            let mut extra = Vec::new();
            if scene.cinema.camera.detached() {
                extra.extend_from_slice(CAMERA_NATIVES);
            }
            if matches!(scene.cinema.camera, Camera::Path { .. }) {
                extra.extend_from_slice(PATH_NATIVES);
            }
            if scene.cinema.subject == Subject::CurrentVehicle {
                extra.extend_from_slice(VEHICLE_NATIVES);
            }
            if population_off() {
                extra.extend_from_slice(POPULATION_NATIVES);
            }
            extra
        }
    }
}

/// `LARP_BENCH_EMPTY=1`: no pedestrians or traffic (the density natives at 0 every frame).
fn empty() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_BENCH_EMPTY").is_ok_and(|v| v.trim() == "1"))
}

/// `LARP_BENCH_POPULATION=off`: no traffic, pedestrians, parked cars,
/// boats or trains (the densities at 0 every frame, as `LARP_BENCH_EMPTY`,
/// and what was already there cleared round the camera when the flight
/// starts and at each tour stop), so what moves in the world does not
/// differ between boots.
fn population_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        std::env::var("LARP_BENCH_POPULATION")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0"))
    })
}

/// `LARP_BENCH_PREROLL_S=<seconds>`: the flight's first view held that long
/// (on the flight's clock) before its time starts, so streaming and the
/// exposure settle the same way on every boot.
fn preroll() -> f32 {
    static S: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("LARP_BENCH_PREROLL_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|s: &f32| s.is_finite() && *s >= 0.0 && *s <= 600.0)
            .unwrap_or(0.0)
    })
}

/// The camera's place and aim, rounded to a centimetre, hashed (FNV-1a):
/// one number per logged frame to diff boots by.
fn view_hash(view: &View) -> u64 {
    let cm = |v: f32| ((v * 100.0).round() as i64).to_le_bytes();
    [
        view.eye.0,
        view.eye.1,
        view.eye.2,
        view.target.0,
        view.target.1,
        view.target.2,
    ]
    .iter()
    .flat_map(|v| cm(*v))
    .fold(0xCBF2_9CE4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    })
}

/// Clears the area round `at` of vehicles and pedestrians already there
/// (`LARP_BENCH_POPULATION=off`).
fn clear_around(at: (f32, f32, f32)) -> Step<()> {
    let v = vector(at.0, at.1, at.2);
    call(CLEAR_AREA, &[v[0], v[1], f(CLEAR_RADIUS), int(0)]).map(drop)
}

/// The title's global `std::mt19937` (1.0.2.1; seeded once from
/// `std::random_device` at start-up, +0x415e794): its index (a u32, 624
/// after seeding) then its 2 × 624 state words, read by +0x1cc3e30.
const TWISTER: usize = 0x99F_D808;
const TWISTER_N: usize = 624;

/// The mersenne twister's state for `seed` (its own seeding).
fn twister_state(seed: u32) -> [u32; TWISTER_N] {
    let mut s = [0u32; TWISTER_N];
    s[0] = seed;
    for i in 1..TWISTER_N {
        s[i] = 1_812_433_253u32
            .wrapping_mul(s[i - 1] ^ (s[i - 1] >> 30))
            .wrapping_add(i as u32);
    }
    s
}

/// With `LARP_BENCH_SEED`, as the flight's time starts: the random
/// generators the title seeded at start-up are seeded again, so the draws
/// loading made (more or fewer from boot to boot) do not carry into the
/// flight: the C runtime's `rand` of this, the script, thread, and the
/// global mersenne twister (its state written as its own seeding writes
/// it, when its index is one it can hold).
fn reseed_world(seed: u64) {
    let mut bytes = [0u8; 8];
    crate::modules::benchseed::stream(seed, "route start", 0, 0, &mut bytes);
    let rand_seed = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let twister_seed = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    type Srand = extern "C" fn(u32);
    if let Some(srand) = crate::host::function("ucrtbase.dll", "srand") {
        // SAFETY: the host C runtime's `srand`, on this thread.
        let srand: Srand = unsafe { std::mem::transmute::<usize, Srand>(srand) };
        srand(rand_seed);
    }
    let base = BASE.load(Relaxed);
    if base == 0 || TWISTER + 4 * (1 + 2 * TWISTER_N) > SIZE.load(Relaxed) {
        return;
    }
    let at = base + TWISTER;
    let Some(index) = read::<u32>(at as u64) else {
        return;
    };
    if index as usize > 2 * TWISTER_N {
        tracing::warn!(
            index,
            "bench route: the title's mersenne twister is not as expected; not seeded again"
        );
        return;
    }
    let state = twister_state(twister_seed);
    // SAFETY: inside the mapped image's .data (checked above), the
    // generator's own words, written as its seeding writes them.
    unsafe {
        for (i, w) in state.iter().enumerate() {
            std::ptr::write_volatile((at + 4 + 4 * i) as *mut u32, *w);
        }
        std::ptr::write_volatile(at as *mut u32, TWISTER_N as u32);
    }
}

/// `LARP_CAPTURE_BENCH_EVERY=<n>` (with `LARP_CAPTURE`): every nth game
/// frame of the flight is saved as `frame-g<flight frame>.png`, the flight
/// frame counted from the route's start, so boots whose loading took a
/// different number of frames save the same view under the same name.
fn capture_every() -> Option<i64> {
    static EVERY: std::sync::OnceLock<Option<i64>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("LARP_CAPTURE_BENCH_EVERY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|n: &i64| *n > 0)
    })
}

/// The name a flight frame is saved under.
fn flight_frame_name(prefix: &str, flight_frame: i64) -> String {
    format!("{prefix}g{flight_frame:06}")
}

/// `LARP_BENCH_HOLD_S=<seconds>`: the flight held at that moment of the lap, a still view.
fn hold() -> Option<f32> {
    static AT: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *AT.get_or_init(|| {
        std::env::var("LARP_BENCH_HOLD_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|s: &f32| s.is_finite() && *s >= 0.0)
    })
}

/// PLAYER_PED_ID's handler's first 14 bytes (`push rsi; push rdi; push rbx;
/// sub rsp, 30h; cmp dword [rcx+10h], 0; mov rsi, rcx`): whole
/// instructions, position independent.
const PLAYER_PED_ID_PROLOGUE: [u8; 14] = [
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x83, 0x79, 0x10, 0x00, 0x48, 0x89, 0xce,
];

/// Spawning: the strong-handle helpers `(holder, object)` and `(holder)`,
/// the vehicle create task type (its record hash), the small car's model
/// key, and how long a create may take.
const PIN: usize = 0x381_A110;
const UNPIN: usize = 0x205_D410;
const VEHICLE_TASK: u64 = 0xB160_382E_3F59_FF92;
const CAR_MODEL: u64 = 0x2C2A_ED8C_DC20_8C27;
/// How many times a script camera the title dropped is made again before
/// the route stops.
const CAMERA_REMAKES: u32 = 3;
const SPAWN_WAIT: Duration = Duration::from_secs(30);

/// The script thread election (frames).
const ELECT_FRAMES: i64 = 60;
const LOST_FRAMES: i64 = 90;
/// How high the player is held over the start while its ground streams in.
const HOLD_Z: f32 = 300.0;
/// The time constant of the flight's ground-follow smoothing, in seconds.
const GROUND_SMOOTH: f32 = 0.33;
/// From the player's first appearance to the route's setup.
const SETTLE: Duration = Duration::from_secs(15);
/// The longest the start waits for the ground to stream in (under Proton
/// the corner's collision took 43 s in one run and more than 60 s in
/// another).
const GROUND_WAIT: Duration = Duration::from_secs(180);

/// A path whose waypoints fly at most this high above the ground (m) is
/// low: its ground is looked for from just above the camera
/// ([`GROUND_PROBE_ABOVE`]), not from the sky, so what stands over it
/// (awnings, canopies, bridges) is not taken for the ground.
const LOW_FLIGHT: f32 = 8.0;
const GROUND_PROBE_ABOVE: f32 = 2.0;
/// How far behind a path camera (m) the hidden player goes along.
const PLAYER_BEHIND: f32 = 4.0;

/// The square's corner (x, y), the ground height the flight is measured
/// from where the ground has not streamed in yet, the side in metres, the
/// speed in m/s and the height above the ground.
const CORNER: (f32, f32) = (-2600.0, -1000.0);
const REFERENCE_GROUND: f32 = scene::DEFAULT_REFERENCE;
const SIDE: f32 = 2400.0;
const SPEED: f32 = 30.0;
const UP: f32 = 40.0;

/// The showcase scenes built in (`LARP_BENCH_ROUTE=<section>`), in the
/// scene file format; `LARP_BENCH_SCENE_FILE` may replace any of them.
const SHOWCASES: &str = include_str!("benchroute/showcases.ini");

/// `downtown`: noon, clear, round the square at 30 m/s, 40 m up, the
/// camera sweeping 60 degrees each way every 6 s along the leg.
fn downtown() -> Scene {
    let (x0, y0) = CORNER;
    let corner = |dx: f32, dy: f32| Waypoint {
        x: x0 + dx,
        y: y0 + dy,
        z: UP,
        speed: SPEED,
        hold: 0.0,
    };
    Scene {
        name: "downtown".into(),
        about: format!(
            "corner {x0:.0} {y0:.0}, {SIDE:.0} m square, {UP:.0} m up, {SPEED:.0} m/s, a lap about {:.0} s",
            4.0 * SIDE / SPEED
        ),
        clock: (12, 0),
        weather: "sunny".into(),
        spawn: CORNER,
        path: vec![
            corner(0.0, 0.0),
            corner(SIDE, 0.0),
            corner(SIDE, SIDE),
            corner(0.0, SIDE),
        ],
        heights: Heights::Ground {
            reference: REFERENCE_GROUND,
        },
        look: Look::Travel,
        yaw: 0.0,
        pitch: Some(scene::DEFAULT_PITCH),
        sweep: (60f32.to_radians(), 6.0),
        hold: None,
        cinema: Box::new(Cinema {
            camera: Camera::Path {
                smooth: scene::DEFAULT_SMOOTH,
            },
            subject: Subject::Player,
            ..Cinema::default()
        }),
    }
}

/// The built-in scene called `name` (case ignored).
fn builtin(name: &str) -> Option<Scene> {
    if name.eq_ignore_ascii_case("downtown") {
        return Some(downtown());
    }
    let showcases =
        scene::parse_file(SHOWCASES, "showcases").expect("the built-in showcases parse");
    showcases
        .into_iter()
        .find(|s| s.name.eq_ignore_ascii_case(name))
}

/// The routes `LARP_BENCH_ROUTE` takes without a scene file.
fn builtin_names() -> Vec<String> {
    let mut names = vec!["downtown".to_owned()];
    names.extend(
        scene::parse_file(SHOWCASES, "showcases")
            .expect("the built-in showcases parse")
            .into_iter()
            .map(|s| s.name),
    );
    names.push("scout".into());
    names
}

/// Where the downtown flight is `seconds` after it started: (x, y), the
/// heading, and the laps completed. Corner, then +x, +y, back -x, -y.
#[cfg(test)]
fn flight_at(seconds: f32) -> ((f32, f32), f32, u32) {
    let p = downtown().pose(seconds);
    (p.at, p.travel, p.laps)
}

/// The downtown camera's sweep (radians, relative to the heading)
/// `seconds` into the flight: +-60 degrees over a 6 s period.
#[cfg(test)]
fn sweep(seconds: f32) -> f32 {
    scene::sweep_of(60f32.to_radians(), 6.0, seconds)
}

/// The downtown flight's height over the smoothed ground (none yet: the
/// reference height).
#[cfg(test)]
fn height(ground: Option<f32>) -> f32 {
    let at = downtown().pose(0.0);
    downtown().height(&at, ground)
}

/// What the route does.
#[derive(Debug)]
enum Route {
    Fly(Scene),
    /// Changes nothing; logs the player's place for writing scenes.
    Scout,
}

/// The route asked for by `LARP_BENCH_ROUTE` and `LARP_BENCH_SCENE_FILE`
/// (its name and text, or why it could not be read): `Ok(None)` neither
/// set, else the scene file's scene of that name, a built-in of that
/// name, or the file's one scene when no name is given.
fn chosen(
    route: Option<&str>,
    file: Option<(&str, Result<String, String>)>,
) -> Result<Option<Route>, String> {
    let route = route.map(str::trim).filter(|r| !r.is_empty());
    let from_file = match file {
        None => None,
        Some((name, text)) => {
            let text = text.map_err(|e| format!("LARP_BENCH_SCENE_FILE {name} not read: {e}"))?;
            let stem = std::path::Path::new(name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("scene");
            Some(
                scene::parse_file(&text, stem)
                    .map_err(|e| format!("LARP_BENCH_SCENE_FILE {name}: {e}"))?,
            )
        }
    };
    let Some(route) = route else {
        return match from_file {
            None => Ok(None),
            Some(mut scenes) if scenes.len() == 1 => Ok(Some(Route::Fly(scenes.remove(0)))),
            Some(scenes) => Err(format!(
                "the scene file has {} scenes ({}); name one with LARP_BENCH_ROUTE",
                scenes.len(),
                scenes
                    .iter()
                    .map(|s| s.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        };
    };
    if let Some(s) = from_file
        .into_iter()
        .flatten()
        .find(|s| s.name.eq_ignore_ascii_case(route))
    {
        return Ok(Some(Route::Fly(s)));
    }
    if route.eq_ignore_ascii_case("scout") {
        return Ok(Some(Route::Scout));
    }
    builtin(route).map(|s| Some(Route::Fly(s))).ok_or_else(|| {
        format!(
            "{route:?} is not a route (the routes are {})",
            builtin_names().join(", ")
        )
    })
}

/// The route named by `LARP_BENCH_ROUTE` alone.
#[cfg(test)]
fn asked(value: Option<&str>) -> Result<Option<Route>, String> {
    chosen(value, None)
}

/// `LARP_BENCH_FRAME_LOCK=<fps>`: the flight's clock is the game's frame
/// count over `fps` instead of the wall clock, so the n-th frame after the
/// start shows the same place on every run however fast it renders.
fn frame_lock() -> Option<f32> {
    static FPS: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *FPS.get_or_init(|| {
        std::env::var("LARP_BENCH_FRAME_LOCK")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|f: &f32| (1.0..=1000.0).contains(f))
    })
}

/// With a frame lock: the game and presented frame are logged every this
/// many game frames, to match captured frames (numbered by presents) to
/// the flight's frames.
const FRAME_MARK: i64 = 300;

/// The route in force, set once at install.
static ROUTE: std::sync::OnceLock<Route> = std::sync::OnceLock::new();

fn flying() -> Option<&'static Scene> {
    match ROUTE.get() {
        Some(Route::Fly(s)) => Some(s),
        _ => None,
    }
}

static BASE: AtomicUsize = AtomicUsize::new(0);
static SIZE: AtomicUsize = AtomicUsize::new(0);
static TICKING: AtomicBool = AtomicBool::new(false);
/// Setup has begun to change the world (time, weather, invincibility,
/// position).
static SETUP_BEGAN: AtomicBool = AtomicBool::new(false);
/// The route ended: the hook only passes calls on.
static DONE: AtomicBool = AtomicBool::new(false);
static LAST_FRAME: AtomicI64 = AtomicI64::new(-1);
static STATE: Mutex<Option<Driver>> = Mutex::new(None);
/// Where the last fault caught by the guard was.
static FAULT_AT: AtomicUsize = AtomicUsize::new(0);
/// The route's script camera (-1: none), to be put away when it stops.
static CAMERA: AtomicI64 = AtomicI64::new(-1);
/// The player's own vehicle taken by the route, given back when it stops.
static KEPT: Mutex<Option<Entity>> = Mutex::new(None);
/// The player was hidden for a path camera (shown again at the end).
static HIDDEN: AtomicBool = AtomicBool::new(false);
/// The streaming focus was put on a path camera (cleared at the end).
static FOCUSED: AtomicBool = AtomicBool::new(false);
/// `scout` also logs the model key of the player's vehicle (its natives checked).
static SCOUT_MODELS: AtomicBool = AtomicBool::new(false);

/// Clears [`TICKING`] on every exit, a Rust unwind out of the step included.
struct Ticking;

impl Drop for Ticking {
    fn drop(&mut self) {
        TICKING.store(false, std::sync::atomic::Ordering::Release);
    }
}

// The guard: `larp_route_guard(f, a, b, out)` calls `f(a, b)`, stores its
// rax in `*out` and returns 0; an exception in `f` that nothing below
// handles reaches `larp_route_except`, which unwinds to the landing with the
// exception code in eax (what `__try`/`__except` does in C).
std::arch::global_asm!(
    ".globl larp_route_guard",
    ".globl larp_route_landing",
    ".def larp_route_guard",
    ".scl 2",
    ".type 32",
    ".endef",
    ".seh_proc larp_route_guard",
    "larp_route_guard:",
    "push rbx",
    ".seh_pushreg rbx",
    "sub rsp, 32",
    ".seh_stackalloc 32",
    ".seh_endprologue",
    ".seh_handler larp_route_except, @except",
    "mov rbx, r9",
    "mov rax, rcx",
    "mov rcx, rdx",
    "mov rdx, r8",
    "call rax",
    "mov qword ptr [rbx], rax",
    "xor eax, eax",
    "larp_route_landing:",
    "add rsp, 32",
    "pop rbx",
    "ret",
    ".seh_endproc",
);

unsafe extern "system" {
    fn larp_route_guard(f: usize, a: usize, b: usize, out: *mut u64) -> u32;
    fn larp_route_landing();
}

/// The guard's exception handler (an x64 language handler).
#[unsafe(no_mangle)]
unsafe extern "system" fn larp_route_except(
    record: *mut EXCEPTION_RECORD,
    frame: *mut core::ffi::c_void,
    context: *mut CONTEXT,
    _dispatcher: *mut core::ffi::c_void,
) -> i32 {
    // EXCEPTION_UNWINDING | EXCEPTION_EXIT_UNWIND | EXCEPTION_TARGET_UNWIND
    // | EXCEPTION_COLLIDED_UNWIND: an unwind passing through, not ours to take.
    const UNWIND: u32 = 0x66;
    // SAFETY: the system passes the exception being dispatched.
    let (flags, code, at) = unsafe {
        (
            (*record).ExceptionFlags,
            (*record).ExceptionCode as u32,
            (*record).ExceptionAddress as usize,
        )
    };
    if flags & UNWIND != 0 {
        return 1; // ExceptionContinueSearch
    }
    FAULT_AT.store(at, Relaxed);
    // SAFETY: unwinds to the guard's own frame (`frame` is its establisher
    // frame) and resumes at its landing with the code as its result, as
    // `__C_specific_handler` does for `__except`. Does not return.
    unsafe {
        RtlUnwindEx(
            frame,
            larp_route_landing as *const core::ffi::c_void,
            record,
            code as usize as *const core::ffi::c_void,
            context,
            std::ptr::null(),
        );
    }
    1
}

/// A fault in a guarded call: the exception code.
#[derive(Clone, Copy, Debug)]
struct Fault(u32);

/// Calls `f(a, b)` under the guard.
///
/// # Safety
/// `f` is a function taking two integer arguments, callable here.
unsafe fn guarded(f: usize, a: usize, b: usize) -> Result<u64, Fault> {
    let mut out = 0u64;
    // SAFETY: forwarded from the caller; `out` lives across the call.
    match unsafe { larp_route_guard(f, a, b, &mut out) } {
        0 => Ok(out),
        code => Err(Fault(code)),
    }
}

/// What a native handler is given.
#[repr(C)]
struct NativeContext {
    args: *mut u64,
    ret: *mut u64,
    argc: i32,
    retc: i32,
}

/// The id the handler at `at` writes in its cold block, if it has the
/// usual shape.
///
/// # Safety
/// `at` and the 0x50 bytes after it are mapped code in the image of `size`
/// bytes at `base`; its cold block is checked separately before it is read.
unsafe fn handler_id(base: usize, size: usize, at: usize) -> Option<u64> {
    let image_end = base.checked_add(size)?;
    if at < base || at.checked_add(0x50)? > image_end {
        return None;
    }
    // SAFETY: as the caller promises, and checked above.
    let code = unsafe { std::slice::from_raw_parts(at as *const u8, 0x50) };
    let o = code
        .windows(4)
        .position(|w| w == [0x83, 0x79, 0x10, 0x00])?;
    let mut cold = None;
    for k in o + 4..(o + 16).min(code.len() - 6) {
        if code[k] == 0x78 {
            cold = Some(at as isize + k as isize + 2 + code[k + 1] as i8 as isize);
            break;
        }
        if code[k] == 0x0f && code[k + 1] == 0x88 {
            let rel = i32::from_le_bytes([code[k + 2], code[k + 3], code[k + 4], code[k + 5]]);
            cold = Some(at as isize + k as isize + 6 + rel as isize);
            break;
        }
    }
    let cold = cold? as usize;
    if cold < base || cold.checked_add(24)? > image_end {
        return None;
    }
    let mut block = [0u8; 24];
    if !read_bytes(cold as u64, &mut block) {
        return None;
    }
    (0..14)
        .find(|&k| matches!(block[k], 0x48 | 0x49) && (0xb8..=0xbf).contains(&block[k + 1]))
        .map(|k| {
            let mut id = [0u8; 8];
            id.copy_from_slice(&block[k + 2..k + 10]);
            u64::from_le_bytes(id)
        })
}

/// Why the route stops.
#[derive(Debug)]
enum RouteError {
    Fault(&'static str, Fault),
    Failed(String),
}

impl std::fmt::Display for RouteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RouteError::Fault(name, Fault(code)) => {
                write!(
                    f,
                    "{name} faulted (exception {code:#010x} at {:#x})",
                    FAULT_AT.load(Relaxed)
                )
            }
            RouteError::Failed(why) => f.write_str(why),
        }
    }
}

type Step<T> = Result<T, RouteError>;

/// Calls a native: `args` its cells; the first result cells back. A call
/// to PLAYER_PED_ID goes through the hook, which passes it on (the step
/// holds [`TICKING`]).
fn call(n: Native, args: &[u64]) -> Step<[u64; 4]> {
    let handler = BASE.load(Relaxed) + n.rva;
    let mut cells = [0u64; 32];
    cells[..args.len()].copy_from_slice(args);
    let mut ret = [0u64; 16];
    let mut ctx = NativeContext {
        args: cells.as_mut_ptr(),
        ret: ret.as_mut_ptr(),
        argc: args.len() as i32,
        retc: 4,
    };
    // SAFETY: a handler checked at start to be this native's; the context
    // and its cells live across the call.
    unsafe { guarded(handler, &mut ctx as *mut NativeContext as usize, 0) }
        .map_err(|f| RouteError::Fault(n.name, f))?;
    Ok([ret[0], ret[1], ret[2], ret[3]])
}

/// A script entity reference (two cells); all zero is none.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Entity([u64; 2]);

impl Entity {
    fn valid(self) -> bool {
        self.0 != [0, 0]
    }
}

fn f(v: f32) -> u64 {
    u64::from(v.to_bits())
}

fn int(v: i32) -> u64 {
    u64::from(v as u32)
}

fn flag(v: bool) -> u64 {
    u64::from(v)
}

/// A vector: x and y in the first cell, z in the second.
fn vector(x: f32, y: f32, z: f32) -> [u64; 2] {
    [f(x) | f(y) << 32, f(z)]
}

/// The title's one-at-a-time hash of a lower-case name.
const fn joaat(name: &[u8]) -> u32 {
    let mut h = 0u32;
    let mut i = 0;
    while i < name.len() {
        h = h.wrapping_add(name[i].to_ascii_lowercase() as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

fn player() -> Step<Entity> {
    let r = call(PLAYER_PED_ID, &[])?;
    Ok(Entity([r[0], r[1]]))
}

/// The ground's height under (x, y), once it has streamed in.
fn ground_z(x: f32, y: f32) -> Step<Option<f32>> {
    ground_below(x, y, 1000.0)
}

/// From how long into the wait for the spawn's ground, and how far round
/// it (m), ground is looked for around the spawn as well as under it: some
/// places never give a ground under them (a probe that finds no ground
/// surface there; seen at the golf club's spawn and at (1968, 380) on
/// Shore Drive, 2 of 2 boots each) while the ground a few metres off has
/// streamed in.
const GROUND_AROUND_AFTER: Duration = Duration::from_secs(20);
const GROUND_AROUND: [f32; 3] = [15.0, 30.0, 60.0];
/// From when, how often and by how much the held player is lowered while
/// the ground streams in, and the least height above the reference ground.
const GROUND_LOWER_AFTER: Duration = Duration::from_secs(30);
const GROUND_LOWER_EVERY: Duration = Duration::from_secs(15);
const GROUND_LOWER_BY: f32 = 100.0;
const GROUND_LOWER_TO: f32 = 20.0;

/// The places looked at round (x, y): eight directions at each distance.
fn around(x: f32, y: f32) -> impl Iterator<Item = (f32, f32)> {
    GROUND_AROUND.into_iter().flat_map(move |r| {
        (0..8).map(move |k| {
            let a = k as f32 * std::f32::consts::FRAC_PI_4;
            (x + r * a.cos(), y + r * a.sin())
        })
    })
}

/// The ground at the spawn, or (after [`GROUND_AROUND_AFTER`]) the first
/// found round it (said in the log), its height taken for the spawn's.
fn ground_near(x: f32, y: f32, waited: Duration) -> Step<Option<f32>> {
    if let Some(z) = ground_z(x, y)? {
        return Ok(Some(z));
    }
    if waited < GROUND_AROUND_AFTER {
        return Ok(None);
    }
    for (px, py) in around(x, y) {
        if let Some(z) = ground_z(px, py)? {
            tracing::info!(
                "bench route: no ground under the spawn ({x:.0}, {y:.0}) after {} s; using the ground at ({px:.0}, {py:.0}), {:.0} m off, {z:.1} m",
                waited.as_secs(),
                (px - x).hypot(py - y)
            );
            return Ok(Some(z));
        }
    }
    Ok(None)
}

/// The highest ground under (x, y) below `from`.
fn ground_below(x: f32, y: f32, from: f32) -> Step<Option<f32>> {
    let mut z = 0f32;
    let mut normal = [0f32; 4];
    let v = vector(x, y, from);
    // The native writes through plain pointers (float*, vector*).
    let r = call(
        GET_GROUND_Z,
        &[
            v[0],
            v[1],
            &mut z as *mut f32 as u64,
            normal.as_mut_ptr() as u64,
        ],
    )?;
    Ok((r[0] & 0xff != 0).then_some(z))
}

fn set_invincible(e: Entity) -> Step<()> {
    call(SET_ENTITY_INVINCIBLE, &[e.0[0], e.0[1], flag(true)]).map(drop)
}

fn freeze(e: Entity, on: bool) -> Step<()> {
    call(FREEZE_ENTITY_POSITION, &[e.0[0], e.0[1], flag(on)]).map(drop)
}

fn teleport(e: Entity, x: f32, y: f32, z: f32) -> Step<()> {
    let v = vector(x, y, z);
    call(
        SET_ENTITY_COORDS_NO_OFFSET,
        &[e.0[0], e.0[1], v[0], v[1], 0, 0, 0, f(0.0)],
    )
    .map(drop)
}

/// The scene's time with the clock stopped, its weather held and no wanted
/// level, for the same light and the same streets on every run.
fn fix_time_and_weather(scene: &Scene) -> Step<()> {
    let (h, m) = scene.clock;
    set_time_and_weather(scene.clock, &scene.weather)?;
    call(SET_MAX_WANTED_LEVEL, &[int(0)])?;
    if scene.clock == (12, 0) && scene.weather == "sunny" {
        tracing::info!(
            "bench route: time 12:00 (clock paused), weather clear (held), no wanted level"
        );
    } else {
        tracing::info!(
            "bench route: time {h:02}:{m:02} (clock paused), weather {} (held), no wanted level",
            scene.weather
        );
    }
    Ok(())
}

/// The clock set and paused, the weather set at once and held.
fn set_time_and_weather((h, m): (u8, u8), weather: &str) -> Step<()> {
    call(
        SET_CLOCK_TIME,
        &[int(h.into()), int(m.into()), int(0), flag(false)],
    )?;
    call(PAUSE_CLOCK, &[flag(true), flag(false)])?;
    // instant, and held until CLEAR_WEATHER_TYPE_PERSIST
    call(
        SET_WEATHER_TYPE,
        &[
            u64::from(joaat(weather.as_bytes())),
            flag(true),
            flag(true),
            flag(false),
            f(0.0),
            flag(false),
            flag(false),
        ],
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Spawning
// ---------------------------------------------------------------------------

/// Whether `len` bytes at `at` are committed, readable memory.
fn readable(at: u64, len: usize) -> bool {
    if at < 0x10000 || at.checked_add(len as u64).is_none() {
        return false;
    }
    let mut page = at & !0xfff;
    while page < at + len as u64 {
        // SAFETY: a plain struct, all zero is valid.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query about an address; `info` is ours.
        let got = unsafe {
            VirtualQuery(
                page as *const _,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0
            || info.State != MEM_COMMIT
            || info.Protect & (PAGE_GUARD | PAGE_NOACCESS) != 0
            || info.Protect & 0xee == 0
        {
            return false;
        }
        page += 0x1000;
    }
    true
}

/// A value of the title's memory, if readable.
fn read<T: Copy>(at: u64) -> Option<T> {
    // SAFETY: committed and readable (checked just before).
    readable(at, size_of::<T>()).then(|| unsafe { (at as *const T).read_unaligned() })
}

fn read_bytes(at: u64, out: &mut [u8]) -> bool {
    if !readable(at, out.len()) {
        return false;
    }
    // SAFETY: committed and readable (checked just before).
    unsafe { std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), out.len()) };
    true
}

/// The title's TLS slot holding its per-thread block (found on a script
/// thread; -1 before).
static TLS_SLOT: AtomicI64 = AtomicI64::new(-1);

fn tls_array() -> u64 {
    let array: u64;
    // SAFETY: reads this thread's TLS array pointer from its TEB.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly)) };
    array
}

/// The title's TLS block of this thread: the slot whose block holds, at
/// +0x1478, a script context with its vtable in the title's image (and one
/// at +0x1470).
fn title_block() -> Option<u64> {
    let array = tls_array();
    let slot = TLS_SLOT.load(Relaxed);
    if slot >= 0 {
        return read::<u64>(array + slot as u64 * 8).filter(|b| *b != 0);
    }
    let base = BASE.load(Relaxed) as u64;
    let size = SIZE.load(Relaxed) as u64;
    for slot in 0..64u64 {
        let Some(block) = read::<u64>(array + slot * 8).filter(|b| *b != 0) else {
            continue;
        };
        let context = read::<u64>(block + 0x1478).filter(|c| *c != 0);
        let vtable = context.and_then(read::<u64>);
        let other = read::<u64>(block + 0x1470).filter(|c| *c != 0);
        if vtable.is_some_and(|v| v >= base && v < base + size) && other.is_some() {
            TLS_SLOT.store(slot as i64, Relaxed);
            tracing::info!(slot, "bench route: the title's TLS block found");
            return Some(block);
        }
    }
    None
}

/// The calling script program: `[block + 0x1478]->vtbl[4]()`.
fn current_program() -> Step<u64> {
    let fail = || RouteError::Failed("no script program on this thread".into());
    let block = title_block().ok_or_else(fail)?;
    let context = read::<u64>(block + 0x1478)
        .filter(|c| *c != 0)
        .ok_or_else(fail)?;
    let get = read::<u64>(context)
        .and_then(|vt| read::<u64>(vt + 4 * 8))
        .ok_or_else(fail)?;
    // SAFETY: the context's own method, called with it, as the title's task
    // builder does.
    unsafe { guarded(get as usize, context as usize, 0) }
        .map_err(|f| RouteError::Fault("the script context", f))
}

/// The calling program's token for a task type: its type ranges are 24-byte
/// entries {module, ?, first token, end} at program +0x148 (count at
/// +0x144); a module's 136-byte type records are at [module + 0x30], the
/// type's hash at +0x10 of each.
fn token_for(type_hash: u64) -> Step<u32> {
    let program = current_program()?;
    let none = || RouteError::Failed("no vehicle task type in this script program".into());
    let table = read::<u64>(program + 0x148).ok_or_else(none)?;
    let count = read::<u32>(program + 0x144).ok_or_else(none)?;
    let mut records = vec![0u8; 136 * 4096];
    for i in 0..count.min(64) {
        let entry = table + u64::from(i) * 24;
        let (Some(module), Some(first), Some(end)) = (
            read::<u64>(entry),
            read::<u32>(entry + 16),
            read::<u32>(entry + 20),
        ) else {
            continue;
        };
        let Some(recs) = read::<u64>(module + 0x30) else {
            continue;
        };
        let mut at = first;
        while at < end {
            let n = (end - at).min(4096);
            let buf = &mut records[..n as usize * 136];
            if !read_bytes(recs + u64::from(at - first) * 136, buf) {
                break;
            }
            if let Some(k) = buf
                .chunks_exact(136)
                .position(|r| r[0x10..0x18] == type_hash.to_le_bytes())
            {
                return Ok(at + k as u32);
            }
            at += n;
        }
    }
    Err(none())
}

/// Where a strong handle points now (the title's collector moves objects):
/// [block + 0x1470] -> [+0x1610] + slot * [+0x161C], each slot `object | 1
/// << 56`.
fn resolve_strong(handle: u32) -> Option<u64> {
    let context = read::<u64>(title_block()? + 0x1470)?;
    let slots = read::<u64>(context + 0x1610)?;
    let stride = read::<u32>(context + 0x161c)?;
    let v = read::<u64>(slots + u64::from((handle >> 4) & 0xff_ffff) * u64::from(stride))?;
    Some(v & 0x00ff_ffff_ffff_ffff)
}

/// A car being made: the create task, held strongly.
struct Spawning {
    /// The strong handle, if it is still ours to release.
    holder: Option<Box<[u64; 4]>>,
    since: Instant,
    /// The strong handle was released (or the task never got one).
    released: bool,
}

impl Drop for Spawning {
    fn drop(&mut self) {
        if !self.released {
            // A task still running stays held: releasing it corrupts the
            // heap, and the helper may still refer to the holder, so keep
            // both alive (a small leak) rather than free the box.
            if let Some(holder) = self.holder.take() {
                std::mem::forget(holder);
            }
        }
    }
}

/// Starts making a car of `model` at (x, y, z) facing `heading`.
fn spawn_car(model: u64, x: f32, y: f32, z: f32, heading: f32) -> Step<Spawning> {
    let token = token_for(VEHICLE_TASK)?;
    // The 96-byte block as the title's own calls fill it: model at +0x00, no
    // setup (-1) at +0x1C, position at +0x20, heading at +0x30, flags
    // 0x10100 at +0x38, -1.0f at +0x54; then the cancel token (0) and the
    // type token.
    let p = vector(x, y, z);
    let mut cells = [0u64; 14];
    cells[0] = model;
    cells[3] = 0xffff_ffff << 32;
    cells[4] = p[0];
    cells[5] = p[1];
    cells[6] = f(heading);
    cells[7] = 0x10100;
    cells[10] = 0xbf80_0000_0000_0000;
    cells[13] = u64::from(token);
    let task = call(CREATE_VEHICLE, &cells)?[0];
    let mut holder = Box::new([0u64; 4]);
    let base = BASE.load(Relaxed);
    if !readable(task, 0x40) {
        return Err(RouteError::Failed(
            "the vehicle create native gave no task".into(),
        ));
    }
    // SAFETY: the title's strong-handle helper, with a holder of ours and
    // the task the create native returned.
    if let Err(f) = unsafe { guarded(base + PIN, holder.as_mut_ptr() as usize, task as usize) } {
        // The helper may have written a handle before it faulted; keep the
        // holder alive rather than free memory the title might still mean.
        std::mem::forget(holder);
        return Err(RouteError::Fault("holding the create task", f));
    }
    if holder[0] as u32 == 0 {
        return Err(RouteError::Failed(
            "the vehicle create task could not be held".into(),
        ));
    }
    Ok(Spawning {
        holder: Some(holder),
        since: Instant::now(),
        released: false,
    })
}

impl Spawning {
    /// The car, once made. Task layout: status byte +0x12 (5 done), +0x20
    /// error (0 when none), +0x28 the entity reference.
    fn poll(&mut self) -> Step<Option<Entity>> {
        let mut q = [0u64; 8];
        let done = self
            .holder
            .as_ref()
            .and_then(|holder| resolve_strong(holder[0] as u32))
            .is_some_and(|at| {
                // SAFETY: plain bytes; the array is ours.
                let bytes =
                    unsafe { std::slice::from_raw_parts_mut(q.as_mut_ptr().cast::<u8>(), 64) };
                read_bytes(at, bytes) && (q[2] >> 16) & 0xff == 5
            });
        if !done {
            if self.since.elapsed() > SPAWN_WAIT {
                return Err(RouteError::Failed(format!(
                    "the car was not made in {} s",
                    SPAWN_WAIT.as_secs()
                )));
            }
            return Ok(None);
        }
        let base = BASE.load(Relaxed);
        let Some(holder) = self.holder.as_mut() else {
            return Err(RouteError::Failed(
                "the vehicle create task lost its holder".into(),
            ));
        };
        // SAFETY: the title's release helper, with our holder; only once the
        // task is done (an early release corrupted the heap).
        unsafe { guarded(base + UNPIN, holder.as_mut_ptr() as usize, 0) }
            .map_err(|f| RouteError::Fault("releasing the create task", f))?;
        self.released = true;
        if q[4] != 0 {
            return Err(RouteError::Failed("the title refused the car".into()));
        }
        let car = Entity([q[5], q[6]]);
        if !car.valid() {
            return Err(RouteError::Failed("the vehicle create gave none".into()));
        }
        Ok(Some(car))
    }
}

// ---------------------------------------------------------------------------
// The route
// ---------------------------------------------------------------------------

enum Phase {
    /// Until the player is in the world.
    WaitPlayer,
    /// The settling time after it.
    Settle(Instant),
    /// The route's first steps.
    Setup,
    /// The player held at the spawn until the ground loads.
    Ground(Instant),
    /// The car being made at the spawn.
    Spawn(Spawning),
    Fly(Flight),
    /// `scout`: the player's place logged now and then; nothing changed.
    Scout(Scouting),
    Stopped,
}

struct Flight {
    scene: &'static Scene,
    mover: Entity,
    start: Instant,
    /// The game frame the flight started at, and the last frame stepped.
    start_frame: i64,
    last_frame: i64,
    /// The last frame's time, for time-based ground smoothing.
    last: Instant,
    /// The smoothed ground height (none until first found).
    ground: Option<f32>,
    laps: u32,
    /// The scene's script camera, if it has one.
    camera: Option<ScriptCamera>,
    /// The clock last set by a timelapse.
    clock: Option<(u8, u8, u8)>,
    /// A held clock sweep has reached its end (logged once).
    swept: bool,
    /// A path camera's last eye, for the streaming focus's velocity.
    eye: Option<(f32, f32, f32)>,
    /// The pre-roll is over (and what follows it done).
    rolled: bool,
    /// The area round the camera is to be cleared where it next stands
    /// (`LARP_BENCH_POPULATION=off`).
    clear_pending: bool,
    /// A tour's stop, its ground once found, the GPU profiles it has asked
    /// for (bits 1..), the frames it has asked to be captured, and the
    /// tour's end.
    stop: Option<usize>,
    stop_ground: Option<f32>,
    asked: u8,
    shots: u8,
    toured: bool,
}

/// The consecutive game frames a tour stop captures, each saved as
/// `<stop>-g<flight frame>.png`.
const TOUR_FRAMES: u8 = 4;
/// Seconds before a tour stop's end its frames are captured, and its GPU
/// profiles asked for (one each, spaced so each is read back before the next).
const TOUR_CAPTURE_LEFT: f32 = 9.0;
const TOUR_PROFILES_LEFT: [f32; 3] = [7.0, 4.5, 2.0];

/// A scene's script camera while the flight runs.
struct ScriptCamera {
    handle: i32,
    /// Rendered through, and the game frame it was last asked to be.
    shown: Option<i64>,
    /// Times made again after the title dropped it.
    remakes: u32,
    /// The title took the picture back at least once (logged once).
    retaken: bool,
}

/// The vehicle `ped` is in or entering, if any.
fn vehicle_of(ped: Entity) -> Step<Option<Entity>> {
    let r = call(GET_VEHICLE_PED_IS_USING, &[ped.0[0], ped.0[1], flag(false)])?;
    let v = Entity([r[0], r[1]]);
    Ok(v.valid().then_some(v))
}

fn cam_exists(handle: i32) -> Step<bool> {
    Ok(call(DOES_CAM_EXIST, &[int(handle)])?[0] & 0xff != 0)
}

fn render_script_cams(on: bool) -> Step<()> {
    call(
        RENDER_SCRIPT_CAMS,
        &[
            flag(on),
            flag(false),
            int(0),
            flag(true),
            flag(false),
            int(0),
        ],
    )
    .map(drop)
}

/// Makes the scene's script camera (not yet rendered through).
fn make_camera(cinema: &Cinema) -> Step<i32> {
    let handle =
        call(CREATE_CAMERA, &[u64::from(cinema.camera_type), flag(true)])?[0] as u32 as i32;
    if handle < 0 || !cam_exists(handle)? {
        return Err(RouteError::Failed(format!(
            "the title made no script camera of type {:#010x} (CREATE_CAMERA gave {handle}); try another camera_type",
            cinema.camera_type
        )));
    }
    CAMERA.store(i64::from(handle), Relaxed);
    if let Some(fov) = cinema.fov {
        call(SET_CAM_FOV, &[int(handle), f(fov)])?;
    }
    Ok(handle)
}

/// Gives the picture back to the game's camera and drops the route's
/// script camera, ignoring errors (as [`release_player`]).
fn camera_off() {
    let handle = CAMERA.swap(-1, Relaxed);
    if handle < 0 {
        return;
    }
    let _ = render_script_cams(false);
    let _ = call(DESTROY_CAM, &[int(handle as i32), flag(false)]);
}

/// How often (flight frames) the camera's place and a hash of it are logged.
const CAM_LOG_FRAMES: i64 = 30;

/// Re-asks a script camera the title stopped rendering through at most
/// this often (game frames).
const CAMERA_RETRY_FRAMES: i64 = 30;

struct Driver {
    phase: Phase,
    /// The elected script thread, and the frame it was last seen.
    chosen: Option<(i64, i64)>,
    election: Option<(i64, Vec<(i64, i64, i64)>)>,
    /// The flight has started.
    started: bool,
    /// The elected thread ended after setup began.
    thread_lost: bool,
    /// The last step the held player was lowered by while the ground
    /// streamed in.
    lowered: Option<u32>,
}

impl Driver {
    fn new() -> Driver {
        Driver {
            phase: Phase::WaitPlayer,
            chosen: None,
            election: None,
            started: false,
            thread_lost: false,
            lowered: None,
        }
    }

    /// Whether `thread` is the one to step in, at `frame`: the thread
    /// calling on the most of 60 frames; another is elected if it stops
    /// before setup, and the route stops if it stops after.
    fn elected(&mut self, frame: i64, thread: i64, setup_began: bool) -> bool {
        if let Some((id, seen)) = self.chosen {
            if thread == id {
                self.chosen = Some((id, frame));
                return true;
            }
            if frame - seen < LOST_FRAMES {
                return false;
            }
            if self.started || setup_began {
                self.thread_lost = true;
                return false;
            }
            tracing::info!(
                thread = id,
                "bench route: the script thread stopped; electing another"
            );
            self.chosen = None;
        }
        let (start, seen) = self.election.get_or_insert_with(|| (frame, Vec::new()));
        match seen.iter_mut().find(|s| s.0 == thread) {
            Some(s) if s.2 != frame => {
                s.1 += 1;
                s.2 = frame;
            }
            Some(_) => {}
            None => seen.push((thread, 1, frame)),
        }
        if frame - *start < ELECT_FRAMES {
            return false;
        }
        let best = seen
            .iter()
            .max_by(|x, y| x.1.cmp(&y.1).then(y.0.cmp(&x.0)))
            .map(|s| (s.0, s.1));
        let span = frame - *start;
        let threads = seen.len();
        self.election = None;
        let Some((id, frames)) = best else {
            return false;
        };
        self.chosen = Some((id, frame));
        tracing::info!(
            thread = id,
            frames,
            of = span,
            threads,
            "bench route: runs in this script thread"
        );
        id == thread
    }

    fn step(&mut self, frame: i64) -> Step<()> {
        let Some(scene) = flying() else {
            return self.scout_step();
        };
        let name = scene.name.as_str();
        let phase = std::mem::replace(&mut self.phase, Phase::Stopped);
        self.phase = match phase {
            Phase::WaitPlayer => {
                if player()?.valid() {
                    tracing::info!(
                        "bench route: {name}: the player is in the world; setup starts in {} s",
                        SETTLE.as_secs()
                    );
                    Phase::Settle(Instant::now())
                } else {
                    Phase::WaitPlayer
                }
            }
            Phase::Settle(since) if since.elapsed() < SETTLE => Phase::Settle(since),
            Phase::Settle(_) => {
                SETUP_BEGAN.store(true, Relaxed);
                Phase::Setup
            }
            Phase::Setup => {
                fix_time_and_weather(scene)?;
                let me = player()?;
                set_invincible(me)?;
                let (x, y) = scene.spawn;
                let kept = match scene.cinema.subject {
                    Subject::CurrentVehicle => {
                        let kept = vehicle_of(me)?;
                        match kept {
                            Some(_) => tracing::info!(
                                "bench route: {name}: the player's own vehicle is the subject"
                            ),
                            None => tracing::info!(
                                "bench route: {name}: the player is in no vehicle; a car is made instead"
                            ),
                        }
                        kept
                    }
                    _ => None,
                };
                *KEPT.lock().unwrap_or_else(|e| e.into_inner()) = kept;
                // Held at the spawn while the area streams in (the player in
                // its vehicle, with it); the collision is asked for each
                // frame until the ground is found.
                let lifted = kept.unwrap_or(me);
                freeze(lifted, true)?;
                teleport(lifted, x, y, HOLD_Z)?;
                tracing::info!(
                    "bench route: {name}: waiting for the ground at ({x:.0}, {y:.0}) to load"
                );
                Phase::Ground(Instant::now())
            }
            Phase::Ground(since) => {
                let (x, y) = scene.spawn;
                let v = vector(x, y, HOLD_Z - 200.0);
                call(REQUEST_COLLISION_AT_COORD, &[v[0], v[1]])?;
                match ground_near(x, y, since.elapsed())? {
                    Some(z) => {
                        let loaded = since.elapsed().as_secs_f32();
                        let me = player()?;
                        let kept = *KEPT.lock().unwrap_or_else(|e| e.into_inner());
                        let ready = match (kept, scene.cinema.subject) {
                            (Some(vehicle), _) => Some(vehicle),
                            (None, Subject::Player) => Some(me),
                            (None, _) => None,
                        };
                        if let Some(mover) = ready {
                            tracing::info!(
                                "bench route: {name}: the ground loaded in {loaded:.0} s"
                            );
                            teleport(mover, x, y, z + 1.0)?;
                            let flight = start_flight(scene, mover, frame)?;
                            self.started = true;
                            Phase::Fly(flight)
                        } else {
                            tracing::info!(
                                "bench route: {name}: the ground loaded in {loaded:.0} s; the car is being made"
                            );
                            // The player beside the spawn, the car on it.
                            teleport(me, x + 3.0, y, z + 1.0)?;
                            freeze(me, false)?;
                            let model = scene.cinema.car_model.unwrap_or(CAR_MODEL);
                            Phase::Spawn(spawn_car(model, x, y, z + 0.5, 0.0)?)
                        }
                    }
                    None if since.elapsed() > GROUND_WAIT => {
                        return Err(RouteError::Failed(format!(
                            "the ground at the {} did not load in {} s",
                            if name == "downtown" {
                                "corner"
                            } else {
                                "spawn"
                            },
                            GROUND_WAIT.as_secs()
                        )));
                    }
                    None => {
                        self.nudge_streaming(scene, since.elapsed())?;
                        Phase::Ground(since)
                    }
                }
            }
            Phase::Spawn(mut spawning) => match spawning.poll()? {
                None => Phase::Spawn(spawning),
                Some(car) => {
                    let me = player()?;
                    call(
                        SET_PED_INTO_VEHICLE,
                        &[me.0[0], me.0[1], car.0[0], car.0[1], int(-1)],
                    )?;
                    let flight = start_flight(scene, car, frame)?;
                    self.started = true;
                    Phase::Fly(flight)
                }
            },
            Phase::Fly(mut flight) => {
                flight.step(frame)?;
                Phase::Fly(flight)
            }
            Phase::Scout(_) | Phase::Stopped => Phase::Stopped,
        };
        Ok(())
    }

    /// While the spawn's ground has not streamed in: the title's streaming
    /// focus is put on the spawn at street level (a path camera's scenes
    /// have the native), and from [`GROUND_LOWER_AFTER`] the held player is
    /// lowered by steps, to [`GROUND_LOWER_TO`] m above the reference
    /// ground. Held 300 m up, the title streamed nothing more under it in
    /// some boots (3 of 7 of one showcase group, the same spawn loading in
    /// 12 to 24 s in the other 4).
    fn nudge_streaming(&mut self, scene: &Scene, waited: Duration) -> Step<()> {
        let (x, y) = scene.spawn;
        if matches!(scene.cinema.camera, Camera::Path { .. }) {
            let at = vector(x, y, scene::DEFAULT_REFERENCE + 2.0);
            let still = vector(0.0, 0.0, 0.0);
            call(SET_FOCUS_POS_AND_VEL, &[at[0], at[1], still[0], still[1]])?;
            FOCUSED.store(true, Relaxed);
        }
        let step = (waited.saturating_sub(GROUND_LOWER_AFTER).as_secs()
            / GROUND_LOWER_EVERY.as_secs()) as u32;
        if waited >= GROUND_LOWER_AFTER && self.lowered != Some(step) {
            self.lowered = Some(step);
            let z = (HOLD_Z - GROUND_LOWER_BY * (step + 1) as f32)
                .max(scene::DEFAULT_REFERENCE + GROUND_LOWER_TO);
            let me = player()?;
            let lifted = KEPT.lock().unwrap_or_else(|e| e.into_inner()).unwrap_or(me);
            teleport(lifted, x, y, z)?;
            tracing::info!(
                "bench route: {}: no ground at ({x:.0}, {y:.0}) after {} s; the held player lowered to {z:.0} m",
                scene.name,
                waited.as_secs()
            );
        }
        Ok(())
    }

    /// `scout`: once the player is in the world, its place now and then.
    fn scout_step(&mut self) -> Step<()> {
        let phase = std::mem::replace(&mut self.phase, Phase::Stopped);
        self.phase = match phase {
            Phase::WaitPlayer => {
                if player()?.valid() {
                    tracing::info!(
                        "bench route: scout: the player's place every {} s when it moved (nothing in the world is changed); lines are ready for a scene file",
                        SCOUT_EVERY.as_secs()
                    );
                    Phase::Scout(Scouting::default())
                } else {
                    Phase::WaitPlayer
                }
            }
            Phase::Scout(mut scouting) => {
                scouting.step()?;
                Phase::Scout(scouting)
            }
            _ => Phase::Stopped,
        };
        Ok(())
    }
}

/// How often `scout` looks.
const SCOUT_EVERY: Duration = Duration::from_secs(2);

#[derive(Default)]
struct Scouting {
    last: Option<Instant>,
    /// The last place and heading logged.
    logged: Option<(f32, f32, f32, f32)>,
    /// The model of the player's vehicle last logged (0: on foot).
    model: u64,
}

impl Scouting {
    fn step(&mut self) -> Step<()> {
        if self.last.is_some_and(|t| t.elapsed() < SCOUT_EVERY) {
            return Ok(());
        }
        self.last = Some(Instant::now());
        let me = player()?;
        if !me.valid() {
            return Ok(());
        }
        let r = call(GET_ENTITY_COORDS, &[me.0[0], me.0[1], flag(false)])?;
        let (x, y, z) = (
            f32::from_bits(r[0] as u32),
            f32::from_bits((r[0] >> 32) as u32),
            f32::from_bits(r[1] as u32),
        );
        let h = f32::from_bits(call(GET_ENTITY_HEADING, &[me.0[0], me.0[1]])?[0] as u32);
        if ![x, y, z, h].iter().all(|v| v.is_finite()) {
            return Ok(());
        }
        let moved = self.logged.is_none_or(|(lx, ly, lz, lh)| {
            (x - lx).hypot(y - ly) > 2.0 || (z - lz).abs() > 2.0 || (h - lh).abs() > 5.0
        });
        if !moved {
            return Ok(());
        }
        self.logged = Some((x, y, z, h));
        let ground = ground_z(x, y)?;
        let above = ground.map_or(String::from("ground not loaded"), |g| {
            format!("{:.1} m above the ground", z - g)
        });
        tracing::info!(
            "bench route: scout: at {x:.1}, {y:.1}, {z:.1} heading {h:.0} ({above}); `waypoint = {x:.1}, {y:.1}, {z:.1}, 5` (heights = absolute), `look = heading {h:.0}`"
        );
        if SCOUT_MODELS.load(Relaxed) {
            let model = match vehicle_of(me)? {
                Some(v) => call(GET_ENTITY_MODEL, &[v.0[0], v.0[1]])?[0],
                None => 0,
            };
            if model != self.model {
                self.model = model;
                if model != 0 {
                    tracing::info!(
                        "bench route: scout: in a vehicle of model {model:#018x}; `car_model = {model:#018x}`"
                    );
                }
            }
        }
        Ok(())
    }
}

/// The flight's start: `mover` made invincible, without collision and
/// frozen in place; then moved each frame.
fn start_flight(scene: &'static Scene, mover: Entity, frame: i64) -> Step<Flight> {
    set_invincible(mover)?;
    call(
        SET_ENTITY_COLLISION,
        &[
            mover.0[0],
            mover.0[1],
            flag(false),
            flag(false),
            flag(false),
        ],
    )?;
    freeze(mover, true)?;
    if matches!(scene.cinema.camera, Camera::Path { .. }) {
        call(SET_ENTITY_VISIBLE, &[mover.0[0], mover.0[1], flag(false)])?;
        HIDDEN.store(true, Relaxed);
        tracing::info!(
            "bench route: {}: the player is hidden and goes along {PLAYER_BEHIND} m behind the camera; no car is made",
            scene.name
        );
    }
    let camera = if scene.cinema.camera.detached() {
        let handle = make_camera(&scene.cinema)?;
        tracing::info!(
            camera = handle,
            "bench route: {}: a {} script camera{}",
            scene.name,
            scene.cinema.camera.mode(),
            match scene.cinema.fov {
                Some(fov) => format!(", fov {fov}"),
                None => String::new(),
            }
        );
        Some(ScriptCamera {
            handle,
            shown: None,
            remakes: 0,
            retaken: false,
        })
    } else {
        None
    };
    tracing::info!("bench route: {}: start ({})", scene.name, scene.about);
    let held = hold().or(scene.hold);
    tracing::info!(
        game_frame = frame,
        presented_frame = larp_gpu::queue::presented(),
        lap_s = scene.lap(),
        "bench route: {}: clock {}{}",
        scene.name,
        match frame_lock() {
            Some(fps) => format!("locked to game frames at {fps} fps"),
            None => "wall time".into(),
        },
        match held {
            Some(t) => format!(", held at {t} s of the lap"),
            None => String::new(),
        }
    );
    let now = Instant::now();
    Ok(Flight {
        scene,
        mover,
        start: now,
        start_frame: frame,
        last_frame: frame,
        last: now,
        ground: None,
        laps: 0,
        camera,
        clock: None,
        swept: false,
        eye: None,
        rolled: false,
        clear_pending: false,
        stop: None,
        stop_ground: None,
        asked: 0,
        shots: 0,
        toured: false,
    })
}

impl Flight {
    /// One frame of the flight (`frame`: the game's frame count).
    fn step(&mut self, frame: i64) -> Step<()> {
        let scene = self.scene;
        let now = Instant::now();
        let (elapsed, dt) = match frame_lock() {
            Some(fps) => (
                (frame - self.start_frame) as f32 / fps,
                (frame - self.last_frame) as f32 / fps,
            ),
            None => (
                self.start.elapsed().as_secs_f32(),
                now.duration_since(self.last).as_secs_f32(),
            ),
        };
        let rolling = elapsed < preroll();
        if !rolling && !self.rolled {
            self.rolled = true;
            if let Some(seed) = crate::modules::benchseed::seed() {
                reseed_world(seed);
                tracing::info!(
                    game_frame = frame,
                    "bench route: {}: the title's random generators seeded again from the seed as the flight's time starts (the script thread's rand, the global mersenne twister)",
                    scene.name
                );
            }
            if preroll() > 0.0 {
                tracing::info!(
                    game_frame = frame,
                    "bench route: {}: the pre-roll of {} s ends; the flight's time starts",
                    scene.name,
                    preroll()
                );
            }
            if population_off() {
                call(SET_RANDOM_BOATS, &[flag(false)])?;
                call(SET_RANDOM_TRAINS, &[flag(false)])?;
                self.clear_pending = true;
                tracing::info!(
                    "bench route: {}: population off (densities 0, the area cleared, no random boats or trains)",
                    scene.name
                );
            }
        }
        let elapsed = (elapsed - preroll()).max(0.0);
        let t = hold().or(scene.hold).unwrap_or(elapsed);
        if empty() || population_off() {
            for n in [
                PED_DENSITY,
                SCENARIO_PED_DENSITY,
                VEHICLE_DENSITY,
                RANDOM_VEHICLE_DENSITY,
                PARKED_VEHICLE_DENSITY,
            ] {
                call(n, &[f(0.0)])?;
            }
        }
        if frame_lock().is_some()
            && (frame - self.start_frame) / FRAME_MARK
                != (self.last_frame - self.start_frame) / FRAME_MARK
        {
            tracing::info!(
                game_frame = frame,
                presented_frame = larp_gpu::queue::presented(),
                "bench route: {}: frame mark",
                scene.name
            );
        }
        if let Some(every) = capture_every() {
            let flight = frame - self.start_frame;
            if flight % every == 0 {
                let name = flight_frame_name("frame-", flight);
                tracing::info!(
                    game_frame = frame,
                    presented_frame = larp_gpu::queue::presented(),
                    "bench route: {}: capture {name}",
                    scene.name
                );
                larp_gpu::capture::named(name);
            }
        }
        self.last = now;
        self.last_frame = frame;
        // A tour runs on the flight's own clock (a held moment would hold
        // it at one stop).
        if let Some((i, into)) = scene.tour_at(elapsed) {
            return self.tour_step(i, into, frame);
        }
        let pose = scene.pose(t);
        let (x, y) = pose.at;
        let path = matches!(scene.cinema.camera, Camera::Path { .. });
        // Follow the ground, smoothed over time; the last height where it
        // has not streamed in yet. Absolute heights need no ground. A low
        // path camera looks just above itself.
        if matches!(scene.heights, Heights::Ground { .. }) {
            let from = match self.ground {
                Some(h) if path && pose.z <= LOW_FLIGHT => h + pose.z + GROUND_PROBE_ABOVE,
                _ => 1000.0,
            };
            if let Some(g) = ground_below(x, y, from)? {
                let alpha = 1.0 - (-dt / GROUND_SMOOTH).exp();
                self.ground = Some(self.ground.map_or(g, |h| h + (g - h) * alpha));
            }
        }
        let z = scene.height(&pose, self.ground);
        let p = vector(x, y, z);
        let e = self.mover;
        if let Some(view) = scene.path_view(t, self.ground) {
            self.carry(&view, dt)?;
            self.aim_camera(view, frame)?;
        } else if self.camera.is_some() {
            let heading = scene.subject_heading(&pose);
            call(
                SET_ENTITY_COORDS_NO_OFFSET,
                &[e.0[0], e.0[1], p[0], p[1], 0, 0, 0, f(0.0)],
            )?;
            call(SET_ENTITY_HEADING, &[e.0[0], e.0[1], f(heading)])?;
            let subject = Placed {
                at: (x, y, z),
                heading,
            };
            if let Some(view) = scene.cinema.camera.view(&subject, t) {
                self.aim_camera(view, frame)?;
            }
        } else {
            let (heading, relative, pitch) = scene.aim(&pose, z, t);
            call(
                SET_ENTITY_COORDS_NO_OFFSET,
                &[e.0[0], e.0[1], p[0], p[1], 0, 0, 0, f(0.0)],
            )?;
            call(SET_ENTITY_HEADING, &[e.0[0], e.0[1], f(heading)])?;
            call(SET_CAM_RELATIVE, &[f(relative), f(pitch)])?;
        }
        if let Some(lapse) = scene.cinema.timelapse {
            let now = scene.clock_at(t);
            if self.clock != Some(now) {
                let (h, m, s) = now;
                call(
                    SET_CLOCK_TIME,
                    &[int(h.into()), int(m.into()), int(s.into()), flag(false)],
                )?;
                self.clock = Some(now);
            }
            if let cinema::Timelapse::Sweep {
                over,
                end: cinema::SweepEnd::Hold,
                ..
            } = lapse
                && t >= over
                && !self.swept
            {
                self.swept = true;
                tracing::info!(
                    game_frame = frame,
                    "bench route: {}: the clock sweep ended at {:02}:{:02} ({t:.1} s)",
                    scene.name,
                    now.0,
                    now.1
                );
            }
        }
        if pose.laps != self.laps {
            self.laps = pose.laps;
            // A scene standing at one place has no laps to tell.
            if scene.path.len() > 1 {
                tracing::info!("bench route: {}: lap {} at {t:.0} s", scene.name, pose.laps);
            }
        }
        Ok(())
    }

    /// One frame of a tour: at stop `i`, `into` seconds in.
    fn tour_step(&mut self, i: usize, into: f32, frame: i64) -> Step<()> {
        let scene = self.scene;
        let stops = &scene.cinema.tour;
        let stop = &stops[i];
        if self.stop != Some(i) {
            self.stop = Some(i);
            self.stop_ground = None;
            self.asked = 0;
            self.shots = 0;
            self.clear_pending = population_off();
            set_time_and_weather(stop.clock, &stop.weather)?;
            tracing::info!(
                game_frame = frame,
                presented_frame = larp_gpu::queue::presented(),
                "bench tour: {}: stop {} of {}: {} at {:.1}, {:.1}, {:.1} m up, heading {:.0}, pitch {:.0}, {:02}:{:02}, {}, {:.0} s",
                scene.name,
                i + 1,
                stops.len(),
                stop.name,
                stop.at.0,
                stop.at.1,
                stop.z,
                stop.heading,
                stop.pitch.to_degrees(),
                stop.clock.0,
                stop.clock.1,
                stop.weather,
                stop.hold
            );
        }
        let (x, y) = stop.at;
        if self.stop_ground.is_none() && !stop.absolute {
            let v = vector(x, y, HOLD_Z - 200.0);
            call(REQUEST_COLLISION_AT_COORD, &[v[0], v[1]])?;
            if let Some(g) = ground_z(x, y)? {
                self.stop_ground = Some(g);
                tracing::info!(
                    "bench tour: {}: {}: the ground is at {g:.1} m ({into:.1} s in)",
                    scene.name,
                    stop.name
                );
            }
        }
        let base = match stop.absolute {
            true => 0.0,
            false => self.stop_ground.unwrap_or(scene::DEFAULT_REFERENCE),
        };
        let eye = (x, y, base + stop.z);
        let d = cinema::direction(stop.heading, stop.pitch);
        let view = View {
            eye,
            target: (eye.0 + d.0 * 50.0, eye.1 + d.1 * 50.0, eye.2 + d.2 * 50.0),
        };
        // A cut, not a move: no velocity for the streaming focus.
        self.eye = None;
        self.carry(&view, 0.0)?;
        self.aim_camera(view, frame)?;
        let left = stop.hold - into;
        if left <= TOUR_CAPTURE_LEFT && self.shots < TOUR_FRAMES {
            let name = flight_frame_name(&format!("{}-", stop.name), frame - self.start_frame);
            if self.shots == 0 {
                tracing::info!(
                    game_frame = frame,
                    presented_frame = larp_gpu::queue::presented(),
                    "bench tour: {}: {}: capture asked, {TOUR_FRAMES} frames from {name}",
                    scene.name,
                    stop.name
                );
            }
            self.shots += 1;
            larp_gpu::capture::named(name);
        }
        for (k, at) in TOUR_PROFILES_LEFT.iter().enumerate() {
            let bit = 2 << k;
            if left <= *at && self.asked & bit == 0 {
                self.asked |= bit;
                larp_gpu::gpuprof::arm();
                tracing::info!(
                    game_frame = frame,
                    "bench tour: {}: {}: gpu profile {} of {} asked",
                    scene.name,
                    stop.name,
                    k + 1,
                    TOUR_PROFILES_LEFT.len()
                );
            }
        }
        if i + 1 == stops.len() && left <= 0.0 && !self.toured {
            self.toured = true;
            tracing::info!(game_frame = frame, "bench tour: {}: done", scene.name);
        }
        Ok(())
    }

    /// Takes the hidden player along behind a path camera's eye, and puts
    /// the title's streaming focus on the eye with the camera's velocity.
    fn carry(&mut self, view: &View, dt: f32) -> Step<()> {
        let (heading, _) = view.aim();
        let (fx, fy) = cinema::forward(heading);
        let e = self.mover;
        let behind = vector(
            view.eye.0 - fx * PLAYER_BEHIND,
            view.eye.1 - fy * PLAYER_BEHIND,
            view.eye.2,
        );
        call(
            SET_ENTITY_COORDS_NO_OFFSET,
            &[e.0[0], e.0[1], behind[0], behind[1], 0, 0, 0, f(0.0)],
        )?;
        call(SET_ENTITY_HEADING, &[e.0[0], e.0[1], f(heading)])?;
        let velocity = match self.eye {
            Some(last) if dt > 0.0 => (
                (view.eye.0 - last.0) / dt,
                (view.eye.1 - last.1) / dt,
                (view.eye.2 - last.2) / dt,
            ),
            _ => (0.0, 0.0, 0.0),
        };
        self.eye = Some(view.eye);
        let at = vector(view.eye.0, view.eye.1, view.eye.2);
        let v = vector(velocity.0, velocity.1, velocity.2);
        call(SET_FOCUS_POS_AND_VEL, &[at[0], at[1], v[0], v[1]])?;
        FOCUSED.store(true, Relaxed);
        if self.clear_pending {
            self.clear_pending = false;
            clear_around(view.eye)?;
        }
        Ok(())
    }

    /// Points the scene's script camera for this frame, and keeps the
    /// picture coming from it: made again if the title dropped it, asked
    /// again (now and then) if the title took the picture back.
    fn aim_camera(&mut self, view: View, frame: i64) -> Step<()> {
        let scene = self.scene;
        let Some(camera) = self.camera.as_mut() else {
            return Ok(());
        };
        if !cam_exists(camera.handle)? {
            if camera.remakes >= CAMERA_REMAKES {
                return Err(RouteError::Failed(format!(
                    "the title dropped the script camera {} times",
                    camera.remakes + 1
                )));
            }
            camera.remakes += 1;
            tracing::warn!(
                "bench route: {}: the title dropped the script camera; making it again",
                scene.name
            );
            camera.handle = make_camera(&scene.cinema)?;
            camera.shown = None;
        }
        let flight = frame - self.start_frame;
        if flight % CAM_LOG_FRAMES == 0 {
            tracing::info!(
                game_frame = frame,
                "bench: cam f={flight} eye={:.2},{:.2},{:.2} at={:.2},{:.2},{:.2} hash={:016x}",
                view.eye.0,
                view.eye.1,
                view.eye.2,
                view.target.0,
                view.target.1,
                view.target.2,
                view_hash(&view)
            );
        }
        let h = int(camera.handle);
        let eye = vector(view.eye.0, view.eye.1, view.eye.2);
        call(SET_CAM_COORD, &[h, eye[0], eye[1], flag(false)])?;
        // A camera on the point it looks at has no direction: kept as it was.
        if view.reach() > 0.05 {
            let at = vector(view.target.0, view.target.1, view.target.2);
            call(POINT_CAM_AT_COORD, &[h, at[0], at[1]])?;
        }
        let ask = match camera.shown {
            None => true,
            Some(last) => {
                frame - last >= CAMERA_RETRY_FRAMES && call(IS_CAM_RENDERING, &[h])?[0] & 0xff == 0
            }
        };
        if ask {
            if camera.shown.is_some() && !camera.retaken {
                camera.retaken = true;
                tracing::warn!(
                    "bench route: {}: the title took the picture back from the script camera; asking again every {CAMERA_RETRY_FRAMES} frames",
                    scene.name
                );
            }
            if camera.shown.is_none() {
                let (heading, pitch) = view.aim();
                tracing::info!(
                    "bench route: {}: the script camera at {:.1}, {:.1}, {:.1} looks at {:.1}, {:.1}, {:.1} (heading {heading:.0}, pitch {pitch:.0}, {:.1} m)",
                    scene.name,
                    view.eye.0,
                    view.eye.1,
                    view.eye.2,
                    view.target.0,
                    view.target.1,
                    view.target.2,
                    view.reach()
                );
            }
            call(SET_CAM_ACTIVE, &[h, flag(true)])?;
            render_script_cams(true)?;
            camera.shown = Some(frame);
        } else if camera
            .shown
            .is_some_and(|last| frame - last >= CAMERA_RETRY_FRAMES)
        {
            camera.shown = Some(frame);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The tick
// ---------------------------------------------------------------------------

fn int_result(n: Native) -> Step<i64> {
    Ok(i64::from(call(n, &[])?[0] as u32 as i32))
}

/// Once per game frame, in the elected script thread: one step of the
/// route. Runs on every PLAYER_PED_ID call (two guarded queries a call
/// before the same-frame early-out), so compare route runs with route runs,
/// not with free roam.
fn tick() {
    let frame = match int_result(GET_FRAME_COUNT) {
        Ok(f) => f,
        Err(e) => return stop(&e),
    };
    if frame == LAST_FRAME.load(Relaxed) {
        return;
    }
    let thread = match int_result(GET_ID_OF_THIS_THREAD) {
        Ok(t) if t > 0 => t,
        Ok(_) => return,
        Err(e) => return stop(&e),
    };
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(driver) = state.as_mut() else {
        return;
    };
    let elected = driver.elected(frame, thread, SETUP_BEGAN.load(Relaxed));
    if driver.thread_lost {
        driver.phase = Phase::Stopped;
        drop(state);
        return stop(&RouteError::Failed(
            "the script thread ended after setup began".into(),
        ));
    }
    if !elected {
        return;
    }
    LAST_FRAME.store(frame, Relaxed);
    if let Err(e) = driver.step(frame) {
        driver.phase = Phase::Stopped;
        drop(state);
        stop(&e);
    }
}

/// Ends the route after `e`, once.
fn stop(e: &RouteError) {
    if !DONE.swap(true, Relaxed) {
        tracing::warn!("bench route: stopped: {e}");
        // Best effort: put the player back under the title's control after
        // any stop once setup began. The player may still be in the route's
        // car, or have been left in the air.
        if SETUP_BEGAN.load(Relaxed) {
            release_player();
        }
    }
}

/// Undoes the player's freeze and collision changes (and those of the
/// player's own vehicle, when the route took it) and gives the picture back
/// to the game's camera, ignoring errors: the route may already be in a bad
/// state. The route's car is left as it is.
fn release_player() {
    camera_off();
    if FOCUSED.swap(false, Relaxed) {
        let _ = call(CLEAR_FOCUS, &[]);
    }
    if let Some(vehicle) = KEPT.lock().unwrap_or_else(|e| e.into_inner()).take() {
        let _ = call(
            SET_ENTITY_COLLISION,
            &[
                vehicle.0[0],
                vehicle.0[1],
                flag(true),
                flag(true),
                flag(true),
            ],
        );
        let _ = freeze(vehicle, false);
    }
    let Ok(me) = player() else {
        return;
    };
    if !me.valid() {
        return;
    }
    let _ = call(
        SET_ENTITY_COLLISION,
        &[me.0[0], me.0[1], flag(true), flag(true), flag(true)],
    );
    let _ = freeze(me, false);
    if HIDDEN.swap(false, Relaxed) {
        let _ = call(SET_ENTITY_VISIBLE, &[me.0[0], me.0[1], flag(true)]);
    }
}

/// Before PLAYER_PED_ID's handler: one step of the route, unless the route
/// ended, a step is already under way (the step's own PLAYER_PED_ID calls
/// come here too) or the call is a query.
unsafe extern "C" fn on_player_ped_id(regs: *mut Regs) {
    // SAFETY: the thunk passes the saved registers; rcx is the title's
    // native context.
    let ctx = unsafe { (*regs).rcx } as *const NativeContext;
    // SAFETY: the title's native context, mapped for the call.
    let query = ctx.is_null() || unsafe { (*ctx).argc } < 0;
    if query
        || DONE.load(Relaxed)
        || TICKING
            .compare_exchange(false, true, std::sync::atomic::Ordering::Acquire, Relaxed)
            .is_err()
    {
        return;
    }
    let _ticking = Ticking;
    if std::panic::catch_unwind(tick).is_err() {
        stop(&RouteError::Failed("a step panicked".into()));
    }
}

/// Hooks PLAYER_PED_ID's handler when `LARP_BENCH_ROUTE` or
/// `LARP_BENCH_SCENE_FILE` asks for a route. On another game build, or
/// with a handler not as expected, nothing is placed and the title runs as
/// without it.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes, and no title thread
/// runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) {
    // SAFETY: forwarded from the caller.
    let camera = unsafe { install_route(blake3_hex, base, size) };
    let seed = crate::modules::benchseed::seed();
    if camera != "none" || seed.is_some() {
        tracing::info!(
            "{}",
            summary(camera, seed, crate::modules::benchseed::bound())
        );
    }
}

/// The one line a run's checks read: the camera the route flies (`path`,
/// `follow`, `free`, `orbit`, `car`, `scout`; `off` when a route was asked
/// for and is not running; `none` when none was), the seed, and how many of
/// the title's imports the seed's module took.
fn summary(camera: &str, seed: Option<u64>, hooks: usize) -> String {
    let seed = seed.map_or_else(|| "off".to_owned(), |s| s.to_string());
    format!("bench: camera={camera} seed={seed} hooks={hooks}")
}

/// [`install`]'s work; the camera label for its summary line.
///
/// # Safety
/// As [`install`].
unsafe fn install_route(blake3_hex: &str, base: usize, size: usize) -> &'static str {
    let file = std::env::var("LARP_BENCH_SCENE_FILE")
        .ok()
        .map(|p| p.trim().to_owned())
        .filter(|p| !p.is_empty());
    let route = match chosen(
        std::env::var("LARP_BENCH_ROUTE").ok().as_deref(),
        file.as_deref()
            .map(|p| (p, std::fs::read_to_string(p).map_err(|e| e.to_string()))),
    ) {
        Ok(Some(route)) => route,
        Ok(None) => return "none",
        Err(why) => {
            tracing::warn!("bench route: off: {why}");
            return "off";
        }
    };
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        tracing::warn!("bench route: off: the route knows game build 1.0.2.1 only");
        return "off";
    }
    let scouting = matches!(route, Route::Scout);
    let extra = extra_natives(&route);
    for n in ALL.iter().chain(&extra) {
        if n.rva + 0x100 > size {
            tracing::warn!("bench route: off: {} is outside the image", n.name);
            return "off";
        }
        // SAFETY: inside the mapped image (checked above); handler_id checks
        // the cold block it follows is inside the image too.
        if unsafe { handler_id(base, size, base + n.rva) } != Some(n.id) {
            tracing::warn!("bench route: off: {} is not where 1.0.2.1 has it", n.name);
            return "off";
        }
    }
    // `scout` logs the model of the player's vehicle too where its natives
    // are as expected; it runs without them.
    if scouting
        && MODEL_NATIVES.iter().all(|n| {
            n.rva + 0x100 <= size
                // SAFETY: inside the mapped image (checked first), as above.
                && unsafe { handler_id(base, size, base + n.rva) } == Some(n.id)
        })
    {
        SCOUT_MODELS.store(true, Relaxed);
    }
    let name = match &route {
        Route::Fly(s) => s.name.clone(),
        Route::Scout => "scout".into(),
    };
    if let Route::Fly(s) = &route
        && file.is_some()
    {
        tracing::info!(
            "bench route: {name}: from LARP_BENCH_SCENE_FILE: {} ({})",
            file.as_deref().unwrap_or_default(),
            s.about
        );
    }
    let _ = ROUTE.set(route);
    BASE.store(base, Relaxed);
    SIZE.store(size, Relaxed);
    *STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Driver::new());
    // SAFETY: the handler's head, compared by hook_entry (whole
    // instructions, position independent); no title thread runs yet.
    match unsafe {
        callhook::hook_entry(
            base + PLAYER_PED_ID.rva,
            &PLAYER_PED_ID_PROLOGUE,
            on_player_ped_id,
        )
    } {
        Ok(()) if scouting => tracing::info!(
            natives = ALL.len() + extra.len(),
            vehicle_models = SCOUT_MODELS.load(Relaxed),
            "bench route: scout: natives checked; the player's place is logged from the script tick (PLAYER_PED_ID); nothing in the world is changed"
        ),
        Ok(()) => tracing::info!(
            natives = ALL.len() + extra.len(),
            "bench route: {name}: natives checked; the route runs from the script tick (PLAYER_PED_ID). It changes the time, the weather and the player's place: do not save afterwards"
        ),
        Err(e) => {
            DONE.store(true, Relaxed);
            tracing::warn!("bench route: off: PLAYER_PED_ID not hooked: {e}");
            return "off";
        }
    }
    match ROUTE.get() {
        Some(Route::Fly(s)) => s.cinema.camera.mode(),
        Some(Route::Scout) => "scout",
        None => "off",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flight_frames_are_named_by_their_count_from_the_start() {
        assert_eq!(flight_frame_name("frame-", 0), "frame-g000000");
        assert_eq!(flight_frame_name("frame-", 300), "frame-g000300");
        assert_eq!(flight_frame_name("wet_street-", 5712), "wet_street-g005712");
    }

    #[test]
    fn the_view_hash_follows_the_view_to_a_centimetre() {
        let v = View {
            eye: (1.0, 2.0, 3.0),
            target: (4.0, 5.0, 6.0),
        };
        let nudged = View {
            eye: (1.004, 2.0, 3.0),
            ..v
        };
        let moved = View {
            eye: (1.02, 2.0, 3.0),
            ..v
        };
        assert_eq!(view_hash(&v), view_hash(&nudged));
        assert_ne!(view_hash(&v), view_hash(&moved));
    }

    #[test]
    fn the_twister_is_seeded_as_std_mt19937_seeds_itself() {
        // std::mt19937(5489)'s state[1] and state[623], and its first output
        // after the first twist is 3499211612.
        let mut s = twister_state(5489);
        assert_eq!((s[0], s[1]), (5489, 1_301_868_182));
        // The standard's check: the 10000th output of a default-seeded
        // std::mt19937 is 4123659995.
        let mut out = 0;
        for k in 0..10_000 {
            let i = k % TWISTER_N;
            if i == 0 {
                for j in 0..TWISTER_N {
                    let y = (s[j] & 0x8000_0000) | (s[(j + 1) % TWISTER_N] & 0x7FFF_FFFF);
                    s[j] = s[(j + 397) % TWISTER_N]
                        ^ (y >> 1)
                        ^ if y & 1 == 1 { 0x9908_B0DF } else { 0 };
                }
            }
            let mut y = s[i];
            y ^= y >> 11;
            y ^= (y << 7) & 0x9D2C_5680;
            y ^= (y << 15) & 0xEFC6_0000;
            y ^= y >> 18;
            out = y;
        }
        assert_eq!(out, 4_123_659_995);
    }

    #[test]
    fn the_ground_is_looked_for_round_the_spawn_nearest_first() {
        let points: Vec<(f32, f32)> = around(100.0, 200.0).collect();
        assert_eq!(points.len(), 24);
        let d = |p: &(f32, f32)| (p.0 - 100.0).hypot(p.1 - 200.0);
        assert!((d(&points[0]) - 15.0).abs() < 1e-3);
        assert!((d(&points[23]) - 60.0).abs() < 1e-3);
        assert!(points.windows(2).all(|w| d(&w[0]) <= d(&w[1]) + 1e-3));
    }

    #[test]
    fn the_knob_tour_parses_and_asks_for_the_path_natives() {
        const TOUR: &str = include_str!("benchroute/knob-tour.ini");
        let s = scene::parse_file(TOUR, "knob-tour").unwrap().remove(0);
        assert_eq!(s.name, "knobs");
        let names: Vec<&str> = s.cinema.tour.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "sun_cascades",
                "sun_contact",
                "lod_vista",
                "water_reflect",
                "local_night",
                "wet_street"
            ]
        );
        assert_eq!(
            s.cinema.tour.last().unwrap().weather,
            "am_heavyrain",
            "rain comes last"
        );
        assert!(s.cinema.tour.iter().all(|t| t.hold > TOUR_CAPTURE_LEFT));
        assert_eq!(s.lap(), 190.0);
        assert_eq!(
            extra_natives(&Route::Fly(s)).len(),
            CAMERA_NATIVES.len() + PATH_NATIVES.len()
        );
    }

    #[test]
    fn the_bench_checks_parse_with_a_fixed_height_and_a_held_tour() {
        const CHECKS: &str = include_str!("benchroute/bench-checks.ini");
        let scenes = scene::parse_file(CHECKS, "bench-checks").unwrap();
        let fixed = &scenes[0];
        assert_eq!(fixed.name, "downtown_fixed");
        assert_eq!(fixed.heights, Heights::Absolute);
        assert!(fixed.path.iter().all(|w| w.z == 160.0 && w.speed == SPEED));
        assert_eq!(fixed.lap(), downtown().lap());
        let tour = &scenes[1];
        assert_eq!(tour.name, "held_tour");
        assert_eq!(tour.cinema.tour.len(), 4);
        assert_eq!(tour.cinema.tour[3].name, "wet_street");
    }

    #[test]
    fn the_summary_line_is_what_the_gate_reads() {
        assert_eq!(
            summary("path", Some(1), 11),
            "bench: camera=path seed=1 hooks=11"
        );
        assert_eq!(
            summary("off", None, 0),
            "bench: camera=off seed=off hooks=0"
        );
        assert_eq!(builtin("downtown").unwrap().cinema.camera.mode(), "path");
    }

    #[test]
    fn the_routes_are_downtown_the_showcases_and_scout() {
        assert!(matches!(asked(None), Ok(None)));
        assert!(matches!(asked(Some(" ")), Ok(None)));
        assert!(matches!(asked(Some("Downtown")), Ok(Some(Route::Fly(s))) if s == downtown()));
        for name in ["reflections", "shadows", "lod_foliage", "VOLUMETRICS"] {
            match asked(Some(name)) {
                Ok(Some(Route::Fly(s))) => assert_eq!(s.name, name.to_ascii_lowercase()),
                other => panic!("{name}: {other:?}"),
            }
        }
        assert!(matches!(asked(Some("scout")), Ok(Some(Route::Scout))));
        let e = asked(Some("drive")).unwrap_err();
        assert!(
            e.contains(
                "downtown, reflections, reflections_water, shadows, lod_foliage, volumetrics, scout"
            ),
            "{e}"
        );
    }

    #[test]
    fn the_showcases_are_slow_and_in_their_places() {
        let showcases = scene::parse_file(SHOWCASES, "showcases").unwrap();
        assert_eq!(showcases.len(), 5);
        for s in &showcases {
            assert!(
                matches!(s.cinema.camera, Camera::Path { .. }),
                "{}: a showcase is a path camera",
                s.name
            );
            assert!(
                s.path.iter().all(|w| w.z <= 3.5),
                "{}: a showcase is close up, at eye level",
                s.name
            );
            assert!(
                s.path.iter().all(|w| w.speed <= 6.0),
                "{}: a showcase moves slowly",
                s.name
            );
            assert!(
                s.lap() > 60.0 && s.lap() <= 420.0,
                "{}: a lap of {} s",
                s.name,
                s.lap()
            );
            let first = s.path[0];
            assert!(
                (first.x - s.spawn.0).hypot(first.y - s.spawn.1) < 1000.0,
                "{}: the flight starts near where the car is made",
                s.name
            );
        }
        let shadows = builtin("shadows").unwrap();
        // Held across from the Ocean View Hotel from 144.9 s to 154.9 s of the lap.
        assert_eq!(shadows.pose(150.0).at, (2026.0, 639.0));
        // The held view is still: the eased path around it is symmetric.
        let held = shadows.path_view(150.0, Some(2.0)).unwrap();
        assert!((held.eye.0 - 2026.0).abs() < 0.5 && (held.eye.1 - 639.0).abs() < 0.5);
        assert!(
            (held.eye.2 - 3.7).abs() < 1e-3,
            "1.7 m above the ground at 2 m"
        );
        assert_eq!(builtin("volumetrics").unwrap().clock, (18, 45));
    }

    #[test]
    fn a_scene_file_adds_scenes_and_replaces_built_ins() {
        let file =
            "[shadows]\nclock = 16:00\nwaypoint = 1, 2, 3, 4\n[mine]\nwaypoint = 5, 6, 7, 8\n";
        let pick =
            |route: Option<&str>| chosen(route, Some(("D:\\scenes\\a.ini", Ok(file.to_owned()))));
        assert!(matches!(pick(Some("shadows")), Ok(Some(Route::Fly(s))) if s.clock == (16, 0)));
        assert!(matches!(pick(Some("mine")), Ok(Some(Route::Fly(s))) if s.path[0].x == 5.0));
        assert!(
            matches!(pick(Some("reflections")), Ok(Some(Route::Fly(s))) if s == builtin("reflections").unwrap())
        );
        assert!(pick(None).unwrap_err().contains("shadows, mine"));
        let one = chosen(None, Some(("a.ini", Ok("waypoint = 1, 2, 3, 4\n".into()))));
        assert!(matches!(one, Ok(Some(Route::Fly(s))) if s.name == "a"));
        let unread = chosen(Some("downtown"), Some(("x.ini", Err("not found".into()))));
        assert!(unread.unwrap_err().contains("x.ini not read"));
        let bad = chosen(None, Some(("b.ini", Ok("[b]\nwaypoint = 1\n".into()))));
        assert!(bad.unwrap_err().contains("b.ini: line 2"));
    }

    const PRESETS: &str = include_str!("benchroute/cinematic-presets.ini");

    #[test]
    fn the_cinematic_presets_frame_their_subjects_up_close() {
        let presets = scene::parse_file(PRESETS, "cinematic-presets").unwrap();
        let names: Vec<&str> = presets.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "windshield_rt",
                "car_paint_orbit",
                "vice_timelapse",
                "character_hair_shadows"
            ]
        );
        for s in &presets {
            assert!(
                s.cinema.camera.detached(),
                "{}: a camera of its own",
                s.name
            );
            assert!(s.cinema.fov.is_some(), "{}", s.name);
            assert_eq!(s.path.len(), 1, "{}: placed, standing still", s.name);
            for t in [0.0, 10.0, 45.0, 90.0] {
                let pose = s.pose(t);
                let z = s.height(&pose, Some(2.0));
                let subject = Placed {
                    at: (pose.at.0, pose.at.1, z),
                    heading: s.subject_heading(&pose),
                };
                let view = s.cinema.camera.view(&subject, t).unwrap();
                assert!(view.reach() > 0.5, "{} at {t} s: {view:?}", s.name);
                let near = (view.eye.0 - subject.at.0).hypot(view.eye.1 - subject.at.1);
                assert!(near < 60.0, "{}: the camera is {near} m away", s.name);
            }
        }
        let by = |name: &str| presets.iter().find(|s| s.name == name).unwrap();
        // The windshield shot: ahead of the car, a little above it, looking back down at it.
        let w = by("windshield_rt");
        let car = Placed {
            at: (1503.1, -80.9, 2.6),
            heading: 120.0,
        };
        let view = w.cinema.camera.view(&car, 0.0).unwrap();
        let (fx, fy) = cinema::forward(120.0);
        let ahead = (view.eye.0 - car.at.0) * fx + (view.eye.1 - car.at.1) * fy;
        assert!((ahead - 3.4).abs() < 1e-3, "{ahead}");
        let (h, pitch) = view.aim();
        assert!(
            (scene::heading((0.0, 0.0), (-fx, -fy)) - h).abs() < 15.0,
            "looks back: {h}"
        );
        assert!(pitch < 0.0, "{pitch}");
        assert_eq!(w.clock_at(60.0), (17, 30, 0), "no timelapse: a still sun");
        // The timelapse: 06:00 -> 20:00 over 70 s, the same second at the same frame.
        let v = by("vice_timelapse");
        assert_eq!(v.clock_at(0.0), (6, 0, 0));
        assert_eq!(v.clock_at(35.0), (13, 0, 0));
        assert_eq!(v.clock_at(70.0), (20, 0, 0));
        assert_eq!(
            v.clock_at(2100.0 / 60.0),
            (13, 0, 0),
            "frame 2100 at 60 fps"
        );
        assert!(v.about.contains("06:00 -> 20:00 over 70 s"), "{}", v.about);
        // The paint orbit goes back and forth over golden hour.
        let p = by("car_paint_orbit");
        assert_eq!(p.clock_at(45.0), (18, 0, 0));
        assert_eq!(p.clock_at(135.0), (18, 0, 0));
        assert_eq!(p.clock_at(180.0), (17, 0, 0));
        // The player on foot, the camera at head height.
        let c = by("character_hair_shadows");
        assert_eq!(c.cinema.subject, Subject::Player);
        assert_eq!(c.cinema.heading, Some(-90.0));
        // From the file, by name, with a frame lock or not.
        let picked = chosen(
            Some("Windshield_RT"),
            Some(("C:\\Larp\\cinematic-presets.ini", Ok(PRESETS.to_owned()))),
        );
        assert!(matches!(picked, Ok(Some(Route::Fly(s))) if s.name == "windshield_rt"));
    }

    #[test]
    fn the_built_in_routes_fly_a_path_camera_and_make_no_car() {
        for name in builtin_names().iter().filter(|n| *n != "scout") {
            let s = builtin(name).unwrap();
            assert!(
                matches!(s.cinema.camera, Camera::Path { .. }),
                "{name}: no car carries the camera"
            );
            assert_eq!(s.cinema.subject, Subject::Player, "{name}");
            assert_eq!(s.cinema.car_model, None, "{name}");
            let extra: Vec<&str> = extra_natives(&Route::Fly(s))
                .iter()
                .map(|n| n.name)
                .collect();
            assert_eq!(
                extra.len(),
                CAMERA_NATIVES.len() + PATH_NATIVES.len(),
                "{name}"
            );
            assert!(
                extra.contains(&"SET_ENTITY_VISIBLE") && extra.contains(&"SET_FOCUS_POS_AND_VEL"),
                "{name}"
            );
        }
        let scout: Vec<&str> = extra_natives(&Route::Scout)
            .iter()
            .map(|n| n.name)
            .collect();
        assert_eq!(scout, ["GET_ENTITY_COORDS", "GET_ENTITY_HEADING"]);
    }

    #[test]
    fn a_scene_asks_only_for_the_natives_it_uses() {
        let scene = |text: &str| scene::parse_file(text, "s").unwrap().remove(0);
        let names = |s: Scene| -> Vec<&'static str> {
            extra_natives(&Route::Fly(s))
                .iter()
                .map(|n| n.name)
                .collect()
        };
        let timelapse = scene("clock_sweep = 06:00 -> 20:00, 70\nplace = 1, 2, 3\n");
        assert!(
            names(timelapse).is_empty(),
            "the clock natives are already checked"
        );
        let free = names(scene("camera_pos = 0, 0, 10\nplace = 1, 2, 3\n"));
        assert_eq!(free.len(), CAMERA_NATIVES.len());
        assert!(free.contains(&"CREATE_CAMERA") && free.contains(&"RENDER_SCRIPT_CAMS"));
        let kept = names(scene("keep_vehicle = true\nplace = 1, 2, 3\n"));
        assert_eq!(kept, ["GET_VEHICLE_PED_IS_USING"]);
        let both = names(scene(
            "subject = current_vehicle\ncar_offset = 0, 3, 1\nplace = 1, 2, 3\n",
        ));
        assert_eq!(both.len(), CAMERA_NATIVES.len() + 1);
    }

    #[test]
    fn the_new_natives_are_distinct_and_their_own() {
        let mut all: Vec<Native> = ALL.to_vec();
        all.extend_from_slice(SCOUT_NATIVES);
        all.extend_from_slice(CAMERA_NATIVES);
        all.extend_from_slice(MODEL_NATIVES);
        all.extend_from_slice(PATH_NATIVES);
        all.sort_by_key(|n| n.rva);
        all.dedup_by_key(|n| n.rva);
        for w in all.windows(2) {
            assert_ne!(w[0].id, w[1].id, "{} and {}", w[0].name, w[1].name);
        }
        // Every camera native is in the title's CAM handlers (0x3CC_0000..0x3DA_0000).
        assert!(
            CAMERA_NATIVES
                .iter()
                .all(|n| (0x3CC_0000..0x3DA_0000).contains(&n.rva))
        );
        assert_eq!(
            cinema::Cinema::default().camera_type,
            joaat(b"DEFAULT_SCRIPTED_CAMERA")
        );
    }

    #[test]
    fn downtown_aims_along_the_leg_with_its_sweep_and_pitch() {
        let d = downtown();
        let p = d.pose(1.5);
        let (h, rel, pitch) = d.aim(&p, 45.0, 1.5);
        assert_eq!(h, p.travel);
        assert_eq!(rel, sweep(1.5));
        assert_eq!(pitch, -0.15);
    }

    #[test]
    fn downtown_flies_its_square_with_the_path_camera() {
        let d = downtown();
        // Mid-leg the camera is where the car was, and looks along the leg
        // turned by the sweep, pitched down.
        let t = 1.5;
        let v = d.path_view(t, Some(0.0)).unwrap();
        let p = d.pose(t);
        assert!((v.eye.0 - p.at.0).abs() < 0.5 && (v.eye.1 - p.at.1).abs() < 0.5);
        assert!((v.eye.2 - (REFERENCE_GROUND + UP)).abs() < 1e-3);
        let (heading, pitch) = v.aim();
        let want = p.travel + sweep(t).to_degrees();
        assert!((heading - want).abs() < 0.5, "{heading} vs {want}");
        assert!(
            (pitch - scene::DEFAULT_PITCH.to_degrees()).abs() < 0.1,
            "{pitch}"
        );
        // At a corner the path is rounded: the eye is inside the square.
        let corner = d.path_view(SIDE / SPEED, Some(0.0)).unwrap();
        assert!(corner.eye.0 < CORNER.0 + SIDE - 1.0 && corner.eye.1 > CORNER.1 + 1.0);
    }

    #[test]
    fn the_flight_goes_round_the_square() {
        let ((x, y), h, laps) = flight_at(0.0);
        assert_eq!((x, y, laps), (CORNER.0, CORNER.1, 0));
        assert!((h - -90.0).abs() < 1e-3, "east is -90 degrees, got {h}");
        let ((x, y), _, _) = flight_at(SIDE / SPEED * 1.5);
        assert!((x - (CORNER.0 + SIDE)).abs() < 0.5 && (y - (CORNER.1 + SIDE / 2.0)).abs() < 0.5);
        let ((x, y), _, laps) = flight_at(4.0 * SIDE / SPEED + 1.0);
        assert_eq!(laps, 1);
        assert!((x - (CORNER.0 + SPEED)).abs() < 0.5 && (y - CORNER.1).abs() < 0.5);
    }

    #[test]
    fn the_camera_sweeps_sixty_degrees_each_way() {
        assert!(sweep(0.0).abs() < 1e-6);
        assert!((sweep(1.5) - 60f32.to_radians()).abs() < 1e-4);
        assert!((sweep(4.5) + 60f32.to_radians()).abs() < 1e-4);
    }

    #[test]
    fn the_flight_keeps_its_height_over_low_ground() {
        assert_eq!(height(None), REFERENCE_GROUND + UP);
        assert_eq!(height(Some(-20.0)), REFERENCE_GROUND + UP);
        assert_eq!(height(Some(100.0)), 100.0 + UP);
    }

    #[test]
    fn vectors_take_two_cells() {
        let v = vector(1.0, 2.0, 3.0);
        assert_eq!(v[0] as u32, 1.0f32.to_bits());
        assert_eq!((v[0] >> 32) as u32, 2.0f32.to_bits());
        assert_eq!(v[1], u64::from(3.0f32.to_bits()));
        assert_eq!(int(-1), 0xffff_ffff);
        assert_eq!(joaat(b"sunny"), joaat(b"SUNNY"));
    }

    #[test]
    fn a_handler_reads_the_id_in_its_cold_block() {
        let mut code = vec![0u8; 0x60];
        code[..4].copy_from_slice(&[0x83, 0x79, 0x10, 0x00]);
        code[4..6].copy_from_slice(&[0x0f, 0x88]);
        // js rel32 from after the six-byte instruction to 0x40.
        code[6..10].copy_from_slice(&(0x40i32 - 10).to_le_bytes());
        code[0x40..0x42].copy_from_slice(&[0x48, 0xb8]);
        let id = 0x1122_3344_5566_7788u64;
        code[0x42..0x4a].copy_from_slice(&id.to_le_bytes());
        let base = code.as_ptr() as usize;
        // SAFETY: the test's own buffer is mapped and long enough.
        assert_eq!(unsafe { handler_id(base, code.len(), base) }, Some(id));
    }

    #[test]
    fn a_short_jump_and_another_register_encode_the_same_id() {
        for (jump, opcode) in [
            (vec![0x78, (0x40i8 - 6) as u8], [0x48u8, 0xb8]),
            (vec![0x0f, 0x88, 0x36, 0x00, 0x00, 0x00], [0x49, 0xba]),
        ] {
            let mut code = vec![0u8; 0x60];
            code[..4].copy_from_slice(&[0x83, 0x79, 0x10, 0x00]);
            code[4..4 + jump.len()].copy_from_slice(&jump);
            code[0x40..0x42].copy_from_slice(&opcode);
            let id = 0x8877_6655_4433_2211u64;
            code[0x42..0x4a].copy_from_slice(&id.to_le_bytes());
            let base = code.as_ptr() as usize;
            // SAFETY: the test's own buffer is mapped and long enough.
            assert_eq!(unsafe { handler_id(base, code.len(), base) }, Some(id));
        }
    }

    #[test]
    fn a_cold_block_outside_the_image_is_refused() {
        let mut code = vec![0u8; 0x60];
        code[..4].copy_from_slice(&[0x83, 0x79, 0x10, 0x00]);
        code[4..6].copy_from_slice(&[0x0f, 0x88]);
        // js rel32 to 0x1000, well outside this 0x60-byte image.
        code[6..10].copy_from_slice(&(0x1000i32 - 10).to_le_bytes());
        let base = code.as_ptr() as usize;
        // SAFETY: the test's own buffer is mapped and long enough.
        assert_eq!(unsafe { handler_id(base, code.len(), base) }, None);
    }

    #[test]
    fn a_handler_without_the_usual_head_is_refused() {
        let code = vec![0u8; 0x60];
        let base = code.as_ptr() as usize;
        // SAFETY: the test's own buffer is mapped and long enough.
        assert_eq!(unsafe { handler_id(base, code.len(), base) }, None);
    }

    #[test]
    fn election_needs_sixty_frames_and_replaces_a_lost_thread_before_setup() {
        let mut driver = Driver::new();
        for frame in 0..60 {
            assert!(!driver.elected(frame, 7, false));
        }
        assert!(driver.elected(60, 7, false));
        assert!(driver.elected(61, 7, false));
        assert!(!driver.elected(62, 8, false));
        assert!(!driver.elected(151, 8, false));
        for frame in 152..=210 {
            assert!(!driver.elected(frame, 8, false));
        }
        assert!(driver.elected(211, 8, false));
        assert!(!driver.thread_lost);
    }

    #[test]
    fn losing_the_thread_after_setup_is_reported() {
        let mut driver = Driver::new();
        for frame in 0..60 {
            assert!(!driver.elected(frame, 7, false));
        }
        assert!(driver.elected(60, 7, false));
        assert!(!driver.elected(151, 8, true));
        assert!(driver.thread_lost);
    }

    #[test]
    fn a_fault_in_a_guarded_call_is_caught() {
        unsafe extern "system" fn fault(_: usize, _: usize) -> u64 {
            // SAFETY: deliberately unmapped (the null page, aligned so the
            // debug precondition check does not abort first); the guard is what is tested.
            unsafe { std::ptr::read_volatile(0x10 as *const u64) }
        }
        // SAFETY: deliberately faults; the guard catches it.
        let caught = unsafe { guarded(fault as *const () as usize, 0, 0) };
        assert!(matches!(caught, Err(Fault(_))));
    }
}
