//! A fixed benchmark route, build 1.0.2.1 only: `LARP_BENCH_ROUTE=downtown`.
//! Off, and nothing hooked, without the variable.
//!
//! `downtown` flies the player in a small car with its collision off around
//! a 2400 m square over the city (corner -2600, -1000), at 30 m/s, 40 m above
//! the ground (followed and smoothed), the camera sweeping 60 degrees each
//! way every 6 seconds. One lap is about 5 min 20 s and the flight goes on
//! lapping. Before it starts the clock is set to 12:00 and paused, the
//! weather to clear and held, the wanted level capped at zero (a chase would
//! make every run different) and the player made invincible. Every run, on
//! every machine, sees the same places from the same height at the same
//! time of day; only traffic and pedestrians differ.
//!
//! The log says when the flight starts (`bench route: downtown: start`) and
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
//! The car is made with the title's asynchronous create native, held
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

use larp_loader::callhook::{self, Regs};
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

/// `LARP_BENCH_EMPTY=1`: no pedestrians or traffic (the density natives at 0 every frame).
fn empty() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_BENCH_EMPTY").is_ok_and(|v| v.trim() == "1"))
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

/// The square's corner (x, y), the ground height the flight is measured
/// from where the ground has not streamed in yet, the side in metres, the
/// speed in m/s and the height above the ground.
const CORNER: (f32, f32) = (-2600.0, -1000.0);
const REFERENCE_GROUND: f32 = 5.0;
const SIDE: f32 = 2400.0;
const SPEED: f32 = 30.0;
const UP: f32 = 40.0;

/// The title's heading (degrees, 0 north, counter-clockwise) of travel from
/// `from` to `to`.
fn heading(from: (f32, f32), to: (f32, f32)) -> f32 {
    (-(to.0 - from.0)).atan2(to.1 - from.1).to_degrees()
}

/// Where the flight is `seconds` after it started: (x, y), the heading, and
/// the laps completed. Corner, then +x, +y, back -x, -y.
fn flight_at(seconds: f32) -> ((f32, f32), f32, u32) {
    let corners = [
        (0.0, 0.0),
        (SIDE, 0.0),
        (SIDE, SIDE),
        (0.0, SIDE),
        (0.0, 0.0),
    ];
    let travelled = seconds.max(0.0) * SPEED;
    let d = travelled % (4.0 * SIDE);
    let leg = ((d / SIDE) as usize).min(3);
    let f = (d - leg as f32 * SIDE) / SIDE;
    let (a, b) = (corners[leg], corners[leg + 1]);
    let (x0, y0) = CORNER;
    let at = (x0 + a.0 + (b.0 - a.0) * f, y0 + a.1 + (b.1 - a.1) * f);
    (at, heading(a, b), (travelled / (4.0 * SIDE)) as u32)
}

/// The camera's sweep (radians, relative to the heading) `seconds` into the
/// flight: +-60 degrees over a 6 s period.
fn sweep(seconds: f32) -> f32 {
    (seconds * std::f32::consts::TAU / 6.0).sin() * 60f32.to_radians()
}

/// The flight's height over the smoothed ground (none yet: the reference
/// height).
fn height(ground: Option<f32>) -> f32 {
    let floor = REFERENCE_GROUND + UP;
    ground.map_or(floor, |g| floor.max(g + UP))
}

/// The route named by `LARP_BENCH_ROUTE`: `Ok(false)` unset or empty,
/// `Ok(true)` downtown (case ignored), `Err` anything else.
fn asked(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("") => Ok(false),
        Some(v) if v.eq_ignore_ascii_case("downtown") => Ok(true),
        Some(v) => Err(format!("{v:?} is not a route (the one route is downtown)")),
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
    let mut z = 0f32;
    let mut normal = [0f32; 4];
    let v = vector(x, y, 1000.0);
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

/// Noon, the clock stopped, clear weather held and no wanted level, for
/// the same light and the same streets on every run.
fn fix_time_and_weather() -> Step<()> {
    call(SET_CLOCK_TIME, &[int(12), int(0), int(0), flag(false)])?;
    call(PAUSE_CLOCK, &[flag(true), flag(false)])?;
    // instant, and held until CLEAR_WEATHER_TYPE_PERSIST
    call(
        SET_WEATHER_TYPE,
        &[
            u64::from(joaat(b"sunny")),
            flag(true),
            flag(true),
            flag(false),
            f(0.0),
            flag(false),
            flag(false),
        ],
    )?;
    call(SET_MAX_WANTED_LEVEL, &[int(0)])?;
    tracing::info!("bench route: time 12:00 (clock paused), weather clear (held), no wanted level");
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

/// Starts making the car at (x, y, z) facing `heading`.
fn spawn_car(x: f32, y: f32, z: f32, heading: f32) -> Step<Spawning> {
    let token = token_for(VEHICLE_TASK)?;
    // The 96-byte block as the title's own calls fill it: model at +0x00, no
    // setup (-1) at +0x1C, position at +0x20, heading at +0x30, flags
    // 0x10100 at +0x38, -1.0f at +0x54; then the cancel token (0) and the
    // type token.
    let p = vector(x, y, z);
    let mut cells = [0u64; 14];
    cells[0] = CAR_MODEL;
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
    /// The player held at the corner until the ground loads.
    Ground(Instant),
    /// The car being made at the corner.
    Spawn(Spawning),
    Fly(Flight),
    Stopped,
}

struct Flight {
    mover: Entity,
    start: Instant,
    /// The last frame's time, for time-based ground smoothing.
    last: Instant,
    /// The smoothed ground height (none until first found).
    ground: Option<f32>,
    laps: u32,
}

struct Driver {
    phase: Phase,
    /// The elected script thread, and the frame it was last seen.
    chosen: Option<(i64, i64)>,
    election: Option<(i64, Vec<(i64, i64, i64)>)>,
    /// The flight has started.
    started: bool,
    /// The elected thread ended after setup began.
    thread_lost: bool,
}

impl Driver {
    fn new() -> Driver {
        Driver {
            phase: Phase::WaitPlayer,
            chosen: None,
            election: None,
            started: false,
            thread_lost: false,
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

    fn step(&mut self) -> Step<()> {
        let phase = std::mem::replace(&mut self.phase, Phase::Stopped);
        self.phase = match phase {
            Phase::WaitPlayer => {
                if player()?.valid() {
                    tracing::info!(
                        "bench route: downtown: the player is in the world; setup starts in {} s",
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
                fix_time_and_weather()?;
                let me = player()?;
                set_invincible(me)?;
                let (x, y) = CORNER;
                // Held at the corner while the area streams in; the
                // collision is asked for each frame until the ground is found.
                freeze(me, true)?;
                teleport(me, x, y, HOLD_Z)?;
                tracing::info!(
                    "bench route: downtown: waiting for the ground at ({x:.0}, {y:.0}) to load"
                );
                Phase::Ground(Instant::now())
            }
            Phase::Ground(since) => {
                let (x, y) = CORNER;
                let v = vector(x, y, HOLD_Z - 200.0);
                call(REQUEST_COLLISION_AT_COORD, &[v[0], v[1]])?;
                match ground_z(x, y)? {
                    Some(z) => {
                        tracing::info!(
                            "bench route: downtown: the ground loaded in {:.0} s; the car is being made",
                            since.elapsed().as_secs_f32()
                        );
                        // The player beside the corner, the car on it.
                        let me = player()?;
                        teleport(me, x + 3.0, y, z + 1.0)?;
                        freeze(me, false)?;
                        Phase::Spawn(spawn_car(x, y, z + 0.5, 0.0)?)
                    }
                    None if since.elapsed() > GROUND_WAIT => {
                        return Err(RouteError::Failed(format!(
                            "the ground at the corner did not load in {} s",
                            GROUND_WAIT.as_secs()
                        )));
                    }
                    None => Phase::Ground(since),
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
                    let flight = start_flight(car)?;
                    self.started = true;
                    Phase::Fly(flight)
                }
            },
            Phase::Fly(mut flight) => {
                flight.step()?;
                Phase::Fly(flight)
            }
            Phase::Stopped => Phase::Stopped,
        };
        Ok(())
    }
}

/// The flight's start: `mover` made invincible, without collision and
/// frozen in place; then moved each frame.
fn start_flight(mover: Entity) -> Step<Flight> {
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
    let (x, y) = CORNER;
    tracing::info!(
        "bench route: downtown: start (corner {x:.0} {y:.0}, {SIDE:.0} m square, {UP:.0} m up, {SPEED:.0} m/s, a lap about {:.0} s)",
        4.0 * SIDE / SPEED
    );
    let now = Instant::now();
    Ok(Flight {
        mover,
        start: now,
        last: now,
        ground: None,
        laps: 0,
    })
}

impl Flight {
    /// One frame of the flight.
    fn step(&mut self) -> Step<()> {
        let now = Instant::now();
        let t = hold().unwrap_or_else(|| self.start.elapsed().as_secs_f32());
        let dt = now.duration_since(self.last).as_secs_f32();
        if empty() {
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
        self.last = now;
        let ((x, y), heading, laps) = flight_at(t);
        // Follow the ground, smoothed over time; the last height where it
        // has not streamed in yet.
        if let Some(g) = ground_z(x, y)? {
            let alpha = 1.0 - (-dt / GROUND_SMOOTH).exp();
            self.ground = Some(self.ground.map_or(g, |h| h + (g - h) * alpha));
        }
        let z = height(self.ground);
        let p = vector(x, y, z);
        let e = self.mover;
        call(
            SET_ENTITY_COORDS_NO_OFFSET,
            &[e.0[0], e.0[1], p[0], p[1], 0, 0, 0, f(0.0)],
        )?;
        call(SET_ENTITY_HEADING, &[e.0[0], e.0[1], f(heading)])?;
        call(SET_CAM_RELATIVE, &[f(sweep(t)), f(-0.15)])?;
        if laps != self.laps {
            self.laps = laps;
            tracing::info!("bench route: downtown: lap {laps} at {t:.0} s");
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
    if let Err(e) = driver.step() {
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

/// Undoes the player's freeze and collision changes, ignoring errors: the
/// route may already be in a bad state. The route's car is left as it is.
fn release_player() {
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

/// Hooks PLAYER_PED_ID's handler when `LARP_BENCH_ROUTE=downtown`. On
/// another game build, or with a handler not as expected, nothing is placed
/// and the title runs as without it.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes, and no title thread
/// runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) {
    let wanted = match asked(std::env::var("LARP_BENCH_ROUTE").ok().as_deref()) {
        Ok(wanted) => wanted,
        Err(why) => {
            tracing::warn!("bench route: off: {why}");
            return;
        }
    };
    if !wanted {
        return;
    }
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        tracing::warn!("bench route: off: the route knows game build 1.0.2.1 only");
        return;
    }
    for n in ALL {
        if n.rva + 0x100 > size {
            tracing::warn!("bench route: off: {} is outside the image", n.name);
            return;
        }
        // SAFETY: inside the mapped image (checked above); handler_id checks
        // the cold block it follows is inside the image too.
        if unsafe { handler_id(base, size, base + n.rva) } != Some(n.id) {
            tracing::warn!("bench route: off: {} is not where 1.0.2.1 has it", n.name);
            return;
        }
    }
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
        Ok(()) => tracing::info!(
            natives = ALL.len(),
            "bench route: downtown: natives checked; the route runs from the script tick (PLAYER_PED_ID). It changes the time, the weather and the player's place: do not save afterwards"
        ),
        Err(e) => {
            DONE.store(true, Relaxed);
            tracing::warn!("bench route: off: PLAYER_PED_ID not hooked: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_downtown_is_a_route() {
        assert_eq!(asked(None), Ok(false));
        assert_eq!(asked(Some(" ")), Ok(false));
        assert_eq!(asked(Some("Downtown")), Ok(true));
        assert!(asked(Some("drive")).is_err());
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
