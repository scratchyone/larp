//! The frame-replay lab: a capture of the title's frames that plays again
//! through this layer, without the title, as many times as asked, on any
//! build of the layer (HOME-3048, SCR-1658).
//!
//! # What a capture holds
//!
//! A capture is a folder (`LARP_REPLAY_CAPTURE=<dir>`). It is the title's
//! own data and stays on private machines.
//!
//! - **The creation stream, from the device's creation on** (`calls.bin`,
//!   records before the window): every call the title makes on the device,
//!   its heaps, resources, descriptor heaps, fences, queues, pipelines,
//!   root and command signatures, query heaps and list allocators, and the
//!   runtime's calls into this layer that make or change state (title
//!   memory reserved or remapped, streamed mip levels). Played again in
//!   order, they rebuild every object and every table of this layer the
//!   title can see (view records' indices, handles, addresses) exactly as
//!   the run had them. They are small next to a frame's commands.
//! - **Title memory at the window's start** (`memory/`): every committed
//!   page the card can read: the title's graphics reservations and the
//!   memory this layer gave out for heaps, committed resources and
//!   descriptor heaps.
//! - **The card's own state at the window's start** (`card/`,
//!   [`card`]): what the card wrote into title resources and keeps on the
//!   host (targets, written textures and buffers, streamed levels), which
//!   title memory does not hold.
//! - **The window** (`calls.bin`, records from the window's start): every
//!   call of K frames (lists, queues, fences, the device), and the title's
//!   writes to title memory between them, taken at each submission.
//! - **The oracle** (`golden/`): per frame, a hash of every subresource of
//!   every title resource the card holds, and the presented picture, taken
//!   when the frame's work is done.
//!
//! # Playing it
//!
//! `larp replay <dir>` (any build of the engine with this module) reserves
//! the run's addresses first, makes the device headless, plays the creation
//! stream, restores title memory and the card's state, plays the window
//! and writes the same oracle for each frame, with the card's time per
//! list and per pass. Two builds' outputs compare byte for byte.
//!
//! # Rules the format keeps
//!
//! - Objects are named by their address in the captured run; a player keeps
//!   a map from those to its own objects ([`object`]).
//! - Addresses the title or the card can see are the run's: memory this
//!   layer hands out while playing is placed where the run had it
//!   ([`forced_address`]).
//! - Records are in the order the calls returned, across all threads.

pub mod bench;
pub(crate) mod card;
mod custom;
mod gate;
pub(crate) mod mem;
mod methods;
pub mod oracle;
pub mod pack;
pub mod play;
pub mod png;
pub mod probe;
pub mod ranges;
pub(crate) mod rec;
pub(crate) mod side;
#[cfg(test)]
mod tests;
pub mod timing;
pub mod verify;

pub use bench::Bench;

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// What this process does with captures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    /// Nothing: the title runs as always.
    Off = 0,
    /// The title runs and is captured (`LARP_REPLAY_CAPTURE`).
    Capture = 1,
    /// No title: a capture plays (`larp replay`).
    Replay = 2,
}

static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
static CAPTURING: AtomicBool = AtomicBool::new(false);

/// This process's mode.
pub fn mode() -> Mode {
    match MODE.load(Ordering::Relaxed) {
        1 => Mode::Capture,
        2 => Mode::Replay,
        _ => Mode::Off,
    }
}

/// Whether a capture is recording calls now (one relaxed load: the test
/// every recorded method pays when no capture runs).
#[inline]
pub fn capturing() -> bool {
    CAPTURING.load(Ordering::Relaxed)
}

/// Whether a capture plays in this process.
#[inline]
pub fn replaying() -> bool {
    MODE.load(Ordering::Relaxed) == Mode::Replay as u8
}

/// Sets the process's mode; the runtime calls it before the device exists.
pub fn set_mode(mode: Mode) {
    MODE.store(mode as u8, Ordering::Relaxed);
    CAPTURING.store(mode == Mode::Capture, Ordering::Relaxed);
}

/// While playing: the address (and length) the next block of memory this
/// layer gives out must have, as the run had it ([`rec::Ev::Block`]
/// events of the call's thread, taken in order).
pub(crate) fn forced_address(len: usize) -> Option<(usize, usize)> {
    if !replaying() {
        return None;
    }
    play::BLOCKS.with(|b| {
        let mut b = b.borrow_mut();
        let at = b.iter().position(|&(_, l)| l == len)?;
        if at > 0 {
            play::note("a block of the run that no call of the player's took (skipped)");
        }
        b.drain(..at);
        b.pop_front()
    })
}

/// While playing: the player's object for an object of the captured run
/// (by its address there), if it was made.
pub(crate) fn object(run_address: u64) -> Option<crate::object::This> {
    play_objects().get(run_address)
}

/// The map from the run's objects to the player's.
pub(crate) fn play_objects() -> &'static ObjectMap {
    static MAP: std::sync::OnceLock<ObjectMap> = std::sync::OnceLock::new();
    MAP.get_or_init(ObjectMap::default)
}

/// The run's object addresses to the player's objects.
#[derive(Default)]
pub(crate) struct ObjectMap(std::sync::RwLock<std::collections::HashMap<u64, usize>>);

impl ObjectMap {
    pub(crate) fn len(&self) -> usize {
        self.0.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub(crate) fn get(&self, run: u64) -> Option<crate::object::This> {
        if run == 0 {
            return Some(std::ptr::null());
        }
        let map = self.0.read().unwrap_or_else(|e| e.into_inner());
        map.get(&run).map(|&p| p as crate::object::This)
    }

    pub(crate) fn set(&self, run: u64, ours: crate::object::This) {
        let mut map = self.0.write().unwrap_or_else(|e| e.into_inner());
        map.insert(run, ours as usize);
    }

    pub(crate) fn forget(&self, run: u64) {
        let mut map = self.0.write().unwrap_or_else(|e| e.into_inner());
        map.remove(&run);
    }
}

/// The capture's folder and its last frame, from the environment
/// (`LARP_REPLAY_CAPTURE=<dir>`, `LARP_REPLAY_FRAMES=<last frame>`, default
/// 600).
struct Config {
    dir: std::path::PathBuf,
    last: u64,
    /// `LARP_REPLAY_WINDOW=<frame>`: after that frame's present, the card's
    /// state and the fences' values are taken, so a player can start there
    /// (`play::Options::trim`).
    window: Option<u64>,
    after: Option<u64>,
    /// `LARP_REPLAY_WINDOW=route[:<seconds>]`: the window opens at the
    /// first present that many seconds (default 10) after a bench route's
    /// flight starts ([`route_started`]).
    route_delay: Option<std::time::Duration>,
    /// The frame the window opened at (0: none open).
    opened: std::sync::atomic::AtomicU64,
    /// `LARP_REPLAY_WINDOWS=<n>` (default 1): windows in one boot, each
    /// armed again (the `arm` file made again, the next bench route
    /// started) after the one before ends; the capture ends after the last.
    windows: u32,
    /// Windows done so far (the next window's index).
    index: std::sync::atomic::AtomicU32,
}

static FENCES: std::sync::Mutex<std::collections::BTreeSet<u64>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

pub(crate) fn fences_made(fence: u64) {
    FENCES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(fence);
}

pub(crate) fn fences_gone(fence: u64) {
    FENCES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&fence);
}

/// The window opens: the card's state (`card.pack`) and every live fence's
/// value, after a drain.
fn open_window(config: &Config, frame: u64) {
    let started = std::time::Instant::now();
    mem::window_opens();
    let index = config.index.load(Ordering::Relaxed);
    let tally = card::Pack::create(&config.dir.join(pack_name(index)))
        .and_then(|mut pack| card::snapshot_counted(&mut pack));
    for &f in FENCES.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        let mut r = rec::Rec::event(rec::Ev::Fence);
        r.v(f).v(crate::fence::value(f as crate::object::This));
        r.finish();
    }
    let mut r = rec::Rec::event(rec::Ev::Window);
    r.v(frame).v(index);
    r.finish();
    // The next window is armed again: the arm file is made anew, the next
    // route starts anew.
    if config.window == Some(u64::MAX) {
        let _ = std::fs::remove_file(config.dir.join("arm"));
    }
    route_window_taken();
    match tally {
        Ok(t) => {
            tracing::info!(frame, ms = started.elapsed().as_millis() as u64, tally = ?t, "replay capture: the window opens")
        }
        Err(e) => {
            tracing::error!(%e, frame, "replay capture: the card's state could not be taken; a trimmed play of this capture will differ")
        }
    }
}

/// Window `index`'s card state file: `card.pack` for the first (as
/// single-window captures have it), `card-<n>.pack` after.
pub(crate) fn pack_name(index: u32) -> String {
    if index == 0 {
        "card.pack".into()
    } else {
        format!("card-{index}.pack")
    }
}

static CONFIG: std::sync::OnceLock<Option<Config>> = std::sync::OnceLock::new();
static FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Starts a capture if the environment asks for one: the first call into
/// this layer that can come before the device (a reservation, the
/// device's creation) calls it. The tables get their recording methods
/// here, before any object of theirs exists.
pub(crate) fn init() {
    CONFIG.get_or_init(|| {
        if mode() == Mode::Replay {
            return None;
        }
        let dir = std::env::var_os("LARP_REPLAY_CAPTURE")?;
        let dir = std::path::PathBuf::from(dir);
        let last = std::env::var("LARP_REPLAY_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
        if let Err(e) = std::fs::create_dir_all(&dir).and_then(|()| rec::open(&dir.join("calls.bin"))) {
            tracing::error!(%e, dir = %dir.display(), "replay capture: the folder could not be made; no capture");
            return None;
        }
        methods::install();
        set_mode(Mode::Capture);
        let mut r = rec::Rec::event(rec::Ev::Meta);
        let mut meta = format!(
            "version=1\nengine={}\nlast={last}\npid={}\nconsole={}\ncard_budget={}\n",
            env!("CARGO_PKG_VERSION"),
            std::process::id(),
            u8::from(crate::console::current() == crate::console::Console::SeriesS),
            crate::cardmem::asked().unwrap_or(0),
        );
        // The run's switches (the settings menu's choices are env by now),
        // so a player runs as the run did unless an arm says otherwise.
        let mut vars: Vec<(String, String)> = std::env::vars()
            .filter(|(k, _)| (k.starts_with("LARP_") || k.starts_with("DARNER_")) && !k.starts_with("LARP_REPLAY") && k != "LARP_CAPTURE")
            .collect();
        vars.sort();
        for (k, v) in vars {
            if !v.contains('\n') {
                meta.push_str(&format!("env.{k}={v}\n"));
            }
        }
        r.raw(meta.as_bytes());
        r.finish();
        // `LARP_REPLAY_ORACLE=<first>:<end>`: the golden oracle of those
        // frames (as `larp replay` writes it), into `<dir>/golden`;
        // `LARP_REPLAY_ORACLE=window[:<n>]`: of the window's (first n) frames.
        if let Some(frames) = std::env::var("LARP_REPLAY_ORACLE").ok().and_then(|v| oracle_frames(&v))
            && let Err(e) = bench::start_live(&dir.join("golden"), frames)
        {
            tracing::error!(%e, "replay capture: no golden oracle");
        }
        tracing::info!(dir = %dir.display(), last, methods = methods::METHODS.len(), "replay capture: recording from here");
        // `LARP_REPLAY_WINDOW=<frame>`, or `arm`: the first present after a
        // file `<dir>/arm` appears. `LARP_REPLAY_AFTER=<frames>`: the capture
        // ends that many frames after the window (else at `last`).
        let window_env = std::env::var("LARP_REPLAY_WINDOW").ok();
        let route_delay = window_env.as_deref().and_then(route_delay);
        let window = match window_env.as_deref() {
            Some("arm") => Some(u64::MAX),
            _ if route_delay.is_some() => Some(u64::MAX - 1),
            Some(v) => v.parse().ok(),
            None => None,
        };
        let after = std::env::var("LARP_REPLAY_AFTER").ok().and_then(|v| v.parse().ok());
        mem::LEAN.store(std::env::var("LARP_REPLAY_LEAN").is_ok_and(|v| v == "1"), Ordering::Relaxed);
        // With windows of their own length the capture ends after the last
        // window; `LARP_REPLAY_FRAMES` then only caps it if it is set.
        let last = if after.is_some() && std::env::var_os("LARP_REPLAY_FRAMES").is_none() { u64::MAX } else { last };
        let windows = std::env::var("LARP_REPLAY_WINDOWS").ok().and_then(|v| v.parse().ok()).filter(|&n: &u32| n >= 1).unwrap_or(1);
        Some(Config { dir, last, window, after, route_delay, opened: std::sync::atomic::AtomicU64::new(0), windows, index: std::sync::atomic::AtomicU32::new(0) })
    });
}

/// The device was made (as `crate::device::create` hands it out): its
/// address in this run and its creation parameters' first word.
pub(crate) fn device_made(device: crate::object::This, version: u32, newer: bool) {
    if !capturing() {
        return;
    }
    let mut r = rec::Rec::event(rec::Ev::Device);
    r.p(device).v(version).v(u8::from(newer));
    r.finish();
}

/// The runtime reserved title memory (`crate::regions::reserved`).
pub(crate) fn reserved(base: usize, len: usize, kind: u32, flags: u64, protect: u32, placed: bool) {
    init();
    if !capturing() {
        return;
    }
    let mut r = rec::Rec::event(rec::Ev::Reserved);
    r.v(base as u64)
        .v(len as u64)
        .v(kind)
        .v(flags)
        .v(protect)
        .v(u8::from(placed));
    r.finish();
    mem::reserved_seen(base, len, kind & 0x0020_0000 != 0);
}

/// The runtime remapped title memory.
pub(crate) fn remapped(at: usize, len: usize) {
    if !capturing() {
        return;
    }
    let mut r = rec::Rec::event(rec::Ev::Remapped);
    r.v(at as u64).v(len as u64);
    r.finish();
}

/// A present returned: the frame's end; past the last frame, the capture
/// ends.
pub(crate) fn frame_presented() {
    let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
    let config = match CONFIG.get() {
        Some(Some(config)) => Some(config),
        _ => None,
    };
    let opens = config.is_some_and(|config| {
        config.opened.load(Ordering::Relaxed) == 0
            && (config.window == Some(frame)
                || (config.window == Some(u64::MAX) && config.dir.join("arm").exists())
                || config.route_delay.is_some_and(route_due))
    });
    // The card's state is read here (the oracle's frame, the window's
    // pack) with the title's other submissions held ([`gate`]).
    let reads = opens || bench::reads_at_present();
    let step = || {
        bench::presented();
        let mut r = rec::Rec::event(rec::Ev::Frame);
        r.v(frame);
        r.finish();
        if let Some(config) = config
            && opens
        {
            config.opened.store(frame, Ordering::Relaxed);
            // Every frame of the window sends what the title wrote and the
            // oracle reads the card: the title's watchdog is fed until it
            // ends.
            crate::pipeline::fed_hold(true);
            open_window(config, frame);
            bench::window_opens(
                frame,
                config.after.unwrap_or(config.last.saturating_sub(frame)),
            );
        }
    };
    if reads && capturing() {
        crate::pipeline::fed_while(|| gate::closed(step));
    } else {
        step();
    }
    let Some(config) = config else { return };
    let opened = config.opened.load(Ordering::Relaxed);
    if opened != 0 {
        static LAST: std::sync::Mutex<Option<(std::time::Instant, u64)>> =
            std::sync::Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = (std::time::Instant::now(), rec::written());
        if let Some((at, bytes)) = *last {
            tracing::info!(
                frame,
                ms = now.0.duration_since(at).as_millis() as u64,
                mb = (now.1 - bytes) >> 20,
                "replay capture: a window frame"
            );
        }
        *last = Some(now);
    }
    let window_ends = config
        .after
        .is_some_and(|after| opened != 0 && frame >= opened + after);
    if window_ends {
        let index = config.index.fetch_add(1, Ordering::Relaxed);
        let mut r = rec::Rec::event(rec::Ev::WindowEnd);
        r.v(index);
        r.finish();
        mem::window_closes();
        crate::pipeline::fed_hold(false);
        config.opened.store(0, Ordering::Relaxed);
        tracing::info!(index, frame, "replay capture: the window ends");
    }
    let ends = if config.after.is_some() {
        config.index.load(Ordering::Relaxed) >= config.windows || frame >= config.last
    } else {
        frame >= config.last
    };
    if ends {
        finish(config);
    }
}

fn finish(config: &Config) {
    if !CAPTURING.swap(false, Ordering::Relaxed) {
        return;
    }
    rec::Rec::event(rec::Ev::End).finish();
    if let Err(e) = bench::finish() {
        tracing::error!(%e, "replay capture: the golden oracle's files");
    }
    let bytes = rec::close();
    if let Err(e) = std::fs::write(config.dir.join("ranges.tsv"), mem::ranges_tsv()) {
        tracing::error!(%e, "replay capture: ranges.tsv not written");
    }
    let (pages, saved) = mem::unchanged();
    tracing::info!(
        bytes,
        frames = FRAME.load(Ordering::Relaxed),
        unchanged_pages = pages,
        unchanged_mb = saved >> 20,
        "replay capture: done"
    );
}

/// `route` or `route:<seconds>`: the delay after a bench route's start.
fn route_delay(text: &str) -> Option<std::time::Duration> {
    let rest = text.trim().strip_prefix("route")?;
    let seconds: f64 = match rest.strip_prefix(':') {
        Some(s) => s.trim().parse().ok()?,
        None if rest.is_empty() => 10.0,
        None => return None,
    };
    (seconds >= 0.0 && seconds.is_finite()).then(|| std::time::Duration::from_secs_f64(seconds))
}

static ROUTE_STARTED: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);

/// A bench route's flight starts (`larp-hle` `benchroute`, its
/// `bench route: <name>: start` line): `LARP_REPLAY_WINDOW=route` counts
/// from here; each start arms the next window (a playlist of routes, one
/// window each).
pub fn route_started() {
    *ROUTE_STARTED.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
}

fn route_due(delay: std::time::Duration) -> bool {
    ROUTE_STARTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some_and(|at| at.elapsed() >= delay)
}

/// A window opened: the route that armed it is spent.
fn route_window_taken() {
    *ROUTE_STARTED.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// `LARP_REPLAY_ORACLE`'s frames: `<first>:<end>`, `window` (the window's
/// frames, set when it opens: [`bench::window_opens`]) or `window:<n>` (its
/// first n frames only: each costs a drain and a full read back).
fn oracle_frames(text: &str) -> Option<bench::LiveFrames> {
    let text = text.trim();
    if text == "window" {
        return Some(bench::LiveFrames::Window { most: None });
    }
    if let Some(n) = text.strip_prefix("window:") {
        return Some(bench::LiveFrames::Window {
            most: Some(n.trim().parse().ok().filter(|&n| n > 0)?),
        });
    }
    let (a, b) = text.split_once(':')?;
    Some(bench::LiveFrames::Range(
        a.trim().parse().ok()?,
        b.trim().parse().ok()?,
    ))
}

/// Ends recording at once (the stream failed).
pub(crate) fn stop_capturing() {
    CAPTURING.store(false, Ordering::Relaxed);
}
