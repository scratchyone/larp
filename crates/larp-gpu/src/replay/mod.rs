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
pub mod oracle;
pub mod png;
pub mod ranges;
pub mod timing;

pub use bench::{Bench, PlayOptions};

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

thread_local! {
    static FORCED: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
}

/// While playing: the address (and length) the next block of memory this
/// layer gives out on this thread must have, as the run had it. The player
/// sets it around a creation call; [`forced_address`] takes it.
pub(crate) fn force_next_address(at: usize, len: usize) {
    FORCED.with(|f| f.set(Some((at, len))));
}

/// The address the block being given out must have, if a player forces one
/// (taken: the next block is free again).
pub(crate) fn forced_address() -> Option<(usize, usize)> {
    if !replaying() {
        return None;
    }
    FORCED.with(|f| f.take())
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

/// Plays the capture in `dir` (`larp replay`): the creation stream, title
/// memory and the card's state, then the window's frames as `opts` says,
/// each between [`Bench::frame_begin`] and [`Bench::frame_end`], with the
/// oracle written after each. HOME-3048 writes it; until then, an error.
pub fn play(dir: &std::path::Path, opts: &PlayOptions) -> anyhow::Result<()> {
    let _ = (dir, opts);
    anyhow::bail!("replay::play: not written yet (HOME-3048)")
}
