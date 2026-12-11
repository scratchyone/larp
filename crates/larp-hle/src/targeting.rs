//! Two targeting modes: the player's own (the title's setting, used with a
//! pad) and one for the mouse (`mouse_targeting` in `controls.ini`, Free Aim
//! by default), for build 1.0.2.1.
//!
//! The title copies the targeting part of its settings block into live
//! globals each time it applies the block (the callback at
//! [`APPLY_CALLBACK`]: `+0x248` mode, `+0x24C` aim-assist strength, `+0x254`
//! soft lock), and its getters read those globals. While the keyboard and
//! mouse are the device in use (`gameinput::device`), the globals get the
//! mouse's mode; once a pad is used, the player's values go back. Only the
//! live globals change: the settings block, which the title saves, is never
//! written, so neither mode ever reaches the save.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;

const APPLY_CALLBACK: usize = 0x019c_6160;
/// The callback's first instructions: `mov eax, [rdx+0x3a0]`,
/// `mov [rip+0x6da071c], eax`, `mov eax, [rdx+0x248]`, `mov [rip+..`.
const APPLY_CALLBACK_BYTES: [u8; 20] = [
    0x8b, 0x82, 0xa0, 0x03, 0x00, 0x00, 0x89, 0x05, 0x1c, 0x07, 0xda, 0x06, 0x8b, 0x82, 0x48, 0x02, 0x00, 0x00,
    0x89, 0x05,
];
const MODE: usize = 0x0876_688c;
const STRENGTH: usize = 0x06b4_2bac;
const SOFT_LOCK: usize = 0x0876_6898;
const BLOCK_MODE: usize = 0x248;
const BLOCK_STRENGTH: usize = 0x24c;
const BLOCK_SOFT_LOCK: usize = 0x254;

/// The title's targeting modes.
const FULL: u32 = 0;
const PARTIAL: u32 = 1;
const FREE: u32 = 2;

/// What the mouse aims with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MouseTargeting {
    /// Free Aim with no assist (the PC default).
    Free = 0,
    Partial = 1,
    Full = 2,
    /// The player's own (pad) targeting.
    SameAsController = 3,
}

impl MouseTargeting {
    /// `free`, `partial`, `full` or `controller`; anything else is Free Aim.
    pub fn parse(v: &str) -> Self {
        match v.trim().to_ascii_lowercase().as_str() {
            "partial" | "assisted_partial" => Self::Partial,
            "full" | "assisted" | "assisted_full" => Self::Full,
            "controller" | "pad" | "same" | "off" => Self::SameAsController,
            _ => Self::Free,
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Partial,
            2 => Self::Full,
            3 => Self::SameAsController,
            _ => Self::Free,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Values {
    mode: u32,
    strength: u32,
    soft_lock: u8,
}

/// The values the globals should hold: the player's, or the mouse's mode
/// (Free Aim with the assist off; an assisted mode keeps the player's
/// strength and soft lock).
pub(crate) fn wanted(kbm: bool, mouse: MouseTargeting, player: Values) -> Values {
    if !kbm {
        return player;
    }
    match mouse {
        MouseTargeting::SameAsController => player,
        MouseTargeting::Free => Values { mode: FREE, strength: 0, soft_lock: 0 },
        MouseTargeting::Partial => Values { mode: PARTIAL, ..player },
        MouseTargeting::Full => Values { mode: FULL, ..player },
    }
}

static BASE: AtomicUsize = AtomicUsize::new(0);
/// The player's values, from the block the title applied last.
static PLAYER: Mutex<Option<Values>> = Mutex::new(None);
/// What [`tick`] last wrote (`u32::MAX`: nothing of ours in the globals).
static WRITTEN_MODE: AtomicU32 = AtomicU32::new(u32::MAX);

fn diag() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_TARGETING_DIAG").is_ok_and(|v| v.trim() == "1"))
}

/// # Safety
/// `BASE` is set: the known build's image.
unsafe fn read(base: usize) -> Values {
    // SAFETY: the caller's; the RVAs lie in the image's `.data`.
    unsafe {
        Values {
            mode: ((base + MODE) as *const u32).read_volatile(),
            strength: ((base + STRENGTH) as *const u32).read_volatile(),
            soft_lock: ((base + SOFT_LOCK) as *const u8).read_volatile(),
        }
    }
}

/// # Safety
/// As [`read`].
unsafe fn write(base: usize, v: Values) {
    // SAFETY: as [`read`]; the title writes these from one callback only.
    unsafe {
        ((base + MODE) as *mut u32).write_volatile(v.mode);
        ((base + STRENGTH) as *mut u32).write_volatile(v.strength);
        ((base + SOFT_LOCK) as *mut u8).write_volatile(v.soft_lock);
    }
}

/// Turns the two modes on when the image is build 1.0.2.1 (the apply
/// callback's bytes match).
///
/// # Safety
/// `base` is the mapped title image.
pub unsafe fn install(base: usize) {
    if mouse_targeting_off() {
        return;
    }
    // SAFETY: the caller's image; 20 bytes inside its `.text`.
    let found = unsafe { std::slice::from_raw_parts((base + APPLY_CALLBACK) as *const u8, APPLY_CALLBACK_BYTES.len()) };
    if found != APPLY_CALLBACK_BYTES {
        tracing::warn!("targeting: the title's settings callback differs (another build?): one targeting mode for every device");
        return;
    }
    BASE.store(base, Ordering::Release);
    tracing::info!(mouse = ?crate::modules::gameinput::mouse::mouse_targeting(), "targeting: separate mouse targeting on");
}

fn mouse_targeting_off() -> bool {
    std::env::var("LARP_MOUSE_TARGETING").is_ok_and(|v| MouseTargeting::parse(&v) == MouseTargeting::SameAsController)
}

/// At the entry of `frame_settings_mgr_apply`: the player's targeting, from
/// the block the title is about to apply (its callback then puts it in the
/// globals, and the next [`tick`] puts the mouse's back if it is in use).
///
/// # Safety
/// `block` is the title's settings block, readable.
pub unsafe fn applying(block: *const u8) {
    if BASE.load(Ordering::Acquire) == 0 {
        return;
    }
    // SAFETY: the caller's block; the offsets lie inside its 0x6F8 bytes.
    let v = unsafe {
        Values {
            mode: block.add(BLOCK_MODE).cast::<u32>().read_unaligned(),
            strength: block.add(BLOCK_STRENGTH).cast::<u32>().read_unaligned(),
            soft_lock: block.add(BLOCK_SOFT_LOCK).read(),
        }
    };
    if v.mode > FREE {
        return;
    }
    let mut player = PLAYER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if *player != Some(v) {
        tracing::info!(?v, "targeting: the player's (controller) targeting");
    }
    *player = Some(v);
    WRITTEN_MODE.store(u32::MAX, Ordering::Relaxed);
}

/// On each input poll: the globals get the targeting of the device in use.
pub fn tick(kbm: bool) {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return;
    }
    let written = WRITTEN_MODE.load(Ordering::Relaxed);
    if !kbm && written == u32::MAX {
        return;
    }
    let mut player = PLAYER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // SAFETY: `BASE` is set only for the known build.
    let live = unsafe { read(base) };
    let player = *player.get_or_insert(live);
    let want = wanted(kbm, crate::modules::gameinput::mouse::mouse_targeting(), player);
    if live != want {
        // SAFETY: as above.
        unsafe { write(base, want) };
        if diag() || (written != u32::MAX) != kbm {
            tracing::info!(kbm, ?live, ?want, "targeting: the device in use changed");
        }
    }
    WRITTEN_MODE.store(if kbm { want.mode } else { u32::MAX }, Ordering::Relaxed);
}

/// The live targeting mode (for the look diagnostics); `None` when off.
pub fn live_mode() -> Option<u32> {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: `BASE` is set only for the known build.
    (base != 0).then(|| unsafe { read(base) }.mode)
}

#[cfg(test)]
mod tests {
    use super::{wanted, MouseTargeting, Values, FREE, FULL, PARTIAL};

    const PLAYER: Values = Values { mode: PARTIAL, strength: 3, soft_lock: 1 };

    #[test]
    fn a_pad_always_gets_the_players_targeting() {
        for mouse in [MouseTargeting::Free, MouseTargeting::Partial, MouseTargeting::Full, MouseTargeting::SameAsController] {
            assert_eq!(wanted(false, mouse, PLAYER), PLAYER);
        }
    }

    #[test]
    fn the_mouse_gets_free_aim_with_no_assist_by_default() {
        assert_eq!(MouseTargeting::parse(""), MouseTargeting::Free);
        assert_eq!(
            wanted(true, MouseTargeting::Free, PLAYER),
            Values { mode: FREE, strength: 0, soft_lock: 0 }
        );
    }

    #[test]
    fn an_assisted_mouse_mode_keeps_the_players_strength() {
        assert_eq!(wanted(true, MouseTargeting::Full, PLAYER), Values { mode: FULL, ..PLAYER });
        assert_eq!(wanted(true, MouseTargeting::SameAsController, PLAYER), PLAYER);
    }

    #[test]
    fn mouse_targeting_words_parse() {
        assert_eq!(MouseTargeting::parse(" Partial "), MouseTargeting::Partial);
        assert_eq!(MouseTargeting::parse("full"), MouseTargeting::Full);
        assert_eq!(MouseTargeting::parse("controller"), MouseTargeting::SameAsController);
        for m in [MouseTargeting::Free, MouseTargeting::Partial, MouseTargeting::Full, MouseTargeting::SameAsController] {
            assert_eq!(MouseTargeting::from_u8(m as u8), m);
        }
    }
}
