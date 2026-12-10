//! `LARP_PRESET_DUMP=1`: logs the title's settings presets at boot
//! (HOME-3110), log only. The title's boot fills its settings block with
//! code defaults, then overlays one entry of `platform:/data/settings/presets.zmt`
//! picked by its platform tier (`0xbeefbabe` Series X, `0xdeadbeef` Series S)
//! in `frame_settings_overlay_platform_preset_q` (detoured here). The entries
//! of that file sit in a hash map in the settings manager; the menu's quality
//! presets are entries of the same map.
//!
//! In place of the overlay: the block before it is copied, the overlay runs,
//! and every field that changed is logged (what the platform entry sets).
//! Then every key of the map is listed, and each entry is overlaid onto a
//! scratch copy of the block before the overlay through the title's own
//! preset apply, and the fields where it differs from the block after the
//! platform overlay are logged. The live block is not written by anything
//! here; the scratch copies are leaked (their members may own memory the
//! parser allocated).

use std::sync::atomic::{AtomicUsize, Ordering};

use larp_game::settings::{BLOCK_SIZE, Kind, SETTINGS, Target};

static OVERLAY: AtomicUsize = AtomicUsize::new(0);
static APPLY: AtomicUsize = AtomicUsize::new(0);
static MAP_AT: AtomicUsize = AtomicUsize::new(0);

/// The settings block's string member (`system/videoCardDescription`, 16
/// bytes with an inline flag in the top bit of its last byte); a scratch
/// copy gets an empty one so the two never share a heap buffer.
const STRING_AT: usize = 0x668;

/// Detours the overlay where `LARP_PRESET_DUMP` asks for it and this build
/// has its addresses. Call before the title runs.
pub fn install(hash: &str, base: usize) {
    if !larp_core::switch::on("LARP_PRESET_DUMP") {
        return;
    }
    let Some(d) = larp_game::hooks::hooks(hash).and_then(|h| h.preset_dump) else {
        tracing::warn!("preset dump: LARP_PRESET_DUMP set, but this build has no addresses for it; off");
        return;
    };
    let apply = &d.apply;
    // SAFETY: the title's image mapped at `base`; `entry` lies in its text.
    let found = unsafe { std::slice::from_raw_parts((base + apply.rva) as *const u8, apply.entry.len()) };
    if found != apply.entry {
        tracing::warn!("preset dump: the preset apply at title+{:#x} is not as expected; off", apply.rva);
        return;
    }
    APPLY.store(base + apply.rva, Ordering::Relaxed);
    MAP_AT.store(d.map_at, Ordering::Relaxed);
    let f = &d.overlay;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, overlaying as *const () as usize, &OVERLAY) } {
        Ok(()) => tracing::info!("preset dump: on (platform preset overlay at title+{:#x})", f.rva),
        Err(e) => tracing::warn!("preset dump: overlay at title+{:#x} not placed: {e}; off", f.rva),
    }
}

type Overlay = extern "system" fn(usize, *mut u8) -> u32;
type Apply = extern "system" fn(usize, u32, *mut u8) -> u32;

fn key_at(at: usize) -> Option<(&'static str, Kind)> {
    SETTINGS.iter().find_map(|s| match s.target {
        Target::Field { at: a, kind } if a == at => Some((s.key, kind)),
        _ => None,
    })
}

fn show(block: &[u8], at: usize, kind: Option<Kind>) -> String {
    let word = |at: usize| u32::from_le_bytes(block[at..at + 4].try_into().expect("4 bytes"));
    match kind {
        Some(Kind::Bool) => block[at].to_string(),
        Some(Kind::F32) => f32::from_bits(word(at)).to_string(),
        Some(Kind::U32) => word(at).to_string(),
        Some(Kind::I32) => (word(at) as i32).to_string(),
        None => {
            let w = word(at);
            let f = f32::from_bits(w);
            if w > 0xFFFF && f.is_finite() && f.abs() < 1e6 { format!("{w:#x} ({f})") } else { format!("{w:#x}") }
        }
    }
}

/// One line per changed field, `a` → `b`: by aligned 4-byte words, a word
/// holding a one-byte field larp knows (a bool) by its bytes; the string
/// member is skipped.
fn diff(tag: &str, key: u32, a: &[u8], b: &[u8]) -> usize {
    let mut n = 0;
    for at in (0x8..BLOCK_SIZE - 3).step_by(4) {
        if a[at..at + 4] == b[at..at + 4] || (STRING_AT..STRING_AT + 16).contains(&at) {
            continue;
        }
        let bytewise = (0..4).any(|i| matches!(key_at(at + i), Some((_, Kind::Bool))));
        if bytewise {
            for p in (at..at + 4).filter(|&p| a[p] != b[p]) {
                n += 1;
                tracing::info!(
                    preset = format_args!("{key:#010x}"),
                    field = format_args!("{p:#05x}"),
                    larp_key = key_at(p).map_or("", |(k, _)| k),
                    before = a[p],
                    after = b[p],
                    "preset dump: {tag}"
                );
            }
        } else {
            n += 1;
            let known = key_at(at);
            let kind = known.map(|(_, k)| k);
            tracing::info!(
                preset = format_args!("{key:#010x}"),
                field = format_args!("{at:#05x}"),
                larp_key = known.map_or("", |(k, _)| k),
                before = show(a, at, kind),
                after = show(b, at, kind),
                "preset dump: {tag}"
            );
        }
    }
    n
}

/// The keys of the preset map at `mgr + map_at`: a group count (a power of
/// two), then the groups' address at +8; a group is 16 control bytes (top
/// bit set: empty) and 16 slots of 16 bytes (the key, then at +8 the
/// entry's document node).
fn keys(mgr: usize, map_at: usize) -> Vec<u32> {
    // SAFETY: the manager the title passed, alive across this call; the
    // map's layout as its own lookup reads it.
    unsafe {
        let groups = ((mgr + map_at) as *const u32).read() as usize;
        let table = ((mgr + map_at + 8) as *const usize).read();
        if table == 0 || groups == 0 || groups > 4096 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for g in 0..groups {
            let group = table + g * 0x110;
            for i in 0..16 {
                let control = (group as *const u8).add(i).read();
                if control & 0x80 == 0 {
                    let slot = group + 0x10 + i * 16;
                    if (slot as *const usize).add(1).read() != 0 {
                        out.push((slot as *const u32).read());
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }
}

/// In place of `frame_settings_overlay_platform_preset_q(manager, block)`.
extern "system" fn overlaying(mgr: usize, block: *mut u8) -> u32 {
    // SAFETY: the function as it was.
    let original: Overlay = unsafe { std::mem::transmute(OVERLAY.load(Ordering::Acquire)) };
    // SAFETY: the title's settings block, `BLOCK_SIZE` bytes, on its stack.
    let before: Vec<u8> = unsafe { std::slice::from_raw_parts(block, BLOCK_SIZE) }.to_vec();
    let result = original(mgr, block);
    // SAFETY: as above, after the overlay.
    let after: Vec<u8> = unsafe { std::slice::from_raw_parts(block, BLOCK_SIZE) }.to_vec();
    let platform = u32::from_le_bytes(after[0x6F0..0x6F4].try_into().expect("4 bytes"));
    let n = diff("platform preset sets", platform, &before, &after);
    tracing::info!(preset = format_args!("{platform:#010x}"), fields = n, found = result, "preset dump: platform preset overlay done");
    let map_at = MAP_AT.load(Ordering::Relaxed);
    let all = keys(mgr, map_at);
    tracing::info!(
        count = all.len(),
        keys = format_args!("{}", all.iter().map(|k| format!("{k:#010x}")).collect::<Vec<_>>().join(" ")),
        "preset dump: keys of the preset map"
    );
    // SAFETY: the title's own preset apply, checked at install, called on
    // the thread and in the state its own overlay just ran in.
    let apply: Apply = unsafe { std::mem::transmute(APPLY.load(Ordering::Relaxed)) };
    for key in all {
        let mut scratch = before.clone();
        scratch[STRING_AT..STRING_AT + 16].fill(0);
        let mut scratch = std::mem::ManuallyDrop::new(scratch);
        let found = apply(mgr, key, scratch.as_mut_ptr());
        let n = diff("preset differs from the platform block", key, &after, &scratch);
        tracing::info!(preset = format_args!("{key:#010x}"), fields = n, found, "preset dump: preset compared");
    }
    result
}
