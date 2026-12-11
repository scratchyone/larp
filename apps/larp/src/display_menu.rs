//! Narrow native `Settings -> Display` UI hook for larp-owned Display settings.
//!
//! Version-gated by executable BLAKE3 (`larp_game::hooks::DisplayMenu`) and
//! signature-checked via `larp_loader::detour` before any byte is written. On
//! unknown builds or mismatched prologues, [`install`] refuses cleanly and
//! leaves the title's UI untouched.
//!
//! Every option surfaced here is read from and persisted through the existing
//! `larp_hle::settings` (`settings.ini`) path so changes stay synchronized
//! across tab switches, the F10 overlay, and restarts.

use std::collections::HashMap;
use std::ffi::{CString, c_char, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use larp_game::hooks::DisplayMenu;
use larp_game::settings::{SETTINGS, Setting};

/// Bounded synthetic GXT2 hash range reserved for our group/item labels and
/// descriptions (`SYNTH_HASH_BASE..SYNTH_HASH_END`). Any native hash outside
/// this narrow 256-slot window bypasses our lookup table completely and is
/// forwarded directly to the title's original `CTextDatabase::Lookup`.
const SYNTH_HASH_BASE: u32 = 0xAB10_0000;
const SYNTH_HASH_END: u32 = SYNTH_HASH_BASE + 0x0100;
/// The PC tab's groups, in order: group `i`'s header is text hash
/// `SYNTH_HASH_BASE + i`.
const GROUPS: &[&str] = &[
    "QUALITY",
    "UPSCALING",
    "FRAME GENERATION",
    "OUTPUT",
    "IMAGE",
    "ADVANCED GRAPHICS",
    "OTHER",
];
#[cfg(test)]
const GROUP_HASH: u32 = SYNTH_HASH_BASE;
#[cfg(test)]
const GROUP_TITLE: &str = GROUPS[0];
/// The PC tab's own label.
const TAB_LABEL_HASH: u32 = SYNTH_HASH_BASE + 0x10;
const TAB_LABEL: &str = "PC";
/// The first hash handed to row texts.
const FIRST_ROW_TEXT: u32 = SYNTH_HASH_BASE + 0x11;
/// `joaat("larp")`: the PC tab's id among the settings app's categories.
const PC_TAB_ID: u32 = 0x7A20_EF7B;
/// `joaat("pc")`: the key a category carries beside its id.
const PC_TAB_KEY: u32 = 0x4675_0AA6;

/// Larp-owned Display settings surfaced in `Settings -> Display`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WidgetKind {
    /// Native boolean toggle switch (`off_idx` = Off, `on_idx` = On).
    Toggle {
        off_idx: usize,
        on_idx: usize,
        default_on: bool,
    },
    /// Native integer stepper cycling `0 = default`, `1..=choices.len()`.
    /// Displays the active value name in the row label (e.g. `Frame-rate cap: 60`)
    /// and the full numbered legend in the right-pane description.
    Stepper,
}

#[derive(Clone, Copy, Debug)]
struct DisplayEntry {
    key: &'static str,
    kind: WidgetKind,
    /// Index into [`GROUPS`].
    group: u8,
}

const fn step(key: &'static str, group: u8) -> DisplayEntry {
    DisplayEntry { key, kind: WidgetKind::Stepper, group }
}

/// Every row of the PC tab, by group: larp's tested options, then the
/// title's own quality fields whose effect HOME-3013 read in the code.
const DISPLAY_ENTRIES: &[DisplayEntry] = &[
    // HOME-3099's rows: shown once its `Setting`s are in the build.
    step("graphics_preset", 0),
    step("auto_quality", 0),
    step("auto_quality_target", 0),
    step("upscaler", 1),
    step("upscaler_mode", 1),
    step("upscaler_sharpening", 1),
    step("ray_reconstruction", 1),
    step("scaling_mode", 1),
    step("frame_generation", 2),
    step("frame_generation_mode", 2),
    step("frame_generation_target", 2),
    step("frame_generator", 2),
    step("reflex", 2),
    step("frame_rate", 3),
    step("sync_interval", 3),
    step("resolution", 3),
    step("exposure", 3),
    step("hud_placement", 3),
    step("hud_scale", 3),
    step("taa", 4),
    step("texture_detail", 4),
    DisplayEntry {
        key: "motion_blur",
        kind: WidgetKind::Toggle {
            off_idx: 1,
            on_idx: 2,
            default_on: true,
        },
        group: 4,
    },
    step("motion_blur_limit", 4),
    step("motion_blur_scale", 4),
    step("directional_shadow_quality", 5),
    step("local_shadow_quality", 5),
    step("rt_directional_shadows", 5),
    step("rt_local_shadows", 5),
    step("global_illumination_quality", 5),
    step("bvh_quality", 5),
    step("reflection_quality", 5),
    step("volumetrics_lighting_quality", 5),
    step("tree_quality", 5),
    step("texture_level_bias", 5),
    step("first_person", 6),
    step("nvapi_cvv", 6),
    step("language", 6),
];

struct ItemSpec {
    key: &'static str,
    kind: WidgetKind,
    group: u8,
    item_id: u32,
    label_hash: u32,
    /// Alternate synthetic GXT2 hash resolving identically to `label_hash`;
    /// flipping `+0x1C` between the two via `notify_int` forces Scaleform to
    /// re-query `CTextDatabase::Lookup` and redraw the row label live.
    alt_label_hash: u32,
    desc_hash: u32,
    max_choice: i32,
    last_label_state: AtomicU64,
    /// Pre-formatted `"<Label>: <Value>"` strings indexed by choice (`0` = Default).
    /// Non-empty for `WidgetKind::Stepper`; looked up dynamically in `resolve_text`.
    value_labels: Vec<CString>,
}

struct HookState {
    base: usize,
    meta: DisplayMenu,
    texts: HashMap<u32, CString>,
    items: Vec<ItemSpec>,
}

static STATE: OnceLock<HookState> = OnceLock::new();
static ORIG_LOAD_CATEGORY: AtomicUsize = AtomicUsize::new(0);
static ORIG_BUILD_CATEGORIES: AtomicUsize = AtomicUsize::new(0);

static VTABLES_INIT: AtomicBool = AtomicBool::new(false);
static mut CUSTOM_TOGGLE_MAIN_VT: [usize; 10] = [0; 10];
static mut CUSTOM_TOGGLE_INNER_VT: [usize; 2] = [0; 2];
static mut CUSTOM_INT_MAIN_VT: [usize; 10] = [0; 10];
static mut CUSTOM_INT_INNER_VT: [usize; 2] = [0; 2];

type LoadCategoryFn = unsafe extern "C" fn(*mut c_void, *const u32);
type FindOrCreateGroupFn = unsafe extern "C" fn(*mut c_void, *const [u32; 2]) -> *mut c_void;
type CountVisibleRowsFn = unsafe extern "C" fn(*mut c_void, *mut u32) -> u32;
type SetRowCountFn = unsafe extern "C" fn(*mut c_void, u32);
type SetObservableCountFn = unsafe extern "C" fn(*mut c_void, u32, u8);
type GrowItemArrayFn = unsafe extern "C" fn(*mut c_void, u32);
type PoolRegisterAllocFn = unsafe extern "C" fn(*mut c_void, *mut c_void);
type NotifyIntFn = unsafe extern "C" fn(*mut i32, i32, *mut c_void, u32);
type PostSettingsSyncFn = unsafe extern "C" fn(*mut c_void);

/// Scaleform / UI data-model property hashes for `CSettingsItem::NotifyInt`.
const PROP_LABEL_HASH: u32 = 0xACEC_22BE;
const PROP_VALUE: u32 = 0xF4E5_3011;
const PROP_STEP_INDEX: u32 = 0x3DBC_F2F4;
const PROP_MAX_STEP_INDEX: u32 = 0x3790_F4F2;

/// Minimum byte size of a `CSettingsItem` pool slot required by `build_item`
/// (writes up through `+0x7C..+0x80` for stepper items).
const MIN_ITEM_SLOT_BYTES: usize = 0x80;
/// Sentinel free-list head indicating the title's item pool is exhausted.
const POOL_EMPTY_HEAD: u32 = 0x1FFFE;

/// Validates the live pool header before any free-list CAS or counter mutation.
fn validate_pool_header(storage: usize, elem_size: usize, capacity: u32, next_arr: usize) -> bool {
    storage != 0
        && next_arr != 0
        && elem_size >= MIN_ITEM_SLOT_BYTES
        && capacity > 0
        && capacity <= POOL_EMPTY_HEAD
}

/// Validates a free-list head index against the pool's capacity before indexing
/// `next_arr` or mutating `free_head`.
fn validate_slot_index(head: u32, capacity: u32) -> bool {
    head != POOL_EMPTY_HEAD && head < capacity
}

/// Capitalizes the first ASCII letter of a choice name for inline display.
fn format_choice_name(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) if first.is_ascii_lowercase() => {
            let mut s = String::with_capacity(text.len());
            s.push(first.to_ascii_uppercase());
            s.push_str(chars.as_str());
            s
        }
        _ => text.to_owned(),
    }
}

/// Returns the localized label for `def` via `larp_core::i18n`, falling back
/// to the built-in English `def.label`.
fn localized_label(def: &Setting) -> String {
    let key = format!("setting.{}.label", def.key);
    larp_core::i18n::lookup(&key).unwrap_or(def.label).to_owned()
}

/// Returns the localized description for `def` via `larp_core::i18n`, falling
/// back to the built-in English `def.about`.
fn localized_about(def: &Setting) -> String {
    let key = format!("setting.{}.about", def.key);
    larp_core::i18n::lookup(&key).unwrap_or(def.about).to_owned()
}

/// The row's name: F10's label, and for a row that takes effect only at
/// the next start (`rt_local_shadows`, the output size, ...) a "restart
/// required" mark, since a change there is only written to `settings.ini`.
fn row_label(def: &Setting) -> String {
    let label = localized_label(def);
    if matches!(def.when, larp_game::settings::When::Start(_)) {
        let mark = "restart required";
        format!("{label} ({mark})")
    } else {
        label
    }
}

/// The row's help in the title's own description pane, as F10 gives it for
/// the highlighted row: what the option does, when a change takes effect,
/// whose the default is, the values offered and, for the title's own fields
/// whose effect is not read yet, that note.
fn format_description(def: &Setting, kind: WidgetKind) -> String {
    let mut lines = Vec::new();
    let about = localized_about(def);
    if !about.is_empty() {
        lines.push(about);
    }
    lines.push(larp_hle::settings::effect_text(def.when));
    let layer = def.target.layer_default().is_some();
    lines.push(
        larp_core::i18n::text(if layer { "look.default.layer" } else { "look.default.title" }).to_owned(),
    );
    if let WidgetKind::Stepper = kind {
        let names: Vec<String> = def
            .choices
            .iter()
            .map(|ch| larp_hle::settings::display_choice(def.target, ch.text))
            .collect();
        if !names.is_empty() {
            lines.push(names.join(" · "));
        }
    }
    if def.page == larp_game::settings::Page::Untested {
        lines.push(larp_core::i18n::text("menu.page_about.untested").to_owned());
    }
    lines.join("~n~")
}

/// Builds the immutable text table and item specs from `SETTINGS` using the
/// active `larp_core::i18n` locale.
fn build_catalog() -> (HashMap<u32, CString>, Vec<ItemSpec>) {
    let mut texts = HashMap::new();
    for (i, title) in GROUPS.iter().enumerate() {
        if let Ok(c) = CString::new(*title) {
            texts.insert(SYNTH_HASH_BASE + i as u32, c);
        }
    }
    if let Ok(c) = CString::new(TAB_LABEL) {
        texts.insert(TAB_LABEL_HASH, c);
    }

    let mut next_hash = FIRST_ROW_TEXT;
    let mut alloc_text = |s: &str| -> u32 {
        let h = next_hash;
        next_hash += 1;
        if let Ok(c) = CString::new(s) {
            texts.insert(h, c);
        }
        h
    };

    let default_label = format_choice_name(larp_core::i18n::text("menu.value.default"));
    let mut items = Vec::with_capacity(DISPLAY_ENTRIES.len());
    for (idx, entry) in DISPLAY_ENTRIES.iter().enumerate() {
        let Some(def) = SETTINGS.iter().find(|s| s.key == entry.key) else {
            continue;
        };
        let label = row_label(def);
        let label_hash = alloc_text(&label);
        let alt_label_hash = alloc_text(&label);
        let desc = format_description(def, entry.kind);
        let desc_hash = alloc_text(&desc);
        let value_labels = match entry.kind {
            WidgetKind::Toggle { .. } => Vec::new(),
            WidgetKind::Stepper => {
                let mut v = Vec::with_capacity(def.choices.len() + 1);
                if let Ok(c) = CString::new(format!("{label}: {default_label}")) {
                    v.push(c);
                }
                for ch in def.choices {
                    let choice_text = larp_hle::settings::display_choice(def.target, ch.text);
                    let s = format!("{label}: {}", format_choice_name(&choice_text));
                    if let Ok(c) = CString::new(s) {
                        v.push(c);
                    }
                }
                v
            }
        };
        items.push(ItemSpec {
            key: entry.key,
            kind: entry.kind,
            group: entry.group,
            item_id: SYNTH_HASH_BASE + 0x1000 + idx as u32,
            label_hash,
            alt_label_hash,
            desc_hash,
            max_choice: def.choices.len() as i32,
            last_label_state: AtomicU64::new(u64::MAX),
            value_labels,
        });
    }

    (texts, items)
}

/// Maps a `larp_hle::settings` choice index to a native toggle boolean.
fn choice_to_toggle(choice: Option<usize>, off_idx: usize, on_idx: usize, default_on: bool) -> bool {
    match choice {
        Some(v) if v == on_idx => true,
        Some(v) if v == off_idx => false,
        _ => default_on,
    }
}

/// Installs the narrow `Settings -> Display` hook on known builds whose
/// function prologues match the checked signatures. Refuses cleanly otherwise.
pub fn install(blake3_hex: &str, base: usize) {
    if !larp_core::switch::flag("LARP_NATIVE_SETTINGS", true) {
        tracing::info!("display_menu: LARP_NATIVE_SETTINGS=0: no PC tab, the game's own Settings as they are");
        return;
    }
    let Some(meta) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.display_menu) else {
        tracing::debug!("display_menu: no checked offsets for this build; skipping");
        return;
    };
    if STATE.get().is_some() {
        return;
    }

    let (texts, items) = build_catalog();
    if items.is_empty() {
        return;
    }

    // The shared text lookup hook first (`native_text`); if its prologue
    // does not match, refuse cleanly before touching `LoadCategory`.
    // SAFETY: `meta` belongs to this exact build hash, mapped at `base`, and no
    // title thread runs yet; `larp_loader::detour` verifies the prologue bytes.
    if let Err(e) = unsafe { crate::native_text::install(base, &meta.text_lookup) } {
        tracing::warn!(
            "display_menu: text lookup at title+{:#x} refused ({e}); native Display group disabled",
            meta.text_lookup.rva
        );
        return;
    }
    if !crate::native_text::register(SYNTH_HASH_BASE, SYNTH_HASH_END, resolve_text) {
        tracing::warn!("display_menu: its text range is taken; native Display group disabled");
        return;
    }

    let lc = &meta.load_category;
    // SAFETY: as above.
    if let Err(e) = unsafe {
        larp_loader::detour(
            base + lc.rva,
            lc.entry,
            lc.rip_relative,
            hook_load_category as *const () as usize,
            &ORIG_LOAD_CATEGORY,
        )
    } {
        tracing::warn!(
            "display_menu: load_category at title+{:#x} refused ({e}); native Display group disabled",
            lc.rva
        );
        return;
    }

    let bc = &meta.build_categories;
    // SAFETY: as above.
    if let Err(e) = unsafe {
        larp_loader::detour(
            base + bc.rva,
            bc.entry,
            bc.rip_relative,
            hook_build_categories as *const () as usize,
            &ORIG_BUILD_CATEGORIES,
        )
    } {
        tracing::warn!("display_menu: build_categories at title+{:#x} refused ({e}); no PC tab", bc.rva);
    }

    let _ = STATE.set(HookState {
        base,
        meta,
        texts,
        items,
    });
    tracing::info!(
        "display_menu: hooked Settings -> PC ({} larp options)",
        DISPLAY_ENTRIES.len()
    );
}

/// Resolves a synthetic GXT2 text hash from our bounded catalog range
/// (`SYNTH_HASH_BASE..SYNTH_HASH_END`), returning `None` for any native or
/// unallocated hash so callers forward to the title's original `CTextDatabase::Lookup`.
fn lookup_synthetic_text(
    texts: &HashMap<u32, CString>,
    items: &[ItemSpec],
    hash: u32,
    choice_for_key: impl Fn(&str) -> Option<usize>,
) -> Option<*const c_char> {
    if !(SYNTH_HASH_BASE..SYNTH_HASH_END).contains(&hash) {
        return None;
    }
    if let Some(spec) = items
        .iter()
        .find(|it| it.label_hash == hash || it.alt_label_hash == hash)
    {
        if !spec.value_labels.is_empty() {
            let idx = choice_for_key(spec.key)
                .unwrap_or(0)
                .min(spec.value_labels.len() - 1);
            return Some(spec.value_labels[idx].as_ptr());
        }
    }
    texts.get(&hash).map(|c| c.as_ptr())
}

#[cfg(test)]
/// Dispatches a `CTextDatabase::Lookup` call: only hashes inside
/// `SYNTH_HASH_BASE..SYNTH_HASH_END` that exist in our catalog are answered
/// synthetically; every other hash (including native hashes `>= SYNTH_HASH_END`)
/// is forwarded to `orig`.
fn dispatch_text_lookup(
    texts: &HashMap<u32, CString>,
    items: &[ItemSpec],
    hash: u32,
    choice_for_key: impl Fn(&str) -> Option<usize>,
    orig: impl FnOnce() -> *const c_char,
) -> *const c_char {
    if let Some(ptr) = lookup_synthetic_text(texts, items, hash, choice_for_key) {
        return ptr;
    }
    orig()
}

/// Our text for a hash of `SYNTH_HASH_BASE..SYNTH_HASH_END`, for `native_text`.
fn resolve_text(hash: u32) -> Option<*const c_char> {
    let st = STATE.get()?;
    lookup_synthetic_text(&st.texts, &st.items, hash, larp_hle::settings::get_setting_choice)
}

unsafe extern "C" fn custom_noop_init(_this: *mut c_void) {}

unsafe extern "C" fn custom_always_visible(this: *mut c_void) -> u8 {
    if !this.is_null() {
        // SAFETY: `this` is a valid `CSettingsItem` slot; `+0x38` is visibility state.
        unsafe { (this as *mut u8).add(0x38).write(0) };
    }
    1
}

unsafe extern "C" fn custom_noop_sync(_this: *mut c_void, _ctx: *mut c_void) {}

/// Live `Sync(this, ctx)` handler for `WidgetKind::Stepper` items: notifies
/// Scaleform of `Value` (`+0x68`), `Index` (`+0x78` = `cur - min`), `MaxIndex`
/// (`+0x7C` = `max - min`), and flips `+0x1C` (`label_hash`) whenever the active
/// choice changes so both the `N / M` counter and `"<Label>: <Value>"` update live.
unsafe extern "C" fn custom_sync_stepper(this: *mut c_void, ctx: *mut c_void) {
    if this.is_null() {
        return;
    }
    let Some(st) = STATE.get() else { return };
    // SAFETY: `this` is a valid synthesized `CSettingsItem` stepper slot.
    unsafe {
        let addr = this as usize;
        let item_id = ((addr + 0x58) as *const u32).read_unaligned();
        let Some(spec) = st.items.iter().find(|it| it.item_id == item_id) else {
            return;
        };
        let min_v = ((addr + 0x6C) as *const i32).read_unaligned();
        let max_v = ((addr + 0x70) as *const i32).read_unaligned().max(min_v);
        let cur = larp_hle::settings::get_setting_choice(spec.key)
            .map(|v| (v as i32).clamp(min_v, max_v))
            .unwrap_or_else(|| ((addr + 0x68) as *const i32).read_unaligned().clamp(min_v, max_v));
        let idx = (cur - min_v).max(0);
        let max_idx = (max_v - min_v).max(0);

        let notify_int: NotifyIntFn = std::mem::transmute(st.base + st.meta.notify_int);
        notify_int((addr + 0x68) as *mut i32, cur, ctx, PROP_VALUE);
        notify_int((addr + 0x78) as *mut i32, idx, ctx, PROP_STEP_INDEX);
        notify_int((addr + 0x7C) as *mut i32, max_idx, ctx, PROP_MAX_STEP_INDEX);

        let state_key = cur as u64;
        let prev = spec.last_label_state.swap(state_key, Ordering::AcqRel);
        if prev != u64::MAX && prev != state_key {
            let cur_hash = ((addr + 0x1C) as *const u32).read_unaligned();
            let next_hash = if cur_hash == spec.label_hash {
                spec.alt_label_hash
            } else {
                spec.label_hash
            };
            notify_int((addr + 0x1C) as *mut i32, next_hash as i32, ctx, PROP_LABEL_HASH);
        }
    }
}

unsafe extern "C" fn on_custom_toggle(inner: *mut c_void) {
    if inner.is_null() {
        return;
    }
    let Some(st) = STATE.get() else { return };
    // SAFETY: `inner` is `item + 0x60`; `item + 0x58` holds our `item_id`,
    // and `inner + 0x08` holds the updated boolean byte.
    let (item_id, val) = unsafe {
        let item = (inner as usize).wrapping_sub(0x60);
        let id = ((item + 0x58) as *const u32).read_unaligned();
        let v = ((inner as usize + 0x08) as *const u8).read_unaligned();
        (id, v != 0)
    };
    if let Some(spec) = st.items.iter().find(|it| it.item_id == item_id) {
        if let WidgetKind::Toggle { off_idx, on_idx, .. } = spec.kind {
            let target = if val { on_idx } else { off_idx };
            let _ = larp_hle::settings::set_setting_choice(spec.key, target);
        }
    }
}

unsafe extern "C" fn on_custom_stepper(inner: *mut c_void) {
    if inner.is_null() {
        return;
    }
    let Some(st) = STATE.get() else { return };
    // SAFETY: `inner` is `item + 0x60`; `item + 0x58` holds our `item_id`,
    // and `inner + 0x08` holds the updated `i32` choice index.
    let (item_id, val) = unsafe {
        let item = (inner as usize).wrapping_sub(0x60);
        let id = ((item + 0x58) as *const u32).read_unaligned();
        let v = ((inner as usize + 0x08) as *const i32).read_unaligned();
        (id, v)
    };
    if val >= 0 {
        if let Some(spec) = st.items.iter().find(|it| it.item_id == item_id) {
            let max_idx = larp_hle::settings::setting_choice_count(spec.key)
                .map(|c| c.saturating_sub(1))
                .unwrap_or(spec.max_choice.max(0) as usize);
            let clamped = (val as usize).min(max_idx);
            let _ = larp_hle::settings::set_setting_choice(spec.key, clamped);
            // SAFETY: called on the UI thread, same as native `INT_ON_CHANGE`;
            // dispatches `PAUSE_PAGE_SETTINGS` sync so `N / M` and label update immediately.
            unsafe {
                let post_sync: PostSettingsSyncFn =
                    std::mem::transmute(st.base + st.meta.post_settings_sync);
                post_sync(std::ptr::null_mut());
            }
        }
    }
}

unsafe fn init_custom_vtables(base: usize, meta: &DisplayMenu) {
    if VTABLES_INIT.swap(true, Ordering::AcqRel) {
        return;
    }
    // SAFETY: `meta.vt_*` are checked offsets inside the mapped title image;
    // initialized once before any synthesized item is returned to the UI.
    unsafe {
        let src_t_main = (base + meta.vt_toggle_main) as *const usize;
        let src_t_inner = (base + meta.vt_toggle_inner) as *const usize;
        for i in 0..10 {
            CUSTOM_TOGGLE_MAIN_VT[i] = src_t_main.add(i).read();
        }
        CUSTOM_TOGGLE_MAIN_VT[7] = custom_noop_init as *const () as usize;
        CUSTOM_TOGGLE_MAIN_VT[8] = custom_always_visible as *const () as usize;
        CUSTOM_TOGGLE_MAIN_VT[9] = custom_noop_sync as *const () as usize;

        CUSTOM_TOGGLE_INNER_VT[0] = src_t_inner.add(0).read();
        CUSTOM_TOGGLE_INNER_VT[1] = on_custom_toggle as *const () as usize;

        let src_i_main = (base + meta.vt_int_main) as *const usize;
        let src_i_inner = (base + meta.vt_int_inner) as *const usize;
        for i in 0..10 {
            CUSTOM_INT_MAIN_VT[i] = src_i_main.add(i).read();
        }
        CUSTOM_INT_MAIN_VT[7] = custom_noop_init as *const () as usize;
        CUSTOM_INT_MAIN_VT[8] = custom_always_visible as *const () as usize;
        CUSTOM_INT_MAIN_VT[9] = custom_sync_stepper as *const () as usize;

        CUSTOM_INT_INNER_VT[0] = src_i_inner.add(0).read();
        CUSTOM_INT_INNER_VT[1] = on_custom_stepper as *const () as usize;
    }
}

unsafe fn pool_alloc_from_header(
    pool: usize,
    register_alloc: Option<PoolRegisterAllocFn>,
) -> Option<*mut u8> {
    if pool == 0 {
        return None;
    }
    // SAFETY: validates `storage`, `elem_size`, `capacity`, and `next_arr`
    // before mutating the free-list head or incrementing the pool count.
    unsafe {
        let storage = *(pool as *const usize);
        let elem_size = *((pool + 0x08) as *const u32) as usize;
        let capacity = *((pool + 0x0C) as *const u32);
        let next_arr = *((pool + 0x28) as *const usize);
        if !validate_pool_header(storage, elem_size, capacity, next_arr) {
            return None;
        }
        let next_arr_ptr = next_arr as *mut u32;
        let free_head_ptr = (pool + 0x20) as *const AtomicUsize;
        let slot_idx: u32;
        loop {
            let cur = (*free_head_ptr).load(Ordering::Acquire);
            let head = (cur & 0xFFFF_FFFF) as u32;
            if !validate_slot_index(head, capacity) {
                return None;
            }
            let next_entry = next_arr_ptr.add(head as usize).read() & 0x1FFFF;
            if next_entry != POOL_EMPTY_HEAD && next_entry >= capacity {
                return None;
            }
            let new_val = (cur & 0xFFFF_FFFF_0000_0000) | (next_entry as usize);
            if (*free_head_ptr)
                .compare_exchange(cur, new_val, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                slot_idx = head;
                break;
            }
        }
        let offset = (slot_idx as usize).checked_mul(elem_size)?;
        let ptr_addr = storage.checked_add(offset)?;
        let count_ptr = (pool + 0x10) as *const AtomicU32;
        (*count_ptr).fetch_add(1, Ordering::AcqRel);
        let flag = *((pool + 0x30) as *const u32);
        let slot_entry = next_arr_ptr.add(slot_idx as usize);
        slot_entry.write(slot_entry.read() | flag);

        let ptr = ptr_addr as *mut u8;
        let tracker = *((pool + 0x18) as *const usize);
        if tracker != 0 {
            if let Some(reg_fn) = register_alloc {
                reg_fn(pool as *mut c_void, ptr as *mut c_void);
            }
        }
        std::ptr::write_bytes(ptr, 0, elem_size);
        Some(ptr)
    }
}

unsafe fn pool_alloc_item(base: usize, meta: &DisplayMenu) -> Option<*mut u8> {
    // SAFETY: reads the title's global `CSettingsItem` pool pointer and
    // delegates to `pool_alloc_from_header` with its allocation tracker hook.
    unsafe {
        let pool = *((base + meta.item_pool) as *const usize);
        let reg_fn: PoolRegisterAllocFn = std::mem::transmute(base + meta.pool_register_alloc);
        pool_alloc_from_header(pool, Some(reg_fn))
    }
}

unsafe fn build_item(base: usize, meta: &DisplayMenu, spec: &ItemSpec) -> Option<*mut c_void> {
    let ptr = unsafe { pool_alloc_item(base, meta) }?;
    let addr = ptr as usize;

    // SAFETY: `ptr` is a freshly allocated, zeroed `CSettingsItem` pool slot.
    unsafe {
        ((addr + 0x08) as *mut usize).write(base + meta.vt_iface1);
        ((addr + 0x10) as *mut usize).write(base + meta.vt_iface2);
        ((addr + 0x1C) as *mut u32).write(spec.label_hash);
        ((addr + 0x20) as *mut u32).write(spec.desc_hash);
        ((addr + 0x2C) as *mut u32).write(spec.item_id);
        ((addr + 0x38) as *mut u8).write(0);
        // `Enabled` (+0x39): a row an environment variable fixes is shown
        // disabled, the title's own way, and cannot be changed.
        ((addr + 0x39) as *mut u8).write(u8::from(!larp_hle::settings::setting_locked(spec.key)));
        ((addr + 0x58) as *mut u32).write(spec.item_id);

        match spec.kind {
            WidgetKind::Toggle {
                off_idx,
                on_idx,
                default_on,
            } => {
                let cur = larp_hle::settings::get_setting_choice(spec.key);
                let is_on = u8::from(choice_to_toggle(cur, off_idx, on_idx, default_on));
                ((addr + 0x00) as *mut usize)
                    .write(std::ptr::addr_of!(CUSTOM_TOGGLE_MAIN_VT) as usize);
                ((addr + 0x34) as *mut u32).write(meta.toggle_type_hash);
                ((addr + 0x60) as *mut usize)
                    .write(std::ptr::addr_of!(CUSTOM_TOGGLE_INNER_VT) as usize);
                ((addr + 0x68) as *mut u8).write(is_on);
                ((addr + 0x69) as *mut u8).write(0);
                ((addr + 0x6A) as *mut u8).write(1);
                ((addr + 0x6B) as *mut u8).write(1);
                ((addr + 0x6C) as *mut u8).write(0);
                ((addr + 0x6D) as *mut u8).write(1);
            }
            WidgetKind::Stepper => {
                let max_v = larp_hle::settings::setting_choice_count(spec.key)
                    .map(|c| (c.saturating_sub(1)) as i32)
                    .unwrap_or(spec.max_choice)
                    .max(1);
                let cur = larp_hle::settings::get_setting_choice(spec.key)
                    .unwrap_or(0)
                    .min(max_v as usize) as i32;
                spec.last_label_state.store(cur as u64, Ordering::Release);
                ((addr + 0x00) as *mut usize)
                    .write(std::ptr::addr_of!(CUSTOM_INT_MAIN_VT) as usize);
                ((addr + 0x34) as *mut u32).write(0);
                ((addr + 0x60) as *mut usize)
                    .write(std::ptr::addr_of!(CUSTOM_INT_INNER_VT) as usize);
                ((addr + 0x68) as *mut i32).write(cur);
                ((addr + 0x6C) as *mut i32).write(0);
                ((addr + 0x70) as *mut i32).write(max_v);
                ((addr + 0x74) as *mut i32).write(1);
                ((addr + 0x78) as *mut i32).write(cur);
                ((addr + 0x7C) as *mut i32).write(max_v);
            }
        }
    }
    Some(ptr as *mut c_void)
}

/// Ensures `group` has a valid backing array with room for at least one more
/// item, growing it if needed. Called *before* allocating from the title's
/// `CSettingsItem` pool so a refused/failed grow never leaks a pool slot.
unsafe fn reserve_group_slot(base: usize, meta: &DisplayMenu, group: *mut c_void) -> bool {
    // SAFETY: `group` is a valid `CSettingsGroup` returned by `FindOrCreateGroup`.
    unsafe {
        let g = group as usize;
        let cap = (g as *const u32).read_unaligned();
        let count = ((g + 4) as *const u32).read_unaligned();
        if count >= cap {
            let grow = if count >= 2 { count / 2 } else { 1 };
            let grow_fn: GrowItemArrayFn = std::mem::transmute(base + meta.grow_item_array);
            grow_fn(group, count + grow);
        }
        let cap = (g as *const u32).read_unaligned();
        let count = ((g + 4) as *const u32).read_unaligned();
        let items_arr = ((g + 8) as *const usize).read_unaligned();
        count < cap && items_arr != 0
    }
}

#[cfg(test)]
unsafe fn append_item_to_group(
    base: usize,
    meta: &DisplayMenu,
    group: *mut c_void,
    item: *mut c_void,
) -> bool {
    // SAFETY: `group` is a valid `CSettingsGroup` returned by `FindOrCreateGroup`.
    unsafe {
        if !reserve_group_slot(base, meta, group) {
            return false;
        }
        let g = group as usize;
        let cap = (g as *const u32).read_unaligned();
        let count = ((g + 4) as *const u32).read_unaligned();
        let items_arr = ((g + 8) as *const usize).read_unaligned();
        if count >= cap || items_arr == 0 {
            return false;
        }
        ((items_arr + (count as usize) * 8) as *mut *mut c_void).write_unaligned(item);
        ((g + 4) as *mut u32).write_unaligned(count + 1);
        true
    }
}

/// Reserves a slot in `group` before invoking `build` so a failed/refused
/// group grow never consumes a slot from the title's `CSettingsItem` pool.
unsafe fn try_append_built_item(
    base: usize,
    meta: &DisplayMenu,
    group: *mut c_void,
    build: impl FnOnce() -> Option<*mut c_void>,
) -> bool {
    // SAFETY: `group` is a valid `CSettingsGroup`; `reserve_group_slot` verifies
    // capacity and array pointer before `build` allocates any pool slot.
    unsafe {
        if !reserve_group_slot(base, meta, group) {
            return false;
        }
        let Some(item) = build() else {
            return false;
        };
        let g = group as usize;
        let cap = (g as *const u32).read_unaligned();
        let count = ((g + 4) as *const u32).read_unaligned();
        let items_arr = ((g + 8) as *const usize).read_unaligned();
        if count >= cap || items_arr == 0 {
            return false;
        }
        ((items_arr + (count as usize) * 8) as *mut *mut c_void).write_unaligned(item);
        ((g + 4) as *mut u32).write_unaligned(count + 1);
        true
    }
}

type AddCategoryFn = unsafe extern "C" fn(*mut c_void, *const u32, u32, u32, u32);

/// After the title's settings tab list is built: one more tab, ours, added
/// by the title's own `AddCategory` after its own tabs.
unsafe extern "C" fn hook_build_categories(provider: *mut c_void) {
    let orig = ORIG_BUILD_CATEGORIES.load(Ordering::Acquire);
    if orig != 0 {
        // SAFETY: trampoline produced by `larp_loader::detour` for this exact signature.
        let f: unsafe extern "C" fn(*mut c_void) = unsafe { std::mem::transmute(orig) };
        unsafe { f(provider) };
    }
    let Some(st) = STATE.get() else { return };
    if provider.is_null() {
        return;
    }
    let id = PC_TAB_ID;
    // SAFETY: the title's own adder, on the provider its builder was given,
    // with the arguments the builder passes for each of its tabs.
    unsafe {
        let add: AddCategoryFn = std::mem::transmute(st.base + st.meta.add_category);
        add(provider, &id, PC_TAB_KEY, TAB_LABEL_HASH, st.meta.category_layout_default);
    }
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        tracing::info!("display_menu: PC tab added");
    }
}

unsafe extern "C" fn hook_load_category(list: *mut c_void, tab_id: *const u32) {
    let orig = ORIG_LOAD_CATEGORY.load(Ordering::Acquire);
    if orig != 0 {
        // SAFETY: trampoline produced by `larp_loader::detour` for this exact signature.
        let f: LoadCategoryFn = unsafe { std::mem::transmute(orig) };
        unsafe { f(list, tab_id) };
    }
    if list.is_null() || tab_id.is_null() {
        return;
    }
    let Some(st) = STATE.get() else { return };
    // SAFETY: `tab_id` is non-null, passed by the title's `LoadCategory` caller.
    let tid = unsafe { tab_id.read_unaligned() };
    if tid != PC_TAB_ID {
        return;
    }

    // SAFETY: we are on the UI thread immediately after the title finished
    // populating `list` for our tab (which it leaves empty).
    unsafe {
        init_custom_vtables(st.base, &st.meta);
        let find_or_create: FindOrCreateGroupFn =
            std::mem::transmute(st.base + st.meta.find_or_create_group);
        let mut added = 0u32;
        for g in 0..GROUPS.len() {
            if !st.items.iter().any(|it| usize::from(it.group) == g) {
                continue;
            }
            let desc = [SYNTH_HASH_BASE + g as u32, 0u32];
            let grp = find_or_create(list, &desc);
            if grp.is_null() {
                continue;
            }
            // Guard against duplicate injection if `LoadCategory` is ever re-entered
            // on a group that already holds items.
            if ((grp as usize + 4) as *const u32).read_unaligned() != 0 {
                continue;
            }
            for spec in st.items.iter().filter(|it| usize::from(it.group) == g) {
                if try_append_built_item(st.base, &st.meta, grp, || {
                    build_item(st.base, &st.meta, spec)
                }) {
                    added += 1;
                }
            }
        }
        static SAID_ROWS: AtomicBool = AtomicBool::new(false);
        if !SAID_ROWS.swap(true, Ordering::Relaxed) {
            tracing::info!("display_menu: PC tab rows built ({added})");
        }
        if added > 0 {
            let count_fn: CountVisibleRowsFn =
                std::mem::transmute(st.base + st.meta.count_visible_rows);
            let set_rows_fn: SetRowCountFn = std::mem::transmute(st.base + st.meta.set_row_count);
            let set_obs_fn: SetObservableCountFn =
                std::mem::transmute(st.base + st.meta.set_observable_count);
            let mut vis_items = 0u32;
            let total_rows = count_fn(list, &mut vis_items);
            let adj_rows = if total_rows >= 2 {
                total_rows - 1
            } else {
                total_rows
            };
            set_rows_fn(list, adj_rows);
            set_obs_fn((list as usize + 0x228) as *mut c_void, vis_items, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static LOCALE_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// `rt_local_shadows` is boot-only (HOME-3110: a live change followed by
    /// any frame reset reads the wrong light table): its PC-tab row says so.
    #[test]
    fn a_boot_only_row_is_marked_restart_required() {
        let _guard = LOCALE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = larp_core::i18n::language();
        larp_core::i18n::set_language(Some("en"));
        let (texts, items) = build_catalog();
        larp_core::i18n::set_language(Some(prev));
        let item = items.iter().find(|i| i.key == "rt_local_shadows").expect("rt_local_shadows is on the PC tab");
        let label = texts.get(&item.label_hash).unwrap().to_str().unwrap();
        assert!(label.ends_with("(restart required)"), "{label}");
        assert!(item.value_labels.iter().all(|v| v.to_str().unwrap().contains("(restart required)")));
        let live = items.iter().find(|i| i.key == "frame_rate").unwrap();
        assert!(!texts.get(&live.label_hash).unwrap().to_str().unwrap().contains("restart required"));
    }

    #[test]
    fn every_display_entry_exists_in_settings_catalog() {
        let _guard = LOCALE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = larp_core::i18n::language();
        larp_core::i18n::set_language(Some("en"));
        let (texts, items) = build_catalog();
        larp_core::i18n::set_language(Some(prev));
        let present = DISPLAY_ENTRIES.iter().filter(|e| SETTINGS.iter().any(|s| s.key == e.key)).count();
        assert_eq!(items.len(), present);
        assert!(present + 3 >= DISPLAY_ENTRIES.len(), "only the preset and auto-quality rows may be absent");
        assert!(texts.contains_key(&GROUP_HASH));
        for item in &items {
            let label = texts.get(&item.label_hash).expect("label registered");
            let desc = texts.get(&item.desc_hash).expect("desc registered");
            assert!(!label.as_bytes().is_empty(), "empty label for {}", item.key);
            assert!(!desc.as_bytes().is_empty(), "empty desc for {}", item.key);
            let def = SETTINGS.iter().find(|d| d.key == item.key).expect("in SETTINGS");
            if !def.about.is_empty() {
                assert!(desc.to_str().unwrap().starts_with(localized_about(def).as_str()), "F10 help lost for {}", item.key);
            }
            if matches!(item.kind, WidgetKind::Stepper) {
                let s = desc.to_str().unwrap();
                assert!(s.contains("~n~"), "no effect line after the help for {}: {s}", item.key);
                assert!(item.value_labels.len() >= 2, "missing value labels for {}", item.key);
                assert!(
                    item.value_labels[0].to_str().unwrap().ends_with(": Default"),
                    "unexpected default value label for {}",
                    item.key
                );
            }
        }
    }

    #[test]
    fn toggle_choice_mapping_respects_default_and_explicit_indices() {
        assert!(choice_to_toggle(None, 1, 2, true));
        assert!(!choice_to_toggle(None, 1, 2, false));
        assert!(choice_to_toggle(Some(0), 1, 2, true));
        assert!(!choice_to_toggle(Some(1), 1, 2, true));
        assert!(choice_to_toggle(Some(2), 1, 2, false));
    }

    #[test]
    fn unknown_build_has_no_display_menu_hooks() {
        assert!(
            larp_game::hooks::hooks("0000000000000000000000000000000000000000000000000000000000000000")
                .is_none()
        );
    }

    #[test]
    fn known_build_display_menu_signatures_are_valid_detour_lengths() {
        let build = larp_game::KNOWN_BUILDS[0].blake3;
        let dm = larp_game::hooks::hooks(build)
            .and_then(|h| h.display_menu)
            .expect("known build has display_menu");
        assert!((5..=19).contains(&dm.load_category.entry.len()));
        assert!((5..=19).contains(&dm.text_lookup.entry.len()));
        assert_ne!(dm.display_tab_id, 0);
        assert_ne!(dm.item_pool, 0);
    }

    #[test]
    fn build_catalog_assigns_unique_synthetic_hashes_without_collisions() {
        use std::collections::HashSet;
        let (texts, items) = build_catalog();
        let mut seen_text_hashes = HashSet::new();
        let mut seen_item_ids = HashSet::new();

        for g in 0..GROUPS.len() as u32 {
            assert!(seen_text_hashes.insert(SYNTH_HASH_BASE + g));
        }
        assert!(seen_text_hashes.insert(TAB_LABEL_HASH));
        for item in &items {
            assert!((SYNTH_HASH_BASE..SYNTH_HASH_END).contains(&item.label_hash));
            assert!((SYNTH_HASH_BASE..SYNTH_HASH_END).contains(&item.alt_label_hash));
            assert!((SYNTH_HASH_BASE..SYNTH_HASH_END).contains(&item.desc_hash));
            assert!(item.item_id >= SYNTH_HASH_BASE);
            assert!(
                seen_text_hashes.insert(item.label_hash),
                "duplicate label_hash for {}",
                item.key
            );
            assert!(
                seen_text_hashes.insert(item.alt_label_hash),
                "duplicate alt_label_hash for {}",
                item.key
            );
            assert!(
                seen_text_hashes.insert(item.desc_hash),
                "duplicate desc_hash for {}",
                item.key
            );
            assert!(
                seen_item_ids.insert(item.item_id),
                "duplicate item_id for {}",
                item.key
            );
        }
        assert_eq!(texts.len(), seen_text_hashes.len());
    }

    #[test]
    fn text_lookup_resolves_synthetic_hashes_and_falls_back_for_native_or_unknown() {
        use std::ffi::CStr;
        let _guard = LOCALE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = larp_core::i18n::language();
        larp_core::i18n::set_language(Some("en"));
        let (texts, items) = build_catalog();
        larp_core::i18n::set_language(Some(prev));

        // Native GXT2 hashes (< SYNTH_HASH_BASE) must fall back (None).
        assert!(lookup_synthetic_text(&texts, &items, 0x0000_0000, |_| None).is_none());
        assert!(lookup_synthetic_text(&texts, &items, 0x8CB1_18F1, |_| None).is_none());
        // Unknown synthetic hashes must also fall back (None).
        assert!(lookup_synthetic_text(&texts, &items, SYNTH_HASH_BASE + 0xFFFF, |_| None).is_none());

        // Group header resolves to GROUP_TITLE.
        let grp = lookup_synthetic_text(&texts, &items, GROUP_HASH, |_| None)
            .expect("group hash resolves");
        assert_eq!(unsafe { CStr::from_ptr(grp) }.to_str().unwrap(), GROUP_TITLE);

        // Stepper label dynamically reflects active choice index (0 = Default, 3 = 60).
        let fps = items.iter().find(|it| it.key == "frame_rate").expect("frame_rate item");
        let fps_def = lookup_synthetic_text(&texts, &items, fps.label_hash, |_| Some(0))
            .expect("fps default label");
        assert_eq!(
            unsafe { CStr::from_ptr(fps_def) }.to_str().unwrap(),
            "Frame-rate cap: Default"
        );
        let fps_60 = lookup_synthetic_text(&texts, &items, fps.label_hash, |_| Some(3))
            .expect("fps 60 label");
        assert_eq!(
            unsafe { CStr::from_ptr(fps_60) }.to_str().unwrap(),
            "Frame-rate cap: 60"
        );
    }

    #[test]
    fn install_refuses_cleanly_on_unknown_build_without_touching_memory() {
        // Passing base = 0 would segfault if `install` tried to read or patch memory.
        install(
            "0000000000000000000000000000000000000000000000000000000000000000",
            0,
        );
        assert!(STATE.get().is_none());
        assert_eq!(ORIG_LOAD_CATEGORY.load(Ordering::Acquire), 0);
    }

    #[test]
    fn pool_header_validation_rejects_invalid_and_preserves_state() {
        #[repr(C)]
        struct FakePool {
            storage: usize,
            elem_size: u32,
            capacity: u32,
            count: u32,
            _pad0: u32,
            tracker: usize,
            free_head: usize,
            next_arr: usize,
            used_flag: u32,
            _pad1: u32,
        }

        let mut storage = [0xAAu8; 0x100 * 2];
        let mut next_arr = [1u32, POOL_EMPTY_HEAD];

        // 1. Null storage must be rejected BEFORE mutating free_head or count.
        let mut null_storage = FakePool {
            storage: 0,
            elem_size: 0x100,
            capacity: 2,
            count: 0,
            _pad0: 0,
            tracker: 0,
            free_head: 0,
            next_arr: next_arr.as_mut_ptr() as usize,
            used_flag: 0x8000_0000,
            _pad1: 0,
        };
        assert!(unsafe { pool_alloc_from_header((&raw mut null_storage) as usize, None) }.is_none());
        assert_eq!(null_storage.free_head, 0);
        assert_eq!(null_storage.count, 0);

        // 2. Undersized elem_size (< 0x80) must be rejected BEFORE mutating pool.
        let mut undersized = FakePool {
            storage: storage.as_mut_ptr() as usize,
            elem_size: 0x7C,
            capacity: 2,
            count: 0,
            _pad0: 0,
            tracker: 0,
            free_head: 0,
            next_arr: next_arr.as_mut_ptr() as usize,
            used_flag: 0x8000_0000,
            _pad1: 0,
        };
        assert!(unsafe { pool_alloc_from_header((&raw mut undersized) as usize, None) }.is_none());
        assert_eq!(undersized.free_head, 0);
        assert_eq!(undersized.count, 0);

        // 3. Out-of-bounds free_head (>= capacity) must be rejected without mutation.
        let mut oob_head = FakePool {
            storage: storage.as_mut_ptr() as usize,
            elem_size: 0x100,
            capacity: 2,
            count: 0,
            _pad0: 0,
            tracker: 0,
            free_head: 2,
            next_arr: next_arr.as_mut_ptr() as usize,
            used_flag: 0x8000_0000,
            _pad1: 0,
        };
        assert!(unsafe { pool_alloc_from_header((&raw mut oob_head) as usize, None) }.is_none());
        assert_eq!(oob_head.free_head, 2);
        assert_eq!(oob_head.count, 0);

        // 4. Valid pool allocates slot 0, zeroes it, advances free_head to 1, and increments count.
        let mut valid = FakePool {
            storage: storage.as_mut_ptr() as usize,
            elem_size: 0x100,
            capacity: 2,
            count: 0,
            _pad0: 0,
            tracker: 0,
            free_head: 0,
            next_arr: next_arr.as_mut_ptr() as usize,
            used_flag: 0x8000_0000,
            _pad1: 0,
        };
        let ptr = unsafe { pool_alloc_from_header((&raw mut valid) as usize, None) }
            .expect("valid pool allocates slot 0");
        assert_eq!(ptr as usize, storage.as_ptr() as usize);
        assert_eq!(valid.free_head, 1);
        assert_eq!(valid.count, 1);
        assert!(storage[..0x100].iter().all(|&b| b == 0));
    }

    #[test]
    fn build_catalog_respects_active_i18n_locale() {
        let _guard = LOCALE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = larp_core::i18n::language();
        larp_core::i18n::set_language(Some("es"));
        let (texts, items) = build_catalog();
        larp_core::i18n::set_language(Some(prev));

        let fps = items.iter().find(|it| it.key == "frame_rate").expect("frame_rate");
        assert_eq!(
            texts.get(&fps.label_hash).and_then(|c| c.to_str().ok()),
            Some("Límite de fotogramas")
        );
        assert_eq!(
            fps.value_labels[0].to_str().ok(),
            Some("Límite de fotogramas: Por defecto")
        );
    }

    #[test]
    fn native_hash_above_synth_range_is_forwarded_to_original() {
        use std::ffi::CStr;
        let _guard = LOCALE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (texts, items) = build_catalog();
        let native_sentinel = CString::new("NATIVE_GXT2_STRING").unwrap();

        // Native hashes at or above SYNTH_HASH_END (and unallocated hashes in-range)
        // must be forwarded directly to the original lookup callback.
        for &hash in &[SYNTH_HASH_END, 0xC0DE_BEEF, 0xFFFF_FFFF, SYNTH_HASH_END - 1] {
            let mut forwarded = false;
            let ptr = dispatch_text_lookup(
                &texts,
                &items,
                hash,
                |_| None,
                || {
                    forwarded = true;
                    native_sentinel.as_ptr()
                },
            );
            assert!(forwarded, "expected hash 0x{hash:08X} to forward to original lookup");
            assert_eq!(
                unsafe { CStr::from_ptr(ptr) }.to_str().unwrap(),
                "NATIVE_GXT2_STRING"
            );
        }
    }

    #[repr(C)]
    struct FakeGroup {
        cap: u32,
        count: u32,
        items_arr: usize,
    }

    fn meta_with_grow(grow_fn: GrowItemArrayFn) -> DisplayMenu {
        let build = larp_game::KNOWN_BUILDS[0].blake3;
        let mut dm = larp_game::hooks::hooks(build)
            .and_then(|h| h.display_menu)
            .expect("known build has display_menu");
        dm.grow_item_array = grow_fn as usize;
        dm
    }

    unsafe extern "C" fn grow_refused(_group: *mut c_void, _new_cap: u32) {}

    unsafe extern "C" fn grow_expand_by_one(group: *mut c_void, new_cap: u32) {
        let g = unsafe { &mut *(group as *mut FakeGroup) };
        if new_cap > g.cap && g.items_arr != 0 {
            g.cap = new_cap.min(3);
        }
    }

    #[test]
    fn append_after_a_grow_writes_inside_the_array_and_counts_once() {
        let sentinel = 0xDEAD_BEEFusize as *mut c_void;
        let mut backing = [std::ptr::null_mut(), std::ptr::null_mut(), sentinel, sentinel];
        let mut group = FakeGroup {
            cap: 2,
            count: 2,
            items_arr: backing.as_mut_ptr() as usize,
        };
        let meta = meta_with_grow(grow_expand_by_one);
        let item = 0x1234_5678usize as *mut c_void;
        let ok = unsafe {
            append_item_to_group(0, &meta, (&raw mut group) as *mut c_void, item)
        };
        assert!(ok);
        assert_eq!((group.cap, group.count), (3, 3));
        assert_eq!(backing[2], item);
        assert_eq!(backing[3], sentinel);
    }

    #[test]
    fn append_adds_nothing_when_the_grow_leaves_no_room() {
        let sentinel = 0xDEAD_BEEFusize as *mut c_void;
        let mut backing = [std::ptr::null_mut(), std::ptr::null_mut(), sentinel];
        let mut group = FakeGroup {
            cap: 2,
            count: 2,
            items_arr: backing.as_mut_ptr() as usize,
        };
        let meta = meta_with_grow(grow_refused);
        let item = 0x1234_5678usize as *mut c_void;
        let ok = unsafe {
            append_item_to_group(0, &meta, (&raw mut group) as *mut c_void, item)
        };
        assert!(!ok);
        assert_eq!((group.cap, group.count), (2, 2));
        assert_eq!(backing[2], sentinel);
    }

    #[test]
    fn append_adds_nothing_to_a_group_without_an_array() {
        let mut group = FakeGroup {
            cap: 0,
            count: 0,
            items_arr: 0,
        };
        let meta = meta_with_grow(grow_refused);
        let item = 0x1234_5678usize as *mut c_void;
        let ok = unsafe {
            append_item_to_group(0, &meta, (&raw mut group) as *mut c_void, item)
        };
        assert!(!ok);
        assert_eq!(group.count, 0);
    }

    #[test]
    fn refused_group_grow_does_not_consume_pool_slot() {
        #[repr(C)]
        struct FakePool {
            storage: usize,
            elem_size: u32,
            capacity: u32,
            count: u32,
            _pad0: u32,
            tracker: usize,
            free_head: usize,
            next_arr: usize,
            used_flag: u32,
            _pad1: u32,
        }

        let mut storage = [0xAAu8; 0x100 * 2];
        let mut next_arr = [1u32, POOL_EMPTY_HEAD];
        let mut pool = FakePool {
            storage: storage.as_mut_ptr() as usize,
            elem_size: 0x100,
            capacity: 2,
            count: 0,
            _pad0: 0,
            tracker: 0,
            free_head: 0,
            next_arr: next_arr.as_mut_ptr() as usize,
            used_flag: 0x8000_0000,
            _pad1: 0,
        };

        let sentinel = 0xDEAD_BEEFusize as *mut c_void;
        let mut backing = [std::ptr::null_mut(), std::ptr::null_mut(), sentinel, sentinel];
        let mut group = FakeGroup {
            cap: 2,
            count: 2,
            items_arr: backing.as_mut_ptr() as usize,
        };

        // 1. When grow is refused, try_append_built_item returns false and MUST NOT
        //    consume any slot from the pool (free_head and count stay untouched).
        let meta_refused = meta_with_grow(grow_refused);
        let ok = unsafe {
            try_append_built_item(0, &meta_refused, (&raw mut group) as *mut c_void, || {
                pool_alloc_from_header((&raw mut pool) as usize, None).map(|p| p as *mut c_void)
            })
        };
        assert!(!ok);
        assert_eq!((group.cap, group.count), (2, 2));
        assert_eq!(backing[2], sentinel);
        assert_eq!(pool.free_head, 0);
        assert_eq!(pool.count, 0);

        // 2. When grow succeeds, one pool slot is allocated and appended inside bounds.
        let meta_ok = meta_with_grow(grow_expand_by_one);
        let ok2 = unsafe {
            try_append_built_item(0, &meta_ok, (&raw mut group) as *mut c_void, || {
                pool_alloc_from_header((&raw mut pool) as usize, None).map(|p| p as *mut c_void)
            })
        };
        assert!(ok2);
        assert_eq!((group.cap, group.count), (3, 3));
        assert_eq!(backing[2], storage.as_mut_ptr() as *mut c_void);
        assert_eq!(backing[3], sentinel);
        assert_eq!(pool.free_head, 1);
        assert_eq!(pool.count, 1);
    }
}
