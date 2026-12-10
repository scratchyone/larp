//! Graphics presets: one choice that sets every quality row of the menu
//! (`crate::settings::SETTINGS`) and the layer's own picture rows (the
//! upscaler, its mode, Ray Reconstruction, frame generation, the frame-rate
//! cap, Reflex) at once (`graphics_preset`, `larp_hle::settings`).
//!
//! The base is **Daily**: the settings Rachel plays with on windy, read on
//! 2026-12-10 from her launcher (`C:\larp\PlayGTAVI.cs` with
//! `C:\larp\settings.ini`) and her settings file
//! (`C:\larp\data\7952987A\settings.ini`): every title quality row at the
//! title's own (console) value, `rt_dynamic_shadows = on` (also the
//! console's), DLSS at performance (0.5), Ray Reconstruction on, DLSS frame
//! generation 2x in dynamic mode aiming at 60, a 30 fps cap and Reflex on.
//! Her launcher also sets `LARP_MIP_LOD_BIAS=-0.5`, `LARP_FORCE_ANISO=16` and
//! `LARP_HDR=1`, which no menu row sets ([`LAUNCHER`]). Every other preset
//! is the base with more on top.
//!
//! [`SERIES_X`] is kept as the reference, not offered: every title row at
//! the title's own, which is the console's (its boot overlays the
//! `platform:/data/settings/presets.zmt` entry 0xbeefbabe, picked by
//! 0x5b56bc0 through the settings manager's vt+0xe8 = 0x1d704f0, over the
//! code defaults of 0x5b37870; 1.0.2.1, HOME-3110).
//!
//! A preset applies through the same path as a row changed in the menu: a
//! live row at once, a row of the title's restart list through the title's
//! own frame reset at the next frame (its settings manager's set, slot
//! +0x40), so in a menu every change shows before the menu closes. Changing
//! any row afterwards makes the preset row show `custom`.

/// A row's value in a preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Value {
    /// The title's own (the row at `default`).
    Title,
    /// One of the row's choices, by its text.
    Text(&'static str),
}

#[derive(Debug, Clone, Copy)]
pub struct Preset {
    /// The preset row's choice text.
    pub key: &'static str,
    pub label: &'static str,
    pub about: &'static str,
    /// Rows whose value differs from [`Value::Title`]; every other row in
    /// [`ROWS`] is set to the title's own.
    pub values: &'static [(&'static str, Value)],
}

/// The rows of the menu that are not a preset's: no reader found, or not a
/// matter of picture quality.
const NOT_PRESET: &[&str] = &[
    "desired_fps",
    "graphics_quality_preset",
    "async_compute_enabled",
    "transfer_queues_enabled",
    "sharpen_intensity",
    "texture_upgrades_a_frame",
];

/// The layer's own rows a preset sets.
const LAYER_ROWS: &[&str] = &[
    "frame_rate",
    "upscaler",
    "upscaler_mode",
    "ray_reconstruction",
    "frame_generation",
    "frame_generation_mode",
    "frame_generation_target",
    "frame_generator",
    "reflex",
];

/// What Rachel's launcher sets that no menu row does (environment, read at
/// the start): kept as the launcher has it by every preset.
pub const LAUNCHER: &[(&str, &str)] = &[("LARP_MIP_LOD_BIAS", "-0.5"), ("LARP_FORCE_ANISO", "16"), ("LARP_HDR", "1")];

/// Whether a row is set by a preset: every row of the title's own quality
/// fields (the menu's untested page) but those of [`NOT_PRESET`], and the
/// layer's rows of [`LAYER_ROWS`].
pub fn in_preset(key: &str) -> bool {
    LAYER_ROWS.contains(&key)
        || crate::settings::SETTINGS
            .iter()
            .any(|s| s.key == key && s.page == crate::settings::Page::Untested && !NOT_PRESET.contains(&key))
}

/// The rows a preset sets, in the menu's order.
pub fn rows() -> impl Iterator<Item = &'static str> {
    crate::settings::SETTINGS.iter().map(|s| s.key).filter(|k| in_preset(k))
}

/// The console's own: every title row at the title's value, the layer's
/// rows at their defaults. The reference, not offered.
pub const SERIES_X: Preset = Preset {
    key: "series x",
    label: "Series X",
    about: "The console's own settings: every quality row at the title's value on Series X.",
    values: &[],
};

/// Daily, Rachel's settings as she plays (module comment): the base of every
/// other preset.
const DAILY: &[(&str, Value)] = &[
    ("rt_dynamic_shadows", Value::Text("on")),
    ("frame_rate", Value::Text("30")),
    ("upscaler", Value::Text("dlss")),
    ("upscaler_mode", Value::Text("performance")),
    ("ray_reconstruction", Value::Text("on")),
    ("frame_generation", Value::Text("2x")),
    ("frame_generation_mode", Value::Text("dynamic")),
    ("frame_generation_target", Value::Text("60")),
    ("frame_generator", Value::Text("dlss")),
    ("reflex", Value::Text("on")),
];

pub const PRESETS: &[Preset] = &[Preset {
    key: "daily",
    label: "Daily",
    about: "Rachel's daily setup: the console's quality, DLSS performance with Ray Reconstruction, DLSS frame generation 2x dynamic to 60, a 30 fps cap, Reflex on.",
    values: DAILY,
}];

/// The preset by its choice value in the preset row (1 is the first; 0 is
/// custom).
pub fn by_value(v: f64) -> Option<&'static Preset> {
    let i = v as usize;
    (v >= 1.0 && v.fract() == 0.0).then(|| PRESETS.get(i - 1)).flatten()
}

/// A preset's value of a row (`None` for a row no preset sets).
pub fn value_of(p: &Preset, key: &str) -> Option<Value> {
    in_preset(key).then(|| p.values.iter().find(|(k, _)| *k == key).map_or(Value::Title, |(_, v)| *v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{SETTINGS, Target};

    #[test]
    fn every_preset_value_names_a_preset_row_and_one_of_its_choices() {
        for p in PRESETS.iter().chain([&SERIES_X]) {
            for (key, v) in p.values {
                assert!(in_preset(key), "{}: {key}", p.key);
                let s = SETTINGS.iter().find(|s| s.key == *key).unwrap();
                if let Value::Text(t) = v {
                    assert!(s.choices.iter().any(|c| c.text == *t), "{}: {key}={t}", p.key);
                }
            }
        }
    }

    #[test]
    fn the_preset_row_offers_custom_then_every_preset_in_order() {
        let row = SETTINGS.iter().find(|s| s.target == Target::Preset).unwrap();
        assert_eq!(row.choices[0].text, "custom");
        assert_eq!(row.choices[0].value, 0.0);
        assert_eq!(row.choices.len(), PRESETS.len() + 1);
        for (i, p) in PRESETS.iter().enumerate() {
            assert_eq!(row.choices[i + 1].text, p.key);
            assert_eq!(by_value(row.choices[i + 1].value).map(|q| q.key), Some(p.key));
        }
        assert!(by_value(0.0).is_none());
    }

    #[test]
    fn series_x_is_every_row_at_the_titles_own_and_daily_differs_only_where_she_set_it() {
        assert!(rows().count() > 60);
        assert!(rows().all(|k| value_of(&SERIES_X, k) == Some(Value::Title)));
        let daily = &PRESETS[0];
        let differ: Vec<&str> = rows().filter(|k| value_of(daily, k) != Some(Value::Title)).collect();
        assert_eq!(differ.len(), DAILY.len());
        assert!(in_preset("upscaler_mode") && !in_preset("desired_fps") && !in_preset("graphics_preset"));
        assert!(!in_preset("resolution") && !in_preset("auto_quality"));
    }
}
