//! Graphics presets: one choice that sets every quality row of the menu
//! (`crate::settings::SETTINGS`) at once (`graphics_preset`,
//! `larp_hle::settings`).
//!
//! **Series X** is the title's own value of every row: the values its boot
//! apply has on this build, which larp runs as a Series X. A row left at
//! `default` gives the title's value, so Series X is every row at default.
//! **Current** is the settings Rachel played with on windy as of
//! 2026-12-10 (`C:\larp\data\7952987A\settings.ini`): the same, with
//! `rt_dynamic_shadows = on`, which is also the title's value.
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

/// Whether a row is set by a preset: every row of the title's own quality
/// fields (the menu's untested page) but those of [`NOT_PRESET`].
pub fn in_preset(key: &str) -> bool {
    crate::settings::SETTINGS
        .iter()
        .any(|s| s.key == key && s.page == crate::settings::Page::Untested && !NOT_PRESET.contains(&key))
}

/// The rows a preset sets, in the menu's order.
pub fn rows() -> impl Iterator<Item = &'static str> {
    crate::settings::SETTINGS.iter().map(|s| s.key).filter(|k| in_preset(k))
}

pub const PRESETS: &[Preset] = &[
    Preset {
        key: "series x",
        label: "Series X",
        about: "The console's own settings: every quality row at the title's value on Series X.",
        values: &[],
    },
    Preset {
        key: "current",
        label: "Current",
        about: "Rachel's settings as played on 2026-12-10: Series X with ray-traced moving shadows on (also the console's value).",
        values: &[("rt_dynamic_shadows", Value::Text("on"))],
    },
];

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
        for p in PRESETS {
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
    fn series_x_is_every_quality_row_at_the_titles_own() {
        let sx = &PRESETS[0];
        assert!(rows().count() > 60);
        assert!(rows().all(|k| value_of(sx, k) == Some(Value::Title)));
        assert!(!in_preset("upscaler_mode") && !in_preset("desired_fps") && !in_preset("graphics_preset"));
    }
}
