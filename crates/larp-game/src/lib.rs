//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures).

pub mod autoq;
pub mod hooks;
pub mod mips;
pub mod presets;
pub mod prompts;
pub mod settings;
pub mod sgd5;
pub mod subrender;
pub mod weather;

/// A single machine-code patch within a known build image.
#[derive(Debug, Clone, Copy)]
pub struct CodePatch {
    pub name: &'static str,
    pub rva: usize,
    pub expect: &'static [u8],
    pub write: &'static [u8],
}

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// Checked offsets for the button prompt hook.
    pub key_prompts: prompts::HookOffsets,
    /// Title spatial denoiser for RT shadows. Kept intact by default, RR or
    /// not: RR sees only the final colour, so the shadow mask stays the
    /// title's to filter (`LARP_DLSS_RR_DENOISERS=shadows` patches it under RR).
    pub denoiser_shadow_filters: &'static [CodePatch],
    /// Title spatial denoiser for RT reflections (`SpatialFilter_Std`, `63381c3250b287fa`).
    /// Kept intact by default under RR because `draw.rs::observe_rr_dispatch` captures
    /// `DLSSD.SpecularHitDistance` from `SpatialFilter_Std` and disabling it without
    /// hit-distance / specular MV causes glossy road artifacts at high speed (`LARP_DLSS_RR_DENOISERS=spatial` or `=0` to patch).
    pub denoiser_reflection_filters: &'static [CodePatch],
    /// Temporal history for RT reflections & GI (kept for RR unless `LARP_DLSS_RR_DENOISERS=0` / `LARP_TITLE_DENOISERS=0`).
    pub denoiser_histories: &'static [CodePatch],
}

/// Builds we support.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    key_prompts: prompts::HookOffsets {
        movie_address_builder: prompts::PointerOffset(0x62f_3388),
        string_assign: prompts::CodeOffset(0xeb_ba60),
        class_lookup: prompts::CodeOffset(0x58f_2b90),
        // push rsi; push rdi; push rbx; sub rsp, 0x60
        class_lookup_entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x60],
    },
    denoiser_shadow_filters: &[
        CodePatch {
            name: "shadows: denoise stage not called",
            rva: 0x142_8187,
            expect: &[0xe8, 0xa4, 0x22, 0x00, 0x00],
            write: &[0x0f, 0x1f, 0x44, 0x00, 0x00],
        },
        CodePatch {
            name: "shadows: denoise stage not called (second mask)",
            rva: 0x142_81d4,
            expect: &[0xe8, 0x57, 0x22, 0x00, 0x00],
            write: &[0x0f, 0x1f, 0x44, 0x00, 0x00],
        },
    ],
    denoiser_reflection_filters: &[
        CodePatch {
            name: "reflections: spatial filter off",
            rva: 0x15e_b674,
            expect: &[0x0f, 0x97, 0x05, 0xdd, 0x28, 0x56, 0x05],
            write: &[0xc6, 0x05, 0xdd, 0x28, 0x56, 0x05, 0x00],
        },
        CodePatch {
            name: "reflections: blur count 0",
            rva: 0x1ee_d726,
            expect: &[0x8b, 0x8d, 0x38, 0x01, 0x00, 0x00],
            write: &[0x31, 0xc9, 0x0f, 0x1f, 0x40, 0x00],
        },
    ],
    denoiser_histories: &[
        CodePatch {
            name: "reflections: history length 1",
            rva: 0x358_e470,
            expect: &[0x8b, 0x0d, 0xd6, 0xfa, 0x5b, 0x03],
            write: &[0xb9, 0x01, 0x00, 0x00, 0x00, 0x90],
        },
        CodePatch {
            name: "reflections: history length 1 (second)",
            rva: 0x358_e486,
            expect: &[0x8b, 0x35, 0xc4, 0xfa, 0x5b, 0x03],
            write: &[0xbe, 0x01, 0x00, 0x00, 0x00, 0x90],
        },
        CodePatch {
            name: "reflections: camera cut each frame",
            rva: 0x22_af09,
            expect: &[0x0f, 0x84, 0x03, 0x01, 0x00, 0x00],
            write: &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00],
        },
        CodePatch {
            name: "GI: camera cut each frame",
            rva: 0x22_a3e9,
            expect: &[0x0f, 0x44, 0xd1],
            write: &[0x0f, 0x1f, 0x00],
        },
    ],
}];

impl KnownBuild {
    /// Selects which title denoiser patch lists apply for the given
    /// `LARP_DLSS_RR_DENOISERS` / `LARP_TITLE_DENOISERS` setting and RR state.
    /// Without RR nothing would take a patched filter's place, so the title
    /// keeps every denoiser whatever the setting.
    pub fn select_denoiser_patches(&self, setting: &str, rr_active: bool) -> (&'static str, Vec<&'static [CodePatch]>) {
        let setting = setting.trim();
        if !rr_active || setting == "1" {
            ("", Vec::new())
        } else if setting == "0" {
            (
                "LARP_TITLE_DENOISERS=0",
                vec![self.denoiser_shadow_filters, self.denoiser_reflection_filters, self.denoiser_histories],
            )
        } else if setting.eq_ignore_ascii_case("spatial") || setting.eq_ignore_ascii_case("all_spatial") {
            (
                "LARP_DLSS_RR_DENOISERS=spatial",
                vec![self.denoiser_shadow_filters, self.denoiser_reflection_filters],
            )
        } else if setting.eq_ignore_ascii_case("shadows") {
            ("LARP_DLSS_RR_DENOISERS=shadows", vec![self.denoiser_shadow_filters])
        } else {
            ("", Vec::new())
        }
    }
}

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denoiser_patches_match_lengths() {
        for build in KNOWN_BUILDS {
            for patch in build
                .denoiser_shadow_filters
                .iter()
                .chain(build.denoiser_reflection_filters)
                .chain(build.denoiser_histories)
            {
                assert!(!patch.write.is_empty(), "{}", patch.name);
                assert_eq!(patch.expect.len(), patch.write.len(), "{}", patch.name);
            }
        }
    }

    #[test]
    fn rr_default_keeps_every_title_denoiser_and_shadows_is_opt_in() {
        let build = &KNOWN_BUILDS[0];
        let (why, lists) = build.select_denoiser_patches("", true);
        assert_eq!(why, "");
        assert!(lists.is_empty());

        let (why_shadows, shadows) = build.select_denoiser_patches("shadows", true);
        assert_eq!(why_shadows, "LARP_DLSS_RR_DENOISERS=shadows");
        assert_eq!(shadows.len(), 1);
        assert_eq!(shadows[0].len(), 2);
        assert!(shadows[0].iter().all(|p| p.name.starts_with("shadows:")));
        assert!(shadows[0].iter().map(|p| p.rva).eq([0x142_8187, 0x142_81d4]));
        assert!(build.select_denoiser_patches("SHADOWS", false).1.is_empty());

        let (_, kept) = build.select_denoiser_patches("1", true);
        assert!(kept.is_empty());

        let (why_spatial, spatial) = build.select_denoiser_patches("spatial", true);
        assert_eq!(why_spatial, "LARP_DLSS_RR_DENOISERS=spatial");
        assert_eq!(spatial.iter().map(|l| l.len()).sum::<usize>(), 4);

        let (why_zero, zero) = build.select_denoiser_patches("0", true);
        assert_eq!(why_zero, "LARP_TITLE_DENOISERS=0");
        assert_eq!(zero.iter().map(|l| l.len()).sum::<usize>(), 8);

        let (_, off) = build.select_denoiser_patches("", false);
        assert!(off.is_empty());
    }

    /// With RR off (`LARP_DLSS_RR=0`) nothing replaces a patched filter: a
    /// leftover `spatial` or `0` must not leave the reflections unfiltered.
    #[test]
    fn without_rr_every_title_denoiser_is_kept_whatever_the_setting() {
        let build = &KNOWN_BUILDS[0];
        for setting in ["", "1", "0", "spatial", "all_spatial", "shadows", "SPATIAL", " 0 "] {
            let (why, lists) = build.select_denoiser_patches(setting, false);
            assert_eq!(why, "", "{setting:?}");
            assert!(lists.is_empty(), "{setting:?}");
        }
    }
}
