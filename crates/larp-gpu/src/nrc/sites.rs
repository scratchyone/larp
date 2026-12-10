//! The title's indirect-lighting programs the cache could stand in for, and
//! what the audit found of each (`reports/HOME-2918.md` in the crew's drive
//! has the whole audit). Nothing here changes a dispatch yet: [`plan`] is
//! what a dispatch would ask, and it answers nothing while the switch is off.
//!
//! Descriptor places are offsets into the console's resource tables as the
//! programs load them (`s_load_dwordx4`/`x8` from the global table in `s4`
//! or the dispatch's own table), read from their GFX10 code. Which of them
//! holds what (depth, normals, the hit records' layout) still has to be
//! read from a capture on the card.

/// What the cache would do at a site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Shading of the irradiance cache's probe-ray hits: one answer per ray
    /// (`buffer_store_format_xyzw` into a typed buffer). The cache would
    /// answer most rays and the title would shade a rotating slice of them,
    /// which is the cache's training data. Queries are per ray, not per
    /// pixel, so the cache's cost stays small.
    HitShading,
    /// Per-pixel final gather over the probes (eight 2D image writes a
    /// thread). Measured only: a full-screen query at 2560x1440 costs more
    /// than the pass itself in Shader Model 6.6 half-precision math (the
    /// report's cost model), so the cache does not take it over.
    MeasureOnly,
}

/// One program.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Site {
    /// larp's hash of the program.
    pub hash: &'static str,
    /// The title's name for it.
    pub name: &'static str,
    pub role: Role,
    /// The most milliseconds a frame it took in the five v21 captures;
    /// `None` when it was under their tables (about 0.15 ms) in all five.
    pub worst_ms: Option<f32>,
}

/// The sites, by hash.
pub const SITES: [Site; 5] = [
    Site {
        hash: "2dc364df5d3278b8",
        name: "CS_FinalGather_0_1_1_0",
        role: Role::MeasureOnly,
        worst_ms: Some(0.415),
    },
    Site {
        hash: "5a51983c7d66607b",
        name: "CS_IrradianceCache_ShadeVerify",
        role: Role::MeasureOnly,
        worst_ms: Some(0.259),
    },
    Site {
        hash: "940c2635dc1312f4",
        name: "CS_FinalGather_1_1_1_0",
        role: Role::MeasureOnly,
        worst_ms: Some(0.261),
    },
    Site {
        hash: "a53a7977fe762268",
        name: "CS_IrradianceCache_Shade",
        role: Role::HitShading,
        worst_ms: Some(0.327),
    },
    Site {
        hash: "be14e72d86362031",
        name: "CS_IrradianceCache_ShadeSecondary",
        role: Role::HitShading,
        worst_ms: None,
    },
];

/// What the cache does at a dispatch of program `hash`: nothing when
/// `enabled` (the `LARP_OPT_NRC` switch) is off, else its site if it is
/// one.
pub fn plan(enabled: bool, hash: &str) -> Option<&'static Site> {
    if !enabled {
        return None;
    }
    SITES.iter().find(|site| site.hash == hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_plans_nothing_anywhere() {
        for site in &SITES {
            assert_eq!(plan(false, site.hash), None);
        }
        assert_eq!(plan(false, "6d7fe7745ab9c6d8"), None);
    }

    #[test]
    fn on_plans_only_the_sites() {
        for site in &SITES {
            assert_eq!(plan(true, site.hash), Some(site));
        }
        assert_eq!(plan(true, "6d7fe7745ab9c6d8"), None);
        assert!(
            SITES.windows(2).all(|w| w[0].hash < w[1].hash),
            "sorted by hash"
        );
    }
}
