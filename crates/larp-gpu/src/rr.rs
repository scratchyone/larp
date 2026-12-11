//! DLSS Ray Reconstruction (`NVSDK_NGX_Feature_SuperSamplingDenoising = 13`) in place of
//! DLSS Super Resolution when `LARP_DLSS_RR=1` (or `LARP_RR=1`) or `settings.ini` enables
//! `ray_reconstruction`.
//!
//! Converts the title's packed RAGE deferred G-buffer targets into linear diffuse albedo
//! (`RGBA16F`), integrated specular albedo (`RGBA16F`, `EnvBRDFApprox2`), world-space normals +
//! linear roughness (`RGBA16F`, decoded from 24-bit octahedral normals and `1 - gloss`), and
//! optional specular hit distance (`R16F`). Falls back to DLSS Super Resolution transparently
//! on any frame whose G-buffer or HDR input is absent or if `nvngx_dlssd.dll` is missing.

mod convert;
pub(crate) mod gbuffer;

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT,
};

use crate::host::HostList;

pub const BUILT_IN: &str =
    "pass:29/28/28/28/34/28,albedo:0,specular:2f0sq,normals:1oct24,roughness:1gloss";

const FFX_HDR: u32 = 1 << 0;
const FRESH_FRAMES: u64 = 4;
const GIVE_UP_AFTER: u64 = 30;

/// Override from `settings.rs`: 0 = unset (use env), 1 = off, 2 = on.
static ASKED_OVERRIDE: AtomicU8 = AtomicU8::new(0);
static GIVEN_UP: AtomicBool = AtomicBool::new(false);
static FAILED_IN_A_ROW: AtomicU64 = AtomicU64::new(0);
static USED: AtomicU64 = AtomicU64::new(0);
static FELL_BACK: AtomicU64 = AtomicU64::new(0);
static LAST_TAKEN: AtomicU8 = AtomicU8::new(0);
static SWITCHES: AtomicU64 = AtomicU64::new(0);
static HIT: Mutex<[Option<(usize, u64)>; 2]> = Mutex::new([None, None]);
static VIEW: Mutex<Option<View>> = Mutex::new(None);

fn parse_env_flag(value: &str) -> Option<bool> {
    let t = value.trim();
    if t.eq_ignore_ascii_case("1") || t.eq_ignore_ascii_case("on") || t.eq_ignore_ascii_case("true")
    {
        Some(true)
    } else if t.eq_ignore_ascii_case("0")
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("false")
    {
        Some(false)
    } else {
        None
    }
}

pub(crate) fn first_env(names: &[&str]) -> Option<String> {
    names.iter().find_map(|name| std::env::var(name).ok())
}

fn first_env_flag(names: &[&str]) -> Option<bool> {
    names
        .iter()
        .find_map(|name| std::env::var(name).ok().and_then(|v| parse_env_flag(&v)))
}

fn env_asked() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    *ENV.get_or_init(|| first_env_flag(&["LARP_DLSS_RR", "LARP_RR", "DARNER_RR"]).unwrap_or(false))
}

fn env_camera() -> Option<bool> {
    static ENV: OnceLock<Option<bool>> = OnceLock::new();
    *ENV.get_or_init(|| first_env_flag(&["LARP_DLSS_RR_CAMERA", "LARP_RR_CAMERA"]))
}

fn env_translation() -> Option<bool> {
    static ENV: OnceLock<Option<bool>> = OnceLock::new();
    *ENV.get_or_init(|| first_env_flag(&["LARP_DLSS_RR_TRANSLATION", "LARP_RR_TRANSLATION"]))
}

/// Where `DLSSD.SpecularHitDistance` is read from: the title's reflection
/// hit distance (RT tracer `.x`, metres), never its primary-ray depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HitSource {
    /// Full-res, bilaterally upsampled by `SpatialFilter_Std`: `abs(.x)` of the
    /// `R16G16B16A16_FLOAT` `TemporalResolve2_Opaque` (`71883e40620a567a`) reads at
    /// `t[s1+16]`, `10000` on ray misses.
    Full,
    /// Half-res, as traced: `.x` of the `R16G16_FLOAT` `SpatialFilter_Std`
    /// (`63381c3250b287fa`) reads at `t[s1+16]`, negative on ray misses.
    Half,
}

impl HitSource {
    fn index(self) -> usize {
        match self {
            HitSource::Full => 0,
            HitSource::Half => 1,
        }
    }

    fn name(self) -> &'static str {
        match self {
            HitSource::Full => "full-res hit distance (TemporalResolve2_Opaque t[s1+16])",
            HitSource::Half => "half-res hit distance (SpatialFilter_Std t[s1+16])",
        }
    }

    fn format(self) -> u32 {
        match self {
            HitSource::Full => DXGI_FORMAT_R16G16B16A16_FLOAT.0 as u32,
            HitSource::Half => DXGI_FORMAT_R16G16_FLOAT.0 as u32,
        }
    }

    fn kind(self) -> u32 {
        match self {
            HitSource::Full => convert::HIT_ABS,
            HitSource::Half => convert::HIT_SIGNED,
        }
    }
}

/// `LARP_DLSS_RR_HIT`: `0` none, `full` or `half` that source alone,
/// otherwise (unset, `1`) full-res first, then half-res.
fn parse_hit(value: Option<&str>) -> &'static [HitSource] {
    match value.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("full") => &[HitSource::Full],
        Some(v) if v.eq_ignore_ascii_case("half") => &[HitSource::Half],
        Some(v) if parse_env_flag(v) == Some(false) => &[],
        _ => &[HitSource::Full, HitSource::Half],
    }
}

fn env_hit() -> &'static [HitSource] {
    static ENV: OnceLock<&'static [HitSource]> = OnceLock::new();
    ENV.get_or_init(|| {
        parse_hit(first_env(&["LARP_DLSS_RR_HIT", "LARP_RR_HIT", "DARNER_RR_HIT"]).as_deref())
    })
}

pub fn ask(on: Option<bool>) {
    let code = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    ASKED_OVERRIDE.store(code, Relaxed);
}

pub fn asked() -> bool {
    match ASKED_OVERRIDE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => env_asked(),
    }
}

pub(crate) fn ready() -> bool {
    asked() && crate::dlss::rr_available() && !GIVEN_UP.load(Relaxed)
}

pub fn status() -> String {
    if !crate::dlss::rr_available() {
        return "Unavailable (NGX SuperSamplingDenoising missing; check bin/dlss/nvngx_dlssd.dll)."
            .to_owned();
    }
    if GIVEN_UP.load(Relaxed) {
        return "Fell back to DLSS SR after driver refusals.".to_owned();
    }
    if !asked() {
        return "Off (DLSS Super Resolution active).".to_owned();
    }
    let used = USED.load(Relaxed);
    let fell = FELL_BACK.load(Relaxed);
    if used > 0 {
        format!("Active ({used} upscalings, {fell} SR fallbacks).")
    } else {
        "On (waiting for G-buffer pass).".to_owned()
    }
}

/// `NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default`: whatever the
/// loaded `nvngx_dlssd.dll` picks (F, RR2, in 310.9).
const PRESET_NGX_DEFAULT: u32 = 0;
/// `_Preset_D`: the first transformer model.
const PRESET_D: u32 = 4;
/// `_Preset_E`: the latest first-generation transformer model, as fast and
/// as small as D (DLSS-RR guide 310.9 tables 2 and 4: 5.49 ms against F's
/// 5.84 ms on an RTX 5070 at 4K Performance, 468 MB against 579 MB).
const PRESET_E: u32 = 5;
/// `_Preset_F`: RR2, the second-generation transformer (the DLL's default).
const PRESET_F: u32 = 6;
/// What is asked without `LARP_DLSS_RR_PRESET`.
const PRESET_UNSET: u32 = PRESET_E;

/// Parses `LARP_DLSS_RR_PRESET`: `default`/`0`, `D`/`4`, `E`/`5` or `F`/`6`
/// (310.4 removed A..C; G..O revert to the DLL's default). Anything else is
/// returned as rejected, with [`PRESET_UNSET`] in its place.
fn parse_preset(raw: &str) -> (u32, Option<&str>) {
    let v = raw.trim();
    match v.to_ascii_lowercase().as_str() {
        "" => (PRESET_UNSET, None),
        "default" | "0" => (PRESET_NGX_DEFAULT, None),
        "d" | "4" => (PRESET_D, None),
        "e" | "5" => (PRESET_E, None),
        "f" | "6" => (PRESET_F, None),
        _ => (PRESET_UNSET, Some(v)),
    }
}

pub(crate) fn preset() -> u32 {
    static PRESET: OnceLock<u32> = OnceLock::new();
    *PRESET.get_or_init(|| {
        let raw = first_env(&["LARP_DLSS_RR_PRESET", "LARP_RR_PRESET"]).unwrap_or_default();
        let (picked, rejected) = parse_preset(&raw);
        if let Some(bad) = rejected {
            tracing::warn!(
                value = bad,
                "DLSS: LARP_DLSS_RR_PRESET must be default, D, E or F; using Ray Reconstruction preset E"
            );
        }
        picked
    })
}

pub(crate) fn preset_name(preset: u32) -> String {
    match preset {
        0 => "default".to_owned(),
        1..=15 => char::from(b'A' + (preset - 1) as u8).to_string(),
        n => n.to_string(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Roughness {
    Packed,
    Slot(usize),
    Gloss(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Normals {
    Plain,
    Oct24,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Specular {
    Albedo,
    F0,
    F0Squared,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Map {
    pub pass: Vec<u32>,
    pub albedo: usize,
    pub specular: usize,
    pub specular_kind: Specular,
    pub normals: usize,
    pub normals_kind: Normals,
    pub roughness: Roughness,
    pub specular_motion: Option<usize>,
}

fn slot_and_suffix(key: &str, value: &str) -> Result<(usize, String), String> {
    let digits = value.chars().take_while(char::is_ascii_digit).count();
    let slot = value[..digits]
        .parse::<usize>()
        .map_err(|_| format!("{key}: `{value}` is not a slot number"))?;
    Ok((slot, value[digits..].trim().to_ascii_lowercase()))
}

impl Map {
    pub(crate) fn parse(spec: &str) -> Result<Map, String> {
        let mut pass = None;
        let (mut albedo, mut specular, mut normals, mut roughness, mut specular_motion) =
            (None, None, None, None, None);
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (key, value) = part
                .split_once(':')
                .ok_or_else(|| format!("`{part}` is not key:value"))?;
            let (key, value) = (key.trim().to_ascii_lowercase(), value.trim());
            let plain = |v: &str| match slot_and_suffix(&key, v)? {
                (n, s) if s.is_empty() => Ok(n),
                (_, s) => Err(format!("{key}: `{s}` after the slot means nothing here")),
            };
            match key.as_str() {
                "pass" => {
                    let formats = value
                        .split('/')
                        .map(|f| match f.trim() {
                            "_" => Ok(0),
                            f => f
                                .parse::<u32>()
                                .map_err(|_| format!("pass: `{f}` is not a format number")),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    pass = Some(formats);
                }
                "albedo" => albedo = Some(plain(value)?),
                "specular" => {
                    let (n, s) = slot_and_suffix(&key, value)?;
                    let kind = match s.as_str() {
                        "" => Specular::Albedo,
                        "f0" => Specular::F0,
                        "f0sq" => Specular::F0Squared,
                        _ => return Err(format!("specular: `{s}` is not f0 or f0sq")),
                    };
                    specular = Some((n, kind));
                }
                "normals" => {
                    let (n, s) = slot_and_suffix(&key, value)?;
                    let kind = match s.as_str() {
                        "" => Normals::Plain,
                        "oct24" => Normals::Oct24,
                        _ => return Err(format!("normals: `{s}` is not oct24")),
                    };
                    normals = Some((n, kind));
                }
                "roughness" => {
                    let (n, s) = slot_and_suffix(&key, value)?;
                    if !matches!(s.as_str(), "" | "a" | "gloss") {
                        return Err(format!("roughness: `{s}` is not a or gloss"));
                    }
                    roughness = Some((n, s));
                }
                "specmv" => specular_motion = Some(plain(value)?),
                _ => return Err(format!("unknown key `{key}`")),
            }
        }
        let missing = |name: &str| format!("no {name}");
        let pass = pass.ok_or_else(|| missing("pass"))?;
        let albedo = albedo.ok_or_else(|| missing("albedo"))?;
        let (specular, specular_kind) = specular.ok_or_else(|| missing("specular"))?;
        let (normals, normals_kind) = normals.ok_or_else(|| missing("normals"))?;
        let (rough_slot, how) = roughness.ok_or_else(|| missing("roughness"))?;
        let red_free = normals_kind == Normals::Oct24;
        let roughness = match (how.as_str(), rough_slot == normals) {
            ("a", true) if red_free => {
                return Err(format!(
                    "roughness:{rough_slot}a conflicts with oct24 normals"
                ));
            }
            ("a", true) => Roughness::Packed,
            ("a", false) => {
                return Err(format!(
                    "roughness:{rough_slot}a must match normals slot ({normals})"
                ));
            }
            (_, true) if !red_free => {
                return Err(format!(
                    "roughness:{rough_slot} collides with plain normals"
                ));
            }
            ("gloss", _) => Roughness::Gloss(rough_slot),
            _ => Roughness::Slot(rough_slot),
        };
        let map = Map {
            pass,
            albedo,
            specular,
            specular_kind,
            normals,
            normals_kind,
            roughness,
            specular_motion,
        };
        for (name, slot) in map.slots() {
            match map.pass.get(slot) {
                None => {
                    return Err(format!(
                        "{name}:{slot}: pass has only {} slots",
                        map.pass.len()
                    ));
                }
                Some(0) => return Err(format!("{name}:{slot}: null slot")),
                Some(_) => {}
            }
        }
        Ok(map)
    }

    pub(crate) fn slots(&self) -> Vec<(&'static str, usize)> {
        let mut slots = vec![
            ("albedo", self.albedo),
            ("specular", self.specular),
            ("normals", self.normals),
        ];
        if let Roughness::Slot(s) | Roughness::Gloss(s) = self.roughness {
            slots.push(("roughness", s));
        }
        if let Some(s) = self.specular_motion {
            slots.push(("specmv", s));
        }
        slots
    }

    fn roughness_slot(&self) -> usize {
        match self.roughness {
            Roughness::Packed => self.normals,
            Roughness::Slot(s) | Roughness::Gloss(s) => s,
        }
    }

    pub(crate) fn converts(&self) -> bool {
        self.normals_kind != Normals::Plain
            || self.specular_kind != Specular::Albedo
            || matches!(self.roughness, Roughness::Gloss(_))
            || self.roughness_slot() == self.normals && self.roughness != Roughness::Packed
            || self.pass.get(self.albedo).is_some_and(|&f| srgb(f))
    }

    fn plain_normals_refused(&self, format: u32) -> Option<String> {
        (self.normals_kind == Normals::Plain && !matches!(format, 2 | 6 | 10))
            .then(|| format!("format {format} is not RGB16F, RGBA16F or RGBA32F"))
    }
}

pub(crate) fn map() -> Option<Result<&'static Map, String>> {
    static MAP: OnceLock<Option<Result<Map, String>>> = OnceLock::new();
    MAP.get_or_init(|| {
        let raw = first_env(&[
            "LARP_DLSS_RR_GBUFFER",
            "LARP_RR_GBUFFER",
            "DARNER_RR_GBUFFER",
        ]);
        let spec = raw.as_deref().unwrap_or(BUILT_IN).trim();
        if spec.eq_ignore_ascii_case("none") {
            None
        } else {
            Some(Map::parse(spec))
        }
    })
    .as_ref()
    .map(|r| r.as_ref().map_err(Clone::clone))
}

fn srgb(format: u32) -> bool {
    matches!(format, 29 | 72 | 75 | 78 | 91 | 93 | 99)
}

pub(crate) fn typeless(format: u32) -> bool {
    matches!(
        format,
        1 | 5
            | 9
            | 15
            | 19
            | 23
            | 27
            | 33
            | 39
            | 48
            | 53
            | 60
            | 70
            | 73
            | 76
            | 79
            | 82
            | 83
            | 90
            | 92
            | 94
            | 97
    )
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct View {
    pub world_to_view: [[f32; 4]; 4],
    pub view_to_world: [[f32; 4]; 4],
    pub position: [f32; 3],
    pub scale: [f32; 2],
}

impl View {
    pub(crate) fn of_constants(words: &[u32]) -> Option<View> {
        if words.len() < 51 {
            return None;
        }
        let w = |i: usize| f32::from_bits(words[i]);
        let block = |at: usize| -> [[f32; 4]; 4] {
            std::array::from_fn(|r| std::array::from_fn(|c| w(at + r * 4 + c)))
        };
        let (rotation, inverse) = (block(0), block(32));
        let dot = |a: &[f32; 4], b: &[f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let rotation_rows = (0..3).all(|i| {
            (0..3).all(|j| {
                (dot(&rotation[i], &rotation[j]) - f32::from(u8::from(i == j))).abs() < 1e-3
            }) && rotation[i][3] == 0.0
        });
        let no_translation =
            rotation[3] == [0.0, 0.0, 0.0, 1.0] && inverse[3] == [0.0, 0.0, 0.0, 1.0];
        let transposed =
            (0..3).all(|i| (0..3).all(|j| (rotation[i][j] - inverse[j][i]).abs() < 1e-4));
        let scale = [w(16), w(21)].map(|s| if s.is_finite() && s > 0.0 { s } else { 0.0 });
        if !(rotation_rows && no_translation && transposed) {
            return None;
        }
        // The constants hold the negated camera position: words 48..51 are
        // exactly `-at` of the live viewport camera (`from_camera`).
        let position = [-w(48), -w(49), -w(50)];
        if !position.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut world_to_view = rotation;
        // Row-vector convention (`v_row * M`, per NVIDIA DLSS-RR Guide §3.4.9):
        // row 3 holds `-pos * R` so `[pos, 1] * WTV == [0, 0, 0, 1]`.
        for j in 0..3 {
            world_to_view[3][j] = -(position[0] * rotation[0][j]
                + position[1] * rotation[1][j]
                + position[2] * rotation[2][j]);
        }
        world_to_view[3][3] = 1.0;
        Some(View {
            world_to_view,
            view_to_world: inverse,
            position,
            scale,
        })
    }

    /// Builds a validated [`View`] directly from the title's live viewport
    /// camera (`dlssfg::Camera`, read on the upscaler dispatch thread) checked
    /// against the dispatch's projection planes and vertical FOV.
    pub(crate) fn from_camera(
        camera: &crate::dlssfg::Camera,
        planes: [f32; 2],
        fov: f32,
        aspect_fallback: f32,
    ) -> Option<View> {
        let m = camera.matrix;
        let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        if ![right, up, back, at]
            .iter()
            .flatten()
            .all(|v| v.is_finite())
        {
            return None;
        }
        let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
        if !(unit(right)
            && unit(up)
            && unit(back)
            && square(right, up)
            && square(up, back)
            && square(back, right))
        {
            return None;
        }
        let (near, far) = (
            f64::from(camera.near.min(camera.far)),
            f64::from(camera.near.max(camera.far)),
        );
        let cam_fov = f64::from(camera.fov_degrees).to_radians();
        if !(near > 0.0 && far > near && far.is_finite() && cam_fov > 0.01 && cam_fov < 3.1) {
            return None;
        }
        let (least, most) = (
            f64::from(planes[0].min(planes[1])),
            f64::from(planes[0].max(planes[1])),
        );
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
        if !(close(near, least) && close(far, most) && close(cam_fov, f64::from(fov))) {
            return None;
        }
        let aspect = if camera.aspect.is_finite() && camera.aspect > 0.1 && camera.aspect < 10.0 {
            f64::from(camera.aspect)
        } else if aspect_fallback.is_finite() && aspect_fallback > 0.1 && aspect_fallback < 10.0 {
            f64::from(aspect_fallback)
        } else {
            return None;
        };
        let tan_half = (cam_fov / 2.0).tan();
        let scale = [(1.0 / (tan_half * aspect)) as f32, (1.0 / tan_half) as f32];
        if !scale.iter().all(|s| s.is_finite() && *s > 0.0) {
            return None;
        }
        let view_to_world = [
            [right[0] as f32, right[1] as f32, right[2] as f32, 0.0],
            [up[0] as f32, up[1] as f32, up[2] as f32, 0.0],
            [back[0] as f32, back[1] as f32, back[2] as f32, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        // Row-vector convention (`v_row * M`, per NVIDIA DLSS-RR Guide §3.4.9):
        // transpose of rotation in rows 0..3, `-at * R` in row 3.
        let world_to_view = [
            [right[0] as f32, up[0] as f32, back[0] as f32, 0.0],
            [right[1] as f32, up[1] as f32, back[1] as f32, 0.0],
            [right[2] as f32, up[2] as f32, back[2] as f32, 0.0],
            [
                -dot(at, right) as f32,
                -dot(at, up) as f32,
                -dot(at, back) as f32,
                1.0,
            ],
        ];
        Some(View {
            world_to_view,
            view_to_world,
            position: [at[0] as f32, at[1] as f32, at[2] as f32],
            scale,
        })
    }
}

pub(crate) fn note_camera(
    camera: &crate::dlssfg::Camera,
    planes: [f32; 2],
    fov: f32,
    aspect_fallback: f32,
) -> Option<View> {
    if env_camera() == Some(false) {
        return None;
    }
    let mut v = View::from_camera(camera, planes, fov, aspect_fallback)?;
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::info!(
            forward = ?v.view_to_world[2],
            position = ?v.position,
            scale = ?v.scale,
            "Ray Reconstruction: using live RAGE viewport camera for WorldToViewMatrix and per-pixel N·V"
        );
    }
    *VIEW.lock().unwrap_or_else(|e| e.into_inner()) = Some(v);
    if env_translation() == Some(false) {
        v.world_to_view[3] = [0.0, 0.0, 0.0, 1.0];
    }
    Some(v)
}

pub(crate) fn note_view(words: &[u32]) {
    if let Some(view) = View::of_constants(words) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                forward = ?view.view_to_world[2],
                position = ?view.position,
                scale = ?view.scale,
                "Ray Reconstruction: captured RAGE camera view constants"
            );
        }
        *VIEW.lock().unwrap_or_else(|e| e.into_inner()) = Some(view);
    }
}

pub(crate) fn note_hit_distance(source: HitSource, resource: usize) {
    static SAID: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
    if !SAID[source.index()].swap(true, Relaxed) {
        tracing::info!(
            resource = format_args!("{resource:#x}"),
            "Ray Reconstruction: captured {}",
            source.name()
        );
    }
    HIT.lock().unwrap_or_else(|e| e.into_inner())[source.index()] =
        Some((resource, crate::queue::presented() + 1));
}

/// The hit-distance resource `source` last named, if its pass read it in
/// the last [`FRESH_FRAMES`] frames before frame `now`.
fn fresh_hit(source: HitSource, noted: Option<(usize, u64)>, now: u64) -> Result<usize, String> {
    match noted {
        None => Err(format!("{}: not yet dispatched", source.name())),
        Some((res, frame)) if now.saturating_sub(frame) <= FRESH_FRAMES => Ok(res),
        Some(_) => Err(format!(
            "{}: not dispatched in the last {FRESH_FRAMES} frames",
            source.name()
        )),
    }
}

/// What feeds the hit distance to RR (`Ok`: the source, and why any
/// preferred one did not), said at INFO each time it changes.
fn hit_state(state: Result<(HitSource, String), String>) {
    static LAST: Mutex<Option<Result<(HitSource, String), String>>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.as_ref() != Some(&state) {
        match &state {
            Ok((source, skipped)) if skipped.is_empty() => {
                tracing::info!(
                    "Ray Reconstruction: specular hit distance from {}",
                    source.name()
                );
            }
            Ok((source, skipped)) => {
                tracing::info!(
                    "Ray Reconstruction: specular hit distance from {} ({skipped})",
                    source.name()
                );
            }
            Err(why) => {
                tracing::info!("Ray Reconstruction: no specular hit distance this frame ({why})")
            }
        }
        *last = Some(state);
    }
}

pub(crate) fn view() -> Option<View> {
    if env_camera() == Some(false) {
        return None;
    }
    let mut v = (*VIEW.lock().unwrap_or_else(|e| e.into_inner()))?;
    if env_translation() == Some(false) {
        v.world_to_view[3] = [0.0, 0.0, 0.0, 1.0];
    }
    Some(v)
}

/// What the last DLSS dispatch took (for the performance panel): ray
/// reconstruction, plain super resolution, or none yet.
pub(crate) fn last_took_rr() -> Option<bool> {
    match LAST_TAKEN.load(Relaxed) {
        0 => None,
        taken => Some(taken == 2),
    }
}

pub(crate) fn switching(by_rr: bool) -> bool {
    let want = if by_rr { 2 } else { 1 };
    let last = LAST_TAKEN.load(Relaxed);
    last != 0 && last != want
}

pub(crate) fn took(by_rr: bool) {
    let want = if by_rr { 2 } else { 1 };
    let before = LAST_TAKEN.swap(want, Relaxed);
    if before != 0 && before != want {
        SWITCHES.fetch_add(1, Relaxed);
    }
    if by_rr {
        USED.fetch_add(1, Relaxed);
    } else if asked() {
        FELL_BACK.fetch_add(1, Relaxed);
    }
}

pub(crate) fn eval_succeeded() {
    FAILED_IN_A_ROW.store(0, Relaxed);
}

pub(crate) fn eval_failed(result: u32) {
    let streak = FAILED_IN_A_ROW.fetch_add(1, Relaxed) + 1;
    if streak == 1 {
        tracing::warn!(
            result = format_args!("{result:#x}"),
            "Ray Reconstruction: NGX evaluate failed; falling back to DLSS SR"
        );
    }
    if streak >= GIVE_UP_AFTER && !GIVEN_UP.swap(true, Relaxed) {
        tracing::error!(
            streak,
            result = format_args!("{result:#x}"),
            "Ray Reconstruction: giving up after consecutive driver refusals; staying on DLSS SR"
        );
    }
}

pub(crate) struct Guides {
    pub albedo: ID3D12Resource,
    pub specular: ID3D12Resource,
    pub normals: ID3D12Resource,
    pub roughness: Option<ID3D12Resource>,
    pub hit: Option<ID3D12Resource>,
    pub specular_mv: Option<ID3D12Resource>,
    pub packed: bool,
    pub converted: bool,
    pub hit_source_size: Option<[u32; 2]>,
    _held: Vec<crate::resource::Held>,
}

fn fallback(why: &str) -> Option<Guides> {
    static LAST_WHY: Mutex<String> = Mutex::new(String::new());
    let mut last = LAST_WHY.lock().unwrap_or_else(|e| e.into_inner());
    if *last != why {
        tracing::warn!("Ray Reconstruction: falling back to DLSS SR ({why})");
        *last = why.to_owned();
    }
    None
}

fn prepared_texture(
    list: &HostList,
    address: usize,
    name: &str,
    held: &mut Vec<crate::resource::Held>,
    least: [u32; 2],
) -> Result<ID3D12Resource, String> {
    let Some(pinned) = crate::resource::held_texture(address) else {
        return Err(format!("{name}: texture released"));
    };
    let this = pinned.get();
    held.push(pinned);
    let Some(tex) = crate::dlss::input_resource(list, this) else {
        return Err(format!("{name}: no host copy"));
    };
    // SAFETY: live D3D12 resource pinned in `held`.
    let desc = unsafe { tex.GetDesc() };
    if desc.Width < u64::from(least[0]) || desc.Height < least[1] {
        return Err(format!(
            "{name} is {}x{}, smaller than render {}x{}",
            desc.Width, desc.Height, least[0], least[1]
        ));
    }
    Ok(tex.clone())
}

pub(crate) fn gather(
    list: &HostList,
    render: [u32; 2],
    flags: u32,
    live_view: Option<View>,
) -> Option<Guides> {
    if !ready() {
        return None;
    }
    let map = match map() {
        None => return fallback("LARP_DLSS_RR_GBUFFER=none disables G-buffer detection"),
        Some(Err(why)) => return fallback(&format!("LARP_DLSS_RR_GBUFFER invalid: {why}")),
        Some(Ok(map)) => map,
    };
    if flags & FFX_HDR == 0 {
        return fallback("colour input is not HDR");
    }
    let now = crate::queue::presented() + 1;
    let bound = match gbuffer::latest_for(render) {
        Some(bound) if now.saturating_sub(bound.frame) <= FRESH_FRAMES => bound,
        Some(_) => {
            return fallback(&format!(
                "G-buffer {} ({}x{}) not bound in the last {FRESH_FRAMES} frames",
                gbuffer::pass_key(&map.pass),
                render[0],
                render[1]
            ));
        }
        None => match gbuffer::latest() {
            Some(other) if now.saturating_sub(other.frame) <= FRESH_FRAMES => {
                return fallback(&format!(
                    "G-buffer size {}x{} != render {}x{}",
                    other.size[0], other.size[1], render[0], render[1]
                ));
            }
            Some(_) => {
                return fallback(&format!(
                    "G-buffer {} not bound in the last {FRESH_FRAMES} frames",
                    gbuffer::pass_key(&map.pass)
                ));
            }
            None => {
                return fallback(&format!(
                    "G-buffer {} not yet seen",
                    gbuffer::pass_key(&map.pass)
                ));
            }
        },
    };
    let mut held = Vec::new();
    let mut hit_tex: Option<(ID3D12Resource, u32)> = None;
    let mut hit_source_size = None;
    if !env_hit().is_empty() {
        let noted = *HIT.lock().unwrap_or_else(|e| e.into_inner());
        let mut skipped = Vec::new();
        for &source in env_hit() {
            let found = fresh_hit(source, noted[source.index()], now).and_then(|res| {
                if !map.converts() {
                    return Err(format!(
                        "{}: needs the G-buffer conversion pass to remap misses",
                        source.name()
                    ));
                }
                let tex = prepared_texture(list, res, source.name(), &mut held, [1, 1])?;
                // SAFETY: live D3D12 resource pinned in `held`.
                let desc = unsafe { tex.GetDesc() };
                if desc.Format.0 as u32 != source.format() {
                    return Err(format!(
                        "{}: format {} is not {}",
                        source.name(),
                        desc.Format.0,
                        source.format()
                    ));
                }
                Ok((tex, [desc.Width as u32, desc.Height]))
            });
            match found {
                Ok((tex, size)) => {
                    hit_state(Ok((source, skipped.join("; "))));
                    hit_source_size = Some(size);
                    hit_tex = Some((tex, source.kind()));
                    break;
                }
                Err(why) => skipped.push(why),
            }
        }
        if hit_tex.is_none() {
            hit_state(Err(skipped.join("; ")));
        }
    }
    let mut slot_tex = |slot: usize, name: &str| -> Result<ID3D12Resource, String> {
        let &addr = bound
            .slots
            .get(slot)
            .ok_or_else(|| format!("{name}: slot {slot} missing"))?;
        prepared_texture(list, addr, name, &mut held, render)
    };
    if map.converts() {
        let mut cache: Vec<(usize, ID3D12Resource)> = Vec::new();
        let mut get_slot = |slot: usize, name: &str| -> Result<ID3D12Resource, String> {
            if let Some((_, t)) = cache.iter().find(|(s, _)| *s == slot) {
                return Ok(t.clone());
            }
            let t = slot_tex(slot, name)?;
            cache.push((slot, t.clone()));
            Ok(t)
        };
        let albedo_in = match get_slot(map.albedo, "albedo") {
            Ok(t) => t,
            Err(why) => return fallback(&why),
        };
        let normals_in = match get_slot(map.normals, "normals") {
            Ok(t) => t,
            Err(why) => return fallback(&why),
        };
        let rough_in = match get_slot(map.roughness_slot(), "roughness") {
            Ok(t) => t,
            Err(why) => return fallback(&why),
        };
        let specular_in = match get_slot(map.specular, "specular") {
            Ok(t) => t,
            Err(why) => return fallback(&why),
        };
        let inputs = [
            convert::Input {
                texture: &albedo_in,
                view_format: map.pass[map.albedo],
            },
            convert::Input {
                texture: &normals_in,
                view_format: map.pass[map.normals],
            },
            convert::Input {
                texture: &rough_in,
                view_format: map.pass[map.roughness_slot()],
            },
            convert::Input {
                texture: &specular_in,
                view_format: map.pass[map.specular],
            },
        ];
        if let Some(why) = map.plain_normals_refused(convert::view_format(&inputs[1]).0 as u32) {
            return fallback(&format!("normals: {why}"));
        }
        let specular_mv = map
            .specular_motion
            .and_then(|slot| slot_tex(slot, "specular motion vectors").ok())
            // SAFETY: live D3D12 resource pinned in `held`.
            .filter(|t| matches!(unsafe { t.GetDesc() }.Format.0, 16 | 34));
        let made = match convert::record(
            list,
            render,
            convert::Kinds::of(map),
            &inputs,
            hit_tex.as_ref().map(|(t, kind)| (t, *kind)),
            live_view.or_else(view),
        ) {
            Ok(m) => m,
            Err(why) => return fallback(&why),
        };
        let [albedo, specular, normals, hit_out] = made;
        return Some(Guides {
            albedo,
            specular,
            normals,
            roughness: None,
            hit: hit_tex.map(|_| hit_out),
            specular_mv,
            packed: true,
            converted: true,
            hit_source_size,
            _held: held,
        });
    }
    let albedo = match slot_tex(map.albedo, "albedo") {
        Ok(t) => t,
        Err(why) => return fallback(&why),
    };
    let specular = match slot_tex(map.specular, "specular") {
        Ok(t) => t,
        Err(why) => return fallback(&why),
    };
    let normals = match slot_tex(map.normals, "normals") {
        Ok(t) => t,
        Err(why) => return fallback(&why),
    };
    let roughness = match map.roughness {
        Roughness::Packed => None,
        Roughness::Slot(s) | Roughness::Gloss(s) => match slot_tex(s, "roughness") {
            Ok(t) => Some(t),
            Err(why) => return fallback(&why),
        },
    };
    let specular_mv = map
        .specular_motion
        .and_then(|s| slot_tex(s, "specular motion vectors").ok());
    Some(Guides {
        albedo,
        specular,
        normals,
        roughness,
        hit: None,
        specular_mv,
        packed: map.roughness == Roughness::Packed,
        converted: false,
        hit_source_size: None,
        _held: held,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_map_matches_default_gbuffer() {
        let map = Map::parse(BUILT_IN).unwrap();
        assert_eq!(map.pass, vec![29, 28, 28, 28, 34, 28]);
        assert_eq!((map.albedo, map.specular, map.normals), (0, 2, 1));
        assert_eq!(
            (map.normals_kind, map.specular_kind, map.roughness),
            (Normals::Oct24, Specular::F0Squared, Roughness::Gloss(1))
        );
        assert!(map.converts());
        assert_eq!(map.roughness_slot(), 1);
    }

    #[test]
    fn hit_distance_is_fresh_for_four_frames() {
        for source in [HitSource::Full, HitSource::Half] {
            assert!(
                fresh_hit(source, None, 10)
                    .unwrap_err()
                    .contains("not yet dispatched")
            );
            assert_eq!(fresh_hit(source, Some((0xabc, 10)), 10), Ok(0xabc));
            assert_eq!(fresh_hit(source, Some((0xabc, 6)), 10), Ok(0xabc));
            assert_eq!(fresh_hit(source, Some((0xabc, 12)), 10), Ok(0xabc));
            assert!(
                fresh_hit(source, Some((0xabc, 5)), 10)
                    .unwrap_err()
                    .contains("last 4 frames")
            );
        }
    }

    #[test]
    fn hit_sources_are_reflection_distance_never_primary_depth() {
        assert_eq!(parse_hit(None), &[HitSource::Full, HitSource::Half]);
        assert_eq!(parse_hit(Some("1")), &[HitSource::Full, HitSource::Half]);
        assert_eq!(parse_hit(Some(" FULL ")), &[HitSource::Full]);
        assert_eq!(parse_hit(Some("half")), &[HitSource::Half]);
        assert!(parse_hit(Some("0")).is_empty());
        assert!(parse_hit(Some("off")).is_empty());
        assert_eq!(HitSource::Full.format(), 10);
        assert_eq!(HitSource::Half.format(), 34);
        assert_eq!(HitSource::Full.kind(), convert::HIT_ABS);
        assert_eq!(HitSource::Half.kind(), convert::HIT_SIGNED);
        assert_ne!(HitSource::Full.index(), HitSource::Half.index());
    }

    #[test]
    fn map_parse_rejects_invalid_specs() {
        assert!(Map::parse("albedo:0,specular:2,normals:1,roughness:1a").is_err());
        assert!(Map::parse("pass:29/28,albedo:0,specular:2,normals:1,roughness:1a").is_err());
        assert!(Map::parse("pass:29/28/_/28,albedo:0,specular:2,normals:1,roughness:1a").is_err());
        assert!(
            Map::parse("pass:29/28/28,albedo:0,specular:2,normals:1oct24,roughness:1a").is_err()
        );
        assert!(Map::parse("pass:29/28/28,albedo:0,specular:2,normals:1,roughness:1").is_err());
    }

    #[test]
    fn map_parse_supports_unpacked_plain_layout() {
        let map =
            Map::parse("pass:10/10/10/54/34,albedo:0,specular:2,normals:1,roughness:3,specmv:4")
                .unwrap();
        assert!(!map.converts());
        assert_eq!(map.roughness, Roughness::Slot(3));
        assert_eq!(map.specular_motion, Some(4));
        assert!(map.plain_normals_refused(10).is_none());
        assert!(map.plain_normals_refused(28).is_some());
    }

    #[test]
    fn parse_env_flag_handles_truthy_and_falsy() {
        assert_eq!(parse_env_flag("1"), Some(true));
        assert_eq!(parse_env_flag(" ON "), Some(true));
        assert_eq!(parse_env_flag("true"), Some(true));
        assert_eq!(parse_env_flag("0"), Some(false));
        assert_eq!(parse_env_flag("off"), Some(false));
        assert_eq!(parse_env_flag("FALSE"), Some(false));
        assert_eq!(parse_env_flag("maybe"), None);
    }

    #[test]
    fn parse_preset_defaults_to_e_and_parses_overrides() {
        assert_eq!(parse_preset(""), (5, None));
        assert_eq!(parse_preset("default"), (0, None));
        assert_eq!(parse_preset("0"), (0, None));
        assert_eq!(parse_preset("d"), (4, None));
        assert_eq!(parse_preset("E"), (5, None));
        assert_eq!(parse_preset(" f "), (6, None));
        assert_eq!(parse_preset("6"), (6, None));
        assert_eq!(parse_preset("unknown"), (5, Some("unknown")));
        assert_eq!(parse_preset("a"), (5, Some("a")));
        assert_eq!(parse_preset("K"), (5, Some("K")));
        assert_eq!(preset_name(0), "default");
        assert_eq!(preset_name(5), "E");
        assert_eq!(preset_name(6), "F");
    }

    #[test]
    fn switching_triggers_reset_only_when_changing_mode() {
        LAST_TAKEN.store(0, Relaxed);
        assert!(!switching(true) && !switching(false));
        took(false);
        assert!(!switching(false));
        assert!(switching(true));
        took(true);
        assert!(!switching(true));
        assert!(switching(false));
        LAST_TAKEN.store(0, Relaxed);
    }

    #[test]
    fn view_world_to_view_maps_camera_position_to_origin() {
        // 90-deg yaw rotation around Z: view_to_world rows, world_to_view = transpose.
        let r = [
            [0.0f32, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let inv = [
            [0.0f32, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let pos = [12.5f32, -34.25, 7.75];
        let mut words = vec![0u32; 51];
        for row in 0..4 {
            for col in 0..4 {
                words[row * 4 + col] = r[row][col].to_bits();
                words[32 + row * 4 + col] = inv[row][col].to_bits();
            }
        }
        words[16] = 1.0f32.to_bits();
        words[21] = 1.0f32.to_bits();
        words[48] = (-pos[0]).to_bits();
        words[49] = (-pos[1]).to_bits();
        words[50] = (-pos[2]).to_bits();

        let view = View::of_constants(&words).expect("valid camera constants");
        assert_eq!(view.position, pos);
        let p = [pos[0], pos[1], pos[2], 1.0f32];
        let mut transformed = [0.0f32; 4];
        for j in 0..4 {
            transformed[j] = (0..4).map(|i| p[i] * view.world_to_view[i][j]).sum();
        }
        for (actual, expected) in transformed.iter().zip([0.0f32, 0.0, 0.0, 1.0]) {
            assert!((actual - expected).abs() < 1e-5, "got {transformed:?}");
        }
    }

    /// The constants of `71883e40620a567a` and the live viewport camera
    /// describe the same view: words 48..51 hold `-at` (seen in play,
    /// `[2359.46, 5504.28, -4.15]` beside the camera's `[-2359.46, -5504.28, 4.15]`
    /// with the same forward), so both give one position and one `WorldToView`.
    #[test]
    fn view_of_constants_matches_live_camera_position_and_translation() {
        let (c, s) = (0.4f32.cos(), 0.4f32.sin());
        let (right, up, back) = ([c, s, 0.0f32], [-s, c, 0.0f32], [0.0f32, 0.0, 1.0]);
        let at = [-2359.4644f32, -5504.276, 4.14677];
        let cam = crate::dlssfg::Camera {
            matrix: [
                [right[0], right[1], right[2], 0.0],
                [up[0], up[1], up[2], 0.0],
                [back[0], back[1], back[2], 0.0],
                [at[0], at[1], at[2], 1.0],
            ],
            near: 0.15,
            far: 10_000.0,
            fov_degrees: 60.0,
            aspect: 16.0 / 9.0,
        };
        let live = View::from_camera(&cam, [0.15, 10_000.0], 60.0f32.to_radians(), 16.0 / 9.0)
            .expect("valid viewport camera");

        let mut words = vec![0u32; 51];
        for row in 0..3 {
            for col in 0..3 {
                words[row * 4 + col] = live.world_to_view[row][col].to_bits();
                words[32 + row * 4 + col] = live.view_to_world[row][col].to_bits();
            }
        }
        words[15] = 1.0f32.to_bits();
        words[47] = 1.0f32.to_bits();
        words[16] = live.scale[0].to_bits();
        words[21] = live.scale[1].to_bits();
        for i in 0..3 {
            words[48 + i] = (-at[i]).to_bits();
        }
        let constants = View::of_constants(&words).expect("valid camera constants");

        assert_eq!(constants.position, live.position);
        assert_eq!(constants.view_to_world[2], live.view_to_world[2]);
        for (a, b) in constants
            .world_to_view
            .iter()
            .flatten()
            .zip(live.world_to_view.iter().flatten())
        {
            assert!(
                (a - b).abs() < 1e-2,
                "{:?} != {:?}",
                constants.world_to_view,
                live.world_to_view
            );
        }
    }

    #[test]
    fn view_rejects_non_orthonormal_or_nan_position() {
        let mut words = vec![0u32; 51];
        for i in 0..4 {
            words[i * 4 + i] = 1.0f32.to_bits();
            words[32 + i * 4 + i] = 1.0f32.to_bits();
        }
        words[48] = f32::NAN.to_bits();
        assert!(View::of_constants(&words).is_none());

        words[48] = 0.0f32.to_bits();
        words[0] = 2.0f32.to_bits();
        assert!(View::of_constants(&words).is_none());
    }

    #[test]
    fn view_from_camera_maps_position_to_origin_and_forward_to_neg_z() {
        // 90-deg yaw around Z: right=(0,1,0), up=(-1,0,0), back=(0,0,1)
        let pos = [12.5f32, -34.25, 7.75];
        let cam = crate::dlssfg::Camera {
            matrix: [
                [0.0, 1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [pos[0], pos[1], pos[2], 1.0],
            ],
            near: 0.15,
            far: 10_000.0,
            fov_degrees: 60.0,
            aspect: 16.0 / 9.0,
        };
        let fov = 60.0f32.to_radians();
        let view = View::from_camera(&cam, [10_000.0, 0.15], fov, 16.0 / 9.0)
            .expect("valid viewport camera");
        let mul = |p: [f32; 4]| -> [f32; 4] {
            std::array::from_fn(|j| (0..4).map(|i| p[i] * view.world_to_view[i][j]).sum())
        };
        let origin = mul([pos[0], pos[1], pos[2], 1.0]);
        for (a, e) in origin.iter().zip([0.0f32, 0.0, 0.0, 1.0]) {
            assert!((a - e).abs() < 1e-4, "origin got {origin:?}");
        }
        // Camera looks down -back = (0, 0, -1), so pos - back maps to (0, 0, -1, 1) in view space.
        let ahead = mul([pos[0], pos[1], pos[2] - 1.0, 1.0]);
        for (a, e) in ahead.iter().zip([0.0f32, 0.0, -1.0, 1.0]) {
            assert!((a - e).abs() < 1e-4, "ahead got {ahead:?}");
        }
        let expected_sy = 1.0 / (fov / 2.0).tan();
        let expected_sx = expected_sy / (16.0 / 9.0);
        assert!((view.scale[0] - expected_sx).abs() < 1e-4);
        assert!((view.scale[1] - expected_sy).abs() < 1e-4);
    }

    #[test]
    fn view_from_camera_rejects_mismatched_projection_or_bad_axes() {
        let mut cam = crate::dlssfg::Camera {
            matrix: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            near: 0.15,
            far: 10_000.0,
            fov_degrees: 60.0,
            aspect: 16.0 / 9.0,
        };
        let fov = 60.0f32.to_radians();
        // Mismatched FOV
        assert!(
            View::from_camera(&cam, [0.15, 10_000.0], 45.0f32.to_radians(), 16.0 / 9.0).is_none()
        );
        // Mismatched near plane
        assert!(View::from_camera(&cam, [1.0, 10_000.0], fov, 16.0 / 9.0).is_none());
        // Non-unit axis
        cam.matrix[0][0] = 2.0;
        assert!(View::from_camera(&cam, [0.15, 10_000.0], fov, 16.0 / 9.0).is_none());
    }
}
