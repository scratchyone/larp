//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        let aniso = self.mag >= 2 || self.min >= 2;
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            MipLODBias: self.bias,
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.compare.max(1) as i32),
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        }
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: f(11),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}

fn parse_mip_lod_bias(value: Option<&str>) -> f32 {
    let Some(raw) = value else { return 0.0 };
    let v = raw.trim();
    if v.is_empty() {
        return 0.0;
    }
    match v.parse::<f32>() {
        Ok(delta) if delta.is_finite() => delta.clamp(-8.0, 8.0),
        _ => 0.0,
    }
}

fn parse_force_aniso(value: Option<&str>) -> Option<u32> {
    let raw = value?.trim();
    if raw.is_empty()
        || matches!(
            raw.to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    {
        return None;
    }
    let n = raw.parse::<u32>().ok()?;
    (n >= 2).then(|| n.clamp(2, 16))
}

fn configured_overrides() -> (f32, Option<u32>) {
    static CFG: OnceLock<(f32, Option<u32>)> = OnceLock::new();
    *CFG.get_or_init(|| {
        let bias = parse_mip_lod_bias(std::env::var("LARP_MIP_LOD_BIAS").ok().as_deref());
        let aniso = parse_force_aniso(std::env::var("LARP_FORCE_ANISO").ok().as_deref());
        if bias != 0.0 || aniso.is_some() {
            tracing::info!(
                mip_lod_bias_delta = bias,
                force_aniso = ?aniso,
                "samplers: opt-in heap sampler overrides active (Cache: NONE)"
            );
        }
        (bias, aniso)
    })
}

/// True for standard (non-comparison, non-min/max reduction) mipmapped samplers.
fn is_standard_mipmapped(desc: &D3D12_SAMPLER_DESC) -> bool {
    let filter = desc.Filter.0 as u32;
    let reduction = (filter >> 7) & 3;
    reduction == 0
        && desc.MaxLOD.is_finite()
        && desc.MinLOD.is_finite()
        && desc.MaxLOD > desc.MinLOD
}

fn apply_overrides(desc: &mut D3D12_SAMPLER_DESC, mip_bias_delta: f32, force_aniso: Option<u32>) {
    if !is_standard_mipmapped(desc) {
        return;
    }
    if mip_bias_delta != 0.0 && desc.MipLODBias.is_finite() {
        desc.MipLODBias = (desc.MipLODBias + mip_bias_delta).clamp(-16.0, 15.99);
    }
    if let Some(target_aniso) = force_aniso {
        let filter = desc.Filter.0 as u32;
        // Promote existing anisotropic (0x55) or trilinear (0x15) samplers;
        // leave point and mip-point samplers untouched.
        if filter == 0x55 || filter == 0x15 {
            desc.Filter = D3D12_FILTER_ANISOTROPIC;
            desc.MaxAnisotropy = desc.MaxAnisotropy.max(target_aniso).clamp(1, 16);
        }
    }
}

struct Telemetry {
    total: u64,
    mipmapped: u64,
    negative_bias: u64,
    min_bias: f32,
    max_bias: f32,
    max_aniso: u32,
    aniso_buckets: [u64; 5], // 1x, 2x, 4x, 8x, 16x
    logged_count: u32,
    logged_min_bias: f32,
    logged_max_aniso: u32,
}

impl Default for Telemetry {
    fn default() -> Self {
        Self {
            total: 0,
            mipmapped: 0,
            negative_bias: 0,
            min_bias: f32::INFINITY,
            max_bias: f32::NEG_INFINITY,
            max_aniso: 0,
            aniso_buckets: [0; 5],
            logged_count: 0,
            logged_min_bias: f32::INFINITY,
            logged_max_aniso: 0,
        }
    }
}

fn record_telemetry(desc: &D3D12_SAMPLER_DESC) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if SEEN.fetch_add(1, Relaxed) >= 4096 {
        return;
    }
    static STATS: Mutex<Option<Telemetry>> = Mutex::new(None);
    let mut guard = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.get_or_insert_with(Telemetry::default);
    s.total += 1;
    if is_standard_mipmapped(desc) {
        s.mipmapped += 1;
        if desc.MipLODBias.is_finite() {
            if desc.MipLODBias < 0.0 {
                s.negative_bias += 1;
            }
            s.min_bias = s.min_bias.min(desc.MipLODBias);
            s.max_bias = s.max_bias.max(desc.MipLODBias);
        }
        let filter = desc.Filter.0 as u32;
        let eff_aniso = if filter == 0x55 {
            desc.MaxAnisotropy.clamp(1, 16)
        } else {
            1
        };
        s.max_aniso = s.max_aniso.max(eff_aniso);
        let bucket = match eff_aniso {
            0..=1 => 0,
            2 => 1,
            3..=4 => 2,
            5..=8 => 3,
            _ => 4,
        };
        s.aniso_buckets[bucket] += 1;
    }
    let should_log = (s.logged_count == 0 && s.total == 64)
        || (s.logged_count > 0
            && s.logged_count < 4
            && s.mipmapped > 0
            && ((s.min_bias + 0.05 < s.logged_min_bias) || s.max_aniso > s.logged_max_aniso));
    if should_log {
        s.logged_count += 1;
        s.logged_min_bias = s.min_bias;
        s.logged_max_aniso = s.max_aniso;
        tracing::info!(
            total = s.total,
            mipmapped = s.mipmapped,
            negative_bias = s.negative_bias,
            min_bias = if s.min_bias.is_finite() { s.min_bias } else { 0.0 },
            max_bias = if s.max_bias.is_finite() { s.max_bias } else { 0.0 },
            max_aniso = s.max_aniso,
            aniso_1_2_4_8_16 = ?s.aniso_buckets,
            "samplers: title heap sampler MipLODBias and anisotropy summary"
        );
    }
}

/// Records title heap sampler telemetry (pre-override) and applies any opt-in
/// `LARP_MIP_LOD_BIAS` / `LARP_FORCE_ANISO` overrides. Dynamic heap samplers
/// only (`CreateSampler` / `CreateSamplerX`): zero static-sampler or shader
/// cache impact.
pub(crate) fn adjust_heap_sampler(desc: &mut D3D12_SAMPLER_DESC) {
    record_telemetry(desc);
    let (bias, aniso) = configured_overrides();
    if bias != 0.0 || aniso.is_some() {
        apply_overrides(desc, bias, aniso);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trilinear(bias: f32) -> D3D12_SAMPLER_DESC {
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            MipLODBias: bias,
            MaxAnisotropy: 1,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            BorderColor: [0.0; 4],
            MinLOD: 0.0,
            MaxLOD: f32::MAX,
        }
    }

    #[test]
    fn parses_mip_bias_and_aniso_env_vars() {
        assert_eq!(parse_mip_lod_bias(None), 0.0);
        assert_eq!(parse_mip_lod_bias(Some("")), 0.0);
        assert_eq!(parse_mip_lod_bias(Some(" -0.75 ")), -0.75);
        assert_eq!(parse_mip_lod_bias(Some("-99")), -8.0);
        assert_eq!(parse_mip_lod_bias(Some("NaN")), 0.0);

        assert_eq!(parse_force_aniso(None), None);
        assert_eq!(parse_force_aniso(Some("off")), None);
        assert_eq!(parse_force_aniso(Some("1")), None);
        assert_eq!(parse_force_aniso(Some("8")), Some(8));
        assert_eq!(parse_force_aniso(Some("16")), Some(16));
        assert_eq!(parse_force_aniso(Some("32")), Some(16));
    }

    #[test]
    fn overrides_adjust_mipmapped_samplers_and_skip_special_samplers() {
        let mut s = trilinear(-1.0);
        apply_overrides(&mut s, -0.5, Some(16));
        assert!((s.MipLODBias - -1.5).abs() < 1e-6);
        assert_eq!(s.Filter, D3D12_FILTER_ANISOTROPIC);
        assert_eq!(s.MaxAnisotropy, 16);

        // Single-mip sampler (UI / LUT): untouched.
        let mut single = trilinear(0.0);
        single.MaxLOD = 0.0;
        apply_overrides(&mut single, -1.0, Some(16));
        assert_eq!(single.MipLODBias, 0.0);
        assert_eq!(single.Filter, D3D12_FILTER_MIN_MAG_MIP_LINEAR);
        assert_eq!(single.MaxAnisotropy, 1);

        // Comparison sampler (shadow PCF): untouched.
        let mut cmp = trilinear(0.0);
        cmp.Filter = D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR;
        apply_overrides(&mut cmp, -1.0, Some(16));
        assert_eq!(cmp.MipLODBias, 0.0);
        assert_eq!(cmp.Filter, D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR);

        // Point sampler: bias applies if mipmapped, but filter is NOT promoted to aniso.
        let mut pt = trilinear(0.0);
        pt.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
        apply_overrides(&mut pt, -0.5, Some(16));
        assert!((pt.MipLODBias - -0.5).abs() < 1e-6);
        assert_eq!(pt.Filter, D3D12_FILTER_MIN_MAG_MIP_POINT);
        assert_eq!(pt.MaxAnisotropy, 1);
    }

    #[test]
    fn console_sampler_preserves_negative_mip_bias_and_16x_af() {
        let mut words = [0u32; 27];
        words[1] = 3; // aniso linear mag
        words[2] = 3; // aniso linear min
        words[3] = 2; // linear mip
        words[6] = 1; // wrap
        words[7] = 1;
        words[8] = 1;
        words[9] = 0.0f32.to_bits();
        words[10] = 14.0f32.to_bits();
        words[11] = (-2.0f32).to_bits();
        words[13] = 16;
        words[16] = 1; // never
        let desc = console(&words);
        assert_eq!(desc.Filter, D3D12_FILTER_ANISOTROPIC);
        assert_eq!(desc.MipLODBias, -2.0);
        assert_eq!(desc.MaxAnisotropy, 16);
        assert_eq!(desc.MinLOD, 0.0);
        assert_eq!(desc.MaxLOD, 14.0);
    }
}
