//! A CPU model of the composite's HLSL (plain f32, std math), for checking
//! that a backend draws the right image at all: bindings, push constants,
//! placement, the Y direction. It is not bit-exact by design (the GPU's log2,
//! exp2 and division are approximations); exactness between APIs is what the
//! matched captures check.

#![allow(clippy::excessive_precision)]

use crate::conform::{Case, PlaneFormat, PlaneSpec, texels};

fn f16_to_f32(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10) & 0x1f;
    let m = (h & 0x3ff) as f32;
    match e {
        0 => s * m * 2f32.powi(-24),
        31 if m == 0.0 => s * f32::INFINITY,
        31 => f32::NAN,
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e as i32 - 15),
    }
}

/// The texel `(x, y)` of a plane as the shader samples it (RGBA).
pub fn fetch(p: &PlaneSpec, data: &[u8], x: u32, y: u32) -> [f32; 4] {
    let i = ((y * p.width + x) * p.format.bytes()) as usize;
    match p.format {
        PlaneFormat::Rgba16Float => {
            let c = |k: usize| f16_to_f32(u16::from_le_bytes([data[i + k * 2], data[i + k * 2 + 1]]));
            [c(0), c(1), c(2), c(3)]
        }
        PlaneFormat::Rgb10A2 => {
            let v = u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
            let c = |s: u32| ((v >> s) & 0x3ff) as f32 / 1023.0;
            [c(0), c(10), c(20), (v >> 30) as f32 / 3.0]
        }
        PlaneFormat::Rgba8 => [0, 1, 2, 3].map(|k| data[i + k] as f32 / 255.0),
        PlaneFormat::Bgra8 => [2, 1, 0, 3].map(|k| data[i + k] as f32 / 255.0),
        PlaneFormat::R32Float => [f32::from_le_bytes(data[i..i + 4].try_into().unwrap()), 0.0, 0.0, 1.0],
        PlaneFormat::R16Float => [f16_to_f32(u16::from_le_bytes([data[i], data[i + 1]])), 0.0, 0.0, 1.0],
    }
}

fn clean1(v: f32) -> f32 {
    if v.is_nan() { 1.0 } else { v.clamp(0.0, 1.0) }
}

fn finite1(v: f32) -> f32 {
    if v.is_nan() {
        1.0
    } else if v.is_infinite() {
        if v < 0.0 { -65504.0 } else { 65504.0 }
    } else {
        v
    }
}

const TO_709: [[f32; 3]; 3] =
    [[1.6604910, -0.5876411, -0.0728499], [-0.1245505, 1.1328999, -0.0083494], [-0.0181508, -0.1005789, 1.1187297]];
const TO_2020: [[f32; 3]; 3] =
    [[0.6274039, 0.3292830, 0.0433131], [0.0690973, 0.9195404, 0.0113623], [0.0163914, 0.0880133, 0.8955953]];

fn mul(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

fn pq_to_linear(c: f32) -> f32 {
    let p = clean1(c).powf(1.0 / 78.84375);
    ((p - 0.8359375).max(0.0) / (18.8515625 - 18.6875 * p).max(1e-6)).powf(1.0 / 0.1593017578125) * 10000.0
}

fn linear_to_pq(n: f32) -> f32 {
    let p = (n / 10000.0).clamp(0.0, 1.0).powf(0.1593017578125);
    ((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p)).powf(78.84375)
}

fn decode(v: [f32; 3], space: u32, pw: f32) -> [f32; 3] {
    match space {
        12 => mul(&TO_709, v.map(pq_to_linear)).map(|x| x / 80.0),
        1 => v.map(finite1),
        _ => v.map(|x| clean1(x).powf(2.2) * (pw / 80.0)),
    }
}

fn encode(v: [f32; 3], space: u32, pw: f32) -> [f32; 3] {
    match space {
        12 => mul(&TO_2020, v).map(|x| linear_to_pq(x * 80.0)),
        1 => v.map(finite1),
        _ => v.map(|x| (x * (80.0 / pw)).clamp(0.0, 1.0).powf(1.0 / 2.2)),
    }
}

fn space_of(p: &PlaneSpec, output_space: u32) -> u32 {
    match p.color_space {
        Some(s @ (0 | 1 | 12)) => s,
        _ if output_space == 0 => 0,
        _ if p.format == PlaneFormat::Rgb10A2 => 12,
        _ if p.format == PlaneFormat::Rgba16Float => 1,
        _ => 0,
    }
}

/// The output pixel `(x, y)` of a one-overlay case whose planes are whole and
/// output-sized (no filtering), as RGB.
pub fn pixel(case: &Case, base: &[u8], overlay: Option<&[u8]>, x: u32, y: u32) -> Option<[f32; 3]> {
    if case.overlays.len() > 1 || case.window.is_some() || case.center_legacy_ui {
        return None;
    }
    let whole = |p: &PlaneSpec| p.width == case.size[0] && p.height == case.size[1] && p.placement == Default::default();
    if !whole(&case.base) || !case.overlays.iter().all(whole) {
        return None;
    }
    if case.base.format == PlaneFormat::Rgba16Float {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                if nx < 0 || ny < 0 || nx >= case.base.width as i32 || ny >= case.base.height as i32 {
                    continue;
                }
                if fetch(&case.base, base, nx as u32, ny as u32).iter().any(|v| !v.is_finite() || v.abs() > 100.0) {
                    return Some([f32::NAN; 3]);
                }
            }
        }
    }
    let s = fetch(&case.base, base, x, y);
    let o = case.overlays.first().zip(overlay).map_or([0.0; 4], |(p, d)| fetch(p, d, x, y));
    let out = case.output_space;
    let (bs, os) = (space_of(&case.base, out), case.overlays.first().map_or(0, |p| space_of(p, out)));
    let alpha = clean1(o[3]);
    let pw = case.paper_white;
    if out == 0 && bs == 0 && os == 0 {
        let mut rgb = [s[0], s[1], s[2]];
        if case.exposure_mul != 1.0 {
            rgb = rgb.map(|c| clean1(c.max(0.0).powf(2.2) * case.exposure_mul).powf(1.0 / 2.2));
        }
        return Some([0, 1, 2].map(|k| clean1(o[k] + rgb[k] * (1.0 - alpha))));
    }
    let bg = decode([s[0], s[1], s[2]], bs, pw).map(|c| c * case.exposure_mul);
    let fg = if alpha > 0.0 { decode([o[0] / alpha, o[1] / alpha, o[2] / alpha], os, pw) } else { [0.0; 3] };
    Some(encode([0, 1, 2].map(|k| fg[k] * alpha + bg[k] * (1.0 - alpha)), out, pw))
}

/// Largest difference, in output code values (UNORM) or relative (fp16),
/// between a capture and the model, over the texels the model covers.
pub fn worst(case: &Case, capture: &[u8]) -> Option<(f32, [u32; 2], [f32; 3], [f32; 3])> {
    let base = texels(&case.base);
    let overlay = case.overlays.first().map(texels);
    let out = PlaneSpec {
        format: case.out,
        width: case.size[0],
        height: case.size[1],
        fill: crate::conform::Fill::Bytes { seed: 0 },
        placement: Default::default(),
        color_space: None,
    };
    let scale = match case.out {
        PlaneFormat::Rgb10A2 => 1023.0,
        PlaneFormat::Rgba16Float => 0.0,
        _ => 255.0,
    };
    let mut worst = (0f32, [0u32; 2], [0f32; 3], [0f32; 3]);
    for y in 0..case.size[1] {
        for x in 0..case.size[0] {
            let want = pixel(case, &base, overlay.as_deref(), x, y)?;
            if want[0].is_nan() {
                // Filtering next to an fp16 Inf/NaN/65504 is the sampler's business
                // (weights of 0 vs tiny); only matched captures judge it.
                continue;
            }
            let got = fetch(&out, capture, x, y);
            for k in 0..3 {
                let d = if case.output_space == 12 {
                    // PQ: compare light, |dnits| over (1% + 0.01 nit).
                    let (a, b) = (pq_to_linear(got[k]), pq_to_linear(want[k]));
                    (a - b).abs() / (0.01 * b + 0.01)
                } else if scale > 0.0 {
                    (got[k] - want[k]).abs() * scale
                } else {
                    (got[k] - want[k]).abs() / (0.01 * want[k].abs() + 0.002)
                };
                if d > worst.0 || d.is_nan() && !worst.0.is_nan() {
                    worst = (d, [x, y], want, [got[0], got[1], got[2]]);
                }
            }
        }
    }
    Some(worst)
}
