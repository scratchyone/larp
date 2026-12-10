use crate::json::Json;

pub fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

/// n, mean, median, p5, p95, p99, min, max of `v` (sorted in place).
pub fn summary(v: &mut [f64]) -> Json {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    let mean = if n == 0 { f64::NAN } else { v.iter().sum::<f64>() / n as f64 };
    Json::obj()
        .set("n", Json::from(n as f64))
        .set("mean", Json::from(mean))
        .set("median", Json::from(pct(v, 0.5)))
        .set("p5", Json::from(pct(v, 0.05)))
        .set("p95", Json::from(pct(v, 0.95)))
        .set("p99", Json::from(pct(v, 0.99)))
        .set("min", Json::from(v.first().copied().unwrap_or(f64::NAN)))
        .set("max", Json::from(v.last().copied().unwrap_or(f64::NAN)))
}

/// FNV-1a 64 of bytes, for cross-API identity checks.
pub fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Compare two RGBA16F images (rgb only): identical texels, max abs
/// difference, mean abs difference, PSNR over [0, peak] after x/(1+x).
pub fn compare_rgba16f(a: &[u8], b: &[u8]) -> Json {
    let n = a.len().min(b.len()) / 8;
    let mut same = 0usize;
    let mut max_abs = 0f64;
    let mut sum_abs = 0f64;
    let mut sse = 0f64;
    for i in 0..n {
        let ta = &a[i * 8..i * 8 + 8];
        let tb = &b[i * 8..i * 8 + 8];
        if ta[..6] == tb[..6] {
            same += 1;
        }
        for c in 0..3 {
            let va = f16_to_f32(u16::from_le_bytes([ta[c * 2], ta[c * 2 + 1]])) as f64;
            let vb = f16_to_f32(u16::from_le_bytes([tb[c * 2], tb[c * 2 + 1]])) as f64;
            if !(va.is_finite() && vb.is_finite()) {
                continue;
            }
            let d = (va - vb).abs();
            max_abs = max_abs.max(d);
            sum_abs += d;
            let ta2 = va / (1.0 + va.abs());
            let tb2 = vb / (1.0 + vb.abs());
            sse += (ta2 - tb2) * (ta2 - tb2);
        }
    }
    let mse = sse / (n.max(1) * 3) as f64;
    Json::obj()
        .set("texels", Json::from(n as f64))
        .set("identical_texels", Json::from(same as f64))
        .set("identical_fraction", Json::from(same as f64 / n.max(1) as f64))
        .set("max_abs", Json::from(max_abs))
        .set("mean_abs", Json::from(sum_abs / (n.max(1) * 3) as f64))
        .set("psnr_tonemapped_db", Json::from(if mse == 0.0 { f64::INFINITY } else { -10.0 * mse.log10() }))
}
