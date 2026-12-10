//! Network layout, parameter init, input packing and a CPU reference of the
//! kernels (same encoding, fp16 rounding at the same storage points, fp32/f64
//! accumulation) used by `selftest`.

use crate::scene::{Rng, Sample, Scene, V3};
use half::f16;

pub const N_IN: usize = 48;
pub const N_HID: usize = 64;
pub const N_OUT: usize = 16;
pub const N_LEVELS: usize = 8;
pub const W_OFF: [usize; 4] = [0, N_IN * N_HID, N_IN * N_HID + N_HID * N_HID, N_IN * N_HID + 2 * N_HID * N_HID];
pub const N_WEIGHTS: usize = W_OFF[3] + N_HID * N_OUT;
pub const DIMS: [(usize, usize); 4] = [(N_IN, N_HID), (N_HID, N_HID), (N_HID, N_HID), (N_HID, N_OUT)];

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Push {
    pub aabb_min: [f32; 4],
    pub aabb_inv_ext: [f32; 4],
    pub res_lo: [f32; 4],
    pub res_hi: [f32; 4],
    pub n_rows: u32,
    pub grid_log2: u32,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub inv_batch: f32,
    pub bc1: f32,
    pub bc2: f32,
    pub n_partials: u32,
}

#[derive(Clone)]
pub struct Config {
    pub grid_log2: u32,
    pub res: [f32; N_LEVELS],
    pub aabb_min: V3,
    pub aabb_max: V3,
}

impl Config {
    pub fn new(scene: &Scene, grid_log2: u32, base: f32, finest: f32) -> Config {
        let b = (finest / base).powf(1.0 / (N_LEVELS as f32 - 1.0));
        let mut res = [0.0; N_LEVELS];
        for (l, r) in res.iter_mut().enumerate() {
            *r = (base * b.powi(l as i32)).floor();
        }
        Config { grid_log2, res, aabb_min: scene.aabb_min, aabb_max: scene.aabb_max }
    }
    pub fn grid_entries(&self) -> usize {
        N_LEVELS << self.grid_log2
    }
    pub fn push(&self, n_rows: u32) -> Push {
        let inv = |a: usize| 1.0 / (self.aabb_max[a] - self.aabb_min[a]);
        Push {
            aabb_min: [self.aabb_min[0], self.aabb_min[1], self.aabb_min[2], 0.0],
            aabb_inv_ext: [inv(0), inv(1), inv(2), 0.0],
            res_lo: [self.res[0], self.res[1], self.res[2], self.res[3]],
            res_hi: [self.res[4], self.res[5], self.res[6], self.res[7]],
            n_rows,
            grid_log2: self.grid_log2,
            ..Default::default()
        }
    }
}

pub struct Params {
    pub w: Vec<f32>,
    pub grid: Vec<[f32; 2]>,
}

impl Params {
    /// He-uniform MLP init, small uniform hash-grid features.
    pub fn init(cfg: &Config, seed: u64) -> Params {
        let mut rng = Rng::new(seed);
        let mut w = vec![0.0; N_WEIGHTS];
        for (l, &(fi, fo)) in DIMS.iter().enumerate() {
            let lim = (6.0 / fi as f32).sqrt() * if l == 3 { 0.5 } else { 1.0 };
            for x in &mut w[W_OFF[l]..W_OFF[l] + fi * fo] {
                *x = (rng.f() * 2.0 - 1.0) * lim;
            }
        }
        let grid = (0..cfg.grid_entries()).map(|_| [(rng.f() * 2.0 - 1.0) * 1e-4, (rng.f() * 2.0 - 1.0) * 1e-4]).collect();
        Params { w, grid }
    }
}

fn oct_encode(v: V3) -> [u8; 2] {
    let l1 = v[0].abs() + v[1].abs() + v[2].abs();
    if l1 < 1e-6 {
        return [128, 255];
    }
    let (mut x, mut y) = (v[0] / l1, v[1] / l1);
    if v[2] < 0.0 {
        let (ox, oy) = (x, y);
        x = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        y = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
    }
    let q = |t: f32| ((t * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
    [q(x), q(y)]
}

fn oct_decode(e: [u8; 2]) -> V3 {
    let ex = e[0] as f32 / 255.0 * 2.0 - 1.0;
    let ey = e[1] as f32 / 255.0 * 2.0 - 1.0;
    let mut v = [ex, ey, 1.0 - ex.abs() - ey.abs()];
    let t = (-v[2]).max(0.0);
    v[0] += if v[0] >= 0.0 { -t } else { t };
    v[1] += if v[1] >= 0.0 { -t } else { t };
    crate::scene::norm(v)
}

/// 16-byte GPU record.
pub fn pack(s: &Sample) -> [u32; 4] {
    let n = oct_encode(s.n);
    let d = oct_encode(s.d);
    [s.p[0].to_bits(), s.p[1].to_bits(), s.p[2].to_bits(), u32::from_le_bytes([n[0], n[1], d[0], d[1]])]
}

fn sh4(v: V3) -> [f32; 16] {
    let (x, y, z) = (v[0], v[1], v[2]);
    let (xy, xz, yz, x2, y2, z2) = (x * y, x * z, y * z, x * x, y * y, z * z);
    [
        0.282_094_8,
        -0.488_602_5 * y,
        0.488_602_5 * z,
        -0.488_602_5 * x,
        1.092_548_4 * xy,
        -1.092_548_4 * yz,
        0.946_174_7 * z2 - 0.315_391_57,
        -1.092_548_4 * xz,
        0.546_274_2 * x2 - 0.546_274_2 * y2,
        0.590_043_6 * y * (-3.0 * x2 + y2),
        2.890_611_4 * xy * z,
        0.457_045_8 * y * (1.0 - 5.0 * z2),
        0.373_176_33 * z * (5.0 * z2 - 3.0),
        0.457_045_8 * x * (1.0 - 5.0 * z2),
        1.445_305_7 * z * (x2 - y2),
        0.590_043_6 * x * (-x2 + 3.0 * y2),
    ]
}

/// Corner entry indices (absolute, level offset included) and trilinear weights.
pub fn corners(cfg: &Config, p: V3, level: usize) -> ([usize; 8], [f32; 8]) {
    let res = cfg.res[level];
    let size = 1usize << cfg.grid_log2;
    let r1 = res as u32 + 1;
    let dense = (r1 as f32) * (r1 as f32) * (r1 as f32) <= size as f32;
    let mut idx = [0; 8];
    let mut w = [0.0; 8];
    let mut ic = [0u32; 3];
    let mut f = [0.0f32; 3];
    for a in 0..3 {
        let p01 = ((p[a] - cfg.aabb_min[a]) * (1.0 / (cfg.aabb_max[a] - cfg.aabb_min[a]))).clamp(0.0, 1.0);
        let x = p01 * res;
        let c0 = x.floor().min(res - 1.0);
        f[a] = x - c0;
        ic[a] = c0 as u32;
    }
    for k in 0..8 {
        let o = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
        let c = [ic[0] + o[0] as u32, ic[1] + o[1] as u32, ic[2] + o[2] as u32];
        let h = if dense {
            c[0].wrapping_add(c[1].wrapping_mul(r1)).wrapping_add(c[2].wrapping_mul(r1).wrapping_mul(r1))
        } else {
            c[0] ^ c[1].wrapping_mul(2654435761) ^ c[2].wrapping_mul(805459861)
        };
        idx[k] = (level << cfg.grid_log2) + (h as usize & (size - 1));
        let mut wt = 1.0;
        for a in 0..3 {
            wt *= if o[a] == 1 { f[a] } else { 1.0 - f[a] };
        }
        w[k] = wt;
    }
    (idx, w)
}

fn h(x: f64) -> f64 {
    f16::from_f64(x).to_f64()
}

/// CPU reference of one row: forward with the kernels' fp16 storage points.
pub struct RowTrace {
    pub x: [f64; N_IN],
    pub h: [[f64; N_HID]; 3],
    pub out: [f64; N_OUT],
}

pub fn encode(cfg: &Config, grid_h: &[[f32; 2]], packed: [u32; 4], round: bool) -> [f64; N_IN] {
    let r = |v: f64| if round { h(v) } else { v };
    let p = [f32::from_bits(packed[0]), f32::from_bits(packed[1]), f32::from_bits(packed[2])];
    let b = packed[3].to_le_bytes();
    let n = oct_decode([b[0], b[1]]);
    let d = oct_decode([b[2], b[3]]);
    let mut x = [0.0; N_IN];
    for l in 0..N_LEVELS {
        let (idx, w) = corners(cfg, p, l);
        let mut f = [0.0f32; 2];
        for c in 0..8 {
            f[0] += w[c] * grid_h[idx[c]][0];
            f[1] += w[c] * grid_h[idx[c]][1];
        }
        x[2 * l] = r(f[0] as f64);
        x[2 * l + 1] = r(f[1] as f64);
    }
    let sd = sh4(d);
    let sn = sh4(n);
    for i in 0..16 {
        x[16 + i] = r(sd[i] as f64);
        x[32 + i] = r(sn[i] as f64);
    }
    x
}

pub fn forward(w: &[f64], x: [f64; N_IN], round: bool) -> RowTrace {
    let r = |v: f64| if round { h(v) } else { v };
    let mut t = RowTrace { x, h: [[0.0; N_HID]; 3], out: [0.0; N_OUT] };
    let mut prev: Vec<f64> = x.to_vec();
    for l in 0..4 {
        let (fi, fo) = DIMS[l];
        let mut y = vec![0.0; fo];
        for o in 0..fo {
            let mut acc = 0.0;
            for i in 0..fi {
                acc += prev[i] * w[W_OFF[l] + i * fo + o];
            }
            y[o] = if l < 3 { r(acc.max(0.0)) } else { acc };
        }
        if l < 3 {
            t.h[l].copy_from_slice(&y);
        } else {
            t.out.copy_from_slice(&y);
        }
        prev = y;
    }
    t
}

pub fn row_loss(out: &[f64; N_OUT], target: V3) -> f64 {
    (0..3).map(|c| (out[c] - target[c] as f64).powi(2) / (out[c] * out[c] + 0.01) / 3.0).sum()
}

/// Gradients of sum of row losses w.r.t. weights and grid features
/// (accumulated into dw / dgrid), mirroring the kernel's backward.
pub fn backward(cfg: &Config, w: &[f64], packed: [u32; 4], t: &RowTrace, target: V3, round: bool, dw: &mut [f64], dgrid: &mut [[f64; 2]]) {
    let r = |v: f64| if round { h(v) } else { v };
    let mut delta: Vec<f64> = vec![0.0; N_OUT];
    for c in 0..3 {
        let p = t.out[c];
        let den = p * p + 0.01;
        delta[c] = r((2.0 * (p - target[c] as f64) / den / 3.0).clamp(-16384.0, 16384.0));
    }
    for l in (0..4).rev() {
        let (fi, fo) = DIMS[l];
        let input: &[f64] = if l == 0 { &t.x } else { &t.h[l - 1] };
        for i in 0..fi {
            for o in 0..fo {
                dw[W_OFF[l] + i * fo + o] += input[i] * delta[o];
            }
        }
        let mut nd = vec![0.0; fi];
        for (i, ndi) in nd.iter_mut().enumerate() {
            let mut acc = 0.0;
            for o in 0..fo {
                acc += delta[o] * w[W_OFF[l] + i * fo + o];
            }
            *ndi = if l == 0 { acc } else if input[i] > 0.0 { r(acc) } else { 0.0 };
        }
        if l == 0 {
            let p = [f32::from_bits(packed[0]), f32::from_bits(packed[1]), f32::from_bits(packed[2])];
            for lv in 0..N_LEVELS {
                let (idx, wt) = corners(cfg, p, lv);
                for c in 0..8 {
                    dgrid[idx[c]][0] += wt[c] as f64 * nd[2 * lv];
                    dgrid[idx[c]][1] += wt[c] as f64 * nd[2 * lv + 1];
                }
            }
        }
        delta = nd;
    }
}
