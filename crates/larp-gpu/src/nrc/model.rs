//! The cache on the CPU: the same hash grid, network, loss and optimizer as
//! the shaders, with the same precisions (half weights, grid features and
//! activations; float sums; float master weights and Adam moments; the
//! network's gradients summed per group of [`TRAIN_GROUP`] samples and then
//! over groups; the grid's summed as 64-bit fixed point). The tests train it
//! to show the method converges, and it makes the first weights the card
//! starts from.

use super::layout::*;

/// `x` rounded to the nearest half-precision value (ties to even), as a
/// float: what a `float16_t` store of `x` keeps.
pub fn f16_round(x: f32) -> f32 {
    half_to_f32(f32_to_half(x))
}

/// The bits of the half nearest `x` (ties to even; overflow to infinity).
pub fn f32_to_half(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Subnormal half (or zero): shift the full significand into place.
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rest = m & ((1u32 << shift) - 1);
        let mut out = m >> shift;
        if rest > half || (rest == half && out & 1 == 1) {
            out += 1;
        }
        return sign | out as u16;
    }
    let rest = mant & 0x1fff;
    let mut out = ((e as u32) << 10) | (mant >> 13);
    if rest > 0x1000 || (rest == 0x1000 && out & 1 == 1) {
        out += 1;
    }
    sign | out as u16
}

/// The value of half bits `h`.
pub fn half_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = match exp {
        0 if mant == 0 => sign,
        0 => {
            let mut e = 127 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (mant << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (mant << 13),
    };
    f32::from_bits(bits)
}

/// A small deterministic generator (PCG32) for the first weights and the
/// tests' samples.
#[derive(Clone, Debug)]
pub struct Pcg(u64);

impl Pcg {
    pub fn new(seed: u64) -> Pcg {
        let mut p = Pcg(seed.wrapping_add(0x853c_49e6_748f_ea9b));
        p.next_u32();
        p
    }

    pub fn next_u32(&mut self) -> u32 {
        let old = self.0;
        self.0 = old
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        xorshifted.rotate_right((old >> 59) as u32)
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    /// Uniform in [lo, hi).
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    /// Uniform on the unit sphere.
    pub fn direction(&mut self) -> [f32; 3] {
        let z = self.range(-1.0, 1.0);
        let phi = self.range(0.0, std::f32::consts::TAU);
        let r = (1.0 - z * z).max(0.0).sqrt();
        [r * phi.cos(), r * phi.sin(), z]
    }
}

/// The grid entry of integer cell `c` on a level (the instant-NGP spatial
/// hash: the first coordinate times 1, the others times two large primes).
#[inline]
pub fn hash(c: [i32; 3]) -> usize {
    let h = (c[0] as u32)
        ^ (c[1] as u32).wrapping_mul(2_654_435_761)
        ^ (c[2] as u32).wrapping_mul(805_459_861);
    (h & (TABLE as u32 - 1)) as usize
}

/// Edge of a cell on `level`.
#[inline]
pub fn cell(level: usize) -> f32 {
    COARSEST / (1u32 << level) as f32
}

/// Real spherical harmonics of degree 4 (16 coefficients) of unit `d`, as
/// tiny-cuda-nn evaluates them.
pub fn sh4(d: [f32; 3]) -> [f32; SH] {
    let [x, y, z] = d;
    let (xx, yy, zz) = (x * x, y * y, z * z);
    [
        0.282_094_8,
        -0.488_602_5 * y,
        0.488_602_5 * z,
        -0.488_602_5 * x,
        1.092_548_4 * x * y,
        -1.092_548_4 * y * z,
        0.946_174_7 * zz - 0.315_391_57,
        -1.092_548_4 * x * z,
        0.546_274_2 * (xx - yy),
        0.590_043_6 * y * (-3.0 * xx + yy),
        2.890_611_4 * x * y * z,
        0.457_045_8 * y * (1.0 - 5.0 * zz),
        0.373_176_33 * z * (5.0 * zz - 3.0),
        0.457_045_8 * x * (1.0 - 5.0 * zz),
        1.445_305_7 * z * (xx - yy),
        0.590_043_6 * x * (-xx + 3.0 * yy),
    ]
}

/// One training sample: where, which way, and the radiance to learn.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sample {
    pub pos: [f32; 3],
    pub dir: [f32; 3],
    pub target: [f32; 3],
}

/// A point's network input and the grid entries it read (for the backward
/// pass): per level, eight corners' entries and trilinear weights.
#[derive(Clone, Debug)]
pub struct Encoded {
    pub input: [f32; INPUT],
    pub corners: [[(usize, f32); 8]; LEVELS],
}

/// A point's activations (after the ReLU, as halves) and output.
#[derive(Clone, Debug)]
pub struct Forward {
    pub hidden: [[f32; HIDDEN]; 3],
    pub out: [f32; 3],
}

/// The cache: half parameters (as the passes read them), float master
/// weights, Adam's moments, and the optimizer's step count.
#[derive(Clone)]
pub struct Cache {
    pub half: Vec<f32>,
    pub master: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: u32,
}

impl Cache {
    /// The first weights: Kaiming-uniform for the ReLU layers, uniform in
    /// +-sqrt(6 / 64) / 8 for the output rows (row 3 zero), and grid features
    /// uniform in +-1e-4 (instant-NGP's start).
    pub fn new(seed: u64) -> Cache {
        let mut rng = Pcg::new(seed);
        let mut master = vec![0.0f32; PARAMS];
        for (l, &(rows, cols)) in LAYERS.iter().enumerate() {
            let bound = if l < 3 {
                (6.0 / cols as f32).sqrt()
            } else {
                (6.0 / cols as f32).sqrt() / 8.0
            };
            for r in 0..rows {
                for c in 0..cols {
                    let w = if l == 3 && r >= 3 {
                        0.0
                    } else {
                        rng.range(-bound, bound)
                    };
                    master[LAYER_AT[l] + r * cols + c] = w;
                }
            }
        }
        for w in &mut master[GRID_AT..] {
            *w = rng.range(-1e-4, 1e-4);
        }
        let half = master.iter().map(|&w| f16_round(w)).collect();
        Cache {
            half,
            master,
            m: vec![0.0; PARAMS],
            v: vec![0.0; PARAMS],
            step: 0,
        }
    }

    /// The network input of point `pos` looking along `dir`, rounded to
    /// halves as the passes store it.
    pub fn encode(&self, pos: [f32; 3], dir: [f32; 3]) -> Encoded {
        let mut input = [0.0f32; INPUT];
        let mut corners = [[(0usize, 0.0f32); 8]; LEVELS];
        for level in 0..LEVELS {
            let size = cell(level);
            let s = [pos[0] / size, pos[1] / size, pos[2] / size];
            let c0 = [s[0].floor(), s[1].floor(), s[2].floor()];
            let f = [s[0] - c0[0], s[1] - c0[1], s[2] - c0[2]];
            let base = [c0[0] as i32, c0[1] as i32, c0[2] as i32];
            let mut feat = [0.0f32; FEATURES];
            for corner in 0..8 {
                let bit = |a: usize| (corner >> a) & 1;
                let w = (if bit(0) == 1 { f[0] } else { 1.0 - f[0] })
                    * (if bit(1) == 1 { f[1] } else { 1.0 - f[1] })
                    * (if bit(2) == 1 { f[2] } else { 1.0 - f[2] });
                let e = hash([
                    base[0] + bit(0) as i32,
                    base[1] + bit(1) as i32,
                    base[2] + bit(2) as i32,
                ]);
                let at = GRID_AT + (level * TABLE + e) * FEATURES;
                for (k, v) in feat.iter_mut().enumerate() {
                    *v += w * self.half[at + k];
                }
                corners[level][corner] = (e, w);
            }
            for k in 0..FEATURES {
                input[level * FEATURES + k] = f16_round(feat[k]);
            }
        }
        for (i, v) in sh4(dir).into_iter().enumerate() {
            input[LEVELS * FEATURES + i] = f16_round(v);
        }
        Encoded { input, corners }
    }

    /// The network on `input`: float sums of half weights times half
    /// inputs, each hidden layer's ReLU stored as a half.
    pub fn forward(&self, input: &[f32; INPUT]) -> Forward {
        let mut hidden = [[0.0f32; HIDDEN]; 3];
        let mut out = [0.0f32; 3];
        for l in 0..4 {
            let (rows, cols) = LAYERS[l];
            let x: &[f32] = if l == 0 { input } else { &hidden[l - 1] };
            let w = &self.half[LAYER_AT[l]..LAYER_AT[l] + rows * cols];
            let mut y = [0.0f32; HIDDEN];
            for (r, yr) in y.iter_mut().enumerate().take(rows) {
                let row = &w[r * cols..(r + 1) * cols];
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += row[c] * x[c];
                }
                *yr = acc;
            }
            if l < 3 {
                for r in 0..HIDDEN {
                    hidden[l][r] = f16_round(y[r].max(0.0));
                }
            } else {
                out.copy_from_slice(&y[..3]);
            }
        }
        Forward { hidden, out }
    }

    /// What the query pass answers for a point: the output, not below zero.
    pub fn query(&self, pos: [f32; 3], dir: [f32; 3]) -> [f32; 3] {
        let f = self.forward(&self.encode(pos, dir).input);
        f.out.map(|v| v.max(0.0))
    }

    /// One optimizer step on `samples` (a multiple of [`TRAIN_GROUP`]):
    /// the training pass's gradients, then the optimizer pass. Returns the
    /// batch's mean relative L2 loss before the step.
    pub fn train_step(&mut self, samples: &[Sample], adam: &Adam) -> f32 {
        let (loss, grad_mlp, grid) = self.gradients(samples);
        self.apply(&grad_mlp, &grid, adam);
        loss
    }

    /// The training pass on `samples` (a multiple of [`TRAIN_GROUP`]): the
    /// batch's mean relative L2 loss, the network's gradient and the grid's
    /// fixed-point gradient sums.
    pub fn gradients(&self, samples: &[Sample]) -> (f32, Vec<f32>, Vec<i64>) {
        assert!(!samples.is_empty() && samples.len().is_multiple_of(TRAIN_GROUP));
        let groups = samples.len() / TRAIN_GROUP;
        let scale = 1.0 / samples.len() as f32;
        let mut grad_mlp = vec![0.0f32; MLP_PARAMS];
        let mut grid = vec![0i64; GRID_PARAMS];
        let mut partial = vec![0.0f32; MLP_PARAMS];
        let mut loss = 0.0f64;
        let mut enc = Vec::with_capacity(TRAIN_GROUP);
        let mut fwd = Vec::with_capacity(TRAIN_GROUP);
        let mut delta = vec![[0.0f32; HIDDEN]; TRAIN_GROUP];
        for g in 0..groups {
            enc.clear();
            fwd.clear();
            for (s, sample) in samples[g * TRAIN_GROUP..(g + 1) * TRAIN_GROUP]
                .iter()
                .enumerate()
            {
                let e = self.encode(sample.pos, sample.dir);
                let f = self.forward(&e.input);
                delta[s] = [0.0; HIDDEN];
                for c in 0..3 {
                    let (y, t) = (f.out[c], sample.target[c]);
                    let d = y * y + LOSS_EPSILON;
                    loss += f64::from((y - t) * (y - t) / d);
                    delta[s][c] = 2.0 * (y - t) / d * scale;
                }
                enc.push(e);
                fwd.push(f);
            }
            partial.iter_mut().for_each(|p| *p = 0.0);
            for l in (0..4).rev() {
                let (rows, cols) = LAYERS[l];
                let w = &self.half[LAYER_AT[l]..LAYER_AT[l] + rows * cols];
                // The layer's weight gradient, summed over the group's
                // samples in order.
                for r in 0..rows {
                    for c in 0..cols {
                        let mut acc = 0.0f32;
                        for s in 0..TRAIN_GROUP {
                            let x = if l == 0 {
                                enc[s].input[c]
                            } else {
                                fwd[s].hidden[l - 1][c]
                            };
                            acc += delta[s][r] * x;
                        }
                        partial[LAYER_AT[l] + r * cols + c] = acc;
                    }
                }
                // The delta one layer down (through its ReLU), or at the
                // input the grid's gradients.
                for s in 0..TRAIN_GROUP {
                    let mut next = [0.0f32; HIDDEN];
                    for (c, n) in next.iter_mut().enumerate().take(cols) {
                        let mut acc = 0.0f32;
                        for r in 0..rows {
                            acc += w[r * cols + c] * delta[s][r];
                        }
                        *n = acc;
                    }
                    if l > 0 {
                        for c in 0..cols {
                            if fwd[s].hidden[l - 1][c] <= 0.0 {
                                next[c] = 0.0;
                            }
                        }
                        delta[s] = next;
                    } else {
                        for level in 0..LEVELS {
                            for &(e, wt) in &enc[s].corners[level] {
                                for k in 0..FEATURES {
                                    let gk = next[level * FEATURES + k] * wt;
                                    let q = (gk * GRID_GRAD_SCALE as f32).round_ties_even() as i64;
                                    grid[(level * TABLE + e) * FEATURES + k] += q;
                                }
                            }
                        }
                    }
                }
            }
            for (a, p) in grad_mlp.iter_mut().zip(&partial) {
                *a += *p;
            }
        }
        ((loss / samples.len() as f64) as f32, grad_mlp, grid)
    }

    /// The optimizer pass: Adam on every parameter with a gradient or a
    /// moment, then its half copy.
    pub fn apply(&mut self, grad_mlp: &[f32], grid: &[i64], adam: &Adam) {
        self.step += 1;
        let t = self.step as i32;
        let c1 = 1.0 / (1.0 - adam.beta1.powi(t));
        let c2 = 1.0 / (1.0 - adam.beta2.powi(t));
        let inv = (1.0 / GRID_GRAD_SCALE) as f32;
        for p in 0..PARAMS {
            let (g, lr) = if p < MLP_PARAMS {
                (grad_mlp[p], adam.lr_mlp)
            } else {
                (grid[p - GRID_AT] as f32 * inv, adam.lr_grid)
            };
            if g == 0.0 && self.m[p] == 0.0 && self.v[p] == 0.0 {
                continue;
            }
            let m = adam.beta1 * self.m[p] + (1.0 - adam.beta1) * g;
            let v = adam.beta2 * self.v[p] + (1.0 - adam.beta2) * g * g;
            self.m[p] = m;
            self.v[p] = v;
            let w = self.master[p] - lr * (m * c1) / ((v * c2).sqrt() + adam.epsilon);
            self.master[p] = w;
            self.half[p] = f16_round(w);
        }
    }
}
