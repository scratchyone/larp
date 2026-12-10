//! Synthetic dynamic-lighting scene with analytic ground-truth radiance:
//! a city block (ground plane plus box buildings) lit by a moving sun, a sky
//! term and street lamps that switch on at dusk, with hard shadows from the
//! boxes, a spatially varying albedo and a glossy sun highlight (so radiance
//! depends on position, normal and view direction).

pub type V3 = [f32; 3];

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn mul(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn norm(a: V3) -> V3 {
    mul(a, 1.0 / dot(a, a).sqrt())
}

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03)
    }
    pub fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
    pub fn f(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }
    pub fn normal(&mut self) -> f32 {
        let u = self.f().max(1e-7);
        let v = self.f();
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}

#[derive(Clone, Copy)]
pub struct BoxObj {
    pub lo: V3,
    pub hi: V3,
}

pub const HALF: f32 = 40.0;

pub struct Scene {
    pub boxes: Vec<BoxObj>,
    pub aabb_min: V3,
    pub aabb_max: V3,
}

pub struct Lamp {
    pub pos: V3,
    pub col: V3,
}

pub struct Lighting {
    pub sun_dir: V3, // towards the sun
    pub sun_col: V3,
    pub sky_col: V3,
    pub lamps: Vec<Lamp>,
}

/// One surface sample: position, normal, direction towards the viewer.
#[derive(Clone, Copy)]
pub struct Sample {
    pub p: V3,
    pub n: V3,
    pub d: V3,
}

impl Scene {
    pub fn city() -> Scene {
        let mut boxes = Vec::new();
        let spec = [
            (-22.0, -18.0, 10.0, 9.0, 14.0),
            (-6.0, -20.0, 8.0, 12.0, 22.0),
            (14.0, -16.0, 12.0, 8.0, 9.0),
            (-20.0, 6.0, 9.0, 12.0, 18.0),
            (4.0, 8.0, 7.0, 7.0, 6.0),
            (20.0, 12.0, 10.0, 14.0, 26.0),
            (-4.0, 26.0, 16.0, 6.0, 12.0),
        ];
        for (x, z, sx, sz, h) in spec {
            boxes.push(BoxObj { lo: [x, 0.0, z], hi: [x + sx, h, z + sz] });
        }
        Scene { boxes, aabb_min: [-HALF, -0.5, -HALF], aabb_max: [HALF, 30.0, HALF] }
    }

    pub fn lighting(&self, time: f32, dusk: bool) -> Lighting {
        // time in [0,1): sun azimuth sweep; dusk lowers and reddens the sun and
        // switches the street lamps on.
        let az = time * std::f32::consts::TAU;
        let (elev, sun_col, sky_col) =
            if dusk { (0.12f32, [2.2, 0.9, 0.35], [0.05, 0.06, 0.12]) } else { (0.85f32, [4.0, 3.7, 3.2], [0.35, 0.45, 0.7]) };
        let sun_dir = norm([az.cos() * elev.cos(), elev.sin(), az.sin() * elev.cos()]);
        let mut lamps = Vec::new();
        if dusk {
            for (i, (x, z)) in [(-10.0, -4.0), (8.0, -6.0), (-12.0, 18.0), (12.0, 2.0), (0.0, -28.0), (28.0, -2.0)].iter().enumerate() {
                let warm = if i % 2 == 0 { [60.0, 38.0, 14.0] } else { [30.0, 36.0, 55.0] };
                lamps.push(Lamp { pos: [*x, 5.0, *z], col: warm });
            }
        }
        Lighting { sun_dir, sun_col, sky_col, lamps }
    }

    fn hit_box(o: V3, d: V3, b: &BoxObj, tmax: f32) -> Option<(f32, V3)> {
        let mut t0 = 0.0f32;
        let mut t1 = tmax;
        let mut n = [0.0; 3];
        for a in 0..3 {
            let inv = 1.0 / d[a];
            let mut ta = (b.lo[a] - o[a]) * inv;
            let mut tb = (b.hi[a] - o[a]) * inv;
            let mut s = -1.0;
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
                s = 1.0;
            }
            if ta > t0 {
                t0 = ta;
                n = [0.0; 3];
                n[a] = s;
            }
            t1 = t1.min(tb);
            if t0 > t1 {
                return None;
            }
        }
        if t0 <= 1e-4 { None } else { Some((t0, n)) }
    }

    pub fn occluded(&self, o: V3, d: V3, tmax: f32) -> bool {
        self.boxes.iter().any(|b| Self::hit_box(o, d, b, tmax).is_some())
    }

    /// First hit of a ray (ground plane or a box), as (position, normal).
    pub fn trace(&self, o: V3, d: V3) -> Option<(V3, V3)> {
        let mut best = f32::INFINITY;
        let mut hit = None;
        if d[1] < 0.0 {
            let t = -o[1] / d[1];
            let p = add(o, mul(d, t));
            if p[0].abs() <= HALF && p[2].abs() <= HALF {
                best = t;
                hit = Some((p, [0.0, 1.0, 0.0]));
            }
        }
        for b in &self.boxes {
            if let Some((t, n)) = Self::hit_box(o, d, b, best) {
                if t < best {
                    best = t;
                    hit = Some((add(o, mul(d, t)), n));
                }
            }
        }
        hit
    }

    pub fn albedo(&self, p: V3, n: V3) -> V3 {
        if n[1] > 0.5 && p[1] < 0.01 {
            // street: asphalt with lane stripes and sidewalk tiles
            let stripe = ((p[0] * 0.5).floor() as i32 + (p[2] * 0.5).floor() as i32) & 1;
            let lane = (p[2].rem_euclid(8.0) < 0.3) as i32;
            let g = 0.12 + 0.06 * stripe as f32 + 0.6 * lane as f32;
            [g, g, g * 0.95]
        } else {
            // facades: window grid
            let u = if n[0].abs() > 0.5 { p[2] } else { p[0] };
            let win = (u.rem_euclid(2.0) < 1.2) && (p[1].rem_euclid(3.0) > 1.0);
            if win { [0.08, 0.1, 0.14] } else { [0.55, 0.42, 0.33] }
        }
    }

    /// Outgoing radiance at a surface point towards direction `s.d`.
    pub fn radiance(&self, s: &Sample, l: &Lighting) -> V3 {
        let p = add(s.p, mul(s.n, 1e-3));
        let a = self.albedo(s.p, s.n);
        let mut e = mul(l.sky_col, 0.6 + 0.4 * s.n[1]);
        let mut spec = [0.0; 3];
        let ndl = dot(s.n, l.sun_dir);
        if ndl > 0.0 && !self.occluded(p, l.sun_dir, 1e9) {
            e = add(e, mul(l.sun_col, ndl));
            let r = sub(mul(s.n, 2.0 * dot(s.n, s.d)), s.d);
            let ks = if a[2] > a[0] { 0.6 } else { 0.08 };
            spec = mul(l.sun_col, ks * dot(r, l.sun_dir).max(0.0).powi(32));
        }
        for lamp in &l.lamps {
            let to = sub(lamp.pos, p);
            let d2 = dot(to, to);
            let dir = mul(to, 1.0 / d2.sqrt());
            let c = dot(s.n, dir);
            if c > 0.0 && !self.occluded(p, dir, d2.sqrt()) {
                e = add(e, mul(lamp.col, c / d2));
            }
        }
        let inv_pi = std::f32::consts::FRAC_1_PI;
        [a[0] * e[0] * inv_pi + spec[0], a[1] * e[1] * inv_pi + spec[1], a[2] * e[2] * inv_pi + spec[2]]
    }

    fn hemisphere(n: V3, rng: &mut Rng) -> V3 {
        loop {
            let v = [rng.f() * 2.0 - 1.0, rng.f() * 2.0 - 1.0, rng.f() * 2.0 - 1.0];
            let l2 = dot(v, v);
            if l2 > 1e-4 && l2 <= 1.0 {
                let v = mul(v, 1.0 / l2.sqrt());
                return if dot(v, n) < 0.0 { mul(v, -1.0) } else { v };
            }
        }
    }

    /// Path-vertex-like training/eval samples: random rays from random
    /// viewpoints above the street, first hit, direction back to the origin.
    pub fn random_samples(&self, n: usize, rng: &mut Rng) -> Vec<Sample> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let o = [(rng.f() * 2.0 - 1.0) * 36.0, 0.5 + rng.f() * 25.0, (rng.f() * 2.0 - 1.0) * 36.0];
            let d = Self::hemisphere([0.0, -1.0, 0.0], rng);
            let d = if rng.f() < 0.4 { norm([d[0], d[1] * 0.2, d[2]]) } else { d };
            if self.boxes.iter().any(|b| (0..3).all(|a| o[a] > b.lo[a] && o[a] < b.hi[a])) {
                continue;
            }
            if let Some((p, nn)) = self.trace(o, d) {
                out.push(Sample { p, n: nn, d: mul(d, -1.0) });
            }
        }
        out
    }

    /// Primary hits of a pinhole camera, row-major. Missed pixels reuse the
    /// last hit so every pixel issues a query (worst case for the cache).
    pub fn camera(&self, w: usize, h: usize) -> Vec<Sample> {
        let eye = [-30.0, 14.0, -34.0];
        let fwd = norm(sub([4.0, 2.0, 4.0], eye));
        let right = norm([fwd[2], 0.0, -fwd[0]]);
        let up = [
            right[1] * fwd[2] - right[2] * fwd[1],
            right[2] * fwd[0] - right[0] * fwd[2],
            right[0] * fwd[1] - right[1] * fwd[0],
        ];
        let up = if up[1] < 0.0 { mul(up, -1.0) } else { up };
        let tan = (0.5f32 * 70f32.to_radians()).tan();
        let aspect = w as f32 / h as f32;
        let mut out = Vec::with_capacity(w * h);
        let mut last = Sample { p: [0.0; 3], n: [0.0, 1.0, 0.0], d: [0.0, 1.0, 0.0] };
        for y in 0..h {
            for x in 0..w {
                let u = ((x as f32 + 0.5) / w as f32 * 2.0 - 1.0) * tan * aspect;
                let v = (1.0 - (y as f32 + 0.5) / h as f32 * 2.0) * tan;
                let d = norm(add(fwd, add(mul(right, u), mul(up, v))));
                if let Some((p, n)) = self.trace(eye, d) {
                    last = Sample { p, n, d: mul(d, -1.0) };
                    out.push(last);
                } else {
                    out.push(Sample { p: last.p, n: last.n, d: [0.0, 0.0, 0.0] });
                }
            }
        }
        out
    }
}
