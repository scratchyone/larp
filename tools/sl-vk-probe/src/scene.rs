//! Deterministic camera path, jitter and matrices shared by both APIs (CPU
//! f64 math, uploaded as f32: identical bits for D3D12 and Vulkan).

pub type M4 = [[f64; 4]; 4];

pub fn mul(a: &M4, b: &M4) -> M4 {
    let mut r = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            r[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

pub fn transpose(a: &M4) -> M4 {
    let mut r = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            r[i][j] = a[j][i];
        }
    }
    r
}

pub fn inverse(m: &M4) -> M4 {
    let mut a = *m;
    let mut inv = [[0.0; 4]; 4];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for c in 0..4 {
        let p = (c..4).max_by(|&x, &y| a[x][c].abs().partial_cmp(&a[y][c].abs()).unwrap()).unwrap();
        a.swap(c, p);
        inv.swap(c, p);
        let d = a[c][c];
        for j in 0..4 {
            a[c][j] /= d;
            inv[c][j] /= d;
        }
        for r in 0..4 {
            if r != c {
                let f = a[r][c];
                for j in 0..4 {
                    a[r][j] -= f * a[c][j];
                    inv[r][j] -= f * inv[c][j];
                }
            }
        }
    }
    inv
}

pub fn f32m(m: &M4) -> [[f32; 4]; 4] {
    m.map(|r| r.map(|v| v as f32))
}

fn halton(mut i: u32, b: u32) -> f64 {
    let mut f = 1.0;
    let mut r = 0.0;
    while i > 0 {
        f /= b as f64;
        r += f * (i % b) as f64;
        i /= b;
    }
    r
}

pub const NEAR: f64 = 0.1;
pub const FOV_Y: f64 = 1.0; // radians

pub struct Frame {
    pub pos: [f64; 3],
    pub view: M4,
    pub proj: M4,
    pub view_proj: M4,
    pub inv_view_proj: M4,
    pub prev_view_proj: M4,
    pub jitter: [f64; 2],
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub fwd: [f64; 3],
}

fn camera(t: f64) -> ([f64; 3], f64) {
    // forward along +z with a gentle sway and yaw: like walking/driving
    let pos = [2.0 * (t * 0.6).sin(), 1.7 + 0.05 * (t * 3.0).sin(), -10.0 + 2.5 * t];
    let yaw = 0.25 * (t * 0.4).sin();
    (pos, yaw)
}

fn view_of(pos: [f64; 3], yaw: f64) -> (M4, [f64; 3], [f64; 3], [f64; 3]) {
    let (s, c) = yaw.sin_cos();
    let right = [c, 0.0, -s];
    let up = [0.0, 1.0, 0.0];
    let fwd = [s, 0.0, c];
    let d = |v: [f64; 3]| -(v[0] * pos[0] + v[1] * pos[1] + v[2] * pos[2]);
    let view = [
        [right[0], right[1], right[2], d(right)],
        [up[0], up[1], up[2], d(up)],
        [fwd[0], fwd[1], fwd[2], d(fwd)],
        [0.0, 0.0, 0.0, 1.0],
    ];
    (view, right, up, fwd)
}

/// Reverse-Z infinite projection, column vectors, view z forward: depth = near / z.
pub fn proj(aspect: f64) -> M4 {
    let f = 1.0 / (FOV_Y * 0.5).tan();
    [[f / aspect, 0.0, 0.0, 0.0], [0.0, f, 0.0, 0.0], [0.0, 0.0, 0.0, NEAR], [0.0, 0.0, 1.0, 0.0]]
}

/// Frame `i` at `fps` of the camera path, for a `w`x`h` render.
pub fn frame(i: u32, fps: f64, w: u32, h: u32) -> Frame {
    let t = i as f64 / fps;
    let tp = (i.max(1) - 1) as f64 / fps;
    let (pos, yaw) = camera(t);
    let (ppos, pyaw) = camera(tp);
    let (view, right, up, fwd) = view_of(pos, yaw);
    let (pview, _, _, _) = view_of(ppos, pyaw);
    let p = proj(w as f64 / h as f64);
    let vp = mul(&p, &view);
    let pvp = mul(&p, &pview);
    let phase = i % 32 + 1;
    let jitter = [halton(phase, 2) - 0.5, halton(phase, 3) - 0.5];
    Frame { pos, view, proj: p, view_proj: vp, inv_view_proj: inverse(&vp), prev_view_proj: pvp, jitter, right, up, fwd }
}

/// The generator's push constants (gen.hlsl `Params`), row-major (-Zpr).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GenParams {
    pub inv_view_proj: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],
    pub jitter: [f32; 4],
    pub frame: [u32; 4],
}

pub fn gen_params(f: &Frame, i: u32, render: [u32; 2], tex_h: u32) -> GenParams {
    GenParams {
        inv_view_proj: f32m(&f.inv_view_proj),
        view_proj: f32m(&f.view_proj),
        prev_view_proj: f32m(&f.prev_view_proj),
        cam_pos: [f.pos[0] as f32, f.pos[1] as f32, f.pos[2] as f32, 0.0],
        jitter: [f.jitter[0] as f32, f.jitter[1] as f32, render[0] as f32, render[1] as f32],
        frame: [i, tex_h, render[1], 0],
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EncodeParams {
    pub size: [u32; 4],
    pub nits: [f32; 4],
}

/// Streamline constants (row-major, row vectors: SL's convention), no jitter.
pub fn sl_constants(f: &Frame, render: [u32; 2], reset: bool) -> crate::sl_abi::Constants {
    use crate::sl_abi as abi;
    let t = |m: &M4| f32m(&transpose(m));
    let clip_to_prev = mul(&f.prev_view_proj, &f.inv_view_proj);
    let f3 = |v: [f64; 3]| [v[0] as f32, v[1] as f32, v[2] as f32];
    abi::Constants {
        base: abi::BaseStructure::new(abi::CONSTANTS, 2),
        camera_view_to_clip: t(&f.proj),
        clip_to_camera_view: t(&inverse(&f.proj)),
        clip_to_lens_clip: t(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
        clip_to_prev_clip: t(&clip_to_prev),
        prev_clip_to_clip: t(&inverse(&clip_to_prev)),
        jitter_offset: [f.jitter[0] as f32, f.jitter[1] as f32],
        mvec_scale: [1.0 / render[0] as f32, 1.0 / render[1] as f32],
        camera_pinhole_offset: [0.0, 0.0],
        camera_pos: f3(f.pos),
        camera_up: f3(f.up),
        camera_right: f3(f.right),
        camera_fwd: f3(f.fwd),
        camera_near: NEAR as f32,
        camera_far: 100000.0,
        camera_fov: FOV_Y as f32,
        camera_aspect_ratio: render[0] as f32 / render[1] as f32,
        motion_vectors_invalid_value: abi::INVALID_FLOAT,
        depth_inverted: abi::TRUE,
        camera_motion_included: abi::TRUE,
        motion_vectors_3d: abi::FALSE,
        reset: abi::boolean(reset),
        orthographic_projection: abi::FALSE,
        motion_vectors_dilated: abi::FALSE,
        motion_vectors_jittered: abi::FALSE,
        min_relative_linear_depth_object_separation: 40.0,
    }
}
