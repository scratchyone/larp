//! Matched captures of the plane composite: the same synthetic planes and
//! the same present settings drawn by each backend, read back as the bytes
//! the swap chain would show. `present-conform` prints a blake3 per case and
//! writes the raw images, and `present-conform diff` compares two runs.
//!
//! The inputs cover what the composite's arithmetic can see: HDR10 PQ,
//! scRGB and SDR outputs; scRGB fp16 scenes with negatives, values above 1,
//! fp16 subnormals, infinities and NaNs; PQ (R10G10B10A2) scenes; SDR
//! interface planes with every alpha, straight and premultiplied; source
//! rectangles (the half-texel clamp), destination rectangles, linear
//! filtering across a stretch, the legacy-UI pillarbox, the letterbox
//! viewport, exposure, paper white, and the three-overlay path through the
//! fp16 scratch targets.

use anyhow::{Context, Result};
use larp_rhi::*;

use crate::planes::{self, Composer, Frame, Placement, Plane, dxgi, space};

/// A plane's pixel format, as both APIs name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneFormat {
    Rgba16Float,
    Rgb10A2,
    Rgba8,
    Bgra8,
    R16Float,
    R32Float,
}

impl PlaneFormat {
    pub fn rhi(self) -> Format {
        match self {
            PlaneFormat::Rgba16Float => Format::Rgba16Float,
            PlaneFormat::Rgb10A2 => Format::Rgb10A2Unorm,
            PlaneFormat::Rgba8 => Format::Rgba8Unorm,
            PlaneFormat::Bgra8 => Format::Bgra8Unorm,
            PlaneFormat::R16Float => Format::R16Float,
            PlaneFormat::R32Float => Format::R32Float,
        }
    }
    pub fn dxgi(self) -> u32 {
        match self {
            PlaneFormat::Rgba16Float => dxgi::R16G16B16A16_FLOAT,
            PlaneFormat::Rgb10A2 => dxgi::R10G10B10A2_UNORM,
            PlaneFormat::Rgba8 => 28,
            PlaneFormat::Bgra8 => 87,
            PlaneFormat::R16Float => 54,
            PlaneFormat::R32Float => 41,
        }
    }
    pub fn bytes(self) -> u32 {
        match self {
            PlaneFormat::Rgba16Float => 8,
            PlaneFormat::R32Float => 4,
            PlaneFormat::R16Float => 2,
            _ => 4,
        }
    }
}

/// How a plane's texels are made.
#[derive(Clone, Copy, Debug)]
pub enum Fill {
    /// fp16 scene: a smooth HDR ramp (0 to ~60 scRGB, i.e. 4800 nits) with
    /// every 7th texel replaced by a special value (negatives, subnormals,
    /// infinities, NaNs, 65504).
    SceneHalf { seed: u32 },
    /// Hashed bytes: any 10/8-bit pattern.
    Bytes { seed: u32 },
    /// SDR interface: hashed colour, premultiplied by a hashed alpha, with
    /// whole rows of alpha 0 and of alpha 255.
    UiPremul { seed: u32 },
    /// One fp16 channel, the interface replay's `1 - alpha`: 0, 1, every
    /// 1/2048 step next to one, ramps, and some below 0, above 1 and NaN.
    UnderHalf { seed: u32 },
    /// R32 depth: a slanted plane with steps (objects) and noise, in (0, 1).
    Depth { seed: u32 },
    /// fp16 motion vectors in pixels/size: a pan plus a moving block.
    Motion { seed: u32, pan: [f32; 2] },
}

#[derive(Clone, Copy, Debug)]
pub struct PlaneSpec {
    pub format: PlaneFormat,
    pub width: u32,
    pub height: u32,
    pub fill: Fill,
    pub placement: Placement,
    pub color_space: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct Case {
    pub name: &'static str,
    pub size: [u32; 2],
    pub out: PlaneFormat,
    pub output_space: u32,
    pub base: PlaneSpec,
    pub overlays: Vec<PlaneSpec>,
    pub exposure_mul: f32,
    pub paper_white: f32,
    pub center_legacy_ui: bool,
    /// The shown window size for the letterbox (`aspect_viewport_for`).
    pub window: Option<[u32; 2]>,
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

pub(crate) fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7bff;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (man | 0x80_0000) >> (1 - e + 13);
        return sign | m as u16;
    }
    sign | ((e as u16) << 10) | (man >> 13) as u16
}

/// The plane's tightly packed texels.
pub fn texels(p: &PlaneSpec) -> Vec<u8> {
    let (w, h) = (p.width, p.height);
    let mut out = Vec::with_capacity((w * h * p.format.bytes()) as usize);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            match p.fill {
                Fill::SceneHalf { seed } => {
                    const SPECIAL: [u16; 10] =
                        [0x8000, 0x0001, 0x03ff, 0x7c00, 0xfc00, 0x7e00, 0xfe01, 0x7bff, 0xbc00, 0xc500];
                    for c in 0..4u32 {
                        let r = hash((i * 4 + c).wrapping_add(seed.wrapping_mul(7919)));
                        let h16 = if c == 3 {
                            f32_to_f16(1.0)
                        } else if r.is_multiple_of(7) {
                            SPECIAL[(r / 7 % SPECIAL.len() as u32) as usize]
                        } else {
                            let t = (x as f32 + 0.5) / w as f32 * 0.6 + (y as f32 + 0.5) / h as f32 * 0.4;
                            let v = t * t * t * 60.0 * (0.8 + 0.4 * ((r >> 8) & 0xff) as f32 / 255.0);
                            f32_to_f16(v)
                        };
                        out.extend(h16.to_le_bytes());
                    }
                }
                Fill::Bytes { seed } => out.extend(hash(i.wrapping_add(seed.wrapping_mul(104_729))).to_le_bytes()),
                Fill::Depth { seed } => {
                    let r = hash(i.wrapping_add(seed.wrapping_mul(49_979_687)));
                    let block = (x / 16 + y / 12) % 3 == 0;
                    let v = 0.2 + 0.6 * (y as f32 / h as f32) - if block { 0.15 } else { 0.0 } + (r & 0xff) as f32 / 65536.0;
                    out.extend(v.to_le_bytes());
                }
                Fill::Motion { seed, pan } => {
                    let r = hash(i.wrapping_add(seed.wrapping_mul(67_867_967)));
                    let inside = x > w / 3 && x < w / 2 && y > h / 4 && y < h * 3 / 4;
                    let (mx, my) = if inside { (pan[0] * -3.0, pan[1] + 0.02) } else { (pan[0], pan[1]) };
                    let jitter = ((r & 0xff) as f32 - 127.5) / 255.0 * 0.001;
                    for v in [mx + jitter, my - jitter, 0.0, 0.0] {
                        out.extend(f32_to_f16(v).to_le_bytes());
                    }
                }
                Fill::UnderHalf { seed } => {
                    let r = hash(i.wrapping_add(seed.wrapping_mul(32_452_843)));
                    let v = match r % 11 {
                        0 => 0.0,
                        1 => 1.0,
                        2 => 1.0 - ((r >> 8) % 64) as f32 / 2048.0,
                        3 => -0.25,
                        4 => 1.5,
                        5 => f32::NAN,
                        _ => ((r >> 8) & 0xffff) as f32 / 65535.0,
                    };
                    out.extend(f32_to_f16(v).to_le_bytes());
                }
                Fill::UiPremul { seed } => {
                    let r = hash(i.wrapping_add(seed.wrapping_mul(15_485_863)));
                    let a = match y % 5 {
                        0 => 0,
                        1 => 255,
                        _ => r >> 24,
                    };
                    let c = |k: u32| (((r >> (k * 8)) & 0xff) * a / 255) as u8;
                    out.extend([c(0), c(1), c(2), a as u8]);
                }
            }
        }
    }
    out
}

fn scene(format: PlaneFormat, w: u32, h: u32, seed: u32) -> PlaneSpec {
    let fill = if format == PlaneFormat::Rgba16Float { Fill::SceneHalf { seed } } else { Fill::Bytes { seed } };
    PlaneSpec { format, width: w, height: h, fill, placement: Placement::WHOLE, color_space: None }
}

fn ui(format: PlaneFormat, w: u32, h: u32, seed: u32) -> PlaneSpec {
    PlaneSpec { format, width: w, height: h, fill: Fill::UiPremul { seed }, placement: Placement::WHOLE, color_space: None }
}

/// The matched-capture set.
pub fn cases() -> Vec<Case> {
    use PlaneFormat::*;
    let base = |name, out, output_space, b: PlaneSpec, overlays: Vec<PlaneSpec>| Case {
        name,
        size: [160, 90],
        out,
        output_space,
        base: b,
        overlays,
        exposure_mul: 1.0,
        paper_white: 203.0,
        center_legacy_ui: false,
        window: None,
    };
    let mut v = vec![
        base("hdr10_scrgb_scene_ui", Rgb10A2, space::HDR10, scene(Rgba16Float, 160, 90, 1), vec![ui(Rgba8, 160, 90, 2)]),
        base("hdr10_pq_scene_ui", Rgb10A2, space::HDR10, scene(Rgb10A2, 160, 90, 3), vec![ui(Bgra8, 160, 90, 4)]),
        base("hdr10_scene_only", Rgb10A2, space::HDR10, scene(Rgba16Float, 160, 90, 5), vec![]),
        base("scrgb_out_scene_ui", Rgba16Float, space::SCRGB, scene(Rgba16Float, 160, 90, 6), vec![ui(Rgba8, 160, 90, 7)]),
        base("scrgb_out_pq_scene", Rgba16Float, space::SCRGB, scene(Rgb10A2, 160, 90, 8), vec![ui(Rgba8, 160, 90, 9)]),
        base("sdr_out_ui", Rgba8, space::SDR, scene(Rgba8, 160, 90, 10), vec![ui(Rgba8, 160, 90, 11)]),
        base("sdr_out_bgra", Bgra8, space::SDR, scene(Bgra8, 160, 90, 12), vec![ui(Bgra8, 160, 90, 13)]),
        base(
            "hdr10_three_overlays",
            Rgb10A2,
            space::HDR10,
            scene(Rgba16Float, 160, 90, 14),
            vec![ui(Rgba8, 160, 90, 15), ui(Rgba8, 80, 45, 16), ui(Bgra8, 160, 90, 17)],
        ),
        base(
            "scrgb_three_overlays",
            Rgba16Float,
            space::SCRGB,
            scene(Rgba16Float, 160, 90, 18),
            vec![ui(Rgba8, 160, 90, 19), ui(Rgba8, 160, 90, 20), ui(Rgba8, 64, 36, 21)],
        ),
    ];
    // Source and destination rectangles, a stretched (filtered) scene.
    let mut c = base("hdr10_rects_stretch", Rgb10A2, space::HDR10, scene(Rgba16Float, 37, 23, 22), vec![ui(Rgba8, 61, 41, 23)]);
    c.base.placement = Placement { source: Some([3, 2, 34, 21]), dest: None };
    c.overlays[0].placement = Placement { source: Some([5, 4, 50, 33]), dest: Some([0.125, 0.2, 0.875, 0.9]) };
    v.push(c);
    // A legacy 16:9 UI on a 21:9 output.
    let mut c = base("hdr10_legacy_ui_21x9", Rgb10A2, space::HDR10, scene(Rgba16Float, 168, 72, 24), vec![ui(Rgba8, 64, 36, 25)]);
    c.size = [168, 72];
    c.center_legacy_ui = true;
    v.push(c);
    // The 16:10 window letterbox (cleared bars, fractional viewport).
    let mut c = base("hdr10_letterbox_16x10", Rgb10A2, space::HDR10, scene(Rgba16Float, 160, 90, 26), vec![ui(Rgba8, 160, 90, 27)]);
    c.window = Some([1920, 1200]);
    v.push(c);
    // Exposure and paper white.
    let mut c = base("hdr10_exposure_pw80", Rgb10A2, space::HDR10, scene(Rgba16Float, 160, 90, 28), vec![ui(Rgba8, 160, 90, 29)]);
    c.exposure_mul = 2f32.powf(0.75);
    c.paper_white = 80.0;
    v.push(c);
    let mut c = base("sdr_exposure", Rgba8, space::SDR, scene(Rgba8, 160, 90, 30), vec![ui(Rgba8, 160, 90, 31)]);
    c.exposure_mul = 2f32.powf(-1.25);
    v.push(c);
    // Declared colour spaces that differ from the format's default.
    let mut c = base("hdr10_declared_spaces", Rgb10A2, space::HDR10, scene(Rgb10A2, 160, 90, 32), vec![ui(Rgb10A2, 160, 90, 33)]);
    c.base.color_space = Some(space::SDR);
    c.overlays[0].color_space = Some(space::HDR10);
    v.push(c);
    v
}

/// One case's back-buffer bytes, rows tightly packed.
pub struct Capture {
    pub name: &'static str,
    pub bytes: Vec<u8>,
}

pub(crate) fn tex_barrier<'a, D: Device>(t: &'a D::Texture, from: Layout, to: Layout) -> TextureBarrier<'a, D> {
    planes::whole::<D>(t, from, to)
}

pub(crate) fn upload_plane<D: Device>(h: &Harness<D>, p: &PlaneSpec) -> Result<D::Texture> {
    upload_bytes(h, p, &texels(p))
}

/// A texture of `p`'s format and size holding `data` (tightly packed rows).
pub(crate) fn upload_bytes<D: Device>(h: &Harness<D>, p: &PlaneSpec, data: &[u8]) -> Result<D::Texture> {
    let desc = TextureDesc::d2(p.format.rhi(), p.width, p.height, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let t = h.dev.create_texture(&desc, larp_rhi::Placement::Committed)?;
    let row = (p.width * p.format.bytes()) as usize;
    let pitch = aligned_row_pitch(p.format.rhi(), p.width) as usize;
    let mut staged = vec![0u8; pitch * p.height as usize];
    for y in 0..p.height as usize {
        staged[y * pitch..y * pitch + row].copy_from_slice(&data[y * row..(y + 1) * row]);
    }
    let up = h.upload(&staged)?;
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::Undefined, Layout::CopyDest)]);
        l.copy_buffer_to_texture(&up, BufferLayout { offset: 0, row_pitch: pitch as u32, rows: p.height }, &t, TexRegion::whole(&desc, 0, 0));
        l.barriers(&[], &[], &[tex_barrier::<D>(&t, Layout::CopyDest, Layout::ShaderResource)]);
    })?;
    Ok(t)
}

/// The device, a timeline and an upload/readback helper.
pub struct Harness<D: Device> {
    pub dev: D,
    tl: D::Timeline,
    next: std::cell::Cell<u64>,
}

impl<D: Device> Harness<D> {
    pub fn new(dev: D) -> Result<Self> {
        let tl = dev.create_timeline(0)?;
        Ok(Self { dev, tl, next: std::cell::Cell::new(1) })
    }

    pub(crate) fn upload(&self, bytes: &[u8]) -> Result<D::Buffer> {
        let b = self.dev.create_buffer(
            &BufferDesc { size: bytes.len().max(4) as u64, usage: BufferUsage::COPY_SRC, mem: MemKind::Upload },
            larp_rhi::Placement::Committed,
        )?;
        let p = self.dev.mapped(&b).context("upload buffer not mapped")?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
        Ok(b)
    }

    pub(crate) fn run(&self, queue: QueueKind, record: impl FnOnce(&mut D::List)) -> Result<()> {
        let mut l = self.dev.create_list(queue)?;
        l.begin()?;
        record(&mut l);
        l.end()?;
        let v = self.next.get();
        self.next.set(v + 1);
        self.dev.submit(queue, &[&mut l], &[], &[(&self.tl, v)])?;
        anyhow::ensure!(self.dev.wait_timeline(&self.tl, v, 10_000)?, "GPU timeout");
        Ok(())
    }
}

/// Draws `case` with `composer` and reads the back buffer back.
pub fn capture<D: Device>(h: &Harness<D>, composer: &mut Composer<D>, case: &Case) -> Result<Vec<u8>> {
    let out = case.out.rhi();
    let [w, ht] = case.size;
    let desc = TextureDesc::d2(out, w, ht, TextureUsage::RENDER_TARGET | TextureUsage::COPY_SRC);
    let back = h.dev.create_texture(&desc, larp_rhi::Placement::Committed)?;
    let base_tex = upload_plane(h, &case.base)?;
    let overlay_tex = case.overlays.iter().map(|o| upload_plane(h, o)).collect::<Result<Vec<_>>>()?;
    let plane = |spec: &PlaneSpec, t| Plane::<D> {
        texture: t,
        width: spec.width,
        height: spec.height,
        dxgi_format: spec.format.dxgi(),
        placement: spec.placement,
        color_space: spec.color_space,
    };
    let base = plane(&case.base, &base_tex);
    let overlays: Vec<_> = case.overlays.iter().zip(&overlay_tex).map(|(s, t)| plane(s, t)).collect();
    let frame = Frame {
        size: case.size,
        format: out,
        output_space: case.output_space,
        exposure_mul: case.exposure_mul,
        paper_white: case.paper_white,
        center_legacy_ui: case.center_legacy_ui,
        window_viewport: case.window.and_then(|win| planes::aspect_viewport_for(case.size, win)),
    };
    let pitch = aligned_row_pitch(out, w);
    let size = u64::from(pitch) * u64::from(ht);
    let rb = h.dev.create_buffer(
        &BufferDesc { size, usage: BufferUsage::COPY_DST, mem: MemKind::Readback },
        larp_rhi::Placement::Committed,
    )?;
    let mut failed = None;
    h.run(QueueKind::Graphics, |l| {
        // A known starting image under the composite (it loads, not clears).
        l.barriers(&[], &[], &[tex_barrier::<D>(&back, Layout::Undefined, Layout::RenderTarget)]);
        l.begin_render(&RenderDesc {
            colors: &[RenderTarget { view: TextureView::target(&back, 0, 0), load: LoadOp::Clear([0.25, 0.5, 0.75, 1.0]), store: true }],
            depth: None,
            width: w,
            height: ht,
            shading_rate_image: None,
        });
        l.end_render();
        if let Err(e) = composer.record(&h.dev, l, &back, &frame, base, &overlays) {
            failed = Some(e);
        }
        l.barriers(&[], &[], &[tex_barrier::<D>(&back, Layout::RenderTarget, Layout::CopySource)]);
        l.copy_texture_to_buffer(&back, TexRegion::whole(&desc, 0, 0), &rb, BufferLayout { offset: 0, row_pitch: pitch, rows: ht });
    })?;
    if let Some(e) = failed {
        return Err(e);
    }
    let p = h.dev.mapped(&rb).context("readback not mapped")?;
    let row = (w * out.bytes()) as usize;
    let mut bytes = Vec::with_capacity(row * ht as usize);
    for y in 0..ht as usize {
        bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(p.add(y * pitch as usize), row) });
    }
    Ok(bytes)
}

/// Runs every case (or those whose name contains `filter`).
pub fn run_all<D: Device>(dev: D, ps: ShaderCode<'static>, filter: Option<&str>) -> Result<Vec<(&'static str, Result<Vec<u8>>)>> {
    let h = Harness::new(dev)?;
    let mut out = Vec::new();
    for case in cases().into_iter().filter(|c| filter.is_none_or(|f| c.name.contains(f))) {
        // A fresh composer per case, so every case is independent.
        let mut composer = Composer::with_pixel_stage(ps);
        out.push((case.name, capture(&h, &mut composer, &case)));
    }
    out.extend(crate::conform_ui::run_all(&h, filter));
    out.extend(crate::conform_overlay::run_all(&h, filter));
    out.extend(crate::conform_sharpen::run_all(&h, filter));
    out.extend(crate::conform_mvfg::run_all(&h, filter));
    out.extend(crate::conform_rr::run_all(&h, filter));
    Ok(out)
}

/// Per-channel comparison of two captures of one case.
pub struct Diff {
    pub texels: usize,
    pub texels_differing: usize,
    /// Largest difference of one channel, in code values (UNORM) or fp16 ULPs.
    pub max_code_delta: u32,
}

/// Every case's name and output format, both passes.
pub fn outputs() -> Vec<(&'static str, PlaneFormat)> {
    cases()
        .into_iter()
        .map(|c| (c.name, c.out))
        .chain(crate::conform_ui::cases().into_iter().map(|c| (c.name, PlaneFormat::Rgba16Float)))
        .chain(crate::conform_overlay::cases().into_iter().map(|c| (c.name, c.back.format)))
        .chain(crate::conform_sharpen::cases().into_iter().map(|c| (c.name, c.picture.format)))
        .chain(crate::conform_mvfg::cases().into_iter().map(|c| (c.name, c.format)))
        .chain(crate::conform_rr::cases().into_iter().map(|c| (c.name, PlaneFormat::Rgba16Float)))
        .collect()
}

/// Compares two captures of an output format.
pub fn diff(format: PlaneFormat, a: &[u8], b: &[u8]) -> Diff {
    let bpt = format.bytes() as usize;
    let n = a.len().min(b.len()) / bpt;
    let mut d = Diff { texels: n, texels_differing: 0, max_code_delta: 0 };
    for i in 0..n {
        let (x, y) = (&a[i * bpt..(i + 1) * bpt], &b[i * bpt..(i + 1) * bpt]);
        if x == y {
            continue;
        }
        d.texels_differing += 1;
        let channels: Vec<(u32, u32)> = match format {
            PlaneFormat::Rgba16Float => (0..4)
                .map(|c| {
                    let f = |s: &[u8]| {
                        let h = u16::from_le_bytes([s[c * 2], s[c * 2 + 1]]) as u32;
                        // fp16 bits to a monotonic integer.
                        if h & 0x8000 != 0 { 0x8000 - (h & 0x7fff) } else { 0x8000 + h }
                    };
                    (f(x), f(y))
                })
                .collect(),
            PlaneFormat::Rgb10A2 => {
                let (p, q) = (u32::from_le_bytes(x.try_into().unwrap()), u32::from_le_bytes(y.try_into().unwrap()));
                [0, 10, 20].iter().map(|s| ((p >> s) & 0x3ff, (q >> s) & 0x3ff)).chain([(p >> 30, q >> 30)]).collect()
            }
            _ => (0..4).map(|c| (u32::from(x[c]), u32::from(y[c]))).collect(),
        };
        for (p, q) in channels {
            d.max_code_delta = d.max_code_delta.max(p.abs_diff(q));
        }
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_of_reference_values() {
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16(5.960_464_5e-8), 0x0001);
    }

    #[test]
    fn cases_are_named_uniquely_and_fit_their_constants() {
        let all = cases();
        let mut names: Vec<_> = all.iter().map(|c| c.name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), all.len());
        assert!(all.iter().any(|c| c.overlays.len() == 3));
        assert!(all.iter().all(|c| texels(&c.base).len() == (c.base.width * c.base.height * c.base.format.bytes()) as usize));
    }
}
