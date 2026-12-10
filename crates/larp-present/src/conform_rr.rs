//! Matched captures of RR's guide conversion (`rr_convert`): hashed
//! G-buffer targets (with all-zero "unwritten" rows), several `Kinds`, hit
//! distances full- and half-resolution, with and without a camera. The
//! capture is the four guides' bytes, in order.

use anyhow::{Context, Result};
use larp_rhi::*;

use crate::conform::{Fill, Harness, PlaneFormat, PlaneSpec, tex_barrier, upload_plane};
use crate::planes::Placement;
use crate::rr_convert::{Camera, Convert, HIT_ABS, HIT_SIGNED, Input, Kinds};

#[derive(Clone, Debug)]
pub struct RrCase {
    pub name: &'static str,
    pub render: [u32; 2],
    pub kinds: Kinds,
    /// (half resolution, kind).
    pub hit: Option<(bool, u32)>,
    pub camera: Option<Camera>,
}

pub fn cases() -> Vec<RrCase> {
    let k = |oct24, rough_channel, gloss, specular| Kinds { oct24, rough_channel, gloss, specular };
    let camera = Camera {
        view_to_world: [[0.8, 0.0, -0.6, 0.0], [0.0, 1.0, 0.0, 0.0], [0.6, 0.0, 0.8, 0.0]],
        scale: [1.3, 2.31],
    };
    vec![
        RrCase { name: "rr_builtin_abs_camera", render: [96, 54], kinds: k(true, 0, true, 2), hit: Some((false, HIT_ABS)), camera: Some(camera) },
        RrCase { name: "rr_packed_signed_half", render: [96, 54], kinds: k(false, 3, false, 1), hit: Some((true, HIT_SIGNED)), camera: None },
        RrCase { name: "rr_oct24_albedo_nohit", render: [61, 37], kinds: k(true, 0, false, 0), hit: None, camera: None },
        RrCase { name: "rr_gloss_f0sq_camera", render: [64, 40], kinds: k(false, 0, true, 2), hit: None, camera: Some(camera) },
    ]
}

/// The G-buffer inputs (albedo, normals, roughness, specular) and the hit distance.
pub fn inputs(c: &RrCase) -> ([PlaneSpec; 4], Option<PlaneSpec>) {
    let [w, h] = c.render;
    let spec = |format, w, h, fill| PlaneSpec { format, width: w, height: h, fill, placement: Placement::WHOLE, color_space: None };
    let g = [
        spec(PlaneFormat::Rgba8, w, h, Fill::UiPremul { seed: 130 }),
        spec(PlaneFormat::Rgba8, w, h, Fill::UiPremul { seed: 131 }),
        spec(PlaneFormat::Rgba8, w, h, Fill::Bytes { seed: 132 }),
        spec(PlaneFormat::Rgba16Float, w, h, Fill::SceneHalf { seed: 133 }),
    ];
    let hit = c.hit.map(|(half, _)| {
        let (hw, hh) = if half { (w.div_ceil(2), h.div_ceil(2)) } else { (w, h) };
        spec(PlaneFormat::R16Float, hw, hh, Fill::UnderHalf { seed: 134 })
    });
    (g, hit)
}

pub fn capture<D: Device>(h: &Harness<D>, c: &RrCase) -> Result<Vec<u8>> {
    let (g, hit) = inputs(c);
    let ins = g.iter().map(|p| upload_plane(h, p)).collect::<Result<Vec<_>>>()?;
    let hit_tex = hit.as_ref().map(|p| upload_plane(h, p)).transpose()?;
    let [w, ht] = c.render;
    let pitches = [aligned_row_pitch(Format::Rgba16Float, w), aligned_row_pitch(Format::R16Float, w)];
    let block = |i: usize| u64::from(pitches[usize::from(i == 3)]) * u64::from(ht);
    let rb = h.dev.create_buffer(
        &BufferDesc { size: block(0) * 3 + block(3), usage: BufferUsage::COPY_DST, mem: MemKind::Readback },
        larp_rhi::Placement::Committed,
    )?;
    let mut pass = Convert::default();
    let mut failed = None;
    h.run(QueueKind::Graphics, |l| {
        let inputs = [0, 1, 2, 3].map(|i| Input::<D> { texture: &ins[i], format: None });
        match pass.record(&h.dev, l, c.render, c.kinds, inputs, hit_tex.as_ref().zip(c.hit).map(|(t, (_, k))| (t, k)), c.camera) {
            Ok(outs) => {
                let mut offset = 0;
                for (i, o) in outs.iter().enumerate() {
                    let f = if i == 3 { Format::R16Float } else { Format::Rgba16Float };
                    let desc = TextureDesc::d2(f, w, ht, TextureUsage::STORAGE);
                    l.barriers(&[], &[], &[tex_barrier::<D>(o, Layout::ShaderResource, Layout::CopySource)]);
                    l.copy_texture_to_buffer(o, TexRegion::whole(&desc, 0, 0), &rb, BufferLayout { offset, row_pitch: pitches[usize::from(i == 3)], rows: ht });
                    l.barriers(&[], &[], &[tex_barrier::<D>(o, Layout::CopySource, Layout::ShaderResource)]);
                    offset += block(i);
                }
            }
            Err(e) => failed = Some(e),
        }
    })?;
    if let Some(e) = failed {
        return Err(e);
    }
    let m = h.dev.mapped(&rb).context("readback not mapped")?;
    let mut bytes = Vec::new();
    let mut offset = 0usize;
    for i in 0..4 {
        let (pitch, row) = if i == 3 { (pitches[1] as usize, w as usize * 2) } else { (pitches[0] as usize, w as usize * 8) };
        for y in 0..ht as usize {
            bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(m.add(offset + y * pitch), row) });
        }
        offset += block(i) as usize;
    }
    Ok(bytes)
}

pub fn run_all<D: Device>(h: &Harness<D>, filter: Option<&str>) -> Vec<(&'static str, Result<Vec<u8>>)> {
    cases().into_iter().filter(|c| filter.is_none_or(|f| c.name.contains(f))).map(|c| (c.name, capture(h, &c))).collect()
}
