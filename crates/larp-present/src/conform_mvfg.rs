//! Matched captures of MVFG: two title frames (picture, depth, motion), the
//! first with no history (the picture shown), the second generating two
//! frames from the first, then the interface put back over them. The
//! capture is every generated frame's bytes, in order.

use anyhow::{Context as _, Result};
use larp_rhi::*;

use crate::conform::{Fill, Harness, PlaneFormat, PlaneSpec, tex_barrier, texels, upload_bytes, upload_plane};
use crate::mvfg::{Context, Frame, Tex};
use crate::planes::Placement;

#[derive(Clone, Debug)]
pub struct MvfgCase {
    pub name: &'static str,
    pub size: [u32; 2],
    pub format: PlaneFormat,
    pub color_space: u32,
    pub depth_inverted: bool,
    pub reset_second: bool,
    pub planes: [f32; 2],
}

pub fn cases() -> Vec<MvfgCase> {
    let c = |name, format, color_space, depth_inverted, reset_second| MvfgCase {
        name,
        size: [128, 72],
        format,
        color_space,
        depth_inverted,
        reset_second,
        planes: [0.1, 1000.0],
    };
    vec![
        c("mvfg_scrgb", PlaneFormat::Rgba16Float, 1, true, false),
        c("mvfg_hdr10", PlaneFormat::Rgb10A2, 12, false, false),
        c("mvfg_sdr", PlaneFormat::Rgba8, 0, true, false),
        c("mvfg_sdr_reset", PlaneFormat::Rgba8, 0, false, true),
    ]
}

pub struct Inputs {
    pub picture: PlaneSpec,
    pub hudless: PlaneSpec,
    pub depth: PlaneSpec,
    pub vectors: PlaneSpec,
}

/// Frame `k`'s inputs (`k` = 0, 1).
pub fn inputs(c: &MvfgCase, k: u32) -> Inputs {
    let spec = |format, fill| PlaneSpec { format, width: c.size[0], height: c.size[1], fill, placement: Placement::WHOLE, color_space: None };
    let picture_fill = |seed| if c.format == PlaneFormat::Rgba16Float { Fill::SceneHalf { seed } } else { Fill::Bytes { seed } };
    Inputs {
        picture: spec(c.format, picture_fill(90 + k)),
        hudless: spec(c.format, picture_fill(95 + k)),
        depth: spec(PlaneFormat::R32Float, Fill::Depth { seed: 100 + k }),
        vectors: spec(PlaneFormat::Rgba16Float, Fill::Motion { seed: 110 + k, pan: [0.01, -0.005] }),
    }
}

/// The picture without its interface: the picture, but for a rectangle
/// (the interface) where the title drew something else.
pub fn hudless_bytes(i: &Inputs) -> Vec<u8> {
    let mut picture = texels(&i.picture);
    let other = texels(&i.hudless);
    let bpt = i.picture.format.bytes() as usize;
    let w = i.picture.width as usize;
    for y in 8..24 {
        for x in 16..48 {
            let o = (y * w + x) * bpt;
            picture[o..o + bpt].copy_from_slice(&other[o..o + bpt]);
        }
    }
    picture
}

/// Outputs per frame: 1 for the first, 2 for the second.
pub const OUTPUTS: [usize; 2] = [1, 2];

pub fn capture<D: Device>(h: &Harness<D>, c: &MvfgCase) -> Result<Vec<u8>> {
    let [w, ht] = c.size;
    let format = c.format.rhi();
    let out_desc = TextureDesc::d2(format, w, ht, TextureUsage::STORAGE | TextureUsage::COPY_SRC);
    let outs = (0..3).map(|_| h.dev.create_texture(&out_desc, larp_rhi::Placement::Committed)).collect::<Result<Vec<_>>>()?;
    let frames = [inputs(c, 0), inputs(c, 1)];
    let up = frames
        .iter()
        .map(|f| -> Result<_> {
            Ok((upload_plane(h, &f.picture)?, upload_bytes(h, &f.hudless, &hudless_bytes(f))?, upload_plane(h, &f.depth)?, upload_plane(h, &f.vectors)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let pitch = aligned_row_pitch(format, w);
    let rb = h.dev.create_buffer(
        &BufferDesc { size: u64::from(pitch) * u64::from(ht) * 3, usage: BufferUsage::COPY_DST, mem: MemKind::Readback },
        larp_rhi::Placement::Committed,
    )?;
    let mut ctx = None;
    let mut failed = None;
    h.run(QueueKind::Graphics, |l| {
        for o in &outs {
            l.barriers(&[], &[], &[tex_barrier::<D>(o, Layout::Undefined, Layout::UnorderedAccess)]);
        }
        let result = (|| -> Result<()> {
            let mut context = Context::make(&h.dev, l, c.size, format, c.size)?;
            let mut next = 0;
            for (k, (picture, hudless, depth, vectors)) in up.iter().enumerate() {
                let targets: Vec<&D::Texture> = outs[next..next + OUTPUTS[k]].iter().collect();
                next += OUTPUTS[k];
                let f = Frame::<D> {
                    depth: Tex { texture: depth, desc: TextureDesc::d2(Format::R32Float, w, ht, TextureUsage::SAMPLED | TextureUsage::COPY_DST) },
                    vectors: Tex { texture: vectors, desc: TextureDesc::d2(Format::Rgba16Float, w, ht, TextureUsage::SAMPLED | TextureUsage::COPY_DST) },
                    picture,
                    outputs: &targets,
                    size: c.size,
                    format,
                    color_space: c.color_space,
                    render: c.size,
                    vectors_scale: [w as f32, ht as f32],
                    planes: c.planes,
                    depth_inverted: c.depth_inverted,
                    reset: k == 1 && c.reset_second,
                };
                context.generate(&h.dev, l, &f)?;
                if k == 1 {
                    context.interface(&h.dev, l, picture, hudless, &targets, c.size, c.color_space)?;
                }
            }
            ctx = Some(context);
            Ok(())
        })();
        if let Err(e) = result {
            failed = Some(e);
        }
        for (i, o) in outs.iter().enumerate() {
            l.barriers(&[], &[], &[tex_barrier::<D>(o, Layout::UnorderedAccess, Layout::CopySource)]);
            l.copy_texture_to_buffer(
                o,
                TexRegion::whole(&out_desc, 0, 0),
                &rb,
                BufferLayout { offset: u64::from(pitch) * u64::from(ht) * i as u64, row_pitch: pitch, rows: ht },
            );
        }
    })?;
    drop(ctx);
    if let Some(e) = failed {
        return Err(e);
    }
    let m = h.dev.mapped(&rb).context("readback not mapped")?;
    let row = (w * c.format.bytes()) as usize;
    let mut bytes = Vec::with_capacity(row * ht as usize * 3);
    for y in 0..(ht * 3) as usize {
        bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(m.add(y * pitch as usize), row) });
    }
    Ok(bytes)
}

pub fn run_all<D: Device>(h: &Harness<D>, filter: Option<&str>) -> Vec<(&'static str, Result<Vec<u8>>)> {
    cases().into_iter().filter(|c| filter.is_none_or(|f| c.name.contains(f))).map(|c| (c.name, capture(h, &c))).collect()
}
