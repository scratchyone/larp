//! Matched captures of the panel blend (`overlay`): a hashed RGBA8 picture
//! with every alpha blended over a hashed back buffer, per back buffer
//! format and HDR mode, clipped at the output's edge.

use anyhow::{Context, Result};
use larp_rhi::*;

use crate::conform::{Fill, Harness, PlaneFormat, PlaneSpec, tex_barrier, texels};
use crate::overlay::{OverlayBlend, Picture};
use crate::planes::Placement;

#[derive(Clone, Debug)]
pub struct OverlayCase {
    pub name: &'static str,
    pub size: [u32; 2],
    pub back: PlaneSpec,
    pub picture: PlaneSpec,
    pub at: (u32, u32),
    pub exact: bool,
    pub hdr: bool,
    pub paper_white: f32,
}

pub fn cases() -> Vec<OverlayCase> {
    let s = [160, 90];
    let back = |format, seed| PlaneSpec {
        format,
        width: s[0],
        height: s[1],
        fill: if format == PlaneFormat::Rgba16Float { Fill::SceneHalf { seed } } else { Fill::Bytes { seed } },
        placement: Placement::WHOLE,
        color_space: None,
    };
    let pic = |seed| PlaneSpec {
        format: PlaneFormat::Rgba8,
        width: 83,
        height: 41,
        fill: Fill::UiPremul { seed },
        placement: Placement::WHOLE,
        color_space: None,
    };
    let case = |name, b: PlaneSpec, seed, at, exact, hdr| OverlayCase {
        name,
        size: s,
        back: b,
        picture: pic(seed),
        at,
        exact,
        hdr,
        paper_white: 203.0,
    };
    vec![
        case("panel_sdr_rgba8", back(PlaneFormat::Rgba8, 60), 61, (12, 9), false, false),
        case("panel_sdr_bgra8_clipped", back(PlaneFormat::Bgra8, 62), 63, (101, 63), false, false),
        case("panel_hdr10_exact", back(PlaneFormat::Rgb10A2, 64), 65, (40, 30), true, true),
        case("panel_hdr10_exact_clipped", back(PlaneFormat::Rgb10A2, 66), 67, (120, 70), true, true),
        case("panel_hdr10_pq_steps", back(PlaneFormat::Rgb10A2, 68), 69, (7, 44), false, true),
        case("panel_scrgb", back(PlaneFormat::Rgba16Float, 70), 71, (30, 20), false, true),
        case("panel_float_sdr", back(PlaneFormat::Rgba16Float, 72), 73, (0, 0), false, false),
    ]
}

/// Picture bytes as the panels lay them out: rows `pitch` bytes apart.
pub fn picture_bytes(c: &OverlayCase) -> (Vec<u8>, u32) {
    let pitch = c.picture.width * 4 + 12;
    let t = texels(&c.picture);
    let mut out = vec![0u8; (pitch * c.picture.height) as usize];
    for y in 0..c.picture.height as usize {
        let row = c.picture.width as usize * 4;
        out[y * pitch as usize..y * pitch as usize + row].copy_from_slice(&t[y * row..(y + 1) * row]);
    }
    (out, pitch)
}

pub fn capture<D: Device>(h: &Harness<D>, pass: &mut OverlayBlend<D>, c: &OverlayCase) -> Result<Vec<u8>> {
    let [w, ht] = c.size;
    let format = c.back.format.rhi();
    let desc = TextureDesc::d2(format, w, ht, TextureUsage::RENDER_TARGET | TextureUsage::COPY_DST | TextureUsage::COPY_SRC);
    let back = h.dev.create_texture(&desc, larp_rhi::Placement::Committed)?;
    let data = texels(&c.back);
    let pitch = aligned_row_pitch(format, w);
    let row = (w * c.back.format.bytes()) as usize;
    let mut staged = vec![0u8; pitch as usize * ht as usize];
    for y in 0..ht as usize {
        staged[y * pitch as usize..y * pitch as usize + row].copy_from_slice(&data[y * row..(y + 1) * row]);
    }
    let up = h.upload(&staged)?;
    let (pic, pic_pitch) = picture_bytes(c);
    let pic_buf = h.dev.create_buffer(
        &BufferDesc { size: pic.len() as u64, usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC, mem: MemKind::Upload },
        larp_rhi::Placement::Committed,
    )?;
    let p = h.dev.mapped(&pic_buf).context("picture not mapped")?;
    unsafe { std::ptr::copy_nonoverlapping(pic.as_ptr(), p, pic.len()) };
    let rb = h.dev.create_buffer(
        &BufferDesc { size: u64::from(pitch) * u64::from(ht), usage: BufferUsage::COPY_DST, mem: MemKind::Readback },
        larp_rhi::Placement::Committed,
    )?;
    let mut failed = None;
    let mut keep = None;
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&back, Layout::Undefined, Layout::CopyDest)]);
        l.copy_buffer_to_texture(&up, BufferLayout { offset: 0, row_pitch: pitch, rows: ht }, &back, TexRegion::whole(&desc, 0, 0));
        let picture = Picture { buffer: &pic_buf, bytes: pic.len() as u64, pitch: pic_pitch, at: c.at, size: (c.picture.width, c.picture.height) };
        match pass.draw(&h.dev, l, &back, format, (w, ht), &picture, c.exact, c.hdr, c.paper_white) {
            Ok(u) => keep = u,
            Err(e) => failed = Some(e),
        }
        l.barriers(&[], &[], &[tex_barrier::<D>(&back, Layout::CopyDest, Layout::CopySource)]);
        l.copy_texture_to_buffer(&back, TexRegion::whole(&desc, 0, 0), &rb, BufferLayout { offset: 0, row_pitch: pitch, rows: ht });
    })?;
    drop(keep);
    if let Some(e) = failed {
        return Err(e);
    }
    let p = h.dev.mapped(&rb).context("readback not mapped")?;
    let mut bytes = Vec::with_capacity(row * ht as usize);
    for y in 0..ht as usize {
        bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(p.add(y * pitch as usize), row) });
    }
    Ok(bytes)
}

pub fn run_all<D: Device>(h: &Harness<D>, filter: Option<&str>) -> Vec<(&'static str, Result<Vec<u8>>)> {
    cases()
        .into_iter()
        .filter(|c| filter.is_none_or(|f| c.name.contains(f)))
        .map(|c| {
            let mut pass = OverlayBlend::default();
            (c.name, capture(h, &mut pass, &c))
        })
        .collect()
}
