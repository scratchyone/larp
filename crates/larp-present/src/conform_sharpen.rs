//! Matched captures of NIS sharpening (`sharpen`): DLSS-output-like
//! textures sharpened in place, SDR and linear HDR, several strengths.

use anyhow::{Context, Result};
use larp_rhi::*;

use crate::conform::{Fill, Harness, PlaneFormat, PlaneSpec, tex_barrier, texels};
use crate::planes::Placement;
use crate::sharpen::Sharpen;

#[derive(Clone, Debug)]
pub struct SharpenCase {
    pub name: &'static str,
    pub picture: PlaneSpec,
    pub strength: f32,
    pub hdr: bool,
}

pub fn cases() -> Vec<SharpenCase> {
    let pic = |format, w, h, fill| PlaneSpec { format, width: w, height: h, fill, placement: Placement::WHOLE, color_space: None };
    vec![
        SharpenCase { name: "nis_hdr_half", picture: pic(PlaneFormat::Rgba16Float, 157, 91, Fill::SceneHalf { seed: 80 }), strength: 0.5, hdr: true },
        SharpenCase { name: "nis_hdr_full", picture: pic(PlaneFormat::Rgba16Float, 96, 64, Fill::SceneHalf { seed: 81 }), strength: 1.0, hdr: true },
        SharpenCase { name: "nis_sdr_low", picture: pic(PlaneFormat::Rgba8, 157, 91, Fill::Bytes { seed: 82 }), strength: 0.25, hdr: false },
        SharpenCase { name: "nis_sdr_ui", picture: pic(PlaneFormat::Rgba8, 64, 33, Fill::UiPremul { seed: 83 }), strength: 0.8, hdr: false },
    ]
}

pub fn capture<D: Device>(h: &Harness<D>, pass: &mut Sharpen<D>, c: &SharpenCase) -> Result<Vec<u8>> {
    let p = &c.picture;
    let format = p.format.rhi();
    let desc = TextureDesc::d2(format, p.width, p.height, TextureUsage::STORAGE | TextureUsage::COPY_DST | TextureUsage::COPY_SRC);
    let out = h.dev.create_texture(&desc, larp_rhi::Placement::Committed)?;
    let pitch = aligned_row_pitch(format, p.width);
    let row = (p.width * p.format.bytes()) as usize;
    let data = texels(p);
    let mut staged = vec![0u8; pitch as usize * p.height as usize];
    for y in 0..p.height as usize {
        staged[y * pitch as usize..y * pitch as usize + row].copy_from_slice(&data[y * row..(y + 1) * row]);
    }
    let up = h.upload(&staged)?;
    let rb = h.dev.create_buffer(
        &BufferDesc { size: u64::from(pitch) * u64::from(p.height), usage: BufferUsage::COPY_DST, mem: MemKind::Readback },
        larp_rhi::Placement::Committed,
    )?;
    let region = TexRegion::whole(&desc, 0, 0);
    let layout = BufferLayout { offset: 0, row_pitch: pitch, rows: p.height };
    let mut failed = None;
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&out, Layout::Undefined, Layout::CopyDest)]);
        l.copy_buffer_to_texture(&up, layout, &out, region);
        l.barriers(&[], &[], &[tex_barrier::<D>(&out, Layout::CopyDest, Layout::UnorderedAccess)]);
        if let Err(e) = pass.record(&h.dev, l, &out, &desc, c.strength, c.hdr) {
            failed = Some(e);
        }
        l.barriers(&[], &[], &[tex_barrier::<D>(&out, Layout::UnorderedAccess, Layout::CopySource)]);
        l.copy_texture_to_buffer(&out, region, &rb, layout);
    })?;
    if let Some(e) = failed {
        return Err(e);
    }
    let m = h.dev.mapped(&rb).context("readback not mapped")?;
    let mut bytes = Vec::with_capacity(row * p.height as usize);
    for y in 0..p.height as usize {
        bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(m.add(y * pitch as usize), row) });
    }
    Ok(bytes)
}

pub fn run_all<D: Device>(h: &Harness<D>, filter: Option<&str>) -> Vec<(&'static str, Result<Vec<u8>>)> {
    cases()
        .into_iter()
        .filter(|c| filter.is_none_or(|f| c.name.contains(f)))
        .map(|c| {
            let mut pass = Sharpen::default();
            (c.name, capture(h, &mut pass, &c))
        })
        .collect()
}
