//! Matched captures of the `UIColorAndAlpha` pass (`uicolour`): shown and
//! bare frames in the back buffer's format, the replay's fp16 `1 - alpha`,
//! read back as the fp16 interface DLSS-G gets.

use anyhow::{Context, Result};
use larp_rhi::*;

use crate::conform::{Fill, Harness, PlaneFormat, PlaneSpec, tex_barrier, upload_plane};
use crate::planes::Placement;
use crate::uicolour::UiColour;

#[derive(Clone, Debug)]
pub struct UiCase {
    pub name: &'static str,
    pub size: [u32; 2],
    pub shown: PlaneSpec,
    pub bare: PlaneSpec,
    pub under: Option<PlaneSpec>,
}

fn spec(format: PlaneFormat, size: [u32; 2], fill: Fill) -> PlaneSpec {
    PlaneSpec { format, width: size[0], height: size[1], fill, placement: Placement::WHOLE, color_space: None }
}

pub fn cases() -> Vec<UiCase> {
    let s = [157, 91];
    let half = |seed| Fill::SceneHalf { seed };
    let bytes = |seed| Fill::Bytes { seed };
    vec![
        UiCase {
            name: "ui_hdr10",
            size: s,
            shown: spec(PlaneFormat::Rgb10A2, s, bytes(40)),
            bare: spec(PlaneFormat::Rgb10A2, s, bytes(41)),
            under: Some(spec(PlaneFormat::R16Float, s, Fill::UnderHalf { seed: 42 })),
        },
        UiCase {
            name: "ui_sdr",
            size: s,
            shown: spec(PlaneFormat::Rgba8, s, bytes(43)),
            bare: spec(PlaneFormat::Rgba8, s, bytes(44)),
            under: Some(spec(PlaneFormat::R16Float, s, Fill::UnderHalf { seed: 45 })),
        },
        UiCase {
            name: "ui_scrgb",
            size: s,
            shown: spec(PlaneFormat::Rgba16Float, s, half(46)),
            bare: spec(PlaneFormat::Rgba16Float, s, half(47)),
            under: Some(spec(PlaneFormat::R16Float, s, Fill::UnderHalf { seed: 48 })),
        },
        UiCase {
            name: "ui_none",
            size: s,
            shown: spec(PlaneFormat::Rgb10A2, s, bytes(49)),
            bare: spec(PlaneFormat::Rgb10A2, s, bytes(50)),
            under: None,
        },
    ]
}

/// The interface's bytes (fp16 RGBA rows, tightly packed).
pub fn capture<D: Device>(h: &Harness<D>, pass: &mut UiColour<D>, case: &UiCase) -> Result<Vec<u8>> {
    let [w, ht] = case.size;
    let shown = upload_plane(h, &case.shown)?;
    let bare = upload_plane(h, &case.bare)?;
    let under = case.under.as_ref().map(|u| upload_plane(h, u)).transpose()?;
    let desc = TextureDesc::d2(Format::Rgba16Float, w, ht, TextureUsage::STORAGE | TextureUsage::COPY_SRC);
    let out = h.dev.create_texture(&desc, larp_rhi::Placement::Committed)?;
    let pitch = aligned_row_pitch(Format::Rgba16Float, w);
    let rb = h.dev.create_buffer(
        &BufferDesc { size: u64::from(pitch) * u64::from(ht), usage: BufferUsage::COPY_DST, mem: MemKind::Readback },
        larp_rhi::Placement::Committed,
    )?;
    let mut failed = None;
    h.run(QueueKind::Graphics, |l| {
        l.barriers(&[], &[], &[tex_barrier::<D>(&out, Layout::Undefined, Layout::UnorderedAccess)]);
        if let Err(e) = pass.record(
            &h.dev,
            l,
            case.size,
            (&shown, case.size),
            (&bare, case.size),
            under.as_ref().map(|u| (u, case.size)),
            &out,
        ) {
            failed = Some(e);
        }
        l.barriers(&[], &[], &[tex_barrier::<D>(&out, Layout::UnorderedAccess, Layout::CopySource)]);
        l.copy_texture_to_buffer(&out, TexRegion::whole(&desc, 0, 0), &rb, BufferLayout { offset: 0, row_pitch: pitch, rows: ht });
    })?;
    if let Some(e) = failed {
        return Err(e);
    }
    let p = h.dev.mapped(&rb).context("readback not mapped")?;
    let row = (w * 8) as usize;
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
            let mut pass = UiColour::default();
            (c.name, capture(h, &mut pass, &c))
        })
        .collect()
}
