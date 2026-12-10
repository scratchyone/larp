//! Matched captures of the `UIColorAndAlpha` pass (`uicolour`): shown and
//! bare frames in the back buffer's format, the replay's fp16 `1 - alpha`,
//! read back as the fp16 interface DLSS-G gets.

use anyhow::{Context, Result};
use larp_rhi::*;

use crate::conform::{Fill, Harness, PlaneFormat, PlaneSpec, tex_barrier, upload_plane};
use crate::planes::Placement;
use crate::uicolour::{Panel, UiColour};

#[derive(Clone, Debug)]
pub struct UiCase {
    pub name: &'static str,
    pub size: [u32; 2],
    pub shown: PlaneSpec,
    pub bare: PlaneSpec,
    pub under: Option<PlaneSpec>,
    /// Then the layer's panels merged in (`uicolour::merge`), over `final_`.
    pub merge: Option<PlaneSpec>,
}

/// The merged panels: one read for alpha (clipped at the output's corner),
/// one copied (opaque); (at, size, alpha picture seed).
pub const PANELS: [((u32, u32), (u32, u32), Option<u32>); 2] = [((120, 70), (61, 33), Some(120)), ((9, 11), (30, 15), None)];

/// A panel picture's bytes and pitch.
pub fn panel_bytes(size: (u32, u32), seed: u32) -> (Vec<u8>, u32) {
    let spec = PlaneSpec { format: PlaneFormat::Rgba8, width: size.0, height: size.1, fill: Fill::UiPremul { seed }, placement: Placement::WHOLE, color_space: None };
    let pitch = size.0 * 4 + 20;
    let t = crate::conform::texels(&spec);
    let mut out = vec![0u8; (pitch * size.1) as usize];
    for y in 0..size.1 as usize {
        let row = size.0 as usize * 4;
        out[y * pitch as usize..][..row].copy_from_slice(&t[y * row..][..row]);
    }
    (out, pitch)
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
            merge: None,
        },
        UiCase {
            name: "ui_sdr",
            size: s,
            shown: spec(PlaneFormat::Rgba8, s, bytes(43)),
            bare: spec(PlaneFormat::Rgba8, s, bytes(44)),
            under: Some(spec(PlaneFormat::R16Float, s, Fill::UnderHalf { seed: 45 })),
            merge: None,
        },
        UiCase {
            name: "ui_scrgb",
            size: s,
            shown: spec(PlaneFormat::Rgba16Float, s, half(46)),
            bare: spec(PlaneFormat::Rgba16Float, s, half(47)),
            under: Some(spec(PlaneFormat::R16Float, s, Fill::UnderHalf { seed: 48 })),
            merge: None,
        },
        UiCase {
            name: "ui_none",
            size: s,
            shown: spec(PlaneFormat::Rgb10A2, s, bytes(49)),
            bare: spec(PlaneFormat::Rgb10A2, s, bytes(50)),
            under: None,
            merge: None,
        },
        UiCase {
            name: "ui_merge_hdr10",
            size: s,
            shown: spec(PlaneFormat::Rgb10A2, s, bytes(51)),
            bare: spec(PlaneFormat::Rgb10A2, s, bytes(52)),
            under: Some(spec(PlaneFormat::R16Float, s, Fill::UnderHalf { seed: 53 })),
            merge: Some(spec(PlaneFormat::Rgb10A2, s, bytes(54))),
        },
        UiCase {
            name: "ui_merge_sdr_none",
            size: s,
            shown: spec(PlaneFormat::Rgba8, s, bytes(55)),
            bare: spec(PlaneFormat::Rgba8, s, bytes(56)),
            under: None,
            merge: Some(spec(PlaneFormat::Rgba8, s, bytes(57))),
        },
    ]
}

/// The interface's bytes (fp16 RGBA rows, tightly packed).
pub fn capture<D: Device>(h: &Harness<D>, pass: &mut UiColour<D>, case: &UiCase) -> Result<Vec<u8>> {
    let [w, ht] = case.size;
    let shown = upload_plane(h, &case.shown)?;
    let bare = upload_plane(h, &case.bare)?;
    let under = case.under.as_ref().map(|u| upload_plane(h, u)).transpose()?;
    let final_ = case.merge.as_ref().map(|m| upload_plane(h, m)).transpose()?;
    let pictures = PANELS
        .iter()
        .map(|(_, size, seed)| -> Result<_> {
            let Some(seed) = seed else { return Ok(None) };
            let (bytes, pitch) = panel_bytes(*size, *seed);
            let b = h.dev.create_buffer(
                &BufferDesc { size: bytes.len() as u64, usage: BufferUsage::STORAGE, mem: MemKind::Upload },
                larp_rhi::Placement::Committed,
            )?;
            let p = h.dev.mapped(&b).context("panel not mapped")?;
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
            Ok(Some((b, bytes.len() as u64, pitch)))
        })
        .collect::<Result<Vec<_>>>()?;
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
        if let Some(f) = &final_ {
            l.barriers(
                &[GlobalBarrier {
                    sync_before: Stage::COMPUTE_SHADING,
                    sync_after: Stage::COMPUTE_SHADING,
                    access_before: Access::UNORDERED_ACCESS,
                    access_after: Access::UNORDERED_ACCESS,
                }],
                &[],
                &[],
            );
            let panels: Vec<_> = PANELS
                .iter()
                .zip(&pictures)
                .map(|((at, size, _), pic)| Panel::<D> { at: *at, size: *size, alpha: pic.as_ref().map(|(b, n, p)| (b, *n, *p)) })
                .collect();
            if let Err(e) = pass.merge(&h.dev, l, case.size, (f, case.size), (&bare, case.size), &out, &panels) {
                failed = Some(e);
            }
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
