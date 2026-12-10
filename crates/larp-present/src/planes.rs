//! The PresentX plane composite on `larp-rhi`: a port of `larp-gpu`'s
//! `planes::Composer` (record/draw/prepare) with the same constants, the same
//! draws, the same intermediate targets and the same FXC program.
//!
//! What stays with the caller, as in `larp-gpu`: choosing the base plane,
//! the back buffer's layout (it arrives and leaves in `RenderTarget`), the
//! legacy-UI and aspect-viewport policies (`LARP_STRETCH`, `hud_layout`,
//! `NATIVE_OUTPUT`, the shown client size), exposure and paper white.

use anyhow::{Result, bail};
use larp_rhi::*;

use crate::shaders;

/// Root constants of the composite (`Params` in the HLSL), in DWORDs.
pub const CONSTANTS: usize = 22;

/// DXGI format codes this module needs, by value, so it has no `windows` dependency.
pub mod dxgi {
    pub const R16G16B16A16_FLOAT: u32 = 10;
    pub const R10G10B10A2_UNORM: u32 = 24;
    pub const R11G11B10_FLOAT: u32 = 26;
    pub const R9G9B9E5_SHAREDEXP: u32 = 67;
}

/// Output colour spaces as `larp-gpu` passes them (`DXGI_COLOR_SPACE_TYPE`).
pub mod space {
    /// sRGB / gamma 2.2, BT.709 (`RGB_FULL_G22_NONE_P709`).
    pub const SDR: u32 = 0;
    /// scRGB: linear BT.709, 1.0 = 80 nits (`RGB_FULL_G10_NONE_P709`).
    pub const SCRGB: u32 = 1;
    /// HDR10: PQ, BT.2020 (`RGB_FULL_G2084_NONE_P2020`).
    pub const HDR10: u32 = 12;
}

/// A plane's source rectangle in pixels and its destination in fractions of
/// the output (`larp-gpu` `planes::Placement`, the same arithmetic).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Placement {
    pub source: Option<[i32; 4]>,
    pub dest: Option<[f32; 4]>,
}

impl Placement {
    pub const WHOLE: Self = Self { source: None, dest: None };

    pub fn is_whole(self, width: u64, height: u32) -> bool {
        self.uv(width, height) == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    }

    /// Keep a full-screen legacy 16:9 UI at its own aspect. An explicit
    /// destination from the title takes precedence.
    pub fn center_legacy_ui(self, surface: (u64, u32), size: (u32, u32)) -> Option<Self> {
        if self.dest.is_some_and(|dest| dest != [0.0, 0.0, 1.0, 1.0]) {
            return None;
        }
        let (source_width, source_height) = self.source.map_or(surface, |[left, top, right, bottom]| {
            ((right - left) as u64, (bottom - top) as u32)
        });
        let (width, height) = size;
        if source_height == 0 || source_width * 9 != u64::from(source_height) * 16 || width == 0 || height == 0 {
            return None;
        }
        let band = (u64::from(height) * 16 + 4) / 9;
        if band < u64::from(width) {
            let left = (u64::from(width) - band) / 2;
            return Some(Self {
                dest: Some([left as f32 / width as f32, 0.0, (left + band) as f32 / width as f32, 1.0]),
                ..self
            });
        }
        let band = (u64::from(width) * 9 + 8) / 16;
        if band >= u64::from(height) {
            return None;
        }
        let top = (u64::from(height) - band) / 2;
        Some(Self {
            dest: Some([0.0, top as f32 / height as f32, 1.0, (top + band) as f32 / height as f32]),
            ..self
        })
    }

    pub fn uv(self, width: u64, height: u32) -> [f32; 8] {
        let source = self.source.map_or([0.0, 0.0, 1.0, 1.0], |[left, top, right, bottom]| {
            [left as f32 / width as f32, top as f32 / height as f32,
                right as f32 / width as f32, bottom as f32 / height as f32]
        });
        let dest = self.dest.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        [source[0], source[1], source[2], source[3], dest[0], dest[1], dest[2], dest[3]]
    }
}

/// One source plane.
pub struct Plane<'a, D: Device> {
    pub texture: &'a D::Texture,
    pub width: u32,
    pub height: u32,
    /// The DXGI format of the plane's view (`larp-gpu` `planes::view`); it
    /// picks the colour space when the title declares none.
    pub dxgi_format: u32,
    pub placement: Placement,
    pub color_space: Option<u32>,
}

impl<D: Device> Clone for Plane<'_, D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D: Device> Copy for Plane<'_, D> {}

/// What the constants need of a plane, with no texture.
#[derive(Clone, Copy, Debug)]
pub struct PlaneInfo {
    pub width: u32,
    pub height: u32,
    pub dxgi_format: u32,
    pub placement: Placement,
    pub color_space: Option<u32>,
}

impl<D: Device> Plane<'_, D> {
    pub fn info(&self) -> PlaneInfo {
        PlaneInfo {
            width: self.width,
            height: self.height,
            dxgi_format: self.dxgi_format,
            placement: self.placement,
            color_space: self.color_space,
        }
    }
}

impl PlaneInfo {
    pub fn color_space(&self, output_space: u32) -> u32 {
        match self.color_space {
            Some(space @ (0 | 1 | 12)) => space,
            _ if output_space == 0 => 0,
            _ if self.dxgi_format == dxgi::R10G10B10A2_UNORM => 12,
            _ if matches!(self.dxgi_format, dxgi::R16G16B16A16_FLOAT | dxgi::R11G11B10_FLOAT | dxgi::R9G9B9E5_SHAREDEXP) => 1,
            _ => 0,
        }
    }
}

/// The 22 constants of one draw, in `larp-gpu`'s order.
pub fn constants(
    base: &PlaneInfo,
    overlay: Option<&PlaneInfo>,
    output_space: u32,
    exposure_mul: f32,
    paper_white: f32,
    center_legacy_ui: bool,
    size: [u32; 2],
) -> [u32; CONSTANTS] {
    let mut c = [0u32; CONSTANTS];
    for (index, plane) in [Some(base), overlay].into_iter().enumerate() {
        let Some(plane) = plane else { continue };
        let mut placement = plane.placement;
        if index == 1 && center_legacy_ui {
            placement = placement
                .center_legacy_ui((u64::from(plane.width), plane.height), (size[0], size[1]))
                .unwrap_or(placement);
        }
        for (offset, value) in placement.uv(u64::from(plane.width), plane.height).into_iter().enumerate() {
            c[index * 8 + offset] = value.to_bits();
        }
    }
    c[16] = u32::from(overlay.is_some());
    c[17] = base.color_space(output_space);
    c[18] = overlay.map_or(0, |plane| plane.color_space(output_space));
    c[19] = output_space;
    c[20] = exposure_mul.to_bits();
    c[21] = paper_white.to_bits();
    c
}

/// What one present asks of the composite beside its planes.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub size: [u32; 2],
    pub format: Format,
    pub output_space: u32,
    /// `2^LARP_EXPOSURE` (applied on the first draw only).
    pub exposure_mul: f32,
    pub paper_white: f32,
    /// `!hud_layout::active() && NATIVE_OUTPUT == size`.
    pub center_legacy_ui: bool,
    /// `planes::aspect_viewport(size)`: letterbox inside the back buffer.
    pub window_viewport: Option<Viewport>,
}

/// One command-list slot's composite state. Reuse only after the slot's
/// previous submission completed (its heaps and scratch targets are in use
/// until then), as in `larp-gpu`.
pub struct Composer<D: Device> {
    pipelines: Vec<(Format, D::Pipeline)>,
    ps: ShaderCode<'static>,
    views: Vec<D::DescriptorHeap>,
    samplers: Option<D::DescriptorHeap>,
    scratch: Vec<D::Texture>,
    size: [u32; 2],
}

const SCRATCH: Format = Format::Rgba16Float;

impl<D: Device> Composer<D> {
    pub fn new() -> Self {
        Self::with_pixel_stage(shaders::PLANES_PS)
    }

    /// A composer with another build of the pixel stage (the windy run's
    /// `Fma` vs mul+add variants).
    pub fn with_pixel_stage(ps: ShaderCode<'static>) -> Self {
        Self { pipelines: Vec::new(), ps, views: Vec::new(), samplers: None, scratch: Vec::new(), size: [0, 0] }
    }

    fn pipeline(&mut self, dev: &D, format: Format) -> Result<usize> {
        if let Some(i) = self.pipelines.iter().position(|(f, _)| *f == format) {
            return Ok(i);
        }
        let p = dev.create_graphics_pipeline(&GraphicsDesc {
            vs: shaders::PLANES_VS,
            ps: Some(self.ps),
            topology: Topology::TriangleList,
            cull: Cull::None,
            front_ccw: false,
            depth_clip: true,
            targets: &[ColorTarget { format, blend: None, write_mask: 0xf }],
            depth: None,
            label: "present planes",
        })?;
        self.pipelines.push((format, p));
        Ok(self.pipelines.len() - 1)
    }

    fn prepare(&mut self, dev: &D, list: &mut D::List, size: [u32; 2], overlays: usize) -> Result<()> {
        let draws = overlays.max(1);
        while self.views.len() < draws {
            self.views.push(dev.create_descriptor_heap(DescriptorHeapKind::Resource, 2)?);
        }
        if self.samplers.is_none() {
            let s = dev.create_descriptor_heap(DescriptorHeapKind::Sampler, 1)?;
            // D3D12_FILTER_MIN_MAG_MIP_LINEAR, clamp: the static sampler.
            dev.write_descriptor(&s, 0, View::Sampler(SamplerDesc { filter: Filter::Linear, address: AddressMode::Clamp }));
            self.samplers = Some(s);
        }
        if self.size != size {
            self.scratch.clear();
            self.size = size;
        }
        let targets = overlays.saturating_sub(1).min(2);
        while self.scratch.len() < targets {
            let desc = TextureDesc::d2(SCRATCH, size[0], size[1], TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED);
            let t = dev.create_texture(&desc, larp_rhi::Placement::Committed)?;
            list.barriers(&[], &[], &[whole::<D>(&t, Layout::Undefined, Layout::ShaderResource)]);
            self.scratch.push(t);
        }
        Ok(())
    }

    /// Compose `base` and `overlays` into `back` (in `RenderTarget` layout).
    /// Errors before recording any draw, as `larp-gpu` returns false.
    pub fn record(
        &mut self,
        dev: &D,
        list: &mut D::List,
        back: &D::Texture,
        frame: &Frame,
        base: Plane<'_, D>,
        overlays: &[Plane<'_, D>],
    ) -> Result<()> {
        let size = frame.size;
        if size.contains(&0) || !matches!(frame.output_space, 0 | 1 | 12) {
            bail!("present planes: size {size:?} / output space {}", frame.output_space);
        }
        let last = self.pipeline(dev, frame.format)?;
        let mid = if overlays.len() > 1 { Some(self.pipeline(dev, SCRATCH)?) } else { None };
        self.prepare(dev, list, size, overlays.len())?;
        let output_space = frame.output_space;
        let intermediate_space = u32::from(output_space != 0);
        let draws = overlays.len().max(1);
        for draw in 0..draws {
            let final_draw = draw + 1 == draws;
            let source = if draw == 0 {
                base
            } else {
                Plane {
                    texture: &self.scratch[(draw - 1) % 2],
                    width: size[0],
                    height: size[1],
                    dxgi_format: dxgi::R16G16B16A16_FLOAT,
                    placement: Placement::WHOLE,
                    color_space: Some(intermediate_space),
                }
            };
            let target = if final_draw { back } else { &self.scratch[draw % 2] };
            let pipeline = &self.pipelines[if final_draw { last } else { mid.unwrap_or(last) }].1;
            if !final_draw {
                list.barriers(&[], &[], &[whole::<D>(target, Layout::ShaderResource, Layout::RenderTarget)]);
            }
            let overlay = overlays.get(draw);
            let heap = &self.views[draw];
            dev.write_descriptor(heap, 0, View::SampledTexture { texture: source.texture, mip: 0, mips: 1 });
            match overlay {
                Some(o) => dev.write_descriptor(heap, 1, View::SampledTexture { texture: o.texture, mip: 0, mips: 1 }),
                None => dev.write_descriptor(heap, 1, View::Null),
            }
            let c = constants(
                &source.info(),
                overlay.map(Plane::info).as_ref(),
                if final_draw { output_space } else { intermediate_space },
                if draw == 0 { frame.exposure_mul } else { 1.0 },
                frame.paper_white,
                frame.center_legacy_ui,
                size,
            );
            let viewport = if final_draw { frame.window_viewport } else { None };
            let load = if viewport.is_some() { LoadOp::Clear([0.0, 0.0, 0.0, 1.0]) } else { LoadOp::Load };
            list.begin_render(&RenderDesc {
                colors: &[RenderTarget { texture: target, mip: 0, layer: 0, load, store: true }],
                depth: None,
                width: size[0],
                height: size[1],
            shading_rate_image: None,
            });
            list.set_pipeline(pipeline);
            list.set_descriptor_heaps(heap, self.samplers.as_ref().expect("prepared"));
            list.push(0, &c);
            list.set_viewport(viewport.unwrap_or(Viewport {
                x: 0.0,
                y: 0.0,
                width: size[0] as f32,
                height: size[1] as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }));
            list.set_scissor(Rect { x: 0, y: 0, width: size[0], height: size[1] });
            list.draw(3, 1, 0, 0);
            list.end_render();
            if !final_draw {
                list.barriers(&[], &[], &[whole::<D>(target, Layout::RenderTarget, Layout::ShaderResource)]);
            }
        }
        Ok(())
    }
}

impl<D: Device> Default for Composer<D> {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) fn whole<'a, D: Device>(t: &'a D::Texture, from: Layout, to: Layout) -> TextureBarrier<'a, D> {
    let side = |l: Layout| match l {
        Layout::RenderTarget => (Stage::RENDER_TARGET, Access::RENDER_TARGET),
        Layout::ShaderResource => (Stage::PIXEL_SHADING, Access::SHADER_RESOURCE),
        Layout::CopySource => (Stage::COPY, Access::COPY_SOURCE),
        Layout::CopyDest => (Stage::COPY, Access::COPY_DEST),
        Layout::Undefined => (Stage::NONE, Access::NONE),
        _ => (Stage::ALL, Access::COMMON),
    };
    let (sync_before, access_before) = side(from);
    let (sync_after, access_after) = side(to);
    TextureBarrier {
        sync_before,
        sync_after,
        access_before,
        access_after,
        layout_before: from,
        layout_after: to,
        texture: t,
        range: SubRange::ALL,
        discard: from == Layout::Undefined,
    }
}

/// `larp-gpu` `planes::aspect_viewport_for`, as an `larp-rhi` viewport.
pub fn aspect_viewport_for(buf: [u32; 2], win: [u32; 2]) -> Option<Viewport> {
    if buf[0] == 0 || buf[1] == 0 || win[0] == 0 || win[1] == 0 {
        return None;
    }
    let buf_ar = buf[0] as f32 / buf[1] as f32;
    let win_ar = win[0] as f32 / win[1] as f32;
    if (win_ar - buf_ar).abs() / buf_ar < 0.01 {
        return None;
    }
    let (bw, bh) = (buf[0] as f32, buf[1] as f32);
    let (x, y, width, height) = if win_ar < buf_ar {
        let h = bh * (win_ar / buf_ar);
        (0.0, (bh - h) * 0.5, bw, h)
    } else {
        let w = bw * (buf_ar / win_ar);
        ((bw - w) * 0.5, 0.0, w, bh)
    };
    Some(Viewport { x, y, width, height, min_depth: 0.0, max_depth: 1.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aspect_viewport_matches_16_9_and_letterboxes_16_10_and_21_9() {
        assert!(aspect_viewport_for([3840, 2160], [1920, 1080]).is_none());
        let vp = aspect_viewport_for([3840, 2160], [1920, 1200]).unwrap();
        assert_eq!(vp.x, 0.0);
        assert!((vp.height - 1944.0).abs() < 0.5);
        assert!((vp.y - 108.0).abs() < 0.5);
        let uw = aspect_viewport_for([3840, 2160], [3440, 1440]).unwrap();
        assert_eq!(uw.y, 0.0);
        assert!((uw.width - 2857.67).abs() < 1.0);
    }

    #[test]
    fn legacy_ui_is_pillarboxed_on_21_9() {
        let p = Placement::WHOLE.center_legacy_ui((1920, 1080), (3440, 1440)).unwrap();
        let d = p.dest.unwrap();
        assert_eq!(d[1], 0.0);
        assert_eq!(d[3], 1.0);
        assert!(d[0] > 0.0 && d[2] < 1.0);
    }
}
