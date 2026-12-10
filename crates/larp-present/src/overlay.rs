//! The layer's panels (F10 menu, the corner's perf panel) blended over the
//! back buffer, on `larp-rhi`: a port of `larp-gpu` `overlay::blend::draw`.
//! Same FXC program (its picture and the frame under it read as raw
//! buffers), same blend state, same constants. The panels' CPU drawing
//! (`overlay/`: font, panels, perf) is API-free and stays where it is.

use anyhow::{Result, bail};
use larp_rhi::*;

use crate::shaders;

/// Heaps used as a ring: a draw's views live until its list has run.
const RING: usize = 16;

pub struct OverlayBlend<D: Device> {
    pipelines: Vec<(Format, D::Pipeline)>,
    heaps: Vec<D::DescriptorHeap>,
    samplers: Option<D::DescriptorHeap>,
    next: usize,
}

impl<D: Device> Default for OverlayBlend<D> {
    fn default() -> Self {
        Self { pipelines: Vec::new(), heaps: Vec::new(), samplers: None, next: 0 }
    }
}

/// Back buffer formats the pass takes (`overlay::blend::takes`).
pub fn takes(format: Format) -> bool {
    matches!(format, Format::Rgba8Unorm | Format::Bgra8Unorm | Format::Rgb10A2Unorm | Format::Rgba16Float)
}

/// One panel picture to blend.
pub struct Picture<'a, D: Device> {
    /// RGBA8 rows `pitch` bytes apart, `size` pixels.
    pub buffer: &'a D::Buffer,
    pub bytes: u64,
    pub pitch: u32,
    pub at: (u32, u32),
    pub size: (u32, u32),
}

impl<D: Device> OverlayBlend<D> {
    fn pipeline(&mut self, dev: &D, format: Format) -> Result<usize> {
        if let Some(i) = self.pipelines.iter().position(|(f, _)| *f == format) {
            return Ok(i);
        }
        let blend = Blend {
            src: BlendFactor::SrcAlpha,
            dst: BlendFactor::InvSrcAlpha,
            op: BlendOp::Add,
            src_alpha: BlendFactor::Zero,
            dst_alpha: BlendFactor::One,
            op_alpha: BlendOp::Add,
        };
        let p = dev.create_graphics_pipeline(&GraphicsDesc {
            vs: shaders::OVERLAY_VS,
            ps: Some(shaders::OVERLAY_PS),
            topology: Topology::TriangleList,
            cull: Cull::None,
            front_ccw: false,
            depth_clip: true,
            targets: &[ColorTarget { format, blend: Some(blend), write_mask: 0x7 }],
            depth: None,
            label: "overlay blend",
        })?;
        self.pipelines.push((format, p));
        Ok(self.pipelines.len() - 1)
    }

    /// Records `picture` blended over `back` (in `CopyDest`, left so), an
    /// output of `width` x `height` in `format`. `hdr` is `hdr::hdr_active()`.
    /// On an HDR10 back buffer, `exact` blends in linear light over a copy of
    /// the frame under the picture: that buffer is returned and must live
    /// until the list has run.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        dev: &D,
        list: &mut D::List,
        back: &D::Texture,
        format: Format,
        (width, height): (u32, u32),
        picture: &Picture<'_, D>,
        exact: bool,
        hdr: bool,
        paper_white: f32,
    ) -> Result<Option<D::Buffer>> {
        let at = picture.at;
        if !takes(format) || at.0 >= width || at.1 >= height {
            bail!("overlay: format {format:?} or place {at:?} not taken");
        }
        let pipeline = self.pipeline(dev, format)?;
        if self.samplers.is_none() {
            self.samplers = Some(dev.create_descriptor_heap(DescriptorHeapKind::Sampler, 1)?);
        }
        if self.heaps.len() < RING {
            self.heaps.push(dev.create_descriptor_heap(DescriptorHeapKind::Resource, 2)?);
        }
        let heap_index = self.next % self.heaps.len();
        self.next += 1;
        let float = format == Format::Rgba16Float;
        let linear = if float && hdr { 2 } else { u32::from(float) };
        let hdr10 = format == Format::Rgb10A2Unorm && hdr;
        let pq = hdr10 && exact;
        let right = (at.0 + picture.size.0).min(width);
        let bottom = (at.1 + picture.size.1).min(height);
        let region = (right - at.0, bottom - at.1);
        let under_pitch = (region.0 * 4).next_multiple_of(256);
        let under = if pq {
            Some(dev.create_buffer(
                &BufferDesc {
                    size: u64::from(under_pitch) * u64::from(region.1),
                    usage: BufferUsage::COPY_DST | BufferUsage::STORAGE,
                    mem: MemKind::Device,
                },
                larp_rhi::Placement::Committed,
            )?)
        } else {
            None
        };
        let words = [
            at.0,
            at.1,
            picture.pitch,
            linear,
            picture.size.0.max(1),
            picture.size.1.max(1),
            if pq { 1 } else if hdr10 { 2 } else { 0 },
            paper_white.to_bits(),
            under_pitch,
        ];
        let heap = &self.heaps[heap_index];
        dev.write_descriptor(heap, 0, View::StorageBuffer { buffer: picture.buffer, offset: 0, size: picture.bytes });
        match &under {
            Some(u) => dev.write_descriptor(
                heap,
                1,
                View::StorageBuffer { buffer: u, offset: 0, size: u64::from(under_pitch) * u64::from(region.1) },
            ),
            None => dev.write_descriptor(heap, 1, View::StorageBuffer { buffer: picture.buffer, offset: 0, size: picture.bytes }),
        }
        let bar = |t, from, to| crate::planes::whole::<D>(t, from, to);
        if let Some(u) = &under {
            list.barriers(&[], &[], &[bar(back, Layout::CopyDest, Layout::CopySource)]);
            list.copy_texture_to_buffer(
                back,
                TexRegion { plane: 0, mip: 0, layer: 0, x: at.0, y: at.1, z: 0, width: region.0, height: region.1, depth: 1 },
                u,
                BufferLayout { offset: 0, row_pitch: under_pitch, rows: region.1 },
            );
            list.barriers(
                &[GlobalBarrier {
                    sync_before: Stage::COPY,
                    sync_after: Stage::PIXEL_SHADING,
                    access_before: Access::COPY_DEST,
                    access_after: Access::SHADER_RESOURCE,
                }],
                &[],
                &[bar(back, Layout::CopySource, Layout::RenderTarget)],
            );
        } else {
            list.barriers(&[], &[], &[bar(back, Layout::CopyDest, Layout::RenderTarget)]);
        }
        list.begin_render(&RenderDesc {
            colors: &[RenderTarget { view: TextureView::target(back, 0, 0), load: LoadOp::Load, store: true }],
            depth: None,
            width,
            height,
            shading_rate_image: None,
        });
        list.set_pipeline(&self.pipelines[pipeline].1);
        list.set_descriptor_heaps(heap, self.samplers.as_ref().expect("made"));
        list.push(0, &words);
        list.set_viewport(Viewport { x: 0.0, y: 0.0, width: width as f32, height: height as f32, min_depth: 0.0, max_depth: 1.0 });
        list.set_scissor(Rect { x: at.0 as i32, y: at.1 as i32, width: region.0, height: region.1 });
        list.draw(3, 1, 0, 0);
        list.end_render();
        list.barriers(&[], &[], &[bar(back, Layout::RenderTarget, Layout::CopyDest)]);
        Ok(under)
    }
}
