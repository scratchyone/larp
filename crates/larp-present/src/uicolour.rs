//! DLSS-G's `UIColorAndAlpha` on `larp-rhi`: a port of `larp-gpu`'s
//! `uicolour::record` and `uicolour::merge` (the layer's own panels folded
//! into the interface). Same FXC programs, same constants, same 8x8 groups.

use anyhow::{Result, bail};
use larp_rhi::*;

use crate::shaders;

/// Heaps used as a ring, as `larp-gpu`'s 32 tables: each lasts until its
/// list has run.
const TABLES: usize = 32;

/// One of the layer's panels on the back buffer (`overlay::Placed`).
pub struct Panel<'a, D: Device> {
    pub at: (u32, u32),
    pub size: (u32, u32),
    /// Its picture's RGBA8 rows (`bytes` long, `pitch` apart), read for
    /// alpha; `None`: a copied panel, opaque over all its rectangle.
    pub alpha: Option<(&'a D::Buffer, u64, u32)>,
}

/// `uicolour::clipped`.
fn clipped(at: (u32, u32), size: (u32, u32), output: [u32; 2]) -> Option<(u32, u32, u32, u32)> {
    let wide = size.0.min(output[0].checked_sub(at.0)?);
    let high = size.1.min(output[1].checked_sub(at.1)?);
    (wide > 0 && high > 0).then_some((at.0, at.1, wide, high))
}

pub struct UiColour<D: Device> {
    merge: Option<D::Pipeline>,
    pipeline: Option<D::Pipeline>,
    heaps: Vec<D::DescriptorHeap>,
    samplers: Option<D::DescriptorHeap>,
    next: usize,
}

impl<D: Device> Default for UiColour<D> {
    fn default() -> Self {
        Self { merge: None, pipeline: None, heaps: Vec::new(), samplers: None, next: 0 }
    }
}

impl<D: Device> UiColour<D> {
    /// `output` (`R16G16B16A16_FLOAT`, `UnorderedAccess`) gets the interface:
    /// `max(shown - under * bare, 0), 1 - under`, or zero where the frame drew
    /// no interface composite (`under` is `None`). `shown`, `bare`, `under`
    /// are in `ShaderResource` and all of `size`.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        dev: &D,
        list: &mut D::List,
        size: [u32; 2],
        shown: (&D::Texture, [u32; 2]),
        bare: (&D::Texture, [u32; 2]),
        under: Option<(&D::Texture, [u32; 2])>,
        output: &D::Texture,
    ) -> Result<()> {
        let pictures = [shown, bare, under.unwrap_or(shown)];
        if pictures.iter().any(|p| p.1 != size) {
            bail!("frame generation: the interface's pictures are not of the back buffer's size");
        }
        if self.pipeline.is_none() {
            self.pipeline = Some(dev.create_compute_pipeline(&ComputeDesc {
                code: shaders::UICOLOUR_CS,
                subgroup: None,
                label: "uicolour",
            })?);
            self.samplers = Some(dev.create_descriptor_heap(DescriptorHeapKind::Sampler, 1)?);
        }
        if self.heaps.len() < TABLES {
            self.heaps.push(dev.create_descriptor_heap(DescriptorHeapKind::Resource, 3)?);
        }
        let heap = &self.heaps[self.next % self.heaps.len()];
        self.next += 1;
        for (k, (t, _)) in pictures.iter().enumerate() {
            dev.write_descriptor(heap, k as u32, View::SampledTexture(TextureView::mips(*t, 0, 1)));
        }
        dev.write_descriptor(heap, 0, View::StorageTexture(TextureView::target(output, 0, 0)));
        list.set_pipeline(self.pipeline.as_ref().expect("made"));
        list.set_descriptor_heaps(heap, self.samplers.as_ref().expect("made"));
        list.push(0, &[size[0], size[1], u32::from(under.is_none()), 0]);
        list.dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        Ok(())
    }

    /// `uicolour::merge`: each panel's rectangle of `output` (the interface
    /// made by [`Self::record`], `UnorderedAccess`) takes the panel: alpha
    /// `over + (1 - over) * title`, colour `final - (1 - alpha) * bare`.
    /// `final_` is the back buffer with the panels on it, `bare` the frame
    /// without the interface, both `ShaderResource` and of `size`.
    #[allow(clippy::too_many_arguments)]
    pub fn merge(
        &mut self,
        dev: &D,
        list: &mut D::List,
        size: [u32; 2],
        final_: (&D::Texture, [u32; 2]),
        bare: (&D::Texture, [u32; 2]),
        output: &D::Texture,
        panels: &[Panel<'_, D>],
    ) -> Result<()> {
        let rects: Vec<_> = panels.iter().filter_map(|p| clipped(p.at, p.size, size).map(|r| (r, p))).collect();
        if rects.is_empty() {
            bail!("frame generation: no panel inside the output");
        }
        if final_.1 != size || bare.1 != size {
            bail!("frame generation: the panels' pictures are not of the back buffer's size");
        }
        if self.merge.is_none() {
            self.merge = Some(dev.create_compute_pipeline(&ComputeDesc { code: shaders::UICOLOUR_MERGE_CS, subgroup: None, label: "uicolour merge" })?);
        }
        if self.samplers.is_none() {
            self.samplers = Some(dev.create_descriptor_heap(DescriptorHeapKind::Sampler, 1)?);
        }
        list.set_pipeline(self.merge.as_ref().expect("made"));
        for (k, ((left, top, wide, high), p)) in rects.into_iter().enumerate() {
            if self.heaps.len() < TABLES {
                self.heaps.push(dev.create_descriptor_heap(DescriptorHeapKind::Resource, 3)?);
            }
            let heap = &self.heaps[self.next % self.heaps.len()];
            self.next += 1;
            dev.write_descriptor(heap, 0, View::SampledTexture(TextureView::mips(final_.0, 0, 1)));
            dev.write_descriptor(heap, 1, View::SampledTexture(TextureView::mips(bare.0, 0, 1)));
            match p.alpha {
                Some((buffer, bytes, _)) => dev.write_descriptor(heap, 2, View::StorageBuffer { buffer, offset: 0, size: bytes }),
                None => dev.write_descriptor(heap, 2, View::Null),
            }
            dev.write_descriptor(heap, 0, View::StorageTexture(TextureView::target(output, 0, 0)));
            let pitch = p.alpha.map_or(0, |(_, _, pitch)| pitch);
            if k > 0 {
                list.barriers(
                    &[GlobalBarrier {
                        sync_before: Stage::COMPUTE_SHADING,
                        sync_after: Stage::COMPUTE_SHADING,
                        access_before: Access::UNORDERED_ACCESS,
                        access_after: Access::UNORDERED_ACCESS,
                    }],
                    &[],
                    &[],
                );
            }
            list.set_descriptor_heaps(heap, self.samplers.as_ref().expect("made"));
            list.push(0, &[left, top, wide, high, pitch, u32::from(p.alpha.is_none()), 0, 0]);
            list.dispatch(wide.div_ceil(8), high.div_ceil(8), 1);
        }
        Ok(())
    }
}
