//! DLSS-G's `UIColorAndAlpha` on `larp-rhi`: a port of `larp-gpu`'s
//! `uicolour::record` (the main pass; `merge`, which folds the layer's own
//! panels in, waits on a raw-buffer SRV view in the trait). Same FXC
//! program, same constants, same 8x8 groups.

use anyhow::{Result, bail};
use larp_rhi::*;

use crate::shaders;

/// Heaps used as a ring, as `larp-gpu`'s 32 tables: each lasts until its
/// list has run.
const TABLES: usize = 32;

pub struct UiColour<D: Device> {
    pipeline: Option<D::Pipeline>,
    heaps: Vec<D::DescriptorHeap>,
    samplers: Option<D::DescriptorHeap>,
    next: usize,
}

impl<D: Device> Default for UiColour<D> {
    fn default() -> Self {
        Self { pipeline: None, heaps: Vec::new(), samplers: None, next: 0 }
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
            dev.write_descriptor(heap, k as u32, View::SampledTexture { texture: t, mip: 0, mips: 1 });
        }
        dev.write_descriptor(heap, 0, View::StorageTexture { texture: output, mip: 0 });
        list.set_pipeline(self.pipeline.as_ref().expect("made"));
        list.set_descriptor_heaps(heap, self.samplers.as_ref().expect("made"));
        list.push(0, &[size[0], size[1], u32::from(under.is_none()), 0]);
        list.dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        Ok(())
    }
}
