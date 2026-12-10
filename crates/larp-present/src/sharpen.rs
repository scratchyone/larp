//! NVIDIA Image Scaling's sharpen-only pass on DLSS's picture, on
//! `larp-rhi`: a port of `larp-gpu` `sharpen::record`. The output is copied
//! into a texture of ours, then NIS reads the copy and writes the output.
//! Same FXC programs (SDR and linear HDR), same constants, same groups.
//!
//! `NISConfig`, `config` and `source` below are `larp-gpu/src/sharpen.rs`'s
//! own text, character for character (checked by a test), so the constants
//! and the HLSL cannot drift from the D3D12 path's.

use anyhow::{Result, bail};
use larp_rhi::*;

use crate::shaders;

const NIS_MAIN: &str = include_str!("../../larp-gpu/src/nis/NIS_Main.hlsl");
const NIS_SCALER: &str = include_str!("../../larp-gpu/src/nis/NIS_Scaler.h");

/// `NISOptimizer` (`NIS_Config.h`) for sharpening alone on NVIDIA's cards:
/// 32 by 32 pixels to a group of 128 threads.
const BLOCK: u32 = 32;
const THREADS: u32 = 128;

/// Heaps used as a ring, as `larp-gpu`'s 32 view pairs.
const RING: usize = 32;

/// `NISConfig` (`NIS_Config.h`), the shader's constants in their order
/// (read by the shader alone, from the bytes).
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Config {
    detect_ratio: f32,
    detect_thres: f32,
    min_contrast_ratio: f32,
    ratio_norm: f32,
    contrast_boost: f32,
    eps: f32,
    sharp_start_y: f32,
    sharp_scale_y: f32,
    sharp_strength_min: f32,
    sharp_strength_scale: f32,
    sharp_limit_min: f32,
    sharp_limit_scale: f32,
    scale: [f32; 2],
    dst_norm: [f32; 2],
    src_norm: [f32; 2],
    input_viewport: [u32; 4],
    output_viewport: [u32; 4],
    reserved: [f32; 2],
}

/// The constants' 32-bit values.
const CONSTANTS: u32 = (size_of::<Config>() / 4) as u32;
const _: () = assert!(CONSTANTS == 28);

/// `NVSharpenUpdateConfig` (`NIS_Config.h`) for the whole of a `width` x
/// `height` texture, sharpness `sharpness`, linear HDR (`hdr`) or SDR.
fn config(sharpness: f32, width: u32, height: u32, hdr: bool) -> Config {
    let slider = sharpness.clamp(0.0, 1.0) - 0.5;
    // Different scales below and above the middle: 0 sharpens nothing, 1
    // not too much.
    let (max_scale, min_scale, limit_scale) = if slider >= 0.0 { (1.25, 1.25, 1.25) } else { (1.75, 1.0, 1.0) };
    let (detect_thres, min_contrast, max_contrast, start_y, end_y) =
        if hdr { (32.0 / 1024.0, 1.5, 5.0, 0.3, 0.5) } else { (64.0 / 1024.0, 2.0, 10.0, 0.45, 0.9) };
    let (strength_min, strength_max, limit_min, limit_max) = if hdr {
        (
            (0.4 + slider * min_scale * 1.1f32).max(0.0),
            2.2 + slider * max_scale * 1.8,
            (0.10 + slider * limit_scale * 0.28f32).max(0.06),
            0.6 + slider * limit_scale * 0.6,
        )
    } else {
        (
            (0.4 + slider * min_scale * 1.2f32).max(0.0),
            1.6 + slider * max_scale * 1.8,
            (0.14 + slider * limit_scale * 0.32f32).max(0.1),
            0.5 + slider * limit_scale * 0.6,
        )
    };
    let norm = [1.0 / width as f32, 1.0 / height as f32];
    Config {
        detect_ratio: 2.0 * 1127.0 / 1024.0,
        detect_thres,
        min_contrast_ratio: min_contrast,
        ratio_norm: 1.0 / (max_contrast - min_contrast),
        contrast_boost: 1.0,
        eps: 1.0 / 255.0,
        sharp_start_y: start_y,
        sharp_scale_y: 1.0 / (end_y - start_y),
        sharp_strength_min: strength_min,
        sharp_strength_scale: strength_max - strength_min,
        sharp_limit_min: limit_min,
        sharp_limit_scale: limit_max - limit_min,
        scale: [1.0, 1.0],
        dst_norm: norm,
        src_norm: norm,
        input_viewport: [0, 0, width, height],
        output_viewport: [0, 0, width, height],
        reserved: [0.0; 2],
    }
}

/// The HLSL `larp-gpu` compiles for a mode (`sharpen::source`).
pub fn source(hdr: bool) -> String {
    let options = format!(
        "#define NIS_SCALER 0\n#define NIS_HDR_MODE {}\n#define NIS_CLAMP_OUTPUT {}\n#define NIS_BLOCK_WIDTH {BLOCK}\n\
         #define NIS_BLOCK_HEIGHT {BLOCK}\n#define NIS_THREAD_GROUP_SIZE {THREADS}\n",
        u8::from(hdr),
        u8::from(!hdr)
    );
    options + &NIS_MAIN.replacen("#include \"NIS_Scaler.h\"", NIS_SCALER, 1)
}

impl Config {
    fn words(&self) -> [u32; CONSTANTS as usize] {
        // SAFETY: 28 plain 32-bit fields, repr(C).
        unsafe { std::mem::transmute_copy(self) }
    }
}

/// `config(..)`'s 28 words, as `larp-gpu` passes them as root constants.
pub(crate) fn config_words(strength: f32, width: u32, height: u32, hdr: bool) -> [u32; CONSTANTS as usize] {
    config(strength, width, height, hdr).words()
}

pub struct Sharpen<D: Device> {
    pipelines: [Option<D::Pipeline>; 2],
    heaps: Vec<D::DescriptorHeap>,
    samplers: Option<D::DescriptorHeap>,
    copy: Option<(D::Texture, TextureDesc)>,
    next: usize,
}

impl<D: Device> Default for Sharpen<D> {
    fn default() -> Self {
        Self { pipelines: [None, None], heaps: Vec::new(), samplers: None, copy: None, next: 0 }
    }
}

impl<D: Device> Sharpen<D> {
    /// Sharpens `output` (a plain 2D texture described by `desc`, in
    /// `UnorderedAccess`, left so) at `strength` (0 to 1, > 0), linear HDR
    /// mode when `hdr`. Our copy lives until the list has run.
    pub fn record(&mut self, dev: &D, list: &mut D::List, output: &D::Texture, desc: &TextureDesc, strength: f32, hdr: bool) -> Result<()> {
        if strength <= 0.0 {
            bail!("sharpening: off");
        }
        let mode = usize::from(hdr);
        if self.pipelines[mode].is_none() {
            let code = if hdr { shaders::NIS_HDR_CS } else { shaders::NIS_SDR_CS };
            self.pipelines[mode] = Some(dev.create_compute_pipeline(&ComputeDesc { code, subgroup: None, label: "nis sharpen" })?);
        }
        if self.samplers.is_none() {
            let s = dev.create_descriptor_heap(DescriptorHeapKind::Sampler, 1)?;
            // D3D12_FILTER_MIN_MAG_MIP_LINEAR, clamp: the static sampler.
            dev.write_descriptor(&s, 0, View::Sampler(SamplerDesc { filter: Filter::Linear, address: AddressMode::Clamp }));
            self.samplers = Some(s);
        }
        let want = TextureDesc { mips: 1, usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST, ..*desc };
        if self.copy.as_ref().is_none_or(|(_, d)| *d != want) {
            let t = dev.create_texture(&want, larp_rhi::Placement::Committed)?;
            list.barriers(&[], &[], &[crate::planes::whole::<D>(&t, Layout::Undefined, Layout::ShaderResource)]);
            self.copy = Some((t, want));
        }
        if self.heaps.len() < RING {
            self.heaps.push(dev.create_descriptor_heap(DescriptorHeapKind::Resource, 1)?);
        }
        let heap = &self.heaps[self.next % self.heaps.len()];
        self.next += 1;
        let (copy, _) = self.copy.as_ref().expect("made");
        let (width, height) = (desc.width, desc.height);
        let constants = config_words(strength, width, height, hdr);
        dev.write_descriptor(heap, 0, View::SampledTexture(TextureView::mips(copy, 0, 1)));
        dev.write_descriptor(heap, 0, View::StorageTexture(TextureView::target(output, 0, 0)));
        let bar = |t, from, to| crate::planes::whole::<D>(t, from, to);
        list.barriers(&[], &[], &[bar(output, Layout::UnorderedAccess, Layout::CopySource), bar(copy, Layout::ShaderResource, Layout::CopyDest)]);
        let region = TexRegion::whole(desc, 0, 0);
        list.copy_texture(output, region, copy, region);
        list.barriers(&[], &[], &[bar(output, Layout::CopySource, Layout::UnorderedAccess), bar(copy, Layout::CopyDest, Layout::ShaderResource)]);
        list.set_pipeline(self.pipelines[mode].as_ref().expect("made"));
        list.set_descriptor_heaps(heap, self.samplers.as_ref().expect("made"));
        list.push(0, &constants);
        list.dispatch(width.div_ceil(BLOCK), height.div_ceil(BLOCK), 1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    /// `larp-gpu`'s text of an item, from its first line to the next `}` or
    /// `const _` line at column 0.
    fn item(text: &str, first: &str) -> String {
        let at = text.find(first).expect(first);
        let mut out = String::new();
        for line in text[at..].lines() {
            out.push_str(line);
            out.push('\n');
            if line == "}" || line.starts_with("const _") {
                break;
            }
        }
        out
    }

    #[test]
    fn nis_config_and_source_are_larp_gpus() {
        let gpu = include_str!("../../larp-gpu/src/sharpen.rs");
        let ours = include_str!("sharpen.rs");
        for first in ["/// `NISConfig`", "/// `NVSharpenUpdateConfig`"] {
            assert_eq!(item(ours, first), item(gpu, first), "{first}");
        }
        assert_eq!(item(ours, "pub fn source(hdr: bool)").replacen("pub fn", "fn", 1), item(gpu, "fn source(hdr: bool)"));
    }
}
