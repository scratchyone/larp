//! DLSS Ray Reconstruction's guide conversion on `larp-rhi`: a port of
//! `larp-gpu` `rr::convert::record`. The title's G-buffer targets become
//! RR's linear guides (diffuse albedo, specular albedo, normals + roughness,
//! hit distance). Same FXC program for each of the 24 `Kinds`, same
//! constants, same 8x8 groups, same outputs and layouts.
//!
//! `Kinds::defines` is `larp-gpu/src/rr/convert.rs`'s own text (checked by a test).

use anyhow::Result;
use larp_rhi::*;

use crate::shaders;

pub const NOV: f32 = 0.5;
pub const UNWRITTEN: f32 = 0.5;
pub const HIT_NONE: u32 = 0;
pub const HIT_SIGNED: u32 = 1;
pub const HIT_ABS: u32 = 2;
const GROUP: u32 = 8;
const RING_SLOTS: usize = 32;

/// What the conversion is compiled for (`rr::convert::Kinds`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kinds {
    pub oct24: bool,
    pub rough_channel: u32,
    pub gloss: bool,
    pub specular: u32,
}

impl Kinds {
    pub fn defines(&self) -> String {
        format!(
            "#define OCT24 {}\n#define ROUGH_CHANNEL {}\n#define GLOSS {}\n#define SPECULAR {}\n#define UNWRITTEN {:?}\n#define HIT_ABS {HIT_ABS}\n",
            u32::from(self.oct24),
            self.rough_channel,
            u32::from(self.gloss),
            self.specular,
            UNWRITTEN
        )
    }

    /// Index of the program in [`shaders::RR_CONVERT_CS`].
    pub fn index(&self) -> usize {
        usize::from(self.oct24) * 12 + usize::from(self.rough_channel == 3) * 6 + usize::from(self.gloss) * 3 + self.specular as usize
    }
}

/// The HLSL `larp-gpu` compiles for `kinds` (`Made::new`).
pub fn source(kinds: Kinds) -> String {
    let text = include_str!("../../larp-gpu/src/rr/convert.rs");
    let head = "const SOURCE: &str = r#\"";
    let start = text.find(head).expect("SOURCE") + head.len();
    let len = text[start..].find("\"#;").expect("end");
    format!("{}{}", kinds.defines(), &text[start..start + len])
}

/// One G-buffer input and the format it is read as (typeless backings).
pub struct Input<'a, D: Device> {
    pub texture: &'a D::Texture,
    pub format: Option<Format>,
}

/// The camera (`rr::View`): view-to-world's first three rows and the
/// projection's scale, when known.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub view_to_world: [[f32; 4]; 3],
    pub scale: [f32; 2],
}

/// `rr::convert::constants`.
pub fn constants(render: [u32; 2], view: Option<Camera>, hit: u32) -> [u32; 16] {
    let camera = view.filter(|v| v.scale[0] > 0.0 && v.scale[1] > 0.0);
    let mut words = [render[0], render[1], NOV.to_bits(), u32::from(camera.is_some()), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, hit];
    if let Some(v) = camera {
        for (row, axis) in v.view_to_world.iter().take(3).enumerate() {
            words[4 + row * 4..7 + row * 4].copy_from_slice(&[axis[0], axis[1], axis[2]].map(f32::to_bits));
        }
        (words[7], words[11]) = (v.scale[0].to_bits(), v.scale[1].to_bits());
    }
    words
}

pub struct Convert<D: Device> {
    pipelines: Vec<(Kinds, D::Pipeline)>,
    targets: Option<([u32; 2], [D::Texture; 4], bool)>,
    heaps: Vec<D::DescriptorHeap>,
    samplers: Option<D::DescriptorHeap>,
    next: usize,
}

impl<D: Device> Default for Convert<D> {
    fn default() -> Self {
        Self { pipelines: Vec::new(), targets: None, heaps: Vec::new(), samplers: None, next: 0 }
    }
}

impl<D: Device> Convert<D> {
    /// Records the conversion of `inputs` (albedo, normals, roughness,
    /// specular; `ShaderResource`) and the hit distance (`hit`: texture and
    /// `HIT_SIGNED`/`HIT_ABS`) into our four guides, returned in
    /// `ShaderResource` (RGBA16F ×3, R16F).
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        dev: &D,
        list: &mut D::List,
        render: [u32; 2],
        kinds: Kinds,
        inputs: [Input<'_, D>; 4],
        hit: Option<(&D::Texture, u32)>,
        view: Option<Camera>,
    ) -> Result<&[D::Texture; 4]> {
        let p = match self.pipelines.iter().position(|(k, _)| *k == kinds) {
            Some(p) => p,
            None => {
                let code = shaders::RR_CONVERT_CS[kinds.index()];
                self.pipelines.push((kinds, dev.create_compute_pipeline(&ComputeDesc { code, subgroup: None, label: "rr convert" })?));
                self.pipelines.len() - 1
            }
        };
        if self.samplers.is_none() {
            self.samplers = Some(dev.create_descriptor_heap(DescriptorHeapKind::Sampler, 1)?);
        }
        if self.targets.as_ref().is_none_or(|(s, _, _)| *s != render) {
            let make = |f| {
                dev.create_texture(&TextureDesc::d2(f, render[0], render[1], TextureUsage::STORAGE | TextureUsage::SAMPLED), larp_rhi::Placement::Committed)
            };
            let t = [make(Format::Rgba16Float)?, make(Format::Rgba16Float)?, make(Format::Rgba16Float)?, make(Format::R16Float)?];
            self.targets = Some((render, t, true));
        }
        if self.heaps.len() < RING_SLOTS {
            self.heaps.push(dev.create_descriptor_heap(DescriptorHeapKind::Resource, 5)?);
        }
        let heap = &self.heaps[self.next % self.heaps.len()];
        self.next += 1;
        let (_, outputs, first_use) = self.targets.as_mut().expect("made");
        for (i, input) in inputs.iter().enumerate() {
            dev.write_descriptor(heap, i as u32, View::SampledTexture(TextureView { format: input.format, ..TextureView::mips(input.texture, 0, 1) }));
        }
        match hit {
            Some((t, _)) => dev.write_descriptor(heap, 4, View::SampledTexture(TextureView::mips(t, 0, 1))),
            None => dev.write_descriptor(heap, 4, View::Null),
        }
        for (i, o) in outputs.iter().enumerate() {
            dev.write_descriptor(heap, i as u32, View::StorageTexture(TextureView::target(o, 0, 0)));
        }
        let words = constants(render, view, hit.map_or(HIT_NONE, |(_, kind)| kind));
        let from = if *first_use { Layout::Undefined } else { Layout::ShaderResource };
        *first_use = false;
        let to_uav: Vec<_> = outputs.iter().map(|o| crate::planes::whole::<D>(o, from, Layout::UnorderedAccess)).collect();
        let to_srv: Vec<_> = outputs.iter().map(|o| crate::planes::whole::<D>(o, Layout::UnorderedAccess, Layout::ShaderResource)).collect();
        list.barriers(&[], &[], &to_uav);
        list.set_pipeline(&self.pipelines[p].1);
        list.set_descriptor_heaps(heap, self.samplers.as_ref().expect("made"));
        list.push(0, &words);
        list.dispatch(render[0].div_ceil(GROUP), render[1].div_ceil(GROUP), 1);
        list.barriers(&[], &[], &to_srv);
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defines_constants_and_values_are_larp_gpus() {
        let gpu = include_str!("../../larp-gpu/src/rr/convert.rs");
        let ours = include_str!("rr_convert.rs");
        let item = |text: &str, first: &str| {
            let at = text.find(first).expect(first);
            let end = text[at..].find("\n    }\n").expect("end") + at;
            text[at..end].replace("pub fn", "fn")
        };
        assert_eq!(item(ours, "    pub fn defines(&self)"), item(gpu, "    fn defines(&self)"));
        let body = |text: &str| {
            let at = text.find("fn constants(render").expect("constants");
            let end = text[at..].find("\n}\n").expect("end") + at;
            text[at..end].replace("pub fn", "fn").replace("Option<Camera>", "Option<super::View>")
        };
        assert_eq!(body(ours), body(gpu));
        for line in ["const NOV: f32 = 0.5;", "const UNWRITTEN: f32 = 0.5;", "const HIT_NONE: u32 = 0;", "const HIT_SIGNED: u32 = 1;", "const HIT_ABS: u32 = 2;", "const GROUP: u32 = 8;", "const RING_SLOTS: u32 = 32;"] {
            assert!(gpu.contains(line), "{line}");
        }
        let k = Kinds { oct24: true, rough_channel: 0, gloss: true, specular: 2 };
        assert!(source(k).starts_with("#define OCT24 1\n"));
    }
}
