//! The layer's own frame generation (MVFG) on `larp-rhi`: a port of
//! `larp-gpu` `mvfg::Context::{make, generate}` and `mvfg::interface`. Same
//! FXC programs (one per PASS), same constants, same dispatch order and
//! sizes, same history copies.
//!
//! `Constants` is `larp-gpu/src/mvfg.rs`'s own text (checked by a test).

use anyhow::{Result, bail};
use larp_rhi::*;

use crate::shaders;

/// The most frames generated to one of the title's.
pub const MOST: u32 = 5;
/// Pyramid levels below the render size (7 textures in all).
const LEVELS: usize = 6;
/// Heaps used as a ring, as `larp-gpu`'s 96 tables.
const TABLES: usize = 96;
const CONSTANTS: u32 = 16;

const CLEAR: usize = 0;
const PREP: usize = 1;
const KEYS: usize = 2;
const SCATTER: usize = 3;
const DOWN: usize = 4;
const UP: usize = 5;
const RESOLVE: usize = 6;
const INTERFACE: usize = 7;
const PASSES: usize = 8;

const F_DEPTH_INVERTED: u32 = 1;
const F_HDR: u32 = 2;
const F_SHOW_B: u32 = 4;
const F_PQ: u32 = 512;

/// `mvfg::color_flags`, by the colour space's number.
pub(crate) fn color_flags(color_space: u32) -> u32 {
    match color_space {
        1 => F_HDR,
        12 => F_PQ,
        _ => 0,
    }
}

/// `mvfg::switches`: `LARP_MVFG_OFF`'s rules off, as flag bits.
pub fn switches() -> u32 {
    let Ok(list) = std::env::var("LARP_MVFG_OFF") else { return 0 };
    let mut flags = 0;
    for name in list.split(',').map(str::trim) {
        flags |= match name {
            "nogap" => 8,
            "noedge" => 16,
            "noshade" => 32,
            "nocore" => 64,
            "noboth" => 128,
            "mvflip" => 256,
            "nofringe" => 0x8000_0000,
            _ => 0,
        };
    }
    flags
}

/// `Constants` in the shader.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Constants {
    rsz: [u32; 2],
    rsz_a: [u32; 2],
    osz: [u32; 2],
    vscale: [f32; 2],
    vscale_a: [f32; 2],
    t: f32,
    level: u32,
    flags: u32,
    near: f32,
    far: f32,
    pad: u32,
}
const _: () = assert!(size_of::<Constants>() == CONSTANTS as usize * 4);

impl Constants {
    pub(crate) fn words(&self) -> [u32; CONSTANTS as usize] {
        // SAFETY: 16 plain 32-bit fields, repr(C).
        unsafe { std::mem::transmute_copy(self) }
    }
}

/// The constants of one dispatch, as `generate` makes them.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn constants(render: [u32; 2], a_render: [u32; 2], size: [u32; 2], scale: [f32; 2], a_scale: [f32; 2], t: f32, level: u32, flags: u32, planes: [f32; 2]) -> [u32; 16] {
    Constants { rsz: [render[0].max(1), render[1].max(1)], rsz_a: [a_render[0].max(1), a_render[1].max(1)], osz: size, vscale: scale, vscale_a: a_scale, t, level, flags, near: planes[0], far: planes[1], pad: 0 }.words()
}

/// The interface pass's constants (`mvfg::interface`).
#[cfg(windows)]
pub(crate) fn interface_constants(size: [u32; 2], color_space: u32) -> [u32; 16] {
    Constants { osz: size, flags: color_flags(color_space), ..Default::default() }.words()
}

/// The HLSL `larp-gpu` compiles for a pass (`mvfg::compile`).
pub fn source(pass: usize) -> String {
    const SOURCE: &str = include_str!("../../larp-gpu/src/mvfg.hlsl");
    format!("#define PASS {pass}\n{SOURCE}")
}

/// One texture and what it is.
pub struct Tex<'a, D: Device> {
    pub texture: &'a D::Texture,
    pub desc: TextureDesc,
}

/// What one generation is given (`mvfg::Frame`). Inputs in `ShaderResource`,
/// outputs in `UnorderedAccess`; each left as it was.
pub struct Frame<'a, D: Device> {
    pub depth: Tex<'a, D>,
    pub vectors: Tex<'a, D>,
    pub picture: &'a D::Texture,
    pub outputs: &'a [&'a D::Texture],
    pub size: [u32; 2],
    pub format: Format,
    pub color_space: u32,
    pub render: [u32; 2],
    pub vectors_scale: [f32; 2],
    pub planes: [f32; 2],
    pub depth_inverted: bool,
    pub reset: bool,
}

struct History<D: Device> {
    picture: D::Texture,
    depth: Option<(D::Texture, TextureDesc)>,
    vectors: Option<(D::Texture, TextureDesc)>,
    render: [u32; 2],
    vectors_scale: [f32; 2],
    valid: bool,
}

/// A generation context for pictures of one size and format.
pub struct Context<D: Device> {
    size: [u32; 2],
    format: Format,
    render: [u32; 2],
    dilated: D::Texture,
    keys: D::Buffer,
    keys_bytes: u64,
    levels: Vec<D::Texture>,
    level_size: Vec<[u32; 2]>,
    history: History<D>,
    pipelines: Vec<D::Pipeline>,
    heaps: Vec<D::DescriptorHeap>,
    samplers: D::DescriptorHeap,
    next: usize,
}

fn uav_all() -> GlobalBarrier {
    GlobalBarrier {
        sync_before: Stage::COMPUTE_SHADING,
        sync_after: Stage::COMPUTE_SHADING,
        access_before: Access::UNORDERED_ACCESS,
        access_after: Access::UNORDERED_ACCESS,
    }
}

fn bar<D: Device>(t: &D::Texture, from: Layout, to: Layout) -> TextureBarrier<'_, D> {
    crate::planes::whole::<D>(t, from, to)
}

/// The pipelines of the eight passes and the sampler heap (`mvfg::Shared`).
fn shared<D: Device>(dev: &D) -> Result<(Vec<D::Pipeline>, D::DescriptorHeap)> {
    let pipelines = (0..PASSES)
        .map(|pass| dev.create_compute_pipeline(&ComputeDesc { code: shaders::MVFG_CS[pass], subgroup: None, label: "mvfg" }))
        .collect::<Result<Vec<_>>>()?;
    let samplers = dev.create_descriptor_heap(DescriptorHeapKind::Sampler, 1)?;
    dev.write_descriptor(&samplers, 0, View::Sampler(SamplerDesc { filter: Filter::Linear, address: AddressMode::Clamp }));
    Ok((pipelines, samplers))
}

impl<D: Device> Context<D> {
    /// `mvfg::Context::make`. Records the new textures' first layouts on `list`.
    pub fn make(dev: &D, list: &mut D::List, size: [u32; 2], format: Format, render: [u32; 2]) -> Result<Self> {
        let (pipelines, samplers) = shared(dev)?;
        let mut storage = |s: [u32; 2]| -> Result<D::Texture> {
            let t = dev.create_texture(
                &TextureDesc::d2(Format::Rgba16Float, s[0].max(1), s[1].max(1), TextureUsage::STORAGE),
                larp_rhi::Placement::Committed,
            )?;
            list.barriers(&[], &[], &[bar::<D>(&t, Layout::Undefined, Layout::UnorderedAccess)]);
            Ok(t)
        };
        let dilated = storage(render)?;
        let elements = u64::from(render[0].max(1)) * u64::from(render[1].max(1));
        let keys = dev.create_buffer(
            &BufferDesc { size: elements * 4, usage: BufferUsage::STORAGE, mem: MemKind::Device },
            larp_rhi::Placement::Committed,
        )?;
        let mut levels = Vec::with_capacity(LEVELS + 1);
        let mut level_size = Vec::with_capacity(LEVELS + 1);
        let mut s = render;
        for l in 0..=LEVELS {
            if l > 0 {
                s = [s[0].div_ceil(2).max(1), s[1].div_ceil(2).max(1)];
            }
            levels.push(storage(s)?);
            level_size.push(s);
        }
        let picture = dev.create_texture(
            &TextureDesc::d2(format, size[0].max(1), size[1].max(1), TextureUsage::SAMPLED | TextureUsage::COPY_DST),
            larp_rhi::Placement::Committed,
        )?;
        list.barriers(&[], &[], &[bar::<D>(&picture, Layout::Undefined, Layout::ShaderResource)]);
        Ok(Self {
            size,
            format,
            render,
            dilated,
            keys,
            keys_bytes: elements * 4,
            levels,
            level_size,
            history: History { picture, depth: None, vectors: None, render: [0, 0], vectors_scale: [0.0, 0.0], valid: false },
            pipelines,
            heaps: Vec::new(),
            samplers,
            next: 0,
        })
    }

    fn heap(&mut self, dev: &D) -> Result<usize> {
        if self.heaps.len() < TABLES {
            self.heaps.push(dev.create_descriptor_heap(DescriptorHeapKind::Resource, 16)?);
        }
        let i = self.next % self.heaps.len();
        self.next += 1;
        Ok(i)
    }

    /// `mvfg::Context::generate`: `f.outputs.len()` frames between the
    /// frame before and `f`'s picture, at even steps.
    pub fn generate(&mut self, dev: &D, list: &mut D::List, f: &Frame<'_, D>) -> Result<()> {
        if f.size != self.size || f.format != self.format || f.render[0] > self.render[0] || f.render[1] > self.render[1] {
            bail!("the frame does not fit the context");
        }
        let count = f.outputs.len().min(MOST as usize);
        if count == 0 {
            return Ok(());
        }
        let like = |d: &TextureDesc| TextureDesc { usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST, ..*d };
        let fits = |ours: &Option<(D::Texture, TextureDesc)>, theirs: &TextureDesc| {
            ours.as_ref().is_some_and(|(_, d)| (d.width, d.height, d.format) == (theirs.width, theirs.height, theirs.format))
        };
        if !fits(&self.history.depth, &f.depth.desc) || !fits(&self.history.vectors, &f.vectors.desc) {
            let make = |d: &TextureDesc, list: &mut D::List| -> Result<(D::Texture, TextureDesc)> {
                let d = like(d);
                let t = dev.create_texture(&d, larp_rhi::Placement::Committed)?;
                list.barriers(&[], &[], &[bar::<D>(&t, Layout::Undefined, Layout::ShaderResource)]);
                Ok((t, d))
            };
            self.history.depth = Some(make(&f.depth.desc, list)?);
            self.history.vectors = Some(make(&f.vectors.desc, list)?);
            self.history.valid = false;
        }
        let show_b = !self.history.valid || f.reset;
        let mut flags = switches() | color_flags(f.color_space);
        if f.depth_inverted {
            flags |= F_DEPTH_INVERTED;
        }
        if show_b {
            flags |= F_SHOW_B;
        }
        let a_render = if self.history.valid { self.history.render } else { f.render };
        let a_scale = if self.history.valid { self.history.vectors_scale } else { f.vectors_scale };
        let base = Constants {
            rsz: [f.render[0].max(1), f.render[1].max(1)],
            rsz_a: [a_render[0].max(1), a_render[1].max(1)],
            osz: f.size,
            vscale: f.vectors_scale,
            vscale_a: a_scale,
            t: 0.5,
            level: 0,
            flags,
            near: f.planes[0],
            far: f.planes[1],
            pad: 0,
        };
        let mut tables = Vec::with_capacity(count);
        for k in 0..count {
            let i = self.heap(dev)?;
            let heap = &self.heaps[i];
            let (depth_a, vectors_a) = (&self.history.depth.as_ref().expect("made").0, &self.history.vectors.as_ref().expect("made").0);
            let sampled = |slot, t| dev.write_descriptor(heap, slot, View::SampledTexture(TextureView::mips(t, 0, 1)));
            sampled(0, &self.history.picture);
            sampled(1, f.picture);
            sampled(2, f.depth.texture);
            sampled(3, f.vectors.texture);
            sampled(4, depth_a);
            sampled(5, vectors_a);
            dev.write_descriptor(heap, 0, View::StorageTexture(TextureView::target(&self.dilated, 0, 0)));
            dev.write_descriptor(heap, 1, View::StorageBuffer { buffer: &self.keys, offset: 0, size: self.keys_bytes });
            for (l, level) in self.levels.iter().enumerate() {
                dev.write_descriptor(heap, 2 + l as u32, View::StorageTexture(TextureView::target(level, 0, 0)));
            }
            dev.write_descriptor(heap, 9, View::StorageTexture(TextureView::target(f.outputs[k], 0, 0)));
            tables.push(i);
        }
        let groups = |s: [u32; 2]| (s[0].div_ceil(8), s[1].div_ceil(8));
        let pipelines = &self.pipelines;
        let heaps = &self.heaps;
        let samplers = &self.samplers;
        let dispatch = |list: &mut D::List, pass: usize, table: usize, c: &Constants, size: [u32; 2]| {
            list.set_pipeline(&pipelines[pass]);
            list.set_descriptor_heaps(&heaps[table], samplers);
            list.push(0, &c.words());
            let (x, y) = groups(size);
            list.dispatch(x, y, 1);
            list.barriers(&[uav_all()], &[], &[]);
        };
        if !show_b {
            dispatch(list, PREP, tables[0], &base, f.render);
        }
        for (k, &table) in tables.iter().enumerate() {
            let mut c = base;
            c.t = (k + 1) as f32 / (count + 1) as f32;
            if !show_b {
                dispatch(list, CLEAR, table, &c, f.render);
                dispatch(list, KEYS, table, &c, f.render);
                dispatch(list, SCATTER, table, &c, f.render);
                for l in 0..LEVELS {
                    c.level = l as u32;
                    dispatch(list, DOWN, table, &c, self.level_size[l + 1]);
                }
                for l in (0..LEVELS).rev() {
                    c.level = l as u32;
                    dispatch(list, UP, table, &c, self.level_size[l]);
                }
                c.level = 0;
            }
            dispatch(list, RESOLVE, table, &c, f.size);
        }
        let (depth_a, vectors_a) = (&self.history.depth.as_ref().expect("made"), &self.history.vectors.as_ref().expect("made"));
        let copy = |list: &mut D::List, from: &D::Texture, to: &D::Texture, desc: &TextureDesc| {
            list.barriers(&[], &[], &[bar::<D>(from, Layout::ShaderResource, Layout::CopySource), bar::<D>(to, Layout::ShaderResource, Layout::CopyDest)]);
            let r = TexRegion::whole(desc, 0, 0);
            list.copy_texture(from, r, to, r);
            list.barriers(&[], &[], &[bar::<D>(from, Layout::CopySource, Layout::ShaderResource), bar::<D>(to, Layout::CopyDest, Layout::ShaderResource)]);
        };
        let picture_desc = TextureDesc::d2(self.format, self.size[0].max(1), self.size[1].max(1), TextureUsage::SAMPLED);
        copy(list, f.picture, &self.history.picture, &picture_desc);
        copy(list, f.depth.texture, &depth_a.0, &depth_a.1);
        copy(list, f.vectors.texture, &vectors_a.0, &vectors_a.1);
        self.history.render = f.render;
        self.history.vectors_scale = f.vectors_scale;
        self.history.valid = true;
        Ok(())
    }

    /// `mvfg::interface`: the title's interface (where `picture` and
    /// `hudless` differ) put back, unmoved, over generated `outputs`.
    #[allow(clippy::too_many_arguments)]
    pub fn interface(&mut self, dev: &D, list: &mut D::List, picture: &D::Texture, hudless: &D::Texture, outputs: &[&D::Texture], size: [u32; 2], color_space: u32) -> Result<()> {
        if outputs.is_empty() {
            return Ok(());
        }
        let c = Constants { osz: size, flags: color_flags(color_space), ..Default::default() };
        let mut tables = Vec::with_capacity(outputs.len());
        for output in outputs {
            let i = self.heap(dev)?;
            let heap = &self.heaps[i];
            dev.write_descriptor(heap, 0, View::SampledTexture(TextureView::mips(picture, 0, 1)));
            dev.write_descriptor(heap, 1, View::SampledTexture(TextureView::mips(hudless, 0, 1)));
            dev.write_descriptor(heap, 9, View::StorageTexture(TextureView::target(*output, 0, 0)));
            tables.push(i);
        }
        list.barriers(&[uav_all()], &[], &[]);
        list.set_pipeline(&self.pipelines[INTERFACE]);
        for i in tables {
            list.set_descriptor_heaps(&self.heaps[i], &self.samplers);
            list.push(0, &c.words());
            list.dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
        list.barriers(&[uav_all()], &[], &[]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn constants_and_source_are_larp_gpus() {
        let gpu = include_str!("../../larp-gpu/src/mvfg.rs");
        let ours = include_str!("mvfg.rs");
        let item = |text: &str| {
            let at = text.find("/// `Constants` in the shader.").expect("Constants");
            let end = text[at..].find("const _: ()").expect("assert") + at;
            text[at..end].to_owned()
        };
        assert_eq!(item(ours), item(gpu));
        assert!(gpu.contains("let source = format!(\"#define PASS {pass}\\n{SOURCE}\");"));
        assert!(gpu.contains("const SOURCE: &str = include_str!(\"mvfg.hlsl\");"));
        for (k, v) in [("CLEAR", 0), ("PREP", 1), ("KEYS", 2), ("SCATTER", 3), ("DOWN", 4), ("UP", 5), ("RESOLVE", 6), ("INTERFACE", 7), ("LEVELS", 6)] {
            assert!(gpu.contains(&format!("const {k}: usize = {v};")), "{k}");
        }
        assert!(gpu.contains("const TABLES: u32 = 96;") && gpu.contains("pub(crate) const MOST: u32 = 5;"));
    }
}
