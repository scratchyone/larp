//! D3D12 pipeline-state stream subobjects (the bytes larp hands `CreatePipelineState`, and that
//! its probe pack records) decoded to plain values, and the keys that let the Vulkan side make
//! each stage, GPL part and whole pipeline once.

use ash::vk;

/// A stable 64-bit key over byte strings (blake3, so it can name files across runs).
pub fn key(parts: &[&[u8]]) -> u64 {
    let mut h = blake3::Hasher::new();
    for p in parts {
        h.update(&(p.len() as u64).to_le_bytes());
        h.update(p);
    }
    u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
}

// D3D12_PIPELINE_STATE_SUBOBJECT_TYPE
pub const VS: i32 = 1;
pub const PS: i32 = 2;
pub const DS: i32 = 3;
pub const HS: i32 = 4;
pub const GS: i32 = 5;
pub const CS: i32 = 6;
pub const BLEND: i32 = 8;
pub const SAMPLE_MASK: i32 = 9;
pub const RASTERIZER: i32 = 10;
pub const DEPTH_STENCIL: i32 = 11;
pub const INPUT_LAYOUT: i32 = 12;
pub const IB_STRIP_CUT: i32 = 13;
pub const TOPOLOGY: i32 = 14;
pub const RT_FORMATS: i32 = 15;
pub const DS_FORMAT: i32 = 16;
pub const SAMPLE_DESC: i32 = 17;
pub const DEPTH_STENCIL1: i32 = 21;
pub const AS: i32 = 24;
pub const MS: i32 = 25;

pub fn is_shader(kind: i32) -> bool {
    matches!(kind, VS | PS | DS | HS | GS | CS | AS | MS)
}

pub fn words(d: &[u8]) -> Vec<u32> {
    d.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[derive(Clone, Copy, Default, Debug)]
pub struct RtBlend {
    pub enable: bool,
    pub logic: bool,
    pub src: u32,
    pub dst: u32,
    pub op: u32,
    pub src_a: u32,
    pub dst_a: u32,
    pub op_a: u32,
    pub logic_op: u32,
    pub mask: u32,
}

#[derive(Clone, Default, Debug)]
pub struct Blend {
    pub alpha_to_coverage: bool,
    pub independent: bool,
    pub rt: [RtBlend; 8],
}

pub fn blend(d: &[u8]) -> Blend {
    let w = words(d);
    let mut b = Blend { alpha_to_coverage: w.first() == Some(&1), independent: w.get(1) == Some(&1), ..Default::default() };
    for i in 0..8 {
        let at = 2 + i * 10;
        if w.len() < at + 10 {
            break;
        }
        let r = &w[at..at + 10];
        b.rt[i] = RtBlend {
            enable: r[0] != 0,
            logic: r[1] != 0,
            src: r[2],
            dst: r[3],
            op: r[4],
            src_a: r[5],
            dst_a: r[6],
            op_a: r[7],
            logic_op: r[8],
            mask: r[9] & 0xF,
        };
    }
    if !b.independent {
        for i in 1..8 {
            b.rt[i] = b.rt[0];
        }
    }
    b
}

#[derive(Clone, Debug)]
pub struct Raster {
    pub fill: u32,
    pub cull: u32,
    pub front_ccw: bool,
    pub bias: i32,
    pub bias_clamp: f32,
    pub slope: f32,
    pub clip: bool,
}

impl Default for Raster {
    fn default() -> Raster {
        Raster { fill: 3, cull: 3, front_ccw: false, bias: 0, bias_clamp: 0.0, slope: 0.0, clip: true }
    }
}

pub fn raster(d: &[u8]) -> Raster {
    let w = words(d);
    if w.len() < 7 {
        return Raster::default();
    }
    Raster {
        fill: w[0],
        cull: w[1],
        front_ccw: w[2] != 0,
        bias: w[3] as i32,
        bias_clamp: f32::from_bits(w[4]),
        slope: f32::from_bits(w[5]),
        clip: w[6] != 0,
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct StencilFace {
    pub fail: u32,
    pub depth_fail: u32,
    pub pass: u32,
    pub func: u32,
}

#[derive(Clone, Default, Debug)]
pub struct Depth {
    pub enable: bool,
    pub write: bool,
    pub func: u32,
    pub stencil: bool,
    pub read_mask: u32,
    pub write_mask: u32,
    pub front: StencilFace,
    pub back: StencilFace,
    pub bounds: bool,
}

pub fn depth(d: &[u8], with_bounds: bool) -> Depth {
    let w = words(d);
    if w.len() < 13 {
        return Depth::default();
    }
    let face = |a: usize| StencilFace { fail: w[a], depth_fail: w[a + 1], pass: w[a + 2], func: w[a + 3] };
    Depth {
        enable: w[0] != 0,
        write: w[1] != 0,
        func: w[2],
        stencil: w[3] != 0,
        read_mask: w[4] & 0xFF,
        write_mask: (w[4] >> 8) & 0xFF,
        front: face(5),
        back: face(9),
        bounds: with_bounds && w.get(13).is_some_and(|&v| v != 0),
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Element {
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    pub instance: bool,
    pub step: u32,
}

pub fn input_layout(d: &[u8]) -> Vec<Element> {
    let mut at = 0usize;
    let n = u32_of(d, 0);
    at += 4;
    let mut out = Vec::new();
    for _ in 0..n {
        let len = match d.get(at..at + 4) {
            Some(b) => u32::from_le_bytes(b.try_into().unwrap()) as usize,
            None => break,
        };
        at += 4 + len;
        let Some(fb) = d.get(at..at + 24) else { break };
        at += 24;
        let f = words(fb);
        out.push(Element { format: f[1], slot: f[2], offset: f[3], instance: f[4] == 1, step: f[5] });
    }
    out
}

/// The input layout's (semantic name, semantic index) per element, in element order.
pub fn semantics(d: &[u8]) -> Vec<(String, u32)> {
    let mut at = 4usize;
    let mut out = Vec::new();
    for _ in 0..u32_of(d, 0) {
        let Some(len) = d.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize) else { break };
        let Some(name) = d.get(at + 4..at + 4 + len) else { break };
        at += 4 + len;
        let Some(f) = d.get(at..at + 24) else { break };
        at += 24;
        out.push((String::from_utf8_lossy(name).into_owned(), u32::from_le_bytes(f[0..4].try_into().unwrap())));
    }
    out
}

pub fn u32_of(d: &[u8], at: usize) -> u32 {
    d.get(at * 4..at * 4 + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
}


/// D3D12 stage subobject kind to its Vulkan stage.
pub fn stage_of(kind: i32) -> Option<vk::ShaderStageFlags> {
    Some(match kind {
        VS => vk::ShaderStageFlags::VERTEX,
        PS => vk::ShaderStageFlags::FRAGMENT,
        DS => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        HS => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        GS => vk::ShaderStageFlags::GEOMETRY,
        CS => vk::ShaderStageFlags::COMPUTE,
        AS => vk::ShaderStageFlags::TASK_EXT,
        MS => vk::ShaderStageFlags::MESH_EXT,
        _ => return None,
    })
}

/// One title pipeline as Vulkan needs to know it: its stages (by shader key) and its state,
/// with the GPL part keys. Formats stay DXGI here; `state` maps them.
#[derive(Clone, Debug)]
pub struct Title {
    pub stages: Vec<(vk::ShaderStageFlags, u64)>,
    pub blend: Blend,
    pub raster: Raster,
    pub depth: Depth,
    pub elements: Vec<Element>,
    /// D3D12_PRIMITIVE_TOPOLOGY_TYPE.
    pub topo: u32,
    pub rt: Vec<u32>,
    pub ds: u32,
    pub samples: u32,
    pub sample_mask: u32,
    /// Vertex-input library: input layout, topology class, strip cut, and the VS (its input
    /// locations decide the attribute mapping).
    pub vi_key: u64,
    /// Pre-rasterization library: VS/AS/MS and rasterizer state.
    pub pre_key: u64,
    /// Fragment-shader library: PS, depth/stencil, samples.
    pub fs_key: u64,
    /// Fragment-output library: RT/DS formats, blend, samples.
    pub fo_key: u64,
    /// The whole pipeline: every subobject.
    pub key: u64,
}

/// A stage's key: its kind and bytecode.
pub fn shader_key(kind: i32, code: &[u8]) -> u64 {
    key(&[&kind.to_le_bytes(), code])
}

impl Title {
    /// Decodes `(subobject kind, bytes)` as larp's stream builder and probe pack hold them.
    pub fn from_subobjects(subs: &[(i32, &[u8])]) -> Title {
        let empty: &[u8] = &[];
        let sub = |k: i32| subs.iter().find(|s| s.0 == k).map(|s| s.1);
        let mut stages = Vec::new();
        for &(kind, data) in subs {
            if !is_shader(kind) || data.is_empty() {
                continue;
            }
            if let Some(stage) = stage_of(kind) {
                stages.push((stage, shader_key(kind, data)));
            }
        }
        let rtf = sub(RT_FORMATS).unwrap_or(empty);
        let count = u32_of(rtf, 8).min(8);
        let rt = (0..count).map(|i| u32_of(rtf, i as usize)).collect();
        let ds = sub(DS_FORMAT).map_or(0, |d| u32_of(d, 0));
        let (depth_bytes, bounds) = match sub(DEPTH_STENCIL1) {
            Some(d) => (d, true),
            None => (sub(DEPTH_STENCIL).unwrap_or(empty), false),
        };
        let samples = sub(SAMPLE_DESC).map_or(1, |d| u32_of(d, 0)).max(1);
        let sample_mask = sub(SAMPLE_MASK).map_or(u32::MAX, |d| u32_of(d, 0));
        let sk = |k: i32| subs.iter().find(|s| s.0 == k && !s.1.is_empty()).map_or(0, |s| shader_key(k, s.1)).to_le_bytes();
        let il = sub(INPUT_LAYOUT).unwrap_or(empty);
        let topo = sub(TOPOLOGY).map_or(3, |d| u32_of(d, 0));
        let strip = sub(IB_STRIP_CUT).unwrap_or(empty);
        let ras = sub(RASTERIZER).unwrap_or(empty);
        let bl = sub(BLEND).unwrap_or(empty);
        let sd = sub(SAMPLE_DESC).unwrap_or(empty);
        let sm = sub(SAMPLE_MASK).unwrap_or(empty);
        let dsf = sub(DS_FORMAT).unwrap_or(empty);
        let mut whole: Vec<&[u8]> = Vec::new();
        let kinds: Vec<[u8; 4]> = subs.iter().map(|s| s.0.to_le_bytes()).collect();
        for (s, k) in subs.iter().zip(&kinds) {
            whole.push(k);
            whole.push(s.1);
        }
        Title {
            vi_key: key(&[il, &topo.to_le_bytes(), strip, &sk(VS)]),
            pre_key: key(&[&sk(VS), &sk(AS), &sk(MS), ras, &topo.to_le_bytes()]),
            fs_key: key(&[&sk(PS), depth_bytes, sd, sm, dsf, &[bounds as u8]]),
            fo_key: key(&[rtf, dsf, bl, sd, sm]),
            key: key(&whole),
            stages,
            blend: blend(bl),
            raster: raster(ras),
            depth: depth(depth_bytes, bounds),
            elements: input_layout(il),
            topo,
            rt,
            ds,
            samples,
            sample_mask,
        }
    }

    pub fn shader(&self, s: vk::ShaderStageFlags) -> Option<u64> {
        self.stages.iter().find(|(st, _)| *st == s).map(|(_, h)| *h)
    }
    pub fn is_mesh(&self) -> bool {
        self.shader(vk::ShaderStageFlags::MESH_EXT).is_some()
    }
    pub fn is_compute(&self) -> bool {
        self.shader(vk::ShaderStageFlags::COMPUTE).is_some()
    }
}
