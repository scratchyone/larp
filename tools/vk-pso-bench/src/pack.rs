//! larp's pipeline probe pack (`LARP_PSO_PROBE_DIR`, `LPPROBE1`), as `pso-probe` reads it, and
//! the D3D12 description types a record's subobjects hold, decoded to plain values.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

const MAGIC: &[u8; 8] = b"LPPROBE1";

pub const KINDS: [&str; 4] = ["compute", "graphics", "mesh", "graphics-bounds"];

pub struct Sub {
    pub kind: i32,
    pub data: Vec<u8>,
}

pub struct Record {
    pub kind: u8,
    pub subs: Vec<Sub>,
    /// The record's bytes as the pack holds them, to write a subset pack.
    pub raw: Vec<u8>,
}

struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        if self.0.len() < n {
            return None;
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn bytes32(&mut self) -> Option<Vec<u8>> {
        let n = self.u32()? as usize;
        Some(self.take(n)?.to_vec())
    }
}

pub fn read(path: &str) -> Vec<Record> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("reading {path}: {e}"));
    assert!(bytes.starts_with(MAGIC), "{path} is not a probe pack");
    let mut r = Reader(&bytes[MAGIC.len()..]);
    let mut out = Vec::new();
    while let Some(body) = r.bytes32() {
        let parse = || -> Option<Record> {
            let mut b = Reader(&body);
            let kind = b.u8()?;
            let n = b.u16()? as usize;
            b.take(n)?;
            b.bytes32()?;
            b.bytes32()?;
            let count = b.u32()?;
            let mut subs = Vec::new();
            for _ in 0..count {
                let kind = b.u32()? as i32;
                let data = b.bytes32()?;
                subs.push(Sub { kind, data });
            }
            Some(Record { kind, subs, raw: body.clone() })
        };
        match parse() {
            Some(rec) => out.push(rec),
            None => break,
        }
    }
    out
}

/// A pack of the given record bodies, readable by `read` and by `pso-probe`.
pub fn write(path: &std::path::Path, bodies: &[&[u8]]) -> std::io::Result<()> {
    let mut out = MAGIC.to_vec();
    for b in bodies {
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    }
    std::fs::write(path, out)
}

pub fn hash(parts: &[&[u8]]) -> u64 {
    let mut h = DefaultHasher::new();
    for p in parts {
        p.hash(&mut h);
    }
    h.finish()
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

fn words(d: &[u8]) -> Vec<u32> {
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

pub struct Element {
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    pub instance: bool,
    pub step: u32,
}

pub fn input_layout(d: &[u8]) -> Vec<Element> {
    let mut r = Reader(d);
    let n = r.u32().unwrap_or(0);
    let mut out = Vec::new();
    for _ in 0..n {
        let Some(len) = r.u32() else { break };
        if r.take(len as usize).is_none() {
            break;
        }
        let f: Vec<u32> = (0..6).filter_map(|_| r.u32()).collect();
        if f.len() < 6 {
            break;
        }
        out.push(Element { format: f[1], slot: f[2], offset: f[3], instance: f[4] == 1, step: f[5] });
    }
    out
}

pub fn u32_of(d: &[u8], at: usize) -> u32 {
    d.get(at * 4..at * 4 + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
}
