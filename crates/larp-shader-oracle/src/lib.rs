//! The console-semantics oracle of the differential harness (`fuzz-diff exec
//! --oracle DIR`): runs a synthetic compute program on one world
//! (`larp_shader_fuzz::diff::oracle`'s files) with HOME-2982's `rdna2-sem`
//! whole-wave interpreter, and gives back every writable buffer afterwards.
//!
//! The console state is built the way the hardware and the console driver
//! hand it to a compute wave:
//! - the program's code at [`CODE_BASE`] in device memory (`s_getpc`-relative
//!   loads read it there);
//! - each descriptor table in the low 4 GiB, a 32-byte descriptor per entry
//!   (V#s for raw, typed and structured buffers, 256-bit T#s for images), and
//!   the table's user SGPR holding the address of entry 0;
//! - root constants and 64-bit root view addresses in their user SGPRs, then
//!   the enabled thread-group id SGPRs and the thread-group info SGPR
//!   (`COMPUTE_PGM_RSRC2`);
//! - the local thread id in v0 (v1, v2 when `TIDIG_COMP_CNT` asks), threads
//!   given to waves in x-fastest order, EXEC the wave's live lanes;
//! - MODE: [`FLOAT_MODE`], DX10_CLAMP and IEEE per [`Config`].
//!
//! Each group's waves run round-robin, each up to its next `s_barrier`, with
//! one LDS per group; groups run one after another over one device memory.
//!
//! Initial buffer and texel contents are not copied into the interpreter: its
//! memories are write logs over uninterpreted initial contents, and this crate
//! gives those functions the world's bytes ([`rdna2_sem::bv::set_uf_model`]).
//! The same hook reports what the run could not decide: sampling, gathers,
//! LOD and resource queries (no filtering model) make a world unsupported;
//! the transcendentals (rcp, rsq, sqrt, exp, log, sin, cos), whose in-domain
//! bits RDNA2 does not define, are marked inexact (their values come from
//! `rdna2_sem::uf::reference`, correctly rounded, where hardware is within
//! 1 ULP).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use larp_shader::gfx10::{self, Instruction};
use larp_shader::native::{HwStage, NativeProgram, RootType, StageIo};
use rdna2_sem::bv::{self, C};
use rdna2_sem::mem::{MemState, Policy, store::ByteMem};
use rdna2_sem::memext::MemExt;
use rdna2_sem::wave::{self, Flow, Wave};

/// Where the program's code sits in device memory.
pub const CODE_BASE: u64 = 0x0000_0001_0000_0000;
/// Descriptor tables: table of root parameter `s` at `TABLE_BASE + s * TABLE_SPAN`.
pub const TABLE_BASE: u64 = 0x1000_0000;
pub const TABLE_SPAN: u64 = 0x0010_0000;
/// Buffers and images, each on a 1 MiB boundary with at least 1 MiB unmapped
/// after it (so a stray access reads nothing of a neighbour).
pub const DATA_BASE: u64 = 0x4000_0000;
/// The FLOAT_MODE byte of every program in the console corpus (HOME-2982's
/// census): f32 denormals flushed, f16/f64 kept, round to nearest even.
pub const FLOAT_MODE: u8 = 0xc0;

#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// MODE[7:0] at entry ([`FLOAT_MODE`] on the console).
    pub float_mode: u8,
    pub dx10_clamp: bool,
    pub ieee: bool,
    /// Instructions one wave may run before the world is given up.
    pub max_steps: u64,
}

impl Default for Config {
    fn default() -> Self {
        // DX10_CLAMP = 1, IEEE = 0: HOME-2982's stated (unmeasured) assumption.
        Config { float_mode: FLOAT_MODE, dx10_clamp: true, ieee: false, max_steps: 20_000_000 }
    }
}

/// A buffer's view, as `world.txt` gives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    Raw { stride: u32 },
    Typed { format: u32 },
    Image { dim: u8, size: [u32; 3], format: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Key {
    Table { slot: u8, entry: u32 },
    Root { slot: u8 },
    Other,
}

#[derive(Debug, Clone)]
pub struct Buffer {
    pub name: String,
    pub key: Key,
    pub writable: bool,
    pub view: View,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct WorldFiles {
    pub groups: [u32; 3],
    pub threads: [u32; 3],
    pub constants: BTreeMap<(u8, u32), u32>,
    pub buffers: Vec<Buffer>,
}

fn parse_key(s: &str) -> Key {
    if let Some(r) = s.strip_prefix("table")
        && let Some((slot, e)) = r.split_once('[')
        && let (Ok(slot), Ok(entry)) = (slot.parse(), e.trim_end_matches(']').parse())
    {
        return Key::Table { slot, entry };
    }
    if let Some(r) = s.strip_prefix("root")
        && let Ok(slot) = r.parse()
    {
        return Key::Root { slot };
    }
    Key::Other
}

fn parse_view(s: &str) -> Result<View, String> {
    let f: Vec<&str> = s.split(':').collect();
    let n = |x: &str| x.parse::<u32>().map_err(|_| format!("view {s}"));
    Ok(match f.as_slice() {
        ["raw", st] => View::Raw { stride: n(st)? },
        ["typed", fmt] => View::Typed { format: n(fmt)? },
        ["image", d, size, fmt] => {
            let v: Vec<u32> = size.split('x').map(n).collect::<Result<_, _>>()?;
            let [w, h, dd] = v[..] else { return Err(format!("view {s}")) };
            View::Image { dim: n(d)? as u8, size: [w, h, dd], format: n(fmt)? }
        }
        _ => return Err(format!("view {s}")),
    })
}

/// Reads `dir/world.txt` and the `.in` files it names.
pub fn read_world(dir: &Path) -> Result<WorldFiles, String> {
    let text = std::fs::read_to_string(dir.join("world.txt")).map_err(|e| format!("world.txt: {e}"))?;
    let mut w = WorldFiles { groups: [1; 3], threads: [1; 3], constants: BTreeMap::new(), buffers: Vec::new() };
    for l in text.lines() {
        let f: Vec<&str> = l.split_whitespace().collect();
        let num = |x: &str| x.parse::<u32>().map_err(|_| format!("world.txt: {l}"));
        match f.as_slice() {
            ["groups", x, y, z] => w.groups = [num(x)?, num(y)?, num(z)?],
            ["threads", x, y, z] => w.threads = [num(x)?, num(y)?, num(z)?],
            ["const", slot, dword, v] => {
                let v = u32::from_str_radix(v, 16).map_err(|_| format!("world.txt: {l}"))?;
                w.constants.insert((num(slot)? as u8, num(dword)?), v);
            }
            ["buffer", key, _kind, rw, file, view] => {
                let bytes = std::fs::read(dir.join(file)).map_err(|e| format!("{file}: {e}"))?;
                w.buffers.push(Buffer {
                    name: (*key).to_owned(),
                    key: parse_key(key),
                    writable: *rw == "rw",
                    view: parse_view(view)?,
                    bytes,
                });
            }
            ["buffer", ..] => return Err(format!("world.txt without a view column: {l}")),
            [] => {}
            _ => return Err(format!("world.txt: {l}")),
        }
    }
    Ok(w)
}

/// Why a world could not be decided.
#[derive(Debug, Clone)]
pub struct Unsupported(pub String);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn unsup<T>(s: impl Into<String>) -> Result<T, Unsupported> {
    Err(Unsupported(s.into()))
}

/// What a run gave: each writable buffer's bytes, by its `world.txt` key.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub outputs: Vec<(String, Vec<u8>)>,
    /// Uninterpreted functions whose values the oracle took from a reference
    /// that RDNA2 does not pin bit for bit (transcendentals), with counts.
    pub inexact: BTreeMap<String, u64>,
    /// Instructions run, over all waves.
    pub steps: u64,
    /// Texel reads from the world's images (an executor that permutes image
    /// reads, like the shipped 32-lane lavapipe build, cannot be judged there).
    pub texel_reads: u64,
}

// ---- initial contents, given to the interpreter's uninterpreted functions ----

struct Image {
    dim: u8,
    size: [u32; 3],
    texel_bytes: usize,
    bytes: Vec<u8>,
}

#[derive(Default)]
struct Init {
    /// (start, bytes), sorted by start.
    regions: Vec<(u64, Vec<u8>)>,
    /// By T# base (address >> 8).
    images: BTreeMap<u128, Image>,
    inexact: BTreeMap<String, u64>,
    undecided: BTreeSet<String>,
    texel_reads: u64,
}

thread_local! {
    static INIT: RefCell<Init> = RefCell::new(Init::default());
}

const TRANSCENDENTAL: [&str; 14] = [
    rdna2_sem::uf::name::RCP_F32,
    rdna2_sem::uf::name::RSQ_F32,
    rdna2_sem::uf::name::SQRT_F32,
    rdna2_sem::uf::name::EXP_F32,
    rdna2_sem::uf::name::LOG_F32,
    rdna2_sem::uf::name::SIN_F32,
    rdna2_sem::uf::name::COS_F32,
    rdna2_sem::uf::name::RCP_F16,
    rdna2_sem::uf::name::RSQ_F16,
    rdna2_sem::uf::name::SQRT_F16,
    rdna2_sem::uf::name::EXP_F16,
    rdna2_sem::uf::name::LOG_F16,
    rdna2_sem::uf::name::SIN_F16,
    rdna2_sem::uf::name::COS_F16,
];

fn global_byte(init: &Init, addr: u64) -> u8 {
    let i = init.regions.partition_point(|(s, _)| *s <= addr);
    if i == 0 {
        return 0;
    }
    let (s, b) = &init.regions[i - 1];
    b.get((addr - s) as usize).copied().unwrap_or(0)
}

fn texel(init: &Init, key: &[C]) -> u128 {
    let k: Vec<u128> = key.iter().map(|c| c.v).collect();
    let Some(img) = init.images.get(&k[0]) else { return 0 };
    let (mip, x, y, z, frag) = (k[1], k[2], k[3], k[4], k[5]);
    let [w, h, d] = img.size.map(u128::from);
    // Row index: 1D arrays keep their layer in the key's z and the world's rows.
    let (row_y, row_z, rows) = if img.dim == 4 { (z, 0, h) } else { (y, z, h) };
    if mip != 0 || frag != 0 || x >= w || row_y >= rows || row_z >= d.max(1) {
        return 0;
    }
    let at = (((row_z * h + row_y) * w + x) as usize) * img.texel_bytes;
    let mut raw = [0u8; 16];
    raw[..img.texel_bytes].copy_from_slice(&img.bytes[at..at + img.texel_bytes]);
    u128::from_le_bytes(raw)
}

fn model(name: &str, args: &[C], w: u32) -> C {
    INIT.with(|i| {
        let mut init = i.borrow_mut();
        match name {
            rdna2_sem::mem::UF_GLOBAL => C::new(8, u128::from(global_byte(&init, args[0].v as u64))),
            // LDS before any write: the generator writes before it reads; a
            // world that did not would differ on hardware too.
            rdna2_sem::mem::UF_LDS => C::new(8, 0),
            rdna2_sem::mem::image::UF_TEXEL => {
                init.texel_reads += 1;
                C::new(128, texel(&init, args))
            }
            n if TRANSCENDENTAL.contains(&n) => {
                *init.inexact.entry(n.to_owned()).or_default() += 1;
                rdna2_sem::uf::reference(n, args, w)
            }
            // Format conversions are built for every format and then selected: the
            // uninterpreted case of a format the semantics knows is never chosen.
            n if n.starts_with("fmt_") && rdna2_sem::mem::format::info(args[0].v as u32).is_some() => C::new(w, 0),
            n => {
                init.undecided.insert(n.to_owned());
                C::new(w, 0)
            }
        }
    })
}

// ---- descriptors ----

/// The GFX10 buffer/image format of a DXGI format, where the oracle has one.
fn gfx10_format(dxgi: u32) -> Option<u32> {
    Some(match dxgi {
        2 => 77,  // R32G32B32A32_FLOAT -> 32_32_32_32_FLOAT
        3 => 75,  // R32G32B32A32_UINT
        4 => 76,  // R32G32B32A32_SINT
        6 => 74,  // R32G32B32_FLOAT
        16 => 64, // R32G32_FLOAT
        17 => 62, // R32G32_UINT
        41 => 22, // R32_FLOAT
        42 => 20, // R32_UINT
        43 => 21, // R32_SINT
        _ => return None,
    })
}

const DST_SEL_XYZW: u32 = 4 | 5 << 3 | 6 << 6 | 7 << 9;

/// A V# (guide table 37): raw (OOB_SELECT 3, byte-counted records).
fn vsharp(base: u64, bytes: u32, stride: u32, format: u32) -> [u32; 8] {
    let d1 = (base >> 32) as u32 & 0xffff | (stride & 0x3fff) << 16;
    let d3 = DST_SEL_XYZW | (format & 0x7f) << 12 | 1 << 24 | 3 << 28;
    [base as u32, d1, bytes, d3, 0, 0, 0, 0]
}

/// A 256-bit T# (guide table 45).
fn tsharp(base: u64, dim: u8, size: [u32; 3], format: u32) -> [u32; 8] {
    let [w, h, d] = size;
    let (height, depth, ty) = match dim {
        0 => (1, 1, 8),
        1 => (h, 1, 9),
        2 => (h, d, 10),
        3 => (h, d / 6, 11),
        4 => (1, h, 12),
        _ => (h, d, 13),
    };
    let (wm, hm) = (w - 1, height - 1);
    let b = base >> 8;
    let d1 = (b >> 32) as u32 & 0xff | (format & 0x1ff) << 20 | (wm & 3) << 30;
    let d2 = (wm >> 2) & 0x3fff | (hm & 0xffff) << 14;
    let d3 = DST_SEL_XYZW | ty << 28;
    let d4 = (depth.max(1) - 1) & 0x1fff;
    [b as u32, d1, d2, d3, d4, 0, 0, 0]
}

// ---- the run ----

struct Placed {
    name: String,
    writable: bool,
    base: u64,
    view: View,
    len: usize,
}

fn decode_at(code: &[u8], cache: &mut BTreeMap<u64, Instruction>, pc: u64) -> Result<Instruction, Unsupported> {
    if let Some(i) = cache.get(&pc) {
        return Ok(i.clone());
    }
    let off = pc.wrapping_sub(CODE_BASE);
    if off >= code.len() as u64 || off % 4 != 0 {
        return unsup(format!("pc {pc:#x} outside the code"));
    }
    match gfx10::decode(&code[off as usize..]) {
        Ok(list) => {
            for mut i in list {
                let at = pc + i.offset as u64;
                i.offset += off as usize;
                cache.entry(at).or_insert(i);
            }
        }
        Err(e) => return unsup(format!("decode at {off:#x}: {e}")),
    }
    cache.get(&pc).cloned().ok_or_else(|| Unsupported(format!("no instruction at {off:#x}")))
}

/// Runs `p` on `world`.
pub fn run(p: &NativeProgram, world: &WorldFiles, cfg: &Config) -> Result<Outcome, Unsupported> {
    let StageIo::Cs(cs) = &p.io else { return unsup(format!("stage {:?} (compute only)", p.stage)) };
    if p.stage != HwStage::Cs {
        return unsup(format!("stage {:?}", p.stage));
    }
    let code = p.patched_code();
    let lanes = if p.wave64 { 64 } else { 32 };

    // Device memory: code, buffers, then tables.
    let mut init = Init::default();
    init.regions.push((CODE_BASE, code.clone()));
    let mut next = DATA_BASE;
    let mut placed: Vec<Placed> = Vec::new();
    let mut tables: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
    let mut root_addr: BTreeMap<u8, u64> = BTreeMap::new();
    for b in &world.buffers {
        let base = next;
        next = (base + b.bytes.len() as u64 + (1 << 20)).next_multiple_of(1 << 20);
        let desc = match b.view {
            View::Raw { stride } => vsharp(base, b.bytes.len() as u32, stride, 22),
            View::Typed { format } => {
                let Some(f) = gfx10_format(format) else { return unsup(format!("typed view of DXGI format {format}")) };
                vsharp(base, b.bytes.len() as u32, larp_shader_fuzz::diff::world::format_bytes(format), f)
            }
            View::Image { dim, size, format } => {
                let Some(f) = gfx10_format(format) else { return unsup(format!("image of DXGI format {format}")) };
                let texels = (size[0] * size[1] * size[2]) as usize;
                let tb = b.bytes.len() / texels.max(1);
                if tb * texels != b.bytes.len() || !matches!(tb, 4 | 8 | 12 | 16) {
                    return unsup(format!("{}: {} bytes for {texels} texels", b.name, b.bytes.len()));
                }
                init.images.insert(u128::from(base >> 8), Image { dim, size, texel_bytes: tb, bytes: b.bytes.clone() });
                tsharp(base, dim, size, f)
            }
        };
        match b.key {
            Key::Table { slot, entry } => {
                let t = tables.entry(slot).or_default();
                let at = entry as usize * 32;
                if t.len() < at + 32 {
                    t.resize(at + 32, 0);
                }
                for (i, d) in desc.iter().enumerate() {
                    t[at + 4 * i..at + 4 * i + 4].copy_from_slice(&d.to_le_bytes());
                }
            }
            Key::Root { slot } => {
                root_addr.insert(slot, base);
            }
            Key::Other => {}
        }
        if !matches!(b.view, View::Image { .. }) {
            init.regions.push((base, b.bytes.clone()));
        }
        placed.push(Placed { name: b.name.clone(), writable: b.writable, base, view: b.view, len: b.bytes.len() });
    }
    for (&slot, t) in &tables {
        init.regions.push((TABLE_BASE + u64::from(slot) * TABLE_SPAN, t.clone()));
    }
    init.regions.sort_by_key(|r| r.0);

    // User SGPRs.
    let mut user = vec![0u32; cs.user_sgprs() as usize];
    let mut put = |index: u32, v: u32| -> Result<(), Unsupported> {
        let s = p.stage.user_sgpr(index as u8) as usize;
        match user.get_mut(s) {
            Some(d) => {
                *d = v;
                Ok(())
            }
            None => unsup(format!("user SGPR {s} past COMPUTE_PGM_RSRC2.USER_SGPR")),
        }
    };
    for param in &p.layout {
        let ud = u32::from(param.user_data);
        match param.root {
            RootType::Constants => {
                for d in 0..param.sgprs {
                    put(ud + d, world.constants.get(&(param.slot, d)).copied().unwrap_or(0))?;
                }
            }
            RootType::Table => {
                if param.sgprs != 1 {
                    return unsup(format!("table parameter {} of {} SGPRs", param.slot, param.sgprs));
                }
                put(ud, (TABLE_BASE + u64::from(param.slot) * TABLE_SPAN) as u32)?;
            }
            RootType::Descriptor => {
                let a = root_addr.get(&param.slot).copied().unwrap_or(0);
                put(ud, a as u32)?;
                if param.sgprs > 1 {
                    put(ud + 1, (a >> 32) as u32)?;
                }
            }
            other => return unsup(format!("root parameter {} of type {other:?}", param.slot)),
        }
    }
    let (tgid_sgpr, tg_size_sgpr) = cs.system_sgprs();
    if cs.rsrc2 & 1 != 0 {
        return unsup("scratch (COMPUTE_PGM_RSRC2.SCRATCH_EN)");
    }
    let tid_comps = (cs.rsrc2 >> 11 & 3) as usize + 1;
    let lds_bytes = cs.lds_bytes();
    let threads = world.threads;
    let flat = threads.iter().product::<u32>();
    if flat == 0 {
        return unsup("empty thread group");
    }
    let waves_per_group = flat.div_ceil(lanes);
    let nvgpr = (p.vgprs as usize).max(tid_comps).max(1);
    let mode = rdna2_sem::mode::initial(cfg.float_mode, cfg.dx10_clamp, cfg.ieee);

    init.inexact.clear();
    INIT.with(|i| *i.borrow_mut() = init);
    bv::set_uf_model(Some(model));
    let result = (|| -> Result<(u64, Vec<(String, Vec<u8>)>, u64), Unsupported> {
        let mut ext = MemExt::new(MemState::<C>::new(lds_bytes, Policy::RDNA2));
        let mut cache: BTreeMap<u64, Instruction> = BTreeMap::new();
        let mut steps = 0u64;
        for gz in 0..world.groups[2] {
            for gy in 0..world.groups[1] {
                for gx in 0..world.groups[0] {
                    ext.st.lds = ByteMem::new(rdna2_sem::mem::UF_LDS, 32);
                    let mut waves: Vec<Wave<C>> = (0..waves_per_group)
                        .map(|wi| {
                            let mut w = Wave::new(lanes, nvgpr, mode);
                            for (s, v) in user.iter().enumerate() {
                                w.sgpr[s] = C::u32(*v);
                            }
                            for (c, g) in tgid_sgpr.iter().zip([gx, gy, gz]) {
                                if let Some(s) = c {
                                    w.sgpr[*s as usize] = C::u32(g);
                                }
                            }
                            if let Some(s) = tg_size_sgpr {
                                // Waves in the group in [5:0], this wave's index in [11:6]
                                // (the layout Mesa reads on GFX10).
                                w.sgpr[s as usize] = C::u32(waves_per_group & 0x3f | (wi & 0x3f) << 6);
                            }
                            let mut exec = 0u64;
                            for l in 0..lanes {
                                let t = wi * lanes + l;
                                if t >= flat {
                                    continue;
                                }
                                exec |= 1 << l;
                                let id = [t % threads[0], t / threads[0] % threads[1], t / (threads[0] * threads[1])];
                                for (c, v) in id.iter().enumerate().take(tid_comps) {
                                    w.vgpr[c][l as usize] = C::u32(*v);
                                }
                            }
                            w.set_exec(&C::new(lanes, u128::from(exec)));
                            w.pc = CODE_BASE;
                            w
                        })
                        .collect();
                    // Round-robin: every live wave up to its next barrier, then release.
                    loop {
                        let mut live = 0;
                        for w in waves.iter_mut().filter(|w| !w.done) {
                            live += 1;
                            let mut n = 0u64;
                            loop {
                                let inst = decode_at(&code, &mut cache, w.pc)?;
                                let barrier = inst.name() == Some("s_barrier");
                                let flow = wave::step_ext(w, &inst, &mut ext)
                                    .map_err(|e| Unsupported(format!("{e} at {:#x}", inst.offset)))?;
                                ext.st.effects.clear();
                                n += 1;
                                if n > cfg.max_steps {
                                    return unsup(format!("more than {} steps in one wave", cfg.max_steps));
                                }
                                match flow {
                                    Flow::End => break,
                                    Flow::Branch { .. } => return unsup("symbolic branch in a concrete run"),
                                    _ => {}
                                }
                                if barrier {
                                    break;
                                }
                            }
                            steps += n;
                        }
                        if live == 0 {
                            break;
                        }
                    }
                    let undecided = INIT.with(|i| i.borrow().undecided.clone());
                    if !undecided.is_empty() {
                        return unsup(format!(
                            "no model of {}",
                            undecided.into_iter().collect::<Vec<_>>().join(", ")
                        ));
                    }
                }
            }
        }
        let reads = INIT.with(|i| i.borrow().texel_reads);
        // Outputs.
        let mut outs = Vec::new();
        for b in placed.iter().filter(|b| b.writable) {
            let bytes = match b.view {
                View::Image { dim, size, .. } => {
                    let tb = INIT.with(|i| i.borrow().images[&u128::from(b.base >> 8)].texel_bytes);
                    let mut v = Vec::with_capacity(b.len);
                    let [w, h, d] = size;
                    for z in 0..d {
                        for y in 0..h {
                            for x in 0..w {
                                let (ky, kz) = if dim == 4 { (0, y) } else { (y, z) };
                                let key = [C::new(40, u128::from(b.base >> 8)), C::u32(0), C::u32(x), C::u32(ky), C::u32(kz), C::u32(0)];
                                let raw = ext.st.images.read(&key);
                                v.extend_from_slice(&raw.v.to_le_bytes()[..tb]);
                            }
                        }
                    }
                    v
                }
                _ => (0..b.len as u64).map(|i| ext.st.global.read_byte(&C::u64(b.base + i)).v as u8).collect(),
            };
            outs.push((b.name.clone(), bytes));
        }
        Ok((steps, outs, reads))
    })();
    bv::set_uf_model(None);
    let inexact = INIT.with(|i| std::mem::take(&mut *i.borrow_mut()).inexact);
    let (steps, outputs, texel_reads) = result?;
    Ok(Outcome { outputs, inexact, steps, texel_reads })
}
