//! Diagnostics: the ground truth of the frame census (`LARP_OUTHASH=1`,
//! with the frame tape on, `LARP_FRAME_TAPE`: it hashes the commands the
//! tape records).
//! After a title command that writes, the card hashes what it wrote, so
//! a census can tell which commands left bytes identical to those of a
//! frame before (the bound no input key can beat). The frame tape
//! (`crate::tape`) asks for it: it calls [`before_cmd`] and [`after_cmd`]
//! around each command it records, [`closing`] when a host list closes,
//! and appends [`fields`] to the command's line when its list's flight
//! has landed.
//!
//! - **What is hashed.** Each write range the tape gives a command (its
//!   `w`): a title texture's whole host copy, every subresource (mips,
//!   slices and planes) as raw bits; or the bytes of a buffer range in its
//!   host copy (`crate::shadow::find`, the fed heap's). Dispatches,
//!   clears, copies and resolves are hashed right after the command. Draws
//!   are hashed once a pass of them ends (a command that is no draw into the
//!   same targets, or the list's close), each range on the pass's last
//!   draw that wrote it: hashing targets after each of thousands of draws
//!   would take the frame many times over.
//! - **How.** Right after the command (or at the pass's end) the list
//!   copies each range into an arena of ours on the card (a buffer range by
//!   a buffer copy; a texture's subresources into their footprints,
//!   each moved from the layout the list has it in to a copy source and
//!   back, `crate::barriers::around`). Copies do not touch what the title's
//!   draws and dispatches set on the list, so nothing of theirs is set
//!   again. At the list's close one dispatch per copy hashes it: a group
//!   of 64 threads per tile (64 rows by 64 texels, or by 64 blocks of a
//!   compressed format; 64 KiB of a buffer), four 32-bit lanes of
//!   position-mixed sums (`pure::tile_hash` is the reference), into a
//!   results buffer in the PC's memory. When the flight has landed,
//!   [`fields`] folds each range's tile hashes into its 128-bit hash
//!   (`pure::fold`) and gives the room back.
//! - **What it costs.** A copy of each written range and a read of it;
//!   counted per frame (`report`), and under its own zone in the card's
//!   times (`crate::cardzones`). Past `LARP_OUTHASH_FRAME_MB` copied in a
//!   frame (default 2048), or with the arena (`LARP_OUTHASH_ARENA_MB`,
//!   default 1024) full, a range is cut: the tape says so (`oh_cut`), and
//!   the census takes it as unknown.
//! - **Tiles.** With `LARP_OUTHASH_TILES=1` the tile hashes go in the line
//!   too (`oht`), for what recomputing only changed tiles would save.
//! - **Kept.** A command's hashes wait for its line at most
//!   `LARP_OUTHASH_KEEP` frames (default 64), then are dropped and their
//!   room given back.
//!
//! A write span the tape does not name as a texture is taken as the
//! texture the host writes whose memory starts there
//! (`crate::resource::host_written_at`: a dispatch's unordered access to
//! a texture), else cut if any other texture's memory starts there, else
//! hashed as buffer bytes.
//!
//! What it does not hash (cut): multisampled textures, textures of more
//! than [`MOST_SUBRESOURCES`] subresources, a subresource in an undefined
//! layout or in a layout a compute list cannot move, writes on copy
//! lists, buffer ranges with no host copy or of 4 GiB or more. A depth
//! texture is hashed as its depth host copy; unordered access to it goes
//! to a colour twin (`crate::resource::host_side`), not hashed here.

mod pure;
#[cfg(test)]
mod tests;

pub(crate) use pure::sub_holds;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::HostList;
use pure::{At, Layout, Outcome, Pass, Room, Writer, Written};

/// Off, on, not read yet.
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether the hashes are on: one relaxed load once the variable was read.
#[inline(always)]
pub(crate) fn on() -> bool {
    match STATE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => first_on(),
    }
}

#[cold]
fn first_on() -> bool {
    let on = std::env::var("LARP_OUTHASH").is_ok_and(|v| v != "0" && !v.is_empty());
    STATE.store(if on { 2 } else { 1 }, Relaxed);
    on
}

fn var(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

struct Config {
    tiles: bool,
    arena: u64,
    frame_bytes: u64,
    keep: u64,
}

fn config() -> &'static Config {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    CONFIG.get_or_init(|| Config {
        tiles: var("LARP_OUTHASH_TILES", 0) != 0,
        arena: var("LARP_OUTHASH_ARENA_MB", 1024).clamp(16, 16 << 10) << 20,
        frame_bytes: var("LARP_OUTHASH_FRAME_MB", 2048) << 20,
        keep: var("LARP_OUTHASH_KEEP", 64).max(2),
    })
}

/// The most subresources of a texture that are copied.
const MOST_SUBRESOURCES: u32 = 256;
/// Results: 16 bytes a tile.
const RESULT_SLOTS: u64 = 4 << 20;
/// Arena alignment: a placed footprint's.
const ARENA_ALIGN: u64 = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64;

/// The hash pass: one group of [`pure::GROUP`] threads a tile. Root: the
/// layout's six constants (`pure::Layout::constants`), the copy (a raw
/// view), the tile hashes (a raw view, 16 bytes a tile, row-major).
const SHADER: &str = r#"
ByteAddressBuffer copy : register(t0);
RWByteAddressBuffer hashes : register(u0);
cbuffer Layout : register(b0) { uint pitch; uint row_bytes; uint rows; uint tile_cols; uint tiles_x; uint total; };
groupshared uint4 part[64];
groupshared uint counted[64];
static const uint4 SEED = uint4(0x243F6A88u, 0x85A308D3u, 0x13198A2Eu, 0x03707344u);
uint fmix(uint h) { h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16; return h; }
uint rotl(uint v, uint n) { return (v << n) | (v >> (32u - n)); }
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint c0 = group.x * tile_cols;
    uint r0 = group.y * 64u;
    uint cols = min(tile_cols, row_bytes - c0);
    uint nr = min(64u, rows - r0);
    uint wpr = (cols + 3u) / 4u;
    uint n = wpr * nr;
    uint4 sum = uint4(0u, 0u, 0u, 0u);
    uint words = 0u;
    [loop]
    for (uint w = t; w < n; w += 64u) {
        uint r = r0 + w / wpr;
        uint c = c0 + (w % wpr) * 4u;
        uint pos = r * row_bytes + c;
        if (pos >= total) continue;
        uint word = copy.Load(r * pitch + c);
        uint left = min(row_bytes - c, total - pos);
        if (left < 4u) word &= (1u << (left * 8u)) - 1u;
        uint4 x = uint4(fmix(pos ^ SEED.x), fmix(pos ^ SEED.y), fmix(pos ^ SEED.z), fmix(pos ^ SEED.w));
        sum += uint4(fmix(word ^ x.x), fmix((word * 0x9E3779B1u) ^ x.y), fmix(word + x.z), fmix((word ^ 0xA5A5A5A5u) * 0x7FEB352Du + x.w));
        words += 1u;
    }
    part[t] = sum;
    counted[t] = words;
    GroupMemoryBarrierWithGroupSync();
    if (t != 0u) return;
    uint4 all = uint4(0u, 0u, 0u, 0u);
    uint m = 0u;
    [loop]
    for (uint i = 0u; i < 64u; i++) { all += part[i]; m += counted[i]; }
    uint4 h = uint4(fmix(all.x ^ SEED.x ^ m), fmix(all.y ^ SEED.y ^ rotl(m, 8u)), fmix(all.z ^ SEED.z ^ rotl(m, 16u)), fmix(all.w ^ SEED.w ^ rotl(m, 24u)));
    hashes.Store4((group.y * tiles_x + group.x) * 16u, h);
}
"#;

/// What the card side is made of, once.
struct Gpu {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    arena: ID3D12Resource,
    arena_va: u64,
    results_va: u64,
    /// The results buffer, mapped (kept alive by `_results`).
    results_ptr: usize,
    _results: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded; the mapping is read under the
// work's lock.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

fn gpu() -> Option<&'static Gpu> {
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
    GPU.get_or_init(|| match make_gpu() {
        Ok(g) => Some(g),
        Err(e) => {
            tracing::warn!(error = %e, "output hashes: off, the hash pass could not be made");
            None
        }
    })
    .as_ref()
}

/// The hash pass's DXBC, compiled.
fn compile() -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; the out pointers are ours.
    let compiled = unsafe {
        D3DCompile(
            SHADER.as_ptr().cast(),
            SHADER.len(),
            windows::core::s!("output hashes"),
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe { std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize()) };
            tracing::warn!("output hashes: the shader did not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    Ok(unsafe { std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize()) }.to_vec())
}

/// The hash pass's root signature and pipeline on `device`.
fn make_pipeline(device: &ID3D12Device) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    let code = compile()?;
    let root = crate::host::root_signature_from_params(
        device,
        &[
            crate::host::root_param_constants(0, 6),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ],
    )?;
    // SAFETY: the code's own bytes; a description naming the live root signature.
    let pso: ID3D12PipelineState = unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })?
    };
    Ok((root, pso))
}

fn make_gpu() -> windows::core::Result<Gpu> {
    let host = crate::host::host().ok_or_else(windows::core::Error::empty)?;
    let (root, pso) = make_pipeline(&host.device)?;
    let c = config();
    let arena = host.uav_buffer(crate::hostmem::Pool::Diagnostics, c.arena).ok_or_else(windows::core::Error::empty)?;
    let (results, ptr) =
        host.shared_buffer(crate::hostmem::Pool::Diagnostics, RESULT_SLOTS * 16).ok_or_else(windows::core::Error::empty)?;
    // SAFETY: live buffers.
    let (arena_va, results_va) = unsafe { (arena.GetGPUVirtualAddress(), results.GetGPUVirtualAddress()) };
    Ok(Gpu { root, pso, arena, arena_va, results_va, results_ptr: ptr as usize, _results: results })
}

/// A copy in the arena, hashed at its list's close into `slot..slot + tiles`.
#[derive(Clone, Copy, Debug)]
struct Part {
    layout: Layout,
    arena_at: u64,
    arena_len: u64,
    slot: u64,
    /// The subresource (mip, slice, plane) it is, of a texture.
    sub: Option<(u32, u32, u32)>,
    /// A tile's size as the tape says it: 64 texels, 256 for a
    /// block-compressed format's 64 blocks, 65,536 bytes of a buffer.
    tile: u32,
}

/// A write range waiting for its hashes.
#[derive(Debug)]
enum Entry {
    Parts { k: u32, parts: Vec<Part>, several: bool },
    Cut { k: u32 },
}

/// A command's hashes waiting for its line.
struct Waiting {
    frame: u64,
    at: At,
    entries: Vec<Entry>,
}

#[derive(Default)]
struct ListWork {
    pass: Pass,
    /// The command about to be recorded is a draw.
    drawing: bool,
    /// Copies made on the list, hashed at its close.
    parts: Vec<Part>,
}

struct Work {
    arena: Room,
    results: Room,
    lists: HashMap<u64, ListWork>,
    waiting: HashMap<(u64, u32), Waiting>,
    /// The frame and the bytes copied in it.
    frame: (u64, u64),
}

fn work() -> std::sync::MutexGuard<'static, Work> {
    static WORK: OnceLock<Mutex<Work>> = OnceLock::new();
    WORK.get_or_init(|| {
        Mutex::new(Work {
            arena: Room::new(config().arena),
            results: Room::new(RESULT_SLOTS),
            lists: HashMap::new(),
            waiting: HashMap::new(),
            frame: (0, 0),
        })
    })
    .lock()
    .unwrap_or_else(|e| e.into_inner())
}

/// Per frame line: ranges hashed, cut, bytes copied, tiles hashed, entries dropped unread.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Before a command of kind `kind` (the tape's `k`) is recorded into
/// `list`; `draw_targets`: a draw's title render targets and depth target.
pub(crate) fn before_cmd(list: &HostList, kind: &str, draw_targets: Option<(&[usize], Option<usize>)>) {
    if !on() {
        return;
    }
    let ended = {
        let mut w = work();
        let lw = w.lists.entry(list.id()).or_default();
        lw.drawing = pure::is_draw(kind);
        lw.pass.before(kind, draw_targets)
    };
    if !ended.is_empty() {
        hash(list, At::PassEnd, ended);
    }
}

/// After command `i` of list `l` (`list`, still open) was recorded: what
/// it writes, `w`, of which `textures` (title resource, index into `w`)
/// are textures.
pub(crate) fn after_cmd(list: &HostList, l: u64, i: u32, w: &[(u64, u64)], textures: &[(usize, usize)]) {
    if !on() || w.is_empty() {
        return;
    }
    let mut writers = pure::writers(l, i, w, textures);
    // A span the tape did not name as a texture (a dispatch's unordered
    // access to one) that starts at a texture the host writes is that
    // texture; one that starts at any other texture's memory is not a
    // buffer's either, and is cut rather than hashed from a buffer copy.
    for wr in &mut writers {
        if let Written::Span(s, _) = wr.what {
            if let Some(r) = crate::resource::host_written_at(s) {
                wr.what = Written::Texture(r as usize);
            } else if crate::resource::object_at(s).is_some() || !crate::resource::textures_at(s).is_empty() {
                wr.what = Written::Unknown;
            }
        }
    }
    {
        let mut work = work();
        let lw = work.lists.entry(list.id()).or_default();
        if lw.drawing {
            lw.pass.drew(writers);
            return;
        }
    }
    hash(list, At::Cmd, writers);
}

/// `list` is about to close: the pass it has open ends, and its copies
/// are hashed.
pub(crate) fn closing(list: &HostList) {
    if !on() {
        return;
    }
    let ended = work().lists.get_mut(&list.id()).map(|lw| lw.pass.end()).unwrap_or_default();
    if !ended.is_empty() {
        hash(list, At::PassEnd, ended);
    }
    let Some(lw) = work().lists.remove(&list.id()) else { return };
    if lw.parts.is_empty() {
        return;
    }
    let Some(g) = gpu() else { return };
    crate::cardzones::own(list, "layer: output hashes");
    crate::barriers::wait(list, crate::barriers::Wait::HashBefore);
    let l = &list.list;
    // SAFETY: an open list of a kind that dispatches (copy lists make no
    // parts); live buffers; each part's copy and slots are its own.
    unsafe {
        l.SetComputeRootSignature(&g.root);
        l.SetPipelineState(&g.pso);
        for p in &lw.parts {
            let k = p.layout.constants();
            l.SetComputeRoot32BitConstants(0, k.len() as u32, k.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, g.arena_va + p.arena_at);
            l.SetComputeRootUnorderedAccessView(2, g.results_va + p.slot * 16);
            l.Dispatch(p.layout.tiles_x(), p.layout.tiles_y(), 1);
            COUNTS[3].fetch_add(u64::from(p.layout.tiles()), Relaxed);
        }
    }
    // Hashes go to the census's own arena (`crate::incr`: no title byte).
    crate::incr::wrote(list, Some(Vec::new()));
    list.note_gpu_work();
}

/// The fields of command `i` of list `l`'s tape line, once its flight
/// landed: its hashes (and room given back), or none.
pub(crate) fn fields(l: u64, i: u32) -> Option<String> {
    if !on() {
        return None;
    }
    let mut w = work();
    let waiting = w.waiting.remove(&(l, i))?;
    let ptr = gpu().map_or(0, |g| g.results_ptr);
    let tiles_on = config().tiles;
    let mut outcomes = Vec::with_capacity(waiting.entries.len());
    for e in &waiting.entries {
        match e {
            Entry::Cut { k } => outcomes.push(Outcome::Cut { k: *k }),
            Entry::Parts { k, parts, several } => {
                let read: Vec<Vec<[u32; 4]>> = parts.iter().map(|p| read_slots(ptr, p)).collect();
                let folded: Vec<(u32, u32, &[[u32; 4]])> =
                    parts.iter().zip(&read).map(|(p, r)| (p.layout.total, p.layout.tiles_x(), r.as_slice())).collect();
                let hash = pure::fold(&folded);
                let tiles = (tiles_on && parts.len() == 1).then(|| (parts[0].tile, read[0].clone()));
                outcomes.push(Outcome::Hashed { k: *k, hash, sub: None, tiles });
                if tiles_on && *several {
                    // Each subresource's tiles, plane 0's, with its mip and slice.
                    for (p, r) in parts.iter().zip(&read) {
                        if let Some((mip, slice, 0)) = p.sub {
                            outcomes.push(Outcome::Hashed {
                                k: *k,
                                hash: pure::fold(&[(p.layout.total, p.layout.tiles_x(), r)]),
                                sub: Some((mip, slice)),
                                tiles: Some((p.tile, r.clone())),
                            });
                        }
                    }
                }
            }
        }
    }
    give_back(&mut w, &waiting.entries);
    pure::fields_text(waiting.at, &outcomes)
}

fn read_slots(ptr: usize, p: &Part) -> Vec<[u32; 4]> {
    if ptr == 0 {
        return Vec::new();
    }
    (0..u64::from(p.layout.tiles()))
        .map(|t| {
            let at = (ptr + ((p.slot + t) * 16) as usize) as *const [u32; 4];
            // SAFETY: inside the mapped results buffer (slots taken from
            // its room); the card wrote them before the flight landed.
            unsafe { std::ptr::read_volatile(at) }
        })
        .collect()
}

fn give_back(w: &mut Work, entries: &[Entry]) {
    for e in entries {
        if let Entry::Parts { parts, .. } = e {
            for p in parts {
                w.arena.give(p.arena_at, p.arena_len);
                w.results.give(p.slot, u64::from(p.layout.tiles()));
            }
        }
    }
}

/// Copies the ranges `writers` name into the arena on `list` and keeps
/// them for its close; each command's entries wait for its line.
fn hash(list: &HostList, at: At, writers: Vec<Writer>) {
    let frame = crate::frame::current();
    let mut w = work();
    if w.frame.0 != frame {
        w.frame = (frame, 0);
        drop_old(&mut w, frame);
    }
    let copy_list = list.is_copy();
    let g = if copy_list { None } else { gpu() };
    let mut copies = Copies::default();
    let mut entries: Vec<(Writer, Entry)> = Vec::with_capacity(writers.len());
    for writer in writers {
        let entry = match (g, writer.what) {
            (None, _) => Entry::Cut { k: writer.k },
            (Some(_), Written::Span(s, e)) => span(&mut w, &mut copies, writer.k, s, e),
            (Some(_), Written::Texture(r)) => texture(&mut w, list, &mut copies, writer.k, r),
            (Some(_), Written::Unknown) => Entry::Cut { k: writer.k },
        };
        entries.push((writer, entry));
    }
    if let Some(g) = g
        && !copies.is_empty()
    {
        record(list, g, &copies);
    }
    for (writer, entry) in entries {
        if let Entry::Parts { parts, .. } = &entry {
            w.lists.entry(list.id()).or_default().parts.extend(parts.iter().copied());
            COUNTS[0].fetch_add(1, Relaxed);
        } else {
            COUNTS[1].fetch_add(1, Relaxed);
        }
        w.waiting.entry((writer.l, writer.i)).or_insert_with(|| Waiting { frame, at, entries: Vec::new() }).entries.push(entry);
    }
}

/// Entries waiting longer than `LARP_OUTHASH_KEEP` frames: their lines were
/// never asked for.
fn drop_old(w: &mut Work, frame: u64) {
    let keep = config().keep;
    let old: Vec<(u64, u32)> =
        w.waiting.iter().filter(|(_, v)| frame.saturating_sub(v.frame) > keep).map(|(k, _)| *k).collect();
    for key in old {
        if let Some(v) = w.waiting.remove(&key) {
            give_back(w, &v.entries);
            COUNTS[4].fetch_add(1, Relaxed);
        }
    }
}

/// The copies one [`hash`] records: buffer ranges, texture subresources
/// with the barriers around them.
#[derive(Default)]
struct Copies {
    buffers: Vec<(ID3D12Resource, u64, u64, u64)>,
    textures: Vec<(ID3D12Resource, u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    to: Vec<crate::barriers::Texture>,
    back: Vec<crate::barriers::Texture>,
}

impl Copies {
    fn is_empty(&self) -> bool {
        self.buffers.is_empty() && self.textures.is_empty()
    }
}

/// Room for a copy of `len` bytes and `tiles` results, within the frame's budget.
fn room(w: &mut Work, len: u64, tiles: u32) -> Option<(u64, u64)> {
    if w.frame.1 + len > config().frame_bytes {
        return None;
    }
    let at = w.arena.take(len, ARENA_ALIGN)?;
    let Some(slot) = w.results.take(u64::from(tiles), 1) else {
        w.arena.give(at, len);
        return None;
    };
    w.frame.1 += len;
    COUNTS[2].fetch_add(len, Relaxed);
    Some((at, slot))
}

fn span(w: &mut Work, copies: &mut Copies, k: u32, s: u64, e: u64) -> Entry {
    let len = e.saturating_sub(s);
    if len == 0 || len >= 1 << 32 {
        return Entry::Cut { k };
    }
    let shadow = crate::heapfeed::copy_holding(s, len).cloned().or_else(|| crate::shadow::find(s, len));
    let Some(shadow) = shadow.filter(|sh| sh.left(s) >= len) else {
        return Entry::Cut { k };
    };
    let layout = Layout::buffer(len as u32);
    let Some((arena_at, slot)) = room(w, len, layout.tiles()) else {
        return Entry::Cut { k };
    };
    copies.buffers.push((shadow.buffer.clone(), shadow.offset(s), arena_at, len));
    Entry::Parts { k, parts: vec![Part { layout, arena_at, arena_len: len, slot, sub: None, tile: pure::BUFFER_ROW * pure::TILE_ROWS }], several: false }
}

fn texture(w: &mut Work, list: &HostList, copies: &mut Copies, k: u32, resource: usize) -> Entry {
    use crate::barriers::{ACCESS_COPY_SOURCE, LAYOUT_UNDEFINED};
    let Some(tex) = crate::resource::host_copy_made(resource as crate::object::This) else {
        return Entry::Cut { k };
    };
    // SAFETY: a live texture.
    let d = unsafe { tex.texture.GetDesc() };
    let [mips, slices, planes] = tex.shape();
    let n = mips.max(1) * slices.max(1) * planes.max(1);
    if d.SampleDesc.Count > 1 || d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER || n > MOST_SUBRESOURCES {
        return Entry::Cut { k };
    }
    let Some(host) = crate::host::host() else { return Entry::Cut { k } };
    let compute = list.is_compute();
    let mut parts = Vec::with_capacity(n as usize);
    let mut subs = Vec::with_capacity(n as usize);
    for index in 0..n {
        let layout = list.layout_now_sub(&tex, index);
        // Undefined: nothing to hash. A compute list moves a texture only
        // between the layouts its queue has.
        let moved = !crate::barriers::holds(layout, ACCESS_COPY_SOURCE);
        if layout == LAYOUT_UNDEFINED || (compute && moved && !matches!(layout, 3 | 6 | 8 | 24..=29)) {
            give_parts(w, &parts);
            return Entry::Cut { k };
        }
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut rows = 0u32;
        let mut row_bytes = 0u64;
        let mut total = 0u64;
        // SAFETY: outputs for one subresource of a live texture's description.
        unsafe {
            host.device.GetCopyableFootprints(&d, index, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total))
        };
        let all_rows = u64::from(rows) * u64::from(fp.Footprint.Depth.max(1));
        if total == 0 || total == u64::MAX || rows == 0 || row_bytes * all_rows >= 1 << 32 {
            give_parts(w, &parts);
            return Entry::Cut { k };
        }
        let blocks = pure::block_compressed(fp.Footprint.Format.0 as u32);
        let elements = if blocks { fp.Footprint.Width.div_ceil(4) } else { fp.Footprint.Width };
        let layout_of = Layout::texture(fp.Footprint.RowPitch, row_bytes as u32, all_rows as u32, elements);
        let Some((arena_at, slot)) = room(w, total, layout_of.tiles()) else {
            give_parts(w, &parts);
            return Entry::Cut { k };
        };
        fp.Offset = arena_at;
        let mip = index % mips.max(1);
        let slice = (index / mips.max(1)) % slices.max(1);
        let plane = index / (mips.max(1) * slices.max(1));
        parts.push(Part { layout: layout_of, arena_at, arena_len: total, slot, sub: Some((mip, slice, plane)), tile: if blocks { 256 } else { 64 } });
        subs.push((index, layout, fp));
    }
    for (index, layout, fp) in subs {
        if !crate::barriers::holds(layout, ACCESS_COPY_SOURCE) {
            let [to, back] = crate::barriers::around(&tex.texture, [index, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE);
            copies.to.push(to);
            copies.back.push(back);
        }
        copies.textures.push((tex.texture.clone(), index, fp));
    }
    Entry::Parts { k, parts, several: n > 1 }
}

fn give_parts(w: &mut Work, parts: &[Part]) {
    for p in parts {
        w.arena.give(p.arena_at, p.arena_len);
        w.results.give(p.slot, u64::from(p.layout.tiles()));
        w.frame.1 = w.frame.1.saturating_sub(p.arena_len);
    }
}

/// Records `copies` into `list`: behind everything before, the textures
/// moved to copy sources and back around them.
fn record(list: &HostList, g: &Gpu, copies: &Copies) {
    crate::cardzones::own(list, "layer: output hash copies");
    crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    let l = &list.list;
    crate::barriers::record_textures(l, &copies.to);
    // SAFETY: an open list; live resources; each destination range is
    // the copy's own room in the arena.
    unsafe {
        for (from, at, into, len) in &copies.buffers {
            l.CopyBufferRegion(&g.arena, *into, from, *at, *len);
        }
        for (texture, index, fp) in &copies.textures {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&g.arena),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: *index },
            };
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
    }
    crate::barriers::record_textures(l, &copies.back);
    crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
    crate::incr::wrote(list, Some(Vec::new()));
    list.note_gpu_work();
    for (from, ..) in &copies.buffers {
        list.keep(from);
    }
}

/// The frame line's part, per frame: ranges hashed and cut, MB copied,
/// tiles hashed, commands whose hashes were never asked for.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let c: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Relaxed) as f64 / frames.max(1.0)).collect();
    tracing::debug!(
        "  output hashes, per frame: {:.1} ranges hashed, {:.1} cut, {:.1} MB copied, {:.0} tiles, {:.2} commands unread",
        c[0],
        c[1],
        c[2] / 1e6,
        c[3],
        c[4]
    );
}
