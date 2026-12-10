//! The console state a program runs against, made of a seed, and how a host
//! binds it for one translation of the program.
//!
//! A [`World`] is console-level and translation-independent: the values of
//! the root constants, and the bytes of every buffer the root signature can
//! reach (each view of each table the program's used-resource list names,
//! and each root view), keyed by what the console calls them ([`BufKey`]).
//! Both translations under comparison (and a console-semantics oracle) run
//! against the same world.
//!
//! A [`Plan`] is that world laid out for one [`HostShader`] by the binding
//! contract of `larp_shader::emit` (module notes there): user data in root
//! constants (a table's dword is its list's byte offset in `t252` times 8),
//! table lists in `t<SLOT_TABLES>` naming view-heap slots, raw views of the
//! buffers in the heap, `t<SLOT_SHIFTS>` all zero (every view begins on 16
//! bytes), `t<SLOT_STRIDES>` the element size of each slot's view, an empty
//! title-memory directory `t<SLOT_MEMORY>` with its fault list
//! `u<SLOT_FAULTS>`, root views at their own buffers. What is left out is
//! listed in the README (typed views, textures, title memory by address).

use std::collections::BTreeMap;

use larp_shader::emit::{self, HostShader};
use larp_shader::native::{NativeProgram, ResourceType, RootType, StageIo};

use super::values::{Rng, fill};

/// A console buffer by how the console reaches it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BufKey {
    /// View `entry` (32 bytes a descriptor) of the table of root parameter `slot`.
    Table { slot: u8, entry: u32 },
    /// The root view of root parameter `slot`.
    Root { slot: u8 },
    /// Bytes the title keeps in its graphics heap (constants read in place).
    TitleHeap,
    /// The host's fault list of title-memory pages (`u<SLOT_FAULTS>`).
    Faults,
}

impl std::fmt::Display for BufKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BufKey::Table { slot, entry } => write!(f, "table{slot}[{entry}]"),
            BufKey::Root { slot } => write!(f, "root{slot}"),
            BufKey::TitleHeap => write!(f, "title-heap"),
            BufKey::Faults => write!(f, "faults"),
        }
    }
}

/// What view of a console buffer the host makes: what the program's
/// instructions take the descriptor as ([`views`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum View {
    /// A raw view; `stride` is the element size the console's descriptor
    /// gives (`t<SLOT_STRIDES>`), for indexed (`idxen`) accesses.
    Raw { stride: u32 },
    /// A typed buffer view (`buffer_load_format`, `buffer_store_format`) of a
    /// DXGI format.
    Typed { format: u32 },
    /// An image of `dim` (the MIMG dim field: 0 1D, 1 2D, 2 3D, 3 cube, 4 1D
    /// array, 5 2D array): width, height, and depth or layers, and its DXGI
    /// format: four floats a texel ([`R32G32B32A32_FLOAT`]), or [`R32_UINT`]
    /// for an image the code takes atomics on.
    Image { dim: u8, size: [u32; 3], format: u32 },
}

/// DXGI_FORMAT_R32_FLOAT.
pub const R32_FLOAT: u32 = 41;
/// DXGI_FORMAT_R32G32B32A32_FLOAT.
pub const R32G32B32A32_FLOAT: u32 = 2;
/// DXGI_FORMAT_R32_UINT.
pub const R32_UINT: u32 = 42;

/// Bytes of an element of a typed view's float format (R32G32B32A32 2,
/// R32G32B32 6, R32G32 16, R32 41).
pub fn format_bytes(format: u32) -> u32 {
    match format {
        R32_UINT => 4,
        2 => 16,
        6 => 12,
        16 => 8,
        _ => 4,
    }
}

impl View {
    pub fn image(dim: u8) -> View {
        let size = match dim & 7 {
            0 => [64, 1, 1],
            2 => [64, 64, 8],
            3 => [64, 64, 6],
            4 => [64, 8, 1],
            5 => [64, 64, 8],
            _ => [64, 64, 1],
        };
        View::Image { dim: dim & 7, size, format: R32G32B32A32_FLOAT }
    }

    /// Bytes of the buffer, or of the image's texels row by row.
    pub fn bytes(self, buffer_bytes: usize) -> usize {
        match self {
            View::Image { size: [w, h, d], format, .. } => (w * h * d * format_bytes(format)) as usize,
            _ => buffer_bytes,
        }
    }

    fn parse(s: &str) -> Option<View> {
        let f: Vec<&str> = s.split(':').collect();
        Some(match f.as_slice() {
            ["raw"] => View::Raw { stride: 4 },
            ["raw", n] | ["structured", n] => View::Raw { stride: n.parse().ok()? },
            ["typed"] => View::Typed { format: R32_FLOAT },
            ["typed", n] => View::Typed { format: n.parse().ok()? },
            ["image", d] => View::image(d.parse().ok()?),
            _ => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct ConsoleBuffer {
    pub key: BufKey,
    pub kind: ResourceType,
    pub writable: bool,
    pub view: View,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct World {
    /// Root constants by (root parameter, dword).
    pub constants: BTreeMap<(u8, u32), u32>,
    pub buffers: Vec<ConsoleBuffer>,
    /// Thread groups dispatched (x, y, z).
    pub groups: [u32; 3],
    /// The program's thread-group size.
    pub threads: [u32; 3],
    pub seed: u64,
    /// Table entries (root parameter, entry) the code takes as different views.
    pub conflicts: Vec<(u8, u32)>,
}

/// Bounds of the world, from the program's `.meta` sidecar when it has one.
#[derive(Debug, Clone)]
pub struct Bounds {
    pub buffer_bytes: usize,
    /// Bytes of each writable buffer (`uav0_bytes`), when more than `buffer_bytes`.
    pub uav_bytes: usize,
    /// Views made for each table range the used-resource list names.
    pub entries_per_range: u32,
    pub max_groups: u32,
    /// Groups to dispatch (`dispatch=XxYxZ`); else 1 to `max_groups` in x, by seed.
    pub dispatch: Option<[u32; 3]>,
    /// `view=<root parameter>:<byte offset in its table>:<kind>[:arg]` lines, where
    /// kind is raw[:stride], structured:stride, typed[:DXGI format] or
    /// image:<dim>: views the program's code does not show.
    pub views: Vec<(u8, u32, View)>,
}

impl Default for Bounds {
    fn default() -> Self {
        Bounds { buffer_bytes: 64 << 10, uav_bytes: 0, entries_per_range: 8, max_groups: 3, dispatch: None, views: Vec::new() }
    }
}

impl Bounds {
    /// `key=value` lines (`buffer_bytes=65536`); unknown keys are ignored.
    pub fn from_meta(text: &str) -> Self {
        let mut b = Bounds::default();
        for l in text.lines() {
            let Some((k, v)) = l.split_once('=') else { continue };
            if k.trim() == "view" {
                let f: Vec<&str> = v.trim().splitn(3, ':').collect();
                if let [p, o, kind] = f[..]
                    && let (Ok(p), Ok(o), Some(view)) = (p.parse(), o.parse(), View::parse(kind))
                {
                    b.views.push((p, o, view));
                }
                continue;
            }
            if k.trim() == "dispatch" {
                let g: Vec<u32> = v.trim().split('x').filter_map(|x| x.parse().ok()).collect();
                if let [x, y, z] = g[..] {
                    b.dispatch = Some([x.clamp(1, 64), y.clamp(1, 64), z.clamp(1, 64)]);
                }
                continue;
            }
            let Ok(v) = v.trim().parse::<u64>() else { continue };
            match k.trim() {
                "buffer_bytes" => b.buffer_bytes = (v as usize).next_multiple_of(256).clamp(256, 16 << 20),
                "uav0_bytes" | "uav_bytes" => b.uav_bytes = (v as usize).next_multiple_of(256).clamp(256, 16 << 20),
                "entries_per_range" => b.entries_per_range = (v as u32).clamp(1, 256),
                "max_groups" => b.max_groups = (v as u32).clamp(1, 64),
                _ => {}
            }
        }
        b
    }
}

/// The table entries a used-resource range starts at: descriptors are 32
/// bytes (8 dwords) in a view table.
fn first_entry(table_offset_dwords: u32) -> u32 {
    table_offset_dwords / 8
}

/// The views the program's own code takes its table descriptors as, by
/// (root parameter, table entry): traced by larp's resource tracker
/// (`resource::track`) to the scalar load of the descriptor, and taken from
/// the instruction that uses it. Empty where the program cannot be traced.
pub fn views(p: &NativeProgram) -> BTreeMap<(u8, u32), View> {
    views_and_conflicts(p).0
}

/// [`views`], and the entries the code takes as two different views (an
/// image read as 2D in one place and as a cube in another, say): undefined
/// on a host, where one view has one dimension and format.
pub fn views_and_conflicts(p: &NativeProgram) -> (BTreeMap<(u8, u32), View>, Vec<(u8, u32)>) {
    let (v, c, _) = view_uses(p);
    (v, c)
}

/// [`views_and_conflicts`], and each use: (root parameter, entry, instruction, view).
pub fn view_uses(p: &NativeProgram) -> (BTreeMap<(u8, u32), View>, Vec<(u8, u32)>, Vec<(u8, u32, &'static str, View)>) {
    let mut uses = Vec::new();
    let mut out: BTreeMap<(u8, u32), View> = BTreeMap::new();
    let mut conflicts = Vec::new();
    let empty = (BTreeMap::new(), Vec::new(), Vec::new());
    let Ok(prog) = larp_shader::spill::build(p) else { return empty };
    let Ok(res) = larp_shader::resource::track(&prog, &p.layout, p.stage, None) else { return empty };
    for d in &res.descriptors {
        if d.role != larp_shader::resource::Role::Resource {
            continue;
        }
        let Some(inst) = prog.blocks.get(d.site.0).and_then(|b| b.insts.get(d.site.1)) else { continue };
        let name = inst.name();
        let view = match &inst.fields {
            larp_shader::gfx10::Fields::Image { dim, .. } if name.starts_with("image_atomic") => {
                let View::Image { dim, size, .. } = View::image(*dim) else { unreachable!() };
                View::Image { dim, size, format: R32_UINT }
            }
            larp_shader::gfx10::Fields::Image { dim, .. } => View::image(*dim),
            larp_shader::gfx10::Fields::Buffer { format: None, .. }
                if name.starts_with("buffer_load_format") || name.starts_with("buffer_store_format") =>
            {
                // The float format of as many channels as the access moves.
                let format = match name.rsplit('_').next() {
                    Some("xy") => 16,
                    Some("xyz") => 6,
                    Some("xyzw") => R32G32B32A32_FLOAT,
                    _ => R32_FLOAT,
                };
                View::Typed { format }
            }
            larp_shader::gfx10::Fields::Buffer { .. } => View::Raw { stride: 4 },
            _ => continue,
        };
        for leaf in d.source.leaves() {
            let larp_shader::resource::Source::Loaded { load, first } = leaf else { continue };
            let Some((_, addr)) = res.scalar.iter().find(|(site, _)| site == load) else { continue };
            let Some(param) = p.layout.get(addr.param) else { continue };
            if param.root != RootType::Table || addr.dynamic.is_some() {
                continue;
            }
            let byte = addr.offset.wrapping_add(u32::from(*first) * 4);
            let at = (param.slot, byte / 32);
            uses.push((at.0, at.1, name, view));
            match out.get(&at) {
                None => {
                    out.insert(at, view);
                }
                // A raw access to a typed view's buffer is one the host serves either way.
                Some(&old) if old == view || matches!((old, view), (View::Typed { .. } | View::Raw { .. }, View::Raw { .. })) => {}
                Some(&View::Raw { .. }) if matches!(view, View::Typed { .. }) => {
                    out.insert(at, view);
                }
                // Fewer channels read from a wider format: the widest view serves all.
                Some(&View::Typed { format: a }) if let View::Typed { format: b } = view => {
                    if format_bytes(b) > format_bytes(a) {
                        out.insert(at, view);
                    }
                }
                // Atomics need a one-channel integer image; other accesses read its x.
                Some(&View::Image { dim: da, format: fa, .. }) if let View::Image { dim: db, format: fb, .. } = view && da == db => {
                    if fb == R32_UINT && fa != R32_UINT {
                        out.insert(at, view);
                    }
                }
                Some(_) => {
                    if !conflicts.contains(&at) {
                        conflicts.push(at);
                    }
                }
            }
        }
    }
    (out, conflicts, uses)
}

/// The world of `p` for `seed`.
pub fn world(p: &NativeProgram, seed: u64, bounds: &Bounds) -> World {
    let (mut views, mut conflicts) = views_and_conflicts(p);
    for &(slot, byte, v) in &bounds.views {
        views.insert((slot, byte / 32), v);
        conflicts.retain(|&c| c != (slot, byte / 32));
    }
    let mut constants = BTreeMap::new();
    let mut buffers: BTreeMap<BufKey, ConsoleBuffer> = BTreeMap::new();
    for param in &p.layout {
        match param.root {
            RootType::Constants => {
                let mut r = Rng::stream(seed, &format!("const{}", param.slot));
                for d in 0..param.sgprs.max(1) {
                    constants.insert((param.slot, d), super::values::edge_word(&mut r));
                }
            }
            RootType::Descriptor => {
                let kind = p
                    .used
                    .iter()
                    .find(|u| u.slot == param.slot && u.root == RootType::Descriptor)
                    .map_or(ResourceType::Srv, |u| u.kind);
                let key = BufKey::Root { slot: param.slot };
                buffers.insert(key, buffer(seed, key, kind, View::Raw { stride: 4 }, bounds));
            }
            _ => {}
        }
    }
    for u in &p.used {
        if u.root != RootType::Table || matches!(u.kind, ResourceType::Sampler | ResourceType::Other(_)) {
            continue;
        }
        let first = first_entry(u.table_offset_dwords);
        for e in first..first + bounds.entries_per_range {
            let key = BufKey::Table { slot: u.slot, entry: e };
            // A later range's own kind wins over an earlier range running into it.
            if e != first && buffers.contains_key(&key) {
                continue;
            }
            let view = views.get(&(u.slot, e)).copied().unwrap_or(View::Raw { stride: 4 });
            buffers.insert(key, buffer(seed, key, u.kind, view, bounds));
        }
    }
    // Views the code shows in tables the used-resource list leaves out.
    for (&(slot, e), &view) in &views {
        let key = BufKey::Table { slot, entry: e };
        if !buffers.contains_key(&key) {
            let kind = p.used.iter().find(|u| u.slot == slot).map_or(ResourceType::Srv, |u| u.kind);
            buffers.insert(key, buffer(seed, key, kind, view, bounds));
        }
    }
    let title = BufKey::TitleHeap;
    buffers.insert(title, buffer(seed, title, ResourceType::Srv, View::Raw { stride: 4 }, bounds));
    let threads = match &p.io {
        StageIo::Cs(c) => c.threads,
        _ => [1, 1, 1],
    };
    let mut r = Rng::stream(seed, "groups");
    let groups = bounds.dispatch.unwrap_or([1 + r.below(u64::from(bounds.max_groups)) as u32, 1, 1]);
    World { constants, buffers: buffers.into_values().collect(), groups, threads, seed, conflicts }
}

fn buffer(seed: u64, key: BufKey, kind: ResourceType, view: View, bounds: &Bounds) -> ConsoleBuffer {
    let mut r = Rng::stream(seed, &key.to_string());
    let size = if kind == ResourceType::Uav { bounds.buffer_bytes.max(bounds.uav_bytes) } else { bounds.buffer_bytes };
    let bytes = fill(&mut r, view.bytes(size));
    ConsoleBuffer { key, kind, writable: kind == ResourceType::Uav, view, bytes }
}

/// Where a plan's bytes lie: the read-only arena (shader resource views) or
/// the writable one (unordered access views).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arena {
    Read,
    Write,
    /// Zeros the executor keeps ([`ZERO_BYTES`]): host tables that hold
    /// nothing in a synthetic world (view shifts, the title-memory directory).
    Zero,
    /// The executor's table of strides (`t<SLOT_STRIDES>`): 4 bytes at
    /// every slot but 0 (every view of a synthetic world is a raw one).
    Strides,
}

/// Bytes of the executor's zero buffer.
pub const ZERO_BYTES: u64 = emit::MEMORY_PAGES as u64 * 8;

/// A raw buffer view: arena, byte offset, bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub arena: Arena,
    pub offset: u64,
    pub len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootKind {
    Cbv,
    Srv,
    Uav,
}

/// A host binding of a world for one translation.
#[derive(Debug, Clone)]
pub struct Plan {
    /// Root parameter 0: the user-data dwords.
    pub user_data: Vec<u32>,
    pub read: Vec<u8>,
    pub write: Vec<u8>,
    /// View-heap slots; slots not named hold null views.
    pub heap: Vec<(u32, Span, View)>,
    /// The `t<SLOT_STRIDES>` dword of each heap slot below `heap_size`.
    pub strides: Vec<u32>,
    pub heap_size: u32,
    /// Root views in root-parameter order (after the user data).
    pub root_views: Vec<(RootKind, u8, Span)>,
    /// What is compared afterwards: every writable console buffer.
    pub outputs: Vec<(BufKey, Span)>,
    pub groups: [u32; 3],
}

const LIST_ENTRIES: u64 = 256;

struct Arenas {
    read: Vec<u8>,
    write: Vec<u8>,
}

impl Arenas {
    fn put(&mut self, arena: Arena, bytes: &[u8]) -> Span {
        let v = match arena {
            Arena::Read => &mut self.read,
            Arena::Write => &mut self.write,
            Arena::Zero | Arena::Strides => return Span { arena, offset: 0, len: bytes.len() as u64 },
        };
        // 512: where a texture's texels may begin in a copy.
        v.resize(v.len().next_multiple_of(512), 0);
        let offset = v.len() as u64;
        v.extend_from_slice(bytes);
        Span { arena, offset, len: bytes.len() as u64 }
    }
}

/// `w` laid out for `s`; `title_limit` is the view-title limit the program
/// was translated under ([`emit::view_title_limit`]).
pub fn plan(s: &HostShader, w: &World, title_limit: u32) -> Result<Plan, String> {
    let mut a = Arenas { read: Vec::new(), write: Vec::new() };
    let mut heap = Vec::new();
    let mut spans: BTreeMap<BufKey, Span> = BTreeMap::new();
    let mut slots: BTreeMap<BufKey, u32> = BTreeMap::new();
    let mut outputs = Vec::new();
    // Heap slot 0 stays null; the title's views from 1, below the limit.
    let mut next_slot = 1u32;
    for b in &w.buffers {
        let arena = if b.writable { Arena::Write } else { Arena::Read };
        let span = a.put(arena, &b.bytes);
        spans.insert(b.key, span);
        if b.writable {
            outputs.push((b.key, span));
        }
        if matches!(b.key, BufKey::Table { .. }) {
            if next_slot >= title_limit {
                return Err("more views than the title's heap slots".into());
            }
            heap.push((next_slot, span, b.view));
            slots.insert(b.key, next_slot);
            next_slot += 1;
        }
    }
    let heap_view = emit::heap_view_slot();
    if let Some(&span) = spans.get(&BufKey::TitleHeap) {
        heap.push((heap_view, span, View::Raw { stride: 4 }));
    }
    let heap_size = (heap_view + 8).max(emit::view_heap_limit() + 1).max(next_slot + 1);
    let mut strides = vec![0u32; heap_size as usize];
    for &(slot, _, view) in &heap {
        strides[slot as usize] = match view {
            View::Raw { stride } => stride,
            View::Typed { format } => format_bytes(format),
            View::Image { .. } => 0,
        };
    }

    // Table lists (t252): one region of LIST_ENTRIES dwords per table.
    let mut tables: Vec<u8> = w
        .buffers
        .iter()
        .filter_map(|b| if let BufKey::Table { slot, .. } = b.key { Some(slot) } else { None })
        .collect();
    tables.extend(s.user_data.iter().filter(|u| u.root == RootType::Table).map(|u| u.slot));
    tables.sort_unstable();
    tables.dedup();
    let mut lists = vec![0u32; tables.len().max(1) * LIST_ENTRIES as usize];
    for (region, &t) in tables.iter().enumerate() {
        for (k, &slot) in &slots {
            if let BufKey::Table { slot: ts, entry } = *k
                && ts == t
                && u64::from(entry) < LIST_ENTRIES
            {
                lists[region * LIST_ENTRIES as usize + entry as usize] = slot;
            }
        }
    }
    let list_offset = |t: u8| tables.iter().position(|&x| x == t).map(|r| r as u64 * LIST_ENTRIES * 4);

    let mut user_data = vec![0u32; s.user_data_dwords() as usize];
    for u in &s.user_data {
        let v = match u.root {
            RootType::Constants => {
                let mut r = Rng::stream(w.seed, &format!("const{}:{}", u.slot, u.dword));
                w.constants.get(&(u.slot, u.dword)).copied().unwrap_or_else(|| super::values::edge_word(&mut r))
            }
            RootType::Table => list_offset(u.slot).map_or(0, |o| (o * 8) as u32),
            RootType::Other(emit::USER_GROUP_COARSE) => emit::GROUP_COARSE_AS_MADE,
            RootType::Other(emit::USER_QUAD_MASK) => 0xf,
            // Heap bases, view biases, the group base, the zero row, title addresses
            // (no title memory: every page faults and reads zeros).
            _ => 0,
        };
        if let Some(d) = user_data.get_mut(u.index as usize) {
            *d = v;
        }
    }

    let words = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();

    let mut views: Vec<(u8, u8)> = Vec::new();
    views.extend(s.root_cbvs.iter().map(|&r| (r, 0)));
    views.extend(s.root_srvs.iter().map(|&r| (r, 1)));
    views.extend(s.root_uavs.iter().map(|&r| (r, 2)));
    views.sort_unstable();
    views.dedup();
    let mut root_views = Vec::new();
    let mut own: BTreeMap<(u8, u8), Span> = BTreeMap::new();
    for (slot, kind) in views {
        let rk = match kind {
            0 => RootKind::Cbv,
            1 => RootKind::Srv,
            _ => RootKind::Uav,
        };
        let span = if let Some(&sp) = own.get(&(slot, kind)) {
            sp
        } else {
            let sp = match (rk, slot) {
                (RootKind::Srv, emit::SLOT_TABLES) => a.put(Arena::Read, &words(&lists)),
                (RootKind::Srv, emit::SLOT_SHIFTS) => Span { arena: Arena::Zero, offset: 0, len: u64::from(emit::SLOT_STRIDES_COUNT) * 4 },
                (RootKind::Srv, emit::SLOT_STRIDES) => Span { arena: Arena::Strides, offset: 0, len: u64::from(emit::SLOT_STRIDES_COUNT) * 4 },
                (RootKind::Srv, emit::SLOT_MEMORY) => Span { arena: Arena::Zero, offset: 0, len: ZERO_BYTES },
                (RootKind::Uav, emit::SLOT_FAULTS) => {
                    let sp = a.put(Arena::Write, &vec![0; emit::MEMORY_FAULTS as usize * 4]);
                    outputs.push((BufKey::Faults, sp));
                    sp
                }
                (RootKind::Cbv, k) if (emit::SLOT_TABLE_CBVS..emit::SLOT_TABLE_CBVS + emit::TABLE_CBVS_MOST).contains(&k) => {
                    let place = s.table_cbvs.get(usize::from(k - emit::SLOT_TABLE_CBVS)).copied();
                    let key = place.map(|(p, d)| BufKey::Table { slot: p, entry: d / 8 });
                    match key.and_then(|k| spans.get(&k)) {
                        Some(&sp) => Span { len: sp.len.min(64 << 10), ..sp },
                        None => a.put(Arena::Read, &vec![0; 256]),
                    }
                }
                (rk, slot) => {
                    let key = BufKey::Root { slot };
                    match spans.get(&key) {
                        Some(&sp) if (rk == RootKind::Uav) == (sp.arena == Arena::Write) => sp,
                        _ => {
                            let mut r = Rng::stream(w.seed, &key.to_string());
                            let bytes = fill(&mut r, 64 << 10);
                            if rk == RootKind::Uav {
                                let sp = a.put(Arena::Write, &bytes);
                                outputs.push((key, sp));
                                sp
                            } else {
                                a.put(Arena::Read, &bytes)
                            }
                        }
                    }
                }
            };
            own.insert((slot, kind), sp);
            sp
        };
        let span = if rk == RootKind::Cbv { Span { len: span.len.min(64 << 10), ..span } } else { span };
        root_views.push((rk, slot, span));
    }
    Ok(Plan {
        user_data,
        read: a.read,
        write: a.write,
        heap,
        strides,
        heap_size,
        root_views,
        outputs,
        groups: w.groups,
    })
}
