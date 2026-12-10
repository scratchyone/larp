//! The `RDAT` part of a library holding one broadcasting node, written as
//! the DXIL validator 1.8 writes it (`DxilContainerAssembler.cpp`,
//! `DxilRDATWriter`): the validator makes it again from the module and
//! compares the bytes.

use std::collections::HashMap;

use crate::RECORD_BYTES;

/// The library's shader kind (`DXIL::ShaderKind::Node`).
const NODE_KIND: u32 = 15;

/// A resource binding as `PSV0` lists it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 3..5 SRV, 6.. UAV.
    pub kind: u32,
    pub space: u32,
    pub lower: u32,
    pub upper: u32,
    /// DXIL resource kind.
    pub dxil_kind: u32,
}

/// What the node's `RDAT` describes.
pub(crate) struct NodeFacts<'a> {
    /// The bindings in the module's order: CBVs, samplers, SRVs, UAVs.
    pub bindings: &'a [Binding],
    pub threads: [u32; 3],
    pub wave_size: Option<u32>,
    pub group_shared_bytes: u32,
    /// `SFI0`'s feature bits.
    pub features: u64,
    /// A group barrier (the validator's `RequiresGroup`).
    pub requires_group: bool,
}

#[derive(Default)]
struct Table {
    stride: usize,
    rows: Vec<Vec<u8>>,
    seen: HashMap<Vec<u8>, u32>,
}

impl Table {
    fn new(stride: usize) -> Self {
        Table { stride, ..Default::default() }
    }

    /// With deduplication, as validator 1.7 and later write records.
    fn insert(&mut self, words: &[u32]) -> u32 {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        debug_assert_eq!(bytes.len(), self.stride);
        let next = self.rows.len() as u32;
        *self.seen.entry(bytes.clone()).or_insert_with(|| {
            self.rows.push(bytes);
            next
        })
    }

    fn part(&self) -> Vec<u8> {
        if self.rows.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        out.extend((self.rows.len() as u32).to_le_bytes());
        out.extend((self.stride as u32).to_le_bytes());
        for r in &self.rows {
            out.extend(r);
        }
        out
    }
}

#[derive(Default)]
struct Rdat {
    strings: Vec<u8>,
    string_at: HashMap<String, u32>,
    index: Vec<u32>,
    index_at: HashMap<Vec<u32>, u32>,
}

const NULL: u32 = u32::MAX;

impl Rdat {
    fn string(&mut self, s: &str) -> u32 {
        if let Some(&at) = self.string_at.get(s) {
            return at;
        }
        let at = self.strings.len() as u32;
        self.strings.extend(s.as_bytes());
        self.strings.push(0);
        self.string_at.insert(s.into(), at);
        at
    }

    fn array(&mut self, items: &[u32]) -> u32 {
        if let Some(&at) = self.index_at.get(items) {
            return at;
        }
        let at = self.index.len() as u32;
        self.index.push(items.len() as u32);
        self.index.extend(items);
        self.index_at.insert(items.to_vec(), at);
        at
    }
}

/// The `RDAT` part of a library with one broadcasting node, `main`.
pub(crate) fn rdat(f: &NodeFacts, max_grid: [u32; 3]) -> Vec<u8> {
    let mut r = Rdat::default();
    r.string("");
    let mut resources = Table::new(32);
    let mut functions = Table::new(52);
    let mut ids = Table::new(8);
    let mut func_attribs = Table::new(8);
    let mut io_attribs = Table::new(8);
    let mut io_nodes = Table::new(8);
    let mut infos = Table::new(20);

    // Resource classes: 0 SRV, 1 UAV, 2 CBV, 3 sampler; ids count within each.
    let mut next_id = [0u32; 4];
    for b in f.bindings {
        let class = match b.kind {
            2 => 2,
            1 => 3,
            3..=5 => 0,
            _ => 1,
        };
        let id = next_id[class];
        next_id[class] += 1;
        let name = r.string("");
        resources.insert(&[class as u32, b.dxil_kind, id, b.space, b.lower, b.upper, name, 0]);
    }

    let main = r.string("main");
    let mut attribs = Vec::new();
    let id = ids.insert(&[main, 0]);
    attribs.push(func_attribs.insert(&[1, id]));
    let threads = r.array(&f.threads);
    attribs.push(func_attribs.insert(&[2, threads]));
    let grid = r.array(&max_grid);
    attribs.push(func_attribs.insert(&[7, grid]));
    let attribs = r.array(&attribs);
    // The input: a dispatch record (flags 0x61) of `RECORD_BYTES` bytes, its
    // grid three u32 (component type 5) at byte 0, aligned to 4.
    let input = [
        io_attribs.insert(&[4, RECORD_BYTES]),
        io_attribs.insert(&[5, (3 | 5 << 2) << 16]),
        io_attribs.insert(&[8, 4]),
    ];
    let input = r.array(&input);
    let input = io_nodes.insert(&[0x61, input]);
    let inputs = r.array(&[input]);
    let outputs = r.array(&[]);
    let info = infos.insert(&[1, f.group_shared_bytes, attribs, outputs, inputs]);

    let feature = f.features | if f.requires_group { 0x200 << 32 } else { 0 };
    let wave = f.wave_size.unwrap_or(0) & 0xff;
    functions.insert(&[
        main,
        main,
        NULL,
        NULL,
        NODE_KIND,
        0,
        0,
        feature as u32,
        (feature >> 32) as u32,
        1 << NODE_KIND,
        NODE_KIND << 16 | 0x68,
        wave | wave << 8,
        info,
    ]);

    // Parts in the order the validator adds them (empty ones left out):
    // strings, resources, functions, index arrays, raw bytes, subobjects,
    // node ids, node function attributes, node io attributes, io nodes,
    // node shader infos.
    let index: Vec<u8> = r.index.iter().flat_map(|w| w.to_le_bytes()).collect();
    let parts: [(u32, Vec<u8>); 9] = [
        (1, r.strings.clone()),
        (3, resources.part()),
        (4, functions.part()),
        (2, index),
        (7, ids.part()),
        (9, func_attribs.part()),
        (8, io_attribs.part()),
        (10, io_nodes.part()),
        (11, infos.part()),
    ];
    let parts: Vec<_> = parts.into_iter().filter(|(_, p)| !p.is_empty()).collect();
    let mut out = Vec::new();
    out.extend(0x10u32.to_le_bytes());
    out.extend((parts.len() as u32).to_le_bytes());
    let mut offset = 8 + 4 * parts.len();
    for (_, p) in &parts {
        out.extend((offset as u32).to_le_bytes());
        offset += 8 + p.len().next_multiple_of(4);
    }
    for (kind, p) in &parts {
        out.extend(kind.to_le_bytes());
        out.extend((p.len().next_multiple_of(4) as u32).to_le_bytes());
        out.extend(p);
        out.resize(out.len().next_multiple_of(4), 0);
    }
    out
}
