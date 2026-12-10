//! A translated compute program as a D3D12 work graph node: the finished
//! `cs_6_x` container larp's translator wrote, rewritten into a `lib_6_8`
//! library holding one `[Shader("node")]` function with broadcasting launch
//! (DirectX-Specs WorkGraphs.md, "Broadcasting launch nodes": "The
//! equivalent of compute `Dispatch()` is generated when input is present -
//! one grid of thread groups launched per input").
//!
//! The function's code is the compute program's, instruction for
//! instruction. Only the module's named metadata changes (DXIL and
//! validator version 1.8, shader model `lib 6.8`, a null entry carrying the
//! resources and shader flags, the node's entry: node shader kind,
//! broadcasting launch, a node ID, `NodeMaxDispatchGrid` [`MAX_GRID`], one
//! input record of [`RECORD_BYTES`] bytes with `uint3 SV_DispatchGrid` at
//! byte 0, the program's thread group and wave size), plus the integer
//! constants that metadata names. Appending module constants renumbers the
//! function's values, so every relative operand id that reaches a module
//! value (a global, a function, a constant) is moved by as many; operands
//! between instructions keep their distance. The `RDAT` part the library
//! needs is written as the DXIL validator 1.8 writes it.
//!
//! It works on the container, not inside the translator, so neither the
//! translator's code nor its cache keys change (`larp-gpu` `shader_cache`
//! keys translations by the text of `larp_shader::sources()`), and it works
//! for any emitter that writes larp's unabbreviated bitcode. Anything it
//! does not know (abbreviated records, an instruction record it has no
//! operand list for, a stage other than compute) is an error: no node.
//!
//! The node never declares `ResMayNotAlias`: the views of a translated
//! program alias (title memory), and DXIL 1.7 and later would otherwise let
//! the driver assume they do not.

mod bitcode;
mod rdat;

use std::collections::HashMap;

use bitcode::{Block, Item, Record, signed, unsigned_to_signed};

/// Bytes of a node's input record: the dispatch grid, three `u32`.
pub const RECORD_BYTES: u32 = 12;

/// The dispatch grid a node declares it takes at most; a work graph raises
/// or lowers it per node (`D3D12_BROADCASTING_LAUNCH_OVERRIDES::
/// pMaxDispatchGrid`). The product stays below 2^24 (DXC: "X * Y * Z product
/// may not exceed 16,777,215").
pub const MAX_GRID: [u32; 3] = [65535, 255, 1];

const MODULE: u64 = 8;
const CONSTANTS: u64 = 11;
const FUNCTION: u64 = 12;
const SYMTAB: u64 = 14;
const METADATA: u64 = 15;
const TYPES: u64 = 17;

type R<T> = Result<T, &'static str>;

/// The parts of a DXBC container.
fn parts(c: &[u8]) -> R<Vec<([u8; 4], &[u8])>> {
    let word = |at: usize| -> R<u32> {
        Ok(u32::from_le_bytes(c.get(at..at + 4).ok_or("container: short")?.try_into().unwrap()))
    };
    if c.get(..4) != Some(b"DXBC") {
        return Err("container: not DXBC");
    }
    let n = word(28)? as usize;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let at = word(32 + 4 * k)? as usize;
        let fourcc: [u8; 4] = c.get(at..at + 4).ok_or("container: short")?.try_into().unwrap();
        let len = word(at + 4)? as usize;
        out.push((fourcc, c.get(at + 8..at + 8 + len).ok_or("container: short part")?));
    }
    Ok(out)
}

/// A container of `parts`, hashed as D3D12 checks it.
fn container(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend(b"DXBC");
    out.extend([0; 16]);
    out.extend(1u16.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for (_, d) in parts {
        out.extend((offset as u32).to_le_bytes());
        offset += 8 + d.len();
    }
    for (fourcc, d) in parts {
        out.extend(*fourcc);
        out.extend((d.len() as u32).to_le_bytes());
        out.extend(*d);
    }
    let digest = larp_shader::emit::container_digest(&out);
    out[4..20].copy_from_slice(&digest);
    out
}

/// What `PSV0` says of a compute program: its thread group, required wave
/// size, and bindings.
struct Psv {
    threads: [u32; 3],
    wave: Option<u32>,
    bindings: Vec<rdat::Binding>,
}

fn psv(p: &[u8]) -> R<Psv> {
    let word = |at: usize| -> R<u32> { Ok(u32::from_le_bytes(p.get(at..at + 4).ok_or("PSV0: short")?.try_into().unwrap())) };
    let info = word(0)? as usize;
    if info < 48 {
        return Err("PSV0: runtime info too short");
    }
    let i = 4;
    if p[i + 24] != 5 {
        return Err("not a compute program");
    }
    let threads = [word(i + 36)?, word(i + 40)?, word(i + 44)?];
    let wave = match word(i + 16)? {
        0 => None,
        n => Some(n),
    };
    let mut at = 4 + info;
    let n = word(at)? as usize;
    at += 4;
    let mut bindings = Vec::with_capacity(n);
    if n > 0 {
        let stride = word(at)? as usize;
        at += 4;
        if stride < 24 {
            return Err("PSV0: bindings without kinds");
        }
        for k in 0..n {
            let b = at + k * stride;
            bindings.push(rdat::Binding {
                kind: word(b)?,
                space: word(b + 4)?,
                lower: word(b + 8)?,
                upper: word(b + 12)?,
                dxil_kind: word(b + 16)?,
            });
        }
    }
    Ok(Psv { threads, wave, bindings })
}

/// The module's tables this needs.
#[derive(Default)]
struct Module {
    /// Each type: its record code and operands.
    types: Vec<(u64, Vec<u64>)>,
    /// Globals: (value type, address space).
    globals: Vec<(u64, u64)>,
    /// Functions: type id, and whether declared only.
    functions: Vec<(u64, bool)>,
    /// Module constants: type and, for integers, the value.
    constants: Vec<(u64, Option<i64>)>,
    names: HashMap<u64, String>,
    /// Metadata by id: (record code, operands).
    mds: Vec<(u64, Vec<u64>)>,
    named: HashMap<String, Vec<u64>>,
}

impl Module {
    fn int_type(&self, bits: u64) -> Option<u64> {
        self.types.iter().position(|(code, ops)| *code == 7 && ops.first() == Some(&bits)).map(|i| i as u64)
    }

    fn void(&self, ty: u64) -> bool {
        self.types.get(ty as usize).is_some_and(|(code, _)| *code == 2)
    }

    fn bytes(&self, ty: u64) -> u64 {
        match self.types.get(ty as usize) {
            Some((7, ops)) => ops[0].div_ceil(8),
            Some((10, _)) => 2,
            Some((3, _)) | Some((8, _)) => 4,
            Some((4, _)) => 8,
            Some((11, ops)) => ops[0] * self.bytes(ops[1]),
            Some((18 | 20, ops)) => ops.iter().skip(1).map(|&t| self.bytes(t)).sum(),
            _ => 0,
        }
    }

    fn first_constant(&self) -> u64 {
        (self.globals.len() + self.functions.len()) as u64
    }

    /// The integer a metadata value names.
    fn md_int(&self, md: u64) -> Option<i64> {
        match self.mds.get(md as usize) {
            Some((2, ops)) => {
                let v = *ops.get(1)?;
                self.constants.get(v.checked_sub(self.first_constant())? as usize)?.1
            }
            _ => None,
        }
    }

    /// A node's operands (md ids; `None` for null).
    fn md_node(&self, md: u64) -> Option<Vec<Option<u64>>> {
        match self.mds.get(md as usize) {
            Some((3, ops)) => Some(ops.iter().map(|&o| o.checked_sub(1)).collect()),
            _ => None,
        }
    }
}

fn scan(module: &Block) -> R<Module> {
    let mut m = Module::default();
    let mut metadata_seen = false;
    for item in &module.items {
        match item {
            Item::Record(r) if r.code == 7 => {
                let ty = *r.ops.first().ok_or("global: no type")?;
                let flags = *r.ops.get(1).ok_or("global: no flags")?;
                if flags & 2 == 0 {
                    return Err("global: implicit type");
                }
                m.globals.push((ty, flags >> 2));
            }
            Item::Record(r) if r.code == 8 => {
                m.functions.push((*r.ops.first().ok_or("function: no type")?, r.ops.get(2) == Some(&1)));
            }
            Item::Block(b) if b.id == TYPES => {
                for item in &b.items {
                    let Item::Record(r) = item else { return Err("types: a block") };
                    if !matches!(r.code, 1 | 19) {
                        m.types.push((r.code, r.ops.clone()));
                    }
                }
            }
            Item::Block(b) if b.id == CONSTANTS => {
                let mut ty = None;
                for item in &b.items {
                    let Item::Record(r) = item else { return Err("constants: a block") };
                    match r.code {
                        1 => ty = r.ops.first().copied(),
                        4 => m.constants.push((ty.ok_or("constants: no type")?, r.ops.first().map(|&e| unsigned_to_signed(e)))),
                        _ => m.constants.push((ty.ok_or("constants: no type")?, None)),
                    }
                }
            }
            Item::Block(b) if b.id == SYMTAB => {
                for item in &b.items {
                    if let Item::Record(r) = item
                        && r.code == 1
                        && let Some((&id, chars)) = r.ops.split_first()
                    {
                        m.names.insert(id, chars.iter().map(|&c| c as u8 as char).collect());
                    }
                }
            }
            Item::Block(b) if b.id == METADATA && !metadata_seen => {
                metadata_seen = true;
                let mut name = None;
                for item in &b.items {
                    let Item::Record(r) = item else { return Err("metadata: a block") };
                    match r.code {
                        1..=3 => m.mds.push((r.code, r.ops.clone())),
                        4 => name = Some(r.ops.iter().map(|&c| c as u8 as char).collect::<String>()),
                        10 => {
                            m.named.insert(name.take().ok_or("metadata: a named node without a name")?, r.ops.clone());
                        }
                        6 => {}
                        _ => return Err("metadata: a record this does not know"),
                    }
                }
            }
            _ => {}
        }
    }
    Ok(m)
}

/// The value operands of an instruction record, by position, and whether
/// it makes a value (`None`: a record this does not know).
fn operands(code: u64, ops: &[u64], m: &Module) -> Option<(Vec<usize>, bool)> {
    Some(match code {
        2 | 28 => (vec![0, 1], true),
        3 | 26 | 20 => (vec![0], true),
        29 => (vec![0, 1, 2], true),
        38 => (vec![0, 1], true),
        46 => (vec![0, 1, 2], true),
        43 => ((2..ops.len()).collect(), true),
        44 => (vec![0, 1], false),
        10 if ops.is_empty() => (vec![], false),
        11 => (if ops.len() == 3 { vec![2] } else { vec![] }, false),
        34 => {
            if ops.get(1)? & (1 << 15) == 0 {
                return None;
            }
            let fty = *ops.get(2)?;
            let ret = match m.types.get(fty as usize)? {
                (21, f) => *f.get(1)?,
                _ => return None,
            };
            ((3..ops.len()).collect(), !m.void(ret))
        }
        _ => return None,
    })
}

/// Moves every relative operand of `function` that reaches a module value
/// (id below `first`) by `k`; finds whether it calls `dx.op.barrier` over
/// the group.
fn renumber(function: &mut Block, m: &Module, first: u64, k: u64) -> R<bool> {
    let barrier: Vec<u64> = m
        .names
        .iter()
        .filter(|(_, n)| n.as_str() == "dx.op.barrier")
        .map(|(&id, _)| id)
        .collect();
    let mut id = first;
    let mut group = false;
    for item in &mut function.items {
        let Item::Record(r) = item else { return Err("function: a nested block") };
        if r.code == 1 {
            continue;
        }
        if r.code == 16 {
            // phi: [type, (signed relative value, block)...]
            for at in (1..r.ops.len()).step_by(2) {
                let rel = unsigned_to_signed(r.ops[at]);
                let abs = id as i64 - rel;
                if abs < 0 {
                    return Err("phi: a value before the first");
                }
                if (abs as u64) < first {
                    r.ops[at] = signed(rel + k as i64);
                }
            }
            id += 1;
            continue;
        }
        let (values, makes) = operands(r.code, &r.ops, m).ok_or("function: an instruction this does not know")?;
        if r.code == 34 {
            let callee = id.checked_sub(r.ops[3]).ok_or("call: a forward callee")?;
            if barrier.contains(&callee)
                && let Some(&mode) = r.ops.get(5)
                && let Some(abs) = id.checked_sub(mode)
                && let Some(c) = abs.checked_sub(m.first_constant())
                && let Some((_, Some(v))) = m.constants.get(c as usize)
                && *v != 2
            {
                group = true;
            }
        }
        for at in values {
            let rel = r.ops[at];
            let abs = id.checked_sub(rel).ok_or("function: a forward operand")?;
            if abs < first {
                r.ops[at] = rel + k;
            }
        }
        if makes {
            id += 1;
        }
    }
    Ok(group)
}

/// Metadata and constants added to a module.
struct NewMd<'a> {
    m: &'a Module,
    i32t: u64,
    /// The first value id after the module's constants.
    first: u64,
    constants: Vec<i64>,
    ints: HashMap<i64, u64>,
    records: Vec<Record>,
    next: u64,
}

impl NewMd<'_> {
    fn push(&mut self, r: Record) -> u64 {
        self.records.push(r);
        self.next += 1;
        self.next - 1
    }

    /// A metadata value for the i32 `v`: the module's constant of that
    /// value if it has one, else a new one.
    fn int(&mut self, v: i64) -> u64 {
        if let Some(&md) = self.ints.get(&v) {
            return md;
        }
        let (m, i32t) = (self.m, self.i32t);
        let value = match m.constants.iter().position(|&(t, c)| t == i32t && c == Some(v)) {
            Some(i) => m.first_constant() + i as u64,
            None => {
                let at = self.constants.iter().position(|&c| c == v).unwrap_or_else(|| {
                    self.constants.push(v);
                    self.constants.len() - 1
                });
                self.first + at as u64
            }
        };
        let md = self.push(Record { code: 2, ops: vec![i32t, value] });
        self.ints.insert(v, md);
        md
    }

    fn node(&mut self, ops: &[Option<u64>]) -> u64 {
        self.push(Record { code: 3, ops: ops.iter().map(|o| o.map_or(0, |m| m + 1)).collect() })
    }

    fn string(&mut self, s: &str) -> u64 {
        self.push(Record { code: 1, ops: s.bytes().map(u64::from).collect() })
    }
}

/// The node of the compute program `cs` (a container larp's translator
/// wrote): a `lib_6_8` library exporting `main`.
pub fn node_of(cs: &[u8]) -> R<Vec<u8>> {
    let parts = parts(cs)?;
    let part = |f: &[u8; 4]| parts.iter().find(|(c, _)| c == f).map(|(_, d)| *d);
    let sfi0 = part(b"SFI0").ok_or("no SFI0")?;
    let psv = psv(part(b"PSV0").ok_or("no PSV0")?)?;
    let dxil = part(b"DXIL").ok_or("no DXIL")?;
    if dxil.len() < 24 || u32::from_le_bytes(dxil[0..4].try_into().unwrap()) >> 16 != 5 {
        return Err("DXIL: not a compute program");
    }
    let offset = u32::from_le_bytes(dxil[16..20].try_into().unwrap()) as usize;
    let size = u32::from_le_bytes(dxil[20..24].try_into().unwrap()) as usize;
    let code = dxil.get(8 + offset..8 + offset + size).ok_or("DXIL: short")?;
    let mut top = bitcode::read(code)?;
    let [Item::Block(module)] = top.as_mut_slice() else { return Err("bitcode: not one module") };
    if module.id != MODULE {
        return Err("bitcode: not a module");
    }
    let m = scan(module)?;
    let i32t = m.int_type(32).ok_or("no i32")?;
    let first = m.first_constant() + m.constants.len() as u64;

    // The compute entry: its function, name, resources and properties.
    let entries = m.named.get("dx.entryPoints").ok_or("no entry points")?;
    let [entry] = entries.as_slice() else { return Err("not one entry point") };
    let entry = m.md_node(*entry).ok_or("entry: not a node")?;
    let (Some(main), Some(name)) = (entry.first().copied().flatten(), entry.get(1).copied().flatten()) else {
        return Err("entry: no function");
    };
    let resources = entry.get(3).copied().flatten();
    let mut flags_pair = None;
    let mut threads_md = None;
    let mut wave = None;
    if let Some(props) = entry.get(4).copied().flatten() {
        let props = m.md_node(props).ok_or("entry properties: not a node")?;
        for pair in props.chunks(2) {
            let [Some(tag), Some(value)] = pair else { return Err("entry properties: a null") };
            match m.md_int(*tag) {
                Some(0) => flags_pair = Some((*tag, *value)),
                Some(4) => threads_md = Some(*value),
                Some(11) => {
                    let n = m.md_node(*value).and_then(|v| v.first().copied().flatten()).and_then(|v| m.md_int(v));
                    wave = Some(n.ok_or("entry: wave size")? as u32);
                }
                _ => return Err("entry properties: a tag a compute node does not take"),
            }
        }
    }
    let threads_md = threads_md.ok_or("entry: no thread group")?;
    if wave != psv.wave {
        return Err("entry: wave size differs from PSV0");
    }

    // New constants (or the module's own of the same value), then metadata.
    let mut n = NewMd { m: &m, i32t, first, constants: Vec::new(), ints: HashMap::new(), records: Vec::new(), next: m.mds.len() as u64 };
    let (one, six, eight) = (n.int(1), n.int(6), n.int(8));
    let version = n.node(&[Some(one), Some(eight)]);
    let lib = n.string("lib");
    let model = n.node(&[Some(lib), Some(six), Some(eight)]);
    let flags = flags_pair.map(|(tag, value)| n.node(&[Some(tag), Some(value)]));
    let empty = n.string("");
    let null_entry = n.node(&[None, Some(empty), None, resources, flags]);
    let id_name = n.string("main");
    let zero = n.int(0);
    let id = n.node(&[Some(id_name), Some(zero)]);
    let grid = MAX_GRID.map(|v| Some(n.int(i64::from(v))));
    let grid = n.node(&grid);
    // One input: a dispatch record (flags 0x61) of `RECORD_BYTES` bytes,
    // its grid three u32 (component type 5) at byte 0, aligned to 4.
    let (t1, t2, u32_kind, three, size, align, io) =
        (n.int(1), n.int(2), n.int(5), n.int(3), n.int(i64::from(RECORD_BYTES)), n.int(4), n.int(0x61));
    let grid_field = n.node(&[Some(zero), Some(u32_kind), Some(three)]);
    let record = n.node(&[Some(zero), Some(size), Some(t1), Some(grid_field), Some(t2), Some(align)]);
    let input = n.node(&[Some(t1), Some(io), Some(t2), Some(record)]);
    let inputs = n.node(&[Some(input)]);
    let mut props = Vec::new();
    let pairs = [(8, n.int(15)), (13, n.int(1)), (15, id), (16, n.int(-1)), (22, grid), (20, inputs), (4, threads_md)];
    for (tag, value) in pairs {
        props.push(Some(n.int(tag)));
        props.push(Some(value));
    }
    if let Some(w) = wave {
        let w = [Some(n.int(i64::from(w))), Some(zero), Some(zero)];
        let w = n.node(&w);
        props.push(Some(n.int(23)));
        props.push(Some(w));
    }
    let props = n.node(&props);
    let node_entry = n.node(&[Some(main), Some(name), None, None, Some(props)]);
    let NewMd { constants: new_constants, records: mut mds, .. } = n;
    let k = new_constants.len() as u64;
    let renamed: [(&str, Vec<u64>); 4] = [
        ("dx.version", vec![version]),
        ("dx.valver", vec![version]),
        ("dx.shaderModel", vec![model]),
        ("dx.entryPoints", vec![null_entry, node_entry]),
    ];

    // Rewrite the module.
    let mut group = None;
    let mut group_shared = 0u64;
    for (ty, space) in &m.globals {
        if *space == 3 {
            group_shared += m.bytes(*ty);
        }
    }
    let mut metadata_seen = false;
    for item in &mut module.items {
        let Item::Block(b) = item else { continue };
        match b.id {
            CONSTANTS if k > 0 => {
                b.items.push(Item::Record(Record { code: 1, ops: vec![i32t] }));
                for &v in &new_constants {
                    b.items.push(Item::Record(Record { code: 4, ops: vec![signed(v)] }));
                }
            }
            METADATA if !metadata_seen => {
                metadata_seen = true;
                let at = b.items.iter().position(|it| matches!(it, Item::Record(r) if r.code == 4)).unwrap_or(b.items.len());
                let new: Vec<Item> = std::mem::take(&mut mds).into_iter().map(Item::Record).collect();
                b.items.splice(at..at, new);
                let mut name: Option<String> = None;
                for it in &mut b.items {
                    let Item::Record(r) = it else { continue };
                    match r.code {
                        4 => name = Some(r.ops.iter().map(|&c| c as u8 as char).collect()),
                        10 => {
                            if let Some((_, ops)) = renamed.iter().find(|(n, _)| Some(*n) == name.as_deref()) {
                                r.ops = ops.clone();
                            }
                        }
                        _ => {}
                    }
                }
            }
            FUNCTION => {
                if group.is_some() {
                    return Err("more than one function body");
                }
                group = Some(renumber(b, &m, first, k)?);
            }
            _ => {}
        }
    }
    for (n, _) in &renamed {
        if !m.named.contains_key(*n) {
            return Err("a named metadata the module lacks");
        }
    }
    let requires_group = group.ok_or("no function body")?;
    let code = bitcode::write(&top);

    let mut dxil_out = Vec::with_capacity(24 + code.len());
    dxil_out.extend((6u32 << 16 | 0x68).to_le_bytes());
    dxil_out.extend((((24 + code.len()) / 4) as u32).to_le_bytes());
    dxil_out.extend(b"DXIL");
    dxil_out.extend(0x108u32.to_le_bytes());
    dxil_out.extend(16u32.to_le_bytes());
    dxil_out.extend((code.len() as u32).to_le_bytes());
    dxil_out.extend(&code);
    let features = u64::from_le_bytes(sfi0.get(..8).ok_or("SFI0: short")?.try_into().unwrap());
    let rdat = rdat::rdat(
        &rdat::NodeFacts {
            bindings: &psv.bindings,
            threads: psv.threads,
            wave_size: psv.wave,
            group_shared_bytes: group_shared as u32,
            features,
            requires_group,
        },
        MAX_GRID,
    );
    let hash = [0u8; 20];
    Ok(container(&[(b"SFI0", sfi0), (b"RDAT", &rdat), (b"HASH", &hash), (b"DXIL", &dxil_out)]))
}

/// Whether the bitcode of the container `cs` reads and writes back to the
/// same bytes (for the tests: what this reads is all there is).
#[doc(hidden)]
pub fn bitcode_round_trips(cs: &[u8]) -> bool {
    let Ok(parts) = parts(cs) else { return false };
    let Some((_, dxil)) = parts.iter().find(|(c, _)| c == b"DXIL") else { return false };
    let size = u32::from_le_bytes(dxil[20..24].try_into().unwrap()) as usize;
    let code = &dxil[24..24 + size];
    bitcode::read(code).is_ok_and(|items| bitcode::write(&items) == code)
}

#[cfg(test)]
mod tests {
    #[test]
    fn signed_operands_round_trip() {
        for v in [0i64, 1, -1, 5, -77, 1 << 40] {
            assert_eq!(super::unsigned_to_signed(super::signed(v)), v);
        }
    }
}
