//! Console containers for native programs: the inverse of
//! [`larp_shader::native_programs`] and of the parts `translate` reads.
//!
//! [`write`] lays out a DXBC container the way `larp_shader::native` and
//! `larp_shader::emit` read one:
//!
//! ```text
//! DXBC header (digest as `emit::container_digest` computes it), then parts:
//! SFI0  8 zero bytes
//! ISG1  input rows        } 32-byte rows + names, from [`Signatures`]
//! OSG1  output rows       }
//! PSG1  per-primitive rows (mesh programs only)
//! PSV0  runtime info v1 (v2 with thread counts), no resources, the string
//!       and semantic-index tables, then 16-byte elements with each row's
//!       interpolation mode (`emit::psv_interps`, the mesh thread count)
//! DXIL  program header (kind, SM 6.5), "DXIL", then at +0x18 an XDAT index:
//!         kind 0x07 the bitcode (an LLVM-magic stub: `translate` never reads
//!                   bitcode; `DxilProgram::parse` only checks the magic),
//!         kind 0x10 16 bytes "larpfuzz" + u64 salt (see below),
//!         kind 0x0d one XBCH blob per program (zlib FSSM, one record each)
//! ```
//!
//! What `translate` reads besides the native payload: the `ISG1`/`OSG1`/
//! `PSG1` rows (inputs, outputs and their 16-bit halves), `PSV0` (the
//! interpolation modes and a mesh program's thread count), and two hashes:
//! the BLAKE3 of the whole container and of the `DXIL` part, which key the
//! per-title rules of `emit::by_hash` (and `emit::sites`); a third key, the
//! code's length and FNV, only ever matches the title's own code. The
//! bitcode is never parsed past its magic.
//!
//! No title rule fires for a written container: every container carries a
//! `larpfuzz` blob in its `DXIL` part, which no title's part has, so both
//! hash keys are of bytes no title container has. On top of that [`write`]
//! checks: it compares `rules_for` of the container with that of the same
//! container under another salt. The program-keyed parts of the digest are
//! the same for both, so they agree only if no hash-keyed rule fires for
//! either (both salts hitting a 64-bit table key is not a real event); on a
//! disagreement it moves to the next salt.

use larp_shader::native::{
    ComputeIo, ExportPatch, MeshIo, PsInput, StageIo, Usage, VsInput, VsOutput,
};
use larp_shader::{Container, FourCC, HwStage, NativeProgram, ResourceType, RootType};

/// One row of a signature part (`ISG1`, `OSG1`, `PSG1`) and its `PSV0`
/// element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SigRow {
    pub name: String,
    pub index: u32,
    /// `D3D_NAME` (0 arbitrary, 1 position, 2 clip distance, 64 target...).
    pub system_value: u32,
    /// `D3D_REGISTER_COMPONENT_TYPE`: 1 u32, 2 i32, 3 f32; 4, 5, 6 their
    /// 16-bit forms (larp reads those as 16-bit on the console).
    pub component: u32,
    /// `None`: no register (depth, coverage...).
    pub register: Option<u32>,
    pub mask: u8,
    /// Read (inputs) or never-written (outputs) mask, as the validator
    /// writes it.
    pub rw_mask: u8,
    /// DXIL interpolation mode for `PSV0` (0 undefined, 1 constant, 2
    /// linear, 4 noperspective...).
    pub interp: u8,
}

impl SigRow {
    fn new(
        name: &str,
        index: u32,
        system_value: u32,
        component: u32,
        register: Option<u32>,
        mask: u8,
    ) -> Self {
        SigRow {
            name: name.into(),
            index,
            system_value,
            component,
            register,
            mask,
            rw_mask: 0,
            interp: 0,
        }
    }
}

/// The signature rows and `PSV0` settings of a container.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Signatures {
    pub inputs: Vec<SigRow>,
    pub outputs: Vec<SigRow>,
    /// Mesh per-primitive outputs (`PSG1`); written only when non-empty or
    /// the program is a mesh program.
    pub primitives: Vec<SigRow>,
    /// `numthreads` for `PSV0` runtime info v2; `None` writes v1 (a mesh
    /// program's group then falls back to its lane count in `translate`).
    pub num_threads: Option<[u32; 3]>,
    /// Write a `PSV0` part at all (without one `translate` takes DXC's
    /// default interpolation modes).
    pub psv0: bool,
}

/// A program the container format cannot carry as given (so it would not
/// read back equal).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteError(pub String);

impl std::fmt::Display for WriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for WriteError {}

fn bad(what: impl Into<String>) -> WriteError {
    WriteError(what.into())
}

/// A full console container holding `program` that `translate` accepts.
/// Panics on a program the format cannot carry ([`try_write`]).
pub fn write(program: &NativeProgram, sig: &Signatures) -> Vec<u8> {
    try_write(std::slice::from_ref(program), sig)
        .unwrap_or_else(|e| panic!("container::write: {e}"))
}

/// [`write`] of several programs (one XBCH blob each, in order; e.g. a
/// vertex program with its geometry-shader variant). `native_programs` of
/// the `DXIL` part gives them back in this order.
pub fn try_write(programs: &[NativeProgram], sig: &Signatures) -> Result<Vec<u8>, WriteError> {
    if programs.is_empty() {
        return Err(bad("no program"));
    }
    if programs.len() > 60 {
        return Err(bad("more programs than an XDAT index holds"));
    }
    let blobs = programs.iter().map(xbch).collect::<Result<Vec<_>, _>>()?;
    let main = programs
        .iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .unwrap_or(&programs[0]);
    for salt in 0u64.. {
        let c = assemble(main, &blobs, sig, salt);
        let other = assemble(main, &blobs, sig, salt ^ 1 << 63);
        if larp_shader::emit::rules_for(&c) == larp_shader::emit::rules_for(&other) {
            return Ok(c);
        }
    }
    unreachable!()
}

/// The signatures [`write`] needs for `program` by default: its `StageIo`
/// rows (16-bit rows and the free partner rows of packed pairs included),
/// the position a vertex or mesh program exports, the targets (and depth,
/// stencil, coverage) a pixel program exports, and `PSV0` with the
/// interpolation its `SPI_PS_INPUT_ADDR` enables.
pub fn signatures_for(program: &NativeProgram) -> Signatures {
    let mut s = Signatures {
        psv0: true,
        ..Default::default()
    };
    match &program.io {
        StageIo::Vs { inputs, outputs } => {
            s.inputs = vs_inputs(inputs);
            s.outputs = vertex_outputs(outputs.iter(), exports_position(program));
        }
        StageIo::Ms(ms) => {
            s.outputs = vertex_outputs(
                ms.outputs.iter().filter(|o| o.param & 0x80 == 0),
                exports_position(program),
            );
            s.primitives = param_rows(ms.outputs.iter().filter(|o| o.param & 0x80 != 0), &[], 1);
            s.num_threads = Some([ms.threads, 1, 1]);
        }
        StageIo::Ps {
            inputs,
            input_addr,
            db_shader_control,
            patches,
        } => {
            s.inputs = ps_inputs(inputs, *input_addr);
            s.outputs = ps_outputs(program, patches, *db_shader_control);
        }
        StageIo::Cs(cs) => s.num_threads = Some(cs.threads),
        StageIo::None => {}
    }
    s
}

impl Signatures {
    /// The rows and `PSV0` settings of an existing container (for
    /// re-writing its programs with [`write`]). Rows keep their order,
    /// names, masks and component types; interpolation comes from `PSV0`.
    pub fn from_container(bytes: &[u8]) -> Result<Signatures, larp_shader::ShaderError> {
        let c = Container::parse(bytes)?;
        let rows = |fourcc| {
            c.part(fourcc)
                .map_or(Ok(Vec::new()), |p| parse_rows(p.data))
        };
        let mut s = Signatures {
            inputs: rows(FourCC::ISG1)?,
            outputs: rows(FourCC::OSG1)?,
            primitives: rows(FourCC::PSG1)?,
            num_threads: None,
            psv0: c.part(FourCC::PSV0).is_some(),
        };
        if let Some(psv) = c.part(FourCC::PSV0) {
            read_psv(psv.data, &mut s);
        }
        Ok(s)
    }
}

// ---- signatures ----

fn usage_name(u: Usage) -> (String, u32) {
    match u {
        Usage::Generic => ("TEXCOORD".into(), 0),
        Usage::ClipDistance => ("SV_ClipDistance".into(), 2),
        Usage::Other(n) => (format!("ATTR{n}_"), 0),
    }
}

fn row_of(usage: Usage, row: u8, mask: u8, half: bool) -> SigRow {
    let (name, sv) = usage_name(usage);
    let mask = if mask == 0 { 1 } else { mask };
    SigRow::new(
        &name,
        u32::from(row),
        sv,
        if half { 6 } else { 3 },
        Some(u32::from(row)),
        mask,
    )
}

fn vs_inputs(inputs: &[VsInput]) -> Vec<SigRow> {
    let mut out: Vec<SigRow> = Vec::new();
    for i in inputs {
        match out
            .iter_mut()
            .find(|r| r.register == Some(u32::from(i.row)))
        {
            Some(r) => r.mask |= i.mask,
            None => out.push(row_of(i.usage, i.row, i.mask, false)),
        }
    }
    for r in &mut out {
        r.rw_mask = r.mask;
    }
    out
}

/// Rows of `entries` (by their `row`), then for each packed pair whose
/// second row no entry names a free 16-bit row after it, as larp takes the
/// partner (`lower::half_outputs`). `taken`: rows already used.
fn param_rows<'a>(
    entries: impl Iterator<Item = &'a VsOutput> + Clone,
    taken: &[u32],
    interp: u8,
) -> Vec<SigRow> {
    let mut out: Vec<SigRow> = Vec::new();
    for o in entries.clone() {
        if out.iter().any(|r| r.register == Some(u32::from(o.row))) {
            continue;
        }
        let mut r = row_of(o.usage, o.row, 0xf, o.fp16);
        r.interp = interp;
        out.push(r);
    }
    let mut used: Vec<u32> = out
        .iter()
        .filter_map(|r| r.register)
        .chain(taken.iter().copied())
        .collect();
    let mut packed: Vec<&VsOutput> = entries.filter(|o| o.fp16 && o.pack2).collect();
    packed.sort_by_key(|o| o.row);
    for o in packed {
        let next = (u32::from(o.row) + 1..)
            .find(|r| !used.contains(r))
            .expect("a free row");
        used.push(next);
        let mut r = SigRow::new("TEXCOORD", next, 0, 6, Some(next), 0xf);
        r.interp = interp;
        out.push(r);
    }
    out
}

/// Export targets the stored code names (`None` if it does not decode).
fn export_targets(program: &NativeProgram) -> Option<Vec<u8>> {
    let insts = larp_shader::gfx10::decode(&program.code).ok()?;
    Some(
        insts
            .iter()
            .filter_map(|i| match i.fields(program.wave64) {
                larp_shader::gfx10::Fields::Exp { target, .. } => Some(target),
                _ => None,
            })
            .collect(),
    )
}

/// Whether a vertex or mesh program exports `pos0` (or its code does not
/// decode, when a position row is the safer guess).
fn exports_position(program: &NativeProgram) -> bool {
    export_targets(program).is_none_or(|t| t.contains(&12))
}

/// Per-vertex rows, after an `SV_Position` row (at the first row no entry
/// names) when `position`.
fn vertex_outputs<'a>(
    entries: impl Iterator<Item = &'a VsOutput> + Clone,
    position: bool,
) -> Vec<SigRow> {
    let mut out = Vec::new();
    let mut taken = Vec::new();
    if position {
        let named: Vec<u32> = entries.clone().map(|o| u32::from(o.row)).collect();
        let pos = (0..).find(|r| !named.contains(r)).expect("a free row");
        let mut r = SigRow::new("SV_Position", 0, 1, 3, Some(pos), 0xf);
        r.interp = 4;
        out.push(r);
        taken.push(pos);
    }
    out.extend(param_rows(entries, &taken, 2));
    out
}

fn ps_inputs(inputs: &[PsInput], input_addr: u32) -> Vec<SigRow> {
    // PERSP_* (bits 0-3) else LINEAR_* (bits 3-5): perspective or not;
    // centroid when only a centroid pair is enabled.
    let persp = input_addr & 0x7 != 0 || input_addr & 0x38 == 0;
    let centroid = if persp {
        input_addr & 0x7 == 0x4
    } else {
        input_addr & 0x38 == 0x20
    };
    let smooth = match (persp, centroid) {
        (true, false) => 2,
        (true, true) => 3,
        (false, false) => 4,
        (false, true) => 5,
    };
    let mut out: Vec<SigRow> = Vec::new();
    for i in inputs {
        match out
            .iter_mut()
            .find(|r| r.register == Some(u32::from(i.row)))
        {
            Some(r) => r.mask |= i.mask,
            None => {
                let mut r = row_of(i.usage, i.row, i.mask, i.fp16);
                r.interp = if i.flat { 1 } else { smooth };
                out.push(r);
            }
        }
    }
    let mut used: Vec<u32> = out.iter().filter_map(|r| r.register).collect();
    for i in inputs
        .iter()
        .filter(|i| i.fp16 && i.pack2 && i.row2 != i.row)
    {
        if !used.contains(&u32::from(i.row2)) {
            used.push(u32::from(i.row2));
            let mut r = row_of(i.usage, i.row2, 0xf, true);
            r.interp = if i.flat { 1 } else { smooth };
            out.push(r);
        }
    }
    let mut missing: Vec<&PsInput> = inputs
        .iter()
        .filter(|i| i.fp16 && i.pack2 && i.row2 == i.row)
        .collect();
    missing.sort_by_key(|i| i.row);
    for i in missing {
        let next = (u32::from(i.row) + 1..)
            .find(|r| !used.contains(r))
            .expect("a free row");
        used.push(next);
        let mut r = SigRow::new("TEXCOORD", next, 0, 6, Some(next), 0xf);
        r.interp = if i.flat { 1 } else { smooth };
        out.push(r);
    }
    for r in &mut out {
        r.rw_mask = r.mask;
    }
    // System values the hardware loads into VGPRs (SPI_PS_INPUT_ADDR):
    // the position (bits 8-11) and front face (bit 12).
    let taken: Vec<u32> = out.iter().filter_map(|o| o.register).collect();
    let mut free = (0u32..).filter(move |r| !taken.contains(r));
    let pos = (input_addr >> 8 & 0xF) as u8;
    if pos != 0 {
        let reg = free.next().expect("a free row");
        let mut r = SigRow::new("SV_Position", 0, 1, 3, Some(reg), 0xf);
        r.rw_mask = pos;
        r.interp = 4;
        out.push(r);
    }
    if input_addr >> 12 & 1 != 0 {
        let reg = free.next().expect("a free row");
        let mut r = SigRow::new("SV_IsFrontFace", 0, 9, 1, Some(reg), 0x1);
        r.rw_mask = 1;
        r.interp = 1;
        out.push(r);
    }
    out
}

fn ps_outputs(
    program: &NativeProgram,
    patches: &[ExportPatch],
    db_shader_control: u32,
) -> Vec<SigRow> {
    let mut mrts: Vec<u8> = patches.iter().map(|p| p.mrt).collect();
    mrts.extend(
        export_targets(program)
            .unwrap_or_default()
            .into_iter()
            .filter(|&t| t < 8),
    );
    mrts.sort_unstable();
    mrts.dedup();
    let mut out: Vec<SigRow> = mrts
        .iter()
        .map(|&n| SigRow::new("SV_Target", u32::from(n), 64, 3, Some(u32::from(n)), 0xf))
        .collect();
    // DB_SHADER_CONTROL: Z_EXPORT_ENABLE, STENCIL_TEST_VAL_EXPORT_ENABLE,
    // MASK_EXPORT_ENABLE.
    if db_shader_control & 1 != 0 {
        out.push(SigRow::new("SV_Depth", 0, 65, 3, None, 1));
    }
    if db_shader_control & 2 != 0 {
        out.push(SigRow::new("SV_StencilRef", 0, 69, 1, None, 1));
    }
    if db_shader_control & 4 != 0 {
        out.push(SigRow::new("SV_Coverage", 0, 66, 1, None, 1));
    }
    for r in &mut out {
        r.rw_mask = !r.mask & 0xf;
    }
    out
}

fn parse_rows(part: &[u8]) -> Result<Vec<SigRow>, larp_shader::ShaderError> {
    use larp_shader::ShaderError::Malformed;
    let u32_at = |at: usize| {
        part.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .ok_or(Malformed("signature out of bounds"))
    };
    let count = u32_at(0)? as usize;
    let base = u32_at(4)? as usize;
    (0..count)
        .map(|i| {
            let at = base + 32 * i;
            let name_at = u32_at(at + 4)? as usize;
            let name = part
                .get(name_at..)
                .and_then(|s| s.split(|&b| b == 0).next())
                .ok_or(Malformed("signature name out of bounds"))?;
            let register = u32_at(at + 20)?;
            let masks = part
                .get(at + 24..at + 26)
                .ok_or(Malformed("signature out of bounds"))?;
            Ok(SigRow {
                name: String::from_utf8_lossy(name).into_owned(),
                index: u32_at(at + 8)?,
                system_value: u32_at(at + 12)?,
                component: u32_at(at + 16)?,
                register: (register != u32::MAX).then_some(register),
                mask: masks[0],
                rw_mask: masks[1],
                interp: 0,
            })
        })
        .collect()
}

fn read_psv(d: &[u8], s: &mut Signatures) {
    let u32_at = |at: usize| {
        d.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    let Some(info) = u32_at(0).map(|n| n as usize) else {
        return;
    };
    if info >= 48
        && let (Some(x), Some(y), Some(z)) = (u32_at(4 + 36), u32_at(4 + 40), u32_at(4 + 44))
    {
        s.num_threads = Some([x, y, z]);
    }
    if info < 36 {
        return;
    }
    let counts =
        [d.get(4 + 28), d.get(4 + 29), d.get(4 + 30)].map(|c| c.copied().unwrap_or(0) as usize);
    let mut pos = 4 + info;
    let Some(res) = u32_at(pos) else { return };
    pos += 4;
    if res > 0 {
        let Some(size) = u32_at(pos) else { return };
        pos += 4 + (res * size) as usize;
    }
    let Some(strings) = u32_at(pos) else { return };
    pos += 4 + strings as usize;
    let Some(indexes) = u32_at(pos) else { return };
    pos += 4 + 4 * indexes as usize;
    let Some(size) = u32_at(pos).map(|n| n as usize) else {
        return;
    };
    pos += 4;
    if size < 14 {
        return;
    }
    let mut k = 0;
    for (rows, count) in [&mut s.inputs, &mut s.outputs, &mut s.primitives]
        .into_iter()
        .zip(counts)
    {
        for i in 0..count {
            let Some(e) = d.get(pos + (k + i) * size..pos + (k + i + 1) * size) else {
                return;
            };
            let alloc = e[10] >> 6 & 1 != 0;
            let (row, col) = (u32::from(e[9]), (e[10] >> 4) & 3);
            let found = rows.iter_mut().find(|r| match r.register {
                Some(reg) if alloc => reg == row && r.mask.trailing_zeros().min(3) as u8 == col,
                None if !alloc => psv_kind(r.system_value) == e[11],
                _ => false,
            });
            if let Some(r) = found {
                r.interp = e[13];
            }
        }
        k += count;
    }
}

/// `D3D_NAME` to the DXIL semantic kind (as `emit::signature` maps it).
fn psv_kind(system_value: u32) -> u8 {
    match system_value {
        1 => 3,
        2 => 6,
        3 => 7,
        4 => 4,
        5 => 5,
        6 => 1,
        7 => 10,
        8 => 2,
        9 => 13,
        10 => 12,
        64 => 16,
        65 => 17,
        66 => 14,
        67 => 19,
        68 => 18,
        69 => 20,
        70 => 15,
        23 => 28,
        25 => 30,
        _ => 0,
    }
}

fn psv_component(c: u32) -> u8 {
    match c {
        1 => 5, // u32
        2 => 4, // i32
        3 => 9, // f32
        4 => 7, // u16
        5 => 6, // i16
        6 => 8, // f16
        _ => 0,
    }
}

fn signature_part(rows: &[SigRow]) -> Vec<u8> {
    let mut out = Vec::new();
    put32(&mut out, rows.len() as u32);
    put32(&mut out, 8);
    let mut names = Vec::new();
    let names_at = 8 + 32 * rows.len() as u32;
    for r in rows {
        let offset = names_at + names.len() as u32;
        names.extend(r.name.as_bytes());
        names.push(0);
        for v in [
            0,
            offset,
            r.index,
            r.system_value,
            r.component,
            r.register.unwrap_or(u32::MAX),
        ] {
            put32(&mut out, v);
        }
        out.extend([r.mask, r.rw_mask, 0, 0]);
        put32(&mut out, 0);
    }
    out.extend(names);
    pad4(&mut out);
    out
}

fn psv_part(program: &NativeProgram, sig: &Signatures) -> Vec<u8> {
    let info_size = if sig.num_threads.is_some() { 48 } else { 36 };
    let mut info = vec![0u8; info_size];
    let stage: u8 = match program.stage {
        HwStage::Ps => 0,
        HwStage::Vs => 1,
        HwStage::Cs => 5,
        HwStage::Ms => 13,
        HwStage::Gs => 2,
        HwStage::Hs => 3,
        HwStage::Ls | HwStage::Es => 1,
    };
    let lanes = if program.wave64 { 64 } else { 32 };
    if let StageIo::Ms(ms) = &program.io {
        info[0..4].copy_from_slice(&ms.lds_bytes.to_le_bytes());
        info[12..14].copy_from_slice(&(ms.max_vertices as u16).to_le_bytes());
        info[14..16].copy_from_slice(&(ms.max_primitives as u16).to_le_bytes());
        info[26] = ms.topology;
    }
    info[16..20].copy_from_slice(&(lanes as u32).to_le_bytes());
    info[20..24].copy_from_slice(&(lanes as u32).to_le_bytes());
    info[24] = stage;
    info[28] = sig.inputs.len() as u8;
    info[29] = sig.outputs.len() as u8;
    info[30] = sig.primitives.len() as u8;
    let vectors = |rows: &[SigRow]| {
        rows.iter()
            .filter_map(|r| r.register)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0) as u8
    };
    info[31] = vectors(&sig.inputs);
    info[32] = vectors(&sig.outputs);
    if let Some(t) = sig.num_threads {
        for (k, n) in t.iter().enumerate() {
            info[36 + 4 * k..40 + 4 * k].copy_from_slice(&n.to_le_bytes());
        }
    }
    let mut out = Vec::new();
    put32(&mut out, info_size as u32);
    out.extend(info);
    put32(&mut out, 0); // resources
    let all: Vec<&SigRow> = sig
        .inputs
        .iter()
        .chain(&sig.outputs)
        .chain(&sig.primitives)
        .collect();
    let mut strings = vec![0u8];
    let mut name_at = Vec::new();
    for r in &all {
        name_at.push(strings.len() as u32);
        strings.extend(r.name.as_bytes());
        strings.push(0);
    }
    pad4(&mut strings);
    put32(&mut out, strings.len() as u32);
    out.extend(strings);
    put32(&mut out, all.len() as u32);
    for r in &all {
        put32(&mut out, r.index);
    }
    put32(&mut out, 16);
    for (k, r) in all.iter().enumerate() {
        put32(&mut out, name_at[k]);
        put32(&mut out, k as u32);
        let col = r.mask.trailing_zeros().min(3) as u8;
        let cols = r.mask.count_ones().max(1) as u8;
        out.extend([
            1,
            r.register.unwrap_or(0) as u8,
            cols | col << 4 | u8::from(r.register.is_some()) << 6,
            psv_kind(r.system_value),
            psv_component(r.component),
            r.interp,
            0,
            0,
        ]);
    }
    out
}

// ---- the native payload ----

const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
const RECORD_SIZE: usize = 0x54;
const MS_CODE: usize = 0x45c;

fn usage_raw(u: Usage) -> Result<u8, WriteError> {
    match u {
        Usage::Generic => Ok(6),
        Usage::ClipDistance => Ok(7),
        Usage::Other(n @ (6 | 7)) => Err(bad(format!(
            "Usage::Other({n}) reads back as a named usage"
        ))),
        Usage::Other(n) => Ok(n),
    }
}

fn root_raw(r: RootType) -> Result<u32, WriteError> {
    Ok(match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 3,
        RootType::ImmediateSampler => 4,
        RootType::ResourceHeap => 5,
        RootType::SamplerHeap => 6,
        RootType::Other(n @ (0 | 1 | 3 | 4 | 5 | 6)) => {
            return Err(bad(format!(
                "RootType::Other({n}) reads back as a named type"
            )));
        }
        RootType::Other(n) => n,
    })
}

fn resource_raw(r: ResourceType) -> Result<u8, WriteError> {
    Ok(match r {
        ResourceType::Srv => 0,
        ResourceType::Sampler => 1,
        ResourceType::Cbv => 2,
        ResourceType::Uav => 3,
        ResourceType::Other(n @ 0..=3) => {
            return Err(bad(format!(
                "ResourceType::Other({n}) reads back as a named type"
            )));
        }
        ResourceType::Other(n) => n,
    })
}

fn slot_offset(stage: HwStage) -> usize {
    match stage {
        HwStage::Ls => 0x08,
        HwStage::Hs => 0x10,
        HwStage::Es => 0x18,
        HwStage::Gs => 0x20,
        HwStage::Vs => 0x28,
        HwStage::Ps => 0x30,
        HwStage::Ms => 0x48,
        HwStage::Cs => 0x60,
    }
}

/// Stage data (after the record), with the code placed in it for a mesh
/// program (at `E+0x45c`, as stored) or `None` to append it.
fn stage_data(p: &NativeProgram) -> Result<(Vec<u8>, Option<usize>), WriteError> {
    let mut d;
    let mut code_at = None;
    match (&p.io, p.stage) {
        (
            StageIo::Ps {
                inputs,
                input_addr,
                db_shader_control,
                patches,
            },
            HwStage::Ps,
        ) => {
            d = vec![0u8; 0x14c + 8 * (4 + 400)];
            if inputs.len() > 32 {
                return Err(bad("more than 32 pixel inputs"));
            }
            for (k, i) in inputs.iter().enumerate() {
                if i.mask > 0xf {
                    return Err(bad("an input mask past 4 channels"));
                }
                let flags = u8::from(i.flat) | u8::from(i.fp16) << 3 | u8::from(i.pack2) << 4;
                d[0x24 + 8 * k..0x24 + 8 * k + 8].copy_from_slice(&[
                    usage_raw(i.usage)?,
                    i.row,
                    i.mask,
                    i.attr,
                    0,
                    i.row2,
                    i.attr,
                    flags,
                ]);
            }
            set32(&mut d, 0x124, inputs.len() as u32);
            set32(&mut d, 0x134, *input_addr);
            set32(&mut d, 0x138, *db_shader_control);
            let size = patches.first().map_or(0, |x| x.code.len());
            if size > 10 {
                return Err(bad("an export patch over 10 dwords"));
            }
            set32(&mut d, 0x148, size as u32);
            for mrt in 0..8 {
                set32(&mut d, 0x14c + mrt * 404, u32::MAX);
            }
            let mut last = None;
            for x in patches {
                if x.code.len() != size {
                    return Err(bad("export patches of different sizes"));
                }
                if x.mrt >= 8 || last.is_some_and(|l| x.mrt <= l) {
                    return Err(bad("export patches not in increasing MRT order below 8"));
                }
                last = Some(x.mrt);
                if x.offset == u32::MAX || (x.offset as usize + size) * 4 > p.code.len() {
                    return Err(bad("an export patch outside the code"));
                }
                let at = 0x14c + usize::from(x.mrt) * 404;
                set32(&mut d, at, x.offset);
                // Every format slot gets the code; slot 9 (32_ABGR) is the
                // one read.
                for slot in 0..10 {
                    for (k, w) in x.code.iter().enumerate() {
                        set32(&mut d, at + 4 + slot * 40 + 4 * k, *w);
                    }
                }
            }
        }
        (StageIo::Vs { inputs, outputs }, HwStage::Vs) => {
            d = vec![0u8; 0x18c];
            vertex_data(&mut d, inputs, outputs)?;
        }
        (StageIo::Ms(ms), HwStage::Ms) => {
            d = vec![0u8; MS_CODE];
            mesh_data(&mut d, ms, p)?;
            code_at = Some(MS_CODE);
        }
        (StageIo::Cs(ComputeIo { rsrc2, threads }), HwStage::Cs) => {
            d = vec![0u8; 0x34];
            set32(&mut d, 0x24, *rsrc2);
            for (k, t) in threads.iter().enumerate() {
                set32(&mut d, 0x28 + 4 * k, *t);
            }
        }
        (StageIo::None, HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs) => d = Vec::new(),
        (io, stage) => return Err(bad(format!("{stage:?} program with {} I/O", io_name(io)))),
    }
    Ok((d, code_at))
}

fn io_name(io: &StageIo) -> &'static str {
    match io {
        StageIo::None => "no",
        StageIo::Vs { .. } => "vertex",
        StageIo::Ps { .. } => "pixel",
        StageIo::Cs(_) => "compute",
        StageIo::Ms(_) => "mesh",
    }
}

fn vertex_data(d: &mut [u8], inputs: &[VsInput], outputs: &[VsOutput]) -> Result<(), WriteError> {
    if inputs.len() > 32 || outputs.len() > 32 {
        return Err(bad("more than 32 vertex inputs or outputs"));
    }
    for (k, i) in inputs.iter().enumerate() {
        if i.mask > 0xf {
            return Err(bad("an input mask past 4 channels"));
        }
        let highest = 7u8.saturating_sub(i.mask.leading_zeros() as u8);
        d[0x24 + 5 * k..0x24 + 5 * k + 5].copy_from_slice(&[
            usage_raw(i.usage)?,
            i.row,
            i.mask,
            i.vgpr,
            highest,
        ]);
    }
    set32(d, 0xc4, inputs.len() as u32);
    for (k, o) in outputs.iter().enumerate() {
        let flags = u8::from(o.fp16) | u8::from(o.pack2) << 1;
        d[0xc8 + 6 * k..0xc8 + 6 * k + 6].copy_from_slice(&[
            usage_raw(o.usage)?,
            o.row,
            o.param,
            o.row,
            o.param & 0x7f,
            flags,
        ]);
    }
    set32(d, 0x188, outputs.len() as u32);
    Ok(())
}

fn mesh_data(d: &mut [u8], ms: &MeshIo, p: &NativeProgram) -> Result<(), WriteError> {
    vertex_data(d, &[], &ms.outputs)?;
    let half =
        |v: u32, what: &str| u16::try_from(v).map_err(|_| bad(format!("mesh {what} past 16 bits")));
    // SPI_VS_OUT_CONFIG (exported params - 1), SPI_SHADER_POS_FORMAT,
    // PA_CL_VS_OUT_CNTL, VGT_STRMOUT_CONFIG, SPI_SHADER_PGM_RSRC2_GS,
    // VGT_GS_OUT_PRIM_TYPE, VGT_GS_INSTANCE_CNT, SPI_SHADER_IDX_FORMAT.
    let params = ms.outputs.iter().filter(|o| o.param & 0x80 == 0).count() as u32;
    set32(d, 0x18c, params.saturating_sub(1) << 1);
    set32(d, 0x190, 4);
    set32(d, 0x194, ms.clip_cntl);
    set32(d, 0x1a0, u32::from(ms.topology));
    set32(d, 0x1a8, 1);
    let user_sgprs = p
        .layout
        .iter()
        .map(|e| u32::from(e.user_data) + e.sgprs)
        .max()
        .unwrap_or(0);
    let info = 0x448;
    d[info..info + 2].copy_from_slice(&half(ms.threads, "thread count")?.to_le_bytes());
    d[info + 2..info + 4].copy_from_slice(&half(ms.max_vertices, "vertex limit")?.to_le_bytes());
    d[info + 4..info + 6]
        .copy_from_slice(&half(ms.max_primitives, "primitive limit")?.to_le_bytes());
    d[info + 6] = user_sgprs.min(255) as u8;
    d[info + 7] = ms.topology;
    Ok(())
}

fn root_entries(p: &NativeProgram) -> Result<(Vec<u8>, Vec<u8>), WriteError> {
    let mut layout = Vec::new();
    for e in &p.layout {
        for v in [
            root_raw(e.root)?,
            e.table_offset_dwords,
            e.sgprs,
            e.base_register,
        ] {
            put32(&mut layout, v);
        }
        layout.extend([e.user_data, e.slot, 0, 0]);
    }
    let mut used = Vec::new();
    for e in &p.used {
        let root = u8::try_from(root_raw(e.root)?)
            .map_err(|_| bad("a used resource's root type past 8 bits"))?;
        used.extend([resource_raw(e.kind)?, root, 0, 0]);
        for v in [e.table_offset_dwords, e.lower_bound, e.stride] {
            put32(&mut used, v);
        }
        used.extend([e.dwords, e.user_data, e.slot, 0]);
    }
    Ok((layout, used))
}

/// The FSSM image of one program: header, payload with its record.
fn fssm(p: &NativeProgram) -> Result<Vec<u8>, WriteError> {
    if p.vgprs > 256 {
        return Err(bad("more than 256 VGPRs"));
    }
    let mut payload = vec![0u8; 0x68];
    set64(&mut payload, 0, 6);
    for at in (0x08..0x68).step_by(8) {
        set64(&mut payload, at, ABSENT);
    }
    let record = payload.len();
    set64(&mut payload, slot_offset(p.stage), record as u64);
    payload.resize(record + RECORD_SIZE, 0);
    let (data, code_in_data) = stage_data(p)?;
    let data_at = payload.len();
    payload.extend(&data);
    let code_at = match code_in_data {
        Some(at) => data_at + at,
        None => {
            align(&mut payload, 256);
            payload.len()
        }
    };
    payload.truncate(payload.len().min(code_at));
    payload.resize(code_at, 0);
    payload.extend(&p.code);
    align(&mut payload, 8);
    let (layout, used) = root_entries(p)?;
    let layout_at = payload.len();
    payload.extend(&layout);
    let used_at = payload.len();
    payload.extend(&used);
    align(&mut payload, 8);
    let r = &mut payload[record..record + RECORD_SIZE];
    set64(r, 0, code_at as u64);
    set64(r, 8, p.code.len() as u64);
    set32(r, 0x14, if p.wave64 { 0 } else { 1 << 5 });
    set64(
        r,
        0x28,
        if p.layout.is_empty() {
            0
        } else {
            layout_at as u64
        },
    );
    set64(r, 0x30, if p.used.is_empty() { 0 } else { used_at as u64 });
    set32(r, 0x38, p.layout.len() as u32);
    set32(r, 0x3c, p.used.len() as u32);
    let lds = match &p.io {
        StageIo::Ms(ms) => ms.lds_bytes,
        StageIo::Cs(cs) => cs.lds_bytes(),
        _ => 0,
    };
    set32(r, 0x4c, lds);
    set32(r, 0x50, u32::from(p.vgprs) | 106 << 20);
    let mut out = b"FSSM".to_vec();
    put32(&mut out, 0x101);
    out.extend((payload.len() as u64).to_le_bytes());
    out.extend(payload);
    Ok(out)
}

fn xbch(p: &NativeProgram) -> Result<Vec<u8>, WriteError> {
    let raw = fssm(p)?;
    let mut buf = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (packed, rc) = zlib_rs::compress_slice(&mut buf, &raw, zlib_rs::DeflateConfig::default());
    if rc != zlib_rs::ReturnCode::Ok {
        return Err(bad("zlib failed"));
    }
    let mut out = b"XBCH".to_vec();
    put32(&mut out, 3);
    out.extend((packed.len() as u64).to_le_bytes());
    out.extend((raw.len() as u64).to_le_bytes());
    out.extend(&*packed);
    align(&mut out, 4);
    Ok(out)
}

fn dxil_part(main: &NativeProgram, blobs: &[Vec<u8>], salt: u64) -> Vec<u8> {
    const BITCODE: [u8; 16] = [
        0x42, 0x43, 0xC0, 0xDE, 0x35, 0x14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    let mut marker = b"larpfuzz".to_vec();
    marker.extend(salt.to_le_bytes());
    let entries = 2 + blobs.len();
    let bitcode_at = 0x18 + 12 + 12 * entries;
    let mut trailer_at = bitcode_at + BITCODE.len();
    let mut index = Vec::new();
    let mut trailer: Vec<u8> = Vec::new();
    let mut entry = |kind: u32, at: usize, len: usize| {
        put32(&mut index, kind);
        put32(&mut index, at as u32);
        put32(&mut index, len as u32);
    };
    entry(0x07, bitcode_at, BITCODE.len());
    entry(0x10, trailer_at, marker.len());
    trailer.extend(&marker);
    trailer_at += marker.len();
    for b in blobs {
        entry(0x0d, trailer_at, b.len());
        trailer.extend(b);
        trailer_at += b.len();
    }
    let kind: u32 = match main.stage {
        HwStage::Ps => 0,
        HwStage::Vs | HwStage::Ls | HwStage::Es => 1,
        HwStage::Gs => 2,
        HwStage::Hs => 3,
        HwStage::Cs => 5,
        HwStage::Ms => 13,
    };
    let mut out = Vec::new();
    put32(&mut out, kind << 16 | 6 << 4 | 5);
    put32(&mut out, 0); // size, below
    out.extend(b"DXIL");
    put32(&mut out, 0x105);
    put32(&mut out, (bitcode_at - 8) as u32);
    put32(&mut out, BITCODE.len() as u32);
    out.extend(b"XDAT");
    put32(&mut out, entries as u32);
    put32(&mut out, 0x24);
    out.extend(index);
    out.extend(BITCODE);
    out.extend(trailer);
    align(&mut out, 4);
    let dwords = (out.len() / 4) as u32;
    set32(&mut out, 4, dwords);
    out
}

fn assemble(main: &NativeProgram, blobs: &[Vec<u8>], sig: &Signatures, salt: u64) -> Vec<u8> {
    let mut parts: Vec<([u8; 4], Vec<u8>)> = vec![(*b"SFI0", vec![0; 8])];
    parts.push((*b"ISG1", signature_part(&sig.inputs)));
    parts.push((*b"OSG1", signature_part(&sig.outputs)));
    if main.stage == HwStage::Ms || !sig.primitives.is_empty() {
        parts.push((*b"PSG1", signature_part(&sig.primitives)));
    }
    if sig.psv0 {
        parts.push((*b"PSV0", psv_part(main, sig)));
    }
    parts.push((*b"DXIL", dxil_part(main, blobs, salt)));
    let header = 0x20 + 4 * parts.len();
    let mut out = Vec::new();
    out.extend(b"DXBC");
    out.extend([0u8; 16]);
    out.extend(1u16.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    put32(&mut out, 0); // total, below
    put32(&mut out, parts.len() as u32);
    let mut at = header;
    for (_, data) in &parts {
        put32(&mut out, at as u32);
        at += 8 + data.len();
    }
    for (fourcc, data) in &parts {
        out.extend(fourcc);
        put32(&mut out, data.len() as u32);
        out.extend(data);
    }
    let total = out.len() as u32;
    set32(&mut out, 0x18, total);
    let digest = larp_shader::emit::container_digest(&out);
    out[4..20].copy_from_slice(&digest);
    out
}

fn put32(out: &mut Vec<u8>, v: u32) {
    out.extend(v.to_le_bytes());
}

fn set32(out: &mut [u8], at: usize, v: u32) {
    out[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn set64(out: &mut [u8], at: usize, v: u64) {
    out[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn pad4(out: &mut Vec<u8>) {
    align(out, 4);
}

fn align(out: &mut Vec<u8>, to: usize) {
    out.resize(out.len().next_multiple_of(to), 0);
}
