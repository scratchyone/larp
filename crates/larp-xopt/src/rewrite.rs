//! Function reordering: moves the chosen functions, whole and byte for
//! byte, into a new code section in the chosen order.
//!
//! Each moved function keeps its bytes and its offset modulo 64 (so its
//! loops keep their alignment); only the 32-bit displacements of its
//! branches, calls and RIP-relative operands that point outside it are
//! recomputed, so each still names the same absolute address, or a moved
//! function's new entry. Its old entry becomes `jmp new` (every pointer to
//! it, in data or code, stays valid and keeps its value), the rest of its
//! old body `int3`. Direct calls and jumps elsewhere that name its entry
//! with a 32-bit displacement are aimed at the new entry. The exception
//! directory is rewritten: the moved functions' entries name their new
//! ranges with their original unwind data.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, bail};
use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, Instruction, OpKind};

use crate::analyze::Analysis;
use crate::pe::{DIR_EXCEPTION, Pe, RuntimeFunction, SCN_CODE, SCN_EXEC, SCN_INIT_DATA, SCN_READ};

/// Whether execution can continue at the instruction after `i`.
fn falls_through(i: &Instruction) -> bool {
    !matches!(
        i.flow_control(),
        FlowControl::Return | FlowControl::UnconditionalBranch | FlowControl::IndirectBranch | FlowControl::Exception
    ) && !matches!(i.code(), Code::Int3)
}

pub struct Plan {
    /// Function begin RVAs to move, in layout order.
    pub order: Vec<u32>,
    /// Split sampled functions into a hot and a cold part (blocks with no samples).
    pub split: bool,
    /// Samples by code RVA (sampled instructions and call sites), for splitting.
    pub heat: std::collections::BTreeMap<u32, u64>,
}

pub struct Rewritten {
    pub pe: Pe,
    /// old begin -> new begin
    pub moved: HashMap<u32, u32>,
    pub retargeted_sites: usize,
    pub skipped: Vec<(u32, &'static str)>,
}

fn is_rel32_branch(i: &Instruction) -> bool {
    matches!(i.op0_kind(), OpKind::NearBranch64)
        && matches!(
            i.flow_control(),
            FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch | FlowControl::Call
        )
        && !matches!(i.code(), Code::Jmp_rel8_64)
        && !i.code().is_jcc_short()
        && !matches!(
            i.code(),
            Code::Jrcxz_rel8_64 | Code::Jecxz_rel8_64 | Code::Loop_rel8_64_RCX | Code::Loope_rel8_64_RCX | Code::Loopne_rel8_64_RCX
        )
}

/// Where the 32-bit field to recompute lies in `i` (decoded from `bytes`), and the absolute address it names.
fn outbound_field(i: &Instruction, d_offsets: &iced_x86::ConstantOffsets, lo: u64, hi: u64) -> Result<Option<(usize, u64)>, &'static str> {
    let len = i.len();
    if matches!(i.op0_kind(), OpKind::NearBranch64)
        && matches!(i.flow_control(), FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch | FlowControl::Call)
    {
        let t = i.near_branch64();
        if t >= lo && t < hi {
            return Ok(None);
        }
        if !is_rel32_branch(i) {
            return Err("short branch out of the function");
        }
        return Ok(Some((len - 4, t)));
    }
    if matches!(i.code(), Code::Xbegin_rel32 | Code::Xbegin_rel16) {
        return Err("xbegin");
    }
    if i.is_ip_rel_memory_operand() {
        if !d_offsets.has_displacement() || d_offsets.displacement_size() != 4 {
            return Err("odd RIP-relative encoding");
        }
        return Ok(Some((d_offsets.displacement_offset(), i.ip_rel_memory_address())));
    }
    Ok(None)
}

/// What moving the planned functions takes: new code to place at `text_rva`,
/// byte writes into the image, and the moved functions' new table entries.
pub struct Layout {
    pub text_rva: u32,
    pub text: Vec<u8>,
    /// (rva, bytes) to write over the image.
    pub patches: Vec<(u32, Vec<u8>)>,
    /// The moved functions' new `.pdata` entries (original unwind data).
    pub new_entries: Vec<RuntimeFunction>,
    /// old begin -> new begin
    pub moved: HashMap<u32, u32>,
    pub retargeted_sites: usize,
    pub skipped: Vec<(u32, &'static str)>,
    /// Functions split into a hot and a cold part.
    pub split: usize,
}

/// Where a recomputed 32-bit field points.
#[derive(Clone, Copy)]
enum Target {
    /// A branch to an absolute address (a moved function's entry is replaced by its new entry).
    Branch(u64),
    /// An address used as data (RIP-relative operand): kept as it is.
    Data(u64),
    /// An instruction of the same function, by its old address.
    Local(u64),
}

struct Fix {
    /// Offset of the 4-byte field in its fragment, and of the end of its instruction.
    at: usize,
    end: usize,
    target: Target,
}

struct Frag {
    bytes: Vec<u8>,
    fixes: Vec<Fix>,
    /// Old instruction address -> offset in this fragment.
    ips: Vec<(u64, usize)>,
}

/// One function's new code: one fragment, or a hot and a cold one.
struct Emitted {
    begin: u32,
    end: u32,
    hot: Frag,
    cold: Option<Frag>,
}

/// Blocks of a function: (first instruction index, one past the last).
fn blocks(insts: &[Instruction], lo: u64, hi: u64) -> Vec<(usize, usize)> {
    let mut leader = vec![false; insts.len()];
    let idx: HashMap<u64, usize> = insts.iter().enumerate().map(|(k, i)| (i.ip(), k)).collect();
    if !insts.is_empty() {
        leader[0] = true;
    }
    for (k, i) in insts.iter().enumerate() {
        if matches!(i.op0_kind(), OpKind::NearBranch64) {
            let t = i.near_branch64();
            if t >= lo && t < hi && let Some(&j) = idx.get(&t) {
                leader[j] = true;
            }
        }
        if i.flow_control() != FlowControl::Next && i.flow_control() != FlowControl::Call && k + 1 < insts.len() {
            leader[k + 1] = true;
        }
    }
    let mut out = Vec::new();
    let mut start = 0;
    for k in 1..=insts.len() {
        if k == insts.len() || leader[k] {
            out.push((start, k));
            start = k;
        }
    }
    out
}

/// Copies `insts[range]` verbatim into `frag`, noting outbound fields as fixes. With `widen`, a
/// direct branch to the same function is re-emitted in its 32-bit form and fixed up by target.
fn copy_insts(pe: &Pe, insts: &[Instruction], lo: u64, hi: u64, widen: bool, frag: &mut Frag) -> Result<(), &'static str> {
    let base = pe.image_base;
    for i in insts {
        let rva = (i.ip() - base) as u32;
        let bytes = pe.bytes(rva, i.len() as u32).ok_or("unreadable")?;
        let mut d = Decoder::with_ip(64, bytes, i.ip(), DecoderOptions::NONE);
        let i2 = d.decode();
        let offs = d.get_constant_offsets(&i2);
        let start = frag.bytes.len();
        frag.ips.push((i.ip(), start));
        let local_branch = matches!(i.op0_kind(), OpKind::NearBranch64) && i.near_branch64() >= lo && i.near_branch64() < hi;
        if widen && local_branch {
            let t = i.near_branch64();
            let enc: Vec<u8> = match i.flow_control() {
                FlowControl::UnconditionalBranch => vec![0xE9, 0, 0, 0, 0],
                FlowControl::Call => vec![0xE8, 0, 0, 0, 0],
                FlowControl::ConditionalBranch => {
                    let cc = match i.condition_code() {
                        iced_x86::ConditionCode::o => 0,
                        iced_x86::ConditionCode::no => 1,
                        iced_x86::ConditionCode::b => 2,
                        iced_x86::ConditionCode::ae => 3,
                        iced_x86::ConditionCode::e => 4,
                        iced_x86::ConditionCode::ne => 5,
                        iced_x86::ConditionCode::be => 6,
                        iced_x86::ConditionCode::a => 7,
                        iced_x86::ConditionCode::s => 8,
                        iced_x86::ConditionCode::ns => 9,
                        iced_x86::ConditionCode::p => 10,
                        iced_x86::ConditionCode::np => 11,
                        iced_x86::ConditionCode::l => 12,
                        iced_x86::ConditionCode::ge => 13,
                        iced_x86::ConditionCode::le => 14,
                        iced_x86::ConditionCode::g => 15,
                        _ => return Err("branch with no 32-bit form (loop/jrcxz)"),
                    };
                    if !i.code().is_jcc_short_or_near() {
                        return Err("branch with no 32-bit form (loop/jrcxz)");
                    }
                    vec![0x0F, 0x80 + cc, 0, 0, 0, 0]
                }
                _ => return Err("odd local branch"),
            };
            let n = enc.len();
            frag.bytes.extend_from_slice(&enc);
            frag.fixes.push(Fix { at: start + n - 4, end: start + n, target: Target::Local(t) });
            continue;
        }
        frag.bytes.extend_from_slice(bytes);
        match outbound_field(&i2, &offs, lo, hi)? {
            Some((o, t)) => {
                let target = if i2.is_ip_rel_memory_operand() { Target::Data(t) } else { Target::Branch(t) };
                frag.fixes.push(Fix { at: start + o, end: start + i.len(), target });
            }
            None => {
                if local_branch && !widen {
                    // Relative inside a whole copy: still right.
                } else if i2.is_ip_rel_memory_operand() {
                    return Err("odd RIP-relative operand");
                }
            }
        }
    }
    Ok(())
}

fn connector(frag: &mut Frag, target: Target) {
    let start = frag.bytes.len();
    frag.bytes.extend_from_slice(&[0xE9, 0, 0, 0, 0]);
    frag.fixes.push(Fix { at: start + 1, end: start + 5, target });
}

/// The least samples a function needs before its unsampled blocks are taken to be cold.
pub const SPLIT_MIN_SAMPLES: u64 = 50;

fn emit(pe: &Pe, f: &crate::analyze::Func, plan: &Plan) -> Result<Emitted, &'static str> {
    let base = pe.image_base;
    let (lo, hi) = (base + f.rf.begin as u64, base + f.rf.end as u64);
    let falls_off = f.insts.last().is_some_and(falls_through);
    let blks = blocks(&f.insts, lo, hi);
    // Block heat from sampled addresses.
    let mut hot_blocks = None;
    if plan.split {
        let mut heat = vec![0u64; blks.len()];
        let mut total = 0;
        for (k, &(a, z)) in blks.iter().enumerate() {
            let (s, e) = ((f.insts[a].ip() - base) as u32, (f.insts[z - 1].next_ip() - base) as u32);
            for (_, n) in plan.heat.range(s..e) {
                heat[k] += n;
            }
            total += heat[k];
        }
        // The prolog must lie whole in the entry block, so it keeps its offsets.
        let prolog = pe.unwind(f.rf.unwind).map_or(u64::MAX, |u| u.prolog as u64);
        let entry_len = blks.first().map_or(0, |&(_, z)| f.insts[z - 1].next_ip() - lo);
        if total >= SPLIT_MIN_SAMPLES && prolog < entry_len {
            let mut hot: Vec<bool> = heat.iter().map(|&h| h > 0).collect();
            hot[0] = true;
            let cold_bytes: u64 = blks
                .iter()
                .zip(&hot)
                .filter(|(_, h)| !**h)
                .map(|(&(a, z), _)| f.insts[z - 1].next_ip() - f.insts[a].ip())
                .sum();
            if cold_bytes >= 64 {
                hot_blocks = Some(hot);
            }
        }
    }
    let Some(hot) = hot_blocks else {
        let mut frag = Frag { bytes: Vec::new(), fixes: Vec::new(), ips: Vec::new() };
        copy_insts(pe, &f.insts, lo, hi, false, &mut frag)?;
        if falls_off {
            connector(&mut frag, Target::Branch(hi));
        }
        return Ok(Emitted { begin: f.rf.begin, end: f.rf.end, hot: frag, cold: None });
    };
    let mut frags = [
        Frag { bytes: Vec::new(), fixes: Vec::new(), ips: Vec::new() },
        Frag { bytes: Vec::new(), fixes: Vec::new(), ips: Vec::new() },
    ];
    // Each fragment keeps its blocks in their original order.
    for (k, &(a, z)) in blks.iter().enumerate() {
        let w = if hot[k] { 0 } else { 1 };
        copy_insts(pe, &f.insts[a..z], lo, hi, true, &mut frags[w])?;
        let last = &f.insts[z - 1];
        if falls_through(last) {
            // The next block in the old order follows in this fragment only if it is in it.
            let next_same = k + 1 < blks.len() && (if hot[k + 1] { 0 } else { 1 }) == w;
            if !next_same {
                let t = if k + 1 < blks.len() { Target::Local(f.insts[blks[k + 1].0].ip()) } else { Target::Branch(hi) };
                connector(&mut frags[w], t);
            }
        }
    }
    let [h, c] = frags;
    Ok(Emitted { begin: f.rf.begin, end: f.rf.end, hot: h, cold: Some(c) })
}

/// Plans the move with the new code at `text_rva` (above the image, within
/// 2 GiB of everything its code names).
pub fn plan_layout(pe: &Pe, an: &Analysis, plan: &Plan, text_rva: u32) -> Result<Layout> {
    let base = pe.image_base;
    let mut skipped = Vec::new();
    let mut emitted = Vec::new();
    for &b in &plan.order {
        let Some(&k) = an.by_begin.get(&b) else {
            skipped.push((b, "not a function"));
            continue;
        };
        let f = &an.funcs[k];
        if let Some(p) = f.pin {
            skipped.push((b, p));
            continue;
        }
        // A function with switch tables moves whole: its tables' targets stay in one copy.
        let whole = Plan { order: Vec::new(), split: false, heat: Default::default() };
        match emit(pe, f, if an.switches.contains_key(&b) { &whole } else { plan }) {
            Ok(e) => emitted.push(e),
            Err(why) => skipped.push((b, why)),
        }
    }
    if emitted.is_empty() {
        bail!("nothing to move");
    }
    // Place: hot fragments in order (a whole function at its old offset modulo 64, a hot
    // fragment 16-aligned), then the cold fragments, then the chained unwind data.
    let mut at = text_rva;
    let mut hot_at = Vec::with_capacity(emitted.len());
    for e in &emitted {
        let new = if e.cold.is_none() {
            let want = e.begin % 64;
            at + ((want + 64 - at % 64) % 64)
        } else {
            at.div_ceil(16) * 16
        };
        hot_at.push(new);
        at = new + e.hot.bytes.len() as u32;
    }
    let mut cold_at = vec![None; emitted.len()];
    for (k, e) in emitted.iter().enumerate() {
        if let Some(c) = &e.cold {
            let new = at.div_ceil(16) * 16;
            cold_at[k] = Some(new);
            at = new + c.bytes.len() as u32;
        }
    }
    at = at.div_ceil(4) * 4;
    let unwind_at = at;
    let n_cold = cold_at.iter().flatten().count() as u32;
    at += n_cold * 16;
    let moved: HashMap<u32, u32> = emitted.iter().zip(&hot_at).map(|(e, &n)| (e.begin, n)).collect();
    let map = |t: u64| -> u64 {
        let r = t.wrapping_sub(base);
        if r < u32::MAX as u64
            && let Some(&n) = moved.get(&(r as u32))
        {
            return base + n as u64;
        }
        t
    };
    let tables = crate::switch::place_tables(&an.switches, emitted.iter().map(|e| e.begin), &mut at);
    let mut text = vec![0xCCu8; (at - text_rva) as usize];
    let mut new_entries = Vec::new();
    let mut unwind_next = unwind_at;
    for (k, e) in emitted.iter().enumerate() {
        let mut where_: HashMap<u64, u32> = HashMap::new();
        let mut frags: Vec<(&Frag, u32)> = vec![(&e.hot, hot_at[k])];
        if let (Some(c), Some(ca)) = (&e.cold, cold_at[k]) {
            frags.push((c, ca));
        }
        for &(fr, fa) in &frags {
            for &(ip, off) in &fr.ips {
                where_.insert(ip, fa + off as u32);
            }
        }
        for &(fr, fa) in &frags {
            let o = (fa - text_rva) as usize;
            text[o..o + fr.bytes.len()].copy_from_slice(&fr.bytes);
            for fx in &fr.fixes {
                let to = match fx.target {
                    Target::Branch(t) => map(t),
                    Target::Data(t) => t,
                    Target::Local(ip) => base + *where_.get(&ip).context("a local branch target is not an instruction")? as u64,
                };
                let end = base + fa as u64 + fx.end as u64;
                let disp = to as i64 - end as i64;
                if disp < i32::MIN as i64 || disp > i32::MAX as i64 {
                    bail!("displacement out of range in the copy of {:#x}", e.begin);
                }
                text[o + fx.at..o + fx.at + 4].copy_from_slice(&(disp as i32).to_le_bytes());
            }
        }
        crate::switch::emit(pe, &an.switches, e.begin, &|ip| where_.get(&ip).copied(), &tables, &mut text, text_rva)?;
        let unwind = an.funcs[an.by_begin[&e.begin]].rf.unwind;
        let primary = RuntimeFunction { begin: hot_at[k], end: hot_at[k] + e.hot.bytes.len() as u32, unwind };
        new_entries.push(primary);
        if let (Some(c), Some(ca)) = (&e.cold, cold_at[k]) {
            // UNWIND_INFO: version 1, chained, no prolog, no codes; then the primary's entry.
            let o = (unwind_next - text_rva) as usize;
            text[o..o + 4].copy_from_slice(&[1 | (crate::pe::UNW_CHAININFO << 3), 0, 0, 0]);
            text[o + 4..o + 8].copy_from_slice(&primary.begin.to_le_bytes());
            text[o + 8..o + 12].copy_from_slice(&primary.end.to_le_bytes());
            text[o + 12..o + 16].copy_from_slice(&primary.unwind.to_le_bytes());
            new_entries.push(RuntimeFunction { begin: ca, end: ca + c.bytes.len() as u32, unwind: unwind_next });
            unwind_next += 16;
        }
    }
    let mut patches = Vec::new();
    // Old bodies: jmp to the new entry, then int3.
    for e in &emitted {
        let nb = moved[&e.begin];
        let mut b = vec![0xCCu8; (e.end - e.begin) as usize];
        b[0] = 0xE9;
        let disp = nb as i64 - (e.begin as i64 + 5);
        b[1..5].copy_from_slice(&(disp as i32).to_le_bytes());
        patches.push((e.begin, b));
    }
    // Direct rel32 calls and jumps elsewhere that name a moved entry.
    let mut retargeted = 0;
    for f in &an.funcs {
        if moved.contains_key(&f.rf.begin) {
            continue;
        }
        for i in &f.insts {
            if !is_rel32_branch(i) {
                continue;
            }
            let t = i.near_branch64().wrapping_sub(base);
            if t >= u32::MAX as u64 {
                continue;
            }
            if let Some(&n) = moved.get(&(t as u32)) {
                let end = (i.ip() - base) as u32 + i.len() as u32;
                let disp = n as i64 - end as i64;
                patches.push((end - 4, (disp as i32).to_le_bytes().to_vec()));
                retargeted += 1;
            }
        }
    }
    let split = cold_at.iter().flatten().count();
    Ok(Layout { text_rva, text, patches, new_entries, moved, retargeted_sites: retargeted, skipped, split })
}

/// Writes the move into a copy of the file: new `.xtext` and `.xpdata`
/// sections and a rewritten exception directory.
pub fn rewrite(pe: &Pe, an: &Analysis, plan: &Plan) -> Result<Rewritten> {
    let mut out = pe.clone();
    let l = plan_layout(pe, an, plan, out.next_section_rva())?;
    let new_text_rva = out.add_section(".xtext", l.text, SCN_CODE | SCN_EXEC | SCN_READ)?;
    if new_text_rva != l.text_rva {
        bail!("section placed at {new_text_rva:#x}, planned at {:#x}", l.text_rva);
    }
    for (rva, b) in &l.patches {
        out.bytes_mut(*rva, b.len() as u32).context("patch outside the file")?.copy_from_slice(b);
    }
    let moved_set: HashSet<u32> = l.moved.keys().copied().collect();
    let mut pdata: Vec<RuntimeFunction> = pe.pdata().into_iter().filter(|rf| !moved_set.contains(&rf.begin)).collect();
    pdata.extend_from_slice(&l.new_entries);
    pdata.sort_unstable();
    let mut pd = Vec::with_capacity(pdata.len() * 12);
    for rf in &pdata {
        pd.extend_from_slice(&rf.begin.to_le_bytes());
        pd.extend_from_slice(&rf.end.to_le_bytes());
        pd.extend_from_slice(&rf.unwind.to_le_bytes());
    }
    let size = pd.len() as u32;
    let pd_rva = out.add_section(".xpdata", pd, SCN_INIT_DATA | SCN_READ)?;
    out.set_dir(DIR_EXCEPTION, pd_rva, size);
    Ok(Rewritten { pe: out, moved: l.moved, retargeted_sites: l.retargeted_sites, skipped: l.skipped })
}
