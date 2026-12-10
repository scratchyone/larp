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
}

/// Plans the move with the new code at `text_rva` (above the image, within
/// 2 GiB of everything its code names).
pub fn plan_layout(pe: &Pe, an: &Analysis, plan: &Plan, text_rva: u32) -> Result<Layout> {
    let base = pe.image_base;
    // Place: each function at its old offset modulo 64.
    let mut at = text_rva;
    let mut placed: Vec<(u32, u32, u32)> = Vec::new(); // (old begin, old end, new begin)
    let mut skipped = Vec::new();
    // Functions whose last instruction can run on past their end (into the
    // next code): the copy is followed by a jump to that old end.
    let mut falls_off: HashSet<u32> = HashSet::new();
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
        let (lo, hi) = (base + f.rf.begin as u64, base + f.rf.end as u64);
        let bytes = pe.bytes(f.rf.begin, f.rf.end - f.rf.begin).unwrap();
        let mut d = Decoder::with_ip(64, bytes, lo, DecoderOptions::NONE);
        let mut bad = None;
        while d.can_decode() {
            let i = d.decode();
            let offs = d.get_constant_offsets(&i);
            match outbound_field(&i, &offs, lo, hi) {
                Ok(_) => {}
                Err(why) => {
                    bad = Some(why);
                    break;
                }
            }
        }
        if let Some(why) = bad {
            skipped.push((b, why));
            continue;
        }
        let want = f.rf.begin % 64;
        let new = at + ((want + 64 - at % 64) % 64);
        let falls = f.insts.last().is_some_and(falls_through);
        placed.push((f.rf.begin, f.rf.end, new));
        if falls {
            falls_off.insert(f.rf.begin);
        }
        at = new + (f.rf.end - f.rf.begin) + if falls { 5 } else { 0 };
    }
    if placed.is_empty() {
        bail!("nothing to move");
    }
    let moved: HashMap<u32, u32> = placed.iter().map(|&(o, _, n)| (o, n)).collect();
    let map = |t: u64| -> u64 {
        let r = t.wrapping_sub(base);
        if r < u32::MAX as u64
            && let Some(&n) = moved.get(&(r as u32))
        {
            return base + n as u64;
        }
        t
    };
    let mut text = vec![0xCCu8; (at - text_rva) as usize];
    for &(ob, oe, nb) in &placed {
        let src = pe.bytes(ob, oe - ob).unwrap();
        let dst = (nb - text_rva) as usize;
        text[dst..dst + src.len()].copy_from_slice(src);
    }
    for &(ob, oe, nb) in &placed {
        if falls_off.contains(&ob) {
            let at = (nb - text_rva + (oe - ob)) as usize;
            let from = base + nb as u64 + (oe - ob) as u64 + 5;
            let disp = map(base + oe as u64) as i64 - from as i64;
            if disp < i32::MIN as i64 || disp > i32::MAX as i64 {
                bail!("displacement out of range after {ob:#x}");
            }
            text[at] = 0xE9;
            text[at + 1..at + 5].copy_from_slice(&(disp as i32).to_le_bytes());
        }
    }
    // Recompute each outbound field relative to its instruction's new end.
    for &(ob, oe, nb) in &placed {
        let lo = base + ob as u64;
        let bytes = pe.bytes(ob, oe - ob).unwrap();
        let mut d = Decoder::with_ip(64, bytes, lo, DecoderOptions::NONE);
        while d.can_decode() {
            let i = d.decode();
            let offs = d.get_constant_offsets(&i);
            if let Ok(Some((o, t))) = outbound_field(&i, &offs, lo, base + oe as u64) {
                let new_ip = base + nb as u64 + (i.ip() - lo);
                let end = new_ip + i.len() as u64;
                // Branches go straight to a moved function's new entry; an address taken as data
                // (lea, a memory operand) keeps its value, the old entry, so pointers compare equal.
                let to = if i.is_ip_rel_memory_operand() { t } else { map(t) };
                let disp = to as i64 - end as i64;
                if disp < i32::MIN as i64 || disp > i32::MAX as i64 {
                    bail!("displacement out of range at {:#x}", i.ip());
                }
                let at = (nb - text_rva) as usize + (i.ip() - lo) as usize + o;
                text[at..at + 4].copy_from_slice(&(disp as i32).to_le_bytes());
            }
        }
    }
    let mut patches = Vec::new();
    // Old bodies: jmp to the new entry, then int3.
    for &(ob, oe, nb) in &placed {
        let mut b = vec![0xCCu8; (oe - ob) as usize];
        b[0] = 0xE9;
        let disp = nb as i64 - (ob as i64 + 5);
        b[1..5].copy_from_slice(&(disp as i32).to_le_bytes());
        patches.push((ob, b));
    }
    // Direct rel32 calls and jumps elsewhere that name a moved entry.
    let moved_set: HashSet<u32> = moved.keys().copied().collect();
    let mut retargeted = 0;
    for f in &an.funcs {
        if moved_set.contains(&f.rf.begin) {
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
    let new_entries = placed
        .iter()
        .map(|&(ob, oe, nb)| RuntimeFunction { begin: nb, end: nb + (oe - ob), unwind: an.funcs[an.by_begin[&ob]].rf.unwind })
        .collect();
    Ok(Layout { text_rva, text, patches, new_entries, moved, retargeted_sites: retargeted, skipped })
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
