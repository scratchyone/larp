//! Translation validation of a rewritten image against its original,
//! independent of the rewriter: it reads only the two files.
//!
//! What it proves, for every function the new image moved:
//! 1. **Simulation.** From the old entry in the old image and the new entry
//!    in the new image, the two programs execute instruction-for-instruction
//!    equal instructions (iced's equality: same operation, registers,
//!    immediates, memory operands, with RIP-relative operands compared as
//!    the absolute addresses they name), up to direct unconditional jumps,
//!    which are followed on both sides (they change no register, flag or
//!    memory). Branch targets correspond pairwise; a target outside the
//!    function must be the same address, or the moved function's new entry
//!    in place of its old one (whose bytes are now `jmp new`). So for any
//!    state, both run the same operations on the same data, and differ only
//!    in RIP values and the return addresses `call` pushes.
//!    An indirect jump must go through a switch table that `switch` recovers
//!    afresh from each image (the old function in the old image, the moved
//!    one in the new image): both have the same number of entries and the
//!    same kind, entry k's old and new targets are paired like any branch,
//!    the instructions that prove the index bound, load the table and name
//!    it are paired instructions, and the only instructions allowed to
//!    differ are those that name the table, by naming the new copy, which
//!    lies in a new read-only section. Recovery itself proves that the
//!    values that differ as a result (the table address, entries, the jump
//!    target and the flags of its `add`) are read by nothing else.
//! 2. **Prolog.** Every instruction in the unwind data's prolog lies at the
//!    same offset from the entry, and the new exception directory names the
//!    new range with the original unwind data, so stack unwinding (and so
//!    exceptions and stack walks) sees the same frames.
//! 3. **Nothing else changed.** Every other byte of the original sections is
//!    the same, except 32-bit fields of direct branches in unmoved code that
//!    now name a moved function's new entry instead of its old one; each
//!    such instruction is decoded in both images and checked. Old bodies
//!    are `jmp new` followed by `int3` only. Header changes are limited to
//!    the section count, image size, checksum and exception directory.

use std::collections::{HashMap, HashSet};

use anyhow::{Result, bail};
use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, Instruction, OpKind};

use crate::switch;
use crate::pe::{DIR_EXCEPTION, Pe, RuntimeFunction, UNW_CHAININFO};

pub struct Report {
    pub moved: usize,
    pub instructions_paired: usize,
    pub retargeted_sites: usize,
    pub failures: Vec<String>,
    /// Old entries of moved functions whose own proof failed (the rest may still stand).
    pub failed_functions: Vec<u32>,
}

fn decode_at(pe: &Pe, addr: u64) -> Option<Instruction> {
    let rva = addr.checked_sub(pe.image_base)? as u32;
    let s = pe.section_of(rva)?;
    let avail = (s.va + s.rsize.min(s.vsize.max(s.rsize))).saturating_sub(rva).min(15);
    let b = pe.bytes(rva, avail)?;
    let mut d = Decoder::with_ip(64, b, addr, DecoderOptions::NONE);
    let i = d.decode();
    (i.code() != Code::INVALID).then_some(i)
}

fn is_direct_jmp(i: &Instruction) -> bool {
    matches!(i.code(), Code::Jmp_rel32_64 | Code::Jmp_rel8_64)
}

/// Follows direct unconditional jumps (a few at most).
fn resolve(pe: &Pe, mut a: u64) -> u64 {
    for _ in 0..8 {
        match decode_at(pe, a) {
            Some(i) if is_direct_jmp(&i) => a = i.near_branch64(),
            _ => break,
        }
    }
    a
}

fn branchy(i: &Instruction) -> bool {
    matches!(i.op0_kind(), OpKind::NearBranch64)
        && matches!(i.flow_control(), FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch | FlowControl::Call)
}

pub fn validate(old: &Pe, new: &Pe) -> Result<Report> {
    validate_with(old, new, None)
}

/// [`validate`] for a move done in memory: the image's own exception
/// directory is unchanged and `extra` is the table registered for the new
/// code (each moved function's new range with its original unwind data).
pub fn validate_with(old: &Pe, new: &Pe, extra: Option<&[RuntimeFunction]>) -> Result<Report> {
    let base = old.image_base;
    if new.image_base != base {
        bail!("image bases differ");
    }
    let mut failures = Vec::new();
    let mut failed_functions = Vec::new();
    let old_pdata = old.pdata();
    let mut fragments = HashSet::new();
    for rf in &old_pdata {
        if old.unwind(rf.unwind).is_some_and(|u| u.flags & UNW_CHAININFO != 0) {
            fragments.insert(rf.begin);
        }
    }
    let new_sections: Vec<_> = new.sections[old.sections.len()..].to_vec();
    let in_new_section = |rva: u32| new_sections.iter().any(|s| rva >= s.va && rva < s.va + s.vsize);
    // 1. Which functions moved: old entry is now `jmp` into a new section.
    let mut moved: HashMap<u32, (RuntimeFunction, u32)> = HashMap::new();
    for rf in &old_pdata {
        if fragments.contains(&rf.begin) {
            continue;
        }
        let (Some(ob), Some(nb)) = (old.bytes(rf.begin, rf.end - rf.begin), new.bytes(rf.begin, rf.end - rf.begin)) else {
            continue;
        };
        if ob == nb {
            continue;
        }
        if nb[0] == 0xE9 {
            let t = (rf.begin as i64 + 5 + i32::from_le_bytes(nb[1..5].try_into().unwrap()) as i64) as u32;
            if in_new_section(t) {
                if nb[5..].iter().any(|&b| b != 0xCC) {
                    failures.push(format!("{:#x}: old body is not jmp + int3", rf.begin));
                }
                moved.insert(rf.begin, (*rf, t));
                continue;
            }
        }
    }
    let entry_map: HashMap<u64, u64> = moved.iter().map(|(&o, &(_, n))| (base + o as u64, base + n as u64)).collect();
    let ext = |x: u64| *entry_map.get(&x).unwrap_or(&x);
    let alias: HashMap<u32, u32> = moved.iter().map(|(&o, &(_, n))| (n, o)).collect();
    // The new table: the file's exception directory, or the table registered beside a mapped image.
    let table: Vec<RuntimeFunction> = match extra {
        None => new.pdata(),
        Some(e) => e.to_vec(),
    };
    let by_begin: HashMap<u32, RuntimeFunction> = table.iter().map(|rf| (rf.begin, *rf)).collect();
    // Each moved function's new ranges: its primary entry, and fragments chained to it whose
    // unwind data is exactly "chained, nothing else" (code split off after the prolog).
    let mut frags: HashMap<u32, Vec<RuntimeFunction>> = HashMap::new();
    let mut chained_entries: Vec<RuntimeFunction> = Vec::new();
    for rf in &table {
        if !in_new_section(rf.begin) {
            continue;
        }
        if let Some(u) = new.unwind(rf.unwind)
            && u.flags & UNW_CHAININFO != 0
        {
            match u.chained {
                Some(p) if u.flags == UNW_CHAININFO && u.prolog == 0 && u.count == 0 && by_begin.get(&p.begin) == Some(&p) => {
                    frags.entry(p.begin).or_default().push(*rf);
                    chained_entries.push(*rf);
                }
                _ => failures.push(format!("{:#x}: chained unwind data that is not a plain fragment", rf.begin)),
            }
        }
    }
    // 2. Simulation per moved function.
    let mut paired_total = 0;
    for (&ob, &(rf, nb)) in &moved {
        let (olo, ohi) = (base + rf.begin as u64, base + rf.end as u64);
        let Some(primary) = by_begin.get(&nb).copied() else {
            failures.push(format!("function {ob:#x}: no table entry at its new entry {nb:#x}")); failed_functions.push(ob);
            continue;
        };
        if primary.unwind != rf.unwind {
            failures.push(format!("function {ob:#x}: new entry has other unwind data")); failed_functions.push(ob);
            continue;
        }
        let nlo = base + nb as u64;
        let mut ranges = vec![(primary.begin, primary.end)];
        ranges.extend(frags.get(&nb).into_iter().flatten().map(|f| (f.begin, f.end)));
        let inside = |n: u64| ranges.iter().any(|&(b, e)| n >= base + b as u64 && n < base + e as u64);
        let mut pair: HashMap<u64, u64> = HashMap::new();
        let mut work = vec![(olo, nlo)];
        let mut fail = None;
        let mut tables = match switch::Pairing::new(old, new, rf.begin, rf.end, nb, extra.unwrap_or(&[]), &alias) {
            Ok(t) => t,
            Err(e) => {
                failures.push(format!("function {ob:#x}: {e}")); failed_functions.push(ob);
                continue;
            }
        };
        while let Some((o, n)) = work.pop() {
            let (o, n) = (resolve(old, o), resolve(new, n));
            if o < olo || o >= ohi {
                if n != ext(o) {
                    fail = Some(format!("exit to {o:#x} becomes {n:#x}"));
                    break;
                }
                continue;
            }
            if !inside(n) {
                fail = Some(format!("{o:#x} maps outside the new body ({n:#x})"));
                break;
            }
            if let Some(&p) = pair.get(&o) {
                if p != n {
                    fail = Some(format!("{o:#x} maps to both {p:#x} and {n:#x}"));
                    break;
                }
                continue;
            }
            pair.insert(o, n);
            let (Some(io), Some(inn)) = (decode_at(old, o), decode_at(new, n)) else {
                fail = Some(format!("{o:#x}/{n:#x} does not decode"));
                break;
            };
            if branchy(&io) {
                if !branchy(&inn) || io.mnemonic() != inn.mnemonic() || io.flow_control() != inn.flow_control() {
                    fail = Some(format!("{o:#x}: branch {:?} vs {:?}", io.code(), inn.code()));
                    break;
                }
                let (to, tn) = (io.near_branch64(), inn.near_branch64());
                if io.flow_control() == FlowControl::Call && (to < olo || to >= ohi) {
                    if tn != ext(to) && resolve(new, tn) != ext(to) {
                        fail = Some(format!("{o:#x}: call {to:#x} becomes {tn:#x}"));
                        break;
                    }
                } else {
                    work.push((to, tn));
                }
                if io.flow_control() != FlowControl::UnconditionalBranch {
                    work.push((io.next_ip(), inn.next_ip()));
                }
                continue;
            }
            if io != inn && !tables.same_but_table(&io, &inn) {
                fail = Some(format!("{o:#x}: {:?} differs from {:?} at {n:#x}", io.code(), inn.code()));
                break;
            }
            match io.flow_control() {
                FlowControl::IndirectBranch if !io.is_ip_rel_memory_operand() => match tables.targets(&io, &inn) {
                    Ok(v) => work.extend(v),
                    Err(e) => {
                        fail = Some(e);
                        break;
                    }
                },
                FlowControl::Return | FlowControl::IndirectBranch | FlowControl::Exception => {}
                FlowControl::Interrupt if matches!(io.code(), Code::Int3 | Code::Int_imm8) => {}
                _ => work.push((io.next_ip(), inn.next_ip())),
            }
        }
        if fail.is_none()
            && let Err(e) = tables.finish(&pair, new, old.sections.len())
        {
            fail = Some(e);
        }
        if fail.is_none() {
            if let Some(u) = old.unwind(rf.unwind) {
                for (&o, &n) in &pair {
                    if o - olo < u.prolog as u64 && n - nlo != o - olo {
                        fail = Some(format!("prolog instruction at {o:#x} moved within the function"));
                    }
                }
            } else {
                fail = Some("unwind data unreadable".into());
            }
        }
        if let Some(f) = fail {
            failures.push(format!("function {ob:#x}: {f}")); failed_functions.push(ob);
        }
        paired_total += pair.len();
    }
    // 3a. Exception directory.
    let mut new_part: Vec<RuntimeFunction> = moved.values().filter_map(|&(_, nb)| by_begin.get(&nb).copied()).collect();
    new_part.extend_from_slice(&chained_entries);
    new_part.sort_unstable();
    for w in new_part.windows(2) {
        if w[0].end > w[1].begin {
            failures.push(format!("new table entries overlap at {:#x}", w[1].begin));
        }
    }
    let mut want: Vec<RuntimeFunction> = old_pdata.iter().filter(|rf| !moved.contains_key(&rf.begin)).copied().collect();
    want.extend_from_slice(&new_part);
    want.sort_unstable();
    match extra {
        None => {
            let have = new.pdata();
            if have != want {
                failures.push(format!("exception directory: {} entries, expected {}", have.len(), want.len()));
            }
        }
        Some(extra) => {
            if new.pdata() != old_pdata {
                failures.push("the image's exception directory changed".into());
            }
            let want_extra = new_part.clone();
            let mut have = extra.to_vec();
            have.sort_unstable();
            if have != want_extra {
                failures.push(format!("new function table: {} entries, expected {}", have.len(), want_extra.len()));
            }
        }
    }
    // 3b. Every other byte.
    let mut allowed: HashSet<u32> = HashSet::new();
    for &(rf, _) in moved.values() {
        allowed.extend(rf.begin..rf.end);
    }
    let mut retargeted = 0;
    for rf in &old_pdata {
        if moved.contains_key(&rf.begin) {
            continue;
        }
        let Some(ob) = old.bytes(rf.begin, rf.end - rf.begin) else { continue };
        let nbytes = new.bytes(rf.begin, rf.end - rf.begin).unwrap();
        if ob == nbytes {
            continue;
        }
        let mut d = Decoder::with_ip(64, ob, base + rf.begin as u64, DecoderOptions::NONE);
        while d.can_decode() {
            let io = d.decode();
            let r = (io.ip() - base) as u32;
            let l = io.len() as u32;
            let s = (r - rf.begin) as usize;
            if ob[s..s + l as usize] == nbytes[s..s + l as usize] {
                continue;
            }
            let inn = decode_at(new, io.ip());
            let ok = branchy(&io)
                && inn.is_some_and(|inn| {
                    inn.code() == io.code()
                        && inn.len() == io.len()
                        && entry_map.get(&io.near_branch64()) == Some(&inn.near_branch64())
                        && ob[s..s + l as usize - 4] == nbytes[s..s + l as usize - 4]
                });
            if ok {
                retargeted += 1;
                allowed.extend(r + l - 4..r + l);
            } else {
                failures.push(format!("{:#x}: changed instruction in an unmoved function", io.ip()));
            }
        }
    }
    for s in &old.sections {
        let (Some(a), Some(b)) = (old.bytes(s.va, s.rsize), new.bytes(s.va, s.rsize)) else {
            failures.push(format!("section {} unreadable", s.name));
            continue;
        };
        let mut bad = 0;
        for k in 0..s.rsize as usize {
            if a[k] != b[k] && !allowed.contains(&(s.va + k as u32)) {
                if bad < 5 {
                    failures.push(format!("{}: byte at {:#x} changed", s.name, s.va + k as u32));
                }
                bad += 1;
            }
        }
    }
    // Headers: only the expected fields.
    let hdr_len = old.size_of_headers as usize;
    let nsec_off = old.pe_off + 6;
    let opt = old.opt_off;
    let ok_field = |k: usize| {
        (nsec_off..nsec_off + 2).contains(&k)
            || (opt + 56..opt + 60).contains(&k)
            || (opt + 64..opt + 68).contains(&k)
            || (opt + 112 + DIR_EXCEPTION * 8..opt + 112 + DIR_EXCEPTION * 8 + 8).contains(&k)
    };
    let sec_tab_end = old.opt_off + u16::from_le_bytes([old.data[old.pe_off + 20], old.data[old.pe_off + 21]]) as usize + old.sections.len() * 40;
    for k in 0..hdr_len {
        if old.data[k] != new.data[k] && !ok_field(k) && !(k >= sec_tab_end && old.data[k] == 0) {
            failures.push(format!("header byte {k:#x} changed"));
        }
    }
    Ok(Report { moved: moved.len(), instructions_paired: paired_total, retargeted_sites: retargeted, failures, failed_functions })
}
