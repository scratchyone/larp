//! Which functions can be moved exactly, and why the others cannot.
//!
//! A function is a primary `.pdata` entry. It may move when everything that
//! can reach it reaches only its entry, and everything in it can be decoded
//! and re-encoded elsewhere:
//! - its bytes decode as a whole, every branch inside it lands on an
//!   instruction boundary, and every indirect jump in it goes through a
//!   switch table `switch` recovers exactly, used by no other code;
//! - it has no exception handler (handler data holds RVAs inside it), no
//!   chained fragment, and version-1 unwind data;
//! - no absolute fixup lies inside it (code with an address immediate);
//! - no code anywhere in the image (decoded functions and a sweep of the
//!   executable bytes no function covers) and no fixup points strictly
//!   inside it;
//! - the caller did not pin it (`--pin`: RVAs the host patches or hooks).

use std::collections::{BTreeMap, HashMap, HashSet};

use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, Instruction, OpKind};

use crate::switch;
use crate::pe::{Pe, RuntimeFunction, UNW_CHAININFO, UNW_EHANDLER, UNW_UHANDLER};

#[derive(Clone, Debug)]
pub struct Func {
    pub rf: RuntimeFunction,
    pub insts: Vec<Instruction>,
    pub pin: Option<&'static str>,
}

pub struct Analysis {
    pub funcs: Vec<Func>,
    /// begin RVA -> index in `funcs`.
    pub by_begin: HashMap<u32, usize>,
    pub relocs: Vec<u32>,
    /// begin RVA -> the recovered switch tables of a movable function with indirect jumps.
    pub switches: HashMap<u32, Vec<switch::Switch>>,
}

pub fn decode(pe: &Pe, begin: u32, end: u32) -> Option<Vec<Instruction>> {
    let bytes = pe.bytes(begin, end.checked_sub(begin)?)?;
    let mut d = Decoder::with_ip(64, bytes, pe.image_base + begin as u64, DecoderOptions::NONE);
    let mut v = Vec::new();
    while d.can_decode() {
        let i = d.decode();
        if i.code() == Code::INVALID {
            return None;
        }
        v.push(i);
    }
    Some(v)
}

/// Targets an instruction names: near branch targets and RIP-relative operands.
pub fn targets(i: &Instruction, out: &mut Vec<u64>) {
    match i.flow_control() {
        FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch | FlowControl::Call
            if matches!(i.op0_kind(), OpKind::NearBranch64) =>
        {
            out.push(i.near_branch64())
        }
        _ => {}
    }
    if i.is_ip_rel_memory_operand() {
        out.push(i.ip_rel_memory_address());
    }
}

/// An indirect `jmp` through memory the image's import table could hold (a tail call), not a switch.
fn tail_call_through_memory(i: &Instruction) -> bool {
    i.is_ip_rel_memory_operand()
}

pub fn analyze(pe: &Pe, pins: &HashSet<u32>) -> anyhow::Result<Analysis> {
    let base = pe.image_base;
    let rva = |a: u64| a.wrapping_sub(base) as u32;
    let pdata = pe.pdata();
    let relocs = pe.relocs()?;
    // Primary entries, and the ones another entry chains to.
    let mut chained_parents = HashSet::new();
    let mut is_fragment = HashSet::new();
    for rf in &pdata {
        if let Some(u) = pe.unwind(rf.unwind)
            && u.flags & UNW_CHAININFO != 0
        {
            is_fragment.insert(rf.begin);
            if let Some(p) = u.chained {
                chained_parents.insert(p.begin);
            }
        }
    }
    let mut funcs = Vec::new();
    let mut switches = HashMap::new();
    for rf in &pdata {
        if is_fragment.contains(&rf.begin) {
            continue;
        }
        let mut pin = None;
        let insts = match decode(pe, rf.begin, rf.end) {
            Some(v) => v,
            None => {
                pin = Some("does not decode");
                Vec::new()
            }
        };
        let u = pe.unwind(rf.unwind);
        if pin.is_none() {
            pin = match &u {
                None => Some("unwind data unreadable"),
                Some(u) if u.version != 1 => Some("unwind version 2"),
                Some(u) if u.flags & (UNW_EHANDLER | UNW_UHANDLER) != 0 => Some("exception handler"),
                _ if chained_parents.contains(&rf.begin) => Some("split by the compiler (chained fragment)"),
                _ => None,
            };
        }
        if pin.is_none() && rf.end - rf.begin < 5 {
            pin = Some("shorter than a jump");
        }
        if pin.is_none() && pins.contains(&rf.begin) {
            pin = Some("pinned by the caller");
        }
        if pin.is_none() {
            let bounds: HashSet<u64> = insts.iter().map(|i| i.ip()).collect();
            let (lo, hi) = (base + rf.begin as u64, base + rf.end as u64);
            let mut has_switch = false;
            for i in &insts {
                if matches!(i.flow_control(), FlowControl::IndirectBranch) && !tail_call_through_memory(i) {
                    has_switch = true;
                }
                if matches!(i.code(), Code::Xbegin_rel32 | Code::Xbegin_rel16) {
                    pin = Some("xbegin");
                    break;
                }
                let mut t = Vec::new();
                targets(i, &mut t);
                if matches!(i.flow_control(), FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch | FlowControl::Call)
                    && let Some(&x) = t.first()
                    && x >= lo
                    && x < hi
                    && !bounds.contains(&x)
                {
                    pin = Some("branch into an instruction");
                    break;
                }
                // Code that reads its own bytes, or addresses inside itself as data.
                if i.is_ip_rel_memory_operand() {
                    let x = i.ip_rel_memory_address();
                    if x >= lo && x < hi {
                        pin = Some("addresses its own body as data");
                        break;
                    }
                }
            }
            if pin.is_none() && has_switch {
                match switch::recover(pe, rf.begin, rf.end, &insts) {
                    Ok(v) => {
                        switches.insert(rf.begin, v);
                    }
                    Err(why) => pin = Some(why),
                }
            }
        }
        funcs.push(Func { rf: *rf, insts, pin });
    }
    funcs.sort_by_key(|f| f.rf.begin);
    let by_begin: HashMap<u32, usize> = funcs.iter().enumerate().map(|(i, f)| (f.rf.begin, i)).collect();
    let starts: Vec<u32> = funcs.iter().map(|f| f.rf.begin).collect();
    let owner = |r: u32| -> Option<usize> {
        let k = starts.partition_point(|&s| s <= r);
        if k == 0 {
            return None;
        }
        let f = &funcs[k - 1];
        (r < f.rf.end).then_some(k - 1)
    };
    // Interior references from anywhere.
    let mut interior: BTreeMap<usize, &'static str> = BTreeMap::new();
    let mut note = |t: u32, from: Option<usize>, why: &'static str| {
        if let Some(k) = owner(t)
            && Some(k) != from
            && t != funcs[k].rf.begin
        {
            interior.entry(k).or_insert(why);
        }
    };
    // Code or data that names a recovered table, other than the function's own table source.
    let tables = switch::Tables::new(switches.iter().flat_map(|(&b, v)| v.iter().map(move |s| (b, s))));
    let mut shared: Vec<u32> = tables.overlapping();
    let mut d = Vec::new();
    let mut table_refs = |i: &Instruction, shared: &mut Vec<u32>| {
        d.clear();
        switch::data_refs(i, base, &mut d);
        for &a in &d {
            tables.shared_by(a, Some(i.ip()), shared);
        }
    };
    let mut t = Vec::new();
    for (k, f) in funcs.iter().enumerate() {
        for i in &f.insts {
            t.clear();
            targets(i, &mut t);
            for &x in &t {
                note(rva(x), Some(k), "referenced inside by other code");
            }
            table_refs(i, &mut shared);
        }
    }
    // Fragments' and uncovered executable bytes: a linear sweep, conservatively.
    let mut covered: Vec<(u32, u32)> = funcs.iter().map(|f| (f.rf.begin, f.rf.end)).collect();
    for rf in &pdata {
        if is_fragment.contains(&rf.begin) {
            covered.push((rf.begin, rf.end));
            if let Some(v) = decode(pe, rf.begin, rf.end) {
                for i in &v {
                    t.clear();
                    targets(i, &mut t);
                    for &x in &t {
                        note(rva(x), None, "referenced inside by a fragment");
                    }
                    table_refs(i, &mut shared);
                }
            }
        }
    }
    covered.sort_unstable();
    for s in &pe.sections {
        if s.chars & crate::pe::SCN_EXEC == 0 {
            continue;
        }
        let mut gaps = Vec::new();
        let mut at = s.va;
        let end = s.va + s.vsize.min(s.rsize);
        for &(b, e) in covered.iter().filter(|c| c.1 > s.va && c.0 < end) {
            if b > at {
                gaps.push((at, b));
            }
            at = at.max(e);
        }
        if at < end {
            gaps.push((at, end));
        }
        for (b, e) in gaps {
            let Some(bytes) = pe.bytes(b, e - b) else { continue };
            let mut d = Decoder::with_ip(64, bytes, base + b as u64, DecoderOptions::NONE);
            while d.can_decode() {
                let i = d.decode();
                if i.code() == Code::INVALID {
                    continue;
                }
                t.clear();
                targets(&i, &mut t);
                for &x in &t {
                    note(rva(x), None, "referenced inside by code outside any function");
                }
                table_refs(&i, &mut shared);
            }
        }
    }
    // Fixups: pointers to inside a function, and fixups inside a function.
    let mut fixup_in = Vec::new();
    for &r in &relocs {
        if let Some(k) = owner(r) {
            fixup_in.push(k);
        }
        tables.shared_by(base + r as u64, None, &mut shared);
        if let Some(v) = pe.read_u64(r) {
            tables.shared_by(v, None, &mut shared);
            let tr = v.wrapping_sub(base);
            if tr < u32::MAX as u64 {
                note(tr as u32, None, "pointer to inside it");
            }
        }
    }
    for k in fixup_in {
        interior.entry(k).or_insert("absolute address in its code");
    }
    for b in shared {
        interior.entry(by_begin[&b]).or_insert("switch table shared with other code");
    }
    for (k, why) in interior {
        if funcs[k].pin.is_none() {
            funcs[k].pin = Some(why);
        }
    }
    switches.retain(|b, _| funcs[by_begin[b]].pin.is_none());
    Ok(Analysis { funcs, by_begin, relocs, switches })
}
