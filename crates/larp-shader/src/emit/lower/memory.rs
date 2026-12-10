//! Title-memory accesses grouped by base (`bitcode::opt::MEM_GROUPS`).
//!
//! An access to title memory by address (`resource::MEMORY`: `global_*`, `s_load_*`) reads
//! a register pair, the base, and adds the instruction's constant offset. Accesses that read
//! the same base values (the same machine SSA values, so the same bits in every lane) at
//! offsets within one 64 KiB span lie on at most two pages: the page of the lowest address
//! and the one after it. Their page-directory entries are looked up once, where the base is
//! known and every access is dominated ([`Group::block`], [`Group::after`]); each access
//! then picks its entry by whether its offset carries out of the first page. What each
//! access does with the entry (its fault note under its own guard, its handle, its byte) is
//! as before, so the program's effects are the same.

use std::collections::HashMap;

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Program, Reg, Value};
use crate::resource::{Address, MEMORY, Site};

/// Bytes of a title-memory page (`Lower::MEMORY_PAGE_BYTES`).
pub(crate) const PAGE: i64 = 1 << 16;

/// One access, or one four-dword part of a wider scalar load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Access {
    pub site: Site,
    /// The four-dword part of an `s_load_dwordx8`/`x16` (0 otherwise).
    pub part: u8,
    pub lo: Value,
    pub hi: Value,
    /// Byte offset from the base, sign-extended as `Lower::address_plus` adds it.
    pub offset: i64,
    pub bytes: u32,
}

/// Accesses that share one lookup of two page-directory entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Group {
    pub lo: Value,
    pub hi: Value,
    /// The lowest offset: the entries are those of the pages of base + `base` and the next.
    pub base: i64,
    /// The block where the lookup is made: the nearest common dominator of the accesses.
    pub block: usize,
    /// Made after this instruction of `block` (the later definition of the base there), or
    /// at the block's start (after its phis) when `None`.
    pub after: Option<usize>,
    /// The base is the same in every lane (both words are user SGPRs on entry).
    pub uniform: bool,
    pub accesses: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Groups {
    pub groups: Vec<Group>,
    /// (site, part) → (group, offset from the group's base).
    pub of: HashMap<(Site, u8), (usize, u32)>,
    /// Lookups made at each block start (`None`) or after an instruction.
    pub at: HashMap<(usize, Option<usize>), Vec<usize>>,
}

/// The accesses to title memory by address in `p`: those `scalar` gives [`MEMORY`] whose
/// address is a register pair plus a constant.
pub(crate) fn accesses(p: &Program, scalar: &HashMap<Site, Address>) -> Vec<Access> {
    let mut out = Vec::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if !scalar.get(&(b, i)).is_some_and(|a| a.param == MEMORY) {
                continue;
            }
            let name = inst.name();
            match &inst.fields {
                Fields::Flat { addr: Some(Operand::Vector { reg, .. }), saddr, offset, lds: false, .. }
                    if matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. })) =>
                {
                    let words = |rest: &str| match rest {
                        "dword" => Some(1),
                        "dwordx2" => Some(2),
                        "dwordx3" => Some(3),
                        "dwordx4" => Some(4),
                        _ => None,
                    };
                    let n = if let Some(r) = name.strip_prefix("global_load_") {
                        words(r)
                    } else if let Some(r) = name.strip_prefix("global_store_") {
                        words(r)
                    } else if name.starts_with("global_atomic_") {
                        Some(1)
                    } else {
                        None
                    };
                    let (Some(n), Some(lo), Some(hi)) =
                        (n, inst.read(Reg::V(*reg)), inst.read(Reg::V(*reg + 1)))
                    else {
                        continue;
                    };
                    out.push(Access { site: (b, i), part: 0, lo, hi, offset: i64::from(*offset), bytes: 4 * n });
                }
                Fields::Smem { base: Operand::Scalar { code: base, .. }, offset, soffset, .. }
                    if matches!(soffset, Operand::Scalar { code: NULL, .. }) =>
                {
                    let count: u32 = match name.strip_prefix("s_load_dword") {
                        Some("") => 1,
                        Some("x2") => 2,
                        Some("x4") => 4,
                        Some("x8") => 8,
                        Some("x16") => 16,
                        _ => continue,
                    };
                    let (Some(lo), Some(hi)) = (inst.read(Reg::S(*base)), inst.read(Reg::S(*base + 1))) else {
                        continue;
                    };
                    for first in (0..count).step_by(4) {
                        out.push(Access {
                            site: (b, i),
                            part: (first / 4) as u8,
                            lo,
                            hi,
                            offset: i64::from(offset.wrapping_add(4 * first as i32)),
                            bytes: 4 * (count - first).min(4),
                        });
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// Groups `accesses` of `p` by base and 64 KiB span. Only groups of two or more accesses
/// are kept: a lone access looks its page up as before.
pub(crate) fn group(p: &Program, accesses: &[Access]) -> Groups {
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        index[b] = n;
    }
    let idom = crate::ir::idoms(&p.blocks, &order, &index);
    let ncd = |mut a: usize, mut b: usize| -> Option<usize> {
        while a != b {
            if index[a] == usize::MAX || index[b] == usize::MAX {
                return None;
            }
            if index[a] > index[b] {
                if idom[a] == a || idom[a] == usize::MAX {
                    return None;
                }
                a = idom[a];
            } else {
                if idom[b] == b || idom[b] == usize::MAX {
                    return None;
                }
                b = idom[b];
            }
        }
        Some(a)
    };
    // Where each value is defined: (block, Some(instruction)), (block, None) for a phi,
    // absent for a program input.
    let mut def: HashMap<Value, (usize, Option<usize>)> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            def.insert(phi.value, (b, None));
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                def.insert(v, (b, Some(i)));
            }
        }
    }
    let input_sgpr = |v: Value| p.inputs.iter().any(|&(r, x)| x == v && matches!(r, Reg::S(_)));

    let mut by_base: HashMap<(Value, Value), Vec<&Access>> = HashMap::new();
    for a in accesses {
        if a.offset.unsigned_abs() < 1 << 31 {
            by_base.entry((a.lo, a.hi)).or_default().push(a);
        }
    }
    let mut bases: Vec<_> = by_base.into_iter().collect();
    bases.sort_by_key(|((lo, hi), _)| (lo.0, hi.0));
    let mut out = Groups::default();
    for ((lo, hi), mut list) in bases {
        list.sort_by_key(|a| (a.offset, a.site, a.part));
        let mut start = 0;
        while start < list.len() {
            let base = list[start].offset;
            let mut end = start;
            while end < list.len() && list[end].offset + i64::from(list[end].bytes) - base <= PAGE {
                end += 1;
            }
            let members = &list[start..end.max(start + 1)];
            start = end.max(start + 1);
            if members.len() < 2 {
                continue;
            }
            let Some(block) = members.iter().map(|a| a.site.0).try_fold(members[0].site.0, ncd) else {
                continue;
            };
            // The base must be known where the lookup is made: defined in a block that
            // dominates `block`, or in it before the lookup.
            let mut after: Option<usize> = None;
            let mut ok = true;
            for v in [lo, hi] {
                match def.get(&v) {
                    None => {}
                    Some(&(d, at)) if d == block => {
                        if let Some(i) = at {
                            after = Some(after.map_or(i, |a| a.max(i)));
                        }
                    }
                    Some(&(d, _)) => ok &= ncd(d, block) == Some(d),
                }
            }
            // An access of `block` itself must come after the lookup.
            ok &= members.iter().all(|a| a.site.0 != block || after.is_none_or(|x| a.site.1 > x));
            if !ok {
                continue;
            }
            let g = out.groups.len();
            for a in members {
                out.of.insert((a.site, a.part), (g, (a.offset - base) as u32));
            }
            out.at.entry((block, after)).or_default().push(g);
            out.groups.push(Group {
                lo,
                hi,
                base,
                block,
                after,
                uniform: input_sgpr(lo) && input_sgpr(hi),
                accesses: members.len(),
            });
        }
    }
    out
}
