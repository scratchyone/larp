//! `LARP_OPT_PASS_FUSION`: the descriptor-table entries a program can read,
//! from its code, so that a stage that reads its view tables through lists
//! (`t<SLOT_TABLES>`, `crate::pipeline::host::Plan::lists`) has known
//! accesses: the memory of the views at those entries and nothing else.
//!
//! A stage with lists reads a table's descriptors from its list: the slot
//! in list word `k` is the view at title table entry `k`, and the code picks
//! word `(table address + byte) / 32` for each descriptor it loads from the
//! table (`larp_shader::emit::lower`'s `heap_slot`). The entries are the
//! ones the console code loads from: every scalar load whose address
//! `larp_shader::resource::track` traces to a table parameter, at the
//! constant byte it traces it to. This is the tracking the translation
//! itself runs (`larp_shader::emit`'s `translate_structured`), on the
//! program it translates, so the same loads are found.
//!
//! The answer is proven or refused ([`Refusal`]), never guessed: an entry
//! the code computes (a load with a computed term, a waterfall loop's lane
//! entry), a descriptor that is not loaded from a table at a fixed place
//! (one read from memory per lane, one picked from the heap, one built
//! around an address no root view gives), or code the tracking does not
//! follow, each refuses the whole program.
//!
//! It lives here, not in `larp-shader`, so that the translations' cache
//! keys (`larp_shader::sources`) stay as they are.

use larp_shader::gfx10::{Fields, Operand};
use larp_shader::ir::Program;
use larp_shader::native::{HwStage, NativeProgram, RootParam, RootType};
use larp_shader::resource::{Address, CODE, Resources, Role, Source};

/// The most entries of one table a proof names: a load at a byte past it is
/// taken as a negative offset (or one past any list) and refuses.
pub(crate) const MOST_ENTRY: u32 = 1 << 14;

/// The table entries a program reads, by the table's root parameter.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Reach {
    /// (root parameter, its entries in order, each once), by root parameter.
    pub(crate) tables: Vec<(u8, Vec<u32>)>,
    /// The root parameters of the root views the code reads by address or
    /// builds buffer descriptors around (`Source::Built`), in order, each
    /// once: their memory is the root view's, which only a stage that binds
    /// them as root views names.
    pub(crate) roots: Vec<u8>,
    /// The code loads descriptors from the view heap by an index it
    /// computes, and only reads through them (no store or atomic through any
    /// of them): it may read any title memory, and writes none through the
    /// heap ([`of_with`]'s `heap`).
    pub(crate) heap_reads: bool,
}

/// Why a program's table entries are not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Refusal {
    /// The container holds no program, or its code does not build or track.
    Code,
    /// A load from a table at a byte the code computes.
    Computed,
    /// A load from a table at a byte past [`MOST_ENTRY`] entries.
    Far,
    /// A waterfall loop's load of each lane's own entry.
    Waterfall,
    /// A descriptor read from memory per lane (`Source::Fetched`).
    Fetched,
    /// A descriptor loaded from the view heap by an index the code computes.
    Heap,
    /// A descriptor or address from memory no root parameter gives.
    Memory,
    /// A resource descriptor fixed in the code, or built around an address
    /// that is no root view's.
    Built,
    /// A ray-tracing node test that reads title memory by address.
    Nodes,
}

impl Refusal {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Refusal::Code => "code not tracked",
            Refusal::Computed => "computed table entry",
            Refusal::Far => "table entry past the most",
            Refusal::Waterfall => "lane's own table entry",
            Refusal::Fetched => "descriptor read per lane",
            Refusal::Heap => "descriptor from the heap",
            Refusal::Memory => "address from memory",
            Refusal::Built => "descriptor built in the code",
            Refusal::Nodes => "ray node test by address",
        }
    }
}

/// The dwords the scalar memory instruction `inst` moves, if it is one.
fn smem_dwords(p: &Program, (b, i): (usize, usize)) -> Option<u32> {
    let inst = p.blocks.get(b)?.insts.get(i)?;
    match &inst.fields {
        Fields::Smem { data: Some(Operand::Scalar { dwords, .. }), .. } => Some(u32::from(*dwords)),
        _ => None,
    }
}

/// The entries of the table parameter `rp` the load at `site` from address
/// `a` reads: every 32-byte entry its dwords lie in.
fn entries(p: &Program, rp: &RootParam, site: (usize, usize), a: &Address, waterfall: bool) -> Result<(u8, u32, u32), Refusal> {
    if a.dynamic.is_some() {
        return Err(Refusal::Computed);
    }
    if waterfall {
        return Err(Refusal::Waterfall);
    }
    // A load of no known size (a vector load by address from a table) reads
    // what a dwordx16 could.
    let dwords = smem_dwords(p, site).unwrap_or(16).max(1);
    let first = a.offset / 32;
    let last = a.offset.checked_add(4 * dwords - 1).ok_or(Refusal::Far)? / 32;
    if last >= MOST_ENTRY {
        return Err(Refusal::Far);
    }
    Ok((rp.slot, first, last))
}

/// The table entries `p`, the code of `native` with `res` its tracking, can
/// read ([`Reach`]), or why they are not known.
///
/// A load from a table at a byte the code computes from a root constant,
/// whose every descriptor is a view picked by that constant
/// (`Resources::root_indexed_views`), is not a refusal: the bind takes that
/// entry from the same constant (`crate::pipeline::host::TablePlan::indexed`)
/// and its memory is the dispatch's (`crate::draw`'s `dispatch_access`).
pub(crate) fn of(native: &NativeProgram, p: &Program, res: &Resources) -> Result<Reach, Refusal> {
    of_with(native, p, res, true, true)
}

/// Whether the instruction at `site` of `p` may write memory through the
/// descriptor it uses (a store or an atomic).
fn writes_through(p: &Program, (b, i): (usize, usize)) -> bool {
    let Some(inst) = p.blocks.get(b).and_then(|b| b.insts.get(i)) else { return true };
    let name = inst.name();
    name.is_empty() || name.contains("store") || name.contains("atomic")
}

/// [`of`], with picked views refused as computed entries unless `picked`.
pub(crate) fn of_with(native: &NativeProgram, p: &Program, res: &Resources, picked: bool, heap: bool) -> Result<Reach, Refusal> {
    let layout = &native.layout;
    // The key of a descriptor loaded directly from a table at a computed
    // byte: (table slot, byte of its first dword before the computed term).
    let key = |d: &larp_shader::resource::Descriptor| match d.source {
        Source::Loaded { load, first } => {
            let (_, a) = res.scalar.iter().find(|s| s.0 == load)?;
            let rp = layout.get(a.param)?;
            (rp.root == RootType::Table && a.dynamic.is_some())
                .then(|| (rp.slot, a.offset.wrapping_add(u32::from(first) * 4)))
        }
        _ => None,
    };
    // The load at `site`: every descriptor any of whose leaves it gives is
    // one loaded from it alone, and each such descriptor is a view a root
    // constant picks: as many picked views (`root_indexed_views`, one per
    // descriptor that is one) as descriptors with its key.
    let picked_load = |site: (usize, usize)| {
        let mut any = false;
        for d in &res.descriptors {
            let from_site = d.source.leaves().iter().any(|l| matches!(l, Source::Loaded { load, .. } | Source::Fetched { load, .. } if *load == site));
            if !from_site {
                continue;
            }
            any = true;
            let Some(k) = key(d) else { return false };
            if d.role != Role::Resource {
                return false;
            }
            let descriptors = res.descriptors.iter().filter(|e| key(e) == Some(k)).count();
            let picked = res.root_indexed_views.iter().filter(|r| (r.table_slot, r.byte_offset) == k).count();
            if descriptors != picked {
                return false;
            }
        }
        any
    };
    let root = |param: usize| layout.get(param).map(|rp| rp.root);
    if res.bvh.iter().any(|(_, n)| matches!(n, larp_shader::resource::BvhNodes::Memory { .. })) {
        return Err(Refusal::Nodes);
    }
    let mut reach = Reach::default();
    // Every scalar access by address: a load from a table reads its
    // entries' descriptors (as descriptors or as numbers); one from the
    // heap picks a view by a computed index; one from memory no root
    // parameter gives reads anything.
    for (site, a) in &res.scalar {
        match a.param {
            CODE => continue,
            larp_shader::resource::MEMORY => return Err(Refusal::Memory),
            param => match root(param) {
                Some(RootType::Table) => {
                    if picked && a.dynamic.is_some() && picked_load(*site) {
                        continue;
                    }
                    let (slot, first, last) = entries(p, &layout[param], *site, a, res.waterfall.loads.contains(site))?;
                    let t = match reach.tables.binary_search_by_key(&slot, |t| t.0) {
                        Ok(at) => &mut reach.tables[at].1,
                        Err(at) => {
                            reach.tables.insert(at, (slot, Vec::new()));
                            &mut reach.tables[at].1
                        }
                    };
                    t.extend(first..=last);
                }
                Some(RootType::Descriptor) => reach.roots.push(layout[param].slot),
                Some(RootType::SamplerHeap) => {}
                // Descriptors (or their words) from the heap: read-only
                // reach when every descriptor taken from it only reads (below).
                Some(RootType::ResourceHeap) if heap => reach.heap_reads = true,
                Some(RootType::ResourceHeap) => return Err(Refusal::Heap),
                _ => return Err(Refusal::Memory),
            },
        }
    }
    for d in &res.descriptors {
        for leaf in d.source.leaves() {
            match leaf {
                Source::Loaded { load, .. } => {
                    let Some((_, a)) = res.scalar.iter().find(|s| s.0 == *load) else {
                        return Err(Refusal::Code);
                    };
                    match a.param {
                        CODE if d.role == Role::Sampler => {}
                        CODE | larp_shader::resource::MEMORY => return Err(Refusal::Memory),
                        param => match root(param) {
                            // Its entries are among those added above.
                            Some(RootType::Table) => {}
                            Some(RootType::SamplerHeap) if d.role == Role::Sampler => {}
                            Some(RootType::ResourceHeap) if heap && !writes_through(p, d.site) => {}
                            Some(RootType::ResourceHeap | RootType::SamplerHeap) => return Err(Refusal::Heap),
                            _ => return Err(Refusal::Memory),
                        },
                    }
                }
                Source::Fetched { .. } => return Err(Refusal::Fetched),
                Source::Constant(_) if d.role == Role::Sampler => {}
                Source::Constant(_) => return Err(Refusal::Built),
                Source::Built { address, .. } => match address.param {
                    CODE => {}
                    param if root(param) == Some(RootType::Descriptor) => reach.roots.push(layout[param].slot),
                    _ => return Err(Refusal::Built),
                },
                Source::Phi { .. } | Source::Select { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                    unreachable!("leaves are no joins")
                }
            }
        }
    }
    for t in &mut reach.tables {
        t.1.sort_unstable();
        t.1.dedup();
    }
    reach.roots.sort_unstable();
    reach.roots.dedup();
    Ok(reach)
}

/// [`of`] for the program of a shader container, as the translation builds
/// and tracks it (`larp_shader::emit`'s `translate_structured`).
pub(crate) fn container_reach(container: &[u8]) -> Result<Reach, Refusal> {
    container_reach_with(container, true, true)
}

/// [`container_reach`], with [`of_with`]'s `picked` and `heap`.
pub(crate) fn container_reach_with(container: &[u8], picked: bool, heap: bool) -> Result<Reach, Refusal> {
    use larp_shader::{Container, FourCC};
    let c = Container::parse(container).map_err(|_| Refusal::Code)?;
    let part = c.part(FourCC::DXIL).ok_or(Refusal::Code)?;
    let programs = larp_shader::native_programs(part.data).map_err(|_| Refusal::Code)?;
    let native = programs
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
        .ok_or(Refusal::Code)?;
    let p = larp_shader::spill::build(&native).map_err(|_| Refusal::Code)?;
    let st = larp_shader::structure::structure(&p);
    let res = larp_shader::resource::track(&p, &native.layout, native.stage, st.as_ref().ok()).map_err(|_| Refusal::Code)?;
    of_with(&native, &p, &res, picked, heap)
}

/// The memory of the views at the entries `reach` names, into `a`: for
/// each table, its title address (`table`, by root parameter), each
/// entry's view there (`view`, by the descriptor's address) and that view's
/// memory (`spans`, writing it when `writes` and the view is unordered
/// access). The unordered-access views found, or None if any table, view
/// or memory is not known.
pub(crate) fn table_spans(
    reach: &Reach,
    table: impl Fn(u8) -> Option<u64>,
    view: impl Fn(u64) -> Option<crate::descriptor::View>,
    mut spans: impl FnMut(&crate::descriptor::View, bool, &mut super::Access) -> bool,
    writes: bool,
    a: &mut super::Access,
) -> Option<usize> {
    use crate::descriptor::View;
    let mut unordered = 0;
    for (slot, entries) in &reach.tables {
        let base = table(*slot)?;
        for &k in entries {
            let v = view(base.checked_add(u64::from(k) * 32)?)?;
            let uav = matches!(v, View::Unordered(..) | View::Placed(true, ..));
            unordered += usize::from(uav);
            if !spans(&v, uav && writes, a) {
                return None;
            }
        }
    }
    Some(unordered)
}

#[cfg(test)]
#[path = "reach_tests.rs"]
mod tests;
