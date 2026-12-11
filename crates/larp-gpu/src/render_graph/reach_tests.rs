//! The entries a program reads, on small programs of GFX10 words (each
//! checked against its SP3 text), and the accesses and barriers they make.

use super::*;
use crate::descriptor::View;
use crate::render_graph::{Access, Graph, Order};
use larp_shader::native::{ComputeIo, StageIo};

const S_ENDPGM: u32 = 0xBF81_0000;
/// `s_mov_b32 s4, s0`, `s_mov_b32 s5, 0`, `s_mov_b32 s6, s1`,
/// `s_mov_b32 s7, 0`: the two tables' addresses as 64-bit bases.
const BASES: [u32; 4] = [0xBE84_0300, 0xBE85_0380, 0xBE86_0301, 0xBE87_0380];

/// `s_load_dwordx<n> s[d:...], s[base:base+1], <offset>` (no SGPR offset).
fn s_load(n: u32, d: u32, base: u32, offset: i32) -> [u32; 2] {
    let op = match n {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        16 => 4,
        _ => unreachable!(),
    };
    [0b111101 << 26 | op << 18 | d << 6 | base >> 1, 0x7D << 25 | (offset as u32 & 0x1F_FFFF)]
}

/// `s_load_dwordx4 s[d:d+3], s[base:base+1], s<soffset>` (offset 0).
fn s_load_by(d: u32, base: u32, soffset: u32) -> [u32; 2] {
    [0b111101 << 26 | 2 << 18 | d << 6 | base >> 1, soffset << 25]
}

/// `s_lshl_b32 s<d>, s<s>, <by>`.
fn s_lshl(d: u32, s: u32, by: u32) -> u32 {
    0x8000_0000 | 0x1e << 23 | d << 16 | (128 + by) << 8 | s
}

/// `buffer_load_dword v5, v0, s[rsrc:rsrc+3], 0` (no index or offset: v0 unread).
fn buffer_load(rsrc: u32) -> [u32; 2] {
    [0xE030_0000, 0x8000_0500 | (rsrc >> 2) << 16]
}

/// `buffer_store_dword v4, v0, s[rsrc:rsrc+3], 0` (v0 unread).
fn buffer_store(rsrc: u32) -> [u32; 2] {
    [0xE070_0000, 0x8000_0400 | (rsrc >> 2) << 16]
}

fn param(root: RootType, user_data: u8, slot: u8) -> RootParam {
    RootParam { root, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data, slot }
}

/// Two tables at root parameters 3 and 5 (s0 and s1) and a root constant at
/// parameter 6 (s2), unless `layout` says otherwise.
fn native(words: &[u32], layout: Option<Vec<RootParam>>) -> NativeProgram {
    let code: Vec<u8> = words.iter().chain([&S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: layout.unwrap_or_else(|| {
            vec![param(RootType::Table, 0, 3), param(RootType::Table, 1, 5), param(RootType::Constants, 2, 6)]
        }),
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo { rsrc2: 3 << 1, threads: [32, 1, 1] }),
        code,
    }
}

fn reach(words: &[u32], layout: Option<Vec<RootParam>>) -> Result<Reach, Refusal> {
    reach_with(words, layout, true)
}

fn reach_with(words: &[u32], layout: Option<Vec<RootParam>>, picked: bool) -> Result<Reach, Refusal> {
    reach_heap(words, layout, picked, true)
}

fn reach_heap(words: &[u32], layout: Option<Vec<RootParam>>, picked: bool, heap: bool) -> Result<Reach, Refusal> {
    let native = native(words, layout);
    let p = larp_shader::spill::build(&native).expect("build");
    let st = larp_shader::structure::structure(&p);
    let res = larp_shader::resource::track(&p, &native.layout, native.stage, st.as_ref().ok()).map_err(|_| Refusal::Code)?;
    of_with(&native, &p, &res, picked, heap)
}

fn text(words: &[u32]) -> Vec<String> {
    let code: Vec<u8> = words.iter().chain([&S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
    let mut out: Vec<String> = larp_shader::gfx10::decode(&code).expect("decode").iter().map(|i| i.text(false)).collect();
    assert_eq!(out.pop().as_deref(), Some("s_endpgm"));
    out
}

fn words(parts: &[&[u32]]) -> Vec<u32> {
    parts.iter().flat_map(|p| p.iter().copied()).collect()
}

/// Reads table 3's entry 2 and writes through table 5's entry 1.
fn copy() -> Vec<u32> {
    words(&[&BASES, &s_load(4, 8, 4, 0x40), &s_load(4, 16, 6, 0x20), &buffer_load(8), &buffer_store(16)])
}

#[test]
fn the_words_say_what_they_should() {
    assert_eq!(
        text(&copy())[4..],
        [
            "s_load_dwordx4 s[8:11], s[4:5], 0x000040",
            "s_load_dwordx4 s[16:19], s[6:7], 0x000020",
            "buffer_load_dword v5, v0, s[8:11], 0",
            "buffer_store_dword v4, v0, s[16:19], 0",
        ]
    );
    let w = words(&[&[s_lshl(12, 2, 5)], &s_load_by(8, 4, 12), &s_load(8, 8, 4, 0x30), &s_load(1, 8, 4, -32), &s_load(1, 20, 4, 100)]);
    assert_eq!(
        text(&w),
        [
            "s_lshl_b32 s12, s2, 5",
            "s_load_dwordx4 s[8:11], s[4:5], s12",
            "s_load_dwordx8 s[8:15], s[4:5], 0x000030",
            "s_load_dword s8, s[4:5], 0x1fffe0",
            "s_load_dword s20, s[4:5], 0x000064",
        ]
    );
}

#[test]
fn fixed_loads_read_their_entries_alone() {
    let r = reach(&copy(), None).expect("known");
    assert_eq!(r.tables, vec![(3, vec![2]), (5, vec![1])]);
    assert!(r.roots.is_empty());
}

#[test]
fn a_load_reads_every_entry_its_dwords_lie_in() {
    // Eight dwords from byte 48: entries 1 and 2. A dword read as a number
    // (at byte 100, entry 3) is read too.
    let w = words(&[&BASES, &s_load(8, 8, 4, 0x30), &s_load(1, 20, 4, 100), &buffer_load(8)]);
    assert_eq!(reach(&w, None).expect("known").tables, vec![(3, vec![1, 2, 3])]);
}

#[test]
fn a_computed_entry_refuses() {
    // The entry a root constant names: any entry of the table, unless picked
    // views are taken (below).
    let w = words(&[&BASES, &[s_lshl(12, 2, 5)], &s_load_by(8, 4, 12), &buffer_load(8)]);
    assert_eq!(reach_with(&w, None, false), Err(Refusal::Computed));
}

#[test]
fn a_view_a_root_constant_picks_is_the_binds() {
    // The descriptor at (root constant << 5) of table 3, used as a buffer:
    // a view the bind picks from the same constant, so the program's other
    // entries are known and that one is the bind's.
    let w = words(&[&BASES, &[s_lshl(12, 2, 5)], &s_load_by(8, 4, 12), &buffer_load(8), &s_load(4, 16, 6, 0x20), &buffer_store(16)]);
    assert_eq!(reach(&w, None).expect("known").tables, vec![(5, vec![1])]);
}

#[test]
fn a_computed_entry_no_root_constant_picks_refuses() {
    // Shifted from table 5's address, not a root constant: no picked view.
    let w = words(&[&BASES, &[s_lshl(12, 1, 5)], &s_load_by(8, 4, 12), &buffer_load(8)]);
    assert_eq!(reach(&w, None), Err(Refusal::Computed));
    // Picked by a root constant but read as numbers, not a view: refused.
    let w = words(&[&BASES, &[s_lshl(12, 2, 5)], &s_load_by(8, 4, 12)]);
    assert_eq!(reach(&w, None), Err(Refusal::Computed));
}

#[test]
fn an_entry_before_the_table_refuses() {
    let w = words(&[&BASES, &s_load(4, 8, 4, -32), &buffer_load(8)]);
    assert_eq!(reach(&w, None), Err(Refusal::Far));
}

#[test]
fn a_view_from_the_heap_refuses() {
    let layout = vec![param(RootType::ResourceHeap, 0, 3), param(RootType::Table, 1, 5)];
    let w = words(&[&BASES, &s_load(4, 8, 4, 0x40), &buffer_load(8)]);
    assert_eq!(reach_heap(&w, Some(layout), true, false), Err(Refusal::Heap));
}

#[test]
fn views_from_the_heap_only_read_read_all_memory() {
    // A view from the heap at an index a root constant computes, read; and
    // table 5's entry 1 written: known, with the heap read whole.
    let layout = vec![param(RootType::ResourceHeap, 0, 3), param(RootType::Table, 1, 5), param(RootType::Constants, 2, 6)];
    let w = words(&[&BASES, &[s_lshl(12, 2, 5)], &s_load_by(8, 4, 12), &buffer_load(8), &s_load(4, 16, 6, 0x20), &buffer_store(16)]);
    let r = reach(&w, Some(layout.clone())).expect("known");
    assert!(r.heap_reads);
    assert_eq!(r.tables, vec![(5, vec![1])]);
    // Written through a view from the heap: refused.
    let w = words(&[&BASES, &[s_lshl(12, 2, 5)], &s_load_by(8, 4, 12), &buffer_store(8)]);
    assert_eq!(reach(&w, Some(layout)), Err(Refusal::Heap));
}

/// A read of every title memory span has a hazard with any writer and none
/// with any reader: heap readers run beside each other and other readers,
/// after and before writers.
#[test]
fn heap_readers_order_against_writers_only() {
    let mut all = Access::default();
    all.read(0, u64::MAX);
    let mut writer = Access::default();
    writer.write(1 << 40, 64);
    let mut reader = Access::default();
    reader.read(1 << 40, 64);
    assert!(all.hazard(&all).is_none());
    assert!(all.hazard(&reader).is_none() && reader.hazard(&all).is_none());
    assert!(all.hazard(&writer).is_some() && writer.hazard(&all).is_some());
}

#[test]
fn a_container_that_is_none_refuses() {
    assert_eq!(container_reach(&[]), Err(Refusal::Code));
    assert_eq!(container_reach(b"DXBC not really"), Err(Refusal::Code));
}

/// Table `slot`'s title address in the tests.
fn table_at(slot: u8) -> Option<u64> {
    matches!(slot, 3 | 5).then(|| u64::from(slot) << 20)
}

/// A shader view (a constant view stands in) at even entries, unordered
/// access at odd ones; none past entry 7.
fn view_at(handle: u64) -> Option<View> {
    let k = (handle & 0xF_FFFF) / 32;
    let mem = (handle >> 20) << 16 | k << 8;
    (k < 8).then(|| if k % 2 == 0 { View::Constant(mem, 0x100) } else { View::Unordered(mem as usize, 0, None) })
}

fn spans(v: &View, write: bool, a: &mut Access) -> bool {
    let at = match *v {
        View::Constant(at, _) => at,
        View::Unordered(r, ..) => r as u64,
        _ => return false,
    };
    a.read(at, 0x100);
    if write {
        a.write(at, 0x100);
    }
    true
}

fn access(r: &Reach, writes: bool) -> Option<Access> {
    let mut a = Access::default();
    let n = table_spans(r, table_at, view_at, spans, writes, &mut a)?;
    assert_eq!(writes && n == 0, false, "a writer with no unordered view");
    Some(a)
}

#[test]
fn the_entries_views_are_read_and_unordered_ones_written() {
    let r = Reach { tables: vec![(3, vec![0, 1]), (5, vec![2])], roots: Vec::new(), heap_reads: false };
    let a = access(&r, true).expect("known");
    assert_eq!(a.reads, vec![(0x30000, 0x30100), (0x30100, 0x30200), (0x50200, 0x50300)]);
    assert_eq!(a.writes, vec![(0x30100, 0x30200)], "only the unordered view is written");
    let a = access(&r, false).expect("known");
    assert!(a.writes.is_empty(), "a program that stores nothing writes nothing");
}

#[test]
fn an_unknown_table_or_view_is_unknown() {
    let past = Reach { tables: vec![(3, vec![1, 8])], roots: Vec::new(), heap_reads: false };
    assert_eq!(table_spans(&past, table_at, view_at, spans, true, &mut Access::default()), None, "no view at entry 8");
    let unbound = Reach { tables: vec![(4, vec![0])], roots: Vec::new(), heap_reads: false };
    assert_eq!(table_spans(&unbound, table_at, view_at, spans, true, &mut Access::default()), None, "table 4 not set");
    let sampler = |_: &View, _: bool, _: &mut Access| false;
    let r = Reach { tables: vec![(3, vec![0])], roots: Vec::new(), heap_reads: false };
    assert_eq!(table_spans(&r, table_at, view_at, sampler, false, &mut Access::default()), None, "memory not known");
}

const COMPUTE: Order = Order { after_compute: true, compute: true, all: false };

/// The title's chain: A writes entry 1 of table 3, a barrier, B (another
/// view, at table 5), a barrier, C reads what A wrote. B is recorded
/// ahead of the first barrier, the two barriers go out as one before C.
#[test]
fn a_chain_through_tables_defers_and_merges_its_barriers() {
    let a = access(&Reach { tables: vec![(3, vec![0, 1])], roots: Vec::new(), heap_reads: false }, true).unwrap();
    let b = access(&Reach { tables: vec![(5, vec![2, 3])], roots: Vec::new(), heap_reads: false }, true).unwrap();
    let c = access(&Reach { tables: vec![(3, vec![1]), (5, vec![5])], roots: Vec::new(), heap_reads: false }, true).unwrap();
    let mut g = Graph::<u32>::default();
    assert_eq!(g.defer(1, &[0], COMPUTE), Some(vec![0]), "nothing known before the first barrier");
    assert_eq!(g.dispatch(1, &a, None), None);
    assert_eq!(g.defer(1, &[1], COMPUTE), None, "owed");
    assert_eq!(g.dispatch(1, &b, None), None, "B meets nothing A touched: ahead of the barrier");
    assert_eq!(g.defer(1, &[2], COMPUTE), None, "merged with the one owed");
    assert_eq!(g.dispatch(1, &c, None), Some(vec![1, 2]), "C reads what A wrote: both barriers first");
    assert_eq!(g.stats.moved, 1);
}

/// A program whose entries are not known has accesses that meet everything.
#[test]
fn a_refused_program_keeps_every_barrier() {
    let a = access(&Reach { tables: vec![(3, vec![0, 1])], roots: Vec::new(), heap_reads: false }, true).unwrap();
    let mut g = Graph::<u32>::default();
    g.defer(1, &[0], COMPUTE);
    g.dispatch(1, &a, None);
    assert_eq!(g.defer(1, &[1], COMPUTE), None);
    assert_eq!(g.dispatch(1, &Access::unknown(), None), Some(vec![1]));
}

/// Offline census of a shader corpus (`created-shaders.bin`, not in the
/// repository): for each compute program, why its table entries are not
/// known, with and without views a root constant picks
/// ([`super::of_with`]'s `picked`). `LARP_REACH_CORPUS=<corpus>`,
/// `LARP_REACH_OUT=<tsv>` (hash, refusal without, refusal with); ignored
/// without them.
#[test]
#[ignore = "needs a shader corpus"]
fn corpus_refusals() {
    let Ok(path) = std::env::var("LARP_REACH_CORPUS") else { return };
    let out = std::env::var("LARP_REACH_OUT").expect("LARP_REACH_OUT");
    let data = std::fs::read(path).expect("read corpus");
    assert!(data.starts_with(b"VICPSHD1"), "not a created-shaders.bin");
    let name = |r: &Result<Reach, Refusal>| match r {
        Ok(_) => "known",
        Err(e) => e.name(),
    };
    let mut rows = String::new();
    let mut counts: std::collections::BTreeMap<(&str, &str), u32> = Default::default();
    // `LARP_REACH_ONLY=<file>`: only the programs whose hash starts a line.
    let only: Option<std::collections::HashSet<String>> = std::env::var("LARP_REACH_ONLY")
        .ok()
        .map(|f| std::fs::read_to_string(f).expect("only").lines().filter_map(|l| l.split('\t').next()).map(str::to_owned).collect());
    let mut at = 8;
    while at + 4 <= data.len() {
        let n = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        let Some(c) = data.get(at..at + n) else { break };
        at += n;
        if let Some(only) = &only
            && !only.contains(&blake3::hash(c).to_hex()[..16])
        {
            continue;
        }
        let compute = larp_shader::Container::parse(c)
            .ok()
            .and_then(|k| k.part(larp_shader::FourCC::DXIL).map(|p| larp_shader::native_programs(p.data)))
            .and_then(Result::ok)
            .is_some_and(|ps| ps.iter().any(|p| p.stage == HwStage::Cs));
        if !compute {
            continue;
        }
        eprintln!("AT {at}");
        let started = std::time::Instant::now();
        let before = super::container_reach_with(c, true, false);
        let after = super::container_reach_with(c, true, true);
        let took = started.elapsed();
        if took.as_secs_f64() > 1.0 {
            eprintln!("SLOW {:.1} s container at byte {at}", took.as_secs_f64());
        }
        *counts.entry((name(&before), match &after { Ok(r) if r.heap_reads => "heap reads", r => name(r) })).or_default() += 1;
        let after_name = match &after {
            Ok(r) if r.heap_reads => "heap reads",
            r => name(r),
        };
        *counts.entry((name(&before), after_name)).or_default() += 0;
        rows.push_str(&format!("{}\t{}\t{}\n", &blake3::hash(c).to_hex()[..16], name(&before), after_name));
    }
    std::fs::write(out, rows).expect("write");
    for ((b, a), n) in &counts {
        println!("REACH {n}\t{b}\t->\t{a}");
    }
}

/// What the computed term of a heap load is made of, for the corpus census.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Made {
    /// Literals and root constants alone: known at the bind.
    Constants,
    /// A root parameter's address (a table or view base).
    RootAddress,
    /// Something read from memory (a scalar or vector load).
    Memory,
    /// A lane's own value (a VGPR, a vector instruction).
    Lanes,
    /// Anything the walk does not follow.
    Other,
}

/// The worst [`Made`] of value `v` of `p`, under layout `layout` of stage
/// `stage`.
fn made_of(
    p: &larp_shader::ir::Program,
    layout: &[RootParam],
    stage: HwStage,
    v: larp_shader::ir::Value,
    depth: u32,
) -> Made {
    use larp_shader::ir::Reg;
    if depth > 24 {
        return Made::Other;
    }
    if let Some(&(reg, _)) = p.inputs.iter().find(|i| i.1 == v) {
        let Reg::S(code) = reg else { return Made::Lanes };
        let param = layout.iter().find(|rp| {
            let first = stage.user_sgpr(rp.user_data);
            u32::from(code).checked_sub(first.into()).is_some_and(|d| d < rp.sgprs)
        });
        return match param.map(|rp| rp.root) {
            Some(RootType::Constants) => Made::Constants,
            Some(_) => Made::RootAddress,
            None => Made::Other,
        };
    }
    for b in &p.blocks {
        if let Some(phi) = b.phis.iter().find(|ph| ph.value == v) {
            return phi.args.iter().map(|&a| made_of(p, layout, stage, a, depth + 1)).max().unwrap_or(Made::Other);
        }
        if let Some(inst) = b.insts.iter().find(|i| i.writes.iter().any(|w| w.1 == v)) {
            let name = inst.name();
            if name.starts_with("s_load") || name.starts_with("s_buffer_load") || name.starts_with("buffer_") || name.starts_with("global_") {
                return Made::Memory;
            }
            if name.starts_with("v_readfirstlane") || name.starts_with("v_readlane") {
                return Made::Lanes;
            }
            if !name.starts_with("s_") {
                return Made::Lanes;
            }
            return inst
                .reads
                .iter()
                .filter(|r| !matches!(r.0, Reg::Scc))
                .map(|r| made_of(p, layout, stage, r.1, depth + 1))
                .max()
                .unwrap_or(Made::Constants);
        }
    }
    Made::Other
}

/// Offline census of the heap loads of a corpus's programs refused as
/// "descriptor from the heap": what each one's computed index is made of
/// (the worst of a program's loads). `LARP_REACH_CORPUS`, `LARP_REACH_ONLY`
/// as for [`corpus_refusals`]; `LARP_HEAP_OUT=<tsv>` (hash, made).
#[test]
#[ignore = "needs a shader corpus"]
fn corpus_heap_indices() {
    use larp_shader::{Container, FourCC};
    let Ok(path) = std::env::var("LARP_REACH_CORPUS") else { return };
    let out = std::env::var("LARP_HEAP_OUT").expect("LARP_HEAP_OUT");
    let only: Option<std::collections::HashSet<String>> = std::env::var("LARP_REACH_ONLY")
        .ok()
        .map(|f| std::fs::read_to_string(f).expect("only").lines().filter_map(|l| l.split('\t').next()).map(str::to_owned).collect());
    let data = std::fs::read(path).expect("read corpus");
    let mut rows = String::new();
    let mut at = 8;
    while at + 4 <= data.len() {
        let n = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        let Some(c) = data.get(at..at + n) else { break };
        at += n;
        let hash = blake3::hash(c).to_hex()[..16].to_string();
        if only.as_ref().is_some_and(|o| !o.contains(&hash)) {
            continue;
        }
        if super::container_reach_with(c, true, false) != Err(Refusal::Heap) {
            continue;
        }
        let Ok(k) = Container::parse(c) else { continue };
        let Some(part) = k.part(FourCC::DXIL) else { continue };
        let Ok(programs) = larp_shader::native_programs(part.data) else { continue };
        let Some(native) = programs.into_iter().find(|p| p.stage == HwStage::Cs) else { continue };
        let Ok(p) = larp_shader::spill::build(&native) else { continue };
        let st = larp_shader::structure::structure(&p);
        let Ok(res) = larp_shader::resource::track(&p, &native.layout, native.stage, st.as_ref().ok()) else { continue };
        let heap = |param: usize| native.layout.get(param).is_some_and(|rp| rp.root == RootType::ResourceHeap);
        let mut worst = None;
        for (_, a) in res.scalar.iter().filter(|(_, a)| heap(a.param)) {
            let m = match a.dynamic {
                None => Made::Constants,
                Some(v) => made_of(&p, &native.layout, native.stage, v, 0),
            };
            worst = Some(worst.map_or(m, |w: Made| w.max(m)));
        }
        let fetched_from_heap = res.descriptors.iter().any(|d| {
            d.source.leaves().iter().any(|l| matches!(l, larp_shader::resource::Source::Fetched { .. }))
        });
        rows.push_str(&format!("{hash}\t{:?}\t{}\n", worst, fetched_from_heap));
    }
    std::fs::write(out, rows).expect("write");
}
