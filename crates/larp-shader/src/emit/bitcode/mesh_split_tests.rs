//! A mesh program split into an index program and a vertex program
//! (`opt/mesh_split.rs`) draws what it draws: for made-up memory and groups,
//! the index program lists the mesh program's primitives that have area, in
//! order (as indices of the vertex buffer the vertex program shades), every
//! other slot of the group degenerate, and the vertex program writes for
//! each vertex such a primitive names the outputs the mesh program's thread
//! wrote for it, the same values in the same order. Programs that do not
//! split are refused, with why.

use std::collections::HashMap;

use super::interp::{Record, Thread, check_dominance, run_thread, run_thread_narrow};
use super::opt::{MeshCounts, Request};
use super::{Attr, Bin, Cast, Module, Term, V, pred};

const LANES: u32 = 128;
const MAX_PRIMS: u32 = 128;
const LIMIT: usize = 4096;

#[derive(Clone, Copy, Default)]
struct Shape {
    /// The vertex part reads another lane (`waveReadLaneFirst`).
    wave: bool,
    /// A vertex output names the next lane's vertex.
    other_vertex: bool,
    /// A per-primitive output.
    prim_out: bool,
    /// The vertex part writes a UAV.
    uav: bool,
}

/// A mesh program shaped as the lowering makes the console's meshlet
/// programs: the maxima and a culled primitive per thread first, a header
/// read of the group (`V` vertices, `P` primitives, where its data lies), the
/// request sent from thread 0, then `if lane < V` the lane's vertex (data
/// read, float work, a loop, rows of outputs, all of its own vertex), and
/// `if lane < P` its primitive: three 7-bit corners of one dword (below `V`),
/// culled by its sign bit or past the lanes.
fn template(s: Shape) -> (Module, MeshCounts) {
    let mut m = Module::default();
    let i1 = m.int(1);
    let i8t = m.int(8);
    let i32t = m.int(32);
    let f32t = m.float();
    let void = m.void();
    let main_t = m.func_ty(void, vec![]);
    m.ptr(main_t);
    m.function("main", main_t, None, true);
    let i8p = m.ptr(i8t);
    let handle = m.named_struct("dx.types.Handle", vec![i8p]);
    let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
    let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
    let ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
    let decl = |m: &mut Module, name: &str, r, params: Vec<_>, attr| {
        let mut all = vec![i32t];
        all.extend(params);
        let t = m.func_ty(r, all);
        m.ptr(t);
        m.function(name, t, Some(attr), false)
    };
    let f_tid = decl(&mut m, "dx.op.flattenedThreadIdInGroup.i32", i32t, vec![], Attr::ReadNone);
    let f_gid = decl(&mut m, "dx.op.groupId.i32", i32t, vec![i32t], Attr::ReadNone);
    let f_wave = decl(&mut m, "dx.op.waveReadLaneFirst.f32", f32t, vec![f32t], Attr::NoUnwind);
    let f_counts = decl(&mut m, "dx.op.setMeshOutputCounts", void, vec![i32t, i32t], Attr::NoUnwind);
    let f_indices = decl(&mut m, "dx.op.emitIndices", void, vec![i32t; 4], Attr::NoUnwind);
    let f_vf = decl(
        &mut m,
        "dx.op.storeVertexOutput.f32",
        void,
        vec![i32t, i32t, i8t, f32t, i32t],
        Attr::NoUnwind,
    );
    let f_vi = decl(
        &mut m,
        "dx.op.storeVertexOutput.i32",
        void,
        vec![i32t, i32t, i8t, i32t, i32t],
        Attr::NoUnwind,
    );
    let f_pi = decl(
        &mut m,
        "dx.op.storePrimitiveOutput.i32",
        void,
        vec![i32t, i32t, i8t, i32t, i32t],
        Attr::NoUnwind,
    );
    let f_bind = decl(&mut m, "dx.op.createHandleFromBinding", handle, vec![bind_t, i32t, i1], Attr::ReadNone);
    let f_ann = decl(&mut m, "dx.op.annotateHandle", handle, vec![handle, props_t], Attr::ReadNone);
    let f_raw = decl(
        &mut m,
        "dx.op.rawBufferLoad.i32",
        ret,
        vec![handle, i32t, i32t, i8t, i32t],
        Attr::ReadOnly,
    );
    let f_store = decl(
        &mut m,
        "dx.op.rawBufferStore.i32",
        void,
        vec![handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t],
        Attr::NoUnwind,
    );

    let e = m.new_block();
    let (first, top, vert, head, body, vend, pcheck, prim, out) = (
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
    );
    let k = |m: &mut Module, x: u32| m.i32(x);
    // A view nothing in the draw writes, and one it writes (u1).
    let view_of = |m: &mut Module, class: u8, reg: u32| {
        let f = [m.i32(reg), m.i32(reg), m.i32(0), m.i8(class)];
        let bind = m.aggregate(bind_t, &f);
        let (k217, r, no) = (m.i32(217), m.i32(reg), m.bool(false));
        let made = m.call(e, f_bind, vec![k217, bind, r, no]);
        let p = [m.i32(if class == 1 { 11 | 0x1000 } else { 11 }), m.i32(0)];
        let props = m.aggregate(props_t, &p);
        let k216 = m.i32(216);
        m.call(e, f_ann, vec![k216, made, props])
    };
    let view = view_of(&mut m, 0, 3);
    let uav = view_of(&mut m, 1, 1);
    let read = |m: &mut Module, b: usize, at: V, word: u32| {
        let (k139, u, mask, align) = (m.i32(139), m.undef(i32t), m.i8(15), m.i32(4));
        let r = m.call(b, f_raw, vec![k139, view, at, u, mask, align]);
        m.extract(b, r, word)
    };
    let k96 = k(&mut m, 96);
    let flat = m.call(e, f_tid, vec![k96]);
    let (k168, k128) = (k(&mut m, 168), k(&mut m, 128));
    let counts = m.call(e, f_counts, vec![k168, k128, k128]);
    let (k169, z) = (k(&mut m, 169), k(&mut m, 0));
    let cull = m.call(e, f_indices, vec![k169, flat, z, z, z]);
    let k94 = k(&mut m, 94);
    let g = m.call(e, f_gid, vec![k94, z]);
    let k16 = k(&mut m, 16);
    let at = m.bin(e, Bin::Mul, g, k16);
    let hdr = read(&mut m, e, at, 0);
    let (k7, k14, k127, k1) = (k(&mut m, 7), k(&mut m, 14), k(&mut m, 127), k(&mut m, 1));
    let v0 = m.bin(e, Bin::And, hdr, k127);
    let nv = m.bin(e, Bin::Add, v0, k1);
    let p0 = m.bin(e, Bin::LShr, hdr, k7);
    let p0 = m.bin(e, Bin::And, p0, k127);
    let np = m.bin(e, Bin::Add, p0, k1);
    let data = m.bin(e, Bin::LShr, hdr, k14);
    let is_first = m.cmp(e, pred::EQ, flat, z);
    m.terminate(e, Term::CondBr(is_first, first, top));
    // The request, from thread 0.
    let k12 = k(&mut m, 12);
    let hi = m.bin(first, Bin::Shl, np, k12);
    let m0 = m.bin(first, Bin::Or, hi, nv);
    m.terminate(first, Term::Br(top));
    let lane_v = m.cmp(top, pred::IULT, flat, nv);
    m.terminate(top, Term::CondBr(lane_v, vert, pcheck));

    // The vertex: its data, float work, a loop of its own count, outputs.
    let base = m.bin(vert, Bin::Add, data, flat);
    let at = m.bin(vert, Bin::Mul, base, k16);
    let w: Vec<V> = (0..4).map(|c| read(&mut m, vert, at, c)).collect();
    let f: Vec<V> = w.iter().map(|&x| m.cast(vert, Cast::Bitcast, x, f32t)).collect();
    let fm = m.bin(vert, Bin::Mul, f[0], f[1]);
    let fa = m.bin(vert, Bin::Add, fm, f[2]);
    let k3 = k(&mut m, 3);
    let trips = m.bin(vert, Bin::And, w[3], k3);
    m.terminate(vert, Term::Br(head));
    let (i, acc) = (m.phi(head, i32t), m.phi(head, f32t));
    let more = m.cmp(head, pred::IULT, i, trips);
    m.terminate(head, Term::CondBr(more, body, vend));
    let half = m.f32(1.5f32.to_bits());
    let ab = m.bin(body, Bin::Mul, acc, half);
    let ab = m.bin(body, Bin::Add, ab, f[3]);
    let ib = m.bin(body, Bin::Add, i, k1);
    m.terminate(body, Term::Br(head));
    m.set_phi(i, vec![(z, vert), (ib, body)]);
    m.set_phi(acc, vec![(fa, vert), (ab, body)]);
    let k171 = k(&mut m, 171);
    let vtx = if s.other_vertex {
        m.bin(vend, Bin::Xor, flat, k1)
    } else {
        flat
    };
    let row0 = [acc, fm, f[2], f[3]];
    for (col, &x) in row0.iter().enumerate() {
        let x = if s.wave && col == 0 {
            let k118 = m.i32(118);
            m.call(vend, f_wave, vec![k118, x])
        } else {
            x
        };
        let c = m.i8(col as u8);
        m.call(vend, f_vf, vec![k171, z, z, c, x, vtx]);
    }
    let gx = m.bin(vend, Bin::Xor, w[3], g);
    let c0 = m.i8(0);
    m.call(vend, f_vi, vec![k171, k1, z, c0, gx, vtx]);
    if s.uav {
        let (k140, u, mask, align) = (m.i32(140), m.undef(i32t), m.i8(1), m.i32(4));
        let off = m.bin(vend, Bin::Mul, flat, k16);
        m.call(vend, f_store, vec![k140, uav, off, u, gx, u, u, u, mask, align]);
    }
    m.terminate(vend, Term::Br(pcheck));

    // The primitive: three corners of a dword, cut to the vertices, culled
    // past the lanes (as the lowering does) and by the sign bit.
    let lane_p = m.cmp(pcheck, pred::IULT, flat, np);
    m.terminate(pcheck, Term::CondBr(lane_p, prim, out));
    let pat = m.bin(prim, Bin::Add, data, flat);
    let k4 = k(&mut m, 4);
    let pat = m.bin(prim, Bin::Mul, pat, k4);
    let d = read(&mut m, prim, pat, 1);
    let mut culled = m.cmp(prim, pred::SLT, d, z);
    let mut bounds = Vec::new();
    let mut corners = Vec::new();
    for c in 0..3u32 {
        let sh = m.i32(7 * c);
        let x = m.bin(prim, Bin::LShr, d, sh);
        let x = m.bin(prim, Bin::And, x, k127);
        let x = m.bin(prim, Bin::URem, x, nv);
        let past = m.cmp(prim, pred::IUGE, x, k128);
        bounds.push(past);
        culled = m.bin(prim, Bin::Or, culled, past);
        corners.push(x);
    }
    let sel: Vec<V> = corners.iter().map(|&x| m.select(prim, culled, z, x)).collect();
    m.call(prim, f_indices, vec![k169, flat, sel[0], sel[1], sel[2]]);
    if s.prim_out {
        let (k172, k2) = (m.i32(172), m.i32(2));
        m.call(prim, f_pi, vec![k172, k2, z, c0, flat, flat]);
    }
    m.terminate(prim, Term::Br(out));
    m.terminate(out, Term::Ret);
    let V::Inst(m0_at) = m0 else { unreachable!() };
    let plan = MeshCounts {
        requests: vec![Request {
            m0: Some(m0),
            block: first,
            after: Some(m0_at),
        }],
        prologue: Some((counts, cull, flat)),
        vertex_bounds: bounds,
        abort: None,
    };
    (m, plan)
}

/// A group of a mesh program run thread by thread: the counts declared,
/// each vertex's outputs in order (output, row, column, value), and each
/// primitive slot's corners (the last emitted).
struct MeshRun {
    counts: (u64, u64),
    vertices: HashMap<u64, Vec<[u64; 4]>>,
    slots: HashMap<u64, [u64; 3]>,
}

fn thread(group: u32, flat: u32, vertex: Option<u32>) -> Thread {
    Thread {
        group: [group, 0, 0],
        flat,
        threads: [LANES, 1, 1],
        user: Vec::new(),
        vertex,
    }
}

fn run(m: &Module, seed: u64, narrow: Option<u64>, t: Thread) -> Record {
    let r = match narrow {
        Some(n) => run_thread_narrow(m, seed, LIMIT, n, t),
        None => run_thread(m, seed, LIMIT, t),
    };
    assert!(r.finished, "seed {seed}: no return");
    r
}

fn calls(r: Record) -> impl Iterator<Item = Vec<u64>> {
    r.effects.into_iter().filter(|e| e.0 != u64::MAX).map(|e| e.1)
}

fn run_mesh(m: &Module, seed: u64, narrow: Option<u64>, group: u32, lanes: u32) -> MeshRun {
    let mut out = MeshRun {
        counts: (0, 0),
        vertices: HashMap::new(),
        slots: HashMap::new(),
    };
    for l in 0..lanes {
        for a in calls(run(m, seed, narrow, thread(group, l, None))) {
            match a[0] {
                168 => out.counts = (a[1], a[2]),
                169 => {
                    out.slots.insert(a[1], [a[2], a[3], a[4]]);
                }
                171 => out.vertices.entry(a[5]).or_default().push([a[1], a[2], a[3], a[4]]),
                80 => {}
                o => panic!("seed {seed}: mesh effect {o}"),
            }
        }
    }
    out
}

fn has_area(t: &[u64; 3]) -> bool {
    t[0] != t[1] && t[1] != t[2] && t[0] != t[2]
}

/// The mesh program's primitives with area in group `g`, in order, as
/// vertex buffer indices.
fn mesh_list(r: &MeshRun, g: u64, lanes: u64) -> Vec<[u64; 3]> {
    (0..r.counts.1)
        .filter_map(|p| r.slots.get(&p))
        .filter(|t| has_area(t))
        .map(|t| t.map(|i| g * lanes + i))
        .collect()
}

/// The index program's slots of group `g` (all of them written, each once
/// at most per thread, within the group's slots).
fn index_slots(cs: &Module, seed: u64, narrow: Option<u64>, g: u32, lanes: u32, max_prims: u32) -> Vec<[u64; 3]> {
    let mut slots: Vec<Option<[u64; 3]>> = vec![None; max_prims as usize];
    let first = u64::from(g) * u64::from(max_prims);
    for l in 0..lanes {
        for a in calls(run(cs, seed, narrow, thread(g, l, None))) {
            match a[0] {
                140 => {
                    let off = a[2];
                    assert_eq!(off % 12, 0, "seed {seed}: slot offset {off}");
                    let s = off / 12;
                    assert!(
                        (first..first + u64::from(max_prims)).contains(&s),
                        "seed {seed} group {g}: slot {s} outside the group's"
                    );
                    assert_eq!(a[8], 7, "three dwords");
                    slots[(s - first) as usize] = Some([a[4], a[5], a[6]]);
                }
                80 => {}
                o => panic!("seed {seed}: index program effect {o}"),
            }
        }
    }
    slots
        .into_iter()
        .enumerate()
        .map(|(s, t)| t.unwrap_or_else(|| panic!("seed {seed} group {g}: slot {s} never written")))
        .collect()
}

/// What the vertex program writes for vertex `v`.
fn vertex_outputs(vs: &Module, seed: u64, narrow: Option<u64>, v: u64) -> Vec<[u64; 4]> {
    calls(run(vs, seed, narrow, thread(0, 0, Some(v as u32))))
        .map(|a| {
            assert_eq!(a[0], 5, "seed {seed}: vertex program effect {}", a[0]);
            [a[1], a[2], a[3], a[4]]
        })
        .collect()
}

/// The split of `ms` (with the clean-up's passes `passes` over each
/// stage), checked against `ms` and `reference` for `seeds` seeds and
/// `groups` groups each: the primitive lists and every named vertex's
/// outputs. The primitives with area and vertices checked.
fn check_split(
    ms: &Module,
    reference: &[&Module],
    passes: u64,
    seeds: u64,
    groups: u32,
    narrow: Option<u64>,
) -> (usize, usize) {
    let mut cs = ms.clone();
    cs.mesh_index_program(LANES, MAX_PRIMS).expect("index program");
    let mut vs = ms.clone();
    vs.mesh_vertex_program(LANES).expect("vertex program");
    for (m, compute) in [(&mut cs, true), (&mut vs, false)] {
        check_dominance(m).expect("dominance");
        if passes != 0 {
            m.preserve_fp_contraction = true;
            m.is_compute = compute;
            m.optimise(passes);
            check_dominance(m).expect("dominance after the clean-up");
        }
        let _ = m.write();
    }
    let (mut prims, mut verts) = (0, 0);
    for seed in 0..seeds {
        for k in 0..groups {
            let g = (seed as u32).wrapping_mul(7919).wrapping_add(k * 13) % 4096;
            let slots = index_slots(&cs, seed, narrow, g, LANES, MAX_PRIMS);
            let base = u64::from(g) * u64::from(LANES);
            let got: Vec<[u64; 3]> = slots.iter().copied().filter(has_area).collect();
            for (n, mesh) in std::iter::once(ms).chain(reference.iter().copied()).enumerate() {
                let r = run_mesh(mesh, seed, narrow, g, LANES);
                // Slot by slot: the primitive emitted there, else degenerate.
                for (p, t) in slots.iter().enumerate() {
                    let p = p as u64;
                    let want = match r.slots.get(&p) {
                        Some(x) if p < r.counts.1 => x.map(|i| base + i),
                        _ => [base; 3],
                    };
                    assert_eq!(*t, want, "seed {seed} group {g} mesh program {n}: slot {p}");
                }
                let want = mesh_list(&r, u64::from(g), u64::from(LANES));
                assert_eq!(got, want, "seed {seed} group {g} mesh program {n}: primitives");
                if n > 0 {
                    continue;
                }
                prims += want.len();
                let mut named: Vec<u64> = want.iter().flatten().copied().collect();
                named.sort_unstable();
                named.dedup();
                for v in named {
                    let own = r.vertices.get(&(v - base)).cloned().unwrap_or_default();
                    assert_eq!(
                        vertex_outputs(&vs, seed, narrow, v),
                        own,
                        "seed {seed} group {g} vertex {v}"
                    );
                    verts += 1;
                }
            }
        }
    }
    (prims, verts)
}

#[test]
fn a_meshlet_program_splits_into_the_same_primitives_and_vertices() {
    let (ms, plan) = template(Shape::default());
    let mut counted = ms.clone();
    assert!(counted.exact_mesh_counts(&plan, LANES, MAX_PRIMS).is_some());
    for passes in [0, super::opt::MODULE] {
        let (p, v) = check_split(&ms, &[&counted], passes, 48, 2, None);
        assert!(p > 1000 && v > 1000, "too little checked: {p} primitives, {v} vertices");
    }
}

#[test]
fn a_meshlet_program_with_its_counts_declared_splits_the_same() {
    let (ms, plan) = template(Shape::default());
    let mut counted = ms.clone();
    assert!(counted.exact_mesh_counts(&plan, LANES, MAX_PRIMS).is_some());
    for passes in [0, super::opt::MODULE] {
        let (p, v) = check_split(&counted, &[&ms], passes, 48, 2, None);
        assert!(p > 1000 && v > 1000, "too little checked: {p} primitives, {v} vertices");
    }
}

#[test]
fn small_values_take_every_branch_both_ways() {
    let (ms, plan) = template(Shape::default());
    let mut counted = ms.clone();
    assert!(counted.exact_mesh_counts(&plan, LANES, MAX_PRIMS).is_some());
    let (p, v) = check_split(&ms, &[&counted], super::opt::MODULE, 48, 2, Some(0xFFFF));
    assert!(p > 100 && v > 100, "too little checked: {p} primitives, {v} vertices");
}

#[test]
fn programs_that_do_not_split_are_refused_with_why() {
    let refused = |s: Shape| {
        let (ms, _) = template(s);
        let mut vs = ms.clone();
        let mut cs = ms.clone();
        (
            vs.mesh_vertex_program(LANES).err(),
            cs.mesh_index_program(LANES, MAX_PRIMS).err(),
        )
    };
    let wave = refused(Shape { wave: true, ..Shape::default() });
    assert_eq!(wave.0, Some("a wave operation in the vertex part"));
    let other = refused(Shape { other_vertex: true, ..Shape::default() });
    assert_eq!(other.0, Some("a vertex written by another thread"));
    let prim = refused(Shape { prim_out: true, ..Shape::default() });
    assert_eq!(prim, (Some("a per-primitive output"), Some("a per-primitive output")));
    let uav = refused(Shape { uav: true, ..Shape::default() });
    assert_eq!(
        uav,
        (Some("a UAV write or another effect"), Some("a UAV write or another effect"))
    );
}

/// Translations of mesh programs (`LARP_SPLIT_DIR`: `<name>.ll`, as
/// `dxc -dumpbin` prints the module, before the clean-up), each split and
/// checked as above for `LARP_SPLIT_SEEDS` (8) seeds of `LARP_SPLIT_GROUPS`
/// (2) groups with made-up values cut to `LARP_SPLIT_NARROW` (0xFFFF);
/// a program that does not split prints why.
#[test]
#[ignore]
fn translations_split_into_the_same_primitives_and_vertices() {
    let dir = std::env::var("LARP_SPLIT_DIR").expect("LARP_SPLIT_DIR");
    let num = |k: &str, d: u64| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d);
    let (seeds, groups) = (num("LARP_SPLIT_SEEDS", 8), num("LARP_SPLIT_GROUPS", 2) as u32);
    let narrow = num("LARP_SPLIT_NARROW", 0xFFFF);
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.ends_with(".ll"))
        .collect();
    names.sort();
    let mut checked = 0;
    for n in &names {
        let text = std::fs::read_to_string(std::path::Path::new(&dir).join(n)).unwrap();
        let ms = super::ll::read(&text).unwrap();
        let (mut vs, mut cs) = (ms.clone(), ms.clone());
        if let Err(why) = vs.mesh_vertex_program(LANES).and(cs.mesh_index_program(LANES, MAX_PRIMS)) {
            eprintln!("REFUSED {n}: {why}");
            continue;
        }
        let (p, v) = check_split(&ms, &[], super::opt::MODULE, seeds, groups, Some(narrow));
        eprintln!("OK {n}: {seeds} seeds x {groups} groups, {p} primitives, {v} vertices");
        checked += 1;
    }
    assert!(checked > 0);
}
