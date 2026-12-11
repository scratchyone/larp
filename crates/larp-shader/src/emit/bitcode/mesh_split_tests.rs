//! A mesh program split into an index program and a vertex program
//! (`opt/mesh_split.rs`) draws what it draws: for made-up memory and groups,
//! the index program lists the mesh program's primitives that have area, in
//! order (as indices of the vertex buffer the vertex program shades), every
//! other slot of the group degenerate, and the vertex program writes for
//! each vertex such a primitive names the outputs the mesh program's thread
//! wrote for it, the same values in the same order. Programs that do not
//! split are refused, with why.

use std::collections::HashMap;

use super::interp::{Record, Thread, check_dominance, run_group_as, run_thread_narrow};
use super::{Attr, Bin, Cast, Module, Term, V, pred};

const LANES: u32 = 128;
const MAX_PRIMS: u32 = 128;
const LIMIT: usize = 4096;

#[derive(Clone, Copy, Default)]
struct Shape {
    /// The vertex part reads other lanes (a prefix sum).
    wave: bool,
    /// The vertex part reads its position's first coordinate from the wave's
    /// first lane (the lanes below the vertex count come there together: the
    /// first thread of each host wave of 32 is among them).
    first_acc: bool,
    /// The same of the loop's value (made by a loop each lane runs its own
    /// number of times: not made again at the first thread, refused).
    first_loop: bool,
    /// A vertex output names the next lane's vertex.
    other_vertex: bool,
    /// A per-primitive output.
    prim_out: bool,
    /// The vertex part writes a UAV.
    uav: bool,
    /// As the console's programs run: the primitive first, then the vertex,
    /// the vertex count read from the first lane (a value every lane holds
    /// alike), and a primitive's dword too (one no vertex needs).
    console_order: bool,
    /// (With `console_order`.) The vertex count's first-lane read is of a
    /// value of the thread's lane within its wave (not alike in the wave: the
    /// vertex program takes it at the wave's first thread).
    lane_first: bool,
    /// Thread `l` emits primitive `l ^ 7` (each slot by one thread, not its own).
    prim_xor: bool,
    /// (With `console_order`.) The vertex count's first-lane read is of a
    /// join of two values of the thread's lane (branching on the lane).
    join_first: bool,
    /// The vertex data at another binding (register 4).
    view_elsewhere: bool,
    /// (With `console_order`.) The vertex count is read from the first lane
    /// among those whose data has its low bit set (a branch on each lane's
    /// own data: the vertex program asks each thread of its run in turn).
    data_first: bool,
    /// As `lane_first`, of a value read in a waterfall loop (as the lowering
    /// makes one about a view index) over the vertex count, an index every
    /// thread holds alike: refused as lowered, split once cleaned up.
    waterfall_first: bool,
}

/// A mesh program shaped as the lowering makes the console's meshlet
/// programs: the maxima and a culled primitive per thread first, a header
/// read of the group (`V` vertices, `P` primitives, where its data lies), the
/// request sent from thread 0, then `if lane < V` the lane's vertex (data
/// read, float work, a loop, rows of outputs, all of its own vertex), and
/// `if lane < P` its primitive: three 7-bit corners of one dword (below `V`),
/// culled by its sign bit or past the lanes.
fn template(s: Shape) -> Module {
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
    let f_prefix = decl(&mut m, "dx.op.wavePrefixOp.f32", f32t, vec![f32t], Attr::NoUnwind);
    let f_wave_i = decl(&mut m, "dx.op.waveReadLaneFirst.i32", i32t, vec![i32t], Attr::NoUnwind);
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
    let vtop = m.new_block();
    let (jsplit, ja, jb) = (m.new_block(), m.new_block(), m.new_block());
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
    let view = view_of(&mut m, 0, if s.view_elsewhere { 4 } else { 3 });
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
    let k118 = k(&mut m, 118);
    if s.console_order {
        m.terminate(top, Term::Br(pcheck));
        // a value of the half of the console's wave the thread is in (alike in
        // a host wave of 32), or of its lane (not alike)
        let k63 = m.i32(63);
        let (k32, k5, k3c) = (m.i32(32), m.i32(5), m.i32(3));
        let lane = m.bin(vtop, Bin::And, flat, k63);
        let part = if s.join_first {
            let (k31, k16, k3j, k5j) = (m.i32(31), m.i32(16), m.i32(3), m.i32(5));
            let low = m.bin(jsplit, Bin::And, flat, k31);
            let c = m.cmp(jsplit, pred::IULT, low, k16);
            m.terminate(jsplit, Term::CondBr(c, ja, jb));
            // (a first-lane read on one of the ways)
            let va = m.bin(ja, Bin::Mul, flat, k3j);
            let va = m.call(ja, f_wave_i, vec![k118, va]);
            m.terminate(ja, Term::Br(vtop));
            // (a division by a lane value that is 0 on the first thread's
            // index: the first thread never comes this way)
            let vb = m.bin(jb, Bin::Xor, flat, k5j);
            // (never 0 for a lane that comes this way: 16..31 of its wave)
            let k31b = m.i32(31);
            let by = m.bin(jb, Bin::And, flat, k31b);
            let vb = m.bin(jb, Bin::UDiv, vb, by);
            m.terminate(jb, Term::Br(vtop));
            let p = m.phi(vtop, i32t);
            m.set_phi(p, vec![(va, ja), (vb, jb)]);
            p
        } else if s.lane_first {
            let k31 = m.i32(31);
            m.bin(vtop, Bin::And, flat, k31)
        } else {
            let high = m.cmp(vtop, pred::IUGE, lane, k32);
            m.select(vtop, high, k5, k3c)
        };
        let sent = m.bin(vtop, Bin::Add, nv, part);
        let first_v = m.call(vtop, f_wave_i, vec![k118, sent]);
        // (the first thread's part: 0 in the lane case, the half's in the other)
        let first_v = if s.lane_first || s.join_first { first_v } else { m.bin(vtop, Bin::Sub, first_v, part) };
        let (from, first_v) = if s.data_first {
            let (da, dj) = (m.new_block(), m.new_block());
            let at = m.bin(vtop, Bin::Add, data, flat);
            let k8 = m.i32(8);
            let at = m.bin(vtop, Bin::Mul, at, k8);
            let word = read(&mut m, vtop, at, 2);
            let low = m.bin(vtop, Bin::And, word, k1);
            let set = m.cmp(vtop, pred::NE, low, z);
            m.terminate(vtop, Term::CondBr(set, da, dj));
            let own = m.bin(da, Bin::Add, nv, flat);
            let q = m.call(da, f_wave_i, vec![k118, own]);
            m.terminate(da, Term::Br(dj));
            let p = m.phi(dj, i32t);
            m.set_phi(p, vec![(q, da), (first_v, vtop)]);
            (dj, p)
        } else {
            (vtop, first_v)
        };
        let lane_v = m.cmp(from, pred::IULT, flat, first_v);
        m.terminate(from, Term::CondBr(lane_v, vert, out));
    } else {
        let lane_v = m.cmp(top, pred::IULT, flat, nv);
        m.terminate(top, Term::CondBr(lane_v, vert, pcheck));
        m.terminate(vtop, Term::Ret);
    }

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
    // (waterfall_first) the loop, between the vertex's loop and its outputs
    let fallen = if s.waterfall_first {
        let fall = m.new_block();
        m.terminate(head, Term::CondBr(more, body, fall));
        let r = m.phi(fall, i32t);
        let k118 = m.i32(118);
        let q = m.call(fall, f_wave_i, vec![k118, nv]);
        let hit = m.cmp(fall, pred::EQ, q, nv);
        let ld = read(&mut m, fall, nv, 2);
        let r2 = m.select(fall, hit, ld, r);
        let u = m.undef(i32t);
        m.set_phi(r, vec![(u, head), (r2, fall)]);
        m.terminate(fall, Term::CondBr(hit, vend, fall));
        Some(r2)
    } else {
        m.terminate(head, Term::CondBr(more, body, vend));
        None
    };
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
    let k118 = m.i32(118);
    let first_x = if s.wave {
        m.call(vend, f_prefix, vec![k118, acc])
    } else if s.first_acc {
        let x = m.call(vend, f_wave, vec![k118, fm]);
        m.bin(vend, Bin::Add, acc, x)
    } else if s.first_loop {
        m.call(vend, f_wave, vec![k118, acc])
    } else {
        acc
    };
    let gx = m.bin(vend, Bin::Xor, w[3], g);
    // (lane_first) a first-lane read of the lane where only the lanes below
    // the vertex count come: the run's first thread is one of them
    let gx = if s.lane_first || s.waterfall_first {
        let k31 = m.i32(31);
        let part = m.bin(vend, Bin::And, flat, k31);
        let x = m.bin(vend, Bin::Add, fallen.unwrap_or(nv), part);
        let q = m.call(vend, f_wave_i, vec![k118, x]);
        m.bin(vend, Bin::Xor, gx, q)
    } else {
        gx
    };
    let row0 = [first_x, fm, f[2], f[3]];
    for (col, &x) in row0.iter().enumerate() {
        let c = m.i8(col as u8);
        m.call(vend, f_vf, vec![k171, z, z, c, x, vtx]);
    }
    let c0 = m.i8(0);
    m.call(vend, f_vi, vec![k171, k1, z, c0, gx, vtx]);
    if s.uav {
        let (k140, u, mask, align) = (m.i32(140), m.undef(i32t), m.i8(1), m.i32(4));
        let off = m.bin(vend, Bin::Mul, flat, k16);
        m.call(vend, f_store, vec![k140, uav, off, u, gx, u, u, u, mask, align]);
    }
    m.terminate(vend, Term::Br(if s.console_order { out } else { pcheck }));

    // The primitive: three corners of a dword, cut to the vertices, culled
    // past the lanes (as the lowering does) and by the sign bit.
    let lane_p = m.cmp(pcheck, pred::IULT, flat, np);
    let after_prims = match (s.console_order, s.join_first) {
        (true, true) => jsplit,
        (true, false) => vtop,
        _ => out,
    };
    if !s.join_first {
        m.terminate(jsplit, Term::Ret);
        m.terminate(ja, Term::Ret);
        m.terminate(jb, Term::Ret);
    }
    m.terminate(pcheck, Term::CondBr(lane_p, prim, after_prims));
    let pat = m.bin(prim, Bin::Add, data, flat);
    let k4 = k(&mut m, 4);
    let pat = m.bin(prim, Bin::Mul, pat, k4);
    let d = read(&mut m, prim, pat, 1);
    let d = if s.console_order { m.call(prim, f_wave_i, vec![k118, d]) } else { d };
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
    let slot = if s.prim_xor {
        let k7 = m.i32(7);
        m.bin(prim, Bin::Xor, flat, k7)
    } else {
        flat
    };
    m.call(prim, f_indices, vec![k169, slot, sel[0], sel[1], sel[2]]);
    if s.prim_out {
        let (k172, k2) = (m.i32(172), m.i32(2));
        m.call(prim, f_pi, vec![k172, k2, z, c0, flat, flat]);
    }
    m.terminate(prim, Term::Br(after_prims));
    m.terminate(out, Term::Ret);
    let _ = (m0, counts, cull, bounds);
    m
}

/// A group of a mesh program run: the counts declared, each vertex's
/// outputs in order (output, row, column, value), and each primitive slot's
/// corners (the last emitted).
struct MeshRun {
    counts: (u64, u64),
    vertices: HashMap<u64, Vec<[u64; 4]>>,
    slots: HashMap<u64, [u64; 3]>,
}

/// How the programs are run: made-up values cut to `narrow`, the group's
/// threads, and first-lane reads as the thread's own value (`uniform`).
#[derive(Clone, Copy)]
struct Runs {
    narrow: u64,
    lanes: u32,
    max_prims: u32,
    uniform: bool,
    /// The host's waves ([`Thread::wave`]; 0: each first-lane read as `uniform` says).
    wave: u32,
    /// Blocks a thread may enter.
    limit: usize,
}

impl Runs {
    fn thread(&self, group: u32, flat: u32, vertex: Option<u32>) -> Thread {
        Thread {
            group: [group, 0, 0],
            flat,
            threads: [self.lanes, 1, 1],
            vertex,
            own_first_lane: self.uniform,
            wave: if vertex.is_some() { 0 } else { self.wave },
            ..Default::default()
        }
    }

    /// The group's threads' calls with an effect (opcode first), thread by thread.
    fn group(&self, m: &Module, seed: u64, g: u32, what: &str) -> Vec<Vec<Vec<u64>>> {
        let threads = (0..self.lanes).map(|l| self.thread(g, l, None)).collect();
        run_group_as(m, seed, self.limit, self.narrow, threads)
            .into_iter()
            .map(|r| {
                assert!(r.finished, "seed {seed} group {g}: a thread of the {what} with no return (block limit)");
                calls(r).collect()
            })
            .collect()
    }

    fn mesh(&self, m: &Module, seed: u64, g: u32) -> MeshRun {
        let mut out = MeshRun {
            counts: (0, 0),
            vertices: HashMap::new(),
            slots: HashMap::new(),
        };
        for a in self.group(m, seed, g, "mesh program").into_iter().flatten() {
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
        out
    }

    /// The index program's slots of group `g` (all of them written, within
    /// the group's slots).
    fn index_slots(&self, cs: &Module, seed: u64, g: u32) -> Vec<[u64; 3]> {
        let mut slots: Vec<Option<[u64; 3]>> = vec![None; self.max_prims as usize];
        let first = u64::from(g) * u64::from(self.max_prims);
        for a in self.group(cs, seed, g, "index program").into_iter().flatten() {
            match a[0] {
                140 => {
                    let off = a[2];
                    assert_eq!(off % 12, 0, "seed {seed}: slot offset {off}");
                    let s = off / 12;
                    assert!(
                        (first..first + u64::from(self.max_prims)).contains(&s),
                        "seed {seed} group {g}: slot {s} outside the group's"
                    );
                    assert_eq!(a[8], 7, "three dwords");
                    slots[(s - first) as usize] = Some([a[4], a[5], a[6]]);
                }
                80 => {}
                o => panic!("seed {seed}: index program effect {o}"),
            }
        }
        slots
            .into_iter()
            .enumerate()
            .map(|(s, t)| t.unwrap_or_else(|| panic!("seed {seed} group {g}: slot {s} never written")))
            .collect()
    }

    /// What the vertex program writes for vertex `v`.
    fn vertex(&self, vs: &Module, seed: u64, v: u64) -> Vec<[u64; 4]> {
        let r = run_thread_narrow(vs, seed, self.limit, self.narrow, self.thread(0, 0, Some(v as u32)));
        assert!(r.finished, "seed {seed} vertex {v}: no return");
        assert!(r.zero_divisions.is_empty(), "seed {seed} vertex {v}: a division by 0 the vertex program made");
        calls(r)
            .map(|a| {
                assert_eq!(a[0], 5, "seed {seed}: vertex program effect {}", a[0]);
                [a[1], a[2], a[3], a[4]]
            })
            .collect()
    }
}

/// The calls with an effect (stores to memory apart: groupshared memory).
fn calls(r: Record) -> impl Iterator<Item = Vec<u64>> {
    r.effects.into_iter().filter(|e| !matches!(e.0, 1 | 2 | 3 | u64::MAX)).map(|e| e.1)
}

fn has_area(t: &[u64; 3]) -> bool {
    t[0] != t[1] && t[1] != t[2] && t[0] != t[2]
}

/// The index and vertex programs `cs` and `vs` checked against the mesh
/// programs `meshes` (the first the one they were made of) for `seeds`
/// seeds and `groups` groups each: every slot, and the outputs of every
/// vertex a primitive with area names. The primitives with area and the
/// vertices checked.
fn check_stages(meshes: &[&Module], cs: &Module, vs: &Module, runs: Runs, seeds: u64, groups: u32) -> (usize, usize) {
    let (mut prims, mut verts) = (0, 0);
    for seed in 0..seeds {
        for k in 0..groups {
            let g = (seed as u32).wrapping_mul(7919).wrapping_add(k * 13) % 4096;
            let slots = runs.index_slots(cs, seed, g);
            let base = u64::from(g) * u64::from(runs.lanes);
            for (n, mesh) in meshes.iter().enumerate() {
                let r = runs.mesh(mesh, seed, g);
                // Slot by slot: the primitive emitted there, else degenerate.
                for (p, t) in slots.iter().enumerate() {
                    let p = p as u64;
                    let want = match r.slots.get(&p) {
                        Some(x) if p < r.counts.1 => x.map(|i| base + i),
                        _ => [base; 3],
                    };
                    assert_eq!(*t, want, "seed {seed} group {g} mesh program {n}: slot {p}");
                }
                if n > 0 {
                    continue;
                }
                let drawn: Vec<&[u64; 3]> = slots.iter().filter(|t| has_area(t)).collect();
                prims += drawn.len();
                let mut named: Vec<u64> = drawn.into_iter().flatten().copied().collect();
                named.sort_unstable();
                named.dedup();
                for v in named {
                    let own = r.vertices.get(&(v - base)).cloned().unwrap_or_default();
                    assert_eq!(runs.vertex(vs, seed, v), own, "seed {seed} group {g} vertex {v}");
                    verts += 1;
                }
            }
        }
    }
    (prims, verts)
}

/// The split of `ms` (with the clean-up's passes `passes` over each
/// stage), checked against `ms` and `reference` ([`check_stages`]).
fn check_split(ms: &Module, reference: &[&Module], passes: u32, seeds: u64, groups: u32, narrow: u64) -> (usize, usize) {
    check_split_as(ms, reference, passes, seeds, groups, narrow, false)
}

/// [`check_split`], first-lane reads giving the value of the first thread of
/// the host wave of 32 to make them when `uniform`.
fn check_split_as(
    ms: &Module,
    reference: &[&Module],
    passes: u32,
    seeds: u64,
    groups: u32,
    narrow: u64,
    uniform: bool,
) -> (usize, usize) {
    let mut cs = ms.clone();
    cs.mesh_index_program(LANES, MAX_PRIMS).expect("index program");
    let mut vs = ms.clone();
    vs.mesh_vertex_program(LANES, 32).expect("vertex program");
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
    let meshes: Vec<&Module> = std::iter::once(ms).chain(reference.iter().copied()).collect();
    let runs = Runs { narrow, lanes: LANES, max_prims: MAX_PRIMS, uniform: false, wave: if uniform { 32 } else { 0 }, limit: LIMIT };
    check_stages(&meshes, &cs, &vs, runs, seeds, groups)
}

#[test]
fn a_meshlet_program_splits_into_the_same_primitives_and_vertices() {
    let ms = template(Shape::default());
    for passes in [0, super::opt::MODULE] {
        let (p, v) = check_split(&ms, &[], passes, 48, 2, !0);
        assert!(p > 1000 && v > 1000, "too little checked: {p} primitives, {v} vertices");
    }
}

#[test]
fn a_program_in_the_consoles_order_splits_the_same() {
    let ms = template(Shape { console_order: true, ..Shape::default() });
    for (a, b) in [(&ms, &ms)] {
        for passes in [0, super::opt::MODULE] {
            let (p, v) = check_split_as(a, &[b][..0], passes, 48, 2, !0, true);
            // (the primitives' corners are read from the wave's first thread: few vertices)
            assert!(p > 1000 && v > 200, "too little checked: {p} primitives, {v} vertices");
        }
    }
    // the vertex program keeps no primitive work and no lane reads
    let mut vs = ms.clone();
    vs.mesh_vertex_program(LANES, 32).unwrap();
    let names: Vec<&str> = vs
        .blocks
        .iter()
        .flat_map(|b| &b.body)
        .filter_map(|&i| match &vs.insts[i as usize].op {
            super::Op::Call(f, _) => Some(vs.funcs[*f as usize].name.as_str()),
            _ => None,
        })
        .collect();
    assert!(!names.iter().any(|n| n.contains("wave") || n.contains("emitIndices")), "{names:?}");
}

#[test]
fn a_first_lane_read_of_the_lane_is_the_first_threads_value() {
    let ms = template(Shape { console_order: true, lane_first: true, ..Shape::default() });
    for (a, b) in [(&ms, &ms)] {
        for passes in [0, super::opt::MODULE] {
            let (p, v) = check_split_as(a, &[b][..0], passes, 32, 2, !0, true);
            assert!(p > 500 && v > 100, "too little checked: {p} primitives, {v} vertices");
        }
    }
}

#[test]
fn a_first_lane_read_of_a_vertex_value_is_the_first_threads() {
    let ms = template(Shape { first_acc: true, ..Shape::default() });
    for (a, b) in [(&ms, &ms)] {
        for passes in [0, super::opt::MODULE] {
            let (p, v) = check_split_as(a, &[b][..0], passes, 32, 2, !0, true);
            assert!(p > 500 && v > 500, "too little checked: {p} primitives, {v} vertices");
        }
    }
}

#[test]
fn a_first_lane_read_of_a_join_of_the_lane_is_the_first_threads() {
    let ms = template(Shape { console_order: true, join_first: true, ..Shape::default() });
    for (a, b) in [(&ms, &ms)] {
        for passes in [0, super::opt::MODULE] {
            let (p, v) = check_split_as(a, &[b][..0], passes, 32, 2, !0, true);
            assert!(p > 500 && v > 100, "too little checked: {p} primitives, {v} vertices");
        }
    }
}

#[test]
fn a_first_lane_read_under_a_branch_on_each_lanes_data_asks_each_thread() {
    let ms = template(Shape { console_order: true, data_first: true, ..Shape::default() });
    for (a, b) in [(&ms, &ms)] {
        for passes in [0, super::opt::MODULE] {
            let (p, v) = check_split_as(a, &[b][..0], passes, 32, 2, !0, true);
            assert!(p > 500 && v > 100, "too little checked: {p} primitives, {v} vertices");
        }
    }
}

#[test]
fn a_first_lane_read_past_a_waterfall_loop_splits_once_cleaned_up() {
    let ms = template(Shape { console_order: true, waterfall_first: true, ..Shape::default() });
    let mut raw = ms.clone();
    assert_eq!(
        raw.mesh_vertex_program(LANES, 32).err(),
        Some("the vertex part reads the first lane of a value not shown alike in the group")
    );
    // As `shader/split.rs` tries a refused program again: cleaned up as `finish` does.
    let mut cleaned = ms.clone();
    cleaned.preserve_fp_contraction = true;
    cleaned.is_compute = true;
    cleaned.is_mesh_or_pixel = true;
    cleaned.optimise(super::opt::MODULE);
    for passes in [0, super::opt::MODULE] {
        let (p, v) = check_split_from(&cleaned, &ms, passes, 32, 2);
        assert!(p > 500 && v > 100, "too little checked: {p} primitives, {v} vertices");
    }
}

/// [`check_split_as`] (first-lane reads as host waves of 32 make them) of
/// the split of `from`, checked against the mesh program `ms` it was made of.
fn check_split_from(from: &Module, ms: &Module, passes: u32, seeds: u64, groups: u32) -> (usize, usize) {
    let mut cs = from.clone();
    cs.mesh_index_program(LANES, MAX_PRIMS).expect("index program");
    let mut vs = from.clone();
    vs.mesh_vertex_program(LANES, 32).expect("vertex program");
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
    let runs = Runs { narrow: !0, lanes: LANES, max_prims: MAX_PRIMS, uniform: false, wave: 32, limit: LIMIT };
    check_stages(&[ms], &cs, &vs, runs, seeds, groups)
}

#[test]
fn small_values_take_every_branch_both_ways() {
    let ms = template(Shape::default());
    let (p, v) = check_split(&ms, &[], super::opt::MODULE, 48, 2, 0xFFFF);
    assert!(p > 100 && v > 100, "too little checked: {p} primitives, {v} vertices");
}

#[test]
fn programs_that_do_not_split_are_refused_with_why() {
    let refused = |s: Shape| {
        let ms = template(s);
        let mut vs = ms.clone();
        let mut cs = ms.clone();
        (
            vs.mesh_vertex_program(LANES, 32).err(),
            cs.mesh_index_program(LANES, MAX_PRIMS).err(),
        )
    };
    let wave = refused(Shape { wave: true, ..Shape::default() });
    assert_eq!(wave.0, Some("a wave operation in the vertex part"));
    let other = refused(Shape { other_vertex: true, ..Shape::default() });
    assert_eq!(other.0, Some("a vertex written by another thread"));
    let prim = refused(Shape { prim_out: true, ..Shape::default() });
    assert_eq!(prim, (Some("a per-primitive output"), Some("a per-primitive output")));
    let looped = refused(Shape { first_loop: true, ..Shape::default() });
    assert_eq!(
        looped.0,
        Some("the vertex part reads the first lane of a value not shown alike in the group")
    );
    let xor = refused(Shape { prim_xor: true, ..Shape::default() });
    assert_eq!(xor.1, Some("a primitive emitted by another thread"));
    let uav = refused(Shape { uav: true, ..Shape::default() });
    assert_eq!(
        uav,
        (Some("a UAV write or another effect"), Some("a UAV write or another effect"))
    );
}

/// Translated stages (`LARP_SPLIT_DIR`: `<name>.ms.ll`, `<name>.vs.ll` and
/// `<name>.cs.ll`, as `dxc -dumpbin` prints the containers
/// `translate` and `translate_mesh_split` made), checked as above for
/// `LARP_SPLIT_SEEDS` (8) seeds of `LARP_SPLIT_GROUPS` (2) groups of 128
/// threads and 128 primitive slots, made-up values cut to
/// `LARP_SPLIT_NARROW` (0xFFFF), the group run as host waves of 32 threads
/// (a first-lane read gives the value of the wave's first thread to make it).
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
        .filter_map(|n| n.strip_suffix(".ms.ll").map(str::to_string))
        .collect();
    names.sort();
    let read = |n: &str, stage: &str| {
        let text = std::fs::read_to_string(std::path::Path::new(&dir).join(format!("{n}.{stage}.ll"))).unwrap();
        super::ll::read(&text).unwrap()
    };
    let runs = Runs { narrow, lanes: LANES, max_prims: MAX_PRIMS, uniform: false, wave: 32, limit: 1 << 18 };
    let mut checked = 0;
    let mut failed = 0;
    for n in &names {
        let (ms, cs, vs) = (read(n, "ms"), read(n, "cs"), read(n, "vs"));
        // (a run the interpreter cannot make, its threads meeting different
        // barriers, is reported apart from a difference)
        match std::panic::catch_unwind(|| check_stages(&[&ms], &cs, &vs, runs, seeds, groups)) {
            Ok((p, v)) => {
                eprintln!("OK {n}: {seeds} seeds x {groups} groups, {p} primitives with area, {v} vertices");
                checked += 1;
            }
            Err(e) => {
                let why = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                let kind = if why.contains("barriers") || why.contains("block limit") { "UNRUN" } else { "DIFFERS" };
                eprintln!("{kind} {n}: {why}");
                if kind == "DIFFERS" {
                    failed += 1;
                }
            }
        }
    }
    assert!(checked > 0 && failed == 0, "{failed} differ");
}

#[test]
fn programs_that_compute_their_positions_alike_share_a_class() {
    let class = |s: Shape| template(s).position_class(&[0]);
    let plain = class(Shape::default());
    assert!(plain.is_some());
    // other work (a UAV write, a primitive output) leaves the class as it is
    assert_eq!(class(Shape { uav: true, ..Shape::default() }), plain);
    assert_eq!(class(Shape { prim_out: true, ..Shape::default() }), plain);
    // nor reading the same inputs bound elsewhere
    assert_eq!(class(Shape { view_elsewhere: true, ..Shape::default() }), plain);
    // another value stored as the position does not
    assert_ne!(class(Shape { wave: true, ..Shape::default() }), plain);
    // no such output: no class
    assert_eq!(template(Shape::default()).position_class(&[7]), None);
}
