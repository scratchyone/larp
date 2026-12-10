//! [`MESH_COUNTS`](super::opt::MESH_COUNTS): a mesh program declares the
//! counts it asks for, every thread's writes below them are the same, and a
//! request that depends on the thread leaves the program as it was.

use super::interp::{check_dominance, run_narrow};
use super::opt::MeshCounts;
use super::{Attr, Bin, Module, Term, pred};

struct Mesh {
    m: Module,
    plan: MeshCounts,
}

/// A mesh program shaped as the lowering makes one: the maxima and a culled
/// primitive per thread in the entry block, vertex work under a branch on the
/// thread, the request sent from thread 0 alone, then the thread's vertex and
/// primitive written. `by_thread`: the request depends on the thread.
fn mesh(by_thread: bool) -> Mesh {
    let mut m = Module::default();
    let i32t = m.int(32);
    let i8t = m.int(8);
    let void = m.void();
    let main_t = m.func_ty(void, vec![]);
    m.ptr(main_t);
    m.function("main", main_t, None, true);
    let t = m.func_ty(i32t, vec![i32t]);
    let f_tid = m.function(
        "dx.op.flattenedThreadIdInGroup.i32",
        t,
        Some(Attr::ReadNone),
        false,
    );
    let t = m.func_ty(i32t, vec![i32t, i32t]);
    let f_gid = m.function("dx.op.groupId.i32", t, Some(Attr::ReadNone), false);
    let f_wave = m.function(
        "dx.op.waveReadLaneFirst.i32",
        t,
        Some(Attr::NoUnwind),
        false,
    );
    let t = m.func_ty(void, vec![i32t, i32t, i32t]);
    let f_counts = m.function("dx.op.setMeshOutputCounts", t, Some(Attr::NoUnwind), false);
    let t = m.func_ty(void, vec![i32t, i32t, i32t, i32t, i32t]);
    let f_indices = m.function("dx.op.emitIndices", t, Some(Attr::NoUnwind), false);
    let t = m.func_ty(void, vec![i32t, i32t, i32t, i8t, i32t, i32t]);
    let f_vertex = m.function(
        "dx.op.storeVertexOutput.i32",
        t,
        Some(Attr::NoUnwind),
        false,
    );
    let i1 = m.int(1);
    let i8p = m.ptr(i8t);
    let handle = m.named_struct("dx.types.Handle", vec![i8p]);
    let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
    let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
    let ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
    let t = m.func_ty(handle, vec![i32t, bind_t, i32t, i1]);
    let f_bind = m.function(
        "dx.op.createHandleFromBinding",
        t,
        Some(Attr::ReadNone),
        false,
    );
    let t = m.func_ty(handle, vec![i32t, handle, props_t]);
    let f_ann = m.function("dx.op.annotateHandle", t, Some(Attr::ReadNone), false);
    let t = m.func_ty(ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
    let f_raw = m.function("dx.op.rawBufferLoad.i32", t, Some(Attr::ReadOnly), false);

    let k = |m: &mut Module, x: u32| m.i32(x);
    let e = m.new_block();
    let (odd, even, picked) = (m.new_block(), m.new_block(), m.new_block());
    let (work, join, first, sent, out) = (
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
        m.new_block(),
    );
    // A view the draw only reads: what each run (seed) reads from it stands
    // for a different thread and group.
    let f = [m.i32(3), m.i32(3), m.i32(0), m.i8(0)];
    let bind = m.aggregate(bind_t, &f);
    let (k217, k3v, no) = (k(&mut m, 217), k(&mut m, 3), m.bool(false));
    let made = m.call(e, f_bind, vec![k217, bind, k3v, no]);
    let p = [m.i32(11), m.i32(0)];
    let props = m.aggregate(props_t, &p);
    let k216 = k(&mut m, 216);
    let view = m.call(e, f_ann, vec![k216, made, props]);
    let read = |m: &mut Module, at: u32| {
        let (k139, a, u, mask, align) = (m.i32(139), m.i32(at), m.undef(i32t), m.i8(1), m.i32(4));
        let r = m.call(e, f_raw, vec![k139, view, a, u, mask, align]);
        let x = m.extract(e, r, 0);
        let k127 = m.i32(127);
        m.bin(e, Bin::And, x, k127)
    };
    let k96 = k(&mut m, 96);
    let lane = m.call(e, f_tid, vec![k96]);
    let lane_seed = read(&mut m, 0);
    let k127 = k(&mut m, 127);
    let lane = m.bin(e, Bin::And, lane, k127);
    let tid = m.bin(e, Bin::Xor, lane, lane_seed);
    let (k168, k128) = (k(&mut m, 168), k(&mut m, 128));
    let counts = m.call(e, f_counts, vec![k168, k128, k128]);
    let (k169, z) = (k(&mut m, 169), k(&mut m, 0));
    let cull = m.call(e, f_indices, vec![k169, tid, z, z, z]);
    let k94 = k(&mut m, 94);
    let group = m.call(e, f_gid, vec![k94, z]);
    let group_seed = read(&mut m, 4);
    let group = m.bin(e, Bin::And, group, k127);
    let gid = m.bin(e, Bin::Xor, group, group_seed);
    // A branch every thread takes the same way, and a phi of it.
    let one = k(&mut m, 1);
    let low = m.bin(e, Bin::And, gid, one);
    let is_odd = m.cmp(e, pred::NE, low, z);
    m.terminate(e, Term::CondBr(is_odd, odd, even));
    let k3 = k(&mut m, 3);
    let a = m.bin(odd, Bin::LShr, gid, k3);
    m.terminate(odd, Term::Br(picked));
    let k5 = k(&mut m, 5);
    let b = m.bin(even, Bin::Mul, gid, k5);
    m.terminate(even, Term::Br(picked));
    let phi = m.phi(picked, i32t);
    m.set_phi(phi, vec![(a, odd), (b, even)]);
    let src = if by_thread {
        m.bin(picked, Bin::Add, phi, tid)
    } else {
        phi
    };
    let k64 = k(&mut m, 64);
    let lanes = m.cmp(picked, pred::IULT, tid, k64);
    m.terminate(picked, Term::CondBr(lanes, work, join));
    // Vertex work only some threads do.
    let k7 = k(&mut m, 7);
    let w = m.bin(work, Bin::Mul, tid, k7);
    m.terminate(work, Term::Br(join));
    let wv = m.phi(join, i32t);
    m.set_phi(wv, vec![(w, work), (z, picked)]);
    // The request, of a value every thread holds alike, read from the first lane.
    let kv = k(&mut m, 0x7F);
    let kp = k(&mut m, 0xFF);
    let verts = m.bin(join, Bin::And, src, kv);
    let shifted = m.bin(join, Bin::LShr, src, k3);
    let prims = m.bin(join, Bin::And, shifted, kp);
    let k118 = k(&mut m, 118);
    let verts = m.call(join, f_wave, vec![k118, verts]);
    let prims = m.call(join, f_wave, vec![k118, prims]);
    let is_first = m.cmp(join, pred::EQ, tid, z);
    m.terminate(join, Term::CondBr(is_first, first, out));
    let k12 = k(&mut m, 12);
    let hi = m.bin(first, Bin::Shl, prims, k12);
    let m0 = m.bin(first, Bin::Or, hi, verts);
    m.terminate(first, Term::Br(sent));
    // What thread 0 asked for (before the first-lane reads, which the
    // interpreter makes up), written where the test sees it (output 9).
    let (k171, k8z, k9) = (k(&mut m, 171), m.i8(0), k(&mut m, 9));
    m.call(sent, f_vertex, vec![k171, k9, z, k8z, src, tid]);
    m.terminate(sent, Term::Br(out));
    // The thread's vertex and primitive, with a vertex past the lanes culled.
    for row in 0..3 {
        let r = k(&mut m, row);
        m.call(out, f_vertex, vec![k171, r, z, k8z, wv, tid]);
    }
    let corner = m.bin(out, Bin::Add, tid, one);
    let past = m.cmp(out, pred::IUGE, corner, k128);
    let c = m.select(out, past, z, corner);
    m.call(out, f_indices, vec![k169, tid, tid, c, tid]);
    m.terminate(out, Term::Ret);
    let plan = MeshCounts {
        requests: vec![Some(m0)],
        prologue: Some((counts, cull, tid)),
        vertex_bounds: vec![past],
    };
    Mesh { m, plan }
}

/// Each effect a thread had (its arguments, opcode first), from a run with
/// made-up values (the thread and the group below 128).
fn effects(m: &Module, seed: u64) -> Vec<Vec<u64>> {
    let r = run_narrow(m, seed, 64, 0xFFFF);
    assert!(r.finished, "seed {seed}: no return");
    // (the last is the final memory, none here)
    r.effects
        .into_iter()
        .filter(|e| e.0 != u64::MAX)
        .map(|(_, a)| a)
        .collect()
}

#[test]
fn declares_the_counts_asked_for_and_writes_what_lies_below_them() {
    let before = mesh(false).m;
    let Mesh { m: mut after, plan } = mesh(false);
    assert!(after.exact_mesh_counts(&plan, 128, 128));
    check_dominance(&after).expect("dominance");
    let _ = after.write();
    // requests seen, writes skipped past the counts, primitives culled by the vertex count
    let mut checked = [0usize; 3];
    for seed in 0..2000 {
        let (b, a) = (effects(&before, seed), effects(&after, seed));
        assert_eq!(b[0], vec![168, 128, 128]);
        let tid = b[1][1];
        // The counts come first, and are those thread 0 asks for: the request is
        // the same in every thread.
        let counts = a.iter().position(|x| x[0] == 168).expect("counts declared");
        assert!(
            a[..counts].iter().all(|x| x[0] != 169 && x[0] != 171),
            "seed {seed}: a write before the counts"
        );
        let (v, p) = (a[counts][1], a[counts][2]);
        assert!(
            (1..=128).contains(&v) && p <= 128,
            "seed {seed}: counts {v} {p}"
        );
        if let Some(req) = b.iter().find(|x| x[0] == 171 && x[1] == 9) {
            let src = req[4];
            assert_eq!(v, (src & 0x7F).clamp(1, 128), "seed {seed}");
            assert_eq!(p, ((src >> 3) & 0xFF).min(128), "seed {seed}");
            checked[0] += 1;
        }
        // The same writes in the same order, each below its count; a primitive
        // naming a vertex past the vertices declared is culled.
        let mut want = Vec::new();
        for x in &b[1..] {
            let below = match x[0] {
                169 => x[1] < p,
                171 => x[5] < v,
                _ => true,
            };
            if !below {
                checked[1] += 1;
                continue;
            }
            let mut x = x.clone();
            if x[0] == 169 && x[3] >= v {
                x[3] = 0;
                checked[2] += 1;
            }
            want.push(x);
        }
        let got: Vec<Vec<u64>> = a.iter().filter(|x| x[0] != 168).cloned().collect();
        assert_eq!(got, want, "seed {seed} (thread {tid}, counts {v} {p})");
    }
    assert!(
        checked.iter().all(|&n| n > 0),
        "paths not covered: {checked:?}"
    );
}

#[test]
fn a_request_that_depends_on_the_thread_keeps_the_maxima() {
    let before = mesh(true).m;
    let Mesh { m: mut after, plan } = mesh(true);
    assert!(!after.exact_mesh_counts(&plan, 128, 128));
    assert_eq!(after.write(), before.write());
}
