//! [`MESH_COUNTS`](super::opt::MESH_COUNTS): a mesh program declares the
//! counts it asks for, every thread's writes below them are the same; a
//! request that depends on the thread is read where the thread that sends it
//! left it, by every thread of the group; one sent after the outputs leaves
//! the program as it was.

use super::interp::{Record, check_dominance, run_group, run_narrow};
use super::opt::{MeshCounts, Request};
use super::{Attr, Bin, Module, Term, V, pred};

struct Mesh {
    m: Module,
    plan: MeshCounts,
    /// The block of the outputs.
    out: usize,
    /// The thread's index in the group.
    tid: V,
}

/// A mesh program shaped as the lowering makes one: the maxima and a culled
/// primitive per thread in the entry block, vertex work under a branch on the
/// thread, the request sent from thread 0 alone, then the thread's vertex and
/// primitive written. `by_thread`: the request depends on the thread (made of
/// a first-lane read, as the console makes it in one wave), and thread 0
/// writes the request it sent (output 10) after every thread meets.
/// `sender_writes`: thread 0 also culls its primitive right after it sends
/// (as the console does for counts out of range), before any thread meets.
fn mesh(by_thread: bool, sender_writes: bool) -> Mesh {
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
    let k118 = k(&mut m, 118);
    let (verts, prims) = if by_thread {
        // the wave's first lane's value, cut to the counts
        let wv = m.call(join, f_wave, vec![k118, src]);
        let verts = m.bin(join, Bin::And, wv, kv);
        let shifted = m.bin(join, Bin::LShr, wv, k3);
        (verts, m.bin(join, Bin::And, shifted, kp))
    } else {
        let verts = m.bin(join, Bin::And, src, kv);
        let shifted = m.bin(join, Bin::LShr, src, k3);
        let prims = m.bin(join, Bin::And, shifted, kp);
        let verts = m.call(join, f_wave, vec![k118, verts]);
        (verts, m.call(join, f_wave, vec![k118, prims]))
    };
    let is_first = m.cmp(join, pred::EQ, tid, z);
    // (by thread: every thread meets after the request is sent, then thread 0 writes it)
    let mid = by_thread.then(|| m.new_block());
    m.terminate(join, Term::CondBr(is_first, first, mid.unwrap_or(out)));
    let k12 = k(&mut m, 12);
    let hi = m.bin(first, Bin::Shl, prims, k12);
    let m0 = m.bin(first, Bin::Or, hi, verts);
    if sender_writes {
        m.call(first, f_indices, vec![k169, tid, z, z, z]);
    }
    m.terminate(first, Term::Br(mid.unwrap_or(sent)));
    // What thread 0 asked for (before the first-lane reads, which the
    // interpreter makes up), written where the test sees it (output 9).
    let (k171, k8z, k9) = (k(&mut m, 171), m.i8(0), k(&mut m, 9));
    m.call(sent, f_vertex, vec![k171, k9, z, k8z, src, tid]);
    if let Some(mid) = mid {
        let req = m.phi(mid, i32t);
        m.set_phi(req, vec![(m0, first), (z, join)]);
        m.terminate(mid, Term::CondBr(is_first, sent, out));
        let k10 = k(&mut m, 10);
        m.call(sent, f_vertex, vec![k171, k10, z, k8z, req, tid]);
    }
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
        requests: vec![Request {
            m0: Some(m0),
            block: first,
            after: Some(m0_at(m0)),
        }],
        prologue: Some((counts, cull, tid)),
        vertex_bounds: vec![past],
        abort: None,
    };
    Mesh { m, plan, out, tid }
}

fn m0_at(v: V) -> u32 {
    let V::Inst(i) = v else { unreachable!() };
    i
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
    let before = mesh(false, false).m;
    let Mesh {
        m: mut after, plan, ..
    } = mesh(false, false);
    assert!(after.exact_mesh_counts(&plan, 128, 128).is_some());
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

/// Each thread's effects (opcode first) in a group of 128, from a run with
/// made-up values (the group below 128); the barriers and the stores of
/// groupshared memory apart.
fn group_effects(m: &Module, seed: u64) -> Vec<Vec<Vec<u64>>> {
    let r: Vec<Record> = run_group(m, seed, 128, 64, 0xFFFF);
    r.into_iter()
        .enumerate()
        .map(|(t, r)| {
            assert!(r.finished, "seed {seed} thread {t}: no return");
            r.effects
                .into_iter()
                .filter(|e| e.0 != u64::MAX && e.0 != 1)
                .map(|(_, a)| a)
                .filter(|a| a[0] != 80)
                .collect()
        })
        .collect()
}

#[test]
fn every_thread_declares_the_counts_the_sending_thread_asks_for() {
    group_declares_the_request_sent(false);
}

#[test]
fn a_sender_that_writes_before_the_threads_meet_stores_its_request_from_its_branch() {
    group_declares_the_request_sent(true);
}

fn group_declares_the_request_sent(sender_writes: bool) {
    let before = mesh(true, sender_writes).m;
    let Mesh {
        m: mut after, plan, ..
    } = mesh(true, sender_writes);
    let blocks = after.blocks.len();
    assert!(after.exact_mesh_counts(&plan, 128, 128).is_some());
    // stored where it is sent, or (the sender writing before the threads
    // meet) in a block of its own on the branch it is sent from
    let stored: Vec<usize> = (0..after.blocks.len())
        .filter(|&b| {
            after.blocks[b]
                .body
                .iter()
                .any(|&i| matches!(after.insts[i as usize].op, super::Op::Store(..)))
        })
        .collect();
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0] >= blocks, sender_writes);
    check_dominance(&after).expect("dominance");
    let _ = after.write();
    // the one barrier, groupshared memory alone
    let barriers: Vec<_> = after
        .blocks
        .iter()
        .flat_map(|b| &b.body)
        .filter_map(|&i| match &after.insts[i as usize].op {
            super::Op::Call(f, a) if after.funcs[*f as usize].name == "dx.op.barrier" => Some(a[1]),
            _ => None,
        })
        .collect();
    assert_eq!(barriers, vec![after.i32(9)]);
    // counts below the maxima seen, writes skipped past them, primitives culled by the vertex count
    let mut checked = [0usize; 3];
    for seed in 0..2000 {
        let (b, a) = (group_effects(&before, seed), group_effects(&after, seed));
        // thread 0 alone sends its request, and writes it
        let sent: Vec<u64> = b
            .iter()
            .flatten()
            .filter(|x| x[0] == 171 && x[1] == 10)
            .map(|x| x[4])
            .collect();
        let [m0] = sent[..] else {
            panic!("seed {seed}: {} requests", sent.len())
        };
        let want_v = (m0 & 0x3FF).clamp(1, 128);
        let want_p = ((m0 >> 12) & 0x3FF).min(128);
        if want_v < 128 || want_p < 128 {
            checked[0] += 1;
        }
        for (t, (b, a)) in b.iter().zip(&a).enumerate() {
            assert_eq!(b[0], vec![168, 128, 128]);
            // the counts come first, and are those thread 0 sent, in every thread
            let counts = a.iter().position(|x| x[0] == 168).expect("counts declared");
            assert!(
                a[..counts].iter().all(|x| x[0] != 169 && x[0] != 171),
                "seed {seed} thread {t}: a write before the counts"
            );
            let (v, p) = (a[counts][1], a[counts][2]);
            assert_eq!((v, p), (want_v, want_p), "seed {seed} thread {t}");
            // the same writes in the same order, each below its count; a
            // primitive naming a vertex past the vertices declared is culled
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
            assert_eq!(got, want, "seed {seed} thread {t} (counts {v} {p})");
        }
    }
    assert!(
        checked.iter().all(|&n| n > 0),
        "paths not covered: {checked:?}"
    );
}

#[test]
fn a_request_sent_after_the_outputs_keeps_the_maxima() {
    // the request made and sent after the program's writes
    let late = |mesh: &mut Mesh| {
        let k = mesh.m.i32(0x40_040);
        let m0 = mesh.m.bin(mesh.out, Bin::Or, mesh.tid, k);
        mesh.plan.requests = vec![Request {
            m0: Some(m0),
            block: mesh.out,
            after: Some(m0_at(m0)),
        }];
    };
    let mut before = mesh(true, false);
    late(&mut before);
    let mut after = mesh(true, false);
    late(&mut after);
    assert!(after.m.exact_mesh_counts(&after.plan, 128, 128).is_none());
    assert_eq!(after.m.write(), before.m.write());
}

/// Translations of the same mesh programs without `MESH_COUNTS`
/// (`LARP_MC_OFF`, `dxc -dumpbin` text, `<name>.ll`) and with it
/// (`LARP_MC_ON`), each run as a group of `LARP_MC_THREADS` (128) threads
/// for `LARP_MC_SEEDS` (16) seeds, made-up values cut to the bits of
/// `LARP_MC_NARROW` (all): every thread meets the same barriers,
/// declares the same counts, and writes what it wrote without them that
/// lies below them, in the same order.
#[test]
#[ignore]
fn translations_declare_one_request_and_write_the_same() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
    let num = |k: &str, d: u64| {
        std::env::var(k)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let (off, on) = (var("LARP_MC_OFF"), var("LARP_MC_ON"));
    let (seeds, threads) = (num("LARP_MC_SEEDS", 16), num("LARP_MC_THREADS", 128) as u32);
    let narrow = num("LARP_MC_NARROW", !0);
    let mut names: Vec<_> = std::fs::read_dir(&on)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.ends_with(".ll"))
        .collect();
    names.sort();
    let read = |d: &str, n: &str| {
        let text = std::fs::read_to_string(std::path::Path::new(d).join(n)).unwrap();
        super::ll::read(&text).unwrap()
    };
    let effects = |r: Record| -> Vec<Vec<u64>> {
        r.effects
            .into_iter()
            .filter(|e| e.0 != u64::MAX && e.0 != 1)
            .map(|(_, a)| a)
            .filter(|a| a[0] != 80)
            .collect()
    };
    let mut checked = 0;
    for n in &names {
        let (b, a) = (read(&off, n), read(&on, n));
        let (mut dropped, mut below) = (0usize, 0usize);
        for seed in 0..seeds {
            let rb = run_group(&b, seed, threads, 1 << 20, narrow);
            let ra = run_group(&a, seed, threads, 1 << 20, narrow);
            let mut counts = None;
            for (t, (rb, ra)) in rb.into_iter().zip(ra).enumerate() {
                assert!(
                    rb.finished && ra.finished,
                    "{n} seed {seed} thread {t}: no return"
                );
                let (eb, ea) = (effects(rb), effects(ra));
                let at = ea.iter().position(|x| x[0] == 168).expect("counts");
                assert!(
                    ea[..at]
                        .iter()
                        .all(|x| x[0] != 169 && !(171..=172).contains(&x[0])),
                    "{n} seed {seed} thread {t}: a write before the counts"
                );
                let (v, p) = (ea[at][1], ea[at][2]);
                assert_eq!(
                    *counts.get_or_insert((v, p)),
                    (v, p),
                    "{n} seed {seed} thread {t}"
                );
                assert_eq!(eb[0][0], 168, "{n}: counts first without MESH_COUNTS");
                let mut want = Vec::new();
                for x in &eb[1..] {
                    let keep = match x[0] {
                        169 => x[1] < p,
                        171 => x[5] < v,
                        172 => x[5] < p,
                        _ => true,
                    };
                    if !keep {
                        dropped += 1;
                        continue;
                    }
                    let mut x = x.clone();
                    if x[0] == 169 && x[2..5].iter().any(|&i| i >= v) {
                        x[2..5].fill(0);
                    }
                    below += 1;
                    want.push(x);
                }
                let got: Vec<Vec<u64>> = ea.into_iter().filter(|x| x[0] != 168).collect();
                assert_eq!(got, want, "{n} seed {seed} thread {t} (counts {v} {p})");
            }
        }
        eprintln!(
            "OK {n}: {seeds} seeds x {threads} threads, {below} writes kept, \
             {dropped} past the counts"
        );
        checked += 1;
    }
    assert!(checked > 0);
}
