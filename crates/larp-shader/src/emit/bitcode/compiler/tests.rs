use super::analysis::{
    AnalysisCache, Cfg, DefUse, DomTree, LoopInfo, PostDomTree, Preserved, User,
};
use super::differential::{Options, verify_pass, verify_pass_on_shader, verify_pass_with};
use super::manager::{OPT_IN, PassManager, Run, STANDARD, Step};
use super::registry::{self, FREE_BIT, PASSES, REGISTERED};
use super::verify::verify_module;
use crate::emit::bitcode::opt::{self, ALL, CS_HOT, DEAD, MODULE, WAVE_BARRIERS};
use crate::emit::bitcode::{Attr, Bin, Module, Term, V, pred};

/// A module with `main`, a buffer read, a buffer write, a thread id, a
/// constant-buffer read, a barrier and 64 dwords of LDS; block 0 is the
/// entry.
struct Kit {
    m: Module,
    reads: V,
    writes: V,
    thread: V,
    cbuf: V,
    barrier: V,
    lds: V,
}

fn kit() -> Kit {
    let mut m = Module::default();
    let i32t = m.int(32);
    let void = m.void();
    let f2 = m.func_ty(i32t, vec![i32t, i32t]);
    m.ptr(f2);
    let fv = m.func_ty(void, vec![i32t, i32t]);
    m.ptr(fv);
    let main_ty = m.func_ty(void, vec![]);
    m.ptr(main_ty);
    m.function("main", main_ty, None, true);
    let reads = m.function("dx.op.bufferLoad.i32", f2, Some(Attr::ReadOnly), false);
    let writes = m.function("dx.op.bufferStore.i32", f2, Some(Attr::NoUnwind), false);
    let thread = m.function("dx.op.threadId.i32", f2, Some(Attr::ReadNone), false);
    let cbuf = m.function(
        "dx.op.cbufferLoadLegacy.i32",
        f2,
        Some(Attr::ReadOnly),
        false,
    );
    let barrier = m.function("dx.op.barrier", fv, Some(Attr::NoDuplicate), false);
    let arr = m.array(64, i32t);
    let lds = m.global("lds", arr, 3);
    m.new_block();
    Kit {
        m,
        reads,
        writes,
        thread,
        cbuf,
        barrier,
        lds,
    }
}

/// entry -> (then | other) -> join -> ret, branching on a buffer read.
fn diamond(k: &mut Kit) -> (usize, usize, usize) {
    let (one, two) = (k.m.i32(1), k.m.i32(2));
    let x = k.m.call(0, k.reads, vec![one, one]);
    let c = k.m.cmp(0, pred::IULT, x, two);
    let (t, f, j) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
    k.m.terminate(0, Term::CondBr(c, t, f));
    k.m.terminate(t, Term::Br(j));
    k.m.terminate(f, Term::Br(j));
    k.m.terminate(j, Term::Ret);
    (t, f, j)
}

// ---- the registry ----

#[test]
fn every_switch_has_one_bit_and_one_name() {
    let mut seen = 0u32;
    for p in PASSES {
        assert_eq!(p.bit.count_ones(), 1, "{}", p.name);
        assert_eq!(seen & p.bit, 0, "{} shares a bit", p.name);
        seen |= p.bit;
        assert_eq!(registry::find(p.name).map(|q| q.bit), Some(p.bit));
    }
    assert_eq!(seen, ALL);
    assert_eq!(REGISTERED, ALL);
    // The bits as `LARP_SHADER_OPT` has always numbered them.
    assert_eq!(registry::find("cs-hot").unwrap().bit, 1 << 21);
    assert_eq!(registry::find("mesh-pso-opt").unwrap().bit, 1 << 22);
    assert_eq!(registry::find("ms-ps-uniform").unwrap().bit, 1 << 24);
    assert_eq!(FREE_BIT, 1 << 25);
    assert_eq!(registry::names(DEAD | CS_HOT), ["dead", "cs-hot"]);
}

#[test]
fn larp_shader_passes_edits_the_set_by_name() {
    let apply = |mask, spec| registry::apply(mask, spec);
    assert_eq!(apply(ALL, ""), (ALL, vec![]));
    assert_eq!(apply(ALL, "-hoist,-cfg").0, ALL & !opt::HOIST & !opt::CFG);
    assert_eq!(
        apply(ALL, " -hoist  -cfg ").0,
        ALL & !opt::HOIST & !opt::CFG
    );
    assert_eq!(apply(ALL, "none,+dead,fold").0, DEAD | opt::FOLD);
    assert_eq!(apply(0, "module").0, MODULE);
    assert_eq!(apply(ALL, "-module").0, ALL & !MODULE);
    assert_eq!(apply(ALL, "-all,+cs-hot").0, CS_HOT);
    // Later words win.
    assert_eq!(apply(0, "+dead,-dead").0, 0);
    let (mask, unknown) = apply(DEAD, "+bogus,-also-bogus,+fold");
    assert_eq!(mask, DEAD | opt::FOLD);
    assert_eq!(unknown, ["+bogus", "-also-bogus"]);
}

#[test]
fn the_pipeline_steps_answer_to_registered_switches() {
    fn check(steps: &[Step]) {
        for step in steps {
            assert_eq!(step.switches & !MODULE, 0, "{}", step.name);
            assert_ne!(step.switches, 0, "{}", step.name);
            match step.run {
                Run::Pass(_) => {}
                Run::Steps(body) | Run::Fixpoint { body, .. } => check(body),
            }
        }
    }
    check(STANDARD);
}

#[test]
fn the_opt_in_steps_answer_to_no_bit_and_are_off_by_default() {
    for step in OPT_IN {
        assert_eq!(step.switches, 0, "{}", step.name);
    }
    assert!(crate::SWITCHES.contains(&"LARP_OPT_MIDIR_PRESSURE"));
    if std::env::var_os("LARP_OPT_MIDIR_PRESSURE").is_none() {
        let mut k = kit();
        barriers(&mut k);
        let mut m = k.m.clone();
        m.is_compute = true;
        let report = PassManager::new(ALL & MODULE).run(&mut m);
        assert!(report.ran.iter().all(|r| r.0 != "midir-pressure"), "{:?}", report.ran);
    }
}

// ---- the analyses ----

#[test]
fn dominators_post_dominators_and_preds_of_a_diamond() {
    let mut k = kit();
    let (t, f, j) = diamond(&mut k);
    let dom = DomTree::compute(&k.m);
    assert_eq!(dom.idom, vec![0, 0, 0, 0]);
    assert!(dom.dominates(0, j) && !dom.dominates(t, j) && !dom.dominates(f, j));
    let cfg = Cfg::compute(&k.m);
    assert_eq!(cfg.preds[j], vec![t, f]);
    assert_eq!(cfg.edges_in(), vec![1, 1, 1, 2]);
    let pdom = PostDomTree::compute(&k.m, &cfg);
    assert_eq!(pdom.ipdom, vec![j, j, j, PostDomTree::EXIT]);
    assert!(pdom.post_dominates(j, 0) && !pdom.post_dominates(t, 0));
}

/// entry -> outer header -> inner header <-> inner body; inner header ->
/// outer latch -> outer header | exit.
fn nested_loops(k: &mut Kit) -> [usize; 5] {
    let one = k.m.i32(1);
    let x = k.m.call(0, k.reads, vec![one, one]);
    let blocks = [
        k.m.new_block(),
        k.m.new_block(),
        k.m.new_block(),
        k.m.new_block(),
        k.m.new_block(),
    ];
    let [oh, ih, ib, ol, exit] = blocks;
    k.m.terminate(0, Term::Br(oh));
    k.m.terminate(oh, Term::Br(ih));
    let c1 = k.m.cmp(ih, pred::IULT, x, one);
    k.m.terminate(ih, Term::CondBr(c1, ib, ol));
    k.m.terminate(ib, Term::Br(ih));
    let c2 = k.m.cmp(ol, pred::EQ, x, one);
    k.m.terminate(ol, Term::CondBr(c2, oh, exit));
    k.m.terminate(exit, Term::Ret);
    blocks
}

#[test]
fn natural_loops_nest() {
    let mut k = kit();
    let [oh, ih, ib, ol, exit] = nested_loops(&mut k);
    let cfg = Cfg::compute(&k.m);
    let dom = DomTree::compute(&k.m);
    let li = LoopInfo::compute(&k.m, &cfg, &dom);
    assert_eq!(li.loops.len(), 2);
    let outer = &li.loops[0];
    assert_eq!((outer.header, outer.depth, outer.parent), (oh, 1, None));
    assert_eq!(outer.blocks, vec![oh, ih, ib, ol]);
    assert_eq!(outer.latches, vec![ol]);
    assert_eq!(outer.exits, vec![(ol, exit)]);
    let inner = &li.loops[1];
    assert_eq!((inner.header, inner.depth, inner.parent), (ih, 2, Some(0)));
    assert_eq!(inner.blocks, vec![ih, ib]);
    assert_eq!(inner.exits, vec![(ih, ol)]);
    assert_eq!(
        [0, oh, ih, ib, ol, exit].map(|b| li.depth(b)),
        [0, 1, 2, 2, 1, 0]
    );
}

#[test]
fn loops_nest_whatever_the_block_numbers() {
    // The outer header is numbered after the inner loop's blocks.
    let mut k = kit();
    let one = k.m.i32(1);
    let x = k.m.call(0, k.reads, vec![one, one]);
    let [ih, ib, oh, ol, exit] = [0; 5].map(|_| k.m.new_block());
    k.m.terminate(0, Term::Br(oh));
    k.m.terminate(oh, Term::Br(ih));
    let c1 = k.m.cmp(ih, pred::IULT, x, one);
    k.m.terminate(ih, Term::CondBr(c1, ib, ol));
    k.m.terminate(ib, Term::Br(ih));
    let c2 = k.m.cmp(ol, pred::EQ, x, one);
    k.m.terminate(ol, Term::CondBr(c2, oh, exit));
    k.m.terminate(exit, Term::Ret);
    let mut cache = AnalysisCache::default();
    let li = cache.loops(&k.m);
    assert_eq!(li.loops[0].blocks, vec![oh, ih, ib, ol]);
    assert_eq!(li.loops[1].header, ih);
    assert_eq!(li.loops[1].parent, Some(0));
    assert_eq!([ih, ib, oh, ol, exit].map(|b| li.depth(b)), [2, 2, 1, 1, 0]);
}

#[test]
fn def_use_counts_every_operand_and_branch() {
    let mut k = kit();
    let one = k.m.i32(1);
    let x = k.m.call(0, k.reads, vec![one, one]);
    let y = k.m.bin(0, Bin::Add, x, x);
    let c = k.m.cmp(0, pred::EQ, y, one);
    let (t, f) = (k.m.new_block(), k.m.new_block());
    k.m.terminate(0, Term::CondBr(c, t, f));
    k.m.call(t, k.writes, vec![y, one]);
    k.m.terminate(t, Term::Ret);
    k.m.terminate(f, Term::Ret);
    let du = DefUse::compute(&k.m);
    let id = |v: V| match v {
        V::Inst(i) => i,
        _ => unreachable!(),
    };
    assert_eq!(du.use_count(id(x)), 2);
    assert_eq!(du.users(id(x)), [User::Inst(id(y)), User::Inst(id(y))]);
    assert_eq!(du.use_count(id(y)), 2);
    assert_eq!(du.users(id(c)), [User::Branch(0)]);
    assert_eq!(du.block[id(y) as usize], 0);
}

#[test]
fn uniformity_follows_thread_ids_through_branches_and_loops() {
    let mut k = kit();
    let i32t = k.m.int(32);
    let (zero, one) = (k.m.i32(0), k.m.i32(1));
    let tid = k.m.call(0, k.thread, vec![zero, zero]);
    let cb = k.m.call(0, k.cbuf, vec![zero, one]);
    let cb2 = k.m.bin(0, Bin::Add, cb, one);
    let c = k.m.cmp(0, pred::IULT, tid, one);
    let (t, f, j) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
    k.m.terminate(0, Term::CondBr(c, t, f));
    k.m.terminate(t, Term::Br(j));
    k.m.terminate(f, Term::Br(j));
    // Both sides give uniform values: the join still differs by lane.
    let p = k.m.phi(j, i32t);
    k.m.set_phi(p, vec![(zero, t), (one, f)]);
    let q = k.m.bin(j, Bin::Add, p, cb2);
    k.m.call(j, k.writes, vec![q, cb2]);
    k.m.terminate(j, Term::Ret);
    let mut cache = AnalysisCache::default();
    let u = cache.uniformity(&k.m);
    assert!(u.is_uniform(cb) && u.is_uniform(cb2));
    assert!(!u.is_uniform(tid) && !u.is_uniform(c));
    assert!(u.divergent_branch[0]);
    assert!(!u.is_uniform(p) && !u.is_uniform(q));
}

#[test]
fn values_leaving_a_loop_with_a_divergent_exit_are_divergent() {
    let mut k = kit();
    let i32t = k.m.int(32);
    let (zero, one) = (k.m.i32(0), k.m.i32(1));
    let tid = k.m.call(0, k.thread, vec![zero, zero]);
    let (h, exit) = (k.m.new_block(), k.m.new_block());
    k.m.terminate(0, Term::Br(h));
    let i = k.m.phi(h, i32t);
    let next = k.m.bin(h, Bin::Add, i, one);
    let more = k.m.cmp(h, pred::IULT, next, tid);
    k.m.set_phi(i, vec![(zero, 0), (next, h)]);
    k.m.terminate(h, Term::CondBr(more, h, exit));
    k.m.call(exit, k.writes, vec![next, zero]);
    k.m.terminate(exit, Term::Ret);
    let mut cache = AnalysisCache::default();
    let u = cache.uniformity(&k.m);
    // The counter climbs alike in every lane, but lanes leave on different rounds.
    assert!(!u.is_uniform(next));
}

#[test]
fn liveness_counts_values_live_at_once() {
    let mut k = kit();
    let (zero, one) = (k.m.i32(0), k.m.i32(1));
    let a = k.m.call(0, k.reads, vec![zero, zero]);
    let b = k.m.call(0, k.reads, vec![one, one]);
    let c = k.m.call(0, k.reads, vec![one, zero]);
    let ab = k.m.bin(0, Bin::Add, a, b);
    let abc = k.m.bin(0, Bin::Add, ab, c);
    let next = k.m.new_block();
    k.m.terminate(0, Term::Br(next));
    k.m.call(next, k.writes, vec![abc, a]);
    k.m.terminate(next, Term::Ret);
    let mut cache = AnalysisCache::default();
    let live = cache.liveness(&k.m);
    // a, b and c are all live before the first add.
    assert_eq!(live.block_values[0], 3);
    assert_eq!(live.block_dwords[0], 3);
    assert_eq!((live.max_values, live.max_dwords), (3, 3));
    assert!(live.live_in_at(next, abc) && live.live_in_at(next, a));
    assert!(!live.live_in_at(next, b));
    assert!(!live.live_in_at(0, a));
}

#[test]
fn liveness_puts_phi_operands_at_the_end_of_their_edge() {
    let mut k = kit();
    let i32t = k.m.int(32);
    let (t, f, j) = diamond(&mut k);
    let one = k.m.i32(1);
    let x = k.m.call(t, k.reads, vec![one, one]);
    let y = k.m.call(f, k.reads, vec![one, one]);
    let p = k.m.phi(j, i32t);
    k.m.set_phi(p, vec![(x, t), (y, f)]);
    k.m.call(j, k.writes, vec![p, one]);
    let mut cache = AnalysisCache::default();
    let live = cache.liveness(&k.m);
    let ix = |v: V| match v {
        V::Inst(i) => live.index[i as usize] as usize,
        _ => unreachable!(),
    };
    assert!(live.live_out[t].contains(ix(x)) && !live.live_out[t].contains(ix(y)));
    assert!(live.live_out[f].contains(ix(y)) && !live.live_out[f].contains(ix(x)));
    assert!(live.live_in_at(j, p) && !live.live_in_at(j, x));
}

#[test]
fn the_cache_computes_once_and_drops_what_a_pass_changed() {
    let mut k = kit();
    diamond(&mut k);
    let mut cache = AnalysisCache::default();
    let a = cache.dom_tree(&k.m);
    let b = cache.dom_tree(&k.m);
    assert!(std::rc::Rc::ptr_eq(&a, &b));
    cache.def_use(&k.m);
    cache.invalidate(Preserved::Cfg);
    let c = cache.dom_tree(&k.m);
    assert!(
        std::rc::Rc::ptr_eq(&a, &c),
        "the tree outlives a pass that kept the edges"
    );
    cache.def_use(&k.m);
    cache.invalidate(Preserved::Nothing);
    let d = cache.dom_tree(&k.m);
    assert!(!std::rc::Rc::ptr_eq(&a, &d));
    let pdom = cache.post_dom_tree(&k.m);
    assert_eq!(pdom.ipdom[0], 3);
    let s = cache.stats;
    assert_eq!((s.computed[1], s.hits[1]), (2, 2));
    assert_eq!(s.computed[4], 2);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "changed the blocks' edges")]
fn the_cache_refuses_a_pass_that_rewired_a_branch_and_said_it_kept_the_edges() {
    let mut k = kit();
    let (t, _, j) = diamond(&mut k);
    let mut cache = AnalysisCache::default();
    cache.dom_tree(&k.m);
    k.m.terminate(t, Term::Ret);
    let _ = j;
    cache.invalidate(Preserved::Cfg);
    cache.dom_tree(&k.m);
}

// ---- the verifier ----

#[test]
fn the_verifier_names_broken_modules() {
    let mut k = kit();
    let (t, f, j) = diamond(&mut k);
    let one = k.m.i32(1);
    let x = k.m.call(t, k.reads, vec![one, one]);
    k.m.call(j, k.writes, vec![x, one]);
    let faults = verify_module(&k.m).unwrap_err();
    assert!(
        faults.iter().any(|e| e.contains("does not dominate")),
        "{faults:?}"
    );

    let mut k = kit();
    let (t, _, j) = diamond(&mut k);
    let i32t = k.m.int(32);
    let one = k.m.i32(1);
    let p = k.m.phi(j, i32t);
    k.m.set_phi(p, vec![(one, t)]);
    k.m.call(j, k.writes, vec![p, one]);
    let faults = verify_module(&k.m).unwrap_err();
    assert!(
        faults.iter().any(|e| e.contains("comes from")),
        "{faults:?}"
    );

    let mut k = kit();
    let one = k.m.i32(1);
    let x = k.m.call(0, k.reads, vec![one, one]);
    let bad = k.m.select(0, x, one, one);
    k.m.call(0, k.writes, vec![bad, one]);
    k.m.terminate(0, Term::Ret);
    let faults = verify_module(&k.m).unwrap_err();
    assert!(faults.iter().any(|e| e.contains("select")), "{faults:?}");

    let mut k = kit();
    let next = k.m.new_block();
    k.m.terminate(0, Term::Br(next));
    let faults = verify_module(&k.m).unwrap_err();
    assert!(
        faults.iter().any(|e| e.contains("does not end")),
        "{faults:?}"
    );
    let _ = f;
}

#[test]
fn the_verifier_accepts_well_formed_modules() {
    let mut k = kit();
    nested_loops(&mut k);
    verify_module(&k.m).unwrap();
}

// ---- verify_pass on the ported passes ----

/// Two LDS barrier pairs: a load-only trailing barrier the pass may drop,
/// and adjacent barriers it merges.
fn barriers(k: &mut Kit) {
    let (zero, one, nine) = (k.m.i32(0), k.m.i32(1), k.m.i32(9));
    let tid = k.m.call(0, k.thread, vec![zero, zero]);
    let k63 = k.m.i32(63);
    let slot = k.m.bin(0, Bin::And, tid, k63);
    let p = k.m.element(0, k.lds, slot);
    k.m.store(0, p, tid);
    k.m.call(0, k.barrier, vec![zero, nine]);
    k.m.call(0, k.barrier, vec![zero, one]);
    let other = k.m.bin(0, Bin::Xor, slot, one);
    let q = k.m.element(0, k.lds, other);
    let v = k.m.load(0, q);
    k.m.call(0, k.barrier, vec![zero, nine]);
    k.m.call(0, k.writes, vec![v, tid]);
    k.m.terminate(0, Term::Ret);
}

#[test]
fn verify_pass_wave_barriers() {
    let mut k = kit();
    barriers(&mut k);
    let before = k.m.blocks[0].body.len();
    let opts = Options {
        ignore_calls: &["barrier"],
        ..Options::default()
    };
    let v = verify_pass_with("wave-barriers,cs-hot", &k.m, opts);
    assert!(v.ran.contains(&("wave-barriers", true)), "{:?}", v.ran);
    assert!(v.runs > 0 && v.finished == v.runs);
    let mut after = k.m.clone();
    after.optimise(WAVE_BARRIERS | CS_HOT);
    assert!(after.blocks[0].body.len() < before);
}

#[test]
fn verify_pass_dead() {
    let mut k = kit();
    let (t, _, j) = diamond(&mut k);
    let one = k.m.i32(1);
    let unused = k.m.call(t, k.reads, vec![one, one]);
    k.m.bin(t, Bin::Add, unused, one);
    k.m.call(j, k.writes, vec![one, one]);
    let v = verify_pass("dead", &k.m);
    assert_eq!(
        v.ran,
        [("dead", true)],
        "the front has no switch on and does not run"
    );
}

#[test]
fn verify_pass_cs_sink_moves_cold_math_into_its_branch() {
    let mut k = kit();
    let (zero, one, k4095) = (k.m.i32(0), k.m.i32(1), k.m.i32(4095));
    let x = k.m.call(0, k.reads, vec![zero, one]);
    let cold = k.m.bin(0, Bin::URem, x, k4095);
    let c = k.m.cmp(0, pred::EQ, x, zero);
    let (t, f) = (k.m.new_block(), k.m.new_block());
    k.m.terminate(0, Term::CondBr(c, t, f));
    k.m.call(t, k.writes, vec![cold, one]);
    k.m.terminate(t, Term::Ret);
    k.m.terminate(f, Term::Ret);
    let v = verify_pass("cs-hot", &k.m);
    assert!(v.ran.contains(&("cs-sink", true)), "{:?}", v.ran);
    let mut after = k.m.clone();
    after.optimise(CS_HOT);
    let V::Inst(cold) = cold else { unreachable!() };
    assert!(after.blocks[t].body.contains(&cold));
    assert!(!after.blocks[0].body.contains(&cold));
}

#[test]
fn the_ported_passes_match_their_standalone_forms() {
    // The pipeline's CS_HOT tail (barriers, dead code, sinking) through the
    // cache gives the module the standalone passes give.
    let mut k = kit();
    barriers(&mut k);
    let mut a = k.m.clone();
    a.optimise(WAVE_BARRIERS | DEAD | CS_HOT);
    let mut b = k.m.clone();
    b.eliminate_redundant_tgsm_barriers();
    b.merge_adjacent_barriers();
    b.drop_dead();
    b.sink_single_branch();
    assert_eq!(a.write(), b.write());
}

#[test]
fn verify_pass_on_a_whole_compute_shader() {
    let build = || {
        use crate::emit::bitcode::Cast;
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(1);
        let (zero, four) = (s.m.i32(0), s.m.i32(4));
        let undef = s.m.undef(s.t.f32);
        let mask = s.m.i8(1);
        let (res_ret, voidt, i32t) = (s.t.res_ret, s.t.void, s.t.i32);
        let undef_i = s.m.undef(i32t);
        let loaded = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res_ret,
            139,
            &[h_srv, zero, undef_i, mask, four],
        );
        let v = s.m.extract(b, loaded, 0);
        let unused = s.m.bin(b, Bin::Mul, v, v);
        let _ = s.m.cast(b, Cast::FpToSi, unused, i32t);
        let sum = s.m.bin(b, Bin::Add, v, v);
        s.op(
            b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            voidt,
            140,
            &[h_uav, zero, undef_i, sum, undef, undef, undef, mask, four],
        );
        s.m.terminate(b, Term::Ret);
        s
    };
    let v = verify_pass_on_shader("dead", build, Options::default());
    assert!(v.changed());
    println!("validated by dxil.dll: {}", v.validated);
}

#[test]
fn the_standard_pipeline_verifies_on_the_bundled_modules() {
    // Every step's output is well formed for a module that exercises the
    // ported steps and the legacy ones around them.
    let mut k = kit();
    barriers(&mut k);
    let mut m = k.m.clone();
    let report = PassManager::new(ALL & MODULE).verify_each(true).run(&mut m);
    let names: Vec<_> = report.ran.iter().map(|r| r.0).collect();
    assert_eq!(
        names,
        [
            // the front, one round of each fix-point (nothing to change)
            "mesh-pso-head",
            "merge",
            "mesh-pso-narrow",
            "hoist",
            "retype",
            "prune",
            "simplify-cfg",
            "coalesce",
            "wrap",
            "merge",
            "prune",
            "forward-loads",
            "finite-mul",
            "retype-tail",
            "fuse-dxil-ops",
            "ms-ps-hoist",
            "forward-loads",
            "mesh-pso-post",
            "countbits",
            "wave-barriers",
            "dead",
            "mesh-pso-tail"
        ]
    );
}
