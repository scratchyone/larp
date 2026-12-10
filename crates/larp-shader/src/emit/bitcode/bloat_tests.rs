//! Unit, adversarial dual-wave barrier, and differential tests for
//! [`super::opt::WAVE_BARRIERS`], [`super::opt::F16_HW_NEAREST`], and
//! [`super::opt::BIT_ALG`].

use std::collections::HashMap;

use super::interp::run;
use super::opt::{
    BIT_ALG, CFG, DEAD, ExchangeSite, FINITE_MUL, FOLD, GoneSite, MODULE, WAVE_BARRIERS,
};
use super::{Attr, Bin, Cast, Const, Module, Op, Term, TypeDef, V, pred};

/// Dual-wave (Half 0 & Half 1) lockstep/adversarial LDS & barrier simulator.
///
/// Runs two independent host waves (`half = 0` and `half = 1`) against a shared
/// `lds: Vec<u32>`. At each barrier, both halves MUST arrive before either
/// proceeds; between barriers, `half0_first(step)` picks which half runs all its
/// instructions up to the next barrier first, exposing any WAW/WAR/RAW data
/// race across halves!
fn run_dual_wave(
    m: &Module,
    lds_len: usize,
    half0_first: impl Fn(usize) -> bool,
) -> (Vec<u32>, Vec<u32>) {
    #[derive(Clone)]
    struct Wave {
        half: u32,
        blk: usize,
        prev_blk: usize,
        pc: usize,
        vals: HashMap<u32, u32>,
        outs: Vec<u32>,
        done: bool,
        at_bar: bool,
    }
    let val_of = |w: &Wave, v: V| -> u32 {
        match v {
            V::Const(c) => match m.consts[c as usize].1 {
                Const::Int(x) => x as u32,
                Const::Float(b) => b,
                _ => 0,
            },
            V::Inst(i) => *w.vals.get(&i).expect("ssa def"),
            _ => 0,
        }
    };
    let mut lds = vec![0u32; lds_len];
    let mut waves = [
        Wave {
            half: 0,
            blk: 0,
            prev_blk: usize::MAX,
            pc: 0,
            vals: HashMap::new(),
            outs: Vec::new(),
            done: false,
            at_bar: false,
        },
        Wave {
            half: 1,
            blk: 0,
            prev_blk: usize::MAX,
            pc: 0,
            vals: HashMap::new(),
            outs: Vec::new(),
            done: false,
            at_bar: false,
        },
    ];

    let step_until_barrier = |w: &mut Wave, lds: &mut [u32]| {
        for _ in 0..10_000 {
            if w.done || w.at_bar {
                return;
            }
            let blk = &m.blocks[w.blk];
            if w.pc == 0 && !blk.phis.is_empty() {
                let mut updates = Vec::new();
                for &p in &blk.phis {
                    if let Op::Phi(ref inc) = m.insts[p as usize].op {
                        let v = inc
                            .iter()
                            .find(|&&(_, from)| from == w.prev_blk)
                            .expect("phi pred")
                            .0;
                        updates.push((p, val_of(w, v)));
                    }
                }
                for (p, v) in updates {
                    w.vals.insert(p, v);
                }
            }
            if w.pc < blk.body.len() {
                let id = blk.body[w.pc];
                w.pc += 1;
                match &m.insts[id as usize].op {
                    Op::Bin(op, a, b) => {
                        let (x, y) = (val_of(w, *a), val_of(w, *b));
                        let r = match op {
                            Bin::Add => x.wrapping_add(y),
                            Bin::Sub => x.wrapping_sub(y),
                            Bin::Mul => x.wrapping_mul(y),
                            Bin::And => x & y,
                            Bin::Or => x | y,
                            Bin::Xor => x ^ y,
                            Bin::Shl => x.wrapping_shl(y),
                            Bin::LShr => x.wrapping_shr(y),
                            _ => panic!("unsupported bin {op:?}"),
                        };
                        let r = if m.types[m.insts[id as usize].ty.0 as usize] == TypeDef::Int(1) {
                            r & 1
                        } else {
                            r
                        };
                        w.vals.insert(id, r);
                    }
                    Op::Cmp(p, a, b) => {
                        let (x, y) = (val_of(w, *a), val_of(w, *b));
                        let h = match *p {
                            pred::EQ => x == y,
                            pred::NE => x != y,
                            pred::IULT => x < y,
                            pred::IULE => x <= y,
                            pred::IUGT => x > y,
                            pred::IUGE => x >= y,
                            _ => panic!("unsupported cmp {p}"),
                        };
                        w.vals.insert(id, u32::from(h));
                    }
                    Op::Select(c, t, f) => {
                        let v = if val_of(w, *c) & 1 != 0 {
                            val_of(w, *t)
                        } else {
                            val_of(w, *f)
                        };
                        w.vals.insert(id, v);
                    }
                    Op::Cast(Cast::ZExt | Cast::Trunc | Cast::Bitcast, a) => {
                        w.vals.insert(id, val_of(w, *a));
                    }
                    Op::Gep(_, _, args) => {
                        let idx = val_of(w, args[1]);
                        w.vals.insert(id, idx);
                    }
                    Op::Store(ptr, val) => {
                        let idx = val_of(w, *ptr) as usize;
                        lds[idx] = val_of(w, *val);
                    }
                    Op::Load(ptr) => {
                        let idx = val_of(w, *ptr) as usize;
                        w.vals.insert(id, lds[idx]);
                    }
                    Op::Call(f, args) => {
                        let name = m.funcs[*f as usize].name.as_str();
                        if name == "dx.op.barrier" {
                            w.at_bar = true;
                            return;
                        } else if name == "dx.op.threadIdInGroup.i32" {
                            w.vals.insert(id, w.half * 32);
                        } else if name == "dx.op.rawBufferStore.i32" {
                            w.outs.push(val_of(w, args[4]));
                        } else if name == "dx.op.waveGetLaneIndex" {
                            w.vals.insert(id, 0);
                        } else {
                            panic!("unexpected call {name}");
                        }
                    }
                    other => panic!("unexpected op {other:?}"),
                }
            } else {
                match blk.term.expect("term") {
                    Term::Br(t) => {
                        w.prev_blk = w.blk;
                        w.blk = t;
                        w.pc = 0;
                    }
                    Term::CondBr(c, t, f) => {
                        let next = if val_of(w, c) & 1 != 0 { t } else { f };
                        w.prev_blk = w.blk;
                        w.blk = next;
                        w.pc = 0;
                    }
                    Term::Ret => {
                        w.done = true;
                        return;
                    }
                }
            }
        }
        panic!("wave exceeded step limit");
    };

    for step in 0..500 {
        if waves[0].done && waves[1].done {
            break;
        }
        assert!(
            waves[0].done == waves[1].done,
            "barrier divergence: one half finished while the other waited"
        );
        let order = if half0_first(step) { [0, 1] } else { [1, 0] };
        for &k in &order {
            step_until_barrier(&mut waves[k], &mut lds);
        }
        assert_eq!(
            waves[0].at_bar, waves[1].at_bar,
            "barrier mismatch between halves at step {step}"
        );
        waves[0].at_bar = false;
        waves[1].at_bar = false;
    }
    assert!(waves[0].done && waves[1].done);
    (waves[0].outs.clone(), waves[1].outs.clone())
}

fn count_barriers(m: &Module) -> usize {
    m.blocks
        .iter()
        .flat_map(|b| &b.body)
        .filter(|&&i| {
            matches!(
                m.insts[i as usize].op,
                Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.barrier"
            )
        })
        .count()
}

fn emit_exchange(
    m: &mut Module,
    b: usize,
    lds: V,
    pair: V,
    cl: V,
    bar_fn: V,
    mine: V,
) -> (V, V, ExchangeSite) {
    let five = m.i32(5);
    let one = m.i32(1);
    let mode = m.i32(9);
    let op80 = m.i32(80);
    let half = m.bin(b, Bin::LShr, cl, five);
    let index = m.bin(b, Bin::Add, pair, half);
    let ptr = m.element(b, lds, index);
    m.store(b, ptr, mine);
    let store_id = m.last_inst(b).unwrap();
    m.call(b, bar_fn, vec![op80, mode]);
    let bar_mid = m.last_inst(b).unwrap();
    let k1 = m.bin(b, Bin::Add, pair, one);
    let p0 = m.element(b, lds, pair);
    let p1 = m.element(b, lds, k1);
    let lo = m.load(b, p0);
    let hi = m.load(b, p1);
    m.call(b, bar_fn, vec![op80, mode]);
    let bar_end = m.last_inst(b).unwrap();
    let (
        V::Inst(half_i),
        V::Inst(idx_i),
        V::Inst(ptr_i),
        V::Inst(k1_i),
        V::Inst(p0_i),
        V::Inst(p1_i),
        V::Inst(lo_i),
        V::Inst(hi_i),
    ) = (half, index, ptr, k1, p0, p1, lo, hi)
    else {
        unreachable!()
    };
    let site = ExchangeSite {
        block: b,
        half: half_i,
        index: idx_i,
        ptr_st: ptr_i,
        store: store_id,
        bar_mid,
        k1: k1_i,
        p0: p0_i,
        p1: p1_i,
        lo: lo_i,
        hi: hi_i,
        bar_end,
        mine,
    };
    (lo, hi, site)
}

#[test]
fn wave_exchange_odd_loop_and_batching_is_race_free_across_schedules() {
    let build = |optimize: bool| {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);
        let bar_ty = m.func_ty(void, vec![i32t, i32t]);
        let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t, i32t]);
        let out_fn = m.function("dx.op.rawBufferStore.i32", out_ty, Some(Attr::NoUnwind), false);

        let mut lds_dwords = 2u32;
        let arr = m.array(lds_dwords, i32t);
        let lds = m.global("lds", arr, 3);

        let entry = m.new_block();
        let lp = m.new_block();
        let exit = m.new_block();

        let k93 = m.i32(93);
        let k0 = m.i32(0);
        let k6 = m.i32(6);
        let k1 = m.i32(1);
        let cl = m.call(entry, tid_fn, vec![k93, k0]);
        let wave_idx = m.bin(entry, Bin::LShr, cl, k6);
        let twice = m.bin(entry, Bin::Shl, wave_idx, k1);
        let pair = m.bin(entry, Bin::Add, k0, twice);
        let V::Inst(pair_anchor) = pair else { unreachable!() };

        // Two independent exchanges in entry (should batch into 1 barrier!).
        let k10 = m.i32(10);
        let k20 = m.i32(20);
        let m0 = m.bin(entry, Bin::Add, cl, k10);
        let m1 = m.bin(entry, Bin::Add, cl, k20);
        let (lo0, hi0, s0) = emit_exchange(&mut m, entry, lds, pair, cl, bar_fn, m0);
        let (lo1, hi1, s1) = emit_exchange(&mut m, entry, lds, pair, cl, bar_fn, m1);
        let sum_entry = m.bin(entry, Bin::Add, lo0, hi0);
        let sum_entry = m.bin(entry, Bin::Add, sum_entry, lo1);
        let sum_entry = m.bin(entry, Bin::Add, sum_entry, hi1);
        m.terminate(entry, Term::Br(lp));

        // Loop with ONE (odd!) exchange per iteration for 6 iterations.
        let iv = m.phi(lp, i32t);
        let acc = m.phi(lp, i32t);
        let mine_lp = m.bin(lp, Bin::Add, cl, iv);
        let (lo_lp, hi_lp, s_lp) = emit_exchange(&mut m, lp, lds, pair, cl, bar_fn, mine_lp);
        let step_sum = m.bin(lp, Bin::Add, lo_lp, hi_lp);
        let next_acc = m.bin(lp, Bin::Add, acc, step_sum);
        let next_iv = m.bin(lp, Bin::Add, iv, k1);
        let k6_lim = m.i32(6);
        let done = m.cmp(lp, pred::IUGE, next_iv, k6_lim);
        m.terminate(lp, Term::CondBr(done, exit, lp));
        m.set_phi(iv, vec![(k0, entry), (next_iv, lp)]);
        m.set_phi(acc, vec![(sum_entry, entry), (next_acc, lp)]);

        m.call(exit, out_fn, vec![k0, k0, k0, k0, next_acc]);
        m.terminate(exit, Term::Ret);

        let sites = vec![s0, s1, s_lp];
        if optimize {
            assert!(m.optimize_wave_exchanges(
                lds,
                &mut lds_dwords,
                1,
                wave_idx,
                pair_anchor,
                &sites,
            ));
            m.optimise(MODULE);
        }
        (m, lds_dwords as usize)
    };

    let (base_m, base_lds) = build(false);
    let (opt_m, opt_lds) = build(true);

    // 3 exchanges = 6 barriers -> batched entry (1) + ping-pong odd loop (1) = 2 barriers!
    assert_eq!(count_barriers(&base_m), 6);
    assert_eq!(count_barriers(&opt_m), 2);

    let ref_out = run_dual_wave(&base_m, base_lds, |_| true);
    for sched in 0..4 {
        let got = run_dual_wave(&opt_m, opt_lds, |step| match sched {
            0 => true,
            1 => false,
            2 => step % 2 == 0,
            _ => step % 2 == 1,
        });
        assert_eq!(got, ref_out, "schedule {sched} mismatch");
    }
}

#[test]
fn gone_pingpong_odd_loop_is_race_free() {
    let build = |optimize: bool| {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);
        let bar_ty = m.func_ty(void, vec![i32t, i32t]);
        let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t, i32t]);
        let out_fn = m.function("dx.op.rawBufferStore.i32", out_ty, Some(Attr::NoUnwind), false);

        let mut lds_dwords = 2u32;
        let arr = m.array(lds_dwords, i32t);
        let lds = m.global("lds", arr, 3);

        let entry = m.new_block();
        let lp = m.new_block();
        let exit = m.new_block();

        let (k0, k1, k5, k9, k80, k93) =
            (m.i32(0), m.i32(1), m.i32(5), m.i32(9), m.i32(80), m.i32(93));
        let cl = m.call(entry, tid_fn, vec![k93, k0]);
        let own = m.bin(entry, Bin::LShr, cl, k5);
        m.terminate(entry, Term::Br(lp));

        let iv = m.phi(lp, i32t);
        let acc = m.phi(lp, i32t);
        let mine = m.bin(lp, Bin::Add, own, iv);
        let sp = m.element(lp, lds, own);
        m.store(lp, sp, mine);
        m.call(lp, bar_fn, vec![k80, k9]);
        let lp0 = m.element(lp, lds, k0);
        let lp1 = m.element(lp, lds, k1);
        let v0 = m.load(lp, lp0);
        let v1 = m.load(lp, lp1);
        let comb = m.bin(lp, Bin::Add, v0, v1);
        m.call(lp, bar_fn, vec![k80, k9]);
        let bar_end = m.last_inst(lp).unwrap();
        let next_acc = m.bin(lp, Bin::Add, acc, comb);
        let next_iv = m.bin(lp, Bin::Add, iv, k1);
        let k5_lim = m.i32(5);
        let done = m.cmp(lp, pred::IUGE, next_iv, k5_lim);
        m.terminate(lp, Term::CondBr(done, exit, lp));
        m.set_phi(iv, vec![(k0, entry), (next_iv, lp)]);
        m.set_phi(acc, vec![(k0, entry), (next_acc, lp)]);

        m.call(exit, out_fn, vec![k0, k0, k0, k0, next_acc]);
        m.terminate(exit, Term::Ret);

        let (V::Inst(sp_i), V::Inst(lp0_i), V::Inst(lp1_i)) = (sp, lp0, lp1) else {
            unreachable!()
        };
        let sites = vec![GoneSite {
            block: lp,
            store_ptr: sp_i,
            load_ptrs: vec![lp0_i, lp1_i],
            bar_end,
        }];
        if optimize {
            assert!(m.optimize_gone_pingpong(lds, &mut lds_dwords, 2, 0, &sites));
            m.optimise(MODULE);
        }
        (m, lds_dwords as usize)
    };

    let (base_m, base_lds) = build(false);
    let (opt_m, opt_lds) = build(true);
    assert_eq!(count_barriers(&base_m), 2);
    assert_eq!(count_barriers(&opt_m), 1);

    let ref_out = run_dual_wave(&base_m, base_lds, |_| true);
    for sched in 0..4 {
        let got = run_dual_wave(&opt_m, opt_lds, |step| match sched {
            0 => true,
            1 => false,
            2 => step % 2 == 0,
            _ => step % 2 == 1,
        });
        assert_eq!(got, ref_out, "gone schedule {sched} mismatch");
    }
}

#[test]
fn merge_adjacent_barriers_merges_modes_and_respects_memory() {
    let mut m = Module::default();
    let void = m.void();
    let i32t = m.int(32);
    let main_ty = m.func_ty(void, vec![]);
    m.function("main", main_ty, None, true);
    let bar_ty = m.func_ty(void, vec![i32t, i32t]);
    let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
    let arr = m.array(4, i32t);
    let lds = m.global("lds", arr, 3);
    let b = m.new_block();
    let (k0, k80, k9, k11) = (m.i32(0), m.i32(80), m.i32(9), m.i32(11));
    m.call(b, bar_fn, vec![k80, k9]);
    let _pure = m.bin(b, Bin::Add, k9, k11);
    m.call(b, bar_fn, vec![k80, k11]);
    let p = m.element(b, lds, k0);
    m.store(b, p, k9);
    m.call(b, bar_fn, vec![k80, k9]);
    m.terminate(b, Term::Ret);

    m.optimise(DEAD | FOLD | WAVE_BARRIERS);
    assert_eq!(count_barriers(&m), 2);
}

#[test]
fn bit_alg_identities_and_same_cond_diamond_merge() {
    let build = || {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let f32t = m.float();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t, i32t]);
        let out_fn = m.function("dx.op.rawBufferStore.i32", out_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let (k0, k8, k16, kff, kffff, k93) = (
            m.i32(0),
            m.i32(8),
            m.i32(16),
            m.i32(0xFF),
            m.i32(0xFFFF),
            m.i32(93),
        );
        let x = m.call(b, tid_fn, vec![k93, k0]);
        let sh = m.bin(b, Bin::LShr, x, k16);
        let red_and = m.bin(b, Bin::And, sh, kffff);
        let sl = m.bin(b, Bin::Shl, x, k8);
        let mask24 = m.bin(b, Bin::LShr, sl, k8);
        let a1 = m.bin(b, Bin::And, x, kffff);
        let a2 = m.bin(b, Bin::And, a1, kff);
        let xf = m.cast(b, Cast::Bitcast, x, f32t);
        let f0 = m.f32(0);
        let c_lt = m.cmp(b, pred::OLT, xf, f0);
        let c_gt = m.cmp(b, pred::OGT, xf, f0);
        let c_eq = m.cmp(b, pred::OEQ, xf, f0);
        let c_lg = m.bin(b, Bin::Or, c_lt, c_gt);
        let c_le = m.bin(b, Bin::Or, c_lt, c_eq);
        let c_lg_i = m.cast(b, Cast::ZExt, c_lg, i32t);
        let c_le_i = m.cast(b, Cast::ZExt, c_le, i32t);

        let t1 = m.new_block();
        let j1 = m.new_block();
        let t2 = m.new_block();
        let j2 = m.new_block();
        m.terminate(b, Term::CondBr(c_lg, t1, j1));
        m.call(t1, out_fn, vec![k0, k0, k0, k0, red_and]);
        m.terminate(t1, Term::Br(j1));
        m.terminate(j1, Term::CondBr(c_lg, t2, j2));
        m.call(t2, out_fn, vec![k0, k0, k0, k0, mask24]);
        m.terminate(t2, Term::Br(j2));
        let fin = m.bin(j2, Bin::Add, a2, c_lg_i);
        let fin = m.bin(j2, Bin::Add, fin, c_le_i);
        m.call(j2, out_fn, vec![k0, k0, k0, k0, fin]);
        m.terminate(j2, Term::Ret);
        m
    };

    let orig = build();
    let mut m = build();
    m.optimise(DEAD | FOLD | CFG | BIT_ALG);

    for blk in &m.blocks {
        for &id in &blk.body {
            assert!(!matches!(m.insts[id as usize].op, Op::Cmp(pred::ONE, _, _)));
        }
    }
    assert_eq!(m.reached().iter().filter(|&&r| r).count(), 3);
    for seed in 0..16 {
        let a = run(&orig, seed, 500);
        let b = run(&m, seed, 500);
        assert_eq!(a.effects, b.effects, "seed {seed} mismatch");
    }
}

#[test]
fn max_min_fixup_dropped_when_neg_zero_unobservable_and_kept_when_observable() {
    let build = |observable: bool| {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let f32t = m.float();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let binf_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let binf_fn = m.function("dx.op.binary.f32", binf_ty, Some(Attr::ReadNone), false);
        let out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t, i32t]);
        let out_fn = m.function("dx.op.rawBufferStore.i32", out_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let (k0, k35, k93, k7f) = (m.i32(0), m.i32(35), m.i32(93), m.i32(0x7FFF_FFFF));
        let f0 = m.f32(0);
        let raw = m.call(b, tid_fn, vec![k93, k0]);
        let x = m.cast(b, Cast::Bitcast, raw, f32t);
        let fm = m.call(b, binf_fn, vec![k35, x, f0]);
        let ix = m.cast(b, Cast::Bitcast, x, i32t);
        let mag = m.bin(b, Bin::And, ix, k7f);
        let z = m.cmp(b, pred::EQ, mag, k0);
        let res = m.select(b, z, f0, fm);

        let out_val = if observable {
            m.cast(b, Cast::Bitcast, res, i32t)
        } else {
            m.cast(b, Cast::FpToSi, res, i32t)
        };
        m.call(b, out_fn, vec![k0, k0, k0, k0, out_val]);
        m.terminate(b, Term::Ret);
        m
    };

    let orig_drop = build(false);
    let mut m_drop = build(false);
    m_drop.optimise(DEAD | FOLD | FINITE_MUL | BIT_ALG);
    let has_sel_drop = m_drop.blocks[0]
        .body
        .iter()
        .any(|&i| matches!(m_drop.insts[i as usize].op, Op::Select(_, _, _)));
    assert!(!has_sel_drop, "unobservable max_min fixup should be dropped");
    for seed in 0..16 {
        assert_eq!(run(&orig_drop, seed, 500).effects, run(&m_drop, seed, 500).effects);
    }

    let mut m_keep = build(true);
    m_keep.optimise(DEAD | FOLD | FINITE_MUL | BIT_ALG);
    let has_sel_keep = m_keep.blocks[0]
        .body
        .iter()
        .any(|&i| matches!(m_keep.insts[i as usize].op, Op::Select(_, _, _)));
    assert!(has_sel_keep, "observable max_min fixup MUST be kept");
}

#[test]
#[ignore]
fn diff_two_ll_dirs() {
    let dir_a = larp_core::switch::var("LARP_DIFF_A").expect("LARP_DIFF_A");
    let dir_b = larp_core::switch::var("LARP_DIFF_B").expect("LARP_DIFF_B");
    let seeds: u64 = larp_core::switch::var("LARP_LL_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    let mut names: Vec<_> = std::fs::read_dir(&dir_a)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "ll"))
        .collect();
    names.sort();
    let mut checked = 0usize;
    let mut bad = 0usize;
    for pa in names {
        let stem = pa.file_name().unwrap().to_string_lossy().to_string();
        let pb = std::path::Path::new(&dir_b).join(&stem);
        if !pb.exists() {
            continue;
        }
        let ma = super::ll::read(&std::fs::read_to_string(&pa).unwrap()).unwrap();
        let mb = super::ll::read(&std::fs::read_to_string(&pb).unwrap()).unwrap();
        let mut ok = true;
        for s in 0..seeds {
            let (ra, rb) = (run(&ma, s, 3000), run(&mb, s, 3000));
            let eff_ok = if ra.finished {
                rb.finished && ra.effects == rb.effects
            } else {
                rb.effects.starts_with(&ra.effects[..ra.effects.len().saturating_sub(1)])
            };
            let la: Vec<_> = ra.lanes.iter().map(|l| &l.1).collect();
            let lb: Vec<_> = rb.lanes.iter().map(|l| &l.1).collect();
            let lanes_ok = if ra.finished { la == lb } else { lb.starts_with(&la) };
            if !eff_ok || !lanes_ok || rb.zero_divisions.len() > ra.zero_divisions.len() {
                eprintln!(
                    "DIFF {stem} seed {s}: eff_ok={eff_ok} lanes_ok={lanes_ok} div=({},{})",
                    ra.zero_divisions.len(),
                    rb.zero_divisions.len()
                );
                ok = false;
                bad += 1;
                break;
            }
        }
        if ok {
            eprintln!("OK {stem} ({seeds} seeds)");
        }
        checked += 1;
    }
    assert_eq!(bad, 0, "{bad}/{checked} shaders differed");
    assert!(checked > 0);
}
