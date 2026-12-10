//! [`super::opt::CFG`]: the clean-up with it computes what the module
//! computed without it, on random programs shaped like the lowering's
//! guarded code: branches on a lane's condition with the same condition
//! guarding selects behind them (in either operand order, through `and`,
//! `or` and `xor true`), float bits carried round loops in `i32` joins
//! (with `-0`, quiet and signalling NaN and infinity among the constants),
//! selects of bitcasts, wave and quad reads of guarded values, divisions,
//! empty diamonds, one-way branches and chains of blocks with one way in.

use super::interp::{Record, check_dominance, run};
use super::opt::{CFG, GUARD_REGIONS, MODULE};
use super::{Attr, Bin, Cast, Module, Term, Ty, V, pred};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let x = self.0;
        (x ^ (x >> 33)).wrapping_mul(0xff51afd7ed558ccd) ^ (x >> 29)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

const FLOAT_BITS: [u32; 9] = [
    0x0000_0000,
    0x8000_0000,
    0x3f80_0000,
    0xbf00_0000,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0001,
    0x7f80_0001,
    0xffc0_0000,
];

struct Gen {
    m: Module,
    r: Rng,
    i32t: Ty,
    f32t: Ty,
    reads: V,
    writes: V,
    wave: V,
    quad: V,
    minmax: V,
    fabs: V,
    n: u32,
}

impl Gen {
    fn new(seed: u64) -> Gen {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let t2 = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(t2);
        let t3 = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(t3);
        let tf = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(tf);
        let reads = m.function("dx.op.bufferLoad.i32", t3, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", t3, Some(Attr::NoUnwind), false);
        let wave = m.function("dx.op.waveReadLaneFirst.i32", t2, Some(Attr::NoUnwind), false);
        let quad = m.function("dx.op.quadReadLaneAt.i32", t3, Some(Attr::NoUnwind), false);
        let minmax = m.function("dx.op.binary.i32", t3, Some(Attr::ReadNone), false);
        let fabs = m.function("dx.op.unary.f32", tf, Some(Attr::ReadNone), false);
        let main_t = m.func_ty(void, vec![]);
        m.ptr(main_t);
        m.function("main", main_t, None, true);
        m.new_block();
        Gen {
            m,
            r: Rng(seed),
            i32t,
            f32t,
            reads,
            writes,
            wave,
            quad,
            minmax,
            fabs,
            n: 0,
        }
    }

    fn pick(&mut self, pool: &[V]) -> V {
        pool[self.r.below(pool.len() as u64) as usize]
    }

    fn read(&mut self, b: usize) -> V {
        self.n += 1;
        let (k, h, at) = (self.m.i32(68), self.m.i32(3), self.m.i32(self.n));
        self.m.call(b, self.reads, vec![k, h, at])
    }

    fn store(&mut self, b: usize, v: V) {
        self.n += 1;
        let (k, at) = (self.m.i32(69), self.m.i32(self.n));
        self.m.call(b, self.writes, vec![k, at, v]);
    }

    /// A condition: a new comparison (sometimes the flip of one already
    /// made), or `and`, `or` or `xor true` of ones already made.
    fn cond(&mut self, b: usize, pool: &[V], conds: &mut Vec<V>) -> V {
        const PREDS: [u8; 10] = [
            pred::EQ,
            pred::NE,
            pred::IUGT,
            pred::IUGE,
            pred::IULT,
            pred::IULE,
            pred::SGT,
            pred::SGE,
            pred::SLT,
            pred::SLE,
        ];
        let c = match self.r.below(if conds.len() >= 2 { 6 } else { 2 }) {
            0 | 1 => {
                let p = PREDS[self.r.below(PREDS.len() as u64) as usize];
                let x = self.pick(pool);
                let y = if self.r.below(3) == 0 {
                    self.m.i32(self.r.below(8) as u32)
                } else {
                    self.pick(pool)
                };
                let c = self.m.cmp(b, p, x, y);
                if self.r.below(3) == 0 {
                    // the same comparison written the other way round
                    let flip = match p {
                        pred::IUGT => pred::IULT,
                        pred::IUGE => pred::IULE,
                        pred::IULT => pred::IUGT,
                        pred::IULE => pred::IUGE,
                        pred::SGT => pred::SLT,
                        pred::SGE => pred::SLE,
                        pred::SLT => pred::SGT,
                        pred::SLE => pred::SGE,
                        p => p,
                    };
                    let d = self.m.cmp(b, flip, y, x);
                    conds.push(c);
                    d
                } else {
                    c
                }
            }
            2 => {
                let (x, y) = (self.pick(conds), self.pick(conds));
                self.m.bin(b, Bin::And, x, y)
            }
            3 => {
                let (x, y) = (self.pick(conds), self.pick(conds));
                self.m.bin(b, Bin::Or, x, y)
            }
            4 => {
                let x = self.pick(conds);
                let t = self.m.bool(true);
                self.m.bin(b, Bin::Xor, x, t)
            }
            _ => self.pick(conds),
        };
        conds.push(c);
        c
    }

    fn float_bits(&mut self, b: usize, pool: &[V]) -> V {
        if self.r.below(3) == 0 {
            return self.m.i32(FLOAT_BITS[self.r.below(FLOAT_BITS.len() as u64) as usize]);
        }
        let x = self.pick(pool);
        let f = self.m.cast(b, Cast::Bitcast, x, self.f32t);
        let k = self.m.f32(FLOAT_BITS[self.r.below(4) as usize]);
        let g = match self.r.below(3) {
            0 => self.m.bin(b, Bin::Add, f, k),
            1 => self.m.bin(b, Bin::Mul, f, f),
            _ => {
                let op = self.m.i32(6);
                self.m.call(b, self.fabs, vec![op, f])
            }
        };
        self.m.cast(b, Cast::Bitcast, g, self.i32t)
    }

    fn item(&mut self, b: usize, pool: &mut Vec<V>, conds: &mut Vec<V>) {
        match self.r.below(10) {
            0 => {
                let v = self.read(b);
                pool.push(v);
            }
            1 => {
                const OPS: [Bin; 8] = [
                    Bin::Add,
                    Bin::Sub,
                    Bin::Mul,
                    Bin::And,
                    Bin::Xor,
                    Bin::LShr,
                    Bin::UDiv,
                    Bin::URem,
                ];
                let op = OPS[self.r.below(OPS.len() as u64) as usize];
                let (x, y) = (self.pick(pool), self.pick(pool));
                let v = self.m.bin(b, op, x, y);
                pool.push(v);
            }
            2 | 3 => {
                // `new = c ? x : old`, as the lowering guards a lane's write
                let c = self.cond(b, pool, conds);
                let (x, old) = (self.pick(pool), self.pick(pool));
                let v = self.m.select(b, c, x, old);
                pool.push(v);
            }
            4 => {
                let v = self.float_bits(b, pool);
                pool.push(v);
            }
            5 => {
                // a select of float bits, read as a float
                let c = self.cond(b, pool, conds);
                let (x, y) = (self.float_bits(b, pool), self.float_bits(b, pool));
                let s = self.m.select(b, c, x, y);
                let f = self.m.cast(b, Cast::Bitcast, s, self.f32t);
                let k = self.m.f32(0x3f80_0000);
                let g = self.m.bin(b, Bin::Mul, f, k);
                let v = self.m.cast(b, Cast::Bitcast, g, self.i32t);
                pool.push(v);
            }
            6 => {
                let x = self.pick(pool);
                self.store(b, x);
            }
            7 => {
                // other lanes' reads of a guarded value
                let c = self.cond(b, pool, conds);
                let (x, y) = (self.pick(pool), self.pick(pool));
                let s = self.m.select(b, c, x, y);
                let k = self.m.i32(118);
                let w = if self.r.below(2) == 0 {
                    self.m.call(b, self.wave, vec![k, s])
                } else {
                    let lane = self.m.i32(self.r.below(4) as u32);
                    self.m.call(b, self.quad, vec![k, s, lane])
                };
                let v = self.m.select(b, c, w, x);
                pool.push(v);
            }
            8 if self.r.below(2) == 0 => {
                // a division whose divisor is made safe where it is read
                let c = self.cond(b, pool, conds);
                let (x, d, old) = (self.pick(pool), self.pick(pool), self.pick(pool));
                let one = self.m.i32(1);
                let safe = self.m.select(b, c, d, one);
                let op = if self.r.below(2) == 0 { Bin::UDiv } else { Bin::URem };
                let q = self.m.bin(b, op, x, safe);
                let v = self.m.select(b, c, q, old);
                pool.push(v);
            }
            8 => {
                let (x, y) = (self.pick(pool), self.pick(pool));
                let op = self.m.i32(39 + self.r.below(2) as u32);
                let v = self.m.call(b, self.minmax, vec![op, x, y]);
                pool.push(v);
            }
            _ => {
                let c = self.cond(b, pool, conds);
                let (x, y) = (self.pick(pool), self.pick(pool));
                let inner = self.m.select(b, c, x, y);
                let one = self.m.i32(1);
                let z = self.m.bin(b, Bin::Add, inner, one);
                let d = self.cond(b, pool, conds);
                let old = self.pick(pool);
                let v = self.m.select(b, d, z, old);
                pool.push(v);
            }
        }
    }

    /// Code from block `b` on; returns the block it ends in.
    fn region(&mut self, mut b: usize, pool: &mut Vec<V>, conds: &mut Vec<V>, depth: u32) -> usize {
        let items = 1 + self.r.below(5);
        for _ in 0..items {
            match self.r.below(if depth > 3 { 2 } else { 7 }) {
                0 | 1 => self.item(b, pool, conds),
                2 | 3 => {
                    // if / else on a condition the code behind may guard with again
                    let c = self.cond(b, pool, conds);
                    let (t, f, j) = (self.m.new_block(), self.m.new_block(), self.m.new_block());
                    self.m.terminate(b, Term::CondBr(c, t, f));
                    let (mut tp, mut tc) = (pool.clone(), conds.clone());
                    let te = if self.r.below(4) == 0 {
                        t
                    } else {
                        self.region(t, &mut tp, &mut tc, depth + 1)
                    };
                    self.m.terminate(te, Term::Br(j));
                    let (mut fp, mut fc) = (pool.clone(), conds.clone());
                    let fe = if self.r.below(3) == 0 {
                        f
                    } else {
                        self.region(f, &mut fp, &mut fc, depth + 1)
                    };
                    self.m.terminate(fe, Term::Br(j));
                    if self.r.below(3) != 0 {
                        let phi = self.m.phi(j, self.i32t);
                        let (x, y) = (*tp.last().unwrap(), *fp.last().unwrap());
                        self.m.set_phi(phi, vec![(x, te), (y, fe)]);
                        pool.push(phi);
                    }
                    b = j;
                }
                4 => {
                    // a branch both of whose ways go to one block, or none
                    let j = self.m.new_block();
                    if self.r.below(2) == 0 {
                        let c = self.cond(b, pool, conds);
                        self.m.terminate(b, Term::CondBr(c, j, j));
                    } else {
                        self.m.terminate(b, Term::Br(j));
                    }
                    if self.r.below(2) == 0 {
                        let phi = self.m.phi(j, self.i32t);
                        let x = self.pick(pool);
                        let from = b;
                        let n = if matches!(self.m.blocks[b].term, Some(Term::CondBr(..))) { 2 } else { 1 };
                        self.m.set_phi(phi, vec![(x, from); n]);
                        pool.push(phi);
                    }
                    b = j;
                }
                _ => {
                    // a loop of up to 3 rounds carrying float bits in an i32 join
                    let (h, x) = (self.m.new_block(), self.m.new_block());
                    self.m.terminate(b, Term::Br(h));
                    let i = self.m.phi(h, self.i32t);
                    let acc = self.m.phi(h, self.i32t);
                    // a join read under a guard made in the loop, and given
                    // round the loop a value guarded the same way
                    let g = self.m.phi(h, self.i32t);
                    let mut lp = pool.clone();
                    let mut lc = conds.clone();
                    lp.push(i);
                    let af = self.m.cast(h, Cast::Bitcast, acc, self.f32t);
                    let k = self.m.f32(FLOAT_BITS[self.r.below(FLOAT_BITS.len() as u64) as usize]);
                    let nf = self.m.bin(h, Bin::Add, af, k);
                    let body_end = self.region(h, &mut lp, &mut lc, depth + 1);
                    let next_acc = if self.r.below(3) == 0 {
                        let c = self.cond(body_end, &lp, &mut lc);
                        let a2 = self.m.cast(body_end, Cast::Bitcast, nf, self.i32t);
                        self.m.select(body_end, c, a2, acc)
                    } else {
                        self.m.cast(body_end, Cast::Bitcast, nf, self.i32t)
                    };
                    let lim2 = self.m.i32(self.r.below(3) as u32);
                    let p = [pred::IULT, pred::EQ, pred::NE][self.r.below(3) as usize];
                    let cb = self.m.cmp(body_end, p, i, lim2);
                    let old = self.pick(&lp);
                    let seen = self.m.select(body_end, cb, g, old);
                    self.store(body_end, seen);
                    let (z, w) = (self.pick(&lp), self.pick(&lp));
                    let g_next = self.m.select(body_end, cb, z, w);
                    let one = self.m.i32(1);
                    let next = self.m.bin(body_end, Bin::Add, i, one);
                    let lim = self.m.i32(1 + self.r.below(3) as u32);
                    let c = self.m.cmp(body_end, pred::IULT, next, lim);
                    self.m.terminate(body_end, Term::CondBr(c, h, x));
                    let zero = self.m.i32(0);
                    let init = self.float_bits(b, pool);
                    self.m.set_phi(i, vec![(zero, b), (next, body_end)]);
                    self.m.set_phi(acc, vec![(init, b), (next_acc, body_end)]);
                    let g_init = self.pick(pool);
                    self.m.set_phi(g, vec![(g_init, b), (g_next, body_end)]);
                    let out = self.m.cast(x, Cast::Bitcast, acc, self.f32t);
                    let two = self.m.f32(0x4000_0000);
                    let out = self.m.bin(x, Bin::Mul, out, two);
                    let out = self.m.cast(x, Cast::Bitcast, out, self.i32t);
                    pool.push(out);
                    b = x;
                }
            }
        }
        b
    }

    fn program(seed: u64) -> Module {
        let mut g = Gen::new(seed);
        let mut pool: Vec<V> = (0..4).map(|_| g.read(0)).collect();
        let mut conds = Vec::new();
        let end = g.region(0, &mut pool, &mut conds, 0);
        for k in 0..3.min(pool.len()) {
            let v = pool[pool.len() - 1 - k];
            g.store(end, v);
        }
        g.m.terminate(end, Term::Ret);
        g.m
    }
}

fn count(m: &Module) -> (usize, usize) {
    let reached = m.reached();
    let blocks = reached.iter().filter(|&&r| r).count();
    let insts = (0..m.blocks.len())
        .filter(|&b| reached[b])
        .map(|b| m.blocks[b].phis.len() + m.blocks[b].body.len())
        .sum();
    (insts, blocks)
}

/// The record of `y` is that of `x`, but for blocks entered, which merging
/// blocks only lowers; `x` cut short by the limit has made a start of
/// what `y` did.
pub(super) fn same_effects(x: &Record, y: &Record) -> Result<(), String> {
    if y.blocks > x.blocks {
        return Err(format!("blocks entered {} -> {}", x.blocks, y.blocks));
    }
    if x.finished {
        if !y.finished {
            return Err("no longer finishes".into());
        }
        if x.effects != y.effects {
            let k = x
                .effects
                .iter()
                .zip(&y.effects)
                .position(|(p, q)| p != q)
                .unwrap_or(x.effects.len().min(y.effects.len()));
            return Err(format!("effect {k} differs"));
        }
    } else if !y.effects.starts_with(&x.effects[..x.effects.len().saturating_sub(1)]) {
        // (an unfinished run's last record is its memory where it stopped)
        return Err("effects of an unfinished run differ".into());
    }
    // every call reading other lanes that is left is passed what it was
    let kept: std::collections::HashSet<u32> = y.lanes.iter().map(|l| l.0).collect();
    let xs: Vec<_> = x.lanes.iter().filter(|l| kept.contains(&l.0)).collect();
    let ys: Vec<_> = y.lanes.iter().collect();
    let same = if x.finished { xs == ys } else { ys.starts_with(&xs) };
    if !same {
        return Err("a call reading other lanes is passed something else".into());
    }
    // no division by zero that was not there (one left out is fine)
    let mut left = x.zero_divisions.clone();
    for d in &y.zero_divisions {
        match left.iter().position(|e| e == d) {
            Some(k) => {
                left.swap_remove(k);
            }
            None if x.finished => return Err(format!("%{d} now divides by zero")),
            None => {}
        }
    }
    Ok(())
}

#[test]
fn cfg_programs_compute_the_same() {
    let (mut before, mut after, mut blocks_before, mut blocks_after) = (0, 0, 0, 0);
    let mut fewer = 0;
    for seed in 0..1500u64 {
        let original = Gen::program(seed);
        check_dominance(&original).unwrap_or_else(|e| panic!("program {seed} (made): {e}"));
        let mut without = Gen::program(seed);
        without.optimise(MODULE & !CFG);
        let mut with = Gen::program(seed);
        with.optimise(MODULE);
        check_dominance(&with).unwrap_or_else(|e| panic!("program {seed}: {e}"));
        for s in 0..16 {
            let x = run(&original, s, 4000);
            same_effects(&x, &run(&with, s, 4000))
                .unwrap_or_else(|e| panic!("program {seed}: seed {s}: {e}"));
            same_effects(&run(&without, s, 4000), &run(&with, s, 4000))
                .unwrap_or_else(|e| panic!("program {seed} (vs without): seed {s}: {e}"));
        }
        let (a, ba) = count(&without);
        let (b, bb) = count(&with);
        fewer += usize::from(b < a);
        before += a;
        after += b;
        blocks_before += ba;
        blocks_after += bb;
        let _ = with.write();
    }
    eprintln!(
        "instructions {before} -> {after}, blocks {blocks_before} -> {blocks_after}; fewer in {fewer} of 1500"
    );
    assert!(fewer > 300);
}


/// A program of guarded runs as the lowering writes a body a console compiler ran with EXEC
/// cleared: under one condition (either way round), work whose results are selected against
/// the registers' old values, later work reading those selects, now and then a value read
/// after the run or by a store inside it, other work in between, and a join after.
fn guarded_program(seed: u64) -> Module {
    let mut g = Gen::new(seed ^ 0x6a09_e667_f3bc_c908);
    let mut pool: Vec<V> = (0..4).map(|_| g.read(0)).collect();
    let mut conds = Vec::new();
    let mut b = 0;
    const OPS: [Bin; 6] = [Bin::Add, Bin::Sub, Bin::Mul, Bin::Xor, Bin::And, Bin::UDiv];
    for _ in 0..1 + g.r.below(3) {
        let c = g.cond(b, &pool, &mut conds);
        let when = g.r.below(2) == 0;
        for _ in 0..4 + g.r.below(12) {
            match g.r.below(10) {
                0 => {
                    let x = g.pick(&pool);
                    g.store(b, x);
                }
                1 => {
                    let (x, y) = (g.pick(&pool), g.pick(&pool));
                    let v = g.m.bin(b, Bin::Add, x, y);
                    pool.push(v);
                }
                _ => {
                    let op = OPS[g.r.below(OPS.len() as u64) as usize];
                    let (x, y) = (g.pick(&pool), g.pick(&pool));
                    let v = g.m.bin(b, op, x, y);
                    let old = g.pick(&pool);
                    let s = if when { g.m.select(b, c, v, old) } else { g.m.select(b, c, old, v) };
                    pool.push(s);
                    if g.r.below(8) == 0 {
                        pool.push(v);
                    }
                }
            }
        }
        if g.r.below(2) == 0 {
            let (t, j) = (g.m.new_block(), g.m.new_block());
            let d = g.cond(b, &pool, &mut conds);
            g.m.terminate(b, Term::CondBr(d, t, j));
            let x = g.pick(&pool);
            let y = g.m.bin(t, Bin::Add, x, x);
            g.m.terminate(t, Term::Br(j));
            let phi = g.m.phi(j, g.i32t);
            let z = g.pick(&pool);
            g.m.set_phi(phi, vec![(y, t), (z, b)]);
            pool.push(phi);
            b = j;
        }
    }
    for k in 0..4.min(pool.len()) {
        let v = pool[pool.len() - 1 - k];
        g.store(b, v);
    }
    g.m.terminate(b, Term::Ret);
    g.m
}

/// [`GUARD_REGIONS`]: the module with guarded runs as branches does what it did with them in
/// line (the same effects in the same order, the same arguments to every call reading other
/// lanes, finishing alike), keeps every value made before it is read, and makes regions.
#[test]
fn guarded_runs_as_branches_compute_the_same() {
    let (mut made, mut selects_before, mut selects_after) = (0, 0, 0);
    let selects = |m: &Module| {
        let reached = m.reached();
        (0..m.blocks.len())
            .filter(|&b| reached[b])
            .flat_map(|b| m.blocks[b].body.iter())
            .filter(|&&i| matches!(m.insts[i as usize].op, super::Op::Select(..)))
            .count()
    };
    for seed in 0..1500u64 {
        let original = guarded_program(seed);
        check_dominance(&original).unwrap_or_else(|e| panic!("program {seed} (made): {e}"));
        let mut without = guarded_program(seed);
        without.optimise(MODULE);
        let mut with = guarded_program(seed);
        with.optimise(MODULE | GUARD_REGIONS);
        check_dominance(&with).unwrap_or_else(|e| panic!("program {seed}: {e}"));
        for s in 0..32 {
            let y = run(&with, s, 4000);
            for x in [run(&original, s, 4000), run(&without, s, 4000)] {
                assert_eq!(x.finished, y.finished, "program {seed}: seed {s}: finishing");
                assert_eq!(x.effects, y.effects, "program {seed}: seed {s}: effects");
                let lanes = |r: &Record| r.lanes.iter().map(|l| l.1.clone()).collect::<Vec<_>>();
                assert_eq!(lanes(&x), lanes(&y), "program {seed}: seed {s}: lane reads");
            }
        }
        let (a, b) = (selects(&without), selects(&with));
        made += usize::from(count(&with).1 > count(&without).1);
        selects_before += a;
        selects_after += b;
        let _ = with.write();
    }
    eprintln!("regions in {made} of 1500 programs; selects {selects_before} -> {selects_after}");
    assert!(made > 300, "{made}");
}
