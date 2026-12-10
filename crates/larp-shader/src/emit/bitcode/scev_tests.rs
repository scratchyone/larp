//! [`super::opt::SCEV`]: the clean-up with it computes what the module
//! computed without it, on random loops shaped like the lowering's: a
//! title counter of random start and step (wrapping ones and signed
//! compares among them) leaving the loop by a compare with a constant,
//! alone or with a condition read from memory (through `or`, `and`,
//! `select` and `xor true`), in the header or in a block not every pass
//! goes through, beside the lowering's own pass counter with its limit, a
//! second counter that is sometimes the same recurrence, and selects on
//! compares of the counters with constants.

use super::interp::{Record, check_dominance, run_narrow};
use super::opt::{MODULE, SCEV};
use super::{Attr, Bin, Module, Term, Ty, V, pred};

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
    fn of<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len() as u64) as usize]
    }
}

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

struct Gen {
    m: Module,
    i32t: Ty,
    reads: V,
    writes: V,
    n: u32,
}

impl Gen {
    fn new() -> Gen {
        let mut m = Module::default();
        let i32t = m.int(32);
        m.int(1);
        let void = m.void();
        let t3 = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(t3);
        let reads = m.function("dx.op.bufferLoad.i32", t3, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", t3, Some(Attr::NoUnwind), false);
        let main_t = m.func_ty(void, vec![]);
        m.ptr(main_t);
        m.function("main", main_t, None, true);
        m.new_block();
        Gen { m, i32t, reads, writes, n: 0 }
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

    fn k(&mut self, x: u32) -> V {
        self.m.i32(x)
    }
}

/// One counted loop: see the module documentation. `exit_in_header`:
/// the title's compare decides in the header (every pass goes through it);
/// otherwise in a block only some passes reach.
fn program(seed: u64) -> Module {
    let mut r = Rng(seed);
    let mut g = Gen::new();
    let entry = 0;
    let header = g.m.new_block();
    let side = g.m.new_block();
    let latch = g.m.new_block();
    let abort = g.m.new_block();
    let exit = g.m.new_block();
    let nested = r.below(3) == 0;
    let (pre, inner, latch2) = if nested {
        (g.m.new_block(), g.m.new_block(), g.m.new_block())
    } else {
        (latch, latch, latch)
    };
    let x0 = g.read(entry);
    g.m.terminate(entry, Term::Br(header));

    let i32t = g.i32t;
    let count = g.m.phi(header, i32t);
    let title = g.m.phi(header, i32t);
    let other = g.m.phi(header, i32t);
    let acc = g.m.phi(header, i32t);
    let start = r.of(&[0u32, 1, 5, 0x7fff_fffe, 0xffff_fffc, 0x8000_0000, 100]);
    let step = r.of(&[1u32, 1, 2, 3, 4, 0xffff_ffff, 0x4000_0000, 7]);
    let (o_start, o_step) = if r.below(2) == 0 {
        (start, step)
    } else {
        (r.of(&[0u32, 1, start]), r.of(&[1u32, step, 2]))
    };

    // selects on compares of the counters with constants
    let mut a = acc;
    for _ in 0..r.below(4) {
        let iv = r.of(&[count, title, other]);
        let off = r.of(&[0u32, 1, 2, 0xffff_ffff]);
        let x = if off == 0 {
            iv
        } else {
            let o = g.k(off);
            g.m.bin(header, Bin::Add, iv, o)
        };
        let kk = r.of(&[0u32, 2, 3, 7, 8, 255, 256, 0x7fff_ffff, 0x8000_0000]);
        let kv = g.k(kk);
        let p = r.of(&PREDS);
        let c = if r.below(2) == 0 { g.m.cmp(header, p, x, kv) } else { g.m.cmp(header, p, kv, x) };
        let one = g.k(r.below(5) as u32 + 1);
        let bumped = g.m.bin(header, Bin::Add, a, one);
        a = g.m.select(header, c, bumped, a);
    }
    let kstep = g.k(step);
    let next = g.m.bin(header, Bin::Add, title, kstep);
    let tk = g.k(r.of(&[0u32, 3, 7, 8, 16, 0x8000_0002, 0xffff_fff0]));
    let tp = r.of(&PREDS);
    let tcmp = if r.below(2) == 0 {
        g.m.cmp(header, tp, next, tk)
    } else {
        g.m.cmp(header, tp, title, tk)
    };
    let data = g.read(header);
    let zero = g.k(0);
    let dcmp = g.m.cmp(header, pred::EQ, data, zero);
    let exit_in_header = r.below(4) != 0;
    let at = if exit_in_header { header } else { side };
    if !exit_in_header {
        // only passes whose read is odd come by here
        let one = g.k(1);
        let low = g.m.bin(header, Bin::And, data, one);
        let odd = g.m.cmp(header, pred::NE, low, zero);
        g.m.terminate(header, Term::CondBr(odd, side, pre));
    }
    // the condition that leaves, and whether its truth leaves
    let t = g.m.bool(true);
    let f = g.m.bool(false);
    let (cond, leave_on) = match r.below(6) {
        0 => (tcmp, true),
        1 => (tcmp, false),
        2 => (g.m.bin(at, Bin::Or, tcmp, dcmp), true),
        3 => (g.m.bin(at, Bin::And, tcmp, dcmp), false),
        4 => {
            let n = g.m.bin(at, Bin::Xor, tcmp, t);
            (g.m.select(at, n, f, dcmp), false)
        }
        _ => (g.m.select(at, tcmp, t, dcmp), true),
    };
    let (yes, no) = if leave_on { (exit, pre) } else { (pre, exit) };
    if exit_in_header {
        g.m.terminate(header, Term::CondBr(cond, yes, no));
    } else {
        g.m.terminate(side, Term::CondBr(cond, yes, no));
    }

    if r.below(2) == 0 {
        g.store(latch, a);
    }
    if nested {
        // an inner loop between the outer's exit test and its latch: its
        // own counter and limit, a count of its own, and selects on
        // compares of the outer counters with constants
        let ih = inner;
        let il = g.m.new_block();
        g.m.terminate(pre, Term::Br(ih));
        let c2 = g.m.phi(ih, i32t);
        let j = g.m.phi(ih, i32t);
        let acc2 = g.m.phi(ih, i32t);
        let iv = r.of(&[count, title, other]);
        let kv = g.k(r.of(&[1u32, 2, 3, 7, 8, 0x8000_0000]));
        let p = r.of(&PREDS);
        let c = g.m.cmp(ih, p, iv, kv);
        let three = g.k(3);
        let bumped = g.m.bin(ih, Bin::Add, acc2, three);
        let a2 = g.m.select(ih, c, bumped, acc2);
        let one = g.k(1);
        let jn = g.m.bin(ih, Bin::Add, j, one);
        let jk = g.k(r.of(&[2u32, 3, 5]));
        let jd = g.m.cmp(ih, pred::IUGE, jn, jk);
        g.m.terminate(ih, Term::CondBr(jd, latch2, il));
        let c2n = g.m.bin(il, Bin::Add, c2, one);
        let lim2 = g.k(r.of(&[2u32, 4, 256]));
        let over2 = g.m.cmp(il, pred::IUGE, c2n, lim2);
        g.m.terminate(il, Term::CondBr(over2, abort, ih));
        let zero = g.k(0);
        g.m.set_phi(c2, vec![(zero, pre), (c2n, il)]);
        g.m.set_phi(j, vec![(zero, pre), (jn, il)]);
        g.m.set_phi(acc2, vec![(a, pre), (a2, il)]);
        g.store(latch2, a2);
        g.m.terminate(latch2, Term::Br(latch));
    }
    let one = g.k(1);
    let count_next = g.m.bin(latch, Bin::Add, count, one);
    let ko = g.k(o_step);
    let other_next = g.m.bin(latch, Bin::Add, other, ko);
    let limit = g.k(r.of(&[3u32, 8, 64, 300]));
    let (cap, stop_on) = if r.below(2) == 0 {
        (g.m.cmp(latch, pred::IUGE, count_next, limit), true)
    } else {
        (g.m.cmp(latch, pred::IULT, count_next, limit), false)
    };
    let (yes, no) = if stop_on { (abort, header) } else { (header, abort) };
    g.m.terminate(latch, Term::CondBr(cap, yes, no));

    let ss = g.k(start);
    let os = g.k(o_start);
    let mut title_in = vec![(ss, entry), (next, latch)];
    if r.below(2) == 0 {
        title_in.reverse();
    }
    g.m.set_phi(count, vec![(zero, entry), (count_next, latch)]);
    g.m.set_phi(title, title_in);
    g.m.set_phi(other, vec![(os, entry), (other_next, latch)]);
    g.m.set_phi(acc, vec![(x0, entry), (a, latch)]);

    let marker = g.k(0xdead);
    g.store(abort, marker);
    g.store(abort, other);
    g.m.terminate(abort, Term::Ret);
    g.store(exit, a);
    g.store(exit, title);
    g.store(exit, other);
    g.store(exit, count);
    g.m.terminate(exit, Term::Ret);
    g.m
}

fn same(x: &Record, y: &Record) -> Result<(), String> {
    super::cfg_tests::same_effects(x, y)
}

fn size(m: &Module) -> (usize, usize) {
    let reached = m.reached();
    let blocks = reached.iter().filter(|&&r| r).count();
    let insts = (0..m.blocks.len())
        .filter(|&b| reached[b])
        .map(|b| m.blocks[b].phis.len() + m.blocks[b].body.len())
        .sum();
    (insts, blocks)
}

#[test]
fn scev_programs_compute_the_same() {
    let (mut before, mut after, mut fewer, mut blocks_gone) = (0, 0, 0, 0);
    for seed in 0..2500u64 {
        let original = program(seed);
        check_dominance(&original).unwrap_or_else(|e| panic!("program {seed} (made): {e}"));
        let mut without = program(seed);
        without.optimise(MODULE & !SCEV);
        let mut with = program(seed);
        with.optimise(MODULE);
        check_dominance(&with).unwrap_or_else(|e| panic!("program {seed}: {e}"));
        for s in 0..8 {
            for narrow in [0xf, !0] {
                let x = run_narrow(&original, s, 4000, narrow);
                same(&x, &run_narrow(&with, s, 4000, narrow))
                    .unwrap_or_else(|e| panic!("program {seed}: seed {s}: {e}"));
                same(&run_narrow(&without, s, 4000, narrow), &run_narrow(&with, s, 4000, narrow))
                    .unwrap_or_else(|e| panic!("program {seed} (vs without): seed {s}: {e}"));
            }
        }
        let (a, ba) = size(&without);
        let (b, bb) = size(&with);
        assert!(b <= a, "program {seed}: {a} -> {b} instructions");
        fewer += usize::from(b < a);
        blocks_gone += usize::from(bb < ba);
        before += a;
        after += b;
        let _ = with.write();
    }
    eprintln!("instructions {before} -> {after}; fewer in {fewer} of 2500, fewer blocks in {blocks_gone}");
    assert!(fewer > 800, "{fewer}");
    assert!(blocks_gone > 100, "{blocks_gone}");
}

/// The lowering's counter beside a title counter of the same start and
/// step, the loop left when the title's count meets a value read: the
/// header's join for the counter, and its add, go.
fn twin_counters() -> (Module, usize) {
    let mut g = Gen::new();
    let (header, latch, abort, exit) = (g.m.new_block(), g.m.new_block(), g.m.new_block(), g.m.new_block());
    g.m.terminate(0, Term::Br(header));
    let i32t = g.i32t;
    let count = g.m.phi(header, i32t);
    let title = g.m.phi(header, i32t);
    let one = g.k(1);
    let next = g.m.bin(header, Bin::Add, title, one);
    let n = g.read(header);
    let done = g.m.cmp(header, pred::EQ, next, n);
    g.m.terminate(header, Term::CondBr(done, exit, latch));
    let cnext = g.m.bin(latch, Bin::Add, count, one);
    let limit = g.k(256);
    let over = g.m.cmp(latch, pred::IUGE, cnext, limit);
    g.m.terminate(latch, Term::CondBr(over, abort, header));
    let zero = g.k(0);
    g.m.set_phi(count, vec![(zero, 0), (cnext, latch)]);
    g.m.set_phi(title, vec![(zero, 0), (next, latch)]);
    let marker = g.k(0xdead);
    g.store(abort, marker);
    g.m.terminate(abort, Term::Ret);
    g.store(exit, title);
    g.m.terminate(exit, Term::Ret);
    (g.m, header)
}

#[test]
fn scev_makes_the_loop_counter_the_titles_count() {
    let (original, header) = twin_counters();
    let (mut without, _) = twin_counters();
    without.optimise(MODULE & !SCEV);
    let (mut with, _) = twin_counters();
    with.optimise(MODULE);
    let joins = |m: &Module| m.blocks[header].phis.len();
    assert_eq!(joins(&without), 2);
    assert_eq!(joins(&with), 1);
    assert!(size(&with).0 < size(&without).0);
    for s in 0..2000 {
        for narrow in [0x3ff, !0] {
            same(&run_narrow(&original, s, 4000, narrow), &run_narrow(&with, s, 4000, narrow))
                .unwrap_or_else(|e| panic!("seed {s}: {e}"));
        }
    }
}

/// A title loop of at most 8 passes (`t + 1 > 7` leaves, through a
/// `select` with a value read) beside the lowering's limit `limit`.
fn bounded(limit: u32) -> (Module, usize) {
    let mut g = Gen::new();
    let (header, latch, abort, exit) = (g.m.new_block(), g.m.new_block(), g.m.new_block(), g.m.new_block());
    g.m.terminate(0, Term::Br(header));
    let i32t = g.i32t;
    let count = g.m.phi(header, i32t);
    let title = g.m.phi(header, i32t);
    let one = g.k(1);
    let next = g.m.bin(header, Bin::Add, title, one);
    let seven = g.k(7);
    let past = g.m.cmp(header, pred::IUGT, next, seven);
    let d = g.read(header);
    let zero = g.k(0);
    let more = g.m.cmp(header, pred::NE, d, zero);
    let f = g.m.bool(false);
    let stay = g.m.select(header, past, f, more);
    g.m.terminate(header, Term::CondBr(stay, latch, exit));
    let cnext = g.m.bin(latch, Bin::Add, count, one);
    let lim = g.k(limit);
    let under = g.m.cmp(latch, pred::IULT, cnext, lim);
    g.m.terminate(latch, Term::CondBr(under, header, abort));
    g.m.set_phi(count, vec![(zero, 0), (cnext, latch)]);
    g.m.set_phi(title, vec![(zero, 0), (next, latch)]);
    let marker = g.k(0xdead);
    g.store(abort, marker);
    g.m.terminate(abort, Term::Ret);
    g.store(exit, title);
    g.m.terminate(exit, Term::Ret);
    (g.m, abort)
}

/// The limit goes (with its counter and the block it leaves to) where the
/// title's count leaves first: at 256 and at 8 (the pass that would meet
/// 8 leaves by the title's compare first), not at 7.
#[test]
fn scev_drops_a_limit_the_titles_count_meets_first() {
    for (limit, gone) in [(256u32, true), (8, true), (7, false)] {
        let (original, abort) = bounded(limit);
        let (mut with, _) = bounded(limit);
        with.optimise(MODULE);
        let (mut without, _) = bounded(limit);
        without.optimise(MODULE & !SCEV);
        assert!(without.reached()[abort], "limit {limit}");
        assert_eq!(!with.reached()[abort], gone, "limit {limit}");
        for s in 0..2000 {
            for narrow in [0x1, 0xf, !0] {
                same(&run_narrow(&original, s, 4000, narrow), &run_narrow(&with, s, 4000, narrow))
                    .unwrap_or_else(|e| panic!("limit {limit}: seed {s}: {e}"));
            }
        }
    }
}
