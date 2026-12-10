//! [`super::opt::HOIST`]: the clean-up with it computes what the module
//! computed without it, on random programs made of what the lowering
//! emits (reads of the lists of view slots, the handles made from them,
//! guarded stores, branches, loops), and on translations already made
//! (`LARP_LL_DIR`, ignored by default).

use super::interp::{check_dominance, run};
use super::opt::{CFG, HOIST, LIVE_RANGE, MODULE, MS_PS_REMAT, MS_PS_UNIFORM};
use super::{Attr, Bin, Module, Term, Ty, V, pred};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_TABLES};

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

struct Gen {
    m: Module,
    r: Rng,
    i32t: Ty,
    f32t: Ty,
    tables: V,
    uav: V,
    user: Vec<V>,
    f_heap: V,
    f_ann: V,
    f_raw: V,
    f_min: V,
    f_store: V,
    f_wave: V,
    props: V,
    loops: u32,
}

impl Gen {
    fn new(seed: u64) -> Gen {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i1 = m.int(1);
        let f32t = m.float();
        let void = m.void();
        let i8p = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let bind_t = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_t = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let cbret = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let main_t = m.func_ty(void, vec![]);
        m.ptr(main_t);
        m.function("main", main_t, None, true);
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
        let f_raw = m.function("dx.op.rawBufferLoad.f32", t, Some(Attr::ReadOnly), false);
        let t = m.func_ty(handle, vec![i32t, i32t, i1, i1]);
        let f_heap = m.function("dx.op.createHandleFromHeap", t, Some(Attr::ReadNone), false);
        let t = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let f_min = m.function("dx.op.binary.i32", t, Some(Attr::ReadNone), false);
        let t = m.func_ty(cbret, vec![i32t, handle, i32t]);
        let f_cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            t,
            Some(Attr::ReadOnly),
            false,
        );
        let t = m.func_ty(
            void,
            vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t],
        );
        let f_store = m.function("dx.op.rawBufferStore.i32", t, Some(Attr::NoUnwind), false);
        let t = m.func_ty(i32t, vec![i32t, i32t]);
        let f_wave = m.function(
            "dx.op.waveReadLaneFirst.i32",
            t,
            Some(Attr::NoUnwind),
            false,
        );
        let e = m.new_block();
        let mk_bind = |m: &mut Module, slot: u32, space: u32, class: u8| {
            let f = [m.i32(slot), m.i32(slot), m.i32(space), m.i8(class)];
            let b = m.aggregate(bind_t, &f);
            let (k, s, n) = (m.i32(217), m.i32(slot), m.bool(false));
            m.call(e, f_bind, vec![k, b, s, n])
        };
        let p = [m.i32(11), m.i32(0)];
        let props = m.aggregate(props_t, &p);
        let tb = mk_bind(&mut m, u32::from(SLOT_TABLES), ROOT_CBV_SPACE, 0);
        let k = m.i32(216);
        let tables = m.call(e, f_ann, vec![k, tb, props]);
        let ub = mk_bind(&mut m, 0, 0, 2);
        let cp = [m.i32(13), m.i32(32)];
        let cprops = m.aggregate(props_t, &cp);
        let ud = m.call(e, f_ann, vec![k, ub, cprops]);
        let (k59, row) = (m.i32(59), m.i32(0));
        let row0 = m.call(e, f_cb, vec![k59, ud, row]);
        let user = (0..4).map(|n| m.extract(e, row0, n)).collect();
        let (k218, slot, f, f2) = (m.i32(218), m.i32(7), m.bool(false), m.bool(false));
        let uh = m.call(e, f_heap, vec![k218, slot, f, f2]);
        let up = [m.i32(11 | 0x1000), m.i32(0)];
        let uprops = m.aggregate(props_t, &up);
        let uav = m.call(e, f_ann, vec![k, uh, uprops]);
        Gen {
            m,
            r: Rng(seed),
            i32t,
            f32t,
            tables,
            uav,
            user,
            f_heap,
            f_ann,
            f_raw,
            f_min,
            f_store,
            f_wave,
            props,
            loops: 0,
        }
    }

    fn pick(&mut self, pool: &[V]) -> V {
        pool[self.r.below(pool.len() as u64) as usize]
    }

    /// The chain the lowering makes for a view read through a table
    /// (`Lower::heap_slot`, `Shader::heap_handle`), then a read of the view.
    fn table_view(&mut self, b: usize, pool: &mut Vec<V>) {
        let m = &mut self.m;
        let u = self.user[self.r.below(2) as usize];
        let k = m.i32(32 * self.r.below(5) as u32);
        let addr = m.bin(b, Bin::Add, u, k);
        let five = m.i32(5);
        let idx = m.bin(b, Bin::LShr, addr, five);
        let two = m.i32(2);
        let byte = m.bin(b, Bin::Shl, idx, two);
        let (k40, most) = (m.i32(40), m.i32(2147483584));
        let byte = m.call(b, self.f_min, vec![k40, byte, most]);
        let (k139, iu, one, four) = (m.i32(139), m.undef(self.i32t), m.i8(1), m.i32(4));
        let r = m.call(b, self.f_raw, vec![k139, self.tables, byte, iu, one, four]);
        let f = m.extract(b, r, 0);
        let slot = m.cast(b, super::Cast::Bitcast, f, self.i32t);
        let lim = m.i32(999999);
        let slot = m.call(b, self.f_min, vec![k40, slot, lim]);
        let (k218, s, n) = (m.i32(218), m.bool(false), m.bool(false));
        let h = m.call(b, self.f_heap, vec![k218, slot, s, n]);
        let k216 = m.i32(216);
        let h = m.call(b, self.f_ann, vec![k216, h, self.props]);
        let at = pool[(self.r.next() % pool.len() as u64) as usize];
        let fifteen = m.i8(15);
        let r = m.call(b, self.f_raw, vec![k139, h, at, iu, fifteen, four]);
        for c in 0..2 {
            let f = m.extract(b, r, c);
            let x = m.cast(b, super::Cast::Bitcast, f, self.i32t);
            pool.push(x);
        }
        pool.push(slot);
    }

    fn arith(&mut self, b: usize, pool: &mut Vec<V>) {
        let a = self.pick(pool);
        let c = self.pick(pool);
        let ops = [
            Bin::Add,
            Bin::Sub,
            Bin::Mul,
            Bin::And,
            Bin::Or,
            Bin::Xor,
            Bin::Shl,
            Bin::LShr,
            Bin::AShr,
            Bin::UDiv,
            Bin::URem,
        ];
        let op = ops[self.r.below(ops.len() as u64) as usize];
        let v = self.m.bin(b, op, a, c);
        pool.push(v);
        if self.r.below(4) == 0 {
            let f = self.m.cast(b, super::Cast::UiToFp, v, self.f32t);
            let g = self.m.bin(b, Bin::Mul, f, f);
            let back = self.m.cast(b, super::Cast::Bitcast, g, self.i32t);
            pool.push(back);
        }
        if self.r.below(6) == 0 {
            let k = self.m.i32(118);
            let w = self.m.call(b, self.f_wave, vec![k, v]);
            pool.push(w);
        }
    }

    /// A read of the view the program stores to.
    fn uav_read(&mut self, b: usize, pool: &mut Vec<V>) {
        let m = &mut self.m;
        let at = pool[(self.r.next() % pool.len() as u64) as usize];
        let (k139, iu, one, four) = (m.i32(139), m.undef(self.i32t), m.i8(1), m.i32(4));
        let r = m.call(b, self.f_raw, vec![k139, self.uav, at, iu, one, four]);
        let f = m.extract(b, r, 0);
        let x = m.cast(b, super::Cast::Bitcast, f, self.i32t);
        pool.push(x);
    }

    fn store(&mut self, b: usize, pool: &[V]) {
        let m = &mut self.m;
        let at = pool[(self.r.next() % pool.len() as u64) as usize];
        let x = pool[(self.r.next() % pool.len() as u64) as usize];
        let (k, iu, one, four) = (m.i32(140), m.undef(self.i32t), m.i8(1), m.i32(4));
        m.call(
            b,
            self.f_store,
            vec![k, self.uav, at, iu, x, x, x, x, one, four],
        );
    }

    /// Code from block `b` on; returns the block it ends in.
    fn region(&mut self, mut b: usize, pool: &mut Vec<V>, depth: u32) -> usize {
        let items = 1 + self.r.below(4);
        for _ in 0..items {
            match self.r.below(if depth > 3 { 3 } else { 7 }) {
                0 => self.table_view(b, pool),
                6 => {
                    self.store(b, pool);
                    self.uav_read(b, pool);
                }
                1 => self.arith(b, pool),
                2 => self.store(b, pool),
                3 | 4 => {
                    // if / else, joined
                    let a = self.pick(pool);
                    let k = self.m.i32(self.r.below(1 << 31) as u32);
                    let c = self.m.cmp(b, pred::IULT, a, k);
                    let (t, f, j) = (self.m.new_block(), self.m.new_block(), self.m.new_block());
                    self.m.terminate(b, Term::CondBr(c, t, f));
                    let mut tp = pool.clone();
                    let te = self.region(t, &mut tp, depth + 1);
                    self.m.terminate(te, Term::Br(j));
                    let mut fp = pool.clone();
                    let fe = if self.r.below(3) == 0 {
                        f
                    } else {
                        self.region(f, &mut fp, depth + 1)
                    };
                    self.m.terminate(fe, Term::Br(j));
                    let phi = self.m.phi(j, self.i32t);
                    let (x, y) = (*tp.last().unwrap(), *fp.last().unwrap());
                    self.m.set_phi(phi, vec![(x, te), (y, fe)]);
                    pool.push(phi);
                    b = j;
                }
                5 => {
                    // a loop of up to 3 rounds
                    self.loops += 1;
                    let (h, x) = (self.m.new_block(), self.m.new_block());
                    self.m.terminate(b, Term::Br(h));
                    let i = self.m.phi(h, self.i32t);
                    let acc = self.m.phi(h, self.i32t);
                    let mut lp = pool.clone();
                    lp.push(i);
                    lp.push(acc);
                    let body_end = self.region(h, &mut lp, depth + 1);
                    let one = self.m.i32(1);
                    let next = self.m.bin(body_end, Bin::Add, i, one);
                    let a = *lp.last().unwrap();
                    let acc2 = self.m.bin(body_end, Bin::Xor, acc, a);
                    let lim = self.m.i32(1 + self.r.below(3) as u32);
                    let c = self.m.cmp(body_end, pred::IULT, next, lim);
                    self.m.terminate(body_end, Term::CondBr(c, h, x));
                    let zero = self.m.i32(0);
                    let init = self.pick(pool);
                    self.m.set_phi(i, vec![(zero, b), (next, body_end)]);
                    self.m.set_phi(acc, vec![(init, b), (acc2, body_end)]);
                    pool.push(acc2);
                    b = x;
                }
                _ => unreachable!(),
            }
        }
        b
    }

    fn program(seed: u64) -> Module {
        let mut g = Gen::new(seed);
        let mut pool = g.user.clone();
        let end = g.region(0, &mut pool, 0);
        g.store(end, &pool);
        g.m.terminate(end, Term::Ret);
        g.m
    }
}

fn count(m: &Module) -> (usize, usize) {
    let reached = m.reached();
    let mut insts = 0;
    let mut tables = 0;
    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        insts += blk.phis.len() + blk.body.len();
        for &i in &blk.body {
            if let super::Op::Call(f, args) = &m.insts[i as usize].op
                && m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad")
                && args.get(1).is_some_and(|&h| m.is_slot_tables_for_tests(h))
            {
                tables += 1;
            }
        }
    }
    (insts, tables)
}

fn same_runs(a: &Module, b: &Module, seeds: u64, limit: usize) -> Result<(), String> {
    for s in 0..seeds {
        let (x, y) = (run(a, s, limit), run(b, s, limit));
        if x.blocks != y.blocks || x.finished != y.finished {
            return Err(format!("seed {s}: paths differ"));
        }
        if x.effects != y.effects {
            let k = x
                .effects
                .iter()
                .zip(&y.effects)
                .position(|(p, q)| p != q)
                .unwrap_or(x.effects.len().min(y.effects.len()));
            return Err(format!("seed {s}: effect {k} differs"));
        }
    }
    Ok(())
}

#[test]
fn hoisted_programs_compute_the_same() {
    let mut fewer = 0;
    let mut total_before = 0;
    let mut total_after = 0;
    for seed in 0..400u64 {
        let original = Gen::program(seed);
        // [`CFG`] merges blocks (fewer entered); it has its own check below
        // and in `cfg_tests`.
        let mut without = Gen::program(seed);
        // [`LIVE_RANGE`] makes values again where they are used (more
        // instructions, fewer registers); it has its own check below.
        without.optimise(MODULE & !HOIST & !CFG & !LIVE_RANGE);
        let mut with = Gen::program(seed);
        with.optimise(MODULE & !CFG & !LIVE_RANGE);
        let mut full = Gen::program(seed);
        full.optimise(MODULE);
        check_dominance(&full).unwrap_or_else(|e| panic!("program {seed}: {e}"));
        for s in 0..24 {
            super::cfg_tests::same_effects(&run(&original, s, 4000), &run(&full, s, 4000))
                .unwrap_or_else(|e| panic!("program {seed}: seed {s} (all passes): {e}"));
        }
        check_dominance(&with).unwrap_or_else(|e| panic!("program {seed}: {e}"));
        same_runs(&original, &with, 24, 4000).unwrap_or_else(|e| panic!("program {seed}: {e}"));
        same_runs(&without, &with, 24, 4000).unwrap_or_else(|e| panic!("program {seed}: {e}"));
        let (a, ta) = count(&without);
        let (b, tb) = count(&with);
        assert!(b <= a, "program {seed}: {a} instructions became {b}");
        assert!(tb <= ta);
        fewer += usize::from(tb < ta);
        total_before += ta;
        total_after += tb;
        // the bitcode writer takes it
        let _ = with.write();
    }
    eprintln!("table reads {total_before} -> {total_after}; fewer in {fewer} of 400 programs");
    assert!(fewer > 50);
}

/// Both sides of a branch read the same slot: one read, in the branching
/// block, and one handle.
#[test]
fn a_slot_read_on_both_sides_is_read_once() {
    let mut g = Gen::new(1);
    let pool0 = g.user.clone();
    let a = pool0[0];
    let k = g.m.i32(100);
    let c = g.m.cmp(0, pred::IULT, a, k);
    let (t, f, j) = (g.m.new_block(), g.m.new_block(), g.m.new_block());
    g.m.terminate(0, Term::CondBr(c, t, f));
    for side in [t, f] {
        // the same draws on both sides
        g.r = Rng(7);
        let mut p = pool0.clone();
        g.table_view(side, &mut p);
        g.store(side, &p);
        g.m.terminate(side, Term::Br(j));
    }
    g.m.terminate(j, Term::Ret);
    let original_effects: Vec<_> = (0..8).map(|s| run(&g.m, s, 100)).collect();
    let mut m = g.m;
    let (_, before) = count(&m);
    m.optimise(MODULE & !CFG);
    check_dominance(&m).unwrap();
    let (_, after) = count(&m);
    assert_eq!((before, after), (2, 1));
    let entry_tables = m.blocks[0]
        .body
        .iter()
        .filter(|&&i| matches!(&m.insts[i as usize].op, super::Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad")))
        .count();
    assert_eq!(entry_tables, 1);
    for (s, r) in original_effects.iter().enumerate() {
        let x = run(&m, s as u64, 100);
        assert_eq!(
            (&x.effects, x.blocks, x.finished),
            (&r.effects, r.blocks, r.finished)
        );
        assert!(x.steps < r.steps);
    }
}

/// A read of a view (not the lists) stays in its branch.
#[test]
fn view_reads_stay_in_their_branch() {
    let mut g = Gen::new(2);
    let pool0 = g.user.clone();
    let k = g.m.i32(100);
    let c = g.m.cmp(0, pred::IULT, pool0[1], k);
    let (t, f, j) = (g.m.new_block(), g.m.new_block(), g.m.new_block());
    g.m.terminate(0, Term::CondBr(c, t, f));
    for side in [t, f] {
        g.r = Rng(9);
        let mut p = pool0.clone();
        g.table_view(side, &mut p);
        g.store(side, &p);
        g.m.terminate(side, Term::Br(j));
    }
    g.m.terminate(j, Term::Ret);
    let mut m = g.m;
    m.optimise(MODULE & !CFG);
    let reads_in = |b: usize| {
        m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(&m.insts[i as usize].op, super::Op::Call(f, args)
                if m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad") && !m.is_slot_tables_for_tests(args[1])))
            .count()
    };
    assert_eq!((reads_in(0), reads_in(t), reads_in(f)), (0, 1, 1));
}

/// Translations already made, from `dxc -dumpbin` (`LARP_LL_DIR`: `.ll`
/// files, each next to its `.dxil` in `LARP_DXIL_DIR`); writes per shader
/// the instruction and list-read counts without and with [`HOIST`] and the
/// containers made with it to `LARP_LL_OUT`.
#[test]
#[ignore]
fn translations_compute_the_same() {
    let dir = std::env::var("LARP_LL_DIR").expect("LARP_LL_DIR");
    let dxil_dir = std::env::var("LARP_DXIL_DIR").ok();
    let out = std::env::var("LARP_LL_OUT").expect("LARP_LL_OUT");
    let seeds: u64 = std::env::var("LARP_LL_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let only = std::env::var("LARP_LL_ONLY").ok();
    // the passes of the module compared with the original (`LARP_LL_PASSES`, default MODULE)
    let passes: u64 = std::env::var("LARP_LL_PASSES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(MODULE);
    // the passes the base leaves out (`LARP_LL_BASE_OFF`, default HOIST)
    let base_off: u64 = std::env::var("LARP_LL_BASE_OFF")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(HOIST);
    std::fs::create_dir_all(&out).unwrap();
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "ll"))
        .collect();
    names.sort();
    let mut csv = String::from(
        "shader,insts_base,insts_hoist,tables_base,tables_hoist,runs,finished,status\n",
    );
    let mut bad = 0;
    for p in names {
        let stem = p.file_stem().unwrap().to_string_lossy().to_string();
        if only.as_ref().is_some_and(|o| !stem.contains(o.as_str())) {
            continue;
        }
        let text = std::fs::read_to_string(&p).unwrap();
        if !text.contains("!{!\"larp\"}") {
            csv += &format!("{stem},,,,,,,not larp's\n");
            continue;
        }
        let read = || super::ll::read(&text);
        let (original, mut base, mut new) = match (read(), read(), read()) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (Err(e), ..) => {
                csv += &format!("{stem},,,,,,,unread: {}\n", e.replace(',', ";"));
                continue;
            }
            _ => unreachable!(),
        };
        // The stage, as the lowering sets it (from the shader model).
        let stage = |k: &str| text.contains(&format!("!{{!\"{k}\", i32"));
        for m in [&mut base, &mut new] {
            m.is_compute = stage("cs") || stage("ms");
            m.is_mesh_or_pixel = stage("ms") || stage("ps");
        }
        base.optimise(passes & !base_off);
        new.optimise(passes);
        let (ib, tb) = count(&base);
        let (ih, th) = count(&new);
        let mut status = String::from("ok");
        if let Err(e) = check_dominance(&new) {
            status = format!("dominance: {e}");
        }
        let mut finished = 0;
        if status == "ok" {
            for s in 0..seeds {
                let (x, y) = (run(&original, s, 3000), run(&new, s, 3000));
                finished += usize::from(x.finished);
                // [`CFG`] merges blocks: fewer entered, and a run the limit
                // cut short may get further
                let differs = if passes & CFG != 0 {
                    super::cfg_tests::same_effects(&x, &y).err()
                } else if (x.effects != y.effects) || x.blocks != y.blocks || x.finished != y.finished {
                    Some(String::new())
                } else {
                    None
                };
                if let Some(e) = differs {
                    status = format!("seed {s} differs {e}").replace(',', ";");
                    break;
                }
            }
        }
        if status != "ok" {
            bad += 1;
        }
        if let Some(dd) = &dxil_dir {
            let src = std::path::Path::new(dd).join(format!("{stem}.dxil"));
            if let Ok(c) = std::fs::read(&src) {
                for (tag, m) in [("base", &base), ("hoist", &new)] {
                    let bytes = splice(&c, &m.write());
                    std::fs::write(
                        std::path::Path::new(&out).join(format!("{stem}.{tag}.dxil")),
                        bytes,
                    )
                    .unwrap();
                }
            }
        }
        csv += &format!("{stem},{ib},{ih},{tb},{th},{seeds},{finished},{status}\n");
    }
    std::fs::write(std::path::Path::new(&out).join("counts.csv"), csv).unwrap();
    assert_eq!(bad, 0, "see counts.csv");
}

/// Container `c` with its program's bitcode replaced by `bitcode`.
fn splice(c: &[u8], bitcode: &[u8]) -> Vec<u8> {
    let rd = |o: usize| u32::from_le_bytes(c[o..o + 4].try_into().unwrap()) as usize;
    let n = rd(28);
    let mut parts: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    for k in 0..n {
        let o = rd(32 + 4 * k);
        let fourcc: [u8; 4] = c[o..o + 4].try_into().unwrap();
        let len = rd(o + 4);
        let mut d = c[o + 8..o + 8 + len].to_vec();
        if &fourcc == b"DXIL" {
            let mut x = Vec::new();
            x.extend(&d[0..4]);
            x.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
            x.extend(&d[8..12]);
            x.extend(&d[12..16]);
            x.extend(16u32.to_le_bytes());
            x.extend((bitcode.len() as u32).to_le_bytes());
            x.extend(bitcode);
            d = x;
        }
        parts.push((fourcc, d));
    }
    let refs: Vec<(&[u8; 4], &[u8])> = parts.iter().map(|(f, d)| (f, &d[..])).collect();
    crate::emit::container::build(&refs)
}

/// [`MS_PS_REMAT`]: a mesh or pixel program with the cheap values made again
/// at their uses computes what it computed, and no point of it holds more
/// values than before.
#[test]
fn rematerialized_programs_compute_the_same_and_hold_no_more_values() {
    let mut fewer = 0;
    let mut changed = 0;
    for seed in 0..400u64 {
        let original = Gen::program(seed);
        // The same module with and without the pass (the passes before it
        // keep hash maps, so two runs of them need not agree).
        let mut with = Gen::program(seed);
        with.is_mesh_or_pixel = true;
        with.optimise(MODULE & !MS_PS_REMAT & !MS_PS_UNIFORM & !LIVE_RANGE);
        let before: Vec<_> = (0..24).map(|s| run(&with, s, 4000)).collect();
        let a = with.max_live_for_tests();
        let n = count(&with).0;
        let dump_before = dump(&with);
        with.optimise(MS_PS_REMAT);
        check_dominance(&with).unwrap_or_else(|e| panic!("program {seed}: {e}"));
        for (s, x) in before.iter().enumerate() {
            let y = run(&with, s as u64, 4000);
            if x.blocks != y.blocks || x.finished != y.finished || x.effects != y.effects {
                panic!("program {seed}: seed {s}: runs differ");
            }
            super::cfg_tests::same_effects(&run(&original, s as u64, 4000), &y)
                .unwrap_or_else(|e| panic!("program {seed}: seed {s}: {e}"));
        }
        let b = with.max_live_for_tests();
        if b > a {
            eprintln!("BEFORE\n{dump_before}\nAFTER\n{}", dump(&with));
        }
        assert!(b <= a, "program {seed}: {a} values live at once became {b}");
        fewer += usize::from(b < a);
        changed += usize::from(count(&with).0 != n);
        let _ = with.write();
    }
    eprintln!("rematerialized in {changed} of 400 programs; fewer values live at once in {fewer}");
    assert!(changed > 20);
}

/// [`LIVE_RANGE`]: a program of any stage with cheap values made again at
/// later uses and moved down to their uses computes what it computed, and
/// no point of it holds more values than before.
#[test]
fn live_range_programs_compute_the_same_and_hold_no_more_values() {
    for graphics in [false, true] {
        let mut fewer = 0;
        let mut changed = 0;
        for seed in 0..400u64 {
            let original = Gen::program(seed);
            let mut with = Gen::program(seed);
            with.is_mesh_or_pixel = graphics;
            with.optimise(MODULE & !LIVE_RANGE & !MS_PS_UNIFORM);
            let before: Vec<_> = (0..24).map(|s| run(&with, s, 4000)).collect();
            let a = with.max_live_for_tests();
            let dump_before = dump(&with);
            with.optimise(LIVE_RANGE);
            check_dominance(&with).unwrap_or_else(|e| panic!("program {seed}: {e}"));
            for (s, x) in before.iter().enumerate() {
                let y = run(&with, s as u64, 4000);
                if x.blocks != y.blocks || x.finished != y.finished || x.effects != y.effects {
                    panic!("program {seed}: seed {s}: runs differ");
                }
                super::cfg_tests::same_effects(&run(&original, s as u64, 4000), &y)
                    .unwrap_or_else(|e| panic!("program {seed}: seed {s}: {e}"));
            }
            let b = with.max_live_for_tests();
            if b > a {
                eprintln!("BEFORE\n{dump_before}\nAFTER\n{}", dump(&with));
            }
            assert!(b <= a, "program {seed}: {a} values live at once became {b}");
            fewer += usize::from(b < a);
            changed += usize::from(dump(&with) != dump_before);
            let _ = with.write();
        }
        eprintln!(
            "graphics {graphics}: changed {changed} of 400 programs; fewer values live at once in {fewer}"
        );
        assert!(changed > 20 && fewer > 0);
    }
}

fn dump(m: &Module) -> String {
    let mut out = String::new();
    for (b, blk) in m.blocks.iter().enumerate() {
        out += &format!("block {b}:\n");
        for &i in blk.phis.iter().chain(&blk.body) {
            out += &format!("  %{i} = {:?}\n", m.insts[i as usize].op);
        }
        out += &format!("  {:?}\n", blk.term);
    }
    out
}
