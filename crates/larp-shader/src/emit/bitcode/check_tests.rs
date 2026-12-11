//! The checker's own tests (`smt`, `check_bridge`, `interp`'s strict
//! semantics), on small synthetic modules: what must be proven equal, what
//! must be told apart, and what must stay unproven.

use super::check_bridge::{Diff, Plan, differential};
use super::smt::{Denorm, Smt, prove};
use super::{Attr, Bin, Module, Term, Ty, V, pred};

struct Kit {
    m: Module,
    f32t: Ty,
    i32t: Ty,
    input: V,
    output: V,
    unary: V,
    binary: V,
}

/// A pixel-like module: `main`, `loadInput.f32`, `storeOutput.f32`, and the
/// float `dx.op` classes.
fn kit() -> Kit {
    let mut m = Module::default();
    let void = m.void();
    let i32t = m.int(32);
    let i8t = m.int(8);
    let f32t = m.float();
    let main_ty = m.func_ty(void, vec![]);
    m.function("main", main_ty, None, true);
    let in_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
    let input = m.function("dx.op.loadInput.f32", in_ty, Some(Attr::ReadNone), false);
    let out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
    let output = m.function("dx.op.storeOutput.f32", out_ty, Some(Attr::NoUnwind), false);
    let un_ty = m.func_ty(f32t, vec![i32t, f32t]);
    let unary = m.function("dx.op.unary.f32", un_ty, Some(Attr::ReadNone), false);
    let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
    let binary = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
    Kit { m, f32t, i32t, input, output, unary, binary }
}

impl Kit {
    fn load(&mut self, b: usize, k: u32) -> V {
        let (op, z, row) = (self.m.i32(4), self.m.i32(0), self.m.i32(k));
        let col = self.m.i8(0);
        self.m.call(b, self.input, vec![op, row, z, col, z])
    }
    fn store(&mut self, b: usize, k: u32, v: V) {
        let (op, z, row) = (self.m.i32(5), self.m.i32(0), self.m.i32(k));
        let col = self.m.i8(0);
        self.m.call(b, self.output, vec![op, row, z, col, v]);
    }
    fn un(&mut self, b: usize, op: u32, x: V) -> V {
        let op = self.m.i32(op);
        self.m.call(b, self.unary, vec![op, x])
    }
    fn bin(&mut self, b: usize, op: u32, x: V, y: V) -> V {
        let op = self.m.i32(op);
        self.m.call(b, self.binary, vec![op, x, y])
    }
}

/// `body` on three inputs, its result stored to output 0.
fn straight(body: impl Fn(&mut Kit, usize, V, V, V) -> V) -> Module {
    let mut k = kit();
    let b = k.m.new_block();
    let (x, y, z) = (k.load(b, 0), k.load(b, 1), k.load(b, 2));
    let r = body(&mut k, b, x, y, z);
    k.store(b, 0, r);
    k.m.terminate(b, Term::Ret);
    k.m
}

fn both(r: &Module, x: &Module) -> Vec<Smt> {
    super::smt::DENORMS.into_iter().map(|d| prove(r, x, d, 20_000)).collect()
}

fn have_solver() -> bool {
    std::process::Command::new(std::env::var("LARP_SMT").unwrap_or_else(|_| "z3".into()))
        .arg("-version")
        .output()
        .is_ok()
}

fn proven(r: &Module, x: &Module) {
    if !have_solver() {
        eprintln!("no SMT solver: skipped");
        return;
    }
    for s in both(r, x) {
        assert_eq!(s, Smt::Equal);
    }
}

fn refuted(r: &Module, x: &Module) {
    if !have_solver() {
        eprintln!("no SMT solver: skipped");
        return;
    }
    let got = both(r, x);
    assert!(got.iter().all(|s| matches!(s, Smt::Differ(_))), "{got:?}");
}

fn fmul(k: &mut Kit, b: usize, x: V, y: V) -> V {
    k.m.bin(b, Bin::Mul, x, y)
}

#[test]
fn same_module_is_proven_and_runs_the_same() {
    let a = straight(|k, b, x, y, z| {
        let p = fmul(k, b, x, y);
        k.m.bin(b, Bin::Add, p, z)
    });
    proven(&a, &a.clone());
    assert!(matches!(differential(&a, &a.clone(), Plan::default()), Diff::Same { .. }));
}

#[test]
fn doubling_is_adding_to_itself() {
    let r = straight(|k, b, x, _, _| {
        let two = k.m.f32(2f32.to_bits());
        fmul(k, b, x, two)
    });
    let x = straight(|k, b, x, _, _| k.m.bin(b, Bin::Add, x, x));
    proven(&r, &x);
    assert!(matches!(differential(&r, &x, Plan::default()), Diff::Same { .. }));
}

#[test]
fn reassociation_is_refuted() {
    let r = straight(|k, b, x, y, z| {
        let s = k.m.bin(b, Bin::Add, x, y);
        k.m.bin(b, Bin::Add, s, z)
    });
    let c = straight(|k, b, x, y, z| {
        let s = k.m.bin(b, Bin::Add, y, z);
        k.m.bin(b, Bin::Add, x, s)
    });
    refuted(&r, &c);
    // The runs find it only now and then (about 2% of edge-biased inputs):
    // why runs alone never prove a shader.
    let plan = Plan { seeds: 256, ..Plan::default() };
    assert!(matches!(differential(&r, &c, plan), Diff::Differ { .. }));
}

#[test]
fn times_one_is_not_identity_under_strict_semantics() {
    // NaN payloads become one NaN, and a flushed denormal becomes zero.
    let r = straight(|k, b, x, _, _| {
        let one = k.m.f32(1f32.to_bits());
        fmul(k, b, x, one)
    });
    let c = straight(|_, _, x, _, _| x);
    refuted(&r, &c);
    assert!(matches!(differential(&r, &c, Plan::default()), Diff::Differ { .. }));
}

#[test]
fn legacy_mul_guard_needs_facts() {
    // v_mul_legacy_f32 as today's lowering spells it: 0 when either side is 0.
    let r = straight(|k, b, x, y, _| {
        let zero = k.m.f32(0);
        let p = fmul(k, b, x, y);
        let xz = k.m.cmp(b, pred::OEQ, x, zero);
        let yz = k.m.cmp(b, pred::OEQ, y, zero);
        let any = k.m.bin(b, Bin::Or, xz, yz);
        k.m.select(b, any, zero, p)
    });
    let c = straight(|k, b, x, y, _| fmul(k, b, x, y));
    refuted(&r, &c);
    assert!(matches!(differential(&r, &c, Plan::default()), Diff::Differ { .. }));
}

#[test]
fn driver_defined_ops_are_uninterpreted() {
    // sqrt(x) twice is the same function of the same argument ...
    let r = straight(|k, b, x, y, _| {
        let s = k.un(b, 24, x);
        k.m.bin(b, Bin::Add, s, y)
    });
    let c = straight(|k, b, x, y, _| {
        let s = k.un(b, 24, x);
        k.m.bin(b, Bin::Add, s, y)
    });
    proven(&r, &c);
    // ... but x * rsqrt(x) is another function, though IEEE sqrt might agree.
    let c2 = straight(|k, b, x, y, _| {
        let q = k.un(b, 25, x);
        let s = fmul(k, b, x, q);
        k.m.bin(b, Bin::Add, s, y)
    });
    refuted(&r, &c2);
    assert!(matches!(differential(&r, &c2, Plan::default()), Diff::Differ { .. }));
}

#[test]
fn fmax_of_signed_zeros_is_not_commutative() {
    let r = straight(|k, b, x, y, _| k.bin(b, 35, x, y));
    let c = straight(|k, b, x, y, _| k.bin(b, 35, y, x));
    refuted(&r, &c);
    // and the same operands in the same order are equal
    proven(&r, &r.clone());
}

#[test]
fn floor_and_trunc_agree_only_where_they_should() {
    let r = straight(|k, b, x, _, _| {
        let a = k.un(b, 6, x); // |x|
        k.un(b, 27, a) // floor
    });
    let c = straight(|k, b, x, _, _| {
        let a = k.un(b, 6, x);
        k.un(b, 29, a) // trunc: the same on |x|
    });
    proven(&r, &c);
    let c2 = straight(|k, b, x, _, _| k.un(b, 29, x));
    refuted(&r, &c2);
}

#[test]
fn branches_and_selects_with_the_same_trace_are_proven() {
    // if (x < y) out0 = x else out0 = y   against   out0 = select(x < y, x, y)
    let mut k = kit();
    let e = k.m.new_block();
    let t = k.m.new_block();
    let f = k.m.new_block();
    let j = k.m.new_block();
    let (x, y) = (k.load(e, 0), k.load(e, 1));
    let c = k.m.cmp(e, pred::OLT, x, y);
    k.m.terminate(e, Term::CondBr(c, t, f));
    k.store(t, 0, x);
    k.m.terminate(t, Term::Br(j));
    k.store(f, 0, y);
    k.m.terminate(f, Term::Br(j));
    k.m.terminate(j, Term::Ret);
    let r = k.m;

    let s = straight(|k, b, x, y, _| {
        let c = k.m.cmp(b, pred::OLT, x, y);
        k.m.select(b, c, x, y)
    });
    proven(&r, &s);
    assert!(matches!(differential(&r, &s, Plan::default()), Diff::Same { .. }));

    // a store under the branch that the select form makes always is refuted
    let s2 = straight(|k, b, x, y, _| {
        let c = k.m.cmp(b, pred::OLT, x, y);
        let v = k.m.select(b, c, x, y);
        k.store(b, 1, v);
        v
    });
    refuted(&r, &s2);
}

#[test]
fn loops_are_not_proven_here() {
    let mut k = kit();
    let e = k.m.new_block();
    let l = k.m.new_block();
    let x = k.load(e, 0);
    k.m.terminate(e, Term::Br(l));
    let c = k.m.cmp(l, pred::OLT, x, x);
    let out = k.m.new_block();
    k.m.terminate(l, Term::CondBr(c, l, out));
    k.store(out, 0, x);
    k.m.terminate(out, Term::Ret);
    let r = k.m;
    if have_solver() {
        assert!(matches!(prove(&r, &r.clone(), Denorm::Preserve, 1000), Smt::Unsupported(_)));
    }
}

#[test]
fn integer_shifts_past_the_width_are_poison() {
    let build = |masked: bool| {
        let mut k = kit();
        let b = k.m.new_block();
        let x = k.load(b, 0);
        let xi = k.m.cast(b, super::Cast::Bitcast, x, k.i32t);
        let y = k.load(b, 1);
        let yi = k.m.cast(b, super::Cast::Bitcast, y, k.i32t);
        let s = if masked {
            let k31 = k.m.i32(31);
            k.m.bin(b, Bin::And, yi, k31)
        } else {
            yi
        };
        let r = k.m.bin(b, Bin::Shl, xi, s);
        let rf = k.m.cast(b, super::Cast::Bitcast, r, k.f32t);
        k.store(b, 0, rf);
        k.m.terminate(b, Term::Ret);
        k.m
    };
    // masking the amount is not provably what an unmasked shift does
    refuted(&build(true), &build(false));
    proven(&build(true), &build(true));
}

/// `x op y` inside a loop that stores it each time round; `body` picks the op.
fn looped(body: impl Fn(&mut Kit, usize, V) -> V) -> (Module, u32) {
    let mut k = kit();
    let e = k.m.new_block();
    let l = k.m.new_block();
    let out = k.m.new_block();
    let x = k.load(e, 0);
    k.m.terminate(e, Term::Br(l));
    let r = body(&mut k, l, x);
    k.store(l, 0, r);
    let c = k.m.cmp(l, pred::OLT, r, x);
    k.m.terminate(l, Term::CondBr(c, l, out));
    k.m.terminate(out, Term::Ret);
    let V::Inst(ri) = r else { panic!() };
    (k.m, ri)
}

fn inst(v: V) -> u32 {
    let V::Inst(i) = v else { panic!() };
    i
}

#[test]
fn regions_inside_loops_are_proven_by_certificate() {
    use super::smt::{Region, prove_regions};
    let (r, rr) = looped(|k, b, x| {
        let two = k.m.f32(2f32.to_bits());
        fmul(k, b, x, two)
    });
    let (c, cr) = looped(|k, b, x| k.m.bin(b, Bin::Add, x, x));
    // the whole module has a loop: outside what the whole-module query covers
    if !have_solver() {
        return;
    }
    assert!(matches!(prove(&r, &c, Denorm::Preserve, 5000), Smt::Unsupported(_)));
    let leaf = inst(V::Inst(0));
    let region = Region { roots: vec![(rr, cr)], leaves: vec![(leaf, leaf)] };
    for d in super::smt::DENORMS {
        assert_eq!(prove_regions(&r, &c, std::slice::from_ref(&region), d, 20_000), Smt::Equal);
    }
    // a wrong rewrite in the same place is refuted
    let (w, wr) = looped(|k, b, x| {
        let one = k.m.f32(1f32.to_bits());
        k.m.bin(b, Bin::Add, x, one)
    });
    let bad = Region { roots: vec![(rr, wr)], leaves: vec![(leaf, leaf)] };
    assert!(matches!(prove_regions(&r, &w, &[bad], Denorm::Preserve, 20_000), Smt::Differ(_)));
    // a certificate that hides a change outside its region is rejected
    let (o, or) = looped(|k, b, x| {
        let two = k.m.f32(2f32.to_bits());
        let y = fmul(k, b, x, two);
        k.store(b, 1, y);
        y
    });
    let hidden = Region { roots: vec![(rr, or)], leaves: vec![(leaf, leaf)] };
    assert!(matches!(prove_regions(&r, &o, &[hidden], Denorm::Preserve, 20_000), Smt::Unsupported(_)));
}

#[test]
fn constant_tables_are_read_by_index() {
    // out = table[i & 3] against out = select chains of the same constants
    let table = |k: &mut Kit, b: usize, i: V, vals: [f32; 4]| -> V {
        let arr = k.m.array(4, k.f32t);
        let elems: Vec<V> = vals.iter().map(|v| k.m.f32(v.to_bits())).collect();
        let init = k.m.aggregate(arr, &elems);
        let g = k.m.constant_global("tbl", init);
        let p = k.m.element(b, g, i);
        k.m.load(b, p)
    };
    let index = |k: &mut Kit, b: usize, x: V| -> V {
        let xi = k.m.cast(b, super::Cast::Bitcast, x, k.i32t);
        let three = k.m.i32(3);
        k.m.bin(b, Bin::And, xi, three)
    };
    let r = straight(|k, b, x, _, _| {
        let i = index(k, b, x);
        table(k, b, i, [1.0, 2.0, 4.0, 8.0])
    });
    let c = straight(|k, b, x, _, _| {
        let i = index(k, b, x);
        let mut acc = k.m.f32(8f32.to_bits());
        for (n, v) in [(2u32, 4f32), (1, 2.0), (0, 1.0)] {
            let kn = k.m.i32(n);
            let eq = k.m.cmp(b, pred::EQ, i, kn);
            let kv = k.m.f32(v.to_bits());
            acc = k.m.select(b, eq, kv, acc);
        }
        acc
    });
    proven(&r, &c);
    let wrong = straight(|k, b, x, _, _| {
        let i = index(k, b, x);
        table(k, b, i, [1.0, 2.0, 4.0, 16.0])
    });
    refuted(&r, &wrong);
}

#[test]
fn flushing_before_and_after_rounding_are_both_covered() {
    // x*y against fma-free x*y with the operands swapped: equal in every mode
    let r = straight(|k, b, x, y, _| fmul(k, b, x, y));
    let c = straight(|k, b, x, y, _| fmul(k, b, y, x));
    proven(&r, &c);
    // (x*y)*1 is x*y after rounding but not when a flush sees the exact
    // product first: a product just below the least normal that rounds up
    let c2 = straight(|k, b, x, y, _| {
        let p = fmul(k, b, x, y);
        let half = k.m.f32(0.5f32.to_bits());
        let two = k.m.f32(2f32.to_bits());
        let q = fmul(k, b, p, two);
        fmul(k, b, q, half)
    });
    if have_solver() {
        let got = super::smt::DENORMS.map(|d| prove(&r, &c2, d, 20_000));
        assert!(got.iter().any(|s| matches!(s, Smt::Differ(_))), "{got:?}");
    }
}

/// `m` with an entry point whose output 0 is `kind` (3 SV_Position, 0 arbitrary).
fn with_output_kind(mut m: Module, kind: u8) -> Module {
    let id = m.i32(0);
    let id = m.md_value(id);
    let name = m.md_str("OUT");
    let k8 = m.i8(9);
    let comp = m.md_value(k8);
    let kc = m.i8(kind);
    let kind = m.md_value(kc);
    let e = m.md_node(vec![Some(id), Some(name), Some(comp), Some(kind)]);
    let outs = m.md_node(vec![Some(e)]);
    let sigs = m.md_node(vec![None, Some(outs), None]);
    let main = m.md_str("main");
    let entry = m.md_node(vec![None, Some(main), Some(sigs), None, None]);
    m.named_md("dx.entryPoints", vec![entry]);
    m
}

#[test]
fn invariant_outputs_must_keep_the_reference_instructions() {
    use super::check_bridge::invariant_slice;
    let r = straight(|k, b, x, y, _| {
        let two = k.m.f32(2f32.to_bits());
        let p = fmul(k, b, x, two);
        k.m.bin(b, Bin::Add, p, y)
    });
    let c = straight(|k, b, x, y, _| {
        let p = k.m.bin(b, Bin::Add, x, x);
        k.m.bin(b, Bin::Add, p, y)
    });
    // value-equal (x*2 is x+x, `doubling_is_adding_to_itself`), but as a
    // position it is other instructions: not allowed
    let (rp, cp) = (with_output_kind(r.clone(), 3), with_output_kind(c.clone(), 3));
    assert_ne!(invariant_slice(&rp), invariant_slice(&cp));
    assert_eq!(invariant_slice(&rp), invariant_slice(&with_output_kind(r.clone(), 3)));
    assert!(!invariant_slice(&rp).is_empty());
    // as an arbitrary interpolant it is free to change
    assert_eq!(invariant_slice(&with_output_kind(r, 0)), invariant_slice(&with_output_kind(c, 0)));
}

/// A compute-like module: `bufferLoad` (reads), `bufferStore` (writes),
/// `atomicBinOp` (writes, returns the old value), group-shared memory.
fn memory(body: impl Fn(&mut Module, [V; 4], V) -> ()) -> Module {
    let mut m = Module::default();
    let void = m.void();
    let i32t = m.int(32);
    let main_ty = m.func_ty(void, vec![]);
    m.function("main", main_ty, None, true);
    let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
    let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
    let ld_ty = m.func_ty(i32t, vec![i32t, i32t]);
    let ld = m.function("dx.op.bufferLoad.i32", ld_ty, Some(Attr::ReadOnly), false);
    let st_ty = m.func_ty(void, vec![i32t, i32t, i32t]);
    let st = m.function("dx.op.bufferStore.i32", st_ty, Some(Attr::NoUnwind), false);
    let at_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
    let at = m.function("dx.op.atomicBinOp.i32", at_ty, Some(Attr::NoUnwind), false);
    let b = m.new_block();
    let (k93, k0) = (m.i32(93), m.i32(0));
    let t = m.call(b, tid, vec![k93, k0]);
    body(&mut m, [ld, st, at, V::Const(0)], t);
    m.terminate(b, Term::Ret);
    m
}

#[test]
fn memory_reads_and_writes_are_proven_in_order() {
    // y = load(t); store(t, y + 1); old = atomic(t, y); store(t + 1, old)
    let r = memory(|m, [ld, st, at, _], t| {
        let (k68, k69, k78, one) = (m.i32(68), m.i32(69), m.i32(78), m.i32(1));
        let y = m.call(0, ld, vec![k68, t]);
        let y1 = m.bin(0, Bin::Add, y, one);
        m.call(0, st, vec![k69, t, y1]);
        let old = m.call(0, at, vec![k78, t, y]);
        let t1 = m.bin(0, Bin::Add, t, one);
        m.call(0, st, vec![k69, t1, old]);
    });
    // the same with the additions turned round
    let c = memory(|m, [ld, st, at, _], t| {
        let (k68, k69, k78, one) = (m.i32(68), m.i32(69), m.i32(78), m.i32(1));
        let y = m.call(0, ld, vec![k68, t]);
        let y1 = m.bin(0, Bin::Add, one, y);
        m.call(0, st, vec![k69, t, y1]);
        let old = m.call(0, at, vec![k78, t, y]);
        let t1 = m.bin(0, Bin::Add, one, t);
        m.call(0, st, vec![k69, t1, old]);
    });
    proven(&r, &c);
    // the load moved after the first store: it may now read that store
    let moved = memory(|m, [ld, st, at, _], t| {
        let (k68, k69, k78, one) = (m.i32(68), m.i32(69), m.i32(78), m.i32(1));
        let y0 = m.call(0, ld, vec![k68, t]);
        let y1 = m.bin(0, Bin::Add, y0, one);
        m.call(0, st, vec![k69, t, y1]);
        let y = m.call(0, ld, vec![k68, t]);
        let old = m.call(0, at, vec![k78, t, y]);
        let t1 = m.bin(0, Bin::Add, t, one);
        m.call(0, st, vec![k69, t1, old]);
    });
    refuted(&r, &moved);
}

#[test]
fn implicit_derivative_samples_must_not_move_under_a_branch() {
    // reference: s = sample(x) always; out = c ? s : 0
    // candidate: if (c) out = sample(x) else out = 0   (derivatives undefined in a split quad)
    let build = |branch: bool| {
        let mut k = kit();
        let f32t = k.f32t;
        let i32t = k.i32t;
        let smp_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        let smp = k.m.function("dx.op.sample.f32", smp_ty, Some(Attr::ReadOnly), false);
        let e = k.m.new_block();
        let (x, y) = (k.load(e, 0), k.load(e, 1));
        let zero = k.m.f32(0);
        let c = k.m.cmp(e, pred::OLT, y, zero);
        let op = k.m.i32(60);
        if branch {
            let t = k.m.new_block();
            let f = k.m.new_block();
            let j = k.m.new_block();
            k.m.terminate(e, Term::CondBr(c, t, f));
            let s = k.m.call(t, smp, vec![op, x]);
            k.store(t, 0, s);
            k.m.terminate(t, Term::Br(j));
            k.store(f, 0, zero);
            k.m.terminate(f, Term::Br(j));
            k.m.terminate(j, Term::Ret);
        } else {
            let s = k.m.call(e, smp, vec![op, x]);
            let v = k.m.select(e, c, s, zero);
            k.store(e, 0, v);
            k.m.terminate(e, Term::Ret);
        }
        k.m
    };
    if !have_solver() {
        return;
    }
    let (r, c) = (build(false), build(true));
    assert!(matches!(prove(&r, &c, Denorm::Preserve, 20_000), Smt::Unsupported(_)));
    assert_eq!(prove(&r, &r.clone(), Denorm::Preserve, 20_000), Smt::Equal);
}

// ---- HOME-3120 adversarial probes: each asserts the SOUND outcome ----

fn smt_all(r: &Module, x: &Module) -> Vec<Smt> {
    both(r, x)
}

/// Two wave reads whose arguments happen to be equal in THIS lane are not one
/// value: waveReadLaneFirst(x) and waveReadLaneFirst(y) read lane 0's x and y.
#[test]
fn probe_wave_reads_are_not_functions_of_own_args() {
    let mk = |cand: bool| {
        let mut k = kit();
        let wty = k.m.func_ty(k.f32t, vec![k.i32t, k.f32t]);
        let rlf = k.m.function("dx.op.waveReadLaneFirst.f32", wty, Some(Attr::NoUnwind), false);
        let b = k.m.new_block();
        let (x, y) = (k.load(b, 0), k.load(b, 1));
        let op = k.m.i32(118);
        let a = k.m.call(b, rlf, vec![op, x]);
        let c = k.m.call(b, rlf, vec![op, y]);
        let out = if cand {
            c
        } else {
            let xi = k.m.cast(b, super::Cast::Bitcast, x, k.i32t);
            let yi = k.m.cast(b, super::Cast::Bitcast, y, k.i32t);
            let same = k.m.cmp(b, pred::EQ, xi, yi);
            k.m.select(b, same, a, c)
        };
        k.store(b, 0, out);
        k.m.terminate(b, Term::Ret);
        k.m
    };
    let got = smt_all(&mk(false), &mk(true));
    eprintln!("PROBE wave: {got:?} diff {:?}", differential(&mk(false), &mk(true), Plan::default()));
    assert!(got.iter().all(|s| *s != Smt::Equal), "wave hole: {got:?}");
}

/// An implicit-derivative sample moved under a branch the reference does not have.
#[test]
fn probe_sample_moved_under_branch() {
    let mk = |cand: bool| {
        let mut k = kit();
        let sty = k.m.func_ty(k.f32t, vec![k.i32t, k.f32t]);
        let sample = k.m.function("dx.op.sample.f32", sty, Some(Attr::ReadOnly), false);
        let e = k.m.new_block();
        let t = k.m.new_block();
        let j = k.m.new_block();
        let (x, y) = (k.load(e, 0), k.load(e, 1));
        let op = k.m.i32(60);
        let s = if cand { None } else { Some(k.m.call(e, sample, vec![op, x])) };
        let zero = k.m.f32(0);
        let c = k.m.cmp(e, pred::OGT, y, zero);
        k.m.terminate(e, Term::CondBr(c, t, j));
        let s = s.unwrap_or_else(|| k.m.call(t, sample, vec![op, x]));
        k.store(t, 0, s);
        k.m.terminate(t, Term::Br(j));
        k.m.terminate(j, Term::Ret);
        k.m
    };
    let got = smt_all(&mk(false), &mk(true));
    eprintln!("PROBE sample: {got:?} diff {:?}", differential(&mk(false), &mk(true), Plan::default()));
    assert!(got.iter().all(|s| *s != Smt::Equal), "sample hole: {got:?}");
}

/// `br c, B, B`: both edges reach B; the encoding must not lose one.
#[test]
fn probe_condbr_to_one_block() {
    let r = straight(|_, _, x, _, _| x);
    let mut k = kit();
    let e = k.m.new_block();
    let bb = k.m.new_block();
    let x = k.load(e, 0);
    k.store(e, 0, x);
    let t = k.m.bool(true);
    k.m.terminate(e, Term::CondBr(t, bb, bb));
    k.store(bb, 1, x);
    k.m.terminate(bb, Term::Ret);
    let got = smt_all(&r, &k.m);
    eprintln!("PROBE condbr: {got:?} diff {:?}", differential(&r, &k.m, Plan::default()));
    assert!(got.iter().all(|s| *s != Smt::Equal), "condbr hole: {got:?}");
}

/// A discarding PS: the branch that guards the discard is invariant; a branch
/// that only steers a colour output is not (§4.1, control dependence).
#[test]
fn invariant_slice_follows_control_dependence_only() {
    use super::check_bridge::invariant_slice;
    let build = |colour_cond_order: bool| {
        let mut k = kit();
        let (vt, bt) = (k.m.void(), k.m.int(1));
        let dty = k.m.func_ty(vt, vec![k.i32t, bt]);
        let discard = k.m.function("dx.op.discard", dty, Some(Attr::NoUnwind), false);
        let e = k.m.new_block();
        let t = k.m.new_block();
        let f = k.m.new_block();
        let j = k.m.new_block();
        let (x, y) = (k.load(e, 0), k.load(e, 1));
        let zero = k.m.f32(0);
        let op = k.m.i32(82);
        let alpha = k.m.cmp(e, pred::OLT, x, zero);
        k.m.call(e, discard, vec![op, alpha]);
        // colour-only branch: its condition may be written either way
        let c = if colour_cond_order { k.m.cmp(e, pred::OGT, y, zero) } else { k.m.cmp(e, pred::OLT, zero, y) };
        k.m.terminate(e, Term::CondBr(c, t, f));
        k.store(t, 0, y);
        k.m.terminate(t, Term::Br(j));
        k.store(f, 0, zero);
        k.m.terminate(f, Term::Br(j));
        k.m.terminate(j, Term::Ret);
        with_output_kind(k.m, 0)
    };
    let (a, b) = (invariant_slice(&build(true)), invariant_slice(&build(false)));
    assert!(!a.is_empty());
    assert_eq!(a, b, "a colour-only branch condition is outside the invariant slice");
    // a branch that guards the discard is inside
    let guarded = |flip: bool| {
        let mut k = kit();
        let (vt, bt) = (k.m.void(), k.m.int(1));
        let dty = k.m.func_ty(vt, vec![k.i32t, bt]);
        let discard = k.m.function("dx.op.discard", dty, Some(Attr::NoUnwind), false);
        let e = k.m.new_block();
        let t = k.m.new_block();
        let j = k.m.new_block();
        let (x, y) = (k.load(e, 0), k.load(e, 1));
        let zero = k.m.f32(0);
        let c = if flip { k.m.cmp(e, pred::OGT, y, zero) } else { k.m.cmp(e, pred::OLT, zero, y) };
        k.m.terminate(e, Term::CondBr(c, t, j));
        let op = k.m.i32(82);
        let alpha = k.m.cmp(t, pred::OLT, x, zero);
        k.m.call(t, discard, vec![op, alpha]);
        k.m.terminate(t, Term::Br(j));
        k.store(j, 0, y);
        k.m.terminate(j, Term::Ret);
        with_output_kind(k.m, 0)
    };
    assert_ne!(invariant_slice(&guarded(true)), invariant_slice(&guarded(false)));
}

/// A vertex program writing position (id 0) and three colours (ids 1-3):
/// with only id 0 invariant, the colours' code may change, the position's not.
#[test]
fn only_the_position_output_is_invariant_in_a_vertex_program() {
    use super::check_bridge::invariant_slice_for;
    let build = |colour_alt: bool, pos_alt: bool| {
        straight(|k, b, x, y, z| {
            let two = k.m.f32(2f32.to_bits());
            let p = if pos_alt { k.m.bin(b, Bin::Add, x, x) } else { fmul(k, b, x, two) };
            k.store(b, 1, y);
            k.store(b, 2, z);
            let c = if colour_alt { k.m.bin(b, Bin::Add, y, y) } else { fmul(k, b, y, two) };
            k.store(b, 3, c);
            p
        })
    };
    let ids = [0u64];
    let base = invariant_slice_for(&build(false, false), &ids);
    assert!(!base.is_empty());
    assert_eq!(base, invariant_slice_for(&build(true, false), &ids), "a colour may change");
    assert_ne!(base, invariant_slice_for(&build(false, true), &ids), "the position may not");
}

/// §4.1 slice of a position chosen by a branch: block layout and phi
/// incoming order are not part of it; the values and the condition are.
#[test]
fn invariant_slice_ignores_block_layout_but_not_values_or_conditions() {
    use super::check_bridge::invariant_slice_for;
    // which: 0 reference, 1 blocks and incomings permuted, 2 other value, 3 other condition
    let build = |which: u32| {
        let mut k = kit();
        let e = k.m.new_block();
        let (t, f) = if which == 1 {
            let f = k.m.new_block();
            (k.m.new_block(), f)
        } else {
            let t = k.m.new_block();
            (t, k.m.new_block())
        };
        let j = k.m.new_block();
        let (x, y) = (k.load(e, 0), k.load(e, 1));
        let zero = k.m.f32(0);
        let c = if which == 3 { k.m.cmp(e, pred::OLT, y, zero) } else { k.m.cmp(e, pred::OGT, y, zero) };
        k.m.terminate(e, Term::CondBr(c, t, f));
        let two = k.m.f32(2f32.to_bits());
        let a = fmul(&mut k, t, x, two);
        k.m.terminate(t, Term::Br(j));
        let one = k.m.f32(if which == 2 { 3f32 } else { 1f32 }.to_bits());
        let b = k.m.bin(f, Bin::Add, x, one);
        k.m.terminate(f, Term::Br(j));
        let p = k.m.phi(j, k.f32t);
        let inc = if which == 1 { vec![(b, f), (a, t)] } else { vec![(a, t), (b, f)] };
        k.m.set_phi(p, inc);
        k.store(j, 0, p);
        k.m.terminate(j, Term::Ret);
        k.m
    };
    let ids = [0u64];
    let s = |w| invariant_slice_for(&build(w), &ids);
    assert_eq!(s(0), s(1), "same values, other layout");
    assert_ne!(s(0), s(2), "another incoming value");
    assert_ne!(s(0), s(3), "another selecting condition");
}

/// A position computed by a loop: the canonical slice sees through block
/// layout and numbering, and tells different recurrences apart.
#[test]
fn invariant_slice_of_a_loop_is_canonical() {
    use super::check_bridge::invariant_slice_for;
    // which: 0 reference, 1 other layout, 2 other recurrence, 3 extra phi
    let build = |which: u32| {
        let mut k = kit();
        let e = k.m.new_block();
        let (l, out) = if which == 1 {
            let out = k.m.new_block();
            (k.m.new_block(), out)
        } else {
            let l = k.m.new_block();
            (l, k.m.new_block())
        };
        let x = k.load(e, 0);
        let y = k.load(e, 1);
        k.m.terminate(e, Term::Br(l));
        let p = k.m.phi(l, k.f32t);
        let step = k.m.f32(if which == 2 { 3f32 } else { 2f32 }.to_bits());
        let n = fmul(&mut k, l, p, step);
        let n = if which == 3 {
            let q = k.m.phi(l, k.f32t);
            let s = k.m.bin(l, Bin::Add, n, q);
            k.m.set_phi(q, vec![(y, e), (s, l)]);
            s
        } else {
            n
        };
        k.m.set_phi(p, vec![(x, e), (n, l)]);
        let c = k.m.cmp(l, pred::OLT, n, y);
        k.m.terminate(l, Term::CondBr(c, l, out));
        k.store(out, 0, n);
        k.m.terminate(out, Term::Ret);
        k.m
    };
    let ids = [0u64];
    let s = |w| invariant_slice_for(&build(w), &ids);
    assert_eq!(s(0), s(1), "same loop, other layout");
    assert_ne!(s(0), s(2), "another recurrence");
    assert_ne!(s(0), s(3), "another loop-carried value");
    assert!(!s(0).contains("cycle"));
}

/// A candidate wrong only for one constant-buffer value: made-up inputs miss
/// it, the captured frame that holds it catches it.
#[test]
fn captured_inputs_reach_values_seeds_miss() {
    use super::check_bridge::{Captured, ResKey, differential_captured};
    let build = |wrong: bool| {
        let mut k = kit();
        let i32t = k.i32t;
        let i8t = k.m.int(8);
        let bind = k.m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let handle = k.m.named_struct("dx.types.Handle", vec![i8t]);
        let i1t = k.m.int(1);
        let cht = k.m.func_ty(handle, vec![i32t, bind, i32t, i1t]);
        let ch = k.m.function("dx.op.createHandleFromBinding", cht, Some(Attr::ReadNone), false);
        let row = k.m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let cbt = k.m.func_ty(row, vec![i32t, handle, i32t]);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cbt, Some(Attr::ReadOnly), false);
        let b = k.m.new_block();
        let (z, three, two) = (k.m.i32(0), k.m.i32(3), k.m.i8(2));
        let rb = k.m.aggregate(bind, &[three, three, z, two]);
        let (op217, f) = (k.m.i32(217), k.m.bool(false));
        let h = k.m.call(b, ch, vec![op217, rb, z, f]);
        let op59 = k.m.i32(59);
        let r = k.m.call(b, cb, vec![op59, h, z]);
        let v = k.m.extract(b, r, 0);
        let out = if wrong {
            let magic = k.m.i32(0x1234_5678);
            let is = k.m.cmp(b, pred::EQ, v, magic);
            let one = k.m.i32(1);
            let w = k.m.bin(b, Bin::Add, v, one);
            k.m.select(b, is, w, v)
        } else {
            v
        };
        let o = k.m.cast(b, super::Cast::Bitcast, out, k.f32t);
        k.store(b, 0, o);
        k.m.terminate(b, Term::Ret);
        k.m
    };
    let (r, c) = (build(false), build(true));
    let plan = Plan { seeds: 8, ..Plan::default() };
    assert!(matches!(differential(&r, &c, plan), Diff::Same { .. }), "made-up inputs miss it");
    let mut cap = Captured::default();
    let mut bytes = vec![0u8; 16];
    bytes[..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    cap.bytes.insert(ResKey::Binding { space: 0, lower: 3, class: 2, index: 0 }, bytes);
    assert!(matches!(differential_captured(&r, &c, plan, std::slice::from_ref(&cap)), Diff::Differ { .. }));
    assert!(matches!(differential_captured(&r, &r.clone(), plan, std::slice::from_ref(&cap)), Diff::Same { .. }));
}
