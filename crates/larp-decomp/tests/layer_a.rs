//! Layer A (T4): lift rules proven once, offline, against the GFX10 ISA's own
//! semantics (HOME-2982's `rdna2-sem`), bit for bit over every input.
//!
//! A lift rule says: ISA opcode `isa` under a MODE family computes what the
//! DXIL expression `dxil` computes, under a side condition. The DXIL side is
//! written with SMT-LIB's IEEE floats (round to nearest even), f32
//! denormals read and written as the DXIL denormal mode says; the ISA side is
//! rdna2-sem's soft-float term. NaN results compare as a class (DXIL leaves
//! payloads to the driver); every other result bit by bit. Each rule is tried
//! in each (MODE denormals, DXIL denormals) pair, and the table says which
//! hold: a rule may be used only where it holds.
//!
//! Synthetic, generic and per-opcode only. Needs `z3` (or `LARP_SMT`).

use rdna2_sem::bv::{Bv, S};
use rdna2_sem::ops::{self, LaneIn};
use rdna2_sem::smt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Den {
    Keep,
    Flush,
    /// DXIL only: a result flushed when its exact value is tiny (before rounding).
    FlushBefore,
}

struct Rule {
    id: &'static str,
    isa: &'static str,
    /// SMT-LIB term over `s0..` (bit vectors) and the helpers below.
    dxil: &'static str,
    /// SMT-LIB Bool over `s0..`, `true` for none.
    side: &'static str,
    /// The DXIL side is bits (integers, compares), else a Float32 term.
    bit: bool,
}

const RULES: &[Rule] = &[
    Rule { id: "lift.v_add_f32.fadd", isa: "v_add_f32", dxil: "(out (fp.add RNE (f s0) (f s1)))", side: "true", bit: false },
    Rule { id: "lift.v_sub_f32.fsub", isa: "v_sub_f32", dxil: "(out (fp.sub RNE (f s0) (f s1)))", side: "true", bit: false },
    Rule { id: "lift.v_mul_f32.fmul", isa: "v_mul_f32", dxil: "(out (fp.mul RNE (f s0) (f s1)))", side: "true", bit: false },
    Rule {
        id: "lift.v_mul_legacy_f32.guarded",
        isa: "v_mul_legacy_f32",
        dxil: "(ite (or (fp.eq (f s0) zero) (fp.eq (f s1) zero)) zero (out (fp.mul RNE (f s0) (f s1))))",
        side: "true",
        bit: false,
    },
    Rule {
        id: "idiom.v_mul_legacy_f32.fmul_if_nonzero_finite",
        isa: "v_mul_legacy_f32",
        dxil: "(out (fp.mul RNE (f s0) (f s1)))",
        side: "(and (not (fp.isZero (f s0))) (not (fp.isZero (f s1))) (not (fp.isNaN (f s0))) (not (fp.isNaN (f s1))) (not (fp.isInfinite (f s0))) (not (fp.isInfinite (f s1))))",
        bit: false,
    },
    Rule {
        id: "idiom.v_mul_legacy_f32.fmul_if_finite",
        isa: "v_mul_legacy_f32",
        dxil: "(out (fp.mul RNE (f s0) (f s1)))",
        side: "(and (not (fp.isNaN (f s0))) (not (fp.isNaN (f s1))) (not (fp.isInfinite (f s0))) (not (fp.isInfinite (f s1))))",
        bit: false,
    },
    Rule {
        id: "idiom.v_mul_legacy_f32.fmul_if_finite_and_nonneg",
        isa: "v_mul_legacy_f32",
        dxil: "(out (fp.mul RNE (f s0) (f s1)))",
        side: "(and (not (fp.isNaN (f s0))) (not (fp.isNaN (f s1))) (not (fp.isInfinite (f s0))) (not (fp.isInfinite (f s1))) (not (fp.isNegative (f s0))) (not (fp.isNegative (f s1))))",
        bit: false,
    },
    Rule { id: "lift.v_add_nc_u32.add", isa: "v_add_nc_u32", dxil: "(bvadd s0 s1)", side: "true", bit: true },
    Rule { id: "lift.v_cmp_lt_f32.olt", isa: "v_cmp_lt_f32", dxil: "(ite (fp.lt (f s0) (f s1)) #b1 #b0)", side: "true", bit: true },
];

/// The SMT-LIB query whose `unsat` proves `rule` for `mode_den` and `dxil_den`.
fn query(rule: &Rule, mode_den: Den, dxil_den: Den) -> String {
    let op = ops::find(rule.isa).expect("opcode");
    let n = op.src.len();
    let names: Vec<String> = (0..n).map(|k| format!("s{k}")).collect();
    let src: Vec<S> =
        op.src.iter().zip(&names).map(|(t, name)| S::var(name, t.width())).collect();
    let out = (op.s)(&LaneIn { mode: S::var("mode", 32), src });
    let isa = if op.sd { out.sd.expect("compare bit") } else { out.d.expect("result") };
    let mut params: Vec<(&str, u32)> = vec![("mode", 32)];
    for (k, t) in op.src.iter().enumerate() {
        params.push((names[k].as_str(), t.width()));
    }
    let syms = smt::symbols(&[&isa]);
    let mut q = String::from("(set-logic ALL)\n");
    q += &smt::declare_ufs(&syms);
    q += &smt::define_fun("isa", &params, &isa);
    q += "\n(declare-const mode (_ BitVec 32))\n";
    for (k, t) in op.src.iter().enumerate() {
        q += &format!("(declare-const s{k} (_ BitVec {}))\n", t.width());
    }
    // MODE: f32 round to nearest even; f32 denormals as `mode_den`, in and out alike
    q += "(assert (= ((_ extract 1 0) mode) #b00))\n";
    q += &format!("(assert (= ((_ extract 5 4) mode) {}))\n", if mode_den == Den::Keep { "#b11" } else { "#b00" });
    let flush = dxil_den != Den::Keep;
    q += &format!(
        "(define-fun den ((x (_ BitVec 32))) (_ BitVec 32) {})\n",
        if flush { "(ite (= ((_ extract 30 23) x) #x00) (concat ((_ extract 31 31) x) (_ bv0 31)) x)" } else { "x" }
    );
    q += "(define-fun f ((x (_ BitVec 32))) Float32 ((_ to_fp 8 24) (den x)))\n";
    q += "(define-fun zero () Float32 (_ +zero 8 24))\n";
    // a float result as the DXIL denormal mode writes it
    q += &format!(
        "(define-fun out ((r Float32)) Float32 {})\n",
        if flush { "(ite (fp.isSubnormal r) (ite (fp.isNegative r) (_ -zero 8 24) (_ +zero 8 24)) r)" } else { "r" }
    );
    // flush-before-rounding: tiny when the result rounded toward zero is below the least normal
    q += "(define-fun tiny ((r Float32)) Bool (and (not (fp.isZero r)) (fp.lt (fp.abs r) ((_ to_fp 8 24) #x00800000))))\n";
    q += "(define-fun outb ((r Float32) (t Float32)) Float32 (ite (tiny t) (ite (fp.isNegative r) (_ -zero 8 24) (_ +zero 8 24)) r))\n";
    let dxil = if dxil_den == Den::FlushBefore {
        // (out (fp.op RNE a b)) -> (outb (fp.op RNE a b) (fp.op RTZ a b))
        let mut d = rule.dxil.to_string();
        for op in ["fp.add", "fp.sub", "fp.mul"] {
            let pat = format!("(out ({op} RNE (f s0) (f s1)))");
            d = d.replace(&pat, &format!("(outb ({op} RNE (f s0) (f s1)) ({op} RTZ (f s0) (f s1)))"));
        }
        d
    } else {
        rule.dxil.to_string()
    };
    let args: String = (0..n).map(|k| format!(" s{k}")).collect();
    let iw = isa.width();
    q += &format!("(define-fun i () (_ BitVec {iw}) (isa mode{args}))\n");
    if rule.bit {
        q += &format!("(define-fun d () (_ BitVec {iw}) {dxil})\n");
    } else {
        q += &format!("(define-fun d () Float32 {dxil})\n");
    }
    q += &format!("(assert {})\n", rule.side);
    // `=` on floats tells signed zeros apart and holds for any two NaNs:
    // bit equality but for NaN payloads (to_fp is one to one off NaN)
    let eq = if rule.bit { "(= i d)" } else { "(= ((_ to_fp 8 24) i) d)" };
    q += &format!("(assert (not {eq}))\n(check-sat)\n(get-value (s0 s1 i))\n");
    q
}

fn solve(q: &str) -> String {
    use std::io::Write;
    let prog = std::env::var("LARP_SMT").unwrap_or_else(|_| "z3".into());
    let Ok(mut child) = std::process::Command::new(&prog)
        .args(["-in", "-smt2", "-t:120000"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
    else {
        return "no-solver".into();
    };
    child.stdin.take().unwrap().write_all(q.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    String::from_utf8_lossy(&out.stdout).replace('\n', " ")
}

#[test]
fn lift_rules_against_rdna2_semantics() {
    let mut table = Vec::new();
    for rule in RULES {
        for (md, dd) in [
            (Den::Flush, Den::Flush),
            (Den::Flush, Den::FlushBefore),
            (Den::Keep, Den::Keep),
            (Den::Keep, Den::Flush),
            (Den::Flush, Den::Keep),
        ] {
            let r = solve(&query(rule, md, dd));
            if r == "no-solver" {
                eprintln!("no SMT solver: skipped");
                return;
            }
            let verdict = if r.starts_with("unsat") {
                "proven".to_string()
            } else if r.starts_with("sat") {
                format!("refuted {}", r.trim_start_matches("sat").trim())
            } else {
                format!("unknown {r}")
            };
            eprintln!("{}\tmode={md:?}\tdxil={dd:?}\t{verdict}", rule.id);
            table.push((rule.id, md, dd, verdict));
        }
    }
    for (id, md, dd, v) in &table {
        println!("{id}\tmode={md:?}\tdxil={dd:?}\t{v}");
    }
    let get = |id: &str, md: Den, dd: Den| {
        table.iter().find(|t| t.0 == id && t.1 == md && t.2 == dd).map(|t| t.3.clone()).unwrap()
    };
    // Integer and compare lifts hold whatever the modes.
    assert_eq!(get("lift.v_add_nc_u32.add", Den::Flush, Den::Keep), "proven");
    // A float lift is wrong when the console keeps denormals and the driver flushes them.
    for id in ["lift.v_add_f32.fadd", "lift.v_mul_f32.fmul"] {
        assert!(get(id, Den::Keep, Den::Flush).starts_with("refuted"), "{id}");
    }
    // RDNA2 flushes on tininess before rounding: fadd agrees with both DXIL flush
    // readings, fmul only with flush-before-rounding.
    assert_eq!(get("lift.v_add_f32.fadd", Den::Flush, Den::Flush), "proven");
    assert!(get("lift.v_mul_f32.fmul", Den::Flush, Den::Flush).starts_with("refuted"));
    // Legacy multiply as plain fmul: wrong on finite inputs (0 * -x is +0, not -0).
    assert!(get("idiom.v_mul_legacy_f32.fmul_if_finite", Den::Flush, Den::FlushBefore).starts_with("refuted"));
}
