//! Translation validation of one rewrite: does every root of the new DAG
//! equal the matching root of the old one, bit for bit, for every value of
//! the leaves? Checked by an SMT solver (`z3` on PATH, or `LARP_SMT`) in
//! two floating-point environments: IEEE denormals, and flush-to-zero on
//! inputs and outputs of float arithmetic and compares (sign kept).
//!
//! Values are bit vectors throughout. A float operation reads its operands
//! as IEEE values and writes its result back as bits, any NaN as the one
//! canonical quiet NaN (larp's interpreter and NVIDIA hardware both do
//! that); a select or bitcast moves bits untouched. Operations whose result
//! DXIL leaves open (float-to-int conversions out of range, f16/f64
//! conversions, intrinsic calls, shifts by the width or more) are
//! uninterpreted functions: both sides agree only by applying the same one
//! to equal arguments.

use std::fmt::Write;

use std::collections::HashMap;

use crate::{ExprDag, Fact, Kind, Ty};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Ieee,
    Ftz,
    /// Every float operation an uninterpreted function: equality here holds
    /// for any float semantics at all, so it implies both environments.
    Abstract,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    Proven,
    Refuted,
    Unknown,
}

fn fp_sort(t: Ty) -> Option<(u32, u32)> {
    match t {
        Ty::F16 => Some((5, 11)),
        Ty::F32 => Some((8, 24)),
        Ty::F64 => Some((11, 53)),
        _ => None,
    }
}

fn canon_nan(t: Ty) -> String {
    match t {
        Ty::F16 => "#x7e00".into(),
        Ty::F32 => "#x7fffffff".into(),
        _ => "#x7ff8000000000000".into(),
    }
}

struct Enc {
    out: String,
    decls: String,
    ufs: std::collections::BTreeSet<String>,
    mode: Mode,
    n: usize,
}

impl Enc {
    fn fresh(&mut self) -> String {
        self.n += 1;
        format!("t{}", self.n)
    }

    /// The bits as an IEEE value, flushed when the mode says so.
    fn fp(&self, t: Ty, bits: &str) -> String {
        let (e, s) = fp_sort(t).expect("float");
        let v = format!("((_ to_fp {e} {s}) {bits})");
        if self.mode == Mode::Ftz && t == Ty::F32 {
            format!("(ite (fp.isSubnormal {v}) (ite (fp.isNegative {v}) (_ -zero {e} {s}) (_ +zero {e} {s})) {v})")
        } else {
            v
        }
    }

    /// Bits of an IEEE result: canonical NaN, flushed when the mode says so.
    fn bits_of(&mut self, t: Ty, v: &str) -> String {
        let (e, s) = fp_sort(t).expect("float");
        let w = e + s;
        let r = self.fresh();
        let v = if self.mode == Mode::Ftz && t == Ty::F32 {
            format!("(ite (fp.isSubnormal {v}) (ite (fp.isNegative {v}) (_ -zero {e} {s}) (_ +zero {e} {s})) {v})")
        } else {
            v.to_string()
        };
        let _ = writeln!(self.decls, "(declare-fun {r} () (_ BitVec {w}))");
        let _ = writeln!(self.out, "(assert (ite (fp.isNaN {v}) (= {r} {}) (= ((_ to_fp {e} {s}) {r}) {v})))", canon_nan(t));
        r
    }

    fn uf(&mut self, name: &str, args: &[(Ty, String)], ret: Ty) -> String {
        let sig = format!(
            "(declare-fun {name} ({}) (_ BitVec {}))",
            args.iter().map(|(t, _)| format!("(_ BitVec {})", t.bits())).collect::<Vec<_>>().join(" "),
            ret.bits()
        );
        self.ufs.insert(sig);
        if args.is_empty() { name.to_string() } else { format!("({name} {})", args.iter().map(|a| a.1.clone()).collect::<Vec<_>>().join(" ")) }
    }

    fn node(&mut self, d: &ExprDag, i: usize, vals: &[String], side: &str) -> String {
        let n = &d.nodes[i];
        let t = n.ty;
        let w = t.bits();
        let a = |k: usize| vals[n.args[k]].clone();
        let aty = |k: usize| d.nodes[n.args[k]].ty;
        match &n.kind {
            Kind::Leaf(l) => format!("x{l}_{}", t.name()),
            Kind::Const(b) => format!("(_ bv{b} {w})"),
            Kind::Call(o, c) => {
                let args: Vec<(Ty, String)> = (0..n.args.len()).map(|k| (aty(k), a(k))).collect();
                let name = format!("dx{o}_{c}_{}_{}", t.name(), args.iter().map(|x| x.0.name()).collect::<Vec<_>>().join("_"));
                let v = self.uf(&name, &args, t);
                // what the analysis assumes of these calls (DXIL spec): FAbs
                // clears the sign of a non-NaN; Saturate is never NaN, in [0, 1]
                if let Some((e, s)) = fp_sort(t) {
                    let x = format!("((_ to_fp {e} {s}) {v})");
                    match o {
                        6 => {
                            let _ = writeln!(self.out, "(assert (or (fp.isNaN {x}) (= ((_ extract {} {}) {v}) #b0)))", w - 1, w - 1);
                        }
                        7 => {
                            let _ = writeln!(self.out, "(assert (and (not (fp.isNaN {x})) (fp.leq {x} ((_ to_fp {e} {s}) RNE 1.0)) (fp.geq {x} (_ -zero {e} {s}))))");
                        }
                        _ => {}
                    }
                }
                v
            }
            Kind::Op(o) => {
                let o = o.as_str();
                let b1 = |c: String| format!("(ite {c} #b1 #b0)");
                if let Some(p) = o.strip_prefix("icmp.") {
                    let (x, y) = (a(0), a(1));
                    let c = match p {
                        "eq" => format!("(= {x} {y})"),
                        "ne" => format!("(not (= {x} {y}))"),
                        "ugt" => format!("(bvugt {x} {y})"),
                        "uge" => format!("(bvuge {x} {y})"),
                        "ult" => format!("(bvult {x} {y})"),
                        "ule" => format!("(bvule {x} {y})"),
                        "sgt" => format!("(bvsgt {x} {y})"),
                        "sge" => format!("(bvsge {x} {y})"),
                        "slt" => format!("(bvslt {x} {y})"),
                        _ => format!("(bvsle {x} {y})"),
                    };
                    return b1(c);
                }
                if self.mode == Mode::Abstract && (o.starts_with("fcmp.") || matches!(o, "fadd" | "fsub" | "fmul" | "uitofp" | "sitofp")) {
                    let args: Vec<(Ty, String)> = (0..n.args.len()).map(|k| (aty(k), a(k))).collect();
                    let name = format!("abs_{}_{}_{}", o.replace('.', "_"), t.name(), args.iter().map(|x| x.0.name()).collect::<Vec<_>>().join("_"));
                    return self.uf(&name, &args, t);
                }
                if let Some(p) = o.strip_prefix("fcmp.") {
                    let ft = aty(0);
                    let (x, y) = (self.fp(ft, &a(0)), self.fp(ft, &a(1)));
                    let un = format!("(or (fp.isNaN {x}) (fp.isNaN {y}))");
                    let c = match p {
                        "oeq" => format!("(fp.eq {x} {y})"),
                        "ogt" => format!("(fp.gt {x} {y})"),
                        "oge" => format!("(fp.geq {x} {y})"),
                        "olt" => format!("(fp.lt {x} {y})"),
                        "ole" => format!("(fp.leq {x} {y})"),
                        "one" => format!("(and (not {un}) (not (fp.eq {x} {y})))"),
                        "ord" => format!("(not {un})"),
                        "uno" => un.clone(),
                        "ueq" => format!("(or {un} (fp.eq {x} {y}))"),
                        "ugt" => format!("(or {un} (fp.gt {x} {y}))"),
                        "uge" => format!("(or {un} (fp.geq {x} {y}))"),
                        "ult" => format!("(or {un} (fp.lt {x} {y}))"),
                        "ule" => format!("(or {un} (fp.leq {x} {y}))"),
                        _ => format!("(or {un} (not (fp.eq {x} {y})))"),
                    };
                    return b1(c);
                }
                match o {
                    "add" => format!("(bvadd {} {})", a(0), a(1)),
                    "sub" => format!("(bvsub {} {})", a(0), a(1)),
                    "mul" => format!("(bvmul {} {})", a(0), a(1)),
                    "and" => format!("(bvand {} {})", a(0), a(1)),
                    "or" => format!("(bvor {} {})", a(0), a(1)),
                    "xor" => format!("(bvxor {} {})", a(0), a(1)),
                    "shl" | "lshr" | "ashr" => {
                        let f = match o {
                            "shl" => "bvshl",
                            "lshr" => "bvlshr",
                            _ => "bvashr",
                        };
                        let big = self.uf(&format!("big_{o}_{}", t.name()), &[(t, a(0)), (t, a(1))], t);
                        format!("(ite (bvult {} (_ bv{w} {w})) ({f} {} {}) {big})", a(1), a(0), a(1))
                    }
                    "select" => format!("(ite (= {} #b1) {} {})", a(0), a(1), a(2)),
                    "fadd" | "fsub" | "fmul" => {
                        let f = match o {
                            "fadd" => "fp.add",
                            "fsub" => "fp.sub",
                            _ => "fp.mul",
                        };
                        let v = format!("({f} RNE {} {})", self.fp(t, &a(0)), self.fp(t, &a(1)));
                        self.bits_of(t, &v)
                    }
                    "zext" => format!("((_ zero_extend {}) {})", w - aty(0).bits(), a(0)),
                    "sext" => format!("((_ sign_extend {}) {})", w - aty(0).bits(), a(0)),
                    "trunc" => format!("((_ extract {} 0) {})", w - 1, a(0)),
                    "bitcast" => a(0),
                    "uitofp" | "sitofp" if t == Ty::F32 => {
                        let (e, s) = fp_sort(t).expect("float");
                        let f = if o == "uitofp" { "to_fp_unsigned" } else { "to_fp" };
                        let v = format!("((_ {f} {e} {s}) RNE {})", a(0));
                        self.bits_of(t, &v)
                    }
                    _ => {
                        // driver-defined or not modelled here: same function of the same bits
                        let _ = side;
                        self.uf(&format!("cast_{o}_{}_{}", aty(0).name(), t.name()), &[(aty(0), a(0))], t)
                    }
                }
            }
        }
    }

    fn dag(&mut self, d: &ExprDag, side: &str) -> Vec<String> {
        let mut vals: Vec<String> = Vec::with_capacity(d.nodes.len());
        for i in 0..d.nodes.len() {
            let e = self.node(d, i, &vals, side);
            let name = format!("{side}{i}");
            let _ = writeln!(self.out, "(define-fun {name} () (_ BitVec {}) {e})", d.nodes[i].ty.bits());
            vals.push(name);
        }
        d.roots.iter().map(|&r| vals[r].clone()).collect()
    }
}

/// The facts a leaf is assumed to have, as SMT assertions on its bits.
fn assume(t: Ty, v: &str, f: Fact) -> Vec<String> {
    let mut out = Vec::new();
    if let Some((e, s)) = fp_sort(t) {
        let x = format!("((_ to_fp {e} {s}) {v})");
        let sign = format!("(= ((_ extract {} {}) {v}) #b1)", t.bits() - 1, t.bits() - 1);
        if f.has(Fact::NOTNAN) {
            out.push(format!("(not (fp.isNaN {x}))"));
        }
        if f.has(Fact::FINITE) {
            out.push(format!("(not (fp.isInfinite {x}))"));
        }
        if f.has(Fact::NONZERO) {
            out.push(format!("(not (or (fp.isZero {x}) (fp.isSubnormal {x})))"));
        }
        if f.has(Fact::NODENORM) {
            out.push(format!("(not (fp.isSubnormal {x}))"));
        }
        if f.has(Fact::NOTNEGZ) {
            out.push(format!("(not (and (or (fp.isZero {x}) (fp.isSubnormal {x})) {sign}))"));
        }
        if f.has(Fact::NONNEG) {
            out.push(format!("(or (fp.isNaN {x}) (not {sign}))"));
        }
    } else if f.has(Fact::NONZERO) {
        out.push(format!("(not (= {v} (_ bv0 {})))", t.bits()));
    }
    out
}

/// The SMT-LIB2 query: sat iff some root differs.
pub fn query(old: &ExprDag, new: &ExprDag, mode: Mode) -> String {
    query_with(old, new, mode, &HashMap::new())
}

/// [`query`], assuming `facts` of the leaves.
pub fn query_with(old: &ExprDag, new: &ExprDag, mode: Mode, facts: &HashMap<u32, Fact>) -> String {
    let mut e = Enc { out: String::new(), decls: String::new(), ufs: Default::default(), mode, n: 0 };
    let mut leaves = std::collections::BTreeSet::new();
    let mut assumptions = std::collections::BTreeSet::new();
    for d in [old, new] {
        for n in &d.nodes {
            if let Kind::Leaf(l) = n.kind {
                leaves.insert(format!("(declare-fun x{l}_{} () (_ BitVec {}))", n.ty.name(), n.ty.bits()));
                if let Some(&f) = facts.get(&l) {
                    for a in assume(n.ty, &format!("x{l}_{}", n.ty.name()), f) {
                        assumptions.insert(format!("(assert {a})"));
                    }
                }
            }
        }
    }
    let a = e.dag(old, "a");
    let b = e.dag(new, "b");
    let mut s = String::from("(set-logic ALL)\n");
    for l in &leaves {
        s.push_str(l);
        s.push('\n');
    }
    for u in &e.ufs {
        s.push_str(u);
        s.push('\n');
    }
    for a in &assumptions {
        s.push_str(a);
        s.push('\n');
    }
    s.push_str(&e.decls);
    s.push_str(&e.out);
    let diff: Vec<String> = a.iter().zip(&b).map(|(x, y)| format!("(not (= {x} {y}))")).collect();
    let _ = writeln!(s, "(assert (or false {}))\n(check-sat)", diff.join(" "));
    s
}

/// Runs the solver with a time limit in milliseconds.
pub fn check(old: &ExprDag, new: &ExprDag, mode: Mode, ms: u64) -> Verdict {
    check_with(old, new, mode, ms, &HashMap::new())
}

/// [`check`], assuming `facts` of the leaves.
pub fn check_with(old: &ExprDag, new: &ExprDag, mode: Mode, ms: u64, facts: &HashMap<u32, Fact>) -> Verdict {
    use std::io::Write as _;
    let q = query_with(old, new, mode, facts);
    let z3 = std::env::var("LARP_SMT").unwrap_or_else(|_| "z3".into());
    let child = std::process::Command::new(z3)
        .args(["-in", "-smt2", &format!("-t:{ms}")])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn();
    let Ok(mut child) = child else { return Verdict::Unknown };
    if let Some(mut i) = child.stdin.take() {
        let _ = i.write_all(q.as_bytes());
    }
    let Ok(o) = child.wait_with_output() else { return Verdict::Unknown };
    match String::from_utf8_lossy(&o.stdout).lines().next().unwrap_or("").trim() {
        "unsat" => Verdict::Proven,
        "sat" => Verdict::Refuted,
        _ => Verdict::Unknown,
    }
}

/// Proven in both environments.
pub fn proven(old: &ExprDag, new: &ExprDag, ms: u64) -> Verdict {
    proven_with(old, new, ms, &HashMap::new())
}

/// Proven in both environments, assuming `facts` of the leaves.
pub fn proven_with(old: &ExprDag, new: &ExprDag, ms: u64, facts: &HashMap<u32, Fact>) -> Verdict {
    if check_with(old, new, Mode::Abstract, ms, facts) == Verdict::Proven {
        return Verdict::Proven;
    }
    let mut worst = Verdict::Proven;
    for m in [Mode::Ieee, Mode::Ftz] {
        match check_with(old, new, m, ms, facts) {
            Verdict::Proven => {}
            Verdict::Refuted => return Verdict::Refuted,
            Verdict::Unknown => worst = Verdict::Unknown,
        }
    }
    worst
}
