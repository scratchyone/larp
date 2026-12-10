// SPDX-License-Identifier: GPL-3.0-or-later
//! SMT-LIB2 printing of [`S`] terms (QF_BV with uninterpreted functions: QF_UFBV).
//!
//! Shared subterms are named once with `let`, so a term's text grows with its DAG,
//! not its tree.

use crate::bv::{Bin, Bv, Cmp, Node, S};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

fn bin_name(op: Bin) -> &'static str {
    match op {
        Bin::Add => "bvadd",
        Bin::Sub => "bvsub",
        Bin::Mul => "bvmul",
        Bin::And => "bvand",
        Bin::Or => "bvor",
        Bin::Xor => "bvxor",
        Bin::Shl => "bvshl",
        Bin::Lshr => "bvlshr",
        Bin::Ashr => "bvashr",
        Bin::Udiv => "bvudiv",
        Bin::Urem => "bvurem",
    }
}

fn cmp_name(op: Cmp) -> &'static str {
    match op {
        Cmp::Eq => "=",
        Cmp::Ult => "bvult",
        Cmp::Ule => "bvule",
        Cmp::Slt => "bvslt",
        Cmp::Sle => "bvsle",
    }
}

pub fn sort(w: u32) -> String {
    format!("(_ BitVec {w})")
}

fn lit(w: u32, x: u128) -> String {
    if w % 4 == 0 {
        format!("#x{:0width$x}", x, width = (w / 4) as usize)
    } else {
        format!("#b{:0width$b}", x, width = w as usize)
    }
}

fn children(s: &S) -> Vec<&S> {
    match s.node() {
        Node::Var(_) | Node::Lit(_) => vec![],
        Node::Bin(_, a, b) | Node::Cmp(_, a, b) | Node::Concat(a, b) => vec![a, b],
        Node::Not(a) | Node::Extract(_, _, a) => vec![a],
        Node::Ite(c, a, b) => vec![c, a, b],
        Node::Uf(_, args) => args.iter().collect(),
    }
}

/// Every free variable and uninterpreted function a set of roots uses.
#[derive(Default, Debug)]
pub struct Symbols {
    pub vars: BTreeMap<String, u32>,
    /// name -> (argument widths, result width)
    pub ufs: BTreeMap<&'static str, (Vec<u32>, u32)>,
}

pub fn symbols(roots: &[&S]) -> Symbols {
    let mut out = Symbols::default();
    let mut seen = std::collections::HashSet::new();
    let mut stack: Vec<&S> = roots.to_vec();
    while let Some(s) = stack.pop() {
        if !seen.insert(s.clone()) {
            continue;
        }
        match s.node() {
            Node::Var(n) => {
                out.vars.insert(n.clone(), s.width());
            }
            Node::Uf(n, args) => {
                let sig = (args.iter().map(|a| a.width()).collect(), s.width());
                if let Some(old) = out.ufs.insert(n, sig.clone()) {
                    assert_eq!(old, sig, "uf {n} used at two signatures");
                }
            }
            _ => {}
        }
        stack.extend(children(s));
    }
    out
}

/// One SMT-LIB2 expression for `root`, its shared subterms bound by `let`.
pub fn expr(root: &S) -> String {
    // Count uses, then name every compound node used more than once, innermost first.
    let mut uses: HashMap<S, u32> = HashMap::new();
    let mut order: Vec<S> = Vec::new();
    fn visit(s: &S, uses: &mut HashMap<S, u32>, order: &mut Vec<S>) {
        let n = uses.entry(s.clone()).or_insert(0);
        *n += 1;
        if *n > 1 {
            return;
        }
        for c in children(s) {
            visit(c, uses, order);
        }
        order.push(s.clone());
    }
    // iterative would be nicer; terms here are a few thousand nodes deep at most
    visit(root, &mut uses, &mut order);
    let mut names: HashMap<S, String> = HashMap::new();
    let mut lets = Vec::new();
    for s in &order {
        let compound = !matches!(s.node(), Node::Var(_) | Node::Lit(_));
        if compound && uses[s] > 1 && s != root {
            let text = flat(s, &names);
            let name = format!("?t{}", names.len());
            lets.push((name.clone(), text));
            names.insert(s.clone(), name);
        }
    }
    let mut out = String::new();
    for (n, t) in &lets {
        write!(out, "(let (({n} {t})) ").unwrap();
    }
    out.push_str(&flat(root, &names));
    for _ in &lets {
        out.push(')');
    }
    out
}

fn flat(s: &S, names: &HashMap<S, String>) -> String {
    let r = |c: &S| -> String {
        if let Some(n) = names.get(c) {
            n.clone()
        } else {
            flat(c, names)
        }
    };
    match s.node() {
        Node::Var(n) => quote(n),
        Node::Lit(x) => lit(s.width(), *x),
        Node::Bin(op, a, b) => format!("({} {} {})", bin_name(*op), r(a), r(b)),
        Node::Cmp(op, a, b) => {
            format!("(ite ({} {} {}) #b1 #b0)", cmp_name(*op), r(a), r(b))
        }
        Node::Not(a) => format!("(bvnot {})", r(a)),
        Node::Ite(c, a, b) => format!("(ite (= {} #b1) {} {})", r(c), r(a), r(b)),
        Node::Extract(h, l, a) => format!("((_ extract {h} {l}) {})", r(a)),
        Node::Concat(a, b) => format!("(concat {} {})", r(a), r(b)),
        Node::Uf(n, args) => {
            let a: Vec<String> = args.iter().map(r).collect();
            format!("({} {})", quote(n), a.join(" "))
        }
    }
}

fn quote(n: &str) -> String {
    if n.chars()
        .all(|c| c.is_ascii_alphanumeric() || "_.$-".contains(c))
        && !n.starts_with(|c: char| c.is_ascii_digit())
    {
        n.to_string()
    } else {
        format!("|{n}|")
    }
}

/// `(define-fun name ((p w)...) (_ BitVec w) body)` for a function of the named
/// parameters (every free variable of `body` must be a parameter).
pub fn define_fun(name: &str, params: &[(&str, u32)], body: &S) -> String {
    let syms = symbols(&[body]);
    for v in syms.vars.keys() {
        assert!(
            params.iter().any(|(p, _)| p == v),
            "{name}: free variable {v} is not a parameter"
        );
    }
    let ps: Vec<String> = params
        .iter()
        .map(|(p, w)| format!("({} {})", quote(p), sort(*w)))
        .collect();
    format!(
        "(define-fun {} ({}) {} {})",
        quote(name),
        ps.join(" "),
        sort(body.width()),
        expr(body)
    )
}

/// `declare-fun`s for the uninterpreted functions of `roots`.
pub fn declare_ufs(syms: &Symbols) -> String {
    let mut out = String::new();
    for (n, (args, w)) in &syms.ufs {
        let a: Vec<String> = args.iter().map(|w| sort(*w)).collect();
        writeln!(
            out,
            "(declare-fun {} ({}) {})",
            quote(n),
            a.join(" "),
            sort(*w)
        )
        .unwrap();
    }
    out
}

/// Evaluates a term with concrete values for its variables (and the concrete
/// reading's models for its uninterpreted functions): the bridge that checks the two
/// readings agree.
pub fn eval(root: &S, env: &HashMap<String, crate::bv::C>) -> crate::bv::C {
    use crate::bv::C;
    let mut memo: HashMap<S, C> = HashMap::new();
    fn go(s: &S, env: &HashMap<String, C>, memo: &mut HashMap<S, C>) -> C {
        if let Some(c) = memo.get(s) {
            return *c;
        }
        let r = match s.node() {
            Node::Var(n) => *env.get(n).unwrap_or_else(|| panic!("no value for {n}")),
            Node::Lit(x) => C::new(s.width(), *x),
            Node::Bin(op, a, b) => go(a, env, memo).bin(*op, &go(b, env, memo)),
            Node::Cmp(op, a, b) => go(a, env, memo).cmp(*op, &go(b, env, memo)),
            Node::Not(a) => go(a, env, memo).not(),
            Node::Ite(c, a, b) => {
                if go(c, env, memo).v != 0 {
                    go(a, env, memo)
                } else {
                    go(b, env, memo)
                }
            }
            Node::Extract(h, l, a) => go(a, env, memo).extract(*h, *l),
            Node::Concat(a, b) => go(a, env, memo).concat(&go(b, env, memo)),
            Node::Uf(n, args) => {
                let a: Vec<C> = args.iter().map(|x| go(x, env, memo)).collect();
                C::uf(n, &a, s.width())
            }
        };
        assert_eq!(r.w, s.width());
        memo.insert(s.clone(), r);
        r
    }
    go(root, env, &mut memo)
}

/// The SMT-LIB2 text of every lane op of [`crate::ops::all`]: one `define-fun` per
/// result, named `<op>` (vector result) and `<op>.sd` (lane bit), with parameters
/// `mode` and `s0`, `s1`... in declared order.
pub fn lane_ops_text() -> String {
    let mut out = String::from(
        "; RDNA2 lane semantics, generated by rdna2-sem. QF_UFBV.\n(set-logic QF_UFBV)\n",
    );
    let mut bodies = Vec::new();
    let mut roots = Vec::new();
    for op in crate::ops::all() {
        crate::bv::reset_terms();
        let mode = S::var("mode", 32);
        let names: Vec<String> = (0..op.src.len()).map(|i| format!("s{i}")).collect();
        let src: Vec<S> = op
            .src
            .iter()
            .zip(&names)
            .map(|(t, n)| S::var(n, t.width()))
            .collect();
        let r = (op.s)(&crate::ops::LaneIn {
            mode: mode.clone(),
            src,
        });
        let mut params: Vec<(&str, u32)> = vec![("mode", 32)];
        params.extend(
            op.src
                .iter()
                .zip(&names)
                .map(|(t, n)| (n.as_str(), t.width())),
        );
        if let Some(d) = &r.d {
            bodies.push(define_fun(op.name, &params, d));
            roots.push(d.clone());
        }
        if let Some(b) = &r.sd {
            bodies.push(define_fun(&format!("{}.sd", op.name), &params, b));
            roots.push(b.clone());
        }
    }
    let refs: Vec<&S> = roots.iter().collect();
    out.push_str(&declare_ufs(&symbols(&refs)));
    for b in bodies {
        out.push_str(&b);
        out.push('\n');
    }
    out
}
