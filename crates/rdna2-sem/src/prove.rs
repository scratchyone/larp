// SPDX-License-Identifier: GPL-3.0-or-later
//! Equivalence queries: is `a == b` for every value of the free variables (under
//! the assumptions)? The query is SMT-LIB2 text, solved by an external solver
//! (`RDNA2_SEM_SOLVER`, default `bitwuzla`), so the choice of solver stays open.

use crate::bv::{Bv, S};
use crate::smt;
use std::io::Write;
use std::process::{Command, Stdio};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// No assignment tells them apart.
    Proven,
    /// The solver's model of a counterexample (raw `get-value` text).
    Differs(String),
    Unknown(String),
}

/// The SMT-LIB2 text asking for an assignment where `a != b` while every
/// assumption (1-bit terms) holds.
pub fn query(a: &S, b: &S, assume: &[S]) -> String {
    assert_eq!(a.width(), b.width());
    let mut roots = vec![a, b];
    roots.extend(assume.iter());
    let syms = smt::symbols(&roots);
    let mut q = String::from("(set-logic QF_UFBV)\n(set-option :produce-models true)\n");
    for (n, w) in &syms.vars {
        q.push_str(&format!("(declare-const {} {})\n", quote(n), smt::sort(*w)));
    }
    q.push_str(&smt::declare_ufs(&syms));
    for c in assume {
        assert_eq!(c.width(), 1);
        q.push_str(&format!("(assert (= {} #b1))\n", smt::expr(c)));
    }
    q.push_str(&format!(
        "(assert (not (= {} {})))\n(check-sat)\n",
        smt::expr(a),
        smt::expr(b)
    ));
    let vars: Vec<String> = syms.vars.keys().map(|n| quote(n)).collect();
    if !vars.is_empty() {
        q.push_str(&format!("(get-value ({}))\n", vars.join(" ")));
    }
    q
}

fn quote(n: &str) -> String {
    if n.chars()
        .all(|c| c.is_ascii_alphanumeric() || "_.$-".contains(c))
    {
        n.to_string()
    } else {
        format!("|{n}|")
    }
}

/// Runs [`query`] through the solver.
pub fn equiv(a: &S, b: &S, assume: &[S]) -> Verdict {
    let q = query(a, b, assume);
    let solver = std::env::var("RDNA2_SEM_SOLVER").unwrap_or_else(|_| "bitwuzla".into());
    let mut parts = solver.split_whitespace();
    let prog = parts.next().unwrap();
    let child = Command::new(prog)
        .args(parts)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => return Verdict::Unknown(format!("cannot run {solver}: {e}")),
    };
    child.stdin.take().unwrap().write_all(q.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let first = text.lines().next().unwrap_or("").trim();
    match first {
        "unsat" => Verdict::Proven,
        "sat" => Verdict::Differs(text.lines().skip(1).collect::<Vec<_>>().join("\n")),
        _ => Verdict::Unknown(format!("{text}{}", String::from_utf8_lossy(&out.stderr))),
    }
}
