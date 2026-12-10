//! Text form of a [`Function`] for tests and debugging (`{}` on a `Function`).

use std::fmt::{self, Write};

use crate::ir::{Function, Inst, Op, Region, Uniformity};

impl fmt::Display for Function {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "func wave{} {{", if self.wave64 { 64 } else { 32 })?;
        for (i, v) in self.vars.iter().enumerate() {
            writeln!(f, "  var ${i}: {} ({:?})", v.ty, v.kind)?;
        }
        regions(self, &self.body, 1, f)?;
        writeln!(f, "}}")
    }
}

fn regions(func: &Function, rs: &[Region], depth: usize, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let pad = "  ".repeat(depth);
    for r in rs {
        match r {
            Region::Block(is) => {
                for i in is {
                    writeln!(f, "{pad}{}", inst(func, i))?;
                }
            }
            Region::If { cond, then, els } => {
                writeln!(f, "{pad}if {cond} {{")?;
                regions(func, then, depth + 1, f)?;
                if !els.is_empty() {
                    writeln!(f, "{pad}}} else {{")?;
                    regions(func, els, depth + 1, f)?;
                }
                writeln!(f, "{pad}}}")?;
            }
            Region::Loop(b) => {
                writeln!(f, "{pad}loop {{")?;
                regions(func, b, depth + 1, f)?;
                writeln!(f, "{pad}}}")?;
            }
            Region::Break => writeln!(f, "{pad}break")?,
            Region::Continue => writeln!(f, "{pad}continue")?,
            Region::Return => writeln!(f, "{pad}return")?,
            Region::Discard => writeln!(f, "{pad}discard")?,
        }
    }
    Ok(())
}

/// One instruction: `%3: f32 = fmul %1, %2  ; b0.4` (`u` marks a uniform result).
pub fn inst(func: &Function, i: &Inst) -> String {
    let mut s = String::new();
    if let Some(d) = i.dst {
        let u = match func.values.get(d.0 as usize).map(|v| v.uniformity) {
            Some(Uniformity::Uniform) => " u",
            Some(Uniformity::QuadUniform) => " q",
            _ => "",
        };
        let inv = if func.invariant.contains(&d) { " !inv" } else { "" };
        let _ = write!(s, "{d}: {}{u}{inv} = ", i.ty);
    }
    s.push_str(&op_text(&i.op));
    for (k, a) in i.args.iter().enumerate() {
        let _ = write!(s, "{}{a}", if k == 0 { " " } else { ", " });
    }
    if !i.origin.is_none() {
        let _ = write!(s, "  ; b{}.{}", i.origin.block, i.origin.inst);
    }
    s
}

fn op_text(op: &Op) -> String {
    match op {
        Op::Const(bits) => {
            let parts: Vec<String> = bits.iter().map(|b| format!("{b:#x}")).collect();
            format!("const {}", parts.join(" "))
        }
        Op::VarGet(v) => format!("get {v}"),
        Op::VarSet(v) => format!("set {v}"),
        Op::Machine(m) => format!("machine {}", m.name().unwrap_or("?")),
        other => {
            let d = format!("{other:?}");
            let mut out = String::with_capacity(d.len());
            let mut prev_lower = false;
            for c in d.chars() {
                if c.is_ascii_uppercase() {
                    if prev_lower {
                        out.push('_');
                    }
                    out.push(c.to_ascii_lowercase());
                    prev_lower = false;
                } else {
                    prev_lower = c.is_ascii_lowercase() || c.is_ascii_digit();
                    out.push(c);
                }
            }
            out
        }
    }
}
