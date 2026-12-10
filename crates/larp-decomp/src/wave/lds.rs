//! LDS lane privacy: whether no two threads of a group ever touch the same LDS byte, so LDS
//! carries nothing between lanes (in particular nothing between the two 32-lane halves of a
//! console wave, which the console orders by lockstep and a 32-lane host does not).
//!
//! Every LDS access's address must be `L(x, y, z) + U + k`: `L` linear in the thread's group
//! id components with constant coefficients (the same `L` for every access), `U` one uniform
//! value (the same SSA value, or none, for every access), `k` a constant per access. Then two
//! different threads `t1 != t2` touch the same byte only if `|L(t1) - L(t2)|` is within the
//! spread of the accesses' `[k, k + size)` ranges; the minimum `|L(t1) - L(t2)|` over the group
//! is computed exactly by enumerating the group's thread ids (at most 1024). Barriers are not
//! needed for the argument: no byte is shared at all. Anything else (unknown address forms,
//! different `L` or `U`) is "not private".

use std::collections::HashMap;

use larp_shader::gfx10::{Fields, Operand};
use larp_shader::ir::{Program, Reg, Value};

/// `coef · (x, y, z) + base + k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Aff {
    coef: [i64; 3],
    base: Option<Value>,
    k: i64,
}

impl Aff {
    fn konst(k: i64) -> Aff {
        Aff { coef: [0; 3], base: None, k }
    }
    fn add(a: Aff, b: Aff) -> Option<Aff> {
        let base = match (a.base, b.base) {
            (Some(_), Some(_)) => return None,
            (x, None) | (None, x) => x,
        };
        Some(Aff { coef: [a.coef[0] + b.coef[0], a.coef[1] + b.coef[1], a.coef[2] + b.coef[2]], base, k: a.k + b.k })
    }
    fn scale(a: Aff, m: i64) -> Option<Aff> {
        if a.base.is_some() && m != 1 {
            return None;
        }
        Some(Aff { coef: a.coef.map(|c| c * m), base: a.base, k: a.k * m })
    }
}

fn inline(code: u8) -> Option<i64> {
    match code {
        128..=192 => Some(i64::from(code) - 128),
        193..=208 => Some(-(i64::from(code) - 192)),
        _ => None,
    }
}

/// Bytes an LDS instruction touches at each of its addresses, and the constant offsets.
fn shape(name: &str, offset0: u8, offset1: u8) -> Option<Vec<(i64, i64)>> {
    let single = i64::from(offset0) | i64::from(offset1) << 8;
    let size = |n: &str| -> Option<i64> {
        Some(if n.ends_with("b128") {
            16
        } else if n.ends_with("b96") {
            12
        } else if n.ends_with("b64") || n.ends_with("u64") || n.ends_with("i64") || n.ends_with("f64") {
            8
        } else if n.ends_with("b32") || n.ends_with("u32") || n.ends_with("i32") || n.ends_with("f32") {
            4
        } else if n.ends_with("b16") || n.ends_with("u16") || n.ends_with("i16") || n.contains("_d16") {
            2
        } else if n.ends_with("b8") || n.ends_with("u8") || n.ends_with("i8") {
            1
        } else {
            return None;
        })
    };
    if name.contains("2st64") || name.contains("2_") {
        let s = size(name)?;
        let unit = if name.contains("st64") { s * 64 } else { s };
        return Some(vec![(i64::from(offset0) * unit, s), (i64::from(offset1) * unit, s)]);
    }
    Some(vec![(single, size(name)?)])
}

/// Whether every LDS access of `p` is private to its thread, in a group of `threads`.
pub fn private(p: &Program, threads: [u32; 3]) -> bool {
    why(p, threads).is_ok()
}

/// [`private`], with what stopped it: the opcode that made an address that is not affine, or
/// the kind of mismatch.
pub fn why(p: &Program, threads: [u32; 3]) -> Result<(), String> {
    // thread id components: v0, v1, v2 of a compute program's inputs (as many as the group uses)
    let mut aff: HashMap<Value, Aff> = HashMap::new();
    for &(r, v) in &p.inputs {
        match r {
            Reg::V(c @ 0..=2) if threads[c as usize] > 1 || c == 0 => {
                let mut coef = [0; 3];
                coef[c as usize] = 1;
                aff.insert(v, Aff { coef, base: None, k: 0 });
            }
            Reg::S(_) => {
                aff.insert(v, Aff { coef: [0; 3], base: Some(v), k: 0 });
            }
            _ => {}
        }
    }
    let mut accesses: Vec<(Aff, Vec<(i64, i64)>)> = Vec::new();
    for block in &p.blocks {
        for inst in &block.insts {
            let n = inst.name();
            let get = |op: &Operand, aff: &HashMap<Value, Aff>| -> Option<Aff> {
                match *op {
                    Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).and_then(|v| aff.get(&v).copied()),
                    Operand::Scalar { code, .. } => inst.read(Reg::S(code)).map(|v| aff.get(&v).copied().unwrap_or(Aff { coef: [0; 3], base: Some(v), k: 0 })),
                    Operand::Const(c) => inline(c).map(Aff::konst),
                    Operand::Literal(l) => Some(Aff::konst(i64::from(l as i32))),
                    _ => None,
                }
            };
            match &inst.fields {
                Fields::Valu(v) if v.dpp.is_none() && v.sdwa.is_none() && v.abs == 0 && v.neg == 0 && !v.clamp && v.omod == 0 => {
                    let s: Vec<Option<Aff>> = v.src.iter().map(|o| get(o, &aff)).collect();
                    let konst = |a: Option<Aff>| a.filter(|a| a.coef == [0; 3] && a.base.is_none()).map(|a| a.k);
                    let r = match (n, s.as_slice()) {
                        ("v_mov_b32", [a]) => *a,
                        ("v_add_nc_u32" | "v_add_u32" | "v_add_co_u32", [a, b, ..]) => a.zip(*b).and_then(|(a, b)| Aff::add(a, b)),
                        ("v_sub_nc_u32", [a, b]) => a.zip(b.and_then(|b| Aff::scale(b, -1))).and_then(|(a, b)| Aff::add(a, b)),
                        ("v_lshlrev_b32", [k, a]) => konst(*k).filter(|k| (0..31).contains(k)).and_then(|k| a.and_then(|a| Aff::scale(a, 1 << k))),
                        ("v_mul_lo_u32" | "v_mul_u32_u24" | "v_mul_i32_i24", [a, b]) => match (konst(*a), konst(*b)) {
                            (Some(k), _) => b.and_then(|b| Aff::scale(b, k)),
                            (_, Some(k)) => a.and_then(|a| Aff::scale(a, k)),
                            _ => None,
                        },
                        ("v_lshl_add_u32", [a, k, b]) => konst(*k)
                            .filter(|k| (0..31).contains(k))
                            .and_then(|k| a.and_then(|a| Aff::scale(a, 1 << k)))
                            .zip(*b)
                            .and_then(|(a, b)| Aff::add(a, b)),
                        ("v_mad_u32_u24" | "v_mad_i32_i24", [a, b, c]) => {
                            let m = match (konst(*a), konst(*b)) {
                                (Some(k), _) => b.and_then(|b| Aff::scale(b, k)),
                                (_, Some(k)) => a.and_then(|a| Aff::scale(a, k)),
                                _ => None,
                            };
                            m.zip(*c).and_then(|(m, c)| Aff::add(m, c))
                        }
                        ("v_add3_u32", [a, b, c]) => a.zip(*b).and_then(|(a, b)| Aff::add(a, b)).zip(*c).and_then(|(ab, c)| Aff::add(ab, c)),
                        _ => None,
                    };
                    // (u32 wrap: the group's addresses are small; a wrapped form is still
                    // affine mod 2^32, and LDS addresses are compared mod 2^32 below 64 KiB)
                    if let Some(r) = r {
                        for &(reg, w) in &inst.writes {
                            if matches!(reg, Reg::V(_)) {
                                aff.insert(w, r);
                            }
                        }
                    }
                }
                Fields::Ds { addr, offset0, offset1, gds: false, .. } if !n.starts_with("ds_swizzle") && !n.contains("permute") && !n.starts_with("ds_nop") => {
                    let Some(a) = addr.as_ref().and_then(|o| get(o, &aff)) else {
                        let v = match addr {
                            Some(Operand::Vector { reg, .. }) => inst.read(Reg::V(*reg)),
                            _ => None,
                        };
                        let def = v.and_then(|v| {
                            p.blocks.iter().flat_map(|b| &b.insts).find(|i| i.writes.iter().any(|&(_, w)| w == v)).map(|i| i.name())
                        });
                        return Err(format!("addr:{}", def.unwrap_or("phi/input")));
                    };
                    let Some(sh) = shape(n, *offset0, *offset1) else { return Err(format!("shape:{n}")) };
                    accesses.push((a, sh));
                }
                _ => {}
            }
        }
    }
    let Some(&(first, _)) = accesses.first() else { return Ok(()) };
    if accesses.iter().any(|(a, _)| a.coef != first.coef) {
        return Err("coef".into());
    }
    if accesses.iter().any(|(a, _)| a.base != first.base) {
        return Err("base".into());
    }
    // byte span of [k + off, k + off + size) over all accesses
    let lo = accesses.iter().flat_map(|(a, sh)| sh.iter().map(move |&(o, _)| a.k + o)).min().unwrap_or(0);
    let hi = accesses.iter().flat_map(|(a, sh)| sh.iter().map(move |&(o, s)| a.k + o + s)).max().unwrap_or(0);
    let span = hi - lo;
    // smallest distance between two threads' L
    let mut ls: Vec<i64> = Vec::new();
    for z in 0..threads[2].max(1) {
        for y in 0..threads[1].max(1) {
            for x in 0..threads[0].max(1) {
                ls.push(first.coef[0] * i64::from(x) + first.coef[1] * i64::from(y) + first.coef[2] * i64::from(z));
            }
        }
    }
    ls.sort_unstable();
    let min_gap = ls.windows(2).map(|w| w[1] - w[0]).min().unwrap_or(i64::MAX);
    if min_gap >= span && min_gap > 0 { Ok(()) } else { Err(format!("gap {min_gap} span {span}")) }
}
