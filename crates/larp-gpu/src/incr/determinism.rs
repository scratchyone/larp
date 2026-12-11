//! Whether a console program's outputs are a function of its inputs alone,
//! from its code: the half of the skip rule that is the program's.
//!
//! Conservative: a program is deterministic only if
//! - it makes no atomic access to any memory (buffer, flat, global, image,
//!   scalar, LDS or GDS, append and consume counters included): the order
//!   of a group's or a dispatch's atomics is the card's, and what they
//!   return or leave may change with it;
//! - it reads no clock or hardware placement (`s_memtime`,
//!   `s_memrealtime`, `s_getreg_b32`: which unit a wave ran on);
//! - every store to memory other threads may see is to its own thread's
//!   pixel of an image (a compute program, [`crate::render_graph::fusion`]'s
//!   address analysis: `x = groups.x * gx + tx`, and so on), so no two
//!   threads of a dispatch write one byte. Stores to buffer, flat or global
//!   memory, and image stores elsewhere, are not provably disjoint;
//! - its code is followed (no jump to an address in registers, no
//!   instruction the IR does not know).
//!
//! LDS stores that are not atomic are allowed: a group's threads write and
//! read it between its own barriers. A program that races on LDS is
//! nondeterministic and is not caught here (verify mode is what shows it).
//!
//! A deterministic program is also told apart by whether it may read what
//! it writes ([`Program::WriteOnly`]): no load through a descriptor that a
//! store also uses (the same register value, or loaded from the same place
//! by the same base and offset), and none through a descriptor whose origin
//! is not followed. The caller checks the rest at run time: that no view
//! the program reads lies over memory it writes through another view.

use std::collections::HashMap;

use larp_shader::gfx10::{Encoding, Fields, Operand};
use larp_shader::ir::{Exit, Inst, Program as Ir, Reg, Value};
use larp_shader::native::ComputeIo;

use super::engine::Program;

/// Where a descriptor's first dword came from: a scalar load (by its base
/// value and offset), or a value the analysis does not follow further.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Origin {
    Load(Value, i32, Option<Value>),
    Value(Value),
}

fn origin(defs: &HashMap<Value, &Inst>, inst: &Inst, rsrc: &Operand) -> Option<Origin> {
    let Operand::Scalar { code, .. } = *rsrc else { return None };
    let v = inst.read(Reg::S(code))?;
    let Some(def) = defs.get(&v) else { return Some(Origin::Value(v)) };
    // The dword's place among the load's: a load of 8 dwords into s[8:15]
    // gives s8 the dword at the offset, s9 the next one.
    let Fields::Smem { base: Operand::Scalar { code: base, .. }, offset, soffset, .. } = &def.fields else {
        return Some(Origin::Value(v));
    };
    if !def.name().starts_with("s_load") && !def.name().starts_with("s_buffer_load") {
        return Some(Origin::Value(v));
    }
    let k = def.writes.iter().position(|w| w.1 == v)? as i32;
    let base = def.read(Reg::S(*base))?;
    let soffset = match soffset {
        Operand::Scalar { code, .. } if *code != larp_shader::gfx10::NULL => Some(def.read(Reg::S(*code))?),
        _ => None,
    };
    Some(Origin::Load(base, offset + 4 * k, soffset))
}

/// Instructions that read a clock or where a wave runs.
const PLACEMENT: [&str; 3] = ["s_memtime", "s_memrealtime", "s_getreg_b32"];

/// The program `ir`'s class; `cs` for a compute program (whose image
/// stores may then be shown to be per-thread), `None` for any other stage
/// (whose stores never are).
pub(crate) fn of(ir: &Ir, cs: Option<&ComputeIo>) -> Program {
    let mut defs = HashMap::new();
    for b in &ir.blocks {
        for i in &b.insts {
            for &(_, v) in &i.writes {
                defs.insert(v, i);
            }
        }
    }
    let mut follow = cs.map(|cs| crate::render_graph::fusion::Follow::new(ir, cs));
    let mut stored: Vec<Option<Origin>> = Vec::new();
    let mut loaded: Vec<Option<Origin>> = Vec::new();
    for b in &ir.blocks {
        if b.exit == Exit::Indirect {
            return Program::Nondeterministic("s_setpc_b64");
        }
        for i in &b.insts {
            let name = i.name();
            if name.is_empty() {
                return Program::Nondeterministic("unknown instruction");
            }
            if name.contains("atomic") || name.starts_with("ds_gws") || name == "ds_ordered_count" || name == "ds_append" || name == "ds_consume" {
                return Program::Nondeterministic(name);
            }
            if PLACEMENT.contains(&name) {
                return Program::Nondeterministic(name);
            }
            match (i.machine.encoding, &i.fields) {
                (Encoding::Smem, _) if name.contains("store") => return Program::Nondeterministic(name),
                // LDS: plain reads, writes and lane exchanges only (its
                // atomics are named by their operation: ds_add_u32...).
                (Encoding::Ds, _) => {
                    let plain = ["ds_read", "ds_write", "ds_swizzle", "ds_permute", "ds_bpermute", "ds_nop"];
                    if !plain.iter().any(|p| name.starts_with(p)) || name.contains("xchg") {
                        return Program::Nondeterministic(name);
                    }
                }
                (Encoding::Mubuf | Encoding::Mtbuf, Fields::Buffer { rsrc, lds, .. }) => {
                    if name.contains("store") || *lds {
                        return Program::Nondeterministic(name);
                    }
                    loaded.push(origin(&defs, i, rsrc));
                }
                (Encoding::Flat | Encoding::Global, _) => {
                    if name.contains("store") {
                        return Program::Nondeterministic(name);
                    }
                    // A load by address: from anything, its own outputs among them.
                    loaded.push(None);
                }
                (Encoding::Mimg, Fields::Image { rsrc, .. }) => {
                    if name.starts_with("image_store") {
                        let own = follow.as_mut().is_some_and(|f| crate::render_graph::fusion::at_own_pixel(f, i));
                        if !own {
                            return Program::Nondeterministic(name);
                        }
                        stored.push(origin(&defs, i, rsrc));
                    } else if name.starts_with("image_load") {
                        loaded.push(origin(&defs, i, rsrc));
                    }
                    // Samples and gathers read shader views, which are never
                    // a program's outputs (unordered views are not sampled).
                }
                (Encoding::Mimg | Encoding::Mubuf | Encoding::Mtbuf, _) => return Program::Nondeterministic(name),
                _ => {}
            }
        }
    }
    let reads_outputs = loaded.iter().any(|l| match l {
        None => !stored.is_empty(),
        Some(o) => stored.iter().any(|s| s.is_none() || s.as_ref() == Some(o)),
    });
    if reads_outputs { Program::ReadsOutputs } else { Program::WriteOnly }
}

/// [`of`] for the shader container `container`'s one console program; not
/// deterministic when it holds no one program or its code does not build.
pub(crate) fn container(container: &[u8]) -> Program {
    use larp_shader::native::StageIo;
    use larp_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else { return Program::Nondeterministic("container") };
    let Some(part) = c.part(FourCC::DXIL) else { return Program::Nondeterministic("container") };
    let Ok(programs) = larp_shader::native_programs(part.data) else { return Program::Nondeterministic("container") };
    let [program] = programs.as_slice() else { return Program::Nondeterministic("programs") };
    let Ok(ir) = larp_shader::ir::build(&program.patched_code(), program.wave64, program.vgprs) else {
        return Program::Nondeterministic("ir");
    };
    match &program.io {
        StageIo::Cs(cs) => of(&ir, Some(cs)),
        _ => of(&ir, None),
    }
}
