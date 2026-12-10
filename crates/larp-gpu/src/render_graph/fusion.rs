//! Whether two compute programs may run as one: the legality half of a
//! producer and consumer pass fusion (`LARP_OPT_PASS_FUSION`'s census in
//! `larp-gpu`'s `render_graph` counts the pairs it would apply to).
//!
//! A dispatch of a producer, a barrier, then a dispatch of a consumer on
//! the same grid of the same group size may run as one dispatch whose
//! threads run the producer's code and then the consumer's, if every
//! thread of the consumer depends only on the producer's same thread. This
//! module proves the plainest case of that from the programs' code alone
//! ([`pointwise`]): each program is pointwise, every image it loads or
//! stores is addressed at its own thread's pixel, `x = groups.x * gx + tx`
//! and `y = groups.y * gy + ty` exactly (the rest of the address uniform or
//! the z id the same way), and nothing else lets a thread see another's
//! work: no LDS, no group barrier, no buffer or flat memory, no sampling
//! (filters and implicit derivatives read neighbours), no lane exchanges
//! or wave votes. Two such programs with one group size may be fused
//! ([`fusable`]): a thread of the consumer reads a pixel only its own
//! producer thread wrote, and writes one only its own producer thread
//! read. Anything the analysis cannot follow refuses ([`Refusal`]).
//!
//! It lives here, not in `larp-shader`, so that the translations' cache
//! keys (`larp_shader::sources`) stay as they are: nothing translated
//! reads it.
//!
//! It is a prototype: no fused program is made from it. Making one also
//! needs both programs' bindings in one root signature, the consumer's
//! entry registers saved across the producer, the producer's early ends
//! turned into jumps to the consumer, and the consumer's loads of the
//! producer's pixels forwarded from registers.

use std::collections::HashMap;

use larp_shader::gfx10::{Encoding, Fields, Operand};
use larp_shader::io::Input;
use larp_shader::ir::{Inst, Program, Reg, Value};
use larp_shader::native::ComputeIo;

/// Why a program is not pointwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// It uses LDS or GDS.
    Shared,
    /// It waits at the group barrier.
    Barrier,
    /// It reads or writes buffer, flat or global memory.
    Memory,
    /// It samples or gathers an image.
    Sample,
    /// It exchanges values between lanes, or computes on lane masks.
    Lanes,
    /// An image address that is not its thread's pixel, or not followed.
    Address,
    /// Code the analysis does not follow (an indirect jump, an unknown opcode).
    Code,
}

/// `c + uniform + Σ g[i]·gid.i + t[i]·tid.i` over a program's group and
/// thread ids; `uniform`: an unknown term the same in every thread of a
/// dispatch (user data, constant loads).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Affine {
    c: i64,
    g: [i64; 3],
    t: [i64; 3],
    uniform: bool,
}

impl Affine {
    fn constant(c: i64) -> Affine {
        Affine { c, ..Affine::default() }
    }

    fn uniform() -> Affine {
        Affine { uniform: true, ..Affine::default() }
    }

    /// Its value, if it is a known constant.
    fn value(&self) -> Option<i64> {
        (!self.uniform && self.g == [0; 3] && self.t == [0; 3]).then_some(self.c)
    }

    /// The same in every thread of a dispatch.
    fn is_uniform(&self) -> bool {
        self.g == [0; 3] && self.t == [0; 3]
    }

    fn add(self, o: Affine) -> Affine {
        let mut out = self;
        out.c = out.c.wrapping_add(o.c);
        for i in 0..3 {
            out.g[i] += o.g[i];
            out.t[i] += o.t[i];
        }
        out.uniform |= o.uniform;
        out
    }

    fn scale(self, k: i64) -> Affine {
        if k == 0 {
            return Affine::constant(0);
        }
        Affine {
            c: self.c.wrapping_mul(k),
            g: self.g.map(|x| x * k),
            t: self.t.map(|x| x * k),
            uniform: self.uniform,
        }
    }

    fn mul(self, o: Affine) -> Option<Affine> {
        match (self.value(), o.value()) {
            (_, Some(k)) => Some(self.scale(k)),
            (Some(k), _) => Some(o.scale(k)),
            _ if self.is_uniform() && o.is_uniform() => Some(Affine::uniform()),
            _ => None,
        }
    }

    /// Whether it is component `i` of the canonical pixel of a group of
    /// `threads`: `threads[i]·gid.i + tid.i`.
    fn is_pixel(&self, i: usize, threads: [u32; 3]) -> bool {
        let mut want = Affine::default();
        want.g[i] = i64::from(threads[i]);
        want.t[i] = 1;
        *self == want
    }
}

/// Follows values to their definitions.
pub(crate) struct Follow<'a> {
    defs: HashMap<Value, &'a Inst>,
    ids: HashMap<Value, Input>,
    inputs: HashMap<Value, ()>,
    threads: [u32; 3],
    memo: HashMap<Value, Option<Affine>>,
}

impl<'a> Follow<'a> {
    pub(crate) fn new(p: &'a Program, cs: &ComputeIo) -> Follow<'a> {
        let mut defs = HashMap::new();
        for b in &p.blocks {
            for i in &b.insts {
                for &(_, v) in &i.writes {
                    defs.insert(v, i);
                }
            }
        }
        let (groups, _) = cs.system_sgprs();
        let mut by_reg: HashMap<Reg, Input> = (0..3u8).map(|c| (Reg::V(c), Input::ThreadIdInGroup(c))).collect();
        for (c, s) in groups.into_iter().enumerate() {
            if let Some(s) = s {
                by_reg.insert(Reg::S(s), Input::GroupId(c as u8));
            }
        }
        let user = cs.user_sgprs();
        let mut ids = HashMap::new();
        let mut inputs = HashMap::new();
        for &(reg, v) in &p.inputs {
            match by_reg.get(&reg) {
                // Thread ids arrive in v0-v2 only as many as the program asks for.
                Some(&Input::ThreadIdInGroup(c)) if c >= cs.thread_id_vgprs() => {}
                Some(&input) => {
                    ids.insert(v, input);
                }
                None if matches!(reg, Reg::S(s) if s < user) => {
                    inputs.insert(v, ());
                }
                None => {}
            }
        }
        Follow { defs, ids, inputs, threads: cs.threads, memo: HashMap::new() }
    }

    /// What `op`, read by `inst`, holds.
    fn operand(&mut self, inst: &Inst, op: &Operand) -> Option<Affine> {
        match *op {
            Operand::Vector { reg, dwords: 1 } => self.value(inst.read(Reg::V(reg))?),
            Operand::Scalar { code, dwords: 1 } if code < 106 => self.value(inst.read(Reg::S(code))?),
            Operand::Const(c @ 128..=192) => Some(Affine::constant(i64::from(c) - 128)),
            Operand::Const(c @ 193..=208) => Some(Affine::constant(192 - i64::from(c))),
            Operand::Literal(v) => Some(Affine::constant(i64::from(v))),
            _ => None,
        }
    }

    fn value(&mut self, v: Value) -> Option<Affine> {
        if let Some(&known) = self.memo.get(&v) {
            return known;
        }
        // Cycles through phis end here.
        self.memo.insert(v, None);
        let out = self.define(v);
        self.memo.insert(v, out);
        out
    }

    fn define(&mut self, v: Value) -> Option<Affine> {
        match self.ids.get(&v) {
            Some(Input::GroupId(c)) => {
                let mut a = Affine::default();
                a.g[usize::from(*c)] = 1;
                return Some(a);
            }
            Some(Input::ThreadIdInGroup(c)) => {
                let mut a = Affine::default();
                a.t[usize::from(*c)] = 1;
                return Some(a);
            }
            _ => {}
        }
        if self.inputs.contains_key(&v) {
            return Some(Affine::uniform());
        }
        let inst = *self.defs.get(&v)?;
        // A scalar load: the same in every thread.
        if let Fields::Smem { .. } = inst.fields {
            return Some(Affine::uniform());
        }
        let (dst, src): (&Operand, &[Operand]) = match &inst.fields {
            Fields::Valu(valu) if valu.dpp.is_none() && valu.sdwa.is_none() && valu.neg == 0 && valu.abs == 0 => {
                (valu.dst.as_ref()?, &valu.src)
            }
            Fields::Sop { dst: Some(dst), src, imm: None } => (dst, src),
            _ => return None,
        };
        // Only the destination's first dword.
        let first = match *dst {
            Operand::Vector { reg, .. } => Reg::V(reg),
            Operand::Scalar { code, .. } => Reg::S(code),
            _ => return None,
        };
        if inst.write(first) != Some(v) {
            return None;
        }
        let mut s = |k: usize| -> Option<Affine> {
            let op = src.get(k)?;
            self.operand(inst, op)
        };
        let shifted = |a: Affine, by: Affine| -> Option<Affine> {
            let by = by.value().filter(|b| (0..31).contains(b))?;
            Some(a.scale(1 << by))
        };
        match inst.name() {
            "v_mov_b32" | "s_mov_b32" => s(0),
            "v_readfirstlane_b32" => s(0).filter(Affine::is_uniform),
            "v_add_nc_u32" | "v_add_u32" | "v_add_co_u32" | "s_add_u32" | "s_add_i32" => Some(s(0)?.add(s(1)?)),
            "v_add3_u32" => Some(s(0)?.add(s(1)?).add(s(2)?)),
            "v_sub_nc_u32" | "v_sub_co_u32" | "s_sub_u32" | "s_sub_i32" => Some(s(0)?.add(s(1)?.scale(-1))),
            "v_subrev_nc_u32" | "v_subrev_co_u32" => Some(s(1)?.add(s(0)?.scale(-1))),
            "v_mul_u32_u24" | "v_mul_i32_i24" | "v_mul_lo_u32" | "s_mul_i32" => s(0)?.mul(s(1)?),
            "v_mad_u32_u24" | "v_mad_i32_i24" => Some(s(0)?.mul(s(1)?)?.add(s(2)?)),
            "v_lshlrev_b32" => shifted(s(1)?, s(0)?),
            "s_lshl_b32" => shifted(s(0)?, s(1)?),
            "v_lshl_add_u32" => Some(shifted(s(0)?, s(1)?)?.add(s(2)?)),
            "v_or_b32" | "s_or_b32" => {
                let (a, b) = (s(0)?, s(1)?);
                self.disjoint(a, b).then(|| a.add(b))
            }
            "v_lshl_or_b32" => {
                let (a, b) = (shifted(s(0)?, s(1)?)?, s(2)?);
                self.disjoint(a, b).then(|| a.add(b))
            }
            _ => None,
        }
    }

    /// Whether `a | b` is `a + b`: one side a thread id below the group's
    /// size, the other a known constant multiple of a power of two at
    /// least that size, and nothing else.
    fn disjoint(&self, a: Affine, b: Affine) -> bool {
        let thread = |x: &Affine| {
            let mut ids = (0..3).filter(|&i| x.t[i] != 0);
            let (first, more) = (ids.next()?, ids.next());
            (!x.uniform && x.c == 0 && x.g == [0; 3] && more.is_none() && x.t[first] == 1).then_some(first)
        };
        let aligned = |x: &Affine, size: u32| {
            let size = i64::from(size.next_power_of_two());
            !x.uniform
                && x.t == [0; 3]
                && x.c.rem_euclid(size) == 0
                && x.g.iter().all(|&k| k.rem_euclid(size) == 0)
        };
        match (thread(&a), thread(&b)) {
            (Some(i), _) => aligned(&b, self.threads[i]),
            (_, Some(i)) => aligned(&a, self.threads[i]),
            _ => false,
        }
    }
}

/// Address components of an image instruction of dimension `dim`
/// (`MIMG` `DIM`: 1D, 2D, 3D, cube, 1D array, 2D array, 2D MSAA, 2D MSAA
/// array): the spatial ones, then the slice, face or sample ones.
fn components(dim: u8) -> Option<(usize, usize)> {
    Some(match dim {
        0 => (1, 0),
        1 => (2, 0),
        2 => (3, 0),
        3 | 5 | 6 => (2, 1),
        4 => (1, 1),
        7 => (2, 2),
        _ => return None,
    })
}

/// Whether the image instruction `inst` loads or stores at its thread's
/// pixel only.
pub(crate) fn at_own_pixel(f: &mut Follow, inst: &Inst) -> bool {
    let Fields::Image { addr, dim, a16, .. } = &inst.fields else {
        return false;
    };
    let Some((spatial, rest)) = components(*dim) else {
        return false;
    };
    if *a16 {
        return false;
    }
    let mut regs = Vec::new();
    for op in addr {
        match *op {
            Operand::Vector { reg, dwords } => regs.extend((0..dwords).map(|k| reg + k)),
            _ => return false,
        }
    }
    let name = inst.name();
    let mip = usize::from(name.contains("_mip"));
    if regs.len() < spatial + rest + mip {
        return false;
    }
    let threads = f.threads;
    let mut at = |k: usize| inst.read(Reg::V(regs[k])).and_then(|v| f.value(v));
    for i in 0..spatial {
        let Some(c) = at(i) else { return false };
        // A 3D image's depth: the z pixel, or one slice the whole dispatch shares.
        if !(c.is_pixel(i, threads) || i == 2 && c.is_uniform()) {
            return false;
        }
    }
    (spatial..spatial + rest + mip).all(|k| at(k).is_some_and(|c| c.is_uniform() || c.is_pixel(2, threads)))
}

/// Lane exchanges: what a lane gets from another.
const LANES: [&str; 7] = [
    "v_readlane_b32",
    "v_writelane_b32",
    "v_permlane16_b32",
    "v_permlanex16_b32",
    "v_mbcnt_lo_u32_b32",
    "v_mbcnt_hi_u32_b32",
    "v_readfirstlane_b32",
];

/// The lane masks a lane's own values made: the lanes of compares that
/// read a vector register (EXEC as `v_cmpx` writes it among them), and
/// what [`flows`] makes of them.
fn varying(p: &Program) -> std::collections::HashSet<Value> {
    let mut out = std::collections::HashSet::new();
    loop {
        let before = out.len();
        for i in p.blocks.iter().flat_map(|b| &b.insts) {
            // A compare of scalars alone gives every lane one answer.
            let compare = i.name().starts_with("v_cmp")
                && !matches!(&i.fields, Fields::Valu(v) if v.src.iter().all(|op| !matches!(op, Operand::Vector { .. })));
            let flows = matches!(i.machine.encoding, Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk)
                && flows(i, &out)
                && i.reads.iter().any(|r| out.contains(&r.1));
            for &(reg, v) in &i.writes {
                if (compare && !matches!(reg, Reg::V(_))) || flows {
                    out.insert(v);
                }
            }
        }
        for b in &p.blocks {
            for phi in &b.phis {
                if phi.args.iter().any(|a| out.contains(a)) {
                    out.insert(phi.value);
                }
            }
        }
        if out.len() == before {
            return out;
        }
    }
}

/// Whether the compute program `p` (laid out as `cs` says) is pointwise:
/// see the module's text.
pub(crate) fn pointwise(p: &Program, cs: &ComputeIo) -> Result<(), Refusal> {
    refusal(p, cs).map_err(|(why, _)| why)
}

/// [`pointwise`], with the name of the first instruction that refuses.
pub(crate) fn refusal(p: &Program, cs: &ComputeIo) -> Result<(), (Refusal, &'static str)> {
    refusal_with(p, cs, false)
}

/// [`refusal`]; with `buffer_loads`, loads of buffer memory pass: the
/// caller is to show at run time that they read nothing the other program
/// of the pair writes (the census's measure of that further class).
pub(crate) fn refusal_with(p: &Program, cs: &ComputeIo, buffer_loads: bool) -> Result<(), (Refusal, &'static str)> {
    let mut f = Follow::new(p, cs);
    let masks = masks(p);
    let varying = varying(p);
    for b in &p.blocks {
        if b.exit == larp_shader::ir::Exit::Indirect {
            return Err((Refusal::Code, "s_setpc_b64"));
        }
        for (at, i) in b.insts.iter().enumerate() {
            let name = i.name();
            if name.is_empty() {
                return Err((Refusal::Code, name));
            }
            match i.machine.encoding {
                Encoding::Smem if name.contains("store") || name.contains("atomic") => {
                    return Err((Refusal::Memory, name));
                }
                Encoding::Ds => return Err((Refusal::Shared, name)),
                Encoding::Mubuf | Encoding::Mtbuf if buffer_loads && name.starts_with("buffer_load") && !name.contains("lds") => {}
                Encoding::Mubuf | Encoding::Mtbuf | Encoding::Flat | Encoding::Global => {
                    return Err((Refusal::Memory, name));
                }
                Encoding::Mimg => {
                    if name.starts_with("image_sample") || name.starts_with("image_gather") || name == "image_get_lod" {
                        return Err((Refusal::Sample, name));
                    }
                    if name.starts_with("image_load") || name.starts_with("image_store") || name.starts_with("image_atomic") {
                        if !at_own_pixel(&mut f, i) {
                            return Err((Refusal::Address, name));
                        }
                    } else if name != "image_get_resinfo" {
                        return Err((Refusal::Code, name));
                    }
                }
                Encoding::Sopp if name == "s_barrier" => return Err((Refusal::Barrier, name)),
                Encoding::Vop1 | Encoding::Vop2 | Encoding::Vop3 | Encoding::Vopc | Encoding::Vop3p => {
                    if let Fields::Valu(v) = &i.fields
                        && v.dpp.is_some()
                    {
                        return Err((Refusal::Lanes, name));
                    }
                    if name == "v_readfirstlane_b32" {
                        let uniform = i.writes.first().and_then(|&(_, v)| f.value(v)).is_some_and(|a| a.is_uniform());
                        if !(uniform || scalar_made(&b.insts[..at], i)) {
                            return Err((Refusal::Lanes, name));
                        }
                    } else if LANES.contains(&name) {
                        return Err((Refusal::Lanes, name));
                    }
                }
                Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk => {
                    if i.reads.iter().any(|r| masks.contains(&r.1)) && !flows(i, &masks) {
                        return Err((Refusal::Lanes, name));
                    }
                }
                // A branch on lanes' own values made one bit: a vote.
                Encoding::Sopp
                    if (name.starts_with("s_cbranch_scc") || name.starts_with("s_cbranch_vcc"))
                        && i.reads.iter().any(|r| varying.contains(&r.1)) =>
                {
                    return Err((Refusal::Lanes, name));
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Whether the vector register `first` (a `v_readfirstlane_b32`) reads
/// holds one value in every lane it can read: written earlier in its block
/// (`before`), with no change of EXEC since, by a vector instruction that
/// reads only scalars and constants (no lane masks).
fn scalar_made(before: &[Inst], first: &Inst) -> bool {
    use larp_shader::ir::{EXEC, VCC};
    let Some(&(reg @ Reg::V(_), v)) = first.reads.iter().find(|r| matches!(r.0, Reg::V(_))) else {
        return false;
    };
    let Some(def) = before.iter().rposition(|i| i.write(reg) == Some(v)) else {
        return false;
    };
    let exec = [Reg::S(EXEC), Reg::S(EXEC + 1)];
    if before[def + 1..].iter().any(|i| i.writes.iter().any(|w| exec.contains(&w.0))) {
        return false;
    }
    let d = &before[def];
    let Fields::Valu(valu) = &d.fields else { return false };
    valu.dpp.is_none()
        && !LANES.contains(&d.name())
        && valu.src.iter().all(|op| matches!(op, Operand::Scalar { .. } | Operand::Const(_) | Operand::Literal(_)))
        && !valu.src.iter().any(|op| matches!(op, Operand::Scalar { code, .. } if (VCC..VCC + 2).contains(code) || (EXEC..EXEC + 2).contains(code)))
}

/// Scalar instructions that may take lane masks: they move EXEC for
/// branches (`s_and_saveexec_b64`...) and combine masks without making a
/// value of them.
const MASK_FLOW: [&str; 24] = [
    "s_mov_b32",
    "s_mov_b64",
    "s_and_b32",
    "s_and_b64",
    "s_or_b32",
    "s_or_b64",
    "s_xor_b32",
    "s_xor_b64",
    "s_andn2_b32",
    "s_andn2_b64",
    "s_orn2_b32",
    "s_orn2_b64",
    "s_and_saveexec_b32",
    "s_and_saveexec_b64",
    "s_or_saveexec_b32",
    "s_or_saveexec_b64",
    "s_xor_saveexec_b32",
    "s_xor_saveexec_b64",
    "s_andn2_saveexec_b32",
    "s_andn2_saveexec_b64",
    "s_andn2_wrexec_b32",
    "s_andn2_wrexec_b64",
    // Whole quads on: no value is made of the mask.
    "s_wqm_b32",
    "s_wqm_b64",
];

/// Whether scalar instruction `i` only moves or combines lane masks
/// ([`MASK_FLOW`]), or picks one by a condition no mask made
/// (`s_cselect_b32 s5, exec_lo, 0` after a compare of scalars: the
/// compiler's lane mask of a uniform condition).
fn flows(i: &Inst, masks: &std::collections::HashSet<Value>) -> bool {
    let name = i.name();
    MASK_FLOW.contains(&name)
        || name.starts_with("s_cselect_b") && i.read(Reg::Scc).is_some_and(|scc| !masks.contains(&scc))
}

/// The values that hold lane masks or come of them: EXEC and VCC as
/// anything writes them, a compare's lanes, and what masks make through
/// [`MASK_FLOW`] (SCC among them, which a branch then reads).
fn masks(p: &Program) -> std::collections::HashSet<Value> {
    use larp_shader::ir::{EXEC, VCC};
    let lane_regs = [Reg::S(EXEC), Reg::S(EXEC + 1), Reg::S(VCC), Reg::S(VCC + 1)];
    let mut out: std::collections::HashSet<Value> =
        p.inputs.iter().filter(|(r, _)| lane_regs.contains(r)).map(|&(_, v)| v).collect();
    loop {
        let before = out.len();
        for i in p.blocks.iter().flat_map(|b| &b.insts) {
            let name = i.name();
            let compare = name.starts_with("v_cmp");
            let flows = flows(i, &out) && i.reads.iter().any(|r| out.contains(&r.1));
            for &(reg, v) in &i.writes {
                if lane_regs.contains(&reg) || (compare && !matches!(reg, Reg::V(_))) || flows {
                    out.insert(v);
                }
            }
        }
        for b in &p.blocks {
            for phi in &b.phis {
                if phi.args.iter().any(|a| out.contains(a)) {
                    out.insert(phi.value);
                }
            }
        }
        if out.len() == before {
            return out;
        }
    }
}

/// Whether the console compute program in the shader container
/// `container` is pointwise ([`pointwise`]); false when it holds no one
/// compute program or its code does not build.
pub(crate) fn container_pointwise(container: &[u8]) -> bool {
    use larp_shader::native::StageIo;
    use larp_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else { return false };
    let Some(part) = c.part(FourCC::DXIL) else { return false };
    let Ok(programs) = larp_shader::native_programs(part.data) else { return false };
    let [program] = programs.as_slice() else { return false };
    let StageIo::Cs(cs) = &program.io else { return false };
    let Ok(ir) = larp_shader::ir::build(&program.patched_code(), program.wave64, program.vgprs) else {
        return false;
    };
    pointwise(&ir, cs).is_ok()
}

/// Whether a dispatch of `producer` then one of `consumer`, on one grid,
/// may run as one dispatch of both programs in turn, each thread the
/// producer's then the consumer's: both pointwise ([`pointwise`]) with one
/// group size. The grids' sameness is the caller's to check.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn fusable(producer: (&Program, &ComputeIo), consumer: (&Program, &ComputeIo)) -> Result<(), Refusal> {
    if producer.1.threads != consumer.1.threads {
        return Err(Refusal::Address);
    }
    pointwise(producer.0, producer.1)?;
    pointwise(consumer.0, consumer.1)
}

#[cfg(test)]
#[path = "fusion_tests.rs"]
mod tests;
