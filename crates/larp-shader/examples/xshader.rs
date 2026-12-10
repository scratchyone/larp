//! xshader <created-shaders.bin> <created-pipelines.bin> <out-dir> [threads]
//!
//! Cross-shader and whole-shader opportunity census (decomp T7). Generic: it reads
//! whatever a user's larp cache holds and writes counts only (no code, no hashes).
//!
//! Per program (`<out>/shaders.csv`), on the 1:1 machine SSA (`ir::Program`):
//! - uniformity: VALU results that are wave-uniform (per-wave work done per lane), and
//!   instructions that run under an EXEC mask whose condition is wave-uniform (a mask
//!   implementing a uniform branch) versus a truly divergent one;
//! - loops: exits by scalar (SCC) test, by a lane mask that is uniform, divergent; loops
//!   with a constant trip count (counter from a constant, constant step, constant bound);
//! - specialisation: branches and EXEC guards whose condition derives only from user
//!   data, scalar constant loads and literals; the instructions on the smaller and the
//!   larger side of each such branch (what a specialised variant could drop);
//! - interface: for vertex and mesh programs, the instructions only feeding parameter
//!   outputs that no pixel stage paired with them in `created-pipelines.bin` reads
//!   (union over every pairing, and per pairing);
//! - duplicates: exact duplicate programs, and instructions covered by a 16-instruction
//!   window that occurs in another distinct program (exact words; and opcodes only).
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::gfx10::{Encoding, Fields, Operand};
use larp_shader::io::{self, Interp, Target};
use larp_shader::ir::{self, EXEC, Exit, Program, Reg, Value};
use larp_shader::{Container, FourCC, HwStage, NativeProgram, native_programs};

const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];
const WINDOW: usize = 16;

#[derive(Clone, Debug)]
struct SigEl {
    name: String,
    index: u32,
    reg: u32,
}

fn signature(data: &[u8]) -> Vec<SigEl> {
    let u = |o: usize| data.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let (Some(n), Some(off)) = (u(0), u(4)) else { return Vec::new() };
    let mut out = Vec::new();
    for i in 0..n as usize {
        let e = off as usize + 32 * i;
        let (Some(name_at), Some(index), Some(reg)) = (u(e + 4), u(e + 8), u(e + 20)) else { break };
        let name_at = name_at as usize;
        let end = data[name_at.min(data.len())..].iter().position(|&b| b == 0).map_or(data.len(), |p| name_at + p);
        let name = String::from_utf8_lossy(&data[name_at.min(data.len())..end]).to_ascii_uppercase();
        out.push(SigEl { name, index, reg });
    }
    out
}

fn program_of(c: &Container) -> Option<NativeProgram> {
    let dxil = c.part(FourCC::DXIL)?;
    native_programs(dxil.data)
        .ok()?
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
}

/// Wave-level state of a value. For lane masks (EXEC and compare results): `Full` is
/// every lane the wave launched with; `MaskU` all of them or none, by a wave-uniform
/// condition; `Var` per lane. For data: `Uni` same in every lane, `Var` per lane (`Full`
/// counts as uniform data).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum U {
    Full,
    Uni,
    MaskU,
    Var,
}

fn is_exec(r: Reg) -> bool {
    matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1)
}

/// Instructions whose result differs by lane whatever their inputs.
fn lane_source(i: &ir::Inst) -> bool {
    let n = i.name();
    if matches!(i.machine.encoding, Encoding::Vintrp) {
        return true;
    }
    if let Fields::Valu(v) = &i.fields {
        if v.dpp.is_some() {
            return true;
        }
    }
    n.starts_with("v_mbcnt")
        || n.starts_with("v_permlane")
        || n.starts_with("ds_swizzle")
        || n.starts_with("ds_permute")
        || n.starts_with("ds_bpermute")
        || n.contains("atomic")
        || n.starts_with("ds_add_rtn")
        || n.starts_with("ds_wrxchg")
        || n.contains("_rtn_")
}

/// The VGPRs a VALU instruction reads only as its destination's old value (lanes out of
/// EXEC keep it): written, and in no source operand. Other instructions: none.
fn old_reads(i: &ir::Inst) -> Vec<Reg> {
    let Fields::Valu(v) = &i.fields else { return Vec::new() };
    let n = i.name();
    if n.contains("mac") || n.contains("dot2c") || n.contains("writelane") || n.contains("movrel") || n.contains("swaprel") || v.dpp.is_some() || v.sdwa.is_some_and(|x| x.dst_unused == 2) || (v.opsel & 8 != 0) {
        return Vec::new();
    }
    let mut src = Vec::new();
    for o in &v.src {
        if let Operand::Vector { reg, dwords } = o {
            for k in 0..*dwords {
                src.push(Reg::V(reg.wrapping_add(k)));
            }
        }
    }
    i.writes.iter().map(|w| w.0).filter(|r| matches!(r, Reg::V(_)) && !src.contains(r)).collect()
}

fn mask_salu(n: &str) -> bool {
    ["s_and_", "s_or_", "s_xor_", "s_andn2_", "s_orn2_", "s_nand_", "s_nor_", "s_xnor_", "s_not_", "s_mov_", "s_cmov_", "s_cselect_", "s_wqm_", "s_andn1_", "s_orn1_"]
        .iter()
        .any(|p| n.starts_with(p))
}

fn pure(i: &ir::Inst) -> bool {
    let n = i.name();
    if i.writes.is_empty() {
        return false;
    }
    match i.machine.encoding {
        Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopk | Encoding::Sopc => !n.starts_with("s_setpc") && !n.starts_with("s_swappc") && !n.starts_with("s_getpc") && !n.starts_with("s_sendmsg"),
        Encoding::Smem => n.starts_with("s_load") || n.starts_with("s_buffer_load"),
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p | Encoding::Vintrp => true,
        Encoding::Ds => n.starts_with("ds_read") || n.starts_with("ds_swizzle") || n.starts_with("ds_permute") || n.starts_with("ds_bpermute"),
        Encoding::Mubuf | Encoding::Mtbuf | Encoding::Flat | Encoding::Global | Encoding::Scratch => n.contains("load") && !n.contains("atomic"),
        Encoding::Mimg => (n.starts_with("image_sample") || n.starts_with("image_load") || n.starts_with("image_gather") || n.starts_with("image_get")) && !n.contains("atomic"),
        _ => false,
    }
}

#[derive(Clone, Copy)]
enum Def {
    Inst(usize, usize),
    Phi(usize, usize),
    Input,
}

struct Ana<'a> {
    p: &'a Program,
    defs: HashMap<Value, Def>,
    u: HashMap<Value, U>,
    /// DCE only: ignore every read of a written VGPR's old value (an upper bound on what
    /// is dead; the default keeps them unless EXEC is full).
    ignore_old: bool,
}

impl<'a> Ana<'a> {
    fn new(p: &'a Program) -> Self {
        let mut defs = HashMap::new();
        for &(_, v) in &p.inputs {
            defs.insert(v, Def::Input);
        }
        for (b, bl) in p.blocks.iter().enumerate() {
            for (k, ph) in bl.phis.iter().enumerate() {
                defs.insert(ph.value, Def::Phi(b, k));
            }
            for (k, i) in bl.insts.iter().enumerate() {
                for &(_, v) in &i.writes {
                    defs.insert(v, Def::Inst(b, k));
                }
            }
        }
        let mut u = HashMap::new();
        for &(r, v) in &p.inputs {
            u.insert(v, if is_exec(r) { U::Full } else if matches!(r, Reg::V(_)) { U::Var } else { U::Uni });
        }
        Ana { p, defs, u, ignore_old: false }
    }

    fn get(&self, v: &Value) -> U {
        *self.u.get(v).unwrap_or(&U::Full)
    }

    fn full_exec(&self, i: &ir::Inst) -> bool {
        i.reads.iter().filter(|(r, _)| is_exec(*r)).all(|(_, v)| self.get(v) == U::Full)
    }

    /// Reads that matter for dataflow: under full EXEC, a VGPR write's read of its old value
    /// does not (every lane is written).
    fn data_reads<'b>(&self, i: &'b ir::Inst) -> impl Iterator<Item = &'b (Reg, Value)> + 'b {
        let full = self.ignore_old || self.full_exec(i);
        let old = if full { old_reads(i) } else { Vec::new() };
        i.reads.iter().filter(move |r| !old.contains(&r.0))
    }

    fn uniformity(&mut self, nonconst_sgprs: &HashSet<Value>) -> HashMap<Value, bool> {
        let mut cd: HashMap<Value, bool> = HashMap::new();
        for &(r, v) in &self.p.inputs {
            let c = match r {
                Reg::V(_) => false,
                _ => !nonconst_sgprs.contains(&v),
            };
            cd.insert(v, c);
        }
        let getc = |cd: &HashMap<Value, bool>, v: &Value| *cd.get(v).unwrap_or(&true);
        let p = self.p;
        for _round in 0..64 {
            let mut changed = false;
            for bl in &p.blocks {
                for ph in &bl.phis {
                    let mut m = U::Full;
                    let mut c = true;
                    for a in &ph.args {
                        m = m.max(self.get(a));
                        c &= getc(&cd, a);
                    }
                    if matches!(ph.reg, Reg::V(_)) && m < U::Var {
                        m = U::Uni;
                    }
                    if self.get(&ph.value) < m {
                        self.u.insert(ph.value, m);
                        changed = true;
                    }
                    if getc(&cd, &ph.value) && !c {
                        cd.insert(ph.value, false);
                        changed = true;
                    }
                }
                for i in &bl.insts {
                    if i.writes.is_empty() {
                        continue;
                    }
                    let enc = i.machine.encoding;
                    let n = i.name();
                    let valu = matches!(enc, Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p | Encoding::Vintrp);
                    let salu = matches!(enc, Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopk | Encoding::Sopc);
                    let reads: Vec<(Reg, Value)> = self.data_reads(i).copied().collect();
                    let mut worst = U::Full;
                    let mut c = true;
                    for (_, v) in &reads {
                        worst = worst.max(self.get(v));
                        c &= getc(&cd, v);
                    }
                    let exec_in = reads.iter().filter(|r| is_exec(r.0)).map(|r| self.get(&r.1)).max().unwrap_or(U::Full);
                    let others = reads.iter().filter(|r| !is_exec(r.0) && r.0 != Reg::Scc).map(|r| self.get(&r.1)).max().unwrap_or(U::Uni);
                    let src = lane_source(i);
                    let mem = matches!(enc, Encoding::Mubuf | Encoding::Mtbuf | Encoding::Mimg | Encoding::Flat | Encoding::Global | Encoding::Scratch | Encoding::Ds);
                    if src || mem {
                        c = false;
                    }
                    let writes_exec = i.writes.iter().any(|w| is_exec(w.0));
                    for &(r, v) in &i.writes {
                        let nu = match r {
                            Reg::Scc => U::Uni,
                            Reg::S(_) if salu => {
                                if n.contains("saveexec") {
                                    if is_exec(r) {
                                        if others == U::Full && exec_in == U::Full { U::Full } else { exec_in.max(others).max(U::MaskU) }
                                    } else {
                                        exec_in
                                    }
                                } else if writes_exec && n.starts_with("s_or_") && reads.iter().any(|x| is_exec(x.0)) {
                                    // Restoring a saved mask: the current EXEC is a subset of it.
                                    others.max(U::Full)
                                } else if n.starts_with("s_mov_") || n.starts_with("s_wqm_") || n.starts_with("s_or_") || n.starts_with("s_cselect_") || n.starts_with("s_cmov_") {
                                    if reads.is_empty() { U::Uni } else { worst }
                                } else if mask_salu(n) {
                                    if worst == U::Full && n.starts_with("s_and_") { U::Full } else { worst.max(U::Uni) }
                                } else {
                                    U::Uni
                                }
                            }
                            Reg::S(_) if valu => {
                                if n.starts_with("v_readlane") || n.starts_with("v_readfirstlane") {
                                    U::Uni
                                } else if src || worst == U::Var {
                                    U::Var
                                } else {
                                    U::MaskU
                                }
                            }
                            Reg::S(_) => U::Uni,
                            Reg::V(_) => {
                                // Uniform in the lanes that run it: EXEC and the old value
                                // of the destination (kept in the other lanes) left out.
                                let old = old_reads(i);
                                let active = i
                                    .reads
                                    .iter()
                                    .filter(|x| !is_exec(x.0) && !old.contains(&x.0))
                                    .map(|x| self.get(&x.1))
                                    .max()
                                    .unwrap_or(U::Uni);
                                if src || active == U::Var { U::Var } else { U::Uni }
                            }
                        };
                        if self.get(&v) < nu {
                            self.u.insert(v, nu);
                            changed = true;
                        }
                        if getc(&cd, &v) && !c {
                            cd.insert(v, false);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        cd
    }

    /// Instructions live from the roots (`dead_exports`: export sites whose channels
    /// are not read, by channel bit).
    fn live(&self, dead: &HashMap<(usize, usize), u8>, exports: &HashMap<(usize, usize), [Option<Value>; 4]>) -> usize {
        let mut live_i: HashSet<(usize, usize)> = HashSet::new();
        let mut live_p: HashSet<(usize, usize)> = HashSet::new();
        let mut work: Vec<Value> = Vec::new();
        for (b, bl) in self.p.blocks.iter().enumerate() {
            for (k, i) in bl.insts.iter().enumerate() {
                if pure(i) {
                    continue;
                }
                if let (Some(mask), Some(vals)) = (dead.get(&(b, k)), exports.get(&(b, k))) {
                    if *mask == 0xf {
                        continue;
                    }
                    live_i.insert((b, k));
                    let deadv: HashSet<Value> = (0..4).filter(|c| mask & (1 << c) != 0).filter_map(|c| vals[c]).collect();
                    let livev: HashSet<Value> = (0..4).filter(|c| mask & (1 << c) == 0).filter_map(|c| vals[c]).collect();
                    for (_, v) in &i.reads {
                        if !deadv.contains(v) || livev.contains(v) {
                            work.push(*v);
                        }
                    }
                    continue;
                }
                live_i.insert((b, k));
                for (_, v) in self.data_reads(i) {
                    work.push(*v);
                }
            }
        }
        while let Some(v) = work.pop() {
            match self.defs.get(&v) {
                Some(Def::Inst(b, k)) => {
                    if live_i.insert((*b, *k)) {
                        let i = &self.p.blocks[*b].insts[*k];
                        for (_, r) in self.data_reads(i) {
                            work.push(*r);
                        }
                    }
                }
                Some(Def::Phi(b, k)) => {
                    if live_p.insert((*b, *k)) {
                        work.extend(self.p.blocks[*b].phis[*k].args.iter().copied());
                    }
                }
                _ => {}
            }
        }
        live_i.len()
    }
}

fn succs(p: &Program, b: usize) -> Vec<usize> {
    p.blocks[b].exit.successors().to_vec()
}

/// Immediate post-dominators (None: the virtual exit).
fn ipdoms(p: &Program) -> Vec<Option<usize>> {
    let n = p.blocks.len();
    let words = (n + 1).div_ceil(64);
    let exit = n;
    let full = {
        let mut f = vec![u64::MAX; words];
        let extra = words * 64 - (n + 1);
        if extra > 0 {
            f[words - 1] >>= extra;
        }
        f
    };
    let mut pd: Vec<Vec<u64>> = vec![full.clone(); n + 1];
    pd[exit] = vec![0; words];
    pd[exit][exit / 64] |= 1 << (exit % 64);
    let mut changed = true;
    let mut rounds = 0;
    while changed && rounds < 200 {
        changed = false;
        rounds += 1;
        for b in (0..n).rev() {
            let ss = succs(p, b);
            let ss: Vec<usize> = if ss.is_empty() { vec![exit] } else { ss };
            let mut acc = full.clone();
            for s in ss {
                for w in 0..words {
                    acc[w] &= pd[s][w];
                }
            }
            acc[b / 64] |= 1 << (b % 64);
            if acc != pd[b] {
                pd[b] = acc;
                changed = true;
            }
        }
    }
    let count = |s: &Vec<u64>| s.iter().map(|w| w.count_ones()).sum::<u32>();
    (0..n)
        .map(|b| {
            // The strict post-dominator with the most post-dominators of its own.
            let mut best: Option<(u32, usize)> = None;
            for w in 0..words {
                let mut bits = pd[b][w];
                while bits != 0 {
                    let t = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let x = w * 64 + t;
                    if x == b || x == exit {
                        continue;
                    }
                    let c = count(&pd[x]);
                    if best.is_none_or(|(bc, _)| c > bc) {
                        best = Some((c, x));
                    }
                }
            }
            best.map(|(_, x)| x)
        })
        .collect()
}

fn region(p: &Program, from: usize, stop: Option<usize>) -> HashSet<usize> {
    let mut seen = HashSet::new();
    let mut work = vec![from];
    while let Some(b) = work.pop() {
        if Some(b) == stop || !seen.insert(b) {
            continue;
        }
        work.extend(succs(p, b));
    }
    seen
}

#[derive(Default, Clone)]
struct Row {
    i: usize,
    stage: &'static str,
    wave64: bool,
    err: String,
    ins: usize,
    valu: usize,
    valu_uniform: usize,
    valu_uniform_arith: usize,
    guarded_uniform: usize,
    guarded_divergent: usize,
    loops: usize,
    loops_scalar_exit: usize,
    loops_uniform_mask_exit: usize,
    loops_divergent: usize,
    loops_const_trip: usize,
    ins_in_loops: usize,
    ins_in_uniform_loops: usize,
    ins_in_const_loops: usize,
    cond_branches: usize,
    spec_branches: usize,
    spec_min: usize,
    spec_max: usize,
    spec_guarded: usize,
    spec_keys: usize,
    live_all: usize,
    live_all_hi: usize,
    exports_param_channels: usize,
    dup_exact_of: Option<usize>,
    win_shared: usize,
    win_shared_opcode: usize,
    // interface, filled in phase 2
    pairs: usize,
    depth_only_pairs: usize,
    dead_channels_union: usize,
    dead_ins_union: usize,
    dead_ins_union_hi: usize,
    dead_ins_pairs_sum: usize,
}

struct Prog {
    native: NativeProgram,
    p: Program,
    io: io::Io,
    osg: Vec<SigEl>,
    psg: Vec<SigEl>,
    isg: Vec<SigEl>,
}

fn build(c: &[u8]) -> Result<Prog, String> {
    let cont = Container::parse(c).map_err(|e| e.to_string())?;
    let native = program_of(&cont).ok_or("no program")?;
    let p = larp_shader::spill::build(&native).map_err(|e| e.to_string())?;
    let io = io::raise(&p, &native).map_err(|e| e.to_string())?;
    let sig = |f| cont.part(f).map(|x| signature(x.data)).unwrap_or_default();
    Ok(Prog { osg: sig(FourCC::OSG1), psg: sig(FourCC::PSG1), isg: sig(FourCC::ISG1), native, p, io })
}

fn stage_name(s: HwStage) -> &'static str {
    match s {
        HwStage::Vs => "vs",
        HwStage::Ps => "ps",
        HwStage::Cs => "cs",
        HwStage::Ms => "ms",
        _ => "other",
    }
}

/// Export sites of parameter outputs: site -> (semantic key per row, values).
fn param_exports(pr: &Prog) -> Vec<((usize, usize), Option<(String, u32)>, [Option<Value>; 4], bool)> {
    let mut out = Vec::new();
    for e in &pr.io.exports {
        let (row, sig) = match e.target {
            Target::Param { row, .. } => (row, &pr.osg),
            Target::PrimitiveParam { row, .. } => (row, &pr.psg),
            _ => continue,
        };
        let sem = sig.iter().find(|s| s.reg == u32::from(row)).map(|s| (s.name.clone(), s.index));
        out.push((e.site, sem, e.values, e.compressed));
    }
    out
}

fn analyse(i: usize, c: &[u8]) -> (Row, Option<Vec<u64>>, Option<Vec<u64>>) {
    let mut row = Row { i, stage: "", ..Default::default() };
    let pr = match build(c) {
        Ok(p) => p,
        Err(e) => {
            row.err = e.replace([',', '\n'], ";");
            return (row, None, None);
        }
    };
    let p = &pr.p;
    row.stage = stage_name(pr.native.stage);
    row.wave64 = p.wave64;
    let mut ana = Ana::new(p);
    let sysvals: HashSet<Value> = pr
        .io
        .inputs
        .iter()
        .filter(|(_, inp)| matches!(inp, io::Input::GroupId(_) | io::Input::GroupInfo | io::Input::MergedWaveInfo | io::Input::MeshGroup))
        .map(|(v, _)| *v)
        .collect();
    let cd = ana.uniformity(&sysvals);
    let ana = ana;
    if std::env::var("XS_DEBUG").ok().and_then(|v| v.parse::<usize>().ok()) == Some(i) {
        for (b, bl) in p.blocks.iter().enumerate() {
            for ph in &bl.phis {
                if is_exec(ph.reg) {
                    eprintln!("b{b} phi {:?} {:?} <- {:?}", ph.reg, ana.get(&ph.value), ph.args.iter().map(|a| ana.get(a)).collect::<Vec<_>>());
                }
            }
            for ins in &bl.insts {
                let ex: Vec<U> = ins.reads.iter().filter(|r| is_exec(r.0)).map(|r| ana.get(&r.1)).collect();
                let w: Vec<(Reg, U)> = ins.writes.iter().map(|w| (w.0, ana.get(&w.1))).collect();
                let r: Vec<(Reg, U)> = ins.reads.iter().filter(|r| !is_exec(r.0)).map(|r| (r.0, ana.get(&r.1))).collect();
                eprintln!("b{b} {} exec={ex:?} w={w:?} r={r:?}", ins.name());
            }
        }
    }
    let get = |v: &Value| ana.get(v);
    let getc = |v: &Value| *cd.get(v).unwrap_or(&true);

    let mut ins_hash = Vec::new();
    let mut op_hash = Vec::new();
    let mut spec_keys: HashSet<Value> = HashSet::new();
    for bl in &p.blocks {
        for ins in &bl.insts {
            row.ins += 1;
            let mut h = blake3::Hasher::new();
            for w in ins.machine.words.iter() {
                h.update(&w.to_le_bytes());
            }
            ins_hash.push(u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap()));
            op_hash.push(((ins.machine.encoding as u64) << 16) | u64::from(ins.machine.opcode));
            let valu = matches!(ins.machine.encoding, Encoding::Vop1 | Encoding::Vop2 | Encoding::Vop3 | Encoding::Vop3p);
            let writes_v = ins.writes.iter().any(|w| matches!(w.0, Reg::V(_)));
            if valu && writes_v {
                row.valu += 1;
                if ins.writes.iter().filter(|w| matches!(w.0, Reg::V(_))).all(|w| get(&w.1) <= U::Uni) {
                    row.valu_uniform += 1;
                    if !ins.name().starts_with("v_mov") {
                        row.valu_uniform_arith += 1;
                    }
                }
            }
            if !ana.full_exec(ins) && ins.reads.iter().any(|(r, _)| is_exec(*r)) {
                let ex: Vec<Value> = ins.reads.iter().filter(|(r, _)| is_exec(*r)).map(|r| r.1).collect();
                if ex.iter().all(|v| get(v) != U::Var) {
                    row.guarded_uniform += 1;
                } else {
                    row.guarded_divergent += 1;
                }
                if ex.iter().all(getc) {
                    row.spec_guarded += 1;
                }
            }
        }
    }
    // Branch conditions.
    let cond_of = |b: usize| -> Option<Vec<Value>> {
        let bl = &p.blocks[b];
        let Exit::Branch { .. } = bl.exit else { return None };
        let last = bl.insts.last()?;
        let n = last.name();
        let regs: Vec<Reg> = if n.contains("scc") {
            vec![Reg::Scc]
        } else if n.contains("vcc") {
            vec![Reg::S(ir::VCC), Reg::S(ir::VCC + 1)]
        } else if n.contains("exec") {
            vec![Reg::S(EXEC), Reg::S(EXEC + 1)]
        } else {
            return Some(last.reads.iter().map(|r| r.1).collect());
        };
        Some(last.reads.iter().filter(|r| regs.contains(&r.0)).map(|r| r.1).collect())
    };
    let ipd = ipdoms(p);
    let mut min_blocks: HashSet<usize> = HashSet::new();
    let mut max_blocks: HashSet<usize> = HashSet::new();
    let block_ins = |s: &HashSet<usize>| s.iter().map(|&b| p.blocks[b].insts.len()).sum::<usize>();
    // Loops by back edge (DFS).
    let n = p.blocks.len();
    let mut state = vec![0u8; n];
    let mut back: Vec<(usize, usize)> = Vec::new();
    let mut stack = vec![(0usize, 0usize)];
    if n > 0 {
        state[0] = 1;
    }
    while let Some(&mut (b, ref mut k)) = stack.last_mut() {
        let ss = succs(p, b);
        if *k < ss.len() {
            let s = ss[*k];
            *k += 1;
            if state[s] == 0 {
                state[s] = 1;
                stack.push((s, 0));
            } else if state[s] == 1 {
                back.push((b, s));
            }
        } else {
            state[b] = 2;
            stack.pop();
        }
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in 0..n {
        for s in succs(p, b) {
            preds[s].push(b);
        }
    }
    let mut in_loop = vec![false; n];
    let mut in_uloop = vec![false; n];
    let mut in_kloop = vec![false; n];
    for &(tail, head) in &back {
        let mut body: HashSet<usize> = HashSet::from([head]);
        let mut w = vec![tail];
        while let Some(b) = w.pop() {
            if body.insert(b) {
                w.extend(preds[b].iter().copied());
            }
        }
        row.loops += 1;
        let mut worst = U::Full;
        let mut scalar = true;
        for &b in &body {
            if succs(p, b).iter().any(|s| !body.contains(s)) {
                if let Some(cv) = cond_of(b) {
                    let last = p.blocks[b].insts.last().map(|x| x.name()).unwrap_or("");
                    if !last.contains("scc") {
                        scalar = false;
                    }
                    for v in cv {
                        worst = worst.max(get(&v));
                    }
                }
            }
        }
        match (worst, scalar) {
            (U::Var, _) => row.loops_divergent += 1,
            (_, true) => row.loops_scalar_exit += 1,
            _ => row.loops_uniform_mask_exit += 1,
        }
        // Constant trip: a scalar exit whose SCC comes from s_cmp of a constant and a
        // header phi stepped by a constant, entered with a constant.
        let mut konst = false;
        if scalar && worst != U::Var {
            'exits: for &b in &body {
                if !succs(p, b).iter().any(|s| !body.contains(s)) {
                    continue;
                }
                let Some(cv) = cond_of(b) else { continue };
                for v in cv {
                    let Some(Def::Inst(cb, ck)) = ana.defs.get(&v) else { continue };
                    let cmp = &p.blocks[*cb].insts[*ck];
                    if !cmp.name().starts_with("s_cmp") {
                        continue;
                    }
                    let Fields::Sop { src, .. } = &cmp.fields else { continue };
                    if !src.iter().any(|o| matches!(o, Operand::Const(_) | Operand::Literal(_))) {
                        continue;
                    }
                    for (_, x) in &cmp.reads {
                        let mut x = *x;
                        for _ in 0..4 {
                            match ana.defs.get(&x) {
                                Some(Def::Inst(sb, sk)) => {
                                    let st = &p.blocks[*sb].insts[*sk];
                                    let ok = (st.name().starts_with("s_add") || st.name().starts_with("s_sub")) && matches!(&st.fields, Fields::Sop { src, .. } if src.iter().any(|o| matches!(o, Operand::Const(_) | Operand::Literal(_))));
                                    if !ok {
                                        break;
                                    }
                                    match st.reads.iter().find(|r| matches!(r.0, Reg::S(_))) {
                                        Some(r) => x = r.1,
                                        None => break,
                                    }
                                }
                                Some(Def::Phi(pb, pk)) if *pb == head => {
                                    let ph = &p.blocks[*pb].phis[*pk];
                                    let entry_args: Vec<Value> = ph.args.iter().zip(&p.blocks[head].preds).filter(|(_, pr)| !body.contains(pr)).map(|(a, _)| *a).collect();
                                    if !entry_args.is_empty() && entry_args.iter().all(|a| matches!(ana.defs.get(a), Some(Def::Inst(eb, ek)) if { let e = &p.blocks[*eb].insts[*ek]; e.name().starts_with("s_mov") && e.reads.is_empty() })) {
                                        konst = true;
                                        break 'exits;
                                    }
                                    break;
                                }
                                _ => break,
                            }
                        }
                    }
                }
            }
        }
        if konst {
            row.loops_const_trip += 1;
            for &b in &body {
                in_kloop[b] = true;
            }
        }
        for &b in &body {
            in_loop[b] = true;
            if worst != U::Var {
                in_uloop[b] = true;
            }
        }
    }
    row.ins_in_loops = (0..n).filter(|&b| in_loop[b]).map(|b| p.blocks[b].insts.len()).sum();
    row.ins_in_const_loops = (0..n).filter(|&b| in_kloop[b]).map(|b| p.blocks[b].insts.len()).sum();
    row.ins_in_uniform_loops = (0..n).filter(|&b| in_uloop[b]).map(|b| p.blocks[b].insts.len()).sum();
    let back_heads: HashSet<(usize, usize)> = back.iter().copied().collect();
    for b in 0..n {
        let Exit::Branch { taken, not_taken } = p.blocks[b].exit else { continue };
        if back_heads.contains(&(b, taken)) || back_heads.contains(&(b, not_taken)) {
            continue;
        }
        row.cond_branches += 1;
        let Some(cv) = cond_of(b) else { continue };
        let last = p.blocks[b].insts.last().map(|x| x.name()).unwrap_or("");
        if last.contains("execz") || last.contains("execnz") {
            // A skip of a guarded region: specialisable only through its guard.
            continue;
        }
        if !cv.iter().all(getc) {
            continue;
        }
        row.spec_branches += 1;
        spec_keys.extend(cv.iter().copied());
        let stop = ipd[b];
        let ra = region(p, taken, stop);
        let rc = region(p, not_taken, stop);
        let a: HashSet<usize> = ra.difference(&rc).copied().collect();
        let c: HashSet<usize> = rc.difference(&ra).copied().collect();
        let (ia, ic) = (block_ins(&a), block_ins(&c));
        if ia <= ic {
            min_blocks.extend(a.iter().copied());
            max_blocks.extend(c.iter().copied());
        } else {
            min_blocks.extend(c.iter().copied());
            max_blocks.extend(a.iter().copied());
        }
    }
    row.spec_min = block_ins(&min_blocks);
    row.spec_max = block_ins(&max_blocks);
    row.spec_keys = spec_keys.len();
    // Liveness with every output read.
    let exports: HashMap<(usize, usize), [Option<Value>; 4]> = param_exports(&pr).into_iter().map(|(s, _, v, _)| (s, v)).collect();
    row.exports_param_channels = exports.values().map(|v| v.iter().filter(|x| x.is_some()).count()).sum();
    row.live_all = ana.live(&HashMap::new(), &exports);
    let mut hi = Ana::new(p);
    hi.ignore_old = true;
    row.live_all_hi = hi.live(&HashMap::new(), &exports);
    (row, Some(ins_hash), Some(op_hash))
}

/// Pixel inputs read: (semantic, index) -> channel bits.
fn ps_reads(pr: &Prog) -> HashMap<(String, u32), u8> {
    let mut out: HashMap<(String, u32), u8> = HashMap::new();
    for (_, it) in &pr.io.interps {
        let a = match it {
            Interp::Interpolated { attribute, .. } | Interp::Vertex { attribute, .. } | Interp::Weighted { attribute } => attribute,
        };
        let Some(s) = pr.isg.iter().find(|s| s.reg == u32::from(a.row)) else { continue };
        let bits = if a.high { 0xf } else { 1u8 << (a.channel & 3) };
        *out.entry((s.name.clone(), s.index)).or_default() |= bits;
    }
    out
}

fn dead_for(pr: &Prog, read: &HashMap<(String, u32), u8>, ignore_old: bool) -> (usize, usize) {
    let mut ana = Ana::new(&pr.p);
    ana.uniformity(&HashSet::new());
    ana.ignore_old = ignore_old;
    let ex = param_exports(pr);
    let mut dead = HashMap::new();
    let mut vals = HashMap::new();
    let mut dead_ch = 0;
    for (site, sem, v, compressed) in ex {
        let used = match &sem {
            Some(k) => read.get(k).copied().unwrap_or(0),
            None => 0xf,
        };
        let present: u8 = (0..4).filter(|c| v[*c].is_some()).fold(0, |m, c| m | (1 << c));
        let mut d = if compressed || pr.native.stage == HwStage::Ms && sem.is_none() {
            if used == 0 { 0xf } else { 0 }
        } else {
            !used & 0xf
        };
        if sem.is_none() {
            d = 0;
        }
        dead_ch += (d & present).count_ones() as usize;
        dead.insert(site, d);
        vals.insert(site, v);
    }
    let live = ana.live(&dead, &vals);
    (dead_ch, live)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let mut o = 8;
    let mut cs: Vec<&[u8]> = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    let out = std::path::PathBuf::from(&a[3]);
    std::fs::create_dir_all(&out).unwrap();
    let threads: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(1);
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(std::env::var("CENSUS_TITLE").ok().and_then(|v| v.parse().ok()).unwrap_or(606_782));
    let by_hash: HashMap<u64, usize> = cs
        .iter()
        .enumerate()
        .map(|(i, c)| (u64::from_str_radix(&blake3::hash(c).to_hex()[..16], 16).unwrap(), i))
        .collect();

    // Pipelines.
    let pl = std::fs::read(&a[2]).unwrap_or_default();
    let mut pipelines: Vec<Vec<(&'static str, Option<usize>)>> = Vec::new();
    let mut state_keys: Vec<u64> = Vec::new();
    if pl.starts_with(b"VICPSOS1") {
        let mut o = 8;
        while o + 4 <= pl.len() {
            let n = u32::from_le_bytes(pl[o..o + 4].try_into().unwrap()) as usize;
            o += 4;
            if o + n > pl.len() {
                break;
            }
            let body = &pl[o..o + n];
            o += n;
            let count = body[0] as usize;
            let mut sh = Vec::new();
            for k in 0..count {
                let at = 1 + 9 * k;
                let Some(st) = body.get(at).and_then(|s| STAGES.get(*s as usize)) else { break };
                let h = u64::from_le_bytes(body[at + 1..at + 9].try_into().unwrap());
                sh.push((*st, by_hash.get(&h).copied()));
            }
            let state = body.get(1 + 9 * count..).unwrap_or_default();
            state_keys.push(u64::from_le_bytes(blake3::hash(state).as_bytes()[..8].try_into().unwrap()));
            pipelines.push(sh);
        }
    }
    eprintln!("{} containers, {} pipelines", cs.len(), pipelines.len());
    {
        // Pipelines by their shaders (container index per stage) and a digest of their
        // state, for collapsing pipelines whose translations are identical (no hashes of
        // containers are written).
        let mut f = std::fs::File::create(out.join("pipelines.csv")).unwrap();
        writeln!(f, "p,shaders,state").unwrap();
        for (k, sh) in pipelines.iter().enumerate() {
            let s: Vec<String> = sh.iter().map(|(st, i)| format!("{st}:{}", i.map_or("?".to_string(), |i| i.to_string()))).collect();
            writeln!(f, "{k},{},{:x}", s.join(" "), state_keys[k]).unwrap();
        }
    }

    // Phase 1: per program.
    let next = AtomicUsize::new(0);
    let rows: Mutex<Vec<(Row, Option<Vec<u64>>, Option<Vec<u64>>)>> = Mutex::new(Vec::new());
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(c) = cs.get(i) else { break };
                let r = std::panic::catch_unwind(|| analyse(i, c)).unwrap_or_else(|_| (Row { i, err: "panic".into(), ..Default::default() }, None, None));
                rows.lock().unwrap().push(r);
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by_key(|r| r.0.i);
    eprintln!("phase 1 {:.1} s", t0.elapsed().as_secs_f64());

    // Duplicates: exact programs, then shared windows among distinct programs.
    let mut first: HashMap<u64, usize> = HashMap::new();
    for (r, h, _) in rows.iter_mut() {
        if let Some(h) = h {
            let mut k = blake3::Hasher::new();
            for x in h.iter() {
                k.update(&x.to_le_bytes());
            }
            let key = u64::from_le_bytes(k.finalize().as_bytes()[..8].try_into().unwrap());
            match first.get(&key) {
                Some(&f) => r.dup_exact_of = Some(f),
                None => {
                    first.insert(key, r.i);
                }
            }
        }
    }
    let window = |h: &[u64], at: usize| -> u64 {
        let mut x = 0xcbf29ce484222325u64;
        for v in &h[at..at + WINDOW] {
            x = (x ^ v).wrapping_mul(0x100000001b3).rotate_left(17);
        }
        x
    };
    for which in 0..2 {
        let mut owners: HashMap<u64, (usize, bool)> = HashMap::new();
        for (r, h, oph) in rows.iter() {
            if r.dup_exact_of.is_some() {
                continue;
            }
            let Some(h) = (if which == 0 { h } else { oph }) else { continue };
            if h.len() < WINDOW {
                continue;
            }
            let mut seen = HashSet::new();
            for at in 0..=h.len() - WINDOW {
                let w = window(h, at);
                if seen.insert(w) {
                    owners.entry(w).and_modify(|e| if e.0 != r.i { e.1 = true }).or_insert((r.i, false));
                }
            }
        }
        for (r, h, oph) in rows.iter_mut() {
            if r.dup_exact_of.is_some() {
                continue;
            }
            let Some(h) = (if which == 0 { &*h } else { &*oph }) else { continue };
            if h.len() < WINDOW {
                continue;
            }
            let mut cov = vec![false; h.len()];
            for at in 0..=h.len() - WINDOW {
                if owners.get(&window(h, at)).is_some_and(|e| e.1) {
                    cov[at..at + WINDOW].iter_mut().for_each(|c| *c = true);
                }
            }
            let n = cov.iter().filter(|c| **c).count();
            if which == 0 { r.win_shared = n } else { r.win_shared_opcode = n }
        }
    }
    eprintln!("duplicates {:.1} s", t0.elapsed().as_secs_f64());

    // Phase 2: interface. Pixel reads per pixel program.
    let mut pix_of: HashMap<usize, Vec<Option<usize>>> = HashMap::new();
    let mut paired_any: HashSet<usize> = HashSet::new();
    for sh in &pipelines {
        let first_stage = sh.iter().find(|(s, _)| *s == "vertex" || *s == "mesh");
        let ps = sh.iter().find(|(s, _)| *s == "pixel").and_then(|x| x.1);
        let has_ps = sh.iter().any(|(s, _)| *s == "pixel");
        if let Some((_, Some(f))) = first_stage {
            if has_ps && ps.is_none() {
                continue; // pixel container not stored: cannot pair
            }
            pix_of.entry(*f).or_default().push(ps);
            paired_any.insert(*f);
        }
    }
    let ps_needed: HashSet<usize> = pix_of.values().flatten().flatten().copied().collect();
    let ps_read: HashMap<usize, HashMap<(String, u32), u8>> = {
        let v: Vec<usize> = ps_needed.into_iter().collect();
        let m = Mutex::new(HashMap::new());
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&i) = v.get(k) else { break };
                    if let Ok(pr) = build(cs[i]) {
                        m.lock().unwrap().insert(i, ps_reads(&pr));
                    }
                });
            }
        });
        m.into_inner().unwrap()
    };
    let firsts: Vec<usize> = pix_of.keys().copied().collect();
    let results = Mutex::new(HashMap::new());
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&f) = firsts.get(k) else { break };
                let r = std::panic::catch_unwind(|| {
                    let pr = build(cs[f]).ok()?;
                    let pss = &pix_of[&f];
                    let mut distinct: Vec<Option<usize>> = pss.clone();
                    distinct.sort();
                    distinct.dedup();
                    let mut union: HashMap<(String, u32), u8> = HashMap::new();
                    let mut sum = 0;
                    let empty = HashMap::new();
                    for ps in &distinct {
                        let rd = match ps {
                            Some(x) => match ps_read.get(x) {
                                Some(r) => r,
                                None => return None,
                            },
                            None => &empty,
                        };
                        for (k, b) in rd {
                            *union.entry(k.clone()).or_default() |= b;
                        }
                        let (_, live) = dead_for(&pr, rd, false);
                        let mult = pss.iter().filter(|x| *x == ps).count();
                        sum += live * mult;
                    }
                    let (dch, live_u) = dead_for(&pr, &union, false);
                    let (_, live_hi) = dead_for(&pr, &union, true);
                    Some((pss.len(), pss.iter().filter(|x| x.is_none()).count(), dch, live_u, sum, live_hi))
                })
                .ok()
                .flatten();
                if let Some(r) = r {
                    results.lock().unwrap().insert(f, r);
                }
            });
        }
    });
    let results = results.into_inner().unwrap();
    for (r, _, _) in rows.iter_mut() {
        if let Some(&(pairs, depth, dch, live_u, sum, live_hi)) = results.get(&r.i) {
            r.dead_ins_union_hi = r.live_all_hi.saturating_sub(live_hi);
            r.pairs = pairs;
            r.depth_only_pairs = depth;
            r.dead_channels_union = dch;
            r.dead_ins_union = r.live_all.saturating_sub(live_u);
            r.dead_ins_pairs_sum = (r.live_all * pairs).saturating_sub(sum);
        }
    }
    eprintln!("interface {:.1} s ({} first stages paired)", t0.elapsed().as_secs_f64(), results.len());

    let mut f = std::fs::File::create(out.join("shaders.csv")).unwrap();
    writeln!(f, "i,stage,wave64,ins,valu,valu_uniform,valu_uniform_arith,guarded_uniform,guarded_divergent,loops,loops_scalar_exit,loops_uniform_mask_exit,loops_divergent,loops_const_trip,ins_in_loops,ins_in_uniform_loops,cond_branches,spec_branches,spec_min,spec_max,spec_guarded,spec_keys,live_all,param_channels,dup_exact_of,win_shared,win_shared_opcode,in_pipelines,pairs,depth_only_pairs,dead_channels_union,dead_ins_union,dead_ins_pairs_sum,live_all_hi,dead_ins_union_hi,ins_in_const_loops,err").unwrap();
    for (r, _, _) in &rows {
        writeln!(
            f,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            r.i, r.stage, u8::from(r.wave64), r.ins, r.valu, r.valu_uniform, r.valu_uniform_arith, r.guarded_uniform, r.guarded_divergent,
            r.loops, r.loops_scalar_exit, r.loops_uniform_mask_exit, r.loops_divergent, r.loops_const_trip, r.ins_in_loops, r.ins_in_uniform_loops,
            r.cond_branches, r.spec_branches, r.spec_min, r.spec_max, r.spec_guarded, r.spec_keys, r.live_all, r.exports_param_channels,
            r.dup_exact_of.map_or(String::new(), |x| x.to_string()), r.win_shared, r.win_shared_opcode,
            u8::from(paired_any.contains(&r.i)), r.pairs, r.depth_only_pairs, r.dead_channels_union, r.dead_ins_union, r.dead_ins_pairs_sum, r.live_all_hi, r.dead_ins_union_hi, r.ins_in_const_loops, r.err
        )
        .unwrap();
    }
    eprintln!("done {:.1} s", t0.elapsed().as_secs_f64());
}
