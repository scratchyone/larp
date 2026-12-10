//! Switch tables: exact recovery of the jump tables behind a function's
//! indirect jumps, so the function can move with fresh copies of them.
//!
//! Recovery is an abstract interpretation of the function's own code (a
//! must-analysis to a fixpoint over its control flow, including the edges
//! the tables it recovers add), tracking per register one of: a constant
//! address and the `lea` that made it, an unsigned upper bound and the
//! instruction that proved it, a dword loaded from a table, or a table
//! entry plus its addend. A bound comes only from a dominating
//! `cmp idx, imm` and `ja`/`jae`/`jb`/`jbe` on that register (or a byte
//! loaded from a read-only index table, `movzx`, `and`, `shr`, small `lea`
//! offsets of a bounded value), so the table length is exact. It covers
//! - LLVM's relative tables: `lea base,[rip+T]; movsxd r,[base+idx*4]; add r,base; jmp r`,
//!   the `lea` possibly hoisted out of a loop;
//! - MSVC's RVA tables: `lea rX,[__ImageBase]; mov r32,[rX+idx*4+T_rva]; add r,rX; jmp r`,
//!   with an optional byte index table `movzx r,byte [rX+idx+I_rva]` in front.
//!
//! The values that differ once the table moves (the table address a
//! retargeted `lea` makes, every loaded entry, the jump target the `add`
//! makes, and the flags that `add` sets) are then followed by a
//! may-analysis: if any instruction other than the table load, the `add`
//! and the `jmp` reads one, or one is live where the ABI lets other code
//! read it (call arguments, return value and callee-saved registers at a
//! return or tail jump), recovery fails and the function stays pinned.
//! So moving the table changes nothing the program can observe.

use std::collections::{BTreeMap, HashMap, HashSet};

use iced_x86::{
    Code, FlowControl, Instruction, InstructionInfoFactory, OpAccess, OpKind, Register, RflagsBits,
};

use crate::pe::{Pe, RuntimeFunction};

const SCN_WRITE: u32 = 0x8000_0000;
const MAX_ENTRIES: u64 = 1 << 16;

/// Which instruction names the dword table, and so is retargeted when it moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Source {
    /// `lea r,[rip+T]`: the table's own address, which is also the addend (LLVM).
    Lea(u64),
    /// The load's 32-bit displacement, relative to an unchanged base register value (MSVC).
    Disp { base: u64 },
}

impl Source {
    pub fn is_lea(&self) -> bool {
        matches!(self, Source::Lea(_))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Switch {
    /// The `jmp reg`.
    pub jmp: u64,
    /// The dword table and its number of entries.
    pub table: u64,
    pub entries: u32,
    /// Entries are sign-extended (`movsxd`) or zero-extended (`mov r32`).
    pub signed: bool,
    /// target = addend + extend(entry)
    pub addend: u64,
    pub targets: Vec<u64>,
    /// The table load.
    pub load: u64,
    pub source: Source,
    /// Instructions that prove the index bound: the `cmp` (and the byte index table's `movzx`, and its `cmp`).
    pub guards: Vec<u64>,
    /// A byte index table in front (address, entries), read but never moved.
    pub index_table: Option<(u64, u32)>,
}

impl Switch {
    /// Address of the instruction whose table address is retargeted.
    pub fn source_ip(&self) -> u64 {
        match self.source {
            Source::Lea(ip) => ip,
            Source::Disp { .. } => self.load,
        }
    }

    /// The entry that makes `target` when the table is at `table`.
    pub fn entry_for(&self, target: u64, table: u64) -> Option<u32> {
        let add = match self.source {
            Source::Lea(_) => table,
            Source::Disp { .. } => self.addend,
        };
        let d = target.wrapping_sub(add) as i64;
        if self.signed {
            i32::try_from(d).ok().map(|v| v as u32)
        } else {
            u32::try_from(d).ok()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum V {
    Top,
    Const {
        v: u64,
        src: u64,
    },
    /// value <= max (full), or its low 32 bits <= max (!full); `why` are the instructions that proved it.
    Bound {
        max: u64,
        full: bool,
        why: Why,
    },
    Entry(Load),
    Target {
        load: Load,
        addend: u64,
        addend_src: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Load {
    ip: u64,
    table: u64,
    n: u64,
    signed: bool,
    base: u64,
    base_src: u64,
    disp: u64,
    why: Why,
}

/// The instructions that prove a bound, one per path (at most four; `TOO_MANY` past that).
type Why = [u64; 4];
const NONE: Why = [0; 4];
const TOO_MANY: Why = [u64::MAX, 0, 0, 0];

fn one(ip: u64) -> Why {
    [ip, 0, 0, 0]
}

fn known(w: Why) -> bool {
    w[0] != 0 && w != TOO_MANY
}

fn union(a: Why, b: Why) -> Why {
    if a == TOO_MANY || b == TOO_MANY {
        return TOO_MANY;
    }
    let mut v: Vec<u64> = a.iter().chain(&b).copied().filter(|&x| x != 0).collect();
    v.sort_unstable();
    v.dedup();
    if v.len() > 4 {
        return TOO_MANY;
    }
    let mut w = NONE;
    w[..v.len()].copy_from_slice(&v);
    w
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum F {
    Top,
    Cmp {
        reg: usize,
        wide: bool,
        imm: u64,
        ip: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct State {
    r: [V; 16],
    f: F,
}

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RBX: usize = 3;
const RSP: usize = 4;
const RBP: usize = 5;
const RSI: usize = 6;
const RDI: usize = 7;
const VOLATILE: [usize; 7] = [RAX, RCX, RDX, 8, 9, 10, 11];
const ARGS: [usize; 4] = [RCX, RDX, 8, 9];
const NONVOLATILE: [usize; 9] = [RBX, RSP, RBP, RSI, RDI, 12, 13, 14, 15];
const STATUS: u32 = RflagsBits::OF
    | RflagsBits::SF
    | RflagsBits::ZF
    | RflagsBits::AF
    | RflagsBits::CF
    | RflagsBits::PF;

fn gpr(r: Register) -> Option<usize> {
    let f = r.full_register();
    f.is_gpr64().then(|| f as usize - Register::RAX as usize)
}

fn join_v(a: V, b: V) -> V {
    match (a, b) {
        _ if a == b => a,
        (
            V::Bound {
                max: m1,
                full: f1,
                why: w1,
            },
            V::Bound {
                max: m2,
                full: f2,
                why: w2,
            },
        ) => V::Bound {
            max: m1.max(m2),
            full: f1 && f2,
            why: union(w1, w2),
        },
        _ => V::Top,
    }
}

fn join(a: &State, b: &State) -> State {
    let mut r = a.r;
    for k in 0..16 {
        r[k] = join_v(a.r[k], b.r[k]);
    }
    State {
        r,
        f: if a.f == b.f { a.f } else { F::Top },
    }
}

fn widen(old: &State, new: &State) -> State {
    let mut s = *new;
    for k in 0..16 {
        if let (V::Bound { max: a, .. }, V::Bound { max: b, .. }) = (old.r[k], new.r[k])
            && b > a
        {
            s.r[k] = V::Top;
        }
    }
    s
}

/// A full unsigned bound on a register's 64-bit value.
fn full_bound(v: V) -> Option<(u64, Why)> {
    match v {
        V::Bound {
            max,
            full: true,
            why,
        } => Some((max, why)),
        V::Const { v, .. } => Some((v, NONE)),
        _ => None,
    }
}

/// A bound on a register's low 32 bits.
fn low_bound(v: V) -> Option<(u64, Why)> {
    match v {
        V::Bound { max, full, why } if full || max <= u32::MAX as u64 => {
            Some((max.min(u32::MAX as u64), why))
        }
        V::Const { v, .. } => Some((v & 0xffff_ffff, NONE)),
        _ => None,
    }
}

fn read_only(pe: &Pe, addr: u64, len: u64) -> Option<&[u8]> {
    let rva = u32::try_from(addr.checked_sub(pe.image_base)?).ok()?;
    let len = u32::try_from(len).ok()?;
    let s = pe.section_of(rva)?;
    if s.chars & SCN_WRITE != 0 || rva.checked_add(len)? > s.va + s.vsize.max(s.rsize) {
        return None;
    }
    pe.bytes(rva, len)
}

fn imm_of(i: &Instruction, wide: bool) -> Option<u64> {
    let v = match i.op1_kind() {
        OpKind::Immediate8to32 => i.immediate8to32() as u32 as u64,
        OpKind::Immediate32 => i.immediate32() as u64,
        OpKind::Immediate8to64 => i.immediate8to64() as u64,
        OpKind::Immediate32to64 => i.immediate32to64() as u64,
        OpKind::Immediate8 => i.immediate8() as u64,
        _ => return None,
    };
    Some(if wide { v } else { v & 0xffff_ffff })
}

struct Body<'a> {
    pe: &'a Pe,
    insts: &'a [Instruction],
    lo: u64,
    hi: u64,
    at: HashMap<u64, usize>,
}

impl<'a> Body<'a> {
    fn idx(&self, t: u64) -> Result<Option<usize>, &'static str> {
        if t < self.lo || t >= self.hi {
            return Ok(None);
        }
        self.at
            .get(&t)
            .map(|&k| Some(k))
            .ok_or("switch: branch into an instruction")
    }

    /// A dword table load `[base + idx*4 + disp]`, or a byte index load `[base + idx + disp]`.
    fn table_operand(
        &self,
        i: &Instruction,
        s: &State,
        scale: u32,
    ) -> Option<(u64, u64, u64, u64, u64, Why)> {
        if i.op1_kind() != OpKind::Memory
            || i.memory_index_scale() != scale
            || i.segment_prefix() != Register::None
        {
            return None;
        }
        let b = gpr(i.memory_base()).filter(|_| i.memory_base().is_gpr64())?;
        let x = gpr(i.memory_index()).filter(|_| i.memory_index().is_gpr64())?;
        let V::Const { v: base, src } = s.r[b] else {
            return None;
        };
        let (max, why) = full_bound(s.r[x])?;
        if !known(why) || max >= MAX_ENTRIES {
            return None;
        }
        let disp = i.memory_displacement64();
        Some((base.wrapping_add(disp), max + 1, base, src, disp, why))
    }

    fn step(&self, i: &Instruction, s: &State, factory: &mut InstructionInfoFactory) -> State {
        let mut o = *s;
        let info = factory.info(i);
        // iced reports a 32-bit destination, which clears the upper half, as a write of the 64-bit register.
        let dst32 =
            i.op_count() > 0 && i.op0_kind() == OpKind::Register && i.op0_register().is_gpr32();
        for u in info.used_registers() {
            let Some(k) = gpr(u.register()) else { continue };
            match u.access() {
                OpAccess::Write | OpAccess::ReadWrite
                    if dst32 && gpr(i.op0_register()) == Some(k) =>
                {
                    o.r[k] = V::Bound {
                        max: u32::MAX as u64,
                        full: true,
                        why: NONE,
                    }
                }
                OpAccess::Write
                | OpAccess::ReadWrite
                | OpAccess::CondWrite
                | OpAccess::ReadCondWrite => o.r[k] = V::Top,
                _ => {}
            }
        }
        if i.rflags_modified() != 0 {
            o.f = F::Top;
        }
        if matches!(
            i.flow_control(),
            FlowControl::Call | FlowControl::IndirectCall
        ) {
            for k in VOLATILE {
                o.r[k] = V::Top;
            }
            o.f = F::Top;
            return o;
        }
        let d = gpr(i.op0_register());
        let d32 = i.op0_register().is_gpr32();
        let d64 = i.op0_register().is_gpr64();
        let s1 = gpr(i.op1_register());
        match i.code() {
            Code::Lea_r64_m if i.is_ip_rel_memory_operand() => {
                o.r[d.unwrap()] = V::Const {
                    v: i.ip_rel_memory_address(),
                    src: i.ip(),
                };
            }
            Code::Lea_r64_m | Code::Lea_r32_m
                if i.memory_index() == Register::None
                    && i.memory_base().is_gpr64()
                    && !i.is_ip_rel_memory_operand() =>
            {
                let b = gpr(i.memory_base()).unwrap();
                let disp = i.memory_displacement64();
                if let Some((m, why)) = full_bound(s.r[b])
                    && (disp as i64) >= 0
                    && let Some(n) = m.checked_add(disp)
                    && (d64 || n <= u32::MAX as u64)
                {
                    o.r[d.unwrap()] = V::Bound {
                        max: n,
                        full: true,
                        why,
                    };
                }
            }
            Code::Mov_r64_rm64 | Code::Mov_rm64_r64
                if i.op0_kind() == OpKind::Register && i.op1_kind() == OpKind::Register =>
            {
                o.r[d.unwrap()] = s.r[s1.unwrap()];
            }
            Code::Mov_r32_rm32 | Code::Mov_rm32_r32
                if i.op0_kind() == OpKind::Register && i.op1_kind() == OpKind::Register =>
            {
                if let Some((m, why)) = low_bound(s.r[s1.unwrap()]) {
                    o.r[d.unwrap()] = V::Bound {
                        max: m,
                        full: true,
                        why,
                    };
                }
            }
            Code::Movsxd_r64_rm32 if i.op1_kind() == OpKind::Register => {
                if let Some((m, why)) = low_bound(s.r[s1.unwrap()])
                    && m < 1 << 31
                {
                    o.r[d.unwrap()] = V::Bound {
                        max: m,
                        full: true,
                        why,
                    };
                }
            }
            Code::Movsxd_r64_rm32 | Code::Mov_r32_rm32 => {
                if let Some((table, n, base, base_src, disp, why)) = self.table_operand(i, s, 4) {
                    let signed = i.code() == Code::Movsxd_r64_rm32;
                    o.r[d.unwrap()] = V::Entry(Load {
                        ip: i.ip(),
                        table,
                        n,
                        signed,
                        base,
                        base_src,
                        disp,
                        why,
                    });
                }
            }
            Code::Movzx_r32_rm8 | Code::Movzx_r64_rm8 => {
                let mut v = V::Bound {
                    max: 0xff,
                    full: true,
                    why: one(i.ip()),
                };
                if let Some((t, n, ..)) = self.table_operand(i, s, 1)
                    && let Some(b) = read_only(self.pe, t, n)
                {
                    v = V::Bound {
                        max: *b.iter().max().unwrap() as u64,
                        full: true,
                        why: one(i.ip()),
                    };
                }
                o.r[d.unwrap()] = v;
            }
            Code::Movzx_r32_rm16 | Code::Movzx_r64_rm16 => {
                o.r[d.unwrap()] = V::Bound {
                    max: 0xffff,
                    full: true,
                    why: one(i.ip()),
                };
            }
            Code::And_rm32_imm8
            | Code::And_rm32_imm32
            | Code::And_EAX_imm32
            | Code::And_rm64_imm8
            | Code::And_rm64_imm32
            | Code::And_RAX_imm32
                if i.op0_kind() == OpKind::Register =>
            {
                let imm = imm_of(i, d64).unwrap();
                let prev = if d64 {
                    full_bound(s.r[d.unwrap()])
                } else {
                    low_bound(s.r[d.unwrap()])
                };
                o.r[d.unwrap()] = match prev {
                    Some((m, why)) if m <= imm => V::Bound {
                        max: m,
                        full: true,
                        why,
                    },
                    _ => V::Bound {
                        max: imm,
                        full: true,
                        why: one(i.ip()),
                    },
                };
            }
            Code::Shr_rm32_imm8 | Code::Shr_rm64_imm8 | Code::Shr_rm32_1 | Code::Shr_rm64_1
                if i.op0_kind() == OpKind::Register =>
            {
                let c = if matches!(i.code(), Code::Shr_rm32_1 | Code::Shr_rm64_1) {
                    1
                } else {
                    i.immediate8() as u32 & if d64 { 63 } else { 31 }
                };
                let prev = if d64 {
                    full_bound(s.r[d.unwrap()])
                } else {
                    low_bound(s.r[d.unwrap()])
                };
                if let Some((m, why)) = prev {
                    o.r[d.unwrap()] = V::Bound {
                        max: m >> c,
                        full: true,
                        why,
                    };
                }
            }
            Code::Add_rm64_r64 | Code::Add_r64_rm64
                if i.op0_kind() == OpKind::Register && i.op1_kind() == OpKind::Register =>
            {
                let (a, b) = (s.r[d.unwrap()], s.r[s1.unwrap()]);
                let t = match (a, b) {
                    (V::Entry(l), V::Const { v, src }) | (V::Const { v, src }, V::Entry(l)) => {
                        V::Target {
                            load: l,
                            addend: v,
                            addend_src: src,
                        }
                    }
                    _ => V::Top,
                };
                o.r[d.unwrap()] = t;
            }
            Code::Cmp_rm32_imm8
            | Code::Cmp_rm32_imm32
            | Code::Cmp_EAX_imm32
            | Code::Cmp_rm64_imm8
            | Code::Cmp_rm64_imm32
            | Code::Cmp_RAX_imm32
                if i.op0_kind() == OpKind::Register && (d32 || d64) =>
            {
                o.f = F::Cmp {
                    reg: d.unwrap(),
                    wide: d64,
                    imm: imm_of(i, d64).unwrap(),
                    ip: i.ip(),
                };
            }
            _ => {}
        }
        if let F::Cmp { reg, .. } = o.f
            && o.r[reg] != s.r[reg]
        {
            o.f = F::Top;
        }
        o
    }

    /// The state on the edge out of conditional branch `i`.
    fn refine(&self, i: &Instruction, s: &State, taken: bool) -> State {
        let mut o = *s;
        let F::Cmp { reg, wide, imm, ip } = s.f else {
            return o;
        };
        let le = match (i.code(), taken) {
            (Code::Ja_rel8_64 | Code::Ja_rel32_64, false)
            | (Code::Jbe_rel8_64 | Code::Jbe_rel32_64, true) => Some(imm),
            (Code::Jae_rel8_64 | Code::Jae_rel32_64, false)
            | (Code::Jb_rel8_64 | Code::Jb_rel32_64, true) => imm.checked_sub(1),
            _ => None,
        };
        let Some(m) = le else { return o };
        let cur = s.r[reg];
        o.r[reg] = if wide {
            match full_bound(cur) {
                Some((c, why)) if c <= m && known(why) => V::Bound {
                    max: c,
                    full: true,
                    why,
                },
                _ => V::Bound {
                    max: m,
                    full: true,
                    why: one(ip),
                },
            }
        } else {
            match cur {
                V::Bound {
                    max: c,
                    full: true,
                    why,
                } if c <= m && known(why) => cur,
                V::Bound {
                    max: c, full: true, ..
                } if c <= u32::MAX as u64 => V::Bound {
                    max: m,
                    full: true,
                    why: one(ip),
                },
                _ => V::Bound {
                    max: m,
                    full: false,
                    why: one(ip),
                },
            }
        };
        o
    }

    fn targets_of(&self, v: V) -> Option<Vec<u64>> {
        let V::Target { load, addend, .. } = v else {
            return None;
        };
        let b = read_only(self.pe, load.table, load.n * 4)?;
        Some(
            b.chunks_exact(4)
                .map(|c| {
                    let e = u32::from_le_bytes(c.try_into().unwrap());
                    addend.wrapping_add(if load.signed {
                        e as i32 as i64 as u64
                    } else {
                        e as u64
                    })
                })
                .collect(),
        )
    }

    fn succs(
        &self,
        k: usize,
        i: &Instruction,
        post: &State,
        out: &mut Vec<(usize, State)>,
    ) -> Result<(), &'static str> {
        out.clear();
        let next = (k + 1 < self.insts.len()).then_some(k + 1);
        match i.flow_control() {
            FlowControl::Next
            | FlowControl::Call
            | FlowControl::IndirectCall
            | FlowControl::XbeginXabortXend => out.extend(next.map(|n| (n, *post))),
            FlowControl::ConditionalBranch => {
                if matches!(i.op0_kind(), OpKind::NearBranch64)
                    && let Some(t) = self.idx(i.near_branch64())?
                {
                    out.push((t, self.refine(i, post, true)));
                }
                out.extend(next.map(|n| (n, self.refine(i, post, false))));
            }
            FlowControl::UnconditionalBranch => {
                if matches!(i.op0_kind(), OpKind::NearBranch64)
                    && let Some(t) = self.idx(i.near_branch64())?
                {
                    out.push((t, *post));
                }
            }
            FlowControl::IndirectBranch if !i.is_ip_rel_memory_operand() => {
                if let Some(r) = gpr(i.op0_register())
                    && let Some(ts) = self.targets_of(post.r[r])
                {
                    for t in ts {
                        match self.idx(t)? {
                            Some(t) => out.push((t, *post)),
                            None => return Err("switch: table entry outside the function"),
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// Recovers the tables of every reachable `jmp reg` in the function `[begin, end)` (RVAs),
/// whose instructions are `insts`, or says why it cannot.
pub fn recover(
    pe: &Pe,
    begin: u32,
    end: u32,
    insts: &[Instruction],
) -> Result<Vec<Switch>, &'static str> {
    recover_with(pe, begin, end, insts, &[], None)
}

/// [`recover`], knowing of `extra` functions besides the image's exception directory (code
/// moved in memory), for the arguments its callees read.
pub fn recover_with(
    pe: &Pe,
    begin: u32,
    end: u32,
    insts: &[Instruction],
    extra: &[RuntimeFunction],
    alias: Option<Alias<'_>>,
) -> Result<Vec<Switch>, &'static str> {
    let base = pe.image_base;
    let f = Body {
        pe,
        insts,
        lo: base + begin as u64,
        hi: base + end as u64,
        at: insts.iter().enumerate().map(|(k, i)| (i.ip(), k)).collect(),
    };
    if insts.is_empty() {
        return Ok(Vec::new());
    }
    let mut factory = InstructionInfoFactory::new();
    // 1. Must-analysis to a fixpoint.
    let mut ins: Vec<Option<State>> = vec![None; insts.len()];
    let mut visits = vec![0u32; insts.len()];
    ins[0] = Some(State {
        r: [V::Top; 16],
        f: F::Top,
    });
    let mut work = vec![0usize];
    let mut queued = vec![false; insts.len()];
    queued[0] = true;
    let mut budget = 64 * insts.len() + 4096;
    let mut out = Vec::new();
    while let Some(k) = work.pop() {
        queued[k] = false;
        budget = budget
            .checked_sub(1)
            .ok_or("switch: analysis did not converge")?;
        let s = ins[k].unwrap();
        let post = f.step(&insts[k], &s, &mut factory);
        f.succs(k, &insts[k], &post, &mut out)?;
        for &(t, ref e) in &out {
            let new = match ins[t] {
                None => *e,
                Some(old) => {
                    let mut j = join(&old, e);
                    visits[t] += 1;
                    if visits[t] > 8 {
                        j = widen(&old, &j);
                    }
                    if j == old {
                        continue;
                    }
                    j
                }
            };
            ins[t] = Some(new);
            if !queued[t] {
                queued[t] = true;
                work.push(t);
            }
        }
    }
    // 2. Read off the switches.
    let mut idx_tables: HashMap<u64, (u64, u32, Why)> = HashMap::new();
    let mut switches = Vec::new();
    for (k, i) in insts.iter().enumerate() {
        let Some(s) = ins[k] else { continue };
        if matches!(i.code(), Code::Movzx_r32_rm8 | Code::Movzx_r64_rm8)
            && let Some((t, n, .., why)) = f.table_operand(i, &s, 1)
        {
            idx_tables.insert(i.ip(), (t, n as u32, why));
        }
        if i.flow_control() != FlowControl::IndirectBranch || i.is_ip_rel_memory_operand() {
            continue;
        }
        let r = gpr(i.op0_register()).ok_or("indirect jump through memory (not a switch)")?;
        let post = f.step(i, &s, &mut factory);
        let v = post.r[r];
        let V::Target {
            load,
            addend,
            addend_src,
        } = v
        else {
            return Err("indirect jump (no switch table proven)");
        };
        if !known(load.why) {
            return Err("switch: index bound not proven (or by more than four instructions)");
        }
        let targets = f
            .targets_of(v)
            .ok_or("switch: table not in read-only data")?;
        let source = if load.base_src != 0
            && load.base_src == addend_src
            && load.disp == 0
            && addend == load.table
        {
            Source::Lea(load.base_src)
        } else {
            let li = &insts[f.at[&load.ip]];
            if li.memory_displ_size() < 4 || load.disp as i64 as i32 as i64 != load.disp as i64 {
                return Err("switch: table address not retargetable");
            }
            Source::Disp { base: load.base }
        };
        switches.push(Switch {
            jmp: i.ip(),
            table: load.table,
            entries: load.n as u32,
            signed: load.signed,
            addend,
            targets,
            load: load.ip,
            source,
            guards: load.why.iter().copied().filter(|&g| g != 0).collect(),
            index_table: None,
        });
    }
    for sw in &mut switches {
        for g in sw.guards.clone() {
            if let Some(&(t, n, why)) = idx_tables.get(&g) {
                if !known(why) || sw.index_table.is_some_and(|x| x != (t, n)) {
                    return Err("switch: index table not proven");
                }
                sw.index_table = Some((t, n));
                sw.guards.extend(why.iter().copied().filter(|&g| g != 0));
            }
        }
    }
    for sw in &switches {
        for g in &sw.guards {
            let gi = &insts[f.at[g]];
            if !matches!(
                gi.mnemonic(),
                iced_x86::Mnemonic::Cmp | iced_x86::Mnemonic::Movzx | iced_x86::Mnemonic::And
            ) {
                return Err("switch: bound not proven by a compare");
            }
        }
    }
    for a in &switches {
        for b in &switches {
            if a.table == b.table
                && (a.signed != b.signed
                    || a.source.is_lea() != b.source.is_lea()
                    || (!a.source.is_lea() && a.addend != b.addend))
            {
                return Err("switch: one table read two ways");
            }
        }
    }
    // 3. Values that differ once the tables move must not escape.
    taint(&f, &ins, &switches, extra, alias, &mut factory)?;
    Ok(switches)
}

/// Byte lanes of a register access: bits 0-7, 8-15, 16-31, 32-63, four bits per register.
fn lanes(r: Register) -> Option<(usize, u64)> {
    let k = gpr(r)?;
    let m = if r.is_gpr64() {
        0xf
    } else if r.is_gpr32() {
        0x7
    } else if r.is_gpr16() {
        0x3
    } else if matches!(r, Register::AH | Register::CH | Register::DH | Register::BH) {
        0x2
    } else {
        0x1
    };
    Some((k, m << (4 * k)))
}

fn reg_lanes(regs: &[usize]) -> u64 {
    regs.iter().fold(0, |m, &r| m | 0xf << (4 * r))
}

/// Which of the argument registers a function may read before writing them, per the ABI only
/// as far as it calls functions this cannot see into.
/// For the new image: the old image, and each moved function's new entry -> old entry. A call
/// to a moved function is summarised from its original (the simulation proves the copy runs
/// the same instructions, and a split copy's fragments are not one range to scan).
pub type Alias<'a> = (&'a Pe, &'a HashMap<u32, u32>);

struct Callees<'a> {
    pe: &'a Pe,
    starts: Vec<(u32, u32)>,
    memo: HashMap<u32, u64>,
    alias: Option<(Box<Callees<'a>>, &'a HashMap<u32, u32>)>,
}

impl<'a> Callees<'a> {
    fn new(pe: &'a Pe, extra: &[RuntimeFunction]) -> Self {
        let mut starts: Vec<(u32, u32)> = pe
            .pdata()
            .iter()
            .chain(extra)
            .map(|rf| (rf.begin, rf.end))
            .collect();
        starts.sort_unstable();
        starts.dedup_by_key(|s| s.0);
        Callees {
            pe,
            starts,
            memo: HashMap::new(),
            alias: None,
        }
    }

    /// Lanes of rcx, rdx, r8, r9 that a call to `target` may read.
    fn reads(&mut self, target: u64, depth: u32, factory: &mut InstructionInfoFactory) -> u64 {
        let all = reg_lanes(&ARGS);
        let Some(rva) = target
            .checked_sub(self.pe.image_base)
            .and_then(|r| u32::try_from(r).ok())
        else {
            return all;
        };
        if let Some(&m) = self.memo.get(&rva) {
            return m;
        }
        if let Some((old, map)) = &mut self.alias
            && let Some(&o) = map.get(&rva)
        {
            let base = old.pe.image_base;
            return old.reads(base + o as u64, depth, factory);
        }
        let Ok(k) = self.starts.binary_search_by_key(&rva, |s| s.0) else {
            return all;
        };
        if depth > 16 {
            return all;
        }
        self.memo.insert(rva, all);
        let (b, e) = self.starts[k];
        let m = self.scan(b, e, depth, factory).unwrap_or(all);
        self.memo.insert(rva, m);
        m
    }

    fn scan(
        &mut self,
        b: u32,
        e: u32,
        depth: u32,
        factory: &mut InstructionInfoFactory,
    ) -> Option<u64> {
        let insts = crate::analyze::decode(self.pe, b, e)?;
        let at: HashMap<u64, usize> = insts.iter().enumerate().map(|(k, i)| (i.ip(), k)).collect();
        let (lo, hi) = (self.pe.image_base + b as u64, self.pe.image_base + e as u64);
        let args = reg_lanes(&ARGS);
        // Must-written lanes on entry to each instruction.
        let mut w: Vec<Option<u64>> = vec![None; insts.len()];
        w[0] = Some(0);
        let mut work = vec![0usize];
        let mut reads = 0u64;
        while let Some(k) = work.pop() {
            let i = &insts[k];
            let mut cur = w[k].unwrap();
            let info = factory.info(i);
            for u in info.used_registers() {
                if let Some((_, m)) = lanes(u.register())
                    && matches!(
                        u.access(),
                        OpAccess::Read
                            | OpAccess::CondRead
                            | OpAccess::ReadWrite
                            | OpAccess::ReadCondWrite
                    )
                {
                    reads |= m & args & !cur;
                }
            }
            for u in info.used_registers() {
                if let Some((_, m)) = lanes(u.register())
                    && matches!(u.access(), OpAccess::Write | OpAccess::ReadWrite)
                {
                    cur |= m;
                }
            }
            let mut next: Vec<usize> = Vec::new();
            let fall = (k + 1 < insts.len()).then_some(k + 1);
            match i.flow_control() {
                FlowControl::Next | FlowControl::Interrupt => next.extend(fall),
                FlowControl::Call | FlowControl::IndirectCall => {
                    let r = if i.flow_control() == FlowControl::Call
                        && i.op0_kind() == OpKind::NearBranch64
                    {
                        self.reads(i.near_branch64(), depth + 1, factory)
                    } else {
                        args
                    };
                    reads |= r & !cur;
                    cur |= reg_lanes(&VOLATILE);
                    next.extend(fall);
                }
                FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
                    if i.op0_kind() == OpKind::NearBranch64 =>
                {
                    let t = i.near_branch64();
                    if t >= lo && t < hi {
                        next.push(*at.get(&t)?);
                    } else {
                        reads |= self.reads(t, depth + 1, factory) & !cur;
                    }
                    if i.flow_control() == FlowControl::ConditionalBranch {
                        next.extend(fall);
                    }
                }
                FlowControl::Return => {}
                FlowControl::Exception if matches!(i.code(), Code::Ud2) => {}
                _ => reads |= args & !cur,
            }
            if matches!(i.code(), Code::Int3) {
                next.clear();
            }
            for n in next {
                let v = match w[n] {
                    None => cur,
                    Some(o) => o & cur,
                };
                if w[n] != Some(v) {
                    w[n] = Some(v);
                    work.push(n);
                }
            }
        }
        Some(reads)
    }
}

fn taint(
    f: &Body,
    ins: &[Option<State>],
    switches: &[Switch],
    extra: &[RuntimeFunction],
    alias: Option<Alias<'_>>,
    factory: &mut InstructionInfoFactory,
) -> Result<(), &'static str> {
    let insts = f.insts;
    let mut lea_src = HashSet::new();
    let mut loads = HashSet::new();
    let mut adds = HashSet::new();
    let mut ok_read: HashSet<(u64, usize)> = HashSet::new();
    for sw in switches {
        if let Source::Lea(ip) = sw.source {
            lea_src.insert(ip);
            let li = &insts[f.at[&sw.load]];
            ok_read.insert((sw.load, gpr(li.memory_base()).unwrap()));
        }
        loads.insert(sw.load);
        let ji = &insts[f.at[&sw.jmp]];
        ok_read.insert((sw.jmp, gpr(ji.op0_register()).unwrap()));
    }
    // The add of each switch: the instruction whose result is the Target in the jmp register.
    for (k, i) in insts.iter().enumerate() {
        let Some(s) = ins[k] else { continue };
        if matches!(i.code(), Code::Add_rm64_r64 | Code::Add_r64_rm64)
            && i.op0_kind() == OpKind::Register
            && i.op1_kind() == OpKind::Register
        {
            let post = f.step(i, &s, factory);
            if let V::Target { load, .. } = post.r[gpr(i.op0_register()).unwrap()]
                && loads.contains(&load.ip)
            {
                adds.insert(i.ip());
                ok_read.insert((i.ip(), gpr(i.op0_register()).unwrap()));
                ok_read.insert((i.ip(), gpr(i.op1_register()).unwrap()));
            }
        }
    }
    let mut callees = Callees::new(f.pe, extra);
    callees.alias = alias.map(|(pe, m)| (Box::new(Callees::new(pe, &[])), m));
    #[derive(Clone, Copy, PartialEq)]
    struct T {
        /// Register lanes that may hold a value that differs once the tables move.
        r: u64,
        /// Status flags that may still hold the table add's result.
        f: u32,
    }
    let mut st: Vec<Option<T>> = vec![None; insts.len()];
    st[0] = Some(T { r: 0, f: 0 });
    let mut work = vec![0usize];
    let mut out = Vec::new();
    while let Some(k) = work.pop() {
        let i = &insts[k];
        let mut t = st[k].unwrap();
        let info = factory.info(i).clone();
        for u in info.used_registers() {
            let Some((r, m)) = lanes(u.register()) else {
                continue;
            };
            if matches!(
                u.access(),
                OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
            ) && t.r & m != 0
                && !ok_read.contains(&(i.ip(), r))
            {
                return Err("switch: a moved table's address or entry escapes");
            }
        }
        if t.f & i.rflags_read() != 0 {
            return Err("switch: flags of the table add are read");
        }
        let external = |i: &Instruction| {
            matches!(i.op0_kind(), OpKind::NearBranch64)
                && f.idx(i.near_branch64()).ok().flatten().is_none()
        };
        let live: u64 = match i.flow_control() {
            FlowControl::Return => reg_lanes(&[RAX]) | reg_lanes(&NONVOLATILE),
            FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch if external(i) => {
                callees.reads(i.near_branch64(), 0, factory) | reg_lanes(&NONVOLATILE)
            }
            FlowControl::IndirectBranch if i.is_ip_rel_memory_operand() => {
                reg_lanes(&ARGS) | reg_lanes(&NONVOLATILE)
            }
            FlowControl::Call if i.op0_kind() == OpKind::NearBranch64 => {
                callees.reads(i.near_branch64(), 0, factory)
            }
            FlowControl::Call | FlowControl::IndirectCall => reg_lanes(&ARGS),
            _ => 0,
        };
        if t.r & live != 0 {
            return Err("switch: a moved table's address or entry is live at a call or exit");
        }
        for u in info.used_registers() {
            let Some((_, m)) = lanes(u.register()) else {
                continue;
            };
            if matches!(u.access(), OpAccess::Write | OpAccess::ReadWrite) {
                t.r &= !m;
            }
        }
        t.f &= !(i.rflags_written() | i.rflags_cleared() | i.rflags_set());
        if matches!(
            i.flow_control(),
            FlowControl::Call | FlowControl::IndirectCall
        ) {
            t.r &= !reg_lanes(&VOLATILE);
            t.f = 0;
        }
        if lea_src.contains(&i.ip()) || loads.contains(&i.ip()) || adds.contains(&i.ip()) {
            t.r |= reg_lanes(&[gpr(i.op0_register()).unwrap()]);
        }
        if adds.contains(&i.ip()) {
            t.f = STATUS;
        }
        let post = f.step(i, &ins[k].unwrap(), factory);
        f.succs(k, i, &post, &mut out)?;
        for &(s, _) in &out {
            let n = match st[s] {
                None => t,
                Some(o) => T {
                    r: o.r | t.r,
                    f: o.f | t.f,
                },
            };
            if st[s] != Some(n) {
                st[s] = Some(n);
                work.push(s);
            }
        }
    }
    Ok(())
}

/// The addresses an instruction names as data: RIP-relative operands, 32-bit
/// displacements and immediates read as RVAs.
pub fn data_refs(i: &Instruction, image_base: u64, out: &mut Vec<u64>) {
    if i.is_ip_rel_memory_operand() {
        out.push(i.ip_rel_memory_address());
    } else if i.memory_displ_size() >= 4 {
        out.push(image_base.wrapping_add(i.memory_displacement64() & 0xffff_ffff));
    }
    for k in 0..i.op_count() {
        if matches!(
            i.op_kind(k),
            OpKind::Immediate32 | OpKind::Immediate32to64 | OpKind::Immediate64
        ) {
            out.push(image_base.wrapping_add(i.immediate(k) & 0xffff_ffff));
        }
    }
}

/// The dword tables of recovered switches, to find code that shares them.
pub struct Tables(BTreeMap<u64, (u64, Vec<u32>, Vec<u64>)>);

impl Tables {
    /// From (function begin, switch) pairs.
    pub fn new<'a>(switches: impl Iterator<Item = (u32, &'a Switch)>) -> Tables {
        let mut m: BTreeMap<u64, (u64, Vec<u32>, Vec<u64>)> = BTreeMap::new();
        for (fb, sw) in switches {
            let e = m
                .entry(sw.table)
                .or_insert((sw.table, Vec::new(), Vec::new()));
            e.0 = e.0.max(sw.table + 4 * sw.entries as u64);
            if !e.1.contains(&fb) {
                e.1.push(fb);
            }
            e.2.push(sw.source_ip());
        }
        Tables(m)
    }

    /// Functions owning a table that `addr`, named by the instruction at `from`, points into,
    /// unless `from` is one of that table's own sources.
    pub fn shared_by(&self, addr: u64, from: Option<u64>, out: &mut Vec<u32>) {
        let mut it = self.0.range(..=addr).rev();
        // Tables may overlap: look back over every table that could contain `addr`.
        for (_, (e, fbs, ok)) in it.by_ref().take(8) {
            if addr < *e && !from.is_some_and(|f| ok.contains(&f)) {
                out.extend(fbs);
            }
        }
    }

    /// Functions whose tables overlap another function's table.
    pub fn overlapping(&self) -> Vec<u32> {
        let v: Vec<_> = self.0.iter().collect();
        let mut out = Vec::new();
        for (k, (_, (e, fbs, _))) in v.iter().enumerate() {
            if fbs.len() > 1 {
                out.extend(fbs.iter());
            }
            if let Some((s2, (_, f2, _))) = v.get(k + 1)
                && **s2 < *e
                && fbs != f2
            {
                out.extend(fbs.iter().chain(f2.iter()));
            }
        }
        out
    }
}

/// A moved function's fresh copy of one of its tables.
pub struct NewTable {
    pub func: u32,
    pub table: u64,
    pub rva: u32,
    pub entries: u32,
}

/// Reserves room at `*at` for fresh copies of the tables of the moved functions `moved` (old
/// begins).
pub fn place_tables(
    switches: &HashMap<u32, Vec<Switch>>,
    moved: impl Iterator<Item = u32>,
    at: &mut u32,
) -> Vec<NewTable> {
    let mut out: Vec<NewTable> = Vec::new();
    for ob in moved {
        let Some(v) = switches.get(&ob) else { continue };
        let mut seen: BTreeMap<u64, u32> = BTreeMap::new();
        for sw in v {
            let e = seen.entry(sw.table).or_insert(0);
            *e = (*e).max(sw.entries);
        }
        for (table, entries) in seen {
            *at = at.div_ceil(16) * 16;
            out.push(NewTable {
                func: ob,
                table,
                rva: *at,
                entries,
            });
            *at += 4 * entries;
        }
    }
    out
}

/// Writes the fresh tables of the moved function `func` (old begin) into the new code `text` (at
/// `text_rva`) and aims its table-naming instructions at them; `new_rva` gives the new RVA of
/// each of its old instruction addresses.
pub fn emit(
    pe: &Pe,
    switches: &HashMap<u32, Vec<Switch>>,
    func: u32,
    new_rva: &dyn Fn(u64) -> Option<u32>,
    tables: &[NewTable],
    text: &mut [u8],
    text_rva: u32,
) -> anyhow::Result<()> {
    use anyhow::{Context, bail};
    let base = pe.image_base;
    let Some(v) = switches.get(&func) else {
        return Ok(());
    };
    let new_addr = |ip: u64| {
        new_rva(ip)
            .map(|r| base + r as u64)
            .context("switch: instruction not copied")
    };
    let mut patched = HashSet::new();
    for sw in v {
        let rva = tables
            .iter()
            .find(|t| t.func == func && t.table == sw.table)
            .context("switch: table not placed")?
            .rva;
        let new_table = base + rva as u64;
        for (k, &t) in sw.targets.iter().enumerate() {
            let e = sw
                .entry_for(new_addr(t)?, new_table)
                .with_context(|| format!("switch {:#x}: entry {k} out of range", sw.jmp))?;
            let at = (rva - text_rva) as usize + 4 * k;
            text[at..at + 4].copy_from_slice(&e.to_le_bytes());
        }
        let ip = sw.source_ip();
        if !patched.insert(ip) {
            continue;
        }
        let new_ip = new_addr(ip)?;
        let off = (new_ip - base) as u32 - text_rva;
        let bytes = &text[off as usize..(off as usize + 15).min(text.len())];
        let mut d = iced_x86::Decoder::with_ip(64, bytes, new_ip, iced_x86::DecoderOptions::NONE);
        let i = d.decode();
        let offs = d.get_constant_offsets(&i);
        if !offs.has_displacement() || offs.displacement_size() != 4 {
            bail!(
                "switch {:#x}: table source at {ip:#x} has no 32-bit displacement",
                sw.jmp
            );
        }
        let disp = match sw.source {
            Source::Lea(_) => new_table as i64 - (new_ip + i.len() as u64) as i64,
            Source::Disp { base: b } => new_table as i64 - b as i64,
        };
        let disp = i32::try_from(disp)
            .with_context(|| format!("switch {:#x}: table out of reach", sw.jmp))?;
        let at = off as usize + offs.displacement_offset();
        text[at..at + 4].copy_from_slice(&disp.to_le_bytes());
    }
    Ok(())
}

/// The validator's side: tables recovered afresh from the old function in the old image and
/// from the moved one in the new image, paired as the simulation reaches them.
pub struct Pairing {
    old: Vec<Switch>,
    new: Vec<Switch>,
    /// (old index, new index) of switches whose jumps the simulation paired.
    jumps: Vec<(usize, usize)>,
    /// (old ip, new ip) of table-naming instructions accepted as differing only in the table.
    sources: Vec<(u64, u64)>,
}

fn has_switch(insts: &[Instruction]) -> bool {
    insts
        .iter()
        .any(|i| i.flow_control() == FlowControl::IndirectBranch && !i.is_ip_rel_memory_operand())
}

impl Pairing {
    /// Recovers the tables of the function at `[ob, oe)` in `old` and of its copy at `nb` in `new`.
    /// `extra`: functions the new image runs that its exception directory does not list.
    pub fn new(
        old: &Pe,
        new: &Pe,
        ob: u32,
        oe: u32,
        nb: u32,
        extra: &[RuntimeFunction],
        alias: &HashMap<u32, u32>,
    ) -> Result<Pairing, String> {
        let old_pe = old;
        let side = |pe: &Pe, b: u32, what: &str, extra: &[RuntimeFunction], alias: Option<Alias<'_>>| {
            let insts = crate::analyze::decode(pe, b, b + (oe - ob))
                .ok_or(format!("{what} function does not decode"))?;
            if !has_switch(&insts) {
                return Ok(Vec::new());
            }
            recover_with(pe, b, b + (oe - ob), &insts, extra, alias)
                .map_err(|e| format!("{what} function: {e}"))
        };
        let old = side(old, ob, "old", &[], None)?;
        // A function without tables has nothing to pair (and its copy may be split).
        let new = if old.is_empty() {
            Vec::new()
        } else {
            side(new, nb, "new", extra, Some((old_pe, alias)))?
        };
        Ok(Pairing {
            old,
            new,
            jumps: Vec::new(),
            sources: Vec::new(),
        })
    }

    fn named(i: &Instruction, sw: &Switch) -> u64 {
        match sw.source {
            Source::Lea(_) => i.ip_rel_memory_address(),
            Source::Disp { base } => base.wrapping_add(i.memory_displacement64()),
        }
    }

    /// `io` and `inn` differ only in naming the old and the new copy of a table.
    pub fn same_but_table(&mut self, io: &Instruction, inn: &Instruction) -> bool {
        let (Some(a), Some(b)) = (
            self.old.iter().find(|s| s.source_ip() == io.ip()),
            self.new.iter().find(|s| s.source_ip() == inn.ip()),
        ) else {
            return false;
        };
        if a.source.is_lea() != b.source.is_lea()
            || io.code() != inn.code()
            || Self::named(io, a) != a.table
            || Self::named(inn, b) != b.table
        {
            return false;
        }
        let mut c = *inn;
        c.set_memory_displacement64(io.memory_displacement64());
        if c != *io {
            return false;
        }
        self.sources.push((io.ip(), inn.ip()));
        true
    }

    /// The paired targets of the paired indirect jumps `io` and `inn`.
    pub fn targets(
        &mut self,
        io: &Instruction,
        inn: &Instruction,
    ) -> Result<Vec<(u64, u64)>, String> {
        let a = self
            .old
            .iter()
            .position(|s| s.jmp == io.ip())
            .ok_or(format!(
                "{:#x}: indirect jump with no proven table",
                io.ip()
            ))?;
        let b = self
            .new
            .iter()
            .position(|s| s.jmp == inn.ip())
            .ok_or(format!(
                "{:#x}: indirect jump with no proven table",
                inn.ip()
            ))?;
        let (x, y) = (&self.old[a], &self.new[b]);
        if x.entries != y.entries
            || x.signed != y.signed
            || x.source.is_lea() != y.source.is_lea()
            || x.guards.len() != y.guards.len()
            || x.index_table != y.index_table
        {
            return Err(format!(
                "{:#x}: table of {} entries becomes one of {}",
                io.ip(),
                x.entries,
                y.entries
            ));
        }
        if !x.source.is_lea() && x.addend != y.addend {
            return Err(format!("{:#x}: table addend changed", io.ip()));
        }
        self.jumps.push((a, b));
        Ok(x.targets
            .iter()
            .copied()
            .zip(y.targets.iter().copied())
            .collect())
    }

    /// After the simulation: the loads, table sources and bound proofs of each paired switch are
    /// paired instructions, every accepted table difference belongs to one, and each new table
    /// lies in a read-only section the old image does not have.
    pub fn finish(
        &self,
        pair: &HashMap<u64, u64>,
        new: &Pe,
        old_sections: usize,
    ) -> Result<(), String> {
        let mut ok_sources = HashSet::new();
        for &(a, b) in &self.jumps {
            let (x, y) = (&self.old[a], &self.new[b]);
            let paired = |o: u64, n: u64| pair.get(&o) == Some(&n);
            if !paired(x.load, y.load) {
                return Err(format!("{:#x}: table load not paired", x.jmp));
            }
            if !paired(x.source_ip(), y.source_ip()) {
                return Err(format!("{:#x}: table address not paired", x.jmp));
            }
            for (g, h) in x.guards.iter().zip(&y.guards) {
                if !paired(*g, *h) {
                    return Err(format!(
                        "{:#x}: index bound {g:#x} is not the same instruction in the new image",
                        x.jmp
                    ));
                }
            }
            let rva = y.table.wrapping_sub(new.image_base) as u32;
            let in_new_ro = new.sections[old_sections..].iter().any(|s| {
                rva >= s.va && rva + 4 * y.entries <= s.va + s.vsize && s.chars & SCN_WRITE == 0
            });
            if !in_new_ro {
                return Err(format!(
                    "{:#x}: new table at {:#x} is not in a new read-only section",
                    x.jmp, y.table
                ));
            }
            ok_sources.insert((x.source_ip(), y.source_ip()));
        }
        for s in &self.sources {
            if !ok_sources.contains(s) {
                return Err(format!("{:#x}: names a table no paired switch uses", s.0));
            }
        }
        Ok(())
    }
}
