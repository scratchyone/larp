//! The whole-wave state and its transfer function: one RDNA2 wave of 32 or 64
//! lanes, stepped one decoded instruction at a time.
//!
//! [`Wave`] holds the architectural state the ALU instructions read and write
//! (SGPRs by operand code, VGPRs by register and lane, SCC, MODE, the program
//! counter). [`step`] applies one `larp_shader::gfx10::Instruction` to it: SALU and
//! SOPP here, VALU and the lane-crossing DS ops in [`crate::valu`]. Like the lane
//! ops it is generic over [`Bv`]: the concrete reading is the reference
//! interpreter ([`run`]), the symbolic one gives a block's whole-wave transfer
//! function as terms. Control flow is concrete; a branch whose condition is a
//! symbolic term returns [`Flow::Branch`] for the caller to split.
//!
//! Instructions outside the ALU (memory, export, interpolation) go to an [`Ext`]
//! hook; without one they are [`Unsupported`].
//!
//! Assumptions, stated once:
//! - Every instruction completes before the next starts. `s_waitcnt`,
//!   `s_waitcnt_vscnt`, `s_nop`, `s_inst_prefetch`, `s_barrier` (one wave alone in
//!   its group, or every wave at the same barrier) and `s_sendmsg` change no state
//!   this model holds, and are no-ops. The data hazards the guide leaves to the
//!   program (required `s_nop`s, VALU-writes-SGPR-then-VMEM, `v_permlane` after
//!   `v_cmpx`) are assumed respected by the program and are not modelled.
//! - Wave32 lane masks are the low dword (`exec_lo`, `vcc_lo`); VALU writes of a
//!   mask in wave32 touch only that dword.
//! - `s_setreg*` writes MODE bits as given (all 32 bits writable); other hardware
//!   registers are kept in [`Wave::hwreg`] and read back by `s_getreg_b32`.

use std::collections::BTreeMap;

use larp_shader::gfx10::{self, Encoding, Fields, Instruction, Operand};

use crate::bv::{self, Bv, C, S};
use crate::ops::{self, LaneIn};

/// Operand codes of the special scalar registers.
pub mod code {
    pub const VCC: u8 = 106;
    pub const M0: u8 = 124;
    pub const NULL: u8 = 125;
    pub const EXEC: u8 = 126;
}

/// The hardware register id of MODE (`s_setreg`/`s_getreg`).
pub const HW_REG_MODE: u8 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unsupported(pub String);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "unsupported: {}", self.0)
    }
}

impl std::error::Error for Unsupported {}

pub(crate) fn unsupported<T>(what: impl Into<String>) -> Result<T, Unsupported> {
    Err(Unsupported(what.into()))
}

/// One wave's architectural state.
#[derive(Debug, Clone)]
pub struct Wave<B: Bv> {
    /// 32 or 64.
    pub lanes: u32,
    /// 128 scalar registers of 32 bits by operand code: 0-105 `s0`-`s105`,
    /// 106/107 `vcc`, 108-123 `ttmp`, 124 `m0`, 125 `null` (never written, reads 0),
    /// 126/127 `exec`.
    pub sgpr: Vec<B>,
    /// `vgpr[r][l]`: VGPR `r` of lane `l`, 32 bits.
    pub vgpr: Vec<Vec<B>>,
    /// 1 bit.
    pub scc: B,
    /// The 32-bit MODE register.
    pub mode: B,
    /// Byte address of the next instruction.
    pub pc: u64,
    /// Hardware registers other than MODE, as written by `s_setreg*`.
    pub hwreg: BTreeMap<u8, B>,
    /// Set by `s_endpgm`.
    pub done: bool,
}

/// What a step did to control flow.
#[derive(Debug, Clone)]
pub enum Flow<B: Bv> {
    /// Fall through; `pc` is the next instruction.
    Next,
    /// `pc` was set to a branch or jump target.
    Jump(u64),
    /// A conditional branch on a symbolic condition (1 bit): `pc` is left at
    /// `next`; the branch goes to `taken` where `cond` is 1.
    Branch { cond: B, taken: u64, next: u64 },
    /// `s_endpgm`.
    End,
}

impl<B: Bv> Wave<B> {
    /// A wave whose every register is `init(name, width)`: names are `s<code>`,
    /// `v<reg>_<lane>`, `scc` and `mode`. With [`S::var`] this is the symbolic
    /// start state of a transfer function.
    pub fn init(lanes: u32, nvgpr: usize, mut init: impl FnMut(&str, u32) -> B) -> Self {
        assert!(lanes == 32 || lanes == 64, "a wave has 32 or 64 lanes");
        let sgpr = (0..128u32)
            .map(|c| {
                if c == code::NULL as u32 {
                    B::zero(32)
                } else {
                    init(&format!("s{c}"), 32)
                }
            })
            .collect();
        let vgpr = (0..nvgpr)
            .map(|r| (0..lanes).map(|l| init(&format!("v{r}_{l}"), 32)).collect())
            .collect();
        Wave {
            lanes,
            sgpr,
            vgpr,
            scc: init("scc", 1),
            mode: init("mode", 32),
            pc: 0,
            hwreg: BTreeMap::new(),
            done: false,
        }
    }

    /// Scalar register `c` (32 bits); `null` reads 0.
    pub fn s(&self, c: u8) -> B {
        if c == code::NULL {
            B::zero(32)
        } else {
            self.sgpr[c as usize].clone()
        }
    }

    /// `n` consecutive scalar registers from `c`, the first lowest.
    pub fn s_n(&self, c: u8, n: u32) -> Result<B, Unsupported> {
        if c as u32 + n > 128 {
            return unsupported(format!("scalar register code {c} (+{n})"));
        }
        let mut v = self.s(c);
        for i in 1..n {
            v = self.s(c + i as u8).concat(&v);
        }
        Ok(v)
    }

    /// Writes `v` (a multiple of 32 bits) to scalar registers from `c`. Writes to
    /// `null` are dropped.
    pub fn set_s(&mut self, c: u8, v: &B) -> Result<(), Unsupported> {
        let n = v.width() / 32;
        assert_eq!(v.width() % 32, 0);
        if c as u32 + n > 128 {
            return unsupported(format!("scalar destination code {c} (+{n})"));
        }
        for i in 0..n {
            let r = c + i as u8;
            if r != code::NULL {
                self.sgpr[r as usize] = v.extract(32 * i + 31, 32 * i);
            }
        }
        Ok(())
    }

    /// A lane mask at `c` (`lanes` bits): one register in wave32, a pair in wave64.
    pub fn mask(&self, c: u8) -> B {
        self.s_n(c, self.lanes / 32)
            .expect("mask register in range")
    }

    pub fn set_mask(&mut self, c: u8, m: &B) -> Result<(), Unsupported> {
        assert_eq!(m.width(), self.lanes);
        self.set_s(c, m)
    }

    pub fn exec(&self) -> B {
        self.mask(code::EXEC)
    }

    /// Sets EXEC from a `lanes`-bit mask (in wave32 only `exec_lo`).
    pub fn set_exec(&mut self, m: &B) {
        self.set_mask(code::EXEC, m).unwrap()
    }

    pub fn vcc(&self) -> B {
        self.mask(code::VCC)
    }

    pub fn m0(&self) -> B {
        self.s(code::M0)
    }

    /// VGPR `r` of lane `l`.
    pub fn v(&self, r: usize, l: u32) -> Result<B, Unsupported> {
        match self.vgpr.get(r) {
            Some(regs) => Ok(regs[l as usize].clone()),
            None => unsupported(format!("v{r} past the wave's {} VGPRs", self.vgpr.len())),
        }
    }

    pub fn set_v(&mut self, r: usize, l: u32, x: B) -> Result<(), Unsupported> {
        assert_eq!(x.width(), 32);
        let n = self.vgpr.len();
        match self.vgpr.get_mut(r) {
            Some(regs) => {
                regs[l as usize] = x;
                Ok(())
            }
            None => unsupported(format!("v{r} past the wave's {n} VGPRs")),
        }
    }

    /// The hardware register `id` (32 bits; MODE is [`Wave::mode`], others start 0).
    pub fn hwreg(&self, id: u8) -> B {
        if id == HW_REG_MODE {
            self.mode.clone()
        } else {
            self.hwreg.get(&id).cloned().unwrap_or_else(|| B::zero(32))
        }
    }
}

impl Wave<C> {
    /// A concrete wave with every register 0 except EXEC (all lanes on) and MODE.
    pub fn new(lanes: u32, nvgpr: usize, mode: u32) -> Self {
        let mut w = Wave::init(lanes, nvgpr, |_, n| C::new(n, 0));
        w.mode = C::u32(mode);
        w.set_exec(&C::new(lanes, bv::mask(lanes)));
        w
    }

    pub fn vu(&self, r: usize, l: u32) -> u32 {
        self.vgpr[r][l as usize].v as u32
    }

    pub fn su(&self, c: u8) -> u32 {
        self.s(c).v as u32
    }

    pub fn exec_u(&self) -> u64 {
        self.exec().v as u64
    }
}

impl Wave<S> {
    /// A wave of fresh SMT variables named `<prefix><register>` (see [`Wave::init`]).
    pub fn symbolic(lanes: u32, nvgpr: usize, prefix: &str) -> Self {
        Wave::init(lanes, nvgpr, |n, w| S::var(&format!("{prefix}{n}"), w))
    }
}

/// A handler for instructions outside the ALU (memory, export...).
pub trait Ext<B: Bv> {
    /// `None`: not this handler's instruction.
    fn exec(
        &mut self,
        w: &mut Wave<B>,
        inst: &Instruction,
        f: &Fields,
    ) -> Option<Result<(), Unsupported>>;
    /// The interpolation data of attribute `index`, channel `chan`, for lane `l`:
    /// the dwords `[P0, P10, P20]` (P10 = P1 − P0, P20 = P2 − P0) the interpolation
    /// instructions read from LDS. `None`: no attribute data.
    fn attr(&mut self, w: &Wave<B>, index: u8, chan: u8, l: u32) -> Option<[B; 3]> {
        let _ = (w, index, chan, l);
        None
    }
}

/// No handler: every non-ALU instruction is unsupported.
pub struct NoExt;

impl<B: Bv> Ext<B> for NoExt {
    fn exec(
        &mut self,
        _: &mut Wave<B>,
        _: &Instruction,
        _: &Fields,
    ) -> Option<Result<(), Unsupported>> {
        None
    }
}

/// Applies one instruction at `w.pc` (the caller keeps `w.pc == inst.offset`'s
/// address). On return `w.pc` is the next instruction's address.
pub fn step<B: Reading>(w: &mut Wave<B>, inst: &Instruction) -> Result<Flow<B>, Unsupported> {
    step_ext(w, inst, &mut NoExt)
}

pub fn step_ext<B: Reading>(
    w: &mut Wave<B>,
    inst: &Instruction,
    ext: &mut dyn Ext<B>,
) -> Result<Flow<B>, Unsupported> {
    step_impl(w, inst, ext, None)
}

/// `imm`: the SOPP immediate when `inst` was decoded with a stand-in one.
fn step_impl<B: Reading>(
    w: &mut Wave<B>,
    inst: &Instruction,
    ext: &mut dyn Ext<B>,
    imm: Option<u16>,
) -> Result<Flow<B>, Unsupported> {
    let name = match inst.name() {
        Some(n) => n,
        None => {
            return unsupported(format!(
                "unknown opcode {:?} {:#x}",
                inst.encoding, inst.opcode
            ));
        }
    };
    let f = inst.fields(w.lanes == 64);
    let here = w.pc;
    let next = here + 4 * inst.words.len() as u64;
    w.pc = next;
    let r = match inst.encoding {
        Encoding::Sopp => {
            let f = match imm {
                Some(imm) => Fields::Sopp { imm },
                None => f,
            };
            return sopp(w, name, here, next, &f);
        }
        Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk => {
            return salu(w, inst, name, here, next, &f);
        }
        _ if name.starts_with("v_interp_") => crate::valu::interp(w, inst, name, &f, ext),
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p => {
            crate::valu::valu(w, inst, name, &f)
        }
        Encoding::Ds
            if matches!(
                name,
                "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32"
            ) =>
        {
            crate::valu::ds_lanes(w, name, &f)
        }
        _ => match ext.exec(w, inst, &f) {
            Some(r) => r,
            None => unsupported(name),
        },
    };
    r.map(|()| Flow::Next)
}

fn simm16(f: &Fields) -> u16 {
    match f {
        Fields::Sopp { imm } => *imm,
        Fields::Sop { imm: Some(i), .. } => *i,
        _ => 0,
    }
}

fn sopp<B: Reading>(
    w: &mut Wave<B>,
    name: &str,
    here: u64,
    next: u64,
    f: &Fields,
) -> Result<Flow<B>, Unsupported> {
    let target = next.wrapping_add(((simm16(f) as i16 as i64) * 4) as u64);
    let _ = here;
    let cond = match name {
        "s_endpgm" => {
            w.done = true;
            return Ok(Flow::End);
        }
        "s_branch" => {
            w.pc = target;
            return Ok(Flow::Jump(target));
        }
        "s_cbranch_scc0" => w.scc.not(),
        "s_cbranch_scc1" => w.scc.clone(),
        "s_cbranch_vccz" => w.vcc().is_zero(),
        "s_cbranch_vccnz" => w.vcc().any(),
        "s_cbranch_execz" => w.exec().is_zero(),
        "s_cbranch_execnz" => w.exec().any(),
        // Debugger branches: no debugger is attached, so they never branch.
        "s_cbranch_cdbgsys"
        | "s_cbranch_cdbguser"
        | "s_cbranch_cdbgsys_or_user"
        | "s_cbranch_cdbgsys_and_user" => {
            return Ok(Flow::Next);
        }
        "s_nop" | "s_clause" | "s_waitcnt" | "s_waitcnt_depctr" | "s_barrier" | "s_sendmsg"
        | "s_inst_prefetch" | "s_code_end" | "s_setprio" | "s_sleep" | "s_icache_inv"
        | "s_ttracedata" | "s_dcache_inv" => {
            return Ok(Flow::Next);
        }
        "s_round_mode" => {
            let k = w.mode.k(simm16(f) as u128 & 0xf);
            w.mode = w.mode.extract(31, 4).concat(&k.extract(3, 0));
            return Ok(Flow::Next);
        }
        "s_denorm_mode" => {
            let k = w.mode.k(simm16(f) as u128 & 0xf);
            w.mode = w
                .mode
                .extract(31, 8)
                .concat(&k.extract(3, 0))
                .concat(&w.mode.extract(3, 0));
            return Ok(Flow::Next);
        }
        _ => return unsupported(name),
    };
    match bv::truth(&cond) {
        Some(true) => {
            w.pc = target;
            Ok(Flow::Jump(target))
        }
        Some(false) => Ok(Flow::Next),
        None => Ok(Flow::Branch {
            cond,
            taken: target,
            next,
        }),
    }
}

/// Reads a scalar source operand at `width` bits (32 or 64). `signed` chooses how
/// a 32-bit literal widens to 64 bits (RDNA2 guide 6.2.1: signed sign-extends,
/// unsigned zero-extends; float operands take the literal as the high dword).
pub(crate) fn scalar_src<B: Reading>(
    w: &Wave<B>,
    op: &Operand,
    width: u32,
    kind: LitKind,
) -> Result<B, Unsupported> {
    Ok(match *op {
        Operand::Scalar { code: c, .. } => {
            if c > 127 {
                return unsupported(format!("scalar source code {c}"));
            }
            w.s_n(c, width.div_ceil(32))?.resize(width)
        }
        Operand::Const(c) => match c {
            251 => w.vcc().is_zero().zext(width),
            252 => w.exec().is_zero().zext(width),
            253 => w.scc.zext(width),
            _ => B::lit(
                width,
                inline_const(c, width, kind)
                    .ok_or_else(|| Unsupported(format!("operand code {c}")))?,
            ),
        },
        Operand::Literal(x) => B::lit(width, literal(x, width, kind)),
        _ => return unsupported(format!("operand {op:?} as a scalar source")),
    })
}

/// How a constant fills an operand wider or narrower than its encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LitKind {
    Float,
    Signed,
    Unsigned,
}

/// The inline constant of operand code `c` at `width` bits.
pub(crate) fn inline_const(c: u8, width: u32, kind: LitKind) -> Option<u128> {
    let m = bv::mask(width);
    let int = |x: i64| Some(x as i128 as u128 & m);
    match c {
        128..=192 => int(c as i64 - 128),
        193..=208 => int(-(c as i64 - 192)),
        240..=248 => {
            let i = (c - 240) as usize;
            const F16: [u16; 9] = [
                0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0xc400, 0x3118,
            ];
            const F32: [u32; 9] = [
                0x3f00_0000,
                0xbf00_0000,
                0x3f80_0000,
                0xbf80_0000,
                0x4000_0000,
                0xc000_0000,
                0x4080_0000,
                0xc080_0000,
                0x3e22_f983,
            ];
            const F64: [u64; 9] = [
                0x3fe0_0000_0000_0000,
                0xbfe0_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0xbff0_0000_0000_0000,
                0x4000_0000_0000_0000,
                0xc000_0000_0000_0000,
                0x4010_0000_0000_0000,
                0xc010_0000_0000_0000,
                0x3fc4_5f30_6dc9_c882,
            ];
            let _ = kind;
            Some(match width {
                16 => F16[i] as u128,
                64 => F64[i] as u128,
                _ => F32[i] as u128 & m,
            })
        }
        _ => None,
    }
}

/// A 32-bit literal at `width` bits.
pub(crate) fn literal(x: u32, width: u32, kind: LitKind) -> u128 {
    match width {
        64 => match kind {
            LitKind::Float => (x as u128) << 32,
            LitKind::Signed => x as i32 as i64 as u64 as u128,
            LitKind::Unsigned => x as u128,
        },
        _ => x as u128 & bv::mask(width),
    }
}

/// The literal kind of an operand by the opcode name's type suffix.
pub(crate) fn kind_of(ty: &str) -> LitKind {
    match ty.chars().next() {
        Some('f') => LitKind::Float,
        Some('i') => LitKind::Signed,
        _ => LitKind::Unsigned,
    }
}

fn dst_code(f: &Fields) -> Result<Option<u8>, Unsupported> {
    match f {
        Fields::Sop {
            dst: Some(Operand::Scalar { code: c, .. }),
            ..
        } => {
            if *c > 127 {
                unsupported(format!("scalar destination code {c}"))
            } else {
                Ok(Some(*c))
            }
        }
        Fields::Sop { dst: None, .. } => Ok(None),
        _ => unsupported("SALU destination"),
    }
}

fn sop_src(f: &Fields) -> &[Operand] {
    match f {
        Fields::Sop { src, .. } => src,
        _ => &[],
    }
}

fn salu<B: Reading>(
    w: &mut Wave<B>,
    inst: &Instruction,
    name: &str,
    here: u64,
    next: u64,
    f: &Fields,
) -> Result<Flow<B>, Unsupported> {
    let _ = inst;
    let src = sop_src(f);
    let d = dst_code(f)?;
    let wide = |s: &str| s.ends_with("_b64") || s.ends_with("_u64") || s.ends_with("_i64");
    let bits = if wide(name) { 64 } else { 32 };
    let kind = kind_of(name.rsplit('_').next().unwrap_or(""));
    match name {
        "s_getpc_b64" => {
            w.set_s(d.unwrap(), &B::lit(64, next as u128))?;
            return Ok(Flow::Next);
        }
        "s_setpc_b64" | "s_swappc_b64" => {
            let t = scalar_src(w, &src[0], 64, LitKind::Unsigned)?;
            let Some(t) = t.konst() else {
                return unsupported(format!("{name} to a symbolic address"));
            };
            if name == "s_swappc_b64" {
                w.set_s(d.unwrap(), &B::lit(64, next as u128))?;
            }
            let _ = here;
            w.pc = t as u64;
            return Ok(Flow::Jump(t as u64));
        }
        "s_setreg_imm32_b32" | "s_setreg_b32" => {
            let imm = simm16(f);
            let id = (imm & 0x3f) as u8;
            let off = (imm >> 6 & 0x1f) as u32;
            let size = (imm >> 11 & 0x1f) as u32 + 1;
            let val = scalar_src(w, &src[0], 32, LitKind::Unsigned)?;
            let m = bv::mask(size.min(32 - off)) << off;
            let old = w.hwreg(id);
            let new = old.andi(!m & 0xffff_ffff).or(&val.shli(off).andi(m));
            if id == HW_REG_MODE {
                w.mode = new;
            } else {
                w.hwreg.insert(id, new);
            }
            return Ok(Flow::Next);
        }
        "s_getreg_b32" => {
            let imm = simm16(f);
            let id = (imm & 0x3f) as u8;
            let off = (imm >> 6 & 0x1f) as u32;
            let size = (imm >> 11 & 0x1f) as u32 + 1;
            let v = w.hwreg(id).lshri(off).andi(bv::mask(size.min(32)));
            w.set_s(d.unwrap(), &v)?;
            return Ok(Flow::Next);
        }
        "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt" => {
            return Ok(Flow::Next);
        }
        "s_wqm_b32" | "s_wqm_b64" => {
            let s0 = scalar_src(w, &src[0], bits, LitKind::Unsigned)?;
            let mut r: Option<B> = None;
            for q in 0..bits / 4 {
                let any = s0.extract(4 * q + 3, 4 * q).any();
                let quad = B::ite(&any, &B::ones(4), &B::zero(4));
                r = Some(match r {
                    None => quad,
                    Some(lo) => quad.concat(&lo),
                });
            }
            let r = r.unwrap();
            w.scc = r.any();
            w.set_s(d.unwrap(), &r)?;
            return Ok(Flow::Next);
        }
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("s_movrel") {
        // SGPR[D (+M0)] = SGPR[S0 (+M0)] (guide 12.3). Indexing out of the SGPR range
        // is illegal (guide 3.6.1), so it is refused rather than given a meaning.
        let Some(m0) = w.m0().konst() else {
            return unsupported(format!("{name} with a symbolic M0"));
        };
        let m0 = m0 as usize;
        let Some(op0) = src.first() else {
            return unsupported(format!("{name}: no source"));
        };
        let d = d.unwrap() as usize;
        // s_movreld takes any scalar source; the others index S0's register.
        let s0 = match op0 {
            Operand::Scalar { code, .. } => *code as usize,
            _ if rest.starts_with("d_") => usize::MAX,
            _ => return unsupported(format!("{name}: a non-register relative source")),
        };
        let (n, so, dof) = match rest {
            "s_b32" => (1, m0, 0),
            "s_b64" => (2, m0, 0),
            "d_b32" => (1, 0, m0),
            "d_b64" => (2, 0, m0),
            "sd_2_b32" => (1, m0 & 0x3ff, m0 >> 16 & 0x3ff),
            _ => return unsupported(name),
        };
        // The ranges are SGPRs 0-105 with VCC, then the rest (guide 3.6.1). A 64-bit
        // index is rounded down to even, and a destination past its range is not
        // written (AnyPS5 ScalarRelativeIndexing, measured).
        let legal = |base: usize, at: usize| {
            if base < 108 {
                at + n <= 108
            } else {
                at + n <= 128
            }
        };
        let even = |x: usize| if n == 2 { x & !1 } else { x };
        let to = even(d + dof);
        let v = if s0 == usize::MAX {
            scalar_src(w, op0, 32 * n as u32, LitKind::Unsigned)?
        } else {
            let from = even(s0 + so);
            if !legal(s0, from) {
                return unsupported(format!("{name}: source index out of the SGPR range"));
            }
            w.s_n(from as u8, n as u32)?
        };
        if !legal(d, to) {
            return Ok(Flow::Next);
        }
        w.set_s(to as u8, &v)?;
        return Ok(Flow::Next);
    }
    if let Some(op) = name
        .strip_suffix("_saveexec_b32")
        .or(name.strip_suffix("_saveexec_b64"))
    {
        let s0 = scalar_src(w, &src[0], bits, LitKind::Unsigned)?;
        let exec = w.s_n(code::EXEC, bits / 32)?;
        let r = match op {
            "s_and" => s0.and(&exec),
            "s_or" => s0.or(&exec),
            "s_xor" => s0.xor(&exec),
            "s_andn1" => s0.not().and(&exec),
            "s_andn2" => s0.and(&exec.not()),
            "s_orn1" => s0.not().or(&exec),
            "s_orn2" => s0.or(&exec.not()),
            "s_nand" => s0.and(&exec).not(),
            "s_nor" => s0.or(&exec).not(),
            "s_xnor" => s0.xor(&exec).not(),
            _ => return unsupported(name),
        };
        w.set_s(d.unwrap(), &exec)?;
        w.set_s(code::EXEC, &r)?;
        w.scc = r.any();
        return Ok(Flow::Next);
    }
    if let Some(op) = name
        .strip_suffix("_wrexec_b32")
        .or(name.strip_suffix("_wrexec_b64"))
    {
        let s0 = scalar_src(w, &src[0], bits, LitKind::Unsigned)?;
        let exec = w.s_n(code::EXEC, bits / 32)?;
        let r = match op {
            "s_andn1" => s0.not().and(&exec),
            "s_andn2" => s0.and(&exec.not()),
            _ => return unsupported(name),
        };
        w.set_s(code::EXEC, &r)?;
        w.set_s(d.unwrap(), &r)?;
        w.scc = r.any();
        return Ok(Flow::Next);
    }
    let Some(op) = find_op(name) else {
        return unsupported(name);
    };
    // Sources by the op's declared types: register-and-immediate forms first.
    let imm = simm16(f);
    let mut vals: Vec<B> = Vec::with_capacity(op.src.len());
    let read = |w: &Wave<B>, o: &Operand, t: ops::Ty| scalar_src(w, o, t.width(), kind);
    let dst_old =
        |w: &Wave<B>, t: ops::Ty| -> Result<B, Unsupported> { w.s_n(d.unwrap(), t.width() / 32) };
    let mut it = src.iter();
    for (i, &t) in op.src.iter().enumerate() {
        let v = match t {
            ops::Ty::Bit => w.scc.clone(),
            ops::Ty::B16 => B::lit(16, imm as u128),
            _ => match name {
                "s_addk_i32" | "s_mulk_i32" if i == 0 => dst_old(w, t)?,
                n if (n.starts_with("s_bitset0") || n.starts_with("s_bitset1")) && i == 1 => {
                    dst_old(w, t)?
                }
                _ => match it.next() {
                    Some(o) => read(w, o, t)?,
                    None => return unsupported(format!("{name}: missing source {i}")),
                },
            },
        };
        vals.push(v);
    }
    let out = (B::lane_fn(op))(&LaneIn {
        mode: w.mode.clone(),
        src: vals,
    });
    if let (Some(d), Some(v)) = (d, out.d) {
        let v = if v.width() < 32 { v.zext(32) } else { v };
        w.set_s(d, &v)?;
    }
    if let Some(c) = out.sd {
        w.scc = c;
    }
    Ok(Flow::Next)
}

/// The two readings, for picking an [`ops::Op`]'s instantiation.
pub trait Reading: Bv + 'static {
    fn lane_fn(op: &ops::Op) -> ops::LaneFn<Self>;
}

impl Reading for C {
    fn lane_fn(op: &ops::Op) -> ops::LaneFn<C> {
        op.c
    }
}

impl Reading for S {
    fn lane_fn(op: &ops::Op) -> ops::LaneFn<S> {
        op.s
    }
}

/// The registered lane op `name` ([`ops::all`], built once).
pub fn find_op(name: &str) -> Option<&'static ops::Op> {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    static T: OnceLock<HashMap<&'static str, ops::Op>> = OnceLock::new();
    T.get_or_init(|| {
        let mut t: HashMap<&'static str, ops::Op> =
            ops::all().into_iter().map(|o| (o.name, o)).collect();
        // v_cmpx_<p>_<t> is v_cmp_<p>_<t> per lane; valu writes EXEC.
        let x: Vec<ops::Op> = t
            .values()
            .filter_map(|o| {
                o.name
                    .strip_prefix("v_cmp_")
                    .filter(|r| !r.starts_with("class"))
                    .map(|r| (o, r))
            })
            .map(|(o, r)| ops::Op {
                name: Box::leak(format!("v_cmpx_{r}").into_boxed_str()),
                ..o.clone()
            })
            .collect();
        for o in x {
            t.entry(o.name).or_insert(o);
        }
        t
    })
    .get(name)
}

/// Error of [`run`].
#[derive(Debug, Clone)]
pub enum RunError {
    Unsupported {
        pc: u64,
        why: Unsupported,
    },
    Decode {
        pc: u64,
        why: String,
    },
    /// `max_steps` reached before `s_endpgm`.
    Steps,
}

/// The concrete reference interpreter: runs `code` (loaded at byte address
/// `base`) from `w.pc` until `s_endpgm`, at most `max_steps` instructions.
pub fn run(w: &mut Wave<C>, code: &[u8], base: u64, max_steps: usize) -> Result<usize, RunError> {
    run_ext(w, code, base, max_steps, &mut NoExt)
}

pub fn run_ext(
    w: &mut Wave<C>,
    code: &[u8],
    base: u64,
    max_steps: usize,
    ext: &mut dyn Ext<C>,
) -> Result<usize, RunError> {
    let mut cache: BTreeMap<u64, Instruction> = BTreeMap::new();
    let mut imm_of: BTreeMap<u64, u16> = BTreeMap::new();
    for n in 0..max_steps {
        let pc = w.pc;
        let inst = match cache.get(&pc) {
            Some(i) => i.clone(),
            None => {
                let off = pc.wrapping_sub(base);
                if off >= code.len() as u64 || !off.is_multiple_of(4) {
                    return Err(RunError::Decode {
                        pc,
                        why: "pc outside the code".into(),
                    });
                }
                match gfx10::decode(&code[off as usize..]) {
                    Ok(list) => {
                        for mut i in list {
                            let at = pc + i.offset as u64;
                            i.offset += off as usize;
                            cache.entry(at).or_insert(i);
                        }
                    }
                    // larp's decoder follows control flow and refuses a branch that
                    // leaves the slice (a target only a run-time path reaches from
                    // here): decode this one instruction, a SOPP branch with its
                    // offset zeroed and the real one kept aside.
                    Err(e) => {
                        let bad = || RunError::Decode {
                            pc,
                            why: e.to_string(),
                        };
                        let mut words: Vec<u32> = code[off as usize..]
                            .chunks_exact(4)
                            .take(6)
                            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                            .collect();
                        let w0 = *words.first().ok_or_else(bad)?;
                        if w0 >> 23 == 0x17F {
                            imm_of.insert(pc, w0 as u16);
                            words = vec![w0 & 0xffff_0000];
                        }
                        // The shortest prefix that decodes to one whole instruction,
                        // so no following branch is walked.
                        let i = (1..=words.len()).find_map(|n| {
                            let mut b = words[..n].to_vec();
                            b.push(0xBF81_0000);
                            let bytes: Vec<u8> = b.iter().flat_map(|x| x.to_le_bytes()).collect();
                            gfx10::decode(&bytes)
                                .ok()?
                                .into_iter()
                                .find(|i| i.offset == 0 && i.words.len() == n)
                        });
                        let i = i.ok_or_else(bad)?;
                        cache.insert(
                            pc,
                            Instruction {
                                offset: off as usize,
                                ..i
                            },
                        );
                    }
                }
                match cache.get(&pc) {
                    Some(i) => i.clone(),
                    None => {
                        return Err(RunError::Decode {
                            pc,
                            why: "no instruction".into(),
                        });
                    }
                }
            }
        };
        match step_impl(w, &inst, ext, imm_of.get(&pc).copied()) {
            Ok(Flow::End) => return Ok(n + 1),
            Ok(_) => {}
            Err(why) => return Err(RunError::Unsupported { pc, why }),
        }
    }
    Err(RunError::Steps)
}

/// Wave64 → two wave32 halves (T5's lane map): console lane `l` is lane `l % 32`
/// of half `l / 32`. VGPRs split by lane; EXEC and VCC by dword (half `h` gets the
/// `lo` registers from dword `h`, `hi` set to 0); every other SGPR, SCC, MODE, the
/// pc and hwregs are copied to both.
pub fn split_halves<B: Reading>(w: &Wave<B>) -> (Wave<B>, Wave<B>) {
    assert_eq!(w.lanes, 64);
    let half = |h: u32| {
        let mut x = w.clone();
        x.lanes = 32;
        x.vgpr = w
            .vgpr
            .iter()
            .map(|r| r[(32 * h) as usize..(32 * h + 32) as usize].to_vec())
            .collect();
        for m in [code::EXEC, code::VCC] {
            x.sgpr[m as usize] = w.sgpr[(m as u32 + h) as usize].clone();
            x.sgpr[m as usize + 1] = B::zero(32);
        }
        x
    };
    (half(0), half(1))
}

/// The inverse of [`split_halves`]: VGPR lanes and the EXEC/VCC dwords from each
/// half; every other register from half 0 (callers check the halves agree on
/// them where that matters).
pub fn join_halves<B: Reading>(h0: &Wave<B>, h1: &Wave<B>) -> Wave<B> {
    assert!(h0.lanes == 32 && h1.lanes == 32);
    let mut x = h0.clone();
    x.lanes = 64;
    x.vgpr = h0
        .vgpr
        .iter()
        .zip(&h1.vgpr)
        .map(|(a, b)| a.iter().chain(b).cloned().collect())
        .collect();
    for m in [code::EXEC, code::VCC] {
        x.sgpr[m as usize] = h0.sgpr[m as usize].clone();
        x.sgpr[m as usize + 1] = h1.sgpr[m as usize].clone();
    }
    x
}
