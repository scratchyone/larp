//! The vector ALU around the per-lane ops: operand fetch, the encoding modifiers
//! (VOP3 neg/abs/clamp/omod/opsel, VOP3P halves, SDWA, DPP16, DPP8), exec-masked
//! and lane-mask writes, and the instructions whose meaning is the whole wave
//! (lane reads and writes, permutes, swizzles, relative moves, `v_mbcnt`).
//!
//! Sources, in order: RDNA2 ISA guide (30 Nov 2020) §6.2, §6.8-6.10, §12.8, §12.13.1,
//! §13.3; measurements on RDNA2 recorded by AnyPS5 (`docs/dev/debt`, GPL-2; used as
//! facts, no code): DPP on reversed integer VOP2 permutes vsrc1, integer neg/abs
//! act on the sign bit, permlane without FI reads an inactive lane as invalid
//! (old value, or 0 with bound_ctrl), ds_swizzle FFT/rotate/bitmask/quad rules
//! and inactive lanes, the output modifier rule (IEEE off and output denormals
//! flushed; f32 transcendentals in every denormal mode), clamp after omod with
//! DX10_CLAMP sending NaN to +0. Secondary: LLVM (16-bit results preserve the
//! other half of the VGPR on GFX10, `zeroesHigh16BitsOfDest`).

use larp_shader::gfx10::{Dpp, Encoding, Fields, Instruction, Operand, Sdwa, Valu};

use crate::bv::{self, Bv};
use crate::fp::{self, Fmt, Policy};
use crate::mode;
use crate::ops::{LaneIn, Ty};
use crate::wave::{
    self, LitKind, Reading, Unsupported, Wave, find_op, inline_const, kind_of, unsupported,
};

/// What a DPP16 source lane that EXEC masks off reads when FI is 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DppInactive {
    /// Zero: what the ISA guide's text says (§13.3.9 "FI: 0 = read zero for any
    /// inactive lanes"), and LLVM's `fi:0` "fetch zero".
    Zero,
    /// Like an out-of-range lane: 0 with bound_ctrl, else the lane is not written.
    Invalid,
}

/// The DPP16 rule in force: [`DppInactive::Invalid`], against the guide's text,
/// because RDNA2 hardware does that: AnyPS5's `Dpp16InactiveSource` and
/// `Dpp16RowShareXmask` vectors (gfx1036, wave32 and wave64) keep the old value
/// where bound_ctrl is 0 and the source lane is masked off. DPP8 (no bound_ctrl)
/// reads 0 there, as its vectors show.
pub const DPP16_INACTIVE: DppInactive = DppInactive::Invalid;

fn fmt_of(t: Ty) -> Option<Fmt> {
    match t {
        Ty::F16 => Some(fp::F16),
        Ty::F32 => Some(fp::F32),
        Ty::F64 => Some(fp::F64),
        _ => None,
    }
}

/// Integer VOP2 opcodes whose hardware first operand is vsrc1: DPP permutes vsrc1.
fn dpp_on_src1(name: &str) -> bool {
    matches!(
        name,
        "v_subrev_nc_u32"
            | "v_subrev_co_ci_u32"
            | "v_lshlrev_b32"
            | "v_lshrrev_b32"
            | "v_ashrrev_i32"
    )
}

/// f32 ops whose output modifier applies in every f32 denormal mode (IEEE off).
fn omod_any_denorm(name: &str) -> bool {
    matches!(
        name,
        "v_rcp_f32"
            | "v_rcp_iflag_f32"
            | "v_rsq_f32"
            | "v_sqrt_f32"
            | "v_log_f32"
            | "v_exp_f32"
            | "v_cos_f32"
            | "v_cubeid_f32"
            | "v_cubesc_f32"
            | "v_cubetc_f32"
            | "v_cubema_f32"
            | "v_mad_f32"
            | "v_mac_f32"
    )
}

/// Selects `vals[idx]`; a symbolic index muxes over every candidate (`vals`
/// covers every value the index can take).
pub fn mux<B: Bv>(idx: &B, vals: &[B]) -> B {
    if let Some(i) = idx.konst() {
        return vals[i as usize].clone();
    }
    let mut r = vals[0].clone();
    for (i, v) in vals.iter().enumerate().skip(1) {
        r = B::ite(&idx.eqi(i as u128), v, &r);
    }
    r
}

fn sgn_bit<B: Bv>(x: &B) -> u128 {
    1u128 << (x.width() - 1)
}

/// The source lane DPP16 `ctrl` reads for lane `l` (`None`: out of range).
pub fn dpp16_lane(ctrl: u16, l: u32) -> Result<Option<u32>, Unsupported> {
    let (row, i) = (l & !15, l & 15);
    let n = (ctrl & 15) as u32;
    Ok(match ctrl {
        0x000..=0x0ff => Some((l & !3) + (ctrl as u32 >> (2 * (l & 3)) & 3)),
        0x101..=0x10f => (i + n < 16).then_some(l + n),
        0x111..=0x11f => (i >= n).then(|| l - n),
        0x121..=0x12f => Some(row + (i + 16 - n) % 16),
        0x140 => Some(row + 15 - i),
        0x141 => Some((l & !7) + 7 - (l & 7)),
        0x150..=0x15f => Some(row + n),
        0x160..=0x16f => Some(row + (i ^ n)),
        _ => return unsupported(format!("DPP16 control {ctrl:#x}")),
    })
}

/// One lane's view of a DPP'd source: which lane it reads, whether that read is
/// valid (1 bit), and whether the lane may write.
struct DppLane<B: Bv> {
    from: Option<u32>,
    /// 1: read the source lane's value; 0: read 0.
    valid: B,
    /// 1: the lane writes (before EXEC).
    write: B,
}

fn dpp_lanes<B: Bv>(d: &Dpp, exec: &B, lanes: u32) -> Result<Vec<DppLane<B>>, Unsupported> {
    let mut v = Vec::with_capacity(lanes as usize);
    for l in 0..lanes {
        v.push(match *d {
            Dpp::Lanes { sel, fi } => {
                let from = (l & !7) + (sel >> (3 * (l & 7)) & 7);
                let valid = if fi { B::t() } else { exec.bit(from) };
                DppLane {
                    from: Some(from),
                    valid,
                    write: B::t(),
                }
            }
            Dpp::Row {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                fi,
            } => {
                let from = dpp16_lane(ctrl, l)?;
                let masked = row_mask >> (l / 16) & 1 == 0 || bank_mask >> ((l >> 2) & 3) & 1 == 0;
                match from {
                    None => DppLane {
                        from: None,
                        valid: B::f(),
                        write: if masked || !bound_ctrl {
                            B::f()
                        } else {
                            B::t()
                        },
                    },
                    Some(s) => {
                        let active = if fi { B::t() } else { exec.bit(s) };
                        let write = match (masked, DPP16_INACTIVE, bound_ctrl) {
                            (true, _, _) => B::f(),
                            (false, DppInactive::Invalid, false) => active.clone(),
                            _ => B::t(),
                        };
                        DppLane {
                            from: Some(s),
                            valid: active,
                            write,
                        }
                    }
                }
            }
        });
    }
    Ok(v)
}

/// Static facts of one VALU instruction.
struct Inst<'a> {
    name: &'a str,
    v: &'a Valu,
    vop3: bool,
    vop3p: bool,
}

impl Inst<'_> {
    fn kind(&self, i: usize) -> LitKind {
        // v_<op>_<dst>_<src> or v_<op>_<type>: the last type token names the sources.
        let _ = i;
        kind_of(self.name.rsplit('_').next().unwrap_or(""))
    }
}

/// Raw bits of `o` for lane `l` at the fetch width of `t` (32 for 16-bit and
/// packed types; their half is chosen later), VGPRs offset by `roff`.
fn raw<B: Reading>(
    w: &Wave<B>,
    it: &Inst,
    o: &Operand,
    t: Ty,
    l: u32,
    roff: usize,
) -> Result<B, Unsupported> {
    let fw = match t {
        Ty::F64 | Ty::B64 => 64,
        _ => 32,
    };
    Ok(match *o {
        Operand::Vector { reg, dwords } => {
            let r = reg as usize + roff;
            let mut x = w.v(r, l)?;
            for k in 1..(dwords as usize).max(fw as usize / 32) {
                x = w.v(r + k, l)?.concat(&x);
            }
            x.resize(fw)
        }
        Operand::Const(c @ 240..=248) if matches!(t, Ty::F16 | Ty::B16 | Ty::Pk16) => {
            B::lit(fw, inline_const(c, 16, LitKind::Float).unwrap())
        }
        Operand::Literal(x) if matches!(t, Ty::F16 | Ty::B16) => B::lit(fw, x as u128 & 0xffff),
        _ => {
            let k = if t == Ty::F64 {
                LitKind::Float
            } else {
                it.kind(0)
            };
            wave::scalar_src(w, o, fw, k)?
        }
    })
}

fn sdwa_sel<B: Bv>(x: &B, sel: u8, sext: bool) -> Result<B, Unsupported> {
    let f = match sel {
        0..=3 => x.extract(8 * sel as u32 + 7, 8 * sel as u32),
        4 => x.extract(15, 0),
        5 => x.extract(31, 16),
        6 => return Ok(x.clone()),
        _ => return unsupported(format!("SDWA select {sel}")),
    };
    Ok(if sext { f.sext(32) } else { f.zext(32) })
}

fn half<B: Bv>(x: &B, hi: bool) -> B {
    if hi {
        x.extract(31, 16)
    } else {
        x.extract(15, 0)
    }
}

/// The value op source `i` of type `t` reads in lane `l`, after every input modifier.
#[allow(clippy::too_many_arguments)]
fn source<B: Reading>(
    w: &Wave<B>,
    it: &Inst,
    o: &Operand,
    i: usize,
    t: Ty,
    l: u32,
    float_mods: bool,
    dpp: Option<&DppLane<B>>,
) -> Result<B, Unsupported> {
    let v = it.v;
    if t == Ty::Bit {
        return Ok(match *o {
            Operand::Scalar { code: c, .. } => w.mask(c).bit(l),
            _ => wave::scalar_src(w, o, w.lanes, LitKind::Signed)?.bit(l),
        });
    }
    let x = match dpp {
        Some(d) => match d.from {
            Some(s) => {
                let x = raw(w, it, o, t, s, 0)?;
                B::ite(&d.valid, &x, &x.zero_like())
            }
            None => raw(w, it, o, t, l, 0)?.zero_like(),
        },
        None => raw(w, it, o, t, l, 0)?,
    };
    let x = match &v.sdwa {
        Some(s) if i < 2 && x.width() == 32 => sdwa_sel(&x, s.src_sel[i], s.sext >> i & 1 == 1)?,
        _ => x,
    };
    let (neg, abs) = (v.neg >> i & 1 == 1, v.abs >> i & 1 == 1);
    if it.vop3p {
        let lo = half(&x, v.opsel >> i & 1 == 1);
        let hi = half(&x, v.opsel_hi >> i & 1 == 1);
        let (lo, hi) = if t == Ty::Pk16 && float_mods {
            let nh = v.neg_hi >> i & 1 == 1;
            (
                if neg { fp::neg(fp::F16, &lo) } else { lo },
                if nh { fp::neg(fp::F16, &hi) } else { hi },
            )
        } else if neg || v.neg_hi >> i & 1 == 1 {
            return unsupported(format!("{}: VOP3P neg on a non-float source", it.name));
        } else {
            (lo, hi)
        };
        let x = hi.concat(&lo);
        return Ok(if t.width() == 16 { x.extract(15, 0) } else { x });
    }
    let x = if t.width() == 16 {
        half(&x, it.vop3 && v.opsel >> i & 1 == 1)
    } else {
        x
    };
    // abs then neg: neg(abs(x)) = -|x|. Float or not, they act on the sign bit
    // only (no quieting or flushing): measured for integer DPP/SDWA sources.
    let sb = sgn_bit(&x);
    let _ = float_mods;
    let x = if abs {
        x.andi(!sb & bv::mask(x.width()))
    } else {
        x
    };
    let x = if neg { x.xor(&x.k(sb)) } else { x };
    Ok(x)
}

/// Output modifier then clamp on a float result of format `f`.
fn out_mods<B: Bv>(mode: &B, name: &str, f: Fmt, x: B, omod: u8, clamp: bool) -> B {
    let c = mode::ctl(mode, f, Policy::RDNA2);
    let mut x = x;
    if omod != 0 {
        let k: u128 = match (f.w(), omod) {
            (16, 1) => 0x4000,
            (16, 2) => 0x4400,
            (16, _) => 0x3800,
            (32, 1) => 0x4000_0000,
            (32, 2) => 0x4080_0000,
            (32, _) => 0x3f00_0000,
            (_, 1) => 0x4000_0000_0000_0000,
            (_, 2) => 0x4010_0000_0000_0000,
            (_, _) => 0x3fe0_0000_0000_0000,
        };
        let mut cc = c.clone();
        cc.den_in = B::t();
        cc.den_out = B::f();
        let y = fp::mul(f, &x, &B::lit(f.w(), k), &cc);
        // A zero result scales to +0; a result the scaling makes denormal flushes
        // to a zero of its sign (AnyPS5 F32OutputModifier, gfx1036).
        let y = B::ite(&fp::is_zero(f, &x), &B::zero(f.w()), &y);
        let on = if f == fp::F32 && omod_any_denorm(name) {
            c.ieee.not()
        } else {
            c.ieee.not().band(&c.den_out.not())
        };
        x = B::ite(&on, &y, &x);
    }
    if clamp {
        let one: u128 = match f.w() {
            16 => 0x3c00,
            32 => 0x3f80_0000,
            _ => 0x3ff0_0000_0000_0000,
        };
        let neg = fp::sign(f, &x);
        let big = x.ugt(&B::lit(f.w(), one)).band(&neg.not());
        let y = B::ite(
            &neg,
            &B::zero(f.w()),
            &B::ite(&big, &B::lit(f.w(), one), &x),
        );
        let nan = fp::is_nan(f, &x);
        let y = B::ite(&nan, &B::ite(&c.dx10_clamp, &B::zero(f.w()), &x), &y);
        x = y;
    }
    x
}

fn valu_fields(f: &Fields) -> Result<&Valu, Unsupported> {
    match f {
        Fields::Valu(v) => Ok(v),
        _ => unsupported("VALU fields"),
    }
}

fn vreg(o: &Option<Operand>) -> Result<(usize, u32), Unsupported> {
    match o {
        Some(Operand::Vector { reg, dwords }) => Ok((*reg as usize, *dwords as u32)),
        _ => unsupported(format!("vector destination {o:?}")),
    }
}

fn sreg(o: &Option<Operand>) -> Result<u8, Unsupported> {
    match o {
        Some(Operand::Scalar { code: c, .. }) if *c <= 127 => Ok(*c),
        _ => unsupported(format!("scalar destination {o:?}")),
    }
}

/// A lane mask from per-lane bits (lane 0 lowest).
pub fn mask_of<B: Bv>(bits: &[B]) -> B {
    let mut m = bits[0].clone();
    for b in &bits[1..] {
        m = b.concat(&m);
    }
    m
}

/// Writes `new[l]` (32-bit dwords, lowest first) to VGPRs from `r` in every lane
/// where `en[l]`.
fn write_lanes<B: Reading>(
    w: &mut Wave<B>,
    r: usize,
    new: &[Vec<B>],
    en: &[B],
) -> Result<(), Unsupported> {
    for (l, dw) in new.iter().enumerate() {
        for (k, x) in dw.iter().enumerate() {
            let old = w.v(r + k, l as u32)?;
            let y = if bv::truth(&en[l]) == Some(true) {
                x.clone()
            } else {
                B::ite(&en[l], x, &old)
            };
            w.set_v(r + k, l as u32, y)?;
        }
    }
    Ok(())
}

fn dwords<B: Bv>(x: &B) -> Vec<B> {
    (0..x.width().div_ceil(32))
        .map(|k| x.extract(32 * k + 31, 32 * k))
        .collect()
}

pub(crate) fn valu<B: Reading>(
    w: &mut Wave<B>,
    inst: &Instruction,
    name: &str,
    f: &Fields,
) -> Result<(), Unsupported> {
    if matches!(name, "v_nop" | "v_pipeflush" | "v_clrexcp") {
        return Ok(());
    }
    let v = valu_fields(f)?;
    let it = Inst {
        name,
        v,
        vop3: inst.encoding == Encoding::Vop3,
        vop3p: inst.encoding == Encoding::Vop3p,
    };
    let lanes = w.lanes;
    let exec = w.exec();
    match name {
        "v_readlane_b32" | "v_readfirstlane_b32" => {
            let src = &v.src[0];
            let vals: Vec<B> = (0..lanes)
                .map(|l| raw(w, &it, src, Ty::B32, l, 0))
                .collect::<Result<_, _>>()?;
            let lane = if name == "v_readlane_b32" {
                wave::scalar_src(w, &v.src[1], 32, LitKind::Unsigned)?.andi(lanes as u128 - 1)
            } else {
                let z = exec.ctz();
                B::ite(&exec.is_zero(), &exec.zero_like(), &z).resize(32)
            };
            let d = sreg(&v.dst)?;
            w.set_s(d, &mux(&lane.resize(7), &vals))?;
            return Ok(());
        }
        "v_writelane_b32" => {
            let s0 = wave::scalar_src(w, &v.src[0], 32, LitKind::Unsigned)?;
            let lane =
                wave::scalar_src(w, &v.src[1], 32, LitKind::Unsigned)?.andi(lanes as u128 - 1);
            let (r, _) = vreg(&v.dst)?;
            for l in 0..lanes {
                let old = w.v(r, l)?;
                w.set_v(r, l, B::ite(&lane.eqi(l as u128), &s0, &old))?;
            }
            return Ok(());
        }
        "v_permlane16_b32" | "v_permlanex16_b32" => {
            if v.neg != 0 || v.abs != 0 || v.omod != 0 || v.clamp {
                return unsupported(format!("{name} with modifiers"));
            }
            let fi = v.opsel & 1 == 1;
            let bc = v.opsel & 2 == 2;
            let sel = wave::scalar_src(w, &v.src[2], 32, LitKind::Unsigned)?
                .concat(&wave::scalar_src(w, &v.src[1], 32, LitKind::Unsigned)?);
            let vals: Vec<B> = (0..lanes)
                .map(|l| raw(w, &it, &v.src[0], Ty::B32, l, 0))
                .collect::<Result<_, _>>()?;
            let (r, _) = vreg(&v.dst)?;
            let mut new = Vec::new();
            for l in 0..lanes {
                let i = l & 15;
                let row = if name == "v_permlanex16_b32" {
                    (l / 16) ^ 1
                } else {
                    l / 16
                };
                let s = sel.extract(4 * i + 3, 4 * i);
                let cand: Vec<B> = (0..16)
                    .map(|k| vals[(row * 16 + k) as usize].clone())
                    .collect();
                let act: Vec<B> = (0..16).map(|k| exec.bit(row * 16 + k)).collect();
                let x = mux(&s, &cand);
                let valid = if fi { B::t() } else { mux(&s, &act) };
                let old = w.v(r, l)?;
                let inval = if bc { B::zero(32) } else { old };
                new.push(vec![B::ite(&valid, &x, &inval)]);
            }
            let en: Vec<B> = (0..lanes).map(|l| exec.bit(l)).collect();
            return write_lanes(w, r, &new, &en);
        }
        "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
            let (r, _) = vreg(&v.dst)?;
            let mut new = Vec::new();
            for l in 0..lanes {
                let s0 = source(w, &it, &v.src[0], 0, Ty::B32, l, false, None)?;
                let s1 = source(w, &it, &v.src[1], 1, Ty::B32, l, false, None)?;
                let tm: u64 = (1u64 << l) - 1;
                let m = if name.ends_with("lo_u32_b32") {
                    tm as u32
                } else {
                    (tm >> 32) as u32
                };
                new.push(vec![s1.add(&s0.andi(m as u128).popcount())]);
            }
            let en: Vec<B> = (0..lanes).map(|l| exec.bit(l)).collect();
            return write_lanes(w, r, &new, &en);
        }
        "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32"
        | "v_swaprel_b32" => {
            return movrel(w, &it, name);
        }
        "v_swap_b32" => {
            let (r, _) = vreg(&v.dst)?;
            let (s, _) = vreg(&v.src.first().cloned())?;
            for l in 0..lanes {
                let (a, b) = (w.v(r, l)?, w.v(s, l)?);
                let e = exec.bit(l);
                w.set_v(r, l, B::ite(&e, &b, &a))?;
                w.set_v(s, l, B::ite(&e, &a, &b))?;
            }
            return Ok(());
        }
        _ => {}
    }
    generic(w, &it, &exec)
}

fn movrel<B: Reading>(w: &mut Wave<B>, it: &Inst, name: &str) -> Result<(), Unsupported> {
    let v = it.v;
    let lanes = w.lanes;
    let exec = w.exec();
    let m0 = w.m0();
    let Some(m0) = m0.konst() else {
        return unsupported(format!("{name} with a symbolic M0"));
    };
    let (soff, doff) = match name {
        "v_movrels_b32" => (m0 as usize, 0),
        "v_movreld_b32" => (0, m0 as usize),
        "v_movrelsd_b32" => (m0 as usize, m0 as usize),
        _ => ((m0 & 0xff) as usize, (m0 >> 16 & 0x3ff) as usize),
    };
    let (dr, _) = vreg(&v.dst)?;
    let dpp = match &v.dpp {
        Some(d) => Some(dpp_lanes::<B>(d, &exec, lanes)?),
        None => None,
    };
    // Guide §3.6.1: a source VGPR past the wave's allocation reads VGPR0; a
    // destination past it nullifies the instruction (both of swaprel's, either).
    let nv = w.vgpr.len();
    if name == "v_swaprel_b32" {
        let (sr, _) = vreg(&v.src.first().cloned())?;
        if dr + doff >= nv || sr + soff >= nv {
            return Ok(());
        }
        for l in 0..lanes {
            let (a, b) = (w.v(dr + doff, l)?, w.v(sr + soff, l)?);
            let e = exec.bit(l);
            w.set_v(dr + doff, l, B::ite(&e, &b, &a))?;
            w.set_v(sr + soff, l, B::ite(&e, &a, &b))?;
        }
        return Ok(());
    }
    if dr + doff >= nv {
        return Ok(());
    }
    let src = &v.src[0];
    let mut new = Vec::new();
    let mut en = Vec::new();
    for l in 0..lanes {
        let d = dpp.as_ref().map(|d| &d[l as usize]);
        let from = d.map_or(Some(l), |d| d.from);
        let x = match (from, src) {
            (Some(s), Operand::Vector { reg, .. }) if *reg as usize + soff >= nv => w.v(0, s)?,
            (Some(s), Operand::Vector { .. }) => raw(w, it, src, Ty::B32, s, soff)?,
            (Some(s), _) => raw(w, it, src, Ty::B32, s, 0)?,
            (None, _) => B::zero(32),
        };
        let x = match d {
            Some(d) => B::ite(&d.valid, &x, &B::zero(32)),
            None => x,
        };
        let sb = 1u128 << 31;
        let x = if v.abs & 1 == 1 {
            x.andi(!sb & 0xffff_ffff)
        } else {
            x
        };
        let x = if v.neg & 1 == 1 { x.xor(&x.k(sb)) } else { x };
        new.push(vec![x]);
        en.push(match d {
            Some(d) => exec.bit(l).band(&d.write),
            None => exec.bit(l),
        });
    }
    write_lanes(w, dr + doff, &new, &en)
}

fn generic<B: Reading>(w: &mut Wave<B>, it: &Inst, exec: &B) -> Result<(), Unsupported> {
    let (name, v) = (it.name, it.v);
    let lanes = w.lanes;
    let Some(op) = find_op(name) else {
        return unsupported(name);
    };
    if name.starts_with("v_fma_mix") {
        return fma_mix(w, it, op, exec);
    }
    let mut srcs: Vec<Operand> = v.src.clone();
    // v_mac/v_fmac read their destination as the addend.
    if srcs.len() + 1 == op.src.len() && name.contains("mac_") {
        srcs.push(
            v.dst
                .ok_or_else(|| Unsupported(format!("{name} without a destination")))?,
        );
    }
    if srcs.len() != op.src.len() {
        return unsupported(format!(
            "{name}: {} operands for {} sources",
            srcs.len(),
            op.src.len()
        ));
    }
    let align = it.vop3 && matches!(name, "v_alignbit_b32" | "v_alignbyte_b32");
    let dpp_src = if v.dpp.is_some() && dpp_on_src1(name) {
        1
    } else {
        0
    };
    let dpp = match &v.dpp {
        Some(d) => Some(dpp_lanes::<B>(d, exec, lanes)?),
        None => None,
    };
    let compare = op.dst.is_none() && op.sd;
    let cmpx = name.starts_with("v_cmpx_");
    let mut outs = Vec::with_capacity(lanes as usize);
    let mut en = Vec::with_capacity(lanes as usize);
    for l in 0..lanes {
        let d = dpp.as_ref().map(|d| &d[l as usize]);
        let mut vals = Vec::with_capacity(srcs.len());
        for (i, (o, &t)) in srcs.iter().zip(op.src).enumerate() {
            let dd = if i == dpp_src { d } else { None };
            let x = source(w, it, o, i, t, l, op.float_mods, dd)?;
            // v_alignbit/alignbyte: op_sel[1:0] name the byte of S2 that holds the
            // shift (AnyPS5 Vop3AlignOpSel, gfx1035).
            let x = if align && i == 2 {
                x.lshri(8 * (v.opsel & 3) as u32).andi(0xff)
            } else {
                x
            };
            vals.push(x);
        }
        outs.push((B::lane_fn(op))(&LaneIn {
            mode: w.mode.clone(),
            src: vals,
        }));
        en.push(match d {
            Some(d) => exec.bit(l).band(&d.write),
            None => exec.bit(l),
        });
    }
    // Lane-mask results: compare bits, or carry-out.
    if op.sd {
        let bits: Vec<B> = outs
            .iter()
            .zip(&en)
            .map(|(o, e)| o.sd.clone().unwrap().band(e))
            .collect();
        let m = mask_of(&bits);
        if compare {
            if cmpx {
                // GFX10 v_cmpx writes EXEC only, in both encodings (RDNA changed this
                // from GCN, where it also wrote VCC/SDST; LLVM's GFX10 v_cmpx_e64 has no
                // sdst operand). Every corpus VOP3 v_cmpx encodes SDST = exec.
                w.set_exec(&m);
            } else {
                w.set_mask(sreg(&v.dst)?, &m)?;
            }
        } else if let Some(c) = &v.carry {
            w.set_mask(sreg(&Some(*c))?, &m)?;
        }
    }
    let Some(dt) = op.dst else { return Ok(()) };
    if v.clamp && !(op.float_mods && (dt.is_float())) {
        return unsupported(format!("{name}: clamp on an integer result"));
    }
    if v.omod != 0 && !(op.float_mods && fmt_of(dt).is_some()) {
        return unsupported(format!("{name}: omod on a {dt:?} result"));
    }
    let (r, _) = vreg(&v.dst)?;
    let mut new = Vec::with_capacity(lanes as usize);
    for (l, o) in outs.into_iter().enumerate() {
        let mut x = o.d.unwrap();
        if op.float_mods {
            if let Some(f) = fmt_of(dt) {
                x = out_mods(&w.mode, name, f, x, v.omod, v.clamp);
            } else if dt == Ty::Pk16 && v.clamp {
                let lo = out_mods(&w.mode, name, fp::F16, x.extract(15, 0), 0, true);
                let hi = out_mods(&w.mode, name, fp::F16, x.extract(31, 16), 0, true);
                x = hi.concat(&lo);
            }
        }
        let old = w.v(r, l as u32)?;
        let x = match &v.sdwa {
            // op_sel[3] on the align ops: the low 16 result bits go to the high half,
            // the low half is 0 (gfx1035).
            None if align && v.opsel >> 3 & 1 == 1 => x.extract(15, 0).concat(&B::zero(16)),
            Some(s) => sdwa_dst(&x.resize(32), &old, s)?,
            None if x.width() == 16 => {
                if it.vop3 && v.opsel >> 3 & 1 == 1 {
                    x.concat(&old.extract(15, 0))
                } else {
                    old.extract(31, 16).concat(&x)
                }
            }
            None => x,
        };
        new.push(dwords(&x));
    }
    write_lanes(w, r, &new, &en)
}

/// `v_fma_mix*` (HOME-3026's shape): three raw source dwords, the modifier bits
/// as one 16-bit control word, and for the f16 forms the old destination; the op
/// applies op_sel/op_sel_hi/neg/abs(neg_hi)/clamp itself.
fn fma_mix<B: Reading>(
    w: &mut Wave<B>,
    it: &Inst,
    op: &crate::ops::Op,
    exec: &B,
) -> Result<(), Unsupported> {
    let v = it.v;
    if v.src.len() != 3 || v.omod != 0 {
        return unsupported(format!("{}: operands", it.name));
    }
    let ctl = (v.opsel & 7) as u128
        | ((v.opsel_hi & 7) as u128) << 3
        | ((v.neg & 7) as u128) << 6
        | ((v.neg_hi & 7) as u128) << 9
        | (v.clamp as u128) << 12;
    let (r, _) = vreg(&v.dst)?;
    let mut new = Vec::new();
    for l in 0..w.lanes {
        let mut vals = Vec::with_capacity(5);
        for o in &v.src {
            // An inline float constant on an f16 source (op_sel_hi[i]) reads as
            // its f16 value (Leonida's gfx1036 measurements); on an f32 source, f32.
            let i = vals.len();
            let x = match o {
                Operand::Const(c @ 240..=248) if v.opsel_hi >> i & 1 == 1 => {
                    B::lit(32, inline_const(*c, 16, LitKind::Float).unwrap())
                }
                _ => raw(w, it, o, Ty::B32, l, 0)?,
            };
            vals.push(x);
        }
        vals.push(B::lit(16, ctl));
        if op.src.len() == 5 {
            vals.push(w.v(r, l)?);
        }
        if vals.len() != op.src.len() {
            return unsupported(format!(
                "{}: {} sources for {}",
                it.name,
                vals.len(),
                op.src.len()
            ));
        }
        let out = (B::lane_fn(op))(&LaneIn {
            mode: w.mode.clone(),
            src: vals,
        });
        new.push(dwords(&out.d.unwrap().resize(32)));
    }
    let en: Vec<B> = (0..w.lanes).map(|l| exec.bit(l)).collect();
    write_lanes(w, r, &new, &en)
}

fn sdwa_dst<B: Bv>(x: &B, old: &B, s: &Sdwa) -> Result<B, Unsupported> {
    let (lo, n) = match s.dst_sel {
        0..=3 => (8 * s.dst_sel as u32, 8),
        4 => (0, 16),
        5 => (16, 16),
        6 => return Ok(x.clone()),
        _ => return unsupported(format!("SDWA dst_sel {}", s.dst_sel)),
    };
    let field = x.extract(n - 1, 0);
    let hi_w = 32 - lo - n;
    let above = |fill_sign: bool| -> Option<B> {
        (hi_w > 0).then(|| {
            if fill_sign {
                B::ite(&field.msb(), &B::ones(hi_w), &B::zero(hi_w))
            } else {
                B::zero(hi_w)
            }
        })
    };
    let (above, below) = match s.dst_unused {
        0 => (above(false), (lo > 0).then(|| B::zero(lo))),
        1 => (above(true), (lo > 0).then(|| B::zero(lo))),
        2 => (
            (hi_w > 0).then(|| old.extract(31, lo + n)),
            (lo > 0).then(|| old.extract(lo - 1, 0)),
        ),
        u => return unsupported(format!("SDWA dst_unused {u}")),
    };
    let mut r = field;
    if let Some(b) = below {
        r = r.concat(&b);
    }
    if let Some(a) = above {
        r = a.concat(&r);
    }
    Ok(r)
}

/// The interpolation instructions (HOME-3026's operand shapes), with P0/P10/P20
/// from [`wave::Ext::attr`]:
/// `v_interp_p1_f32` [I, P0, P10], `v_interp_p2_f32` [J, D, P20],
/// `v_interp_mov_f32` [P0 | P10 | P20], `v_interp_p1ll_f16` [I, P0.h, P10.h] → F32,
/// `v_interp_p2_f16` [J, P20.h, S2] → F16 (`.h`: the f16 half the attribute
/// operand's `high` bit names).
pub(crate) fn interp<B: Reading>(
    w: &mut Wave<B>,
    inst: &Instruction,
    name: &str,
    f: &Fields,
    ext: &mut dyn wave::Ext<B>,
) -> Result<(), Unsupported> {
    let Some(op) = find_op(name) else {
        return unsupported(name);
    };
    let lanes = w.lanes;
    let exec = w.exec();
    let (dst, attr, v) = match f {
        Fields::Vintrp { dst, attr, .. } => (Some(*dst), *attr, None),
        Fields::Valu(v) => (v.dst, v.src[0], Some(v)),
        _ => return unsupported(format!("{name} fields")),
    };
    let Operand::Attr { index, chan, high } = attr else {
        return unsupported(format!("{name}: attribute operand"));
    };
    if let Some(v) = v
        && (v.neg != 0 || v.abs != 0 || v.omod != 0)
    {
        return unsupported(format!("{name} with source or output modifiers"));
    }
    let (r, _) = vreg(&dst)?;
    let mut new = Vec::new();
    for l in 0..lanes {
        let Some(p) = ext.attr(w, index, chan, l) else {
            return unsupported(format!("{name}: no attribute data"));
        };
        let h = |x: &B| half(x, high);
        let vreg_at = |o: &Operand| -> Result<B, Unsupported> {
            match o {
                Operand::Vector { reg, .. } => w.v(*reg as usize, l),
                _ => wave::scalar_src(w, o, 32, LitKind::Float),
            }
        };
        let src: Vec<B> = match (f, name) {
            (Fields::Vintrp { src, .. }, "v_interp_p1_f32") => {
                vec![vreg_at(src)?, p[0].clone(), p[1].clone()]
            }
            (Fields::Vintrp { src, .. }, "v_interp_p2_f32") => {
                vec![vreg_at(src)?, w.v(r, l)?, p[2].clone()]
            }
            (
                Fields::Vintrp {
                    src: Operand::Const(k),
                    ..
                },
                "v_interp_mov_f32",
            ) => match k {
                0 => vec![p[1].clone()],
                1 => vec![p[2].clone()],
                2 => vec![p[0].clone()],
                _ => return unsupported(format!("{name} parameter {k}")),
            },
            (Fields::Valu(v), "v_interp_p1ll_f16") => vec![vreg_at(&v.src[1])?, h(&p[0]), h(&p[1])],
            (Fields::Valu(v), "v_interp_p2_f16") => {
                vec![vreg_at(&v.src[1])?, h(&p[2]), vreg_at(&v.src[2])?]
            }
            _ => return unsupported(name),
        };
        if src.len() != op.src.len() {
            return unsupported(format!(
                "{name}: {} sources for {}",
                src.len(),
                op.src.len()
            ));
        }
        let mut x = (B::lane_fn(op))(&LaneIn {
            mode: w.mode.clone(),
            src,
        })
        .d
        .unwrap();
        if let Some(v) = v
            && v.clamp
            && let Some(fm) = op.dst.and_then(fmt_of)
        {
            x = out_mods(&w.mode, name, fm, x, 0, true);
        }
        let old = w.v(r, l)?;
        let x = if x.width() == 16 {
            if inst.encoding == Encoding::Vop3 && v.is_some_and(|v| v.opsel >> 3 & 1 == 1) {
                x.concat(&old.extract(15, 0))
            } else {
                old.extract(31, 16).concat(&x)
            }
        } else {
            x
        };
        new.push(dwords(&x));
    }
    let en: Vec<B> = (0..lanes).map(|l| exec.bit(l)).collect();
    write_lanes(w, r, &new, &en)
}

/// `ds_swizzle_b32` (§12.13.1): the source lane for lane `i` under `offset`.
pub fn swizzle_lane(offset: u16, i: u32) -> u32 {
    let o = offset as u32;
    if o >= 0xe000 {
        let mask = o & 0x1f;
        let mut j = (i & 0x1f).reverse_bits() >> 27;
        j >>= mask.count_ones();
        j |= i & mask;
        j | (i & 0x20)
    } else if o >= 0xc000 {
        let mask = o & 0x1f;
        let mut rot = (o >> 5) & 0x1f;
        if o >> 10 & 1 == 1 {
            rot = rot.wrapping_neg();
        }
        let j = (i & mask) | (i.wrapping_add(rot) & !mask);
        (j & 0x1f) | (i & 0x20)
    } else if o >> 15 & 1 == 1 {
        (i & !3) + (o >> (2 * (i & 3)) & 3)
    } else {
        let (and, or, xor) = (o & 0x1f, o >> 5 & 0x1f, o >> 10 & 0x1f);
        ((((i & 0x1f) & and) | or) ^ xor) | (i & 0x20)
    }
}

/// `ds_swizzle_b32`, `ds_bpermute_b32` and `ds_permute_b32`: lane exchanges that
/// touch no LDS memory. A lane reading an EXEC-masked lane gets 0; masked-off
/// lanes keep their destination.
pub(crate) fn ds_lanes<B: Reading>(
    w: &mut Wave<B>,
    name: &str,
    f: &Fields,
) -> Result<(), Unsupported> {
    let Fields::Ds {
        dst,
        addr,
        data,
        offset0,
        offset1,
        gds,
    } = f
    else {
        return unsupported("DS fields");
    };
    if *gds {
        return unsupported(format!("{name} gds"));
    }
    let lanes = w.lanes;
    let exec = w.exec();
    let (r, _) = vreg(dst)?;
    let en: Vec<B> = (0..lanes).map(|l| exec.bit(l)).collect();
    let mut new = Vec::new();
    match name {
        "ds_swizzle_b32" => {
            let (a, _) = vreg(addr)?;
            let off = (*offset1 as u16) << 8 | *offset0 as u16;
            for l in 0..lanes {
                let j = swizzle_lane(off, l);
                let x = if j < lanes {
                    B::ite(&exec.bit(j), &w.v(a, j)?, &B::zero(32))
                } else {
                    B::zero(32)
                };
                new.push(vec![x]);
            }
        }
        "ds_bpermute_b32" => {
            // dst[i] = data0[(addr[i] + offset) / 4 mod lanes] of an active lane, else 0
            let (a, _) = vreg(addr)?;
            let (d0, _) = vreg(&data.first().cloned())?;
            let off = ((*offset1 as u32) << 8 | *offset0 as u32) as u128;
            let vals: Vec<B> = (0..lanes)
                .map(|l| B::ite(&exec.bit(l), &w.v(d0, l).unwrap(), &B::zero(32)))
                .collect();
            let bits = lanes.trailing_zeros();
            for l in 0..lanes {
                let idx = w.v(a, l)?.addi(off).lshri(2).extract(bits - 1, 0);
                new.push(vec![mux(&idx, &vals)]);
            }
        }
        _ => {
            // ds_permute_b32: forward; lane i sends data0[i] to lane (addr[i]+offset)/4.
            // Several senders to one lane: the highest lane wins (assumed, not measured).
            let (a, _) = vreg(addr)?;
            let (d0, _) = vreg(&data.first().cloned())?;
            let off = ((*offset1 as u32) << 8 | *offset0 as u32) as u128;
            let bits = lanes.trailing_zeros();
            let to: Vec<B> = (0..lanes)
                .map(|l| w.v(a, l).unwrap().addi(off).lshri(2).extract(bits - 1, 0))
                .collect();
            for t in 0..lanes {
                let mut x = B::zero(32);
                for s in 0..lanes {
                    let hit = exec.bit(s).band(&to[s as usize].eqi(t as u128));
                    x = B::ite(&hit, &w.v(d0, s)?, &x);
                }
                new.push(vec![x]);
            }
        }
    }
    write_lanes(w, r, &new, &en)
}
