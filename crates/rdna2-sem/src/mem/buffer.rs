//! MUBUF and MTBUF: buffer loads, stores and atomics through a V# (guide 8.1).

use super::{Atomic, Def, MemState, Unsupported, WaveIn, format, join};
use crate::bv::Bv;

/// The decoded fields of a MUBUF/MTBUF instruction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BufFields {
    /// 12-bit unsigned byte offset.
    pub offset: u16,
    pub offen: bool,
    pub idxen: bool,
    pub glc: bool,
    pub slc: bool,
    pub dlc: bool,
    /// MUBUF: return load data to LDS (not modelled: [`Unsupported`]).
    pub lds: bool,
    pub tfe: bool,
    /// MTBUF's 7-bit data format.
    pub format: Option<u8>,
}

/// One lane's operands.
#[derive(Debug, Clone)]
pub struct BufLane<B: Bv> {
    /// VADDR dwords: index then offset (as many as idxen + offen).
    pub vaddr: Vec<B>,
    /// The VDATA dwords' current values: store data, atomic operands, or the old
    /// destination values of a load (as many as the instruction names, the TFE
    /// status dword included).
    pub vdata: Vec<B>,
}

/// The V# (buffer resource) fields (guide table 37).
#[derive(Debug, Clone)]
pub struct Vsharp<B: Bv> {
    /// 48 bits.
    pub base: B,
    /// 14 bits.
    pub stride: B,
    pub cache_swizzle: B,
    pub swizzle_en: B,
    /// 32 bits.
    pub num_records: B,
    /// 3 bits each: 0 → 0, 1 → 1, 4..7 → X..W.
    pub dst_sel: [B; 4],
    /// 7 bits.
    pub format: B,
    /// 2 bits: 8 << n indices.
    pub index_stride: B,
    pub add_tid: B,
    /// 2 bits.
    pub oob_select: B,
    pub ty: B,
}

pub fn vsharp<B: Bv>(r: &[B; 4]) -> Vsharp<B> {
    Vsharp {
        base: r[1].extract(15, 0).concat(&r[0]),
        stride: r[1].extract(29, 16),
        cache_swizzle: r[1].bit(30),
        swizzle_en: r[1].bit(31),
        num_records: r[2].clone(),
        dst_sel: std::array::from_fn(|i| r[3].extract(3 * i as u32 + 2, 3 * i as u32)),
        format: r[3].extract(18, 12),
        index_stride: r[3].extract(22, 21),
        add_tid: r[3].bit(23),
        oob_select: r[3].extract(29, 28),
        ty: r[3].extract(31, 30),
    }
}

/// A computed buffer address (guide 8.1.5).
#[derive(Debug, Clone)]
pub struct Addr<B: Bv> {
    /// 64-bit byte address.
    pub addr: B,
    /// 32 bits: VGPR index (if idxen) + thread id (if add_tid).
    pub index: B,
    /// 32 bits: VGPR offset (if offen) + instruction offset (+ component offset).
    pub offset: B,
    /// 64 bits: the offset into the buffer before base and SGPR offset.
    pub buffer_offset: B,
}

/// The address of byte `extra` of a lane's access: linear `index × stride +
/// offset`, or the swizzled layout with 4-byte elements.
pub fn address<B: Bv>(
    v: &Vsharp<B>,
    f: &BufFields,
    tid: u32,
    vaddr: &[B],
    soffset: &B,
    extra: u32,
) -> Addr<B> {
    let idx_v = if f.idxen {
        vaddr[0].clone()
    } else {
        B::zero(32)
    };
    let off_v = if f.offen {
        vaddr[usize::from(f.idxen)].clone()
    } else {
        B::zero(32)
    };
    let index = idx_v.add(&B::ite(&v.add_tid, &B::lit(32, tid as u128), &B::zero(32)));
    let offset = off_v.addi(f.offset as u128 + extra as u128);
    let w = 64;
    let stride = v.stride.zext(w);
    let linear = index.zext(w).mul(&stride).add(&offset.zext(w));
    let istr = B::lit(w, 8).shl(&v.index_stride.zext(w));
    let (i64_, o64) = (index.zext(w), offset.zext(w));
    let index_msb = i64_.udiv(&istr);
    let index_lsb = i64_.urem(&istr);
    let offset_msb = o64.lshri(2);
    let offset_lsb = o64.andi(3);
    let swz = index_msb
        .mul(&stride)
        .add(&offset_msb.shli(2))
        .mul(&istr)
        .add(&index_lsb.shli(2))
        .add(&offset_lsb);
    let buffer_offset = B::ite(&v.swizzle_en, &swz, &linear);
    let addr = v.base.zext(w).add(&soffset.zext(w)).add(&buffer_offset);
    Addr {
        addr,
        index,
        offset,
        buffer_offset,
    }
}

/// Whether an access of `payload` bytes is out of range (guide table 35, with the
/// rules measured on gfx1036 and gfx1011 by Leonida, docs/buffer_bounds.md, which
/// differ from the guide's wording): mode 0 is `index >= N || offset + payload >
/// stride`; mode 3 without swizzling is `offset + soffset + payload > N`, where
/// `index × stride` moves the address but is not checked. Mode 3 with a swizzled
/// V# follows the guide (not measured).
pub fn out_of_range<B: Bv>(v: &Vsharp<B>, a: &Addr<B>, soffset: &B, payload: u32) -> B {
    let w = 64;
    let nr = v.num_records.zext(w);
    let idx_oob = a.index.zext(w).uge(&nr);
    let stride = v.stride.zext(w);
    let off = a.offset.zext(w);
    let end = off.addi(payload as u128);
    let m0 = idx_oob.bor(&end.ugt(&stride));
    let m1 = idx_oob.clone();
    let m2 = v.num_records.is_zero();
    let swz = v.swizzle_en.band(&v.stride.any());
    let m3_swz = idx_oob.bor(&end.ugt(&stride));
    let m3_lin = end.add(&soffset.zext(w)).ugt(&nr);
    let m3 = B::ite(&swz, &m3_swz, &m3_lin);
    let s = &v.oob_select;
    B::ite(
        &s.eqi(0),
        &m0,
        &B::ite(&s.eqi(1), &m1, &B::ite(&s.eqi(2), &m2, &m3)),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Untyped load of `n` bytes, sign-extended if `signed`; `half` d16 low (0) or
    /// high (1) half.
    Load {
        n: u32,
        signed: bool,
        half: Option<u32>,
    },
    Store {
        n: u32,
        half: Option<u32>,
    },
    /// Format load/store of `comps` components; `hi` the d16_hi_x form.
    LoadFmt {
        comps: u32,
        d16: bool,
        hi: bool,
    },
    StoreFmt {
        comps: u32,
        d16: bool,
        hi: bool,
    },
    Atomic {
        op: Atomic,
        x2: bool,
    },
}

const XYZW: [&str; 4] = ["x", "xy", "xyz", "xyzw"];

fn kind(name: &str) -> Option<Kind> {
    let rest = name
        .strip_prefix("tbuffer_")
        .or_else(|| name.strip_prefix("buffer_"))?;
    let fmtd = |s: &str| -> Option<(u32, bool, bool)> {
        if s == "d16_hi_x" {
            return Some((1, true, true));
        }
        let (d16, s) = match s.strip_prefix("d16_") {
            Some(t) => (true, t),
            None => (false, s),
        };
        Some((XYZW.iter().position(|x| *x == s)? as u32 + 1, d16, false))
    };
    if let Some(s) = rest.strip_prefix("load_format_") {
        let (comps, d16, hi) = fmtd(s)?;
        return Some(Kind::LoadFmt { comps, d16, hi });
    }
    if let Some(s) = rest.strip_prefix("store_format_") {
        let (comps, d16, hi) = fmtd(s)?;
        return Some(Kind::StoreFmt { comps, d16, hi });
    }
    if name.starts_with("tbuffer_") {
        return None;
    }
    if let Some(s) = rest.strip_prefix("load_") {
        let (base, half) = match s.strip_suffix("_d16_hi") {
            Some(b) => (b, Some(1)),
            None => match s.strip_suffix("_d16") {
                Some(b) => (b, Some(0)),
                None => (s, None),
            },
        };
        let (n, signed) = match base {
            "ubyte" => (1, false),
            "sbyte" => (1, true),
            "ushort" if half.is_none() => (2, false),
            "sshort" if half.is_none() => (2, true),
            "short" if half.is_some() => (2, false),
            "dword" if half.is_none() => (4, false),
            "dwordx2" if half.is_none() => (8, false),
            "dwordx3" if half.is_none() => (12, false),
            "dwordx4" if half.is_none() => (16, false),
            _ => return None,
        };
        return Some(Kind::Load { n, signed, half });
    }
    if let Some(s) = rest.strip_prefix("store_") {
        return Some(match s {
            "byte" => Kind::Store {
                n: 1,
                half: Some(0),
            },
            "byte_d16_hi" => Kind::Store {
                n: 1,
                half: Some(1),
            },
            "short" => Kind::Store {
                n: 2,
                half: Some(0),
            },
            "short_d16_hi" => Kind::Store {
                n: 2,
                half: Some(1),
            },
            "dword" => Kind::Store { n: 4, half: None },
            "dwordx2" => Kind::Store { n: 8, half: None },
            "dwordx3" => Kind::Store { n: 12, half: None },
            "dwordx4" => Kind::Store { n: 16, half: None },
            _ => return None,
        });
    }
    if let Some(s) = rest.strip_prefix("atomic_") {
        let (s, x2) = match s.strip_suffix("_x2") {
            Some(t) => (t, true),
            None => (s, false),
        };
        let op = Atomic::parse(s)?;
        if matches!(op, Atomic::Rsub) || (x2 && op == Atomic::Csub) {
            return None;
        }
        return Some(Kind::Atomic { op, x2 });
    }
    None
}

/// Every buffer opcode defined here (`typed`: the MTBUF ones).
pub fn names(typed: bool) -> Vec<String> {
    let mut v = Vec::new();
    let fmts = || {
        let mut f: Vec<String> = XYZW.iter().map(|s| s.to_string()).collect();
        f.extend(XYZW.iter().map(|s| format!("d16_{s}")));
        f
    };
    if typed {
        for s in fmts() {
            v.push(format!("tbuffer_load_format_{s}"));
            v.push(format!("tbuffer_store_format_{s}"));
        }
        return v;
    }
    for s in fmts().into_iter().chain(["d16_hi_x".to_string()]) {
        v.push(format!("buffer_load_format_{s}"));
        v.push(format!("buffer_store_format_{s}"));
    }
    for s in [
        "ubyte", "sbyte", "ushort", "sshort", "dword", "dwordx2", "dwordx3", "dwordx4",
    ] {
        v.push(format!("buffer_load_{s}"));
    }
    for s in [
        "ubyte_d16",
        "ubyte_d16_hi",
        "sbyte_d16",
        "sbyte_d16_hi",
        "short_d16",
        "short_d16_hi",
    ] {
        v.push(format!("buffer_load_{s}"));
    }
    for s in [
        "byte",
        "byte_d16_hi",
        "short",
        "short_d16_hi",
        "dword",
        "dwordx2",
        "dwordx3",
        "dwordx4",
    ] {
        v.push(format!("buffer_store_{s}"));
    }
    for a in [
        "swap", "cmpswap", "add", "sub", "csub", "smin", "umin", "smax", "umax", "and", "or",
        "xor", "inc", "dec",
    ] {
        v.push(format!("buffer_atomic_{a}"));
        if a != "csub" {
            v.push(format!("buffer_atomic_{a}_x2"));
        }
    }
    debug_assert!(v.iter().all(|n| kind(n).is_some()));
    v
}

pub fn def(name: &str) -> Def {
    match kind(name) {
        Some(Kind::LoadFmt { .. }) | Some(Kind::StoreFmt { .. }) => Def::Uf(&[
            format::UF_DECODE,
            format::UF_DECODE16,
            format::UF_ENCODE,
            format::UF_ENCODE16,
            "fmt_bytes",
        ]),
        _ => Def::Exact,
    }
}

/// VDATA dwords the instruction names (the TFE status dword included).
pub fn vdata_dwords(name: &str, f: &BufFields) -> Option<usize> {
    let n = match kind(name)? {
        Kind::Load { n, .. } | Kind::Store { n, .. } => (n / 4).max(1),
        Kind::LoadFmt { comps, d16, hi } | Kind::StoreFmt { comps, d16, hi } => {
            if hi {
                1
            } else if d16 {
                comps.div_ceil(2)
            } else {
                comps
            }
        }
        Kind::Atomic { op, x2 } => (1 + u32::from(x2)) * (1 + u32::from(op == Atomic::CmpSwap)),
    } as usize;
    let load = matches!(kind(name)?, Kind::Load { .. } | Kind::LoadFmt { .. });
    Some(n + usize::from(f.tfe && load))
}

/// VADDR dwords: idxen + offen.
pub fn vaddr_dwords(f: &BufFields) -> usize {
    usize::from(f.idxen) + usize::from(f.offen)
}

pub const UF_TFE: &str = "buffer_tfe_status";

/// Executes one MUBUF/MTBUF instruction; returns each lane's new VDATA dwords.
pub fn buffer<B: Bv>(
    st: &mut MemState<B>,
    w: &WaveIn<B>,
    name: &'static str,
    f: &BufFields,
    rsrc: &[B; 4],
    soffset: &B,
    lanes: &[BufLane<B>],
) -> Result<Vec<Vec<B>>, Unsupported> {
    let k = kind(name).ok_or(Unsupported("unknown buffer opcode"))?;
    if f.lds {
        return Err(Unsupported("buffer load to LDS"));
    }
    if name.starts_with("tbuffer_") != f.format.is_some() {
        return Err(Unsupported("tbuffer needs a format and buffer none"));
    }
    assert_eq!(lanes.len(), w.lanes as usize);
    let v = vsharp(rsrc);
    let unbound = if st.policy.invalid_format_unbound && f.format.is_none() {
        v.format.is_zero()
    } else {
        B::f()
    };
    let mut out: Vec<Vec<B>> = lanes.iter().map(|l| l.vdata.clone()).collect();
    for lane in st.order(w.lanes) {
        let l = &lanes[lane as usize];
        let act = w.active(lane);
        let at = |extra: u32| address(&v, f, lane, &l.vaddr, soffset, extra);
        let oob = |a: &Addr<B>, payload: u32| out_of_range(&v, a, soffset, payload).bor(&unbound);
        let o = &mut out[lane as usize];
        let mut ndata = 0usize;
        match k {
            Kind::Load { n, signed, half } => {
                if n <= 2 {
                    let a = at(0);
                    let addr = st.align_buffer(&a.addr, n);
                    let m = B::ite(&oob(&a, n), &B::zero(8 * n), &st.global.read(&addr, n));
                    let val = match half {
                        None => {
                            if signed {
                                m.sext(32)
                            } else {
                                m.zext(32)
                            }
                        }
                        Some(h) => {
                            let v16 = if signed { m.sext(16) } else { m.zext(16) };
                            if h == 0 {
                                o[0].extract(31, 16).concat(&v16)
                            } else {
                                v16.concat(&o[0].extract(15, 0))
                            }
                        }
                    };
                    o[0] = B::ite(&act, &val, &o[0]);
                    ndata = 1;
                } else {
                    for j in 0..n / 4 {
                        let a = at(4 * j);
                        let addr = st.align_buffer(&a.addr, 4);
                        let m = B::ite(&oob(&a, 4), &B::zero(32), &st.global.read(&addr, 4));
                        o[j as usize] = B::ite(&act, &m, &o[j as usize]);
                    }
                    ndata = (n / 4) as usize;
                }
            }
            Kind::Store { n, half } => {
                let data = if n <= 2 {
                    let h = half.unwrap();
                    l.vdata[0].extract(16 * h + 8 * n - 1, 16 * h)
                } else {
                    join(&l.vdata[..(n / 4) as usize])
                };
                if n <= 2 {
                    let a = at(0);
                    let addr = st.align_buffer(&a.addr, n);
                    let en = act.band(&oob(&a, n).not());
                    st.write_global(name, lane, &en, &addr, &data);
                } else {
                    for j in 0..n / 4 {
                        let a = at(4 * j);
                        let addr = st.align_buffer(&a.addr, 4);
                        let en = act.band(&oob(&a, 4).not());
                        st.write_global(name, lane, &en, &addr, &data.extract(32 * j + 31, 32 * j));
                    }
                }
            }
            Kind::LoadFmt { comps, d16, hi } => {
                let fmt = match f.format {
                    Some(t) => B::lit(8, t as u128),
                    None => v.format.zext(8),
                };
                let a = at(0);
                let bytes = format::bytes(&fmt);
                let raw = st.global.read(&a.addr, 16);
                let fill = if f.format.is_some() {
                    format::Fill::Zero
                } else {
                    format::Fill::Repeat
                };
                let c = format::decode(&fmt, &raw, d16, &st.policy, fill);
                let is_int = is_int_format(&fmt);
                let cw = if d16 { 16 } else { 32 };
                let one = B::ite(
                    &is_int,
                    &B::lit(cw, 1),
                    &B::lit(cw, if d16 { 0x3c00 } else { 0x3f80_0000 }),
                );
                // MTBUF: identity selects (zero for components the format lacks).
                // MUBUF: the V#'s dst_sel over (X, Y, Z, W), a missing channel c
                // reading channel c mod n (measured).
                let sel: Vec<B> = (0..4)
                    .map(|i| {
                        if f.format.is_some() {
                            c[i].clone()
                        } else {
                            let s = &v.dst_sel[i];
                            let pick = |j: usize| c[j].clone();
                            B::ite(
                                &s.eqi(1),
                                &one,
                                &B::ite(
                                    &s.eqi(4),
                                    &pick(0),
                                    &B::ite(
                                        &s.eqi(5),
                                        &pick(1),
                                        &B::ite(
                                            &s.eqi(6),
                                            &pick(2),
                                            &B::ite(&s.eqi(7), &pick(3), &B::zero(cw)),
                                        ),
                                    ),
                                ),
                            )
                        }
                    })
                    .collect();
                let bad = oob(&a, 0).bor(&bad_payload(&v, &a, soffset, &bytes, &unbound));
                let sel: Vec<B> = (0..4)
                    .map(|i| {
                        let oob_val = if f.format.is_none() {
                            B::ite(&v.dst_sel[i].eqi(1), &one, &B::zero(cw))
                        } else {
                            B::zero(cw)
                        };
                        B::ite(&bad, &oob_val, &sel[i])
                    })
                    .collect();
                if !d16 {
                    for i in 0..comps as usize {
                        o[i] = B::ite(&act, &sel[i], &o[i]);
                    }
                    ndata = comps as usize;
                } else if hi {
                    o[0] = B::ite(&act, &sel[0].concat(&o[0].extract(15, 0)), &o[0]);
                    ndata = 1;
                } else {
                    let nd = comps.div_ceil(2) as usize;
                    for d in 0..nd {
                        let lo = sel[2 * d].clone();
                        let hi16 = if 2 * d + 1 < comps as usize {
                            sel[2 * d + 1].clone()
                        } else {
                            match st.policy.d16_odd_hi {
                                super::D16Odd::Keep => o[d].extract(31, 16),
                                super::D16Odd::Zero => B::zero(16),
                            }
                        };
                        o[d] = B::ite(&act, &hi16.concat(&lo), &o[d]);
                    }
                    ndata = nd;
                }
            }
            Kind::StoreFmt { comps, d16, hi } => {
                let fmt = match f.format {
                    Some(t) => B::lit(8, t as u128),
                    None => v.format.zext(8),
                };
                let cw = if d16 { 16 } else { 32 };
                let c: [B; 4] = std::array::from_fn(|i| {
                    if i as u32 >= comps {
                        B::zero(cw)
                    } else if !d16 {
                        l.vdata[i].clone()
                    } else if hi {
                        l.vdata[0].extract(31, 16)
                    } else {
                        l.vdata[i / 2].extract(16 * (i as u32 % 2) + 15, 16 * (i as u32 % 2))
                    }
                });
                // Measured (Leonida docs/buffer_formats.md): through a V#, a
                // two-component format stores (x, y) when DST_SEL_Y is Y and DST_SEL_Z
                // a constant (0 or 1), and (x, w) otherwise; MTBUF stores (x, y).
                let mut c = c;
                if f.format.is_none() {
                    let pr = comps_present(&fmt);
                    let two = pr[1].band(&pr[2].not());
                    let z = &v.dst_sel[2];
                    let xy = v.dst_sel[1].eqi(5).band(&z.eqi(0).bor(&z.eqi(1)));
                    c[1] = B::ite(&two.band(&xy.not()), &c[3], &c[1]);
                }
                let (raw, bytes) = format::encode(&fmt, &c, d16, &st.policy);
                let a = at(0);
                let bad = oob(&a, 0).bor(&bad_payload(&v, &a, soffset, &bytes, &unbound));
                let en = act.band(&bad.not());
                for i in 0..16u32 {
                    let e = en.band(&B::lit(8, i as u128).ult(&bytes));
                    if e.konst() == Some(0) {
                        continue;
                    }
                    st.global.write_byte(
                        &e,
                        &a.addr.addi(i as u128),
                        &raw.extract(8 * i + 7, 8 * i),
                    );
                }
                st.effects.push(super::Effect {
                    op: name,
                    lane,
                    space: super::Space::Global,
                    en,
                    addr: vec![a.addr.clone(), bytes.clone()],
                    data: raw,
                });
            }
            Kind::Atomic { op, x2 } => {
                let n = if x2 { 8 } else { 4 };
                let dw = n / 4;
                let a = at(0);
                let addr = st.align_buffer(&a.addr, n);
                let ok = act.band(&oob(&a, n).not());
                let old = st.global.read(&addr, n);
                let data = join(&l.vdata[..dw as usize]);
                let cmp =
                    (op == Atomic::CmpSwap).then(|| join(&l.vdata[dw as usize..2 * dw as usize]));
                let new = op.apply(&old, &data, cmp.as_ref());
                st.write_global(name, lane, &ok, &addr, &new);
                if f.glc {
                    let ret = B::ite(&oob(&a, n), &B::zero(8 * n), &old);
                    for j in 0..dw {
                        o[j as usize] =
                            B::ite(&act, &ret.extract(32 * j + 31, 32 * j), &o[j as usize]);
                    }
                    ndata = dw as usize;
                }
            }
        }
        if f.tfe && matches!(k, Kind::Load { .. } | Kind::LoadFmt { .. }) {
            let a = at(0);
            let s = B::uf(
                UF_TFE,
                &[
                    rsrc[0].clone(),
                    rsrc[1].clone(),
                    rsrc[2].clone(),
                    rsrc[3].clone(),
                    a.addr,
                ],
                32,
            );
            o[ndata] = B::ite(&act, &s, &o[ndata]);
        }
    }
    Ok(out)
}

/// Out of range for a whole-element access whose size is a format's (symbolic)
/// byte count: the table-35 checks that depend on the payload.
fn bad_payload<B: Bv>(v: &Vsharp<B>, a: &Addr<B>, soffset: &B, bytes: &B, unbound: &B) -> B {
    // Only OOB_SELECT 3 reads the payload; evaluate it for every element size.
    let mut r = B::f();
    for n in [1u32, 2, 4, 8, 12, 16] {
        let hit = bytes.eqi(n as u128);
        r = B::ite(&hit, &out_of_range(v, a, soffset, n), &r);
    }
    r.bor(unbound)
}

fn is_int_format<B: Bv>(fmt: &B) -> B {
    let mut r = B::f();
    for k in format::known() {
        if format::info(k).unwrap().num.is_int() {
            r = r.bor(&fmt.eqi(k as u128));
        }
    }
    r
}

fn comps_present<B: Bv>(fmt: &B) -> [B; 4] {
    std::array::from_fn(|i| {
        let mut r = B::f();
        for k in format::known() {
            if format::info(k).unwrap().comps.len() > i {
                r = r.bor(&fmt.eqi(k as u128));
            }
        }
        r
    })
}
