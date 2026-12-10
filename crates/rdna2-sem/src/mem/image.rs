// SPDX-License-Identifier: GPL-3.0-or-later
//! MIMG (guide 8.2): image loads, stores and atomics over an abstract texel store,
//! and sampling, gathers, LOD queries, resource queries and ray intersection as
//! uninterpreted functions of exactly the operands the instruction sends.
//!
//! Exact here: which address dwords each opcode reads (offset, bias, z-compare,
//! derivatives, body; A16/G16 packing), the unsigned coordinate unpacking of
//! loads, stores and atomics, the T# fields that pick the texel (base address,
//! base level, base array), data-format conversion of loads and stores (shared with
//! buffers, [`super::format`]), dst_sel, DMASK selection, D16 packing and the
//! TFE/LWE status dword placement.
//!
//! Uninterpreted: filtering (`image_sample*`, `image_gather4*`, `image_get_lod`:
//! one function per opcode of the T#, S#, the flags word, the 13 address dwords
//! and, for opcodes with implicit derivatives, the address dwords of the four lanes
//! of the quad), `image_get_resinfo`, BVH intersection, the TFE/LWE status, and
//! the initial texel contents. Texels are keyed by (base address, absolute mip,
//! x, y, z or slice, sample); views of one surface with a different element size
//! or tiling are not related to each other.

use super::{Atomic, Def, MemState, Unsupported, WaveIn, format};
use crate::bv::Bv;
use std::cell::RefCell;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImgFields {
    pub dmask: u8,
    /// 0 1D, 1 2D, 2 3D, 3 cube, 4 1D array, 5 2D array, 6 2D MSAA, 7 2D MSAA array.
    pub dim: u8,
    pub unorm: bool,
    pub r128: bool,
    pub a16: bool,
    pub d16: bool,
    pub tfe: bool,
    pub lwe: bool,
    pub glc: bool,
    pub slc: bool,
    pub dlc: bool,
}

#[derive(Debug, Clone)]
pub struct ImgLane<B: Bv> {
    /// The address dwords in order (NSA gathered).
    pub addr: Vec<B>,
    /// VDATA dwords: store data / atomic operands / old destination values,
    /// the status dword included when TFE or LWE.
    pub vdata: Vec<B>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Load {
        mip: bool,
    },
    Store {
        mip: bool,
    },
    Atomic(Atomic),
    Resinfo,
    /// Sampling and gathers: `implicit` derivatives from the quad.
    Sample {
        gather: bool,
        implicit: bool,
    },
    GetLod,
    Bvh {
        x64: bool,
    },
}

fn kind(name: &str) -> Option<Kind> {
    Some(match name {
        "image_load" => Kind::Load { mip: false },
        "image_load_mip" => Kind::Load { mip: true },
        "image_store" => Kind::Store { mip: false },
        "image_store_mip" => Kind::Store { mip: true },
        "image_get_resinfo" => Kind::Resinfo,
        "image_get_lod" => Kind::GetLod,
        "image_bvh_intersect_ray" => Kind::Bvh { x64: false },
        "image_bvh64_intersect_ray" => Kind::Bvh { x64: true },
        _ => {
            if let Some(a) = name.strip_prefix("image_atomic_") {
                let op = Atomic::parse(a)?;
                if matches!(op, Atomic::Rsub | Atomic::Csub) {
                    return None;
                }
                return Some(Kind::Atomic(op));
            }
            let (gather, rest) = match name.strip_prefix("image_gather4") {
                Some(r) => (true, r),
                None => (false, name.strip_prefix("image_sample")?),
            };
            let toks: Vec<&str> = rest.split('_').filter(|t| !t.is_empty()).collect();
            if !toks
                .iter()
                .all(|t| ["c", "d", "cl", "b", "l", "lz", "o", "cd", "g16"].contains(t))
            {
                return None;
            }
            let explicit = toks.iter().any(|t| ["d", "cd", "l", "lz"].contains(t));
            Kind::Sample {
                gather,
                implicit: !explicit,
            }
        }
    })
}

pub fn names() -> Vec<String> {
    let mut v: Vec<String> = [
        "image_load",
        "image_load_mip",
        "image_store",
        "image_store_mip",
        "image_get_resinfo",
        "image_get_lod",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    v.push("image_bvh_intersect_ray".into());
    v.push("image_bvh64_intersect_ray".into());
    for a in [
        "swap", "cmpswap", "add", "sub", "smin", "umin", "smax", "umax", "and", "or", "xor", "inc",
        "dec",
    ] {
        v.push(format!("image_atomic_{a}"));
    }
    for s in [
        "",
        "_cl",
        "_d",
        "_d_cl",
        "_l",
        "_b",
        "_b_cl",
        "_lz",
        "_c",
        "_c_cl",
        "_c_d",
        "_c_d_cl",
        "_c_l",
        "_c_b",
        "_c_b_cl",
        "_c_lz",
        "_o",
        "_cl_o",
        "_d_o",
        "_d_cl_o",
        "_l_o",
        "_b_o",
        "_b_cl_o",
        "_lz_o",
        "_c_o",
        "_c_cl_o",
        "_c_d_o",
        "_c_d_cl_o",
        "_c_l_o",
        "_c_b_o",
        "_c_b_cl_o",
        "_c_lz_o",
    ] {
        v.push(format!("image_sample{s}"));
    }
    for s in [
        "",
        "_cl",
        "_l",
        "_b",
        "_b_cl",
        "_lz",
        "_c",
        "_c_cl",
        "_c_l",
        "_c_b",
        "_c_b_cl",
        "_c_lz",
        "_o",
        "_cl_o",
        "_l_o",
        "_b_o",
        "_b_cl_o",
        "_lz_o",
        "_c_o",
        "_c_cl_o",
        "_c_l_o",
        "_c_b_o",
        "_c_b_cl_o",
        "_c_lz_o",
    ] {
        v.push(format!("image_gather4{s}"));
    }
    for s in [
        "_d_g16",
        "_d_cl_g16",
        "_c_d_g16",
        "_c_d_cl_g16",
        "_d_o_g16",
        "_d_cl_o_g16",
        "_c_d_o_g16",
        "_c_d_cl_o_g16",
    ] {
        v.push(format!("image_sample{s}"));
    }
    debug_assert!(v.iter().all(|n| kind(n).is_some()));
    v
}

pub const UF_TEXEL: &str = "image_texel";
pub const UF_STATUS: &str = "image_status";
pub const UF_RESINFO: &str = "image_get_resinfo";

pub fn def(name: &str) -> Def {
    match kind(name) {
        Some(Kind::Load { .. }) | Some(Kind::Store { .. }) | Some(Kind::Atomic(_)) => Def::Uf(&[
            UF_TEXEL,
            format::UF_DECODE,
            format::UF_DECODE16,
            format::UF_ENCODE,
            format::UF_ENCODE16,
        ]),
        Some(Kind::Resinfo) => Def::Uf(&[UF_RESINFO]),
        // The opcode's own function (named after it) and the status function.
        _ => Def::Uf(&[UF_STATUS]),
    }
}

thread_local! {
    static NAMES: RefCell<HashMap<String, &'static str>> = RefCell::new(HashMap::new());
}

fn static_name(s: &str) -> &'static str {
    NAMES.with(|n| {
        *n.borrow_mut()
            .entry(s.to_string())
            .or_insert_with(|| Box::leak(s.to_string().into_boxed_str()))
    })
}

/// Coordinates per dim (body without lod/clamp/mip) and derivatives per
/// direction (guide tables 42, 43; 8.2.5).
const DIMS: [(u32, u32); 8] = [
    (1, 1),
    (2, 2),
    (3, 3),
    (3, 2),
    (2, 1),
    (3, 2),
    (3, 2),
    (4, 2),
];

/// Where an opcode's address dwords are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    /// Dwords of offset, bias and z-compare (each one dword, in that order).
    pub extra: u32,
    /// Dwords of derivatives.
    pub derivs: u32,
    /// Body components (coordinates then lod / clamp / mip) and their dwords.
    pub body: u32,
    pub body_dwords: u32,
}

impl Layout {
    pub fn dwords(&self) -> u32 {
        self.extra + self.derivs + self.body_dwords
    }
}

pub fn layout(name: &str, dim: u8, a16: bool) -> Option<Layout> {
    let (coords, grads) = DIMS[(dim & 7) as usize];
    match kind(name)? {
        Kind::Bvh { x64 } => {
            let n = match (x64, a16) {
                (false, false) => 11,
                (false, true) => 8,
                (true, false) => 12,
                (true, true) => 9,
            };
            return Some(Layout {
                extra: 0,
                derivs: 0,
                body: n,
                body_dwords: n,
            });
        }
        Kind::Resinfo => {
            return Some(Layout {
                extra: 0,
                derivs: 0,
                body: 1,
                body_dwords: 1,
            });
        }
        _ => {}
    }
    let (mut extra, mut derivs, mut body) = (0, 0, coords);
    let mut g16 = a16;
    if let Some(rest) = name
        .strip_prefix("image_sample")
        .or_else(|| name.strip_prefix("image_gather4"))
    {
        for t in rest.split('_') {
            match t {
                "o" | "b" | "c" => extra += 1,
                "d" | "cd" => derivs = grads,
                "l" | "cl" => body += 1,
                "g16" => g16 = true,
                _ => {}
            }
        }
    } else if name.ends_with("_mip") {
        body += 1;
    }
    let derivs = if g16 {
        2 * derivs.div_ceil(2)
    } else {
        2 * derivs
    };
    let body_dwords = if a16 { body.div_ceil(2) } else { body };
    Some(Layout {
        extra,
        derivs,
        body,
        body_dwords,
    })
}

/// VDATA dwords the instruction names (the TFE/LWE status dword included).
pub fn vdata_dwords(name: &str, f: &ImgFields) -> Option<usize> {
    let comps = |d16: bool, n: usize| if d16 { n.div_ceil(2) } else { n };
    let status = usize::from(f.tfe || f.lwe);
    Some(match kind(name)? {
        Kind::Load { .. } | Kind::GetLod => comps(f.d16, selected(f.dmask).len()) + status,
        Kind::Resinfo => selected(f.dmask).len() + status,
        Kind::Sample { gather: true, .. } => comps(f.d16, 4) + status,
        Kind::Sample { .. } => comps(f.d16, selected(f.dmask).len()) + status,
        Kind::Store { .. } => comps(f.d16, selected(f.dmask).len()),
        Kind::Atomic(op) => 1 + usize::from(op == Atomic::CmpSwap),
        Kind::Bvh { .. } => 4 + status,
    })
}

/// The T# fields this module reads (guide table 45).
#[derive(Debug, Clone)]
pub struct Tsharp<B: Bv> {
    /// 40 bits (address bits 47:8).
    pub base: B,
    /// 9 bits.
    pub format: B,
    /// 14 bits each: width − 1, height − 1.
    pub width: B,
    pub height: B,
    pub dst_sel: [B; 4],
    /// 4 bits each.
    pub base_level: B,
    pub last_level: B,
    /// 4 bits.
    pub ty: B,
    /// 13 bits (256-bit T# only; 0 for R128): depth − 1 or last array slice.
    pub depth: B,
    /// 13 bits (256-bit T# only).
    pub base_array: B,
}

pub fn tsharp<B: Bv>(t: &[B; 8], r128: bool) -> Tsharp<B> {
    let z = |w| B::zero(w);
    Tsharp {
        base: t[1].extract(7, 0).concat(&t[0]),
        format: t[1].extract(28, 20),
        width: t[2]
            .extract(13, 0)
            .concat(&t[1].extract(31, 30))
            .extract(15, 0),
        height: t[2].extract(29, 14),
        dst_sel: std::array::from_fn(|i| t[3].extract(3 * i as u32 + 2, 3 * i as u32)),
        base_level: t[3].extract(15, 12),
        last_level: t[3].extract(19, 16),
        ty: t[3].extract(31, 28),
        depth: if r128 { z(13) } else { t[4].extract(12, 0) },
        base_array: if r128 { z(13) } else { t[4].extract(28, 16) },
    }
}

/// Texel contents: a write log over the uninterpreted initial texels, keyed by
/// (base 40, mip 32, x 32, y 32, z 32, sample 32); raw texels are 128 bits.
#[derive(Debug, Clone, Default)]
pub struct TexelMem<B: Bv> {
    conc: HashMap<Vec<u128>, B>,
    sym: Vec<(B, Vec<B>, B)>,
}

impl<B: Bv> TexelMem<B> {
    pub fn new() -> Self {
        TexelMem {
            conc: HashMap::new(),
            sym: Vec::new(),
        }
    }

    pub fn read(&self, key: &[B]) -> B {
        let init = B::uf(UF_TEXEL, key, 128);
        let ks: Option<Vec<u128>> = key.iter().map(|k| k.konst()).collect();
        let mut v = match &ks {
            Some(k) => self.conc.get(k).cloned().unwrap_or(init),
            None => {
                let mut v = init;
                let mut entries: Vec<_> = self.conc.iter().collect();
                entries.sort_by(|a, b| a.0.cmp(b.0));
                for (k, b) in entries {
                    v = B::ite(
                        &key_eq(
                            key,
                            &k.iter()
                                .zip(key)
                                .map(|(x, kk)| B::lit(kk.width(), *x))
                                .collect::<Vec<_>>(),
                        ),
                        b,
                        &v,
                    );
                }
                v
            }
        };
        for (en, k, b) in &self.sym {
            v = B::ite(&en.band(&key_eq(key, k)), b, &v);
        }
        v
    }

    pub fn write(&mut self, en: &B, key: &[B], raw: &B) {
        assert_eq!(raw.width(), 128);
        let ks: Option<Vec<u128>> = key.iter().map(|k| k.konst()).collect();
        if self.sym.is_empty()
            && let (Some(k), Some(e)) = (ks, en.konst())
        {
            if e != 0 {
                self.conc.insert(k, raw.clone());
            }
            return;
        }
        if en.konst() == Some(0) {
            return;
        }
        self.sym.push((en.clone(), key.to_vec(), raw.clone()));
    }
}

fn key_eq<B: Bv>(a: &[B], b: &[B]) -> B {
    let mut r = B::t();
    for (x, y) in a.iter().zip(b) {
        r = r.band(&x.eq(y));
    }
    r
}

/// Unsigned body components of a load/store/atomic (A16: 16-bit, packed low
/// first), zero-extended to 32 bits.
fn body_uints<B: Bv>(addr: &[B], l: &Layout, a16: bool) -> Vec<B> {
    let start = (l.extra + l.derivs) as usize;
    (0..l.body as usize)
        .map(|i| {
            if a16 {
                let d = &addr[start + i / 2];
                if i % 2 == 0 {
                    d.extract(15, 0).zext(32)
                } else {
                    d.extract(31, 16).zext(32)
                }
            } else {
                addr[start + i].clone()
            }
        })
        .collect()
}

/// The texel key and whether it is in the resource view, from the unpacked body.
/// Bounds: mip ≤ last_level, x < max(1, width >> mip) (y, z likewise where the dim
/// has them), slice ≤ depth field for arrays (and cube faces < 6 × (depth + 1)),
/// sample < 2^last_level for MSAA. These follow the T# field meanings of table
/// 45; the hardware's exact bound check is not in the guide.
pub fn texel_key<B: Bv>(t: &Tsharp<B>, dim: u8, body: &[B], mip_given: bool) -> (Vec<B>, B) {
    let z32 = B::zero(32);
    let msaa = dim >= 6;
    let mip_rel = if mip_given {
        body[body.len() - 1].clone()
    } else {
        z32.clone()
    };
    let mip = if msaa {
        z32.clone()
    } else {
        t.base_level.zext(32).add(&mip_rel)
    };
    let g = |i: usize| body.get(i).cloned().unwrap_or(z32.clone());
    let (x, y, layer, zc, frag) = match dim {
        0 => (g(0), z32.clone(), None, z32.clone(), z32.clone()),
        1 => (g(0), g(1), None, z32.clone(), z32.clone()),
        2 => (g(0), g(1), None, g(2), z32.clone()),
        3 => (g(0), g(1), Some(g(2)), z32.clone(), z32.clone()),
        4 => (g(0), z32.clone(), Some(g(1)), z32.clone(), z32.clone()),
        5 => (g(0), g(1), Some(g(2)), z32.clone(), z32.clone()),
        6 => (g(0), g(1), None, z32.clone(), g(2)),
        _ => (g(0), g(1), Some(g(2)), z32.clone(), g(3)),
    };
    let ext = |f: &B| -> B {
        let n = f.zext(32).addi(1);
        let s = n.lshr(&mip);
        B::ite(&s.is_zero(), &B::lit(32, 1), &s)
    };
    let mut ok = mip
        .ule(&t.last_level.zext(32))
        .bor(&B::lit(1, msaa as u128));
    ok = ok.band(&x.ult(&ext(&t.width)));
    if dim != 0 && dim != 4 {
        ok = ok.band(&y.ult(&ext(&t.height)));
    }
    if dim == 2 {
        ok = ok.band(&zc.ult(&ext(&t.depth)));
    }
    let zkey = match &layer {
        Some(l) => {
            let abs = t.base_array.zext(32).add(l);
            let lim = if dim == 3 {
                t.depth.zext(32).addi(1).mul(&B::lit(32, 6))
            } else {
                t.depth.zext(32).addi(1)
            };
            ok = ok.band(&abs.ult(&lim));
            abs
        }
        None => zc,
    };
    if msaa {
        ok = ok.band(&frag.ult(&B::lit(32, 1).shl(&t.last_level.zext(32))));
    }
    (vec![t.base.clone(), mip, x, y, zkey, frag], ok)
}

fn fmt8<B: Bv>(f9: &B) -> B {
    B::ite(&f9.bit(8), &B::lit(8, 0xff), &f9.trunc(8))
}

/// The DMASK-selected components packed into VDATA dwords (D16: two per dword,
/// the odd last high half per policy); returns the new dwords and their count.
fn put_comps<B: Bv>(st: &MemState<B>, comps: &[B], d16: bool, old: &[B]) -> Vec<B> {
    if !d16 {
        return comps.to_vec();
    }
    (0..comps.len().div_ceil(2))
        .map(|d| {
            let hi = match comps.get(2 * d + 1) {
                Some(c) => c.clone(),
                None => match st.policy.d16_odd_hi {
                    super::D16Odd::Keep => old[d].extract(31, 16),
                    super::D16Odd::Zero => B::zero(16),
                },
            };
            hi.concat(&comps[2 * d])
        })
        .collect()
}

fn selected(dmask: u8) -> Vec<usize> {
    let m = if dmask == 0 { 1 } else { dmask };
    (0..4).filter(|i| m >> i & 1 != 0).collect()
}

/// Executes one MIMG instruction; returns each lane's new VDATA dwords.
/// `rsrc` is the T# (the upper four dwords are ignored with R128), `samp` the S#
/// (sampling opcodes only).
pub fn image<B: Bv>(
    st: &mut MemState<B>,
    w: &WaveIn<B>,
    name: &'static str,
    f: &ImgFields,
    rsrc: &[B; 8],
    samp: Option<&[B; 4]>,
    lanes: &[ImgLane<B>],
) -> Result<Vec<Vec<B>>, Unsupported> {
    let k = kind(name).ok_or(Unsupported("unknown image opcode"))?;
    let lay = layout(name, f.dim, f.a16).unwrap();
    assert_eq!(lanes.len(), w.lanes as usize);
    for l in lanes {
        assert_eq!(
            l.addr.len(),
            lay.dwords() as usize,
            "{name}: address dwords"
        );
    }
    let t = tsharp(rsrc, f.r128);
    let rs: Vec<B> = (0..8)
        .map(|i| {
            if f.r128 && i >= 4 {
                B::zero(32)
            } else {
                rsrc[i].clone()
            }
        })
        .collect();
    let flags = B::lit(
        32,
        (f.dim as u128 & 7)
            | (f.unorm as u128) << 3
            | (f.a16 as u128) << 4
            | (f.d16 as u128) << 5
            | (f.lwe as u128) << 6
            | (f.tfe as u128) << 7
            | (f.dmask as u128 & 15) << 8
            | (f.r128 as u128) << 12,
    );
    let ss: Vec<B> = match samp {
        Some(s) => s.to_vec(),
        None => vec![B::zero(32); 4],
    };
    let padded = |a: &[B]| -> Vec<B> {
        (0..13)
            .map(|i| a.get(i).cloned().unwrap_or(B::zero(32)))
            .collect()
    };
    let cw = if f.d16 { 16 } else { 32 };
    let mut out: Vec<Vec<B>> = lanes.iter().map(|l| l.vdata.clone()).collect();
    for lane in st.order(w.lanes) {
        let l = &lanes[lane as usize];
        let act = w.active(lane);
        let mut args: Vec<B> = rs.clone();
        args.extend(ss.iter().cloned());
        args.push(flags.clone());
        args.extend(padded(&l.addr));
        let new: Vec<B> = match k {
            Kind::Load { mip } => {
                let body = body_uints(&l.addr, &lay, f.a16);
                let (key, ok) = texel_key(&t, f.dim, &body, mip);
                let raw = st.images.read(&key);
                let fmt = fmt8(&t.format);
                let c = format::decode(&fmt, &raw, f.d16, &st.policy);
                let is_int = {
                    let mut r = B::f();
                    for kf in format::known() {
                        if format::info(kf).unwrap().num.is_int() {
                            r = r.bor(&fmt.eqi(kf as u128));
                        }
                    }
                    r
                };
                let one = B::ite(
                    &is_int,
                    &B::lit(cw, 1),
                    &B::lit(cw, if f.d16 { 0x3c00 } else { 0x3f80_0000 }),
                );
                let sel: Vec<B> = (0..4)
                    .map(|i| {
                        let s = &t.dst_sel[i];
                        let v = B::ite(
                            &s.eqi(1),
                            &one,
                            &B::ite(
                                &s.eqi(4),
                                &c[0],
                                &B::ite(
                                    &s.eqi(5),
                                    &c[1],
                                    &B::ite(
                                        &s.eqi(6),
                                        &c[2],
                                        &B::ite(&s.eqi(7), &c[3], &B::zero(cw)),
                                    ),
                                ),
                            ),
                        );
                        let oob = B::ite(&s.eqi(1), &one, &B::zero(cw));
                        B::ite(&ok, &v, &oob)
                    })
                    .collect();
                let comps: Vec<B> = selected(f.dmask)
                    .into_iter()
                    .map(|i| sel[i].clone())
                    .collect();
                put_comps(st, &comps, f.d16, &l.vdata)
            }
            Kind::Store { mip } => {
                let body = body_uints(&l.addr, &lay, f.a16);
                let (key, ok) = texel_key(&t, f.dim, &body, mip);
                let sel = selected(f.dmask);
                let mut c: [B; 4] = std::array::from_fn(|_| B::zero(cw));
                for (j, &i) in sel.iter().enumerate() {
                    c[i] = if f.d16 {
                        l.vdata[j / 2].extract(16 * (j as u32 % 2) + 15, 16 * (j as u32 % 2))
                    } else {
                        l.vdata[j].clone()
                    };
                }
                let fmt = fmt8(&t.format);
                let (raw, _) = format::encode(&fmt, &c, f.d16, &st.policy);
                let en = act.band(&ok);
                st.images.write(&en, &key, &raw);
                st.effects.push(super::Effect {
                    op: name,
                    lane,
                    space: super::Space::Image,
                    en,
                    addr: key,
                    data: raw,
                });
                continue;
            }
            Kind::Atomic(op) => {
                let body = body_uints(&l.addr, &lay, f.a16);
                let (key, ok) = texel_key(&t, f.dim, &body, false);
                let raw = st.images.read(&key);
                let old = raw.trunc(32);
                let cmp = (op == Atomic::CmpSwap).then(|| l.vdata[1].clone());
                let nv = op.apply(&old, &l.vdata[0], cmp.as_ref());
                let en = act.band(&ok);
                let nraw = raw.extract(127, 32).concat(&nv);
                st.images.write(&en, &key, &nraw);
                st.effects.push(super::Effect {
                    op: name,
                    lane,
                    space: super::Space::Image,
                    en,
                    addr: key,
                    data: nraw,
                });
                if !f.glc {
                    continue;
                }
                vec![B::ite(&ok, &old, &B::zero(32))]
            }
            Kind::Resinfo => {
                let r = B::uf(
                    UF_RESINFO,
                    &[rs.clone(), vec![l.addr[0].clone(), flags.clone()]].concat(),
                    128,
                );
                let comps: Vec<B> = selected(f.dmask)
                    .into_iter()
                    .map(|i| r.extract(32 * i as u32 + 31, 32 * i as u32))
                    .collect();
                comps
            }
            Kind::Sample { gather, implicit } => {
                let mut a = args.clone();
                if implicit {
                    let q = lane & !3;
                    for ql in q..q + 4 {
                        a.extend(padded(&lanes[ql as usize].addr));
                    }
                }
                let r = B::uf(static_name(name), &a, 128);
                let comps: Vec<B> = if gather {
                    (0..4).map(|i| r.extract(cw * i + cw - 1, cw * i)).collect()
                } else {
                    selected(f.dmask)
                        .into_iter()
                        .map(|i| r.extract(cw * i as u32 + cw - 1, cw * i as u32))
                        .collect()
                };
                put_comps(st, &comps, f.d16, &l.vdata)
            }
            Kind::GetLod => {
                let mut a = args.clone();
                let q = lane & !3;
                for ql in q..q + 4 {
                    a.extend(padded(&lanes[ql as usize].addr));
                }
                let r = B::uf(static_name(name), &a, 128);
                selected(f.dmask)
                    .into_iter()
                    .map(|i| r.extract(32 * i as u32 + 31, 32 * i as u32))
                    .collect()
            }
            Kind::Bvh { .. } => {
                let mut a: Vec<B> = rs[..4].to_vec();
                a.push(flags.clone());
                a.extend(padded(&l.addr));
                let r = B::uf(static_name(name), &a, 128);
                (0..4).map(|i| r.extract(32 * i + 31, 32 * i)).collect()
            }
        };
        let o = &mut out[lane as usize];
        for (j, v) in new.iter().enumerate() {
            o[j] = B::ite(&act, v, &o[j]);
        }
        if (f.tfe || f.lwe) && !matches!(k, Kind::Store { .. } | Kind::Atomic(_)) {
            let mut a = vec![B::lit(32, op_id(name) as u128)];
            a.extend(args.iter().cloned());
            let s = B::uf(UF_STATUS, &a, 32);
            let j = new.len();
            o[j] = B::ite(&act, &s, &o[j]);
        }
    }
    Ok(out)
}

fn op_id(name: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in name.bytes() {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    h
}
