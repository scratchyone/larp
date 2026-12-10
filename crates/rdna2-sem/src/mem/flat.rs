// SPDX-License-Identifier: GPL-3.0-or-later
//! GLOBAL loads, stores and atomics (guide chapter 9). FLAT (aperture routing)
//! and SCRATCH (swizzled private memory) are not defined here.

use super::{Atomic, MemState, Unsupported, WaveIn, join};
use crate::bv::Bv;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FlatFields {
    /// 12-bit signed byte offset.
    pub offset: i16,
    /// Whether SADDR names an SGPR pair (not NULL / 0x7f).
    pub saddr: bool,
    pub glc: bool,
    pub slc: bool,
    pub dlc: bool,
    /// Load to LDS (not modelled).
    pub lds: bool,
}

#[derive(Debug, Clone)]
pub struct FlatLane<B: Bv> {
    /// ADDR: 2 dwords (64-bit address) without SADDR, 1 (32-bit offset) with it.
    pub vaddr: Vec<B>,
    /// DATA dwords (stores, atomics).
    pub vdata: Vec<B>,
    /// Old VDST dwords (loads, atomics with GLC).
    pub vdst: Vec<B>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Load {
        n: u32,
        signed: bool,
        half: Option<u32>,
    },
    Store {
        n: u32,
        half: Option<u32>,
    },
    Atomic {
        op: Atomic,
        x2: bool,
    },
}

fn kind(name: &str) -> Option<Kind> {
    let rest = name.strip_prefix("global_")?;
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
    let s = rest.strip_prefix("atomic_")?;
    let (s, x2) = match s.strip_suffix("_x2") {
        Some(t) => (t, true),
        None => (s, false),
    };
    let op = Atomic::parse(s)?;
    if op == Atomic::Rsub || (x2 && op == Atomic::Csub) {
        return None;
    }
    Some(Kind::Atomic { op, x2 })
}

pub fn names() -> Vec<String> {
    let mut v = Vec::new();
    for s in [
        "ubyte", "sbyte", "ushort", "sshort", "dword", "dwordx2", "dwordx3", "dwordx4",
    ] {
        v.push(format!("global_load_{s}"));
    }
    for s in [
        "ubyte_d16",
        "ubyte_d16_hi",
        "sbyte_d16",
        "sbyte_d16_hi",
        "short_d16",
        "short_d16_hi",
    ] {
        v.push(format!("global_load_{s}"));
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
        v.push(format!("global_store_{s}"));
    }
    for a in [
        "swap", "cmpswap", "add", "sub", "csub", "smin", "umin", "smax", "umax", "and", "or",
        "xor", "inc", "dec",
    ] {
        v.push(format!("global_atomic_{a}"));
        if a != "csub" {
            v.push(format!("global_atomic_{a}_x2"));
        }
    }
    debug_assert!(v.iter().all(|n| kind(n).is_some()));
    v
}

/// (ADDR, DATA, VDST) dwords the instruction names.
pub fn shape(name: &str, f: &FlatFields) -> Option<(usize, usize, usize)> {
    let a = if f.saddr { 1 } else { 2 };
    Some(match kind(name)? {
        Kind::Load { n, .. } => (a, 0, (n / 4).max(1) as usize),
        Kind::Store { n, .. } => (a, (n / 4).max(1) as usize, 0),
        Kind::Atomic { op, x2 } => {
            let dw = 1 + usize::from(x2);
            (
                a,
                dw * (1 + usize::from(op == Atomic::CmpSwap)),
                if f.glc { dw } else { 0 },
            )
        }
    })
}

/// The 64-bit address: VGPR pair + offset, or SGPR pair + VGPR offset + offset.
pub fn address<B: Bv>(f: &FlatFields, saddr: Option<&[B; 2]>, vaddr: &[B]) -> B {
    let off = B::lit(64, f.offset as i64 as u128 & crate::bv::mask(64));
    match (f.saddr, saddr) {
        (true, Some(s)) => s[1].concat(&s[0]).add(&vaddr[0].zext(64)).add(&off),
        _ => vaddr[1].concat(&vaddr[0]).add(&off),
    }
}

/// Executes one GLOBAL instruction; returns each lane's new VDST dwords.
pub fn global<B: Bv>(
    st: &mut MemState<B>,
    w: &WaveIn<B>,
    name: &'static str,
    f: &FlatFields,
    saddr: Option<&[B; 2]>,
    lanes: &[FlatLane<B>],
) -> Result<Vec<Vec<B>>, Unsupported> {
    let k = kind(name).ok_or(Unsupported("unknown global opcode"))?;
    if f.lds {
        return Err(Unsupported("global load to LDS"));
    }
    if f.saddr != saddr.is_some() {
        return Err(Unsupported("saddr flag and value disagree"));
    }
    assert_eq!(lanes.len(), w.lanes as usize);
    let mut out: Vec<Vec<B>> = lanes.iter().map(|l| l.vdst.clone()).collect();
    for lane in st.order(w.lanes) {
        let l = &lanes[lane as usize];
        let act = w.active(lane);
        let a = address(f, saddr, &l.vaddr);
        let o = &mut out[lane as usize];
        match k {
            Kind::Load { n, signed, half } => {
                if n <= 2 {
                    let m = st.global.read(&st.align(&a, n), n);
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
                } else {
                    for j in 0..n / 4 {
                        let m = st.global.read(&st.align(&a.addi(4 * j as u128), 4), 4);
                        o[j as usize] = B::ite(&act, &m, &o[j as usize]);
                    }
                }
            }
            Kind::Store { n, half } => {
                if n <= 2 {
                    let h = half.unwrap();
                    let d = l.vdata[0].extract(16 * h + 8 * n - 1, 16 * h);
                    let addr = st.align(&a, n);
                    st.write_global(name, lane, &act, &addr, &d);
                } else {
                    for j in 0..n / 4 {
                        let addr = st.align(&a.addi(4 * j as u128), 4);
                        st.write_global(name, lane, &act, &addr, &l.vdata[j as usize]);
                    }
                }
            }
            Kind::Atomic { op, x2 } => {
                let n = if x2 { 8 } else { 4 };
                let dw = (n / 4) as usize;
                let addr = st.align(&a, n);
                let old = st.global.read(&addr, n);
                let data = join(&l.vdata[..dw]);
                let cmp = (op == Atomic::CmpSwap).then(|| join(&l.vdata[dw..2 * dw]));
                let new = op.apply(&old, &data, cmp.as_ref());
                st.write_global(name, lane, &act, &addr, &new);
                if f.glc {
                    for j in 0..dw {
                        o[j] = B::ite(&act, &old.extract(32 * j as u32 + 31, 32 * j as u32), &o[j]);
                    }
                }
            }
        }
    }
    Ok(out)
}
