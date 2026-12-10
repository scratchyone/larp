// SPDX-License-Identifier: GPL-3.0-or-later
//! LDS indexed loads, stores and atomics (guide chapter 10, section 12.13). The
//! lane-permute DS opcodes (ds_swizzle, ds_permute, ds_bpermute) touch no memory
//! and belong to the wave layer.

use super::{Atomic, LdsBound, MemState, Unsupported, WaveIn, join};
use crate::bv::Bv;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DsFields {
    pub offset0: u8,
    pub offset1: u8,
    /// GDS (not modelled).
    pub gds: bool,
}

#[derive(Debug, Clone)]
pub struct DsLane<B: Bv> {
    /// ADDR VGPR (byte address).
    pub addr: B,
    /// DATA0 / DATA1 dwords (1 or 2 each by the data size).
    pub data0: Vec<B>,
    pub data1: Vec<B>,
    /// Old VDST dwords.
    pub vdst: Vec<B>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Read {
        n: u32,
        signed: bool,
        half: Option<u32>,
    },
    Read2 {
        n: u32,
        st64: bool,
    },
    Write {
        n: u32,
        half: u32,
    },
    Write2 {
        n: u32,
        st64: bool,
    },
    Atomic {
        op: Atomic,
        n: u32,
        rtn: bool,
    },
    Wrxchg2 {
        n: u32,
        st64: bool,
    },
}

fn kind(name: &str) -> Option<Kind> {
    let rest = name.strip_prefix("ds_")?;
    let size = |s: &str| -> Option<u32> {
        Some(match s {
            "b32" | "u32" | "i32" => 4,
            "b64" | "u64" | "i64" => 8,
            "b96" => 12,
            "b128" => 16,
            _ => return None,
        })
    };
    if let Some(s) = rest.strip_prefix("read2st64_") {
        return Some(Kind::Read2 {
            n: size(s).filter(|n| *n <= 8)?,
            st64: true,
        });
    }
    if let Some(s) = rest.strip_prefix("read2_") {
        return Some(Kind::Read2 {
            n: size(s).filter(|n| *n <= 8)?,
            st64: false,
        });
    }
    if let Some(s) = rest.strip_prefix("write2st64_") {
        return Some(Kind::Write2 {
            n: size(s).filter(|n| *n <= 8)?,
            st64: true,
        });
    }
    if let Some(s) = rest.strip_prefix("write2_") {
        return Some(Kind::Write2 {
            n: size(s).filter(|n| *n <= 8)?,
            st64: false,
        });
    }
    if let Some(s) = rest.strip_prefix("wrxchg2st64_rtn_") {
        return Some(Kind::Wrxchg2 {
            n: size(s).filter(|n| *n <= 8)?,
            st64: true,
        });
    }
    if let Some(s) = rest.strip_prefix("wrxchg2_rtn_") {
        return Some(Kind::Wrxchg2 {
            n: size(s).filter(|n| *n <= 8)?,
            st64: false,
        });
    }
    if let Some(s) = rest.strip_prefix("read_") {
        let (base, half) = match s.strip_suffix("_d16_hi") {
            Some(b) => (b, Some(1)),
            None => match s.strip_suffix("_d16") {
                Some(b) => (b, Some(0)),
                None => (s, None),
            },
        };
        let (n, signed) = match base {
            "u8" => (1, false),
            "i8" => (1, true),
            "u16" => (2, false),
            "i16" if half.is_none() => (2, true),
            "b32" | "b64" | "b96" | "b128" if half.is_none() => (size(base)?, false),
            _ => return None,
        };
        return Some(Kind::Read { n, signed, half });
    }
    if let Some(s) = rest.strip_prefix("write_") {
        return Some(match s {
            "b8" => Kind::Write { n: 1, half: 0 },
            "b8_d16_hi" => Kind::Write { n: 1, half: 1 },
            "b16" => Kind::Write { n: 2, half: 0 },
            "b16_d16_hi" => Kind::Write { n: 2, half: 1 },
            _ => Kind::Write {
                n: size(s)?,
                half: 0,
            },
        });
    }
    // Atomics: ds_<op>[_rtn]_<type>.
    let (body, ty) = rest.rsplit_once('_')?;
    let n = size(ty).filter(|n| *n <= 8)?;
    let (op, rtn) = match body.strip_suffix("_rtn") {
        Some(o) => (o, true),
        None => (body, false),
    };
    let signed = ty.starts_with('i');
    let op = match op {
        "min" if signed => Atomic::Smin,
        "max" if signed => Atomic::Smax,
        "min" => Atomic::Umin,
        "max" => Atomic::Umax,
        "wrxchg" if rtn => Atomic::Swap,
        "wrxchg" => return None,
        "cmpst" | "add" | "sub" | "rsub" | "inc" | "dec" | "and" | "or" | "xor" => {
            Atomic::parse(op)?
        }
        _ => return None,
    };
    let int_ok = match op {
        Atomic::Smin | Atomic::Smax => signed,
        Atomic::Umin
        | Atomic::Umax
        | Atomic::Add
        | Atomic::Sub
        | Atomic::Rsub
        | Atomic::Inc
        | Atomic::Dec => ty.starts_with('u'),
        _ => ty.starts_with('b'),
    };
    int_ok.then_some(Kind::Atomic { op, n, rtn })
}

pub fn names() -> Vec<String> {
    let mut v = Vec::new();
    for s in [
        "u8",
        "i8",
        "u16",
        "i16",
        "b32",
        "b64",
        "b96",
        "b128",
        "u8_d16",
        "u8_d16_hi",
        "i8_d16",
        "i8_d16_hi",
        "u16_d16",
        "u16_d16_hi",
    ] {
        v.push(format!("ds_read_{s}"));
    }
    for s in [
        "b8",
        "b8_d16_hi",
        "b16",
        "b16_d16_hi",
        "b32",
        "b64",
        "b96",
        "b128",
    ] {
        v.push(format!("ds_write_{s}"));
    }
    for p in [
        "read2_",
        "read2st64_",
        "write2_",
        "write2st64_",
        "wrxchg2_rtn_",
        "wrxchg2st64_rtn_",
    ] {
        for t in ["b32", "b64"] {
            v.push(format!("ds_{p}{t}"));
        }
    }
    for (op, t) in [
        ("add", "u"),
        ("sub", "u"),
        ("rsub", "u"),
        ("inc", "u"),
        ("dec", "u"),
        ("min", "i"),
        ("max", "i"),
        ("min", "u"),
        ("max", "u"),
        ("and", "b"),
        ("or", "b"),
        ("xor", "b"),
        ("cmpst", "b"),
    ] {
        for bits in ["32", "64"] {
            v.push(format!("ds_{op}_{t}{bits}"));
            v.push(format!("ds_{op}_rtn_{t}{bits}"));
        }
    }
    v.push("ds_wrxchg_rtn_b32".into());
    v.push("ds_wrxchg_rtn_b64".into());
    debug_assert!(
        v.iter().all(|n| kind(n).is_some()),
        "{:?}",
        v.iter().find(|n| kind(n).is_none())
    );
    v
}

/// (DATA0, DATA1, VDST) dwords the instruction names.
pub fn shape(name: &str) -> Option<(usize, usize, usize)> {
    let d = |n: u32| (n / 4).max(1) as usize;
    Some(match kind(name)? {
        Kind::Read { n, .. } => (0, 0, d(n)),
        Kind::Read2 { n, .. } => (0, 0, 2 * d(n)),
        Kind::Write { n, .. } => (d(n), 0, 0),
        Kind::Write2 { n, .. } => (d(n), d(n), 0),
        Kind::Wrxchg2 { n, .. } => (d(n), d(n), 2 * d(n)),
        Kind::Atomic { op, n, rtn } => (
            d(n),
            if op == Atomic::CmpSwap { d(n) } else { 0 },
            if rtn { d(n) } else { 0 },
        ),
    })
}

/// The byte address of a single-address access: ADDR + {offset1, offset0}.
pub fn address<B: Bv>(f: &DsFields, addr: &B) -> B {
    addr.addi(((f.offset1 as u128) << 8) | f.offset0 as u128)
}

/// The two addresses of a READ2/WRITE2/WRXCHG2: ADDR + offsetK × size (× 64).
pub fn address2<B: Bv>(f: &DsFields, addr: &B, n: u32, st64: bool) -> [B; 2] {
    let scale = n as u128 * if st64 { 64 } else { 1 };
    [
        addr.addi(f.offset0 as u128 * scale),
        addr.addi(f.offset1 as u128 * scale),
    ]
}

/// Whether an `n`-byte LDS access at `a` (after alignment) lies outside the
/// readable range ([`LdsBound`]).
pub fn out_of_range<B: Bv>(st: &MemState<B>, w: &WaveIn<B>, a: &B, n: u32) -> B {
    let end = a.zext(64).addi(n as u128);
    let size = B::lit(64, st.lds_size as u128);
    let limit = match st.policy.lds_bound {
        LdsBound::Size => size,
        LdsBound::SizeAndM0 => size.umin(&w.m0.zext(64)),
    };
    end.ugt(&limit)
}

/// Executes one DS instruction; returns each lane's new VDST dwords.
pub fn ds<B: Bv>(
    st: &mut MemState<B>,
    w: &WaveIn<B>,
    name: &'static str,
    f: &DsFields,
    lanes: &[DsLane<B>],
) -> Result<Vec<Vec<B>>, Unsupported> {
    let k = kind(name).ok_or(Unsupported("unknown DS opcode"))?;
    if f.gds {
        return Err(Unsupported("GDS"));
    }
    assert_eq!(lanes.len(), w.lanes as usize);
    let mut out: Vec<Vec<B>> = lanes.iter().map(|l| l.vdst.clone()).collect();
    for lane in st.order(w.lanes) {
        let l = &lanes[lane as usize];
        let act = w.active(lane);
        let read = |st: &MemState<B>, a: &B, n: u32| -> B {
            let a = st.align(a, n);
            B::ite(
                &out_of_range(st, w, &a, n),
                &B::zero(8 * n),
                &st.lds.read(&a, n),
            )
        };
        let write = |st: &mut MemState<B>, a: &B, d: &B| {
            let n = d.width() / 8;
            let a = st.align(a, n);
            let en = act.band(&out_of_range(st, w, &a, n).not());
            st.write_lds(name, lane, &en, &a, d);
        };
        let o = &mut out[lane as usize];
        let put = |o: &mut Vec<B>, v: &B| {
            for j in 0..v.width() / 32 {
                o[j as usize] = B::ite(&act, &v.extract(32 * j + 31, 32 * j), &o[j as usize]);
            }
        };
        match k {
            Kind::Read { n, signed, half } => {
                let m = read(st, &address(f, &l.addr), n);
                let v = match half {
                    None if n >= 4 => m,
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
                put(o, &v);
            }
            Kind::Read2 { n, st64 } => {
                let [a0, a1] = address2(f, &l.addr, n, st64);
                let v = read(st, &a1, n).concat(&read(st, &a0, n));
                put(o, &v);
            }
            Kind::Write { n, half } => {
                let d = if n <= 2 {
                    l.data0[0].extract(16 * half + 8 * n - 1, 16 * half)
                } else {
                    join(&l.data0)
                };
                write(st, &address(f, &l.addr), &d);
            }
            Kind::Write2 { n, st64 } => {
                let [a0, a1] = address2(f, &l.addr, n, st64);
                write(st, &a0, &join(&l.data0));
                if f.offset0 != f.offset1 {
                    write(st, &a1, &join(&l.data1));
                }
            }
            Kind::Wrxchg2 { n, st64 } => {
                let [a0, a1] = address2(f, &l.addr, n, st64);
                let r0 = read(st, &a0, n);
                write(st, &a0, &join(&l.data0));
                let r1 = read(st, &a1, n);
                write(st, &a1, &join(&l.data1));
                put(o, &r1.concat(&r0));
            }
            Kind::Atomic { op, n, rtn } => {
                let a = address(f, &l.addr);
                let old = read(st, &a, n);
                // DS cmpst: DATA0 is the compare value, DATA1 the new one (the
                // opposite of buffer_atomic_cmpswap).
                let (data, cmp) = if op == Atomic::CmpSwap {
                    (join(&l.data1), Some(join(&l.data0)))
                } else {
                    (join(&l.data0), None)
                };
                let new = op.apply(&old, &data, cmp.as_ref());
                write(st, &a, &new);
                if rtn {
                    put(o, &old);
                }
            }
        }
    }
    Ok(out)
}
