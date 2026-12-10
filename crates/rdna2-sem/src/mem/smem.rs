// SPDX-License-Identifier: GPL-3.0-or-later
//! Scalar memory loads (guide chapter 7).

use super::{MemState, SmemOob, Unsupported};
use crate::bv::Bv;

fn count(name: &str) -> Option<(bool, u32)> {
    let (buf, rest) = match name.strip_prefix("s_buffer_load_") {
        Some(r) => (true, r),
        None => (false, name.strip_prefix("s_load_")?),
    };
    let n = match rest {
        "dword" => 1,
        "dwordx2" => 2,
        "dwordx4" => 4,
        "dwordx8" => 8,
        "dwordx16" => 16,
        _ => return None,
    };
    Some((buf, n))
}

pub fn names() -> Vec<String> {
    let mut v = Vec::new();
    for p in ["s_load_", "s_buffer_load_"] {
        for s in ["dword", "dwordx2", "dwordx4", "dwordx8", "dwordx16"] {
            v.push(format!("{p}{s}"));
        }
    }
    v
}

/// The byte address of dword `i` of an SMEM load, and whether it is out of range.
///
/// `s_load`: (SGPR pair + offset) & ~3. `s_buffer_load`: (V#.base + offset) & ~3,
/// range-checked per [`SmemOob`]. `offset` is the instruction's signed 21-bit
/// offset plus `soffset` (an SGPR or M0, unsigned; pass 0 for none), 32 bits wide,
/// then extended: the immediate sign-extends, the SGPR zero-extends.
pub fn address<B: Bv>(
    buf: bool,
    base: &[B],
    inst_offset: i32,
    soffset: &B,
    i: u32,
    p: SmemOob,
) -> (B, B) {
    let w = 64;
    let imm = B::lit(w, inst_offset as i64 as u128 & crate::bv::mask(w));
    let off = imm.add(&soffset.zext(w));
    let base64 = if buf {
        base[1].extract(15, 0).concat(&base[0]).zext(w)
    } else {
        base[1].concat(&base[0])
    };
    let a = base64
        .add(&off)
        .andi(!3u128 & crate::bv::mask(w))
        .addi(4 * i as u128);
    if !buf {
        return (a, B::f());
    }
    let oob = match p {
        SmemOob::Unchecked => B::f(),
        SmemOob::ZeroPastLimit => {
            let stride = base[1].extract(29, 16).zext(w);
            let nr = base[2].zext(w);
            let limit = B::ite(&stride.is_zero(), &nr, &nr.mul(&stride));
            let o = off.andi(!3u128 & crate::bv::mask(w)).addi(4 * i as u128);
            o.uge(&limit)
        }
    };
    (a, oob)
}

/// Executes `s_load_dword*` / `s_buffer_load_dword*`: `base` is the SBASE SGPR
/// pair (2 values) or the V# (4 values); returns the new SDATA dwords.
pub fn smem<B: Bv>(
    st: &MemState<B>,
    name: &str,
    base: &[B],
    inst_offset: i32,
    soffset: &B,
) -> Result<Vec<B>, Unsupported> {
    let (buf, n) = count(name).ok_or(Unsupported("unknown SMEM opcode"))?;
    assert_eq!(base.len(), if buf { 4 } else { 2 });
    Ok((0..n)
        .map(|i| {
            let (a, oob) = address(buf, base, inst_offset, soffset, i, st.policy.smem_oob);
            B::ite(&oob, &B::zero(32), &st.global.read(&a, 4))
        })
        .collect())
}
