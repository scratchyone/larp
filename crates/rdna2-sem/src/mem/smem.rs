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
/// Measured on gfx1030 (Leonida tests/semantic/test_scalar_mem_smem.py,
/// SmemHardwareRuleTests), refining the guide's "two LSBs ignored": the base,
/// `soffset` and the immediate each lose their two low bits before they are added:
/// `off = (soffset & ~3) + (imm & ~3)`, dword `i` at `(base & ~3) + off + 4i` (64-bit;
/// the immediate is a signed 21-bit value, `soffset` unsigned; pass 0 for none).
/// `s_buffer_load` dword `i` is out of range (reads 0, nothing read) when
/// `off + 4i + 4 > limit`, `limit` = num_records × stride, or num_records when the
/// stride is 0 ([`SmemOob::ZeroPastLimit`]).
pub fn address<B: Bv>(
    buf: bool,
    base: &[B],
    inst_offset: i32,
    soffset: &B,
    i: u32,
    p: SmemOob,
) -> (B, B) {
    let w = 64;
    let m = !3u128 & crate::bv::mask(w);
    let imm = B::lit(w, (inst_offset as i64 as u128) & m);
    let off = imm.add(&soffset.zext(w).andi(m));
    let base64 = if buf {
        base[1].extract(15, 0).concat(&base[0]).zext(w)
    } else {
        base[1].concat(&base[0])
    };
    let a = base64.andi(m).add(&off).addi(4 * i as u128);
    if !buf {
        return (a, B::f());
    }
    let oob = match p {
        SmemOob::Unchecked => B::f(),
        SmemOob::ZeroPastLimit => {
            let stride = base[1].extract(29, 16).zext(w);
            let nr = base[2].zext(w);
            let limit = B::ite(&stride.is_zero(), &nr, &nr.mul(&stride));
            off.addi(4 * i as u128 + 4).ugt(&limit)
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
