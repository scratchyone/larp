//! Edge-case, bit-exactness, DXIL-interpreter, and optimizer tests for
//! `NATIVE_16BIT` (`half` / `i16`, SM 6.2+ `Native16BitOps`).

use super::interp::run;
use super::opt::{BIT_ALG, DEAD, FOLD};
use super::{Attr, Bin, Cast, Module, Op, Term, pred};

const NAN32: u32 = 0x7FFF_FFFF;
const NAN16: u16 = 0x7FFF;

fn h32(x: f32) -> f32 {
    if x.is_nan() { f32::from_bits(NAN32) } else { x }
}

fn widen16(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let e = u32::from((h >> 10) & 0x1F);
    let m = u32::from(h & 0x3FF);
    let bits = match (e, m) {
        (0, 0) => sign,
        (0, _) => {
            let shift = m.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | ((m << (shift + 13)) & 0x7F_FFFF)
        }
        (31, 0) => sign | 0x7F80_0000,
        (31, _) => sign | 0x7FC0_0000 | (m << 13),
        _ => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

fn narrow_rne(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = (x >> 16) & 0x8000;
    let abs = x & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return (sign | 0x7E00 | ((x >> 13) & 0x3FF)) as u16;
    }
    if abs >= 0x4780_0000 {
        return (sign | 0x7C00) as u16;
    }
    let val = f64::from(f32::from_bits(abs));
    if val == 0.0 {
        return sign as u16;
    }
    let e = if val < 2f64.powi(-14) { -14 } else { val.log2().floor() as i32 };
    let e = if 2f64.powi(e) > val {
        e - 1
    } else if 2f64.powi(e + 1) <= val {
        e + 1
    } else {
        e
    };
    let e = e.max(-14);
    let q = 2f64.powi(e - 10);
    let n = val / q;
    let mut r = n.floor();
    let frac = n - r;
    if frac > 0.5 || (frac == 0.5 && r % 2.0 == 1.0) {
        r += 1.0;
    }
    let v = r * q;
    if v >= 65520.0 {
        return (sign | 0x7C00) as u16;
    }
    let bits = if v < 2f64.powi(-14) {
        (v / 2f64.powi(-24)) as u32
    } else {
        let e = v.log2().floor() as i32;
        let e = if 2f64.powi(e) > v {
            e - 1
        } else if 2f64.powi(e + 1) <= v {
            e + 1
        } else {
            e
        };
        let m = (v / 2f64.powi(e - 10)) as u32 - 1024;
        (((e + 15) as u32) << 10) | m
    };
    (sign | bits) as u16
}

fn f16_round_exact(x: f64) -> u16 {
    if x.is_nan() {
        return NAN16;
    }
    let sign = if x.is_sign_negative() { 0x8000u16 } else { 0 };
    let a = x.abs();
    if a.is_infinite() {
        return sign | 0x7C00;
    }
    if a == 0.0 {
        return sign;
    }
    let e = if a < 2f64.powi(-14) { -14 } else { a.log2().floor() as i32 };
    let e = if 2f64.powi(e) > a {
        e - 1
    } else if 2f64.powi(e + 1) <= a {
        e + 1
    } else {
        e
    };
    let e = e.max(-14);
    let q = 2f64.powi(e - 10);
    let n = a / q;
    let mut r = n.floor();
    let frac = n - r;
    if frac > 0.5 || (frac == 0.5 && r % 2.0 == 1.0) {
        r += 1.0;
    }
    let v = r * q;
    if v >= 65520.0 || v.is_infinite() {
        return sign | 0x7C00;
    }
    let bits = if v < 2f64.powi(-14) {
        (v / 2f64.powi(-24)) as u16
    } else {
        let e = v.log2().floor() as i32;
        let e = if 2f64.powi(e) > v {
            e - 1
        } else if 2f64.powi(e + 1) <= v {
            e + 1
        } else {
            e
        };
        let m = (v / 2f64.powi(e - 10)) as u16 - 1024;
        (((e + 15) as u16) << 10) | m
    };
    sign | bits
}

fn critical_f16_values() -> Vec<u16> {
    let mut vals = vec![
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // +min subnormal
        0x8001, // -min subnormal
        0x0002,
        0x01FF,
        0x03FF, // +max subnormal
        0x83FF, // -max subnormal
        0x0400, // +min normal
        0x8400, // -min normal
        0x3400, // 0.25
        0x3800, // 0.5
        0xB800, // -0.5
        0x3BFF, // 1.0 - eps
        0x3C00, // +1.0
        0xBC00, // -1.0
        0x3C01, // 1.0 + eps
        0x4000, // 2.0
        0xC000, // -2.0
        0x4400, // 4.0
        0x7BFF, // +max finite (65504)
        0xFBFF, // -max finite (-65504)
        0x7C00, // +Inf
        0xFC00, // -Inf
        0x7C01, // +sNaN
        0x7E00, // +qNaN
        0x7FFF, // canonical NVIDIA qNaN
        0xFC01, // -sNaN
        0xFE00, // -qNaN
        0xFFFF, // -qNaN all ones
    ];
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    for _ in 0..226 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        vals.push(rng as u16);
    }
    vals
}

#[test]
fn native_f16_ops_match_f32_emulation_on_all_edge_cases() {
    let vals = critical_f16_values();
    let max_min32 = |max: bool, a: f32, b: f32| -> f32 {
        let (ia, ib) = (a.to_bits(), b.to_bits());
        if (ia | ib) & 0x7FFF_FFFF == 0 {
            return f32::from_bits(if max { ia & ib } else { ia | ib });
        }
        h32(if a.is_nan() {
            b
        } else if b.is_nan() {
            a
        } else if max {
            a.max(b)
        } else {
            a.min(b)
        })
    };
    let max_min16 = |max: bool, a: u16, b: u16| -> u16 {
        if (a | b) & 0x7FFF == 0 {
            return if max { a & b } else { a | b };
        }
        let (x, y) = (f64::from(widen16(a)), f64::from(widen16(b)));
        if x.is_nan() && y.is_nan() {
            NAN16
        } else if x.is_nan() {
            b
        } else if y.is_nan() || (x > y) == max {
            a
        } else {
            b
        }
    };
    let sat16 = |h: u16| -> u16 {
        let x = f64::from(widen16(h));
        if x.is_nan() || x <= 0.0 {
            0
        } else {
            f16_round_exact(x.min(1.0))
        }
    };
    let sat32 = |x: f32| -> f32 {
        if x.is_nan() || x <= 0.0 { 0.0 } else { x.min(1.0) }
    };

    // 1. Exhaustive unary roundings (all 65,536 u16 bit patterns x clamp)
    for a in 0..=u16::MAX {
        let fa = widen16(a);
        let da = f64::from(fa);
        for op in 0..4 {
            let e_base = h32(match op {
                0 => fa.trunc(),
                1 => fa.floor(),
                2 => fa.ceil(),
                _ => fa.round_ties_even(),
            });
            let n_base = f16_round_exact(match op {
                0 => da.trunc(),
                1 => da.floor(),
                2 => da.ceil(),
                _ => da.round_ties_even(),
            });
            for clamp in [false, true] {
                let ef = if clamp { sat32(e_base) } else { e_base };
                let nh = if clamp { sat16(n_base) } else { n_base };
                assert_eq!(
                    narrow_rne(ef),
                    nh,
                    "unary op={op} a={a:#06x} clamp={clamp}"
                );
            }
        }
    }

    // 2. Binary ops across all critical x random pairs (add, sub, mul, max, min)
    for &a in &vals {
        let (fa, da) = (widen16(a), f64::from(widen16(a)));
        for &b in &vals {
            let (fb, db) = (widen16(b), f64::from(widen16(b)));
            // mul without clamp/omod
            assert_eq!(
                narrow_rne(h32(fa * fb)),
                f16_round_exact(da * db),
                "mul a={a:#06x} b={b:#06x}"
            );
            // add, sub, max, min with and without clamp (omod != 0 stays on f32 path)
            for op in 0..4 {
                let e_base = match op {
                    0 => h32(fa + fb),
                    1 => h32(fa - fb),
                    2 => max_min32(true, fa, fb),
                    _ => max_min32(false, fa, fb),
                };
                let n_base = match op {
                    0 => f16_round_exact(da + db),
                    1 => f16_round_exact(da - db),
                    2 => max_min16(true, a, b),
                    _ => max_min16(false, a, b),
                };
                let norm = |h: u16| if (h & 0x7FFF) > 0x7C00 { NAN16 } else { h };
                for clamp in [false, true] {
                    let ef = if clamp { sat32(e_base) } else { e_base };
                    let nh = if clamp { sat16(n_base) } else { n_base };
                    let (er, nr) = if op >= 2 && !clamp {
                        (norm(narrow_rne(ef)), norm(nh))
                    } else {
                        (narrow_rne(ef), nh)
                    };
                    assert_eq!(
                        er, nr,
                        "binary op={op} a={a:#06x} b={b:#06x} clamp={clamp}"
                    );
                }
            }
        }
    }
}

#[test]
fn native_i16_ops_and_opt_folds_match_i32_emulation() {
    let build = |native: bool| {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let i16t = m.int(16);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let bin16_ty = m.func_ty(i16t, vec![i32t, i16t, i16t]);
        let bin16_fn = m.function("dx.op.binary.i16", bin16_ty, Some(Attr::ReadNone), false);
        let tert16_ty = m.func_ty(i16t, vec![i32t, i16t, i16t, i16t]);
        let tert16_fn = m.function("dx.op.tertiary.i16", tert16_ty, Some(Attr::ReadNone), false);
        let out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t, i32t]);
        let out_fn = m.function("dx.op.rawBufferStore.i32", out_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let (k0, k1, k2, k15, k16, k93, kmask) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(15),
            m.i32(16),
            m.i32(93),
            m.i32(0xFFFF),
        );
        let raw_a = m.call(b, tid_fn, vec![k93, k0]);
        let raw_b = m.call(b, tid_fn, vec![k93, k1]);
        let raw_c = m.call(b, tid_fn, vec![k93, k2]);

        let out = if native {
            let a = m.cast(b, Cast::Trunc, raw_a, i16t);
            let bv = m.cast(b, Cast::Trunc, raw_b, i16t);
            let cv = m.cast(b, Cast::Trunc, raw_c, i16t);
            let k48 = m.i32(48);
            let k15_16 = m.i16(15);
            let k37 = m.i32(37);
            let k40 = m.i32(40);
            let sum = m.bin(b, Bin::Add, a, bv);
            let mad = m.call(b, tert16_fn, vec![k48, sum, bv, cv]);
            let sh = m.bin(b, Bin::And, a, k15_16);
            let ash = m.bin(b, Bin::AShr, mad, sh);
            let smax = m.call(b, bin16_fn, vec![k37, ash, cv]);
            let umin = m.call(b, bin16_fn, vec![k40, smax, bv]);
            m.cast(b, Cast::ZExt, umin, i32t)
        } else {
            let a = m.bin(b, Bin::And, raw_a, kmask);
            let bv = m.bin(b, Bin::And, raw_b, kmask);
            let cv = m.bin(b, Bin::And, raw_c, kmask);
            let sext = |m: &mut Module, x| {
                let t = m.bin(b, Bin::Shl, x, k16);
                m.bin(b, Bin::AShr, t, k16)
            };
            let sum = m.bin(b, Bin::Add, a, bv);
            let sum = m.bin(b, Bin::And, sum, kmask);
            let p = m.bin(b, Bin::Mul, sum, bv);
            let mad = m.bin(b, Bin::Add, p, cv);
            let mad = m.bin(b, Bin::And, mad, kmask);
            let sh = m.bin(b, Bin::And, a, k15);
            let mad_s = sext(&mut m, mad);
            let ash = m.bin(b, Bin::AShr, mad_s, sh);
            let ash = m.bin(b, Bin::And, ash, kmask);
            let ash_s = sext(&mut m, ash);
            let c_s = sext(&mut m, cv);
            let gt = m.cmp(b, pred::SGT, ash_s, c_s);
            let smax = m.select(b, gt, ash_s, c_s);
            let smax = m.bin(b, Bin::And, smax, kmask);
            let lt = m.cmp(b, pred::IULT, smax, bv);
            let umin = m.select(b, lt, smax, bv);
            m.bin(b, Bin::And, umin, kmask)
        };
        m.call(b, out_fn, vec![k0, k0, k0, k0, out]);
        m.terminate(b, Term::Ret);
        m
    };

    let mut emu = build(false);
    let mut nat = build(true);
    emu.optimise(DEAD | FOLD | BIT_ALG);
    nat.optimise(DEAD | FOLD | BIT_ALG);
    assert!(!emu.usage().native_16bit);
    assert!(nat.usage().native_16bit);
    for seed in 0..128 {
        assert_eq!(
            run(&emu, seed, 200).effects,
            run(&nat, seed, 200).effects,
            "i16 native vs emulated mismatch on seed {seed}"
        );
    }
}

#[test]
fn native_umin_survives_elision_of_redundant_wide_clamp() {
    let mut m = Module::default();
    let (void, i16t, i32t) = (m.void(), m.int(16), m.int(32));
    let main = m.func_ty(void, vec![]);
    m.function("main", main, None, true);
    let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
    let tid = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
    let narrow_ty = m.func_ty(i16t, vec![i32t, i16t, i16t]);
    let narrow = m.function("dx.op.binary.i16", narrow_ty, Some(Attr::ReadNone), false);
    let wide_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
    let wide = m.function("dx.op.binary.i32", wide_ty, Some(Attr::ReadNone), false);
    let store_ty = m.func_ty(void, vec![i32t; 5]);
    let store = m.function("dx.op.rawBufferStore.i32", store_ty, Some(Attr::NoUnwind), false);
    let b = m.new_block();
    let (zero, op, id, bound, guard) = (m.i32(0), m.i32(40), m.i32(93), m.i16(127), m.i32(0x7fff_ffc0));
    let x = m.call(b, tid, vec![id, zero]);
    let low = m.cast(b, Cast::Trunc, x, i16t);
    let limited = m.call(b, narrow, vec![op, low, bound]);
    let extended = m.cast(b, Cast::ZExt, limited, i32t);
    let clamped = m.call(b, wide, vec![op, extended, guard]);
    m.call(b, store, vec![zero, zero, zero, zero, clamped]);
    m.terminate(b, Term::Ret);

    let expected: Vec<_> = (0..128).map(|seed| run(&m, seed, 100).effects).collect();
    m.optimise(super::opt::ALL);
    assert!(m.usage().native_16bit);
    assert!(m.funcs.iter().any(|f| f.name == "dx.op.binary.i16"));
    assert!(!m.funcs.iter().any(|f| f.name == "dx.op.binary.i32"));
    for (seed, effects) in expected.into_iter().enumerate() {
        assert_eq!(run(&m, seed as u64, 100).effects, effects, "seed {seed}");
    }
}

#[test]
fn opt_folds_native16_bitcasts_compares_pack_unpack_and_usage() {
    let mut m = Module::default();
    let void = m.void();
    let i1t = m.int(1);
    let i16t = m.int(16);
    let i32t = m.int(32);
    let f16t = m.half();
    let main_ty = m.func_ty(void, vec![]);
    m.function("main", main_ty, None, true);
    let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
    let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
    let sink_ty = m.func_ty(void, vec![f16t, i16t, i1t, i16t, i16t]);
    let sink = m.function("test.sink", sink_ty, None, false);

    let b = m.new_block();
    let (k0, k1, k16, k93) = (m.i32(0), m.i32(1), m.i32(16), m.i32(93));
    let raw0 = m.call(b, tid_fn, vec![k93, k0]);
    let raw1 = m.call(b, tid_fn, vec![k93, k1]);
    let lo = m.cast(b, Cast::Trunc, raw0, i16t);
    let hi = m.cast(b, Cast::Trunc, raw1, i16t);
    // Pack lo and hi into i32, then unpack back -> must fold directly to lo / hi.
    let lo32 = m.cast(b, Cast::ZExt, lo, i32t);
    let hi32 = m.cast(b, Cast::ZExt, hi, i32t);
    let hi_sh = m.bin(b, Bin::Shl, hi32, k16);
    let packed = m.bin(b, Bin::Or, lo32, hi_sh);
    let unpack_lo = m.cast(b, Cast::Trunc, packed, i16t);
    let shifted_hi = m.bin(b, Bin::LShr, packed, k16);
    let unpack_hi = m.cast(b, Cast::Trunc, shifted_hi, i16t);

    let ki_one = m.i16(0x3C00);
    let kf_two = m.f16(0x4000);
    let kf_sub = m.f16(0x0001);
    let kf_one = m.f16(0x3C00);
    let h_from_i = m.cast(b, Cast::Bitcast, ki_one, f16t);
    let i_from_h = m.cast(b, Cast::Bitcast, kf_two, i16t);
    let lt = m.cmp(b, pred::OLT, kf_sub, kf_one);
    m.call(b, sink, vec![h_from_i, i_from_h, lt, unpack_lo, unpack_hi]);
    m.terminate(b, Term::Ret);

    m.optimise(FOLD | DEAD);
    assert!(m.usage().native_16bit);
    let sink_call = m.blocks[b]
        .body
        .iter()
        .copied()
        .find(|&i| matches!(&m.insts[i as usize].op, Op::Call(_, args) if args.len() == 5))
        .expect("sink call");
    let Op::Call(_, args) = m.insts[sink_call as usize].op.clone() else {
        unreachable!();
    };
    assert_eq!(args[0], m.f16(0x3C00));
    assert_eq!(args[1], m.i16(0x4000));
    assert_eq!(args[2], m.bool(true));
    assert_eq!(args[3], lo, "Trunc(pack(lo, hi)) should fold to lo");
    assert_eq!(args[4], hi, "Trunc(LShr(pack(lo, hi), 16)) should fold to hi");

    // Verify usage clears when dead 16-bit code is removed.
    let mut m2 = Module::default();
    let void2 = m2.void();
    let main_ty2 = m2.func_ty(void2, vec![]);
    m2.function("main", main_ty2, None, true);
    let b2 = m2.new_block();
    let a = m2.f16(0x3C00);
    let c = m2.f16(0x4000);
    let _dead = m2.bin(b2, Bin::Add, a, c);
    m2.terminate(b2, Term::Ret);
    assert!(m2.usage().native_16bit);
    m2.optimise(DEAD);
    assert!(!m2.usage().native_16bit);
}

#[test]
fn synthetic_native16_and_bfe_container_sets_sfi0_and_validates() {
    use crate::emit::shader::Shader;
    use crate::{Container, FourCC};

    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    let b = s.entry;
    let i16t = s.m.int(16);
    let f16t = s.m.half();
    let i32t = s.t.i32;
    let f32t = s.t.f32;
    let void = s.t.void;

    let k0 = s.m.i32(0);
    let k1 = s.m.i32(1);
    let k2 = s.m.i32(2);
    let k4 = s.m.i32(4);
    let k8 = s.m.i32(8);
    let k15 = s.m.i16(15);

    let tid0 = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
    let tid1 = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[k1]);
    let tid2 = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[k2]);

    // Exercise Ubfe (52) and Ibfe (51)
    let ub = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 52, &[k8, k4, tid0]);
    let ib = s.op(b, "tertiary.i32", Attr::ReadNone, i32t, 51, &[k8, k4, tid1]);

    // Exercise native i16 ops: binary.i16 (37, 38, 39, 40), tertiary.i16 (48, 49), shifts, cmp
    let a16 = s.m.cast(b, Cast::Trunc, ub, i16t);
    let b16 = s.m.cast(b, Cast::Trunc, ib, i16t);
    let c16 = s.m.cast(b, Cast::Trunc, tid2, i16t);
    let imax = s.op(b, "binary.i16", Attr::ReadNone, i16t, 37, &[a16, b16]);
    let imin = s.op(b, "binary.i16", Attr::ReadNone, i16t, 38, &[imax, c16]);
    let umax = s.op(b, "binary.i16", Attr::ReadNone, i16t, 39, &[imin, a16]);
    let umin = s.op(b, "binary.i16", Attr::ReadNone, i16t, 40, &[umax, b16]);
    let imad = s.op(b, "tertiary.i16", Attr::ReadNone, i16t, 48, &[umin, a16, b16]);
    let umad = s.op(b, "tertiary.i16", Attr::ReadNone, i16t, 49, &[imad, c16, a16]);
    let sh = s.m.bin(b, Bin::And, a16, k15);
    let ash = s.m.bin(b, Bin::AShr, umad, sh);
    let lt16 = s.m.cmp(b, pred::SLT, ash, b16);
    let pick16 = s.m.select(b, lt16, ash, c16);

    // Exercise native half ops: unary.f16 (6, 7, 26, 27, 28, 29), binary.f16 (35, 36), tertiary.f16 (46), fpext
    let ha = s.m.cast(b, Cast::Bitcast, pick16, f16t);
    let hb = s.m.cast(b, Cast::Bitcast, b16, f16t);
    let hc = s.m.cast(b, Cast::Bitcast, c16, f16t);
    let hfma = s.op(b, "tertiary.f16", Attr::ReadNone, f16t, 46, &[ha, hb, hc]);
    let hadd = s.m.bin(b, Bin::Add, hfma, ha);
    let hmul = s.m.bin(b, Bin::Mul, hadd, hb);
    let hmax = s.op(b, "binary.f16", Attr::ReadNone, f16t, 35, &[hmul, hc]);
    let hmin = s.op(b, "binary.f16", Attr::ReadNone, f16t, 36, &[hmax, ha]);
    let habs = s.op(b, "unary.f16", Attr::ReadNone, f16t, 6, &[hmin]);
    let hsat = s.op(b, "unary.f16", Attr::ReadNone, f16t, 7, &[habs]);
    let hrnd = s.op(b, "unary.f16", Attr::ReadNone, f16t, 26, &[hsat]);
    let hflr = s.op(b, "unary.f16", Attr::ReadNone, f16t, 27, &[hrnd]);
    let hcil = s.op(b, "unary.f16", Attr::ReadNone, f16t, 28, &[hflr]);
    let htrn = s.op(b, "unary.f16", Attr::ReadNone, f16t, 29, &[hcil]);
    let widened = s.m.cast(b, Cast::FpExt, htrn, f32t);

    // Store to a root raw UAV so DCE keeps the entire chain live
    let uav = s.root_uav_handle(0);
    let undef = s.m.undef(f32t);
    let undef_i32 = s.m.undef(i32t);
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.f32",
        Attr::NoUnwind,
        void,
        140,
        &[uav, k0, undef_i32, widened, undef, undef, undef, mask, align],
    );
    s.m.terminate(b, Term::Ret);

    let dxil = s.finish();
    let parsed = Container::parse(&dxil).expect("valid DXBC container");
    let sfi0 = parsed.part(FourCC(*b"SFI0")).expect("SFI0 part");
    let features = u64::from_le_bytes(sfi0.data[..8].try_into().unwrap());
    assert_ne!(
        features & 0x4_0000,
        0,
        "SFI0 Native16BitOps (0x4_0000) must be set"
    );
    if let Ok(path) = std::env::var("LARP_DXV_SMOKE_OUT") {
        std::fs::write(&path, &dxil).expect("write smoke dxil");
    }
}
