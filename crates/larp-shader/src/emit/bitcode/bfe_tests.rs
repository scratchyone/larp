//! Exhaustive bit-exact and DXIL-interpreter tests for `NATIVE_BFE`
//! (`dx.op.tertiary.i32` `Ubfe`=52 / `Ibfe`=51 vs emulated `bfe`).

use super::interp::run;
use super::opt::{BIT_ALG, DEAD, FOLD, WRAP};
use super::{Attr, Bin, Const, Module, Op, Term, V, pred};

/// Reference software model of `lower.rs::bfe(a, off, width, signed)`.
fn ref_bfe_emulated(a: u32, off: u32, width: u32, signed: bool) -> u32 {
    let off = off & 31;
    let shifted = if signed {
        ((a as i32) >> off) as u32
    } else {
        a >> off
    };
    let full = width >= 32;
    let w = width & 31;
    let mask = if full { u32::MAX } else { (1u32 << w).wrapping_sub(1) };
    let r = shifted & mask;
    if !signed {
        return r;
    }
    let left = (32u32.wrapping_sub(w)) & 31;
    let t = (((r << left) as i32) >> left) as u32;
    if full || w == 0 { r } else { t }
}

/// Exact DXIL `Ubfe` (52) / `Ibfe` (51) model matching D3D12 spec and `interp.rs`.
fn dxil_bfe(width: u32, offset: u32, value: u32, signed: bool) -> u32 {
    let w = width & 31;
    let o = offset & 31;
    if w == 0 {
        0
    } else if w + o < 32 {
        if signed {
            (((value as i32) << (32 - w - o)) >> (32 - w)) as u32
        } else {
            (value << (32 - w - o)) >> (32 - w)
        }
    } else if signed {
        ((value as i32) >> o) as u32
    } else {
        value >> o
    }
}

/// Exact model of `s_bfe_native` (constant or dynamic spec).
fn native_s_bfe(a: u32, spec: u32, signed: bool) -> u32 {
    let off = spec & 31;
    let width = (spec >> 16) & 0x7F;
    if width >= 32 {
        if signed {
            ((a as i32) >> off) as u32
        } else {
            a >> off
        }
    } else {
        dxil_bfe(width, off, a, signed)
    }
}

fn edge_and_random_inputs() -> Vec<u32> {
    let mut vals = vec![
        0,
        1,
        2,
        3,
        0x7F,
        0x80,
        0xFF,
        0x7FFF,
        0x8000,
        0xFFFF,
        0x7FFF_FFFF,
        0x8000_0000,
        0x8000_0001,
        0x7FFF_FFFE,
        0xFFFF_FFFE,
        0xFFFF_FFFF,
        0xAAAA_AAAA,
        0x5555_5555,
        0x00FF_00FF,
        0xFF00_FF00,
        0x1234_5678,
        0x8765_4321,
        0xDEAD_BEEF,
        0xCAFE_BABE,
    ];
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..64 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        vals.push(x as u32);
    }
    vals
}

#[test]
fn v_bfe_native_matches_emulated_exhaustively() {
    let inputs = edge_and_random_inputs();
    for signed in [false, true] {
        for width in 0u32..=63 {
            for off in 0u32..=63 {
                for &a in &inputs {
                    let emu = ref_bfe_emulated(a, off, width & 31, signed);
                    let nat = dxil_bfe(width, off, a, signed);
                    assert_eq!(
                        emu, nat,
                        "v_bfe mismatch signed={signed} a={a:#x} off={off} width={width}"
                    );
                }
            }
        }
    }
}

#[test]
fn s_bfe_native_matches_emulated_exhaustively() {
    let inputs = edge_and_random_inputs();
    for signed in [false, true] {
        for width in 0u32..=127 {
            for off in 0u32..=31 {
                let spec = (width << 16) | off | (0x1F << 5) | (0x3 << 23);
                for &a in &inputs {
                    let emu = ref_bfe_emulated(a, spec, (spec >> 16) & 0x7F, signed);
                    let nat = native_s_bfe(a, spec, signed);
                    assert_eq!(
                        emu, nat,
                        "s_bfe mismatch signed={signed} a={a:#x} off={off} width={width}"
                    );
                }
            }
        }
    }
}

#[test]
fn dxil_module_emulated_vs_native_bfe_interp_exact() {
    let build = |native: bool, signed: bool, dynamic_spec: bool, width: u32, off: u32| {
        let mut m = Module::default();
        let void = m.void();
        let i32t = m.int(32);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let tert_ty = m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
        let tert_fn = m.function("dx.op.tertiary.i32", tert_ty, Some(Attr::ReadNone), false);
        let out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t, i32t]);
        let out_fn = m.function("dx.op.rawBufferStore.i32", out_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let (k0, k1, k2, k93) = (m.i32(0), m.i32(1), m.i32(2), m.i32(93));
        let a = m.call(b, tid_fn, vec![k93, k0]);
        let spec = if dynamic_spec {
            m.call(b, tid_fn, vec![k93, k1])
        } else {
            m.i32((width << 16) | off)
        };
        let shift = if signed { Bin::AShr } else { Bin::LShr };
        let res = if !native {
            let (k16, k127, k31, k32, ones) =
                (m.i32(16), m.i32(0x7F), m.i32(31), m.i32(32), m.i32(u32::MAX));
            let w_raw = m.bin(b, Bin::LShr, spec, k16);
            let w_raw = m.bin(b, Bin::And, w_raw, k127);
            let o = m.bin(b, Bin::And, spec, k31);
            let shifted = m.bin(b, shift, a, o);
            let full = m.cmp(b, pred::IUGE, w_raw, k32);
            let w = m.bin(b, Bin::And, w_raw, k31);
            let mask = m.bin(b, Bin::Shl, k1, w);
            let mask = m.bin(b, Bin::Sub, mask, k1);
            let mask = m.select(b, full, ones, mask);
            let r = m.bin(b, Bin::And, shifted, mask);
            if signed {
                let left = m.bin(b, Bin::Sub, k32, w);
                let left = m.bin(b, Bin::And, left, k31);
                let t = m.bin(b, Bin::Shl, r, left);
                let t = m.bin(b, Bin::AShr, t, left);
                let is0 = m.cmp(b, pred::EQ, w, k0);
                let keep = m.bin(b, Bin::Or, full, is0);
                m.select(b, keep, r, t)
            } else {
                r
            }
        } else {
            let (k16, k127, k31, k32) = (m.i32(16), m.i32(0x7F), m.i32(31), m.i32(32));
            let w = m.bin(b, Bin::LShr, spec, k16);
            let w = m.bin(b, Bin::And, w, k127);
            let o = m.bin(b, Bin::And, spec, k31);
            let full = m.cmp(b, pred::IUGE, w, k32);
            let shifted = m.bin(b, shift, a, o);
            let op = m.i32(if signed { 51 } else { 52 });
            let ext = m.call(b, tert_fn, vec![op, w, o, a]);
            m.select(b, full, shifted, ext)
        };
        m.call(b, out_fn, vec![k0, k2, k0, k0, res]);
        m.terminate(b, Term::Ret);
        m
    };

    for signed in [false, true] {
        for &(w, o) in &[
            (0, 0),
            (0, 17),
            (1, 0),
            (1, 31),
            (8, 16),
            (16, 16),
            (20, 16),
            (31, 0),
            (31, 1),
            (31, 31),
            (32, 0),
            (32, 15),
            (63, 7),
            (127, 31),
        ] {
            let mut emu = build(false, signed, false, w, o);
            let mut nat = build(true, signed, false, w, o);
            emu.optimise(DEAD | FOLD | BIT_ALG);
            nat.optimise(DEAD | FOLD | BIT_ALG);
            for seed in 0..32 {
                assert_eq!(
                    run(&emu, seed, 200).effects,
                    run(&nat, seed, 200).effects,
                    "const signed={signed} w={w} o={o} seed={seed}"
                );
            }
        }
        let mut emu_dyn = build(false, signed, true, 0, 0);
        let mut nat_dyn = build(true, signed, true, 0, 0);
        emu_dyn.optimise(DEAD | FOLD | BIT_ALG);
        nat_dyn.optimise(DEAD | FOLD | BIT_ALG);
        for seed in 0..64 {
            assert_eq!(
                run(&emu_dyn, seed, 200).effects,
                run(&nat_dyn, seed, 200).effects,
                "dynamic signed={signed} seed={seed}"
            );
        }
    }
}

#[test]
fn opt_folds_ubfe_ibfe_constants_known_zeros_and_bounds() {
    let mut m = Module::default();
    let void = m.void();
    let i32t = m.int(32);
    let main_ty = m.func_ty(void, vec![]);
    m.function("main", main_ty, None, true);
    let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
    let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
    let tert_ty = m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
    let tert_fn = m.function("dx.op.tertiary.i32", tert_ty, Some(Attr::ReadNone), false);
    let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
    let bin_fn = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
    let sink_ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t, i32t]);
    let sink_fn = m.function("test.sink", sink_ty, None, false);

    let b = m.new_block();
    let (k0, k4, k12, k16, k40, k51, k52, k93) = (
        m.i32(0),
        m.i32(4),
        m.i32(12),
        m.i32(16),
        m.i32(40),
        m.i32(51),
        m.i32(52),
        m.i32(93),
    );
    let dyn_v = m.call(b, tid_fn, vec![k93, k0]);

    // 1. Constant Ubfe(8, 16, 0x12AB_3456) -> 0xAB
    let c_val = m.i32(0x12AB_3456);
    let k8 = m.i32(8);
    let c_ubfe = m.call(b, tert_fn, vec![k52, k8, k16, c_val]);
    // 2. Constant Ibfe(8, 16, 0x12AB_3456) -> -85 (0xFFFF_FFAB)
    let c_ibfe = m.call(b, tert_fn, vec![k51, k8, k16, c_val]);
    // 3. Width == 0 (or 32) -> 0
    let k32 = m.i32(32);
    let w0_ubfe = m.call(b, tert_fn, vec![k52, k32, k4, dyn_v]);
    // 4. Ubfe(4, 12, (dyn_v << 16) | 0x8000_0FEC) -> 0 (known_zeros + Or strip)
    let sh = m.bin(b, Bin::Shl, dyn_v, k16);
    let magic = m.i32(0x8000_0FEC);
    let orv = m.bin(b, Bin::Or, sh, magic);
    let kz_ubfe = m.call(b, tert_fn, vec![k52, k4, k12, orv]);
    // 5. UMin(Ubfe(4, 8, dyn_v), 15) -> Ubfe(4, 8, dyn_v) via max_u32_bound
    let live_ubfe = m.call(b, tert_fn, vec![k52, k4, k8, dyn_v]);
    let k15 = m.i32(15);
    let clamped = m.call(b, bin_fn, vec![k40, live_ubfe, k15]);

    m.call(b, sink_fn, vec![c_ubfe, c_ibfe, w0_ubfe, kz_ubfe, clamped]);
    m.terminate(b, Term::Ret);

    m.optimise(DEAD | FOLD | BIT_ALG | WRAP);
    let sink_call = m.blocks[b]
        .body
        .iter()
        .copied()
        .find(|&i| matches!(&m.insts[i as usize].op, Op::Call(_, args) if args.len() == 5))
        .expect("sink call");
    let Op::Call(_, ref args) = m.insts[sink_call as usize].op else {
        unreachable!();
    };
    let as_u32 = |v: V| match v {
        V::Const(c) => match m.consts[c as usize].1 {
            Const::Int(x) => Some(x as u32),
            _ => None,
        },
        _ => None,
    };
    assert_eq!(as_u32(args[0]), Some(0xAB));
    assert_eq!(as_u32(args[1]), Some(0xFFFF_FFAB));
    assert_eq!(as_u32(args[2]), Some(0));
    assert_eq!(as_u32(args[3]), Some(0));
    assert_eq!(args[4], live_ubfe, "UMin(Ubfe(4,8,x), 15) should fold away");
}
