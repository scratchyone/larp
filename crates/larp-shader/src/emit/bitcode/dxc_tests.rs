//! DXC's optimizer (`emit::dxc`): the bitcode it is given, and its results
//! on translations already made compared with the lowering's on the CPU.

use super::interp::run;
use super::{Attr, Module, lane_dependent};

#[test]
fn lane_dependent_ops_are_the_wave_quad_and_implicit_derivative_ones() {
    for name in [
        "dx.op.sample.f32",
        "dx.op.sampleBias.f32",
        "dx.op.sampleCmp.f32",
        "dx.op.calculateLOD.f32",
        "dx.op.quadReadLaneAt.i32",
        "dx.op.quadOp.i32",
        "dx.op.waveReadLaneFirst.i32",
        "dx.op.waveActiveBallot",
        "dx.op.waveAnyTrue",
    ] {
        assert!(lane_dependent(name), "{name}");
    }
    for name in [
        "dx.op.sampleLevel.f32",
        "dx.op.sampleGrad.f32",
        "dx.op.sampleCmpLevelZero.f32",
        "dx.op.textureLoad.f32",
        "dx.op.rawBufferLoad.f32",
        "dx.op.unary.f32",
        "dx.op.waveGetLaneIndex",
        "main",
        "sample",
    ] {
        assert!(!lane_dependent(name), "{name}");
    }
}

#[test]
fn dxc_bitcode_marks_only_lane_dependent_ops() {
    let mut m = Module::default();
    let f32t = m.float();
    let ty = m.func_ty(f32t, vec![]);
    m.function("dx.op.sample.f32", ty, Some(Attr::ReadOnly), false);
    m.function("dx.op.sampleLevel.f32", ty, Some(Attr::ReadOnly), false);
    m.function("dx.op.calculateLOD.f32", ty, Some(Attr::ReadNone), false);
    m.function("dx.op.quadReadLaneAt.i32", ty, Some(Attr::NoUnwind), false);
    let plain: Vec<u64> = m.funcs.iter().map(|f| f.attr_list(false)).collect();
    let dxc: Vec<u64> = m.funcs.iter().map(|f| f.attr_list(true)).collect();
    assert_eq!(plain, [3, 3, 1, 2]);
    assert_eq!(dxc, [7, 3, 5, 6]);
}

#[test]
#[ignore]
/// `LARP_DXC_A` (the lowering's `.ll`s) against `LARP_DXC_B` (DXC's), as
/// `dxc -dumpbin` prints them, over `LARP_LL_SEEDS` seeds: the same effects
/// and lane results. A file the reader cannot take is listed, not failed.
/// DXC's run gets twice the blocks: one that stops short of the lowering's
/// end still fails.
fn dxc_results_compute_the_same() {
    let dir_a = std::env::var("LARP_DXC_A").expect("LARP_DXC_A");
    let dir_b = std::env::var("LARP_DXC_B").expect("LARP_DXC_B");
    let seeds: u64 = std::env::var("LARP_LL_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
    let mut names: Vec<_> = std::fs::read_dir(&dir_a)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "ll"))
        .collect();
    names.sort();
    let (mut same, mut differ, mut unread) = (0usize, 0usize, 0usize);
    for pa in names {
        let stem = pa.file_name().unwrap().to_string_lossy().to_string();
        let pb = std::path::Path::new(&dir_b).join(&stem);
        let Ok(tb) = std::fs::read_to_string(&pb) else { continue };
        let ma = super::ll::read(&std::fs::read_to_string(&pa).unwrap());
        let mb = super::ll::read(&tb);
        let (ma, mb) = match (ma, mb) {
            (Ok(ma), Ok(mb)) => (ma, mb),
            (a, b) => {
                eprintln!("UNREAD {stem}: lowering's {:?}, DXC's {:?}", a.err(), b.err());
                unread += 1;
                continue;
            }
        };
        let mut ok = true;
        for s in 0..seeds {
            // DXC's modules may enter more blocks for the same work (loop
            // simplification gives a loop's back edges one latch block):
            // they get twice the lowering's budget.
            let (ra, rb) = (run(&ma, s, 3000), run(&mb, s, 6000));
            let eff_ok = if ra.finished {
                rb.finished && ra.effects == rb.effects
            } else {
                rb.effects.starts_with(&ra.effects[..ra.effects.len().saturating_sub(1)])
            };
            let la: Vec<_> = ra.lanes.iter().map(|l| &l.1).collect();
            let lb: Vec<_> = rb.lanes.iter().map(|l| &l.1).collect();
            let lanes_ok = if ra.finished { la == lb } else { lb.starts_with(&la) };
            if !eff_ok || !lanes_ok || rb.zero_divisions.len() > ra.zero_divisions.len() {
                eprintln!("DIFF {stem} seed {s}: effects {eff_ok} lanes {lanes_ok}");
                ok = false;
                break;
            }
        }
        if ok {
            eprintln!("SAME {stem} ({seeds} seeds)");
            same += 1;
        } else {
            differ += 1;
        }
    }
    eprintln!("same {same} differ {differ} unread {unread}");
    assert_eq!(differ, 0);
    assert!(same > 0);
}
