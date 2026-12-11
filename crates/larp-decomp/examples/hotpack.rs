//! hotpack <boot-dir> <out-dir> [passes-hex]
//!
//! For each `<hash>.<stage>.container` in `boot-dir` (with the boot translator's
//! `<hash>.<stage>.boot.dxil` beside it, written by a build of the boot's own
//! translator), on the windy profile:
//! 1. R: this tree's translation with the boot's passes (`BOOT`). It must be
//!    byte-identical to the boot's DXIL, so the boot's `HostShader` (which the
//!    layer keeps when it swaps a replacement's code in) is R's.
//! 2. C: the same with the optimising passes (`passes-hex`, default [`PACK`]).
//! 3. T4's checker on R vs C: interface and invariant slice (position, depth,
//!    clip/cull) identical, Tier B replay, then the strict differential over
//!    every seed and mode, the solver only as a bounded last resort. Proven
//!    or tested (Rachel's ship policy for this pack) goes into
//!    `out-dir/<hash>.<stage>.dxil`, larp's shader-replace layout.
//!
//! Writes `out-dir/verdicts.tsv`. Game code stays on the box.
use std::fmt::Write as _;
use std::io::Write as _;

use larp_decomp::candidate::{optimised_kept, reference_kept};
use larp_decomp::check::{Evidence, Policy, Verdict, validate};
use larp_shader::emit::bitcode::opt as o;

/// The boot translator's default passes (next-play's `ALL`: every bit up to
/// `MS_PS_UNIFORM`).
const BOOT: u64 = 0x1FF_FFFF;
/// This line's default passes over the boot's: the ones next-play lacks.
const PACK: u64 = o::ALL;

fn title_end(views: u32) -> u32 {
    views - 2 - (1 << 17) - (1 << 18)
}

fn windy() {
    use larp_shader::emit::*;
    set_host_max_wave(32);
    set_host_hw_f16_rtz(true);
    set_host_native16(true);
    set_host_nvidia(true);
    set_view_heap_limit(1_000_000 - 1);
    set_view_title_limit(title_end(1_000_000));
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let boot = std::path::PathBuf::from(&a[1]);
    let out = std::path::PathBuf::from(&a[2]);
    let pack = a.get(3).map_or(PACK, |v| u64::from_str_radix(v.trim_start_matches("0x"), 16).expect("hex passes"));
    std::fs::create_dir_all(&out).unwrap();
    windy();
    let only: Option<Vec<String>> = std::env::var("HOTPACK_ONLY").ok().map(|v| v.split(',').map(str::to_owned).collect());
    let mut names: Vec<_> = std::fs::read_dir(&boot)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter_map(|n| n.strip_suffix(".container").map(str::to_owned))
        .filter(|n| only.as_ref().is_none_or(|o| o.iter().any(|x| n.starts_with(x.as_str()))))
        .collect();
    names.sort();
    let policy = Policy { ship_tested: true, smt_ms: 3_000, fallback_smt_ms: 3_000, ..Policy::default() };
    let mut tsv = std::fs::File::create(out.join("verdicts.tsv")).unwrap();
    writeln!(tsv, "hash\tstage\tverdict\tref_insts\tcand_insts\tdxil_ref\tdxil_cand\thow\tdiff\treason\tms").unwrap();
    for name in names {
        let (hash, stage) = name.split_once('.').unwrap();
        let c = std::fs::read(boot.join(format!("{name}.container"))).unwrap();
        let t = std::time::Instant::now();
        let mut row = format!("{hash}\t{stage}\t");
        let res = std::panic::catch_unwind(|| one(&boot, &out, &name, &c, pack, &policy));
        match res {
            Ok(r) => row.push_str(&r),
            Err(_) => row.push_str("panic\t\t\t\t\t\t\t"),
        }
        let _ = write!(row, "\t{:.0}", t.elapsed().as_secs_f64() * 1e3);
        writeln!(tsv, "{row}").unwrap();
        eprintln!("{row}");
    }
}

fn clean(s: &str) -> String {
    s.replace(['\t', '\n'], " ").chars().take(300).collect()
}

fn one(boot: &std::path::Path, out: &std::path::Path, name: &str, c: &[u8], pack: u64, policy: &Policy) -> String {
    let boot_dxil = std::fs::read(boot.join(format!("{name}.boot.dxil"))).ok();
    let Some(r) = larp_shader::emit::with_shader_opt(BOOT, || reference_kept(c)) else {
        return "ref-untranslated\t\t\t\t\t\t\t".into();
    };
    if boot_dxil.as_deref() != Some(&r.shader.dxil[..]) {
        if std::env::var_os("HOTPACK_DUMP").is_some() {
            std::fs::write(out.join(format!("{name}.ref.dxil")), &r.shader.dxil).unwrap();
        }
        return format!("boot-mismatch\t{}\t\t{}\t{}\t\t\t", r.insts, boot_dxil.map_or(0, |b| b.len()), r.shader.dxil.len());
    }
    let licm = std::env::var_os("HOTPACK_LICM").is_some();
    let made = larp_shader::emit::with_shader_opt(pack, || {
        if licm { optimised_kept(c).map(|(k, o)| (k, format!("{:?}", o.licm))) } else { reference_kept(c).map(|k| (k, String::new())) }
    });
    let Some((k, passes)) = made else {
        return format!("cand-untranslated\t{}\t\t\t\t\t\t", r.insts);
    };
    let sizes = format!("{}\t{}\t{}\t{}", r.insts, k.insts, r.shader.dxil.len(), k.shader.dxil.len());
    if k.shader.dxil == r.shader.dxil {
        return format!("unchanged\t{sizes}\t\t\t{passes}");
    }
    if name.ends_with(".mesh") && larp_shader::emit::mesh_outputs_over_limit(&k.shader.dxil) {
        return format!("refused\t{sizes}\t\t\tmesh outputs over 32 KiB (the layer cuts only translations)");
    }
    let e = Evidence {
        reference: &r.shader,
        candidate: &k.shader,
        reference_module: &r.kept,
        candidate_module: &k.kept,
        rules: &[],
        regions: &[],
    };
    let rep = validate(&e, policy);
    let diff = rep.diff.as_ref().map(|d| clean(&format!("{d:?}"))).unwrap_or_default();
    // Tested ships only on a differential where every run finished and agreed.
    let ran_same = matches!(rep.diff, Some(larp_shader::emit::bitcode::check_bridge::Diff::Same { .. }));
    let ship = matches!(rep.verdict, Verdict::Proven) || (policy.ship_tested && matches!(rep.verdict, Verdict::Tested { .. }) && ran_same);
    if ship {
        std::fs::write(out.join(format!("{name}.dxil")), &k.shader.dxil).unwrap();
    }
    format!("{}\t{sizes}\t{}\t{diff}\t{} {passes}", rep.verdict.label(), clean(&rep.how), clean(&rep.verdict.reason()))
}
