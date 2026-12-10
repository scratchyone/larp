//! fuzz-gen <profile|-> <count> <first seed> [out dir]
//!
//! Generates `count` compute programs following the profile (`-`: generic
//! weights), runs each through larp's translator, and prints the verdicts,
//! the profile coverage (opcodes of the profile the programs reached) and
//! the suite's own profile next to the target's. With an out dir, writes
//! `<stage>-<seed>.dxbc` and `.meta` per program. FUZZ_CENSUS=<isa-census.tsv>
//! adds a coarse shape comparison (class shares, sizes, VGPRs) against it.
use std::collections::BTreeMap;

use larp_shader_fuzz::check::{Verdict, translate_container};
use larp_shader_fuzz::synth::{Weights, calibrate, compute, graphics, mesh};
use larp_shader_fuzz::profile::{Profile, measure_program};
use larp_shader_fuzz::shape;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let target = if a[1] == "-" { Profile::default() } else { Profile::from_text(&std::fs::read_to_string(&a[1]).expect("profile")) };
    let count: u64 = a[2].parse().unwrap();
    let first: u64 = a[3].parse().unwrap();
    let out = a.get(4);
    if let Some(d) = out {
        std::fs::create_dir_all(d).unwrap();
    }
    larp_shader::emit::set_host_max_wave(32);
    let st = std::env::var("FUZZ_STAGE").unwrap_or_else(|_| "cs".into());
    let stage = match st.as_str() {
        "ps" => larp_shader::HwStage::Ps,
        "vs" => larp_shader::HwStage::Vs,
        "ms" => larp_shader::HwStage::Ms,
        _ => larp_shader::HwStage::Cs,
    };
    let mut w = Weights::from_profile(&target, &st);
    if let Ok(avoid) = std::env::var("FUZZ_AVOID") {
        let avoid: Vec<&str> = avoid.split(',').collect();
        w.alu.retain(|(n, _)| !avoid.contains(n));
        w.mem.retain(|(n, _)| !avoid.contains(n));
    }
    // FUZZ_CALIBRATE=<steps>: steps of 200 programs each (seeds of their
    // own) that pull the opcode mix towards the profile's.
    let steps: u64 = std::env::var("FUZZ_CALIBRATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let make = |w: &Weights, seed: u64| match stage {
        larp_shader::HwStage::Cs => compute(w, seed),
        larp_shader::HwStage::Ms => mesh(w, seed),
        _ => graphics(w, stage, seed),
    };
    for k in 0..steps {
        let err = calibrate(&mut w, &target, &st, 200, (1 << 40) + k * 200, &make);
        println!("calibrate step {k}: opcode share error {err:.1}% (before the step)");
    }
    let mut verdicts: BTreeMap<String, u64> = BTreeMap::new();
    let mut first_of: BTreeMap<String, u64> = BTreeMap::new();
    let mut suite = Profile::default();
    let mut dxil_bytes = 0u64;
    let mut rows: Vec<shape::Row> = Vec::new();
    let t0 = std::time::Instant::now();
    for seed in first..first + count {
        let g = make(&w, seed);
        if std::env::var("FUZZ_PRINT").ok().and_then(|v| v.parse::<u64>().ok()) == Some(seed) {
            for i in larp_shader::gfx10::decode(&g.program.code).expect("decode") {
                println!("{:5x}: {}", i.offset, i.text(g.program.wave64));
            }
        }
        measure_program(&g.program, &mut suite);
        rows.extend(shape::row(&g.program));
        let (bytes, v) = translate_container(&g.program);
        if let Verdict::Translated(h) = &v {
            dxil_bytes += h.dxil.len() as u64;
        }
        if std::env::var("FUZZ_PRINT").ok().and_then(|x| x.parse::<u64>().ok()) == Some(seed) {
            if let Verdict::Refused(st, e) = &v {
                println!("refused at {st}: {e}");
            }
        }
        let k = v.key();
        first_of.entry(k.clone()).or_insert(seed);
        *verdicts.entry(k).or_default() += 1;
        if let Some(d) = out {
            let mut meta = g.meta.clone();
            meta.set("verdict", v.key());
            std::fs::write(format!("{d}/{st}-{seed}.dxbc"), &bytes).unwrap();
            std::fs::write(format!("{d}/{st}-{seed}.meta"), meta.to_text()).unwrap();
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    println!("== {count} programs in {secs:.1} s ({:.0}/s), {dxil_bytes} DXIL bytes", count as f64 / secs);
    for (k, n) in &verdicts {
        println!("{n:6}  {k}   (first seed {})", first_of[k]);
    }
    // Coverage of the target's compute opcodes.
    let op_prefix = format!("op/{st}");
    let want: Vec<(&str, u64)> = target.under(&op_prefix).collect();
    if !want.is_empty() {
        let got: BTreeMap<&str, u64> = suite.under(&op_prefix).collect();
        let missing: Vec<&(&str, u64)> = want.iter().filter(|(n, _)| !got.contains_key(n)).collect();
        let total: u64 = want.iter().map(|x| x.1).sum();
        let missing_w: u64 = missing.iter().map(|x| x.1).sum();
        println!(
            "== opcode coverage ({st}): {}/{} opcodes, {:.3}% of corpus instructions",
            want.len() - missing.len(),
            want.len(),
            100.0 * (total - missing_w) as f64 / total as f64
        );
        let mut m: Vec<_> = missing.iter().map(|x| (x.1, x.0)).collect();
        m.sort_unstable_by(|a, b| b.cmp(a));
        println!("missing: {}", m.iter().map(|(n, k)| format!("{k}({n})")).collect::<Vec<_>>().join(" "));
        for key in [format!("cfg/{st}/loops"), format!("cfg/{st}/loop_depth"), "cfg/branch".into(), format!("enc/{st}"), format!("wave/{st}"), format!("size/{st}")] {
            let key = key.as_str();
            let t: u64 = target.under(key).map(|x| x.1).sum::<u64>().max(1);
            let s: u64 = suite.under(key).map(|x| x.1).sum::<u64>().max(1);
            let mut keys: Vec<&str> = target.under(key).map(|x| x.0).chain(suite.under(key).map(|x| x.0)).collect();
            keys.sort();
            keys.dedup();
            let row: Vec<String> = keys
                .iter()
                .map(|k| {
                    let full = format!("{key}/{k}");
                    format!("{k}:{:.0}%/{:.0}%", 100.0 * target.get(&full) as f64 / t as f64, 100.0 * suite.get(&full) as f64 / s as f64)
                })
                .collect();
            println!("{key} (corpus/suite): {}", row.join(" "));
        }
    }
    // Coarse shape against an ISA census TSV (FUZZ_CENSUS=<isa-census.tsv>).
    if let Ok(path) = std::env::var("FUZZ_CENSUS") {
        let census = shape::read_census(&std::fs::read_to_string(path).expect("census"));
        print!("{}", shape::compare(&census, &rows, &format!("{stage:?}")));
    }
    std::fs::write(format!("{}", out.map_or("suite.profile".to_string(), |d| format!("{}.suite.profile", d.trim_end_matches('/')))), suite.to_text()).ok();
}
