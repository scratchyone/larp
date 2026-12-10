//! V5's census over a container file (the census format: `VICPSHD1`, then repeated
//! `u32 len, bytes`): for every `--every N`th compute container, T1's lift and V5's
//! DIR → SPIR-V emitter. One TSV row per compute container: index, reference DXIL
//! instructions (today's translation, main after clean-up), lift result, machine ops,
//! emit result (ok / the fallback reason), SPIR-V function instructions, blocks, phis,
//! NoContraction results, subgroup ops, pointer accesses, ms. Counts and reasons only.
//!
//! cargo run --release -p larp-decomp --example spirv_census -- <file> [--every 8]
//! `SPIRV_CENSUS_DUMP=<dir>` writes each module as <index>.v5.spv and today's reference DXIL
//! as <index>.ref.dxil (game-derived: keep on the private measurement box, delete after).

use std::time::Instant;

use larp_decomp::candidate::final_reference_insts;
use larp_decomp::emit_spirv::{ComputeSetup, Options, emit_compute_any};
use larp_decomp::lift::{LiftInput, lift};
use larp_shader::native::StageIo;

fn containers(path: &str) -> Vec<Vec<u8>> {
    let data = std::fs::read(path).expect("read");
    assert!(data.starts_with(b"VICPSHD1"));
    let mut out = Vec::new();
    let mut at = 8;
    while at + 4 <= data.len() {
        let n = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        if n == 0 || at + n > data.len() {
            break;
        }
        out.push(data[at..at + n].to_vec());
        at += n;
    }
    out
}

fn short(s: &str) -> String {
    s.chars().filter(|c| *c != '\t' && *c != '\n').take(80).collect()
}

fn row(i: usize, c: &[u8], dump: Option<&str>) -> Option<String> {
    let (native, p) = larp_shader::emit::decomp_input(c).ok()?;
    let StageIo::Cs(cs) = &native.io else { return None };
    let t0 = Instant::now();
    let reference = final_reference_insts(c);
    let ref_insts = match &reference {
        Ok((_, n)) => n.to_string(),
        Err(_) => "?".into(),
    };
    if let (Some(d), Ok((r, _))) = (dump, &reference) {
        let _ = std::fs::write(format!("{d}/{i}.ref.dxil"), &r.dxil);
    }
    let lifted = (|| {
        let st = larp_shader::structure::structure(&p).map_err(|e| format!("structure: {e}"))?;
        let io = larp_shader::io::raise(&p, &native).ok();
        lift(&LiftInput { program: &p, structured: &st, native: Some(&native), io: io.as_ref(), resources: None }).map_err(|e| format!("lift: {e}"))
    })();
    let l = match lifted {
        Ok(l) => l,
        Err(e) => return Some(format!("{i}\t{ref_insts}\tlift-fail\t\t\t\t\t\t\t\t\t{:.1}\t{}", t0.elapsed().as_secs_f64() * 1e3, short(&e))),
    };
    if std::env::var_os("SPIRV_CENSUS_DIR").is_some() {
        eprintln!("{}", l.function);
        eprintln!("machine reasons: {:?}", l.stats.machine_by_reason);
    }
    let machine = l.function.machine_ops();
    let wave = if l.function.wave64 { "w64" } else { "w32" };
    let setup = ComputeSetup::from_native(cs);
    let r = emit_compute_any(&l.function, setup, Options::default());
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    Some(match r {
        Ok(s) => {
            if let Some(d) = dump {
                let bytes: Vec<u8> = s.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let _ = std::fs::write(format!("{d}/{i}.v5.spv"), bytes);
            }
            let st = &s.stats;
            format!(
                "{i}\t{ref_insts}\tok-{wave}\t{machine}\tok\t{}\t{}\t{}\t{}\t{}\t{}\t{ms:.1}\t",
                st.insts, st.blocks, st.phis, st.no_contraction, st.subgroup_ops, st.pointer_accesses
            )
        }
        Err(e) => format!(
            "{i}\t{ref_insts}\tok-{wave}\t{machine}\tfallback\t\t\t\t\t\t\t{ms:.1}\t{} [threads {:?} tid {} user {}]",
            short(&e.to_string()),
            setup.threads,
            setup.thread_id_vgprs,
            setup.user_sgprs
        ),
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let every = args.iter().position(|a| a == "--every").map(|k| args[k + 1].parse().unwrap()).unwrap_or(8usize);
    let dump = std::env::var("SPIRV_CENSUS_DUMP").ok();
    let limit = args.iter().position(|a| a == "--limit").map(|k| args[k + 1].parse().unwrap()).unwrap_or(usize::MAX);
    let mut done = 0;
    let only: Option<Vec<usize>> = args.iter().position(|a| a == "--only").map(|k| args[k + 1].split(',').map(|x| x.parse().unwrap()).collect());
    larp_shader::emit::set_host_max_wave(32);
    println!("index\tref_dxil\tlift\tmachine_ops\temit\tspv_insts\tblocks\tphis\tno_contraction\tsubgroup_ops\tpointer_accesses\tms\twhy");
    for (i, c) in containers(path).iter().enumerate() {
        if only.as_ref().map_or(i % every != 0, |o| !o.contains(&i)) {
            continue;
        }
        if let Some(r) = std::panic::catch_unwind(|| row(i, c, dump.as_deref())).unwrap_or_else(|_| Some(format!("{i}\t\tpanic"))) {
            println!("{r}");
            done += 1;
            if done >= limit {
                break;
            }
        }
    }
}
