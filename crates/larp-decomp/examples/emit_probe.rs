//! T3's probe over a container file (the census format: `VICPSHD1`, then repeated
//! `u32 len, bytes`): for every
//! `--every N`th container, today's translation (reference), T1's lift, and T3's emitter
//! (with larp-midir's passes) into the same module. Prints one TSV row per container:
//! index, stage, reference DXIL insts (main, after clean-up), lift result, machine ops,
//! emit result (ok / the fallback reason), candidate insts, interface diff, ms.
//! Counts and reasons only: no code or data from the containers is printed.
//!
//! cargo run --release -p larp-decomp --example emit_probe -- <file> [--every 8] [--threads 8]
//! `EMIT_PROBE_DUMP=<dir>` writes each emitted candidate and its reference (game-derived:
//! keep on the private measurement box, delete after).

use std::time::Instant;

use larp_decomp::candidate::{CandidateError, candidate_spliced_against, final_reference_insts, interface_diff, reference_kept, take_last_diff};
use larp_decomp::lift::{LiftInput, lift};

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
    s.chars().filter(|c| *c != '\t' && *c != '\n').take(150).collect()
}

fn row(i: usize, c: &[u8]) -> String {
    let t0 = Instant::now();
    let made = reference_kept(c);
    let ms_ref = t0.elapsed().as_secs_f64() * 1e3;
    let Some(made) = made else {
        let e = final_reference_insts(c).err().map(|e| e.to_string()).unwrap_or_else(|| "no module".into());
        return format!("{i}\t?\t\treference-error\t\t\t\t\t{ms_ref:.1}\t{}", short(&e));
    };
    let ref_final = made.insts;
    let reference = &made.shader;
    let stage = format!("{:?}", reference.stage);
    let t1 = Instant::now();
    let lifted = (|| {
        let (native, p) = larp_shader::emit::decomp_input(c).map_err(|e| format!("input: {e}"))?;
        let st = larp_shader::structure::structure(&p).map_err(|e| format!("structure: {e}"))?;
        let io = larp_shader::io::raise(&p, &native).ok();
        lift(&LiftInput { program: &p, structured: &st, native: Some(&native), io: io.as_ref(), resources: None })
            .map_err(|e| format!("lift: {e}"))
    })();
    let ms_lift = t1.elapsed().as_secs_f64() * 1e3;
    let l = match lifted {
        Ok(l) => l,
        Err(e) => return format!("{i}\t{stage}\t\tlift-fail\t\t\t\t\t{ms_ref:.1}/{ms_lift:.1}\t{}", short(&e)),
    };
    let mut function = l.function;
    let nt2 = if std::env::var("EMIT_T2").is_ok_and(|v| v == "0") {
        0
    } else {
        larp_decomp::idiom::rewrite_function(&mut function).log.len()
    };
    if std::env::var_os("EMIT_PROBE_DIR").is_some() {
        let mut fnat: Vec<u32> = function.facts_native.iter().map(|v| v.0).collect();
        fnat.sort();
        eprintln!("facts_native {fnat:?}");
        eprintln!("{}", function);
    }
    let machine = function.machine_ops();
    let first_machine = l.stats.machine_by_name.first().map(|(n, k)| format!("{n}x{k}")).unwrap_or_default();
    let _ = take_last_diff();
    let t2 = Instant::now();
    let r = candidate_spliced_against(c, function, Some(larp_midir::Mode::Auto), Some(&made));
    let ms_emit = t2.elapsed().as_secs_f64() * 1e3;
    match r {
        Ok(cand) => {
            if let Ok(dir) = std::env::var("EMIT_PROBE_DUMP") {
                let _ = std::fs::write(format!("{dir}/{i}.cand.dxil"), &cand.shader.dxil);
                let _ = std::fs::write(format!("{dir}/{i}.ref.dxil"), &reference.dxil);
            }
            let mut diff = interface_diff(reference, &cand.shader).join(";");
            diff = format!("{diff} t2:{nt2} fn:{}", cand.emit.discharged);
            if cand.emit.native_isa_semantic > 0 {
                diff = format!("{diff} native-isa:{} {:?}", cand.emit.native_isa_semantic, cand.emit.native_isa_ops);
            }
            if let Some(d) = take_last_diff() {
                diff = format!("{diff} INTERP-DIFF {}", d.chars().take(400).collect::<String>());
            }
            format!(
                "{i}\t{stage}\t{ref_final}\tlifted\t{machine}\tok\t{}\t{}\t{ms_ref:.1}/{ms_lift:.1}/{ms_emit:.1}\t{}{}",
                cand.final_insts,
                if cand.verified.is_ok() { "verified" } else { "verify-fail" },
                diff,
                cand.opt_refused.map(|s| format!(" opt-refused:{}", short(&s))).unwrap_or_default()
            )
        }
        Err(CandidateError::Emit(e)) => {
            format!("{i}\t{stage}\t{ref_final}\tlifted\t{machine}\tfallback\t\t\t{ms_ref:.1}/{ms_lift:.1}/{ms_emit:.1}\t{} | {first_machine}", short(&e.to_string()))
        }
        Err(e) => format!("{i}\t{stage}\t\tlifted\t{machine}\terror\t\t\t{ms_ref:.1}/{ms_lift:.1}/{ms_emit:.1}\t{}", short(&format!("{e:?}"))),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let opt = |name: &str, d: usize| {
        args.iter().position(|a| a == name).and_then(|k| args.get(k + 1)).and_then(|v| v.parse().ok()).unwrap_or(d)
    };
    let every = opt("--every", 8);
    let threads = opt("--threads", 8);
    let limit = opt("--limit", usize::MAX);
    // HOME-2559's census settings, with windy's title limit.
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(opt("--title-limit", 606_782) as u32);
    let all = containers(path);
    let only = opt("--only", usize::MAX);
    let skip: Vec<usize> = std::env::var("EMIT_PROBE_SKIP").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
    let picked: Vec<(usize, Vec<u8>)> = all
        .into_iter()
        .enumerate()
        .filter(|(i, _)| if only != usize::MAX { *i == only } else { i % every == 0 && !skip.contains(i) })
        .take(limit)
        .collect();
    println!("i\tstage\tref_insts\tlift\tmachine_ops\temit\tcand_insts\tverify\tms(ref/lift/emit)\tnote");
    let next = std::sync::atomic::AtomicUsize::new(0);
    let rows = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            std::thread::Builder::new().stack_size(1 << 29).spawn_scoped(s, || {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((i, c)) = picked.get(k) else { break };
                    if std::env::var_os("EMIT_PROBE_TRACE").is_some() {
                        eprintln!("start {i}");
                    }
                    let r = std::panic::catch_unwind(|| row(*i, c)).unwrap_or_else(|_| format!("{i}\t?\t\tpanic"));
                    {
                        use std::io::Write;
                        let mut out = std::io::stdout().lock();
                        let _ = writeln!(out, "{r}");
                        let _ = out.flush();
                    }
                    rows.lock().unwrap().push((*i, r));
                }
            }).expect("thread");
        }
    });
    let _ = rows;
}
