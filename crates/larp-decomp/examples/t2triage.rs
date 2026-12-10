//! t2triage <created-shaders.bin> <out.csv> [threads] [every]
//! For each container whose lifted candidate applies T2 rules: the verdict with every rule on,
//! with all off, and with each fired rule off alone. Counts only.
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_decomp::check::{Evidence, LiftEmit, Pipeline, Policy, validate};

fn verdict(c: &[u8], off: &str, policy: &Policy, reference: &larp_shader::emit::HostShader) -> (String, Vec<String>) {
    // SAFETY of env: one variable read by idiom::rewrite_function; this tool runs one thread
    unsafe { std::env::set_var("LARP_T2_OFF", off) };
    match LiftEmit.make(c) {
        Err(e) => (format!("fallback:{}", e.chars().take(60).collect::<String>().replace(',', ";")), Vec::new()),
        Ok(m) => {
            let r = validate(
                &Evidence {
                    reference,
                    candidate: &m.shader,
                    reference_module: &m.reference_module,
                    candidate_module: &m.candidate_module,
                    rules: &m.rules,
                    regions: &m.regions,
                },
                policy,
            );
            let rules: Vec<String> = m.rules.iter().filter(|r| r.starts_with("T2:")).cloned().collect();
            let v = format!("{}:{}", r.verdict.label(), r.verdict.reason().chars().take(80).collect::<String>().replace([',', '\n'], ";"));
            (v, rules)
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    let mut o = 8;
    let mut cs = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if n == 0 || o + n > bytes.len() {
            break;
        }
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    let every: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(8);
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(606_782);
    let policy = Policy { smt_ms: 10_000, plan: larp_shader::emit::bitcode::check_bridge::Plan { seeds: 32, limit: 100_000, budget_ms: 120_000 }, ..Policy::default() };
    let only: Option<Vec<usize>> = std::env::var("ONLY").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect());
    let idx: Vec<usize> = (0..cs.len()).filter(|i| i % every == 0 && only.as_ref().is_none_or(|o| o.contains(i))).collect();
    let next = AtomicUsize::new(0);
    let out = Mutex::new(std::fs::File::create(&a[2]).unwrap());
    let _ = writeln!(out.lock().unwrap(), "i,rules,all_on,all_off,per_rule_off");
    std::thread::scope(|s| {
        for _ in 0..1 {
            std::thread::Builder::new()
                .stack_size(512 << 20)
                .spawn_scoped(s, || loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&i) = idx.get(k) else { break };
                    let c = cs[i];
                    let row = std::panic::catch_unwind(|| {
                        let reference = larp_shader::emit::translate(c).ok()?;
                        let (on, rules) = verdict(c, "", &policy, &reference);
                        if rules.is_empty() || on.starts_with("proven") {
                            return None;
                        }
                        let (all_off, left) = verdict(c, "all", &policy, &reference);
                        let all_off = format!("{all_off} [T2 sites left: {}]", left.len());
                        let mut names: Vec<String> =
                            rules.iter().map(|r| r.trim_start_matches("T2:").split('@').next().unwrap_or("").to_string()).collect();
                        names.sort();
                        names.dedup();
                        let per: Vec<String> = names
                            .iter()
                            .map(|n| format!("{n}=>{}", verdict(c, n, &policy, &reference).0.split(':').next().unwrap_or("")))
                            .collect();
                        Some(format!("{i},{},{on},{all_off},{}", names.join(";"), per.join(";")))
                    });
                    if let Ok(Some(row)) = row {
                        eprintln!("{row}");
                        let _ = writeln!(out.lock().unwrap(), "{row}");
                    }
                })
                .unwrap();
        }
    });
}
