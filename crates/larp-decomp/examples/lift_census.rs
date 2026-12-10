//! lift_census <created-shaders.bin> <out-dir> [threads] [every]
//!
//! Lifts every console container (or every `every`th) of larp's created-shaders.bin into
//! DIR with windy's host settings (wave32 host) and writes, to `out-dir`:
//! - `rows.csv`: per container: index, stage, wave64, ISA instructions, DIR instructions,
//!   Machine ops, lift result, top Machine opcodes;
//! - `summary.md`: per stage, how many lift with zero Machine ops, and the Machine opcodes
//!   and reasons over the corpus.
//! Only counts and opcode names leave the machine; no shader code or data is written.
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_decomp::lift::{LiftInput, lift};

#[derive(Default)]
struct Row {
    stage: String,
    wave64: bool,
    isa: usize,
    dir: usize,
    live: usize,
    machine: usize,
    result: String,
    names: Vec<(&'static str, usize)>,
    reasons: Vec<(&'static str, usize)>,
    ms: f64,
}

fn one(c: &[u8]) -> Row {
    let mut row = Row::default();
    let (native, p) = match larp_shader::emit::decomp_input(c) {
        Ok(x) => x,
        Err(e) => {
            row.result = format!("input: {e}").replace([',', '\n'], ";");
            return row;
        }
    };
    row.stage = format!("{:?}", native.stage);
    row.wave64 = p.wave64;
    row.isa = p.blocks.iter().map(|b| b.insts.len()).sum();
    let t = std::time::Instant::now();
    let st = match larp_shader::structure::structure(&p) {
        Ok(s) => s,
        Err(e) => {
            row.result = format!("structure: {e}").replace([',', '\n'], ";");
            return row;
        }
    };
    if std::env::var_os("LIFT_TIMES").is_some() {
        eprintln!("structure {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    let t = std::time::Instant::now();
    match lift(&LiftInput { program: &p, structured: &st, native: Some(&native), io: None, resources: None }) {
        Ok(l) => {
            row.ms = t.elapsed().as_secs_f64() * 1e3;
            row.dir = l.function.insts().len();
            row.live = l.function.live_insts();
            row.machine = l.stats.machine_insts;
            if let Ok(dir) = std::env::var("LIFT_DUMP") {
                let _ = std::fs::write(format!("{dir}/{}.dir", row.isa), l.function.to_string());
            }
            row.result = match l.function.verify() {
                Ok(()) => "ok".into(),
                Err(e) => format!("verify: {e}").replace([',', '\n'], ";"),
            };
            row.names = l.stats.machine_by_name;
            row.reasons = l.stats.machine_by_reason;
        }
        Err(e) => row.result = e.to_string().replace([',', '\n'], ";"),
    }
    row
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("read");
    assert!(bytes.starts_with(b"VICPSHD1"));
    let out = std::path::PathBuf::from(&a[2]);
    std::fs::create_dir_all(&out).expect("out dir");
    let threads: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(1);
    let every: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(1);
    let mut o = 8;
    let mut cs = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().expect("4")) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    larp_shader::emit::set_host_max_wave(32);
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(c) = cs.get(i) else { break };
                    if i % every != 0 {
                        continue;
                    }
                    if let Ok(only) = std::env::var("LIFT_ONLY")
                        && !only.split(',').any(|x| x.parse::<usize>() == Ok(i))
                    {
                        continue;
                    }
                    let t = std::time::Instant::now();
                    let r = std::panic::catch_unwind(|| one(c)).unwrap_or_else(|_| Row { result: "panic".into(), ..Row::default() });
                    let ms = t.elapsed().as_millis();
                    if ms > 2000 {
                        eprintln!("slow: {i} {ms} ms");
                    }
                    rows.lock().expect("rows").push((i, r));
                }
            });
        }
    });
    let mut rows = rows.into_inner().expect("rows");
    rows.sort_by_key(|r| r.0);
    let mut csv = String::from("i,stage,wave64,isa_insts,dir_insts,dir_live,machine_ops,lift_ms,result,top_machine\n");
    let mut per: HashMap<String, [usize; 5]> = HashMap::new();
    let mut names: HashMap<&'static str, (usize, usize)> = HashMap::new();
    let mut reasons: HashMap<&'static str, usize> = HashMap::new();
    let mut fails: HashMap<String, usize> = HashMap::new();
    let (mut isa_all, mut machine_all) = (0usize, 0usize);
    for (i, r) in &rows {
        let top: Vec<String> = r.names.iter().take(5).map(|(n, c)| format!("{n}:{c}")).collect();
        let _ = writeln!(
            csv,
            "{i},{},{},{},{},{},{},{:.2},{},{}",
            r.stage,
            u8::from(r.wave64),
            r.isa,
            r.dir,
            r.live,
            r.machine,
            r.ms,
            r.result,
            top.join(" ")
        );
        let stage = if r.stage.is_empty() { "?".to_string() } else { r.stage.clone() };
        let e = per.entry(stage).or_default();
        e[0] += 1;
        if r.result == "ok" {
            e[1] += 1;
            if r.machine == 0 {
                e[2] += 1;
            }
            e[3] += r.isa;
            e[4] += r.machine;
            isa_all += r.isa;
            machine_all += r.machine;
        } else {
            let key: String = r.result.split(':').take(2).collect::<Vec<_>>().join(":");
            *fails.entry(key.chars().take(90).collect()).or_default() += 1;
        }
        for (n, c) in &r.names {
            let x = names.entry(n).or_default();
            x.0 += c;
            x.1 += 1;
        }
        for (n, c) in &r.reasons {
            *reasons.entry(n).or_default() += c;
        }
    }
    std::fs::write(out.join("rows.csv"), csv).expect("write rows");
    let mut md = String::new();
    let total = rows.len();
    let ok = rows.iter().filter(|r| r.1.result == "ok").count();
    let clean = rows.iter().filter(|r| r.1.result == "ok" && r.1.machine == 0).count();
    let _ = writeln!(md, "# lift census\n\ncontainers: {total} (every {every}th), {:.1} s with {threads} threads\n", t0.elapsed().as_secs_f64());
    let _ = writeln!(
        md,
        "lifted: {ok} ({:.1}%), zero Machine ops: {clean} ({:.1}% of all), Machine ops / ISA instructions of lifted: {machine_all} / {isa_all} ({:.2}%)\n",
        100.0 * ok as f64 / total.max(1) as f64,
        100.0 * clean as f64 / total.max(1) as f64,
        100.0 * machine_all as f64 / isa_all.max(1) as f64
    );
    let _ = writeln!(md, "| stage | containers | lifted | zero Machine | % zero Machine | Machine / ISA insts |\n|---|---:|---:|---:|---:|---:|");
    let mut stages: Vec<_> = per.into_iter().collect();
    stages.sort();
    for (s, e) in stages {
        let _ = writeln!(
            md,
            "| {s} | {} | {} | {} | {:.1}% | {:.2}% |",
            e[0],
            e[1],
            e[2],
            100.0 * e[2] as f64 / e[0].max(1) as f64,
            100.0 * e[4] as f64 / e[3].max(1) as f64
        );
    }
    let _ = writeln!(md, "\n## Lift failures (whole shader)\n\n| reason | containers |\n|---|---:|");
    let mut f: Vec<_> = fails.into_iter().collect();
    f.sort_by(|a, b| b.1.cmp(&a.1));
    for (r, c) in f.iter().take(30) {
        let _ = writeln!(md, "| {r} | {c} |");
    }
    let _ = writeln!(md, "\n## Machine opcodes (top 60)\n\n| opcode | instructions | containers |\n|---|---:|---:|");
    let mut n: Vec<_> = names.into_iter().collect();
    n.sort_by(|a, b| b.1.1.cmp(&a.1.1).then(a.0.cmp(b.0)));
    for (name, (c, k)) in n.iter().take(60) {
        let _ = writeln!(md, "| {name} | {c} | {k} |");
    }
    let _ = writeln!(md, "\n## Machine reasons\n\n| reason | instructions |\n|---|---:|");
    let mut r: Vec<_> = reasons.into_iter().collect();
    r.sort_by(|a, b| b.1.cmp(&a.1));
    for (name, c) in r {
        let _ = writeln!(md, "| {name} | {c} |");
    }
    std::fs::write(out.join("summary.md"), &md).expect("write summary");
    eprint!("{md}");
}
