//! `fuzz-oracle DIR --corpus C [--jobs N] [--only NAME] [--float-mode HEX] [--ieee 0|1] [--dx10-clamp 0|1]`
//!
//! The console-semantics oracle for `fuzz-diff exec --oracle DIR`: for each
//! world `DIR/<program>/s<seed>/` (written by `fuzz-diff world`), runs the
//! program (`C/<program>`) with rdna2-sem and writes `<key>.out` for every
//! writable buffer. A program the oracle cannot decide gets
//! `DIR/<program>/oracle-unsupported` (the reason) and no `.out` files; a world
//! whose values went through a transcendental gets `oracle-inexact` (function
//! and count per line). `DIR/oracle.tsv` lists every world.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use larp_shader_oracle as oracle;

fn die(m: &str) -> ! {
    eprintln!("fuzz-oracle: {m}");
    std::process::exit(2)
}

fn seeds(dir: &Path) -> Vec<(u64, PathBuf)> {
    let mut v: Vec<(u64, PathBuf)> = std::fs::read_dir(dir)
        .map(|r| {
            r.filter_map(|e| e.ok())
                .filter_map(|e| {
                    let n = e.file_name().to_string_lossy().into_owned();
                    let s = n.strip_prefix('s')?.parse().ok()?;
                    e.path().join("world.txt").is_file().then(|| (s, e.path()))
                })
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

/// One program's worlds: tsv lines.
fn program(name: &str, dir: &Path, container: &Path, cfg: &oracle::Config) -> Vec<String> {
    let _ = std::fs::remove_file(dir.join("oracle-unsupported"));
    let worlds = seeds(dir);
    let mut lines = Vec::new();
    let give_up = |why: &str, lines: &mut Vec<String>| {
        for (_, d) in &worlds {
            for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "out") || p.file_name().is_some_and(|f| f == "oracle-inexact") {
                    let _ = std::fs::remove_file(p);
                }
            }
        }
        std::fs::write(dir.join("oracle-unsupported"), format!("oracle-unsupported: {why}\n")).unwrap();
        lines.push(format!("{name}\t-\tunsupported\t0\t0\t{}\t-", why.replace(['\t', '\n'], " ")));
    };
    let bytes = match std::fs::read(container) {
        Ok(b) => b,
        Err(e) => {
            give_up(&format!("container {}: {e}", container.display()), &mut lines);
            return lines;
        }
    };
    let p = match larp_shader_fuzz::diff::program(&bytes) {
        Ok(p) => p,
        Err(e) => {
            give_up(&format!("program: {e}"), &mut lines);
            return lines;
        }
    };
    for (seed, d) in &worlds {
        let t0 = Instant::now();
        let r = oracle::read_world(d).map_err(oracle::Unsupported).and_then(|w| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| oracle::run(&p, &w, cfg))).unwrap_or_else(|e| {
                let m = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                    .unwrap_or_default();
                Err(oracle::Unsupported(format!("interpreter panic: {m}")))
            })
        });
        let ms = t0.elapsed().as_millis();
        match r {
            Ok(o) => {
                for (k, b) in &o.outputs {
                    std::fs::write(d.join(format!("{k}.out")), b).unwrap();
                }
                let inexact: Vec<String> = o.inexact.iter().map(|(k, n)| format!("{k} {n}")).collect();
                if inexact.is_empty() {
                    let _ = std::fs::remove_file(d.join("oracle-inexact"));
                } else {
                    std::fs::write(d.join("oracle-inexact"), inexact.join("\n") + "\n").unwrap();
                }
                let texel_reads = o.texel_reads;
                lines.push(format!(
                    "{name}\t{seed}\t{}\t{}\t{ms}\t{}\t{texel_reads}",
                    if inexact.is_empty() { "ok" } else { "inexact" },
                    o.steps,
                    inexact.join(",")
                ));
            }
            Err(e) => {
                lines.clear();
                give_up(&format!("seed {seed}: {e}"), &mut lines);
                return lines;
            }
        }
    }
    lines
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut dir = None;
    let mut corpus = None;
    let mut jobs = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut only: Option<String> = None;
    let mut cfg = oracle::Config::default();
    let mut i = 0;
    while i < args.len() {
        let v = || args.get(i + 1).cloned().unwrap_or_else(|| die(&format!("{} needs a value", args[i])));
        match args[i].as_str() {
            "--corpus" => corpus = Some(PathBuf::from(v())),
            "--jobs" => jobs = v().parse().unwrap_or_else(|_| die("--jobs N")),
            "--only" => only = Some(v()),
            "--ieee" => cfg.ieee = v() == "1",
            // A host's float rules instead of the console's (0xf0 keeps every denormal),
            // to tell a host-model difference from a wrong oracle setup.
            "--float-mode" => {
                cfg.float_mode = u8::from_str_radix(v().trim_start_matches("0x"), 16).unwrap_or_else(|_| die("--float-mode HEX"))
            }
            "--dx10-clamp" => cfg.dx10_clamp = v() == "1",
            "--max-steps" => cfg.max_steps = v().parse().unwrap_or_else(|_| die("--max-steps N")),
            a if !a.starts_with("--") && dir.is_none() => {
                dir = Some(PathBuf::from(a));
                i += 1;
                continue;
            }
            a => die(&format!("unknown argument {a}")),
        }
        i += 2;
    }
    let dir = dir.unwrap_or_else(|| die("fuzz-oracle DIR --corpus C [--jobs N] [--only NAME]"));
    let corpus = corpus.unwrap_or_else(|| die("--corpus C is required"));
    let mut progs: Vec<(String, PathBuf)> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| die(&format!("{}: {e}", dir.display())))
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_dir())
        .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
        .filter(|(n, _)| only.as_ref().is_none_or(|o| o == n))
        .collect();
    progs.sort();
    std::panic::set_hook(Box::new(|_| {}));
    let next = AtomicUsize::new(0);
    let lines = Mutex::new(Vec::new());
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..jobs.max(1) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((name, d)) = progs.get(i) else { break };
                    let l = program(name, d, &corpus.join(name), &cfg);
                    for x in &l {
                        eprintln!("{x}");
                    }
                    lines.lock().unwrap().extend(l);
                }
            });
        }
    });
    let mut lines = lines.into_inner().unwrap();
    lines.sort();
    let count = |k: &str| lines.iter().filter(|l| l.split('\t').nth(2) == Some(k)).count();
    eprintln!(
        "fuzz-oracle: {} programs in {:.1} s: worlds ok {}, inexact {}; programs unsupported {}",
        progs.len(),
        t0.elapsed().as_secs_f64(),
        count("ok"),
        count("inexact"),
        count("unsupported")
    );
    let mut t = String::from("program\tseed\tstatus\tsteps\tms\tnote\ttexel_reads\n");
    for l in &lines {
        t.push_str(l);
        t.push('\n');
    }
    let file = if only.is_some() { "oracle.only.tsv" } else { "oracle.tsv" };
    std::fs::write(dir.join(file), t).unwrap();
}
