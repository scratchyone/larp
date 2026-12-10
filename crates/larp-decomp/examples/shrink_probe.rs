//! T3c's size probe: for every `--every N`th container (offset `--offset`), today's
//! translation and the lifted path exactly as `check::LiftEmit` builds it (lift, T2's
//! rewrite, emit, larp-midir, clean-up). With `SHRINK_VALIDATE=1` the candidate also goes
//! through T4's checker (`check::translate_measured`) and the verdict is printed.
//! `--dump <dir>` writes `<i>.ref.dxil` and `<i>.cand.dxil` (game-derived: private box only,
//! delete after). Prints counts and verdict kinds only.
//!
//! cargo run --release -p larp-decomp --example shrink_probe -- <file> [--every 8] [--threads 4] [--dump dir]

use larp_decomp::check::{LiftEmit, Pipeline, Verdict, translate_measured};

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
    s.chars().filter(|c| *c != '\t' && *c != '\n').take(400).collect()
}

fn row(i: usize, c: &[u8], dump: Option<&str>, validate: bool) -> String {
    let dump_ref = std::env::var_os("SHRINK_DUMP_REF").is_some();
    if dump_ref
        && let Some(d) = dump
        && let Ok(r) = larp_shader::emit::translate(c)
    {
        let _ = std::fs::write(format!("{d}/{i}.ref.dxil"), &r.dxil);
        if std::env::var_os("SHRINK_REF_ONLY").is_some() {
            return format!("{i}\t{:?}\tref\t{}\t0\t", r.stage, r.dxil.len());
        }
    }
    if std::env::var_os("SHRINK_ALL").is_none()
        && let Some(why) = larp_decomp::candidate::invariant_outputs(c)
    {
        return format!("{i}\t?\tinvariant\t0\t0\t{why}");
    }
    let Ok(reference) = larp_shader::emit::translate(c) else {
        return format!("{i}\t?\treference-error\t0\t0\t");
    };
    let stage = format!("{:?}", reference.stage);
    let (kind, cand, why) = if validate {
        let m = translate_measured(c);
        let kind = match &m.verdict {
            Verdict::Proven => "proven".to_owned(),
            Verdict::Tested { .. } => "tested".to_owned(),
            Verdict::Failed(_) => "failed".to_owned(),
            Verdict::Fallback(_) => "fallback".to_owned(),
        };
        let why = match &m.verdict {
            Verdict::Proven => String::new(),
            Verdict::Tested { unproven } => unproven.join(";"),
            Verdict::Failed(w) | Verdict::Fallback(w) => w.clone(),
        };
        let mm = m.rules.iter().filter(|r| r.contains("FMinMaxReference") || r.contains("FMed3Reference")).count();
        let why = if mm > 0 { format!("[ref-minmax] {why}") } else { why };
        (kind, m.lifted_dxil, why)
    } else {
        match LiftEmit.make(c) {
            Ok(m) => {
                let mut t2: std::collections::BTreeMap<String, usize> = Default::default();
                for r in m.rules.iter().filter_map(|r| r.strip_prefix("T2:")) {
                    *t2.entry(r.split('@').next().unwrap_or(r).to_owned()).or_default() += 1;
                }
                let t2 = t2.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(",");
                ("emitted".to_owned(), Some(m.shader.dxil), t2)
            }
            Err(e) => ("fallback".to_owned(), None, e),
        }
    };
    if let (Some(d), Some(x)) = (dump, &cand) {
        let _ = std::fs::write(format!("{d}/{i}.ref.dxil"), &reference.dxil);
        let _ = std::fs::write(format!("{d}/{i}.cand.dxil"), x);
    }
    format!("{i}\t{stage}\t{kind}\t{}\t{}\t{}", reference.dxil.len(), cand.as_ref().map_or(0, |x| x.len()), short(&why))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str, d: usize| args.iter().position(|a| a == name).and_then(|k| args.get(k + 1)).and_then(|v| v.parse().ok()).unwrap_or(d);
    let dump = args.iter().position(|a| a == "--dump").and_then(|k| args.get(k + 1)).cloned();
    let every = opt("--every", 8);
    let offset = opt("--offset", 0);
    let threads = opt("--threads", 4);
    let only = opt("--only", usize::MAX);
    let validate = std::env::var("SHRINK_VALIDATE").is_ok_and(|v| v == "1");
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(opt("--title-limit", 606_782) as u32);
    let list: Vec<usize> = std::env::var("SHRINK_ONLY")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_default();
    let picked: Vec<(usize, Vec<u8>)> = containers(&args[1])
        .into_iter()
        .enumerate()
        .filter(|(i, _)| {
            if only != usize::MAX {
                *i == only
            } else if !list.is_empty() {
                list.contains(i)
            } else {
                i % every == offset
            }
        })
        .collect();
    println!("i\tstage\tkind\tref_bytes\tcand_bytes\twhy");
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            std::thread::Builder::new()
                .stack_size(1 << 29)
                .spawn_scoped(s, || loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((i, c)) = picked.get(k) else { break };
                    let r = std::panic::catch_unwind(|| row(*i, c, dump.as_deref(), validate))
                        .unwrap_or_else(|_| format!("{i}\t?\tpanic\t0\t0\t"));
                    use std::io::Write;
                    let mut out = std::io::stdout().lock();
                    let _ = writeln!(out, "{r}");
                    let _ = out.flush();
                })
                .expect("thread");
        }
    });
}
