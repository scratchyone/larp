//! selfcheck <created-shaders.bin> <out.csv> [threads] [every]
//!
//! `LIFT=1`: the candidate is T1's lift + T3's emitter (`check::LiftEmit`).
//!
//! Runs the checker (`larp_decomp::check`) over a shader dump with the
//! reference's own module as the candidate (`SelfCheck`): which modules the
//! SMT translation validation can encode and prove, how long validation
//! takes, and whether translating with the decomp hook installed gives the
//! same bytes as without. Reads the user's own dump; writes counts only.
//! Settings as the census: wave32, view heap limit 999999, title limit
//! `CENSUS_TITLE` (default 606782).
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_decomp::check::{LiftEmit, Pipeline, Policy, SelfCheck, Verdict, translate_measured_with};

fn category(v: &Verdict) -> String {
    let r = v.reason();
    let r: String = r.chars().map(|c| if c.is_ascii_digit() { 'N' } else { c }).collect();
    r.chars().take(140).collect::<String>().replace([',', '\n', '"'], ";")
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let mut o = 8;
    let mut cs = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    let threads: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(1);
    let every: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(8);
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(
        std::env::var("CENSUS_TITLE").ok().and_then(|v| v.parse().ok()).unwrap_or(606_782),
    );
    let smt_ms: u64 = std::env::var("SMT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(10_000);
    let seeds: u64 = std::env::var("SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let policy = Policy {
        smt_ms,
        plan: larp_shader::emit::bitcode::check_bridge::Plan { seeds, ..Default::default() },
        ..Policy::default()
    };
    // RESUME=1: skip the containers the `.part` file already has
    let done: std::collections::HashSet<usize> = if std::env::var("RESUME").is_ok_and(|v| v == "1") {
        std::fs::read_to_string(format!("{}.part", a[2]))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| l.split(',').next()?.parse().ok())
            .collect()
    } else {
        Default::default()
    };
    // ONLY=i,j,..: just those containers
    let only: Option<Vec<usize>> = std::env::var("ONLY").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect());
    let idx: Vec<usize> = (0..cs.len())
        .filter(|i| i % every == 0 && !done.contains(i) && only.as_ref().is_none_or(|o| o.contains(i)))
        .collect();
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            std::thread::Builder::new().stack_size(512 << 20).spawn_scoped(s, || {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&i) = idx.get(k) else { break };
                    let c = cs[i];
                    let r = std::panic::catch_unwind(|| {
                        let m = if std::env::var("LIFT").is_ok_and(|v| v == "1") {
                            translate_measured_with(c, &mut LiftEmit as &mut dyn Pipeline, &policy)
                        } else {
                            translate_measured_with(c, &mut SelfCheck as &mut dyn Pipeline, &policy)
                        };
                        let same = match (&m.reference, &m.lifted_dxil) {
                            (Ok(h), Some(d)) => (h.dxil == *d).to_string(),
                            _ => String::new(),
                        };
                        let stage = m.reference.as_ref().map(|h| format!("{:?}", h.stage)).unwrap_or_default();
                        format!(
                            "{i},{stage},{},{},{same},{:.1},{:.1},{:.1},{:.1}",
                            m.verdict.label(),
                            category(&m.verdict),
                            m.ms_reference,
                            m.ms_validate,
                            m.ms_smt,
                            m.ms_diff
                        )
                    });
                    let row = r.unwrap_or_else(|_| format!("{i},,panic,,,,,,"));
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(format!("{}.part", a[2])) {
                        let _ = writeln!(f, "{row}");
                    }
                    rows.lock().unwrap().push((i, row));
                }
            }).unwrap();
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort();
    let mut f = std::fs::File::create(&a[2]).unwrap();
    writeln!(f, "i,stage,verdict,reason,same_bytes_with_hook,ms_reference,ms_validate,ms_smt,ms_diff").unwrap();
    for (_, r) in rows {
        writeln!(f, "{r}").unwrap();
    }
    eprintln!("{} containers in {:.1} s", idx.len(), t0.elapsed().as_secs_f64());
}
