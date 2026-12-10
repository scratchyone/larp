//! [`super::bitcode::opt::LANE_REACH`] and [`super::bitcode::opt::GUARD_REGIONS`] against the
//! translation without them, over a corpus of console containers: every program is
//! translated both ways and, where the two modules differ,
//! both are run on the CPU ([`super::bitcode::interp`]) for each seed and must do the same
//! (the same effects in the same order, the same memory at the end, the same arguments
//! to every cross-lane read, and both finished).
//!
//! `cargo test --release -p larp-shader lane_reach_corpus -- --ignored --nocapture` with
//! - `LARP_REACH_CORPUS`: a `created-shaders.bin` (`VICPSHD1`, then length-prefixed
//!   containers);
//! - `LARP_REACH_HASHES` (optional): a file of program hashes (the first 8 bytes of the
//!   container's blake3, in hex, one a line, last word): only those;
//! - `LARP_REACH_BITS` (default both): the passes compared, as a number;
//! - `LARP_REACH_LIMIT` (default 200000): blocks a run may enter;
//! - `LARP_REACH_SEEDS` (default 2048), `LARP_REACH_THREADS` (default 4),
//!   `LARP_REACH_OUT` (default `lane_reach.tsv`): a row per program.

use std::cell::RefCell;
use std::collections::HashSet;
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::bitcode::Module;
use super::bitcode::interp;

/// Blocks a run may enter, unless `LARP_REACH_LIMIT` says otherwise: a run that enters more
/// is left unfinished, and one with more blocks to enter (a branch of its own around a
/// guarded run) can stop short of the end the other reached.
fn limit() -> usize {
    std::env::var("LARP_REACH_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000)
}

thread_local! {
    /// Seeds to run the next finished module with, and what each run did.
    static RUNS: RefCell<Option<(u64, Vec<u64>)>> = const { RefCell::new(None) };
}

/// What `m` does for each seed asked for on this thread, if any were ([`RUNS`]): a digest
/// per run, or `u64::MAX` for a run that did not finish. Seeds with odd numbers run with
/// values cut to 8 bits, so that branches comparing small numbers go both ways.
pub(super) fn note_runs(m: &Module) {
    RUNS.with_borrow_mut(|r| {
        let Some((seeds, out)) = r else { return };
        // (a translation that finishes a module more than once returns the last one)
        out.clear();
        for seed in 0..*seeds {
            let rec = if seed & 1 == 0 {
                interp::run(m, seed, limit())
            } else {
                interp::run_narrow(m, seed, limit(), 0xff)
            };
            out.push(if rec.finished { digest(&rec) } else { u64::MAX });
        }
    });
}

fn digest(rec: &interp::Record) -> u64 {
    let mut h = blake3::Hasher::new();
    for (what, args) in &rec.effects {
        h.update(&what.to_le_bytes());
        h.update(&(args.len() as u64).to_le_bytes());
        for a in args {
            h.update(&a.to_le_bytes());
        }
    }
    h.update(b"lanes");
    for (_, args) in &rec.lanes {
        h.update(&(args.len() as u64).to_le_bytes());
        for a in args {
            h.update(&a.to_le_bytes());
        }
    }
    u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
}

/// The DXIL of `raw` translated with `passes`, and the runs of its module.
fn translated(raw: &[u8], passes: u64, seeds: u64) -> Result<(Vec<u8>, Vec<u64>), String> {
    RUNS.set(Some((seeds, Vec::new())));
    let r = super::with_shader_opt(passes, || super::translate(raw));
    let runs = RUNS.take().map(|r| r.1).unwrap_or_default();
    r.map(|s| (s.dxil, runs)).map_err(|e| e.to_string())
}

fn program_hash(raw: &[u8]) -> u64 {
    u64::from_be_bytes(blake3::hash(raw).as_bytes()[..8].try_into().unwrap())
}

#[test]
#[ignore = "needs LARP_REACH_CORPUS"]
fn lane_reach_corpus() {
    let env = |k: &str| std::env::var(k).ok();
    let path = env("LARP_REACH_CORPUS").expect("LARP_REACH_CORPUS");
    let seeds: u64 = env("LARP_REACH_SEEDS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let threads: usize = env("LARP_REACH_THREADS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let bits: u64 = env("LARP_REACH_BITS")
        .and_then(|v| v.parse().ok())
        .unwrap_or(super::bitcode::opt::LANE_REACH | super::bitcode::opt::GUARD_REGIONS);
    let every = super::bitcode::opt::ALL | super::bitcode::opt::GUARD_REGIONS;
    let (new, old) = (every | bits, every & !bits);
    let out = env("LARP_REACH_OUT").unwrap_or_else(|| "lane_reach.tsv".into());
    let only: Option<HashSet<u64>> = env("LARP_REACH_HASHES").map(|f| {
        std::fs::read_to_string(f)
            .unwrap()
            .lines()
            .filter_map(|l| u64::from_str_radix(l.split_whitespace().last()?, 16).ok())
            .collect()
    });
    super::set_host_max_wave(32);
    super::set_host_hw_f16_rtz(true);
    super::set_host_native16(true);
    super::set_host_nvidia(true);
    super::set_view_heap_limit(999_999);
    super::set_view_title_limit(606_783);
    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let (mut o, mut all, mut seen) = (8, Vec::new(), HashSet::new());
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        let raw = &bytes[o..o + n];
        o += n;
        let h = program_hash(raw);
        if seen.insert(h) && only.as_ref().is_none_or(|s| s.contains(&h)) {
            all.push((h, raw));
        }
    }
    eprintln!("{} programs, {seeds} seeds", all.len());
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    let wrong = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(h, raw)) = all.get(i) else { break };
                    let off = std::panic::catch_unwind(|| translated(raw, old, 0));
                    let on = std::panic::catch_unwind(|| translated(raw, new, 0));
                    let row = match (off, on) {
                        (Ok(Ok((a, _))), Ok(Ok((b, _)))) if a == b => {
                            format!("{h:016x}\tsame\t{}", a.len())
                        }
                        (Ok(Ok((a, _))), Ok(Ok((b, _)))) => {
                            let ra = std::panic::catch_unwind(|| translated(raw, old, seeds));
                            let rb = std::panic::catch_unwind(|| translated(raw, new, seeds));
                            match (ra, rb) {
                                (Ok(Ok((_, ra))), Ok(Ok((_, rb)))) => {
                                    let both = ra
                                        .iter()
                                        .zip(&rb)
                                        .filter(|(x, y)| **x != u64::MAX && **y != u64::MAX);
                                    let (mut ran, mut differ) = (0, 0);
                                    for (x, y) in both {
                                        ran += 1;
                                        differ += usize::from(x != y);
                                    }
                                    let unfinished = ra
                                        .iter()
                                        .zip(&rb)
                                        .filter(|(x, y)| (**x == u64::MAX) != (**y == u64::MAX))
                                        .count();
                                    if differ > 0 || unfinished > 0 {
                                        wrong.fetch_add(1, Ordering::Relaxed);
                                    }
                                    format!(
                                        "{h:016x}\tchanged\t{}\t{}\t{ran}\t{differ}\t{unfinished}",
                                        a.len(),
                                        b.len()
                                    )
                                }
                                _ => {
                                    wrong.fetch_add(1, Ordering::Relaxed);
                                    format!("{h:016x}\tRUNFAIL")
                                }
                            }
                        }
                        (Ok(Err(e)), Ok(Err(f))) => format!(
                            "{h:016x}\terr\t{}\t{}",
                            e.replace(['\t', '\n'], " "),
                            f.replace(['\t', '\n'], " ")
                        ),
                        (off, on) => {
                            wrong.fetch_add(1, Ordering::Relaxed);
                            let say = |r: &std::thread::Result<
                                Result<(Vec<u8>, Vec<u64>), String>,
                            >| match r {
                                Ok(Ok(_)) => "ok".to_string(),
                                Ok(Err(e)) => e.replace(['\t', '\n'], " "),
                                Err(_) => "panic".to_string(),
                            };
                            format!("{h:016x}\tDIFFERENT\t{}\t{}", say(&off), say(&on))
                        }
                    };
                    rows.lock().unwrap().push(row);
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort();
    let mut f = std::fs::File::create(&out).unwrap();
    for r in &rows {
        writeln!(f, "{r}").unwrap();
    }
    let wrong = wrong.into_inner();
    eprintln!("{} rows, {wrong} wrong, written to {out}", rows.len());
    assert_eq!(wrong, 0);
}
