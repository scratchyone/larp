//! `FINITE_MUL_PROVEN` (see `bitcode::opt::finite_mul_proven`) against the
//! title's own programs. Each target is translated three ways: without
//! `FINITE_MUL` (every legacy-multiply guard kept: the reference), with
//! `FINITE_MUL` as it was (`old`), and with the proven facts (`new`). Where
//! `old` and `new` differ, the final modules run on the CPU interpreter
//! (`bitcode::interp`), mostly with inputs biased to float edge cases (±0,
//! ±Inf, NaN, denormals, extremes), where a wrongly dropped guard would show.
//! Every run the reference finishes, without an integer division by zero,
//! must leave the same effects in `new`; the rows also count `old`'s
//! differences from the reference.
//!
//! Run by hand (it needs the title's shaders):
//! `FP_CORPUS=created-shaders.bin FP_TARGETS=hashes.txt FP_OUT=report.tsv
//! cargo test --release -p larp-shader --lib finite_proven_corpus -- --ignored --nocapture`
//! (`FP_TARGETS=all` for every program, `FP_STAGES=ms,ps` to keep some stages,
//! `FP_THREADS`, `FP_SEEDS` runs per mode).

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::io::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::bitcode::Module;
use super::bitcode::interp::run_special;
use super::bitcode::interp::run_narrow;
use super::TEST_SHADER_OPT;
use super::bitcode::opt::{FINITE_MUL, TEST_FINITE_MUL_PROVEN};
use crate::native::HwStage;

/// Blocks a run may enter.
const LIMIT: usize = 20_000;

thread_local! {
    static SEEDS: Cell<u64> = const { Cell::new(0) };
    static SEEN: RefCell<Option<Vec<Option<[u8; 32]>>>> = const { RefCell::new(None) };
}

/// The modes a module runs in: edge-case biased at full width, edge-case
/// biased with small values (both ways through compares with small
/// constants), and plain random bits.
const MODES: [(bool, u64); 3] = [(true, !0), (true, 0xff), (false, !0)];

/// Called with every module the translation writes on this thread: runs it
/// when a probe asked ([`SEEDS`] non-zero).
pub(crate) fn observe(m: &Module) {
    let seeds = SEEDS.get();
    if seeds == 0 {
        return;
    }
    let mut out = Vec::new();
    for (k, &(special, narrow)) in MODES.iter().enumerate() {
        let n = if k == 0 { seeds * 4 } else { seeds };
        for seed in 0..n {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if special {
                    run_special(m, seed, LIMIT, narrow)
                } else {
                    run_narrow(m, seed, LIMIT, narrow)
                }
            }));
            out.push(match r {
                Ok(rec) if rec.finished && rec.zero_divisions.is_empty() => {
                    let mut h = blake3::Hasher::new();
                    for (what, args) in &rec.effects {
                        h.update(&what.to_le_bytes());
                        h.update(&(args.len() as u64).to_le_bytes());
                        for a in args {
                            h.update(&a.to_le_bytes());
                        }
                    }
                    Some(*h.finalize().as_bytes())
                }
                _ => None,
            });
        }
    }
    SEEN.set(Some(out));
}

/// The three translations: without `FINITE_MUL`, as it was, and proven.
#[derive(Clone, Copy)]
enum Way {
    Off,
    Old,
    New,
}

type Runs = Option<Vec<Option<[u8; 32]>>>;

fn translate(raw: &[u8], way: Way, seeds: u64) -> Result<(Vec<u8>, Runs), String> {
    if matches!(way, Way::Off) {
        TEST_SHADER_OPT.set(Some(super::shader_opt() & !FINITE_MUL));
    }
    TEST_FINITE_MUL_PROVEN.set(matches!(way, Way::New));
    SEEDS.set(seeds);
    SEEN.set(None);
    let r = std::panic::catch_unwind(|| super::translate(raw));
    SEEDS.set(0);
    TEST_FINITE_MUL_PROVEN.set(true);
    TEST_SHADER_OPT.set(None);
    match r {
        Ok(Ok(h)) => Ok((h.dxil, SEEN.take())),
        Ok(Err(e)) => Err(format!("ERR {e}")),
        Err(_) => Err("PANIC".into()),
    }
}

fn hash_u64(raw: &[u8]) -> u64 {
    let h = blake3::hash(raw);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap())
}

#[test]
#[ignore = "needs the title's shaders: FP_CORPUS"]
fn finite_proven_corpus() {
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let Some(corpus) = env("FP_CORPUS") else {
        eprintln!("FP_CORPUS unset");
        return;
    };
    let targets = env("FP_TARGETS").unwrap_or_else(|| "all".into());
    let wanted: Option<HashSet<u64>> = (targets != "all").then(|| {
        std::fs::read_to_string(&targets)
            .unwrap()
            .lines()
            .filter_map(|l| u64::from_str_radix(l.split_whitespace().next()?, 16).ok())
            .collect()
    });
    let stages = env("FP_STAGES").unwrap_or_else(|| "cs,ms,ps,vs".into());
    let threads: usize = env("FP_THREADS").and_then(|v| v.parse().ok()).unwrap_or(3);
    let seeds: u64 = env("FP_SEEDS").and_then(|v| v.parse().ok()).unwrap_or(16);
    let out = env("FP_OUT").unwrap_or_else(|| "finite_proven.tsv".into());

    super::set_host_max_wave(32);
    super::set_host_hw_f16_rtz(true);
    super::set_host_native16(true);
    super::set_host_nvidia(true);
    super::set_view_heap_limit(999_999);
    super::set_view_title_limit(606_783);

    let bytes = std::fs::read(corpus).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let mut o = 8;
    let mut raws: Vec<&[u8]> = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        raws.push(&bytes[o..o + n]);
        o += n;
    }
    let mut seen = HashSet::new();
    let mut work = Vec::new();
    for raw in raws {
        let h = hash_u64(raw);
        if !seen.insert(h) || wanted.as_ref().is_some_and(|w| !w.contains(&h)) {
            continue;
        }
        let Ok(c) = crate::Container::parse(raw) else { continue };
        let Some(d) = c.part(crate::FourCC::DXIL) else { continue };
        let Ok(progs) = crate::native_programs(d.data) else { continue };
        let Some(stage) = progs.iter().map(|p| p.stage).find(|s| {
            matches!(s, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs)
        }) else {
            continue;
        };
        let st = format!("{stage:?}").to_lowercase();
        if stages.split(',').any(|s| s == st) {
            work.push((h, raw, st));
        }
    }
    eprintln!("targets {}", work.len());

    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((h, raw, st)) = work.get(i) else { break };
                    let row = match (translate(raw, Way::Old, 0), translate(raw, Way::New, 0)) {
                        (Ok((base, _)), Ok((new, _))) if base == new => {
                            format!("{h:016x}\t{st}\tsame\t{}\t{}\t0\t0\t0\t0", base.len(), new.len())
                        }
                        (Ok((base, _)), Ok((new, _))) => {
                            let off = translate(raw, Way::Off, seeds).ok().and_then(|x| x.1);
                            let old = translate(raw, Way::Old, seeds).ok().and_then(|x| x.1);
                            let n = translate(raw, Way::New, seeds).ok().and_then(|x| x.1);
                            let tally = |c: &Runs| -> (usize, usize, usize) {
                                let (mut compared, mut differ, mut lost) = (0, 0, 0);
                                match (&off, c) {
                                    (Some(b), Some(n)) => {
                                        for (x, y) in b.iter().zip(n) {
                                            let Some(x) = x else { continue };
                                            compared += 1;
                                            match y {
                                                Some(y) if y == x => {}
                                                Some(_) => differ += 1,
                                                None => lost += 1,
                                            }
                                        }
                                    }
                                    _ => differ = usize::MAX,
                                }
                                (compared, differ, lost)
                            };
                            let (compared, differ, lost) = tally(&n);
                            let old_differ = tally(&old).1;
                            format!(
                                "{h:016x}\t{st}\tchanged\t{}\t{}\t{compared}\t{differ}\t{lost}\t{old_differ}",
                                base.len(),
                                new.len()
                            )
                        }
                        (Err(a), Err(b)) if a == b => format!("{h:016x}\t{st}\tboth-fail\t{a}"),
                        (a, b) => format!(
                            "{h:016x}\t{st}\tSTATUS\t{:?}\t{:?}",
                            a.err(),
                            b.err()
                        ),
                    };
                    rows.lock().unwrap().push(row);
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort();
    let mut f = std::fs::File::create(&out).unwrap();
    let (mut changed, mut bad, mut old_bad) = (0, 0, 0);
    for r in &rows {
        writeln!(f, "{r}").unwrap();
        let c: Vec<&str> = r.split('\t').collect();
        if c[2] == "changed" {
            changed += 1;
            if c[6] != "0" || c[7] != "0" {
                bad += 1;
            }
            if c[8] != "0" {
                old_bad += 1;
            }
        } else if c[2] == "STATUS" {
            bad += 1;
        }
    }
    eprintln!("rows {} changed {changed} bad {bad} (FINITE_MUL as it was: {old_bad})", rows.len());
    assert_eq!(bad, 0, "see {out}");
}
