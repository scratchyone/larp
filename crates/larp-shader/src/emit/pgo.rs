//! Offline profile-guided search over the clean-up of hot programs: for
//! each program a profile names, translations with other sets of passes
//! (`LARP_SHADER_OPT`), more rounds of the clean-up, and plain IEEE
//! products for the console's legacy multiplies (`LARP_IEEE_MUL`), each
//! checked against the default translation on the CPU interpreter
//! (`bitcode::interp`) and by `dxv`, and the cheapest by a static cost
//! proxy kept as a `shader-replace` container.
//!
//! Run by hand (it needs the title's shaders):
//! `PGO_CORPUS=created-shaders.bin PGO_TARGETS=top.txt PGO_OUT=out PGO_DXV=/opt/dxc/bin/dxv
//! cargo test --release -p larp-shader --lib pgo_superopt -- --ignored --nocapture`

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::bitcode::opt::ALL;
use super::bitcode::pgo::{self, Cost, Probe, Run, Seen};
use super::{HostShader, TEST_SHADER_OPT};
use crate::native::HwStage;

/// One way of translating a program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Cfg {
    mask: u32,
    rounds: u32,
    ieee: bool,
}

impl Cfg {
    const BASE: Cfg = Cfg {
        mask: ALL,
        rounds: 1,
        ieee: false,
    };
    fn label(&self) -> String {
        let mut s = String::from("all");
        for b in 0..32 {
            if ALL >> b & 1 != 0 && self.mask >> b & 1 == 0 {
                let _ = write!(s, "-{}", 1u32 << b);
            }
        }
        if self.rounds > 1 {
            let _ = write!(s, " x{}", self.rounds);
        }
        if self.ieee {
            s.push_str(" +ieee_mul");
        }
        s
    }
}

/// The interpreter's verdict on a candidate against the default translation.
#[derive(Debug, Clone, Default)]
struct Verdict {
    /// Runs the default finished without undefined behaviour, compared.
    compared: usize,
    /// Of those, runs whose effects differ.
    differ: usize,
    /// Runs left out of the comparison (full-width seeds only for plain IEEE
    /// products) that differ: a factor of zero meeting the guard.
    differ_outside: usize,
    note: Option<String>,
}

#[derive(Debug, Clone)]
struct Cand {
    cfg: Cfg,
    dxil: Vec<u8>,
    cost: Cost,
    same_binding: bool,
    verdict: Verdict,
    dxv: Result<(), String>,
    same_as: Option<String>,
    /// Runs compared with the lowering without the clean-up, and differing.
    vs_noopt: Option<(usize, usize)>,
}

impl Cand {
    fn valid(&self) -> bool {
        self.same_binding
            && self.verdict.differ == 0
            && self.verdict.compared >= MIN_COMPARED
            && self.dxv.is_ok()
    }
}

const MIN_COMPARED: usize = 8;
/// Random sets of three to five passes left out, per program.
const RANDOM_SETS: usize = 24;

fn env(k: &str) -> Option<String> {
    std::env::var(k).ok().filter(|v| !v.is_empty())
}

fn hash_u64(raw: &[u8]) -> u64 {
    let h = blake3::hash(raw);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap())
}

fn stage_name(s: HwStage) -> &'static str {
    match s {
        HwStage::Vs => "vertex",
        HwStage::Ps => "pixel",
        HwStage::Cs => "compute",
        HwStage::Ms => "mesh",
        _ => "other",
    }
}

/// The console name the container carries (`<name>_Wrapped`), if any.
fn console_name(raw: &[u8]) -> String {
    raw.windows(8)
        .position(|w| w == b"_Wrapped")
        .map(|e| {
            let mut s = e;
            while s > 0 && (raw[s - 1].is_ascii_alphanumeric() || raw[s - 1] == b'_') {
                s -= 1;
            }
            String::from_utf8_lossy(&raw[s..e]).into_owned()
        })
        .unwrap_or_default()
}

/// A score of `c` against the default `b`: 1.0 is the default, lower is
/// cheaper. Peak live values weigh most (occupancy), then memory reads,
/// instructions, barriers and bytes.
fn score(c: &Cost, bytes: usize, b: &Cost, base_bytes: usize) -> f64 {
    let r = |x: f64, y: f64| {
        if y > 0.0 {
            x / y
        } else if x == 0.0 {
            1.0
        } else {
            2.0
        }
    };
    let mem = |c: &Cost| f64::from(c.mem_loads) + 0.25 * f64::from(c.cb_loads);
    0.40 * r(f64::from(c.peak_live), f64::from(b.peak_live))
        + 0.25 * r(mem(c), mem(b))
        + 0.10 * r(f64::from(c.barriers), f64::from(b.barriers))
        + 0.20 * r(f64::from(c.insts), f64::from(b.insts))
        + 0.05 * r(bytes as f64, base_bytes as f64)
}

/// No worse than the default where a card pays most: live values, memory
/// reads, barriers.
fn admissible(c: &Cost, b: &Cost) -> bool {
    c.peak_live <= b.peak_live && c.mem_loads <= b.mem_loads && c.barriers <= b.barriers
}

fn compare(base: &[Run], cand: &[Run], full_only: bool) -> Verdict {
    let mut v = Verdict::default();
    let by: HashMap<(u64, u64), &Run> = cand.iter().map(|r| ((r.narrow, r.seed), r)).collect();
    for b in base {
        if !b.finished || b.undefined {
            continue;
        }
        let same = by
            .get(&(b.narrow, b.seed))
            .is_some_and(|c| c.finished && c.digest == b.digest);
        if full_only && b.narrow != !0 {
            if !same {
                v.differ_outside += 1;
            }
            continue;
        }
        v.compared += 1;
        if !same {
            v.differ += 1;
        }
    }
    v
}

struct Ctx {
    probe: Probe,
    dxv: PathBuf,
    tmp: PathBuf,
}

fn translate_with(raw: &[u8], cfg: Cfg, probe: &Probe) -> Result<(HostShader, Seen), String> {
    TEST_SHADER_OPT.set(Some(cfg.mask));
    super::shader::PGO_ROUNDS.set(cfg.rounds);
    super::lower::set_test_ieee_mul(Some(cfg.ieee));
    pgo::ask(Some(probe.clone()));
    let r = std::panic::catch_unwind(|| super::translate(raw));
    let seen = pgo::take();
    pgo::ask(None);
    TEST_SHADER_OPT.set(None);
    super::shader::PGO_ROUNDS.set(1);
    super::lower::set_test_ieee_mul(None);
    match r {
        Ok(Ok(h)) => seen
            .map(|s| (h, s))
            .ok_or_else(|| "no module observed".into()),
        Ok(Err(e)) => Err(format!("translation error: {e}")),
        Err(_) => Err("translation panicked".into()),
    }
}

fn dxv(ctx: &Ctx, dxil: &[u8], tag: &str) -> Result<(), String> {
    let p = ctx.tmp.join(format!("{tag}.dxil"));
    std::fs::write(&p, dxil).map_err(|e| e.to_string())?;
    let lib = ctx
        .dxv
        .parent()
        .and_then(|b| b.parent())
        .map(|d| d.join("lib"))
        .unwrap_or_default();
    let o = Command::new(&ctx.dxv)
        .arg(&p)
        .env("LD_LIBRARY_PATH", lib)
        .output()
        .map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&p);
    if o.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&o.stderr)
            .lines()
            .chain(String::from_utf8_lossy(&o.stdout).lines())
            .take(3)
            .collect::<Vec<_>>()
            .join(" | "))
    }
}

struct Search<'a> {
    raw: &'a [u8],
    ctx: &'a Ctx,
    tag: String,
    base: HostShader,
    base_seen: Seen,
    cands: Vec<Cand>,
    by_dxil: HashMap<[u8; 32], usize>,
    tried: HashMap<Cfg, usize>,
    noopt: Option<Vec<Run>>,
}

impl Search<'_> {
    fn score(&self, c: &Cand) -> f64 {
        score(
            &c.cost,
            c.dxil.len(),
            &self.base_seen.cost,
            self.base.dxil.len(),
        )
    }

    /// Translates with `cfg` and checks it; the index of its candidate.
    fn eval(&mut self, cfg: Cfg) -> Option<usize> {
        if let Some(&i) = self.tried.get(&cfg) {
            return Some(i);
        }
        let (h, seen) = match translate_with(self.raw, cfg, &self.ctx.probe) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("{} {}: {e}", self.tag, cfg.label());
                return None;
            }
        };
        let key = *blake3::hash(&h.dxil).as_bytes();
        if let Some(&i) = self.by_dxil.get(&key) {
            let mut c = self.cands[i].clone();
            c.same_as = Some(
                self.cands[i]
                    .same_as
                    .clone()
                    .unwrap_or_else(|| self.cands[i].cfg.label()),
            );
            c.cfg = cfg;
            // same bytes, same checks; plain IEEE products are judged on
            // their own domain
            if cfg.ieee != self.cands[i].cfg.ieee {
                c.verdict = compare(&self.base_seen.runs, &seen.runs, cfg.ieee);
            }
            self.cands.push(c);
            let n = self.cands.len() - 1;
            self.tried.insert(cfg, n);
            return Some(n);
        }
        let mut a = self.base.clone();
        a.dxil.clear();
        let mut b = h.clone();
        b.dxil.clear();
        let mut verdict = compare(&self.base_seen.runs, &seen.runs, cfg.ieee);
        if let Some(e) = &seen.interp_failed {
            verdict.note = Some(format!("interpreter: {e}"));
            verdict.differ += 1;
        }
        let dxv = dxv(
            self.ctx,
            &h.dxil,
            &format!("{}-{:x}", self.tag, std::process::id()),
        );
        let vs_noopt = self.noopt.as_ref().map(|n| {
            let v = compare(n, &seen.runs, false);
            (v.compared, v.differ)
        });
        let c = Cand {
            cfg,
            dxil: h.dxil,
            cost: seen.cost,
            same_binding: a == b,
            verdict,
            dxv,
            same_as: None,
            vs_noopt,
        };
        self.cands.push(c);
        let n = self.cands.len() - 1;
        self.by_dxil.insert(key, n);
        self.tried.insert(cfg, n);
        Some(n)
    }
}

/// What the search found for one program.
struct Found {
    json: String,
    files: Vec<(String, Vec<u8>)>,
}

fn search(h: u64, raw: &[u8], stage: HwStage, ctx: &Ctx) -> Found {
    let tag = format!("{h:016x}");
    let st = stage_name(stage);
    let name = console_name(raw);
    let t0 = std::time::Instant::now();
    let base = match translate_with(raw, Cfg::BASE, &ctx.probe) {
        Ok(x) => x,
        Err(e) => {
            return Found {
                json: format!(
                    "{{\"hash\":\"{tag}\",\"stage\":\"{st}\",\"name\":\"{name}\",\"error\":{e:?}}}"
                ),
                files: vec![],
            };
        }
    };
    let mut s = Search {
        raw,
        ctx,
        tag: tag.clone(),
        base: base.0.clone(),
        base_seen: base.1.clone(),
        cands: vec![],
        by_dxil: HashMap::new(),
        tried: HashMap::new(),
        noopt: None,
    };
    // the default checked against itself: a second translation must give
    // the same runs (determinism) and pass dxv
    let b = s.eval(Cfg::BASE).expect("default translates twice");
    // the lowering without the clean-up, for telling which side of a
    // difference moved (reported, never a candidate)
    let noopt = translate_with(
        raw,
        Cfg {
            mask: ALL & !super::bitcode::opt::MODULE,
            ..Cfg::BASE
        },
        &ctx.probe,
    )
    .ok();
    let base_vs_noopt = noopt
        .as_ref()
        .map(|(_, n)| compare(&n.runs, &s.base_seen.runs, false));
    s.noopt = noopt.map(|(_, n)| n.runs);
    let base_ok = s.cands[b].valid();
    let bits: Vec<u32> = (0..32)
        .map(|b| 1u32 << b)
        .filter(|b| ALL & b != 0)
        .collect();
    if base_ok {
        // each pass left out, and more rounds of all of them
        for &bit in &bits {
            s.eval(Cfg {
                mask: ALL & !bit,
                ..Cfg::BASE
            });
        }
        for rounds in [2, 3] {
            s.eval(Cfg {
                rounds,
                ..Cfg::BASE
            });
        }
        // the passes whose absence changes this program, in pairs and in
        // random sets, then greedily: leave out together the passes that
        // cost this program
        let active: Vec<u32> = bits
            .iter()
            .copied()
            .filter(|&bit| {
                s.tried
                    .get(&Cfg {
                        mask: ALL & !bit,
                        ..Cfg::BASE
                    })
                    .is_some_and(|&i| s.cands[i].same_as.is_none())
            })
            .collect();
        for (k, &a) in active.iter().enumerate() {
            for &b in &active[k + 1..] {
                s.eval(Cfg {
                    mask: ALL & !a & !b,
                    ..Cfg::BASE
                });
            }
        }
        let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ h;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        if active.len() > 2 {
            for _ in 0..RANDOM_SETS {
                let k = 3 + (next() % 3) as usize;
                let mut mask = ALL;
                for _ in 0..k {
                    mask &= !active[(next() % active.len() as u64) as usize];
                }
                s.eval(Cfg { mask, ..Cfg::BASE });
            }
        }
        let mut gains: Vec<(f64, u32)> = bits
            .iter()
            .filter_map(|&bit| {
                let i = *s.tried.get(&Cfg {
                    mask: ALL & !bit,
                    ..Cfg::BASE
                })?;
                let c = &s.cands[i];
                (c.valid() && s.score(c) < 1.0 - 1e-9).then(|| (s.score(c), bit))
            })
            .collect();
        gains.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut cur = best(&s, false).map_or(Cfg::BASE, |i| s.cands[i].cfg);
        let mut cur_score = best(&s, false).map_or(1.0, |i| s.score(&s.cands[i]));
        for &(_, bit) in &gains {
            let next = Cfg {
                mask: cur.mask & !bit,
                ..cur
            };
            if let Some(i) = s.eval(next) {
                let c = &s.cands[i];
                if c.valid() && s.score(c) < cur_score - 1e-9 {
                    cur = next;
                    cur_score = s.score(c);
                }
            }
        }
        if cur != Cfg::BASE {
            s.eval(Cfg { rounds: 2, ..cur });
        }
        // plain IEEE products, on the default and on the best exact set
        let best_exact = best(&s, false).map(|i| s.cands[i].cfg).unwrap_or(Cfg::BASE);
        s.eval(Cfg {
            ieee: true,
            ..Cfg::BASE
        });
        if best_exact != Cfg::BASE {
            s.eval(Cfg {
                ieee: true,
                ..best_exact
            });
        }
        // and the passes left out once more under them, for those that
        // cost this program
        for &(_, bit) in gains.iter().take(4) {
            s.eval(Cfg {
                mask: ALL & !bit,
                ieee: true,
                ..Cfg::BASE
            });
        }
    }
    let exact = best(&s, false);
    let aggr = best(&s, true);
    let mut files = vec![(format!("{tag}.{st}.base.dxil"), s.base.dxil.clone())];
    if let Some(i) = exact {
        files.push((format!("{tag}.{st}.exact.dxil"), s.cands[i].dxil.clone()));
    }
    if let Some(i) = aggr {
        files.push((
            format!("{tag}.{st}.aggressive.dxil"),
            s.cands[i].dxil.clone(),
        ));
    }
    let mut j = String::new();
    let _ = write!(
        j,
        "{{\"hash\":\"{tag}\",\"stage\":\"{st}\",\"name\":{name:?},\"secs\":{:.1},\"base_ok\":{base_ok},\"base_vs_noopt\":{},\"base_runs\":{},\"base_finished\":{},\"exact\":{},\"aggressive\":{},\"cands\":[",
        t0.elapsed().as_secs_f64(),
        base_vs_noopt
            .as_ref()
            .map_or("null".into(), |v| format!("[{},{}]", v.compared, v.differ)),
        s.base_seen.runs.len(),
        s.base_seen
            .runs
            .iter()
            .filter(|r| r.finished && !r.undefined)
            .count(),
        exact.map_or("null".into(), |i| format!("{:?}", s.cands[i].cfg.label())),
        aggr.map_or("null".into(), |i| format!("{:?}", s.cands[i].cfg.label())),
    );
    for (k, c) in s.cands.iter().enumerate() {
        if k > 0 {
            j.push(',');
        }
        let co = &c.cost;
        let _ = write!(
            j,
            "{{\"cfg\":{:?},\"mask\":{},\"rounds\":{},\"ieee\":{},\"same_as\":{},\"bytes\":{},\"insts\":{},\"blocks\":{},\"peak_live\":{},\"mem_loads\":{},\"cb_loads\":{},\"mem_stores\":{},\"barriers\":{},\"wave_ops\":{},\"fcmps\":{},\"selects\":{},\"score\":{:.5},\"same_binding\":{},\"compared\":{},\"differ\":{},\"differ_outside\":{},\"vs_noopt\":{},\"note\":{},\"dxv\":{},\"valid\":{},\"admissible\":{}}}",
            c.cfg.label(),
            c.cfg.mask,
            c.cfg.rounds,
            c.cfg.ieee,
            c.same_as
                .as_ref()
                .map_or("null".into(), |x| format!("{x:?}")),
            c.dxil.len(),
            co.insts,
            co.blocks,
            co.peak_live,
            co.mem_loads,
            co.cb_loads,
            co.mem_stores,
            co.barriers,
            co.wave_ops,
            co.fcmps,
            co.selects,
            s.score(c),
            c.same_binding,
            c.verdict.compared,
            c.verdict.differ,
            c.verdict.differ_outside,
            c.vs_noopt
                .map_or("null".into(), |(a, b)| format!("[{a},{b}]")),
            c.verdict
                .note
                .as_ref()
                .map_or("null".into(), |x| format!("{x:?}")),
            match &c.dxv {
                Ok(()) => "\"ok\"".to_string(),
                Err(e) => format!("{e:?}"),
            },
            c.valid(),
            admissible(&c.cost, &s.base_seen.cost),
        );
    }
    j.push_str("]}");
    Found { json: j, files }
}

/// The cheapest valid, admissible candidate strictly below the default
/// (`ieee`: plain IEEE products allowed).
fn best(s: &Search, ieee: bool) -> Option<usize> {
    let base_key = blake3::hash(&s.base.dxil);
    s.cands
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            (ieee || !c.cfg.ieee) && c.valid() && admissible(&c.cost, &s.base_seen.cost)
        })
        .filter(|(_, c)| blake3::hash(&c.dxil) != base_key)
        .map(|(i, c)| (s.score(c), i))
        .filter(|(sc, _)| *sc < 1.0 - 1e-9)
        .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)))
        .map(|(_, i)| i)
}

#[test]
#[ignore = "needs the title's shaders: PGO_CORPUS, PGO_TARGETS, PGO_OUT, PGO_DXV"]
fn pgo_superopt() {
    let corpus = env("PGO_CORPUS").expect("PGO_CORPUS");
    let targets = env("PGO_TARGETS").expect("PGO_TARGETS");
    let out = PathBuf::from(env("PGO_OUT").expect("PGO_OUT"));
    let dxv_path = PathBuf::from(env("PGO_DXV").unwrap_or_else(|| "/opt/dxc/bin/dxv".into()));
    let threads: usize = env("PGO_THREADS").and_then(|v| v.parse().ok()).unwrap_or(3);
    let seeds: u64 = env("PGO_SEEDS").and_then(|v| v.parse().ok()).unwrap_or(32);
    let limit: usize = env("PGO_LIMIT")
        .and_then(|v| v.parse().ok())
        .unwrap_or(20_000);
    std::fs::create_dir_all(&out).unwrap();
    let tmp = out.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();

    // windy's host: NVIDIA, waves of 32, native 16-bit ops, a heap of
    // 1,000,000 views (`larp-gpu`'s `PORTABLE_VIEWS`)
    super::set_host_max_wave(32);
    super::set_host_hw_f16_rtz(true);
    super::set_host_native16(true);
    super::set_host_nvidia(true);
    super::set_view_heap_limit(999_999);
    super::set_view_title_limit(606_783);

    let want: Vec<u64> = std::fs::read_to_string(&targets)
        .unwrap()
        .lines()
        .filter_map(|l| u64::from_str_radix(l.split_whitespace().next()?.trim(), 16).ok())
        .collect();
    let bytes = std::fs::read(&corpus).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let mut o = 8;
    let mut found: HashMap<u64, (&[u8], HwStage)> = HashMap::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        let raw = &bytes[o..o + n];
        o += n;
        let h = hash_u64(raw);
        if !want.contains(&h) || found.contains_key(&h) {
            continue;
        }
        let Ok(c) = crate::Container::parse(raw) else {
            continue;
        };
        let Some(d) = c.part(crate::FourCC::DXIL) else {
            continue;
        };
        let Ok(progs) = crate::native_programs(d.data) else {
            continue;
        };
        if let Some(p) = progs.into_iter().find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        }) {
            found.insert(h, (raw, p.stage));
        }
    }
    let missing: Vec<String> = want
        .iter()
        .filter(|h| !found.contains_key(h))
        .map(|h| format!("{h:016x}"))
        .collect();
    eprintln!(
        "targets {} found {} missing {:?}",
        want.len(),
        found.len(),
        missing
    );
    let ctx = Ctx {
        probe: Probe {
            seeds,
            limit,
            narrows: vec![!0, 0xffff, 0xff, 0x3],
        },
        dxv: dxv_path,
        tmp,
    };
    let order: Vec<u64> = want
        .iter()
        .copied()
        .filter(|h| found.contains_key(h))
        .collect();
    let next = AtomicUsize::new(0);
    let lines = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            let (order, found, next, lines, ctx, out) = (&order, &found, &next, &lines, &ctx, &out);
            std::thread::Builder::new()
                .stack_size(256 << 20)
                .spawn_scoped(sc, move || {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&h) = order.get(i) else { break };
                        let (raw, stage) = found[&h];
                        let f = search(h, raw, stage, ctx);
                        for (name, data) in &f.files {
                            std::fs::write(out.join(name), data).unwrap();
                        }
                        std::fs::write(out.join(format!("{h:016x}.json")), &f.json).unwrap();
                        eprintln!("[{}/{}] {h:016x} done", i + 1, order.len());
                        lines.lock().unwrap().push(f.json);
                    }
                })
                .unwrap();
        }
    });
    let lines = lines.into_inner().unwrap();
    std::fs::write(out.join("all.jsonl"), lines.join("\n") + "\n").unwrap();
}
