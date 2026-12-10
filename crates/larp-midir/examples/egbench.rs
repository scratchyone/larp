//! egbench <corpus> <out-dir> [all | every:N | <hash-prefix>...]
//!
//! Per program: DXIL instructions after today's clean-up, after MidIR's Size
//! round trip, and after MidIR + the e-graph superoptimiser; each candidate
//! held to larp-shader's CPU interpreter against the clean-up's module
//! (`SEEDS` seeds, 4 by default, x 3 input widths) and the structural
//! verifier. `SHARD=i/n` takes every n-th program from the i-th.
//! Writes `eg-<shard>.tsv` and `fired-<shard>.tsv` (rule -> regions).
use std::collections::HashMap;
use std::io::Write;

use larp_midir::bridge::{self, Bridge, Hook, RunRecord};

const NARROW: [u64; 3] = [!0, 0xff, 0x3];
const LIMIT: usize = 200_000;

fn records(b: &Bridge<'_>, seeds: u64) -> Vec<RunRecord> {
    let mut out = Vec::new();
    for s in 0..seeds {
        for &n in &NARROW {
            let mut r = b.record(0x5eed_0000 + s, LIMIT, n);
            if !r.finished {
                r = b.record(0x5eed_0000 + s, LIMIT * 10, n);
            }
            r.steps = 0;
            out.push(r);
        }
    }
    out
}

fn agree(x: &RunRecord, y: &RunRecord) -> bool {
    if x == y {
        return true;
    }
    if x.finished && y.finished {
        return false;
    }
    let (a, b) = if x.effects.len() <= y.effects.len() { (x, y) } else { (y, x) };
    let n = a.effects.len().saturating_sub(1);
    a.effects[..n] == b.effects[..n] && !a.finished
}

#[derive(Default)]
struct St {
    on: bool,
    seeds: u64,
    row: Vec<(String, String)>,
    fired: HashMap<String, usize>,
}

impl St {
    fn put(&mut self, k: &str, v: impl ToString) {
        self.row.push((k.into(), v.to_string()));
    }
}

struct H(std::rc::Rc<std::cell::RefCell<St>>);

impl Hook for H {
    fn before_clean_up(&mut self, _b: &mut Bridge<'_>) {}
    fn after_clean_up(&mut self, b: &mut Bridge<'_>) {
        let mut st = self.0.borrow_mut();
        if !st.on {
            return;
        }
        st.on = false;
        let seeds = st.seeds;
        let s0 = b.snapshot();
        let (oi, ob) = (s0.insts.clone(), s0.blocks.clone());
        st.put("base_insts", b.reached_insts());
        let before = records(b, seeds);
        let check = |b: &Bridge<'_>| -> (usize, usize) {
            let after = records(b, seeds);
            (before.iter().zip(&after).filter(|(x, y)| agree(x, y)).count(), before.len())
        };
        // MidIR's Size round trip alone
        let t = std::time::Instant::now();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| larp_midir::roundtrip_with(b, false, None)));
        match r {
            Ok(Ok(_)) => {
                st.put("mid_insts", b.reached_insts());
                st.put("mid_ms", format!("{:.1}", t.elapsed().as_secs_f64() * 1e3));
            }
            Ok(Err(e)) => st.put("mid_err", e.replace('\t', " ")),
            Err(_) => st.put("mid_err", "panicked"),
        }
        // MidIR + e-graph
        b.replace_code(oi.clone(), ob.clone());
        let mut cfg = larp_egraph::Config::default();
        cfg.validate_ms = std::env::var("EG_VALIDATE_MS").ok().and_then(|v| v.parse().ok());
        if std::env::var_os("EG_NAN_CANON").is_some() {
            cfg.tiers.nan_canonical = true;
        }
        let t = std::time::Instant::now();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| larp_midir::roundtrip_with(b, false, Some(&cfg))));
        let ms = t.elapsed().as_secs_f64() * 1e3;
        match r {
            Ok(Ok((_, es))) => {
                st.put("eg_insts", b.reached_insts());
                st.put("eg_ms", format!("{ms:.1}"));
                let (a, n) = check(b);
                st.put("eg_agree", format!("{a}/{n}"));
                st.put("eg_verify", b.verify().map_or_else(|f| format!("{} faults", f.len()), |_| "ok".into()));
                st.put("regions", es.regions);
                st.put("regions_changed", es.regions_changed);
                st.put("region_ops_before", es.ops_before);
                st.put("region_ops_after", es.ops_after);
                st.put("aborted", es.aborted);
                st.put("stopped_early", es.stopped_early);
                st.put("proven", es.proven);
                st.put("proven_with_facts", es.proven_with_facts);
                st.put("refuted", es.refuted);
                st.put("unknown", es.unknown);
                for (k, v) in es.fired {
                    *st.fired.entry(k).or_default() += v;
                }
            }
            Ok(Err(e)) => st.put("eg_err", e.replace('\t', " ")),
            Err(_) => st.put("eg_err", "panicked"),
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    let bytes = std::fs::read(&a[1]).unwrap();
    let out = std::path::PathBuf::from(&a[2]);
    std::fs::create_dir_all(&out).unwrap();
    let sel = &a[3..];
    let all = sel.iter().any(|s| s == "all");
    let every: Option<usize> = sel.iter().find_map(|s| s.strip_prefix("every:").and_then(|n| n.parse().ok()));
    let shard: Option<(usize, usize)> = std::env::var("SHARD").ok().and_then(|s| {
        let (x, y) = s.split_once('/')?;
        Some((x.parse().ok()?, y.parse().ok()?))
    });
    let tag = std::env::var("SHARD").map_or("all".into(), |s| s.replace('/', "of"));
    let seeds: u64 = std::env::var("SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
    let st = std::rc::Rc::new(std::cell::RefCell::new(St::default()));
    let mut hook: Box<dyn Hook> = Box::new(H(st.clone()));
    let mut tsv = std::fs::OpenOptions::new().create(true).append(true).open(out.join(format!("eg-{tag}.tsv"))).unwrap();
    let cols = [
        "hash", "stage", "base_insts", "mid_insts", "eg_insts", "eg_agree", "eg_verify", "mid_ms", "eg_ms", "regions", "regions_changed", "region_ops_before",
        "region_ops_after", "aborted", "stopped_early", "proven", "refuted", "unknown", "proven_with_facts", "mid_err", "eg_err", "translate_err",
    ];
    writeln!(tsv, "{}", cols.join("\t")).unwrap();
    let mut seen = std::collections::HashSet::new();
    let (mut o, mut k) = (8usize, 0usize);
    let skip: usize = std::env::var("SKIP").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let mut done_in_shard = 0usize;
    let mut picked_n = 0usize;
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        let raw = &bytes[o..o + n];
        o += n;
        let h = format!("{:016x}", u64::from_be_bytes(blake3::hash(raw).as_bytes()[..8].try_into().unwrap()));
        if !seen.insert(h.clone()) {
            continue;
        }
        k += 1;
        let picked = all || every.is_some_and(|e| k % e == 0) || sel.iter().any(|p| p.len() >= 6 && h.starts_with(p.as_str()));
        if !picked {
            continue;
        }
        picked_n += 1;
        if let Some((i, m)) = shard
            && picked_n % m != i
        {
            continue;
        }
        done_in_shard += 1;
        if done_in_shard <= skip {
            continue;
        }
        eprintln!("start {h}");
        {
            let mut s = st.borrow_mut();
            s.on = true;
            s.seeds = seeds;
            s.row.clear();
            s.put("hash", &h);
        }
        let (r, back) = bridge::with_hook(hook, || larp_shader::emit::translate(raw));
        hook = back;
        let mut s = st.borrow_mut();
        match &r {
            Ok(m) => s.put("stage", format!("{:?}", m.stage)),
            Err(e) => s.put("translate_err", e.to_string().replace('\t', " ")),
        }
        let row: HashMap<String, String> = s.row.drain(..).collect();
        writeln!(tsv, "{}", cols.iter().map(|c| row.get(*c).cloned().unwrap_or_default()).collect::<Vec<_>>().join("\t")).unwrap();
        tsv.flush().unwrap();
    }
    let s = st.borrow();
    let mut v: Vec<_> = s.fired.iter().collect();
    v.sort_by(|x, y| y.1.cmp(x.1));
    let mut f = std::fs::File::create(out.join(format!("fired-{tag}.tsv"))).unwrap();
    for (r, n) in v {
        writeln!(f, "{r}\t{n}").unwrap();
    }
}
