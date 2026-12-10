//! tune_gen <created-shaders.bin> <programs> <out-dir> [threads]
//!
//! The offline half of `larp-tune`: for each listed program, the translations its exact
//! knobs ([`larp_shader::emit::tune::Knobs`]) give, deduplicated by their DXIL, with the
//! features the cost model reads. `<programs>` is a file of 16-hex-digit program hashes
//! (one per line, an optional `<stage>:` prefix is ignored), or `all` for every program.
//!
//! Writes `<out>/dxil/<sha16>.dxil` (each distinct container once), `<out>/manifest.json`
//! (handoffs/SCR-1651/PACK.md) and `<out>/features.jsonl` (one line per distinct variant).
//! Host settings are windy's (NVIDIA: wave32, native 16-bit, RTZ f16, view heap null slot
//! 999999, title end 606783), as `census` has them.
//!
//! Search per program (env `TUNE_RANDOM`, default 48, random subsets; `TUNE_SEED`):
//! the default translation; each pass left out of the default (a pass whose absence gives
//! the same DXIL is inert for this program and drops out of the search); each pair of live
//! passes left out; random subsets of the live passes; each host-float fast path on top of
//! the default.
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::emit::tune::{Kept, Knobs, check, with_features, with_knobs, with_module};
use larp_shader::emit::{HostShader, translate};

/// The opt bits the generator may move (b13's `bitcode::opt::ALL`).
const ALL: u32 = 0x01ff_ffff;

fn hash16(container: &[u8]) -> String {
    let h = blake3::hash(container);
    format!("{:016x}", u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap()))
}

fn sha16(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex()[..16].to_string()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

struct Variant {
    knobs: Knobs,
    shader: HostShader,
    features: Vec<(String, u32)>,
    module: Option<Kept>,
    ms: f64,
}

fn run(k: Knobs, c: &[u8]) -> Option<Variant> {
    let t = std::time::Instant::now();
    let r = std::panic::catch_unwind(|| {
        with_knobs(k, || {
            let mut features = None;
            let (r, module) = with_module(|| {
                let (r, f) = with_features(|| translate(c));
                features = f;
                r
            });
            (r, features, module)
        })
    });
    let ms = t.elapsed().as_secs_f64() * 1e3;
    match r {
        Ok((Ok(shader), features, module)) => {
            Some(Variant { knobs: k, shader, features: features.unwrap_or_default(), module, ms })
        }
        Ok((Err(e), ..)) => {
            eprintln!("FAIL {} {}: error: {e}", hash16(c), knobs_json(&k));
            None
        }
        Err(panic) => {
            let msg = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            eprintln!("FAIL {} {}: panic: {msg}", hash16(c), knobs_json(&k));
            None
        }
    }
}

/// Whether a value this stage makes must stay bit-identical to what other pipelines'
/// programs make (positions, depth: Captain's rule, 2026-12-10): "none" for compute and
/// pixel programs without a depth output; "unchecked" (never kept) for the stages that
/// make positions and for pixel programs that write depth.
fn invariant_slice(stage: &str, dxil: &[u8]) -> &'static str {
    match stage {
        "cs" => "none",
        "ps" if !dxil.windows(8).any(|w| w == b"SV_Depth") => "none",
        _ => "unchecked",
    }
}

fn knobs_json(k: &Knobs) -> String {
    format!(
        "{{\"opt\":\"0x{:x}\",\"host_float\":{}}}",
        k.opt.unwrap_or(ALL),
        k.host_float.unwrap_or(0)
    )
}

/// `TUNE_CONFIGS=<file>`: lines of `<program hash> <opt 0x hex> <host float>`, the
/// configs to translate for those programs instead of the first round's search.
fn configs() -> &'static HashMap<String, Vec<Knobs>> {
    static C: std::sync::OnceLock<HashMap<String, Vec<Knobs>>> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let mut m: HashMap<String, Vec<Knobs>> = HashMap::new();
        if let Ok(text) = std::env::var("TUNE_CONFIGS").and_then(|p| std::fs::read_to_string(p).map_err(|_| std::env::VarError::NotPresent)) {
            for l in text.lines() {
                let w: Vec<&str> = l.split_whitespace().collect();
                if let [h, opt, hf] = w[..] {
                    if let (Some(opt), Ok(hf)) = (opt.strip_prefix("0x").and_then(|o| u32::from_str_radix(o, 16).ok()), hf.parse()) {
                        m.entry(h.rsplit(':').next().unwrap_or(h).to_string()).or_default().push(Knobs { opt: Some(opt), host_float: Some(hf) });
                    }
                }
            }
        }
        m
    })
}

struct Program {
    stage: String,
    hash: String,
    interface: String,
    reference: String,
    live_bits: Vec<u32>,
    /// distinct dxil sha -> (first knobs that made it, features, translate ms, all knobs)
    variants: BTreeMap<String, (Knobs, Vec<(String, u32)>, f64, usize)>,
    /// distinct dxil sha -> (tier, invariant slice, check detail, check ms)
    checks: BTreeMap<String, (String, &'static str, String, f64)>,
    tried: usize,
    failed: usize,
    other_interface: usize,
}

fn search(c: &[u8], hash: &str, random: usize, seed: u64, out: &str) -> Option<Program> {
    let reference = run(Knobs::default(), c)?;
    let interface = reference.shader.interface_digest();
    let stage = format!("{:?}", reference.shader.stage).to_lowercase();
    let mut p = Program {
        stage,
        hash: hash.to_string(),
        interface: interface.clone(),
        reference: sha16(&reference.shader.dxil),
        live_bits: Vec::new(),
        variants: BTreeMap::new(),
        checks: BTreeMap::new(),
        tried: 0,
        failed: 0,
        other_interface: 0,
    };
    let ref_module = reference.module.clone();
    let timeout: u64 = std::env::var("TUNE_SMT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
    let keep = |p: &mut Program, v: Option<Variant>| {
        p.tried += 1;
        let Some(v) = v else {
            p.failed += 1;
            return None;
        };
        if v.shader.interface_digest() != interface {
            p.other_interface += 1;
            return None;
        }
        let id = sha16(&v.shader.dxil);
        if !p.checks.contains_key(&id) {
            let t = std::time::Instant::now();
            let slice = invariant_slice(&p.stage, &v.shader.dxil);
            let (tier, detail) = if id == p.reference {
                ("Reference".to_string(), String::new())
            } else {
                match (&ref_module, &v.module) {
                    (Some(r), Some(m)) => {
                        let c = check(r, m, timeout);
                        (c.tier().to_string(), format!("{:?} {:?} {:?}", c.diff, c.smt[0], c.smt[1]))
                    }
                    _ => ("Fallback".to_string(), "module not kept".to_string()),
                }
            };
            p.checks.insert(id.clone(), (tier, slice, detail, t.elapsed().as_secs_f64() * 1e3));
        }
        let e = p.variants.entry(id.clone()).or_insert_with(|| {
            let path = format!("{out}/dxil/{id}.dxil");
            if !std::path::Path::new(&path).exists() {
                std::fs::write(&path, &v.shader.dxil).unwrap();
            }
            (v.knobs, v.features.clone(), v.ms, 0)
        });
        e.3 += 1;
        Some(id)
    };
    keep(&mut p, Some(reference));
    let ref_id = p.reference.clone();
    // A round of the search after the first: only the configs the model asked for.
    if let Some(list) = configs().get(hash) {
        for k in list {
            keep(&mut p, run(*k, c));
        }
        return Some(p);
    }
    // each pass left out
    for bit in (0..32).map(|b| 1u32 << b).filter(|b| ALL & b != 0) {
        let id = keep(&mut p, run(Knobs { opt: Some(ALL & !bit), ..Knobs::default() }, c));
        if id.is_some_and(|id| id != ref_id) {
            p.live_bits.push(bit);
        }
    }
    // pairs of live passes left out
    let live = p.live_bits.clone();
    for (i, a) in live.iter().enumerate() {
        for b in &live[i + 1..] {
            keep(&mut p, run(Knobs { opt: Some(ALL & !a & !b), ..Knobs::default() }, c));
        }
    }
    // random subsets of the live passes
    let mut rng = Rng(seed ^ u64::from_str_radix(hash, 16).unwrap_or(1) | 1);
    let mut seen = HashSet::new();
    for _ in 0..random.min(1usize << live.len().min(20)) * 2 {
        if seen.len() >= random {
            break;
        }
        let mut off = 0;
        for b in &live {
            if rng.next() & 1 == 1 {
                off |= b;
            }
        }
        if seen.insert(off) {
            keep(&mut p, run(Knobs { opt: Some(ALL & !off), ..Knobs::default() }, c));
        }
    }
    // host float fast paths on top of the default
    for hf in [1, 2, 4, 7] {
        keep(&mut p, run(Knobs { host_float: Some(hf), ..Knobs::default() }, c));
    }
    Some(p)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let mut o = 8;
    let mut cs: Vec<&[u8]> = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    let by_hash: HashMap<String, &[u8]> = cs.iter().map(|c| (hash16(c), *c)).collect();
    let wanted: Vec<String> = if a[2] == "all" {
        let mut v: Vec<String> = by_hash.keys().cloned().collect();
        v.sort();
        v
    } else {
        std::fs::read_to_string(&a[2])
            .unwrap()
            .lines()
            .map(|l| l.trim().rsplit(':').next().unwrap_or("").to_string())
            .filter(|h| h.len() == 16)
            .collect()
    };
    let missing: Vec<&String> = wanted.iter().filter(|h| !by_hash.contains_key(*h)).collect();
    eprintln!("{} containers, {} programs wanted, {} not in the corpus", cs.len(), wanted.len(), missing.len());
    let out = a[3].clone();
    std::fs::create_dir_all(format!("{out}/dxil")).unwrap();
    let threads: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(1);
    let random: usize = std::env::var("TUNE_RANDOM").ok().and_then(|v| v.parse().ok()).unwrap_or(48);
    let seed: u64 = std::env::var("TUNE_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0x5c12_1651);

    assert_eq!(larp_shader::emit::shader_opt(), ALL, "run without LARP_SHADER_OPT; ALL must be this build's");
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(606_783);

    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::new());
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(h) = wanted.get(i) else { break };
                let Some(c) = by_hash.get(h) else { continue };
                let t = std::time::Instant::now();
                let p = search(c, h, random, seed, &out);
                if let Some(p) = &p {
                    eprintln!(
                        "{} {}: {} live passes, {} tried, {} distinct, {} failed, {} other interface, {:.1} s",
                        p.stage, h, p.live_bits.len(), p.tried, p.variants.len(), p.failed, p.other_interface,
                        t.elapsed().as_secs_f64()
                    );
                } else {
                    eprintln!("{h}: reference does not translate");
                }
                done.lock().unwrap().extend(p);
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by(|a, b| a.hash.cmp(&b.hash));
    let mut m = std::fs::File::create(format!("{out}/manifest.json")).unwrap();
    let mut f = std::fs::File::create(format!("{out}/features.jsonl")).unwrap();
    writeln!(m, "{{\"format\":\"larp-tune-pack v0\",\"translator\":\"{}\",\"programs\":[", env!("CARGO_PKG_VERSION")).unwrap();
    for (pi, p) in done.iter().enumerate() {
        let vs: Vec<String> = p
            .variants
            .iter()
            .filter(|(id, _)| **id != p.reference)
            .map(|(id, (k, ..))| {
                let (tier, slice, ..) = &p.checks[id];
                format!("{{\"id\":\"{id}\",\"knobs\":{},\"tier\":\"{tier}\",\"invariant_slice\":\"{slice}\"}}", knobs_json(k))
            })
            .collect();
        writeln!(
            m,
            "{{\"program\":\"{}:{}\",\"interface\":\"{}\",\"reference\":\"{}\",\"live_bits\":\"0x{:x}\",\"tried\":{},\"failed\":{},\"other_interface\":{},\"variants\":[{}]}}{}",
            p.stage, p.hash, p.interface, p.reference,
            p.live_bits.iter().fold(0, |a, b| a | b), p.tried, p.failed, p.other_interface,
            vs.join(","), if pi + 1 < done.len() { "," } else { "" }
        )
        .unwrap();
        for (id, (k, feats, ms, n)) in &p.variants {
            let (tier, slice, detail, check_ms) = &p.checks[id];
            let detail = detail.replace(['"', '\\', '\n'], "'");
            let fs: Vec<String> = feats.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
            writeln!(
                f,
                "{{\"program\":\"{}:{}\",\"id\":\"{id}\",\"ref\":{},\"knobs\":{},\"made_by\":{n},\"translate_ms\":{ms:.1},\"tier\":\"{tier}\",\"invariant_slice\":\"{slice}\",\"check_ms\":{check_ms:.0},\"check\":\"{detail}\",\"bytes\":{},\"f\":{{{}}}}}",
                p.stage, p.hash, *id == p.reference, knobs_json(k),
                std::fs::metadata(format!("{out}/dxil/{id}.dxil")).map(|m| m.len()).unwrap_or(0),
                fs.join(",")
            )
            .unwrap();
        }
    }
    writeln!(m, "]}}").unwrap();
    eprintln!("{} programs in {:.1} s", done.len(), t0.elapsed().as_secs_f64());
}
