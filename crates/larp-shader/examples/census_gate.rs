//! The corpus census behind a translator epoch (`larp_shader::epoch`).
//!
//! census_gate run <corpus> <profile> <out> [threads] [k/n]
//!   Translates shard k of n of every container of `corpus` (larp's
//!   created-shaders.bin) as `translate` and as `translate_quad_masked`
//!   under `profile` (`windy`, `windy-wave64`), and writes per translation
//!   the container's id, the variant, the digest of the rules by hash that
//!   apply (`emit::rules_for`) and the output's digest
//!   (`epoch::output_digest`).
//!
//! census_gate merge <corpus-sha256> <baseline-in|-> <baseline-out> <covered-out> <shards...>
//!   Compares the shards with the epoch's baseline: a translation the
//!   baseline has (same container, variant and rules) must be the same. On
//!   any difference it prints them and records nothing (bump
//!   `TRANSLATOR_EPOCH`). Else it writes the grown baseline, the covered
//!   programs (`epoch::Covered`, to go beside the engine) and prints the
//!   proof row for `census/proof.txt`. `-` (no baseline) only for an epoch
//!   no row has yet.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::epoch::{self, Covered, Profile, hex, hex32};

const CACHE_SOURCE: &str = include_str!("../../larp-gpu/src/shader_cache.rs");
const SHARD_MAGIC: &[u8; 5] = b"LCEN1";
const BASE_MAGIC: &[u8; 5] = b"LBAS1";

type Key = (u64, u8, [u8; 32]);

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("run") => run(&a[2..]),
        Some("merge") => merge(&a[2..]),
        _ => {
            eprintln!("usage: census_gate run|merge ... (see the source)");
            std::process::exit(2);
        }
    }
}

/// The end of the title's view slots in a host view heap of `views`
/// (`larp-gpu` `descriptor::host::title_end`: the null slot, the title's
/// end slot, 1 << 17 single slots and 1 << 18 staged views follow).
fn title_end(views: u32) -> u32 {
    views - 2 - (1 << 17) - (1 << 18)
}

/// windy: NVIDIA, f16 RTZ, native 16-bit; its view heap holds 1,000,000
/// views (`PORTABLE_VIEWS`) or 1 << 21 (`UNCAPPED_VIEWS`, `-uncapped`), as
/// `descriptor::host::probe_view_limit` sets the clamps.
fn set_profile(name: &str) {
    use larp_shader::emit::*;
    let (wave, views) = match name {
        "windy" => (32, 1_000_000),
        "windy-wave64" => (64, 1_000_000),
        "windy-uncapped" => (32, 1 << 21),
        "windy-uncapped-wave64" => (64, 1 << 21),
        _ => panic!("unknown profile {name}"),
    };
    set_host_max_wave(wave);
    set_host_hw_f16_rtz(true);
    set_host_native16(true);
    set_host_nvidia(true);
    set_view_heap_limit(views - 1);
    set_view_title_limit(title_end(views));
}

fn run(a: &[String]) {
    for name in larp_shader::SWITCHES.iter().chain(&["LARP_HOST_FLOAT"]) {
        assert!(std::env::var_os(name).is_none(), "{name} is set: a census runs with every switch unset");
    }
    let bytes = std::fs::read(&a[0]).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let mut o = 8;
    let mut cs = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        assert!(o + n <= bytes.len(), "a truncated corpus");
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    set_profile(&a[1]);
    let threads: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(1);
    let (k, n) = a
        .get(4)
        .and_then(|s| s.split_once('/'))
        .map(|(k, n)| (k.parse::<usize>().unwrap(), n.parse::<usize>().unwrap()))
        .unwrap_or((0, 1));
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    std::panic::set_hook(Box::new(|_| {}));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(c) = cs.get(i) else { break };
                if i % n != k {
                    continue;
                }
                let id = epoch::container_id(c);
                let rules = larp_shader::emit::rules_for(c);
                for variant in [0u8, 1] {
                    let r = std::panic::catch_unwind(|| match variant {
                        0 => larp_shader::emit::translate(c),
                        _ => larp_shader::emit::translate_quad_masked(c),
                    });
                    let out = epoch::output_digest(r.ok().and_then(Result::ok).as_ref());
                    rows.lock().unwrap().push((id, variant, rules, out));
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort();
    let mut f = SHARD_MAGIC.to_vec();
    f.extend_from_slice(&epoch::TRANSLATOR_EPOCH.to_le_bytes());
    f.extend_from_slice(&epoch::source_digest(CACHE_SOURCE));
    f.extend_from_slice(&Profile::current().digest());
    f.extend_from_slice(&(cs.len() as u32).to_le_bytes());
    for (id, v, rules, out) in &rows {
        f.extend_from_slice(&id.to_le_bytes());
        f.push(*v);
        f.extend_from_slice(rules);
        f.extend_from_slice(out);
    }
    std::fs::write(&a[2], f).unwrap();
    let failed = rows.iter().filter(|r| r.3 == [0; 32]).count();
    println!("shard {k}/{n}: {} translations ({failed} did not translate), profile {}", rows.len(), hex(&Profile::current().digest()));
}

struct Shard {
    epoch: u32,
    source: [u8; 32],
    profile: [u8; 32],
    containers: u32,
    rows: Vec<(Key, [u8; 32])>,
}

fn records(body: &[u8]) -> Vec<(Key, [u8; 32])> {
    assert_eq!(body.len() % 73, 0, "a damaged census file");
    body.chunks_exact(73)
        .map(|r| {
            let id = u64::from_le_bytes(r[..8].try_into().unwrap());
            ((id, r[8], r[9..41].try_into().unwrap()), r[41..73].try_into().unwrap())
        })
        .collect()
}

fn read_shard(path: &str) -> Shard {
    let b = std::fs::read(path).unwrap();
    let r = b.strip_prefix(SHARD_MAGIC).expect("not a census shard");
    Shard {
        epoch: u32::from_le_bytes(r[..4].try_into().unwrap()),
        source: r[4..36].try_into().unwrap(),
        profile: r[36..68].try_into().unwrap(),
        containers: u32::from_le_bytes(r[68..72].try_into().unwrap()),
        rows: records(&r[72..]),
    }
}

fn merge(a: &[String]) {
    let corpus = hex32(&a[0]).expect("the corpus's SHA-256, in hex");
    let shards: Vec<Shard> = a[4..].iter().map(|p| read_shard(p)).collect();
    let first = shards.first().expect("no shards");
    let (ep, source, profile, containers) = (first.epoch, first.source, first.profile, first.containers);
    for s in &shards {
        assert!(
            (s.epoch, s.source, s.profile, s.containers) == (ep, source, profile, containers),
            "shards of different translators, profiles or corpora"
        );
    }
    assert_eq!(ep, epoch::TRANSLATOR_EPOCH, "shards of another epoch than this tool's");
    assert_eq!(source, epoch::source_digest(CACHE_SOURCE), "shards of another source than this tool's");
    let mut head: BTreeMap<Key, [u8; 32]> = BTreeMap::new();
    for s in &shards {
        for (k, out) in &s.rows {
            assert!(head.insert(*k, *out).is_none(), "a translation in two shards: {k:?}");
        }
    }
    let ids: std::collections::BTreeSet<u64> = head.keys().map(|k| k.0).collect();
    assert_eq!(ids.len(), containers as usize, "the shards do not cover every container of the corpus once");
    assert_eq!(head.len(), 2 * containers as usize, "a container without both variants");

    let rows = epoch::proof_rows(epoch::PROOF).unwrap();
    let mut base: BTreeMap<Key, [u8; 32]> = BTreeMap::new();
    if a[1] == "-" {
        assert!(
            !rows.iter().any(|r| r.epoch == ep && r.profile == profile),
            "epoch {ep} already has a census under this profile: compare with its baseline"
        );
    } else {
        let b = std::fs::read(&a[1]).unwrap();
        let r = b.strip_prefix(BASE_MAGIC).expect("not a census baseline");
        let (bep, bcorpus, bprofile) = (u32::from_le_bytes(r[..4].try_into().unwrap()), &r[4..36], &r[36..68]);
        assert_eq!((bep, bcorpus, bprofile), (ep, &corpus[..], &profile[..]), "a baseline of another epoch, corpus or profile");
        let digest = *blake3::hash(&b).as_bytes();
        assert!(
            rows.iter().any(|r| r.epoch == ep && r.profile == profile && r.corpus == corpus && r.baseline == digest),
            "this baseline is not one a recorded census left"
        );
        base = records(&r[68..]).into_iter().collect();
    }

    let mut changed = Vec::new();
    let mut grown = 0;
    for (k, out) in &head {
        match base.get(k) {
            Some(b) if b == out => {}
            // It did not translate then: nothing of it was kept.
            Some(b) if *b == [0; 32] => {
                base.insert(*k, *out);
                grown += 1;
            }
            Some(_) => changed.push(*k),
            None => {
                base.insert(*k, *out);
                grown += 1;
            }
        }
    }
    let compared = head.len() - grown;
    if !changed.is_empty() {
        println!("CHANGED: {} of {} translations the baseline has differ; record nothing, bump TRANSLATOR_EPOCH", changed.len(), compared);
        for (id, v, _) in changed.iter().take(20) {
            println!("  {id:016x} {}", if *v == 0 { "plain" } else { "quad-mask" });
        }
        std::process::exit(1);
    }
    let mut out = BASE_MAGIC.to_vec();
    out.extend_from_slice(&ep.to_le_bytes());
    out.extend_from_slice(&corpus);
    out.extend_from_slice(&profile);
    for ((id, v, rules), d) in &base {
        out.extend_from_slice(&id.to_le_bytes());
        out.push(*v);
        out.extend_from_slice(rules);
        out.extend_from_slice(d);
    }
    std::fs::write(&a[2], &out).unwrap();
    std::fs::write(&a[3], Covered::new(corpus, ids.into_iter().collect()).to_bytes()).unwrap();
    let failed = head.values().filter(|d| **d == [0; 32]).count();
    println!(
        "IDENTICAL: {compared} translations as the baseline had them, {grown} new to it, {failed} of {} did not translate",
        head.len()
    );
    println!(
        "row {ep} {} {} {} {}",
        hex(&source),
        hex(&corpus),
        hex(&profile),
        hex(blake3::hash(&out).as_bytes())
    );
}
