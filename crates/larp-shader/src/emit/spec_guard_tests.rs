//! Differential of card-guarded translations ([`spec::with_guards`]) against the plain
//! translation, on the CPU interpreter (`bitcode::interp`). Raw loads read made-up bytes; the
//! tests' loads are run once to learn the (handle, byte) each reads, then those dwords are made
//! to hold a key's values (its copy must run, and do what the plain program does with them),
//! each of the first key's values but one (the plain body runs), or nothing (made-up bytes).
//! The body's own reads of the dwords get the forced values only if they read where the tests
//! read, so a test that reads elsewhere shows as a difference.
//!
//! `SPEC_CORPUS=<created-shaders.bin> SPEC_KEYS=<keys.tsv> cargo test --release -p larp-shader
//! spec_guard_differential -- --ignored --nocapture`; keys.tsv: `<hash16>\t<slot>,<dword>,<byte>,<value>;...`,
//! one line per key, in the order they are tried (a local corpus: nothing of it is in the repo).

use std::collections::HashMap;

use super::bitcode::interp;
use super::spec::{self, Guard};

pub(crate) fn read_keys(text: &str) -> Vec<(String, Vec<Guard>)> {
    text.lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let (h, rest) = l.split_once('\t')?;
            let g = rest
                .split(';')
                .filter(|x| !x.is_empty())
                .map(|x| {
                    let v: Vec<u32> = x
                        .split(',')
                        .map(|n| n.strip_prefix("0x").map_or_else(|| n.parse().unwrap(), |h| u32::from_str_radix(h, 16).unwrap()))
                        .collect();
                    (v[0] as u8, v[1], v[2], v[3])
                })
                .collect();
            Some((h.to_owned(), g))
        })
        .collect()
}

#[test]
#[ignore]
fn spec_guard_differential() {
    let (Ok(corpus), Ok(keys)) = (std::env::var("SPEC_CORPUS"), std::env::var("SPEC_KEYS")) else {
        eprintln!("SPEC_CORPUS and SPEC_KEYS unset: nothing to check");
        return;
    };
    let seeds: u64 = std::env::var("SPEC_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let limit: usize = std::env::var("SPEC_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(400_000);
    super::set_host_max_wave(32);
    super::set_host_hw_f16_rtz(true);
    super::set_host_native16(true);
    super::set_host_nvidia(true);
    super::set_view_heap_limit(999_999);
    super::set_view_title_limit(606_783);
    let mut by: Vec<(String, Vec<Vec<Guard>>)> = Vec::new();
    for (h, g) in read_keys(&std::fs::read_to_string(keys).unwrap()) {
        match by.iter_mut().find(|x| x.0 == h) {
            Some(x) => x.1.push(g),
            None => by.push((h, vec![g])),
        }
    }
    let bytes = std::fs::read(corpus).unwrap();
    let mut found: HashMap<String, &[u8]> = HashMap::new();
    let mut o = 8;
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        let raw = &bytes[o..o + n];
        o += n;
        let h = blake3::hash(raw).to_hex()[..16].to_owned();
        if by.iter().any(|x| x.0 == h) {
            found.insert(h, raw);
        }
    }
    let (mut programs, mut runs, mut differ, mut unfinished, mut missed) = (0, 0usize, 0usize, 0usize, 0usize);
    for (h, keys) in &by {
        let Some(&raw) = found.get(h) else {
            eprintln!("{h}: not in the corpus");
            continue;
        };
        let _ = spec::observed();
        if super::translate(raw).is_err() {
            eprintln!("{h}: does not translate");
            continue;
        }
        let pm = spec::observed().unwrap();
        let joined = spec::with_guards(keys, || super::translate(raw));
        let paths = spec::last_paths();
        let gm = spec::observed().unwrap();
        let Some(paths) = paths.filter(|p| p.applied).filter(|_| joined.is_ok()) else {
            eprintln!("{h}: not guarded: {:?}", spec::last_paths());
            continue;
        };
        programs += 1;
        let loads: Vec<u32> = paths.test_loads.iter().map(|t| t.0).collect();
        let kept: Vec<usize> = (0..keys.len()).filter(|&k| paths.taken[k].is_some()).collect();
        let mut bad = Vec::new();
        for seed in 0..seeds {
            let (_, at) = interp::probe_raw(&loads, || interp::run(&gm, seed, limit));
            let force_of = |key: &[Guard], skip: Option<usize>| -> HashMap<(u64, u64), u64> {
                let mut f = HashMap::new();
                for (load, dwords) in &paths.test_loads {
                    let Some(&(handle, base)) = at.get(load) else { continue };
                    for &(place, byte) in dwords {
                        for (j, &(s, d, b, v)) in key.iter().enumerate() {
                            if (s, d, b) == (place.0, place.1, byte) {
                                let v = if Some(j) == skip { v ^ 1 } else { v };
                                f.insert((handle, (base + 4 * u64::from((byte >> 2) & 3)) & 0xffff_ffff), u64::from(v));
                            }
                        }
                    }
                }
                f
            };
            let mut sets: Vec<(String, HashMap<(u64, u64), u64>, Option<usize>)> = Vec::new();
            for (j, &k) in kept.iter().enumerate() {
                sets.push((format!("key{k}"), force_of(&keys[k], None), Some(paths.entries[j])));
            }
            let first = &keys[kept[0]];
            for i in 0..first.len() {
                sets.push((format!("flip{i}"), force_of(first, Some(i)), None));
            }
            sets.push(("made-up".into(), HashMap::new(), None));
            for (what, force, entry) in sets {
                let a = interp::with_raw(force.clone(), || interp::run(&pm, seed, limit));
                let (b, seen) = interp::visited(|| interp::with_raw(force, || interp::run(&gm, seed, limit)));
                runs += 1;
                if let Some(e) = entry
                    && !seen.contains(&e)
                {
                    missed += 1;
                    bad.push(format!("{what}/{seed}: copy not run"));
                }
                if !a.finished || !b.finished {
                    unfinished += 1;
                } else if a.effects != b.effects {
                    differ += 1;
                    bad.push(format!("{what}/{seed}"));
                }
            }
        }
        eprintln!(
            "{h}: {} keys ({} kept), test {} insts, taken {:?}, plain {}, differing/missed {bad:?}",
            keys.len(),
            kept.len(),
            paths.test,
            paths.taken,
            paths.fallback
        );
    }
    eprintln!("{programs} programs, {runs} runs, {differ} differ, {missed} copies not run, {unfinished} unfinished (not compared)");
    assert_eq!(differ + missed, 0);
}
