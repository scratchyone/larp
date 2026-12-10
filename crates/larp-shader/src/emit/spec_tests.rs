//! Differential of value-specialised translations against the program they were made from, on
//! the CPU interpreter (`bitcode::interp`): the plain translation reads its table constants
//! through root constant buffer views holding the values, the variant has them as literals,
//! and every run must do the same.
//!
//! `SPEC_CORPUS=<created-shaders.bin> SPEC_HOT=<hashes.txt> cargo test --release -p larp-shader
//! spec_differential -- --ignored --nocapture` (a local corpus: nothing of it is in the repo).

use std::collections::HashMap;

use super::bitcode::interp;
use super::spec::{self, Values};

/// splitmix64.
fn next(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The bytes of one view for value set `kind`: 0 any dwords, 1 small integers (flags and
/// counts both ways), 2 floats a material holds (0, 1, halves, small).
fn view_bytes(kind: u32, len: usize, s: &mut u64) -> Vec<u8> {
    let floats = [0.0f32, 1.0, 0.5, 2.0, -1.0, 0.25, 4.0, 0.125];
    (0..len / 4)
        .flat_map(|_| {
            let w = match kind {
                0 => next(s) as u32,
                1 => (next(s) % 4) as u32,
                _ => floats[(next(s) % 8) as usize].to_bits(),
            };
            w.to_le_bytes()
        })
        .collect()
}

#[test]
#[ignore]
fn spec_differential() {
    let (Ok(corpus), Ok(hot)) = (std::env::var("SPEC_CORPUS"), std::env::var("SPEC_HOT")) else {
        eprintln!("SPEC_CORPUS and SPEC_HOT unset: nothing to check");
        return;
    };
    let seeds: u64 = std::env::var("SPEC_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let limit: usize = std::env::var("SPEC_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
    super::set_host_max_wave(32);
    super::set_host_hw_f16_rtz(true);
    super::set_host_native16(true);
    super::set_host_nvidia(true);
    super::set_view_heap_limit(999_999);
    super::set_view_title_limit(606_783);
    let want: Vec<String> = std::fs::read_to_string(hot).unwrap().split_whitespace().map(str::to_owned).collect();
    let bytes = std::fs::read(corpus).unwrap();
    let mut o = 8;
    let mut found = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        let raw = &bytes[o..o + n];
        o += n;
        let h = blake3::hash(raw).to_hex()[..16].to_owned();
        if want.contains(&h) {
            found.push((h, raw));
        }
    }
    let drop: u64 = std::env::var("SPEC_DROP").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let passes = (super::shader_opt() | super::bitcode::opt::ROOT_CBV) & !drop;
    let (mut programs, mut runs, mut differ, mut unfinished) = (0, 0usize, 0usize, 0usize);
    for (h, raw) in found {
        let Ok(plain) = super::with_shader_opt(passes, || super::translate(raw)) else {
            eprintln!("{h}: does not translate");
            continue;
        };
        let _ = spec::observed();
        let trial = |passes: u64, kind: u32, s0: u64| -> Option<(Vec<u64>, usize, usize, [u32; 4])> {
            let mut s = s0;
            let plain = spec::counting(|| super::with_shader_opt(passes, || super::translate(raw))).ok()?;
            let pm = spec::observed()?;
            let exclude = spec::unsafe_dwords(&plain.table_cbvs);
            let ps = spec::last_stats().map(|x| x.0).unwrap_or_default();
            let mut views: HashMap<(u8, u32), Vec<u8>> = HashMap::new();
            for &(slot, dword) in &plain.table_cbvs {
                views.entry((slot, dword / 8)).or_insert_with(|| view_bytes(kind, 4096, &mut s));
            }
            let values = Values { views: views.clone(), fill: None, exclude, only: None };
            let (variant, guard) = spec::counting(|| {
                spec::with_values(values, || super::with_shader_opt(passes, || super::translate(raw)))
            });
            if spec::refused() {
                return Some((Vec::new(), 0, 0, [0; 4]));
            }
            let variant = variant.ok()?;
            let vm = spec::observed()?;
            let vs = spec::last_stats().map(|x| x.0).unwrap_or_default();
            if variant.table_cbvs.iter().any(|&(slot, dword)| !views.contains_key(&(slot, dword / 8))) {
                return None;
            }
            let place_bytes = |cbvs: &[(u8, u32)]| -> HashMap<u64, Vec<u8>> {
                cbvs.iter()
                    .enumerate()
                    .map(|(k, &(slot, dword))| {
                        (u64::from(super::shader::SLOT_TABLE_CBVS) + k as u64, views[&(slot, dword / 8)].clone())
                    })
                    .collect()
            };
            let (pb, vb) = (place_bytes(&plain.table_cbvs), place_bytes(&variant.table_cbvs));
            let mut bad_seeds = Vec::new();
            let mut unfinished = 0;
            for seed in 0..seeds {
                let a = interp::with_cbv_bytes(pb.clone(), || interp::run(&pm, seed, limit));
                let b = interp::with_cbv_bytes(vb.clone(), || interp::run(&vm, seed, limit));
                if !a.finished || !b.finished {
                    unfinished += 1;
                } else if a.effects != b.effects {
                    bad_seeds.push(seed);
                }
            }
            Some((bad_seeds, guard.len(), unfinished, [ps.insts, vs.insts, ps.peak, vs.peak]))
        };
        if plain.table_cbvs.is_empty() {
            eprintln!("{h}: no table constants read at fixed offsets");
            continue;
        }
        programs += 1;
        let s0 = blake3::hash(h.as_bytes()).as_bytes()[0] as u64 + 1;
        let (mut bad, mut guards) = (0, 0);
        for kind in 0..3 {
            let Some((bad_seeds, g, unf, c)) = trial(passes, kind, s0 + u64::from(kind)) else {
                eprintln!("{h}: kind {kind} not compared");
                continue;
            };
            runs += seeds as usize;
            unfinished += unf;
            guards = guards.max(g);
            eprintln!("COUNTS {h} kind {kind} insts {} -> {} peak {} -> {}", c[0], c[1], c[2], c[3]);
            if bad_seeds.is_empty() {
                continue;
            }
            bad += bad_seeds.len();
            differ += bad_seeds.len();
            if std::env::var("SPEC_BISECT").is_ok() {
                for bit in 0..40 {
                    let b = 1u64 << bit;
                    if passes & b == 0 || b == super::bitcode::opt::ROOT_CBV {
                        continue;
                    }
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| trial(passes & !b, kind, s0 + u64::from(kind))));
                    if let Ok(Some((bs, ..))) = r && bs.is_empty() {
                        eprintln!("{h}: kind {kind}: same without pass bit {bit} ({b})");
                    }
                }
            }
        }
        eprintln!("{h}: {} table views, guard {guards} dwords, {bad} differing runs", plain.table_cbvs.len());
    }
    eprintln!("{programs} programs, {runs} runs, {differ} differ, {unfinished} unfinished (not compared)");
    assert_eq!(differ, 0);
}

/// The bytes of `slot, entry, len, bytes` records (specsim's values files).
fn read_views(b: &[u8]) -> HashMap<(u8, u32), Vec<u8>> {
    let mut v = HashMap::new();
    let mut o = 0;
    while o + 9 <= b.len() {
        let slot = b[o];
        let entry = u32::from_le_bytes(b[o + 1..o + 5].try_into().unwrap());
        let len = u32::from_le_bytes(b[o + 5..o + 9].try_into().unwrap()) as usize;
        o += 9;
        v.insert((slot, entry), b[o..o + len].to_vec());
        o += len;
    }
    v
}

/// Differential of card-guarded variants ([`spec::with_guard`]) against the plain program: for
/// each `<hash16>.<n>.vals` in `SPEC_VALS`, the variant is taken on the decisive dwords of those
/// bytes (as the runtime would) and the guarded module must do what the plain one does both
/// with those bytes (the copy runs) and with each guarded dword changed (the plain body runs),
/// and with random bytes.
///
/// `SPEC_CORPUS=<created-shaders.bin> SPEC_VALS=<dir> cargo test --release -p larp-shader
/// spec_guard_differential -- --ignored --nocapture`
#[test]
#[ignore]
fn spec_guard_differential() {
    let (Ok(corpus), Ok(dir)) = (std::env::var("SPEC_CORPUS"), std::env::var("SPEC_VALS")) else {
        eprintln!("SPEC_CORPUS and SPEC_VALS unset: nothing to check");
        return;
    };
    let seeds: u64 = std::env::var("SPEC_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let limit: usize = std::env::var("SPEC_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
    super::set_host_max_wave(32);
    super::set_host_hw_f16_rtz(true);
    super::set_host_native16(true);
    super::set_host_nvidia(true);
    super::set_view_heap_limit(999_999);
    super::set_view_title_limit(606_783);
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "vals"))
        .collect();
    files.sort();
    let want: Vec<String> =
        files.iter().filter_map(|p| p.file_name()?.to_str()?.split('.').next().map(str::to_owned)).collect();
    let bytes = std::fs::read(corpus).unwrap();
    let mut o = 8;
    let mut found: HashMap<String, &[u8]> = HashMap::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        let raw = &bytes[o..o + n];
        o += n;
        let h = blake3::hash(raw).to_hex()[..16].to_owned();
        if want.contains(&h) {
            found.insert(h, raw);
        }
    }
    let passes = super::shader_opt() | super::bitcode::opt::ROOT_CBV;
    let (mut programs, mut runs, mut differ, mut unfinished) = (0, 0usize, 0usize, 0usize);
    for p in &files {
        let name = p.file_stem().unwrap().to_string_lossy().into_owned();
        let h = name.split('.').next().unwrap();
        let Some(&raw) = found.get(h) else { continue };
        let Ok(plain) = spec::counting(|| super::with_shader_opt(passes, || super::translate(raw))) else {
            eprintln!("{name}: does not translate");
            continue;
        };
        let pm = spec::observed().unwrap();
        let cbvs = plain.table_cbvs.clone();
        let captured = read_views(&std::fs::read(p).unwrap());
        let values = Values {
            views: captured.clone(),
            fill: None,
            exclude: spec::unsafe_dwords(&cbvs),
            only: Some(spec::decisive_dwords(&cbvs)),
        };
        let (_, guard) = spec::with_values(values, || super::with_shader_opt(passes, || super::translate(raw)));
        if spec::refused() || guard.is_empty() {
            eprintln!("{name}: refused or no guard");
            continue;
        }
        let _ = spec::observed();
        let Ok(_) = spec::with_guard(&guard, &cbvs, || super::with_shader_opt(passes, || super::translate(raw))) else {
            eprintln!("{name}: guarded does not translate");
            continue;
        };
        let paths = spec::last_paths();
        let gm = spec::observed().unwrap();
        if !paths.is_some_and(|p| p.applied) {
            eprintln!("{name}: copy not worth guarding, plain kept: {paths:?}");
        }
        programs += 1;
        let mut s = blake3::hash(name.as_bytes()).as_bytes()[0] as u64 + 1;
        // Value sets: the captured bytes (copy runs); each guarded dword changed (plain body
        // runs); random bytes.
        let mut sets: Vec<(String, HashMap<(u8, u32), Vec<u8>>)> = Vec::new();
        let mut base = captured.clone();
        for &(slot, dword) in &cbvs {
            base.entry((slot, dword / 8)).or_insert_with(|| view_bytes(1, 4096, &mut s));
        }
        sets.push(("taken".into(), base.clone()));
        for (j, &(slot, dword, byte, v)) in guard.iter().enumerate() {
            let mut m = base.clone();
            let b = m.get_mut(&(slot, dword / 8)).unwrap();
            b[byte as usize..byte as usize + 4].copy_from_slice(&(v ^ 1).to_le_bytes());
            sets.push((format!("flip{j}"), m));
        }
        let mut r = HashMap::new();
        for &(slot, dword) in &cbvs {
            r.entry((slot, dword / 8)).or_insert_with(|| view_bytes(0, 4096, &mut s));
        }
        sets.push(("random".into(), r));
        let mut bad = Vec::new();
        for (what, views) in &sets {
            assert_eq!(spec::guard(&guard, views), what == "taken", "{name}: value set {what} decides the guard wrong");
            let pb: HashMap<u64, Vec<u8>> = cbvs
                .iter()
                .enumerate()
                .map(|(k, &(slot, dword))| {
                    (u64::from(super::shader::SLOT_TABLE_CBVS) + k as u64, views[&(slot, dword / 8)].clone())
                })
                .collect();
            for seed in 0..seeds {
                let a = interp::with_cbv_bytes(pb.clone(), || interp::run(&pm, seed, limit));
                let b = interp::with_cbv_bytes(pb.clone(), || interp::run(&gm, seed, limit));
                runs += 1;
                if !a.finished || !b.finished {
                    unfinished += 1;
                } else if a.effects != b.effects {
                    differ += 1;
                    bad.push(format!("{what}/{seed}"));
                }
            }
        }
        eprintln!("{name}: guard {} dwords, paths {paths:?}, {} value sets, differing {bad:?}", guard.len(), sets.len());
    }
    eprintln!("{programs} programs, {runs} runs, {differ} differ, {unfinished} unfinished (not compared)");
    assert_eq!(differ, 0);
}
