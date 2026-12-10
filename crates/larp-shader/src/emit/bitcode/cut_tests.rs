//! Mesh programs cut to a pixel stage's inputs (`translate_mesh_for`)
//! store what the full translation stores for every output channel they
//! keep, and do everything else it does, in the same order: on
//! translations already made (`LARP_CUT_DIR`, ignored by default).

use std::collections::HashMap;

use super::interp::run_narrow;

/// `LARP_CUT_DIR` holds, per pair, `<ms>.full.ll` (the full translation),
/// `<ms>-<ps>.cut.ll` (cut for pixel program `<ps>`) and `<ms>-<ps>.map`:
/// a line `cut_element cut_column full_element full_column` per output
/// channel the cut program keeps. Every seed's record of the cut program,
/// its stores moved to the full program's elements, equals the full
/// program's with the stores of the channels left out taken away.
#[test]
#[ignore]
fn cut_meshes_store_the_same() {
    let dir = larp_core::switch::var("LARP_CUT_DIR").expect("LARP_CUT_DIR");
    let seeds: u64 = larp_core::switch::var("LARP_CUT_SEEDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    // Made-up values of all bits and of a few: the program's branches on
    // lane indices, counts and flags go both ways.
    const NARROW: [u64; 8] = [!0, 0xff, 0x7f, 0xf, 0x3, 0x1, 0x0, 0x10];
    let mut maps: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "map"))
        .collect();
    maps.sort();
    assert!(!maps.is_empty(), "no pairs in {dir}");
    let stores: Vec<u64> = ["storeVertexOutput.f32", "storeVertexOutput.i32"]
        .iter()
        .map(|s| super::interp::name_hash(s))
        .collect();
    let mut bad = Vec::new();
    let (mut pairs, mut finished, mut storing) = (0, 0, 0);
    let mut never = Vec::new();
    for map_path in maps {
        let stem = map_path.file_stem().unwrap().to_string_lossy().to_string();
        let ms = stem.split('-').next().unwrap();
        let read = |p: String| super::ll::read(&std::fs::read_to_string(p).unwrap()).unwrap();
        let full = read(format!("{dir}/{ms}.full.ll"));
        let cut = read(format!("{dir}/{stem}.cut.ll"));
        let map: HashMap<(u64, u64), (u64, u64)> = std::fs::read_to_string(&map_path)
            .unwrap()
            .lines()
            .map(|l| {
                let v: Vec<u64> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
                ((v[0], v[1]), (v[2], v[3]))
            })
            .collect();
        let kept: std::collections::HashSet<(u64, u64)> = map.values().copied().collect();
        pairs += 1;
        let mut stored = 0;
        for s in 0..seeds {
            let narrow = NARROW[(s % NARROW.len() as u64) as usize];
            let (x, y) = (run_narrow(&full, s, 3000, narrow), run_narrow(&cut, s, 3000, narrow));
            let full_effects: Vec<_> = x
                .effects
                .into_iter()
                .filter(|(what, a)| !stores.contains(what) || kept.contains(&(a[1], a[3])))
                .collect();
            let cut_effects: Vec<_> = y
                .effects
                .into_iter()
                .map(|(what, mut a)| {
                    if stores.contains(&what) {
                        let (e, c) = map[&(a[1], a[3])];
                        a[1] = e;
                        a[3] = c;
                    }
                    (what, a)
                })
                .collect();
            finished += usize::from(x.finished);
            stored += usize::from(cut_effects.iter().any(|(w, _)| stores.contains(w)));
            if full_effects != cut_effects || x.finished != y.finished {
                bad.push(format!("{stem} seed {s}"));
                break;
            }
        }
        storing += stored;
        if stored == 0 {
            never.push(stem);
        }
    }
    eprintln!("{pairs} pairs, {seeds} seeds, {finished} runs finished, {storing} stored outputs");
    assert!(bad.is_empty(), "differ: {bad:?}");
    assert!(never.is_empty(), "no run stored an output: {never:?}");
}
