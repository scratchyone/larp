//! Hardware-measured RDNA2 results (tests/hw/*.tsv, see tests/hw/SOURCES.md) through the concrete reading.
//!
//! Each plain-form row (no modifiers, no SDWA/DPP/op_sel) of a registered op runs through `op.c` with the row's
//! MODE and sources and must give the measured word, compared at the op's result width. A disagreement on an
//! `Exact` op fails the test unless tests/hw/known.tsv lists its ref with a classification. Rows of `Uf` ops are
//! compared against the default concrete model and reported, never failed: the model is a stand-in. Rows with
//! modifiers wait for `crate::valu`. `cargo test -p rdna2-sem --test hw -- --nocapture` prints the per-op table.

use rdna2_sem::bv::C;
use rdna2_sem::ops::{self, Def, LaneIn, Op, Ty};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

struct Row {
    file: String,
    op: String,
    mods: String,
    /// None when the source does not say which MODE the hardware ran with.
    mode: Option<u32>,
    src: Vec<u128>,
    dinit: Option<u128>,
    d: Option<u128>,
    sd: Option<u128>,
    gpu: String,
    asm: String,
    reference: String,
}

fn hex(s: &str) -> Option<u128> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let v = s.strip_prefix("0x").map(|h| u128::from_str_radix(h, 16)).unwrap_or_else(|| s.parse());
    Some(v.unwrap_or_else(|e| panic!("bad number {s:?}: {e}")))
}

fn load() -> Vec<Row> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/hw");
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "tsv") && !p.ends_with("known.tsv")).collect();
    // AnyPS5's rows (GPL-2.0-only) live outside the crate, in RDNA2_SEM_HW_DATA.
    if let Ok(d) = std::env::var("RDNA2_SEM_HW_DATA") {
        let p = Path::new(&d).join("anyps5.tsv");
        if p.exists() {
            files.push(p);
        }
    }
    files.sort();
    let mut rows = Vec::new();
    for p in files {
        let text = std::fs::read_to_string(&p).unwrap();
        let mut cols: Vec<&str> = Vec::new();
        for line in text.lines() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            if cols.is_empty() {
                cols = f;
                continue;
            }
            let get = |k: &str| f[cols.iter().position(|c| *c == k).unwrap_or_else(|| panic!("{p:?}: no column {k}"))];
            rows.push(Row {
                file: p.file_name().unwrap().to_string_lossy().into(),
                op: get("op").into(),
                mods: get("mods").into(),
                mode: if get("mode") == "unk" { None } else { Some(hex(get("mode")).expect("mode") as u32) },
                src: get("src").split(',').filter(|s| !s.is_empty()).map(|s| hex(s).unwrap()).collect(),
                dinit: hex(get("dinit")),
                d: hex(get("d")),
                sd: hex(get("sd")),
                gpu: get("gpu").into(),
                asm: get("asm").into(),
                reference: get("ref").into(),
            });
        }
    }
    rows
}

fn known() -> HashMap<String, String> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/hw/known.tsv");
    let Ok(text) = std::fs::read_to_string(p) else { return HashMap::new() };
    text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).map(|l| {
        let mut f = l.splitn(2, '\t');
        (f.next().unwrap().to_string(), f.next().unwrap_or("").to_string())
    }).collect()
}

/// The op's source operands from the row: register words cut to each source's width, and the destination's old
/// word as the last source of the ops that read D (v_mac/v_fmac accumulators, s_bitset read-modify-write).
fn sources(op: &Op, r: &Row) -> Option<Vec<C>> {
    let mut words = r.src.clone();
    let reads_d = ["v_mac_", "v_fmac_", "s_bitset"].iter().any(|p| op.name.starts_with(p));
    if op.src.len() == words.len() + 1 && reads_d {
        words.push(r.dinit?);
    }
    if words.len() != op.src.len() {
        return None;
    }
    Some(op.src.iter().zip(words).map(|(t, w)| C::new(t.width(), w & rdna2_sem::bv::mask(t.width()))).collect())
}

#[derive(Default)]
struct Tally {
    rows: usize,
    run: usize,
    agree: usize,
    disagree: usize,
    known: usize,
    uf_differs: usize,
    needs_valu: usize,
    shape: usize,
    mode_unknown: usize,
    gpus: std::collections::BTreeSet<String>,
}

#[test]
fn hardware_vectors() {
    let rows = load();
    assert!(!rows.is_empty(), "no vectors under tests/hw");
    let registry: HashMap<&'static str, Op> = ops::all().into_iter().map(|o| (o.name, o)).collect();
    let known = known();
    let mut tally: BTreeMap<String, Tally> = BTreeMap::new();
    let mut failures = Vec::new();
    for r in &rows {
        let t = tally.entry(r.op.clone()).or_default();
        t.rows += 1;
        t.gpus.insert(r.gpu.clone());
        let Some(op) = registry.get(r.op.as_str()) else { continue };
        if r.mods != "-" {
            t.needs_valu += 1;
            continue;
        }
        let Some(src) = sources(op, r) else {
            t.shape += 1;
            continue;
        };
        let float = op.src.iter().chain(op.dst.iter()).any(|t| t.is_float());
        let mode = match r.mode {
            Some(m) => m,
            None if !float => 0,
            None => {
                t.mode_unknown += 1;
                continue;
            }
        };
        t.run += 1;
        let out = (op.c)(&LaneIn { mode: C::u32(mode), src });
        let mut bad = Vec::new();
        if let (Some(want), Some(got), Some(ty)) = (r.d, &out.d, op.dst) {
            let w = if ty == Ty::Bit { 1 } else { ty.width() };
            let want = want & rdna2_sem::bv::mask(w);
            if got.v != want {
                bad.push(format!("d {:#x} measured {:#x}", got.v, want));
            }
        }
        if let (Some(want), Some(got)) = (r.sd, &out.sd) {
            if got.v != want {
                bad.push(format!("sd {} measured {}", got.v, want));
            }
        }
        if bad.is_empty() {
            t.agree += 1;
        } else if matches!(op.def, Def::Uf(_)) {
            t.uf_differs += 1;
        } else if known.contains_key(&r.reference) {
            t.known += 1;
        } else {
            t.disagree += 1;
            failures.push(format!("{} [{}] mode {:x?} src {:x?}: {} ({}; {} {})", r.op, r.asm, r.mode, r.src, bad.join(", "), r.gpu, r.file, r.reference));
        }
    }
    println!("{:<24} {:>5} {:>5} {:>6} {:>6} {:>5} {:>6} {:>6} {:>5} {:>5}  gpus", "op", "rows", "run", "agree", "differ", "known", "uf~", "valu", "shape", "mode?");
    for (name, t) in &tally {
        let reg = if registry.contains_key(name.as_str()) { "" } else { "  (not registered)" };
        println!("{:<24} {:>5} {:>5} {:>6} {:>6} {:>5} {:>6} {:>6} {:>5} {:>5}  {}{}", name, t.rows, t.run, t.agree, t.disagree, t.known, t.uf_differs, t.needs_valu, t.shape, t.mode_unknown, t.gpus.iter().cloned().collect::<Vec<_>>().join(","), reg);
    }
    for f in &failures {
        println!("DISAGREE {f}");
    }
    assert!(failures.is_empty(), "{} hardware rows disagree with the concrete reading", failures.len());
}
