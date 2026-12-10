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
    regs: String,
    code: String,
    dst: String,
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
                regs: cols.iter().position(|c| *c == "regs").map(|i| f.get(i).copied().unwrap_or("")).unwrap_or("").into(),
                code: cols.iter().position(|c| *c == "code").map(|i| f.get(i).copied().unwrap_or("")).unwrap_or("").into(),
                dst: cols.iter().position(|c| *c == "dst").map(|i| f.get(i).copied().unwrap_or("")).unwrap_or("").into(),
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
    let registry: HashMap<&'static str, Op> = rows
        .iter()
        .filter_map(|r| rdna2_sem::wave::find_op(&r.op))
        .map(|o| (o.name, o.clone()))
        .collect();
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

fn reg_code(name: &str) -> Option<(char, usize)> {
    match name {
        "vcc_lo" => Some(('s', 106)),
        "vcc_hi" => Some(('s', 107)),
        "m0" => Some(('s', 124)),
        "exec_lo" => Some(('s', 126)),
        "exec_hi" => Some(('s', 127)),
        _ => {
            let (k, n) = name.split_at(1);
            let k = k.chars().next()?;
            (k == 'v' || k == 's').then(|| n.parse().ok().map(|n| (k, n)))?
        }
    }
}

/// Every row that carries its instruction's machine code runs as that one instruction through `wave::step` on
/// lane 0 of a wave32 (EXEC = lane 0 for vector ops), modifiers and all, and the measured destination word (or
/// lane bit, or SCC) must come out. This is where the modifier rows (clamp, omod, neg/abs, op_sel, SDWA) are checked.
/// Ops defined around an uninterpreted function (transcendentals) are compared against the default concrete
/// model and reported as `uf~`, never failed.
#[test]
fn hardware_vectors_step() {
    use larp_shader::gfx10;
    use rdna2_sem::wave::{self, Wave};
    let rows = load();
    let known = known();
    let mut tally: BTreeMap<String, [usize; 6]> = BTreeMap::new();
    let mut why: BTreeMap<String, usize> = BTreeMap::new();
    let mut failures = Vec::new();
    let mut uf = 0usize;
    for r in rows.iter().filter(|r| !r.code.is_empty() && !r.dst.is_empty()) {
        let t = tally.entry(r.op.clone()).or_default();
        let op = wave::find_op(&r.op);
        let float = op.map_or(true, |o| o.src.iter().chain(o.dst.iter()).any(|t| t.is_float()));
        let mode = match r.mode {
            Some(m) => m,
            None if !float => 0x1C0,
            None => {
                t[4] += 1;
                continue;
            }
        };
        let mut w: Wave<C> = Wave::new(32, 256, mode);
        let salu = r.op.starts_with("s_");
        if !salu {
            w.set_exec(&C::new(32, 1));
        }
        for kv in r.regs.split(';').filter(|s| !s.is_empty()) {
            let (k, v) = kv.split_once('=').unwrap();
            let v = hex(v).unwrap();
            if k == "scc" {
                w.scc = C::new(1, v & 1);
                continue;
            }
            if !salu && k.starts_with("exec") {
                continue;
            }
            match reg_code(k) {
                Some(('v', n)) => w.set_v(n, 0, C::u32(v as u32)).unwrap(),
                Some(('s', n)) => w.sgpr[n] = C::u32(v as u32),
                _ => panic!("{}: register {k}", r.reference),
            }
        }
        let mut bytes: Vec<u8> = r.code.split(',').flat_map(|x| u32::from_str_radix(x, 16).unwrap().to_le_bytes()).collect();
        bytes.extend(0xbf81_0000u32.to_le_bytes());
        let inst = match gfx10::decode(&bytes) {
            Ok(v) if !v.is_empty() => v.into_iter().next().unwrap(),
            _ => {
                *why.entry("decode".into()).or_default() += 1;
                t[5] += 1;
                continue;
            }
        };
        if let Err(e) = wave::step(&mut w, &inst) {
            let key = e.0.split(':').next().unwrap_or("").chars().take(60).collect::<String>();
            *why.entry(key).or_default() += 1;
            t[5] += 1;
            continue;
        }
        let read = |name: &str| -> u128 {
            if name == "scc" {
                return w.scc.v;
            }
            let parts: Vec<&str> = name.split(':').collect();
            let one = |p: &str| match reg_code(p) {
                Some(('v', n)) => w.vu(n, 0) as u128,
                Some(('s', n)) => w.su(n as u8) as u128,
                _ => panic!("dst {p}"),
            };
            parts.iter().enumerate().map(|(i, p)| one(p) << (32 * i)).sum()
        };
        t[0] += 1;
        let got = read(&r.dst);
        let (got, want) = match (r.d, r.sd) {
            (Some(d), _) => (got, d),
            (None, Some(sd)) => (if r.dst == "scc" { got } else { got & 1 }, sd),
            _ => continue,
        };
        if got == want {
            t[1] += 1;
        } else if op.is_some_and(|o| matches!(o.def, Def::Uf(_))) {
            t[3] += 1;
            uf += 1;
        } else if known.contains_key(&r.reference) {
            t[3] += 1;
        } else {
            t[2] += 1;
            failures.push(format!("{} [{}] mode {:x?} regs {}: got {:#x}, measured {:#x} ({}; {})", r.op, r.asm, r.mode, r.regs, got, want, r.gpu, r.reference));
        }
    }
    println!("{:<24} {:>6} {:>6} {:>6} {:>5} {:>6} {:>6}", "op", "ran", "agree", "differ", "known/uf~", "mode?", "unsup");
    for (name, t) in &tally {
        println!("{:<24} {:>6} {:>6} {:>6} {:>5} {:>6} {:>6}", name, t[0], t[1], t[2], t[3], t[4], t[5]);
    }
    for (k, n) in &why {
        println!("UNSUPPORTED {n} {k}");
    }
    for f in &failures {
        println!("DISAGREE {f}");
    }
    let total: [usize; 6] = tally.values().fold([0; 6], |mut a, t| {
        for i in 0..6 {
            a[i] += t[i];
        }
        a
    });
    println!("TOTAL ran {} agree {} differ {} known {} uf~ {} mode? {} unsupported {}", total[0], total[1], total[2], total[3] - uf, uf, total[4], total[5]);
    assert!(failures.is_empty(), "{} hardware rows disagree with wave::step", failures.len());
}
