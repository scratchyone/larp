//! The transcendentals (`ops::trans`): the guide's functional examples, measured
//! hardware words (Leonida's, in `tests/hw/leonida.tsv`; AnyPS5's, GPL-2.0-only and so
//! kept outside the crate, read from `$RDNA2_SEM_HW_DATA/anyps5_trans.txt` when set), an independent
//! plain-Rust restatement of every special case, and the axioms (true for the
//! correctly rounded stand-in and for every measured in-domain word, false two
//! units away). `#[ignore]`d tests are exhaustive over f32 (run on a big box).

use rdna2_sem::bv::{self, C, S};
use rdna2_sem::fp::{F16, F32, Fmt};
use rdna2_sem::ops::{self, LaneIn, trans};
use rdna2_sem::uf;
use rustc_apfloat::ieee::{Double, Half};
use rustc_apfloat::{Float, FloatConvert};
use std::cell::Cell;
use std::collections::HashMap;

const OPS32: [&str; 8] = [
    "v_rcp_f32",
    "v_rcp_iflag_f32",
    "v_rsq_f32",
    "v_sqrt_f32",
    "v_log_f32",
    "v_exp_f32",
    "v_sin_f32",
    "v_cos_f32",
];
const OPS16: [&str; 7] = [
    "v_rcp_f16",
    "v_rsq_f16",
    "v_sqrt_f16",
    "v_log_f16",
    "v_exp_f16",
    "v_sin_f16",
    "v_cos_f16",
];

const IEEE: u32 = 1 << 9;
const OVFL: u32 = 1 << 23;

fn fmt(op: &str) -> Fmt {
    if op.ends_with("f16") { F16 } else { F32 }
}

fn run(op: &ops::Op, mode: u32, x: u128) -> u128 {
    let w = op.src[0].width();
    (op.c)(&LaneIn {
        mode: C::u32(mode),
        src: vec![C::new(w, x)],
    })
    .d
    .unwrap()
    .v
}

// ---------------------------------------------------------------------------
// UF models for the tests.

thread_local! {
    /// Offset (in units of the last place) added to the reference's bits.
    static OFFSET: Cell<i64> = const { Cell::new(0) };
    /// The last application seen: (name, argument).
    static SEEN: Cell<Option<(&'static str, u128)>> = const { Cell::new(None) };
}

fn offset_model(name: &str, args: &[C], w: u32) -> C {
    let r = uf::reference(name, args, w);
    if let Some(stat) = uf_names().into_iter().find(|n| *n == name) {
        SEEN.with(|s| s.set(Some((stat, args[0].v))));
    }
    let o = OFFSET.with(|o| o.get());
    C::new(w, (r.v as i128 + o as i128) as u128 & bv::mask(w))
}

fn with_offset<T>(o: i64, f: impl FnOnce() -> T) -> T {
    OFFSET.with(|c| c.set(o));
    SEEN.with(|s| s.set(None));
    bv::set_uf_model(Some(offset_model));
    let r = f();
    bv::set_uf_model(None);
    OFFSET.with(|c| c.set(0));
    r
}

fn axioms_hold(name: &str, x: u128, r: u128) -> bool {
    let w = trans::fmt_of(name).unwrap().w();
    trans::axioms(name, &C::new(w, x), &C::new(w, r))
        .iter()
        .all(|(_, a)| a.v == 1)
}

/// How a measured word relates to the semantics.
#[derive(Debug, PartialEq)]
enum Fit {
    /// UF-independent and equal.
    Exact,
    /// Reached by an axiom-satisfying UF value this many units from the stand-in.
    Uf(i64),
    Mismatch(u128),
}

fn fit(op: &ops::Op, mode: u32, x: u128, want: u128) -> Fit {
    let base = with_offset(0, || run(op, mode, x));
    let other = with_offset(1, || run(op, mode, x));
    let seen = with_offset(0, || {
        run(op, mode, x);
        SEEN.with(|s| s.get())
    });
    if base == other || seen.is_none() {
        return if base == want {
            Fit::Exact
        } else {
            Fit::Mismatch(base)
        };
    }
    let (name, arg) = seen.unwrap();
    let r0 = uf::reference(name, &[C::new(fmt(op.name).w(), arg)], fmt(op.name).w()).v as i64;
    for d in (0..=64i64).flat_map(|d| [d, -d]) {
        let r = (r0 + d) as u128 & bv::mask(fmt(op.name).w());
        if with_offset(d, || run(op, mode, x)) == want && axioms_hold(name, arg, r) {
            return Fit::Uf(d);
        }
    }
    Fit::Mismatch(base)
}

// ---------------------------------------------------------------------------
// The guide's functional examples (RDNA 2 ISA, 30 Nov 2020, §12.8).

const GUIDE: &[(&str, u128, u128)] = &[
    ("v_exp_f32", 0xff800000, 0x00000000),
    ("v_exp_f32", 0x80000000, 0x3f800000),
    ("v_exp_f32", 0x7f800000, 0x7f800000),
    ("v_log_f32", 0xff800000, 0xffc00000),
    ("v_log_f32", 0xbf800000, 0xffc00000),
    ("v_log_f32", 0x80000000, 0xff800000),
    ("v_log_f32", 0x00000000, 0xff800000),
    ("v_log_f32", 0x3f800000, 0x00000000),
    ("v_log_f32", 0x7f800000, 0x7f800000),
    ("v_rcp_f32", 0xff800000, 0x80000000),
    ("v_rcp_f32", 0xc0000000, 0xbf000000),
    ("v_rcp_f32", 0x80000000, 0xff800000),
    ("v_rcp_f32", 0x00000000, 0x7f800000),
    ("v_rcp_f32", 0x7f800000, 0x00000000),
    ("v_rsq_f32", 0xff800000, 0xffc00000),
    ("v_rsq_f32", 0x80000000, 0xff800000),
    ("v_rsq_f32", 0x00000000, 0x7f800000),
    ("v_rsq_f32", 0x40800000, 0x3f000000),
    ("v_rsq_f32", 0x7f800000, 0x00000000),
    ("v_sqrt_f32", 0xff800000, 0xffc00000),
    ("v_sqrt_f32", 0x80000000, 0x80000000),
    ("v_sqrt_f32", 0x00000000, 0x00000000),
    ("v_sqrt_f32", 0x40800000, 0x40000000),
    ("v_sqrt_f32", 0x7f800000, 0x7f800000),
    ("v_sin_f32", 0xff800000, 0xffc00000),
    ("v_sin_f32", 0xff7fffff, 0x00000000),
    ("v_sin_f32", 0x80000000, 0x80000000),
    ("v_sin_f32", 0x3e800000, 0x3f800000),
    ("v_sin_f32", 0x7f800000, 0xffc00000),
    ("v_cos_f32", 0xff800000, 0xffc00000),
    ("v_cos_f32", 0xff7fffff, 0x3f800000),
    ("v_cos_f32", 0x80000000, 0x3f800000),
    ("v_cos_f32", 0x3e800000, 0x00000000),
    ("v_cos_f32", 0x7f800000, 0xffc00000),
    ("v_rcp_f16", 0xfc00, 0x8000),
    ("v_rcp_f16", 0xc000, 0xb800),
    ("v_rcp_f16", 0x8000, 0xfc00),
    ("v_rcp_f16", 0x0000, 0x7c00),
    ("v_rcp_f16", 0x7c00, 0x0000),
    ("v_sqrt_f16", 0xfc00, 0xfe00),
    ("v_sqrt_f16", 0x8000, 0x8000),
    ("v_sqrt_f16", 0x0000, 0x0000),
    ("v_sqrt_f16", 0x4400, 0x4000),
    ("v_sqrt_f16", 0x7c00, 0x7c00),
    ("v_rsq_f16", 0xfc00, 0xfe00),
    ("v_rsq_f16", 0x8000, 0xfc00),
    ("v_rsq_f16", 0x0000, 0x7c00),
    ("v_rsq_f16", 0x4400, 0x3800),
    ("v_rsq_f16", 0x7c00, 0x0000),
    ("v_log_f16", 0xfc00, 0xfe00),
    ("v_log_f16", 0xbc00, 0xfe00),
    ("v_log_f16", 0x8000, 0xfc00),
    ("v_log_f16", 0x0000, 0xfc00),
    ("v_log_f16", 0x3c00, 0x0000),
    ("v_log_f16", 0x7c00, 0x7c00),
    ("v_exp_f16", 0xfc00, 0x0000),
    ("v_exp_f16", 0x8000, 0x3c00),
    ("v_exp_f16", 0x7c00, 0x7c00),
    ("v_sin_f16", 0xfc00, 0xfe00),
    ("v_sin_f16", 0xfbff, 0x0000),
    ("v_sin_f16", 0x8000, 0x8000),
    ("v_sin_f16", 0x3400, 0x3c00),
    ("v_sin_f16", 0x7bff, 0x0000),
    ("v_sin_f16", 0x7c00, 0xfe00),
    ("v_cos_f16", 0xfc00, 0xfe00),
    ("v_cos_f16", 0xfbff, 0x3c00),
    ("v_cos_f16", 0x8000, 0x3c00),
    ("v_cos_f16", 0x3400, 0x0000),
    ("v_cos_f16", 0x7bff, 0x3c00),
];

#[test]
fn guide_functional_examples() {
    let mut bad = Vec::new();
    for &(name, x, want) in GUIDE {
        let op = ops::find(name).unwrap();
        // The examples hold in every MODE the guide's text allows: both IEEE values,
        // every denormal setting.
        for mode in [0x0c0, 0x0f0, 0x000, 0x2c0, 0x2f0, 0x200] {
            match fit(&op, mode, x, want) {
                Fit::Exact | Fit::Uf(0) => {}
                f => bad.push(format!(
                    "{name}({x:#x}) mode {mode:#x}: {f:?}, want {want:#x}"
                )),
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

// ---------------------------------------------------------------------------
// Measured words.

/// A measured-data file outside the crate (`$RDNA2_SEM_HW_DATA/<name>`), if provided.
fn hw_data(name: &str) -> Option<String> {
    let dir = std::env::var("RDNA2_SEM_HW_DATA").ok()?;
    Some(
        std::fs::read_to_string(std::path::Path::new(&dir).join(name))
            .unwrap_or_else(|e| panic!("{dir}/{name}: {e}")),
    )
}

/// Checks (op, MODE, source, measured word) rows; prints a per-op table.
fn check_measured(rows: &[(String, u32, u128, u128, String)]) {
    let mut stats: HashMap<(String, String), [u64; 3]> = HashMap::new();
    let mut bad = Vec::new();
    for (name, mode, x, want, src) in rows {
        let op = ops::find(name).unwrap();
        let e = stats.entry((name.clone(), src.clone())).or_insert([0; 3]);
        match fit(&op, *mode, *x, *want) {
            Fit::Exact => e[0] += 1,
            Fit::Uf(d) => {
                e[1] += 1;
                e[2] = e[2].max(d.unsigned_abs());
            }
            Fit::Mismatch(got) => bad.push(format!(
                "{name} mode {mode:#x} {x:#x} -> {want:#x} ({src}): semantics give {got:#x}"
            )),
        }
    }
    let mut keys: Vec<_> = stats.keys().cloned().collect();
    keys.sort();
    for k in keys {
        let s = stats[&k];
        eprintln!(
            "{:<16} {:<40} exact {:>5}  uf {:>5}  max |uf − correctly rounded| {} ulp",
            k.0, k.1, s[0], s[1], s[2]
        );
    }
    eprintln!("{} measured words", rows.len());
    assert!(
        bad.is_empty(),
        "{} of {} measured words disagree:\n{}",
        bad.len(),
        rows.len(),
        bad.join("\n")
    );
}

/// Leonida's plain-form rows (tests/hw/leonida.tsv) of the trans ops.
#[test]
fn leonida_hardware_vectors() {
    let text =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/hw/leonida.tsv"))
            .unwrap();
    let names: Vec<&str> = OPS32.iter().chain(OPS16.iter()).copied().collect();
    let mut cols: Vec<&str> = Vec::new();
    let mut rows = Vec::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let f: Vec<&str> = line.split('\t').collect();
        if cols.is_empty() {
            cols = f;
            continue;
        }
        let get = |k: &str| f[cols.iter().position(|c| *c == k).unwrap()];
        if !names.contains(&get("op"))
            || get("mods") != "-"
            || get("mode") == "unk"
            || get("d").is_empty()
        {
            continue;
        }
        let h = |s: &str| u128::from_str_radix(s.trim_start_matches("0x"), 16).unwrap();
        let w = fmt(get("op")).w();
        rows.push((
            get("op").to_string(),
            h(get("mode")) as u32,
            h(get("src")) & bv::mask(w),
            h(get("d")) & bv::mask(w),
            get("ref")
                .split(':')
                .nth(1)
                .unwrap_or("leonida")
                .to_string(),
        ));
    }
    assert!(rows.len() >= 400, "only {} rows", rows.len());
    check_measured(&rows);
}

#[test]
fn anyps5_hardware_vectors() {
    let Some(text) = hw_data("anyps5_trans.txt") else {
        eprintln!("RDNA2_SEM_HW_DATA unset: skipped");
        return;
    };
    let rows: Vec<_> = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|line| {
            let f: Vec<&str> = line.split_whitespace().collect();
            let h = |s: &str| u128::from_str_radix(s, 16).unwrap();
            (
                f[0].to_string(),
                h(f[1]) as u32,
                h(f[2]),
                h(f[3]),
                f[4].to_string(),
            )
        })
        .collect();
    check_measured(&rows);
}

/// v_rcp_f32 = rcp_f32(mantissa) × 2^-e: with the measured mantissa table as the
/// model, every measured exponent and sign comes out exactly.
#[test]
fn rcp_exponent_structure_matches_hardware() {
    thread_local! {
        static TABLE: std::cell::RefCell<HashMap<u128, u128>> = std::cell::RefCell::new(HashMap::new());
    }
    fn table_model(name: &str, args: &[C], w: u32) -> C {
        assert_eq!(name, uf::name::RCP_F32);
        TABLE.with(|t| {
            C::new(
                w,
                *t.borrow().get(&args[0].v).expect("mantissa not measured"),
            )
        })
    }
    let Some(text) = hw_data("anyps5_trans.txt") else {
        eprintln!("RDNA2_SEM_HW_DATA unset: skipped");
        return;
    };
    let rows: Vec<(u128, u128)> = text
        .lines()
        .filter(|l| l.ends_with("RcpHardware"))
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (
                u128::from_str_radix(f[2], 16).unwrap(),
                u128::from_str_radix(f[3], 16).unwrap(),
            )
        })
        .collect();
    for &(x, y) in &rows {
        if x >> 23 == 127 {
            TABLE.with(|t| t.borrow_mut().insert(x, y));
            assert!(
                axioms_hold(uf::name::RCP_F32, x, y),
                "measured rcp({x:#x}) = {y:#x} breaks the axiom"
            );
        }
    }
    assert_eq!(TABLE.with(|t| t.borrow().len()), 256);
    bv::set_uf_model(Some(table_model));
    let op = ops::find("v_rcp_f32").unwrap();
    for &(x, y) in &rows {
        assert_eq!(run(&op, 0x2f0, x), y, "v_rcp_f32({x:#x})");
    }
    bv::set_uf_model(None);
}

// ---------------------------------------------------------------------------
// Independent restatement.

fn half_round(v: f64) -> u128 {
    let mut loses = false;
    let h: Half = Double::from_bits(v.to_bits() as u128)
        .convert(&mut loses)
        .value;
    h.to_bits()
}

fn f32_round(v: f64) -> u128 {
    (v as f32).to_bits() as u128
}

/// The semantics written again in plain Rust: MODE bits, the special-case
/// tables, and the correctly rounded stand-in for in-domain values.
fn spec(op: &str, mode: u32, x: u128) -> u128 {
    let f = fmt(op);
    let w = f.w();
    let (sign, exp_m, man_m, qbit) = (f.sign_bit(), f.exp_mask(), f.man_mask(), f.quiet_bit());
    let ieee = mode & IEEE != 0;
    let (den_in, den_out, ovfl) = if f == F16 {
        (mode >> 6 & 1 != 0, mode >> 7 & 1 != 0, mode & OVFL != 0)
    } else if op == "v_sin_f32" {
        (mode >> 4 & 1 != 0, mode >> 5 & 1 != 0, false)
    } else {
        (false, false, false)
    };
    let is_nan = |v: u128| v & exp_m == exp_m && v & man_m != 0;
    let is_den = |v: u128| v & exp_m == 0 && v & man_m != 0;
    if is_nan(x) {
        return if ieee { x | qbit } else { x };
    }
    let x = if is_den(x) && !den_in { x & sign } else { x };
    let neg = x & sign != 0;
    let val = if f == F16 {
        uf::f16_of(&C::new(16, x))
    } else {
        f32::from_bits(x as u32) as f64
    };
    let round = |v: f64| {
        if f == F16 {
            half_round(v)
        } else {
            f32_round(v)
        }
    };
    let one = (f.bias() as u128) << f.m;
    let dnan = f.default_nan();
    let inf = f.inf();
    let base = op.trim_start_matches("v_").split('_').next().unwrap();
    let r = match base {
        "rcp" => round(1.0 / val),
        "rsq" if val == 0.0 => inf | (x & sign),
        "rsq" if neg => dnan,
        "rsq" => round(1.0 / val.sqrt()),
        "sqrt" if val == 0.0 => x,
        "sqrt" if neg => dnan,
        "sqrt" => round(val.sqrt()),
        "log" if val == 0.0 => inf | sign,
        "log" if neg => dnan,
        "log" => round(val.log2()),
        "exp" => round(val.exp2()),
        "sin" | "cos" => {
            let cos = base == "cos";
            if val.is_infinite() {
                dnan
            } else if val == 0.0 {
                if cos { one } else { x }
            } else if (val * 4.0).fract() == 0.0 {
                let q = ((val.abs() * 4.0) % 4.0) as u32 + cos as u32;
                match q % 4 {
                    1 => one | if !cos && neg { sign } else { 0 },
                    3 => one | if cos || !neg { sign } else { 0 },
                    _ => 0,
                }
            } else if !cos && f == F32 && val.abs() < 1.5 * 2f64.powi(-12) {
                let p = val * f32::from_bits(0x40c90fd5) as f64; // exact in f64
                let r = f32_round(p);
                if is_den(r) && !den_out { r & sign } else { r }
            } else {
                let t = std::f64::consts::TAU * (val - val.round());
                let r = round(if cos { t.cos() } else { t.sin() });
                if r & !sign == 0 { 0 } else { r }
            }
        }
        _ => unreachable!(),
    };
    // f32 rcp of a result below 2^-126 is +0 of the sign, whatever MODE (also covered by
    // the output flush); FP16_OVFL; output flush.
    let r = if !is_nan(r) && is_den(r) && !den_out {
        r & sign
    } else {
        r
    };
    let r = if f == F16 && ovfl && r & !sign == inf && x & !sign != inf {
        (r & sign) | f.max_finite()
    } else {
        r
    };
    let _ = w;
    r
}

fn modes_for(op: &str) -> Vec<u32> {
    let mut v = Vec::new();
    for ieee in [0, IEEE] {
        for d in 0..4u32 {
            if fmt(op) == F16 {
                for o in [0, OVFL] {
                    v.push(ieee | 0x30 | d << 6 | o);
                }
            } else {
                v.push(ieee | 0xc0 | d << 4);
            }
        }
    }
    v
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

fn check_input(op: &ops::Op, x: u128, modes: &[u32]) -> Option<String> {
    for &m in modes {
        let ours = run(op, m, x);
        let want = spec(op.name, m, x);
        if ours != want {
            return Some(format!(
                "{}({x:#x}) mode {m:#x}: semantics {ours:#x}, restatement {want:#x}",
                op.name
            ));
        }
    }
    None
}

#[test]
fn f16_every_input_every_mode() {
    for name in OPS16 {
        let op = ops::find(name).unwrap();
        let modes = modes_for(name);
        let bad: Vec<String> = (0..1u128 << 16)
            .filter_map(|x| check_input(&op, x, &modes))
            .take(10)
            .collect();
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}

fn f32_edges() -> Vec<u128> {
    let mut v = Vec::new();
    for e in [
        0u128, 1, 2, 100, 103, 104, 115, 116, 117, 125, 126, 127, 128, 129, 150, 151, 152, 158,
        159, 252, 253, 254, 255,
    ] {
        for m in [
            0u128, 1, 2, 0x400000, 0x7ffffe, 0x7fffff, 0x123456, 0x145f30, 0x145f31, 0x200000,
            0x600000,
        ] {
            for s in [0u128, 1 << 31] {
                v.push(s | e << 23 | m);
            }
        }
    }
    v
}

#[test]
fn f32_edges_and_random() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let inputs: Vec<u128> = f32_edges()
        .into_iter()
        .chain((0..200_000).map(|_| rng.next() as u32 as u128))
        .collect();
    for name in OPS32 {
        let op = ops::find(name).unwrap();
        let modes = modes_for(name);
        let bad: Vec<String> = inputs
            .iter()
            .filter_map(|&x| check_input(&op, x, &modes))
            .take(10)
            .collect();
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}

/// Every f32 input of every f32 op under every MODE that matters (`TRANS_OP` picks
/// one op). About 8 minutes per op on 4 cores: run on a big box.
#[test]
#[ignore]
fn f32_exhaustive() {
    let n = std::thread::available_parallelism().map_or(4, |n| n.get()) as u64;
    let only: Option<String> = std::env::var("TRANS_OP").ok();
    for name in OPS32 {
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        let modes = modes_for(name);
        let fails = std::sync::atomic::AtomicU64::new(0);
        std::thread::scope(|s| {
            for t in 0..n {
                let modes = &modes;
                let fails = &fails;
                s.spawn(move || {
                    let op = ops::find(name).unwrap();
                    let mut x = t;
                    while x < 1 << 32 {
                        // MODE only matters for NaN and denormal sources (and sin's
                        // denormal results): all modes there, one elsewhere.
                        let special = (x >> 23 & 0xff) == 0
                            || (x >> 23 & 0xff) == 0xff
                            || (x & 0x7fffffff) < 0x3a000000;
                        let ms: &[u32] = if special { modes } else { &modes[..1] };
                        if let Some(e) = check_input(&op, x as u128, ms)
                            && fails.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 10
                        {
                            eprintln!("{e}");
                        }
                        x += n;
                    }
                });
            }
        });
        assert_eq!(fails.into_inner(), 0, "{name}");
        eprintln!("{name}: all 2^32 inputs agree");
    }
}

// ---------------------------------------------------------------------------
// Axioms.

fn uf_names() -> Vec<&'static str> {
    use uf::name::*;
    vec![
        RCP_F32, RSQ_F32, SQRT_F32, EXP_F32, LOG_F32, SIN_F32, COS_F32, RCP_F16, RSQ_F16, SQRT_F16,
        EXP_F16, LOG_F16, SIN_F16, COS_F16,
    ]
}

/// Arguments the semantics passes to `name`.
fn in_domain(name: &str, x: u128) -> bool {
    let f = trans::fmt_of(name).unwrap();
    let (mag, neg) = (x & !f.sign_bit() & bv::mask(f.w()), x & f.sign_bit() != 0);
    let finite = mag < f.inf();
    match name.split('_').next().unwrap() {
        "rcp" if f == F32 => x >> 23 == 127,
        "rcp" | "rsq" | "sqrt" | "log2" => finite && !neg && mag != 0,
        _ => finite,
    }
}

fn axiom_inputs(name: &str, rng: &mut Rng) -> Vec<u128> {
    let f = trans::fmt_of(name).unwrap();
    if f == F16 {
        return (0..1 << 16).collect();
    }
    if name == uf::name::RCP_F32 {
        return (0..1 << 23).map(|m| 0x3f80_0000 | m).collect();
    }
    let mut v = f32_edges();
    v.extend((0..300_000).map(|_| rng.next() as u32 as u128));
    v
}

#[test]
fn axioms_hold_for_correct_rounding_and_fail_two_units_away() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for name in uf_names() {
        let f = trans::fmt_of(name).unwrap();
        let algebraic = ["rcp", "rsq", "sqrt"].contains(&name.split('_').next().unwrap());
        for x in axiom_inputs(name, &mut rng) {
            if !in_domain(name, x) {
                continue;
            }
            let r = uf::reference(name, &[C::new(f.w(), x)], f.w()).v;
            assert!(
                axioms_hold(name, x, r),
                "{name}({x:#x}) = {r:#x}: axiom fails on the correctly rounded value"
            );
            if algebraic {
                for far in [r.wrapping_sub(2), r + 2] {
                    if far & f.sign_bit() == 0 && far <= f.inf() {
                        assert!(
                            !axioms_hold(name, x, far),
                            "{name}({x:#x}): axiom accepts {far:#x}, two units from {r:#x}"
                        );
                    }
                }
            }
        }
    }
}

/// The axioms read the same symbolically and concretely.
#[test]
fn axioms_symbolic_equals_concrete() {
    let mut rng = Rng(0x0000_ddb1_a5e5);
    for name in uf_names() {
        bv::reset_terms();
        let f = trans::fmt_of(name).unwrap();
        let (xs, rs) = (S::var("x", f.w()), S::var("r", f.w()));
        let sym = trans::axioms(name, &xs, &rs);
        for _ in 0..3000 {
            let x = rng.next() as u128 & bv::mask(f.w());
            let x = if rng.next().is_multiple_of(2) && name == uf::name::RCP_F32 {
                0x3f80_0000 | (x & 0x7f_ffff)
            } else {
                x
            };
            let r0 = uf::reference(name, &[C::new(f.w(), x)], f.w()).v;
            let r = if rng.next().is_multiple_of(2) {
                r0.wrapping_add(rng.next() as u128 % 5).wrapping_sub(2) & bv::mask(f.w())
            } else {
                rng.next() as u128 & bv::mask(f.w())
            };
            let conc = trans::axioms(name, &C::new(f.w(), x), &C::new(f.w(), r));
            let env: HashMap<String, C> = [
                ("x".to_string(), C::new(f.w(), x)),
                ("r".to_string(), C::new(f.w(), r)),
            ]
            .into();
            for ((_, s), (_, c)) in sym.iter().zip(&conc) {
                assert_eq!(
                    rdna2_sem::smt::eval(s, &env),
                    *c,
                    "{name} x {x:#x} r {r:#x}"
                );
            }
        }
    }
}

/// Symbolic and concrete readings agree on every trans op under MODE values with
/// FP16_OVFL, the IEEE bit and every denormal setting (readings.rs keeps MODE[9:0]).
#[test]
fn readings_agree_with_fp16_ovfl() {
    let mut rng = Rng(0xfeed_beef_1234);
    for op in trans::ops() {
        bv::reset_terms();
        let w = op.src[0].width();
        let sym = (op.s)(&LaneIn {
            mode: S::var("mode", 32),
            src: vec![S::var("s0", w)],
        })
        .d
        .unwrap();
        for i in 0..4000u64 {
            let m = (rng.next() as u32 & (0x3ff | OVFL)) | 0xc0;
            let x = if i < 64 {
                [0u128, 1, 0x8000_0001, 0x7f80_0001, 0x7c01, 0x8001][i as usize % 6]
            } else {
                rng.next() as u128
            } & bv::mask(w);
            let conc = run(&op, m, x);
            let env: HashMap<String, C> = [
                ("mode".to_string(), C::u32(m)),
                ("s0".to_string(), C::new(w, x)),
            ]
            .into();
            assert_eq!(
                rdna2_sem::smt::eval(&sym, &env).v,
                conc,
                "{} mode {m:#x} x {x:#x}",
                op.name
            );
        }
    }
}

#[test]
fn axioms_text_instantiates_every_application() {
    bv::reset_terms();
    let mode = S::var("mode", 32);
    let mut roots = Vec::new();
    for op in trans::ops() {
        let w = op.src[0].width();
        roots.push(
            (op.s)(&LaneIn {
                mode: mode.clone(),
                src: vec![S::var("s0", w)],
            })
            .d
            .unwrap(),
        );
    }
    let refs: Vec<&S> = roots.iter().collect();
    let text = trans::axioms_text(&refs);
    // 14 functions (v_rcp_iflag_f32 shares rcp_f32's application), one axiom each.
    assert_eq!(text.matches("(assert").count(), 14, "{text}");
    let all = trans::axioms_forall_text();
    assert_eq!(all.matches("(assert (forall").count(), 14);
}

// ---------------------------------------------------------------------------
// Proofs through the external solver (skipped without one), using the axioms.

fn solver_ok() -> bool {
    let s = std::env::var("RDNA2_SEM_SOLVER").unwrap_or_else(|_| "bitwuzla".into());
    let p = s.split_whitespace().next().unwrap().to_string();
    std::process::Command::new(p)
        .arg("--version")
        .output()
        .is_ok()
}

/// The axioms of every transcendental application inside `t`, as assumptions.
fn axiom_terms(t: &S) -> Vec<S> {
    use rdna2_sem::bv::Node;
    let mut out = Vec::new();
    let mut stack = vec![t.clone()];
    let mut seen = std::collections::HashSet::new();
    while let Some(t) = stack.pop() {
        if !seen.insert(t.clone()) {
            continue;
        }
        match t.node() {
            Node::Var(_) | Node::Lit(_) => {}
            Node::Bin(_, a, b) | Node::Cmp(_, a, b) | Node::Concat(a, b) => {
                stack.extend([a.clone(), b.clone()])
            }
            Node::Not(a) | Node::Extract(_, _, a) => stack.push(a.clone()),
            Node::Ite(c, a, b) => stack.extend([c.clone(), a.clone(), b.clone()]),
            Node::Uf(n, args) => {
                stack.extend(args.iter().cloned());
                out.extend(trans::axioms(n, &args[0], &t).into_iter().map(|(_, a)| a));
            }
        }
    }
    out
}

fn lane_s(name: &str, mode: &S, x: &S) -> S {
    (ops::find(name).unwrap().s)(&LaneIn {
        mode: mode.clone(),
        src: vec![x.clone()],
    })
    .d
    .unwrap()
}

#[test]
fn prove_with_axioms() {
    use rdna2_sem::bv::Bv;
    use rdna2_sem::fp;
    use rdna2_sem::prove::{Verdict, equiv};
    if !solver_ok() {
        eprintln!("no solver: skipped");
        return;
    }
    bv::reset_terms();
    let mode = S::var("mode", 32);
    let x = S::var("x", 32);
    // v_sqrt_f32 of a non-negative number is never a NaN.
    let r = lane_s("v_sqrt_f32", &mode, &x);
    let mut assume = axiom_terms(&r);
    assume.push(fp::sign(F32, &x).not());
    assume.push(fp::is_nan(F32, &x).not());
    assert_eq!(
        equiv(&fp::is_nan(F32, &r), &S::f(), &assume),
        Verdict::Proven,
        "sqrt not NaN"
    );
    // ... and without the axioms the solver cannot know it.
    let bare = vec![fp::sign(F32, &x).not(), fp::is_nan(F32, &x).not()];
    assert!(matches!(
        equiv(&fp::is_nan(F32, &r), &S::f(), &bare),
        Verdict::Differs(_)
    ));
    // |v_sin_f32(x)| <= 1 for every finite x and MODE.
    let s = lane_s("v_sin_f32", &mode, &x);
    let mut assume = axiom_terms(&s);
    assume.push(fp::abs(F32, &x).ult(&S::lit(32, F32.inf())));
    let c = rdna2_sem::fp::Ctl::<S>::ieee();
    let (lt, eq, _) = fp::compare(F32, &fp::abs(F32, &s), &S::lit(32, 0x3f80_0000), &c);
    assert_eq!(
        equiv(&lt.bor(&eq), &S::t(), &assume),
        Verdict::Proven,
        "|sin| <= 1"
    );
    // v_exp_f32 of an integer k in [0, 100] is exactly 2^k.
    let k = S::var("k", 32);
    let xk = fp::from_int(F32, &k, false, &c);
    let e = lane_s("v_exp_f32", &mode, &xk);
    let mut assume = axiom_terms(&e);
    assume.push(k.ule(&S::lit(32, 100)));
    let want = k.addi(127).shli(23);
    assert_eq!(equiv(&e, &want, &assume), Verdict::Proven, "exp2(k) = 2^k");
    // v_rcp_f32(2x) = v_rcp_f32(x) / 2 while both are normal: the measured
    // exponent structure (with the axiom keeping the mantissa function in (1/2, 1]).
    let r1 = lane_s("v_rcp_f32", &mode, &x);
    let x2 = x.addi(1 << 23);
    let r2 = lane_s("v_rcp_f32", &mode, &x2);
    let mut assume = axiom_terms(&r1);
    assume.extend([
        fp::sign(F32, &x).not(),
        x.uge(&S::lit(32, 0x0080_0000)),
        x.ult(&S::lit(32, 0x7e00_0000)),
    ]);
    assert_eq!(
        equiv(&r2, &r1.subi(1 << 23), &assume),
        Verdict::Proven,
        "rcp(2x) = rcp(x)/2"
    );
}

/// The axioms hold for the correctly rounded stand-in on every in-domain f32
/// argument (`TRANS_UF` picks one function). Run on a big box.
#[test]
#[ignore]
fn f32_axioms_exhaustive() {
    let n = std::thread::available_parallelism().map_or(4, |n| n.get()) as u64;
    let only: Option<String> = std::env::var("TRANS_UF").ok();
    for name in uf_names()
        .into_iter()
        .filter(|n| trans::fmt_of(n) == Some(F32))
    {
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        let fails = std::sync::atomic::AtomicU64::new(0);
        std::thread::scope(|s| {
            for t in 0..n {
                let fails = &fails;
                s.spawn(move || {
                    let mut x = t;
                    while x < 1 << 32 {
                        if in_domain(name, x as u128) {
                            let r = uf::reference(name, &[C::new(32, x as u128)], 32).v;
                            if !axioms_hold(name, x as u128, r)
                                && fails.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 10
                            {
                                eprintln!("{name}({x:#x}) = {r:#x} breaks the axiom");
                            }
                        }
                        x += n;
                    }
                });
            }
        });
        assert_eq!(fails.into_inner(), 0, "{name}");
        eprintln!("{name}: axioms hold on every in-domain argument");
    }
}
