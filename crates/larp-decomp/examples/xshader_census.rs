//! xshader_census <created-shaders.bin> <created-pipelines.bin> <out-dir> [threads]
//!
//! Runs T7's DIR passes over every program a user's larp cache holds (generic; counts
//! only, no code, data or hashes written):
//! - `specialize` with two illustrative keys, every user-data SGPR the program reads = 0
//!   and = 0xffffffff (system SGPRs such as group ids left unknown; constant views left
//!   unknown until descriptor provenance exists). Real keys come from HOME-2987's capture.
//! - `cut_outputs` on every vertex and mesh program, with the union of the parameter
//!   inputs read by every pixel stage paired with it in `created-pipelines.bin` (a
//!   pipeline with no pixel stage reads none).
//!
//! `dir` is the program's DIR after dead-code removal alone, the baseline every reduction
//! is measured against; `fold_after` is `specialize` with the empty key (folding of
//! constant-only expressions plus DCE). Writes `rows.csv` and prints per-stage totals.
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_decomp::ir::{ExpTarget, Op, SysVal};
use larp_decomp::lift::{LiftInput, lift};
use larp_decomp::xshader::{ConstRef, Key, NoViews, cut_outputs, specialize};
use larp_shader::io::{self, Interp};
use larp_shader::ir::Reg;
use larp_shader::native::StageIo;
use larp_shader::{Container, FourCC, HwStage};

const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];

fn signature(data: &[u8]) -> Vec<(String, u32, u32)> {
    let u = |o: usize| data.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().expect("4")));
    let (Some(n), Some(off)) = (u(0), u(4)) else { return Vec::new() };
    let mut out = Vec::new();
    for i in 0..n as usize {
        let e = off as usize + 32 * i;
        let (Some(name_at), Some(index), Some(reg)) = (u(e + 4), u(e + 8), u(e + 20)) else { break };
        let at = (name_at as usize).min(data.len());
        let end = data[at..].iter().position(|&b| b == 0).map_or(data.len(), |p| at + p);
        out.push((String::from_utf8_lossy(&data[at..end]).to_ascii_uppercase(), index, reg));
    }
    out
}

type Sem = (String, u32);

#[derive(Default, Clone)]
struct Row {
    stage: &'static str,
    result: String,
    dir: usize,
    fold_after: usize,
    zero_after: usize,
    zero_pruned: usize,
    zero_folds: usize,
    ones_after: usize,
    ones_pruned: usize,
    user_sgprs: usize,
    cut_after: Option<usize>,
    cut_channels: usize,
    cut_exports: usize,
    kept_inv: usize,
}

struct Lifted {
    native: larp_shader::NativeProgram,
    function: larp_decomp::Function,
    reads: HashMap<Sem, u8>,
    params: HashMap<u8, (Sem, bool)>,
    system: HashSet<u8>,
}

fn build(c: &[u8], lift_it: bool) -> Result<Lifted, String> {
    let cont = Container::parse(c).map_err(|e| e.to_string())?;
    let (native, p) = larp_shader::emit::decomp_input(c).map_err(|e| format!("input: {e}"))?;
    let io = io::raise(&p, &native).ok();
    let function = if lift_it {
        let st = larp_shader::structure::structure(&p).map_err(|e| format!("structure: {e}"))?;
        lift(&LiftInput { program: &p, structured: &st, native: Some(&native), io: None, resources: None }).map_err(|e| e.to_string())?.function
    } else {
        larp_decomp::Function::new(p.wave64)
    };
    let sig = |f| cont.part(f).map(|x| signature(x.data)).unwrap_or_default();
    let (isg, osg, psg) = (sig(FourCC::ISG1), sig(FourCC::OSG1), sig(FourCC::PSG1));
    let mut reads: HashMap<Sem, u8> = HashMap::new();
    let mut system = HashSet::new();
    if let Some(io) = &io {
        for (_, it) in &io.interps {
            let a = match it {
                Interp::Interpolated { attribute, .. } | Interp::Vertex { attribute, .. } | Interp::Weighted { attribute } => attribute,
            };
            if let Some((n, i, _)) = isg.iter().find(|s| s.2 == u32::from(a.row)) {
                *reads.entry((n.clone(), *i)).or_default() |= if a.high { 0xf } else { 1 << (a.channel & 3) };
            }
        }
        let sys: HashSet<_> = io
            .inputs
            .iter()
            .filter(|(_, i)| matches!(i, io::Input::GroupId(_) | io::Input::GroupInfo | io::Input::MergedWaveInfo | io::Input::MeshGroup))
            .map(|(v, _)| *v)
            .collect();
        for (r, v) in &p.inputs {
            if let Reg::S(n) = r
                && sys.contains(v)
            {
                system.insert(*n);
            }
        }
    }
    let outputs = match &native.io {
        StageIo::Vs { outputs, .. } => outputs.clone(),
        StageIo::Ms(m) => m.outputs.clone(),
        _ => Vec::new(),
    };
    let mut params = HashMap::new();
    for o in outputs {
        let prim = o.param & 0x80 != 0;
        let sg = if prim { &psg } else { &osg };
        if let Some((n, i, _)) = sg.iter().find(|s| s.2 == u32::from(o.row)) {
            params.insert(o.param, ((n.clone(), *i), o.fp16));
        }
    }
    Ok(Lifted { native, function, reads, params, system })
}

fn analyse(c: &[u8], union: Option<&HashMap<Sem, u8>>) -> Row {
    let mut row = Row::default();
    let l = match build(c, true) {
        Ok(l) => l,
        Err(e) => {
            row.result = e.replace([',', '\n'], ";");
            return row;
        }
    };
    row.stage = match l.native.stage {
        HwStage::Vs => "vs",
        HwStage::Ps => "ps",
        HwStage::Cs => "cs",
        HwStage::Ms => "ms",
        _ => "other",
    };
    row.result = "ok".into();
    let f = &l.function;
    row.dir = cut_outputs(f, &|_, _| true).insts_after;
    row.fold_after = specialize(f, &Key::default(), &NoViews).insts_after;
    let sgprs: Vec<u8> = f
        .insts()
        .iter()
        .filter_map(|i| match i.op {
            Op::SysVal(SysVal::Input { reg: Reg::S(n) }) if !l.system.contains(&n) && n < 106 => Some(n),
            _ => None,
        })
        .collect();
    row.user_sgprs = sgprs.len();
    let run = |val: u32| {
        let key = Key(sgprs.iter().map(|&n| (ConstRef::UserData { sgpr: n }, val)).collect());
        let s = specialize(f, &key, &NoViews);
        (s.insts_after, s.pruned.len(), s.folds.len(), s.kept_for_invariance)
    };
    let (za, zp, zf, zk) = run(0);
    let (oa, op, _, ok) = run(u32::MAX);
    (row.zero_after, row.zero_pruned, row.zero_folds, row.ones_after, row.ones_pruned) = (za, zp, zf, oa, op);
    row.kept_inv = zk + ok;
    if let Some(union) = union {
        let read = |t: ExpTarget, ch: u8| -> bool {
            if !(32..64).contains(&t.0) {
                return true;
            }
            let p = t.0 - 32;
            let Some((sem, fp16)) = l.params.get(&p).or_else(|| l.params.get(&(p | 0x80))) else { return true };
            let bits = union.get(sem).copied().unwrap_or(0);
            if *fp16 { bits != 0 } else { bits & (1 << ch) != 0 }
        };
        let c = cut_outputs(f, &read);
        row.cut_after = Some(c.insts_after);
        row.cut_channels = c.channels_dropped;
        row.cut_exports = c.exports_dropped;
    }
    row
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("read");
    assert!(bytes.starts_with(b"VICPSHD1"));
    let mut o = 8;
    let mut cs: Vec<&[u8]> = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().expect("4")) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    let out = std::path::PathBuf::from(&a[3]);
    std::fs::create_dir_all(&out).expect("out");
    let threads: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(1);
    larp_shader::emit::set_host_max_wave(32);
    let by_hash: HashMap<u64, usize> =
        cs.iter().enumerate().map(|(i, c)| (u64::from_str_radix(&blake3::hash(c).to_hex()[..16], 16).expect("hex"), i)).collect();
    // Pairings: first stage -> pixel stages (None: a pipeline without one).
    let pl = std::fs::read(&a[2]).unwrap_or_default();
    let mut pix_of: HashMap<usize, HashSet<Option<usize>>> = HashMap::new();
    if pl.starts_with(b"VICPSOS1") {
        let mut o = 8;
        while o + 4 <= pl.len() {
            let n = u32::from_le_bytes(pl[o..o + 4].try_into().expect("4")) as usize;
            o += 4;
            if o + n > pl.len() {
                break;
            }
            let body = &pl[o..o + n];
            o += n;
            let mut sh = Vec::new();
            for k in 0..body[0] as usize {
                let at = 1 + 9 * k;
                let Some(st) = body.get(at).and_then(|s| STAGES.get(*s as usize)) else { break };
                let h = u64::from_le_bytes(body[at + 1..at + 9].try_into().expect("8"));
                sh.push((*st, by_hash.get(&h).copied()));
            }
            let first = sh.iter().find(|(s, _)| *s == "vertex" || *s == "mesh").and_then(|x| x.1);
            let ps = sh.iter().find(|(s, _)| *s == "pixel");
            if let Some(f) = first {
                match ps {
                    Some((_, Some(p))) => {
                        pix_of.entry(f).or_default().insert(Some(*p));
                    }
                    Some((_, None)) => {}
                    None => {
                        pix_of.entry(f).or_default().insert(None);
                    }
                }
            }
        }
    }
    // Pixel reads, unioned per first stage; cached in the out dir for resumed runs.
    let cache = out.join("unions.txt");
    let unions: HashMap<usize, HashMap<Sem, u8>> = if let Ok(t) = std::fs::read_to_string(&cache) {
        t.lines()
            .filter_map(|l| {
                let (f, rest) = l.split_once('|')?;
                let mut u = HashMap::new();
                for e in rest.split(';').filter(|e| !e.is_empty()) {
                    let mut x = e.split(',');
                    let (n, i, b) = (x.next()?, x.next()?.parse().ok()?, x.next()?.parse().ok()?);
                    u.insert((n.to_string(), i), b);
                }
                Some((f.parse().ok()?, u))
            })
            .collect()
    } else {
        let u: HashMap<usize, HashMap<Sem, u8>> = {
            // Pixel reads.
            let ps_needed: Vec<usize> = pix_of.values().flatten().flatten().copied().collect::<HashSet<_>>().into_iter().collect();
            let ps_reads: Mutex<HashMap<usize, HashMap<Sem, u8>>> = Mutex::new(HashMap::new());
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads {
                    std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(s, || {
                        loop {
                            let k = next.fetch_add(1, Ordering::Relaxed);
                            let Some(&i) = ps_needed.get(k) else { break };
                            if let Ok(Ok(l)) = std::panic::catch_unwind(|| build(cs[i], false)) {
                                ps_reads.lock().expect("m").insert(i, l.reads);
                            }
                        }
                    }).expect("thread");
                }
            });
            let ps_reads = ps_reads.into_inner().expect("m");
            pix_of
                .iter()
                .filter_map(|(f, pss)| {
                    let mut u: HashMap<Sem, u8> = HashMap::new();
                    for p in pss.iter().flatten() {
                        for (k, b) in ps_reads.get(p)? {
                            *u.entry(k.clone()).or_default() |= b;
                        }
                    }
                    Some((*f, u))
                })
                .collect()
        };
        let mut f = std::fs::File::create(&cache).expect("cache");
        for (k, m) in &u {
            let e: Vec<String> = m.iter().map(|((n, i), b)| format!("{n},{i},{b}")).collect();
            writeln!(f, "{k}|{}", e.join(";")).expect("w");
        }
        u
    };
    // Rows are appended as they finish, with a started log, so a run that dies (a stack
    // overflow in the lift cannot be caught) is resumed: done rows are kept, and the
    // programs that were started but not done are recorded as crashed and skipped.
    let rows_path = out.join("rows.csv");
    let started_path = out.join("started.log");
    let mut done: HashSet<usize> = HashSet::new();
    let mut lines: Vec<String> = Vec::new();
    if let Ok(t) = std::fs::read_to_string(&rows_path) {
        for l in t.lines().skip(1) {
            if let Some(i) = l.split(',').next().and_then(|x| x.parse().ok()) {
                done.insert(i);
                lines.push(l.to_string());
            }
        }
    }
    let mut crashed: Vec<usize> = Vec::new();
    if let Ok(t) = std::fs::read_to_string(&started_path) {
        for i in t.lines().filter_map(|l| l.parse::<usize>().ok()) {
            if !done.contains(&i) {
                crashed.push(i);
            }
        }
    }
    {
        let mut f = std::fs::File::create(&rows_path).expect("csv");
        writeln!(f, "i,stage,result,dir,fold_after,user_sgprs,zero_after,zero_pruned,zero_folds,ones_after,ones_pruned,cut_after,cut_channels,cut_exports,kept_for_invariance").expect("w");
        for l in &lines {
            writeln!(f, "{l}").expect("w");
        }
        for i in &crashed {
            writeln!(f, "{i},,lift crashed (stack overflow),0,0,0,0,0,0,0,0,,0,0,0").expect("w");
            done.insert(*i);
        }
    }
    let mut order: Vec<usize> = (0..cs.len()).collect();
    order.sort_by_key(|&i| (i % 8, i));
    // XS_SLICES=n: only the first n eighths (n=1: every 8th program, the crew's slice).
    if let Some(n) = std::env::var("XS_SLICES").ok().and_then(|v| v.parse::<usize>().ok()) {
        order.retain(|&i| i % 8 < n);
    }
    let rows_f = Mutex::new(std::fs::OpenOptions::new().append(true).open(&rows_path).expect("csv"));
    let started_f = Mutex::new(std::fs::File::create(&started_path).expect("log"));
    let next = AtomicUsize::new(0);
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(s, || {
                loop {
                    // Every 8th program first, then the next residue: a run cut short is
                    // still a set of whole strided slices.
                    let Some(&i) = order.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                    let c = cs[i];
                    if done.contains(&i) {
                        continue;
                    }
                    {
                        let mut g = started_f.lock().expect("log");
                        writeln!(g, "{i}").expect("w");
                        g.flush().expect("flush");
                    }
                    let r = std::panic::catch_unwind(|| analyse(c, unions.get(&i))).unwrap_or_else(|_| Row { result: "panic".into(), ..Row::default() });
                    let mut g = rows_f.lock().expect("rows");
                    writeln!(
                        g,
                        "{i},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                        r.stage, r.result, r.dir, r.fold_after, r.user_sgprs, r.zero_after, r.zero_pruned, r.zero_folds, r.ones_after, r.ones_pruned,
                        r.cut_after.map_or(String::new(), |x| x.to_string()), r.cut_channels, r.cut_exports, r.kept_inv
                    )
                    .expect("w");
                    g.flush().expect("flush");
                }
            }).expect("thread");
        }
    });
    // Totals from the file (this run and earlier ones).
    let text = std::fs::read_to_string(&rows_path).expect("csv");
    let mut rows: Vec<(usize, Row)> = Vec::new();
    for l in text.lines().skip(1) {
        let v: Vec<&str> = l.split(',').collect();
        let n = |k: usize| v.get(k).and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
        let stage: &'static str = match v.get(1).copied().unwrap_or("") {
            "vs" => "vs",
            "ps" => "ps",
            "cs" => "cs",
            "ms" => "ms",
            "other" => "other",
            _ => "",
        };
        rows.push((n(0), Row {
            stage,
            result: v.get(2).unwrap_or(&"").to_string(),
            dir: n(3),
            fold_after: n(4),
            user_sgprs: n(5),
            zero_after: n(6),
            zero_pruned: n(7),
            zero_folds: n(8),
            ones_after: n(9),
            ones_pruned: n(10),
            cut_after: v.get(11).and_then(|x| x.parse().ok()),
            cut_channels: n(12),
            cut_exports: n(13),
            kept_inv: n(14),
        }));
    }
    let mut per: HashMap<&str, [usize; 11]> = HashMap::new();
    for (_, r) in &rows {
        let e = per.entry(if r.result == "ok" { r.stage } else { "failed" }).or_default();
        e[0] += 1;
        if r.result != "ok" {
            continue;
        }
        e[1] += r.dir;
        e[2] += r.zero_after;
        e[3] += r.ones_after;
        e[4] += r.zero_pruned;
        e[5] += r.ones_pruned;
        if let Some(c) = r.cut_after {
            e[6] += r.dir;
            e[7] += c;
            e[8] += 1;
            e[9] += r.cut_channels;
        }
        e[10] += r.fold_after;
    }
    let pct = |a: usize, b: usize| if b == 0 { 0.0 } else { 100.0 * (b as f64 - a as f64) / b as f64 };
    let mut keys: Vec<_> = per.keys().copied().collect();
    keys.sort();
    for k in keys {
        let e = per[k];
        println!(
            "{k}: {} programs, {} DIR insts after DCE; folding constants alone: -{:.1}%; specialise all-user-data=0: -{:.1}% ({} ifs resolved), =0xffffffff: -{:.1}% ({} ifs); interface cut on {} first stages: -{:.1}% of their DIR insts, {} channels",
            e[0], e[1], pct(e[10], e[1]), pct(e[2], e[1]), e[4], pct(e[3], e[1]), e[5], e[8], pct(e[7], e[6]), e[9]
        );
    }
    eprintln!("{:.1} s", t0.elapsed().as_secs_f64());
}
