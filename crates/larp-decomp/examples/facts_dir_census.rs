//! facts_dir_census <created-shaders.bin> <out.csv> [threads] [every]
//! T2 on the lifted program: lift (T1) every `every`-th container, run facts + idioms on
//! DIR (dir_dag) and rewrite it (idiom::rewrite_function), and write per shader the
//! occurrences of each op the rules target and how many were rewritten by which rule.
//! Reads the corpus only; writes counts only.
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_decomp::idiom;
use larp_decomp::ir::Op;
use larp_decomp::lift::{LiftInput, lift};

const COLS: &[&str] = &[
    "dir_insts", "machine_ops", "invariant", "cert_ok", "lm_occ", "mad_occ", "mm_occ", "med3_occ", "mul24_occ", "lm_native",
    "lm_sink", "lmad_native", "lm_drop", "mm_nofix", "mm_sink", "med3_nonan", "mul24_native", "facts_ms_cpu", "us_build", "us_solve", "us_find", "nodes", "lm_nonneg", "lm_dropsink", "spec_axiom",
];

#[repr(C)]
struct Timespec {
    s: i64,
    ns: i64,
}
unsafe extern "C" {
    fn clock_gettime(clk: i32, ts: *mut Timespec) -> i32;
}
/// This thread's CPU time in µs (the box is shared: wall time would count other jobs).
fn cpu_us() -> u64 {
    let mut t = Timespec { s: 0, ns: 0 };
    unsafe { clock_gettime(3, &mut t) };
    t.s as u64 * 1_000_000 + t.ns as u64 / 1000
}

fn row(c: &[u8]) -> Result<(String, Vec<u64>), String> {
    let (native, p) = larp_shader::emit::decomp_input(c).map_err(|e| e.to_string())?;
    let st = larp_shader::structure::structure(&p).map_err(|e| e.to_string())?;
    let l = lift(&LiftInput { program: &p, structured: &st, native: Some(&native), io: None, resources: None })
        .map_err(|e| e.to_string())?;
    let mut f = l.function;
    let insts = f.insts();
    let occ = |m: &dyn Fn(&Op) -> bool| insts.iter().filter(|i| m(&i.op)).count() as u64;
    let lm = occ(&|o| matches!(o, Op::MulLegacy));
    let mad = occ(&|o| matches!(o, Op::MadLegacy { .. }));
    let mm = occ(&|o| matches!(o, Op::FMax { .. } | Op::FMin { .. }));
    let med3 = occ(&|o| matches!(o, Op::FMed3 { .. }));
    let m24 = occ(&|o| matches!(o, Op::IMul24 { hi: false, signed: false }));
    let n = insts.len() as u64;
    let machine = f.machine_ops() as u64;
    let t = cpu_us();
    let dd = larp_decomp::dir_dag::build(&f);
    let us_build = cpu_us() - t;
    let t = cpu_us();
    let tab = larp_decomp::facts::solve(&dd.dag);
    let us_solve = cpu_us() - t;
    let t = cpu_us();
    let _ = idiom::find(&dd.dag, &tab);
    let us_find = cpu_us() - t;
    let nodes = dd.dag.nodes.len() as u64;
    let t = cpu_us();
    let rw = idiom::rewrite_function(&mut f);
    let ms = (cpu_us() - t) / 1000;
    let cert = u64::from(larp_decomp::facts::check(&rw.dag, &rw.facts).is_ok());
    let c = |r: idiom::RuleId| rw.log.iter().filter(|x| x.0 == r).count() as u64;
    let v = vec![
        n,
        machine,
        f.invariant.len() as u64,
        cert,
        lm,
        mad,
        mm,
        med3,
        m24,
        c(idiom::LM_NATIVE),
        c(idiom::LM_SIGN_SINK),
        c(idiom::LMAD_NATIVE),
        c(idiom::LM_DROP_A) + c(idiom::LM_DROP_B),
        c(idiom::MM_NOFIX),
        c(idiom::MM_SIGN_SINK),
        c(idiom::MED3_NONAN),
        c(idiom::MUL24_NATIVE),
        ms,
        us_build,
        us_solve,
        us_find,
        nodes,
        c(idiom::LM_NONNEG) + c(idiom::LMAD_NONNEG),
        c(idiom::LM_DROP_SINK_A) + c(idiom::LM_DROP_SINK_B),
        rw.spec_axiom.iter().filter(|&&x| x).count() as u64,
    ];
    Ok((format!("{:?}", native.stage), v))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let mut o = 8;
    let mut cs = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    larp_shader::emit::set_host_max_wave(32);
    let threads: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(1);
    let every: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(8);
    let idx: Vec<usize> = (0..cs.len()).filter(|i| i % every == 0).collect();
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&i) = idx.get(k) else { break };
                let line = match std::panic::catch_unwind(|| row(cs[i])) {
                    Ok(Ok((st, v))) => format!("{i},{st},{},", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")),
                    Ok(Err(e)) => format!("{i},,{}{}", ",".repeat(COLS.len()), e.replace([',', '\n'], ";")),
                    Err(_) => format!("{i},,{}panic", ",".repeat(COLS.len())),
                };
                rows.lock().unwrap().push((i, line));
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort();
    let mut f = std::fs::File::create(&a[2]).unwrap();
    writeln!(f, "i,stage,{},error", COLS.join(",")).unwrap();
    for (_, r) in rows {
        writeln!(f, "{r}").unwrap();
    }
    eprintln!("{} containers in {:.1} s", idx.len(), t0.elapsed().as_secs_f64());
}
