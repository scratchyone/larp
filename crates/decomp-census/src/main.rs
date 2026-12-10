//! decomp-census <created-shaders.bin> <out-dir> [dxil-dir]
//!
//! Re-translates the console containers of a larp `created-shaders.bin` with a host's
//! settings and writes, into `out-dir`:
//! - `shaders.csv`: per container: stage, console instructions (larp's `ir::Program`
//!   after unspill), DXIL instructions (with `attrib`), DXIL bytes, translation ms,
//!   compile-cost proxy ins^1.12, error.
//! - with the `attrib` feature: `attribution.csv` (stage, console op, role, DXIL kind,
//!   DXIL instructions) and `console_ops.csv` (stage, console op, occurrences).
//!
//! Environment: CENSUS_STRIDE / CENSUS_OFFSET (take containers i % stride == offset;
//! default 1/0), CENSUS_THREADS (default all cores), CENSUS_TITLE (view title limit,
//! default 606782, windy's), CENSUS_VIEW (heap null slot, default 999999),
//! CENSUS_WAVE (host max wave, default 32), CENSUS_RTZ / CENSUS_NATIVE16 / CENSUS_NVIDIA
//! (default 1: a 5070 Ti host, as larp-gpu's host.rs sets them), CENSUS_ONLY (indices).
//! LARP_HOST_FLOAT / LARP_IEEE_MUL are read by larp-shader itself (default off).
//! Reads only the file it is given; writes only counts.
use std::collections::HashMap;
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::{FourCC, HwStage};

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

struct Row {
    i: usize,
    stage: String,
    container: usize,
    code_bytes: usize,
    machine: usize,
    console: usize,
    dxil_ins: u64,
    dxil_bytes: usize,
    ms: f64,
    error: String,
    attr: Vec<(String, &'static str, String, u32)>,
    lifted: String,
    slice: [u64; 256],
    ops: HashMap<&'static str, u32>,
}

fn console(c: &[u8]) -> Result<(String, usize, usize, usize, HashMap<&'static str, u32>), String> {
    let c = larp_shader::Container::parse(c).map_err(|e| e.to_string())?;
    let part = c.part(FourCC::DXIL).ok_or("no DXIL part")?;
    let native = larp_shader::native_programs(part.data)
        .map_err(|e| e.to_string())?
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
        .ok_or("no vs/ps/cs/ms program")?;
    let stage = format!("{:?}", native.stage);
    let code = native.patched_code();
    let machine = larp_shader::gfx10::decode(&code).map_err(|e| e.to_string())?.len();
    let p = larp_shader::spill::build(&native).map_err(|e| e.to_string())?;
    let mut ops = HashMap::new();
    let mut n = 0;
    for b in &p.blocks {
        for inst in &b.insts {
            *ops.entry(inst.name()).or_insert(0) += 1;
            n += 1;
        }
    }
    Ok((stage, code.len(), machine, n, ops))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: decomp-census <created-shaders.bin> <out-dir> [dxil-dir]");
        std::process::exit(2);
    }
    let bytes: &'static [u8] = Box::leak(std::fs::read(&a[1]).expect("read corpus").into_boxed_slice());
    assert!(bytes.starts_with(b"VICPSHD1"), "not a created-shaders.bin");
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
    let (stride, offset): (usize, usize) = (env("CENSUS_STRIDE", 1), env("CENSUS_OFFSET", 0));
    let only: Option<Vec<usize>> =
        std::env::var("CENSUS_ONLY").ok().map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect());
    let pick: &'static [usize] = Box::leak(
        (0..cs.len())
            .filter(|&i| i % stride == offset && only.as_ref().is_none_or(|o| o.contains(&i)))
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    let cs: &'static [&'static [u8]] = Box::leak(cs.into_boxed_slice());
    let timeout = std::time::Duration::from_secs(env("CENSUS_TIMEOUT", 180u64));
    let threads = env("CENSUS_THREADS", std::thread::available_parallelism().map_or(1, |n| n.get()));
    let (wave, view, title) = (env("CENSUS_WAVE", 32u32), env("CENSUS_VIEW", 999_999u32), env("CENSUS_TITLE", 606_782u32));
    let (rtz, native16, nvidia) = (env("CENSUS_RTZ", 1u8) != 0, env("CENSUS_NATIVE16", 1u8) != 0, env("CENSUS_NVIDIA", 1u8) != 0);
    let out = std::path::PathBuf::from(&a[2]);
    std::fs::create_dir_all(&out).unwrap();
    let dxil_dir: &'static Option<String> = Box::leak(Box::new(a.get(3).cloned()));
    if let Some(d) = &dxil_dir {
        std::fs::create_dir_all(d).unwrap();
    }
    let next: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
    let rows: &'static Mutex<Vec<Row>> = Box::leak(Box::new(Mutex::new(Vec::new())));
    let inflight: &'static Mutex<HashMap<usize, (std::time::Instant, String)>> = Box::leak(Box::new(Mutex::new(HashMap::new())));
    let t0 = std::time::Instant::now();
    {
        for _ in 0..threads {
            std::thread::spawn(move || {
                larp_shader::emit::set_host_max_wave(wave);
                larp_shader::emit::set_host_hw_f16_rtz(rtz);
                larp_shader::emit::set_host_native16(native16);
                larp_shader::emit::set_host_nvidia(nvidia);
                larp_shader::emit::set_view_heap_limit(view);
                larp_shader::emit::set_view_title_limit(title);
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&i) = pick.get(k) else { break };
                    let c = cs[i];
                    inflight.lock().unwrap().insert(i, (std::time::Instant::now(), String::new()));
                    let (mut stage, code_bytes, machine, console_n, ops) = match console(c) {
                        Ok(x) => x,
                        Err(e) => (String::new(), 0, 0, 0, HashMap::from([("<undecodable>", 0)])).tap(|_| eprintln!("{i}: {e}")),
                    };
                    #[cfg(feature = "attrib")]
                    let _ = (larp_shader::emit::attrib::take(), larp_shader::emit::attrib::take_slice());
                    let t = std::time::Instant::now();
                    #[cfg(not(feature = "decomp"))]
                    let (r, lifted) = (std::panic::catch_unwind(|| larp_shader::emit::translate(c)), String::new());
                    #[cfg(feature = "decomp")]
                    let (r, lifted) = match std::panic::catch_unwind(|| larp_decomp::check::translate_measured(c)) {
                        Ok(m) => {
                            let bytes = m.lifted_dxil.as_ref().map_or(0, |d| d.len());
                            if let (Some(d), Some(x), Ok(h)) = (&dxil_dir, &m.lifted_dxil, &m.reference) {
                                std::fs::write(format!("{d}/{i:05}.{:?}.lifted.dxil", h.stage), x).unwrap();
                            }
                            let row = format!(
                                ",{},{},{bytes},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{}",
                                m.verdict.label(),
                                m.verdict.reason().replace([',', '\n'], ";"),
                                m.ms_reference,
                                m.ms_lift,
                                m.ms_opt_emit,
                                m.ms_validate,
                                m.ms_smt,
                                m.ms_diff,
                                m.rules.len(),
                                m.rules.iter().map(|r| r.replace([',', '\n', '|'], ";")).collect::<Vec<_>>().join("|")
                            );
                            (Ok(m.reference), row)
                        }
                        Err(_) => (Err(Box::new("panic") as Box<dyn std::any::Any + Send>), ",panic,decomp panicked,0,0,0,0,0,0,0,0,".to_string()),
                    };
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    #[cfg(feature = "attrib")]
                    let attr: Vec<(String, &'static str, String, u32)> = larp_shader::emit::attrib::take()
                        .into_iter()
                        .map(|(tag, kind, n)| {
                            if tag == u32::MAX {
                                ("<terminator>".to_string(), "control", kind, n)
                            } else if tag == larp_shader::emit::attrib::UNTAGGED {
                                ("<opt-created>".to_string(), "opt_created", kind, n)
                            } else {
                                let role = larp_shader::emit::attrib::ROLES[(tag & 0xFF) as usize];
                                (larp_shader::emit::attrib::op_name(tag >> 8), role, kind, n)
                            }
                        })
                        .collect();
                    #[cfg(feature = "attrib")]
                    let slice = larp_shader::emit::attrib::take_slice();
                    #[cfg(not(feature = "attrib"))]
                    let slice = [0u64; 256];
                    #[cfg(not(feature = "attrib"))]
                    let attr: Vec<(String, &'static str, String, u32)> = Vec::new();
                    let (dxil_bytes, error) = match r {
                        Ok(Ok(h)) => {
                            stage = format!("{:?}", h.stage);
                            if let Some(d) = &dxil_dir {
                                std::fs::write(format!("{d}/{i:05}.{stage}.dxil"), &h.dxil).unwrap();
                            }
                            (h.dxil.len(), String::new())
                        }
                        Ok(Err(e)) => (0, e.to_string().replace([',', '\n'], ";")),
                        Err(_) => (0, "panic".to_string()),
                    };
                    let attr = if error.is_empty() { attr } else { Vec::new() };
                    let dxil_ins = attr.iter().map(|x| u64::from(x.3)).sum();
                    rows.lock().unwrap().push(Row {
                        i,
                        stage,
                        container: c.len(),
                        code_bytes,
                        machine,
                        console: console_n,
                        dxil_ins,
                        dxil_bytes,
                        ms,
                        error,
                        attr,
                        lifted,
                        slice,
                        ops,
                    });
                    inflight.lock().unwrap().remove(&i);
                }
            });
        }
        // Shaders that never finish (a hang in a pass) are written as unmeasured once
        // every other one is done, and the process exits past them.
        loop {
            std::thread::sleep(std::time::Duration::from_millis(500));
            let fl = inflight.lock().unwrap();
            if next.load(Ordering::Relaxed) >= pick.len() && fl.values().all(|(t, _)| t.elapsed() > timeout) {
                let mut rs = rows.lock().unwrap();
                for (&i, (t, _)) in fl.iter() {
                    if rs.iter().any(|r| r.i == i) {
                        continue;
                    }
                    eprintln!("{i}: unmeasured, still running after {:.0} s", t.elapsed().as_secs_f64());
                    rs.push(Row {
                        i,
                        stage: String::new(),
                        code_bytes: 0,
                        machine: 0,
                        container: cs[i].len(),
                        console: 0,
                        dxil_ins: 0,
                        dxil_bytes: 0,
                        ms: t.elapsed().as_secs_f64() * 1e3,
                        error: format!("timeout: unmeasured (still running after {} s)", timeout.as_secs()),
                        attr: Vec::new(),
                        lifted: if cfg!(feature = "decomp") { ",timeout,unmeasured,0,0,0,0,0,0,0,0,".into() } else { String::new() },
                        slice: [0; 256],
                        ops: HashMap::new(),
                    });
                }
                break;
            }
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let mut rows = std::mem::take(&mut *rows.lock().unwrap());
    rows.sort_by_key(|r| r.i);
    let mut f = std::fs::File::create(out.join("shaders.csv")).unwrap();
    #[cfg(feature = "attrib")]
    let roles: &[&str] = &[larp_shader::emit::attrib::ROLES.as_slice(), &["opt_created"]].concat();
    #[cfg(not(feature = "attrib"))]
    let roles: &[&str] = &[];
    write!(f, "i,stage,container_bytes,code_bytes,machine_ins,ir_ins,dxil_ins,dxil_bytes,translate_ms,cost_proxy,error,invariant_slice_ins").unwrap();
    for r in roles {
        write!(f, ",role_{r}").unwrap();
    }
    if cfg!(feature = "decomp") {
        write!(f, ",verdict,reason,lifted_bytes,ms_reference,ms_lift,ms_opt_emit,ms_validate,ms_smt,ms_diff,rules,rule_list").unwrap();
    }
    writeln!(f).unwrap();
    for r in &rows {
        write!(
            f,
            "{},{},{},{},{},{},{},{},{:.2},{:.0},{},{}",
            r.i,
            r.stage,
            r.container,
            r.code_bytes,
            r.machine,
            r.console,
            r.dxil_ins,
            r.dxil_bytes,
            r.ms,
            (r.dxil_ins as f64).powf(1.12),
            r.error,
            r.slice.iter().sum::<u64>()
        )
        .unwrap();
        for role in roles {
            let n: u64 = r.attr.iter().filter(|a| a.1 == *role).map(|a| u64::from(a.3)).sum();
            write!(f, ",{n}").unwrap();
        }
        write!(f, "{}", r.lifted).unwrap();
        writeln!(f).unwrap();
    }
    if cfg!(feature = "attrib") {
        let mut agg: HashMap<(&str, &str, &str, &str), u64> = HashMap::new();
        let mut opc: HashMap<(&str, &str), (u64, u64)> = HashMap::new();
        for r in rows.iter().filter(|r| r.error.is_empty()) {
            for (op, role, kind, n) in &r.attr {
                *agg.entry((&r.stage, op, role, kind)).or_default() += u64::from(*n);
            }
            for (op, n) in &r.ops {
                let e = opc.entry((&r.stage, op)).or_default();
                e.0 += u64::from(*n);
                e.1 += 1;
            }
        }
        let mut v: Vec<_> = agg.into_iter().collect();
        v.sort();
        let mut f = std::fs::File::create(out.join("attribution.csv")).unwrap();
        writeln!(f, "stage,console_op,role,dxil_kind,dxil_ins").unwrap();
        for ((s, op, role, kind), n) in v {
            writeln!(f, "{s},{op},{role},{kind},{n}").unwrap();
        }
        let mut sl: HashMap<(&str, &str), u64> = HashMap::new();
        for r in rows.iter().filter(|r| r.error.is_empty()) {
            for (k, &n) in r.slice.iter().enumerate().filter(|x| *x.1 > 0) {
                let role = if k == 255 { "opt_created" } else { roles[k] };
                *sl.entry((&r.stage, role)).or_default() += n;
            }
        }
        let mut v: Vec<_> = sl.into_iter().collect();
        v.sort();
        let mut f = std::fs::File::create(out.join("invariant_slice_roles.csv")).unwrap();
        writeln!(f, "stage,role,dxil_ins_in_invariant_slice").unwrap();
        for ((s, role), n) in v {
            writeln!(f, "{s},{role},{n}").unwrap();
        }
        let mut v: Vec<_> = opc.into_iter().collect();
        v.sort();
        let mut f = std::fs::File::create(out.join("console_ops.csv")).unwrap();
        writeln!(f, "stage,console_op,occurrences,shaders").unwrap();
        for ((s, op), (n, k)) in v {
            writeln!(f, "{s},{op},{n},{k}").unwrap();
        }
    }
    eprintln!("{} of {} containers in {wall:.1} s on {threads} threads", rows.len(), cs.len());
    std::process::exit(0);
}

trait Tap: Sized {
    fn tap(self, f: impl FnOnce(&Self)) -> Self {
        f(&self);
        self
    }
}
impl<T> Tap for T {}
