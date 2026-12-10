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
    let bytes = std::fs::read(&a[1]).expect("read corpus");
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
    // CENSUS_HASHES: a file of lines whose last tab/space-separated field is a container hash
    // (blake3 of the container, first 8 bytes big-endian, as larp's by_hash names them).
    let hashes: Option<std::collections::HashSet<u64>> = std::env::var("CENSUS_HASHES").ok().map(|p| {
        std::fs::read_to_string(p)
            .expect("read CENSUS_HASHES")
            .lines()
            .filter_map(|l| l.split_whitespace().last().and_then(|h| u64::from_str_radix(h, 16).ok()))
            .collect()
    });
    let hash_of = |c: &[u8]| u64::from_be_bytes(blake3::hash(c).as_bytes()[..8].try_into().unwrap());
    let pick: Vec<usize> = (0..cs.len())
        .filter(|&i| i % stride == offset && only.as_ref().is_none_or(|o| o.contains(&i)))
        .filter(|&i| hashes.as_ref().is_none_or(|h| h.contains(&hash_of(cs[i]))))
        .collect();
    let threads = env("CENSUS_THREADS", std::thread::available_parallelism().map_or(1, |n| n.get()));
    let (wave, view, title) = (env("CENSUS_WAVE", 32u32), env("CENSUS_VIEW", 999_999u32), env("CENSUS_TITLE", 606_782u32));
    let (rtz, native16, nvidia) = (env("CENSUS_RTZ", 1u8) != 0, env("CENSUS_NATIVE16", 1u8) != 0, env("CENSUS_NVIDIA", 1u8) != 0);
    let out = std::path::PathBuf::from(&a[2]);
    std::fs::create_dir_all(&out).unwrap();
    let dxil_dir = a.get(3).cloned();
    if let Some(d) = &dxil_dir {
        std::fs::create_dir_all(d).unwrap();
    }
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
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
                    let (mut stage, code_bytes, machine, console_n, ops) = match console(c) {
                        Ok(x) => x,
                        Err(e) => (String::new(), 0, 0, 0, HashMap::from([("<undecodable>", 0)])).tap(|_| eprintln!("{i}: {e}")),
                    };
                    #[cfg(feature = "attrib")]
                    let _ = (larp_shader::emit::attrib::take(), larp_shader::emit::attrib::take_slice());
                    let t = std::time::Instant::now();
                    let r = std::panic::catch_unwind(|| larp_shader::emit::translate(c));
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
                        slice,
                        ops,
                    });
                }
            });
        }
    });
    let wall = t0.elapsed().as_secs_f64();
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by_key(|r| r.i);
    let mut f = std::fs::File::create(out.join("shaders.csv")).unwrap();
    #[cfg(feature = "attrib")]
    let roles: &[&str] = &[larp_shader::emit::attrib::ROLES.as_slice(), &["opt_created"]].concat();
    #[cfg(not(feature = "attrib"))]
    let roles: &[&str] = &[];
    write!(f, "i,hash,stage,container_bytes,code_bytes,machine_ins,ir_ins,dxil_ins,dxil_bytes,translate_ms,cost_proxy,error,invariant_slice_ins,from_salu,from_smem,from_valu,from_vmem,from_ds,from_other").unwrap();
    for r in roles {
        write!(f, ",role_{r}").unwrap();
    }
    writeln!(f).unwrap();
    for r in &rows {
        write!(
            f,
            "{},{:016x},{},{},{},{},{},{},{},{:.2},{:.0},{},{},{}",
            r.i,
            u64::from_be_bytes(blake3::hash(cs[r.i]).as_bytes()[..8].try_into().unwrap()),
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
            r.slice.iter().sum::<u64>(),
            {
                let mut k = [0u64; 6];
                for (op, _, _, n) in &r.attr {
                    let c = if op.starts_with("s_load") || op.starts_with("s_buffer_load") || op.starts_with("s_dcache") {
                        1
                    } else if op.starts_with("s_") {
                        0
                    } else if op.starts_with("v_") {
                        2
                    } else if ["buffer_", "tbuffer_", "image_", "global_", "flat_", "scratch_"].iter().any(|p| op.starts_with(p)) {
                        3
                    } else if op.starts_with("ds_") {
                        4
                    } else {
                        5
                    };
                    k[c] += u64::from(*n);
                }
                k.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
            }
        )
        .unwrap();
        for role in roles {
            let n: u64 = r.attr.iter().filter(|a| a.1 == *role).map(|a| u64::from(a.3)).sum();
            write!(f, ",{n}").unwrap();
        }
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
}

trait Tap: Sized {
    fn tap(self, f: impl FnOnce(&Self)) -> Self {
        f(&self);
        self
    }
}
impl<T> Tap for T {}
