//! specsim: value specialisation of the programs in larp's created-shaders.bin, offline.
//!
//! specsim ceiling <created-shaders.bin> <out.csv> [threads] [hashes.txt]
//!   Per program: the reached code's counts, and what its table constants alone decide
//!   (`emit::spec::Ceiling`, no values). Run with LARP_OPT_ROOT_CBV=1 so fixed-offset table
//!   constant reads are constant-buffer reads the count can see.
//! specsim values <created-shaders.bin> <values-dir> <out.csv> [threads]
//!   For each `<hash16>.<n>.vals` in values-dir (records of `slot u8, entry u32, len u32,
//!   bytes`), the program translated plain and with those values, both counted, and the guard.
//! specsim guard <created-shaders.bin> <values-dir> <out.csv> [threads]
//!   For each values file, the plain program, the variant, and the card-guarded program
//!   (`spec::with_guard`: both bodies behind an entry test) counted, with each path's length.
//! specsim zeros <created-shaders.bin> <out.csv> [threads] [hashes.txt]
//!   Mechanism check only: every table constant view all zeros (64 KiB). Not real values.
use std::collections::HashMap;
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::emit::spec::{self, Values};

fn containers(bytes: &[u8]) -> Vec<&[u8]> {
    assert!(bytes.starts_with(b"VICPSHD1"));
    let (mut o, mut cs) = (8, Vec::new());
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    cs
}

fn hash16(c: &[u8]) -> String {
    blake3::hash(c).to_hex()[..16].to_owned()
}

fn setup() {
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(606_783);
}

fn counted(c: &[u8]) -> Result<(String, usize, spec::Stats, [spec::Ceiling; 3]), String> {
    counted_cbvs(c).map(|x| x.0)
}

/// [`counted`], and the translation's table constant views (root CBVs).
#[allow(clippy::type_complexity)]
fn counted_cbvs(c: &[u8]) -> Result<((String, usize, spec::Stats, [spec::Ceiling; 3]), Vec<(u8, u32)>), String> {
    let _ = spec::last_stats();
    let r = spec::counting(|| std::panic::catch_unwind(|| larp_shader::emit::translate(c)))
        .map_err(|_| "panic".to_owned())?;
    let h = r.map_err(|e| e.to_string().replace([',', '\n'], ";"))?;
    let (s, k) = spec::last_stats().ok_or("no stats")?;
    Ok(((format!("{:?}", h.stage), h.dxil.len(), s, k), h.table_cbvs.clone()))
}

fn row(s: &spec::Stats) -> String {
    format!("{},{},{},{},{},{}", s.insts, s.reads, s.samples, s.branches, s.blocks, s.peak)
}

fn par<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> Option<T> + Sync) -> Vec<(usize, T)> {
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                setup();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    if let Some(r) = f(i) {
                        out.lock().unwrap().push((i, r));
                    }
                }
            });
        }
    });
    let mut v = out.into_inner().unwrap();
    v.sort_by_key(|x| x.0);
    v
}

fn wanted(path: Option<&String>) -> Option<std::collections::HashSet<String>> {
    let p = path.filter(|p| !p.is_empty())?;
    Some(std::fs::read_to_string(p).unwrap().split_whitespace().map(|s| s[..16.min(s.len())].to_lowercase()).collect())
}

fn read_vals(b: &[u8]) -> Values {
    let mut v = Values::default();
    let mut o = 0;
    while o + 9 <= b.len() {
        let slot = b[o];
        let entry = u32::from_le_bytes(b[o + 1..o + 5].try_into().unwrap());
        let len = u32::from_le_bytes(b[o + 5..o + 9].try_into().unwrap()) as usize;
        o += 9;
        v.views.insert((slot, entry), b[o..o + len].to_vec());
        o += len;
    }
    v
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[2]).unwrap();
    let cs = containers(&bytes);
    let t0 = std::time::Instant::now();
    match a[1].as_str() {
        "ceiling" | "zeros" => {
            let zeros = a[1] == "zeros";
            let threads = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(1);
            let want = wanted(a.get(5));
            let rows = par(cs.len(), threads, |i| {
                let c = cs[i];
                let h = hash16(c);
                if want.as_ref().is_some_and(|w| !w.contains(&h)) {
                    return None;
                }
                let base = counted_cbvs(c);
                let line = match base.map(|(b, cbvs)| (b, cbvs)) {
                    Err(e) => format!("{i},{h},ERR {e}"),
                    Ok(((stage, _, s, ks), cbvs)) => {
                        let mut l = format!("{i},{h},{stage},{}", row(&s));
                        for k in ks {
                            l += &format!(
                                ",{},{},{},{},{},{}",
                                k.seeds, k.int_ops, k.float_ops, k.branches, k.dead_max, k.dead_min
                            );
                        }
                        if zeros {
                            let v = Values { fill: Some(0), exclude: spec::unsafe_dwords(&cbvs), ..Values::default() };
                            let (r, g) = spec::with_values(v, || counted(c));
                            match r {
                                Ok((_, _, z, _)) => l += &format!(",{},{}", row(&z), g.len()),
                                Err(e) => l += &format!(",err {e}"),
                            }
                        }
                        l
                    }
                };
                Some(line)
            });
            let mut f = std::fs::File::create(&a[3]).unwrap();
            let mut head = "i,hash,stage,insts,reads,samples,branches,blocks,peak".to_owned();
            for p in ["c", "csb", "csbu"] {
                for f in ["seeds", "int_ops", "float_ops", "const_branches", "dead_max", "dead_min"] {
                    head += &format!(",{p}_{f}");
                }
            }
            if zeros {
                head += ",z_insts,z_reads,z_samples,z_branches,z_blocks,z_peak,guard_dwords";
            }
            writeln!(f, "{head}").unwrap();
            for (_, r) in &rows {
                writeln!(f, "{r}").unwrap();
            }
            eprintln!("{} rows in {:.1} s", rows.len(), t0.elapsed().as_secs_f64());
        }
        "values" => {
            let by_hash: HashMap<String, &[u8]> = cs.iter().map(|c| (hash16(c), *c)).collect();
            let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&a[3])
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "vals"))
                .collect();
            files.sort();
            let threads = a.get(5).and_then(|v| v.parse().ok()).unwrap_or(1);
            let rows = par(files.len(), threads, |i| {
                let p = &files[i];
                let name = p.file_stem()?.to_string_lossy().into_owned();
                let h = name.split('.').next()?.to_owned();
                let c = *by_hash.get(&h)?;
                let mut v = read_vals(&std::fs::read(p).ok()?);
                let base = counted_cbvs(c).map(|(b, cbvs)| {
                    v.exclude = spec::unsafe_dwords(&cbvs);
                    v.only = Some(spec::decisive_dwords(&cbvs));
                    b
                });
                let (spec, guard) = spec::with_values(v, || counted(c));
                let spec = if spec::refused() { counted(c) } else { spec };
                let guard = if spec::refused() { Vec::new() } else { guard };
                Some(match (base, spec) {
                    (Ok((stage, bl, b, _)), Ok((_, sl, s, _))) => {
                        format!("{name},{stage},{},{bl},{},{sl},{}", row(&b), row(&s), guard.len())
                    }
                    (b, s) => format!("{name},,err {:?} / {:?}", b.err(), s.err()),
                })
            });
            let mut f = std::fs::File::create(&a[4]).unwrap();
            writeln!(f, "name,stage,insts,reads,samples,branches,blocks,peak,dxil,s_insts,s_reads,s_samples,s_branches,s_blocks,s_peak,s_dxil,guard_dwords").unwrap();
            for (_, r) in &rows {
                writeln!(f, "{r}").unwrap();
            }
            eprintln!("{} rows in {:.1} s", rows.len(), t0.elapsed().as_secs_f64());
        }
        "guard" => {
            let by_hash: HashMap<String, &[u8]> = cs.iter().map(|c| (hash16(c), *c)).collect();
            let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&a[3])
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "vals"))
                .collect();
            files.sort();
            let threads = a.get(5).and_then(|v| v.parse().ok()).unwrap_or(1);
            let rows = par(files.len(), threads, |i| {
                let p = &files[i];
                let name = p.file_stem()?.to_string_lossy().into_owned();
                let h = name.split('.').next()?.to_owned();
                let c = *by_hash.get(&h)?;
                let mut v = read_vals(&std::fs::read(p).ok()?);
                let Ok((b, cbvs)) = counted_cbvs(c) else { return Some(format!("{name},err plain")) };
                v.exclude = spec::unsafe_dwords(&cbvs);
                v.only = Some(spec::decisive_dwords(&cbvs));
                let (s, guard) = spec::with_values(v, || counted(c));
                if spec::refused() {
                    return Some(format!("{name},refused"));
                }
                let Ok(s) = s else { return Some(format!("{name},err variant")) };
                let g = spec::with_guard(&guard, &cbvs, || counted(c));
                let paths = spec::last_paths().unwrap_or_default();
                let Ok(g) = g else { return Some(format!("{name},err guarded")) };
                let reject = u8::from(g.2.peak > b.2.peak || s.2.peak > b.2.peak);
                Some(format!(
                    "{name},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{reject}",
                    b.0, b.2.insts, b.2.peak, s.2.insts, s.2.peak, g.2.insts, g.2.peak, g.1, paths.test, paths.taken, paths.fallback, paths.taken_peak, b.1, guard.len(), u8::from(paths.applied)
                ))
            });
            let mut f = std::fs::File::create(&a[4]).unwrap();
            writeln!(f, "name,stage,insts,peak,v_insts,v_peak,g_insts,g_peak,g_dxil,g_test,g_taken,g_fallback,copy_peak,dxil,guard_dwords,applied,reject").unwrap();
            for (_, r) in &rows {
                writeln!(f, "{r}").unwrap();
            }
            eprintln!("{} rows in {:.1} s", rows.len(), t0.elapsed().as_secs_f64());
        }
        "decisive" => {
            let threads = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(1);
            let want = wanted(a.get(5));
            let rows = par(cs.len(), threads, |i| {
                let c = cs[i];
                let h = hash16(c);
                if want.as_ref().is_some_and(|w| !w.contains(&h)) {
                    return None;
                }
                let (_, cbvs) = counted_cbvs(c).ok()?;
                let unsafe_ = spec::unsafe_dwords(&cbvs);
                let decisive = spec::decisive_dwords(&cbvs);
                let v = Values { fill: Some(0), exclude: unsafe_.clone(), ..Values::default() };
                let _ = spec::with_values(v, || counted(c));
                let refused = spec::refused();
                let keep: Vec<String> = decisive
                    .iter()
                    .filter(|d| !unsafe_.contains(d))
                    .map(|(s, e, b)| format!("{s},{e},{b}"))
                    .collect();
                Some(format!("{h}\t{}\t{}\t{}\t{}", u8::from(refused), unsafe_.len(), decisive.len(), keep.join(";")))
            });
            let mut f = std::fs::File::create(&a[3]).unwrap();
            writeln!(f, "hash\trefused\tunsafe\tdecisive\tkeep").unwrap();
            for (_, r) in &rows {
                writeln!(f, "{r}").unwrap();
            }
            eprintln!("{} rows in {:.1} s", rows.len(), t0.elapsed().as_secs_f64());
        }
        m => panic!("unknown mode {m}"),
    }
}
