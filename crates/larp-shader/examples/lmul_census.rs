//! lmul_census <created-shaders.bin> <out.csv> [dxil-out-dir] [threads]: census.rs with the
//! host NVIDIA (HOME-3147 counts legacy-multiply guards in what windy would run).
//! Translates every console container in larp's created-shaders.bin with windy's
//! host settings (NVIDIA: wave32, view heap null slot 999999, title end 606783)
//! and writes per container: index, stage, container bytes, dxil bytes, error.
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let mut o = 8;
    let mut cs = Vec::new();
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() { break; }
        cs.push(&bytes[o..o + n]);
        o += n;
    }
    let limit: usize = std::env::var("CENSUS_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let only: Option<String> = std::env::var("CENSUS_ONLY").ok();
    cs.truncate(limit);
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_host_hw_f16_rtz(std::env::var("CENSUS_RTZ").map_or(true, |v| v != "0"));
    larp_shader::emit::set_host_native16(std::env::var("CENSUS_NATIVE16").map_or(true, |v| v != "0"));
    larp_shader::emit::set_view_heap_limit(std::env::var("CENSUS_VIEW").ok().and_then(|v| v.parse().ok()).unwrap_or(999_999));
    larp_shader::emit::set_view_title_limit(std::env::var("CENSUS_TITLE").ok().and_then(|v| v.parse().ok()).unwrap_or(606_783));
    let dir = a.get(3).filter(|d| !d.is_empty()).cloned();
    if let Some(d) = &dir { std::fs::create_dir_all(d).unwrap(); }
    let threads: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(1);
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(c) = cs.get(i) else { break };
                    if let Some(only) = &only {
                        if !only.split(',').any(|x| x.parse::<usize>() == Ok(i)) { continue; }
                    }
                    let t = std::time::Instant::now();
                    let r = std::panic::catch_unwind(|| larp_shader::emit::translate(c));
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    let row = match r {
                        Ok(Ok(h)) => {
                            if let Some(d) = &dir {
                                std::fs::write(format!("{d}/{i:05}.{:?}.dxil", h.stage), &h.dxil).unwrap();
                            }
                            format!("{i},{:?},{},{},{ms:.1},", h.stage, c.len(), h.dxil.len())
                        }
                        Ok(Err(e)) => format!("{i},,{},0,{ms:.1},{}", c.len(), e.to_string().replace([',', '\n'], ";")),
                        Err(_) => format!("{i},,{},0,{ms:.1},panic", c.len()),
                    };
                    rows.lock().unwrap().push((i, row));
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort();
    let mut f = std::fs::File::create(&a[2]).unwrap();
    writeln!(f, "i,stage,container,dxil,translate_ms,error").unwrap();
    for (_, r) in rows { writeln!(f, "{r}").unwrap(); }
    eprintln!("{} containers in {:.1} s", cs.len(), t0.elapsed().as_secs_f64());
}
