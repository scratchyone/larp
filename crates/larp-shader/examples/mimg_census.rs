//! mimg_census <created-shaders.bin> <out.csv> [threads]
//! HOME-3114: translates every container (census.rs settings) and writes, per program,
//! the MIMG audit tags `emit::lower::MIMG_AUDIT` recorded: index, hash, stage, ok, tag.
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
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(606_783);
    let only: Option<std::collections::HashSet<usize>> =
        std::env::var("MIMG_ONLY").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
    let threads: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(1);
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(c) = cs.get(i) else { break };
                if only.as_ref().is_some_and(|o| !o.contains(&i)) { continue; }
                let r = std::panic::catch_unwind(|| larp_shader::emit::translate(c));
                let (stage, ok) = match &r {
                    Ok(Ok(h)) => (format!("{:?}", h.stage), "ok".to_string()),
                    Ok(Err(e)) => (String::new(), format!("err:{}", e.to_string().replace([',', '\n'], ";"))),
                    Err(_) => (String::new(), "panic".to_string()),
                };
                let mut rs = rows.lock().unwrap();
                rs.push((i, 0u64, stage.clone(), ok.clone(), "_translated".to_string()));
            });
        }
    });
    let _ = t0;
    let audit = larp_shader::emit::lower::MIMG_AUDIT.lock().unwrap().clone();
    let mut f = std::fs::File::create(&a[2]).unwrap();
    writeln!(f, "hash,tag").unwrap();
    let mut seen = std::collections::BTreeSet::new();
    for (h, t) in audit {
        if seen.insert((h, t.clone())) {
            writeln!(f, "{h:016x},{t}").unwrap();
        }
    }
    let rows = rows.into_inner().unwrap();
    let mut g = std::fs::File::create(format!("{}.programs.csv", a[2])).unwrap();
    writeln!(g, "i,stage,ok").unwrap();
    for (i, _, st, ok, _) in rows { writeln!(g, "{i},{st},{ok}").unwrap(); }
}
