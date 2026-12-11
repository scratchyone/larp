//! mesh_split_census <created-shaders.bin> <out.csv> [dxil-out-dir] [threads]
//! Translates every mesh program in a created-shaders.bin with census.rs's host
//! settings and splits it (`emit::translate_mesh_split`, no pixel stage), writing
//! per mesh program: index, hash (as larp-gpu's profiles print it), the split's
//! outcome (`split` or why not) and the bytes of the mesh, vertex and index
//! programs, and the position class (`emit::mesh_position_class`, its first 8
//! bytes). With a directory, writes `<hash>.{ms,vs,cs}.dxil` there.
//! `SPLIT_PAIRS=<ms hash>:<ps hash>,...` also splits those mesh programs for
//! their pixel stage (the rows say `pair <ps hash>`). `SPLIT_ONLY=<file>`: only the
//! container indices listed there (comma separated).
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

fn hash(c: &[u8]) -> String {
    let h = blake3::hash(c);
    format!("{:016x}", u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap()))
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
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(606_783);
    larp_shader::emit::set_split_debug(std::env::var_os("LARP_SPLIT_DEBUG").is_some());
    // `SPLIT_WINDY=1`: windy's host exactly (NVIDIA; its title end, title_end(1,000,000)).
    if std::env::var_os("SPLIT_WINDY").is_some() {
        larp_shader::emit::set_host_nvidia(true);
        larp_shader::emit::set_view_title_limit(606_782);
    }
    let dir = a.get(3).filter(|d| !d.is_empty()).cloned();
    if let Some(d) = &dir {
        std::fs::create_dir_all(d).unwrap();
    }
    let threads: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(1);
    let hashes: Vec<String> = cs.iter().map(|c| hash(c)).collect();
    let by_hash: HashMap<&str, usize> = hashes.iter().enumerate().map(|(i, h)| (h.as_str(), i)).collect();
    let pairs: Vec<(usize, usize)> = std::env::var("SPLIT_PAIRS")
        .unwrap_or_default()
        .split(',')
        .filter_map(|p| {
            let (m, s) = p.split_once(':')?;
            Some((*by_hash.get(m)?, *by_hash.get(s)?))
        })
        .collect();
    // `SPLIT_ONLY=<file>`: the container indices (comma separated) to try, in place of all.
    let only: Option<Vec<usize>> = std::env::var("SPLIT_ONLY")
        .ok()
        .map(|f| std::fs::read_to_string(f).unwrap().split(',').filter_map(|x| x.trim().parse().ok()).collect());
    let all: Vec<usize> = only.unwrap_or_else(|| (0..cs.len()).collect());
    let jobs: Vec<(usize, Option<usize>)> =
        pairs.iter().map(|&(m, p)| (m, Some(p))).chain(all.into_iter().map(|i| (i, None))).collect();
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(i, pixel)) = jobs.get(k) else { break };
                let c = cs[i];
                let r = std::panic::catch_unwind(|| {
                    let Some(p) = pixel else {
                        let t = larp_shader::emit::translate(c);
                        if !t.as_ref().is_ok_and(|h| h.stage == larp_shader::HwStage::Ms) {
                            return None;
                        }
                        let ms = t.map(|h| h.dxil).map_err(|e| e.to_string());
                        let class = larp_shader::emit::mesh_position_class(c)
                            .map_or("none".to_string(), |k| k[..8].iter().map(|b| format!("{b:02x}")).collect());
                        return Some(Ok((ms, larp_shader::emit::split_mesh_program(c).map(|x| x.1), class)));
                    };
                    let ps = match larp_shader::emit::translate(cs[p]) {
                        Ok(h) => h.dxil,
                        Err(e) => return Some(Err(format!("pixel stage: {e}"))),
                    };
                    let ms = larp_shader::emit::translate_mesh_for(c, Some(&ps)).map(|h| h.dxil).map_err(|e| e.to_string());
                    // The pixel-stage check one uncut split per mesh program serves pipelines with.
                    let compat = match larp_shader::emit::translate(c) {
                        Ok(full) => match larp_shader::emit::split_pixel_compatible(&full.dxil, &ps) {
                            Ok(()) => "compat".to_string(),
                            Err(e) => format!("incompat: {e}"),
                        },
                        Err(_) => "no-ms".to_string(),
                    };
                    Some(Ok((ms, larp_shader::emit::translate_mesh_split(c, Some(&ps)), compat)))
                });
                let h = &hashes[i];
                let tag = pixel.map_or(String::new(), |p| format!("pair {}", hashes[p]));
                let row = match r {
                    Ok(None) => continue,
                    Ok(Some(Err(e))) => format!("{i},{h},{tag},{},0,0,0", e.replace([',', '\n'], ";")),
                    Ok(Some(Ok((ms, split, class)))) => {
                        let ms_len = ms.as_ref().map_or(0, |d| d.len());
                        match split {
                            Ok(sp) => {
                                if let (Some(d), Ok(ms)) = (&dir, &ms) {
                                    let p = if pixel.is_some() { "pair." } else { "" };
                                    std::fs::write(format!("{d}/{h}.{p}ms.dxil"), ms).unwrap();
                                    std::fs::write(format!("{d}/{h}.{p}vs.dxil"), &sp.vs.dxil).unwrap();
                                    std::fs::write(format!("{d}/{h}.{p}cs.dxil"), &sp.index_cs.dxil).unwrap();
                                }
                                format!("{i},{h},{tag},split,{ms_len},{},{},{class}", sp.vs.dxil.len(), sp.index_cs.dxil.len())
                            }
                            Err(e) => format!("{i},{h},{tag},{},{ms_len},0,0,{class}", e.to_string().replace([',', '\n'], ";")),
                        }
                    }
                    Err(_) => format!("{i},{h},{tag},panic,0,0,0"),
                };
                rows.lock().unwrap().push((k, row));
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort();
    let mut out = String::from("index,hash,pixel,outcome,ms_bytes,vs_bytes,cs_bytes,position_class\n");
    for (_, r) in rows {
        out.push_str(&r);
        out.push('\n');
    }
    std::fs::write(&a[2], out).unwrap();
}
