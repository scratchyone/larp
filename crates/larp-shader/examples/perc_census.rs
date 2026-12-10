//! perc_census <created-shaders.bin> <out.csv>
//!
//! Translates the containers of a larp `created-shaders.bin` with the
//! perceptual tier (`LARP_PERCEPTUAL`, read by larp-shader) and writes one row
//! per container: index, stage, DXIL bytes, and the tier's counts
//! (`PerceptualStats`). Host settings as larp-gpu sets them on a 5070 Ti
//! (wave32, hardware f16 RTZ, native 16-bit, NVIDIA). `CENSUS_STRIDE` /
//! `CENSUS_OFFSET` take containers `i % stride == offset`; `CENSUS_THREADS`
//! (default all cores); `CENSUS_ONLY` (comma-separated indices); `CENSUS_DXIL_DIR` (also write each container there, for dxv); `CENSUS_MESH_PAIRS` (`ms:ps,...`, mesh programs translated per pixel stage). Reads only the file it is given; writes only counts.
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() == 3, "usage: perc_census <created-shaders.bin> <out.csv>");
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
        std::env::var("CENSUS_ONLY").ok().map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect());
    let pick: Vec<usize> = (0..cs.len())
        .filter(|&i| i % stride == offset && only.as_ref().is_none_or(|o| o.contains(&i)))
        .collect();
    let threads = env("CENSUS_THREADS", std::thread::available_parallelism().map_or(1, |n| n.get()));
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                larp_shader::emit::set_host_max_wave(32);
                larp_shader::emit::set_host_hw_f16_rtz(true);
                larp_shader::emit::set_host_native16(true);
                larp_shader::emit::set_host_nvidia(true);
                larp_shader::emit::set_view_heap_limit(999_999);
                larp_shader::emit::set_view_title_limit(606_782);
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&i) = pick.get(k) else { break };
                    let _ = larp_shader::emit::take_perceptual_stats();
                    let r = std::panic::catch_unwind(|| larp_shader::emit::translate(cs[i]));
                    let st = larp_shader::emit::take_perceptual_stats().unwrap_or_default();
                    let (stage, bytes, err) = match r {
                        Ok(Ok(h)) => {
                            if let Ok(d) = std::env::var("CENSUS_DXIL_DIR") {
                                std::fs::write(format!("{d}/{i}.dxil"), &h.dxil).unwrap();
                            }
                            (format!("{:?}", h.stage), h.dxil.len(), String::new())
                        }
                        Ok(Err(e)) => (String::new(), 0, e.to_string().replace([',', '\n'], ";")),
                        Err(_) => (String::new(), 0, "panic".into()),
                    };
                    rows.lock().unwrap().push(format!(
                        "{i},{stage},{bytes},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{err}",
                        st.insts,
                        st.float_insts,
                        st.tolerant_float,
                        st.guards,
                        st.tolerant_guards,
                        st.guards_after,
                        st.fmads,
                        st.flagged,
                        st.guards_exact_by.map(|n| n.to_string()).join(";"),
                        st.guards_freed_without.map(|n| n.to_string()).join(";"),
                        st.fdivs,
                        st.tolerant_fdivs,
                        st.unguarded,
                        st.scrubbed
                    ));
                }
            });
        }
    });
    // `CENSUS_MESH_PAIRS=ms:ps,...`: each mesh program translated for its
    // pixel stage (`translate_mesh_perceptual`), as a row of stage `MsFor`.
    if let Ok(pairs) = std::env::var("CENSUS_MESH_PAIRS") {
        larp_shader::emit::set_host_max_wave(32);
        larp_shader::emit::set_host_hw_f16_rtz(true);
        larp_shader::emit::set_host_native16(true);
        larp_shader::emit::set_host_nvidia(true);
        larp_shader::emit::set_view_heap_limit(999_999);
        larp_shader::emit::set_view_title_limit(606_782);
        for pair in pairs.split(',') {
            let Some((ms, ps)) = pair.split_once(':') else { continue };
            let (Ok(ms), Ok(ps)) = (ms.trim().parse::<usize>(), ps.trim().parse::<usize>()) else { continue };
            let (Some(&mc), Some(&pc)) = (cs.get(ms), cs.get(ps)) else { continue };
            let Ok(Ok(pixel)) = std::panic::catch_unwind(|| larp_shader::emit::translate(pc)) else { continue };
            let _ = larp_shader::emit::take_perceptual_stats();
            let r = std::panic::catch_unwind(|| larp_shader::emit::translate_mesh_perceptual(mc, &pixel.dxil, false));
            let st = larp_shader::emit::take_perceptual_stats().unwrap_or_default();
            let (bytes, err) = match r {
                Ok(Some(Ok(h))) => (h.dxil.len(), format!("ps={ps}")),
                Ok(None) => (0, format!("ps={ps} no tolerant input")),
                Ok(Some(Err(e))) => (0, format!("ps={ps} {}", e.to_string().replace([',', '\n'], ";"))),
                Err(_) => (0, format!("ps={ps} panic")),
            };
            rows.lock().unwrap().push(format!(
                "{ms},MsFor,{bytes},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{err}",
                st.insts,
                st.float_insts,
                st.tolerant_float,
                st.guards,
                st.tolerant_guards,
                st.guards_after,
                st.fmads,
                st.flagged,
                st.guards_exact_by.map(|n| n.to_string()).join(";"),
                        st.guards_freed_without.map(|n| n.to_string()).join(";"),
                st.fdivs,
                st.tolerant_fdivs,
                st.unguarded,
                st.scrubbed
            ));
        }
    }
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by_key(|r| r.split(',').next().unwrap().parse::<usize>().unwrap());
    let mut f = std::fs::File::create(&a[2]).unwrap();
    writeln!(f, "i,stage,dxil_bytes,insts,float_insts,tolerant_float,guards,tolerant_guards,guards_after,fmads,flagged,guards_exact_by_pos;out;buf;tex;effect;branch;addr;texel,guards_freed_without_pos;out;buf;tex;effect;branch;addr;texel,fdivs,tolerant_fdivs,unguarded,scrubbed,error").unwrap();
    for r in rows {
        writeln!(f, "{r}").unwrap();
    }
}
