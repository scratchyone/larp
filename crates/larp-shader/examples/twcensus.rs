//! twcensus <created-shaders.bin> <out.csv> <dxil-dir|-> [threads] [select]
//! Translates console containers of larp's created-shaders.bin with windy's host
//! settings (NVIDIA: wave32, view heap null slot 999999, title end 606783) and writes per
//! container: index, hash16 (BLAKE3 of the container), stage, user-data dwords, list words
//! taken from user data (`USER_TABLE_WORD`), whether `t<SLOT_TABLES>` stays bound, DXIL bytes,
//! error. `select`: `s<n>` (every n-th container) or a file of hash16 lines. Run once with
//! `LARP_TABLE_WORDS=1` and once without to compare (`emit::table_words`).
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

fn hash16(c: &[u8]) -> String {
    blake3::hash(c).to_hex()[..16].to_owned()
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
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(606_783);
    let dir = a.get(3).filter(|d| d.as_str() != "-").cloned();
    if let Some(d) = &dir {
        std::fs::create_dir_all(d).unwrap();
    }
    let threads: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(1);
    let select = a.get(5).cloned().unwrap_or_else(|| "s1".to_owned());
    let picked: Vec<usize> = if let Some(n) = select.strip_prefix('s').and_then(|n| n.parse::<usize>().ok()) {
        (0..cs.len()).filter(|i| i % n == 0).collect()
    } else {
        let want: std::collections::HashSet<String> =
            std::fs::read_to_string(&select).unwrap().lines().map(|l| l.trim().to_owned()).collect();
        (0..cs.len()).filter(|&i| want.contains(&hash16(cs[i]))).collect()
    };
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&i) = picked.get(k) else { break };
                    let c = cs[i];
                    let h = hash16(c);
                    let r = std::panic::catch_unwind(|| larp_shader::emit::translate(c));
                    let row = match r {
                        Ok(Ok(t)) => {
                            if let Some(d) = &dir {
                                std::fs::write(format!("{d}/{i:05}.dxil"), &t.dxil).unwrap();
                            }
                            let words = t
                                .user_data
                                .iter()
                                .filter(|u| u.root == larp_shader::RootType::Other(larp_shader::emit::USER_TABLE_WORD))
                                .count();
                            let tables = t.root_srvs.contains(&larp_shader::emit::SLOT_TABLES);
                            // Root signature dwords of the stage: user data, 2 a root view, 1 the
                            // lists' table (`t<SLOT_TABLES>` is bound through a descriptor table).
                            let views = t.root_cbvs.len() + t.root_srvs.len() + t.root_uavs.len();
                            let cost = t.user_data_dwords() as usize + 2 * views - usize::from(tables);
                            format!(
                                "{i},{h},{:?},{},{words},{},{},{cost},",
                                t.stage,
                                t.user_data_dwords(),
                                u8::from(tables),
                                t.dxil.len()
                            )
                        }
                        Ok(Err(e)) => format!("{i},{h},,0,0,0,0,0,{}", e.to_string().replace([',', '\n'], ";")),
                        Err(_) => format!("{i},{h},,0,0,0,0,0,panic"),
                    };
                    rows.lock().unwrap().push((i, row));
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort();
    let mut f = std::fs::File::create(&a[2]).unwrap();
    writeln!(f, "i,hash,stage,user_dwords,table_words,tables_bound,dxil,root_cost,error").unwrap();
    for (_, r) in rows {
        writeln!(f, "{r}").unwrap();
    }
    eprintln!("{} containers in {:.1} s", picked.len(), t0.elapsed().as_secs_f64());
}
