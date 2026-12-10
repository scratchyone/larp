//! uniform_ab <created-shaders.bin> <hashes.txt> <out-dir> (HOME-3141; replace_ab from HOME-3057)
//! For every container of the corpus whose hash (first 16 hex digits of its BLAKE3) is listed
//! in hashes.txt (one per line), writes `<hash>.translated.dxil` (today's translation with a
//! 5070 Ti host's settings, as larp-gpu's host.rs sets them) and a row of `rows.csv`:
//! hash, corpus index, stage, container bytes, dxil bytes, translation ms, error.
//! With REPLACE_AB_CONTAINERS=1 the containers themselves are written as `<hash>.bin` too
//! (title data: keep them on the machine that runs this).
use std::collections::HashSet;
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).expect("read corpus");
    assert!(bytes.starts_with(b"VICPSHD1"), "not a created-shaders.bin");
    let want: HashSet<String> = std::fs::read_to_string(&a[2])
        .expect("read hashes")
        .lines()
        .map(|l| l.trim().to_ascii_lowercase())
        .filter(|l| l.len() == 16)
        .collect();
    let out = std::path::PathBuf::from(&a[3]);
    std::fs::create_dir_all(&out).unwrap();
    let keep = std::env::var("REPLACE_AB_CONTAINERS").is_ok_and(|v| v == "1");
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_host_nvidia(true);
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(606_782);
    let mut csv = std::fs::File::create(out.join("rows.csv")).unwrap();
    writeln!(csv, "hash,index,stage,container_bytes,dxil_bytes,ms,error").unwrap();
    let mut seen = HashSet::new();
    let (mut o, mut i) = (8, 0usize);
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        let c = &bytes[o..o + n];
        o += n;
        let h = blake3::hash(c);
        let hex: String = h.as_bytes()[..8].iter().map(|b| format!("{b:02x}")).collect();
        i += 1;
        if !want.contains(&hex) || !seen.insert(hex.clone()) {
            continue;
        }
        if keep {
            std::fs::write(out.join(format!("{hex}.bin")), c).unwrap();
        }
        let t = std::time::Instant::now();
        let r = std::panic::catch_unwind(|| larp_shader::emit::translate(c));
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let row = match r {
            Ok(Ok(s)) => {
                std::fs::write(out.join(format!("{hex}.translated.dxil")), &s.dxil).unwrap();
                format!("{hex},{},{:?},{},{},{ms:.1},", i - 1, s.stage, c.len(), s.dxil.len())
            }
            Ok(Err(e)) => format!("{hex},{},,{},0,{ms:.1},{}", i - 1, c.len(), e.to_string().replace([',', '\n'], ";")),
            Err(_) => format!("{hex},{},,{},0,{ms:.1},panic", i - 1, c.len()),
        };
        writeln!(csv, "{row}").unwrap();
    }
    for h in want.difference(&seen) {
        writeln!(csv, "{h},,,0,0,0,not in corpus").unwrap();
    }
}
