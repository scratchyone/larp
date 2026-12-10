//! earlyz <created-shaders.bin> <hashes> <out.tsv> [dxil-out-dir]
//! For the pixel programs in larp's created-shaders.bin whose short hash
//! (the first 16 hex digits of the container's blake3, as the GPU profile
//! names them) is in `hashes` (comma separated, or `all`): the console's
//! DB_SHADER_CONTROL and the translation with windy's
//! host settings (written to `dxil-out-dir` as `<hash>.dxil` for
//! `dxc -dumpbin`, which shows its discards, stores and early depth flag).
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let want: Option<Vec<String>> = (a[2] != "all").then(|| a[2].split(',').map(str::to_owned).collect());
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
    let dir = a.get(4).cloned();
    if let Some(d) = &dir {
        std::fs::create_dir_all(d).unwrap();
    }
    let mut f = std::fs::File::create(&a[3]).unwrap();
    writeln!(f, "hash\tindex\tdb_shader_control\tdxil_bytes\terror").unwrap();
    let mut seen = std::collections::HashSet::new();
    for (i, c) in cs.iter().enumerate() {
        let hash = blake3::hash(c).to_hex()[..16].to_owned();
        if want.as_ref().is_some_and(|w| !w.contains(&hash)) || !seen.insert(hash.clone()) {
            continue;
        }
        let Ok(container) = larp_shader::Container::parse(c) else {
            continue;
        };
        let Some(dxil) = container.part(larp_shader::FourCC::DXIL) else {
            continue;
        };
        let Ok(programs) = larp_shader::native_programs(dxil.data) else {
            continue;
        };
        let Some(db) = programs.iter().find_map(|p| match (&p.stage, &p.io) {
            (larp_shader::HwStage::Ps, larp_shader::native::StageIo::Ps { db_shader_control, .. }) => {
                Some(*db_shader_control)
            }
            _ => None,
        }) else {
            continue;
        };
        let r = std::panic::catch_unwind(|| larp_shader::emit::translate(c));
        let (n, err) = match r {
            Ok(Ok(h)) => {
                if let Some(d) = &dir {
                    std::fs::write(format!("{d}/{hash}.dxil"), &h.dxil).unwrap();
                }
                (h.dxil.len(), String::new())
            }
            Ok(Err(e)) => (0, e.to_string().replace(['\t', '\n'], " ")),
            Err(_) => (0, "panic".to_owned()),
        };
        writeln!(f, "{hash}\t{i}\t{db:#x}\t{n}\t{err}").unwrap();
    }
}
