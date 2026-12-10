//! certdump <created-shaders.bin> <outdir> <i,j,...>
//!
//! Writes the reference and the lifted candidate container of each listed
//! container (`<i>.ref.dxil`, `<i>.cand.dxil`) for local diffing on the
//! machine that holds the dump. Settings as the census.
use larp_decomp::check::{LiftEmit, Pipeline};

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
    larp_shader::emit::set_view_heap_limit(999_999);
    larp_shader::emit::set_view_title_limit(606_782);
    std::fs::create_dir_all(&a[2]).unwrap();
    for i in a[3].split(',').filter_map(|x| x.parse::<usize>().ok()) {
        let r = larp_shader::emit::translate(cs[i]);
        let Ok(r) = r else { continue };
        match LiftEmit.make(cs[i]) {
            Ok(m) => {
                std::fs::write(format!("{}/{i}.ref.dxil", a[2]), &r.dxil).unwrap();
                std::fs::write(format!("{}/{i}.cand.dxil", a[2]), &m.shader.dxil).unwrap();
            }
            Err(e) => eprintln!("{i}: {e}"),
        }
    }
}
