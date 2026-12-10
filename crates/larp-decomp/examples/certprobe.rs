//! certprobe <created-shaders.bin> <i,j,...>
//!
//! Tier B replay (`cert`) of each listed container's lifted candidate
//! against its reference: one line per container, `i,ok|miss,ms,reason`.
//! Counts and reasons only. Settings as the census.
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
    for i in a[2].split(',').filter_map(|x| x.parse::<usize>().ok()) {
        match LiftEmit.make(cs[i]) {
            Ok(m) => {
                let t = std::time::Instant::now();
                let r = m.reference_module.replay(&m.candidate_module, 5000);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                match r {
                    Ok(s) => println!("{i},ok,{ms:.2},{} effects {} nodes {} bdd {} guards {} regions {} sites {} queries", s.effects, s.nodes, s.bdd_nodes, s.guards, s.regions, s.sites, s.queries),
                    Err(e) => println!("{i},miss,{ms:.2},{}", e.replace(',', ";")),
                }
            }
            Err(e) => println!("{i},nomake,0,{}", e.chars().take(80).collect::<String>().replace(',', ";")),
        }
    }
}
