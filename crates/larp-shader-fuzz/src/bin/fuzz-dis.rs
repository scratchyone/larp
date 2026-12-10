//! fuzz-dis <containers> <index> : SP3 text of one container's programs, with
//! its native metadata (a debugging aid for generated programs).
use larp_shader_fuzz::{corpus, profile};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let all = corpus::load(std::path::Path::new(&a[1])).expect("read");
    let i: usize = a[2].parse().unwrap();
    for p in profile::programs_of(&all[i]).expect("programs") {
        println!("; {:?} wave64={} vgprs={}", p.stage, p.wave64, p.vgprs);
        for l in &p.layout {
            println!("; layout {l:?}");
        }
        for u in &p.used {
            println!("; used {u:?}");
        }
        println!("; io {:?}", p.io);
        for inst in larp_shader::gfx10::decode(&p.patched_code()).expect("decode") {
            println!("{:5x}: {}", inst.offset, inst.text(p.wave64));
        }
    }
}
