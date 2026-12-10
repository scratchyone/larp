//! fuzz-grep <containers> <substring> [max] [context]: SP3 context around
//! instructions whose text contains `substring` (a local debugging aid; it
//! prints code, so never redirect its output anywhere shared).
use larp_shader_fuzz::{corpus, profile};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let all = corpus::load(std::path::Path::new(&a[1])).expect("read");
    let max: usize = a.get(3).and_then(|x| x.parse().ok()).unwrap_or(3);
    let ctx: usize = a.get(4).and_then(|x| x.parse().ok()).unwrap_or(6);
    let mut hits = 0;
    'outer: for (i, c) in all.iter().enumerate() {
        let Ok(ps) = profile::programs_of(c) else { continue };
        for p in ps {
            let Ok(insts) = larp_shader::gfx10::decode(&p.patched_code()) else { continue };
            let text: Vec<String> = insts.iter().map(|x| format!("{:5x}: {}", x.offset, x.text(p.wave64))).collect();
            for (j, t) in text.iter().enumerate() {
                if t.contains(&a[2]) {
                    println!("== container {i} {:?} wave64={}", p.stage, p.wave64);
                    for l in &text[j.saturating_sub(ctx)..(j + ctx + 1).min(text.len())] {
                        println!("{l}");
                    }
                    hits += 1;
                    if hits >= max {
                        break 'outer;
                    }
                    break;
                }
            }
        }
    }
}
