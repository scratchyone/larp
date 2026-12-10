//! fuzz-census <containers> <out.tsv>: larp's verdict on every program of
//! the containers (the same stages as `check::translate_native`), tallied by
//! stage and reason. Counts only: what the generator's refusals compare to.
use std::collections::BTreeMap;

use larp_shader_fuzz::check::translate_native;
use larp_shader_fuzz::{corpus, profile};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let all = corpus::load(std::path::Path::new(&a[1])).expect("read");
    larp_shader::emit::set_host_max_wave(32);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let tally = std::sync::Mutex::new(BTreeMap::<String, u64>::new());
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                larp_shader::emit::set_host_max_wave(32);
                let mut mine = BTreeMap::<String, u64>::new();
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(c) = all.get(i) else { break };
                    let Ok(ps) = profile::programs_of(c) else { continue };
                    for p in ps.iter().filter(|p| matches!(p.stage, larp_shader::HwStage::Cs)) {
                        *mine.entry(format!("{}\t{}", profile::stage_name(p), translate_native(p).key())).or_default() += 1;
                    }
                }
                let mut t = tally.lock().unwrap();
                for (k, v) in mine {
                    *t.entry(k).or_default() += v;
                }
            });
        }
    });
    let t = tally.into_inner().unwrap();
    let text: String = t.iter().map(|(k, v)| format!("{v}\t{k}\n")).collect();
    std::fs::write(&a[2], &text).unwrap();
    print!("{text}");
}
