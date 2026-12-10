// SPDX-License-Identifier: GPL-3.0-or-later
//! fuzz-profile <created-shaders.bin | dir of containers> <out.profile>
//! Measures shape statistics (counts only) of every console program.
use larp_shader_fuzz::{corpus, profile};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let all = corpus::load(std::path::Path::new(&a[1])).expect("read corpus");
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let total = std::sync::Mutex::new(profile::Profile::default());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut mine = profile::Profile::default();
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(c) = all.get(i) else { break };
                    match std::panic::catch_unwind(|| profile::measure(c)) {
                        Ok(p) => mine.merge(&p),
                        Err(_) => mine.add("error/panic", 1),
                    }
                }
                total.lock().unwrap().merge(&mine);
            });
        }
    });
    let p = total.into_inner().unwrap();
    std::fs::write(&a[2], p.to_text()).expect("write profile");
    eprintln!("{} containers, {} keys", all.len(), p.counts.len());
}
