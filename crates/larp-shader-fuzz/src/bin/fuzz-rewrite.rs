// SPDX-License-Identifier: GPL-3.0-or-later
//! fuzz-rewrite <created-shaders.bin | dir of containers>
//! Re-writes each container's native programs with `container::try_write`
//! (signatures and PSV0 settings taken from the container) and compares
//! `translate` of the original and of the re-written container. Prints
//! counts only, never data.
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_shader::{Container, FourCC};
use larp_shader_fuzz::container::{Signatures, try_write};
use larp_shader_fuzz::corpus;

fn classify(c: &[u8]) -> &'static str {
    let Ok(parsed) = Container::parse(c) else {
        return "skipped/not a container";
    };
    let Some(dxil) = parsed.part(FourCC::DXIL) else {
        return "skipped/no DXIL part";
    };
    let Ok(programs) = larp_shader::native_programs(dxil.data) else {
        return "skipped/native payload unreadable";
    };
    if programs.is_empty() {
        return "skipped/no native program";
    }
    let Ok(sig) = Signatures::from_container(c) else {
        return "failed/signatures unreadable";
    };
    let new = match try_write(&programs, &sig) {
        Ok(new) => new,
        Err(_) => return "failed/write refused",
    };
    let Ok(back) = larp_shader::native_programs(
        Container::parse(&new)
            .unwrap()
            .part(FourCC::DXIL)
            .unwrap()
            .data,
    ) else {
        return "failed/re-written payload unreadable";
    };
    if back != programs {
        return "failed/re-written programs differ";
    }
    let a = larp_shader::emit::translate(c);
    let b = larp_shader::emit::translate(&new);
    let rules = larp_shader::emit::rules_for(c) != larp_shader::emit::rules_for(&new);
    match (a, b) {
        (Err(_), Err(_)) => "same/both fail to translate",
        (Ok(_), Err(_)) if rules => "different/rewrite fails (original has hash rules)",
        (Ok(_), Err(_)) => "different/rewrite fails",
        (Err(_), Ok(_)) if rules => "different/only rewrite translates (original has hash rules)",
        (Err(_), Ok(_)) => "different/only rewrite translates",
        (Ok(x), Ok(y)) if x == y => "identical",
        (Ok(x), Ok(y)) => match (x.dxil == y.dxil, rules) {
            (_, true) => "different/output (original has hash rules)",
            (true, false) => "different/binding info only",
            (false, false) => "different/dxil",
        },
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let all = corpus::load(std::path::Path::new(&a[1])).expect("read corpus");
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let next = AtomicUsize::new(0);
    let total = Mutex::new(BTreeMap::<&'static str, u64>::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut mine = BTreeMap::<&'static str, u64>::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(c) = all.get(i) else { break };
                    let k = std::panic::catch_unwind(|| classify(c)).unwrap_or("failed/panic");
                    *mine.entry(k).or_default() += 1;
                }
                let mut t = total.lock().unwrap();
                for (k, v) in mine {
                    *t.entry(k).or_default() += v;
                }
            });
        }
    });
    println!("{} containers", all.len());
    for (k, v) in total.into_inner().unwrap() {
        println!("{v}\t{k}");
    }
}
