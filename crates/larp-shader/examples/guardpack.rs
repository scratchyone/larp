//! guardpack: card-guarded variants (`emit::spec::with_guards`) of title programs as a
//! shader-replace folder (`larp-gpu` `shader_replace`), offline.
//!
//! guardpack <created-shaders.bin> <keys.tsv> <out-dir>
//!   keys.tsv: `<hash16>\t<slot>,<dword>,<byte>,<value>;...`, one line per key, tried in that
//!   order. For each program: `<hash>.<stage>.dxil` (the 1,000,000-slot view heap) and
//!   `heap-2097152/<hash>.<stage>.dxil` (the wide heap), made as an NVIDIA host translates
//!   (32-lane waves, native 16-bit, hardware f16 RTZ), only when a copy is kept; and a line per
//!   program and heap on stdout with the paths' sizes. Plain translations go to
//!   `<out-dir>-plain/<heap>/`, to compare with a host's own (`LARP_SHADER_SAVE`).
use std::collections::HashMap;
use std::path::Path;

use larp_shader::emit::spec::{self, Guard};

fn containers(bytes: &[u8]) -> HashMap<String, &[u8]> {
    assert!(bytes.starts_with(b"VICPSHD1"));
    let (mut o, mut cs) = (8, HashMap::new());
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        let c = &bytes[o..o + n];
        cs.insert(blake3::hash(c).to_hex()[..16].to_owned(), c);
        o += n;
    }
    cs
}

fn keys(text: &str) -> Vec<(String, Vec<Vec<Guard>>)> {
    let mut by: Vec<(String, Vec<Vec<Guard>>)> = Vec::new();
    for l in text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
        let (h, rest) = l.split_once('\t').expect("<hash>\\t<dwords>");
        let g: Vec<Guard> = rest
            .split(';')
            .filter(|x| !x.is_empty())
            .map(|x| {
                let v: Vec<u32> = x
                    .split(',')
                    .map(|n| n.strip_prefix("0x").map_or_else(|| n.parse().unwrap(), |h| u32::from_str_radix(h, 16).unwrap()))
                    .collect();
                (v[0] as u8, v[1], v[2], v[3])
            })
            .collect();
        match by.iter_mut().find(|x| x.0 == h) {
            Some(x) => x.1.push(g),
            None => by.push((h.to_owned(), vec![g])),
        }
    }
    by
}

/// `descriptor/host.rs`: `title_end`, 2 + SINGLES (1 << 17) + STAGED (1 << 18) slots below the
/// heap's size.
fn title_end(size: u32) -> u32 {
    size - (2 + (1 << 17) + (1 << 18))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    let cs = containers(&bytes);
    let by = keys(&std::fs::read_to_string(&a[2]).unwrap());
    let out = Path::new(&a[3]);
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    larp_shader::emit::set_host_nvidia(true);
    println!("hash,heap,stage,keys,plain,test,taken,applied,plain_dxil,dxil");
    for (heap, dir) in [(1_000_000u32, out.to_path_buf()), (1 << 21, out.join("heap-2097152"))] {
        larp_shader::emit::set_view_heap_limit(heap - 1);
        larp_shader::emit::set_view_title_limit(title_end(heap));
        let plain_dir = Path::new(&format!("{}-plain", out.display())).join(heap.to_string());
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&plain_dir).unwrap();
        for (h, keys) in &by {
            let Some(&c) = cs.get(h) else {
                println!("{h},{heap},not in the corpus");
                continue;
            };
            let plain = match larp_shader::emit::translate(c) {
                Ok(p) => p,
                Err(e) => {
                    println!("{h},{heap},plain does not translate: {e}");
                    continue;
                }
            };
            let stage = match format!("{:?}", plain.stage).as_str() {
                "Vs" => "vertex",
                "Ps" => "pixel",
                "Cs" => "compute",
                "Ms" => "mesh",
                s => panic!("stage {s}"),
            };
            std::fs::write(plain_dir.join(format!("{h}.{stage}.dxil")), &plain.dxil).unwrap();
            let g = spec::with_guards(keys, || larp_shader::emit::translate(c));
            let p = spec::last_paths();
            let (Ok(g), Some(p)) = (g, p) else {
                println!("{h},{heap},{stage},{},not guarded", keys.len());
                continue;
            };
            let taken: Vec<String> = p.taken.iter().map(|t| t.map_or("-".to_owned(), |n| n.to_string())).collect();
            println!(
                "{h},{heap},{stage},{},{},{},{},{},{},{}",
                keys.len(),
                p.fallback,
                p.test,
                taken.join("/"),
                u8::from(p.applied),
                plain.dxil.len(),
                g.dxil.len()
            );
            if p.applied {
                std::fs::write(dir.join(format!("{h}.{stage}.dxil")), &g.dxil).unwrap();
            }
        }
    }
}
