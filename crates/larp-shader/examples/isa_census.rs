// SPDX-License-Identifier: GPL-3.0-or-later
//! Console instruction mix per native program of a `created-shaders.bin`.
//!
//! `cargo run --release -p larp-shader --example isa_census -- <created-shaders.bin> > census.tsv`
//!
//! Reads the `created-shaders.bin` larp keeps beside its compiled pipelines
//! (the `VICPSHD1` tag, then `u32` length-prefixed containers), decodes every native
//! GFX10 program of every container and prints one TSV row per program:
//! the container's BLAKE3 prefix, stage, wave size, VGPR count, instruction
//! counts by class (scheduling instructions such as `s_waitcnt` and `s_nop`
//! counted apart, in the last column) and a few opcode families of interest.
//! The 60 most common opcodes and the number of containers or programs that
//! failed to parse go to stderr. Nothing is written besides those two streams.

use larp_shader::gfx10::{self, Encoding};
use std::collections::BTreeMap;

const COLUMNS: [&str; 15] = [
    "total",
    "salu",
    "smem",
    "valu",
    "vmem",
    "ds",
    "exp",
    "mul_legacy",
    "readfirstlane",
    "saveexec",
    "cndmask",
    "branch",
    "buf_load",
    "img",
    "s_load",
];

fn is_sched(name: &str) -> bool {
    name.starts_with("s_waitcnt")
        || name == "s_nop"
        || name.starts_with("s_inst_prefetch")
        || name.starts_with("s_clause")
        || name.starts_with("s_delay")
}

fn main() {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: isa_census <created-shaders.bin>");
        std::process::exit(2);
    };
    let data = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    println!("hash\tstage\twave64\tvgprs\t{}\tsched", COLUMNS.join("\t"));
    let mut fails = 0u64;
    let mut names: BTreeMap<String, u64> = BTreeMap::new();
    let mut at = 8;
    while at + 4 <= data.len() {
        let n = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        at += 4;
        let Some(c) = data.get(at..at + n) else {
            fails += 1;
            break;
        };
        at += n;
        let hash = &blake3::hash(c).to_hex()[..16];
        let Ok(cont) = larp_shader::Container::parse(c) else {
            fails += 1;
            continue;
        };
        let Some(part) = cont.part(larp_shader::FourCC::DXIL) else {
            fails += 1;
            continue;
        };
        let Ok(progs) = larp_shader::native::native_programs(part.data) else {
            fails += 1;
            continue;
        };
        for p in progs {
            let Ok(insts) = gfx10::decode(&p.code) else {
                fails += 1;
                continue;
            };
            let mut k = [0u64; COLUMNS.len()];
            let mut sched = 0u64;
            for i in &insts {
                let nm = i.name().unwrap_or("?");
                *names.entry(nm.to_string()).or_default() += 1;
                if is_sched(nm) {
                    sched += 1;
                    continue;
                }
                k[0] += 1;
                let class = match i.encoding {
                    Encoding::Sop2
                    | Encoding::Sopk
                    | Encoding::Sop1
                    | Encoding::Sopc
                    | Encoding::Sopp => 1,
                    Encoding::Smem => 2,
                    Encoding::Vop2
                    | Encoding::Vop1
                    | Encoding::Vopc
                    | Encoding::Vop3
                    | Encoding::Vop3p
                    | Encoding::Vintrp => 3,
                    Encoding::Ds => 5,
                    Encoding::Exp => 6,
                    _ => 4,
                };
                k[class] += 1;
                let families = [
                    nm.contains("legacy"),
                    nm.starts_with("v_readfirstlane"),
                    nm.contains("saveexec"),
                    nm.starts_with("v_cndmask"),
                    nm.starts_with("s_cbranch") || nm == "s_branch",
                    nm.starts_with("buffer_load")
                        || nm.starts_with("tbuffer_load")
                        || nm.starts_with("global_load"),
                    nm.starts_with("image_"),
                    nm.starts_with("s_load") || nm.starts_with("s_buffer_load"),
                ];
                for (j, hit) in families.into_iter().enumerate() {
                    k[7 + j] += u64::from(hit);
                }
            }
            let counts: Vec<String> = k.iter().map(u64::to_string).collect();
            println!(
                "{hash}\t{:?}\t{}\t{}\t{}\t{sched}",
                p.stage,
                u8::from(p.wave64),
                p.vgprs,
                counts.join("\t")
            );
        }
    }
    eprintln!("fails {fails}");
    let mut v: Vec<_> = names.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    for (n, c) in v.iter().take(60) {
        eprintln!("{c}\t{n}");
    }
}
