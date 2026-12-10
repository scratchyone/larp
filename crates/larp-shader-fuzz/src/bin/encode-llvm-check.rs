// SPDX-License-Identifier: GPL-3.0-or-later
//! `encode-llvm-check <cases per opcode> <out dir>`
//! Writes random legal instances of every opcode larp decodes, encoded with
//! `encode`, for an independent cross-check with LLVM's disassembler
//! (scripts/encode_llvm_check.py): `<out>/cases.tsv` (id, encoding, form,
//! name, wave64, words, larp's text) and `<out>/llvm-w32.s`/`llvm-w64.s` (each case's dwords
//! under a `case_<id>` label, for llvm-mc -filetype=obj and llvm-objdump).
use std::fmt::Write as _;

use larp_shader::gfx10::{Dpp, Fields};
use larp_shader_fuzz::encode::{self, Rng};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let per: u32 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(64);
    let out = std::path::PathBuf::from(a.get(2).map_or("encode-llvm", String::as_str));
    std::fs::create_dir_all(&out).expect("out dir");
    let mut tsv = String::new();
    let mut not_rdna2 = String::new();
    let mut mc = [String::from(".text\n"), String::from(".text\n")];
    let (mut id, mut failed) = (0u32, 0u32);
    for &(enc, op, name) in encode::opcodes() {
        let shape = encode::shape(enc, name);
        if !shape.rdna2 {
            writeln!(not_rdna2, "{enc:?}\t{name}").unwrap();
        }
        let mut rng = Rng::new(0x5EED ^ u64::from(op) << 8 ^ enc as u64);
        for i in 0..per {
            let wave64 = i % 2 == 1;
            let f = if i == 0 {
                encode::template(enc, op, wave64).expect("template")
            } else {
                encode::random_fields(&shape, &mut rng, wave64)
            };
            let words = match encode::encode(enc, op, &f, wave64) {
                Ok(w) => w,
                Err(e) => {
                    failed += 1;
                    eprintln!("{enc:?} {name}: {e}");
                    continue;
                }
            };
            let form = match &f {
                Fields::Valu(v) => match (v.sdwa, v.dpp) {
                    (Some(_), _) => "sdwa",
                    (_, Some(Dpp::Row { .. })) => "dpp16",
                    (_, Some(Dpp::Lanes { .. })) => "dpp8",
                    _ => "plain",
                },
                _ => "plain",
            };
            let mut probe = words.clone();
            if matches!(name, "s_branch" | "s_call_b64") || name.starts_with("s_cbranch_") {
                probe[0] &= 0xFFFF_0000;
            }
            let text = encode::decode_one(&probe).map_or_else(|e| e, |i| i.text(wave64));
            let hex: Vec<String> = words.iter().map(|w| format!("{w:08x}")).collect();
            writeln!(
                tsv,
                "{id}\t{enc:?}\t{form}\t{name}\t{}\t{}\t{text}",
                u8::from(wave64),
                hex.join(" ")
            )
            .unwrap();
            let longs: Vec<String> = words.iter().map(|w| format!("0x{w:08x}")).collect();
            writeln!(
                mc[usize::from(wave64)],
                "case_{id}:\n.long {}",
                longs.join(",")
            )
            .unwrap();
            id += 1;
        }
    }
    std::fs::write(out.join("cases.tsv"), tsv).expect("write");
    std::fs::write(out.join("not_rdna2.tsv"), not_rdna2).expect("write");
    std::fs::write(out.join("llvm-w32.s"), &mc[0]).expect("write");
    std::fs::write(out.join("llvm-w64.s"), &mc[1]).expect("write");
    eprintln!(
        "{id} cases, {} opcodes, {failed} encode failures",
        encode::opcodes().len()
    );
}
