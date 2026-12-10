//! V5: DIR → SPIR-V on the synthetic programs (no game data). Every program the emitter
//! takes must pass `spirv-val --target-env vulkan1.3` (when spirv-val is on PATH).

mod programs;

use larp_decomp::emit_spirv::{ComputeSetup, Options, emit_compute};
use larp_decomp::lift::{LiftInput, lift};

fn setup() -> ComputeSetup {
    ComputeSetup { threads: [32, 1, 1], user_sgprs: 16, group_ids: [None; 3], thread_id_vgprs: 0, lds_bytes: 4096, initialized_sgprs: 16, synthetic: true }
}

fn emit(name: &str, words: &[u32]) -> Result<Vec<u32>, String> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = larp_shader::ir::build(&code, false, 32).map_err(|e| e.to_string())?;
    let st = larp_shader::structure::structure(&p).map_err(|e| e.to_string())?;
    let l = lift(&LiftInput { program: &p, structured: &st, native: None, io: None, resources: None }).map_err(|e| e.to_string())?;
    let s = emit_compute(&l.function, setup(), Options::default()).map_err(|e| e.to_string())?;
    eprintln!("{name}: {} insts, {} blocks, {} phis, {} NoContraction, rules {:?}", s.stats.insts, s.stats.blocks, s.stats.phis, s.stats.no_contraction, s.stats.rules);
    Ok(s.words)
}

fn validate(name: &str, words: &[u32]) {
    let dir = std::env::var("SPV_OUT").unwrap_or_else(|_| std::env::temp_dir().to_string_lossy().into_owned());
    let path = format!("{dir}/v5_{name}.spv");
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&path, bytes).unwrap();
    match std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.3", &path]).output() {
        Ok(o) => assert!(o.status.success(), "{name}: spirv-val: {}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)),
        Err(_) => eprintln!("spirv-val not found; {name} not validated"),
    }
}

#[test]
fn synthetic_programs_emit_valid_spirv() {
    let all: &[(&str, &[u32])] = &[
        ("divergent_if", programs::DIVERGENT_IF),
        ("divergent_loop", programs::DIVERGENT_LOOP),
        ("f16_pack", programs::F16_PACK),
        ("halves", programs::HALVES),
        ("if_else", programs::IF_ELSE),
        ("lanes", programs::LANES),
        ("pairs64", programs::PAIRS64),
        ("reduce", programs::REDUCE),
        ("scalar_if_else", programs::SCALAR_IF_ELSE),
        ("scalar_in_divergent", programs::SCALAR_IN_DIVERGENT),
        ("scalar_out_of_loop", programs::SCALAR_OUT_OF_LOOP),
        ("uniform_loop", programs::UNIFORM_LOOP),
    ];
    let mut ok = 0;
    for (name, w) in all {
        match emit(name, w) {
            Ok(words) => {
                validate(name, &words);
                ok += 1;
            }
            Err(e) => eprintln!("{name}: refused: {e}"),
        }
    }
    eprintln!("{ok}/{} emitted and valid", all.len());
    assert!(ok >= 8, "only {ok} programs emitted");
}
