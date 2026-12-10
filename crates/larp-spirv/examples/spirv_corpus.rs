//! spirv_corpus <created-shaders.bin> <out-dir>
//! Runs the SPIR-V emitter (`larp_spirv`) over every compute program in larp's
//! created-shaders.bin. Writes `<out-dir>/<index>.spv` for each one that translates and prints
//! one TSV row per compute program: index, wave64, GFX10 instructions, result (ok or the
//! reason), SPIR-V function instructions, direct accesses, LDS accesses, subgroup ops, native f16
//! ops, blocks, loops, values crossing blocks, approximations, ignored mode writes.
use std::collections::BTreeMap;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let out = std::path::PathBuf::from(&a[2]);
    std::fs::create_dir_all(&out).unwrap();
    // A Vulkan host runs console waves of 32 in subgroups of 32.
    larp_shader::emit::set_host_max_wave(32);
    let mut o = 8;
    let mut index = 0usize;
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let (mut total, mut ok) = (0usize, 0usize);
    println!(
        "index\twave64\tgfx10\tresult\tspirv\tdirect\tlds\tsubgroup\tf16\tblocks\tloops\tcrossing\tapprox\tmode"
    );
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        let container = &bytes[o + 4..o + 4 + n];
        o += 4 + n;
        index += 1;
        let i = index - 1;
        if let Ok(only) = std::env::var("SPIRV_ONLY")
            && !only.split(',').any(|x| x.parse() == Ok(i))
        {
            continue;
        }
        let Ok(c) = larp_shader::Container::parse(container) else {
            continue;
        };
        let Some(dxil) = c.part(larp_shader::FourCC::DXIL) else {
            continue;
        };
        let Ok(programs) = larp_shader::native_programs(dxil.data) else {
            continue;
        };
        let Some(native) = programs
            .into_iter()
            .find(|p| p.stage == larp_shader::HwStage::Cs)
        else {
            continue;
        };
        total += 1;
        let gfx10 = larp_shader::gfx10::decode(&native.code).map_or(0, |l| l.len());
        match larp_spirv::compute_program(&native) {
            Ok(s) => {
                ok += 1;
                std::fs::write(out.join(format!("{i}.spv")), s.bytes()).unwrap();
                let t = &s.stats;
                println!(
                    "{i}\t{}\t{gfx10}\tok\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    native.wave64 as u8,
                    t.spirv_function_insts,
                    t.direct_accesses,
                    t.lds_accesses,
                    t.subgroup_ops,
                    t.native_f16,
                    t.blocks,
                    t.loops,
                    t.crossing_values,
                    t.approximations,
                    t.ignored_mode_writes
                );
            }
            Err(e) => {
                let (why, at) = match &e {
                    larp_shader::ShaderError::Unsupported { what, offset } => {
                        (what.to_string(), *offset)
                    }
                    other => (other.to_string(), 0),
                };
                println!("{i}\t{}\t{gfx10}\t{why}\t{at:#x}", native.wave64 as u8);
                if std::env::var("SPIRV_SHOW").is_ok() {
                    let list = larp_shader::gfx10::decode(&native.code).unwrap_or_default();
                    let k = list.iter().position(|x| x.offset >= at).unwrap_or(0);
                    for x in &list[k.saturating_sub(4)..(k + 3).min(list.len())] {
                        eprintln!(
                            "  {}{:#06x} {}",
                            if x.offset == at { ">" } else { " " },
                            x.offset,
                            x.text(native.wave64)
                        );
                    }
                }
                *reasons.entry(why).or_default() += 1;
            }
        }
    }
    eprintln!("compute programs: {total}, translated: {ok}");
    let mut r: Vec<_> = reasons.into_iter().collect();
    r.sort_by_key(|x| std::cmp::Reverse(x.1));
    for (why, n) in r {
        eprintln!("{n:6} {why}");
    }
}
