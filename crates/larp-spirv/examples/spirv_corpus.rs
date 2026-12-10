//! spirv_corpus <created-shaders.bin> <out-dir>
//! Runs the SPIR-V emitter (`larp_spirv`) over every compute program in larp's
//! created-shaders.bin and prints one TSV row per compute program: index, wave64, GFX10
//! instructions, result (ok or the reason), SPIR-V function instructions, module words, direct
//! accesses, LDS accesses, subgroup ops, native f16 ops, blocks, loops, values crossing blocks,
//! approximations, ignored mode writes, typed accesses, image ops, and the validator's verdict.
//!
//! Environment: `SPIRV_THREADS` (default 1); `SPIRV_VAL=<spirv-val>` validates each module
//! (`--target-env vulkan1.3`) as it is made; `SPIRV_KEEP=1` keeps `<out-dir>/<index>.spv` (by
//! default each file is deleted once validated); `SPIRV_ONLY=i,j,..` limits the run;
//! `SPIRV_SHOW=1` prints the instructions around each refusal.
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    assert!(bytes.starts_with(b"VICPSHD1"));
    let out = std::path::PathBuf::from(&a[2]);
    std::fs::create_dir_all(&out).unwrap();
    // A Vulkan host runs console waves of 32 in subgroups of 32.
    larp_shader::emit::set_host_max_wave(32);
    larp_spirv::set_scaffold_model(std::env::var("SPIRV_MODEL").is_ok_and(|v| v == "1"));
    let mut containers = Vec::new();
    let mut o = 8;
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        containers.push(&bytes[o + 4..o + 4 + n]);
        o += 4 + n;
    }
    let only: Option<Vec<usize>> = std::env::var("SPIRV_ONLY")
        .ok()
        .map(|s| s.split(',').filter_map(|x| x.parse().ok()).collect());
    let threads: usize = std::env::var("SPIRV_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let val = std::env::var("SPIRV_VAL").ok();
    let keep = std::env::var("SPIRV_KEEP").is_ok();
    let show = std::env::var("SPIRV_SHOW").is_ok();
    let next = AtomicUsize::new(0);
    let rows: Mutex<Vec<(usize, String, Option<String>, bool)>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(container) = containers.get(i) else {
                        break;
                    };
                    if only.as_ref().is_some_and(|o| !o.contains(&i)) {
                        continue;
                    }
                    if let Some(r) = one(i, container, &out, val.as_deref(), keep, show) {
                        rows.lock().unwrap().push(r);
                    }
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by_key(|r| r.0);
    println!(
        "index\twave64\tgfx10\tresult\tspirv\twords\tdirect\tlds\tsubgroup\tf16\tblocks\tloops\tcrossing\tapprox\tmode\ttyped\timage\tval"
    );
    let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
    let (mut total, mut ok, mut valid, mut invalid) = (0usize, 0usize, 0usize, 0usize);
    for (_, row, why, v) in &rows {
        println!("{row}");
        total += 1;
        match why {
            Some(w) => *reasons.entry(w.clone()).or_default() += 1,
            None => {
                ok += 1;
                if *v {
                    valid += 1;
                } else if val.is_some() {
                    invalid += 1;
                }
            }
        }
    }
    eprintln!(
        "compute programs: {total}, translated: {ok}, spirv-val passed: {valid}, failed: {invalid}"
    );
    let mut r: Vec<_> = reasons.into_iter().collect();
    r.sort_by_key(|x| std::cmp::Reverse(x.1));
    for (why, n) in r {
        eprintln!("{n:6} {why}");
    }
}

/// One container's row: (index, TSV row, the refusal, validated).
fn one(
    i: usize,
    container: &[u8],
    out: &std::path::Path,
    val: Option<&str>,
    keep: bool,
    show: bool,
) -> Option<(usize, String, Option<String>, bool)> {
    let c = larp_shader::Container::parse(container).ok()?;
    let dxil = c.part(larp_shader::FourCC::DXIL)?;
    let programs = larp_shader::native_programs(dxil.data).ok()?;
    let native = programs
        .into_iter()
        .find(|p| p.stage == larp_shader::HwStage::Cs)?;
    let gfx10 = larp_shader::gfx10::decode(&native.code).map_or(0, |l| l.len());
    let w64 = native.wave64 as u8;
    match std::panic::catch_unwind(|| larp_spirv::compute_program(&native)) {
        Ok(Ok(s)) => {
            let path = out.join(format!("{i}.spv"));
            std::fs::write(&path, s.bytes()).unwrap();
            let verdict = match val {
                Some(tool) => {
                    let r = std::process::Command::new(tool)
                        .args(["--target-env", "vulkan1.3"])
                        .arg(&path)
                        .output()
                        .map(|o| {
                            (
                                o.status.success(),
                                String::from_utf8_lossy(&o.stderr).into_owned(),
                            )
                        });
                    match r {
                        Ok((true, _)) => "pass".to_string(),
                        Ok((false, e)) => {
                            eprintln!(
                                "{i}: spirv-val: {}",
                                e.lines().take(3).collect::<Vec<_>>().join(" | ")
                            );
                            "FAIL".to_string()
                        }
                        Err(e) => format!("no-validator({e})"),
                    }
                }
                None => "-".to_string(),
            };
            if !keep && val.is_some() && verdict == "pass" {
                let _ = std::fs::remove_file(&path);
            }
            let t = &s.stats;
            let row = format!(
                "{i}\t{w64}\t{gfx10}\tok\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{verdict}",
                t.spirv_function_insts,
                s.words.len(),
                t.direct_accesses,
                t.lds_accesses,
                t.subgroup_ops,
                t.native_f16,
                t.blocks,
                t.loops,
                t.crossing_values,
                t.approximations,
                t.mode_writes,
                t.typed_accesses,
                t.image_ops,
            );
            Some((i, row, None, verdict == "pass"))
        }
        Ok(Err(e)) => {
            let (why, at) = match &e {
                larp_shader::ShaderError::Unsupported { what, offset } => {
                    (what.to_string(), *offset)
                }
                other => (other.to_string(), 0),
            };
            if show {
                let list = larp_shader::gfx10::decode(&native.code).unwrap_or_default();
                let k = list.iter().position(|x| x.offset >= at).unwrap_or(0);
                let mut text = format!("{i}: {why}\n");
                for x in &list[k.saturating_sub(4)..(k + 3).min(list.len())] {
                    text += &format!(
                        "  {}{:#06x} {}\n",
                        if x.offset == at { ">" } else { " " },
                        x.offset,
                        x.text(native.wave64)
                    );
                }
                eprint!("{text}");
            }
            Some((
                i,
                format!("{i}\t{w64}\t{gfx10}\t{why}\t{at:#x}"),
                Some(why),
                false,
            ))
        }
        Err(_) => Some((
            i,
            format!("{i}\t{w64}\t{gfx10}\tpanic"),
            Some("panic".into()),
            false,
        )),
    }
}
