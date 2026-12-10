//! vk-blackwell-probe: what a Vulkan driver offers larp's flat-memory Vulkan path
//! (`docs/vulkan-unified-memory-rfc.md`), and what NVIDIA's compiler makes of the
//! translated compute programs.
//!
//! ```text
//! vk-blackwell-probe [--corpus <created-shaders.bin>] [--out <dir>] [--device <n>]
//!                    [--limit <n>] [--only <i,j,..>] [--caps-only] [--ir]
//! ```
//!
//! 1. Driver: version, the extensions, features and limits the RFC relies on
//!    (`VK_EXT_descriptor_heap`, `VK_EXT_map_memory_placed`, sparse residency, buffer device
//!    address, `requiredSubgroupSize` 32, float controls, compute derivatives, pipeline
//!    statistics) and the tensor-core queries (`VK_KHR_cooperative_matrix` shapes and
//!    component types, NVIDIA's flexible dimensions and cooperative vectors), plus live
//!    checks: a sparse device-address buffer's page size and a page bound into it, and a
//!    ReBAR allocation mapped at an address of the probe's choosing.
//! 2. Pipelines: every wave32 compute program in larp's `created-shaders.bin` (the console
//!    code larp keeps on this machine; default `C:\larp\cache\pipelines\created-shaders.bin`)
//!    translated by `larp-spirv` here, made into a pipeline with `requiredSubgroupSize` 32,
//!    and the driver's statistics read back: registers, spills, shared memory, and a
//!    theoretical occupancy from them, beside the console's own VGPR count and the DXIL
//!    translation's size.
//!
//! Writes `<out>/report.md` (caps and summary) and `<out>/pipelines.tsv` (one row per
//! program: corpus index, console and host numbers, every statistic). Nothing leaves the
//! machine; no shader code is written unless `--ir` asks for the driver's internal
//! representations (`<out>/ir/<index>.txt`).

mod caps;
mod compile;
mod raw;
mod reflect;

use larp_shader::native::StageIo;
use std::fmt::Write as _;
use std::path::PathBuf;

struct Args {
    corpus: PathBuf,
    out: PathBuf,
    device: Option<usize>,
    limit: usize,
    only: Option<Vec<usize>>,
    caps_only: bool,
    ir: bool,
    /// dxil-spirv's command-line converter: the DXIL translation is converted with it (as
    /// vkd3d-proton converts DXIL, `--bindless`) and compiled on the same device.
    dxil_spirv: Option<PathBuf>,
    /// Compile every `.spv` module of this directory instead of the corpus (statistics only).
    spv_dir: Option<PathBuf>,
    /// Translate with V5 (larp-decomp's lift + DIR → SPIR-V emitter) instead of larp-spirv.
    v5: bool,
    /// Write each V5 module and its dxil-spirv twin to <out>/spv (game-derived: stays on this machine).
    keep_spv: bool,
}

fn args() -> Result<Args, String> {
    let mut a = Args {
        corpus: PathBuf::from(r"C:\larp\cache\pipelines\created-shaders.bin"),
        out: PathBuf::from("vk-probe-out"),
        device: None,
        limit: usize::MAX,
        only: None,
        caps_only: false,
        ir: false,
        dxil_spirv: None,
        spv_dir: None,
        v5: false,
        keep_spv: false,
    };
    // Beside the probe, as the handoff ships it.
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(PathBuf::from))
    {
        for name in ["dxil-spirv.exe", "dxil-spirv"] {
            let p = dir.join(name);
            if p.is_file() {
                a.dxil_spirv = Some(p);
                break;
            }
        }
    }
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        let mut val = || it.next().ok_or(format!("{x} needs a value"));
        match x.as_str() {
            "--corpus" => a.corpus = PathBuf::from(val()?),
            "--out" => a.out = PathBuf::from(val()?),
            "--device" => a.device = Some(val()?.parse().map_err(|_| "--device: a number")?),
            "--limit" => a.limit = val()?.parse().map_err(|_| "--limit: a number")?,
            "--only" => {
                a.only = Some(
                    val()?
                        .split(',')
                        .filter_map(|s| s.trim().parse().ok())
                        .collect(),
                )
            }
            "--caps-only" => a.caps_only = true,
            "--ir" => a.ir = true,
            "--dxil-spirv" => a.dxil_spirv = Some(PathBuf::from(val()?)),
            "--no-dxil" => a.dxil_spirv = None,
            "--spv-dir" => a.spv_dir = Some(PathBuf::from(val()?)),
            "--v5" => a.v5 = true,
            "--keep-spv" => a.keep_spv = true,
            "-h" | "--help" => {
                println!(
                    "vk-blackwell-probe [--corpus <created-shaders.bin>] [--out <dir>] [--device <n>] [--limit <n>] [--only <i,j,..>] [--caps-only] [--ir] [--dxil-spirv <dxil-spirv.exe> | --no-dxil] [--spv-dir <dir>]"
                );
                std::process::exit(0);
            }
            _ => return Err(format!("unknown argument {x}")),
        }
    }
    Ok(a)
}

fn main() {
    let a = match args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(&a) {
        eprintln!("vk-blackwell-probe: {e}");
        std::process::exit(1);
    }
}

/// One program's row.
struct Row {
    index: usize,
    threads: u32,
    console_vgprs: u16,
    lds: u32,
    gfx10: usize,
    spirv_words: usize,
    dxil_bytes: Option<usize>,
    result: Result<compile::Compiled, String>,
    /// The DXIL translation through dxil-spirv, compiled on the same device.
    dxil: Option<Result<compile::Compiled, String>>,
}

fn run(a: &Args) -> Result<(), String> {
    std::fs::create_dir_all(&a.out).map_err(|e| format!("{}: {e}", a.out.display()))?;
    let started = std::time::Instant::now();
    let mut r = String::new();
    writeln!(r, "# vk-blackwell-probe report\n").ok();
    writeln!(r, "probe build: larp-spirv {}\n", env!("CARGO_PKG_VERSION")).ok();
    let probe = caps::probe(a.device, &mut r)?;
    print!("{r}");
    let report = a.out.join("report.md");
    let save =
        |r: &String| std::fs::write(&report, r).map_err(|e| format!("{}: {e}", report.display()));
    save(&r)?;
    if a.caps_only {
        caps::all_extensions(&probe, &mut r);
        return save(&r);
    }
    if let Some(dir) = &a.spv_dir {
        return spv_dir(&probe, dir, &a.out);
    }

    let bytes = std::fs::read(&a.corpus).map_err(|e| format!("{}: {e}", a.corpus.display()))?;
    if !bytes.starts_with(b"VICPSHD1") {
        return Err(format!("{}: not a created-shaders.bin", a.corpus.display()));
    }
    // A Vulkan host runs console waves of 32 in subgroups of 32. The DXIL translation beside
    // it uses windy's D3D12 host settings (NVIDIA, wave32, native 16-bit, f16 RTZ in hardware).
    larp_shader::emit::set_host_max_wave(32);
    larp_shader::emit::set_host_nvidia(probe.nvidia);
    larp_shader::emit::set_host_hw_f16_rtz(true);
    larp_shader::emit::set_host_native16(true);
    let mut containers = Vec::new();
    let mut o = 8;
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().expect("4 bytes")) as usize;
        if o + 4 + n > bytes.len() {
            break;
        }
        containers.push(&bytes[o + 4..o + 4 + n]);
        o += 4 + n;
    }
    let ir_dir = a.out.join("ir");
    if a.ir {
        std::fs::create_dir_all(&ir_dir).map_err(|e| e.to_string())?;
    }
    let mut rows = Vec::new();
    let mut refused: std::collections::BTreeMap<String, usize> = Default::default();
    let (mut wave32, mut wave64) = (0usize, 0usize);
    for (index, c) in containers.iter().enumerate() {
        if a.only.as_ref().is_some_and(|o| !o.contains(&index)) {
            continue;
        }
        if rows.len() >= a.limit {
            break;
        }
        let Ok(parsed) = larp_shader::Container::parse(c) else {
            continue;
        };
        let Some(dxil) = parsed.part(larp_shader::FourCC::DXIL) else {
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
        if native.wave64 {
            wave64 += 1;
            // V5 retargets wave64 programs to wave32 where T5 proves it exact.
            if !a.v5 {
                continue;
            }
        }
        wave32 += 1;
        let StageIo::Cs(cs) = &native.io else {
            continue;
        };
        let spirv = std::panic::catch_unwind(|| {
            if a.v5 {
                v5_program(c, &native)
            } else {
                larp_spirv::compute_program_with(&native, &probe.float_controls)
            }
        });
        let s = match spirv {
            Ok(Ok(s)) => s,
            Ok(Err(e)) => {
                let why = match e {
                    larp_shader::ShaderError::Unsupported { what, .. } => what.to_string(),
                    other => other.to_string(),
                };
                *refused.entry(why).or_default() += 1;
                continue;
            }
            Err(_) => {
                *refused.entry("translator panic".into()).or_default() += 1;
                continue;
            }
        };
        let dxil = std::panic::catch_unwind(|| larp_shader::emit::translate(c))
            .ok()
            .and_then(|r| r.ok())
            .map(|h| h.dxil);
        let dxil_bytes = dxil.as_ref().map(Vec::len);
        let dxil_compiled = match (&a.dxil_spirv, &dxil) {
            (Some(tool), Some(d)) => Some(
                convert(tool, &a.out, index, d)
                    .and_then(|w| {
                        if a.keep_spv {
                            keep(&a.out, &format!("{index}.dx.spv"), &w);
                        }
                        compile::compile(&probe, &w, s.local_size, None, false)
                    }),
            ),
            (Some(_), None) => Some(Err("no DXIL translation".into())),
            _ => None,
        };
        if a.keep_spv {
            keep(&a.out, &format!("{index}.v5.spv"), &s.words);
        }
        let push = 32 + 4 * u32::from(s.user_sgprs.max(1));
        let result = if push > probe.max_push_constants {
            Err(format!("{push} bytes of push constants"))
        } else {
            compile::compile(&probe, &s.words, s.local_size, Some(push), a.ir)
        };
        if let Ok(c) = &result
            && a.ir
            && !c.ir.is_empty()
        {
            let mut t = String::new();
            for (name, text) in &c.ir {
                writeln!(t, "==== {name}\n{text}").ok();
            }
            std::fs::write(ir_dir.join(format!("{index}.txt")), t).ok();
        }
        let row = Row {
            index,
            threads: s.local_size.iter().product(),
            console_vgprs: native.vgprs,
            lds: cs.lds_bytes(),
            gfx10: s.stats.gfx10_insts,
            spirv_words: s.words.len(),
            dxil_bytes,
            result,
            dxil: dxil_compiled,
        };
        let done = rows.len() + 1;
        if done % 50 == 0 {
            eprintln!(
                "{done} pipelines ({:.0} s)",
                started.elapsed().as_secs_f64()
            );
        }
        rows.push(row);
    }

    // ---- per-program table ---------------------------------------------
    let mut names: Vec<String> = Vec::new();
    for row in &rows {
        if let Ok(c) = &row.result {
            for s in &c.stats {
                if !names.contains(&s.name) {
                    names.push(s.name.clone());
                }
            }
        }
    }
    let sm = compile::BLACKWELL_CONSUMER;
    let mut tsv = String::from(
        "index\tthreads\tconsole_vgprs\tlds_bytes\tgfx10_insts\tspirv_words\tdxil_bytes\tresult\tcompile_ms\tfull_subgroups\tnv_registers\tnv_spill_bytes\tnv_shared_bytes\toccupancy_warps\toccupancy_pct\toccupancy_limit\tconsole_proxy_warps\tdxil_result\tdxil_registers\tdxil_spill_bytes\tdxil_occupancy_warps\tdxil_compile_ms",
    );
    for n in &names {
        write!(tsv, "\t{}", n.replace(['\t', '\n'], " ")).ok();
    }
    tsv.push('\n');
    struct Sum {
        regs: Vec<f64>,
        occ: Vec<f64>,
        console_occ: Vec<f64>,
        spilled: usize,
        ms: f64,
        failed: Vec<(usize, String)>,
        dxil_regs: Vec<f64>,
        dxil_occ: Vec<f64>,
        dxil_spilled: usize,
        dxil_failed: usize,
        /// (SPIR-V path, DXIL path) registers, per program both made.
        pairs: Vec<(f64, f64)>,
    }
    let mut sum = Sum {
        regs: Vec::new(),
        occ: Vec::new(),
        console_occ: Vec::new(),
        spilled: 0,
        ms: 0.0,
        failed: Vec::new(),
        dxil_regs: Vec::new(),
        dxil_occ: Vec::new(),
        dxil_spilled: 0,
        dxil_failed: 0,
        pairs: Vec::new(),
    };
    for row in &rows {
        // The console's VGPRs per lane as NVIDIA registers: the proxy HOME-2919 used.
        let (console_warps, _) =
            compile::occupancy(sm, row.threads, u32::from(row.console_vgprs), row.lds);
        write!(
            tsv,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}",
            row.index,
            row.threads,
            row.console_vgprs,
            row.lds,
            row.gfx10,
            row.spirv_words,
            row.dxil_bytes.map_or("-".to_string(), |b| b.to_string())
        )
        .ok();
        match &row.result {
            Ok(c) => {
                let regs = compile::find(&c.stats, &["register"], &["spill"])
                    .or_else(|| compile::find(&c.stats, &["vgpr"], &["spill", "pre-sched"]));
                let spill = compile::find(&c.stats, &["spill"], &[])
                    .or_else(|| compile::find(&c.stats, &["local", "memory"], &[]).map(local_bytes));
                let shared =
                    compile::find(&c.stats, &["shared"], &[]).map_or(row.lds, |x| x as u32);
                let occ = regs.map(|r| compile::occupancy(sm, row.threads, r as u32, shared));
                write!(
                    tsv,
                    "\tok\t{:.2}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    c.ms,
                    c.full_subgroups as u8,
                    regs.map_or("-".into(), |x| format!("{x}")),
                    spill.map_or("-".into(), |x| format!("{x}")),
                    shared,
                    occ.map_or("-".into(), |o| o.0.to_string()),
                    occ.map_or("-".into(), |o| format!(
                        "{:.1}",
                        100.0 * f64::from(o.0) / f64::from(sm.max_warps)
                    )),
                    occ.map_or("-", |o| o.1),
                    console_warps
                )
                .ok();
                match &row.dxil {
                    Some(Ok(x)) => {
                        let r = compile::find(&x.stats, &["register"], &["spill"])
                            .or_else(|| compile::find(&x.stats, &["vgpr"], &["spill", "pre-sched"]));
                        let sp = compile::find(&x.stats, &["spill"], &[])
                            .or_else(|| compile::find(&x.stats, &["local", "memory"], &[]).map(local_bytes));
                        let sh =
                            compile::find(&x.stats, &["shared"], &[]).map_or(row.lds, |v| v as u32);
                        let o = r.map(|r| compile::occupancy(sm, row.threads, r as u32, sh));
                        write!(
                            tsv,
                            "\tok\t{}\t{}\t{}\t{:.2}",
                            r.map_or("-".into(), |v| v.to_string()),
                            sp.map_or("-".into(), |v| v.to_string()),
                            o.map_or("-".into(), |o| o.0.to_string()),
                            x.ms
                        )
                        .ok();
                        if let (Some(r), Some(o)) = (r, o) {
                            sum.dxil_regs.push(r);
                            sum.dxil_occ.push(f64::from(o.0) / f64::from(sm.max_warps));
                            if let Some(mine) = regs {
                                sum.pairs.push((mine, r));
                            }
                        }
                        if sp.is_some_and(|v| v > 0.0) {
                            sum.dxil_spilled += 1;
                        }
                    }
                    Some(Err(e)) => {
                        write!(
                            tsv,
                            "\tfailed: {}\t-\t-\t-\t-",
                            e.replace(['\t', '\n'], " ")
                        )
                        .ok();
                        sum.dxil_failed += 1;
                    }
                    None => {
                        write!(tsv, "\t-\t-\t-\t-\t-").ok();
                    }
                }
                for n in &names {
                    match c.stats.iter().find(|s| &s.name == n) {
                        Some(s) => write!(tsv, "\t{}", s.value).ok(),
                        None => write!(tsv, "\t-").ok(),
                    };
                }
                sum.ms += c.ms;
                if let Some(x) = regs {
                    sum.regs.push(x);
                }
                if let Some(o) = occ {
                    sum.occ.push(f64::from(o.0) / f64::from(sm.max_warps));
                }
                sum.console_occ
                    .push(f64::from(console_warps) / f64::from(sm.max_warps));
                if spill.is_some_and(|s| s > 0.0) {
                    sum.spilled += 1;
                }
            }
            Err(e) => {
                write!(tsv, "\tfailed: {}", e.replace(['\t', '\n'], " ")).ok();
                sum.failed.push((row.index, e.clone()));
            }
        }
        tsv.push('\n');
    }
    let tsv_path = a.out.join("pipelines.tsv");
    std::fs::write(&tsv_path, &tsv).map_err(|e| format!("{}: {e}", tsv_path.display()))?;

    // ---- summary ---------------------------------------------------------
    let q = |v: &mut Vec<f64>, f: f64| -> String {
        if v.is_empty() {
            return "-".into();
        }
        v.sort_by(f64::total_cmp);
        format!("{:.2}", v[((v.len() - 1) as f64 * f) as usize])
    };
    writeln!(r, "## Pipelines").ok();
    writeln!(
        r,
        "corpus: {} ({} containers; {wave32} wave32 compute programs, {wave64} wave64 not translated{})",
        a.corpus.display(),
        containers.len(),
        if rows.len() >= a.limit {
            format!("; stopped at --limit {}", a.limit)
        } else {
            String::new()
        }
    )
    .ok();
    let ok = rows.iter().filter(|x| x.result.is_ok()).count();
    writeln!(
        r,
        "translated: {} of {wave32}; pipelines made: {ok}; failed: {}",
        rows.len(),
        sum.failed.len()
    )
    .ok();
    writeln!(
        r,
        "float controls asked for: {:?}; requiredSubgroupSize 32: {}; statistics: {}",
        probe.float_controls, probe.subgroup32, probe.stats
    )
    .ok();
    writeln!(r, "total compile time (SPIR-V path): {:.1} s", sum.ms / 1e3).ok();
    writeln!(
        r,
        "registers per lane (driver statistic): median {}, p90 {}, max {}",
        q(&mut sum.regs, 0.5),
        q(&mut sum.regs, 0.9),
        q(&mut sum.regs, 1.0)
    )
    .ok();
    writeln!(r, "programs with spills: {}", sum.spilled).ok();
    writeln!(
        r,
        "theoretical occupancy (of {} warps per SM): median {}, p10 {}; console-VGPR proxy for the same programs: median {}, p10 {}",
        sm.max_warps,
        q(&mut sum.occ, 0.5),
        q(&mut sum.occ, 0.1),
        q(&mut sum.console_occ, 0.5),
        q(&mut sum.console_occ, 0.1)
    )
    .ok();
    if a.dxil_spirv.is_some() {
        writeln!(
            r,
            "DXIL path (larp's DXIL through dxil-spirv --bindless, same device): registers median {}, p90 {}; occupancy median {}; programs with spills {}; failed {}",
            q(&mut sum.dxil_regs, 0.5),
            q(&mut sum.dxil_regs, 0.9),
            q(&mut sum.dxil_occ, 0.5),
            sum.dxil_spilled,
            sum.dxil_failed
        )
        .ok();
        let n = sum.pairs.len();
        if n > 0 {
            let fewer = sum.pairs.iter().filter(|p| p.0 < p.1).count();
            let more = sum.pairs.iter().filter(|p| p.0 > p.1).count();
            let mut ratio: Vec<f64> = sum.pairs.iter().map(|p| p.0 / p.1.max(1.0)).collect();
            writeln!(
                r,
                "side by side ({n} programs both ways): SPIR-V path uses fewer registers in {fewer}, more in {more}; median registers ratio SPIR-V/DXIL {}",
                q(&mut ratio, 0.5)
            )
            .ok();
        }
    } else {
        writeln!(
            r,
            "DXIL path: not run (no dxil-spirv beside the probe, or --no-dxil)"
        )
        .ok();
    }
    writeln!(r, "SM limits assumed for occupancy: {sm:?}").ok();
    if !refused.is_empty() {
        writeln!(r, "not translated (first reason each):").ok();
        let mut v: Vec<_> = refused.into_iter().collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1));
        for (why, n) in v {
            writeln!(r, "  {n:5} {why}").ok();
        }
    }
    if !sum.failed.is_empty() {
        writeln!(r, "pipeline failures (first 20):").ok();
        for (i, e) in sum.failed.iter().take(20) {
            writeln!(r, "  {i}: {e}").ok();
        }
    }
    writeln!(
        r,
        "statistics the driver reports: {}",
        if names.is_empty() {
            "(none)".to_string()
        } else {
            names.join(", ")
        }
    )
    .ok();
    writeln!(r, "wall time: {:.1} s\n", started.elapsed().as_secs_f64()).ok();
    caps::all_extensions(&probe, &mut r);
    save(&r)?;
    println!("wrote {} and {}", report.display(), tsv_path.display());
    // SAFETY: nothing made on the device is alive any more.
    unsafe {
        probe.device.destroy_device(None);
        probe.instance.destroy_instance(None);
    }
    Ok(())
}

/// `dxil` (a DXIL container) as SPIR-V by dxil-spirv's converter, through files in
/// `<out>/tmp` that are deleted at once.
/// `--spv-dir`: every `.spv` module of `dir` (a GLCompute entry `main`, as larp-spirv makes
/// them) made into a pipeline on the device, one TSV row each to `<out>/spv.tsv`: file,
/// registers, spill bytes, compile milliseconds, or the error. For comparing builds of the
/// same programs (or optimizer pipelines run over them) on the device that decides.
fn spv_dir(p: &caps::Probe, dir: &std::path::Path, out: &std::path::Path) -> Result<(), String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|f| f.extension().is_some_and(|x| x == "spv"))
        .collect();
    files.sort();
    let mut tsv = String::from("file\tregisters\tspill_bytes\tcompile_ms\tresult\n");
    for f in &files {
        let bytes = std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?;
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        match compile::compile(p, &words, spv_local_size(&words), None, false) {
            Ok(c) => {
                let regs = compile::find(&c.stats, &["register"], &["spill"])
                    .or_else(|| compile::find(&c.stats, &["vgpr"], &["spill", "pre-sched"]));
                let spill = compile::find(&c.stats, &["spill"], &[])
                    .or_else(|| compile::find(&c.stats, &["local", "memory"], &[]).map(local_bytes));
                let show = |x: Option<f64>| x.map_or("-".to_string(), |x| x.to_string());
                writeln!(tsv, "{name}\t{}\t{}\t{:.2}\tok", show(regs), show(spill), c.ms).ok();
            }
            Err(e) => {
                writeln!(tsv, "{name}\t-\t-\t-\t{e}").ok();
            }
        }
    }
    let path = out.join("spv.tsv");
    std::fs::write(&path, tsv).map_err(|e| format!("{}: {e}", path.display()))?;
    println!("wrote {} ({} modules)", path.display(), files.len());
    Ok(())
}

/// The module's `LocalSize` execution mode.
fn spv_local_size(words: &[u32]) -> [u32; 3] {
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        if words[i] & 0xFFFF == 16 && n >= 6 && words[i + 2] == 17 {
            return [words[i + 3], words[i + 4], words[i + 5]];
        }
        if n == 0 {
            break;
        }
        i += n;
    }
    [1, 1, 1]
}

/// NVIDIA's "Local Memory Size" statistic (driver 621.24) comes as 2^36 plus a small byte
/// count (68719476736, 68719476752, ...): the bytes are taken from its low 32 bits.
fn local_bytes(x: f64) -> f64 {
    if x >= 4_294_967_296.0 {
        ((x as u64) & 0xFFFF_FFFF) as f64
    } else {
        x
    }
}

fn convert(
    tool: &std::path::Path,
    out: &std::path::Path,
    index: usize,
    dxil: &[u8],
) -> Result<Vec<u32>, String> {
    let dir = out.join("tmp");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let input = dir.join(format!("{index}.dxil"));
    let output = dir.join(format!("{index}.spv"));
    std::fs::write(&input, dxil).map_err(|e| e.to_string())?;
    let run = std::process::Command::new(tool)
        .arg(&input)
        .arg("--output")
        .arg(&output)
        .arg("--bindless")
        .output();
    let _ = std::fs::remove_file(&input);
    let words = match run {
        Ok(o) if o.status.success() => std::fs::read(&output)
            .map(|b| {
                b.chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")))
                    .collect()
            })
            .map_err(|e| format!("dxil-spirv wrote nothing: {e}")),
        Ok(o) => Err(format!(
            "dxil-spirv: {}",
            String::from_utf8_lossy(&o.stderr)
                .lines()
                .last()
                .unwrap_or("failed")
        )),
        Err(e) => Err(format!("dxil-spirv: {e}")),
    };
    let _ = std::fs::remove_file(&output);
    words
}

fn keep(out: &std::path::Path, name: &str, words: &[u32]) {
    let dir = out.join("spv");
    let _ = std::fs::create_dir_all(&dir);
    let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let _ = std::fs::write(dir.join(name), b);
}

/// V5 (HOME-3069): T1's lift of the program, then larp-decomp's DIR → SPIR-V emitter with
/// the G5 input flush, in larp-spirv's `Spirv` shape (same push layout).
fn v5_program(
    container: &[u8],
    native: &larp_shader::native::NativeProgram,
) -> Result<larp_spirv::Spirv, larp_shader::ShaderError> {
    use larp_decomp::emit_spirv::{ComputeSetup, Options, emit_compute_any};
    let refuse = |what: String| larp_shader::ShaderError::Unsupported { offset: 0, what: Box::leak(what.into_boxed_str()) };
    let (n, p) = larp_shader::emit::decomp_input(container)?;
    let StageIo::Cs(cs) = &n.io else { return Err(refuse("not compute".into())) };
    let st = larp_shader::structure::structure(&p)?;
    let io = larp_shader::io::raise(&p, &n).ok();
    let l = larp_decomp::lift(&larp_decomp::LiftInput { program: &p, structured: &st, native: Some(&n), io: io.as_ref(), resources: None })
        .map_err(|e| refuse(format!("v5 lift: {e}").chars().take(60).collect()))?;
    let setup = ComputeSetup::from_native(cs);
    let s = emit_compute_any(&l.function, setup, Options::default())
        .map_err(|e| refuse(format!("v5 emit: {e}").chars().take(60).collect()))?;
    let _ = native;
    Ok(larp_spirv::Spirv {
        words: s.words,
        local_size: setup.threads,
        user_sgprs: setup.user_sgprs,
        static_samplers: Vec::new(),
        stats: larp_spirv::Stats { gfx10_insts: p.blocks.iter().map(|b| b.insts.len()).sum(), ..Default::default() },
    })
}
