//! blackwell-probe: real NVIDIA register / spill / SASS statistics for
//! larp's translated DXIL, and an offline SM_120 occupancy model.
//!
//! ```text
//! blackwell-probe cliffs   [--threads N] [--smem BYTES]
//! blackwell-probe estimate [PATH] (--regs N | --regs-tsv FILE) [--threads X[,Y,Z]] [--smem B] [--stage ps|vs|cs|ms]
//! blackwell-probe devices
//! blackwell-probe measure  PATH | --before DIR --after DIR  [--device SEL] [--no-robust]
//!                          [--ir-dir DIR] [--spv-dir DIR] [--filter S] [--limit N] [--keep-driver-cache]
//! blackwell-probe compare  BEFORE.json AFTER.json
//! blackwell-probe spirv    IN.dxil OUT.spv
//! ```
//! Every command that makes a report takes `--json OUT` and `--md OUT`
//! (Markdown also goes to stdout).

mod dxbc;
mod occupancy;
mod report;
mod row;

#[cfg(feature = "probe")]
mod convert;
#[cfg_attr(not(feature = "probe"), allow(dead_code))]
mod spirv;
#[cfg(feature = "probe")]
mod vk;

use std::collections::HashMap;
use std::path::Path;
#[cfg(feature = "probe")]
use std::path::PathBuf;

use report::{Meta, Report};
use row::Row;

struct Args {
    pos: Vec<String>,
    flags: HashMap<String, String>,
    switches: Vec<String>,
}

const SWITCHES: &[&str] = &[
    "--no-robust",
    "--keep-driver-cache",
    "--validate",
    "--any-wave",
];

fn parse(args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a = Args {
        pos: Vec::new(),
        flags: HashMap::new(),
        switches: Vec::new(),
    };
    let mut it = args.peekable();
    while let Some(x) = it.next() {
        if SWITCHES.contains(&x.as_str()) {
            a.switches.push(x);
        } else if x.starts_with("--") {
            let v = it.next().ok_or(format!("{x} needs a value"))?;
            a.flags.insert(x, v);
        } else {
            a.pos.push(x);
        }
    }
    Ok(a)
}

impl Args {
    fn get(&self, k: &str) -> Option<&str> {
        self.flags.get(k).map(String::as_str)
    }
    fn num(&self, k: &str) -> Result<Option<u32>, String> {
        self.get(k)
            .map(|v| {
                v.parse::<u32>()
                    .map_err(|_| format!("{k}: not a number: {v}"))
            })
            .transpose()
    }
    #[cfg_attr(not(feature = "probe"), allow(dead_code))]
    fn has(&self, k: &str) -> bool {
        self.switches.iter().any(|s| s == k)
    }
}

fn threads_arg(v: &str) -> Result<[u32; 3], String> {
    let p: Vec<u32> = v
        .split([',', 'x'])
        .map(|s| s.trim().parse::<u32>())
        .collect::<Result<_, _>>()
        .map_err(|_| format!("bad --threads {v}"))?;
    Ok(match p.as_slice() {
        [x] => [*x, 1, 1],
        [x, y] => [*x, *y, 1],
        [x, y, z] => [*x, *y, *z],
        _ => return Err(format!("bad --threads {v}")),
    })
}

fn emit(rep: &Report, a: &Args) -> Result<(), String> {
    let md = report::markdown(rep);
    if let Some(p) = a.get("--json") {
        let j = serde_json::to_string_pretty(rep).map_err(|e| e.to_string())?;
        std::fs::write(p, j).map_err(|e| format!("{p}: {e}"))?;
    }
    if let Some(p) = a.get("--md") {
        std::fs::write(p, &md).map_err(|e| format!("{p}: {e}"))?;
    }
    print!("{md}");
    Ok(())
}

/// Stage, group shape and group-shared size from the container alone.
fn static_row(key: &str, bytes: &[u8]) -> Row {
    let mut r = Row {
        file: key.to_string(),
        ..Default::default()
    };
    match dxbc::psv(bytes) {
        Ok(p) => {
            r.stage = p.stage.map_or("?".into(), |s| s.as_str().into());
            r.threads = p
                .threads
                .filter(|_| p.stage.is_some_and(|s| s.has_groups()));
            r.groupshared_bytes = p.ms_groupshared;
        }
        Err(e) => r.error = Some(e),
    }
    r
}

fn read_tsv(path: &str) -> Result<HashMap<String, u32>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut m = HashMap::new();
    for line in text.lines() {
        let mut f = line.split('\t');
        let (Some(k), Some(v)) = (f.next(), f.next()) else {
            continue;
        };
        if let Ok(v) = v.trim().parse::<u32>() {
            m.insert(k.trim().to_string(), v);
        }
    }
    Ok(m)
}

fn lookup(tsv: &HashMap<String, u32>, key: &str) -> Option<u32> {
    let base = key.rsplit('/').next().unwrap_or(key);
    let stem = base.split('.').next().unwrap_or(base);
    tsv.get(key)
        .or_else(|| tsv.get(base))
        .or_else(|| tsv.get(stem))
        .copied()
}

fn cmd_estimate(a: &Args) -> Result<(), String> {
    let tsv = a.get("--regs-tsv").map(read_tsv).transpose()?;
    let regs = a.num("--regs")?;
    if tsv.is_none() && regs.is_none() {
        return Err("estimate needs --regs N or --regs-tsv FILE (name<TAB>regs)".into());
    }
    let threads = a.get("--threads").map(threads_arg).transpose()?;
    let smem = a.num("--smem")?;
    let mut rows = Vec::new();
    if let Some(path) = a.pos.first() {
        for (key, p) in row::collect(Path::new(path))? {
            let bytes = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            let mut r = static_row(&key, &bytes);
            #[cfg(feature = "probe")]
            if r.error.is_none()
                && let Ok(c) = convert::dxil_to_spirv(&bytes, 256)
                && let Ok(refl) = spirv::reflect(&c.spirv)
            {
                if refl.workgroup_bytes > 0 {
                    r.groupshared_bytes = Some(refl.workgroup_bytes);
                }
                if r.threads.is_none() && matches!(r.stage.as_str(), "cs" | "ms" | "as") {
                    r.threads = refl.local_size.or(c.workgroup);
                }
            }
            if let Some(t) = threads {
                r.threads = Some(t);
            }
            if let Some(s) = smem {
                r.groupshared_bytes = Some(s);
            }
            r.regs = tsv.as_ref().and_then(|m| lookup(m, &key)).or(regs);
            r.regs_source = "given".into();
            if r.regs.is_none() && r.error.is_none() {
                r.error = Some("no register count given for this shader".into());
            }
            r.derive_occupancy();
            rows.push(r);
        }
    } else {
        let stage = a
            .get("--stage")
            .unwrap_or(if threads.is_some() { "cs" } else { "ps" });
        let mut r = Row {
            file: "(given)".into(),
            stage: stage.into(),
            threads,
            groupshared_bytes: smem,
            regs,
            regs_source: "given".into(),
            ..Default::default()
        };
        r.derive_occupancy();
        rows.push(r);
    }
    let rep = Report {
        meta: Meta {
            tool: format!("blackwell-probe {}", env!("CARGO_PKG_VERSION")),
            mode: "estimate".into(),
            arch_model: occupancy::SM_120.name.into(),
            method: "offline estimate: register counts are inputs (not measured); occupancy from the SM_120 model".into(),
            inputs: a.pos.clone(),
            ..Default::default()
        },
        rows,
        ..Default::default()
    };
    emit(&rep, a)
}

fn cmd_compare(a: &Args) -> Result<(), String> {
    let [b, c] = a.pos.as_slice() else {
        return Err("compare BEFORE.json AFTER.json".into());
    };
    let load = |p: &str| -> Result<Report, String> {
        serde_json::from_str(&std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?)
            .map_err(|e| format!("{p}: {e}"))
    };
    let (before, after) = (load(b)?, load(c)?);
    let deltas = report::pair(&before.rows, &after.rows);
    let mut meta = before.meta.clone();
    meta.mode = "compare".into();
    meta.inputs = vec![b.clone(), c.clone()];
    if before.meta.device != after.meta.device || before.meta.driver != after.meta.driver {
        meta.method += &format!(
            " | WARNING: before ran on {:?} driver {:?}, after on {:?} driver {:?}",
            before.meta.device, before.meta.driver, after.meta.device, after.meta.driver
        );
    }
    let rep = Report {
        meta,
        rows: before.rows,
        after: Some(after.rows),
        deltas: Some(deltas),
    };
    emit(&rep, a)
}

#[cfg(feature = "probe")]
mod measure {
    use super::*;

    pub fn devices() -> Result<(), String> {
        for d in vk::list_devices()? {
            println!(
                "{}: {} (vendor {:#06x}, driver {}) pipeline_executable_properties={}",
                d.index, d.name, d.vendor_id, d.driver, d.pipeline_executable_properties
            );
        }
        Ok(())
    }

    pub fn spirv_cmd(a: &Args) -> Result<(), String> {
        let [i, o] = a.pos.as_slice() else {
            return Err("spirv IN.dxil OUT.spv".into());
        };
        let bytes = std::fs::read(i).map_err(|e| format!("{i}: {e}"))?;
        let c = convert::dxil_to_spirv(&bytes, 256)?;
        let out: Vec<u8> = c.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(o, out).map_err(|e| format!("{o}: {e}"))?;
        let r = spirv::reflect(&c.spirv)?;
        eprintln!(
            "{:?}: {} bindings, {} B push constants ({} root descriptors, {} root-constant words), {} B group-shared, wave {}",
            r.model,
            r.bindings.len(),
            r.push_constant_bytes,
            c.root_descriptors,
            c.root_constant_words,
            r.workgroup_bytes,
            c.wave_size
        );
        Ok(())
    }

    fn safe_name(key: &str) -> String {
        key.replace(['/', '\\', ':'], "_")
    }

    fn one(gpu: &vk::Gpu, key: &str, path: &Path, a: &Args) -> Row {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                return Row {
                    file: key.into(),
                    error: Some(e.to_string()),
                    ..Default::default()
                };
            }
        };
        let mut r = static_row(key, &bytes);
        if r.error.is_some() {
            return r;
        }
        let c = match convert::dxil_to_spirv(&bytes, gpu.max_push_constants()) {
            Ok(c) => c,
            Err(e) => {
                r.error = Some(format!("DXIL -> SPIR-V: {e}"));
                return r;
            }
        };
        if let Some(w) = &c.warnings {
            r.notes.push(format!("dxil-spirv: {}", w.trim()));
        }
        if let Some(dir) = a.get("--spv-dir") {
            let out: Vec<u8> = c.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(Path::new(dir).join(format!("{}.spv", safe_name(key))), out);
        }
        let refl = match spirv::reflect(&c.spirv) {
            Ok(x) => x,
            Err(e) => {
                r.error = Some(format!("SPIR-V reflection: {e}"));
                return r;
            }
        };
        if refl.workgroup_bytes > 0 {
            r.groupshared_bytes = Some(refl.workgroup_bytes);
        }
        if matches!(r.stage.as_str(), "cs" | "ms" | "as") && r.threads.is_none() {
            r.threads = refl.local_size.or(c.workgroup);
        }
        let wave = if a.has("--any-wave") && c.wave_size != 0 {
            r.notes.push(format!(
                "required wave size {} not enforced (--any-wave)",
                c.wave_size
            ));
            0
        } else {
            c.wave_size
        };
        let measured = gpu.measure(&c.spirv, &refl, wave);
        let validation = vk::drain_messages();
        if !validation.is_empty() {
            r.notes
                .push(format!("validation: {} message(s)", validation.len()));
            r.notes.extend(validation.into_iter().take(5));
        }
        match measured {
            Ok(m) => {
                let stats: Vec<(String, serde_json::Value)> = m
                    .target
                    .stats
                    .iter()
                    .map(|s| (s.name.clone(), s.value.clone()))
                    .collect();
                row::apply_stats(&mut r, &stats);
                r.subgroup_size = Some(m.target.subgroup_size).filter(|&s| s > 0);
                if !m.target.name.is_empty() {
                    r.notes.push(format!(
                        "executable: {} ({})",
                        m.target.name, m.target.description
                    ));
                }
                for p in &m.partners {
                    let regs = p
                        .stats
                        .iter()
                        .find(|s| s.name.eq_ignore_ascii_case("register count"));
                    r.notes.push(format!(
                        "made-up partner {}: {}",
                        p.name,
                        regs.map_or("no register statistic".into(), |s| format!(
                            "{} registers ({})",
                            s.value, s.description
                        ))
                    ));
                }
                r.pipeline = Some(m.pipeline_kind.into());
                r.compile_ms = Some((m.compile_ms * 10.0).round() / 10.0);
                // The machine-code listing: prefer one that names itself so.
                let pick = m
                    .target
                    .irs
                    .iter()
                    .find(|(n, _)| {
                        let n = n.to_lowercase();
                        n.contains("sass")
                            || n.contains("assembly")
                            || n.contains("disassembly")
                            || n.contains("isa")
                    })
                    .or(m.target.irs.last());
                if r.sass_instructions.is_none()
                    && let Some((name, text)) = pick
                {
                    let n = row::count_instructions(text);
                    if n > 0 {
                        r.sass_instructions = Some(n);
                        r.sass_source = Some(format!("counted in IR \"{name}\""));
                    }
                }
                if let Some(dir) = a.get("--ir-dir") {
                    for (name, text) in &m.target.irs {
                        let f = format!(
                            "{}.{}.txt",
                            safe_name(key),
                            safe_name(name).replace(' ', "_")
                        );
                        let _ = std::fs::write(Path::new(dir).join(f), text);
                    }
                    for (name, bytes) in &m.target.bin_irs {
                        let f = format!(
                            "{}.{}.bin",
                            safe_name(key),
                            safe_name(name).replace(' ', "_")
                        );
                        let _ = std::fs::write(Path::new(dir).join(f), bytes);
                    }
                    if !m.cache_data.is_empty() {
                        let f = format!("{}.vkcache", safe_name(key));
                        let _ = std::fs::write(Path::new(dir).join(f), &m.cache_data);
                    }
                }
                if r.regs.is_none() && gpu.has_stats() {
                    r.notes.push(format!(
                        "driver reported no register count; its statistics: {}",
                        stats
                            .iter()
                            .map(|s| s.0.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
                r.derive_occupancy();
            }
            Err(e) => r.error = Some(e),
        }
        r
    }

    fn run_dir(gpu: &vk::Gpu, root: &Path, a: &Args, label: &str) -> Result<Vec<Row>, String> {
        let mut files = row::collect(root)?;
        if let Some(f) = a.get("--filter") {
            files.retain(|(k, _)| k.contains(f));
        }
        if let Some(n) = a.num("--limit")? {
            files.truncate(n as usize);
        }
        let total = files.len();
        let mut rows = Vec::with_capacity(total);
        for (i, (key, p)) in files.iter().enumerate() {
            let r = one(gpu, key, p, a);
            eprintln!(
                "[{label} {}/{total}] {key}: {}",
                i + 1,
                match (&r.error, r.regs) {
                    (Some(e), _) => format!("ERROR {}", e.lines().next().unwrap_or("")),
                    (None, Some(g)) => format!(
                        "{g} regs, {} warps/SM, {} ms",
                        r.warps_per_sm.unwrap_or(0),
                        r.compile_ms.unwrap_or(0.0)
                    ),
                    (None, None) if r.pipeline.is_some() =>
                        "pipeline built, no register statistic".into(),
                    (None, None) => "no register statistic".into(),
                }
            );
            rows.push(r);
        }
        Ok(rows)
    }

    pub fn run(a: &Args) -> Result<(), String> {
        if !a.has("--keep-driver-cache") {
            // A cold compile every time: NVIDIA's on-disk shader cache off for this process.
            // SAFETY: single-threaded at this point.
            unsafe {
                std::env::set_var("__GL_SHADER_DISK_CACHE", "0");
            }
        }
        for d in ["--ir-dir", "--spv-dir"] {
            if let Some(dir) = a.get(d) {
                std::fs::create_dir_all(dir).map_err(|e| format!("{dir}: {e}"))?;
            }
        }
        let gpu = vk::Gpu::open(
            a.get("--device"),
            !a.has("--no-robust"),
            a.has("--validate"),
        )?;
        if !gpu.has_stats() {
            eprintln!(
                "warning: this driver lacks VK_KHR_pipeline_executable_properties: pipelines are built (and validated) but nothing is measured"
            );
        }
        eprintln!(
            "device: {} (driver {}, Vulkan {})",
            gpu.name, gpu.driver, gpu.api_version
        );
        if gpu.vendor_id != 0x10de {
            eprintln!(
                "warning: not an NVIDIA device: register numbers are this driver's, not Blackwell's"
            );
        }
        let meta = Meta {
            tool: format!("blackwell-probe {}", env!("CARGO_PKG_VERSION")),
            mode: "measure".into(),
            arch_model: occupancy::SM_120.name.into(),
            device: Some(gpu.name.clone()),
            vendor_id: Some(gpu.vendor_id),
            device_id: Some(gpu.device_id),
            driver: Some(gpu.driver.clone()),
            vulkan_api: Some(gpu.api_version.clone()),
            robust_buffer_access: Some(gpu.robust),
            method: "DXIL -> SPIR-V (dxil-spirv, larp's binding model) -> Vulkan pipeline compiled by the driver with \
                     CAPTURE_STATISTICS; registers/spills/binary size are the driver compiler's own numbers \
                     (VK_KHR_pipeline_executable_properties). Same NVIDIA back-end as D3D12 but a different \
                     front-end (SPIR-V, not DXIL): not yet cross-checked against the D3D12 path."
                .into(),
            inputs: Vec::new(),
        };
        let rep = match (a.get("--before"), a.get("--after"), a.pos.first()) {
            (Some(b), Some(c), _) => {
                let before = run_dir(&gpu, Path::new(b), a, "before")?;
                let after = run_dir(&gpu, Path::new(c), a, "after")?;
                let deltas = report::pair(&before, &after);
                Report {
                    meta: Meta {
                        inputs: vec![b.into(), c.into()],
                        mode: "measure-pair".into(),
                        ..meta
                    },
                    rows: before,
                    after: Some(after),
                    deltas: Some(deltas),
                }
            }
            (None, None, Some(p)) => {
                let rows = run_dir(&gpu, &PathBuf::from(p), a, "measure")?;
                Report {
                    meta: Meta {
                        inputs: vec![p.clone()],
                        ..meta
                    },
                    rows,
                    ..Default::default()
                }
            }
            _ => return Err("measure PATH, or measure --before DIR --after DIR".into()),
        };
        emit(&rep, a)
    }
}

fn main() {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().unwrap_or_default();
    let result = parse(it).and_then(|a| match cmd.as_str() {
        "cliffs" => {
            let threads = a.num("--threads")?;
            print!(
                "{}",
                report::cliffs_markdown(threads, a.num("--smem")?.unwrap_or(0))
            );
            Ok(())
        }
        "estimate" => cmd_estimate(&a),
        "compare" => cmd_compare(&a),
        #[cfg(feature = "probe")]
        "devices" => measure::devices(),
        #[cfg(feature = "probe")]
        "measure" => measure::run(&a),
        #[cfg(feature = "probe")]
        "spirv" => measure::spirv_cmd(&a),
        _ => Err(format!(
            "usage: blackwell-probe <cliffs|estimate|compare{}> ...  (see the README)",
            if cfg!(feature = "probe") {
                "|devices|measure|spirv"
            } else {
                ""
            }
        )),
    });
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
