//! Matched captures of the present composite.
//!
//! `present-conform run <vulkan|vulkan-muladd|d3d12-today> <out-dir> [filter]`
//!   draws every case, prints `name ok blake3 bytes` per case and writes
//!   `<out-dir>/<name>.raw`. `d3d12-today` (Windows) is the shipping D3D12
//!   path: planes.rs's HLSL compiled at run time by the system's
//!   d3dcompiler_47 with planes.rs's root signature and static sampler.
//! `present-conform diff <dir-a> <dir-b>`: per case, identical or the count of
//!   differing texels and the largest channel delta (code values / fp16 ULPs).
//!   Exit code 0 only when every case is byte-identical.

use std::path::Path;

use larp_present::conform::{self, cases, diff};
use larp_present::shaders;

fn write_all(dir: &Path, results: Vec<(&'static str, anyhow::Result<Vec<u8>>)>) -> i32 {
    std::fs::create_dir_all(dir).expect("out dir");
    let mut bad = 0;
    for (name, r) in results {
        match r {
            Ok(bytes) => {
                println!("{name:<28} ok   {} {}", blake3::hash(&bytes).to_hex(), bytes.len());
                std::fs::write(dir.join(format!("{name}.raw")), &bytes).expect("write capture");
            }
            Err(e) => {
                bad += 1;
                println!("{name:<28} FAIL {e:#}");
            }
        }
    }
    bad
}

fn run(backend: &str, dir: &Path, filter: Option<&str>) -> i32 {
    if !shaders::source_is_current() {
        eprintln!("warning: planes.rs's HLSL changed since shaders/gen.sh ran; the Vulkan binaries are stale");
    }
    match backend {
        "vulkan" | "vulkan-muladd" => {
            let dev = match larp_rhi::vk::VkDevice::new(&Default::default()) {
                Ok(d) => d,
                Err(e) => {
                    println!("device FAIL {e:#}");
                    return 2;
                }
            };
            use larp_rhi::Device;
            let caps = dev.caps().clone();
            println!("# backend {} adapter {} driver {}", dev.backend(), caps.adapter, caps.driver);
            let ps = if backend == "vulkan" { shaders::PLANES_PS } else { shaders::PLANES_PS_MULADD };
            match conform::run_all(dev, ps, filter) {
                Ok(r) => write_all(dir, r),
                Err(e) => {
                    println!("harness FAIL {e:#}");
                    2
                }
            }
        }
        #[cfg(windows)]
        "d3d12-today" => match larp_present::d3d12_ref::run_all(filter) {
            Ok((adapter, r)) => {
                println!("# backend d3d12-today adapter {adapter}");
                write_all(dir, r)
            }
            Err(e) => {
                println!("harness FAIL {e:#}");
                2
            }
        },
        _ => {
            eprintln!("unknown backend {backend}");
            2
        }
    }
}

fn compare(a: &Path, b: &Path) -> i32 {
    let mut bad = 0;
    for case in cases() {
        let read = |d: &Path| std::fs::read(d.join(format!("{}.raw", case.name)));
        match (read(a), read(b)) {
            (Ok(x), Ok(y)) if x == y => println!("{:<28} identical", case.name),
            (Ok(x), Ok(y)) => {
                bad += 1;
                let d = diff(case.out, &x, &y);
                println!(
                    "{:<28} DIFFER {}/{} texels, max channel delta {}",
                    case.name, d.texels_differing, d.texels, d.max_code_delta
                );
            }
            _ => {
                bad += 1;
                println!("{:<28} MISSING", case.name);
            }
        }
    }
    bad
}

fn check(dir: &Path) -> i32 {
    let mut bad = 0;
    for case in cases() {
        let Ok(bytes) = std::fs::read(dir.join(format!("{}.raw", case.name))) else { continue };
        match larp_present::model::worst(&case, &bytes) {
            Some((w, at, want, got)) => {
                let limit = if case.out == conform::PlaneFormat::Rgba16Float || case.output_space == 12 { 1.0 } else { 1.5 };
                let ok = w <= limit && !w.is_nan();
                bad += i32::from(!ok);
                println!("{:<28} model {} worst {w:.4} (limit {limit}) at {at:?} want {want:?} got {got:?}", case.name, if ok { "ok  " } else { "FAIL" });
            }
            None => println!("{:<28} model n/a (filtered or multi-draw)", case.name),
        }
    }
    bad
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let code = match args.get(1).map(String::as_str) {
        Some("run") if args.len() >= 4 => run(&args[2], Path::new(&args[3]), args.get(4).map(String::as_str)),
        Some("check") if args.len() == 3 => check(Path::new(&args[2])),
        Some("diff") if args.len() == 4 => compare(Path::new(&args[2]), Path::new(&args[3])),
        _ => {
            eprintln!("usage: present-conform run <vulkan|vulkan-muladd|d3d12-today> <out-dir> [filter] | check <dir> | diff <a> <b>");
            2
        }
    };
    std::process::exit(code);
}
