//! Compiles D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for
//! `src/texheap.rs`, and the neural radiance cache's shaders (`src/nrc/shaders/`) to DXIL. Only
//! a Windows target has D3D12.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "../../apps/larp/build_support/dxc_path.rs"]
mod dxc_path;

/// The cache's passes, compiled from `src/nrc/shaders/<name>.hlsl`.
const NRC_PASSES: [&str; 3] = ["nrc_train", "nrc_optimize", "nrc_query"];

/// The compiler as `apps/larp/build.rs` finds it: the file `DXC` names, else
/// on a Windows host the newest of the Windows Kits, else `dxc` on the path.
/// `None` when there is none.
fn dxc() -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed=DXC");
    println!("cargo:rerun-if-env-changed=PATH");
    let named = std::env::var_os("DXC").filter(|d| !d.is_empty());
    if let Some(named) = &named
        && !dxc_path::is_bare(named)
    {
        return Some(named.into());
    }
    if cfg!(windows) && named.is_none() {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return Some(newest);
        }
    }
    let name = named.unwrap_or_else(|| "dxc".into());
    let path = std::env::var_os("PATH").unwrap_or_default();
    let pathext = cfg!(windows).then(|| std::env::var("PATHEXT").unwrap_or_default());
    dxc_path::on_path(&name, &path, pathext.as_deref(), Path::is_file)
}

/// Compiles the cache's passes into `OUT_DIR/nrc/<name>.dxil`: Shader Model
/// 6.6 with native 16-bit types, HLSL 2021, `-O3`, validation on (dxc's own
/// validator writes the container's hash), then `dxv` again where one sits
/// beside dxc. A pass that fails fails the build. Without any dxc the files
/// are left empty, with a warning, and the cache stays off at run time.
fn nrc_shaders() {
    let sources = Path::new("src/nrc/shaders");
    println!("cargo:rerun-if-changed={}", sources.display());
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR")).join("nrc");
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let Some(dxc) = dxc() else {
        println!(
            "cargo:warning=no dxc (DXC, the Windows Kits or PATH): the neural radiance cache's shaders are not compiled, and LARP_OPT_NRC stays off"
        );
        for pass in NRC_PASSES {
            std::fs::write(out.join(format!("{pass}.dxil")), [])
                .unwrap_or_else(|e| panic!("{pass}: {e}"));
        }
        return;
    };
    println!("cargo:rerun-if-changed={}", dxc.display());
    let dxv = dxc.with_file_name(if cfg!(windows) { "dxv.exe" } else { "dxv" });
    for pass in NRC_PASSES {
        let from = sources.join(format!("{pass}.hlsl"));
        let to = out.join(format!("{pass}.dxil"));
        let run = Command::new(&dxc)
            .args([
                "-T",
                "cs_6_6",
                "-E",
                "main",
                "-enable-16bit-types",
                "-HV",
                "2021",
                "-O3",
            ])
            .args(["-Qstrip_reflect", "-Qstrip_debug", "-WX"])
            .arg(&from)
            .arg("-Fo")
            .arg(&to)
            .output()
            .unwrap_or_else(|e| panic!("dxc ({}) did not start: {e}", dxc.display()));
        if !run.status.success() {
            panic!(
                "{}:\n{}",
                from.display(),
                String::from_utf8_lossy(&run.stderr)
            );
        }
        if dxv.is_file() {
            let check = Command::new(&dxv)
                .arg(&to)
                .output()
                .unwrap_or_else(|e| panic!("dxv did not start: {e}"));
            if !check.status.success() {
                panic!(
                    "dxv refused {}:\n{}{}",
                    to.display(),
                    String::from_utf8_lossy(&check.stdout),
                    String::from_utf8_lossy(&check.stderr)
                );
            }
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=d3d12ma");
    // The directory line covers files added or removed; these name the files
    // compiled below and the header both of them include, so an edit of one
    // reruns the build even where a directory timestamp would not.
    println!("cargo:rerun-if-changed=d3d12ma/D3D12MemAlloc.cpp");
    println!("cargo:rerun-if-changed=d3d12ma/D3D12MemAlloc.h");
    println!("cargo:rerun-if-changed=d3d12ma/shim.cpp");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    nrc_shaders();
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include("d3d12ma")
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp");
    // The tests' helpers (`test-shim`: on for this crate's tests only, see Cargo.toml).
    if std::env::var_os("CARGO_FEATURE_TEST_SHIM").is_some() {
        build.file("d3d12ma/test_shim.cpp");
    }
    build.warnings(false).compile("larp_d3d12ma");
}
