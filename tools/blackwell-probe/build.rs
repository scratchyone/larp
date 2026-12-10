//! With the `probe` feature: build dxil-spirv's static C library (from
//! `DXIL_SPIRV_DIR`, default `third_party/dxil-spirv`, fetched by
//! `fetch-dxil-spirv.sh`) and the shim, and link both in. A prebuilt
//! CMake build directory can be given as `DXIL_SPIRV_BUILD_DIR` instead.

use std::path::{Path, PathBuf};

const LIBS: &[&str] = &[
    "dxil-spirv-c-static",
    "dxil-converter",
    "spirv-module",
    "glslang-spirv-builder",
    "llvm-bc",
    "dxbc-spirv",
    "bc-decoder",
    "dxil-utils",
    "dxil-debug",
];

fn find_libs(dir: &Path, msvc: bool, found: &mut Vec<(String, PathBuf)>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            find_libs(&p, msvc, found);
            continue;
        }
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        for lib in LIBS {
            let want = if msvc {
                format!("{lib}.lib")
            } else {
                format!("lib{lib}.a")
            };
            if name == want && !found.iter().any(|f| f.0 == *lib) {
                found.push((lib.to_string(), p.parent().unwrap().to_path_buf()));
            }
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=shim/dxil2spv.cpp");
    println!("cargo:rerun-if-env-changed=DXIL_SPIRV_DIR");
    println!("cargo:rerun-if-env-changed=DXIL_SPIRV_BUILD_DIR");
    if std::env::var_os("CARGO_FEATURE_PROBE").is_none() {
        return;
    }
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = std::env::var_os("DXIL_SPIRV_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest.join("third_party/dxil-spirv"));
    if !src.join("dxil_spirv_c.h").exists() {
        panic!(
            "dxil-spirv sources not found at {} (run tools/blackwell-probe/fetch-dxil-spirv.sh, set DXIL_SPIRV_DIR, \
             or build with --no-default-features for the offline estimator only)",
            src.display()
        );
    }
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let build = match std::env::var_os("DXIL_SPIRV_BUILD_DIR") {
        Some(d) => PathBuf::from(d),
        None => {
            let mut cfg = cmake::Config::new(&src);
            cfg.define("DXIL_SPIRV_CLI", "OFF")
                .profile("Release")
                .build_target("dxil-spirv-c-static");
            if msvc {
                // clang-cl takes dxil-spirv's GCC/Clang branch, which leaves out NOMINMAX.
                cfg.cxxflag("-DNOMINMAX").cflag("-DNOMINMAX").cxxflag("-D_CRT_SECURE_NO_WARNINGS");
            } else {
                cfg.define("CMAKE_POSITION_INDEPENDENT_CODE", "ON");
            }
            cfg.build().join("build")
        }
    };
    let mut found = Vec::new();
    find_libs(&build, msvc, &mut found);
    for lib in LIBS {
        let Some((_, dir)) = found.iter().find(|f| f.0 == *lib) else {
            panic!(
                "dxil-spirv library {lib} not found under {}",
                build.display()
            );
        };
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    cc::Build::new()
        .cpp(true)
        .std("c++14")
        .file("shim/dxil2spv.cpp")
        .include(&src)
        .warnings(false)
        .compile("bwp_shim");
    for lib in LIBS {
        println!("cargo:rustc-link-lib=static={lib}");
    }
    // Static archives link in order on GNU ld; name the leaf ones twice.
    if !msvc {
        for lib in ["dxil-utils", "dxil-debug"] {
            println!("cargo:rustc-link-lib=static={lib}");
        }
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
