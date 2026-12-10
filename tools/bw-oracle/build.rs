//! Compiles the test shaders with dxc (on PATH, or $DXC).
use std::process::Command;

fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    let dxc = std::env::var("DXC").unwrap_or_else(|_| "dxc".into());
    let jobs: &[(&str, &str, &[&str])] = &[
        ("f16.hlsl", "f16_legacy", &["-T", "cs_6_0"]),
        ("f16.hlsl", "f16_half", &["-T", "cs_6_2", "-enable-16bit-types", "-DHALF"]),
        ("minmax.hlsl", "minmax", &["-T", "cs_6_0"]),
        ("fmt.hlsl", "fmt", &["-T", "cs_6_0"]),
        ("med3.hlsl", "med3", &["-T", "cs_6_0"]),
        ("h2f.hlsl", "h2f", &["-T", "cs_6_0"]),
    ];
    for (src, name, args) in jobs {
        println!("cargo:rerun-if-changed=shaders/{src}");
        let st = Command::new(&dxc)
            .args(*args)
            .args(["-E", "main", "-O3", "-Ishaders", &format!("shaders/{src}"), "-Fo", &format!("{out}/{name}.dxil")])
            .status()
            .expect("run dxc");
        assert!(st.success(), "dxc failed on {src} ({name})");
    }
    println!("cargo:rerun-if-changed=shaders/f16ref.hlsli");
}
