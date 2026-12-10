use std::fmt::Write;
use std::path::PathBuf;

/// With `DXC` set (a dxc whose libdxil signs), the shaders are built to
/// DXIL here and embedded; otherwise the bench compiles them at run time.
fn main() {
    println!("cargo:rerun-if-changed=src/bench.hlsl");
    println!("cargo:rerun-if-env-changed=DXC");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let mut code = String::new();
    match std::env::var("DXC") {
        Ok(dxc) => {
            let mut arms = String::new();
            for (entry, profile, n) in [("vs", "vs_6_0", 16), ("ps", "ps_6_0", 16), ("cs", "cs_6_0", 8), ("ms", "ms_6_5", 16)] {
                for i in 0..n {
                    let file = out.join(format!("{entry}_{i}.dxil"));
                    let ok = std::process::Command::new(&dxc)
                        .args(["-T", profile, "-E", entry, "-D", &format!("VARIANT={}.0", i + 1), "-Fo"])
                        .arg(&file)
                        .arg("src/bench.hlsl")
                        .status()
                        .expect("run dxc")
                        .success();
                    assert!(ok, "dxc {entry} {i}");
                    writeln!(arms, "        ({entry:?}, {i}) => include_bytes!({:?}),", file.display().to_string()).unwrap();
                }
            }
            write!(
                code,
                "const DXIL: Option<fn(&str, usize) -> &'static [u8]> = Some(dxil);\nfn dxil(entry: &str, variant: usize) -> &'static [u8] {{\n    match (entry, variant) {{\n{arms}        _ => panic!(\"no DXIL for {{entry}} {{variant}}\"),\n    }}\n}}\n"
            )
            .unwrap();
        }
        Err(_) => code.push_str("const DXIL: Option<fn(&str, usize) -> &'static [u8]> = None;\n"),
    }
    std::fs::write(out.join("dxil.rs"), code).unwrap();
}
