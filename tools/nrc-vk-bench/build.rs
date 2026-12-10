//! Compiles every kernel variant with glslangValidator to SPIR-V 1.6
//! (`--target-env vulkan1.3`) and validates each module with
//! `spirv-val --target-env vulkan1.3`. Either tool failing fails the build.

use std::{env, fmt::Write as _, fs, path::PathBuf, process::Command};

fn variants() -> Vec<(String, &'static str, Vec<String>)> {
    let mut v = Vec::new();
    for tile in [16, 8] {
        for sg in [4, 2] {
            let pad = if sg == 4 { 8 } else { 0 };
            for acc in [16, 32] {
                let mut d = vec![format!("TILE={tile}"), format!("SG={sg}"), format!("PAD={pad}")];
                if acc == 16 {
                    d.push("ACC16".into());
                }
                v.push((format!("query_t{tile}_sg{sg}_acc{acc}"), "nrc_query.comp", d));
            }
            v.push((format!("train_t{tile}_sg{sg}"), "nrc_train.comp", vec![format!("TILE={tile}"), format!("SG={sg}"), "PAD=0".into()]));
        }
    }
    v.push(("adam".into(), "nrc_adam.comp", vec![]));
    v
}

fn tool(var: &str, name: &str) -> String {
    env::var(var).unwrap_or_else(|_| name.to_string())
}

fn main() {
    let dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("shaders");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed={}", dir.display());
    for e in fs::read_dir(&dir).unwrap() {
        println!("cargo:rerun-if-changed={}", e.unwrap().path().display());
    }
    let glslang = tool("GLSLANG_VALIDATOR", "glslangValidator");
    let spirv_val = tool("SPIRV_VAL", "spirv-val");
    let mut rs = String::new();
    for (name, src, defs) in variants() {
        let spv = out.join(format!("{name}.spv"));
        let mut cmd = Command::new(&glslang);
        cmd.arg("--target-env").arg("vulkan1.3").arg("-S").arg("comp");
        for d in &defs {
            cmd.arg(format!("-D{d}"));
        }
        cmd.arg(dir.join(src)).arg("-o").arg(&spv);
        let o = cmd.output().unwrap_or_else(|e| panic!("running {glslang}: {e} (set GLSLANG_VALIDATOR)"));
        if !o.status.success() {
            panic!("{name}: glslang failed\n{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        }
        let v = Command::new(&spirv_val)
            .arg("--target-env")
            .arg("vulkan1.3")
            .arg(&spv)
            .output()
            .unwrap_or_else(|e| panic!("running {spirv_val}: {e} (set SPIRV_VAL)"));
        if !v.status.success() {
            panic!("{name}: spirv-val failed\n{}{}", String::from_utf8_lossy(&v.stdout), String::from_utf8_lossy(&v.stderr));
        }
        writeln!(rs, "pub const {}: &[u8] = include_bytes!(r\"{}\");", name.to_uppercase(), spv.display()).unwrap();
    }
    fs::write(out.join("shaders.rs"), rs).unwrap();
}
