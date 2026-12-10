//! Build script for the permanent thin `larp.exe` host stub.
//!
//! Exports the D3D12 Agility SDK 620 data symbols (`D3D12SDKVersion` and
//! `D3D12SDKPath`) and embeds the GTA VI HiDPI application icon
//! (`apps/larp/assets/gta6-logo.ico`) directly into the PE `.rsrc` section
//! so `larp.exe` stays permanent and never needs to be rebuilt when
//! `larp_engine.dll` changes.

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKVersion,DATA");
        println!("cargo:rustc-link-arg-bins=/EXPORT:D3D12SDKPath,DATA");
        println!("cargo:rustc-link-arg-bins=/SUBSYSTEM:CONSOLE");
        println!("cargo:rustc-link-arg-bins=/STACK:0x100000,0x1000");
        println!("cargo:rustc-link-arg-bins=msvcrt.lib");
        println!("cargo:rustc-link-arg-bins=vcruntime.lib");
        println!("cargo:rustc-link-arg-bins=ucrt.lib");
        println!("cargo:rustc-link-arg-bins=kernel32.lib");
        embed_app_icon();
    }
}

/// Compiles `../larp/assets/gta6-logo.ico` into a standard Win32 binary `.res`
/// file (`RT_ICON` 1..=N + `RT_GROUP_ICON` ID 1) and passes it to the MSVC
/// linker (`link.exe` / `lld-link` / `cargo-xwin`), requiring no external
/// `rc.exe` or `llvm-rc`.
fn embed_app_icon() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ico_path = manifest_dir
        .join("..")
        .join("larp")
        .join("assets")
        .join("gta6-logo.ico");
    println!("cargo:rerun-if-changed={}", ico_path.display());
    let ico = std::fs::read(&ico_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", ico_path.display()));
    let res = match build_icon_res(&ico) {
        Ok(bytes) => bytes,
        Err(msg) => panic!("invalid {}: {msg}", ico_path.display()),
    };
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let res_path = out_dir.join("larp-icon.res");
    std::fs::write(&res_path, res).expect("failed to write larp-icon.res");
    println!("cargo:rustc-link-arg-bins={}", res_path.display());
}

fn build_icon_res(ico: &[u8]) -> Result<Vec<u8>, &'static str> {
    if ico.len() < 6 {
        return Err("truncated ICONDIR header");
    }
    let reserved = u16::from_le_bytes([ico[0], ico[1]]);
    let ico_type = u16::from_le_bytes([ico[2], ico[3]]);
    let count = u16::from_le_bytes([ico[4], ico[5]]) as usize;
    if reserved != 0 || ico_type != 1 || count == 0 {
        return Err("not a valid ICO file");
    }
    let dir_end = 6 + count * 16;
    if ico.len() < dir_end {
        return Err("truncated ICONDIRENTRY table");
    }

    let mut res = Vec::with_capacity(ico.len() + 512);
    append_res_entry(&mut res, 0, 0, 0, 0, &[]);

    let mut group = Vec::with_capacity(6 + count * 14);
    group.extend_from_slice(&0u16.to_le_bytes());
    group.extend_from_slice(&1u16.to_le_bytes());
    group.extend_from_slice(&(count as u16).to_le_bytes());

    for i in 0..count {
        let entry = &ico[6 + i * 16..6 + (i + 1) * 16];
        let size = u32::from_le_bytes([entry[8], entry[9], entry[10], entry[11]]) as usize;
        let offset = u32::from_le_bytes([entry[12], entry[13], entry[14], entry[15]]) as usize;
        let end = offset.checked_add(size).ok_or("icon entry offset overflow")?;
        if end > ico.len() {
            return Err("icon entry exceeds file length");
        }
        let icon_id = (i + 1) as u16;
        // RT_ICON = 3, MOVEABLE | DISCARDABLE = 0x1010, en-US = 0x0409.
        append_res_entry(&mut res, 3, icon_id, 0x1010, 0x0409, &ico[offset..end]);
        group.extend_from_slice(&entry[..12]);
        group.extend_from_slice(&icon_id.to_le_bytes());
    }

    // RT_GROUP_ICON = 14, ID = 1 (default app icon), MOVEABLE | PURE | DISCARDABLE = 0x1030.
    append_res_entry(&mut res, 14, 1, 0x1030, 0x0409, &group);
    Ok(res)
}

fn append_res_entry(
    out: &mut Vec<u8>,
    res_type: u16,
    res_id: u16,
    memory_flags: u16,
    language_id: u16,
    data: &[u8],
) {
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&32u32.to_le_bytes());
    out.extend_from_slice(&0xFFFFu16.to_le_bytes());
    out.extend_from_slice(&res_type.to_le_bytes());
    out.extend_from_slice(&0xFFFFu16.to_le_bytes());
    out.extend_from_slice(&res_id.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&memory_flags.to_le_bytes());
    out.extend_from_slice(&language_id.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(data);
    while out.len() % 4 != 0 {
        out.push(0);
    }
}
