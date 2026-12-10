//! Reading containers: larp's `created-shaders.bin` (`VICPSHD1`, then
//! `u32 length, bytes` per container) or a directory of container files.

use std::path::Path;

pub fn load(path: &Path) -> std::io::Result<Vec<Vec<u8>>> {
    if path.is_dir() {
        let mut names: Vec<_> = std::fs::read_dir(path)?.filter_map(|e| e.ok().map(|e| e.path())).collect();
        names.sort();
        return names.iter().filter(|p| p.is_file()).map(std::fs::read).collect();
    }
    let bytes = std::fs::read(path)?;
    if !bytes.starts_with(b"VICPSHD1") {
        return Ok(vec![bytes]);
    }
    let mut out = Vec::new();
    let mut o = 8;
    while o + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if o + n > bytes.len() {
            break;
        }
        out.push(bytes[o..o + n].to_vec());
        o += n;
    }
    Ok(out)
}
