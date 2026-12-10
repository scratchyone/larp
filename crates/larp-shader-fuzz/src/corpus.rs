// SPDX-License-Identifier: GPL-3.0-or-later
//! Reading containers: larp's `created-shaders.bin` (`VICPSHD1`, then
//! `u32 length, bytes` per container) or a directory of container files.

use std::path::Path;

pub fn load(path: &Path) -> std::io::Result<Vec<Vec<u8>>> {
    if path.is_dir() {
        let mut names: Vec<_> = std::fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        names.sort();
        return names
            .iter()
            .filter(|p| p.is_file())
            .map(std::fs::read)
            .collect();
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

#[cfg(test)]
mod tests {
    use super::load;

    fn temp(name: &str) -> std::path::PathBuf {
        let p =
            std::env::temp_dir().join(format!("larp-fuzz-corpus-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        let _ = std::fs::remove_file(&p);
        p
    }

    #[test]
    fn reads_a_tagged_store_and_stops_at_a_torn_tail() {
        let mut bytes = b"VICPSHD1".to_vec();
        for c in [&b"abc"[..], &b""[..], &b"defgh"[..]] {
            bytes.extend((c.len() as u32).to_le_bytes());
            bytes.extend(c);
        }
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(b"torn");
        let p = temp("store.bin");
        std::fs::write(&p, &bytes).unwrap();
        let got = load(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!(got, vec![b"abc".to_vec(), Vec::new(), b"defgh".to_vec()]);
    }

    #[test]
    fn an_untagged_file_is_one_container_and_a_directory_is_read_in_name_order() {
        let f = temp("one.dxbc");
        std::fs::write(&f, b"DXBC...").unwrap();
        assert_eq!(load(&f).unwrap(), vec![b"DXBC...".to_vec()]);
        std::fs::remove_file(&f).unwrap();

        let d = temp("dir");
        std::fs::create_dir(&d).unwrap();
        std::fs::write(d.join("b"), b"2").unwrap();
        std::fs::write(d.join("a"), b"1").unwrap();
        std::fs::create_dir(d.join("c")).unwrap();
        let got = load(&d).unwrap();
        std::fs::remove_dir_all(&d).unwrap();
        assert_eq!(got, vec![b"1".to_vec(), b"2".to_vec()]);
    }
}
