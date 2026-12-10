//! The oracle's file (`oracle.tsv` of a replay's output and of a capture's
//! `golden/`), proposed by HOME-3059 for the card-state helper's hashing
//! sink to write and `larp replay-diff` to read.
//!
//! One line per piece per frame, tab-separated, after a header line:
//!
//! `frame  kind  address  sub  hash  [checkpoint]`
//!
//! - `frame`: the window's frame, from 0 (decimal).
//! - `kind`, `address`, `sub`: the piece's [`super::card::Key`]: kind
//!   (decimal), the title's GPU address (hex, `0x`), subresource (decimal).
//!   The presented picture is kind [`PRESENT_KIND`], address 0.
//! - `hash`: the piece's hash in hex (any width; blake3's 64 digits
//!   proposed).
//! - `checkpoint` (optional): where in the frame the hash was taken, when
//!   a sink hashes after passes too (a pass name, in the order the frame
//!   ran them); empty or missing for the frame's end. With them,
//!   `replay-diff` names the first checkpoint whose hashes differ.

use std::fmt::Write as _;

/// The kind of the presented picture's line.
pub const PRESENT_KIND: u16 = 0xffff;

/// The header line.
pub const HEADER: &str = "frame\tkind\taddress\tsub\thash\tcheckpoint";

/// One hash of the oracle.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Entry {
    pub frame: u64,
    pub kind: u16,
    pub address: u64,
    pub sub: u32,
    pub hash: String,
    /// Empty: the frame's end.
    pub checkpoint: String,
}

/// `entries` as lines (no header).
pub fn lines(entries: &[Entry]) -> String {
    let mut out = String::new();
    for e in entries {
        let _ = writeln!(
            out,
            "{}\t{}\t{:#x}\t{}\t{}\t{}",
            e.frame, e.kind, e.address, e.sub, e.hash, e.checkpoint
        );
    }
    out
}

/// Reads an `oracle.tsv`, in its order. A first line that does not start
/// with a number is a header; `#` lines are comments.
pub fn parse(text: &str) -> anyhow::Result<Vec<Entry>> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let n = i + 1;
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if i == 0 && f[0].parse::<u64>().is_err() {
            continue;
        }
        anyhow::ensure!((5..=6).contains(&f.len()), "oracle line {n}: {} fields, not 5 or 6", f.len());
        let address = f[2].strip_prefix("0x").or_else(|| f[2].strip_prefix("0X")).unwrap_or(f[2]);
        out.push(Entry {
            frame: f[0].parse().map_err(|_| anyhow::anyhow!("oracle line {n}: bad frame {:?}", f[0]))?,
            kind: f[1].parse().map_err(|_| anyhow::anyhow!("oracle line {n}: bad kind {:?}", f[1]))?,
            address: u64::from_str_radix(address, 16)
                .map_err(|_| anyhow::anyhow!("oracle line {n}: bad address {:?}", f[2]))?,
            sub: f[3].parse().map_err(|_| anyhow::anyhow!("oracle line {n}: bad subresource {:?}", f[3]))?,
            hash: f[4].to_string(),
            checkpoint: f.get(5).map_or(String::new(), |s| s.to_string()),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oracle_lines_round_trip_and_the_header_and_comments_are_skipped() {
        let entries = vec![
            Entry { frame: 0, kind: 1, address: 0x1_0000_2000, sub: 3, hash: "ab".into(), checkpoint: String::new() },
            Entry { frame: 0, kind: 2, address: 0x40, sub: 0, hash: "cd".into(), checkpoint: "Frame/GBuffer".into() },
            Entry { frame: 1, kind: PRESENT_KIND, address: 0, sub: 0, hash: "ef".into(), checkpoint: String::new() },
        ];
        let text = format!("{HEADER}\n# a comment\n{}", lines(&entries));
        assert!(text.contains("0\t1\t0x100002000\t3\tab\t\n"), "{text}");
        assert_eq!(parse(&text).unwrap(), entries);
        assert_eq!(parse("0\t1\t40\t0\tab\r\n").unwrap()[0].address, 0x40, "five fields, no 0x, CRLF");
        assert!(parse("0\t1\tzz\t0\tab\n").is_err());
        assert!(parse("0\t1\t0x1\n").is_err());
    }
}
