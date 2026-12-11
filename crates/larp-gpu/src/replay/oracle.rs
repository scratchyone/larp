//! The oracle's file (`oracle.tsv` of a replay's output and of a capture's
//! `golden/`), proposed by HOME-3059 for the card-state helper's hashing
//! sink to write and `larp replay-diff` to read.
//!
//! One line per piece per frame, tab-separated, after a header line:
//!
//! `frame  kind  address  sub  variant  hash  meta_hash  checkpoint`
//!
//! - `frame`: the frame, from 0 (decimal).
//! - `kind`, `address`, `sub`, `variant`: the piece's
//!   [`super::card::Key`]: kind (decimal), the title's GPU address (hex,
//!   `0x`), subresource (decimal), variant (hex; several textures at one
//!   address tell apart by it, HOME-3058). The presented picture is kind
//!   [`PRESENT_KIND`], address 0.
//! - `hash`: blake3 of the piece's bytes, in hex. Only this is compared.
//! - `meta_hash`: blake3 of its bookkeeping (layout, flags), or `-`: two
//!   builds that only lay a piece out differently differ here alone.
//! - `checkpoint` (optional): where in the frame the hash was taken, when
//!   a sink hashes after passes too (a pass name, in the order the frame
//!   ran them); empty or missing for the frame's end. With them,
//!   `replay-diff` names the first checkpoint whose hashes differ.

use std::fmt::Write as _;

/// The kind of the presented picture's line.
pub const PRESENT_KIND: u16 = 0xffff;

/// The header line.
pub const HEADER: &str = "frame\tkind\taddress\tsub\tvariant\thash\tmeta_hash\tcheckpoint";

/// One hash of the oracle.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Entry {
    pub frame: u64,
    pub kind: u16,
    pub address: u64,
    pub sub: u32,
    pub variant: u64,
    pub hash: String,
    /// `-` where none was taken.
    pub meta_hash: String,
    /// Empty: the frame's end.
    pub checkpoint: String,
}

/// `entries` as lines (no header).
pub fn lines(entries: &[Entry]) -> String {
    let mut out = String::new();
    for e in entries {
        let _ = writeln!(
            out,
            "{}\t{}\t{:#x}\t{}\t{:#x}\t{}\t{}\t{}",
            e.frame, e.kind, e.address, e.sub, e.variant, e.hash, e.meta_hash, e.checkpoint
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
        anyhow::ensure!(
            (7..=8).contains(&f.len()),
            "oracle line {n}: {} fields, not 8",
            f.len()
        );
        let hexnum = |s: &str| {
            u64::from_str_radix(
                s.strip_prefix("0x")
                    .or_else(|| s.strip_prefix("0X"))
                    .unwrap_or(s),
                16,
            )
        };
        out.push(Entry {
            frame: f[0]
                .parse()
                .map_err(|_| anyhow::anyhow!("oracle line {n}: bad frame {:?}", f[0]))?,
            kind: f[1]
                .parse()
                .map_err(|_| anyhow::anyhow!("oracle line {n}: bad kind {:?}", f[1]))?,
            address: hexnum(f[2])
                .map_err(|_| anyhow::anyhow!("oracle line {n}: bad address {:?}", f[2]))?,
            sub: f[3]
                .parse()
                .map_err(|_| anyhow::anyhow!("oracle line {n}: bad subresource {:?}", f[3]))?,
            variant: hexnum(f[4])
                .map_err(|_| anyhow::anyhow!("oracle line {n}: bad variant {:?}", f[4]))?,
            hash: f[5].to_string(),
            meta_hash: f[6].to_string(),
            checkpoint: f.get(7).map_or(String::new(), |s| s.to_string()),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oracle_lines_round_trip_and_the_header_and_comments_are_skipped() {
        let e = |frame, kind, address, sub, variant, hash: &str, cp: &str| Entry {
            frame,
            kind,
            address,
            sub,
            variant,
            hash: hash.into(),
            meta_hash: "-".into(),
            checkpoint: cp.into(),
        };
        let entries = vec![
            e(0, 1, 0x1_0000_2000, 3, 0xdead, "ab", ""),
            e(0, 2, 0x40, 0, 0, "cd", "Frame/GBuffer"),
            e(1, PRESENT_KIND, 0, 0, 0, "ef", ""),
        ];
        let text = format!("{HEADER}\n# a comment\n{}", lines(&entries));
        assert!(
            text.contains("0\t1\t0x100002000\t3\t0xdead\tab\t-\t\n"),
            "{text}"
        );
        assert_eq!(parse(&text).unwrap(), entries);
        assert_eq!(
            parse("0\t1\t40\t0\t0\tab\t-\r\n").unwrap()[0].address,
            0x40,
            "seven fields, no 0x, CRLF"
        );
        assert!(parse("0\t1\tzz\t0\t0\tab\t-\n").is_err());
        assert!(parse("0\t1\t0x1\t0\t0\tab\n").is_err());
    }
}
