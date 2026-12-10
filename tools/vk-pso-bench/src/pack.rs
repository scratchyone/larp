//! larp's pipeline probe pack (`LARP_PSO_PROBE_DIR`, `LPPROBE1`), as `pso-probe` reads it.


const MAGIC: &[u8; 8] = b"LPPROBE1";

pub const KINDS: [&str; 4] = ["compute", "graphics", "mesh", "graphics-bounds"];

pub struct Sub {
    pub kind: i32,
    pub data: Vec<u8>,
}

pub struct Record {
    pub kind: u8,
    pub subs: Vec<Sub>,
    /// The record's bytes as the pack holds them, to write a subset pack.
    pub raw: Vec<u8>,
}

struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        if self.0.len() < n {
            return None;
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn bytes32(&mut self) -> Option<Vec<u8>> {
        let n = self.u32()? as usize;
        Some(self.take(n)?.to_vec())
    }
}

pub fn read(path: &str) -> Vec<Record> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("reading {path}: {e}"));
    assert!(bytes.starts_with(MAGIC), "{path} is not a probe pack");
    let mut r = Reader(&bytes[MAGIC.len()..]);
    let mut out = Vec::new();
    while let Some(body) = r.bytes32() {
        let parse = || -> Option<Record> {
            let mut b = Reader(&body);
            let kind = b.u8()?;
            let n = b.u16()? as usize;
            b.take(n)?;
            b.bytes32()?;
            b.bytes32()?;
            let count = b.u32()?;
            let mut subs = Vec::new();
            for _ in 0..count {
                let kind = b.u32()? as i32;
                let data = b.bytes32()?;
                subs.push(Sub { kind, data });
            }
            Some(Record { kind, subs, raw: body.clone() })
        };
        match parse() {
            Some(rec) => out.push(rec),
            None => break,
        }
    }
    out
}

/// A pack of the given record bodies, readable by `read` and by `pso-probe`.
pub fn write(path: &std::path::Path, bodies: &[&[u8]]) -> std::io::Result<()> {
    let mut out = MAGIC.to_vec();
    for b in bodies {
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    }
    std::fs::write(path, out)
}


