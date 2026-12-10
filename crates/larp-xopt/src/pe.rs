//! The parts of a PE32+ image the optimiser reads and writes.

use anyhow::{Context, Result, bail};

#[derive(Clone, Debug)]
pub struct Section {
    pub name: String,
    pub va: u32,
    pub vsize: u32,
    pub raw: u32,
    pub rsize: u32,
    pub chars: u32,
}

pub const SCN_CODE: u32 = 0x20;
pub const SCN_EXEC: u32 = 0x2000_0000;
pub const SCN_READ: u32 = 0x4000_0000;
pub const SCN_INIT_DATA: u32 = 0x40;

pub const DIR_EXCEPTION: usize = 3;
pub const DIR_BASERELOC: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RuntimeFunction {
    pub begin: u32,
    pub end: u32,
    pub unwind: u32,
}

#[derive(Clone, Debug)]
pub struct Unwind {
    pub version: u8,
    pub flags: u8,
    pub prolog: u8,
    pub count: u8,
    pub frame: u8,
    pub codes: Vec<u16>,
    /// Bytes of the UNWIND_INFO up to and including the codes (aligned to 4).
    pub len: u32,
    pub chained: Option<RuntimeFunction>,
    pub handler: Option<u32>,
}

pub const UNW_EHANDLER: u8 = 1;
pub const UNW_UHANDLER: u8 = 2;
pub const UNW_CHAININFO: u8 = 4;

#[derive(Clone)]
pub struct Pe {
    pub data: Vec<u8>,
    pub pe_off: usize,
    pub opt_off: usize,
    pub image_base: u64,
    pub section_align: u32,
    pub file_align: u32,
    pub size_of_image: u32,
    pub size_of_headers: u32,
    pub sections: Vec<Section>,
}

fn u16_at(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(d[o..o + 2].try_into().unwrap())
}
fn u32_at(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(d[o..o + 4].try_into().unwrap())
}
fn u64_at(d: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(d[o..o + 8].try_into().unwrap())
}

impl Pe {
    pub fn parse(data: Vec<u8>) -> Result<Pe> {
        if data.len() < 0x40 || &data[0..2] != b"MZ" {
            bail!("not an MZ image");
        }
        let pe_off = u32_at(&data, 0x3c) as usize;
        if &data[pe_off..pe_off + 4] != b"PE\0\0" {
            bail!("no PE signature");
        }
        let nsec = u16_at(&data, pe_off + 6) as usize;
        let opt_size = u16_at(&data, pe_off + 20) as usize;
        let opt_off = pe_off + 24;
        if u16_at(&data, opt_off) != 0x20b {
            bail!("not PE32+");
        }
        let image_base = u64_at(&data, opt_off + 24);
        let section_align = u32_at(&data, opt_off + 32);
        let file_align = u32_at(&data, opt_off + 36);
        let size_of_image = u32_at(&data, opt_off + 56);
        let size_of_headers = u32_at(&data, opt_off + 60);
        let mut sections = Vec::new();
        for i in 0..nsec {
            let o = opt_off + opt_size + i * 40;
            let name = String::from_utf8_lossy(&data[o..o + 8]).trim_end_matches('\0').to_string();
            sections.push(Section {
                name,
                vsize: u32_at(&data, o + 8),
                va: u32_at(&data, o + 12),
                rsize: u32_at(&data, o + 16),
                raw: u32_at(&data, o + 20),
                chars: u32_at(&data, o + 36),
            });
        }
        Ok(Pe { data, pe_off, opt_off, image_base, section_align, file_align, size_of_image, size_of_headers, sections })
    }

    /// A view of a mapped image (`image` holds its bytes from the base, the
    /// image mapped at `base`): sections read at their RVAs.
    pub fn from_memory(image: Vec<u8>, base: u64) -> Result<Pe> {
        let mut pe = Pe::parse(image)?;
        pe.image_base = base;
        for s in &mut pe.sections {
            s.raw = s.va;
            s.rsize = s.vsize.min(pe.data.len() as u32 - s.va);
        }
        Ok(pe)
    }

    /// The same view with `code` mapped at `rva` as one more section (only
    /// in this view: no header is written), as code placed beside the image.
    pub fn with_code_at(&self, rva: u32, code: &[u8]) -> Pe {
        let mut pe = self.clone();
        if pe.data.len() < rva as usize {
            pe.data.resize(rva as usize, 0);
        }
        pe.data.truncate(rva as usize);
        pe.data.extend_from_slice(code);
        pe.sections.push(Section { name: ".xtext".into(), va: rva, vsize: code.len() as u32, raw: rva, rsize: code.len() as u32, chars: SCN_CODE | SCN_EXEC | SCN_READ });
        pe
    }

    pub fn dir(&self, i: usize) -> (u32, u32) {
        let o = self.opt_off + 112 + i * 8;
        (u32_at(&self.data, o), u32_at(&self.data, o + 4))
    }

    pub fn set_dir(&mut self, i: usize, rva: u32, size: u32) {
        let o = self.opt_off + 112 + i * 8;
        self.data[o..o + 4].copy_from_slice(&rva.to_le_bytes());
        self.data[o + 4..o + 8].copy_from_slice(&size.to_le_bytes());
    }

    pub fn section_of(&self, rva: u32) -> Option<&Section> {
        self.sections.iter().find(|s| rva >= s.va && rva < s.va + s.vsize.max(s.rsize))
    }

    /// File offset of `rva` with `len` bytes present in the file.
    pub fn off(&self, rva: u32, len: u32) -> Option<usize> {
        let s = self.section_of(rva)?;
        let within = rva - s.va;
        if within + len > s.rsize {
            return None;
        }
        Some((s.raw + within) as usize)
    }

    pub fn bytes(&self, rva: u32, len: u32) -> Option<&[u8]> {
        let o = self.off(rva, len)?;
        Some(&self.data[o..o + len as usize])
    }

    pub fn bytes_mut(&mut self, rva: u32, len: u32) -> Option<&mut [u8]> {
        let o = self.off(rva, len)?;
        Some(&mut self.data[o..o + len as usize])
    }

    pub fn read_u32(&self, rva: u32) -> Option<u32> {
        self.bytes(rva, 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    }

    pub fn read_u64(&self, rva: u32) -> Option<u64> {
        self.bytes(rva, 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()))
    }

    pub fn is_exec(&self, rva: u32) -> bool {
        self.section_of(rva).is_some_and(|s| s.chars & SCN_EXEC != 0)
    }

    pub fn pdata(&self) -> Vec<RuntimeFunction> {
        let (rva, size) = self.dir(DIR_EXCEPTION);
        let mut out = Vec::with_capacity(size as usize / 12);
        for k in 0..size / 12 {
            let Some(b) = self.bytes(rva + 12 * k, 12) else { break };
            out.push(RuntimeFunction {
                begin: u32_at(b, 0),
                end: u32_at(b, 4),
                unwind: u32_at(b, 8),
            });
        }
        out
    }

    pub fn unwind(&self, rva: u32) -> Option<Unwind> {
        let h = self.bytes(rva, 4)?;
        let version = h[0] & 7;
        let flags = h[0] >> 3;
        let prolog = h[1];
        let count = h[2];
        let frame = h[3];
        let codes_b = self.bytes(rva + 4, count as u32 * 2)?;
        let codes = (0..count as usize).map(|i| u16_at(codes_b, 2 * i)).collect();
        let after = rva + 4 + ((count as u32 + 1) & !1) * 2;
        let mut chained = None;
        let mut handler = None;
        if flags & UNW_CHAININFO != 0 {
            let b = self.bytes(after, 12)?;
            chained = Some(RuntimeFunction { begin: u32_at(b, 0), end: u32_at(b, 4), unwind: u32_at(b, 8) });
        } else if flags & (UNW_EHANDLER | UNW_UHANDLER) != 0 {
            handler = Some(self.read_u32(after)?);
        }
        Some(Unwind { version, flags, prolog, count, frame, codes, len: after - rva, chained, handler })
    }

    /// RVAs of the image's 64-bit absolute fixups.
    pub fn relocs(&self) -> Result<Vec<u32>> {
        let (rva, size) = self.dir(DIR_BASERELOC);
        let mut out = Vec::new();
        let mut p = 0;
        while p + 8 <= size {
            let page = self.read_u32(rva + p).context("reloc block")?;
            let bsize = self.read_u32(rva + p + 4).context("reloc block")?;
            if bsize < 8 {
                break;
            }
            let entries = self.bytes(rva + p + 8, bsize - 8).context("reloc entries")?;
            for e in entries.chunks_exact(2) {
                let v = u16::from_le_bytes([e[0], e[1]]);
                match v >> 12 {
                    0 => {}
                    10 => out.push(page + (v & 0xfff) as u32),
                    t => bail!("unsupported base relocation type {t}"),
                }
            }
            p += bsize;
        }
        out.sort_unstable();
        Ok(out)
    }

    /// Appends a section (headers must have room); returns its RVA.
    pub fn add_section(&mut self, name: &str, mut body: Vec<u8>, chars: u32) -> Result<u32> {
        let nsec = self.sections.len();
        let opt_size = u16_at(&self.data, self.pe_off + 20) as usize;
        let hdr = self.opt_off + opt_size + nsec * 40;
        let first_raw = self.sections.iter().filter(|s| s.rsize > 0).map(|s| s.raw).min().unwrap_or(u32::MAX);
        if hdr + 40 > self.size_of_headers.min(first_raw) as usize {
            bail!("no room in the headers for another section header");
        }
        if self.data[hdr..hdr + 40].iter().any(|&b| b != 0) {
            bail!("the bytes after the section table are in use");
        }
        let align = |v: u32, a: u32| v.div_ceil(a) * a;
        let va = align(self.size_of_image, self.section_align);
        let vsize = body.len() as u32;
        let rsize = align(vsize, self.file_align);
        body.resize(rsize as usize, 0);
        // Raw data after everything in the file, keeping any overlay out of the way.
        let end_of_sections = self.sections.iter().map(|s| s.raw + s.rsize).max().unwrap_or(0);
        if (end_of_sections as usize) < self.data.len() {
            bail!("the image has an overlay after its sections");
        }
        let raw = align(self.data.len() as u32, self.file_align);
        self.data.resize(raw as usize, 0);
        self.data.extend_from_slice(&body);
        let mut h = [0u8; 40];
        let nb = name.as_bytes();
        h[..nb.len().min(8)].copy_from_slice(&nb[..nb.len().min(8)]);
        h[8..12].copy_from_slice(&vsize.to_le_bytes());
        h[12..16].copy_from_slice(&va.to_le_bytes());
        h[16..20].copy_from_slice(&rsize.to_le_bytes());
        h[20..24].copy_from_slice(&raw.to_le_bytes());
        h[36..40].copy_from_slice(&chars.to_le_bytes());
        self.data[hdr..hdr + 40].copy_from_slice(&h);
        let n = (nsec + 1) as u16;
        self.data[self.pe_off + 6..self.pe_off + 8].copy_from_slice(&n.to_le_bytes());
        self.size_of_image = align(va + vsize, self.section_align);
        let soi = self.size_of_image;
        self.data[self.opt_off + 56..self.opt_off + 60].copy_from_slice(&soi.to_le_bytes());
        // No checksum: the loader ignores it for user-mode images.
        self.data[self.opt_off + 64..self.opt_off + 68].copy_from_slice(&0u32.to_le_bytes());
        self.sections.push(Section { name: name.to_string(), va, vsize, raw, rsize, chars });
        Ok(va)
    }

    /// RVA where the next added section would start.
    pub fn next_section_rva(&self) -> u32 {
        self.size_of_image.div_ceil(self.section_align) * self.section_align
    }
}
