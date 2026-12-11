//! Packed captures (`calls.pack`): the record stream of `calls.bin`, made
//! smaller, which decodes back to the same bytes.
//!
//! Title memory ([`Ev::Memory`](super::rec::Ev)) is most of a capture, and
//! most of it is pages the title wrote again with few bytes changed, or
//! bytes another address already holds. So each memory record is cut into
//! 4 KiB cells of the address space, and every cell's bytes are sent as one
//! of:
//! - `SAME`: what this cell last held (nothing sent);
//! - `COPY`: what another cell holds now (its index sent);
//! - `XOR`: the bytes xor what this cell last held (mostly zeros);
//! - `RAW`: the bytes.
//!
//! "What a cell last held" is a shadow both sides keep the same way: the
//! last bytes sent for the cell (zeros where none were), for at most
//! `cache` cells, the least recently sent given up first. The packer looks
//! things up; the unpacker only follows. Other records are kept as they are.
//!
//! The transformed records are cut into blocks (at record boundaries, at
//! about `block` bytes of `calls.bin` or of transformed records, whichever
//! comes first, so the unpacker's buffers stay small), and each block is one zstd frame (with its
//! checksum), compressed on worker threads. The unpacker reads ahead:
//! worker threads decompress blocks, one thread undoes the cells in order,
//! and the player takes whole blocks of records.
//!
//! The file: [`MAGIC`], `version: u32`, `cell_shift: u32`, `cache: u64`
//! (cells), `block: u64`; then blocks, each `frame_len: u32, packed_len:
//! u32, out_len: u32` and the frame; then `0: u32` and the trailer:
//! `out_bytes: u64` (of `calls.bin`, its magic included), `records: u64`,
//! `blake3: [u8; 32]` (of `calls.bin`).

use std::collections::{BTreeMap, HashMap};
use std::io::{self, Read, Write};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use super::rec::{Ev, HEADER, MAGIC as STREAM_MAGIC, T_EVENT};

/// A packed stream's first bytes.
pub const MAGIC: &[u8; 8] = b"LARPRZ01";
const VERSION: u32 = 1;
const CELL_SHIFT: u32 = 12;
const CELL: usize = 1 << CELL_SHIFT;

const OP_RAW: u8 = 0;
const OP_XOR: u8 = 1;
const OP_SAME: u8 = 2;
const OP_COPY: u8 = 3;

/// The memory record's fixed part: `address: u64, len: u32`.
const MEM_HEAD: usize = 12;

/// How a capture is packed.
#[derive(Clone, Debug)]
pub struct Options {
    /// zstd level.
    pub level: i32,
    /// Compressing threads.
    pub threads: usize,
    /// Bytes of records per block (about; `calls.bin`'s or transformed,
    /// whichever fills first).
    pub block: usize,
    /// Cells the shadow keeps (4 KiB each).
    pub cache: u64,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            level: 3,
            threads: 4,
            block: 32 << 20,
            cache: (256u64 << 20) / CELL as u64,
        }
    }
}

/// What packing did.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub records: u64,
    pub memory_records: u64,
    /// `calls.bin`'s bytes (magic included).
    pub out_bytes: u64,
    /// After the cell transform, before zstd.
    pub packed_bytes: u64,
    /// The file.
    pub file_bytes: u64,
    pub blocks: u64,
    /// Memory bytes by op (`RAW`, `XOR`, `SAME`, `COPY`).
    pub op_bytes: [u64; 4],
    pub op_cells: [u64; 4],
}

impl Stats {
    pub fn text(&self) -> String {
        let mb = |b: u64| b as f64 / 1e6;
        format!(
            "records {} (memory {}), calls.bin {:.1} MB -> transformed {:.1} MB -> packed {:.1} MB ({:.2}x) in {} blocks; \
             memory bytes raw {:.1} MB xor {:.1} MB same {:.1} MB copy {:.1} MB",
            self.records,
            self.memory_records,
            mb(self.out_bytes),
            mb(self.packed_bytes),
            mb(self.file_bytes),
            self.out_bytes as f64 / self.file_bytes.max(1) as f64,
            self.blocks,
            mb(self.op_bytes[0]),
            mb(self.op_bytes[1]),
            mb(self.op_bytes[2]),
            mb(self.op_bytes[3]),
        )
    }
}

#[derive(Clone, Copy, Default)]
struct Fx;

#[derive(Default)]
struct FxHasher(u64);

impl std::hash::Hasher for FxHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl std::hash::BuildHasher for Fx {
    type Hasher = FxHasher;
    fn build_hasher(&self) -> FxHasher {
        FxHasher(0)
    }
}

const NONE: u32 = u32::MAX;
const CHUNK_CELLS: usize = 256;

/// The cells both sides keep: the last bytes of up to `cap` cells, least
/// recently written given up first.
struct Shadow {
    map: HashMap<u64, u32, Fx>,
    chunks: Vec<Box<[u8]>>,
    key: Vec<u64>,
    prev: Vec<u32>,
    next: Vec<u32>,
    /// Most recently written.
    head: u32,
    /// Least recently written.
    tail: u32,
    cap: u64,
}

impl Shadow {
    fn new(cap: u64) -> Shadow {
        Shadow {
            map: HashMap::default(),
            chunks: Vec::new(),
            key: Vec::new(),
            prev: Vec::new(),
            next: Vec::new(),
            head: NONE,
            tail: NONE,
            cap: cap.clamp(1, u64::from(u32::MAX - 1)),
        }
    }

    #[inline]
    fn bytes(&self, slot: u32) -> &[u8] {
        let s = slot as usize;
        let at = (s % CHUNK_CELLS) * CELL;
        &self.chunks[s / CHUNK_CELLS][at..at + CELL]
    }

    #[inline]
    fn bytes_mut(&mut self, slot: u32) -> &mut [u8] {
        let s = slot as usize;
        let at = (s % CHUNK_CELLS) * CELL;
        &mut self.chunks[s / CHUNK_CELLS][at..at + CELL]
    }

    #[inline]
    fn get(&self, cell: u64) -> Option<&[u8]> {
        self.map.get(&cell).map(|&s| self.bytes(s))
    }

    fn unlink(&mut self, s: u32) {
        let (p, n) = (self.prev[s as usize], self.next[s as usize]);
        if p == NONE {
            self.head = n
        } else {
            self.next[p as usize] = n
        }
        if n == NONE {
            self.tail = p
        } else {
            self.prev[n as usize] = p
        }
    }

    fn push_front(&mut self, s: u32) {
        self.prev[s as usize] = NONE;
        self.next[s as usize] = self.head;
        if self.head != NONE {
            self.prev[self.head as usize] = s;
        }
        self.head = s;
        if self.tail == NONE {
            self.tail = s;
        }
    }

    /// The cell's slot to write, most recent from now (a new one holds
    /// zeros; the least recent cell is given up for it when full), and the
    /// cell given up.
    fn write(&mut self, cell: u64) -> (u32, Option<u64>) {
        if let Some(&s) = self.map.get(&cell) {
            if self.head != s {
                self.unlink(s);
                self.push_front(s);
            }
            return (s, None);
        }
        let (s, gone) = if (self.key.len() as u64) < self.cap {
            let s = self.key.len() as u32;
            if s as usize % CHUNK_CELLS == 0 {
                self.chunks
                    .push(vec![0u8; CHUNK_CELLS * CELL].into_boxed_slice());
            }
            self.key.push(cell);
            self.prev.push(NONE);
            self.next.push(NONE);
            (s, None)
        } else {
            let s = self.tail;
            self.unlink(s);
            let old = self.key[s as usize];
            self.map.remove(&old);
            self.key[s as usize] = cell;
            self.bytes_mut(s).fill(0);
            (s, Some(old))
        };
        self.map.insert(cell, s);
        self.push_front(s);
        (s, gone)
    }
}

#[inline]
fn hash_cell(b: &[u8]) -> u64 {
    let mut h = [0u64; 4];
    for w in b.chunks_exact(32) {
        for k in 0..4 {
            let v = u64::from_le_bytes(w[k * 8..k * 8 + 8].try_into().unwrap());
            h[k] = (h[k] ^ v)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .rotate_left(29);
        }
    }
    (h[0] ^ h[1].rotate_left(17) ^ h[2].rotate_left(31) ^ h[3].rotate_left(47))
        .wrapping_mul(0xff51_afd7_ed55_8ccd)
}

/// Nonzero 8-byte words of `a` and of `a ^ b`.
#[inline]
fn nonzero(a: &[u8], b: &[u8]) -> (usize, usize) {
    let (mut raw, mut xor) = (0, 0);
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (x, y) in (&mut ca).zip(&mut cb) {
        let x = u64::from_le_bytes(x.try_into().unwrap());
        let y = u64::from_le_bytes(y.try_into().unwrap());
        raw += usize::from(x != 0);
        xor += usize::from(x != y);
    }
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        raw += usize::from(*x != 0);
        xor += usize::from(x != y);
    }
    (raw, xor)
}

/// Each cell piece of `[at, at + len)`: (cell, offset in it, bytes).
#[inline]
fn pieces(at: u64, len: usize, mut f: impl FnMut(u64, usize, usize, usize)) {
    let end = at + len as u64;
    let mut p = at;
    let mut done = 0;
    while p < end {
        let cell = p >> CELL_SHIFT;
        let off = (p & (CELL as u64 - 1)) as usize;
        let n = (CELL - off).min((end - p) as usize);
        f(cell, off, n, done);
        p += n as u64;
        done += n;
    }
}

fn is_memory(body: &[u8]) -> bool {
    body.len() >= HEADER + MEM_HEAD
        && body[12] == T_EVENT
        && u16::from_le_bytes([body[13], body[14]]) == Ev::Memory as u16
}

/// The packer's side of the transform.
struct Encoder {
    shadow: Shadow,
    /// Full cells by their bytes' hash (checked before use: stale entries
    /// stay until rebuilt).
    index: HashMap<u64, u64, Fx>,
    ops: Vec<u8>,
    refs: Vec<u8>,
    rest: Vec<u8>,
    stats: Stats,
}

impl Encoder {
    fn new(cache: u64) -> Encoder {
        Encoder {
            shadow: Shadow::new(cache),
            index: HashMap::default(),
            ops: Vec::new(),
            refs: Vec::new(),
            rest: Vec::new(),
            stats: Stats::default(),
        }
    }

    /// Appends one record (`len` and body) to `out`, transformed.
    fn record(&mut self, rec: &[u8], out: &mut Vec<u8>) {
        let body = &rec[4..];
        self.stats.records += 1;
        if !is_memory(body) {
            out.extend_from_slice(rec);
            return;
        }
        self.stats.memory_records += 1;
        let payload = &body[HEADER..];
        let at = u64::from_le_bytes(payload[..8].try_into().unwrap());
        let len = u32::from_le_bytes(payload[8..12].try_into().unwrap()) as usize;
        let bytes = &payload[MEM_HEAD..MEM_HEAD + len];
        self.ops.clear();
        self.refs.clear();
        self.rest.clear();
        let Encoder {
            shadow,
            index,
            ops,
            refs,
            rest,
            stats,
        } = self;
        pieces(at, len, |cell, off, n, done| {
            let new = &bytes[done..done + n];
            let cur = shadow.get(cell).map(|c| &c[off..off + n]);
            let op = match cur {
                Some(c) if c == new => OP_SAME,
                None if new.iter().all(|&b| b == 0) => OP_SAME,
                _ => {
                    let mut op = None;
                    let h = (n == CELL).then(|| hash_cell(new));
                    if let Some(h) = h
                        && let Some(&src) = index.get(&h)
                        && src != cell
                        && shadow.get(src) == Some(new)
                    {
                        refs.extend_from_slice(&src.to_le_bytes());
                        op = Some(OP_COPY);
                    }
                    match op {
                        Some(op) => op,
                        None => {
                            let (raw, xor) = match cur {
                                Some(c) => nonzero(new, c),
                                None => (1, 1),
                            };
                            if xor < raw {
                                let c = cur.unwrap();
                                rest.extend(new.iter().zip(c).map(|(a, b)| a ^ b));
                                OP_XOR
                            } else {
                                rest.extend_from_slice(new);
                                OP_RAW
                            }
                        }
                    }
                }
            };
            ops.push(op);
            stats.op_bytes[op as usize] += n as u64;
            stats.op_cells[op as usize] += 1;
            let (slot, _) = shadow.write(cell);
            if op != OP_SAME {
                shadow.bytes_mut(slot)[off..off + n].copy_from_slice(new);
                if n == CELL {
                    index.insert(hash_cell(new), cell);
                }
            }
        });
        if self.index.len() as u64 > 4 * self.shadow.cap.max(1 << 16) {
            self.reindex();
        }
        let packed_body = HEADER + MEM_HEAD + self.ops.len() + self.refs.len() + self.rest.len();
        out.extend_from_slice(&(packed_body as u32).to_le_bytes());
        out.extend_from_slice(&body[..HEADER + MEM_HEAD]);
        out.extend_from_slice(&self.ops);
        out.extend_from_slice(&self.refs);
        out.extend_from_slice(&self.rest);
    }

    fn reindex(&mut self) {
        self.index.clear();
        for (&cell, &slot) in &self.shadow.map {
            self.index.insert(hash_cell(self.shadow.bytes(slot)), cell);
        }
    }
}

/// The unpacker's side of the transform.
struct Decoder {
    shadow: Shadow,
}

impl Decoder {
    /// Appends the original of each transformed record in `packed` to `out`;
    /// the records.
    fn block(&mut self, packed: &[u8], out: &mut Vec<u8>) -> io::Result<u64> {
        let bad =
            |what: &str| io::Error::new(io::ErrorKind::InvalidData, format!("calls.pack: {what}"));
        let mut at = 0;
        let mut records = 0;
        while at < packed.len() {
            let len = packed
                .get(at..at + 4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
                .ok_or_else(|| bad("a record's length is cut"))?;
            let body = packed
                .get(at + 4..at + 4 + len)
                .ok_or_else(|| bad("a record runs past its block"))?;
            at += 4 + len;
            records += 1;
            if !is_memory(body) {
                out.extend_from_slice(&packed[at - 4 - len..at]);
                continue;
            }
            let head = &body[HEADER..HEADER + MEM_HEAD];
            let addr = u64::from_le_bytes(head[..8].try_into().unwrap());
            let n = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
            out.extend_from_slice(&((HEADER + MEM_HEAD + n) as u32).to_le_bytes());
            out.extend_from_slice(&body[..HEADER + MEM_HEAD]);
            let cells = if n == 0 {
                0
            } else {
                (((addr + n as u64 - 1) >> CELL_SHIFT) - (addr >> CELL_SHIFT) + 1) as usize
            };
            let ops = body
                .get(HEADER + MEM_HEAD..HEADER + MEM_HEAD + cells)
                .ok_or_else(|| bad("a memory record's ops are cut"))?;
            let copies = ops.iter().filter(|&&o| o == OP_COPY).count();
            let refs_at = HEADER + MEM_HEAD + cells;
            let refs = body
                .get(refs_at..refs_at + copies * 8)
                .ok_or_else(|| bad("a memory record's copies are cut"))?;
            let mut rest = &body[refs_at + copies * 8..];
            let mut refs = refs.chunks_exact(8);
            let mut ops = ops.iter();
            let mut err = None;
            let shadow = &mut self.shadow;
            pieces(addr, n, |cell, off, len, _| {
                if err.is_some() {
                    return;
                }
                let op = *ops.next().unwrap_or(&u8::MAX);
                let start = out.len();
                match op {
                    OP_RAW | OP_XOR => {
                        let Some(bytes) = rest.get(..len) else {
                            err = Some("a memory record's bytes are cut");
                            return;
                        };
                        out.extend_from_slice(bytes);
                        rest = &rest[len..];
                        if op == OP_XOR
                            && let Some(c) = shadow.get(cell)
                        {
                            for (x, y) in out[start..].iter_mut().zip(&c[off..off + len]) {
                                *x ^= y;
                            }
                        }
                    }
                    OP_SAME => match shadow.get(cell) {
                        Some(c) => out.extend_from_slice(&c[off..off + len]),
                        None => out.resize(start + len, 0),
                    },
                    OP_COPY => {
                        let src = refs
                            .next()
                            .map_or(u64::MAX, |r| u64::from_le_bytes(r.try_into().unwrap()));
                        match shadow.get(src) {
                            Some(c) => out.extend_from_slice(&c[off..off + len]),
                            None => {
                                err = Some("a copy names a cell the shadow does not hold");
                                return;
                            }
                        }
                    }
                    _ => {
                        err = Some("an unknown op");
                        return;
                    }
                }
                let (slot, _) = shadow.write(cell);
                if op != OP_SAME {
                    shadow.bytes_mut(slot)[off..off + len].copy_from_slice(&out[start..]);
                }
            });
            if let Some(e) = err {
                return Err(bad(e));
            }
            if !rest.is_empty() {
                return Err(bad("a memory record has bytes left over"));
            }
        }
        Ok(records)
    }
}

struct Job {
    index: u64,
    packed: Vec<u8>,
    out_len: u32,
}

/// Packs a record stream as it is written: [`Packer::record`] each record
/// in order, then [`Packer::finish`]. The cell transform runs on the
/// calling thread; zstd on `threads` workers; a writer thread writes the
/// blocks in order.
pub struct Packer {
    enc: Encoder,
    opts: Options,
    block: Vec<u8>,
    block_out: u64,
    blocks: u64,
    hash: blake3::Hasher,
    out_bytes: u64,
    jobs: Option<SyncSender<Job>>,
    workers: Vec<JoinHandle<()>>,
    writer: Option<JoinHandle<io::Result<(Box<dyn Write + Send>, u64, u64)>>>,
}

impl Packer {
    pub fn new(out: impl Write + Send + 'static, opts: &Options) -> io::Result<Packer> {
        let mut out: Box<dyn Write + Send> = Box::new(out);
        out.write_all(MAGIC)?;
        out.write_all(&VERSION.to_le_bytes())?;
        out.write_all(&CELL_SHIFT.to_le_bytes())?;
        out.write_all(&opts.cache.to_le_bytes())?;
        out.write_all(&(opts.block as u64).to_le_bytes())?;
        let threads = opts.threads.max(1);
        let (jobs, job_rx) = sync_channel::<Job>(threads * 2);
        let job_rx = Arc::new(Mutex::new(job_rx));
        let (done_tx, done_rx) = sync_channel::<io::Result<(u64, Vec<u8>, u32, u32)>>(threads * 2);
        let level = opts.level;
        let workers = (0..threads)
            .map(|_| {
                let job_rx = job_rx.clone();
                let done_tx = done_tx.clone();
                std::thread::Builder::new()
                    .name("larp-pack".into())
                    .spawn(move || {
                        let mut z = match zstd::bulk::Compressor::new(level)
                            .and_then(|mut z| z.include_checksum(true).map(|()| z))
                        {
                            Ok(z) => z,
                            Err(e) => {
                                let _ = done_tx.send(Err(e));
                                return;
                            }
                        };
                        loop {
                            let job = job_rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                            let Ok(job) = job else { return };
                            let r = z
                                .compress(&job.packed)
                                .map(|f| (job.index, f, job.packed.len() as u32, job.out_len));
                            if done_tx.send(r).is_err() {
                                return;
                            }
                        }
                    })
                    .expect("a packing thread")
            })
            .collect();
        drop(done_tx);
        let writer = std::thread::Builder::new()
            .name("larp-pack-write".into())
            .spawn(move || -> io::Result<(Box<dyn Write + Send>, u64, u64)> {
                let mut next = 0u64;
                let mut held = BTreeMap::new();
                let mut file_bytes = 32u64;
                for r in done_rx {
                    let (i, frame, packed, out_len) = r?;
                    held.insert(i, (frame, packed, out_len));
                    while let Some((frame, packed, out_len)) = held.remove(&next) {
                        out.write_all(&(frame.len() as u32).to_le_bytes())?;
                        out.write_all(&packed.to_le_bytes())?;
                        out.write_all(&out_len.to_le_bytes())?;
                        out.write_all(&frame)?;
                        file_bytes += 12 + frame.len() as u64;
                        next += 1;
                    }
                }
                if !held.is_empty() {
                    return Err(io::Error::other("calls.pack: a block was not compressed"));
                }
                Ok((out, file_bytes, next))
            })
            .expect("the packing writer");
        let mut hash = blake3::Hasher::new();
        hash.update(STREAM_MAGIC);
        Ok(Packer {
            enc: Encoder::new(opts.cache),
            opts: opts.clone(),
            block: Vec::with_capacity(opts.block + (1 << 20)),
            block_out: 0,
            blocks: 0,
            hash,
            out_bytes: STREAM_MAGIC.len() as u64,
            jobs: Some(jobs),
            workers,
            writer: Some(writer),
        })
    }

    /// One record of `calls.bin`: its `len` and what follows.
    pub fn record(&mut self, rec: &[u8]) -> io::Result<()> {
        self.hash.update(rec);
        self.out_bytes += rec.len() as u64;
        self.block_out += rec.len() as u64;
        self.enc.record(rec, &mut self.block);
        if self.block_out >= self.opts.block as u64 || self.block.len() >= self.opts.block {
            self.send()?;
        }
        Ok(())
    }

    fn send(&mut self) -> io::Result<()> {
        if self.block.is_empty() {
            return Ok(());
        }
        let packed = std::mem::replace(
            &mut self.block,
            Vec::with_capacity(self.opts.block + (1 << 20)),
        );
        self.enc.stats.packed_bytes += packed.len() as u64;
        let job = Job {
            index: self.blocks,
            packed,
            out_len: self.block_out as u32,
        };
        self.blocks += 1;
        self.block_out = 0;
        self.jobs
            .as_ref()
            .and_then(|j| j.send(job).ok())
            .ok_or_else(|| io::Error::other("calls.pack: the packing threads stopped"))
    }

    /// Writes what is left and the trailer.
    pub fn finish(mut self) -> io::Result<Stats> {
        self.send()?;
        drop(self.jobs.take());
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
        let (mut out, file_bytes, blocks) = self
            .writer
            .take()
            .unwrap()
            .join()
            .map_err(|_| io::Error::other("calls.pack: the writer panicked"))??;
        let mut stats = std::mem::take(&mut self.enc.stats);
        out.write_all(&0u32.to_le_bytes())?;
        out.write_all(&self.out_bytes.to_le_bytes())?;
        out.write_all(&stats.records.to_le_bytes())?;
        out.write_all(self.hash.finalize().as_bytes())?;
        out.flush()?;
        stats.out_bytes = self.out_bytes;
        stats.blocks = blocks;
        stats.file_bytes = file_bytes + 4 + 48;
        Ok(stats)
    }
}

/// A [`Packer`] on a thread of its own, for the recorder: records are
/// handed over (at most 64 waiting) and transformed there, so a recording
/// thread only waits when packing falls behind.
pub struct Background {
    tx: Option<SyncSender<Vec<u8>>>,
    thread: Option<JoinHandle<io::Result<Stats>>>,
}

impl Background {
    pub fn new(out: impl Write + Send + 'static, opts: &Options) -> io::Result<Background> {
        let mut packer = Packer::new(out, opts)?;
        let (tx, rx) = sync_channel::<Vec<u8>>(64);
        let thread = std::thread::Builder::new()
            .name("larp-pack-cells".into())
            .spawn(move || {
                for rec in rx {
                    packer.record(&rec)?;
                }
                packer.finish()
            })?;
        Ok(Background {
            tx: Some(tx),
            thread: Some(thread),
        })
    }

    /// One record of `calls.bin`: its `len` and what follows.
    pub fn record(&self, rec: Vec<u8>) -> io::Result<()> {
        self.tx
            .as_ref()
            .and_then(|t| t.send(rec).ok())
            .ok_or_else(|| io::Error::other("calls.pack: the packing thread stopped"))
    }

    /// Packs what is left and writes the trailer.
    pub fn finish(mut self) -> io::Result<Stats> {
        drop(self.tx.take());
        self.thread.take().map_or_else(
            || Err(io::Error::other("calls.pack: finished twice")),
            |t| {
                t.join()
                    .map_err(|_| io::Error::other("calls.pack: the packing thread panicked"))?
            },
        )
    }
}

/// Packs the `calls.bin` at `from` into `to`.
pub fn pack_file(
    from: &std::path::Path,
    to: &std::path::Path,
    opts: &Options,
) -> io::Result<Stats> {
    let mut input = io::BufReader::with_capacity(16 << 20, std::fs::File::open(from)?);
    let mut magic = [0u8; 8];
    input.read_exact(&mut magic)?;
    if &magic != STREAM_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a replay capture stream",
        ));
    }
    let out = io::BufWriter::with_capacity(8 << 20, std::fs::File::create(to)?);
    let mut packer = Packer::new(out, opts)?;
    let mut rec = Vec::with_capacity(17 << 20);
    loop {
        let mut len = [0u8; 4];
        match input.read_exact(&mut len) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        let n = u32::from_le_bytes(len) as usize;
        rec.clear();
        rec.extend_from_slice(&len);
        rec.resize(4 + n, 0);
        input.read_exact(&mut rec[4..])?;
        packer.record(&rec)?;
    }
    packer.finish()
}

/// The facts at a packed stream's end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Trailer {
    pub out_bytes: u64,
    pub records: u64,
    pub blake3: [u8; 32],
}

fn bad(what: impl Into<String>) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("calls.pack: {}", what.into()),
    )
}

/// A block of whole records from [`Unpacker`]; its buffer goes back to the
/// unpacker when dropped.
pub struct Block {
    bytes: Vec<u8>,
    back: SyncSender<Vec<u8>>,
}

impl std::ops::Deref for Block {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        let _ = self.back.try_send(std::mem::take(&mut self.bytes));
    }
}

/// Reads a packed stream ahead on threads: yields `calls.bin`'s records
/// (without its magic) in blocks of whole records, in order. With `verify`,
/// the last item is an error if the bytes' hash is not the packer's.
pub struct Unpacker {
    rx: Receiver<io::Result<Block>>,
    threads: Vec<JoinHandle<()>>,
}

impl Unpacker {
    pub fn open(path: &std::path::Path, threads: usize, verify: bool) -> io::Result<Unpacker> {
        let mut input = io::BufReader::with_capacity(8 << 20, std::fs::File::open(path)?);
        let mut head = [0u8; 32];
        input.read_exact(&mut head)?;
        if &head[..8] != MAGIC {
            return Err(bad("not a packed capture stream"));
        }
        let version = u32::from_le_bytes(head[8..12].try_into().unwrap());
        let shift = u32::from_le_bytes(head[12..16].try_into().unwrap());
        if version != VERSION || shift != CELL_SHIFT {
            return Err(bad(format!(
                "version {version} cells {shift}: this player reads version {VERSION}"
            )));
        }
        let cache = u64::from_le_bytes(head[16..24].try_into().unwrap());
        let workers = threads.max(1);
        let depth = workers * 2 + 2;
        let (ticket_tx, ticket_rx) = sync_channel::<()>(depth);
        for _ in 0..depth {
            let _ = ticket_tx.send(());
        }
        let (job_tx, job_rx) = sync_channel::<(u64, Vec<u8>, u32, u32)>(workers);
        let job_rx = Arc::new(Mutex::new(job_rx));
        let (raw_tx, raw_rx) = sync_channel::<io::Result<(u64, Vec<u8>, u32)>>(depth);
        let (trailer_tx, trailer_rx) = sync_channel::<io::Result<(u64, Trailer)>>(1);
        let (out_tx, rx) = sync_channel::<io::Result<Block>>(2);
        let (free_tx, free_rx) = sync_channel::<Vec<u8>>(depth);
        let mut handles = Vec::new();
        let feed_raw = raw_tx.clone();
        handles.push(
            std::thread::Builder::new()
                .name("larp-unpack-read".into())
                .spawn(move || {
                    let mut read = || -> io::Result<(u64, Trailer)> {
                        let mut index = 0u64;
                        loop {
                            let mut h = [0u8; 4];
                            input.read_exact(&mut h)?;
                            let frame_len = u32::from_le_bytes(h) as usize;
                            if frame_len == 0 {
                                let mut t = [0u8; 48];
                                input.read_exact(&mut t)?;
                                return Ok((
                                    index,
                                    Trailer {
                                        out_bytes: u64::from_le_bytes(t[..8].try_into().unwrap()),
                                        records: u64::from_le_bytes(t[8..16].try_into().unwrap()),
                                        blake3: t[16..48].try_into().unwrap(),
                                    },
                                ));
                            }
                            let mut lens = [0u8; 8];
                            input.read_exact(&mut lens)?;
                            let mut frame = vec![0u8; frame_len];
                            input.read_exact(&mut frame)?;
                            if ticket_rx.recv().is_err() {
                                return Err(io::Error::other("stopped"));
                            }
                            let packed = u32::from_le_bytes(lens[..4].try_into().unwrap());
                            let out = u32::from_le_bytes(lens[4..].try_into().unwrap());
                            if job_tx.send((index, frame, packed, out)).is_err() {
                                return Err(io::Error::other("stopped"));
                            }
                            index += 1;
                        }
                    };
                    let r = read();
                    if let Err(e) = &r {
                        let _ = feed_raw.send(Err(io::Error::new(
                            e.kind(),
                            format!("calls.pack: reading: {e}"),
                        )));
                    }
                    let _ = trailer_tx.send(r);
                })?,
        );
        for _ in 0..workers {
            let job_rx = job_rx.clone();
            let raw_tx = raw_tx.clone();
            handles.push(
                std::thread::Builder::new()
                    .name("larp-unpack".into())
                    .spawn(move || {
                        let mut z = match zstd::bulk::Decompressor::new() {
                            Ok(z) => z,
                            Err(e) => {
                                let _ = raw_tx.send(Err(e));
                                return;
                            }
                        };
                        loop {
                            let job = job_rx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                            let Ok((index, frame, packed, out)) = job else {
                                return;
                            };
                            let r = z.decompress(&frame, packed as usize).and_then(|b| {
                                if b.len() == packed as usize {
                                    Ok((index, b, out))
                                } else {
                                    Err(bad("a block decompressed to the wrong size"))
                                }
                            });
                            if raw_tx.send(r).is_err() {
                                return;
                            }
                        }
                    })?,
            );
        }
        drop(raw_tx);
        handles.push(
            std::thread::Builder::new()
                .name("larp-unpack-cells".into())
                .spawn(move || {
                    let mut dec = Decoder {
                        shadow: Shadow::new(cache),
                    };
                    let mut hash = verify.then(|| {
                        let mut h = blake3::Hasher::new();
                        h.update(STREAM_MAGIC);
                        h
                    });
                    let (mut next, mut records, mut bytes) =
                        (0u64, 0u64, STREAM_MAGIC.len() as u64);
                    let mut held = BTreeMap::new();
                    let run = |held: &mut BTreeMap<u64, (Vec<u8>, u32)>,
                               next: &mut u64,
                               records: &mut u64,
                               bytes: &mut u64,
                               hash: &mut Option<blake3::Hasher>,
                               dec: &mut Decoder|
                     -> io::Result<bool> {
                        while let Some((packed, out_len)) = held.remove(next) {
                            let mut out = free_rx.try_recv().unwrap_or_default();
                            out.clear();
                            out.reserve(out_len as usize);
                            *records += dec.block(&packed, &mut out)?;
                            if out.len() != out_len as usize {
                                return Err(bad(format!(
                                    "block {next} unpacked to {} bytes, not {out_len}",
                                    out.len()
                                )));
                            }
                            *bytes += out.len() as u64;
                            if let Some(h) = hash.as_mut() {
                                h.update(&out);
                            }
                            *next += 1;
                            if out_tx
                                .send(Ok(Block {
                                    bytes: out,
                                    back: free_tx.clone(),
                                }))
                                .is_err()
                            {
                                return Ok(false);
                            }
                            let _ = ticket_tx.send(());
                        }
                        Ok(true)
                    };
                    for r in raw_rx {
                        match r {
                            Ok((i, packed, out)) => {
                                held.insert(i, (packed, out));
                                match run(
                                    &mut held,
                                    &mut next,
                                    &mut records,
                                    &mut bytes,
                                    &mut hash,
                                    &mut dec,
                                ) {
                                    Ok(true) => {}
                                    Ok(false) => return,
                                    Err(e) => {
                                        let _ = out_tx.send(Err(e));
                                        return;
                                    }
                                }
                            }
                            Err(e) => {
                                let _ = out_tx.send(Err(e));
                                return;
                            }
                        }
                    }
                    let end = match trailer_rx.recv() {
                        Ok(Ok(t)) => t,
                        _ => return,
                    };
                    let (blocks, t) = end;
                    let fail = if blocks != next || !held.is_empty() {
                        Some(format!("{next} of {blocks} blocks unpacked"))
                    } else if t.records != records || t.out_bytes != bytes {
                        Some(format!(
                            "{records} records, {bytes} bytes unpacked; the packer wrote {} and {}",
                            t.records, t.out_bytes
                        ))
                    } else if hash.is_some_and(|h| *h.finalize().as_bytes() != t.blake3) {
                        Some("the unpacked bytes' blake3 is not the packer's".into())
                    } else {
                        None
                    };
                    if let Some(f) = fail {
                        let _ = out_tx.send(Err(bad(f)));
                    }
                })?,
        );
        Ok(Unpacker {
            rx,
            threads: handles,
        })
    }
}

impl Iterator for Unpacker {
    type Item = io::Result<Block>;
    fn next(&mut self) -> Option<io::Result<Block>> {
        self.rx.recv().ok()
    }
}

impl Drop for Unpacker {
    fn drop(&mut self) {
        let (_, dead) = sync_channel(0);
        drop(std::mem::replace(&mut self.rx, dead));
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// The capture's record stream file in `dir`: `calls.bin`, else
/// `calls.pack`.
pub fn stream_path(dir: &std::path::Path) -> std::path::PathBuf {
    let bin = dir.join("calls.bin");
    let pack = dir.join("calls.pack");
    if !bin.exists() && pack.exists() {
        pack
    } else {
        bin
    }
}

/// Whether `path` is a packed stream.
pub fn is_packed(path: &std::path::Path) -> bool {
    let mut magic = [0u8; 8];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut magic))
        .is_ok()
        && &magic == MAGIC
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(seq: u64, table: u8, slot: u16, payload: &[u8]) -> Vec<u8> {
        let mut r = Vec::new();
        r.extend_from_slice(&((HEADER + payload.len()) as u32).to_le_bytes());
        r.extend_from_slice(&seq.to_le_bytes());
        r.extend_from_slice(&7u32.to_le_bytes());
        r.push(table);
        r.extend_from_slice(&slot.to_le_bytes());
        r.extend_from_slice(payload);
        r
    }

    fn memory(seq: u64, at: u64, bytes: &[u8]) -> Vec<u8> {
        let mut p = at.to_le_bytes().to_vec();
        p.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        p.extend_from_slice(bytes);
        record(seq, T_EVENT, Ev::Memory as u16, &p)
    }

    /// A stream with every op: pages written again with a few bytes
    /// changed, the same bytes at another address, zero pages, ranges that
    /// start and end inside cells, empty records, and calls between.
    fn stream() -> Vec<u8> {
        let mut x = 0x1234_5678_9abc_def0u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut s = STREAM_MAGIC.to_vec();
        let mut seq = 0;
        let mut page = vec![0u8; 64 << 10];
        for b in page.iter_mut() {
            *b = rnd() as u8;
        }
        for frame in 0..40u64 {
            s.extend(record(seq, 1, 40, &rnd().to_le_bytes()));
            seq += 1;
            for _ in 0..20 {
                let k = (rnd() % page.len() as u64) as usize;
                page[k] = rnd() as u8;
            }
            s.extend(memory(seq, 0x7000_0000, &page));
            seq += 1;
            s.extend(memory(seq, 0x9000_0000 + (frame % 3) * 0x10000, &page));
            seq += 1;
            let off = 100 + (rnd() % 9000);
            let len = (rnd() % 20000) as usize;
            let bytes: Vec<u8> = (0..len)
                .map(|_| if rnd() % 4 == 0 { rnd() as u8 } else { 0 })
                .collect();
            s.extend(memory(seq, 0x5000_0000 + off, &bytes));
            seq += 1;
            s.extend(memory(seq, 0x6000_0000, &vec![0u8; 8192 + 17]));
            seq += 1;
            s.extend(memory(seq, 0x6100_0123, &[]));
            seq += 1;
            s.extend(record(seq, T_EVENT, Ev::Frame as u16, &frame.to_le_bytes()));
            seq += 1;
        }
        s
    }

    fn roundtrip(opts: &Options, threads: usize) -> Stats {
        let dir = std::env::temp_dir().join(format!(
            "larp-pack-test-{}-{}-{}",
            std::process::id(),
            opts.cache,
            opts.block
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let s = stream();
        std::fs::write(dir.join("calls.bin"), &s).unwrap();
        let stats = pack_file(&dir.join("calls.bin"), &dir.join("calls.pack"), opts).unwrap();
        assert_eq!(
            stats.file_bytes,
            std::fs::metadata(dir.join("calls.pack")).unwrap().len()
        );
        let mut back = STREAM_MAGIC.to_vec();
        for b in Unpacker::open(&dir.join("calls.pack"), threads, true).unwrap() {
            back.extend_from_slice(&b.unwrap());
        }
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(back == s, "unpacked stream differs");
        stats
    }

    #[test]
    fn packed_streams_unpack_to_the_same_bytes() {
        let s = roundtrip(
            &Options {
                level: 3,
                threads: 3,
                block: 100_000,
                cache: 1 << 20,
            },
            3,
        );
        assert!(s.blocks > 10);
        assert!(
            s.op_cells.iter().all(|&n| n > 0),
            "every op used: {:?}",
            s.op_cells
        );
        assert!(s.file_bytes * 5 < s.out_bytes, "{}", s.text());
        // A shadow too small for the pages: cells are given up and sent again.
        roundtrip(
            &Options {
                level: 1,
                threads: 1,
                block: 1 << 20,
                cache: 5,
            },
            1,
        );
        roundtrip(
            &Options {
                level: 1,
                threads: 2,
                block: 1,
                cache: 17,
            },
            4,
        );
    }

    #[test]
    fn the_recorders_packer_packs_the_same() {
        let path = std::env::temp_dir().join(format!("larp-pack-bg-{}.pack", std::process::id()));
        let s = stream();
        let bg = Background::new(
            io::BufWriter::new(std::fs::File::create(&path).unwrap()),
            &Options {
                block: 70_000,
                threads: 2,
                ..Options::default()
            },
        )
        .unwrap();
        let mut at = STREAM_MAGIC.len();
        while at < s.len() {
            let n = 4 + u32::from_le_bytes(s[at..at + 4].try_into().unwrap()) as usize;
            bg.record(s[at..at + n].to_vec()).unwrap();
            at += n;
        }
        let stats = bg.finish().unwrap();
        let mut back = STREAM_MAGIC.to_vec();
        for b in Unpacker::open(&path, 2, true).unwrap() {
            back.extend_from_slice(&b.unwrap());
        }
        assert_eq!(stats.file_bytes, std::fs::metadata(&path).unwrap().len());
        std::fs::remove_file(&path).unwrap();
        assert!(back == s, "unpacked stream differs");
    }

    #[test]
    fn a_damaged_pack_is_an_error() {
        let dir = std::env::temp_dir().join(format!("larp-pack-damaged-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("calls.bin"), stream()).unwrap();
        pack_file(
            &dir.join("calls.bin"),
            &dir.join("calls.pack"),
            &Options {
                block: 50_000,
                ..Options::default()
            },
        )
        .unwrap();
        let mut p = std::fs::read(dir.join("calls.pack")).unwrap();
        let n = p.len();
        p[n / 2] ^= 0x40;
        std::fs::write(dir.join("calls.pack"), &p).unwrap();
        let failed = Unpacker::open(&dir.join("calls.pack"), 2, false)
            .unwrap()
            .any(|b| b.is_err());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(failed);
    }
}
