//! The capture's record stream: one file of records, in the order calls
//! returned across all threads, each a call of the title's on one of our
//! objects (table and slot, its arguments with what they point at, its
//! results) or an event (title memory written, a frame presented, the
//! window opened).
//!
//! A record: `len: u32` (of what follows), `seq: u64`, `thread: u32`,
//! `table: u8`, `slot: u16`, then the payload. Tables are [`T_DEVICE`] ..;
//! [`T_EVENT`] marks an event, whose slot says which ([`Ev`]).

use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// The file's first bytes.
pub const MAGIC: &[u8; 8] = b"LARPRP01";

/// The record header's size after `len`.
pub const HEADER: usize = 8 + 4 + 1 + 2;

pub const T_DEVICE: u8 = 0;
pub const T_LIST: u8 = 1;
pub const T_NEWER_LIST: u8 = 2;
pub const T_ALLOCATOR: u8 = 3;
pub const T_QUEUE: u8 = 4;
pub const T_NEWER_QUEUE: u8 = 5;
pub const T_FENCE: u8 = 6;
pub const T_DESCRIPTOR_HEAP: u8 = 7;
pub const T_HEAP: u8 = 8;
pub const T_RESOURCE: u8 = 9;
pub const T_PIPELINE: u8 = 10;
pub const T_ROOT: u8 = 11;
pub const T_QUERY: u8 = 12;
pub const T_SIGNATURE: u8 = 13;
pub const TABLES: usize = 14;
/// The table byte of events.
pub const T_EVENT: u8 = 255;

/// Events: the slot of a [`T_EVENT`] record.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ev {
    /// The capture's facts: payload is UTF-8 `key=value` lines.
    Meta = 1,
    /// Title memory as the title left it: `address: u64`, `len: u32`, bytes.
    Memory = 2,
    /// A frame was presented: `frame: u64`.
    Frame = 3,
    /// A window of fully played frames starts here: `frame: u64`, then
    /// (from multi-window captures on) `index: u32` (0 for the first).
    Window = 4,
    /// A block of memory this layer gave out: `address: u64`, `len: u64`,
    /// `why: u8` (the next creation record's memory).
    Block = 5,
    /// The runtime reserved title memory (`crate::regions::reserved`):
    /// `base: u64, len: u64, kind: u32, flags: u64, protect: u32, placed: u8`.
    Reserved = 6,
    /// The runtime remapped title memory (`crate::title_memory_remapped`):
    /// `at: u64, len: u64`.
    Remapped = 7,
    /// The capture ends.
    End = 8,
    /// A frame's oracle: `frame: u64`, then `(kind u16, address u64, sub
    /// u32, blake3 [u8; 32])` items to the end.
    Oracle = 9,
    /// The device was made: `address: u64`, `version: u32`, `newer: u8`.
    Device = 10,
    /// A runtime call outside the tables (`side::Side`, then its arguments).
    Side = 11,
    /// A fence's value at the window's start: `fence: u64` (the run's
    /// object), `value: u64`.
    Fence = 12,
    /// A window ends (its K frames played): `index: u32`.
    WindowEnd = 13,
    /// What the layer read of title memory inside the list call recorded
    /// next on this thread (`side::journal_flush`).
    Journal = 14,
}

enum Sink {
    File(std::io::BufWriter<std::fs::File>),
    /// `LARP_REPLAY_PACK`: packed as it is written (`super::pack`).
    Pack(super::pack::Background),
}

struct Out {
    sink: Sink,
    seq: u64,
    bytes: u64,
}

static OUT: Mutex<Option<Out>> = Mutex::new(None);
static THREADS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static THREAD: u32 = THREADS.fetch_add(1, Ordering::Relaxed) as u32;
}

/// Opens the stream at `path` (with `LARP_REPLAY_PACK`, packed into
/// `calls.pack` beside it instead).
pub fn open(path: &std::path::Path) -> std::io::Result<()> {
    let sink = if larp_core::switch::on("LARP_REPLAY_PACK") {
        let file = std::io::BufWriter::with_capacity(
            8 << 20,
            std::fs::File::create(path.with_file_name("calls.pack"))?,
        );
        Sink::Pack(super::pack::Background::new(
            file,
            &super::pack::Options::default(),
        )?)
    } else {
        let mut file = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(path)?);
        file.write_all(MAGIC)?;
        Sink::File(file)
    };
    *OUT.lock().unwrap_or_else(|e| e.into_inner()) = Some(Out {
        sink,
        seq: 0,
        bytes: 8,
    });
    Ok(())
}

/// Flushes and closes the stream; the bytes written (as `calls.bin`).
pub fn close() -> u64 {
    let mut out = OUT.lock().unwrap_or_else(|e| e.into_inner());
    match out.take() {
        Some(Out {
            sink: Sink::File(mut f),
            bytes,
            ..
        }) => {
            let _ = f.flush();
            bytes
        }
        Some(Out {
            sink: Sink::Pack(p),
            bytes,
            ..
        }) => {
            match p.finish() {
                Ok(stats) => tracing::info!(stats = %stats.text(), "replay capture: packed"),
                Err(e) => tracing::error!(%e, "replay capture: calls.pack could not be finished"),
            }
            bytes
        }
        None => 0,
    }
}

/// Bytes written so far.
pub fn written() -> u64 {
    OUT.lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |o| o.bytes)
}

/// Bytes written by table (events by their kind, `256 + kind`).
static TALLY: [std::sync::atomic::AtomicU64; 384] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 384];

/// Counts a record's bytes; every 2^18 records, a line with the tables
/// (and events) that wrote the most, so a capture that slows its run
/// shows what fills its stream.
fn tally(table: u8, slot: u16, side: u16, len: usize, seq: u64, total: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let at = match table {
        T_EVENT if slot == Ev::Side as u16 => 320 + usize::from(side).min(63),
        T_EVENT => 256 + usize::from(slot).min(63),
        _ => usize::from(table),
    };
    TALLY[at].fetch_add(len as u64, Relaxed);
    if seq % (1 << 18) != 0 {
        return;
    }
    let mut top: Vec<(u64, usize)> = TALLY
        .iter()
        .enumerate()
        .map(|(i, t)| (t.load(Relaxed), i))
        .filter(|t| t.0 != 0)
        .collect();
    top.sort_unstable_by(|a, b| b.cmp(a));
    let line = top
        .iter()
        .take(8)
        .map(|&(b, i)| {
            if i >= 320 {
                format!("side{}={}MB", i - 320, b >> 20)
            } else if i >= 256 {
                format!("event{}={}MB", i - 256, b >> 20)
            } else {
                format!("table{i}={}MB", b >> 20)
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    tracing::info!(records = seq, mb = total >> 20, top = %line, "replay capture: what fills the stream");
}

/// A record being built.
pub struct Rec {
    buf: Vec<u8>,
}

impl Rec {
    pub fn new(table: u8, slot: u16) -> Rec {
        let mut buf = Vec::with_capacity(96);
        buf.extend_from_slice(&[0; 4 + 8]);
        buf.extend_from_slice(&THREAD.with(|t| *t).to_le_bytes());
        buf.push(table);
        buf.extend_from_slice(&slot.to_le_bytes());
        Rec { buf }
    }

    pub fn event(ev: Ev) -> Rec {
        Rec::new(T_EVENT, ev as u16)
    }

    /// A value's bytes as they are.
    #[inline]
    pub fn v<T: Copy>(&mut self, x: T) -> &mut Self {
        // SAFETY: plain data read as bytes.
        let bytes =
            unsafe { std::slice::from_raw_parts((&raw const x).cast::<u8>(), size_of::<T>()) };
        self.buf.extend_from_slice(bytes);
        self
    }

    /// A pointer's value (an object, an address).
    #[inline]
    pub fn p<T>(&mut self, p: *const T) -> &mut Self {
        self.v(p as u64)
    }

    /// `n` bytes at `p`, or a null: `present: u8`, then `len: u32` and the
    /// bytes.
    pub fn bytes(&mut self, p: *const u8, n: usize) -> &mut Self {
        if p.is_null() {
            self.buf.push(0);
            return self;
        }
        self.buf.push(1);
        self.buf.extend_from_slice(&(n as u32).to_le_bytes());
        // SAFETY: the caller's pointer holds `n` bytes.
        self.buf
            .extend_from_slice(unsafe { std::slice::from_raw_parts(p, n) });
        self
    }

    /// Raw bytes appended (no length).
    pub fn raw(&mut self, b: &[u8]) -> &mut Self {
        self.buf.extend_from_slice(b);
        self
    }

    /// The payload so far (tests).
    #[cfg(test)]
    pub fn payload(&self) -> &[u8] {
        &self.buf[4 + HEADER..]
    }

    /// Writes the record into the stream (dropped if none is open).
    pub fn finish(mut self) {
        let len = (self.buf.len() - 4) as u32;
        self.buf[..4].copy_from_slice(&len.to_le_bytes());
        let mut out = OUT.lock().unwrap_or_else(|e| e.into_inner());
        let Some(o) = out.as_mut() else { return };
        self.buf[4..12].copy_from_slice(&o.seq.to_le_bytes());
        o.seq += 1;
        o.bytes += self.buf.len() as u64;
        tally(
            self.buf[4 + 8 + 4],
            u16::from_le_bytes([self.buf[4 + 8 + 5], self.buf[4 + 8 + 6]]),
            self.buf
                .get(4 + HEADER..4 + HEADER + 2)
                .map_or(0, |b| u16::from_le_bytes([b[0], b[1]])),
            self.buf.len(),
            o.seq,
            o.bytes,
        );
        let written = match &mut o.sink {
            Sink::File(f) => f.write_all(&self.buf),
            Sink::Pack(p) => p.record(std::mem::take(&mut self.buf)),
        };
        if let Err(e) = written {
            tracing::error!(%e, "replay capture: the stream could not be written; the capture ends");
            *out = None;
            super::stop_capturing();
        }
    }
}

/// One record read back.
pub struct Record<'a> {
    pub seq: u64,
    pub thread: u32,
    pub table: u8,
    pub slot: u16,
    pub payload: &'a [u8],
}

/// The records of a stream in memory, in order.
pub fn records(stream: &[u8]) -> anyhow::Result<Vec<Record<'_>>> {
    anyhow::ensure!(
        stream.len() >= 8 && &stream[..8] == MAGIC,
        "not a replay capture stream"
    );
    let mut out = Vec::new();
    records_from(stream, 8, &mut out)?;
    Ok(out)
}

/// The records of `stream` from byte `at` on (whole records to its end),
/// added to `out`.
/// The records of `stream` from byte `at` on, one at a time (a stream as
/// large as the PC's memory is not held as a list of records).
pub fn iter_from(stream: &[u8], at: usize) -> Records<'_> {
    Records { stream, at }
}

/// [`iter_from`]'s iterator.
pub struct Records<'a> {
    stream: &'a [u8],
    at: usize,
}

impl<'a> Iterator for Records<'a> {
    type Item = anyhow::Result<Record<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        let (stream, at) = (self.stream, self.at);
        if at + 4 > stream.len() {
            return None;
        }
        let len = u32::from_le_bytes(stream[at..at + 4].try_into().ok()?) as usize;
        let Some(body) = stream
            .get(at + 4..at + 4 + len)
            .filter(|b| b.len() >= HEADER)
        else {
            self.at = stream.len();
            return Some(Err(anyhow::anyhow!(
                "a record runs past the end, or is shorter than its header, at {at}"
            )));
        };
        self.at = at + 4 + len;
        Some(Ok(Record {
            seq: u64::from_le_bytes(body[..8].try_into().ok()?),
            thread: u32::from_le_bytes(body[8..12].try_into().ok()?),
            table: body[12],
            slot: u16::from_le_bytes(body[13..15].try_into().ok()?),
            payload: &body[HEADER..],
        }))
    }
}

pub fn records_from<'a>(
    stream: &'a [u8],
    mut at: usize,
    out: &mut Vec<Record<'a>>,
) -> anyhow::Result<()> {
    while at + 4 <= stream.len() {
        let len = u32::from_le_bytes(stream[at..at + 4].try_into()?) as usize;
        let body = stream
            .get(at + 4..at + 4 + len)
            .ok_or_else(|| anyhow::anyhow!("a record runs past the end at {at}"))?;
        anyhow::ensure!(
            body.len() >= HEADER,
            "a record shorter than its header at {at}"
        );
        out.push(Record {
            seq: u64::from_le_bytes(body[..8].try_into()?),
            thread: u32::from_le_bytes(body[8..12].try_into()?),
            table: body[12],
            slot: u16::from_le_bytes(body[13..15].try_into()?),
            payload: &body[HEADER..],
        });
        at += 4 + len;
    }
    Ok(())
}

/// Reads a record's payload back, keeping what pointers point at alive
/// for the call.
pub struct Rd<'a> {
    b: &'a [u8],
    at: usize,
    /// Copies the call's pointers point into (16-byte aligned).
    pub keep: Vec<Vec<u128>>,
}

impl<'a> Rd<'a> {
    pub fn new(b: &'a [u8]) -> Rd<'a> {
        Rd {
            b,
            at: 0,
            keep: Vec::new(),
        }
    }

    pub fn left(&self) -> &'a [u8] {
        &self.b[self.at..]
    }

    #[inline]
    pub fn v<T: Copy>(&mut self) -> T {
        let n = size_of::<T>();
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        // SAFETY: `n` bytes of a plain value.
        unsafe { s.as_ptr().cast::<T>().read_unaligned() }
    }

    /// A pointer's value as recorded.
    pub fn p(&mut self) -> u64 {
        self.v::<u64>()
    }

    /// An object of the run, as the player's.
    pub fn obj(&mut self) -> crate::object::This {
        let run = self.p();
        super::object(run).unwrap_or_else(|| {
            super::play::missing_object(run);
            std::ptr::null()
        })
    }

    /// An object of the run that must have been made: an error names it if
    /// the player has none (the call is not played).
    pub fn obj_made(&mut self) -> Result<crate::object::This, String> {
        let run = self.p();
        match super::object(run) {
            Some(o) => Ok(o),
            None => {
                super::play::missing_object(run);
                Err(format!(
                    "an object of the run the player has not made ({run:#x})"
                ))
            }
        }
    }

    /// Bytes recorded with [`Rec::bytes`]: a pointer to a copy (null for a
    /// null), and the length.
    pub fn bytes(&mut self) -> (*mut u8, usize) {
        let present: u8 = self.v();
        if present == 0 {
            return (std::ptr::null_mut(), 0);
        }
        let n = self.v::<u32>() as usize;
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        let mut copy = vec![0u128; n.div_ceil(16).max(1)];
        let p = copy.as_mut_ptr().cast::<u8>();
        // SAFETY: the copy holds at least `n` bytes.
        unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), p, n) };
        self.keep.push(copy);
        (p, n)
    }

    /// Bytes as [`Rd::bytes`] whose 8-byte words at `offsets` (within each
    /// `stride` bytes) are objects of the run, put as the player's.
    pub fn bytes_objs(&mut self, stride: usize, offsets: &[usize]) -> *mut u8 {
        let (p, n) = self.bytes();
        if !p.is_null() && stride > 0 {
            for item in 0..n / stride {
                for &o in offsets {
                    // SAFETY: inside the copy.
                    let w = unsafe { p.add(item * stride + o).cast::<u64>() };
                    // SAFETY: as above.
                    let run = unsafe { w.read_unaligned() };
                    let ours = super::object(run).unwrap_or_else(|| {
                        super::play::missing_object(run);
                        std::ptr::null()
                    });
                    // SAFETY: as above.
                    unsafe { w.write_unaligned(ours as u64) };
                }
            }
        }
        p
    }

    /// Room for an out value the call writes.
    pub fn room(&mut self, n: usize) -> *mut u8 {
        let mut copy = vec![0u128; n.div_ceil(16).max(1)];
        let p = copy.as_mut_ptr().cast::<u8>();
        self.keep.push(copy);
        p
    }
}
