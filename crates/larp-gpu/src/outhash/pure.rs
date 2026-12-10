//! What [`super`] computes and keeps without the card: the hash the
//! shader takes of a tile ([`tile_hash`], the reference the shader is
//! checked against), how a copy is cut into tiles ([`Layout`]), the fold of
//! a written range's tile hashes into its hash ([`fold`]), the room the
//! copies and results take ([`Room`]), which writes a pass leaves
//! ([`Pass`]) and the fields a command's tape line gets ([`fields_text`]).
//! The reference hash and the room's count are for the tests alone.
#![cfg_attr(not(test), allow(dead_code))]

/// The lanes' seeds: four 32-bit lanes make the 128-bit hash.
pub(crate) const SEED: [u32; 4] = [0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344];

/// Rows of a tile.
pub(crate) const TILE_ROWS: u32 = 64;
/// Threads of a group, one group a tile.
pub(crate) const GROUP: u32 = 64;
/// A buffer's bytes are cut into rows of this many bytes, a tile 64 of
/// them: 64 KiB.
pub(crate) const BUFFER_ROW: u32 = 1024;

/// MurmurHash3's finalizer.
pub(crate) const fn fmix(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    h
}

/// What one 4-byte word at logical byte `pos` adds to the lanes.
pub(crate) const fn word_terms(word: u32, pos: u32) -> [u32; 4] {
    let x = [fmix(pos ^ SEED[0]), fmix(pos ^ SEED[1]), fmix(pos ^ SEED[2]), fmix(pos ^ SEED[3])];
    [
        fmix(word ^ x[0]),
        fmix(word.wrapping_mul(0x9E37_79B1) ^ x[1]),
        fmix(word.wrapping_add(x[2])),
        fmix((word ^ 0xA5A5_A5A5).wrapping_mul(0x7FEB_352D).wrapping_add(x[3])),
    ]
}

/// The last mixing of a tile's sums, with its count of words.
pub(crate) const fn tile_finish(sum: [u32; 4], words: u32) -> [u32; 4] {
    [
        fmix(sum[0] ^ SEED[0] ^ words),
        fmix(sum[1] ^ SEED[1] ^ words.rotate_left(8)),
        fmix(sum[2] ^ SEED[2] ^ words.rotate_left(16)),
        fmix(sum[3] ^ SEED[3] ^ words.rotate_left(24)),
    ]
}

/// How a copy in the arena is read: rows of `row_bytes` bytes of data
/// `pitch` bytes apart, `rows` of them, `total` bytes of data in all (the
/// last word of a row, or of a buffer, may hold fewer); tiles of
/// [`TILE_ROWS`] rows by `tile_cols` bytes. The position a word is
/// hashed at is its byte in the data without the rows' padding, so the
/// hash does not depend on the pitch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) pitch: u32,
    pub(crate) row_bytes: u32,
    pub(crate) rows: u32,
    pub(crate) tile_cols: u32,
    pub(crate) total: u32,
}

impl Layout {
    /// `len` bytes of a buffer.
    pub(crate) fn buffer(len: u32) -> Layout {
        Layout { pitch: BUFFER_ROW, row_bytes: BUFFER_ROW, rows: len.div_ceil(BUFFER_ROW).max(1), tile_cols: BUFFER_ROW, total: len }
    }

    /// A subresource's footprint: `row_bytes` of data in each of `rows`
    /// rows (all depth slices), `pitch` apart; `elements` across a row (texels, or blocks of a
    /// block-compressed format).
    pub(crate) fn texture(pitch: u32, row_bytes: u32, rows: u32, elements: u32) -> Layout {
        let per = (row_bytes / elements.max(1)).max(1);
        Layout {
            pitch,
            row_bytes,
            rows,
            tile_cols: (per * 64).next_multiple_of(4),
            total: row_bytes.saturating_mul(rows),
        }
    }

    pub(crate) fn tiles_x(&self) -> u32 {
        self.row_bytes.div_ceil(self.tile_cols).max(1)
    }

    pub(crate) fn tiles_y(&self) -> u32 {
        self.rows.div_ceil(TILE_ROWS).max(1)
    }

    pub(crate) fn tiles(&self) -> u32 {
        self.tiles_x() * self.tiles_y()
    }

    /// The bytes the copy takes in the arena.
    pub(crate) fn arena_bytes(&self) -> u64 {
        u64::from(self.pitch) * u64::from(self.rows)
    }

    /// The shader's root constants.
    pub(crate) fn constants(&self) -> [u32; 6] {
        [self.pitch, self.row_bytes, self.rows, self.tile_cols, self.tiles_x(), self.total]
    }
}

/// The hash the shader takes of tile (`tx`, `ty`) of `bytes` laid out as
/// `l`, thread by thread as the shader takes it (the sum makes the order
/// of no matter).
pub(crate) fn tile_hash(bytes: &[u8], l: &Layout, tx: u32, ty: u32) -> [u32; 4] {
    let c0 = tx * l.tile_cols;
    let r0 = ty * TILE_ROWS;
    let cols = l.tile_cols.min(l.row_bytes.saturating_sub(c0));
    let nr = TILE_ROWS.min(l.rows.saturating_sub(r0));
    let wpr = cols.div_ceil(4);
    let n = wpr * nr;
    let mut sum = [0u32; 4];
    let mut words = 0u32;
    for w in 0..n {
        let r = r0 + w / wpr;
        let c = c0 + (w % wpr) * 4;
        let pos = r.wrapping_mul(l.row_bytes).wrapping_add(c);
        if pos >= l.total {
            continue;
        }
        let at = (r as usize) * (l.pitch as usize) + c as usize;
        let mut b = [0u8; 4];
        for (k, v) in b.iter_mut().enumerate() {
            *v = bytes.get(at + k).copied().unwrap_or(0);
        }
        let mut word = u32::from_le_bytes(b);
        let left = (l.row_bytes - c).min(l.total - pos);
        if left < 4 {
            word &= (1u32 << (left * 8)) - 1;
        }
        let t = word_terms(word, pos);
        for j in 0..4 {
            sum[j] = sum[j].wrapping_add(t[j]);
        }
        words += 1;
    }
    tile_finish(sum, words)
}

/// The tile hashes of all of `bytes` as `l`, row-major.
pub(crate) fn tile_hashes(bytes: &[u8], l: &Layout) -> Vec<[u32; 4]> {
    let mut out = Vec::with_capacity(l.tiles() as usize);
    for ty in 0..l.tiles_y() {
        for tx in 0..l.tiles_x() {
            out.push(tile_hash(bytes, l, tx, ty));
        }
    }
    out
}

/// One written range's hash from its parts' tile hashes in order (the
/// planes or subresources it was copied as), each part with its data
/// bytes and tiles across.
pub(crate) fn fold(parts: &[(u32, u32, &[[u32; 4]])]) -> [u32; 4] {
    let mut h = SEED;
    let mut mix = |v: [u32; 4]| {
        for j in 0..4 {
            h[j] = fmix(h[j] ^ v[j]).wrapping_mul(0x9E37_79B1).wrapping_add(0x7F4A_7C15 ^ j as u32);
        }
    };
    for &(total, across, tiles) in parts {
        mix([total, across, tiles.len() as u32, 0x0b5e_55ed]);
        for t in tiles {
            mix(*t);
        }
    }
    h.map(fmix)
}

pub(crate) fn hex(h: [u32; 4]) -> String {
    format!("{:08x}{:08x}{:08x}{:08x}", h[0], h[1], h[2], h[3])
}

/// Ranges of `size` units given out first fit and given back, joined with
/// their neighbours.
#[derive(Debug)]
pub(crate) struct Room {
    size: u64,
    /// Free ranges, sorted, none touching.
    free: Vec<(u64, u64)>,
}

impl Room {
    pub(crate) fn new(size: u64) -> Room {
        Room { size, free: if size > 0 { vec![(0, size)] } else { Vec::new() } }
    }

    /// `len` units at a multiple of `align` (a power of two).
    pub(crate) fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let len = len.max(1);
        for k in 0..self.free.len() {
            let (s, e) = self.free[k];
            let at = s.next_multiple_of(align);
            if at.checked_add(len).is_some_and(|end| end <= e) {
                let end = at + len;
                self.free.remove(k);
                let mut i = k;
                if s < at {
                    self.free.insert(i, (s, at));
                    i += 1;
                }
                if end < e {
                    self.free.insert(i, (end, e));
                }
                return Some(at);
            }
        }
        None
    }

    pub(crate) fn give(&mut self, at: u64, len: u64) {
        let len = len.max(1);
        let (mut s, mut e) = (at, at + len);
        debug_assert!(e <= self.size);
        let k = self.free.partition_point(|&(fs, _)| fs < s);
        debug_assert!(k == 0 || self.free[k - 1].1 <= s, "given back twice");
        debug_assert!(k == self.free.len() || e <= self.free[k].0, "given back twice");
        let mut k = k;
        if k > 0 && self.free[k - 1].1 == s {
            s = self.free[k - 1].0;
            self.free.remove(k - 1);
            k -= 1;
        }
        if k < self.free.len() && self.free[k].0 == e {
            e = self.free[k].1;
            self.free.remove(k);
        }
        self.free.insert(k, (s, e));
    }

    pub(crate) fn free_units(&self) -> u64 {
        self.free.iter().map(|(s, e)| e - s).sum()
    }
}

/// What a command wrote, for the pass: a buffer range or a title texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Written {
    Span(u64, u64),
    Texture(usize),
    /// Memory that is neither a known buffer range nor a known texture.
    Unknown,
}

/// A write to hash: what, and the command (list, index) and its `w` index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Writer {
    pub(crate) what: Written,
    pub(crate) l: u64,
    pub(crate) i: u32,
    pub(crate) k: u32,
}

/// The writes of a command: buffer ranges `w`, of which `textures` (title
/// resource, index into `w`) are textures.
pub(crate) fn writers(l: u64, i: u32, w: &[(u64, u64)], textures: &[(usize, usize)]) -> Vec<Writer> {
    w.iter()
        .enumerate()
        .map(|(k, &(s, e))| {
            let what = textures.iter().find(|&&(_, tk)| tk == k).map_or(Written::Span(s, e), |&(r, _)| Written::Texture(r));
            Writer { what, l, i, k: k as u32 }
        })
        .collect()
}

/// Kinds of command whose draws make passes.
pub(crate) fn is_draw(kind: &str) -> bool {
    matches!(kind, "draw" | "draw_indexed" | "draw_indirect" | "mesh" | "mesh_indirect")
}

/// Kinds that neither write nor end a pass.
fn passes_through(kind: &str) -> bool {
    matches!(kind, "barrier" | "query")
}

/// The draws of a list into one set of targets since the pass began: what
/// they wrote, each by the last draw that wrote it.
#[derive(Debug, Default)]
pub(crate) struct Pass {
    targets: Option<(Vec<usize>, Option<usize>)>,
    /// The targets the command about to be recorded draws into.
    next: Option<(Vec<usize>, Option<usize>)>,
    writers: Vec<Writer>,
}

impl Pass {
    /// Before a command of kind `kind` (`draw_targets`: a draw's). The
    /// writes of the pass it ends, if it ends one.
    pub(crate) fn before(&mut self, kind: &str, draw_targets: Option<(&[usize], Option<usize>)>) -> Vec<Writer> {
        if passes_through(kind) {
            return Vec::new();
        }
        let next = draw_targets.filter(|_| is_draw(kind)).map(|(t, d)| (t.to_vec(), d));
        let same = next.is_some() && next == self.targets;
        self.next = next;
        if same { Vec::new() } else { self.end() }
    }

    /// After a draw: its writes join the pass.
    pub(crate) fn drew(&mut self, writers: Vec<Writer>) {
        if self.targets.is_none() || self.targets != self.next {
            let ended = self.end();
            debug_assert!(ended.is_empty(), "a pass ends before the draw that begins another");
            self.targets = self.next.clone().or(Some((Vec::new(), None)));
        }
        for w in writers {
            self.writers.retain(|o| w.what == Written::Unknown || o.what != w.what);
            self.writers.push(w);
        }
    }

    /// The pass ends (another kind of command, the list closes): its
    /// writes, in the order their last writer made them.
    pub(crate) fn end(&mut self) -> Vec<Writer> {
        self.targets = None;
        std::mem::take(&mut self.writers)
    }
}

/// Where a command's hashes were taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum At {
    Cmd,
    PassEnd,
}

/// One written range's outcome: its hash, the subresource it is of (mip,
/// slice; none: all of the range), and its tiles (tile size in elements,
/// hashes) when they are kept.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Hashed { k: u32, hash: [u32; 4], sub: Option<(u32, u32)>, tiles: Option<(u32, Vec<[u32; 4]>)> },
    Cut { k: u32 },
}

/// The fields a command's line gets: `,"oh":[...]` and the rest, as the
/// tape format has them; none for no outcome.
pub(crate) fn fields_text(at: At, outcomes: &[Outcome]) -> Option<String> {
    use std::fmt::Write;
    if outcomes.is_empty() {
        return None;
    }
    let mut oh = Vec::new();
    let mut oht = Vec::new();
    let mut cut = Vec::new();
    for o in outcomes {
        match o {
            Outcome::Hashed { k, hash, sub, tiles } => {
                let sub_text = sub.map_or(String::new(), |(m, s)| format!(",[{m},{s}]"));
                oh.push(format!("[{k},\"{}\"{sub_text}]", hex(*hash)));
                if let Some((size, hashes)) = tiles {
                    let list: Vec<String> = hashes.iter().map(|h| format!("\"{}\"", hex(*h))).collect();
                    oht.push(format!("[{k},{size},[{}]{sub_text}]", list.join(",")));
                }
            }
            Outcome::Cut { k } => cut.push(k.to_string()),
        }
    }
    let mut s = String::new();
    if !oh.is_empty() {
        let _ = write!(s, ",\"oh\":[{}]", oh.join(","));
    }
    if !oht.is_empty() {
        let _ = write!(s, ",\"oht\":[{}]", oht.join(","));
    }
    let _ = write!(s, ",\"oh_at\":\"{}\"", if at == At::Cmd { "cmd" } else { "pass_end" });
    if !cut.is_empty() {
        let _ = write!(s, ",\"oh_cut\":[{}]", cut.join(","));
    }
    Some(s)
}

/// Whether barrier range `sub` (`D3D12_BARRIER_SUBRESOURCE_RANGE`: index
/// or first mip, mips, first slice, slices, first plane, planes) holds
/// subresource `index` of a texture of `mips` mips and `slices` slices.
pub(crate) fn sub_holds(sub: [u32; 6], index: u32, mips: u32, slices: u32) -> bool {
    const ALL: u32 = u32::MAX;
    if sub[1] == 0 {
        return sub[0] == ALL || sub[0] == index;
    }
    let mips = mips.max(1);
    let slices = slices.max(1);
    let mip = index % mips;
    let slice = (index / mips) % slices;
    let plane = index / (mips * slices);
    let within = |first: u32, n: u32, v: u32| v >= first && v - first < n;
    within(sub[0], sub[1], mip) && within(sub[2], sub[3].max(1), slice) && within(sub[4], sub[5].max(1), plane)
}

/// Whether a block-compressed format (BC1 to BC7), whose rows are of
/// 4x4 blocks.
pub(crate) fn block_compressed(format: u32) -> bool {
    (70..=84).contains(&format) || (94..=99).contains(&format)
}
