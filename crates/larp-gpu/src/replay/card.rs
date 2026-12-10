//! The card's own state of title resources, for a capture's start and for
//! the oracle: what the card wrote and keeps on the host, which title
//! memory does not hold (decision 0007: "the host keeps what it writes into
//! a texture on the host, so the texture's title memory holds what it held
//! before").
//!
//! Interface (owned by HOME-3048; the census and the bodies are HOME-3058's):
//! - [`snapshot`]: called at a frame boundary with every queue idle and the
//!   submit thread drained. Hands each piece of state to the sink.
//! - [`seed`]: called by the player after the creation stream has played
//!   and title memory is restored (and the write watch reset), before the
//!   window plays. Puts each piece back so the layer's next use of it is as
//!   the run's would have been.
//! - The oracle is [`snapshot`] into a [`HashSink`]; [`DumpSink`] writes
//!   chosen pieces as raw files beside it; [`Pack`] is the capture's
//!   `card/` file, a sink while capturing and a source while playing.
//!
//! Keys name a piece by what both processes share: a title resource's GPU
//! address and subresource, a handle's value, never a host object's address
//! ([`Key`]).
//!
//! # Census: where the layer keeps title resources' state on the card
//!
//! Classes: **(a)** held only on the host (or held in title memory only as
//! of an event the creation stream replays before memory is restored), so
//! snapshotted and seeded; **(b)** re-derived from restored title memory by
//! the replaying process as the run had it; **(c)** the layer's own history
//! (upscalers, frame generation), outside bit-exactness. "Done" says what
//! this module does with it today.
//!
//! One fact decides most rows: the player plays the creation stream
//! *before* title memory is restored, so everything the layer reads from
//! title memory *at an event* during that stream (a placed view's upload, a
//! texture object's fill at its creation, a piece's bytes at its making, a
//! mip read landing) reads memory that is not the run's yet. Such state is
//! class (a) even where its source is title memory, unless the event comes
//! again after the restore.
//!
//! | # | Kind | Where the host object lives | Freshness vs title memory | Layout/state tracking | Class | Done |
//! |---|------|-----------------------------|---------------------------|-----------------------|-------|------|
//! | 1 | [`kind::TEXTURE`]: host copy of a title texture object (targets, depth, UAV textures, copy/resolve destinations, and texture objects the title fills) | `crate::resource` `Resource::host` (`Hosted::made`, an `Arc<HostTexture>`), made at first use; all live ones in `TEXTURES` | targets/depth/UAV and `host_written` (copy/resolve dest): card is the truth, title memory never updated. Evented textures (`Hosted::evented`, `locked`): filled whole from memory at their making and at each event (`crate::texevents` `object_made`, `object_unmapped`, `video_written`), never at a use | `HostTexture::layouts` (per subresource, from the title's barriers as submitted, `crate::barriers`) | (a) for card-written; (a) also for evented ones (the live copy holds memory as of the last event, not as of the window start, and the replay's fill would run before the restore) | snapshot + seed |
//! | 2 | [`kind::TWIN`], [`kind::TWIN_PLANE`]: colour twin of a depth texture shaders also write, and its plane | `crate::resource::Twin` beside the host copy | card only | `HostTexture::rest` (legacy state, layer-owned) | (a) | snapshot + seed |
//! | 3 | [`kind::PLACED`]: textures `crate::resource::texture_at` makes for views placed at a title object's or a target's memory | `PLACED_TEXTURES` (address, 14-word description) → resource, kept for the run; host copy as row 1 | as row 1 (evented if over an evented object; `crate::texture::alias` copies a target into it) | as row 1 | (a) | snapshot + seed (made again by `texture_at` from the key's description) |
//! | 4 | [`kind::VIEW_ENTRY`]: `crate::texevents` registry textures for views placed with device 0x230 (no object) | `texevents::REGISTRY` entries by start address and description (`Hosted`, rest state shader read) | uploaded from memory at the 0x230 event only; the title keeps the memory as is until release | `Hosted::rest` | (a) (the event replays before the restore) | census only: needs `texevents` enumeration and a way to mark the entry drained |
//! | 5 | [`kind::MIP_HANDLE`]: streamed mip levels under handles (`crate::mips`, Whole / InPlace / loaded) | `mips::MIPS` records → `texevents` registry entry keyed by handle | bytes pass through the module's buffers and are detiled into the texture; loaded textures' arena pages are given up after the place (`crate::streamed::placed`), so title memory never holds them | rest state (shader read, + copy source for loaded) | (a); handle values are deterministic only if the creation stream replays every hand-out in order | census only |
//! | 6 | [`kind::KEPT`]: `crate::mips` kept-texture store (by content name) | `mips::Store` | a cache: a later hand-out of the same name takes it with no read | rest state | (a) (changes what later hand-outs do: no read, no upload) | census only |
//! | 7 | [`kind::BUFFER`]: host copies of title buffers (`crate::shadow::Shadow`, table `BUFFERS` by start) | system memory (`pcb`), card memory (`card`, `mapped`), owned (`owned`/`taken`, `crate::ownedslab`), fed graphics heap (`crate::heapfeed`), uploaded buffer objects (`crate::bufobj`), readback objects (`crate::copyback::readbacks`) | mirrored copies: per 64 KiB page the write-watch asking that last copied it (`Shadow::copied`) against the journal's last write (`crate::watch`, stale = never copied or written since); shader writes go back to memory after each submission (so at an idle boundary memory holds them). Owned/taken/readback: the card is the only holder. Fed heap: what shaders write stays in it. Uploaded objects: memory is the truth (re-uploaded at each write lock), but a copy made over memory the title since wrote without a lock differs | buffers: no layouts (common state) | owned/taken/readback/fed: (a). Mirrored: (b) where no page is stale, else (a) with the stale pages' stamps. Uploaded: (b) | snapshot (all); seed of an existing copy's bytes and stamps |
//! | 8 | [`kind::WINDOW`]: 4 MiB windows of title memory outside buffers (`shadow::LOOSE`) | system or card memory | as mirrored copies | none | as row 7 | as row 7 |
//! | 9 | [`kind::PIECES`]: streamed geometry's large buffers (`crate::pieces`, reserved `crate::sparse` buffers) | `Shadow::pieces` copies over the pieces' address range | made from the arena's system copy at the making (an event); `gpu_written` pieces are the card's, never copied back | sparse: only mapped chunks may be read | (a) | census only (mapped chunks need `crate::sparse` enumeration) |
//! | 10 | [`kind::READBACK_BUFFER`]: `crate::copyback::buffers` readback buffers the title reads by address or Map | `copyback::buffers::KEPT` | card writes, copied behind each submission | readback heap | (a) (the title reads last frame's copy); their addresses are host allocations the title sees: they need address forcing (HOME-3048) | census only |
//! | 11 | [`kind::QUERY_ANSWERS`]: occlusion answers per title query heap (`crate::query::Answers`) | CPU memory | written when lists land; resolved into title buffers by `ResolveQueryData` | none | (a) for answers the window resolves but frames before it began | census only (key: the heap's run object address) |
//! | 12 | [`kind::RT_STRUCTURE`]: ray-tracing structures (`crate::rt`, `crate::bvh`) | layer buffers whose *host card addresses* the title is given as its structure memory | built by the title's (translated) build calls in lists | structure state | title-visible: the title holds their card addresses in its memory. (a) in principle, but opaque bytes: needs serialize/deserialize with relocation, and the card addresses cannot be forced (host GPU VAs). Not in the oracle (exactness tier: ray tracing may differ, Rachel 2026-12-10) | census only, open question to HOME-3048 |
//! | 13 | [`kind::PRESENTED`]: the presented picture | the swap chain's back buffer / the present copy | card only | n/a | oracle only | H2 helper's (hashed through [`Sink::put`] with this kind) |
//!
//! Not title state, so not here: `crate::texheap` and `crate::heaps`
//! (allocators; their contents are the rows above), `crate::poolheap` (the
//! alias pool's *placement*: host copies of title resources the title
//! aliases share memory, so seeding two aliased copies writes one memory
//! twice; the seed keeps the order of the snapshot, see [`seed`]),
//! `crate::tiled_mips` (opt-in, off by default: a row-5 handle's texture
//! when on), `crate::indirect` scratch (rewritten before each read),
//! staging and upload memory, descriptor heaps (rebuilt by the creation
//! stream and the window's calls), `crate::memory`'s raw-view directory
//! (rebuilt from faults; the first window frame may differ: noted).
//!
//! Class (c), the layer's own history, out of scope for bit-exactness (the
//! player turns them off): `crate::dlss` (DLSS / FSR upscaler history),
//! `crate::rr` (Ray Reconstruction), `crate::dlssfg`, `crate::slfg`,
//! `crate::fsrfg`, `crate::mvfg`, `crate::mfg` (frame generation),
//! `crate::hudless`, `crate::sharpen` / `crate::nis`, `crate::reflex`,
//! `crate::overlay`, `crate::hdr` / `crate::uicolour` output conversion,
//! `crate::vrs` shading-rate images, and NRC where a build has it.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[cfg(windows)]
mod gpu;

/// What names one piece of card state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key {
    /// What kind of piece ([`kind`]).
    pub kind: u16,
    /// The title's GPU address of the resource (or the handle's value, or
    /// for an object with no address the run's object address).
    pub address: u64,
    /// The subresource, or 0.
    pub sub: u32,
    /// What tells apart pieces at one address: for textures a hash of the
    /// title's description ([`variant_of`]), for windows their length; 0
    /// where one address names one piece.
    pub variant: u64,
}

/// The kinds of [`Key`] (the census's rows).
pub mod kind {
    /// A title texture object's host copy, by its memory's address.
    pub const TEXTURE: u16 = 1;
    /// The colour twin of a depth texture shaders write.
    pub const TWIN: u16 = 2;
    /// The twin's plane texture.
    pub const TWIN_PLANE: u16 = 3;
    /// A texture made for views placed at an object's memory.
    pub const PLACED: u16 = 4;
    /// A placed view's registry texture (device 0x230).
    pub const VIEW_ENTRY: u16 = 5;
    /// A mip handle's texture, by handle value.
    pub const MIP_HANDLE: u16 = 6;
    /// A kept mip texture, by content name.
    pub const KEPT: u16 = 7;
    /// A title buffer's host copy, by its start.
    pub const BUFFER: u16 = 8;
    /// A window of title memory outside buffers, by start (variant: length).
    pub const WINDOW: u16 = 9;
    /// A large buffer of streamed geometry's pieces.
    pub const PIECES: u16 = 10;
    /// A readback buffer of a texture the title's CPU reads.
    pub const READBACK_BUFFER: u16 = 11;
    /// A query heap's answers.
    pub const QUERY_ANSWERS: u16 = 12;
    /// A ray-tracing structure.
    pub const RT_STRUCTURE: u16 = 13;
    /// The presented picture.
    pub const PRESENTED: u16 = 14;

    /// A short name for file names and lines.
    pub fn name(kind: u16) -> &'static str {
        match kind {
            TEXTURE => "texture",
            TWIN => "twin",
            TWIN_PLANE => "twin-plane",
            PLACED => "placed",
            VIEW_ENTRY => "view-entry",
            MIP_HANDLE => "mip-handle",
            KEPT => "kept",
            BUFFER => "buffer",
            WINDOW => "window",
            PIECES => "pieces",
            READBACK_BUFFER => "readback",
            QUERY_ANSWERS => "query",
            RT_STRUCTURE => "rt",
            PRESENTED => "presented",
            _ => "unknown",
        }
    }

    /// The kind a [`name`] names.
    pub fn parse(name: &str) -> Option<u16> {
        (1..=PRESENTED).find(|&k| self::name(k) == name)
    }
}

/// Where [`snapshot`] hands its pieces.
pub trait Sink {
    /// One piece: its key, the bookkeeping that goes with it ([`Meta`],
    /// encoded) and its bytes.
    fn put(&mut self, key: &Key, meta: &[u8], bytes: &[u8]) -> anyhow::Result<()>;
}

/// Where [`seed`] takes the pieces from.
pub trait Source {
    /// Every key held, in order.
    fn keys(&self) -> Vec<Key>;
    /// A piece's bookkeeping and bytes.
    fn get(&self, key: &Key) -> anyhow::Result<(Vec<u8>, Vec<u8>)>;
}

/// What [`snapshot`] and [`seed`] did, by kind: for the log and the tests.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Tally {
    /// Pieces handed to the sink or seeded.
    pub pieces: [u64; 16],
    /// Their bytes.
    pub bytes: [u64; 16],
    /// Pieces known but not read or not put back, with why.
    pub skipped: Vec<(Key, &'static str)>,
}

impl Tally {
    fn add(&mut self, key: &Key, bytes: usize) {
        let k = usize::from(key.kind).min(15);
        self.pieces[k] += 1;
        self.bytes[k] += bytes as u64;
    }

    fn skip(&mut self, key: Key, why: &'static str) {
        self.skipped.push((key, why));
    }

    /// One line: pieces and MiB by kind, then skips by reason.
    pub fn line(&self) -> String {
        let mut out = String::new();
        for k in 1..=kind::PRESENTED {
            let i = usize::from(k);
            if self.pieces[i] != 0 {
                out += &format!("{} {} ({:.1} MiB) ", kind::name(k), self.pieces[i], self.bytes[i] as f64 / 1048576.0);
            }
        }
        let mut why = std::collections::BTreeMap::<&str, u64>::new();
        for (_, w) in &self.skipped {
            *why.entry(w).or_default() += 1;
        }
        for (w, n) in why {
            out += &format!("skipped {n} ({w}) ");
        }
        out.trim_end().to_owned()
    }
}

/// A texture subresource's bookkeeping, or a buffer's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Meta {
    /// A texture subresource. The bytes are its rows packed (no row
    /// pitch), slice after slice: the same in any build and driver.
    Texture(TextureMeta),
    /// A buffer's host copy: the bytes are the whole copy.
    Buffer(BufferMeta),
    /// Bookkeeping of another kind (opaque here).
    Other(Vec<u8>),
}

/// A texture subresource's bookkeeping ([`Meta::Texture`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextureMeta {
    /// The host texture's description: dimension, width, height, depth or
    /// array size, mips, DXGI format, samples, resource flags.
    pub host: [u64; 8],
    /// For [`kind::PLACED`]: the title's 14-word description `texture_at`
    /// is asked with; zeros otherwise.
    pub title: [u32; 14],
    /// The layout (`D3D12_BARRIER_LAYOUT`) the title's barriers left the
    /// subresource in; for a layer-owned texture (twins) its resting legacy
    /// state.
    pub layout: u32,
    /// Bytes of one row, rows of one slice, slices (the footprint).
    pub row_bytes: u32,
    pub rows: u32,
    pub depth: u32,
    /// [`flag`] bits.
    pub flags: u32,
}

/// [`TextureMeta::flags`] and [`BufferMeta::flags`].
pub mod flag {
    /// The host wrote the texture by a copy or resolve.
    pub const HOST_WRITTEN: u32 = 1;
    /// Its contents come from the title's events.
    pub const EVENTED: u32 = 2;
    /// The title wrote it by a lock though its contents are the host's.
    pub const LOCKED: u32 = 4;
    /// Its host copy was fed by an event.
    pub const FED: u32 = 8;
    /// The subresource's layout is UNDEFINED: no bytes (none are defined).
    pub const UNDEFINED: u32 = 16;
    /// Multisampled: not read (a copy to a buffer cannot read it). No bytes.
    pub const MSAA_UNREAD: u32 = 32;
    /// A layer-owned texture: `layout` is its resting legacy state.
    pub const OWN: u32 = 64;
    /// A buffer copy the card alone holds (owned, taken, readback, fed).
    pub const CARD_ONLY: u32 = 128;
}

/// A buffer copy's bookkeeping ([`Meta::Buffer`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BufferMeta {
    /// The title range the copy holds: start and length.
    pub start: u64,
    pub len: u64,
    /// Where the copy lives (`Shadow::placement`'s order: 0 pcb, 1 pcw,
    /// 2 mapped, 3 card, 4 owned, 5 fed, 6 uploaded, 7 pieces).
    pub placement: u8,
    /// [`flag`] bits.
    pub flags: u32,
    /// Per 64 KiB page from `start / PAGE`: the title wrote it after the
    /// copy last took it, or the copy never took it (`crate::shadow`'s
    /// "stale"), so the copy's bytes there are not title memory's.
    pub stale: Vec<bool>,
}

const META_MAGIC: &[u8; 4] = b"LRCM";
const META_VERSION: u16 = 1;

impl Meta {
    /// The encoding the sinks store.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(160);
        out.extend_from_slice(META_MAGIC);
        out.extend_from_slice(&META_VERSION.to_le_bytes());
        match self {
            Meta::Texture(t) => {
                out.push(1);
                for w in t.host {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                for w in t.title {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                for w in [t.layout, t.row_bytes, t.rows, t.depth, t.flags] {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            Meta::Buffer(b) => {
                out.push(2);
                out.extend_from_slice(&b.start.to_le_bytes());
                out.extend_from_slice(&b.len.to_le_bytes());
                out.push(b.placement);
                out.extend_from_slice(&b.flags.to_le_bytes());
                out.extend_from_slice(&(b.stale.len() as u32).to_le_bytes());
                let mut bits = vec![0u8; b.stale.len().div_ceil(8)];
                for (i, &s) in b.stale.iter().enumerate() {
                    bits[i / 8] |= u8::from(s) << (i % 8);
                }
                out.extend_from_slice(&bits);
            }
            Meta::Other(bytes) => {
                out.push(3);
                out.extend_from_slice(bytes);
            }
        }
        out
    }

    /// Reads what [`Meta::encode`] wrote.
    pub fn decode(bytes: &[u8]) -> anyhow::Result<Meta> {
        let mut r = Reader(bytes);
        anyhow::ensure!(r.take(4)? == META_MAGIC, "card meta: not a meta record");
        let version = u16::from_le_bytes(r.array()?);
        anyhow::ensure!(version == META_VERSION, "card meta: version {version}, this build reads {META_VERSION}");
        let meta = match r.take(1)?[0] {
            1 => {
                let mut t = TextureMeta::default();
                for w in &mut t.host {
                    *w = u64::from_le_bytes(r.array()?);
                }
                for w in &mut t.title {
                    *w = u32::from_le_bytes(r.array()?);
                }
                for w in [&mut t.layout, &mut t.row_bytes, &mut t.rows, &mut t.depth, &mut t.flags] {
                    *w = u32::from_le_bytes(r.array()?);
                }
                Meta::Texture(t)
            }
            2 => {
                let start = u64::from_le_bytes(r.array()?);
                let len = u64::from_le_bytes(r.array()?);
                let placement = r.take(1)?[0];
                let flags = u32::from_le_bytes(r.array()?);
                let pages = u32::from_le_bytes(r.array()?) as usize;
                let bits = r.take(pages.div_ceil(8))?;
                let stale = (0..pages).map(|i| bits[i / 8] >> (i % 8) & 1 == 1).collect();
                Meta::Buffer(BufferMeta { start, len, placement, flags, stale })
            }
            3 => return Ok(Meta::Other(r.0.to_vec())),
            other => anyhow::bail!("card meta: unknown record {other}"),
        };
        anyhow::ensure!(r.0.is_empty(), "card meta: {} bytes past the record", r.0.len());
        Ok(meta)
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        anyhow::ensure!(self.0.len() >= n, "card record: cut short");
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> anyhow::Result<[u8; N]> {
        Ok(self.take(N)?.try_into()?)
    }
}

/// The [`Key::variant`] of a texture: the first 8 bytes of the BLAKE3 hash
/// of the words that describe it (the title's description as the layer
/// keeps it). Both processes create the texture from the same call, so
/// they agree.
pub fn variant_of(words: &[u64]) -> u64 {
    let mut h = blake3::Hasher::new();
    for w in words {
        h.update(&w.to_le_bytes());
    }
    let mut v = [0u8; 8];
    v.copy_from_slice(&h.finalize().as_bytes()[..8]);
    u64::from_le_bytes(v)
}

/// Copies `rows` rows of `row_bytes` each, `depth` slices, from a buffer
/// laid out with `row_pitch` between rows (and `rows * row_pitch` between
/// slices, as `GetCopyableFootprints` lays a subresource out) into packed
/// rows. `None` if `pitched` is too short.
pub fn pack_rows(pitched: &[u8], row_pitch: usize, row_bytes: usize, rows: usize, depth: usize) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(row_bytes * rows * depth);
    for z in 0..depth {
        for y in 0..rows {
            let at = (z * rows + y) * row_pitch;
            out.extend_from_slice(pitched.get(at..at + row_bytes)?);
        }
    }
    Some(out)
}

/// The reverse of [`pack_rows`]: packed rows into a buffer with
/// `row_pitch` between rows. `None` if `packed` is not the size the
/// footprint says.
pub fn unpack_rows(packed: &[u8], row_pitch: usize, row_bytes: usize, rows: usize, depth: usize) -> Option<Vec<u8>> {
    if packed.len() != row_bytes * rows * depth || row_pitch < row_bytes {
        return None;
    }
    let mut out = vec![0u8; row_pitch * rows * depth];
    for (i, row) in packed.chunks(row_bytes.max(1)).enumerate().take(rows * depth) {
        out[i * row_pitch..i * row_pitch + row_bytes].copy_from_slice(row);
    }
    Some(out)
}

/// What a seeded mirrored buffer copy's per-page stamps (`Shadow::copied`:
/// the write-watch asking after which each page was last copied, 0 never)
/// become, so the layer refreshes exactly the pages the run would have.
///
/// `stale[i]`: in the run the page was never copied, or the title wrote it
/// after the copy took it (the copy's bytes there are not memory's). `now`:
/// the replaying process's current asking number, taken after the write
/// watch was reset following the memory restore ([`stamp_now`] makes sure
/// it is not 0). A stale page gets 0 (never copied: the next refresh that
/// covers it copies it, as the run's would); a fresh one gets `now`, which
/// no write recorded after the reset can be at or below.
pub fn restored_stamps(stale: &[bool], now: u64) -> Vec<u64> {
    debug_assert!(now != 0);
    stale.iter().map(|&s| if s { 0 } else { now }).collect()
}

/// Whether a page is stale for a copy that took it at asking `copied`
/// (0: never) when the journal last found it written at `written` (0:
/// never): `crate::shadow`'s own test, the one [`restored_stamps`] keeps.
pub fn page_stale(copied: u64, written: u64) -> bool {
    copied == 0 || written > copied
}

/// The asking number [`restored_stamps`] needs, made non-zero by an asking
/// with nothing in it when the journal has none yet.
pub fn stamp_now(asked: u64) -> (u64, bool) {
    if asked == 0 { (1, true) } else { (asked, false) }
}

/// The order [`seed`] writes pieces in: by address and variant, so one
/// resource's pieces are together, its texture's subresources before its
/// twin's. Host copies that share memory (`crate::poolheap`, the title's
/// alias pool) are written in this order too, so where two overlap the
/// later one's bytes win, which need not be the run's: open question in
/// the census.
pub fn seed_order(mut keys: Vec<Key>) -> Vec<Key> {
    keys.sort_by_key(|k| (k.address, k.variant, k.kind, k.sub));
    keys
}

/// A sink that hashes: the oracle. Each piece's bytes are hashed with
/// BLAKE3 apart from its bookkeeping, so two builds whose layouts differ
/// but whose pictures do not compare equal on the bytes.
#[derive(Default)]
pub struct HashSink {
    /// Per key: (bytes, hash of the bytes, hash of the meta).
    pub hashes: std::collections::BTreeMap<Key, (u64, [u8; 32], [u8; 32])>,
}

impl Sink for HashSink {
    fn put(&mut self, key: &Key, meta: &[u8], bytes: &[u8]) -> anyhow::Result<()> {
        anyhow::ensure!(!self.hashes.contains_key(key), "card oracle: two pieces under one key {key:?}");
        self.hashes
            .insert(*key, (bytes.len() as u64, *blake3::hash(bytes).as_bytes(), *blake3::hash(meta).as_bytes()));
        Ok(())
    }
}

impl HashSink {
    /// The golden file's text: one line per key, in key order:
    /// `kind address sub variant bytes data-hash meta-hash`.
    pub fn lines(&self) -> String {
        let mut out = String::new();
        for (k, (len, data, meta)) in &self.hashes {
            out += &format!(
                "{} {:#014x} {} {:016x} {} {} {}\n",
                kind::name(k.kind),
                k.address,
                k.sub,
                k.variant,
                len,
                hex(data),
                hex(meta)
            );
        }
        out
    }

    /// The keys whose bytes differ between two oracles, and those only one
    /// has.
    pub fn differ(&self, other: &HashSink) -> Vec<(Key, &'static str)> {
        let mut out = Vec::new();
        for (k, (_, data, _)) in &self.hashes {
            match other.hashes.get(k) {
                None => out.push((*k, "only in the first")),
                Some((_, d, _)) if d != data => out.push((*k, "bytes differ")),
                Some(_) => {}
            }
        }
        for k in other.hashes.keys() {
            if !self.hashes.contains_key(k) {
                out.push((*k, "only in the second"));
            }
        }
        out
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Which pieces a [`DumpSink`] writes out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wanted {
    pub kind: Option<u16>,
    pub address: Option<u64>,
}

/// Parses `kind[:address],...` (`texture:0x2000c00000,buffer`, `*` for
/// every kind): the pieces to dump raw.
pub fn parse_wanted(text: &str) -> anyhow::Result<Vec<Wanted>> {
    let mut out = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (k, a) = part.split_once(':').map_or((part, None), |(k, a)| (k, Some(a)));
        let kind = match k {
            "*" => None,
            k => Some(kind::parse(k).ok_or_else(|| anyhow::anyhow!("card dump: no kind {k:?}"))?),
        };
        let address = a
            .map(|a| {
                let a = a.trim_start_matches("0x");
                u64::from_str_radix(a, 16).map_err(|e| anyhow::anyhow!("card dump: address {a:?}: {e}"))
            })
            .transpose()?;
        out.push(Wanted { kind, address });
    }
    Ok(out)
}

/// A sink that passes every piece on to `inner` and writes the wanted ones
/// raw into a folder: `<kind>-<address>-<sub>-<variant>.bin` with the
/// bookkeeping beside it (`.meta`), for pixel diffs.
pub struct DumpSink<'a> {
    pub inner: &'a mut dyn Sink,
    pub folder: PathBuf,
    pub wanted: Vec<Wanted>,
}

impl DumpSink<'_> {
    /// The file name a key is dumped under (without extension).
    pub fn name(key: &Key) -> String {
        format!("{}-{:x}-{}-{:016x}", kind::name(key.kind), key.address, key.sub, key.variant)
    }

    fn wants(&self, key: &Key) -> bool {
        self.wanted
            .iter()
            .any(|w| w.kind.is_none_or(|k| k == key.kind) && w.address.is_none_or(|a| a == key.address))
    }
}

impl Sink for DumpSink<'_> {
    fn put(&mut self, key: &Key, meta: &[u8], bytes: &[u8]) -> anyhow::Result<()> {
        if self.wants(key) {
            std::fs::create_dir_all(&self.folder)?;
            let base = self.folder.join(Self::name(key));
            std::fs::write(base.with_extension("bin"), bytes)?;
            std::fs::write(base.with_extension("meta"), meta)?;
        }
        self.inner.put(key, meta, bytes)
    }
}

/// The capture's `card/` file: records in the order they were put, each a
/// header (kind u16, address u64, sub u32, variant u64, meta length u32,
/// bytes length u64, little-endian), the meta and the bytes. A sink while
/// capturing; read back as a [`Source`] while playing.
pub struct Pack {
    path: PathBuf,
    file: std::fs::File,
    /// Key → (offset of its meta, meta length, bytes length).
    index: std::collections::BTreeMap<Key, (u64, u32, u64)>,
}

const PACK_MAGIC: &[u8; 8] = b"LARPCRD1";
const HEADER: usize = 2 + 8 + 4 + 8 + 4 + 8;

impl Pack {
    /// A new pack at `path` (made, or emptied).
    pub fn create(path: &Path) -> anyhow::Result<Pack> {
        let mut file = std::fs::File::options().read(true).write(true).create(true).truncate(true).open(path)?;
        file.write_all(PACK_MAGIC)?;
        Ok(Pack { path: path.to_owned(), file, index: Default::default() })
    }

    /// The pack at `path`, its index read.
    pub fn open(path: &Path) -> anyhow::Result<Pack> {
        let mut file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)?;
        anyhow::ensure!(&magic == PACK_MAGIC, "{}: not a card pack", path.display());
        let mut index = std::collections::BTreeMap::new();
        let mut at = 8u64;
        while at < len {
            let mut h = [0u8; HEADER];
            file.read_exact(&mut h)?;
            let mut r = Reader(&h);
            let key = Key {
                kind: u16::from_le_bytes(r.array()?),
                address: u64::from_le_bytes(r.array()?),
                sub: u32::from_le_bytes(r.array()?),
                variant: u64::from_le_bytes(r.array()?),
            };
            let meta = u32::from_le_bytes(r.array()?);
            let bytes = u64::from_le_bytes(r.array()?);
            let body = at + HEADER as u64;
            anyhow::ensure!(body + u64::from(meta) + bytes <= len, "{}: record at {at} cut short", path.display());
            anyhow::ensure!(index.insert(key, (body, meta, bytes)).is_none(), "{}: {key:?} twice", path.display());
            at = body + u64::from(meta) + bytes;
            file.seek(SeekFrom::Start(at))?;
        }
        Ok(Pack { path: path.to_owned(), file, index })
    }
}

impl Sink for Pack {
    fn put(&mut self, key: &Key, meta: &[u8], bytes: &[u8]) -> anyhow::Result<()> {
        let at = self.file.seek(SeekFrom::End(0))?;
        anyhow::ensure!(!self.index.contains_key(key), "{}: {key:?} put twice", self.path.display());
        let mut h = Vec::with_capacity(HEADER);
        h.extend_from_slice(&key.kind.to_le_bytes());
        h.extend_from_slice(&key.address.to_le_bytes());
        h.extend_from_slice(&key.sub.to_le_bytes());
        h.extend_from_slice(&key.variant.to_le_bytes());
        h.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        h.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        self.file.write_all(&h)?;
        self.file.write_all(meta)?;
        self.file.write_all(bytes)?;
        self.index.insert(*key, (at + HEADER as u64, meta.len() as u32, bytes.len() as u64));
        Ok(())
    }
}

impl Source for Pack {
    fn keys(&self) -> Vec<Key> {
        self.index.keys().copied().collect()
    }

    fn get(&self, key: &Key) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
        let &(at, meta, bytes) =
            self.index.get(key).ok_or_else(|| anyhow::anyhow!("{}: no {key:?}", self.path.display()))?;
        let mut file = &self.file;
        file.seek(SeekFrom::Start(at))?;
        let mut m = vec![0u8; meta as usize];
        file.read_exact(&mut m)?;
        let mut b = vec![0u8; bytes as usize];
        file.read_exact(&mut b)?;
        Ok((m, b))
    }
}

/// Hands every piece of the card's state of title resources to `sink`.
/// Every queue must be idle and the submit thread drained (the caller's
/// word); nothing the title can see changes. What the census lists as not
/// done yet is counted in the tally's skips, not read.
pub fn snapshot(sink: &mut dyn Sink) -> anyhow::Result<Tally> {
    #[cfg(windows)]
    {
        gpu::snapshot(sink)
    }
    #[cfg(not(windows))]
    {
        let _ = sink;
        anyhow::bail!("replay::card::snapshot: the card is a D3D12 device's")
    }
}

/// Puts every piece of `source` back, in [`seed_order`]. Call it once the
/// creation stream has played, title memory is restored and the write
/// watch reset, and before the window's first call.
pub fn seed(source: &dyn Source) -> anyhow::Result<Tally> {
    #[cfg(windows)]
    {
        gpu::seed(source)
    }
    #[cfg(not(windows))]
    {
        let _ = source;
        anyhow::bail!("replay::card::seed: the card is a D3D12 device's")
    }
}

/// `LARP_REPLAY_ORACLE`: what [`oracle_after_present`] hashes after each
/// present. 0 (unset): nothing. `1`: the presented planes. `full`: those
/// and every title resource's card state ([`snapshot`]). It drains the
/// card at every present, so it is off unless asked for.
pub fn oracle_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| match std::env::var("LARP_REPLAY_ORACLE").as_deref() {
        Ok("full") | Ok("2") => 2,
        Ok("") | Ok("0") | Err(_) => 0,
        Ok(_) => 1,
    })
}

static ORACLE_OUT: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);

/// Where a play writes `oracle.tsv` (the player sets it; else
/// `LARP_REPLAY_OUT`, else the working folder).
pub fn set_oracle_out(folder: &Path) {
    *ORACLE_OUT.lock().unwrap_or_else(|e| e.into_inner()) = Some(folder.to_owned());
}

fn oracle_out() -> PathBuf {
    ORACLE_OUT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .or_else(|| std::env::var_os("LARP_REPLAY_OUT").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// The `Ev::Oracle` payload: `frame: u64`, then per key `kind: u16,
/// address: u64, sub: u32, variant: u64, blake3: [u8; 32]` (the bytes'
/// hash), little-endian, in key order.
pub fn oracle_payload(frame: u64, hashes: &HashSink) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + hashes.hashes.len() * 54);
    out.extend_from_slice(&frame.to_le_bytes());
    for (k, (_, data, _)) in &hashes.hashes {
        out.extend_from_slice(&k.kind.to_le_bytes());
        out.extend_from_slice(&k.address.to_le_bytes());
        out.extend_from_slice(&k.sub.to_le_bytes());
        out.extend_from_slice(&k.variant.to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

/// Reads what [`oracle_payload`] wrote.
pub fn oracle_items(payload: &[u8]) -> anyhow::Result<(u64, Vec<(Key, [u8; 32])>)> {
    let mut r = Reader(payload);
    let frame = u64::from_le_bytes(r.array()?);
    let mut items = Vec::new();
    while !r.0.is_empty() {
        let key = Key {
            kind: u16::from_le_bytes(r.array()?),
            address: u64::from_le_bytes(r.array()?),
            sub: u32::from_le_bytes(r.array()?),
            variant: u64::from_le_bytes(r.array()?),
        };
        items.push((key, r.array()?));
    }
    Ok((frame, items))
}

/// `oracle.tsv` lines of one frame: `frame kind address sub variant bytes
/// blake3`, tab-separated, in key order.
pub fn oracle_tsv(frame: u64, hashes: &HashSink) -> String {
    let mut out = String::new();
    for (k, (len, data, _)) in &hashes.hashes {
        out += &format!(
            "{frame}\t{}\t{:#x}\t{}\t{:016x}\t{len}\t{}\n",
            kind::name(k.kind),
            k.address,
            k.sub,
            k.variant,
            hex(data)
        );
    }
    out
}

/// After a present returned (capture and play alike, frame `frame`, the
/// present's `planes` and parameters as the title passed them): with
/// [`oracle_level`] on, drains the card, hashes the presented planes
/// ([`kind::PRESENTED`], address = plane index) and, at `full`, every
/// title resource's state, and writes them: an `Ev::Oracle` record while
/// capturing, `oracle.tsv` lines while playing.
pub(crate) fn oracle_after_present(frame: u64, planes: u32, parameters: *const u8) {
    let level = oracle_level();
    if level == 0 || !(super::capturing() || super::replaying()) {
        return;
    }
    let mut hashes = HashSink::default();
    #[cfg(windows)]
    let done = gpu::oracle(&mut hashes, planes, parameters, level >= 2);
    #[cfg(not(windows))]
    let done: anyhow::Result<()> = {
        let _ = (planes, parameters);
        Err(anyhow::anyhow!("no card"))
    };
    if let Err(e) = done {
        tracing::error!(%e, frame, "replay oracle: not taken");
        return;
    }
    if super::capturing() {
        let mut r = super::rec::Rec::event(super::rec::Ev::Oracle);
        r.raw(&oracle_payload(frame, &hashes));
        r.finish();
    } else if super::replaying() {
        let path = oracle_out().join("oracle.tsv");
        let written = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut f| f.write_all(oracle_tsv(frame, &hashes).as_bytes()));
        if let Err(e) = written {
            tracing::error!(%e, path = %path.display(), "replay oracle: not written");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(kind: u16, address: u64, sub: u32, variant: u64) -> Key {
        Key { kind, address, sub, variant }
    }

    #[test]
    fn texture_meta_round_trips() {
        let t = TextureMeta {
            host: [3, 1920, 1080, 1, 1, 10, 1, 4],
            title: [7; 14],
            layout: 2,
            row_bytes: 7680,
            rows: 1080,
            depth: 1,
            flags: flag::HOST_WRITTEN | flag::FED,
        };
        let m = Meta::Texture(t);
        assert_eq!(Meta::decode(&m.encode()).unwrap(), m);
    }

    #[test]
    fn buffer_meta_round_trips_odd_page_counts() {
        for pages in [0usize, 1, 7, 8, 9, 65] {
            let stale = (0..pages).map(|i| i % 3 == 1).collect();
            let m = Meta::Buffer(BufferMeta { start: 0x20_0000_0000, len: 65536 * pages as u64, placement: 4, flags: flag::CARD_ONLY, stale });
            assert_eq!(Meta::decode(&m.encode()).unwrap(), m, "{pages} pages");
        }
    }

    #[test]
    fn meta_refuses_other_versions_and_trailing_bytes() {
        let mut e = Meta::Other(vec![1, 2]).encode();
        assert_eq!(Meta::decode(&e).unwrap(), Meta::Other(vec![1, 2]));
        e[4] = 9;
        assert!(Meta::decode(&e).is_err());
        let mut t = Meta::Texture(TextureMeta::default()).encode();
        t.push(0);
        assert!(Meta::decode(&t).is_err());
        assert!(Meta::decode(b"LRCM").is_err());
    }

    #[test]
    fn variant_is_stable_and_tells_descriptions_apart() {
        let a = variant_of(&[3, 256, 256, 1, 9, 28]);
        assert_eq!(a, variant_of(&[3, 256, 256, 1, 9, 28]));
        assert_ne!(a, variant_of(&[3, 256, 256, 1, 9, 29]));
        // Pinned: a capture made by one build is read by another.
        assert_eq!(variant_of(&[]), u64::from_le_bytes(blake3::hash(b"").as_bytes()[..8].try_into().unwrap()));
    }

    #[test]
    fn rows_pack_and_unpack() {
        // 3 rows of 5 bytes, 2 slices, pitch 8.
        let mut pitched = vec![0xeeu8; 8 * 3 * 2];
        for i in 0..6 {
            for x in 0..5 {
                pitched[i * 8 + x] = (i * 10 + x) as u8;
            }
        }
        let packed = pack_rows(&pitched, 8, 5, 3, 2).unwrap();
        assert_eq!(packed.len(), 30);
        assert_eq!(&packed[5..10], &[10, 11, 12, 13, 14]);
        let back = unpack_rows(&packed, 8, 5, 3, 2).unwrap();
        for i in 0..6 {
            assert_eq!(back[i * 8..i * 8 + 5], pitched[i * 8..i * 8 + 5]);
            assert_eq!(back[i * 8 + 5..i * 8 + 8], [0, 0, 0]);
        }
        assert!(pack_rows(&pitched[..40], 8, 5, 3, 2).is_none());
        assert!(unpack_rows(&packed[1..], 8, 5, 3, 2).is_none());
    }

    /// A synthetic journal: the run copied pages at askings 4, 0 (never),
    /// 6 and 6; the title wrote page 0 at 5, page 2 at 6 and page 3 at 7.
    /// Stale: 0 (5 > 4), 1 (never), 3 (7 > 6); page 2 is fresh.
    #[test]
    fn stamps_restore_what_the_run_would_refresh() {
        let copied = [4u64, 0, 6, 6];
        let written = [5u64, 0, 6, 7];
        let stale: Vec<bool> = copied.iter().zip(written).map(|(&c, w)| page_stale(c, w)).collect();
        assert_eq!(stale, [true, true, false, true]);

        // The player: memory restored, write watch reset; its journal is at
        // asking 0, so an empty asking makes it 1.
        let (now, bumped) = stamp_now(0);
        assert_eq!((now, bumped), (1, true));
        let stamps = restored_stamps(&stale, now);
        assert_eq!(stamps, [0, 0, 1, 0]);
        // No write after the seed: the same pages are stale as in the run.
        let replay_stale: Vec<bool> = stamps.iter().map(|&c| page_stale(c, 0)).collect();
        assert_eq!(replay_stale, stale);
        // The title writes page 2 after the seed: the next asking (2) finds
        // it, and the copy refreshes it, as the run's would.
        assert!(page_stale(stamps[2], now + 1));
        // A write found by an asking before the seed's stamp cannot exist
        // (the watch was reset), so the stamp equal to `now` is safe.
        assert!(!page_stale(stamps[2], now));
        assert_eq!(stamp_now(41), (41, false));
    }

    #[test]
    fn hash_sink_lines_and_differences() {
        let mut a = HashSink::default();
        let mut b = HashSink::default();
        let t = key(kind::TEXTURE, 0x20_0000_0000, 0, 0x1234);
        let w = key(kind::WINDOW, 0x30_0000_0000, 0, 4 << 20);
        a.put(&t, b"m1", b"pixels").unwrap();
        b.put(&t, b"m2", b"pixels").unwrap();
        a.put(&w, b"", b"one").unwrap();
        b.put(&w, b"", b"two").unwrap();
        b.put(&key(kind::PRESENTED, 0, 0, 0), b"", b"p").unwrap();
        assert!(a.put(&t, b"", b"").is_err(), "one key twice");
        let d = a.differ(&b);
        assert_eq!(d, vec![(w, "bytes differ"), (key(kind::PRESENTED, 0, 0, 0), "only in the second")]);
        let lines = a.lines();
        assert_eq!(lines.lines().count(), 2);
        assert!(lines.starts_with("texture 0x002000000000 0 0000000000001234 6 "), "{lines}");
        assert!(lines.contains(&hex(blake3::hash(b"pixels").as_bytes())));
    }

    #[test]
    fn dump_sink_writes_wanted_keys_and_passes_all_on() {
        let dir = std::env::temp_dir().join(format!("larp-card-dump-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut hashes = HashSink::default();
        {
            let mut d = DumpSink { inner: &mut hashes, folder: dir.clone(), wanted: parse_wanted("texture:0x10, buffer").unwrap() };
            d.put(&key(kind::TEXTURE, 0x10, 2, 5), b"meta", b"abc").unwrap();
            d.put(&key(kind::TEXTURE, 0x20, 0, 5), b"meta", b"def").unwrap();
            d.put(&key(kind::BUFFER, 0x99, 0, 0), b"", b"ghi").unwrap();
        }
        assert_eq!(hashes.hashes.len(), 3);
        let mut files: Vec<String> =
            std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        files.sort();
        assert_eq!(
            files,
            [
                "buffer-99-0-0000000000000000.bin",
                "buffer-99-0-0000000000000000.meta",
                "texture-10-2-0000000000000005.bin",
                "texture-10-2-0000000000000005.meta"
            ]
        );
        assert_eq!(std::fs::read(dir.join("texture-10-2-0000000000000005.bin")).unwrap(), b"abc");
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(parse_wanted("nothing:1").is_err());
        assert_eq!(parse_wanted("*").unwrap(), vec![Wanted { kind: None, address: None }]);
    }

    #[test]
    fn pack_round_trips_and_indexes() {
        let path = std::env::temp_dir().join(format!("larp-card-pack-{}.bin", std::process::id()));
        let k1 = key(kind::TEXTURE, 0x20_0000_0000, 3, 7);
        let k2 = key(kind::BUFFER, 0x10, 0, 0);
        let big: Vec<u8> = (0..100_000u32).map(|i| i as u8).collect();
        {
            let mut p = Pack::create(&path).unwrap();
            p.put(&k1, b"meta-one", &big).unwrap();
            p.put(&k2, b"", b"").unwrap();
            assert!(p.put(&k1, b"", b"").is_err());
        }
        let p = Pack::open(&path).unwrap();
        assert_eq!(p.keys(), vec![k1, k2]);
        assert_eq!(p.get(&k1).unwrap(), (b"meta-one".to_vec(), big));
        assert_eq!(p.get(&k2).unwrap(), (vec![], vec![]));
        assert!(p.get(&key(1, 1, 1, 1)).is_err());
        // Cut short: refused, not misread.
        let len = std::fs::metadata(&path).unwrap().len();
        std::fs::File::options().write(true).open(&path).unwrap().set_len(len - 1).unwrap();
        assert!(Pack::open(&path).is_err());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn seed_order_keeps_a_resource_together() {
        let keys = vec![
            key(kind::TWIN, 0x10, 0, 1),
            key(kind::TEXTURE, 0x20, 0, 1),
            key(kind::TEXTURE, 0x10, 1, 1),
            key(kind::TEXTURE, 0x10, 0, 1),
        ];
        assert_eq!(
            seed_order(keys),
            vec![
                key(kind::TEXTURE, 0x10, 0, 1),
                key(kind::TEXTURE, 0x10, 1, 1),
                key(kind::TWIN, 0x10, 0, 1),
                key(kind::TEXTURE, 0x20, 0, 1)
            ]
        );
    }

    #[test]
    fn tally_line_counts_by_kind_and_reason() {
        let mut t = Tally::default();
        t.add(&key(kind::TEXTURE, 1, 0, 0), 1 << 20);
        t.add(&key(kind::TEXTURE, 2, 0, 0), 1 << 20);
        t.skip(key(kind::VIEW_ENTRY, 3, 0, 0), "not done yet");
        assert_eq!(t.line(), "texture 2 (2.0 MiB) skipped 1 (not done yet)");
    }

    #[test]
    fn kind_names_round_trip() {
        for k in 1..=kind::PRESENTED {
            assert_eq!(kind::parse(kind::name(k)), Some(k));
        }
        assert_eq!(kind::name(99), "unknown");
    }

    #[test]
    fn oracle_payload_round_trips_and_tsv_lines() {
        let mut h = HashSink::default();
        let p = key(kind::PRESENTED, 0, 0, 0);
        let t = key(kind::TEXTURE, 0x20_0000_0000, 3, 9);
        h.put(&t, b"m", b"tex").unwrap();
        h.put(&p, b"m", b"picture").unwrap();
        let payload = oracle_payload(42, &h);
        assert_eq!(payload.len(), 8 + 2 * (2 + 8 + 4 + 8 + 32));
        let (frame, items) = oracle_items(&payload).unwrap();
        assert_eq!(frame, 42);
        assert_eq!(items, vec![(t, *blake3::hash(b"tex").as_bytes()), (p, *blake3::hash(b"picture").as_bytes())]);
        assert!(oracle_items(&payload[..payload.len() - 1]).is_err());
        let tsv = oracle_tsv(42, &h);
        let lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(
            lines[1],
            format!("42\tpresented\t0x0\t0\t0000000000000000\t7\t{}", hex(blake3::hash(b"picture").as_bytes()))
        );
    }
}
