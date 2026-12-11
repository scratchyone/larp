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
//! - The oracle is [`snapshot`] into a hashing sink (HOME-3059's
//!   `replay::bench`, or [`HashSink`]); [`DumpSink`] writes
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
//! | 4 | [`kind::VIEW_ENTRY`]: `crate::texevents` registry textures for views placed with device 0x230 (no object) | `texevents::REGISTRY` entries by start address and description (`Hosted`, rest state shader read) | uploaded from memory at the 0x230 event only; the title keeps the memory as is until release | `Hosted::rest` | (b) once read again: the title keeps a view's memory as is from its 0x230 event to its release, so restored memory at the window is what the event read | re-derived (HOME-3145): `seed` queues every address entry's upload again from restored memory (`texevents::replay_refill`), ahead of the window's first submission; not in the oracle |
//! | 5 | [`kind::MIP_HANDLE`]: streamed mip levels under handles (`crate::mips`, Whole / InPlace / loaded) | `mips::MIPS` records → `texevents` registry entry keyed by handle | bytes pass through the module's buffers and are detiled into the texture; loaded textures' arena pages are given up after the place (`crate::streamed::placed`), so title memory never holds them | rest state (shader read, + copy source for loaded) | (b) by the stream: the side events carry the bytes (`MipsHandOutLoaded` its memory, `MipsLanded` each read's bytes) and the texinfo address is only a name, so the creation stream rebuilds each handle's texture with no title memory; handle values are the run's as long as every hand-out plays in order (it does: events are never trimmed) | re-derived (HOME-3145 verdict; unchecked on a GPU); not in the oracle |
//! | 6 | [`kind::KEPT`]: `crate::mips` kept-texture store (by content name) | `mips::Store` | a cache: a later hand-out of the same name takes it with no read | rest state | (b) by the stream, as row 5: the store fills and empties at the same hand-outs and releases | re-derived (HOME-3145 verdict) |
//! | 7 | [`kind::BUFFER`]: host copies of title buffers (`crate::shadow::Shadow`, table `BUFFERS` by start) | system memory (`pcb`), card memory (`card`, `mapped`), owned (`owned`/`taken`, `crate::ownedslab`), fed graphics heap (`crate::heapfeed`), uploaded buffer objects (`crate::bufobj`), readback objects (`crate::copyback::readbacks`) | mirrored copies: per 64 KiB page the write-watch asking that last copied it (`Shadow::copied`) against the journal's last write (`crate::watch`, stale = never copied or written since); shader writes go back to memory after each submission (so at an idle boundary memory holds them). Owned/taken/readback: the card is the only holder. Fed heap: what shaders write stays in it. Uploaded objects: memory is the truth (re-uploaded at each write lock), but a copy made over memory the title since wrote without a lock differs | buffers: no layouts (common state) | owned/taken/readback/fed: (a). Mirrored: (b) where no page is stale, else (a) with the stale pages' stamps. Uploaded: (b) | snapshot (all); seed (HOME-3145): every copy the player has, wherever it lives (PC memory, mapped card memory, a card copy's CPU side then its card side, or by a copy on the card for card-only ones); a card-only copy the player has not made is made first (`shadow::find`); a mirrored one it has not made is made at its first use from restored memory (the verify calls it `derived-later`). Sends the layer queued before the seed are flushed first, so they cannot land over it |
//! | 8 | [`kind::WINDOW`]: 4 MiB windows of title memory outside buffers (`shadow::LOOSE`) | system or card memory | as mirrored copies | none | as row 7 | as row 7 |
//! | 9 | [`kind::PIECES`]: streamed geometry's large buffers (`crate::pieces`, reserved `crate::sparse` buffers) | `Shadow::pieces` copies over the pieces' address range | made from the arena's system copy at the making (an event); `gpu_written` pieces are the card's, never copied back | sparse: only mapped chunks may be read | (a), but neither a full nor a trimmed play has them yet: pieces are made by the front end's `gbuf_create_resource` (`apps/larp` pieces), a title CPU call no record carries, so the player makes none | not played (HOME-3145): needs a side event for `pieces::make` and its fills (HOME-3048's known gap) before seeding means anything |
//! | 10 | [`kind::READBACK_BUFFER`]: `crate::copyback::buffers` readback buffers the title reads by address or Map | `copyback::buffers::KEPT` | card writes, copied behind each submission | readback heap | not card state: the only reader is the title's CPU, absent in a play, and what it did with the bytes is already in the stream (its later calls and memory). The buffers are asked for by front-end hooks (`texture_buffer`, `item_block`), no record carries them, so the player has none; an item block as a list's copy destination names a run's host address | nothing to seed (HOME-3145). Played: the asks (`texture_buffer`, which makes the texture's host copy), item blocks, item copies and frees are side events (kinds 27–30); the player makes its own blocks and maps the run's block address to its own, so the item copy is recorded into the same list at the same place |
//! | 11 | [`kind::QUERY_ANSWERS`]: occlusion answers per title query heap (`crate::query::Answers`) | CPU memory | written when lists land; resolved into title buffers by `ResolveQueryData` | none | (a) only for a query ended before the window and resolved in it (an occlusion test read a frame late); within a frame (b) | census only. Design (HOME-3145): a registry of live heaps in `crate::query` (made at `create`, gone at release), snapshot of each heap's answer words under key (run object address, sub 0), seed through `replay::object` to the player's heap; the oracle then sees answers through the resolved buffers |
//! | 12 | [`kind::RT_STRUCTURE`]: ray-tracing structures (`crate::rt`, `crate::bvh`) | layer buffers whose *host card addresses* the title is given as its structure memory | built by the title's (translated) build calls in lists | structure state | title-visible: the title holds their card addresses in its memory. (a) in principle, but opaque bytes: needs serialize/deserialize with relocation, and the card addresses cannot be forced (host GPU VAs). Not in the oracle (exactness tier: ray tracing may differ, Rachel 2026-12-10) | played (HOME-3145), see "Ray-tracing structures" below; trim (step 3) not done |
//! | 13 | [`kind::PRESENTED`]: the presented picture | the present's copy | card only | n/a | oracle only | HOME-3059's `replay::bench` (a screenshot's pixels, kind 0xffff) |
//!
//! # Ray-tracing structures in a play (row 12, HOME-3145's design)
//!
//! The title is handed host GPU virtual addresses as its structures' memory
//! and writes them into its own memory (instance records' structure
//! addresses, root and descriptor arguments, ray-query constants). A player's
//! card gives its own structures other addresses, and D3D12 cannot place a
//! buffer at a chosen GPU address. So the player translates instead:
//!
//! 1. **A block table.** The title's structure memory is the layer's
//!    buffers: each block the title asks for (`xmem_alloc_wc_256_or_break`:
//!    its arena's block, each top level's, the cube's, the quad's;
//!    `crate::rt` `block`) is a host buffer and the title gets its card
//!    address, then hands out ranges of it itself. Those asks are front-end
//!    hooks of title CPU code. **Done:** a side event per block made and
//!    freed (run card address, size), per arena answer (the player has no
//!    title allocator to ask: `bvh::handed_out`/`in_arena` answer from the
//!    run's), and per build, rehydrate and copy with every byte of title
//!    memory the layer read inside the call (`side::journal_read`, from
//!    `host::read_into`), written back before the player plays it. The
//!    player keeps each block under the run's address (`rt::replay_block`),
//!    so every name the title's calls and memory use finds it; the card is
//!    told the player's own address (`rt::host_address`: a range lookup and
//!    an add; the identity in a live run). Prebuilt
//!    structures (rehydrates) are named by title addresses of streamed
//!    memory, the same in both processes: not translated.
//! 2. **Where it is applied** (done: the build and copy destinations, which
//!    make every `Structure::gpu`, so the instance pass's (title, host)
//!    table, copy sources and the heap's structure views follow; and a
//!    structure view's address a shader takes as numbers, `draw.rs`):
//!    every place the layer takes a structure's
//!    address from the title: a build's or copy's destination and source,
//!    `rt::range_at` (which finds the record by address), the title's
//!    scratch range (`title_scratch`), the top-level build's instance pass
//!    (it already rewrites each instance's bottom-level title address into
//!    its host structure's by the layer's records; with records keyed by the
//!    translated address it needs nothing more), structure views and root
//!    arguments (descriptor creation, and `play::address`, which already
//!    maps fence addresses the same way). Title memory is never rewritten:
//!    the title's CPU reads its own records back.
//! 3. **Trim.** Builds before the window are list commands of frames not
//!    played, so a trimmed play has empty structures. At the window the
//!    capture serializes every live structure
//!    (`CopyRaytracingAccelerationStructure` SERIALIZE into a read-back
//!    buffer; one pack piece per structure, key (`RT_STRUCTURE`, run address,
//!    0, size)); the seed deserializes each at its translated address after
//!    rewriting the BLAS address list after the serialized header
//!    (`D3D12_SERIALIZED_RAYTRACING_ACCELERATION_STRUCTURE_HEADER`'s
//!    `NumBottomLevelAccelerationStructurePointersAfterHeader`) by the same
//!    delta. Serialized data is valid only on the same driver: the seed checks
//!    `CheckDriverMatchingIdentifier` and refuses (skips row 12, says so) on a
//!    mismatch, so captures die with a driver update; a rebuild from recorded
//!    build inputs is the fallback, and differs where the geometry's memory
//!    changed since the build.
//! 4. **The oracle** leaves structures out (bytes are driver-opaque and
//!    addresses differ by the delta); what they decide is checked through the
//!    targets the frame's rays write.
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
    /// The presented picture (`super::oracle::PRESENT_KIND`'s value).
    pub const PRESENTED: u16 = 0xffff;

    /// Every kind.
    pub const ALL: [u16; 14] = [
        TEXTURE,
        TWIN,
        TWIN_PLANE,
        PLACED,
        VIEW_ENTRY,
        MIP_HANDLE,
        KEPT,
        BUFFER,
        WINDOW,
        PIECES,
        READBACK_BUFFER,
        QUERY_ANSWERS,
        RT_STRUCTURE,
        PRESENTED,
    ];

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
        ALL.into_iter().find(|&k| self::name(k) == name)
    }
}

/// Where [`snapshot`] hands its pieces.
pub trait Sink {
    /// One piece: its key, the bookkeeping that goes with it ([`Meta`],
    /// encoded) and its bytes.
    fn put(&mut self, key: &Key, meta: &[u8], bytes: &[u8]) -> anyhow::Result<()>;

    /// Whether the piece's resource is read at all (its subresource
    /// aside): a sink for a few pieces spares the card the rest.
    fn wants(&self, _key: &Key) -> bool {
        true
    }
}

/// Where [`seed`] takes the pieces from.
pub trait Source {
    /// Every key held, in order.
    fn keys(&self) -> Vec<Key>;
    /// A piece's bookkeeping and bytes.
    fn get(&self, key: &Key) -> anyhow::Result<(Vec<u8>, Vec<u8>)>;
    /// A piece's bookkeeping, and the hashes of its bytes and bookkeeping.
    fn hashed(&self, key: &Key) -> anyhow::Result<(Vec<u8>, [u8; 32], [u8; 32])> {
        let (meta, bytes) = self.get(key)?;
        let (data, m) = (
            *blake3::hash(&bytes).as_bytes(),
            *blake3::hash(&meta).as_bytes(),
        );
        Ok((meta, data, m))
    }
}

/// A source that keeps the hashes of what is read from it, so a check of
/// a seed against it needs no second read of every byte
/// ([`Source::hashed`] answers from them).
pub struct Hashing<'a> {
    pub inner: &'a dyn Source,
    kept: std::cell::RefCell<std::collections::HashMap<Key, (Vec<u8>, [u8; 32], [u8; 32])>>,
}

impl<'a> Hashing<'a> {
    pub fn new(inner: &'a dyn Source) -> Self {
        Hashing {
            inner,
            kept: Default::default(),
        }
    }
}

impl Source for Hashing<'_> {
    fn keys(&self) -> Vec<Key> {
        self.inner.keys()
    }

    fn get(&self, key: &Key) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
        let (meta, bytes) = self.inner.get(key)?;
        super::play::progress(self.kept.borrow().len() as u64 + 1);
        let hashes = (
            meta.clone(),
            *blake3::hash(&bytes).as_bytes(),
            *blake3::hash(&meta).as_bytes(),
        );
        self.kept.borrow_mut().insert(*key, hashes);
        Ok((meta, bytes))
    }

    fn hashed(&self, key: &Key) -> anyhow::Result<(Vec<u8>, [u8; 32], [u8; 32])> {
        if let Some(h) = self.kept.borrow().get(key) {
            return Ok(h.clone());
        }
        self.inner.hashed(key)
    }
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
        for k in kind::ALL {
            let i = usize::from(k).min(15);
            if self.pieces[i] != 0 {
                out += &format!(
                    "{} {} ({:.1} MiB) ",
                    kind::name(k),
                    self.pieces[i],
                    self.bytes[i] as f64 / 1048576.0
                );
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
        anyhow::ensure!(
            version == META_VERSION,
            "card meta: version {version}, this build reads {META_VERSION}"
        );
        let meta = match r.take(1)?[0] {
            1 => {
                let mut t = TextureMeta::default();
                for w in &mut t.host {
                    *w = u64::from_le_bytes(r.array()?);
                }
                for w in &mut t.title {
                    *w = u32::from_le_bytes(r.array()?);
                }
                for w in [
                    &mut t.layout,
                    &mut t.row_bytes,
                    &mut t.rows,
                    &mut t.depth,
                    &mut t.flags,
                ] {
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
                let stale = (0..pages)
                    .map(|i| bits[i / 8] >> (i % 8) & 1 == 1)
                    .collect();
                Meta::Buffer(BufferMeta {
                    start,
                    len,
                    placement,
                    flags,
                    stale,
                })
            }
            3 => return Ok(Meta::Other(r.0.to_vec())),
            other => anyhow::bail!("card meta: unknown record {other}"),
        };
        anyhow::ensure!(
            r.0.is_empty(),
            "card meta: {} bytes past the record",
            r.0.len()
        );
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
pub fn pack_rows(
    pitched: &[u8],
    row_pitch: usize,
    row_bytes: usize,
    rows: usize,
    depth: usize,
) -> Option<Vec<u8>> {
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
pub fn unpack_rows(
    packed: &[u8],
    row_pitch: usize,
    row_bytes: usize,
    rows: usize,
    depth: usize,
) -> Option<Vec<u8>> {
    if packed.len() != row_bytes * rows * depth || row_pitch < row_bytes {
        return None;
    }
    let mut out = vec![0u8; row_pitch * rows * depth];
    for (i, row) in packed
        .chunks(row_bytes.max(1))
        .enumerate()
        .take(rows * depth)
    {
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
    if asked == 0 {
        (1, true)
    } else {
        (asked, false)
    }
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
        anyhow::ensure!(
            !self.hashes.contains_key(key),
            "card oracle: two pieces under one key {key:?}"
        );
        self.hashes.insert(
            *key,
            (
                bytes.len() as u64,
                *blake3::hash(bytes).as_bytes(),
                *blake3::hash(meta).as_bytes(),
            ),
        );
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
        let (k, a) = part
            .split_once(':')
            .map_or((part, None), |(k, a)| (k, Some(a)));
        let kind = match k {
            "*" => None,
            k => Some(kind::parse(k).ok_or_else(|| anyhow::anyhow!("card dump: no kind {k:?}"))?),
        };
        let address = a
            .map(|a| {
                let a = a.trim_start_matches("0x");
                u64::from_str_radix(a, 16)
                    .map_err(|e| anyhow::anyhow!("card dump: address {a:?}: {e}"))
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
        format!(
            "{}-{:x}-{}-{:016x}",
            kind::name(key.kind),
            key.address,
            key.sub,
            key.variant
        )
    }

    fn wants(&self, key: &Key) -> bool {
        self.wanted.iter().any(|w| {
            w.kind.is_none_or(|k| k == key.kind) && w.address.is_none_or(|a| a == key.address)
        })
    }
}

impl Sink for DumpSink<'_> {
    fn put(&mut self, key: &Key, meta: &[u8], bytes: &[u8]) -> anyhow::Result<()> {
        if self.wants(key) {
            std::fs::create_dir_all(&self.folder)?;
            let base = self.folder.join(Self::name(key));
            std::fs::write(base.with_extension("bin"), bytes)?;
            std::fs::write(base.with_extension("meta"), meta)?;
            if let Some(json) = dump_json(key, meta, bytes) {
                std::fs::write(base.with_extension("json"), json)?;
            }
        }
        self.inner.put(key, meta, bytes)
    }
}

/// The sidecar HOME-3061's reader takes beside a dumped texture
/// subresource: DXGI format number, the subresource's width and height,
/// `row_pitch` (the bytes are packed rows, so the row's bytes), and the
/// piece's names. No colour space: the layer does not know what a title
/// target holds (the reader assumes, or is told). `None` for pieces that
/// are not texture bytes.
pub fn dump_json(key: &Key, meta: &[u8], bytes: &[u8]) -> Option<String> {
    let Ok(Meta::Texture(t)) = Meta::decode(meta) else {
        return None;
    };
    if bytes.is_empty() {
        return None;
    }
    let mips = t.host[4].max(1);
    let mip = u64::from(key.sub) % mips;
    let width = (t.host[1] >> mip).max(1);
    let height = (t.host[2] >> mip).max(1);
    Some(format!(
        "{{\"format\": {}, \"width\": {width}, \"height\": {height}, \"row_pitch\": {}, \"rows\": {}, \"depth\": {}, \"kind\": \"{}\", \"resource\": \"{:#x}\", \"variant\": \"{:016x}\", \"subresource\": {}, \"layout\": {}, \"blake3\": \"{}\"}}\n",
        t.host[5],
        t.row_bytes,
        t.rows,
        t.depth,
        kind::name(key.kind),
        key.address,
        key.variant,
        key.sub,
        t.layout,
        hex(blake3::hash(bytes).as_bytes())
    ))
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
        let mut file = std::fs::File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        file.write_all(PACK_MAGIC)?;
        Ok(Pack {
            path: path.to_owned(),
            file,
            index: Default::default(),
        })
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
            anyhow::ensure!(
                body + u64::from(meta) + bytes <= len,
                "{}: record at {at} cut short",
                path.display()
            );
            anyhow::ensure!(
                index.insert(key, (body, meta, bytes)).is_none(),
                "{}: {key:?} twice",
                path.display()
            );
            at = body + u64::from(meta) + bytes;
            file.seek(SeekFrom::Start(at))?;
        }
        Ok(Pack {
            path: path.to_owned(),
            file,
            index,
        })
    }
}

impl Sink for Pack {
    fn put(&mut self, key: &Key, meta: &[u8], bytes: &[u8]) -> anyhow::Result<()> {
        let at = self.file.seek(SeekFrom::End(0))?;
        anyhow::ensure!(
            !self.index.contains_key(key),
            "{}: {key:?} put twice",
            self.path.display()
        );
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
        self.index.insert(
            *key,
            (at + HEADER as u64, meta.len() as u32, bytes.len() as u64),
        );
        Ok(())
    }
}

impl Source for Pack {
    fn keys(&self) -> Vec<Key> {
        self.index.keys().copied().collect()
    }

    fn get(&self, key: &Key) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
        let &(at, meta, bytes) = self
            .index
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("{}: no {key:?}", self.path.display()))?;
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
pub fn snapshot(sink: &mut dyn Sink) -> anyhow::Result<()> {
    snapshot_counted(sink).map(drop)
}

/// [`snapshot`], with what it read and skipped.
pub fn snapshot_counted(sink: &mut dyn Sink) -> anyhow::Result<Tally> {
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
pub fn seed(source: &dyn Source) -> anyhow::Result<()> {
    seed_counted(source).map(drop)
}

/// [`seed`], with what it put back and skipped.
pub fn seed_counted(source: &dyn Source) -> anyhow::Result<Tally> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn key(kind: u16, address: u64, sub: u32, variant: u64) -> Key {
        Key {
            kind,
            address,
            sub,
            variant,
        }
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
            let m = Meta::Buffer(BufferMeta {
                start: 0x20_0000_0000,
                len: 65536 * pages as u64,
                placement: 4,
                flags: flag::CARD_ONLY,
                stale,
            });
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
        assert_eq!(
            variant_of(&[]),
            u64::from_le_bytes(blake3::hash(b"").as_bytes()[..8].try_into().unwrap())
        );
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
        let stale: Vec<bool> = copied
            .iter()
            .zip(written)
            .map(|(&c, w)| page_stale(c, w))
            .collect();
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
        assert_eq!(
            d,
            vec![
                (w, "bytes differ"),
                (key(kind::PRESENTED, 0, 0, 0), "only in the second")
            ]
        );
        let lines = a.lines();
        assert_eq!(lines.lines().count(), 2);
        assert!(
            lines.starts_with("texture 0x002000000000 0 0000000000001234 6 "),
            "{lines}"
        );
        assert!(lines.contains(&hex(blake3::hash(b"pixels").as_bytes())));
    }

    #[test]
    fn dump_sink_writes_wanted_keys_and_passes_all_on() {
        let dir = std::env::temp_dir().join(format!("larp-card-dump-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut hashes = HashSink::default();
        {
            let mut d = DumpSink {
                inner: &mut hashes,
                folder: dir.clone(),
                wanted: parse_wanted("texture:0x10, buffer").unwrap(),
            };
            d.put(&key(kind::TEXTURE, 0x10, 2, 5), b"meta", b"abc")
                .unwrap();
            d.put(&key(kind::TEXTURE, 0x20, 0, 5), b"meta", b"def")
                .unwrap();
            d.put(&key(kind::BUFFER, 0x99, 0, 0), b"", b"ghi").unwrap();
        }
        assert_eq!(hashes.hashes.len(), 3);
        let mut files: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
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
        assert_eq!(
            std::fs::read(dir.join("texture-10-2-0000000000000005.bin")).unwrap(),
            b"abc"
        );
        let tm = TextureMeta {
            host: [3, 1920, 1080, 1, 4, 10, 1, 4],
            row_bytes: 3840,
            rows: 540,
            depth: 1,
            layout: 6,
            ..Default::default()
        };
        let json = dump_json(
            &key(kind::TEXTURE, 0x20, 5, 1),
            &Meta::Texture(tm).encode(),
            b"x",
        )
        .unwrap();
        assert!(
            json.starts_with(
                "{\"format\": 10, \"width\": 960, \"height\": 540, \"row_pitch\": 3840,"
            ),
            "{json}"
        );
        assert!(json.contains("\"subresource\": 5"));
        assert!(dump_json(&key(kind::BUFFER, 0, 0, 0), b"", b"x").is_none());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(parse_wanted("nothing:1").is_err());
        assert_eq!(
            parse_wanted("*").unwrap(),
            vec![Wanted {
                kind: None,
                address: None
            }]
        );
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
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(len - 1)
            .unwrap();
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
        for k in kind::ALL {
            assert_eq!(kind::parse(kind::name(k)), Some(k));
        }
        assert_eq!(kind::name(99), "unknown");
    }
}
