//! The runtime's calls into this layer outside the function tables that
//! carry the title's input to the card: view slots given back, streamed mip
//! levels (handles, reads and their bytes), as [`Ev::Side`] events. The
//! player makes the same calls.

use super::rec::{Ev, Rd, Rec};

#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Side {
    SlotFreeing = 1,
    SlotFreed = 2,
    MipsIssued = 3,
    MipsRelease = 4,
    MipsSetLevels = 5,
    MipsHandOut = 6,
    MipsHandOutLoaded = 7,
    MipsReadInto = 8,
    MipsLanded = 9,
    PiecesOpen = 10,
    PiecesClasses = 11,
    PiecesMake = 12,
    PiecesUnmade = 13,
    PiecesEnded = 14,
    PiecesFilled = 15,
    PiecesReleased = 16,
    TableFilled = 17,
    TablesPersistent = 18,
    // The title's graphics heap fed to the card (`crate::heapfeed`, the
    // front end's heap events) and the runtime's views of title memory.
    HeapHooked = 40,
    HeapTransientPool = 41,
    HeapWritten = 42,
    HeapCardsOwn = 43,
    HeapRegions = 44,
    HeapFlipped = 45,
    TitleView = 46,
    StreamedReleased = 47,
    WcReserved = 48,
    WcBorrowed = 49,
    // Ray-tracing structures (`crate::bvh`'s hooks, HOME-3145): 20 on, so
    // HOME-3048's kinds below 20 never meet them.
    RtHooked = 20,
    RtBlock = 21,
    RtFreed = 22,
    RtAnswer = 23,
    RtBuild = 24,
    RtRehydrate = 25,
    RtCopy = 26,
    // Read-back buffers and items' blocks (`crate::copyback::buffers`).
    ItemBlock = 27,
    ItemCopy = 28,
    ItemFree = 29,
    TextureBuffer = 30,
}

/// A call with plain words.
pub(crate) fn words(side: Side, w: &[u64]) {
    if let Some(mut r) = rec(side) {
        for &x in w {
            r.v(x);
        }
        r.finish();
    }
}

/// A call with plain words, then `len` bytes of title memory at `at` (what
/// the call reads there), then a result.
pub(crate) fn words_bytes(side: Side, w: &[u64], at: usize, len: usize, result: u64) {
    if let Some(mut r) = rec(side) {
        for &x in w {
            r.v(x);
        }
        lean_bytes(&mut r, at as *const u8, len);
        r.v(result);
        r.finish();
    }
}

/// Title memory or streamed bytes a side call carries: none in a lean
/// capture before its window (the window's memory and card state stand for
/// them; the player skips a null's copy).
fn lean_bytes(r: &mut Rec, at: *const u8, len: usize) {
    if super::mem::lean_closed() {
        r.bytes(std::ptr::null(), 0);
    } else {
        r.bytes(at, len);
    }
}

/// Puts recorded title memory back at the run's address.
fn put_bytes(at: u64, rd: &mut Rd<'_>) {
    let (bytes, n) = rd.bytes();
    if bytes.is_null() || n == 0 {
        return;
    }
    let p = super::play::commit(at as usize, n);
    if !p.is_null() {
        // SAFETY: committed at the run's address.
        unsafe { std::ptr::copy_nonoverlapping(bytes, p, n) };
        super::play::translate_records(at, n as u64);
    }
}

fn rec(side: Side) -> Option<Rec> {
    // The front end sets the layer up before the title runs (the heap
    // feed's hooks, the pieces' range, the structure builder's hooks):
    // a capture starts at the first of those too, not only at the first
    // reservation or the device.
    super::init();
    if !super::capturing() {
        return None;
    }
    let mut r = Rec::event(Ev::Side);
    r.v(side as u16);
    Some(r)
}

/// A call with one handle.
pub(crate) fn handle(side: Side, handle: u64) {
    if let Some(mut r) = rec(side) {
        r.v(handle);
        r.finish();
    }
}

pub(crate) fn set_levels(handle: u64, first: u32) {
    if let Some(mut r) = rec(Side::MipsSetLevels) {
        r.v(handle).v(first);
        r.finish();
    }
}

pub(crate) fn hand_out(range: &crate::mips::Range, got: u64) {
    if let Some(mut r) = rec(Side::MipsHandOut) {
        r.v(u8::from(range.kind == crate::mips::Kind::InPlace))
            .v(range.texinfo as u64)
            .v(range.class)
            .v(range.desc)
            .v(range.first)
            .v(range.size)
            .v(u8::from(range.cpu_read))
            .v(u8::from(range.shifted))
            .v(range
                .content
                .map_or([u32::MAX; 3], |c| [1, c.path, c.index]))
            .v(got);
        r.finish();
    }
}

pub(crate) fn hand_out_loaded(l: &crate::mips::Loaded, got: u64) {
    if let Some(mut r) = rec(Side::MipsHandOutLoaded) {
        r.v(l.texture as u64)
            .v(l.desc)
            .v(l.memory as u64)
            .v(l.size)
            .v(l.row_prefix_len as u64);
        lean_bytes(&mut r, l.memory as *const u8, l.size as usize);
        r.v(got);
        r.finish();
    }
}

pub(crate) fn read_into(handle: u64, offset: u64, len: u64, got: *mut u8) {
    if let Some(mut r) = rec(Side::MipsReadInto) {
        r.v(handle).v(offset).v(len).p(got);
        r.finish();
    }
}

/// A read's bytes landed in a buffer of [`crate::mips`] at `at`.
pub(crate) fn landed(at: *const u8, len: usize, ok: bool) {
    if let Some(mut r) = rec(Side::MipsLanded) {
        r.v(u8::from(ok));
        lean_bytes(&mut r, at, len);
        r.v(at as u64);
        r.finish();
    }
}

// --- ray-tracing structures and read-back blocks (HOME-3145) ---------------

/// Title memory the layer reads (`crate::host::read_into`) on this thread
/// inside a call being recorded: the player writes it back before it plays
/// the call, so the layer reads there what it read in the run (a build's
/// descriptions, geometry records, transforms, packed index headers).
#[derive(Default)]
pub(crate) struct Journal(pub(crate) Vec<(u64, Vec<u8>)>);

thread_local! {
    static JOURNAL: std::cell::RefCell<Option<Journal>> = const { std::cell::RefCell::new(None) };
}

/// How many threads keep a journal now (the read path's one test).
static JOURNALS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Starts this thread's journal if a capture records (else nothing).
pub(crate) fn journal_begin() -> bool {
    // A lean capture keeps none of the title's memory before its window
    // (`mem::LEAN`): the window's memory and card state stand for it.
    if !super::capturing() || super::mem::lean_closed() {
        return false;
    }
    JOURNAL.with(|j| *j.borrow_mut() = Some(Journal::default()));
    JOURNALS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    true
}

fn journal_end() -> Journal {
    JOURNALS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    JOURNAL.with(|j| j.borrow_mut().take()).unwrap_or_default()
}

/// A list method returned: what the layer read of title memory inside it
/// (descriptor records at binds and draws, `crate::host::read_into`'s
/// reads) goes into the stream ahead of the call's record as an
/// [`Ev::Journal`] event, but for bytes the same as the last journaled at
/// that address. The player writes them back before it plays the call:
/// the title writes descriptor tables and binds them between submissions,
/// where no memory event carries them yet.
pub(crate) fn journal_flush() {
    let journal = journal_end();
    if journal.0.is_empty() {
        return;
    }
    static LAST: std::sync::Mutex<Option<std::collections::HashMap<u64, u64>>> =
        std::sync::Mutex::new(None);
    let fresh: Vec<(u64, Vec<u8>)> = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let last = last.get_or_insert_default();
        journal
            .0
            .into_iter()
            .filter(|(at, b)| {
                let h = u64::from_le_bytes(
                    blake3::hash(b).as_bytes()[..8]
                        .try_into()
                        .unwrap_or_default(),
                );
                last.insert(*at, h) != Some(h)
            })
            .collect()
    };
    if fresh.is_empty() || !super::capturing() {
        return;
    }
    let mut r = Rec::event(Ev::Journal);
    Journal(fresh).put(&mut r);
    r.finish();
}

/// Plays an [`Ev::Journal`] event: the run's bytes back at their addresses.
pub(crate) fn play_journal(rd: &mut Rd<'_>) -> Vec<(u64, u64)> {
    let mut written = Vec::new();
    for (at, bytes) in Journal::read(rd).0 {
        let to = super::play::commit(at as usize, bytes.len());
        if !to.is_null() {
            // SAFETY: committed at the run's address, `bytes.len()` bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, bytes.len()) };
            written.push((at, bytes.len() as u64));
        }
    }
    written
}

/// `crate::host::read_into` read `bytes` of title memory at `at`.
#[inline]
pub(crate) fn journal_read(at: *const u8, bytes: &[u8]) {
    if JOURNALS.load(std::sync::atomic::Ordering::Relaxed) == 0 {
        return;
    }
    JOURNAL.with(|j| {
        if let Some(j) = j.borrow_mut().as_mut() {
            j.0.push((at as u64, bytes.to_vec()));
        }
    });
}

impl Journal {
    pub(crate) fn put(&self, r: &mut Rec) {
        r.v(self.0.len() as u32);
        for (at, b) in &self.0 {
            r.v(*at);
            r.bytes(b.as_ptr(), b.len());
        }
    }

    /// A recorded journal, read back.
    pub(crate) fn read(rd: &mut Rd<'_>) -> Journal {
        let n: u32 = rd.v();
        let mut out = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let at: u64 = rd.v();
            let (p, len) = rd.bytes();
            if p.is_null() || len == 0 {
                continue;
            }
            // SAFETY: the reader's copy holds `len` bytes.
            out.push((at, unsafe { std::slice::from_raw_parts(p, len) }.to_vec()));
        }
        Journal(out)
    }

    /// Writes a recorded journal back into title memory (as the run had it
    /// at the call).
    fn play(rd: &mut Rd<'_>) {
        for (at, bytes) in Journal::read(rd).0 {
            let to = super::play::commit(at as usize, bytes.len());
            if !to.is_null() {
                // SAFETY: committed at the run's address, `bytes.len()` bytes.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, bytes.len()) };
            }
        }
    }
}

pub(crate) fn rt_hooked() {
    if let Some(r) = rec(Side::RtHooked) {
        r.finish();
    }
}

/// A block of structure memory was handed out at `got` (`ours`: a host
/// buffer of the layer's, else title memory the title's function made).
pub(crate) fn rt_block(size: u64, got: u64, ours: bool) {
    if let Some(mut r) = rec(Side::RtBlock) {
        r.v(size).v(got).v(u8::from(ours));
        r.finish();
    }
}

pub(crate) fn rt_freed(at: u64) {
    if let Some(mut r) = rec(Side::RtFreed) {
        r.v(at);
        r.finish();
    }
}

/// The title's arena answered (`kind` 0: its size entry, 1: its owns
/// entry) `answer` for `at`. The player has no title code to ask.
pub(crate) fn rt_answer(kind: u8, at: u64, answer: u64) {
    if let Some(mut r) = rec(Side::RtAnswer) {
        r.v(kind).v(at).v(answer);
        r.finish();
    }
}

/// A build, rehydrate or copy returned; the journal begun for it
/// ([`journal_begin`]) is what the layer read of title memory inside it.
pub(crate) fn rt_call(side: Side, list: usize, a: u64, b: u64, c: u64) {
    let journal = journal_end();
    if let Some(mut r) = rec(side) {
        r.v(list as u64).v(a).v(b).v(c);
        journal.put(&mut r);
        r.finish();
    }
}

pub(crate) fn item_block(resource: usize, level: u32, slice: u32, pitch: u32, size: u32, got: u64) {
    if let Some(mut r) = rec(Side::ItemBlock) {
        r.v(resource as u64)
            .v(level)
            .v(slice)
            .v(pitch)
            .v(size)
            .v(got);
        r.finish();
    }
}

pub(crate) fn item_copy(list: usize, block: usize) {
    if let Some(mut r) = rec(Side::ItemCopy) {
        r.v(list as u64).v(block as u64);
        r.finish();
    }
}

pub(crate) fn item_free(block: usize) {
    if let Some(mut r) = rec(Side::ItemFree) {
        r.v(block as u64);
        r.finish();
    }
}

pub(crate) fn texture_buffer(resource: usize, case: u8, got: u64) {
    if let Some(mut r) = rec(Side::TextureBuffer) {
        r.v(resource as u64).v(case).v(got);
        r.finish();
    }
}

/// The run's item blocks to the player's (the title names a block by the
/// address it was given).
static ITEM_BLOCKS: std::sync::Mutex<std::collections::BTreeMap<u64, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

fn object_of(run: u64) -> Result<usize, String> {
    match super::object(run) {
        Some(o) if !o.is_null() || run == 0 => Ok(o as usize),
        _ => {
            super::play::missing_object(run);
            Err(format!(
                "an object of the run the player has not made ({run:#x})"
            ))
        }
    }
}

fn play_rt(side: u16, rd: &mut Rd<'_>) -> Result<(), String> {
    match side {
        s if s == Side::RtHooked as u16 => crate::bvh::now_hooked(0),
        s if s == Side::RtBlock as u16 => {
            let (size, at, ours): (u64, u64, u8) = (rd.v(), rd.v(), rd.v());
            if !crate::rt::replay_block(size, at, ours != 0) {
                return Err("a block of structure memory the player could not make".into());
            }
        }
        s if s == Side::RtFreed as u16 => {
            crate::rt::freed(rd.v());
        }
        s if s == Side::RtAnswer as u16 => {
            let (kind, at, answer): (u8, u64, u64) = (rd.v(), rd.v(), rd.v());
            crate::bvh::replay_answer(kind, at, answer);
        }
        s if s == Side::RtBuild as u16
            || s == Side::RtRehydrate as u16
            || s == Side::RtCopy as u16 =>
        {
            let (list, a, b, c): (u64, u64, u64, u64) = (rd.v(), rd.v(), rd.v(), rd.v());
            Journal::play(rd);
            let list = object_of(list)?;
            if s == Side::RtBuild as u16 {
                crate::rt::built(list, a as u32, b as *const u8);
            } else if s == Side::RtRehydrate as u16 {
                crate::rt::rehydrated(list, a as u32, b as *const u8, c as *const u64);
            } else {
                crate::rt::copied(list, a, b, c as u32);
            }
        }
        s if s == Side::ItemBlock as u16 => {
            let resource = object_of(rd.v())?;
            let (level, slice, pitch, size, run): (u32, u32, u32, u32, u64) =
                (rd.v(), rd.v(), rd.v(), rd.v(), rd.v());
            match crate::copyback::buffers::item_block(resource, level, slice, pitch, size) {
                Ok(ours) => {
                    ITEM_BLOCKS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(run, ours as u64);
                }
                Err(why) if run != 0 => return Err(format!("an item block the run had: {why}")),
                Err(_) => {}
            }
        }
        s if s == Side::ItemCopy as u16 => {
            let list = object_of(rd.v())?;
            let run: u64 = rd.v();
            let ours = ITEM_BLOCKS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&run)
                .copied();
            let Some(ours) = ours else {
                return Err("an item copy into a block the player has not made".into());
            };
            crate::copyback::buffers::item_copy(list, ours as usize);
        }
        s if s == Side::ItemFree as u16 => {
            let run: u64 = rd.v();
            let ours = ITEM_BLOCKS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&run);
            if let Some(ours) = ours {
                crate::copyback::buffers::item_free(ours as usize);
            }
        }
        s if s == Side::TextureBuffer as u16 => {
            let resource = object_of(rd.v())?;
            let (case, _run): (u8, u64) = (rd.v(), rd.v());
            let case =
                crate::copyback::buffers::Case::from_u8(case).ok_or("an unknown read-back case")?;
            let _ = crate::copyback::buffers::texture_buffer(resource, case);
        }
        _ => return Err(format!("unknown side call {side}")),
    }
    Ok(())
}

/// The player's side: the run's read buffers (start, len) to the player's.
#[derive(Default)]
pub(crate) struct Buffers(std::collections::BTreeMap<u64, (u64, usize)>);

/// Plays one side event.
pub(crate) fn play(rd: &mut Rd<'_>, buffers: &mut Buffers) -> Result<(), String> {
    let side: u16 = rd.v();
    match side {
        s if s == Side::SlotFreeing as u16 => crate::descriptor::view_slot_freeing(rd.v()),
        s if s == Side::SlotFreed as u16 => crate::descriptor::view_slot_freed(rd.v()),
        s if s == Side::MipsIssued as u16 => crate::mips::issued(rd.v()),
        s if s == Side::MipsRelease as u16 => crate::mips::release(rd.v()),
        s if s == Side::MipsSetLevels as u16 => {
            let (h, first): (u64, u32) = (rd.v(), rd.v());
            let _ = crate::mips::set_levels(h, first);
        }
        s if s == Side::MipsHandOut as u16 => {
            let in_place: u8 = rd.v();
            let texinfo: u64 = rd.v();
            let content: [u32; 3];
            let range = crate::mips::Range {
                kind: if in_place != 0 {
                    crate::mips::Kind::InPlace
                } else {
                    crate::mips::Kind::Whole
                },
                texinfo: texinfo as usize,
                class: rd.v(),
                desc: rd.v(),
                first: rd.v(),
                size: rd.v(),
                cpu_read: rd.v::<u8>() != 0,
                shifted: rd.v::<u8>() != 0,
                content: {
                    content = rd.v();
                    (content[0] == 1).then_some(crate::mips::Content {
                        path: content[1],
                        index: content[2],
                    })
                },
            };
            let was: u64 = rd.v();
            let got = crate::mips::hand_out(&range);
            super::play::returned(super::rec::T_EVENT, Ev::Side as u16, was, got);
        }
        s if s == Side::MipsHandOutLoaded as u16 => {
            let texture: u64 = rd.v();
            let desc: [u32; 14] = rd.v();
            let memory: u64 = rd.v();
            let size: u64 = rd.v();
            let row_prefix_len: u64 = rd.v();
            let (bytes, n) = rd.bytes();
            if !bytes.is_null() {
                let p = super::play::commit(memory as usize, n);
                if !p.is_null() {
                    // SAFETY: committed at the run's address.
                    unsafe { std::ptr::copy_nonoverlapping(bytes, p, n) };
                }
            }
            let was: u64 = rd.v();
            let l = crate::mips::Loaded {
                texture: texture as usize,
                desc,
                memory: memory as usize,
                size,
                row_prefix_len: row_prefix_len as usize,
            };
            let got = crate::mips::hand_out_loaded(&l);
            super::play::returned(super::rec::T_EVENT, Ev::Side as u16, was, got);
        }
        s if s == Side::MipsReadInto as u16 => {
            let (h, offset, len): (u64, u64, u64) = (rd.v(), rd.v(), rd.v());
            let run = rd.p();
            let ours = crate::mips::read_into(h, offset, len);
            buffers.0.insert(run, (ours as u64, len as usize));
        }
        s if s == Side::MipsLanded as u16 => {
            let ok: u8 = rd.v();
            let (bytes, n) = rd.bytes();
            let run = rd.p();
            let Some((&start, &(ours, len))) = buffers.0.range(..=run).next_back() else {
                return Err("mip bytes landed in no buffer the player has".into());
            };
            if run + n as u64 > start + len as u64 {
                return Err("mip bytes landed past their buffer".into());
            }
            let at = (ours + (run - start)) as *mut u8;
            if !bytes.is_null() {
                // SAFETY: inside the player's buffer of that read.
                unsafe { std::ptr::copy_nonoverlapping(bytes, at, n) };
            }
            let into = crate::mips::destination(at as usize, n);
            crate::mips::landed(into, ok != 0);
        }
        s if s == Side::PiecesOpen as u16 => {
            let (base, len): (u64, u64) = (rd.v(), rd.v());
            crate::pieces::open(base as usize, len as usize);
        }
        s if s == Side::PiecesClasses as u16 => {
            let (a, b): (u64, u64) = (rd.v(), rd.v());
            crate::pieces::classes(a as usize, b as usize);
        }
        s if s == Side::PiecesMake as u16 => {
            let (object, vtable, system, len, bind): (u64, u64, u64, u64, u64) =
                (rd.v(), rd.v(), rd.v(), rd.v(), rd.v());
            put_bytes(system, rd);
            let was: u64 = rd.v();
            let got = crate::pieces::make(
                object as usize,
                vtable as usize,
                system as usize,
                len as usize,
                bind as u16,
            )
            .unwrap_or(0);
            super::play::returned(super::rec::T_EVENT, Ev::Side as u16, was, got);
        }
        s if s == Side::PiecesUnmade as u16 => crate::pieces::unmade(rd.v()),
        s if s == Side::PiecesEnded as u16 => {
            let (object, system): (u64, u64) = (rd.v(), rd.v());
            crate::pieces::ended(object as usize, system as usize);
        }
        s if s == Side::PiecesFilled as u16 => {
            let (system, len): (u64, u64) = (rd.v(), rd.v());
            put_bytes(system, rd);
            let _: u64 = rd.v();
            crate::pieces::filled(system as usize, len as usize);
        }
        s if s == Side::TableFilled as u16 => {
            let (table, layout): (u64, u64) = (rd.v(), rd.v());
            put_bytes(layout, rd);
            let _: u64 = rd.v();
            crate::tablefill::filled(table, layout);
        }
        s if s == Side::TablesPersistent as u16 => {
            let count: u64 = rd.v();
            let n: u32 = rd.v();
            let tables: Vec<(u64, u64, u32)> = (0..n / 3)
                .map(|_| (rd.v::<u64>(), rd.v::<u64>(), rd.v::<u64>() as u32))
                .collect();
            let nl: u32 = rd.v();
            let mut layouts = Vec::with_capacity(nl as usize);
            for _ in 0..nl {
                let l: u64 = rd.v();
                put_bytes(l, rd);
                layouts.push(l);
            }
            crate::tablefill::replay_persistent(count as usize, &tables, layouts);
        }
        s if s == Side::PiecesReleased as u16 => {
            let (system, len): (u64, u64) = (rd.v(), rd.v());
            crate::pieces::released(system as usize, len as usize);
        }
        s if (Side::RtHooked as u16..40).contains(&s) => play_rt(s, rd)?,
        s if s >= Side::HeapHooked as u16 => play_heap(s, rd)?,
        _ => return Err(format!("unknown side call {side}")),
    }
    Ok(())
}

/// The heap feed's calls: a list of `(from, to)` pairs.
pub(crate) fn pairs(side: Side, pairs: &[(usize, usize)]) {
    if let Some(mut r) = rec(side) {
        r.v(pairs.len() as u32);
        for &(a, b) in pairs {
            r.v(a as u64).v(b as u64);
        }
        r.finish();
    }
}

/// The heap feed's named regions.
pub(crate) fn regions(named: &[crate::heapfeed::Region]) {
    if let Some(mut r) = rec(Side::HeapRegions) {
        r.v(named.len() as u32);
        for n in named {
            r.v(n.from as u64).v(n.to as u64);
            r.bytes(n.name.as_ptr(), n.name.len());
        }
        r.finish();
    }
}

fn play_heap(s: u16, rd: &mut Rd<'_>) -> Result<(), String> {
    let read_pairs = |rd: &mut Rd<'_>| {
        let n: u32 = rd.v();
        (0..n)
            .map(|_| (rd.v::<u64>() as usize, rd.v::<u64>() as usize))
            .collect::<Vec<_>>()
    };
    match s {
        s if s == Side::HeapHooked as u16 => crate::heapfeed::hooked(),
        s if s == Side::HeapTransientPool as u16 => {
            let (a, b): (u64, u64) = (rd.v(), rd.v());
            crate::heapfeed::transient_pool((a as usize, b as usize));
        }
        s if s == Side::HeapWritten as u16 => {
            let (address, len, event): (u64, u64, u64) = (rd.v(), rd.v(), rd.v());
            put_bytes(address, rd);
            let _: u64 = rd.v();
            crate::heapfeed::written(
                address as usize,
                len as usize,
                crate::heapfeed::Event::from_index(event as u8),
            );
        }
        s if s == Side::HeapCardsOwn as u16 => crate::heapfeed::cards_own(&read_pairs(rd)),
        s if s == Side::HeapRegions as u16 => {
            let n: u32 = rd.v();
            let mut named = Vec::new();
            for _ in 0..n {
                let (from, to): (u64, u64) = (rd.v(), rd.v());
                let (p, len) = rd.bytes();
                let name = if p.is_null() {
                    ""
                } else {
                    // SAFETY: the copy holds `len` bytes of the run's name.
                    let s = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(p, len) })
                        .into_owned();
                    Box::leak(s.into_boxed_str())
                };
                named.push(crate::heapfeed::Region {
                    name,
                    from: from as usize,
                    to: to as usize,
                });
            }
            crate::heapfeed::regions(&named);
        }
        s if s == Side::HeapFlipped as u16 => crate::heapfeed::flipped(),
        s if s == Side::TitleView as u16 => {
            let (at, len, section, offset): (u64, u64, u64, u64) = (rd.v(), rd.v(), rd.v(), rd.v());
            crate::titleviews::title_memory_view(
                at as usize,
                len as usize,
                section as usize,
                offset,
            );
        }
        s if s == Side::StreamedReleased as u16 => {
            let (cpu, size, gpu, title, len, how): (u64, u64, u64, u64, u64, u64) =
                (rd.v(), rd.v(), rd.v(), rd.v(), rd.v(), rd.v());
            let windows = crate::streamed::Windows {
                cpu: cpu as usize,
                size: size as usize,
                gpu: gpu as usize,
            };
            let how = if how == 0 {
                crate::streamed::Release::Chunk
            } else {
                crate::streamed::Release::InMap
            };
            crate::streamed::released(windows, title as usize, len as usize, how);
        }
        s if s == Side::WcReserved as u16 => {
            let (base, len, protect): (u64, u64, u64) = (rd.v(), rd.v(), rd.v());
            crate::wcdemand::reserved(base as usize, len as usize, protect as u32);
        }
        s if s == Side::WcBorrowed as u16 => {
            let (mem_flags, bind, memory, len): (u64, u64, u64, u64) =
                (rd.v(), rd.v(), rd.v(), rd.v());
            crate::wcheap::created_borrowed(crate::wcheap::Resource {
                mem_flags: mem_flags as u16,
                bind: bind as u16,
                memory: memory as usize,
                len: len as usize,
            });
        }
        _ => return Err(format!("unknown heap side call {s}")),
    }
    Ok(())
}

/// The persistent descriptor tables as the layer read them from the title's
/// objects: `count`, then (start, end, index) per table, the layouts by
/// index, and each layout's bytes.
pub(crate) fn persistent_tables(count: usize, tables: &[u64], layouts: &[u64]) {
    if let Some(mut r) = rec(Side::TablesPersistent) {
        r.v(count as u64).v(tables.len() as u32);
        for &w in tables {
            r.v(w);
        }
        r.v(layouts.len() as u32);
        for &l in layouts {
            r.v(l);
            r.bytes(l as *const u8, crate::tablefill::layout_len(l));
        }
        r.finish();
    }
}
