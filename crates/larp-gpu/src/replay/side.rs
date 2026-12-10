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
        r.bytes(at as *const u8, len);
        r.v(result);
        r.finish();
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
    }
}

fn rec(side: Side) -> Option<Rec> {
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
            .v(range.content.map_or([u32::MAX; 3], |c| [1, c.path, c.index]))
            .v(got);
        r.finish();
    }
}

pub(crate) fn hand_out_loaded(l: &crate::mips::Loaded, got: u64) {
    if let Some(mut r) = rec(Side::MipsHandOutLoaded) {
        r.v(l.texture as u64).v(l.desc).v(l.memory as u64).v(l.size).v(l.row_prefix_len as u64);
        r.bytes(l.memory as *const u8, l.size as usize);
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
        r.bytes(at, len);
        r.v(at as u64);
        r.finish();
    }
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
                kind: if in_place != 0 { crate::mips::Kind::InPlace } else { crate::mips::Kind::Whole },
                texinfo: texinfo as usize,
                class: rd.v(),
                desc: rd.v(),
                first: rd.v(),
                size: rd.v(),
                cpu_read: rd.v::<u8>() != 0,
                shifted: rd.v::<u8>() != 0,
                content: {
                    content = rd.v();
                    (content[0] == 1).then_some(crate::mips::Content { path: content[1], index: content[2] })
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
            let (object, vtable, system, len, bind): (u64, u64, u64, u64, u64) = (rd.v(), rd.v(), rd.v(), rd.v(), rd.v());
            put_bytes(system, rd);
            let was: u64 = rd.v();
            let got = crate::pieces::make(object as usize, vtable as usize, system as usize, len as usize, bind as u16).unwrap_or(0);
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
        s if s == Side::PiecesReleased as u16 => {
            let (system, len): (u64, u64) = (rd.v(), rd.v());
            crate::pieces::released(system as usize, len as usize);
        }
        _ => return Err(format!("unknown side call {side}")),
    }
    Ok(())
}
