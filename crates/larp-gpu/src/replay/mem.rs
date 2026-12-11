//! Title memory the card can read, as the capture sees it: blocks this
//! layer gives out (heaps, committed resources, descriptor heaps, list
//! upload blocks) and title reservations resources are placed in. Before
//! each submission (and each CPU fence signal and present) every page the
//! title wrote since the last goes into the stream ([`Ev::Memory`]), so a
//! player writes the same bytes at the same point.
//!
//! Write-watched memory is asked through `crate::watch` (its journal is
//! shared with the layer's own askings, so nothing the layer relies on is
//! lost). Other memory is compared with a copy kept here, 64 KiB at a time.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use super::rec::{Ev, Rec};
use crate::object::This;

/// The unit compared and sent.
const PAGE: usize = 64 << 10;
/// The most bytes one memory record carries.
const MOST: usize = 16 << 20;

struct Range {
    len: usize,
    /// The watch's asking the range was last asked at (0: never).
    asked: u64,
    /// For memory that is not write-watched: what the card was last sent.
    shadow: Option<Vec<u8>>,
    /// Write-watched (asked) or not (compared); unknown until first asked.
    watched: Option<bool>,
}

#[derive(Default)]
struct State {
    ranges: BTreeMap<usize, Range>,
    /// Each list's upload blocks since its reset.
    uploads: HashMap<usize, Vec<(usize, usize)>>,
    /// Every range the capture has seen, for the player's reservation
    /// (`ranges.tsv`): start → (length, watched).
    seen: BTreeMap<usize, (usize, bool)>,
    /// What each write-watched page held when last sent (a hash): a page
    /// written again with the same bytes is not sent again.
    sent: HashMap<usize, [u8; 16]>,
    /// Pages found written but unchanged, and bytes not sent for them.
    unchanged: (u64, u64),
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// A block this layer gave out (`why`: 0 heap/committed memory, 1 a list's
/// upload block): the player places the same call's block at the same
/// address. Tracked from here on.
pub(crate) fn block_given(at: usize, len: usize, why: u8) {
    if !super::capturing() || len == 0 {
        return;
    }
    let mut r = Rec::event(Ev::Block);
    r.v(at as u64).v(len as u64).v(why);
    r.finish();
    if why == 1 {
        let mut s = state();
        s.get_or_insert_default().seen.insert(at, (len, false));
        return;
    }
    track(at, len, Some(false));
}

/// A block given out by [`block_given`] is freed.
pub(crate) fn block_freed(at: usize) {
    if !super::capturing() {
        return;
    }
    if let Some(s) = state().as_mut() {
        s.ranges.remove(&at);
    }
}

/// Title memory (a reservation, or a placement in one) the card can read
/// from now on.
pub(crate) fn track(at: usize, len: usize, watched: Option<bool>) {
    let mut s = state();
    let s = s.get_or_insert_default();
    if s.ranges
        .range(..=at)
        .next_back()
        .is_some_and(|(&a, r)| a + r.len >= at + len)
    {
        return;
    }
    s.seen.insert(at, (len, watched != Some(false)));
    s.ranges.insert(
        at,
        Range {
            len,
            asked: 0,
            shadow: None,
            watched,
        },
    );
}

/// A title reservation, for the player's `ranges.tsv`.
pub(crate) fn reserved_seen(at: usize, len: usize, watched: bool) {
    state()
        .get_or_insert_default()
        .seen
        .insert(at, (len, watched));
}

/// An address a list names for the card to wait on, write or copy (title
/// semaphores and flags live outside any resource): the reservation it
/// lies in is tracked from now on.
pub(crate) fn address_used(address: u64) {
    if address == 0 {
        return;
    }
    {
        let s = state();
        if let Some(s) = s.as_ref()
            && s.ranges
                .range(..=address as usize)
                .next_back()
                .is_some_and(|(&a, r)| a + r.len > address as usize)
        {
            return;
        }
    }
    if let Some((base, len)) = crate::regions::extent_of(address as usize) {
        track(base, len, None);
    }
}

/// A list's upload block: sent whole with each submission of the list.
pub(crate) fn upload_block(list: This, at: usize, len: usize) {
    if !super::capturing() {
        return;
    }
    block_given(at, len, 1);
    let mut s = state();
    s.get_or_insert_default()
        .uploads
        .entry(list as usize)
        .or_default()
        .push((at, len));
}

/// A list was reset: its upload blocks are gone.
pub(crate) fn list_reset(list: This) {
    if let Some(s) = state().as_mut() {
        s.uploads.remove(&(list as usize));
    }
}

fn send(at: usize, bytes: &[u8]) {
    for (k, chunk) in bytes.chunks(MOST).enumerate() {
        let mut r = Rec::event(Ev::Memory);
        r.v((at + k * MOST) as u64).v(chunk.len() as u32).raw(chunk);
        r.finish();
    }
}

/// Before a submission of `lists` (8-byte object pointers): every page the
/// title wrote since the last, then the lists' upload blocks.
pub(crate) fn before_submission(lists: &[u8]) {
    if !super::capturing()
        || (LEAN.load(std::sync::atomic::Ordering::Relaxed)
            && !OPEN.load(std::sync::atomic::Ordering::Relaxed))
    {
        return;
    }
    let mut guard = state();
    let s = guard.get_or_insert_default();
    for (&at, r) in s.ranges.iter_mut() {
        if r.watched != Some(false) {
            match crate::watch::writes(at, at + r.len) {
                Some((asking, pages)) => {
                    r.watched = Some(true);
                    let since = r.asked;
                    r.asked = asking;
                    let mut run: Option<(usize, usize)> = None;
                    for (page, stamp) in pages {
                        if stamp <= since {
                            continue;
                        }
                        let from = (page * PAGE).max(at);
                        let to = ((page + 1) * PAGE).min(at + r.len);
                        // SAFETY: a written page of a tracked range.
                        let hash: [u8; 16] = blake3::hash(unsafe {
                            std::slice::from_raw_parts(from as *const u8, to - from)
                        })
                        .as_bytes()[..16]
                            .try_into()
                            .unwrap_or_default();
                        if s.sent.insert(from, hash) == Some(hash) {
                            s.unchanged.0 += 1;
                            s.unchanged.1 += (to - from) as u64;
                            continue;
                        }
                        run = match run {
                            Some((a, b)) if b == from => Some((a, to)),
                            Some((a, b)) => {
                                // SAFETY: inside a tracked range.
                                send(a, unsafe {
                                    std::slice::from_raw_parts(a as *const u8, b - a)
                                });
                                Some((from, to))
                            }
                            None => Some((from, to)),
                        };
                    }
                    if let Some((a, b)) = run {
                        // SAFETY: inside a tracked range.
                        send(a, unsafe {
                            std::slice::from_raw_parts(a as *const u8, b - a)
                        });
                    }
                    continue;
                }
                None => r.watched = Some(false),
            }
        }
        let shadow = r.shadow.get_or_insert_with(|| vec![0; r.len]);
        for (from, to) in committed(at, r.len) {
            compare(at, from - at, to - at, shadow);
        }
    }
    for l in lists.chunks(8) {
        let list = u64::from_le_bytes(l.try_into().unwrap_or_default()) as usize;
        if let Some(blocks) = s.uploads.get(&list) {
            for &(at, len) in blocks {
                // SAFETY: the list's live upload block.
                send(at, unsafe {
                    std::slice::from_raw_parts(at as *const u8, len)
                });
            }
        }
    }
}

/// The committed, readable runs of `[at, at + len)`.
fn committed(at: usize, len: usize) -> Vec<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    let mut out: Vec<(usize, usize)> = Vec::new();
    let end = at + len;
    let mut p = at;
    while p < end {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe {
            VirtualQuery(
                p as *const _,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        } == 0
        {
            break;
        }
        let region_end = (info.BaseAddress as usize + info.RegionSize).min(end);
        if info.State == MEM_COMMIT
            && info.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0
            && info.Protect != 0
        {
            match out.last_mut() {
                Some(last) if last.1 == p => last.1 = region_end,
                _ => out.push((p, region_end)),
            }
        }
        if region_end <= p {
            break;
        }
        p = region_end;
    }
    out
}

/// Sends the pages of `[at + from, at + to)` that differ from `shadow`.
fn compare(at: usize, from: usize, to: usize, shadow: &mut [u8]) {
    // SAFETY: committed, readable memory of a tracked range.
    let now = unsafe { std::slice::from_raw_parts((at + from) as *const u8, to - from) };
    let shadow = &mut shadow[from..to];
    let len = to - from;
    {
        let r_len = len;
        let at = at + from;
        let mut off = 0;
        while off < r_len {
            let end = (off + PAGE).min(r_len);
            if now[off..end] != shadow[off..end] {
                let mut stop = end;
                while stop < r_len
                    && now[stop..(stop + PAGE).min(r_len)] != shadow[stop..(stop + PAGE).min(r_len)]
                {
                    stop = (stop + PAGE).min(r_len);
                }
                shadow[off..stop].copy_from_slice(&now[off..stop]);
                send(at + off, &shadow[off..stop]);
                off = stop;
            } else {
                off = end;
            }
        }
    }
}

/// The ranges a player reserves before anything else: `start\tlength\tw`
/// (hex; `w` for write-watched title memory, `-` otherwise).
pub(crate) fn ranges_tsv() -> String {
    let s = state();
    let mut out = String::new();
    if let Some(s) = s.as_ref() {
        for (&at, &(len, watched)) in &s.seen {
            out.push_str(&format!(
                "{at:x}\t{len:x}\t{}\n",
                if watched { "w" } else { "-" }
            ));
        }
    }
    out
}

/// Written pages found unchanged and not sent: (pages, bytes).
pub(crate) fn unchanged() -> (u64, u64) {
    state().as_ref().map_or((0, 0), |s| s.unchanged)
}

/// `LARP_REPLAY_LEAN=1`: before the window, no title memory is recorded;
/// at the window every tracked range is sent whole ([`window_opens`]). A
/// trimmed play needs nothing before it (the card's state is seeded), so
/// the capture's prefix is the calls alone.
pub(crate) static LEAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A lean capture whose window has not opened: no title memory is kept.
pub(crate) fn lean_closed() -> bool {
    LEAN.load(std::sync::atomic::Ordering::Relaxed)
        && !OPEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// The window opens: in a lean capture every committed page of every
/// tracked range is sent now (and the watch asked, so later sends are what
/// was written after); else what was written since the last submission.
pub(crate) fn window_opens() {
    let lean = LEAN.load(std::sync::atomic::Ordering::Relaxed);
    OPEN.store(true, std::sync::atomic::Ordering::Relaxed);
    if !lean {
        before_submission(&[]);
        return;
    }
    let mut guard = state();
    let s = guard.get_or_insert_default();
    // Every page goes whole now: what was last sent is forgotten (a page
    // that changed between windows and changes back must be sent again).
    s.sent.clear();
    for (&at, r) in s.ranges.iter_mut() {
        if r.watched != Some(false) {
            match crate::watch::writes(at, at + r.len) {
                Some((asking, _)) => {
                    r.watched = Some(true);
                    r.asked = asking;
                }
                None => r.watched = Some(false),
            }
        }
        for (from, to) in committed(at, r.len) {
            // SAFETY: committed, readable memory of a tracked range.
            let now = unsafe { std::slice::from_raw_parts(from as *const u8, to - from) };
            if r.watched == Some(false) {
                let shadow = r.shadow.get_or_insert_with(|| vec![0; r.len]);
                shadow[from - at..to - at].copy_from_slice(now);
            }
            send(from, now);
        }
    }
}

/// A window ends: a lean capture records no title memory until the next.
pub(crate) fn window_closes() {
    OPEN.store(false, std::sync::atomic::Ordering::Relaxed);
}
