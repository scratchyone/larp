//! The recorded methods whose arguments point at structures that point
//! further (pipelines, barriers, presents), and the hooks around calls
//! (`gen.rs` calls these; `tools/replay/gen.py` names them).

use super::rec::{Ev, Rd, Rec};
use crate::object::This;

/// `n` items of `stride` bytes at `p` as a slice of bytes (none for null).
fn items<'a>(p: *const u8, n: usize, stride: usize) -> &'a [u8] {
    if p.is_null() || n == 0 {
        return &[];
    }
    // SAFETY: the title passes `n` items.
    unsafe { std::slice::from_raw_parts(p, n * stride) }
}

fn read<T: Copy>(p: *const u8, at: usize) -> T {
    // SAFETY: inside a structure the title passes.
    unsafe { p.add(at).cast::<T>().read_unaligned() }
}

fn write<T: Copy>(p: *mut u8, at: usize, v: T) {
    // SAFETY: inside a copy the player made.
    unsafe { p.add(at).cast::<T>().write_unaligned(v) }
}

fn obj_of(rd: &mut Rd<'_>, run: u64) -> u64 {
    super::object(run).unwrap_or_else(|| {
        super::play::missing_object(run);
        std::ptr::null()
    }) as u64
}

// --- pipelines --------------------------------------------------------------

/// A bytecode `(code, size)` at `p + at`.
fn enc_code(r: &mut Rec, p: *const u8, at: usize) {
    let code: *const u8 = read::<u64>(p, at) as *const u8;
    let size: usize = read(p, at + 8);
    r.bytes(code, if code.is_null() { 0 } else { size });
}

fn dec_code(rd: &mut Rd<'_>, p: *mut u8, at: usize) {
    let (code, n) = rd.bytes();
    write(p, at, code as u64);
    write(p, at + 8, n as u64);
}

/// `GraphicsHead`: root signature, then five bytecodes.
pub(super) fn enc_graphics(r: &mut Rec, _: u64, desc: *const u8) {
    r.bytes(desc, if desc.is_null() { 0 } else { 88 });
    if !desc.is_null() {
        for s in 0..5 {
            enc_code(r, desc, 8 + s * 16);
        }
    }
}

pub(super) fn dec_graphics(rd: &mut Rd<'_>) -> *mut u8 {
    let (p, _) = rd.bytes();
    if !p.is_null() {
        let root = obj_of(rd, read(p, 0));
        write(p, 0, root);
        for s in 0..5 {
            dec_code(rd, p, 8 + s * 16);
        }
    }
    p
}

/// `ComputeHead`: root signature, one bytecode.
pub(super) fn enc_compute(r: &mut Rec, _: u64, desc: *const u8) {
    r.bytes(desc, if desc.is_null() { 0 } else { 24 });
    if !desc.is_null() {
        enc_code(r, desc, 8);
    }
}

pub(super) fn dec_compute(rd: &mut Rd<'_>) -> *mut u8 {
    let (p, _) = rd.bytes();
    if !p.is_null() {
        let root = obj_of(rd, read(p, 0));
        write(p, 0, root);
        dec_code(rd, p, 8);
    }
    p
}

/// A command signature's description: stride, count, arguments (16 bytes
/// each), nodes.
pub(super) fn enc_signature(r: &mut Rec, _: u64, desc: *const u8) {
    r.bytes(desc, if desc.is_null() { 0 } else { 24 });
    if !desc.is_null() {
        let count: u32 = read(desc, 4);
        let args = read::<u64>(desc, 8) as *const u8;
        r.bytes(args, count as usize * 16);
    }
}

pub(super) fn dec_signature(rd: &mut Rd<'_>) -> *mut u8 {
    let (p, _) = rd.bytes();
    if !p.is_null() {
        let (args, _) = rd.bytes();
        write(p, 8, args as u64);
    }
    p
}

/// A pipeline stream: its bytes, then what its subobjects point at, in
/// stream order: shader bytecode, input layout elements and their names,
/// a cached blob.
pub(super) fn enc_stream(r: &mut Rec, _: u64, desc: *const u8) {
    if desc.is_null() {
        r.bytes(std::ptr::null(), 0);
        return;
    }
    let size: usize = read(desc, 0);
    let stream = read::<u64>(desc, 8) as *const u8;
    r.bytes(stream, if stream.is_null() { 0 } else { size });
    if stream.is_null() {
        return;
    }
    walk_stream(stream, size, |at, kind| {
        // SAFETY: inside the stream.
        let s = unsafe { stream.add(at) };
        match kind {
            12 => {
                let elems = read::<u64>(s, 8) as *const u8;
                let n: u32 = read(s, 16);
                r.bytes(elems, n as usize * 32);
                for e in 0..n as usize {
                    // SAFETY: inside the elements.
                    let name = read::<u64>(unsafe { elems.add(e * 32) }, 0) as *const u8;
                    let len = if name.is_null() {
                        0
                    } else {
                        (0..).take_while(|&i| unsafe { *name.add(i) } != 0).count() + 1
                    };
                    r.bytes(name, len);
                }
            }
            19 => {
                let blob = read::<u64>(s, 8) as *const u8;
                let n: usize = read(s, 16);
                r.bytes(blob, n);
            }
            k if crate::pipeline::subobject_stage(k) => enc_code(r, s, 8),
            _ => {}
        }
    });
}

pub(super) fn dec_stream(rd: &mut Rd<'_>) -> *mut u8 {
    let (stream, size) = rd.bytes();
    let desc = rd.room(16);
    write(desc, 0, size as u64);
    write(desc, 8, stream as u64);
    if stream.is_null() {
        return desc;
    }
    walk_stream(stream, size, |at, kind| {
        // SAFETY: inside the copy.
        let s = unsafe { stream.add(at) };
        match kind {
            0 => {
                let root = obj_of(rd, read(s, 8));
                write(s, 8, root);
            }
            12 => {
                let (elems, _) = rd.bytes();
                write(s, 8, elems as u64);
                let n: u32 = read(s, 16);
                for e in 0..n as usize {
                    let (name, _) = rd.bytes();
                    // SAFETY: inside the elements' copy.
                    write(unsafe { elems.add(e * 32) }, 0, name as u64);
                }
            }
            19 => {
                let (blob, n) = rd.bytes();
                write(s, 8, blob as u64);
                write(s, 16, n as u64);
            }
            // Stream output and view instancing point at more; the title
            // uses neither (unchecked): their pointers go null.
            7 | 22 => {
                super::play::note("stream subobject with pointers the player drops");
                write(s, 8, 0u64);
            }
            k if crate::pipeline::subobject_stage(k) => dec_code(rd, s, 8),
            _ => {}
        }
    });
    desc
}

/// Walks a stream's subobjects as `crate::pipeline::create_stream` does.
fn walk_stream(stream: *const u8, size: usize, each: impl FnMut(usize, u32)) {
    crate::pipeline::walk_subobjects(stream, size, each);
}

// --- barriers ---------------------------------------------------------------

/// Legacy barriers, 32 bytes each: resource at +8; an aliasing barrier
/// (kind 1) its second at +16.
pub(super) fn enc_barriers(r: &mut Rec, count: u64, barriers: *const u8) {
    r.bytes(
        barriers,
        if barriers.is_null() {
            0
        } else {
            count as usize * 32
        },
    );
}

pub(super) fn dec_barriers(rd: &mut Rd<'_>) -> *mut u8 {
    let (p, n) = rd.bytes();
    for i in 0..n / 32 {
        // SAFETY: inside the copy.
        let b = unsafe { p.add(i * 32) };
        let kind: u32 = read(b, 0);
        let first = obj_of(rd, read(b, 8));
        write(b, 8, first);
        if kind == 1 {
            let second = obj_of(rd, read(b, 16));
            write(b, 16, second);
        }
    }
    p
}

/// A barrier group's records: (stride, offset of the resource).
fn group_kind(kind: u32) -> Option<(usize, Option<usize>)> {
    match kind {
        0 => Some((16, None)),
        1 => Some((64, Some(24))),
        2 => Some((40, Some(16))),
        _ => None,
    }
}

/// Enhanced barrier groups (16 bytes: kind, count, records), each group's
/// records after.
pub(super) fn enc_groups(r: &mut Rec, count: u64, groups: *const u8) {
    r.bytes(
        groups,
        if groups.is_null() {
            0
        } else {
            count as usize * 16
        },
    );
    for g in items(groups, count as usize, 16).chunks(16) {
        let kind = u32::from_le_bytes(g[0..4].try_into().unwrap_or_default());
        let n = u32::from_le_bytes(g[4..8].try_into().unwrap_or_default()) as usize;
        let records = u64::from_le_bytes(g[8..16].try_into().unwrap_or_default()) as *const u8;
        match group_kind(kind) {
            Some((stride, _)) => r.bytes(records, n * stride),
            None => r.bytes(std::ptr::null(), 0),
        };
    }
}

pub(super) fn dec_groups(rd: &mut Rd<'_>) -> *mut u8 {
    let (p, n) = rd.bytes();
    for i in 0..n / 16 {
        // SAFETY: inside the copy.
        let g = unsafe { p.add(i * 16) };
        let kind: u32 = read(g, 0);
        let (records, len) = rd.bytes();
        write(g, 8, records as u64);
        if let Some((stride, Some(at))) = group_kind(kind) {
            for k in 0..len / stride {
                // SAFETY: inside the records' copy.
                let rec = unsafe { records.add(k * stride) };
                let o = obj_of(rd, read(rec, at));
                write(rec, at, o);
            }
        }
    }
    p
}

// --- presents ---------------------------------------------------------------

/// Planes (72 bytes: token, count, resources, source rect, placement,
/// colour space, rest).
pub(super) fn enc_planes(r: &mut Rec, planes: u64, p: *const u8) {
    r.bytes(p, if p.is_null() { 0 } else { planes as usize * 72 });
    for pl in items(p, planes as usize, 72).chunks(72) {
        let pl = pl.as_ptr();
        let count: u32 = read(pl, 8);
        r.bytes(read::<u64>(pl, 16) as *const u8, count as usize * 8);
        r.bytes(read::<u64>(pl, 24) as *const u8, 16);
        r.bytes(read::<u64>(pl, 32) as *const u8, 16);
    }
}

pub(super) fn dec_planes(rd: &mut Rd<'_>) -> *mut u8 {
    let (p, n) = rd.bytes();
    for i in 0..n / 72 {
        // SAFETY: inside the copy.
        let pl = unsafe { p.add(i * 72) };
        let resources = rd.bytes_objs(8, &[0]);
        write(pl, 16, resources as u64);
        let (source, _) = rd.bytes();
        write(pl, 24, source as u64);
        let (placement, _) = rd.bytes();
        write(pl, 32, placement as u64);
    }
    p
}

/// Out values the player has no use for: room for one.
pub(super) fn enc_room8(_: &mut Rec, _: u64, _: *mut u8) {}

pub(super) fn dec_room8(rd: &mut Rd<'_>) -> *mut u8 {
    rd.room(8)
}

// --- hooks ------------------------------------------------------------------

/// Before a submission: what the title wrote since the last, and the lists'
/// upload blocks.
pub(super) fn pre_execute(_: This, count: u32, lists: *const u8) {
    super::gate::submission_begins();
    super::mem::before_submission(items(lists, count as usize, 8));
}

pub(super) fn pre_execute_x(q: This, count: u32, lists: *const u8, _: u64, _: u32) {
    pre_execute(q, count, lists);
}

/// The submission has returned: a read of the card's state may go on
/// ([`super::gate`]).
pub(super) fn post_execute(_: &mut Rec, _: (), _: This, _: u32, _: *const u8) {
    super::gate::submission_ends();
}

pub(super) fn post_execute_x(_: &mut Rec, _: (), _: This, _: u32, _: *const u8, _: u64, _: u32) {
    super::gate::submission_ends();
}

pub(super) fn play_post_execute(_: &mut Rd<'_>, _: (), _: This, _: u32, _: *const u8) {
    super::probe::after_submission();
}

pub(super) fn play_post_execute_x(
    _: &mut Rd<'_>,
    _: (),
    _: This,
    _: u32,
    _: *const u8,
    _: u64,
    _: u32,
) {
    super::probe::after_submission();
}

/// Before the CPU signals a fence the card may wait on.
pub(super) fn pre_fence_signal(_: This, _: u64) {
    super::mem::before_submission(&[]);
}

pub(super) fn pre_present(_: This, _: u32, _: *const u8, _: *const u8) {
    super::mem::before_submission(&[]);
}

/// After a present: the frame's end.
pub(super) fn post_present(_: &mut Rec, _: i32, _: This, _: u32, _: *const u8, _: *const u8) {
    super::frame_presented();
}

pub(super) fn play_post_present(
    _: &mut Rd<'_>,
    _: i32,
    _: This,
    _: u32,
    _: *const u8,
    _: *const u8,
) {
    super::play::frame_presented();
}

/// An upload block a list handed out: its content goes with the list's
/// submission.
pub(super) fn post_upload(_: &mut Rec, ret: *mut u8, list: This, size: u32, _: u32) {
    super::mem::upload_block(list, ret as usize, size as usize);
}

pub(super) fn play_post_upload(_: &mut Rd<'_>, _: *mut u8, _: This, _: u32, _: u32) {}

/// The record of an event of this many bytes.
pub(super) fn event(ev: Ev) -> Rec {
    Rec::event(ev)
}

/// A list's reset: its upload blocks are gone.
pub(super) fn pre_list_reset(list: This, _: This, _: This) {
    super::mem::list_reset(list);
}

pub(super) fn pre_list_reset_x(list: This, _: This, _: This, _: u32) {
    super::mem::list_reset(list);
}

/// A resource at an address of the title's: the reservation it lies in is
/// memory the card reads.
pub(super) fn pre_at_address(
    _: This,
    address: u64,
    _: *const u8,
    _: u32,
    _: *const u8,
    _: *const u8,
    _: *mut u8,
) {
    if let Some((base, len)) = crate::regions::extent_of(address as usize) {
        super::mem::track(base, len, None);
    }
}

/// A descriptor heap in the title's own memory (newer titles pass an
/// address and size after the description).
pub(super) fn pre_descriptor_heap(_: This, desc: *const u8, _: *const u8, _: *mut u8) {
    if desc.is_null() {
        return;
    }
    // As `crate::descriptor::create_heap` takes it: a placement only when
    // its size is the heap's.
    let (kind, count): (u32, u32) = (read(desc, 0), read(desc, 4));
    let (address, size): (u64, u64) = (read(desc, 16), read(desc, 24));
    let wanted = crate::descriptor::heap_bytes(kind, count);
    if address != 0 && Some(size) == wanted && crate::regions::extent_of(address as usize).is_some()
    {
        super::mem::track(address as usize, size as usize, None);
    }
}

/// A fence made: kept for its value at the window's start, and (playing)
/// for the addresses of its value the title names.
pub(super) fn post_fence(
    _: &mut Rec,
    ret: i32,
    _: This,
    _: u64,
    _: u32,
    _: *const u8,
    out: *mut u8,
) {
    if ret == 0 && !out.is_null() {
        super::fences_made(read::<u64>(out, 0));
    }
}

pub(super) fn play_post_fence(
    _: &mut Rd<'_>,
    ret: i32,
    _: This,
    _: u64,
    _: u32,
    _: *const u8,
    out: *mut u8,
) {
    if ret == 0 && !out.is_null() {
        super::play::fence_made(read::<u64>(out, 0));
    }
}

pub(super) fn post_fence_release(_: &mut Rec, left: u32, this: This) {
    if left == 0 {
        super::fences_gone(this as u64);
    }
}

pub(super) fn play_post_fence_release(_: &mut Rd<'_>, _: u32, _: This) {}

pub(super) fn post_descriptor_heap(
    _: &mut Rec,
    _: i32,
    _: This,
    _: *const u8,
    _: *const u8,
    _: *mut u8,
) {
}

/// A render target or depth view heap the player made: its records hold
/// object addresses (`crate::descriptor::RtvRecord`), the player's own, so
/// the run's bytes are never written over them.
pub(super) fn play_post_descriptor_heap(
    _: &mut Rd<'_>,
    ret: i32,
    _: This,
    desc: *const u8,
    _: *const u8,
    out: *mut u8,
) {
    if ret != 0 || desc.is_null() || out.is_null() {
        return;
    }
    let (kind, count): (u32, u32) = (read(desc, 0), read(desc, 4));
    let heap = read::<u64>(out, 0) as This;
    let Some(len) = crate::descriptor::heap_bytes(kind, count) else {
        return;
    };
    // The heap's first CPU handle (slot 9).
    let start: extern "system" fn(This) -> u64 =
        // SAFETY: a descriptor heap's slot 9 is its CPU start, of this signature.
        unsafe { std::mem::transmute(super::play::method(heap, 9)) };
    let start = start(heap);
    match kind {
        2 | 3 => super::play::ours_alone(start, len),
        // Views (32-byte records) and samplers (16).
        0 => super::play::record_heap(start, len, 32),
        1 => super::play::record_heap(start, len, 16),
        _ => {}
    }
}

/// After a view is made at descriptor slot `handle`: the record's first
/// three words (tag, entry, generation) as the run wrote them.
pub(super) fn post_slot(r: &mut Rec, handle: u64) {
    r.v(slot_words(handle));
}

/// The player's record at the same slot against the run's: the run's entry
/// names the player's from now on in any bytes of the run's descriptor
/// memory (`play::Records`).
pub(super) fn play_post_slot(rd: &mut Rd<'_>, handle: u64) {
    let run: [u32; 3] = rd.v();
    super::play::record_made(run, slot_words(handle));
}

fn slot_words(handle: u64) -> [u32; 3] {
    if handle == 0 {
        return [0; 3];
    }
    // SAFETY: a descriptor slot the call just wrote (at least 12 bytes).
    unsafe { (handle as *const [u32; 3]).read_unaligned() }
}
