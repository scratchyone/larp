//! Our own text in the title's UI: one detour on the title's text lookup
//! (`CTextDatabase::Lookup(ctx, hash, flag) -> *const c_char`), shared by
//! every module that shows rows or labels of ours in the title's own menus.
//!
//! Each module reserves a range of text hashes and registers a resolver for
//! it; a hash outside every registered range (every hash of the title's own)
//! goes to the title's lookup untouched, after a compare per range.
//!
//! Reserved ranges (keep them disjoint):
//! - `0xAB10_0000..0xAB10_0100`: settings rows (`display_menu`).
//! - `0xAB20_0000..0xAB20_0100`: photo mode rows.

use std::ffi::{c_char, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use larp_game::hooks::Function;

/// Answers a hash of the resolver's range: `None` hands it to the title.
pub type Resolver = fn(u32) -> Option<*const c_char>;

type TextLookupFn = unsafe extern "C" fn(*mut c_void, u32, u8) -> *const c_char;

const SLOTS: usize = 8;

struct Slot {
    start: AtomicU32,
    end: AtomicU32,
    resolver: AtomicUsize,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Slot = Slot { start: AtomicU32::new(0), end: AtomicU32::new(0), resolver: AtomicUsize::new(0) };
static SLOT_TABLE: [Slot; SLOTS] = [EMPTY; SLOTS];
static REGISTER: Mutex<()> = Mutex::new(());
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// Places the detour once; later calls do nothing and succeed.
///
/// # Safety
/// `lookup` is the text lookup of the image mapped at `base`, and no title
/// thread runs yet.
pub unsafe fn install(base: usize, lookup: &Function) -> Result<(), larp_loader::DetourError> {
    let _held = REGISTER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if ORIGINAL.load(Ordering::Acquire) != 0 {
        return Ok(());
    }
    // SAFETY: per the caller; the detour compares the entry bytes first.
    unsafe {
        larp_loader::detour(
            base + lookup.rva,
            lookup.entry,
            lookup.rip_relative,
            hook as *const () as usize,
            &ORIGINAL,
        )?;
    }
    Ok(())
}

/// Registers `resolver` for `start..end`. `false` when the range overlaps
/// one already registered, is empty, or every slot is taken.
pub fn register(start: u32, end: u32, resolver: Resolver) -> bool {
    let _held = REGISTER.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if start >= end {
        return false;
    }
    let overlaps = SLOT_TABLE.iter().any(|s| {
        s.resolver.load(Ordering::Acquire) != 0
            && start < s.end.load(Ordering::Relaxed)
            && s.start.load(Ordering::Relaxed) < end
    });
    if overlaps {
        return false;
    }
    let Some(free) = SLOT_TABLE.iter().find(|s| s.resolver.load(Ordering::Acquire) == 0) else {
        return false;
    };
    free.start.store(start, Ordering::Relaxed);
    free.end.store(end, Ordering::Relaxed);
    free.resolver.store(resolver as usize, Ordering::Release);
    true
}

/// The resolver whose range holds `hash`.
fn resolver_for(hash: u32) -> Option<Resolver> {
    SLOT_TABLE.iter().find_map(|s| {
        let f = s.resolver.load(Ordering::Acquire);
        (f != 0 && (s.start.load(Ordering::Relaxed)..s.end.load(Ordering::Relaxed)).contains(&hash))
            // SAFETY: only `register` stores here, and only a `Resolver`.
            .then(|| unsafe { std::mem::transmute::<usize, Resolver>(f) })
    })
}

unsafe extern "C" fn hook(ctx: *mut c_void, hash: u32, flag: u8) -> *const c_char {
    if let Some(text) = resolver_for(hash).and_then(|resolve| resolve(hash)) {
        return text;
    }
    let original = ORIGINAL.load(Ordering::Acquire);
    if original == 0 {
        return std::ptr::null();
    }
    // SAFETY: the trampoline `larp_loader::detour` made for this signature.
    let f: TextLookupFn = unsafe { std::mem::transmute(original) };
    // SAFETY: the title's own arguments.
    unsafe { f(ctx, hash, flag) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none(_: u32) -> Option<*const c_char> {
        None
    }

    #[test]
    fn overlapping_and_empty_ranges_are_refused() {
        assert!(register(0xAB30_0000, 0xAB30_0010, none));
        assert!(!register(0xAB30_0008, 0xAB30_0020, none));
        assert!(!register(0xAB30_0020, 0xAB30_0020, none));
        assert!(register(0xAB30_0010, 0xAB30_0020, none));
        assert!(resolver_for(0xAB30_0015).is_some());
        assert!(resolver_for(0xAB30_0020).is_none());
    }
}
