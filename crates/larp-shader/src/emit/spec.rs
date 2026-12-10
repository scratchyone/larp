//! Value specialisation: a translation in which the constants a program reads from a table's
//! constant view at offsets its code fixes are the values one execution saw, so the clean-up
//! folds what they decide and drops the paths they rule out. The values the translation took
//! are its guard: the variant is right for an execution exactly when the view's bytes at those
//! places are the same ([`guard`]).
//!
//! Also the counts of a finished module ([`Stats`]) and, with no values, the part of it that
//! the table constants alone decide ([`Ceiling`]): an upper bound on what any specialisation
//! of the program could fold.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};

/// The bytes of each table constant view one execution read, by (user-data slot, table entry):
/// the entry is the view's 32-byte descriptor record in the table, the host's `table + 32 * k`
/// (`larp-gpu` `draw.rs` `table_cbv`, `passrec::Named`), the lowering's place dword / 8.
#[derive(Debug, Clone, Default)]
pub struct Values {
    pub views: HashMap<(u8, u32), Vec<u8>>,
    /// The byte every place not in `views` holds (a mechanism check, not real values).
    pub fill: Option<u8>,
}

impl Values {
    fn dword(&self, place: (u8, u32), byte: u32) -> Option<u32> {
        let Some(b) = self.views.get(&(place.0, place.1 / 8)) else {
            return self.fill.map(|f| u32::from_le_bytes([f; 4]));
        };
        let at = byte as usize;
        let w = b.get(at..at + 4)?;
        Some(u32::from_le_bytes(w.try_into().ok()?))
    }
}

/// One guarded dword: place, byte offset in the view, value.
pub type Guard = (u8, u32, u32, u32);

/// Counts of a finished module's reached code.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub blocks: u32,
    pub insts: u32,
    /// `dx.op` calls that read memory: buffer, constant buffer and texture loads, samples.
    pub reads: u32,
    pub samples: u32,
    pub branches: u32,
    /// The most 32-bit values live at once (`Module::live_peak`): the register pressure the
    /// driver starts from.
    pub peak: u32,
}

/// What a program's table constants alone decide, with no values ([`Ceiling`] of
/// `Module::ceiling`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Ceiling {
    /// Constant-buffer reads of table constant views.
    pub seeds: u32,
    /// Instructions whose every operand is a constant or such a value: constants once the
    /// values are known. Integer and float apart (an exact fold of float arithmetic needs the
    /// host's rounding and denormal modes).
    pub int_ops: u32,
    pub float_ops: u32,
    /// Two-way branches on such a value.
    pub branches: u32,
    /// Instructions in blocks only one side of such a branch reaches: the larger side and the
    /// smaller side of each outermost one, summed (one side of each goes for any values).
    pub dead_max: u32,
    pub dead_min: u32,
}

thread_local! {
    static VALUES: RefCell<Option<Values>> = const { RefCell::new(None) };
    static GUARD: RefCell<BTreeMap<(u8, u32, u32), u32>> = const { RefCell::new(BTreeMap::new()) };
    static REFUSED: Cell<bool> = const { Cell::new(false) };
    static STATS: Cell<Option<(Stats, [Ceiling; 3])>> = const { Cell::new(None) };
}

/// Runs `f` (a translation) with `values` for the table constants it reads at fixed offsets,
/// and gives the guard it took: every dword the translation replaced with its value.
///
/// A program whose results other pipelines must match bit for bit (one that writes a position
/// or depth: a depth prepass and the main pass must agree, else geometry clips and z-fights)
/// is refused, and so is a pixel program that discards (an alpha-tested depth prepass and the
/// main pass must kill the same pixels): the caller keeps the plain translation for it ([`refused`]), so a variant can
/// never change bits another, unchanged pipeline shares.
pub fn with_values<R>(values: Values, f: impl FnOnce() -> R) -> (R, Vec<Guard>) {
    REFUSED.with(|r| r.set(false));
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            VALUES.with(|v| *v.borrow_mut() = None);
        }
    }
    VALUES.with(|v| *v.borrow_mut() = Some(values));
    GUARD.with(|g| g.borrow_mut().clear());
    let _reset = Reset;
    let r = f();
    let guard = GUARD.with(|g| std::mem::take(&mut *g.borrow_mut()));
    (r, guard.into_iter().map(|((s, e, b), v)| (s, e, b, v)).collect())
}

/// The value of the dword at `byte` of the view at `place`, if this thread translates with
/// values and has it; the guard then holds it.
pub(super) fn value(place: (u8, u32), byte: u32) -> Option<u32> {
    let v = VALUES.with(|v| v.borrow().as_ref().and_then(|v| v.dword(place, byte)))?;
    GUARD.with(|g| g.borrow_mut().insert((place.0, place.1, byte), v));
    Some(v)
}

/// Whether the last [`with_values`] translation on this thread was of a program whose shared
/// results must stay bit-identical across pipelines, and so must not be used.
pub fn refused() -> bool {
    REFUSED.with(Cell::get)
}

pub(super) fn note_refused() {
    REFUSED.with(|r| r.set(true));
}

/// Whether this thread translates with values.
pub(super) fn on() -> bool {
    VALUES.with(|v| v.borrow().is_some())
}

/// Whether an execution whose views hold `views` may run the variant `guard` was taken for.
pub fn guard(guard: &[Guard], views: &HashMap<(u8, u32), Vec<u8>>) -> bool {
    guard.iter().all(|&(s, e, b, v)| {
        views.get(&(s, e / 8)).and_then(|x| x.get(b as usize..b as usize + 4)).map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            == Some(v)
    })
}

pub(super) fn note_stats(s: Stats, c: [Ceiling; 3]) {
    STATS.with(|x| x.set(Some((s, c))));
}

/// The counts of the last module this thread finished.
/// Ceilings: table constants; and view shapes and slot tables; and user data.
pub fn last_stats() -> Option<(Stats, [Ceiling; 3])> {
    STATS.with(|x| x.take())
}

#[cfg(test)]
thread_local! {
    static OBSERVED: RefCell<Option<super::bitcode::Module>> = const { RefCell::new(None) };
}

/// The module this thread finished last (tests: the differential of a variant against the
/// program it was made from).
#[cfg(test)]
pub(super) fn observe(m: &super::bitcode::Module) {
    OBSERVED.with(|o| *o.borrow_mut() = Some(m.clone()));
}

#[cfg(test)]
pub(super) fn observed() -> Option<super::bitcode::Module> {
    OBSERVED.with(|o| o.borrow_mut().take())
}
