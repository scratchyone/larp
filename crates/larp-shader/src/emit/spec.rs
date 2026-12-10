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
    /// Dwords (slot, entry, byte) left as loads: those [`unsafe_dwords`] names.
    pub exclude: std::collections::HashSet<(u8, u32, u32)>,
    /// With a set, only these dwords (slot, entry, byte) are taken: the decisive ones
    /// ([`decisive_dwords`]), so a variant bakes in nothing its guard does not check.
    pub only: Option<std::collections::BTreeSet<(u8, u32, u32)>>,
}

impl Values {
    fn dword(&self, place: (u8, u32), byte: u32) -> Option<u32> {
        let key = (place.0, place.1 / 8, byte);
        if self.exclude.contains(&key) || self.only.as_ref().is_some_and(|o| !o.contains(&key)) {
            return None;
        }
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
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static UNSAFE: RefCell<Vec<(u32, u32)>> = const { RefCell::new(Vec::new()) };
    static DECISIVE: RefCell<Vec<(u32, u32)>> = const { RefCell::new(Vec::new()) };
    static STATS: Cell<Option<(Stats, [Ceiling; 3])>> = const { Cell::new(None) };
    static VERSION: RefCell<Option<Vec<(u32, u32, u32)>>> = const { RefCell::new(None) };
    static PATHS: Cell<Option<GuardPaths>> = const { Cell::new(None) };
}

/// What each path of a card-guarded translation ([`with_guard`]) runs, in instructions: the
/// entry test, the copy with the literals (its true side) and the plain body.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GuardPaths {
    pub test: u32,
    pub taken: u32,
    pub fallback: u32,
    /// The copy's peak alone ([`Stats::peak`]): what a variant chosen outside the program (its
    /// own pipeline) would hold.
    pub taken_peak: u32,
    /// Whether the copy is kept ([`worth_guarding`]); else the translation is the plain one.
    pub applied: bool,
}

/// Whether a guarded copy pays for its entry test and the doubled code: the test and the copy
/// together run at most nine tenths of the plain body's instructions.
pub fn worth_guarding(p: &GuardPaths) -> bool {
    u64::from(p.test + p.taken) * 10 <= u64::from(p.fallback) * 9
}

/// Runs `f` (a translation of the program `table_cbvs` came from, with root CBVs) so that it
/// keeps the plain program and adds a copy in which `guard`'s dwords are literals, run when a
/// test at entry finds the card's bytes of them equal to the literals: a variant that needs no
/// CPU view of the constants (they may be written by the card). The plain body is today's
/// translation, so the variant is exact whatever the bytes. [`last_paths`] is none when the
/// program read no guarded dword; the copy is dropped, leaving the plain translation, when it
/// is not [`worth_guarding`] (`applied` false).
pub fn with_guard<R>(guard: &[Guard], table_cbvs: &[(u8, u32)], f: impl FnOnce() -> R) -> R {
    let g: Vec<(u32, u32, u32)> = guard
        .iter()
        .filter_map(|&(s, e, b, v)| table_cbvs.iter().position(|&p| p == (s, e)).map(|k| (k as u32, b, v)))
        .collect();
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            VERSION.with(|v| *v.borrow_mut() = None);
        }
    }
    VERSION.with(|v| *v.borrow_mut() = Some(g));
    PATHS.with(|p| p.set(None));
    let _reset = Reset;
    f()
}

pub(super) fn version_guard() -> Option<Vec<(u32, u32, u32)>> {
    VERSION.with(|v| v.borrow().clone())
}

pub(super) fn note_paths(p: GuardPaths) {
    PATHS.with(|x| x.set(Some(p)));
}

/// The paths of the last [`with_guard`] translation on this thread, if it versioned the program.
pub fn last_paths() -> Option<GuardPaths> {
    PATHS.with(|x| x.take())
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

/// Runs `f` (translations) with the counts, ceilings and unsafe dwords of each module kept
/// ([`last_stats`], [`unsafe_dwords`]); off otherwise, so the game's translations pay nothing.
pub fn counting<R>(f: impl FnOnce() -> R) -> R {
    let was = COUNTING.with(|c| c.replace(true));
    let r = f();
    COUNTING.with(|c| c.set(was));
    r
}

pub(super) fn counting_on() -> bool {
    COUNTING.with(Cell::get)
}

pub(super) fn note_decisive(u: Vec<(u32, u32)>) {
    DECISIVE.with(|x| *x.borrow_mut() = u);
}

/// The table constant dwords of the last plain translation (with root CBVs) that alone make a
/// branch's or a select's condition, as (slot, entry, byte): the ones worth specialising.
pub fn decisive_dwords(table_cbvs: &[(u8, u32)]) -> std::collections::BTreeSet<(u8, u32, u32)> {
    DECISIVE.with(|x| {
        x.borrow()
            .iter()
            .filter_map(|&(reg, byte)| table_cbvs.get(reg as usize).map(|&(slot, dword)| (slot, dword / 8, byte)))
            .collect()
    })
}

pub(super) fn note_unsafe(u: Vec<(u32, u32)>) {
    UNSAFE.with(|x| *x.borrow_mut() = u);
}

/// The table constant dwords of the last plain translation (with root CBVs) that a value
/// specialisation must leave as loads, as (slot, entry, byte) from its `table_cbvs`: those an
/// operand of an operation the card does not round exactly is made of alone, which a driver
/// could fold on the CPU to other bits than the card computes.
pub fn unsafe_dwords(table_cbvs: &[(u8, u32)]) -> std::collections::HashSet<(u8, u32, u32)> {
    UNSAFE.with(|x| {
        x.borrow()
            .iter()
            .filter_map(|&(reg, byte)| table_cbvs.get(reg as usize).map(|&(slot, dword)| (slot, dword / 8, byte)))
            .collect()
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
