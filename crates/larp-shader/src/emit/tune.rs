//! Per-translation knobs for an autotuner (`larp-tune`): settings that pick among
//! exact alternative translations of one program, set for one translation on one
//! thread instead of for the whole process (`LARP_SHADER_OPT`, `LARP_HOST_FLOAT`).
//!
//! With no knobs set (the default) every reader answers as before, so a
//! translation outside [`with_knobs`] is byte-identical to one without this module.

use std::cell::Cell;

/// The knobs of one translation. `None` leaves a setting at the process's value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Knobs {
    /// The clean-up passes ([`super::shader_opt`]'s bits), in place of `LARP_SHADER_OPT`.
    pub opt: Option<u32>,
    /// The host float fast paths ([`super::host_float_bits`]), in place of `LARP_HOST_FLOAT`.
    pub host_float: Option<u32>,
}

thread_local! {
    static KNOBS: Cell<Knobs> = const { Cell::new(Knobs { opt: None, host_float: None }) };
}

/// Runs `f` with `knobs` set for translations on this thread.
pub fn with_knobs<R>(knobs: Knobs, f: impl FnOnce() -> R) -> R {
    struct Restore(Knobs);
    impl Drop for Restore {
        fn drop(&mut self) {
            KNOBS.set(self.0);
        }
    }
    let _restore = Restore(KNOBS.replace(knobs));
    f()
}

/// The knobs set on this thread.
pub(crate) fn current() -> Knobs {
    KNOBS.get()
}

thread_local! {
    /// [`with_features`]: each module written on this thread, as (length, FNV-1a of its
    /// bitcode, its features).
    static FEATURES: std::cell::RefCell<Option<Vec<(usize, String, Vec<(String, u32)>)>>> =
        const { std::cell::RefCell::new(None) };
}

pub(crate) fn recording() -> bool {
    FEATURES.with_borrow(Option::is_some)
}

pub(crate) fn record(bitcode: &[u8], module: &super::bitcode::Module) {
    FEATURES.with_borrow_mut(|f| {
        if let Some(f) = f {
            f.push((bitcode.len(), fnv16(bitcode), module.tune_features()));
        }
    });
    #[cfg(feature = "tune")]
    KEPT.with_borrow_mut(|k| {
        if let Some(k) = k {
            k.push((bitcode.len(), fnv16(bitcode), module.clone()));
        }
    });
}

#[cfg(feature = "tune")]
thread_local! {
    /// [`with_module`]: each module written on this thread, as (length, FNV-1a of its
    /// bitcode, a copy of it).
    static KEPT: std::cell::RefCell<Option<Vec<(usize, String, super::bitcode::Module)>>> =
        const { std::cell::RefCell::new(None) };
}

/// A copy of the module a translation's container holds, for [`check`].
#[cfg(feature = "tune")]
#[derive(Clone)]
pub struct Kept(super::bitcode::Module);

/// The offline verdict on one translation against another of the same program.
#[cfg(feature = "tune")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Check {
    /// The SMT translation validation (HOME-2994's encoding) with f32 denormals kept, then
    /// flushed: [`Smt::Equal`] in both is a proof that the two modules give the same results
    /// on every input under DXIL's semantics.
    pub smt: [super::bitcode::smt::Smt; 2],
    /// Runs of both on the module interpreter with the same made-up inputs.
    pub diff: super::bitcode::check_bridge::Diff,
}

#[cfg(feature = "tune")]
impl Check {
    /// HOME-2994's tiers: `Proven` (both denormal modes unsat and the runs agree),
    /// `Tested` (the runs agree, no proof), `Failed` (a run or a model shows a difference).
    pub fn tier(&self) -> &'static str {
        use super::bitcode::check_bridge::Diff;
        use super::bitcode::smt::Smt;
        if matches!(self.diff, Diff::Differ { .. }) || self.smt.iter().any(|s| matches!(s, Smt::Differ(_))) {
            "Failed"
        } else if self.smt.iter().all(|s| *s == Smt::Equal) && matches!(self.diff, Diff::Same { .. }) {
            "Proven"
        } else {
            "Tested"
        }
    }
}

/// Checks `candidate` against `reference` (two translations of one program).
#[cfg(feature = "tune")]
pub fn check(reference: &Kept, candidate: &Kept, timeout_ms: u64) -> Check {
    use super::bitcode::{check_bridge, smt};
    let diff = check_bridge::differential(&reference.0, &candidate.0, check_bridge::Plan::default());
    let smt = if matches!(diff, check_bridge::Diff::Differ { .. }) {
        [smt::Smt::Unknown("not run: the runs differ".into()), smt::Smt::Unknown("not run".into())]
    } else {
        [smt::Denorm::Preserve, smt::Denorm::FlushToZero].map(|d| smt::prove(&reference.0, &candidate.0, d, timeout_ms))
    };
    Check { smt, diff }
}

/// Runs `translate` and returns its result with a copy of the module its container holds.
#[cfg(feature = "tune")]
pub fn with_module<E>(
    translate: impl FnOnce() -> Result<super::HostShader, E>,
) -> (Result<super::HostShader, E>, Option<Kept>) {
    let was_f = FEATURES.replace(Some(Vec::new()));
    let was = KEPT.replace(Some(Vec::new()));
    let r = translate();
    let written = KEPT.replace(was).unwrap_or_default();
    FEATURES.replace(was_f);
    let found = r.as_ref().ok().and_then(|shader| {
        let dxil = &shader.dxil;
        let at = dxil.windows(4).position(|w| w == b"BC\xC0\xDE")?;
        written.into_iter().rev().find_map(|(len, hash, m)| {
            let bc = dxil.get(at..at + len)?;
            (fnv16(bc) == hash).then_some(Kept(m))
        })
    });
    (r, found)
}

/// Runs `translate` (which gives a DXIL container) and returns its result with the
/// features of the module in that container (see `bitcode::Module::tune_features`): the
/// written module whose bitcode the container holds. `None` when none of the modules
/// written on the way is in it.
pub fn with_features<E>(
    translate: impl FnOnce() -> Result<super::HostShader, E>,
) -> (Result<super::HostShader, E>, Option<Vec<(String, u32)>>) {
    let was = FEATURES.replace(Some(Vec::new()));
    let r = translate();
    let written = FEATURES.replace(was).unwrap_or_default();
    let found = r.as_ref().ok().and_then(|shader| {
        let dxil = &shader.dxil;
        let at = dxil.windows(4).position(|w| w == b"BC\xC0\xDE")?;
        written.into_iter().rev().find_map(|(len, hash, features)| {
            let bc = dxil.get(at..at + len)?;
            (fnv16(bc) == hash).then_some(features)
        })
    });
    (r, found)
}

/// The machine's own tuning table (`LARP_TUNE_TABLE=<file>`), made on this machine by
/// larp-tune from this machine's programs and measurements: lines of
/// `<program hash, 16 hex digits> <opt bits, 0x hex> <host float bits>`; `#` starts a comment.
/// Empty when the switch is unset or the file unreadable: then nothing changes.
fn table() -> &'static std::collections::HashMap<u64, Knobs> {
    static TABLE: std::sync::OnceLock<std::collections::HashMap<u64, Knobs>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        std::env::var_os("LARP_TUNE_TABLE")
            .and_then(|path| std::fs::read_to_string(path).ok())
            .map(|text| parse_table(&text))
            .unwrap_or_default()
    })
}

pub(crate) fn parse_table(text: &str) -> std::collections::HashMap<u64, Knobs> {
    text.lines()
        .filter_map(|line| {
            let mut w = line.split('#').next()?.split_whitespace();
            let hash = u64::from_str_radix(w.next()?, 16).ok()?;
            let opt = u32::from_str_radix(w.next()?.strip_prefix("0x")?, 16).ok()?;
            let host_float = w.next().map_or(Some(0), |v| v.parse().ok())?;
            Some((hash, Knobs { opt: Some(opt), host_float: Some(host_float) }))
        })
        .collect()
}

/// The table's knobs for the program with `hash`, unless knobs are already set on this thread.
pub(crate) fn tuned(hash: u64) -> Option<Knobs> {
    if current() != Knobs::default() {
        return None;
    }
    table().get(&hash).copied()
}

/// Runs `f` (a translation of the program with `hash`) under the table's knobs for it.
pub(crate) fn applied<R>(hash: u64, f: impl FnOnce() -> R) -> R {
    match tuned(hash) {
        Some(k) => with_knobs(k, f),
        None => f(),
    }
}

/// FNV-1a (64-bit) as 16 hex digits.
pub(crate) fn fnv16(bytes: &[u8]) -> String {
    let h = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    format!("{h:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knobs_are_scoped_and_restored() {
        assert_eq!(current(), Knobs::default());
        let k = Knobs { opt: Some(3), host_float: Some(2) };
        let inner = with_knobs(k, || {
            assert_eq!(super::super::shader_opt(), 3 & super::super::bitcode::opt::ALL);
            with_knobs(Knobs::default(), current)
        });
        assert_eq!(inner, Knobs::default());
        assert_eq!(current(), Knobs::default());
        let r = std::panic::catch_unwind(|| with_knobs(k, || panic!("x")));
        assert!(r.is_err());
        assert_eq!(current(), Knobs::default());
    }

    #[test]
    fn table_lines() {
        let t = parse_table("# made by larp-tune\n6d7fe7745ab9c6d8 0x1ffbfff 2\nbad line\n00000000000000ff 0x3\n");
        assert_eq!(t.len(), 2);
        assert_eq!(t[&0x6d7f_e774_5ab9_c6d8], Knobs { opt: Some(0x1ff_bfff), host_float: Some(2) });
        assert_eq!(t[&0xff], Knobs { opt: Some(3), host_float: Some(0) });
    }

    #[test]
    fn fnv16_is_fnv1a() {
        assert_eq!(fnv16(b""), "cbf29ce484222325");
        assert_eq!(fnv16(b"a"), "af63dc4c8601ec8c");
    }
}
