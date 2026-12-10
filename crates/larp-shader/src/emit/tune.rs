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

pub(crate) fn record(bitcode: &[u8], features: Vec<(String, u32)>) {
    FEATURES.with_borrow_mut(|f| {
        if let Some(f) = f {
            f.push((bitcode.len(), fnv16(bitcode), features));
        }
    });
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
    fn fnv16_is_fnv1a() {
        assert_eq!(fnv16(b""), "cbf29ce484222325");
        assert_eq!(fnv16(b"a"), "af63dc4c8601ec8c");
    }
}
