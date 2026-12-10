//! On/off switches, and variables that take one of a few words, read from
//! the environment.
//!
//! The switch words: `1`, `on`, `true` and `yes` turn a switch on; `0`,
//! `off`, `false`, `no` and an empty value turn it off. Any other value turns
//! the switch on, with a warning (once per variable and value). A word
//! variable ([`word`]) takes one of the words its reader lists. Both ignore
//! case, and surrounding whitespace, which cmd keeps: `set LARP_X=0 && ...`
//! stores `"0 "`.
//!
//! This module is the one place `larp-shader` and `larp-gpu` read the
//! environment (`crates/larp-core/tests/env_switches.rs` fails otherwise; see
//! `docs/switches.md`). An on/off switch reads through [`on`] (off by default)
//! or [`flag`] (on by default); a variable that takes words reads through
//! [`word`]; a number, a list or a path reads its raw value through [`var`] or
//! [`var_os`], which are `std::env`'s, kept here so every read is found.

use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::sync::Mutex;

/// The raw value of the variable `name`, as `std::env::var` reads it. For a
/// variable that is not an on/off switch (a number, a list, a path); a
/// switch reads through [`on`] or [`flag`].
pub fn var<K: AsRef<OsStr>>(name: K) -> Result<String, std::env::VarError> {
    std::env::var(name)
}

/// The raw value of the variable `name`, as `std::env::var_os` reads it. For
/// a variable that is not an on/off switch (most often a path).
pub fn var_os<K: AsRef<OsStr>>(name: K) -> Option<OsString> {
    std::env::var_os(name)
}

/// Read the switch `name` that is on by default: on when unset or empty,
/// otherwise as [`on`] reads it (an off word turns it off, an unknown value
/// leaves it on with a warning).
pub fn flag(name: &str, default: bool) -> bool {
    value_flag(name, std::env::var_os(name).as_deref(), default)
}

/// Read a switch from a value already read, as [`flag`] does.
pub fn value_flag(name: &str, value: Option<&OsStr>, default: bool) -> bool {
    match said(value) {
        Said::Unset => default,
        Said::Off if value.is_some_and(|v| v.to_string_lossy().trim().is_empty()) => default,
        _ => value_on(name, value),
    }
}

/// Warn once per variable and value that `value` is not a switch word.
fn warn_unknown(name: &str, value: &OsStr) {
    static WARNED: Mutex<Option<HashSet<(String, OsString)>>> = Mutex::new(None);
    let mut warned = WARNED.lock().unwrap_or_else(|e| e.into_inner());
    if warned
        .get_or_insert_with(HashSet::new)
        .insert((name.to_owned(), value.to_owned()))
    {
        tracing::warn!(
            "{name}={value:?} is not a switch word (1/0, on/off, true/false, yes/no): read as ON; set {name}=1 or {name}=0"
        );
    }
}

/// Read the switch `name` from the environment: off when unset or an off
/// word, on for an on word, and on with a warning for any other value. Each
/// call reads the variable again and warns again, so a caller that needs a
/// fixed answer caches it.
pub fn on(name: &str) -> bool {
    value_on(name, std::env::var_os(name).as_deref())
}

/// Read a switch from a value already read, as [`on`] does; `name` is only
/// for the warning. For a reader that tests its own switch's words.
pub fn value_on(name: &str, value: Option<&OsStr>) -> bool {
    match said(value) {
        Said::Unset | Said::Off => false,
        Said::On => true,
        Said::Unknown(value) => {
            warn_unknown(name, value);
            true
        }
    }
}

/// Read the word variable `name` from the environment: the one of `words`
/// it is set to, `None` when unset or empty, and `None` with a warning for
/// any other value (the caller decides what `None` means). Each call reads
/// the variable again and warns again, so a caller that needs a fixed answer
/// caches it.
pub fn word<'a>(name: &str, words: &[&'a str]) -> Option<&'a str> {
    word_in(name, std::env::var_os(name).as_deref(), words)
}

/// Read a word variable from a value already read, as [`word`] does; `name`
/// is only for the warning. For a reader that keeps its own value parser.
pub fn word_in<'a>(name: &str, value: Option<&OsStr>, words: &[&'a str]) -> Option<&'a str> {
    let raw = value?;
    let lossy = raw.to_string_lossy();
    let said = lossy.trim();
    if said.is_empty() {
        return None;
    }
    let found = words.iter().copied().find(|w| w.eq_ignore_ascii_case(said));
    if found.is_none() {
        let list = words.join(", ");
        tracing::warn!("{name}: {raw:?} is none of {list}; ignored");
    }
    found
}

/// What a switch's raw value says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Said<'a> {
    Unset,
    Off,
    On,
    Unknown(&'a OsStr),
}

/// Classify a switch's raw value (see the module docs).
fn said(value: Option<&OsStr>) -> Said<'_> {
    let Some(value) = value else {
        return Said::Unset;
    };
    match value.to_string_lossy().trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Said::On,
        "" | "0" | "off" | "false" | "no" => Said::Off,
        _ => Said::Unknown(value),
    }
}

#[cfg(test)]
mod tests {
    use super::{Said, said, value_flag, value_on, word_in};
    use std::ffi::OsStr;

    fn said_str(value: &str) -> Said<'_> {
        said(Some(OsStr::new(value)))
    }

    #[test]
    fn unset_is_unset() {
        assert_eq!(said(None), Said::Unset);
    }

    #[test]
    fn off_words() {
        for value in [
            "0", "", "off", "OFF", "false", "No", " 0", "0 ", "0\r", " off ",
        ] {
            assert_eq!(
                said_str(value),
                Said::Off,
                "{value:?} should be an off word"
            );
        }
    }

    #[test]
    fn on_words() {
        for value in ["1", "on", "yes", "TRUE", " 1 "] {
            assert_eq!(said_str(value), Said::On, "{value:?} should be an on word");
        }
    }

    #[test]
    fn other_values_are_unknown() {
        for value in ["2", "00", "offline", "disabled", "\"0\""] {
            assert_eq!(
                said_str(value),
                Said::Unknown(OsStr::new(value)),
                "{value:?} should not be a switch word"
            );
        }
    }

    #[test]
    fn on_reads_unset_and_off_words_as_off_and_anything_else_as_on() {
        let on = |value: Option<&str>| value_on("LARP_TEST", value.map(OsStr::new));
        assert!(!on(None), "unset");
        assert!(!on(Some("0")), "\"0\", the documented off");
        assert!(!on(Some("")), "empty");
        assert!(on(Some("1")), "\"1\"");
        assert!(on(Some("garbage")), "an unknown word reads as on");
    }

    #[test]
    fn flag_reads_unset_and_empty_as_its_default() {
        let flag =
            |value: Option<&str>, default| value_flag("LARP_TEST", value.map(OsStr::new), default);
        for default in [false, true] {
            assert_eq!(flag(None, default), default, "unset");
            assert_eq!(flag(Some(""), default), default, "empty");
            assert_eq!(flag(Some(" "), default), default, "blank");
        }
        for value in ["0", "off", "FALSE", "no", " 0 "] {
            assert!(
                !flag(Some(value), true),
                "{value:?} turns an on-by-default switch off"
            );
        }
        for value in ["1", "on", "True", "YES"] {
            assert!(
                flag(Some(value), false),
                "{value:?} turns an off-by-default switch on"
            );
        }
        assert!(flag(Some("garbage"), false), "an unknown word reads as on");
    }

    const WORDS: &[&str] = &["fast", "title", "free"];

    fn word_str(value: &str) -> Option<&'static str> {
        word_in("LARP_TEST", Some(OsStr::new(value)), WORDS)
    }

    #[test]
    fn word_unset_and_empty_are_none() {
        assert_eq!(word_in("LARP_TEST", None, WORDS), None, "unset");
        for value in ["", " ", "\r\n"] {
            assert_eq!(word_str(value), None, "{value:?} reads as unset");
        }
    }

    #[test]
    fn word_finds_each_listed_word_whatever_its_case_and_padding() {
        for (value, word) in [
            ("fast", "fast"),
            ("title", "title"),
            ("free", "free"),
            ("FREE", "free"),
            ("FAST", "fast"),
            ("Title", "title"),
            (" free ", "free"),
            ("free\r", "free"),
        ] {
            assert_eq!(word_str(value), Some(word), "{value:?} should be {word:?}");
        }
    }

    #[test]
    fn word_reads_other_values_as_unset() {
        // `fre` and `freely` are near the word `free`; `1` is a switch word,
        // not one of these.
        for value in ["fre", "freely", "fast title", "\"free\"", "1", "0"] {
            assert_eq!(word_str(value), None, "{value:?} should not be a word");
        }
    }

    #[cfg(unix)]
    #[test]
    fn word_reads_a_value_that_is_not_utf8_as_unset() {
        use std::os::unix::ffi::OsStrExt;
        let value = OsStr::from_bytes(b"fre\xffe");
        assert_eq!(word_in("LARP_TEST", Some(value), WORDS), None);
    }

    #[cfg(windows)]
    #[test]
    fn word_reads_a_value_that_is_not_utf16_text_as_unset() {
        use std::os::windows::ffi::OsStringExt;
        // `free` with a lone surrogate in it.
        let value = std::ffi::OsString::from_wide(&[0x66, 0x72, 0xD800, 0x65, 0x65]);
        assert_eq!(word_in("LARP_TEST", Some(&value), WORDS), None);
    }

    #[test]
    fn word_with_no_words_reads_everything_as_unset() {
        assert_eq!(word_in("LARP_TEST", Some(OsStr::new("fast")), &[]), None);
    }
}
