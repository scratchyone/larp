//! The title's visual settings table, as its one getter reads it
//! (`hooks::Hooks::visual_settings_get`): a float per key, the key named by
//! the one-at-a-time hash of its lower-cased text. The layer's overrides
//! for it come from a user's ini of `key = value` lines (`LARP_VISUALSETTINGS`,
//! `apps/larp` `visualsettings.rs`), hashed here when it is read.

/// The title's key hash: Jenkins' one-at-a-time over the lower-cased bytes.
pub fn key_hash(key: &str) -> u32 {
    let mut h: u32 = 0;
    for b in key.bytes() {
        h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// One override: the key as written, its hash, the value the getter returns
/// for it.
#[derive(Debug, Clone, PartialEq)]
pub struct Override {
    pub key: String,
    pub hash: u32,
    pub value: f32,
}

/// A line of the ini that says nothing usable: its number (from 1) and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejected {
    pub line: usize,
    pub why: &'static str,
}

/// The overrides an ini asks for, sorted by hash with one per hash (the
/// last line for a key wins), and the lines it could not use.
///
/// A line is `key = value` or, as the title's own table writes it,
/// `key value`. Blank lines, `[sections]` and lines starting with `#`, `;`
/// or `//` are skipped; a comment after the value (` #`, ` ;`, ` //`) is
/// dropped.
pub fn parse_ini(text: &str) -> (Vec<Override>, Vec<Rejected>) {
    let mut found: Vec<Override> = Vec::new();
    let mut rejected = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = strip_comment(raw.trim_start_matches('\u{feff}')).trim();
        if line.is_empty() || (line.starts_with('[') && line.ends_with(']')) {
            continue;
        }
        let split = match line.split_once('=') {
            Some((k, v)) => Some((k.trim(), v.trim())),
            None => line
                .split_once(char::is_whitespace)
                .map(|(k, v)| (k.trim(), v.trim())),
        };
        let Some((key, value)) = split else {
            rejected.push(Rejected {
                line: i + 1,
                why: "no value",
            });
            continue;
        };
        if key.is_empty() || key.contains(char::is_whitespace) {
            rejected.push(Rejected {
                line: i + 1,
                why: "not one key",
            });
            continue;
        }
        let Some(value) = value.parse::<f32>().ok().filter(|v| v.is_finite()) else {
            rejected.push(Rejected {
                line: i + 1,
                why: "value is not a number",
            });
            continue;
        };
        let hash = key_hash(key);
        found.retain(|o| o.hash != hash);
        found.push(Override {
            key: key.to_owned(),
            hash,
            value,
        });
    }
    found.sort_by_key(|o| o.hash);
    (found, rejected)
}

fn strip_comment(line: &str) -> &str {
    let t = line.trim_start();
    if t.starts_with('#') || t.starts_with(';') || t.starts_with("//") {
        return "";
    }
    [" #", "\t#", " ;", "\t;", " //", "\t//"]
        .iter()
        .filter_map(|m| line.find(m))
        .min()
        .map_or(line, |at| &line[..at])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_hash_is_one_at_a_time_of_the_lower_cased_key() {
        assert_eq!(key_hash(""), 0);
        assert_eq!(key_hash("a"), 0xCA2E_9442);
        assert_eq!(key_hash("adder"), 0xB779_A091);
        assert_eq!(key_hash("ADDER"), 0xB779_A091);
        assert_eq!(key_hash("pause_menu"), 0x01C4_6AD2);
        assert_eq!(key_hash("Pause_Menu"), key_hash("pause_menu"));
    }

    #[test]
    fn parse_ini_reads_both_line_forms_and_skips_comments() {
        let text = "\u{feff}# a comment\n; another\n// and another\n[section]\n\n  some.Key = 60\nother.key 0.5 # why\nthird.key=-1.25e1 ; why\n";
        let (found, rejected) = parse_ini(text);
        assert!(rejected.is_empty(), "{rejected:?}");
        let mut want = vec![
            Override {
                key: "some.Key".into(),
                hash: key_hash("some.key"),
                value: 60.0,
            },
            Override {
                key: "other.key".into(),
                hash: key_hash("other.key"),
                value: 0.5,
            },
            Override {
                key: "third.key".into(),
                hash: key_hash("third.key"),
                value: -12.5,
            },
        ];
        want.sort_by_key(|o| o.hash);
        assert_eq!(found, want);
    }

    #[test]
    fn parse_ini_last_line_for_a_key_wins_whatever_its_case() {
        let (found, rejected) = parse_ini("a.b = 1\nA.B = 2\nc = 3\n");
        assert!(rejected.is_empty());
        assert_eq!(found.len(), 2);
        let ab = found.iter().find(|o| o.hash == key_hash("a.b")).unwrap();
        assert_eq!((ab.key.as_str(), ab.value), ("A.B", 2.0));
        assert!(found.windows(2).all(|w| w[0].hash < w[1].hash));
    }

    #[test]
    fn parse_ini_rejects_lines_it_cannot_use_by_number() {
        let (found, rejected) =
            parse_ini("lonely\nx = high\ny = nan\n= 3\nz = inf\nok = 1\ntwo words = 4\n");
        assert_eq!(
            found,
            vec![Override {
                key: "ok".into(),
                hash: key_hash("ok"),
                value: 1.0
            }]
        );
        assert_eq!(
            rejected,
            vec![
                Rejected {
                    line: 1,
                    why: "no value"
                },
                Rejected {
                    line: 2,
                    why: "value is not a number"
                },
                Rejected {
                    line: 3,
                    why: "value is not a number"
                },
                Rejected {
                    line: 4,
                    why: "not one key"
                },
                Rejected {
                    line: 5,
                    why: "value is not a number"
                },
                Rejected {
                    line: 7,
                    why: "not one key"
                },
            ]
        );
    }
}
