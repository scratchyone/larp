//! `larp_shader::sources` (part of what identifies the translator, and so
//! of every kept translation's key) holds every source of the crate but the
//! data entries of the rules by hash, each exactly once.
//!
//! Here, not in `src/`: `lib.rs` is among the sources, and a test added to
//! it would change the key of every kept translation.

use std::path::{Path, PathBuf};

/// What a file of data entries begins with (`emit/by_hash/`, and
/// `emit/sites/table.rs`): each program's key takes its own entries, not
/// the translator's.
const DATA_ENTRIES: &str = "// The entries of ";

/// Whether the module in `path` (under `src`) is compiled only for tests:
/// its parent (`dir.rs` or `dir/mod.rs`) declares it right under
/// `#[cfg(test)]`. Such a module changes no translation, so it is kept out
/// of the translator's sources (stage2 fork policy, `lib.rs`'s
/// `sources_excludes_test_only_buffer_tests`).
fn test_only(src: &Path, path: &Path) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { return false };
    let Some(dir) = path.parent() else { return false };
    let parents = [dir.with_extension("rs"), dir.join("mod.rs")];
    let Some(parent) = parents.iter().find(|p| p.starts_with(src) && p.is_file()) else { return false };
    let text = std::fs::read_to_string(parent).unwrap();
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    lines.windows(2).any(|w| {
        w[0] == "#[cfg(test)]"
            && w[1].strip_suffix(';').and_then(|d| d.rsplit(' ').next()) == Some(stem)
            && w[1].contains("mod ")
    })
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn sources_holds_every_source_but_the_data_entries_once() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    files.sort();
    let sources = larp_shader::sources();
    let mut code = 0;
    let mut missing = Vec::new();
    for path in &files {
        let text = std::fs::read_to_string(path).unwrap();
        let name = path
            .strip_prefix(&src)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let listed = sources.iter().any(|s| *s == text);
        if text.starts_with(DATA_ENTRIES) {
            assert!(
                name.starts_with("emit/by_hash/") || name == "emit/sites/table.rs",
                "{name}: data entries outside `emit/by_hash/` and `emit/sites/table.rs`"
            );
            assert!(
                !listed,
                "{name}: data entries are not the translator's sources"
            );
        } else if test_only(&src, path) {
            assert!(!listed, "{name}: test-only, not the translator's sources");
        } else {
            code += 1;
            if !listed {
                missing.push(name);
            }
        }
    }
    assert!(
        missing.is_empty(),
        "sources not in `larp_shader::sources`: {missing:?}"
    );
    assert_eq!(
        code,
        sources.len(),
        "`larp_shader::sources` holds an entry twice"
    );
}
