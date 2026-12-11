//! The environment-switch lint (`docs/switches.md`). It reads the sources of
//! `larp-shader` and `larp-gpu` as text and fails when:
//!
//! 1. a read bypasses `larp_core::switch` (any `env::var(` or `env::var_os(`
//!    outside it), beyond the reads [`KEYED_RAW_READS`] leaves in the files
//!    hashed into the shader cache's key;
//! 2. a `LARP_` variable named in `larp-shader`'s translation sources is not
//!    one of `larp_shader::SWITCHES` (a kept translation would not know it was
//!    made with it), or a name in `SWITCHES` is read nowhere;
//! 3. a `LARP_` variable named in `larp-gpu` is not classified in
//!    `pipeline/manifest.rs`: `RUNTIME_ONLY`, `RUNTIME_ONLY_PREFIXES`, `PLACES`
//!    or `MANIFEST_AFFECTING` (or `larp_shader::SWITCHES`), or is in both a
//!    runtime-only list and `MANIFEST_AFFECTING`;
//! 4. a file parses switch words by hand (`== "1"`, `"off"`, `.is_some()` on a
//!    `LARP_` read, ...) more often than [`BESPOKE`] allows: a new switch reads
//!    through `larp_core::switch::{on, flag, word}`, and a file that drops one
//!    lowers its count here.
//!
//! Test code (`*_tests.rs`, `tests.rs`, `tests/`, and top-level
//! `#[cfg(test)] mod x { .. }` blocks) is not linted.
//!
//! Run: `cargo test -p larp-core --test env_switches`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Variables `larp-shader` reads that are not in `SWITCHES` because the shader
/// cache keys them another way, with the file that must show it.
const KEYED_APART: &[(&str, &str, &str)] = &[(
    "LARP_HOST_FLOAT",
    "crates/larp-gpu/src/shader_cache.rs",
    "larp_shader::emit::host_float_bits()",
)];

/// Files that build a `LARP_` name at run time (`format!("LARP_{}", ..)`),
/// with the names they can build. Each name is classified like a literal.
const BUILT_NAMES: &[(&str, &[&str])] = &[(
    "crates/larp-gpu/src/overlay/panels.rs",
    &[
        "LARP_PANEL_COLOR",
        "LARP_PANEL_CORNER",
        "LARP_PANEL_OPACITY",
        "LARP_PERF_OVERLAY_CORNER",
    ],
)];

/// Raw `std::env` reads left, per file, in the files whose bytes are the
/// shader cache's key (every `larp-shader` source, and `larp-gpu`'s
/// `shader_cache.rs`, which hashes itself): editing one re-translates every
/// kept shader, so they move to `larp_core::switch` only together with a
/// change that re-translates anyway (captain, 2026-12-10). Never raise one.
const KEYED_RAW_READS: &[(&str, usize)] = &[
    ("crates/larp-shader/src/emit/by_hash.rs", 1),
    ("crates/larp-shader/src/emit/host.rs", 2),
    ("crates/larp-shader/src/emit/lower.rs", 3),
    ("crates/larp-shader/src/emit/mod.rs", 4),
    ("crates/larp-shader/src/emit/validator.rs", 1),
    ("crates/larp-gpu/src/shader_cache.rs", 1),
];

/// Hand-parsed switch words per file, today. Lower a count when a file moves
/// a read to `larp_core::switch`; never raise one (read the new switch with
/// `on`, `flag` or `word` instead). Some hits are not switches at all (a
/// shader keyword, a JSON value); they stay counted so a new one is seen.
const BESPOKE: &[(&str, usize)] = &[
    ("crates/larp-gpu/src/askwhy.rs", 2),
    ("crates/larp-gpu/src/asyncsplit.rs", 3),
    // Not switch reads: the benchmark results' JSON writes "off" and "true" as values.
    ("crates/larp-gpu/src/benchrec.rs", 2),
    // LARP_SHADER_WARMUP is a word variable (full/start/off), parsed by its own match.
    ("crates/larp-gpu/src/pipeline/make/warmup.rs", 1),
    ("crates/larp-gpu/src/byteviews.rs", 1),
    ("crates/larp-gpu/src/cardmem.rs", 24),
    ("crates/larp-gpu/src/constcheck.rs", 4),
    ("crates/larp-gpu/src/descriptor/host.rs", 3),
    ("crates/larp-gpu/src/dlss.rs", 10),
    ("crates/larp-gpu/src/dlssfg.rs", 1),
    ("crates/larp-gpu/src/finals.rs", 1),
    ("crates/larp-gpu/src/fsr.rs", 3),
    ("crates/larp-gpu/src/gpu_detile.rs", 4),
    ("crates/larp-gpu/src/gpuprof/retro.rs", 1),
    ("crates/larp-gpu/src/hdr.rs", 1),
    ("crates/larp-gpu/src/heapfeed.rs", 3),
    ("crates/larp-gpu/src/host.rs", 4),
    ("crates/larp-gpu/src/hud_layout.rs", 1),
    ("crates/larp-gpu/src/hudless.rs", 3),
    ("crates/larp-gpu/src/mfg.rs", 2),
    ("crates/larp-gpu/src/nvapi.rs", 6),
    ("crates/larp-gpu/src/overlay/panels.rs", 2),
    ("crates/larp-gpu/src/overlay/perf.rs", 4),
    ("crates/larp-gpu/src/passrec.rs", 4),
    ("crates/larp-gpu/src/perf_flags.rs", 5),
    ("crates/larp-gpu/src/pipeline.rs", 3),
    ("crates/larp-gpu/src/pipeline/blobs.rs", 2),
    ("crates/larp-gpu/src/pipeline/host.rs", 1),
    ("crates/larp-gpu/src/pipeline/library.rs", 5),
    ("crates/larp-gpu/src/pipeline/make.rs", 17),
    ("crates/larp-gpu/src/pipeline/manifest.rs", 9),
    ("crates/larp-gpu/src/pipeline/rolling.rs", 2),
    ("crates/larp-gpu/src/pix/mod.rs", 12),
    ("crates/larp-gpu/src/queues.rs", 1),
    ("crates/larp-gpu/src/reflex.rs", 3),
    ("crates/larp-gpu/src/residency.rs", 4),
    ("crates/larp-gpu/src/resource.rs", 3),
    ("crates/larp-gpu/src/rr.rs", 4),
    ("crates/larp-gpu/src/sampler.rs", 3),
    ("crates/larp-gpu/src/shader_reload.rs", 3),
    ("crates/larp-gpu/src/shader_replace.rs", 7),
    ("crates/larp-gpu/src/slfg.rs", 5),
    ("crates/larp-gpu/src/sparse.rs", 1),
    ("crates/larp-gpu/src/tiled_mips.rs", 1),
    ("crates/larp-gpu/src/vrs.rs", 2),
    ("crates/larp-shader/src/emit/bitcode/ll.rs", 5),
    ("crates/larp-shader/src/emit/by_hash.rs", 3),
    ("crates/larp-shader/src/emit/host.rs", 1),
    ("crates/larp-shader/src/emit/lower.rs", 12),
    ("crates/larp-shader/src/emit/mod.rs", 2),
    ("crates/larp-shader/src/gfx10/sp3.rs", 2),
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

/// The non-test Rust sources under `dir`, relative to the repository, with
/// test modules and comment lines blanked ([`code_of`]).
fn sources(dir: &str) -> Vec<(String, String)> {
    let root = root();
    let mut out = Vec::new();
    let mut stack = vec![root.join(dir)];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if path.is_dir() {
                if name != "tests" {
                    stack.push(path);
                }
                continue;
            }
            if !name.ends_with(".rs") || name.ends_with("_tests.rs") || name == "tests.rs" {
                continue;
            }
            let rel = path
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, code_of(&std::fs::read_to_string(&path).unwrap())));
        }
    }
    out.sort();
    out
}

/// `text` without comment lines and without its top-level `#[cfg(test)]`
/// modules (from `#[cfg(test)]` to the module's closing `}` at column 0).
fn code_of(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = String::new();
    let mut skipping = false;
    for (i, line) in lines.iter().enumerate() {
        if skipping {
            skipping = *line != "}";
            out.push('\n');
            continue;
        }
        if *line == "#[cfg(test)]" {
            let next = lines[i + 1..]
                .iter()
                .find(|l| !l.trim().is_empty())
                .copied()
                .unwrap_or("");
            if next.starts_with("mod ") && next.ends_with('{') {
                skipping = true;
                out.push('\n');
                continue;
            }
        }
        if !line.trim_start().starts_with("//") {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

/// Every whole string literal `"LARP_..."` in `code`.
fn larp_names(code: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let mut rest = code;
    while let Some(at) = rest.find("\"LARP_") {
        let tail = &rest[at + 1..];
        let len = tail
            .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
            .unwrap_or(tail.len());
        if tail[len..].starts_with('"') && len > "LARP_".len() {
            names.insert(tail[..len].to_owned());
        }
        rest = tail;
    }
    names
}

/// The string items of the `const NAME: ... = [ ... ];` array in `code`.
fn const_list(code: &str, name: &str) -> Vec<String> {
    let start = code
        .find(&format!("const {name}:"))
        .unwrap_or_else(|| panic!("no const {name}"));
    let body = &code[start..];
    let open = body.find("= [").or_else(|| body.find("= &[")).unwrap();
    let close = body[open..].find("];").unwrap() + open;
    body[open..close]
        .split('"')
        .skip(1)
        .step_by(2)
        .map(str::to_owned)
        .collect()
}

fn read(rel: &str) -> String {
    std::fs::read_to_string(root().join(rel)).unwrap()
}

/// How many raw `env::var(`/`env::var_os(` calls `code` makes outside
/// `larp_core::switch`.
fn raw_reads(code: &str) -> usize {
    code.lines()
        .map(|line| {
            let bare = line
                .replace("switch::var(", "")
                .replace("switch::var_os(", "");
            bare.matches("env::var(").count() + bare.matches("env::var_os(").count()
        })
        .sum()
}

#[test]
fn every_read_goes_through_larp_core_switch() {
    let allowed: BTreeMap<&str, usize> = KEYED_RAW_READS.iter().copied().collect();
    let mut bypasses = Vec::new();
    let mut shrank = Vec::new();
    for dir in ["crates/larp-shader/src", "crates/larp-gpu/src"] {
        for (file, code) in sources(dir) {
            let n = raw_reads(&code);
            let was = allowed.get(file.as_str()).copied().unwrap_or(0);
            if n > was || code.contains("use std::env::var") {
                for (i, line) in code.lines().enumerate() {
                    if raw_reads(line) > 0 || line.contains("use std::env::var") {
                        bypasses.push(format!("{file}:{}: {}", i + 1, line.trim()));
                    }
                }
            } else if n < was {
                shrank.push(format!("{file}: {was} -> {n}"));
            }
        }
    }
    assert!(
        bypasses.is_empty(),
        "read these through larp_core::switch (on/flag for on/off switches, word for words, var/var_os for numbers, lists and paths):\n{}",
        bypasses.join("\n")
    );
    assert!(
        shrank.is_empty(),
        "fewer raw reads in a shader-cache-key file: lower KEYED_RAW_READS:\n{}",
        shrank.join("\n")
    );
}

fn shader_switches() -> Vec<String> {
    const_list(&read("crates/larp-shader/src/lib.rs"), "SWITCHES")
}

#[test]
fn every_larp_shader_read_is_a_switch() {
    let lib = read("crates/larp-shader/src/lib.rs");
    let aux_at = lib.find("pub fn aux_sources").unwrap();
    let aux_end = aux_at + lib[aux_at..].find("\n}\n").unwrap();
    let aux: BTreeSet<String> = lib[aux_at..aux_end]
        .split("include_str!(\"")
        .skip(1)
        .map(|s| format!("crates/larp-shader/src/{}", &s[..s.find('"').unwrap()]))
        .collect();
    assert!(
        !aux.is_empty(),
        "aux_sources() not found in larp-shader/src/lib.rs"
    );
    let switches: BTreeSet<String> = shader_switches().into_iter().collect();
    let mut read_names = BTreeSet::new();
    let mut missing = Vec::new();
    for (file, code) in sources("crates/larp-shader/src") {
        if aux.contains(&file) || file.ends_with("/lib.rs") {
            continue;
        }
        for name in larp_names(&code) {
            read_names.insert(name.clone());
            if !switches.contains(&name) && !KEYED_APART.iter().any(|(n, ..)| *n == name) {
                missing.push(format!("{file}: {name}"));
            }
        }
    }
    assert!(
        missing.is_empty(),
        "larp-shader reads these but larp_shader::SWITCHES lacks them, so a kept translation would not know it was made with them; add them to SWITCHES (crates/larp-shader/src/lib.rs):\n{}",
        missing.join("\n")
    );
    let stale: Vec<_> = switches.difference(&read_names).collect();
    assert!(
        stale.is_empty(),
        "larp_shader::SWITCHES names what nothing reads: {stale:?}"
    );
    for (name, file, shows) in KEYED_APART {
        assert!(
            read(file).contains(shows),
            "{name} is keyed apart only while {file} has {shows}"
        );
    }
}

#[test]
fn every_larp_gpu_read_is_classified() {
    let manifest = read("crates/larp-gpu/src/pipeline/manifest.rs");
    let runtime: BTreeSet<String> = ["RUNTIME_ONLY", "PLACES"]
        .iter()
        .flat_map(|l| const_list(&manifest, l))
        .collect();
    let prefixes = const_list(&manifest, "RUNTIME_ONLY_PREFIXES");
    let affecting: BTreeSet<String> = const_list(&manifest, "MANIFEST_AFFECTING")
        .into_iter()
        .collect();
    let switches: BTreeSet<String> = shader_switches().into_iter().collect();
    let is_runtime =
        |n: &str| runtime.contains(n) || prefixes.iter().any(|p| n.starts_with(p.as_str()));

    let both: Vec<_> = affecting.iter().filter(|n| is_runtime(n)).collect();
    assert!(
        both.is_empty(),
        "both runtime-only and MANIFEST_AFFECTING in pipeline/manifest.rs: {both:?}"
    );

    let mut names: BTreeMap<String, String> = BTreeMap::new();
    for (file, code) in sources("crates/larp-gpu/src") {
        if code.contains("format!(\"LARP_{") && !BUILT_NAMES.iter().any(|(f, _)| *f == file) {
            panic!(
                "{file} builds a LARP_ name at run time; list the names it can build in BUILT_NAMES"
            );
        }
        for name in larp_names(&code) {
            names.entry(name).or_insert(file.clone());
        }
    }
    for (file, built) in BUILT_NAMES {
        for name in *built {
            names
                .entry((*name).to_owned())
                .or_insert((*file).to_owned());
        }
    }
    let unclassified: Vec<_> = names
        .iter()
        .filter(|(n, _)| !is_runtime(n) && !affecting.contains(*n) && !switches.contains(*n))
        .map(|(n, f)| format!("{f}: {n}"))
        .collect();
    assert!(
        unclassified.is_empty(),
        "classify these in crates/larp-gpu/src/pipeline/manifest.rs: RUNTIME_ONLY if they never change what a pipeline is described as, MANIFEST_AFFECTING if they can:\n{}",
        unclassified.join("\n")
    );
}

/// How often `code` parses switch words by hand.
fn bespoke(code: &str) -> usize {
    const WORDS: &[&str] = &[
        "\"on\"",
        "\"off\"",
        "\"true\"",
        "\"false\"",
        "\"yes\"",
        "\"no\"",
        "== \"1\"",
        "!= \"1\"",
        "== \"0\"",
        "!= \"0\"",
    ];
    let mut count = 0;
    for line in code.lines() {
        let lower = line.to_ascii_lowercase();
        count += WORDS
            .iter()
            .map(|w| lower.matches(w).count())
            .sum::<usize>();
        if line.contains("switch::var") && line.contains("\"LARP_") {
            count += [".is_some()", ".is_none()", ".is_ok()", ".is_err()"]
                .iter()
                .filter(|p| line.contains(*p))
                .count();
        }
    }
    count
}

#[test]
fn bespoke_counts_do_not_grow() {
    let allowed: BTreeMap<&str, usize> = BESPOKE.iter().copied().collect();
    let mut grew = Vec::new();
    let mut shrank = Vec::new();
    let mut now = Vec::new();
    for dir in ["crates/larp-shader/src", "crates/larp-gpu/src"] {
        for (file, code) in sources(dir) {
            let n = bespoke(&code);
            if n > 0 {
                now.push(format!("    (\"{file}\", {n}),"));
            }
            let was = allowed.get(file.as_str()).copied().unwrap_or(0);
            if n > was {
                grew.push(format!("{file}: {was} -> {n}"));
            } else if n < was {
                shrank.push(format!("{file}: {was} -> {n}"));
            }
        }
    }
    assert!(
        grew.is_empty(),
        "new hand-parsed switch words; read the switch with larp_core::switch::on/flag/word instead:\n{}\n(today's counts:\n{})",
        grew.join("\n"),
        now.join("\n")
    );
    assert!(
        shrank.is_empty(),
        "fewer hand-parsed switch words, good: lower BESPOKE in this file:\n{}",
        shrank.join("\n")
    );
}
