# Reading `LARP_` variables

Every environment read in `larp-shader` and `larp-gpu` goes through
`larp_core::switch` (`crates/larp-core/src/switch.rs`). A lint,
`crates/larp-core/tests/env_switches.rs`, fails the build's tests otherwise.
The one exception is the files that are the shader cache's key (see the lint,
rule 1): they keep their old reads until a change that re-translates anyway.

## Which reader

| The variable is | Read it with | Unset / empty | Notes |
|---|---|---|---|
| an on/off switch, off by default | `larp_core::switch::on("LARP_X")` | off | |
| an on/off switch, on by default | `larp_core::switch::flag("LARP_X", true)` | on | |
| one of a few words (tri-state, modes) | `larp_core::switch::word("LARP_X", &["auto", ...])` | `None` | unknown word: warned, `None` |
| a number, a list, a path | `larp_core::switch::var("LARP_X")` / `var_os` | `Err` / `None` | same as `std::env`'s; parse the value yourself |

`value_on`, `value_flag` and `word_in` take a value already read, for a reader
that unit-tests its own parsing.

Switch words, ignoring case and surrounding whitespace (cmd keeps the space in
`set LARP_X=0 && ...`):

- on: `1`, `on`, `true`, `yes`
- off: `0`, `off`, `false`, `no`, and empty
- anything else: **on**, with a loud warning, once per variable and value:
  `LARP_X="2" is not a switch word (...): read as ON; set LARP_X=1 or LARP_X=0`.
  (Captain decision 2026-12-10: unknown words keep reading as on, but loudly.)

Never compare a switch's value by hand (`== "1"`, `!= "0"`, `.is_some()`): that
is how `LARP_SUBMIT_PARTS=off` turned a switch on and `LARP_OPT_ASYNC_COPY=true`
left one off.

## Registering a new variable

- **`larp-shader`**: a `LARP_` variable the translation reads goes in
  `larp_shader::SWITCHES` (`crates/larp-shader/src/lib.rs`), so the shader cache
  and the pipeline manifest key on it. The one exception is `LARP_HOST_FLOAT`,
  which the shader cache keys through `host_float_bits()` (the lint checks that
  this is still so). Test and harness files (`aux_sources()`, `*_tests.rs`,
  `#[cfg(test)] mod`) are not linted.
- **`larp-gpu`**: classify every `LARP_` name in
  `crates/larp-gpu/src/pipeline/manifest.rs`:
  - `RUNTIME_ONLY` (or a `RUNTIME_ONLY_PREFIXES` prefix, or `PLACES` for
    folders and files) when it never changes what a pipeline is described as;
  - `MANIFEST_AFFECTING` when it can, or you are not sure.

  `MANIFEST_AFFECTING` only documents: any `LARP_` variable not runtime-only
  already goes into the manifest's identity. It was seeded with the 173 names
  that were unclassified on 2026-12-10, so nothing changed. Moving one to
  `RUNTIME_ONLY` changes the identity of manifests made with it set (one cold
  pipeline start), so treat it as a decision.
- A name built at run time (`format!("LARP_{}", ..)`) is listed in the lint's
  `BUILT_NAMES` with every name it can build.

## The lint

```
cargo test -p larp-core --test env_switches
```

It needs nothing but the sources (no Windows, no GPU, about a second once
`larp-core` is built) and checks:

1. **bypass**: no `env::var(` / `env::var_os(` in either crate outside test code,
   except the raw reads `KEYED_RAW_READS` leaves in the files hashed into the
   shader cache's key (every `larp-shader` source and `larp-gpu`'s
   `shader_cache.rs`). Editing one of those re-translates every kept shader, so
   their reads move to `larp_core::switch` only together with a change that
   re-translates anyway; the count may only go down;
2. **larp-shader**: every `LARP_` name in the translation sources is in
   `SWITCHES` (or keyed apart), and every `SWITCHES` entry is read somewhere;
3. **larp-gpu**: every `LARP_` name is in exactly one of runtime-only or
   `MANIFEST_AFFECTING` (or is a shader switch);
4. **hand parsing ratchet** (`BESPOKE`): per file, the count of hand-parsed
   switch words (`"on"`, `"off"`, `== "1"`, `!= "0"`, `.is_some()` on a `LARP_`
   read, ...) may not grow. When you move a read to `on`/`flag`/`word`, lower
   the file's count; the test tells you the new number. Some counted hits are
   not switches (a shader keyword, a log word); they stay counted so a new one
   is noticed.

Names are found as whole string literals (`"LARP_X"`), so a read through a
helper (`first_env(&["LARP_RR", ...])`, a `const NAME: &str = "LARP_X"`) is
covered as long as the name is written out somewhere in the crate.
