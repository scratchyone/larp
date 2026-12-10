# fuzz-diff: differential testing of larp translator revisions

`fuzz-diff` runs two builds of larp's shader translator on the same console programs and
reports, per program: whether each translates (and the error kind), whether the host interface
(`HostShader`, every field but the DXIL bytes) is equal, whether `dxv` accepts each DXIL, the
DXIL instruction counts, and whether the two translations **compute the same thing** when run
with full waves and thread groups on a CPU D3D12 device, over seeded, edge-biased inputs.

It needs no GPU and no game data: corpora are synthetic (the generator in this crate,
`fuzz-gen`, or the hand-written programs in `tools/demo`).

## How it works

```mermaid
flowchart LR
  C[corpus: containers + .meta] --> TO[fuzz-diff translate<br/>built at OLD rev] --> RO[run-old: .dxil .iface .status]
  C --> TN[fuzz-diff translate<br/>built at NEW rev] --> RN[run-new]
  C --> W[world: seed -> console state]
  RO & RN & W --> X[fuzz-diff.exe exec<br/>Wine + vkd3d-proton + lavapipe]
  X --> E[exec.tsv]
  RO & RN & E --> R[fuzz-diff report<br/>dxc -dumpbin counts, dxv] --> S[report.tsv, summary.md]
```

- **Per-revision translate.** Two larp revisions cannot link into one binary, so
  `tools/diff-revs.sh` makes a git worktree per revision, lays this crate over it (so any
  revision gets the same `fuzz-diff translate`), optionally applies a patch, builds, and
  translates the corpus. Each program gets `<name>.status` (`ok <ms>`, `err <kind> <ms> <msg>`,
  `panic <ms> <msg>`), `<name>.dxil` and `<name>.iface` (`diff/iface.rs`: `bind.*` lines the
  executor reads back, then the `{:#?}` of the `HostShader` without its DXIL, compared word for
  word). Translation settings are fixed and recorded in `config.txt`: host wave 32 (NVIDIA-like),
  view-title limit 1024, heap limit 2047.
- **World** (`diff/world.rs`, `diff/values.rs`). From the console program (its root layout and
  used-resource list) and a seed: root constants, and the bytes of every view of every table and
  every root view, keyed the way the console names them (`table0[2]`, `root3`). Words are
  edge-biased: about half are ±0, ±inf, quiet and signalling NaNs with payloads, denormals,
  2^24 neighbours, integer extremes, packed f16 specials; the rest small integers, moderate
  floats and random words. Each table entry's **view kind** comes from the program's own code:
  larp's resource tracker (`resource::track`) traces each descriptor to its table slot and the
  instruction that uses it decides raw / typed (format by channel count) / image (MIMG `dim`:
  1D, 2D, 3D, cube, 1D/2D arrays). `.meta` sidecars may add `dispatch=XxYxZ`,
  `buffer_bytes=`, `uav0_bytes=`, and `view=<root param>:<table byte>:<raw[:stride]|typed[:DXGI]|image:<dim>>`.
- **Plan**: the world laid out for one translation by larp's binding contract (module notes of
  `larp_shader::emit`): user data as root constants (a table's dword is its list's byte offset in
  `t252` times 8), the table lists in `t252` naming heap slots, the views in a shader-visible heap
  (SM 6.6 `ResourceDescriptorHeap`), `t253` shifts all zero, `t255` strides per slot, an empty
  title-memory directory `t254` with its fault list `u253`, root CBV/SRV/UAVs at their own buffers,
  `USER_GROUP_COARSE` as made. The root signature is larp's own (`emit::host::Host`).
- **Executor** (`diff/exec.rs`, a Windows build run under Wine): vkd3d-proton's D3D12 over Mesa's
  lavapipe. It dispatches the program, copies every writable buffer and image back, and compares
  old and new byte for byte. Each seed also runs the old translation twice: a program whose
  result depends on thread timing (racing stores) is reported `racy`, not blamed on a translation.
- **Report**: `dxc -dumpbin` instruction counts (lines of the function bodies), `dxv`, and a
  merged `report.tsv` + `summary.md`.

### Why this executor (evidence, 2026-12-10)

| option | result |
|---|---|
| Microsoft WARP (`d3d10warp.dll`, NuGet 1.0.23) under Wine | `D3D12Core.dll` (Agility 1.621) loads under Wine, but its `D3D12GetInterface` refuses the device factory (E_NOINTERFACE) and Wine's DXGI has no WARP adapter (`EnumWarpAdapter` E_NOTIMPL). Would need a reimplemented `d3d12.dll` loader and KMT adapter. Dropped. |
| dxil-spirv + own Vulkan host on lavapipe | Same DXIL→SPIR-V path as vkd3d-proton, but larp's binding model (directly indexed heaps, root descriptors) would have to be rebuilt by hand. vkd3d-proton already does it. |
| **Wine + vkd3d-proton 3.2 + lavapipe (Mesa 25.2.8)** | Works, and is the D3D12-on-Vulkan path Proton users run larp on. Needs one Mesa fix, below. |

**The lavapipe fix** (`tools/lavapipe-wide-waves.patch`, built by `tools/setup-box.sh`). Stock
lavapipe reports compute subgroups of `LP_NATIVE_VECTOR_WIDTH / 32` lanes (8 with AVX2), so a
translation that declares `WaveSize(32)` is refused. With `LP_NATIVE_VECTOR_WIDTH=1024` it reports
32 lanes, but llvmpipe still compiles compute shaders 16 lanes wide (`lp_state_cs.c` caps
`cs_type.length` at 16): lanes 16–31 of every wave silently run nothing. The patch lifts that cap
(and the texture-function caps) to 64 and `LP_MAX_VECTOR_WIDTH` to 1024 (exactly 32 lanes).
Measured dead ends: `LP_MAX_VECTOR_WIDTH` 2048 segfaults lavapipe on about half of the generated
programs (even ones that run at 8 lanes), and raising `LP_MIN_VECTOR_ALIGN` breaks texel fetches.
So waves of 64 do not run; the host wave is 32, as on NVIDIA.

Known-answer checks of the executor (synthetic, `tools/check_*.py`):
- `check_wave32.py` on `tools/demo/wave.s`: readfirstlane, ballot + popcount, DPP `row_shr:1`
  and `quad_perm`, `ds_swizzle` SWAP16, `mbcnt_lo`, readlane, over 64-thread groups (two waves of
  32), 4 seeds: 3108/3108 lane results right with the patch; 1990 wrong with stock lavapipe at
  1024 bits (lanes 16–31 never ran).
- `check_typed_image.py` on `tools/demo/typed_image.s`: typed buffer loads and 2D image loads,
  1344/1344 right.

## Use

One-time box setup (Ubuntu 24.04, about 5 minutes on 4 vCPUs):

```
crates/larp-shader-fuzz/tools/setup-box.sh ~/fuzzenv     # prints the env line below
export VKD3D=~/fuzzenv/vkd3d-proton-3.2 DXC=~/fuzzenv/dxc LVP_ICD=~/fuzzenv/mesa-inst/share/vulkan/icd.d/lvp_icd.x86_64.json
```

A run (old and new are any git revisions, each optionally `+<patch file>`):

```
crates/larp-shader-fuzz/tools/diff-revs.sh --old origin/stage2-v21.3-shaders-v2 \
  --new origin/gtasix/HOME-2975/integrate --corpus <dir of containers> --work /tmp/diff1 --seeds 4
```

`--work` gets `run-old/`, `run-new/`, `exec/` (`exec.tsv`, `report.tsv`, `summary.md`, and for
each differing program `diffs/<name>/s<seed>.<buffer>.{old,new}` with both outputs).
`SHARDS=n` sets the Wine processes (default: one per core); `EXEC_ARGS` passes more to `exec`.

The pieces by hand:

```
fuzz-diff translate <corpus> <out> [--wave 32|64] [--title-limit N] [--rev TEXT]
fuzz-diff.exe exec --corpus C --old A --new B --out DIR [--seeds N] [--dump DIR] [--oracle DIR] [--no-repeat] [--shard I/N]
fuzz-diff report --corpus C --old A --new B --exec DIR [--dxc PATH] [--dxv PATH]
fuzz-diff world --corpus C --out DIR [--seeds N]        # worlds for a third oracle
fuzz-diff mkcs <code.bin> <out> [--threads N] [--wave64] [--vgprs N] [--lds BYTES]
```

### Verdicts (`exec.tsv` `verdict`)

`same` (all seeds byte-equal) · `DIFFERS` (first difference: seed, buffer, byte, both words;
`diff_words` counts differing dwords over all seeds) · `racy` (old differs from itself) ·
`old-untranslated` / `new-untranslated` / `both-untranslated` · `pso-failed` · `run-error-*`.

### A third oracle (console semantics)

`fuzz-diff world` writes each world (`world.txt` + `<buffer>.in`); a console-semantics executor
(e.g. HOME-2982's GFX10 interpreter) runs the console program on it and writes `<buffer>.out` for
each writable buffer; `exec --oracle DIR` then compares both translations against it
(`oracle_old`, `oracle_new` columns). Format in `diff/oracle.rs`.

## Mutation test (2026-12-10, `tools/mutations/`)

Old = `stage2-v21.3-shaders-v2` (5d1486d3), new = the same plus one patch to `emit/lower.rs`:

| mutation | what it breaks | expected | result (demo corpus, 7 programs, 4 seeds) |
|---|---|---|---|
| `legacy-mul-plain` | `v_mul_legacy_f32` as a plain multiply (no 0·x = +0 rule) | caught | caught: `alu_float`, old `00000000` new `80000000` (−0), 16 words |
| `max-zero-sign` | sign of a zero result of `v_max/v_min` swapped | caught | caught: `alu_float` (1 word) and `f16` (8 words) |
| `legacy-mul-fabs-equivalent` | zero test as `FAbs(x) == 0`: an extra dx.op, same results | not flagged | same on all 7 (DXIL +1 instruction); a dx.op-hashing comparison could not call this equal |

All three runs: interfaces equal, dxv clean on both sides.

## Not covered yet

- Pixel, vertex and mesh programs are translated, interface-compared, dxv-checked and counted,
  but not executed (exec says `pso-failed`).
- Heap samplers are all point/clamp; title memory by address (`t254`) is empty, so such reads
  give zeros and fault records in `u253` (compared too).
- `interp.rs` (larp-shader's own single-thread interpreter) is not wired in: its API is
  `pub(crate)` in larp-shader, which this crate may not edit.
- `dxc -dumpbin` counts are lines in function bodies (each a DXIL instruction or call), not
  weighted.
