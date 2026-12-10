# The shader translator's optimizing compiler: architecture and roadmap

Status: RFC. The first stage (the pass manager, the analysis cache, the
pass registry and the verifier) is in `crates/larp-shader/src/emit/bitcode/compiler/`.
Everything under [Roadmap](#roadmap) is a proposal.

## Where the clean-up stood

The translator lowers each GFX10 program through a one-to-one SSA form of
the machine code (`ir.rs`, decision 0003) straight into a DXIL module
(`emit/bitcode.rs`): one function, `main`, whose blocks hold phis, a body
and a terminator, over a flat instruction arena indexed by `u32`. The
module is SSA from the start. Values are `V::{Global, Func, Const, Inst}`.
Instructions that leave their block stay in the arena; the writer
(`Module::write`) only writes the blocks reached from the entry and the
phis something reads. That is the IR every clean-up pass works on.

The clean-up (`emit/bitcode/opt.rs`, about 16,000 lines, plus
`opt/{guarded_facts,mesh_pso,msps}.rs`) was one function,
`Module::optimise(passes: u32)`. It was a hand-written sequence of about
40 calls with fix-point loops, gated by a 32-bit mask (`LARP_SHADER_OPT`).
That shape caused four problems:

1. **Bits collide.** Every new pass took "the next bit". Five parallel
   branches each took bit 25 (`FINITE_SRC`, `WIDEN_LOADS`, `MESH_COUNTS`,
   `PAGES`, `BARRIER_FENCES`), and root-CBV took 26. Nothing caught it until
   a merge.
2. **Every pass recomputes its analyses.** `dominator_tree()` is called
   from 11 places and recomputed each time, and `reached()` from 8. Three
   copies of Cooper-Harvey-Kennedy existed (`opt.rs`, `bitcode.rs`'s
   `analyze`, and the test-only dominance check). Each pass also rebuilt its
   own predecessor lists and use counts.
3. **No structural check.** A pass that breaks SSA dominance or leaves a
   phi without an edge shows up as a `dxil.dll` rejection, or as a driver
   crash, far from the pass that caused it.
4. **No place for analyses that real optimizations need.** These are
   post-dominance (for CFG structurization), loops (for LICM and
   occupancy), uniformity (for scalarization and wave-op elimination) and
   liveness/pressure (for VGPR-driven rematerialization and occupancy).

### Invariants the translator relies on (kept by the new core)

- `main` is block 0 and is entered once. Blocks are written in reverse
  postorder. Unreached blocks are emptied, not removed, so block indices
  are stable.
- Phis are at the top of `Block::phis`. An entry names a reached
  predecessor, once per edge.
- Every pass is exact. The module computes the same values and has the same
  effects for every input. The interpreter (`interp.rs`) and the
  differential tests depend on this.
- `preserve_fp_contraction` (e0f6d2a) keeps `fmul + fadd` unfused where
  `SV_Position` or depth is written. `CS_HOT` is bit 21 and `MESH_PSO_OPT` is
  bit 22. The registry pins both (see `every_switch_has_one_bit_and_one_name`).
- `LARP_SHADER_OPT`'s value is part of the shader cache key (`larp-gpu`'s
  `shader_cache::build` and `pipeline::manifest`). They hash
  `emit::shader_opt()`, which now also folds in `LARP_SHADER_PASSES`.

## The core (shipped)

```mermaid
flowchart LR
  L[lowering<br/>lower.rs] --> M[(Module<br/>SSA, one function)]
  M --> PM[PassManager::run]
  PM -->|steps| S1[front<br/>16 steps + fix-point rounds]
  PM -->|step| S2[wave-barriers]
  PM -->|step| S3[dead]
  PM -->|step| S4[mesh-pso-tail / cs-sink]
  PM -->|step| S5[ms-ps-remat]
  PM -->|opt-in| S6[midir-pressure<br/>LARP_OPT_MIDIR_PRESSURE]
  AC[(AnalysisCache<br/>Cfg · DomTree · PostDomTree<br/>LoopInfo · DefUse<br/>Uniformity · Liveness)] <-->|get / invalidate| PM
  V[verify_module] -. LARP_SHADER_VERIFY / tests .-> PM
  PM --> W[Module::write<br/>DXIL bitcode]
```

### `AnalysisCache` (`compiler/analysis.rs`)

| Analysis | Depends on | What it gives |
|---|---|---|
| `Cfg` | edges | predecessors per edge (all blocks), reachability, in-edge counts |
| `DomTree` | edges | reverse postorder, `idom`, children, reached predecessors (CHK; the one copy `opt.rs` now uses too) |
| `PostDomTree` | edges | `ipdom` over a virtual exit joining every `ret`; `usize::MAX` for blocks that never return |
| `LoopInfo` | edges | natural loops: header, blocks, latches, exit edges, parent, depth |
| `DefUse` | edges + values | users per instruction (compressed sparse rows, one entry per operand), use counts, defining block |
| `Uniformity` | edges + values | divergent values and branches: lane-varying sources, sync dependence at blocks a divergent branch reaches, temporal divergence out of loops with a divergent exit |
| `Liveness` | edges + values | exact SSA live-in and live-out bit sets (phi operands live at the end of their edge), most values and 32-bit registers live at once, per block and overall |

Analyses are computed on first request and shared as `Rc<T>`, so a pass
can hold one while it mutates the module. A step returns
`Outcome { changed, kept: Preserved::{All, Cfg, Nothing} }`. The cache
drops exactly what depends on what changed. In debug builds the cache
fingerprints the edges (and the values, for value analyses) whenever it
hands out a kept analysis. A pass that reports `Preserved::Cfg` and then
rewires a branch panics right there, not three passes later.

`Uniformity` is conservative. A phi is divergent at any block reachable
from a divergent branch, not only at the join. Wave reads of uniform
values are uniform, as in LLVM's `UniformityAnalysis`. No shipped pass
reads `PostDomTree`, `LoopInfo`, `Uniformity` or `Liveness` yet. They are
here, with tests, for the passes below.

### `PassManager` (`compiler/manager.rs`)

The pipeline is a static list of `Step { name, switches, enabled, run }`.
`run` is a `Run`: one `Pass`, a nested list of `Steps`, or a `Fixpoint`
(its steps in order, again while any changed the module, at most
`rounds(switches)` times).
`Module::optimise(passes)` is `PassManager::new(passes).run(self)`, so no
call site changes: `Shader::finish` and the ~100 tests that call
`optimise` with a mask work as before.

Ported steps take their analyses from the cache:

- `wave-barriers`: TGSM-barrier elimination reads `Cfg::preds`, then
  adjacent barriers merge. Edges kept.
- `dead`: dead-code elimination reads `Cfg::reached`. Edges kept.
- `cs-sink`: `CS_HOT`'s cold-branch sinking reads `DomTree`, the in-edge
  counts and `DefUse::use_count`. Edges kept.

In a `CS_HOT` compute program, those three steps compute the graph and the
tree once between them. Before, each built its own.

The front (`compiler/front.rs`) is no longer one legacy step. Every pass
before the barrier clean-up is its own registered step, in the order and
under the switches the old `optimise_front` block ran them:

| Step | Switches | What it runs |
|---|---|---|
| `mesh-pso-head` | `mesh-pso-opt` | packed i64 compares, zombie waterfall loops, `licm` |
| `rounds` (fix-point, 6 rounds with `cfg`+`fold`, else 4) | fold, reuse, facts, loads, fixed, hoist | `merge` → `mesh-pso-narrow` → `hoist` → `retype` → `prune` → `simplify-cfg` |
| `coalesce` | `coalesce` | wide raw loads, then `merge` |
| `wrap`, `wrap-rounds` (fix-point, 4) | `wrap` + `fold` | `unwrap_shifted`, then `merge` → `prune` |
| `forward-loads`, `uniform-reads` | `cs-hot` / `ms-ps-uniform` | overlapping raw loads forwarded, uniform lane reads dropped |
| `finite-mul` | `finite-mul` | legacy-multiply guards |
| `retype-tail` | `bitcast-carriers` / `mincut-retype` | raw-load and carrier retyping, the legacy multiplies it opens up, native bitfield extracts |
| `fuse-dxil-ops` | `guarded-fuse` | native DXIL fusion |
| `ms-ps-hoist` | `ms-ps-hot` + `hoist` | hoisting with helper lanes pure |
| `forward-loads`, `uniform-reads` (again) | as above | as above |
| `mesh-pso-post` | `mesh-pso-opt` | anticipable SRV loads, `licm`, `simplify_cfg`, `coalesce` |
| `countbits` | `cs-hot` + `bit-alg` | `countbits(x) == 0` as `x == 0` |

The front steps keep the cache themselves. Each transform runs through one
helper that compares the blocks' edges before and after. When they match it
keeps the control-flow analyses (`Cfg`, `DomTree`, `PostDomTree`,
`LoopInfo`) and drops the per-value ones. When they differ it drops
everything. The comparison is exact, not a hash, and is O(blocks). The
dead-code sweeps between transforms read `Cfg::reached` from the cache
instead of walking the graph again. The steps then report
`Outcome::tracked`. That way the analyses a front step leaves valid reach
`wave-barriers`, `dead` and `cs-sink` without being recomputed. The
switch-name check (`the_pipeline_steps_answer_to_registered_switches`) walks
into the nested steps.

`mesh-pso-tail` and `ms-ps-remat` are still the old code, run as it was,
keeping nothing.

**Opt-in steps.** After the standard pipeline, `OPT_IN` holds steps that no
`LARP_SHADER_OPT` bit turns on. Each one answers to an environment switch
listed in `larp_shader::SWITCHES`, so the shader cache keys on it. The only
one so far is `midir-pressure`. With `LARP_OPT_MIDIR_PRESSURE=1` it runs
the mid-level IR's Pressure mode (`crates/larp-midir`, `docs/midir.md`) on
compute programs.

- larp-shader can't depend on larp-midir, because larp-midir depends on
  larp-shader. So the pass comes in through the `midir` bridge:
  `larp_midir::install()` registers it with `bridge::register_pressure`,
  and larp-gpu calls `install` where it sets the host's NVIDIA flags.
- A program that never calls `install` gets one warning and no change.
- A program the mid-level IR refuses (or panics on) keeps the code it came
  with.
- The step runs where HOME-2949's measurement hook ran, after the whole
  clean-up. Its output is byte-identical to that hook's Pressure-mode DXIL
  on the top 20.

The output is byte-identical to the monolithic `optimise` on the real
corpus (see the PR for the census numbers). Porting a pass means three
things. Give it an `_in` form that takes its analyses. Register a step.
Prove identity with the corpus census and `verify_pass`.

### Pass registry (`compiler/registry.rs`)

Every switch has a name, its legacy bit and a stage (module pass or
lowering choice). Two `const` assertions run when the crate compiles. They
reject two entries sharing a bit or a name. They also reject a bit of
`opt::ALL` or `opt::MODULE` that no entry names. `FREE_BIT` is the bit the
next pass takes. Two branches that both add a pass at `FREE_BIT` now fail
to compile at the merge, not at run time.

`LARP_SHADER_PASSES` edits the mask by name: `-hoist,-cfg` or
`none,+dead,+fold`. Its effect goes into the shader cache key through
`shader_opt()`. It is also listed in `larp_shader::SWITCHES`.

### Verifier (`compiler/verify.rs`) and `verify_pass` (`compiler/differential.rs`)

`verify_module` checks only what the writer writes: reached blocks and
read phis. It checks that:

- every block ends, and every branch goes to a block that exists;
- each phi's incoming blocks are the reached predecessors, once per edge,
  and two entries from the same block carry the same value;
- every operand is made in a dominating block or earlier in its own block
  (SSA dominance), and phi operands at the end of their edge;
- operand types are right: binary operations and selects agree, a compare
  gives `i1` and its predicate kind matches its operands, casts change
  width the right way, and calls match the callee's signature.

With `diagnostics`, `LARP_SHADER_VERIFY=1` runs it on the lowering's
output and after every step, and panics with the step's name and switches.

`verify_pass("cs-hot", &module)` is the one-line test helper:

1. It verifies the input.
2. It runs the named switches through the real pipeline, verifying after
   each step.
3. It runs the module before and after on the CPU interpreter over 32
   seeds × 3 input widths (full, 8-bit, 2-bit, so that branches on small
   values go both ways). It compares effects, lane exchanges and new
   divisions by zero (`cfg_tests::same_effects`).

`verify_pass_on_shader` also builds the whole container with and without
the passes and puts both through `dxil.dll`'s validator on Windows.

## Roadmap

These are ordered by what each unlocks. Each one ports onto the core above
and lands behind its own registered switch. Each one proves itself with
`verify_pass`, a corpus census (byte-identical when the switch is off), and
Wine/Windows tests.

### 1. Widen the switch space

Only 7 of the 32 bits are left (`FREE_BIT` is bit 25). Two options:

- Move `shader_opt()` to `u64`. The cache keys hash its bytes, so they
  change once.
- Better: let new passes be registry-only. They get a name with no
  `LARP_SHADER_OPT` bit, and the cache key hashes the sorted list of enabled
  names.

The collisions above (`FINITE_SRC`, `WIDEN_LOADS`, `MESH_COUNTS`, `PAGES`,
`BARRIER_FENCES` at bit 25; root-CBV at 26) should be resolved by
registering each one when it is rebased onto this branch.

### 2. Port the front, one pass at a time

Done: the front is a list of registered steps, with the rounds as a
`Run::Fixpoint` (see "PassManager" above). What is left:

- `merge` and `hoist` each compute `dominator_tree()` every round. If
  `merge` keeps the edges (it rewrites operands and conditions; `prune` and
  `simplify_cfg` change edges), `hoist` can reuse its tree. That needs a
  measurement first.
- Replace the per-pass `effects()` vectors and `reached()` walks with
  cache entries.

### 3. Mid-level typed SSA IR (NIR-style)

A prototype is in `crates/larp-midir` (`docs/midir.md`): it lifts the
lowered module through a feature-gated bridge, structures it, and lowers it
to DXIL and SPIR-V.

The DXIL module is the wrong level for several passes. Types are DXIL's.
Everything is a `dx.op` call identified by name, so pattern matching goes
through function-name strings. Handles and resource access are opaque. The
proposal is a mid-level IR between `ir.rs` (machine SSA) and the DXIL
`Module`:

- Typed values with explicit bit size and vector width, and intrinsics as
  an enum (not call names): `LoadBuffer { view, offset, width }`,
  `WaveRead { lane }`, `Barrier { scope }`, and so on.
- Structured control flow kept from the lowering: `if`, `loop`,
  `break`/`continue` regions, the way NIR keeps them. Then CFG recovery
  stops being a pass over unstructured blocks.
- One lowering from it to DXIL (today's `emit` builders). The existing
  `bitcode::opt` passes keep running on DXIL until each one is lifted.

The analysis cache and pass manager are written over a `Module` trait
surface (blocks, phis, operands, terminators). Lifting them to the
mid-level IR is mechanical.

### 4. Passes the core is for

- **CFG recovery/structurization.** Use `PostDomTree` plus `LoopInfo` to
  rebuild if/else and loop regions for dxil-spirv's structurizer. Today
  `single_latches` patches only the shapes known to hang it.
- **FP16 auto-narrowing.** Use `DefUse` plus `Uniformity` to narrow `f32`
  chains whose inputs come from `half` sources and whose outputs are packed
  to 16 bits back to native `half` (`NATIVE_16BIT`). Exactness comes from
  interval analysis, and `verify_pass` checks it.
- **Root-CBV constant views** (HOME-2894's `LARP_OPT_ROOT_CBV`). Rebase it
  as a registered lowering switch, with a module pass that uses `Uniformity`
  to prove which table reads are wave-uniform at fixed rows.
- **Flat-VA.** Fold the page-table address translation (`SLOT_MEMORY`
  reads, `CS_HOT`'s page-table GVN) with `DefUse` plus loop-invariant
  hoisting over `LoopInfo`. It is one pass, not three special cases.
- **Blackwell occupancy.** Use `Liveness::max_dwords` as the VGPR proxy to
  drive rematerialization (generalizing `MS_PS_REMAT` to compute) and to
  sink live ranges until pressure is under the occupancy cliff for the
  wave size. `verify_pass` checks the result, and pressure is reported
  before and after in diagnostics builds.

### 5. Tooling

- A `larp-shader` census mode that prints per-step time and change counts
  from `Report`, to find the passes worth porting first.
- `verify_pass` over the `.ll` corpus (`hoist_tests::corpus`), for every
  registered switch, in CI on Windows.
