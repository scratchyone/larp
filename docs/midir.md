# larp-midir: a NIR-style mid-level IR for translated shaders

Status: research prototype (HOME-2949). It's opt-in. Nothing in the game's
translation path calls it. It is the "mid-level typed SSA IR" item of
`docs/optimizing-compiler-architecture.md` (roadmap §3), built as a crate of
its own (`crates/larp-midir`).

## Where it sits

```mermaid
flowchart LR
  G[GFX10 code] --> IR[ir.rs<br/>machine SSA] --> S[structure.rs<br/>lane form] --> L[lower.rs<br/>DXIL module, per lane]
  L --> C[bitcode::opt<br/>today's clean-up]
  C -->|midir bridge| LIFT[lift]
  LIFT --> ST[structurize<br/>If / Loop / Break / Continue / Return]
  ST --> P[passes<br/>fold · number · dead · remat · sink]
  P --> ID[idioms + uniformity<br/>annotations]
  P --> V[vector recovery<br/>vec2/3/4]
  V -->|scalarize, SSA| DX[DXIL module<br/>back through the bridge]
  V -->|SSA, merges| SPV[SPIR-V 1.6<br/>larp-spirv builder]
```

The lift starts from the module that larp-shader's lowering and clean-up
made. That module is the GFX10 program as one lane runs it, with every
instruction's exact semantics spelled out in DXIL operations (EXEC handling,
`v_mul_legacy` zero guards, the descriptor and page-table reads). Lifting
there, not from `ir.rs`, means three things:

- the memory model and the semantics are the production translator's, so
  instruction and register numbers compare like for like;
- the result can be checked against the production module on larp-shader's
  own CPU interpreter (`interp.rs`);
- the existing 40 passes still run first, as the roadmap says ("the
  existing `bitcode::opt` passes keep running on DXIL until each one is
  lifted").

### The bridge (`larp-shader`, feature `midir`)

`emit::midir_bridge` (`emit/bitcode/bridge.rs`):

- `Snapshot`: `main` as plain data (types, constants, globals, functions,
  instructions, blocks).
- `replace_code`, `intern_type`, `intern_const`, `intern_func`: put
  rewritten code back.
- `record(seed, limit, narrow)`: one interpreter run (`interp.rs`, which
  the feature now compiles outside tests too).
- `verify()`: the structural verifier.
- `peak_live()`: `Liveness`.
- `Hook` / `with_hook`: runs on the module before and after the clean-up,
  only on a thread that installed one.

Without a hook, translation takes the same path and produces the same bytes. The
corpus census in the report checks this. **The edits do change
`larp_shader::sources()`, so every kept translation's key changes once, even
with the feature off.** That is why this lives on a research branch.

## The IR (`ir.rs`)

- **Values:** `Ty { base, lanes }` is a bridge scalar type with a vector
  width of 1 to 4. Operands are `Arg::{I, C, X}`: an instruction, a
  constant, or a global or function.
- **Operations:** LLVM's binary, cast, compare, select, field, GEP, load,
  store and atomics, all lane-wise on vectors.
- **Intrinsics:** `Call { op: DxOp, .. }`, with `dx.op` intrinsics as an
  enum (`FMad`, `Ubfe`, `RawBufferLoad`, `WaveReadLaneFirst`, ...) rather
  than by name. `DxOp::elementwise` says which ones a vector form is the same
  calls side by side.
- **Vectors:** `Pack`, `Lane`.
- **Variables:** `VarGet` / `VarSet`, for values a region boundary carries.
- **Control flow:** a tree of `Node::{Code, If, Loop, Break, Continue,
  Return}`. There are no gotos and no block graph.

## Structuring (`structurize.rs`)

It works one loop body at a time, as a graph without cycles: nested loops are
collapsed into their headers, and back edges, exits and returns point at a
sink.

- **Branches:** a branch whose arms own every block up to its
  post-dominator becomes an `If`. An arm that only jumps becomes an
  `If { break }`, and the other arm goes on at the same level.
- **Loops:** a loop is a `Loop` whose exits are `break`s. An empty block
  that only returns is a `Return` wherever it's reached. That shape is the
  lowering's shared abort block, which every `LOOP_LIMIT` exit goes to.
- **Joins:** a join is a block that the branch immediately dominates and
  that two arms (or a loop's several exits) both reach before the
  post-dominator. Each join gets one boolean flag. The edges into it set the
  flag, and the join's region runs once after the `If` under `if (flag)`.
  Only joins are flagged, so dominance is kept and no value leaves SSA for
  it.
- **Phis:** phis become variables written on their edges.
- **DXIL vs SPIR-V:** DXIL lowering turns a flag write into a direct branch
  to the join ("goto" lowering), so the round trip adds nothing. SPIR-V
  keeps the flag, because it needs structure.

On the 20 hottest programs (6,757 blocks) this gives 3,697 `If`s, 218
loops, 74 joins and no loop with two exit targets. Every block is emitted
exactly once (checked).

## Passes (`passes.rs`)

| Pass | What it does |
|---|---|
| `fold` | Integer constants and identities at the value's width, plus `(x + c1) + c2`. Floats are never folded. |
| `number` | Value numbering scoped by the tree. Commutative integer operations are put in one order first. |
| `dead` | Removes values with no effect that nothing reads. |
| `remat` | A value made by one cheap operation from one other value and constants (`base + 432`, `x << 4`, a compare with a constant) is computed again next to each group of its uses. |
| `sink` | Moves operations without effects into the one `If` arm that uses them, otherwise to just before the first use. **Off by default:** on one corpus program (`20ed134d`) it changes the value one lane read receives in 1 of 12 interpreter runs. The cause isn't found yet, and the measured gain was −0.2% peak. |

`remat` is the inverse of hoisting. The clean-up's LICM and hoisting leave
dozens of `base + k` values live at once. For example, `915ed81e` keeps 25
`add %44, k` live across its raymarch loop.

Every pass is exact: integers wrap at their width, and floats are never
re-associated, folded or reordered.

`Mode::Size` runs `fold`, `number`, `dead` and `vector`. `Mode::Pressure` adds `remat`.
`Mode::Auto` keeps `Pressure` where it lowers the peak by at least 3% for at
most 6% more instructions.

## Vector recovery (`vector.rs`)

This is superword-level parallelism inside each straight-line region.

- **Top-down:** isomorphic operations whose operands are lanes of the same
  vectors are grouped. The sources are the fields of a load, sample or
  constant-buffer row, or the lanes of an earlier vector operation.
- **Bottom-up:** isomorphic operations that feed one store's texel are
  grouped, with their operands packed, recursively.
- **Undoing it:** a vector operation is exactly its lanes side by side, so
  `scalarize` puts every lane back as the scalar operation it was, in place.
  The DXIL lowering does this. A unit test and the interpreter check it.

## Idioms and uniformity (`idiom.rs`)

These are recognised as annotations. The operations stay the console's, so
no bit changes:

- dot products (2, 3, 4) as `FMad` or `fadd` chains, and the rows of a
  matrix-vector product (dots that share one operand vector);
- normalize, cross-product lanes, lerp `FMad(t, b - a, a)`, clamp
  `min(max())`, saturate;
- bit-field extract and insert (native, and the `(x >> k) & m` and
  `(x & ~m) | ((y << k) & m)` shapes);
- buffer addresses `base + (i << k) + off`;
- f16 unpack and pack pairs.

Uniformity marks values that are the same in every lane: constants, group
ids, constant-buffer rows, handles, broadcast lane reads, and what is
computed from those alone. A variable counts only when no write of it sits
under a lane-varying branch.

Wave reads of uniform values are counted, not removed. The interpreter
models them as lane exchanges, so it can't check that removing them is
exact.

## SPIR-V (`spirv.rs`)

SPIR-V 1.6 for Vulkan 1.3, through `larp-spirv`'s builder.

- **Control flow:** an `If` is a selection construct and a `Loop` is a loop
  construct with its own continue block. Unreachable merge blocks are kept
  as `OpUnreachable`.
- **Values:** SSA phis. Vector operations stay vectors, and a pack of one
  vector's lanes is that vector or an `OpVectorShuffle`.
- **Resources:** they keep the D3D12 model that the DXIL names, in the
  vkd3d-proton heap layout:
  - set 0 is runtime arrays per descriptor type, indexed by heap slot, and
    set 1 is the sampler heap;
  - a binding the DXIL names directly becomes set `2 + space`, binding
    `class * 256 + register`;
  - raw buffers are `uint[]` storage buffers, typed buffers are texel
    buffers, and constant buffers are `uvec4[4096]` blocks.
- **Approximate operations:** three kinds are counted as approximations.
  `legacyF16ToF32` and `legacyF32ToF16` go through Unpack/PackHalf2x16,
  and `FMad` becomes `Fma`. DXIL lets `mad` fuse, while SPIR-V's `Fma`
  always fuses.
- **Not executed:** nothing here has run on a GPU. Only `spirv-val` checks
  the output.

## How to run

```sh
cargo build --release -p larp-midir --examples
# per program: today vs Size vs Pressure vs Auto, interpreter equality, SPIR-V, larp-spirv
target/release/examples/bench created-shaders.bin out 915ed81e 8bbcbda6 ...
target/release/examples/bench created-shaders.bin out cs            # every compute program
SEEDS=4 NOWRITE=1 target/release/examples/bench created-shaders.bin out every:8
spirv-val --target-env vulkan1.3 out/<hash>.midir-vector.spv
dxv out/<hash>.midir.dxil
```

`LARP_MIDIR_PASSES=fold,number,dead,remat,sink,vector` (or `none`) picks the
passes.

## What it does not do yet

- **Instruction count:** it doesn't lower the DXIL instruction count. After
  today's clean-up, the exact scalar redundancy left is close to none. The
  biggest remaining shape is the `v_mul_legacy` guard
  (`select(a == 0 || b == 0, +0, a * b)`, about 8,000 in the top 20). It
  can't be shortened without facts about its operands that larp-shader
  doesn't have: a nonzero, a finite value, or a sign.
- **Lowering from MidIR:** the translator doesn't lower from it yet. The
  lift is from the lowered DXIL, so the memory lowering is still
  `lower.rs`'s.
- **SPIR-V instruction count:** it doesn't make SPIR-V smaller through
  vectors. Scalar consumers still extract lanes, so vector and scalar SPIR-V
  come out about the same size.
