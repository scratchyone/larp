# rdna2-diff: level-C differential harness for rdna2-sem

Checks larp's *current* translation of each RDNA2 (GFX10) instruction against
`rdna2-sem`'s concrete reading, bit for bit, on synthetic programs only.

```
synthetic GFX10 CS (per-lane 64-byte records: buffer_load → op → buffer_store)
   │                                          │
   ▼                                          ▼
larp_shader::emit::harness::translate     rdna2-sem reference
(the real `emit` path, with retries;      (a) lane op on the operands (`ops::all()`), or
 the module it serialized is kept)        (b) --wave: the same machine code in
   │                                          `rdna2_sem::wave::run_ext`
   ▼                                          │
exact DXIL executor                           │
(`emit/bitcode/exec.rs`, feature harness)     │
   │                                          │
   └──────────────► compare ◄─────────────────┘
                       │
         Match / Host(knobs) / NanPayload / Approx / Unexplained
```

Run: `cargo run --release -p rdna2-diff -- [--random N] [--seed S] [--examples K] [--wave] [--shard k/n] [op...]`.
`--bin dpp` runs the DPP16/DPP8 EXEC-inactive-source matrix; `--bin dump <op>` prints a
translated module.

## Programs

Every op is generated in each form it has: e32 (VOP1/VOP2/VOPC) and e64 (VOP3/VOP3b/VOP3P),
at wave32 and wave64, and SALU (SOP1/SOP2/SOPC) with one case per run (SCC in from
`s_cmp_lg_u32`, SCC out through `s_cselect_b32`). Register use: sources v1/v3/v5
(pairs for 64-bit), VCC from record dword 6, result v8/v9, VCC bit stored through
`v_cndmask_b32`, then a marker. 16-bit sources carry noise in the register's high half.
Every encoded word is decoded back with larp's own decoder before use.

Inputs: edge values per type (±0, denormals, min normal, 1, ±inf, qNaN/sNaN with payloads,
2^24/2^31/2^32, …), every combination up to 50 000, then N random (raw bits, near-binade
floats, edges).

## The executor and its host model

`interp.rs` (the clean-up's test interpreter) hashes every `dx.op` call so that two modules
can be compared; it is not a semantics. `exec.rs` is a separate executor over the same
`Module`: LLVM's integer and float instructions as LLVM defines them (IEEE binary16/32/64,
round to nearest even), every `dx.op` the translations use as DXIL.rst defines it, lanes of a
host wave run in lockstep for wave/quad operations, raw buffers and the heap/table views the
translation reaches. Where DXIL leaves a choice to the implementation, `HostModel` has a knob:

| knob | DXIL says | default guess (`NV_GUESS`, unverified) |
|---|---|---|
| f32 denormals | `fp32-denorm-mode` absent = "any": flush or keep | flush (in and out) |
| f32 flush tininess | not specified | after rounding |
| f16/f64 denormals | must be kept | kept (not searched) |
| NaN bits | never specified | canonical 0x7fffffff / 0x7fff |
| `FMad` | may be fused or not | fused |
| `FMax`/`FMin` of ±0 | not specified | -0 < +0 |
| `LegacyF32ToF16` rounding | toward zero (D3D) | toward zero |
| f32 `fdiv`, `Sqrt`, `Rsqrt`, `Exp`, `Log`, `Sin`, `Cos`, `Frc` | error bounds only | correctly rounded, counted **approximate** |

A case that differs under `NV_GUESS` is re-run under the other models (nearest first). Equal
under one: **Host(knobs)**. Differs only in a NaN's payload: **NanPayload**. An approximate
operation decided it: **Approx** (compare with the op's error axioms, not bits).
Otherwise **Unexplained**: a semantics bug or a larp deviation, triaged by hand.
"needs f32 FTZ" counts matching cases that would differ if the host kept f32 denormals.

## Choosing the CPU executor

| option | what it can tell | what it cannot |
|---|---|---|
| **exec.rs over larp's Module (chosen)** | exact LLVM/DXIL meaning of the translation, every host-defined choice enumerated, ≈60k lane-cases/s/core, lockstep waves | the bitcode writer (the module before serialization is run), NVIDIA's own compiler rewrites (contraction, approximate divide) and its MUFU/denormal/NaN behaviour |
| extend interp.rs | same Module | its contract is hash-equivalence for the clean-up's tests; making it exact would change what those tests check |
| dxil-spirv + Mesa lavapipe (boat) | the serialized bytes through an independent DXIL front end and a real LLVM JIT | x86/llvmpipe NaN rules (first operand, default 0xffc00000), FTZ via MXCSR after rounding, llvmpipe's own transcendental approximations; root-signature/heap mapping must be rebuilt (vkd3d-proton does it); none of it is NVIDIA |
| vkd3d-proton + lavapipe under Wine | larp's own D3D12 host test path unchanged (`buffer_tests::gpu`) | as above, at the cost of a Wine + Vulkan stack on boat |
| WARP | Microsoft's D3D12 reading of the bytes | Windows only (windy's CPU is off limits) |

None of the CPU options says what NVIDIA does; only the GPU batch below does.

## GPU batch (designed, not run; GPU time only via HOME-2982 → Captain Neon)

One headless D3D12 compute exe, no window or swapchain, built on boat with `cargo xwin`
from `buffer_tests::gpu`'s pattern (`emit::host::Host::compute_pipeline`):

1. Inputs (made on boat by `rdna2-diff --emit-gpu-batch`, to add): for each (op, form) whose
   CPU result is Host/NanPayload/Approx, the translated container and the input records of
   those cases (synthetic values only; no title data).
2. On the GPU: one pipeline and one dispatch per container (64 threads × ⌈cases/64⌉ groups
   through `SV_GroupID`), UAV readback, results written next to the inputs.
3. Back on boat: the executor's knob that reproduces the GPU's bits, per knob. Expected size:
   ~300 containers, < 50 MB of records, pipeline creation ~2-5 ms each, dispatches µs: well
   under a minute of GPU time, run when Rachel's larp.exe is not running.

What it settles: f32 FTZ under "any" (and tininess), canonical NaN bits, `FMad` fusion,
min/max ±0 order, f32→f16 rounding, f32 divide and MUFU values (for the trans axioms), wave
reads of DXIL-inactive lanes.
