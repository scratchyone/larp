# larp-shader-fuzz

Synthetic console (GFX10 / RDNA2) shader programs for testing larp's shader translator, plus the tools to measure and compare translations. No title code or data lives here. Every program is generated, and the only thing that can come from a title is a **profile**: counts measured on the user's own dump, on the user's own machine.

## Pieces

| Module / bin | What it does |
|---|---|
| `profile` + `fuzz-profile <created-shaders.bin\|dir> <out.profile>` | Counts per stage: opcodes, encodings, operand kinds, VOP3/VOP3P modifiers, SDWA/DPP forms, memory patterns (SMEM, MUBUF/MTBUF addressing and formats, MIMG dims/dmask/flags, DS, global), EXEC writes, branch kinds, loop count/depth, block count, program size, root layout and used descriptors, stage I/O (PS inputs, CS group sizes, mesh limits), and opcode-class bigrams. The output is text: `key<TAB>count`. |
| `synth` (`compute`, `graphics`, `mesh`) | The generator. It produces random but valid programs for CS (wave32/64, LDS), PS (interpolation, WQM, quad ops, MRT exports), VS (attribute inputs, pos/param exports) and MS (NGG GS_ALLOC_REQ, guarded vertex/primitive exports). Programs follow a profile's weights, or generic ones with `-`. |
| `synth::asm` | A small assembler. Opcode numbers come from larp's own (Mesa-derived) tables, operand shapes are learned by decoding probes with larp's decoder, and it resolves labels, branches and `s_getpc` distances. |
| `encode` (HOME-3017) | A full encoder for all 1,542 GFX10 opcodes. Each encoding is round-tripped through larp's decoder and cross-checked against LLVM 18 (gfx1030). |
| `container` (HOME-3018) | Writes a `NativeProgram` as a complete console DXBC container that `emit::translate` accepts. A `larpfuzz` salt keeps title hash rules from firing. |
| `check` | Runs larp's verdict either through the whole container path (`translate_container`) or stage by stage (`translate_native`). |
| `fuzz-gen <profile\|-> <count> <first seed> [out dir]` | Generates programs, translates each one, and prints the verdicts, opcode coverage against the profile, and the corpus-vs-suite mix per statistic. With an out dir it writes `<stage>-<seed>.dxbc` plus a `.meta` sidecar describing the world the program needs (dispatch, descriptor views, buffer sizes, what to compare). Set the stage with `FUZZ_STAGE=cs\|ps\|vs\|ms` and exclude opcodes with `FUZZ_AVOID=a,b`. `FUZZ_PRINT=<seed>` prints SP3 text and the refusal. |
| `fuzz-census <containers> <out.tsv>` | larp's verdict on every real compute program, tallied by reason (counts only). |
| `fuzz-rewrite <created-shaders.bin>` | Re-writes each real container's programs with `container::write` and compares the translations (counts only). |
| `fuzz-dis`, `fuzz-grep` | Local debugging aids. **They print code. Never run them on title data anywhere shared.** |

## Validity rules the generator keeps

- Every register a program reads is written first, in a prologue.
- Lane masks (VOPC results, carries) live in their own SGPRs and are read only as masks. EXEC is saved and restored around every region.
- Loops are bounded: per-lane trip counts of 1–8, uniform trip counts of 1–6, and waterfall loops that drop one index per round.
- Descriptors are loaded from root tables exactly as the `used` list declares them. A program uses one image dimension per descriptor.
- Every memory access stays inside the bounds written to `.meta`.
- **Outputs are deterministic within one dispatched group.** Stores and atomics go to each invocation's own slots. LDS is used only where every lane runs, as own-slot writes, a barrier, any reads, then a barrier. Atomic return values go to a sink VGPR that no output reads.
- Each invocation stores every pool VGPR and SGPR value to UAV 0 at `(k*4096 + id)*4`, so any difference between two translations shows up as a byte difference.

## Running against a translator change

1. Generate a suite with `fuzz-gen - 1000 1 out/`. The suite is fully determined by the commit, the profile and the seeds. With a profile it follows the user's mix, but the programs themselves are still synthetic.
2. Run the differential harness (HOME-3019, `fuzz-diff`) with the old and new translator revs over `out/`.
