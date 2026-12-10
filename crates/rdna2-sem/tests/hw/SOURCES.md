# Hardware-measured RDNA2 vectors: sources, licences, provenance

Every row under `tests/hw/*.tsv` is a fact: the word an AMD RDNA2 GPU returned for one instruction on given
inputs, as published by the project named in its `ref` column. Only the measured inputs, settings and outputs
are recorded here (re-expressed as TSV rows); no source code of those projects is copied. `tests/hw.rs` runs the
rows through this crate's concrete reading.

A row is included only when the source states that the specific output word was read back from hardware
("tier M"). Tests whose expected values were written by hand from a rule that the authors confirmed on hardware
("tier R") are not converted.

`mode` is `unk` when neither the test nor its pull request says which MODE the hardware ran with; `tests/hw.rs`
runs such rows only for ops with no float operand. `known.tsv` lists rows whose disagreement with this crate is
understood and reported (`ref`, then the classification).

## Leonida (`leonida.tsv`)

- Project: Leonida, a static recompiler of an Xbox Series title with an RDNA2 → SPIR-V shader translator.
- Upstream: `github.com/ProjectLeonida/Leonida` (formerly `ItsNotRexed/Leonida`), which went private in
  December 2026. Rows are taken from the public mirror `https://git.nite07.com/nite/leonida` at upstream commit
  `0f0f268de9c0f56f8b8f5064fa2a33d4d7b9e54c` (2026-12-03, "Merge pull request #3358"). The same tables are in the
  public continuation Leonida CE, `https://github.com/IAmNotSiob/leonida-ce` at `b3c6eadfc4` (2026-11-25),
  except that two of them gained rows after that date.
- Licence: GPL-3.0 (Leonida CE: "GPLv3 (or any later version)"). This crate is GPL-3.0-or-later.
- Measurement tool: Leonida's `tools/hw_oracle` (AMD clang + the HIP runtime of AMD's Windows driver), one
  instruction per kernel, `v4` preset to `0xDEADBEEF`, wave32 unless stated.

| Table | GPU, driver | MODE (per the source) | Rows |
|---|---|---|---|
| `tests/semantic/test_alu_vop3_mods_hw.py` `MEASURED` | gfx1036 (Ryzen 9 9950X3D iGPU), Windows 32.0.21045.16010 | IEEE 0, DX10_CLAMP 1, f32 denorm flushed, f16/f64 kept, RNE (0x1C0) | 1616 |
| `tests/semantic/test_alu_sdwa_hw.py` `MEASURED` | same | same | 624 |
| `tests/semantic/test_alu_min3_max3_med3_16_hw.py` `MEASURED`, `ALL_NAN_SRC0_SIGNALLING` | same | same | 548 |
| `tests/semantic/test_alu_floor_ceil_fract_hw.py` `MEASURED` | same | same | 119 |
| `tests/semantic/test_alu_div_fixup_f32.py` `MEASURED` | gfx1036, Windows 32.0.21042.62, wave32 and wave64 identical | IEEE 0, denorm32 0, DX10_CLAMP 1 | 73 |
| `tests/semantic/test_alu_sincos_turns_hw.py` `MEASURED` | gfx1036, Windows 32.0.21045.16010 | IEEE 0, f32 flushed, f16 kept; DX10_CLAMP not stated (recorded as 1) | 500 |
| `tests/test_f16_hw_words.py` `HARDWARE` with `runtime/test/shaders/ps_f16_*.asm` | RX 6800 (gfx1030), wave32 and wave64 | IEEE off, DX10 on, denormals preserved, RNE (0x1F0) | 35 |

`ps_f16_pack_mods` is left out: its words follow a measured rule but are not a readback of that shader.
The instruction *forms* of the first two tables were chosen from forms a game's shader listings use; every operand
word is synthetic (per the source), and no game data is recorded here.

## AnyPS5 (`anyps5.tsv`, kept outside the crate)

Because AnyPS5 is GPL-2.0-only, its table is not in this repository: `tests/hw.rs` reads `$RDNA2_SEM_HW_DATA/anyps5.tsv` when the variable is set and skips those rows otherwise. The description below documents that file.

- Project: AnyPS5, a PS5 compatibility layer with an RDNA (gfx1013) → SPIR-V shader recompiler.
- Repository: `https://github.com/boykopovar/AnyPS5` at `59176bb9c9b724da1e66a92259916b329080367f` (2026-12-10).
- Licence: **GPL-2.0-only**. Only facts (inputs, settings, measured words) are recorded here; no code is taken.
- Measurement tool: AnyPS5's `tools/hw-oracle` (ROCm HSA on Linux or the HIP runtime of AMD's Windows driver),
  docs/dev/HW_ORACLE.md. Measured words are pinned in `core/libs/prx/libSceAgcDriver/tests/execution/*.cpp`.
- Which instruction a word came from is read from each test's machine code (disassembled with LLVM 18,
  `llvm-objdump --mcpu=gfx1013`, every line re-encoded and compared with the raw words; VOP3 op_sel bits the
  printer drops are restored as `op_sel_raw:N`, and lines that still do not round-trip are dropped). Per-lane
  operands come from the test's `Rows`; setup instructions (masks, carry-in compares, readlane) are evaluated on them.
- The GPU and MODE of each table come from the pull request that added or regenerated it:

| Test (`ref` prefix `AnyPS5:<Test>`) | PR | GPU | MODE | Rows |
|---|---|---|---|---|
| Vop1Vop2Integer | #528 | gfx1035 (Radeon 660M) | not stated (integer, int↔float; f32 denormal inputs excluded) | 1312 |
| Vop3IntegerAlu | #531 | gfx1035 | not stated | 1536 |
| Vop3AlignOpSel | #504 | gfx1035 | not stated | 512 |
| ScalarSop1 | #526 | gfx1035 | not stated (SALU; results and SCC) | 4736 |
| ScalarSop2 | #525, #916 | gfx1035 | not stated (SALU; results and SCC) | 2624 |
| Vop3LegacySourceModifiers | #501 | gfx1035 | not stated | 320 |
| Vop2ModifierForms | #498 | gfx1035 | not stated | 352 |
| PackedIntegerClamp | #502 | gfx1035 | not stated | 64 |
| VopcCompareTable | #539 | gfx1035, wave32 and wave64 | not stated; rows chosen MODE-independent (recorded as 0x1C0) | 19968 |
| Vop1FloatUnary | #537 | gfx1035 | IEEE 1, f32 denormals on (0x3F0) | 1728 |
| Vop3CubeClamp | #508, #5799 | gfx1036 (Ryzen 9 7950X3D iGPU) | IEEE 0 (0x1C0); same words at 0x1F0 | 512 |
| Vop3PackLdexp | #596 | gfx1035 | IEEE 0, f32 flushed (0x1C0) | 448 |
| F32ResultClamp | #500 | gfx1035 | 0x1C0; PR: same at IEEE 0/1, f32 denormals on/off | 288 |
| F32DenormalFlush | #1850 | gfx1035 | IEEE 0, f32 flushed (0x1C0) | 608 |
| SinCosNearZero | #2380 | gfx1036 (Ryzen 7950X3D iGPU) | IEEE 0, DX10 1, f32 flushed, f16 kept (0x1C0) | 168 |
| F64Rounding | #446 | gfx1035 | not stated | 288 |
| F64Conversions | #446 | gfx1035 | not stated | 192 |
| F64NanConversions | #446 | gfx1035 | 0x3F0 (test FLOAT_MODE 0xf0, IEEE 1) | 64 |
| F64Transcendental | #447 | gfx1035 | 0x3F0 | 192 |
| SdwaFloatSelectors | #511 | gfx1035 | not stated | 352 |
| Float16Modifiers | #664 | gfx1035 | not stated | 416 |
| RcpHardware | #9305 (sweep from #7671) | gfx1031 | not stated; only the 256 measured 1.m rows (exponent 127) are recorded | 256 |
| RcpDenormalResult | #22309 | gfx1036 (Ryzen 7 9700X iGPU) | 0x3C0 and 0x3F0 (same words) | 192 |
| F32MadDenormalModes | #28446 | **gfx1010 (RX 5700 XT, RDNA1)** | denorm32 1 and 2, IEEE 0 and 1 (0x1D0, 0x3D0, 0x1E0, 0x3E0) | 864 |
| Vop3IntegerClamp | #507 | gfx1035 | not stated | 512 |
| Float16ResultModifiers | #323 | gfx1035 (Radeon 660M) | not stated | 512 |
| PackedMinMaxShiftClamp | #19190 | gfx1031 (RX 6750 XT) | not stated | 672 |
| F32OutputModifier (`Expected`, `ExpectedKept`, `ExpectedIeee`) | #567, #1851 | gfx1035 | 0x1C0, 0x1F0, 0x3C0 = 0x3F0 | 1,792 |
| F32ArithmeticNan (`ExpectedNoIeee`, `ExpectedIeee`) | #2083 | gfx1035 | 0x1C0, 0x3C0 | 1,024 (minus dropped rows) |
| F32FmaDenormalMode1 | #16440 | gfx1036 | 0x1D0 = 0x3D0 | 520 |
| F32FmaDenormalMode2 | #12253 | gfx1036 | 0x1E0 = 0x3E0 | 512 |
| SdwaCvtF32Ubyte | #10708 | gfx1036 (Ryzen 7 9800X3D iGPU) | 0x1C0 | 896 (the test's measured select table; results are f32 of byte N, 896 of 896 per the PR) |

Rows of gfx10.1-only opcodes (`v_mad_legacy_f32`, `v_mac_f32`, `v_mad_f32`, `v_madak_f32`, `v_madmk_f32`, `v_mac_legacy_f32`, `v_mul_lo_i32`) measured on a gfx103x GPU are dropped: there the encoding runs a different instruction (VOP3 0x140 is `v_fma_legacy_f32`).

`F32MadDenormalModes` is RDNA1: `v_mad_f32`, `v_mac_f32`, `v_madak_f32` and `v_madmk_f32` exist on gfx10.1
(and on the Xbox Series GPU and gfx1013) but not on gfx103x, where VOP3 opcode 320 is `v_fma_legacy_f32` instead of
`v_mad_legacy_f32`. No gfx103x GPU can measure them.
