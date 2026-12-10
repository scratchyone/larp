# Hardware-measured RDNA2 vectors: sources, licences, provenance

Every row under `tests/hw/*.tsv` is a fact: the word an AMD RDNA2 GPU returned for one instruction on given
inputs, as published by the project named in its `ref` column. Only the measured inputs, settings and outputs
are recorded here (re-expressed as TSV rows); no source code of those projects is copied. `tests/hw.rs` runs the
rows through this crate's concrete reading.

A row is included only when the source states that the specific output word was read back from hardware
("tier M"). Tests whose expected values were written by hand from a rule that the authors confirmed on hardware
("tier R") are not converted; they are listed in the HOME-3032 report as follow-up.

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
