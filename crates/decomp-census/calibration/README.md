# Native density calibration

Synthetic HLSL (written for this, no title code) compiled two ways:
- `dxc -T <stage>_6_6` (default -O3) → DXIL; instructions counted as `dxc -dumpbin` lines (same rule as the census).
- `dxc -spirv -fspv-target-env=vulkan1.2` → AMD LLPC (`amdllpc --gfxip=10.3`, from Radeon GPU Analyzer 2.12 for Linux; 2.13+ dropped gfx10.3) → GFX10.3 ISA; instructions counted in the final disassembly up to `s_endpgm`, with and without s_waitcnt/s_clause/s_nop.

Gives "DXIL instructions per GFX10 instruction" of a native compile, to compare with the translator's ratio from the census. LLPC is not the console's compiler; the ratio is an estimate of density, not a per-shader truth.

Run: `CAL_TOOLS=<dir with dxc/ and rga-2.12*/> python3 cal.py` from this directory.
