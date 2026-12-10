# costprobe: what NVIDIA's back-end makes of one expression form

Synthetic microkernels only (no game data). `gen.py` writes, for every form in
`forms.py`, HLSL compute kernels compiled by dxc to DXIL twice: `-O3`, where
dxc may canonicalise, and `-Od`, which keeps the form as written. For each
there are six kernels:

- ring16/48: size slope ((48−16)/32 applications)
- fresh16/48: the same slope with fresh operands
- time: a looped ring, dispatched and timed
- exact: one application per thread on 12,288 special and random inputs

All ops are flag-free (`-Gis`), as larp emits them.

- `d3d12/costprobe_d3d12.cpp` (mingw): the D3D12 path, which is the one the game
  uses. It records compile time, the `GetCachedBlob` size and the blob, runs
  the exact kernels and reads them back, and times the time kernels with
  timestamps. No window.
- `../blackwell-probe` (Vulkan statistics: registers and binary size). It now
  also saves binary internal representations and the pipeline cache data.
- `analyze.py` turns the outputs into `cost.json` plus a summary. It does the
  per-group bit-exactness comparison, checks the positive controls, and
  compares the legacy-mul and contraction groups against CPU models.

Verified offline: dxv on every kernel, spirv-val on every converted SPIR-V,
null-hardware RADV compile of all of them, and the full D3D12 harness under
Wine + vkd3d-proton + lavapipe.
