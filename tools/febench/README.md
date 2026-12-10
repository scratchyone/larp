# febench: per-draw CPU record and GPU front-end cost, direct vs ExecuteIndirect (SCR-1659)

Offscreen D3D12 microbench, synthetic shaders and geometry only. A title-like stream of N tiny commands
(runs of 1-7 on one of 16 programs, a new program and descriptor table per run; mesh draws of 1-8 groups,
dispatches of 1-4 groups; per command 16 root constants + a root CBV) recorded:

- `*_direct_*`: one Set*/Dispatch* per command, as larp records the title's stream today;
- `*_ei_runs_*`: one ExecuteIndirect per run (root constants, root CBV and group count from an argument
  buffer the CPU writes while recording), what a no-reorder ExecuteIndirect conversion can reach;
- `*_ei_each_*`: one ExecuteIndirect per command (API call count unchanged);
- `*_merged`: the same groups as one command (GPU lower bound, other output);
- `rs1`: every program on one root signature; `rsP`: a different root signature layout per program (as the
  title's translated programs have);
- `cs_direct_rs1_uavbarrier`: a global UAV barrier after every dispatch.

Per variant: median CPU recording time (QPC around the recording, args written included), median GPU time
of the pass (timestamps around the pass only), and an FNV hash of the output, compared with the direct
stream (the mesh pass overlaps quads, so draw order shows in the hash). Writes febench.csv.

Build on Linux: `./gen.sh` (needs ./dxc from the DXC release tarball, ./DirectX-Headers, g++-mingw-w64).
Run: `febench.exe [--quick] [--n N] [--debug]`. Refuses to run while larp.exe runs.
