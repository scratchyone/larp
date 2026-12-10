# msbench: mesh shader vs VS-split microbench (synthetic)

Offscreen D3D12 benchmark for the HOME-2981 question "does lowering a meshlet-template MS to an index CS + VS beat
mesh shaders on NVIDIA, and does MS output footprint matter?". Synthetic programs and geometry only.

Geometry: a 1860×1000-quad grid at 3840×2160 (R32_UINT RT + D32 depth), cut into strip meshlets of 2×(q+1) vertices,
2q triangles (full: q=62, 126 v / 124 t; 60%: q=38, 78 v / 76 t). Exact counts via SetMeshOutputCounts.
Per-vertex outputs: K scalars (16/32/60/68) from a W-op ALU chain (light ≈ 250 DXIL ops, heavy ≈ 2.2k). PS reads all K.

Variants: `ms128`, `ms128_fp16` (16-bit outputs), `ms128_trimK2` (K/2 outputs), `ms64` (each meshlet split in two 64-v
groups), `vs_split_naive` (per draw: index CS Dispatch, UAV→IB barrier, DrawIndexed, barrier back), `vs_split_hoist`
(all index CS dispatches, one barrier, then all draws), `vs_prebuilt` (VS + compact CPU-built index buffer),
`vs_prebuilt_trimK2` (hash reference for the trimmed MS).
Draw shapes: `huge` (8 draws) and `tiny` (1–8 meshlets per draw, PSO A/B switch every 1–7 draws).

Measures pass GPU time (timestamps around the pass, median of 11 after 2 warm-up), the same pass with a timestamp
after every draw (profiler inflation), pipeline statistics, and FNV hashes + coverage of RT and depth, compared with
`vs_prebuilt` (same output set). Writes msbench.csv. Refuses to run while larp.exe is running.

Also runs a z-fight test first (zfight.csv): depth written by ms128/ms64/VS, then the same geometry drawn with depth EQUAL and no depth write by each of the three; passed pixels must equal covered pixels. Position math depends on an 8-chain ALU, emitted as mad() (dx.op.FMad) or as a*b+c (fmul+fadd, -Gis), heavy (80 rounds) and light (4).

Flags: `--quick`, `--reps N`, `--k K`, `--w light|heavy`, `--small` (480×270, for Wine/lavapipe smoke tests), `--debug`, `--zfight` (z-fight test only), `--bindprobe` (MS entry descriptor-indirection probe only: none / rootconst / table1 / chain2 at 1, 4, 16 groups × 4,900 draws; writes bindprobe.csv).
