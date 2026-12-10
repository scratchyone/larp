# SM 6.9 ray generation builds (Shader Execution Reordering)

`dx::MaybeReorderThread` exists only in raygeneration shaders, and `dx::HitObject` only in raygeneration, closesthit and miss shaders. DXC rejects both in a compute shader, so a compute replacement can't reorder. Each `<hash>.raygen.hlsl` here includes the compute replacement `../replace/<hash>.compute.hlsl` with `LARP_RAYGEN` set, then calls its `comp_main` from a raygen entry, `main_rg`.

- **Build:** `DXC=<dxc 1.9 or later> tools/ser/build.sh [target/shader-replace]` writes `ser/<hash>.raygen.dxil` and `ser/heap-2097152/<hash>.raygen.dxil` next to the replacements. `apps/larp/build.rs` doesn't build these, because the Windows SDK's dxc 1.8 has no `lib_6_9`.
- **Run:** set `LARP_SER_RAYGEN=1`. `crates/larp-gpu/src/ser.rs` then turns the program's direct `Dispatch(x, y, z)` into `DispatchRays(32x, y, z)` under the compute root signature. It falls back to compute in these cases: the device is below SM 6.9, the file is missing, the state object is refused, or the dispatch is in parts. Indirect dispatches always stay compute.
- **Reorder points:** `tools/ser/reorder_points.py` marks one `LARP_REORDER(site, rq)` before each site reads its committed hit. In compute these marks expand to nothing, and the compute DXIL stays byte-identical. Two defines choose the variant:
  - `LARP_SER_SITES` is a bitmask with bit `site - 1` set for each site that reorders. The default `0x7F` is all seven sites; `0` means DispatchRays with no reordering.
  - `LARP_SER_HINT=1` adds a 16-bit hint: hit or miss, then the instance contribution. `LARP_SER_HINT=0` reorders by the `HitObject` alone.
