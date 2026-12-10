# blackwell-probe

Real NVIDIA register, spill, binary-size and SASS numbers for larp's
translated DXIL, with no game launch, plus an offline occupancy model for
GeForce Blackwell (SM_120, RTX 50 series).

```
.dxil ──dxil-spirv──▶ SPIR-V ──Vulkan pipeline, CAPTURE_STATISTICS──▶ NVIDIA compiler
                                                     │
            vkGetPipelineExecutableStatisticsKHR ◀───┘  Register Count, Binary Size, Local Memory …
            vkGetPipelineExecutableInternalRepresentationsKHR   (text listings, counted for SASS)
                                                     │
                         SM_120 occupancy model ◀────┘  warps/SM, occupancy %, limiter, next step
```

## Commands

```sh
# Occupancy step table (no GPU, no dxil-spirv needed)
blackwell-probe cliffs                    # vertex/pixel work: per warp
blackwell-probe cliffs --threads 64 --smem 4096

# Offline estimate: register counts are inputs (e.g. a peak-live proxy as name<TAB>regs)
blackwell-probe estimate --regs 150                         # one pixel shader
blackwell-probe estimate --regs 96 --threads 64 --smem 8192 # one compute group
blackwell-probe estimate DIR --regs-tsv proxy.tsv --md est.md --json est.json

# Measurement on the GPU (needs the probe feature and a Vulkan driver)
blackwell-probe devices
blackwell-probe measure DIR_OR_FILE --json out.json --md out.md [--ir-dir ir/] [--spv-dir spv/]
blackwell-probe measure --before base/ --after new/ --json pair.json --md pair.md
blackwell-probe compare base.json new.json --md pair.md     # two saved runs
blackwell-probe spirv in.dxil out.spv                       # the conversion alone
```

`measure` options: `--device N|name` (default: the first NVIDIA device),
`--no-robust` (turn off buffer robustness; on by default because D3D12
buffer views are bounds-checked), `--filter SUBSTR`, `--limit N`,
`--keep-driver-cache` (by default `__GL_SHADER_DISK_CACHE=0` so every
pipeline is a cold compile), `--validate` (Khronos validation layer; its
messages land in each row's notes), `--any-wave` (do not enforce a
required wave size, for test drivers whose subgroup size is not 32).

## Testing without an NVIDIA GPU

Mesa's RADV in null-hardware mode is a real shader compiler that exposes
`VK_KHR_pipeline_executable_properties`, so the whole path runs on any
Linux box (the numbers are then AMD's: VGPRs, ACO instructions):

```sh
RADV_FORCE_FAMILY=navi31 blackwell-probe measure DIR --device RADV --validate
blackwell-probe measure DIR --device llvmpipe --validate --any-wave   # lavapipe: mesh shaders, no statistics
```

The Windows build also runs under Wine this way (winevulkan).

Files are paired by their path relative to the given directory, so a
`LARP_SHADER_SAVE` dump from two builds pairs up by name.

## What is measured, exactly

- **Registers/thread, binary size, local memory (spill/stack) bytes** are
  the NVIDIA driver compiler's own numbers for the pipeline it just built,
  through `VK_KHR_pipeline_executable_properties`. Every statistic the
  driver returns is kept verbatim in the JSON (`stats`), whatever its name.
- **SASS instructions** come from a driver statistic if the driver has one,
  otherwise from counting instruction lines in the driver's text listing
  (`--ir-dir` saves the listings; `sass_source` says which was used).
- NVIDIA's "Local Memory Size" has been reported as a constant `0x1000000000`
  on some drivers (NVIDIA developer forum, Oct 2025); values of 4 GiB or more
  are left blank with a note instead of being reported as spills.
- **Front-end caveat:** this is the Vulkan path. The SPIR-V goes through the
  same NVIDIA back-end compiler as D3D12's DXIL, but the front-end differs,
  so absolute counts can differ from what the D3D12 driver allocates for the
  same DXIL. Before/after deltas of one shader are the robust use. Until
  cross-checked against the D3D12 path (Nsight Graphics shader view on the
  real PSO), quote absolute numbers as "Vulkan-path registers".

## How a shader becomes a pipeline

The DXIL → SPIR-V step uses dxil-spirv (the converter vkd3d-proton uses)
with larp's host binding model (`crates/larp-shader/src/emit/mod.rs`):

| D3D12 | Vulkan |
|---|---|
| `b0, space0` root constants | push constants |
| root CBV/SRV/UAV in `space1` | buffer device addresses in push constants |
| `SamplerDescriptorHeap[]` | set 0, binding 0 |
| `ResourceDescriptorHeap[]` | sets 1–6 by kind (SRV images, SRV buffers, UAV images, UAV buffers, CBVs, acceleration structures) |
| static samplers `s<n>, space0` | set 7, binding n |

Raw and structured buffers are SSBOs (as vkd3d-proton does on NVIDIA),
typed buffers are texel buffers. The device enables every feature its
driver offers for the extensions it needs.

Partner stages are made up so the stage under test compiles as it would in
a real pipeline: a pixel shader gets a vertex shader that writes every
input it reads (a mesh shader if it reads per-primitive inputs); a vertex
or mesh shader gets a pixel shader that reads every output it writes, so
the driver cannot drop outputs. Colour targets are RGBA16F (floats) or
RGBA32 integer formats; depth/stencil only when the shader writes them.
Only the stage under test is reported.

## Occupancy model (SM_120)

From NVIDIA's occupancy calculator (`cuda_occupancy.h`, CUDA 12.9, the
compute-capability-12 cases) and the CUDA Programming Guide's CC 12.x
column: 65,536 registers per SM in 4 partitions; a warp holds
`round_up(regs × 32, 256)` registers; 48 warps, 24 blocks and 100 KB of
shared memory per SM (1 KB reserved per block, 128-byte units); 255
registers per thread at most. Vertex/pixel work is modelled per warp; the
fixed-function limits on graphics warps (attribute and primitive buffers)
are not modelled. Steps for warp-granular work:

| Regs/thread | 1–40 | 41–48 | 49–56 | 57–64 | 65–72 | 73–80 | 81–96 | 97–128 | 129–168 | 169–255 |
|---|---|---|---|---|---|---|---|---|---|---|
| Warps/SM | 48 | 40 | 36 | 32 | 28 | 24 | 20 | 16 | 12 | 8 |

Groups of 32 threads (one wave32 warp) are capped at 24 warps (50%) by the
24-blocks-per-SM limit, whatever their register count.

## Building

```sh
./fetch-dxil-spirv.sh                     # pinned dxil-spirv + submodules into third_party/
cargo build --release                     # Linux
cargo xwin build --release --target x86_64-pc-windows-msvc   # Windows exe from Linux (needs the VC++ 2015-2022 runtime on the target)
cargo build --release --no-default-features                  # estimator only, no C++ or Vulkan
cargo test --no-default-features          # model, container, SPIR-V and report tests
```

`DXIL_SPIRV_DIR` points at another dxil-spirv checkout;
`DXIL_SPIRV_BUILD_DIR` at an existing CMake build of it.
