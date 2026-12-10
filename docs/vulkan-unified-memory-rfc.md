# RFC: Incremental Vulkan — one flat GPU address space for title memory

Status: draft, Stage 1 prototype on `moonshot/vulkan-stage1-spirv-bda`.
Scope: how the console's 64-bit unified address space could become one flat
`VK_KHR_buffer_device_address` window on an RTX 50-series card, what that
removes from the layer, and a four-stage path that never breaks the shipping
D3D12 path.

## 1. Verdict

A literal 1:1 mapping (device address == title address) is not something
Vulkan lets us ask for. A **single constant offset** is: one sparse buffer
whose device address is `B`, with VRAM pages bound into it at
`B + (title_va - window_start)`. Every title GPU pointer then becomes a device
pointer with one 64-bit add, and the card's own MMU does the page walk the
layer does in software today.

That only pays off for memory the GPU should own. Following Rachel's
constraint, the design keeps the CPU's cached memory in DDR5 and moves only
GPU-read, CPU-write-combined memory into VRAM:

| Title memory, by the title's own label | Where it lives | CPU access | GPU access |
| --- | --- | --- | --- |
| Cached, CPU-read (CPU heaps, game state, readback targets) | DDR5, as today | native cached | through mirror pages in the window (today's write-watch refresh), or host-imported pages for rare GPU reads |
| Write-combined / GPU-only (meshes, textures, constants, BVHs, render targets) | VRAM, bound in the window | write-combined stores through a placed ReBAR mapping at the console address; no reads (as on the console, where WC reads are also slow) | one pointer dereference |
| GPU→CPU results the title reads back | small `HOST_CACHED` staging buffers | cached reads | copy at submission end |

The title already labels every reservation with exactly this information
(`larp-hle` `xmem` passes CPU/GPU access, write-combining and coherence bits
to `larp-gpu/src/regions.rs`; the write-combined heap has its own allocator
hooks in `larp-gpu/src/wcdemand.rs`), so the split needs no guessing.

## 2. What the layer does today (audit)

- **Title memory is host process memory at console addresses** (below 1 TiB,
  `copystat.rs`): the title runs natively and `xmem` serves its allocations
  with `VirtualAlloc2` at the addresses it asks for. In one measured run:
  4.6 GB title heaps, 6.2 GB page pool, 2.7 GB of 4 MiB windows.
- **The GPU never reads title memory directly.** `shadow.rs` (5,645 lines)
  keeps a D3D12 buffer per title buffer and refreshes the 64 KiB pages the
  title wrote since the last copy (`watch.rs`, 2,499 lines: kernel write-watch
  or read-only guards with a vectored handler); ranges shaders write are copied
  back after the submission on a relay thread (`copyback/`). About 12k lines of
  descriptor translation (`descriptor.rs`, `descriptor/host.rs`,
  `descriptor/stage.rs`) map the title's views to host views.
- **Raw pointers in shaders** (the title's BVH walkers, the only programs whose
  translations use them) go through `memory.rs`: a directory with one entry per
  64 KiB page below 128 GiB (`MEMORY_PAGES = 1 << 21`), naming a numbered host
  copy and an offset. A page nothing made ready is a **lost access** (reads 0,
  stores dropped); its number is read back once a frame so it exists next frame.
- **The DXIL lowering of one raw access** (`emit/lower.rs` `memory`, then
  `memory_load`): page number (`lshr`, `and`, `shl`, `or`, `umin`), directory
  address (`shl`), directory load, two extracts and bitcasts, the "missing"
  compare, the fault slot (`urem`, `add`, `shl`) and a guarded store into the
  fault buffer (two extra blocks), the heap base from user data, the slot add,
  `createHandleFromHeap`, offset within the page (`and`, `add`), then the load
  itself: **about 25 DXIL operations and a chain of three dependent reads**
  (directory → descriptor → data) before the data arrives, plus a second walk
  when a multi-dword access may cross a page.
- **Descriptor heap slots hold the layer's own records**, not RDNA descriptors
  (`descriptor.rs`: `[VIEW_TAG, index, generation, five carried words]` in a
  32-byte slot, samplers 16 bytes). Programs read those slots with
  `s_load_dwordx4/x8`; the DXIL path's `resource.rs` recognises the loads and
  turns them into host heap indices at compile time.

## 3. Target design

```mermaid
flowchart LR
  subgraph CPU["Title CPU address space (console VAs)"]
    C1["cached heaps<br/>(DDR5)"]
    W1["WC / GPU heaps<br/>(placed ReBAR map)"]
  end
  subgraph GPU["One sparse VkBuffer, device address B"]
    M1["mirror pages<br/>(VRAM)"]
    V1["VRAM pages"]
  end
  W1 -- "same VkDeviceMemory" --- V1
  C1 -- "write-watch refresh<br/>(today's shadow logic)" --> M1
  S["SPIR-V: ptr = title_va + va_base"] --> GPU
```

### 3.1 The window

- One `VkBuffer` created with `SPARSE_BINDING | SPARSE_RESIDENCY`, usage
  `SHADER_DEVICE_ADDRESS` (+ storage/transfer), sized to the title's GPU range
  (the layer already assumes < 128 GiB for raw pointers; `sparseAddressSpaceSize`
  is 1 TiB on an RTX 5070 Ti per a public driver 591.44 report, so 128–512 GiB
  fits). `va_base = vkGetBufferDeviceAddress(buffer) - window_start`, passed as
  a push constant (Stage 1 emits exactly this).
- Pages are bound with `vkQueueBindSparse` at 64 KiB granularity (the console's
  page and NVIDIA's sparse block size for buffers; to confirm on the card) as
  the title commits and frees graphics memory — the same events `xmem`,
  `wcdemand` and `pager.rs` already see. Unbound pages with
  `residencyNonResidentStrict` read as zero, which is the console behaviour the
  current fault path imitates (to confirm the property on the card).
- **Why not 1:1.** `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` /
  `VkBufferOpaqueCaptureAddressCreateInfo` can only *replay* an address the
  driver handed out before; they cannot request an arbitrary one. Their real use
  here is making `B` stable across runs, so `va_base` can become a specialization
  constant and cached pipelines stay valid, and so captures replay. The constant
  add costs one `OpIAdd` per access.

### 3.2 The CPU side of VRAM pages

The title must keep writing its write-combined memory at its console address.
`VK_EXT_map_memory_placed` (`vkMapMemory2` with `VK_MEMORY_MAP_PLACED_BIT_EXT`)
maps a `VkDeviceMemory` at an address we reserve, i.e. the console address,
over ReBAR. Writes are write-combined PCIe stores (what the title expects of WC
memory); the title does not read them (reading WC memory is slow on the console
too, and `regions.rs` already counts reads per reservation to prove it).
Availability of `memoryMapPlaced` on NVIDIA's Windows driver is **unverified**;
the fallback is the D3D12 path's existing ReBAR heap (`nvapi.rs`,
`NvAPI_D3D12_CreateHeap2` with `WRITE_COMBINE`) shared to Vulkan through
`VK_KHR_external_memory_win32` and mapped by D3D12 at a placed address, also
unverified.

### 3.3 Cached memory the GPU reads

Stays in DDR5. The GPU sees it through **mirror pages** in the window, refreshed
by the existing write-watch journal (`watch.rs`): the refresh becomes "copy dirty
64 KiB pages to the same offset in the window" instead of per-buffer shadows with
their own resources, views and copy-back bookkeeping. For rarely read ranges,
`VK_EXT_external_memory_host` can import the pages so the GPU reads them over
PCIe with no copy (a measured choice per range, not a default).

### 3.4 Descriptors

- **Buffers need no host descriptor at all.** A buffer view's slot should hold
  what the console runtime writes there: a genuine RDNA2 V# whose base is the
  title address. The program reads base, stride, record count and format from it
  and the SPIR-V does the arithmetic (Stage 1 does exactly this, including the
  out-of-range rules and typed formats). The layer's records live in bytes 12–31
  today; a V# needs bytes 0–15, so this changes `descriptor.rs`'s record layout
  (Stage 2 work).
- **Images and samplers** need host descriptors. Stage 1 indexes descriptor
  arrays by heap slot: `(T#_address - heap_address) / 32` (16 for samplers), both
  computed in the shader from the address the program loaded the T# from. That is
  a direct fit for **`VK_EXT_descriptor_heap`** (released Feb 2026, superseding
  `VK_EXT_descriptor_buffer`: exactly one resource heap and one sampler heap,
  descriptors looked up by offset), and works with `VK_EXT_descriptor_buffer`
  (present on driver 591.44) with one binding per image shape. NVIDIA support for
  `VK_EXT_descriptor_heap` on the card is unverified.
- **Static samplers** (S# built from constants in the program) are collected per
  pipeline (`Spirv::static_samplers`) for the host to create, as the DXIL path's
  `Lowered::samplers` does.

### 3.5 What this removes, and what it does not

Removed for GPU-owned memory: per-buffer shadow resources and their refresh,
copy-back and merge logic, the raw-pointer directory and its once-a-frame fault
recovery (no more lost accesses), compile-time descriptor analysis for buffers.
Not removed: write-watch refresh for cached memory the GPU reads (it becomes
simpler, not gone), image descriptor translation (moves into heap writes), and
everything outside memory (pipelines, barriers, presentation) until Stage 4.

## 4. Four-stage migration

Each stage ships behind an opt-in and leaves the D3D12 path's default output
byte-identical.

1. **Stage 1 — SPIR-V emitter (this branch).** `larp-spirv` lowers wave32
   compute programs to SPIR-V 1.6 with `PhysicalStorageBuffer64` title memory,
   subgroup lane operations and native f16; validated by `spirv-val`. Next for
   Stage 1: per-pipeline Blackwell statistics (registers, spills, occupancy) with
   `VK_KHR_pipeline_executable_properties` on the card — needs a GPU slot on
   windy. Exit: the hottest compute passes translate and validate.
2. **Stage 2 — interop offload.** Run only the heaviest compute/DXR passes in
   Vulkan: D3D12 owns the frame; the window's memory is shared with
   `VK_KHR_external_memory_win32`; ordering by a shared D3D12 fence imported as a
   Vulkan timeline semaphore (`VK_KHR_external_semaphore_win32`). Includes the
   V#-in-heap-slot record change (3.4), the sparse window and placed maps (3.1,
   3.2), and an A/B harness comparing outputs per dispatch with the DXIL path.
   Ray-tracing passes add `VK_KHR_ray_tracing_pipeline` with
   `VK_NV_ray_tracing_invocation_reorder` (SER), whose SPIR-V is
   `SPV_NV_shader_invocation_reorder`. Exit: measured frame-time win on windy on
   the offloaded passes with identical output.
3. **Stage 3 — `Backend` trait.** Factor `larp-gpu`'s device, list, resource and
   pipeline calls behind one trait with D3D12 and Vulkan implementations; memory
   (window, mirrors, placed maps) becomes the Vulkan backend's, shadows the D3D12
   backend's. Exit: both backends run the title, D3D12 the default.
4. **Stage 4 — native Vulkan presentation.** Vulkan swapchain, Streamline's
   Vulkan path for DLSS 4 super resolution and Multi Frame Generation, Reflex via
   `VK_NV_low_latency2`. Streamline's Vulkan coverage of MFG is to be checked
   against the current SDK before this stage is planned. Exit: feature parity
   with the D3D12 present path, then a default switch on Rachel's say-so.

## 5. Stage 1 results

Measured on `created-shaders.bin` (19,090 containers; 2,682 compute programs)
with `cargo run -p larp-spirv --release --example spirv_corpus`. The emitter is
the crate `larp-spirv`, outside `larp-shader`: the branch changes nothing there,
and the DXIL of all 19,090 containers was checked byte-identical against the
base.

### 5.1 Coverage and validation

| | Programs |
| --- | ---: |
| Compute programs in the corpus | 2,682 |
| Wave64 (refused in Stage 1) | 1,151 |
| Wave32 | 1,531 |
| **Wave32 translated** | **802 (52%)** |
| **Translated modules passing `spirv-val --target-env vulkan1.3`** | **802 / 802** |

What stops the other 729 wave32 programs, first blocker each: an image
descriptor edited or built in registers (314), `s_getpc_b64` (code-relative
constant data, 154), a16/d16/TFE image accesses (66), samplers built from
non-constant registers (49), 16-bit VALU shifts `v_lshrrev_b16` (48), a joined
lane mask read as data (27), `image_bvh_intersect_ray` (21), and 50 more across
nine small causes.

Across the 802: 799 address title memory through pointers (688k accesses),
772 use subgroup operations (lane reads, DPP, ballots), 645 use native f16,
696 have loops, 32 use LDS. 607 write the shader float mode (`s_setreg`,
`s_round_mode`, `s_denorm_mode`), which Stage 1 does not carry over.

### 5.2 Instructions against the DXIL path

Per program, for the 802 translated ones (DXIL: today's translation of the same
container with windy's host settings, instructions counted in `dxc -dumpbin`'s
function bodies):

| | GFX10 (console) | DXIL (today) | SPIR-V as emitted | SPIR-V after `spirv-opt -O` |
| --- | ---: | ---: | ---: | ---: |
| All 802, total | 6.19 M | 10.25 M | 72.0 M | n/a |
| Median ratio to DXIL | 0.60 | 1 | 7.0 | 4.4 (28-program sample) |

**The prototype's SPIR-V is far larger than the DXIL**, even after `spirv-opt`
(which segfaults or runs out of memory on the 12 largest of a 40-program random
sample on a 4 GB machine). The causes, measured: a typed buffer load decodes
its format at run time, 371 instructions against 22 for a raw dword load, and
is about 23% of the emitted code in the sample; most of the rest is per-lane
predication (a select per guarded register write) and values that cross blocks
going through function variables. None of this is inherent to the BDA model:
format specialization, structured control flow instead of reached flags, and
SSA across blocks are the Stage 1 follow-ups. The driver's own compiler will
also remove much of it, but that is unmeasured until it runs on the card.

**Per access**, the BDA path is short. An emitted load after `spirv-opt`:

```
%63 = OpIAdd %ulong %56 %ulong_32           ; the program's address + offset
%64 = OpIAdd %ulong %63 %va_base            ; title address -> device address
%65 = OpConvertUToPtr %_ptr_PhysicalStorageBuffer_v4uint %64
%66 = OpLoad %v4uint %65 Aligned 4          ; one 16-byte load, no lookup
```

against the DXIL raw-pointer path's \~25 operations and three dependent reads
(section 2). For ordinary buffers DXIL uses a descriptor the compiler resolved
ahead of time (`createHandleFromHeap` + `rawBufferLoad`, 115,629 handles and
359,784 buffer operations across the 802), so the per-access win there is the
removed CPU-side shadow and descriptor machinery, not shader instructions.

### 5.3 Occupancy (proxy until measured on the card)

No driver statistics yet. As a proxy, if the NVIDIA compiler used as many
registers per lane as the console program's VGPR count (rounded to 8, 256 per
warp), Blackwell's per-SM limits (compute capability 12.0: 65,536 registers,
48 warps, 32 groups, 100 KB shared memory, per NVIDIA's Blackwell tuning guide)
give these 802 programs a median occupancy of 58%; 360 are under 50% and 47
reach 100%. Console VGPR counts: median 64.5, p90 131, max 164. The real numbers
need `VK_KHR_pipeline_executable_properties` on the card (Stage 1 follow-up).

## 6. Risks and open questions

- **Wave64 programs (43% of compute)** need the console wave split across two
  host subgroups, as the DXIL path's `own_bits`/halves do; not in Stage 1.
- **Convergence.** Blocks run in reverse post-order under per-lane reached
  flags, which reproduces the console's EXEC-masked order for subgroup operations
  inside a block. Lane reads of lanes that are not running (`v_readlane` from an
  inactive lane) are undefined in SPIR-V; the console reads the register anyway.
  `VK_KHR_shader_maximal_reconvergence` should be required for Stage 2.
- **Typed buffers** decode the V# format at run time (about 100 instructions per
  access, all uniform). Specializing on the formats seen at pipeline creation
  (specialization constants) is the obvious follow-up.
- **Image formats.** Host image arrays are float-typed; integer-format textures
  need the T# format to pick a uint array.
- **Float modes** (`s_setreg` / `s_round_mode` / `s_denorm_mode`) are not carried
  over (counted per program); `v_div_scale`/`v_div_fixup` become one host
  division.
- **Unverified on hardware:** everything that needs the card — sparse residency
  strictness, placed maps, descriptor heap support, NVIDIA register counts. None
  of the SPIR-V has run on a GPU yet.

## 7. Stage 2 results (SPIR-V size, coverage, the card probe)

Branch `moonshot/vulkan-stage2-ssa-probe`, on Stage 1's `4b3bb16`. It changes
nothing in `larp-shader`. Measured on the same corpus with the same tool
(`spirv_corpus`, now with `SPIRV_VAL` validating every module as it is made).

### 7.1 Coverage and validation

| | Stage 1 | Stage 2 |
| --- | ---: | ---: |
| Wave32 compute programs translated | 802 | **1,388 of 1,531 (91%)** |
| Passing `spirv-val --target-env vulkan1.3` | 802 / 802 | **1,388 / 1,388** |

What closed the gap:
- **Descriptors joined at a block entry** (the same T# loaded on each path in,
  then a phi): 314 programs. The slot is joined with the descriptor.
- **`s_getpc_b64`**: 154. Scalar loads of the code's constant table fold to
  constants. Any other use reads the program's code address from a new push
  constant.
- **16-bit integer VALU, 64-bit shifts, `v_swap_b32`, `v_cvt_pk_u8_f32`.**
- **a16/d16 image accesses.**

The remaining 143 wave32 programs, by first blocker:
- a joined lane mask read as data: 50
- `image_bvh*_intersect_ray`: 47
- an image descriptor built in registers: 10
- `s_setpc_b64`, VOP3 operand selection, compares of a type not yet lowered,
  and scalar f16 VALU (`v_fma_f16`): 9 + 9 + 7 + 3
- 8 more

Stage 1 also had a bug, now fixed: an image's heap slot was computed from the
`s_load` base without the instruction's immediate offset. So every T# loaded with a
non-zero immediate offset indexed the wrong slot. `spirv-val` cannot see this.

### 7.2 Size against the DXIL path

The same 802 programs as section 5.2. SPIR-V function instructions, helper
functions included:

| | Stage 1 | Stage 2 |
| --- | ---: | ---: |
| Total over the 802 | 72.0 M | **39.9 M** |
| Median ratio to DXIL, as emitted | 7.0 | **3.9** |
| Median ratio to DXIL, after `spirv-opt -O` (sample) | 4.4 | see report HOME-2938 |

What changed:
- **SSA across blocks.** Values that cross blocks, and the per-block reached
  flags, are `OpPhi`s at each structured merge and loop header that changes them.
  There are no function variables, and no load/select/store per edge.
- **Typed buffers per format.**
  - `tbuffer` and descriptors made of constants are lowered for their one
    format: one vector load, then static shifts and one conversion per channel.
  - Formats read at run time take a uniform branch for 32-bit-channel formats
    (the words as they are). Everything else goes through one shared decoder
    function (`typed_unpack`) and one shared encoder function (`typed_pack`),
    each emitted once per module. DST_SEL is two dynamic vector extracts.
- **Constant folding, identities, and value numbering** of pure instructions.
  These are scoped to the structured `if` they are made in, so every reuse is
  dominated. Bitcasts are made once per value and never for constants.
  `v_mul_legacy` tests only the operands that can be zero.

### 7.3 Contract changes for the host

- **Push constants**: `va_base` at 0, view heap at 8, sampler heap at 16, the
  program's code address at 24 (what `s_getpc_b64` reads), user SGPRs from 32.
- **Image arrays**: views of integer title formats are read and written through
  unsigned and signed image arrays. The T# FORMAT field (dword 1, bits 20-28)
  picks the array at run time, and each choice is its own branch, so only the
  array holding the view is touched. The bindings are the float class's binding
  plus 16 (unsigned) or plus 32 (signed). The host writes each view into the
  array of its format's type, at the same slot.
- **Float controls**: the entry point declares the console's FLOAT_MODE 0xC0:
  - `DenormFlushToZero` 32
  - `DenormPreserve` 16
  - `RoundingModeRTE` 16/32

  Each one is dropped when the device lacks the property
  (`larp_spirv::Options`). Every MODE write in the corpus keeps that mode
  (rounding to nearest), so the writes are exact as no-ops. A write that would
  change rounding or denormals is refused. The other `s_setreg` targets in the
  corpus are `FLAT_SCRATCH_LO/HI`, which have no effect without scratch.

### 7.4 The card probe

`apps/vk-blackwell-probe` makes every translated program into a pipeline on
the device, with `requiredSubgroupSize` 32 and statistics capture, and records
the driver's statistics. It does the same for today's DXIL of the same
container, converted by dxil-spirv (vkd3d-proton's converter) on the same
device. That gives the side-by-side register and occupancy comparison section
5.3 asked for. It also checks the driver features this RFC depends on, with
live sparse-bind and placed-map tests. It has run end to end on lavapipe, both
natively and as the Windows build under Wine. It has not run on the RTX 5070 Ti
yet.


## 8. Register pressure (the 5070 Ti run, and the optimizer)

The 5070 Ti run of the section 7.4 probe compiled the first 200 wave32 programs both ways.
The SPIR-V path came out at a median of 128 registers per lane, against 80 for the DXIL
path. It used fewer registers on 10 programs and more on 124. Branch
`moonshot/vulkan-spirv-optimizer` changes only `larp-spirv` (and the probe).

### 8.1 Where the registers went

Most of the excess came from joins the emitter made, not from work the program does:
- **Loop-carried copies.** A value made in a loop's body and read only inside the loop
  still got a loop-header phi. The merge of its block's reached-`if` kept the old value
  for lanes that skipped the block. One program's loop carried 282 such phis.
- **Dead IR phis.** larp-shader's IR keeps a phi for every register a loop or join
  changes, read or not. Each one was set on every edge and carried round.
- **Uniform values made divergent.** Each block closed its reached-`if` before the
  blocks it dominates. So a scalar value loaded under a divergent branch (a descriptor
  the console keeps in SGPRs) reached its later readers only through a phi at a
  divergent merge, which the driver must treat as per-lane.

### 8.2 What the emitter does now

- A block's `if` stays open over the blocks it dominates (dominator-tree order within
  each loop). The blocks after a loop that something in the loop dominates are emitted
  right after it.
- At a join that is still made, lanes that skipped the defining block carry `OpUndef`.
  This applies when nothing outside the defining block's innermost loop reads the value.
- A phi's value starts each trip round a loop as `OpUndef` when only that loop reads it.
- Phis that nothing but dead phis read are not set on any edge.
- `opt.rs`: single-valued phis fold to their value, then everything nothing reads is
  removed.

### 8.3 Measured (no card yet)

| | Stage 2 | Optimizer |
| --- | ---: | ---: |
| Translated, `spirv-val` vulkan1.3 | 1,388 / 1,388 | 1,388 / 1,388 |
| Function instructions, all 1,388 | 79.0 M | **57.6 M** |
| ACO VGPRs, sum over the card's 200 (DXIL path: 24,112) | 29,904 | **22,008** |
| … programs at or below the DXIL path | 55 | **141** |
| … programs spilling VGPRs | 54 | **0** |

ACO numbers come from Mesa's RADV on a null GFX1201 device, with the probe's own
pipelines and statistics. On Stage 2's build they track the 5070 Ti's register counts
(Pearson 0.96, Spearman 0.97, over the 200). They are a proxy until the card runs again.

A differential run on lavapipe executed both builds of each of the 108 translated
programs that use no images, with four random title memories each. All the title memory
they wrote was the same, except:
- one program whose results differ only in the sign of NaNs, which IEEE leaves open;
- one run where both builds faulted at wild addresses.

`spirv-opt -O` on top cuts the ACO sum by 1.5% more, and no program gets worse.
