# Candidate switches on work branches (not in a release)

Moved out of `environment-variables.md`, which lists only the switches this tree's code reads (`crates/larp-core/tests/switch_registry.rs`).

These variables exist only on `gtasix/*` work branches of this fork (state of 2026-12-10). Except the two marked *in next-play*, none is in `gtasix/HOME-3042/next-play`, and none is in a published package. Each row names the branch (and the commit checked) that reads the variable. When a branch merges into next-play, move its rows up into the tables of section 2 and delete them here.

**Exactness tiers** used below:

| Tier | Meaning | Gate before Rachel's play build |
|---|---|---|
| **Exact** | Same values written to every title resource by construction: only threading, queues, memory placement, command order inside proven hazard levels, or code layout proven equivalent change. | Visual smoke plus an in-world session. |
| **Exact, verify first** | Designed to be exact, but the proof leans on runtime keys (input identity, predication). Has a `verify` mode that runs the plain path too and compares. | A clean `verify` run on the same route, then the above. |
| **Inexact** | Changes shader arithmetic or results (fast-math flags, perceptual tolerance). | Perceptual verification over several frames (FLIP/HDR error) plus the Invariance gate. |
| **Visual** | Meant to change the look (settings). | Rachel's call. |
| **Diagnostic** | Rendered output unchanged; costs CPU, GPU, memory or disk. Never on for fps numbers or play. | None; never in a default. |
| **Tool / test** | Read only by unit tests, examples or offline tools, never by the game. | None. |

**Warm manifest.** Every `LARP_*` variable that is set and not listed in `RUNTIME_ONLY` (`crates/larp-gpu/src/pipeline/manifest.rs`) is part of the pipeline warm manifest's identity. Setting any variable below except `LARP_OPT_ASYNC_COPY`, `LARP_SUBMIT_PARTS` and `LARP_SUBMIT_AHEAD` (the only ones a branch added there) makes the warm manifest stale for that run: pipelines are described and made again (blobs already on disk are still used), so the first run with the variable starts slower. Variables marked *shader key* are also in larp-shader's translation key: the first run translates and compiles every shader again (a cold shader cache).

### Performance candidates

| Variable | Values | Default | Tier | Branch @ commit | Purpose | When to use |
|---|---|---|---|---|---|---|
| `LARP_OPT_ASYNC_COPY` | `0` off | on (next-play M8) | Exact | *in next-play* (C1, `HOME-2977/async-copy-up` @ 83637b8f) | See section 2. The submission reserves the copy fence's next value; a sender thread records and signals batches first in, first out. | A/B and play once visual smoke and an in-world session pass. Needs `LARP_OPT_COPY_BATCH` on (default). |
| `LARP_SUBMIT_AHEAD` | `1`, `on`, `true` | off | Exact | `HOME-2977/async-copy-up-ahead` @ 33fc87a9 | Title queue submissions detached on the title thread and prepared/sent on a `larp-submit-ahead` FIFO thread. Turns itself off with `LARP_GPU_TIMING=1`. | Submit-thread CPU A/B on the upstream-rebased async-copy line only. |
| `LARP_HOST_FLOAT` | crew value `3` | `0` | bits 0+1 Exact; bit 2 Inexact; *shader key* | b13 (documented in section 2); certifier `SCR-1648/bw-oracle` | C2: bit 0 native `FMax`/`FMin`, bit 1 legacy-mul with a nonzero-normal constant. **Never `1`/`on`**, which means `7` and includes inexact bit 2. | `=3` only, after the Invariance gate and an overnight shader re-warm. |
| `LARP_MESH_AS_VS` | `1` | off | Exact, verify first (Invariance gate) | `HOME-3015/mesh-as-vs-b13` @ 6534e2b1 | C3: mesh dispatches whose mesh program splits are drawn as an index compute pass plus vertex-split indexed draws. The split is made by larp-shader (`emit/mesh_split.rs`). | In-game A/B only after the depth-EQUAL pair test and position-class proof on title pipelines. Check shader-cache provenance first. |
| `LARP_FRAMEC_SCHED` | `1` | off | Exact | `HOME-3004/sched-b13` @ 587e56d6 | C4: a host list's compute dispatches are held and recorded in dependence levels with one merged barrier per level. Logs a `framec sched` line per second. | Windy A/B per `handoffs/HOME-3004/RUN.md`. |
| `LARP_OPT_PASS_FUSION` | `1` | off | Exact | `HOME-3004/sched-b13`, `HOME-3002/frame-tape-b13` | Render graph: the title's compute-to-compute barriers are owed past dispatches with no hazard. | With `LARP_FRAMEC_SCHED` A/Bs. |
| `LARP_FRAMEC_WG` | `1` (with `LARP_FRAMEC_SCHED=1`) | off | Exact, verify first | `HOME-3020/live-b13` @ 17e69680 | C6: each scheduler level launched as one work graph (`DispatchGraph`) where the level compiled; logs `framec wg` per second. | After a clean `LARP_FRAMEC_WG_VERIFY=1` run on the same route. |
| `LARP_FRAMEC_WG_VERIFY` | `1` | off | Diagnostic | `HOME-3020/live-b13` | Every graph level also runs plain and the title memory it writes is compared; the plain result is kept; a mismatching level never runs as a graph again. | The gate for `LARP_FRAMEC_WG`. |
| `LARP_INCR` | `verify`, `on` | off | Exact, verify first | `HOME-3006/incr-b13` @ 52220440 (`incr-live-b13` @ ec4f9f64) | C5: compute dispatches whose inputs are unchanged are skipped through D3D12 predication. `verify` runs everything and hashes the outputs of the would-be-skipped ones. With `LARP_INCR` on, the scheduler holds no dispatch. | `on` only after a clean `verify` run. |
| `LARP_DEPTH_REUSE` | `census` (or `1`), `verify`, `on` | off | `census`: Diagnostic; `verify`/`on`: Exact, verify first | `HOME-3007/depth-reuse` @ d35afa2d, `HOME-3006/incr-live-b13` | Depth-only passes (one min/max comparison family) keep the depth of last frame's unchanged draws and draw only the rest. `census` counts what would be reused; `verify` (diagnostics builds) draws the restore path next to the title's pass and compares bit for bit. | `census` on any route; `on` only after `verify` is clean and `LARP_INCR` predication is in. |
| `LARP_FEED_DIRECT` | `1`, `on`, `true`, `yes` | off | Exact | `HOME-3033/feed-direct` @ 4ffe0b0e | The fed graphics heap lives in a `GPU_UPLOAD` heap; a feeder thread writes marked 256-byte blocks straight into it instead of staging and copying on the copy queue. Needs Resizable BAR and Windows 11 24H2+; falls back to copies otherwise. | Submit/copy CPU A/B; check the log line saying it is on. |
| `LARP_FEED_DELTA` | `stats`; `1`/`on`/`write` | off | `stats`: Diagnostic; `write`: Exact | `HOME-3033/feed-direct` | With the direct feed: `stats` mirrors what was written and counts how much changed; `write` also writes only the changed 64-byte lines. | `stats` to size the win, then an A/B with `write`. |
| `LARP_FEED_VERIFY` | `1`, `on`, `true`, `yes` | off | Diagnostic | `HOME-3033/feed-direct` | The direct feed also writes a second buffer and a compute pass compares it with the copied heap. | Once per route before trusting `LARP_FEED_DIRECT`. |
| `LARP_SL_PRESENT_QUEUE` | `1` | off | Exact (pixels); changes queue timing | `HOME-3053/sl-present-queue` @ 953de9e3 | Streamline frame generation: the swap chain gets a direct queue of its own, so DLSS-G blocks that queue and not the title's; the host orders the two queues with fences. | DLSS-G frame-pacing A/B. |
| `LARP_OPT_TWIN_FRESH` | `1` | off | Exact | `HOME-3055/own-passes` @ 1c4a0548 (= `SCR-1663/own-passes`) | A depth texture's copy into its colour twin is skipped where the twin already holds it (same list, no write since). | GPU-time A/B on depth-heavy routes. |
| `LARP_DETILE_BANDS` | `1`/`on` (read once) | off | Exact (each band writes its own disjoint rows of the same linear copy; same bytes as one thread) | `HOME-3148/detile-bands` (upstream PR #3635 by byburak3525, also in vodka bcda79bd) | A CPU detile of 16 MiB or more (4K mip 0 of BC7 or RGBA8, deep 3D mips) is split into up to 4 bands of macro-tile rows; the caller runs one, scoped helper threads the rest, at most 3 helpers process-wide. Runtime-only in the warm manifest. | Streaming-hitch A/B (texture placing thread); upstream measured 16 MiB BC7 detile 3.2 → 2.5 ms on a 5600H. |
| `LARP_RT_FAST_TRACE` | `tlas`, `all` (read once) | off | Exact geometry, verify first (same instances and triangles; a first-hit-accepting ray or any-hit order may pick another hit) | `HOME-3148/rt-fast-trace` (from skuza-oss/vodka `fast_trace_flags`) | Host acceleration structures built with `PREFER_FAST_TRACE` instead of `PREFER_FAST_BUILD`: `tlas` top levels only (vodka's default), `all` bottom levels too (vodka found BLASes 1.47x larger on NVIDIA and RT shadow holes there). Logs the title's first top-level flags once; if they already have 0x4 it changes nothing. Runtime-only in the warm manifest. | GPU-ms A/B on RT-heavy routes (RR on), with screenshots. |
| `LARP_STATIC_SAMPLERS_ALL` | `1`/`on` (read once) | off | Exact (pipeline blob naming only) | `HOME-3148/samplers-3431` (upstream PR #3431, also in vodka 08aa0a43) | NVIDIA, native Windows: primes all 27 of the title's static samplers instead of 25, so pipelines using the two last ones (pixel shaders only) get shared blob names and stop being compiled at every start; a refused sampler keeps the ones before it placed. Changes the warm manifest identity (first start re-describes). | First check her play logs for `static samplers: one not in the list`; if present, A/B pipeline waits on the same route. |
| `LARP_OPT_MIP_STREAM` | `1` | off | Exact | `SCR-1652/stream-tape` @ c81ee7d4 | Streamed mip copies sent by a thread of their own. | Streaming-hitch A/B with `LARP_STREAM_TAPE`. |
| `LARP_OPT_CMD_JIT` | `1` | off | Exact | `HOME-2999/cmdstream-jit` @ fc493080 | Compiled binds for runs of draws under one pure pipeline (records the same commands with less CPU). | Record-CPU A/B. |
| `LARP_XOPT` | `<profile>` | unset | Exact (each moved function proven equivalent; nothing changes if any proof fails) | `SCR-1650/xopt-switch` @ c33041b4 | Lays the title's hot functions out together in profile order before any title code runs; old entries jump to the copies. | Title CPU A/B with a profile from `LARP_CPU_SAMPLE`. |
| `LARP_XOPT_SPLIT` | `0` | on | Exact | `SCR-1650/xopt-switch` | `0` turns off the rewrite plan's `split` (`larp-xopt` `rewrite::Plan`). | Bisecting an `LARP_XOPT` problem. |
| `LARP_BACKEND` | `vulkan` | D3D12 | Not for play | `HOME-3068/rhi` @ 657e2378, `HOME-3062/vulkan-integrate` | Picks the RHI backend; anything but `vulkan` is D3D12. | Vulkan bring-up only. |
| `LARP_RHI_DEBUG` | any | unset | Diagnostic | `HOME-3068/rhi` | Vulkan `VK_EXT_debug_utils` names and messages. | Vulkan bring-up only. |

### Shader translation (all *shader key* unless noted)

| Variable | Values | Default | Tier | Branch @ commit | Purpose | When to use |
|---|---|---|---|---|---|---|
| `LARP_TABLE_WORDS` | `1`, `true`, `yes`, `on` | off | Exact (interpreter differential against the plain translation) | `HOME-3047/table-words` @ 4941d978 | Pixel and compute programs take their view-table list words from user data the host fills at bind time instead of loading them from `t<SLOT_TABLES>` (at most 8 words, user data ≤ 24 dwords; not in pixel programs that write depth, stencil or the sample mask). | Shader-cost A/B after a re-warm. |
| `LARP_PERCEPTUAL` | bit mask (decimal or `0x..`): `1` classify only, `2` sign-blind, `4` assume finite, `8` FMad, `16` `arcp nsz`, `32` texture stores, `64` branches, `128` RT0 alpha, `256` unguard, `512` NaN scrub | `0` | `1`: Exact (counts only); every other bit: Inexact | `HOME-3054/perceptual` @ 4ef3b2d2 (verify: `HOME-3061/perc-verify`) | The perceptual-exactness tier: tolerant colour math gets fast-math freedoms. Never `nnan`/`ninf`/`fast`. | Census with `1`; any other bit only through the perceptual verification. |
| `LARP_PERCEPTUAL_INPUT_LOG2` | `0`..`126` | `32` | Inexact | `HOME-3054/perceptual` | The magnitude (`2^n`) bit `4` assumes for read values. | Only with bit `4`. |
| `LARP_DPP_FI_GUIDE` | `0`, `1` | unset (guide on) | Unverified (not checked by HOME-3095) | `HOME-2995/dpp-fi0-b13` @ 49590196 | DPP `fi` lowering guide; `1` restores the pre-RDNA2-measurement lowering. | Owner's A/B only. |
| `LARP_TUNE_TABLE` | `<file>` | unset (nothing changes) | Exact only if no line sets host-float bit 2 (each line sets opt bits and host-float bits per program) | `SCR-1651/knobs-b13` @ 65360cdb | The machine's own tuning table made by `larp-tune`: lines of `<program hash> <opt bits> <host float bits>`. | After `larp-tune` has proven winners on this machine. |

### Diagnostics and capture

| Variable | Values | Default | Tier | Branch @ commit | Purpose |
|---|---|---|---|---|---|
| `LARP_SUBMIT_PARTS` | `1` | off | Diagnostic | *in next-play* | See section 2. Runtime-only (warm manifest unchanged). |
| `LARP_GPU_PROFILE_ARM_AFTER_S` | seconds | unset | Diagnostic | `HOME-3053/sl-present-queue`, `HOME-3055/own-passes`, `HOME-3034/gpuprof-nvperf` | Arms one GPU-profile capture that many seconds after the first present (a file `gpuprof.arm` in the reports folder also arms one). Writes `gpu-profile-<frame>.json` (`larp-gpuprof-1`) beside the text report. |
| `LARP_GPU_PROFILE_COUNTERS` | `1` | off | Diagnostic (WIP) | `HOME-3034/gpuprof-nvperf` @ e19a5e21 | Nsight Perf SDK range-profiler counters for the one-frame capture. |
| `LARP_GPU_PROFILE_STATS` | not `0` | off | Diagnostic | `SCR-1674/raster-stats` @ 23690459 | Pipeline statistics queries per stretch on the direct queue; raster tables in the report. |
| `LARP_GPU_PROFILE_BY_PASS` | `1` | off | Diagnostic | `HOME-3015/mesh-as-vs-b13` | A capture marks draws by pass. |
| `LARP_MESH_NULL_PS` | `1` | off | Diagnostic, **never for play** (draws nothing visible) | `HOME-3015/mesh-as-vs-b13` | Mesh pipelines without their pixel stage. |
| `LARP_FRAME_TAPE` | `<folder>` | unset | Diagnostic | `HOME-3002/frame-tape-b13` @ bce6a280 (also tune-lane, incr-live) | Frame tape: records command streams of chosen frames. `LARP_FRAME_TAPE_FRAMES=<first>:<count>` (else an `arm` file), `LARP_FRAME_TAPE_COUNT` frames per arm, `LARP_FRAME_TAPE_RH=0` drops resource hashes (default on), `LARP_FRAME_TAPE_TS=1` timestamps every command. |
| `LARP_OUTHASH` | `1` | off | Diagnostic | `HOME-3006/incr-live-b13` | Ground-truth output hashes for the frame census. `LARP_OUTHASH_ARENA_MB` (1024, 16..16384), `LARP_OUTHASH_FRAME_MB` (2048), `LARP_OUTHASH_KEEP` (64 frames, min 2), `LARP_OUTHASH_TILES=1` adds tile hashes. |
| `LARP_INCR_CENSUS` | set; or `<executions>` | unset | Diagnostic | `HOME-3006/incr-b13` | Per-dispatch census lines for `LARP_INCR` (a number limits the first N executions logged). |
| `LARP_TUNE` | `<pack folder>` | unset | Diagnostic (diagnostics builds) | `HOME-3041/tune-lane` @ 345d3e8f | Autotuner timing lane: re-runs listed dispatches/draws with each variant in place. `LARP_TUNE_FRAME`, `LARP_TUNE_SPAN` (8), `LARP_TUNE_WARM` (1), `LARP_TUNE_REPS` (5), `LARP_TUNE_MB` (1024), `LARP_TUNE_MOST` (8, 0 all), `LARP_TUNE_VARIANTS` (0 all), `LARP_TUNE_OUT` (`<pack>/results.jsonl`). The branch's own section 2 row has the full text. |
| `LARP_SPECCAP` | `route`/`1`, `file`, `frame:<n>`, `secs:<s>` | unset | Diagnostic | `HOME-2990/capture` @ 83974e65; `LARP_SPECCAP_OWNED` on `HOME-3063/speccap-owned` @ 2a253e67 | Specialisation capture for spec-jit. `LARP_SPECCAP_DIR`, `LARP_SPECCAP_DELAY_S` (30), `LARP_SPECCAP_FRAMES` (300), `LARP_SPECCAP_MAX_BYTES` (65536), `LARP_SPECCAP_CARD_EVERY` (16), `LARP_SPECCAP_CARD_MB` (32), `LARP_SPECCAP_OWNED` (`all` or a list). |
| `LARP_REPLAY_CAPTURE` | `<dir>` | unset | Diagnostic | `HOME-3048/replay` @ 0d039cba (also `HOME-3058/card`, `HOME-3059/replay-shell`) | Captures the title's card work for offline replay. `LARP_REPLAY_FRAMES` (last frame, 600), `LARP_REPLAY_WINDOW=<frame>`, `LARP_REPLAY_ORACLE=<first>:<end>` golden outputs, `LARP_REPLAY_TRIM=1` (replay tool). |
| `LARP_CMDSTREAM` | `<dir>` | unset | Diagnostic | `HOME-2999/cmdstream-jit` | Records what the title records into its lists. `LARP_CMDSTREAM_START` (600), `LARP_CMDSTREAM_FRAMES` (8), `LARP_CMDSTREAM_AT_S`. |
| `LARP_STREAM_TAPE` | `<dir>` | unset | Diagnostic | `SCR-1652/stream-tape` | One line per streaming event, for `tools/stream-tape/analyze.py`. |
| `LARP_RECORD_COST` | `1`, `census` | off | Diagnostic | `SCR-1659/record-cost` @ be83f05b | Times the layer's work in every title list call; `census` also keeps per-draw fingerprints. |
| `LARP_CPU_SAMPLE` | `<dir>` | unset | Diagnostic | `SCR-1650/xopt-switch` | Process CPU sampler. `LARP_CPU_SAMPLE_HZ` (1000, 10..10000), `LARP_CPU_SAMPLE_STACK` (16 KiB), `LARP_CPU_SAMPLE_ALL=1` all threads, `LARP_CPU_SAMPLE_AB=<s>` toggles stack samples. |
| `LARP_CAPTURE_FULL` | switch words | off | Diagnostic | `HOME-3052/visualsettings-hook` @ bfb3bcab, `HOME-2978/knob-ab` | With `LARP_CAPTURE`: full-size pictures for 1:1 before/after. |
| `LARP_VISUALSETTINGS` | `<ini>` | unset | Visual | `HOME-3052/visualsettings-hook` | Overrides the title's visual settings table entries (build 1.0.2.1); most are read once at start. |
| `LARP_VISUALSETTINGS_LOG` | `<file>` | unset | Diagnostic | `HOME-3052/visualsettings-hook` | CSV of every visual-settings key the title reads. |
| `LARP_UIDIAG_DIR` / `LARP_UIDIAG_INJECT` | `<folder>` / `1` | unset | Diagnostic / Visual | `HOME-3051/uidiag` @ 6bc226d2 | Writes every UI movie the title's UI store hands over, and dumps one UI data provider's objects when they change; `INJECT=1` adds a trial category page. Output describes the user's own copy of the title: keep it local. |
| `LARP_TWINS_EAGER`, `LARP_RTCENSUS` | `1` / set | off | Diagnostic | `HOME-2980/lazy-twins` (not on b13) | Eager depth twins (the pre-lazy behaviour) / RT census lines. |

### Tools and tests only

| Variable | Read by | Branch |
|---|---|---|
| `LARP_SPLIT_DIR`, `LARP_SPLIT_SEEDS` (8), `LARP_SPLIT_GROUPS` (2), `LARP_SPLIT_NARROW` (0xFFFF) | `mesh_split_tests` differential | `HOME-3015/mesh-as-vs-b13`, `HOME-3014/mesh-split-b13` |
| `LARP_SPLIT_DEBUG` | stderr: why a mesh split stops (larp-shader) | same |
| `LARP_NODE_OUT` | `larp-wgnode` tests write work-graph nodes for `tools/wg-exact/check-nodes.sh` | `HOME-3020/live-b13` |
| `LARP_GPUPROF_SAMPLE_OUT` | gpuprof export test writes a sample JSON | gpuprof branches |
| `LARP_SMT`, `LARP_SMT_DUMP` | larp-shader SMT checks (`z3` path, query dump folder) | `SCR-1651/knobs-b13` |
| `LARP_GIT_SHA` | build-time (`option_env!`), stamped into tapes | `HOME-3002/frame-tape-b13` |
| `LARP_SLICE_FMAD` | red-team only; **fails 2 red-team tests**, not for use | `SCR-1655/redteam-slice-fmad` (not on b13) |
| `LARP_OPT_ROOT_CBV` | named in `examples/specsim.rs`; no reader on the b13 line (it is read on the pre-b13 compiler lines) | `HOME-2987/spec-jit-b13` |
