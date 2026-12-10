# sol-analyser

Per-pipeline speed of light for larp's one-frame GPU profile on NVIDIA cards.
For every pipeline in a captured frame it reports:

- **measured ms** (gpuprof timestamps)
- **limiter class**: which hardware unit is busiest, from NVIDIA's own counters
- **hw SOL**: the time if that unit ran at its peak, doing the same work
- **native SOL**: the same, with the SM's instruction work replaced by what a
  native compile would issue. That's the program's console instruction
  count, one NVIDIA instruction per console instruction, for each warp of
  the threads actually launched (gpuprof `work.threads`, else the counters'
  Threads Launched), at 4 issues per SM per clock. Memory and fixed-function
  units are kept as measured. **expansion** = measured issue ÷ that native
  issue: the translation's dynamic instruction blow-up on real hardware.
- **gap** = ms − native SOL, split into an *efficiency* part (ms − hw SOL:
  latency, occupancy, underfill, barriers) and a *translation* part
  (hw SOL − native SOL: extra instructions)

Rows are ranked by gap. The output is `<out>.md`, `<out>.json` and `<out>.csv`.

## Inputs

| input | where it comes from | needed |
|---|---|---|
| `--gpuprof gpu-profile-<frame>.json` | larp's capture, schema `larp-gpuprof-1` (raw stretches, card clock calibration, a QPC/UTC pair) | yes |
| `--nsys gpumetrics.sqlite` | `nsys profile --gpu-metrics-set=gb20x-top` running during the capture, then `nsys export -t sqlite` | for limiters/SOL |
| `--static stats.tsv` | per program hash: `console_insts` (or the census's `total`), optionally `translated_insts`; made from the user's own dump (e.g. the ISA census TSV) | for native SOL |
| `--probe measure.json` | `blackwell-probe measure --json` (registers, SASS count when the driver gives one) | optional |

Without `--nsys` it ranks by measured time only. Without an expansion ratio
for a pipeline, native SOL equals hw SOL, and the row says so.

## Counter sources

1. **In-process (preferred):** gpuprof's counters mode (`LARP_GPU_PROFILE_COUNTERS=1`, the Nsight Perf
   SDK D3D12 range profiler, single pass) writes a `counters` object on each stretch. The analyser reads
   them directly, with no alignment.
2. **Nsight Systems GPU Metrics (`--nsys`), device-wide sampling. Do not use it on a live larp.exe.**
   On 2026-12-10 an 8 s gb20x-top session at 100 kHz coincided with a GPU hang (0x887A0006): the
   hang began within 0.1 s of nsys loading PerfSDK. The 280-metric set also overflowed nsys's 2.2 GB
   record buffer after 1.1 s. The code path stays for synthetic tests and other programs.

## How sampled counters land on the stretches (`--nsys` only)

Nsight Systems samples the whole device at a fixed rate (100–200 kHz) with no
hooks in the process. The capture carries a QPC→UTC pair and each queue's
GPU→QPC calibration. nsys's report carries its session start in UTC. That
puts each stretch within about a millisecond, which is enough to pick the
right frame of the 30 fps train. Then the capture's busy/idle pattern is
cross-correlated with `GR Engine Active` inside ±40 ms to refine it to a tenth
of a sample. When several frames match equally and there's no UTC anchor, the
report warns.

Each counter sample covers `(t − period, t]`. Throughput and occupancy
percentages are time-weighted means over a stretch. Summed counts (threads,
warps, bytes) are apportioned by overlap. When another queue ran at the same
time, the counters are shared, so the row's confidence drops to `low`.

## Limiter classes (heuristics; thresholds are flags)

1. A unit ≥ `--bound-pct` (60) % of peak → `<unit> throughput` (SM, SM
   issue, L1TEX, L2, VRAM, Screen pipe, World pipe, RT core, ...)
2. Engine active < `--idle-pct` (50) % → `underfill / idle` (launch cost,
   barriers, sync)
3. Warp occupancy < `--low-occ-pct` (25) % → `occupancy: registers` if the
   register file is ≥ `--regs-full-pct` (70) % allocated, else `occupancy:
   few warps launched`
4. Otherwise → `latency` (warps resident, units idle: memory latency or
   dependency stalls)

## Limits (read before quoting numbers)

- Samples are 5–10 µs wide. Pipelines under about 20 µs a call get counters
  smeared with their neighbours. Aggregated over many calls they're still
  indicative, but `confidence` says how many sample-equivalents a row has.
- `hw SOL` assumes the busiest unit could run at 100 % of its sustained peak.
  That's an upper bound on what tuning the same instructions can win, never
  a promise.
- `native SOL` uses *static* console instruction counts. Loops run their
  bodies more than once, so for looping programs it's a lower bound and the
  expansion is overstated (a row with expansion < 1 says so). It counts one
  NVIDIA instruction per console instruction and keeps memory traffic as
  measured. It's an estimate, labelled as one. Without thread counts it
  falls back to the static ratio `translated_insts / console_insts`.
- Warp-stall reasons are not in the sampled set. They need the Nsight Perf
  SDK range profiler (a separate, login-gated NVIDIA SDK).

## On the card

In-process: boot with `LARP_GPU_PROFILE_COUNTERS=1`, then arm with `gpuprof.arm` and take
`gpu-profile-<frame>.json`. `run-windy-sol.ps1` (nsys) is kept for reference only; see above. Export
`.nsys-rep` to SQLite off the card (`nsys export` on Linux reads Windows reports).

## Tests

`python3 -m unittest test_sol_analyser`: a synthetic capture and counter
stream with known offset, limiters and gaps. That includes a UTC anchor 12 ms
off, where the neighbouring frame is the closer correlation peak.
