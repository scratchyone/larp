# sol-analyser

Per-pipeline speed of light for larp's one-frame GPU profile on NVIDIA cards.
For every pipeline in a captured frame it reports:

- **measured ms** (gpuprof timestamps)
- **limiter class**: which hardware unit is busiest, from NVIDIA's own counters
- **hw SOL**: the time if that unit ran at its peak, doing the same work
- **native SOL**: the same, with the SM's instruction work divided by the
  translation's expansion ratio (translated ÷ console instructions)
- **gap** = ms − native SOL, split into an *efficiency* part (ms − hw SOL:
  latency, occupancy, underfill, barriers) and a *translation* part
  (hw SOL − native SOL: extra instructions)

Rows are ranked by gap. The output is `<out>.md`, `<out>.json` and `<out>.csv`.

## Inputs

| input | where it comes from | needed |
|---|---|---|
| `--gpuprof gpu-profile-<frame>.json` | larp's capture, schema `larp-gpuprof-1` (raw stretches, card clock calibration, a QPC/UTC pair) | yes |
| `--nsys gpumetrics.sqlite` | `nsys profile --gpu-metrics-set=gb20x-top` running during the capture, then `nsys export -t sqlite` | for limiters/SOL |
| `--static stats.tsv` | per program hash: `console_insts`, `translated_insts` (from larp-shader on the user's own dump) | for native SOL |
| `--probe measure.json` | `blackwell-probe measure --json` (registers, SASS count when the driver gives one) | optional |

Without `--nsys` it ranks by measured time only. Without an expansion ratio
for a pipeline, native SOL equals hw SOL, and the row says so.

## How the counters land on the stretches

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
- `native SOL` scales only SM instruction work by the static expansion
  ratio. Memory traffic is kept as measured, and dynamic instruction mix can
  differ from static counts. It's an estimate, labelled as one.
- Warp-stall reasons are not in the sampled set. They need the Nsight Perf
  SDK range profiler (a separate, login-gated NVIDIA SDK).

## On the card

`run-windy-sol.ps1 -LogsDir <larp logs>`, elevated, during a boot that's
already in the world. It arms the capture through `gpuprof.arm` (or `-Arm
key` for a manual F11) inside a 4 s GPU-metrics session, and collects
`gpumetrics.sqlite` plus the capture's JSON into `C:\larp\sol\<stamp>\`.

## Tests

`python3 -m unittest test_sol_analyser`: a synthetic capture and counter
stream with known offset, limiters and gaps. That includes a UTC anchor 12 ms
off, where the neighbouring frame is the closer correlation peak.
