# The built-in benchmark

One menu entry runs a fixed, scripted flight through the city, measures it and
shows the results over the game: the average frame rate, the 1 % and 0.1 % lows,
a frame-time graph, what limited each frame (the GPU, the CPU or a frame cap)
and the settings it ran with. It saves the run as JSON and CSV. Game build
1.0.2.1 only.

## Running it

- **From the menu:** F10, then **Benchmark → Run now** (the classic look: the
  first row after the Picture options; the new look: the HUD tab). The menu
  closes and the run starts. Pressing the row again during a run cancels it.
- **At the start:** `LARP_BENCHMARK=downtown` (or another route) runs it once,
  as soon as the player is in the world, with the world's randomness pinned
  from the first frame: `LARP_BENCH_SEED` defaults to 1 for such a run (set
  another number, or `off`). **Runs started this way are the ones to compare
  between builds or settings.** Do not save or go online in a seeded session.

A run:

1. Saves where the player stands, which way they face, the time, the weather
   and the wanted-level cap.
2. Sets the route's time (paused) and weather (held), caps the wanted level at
   zero, and holds the player above the route's start until the ground there
   has streamed in.
3. Flies the route's path camera (no car; the player hidden behind it, the
   streaming focus on the camera). The flight's clock is the wall clock, so
   every run sees the same places at the same seconds however fast it renders.
4. Leaves out the first `LARP_BENCHMARK_WARMUP_S` seconds (15), then measures
   `LARP_BENCHMARK_SECONDS` (150). A note at the top shows the countdown during
   the warm-up and goes away while measuring (so it is not in the frames).
5. Shows the results, writes the files, and puts the player, the time, the
   weather and the wanted-level cap back. Enter / A or Esc / B (or F10) closes
   the results; the game gets no input while they show.

## The routes

- `downtown` (the menu's): the city flyover, 40 m up at 30 m/s over a
  2400 m square. Dense: a heavy stretch of the city, from above.
- `drive`: a car-height drive (1.3 m over the road, 28 m/s, looking along
  the road; traffic and pedestrians on) along the title's own main roads
  through downtown. Its path is walked from the title's vehicle path nodes
  before the first run (the streaming focus goes along), steered by anchors
  inside the downtown square, and kept in `benchmarks/drive-path-v1.txt`;
  later runs read it back and fly the very same path (the log gives its
  hash). Delete the file to walk it anew.
- The showcases (`reflections`, `shadows`, ...): slow eye-level picture
  scenes, for picture A/B more than for frame rates.

## What it measures

Each of the game's frames at larp's present (not frame generation's extra
frames) gives one row:

| Column | Meaning |
|---|---|
| `frame_ms` | From the present before to this one. |
| `cpu_prep_ms` | larp preparing the frame's submissions on the CPU (title memory copies, detiling). |
| `cpu_wait_for_gpu_ms` | The submitting thread waiting for the card (larp's settles and the game's own fence waits). |
| `title_sleep_ms` | The game's `Sleep` calls on its submitting thread (a frame limiter). |
| `card_idle_ms` | How long the card had nothing of larp's to run (larp's card clock: a fence per queue). |
| `bound` | `cap` when the game slept for at least 20 % of the frame; else `gpu` when the card was busy for at least 90 % of it; else `cpu`. |
| `draws`, `pipelines_compiling` | Draws in the frame; host pipelines being built at its present. |

Also in the JSON and the log line: the frame rate of each whole 5 s window
(its 5th and 25th percentiles and median, as the play log's frame-rate lines,
one each 5 s, count them), and the draws a frame (median, 86th percentile, and the share
of frames over 7,500), to set a run against a play session.

The summary: **average fps** is frames over time (not the mean of per-frame
rates). The **1 % / 0.1 % lows** are the mean frame time of the slowest 1 % /
0.1 % of frames, as fps (as the F9 performance panel counts them). A
**hitch** is a frame longer than 2.5 times the median and 25 ms. **GPU busy**
is the card's busy share over the whole run.

The card's idle time is counted when its idle stretch ends (at the next
submission), so a single frame's split can lean on its neighbour; the run's
shares are what to read.

## The files

`benchmarks/` beside the log (`logs/`, or `LARP_DATA_DIR`):

- `bench-<route>-<UTC date>-<time>.json`: schema `larp-bench-1`. The route,
  warm-up, seconds, seed, whether the run started with the game, the upscaler
  with its render and output size, frame generation, the settings by the F10
  menu's names (and a hash of them), the summary, and the previous run.
- `bench-<route>-<...>.csv`: one row per frame (above).
- `last-<route>.txt`: the route's last result, which the next run compares
  against. The results screen shows the change in average and lows, marked
  "other settings" when the settings hash differs.

The log gets one line per run:

```
bench result: avg 92.4 fps, 1% low 61.0, 0.1% low 44.8, frames 13860, 150.0 s, GPU-bound 88%, CPU-bound 11%, capped 1%, card busy 93%, hitches 3, written …\benchmarks\bench-downtown-20261210-211405.json
```

## Comparing runs

- Compare runs of the same route, with the same warm-up and length.
- **Started with the game** (`LARP_BENCHMARK`, seeded by default) is the
  cleanest: the world's state before the run and its random draws are
  the same. Traffic still steps with the measured frame time, and streaming
  runs as fast as the disk allows, so runs are close, not identical.
- **From the menu mid-session**, what is already streamed in, the traffic and
  the pedestrians differ from run to run. Compare runs from the same session.
- A first run after a driver or build change compiles pipelines as it goes;
  the results list the frames that had compiles in flight. Run it twice and
  read the second.

**The route changes the game's state while it runs** (time, weather, place).
It is given back afterwards, but do not save during a run.

## For the native settings page

`larp_hle::benchroute::benchmark` is what the menu calls:
`available()`, `running()`, `request(route, settings)`, `cancel()`, and
`DEFAULT_ROUTE`. Labels: `bench.menu.label`, `bench.menu.run`,
`bench.menu.cancel`, `bench.menu.unavailable`, `bench.menu.about`.
