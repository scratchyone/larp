# wg-bench

Thousands of tiny compute dispatches as D3D12 `Dispatch()` calls against one
work graph launch (`DispatchGraph()`), on the same work, timed with GPU
timestamps and checked word for word against a CPU reference. The host side
of the graphs is `crates/larp-gpu/src/workgraph/exec.rs`, built into this
program unchanged.

Default work: 3,000 dispatches of 1-4 groups of 64 threads over 32 programs,
switching program every 1-7 calls; the chain modes cut them into 15 levels
where each dispatch reads one of the level before.

| mode | what one go records |
|---|---|
| `dispatch` | 3,000 `Dispatch`, program set on change, arguments as root constants |
| `dispatch-uav` | the same with a UAV barrier after every dispatch |
| `graph-multi` | one `DispatchGraph`: a CPU record per dispatch into its program's entry node |
| `graph-fanout` | one `DispatchGraph`: one record into a root node that fans the dispatch table out on the GPU |
| `dispatch-chain` | 3,000 `Dispatch` with a UAV barrier between the 15 levels |
| `graph-chain` | one `DispatchGraph`: per-level fan-out nodes and joins (last group of a level launches the next) |

Output: one CSV line per mode (`gpu_ms_median`, `gpu_ms_min`,
`cpu_record_us_median`, `wrong_words`), then summary lines. Exit code 1 if any
mode's output differs from the CPU reference, 2 if the device has no work
graphs.

## Build

```sh
# shaders (committed in shaders/bin; DXC 1.8.2403+, checked with 1.10.2611)
DXC=/opt/dxc/bin/dxc DXV=/opt/dxc/bin/dxv shaders/build.sh
RUSTUP_TOOLCHAIN=1.98.1 cargo xwin build --release --target x86_64-pc-windows-msvc
```

## Run

Needs the Agility SDK (1.613 or later; the program exports 620) in `.\D3D12\`
next to `wg-bench.exe`, and a driver with work graphs tier 1.0.

```
wg-bench.exe                 # all modes, 20 timed iterations after 3 warm-up
wg-bench.exe --only graph-chain --iters 50
wg-bench.exe --debug         # D3D12 debug layer
wg-bench.exe --warp          # WARP (with a work-graphs WARP d3d10warp.dll)
```

Options: `--dispatches N`, `--pipelines N` (1-32), `--levels N` (1-15),
`--iters N`, `--adapter N`.
