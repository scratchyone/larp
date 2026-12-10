# framec

Offline whole-frame compiler analyses over larp frame tapes: one command
turns a capture into a dataflow IR of every command of every captured frame
and prints what each whole-frame transform would remove, with per-node
evidence in CSVs.

```
cargo run --release -- <tape-dir>                 # report + <tape-dir>/framec-out/*.csv
cargo run --release -- gen /tmp/t --frames 30     # synthetic heavy frames (~11.7k commands each)
cargo test --release
```

Standalone crate (own `[workspace]`), no Windows or GPU dependencies.

## Input

Tape v0.1 (SCR-1641 DESIGN.md section 4; v0 also read): `tape-<frame>.jsonl[.gz]`
per frame, `late.jsonl[.gz]` merged by each line's `f`, optional `meta.json`.
Given a folder of `tape-<first>-<unixtime>/` captures, the newest is used.
`wait`/`signal` lines (or v0 inline `waits`/`signals`) order the queues;
`untaped` lists become unknown-access nodes. Lenient: unknown line types and fields are kept
(`Node::extra`) or counted. Read in addition to v0:

- `{"t":"oh","l":..,"i":..,"oh":..}` lines are joined onto their command;
  `oh` is `[[w_idx,"hex"]]`, `[[w_idx,"hex",[mip,slice]]]` or one hash.
- `wf` (alias `mw`): spans the command certainly overwrites. Only `wf`
  counts when the tape has any; a tape with none falls back to clears,
  copies and resolves overwriting their whole `w` (warned).
- `{"t":"present","span":[s,e]}` and meta `present`: the presented image.
- meta / line `cpu_readable`: memory the CPU may read (always live for T2).
- `det: false`: program known not to be deterministic.

## IR (`ir.rs`)

Nodes in one linear order: per frame a host node (the CPU's dirty spans),
then submissions by `seq`, their lists, each list's commands by index,
unsubmitted lists after (warned), a present node. Edges: RAW to the last
writer of each read byte, WAW to the last writer of each written byte, WAR
from each reader since then; exact per byte through an interval map
(`spanmap.rs`). An unknown-access command (`u`) is ordered against
everything and never counts as a writer. Fences give each node a vector
clock over the queues, so `happens_before` is exact and unfenced
cross-queue dependences are reported. Per node: `rd` / `wprior` (last
writer of each read / written byte, possibly in an earlier frame),
`unk_before`.

## Analyses

- T1 temporal memoization (`t1/`, `framec t1 <tape-dir> [--jitter-off <dir>]
  [--lags 1-64] [--period N] [--nodes]` writes `<tape-dir>/t1/summary.md` + CSVs):
  each command aligned with frame f-k (`t1/align.rs`: exact-key anchors, then
  role keys with target sizes, so inserted draws and ping-pong targets keep
  the rest aligned); U = passes whose output hashes (`oh`) equal the aligned
  pass's; P = passes provably equal from inputs (root constants, read hashes,
  dirty journal, aligned producers: strict, with early cutoff on producer
  output hashes, and with unknown accesses resolved); gap U-P by cause,
  k-entry memo over lags with retained memory, in-place vs restore, tile
  hashes (`oht`), pass categories from `rtd`/`dsd`/`wd`, top programs, and a
  jitter-off capture side by side. The report's T1 section is the lag-1 summary.
- T2 dead work (`dead.rs`): backward liveness over the whole capture.
- T3 scheduling (`sched.rs`): levels, width histogram, critical path,
  and title / levels / async / work-graph models over drain, width and
  per-dispatch overhead ranges. Models, not measurements.
- T4 locality (`locality.rs`): producer->consumer pairs by kind and grid,
  L2 reuse today vs after hoisting consumers next to producers.
- Structure (`structure.rs`): frame hashes exact / modulo arguments /
  program multiset, guard misses, per-list recurrence.

Timing (`timing.rs`): timestamps when present, else a cost model (medians
per kind|programs from a timed tape or a CSV, class defaults, launch cost).
`share_ms` splits busy time among concurrent commands.
