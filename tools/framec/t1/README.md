# T1 census analyzer (prototype)

How much of each frame's GPU time is exactly redundant frame to frame, measured on
frame tapes (tape v0, SCR-1641 DESIGN section 4, with HOME-3005's output hashes).
This Python prototype pins down the semantics and the known-answer tests; the T1
analysis in the Rust `framec` crate is the port of it.

    python3 analyze.py <capture> [--jitter-off <capture>] [--lags 1-64] [--out dir] [--nodes]
    python3 synth.py <dir> [--scene still|walk|pan] [--no-jitter] [--period 8]   # synthetic tapes
    python3 -m unittest test_t1

Outputs `summary.md` plus `levers.csv`, `frames.csv`, `categories.csv`, `programs.csv`,
`gap.csv`, `alignment.csv` (and `nodes.csv` with `--nodes`, which names programs: keep it private).

- **U**: ms of passes whose every written span hashes equal to the aligned pass's in
  frame f−k (upper bound).
- **P**: ms of passes whose every cmd is provably same: kind/programs/shape and root
  constants equal, each read byte proven equal (read hash, dirty journal for bytes no
  card write produced, producer chain for bytes a card write produced), u = false.
  Modes: `key` (producers must be provable), `cutoff` (or the producer's output hash
  is unchanged), `cutoff_u` (u=true cmds count when U says the outputs are equal).
- **lag k / k-entry memo**: comparing with frame f−k; the best over lags 1..k is what a
  memo keeping each pass's last k results skips. Retained memory and restore-copy bytes
  are reported; restore ms are bandwidth estimates.
- **Gap U − P** by first cause: unaligned, structure, root_constants, cbv_bytes,
  cpu_written, cpu_moved, card_input, reads_unknown.
- **Alignment**: per frame pair, exact-key anchors, then (kind, programs, shape, target
  sizes), then (kind, programs, target sizes) inside the gaps, so inserted draws and
  ping-pong targets do not shift the rest.
