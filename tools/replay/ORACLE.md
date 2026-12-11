# Replay regression oracle (HOME-3152, SCR-1745)

Does a candidate build (an engine DLL and/or `LARP_*` switches) render the capture library the way the
base build does, and where does it first part ways? One command on any Windows box with an NVIDIA card
and the captures:

```
powershell -NoProfile -ExecutionPolicy Bypass -File tools\replay\oracle.ps1 -Manifest oracle.json [-Python "wsl -e /home/me/venv/bin/python"]
```

The manifest format is in `oracle.ps1`'s help. Both DLLs must contain the replay player (`larp replay`)
and the probe (`crates/larp-gpu/src/replay/probe.rs`).

## What it does per capture
1. **Golden.** The base build plays the capture twice (hidden, `--repeat=1`); the plays are kept per base
   DLL sha + env + frames (`golden` root, default `<library>\.golden`) so later candidates reuse them.
   The second play is the base's own determinism: a frame where the base differs from itself is
   INCONCLUSIVE, never blamed on the candidate.
2. **Candidate.** One play. `oracle.py compare` checks every frame's card-state hashes (`oracle.tsv`:
   every title resource the card holds, plus the picture).
3. **First difference.** For the first differing frame, both builds play again with
   `LARP_REPLAY_CHECKPOINTS=<frame>` (a card snapshot after every submission → `checkpoints.tsv`,
   `submissions.tsv` with each list's PIX passes) and `LARP_REPLAY_DUMP=<differing pieces>` (raw dumps with
   their format). `oracle.py bisect` finds the first differing submission, then binary-searches its work
   calls (draws, dispatches, copies, clears) with `LARP_REPLAY_CUT` plays: about log2(calls) pairs.
4. **Verdict** (`oracle.py verdict`) under the tier, with HOME-3061's perc-verify on differing pictures
   (HDR-FLIP, Δnits, PQ steps, NaN/Inf, highlight and 1-px geometry checks, heatmaps with `"maps"`), byte
   heatmaps of differing intermediate targets, the capture's live golden (`golden/`, HOME-3145) and live
   PNGs (`png/`) where present.
5. **Library summary**: `summary.md|json`, the worst capture's verdict.

## Tiers
| tier | for | passes when |
|---|---|---|
| `exact` | refactors, perf, translator rewrites meant to be bit-exact | every hash of every frame equal (EXACT) |
| `perceptual` | `LARP_PERCEPTUAL` (HOME-3054) | depth/twins and buffers/int/typeless targets equal; float colour may differ; picture passes perc-verify (PASS), REVIEW → Rachel's eyes; an exact piece differing only after a colour target did is REVIEW `propagated-unproven` (order stands in for read sets), before it FAIL; the picture's error over frames must plateau (growth FAILs) |
| `fix` | correctness fixes meant to change output | never gated on equality: CHANGED with where and how much; FAIL on new NaN/Inf |

HOME-3054's rulings not yet implemented (they need facts the tape does not give yet): typeless pieces become
`depth` with any DSV/depth view and `colour` when every view is a colour format; propagation proven by the
writer's read set; a propagated buffer used as indirect args/counts, index/vertex buffer or predication/query
source FAILs; temporal history found by read-before-write across frames, with the plateau test on those.

**Trivial pictures** (HOME-3048, 2026-12-11): a frame whose picture on either side is ≥ 99% black or has a
mean Rec.709 luminance under 2.0/255 (the same constants as `larp_gpu::replay::png::{ZERO_SHARE, DARK_MEAN}`)
is TRIVIAL under every tier, never EXACT/PASS/CHANGED. Without numpy/Pillow the check can't run and an
otherwise passing frame is INCONCLUSIVE.

Thresholds are perc-verify's (`THRESHOLDS` in `tools/perc-verify/perc_verify.py`; owner HOME-3054).
`frames.csv` per capture is the dataset for tuning them.

## Also
- `ab.ps1` (HOME-3144) prints `correctness=<verdict>` on its DONE line (tier from the manifest's `"tier"`,
  default `exact`); no probe or bisect there.
- `LARP_REPLAY_*` are runtime-only for the pipeline manifest, so probe and cut plays stay warm.
- A checkpoint drains the card after every submission of its frame. Compare a checkpointed play's
  frame-end hashes with a plain play's if a difference only shows up under probes.
- Tests: `python3 tools/replay/test_oracle.py` (picture tests need numpy + flip-evaluator),
  `PWSH=pwsh python3 tools/replay/test_oracle_ps.py`, `replay::probe::tests` (Wine).
