# gpuprof A/B differ

Compares two arms of gpuprof JSON captures (`gpu-profile-<frame>.json`,
schema `larp-gpuprof-1`) and prints a Markdown report: totals, per-pass and
per-pipeline ms deltas with noise bounds, each capture's provenance
(VALID / INVALID / UNPROVEN), and one summary line. Python 3.9+, stdlib only.

    python3 gpuprof_ab.py -a runA1/ runA2/ runA3/ -b runB1/ runB2/ runB3/ \
        --label-a b13 --label-b mesh-vs --name "C3 mesh->VS" --json ab.json > ab.md
    python3 gpuprof_ab.py A.json B.json --summary-only
    python3 -m unittest

A folder argument takes every `gpu-profile-<frame>.json` in it (not
`gpu-profile-latest.json`, which duplicates the newest one).

## What it computes

- **Δ = B − A**, negative means B is faster. Each key's value per capture is
  the sum of its stretch times; a key missing from a capture counts as 0 ms
  there, and the `seen A/B` column says how many captures had it.
- **Noise bound:** Welch's t 95% interval on the mean delta, so it needs at
  least 2 captures per arm (3+ recommended). `verdict` is `B faster` /
  `B slower` when the interval excludes 0, else `noise`. With one capture per
  arm there is no bound. The interval covers capture-to-capture variance only,
  so arms must be captured on the same route/camera (`LARP_BENCH_SEED`, the
  bench path) for it to mean "the change". With hundreds of rows, some small
  rows will clear 95% by chance; trust totals and the big movers.
- **Passes:** runs of consecutive stretches with the same `pass`, keyed by
  queue and pass name (or the stretch name when there is no pass), summed per
  name: the text report's pass table, aggregated.
- **Pipelines:** keyed by the title program hashes (`ms … + ps …`), so they
  match across translator builds.
- **GPU busy** per queue is the union of list spans, the text report's
  "GPU frame … busy" number. Stretches named `gpuprof: …` (indirect-args
  readback) are the profiler's own work and are left out of the pass and
  pipeline tables and of "title work".

## Provenance (HOME-2973's gate)

The JSON part of `gpuprof::provenance::Summary::reasons` is recomputed:
fallback-old-gen pipelines, calls not on new-gen, stretches not wholly
new-gen, dropped marks or lists not read back. The JSON does not carry the
mid-window record (pipelines created or swapped in the retrospective
window), so the tool reads the provenance line from a text report or log
(`*.txt`, `*.log`) beside the JSON, inside the section whose
`=== gpu_profile: … (frame N) ===` header matches the frame.

- **VALID**: the JSON is clean and the text report says VALID with
  created=0 and swapped=0.
- **INVALID**: any reason fires (also when the text report and the JSON
  disagree).
- **UNPROVEN**: the JSON is clean but no matching text report was found.
  Keep the text next to each `.json`: `gpu-profile-latest.txt` is
  overwritten by the next capture, so copy it out right after each one, or
  copy the larp log (it holds the same text for every capture).

The A/B is VALID only when every capture in both arms is VALID; anything else
is marked "not Frontier evidence" in the summary line.
