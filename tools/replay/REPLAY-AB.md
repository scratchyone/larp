# Replay A/B (SCR-1658): runbook section

Written by HOME-3144 for project-home/handoffs/SCR-1658/REPLAY-AB.md. HOME-3048 merges it once replay is
byte-identical. Tools: `tools/replay/ab.ps1` (the driver on windy), `tools/replay/abverdict.py` (the verdict,
plain python3), `tools/replay/ab.example.json` (a manifest).

## What an A/B in replay measures

A replay plays the title's recorded D3D12.X calls again through a given engine DLL, headless, with no title
code running. The title's calls, its title memory and the window's frames are fixed by the capture. Only the
layer and the card underneath change. So a replay A/B measures **what the layer makes the card do with the
same title work**: card (GPU) time per frame and per pass, and whether the output is the same.

### Moves to replay (use it instead of a boot)

| Change | Why replay fits | Notes |
|---|---|---|
| Shader translator changes (larp-shader, emit rules) | Same programs, new DXIL: per-pass card time and pictures compare directly | The shader cache is keyed by translator, so arm B translates on its warm-up play |
| Replacement shaders (`LARP_SHADER_REPLACE=<folder>` per arm) | Same DLL, two shader sets | Set the folder in each arm's env |
| Layer-only GPU work: barriers, batching, state elision, draw batching, async compute splits (`LARP_OPT_*` toggles), descriptor and copy handling | The card work changes, the title's does not | Check the "work order" line: B may legitimately record different stretches |
| "Should not change pixels" refactors | Output equality is bit-exact per frame (oracle.tsv card state + present) | Expect `A-vs-B SAME` |
| Driver or card settings, run as two arms of the same DLL | Same work, other execution | |

### Stays a live boot

| Change | Why replay can't answer it |
|---|---|
| Anything needing live input or a new place (camera, gameplay, a new area) | The capture fixes what the title drew |
| Streaming, residency, stream pager, IO, memory budgets over time | The title's streaming decisions do not run; the window's data is restored from the capture |
| CPU timing: the title's threads, the layer's recording cost, submission, frame pacing, present/vsync, waits and stalls | One player thread records every list in the run's order; frame waits never sleep; no present pacing. timing.csv is card time only |
| Hitches and stall fixes | Rachel's rule: proven in real play with the wait lines, not on a bench |
| Changes to what the title is told (HLE/runtime, larp-hle answers, title-memory layout, forced addresses) | The title's calls are recorded; a changed answer would have changed them |
| Recorder or capture-format changes | Need a new capture |
| DLSS / frame generation quality, upscaler history | Out of the bit-exact bar; history is not captured (HOME-3048 report) |
| Shader compile stalls / cold-cache behaviour | Pipeline creation is in the creation stream, before the timed window, and warm-up plays fill the caches on purpose |
| Audio, input, anything not D3D12 | Not captured |

Replay's own differences from a live frame (equal for both arms, so the A/B holds, but absolute numbers are
replay numbers, not game numbers): PIX forwarding is forced on, which flushes held draws at each marker
(HOME-3059); every list is recorded on one thread; frame 0 is never timed.

## Run it

Through Captain Neon (HOME-1557)'s batch runner on windy only. Never start one by hand.

1. Write a manifest (copy `tools/replay/ab.example.json`): the capture, the stub `larp.exe`, the two arms
   (`dll` + `env`), `repeats` (5), `frames` (the window), `warmup` (1), `timeout_seconds` (300), env common to
   both arms (`LARP_GAME_DIR` as in the normal run, `LARP_REPLAY_TRIM=1` for a trimmed capture). Keep every
   path on `C:`; never touch `C:\larp\data`.
2. Run:
   ```
   powershell -NoProfile -ExecutionPolicy Bypass -File <larp>\tools\replay\ab.ps1 -Manifest <ab.json>
   ```
   Options: `-Out <dir>` (default `C:\larp\scratch\scr1658\ab\<name>-<yyyyMMdd-HHmmss>`), `-Repeats N`,
   `-Frames a:b`, `-Python <exe>`, `-NoVerdict`.
3. What it does: copies the stub and each arm's DLL into `<out>\bin-A` and `<out>\bin-B` (sha256 of each in
   `ab-runs.json`); plays `warmup` discarded runs per arm; then `A B A B ...` (or `"order": "ABBA"`), each
   `larp.exe replay <capture> --out=<out>\runs\<arm>-rNN --repeat=1 [--frames=a:b]` as its own process with
   the arm's env (secrets stripped; `null` removes a variable; `LARP_SHADER_REPLACE` defaults to the stub
   folder's `shader-replace\`). It then runs `larp replay-diff` for A-vs-B, A-vs-A, B-vs-B and golden-vs-A/B
   (when the capture has `golden\`) and `abverdict.py`.
4. Safety: each run is stopped by exact PID past `timeout_seconds`; everything stops at once if `PlayGTAVI.exe`
   runs or a run shows a window.
5. Results: the last stdout line is `DONE <out> VALID|NOT VALID, <n> significant pass changes` or
   `FAIL <reason>`. `<out>\summary.md` and `summary.json` hold metrics only (no game data) and may be mirrored
   to Drive. Pictures, diffs, tapes and logs stay on windy.

`abverdict.py` also runs on its own (windy or a boat): `python3 abverdict.py <out>` or
`python3 abverdict.py --a <run> <run> ... --b <run> <run> ... [--golden <capture>]`.

## Reading the verdict

- A sample is one play (one `runs\<arm>-rNN`). A key is `(queue, pass)`; `pass` is the title's open PIX
  events on that list joined by `/` (else the draws' targets; `(none)` where neither applies). Its value in a
  frame is the sum of its stretches' ms.
- Per key: the median per arm, `B-A`, and the **noise floor** = the larger of the two arms' own spreads
  (max - min over that arm's samples: the largest difference two plays of the same build showed).
- **Significant** = `|B-A|` > noise floor, > `--min-ms` (0.01), and a Mann-Whitney U test separates the
  samples at p <= `--alpha` (0.05). With 3 samples per arm the smallest possible p is 0.1, so the verdict says
  "too few repeats": use at least 4 per arm, 5 recommended.
- The headline table is per pass over the whole window (each sample's mean per frame). The per-frame tables
  follow: frame span and queue totals, and the largest significant per-frame per-pass changes. The JSON has
  every key and frame.
- `frame span` is first begin to last end over both queues; it is only meaningful when both queues were
  calibrated to the CPU clock (else each queue starts at its own 0).

## Validity check (before believing a number)

1. **A/A first** on a new capture, driver or windy change: the same DLL in both arms. Expect 0 significant
   passes, `A-vs-A SAME` and `B-vs-B SAME`. A significant A/A pass means the floor is wrong for that pass.
2. **The verdict says VALID**: every run exited 0, every sample timed the same frames, the work (lists,
   passes, marks) was the same across one arm's repeats, and no arm's output differs between its own repeats
   (replay nondeterminism makes per-frame equality meaningless).
3. **golden-vs-A SAME** shows the replay of arm A reproduces the captured run for this window. Until it does,
   the numbers are timings of the replay, not of the game.
4. **Expected equality**: a change that should not change output needs `A-vs-B SAME`. A translator or shader
   change that changes pixels shows the frames and the largest per-pixel difference in `diff\A-vs-B\`.
5. **Same work**: if the summary notes that A and B did different work in some frames, per-pass rows there
   compare different stretches. Look at the pass totals and the frame span instead.
6. **Drift**: the runs table lists wall time in run order. A trend across the run (thermal, another job on the
   card) argues for `"order": "ABBA"` and a rerun.
