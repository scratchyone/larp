# Scene library (HOME-3153, SCR-1746)

A fixed set of scenes that the headless replay captures and the in-game
integration runs share by name. Every scene is a benchmark flight
(`LARP_BENCHMARK=<scene>`) of a scene in `library.ini`, with a paused clock,
held weather, a wanted level of 0, `LARP_BENCH_SEED` pinning the world's
randomness from the first frame, and the path camera flown on the wall clock.

| File | What |
|---|---|
| `library.ini` | The scenes' places, clocks and weathers (the bench route's scene format). Built-in copies are pinned here too. |
| `scenes.json` | The manifest: scenes by batch, the defaults (seed, warm-up, measured seconds, shots, capture moment and length, oracle), limits (times, disk), log checks, planned scenes and what each one still needs. |
| `suite.ps1` | One command on windy, run by the batch runner (HOME-1557): `-Mode integration` (a batch in one boot) or `-Mode capture` (one boot per scene plus a trimmed, verified replay). |
| `scenelib.py` | The verdicts: frame-time stats, card-busy ms, log checks, picture checks, drift against a baseline run. |
| `test_scenelib.py`, `test_suite.py` | Tests (python3; the suite's tests use pwsh and a stand-in larp.exe). |

## Batch 1

| Scene | Look | Clock, weather | Copy of |
|---|---|---|---|
| `city_day` | Downtown, 40 m over the ground, 2400 m square at 30 m/s, the camera sweeping | 12:00, sunny | `downtown` |
| `city_night_rain` | Shore Drive walk at eye level, held 8 s at the Ocean View Hotel | 21:30, am_heavyrain | `reflections` |
| `marina_water` | Low pass over Vice Beach Marina's basin into the sun | 17:30, sunny | `reflections_water` |
| `golf_foliage` | Glide 3 m over Leaf Links Golf Club towards the towers | 13:00, sunny | `lod_foliage` |
| `beach_storm` | Beach walk 2.5 m up, west through the palms | 16:00, am_thunder_storm | `volumetrics` path |

Defaults: seed 1, 10 s warm-up, 30 s measured, shots at 12 s and 30 s of each
flight, a capture window at 12 s (the first shot's view) of 90 frames, and the
live golden oracle on its first 6 frames (`window:6`, from HOME-3145). Frame
generation off.

## Running (windy, batch runner only)

```
powershell -NoProfile -ExecutionPolicy Bypass -File tools\scenelib\suite.ps1 -Mode integration -Boot <boot.json> [-Batch 1 | -Scenes a,b] [-Baseline last|<run dir>] [-Accept]
powershell -NoProfile -ExecutionPolicy Bypass -File tools\scenelib\suite.ps1 -Mode capture     -Boot <boot.json> [-Batch 1 | -Scenes a,b] [-OneBoot] [-NoReplay]
```

`boot.json` is the runner's normal boot: `exe` (the DLL under test is
`larp_engine.dll` beside it), `args`, `cwd`, `env` (game dir, skip-movies,
save) and `root` (where runs, captures and `index.json` live). `-DryRun`
prints each boot's env without booting. The last stdout line is
`DONE <dir> <verdict>` or `FAIL <reason>`.

- **integration**: one boot, `LARP_BENCHMARK=<the batch>` as a playlist. Per
  scene: average fps, 1 % and 0.1 % lows, p50/p95/p99 and longest frame,
  hitches, card-busy ms (frame minus card idle) p50/p95, GPU/CPU/cap split,
  frames with pipelines compiling, shot pictures (not black, not flat; with a
  baseline, thumbnail drift), and log checks (`log_checks.fail` / `warn`
  counts). Shot frames (+-150 ms) are left out of the stats. Expected wall
  time: boot to world plus about 1 min a scene.
- **capture**: per scene one boot with `LARP_REPLAY_CAPTURE`,
  `LARP_REPLAY_LEAN=1`, `LARP_REPLAY_WINDOW=route:12`, `LARP_REPLAY_AFTER=90`,
  `LARP_REPLAY_ORACLE=window:6`, stopped at `replay capture: done`, then
  `larp.exe replay` with `LARP_REPLAY_TRIM=1 LARP_REPLAY_VERIFY=1` from
  `<root>\bin`. With `-OneBoot` (HOME-3048's multi-window captures) the
  whole batch is one boot: `LARP_REPLAY_WINDOWS=<n>`, each scene's route
  start arms the next window (`card-<i>.pack`), the oracle takes the first 6
  frames of every window, and each window is replayed on its own with
  `LARP_REPLAY_WINDOW_INDEX=<i>`. A PASS becomes the scene's current capture;
  a capture folder's payload is deleted once no current scene is in it (logs
  and summaries kept). Captures are refused when
  the library would pass `limits.library_bytes` or the drive would fall under
  `limits.drive_free_floor_bytes`; a capture passing `limits.capture_bytes`
  is stopped.

Early stops (exact PID only): any `log_checks.stop` line (device removed, a
panic, the route stopped or off, a broken playlist, the capture stream or card
state failing), a scene over `limits.scene_s`, PlayGTAVI.exe running.

## Verdicts

PASS, REVIEW (a picture flag, a missing shot, or drift against the baseline
beyond 5 % average fps, 10 % 1 % low or 8 % card-busy p50) or FAIL (a scene
not measured, a fail-check log line, the boot not ending cleanly). One run per
build, so drift is a flag to look at, not proof of a regression: confirm with
the replay A/B (tools/replay/ab.ps1) or repeated runs.

Game data (captures, pictures, logs) stays on windy under `root`; only the
summaries' numbers leave it.
