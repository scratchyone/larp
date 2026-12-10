# frame-count-audit

Finds every reader of the title's frame counters in `game_scarlett_master.exe`
1.0.2.1 and sorts it by what it does with the count, so we know which ones
must stay per frame at 40/60/120 fps, which ones should follow wall time, and
which ones don't matter. The full taxonomy and why each class lands where it
does are in `reports/HOME-2926.md` (Captain Neon's drive).

The title's timer (`+0x22264d0`) gives each time set a millisecond count, a
frame count (the u32 after it) and a step. `LARP_TIME_STEP=measured` keeps the
step real at any rate (HOME-2909). Code that counts *frames* never reads the
step, though: leonida counts about 690 readers of the game time set's frame
count at `+0xabbef44`.

## Run (on the machine that has the executable)

```sh
uv run tools/frame-count-audit/frame_readers.py "C:\path\to\game_scarlett_master.exe" --kin --out frame-readers-out
```

Without uv: `pip install pefile capstone numpy`, then `python frame_readers.py ...`.

It reads the executable and never writes to it. If the bytes at the known
1.0.2.1 sites differ, it refuses to run (pass `--any-build` to look anyway). The
scan itself takes a few seconds; decoding the functions it finds takes about a
minute at most.

- `--counter 0x...` audits another counter (repeatable). The default is `+0xabbef44`.
- `--kin` also audits every field in the time-set window that the timer
  read-modify-writes (the other time sets' frame counts).
- `--window LO HI` sets the range whose rip-relative accesses get tabulated.

## Outputs

- `summary.md` / `summary.json`: counts by verdict and class, the window's fields
  (reads/writes/addr per address, which is how you see the time-set layout),
  whether El1xr's seven counts were found, and any stamp families whose
  sites disagree on a verdict.
- `sites.csv`: one row per site: rva, function, class, verdict, detail, the
  count with its immediate's rva/width/opcode, the stamp field, and up to 24
  lines of disassembly.
- `scale_candidates.json`: every `SHOULD_SCALE` site whose count is an
  immediate, already in `larp_game::hooks::FrameCount`'s shape. Review each one
  before it goes into larp. A candidate is a lead, not proof.

## Verdicts

| verdict | meaning |
|---|---|
| `MUST_NOT_SCALE` | parity/ring/table index, `frame == stamp`, last-frame checks, short settle windows, seeds, `>> k` schedulers |
| `SHOULD_SCALE` | `frame - stamp` against at least 15 frames, frames × constant blends, look-backs and deadlines of at least 15 frames |
| `TIME_CORRECT` | frames × the time set's own step: wall time once the step is measured |
| `HARMLESS` | the timer's own write, a stamp store (its meaning comes from the compares on that field) |
| `NEEDS_REVIEW` | absolute compares, ordering against a stored frame, call arguments, address taken, getters, unfollowed |

The dataflow is linear and stays inside one function. It follows the loaded
register (and its copies) up to a `ret`, an unconditional `jmp` or a call, and
it follows one level of getters (functions that return the count). Branches
aren't merged, so a classification is the first use it meets on the
fall-through path. That's why `NEEDS_REVIEW` exists and has to be read by a
person.

## Tests

`pytest tools/frame-count-audit` builds a small PE with one function per class
(assembled with keystone, with `.pdata`), then checks each class, the
immediate locations, the getter pass, the build check and the outputs.
`pip install keystone-engine pytest` first.
