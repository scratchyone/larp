# The benchmark route (`LARP_BENCH_ROUTE=downtown`)

A fixed flight over the city, the same on every run and every machine, for
comparing builds and settings. Off unless the variable is set; with it unset
nothing is hooked. Game build 1.0.2.1 only: on another build, or if any of the
title's code it uses is not as expected, the log says why and nothing is
placed.

## What it does

1. Load a save as usual. When the player appears in the world, the route waits
   15 seconds, then:
   - sets the clock to 12:00 and pauses it, sets clear weather and holds it,
     caps the wanted level at zero (a police chase would make every run
     different) and makes the player invincible;
   - holds the player 300 m over the route's corner (-2600, -1000) until the
     ground there has streamed in (up to 180 s), then puts a small car on it
     and the player in the car.
2. The flight: around a 2400 m square at 30 m/s, 40 m above the ground
   (followed and smoothed), the car's collision off, the camera sweeping 60
   degrees each way every 6 seconds. One lap is about 320 s; it keeps lapping.

Traffic and pedestrians still differ from run to run; the places, the height,
the speed, the light and the weather do not.

**It changes the game's state** (time, weather, the player's place and car).
Use a copy of your save folder and do not save during or after a route run.

## Measuring a lap

The log marks the start and each lap:

```
bench route: downtown: start (corner -2600 -1000, 2400 m square, 40 m up, 30 m/s, a lap about 320 s)
bench route: downtown: lap 1 at 320 s
```

Leave the first 30 seconds after `start` out (first use of the area's
pipelines and textures), then give that window to `tools/frame-report`:

```
python tools/frame-report/frame_report.py play.log <start + 30 s> <start + 320 s> lap1
```

Compare route runs with route runs only: the route runs a little code on
every script frame, so a free-roam run is not the same measurement.

## A still view, empty streets

`LARP_BENCH_HOLD_S=<seconds>` holds the flight at that moment of the lap
(0 to 320): the car stays in the air at one place and heading, the camera
at one angle of its sweep. `LARP_BENCH_EMPTY=1` holds pedestrian and
traffic density at 0 every frame (no new spawns; actors already near stay).
Both only act with `LARP_BENCH_ROUTE=downtown`. TAA/upscaler jitter,
particles, foliage, water and clouds still move, so compare averaged or
perceptual metrics, not exact pixels.

## If it stops

`bench route: stopped: <why>` and the player is given back to the game (its
freeze and collision undone). Causes seen or guarded against: the ground at
the corner not loading in 180 s, the script thread the route runs in ending,
a fault inside one of the title's functions (caught; the route stops, the
game goes on, but its state may be odd: restart before measuring again).

## How it works

The route calls the title's script functions (natives) the way its own
scripts do, from the title's script update: an entry hook on PLAYER_PED_ID's
handler, which nearly every script calls every frame, takes one step of the
route per game frame in one elected script thread. Each native's handler is
found at its 1.0.2.1 offset and checked to be that native (the id its error
path writes) before anything is hooked; every call runs under an exception
guard. Code: `crates/larp-hle/src/benchroute.rs`.

## Credits

Ported from VIctory-xmem's benchmark route (GPL-3.0). The script hook, the
native-call guard, the thread election and the vehicle spawn follow ViceHook
(<https://github.com/0x000NULL/vicehook>, MIT, Copyright (c) 2026 Ethan
Aldrich); the flight follows ViceMenu's `flybench`. The native ids and argument
layouts follow the NativeDB carried by ViceHook's `sdk/inc/natives.h` (CC BY
4.0).
