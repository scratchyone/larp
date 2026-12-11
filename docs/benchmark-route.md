# The benchmark routes (`LARP_BENCH_ROUTE=<route>`)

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
     ground there has streamed in (up to 180 s), then hides the player and
     switches the picture to a script camera of the route's own (a *path
     camera*).
2. The flight: the camera itself goes around a 2400 m square at 30 m/s, 40 m
   above the ground (followed and smoothed), sweeping 60 degrees each way
   every 6 seconds, its corners rounded (its place and look averaged over 2 s
   of the path). One lap is about 320 s; it keeps lapping.

No car is made and nothing carries the camera, so nothing is in the middle
of the picture and nothing has physics to tumble with. The player goes along
4 m behind the camera, hidden, frozen and without collision, and the title's
streaming focus is put on the camera (SET_FOCUS_POS_AND_VEL, with its
velocity), so the world streams in and fills with traffic and pedestrians
around the camera as it would around the player. At the end the player is
shown again and the focus given back.

Traffic and pedestrians still differ from run to run (see `LARP_BENCH_SEED`
below for what can be pinned); the places, the height, the speed, the light
and the weather do not.

**It changes the game's state** (time, weather, the player's place).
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
(0 to 320): the camera stays at one place and heading, at one angle of its
sweep. `LARP_BENCH_EMPTY=1` holds pedestrian and
traffic density at 0 every frame (no new spawns; actors already near stay).
Both act with any route. TAA/upscaler jitter,
particles, foliage, water and clouds still move, so compare averaged or
perceptual metrics, not exact pixels.

## Showcase routes

Five more routes, each a path camera moving slowly and smoothly at eye level
(1.7 m above the ground, 2.5 to 3.5 m over water and grass) through one
scene, close to what it shows, for picture A/B (a wipe or a side-by-side
video) of one group of settings. Each goes there and back along its path:

| Route | Where, when | The settings it shows |
| --- | --- | --- |
| `reflections` | A walk north up Shore Drive (Ocean Drive) on the park-side pavement at 2.5 m/s, looking north-west across the wet road at the hotel fronts and their neon, held 8 s at the Ocean View Hotel; 21:30, heavy rain (puddles, wet asphalt, glass). A lap about 308 s. | `reflection_quality`, `ssro_sample_count`, `LARP_DLSS_RR=1` + `LARP_DLSS_RR_DENOISERS=spatial` |
| `reflections_water` | A low pass over the basin of Vice Beach Marina, 3.5 m over the water at 3 m/s, looking west-south-west into the low sun's glitter and along the boats; 17:30, sunny. A lap about 127 s. | `water_reflection_res_x/y`, `reflection_quality`, `ssro_sample_count` |
| `shadows` | A walk north through the park on Shore Drive's beach side at 1.8 m/s, looking west at the palms' shadows on the grass and the hotel fronts, held 10 s across from the Ocean View Hotel (144.9 s to 154.9 s of the lap); 09:30, sunny. A lap about 379 s. | `shadow_soft_shadows`, `rt_local_shadows` |
| `lod_foliage` | A glide 3 m over the fairways of Leaf Links Golf Club at 3 m/s, looking south-east past the trees to the Washington Beach towers; 13:00, sunny. A lap about 307 s. | `lod_scale`, `grass_lod`, `tex_lod_scale_*`, `LARP_MIP_LOD_BIAS`, `LARP_FORCE_ANISO` |
| `volumetrics` | A walk along the beach at 2 m/s, 2.5 m up, looking west into the low sun through the palms and the gaps between the hotels; 18:45, mixed clouds. A lap about 304 s. | `volumetrics_raymarch_resolution_unclamped` |

The scenes are in `crates/larp-hle/src/benchroute/showcases.ini`. Their
places come from the GTA VI community map (map.gtadb.org, CC BY 4.0; Shore
Drive's line fitted through its hotel pins) and have not been looked at in
larp yet. At eye level a few metres matter (a lamp post, a palm, a hull):
check each once with a screenshot, and move it with a scene file (below) if
it misses.

## Scene files

`LARP_BENCH_SCENE_FILE=<path>` reads scenes from an ini file, the format of
`showcases.ini`: one scene per `[name]` section, `key = value` lines, `;`
comments. `LARP_BENCH_ROUTE=<name>` picks one (a scene named like a
built-in replaces it); with one scene in the file the variable may be left
out. Any error in the file leaves the route off, with its line in the log.

```ini
[marina_dusk]
camera = path                 ; the route's own camera flies the path (no car); default `follow`
smooth_s = 2                  ; path: seconds of path its place and look are averaged over (0: none)
fov = 50                      ; path: degrees (default: the title's)
clock = 18:40                 ; hour:minute, the clock paused there
weather = sunny               ; sunny, am_clear, highpressure, am_mixed, fog, am_fog,
                              ; am_heavyrain, am_thunder_storm, am_thunder_lightning_au,
                              ; am_tropical_storm, hurricane
spawn = 1503, -81             ; where the ground is waited for (and a car made), on land (default: the first waypoint)
heights = absolute            ; or `ground[, reference]`: z is metres above the ground
look = at 1356.7, -111.9, 1   ; or `travel`, or `heading <degrees>` (0 north, 90 west)
pitch = -8                    ; degrees (default: towards a `look = at` point, else -8.6)
yaw = 0                       ; degrees added to the camera's heading
sweep = 0, 6                  ; degrees each way, period in seconds
hold_s = 20                   ; a still view at this moment of the lap (LARP_BENCH_HOLD_S wins)
closed = true                 ; false: there and back along the waypoints
orbit = 1356.7, -111.9, 120, 22, 5    ; cx, cy, radius, z, m/s[, start degrees]
; or waypoints instead of an orbit: x, y, z, m/s for the leg from here[, seconds held here]
; waypoint = 1300, -200, 22, 5
; waypoint = 1400, -200, 22, 5, 10
```

With `camera = path` (every built-in route) the route's script camera is
the flight: it moves along the waypoints at their heights, turned by `look`,
`pitch`, `yaw` and `sweep`; nothing carries it and the player goes along
hidden behind it. `subject`, `keep_vehicle`, `car_model`, `heading` and
`camera_look_at` are refused with it. A path whose waypoints are at most
8 m above the ground looks for the ground just above the camera, so
awnings, canopies and bridges over it are not taken for the ground.

Without a `camera` key the camera is the game's own, behind a car made for
the route (as before path cameras): the car is turned to the look heading
(or towards the `look = at` point) and the camera is set relative to it, so
the car stays in the picture.

## Cinematic scenes

A scene can also have a camera of its own, apart from the car, a clock
that runs, and a subject other than the small car, for close-ups and
timelapses. Four presets are in
`crates/larp-hle/src/benchroute/cinematic-presets.ini` (not built in: point
`LARP_BENCH_SCENE_FILE` at the file and name one with `LARP_BENCH_ROUTE`):

| Preset | What it shows |
| --- | --- |
| `windshield_rt` | The small car parked by Vice Beach Marina at 17:30, a camera 3.4 m ahead of it and 1.3 m up looking back at the windshield, fov 35. Glass reflections. |
| `car_paint_orbit` | A 4.8 m orbit of the parked car on Shore Drive at 8 degrees a second, 0.9 m up, the clock going 17:00 to 19:00 and back over 90 s each way. Paint and clear coat. |
| `vice_timelapse` | A fixed camera on Starfish Island looking west at downtown across the bay, 06:00 to 20:00 over 70 s, then held. Shadows, clouds, fog, water. |
| `character_hair_shadows` | The player on foot on the beach facing the sea, a 1.6 m orbit at head height, 16:30 to 19:00 over 60 s. Hair, skin and shadows on the face. |

Their places are the showcases'; the subjects' heights above the ground
(0.6 m for the car, 1.0 m for the player) and the camera offsets are first
guesses, not yet checked in game.

```ini
[my_close_up]
place = 1503.1, -80.9, 0.6, 120         ; x, y, z, heading: the subject held still there
                                        ; (or waypoints / an orbit path as above)
heights = ground, 0                     ; z above the ground, no floor above sea level

camera = car                            ; follow (the game's, the default), free, orbit or car
car_offset = 0.6, 3.4, 1.3              ; car: right, forward, up from the subject, turning with it
camera_look_at = subject, 0, 0.7, 0.9   ; an offset from the subject, or a point `x, y, z`
fov = 35                                ; degrees (default: the title's)

; camera = free:   camera_pos = x, y, z (absolute)
; camera = orbit:  orbit_radius = 4.8, orbit_height = 0.9 (1.5), orbit_speed = 8 (6 degrees
;                  a second, counter-clockwise; negative the other way), orbit_start = 35
;                  (degrees off the subject's heading: 0 is in front of it), and
;                  orbit_center = x, y, z to circle a point instead of the subject
; camera_type = DEFAULT_SCRIPTED_CAMERA  ; the script camera's type: a name (hashed) or 0x hash

clock_sweep = 06:00 -> 20:00, 70        ; instead of `clock`: over 70 s of the flight, then held;
                                        ; `, loop` or `, bounce` to repeat; the same time twice
                                        ; is a whole day; it may cross midnight
; timelapse_hours_per_s = 0.2           ; the sweep's pace instead of its seconds, or alone: the
                                        ; clock runs on from `clock` at that pace

subject = car                           ; car (made for the route), player (on foot) or
                                        ; current_vehicle (the one the player is in; a car is
                                        ; made if none); keep_vehicle = true is the same
heading = 120                           ; the subject's heading (default: along the path)
car_model = 0x2C2AED8CDC208C27          ; the 64-bit model key of the car made (scout logs the
                                        ; key of the vehicle the player is in)
```

What the keys do:

- **A script camera** (`camera = free`, `orbit` or `car`, or one of
  `camera_pos`, `orbit_*`, `car_offset` alone) replaces the follow camera
  once the flight starts, and the game gets its own camera back when the
  route stops. `look`, `pitch`, `yaw` and `sweep` steer the follow camera
  and are refused with a script camera; aim it with `camera_look_at`. The
  subject is turned to `heading`, or along its path, not towards what the
  camera looks at. If the title drops the camera it is made again (three
  times at most); if it takes the picture back, it is asked again every 30
  frames (both logged).
- **The clock** is set every frame from the flight's time (whole game
  seconds), the same as the path and the camera: with
  `LARP_BENCH_FRAME_LOCK`, frame n has the same sun on every run. A held
  moment (`hold_s`, `LARP_BENCH_HOLD_S`) holds the clock too. The log says
  when a held sweep ends: `bench route: <scene>: the clock sweep ended at 20:00`.
- **The subject** is held frozen and without collision, as the flying car
  is, so it glides along a path: its wheels or legs do not move. `place`
  is a path of one point; such a scene logs no laps. Under the follow
  camera `heading` turns the car as `look = heading` does.
- **`car_model`** makes another car through the same create call as the
  small car. A key the title does not know stops the route with `the
  title refused the car`.

The script camera uses nine more of the title's natives (CREATE_CAMERA,
DOES_CAM_EXIST, IS_CAM_RENDERING, SET_CAM_ACTIVE, RENDER_SCRIPT_CAMS,
SET_CAM_COORD, POINT_CAM_AT_COORD, SET_CAM_FOV, DESTROY_CAM) and
`current_vehicle` one (GET_VEHICLE_PED_IS_USING), checked like the others
only when a scene uses them; the clock and the rest need none beyond the
route's own. None of these were tried in game yet: if CREATE_CAMERA makes
no camera of `DEFAULT_SCRIPTED_CAMERA`, the route stops and says so; trace
the title's own CREATE_CAMERA calls (ViceHook's `trace CREATE_CAMERA`) for
the type its scripts use and set `camera_type`.

Pedestrians and other characters are not spawned. The title makes them
with `VI_CREATE_PED_ASYNC` and a task type of its own (ViceHook's
`docs/SPAWNING.md`, test 9), as it makes cars; wiring it here needs the
ped model keys to ask for, and a check in game that the ped task type is in
the elected script's program, as the vehicle one is.

## Finding places: `scout`

`LARP_BENCH_ROUTE=scout` changes nothing in the world. Every 2 s, when the
player has moved, it logs where the player is, its heading and its height
above the ground, with a `waypoint = ...` line ready to paste:

```
bench route: scout: at 1350.2, -95.4, 3.1 heading 270 (1.0 m above the ground); `waypoint = 1350.2, -95.4, 3.1, 5` (heights = absolute), `look = heading 270`
```

In a vehicle, it also logs the vehicle's model key once (when the
natives for it are as expected), for `car_model`:

```
bench route: scout: in a vehicle of model 0x2c2aed8cdc208c27; `car_model = 0x2c2aed8cdc208c27`
```

## Frame-matched runs

`LARP_BENCH_FRAME_LOCK=<fps>` (e.g. `60`) runs the flight on the game's
frame count, frame over fps, instead of the wall clock: frame n after the
start is the same view on every run, however fast each run renders. Use
it to capture frame-matched sequences of two builds or settings for a wipe
or a side-by-side video: with `LARP_CAPTURE=<folder>` and
`LARP_CAPTURE_FRAMES=<n>`, an empty file named `now` put in the folder
captures the next n presented frames as `frame-<presented frame>.png`.
The line after `start`, and a `frame mark` line every 300 game frames, give
the game frame and the presented frame together, so a captured frame maps
to the flight's frame (game frame minus the start's):

```
bench route: reflections: clock locked to game frames at 60 fps game_frame=48211 presented_frame=48230 lap_s=150.7
bench route: reflections: frame mark game_frame=48511 presented_frame=48530
```

`ab-bench.ps1 -Capture` (the A/B harness) does this and pairs the frames.

## Tours: one framing per setting (`stop =`)

A path-camera scene may list `stop = name, x, y, z, heading, pitch, hh:mm,
weather[, hold_s]` lines instead of a path (z above the ground there, `@z`
absolute, e.g. over water; hold 30 s unless given, 15 s at least). The
camera cuts to each stop in turn with the stop's own time and weather, holds
still, and 9 s before the hold ends asks for 4 consecutive game frames to be
saved as `<stop>-g<flight frame>.png` (with `LARP_CAPTURE`; `LARP_CAPTURE_FULL=1`
for full size; the flight frame counted from the route's start), then
for three one-frame GPU profiles (7, 4.5 and 2 s before the end). The log
marks each stop, each capture and each profile with the game and presented
frame (`bench tour: <scene>: stop k of n: <name>`), and the tour's end. The
last stop is then held. A tour runs on the flight's clock
(`LARP_BENCH_FRAME_LOCK` makes it frame-exact); `LARP_BENCH_HOLD_S` does not
apply. `crates/larp-hle/src/benchroute/knob-tour.ini` is one stop per quality
knob for a settings showcase.

## The same live world on every boot: `LARP_BENCH_SEED`

`LARP_BENCH_SEED=<u64>` (decimal or `0x` hex) makes everything the title
takes from outside itself to choose things the same on every boot. Read from
the 1.0.2.1 executable, that is:

- `srand(_time64(NULL))`, once at start-up: the C runtime's `rand` (28
  calls in 26 functions). `srand` is given a value made from the seed.
- `std::random_device`, once: the seed of a global Mersenne twister. It
  comes from the seed.
- `BCryptGenRandom` (one place) and `CoCreateGuid` (two): from the seed.
- The wall clock (`_time64`, `GetSystemTime[Precise]AsFileTime`,
  `GetSystemTime`, `GetLocalTime`, `_ftime64`, `_Xtime_get_ticks`) starts
  at 2026-06-01 12:00:00 UTC (local time is UTC too) and `GetTickCount64`
  at 1 h, both running on from the start.

The title's code has no `rdrand`, `rdseed`, `rdtsc` or `rdtscp`. Each
stream is made from the seed, the place in the title that asks and how many
times it has asked, so the order the title's threads ask in does not
matter. Without the variable nothing is bound. Traffic, boats and
pedestrians stay on (no `LARP_BENCH_EMPTY`); give A and B the same seed. The
log names every place that draws on a seeded source (`bench seed: srand
from title+0x…`) and every seeded clock the title reads.

What it cannot pin: `QueryPerformanceCounter` is left alone. The title reads
it in 186 functions for its frame timer, and none of its random generators
is seeded from it, but it sets how far the world steps each frame, as does
how fast the disk streams the world in. The world's own generators keep
their state in its objects, so two boots' traffic can still drift apart as
their frame times differ. Compare the first minute of two boots with the
same seed before relying on it.

Do not save or go online with a seed set.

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
guard. Code: `crates/larp-hle/src/benchroute.rs` and `benchroute/scene.rs`.
A path camera also uses SET_ENTITY_VISIBLE, SET_FOCUS_POS_AND_VEL and
CLEAR_FOCUS with the camera natives, checked the same way only for a scene
that has one.
`scout` also uses GET_ENTITY_COORDS and GET_ENTITY_HEADING, checked the same
way only when it is asked for.

## Credits

Ported from VIctory-xmem's benchmark route (GPL-3.0). The script hook, the
native-call guard, the thread election and the vehicle spawn follow ViceHook
(<https://github.com/0x000NULL/vicehook>, MIT, Copyright (c) 2026 Ethan
Aldrich); the flight follows ViceMenu's `flybench`. The native ids and argument
layouts follow the NativeDB carried by ViceHook's `sdk/inc/natives.h` (CC BY
4.0). The showcase places follow the GTA VI community map (map.gtadb.org, by
gtadb.org and the GTA VI Mapping Community, CC BY 4.0); the weather names
follow ViceMenu's.
