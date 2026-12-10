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
Both act with any route. TAA/upscaler jitter,
particles, foliage, water and clouds still move, so compare averaged or
perceptual metrics, not exact pixels.

## Showcase routes

Four more routes fly the same way, slowly, through one scene each, for
picture A/B (a wipe or a side-by-side video) of one group of settings:

| Route | Where, when | The settings it shows |
| --- | --- | --- |
| `reflections` | An orbit of Vice Beach Marina, 120 m out, 22 m up, 5 m/s, the camera on the basin; 17:30, sunny. A lap about 150 s. | `reflection_quality`, `water_reflection_res_x/y`, `ssro_sample_count`, `LARP_DLSS_RR=1` + `LARP_DLSS_RR_DENOISERS=spatial` |
| `shadows` | A pan north along Shore Drive at 4 m/s, 10 m above the ground, the camera west on the hotel fronts, held 20 s at the Ocean View Hotel (64.75 s to 84.75 s of the lap); 10:00, sunny. There and back, a lap about 230 s. | `shadow_soft_shadows`, `rt_local_shadows` |
| `lod_foliage` | A drift over Leaf Links Golf Club, 35 m above the ground at 3 m/s, looking south-east over the fairways to the Washington Beach towers, pitched 10 degrees down; 13:00, sunny. | `lod_scale`, `grass_lod`, `tex_lod_scale_*`, `LARP_MIP_LOD_BIAS`, `LARP_FORCE_ANISO` |
| `volumetrics` | 320 m over the bay at 6 m/s, looking west at the downtown skyline and the low sun; 18:45, mixed clouds. | `volumetrics_raymarch_resolution_unclamped` |

The scenes are in `crates/larp-hle/src/benchroute/showcases.ini`. Their
places come from the GTA VI community map (map.gtadb.org, CC BY 4.0) and
have not all been looked at in larp yet: check each once with a screenshot,
and move it with a scene file (below) if it misses.

## Scene files

`LARP_BENCH_SCENE_FILE=<path>` reads scenes from an ini file, the format of
`showcases.ini`: one scene per `[name]` section, `key = value` lines, `;`
comments. `LARP_BENCH_ROUTE=<name>` picks one (a scene named like a
built-in replaces it); with one scene in the file the variable may be left
out. Any error in the file leaves the route off, with its line in the log.

```ini
[marina_dusk]
clock = 18:40                 ; hour:minute, the clock paused there
weather = sunny               ; sunny, am_clear, highpressure, am_mixed, fog, am_fog,
                              ; am_heavyrain, am_thunder_storm, am_thunder_lightning_au,
                              ; am_tropical_storm, hurricane
spawn = 1503, -81             ; where the car is made, on land (default: the first waypoint)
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

The camera is the game's own, behind the car: the car is turned to the
look heading (or towards the `look = at` point) and the camera is set
relative to it, so the car stays in the picture (its paint is part of the
reflections scene).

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
