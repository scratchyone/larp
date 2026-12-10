//! The bench route's scenes: the time and weather a route sets, where its
//! car is made, the path it flies and where the camera looks. Built-in
//! scenes are made in [`super`]; `LARP_BENCH_SCENE_FILE` reads more from a
//! file ([`parse_file`]), so a scene can be added or moved without a build.
//!
//! The file is an ini of `key = value` lines, `;` or `#` comments, one
//! scene per `[name]` section (lines before the first section are a scene
//! named after the file):
//!
//! ```ini
//! [marina_dusk]
//! clock = 18:40                 ; hour:minute, the clock paused there
//! weather = sunny               ; one of WEATHERS
//! spawn = 1503, -81             ; x, y where the car is made (on land); default the first waypoint
//! heights = absolute            ; or `ground[, reference]`: z above the ground, followed and smoothed
//! look = at 1356.7, -111.9, 1   ; or `travel`, or `heading <degrees>`
//! pitch = -8                    ; degrees; default: towards a `look = at` point, else -8.6
//! yaw = 0                       ; degrees added to the camera's heading
//! sweep = 0, 6                  ; degrees each way, period in seconds
//! hold_s = 20                   ; a still view at this moment of the lap (LARP_BENCH_HOLD_S wins)
//! closed = true                 ; false: there and back along the waypoints
//! waypoint = x, y, z, speed[, hold_s]
//! orbit = cx, cy, radius, z, speed[, start degrees]   ; a closed circle, counter-clockwise
//! ```

use std::f32::consts::TAU;

/// The weather types a scene may ask for: the ones ViceMenu sets on
/// 1.0.2.1 (its `kWeathers`), hashed with `joaat` when set.
pub(super) const WEATHERS: &[&str] = &[
    "sunny",
    "am_clear",
    "highpressure",
    "am_mixed",
    "fog",
    "am_fog",
    "am_heavyrain",
    "am_thunder_storm",
    "am_thunder_lightning_au",
    "am_tropical_storm",
    "hurricane",
];

/// The ground height a `heights = ground` scene is measured from where the
/// ground has not streamed in yet.
pub(super) const DEFAULT_REFERENCE: f32 = 5.0;
/// The camera pitch (radians) without a `pitch` or a point to look at.
pub(super) const DEFAULT_PITCH: f32 = -0.15;
/// Points on an `orbit`.
const ORBIT_POINTS: usize = 48;
/// The world's half size (m): coordinates past it are refused.
const WORLD: f32 = 16384.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Waypoint {
    pub(super) x: f32,
    pub(super) y: f32,
    /// Metres above the ground or absolute ([`Heights`]).
    pub(super) z: f32,
    /// m/s on the leg that starts here.
    pub(super) speed: f32,
    /// Seconds held here before the leg.
    pub(super) hold: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Heights {
    /// z above the ground (followed, smoothed), never below `reference + z`.
    Ground {
        reference: f32,
    },
    Absolute,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Look {
    /// Along the leg.
    Travel,
    /// A fixed heading (degrees, 0 north, counter-clockwise).
    Heading(f32),
    /// At a point (x, y, z absolute).
    At(f32, f32, f32),
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Scene {
    pub(super) name: String,
    /// What the start line says after the name.
    pub(super) about: String,
    pub(super) clock: (u8, u8),
    pub(super) weather: String,
    pub(super) spawn: (f32, f32),
    /// A closed loop (a there-and-back path is already unrolled).
    pub(super) path: Vec<Waypoint>,
    pub(super) heights: Heights,
    pub(super) look: Look,
    /// Radians added to the camera's heading.
    pub(super) yaw: f32,
    /// Radians; `None`: towards a [`Look::At`] point, else [`DEFAULT_PITCH`].
    pub(super) pitch: Option<f32>,
    /// The camera's sweep: radians each way and its period in seconds.
    pub(super) sweep: (f32, f32),
    /// A still view's moment of the lap, unless `LARP_BENCH_HOLD_S` says.
    pub(super) hold: Option<f32>,
}

/// Where a scene's flight is at a moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Pose {
    pub(super) at: (f32, f32),
    /// The waypoints' z there (above the ground or absolute).
    pub(super) z: f32,
    /// The heading of the leg (degrees).
    pub(super) travel: f32,
    pub(super) laps: u32,
}

/// The title's heading (degrees, 0 north, counter-clockwise) of travel from
/// `from` to `to`.
pub(super) fn heading(from: (f32, f32), to: (f32, f32)) -> f32 {
    (-(to.0 - from.0)).atan2(to.1 - from.1).to_degrees()
}

/// A sweep of `amplitude` radians each way over `period` seconds.
pub(super) fn sweep_of(amplitude: f32, period: f32, seconds: f32) -> f32 {
    if amplitude == 0.0 || period <= 0.0 {
        return 0.0;
    }
    (seconds * TAU / period).sin() * amplitude
}

/// The points of a closed counter-clockwise circle.
pub(super) fn orbit(
    c: (f32, f32),
    radius: f32,
    z: f32,
    speed: f32,
    start_deg: f32,
) -> Vec<Waypoint> {
    (0..ORBIT_POINTS)
        .map(|i| {
            let a = start_deg.to_radians() + i as f32 * TAU / ORBIT_POINTS as f32;
            Waypoint {
                x: c.0 + radius * a.cos(),
                y: c.1 + radius * a.sin(),
                z,
                speed,
                hold: 0.0,
            }
        })
        .collect()
}

/// `points` there and back as one closed loop: every leg keeps its speed
/// both ways, every hold is kept at each visit.
pub(super) fn there_and_back(points: &[Waypoint]) -> Vec<Waypoint> {
    let n = points.len();
    if n < 3 {
        return points.to_vec();
    }
    let mut path = points.to_vec();
    path[n - 1].speed = points[n - 2].speed;
    for k in (1..n - 1).rev() {
        path.push(Waypoint {
            speed: points[k - 1].speed,
            ..points[k]
        });
    }
    path
}

impl Scene {
    fn leg(&self, i: usize) -> (Waypoint, Waypoint, f32) {
        let a = self.path[i];
        let b = self.path[(i + 1) % self.path.len()];
        (a, b, (b.x - a.x).hypot(b.y - a.y))
    }

    /// One lap's seconds.
    pub(super) fn lap(&self) -> f32 {
        if self.path.len() == 1 {
            return self.path[0].hold.max(1.0);
        }
        (0..self.path.len())
            .map(|i| {
                let (a, _, len) = self.leg(i);
                a.hold + len / a.speed
            })
            .sum()
    }

    /// Where the flight is `seconds` after it started.
    pub(super) fn pose(&self, seconds: f32) -> Pose {
        let seconds = seconds.max(0.0);
        let lap = self.lap();
        let laps = (seconds / lap) as u32;
        if self.path.len() == 1 {
            let p = self.path[0];
            return Pose {
                at: (p.x, p.y),
                z: p.z,
                travel: 0.0,
                laps,
            };
        }
        let mut t = seconds % lap;
        for i in 0..self.path.len() {
            let (a, b, len) = self.leg(i);
            let travel = heading((a.x, a.y), (b.x, b.y));
            if t <= a.hold {
                return Pose {
                    at: (a.x, a.y),
                    z: a.z,
                    travel,
                    laps,
                };
            }
            t -= a.hold;
            let span = len / a.speed;
            if t < span || i + 1 == self.path.len() {
                let f = if span > 0.0 { (t / span).min(1.0) } else { 1.0 };
                return Pose {
                    at: (a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f),
                    z: a.z + (b.z - a.z) * f,
                    travel,
                    laps,
                };
            }
            t -= span;
        }
        unreachable!("a lap is the sum of its legs")
    }

    /// The height to fly at over a smoothed ground height (absolute scenes
    /// ignore it).
    pub(super) fn height(&self, pose: &Pose, ground: Option<f32>) -> f32 {
        match self.heights {
            Heights::Absolute => pose.z,
            Heights::Ground { reference } => {
                let floor = reference + pose.z;
                ground.map_or(floor, |g| floor.max(g + pose.z))
            }
        }
    }

    /// The car's heading (degrees), and the camera's heading relative to it
    /// and its pitch (radians), at `pose`, flying at `z`, `seconds` in.
    pub(super) fn aim(&self, pose: &Pose, z: f32, seconds: f32) -> (f32, f32, f32) {
        let (heading, pitch) = match self.look {
            Look::Travel => (pose.travel, DEFAULT_PITCH),
            Look::Heading(h) => (h, DEFAULT_PITCH),
            Look::At(x, y, tz) => {
                let d = (x - pose.at.0).hypot(y - pose.at.1);
                if d < 1.0 {
                    (pose.travel, DEFAULT_PITCH)
                } else {
                    (heading(pose.at, (x, y)), (tz - z).atan2(d).clamp(-1.2, 0.6))
                }
            }
        };
        let relative = self.yaw + sweep_of(self.sweep.0, self.sweep.1, seconds);
        (heading, relative, self.pitch.unwrap_or(pitch))
    }

    /// A line on what the scene is, for scenes without their own.
    fn describe(&self) -> String {
        let heights = match self.heights {
            Heights::Absolute => "absolute heights",
            Heights::Ground { .. } => "heights above the ground",
        };
        format!(
            "{} waypoints, {heights}, {:02}:{:02}, {}, a lap about {:.0} s",
            self.path.len(),
            self.clock.0,
            self.clock.1,
            self.weather,
            self.lap()
        )
    }
}

/// A scene as its lines are read.
struct Draft {
    name: String,
    line: usize,
    clock: Option<(u8, u8)>,
    weather: Option<String>,
    spawn: Option<(f32, f32)>,
    heights: Option<Heights>,
    look: Option<Look>,
    yaw: f32,
    pitch: Option<f32>,
    sweep: (f32, f32),
    hold: Option<f32>,
    closed: bool,
    waypoints: Vec<Waypoint>,
    orbit: bool,
}

impl Draft {
    fn new(name: &str, line: usize) -> Draft {
        Draft {
            name: name.to_owned(),
            line,
            clock: None,
            weather: None,
            spawn: None,
            heights: None,
            look: None,
            yaw: 0.0,
            pitch: None,
            sweep: (0.0, 6.0),
            hold: None,
            closed: true,
            waypoints: Vec::new(),
            orbit: false,
        }
    }

    fn finish(self) -> Result<Scene, String> {
        let at = |what: &str| format!("scene `{}` (line {}): {what}", self.name, self.line);
        valid_name(&self.name).map_err(|e| at(&e))?;
        if self.waypoints.is_empty() {
            return Err(at("no `waypoint` or `orbit`"));
        }
        let path = if self.closed || self.orbit {
            self.waypoints.clone()
        } else {
            there_and_back(&self.waypoints)
        };
        let first = path[0];
        let mut scene = Scene {
            name: self.name.to_ascii_lowercase(),
            about: String::new(),
            clock: self.clock.unwrap_or((12, 0)),
            weather: self.weather.unwrap_or_else(|| "sunny".into()),
            spawn: self.spawn.unwrap_or((first.x, first.y)),
            path,
            heights: self.heights.unwrap_or(Heights::Ground {
                reference: DEFAULT_REFERENCE,
            }),
            look: self.look.unwrap_or(Look::Travel),
            yaw: self.yaw,
            pitch: self.pitch,
            sweep: self.sweep,
            hold: self.hold,
        };
        let lap = scene.lap();
        if !lap.is_finite() || lap <= 0.0 || lap > 24.0 * 3600.0 {
            return Err(at(&format!("a lap of {lap} s")));
        }
        scene.about = scene.describe();
        Ok(scene)
    }
}

fn valid_name(name: &str) -> Result<(), String> {
    let ok = !name.is_empty()
        && name.len() <= 32
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if ok {
        Ok(())
    } else {
        Err(format!(
            "{name:?} is not a scene name (letters, digits, `_` and `-`, up to 32)"
        ))
    }
}

fn numbers(value: &str, least: usize, most: usize) -> Result<Vec<f32>, String> {
    let v = value
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("{:?} is not a number", s.trim()))
        })
        .collect::<Result<Vec<f32>, String>>()?;
    if v.len() < least || v.len() > most {
        return Err(if least == most {
            format!("{least} numbers wanted, {} given", v.len())
        } else {
            format!("{least} to {most} numbers wanted, {} given", v.len())
        });
    }
    Ok(v)
}

fn place(x: f32, y: f32) -> Result<(), String> {
    if x.abs() > WORLD || y.abs() > WORLD {
        return Err(format!("({x}, {y}) is outside the world"));
    }
    Ok(())
}

fn height_in_range(z: f32) -> Result<(), String> {
    if !(-50.0..=3000.0).contains(&z) {
        return Err(format!("z {z} is not in -50..3000"));
    }
    Ok(())
}

fn speed_in_range(speed: f32) -> Result<(), String> {
    if !(speed > 0.0 && speed <= 200.0) {
        return Err(format!("speed {speed} is not in (0, 200] m/s"));
    }
    Ok(())
}

fn hold_in_range(hold: f32) -> Result<(), String> {
    if !(0.0..=3600.0).contains(&hold) {
        return Err(format!("hold {hold} is not in 0..3600 s"));
    }
    Ok(())
}

fn apply(d: &mut Draft, key: &str, value: &str) -> Result<(), String> {
    match key {
        "clock" => {
            let (h, m) = value.split_once(':').ok_or("clock is hour:minute")?;
            let h: u8 = h.trim().parse().map_err(|_| "clock is hour:minute")?;
            let m: u8 = m.trim().parse().map_err(|_| "clock is hour:minute")?;
            if h > 23 || m > 59 {
                return Err(format!("{h}:{m} is not a time of day"));
            }
            d.clock = Some((h, m));
        }
        "weather" => {
            let w = value.to_ascii_lowercase();
            if !WEATHERS.contains(&w.as_str()) {
                return Err(format!(
                    "{value:?} is not a weather ({})",
                    WEATHERS.join(", ")
                ));
            }
            d.weather = Some(w);
        }
        "spawn" => {
            let v = numbers(value, 2, 2)?;
            place(v[0], v[1])?;
            d.spawn = Some((v[0], v[1]));
        }
        "heights" => {
            let (kind, rest) = value.split_once(',').unwrap_or((value, ""));
            d.heights = Some(match kind.trim().to_ascii_lowercase().as_str() {
                "absolute" if rest.trim().is_empty() => Heights::Absolute,
                "ground" => Heights::Ground {
                    reference: if rest.trim().is_empty() {
                        DEFAULT_REFERENCE
                    } else {
                        let r = numbers(rest, 1, 1)?[0];
                        height_in_range(r)?;
                        r
                    },
                },
                _ => return Err("heights is `ground[, reference]` or `absolute`".into()),
            });
        }
        "look" | "look_at" => {
            let lower = value.to_ascii_lowercase();
            let (kind, rest) = if key == "look_at" {
                ("at", value)
            } else {
                lower
                    .split_once(char::is_whitespace)
                    .map(|(k, _)| (k, value[k.len()..].trim()))
                    .unwrap_or((lower.as_str(), ""))
            };
            d.look = Some(match kind {
                "travel" if rest.is_empty() => Look::Travel,
                "heading" => Look::Heading(numbers(rest, 1, 1)?[0]),
                "at" => {
                    let v = numbers(rest, 3, 3)?;
                    place(v[0], v[1])?;
                    Look::At(v[0], v[1], v[2])
                }
                _ => return Err("look is `travel`, `heading <degrees>` or `at x, y, z`".into()),
            });
        }
        "yaw" => d.yaw = numbers(value, 1, 1)?[0].to_radians(),
        "pitch" => {
            let p = numbers(value, 1, 1)?[0];
            if !(-89.0..=89.0).contains(&p) {
                return Err(format!("pitch {p} is not in -89..89 degrees"));
            }
            d.pitch = Some(p.to_radians());
        }
        "sweep" => {
            let v = numbers(value, 1, 2)?;
            let period = v.get(1).copied().unwrap_or(6.0);
            if !(0.0..=180.0).contains(&v[0]) || period <= 0.0 {
                return Err("sweep is `degrees (0..180)[, period > 0 s]`".into());
            }
            d.sweep = (v[0].to_radians(), period);
        }
        "hold_s" => {
            let h = numbers(value, 1, 1)?[0];
            hold_in_range(h)?;
            d.hold = Some(h);
        }
        "closed" => {
            d.closed = match value.to_ascii_lowercase().as_str() {
                "true" | "yes" | "1" => true,
                "false" | "no" | "0" => false,
                _ => return Err("closed is true or false".into()),
            }
        }
        "waypoint" => {
            if d.orbit {
                return Err("a scene has waypoints or an orbit, not both".into());
            }
            let v = numbers(value, 4, 5)?;
            place(v[0], v[1])?;
            height_in_range(v[2])?;
            speed_in_range(v[3])?;
            let hold = v.get(4).copied().unwrap_or(0.0);
            hold_in_range(hold)?;
            d.waypoints.push(Waypoint {
                x: v[0],
                y: v[1],
                z: v[2],
                speed: v[3],
                hold,
            });
        }
        "orbit" => {
            if !d.waypoints.is_empty() {
                return Err("a scene has waypoints or an orbit, not both".into());
            }
            let v = numbers(value, 5, 6)?;
            place(v[0], v[1])?;
            if !(5.0..=5000.0).contains(&v[2]) {
                return Err(format!("radius {} is not in 5..5000 m", v[2]));
            }
            height_in_range(v[3])?;
            speed_in_range(v[4])?;
            d.waypoints = orbit(
                (v[0], v[1]),
                v[2],
                v[3],
                v[4],
                v.get(5).copied().unwrap_or(0.0),
            );
            d.orbit = true;
        }
        _ => return Err(format!("unknown key `{key}`")),
    }
    Ok(())
}

/// The scenes in a scene file; `default_name` names lines before any
/// section. Any error refuses the whole file, with its line.
pub(super) fn parse_file(text: &str, default_name: &str) -> Result<Vec<Scene>, String> {
    let mut drafts: Vec<Draft> = Vec::new();
    let mut current: Option<Draft> = None;
    for (i, raw) in text.trim_start_matches('\u{FEFF}').lines().enumerate() {
        let n = i + 1;
        let line = raw.split([';', '#']).next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(section) = line.strip_prefix('[') {
            let name = section
                .strip_suffix(']')
                .ok_or_else(|| format!("line {n}: a section is `[name]`"))?
                .trim();
            valid_name(name).map_err(|e| format!("line {n}: {e}"))?;
            drafts.extend(current.take());
            current = Some(Draft::new(name, n));
            continue;
        }
        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| format!("line {n}: not a `key = value` line"))?;
        let draft = current.get_or_insert_with(|| Draft::new(default_name, n));
        apply(draft, &key.trim().to_ascii_lowercase(), value.trim())
            .map_err(|e| format!("line {n}: {e}"))?;
    }
    drafts.extend(current);
    if drafts.is_empty() {
        return Err("no scene in the file".into());
    }
    let scenes = drafts
        .into_iter()
        .map(Draft::finish)
        .collect::<Result<Vec<_>, _>>()?;
    for (i, s) in scenes.iter().enumerate() {
        if scenes[..i].iter().any(|o| o.name == s.name) {
            return Err(format!("scene `{}` is named twice", s.name));
        }
    }
    Ok(scenes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(path: Vec<Waypoint>) -> Scene {
        Scene {
            name: "t".into(),
            about: String::new(),
            clock: (12, 0),
            weather: "sunny".into(),
            spawn: (0.0, 0.0),
            path,
            heights: Heights::Absolute,
            look: Look::Travel,
            yaw: 0.0,
            pitch: None,
            sweep: (0.0, 6.0),
            hold: None,
        }
    }

    fn wp(x: f32, y: f32, speed: f32, hold: f32) -> Waypoint {
        Waypoint {
            x,
            y,
            z: 10.0,
            speed,
            hold,
        }
    }

    #[test]
    fn a_hold_at_a_waypoint_stops_the_flight_there() {
        let s = line(there_and_back(&[
            wp(0.0, 0.0, 10.0, 0.0),
            wp(0.0, 100.0, 10.0, 5.0),
            wp(0.0, 200.0, 10.0, 0.0),
        ]));
        // 10 s up, 5 s held, 10 s up, 10 s down, 5 s held, 10 s down.
        assert!((s.lap() - 50.0).abs() < 1e-3);
        assert_eq!(s.pose(12.0).at, (0.0, 100.0));
        assert!((s.pose(20.0).at.1 - 150.0).abs() < 1e-3);
        assert!((s.pose(30.0).at.1 - 150.0).abs() < 1e-3);
        assert!(
            (s.pose(30.0).travel.abs() - 180.0).abs() < 1e-3,
            "heading south on the way back"
        );
        assert_eq!(s.pose(37.0).at, (0.0, 100.0));
        assert_eq!(s.pose(51.0).laps, 1);
    }

    #[test]
    fn there_and_back_keeps_each_legs_speed_both_ways() {
        let p = there_and_back(&[
            wp(0.0, 0.0, 1.0, 0.0),
            wp(1.0, 0.0, 2.0, 0.0),
            wp(2.0, 0.0, 3.0, 0.0),
        ]);
        let speeds: Vec<f32> = p.iter().map(|w| w.speed).collect();
        assert_eq!(speeds, [1.0, 2.0, 2.0, 1.0]);
    }

    #[test]
    fn an_orbit_looking_at_its_centre_faces_inwards_and_down() {
        let mut s = line(orbit((100.0, 200.0), 50.0, 20.0, 5.0, 0.0));
        s.look = Look::At(100.0, 200.0, 0.0);
        let p = s.pose(0.0);
        assert!((p.at.0 - 150.0).abs() < 1e-3 && (p.at.1 - 200.0).abs() < 1e-3);
        let (h, rel, pitch) = s.aim(&p, 20.0, 0.0);
        assert!((h - 90.0).abs() < 1e-3, "west, towards the centre: {h}");
        assert_eq!(rel, 0.0);
        assert!((pitch - (-20f32).atan2(50.0)).abs() < 1e-5);
        assert!((s.lap() - TAU * 50.0 / 5.0).abs() < 1.0);
    }

    #[test]
    fn a_scene_file_reads_every_key() {
        let text = "\
; a comment
[pan]
clock = 9:30
weather = AM_MIXED
spawn = 10, 20
heights = ground, 3
look = heading 90
pitch = -6
yaw = 10
sweep = 15, 8
hold_s = 12.5
closed = false
waypoint = 0, 0, 10, 4
waypoint = 0, 100, 10, 4, 20 ; held
waypoint = 0, 200, 12, 4

[circle]
orbit = 5, 5, 100, 30, 6, 90
look_at = 5, 5, 0
heights = absolute
";
        let scenes = parse_file(text, "file").unwrap();
        assert_eq!(scenes.len(), 2);
        let pan = &scenes[0];
        assert_eq!(pan.name, "pan");
        assert_eq!(pan.clock, (9, 30));
        assert_eq!(pan.weather, "am_mixed");
        assert_eq!(pan.spawn, (10.0, 20.0));
        assert_eq!(pan.heights, Heights::Ground { reference: 3.0 });
        assert_eq!(pan.look, Look::Heading(90.0));
        assert_eq!(pan.pitch, Some((-6f32).to_radians()));
        assert_eq!(pan.yaw, 10f32.to_radians());
        assert_eq!(pan.sweep, (15f32.to_radians(), 8.0));
        assert_eq!(pan.hold, Some(12.5));
        assert_eq!(pan.path.len(), 4);
        assert_eq!(pan.path[1].hold, 20.0);
        let circle = &scenes[1];
        assert_eq!(circle.path.len(), ORBIT_POINTS);
        assert_eq!(circle.spawn, (circle.path[0].x, circle.path[0].y));
        assert!(
            (circle.path[0].y - 105.0).abs() < 1e-3,
            "starts at 90 degrees"
        );
        assert_eq!(circle.look, Look::At(5.0, 5.0, 0.0));
        assert_eq!(circle.heights, Heights::Absolute);
    }

    #[test]
    fn lines_before_a_section_are_a_scene_named_after_the_file() {
        let scenes = parse_file("waypoint = 1, 2, 3, 4\n", "mine").unwrap();
        assert_eq!(scenes[0].name, "mine");
        assert_eq!(scenes[0].path.len(), 1);
        assert_eq!(scenes[0].pose(100.0).at, (1.0, 2.0));
    }

    #[test]
    fn a_bad_line_refuses_the_file_and_says_where() {
        for (text, wanted) in [
            ("[a]\nwaypoint = 1, 2, 3\n", "line 2"),
            ("[a]\nwaypoint = 1, 2, 3, 0\n", "speed"),
            ("[a]\nclock = 25:00\nwaypoint = 1, 2, 3, 4\n", "line 2"),
            (
                "[a]\nweather = snow\nwaypoint = 1, 2, 3, 4\n",
                "not a weather",
            ),
            ("[a]\nwaypoint = 99999, 2, 3, 4\n", "outside the world"),
            ("[a]\nfov = 50\nwaypoint = 1, 2, 3, 4\n", "unknown key"),
            ("[a]\nclock = 12:00\n", "no `waypoint`"),
            (
                "[a]\nwaypoint = 1, 2, 3, 4\n[a]\nwaypoint = 1, 2, 3, 4\n",
                "named twice",
            ),
            ("[a b]\n", "not a scene name"),
            ("", "no scene"),
        ] {
            let e = parse_file(text, "f").unwrap_err();
            assert!(e.contains(wanted), "{text:?}: {e}");
        }
    }
}
