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
//! place = x, y, z[, heading]    ; instead of a path: the subject still at one place
//! ```
//!
//! The cinematic keys ([`super::cinema`]); a scene without them flies as
//! above:
//!
//! ```ini
//! clock_sweep = 06:00 -> 20:00, 70[, hold|loop|bounce]  ; replaces `clock`; over 70 s of the flight
//! timelapse_hours_per_s = 0.2   ; the sweep's pace instead of its seconds, or alone: from `clock` on
//! camera = car                  ; follow (the game's, default), free, orbit, car or path: a script camera
//! smooth_s = 2                  ; path: seconds of the path its place and look are averaged over (0: none)
//! stop = name, x, y, z, heading, pitch, hh:mm, weather[, hold_s]  ; path: a tour, instead of a path (z above the ground, `@z` absolute)
//! camera_pos = x, y, z          ; free: where it stands
//! orbit_radius = 4.5            ; orbit: metres out (orbit_height 1.5, orbit_speed 6 deg/s,
//! orbit_start = 0               ;   orbit_start degrees off the subject's heading,
//! orbit_center = x, y, z        ;   or round a point instead of the subject)
//! car_offset = 0, 3.4, 1.3      ; car: right, forward, up from the subject, turning with it
//! camera_look_at = subject, 0, 0.6, 0.9   ; or `x, y, z`; default the subject (an orbit's point)
//! fov = 35                      ; degrees; default the title's
//! camera_type = DEFAULT_SCRIPTED_CAMERA   ; the script camera's type (a name or 0x hash)
//! subject = car                 ; car (made for the route), player (on foot) or current_vehicle
//! keep_vehicle = true           ; the same as `subject = current_vehicle`
//! heading = 135                 ; the subject's heading; default along the path
//! car_model = 0x2C2AED8CDC208C27  ; the 64-bit model key of the car made (scout logs them)
//! ```
//!
//! Under the follow camera `heading` is `look = heading`. The free, orbit
//! and car cameras take none of `look`, `pitch`, `yaw` and `sweep`, which
//! steer the game's.
//!
//! `camera = path` is a script camera that flies the path itself: the
//! waypoints (or orbit) and heights are its own, and `look`, `pitch`, `yaw`
//! and `sweep` turn it as they turn the follow camera. No car is made: the
//! player goes along hidden, frozen and without collision, so the world
//! streams and populates around the camera, and nothing is in the picture
//! or has physics to tumble with.

use std::f32::consts::TAU;

use super::cinema::{self, Camera, Cinema, Stop, Subject, SweepEnd, Target, Timelapse, Vec3, View};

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
/// A tour stop's hold unless it says, and the least (its streaming, then
/// its captures and profiles, need the time).
pub(super) const DEFAULT_STOP_HOLD: f32 = 30.0;
pub(super) const MIN_STOP_HOLD: f32 = 15.0;
/// The seconds of path a path camera is averaged over unless `smooth_s` says.
pub(super) const DEFAULT_SMOOTH: f32 = 2.0;
/// The moments of the path averaged for one view of a path camera.
const SMOOTH_SAMPLES: usize = 9;
/// How far ahead of a path camera the point it is aimed at is (m).
const PATH_REACH: f32 = 50.0;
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
    /// A camera of its own, a timelapse, what is placed.
    pub(super) cinema: Box<Cinema>,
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

    /// A path camera's view `seconds` into the flight over a smoothed
    /// ground height (as [`Scene::height`]); none for other cameras. The
    /// place and the scene's look (without `yaw` and `sweep`) are averaged
    /// over `smooth` seconds of the path around the moment, a pure function
    /// of the moment, so a held or frame-locked flight shows the same view
    /// on every run; `yaw` and `sweep` are added at the moment itself.
    pub(super) fn path_view(&self, seconds: f32, ground: Option<f32>) -> Option<View> {
        let Camera::Path { smooth } = self.cinema.camera else {
            return None;
        };
        let n = if smooth > 0.0 { SMOOTH_SAMPLES } else { 1 };
        let mut eye = (0.0, 0.0, 0.0);
        let mut sum = (0.0, 0.0, 0.0);
        let mut middle = (0.0, 1.0, 0.0);
        for i in 0..n {
            let s = if n == 1 {
                seconds
            } else {
                seconds + smooth * (i as f32 / (n - 1) as f32 - 0.5)
            }
            .max(0.0);
            let pose = self.pose(s);
            let z = self.height(&pose, ground);
            let (heading, _, pitch) = self.aim(&pose, z, s);
            let d = cinema::direction(heading, pitch);
            eye = (eye.0 + pose.at.0, eye.1 + pose.at.1, eye.2 + z);
            sum = (sum.0 + d.0, sum.1 + d.1, sum.2 + d.2);
            if i == n / 2 {
                middle = d;
            }
        }
        let k = n as f32;
        let eye = (eye.0 / k, eye.1 / k, eye.2 / k);
        let len = (sum.0 * sum.0 + sum.1 * sum.1 + sum.2 * sum.2).sqrt();
        // Looks that cancel out (a there-and-back turn along the travel)
        // take the moment's own.
        let d = if len > 0.3 * k {
            (sum.0 / len, sum.1 / len, sum.2 / len)
        } else {
            middle
        };
        let turn = self.yaw + sweep_of(self.sweep.0, self.sweep.1, seconds);
        let flat = d.0.hypot(d.1);
        let d = if turn != 0.0 && flat > 1e-6 {
            let h = heading((0.0, 0.0), (d.0, d.1)) + turn.to_degrees();
            let (fx, fy) = cinema::forward(h);
            (fx * flat, fy * flat, d.2)
        } else {
            d
        };
        Some(View {
            eye,
            target: (
                eye.0 + d.0 * PATH_REACH,
                eye.1 + d.1 * PATH_REACH,
                eye.2 + d.2 * PATH_REACH,
            ),
        })
    }

    /// A tour's stop `seconds` in, and the seconds into it; past the last
    /// stop's hold, the last stop held (its seconds past its hold). None
    /// without a tour.
    pub(super) fn tour_at(&self, seconds: f32) -> Option<(usize, f32)> {
        let stops = &self.cinema.tour;
        let last = stops.len().checked_sub(1)?;
        let mut t = seconds.max(0.0);
        for (i, s) in stops.iter().enumerate() {
            if t < s.hold || i == last {
                return Some((i, t));
            }
            t -= s.hold;
        }
        None
    }

    /// The clock (hour, minute, second) `seconds` into the flight.
    pub(super) fn clock_at(&self, seconds: f32) -> (u8, u8, u8) {
        cinema::clock_at(self.clock, self.cinema.timelapse, seconds)
    }

    /// The subject's heading under a script camera at `pose` (degrees).
    pub(super) fn subject_heading(&self, pose: &Pose) -> f32 {
        self.cinema.heading.unwrap_or(pose.travel)
    }

    /// A line on what the scene is, for scenes without their own.
    fn describe(&self) -> String {
        let heights = match self.heights {
            Heights::Absolute => "absolute heights",
            Heights::Ground { .. } => "heights above the ground",
        };
        let mut line = format!(
            "{} waypoints, {heights}, {:02}:{:02}, {}, a lap about {:.0} s",
            self.path.len(),
            self.clock.0,
            self.clock.1,
            self.weather,
            self.lap()
        );
        let c = &self.cinema;
        if !c.tour.is_empty() {
            line = format!(
                "a tour of {} stops ({}), a stop's own time and weather, {:.0} s",
                c.tour.len(),
                c.tour
                    .iter()
                    .map(|s| s.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                self.lap()
            );
        }
        if c.camera.detached() {
            line += &format!(", {} camera", c.camera.mode());
            if let Some(fov) = c.fov {
                line += &format!(" (fov {fov})");
            }
        }
        match c.subject {
            _ if matches!(c.camera, Camera::Path { .. }) => {
                line += ", nothing carrying it (the player hidden)"
            }
            Subject::Car => {}
            Subject::Player => line += ", the player on foot",
            Subject::CurrentVehicle => line += ", the player's own vehicle",
        }
        if let Some(model) = c.car_model {
            line += &format!(", car model {model:#018x}");
        }
        if let Some(lapse) = c.timelapse {
            line += &format!("; {}", cinema::describe_timelapse(self.clock, lapse));
        }
        line
    }
}

/// The camera modes a scene names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Follow,
    Free,
    Orbit,
    Car,
    Path,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Follow => "follow",
            Mode::Free => "free",
            Mode::Orbit => "orbit",
            Mode::Car => "car",
            Mode::Path => "path",
        }
    }
}

/// A `clock_sweep` as read: from, to, its seconds and how it ends.
type SweepLine = ((u8, u8), (u8, u8), Option<f32>, SweepEnd);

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
    /// The path is one `place`.
    placed: bool,
    /// The first of the follow camera's own keys given.
    follow_key: Option<&'static str>,
    clock_sweep: Option<SweepLine>,
    rate: Option<f32>,
    camera: Option<Mode>,
    camera_pos: Option<Vec3>,
    camera_look: Option<Target>,
    fov: Option<f32>,
    camera_type: Option<u32>,
    orbit_radius: Option<f32>,
    orbit_height: Option<f32>,
    orbit_speed: Option<f32>,
    orbit_start: Option<f32>,
    orbit_center: Option<Vec3>,
    car_offset: Option<Vec3>,
    subject: Option<Subject>,
    keep_vehicle: Option<bool>,
    heading: Option<f32>,
    car_model: Option<u64>,
    smooth: Option<f32>,
    stops: Vec<Stop>,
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
            placed: false,
            follow_key: None,
            clock_sweep: None,
            rate: None,
            camera: None,
            camera_pos: None,
            camera_look: None,
            fov: None,
            camera_type: None,
            orbit_radius: None,
            orbit_height: None,
            orbit_speed: None,
            orbit_start: None,
            orbit_center: None,
            car_offset: None,
            subject: None,
            keep_vehicle: None,
            heading: None,
            car_model: None,
            smooth: None,
            stops: Vec::new(),
        }
    }

    /// The camera mode: as named, or implied by the one mode's keys given.
    fn mode(&self) -> Result<Mode, String> {
        if let Some(m) = self.camera {
            return Ok(m);
        }
        let orbit = self.orbit_radius.is_some()
            || self.orbit_height.is_some()
            || self.orbit_speed.is_some()
            || self.orbit_start.is_some()
            || self.orbit_center.is_some();
        let implied: Vec<Mode> = [
            (self.camera_pos.is_some(), Mode::Free),
            (orbit, Mode::Orbit),
            (self.car_offset.is_some(), Mode::Car),
        ]
        .into_iter()
        .filter_map(|(given, m)| given.then_some(m))
        .collect();
        match implied.as_slice() {
            [] => Ok(Mode::Follow),
            [m] => Ok(*m),
            _ => Err(
                "camera_pos, orbit_* and car_offset belong to different cameras; name one with `camera =`"
                    .into(),
            ),
        }
    }

    /// The camera, the subject's heading and the follow camera's look.
    fn camera(&self) -> Result<(Camera, Option<f32>, Option<Look>), String> {
        let mode = self.mode()?;
        let orbit = self.orbit_radius.is_some()
            || self.orbit_height.is_some()
            || self.orbit_speed.is_some()
            || self.orbit_start.is_some()
            || self.orbit_center.is_some();
        let stray = [
            ("camera_pos", self.camera_pos.is_some(), Mode::Free),
            ("orbit_*", orbit, Mode::Orbit),
            ("car_offset", self.car_offset.is_some(), Mode::Car),
        ]
        .into_iter()
        .find(|&(_, given, owner)| given && owner != mode);
        if let Some((key, _, owner)) = stray {
            return Err(format!(
                "`{key}` is for `camera = {}`, not `camera = {}`",
                owner.name(),
                mode.name()
            ));
        }
        if self.smooth.is_some() && mode != Mode::Path {
            return Err(format!(
                "`smooth_s` is for `camera = path`, not `camera = {}`",
                mode.name()
            ));
        }
        let subject = Target::Subject((0.0, 0.0, 0.0));
        let camera = match mode {
            Mode::Path => {
                let given = [
                    ("camera_look_at", self.camera_look.is_some()),
                    ("heading", self.heading.is_some()),
                ]
                .into_iter()
                .find(|&(_, given)| given);
                if let Some((key, _)) = given {
                    return Err(format!(
                        "`{key}` is not for `camera = path`, which looks with `look`, `pitch`, `yaw` and `sweep`"
                    ));
                }
                let smooth = self.smooth.unwrap_or(DEFAULT_SMOOTH);
                return Ok((Camera::Path { smooth }, None, self.look));
            }
            Mode::Follow => {
                let script = [
                    ("camera_look_at", self.camera_look.is_some()),
                    ("fov", self.fov.is_some()),
                    ("camera_type", self.camera_type.is_some()),
                ]
                .into_iter()
                .find(|&(_, given)| given);
                if let Some((key, _)) = script {
                    return Err(format!(
                        "`{key}` needs a script camera (`camera = free`, `orbit`, `car` or `path`)"
                    ));
                }
                // Under the game's camera the car's heading is where it looks.
                let look = match (self.heading, self.look) {
                    (Some(_), Some(_)) => {
                        return Err(
                            "`heading` and `look` both turn the car under the follow camera; give one"
                                .into(),
                        );
                    }
                    (Some(h), None) => Some(Look::Heading(h)),
                    (None, look) => look,
                };
                return Ok((Camera::Follow, None, look));
            }
            Mode::Free => Camera::Free {
                at: self
                    .camera_pos
                    .ok_or("`camera = free` needs `camera_pos`")?,
                look: self.camera_look.unwrap_or(subject),
            },
            Mode::Orbit => Camera::Orbit {
                centre: self.orbit_center,
                radius: self
                    .orbit_radius
                    .ok_or("`camera = orbit` needs `orbit_radius`")?,
                height: self.orbit_height.unwrap_or(1.5),
                speed: self.orbit_speed.unwrap_or(6.0),
                start: self.orbit_start.unwrap_or(0.0),
                look: self
                    .camera_look
                    .unwrap_or(self.orbit_center.map_or(subject, Target::Point)),
            },
            Mode::Car => Camera::Mounted {
                offset: self.car_offset.ok_or("`camera = car` needs `car_offset`")?,
                look: self.camera_look.unwrap_or(subject),
            },
        };
        if let Some(key) = self.follow_key {
            return Err(format!(
                "`{key}` steers the game's follow camera; with `camera = {}` aim with `camera_look_at`",
                mode.name()
            ));
        }
        let near = |a: Vec3, b: Vec3| (a.0 - b.0).hypot(a.1 - b.1).hypot(a.2 - b.2) < 0.1;
        let looks_at_itself = match camera {
            Camera::Free {
                at,
                look: Target::Point(p),
            } => near(at, p),
            Camera::Mounted {
                offset,
                look: Target::Subject(o),
            } => near(offset, o),
            _ => false,
        };
        if looks_at_itself {
            return Err("the camera looks at the point it stands on".into());
        }
        Ok((camera, self.heading, None))
    }

    /// The start time and the timelapse.
    fn clock(&self) -> Result<((u8, u8), Option<Timelapse>), String> {
        let Some((from, to, over, end)) = self.clock_sweep else {
            return Ok((
                self.clock.unwrap_or((12, 0)),
                self.rate.map(Timelapse::Rate),
            ));
        };
        if self.clock.is_some() {
            return Err("`clock` and `clock_sweep` both set the start time; give one".into());
        }
        let minutes = |(h, m): (u8, u8)| i32::from(h) * 60 + i32::from(m);
        let span = match (minutes(to) - minutes(from)).rem_euclid(24 * 60) {
            0 => 24 * 60,
            m => m,
        } as f32
            * 60.0;
        let over = match (over, self.rate) {
            (Some(s), None) => s,
            (None, Some(rate)) => span / 3600.0 / rate,
            (Some(_), Some(_)) => {
                return Err(
                    "`clock_sweep` gives its seconds and `timelapse_hours_per_s` its pace; give one"
                        .into(),
                );
            }
            (None, None) => {
                return Err(
                    "`clock_sweep` needs its seconds (`06:00 -> 20:00, 70`) or `timelapse_hours_per_s`"
                        .into(),
                );
            }
        };
        if !(over > 0.0 && over <= 86_400.0) {
            return Err(format!("a clock sweep over {over} s (0 to a day)"));
        }
        Ok((from, Some(Timelapse::Sweep { span, over, end })))
    }

    fn cinema(&self) -> Result<(Cinema, (u8, u8), Option<Look>), String> {
        let (camera, heading, look) = self.camera()?;
        let (clock, timelapse) = self.clock()?;
        let path = matches!(camera, Camera::Path { .. });
        if path
            && (self.subject.is_some_and(|s| s != Subject::Player)
                || self.keep_vehicle == Some(true)
                || self.car_model.is_some())
        {
            return Err(
                "`camera = path` carries nothing (the player goes along hidden): no `subject`, `keep_vehicle` or `car_model`"
                    .into(),
            );
        }
        let subject = match (self.subject, self.keep_vehicle) {
            (Some(s), Some(true)) if s != Subject::CurrentVehicle => {
                return Err("`keep_vehicle = true` and `subject` disagree".into());
            }
            (None, Some(true)) => Subject::CurrentVehicle,
            (s, _) if path => s.unwrap_or(Subject::Player),
            (s, _) => s.unwrap_or(Subject::Car),
        };
        if self.car_model.is_some() && subject == Subject::Player {
            return Err("`car_model` needs a car (`subject = car` or `current_vehicle`)".into());
        }
        if !self.stops.is_empty() && !path {
            return Err("`stop` is for `camera = path` (a tour)".into());
        }
        let cinema = Cinema {
            tour: self.stops.clone(),
            camera,
            fov: self.fov,
            camera_type: self
                .camera_type
                .unwrap_or_else(|| Cinema::default().camera_type),
            timelapse,
            subject,
            heading,
            car_model: self.car_model,
        };
        Ok((cinema, clock, look))
    }

    fn finish(mut self) -> Result<Scene, String> {
        let at = |what: &str| format!("scene `{}` (line {}): {what}", self.name, self.line);
        valid_name(&self.name).map_err(|e| at(&e))?;
        if !self.stops.is_empty() {
            if !self.waypoints.is_empty() {
                return Err(at("a tour (`stop`) has no `waypoint`, `orbit` or `place`"));
            }
            // The path is the first stop, held for the whole tour (the
            // tour itself places the camera).
            let first = &self.stops[0];
            let hold: f32 = self.stops.iter().map(|s| s.hold).sum();
            self.waypoints.push(Waypoint {
                x: first.at.0,
                y: first.at.1,
                z: first.z,
                speed: 1.0,
                hold,
            });
        }
        if self.waypoints.is_empty() {
            return Err(at("no `waypoint`, `orbit` or `place`"));
        }
        let (cinema, clock, follow_look) = self.cinema().map_err(|e| at(&e))?;
        let path = if self.closed || self.orbit {
            self.waypoints.clone()
        } else {
            there_and_back(&self.waypoints)
        };
        let first = path[0];
        let mut scene = Scene {
            name: self.name.to_ascii_lowercase(),
            about: String::new(),
            clock,
            weather: self.weather.unwrap_or_else(|| "sunny".into()),
            spawn: self.spawn.unwrap_or((first.x, first.y)),
            path,
            heights: self.heights.unwrap_or(Heights::Ground {
                reference: DEFAULT_REFERENCE,
            }),
            look: follow_look.or(self.look).unwrap_or(Look::Travel),
            yaw: self.yaw,
            pitch: self.pitch,
            sweep: self.sweep,
            hold: self.hold,
            cinema: Box::new(cinema),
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

/// `hour:minute`.
/// `name, x, y, z, heading, pitch, hh:mm, weather[, hold_s]`.
fn stop(value: &str) -> Result<Stop, String> {
    const FORM: &str = "stop is `name, x, y, z, heading, pitch, hh:mm, weather[, hold_s]`";
    let parts: Vec<&str> = value.split(',').map(str::trim).collect();
    if !(8..=9).contains(&parts.len()) {
        return Err(FORM.into());
    }
    let name = parts[0].to_owned();
    valid_name(&name)?;
    let absolute = parts[3].starts_with('@');
    let mut fields: Vec<&str> = parts[1..6].to_vec();
    fields[2] = fields[2].trim_start_matches('@');
    let v = numbers(&fields.join(","), 5, 5).map_err(|e| format!("{FORM}: {e}"))?;
    place(v[0], v[1])?;
    height_in_range(v[2])?;
    if !(-89.0..=89.0).contains(&v[4]) {
        return Err(format!("pitch {} is not in -89..89 degrees", v[4]));
    }
    let clock = time_of_day(parts[6])?;
    let weather = parts[7].to_ascii_lowercase();
    if !WEATHERS.contains(&weather.as_str()) {
        return Err(format!(
            "{:?} is not a weather ({})",
            parts[7],
            WEATHERS.join(", ")
        ));
    }
    let hold = match parts.get(8) {
        Some(h) => numbers(h, 1, 1)?[0],
        None => DEFAULT_STOP_HOLD,
    };
    if !(MIN_STOP_HOLD..=3600.0).contains(&hold) {
        return Err(format!(
            "a stop's hold {hold} is not in {MIN_STOP_HOLD}..3600 s"
        ));
    }
    Ok(Stop {
        name,
        at: (v[0], v[1]),
        z: v[2],
        absolute,
        heading: v[3],
        pitch: v[4].to_radians(),
        clock,
        weather,
        hold,
    })
}

fn time_of_day(value: &str) -> Result<(u8, u8), String> {
    let (h, m) = value.split_once(':').ok_or("clock is hour:minute")?;
    let h: u8 = h.trim().parse().map_err(|_| "clock is hour:minute")?;
    let m: u8 = m.trim().parse().map_err(|_| "clock is hour:minute")?;
    if h > 23 || m > 59 {
        return Err(format!("{h}:{m} is not a time of day"));
    }
    Ok((h, m))
}

fn yes_no(key: &str, value: &str) -> Result<bool, String> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "yes" | "1" => Ok(true),
        "false" | "no" | "0" => Ok(false),
        _ => Err(format!("{key} is true or false")),
    }
}

/// A point in the world (x, y, z absolute).
fn point(value: &str) -> Result<Vec3, String> {
    let v = numbers(value, 3, 3)?;
    place(v[0], v[1])?;
    height_in_range(v[2])?;
    Ok((v[0], v[1], v[2]))
}

/// An offset in the subject's frame (right, forward, up).
fn offset(value: &str) -> Result<Vec3, String> {
    let v = numbers(value, 3, 3)?;
    if v.iter().any(|c| c.abs() > 200.0) {
        return Err("an offset is within 200 m of the subject".into());
    }
    Ok((v[0], v[1], v[2]))
}

/// `06:00 -> 20:00[, seconds][, hold|loop|bounce]`.
fn clock_sweep(value: &str) -> Result<SweepLine, String> {
    const FORM: &str = "clock_sweep is `hh:mm -> hh:mm[, seconds][, hold|loop|bounce]`";
    let mut parts = value.split(',');
    let (from, to) = parts.next().unwrap_or("").split_once("->").ok_or(FORM)?;
    let (from, to) = (time_of_day(from.trim())?, time_of_day(to.trim())?);
    let (mut over, mut end) = (None, None);
    for part in parts.map(str::trim) {
        match part.to_ascii_lowercase().as_str() {
            "hold" if end.is_none() => end = Some(SweepEnd::Hold),
            "loop" if end.is_none() => end = Some(SweepEnd::Loop),
            "bounce" if end.is_none() => end = Some(SweepEnd::Bounce),
            _ if over.is_none() && end.is_none() => over = Some(numbers(part, 1, 1)?[0]),
            _ => return Err(FORM.into()),
        }
    }
    Ok((from, to, over, end.unwrap_or(SweepEnd::Hold)))
}

fn apply(d: &mut Draft, key: &str, value: &str) -> Result<(), String> {
    match key {
        "clock" => d.clock = Some(time_of_day(value)?),
        "clock_sweep" => d.clock_sweep = Some(clock_sweep(value)?),
        "timelapse_hours_per_s" => {
            let r = numbers(value, 1, 1)?[0];
            if !(r > 0.0 && r <= 24.0) {
                return Err(format!("timelapse_hours_per_s {r} is not in (0, 24]"));
            }
            d.rate = Some(r);
        }
        "camera" | "camera_mode" => {
            d.camera = Some(match value.to_ascii_lowercase().as_str() {
                "follow" => Mode::Follow,
                "free" => Mode::Free,
                "orbit" => Mode::Orbit,
                "car" | "mounted" => Mode::Car,
                "path" => Mode::Path,
                _ => return Err("camera is follow, free, orbit, car or path".into()),
            });
        }
        "camera_pos" => d.camera_pos = Some(point(value)?),
        "camera_look_at" => {
            let lower = value.to_ascii_lowercase();
            d.camera_look = Some(match lower.strip_prefix("subject") {
                Some(rest) if rest.trim().is_empty() => Target::Subject((0.0, 0.0, 0.0)),
                Some(rest) => {
                    Target::Subject(offset(rest.trim_start().strip_prefix(',').ok_or(
                        "camera_look_at is `x, y, z` or `subject[, right, forward, up]`",
                    )?)?)
                }
                None => Target::Point(point(value)?),
            });
        }
        "fov" => {
            let f = numbers(value, 1, 1)?[0];
            if !(5.0..=130.0).contains(&f) {
                return Err(format!("fov {f} is not in 5..130 degrees"));
            }
            d.fov = Some(f);
        }
        "camera_type" => {
            d.camera_type = Some(
                match value.strip_prefix("0x").or(value.strip_prefix("0X")) {
                    Some(hex) => u32::from_str_radix(hex, 16)
                        .map_err(|_| format!("{value:?} is not a 32-bit hash"))?,
                    None if !value.is_empty()
                        && value
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_') =>
                    {
                        super::joaat(value.as_bytes())
                    }
                    None => return Err("camera_type is a name or a 0x hash".into()),
                },
            );
        }
        "orbit_radius" => {
            let r = numbers(value, 1, 1)?[0];
            if !(0.5..=2000.0).contains(&r) {
                return Err(format!("orbit_radius {r} is not in 0.5..2000 m"));
            }
            d.orbit_radius = Some(r);
        }
        "orbit_height" => {
            let h = numbers(value, 1, 1)?[0];
            if !(-50.0..=1000.0).contains(&h) {
                return Err(format!("orbit_height {h} is not in -50..1000 m"));
            }
            d.orbit_height = Some(h);
        }
        "orbit_speed" => {
            let s = numbers(value, 1, 1)?[0];
            if !(-360.0..=360.0).contains(&s) {
                return Err(format!(
                    "orbit_speed {s} is not in -360..360 degrees a second"
                ));
            }
            d.orbit_speed = Some(s);
        }
        "orbit_start" => d.orbit_start = Some(numbers(value, 1, 1)?[0]),
        "orbit_center" | "orbit_centre" => d.orbit_center = Some(point(value)?),
        "car_offset" => d.car_offset = Some(offset(value)?),
        "stop" => {
            if !d.waypoints.is_empty() {
                return Err("a tour (`stop`) has no `waypoint`, `orbit` or `place`".into());
            }
            d.stops.push(stop(value)?);
        }
        "smooth_s" => {
            let s = numbers(value, 1, 1)?[0];
            if !(0.0..=30.0).contains(&s) {
                return Err(format!("smooth_s {s} is not in 0..30 s"));
            }
            d.smooth = Some(s);
        }
        "subject" => {
            d.subject = Some(match value.to_ascii_lowercase().as_str() {
                "car" => Subject::Car,
                "player" => Subject::Player,
                "current_vehicle" => Subject::CurrentVehicle,
                _ => return Err("subject is car, player or current_vehicle".into()),
            });
        }
        "keep_vehicle" => d.keep_vehicle = Some(yes_no(key, value)?),
        "heading" => d.heading = Some(numbers(value, 1, 1)?[0]),
        "car_model" => {
            let key = value
                .strip_prefix("0x")
                .or(value.strip_prefix("0X"))
                .and_then(|hex| u64::from_str_radix(hex, 16).ok())
                .filter(|k| *k != 0)
                .ok_or("car_model is a 64-bit model key, 0x and hex (scout logs them)")?;
            d.car_model = Some(key);
        }
        "place" => {
            if !d.waypoints.is_empty() {
                return Err("a scene has waypoints, an orbit or a place, one of them".into());
            }
            let v = numbers(value, 3, 4)?;
            place(v[0], v[1])?;
            height_in_range(v[2])?;
            d.waypoints.push(Waypoint {
                x: v[0],
                y: v[1],
                z: v[2],
                speed: 1.0,
                hold: 0.0,
            });
            if let Some(h) = v.get(3) {
                d.heading = Some(*h);
            }
            d.placed = true;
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
            d.follow_key
                .get_or_insert(if key == "look" { "look" } else { "look_at" });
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
        "yaw" => {
            d.follow_key.get_or_insert("yaw");
            d.yaw = numbers(value, 1, 1)?[0].to_radians();
        }
        "pitch" => {
            d.follow_key.get_or_insert("pitch");
            let p = numbers(value, 1, 1)?[0];
            if !(-89.0..=89.0).contains(&p) {
                return Err(format!("pitch {p} is not in -89..89 degrees"));
            }
            d.pitch = Some(p.to_radians());
        }
        "sweep" => {
            d.follow_key.get_or_insert("sweep");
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
        "closed" => d.closed = yes_no(key, value)?,
        "waypoint" => {
            if d.placed {
                return Err("a scene has waypoints, an orbit or a place, one of them".into());
            }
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
            if d.placed {
                return Err("a scene has waypoints, an orbit or a place, one of them".into());
            }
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
            cinema: Box::default(),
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
    fn a_cinematic_scene_reads_every_new_key() {
        let text = "\
[mount]
place = 1, 2, 0.6, 120
camera = car
car_offset = 0.6, 3.4, 1.3
camera_look_at = subject, 0, 0.7, 0.9
fov = 35
camera_type = 0x1234
clock_sweep = 06:00 -> 20:00, 70
car_model = 0x2C2AED8CDC208C27

[ring]
clock = 9:00
timelapse_hours_per_s = 0.5
subject = player
waypoint = 0, 0, 1, 2
waypoint = 0, 50, 1, 2
orbit_radius = 4
orbit_center = 10, 20, 30

[still]
place = 5, 6, 7
camera_pos = 0, 0, 50
camera_look_at = 100, 0, 0
keep_vehicle = true
camera_type = MY_CAMERA
timelapse_hours_per_s = 2
clock_sweep = 20:00 -> 20:00, loop
";
        let scenes = parse_file(text, "file").unwrap();
        let mount = &scenes[0];
        assert_eq!(mount.path.len(), 1);
        assert_eq!(
            (mount.path[0].x, mount.path[0].y, mount.path[0].z),
            (1.0, 2.0, 0.6)
        );
        assert_eq!(
            mount.cinema.camera,
            Camera::Mounted {
                offset: (0.6, 3.4, 1.3),
                look: Target::Subject((0.0, 0.7, 0.9)),
            }
        );
        assert_eq!(mount.cinema.heading, Some(120.0));
        assert_eq!(mount.cinema.fov, Some(35.0));
        assert_eq!(mount.cinema.camera_type, 0x1234);
        assert_eq!(mount.cinema.car_model, Some(0x2C2A_ED8C_DC20_8C27));
        assert_eq!(mount.cinema.subject, Subject::Car);
        assert_eq!(mount.clock, (6, 0));
        assert_eq!(
            mount.cinema.timelapse,
            Some(Timelapse::Sweep {
                span: 14.0 * 3600.0,
                over: 70.0,
                end: SweepEnd::Hold,
            })
        );
        assert_eq!(mount.clock_at(35.0), (13, 0, 0));
        assert_eq!(mount.clock_at(1000.0), (20, 0, 0));
        assert_eq!(
            mount.look,
            Look::Travel,
            "the follow camera's look is untouched"
        );
        assert!(
            mount.about.contains("car camera (fov 35)"),
            "{}",
            mount.about
        );
        assert!(
            mount
                .about
                .contains("the clock sweeps 06:00 -> 20:00 over 70 s (then held)"),
            "{}",
            mount.about
        );

        let ring = &scenes[1];
        assert_eq!(
            ring.cinema.camera,
            Camera::Orbit {
                centre: Some((10.0, 20.0, 30.0)),
                radius: 4.0,
                height: 1.5,
                speed: 6.0,
                start: 0.0,
                look: Target::Point((10.0, 20.0, 30.0)),
            },
            "orbit_* alone means an orbit, looking at its centre"
        );
        assert_eq!(ring.cinema.subject, Subject::Player);
        assert_eq!(ring.cinema.timelapse, Some(Timelapse::Rate(0.5)));
        assert_eq!(ring.clock_at(4.0), (11, 0, 0));
        assert_eq!(ring.cinema.heading, None);
        let pose = ring.pose(1.0);
        assert_eq!(ring.subject_heading(&pose), pose.travel, "along the path");

        let still = &scenes[2];
        assert_eq!(
            still.cinema.camera,
            Camera::Free {
                at: (0.0, 0.0, 50.0),
                look: Target::Point((100.0, 0.0, 0.0)),
            }
        );
        assert_eq!(still.cinema.subject, Subject::CurrentVehicle);
        assert_eq!(still.cinema.camera_type, super::super::joaat(b"my_camera"));
        assert_eq!(still.cinema.heading, None);
        // The same time to the same time is a whole day, at 2 game hours a second.
        assert_eq!(
            still.cinema.timelapse,
            Some(Timelapse::Sweep {
                span: 86_400.0,
                over: 12.0,
                end: SweepEnd::Loop,
            })
        );
        assert_eq!(still.clock_at(3.0), (2, 0, 0));
        assert_eq!(still.clock_at(13.0), (22, 0, 0), "looped");
    }

    #[test]
    fn a_scene_without_the_new_keys_is_as_before() {
        let text = "[pan]\nclock = 9:30\nlook = heading 90\npitch = -6\nwaypoint = 0, 0, 10, 4\nwaypoint = 0, 100, 10, 4\n";
        let pan = &parse_file(text, "f").unwrap()[0];
        assert_eq!(*pan.cinema, Cinema::default());
        assert!(!pan.cinema.camera.detached());
        assert_eq!(pan.clock_at(500.0), (9, 30, 0), "the clock stays paused");
        assert_eq!(
            pan.about,
            "2 waypoints, heights above the ground, 09:30, sunny, a lap about 50 s"
        );
    }

    #[test]
    fn a_heading_under_the_follow_camera_turns_the_car_as_look_does() {
        let placed = &parse_file("place = 1, 2, 3, 45\n", "f").unwrap()[0];
        assert_eq!(placed.look, Look::Heading(45.0));
        assert_eq!(placed.cinema.heading, None);
        assert_eq!(placed.pose(99.0).at, (1.0, 2.0), "a place stays put");
        let headed = &parse_file("heading = 30\nwaypoint = 1, 2, 3, 4\n", "f").unwrap()[0];
        assert_eq!(headed.look, Look::Heading(30.0));
        let e = parse_file(
            "heading = 30\nlook = heading 10\nwaypoint = 1, 2, 3, 4\n",
            "f",
        )
        .unwrap_err();
        assert!(e.contains("give one"), "{e}");
    }

    #[test]
    fn a_bad_cinematic_line_refuses_the_file_and_says_why() {
        let w = "waypoint = 1, 2, 3, 4\n";
        for (text, wanted) in [
            (format!("fov = 50\n{w}"), "needs a script camera"),
            (
                format!("camera_look_at = 1, 2, 3\n{w}"),
                "needs a script camera",
            ),
            (format!("camera = free\n{w}"), "needs `camera_pos`"),
            (format!("camera = orbit\n{w}"), "needs `orbit_radius`"),
            (format!("camera = car\n{w}"), "needs `car_offset`"),
            (
                format!("camera_pos = 1, 2, 3\ncar_offset = 0, 1, 1\n{w}"),
                "different cameras",
            ),
            (
                format!("camera = orbit\norbit_radius = 3\ncar_offset = 0, 1, 1\n{w}"),
                "is for `camera = car`",
            ),
            (
                format!("camera = car\ncar_offset = 0, 3, 1\npitch = -5\n{w}"),
                "steers the game's follow camera",
            ),
            (
                format!("car_offset = 0, 3, 1\nlook = heading 5\n{w}"),
                "`look` steers",
            ),
            (
                format!("clock = 10:00\nclock_sweep = 06:00 -> 08:00, 10\n{w}"),
                "both set the start",
            ),
            (
                format!("clock_sweep = 06:00 -> 08:00\n{w}"),
                "needs its seconds",
            ),
            (
                format!("clock_sweep = 06:00 -> 08:00, 10\ntimelapse_hours_per_s = 1\n{w}"),
                "give one",
            ),
            (
                format!("clock_sweep = 06:00 - 08:00, 10\n{w}"),
                "clock_sweep is",
            ),
            (
                format!("clock_sweep = 06:00 -> 25:00, 10\n{w}"),
                "not a time of day",
            ),
            (
                format!("clock_sweep = 06:00 -> 08:00, 10, 20\n{w}"),
                "clock_sweep is",
            ),
            (
                format!("clock_sweep = 06:00 -> 08:00, 0\n{w}"),
                "0 to a day",
            ),
            (format!("timelapse_hours_per_s = 0\n{w}"), "(0, 24]"),
            (
                format!("camera = car\ncar_offset = 0, 3, 1\nfov = 200\n{w}"),
                "5..130",
            ),
            (format!("camera = drone\n{w}"), "camera is follow"),
            (format!("orbit_radius = 0.1\n{w}"), "0.5..2000"),
            (format!("car_offset = 0, 300, 1\n{w}"), "within 200 m"),
            (
                format!("car_offset = 0, 0, 1\ncamera_look_at = subject, 0, 0, 1\n{w}"),
                "looks at the point it stands on",
            ),
            (
                format!("car_offset = 0, 3, 1\ncamera_look_at = subject 0, 0, 1\n{w}"),
                "camera_look_at is",
            ),
            (format!("car_model = 1234\n{w}"), "64-bit model key"),
            (format!("car_model = 0x0\n{w}"), "64-bit model key"),
            (
                format!("subject = player\ncar_model = 0x1234\n{w}"),
                "needs a car",
            ),
            (format!("subject = dog\n{w}"), "subject is car"),
            (
                format!("subject = player\nkeep_vehicle = true\n{w}"),
                "disagree",
            ),
            (format!("keep_vehicle = maybe\n{w}"), "true or false"),
            (format!("camera_type = a b\n{w}"), "camera_type is"),
            (format!("place = 1, 2, 3\n{w}"), "one of them"),
            (format!("{w}place = 1, 2, 3\n"), "one of them"),
            (
                "orbit = 5, 5, 100, 30, 6\nplace = 1, 2, 3\n".into(),
                "one of them",
            ),
            ("place = 1, 2\n".into(), "3 to 4 numbers"),
        ] {
            let e = parse_file(&text, "f").unwrap_err();
            assert!(e.contains(wanted), "{text:?}: {e}");
        }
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
            ("[a]\nzoom = 50\nwaypoint = 1, 2, 3, 4\n", "unknown key"),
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

    #[test]
    fn a_path_camera_reads_its_keys_and_carries_nothing() {
        let text = "camera = path\nfov = 50\nsmooth_s = 3\nheights = ground, 0\nlook = heading 70\npitch = -4\nclosed = false\nwaypoint = 0, 0, 1.7, 2\nwaypoint = 0, 100, 1.7, 2\n";
        let s = &parse_file(text, "walk").unwrap()[0];
        assert_eq!(s.cinema.camera, Camera::Path { smooth: 3.0 });
        assert!(s.cinema.camera.detached());
        assert_eq!(s.cinema.subject, Subject::Player);
        assert_eq!(s.cinema.fov, Some(50.0));
        assert_eq!(s.look, Look::Heading(70.0));
        assert!(s.about.contains("path camera") && s.about.contains("the player hidden"));
        let plain = &parse_file("camera = path\nwaypoint = 1, 2, 3, 4\n", "p").unwrap()[0];
        assert_eq!(
            plain.cinema.camera,
            Camera::Path {
                smooth: DEFAULT_SMOOTH
            }
        );
        let w = "waypoint = 1, 2, 3, 4\n";
        for (text, wanted) in [
            (
                format!("camera = path\nsubject = car\n{w}"),
                "carries nothing",
            ),
            (
                format!("camera = path\nkeep_vehicle = true\n{w}"),
                "carries nothing",
            ),
            (
                format!("camera = path\ncar_model = 0x2C2AED8CDC208C27\n{w}"),
                "carries nothing",
            ),
            (
                format!("camera = path\ncamera_look_at = 1, 2, 3\n{w}"),
                "is not for `camera = path`",
            ),
            (
                format!("camera = path\nheading = 10\n{w}"),
                "is not for `camera = path`",
            ),
            (
                format!("camera = path\ncar_offset = 0, 1, 1\n{w}"),
                "is for `camera = car`",
            ),
            (
                format!("smooth_s = 2\n{w}"),
                "`smooth_s` is for `camera = path`",
            ),
            (format!("camera = path\nsmooth_s = 31\n{w}"), "not in 0..30"),
        ] {
            let e = parse_file(&text, "f").unwrap_err();
            assert!(e.contains(wanted), "{text:?}: {e}");
        }
    }

    #[test]
    fn a_path_camera_moves_along_its_path_smoothly_and_holds_still() {
        let text = "camera = path\nheights = ground, 0\nlook = heading 90\npitch = 0\nclosed = false\nwaypoint = 0, 0, 1.7, 2, 4\nwaypoint = 0, 100, 1.7, 2\n";
        let s = &parse_file(text, "walk").unwrap()[0];
        // 4 s held at the start, 50 s up, 50 s back.
        assert_eq!(s.lap(), 104.0);
        let at = |t: f32| s.path_view(t, Some(1.0)).unwrap();
        // Held: still, 1.7 m over the ground, looking west, level.
        let held = at(1.5);
        assert!(
            held.eye.0.abs() < 1e-3 && held.eye.1.abs() < 1e-3,
            "{held:?}"
        );
        assert!((held.eye.2 - 2.7).abs() < 1e-3);
        let (heading, pitch) = held.aim();
        assert!((heading - 90.0).abs() < 1e-3 && pitch.abs() < 1e-3);
        // Mid-leg it moves at the leg's speed.
        let (a, b) = (at(20.0), at(21.0));
        assert!(((b.eye.1 - a.eye.1) - 2.0).abs() < 1e-3, "{a:?} {b:?}");
        // Easing out of the hold: no step in speed, slower than the leg at first.
        let step = |t: f32| at(t + 0.05).eye.1 - at(t).eye.1;
        assert!(step(4.0) < step(6.0) && step(4.0) > 0.0);
        // Every view is a continuous function of the moment.
        let mut last = at(0.0).eye;
        for i in 1..=2080 {
            let e = at(i as f32 * 0.05).eye;
            let d = ((e.0 - last.0).powi(2) + (e.1 - last.1).powi(2)).sqrt();
            assert!(d < 0.11, "a jump of {d} m at {} s", i as f32 * 0.05);
            last = e;
        }
        // Without smoothing it is the path itself.
        let sharp = &parse_file(&format!("smooth_s = 0\n{text}"), "s").unwrap()[0];
        assert_eq!(
            sharp.path_view(20.0, Some(1.0)).unwrap().eye.1,
            s.pose(20.0).at.1
        );
        // Other cameras have no path view.
        let follow = &parse_file("waypoint = 1, 2, 3, 4\n", "f").unwrap()[0];
        assert_eq!(follow.path_view(1.0, None), None);
    }

    #[test]
    fn a_tour_reads_its_stops_and_says_where_it_is() {
        let text = "camera = path\nstop = sun, 2013, 450, 1.7, 0, -8, 09:00, sunny\nstop = rain, 1983, 500, 1.2, 80, -6, 21:30, am_heavyrain, 40\n";
        let s = &parse_file(text, "knobs").unwrap()[0];
        let tour = &s.cinema.tour;
        assert_eq!(tour.len(), 2);
        assert_eq!(tour[0].name, "sun");
        assert_eq!(tour[0].hold, DEFAULT_STOP_HOLD);
        assert_eq!(tour[1].clock, (21, 30));
        assert!(!tour[0].absolute);
        let water = &parse_file(
            "camera = path\nstop = w, 1, 2, @3.5, 0, 0, 17:30, sunny\n",
            "w",
        )
        .unwrap()[0];
        assert!(water.cinema.tour[0].absolute && water.cinema.tour[0].z == 3.5);
        assert_eq!(tour[1].weather, "am_heavyrain");
        assert!((tour[1].pitch - (-6f32).to_radians()).abs() < 1e-6);
        assert_eq!(s.spawn, (2013.0, 450.0));
        assert_eq!(s.lap(), 70.0);
        assert!(
            s.about.starts_with("a tour of 2 stops (sun, rain)"),
            "{}",
            s.about
        );
        assert_eq!(s.tour_at(0.0), Some((0, 0.0)));
        assert_eq!(s.tour_at(29.5), Some((0, 29.5)));
        assert_eq!(s.tour_at(31.0), Some((1, 1.0)));
        assert_eq!(s.tour_at(500.0), Some((1, 470.0)), "the last stop is held");
        let plain = &parse_file("camera = path\nwaypoint = 1, 2, 3, 4\n", "p").unwrap()[0];
        assert_eq!(plain.tour_at(1.0), None);
        for (text, wanted) in [
            (
                "stop = a, 1, 2, 3, 0, 0, 10:00, sunny\n",
                "is for `camera = path`",
            ),
            (
                "camera = path\nstop = a, 1, 2, 3, 0, 0, 10:00\n",
                "stop is `name",
            ),
            (
                "camera = path\nstop = a, 1, 2, 3, 0, 0, 10:00, snow\n",
                "is not a weather",
            ),
            (
                "camera = path\nstop = a, 1, 2, 3, 0, 0, 10:00, sunny, 5\n",
                "a stop's hold",
            ),
            (
                "camera = path\nstop = a, 1, 2, 3, 0, 95, 10:00, sunny\n",
                "pitch 95",
            ),
            (
                "camera = path\nwaypoint = 1, 2, 3, 4\nstop = a, 1, 2, 3, 0, 0, 10:00, sunny\n",
                "has no `waypoint`",
            ),
        ] {
            let e = parse_file(text, "f").unwrap_err();
            assert!(e.contains(wanted), "{text:?}: {e}");
        }
    }
}
