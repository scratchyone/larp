//! A scene's cinematic side: a camera of its own, detached from the car
//! (fixed in the world, orbiting the subject or a point, or mounted on the
//! subject), a time-of-day sweep run on the flight's clock, and what the
//! scene moves (the small car, a car model of its own, the player on foot or
//! the vehicle the player is in). Parsed in [`super::scene`]; driven in
//! [`super`].
//!
//! Every value here is a function of the flight's time, so with
//! `LARP_BENCH_FRAME_LOCK` frame n shows the same camera and the same sun on
//! every run.
//!
//! Directions follow the title: headings in degrees, 0 north (+y),
//! counter-clockwise (90 is west); a subject's frame is (right, forward,
//! up) in metres.

/// A point or an offset (x, y, z), metres.
pub(super) type Vec3 = (f32, f32, f32);

/// A day in game seconds.
const DAY: f64 = 86_400.0;

/// The script camera type asked for when a scene gives none: the name the
/// title's scripts use for a plain scripted camera, hashed with `joaat`.
pub(super) const DEFAULT_CAMERA_TYPE: &str = "DEFAULT_SCRIPTED_CAMERA";

/// What the scene places and moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Subject {
    /// A car made for the route (the small car, or `car_model`).
    Car,
    /// The player on foot.
    Player,
    /// The vehicle the player is in at setup (else a car is made).
    CurrentVehicle,
}

/// What the camera looks at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Target {
    /// A point in the world.
    Point(Vec3),
    /// The subject, offset in its own frame (right, forward, up).
    Subject(Vec3),
}

/// Where the picture comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Camera {
    /// The game's own camera behind the car, turned with `look`, `yaw`,
    /// `pitch` and `sweep` (as before this module).
    Follow,
    /// A script camera fixed at a point.
    Free { at: Vec3, look: Target },
    /// A script camera circling the subject (or a point), `radius` out and
    /// `height` above it, `speed` degrees a second counter-clockwise from
    /// `start` degrees off the subject's heading (off north for a point).
    Orbit {
        centre: Option<Vec3>,
        radius: f32,
        height: f32,
        speed: f32,
        start: f32,
        look: Target,
    },
    /// A script camera held at an offset in the subject's frame.
    Mounted { offset: Vec3, look: Target },
    /// A script camera that is the flight itself: it travels the scene's
    /// path at the scene's heights, turned by `look`, `pitch`, `yaw` and
    /// `sweep` as the follow camera is, its place and its look averaged
    /// over `smooth` seconds of the path around each moment (corners
    /// rounded, holds eased into and out of). Nothing carries it: the
    /// player, hidden and without collision, goes along behind it so the
    /// world streams and populates around the camera. Its view comes from
    /// [`super::scene::Scene::path_view`].
    Path { smooth: f32 },
}

/// How a clock sweep ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SweepEnd {
    /// The clock stays at the end.
    Hold,
    /// The sweep starts again.
    Loop,
    /// The sweep runs back and forth.
    Bounce,
}

/// The clock running from the scene's start time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Timelapse {
    /// `span` game seconds (up to a day) over `over` seconds of the flight.
    Sweep { span: f32, over: f32, end: SweepEnd },
    /// Game hours per second of the flight, round the clock.
    Rate(f32),
}

/// One stop of a tour (`stop =` lines, a path camera only): the camera cut
/// to a place, looking one way, with its own time and weather, held still
/// for `hold` seconds. Near the end of the hold the route asks for the
/// frames to be captured and for GPU profiles ([`super::tour`]).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Stop {
    pub(super) name: String,
    pub(super) at: (f32, f32),
    /// Metres above the ground there (the highest surface under the
    /// place, looked for from the sky), or absolute (written `@z`: over
    /// water, whose surface the ground does not include).
    pub(super) z: f32,
    pub(super) absolute: bool,
    /// Degrees (0 north, counter-clockwise).
    pub(super) heading: f32,
    /// Radians, up positive.
    pub(super) pitch: f32,
    pub(super) clock: (u8, u8),
    pub(super) weather: String,
    pub(super) hold: f32,
}

/// The scene's cinematic settings; the default is the plain bench flight.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Cinema {
    pub(super) camera: Camera,
    /// Degrees (a script camera's field of view); none: the title's default.
    pub(super) fov: Option<f32>,
    /// The script camera type: `joaat` of its name, or as given.
    pub(super) camera_type: u32,
    pub(super) timelapse: Option<Timelapse>,
    pub(super) subject: Subject,
    /// The subject's heading (degrees) under a script camera; none: along
    /// the path.
    pub(super) heading: Option<f32>,
    /// The 64-bit model key of the car made; none: the small car.
    pub(super) car_model: Option<u64>,
    /// A tour's stops, in order (empty: no tour).
    pub(super) tour: Vec<Stop>,
}

impl Default for Cinema {
    fn default() -> Cinema {
        Cinema {
            camera: Camera::Follow,
            fov: None,
            camera_type: super::joaat(DEFAULT_CAMERA_TYPE.as_bytes()),
            timelapse: None,
            subject: Subject::Car,
            heading: None,
            car_model: None,
            tour: Vec::new(),
        }
    }
}

/// The subject at a moment: its place and heading (degrees).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Placed {
    pub(super) at: Vec3,
    pub(super) heading: f32,
}

/// A script camera's view: where it is and the point it looks at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct View {
    pub(super) eye: Vec3,
    pub(super) target: Vec3,
}

/// The unit vector ahead along `heading` (degrees).
pub(super) fn forward(heading: f32) -> (f32, f32) {
    let h = heading.to_radians();
    (-h.sin(), h.cos())
}

/// The unit vector to the right of `heading` (degrees).
pub(super) fn right(heading: f32) -> (f32, f32) {
    let h = heading.to_radians();
    (h.cos(), h.sin())
}

/// The unit vector along `heading` (degrees) tilted by `pitch` (radians, up positive).
pub(super) fn direction(heading: f32, pitch: f32) -> Vec3 {
    let (fx, fy) = forward(heading);
    let flat = pitch.cos();
    (fx * flat, fy * flat, pitch.sin())
}

/// A point at `offset` (right, forward, up) in the frame of `of`.
pub(super) fn relative(of: &Placed, offset: Vec3) -> Vec3 {
    let (fx, fy) = forward(of.heading);
    let (rx, ry) = right(of.heading);
    (
        of.at.0 + rx * offset.0 + fx * offset.1,
        of.at.1 + ry * offset.0 + fy * offset.1,
        of.at.2 + offset.2,
    )
}

impl Target {
    pub(super) fn point(&self, subject: &Placed) -> Vec3 {
        match *self {
            Target::Point(p) => p,
            Target::Subject(o) => relative(subject, o),
        }
    }
}

impl Camera {
    /// Whether a script camera replaces the game's.
    pub(super) fn detached(&self) -> bool {
        !matches!(self, Camera::Follow)
    }

    /// The name used in logs and scene descriptions.
    pub(super) fn mode(&self) -> &'static str {
        match self {
            Camera::Follow => "follow",
            Camera::Free { .. } => "free",
            Camera::Orbit { .. } => "orbit",
            Camera::Mounted { .. } => "car",
            Camera::Path { .. } => "path",
        }
    }

    /// The view `seconds` into the flight with the subject at `subject`;
    /// none for the game's own camera and for a path camera (whose view is
    /// the scene's, not the subject's).
    pub(super) fn view(&self, subject: &Placed, seconds: f32) -> Option<View> {
        let (eye, look) = match *self {
            Camera::Follow | Camera::Path { .. } => return None,
            Camera::Free { at, look } => (at, look),
            Camera::Orbit {
                centre,
                radius,
                height,
                speed,
                start,
                look,
            } => {
                let (c, base) = match centre {
                    Some(c) => (c, 0.0),
                    None => (subject.at, subject.heading),
                };
                let (dx, dy) = forward(base + start + speed * seconds);
                ((c.0 + dx * radius, c.1 + dy * radius, c.2 + height), look)
            }
            Camera::Mounted { offset, look } => (relative(subject, offset), look),
        };
        Some(View {
            eye,
            target: look.point(subject),
        })
    }
}

impl View {
    /// The distance from the eye to the point looked at.
    pub(super) fn reach(&self) -> f32 {
        let (dx, dy, dz) = (
            self.target.0 - self.eye.0,
            self.target.1 - self.eye.1,
            self.target.2 - self.eye.2,
        );
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    /// The view's heading and pitch (degrees; pitch up positive).
    pub(super) fn aim(&self) -> (f32, f32) {
        let flat = (self.target.0 - self.eye.0).hypot(self.target.1 - self.eye.1);
        (
            super::scene::heading((self.eye.0, self.eye.1), (self.target.0, self.target.1)),
            (self.target.2 - self.eye.2).atan2(flat).to_degrees(),
        )
    }
}

/// The clock (hour, minute, second) `seconds` into the flight, from
/// `start` (hour, minute), whole game seconds rounded down.
pub(super) fn clock_at(start: (u8, u8), lapse: Option<Timelapse>, seconds: f32) -> (u8, u8, u8) {
    let from = f64::from(start.0) * 3600.0 + f64::from(start.1) * 60.0;
    let t = f64::from(seconds.max(0.0));
    let game = match lapse {
        None => from,
        Some(Timelapse::Rate(rate)) => from + f64::from(rate) * 3600.0 * t,
        Some(Timelapse::Sweep { span, over, end }) => {
            let over = f64::from(over);
            let into = match end {
                SweepEnd::Hold => t.min(over),
                SweepEnd::Loop => t % over,
                SweepEnd::Bounce => {
                    let q = t % (2.0 * over);
                    if q > over { 2.0 * over - q } else { q }
                }
            };
            from + f64::from(span) * into / over
        }
    };
    // A hair over, so a whole second reached in the arithmetic is not lost
    // to rounding.
    let s = ((game + 1e-6).rem_euclid(DAY).floor() as u32).min(DAY as u32 - 1);
    ((s / 3600) as u8, (s / 60 % 60) as u8, (s % 60) as u8)
}

/// A line on a timelapse for the log, from `start`.
pub(super) fn describe_timelapse(start: (u8, u8), lapse: Timelapse) -> String {
    match lapse {
        Timelapse::Rate(rate) => format!(
            "the clock runs from {:02}:{:02} at {rate} game hours a second",
            start.0, start.1
        ),
        Timelapse::Sweep { span, over, end } => {
            let (h, m, _) = clock_at(
                start,
                Some(Timelapse::Sweep {
                    span,
                    over,
                    end: SweepEnd::Hold,
                }),
                over,
            );
            let to = if span < DAY as f32 {
                format!("{h:02}:{m:02}")
            } else {
                "a full day".into()
            };
            format!(
                "the clock sweeps {:02}:{:02} -> {to} over {over} s ({})",
                start.0,
                start.1,
                match end {
                    SweepEnd::Hold => "then held",
                    SweepEnd::Loop => "looping",
                    SweepEnd::Bounce => "back and forth",
                }
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3) -> bool {
        (a.0 - b.0).abs() < 1e-3 && (a.1 - b.1).abs() < 1e-3 && (a.2 - b.2).abs() < 1e-3
    }

    fn at(x: f32, y: f32, z: f32, heading: f32) -> Placed {
        Placed {
            at: (x, y, z),
            heading,
        }
    }

    #[test]
    fn forward_and_right_follow_the_titles_headings() {
        let (fx, fy) = forward(0.0);
        assert!(fx.abs() < 1e-6 && (fy - 1.0).abs() < 1e-6, "0 is north");
        let (fx, fy) = forward(90.0);
        assert!((fx + 1.0).abs() < 1e-6 && fy.abs() < 1e-6, "90 is west");
        let (rx, ry) = right(0.0);
        assert!(
            (rx - 1.0).abs() < 1e-6 && ry.abs() < 1e-6,
            "east is right of north"
        );
        let (rx, ry) = right(90.0);
        assert!(
            rx.abs() < 1e-6 && (ry - 1.0).abs() < 1e-6,
            "north is right of west"
        );
        // The forward vector agrees with the path's heading of travel.
        let h = super::super::scene::heading((0.0, 0.0), forward(37.0));
        assert!((h - 37.0).abs() < 1e-3, "{h}");
    }

    #[test]
    fn an_offset_turns_with_the_subject() {
        // Facing west: forward is -x, right is +y.
        let car = at(100.0, 200.0, 10.0, 90.0);
        assert!(close(relative(&car, (0.0, 3.0, 1.0)), (97.0, 200.0, 11.0)));
        assert!(close(relative(&car, (2.0, 0.0, 0.0)), (100.0, 202.0, 10.0)));
        assert!(close(relative(&car, (0.0, 0.0, 0.0)), car.at));
    }

    #[test]
    fn a_mounted_camera_looks_back_at_the_windshield() {
        let cam = Camera::Mounted {
            offset: (0.0, 3.5, 1.3),
            look: Target::Subject((0.0, 0.6, 0.9)),
        };
        let car = at(0.0, 0.0, 5.0, 0.0);
        let v = cam.view(&car, 12.0).unwrap();
        assert!(close(v.eye, (0.0, 3.5, 6.3)));
        assert!(close(v.target, (0.0, 0.6, 5.9)));
        let (h, pitch) = v.aim();
        assert!(
            (h.abs() - 180.0).abs() < 1e-3,
            "looks south, back at the car: {h}"
        );
        assert!(pitch < 0.0 && pitch > -10.0, "a little down: {pitch}");
        // The same shot with the car turned: the camera turns with it.
        let turned = cam.view(&at(0.0, 0.0, 5.0, -90.0), 0.0).unwrap();
        assert!(close(turned.eye, (3.5, 0.0, 6.3)), "{:?}", turned.eye);
        assert_eq!(
            cam.view(&car, 0.0),
            cam.view(&car, 99.0),
            "a mount does not move"
        );
    }

    #[test]
    fn an_orbit_circles_the_subject_from_its_front() {
        let cam = Camera::Orbit {
            centre: None,
            radius: 4.0,
            height: 1.0,
            speed: 10.0,
            start: 0.0,
            look: Target::Subject((0.0, 0.0, 0.5)),
        };
        let car = at(10.0, 20.0, 2.0, 90.0);
        let v = cam.view(&car, 0.0).unwrap();
        assert!(
            close(v.eye, (6.0, 20.0, 3.0)),
            "in front (west): {:?}",
            v.eye
        );
        assert!(close(v.target, (10.0, 20.0, 2.5)));
        assert!((v.reach() - (16.0f32 + 0.25).sqrt()).abs() < 1e-4);
        // 9 s at 10 degrees a second: a quarter turn, counter-clockwise.
        let q = cam.view(&car, 9.0).unwrap();
        assert!(close(q.eye, (10.0, 16.0, 3.0)), "south of it: {:?}", q.eye);
        // 36 s: round once.
        assert!(close(cam.view(&car, 36.0).unwrap().eye, v.eye));
        // Every point of the circle keeps its distance.
        for s in 0..36 {
            let e = cam.view(&car, s as f32).unwrap().eye;
            assert!(((e.0 - 10.0).hypot(e.1 - 20.0) - 4.0).abs() < 1e-3);
        }
    }

    #[test]
    fn an_orbit_of_a_point_ignores_the_subject() {
        let cam = Camera::Orbit {
            centre: Some((0.0, 0.0, 0.0)),
            radius: 100.0,
            height: 50.0,
            speed: -5.0,
            start: 90.0,
            look: Target::Point((0.0, 0.0, 0.0)),
        };
        let a = cam.view(&at(500.0, 500.0, 0.0, 33.0), 0.0).unwrap();
        let b = cam.view(&at(-9.0, 7.0, 3.0, -120.0), 0.0).unwrap();
        assert_eq!(a, b);
        assert!(
            close(a.eye, (-100.0, 0.0, 50.0)),
            "start 90 is west: {:?}",
            a.eye
        );
        // Clockwise at -5 degrees a second: from west towards north.
        let later = cam.view(&at(0.0, 0.0, 0.0, 0.0), 9.0).unwrap();
        assert!(later.eye.1 > 0.0 && later.eye.0 < 0.0, "{:?}", later.eye);
        let (_, pitch) = a.aim();
        assert!((pitch - (-50f32).atan2(100.0).to_degrees()).abs() < 1e-3);
    }

    #[test]
    fn a_free_camera_stays_and_can_follow_the_subject_with_its_eyes() {
        let fixed = Camera::Free {
            at: (1.0, 2.0, 3.0),
            look: Target::Point((1.0, 12.0, 3.0)),
        };
        let v = fixed.view(&at(50.0, 50.0, 0.0, 0.0), 7.0).unwrap();
        assert_eq!(v.eye, (1.0, 2.0, 3.0));
        assert_eq!(v.aim(), (0.0, 0.0));
        let watching = Camera::Free {
            at: (0.0, 0.0, 10.0),
            look: Target::Subject((0.0, 0.0, 0.0)),
        };
        let w = watching.view(&at(30.0, 40.0, 10.0, 0.0), 0.0).unwrap();
        assert_eq!(w.target, (30.0, 40.0, 10.0));
        assert!((w.reach() - 50.0).abs() < 1e-4);
        assert_eq!(Camera::Follow.view(&at(0.0, 0.0, 0.0, 0.0), 0.0), None);
        assert!(!Camera::Follow.detached() && fixed.detached());
    }

    #[test]
    fn no_timelapse_keeps_the_start_time() {
        assert_eq!(clock_at((17, 30), None, 0.0), (17, 30, 0));
        assert_eq!(clock_at((17, 30), None, 1e6), (17, 30, 0));
    }

    #[test]
    fn a_sweep_runs_evenly_and_holds_at_its_end() {
        let lapse = Timelapse::Sweep {
            span: 14.0 * 3600.0,
            over: 70.0,
            end: SweepEnd::Hold,
        };
        assert_eq!(clock_at((6, 0), Some(lapse), 0.0), (6, 0, 0));
        // 14 game hours over 70 s: 12 game minutes a second.
        assert_eq!(clock_at((6, 0), Some(lapse), 5.0), (7, 0, 0));
        assert_eq!(clock_at((6, 0), Some(lapse), 35.0), (13, 0, 0));
        assert_eq!(clock_at((6, 0), Some(lapse), 70.0), (20, 0, 0));
        assert_eq!(clock_at((6, 0), Some(lapse), 500.0), (20, 0, 0));
        // At 60 fps a frame is 12 game seconds: frame n is the same time on every run.
        assert_eq!(clock_at((6, 0), Some(lapse), 1.0 / 60.0), (6, 0, 12));
        assert_eq!(
            clock_at((6, 0), Some(lapse), 601.0 / 60.0),
            clock_at((6, 0), Some(lapse), 601.0 / 60.0)
        );
        // Never backwards while it runs.
        let mut last = (6, 0, 0);
        for frame in 0..=4200 {
            let now = clock_at((6, 0), Some(lapse), frame as f32 / 60.0);
            assert!(now >= last, "frame {frame}: {now:?} after {last:?}");
            last = now;
        }
    }

    #[test]
    fn a_sweep_crosses_midnight_and_may_loop_or_bounce() {
        let night = Timelapse::Sweep {
            span: 8.0 * 3600.0,
            over: 8.0,
            end: SweepEnd::Loop,
        };
        assert_eq!(clock_at((22, 0), Some(night), 1.0), (23, 0, 0));
        assert_eq!(clock_at((22, 0), Some(night), 3.0), (1, 0, 0));
        assert_eq!(clock_at((22, 0), Some(night), 9.0), (23, 0, 0), "looped");
        let bounce = Timelapse::Sweep {
            span: 4.0 * 3600.0,
            over: 4.0,
            end: SweepEnd::Bounce,
        };
        assert_eq!(clock_at((16, 0), Some(bounce), 3.0), (19, 0, 0));
        assert_eq!(
            clock_at((16, 0), Some(bounce), 5.0),
            (19, 0, 0),
            "on the way back"
        );
        assert_eq!(clock_at((16, 0), Some(bounce), 8.0), (16, 0, 0));
        let day = Timelapse::Sweep {
            span: 86_400.0,
            over: 24.0,
            end: SweepEnd::Hold,
        };
        assert_eq!(clock_at((6, 0), Some(day), 12.0), (18, 0, 0));
        assert_eq!(clock_at((6, 0), Some(day), 23.9999), (5, 59, 59));
    }

    #[test]
    fn a_rate_runs_round_the_clock() {
        let r = Some(Timelapse::Rate(0.5));
        assert_eq!(clock_at((12, 0), r, 2.0), (13, 0, 0));
        assert_eq!(clock_at((12, 0), r, 30.0), (3, 0, 0));
        assert_eq!(clock_at((12, 0), r, 48.0), (12, 0, 0));
    }

    #[test]
    fn timelapses_describe_themselves() {
        let s = describe_timelapse(
            (6, 0),
            Timelapse::Sweep {
                span: 14.0 * 3600.0,
                over: 70.0,
                end: SweepEnd::Hold,
            },
        );
        assert_eq!(s, "the clock sweeps 06:00 -> 20:00 over 70 s (then held)");
        let full = describe_timelapse(
            (6, 0),
            Timelapse::Sweep {
                span: 86_400.0,
                over: 120.0,
                end: SweepEnd::Loop,
            },
        );
        assert!(full.contains("a full day"), "{full}");
        assert!(describe_timelapse((9, 5), Timelapse::Rate(0.25)).contains("09:05 at 0.25"));
    }
}
