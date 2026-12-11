//! The `drive` route: a car-height path camera along real roads.
//!
//! The roads come from the title itself. Before the flight, a walker steps
//! along the title's vehicle path nodes (GET_CLOSEST_VEHICLE_NODE_WITH_HEADING)
//! from the first of the route's anchors, about [`STEP_M`] at a time: each
//! step looks ahead along the road it is on, turned a little towards the
//! next anchor, and takes the main-road node closest to that point, so the
//! path follows the roads and takes turns at junctions towards the anchors.
//! The streaming focus goes along with the walker's head, so the nodes
//! ahead are loaded. The path (road surface heights) is kept in
//! `benchmarks/drive-path-v1.txt` beside the log and read back on later
//! runs, so every run after the first flies exactly the same path, and the
//! log line gives its hash. The camera flies [`EYE_M`] over the road at
//! [`SPEED`], looking along the road.
//!
//! The anchors are the downtown square's own area (the `downtown` route's
//! corner and size); they only steer: wherever the walker goes it is on a
//! road the title has.

use super::cinema::{Camera, Cinema, Subject, forward};
use super::scene::{self, Heights, Look, Scene, Waypoint, heading};

/// The route's name.
pub(super) const NAME: &str = "drive";
/// Metres from one node to the next the walker asks for.
pub(super) const STEP_M: f32 = 30.0;
/// The camera's height over the road (a car driver's eye).
pub(super) const EYE_M: f32 = 1.3;
/// The camera's speed (m/s): 100 km/h, city arterials and highway.
pub(super) const SPEED: f32 = 28.0;
/// The anchors that steer the walk, in order and round again: around the
/// inside of the `downtown` route's square (corner -2600, -1000, side 2400).
pub(super) const ANCHORS: [(f32, f32); 5] =
    [(-2200.0, -700.0), (-700.0, -600.0), (-500.0, 1000.0), (-2000.0, 1100.0), (-1400.0, 200.0)];
/// An anchor counts as reached within this distance; the next steers.
const REACHED_M: f32 = 200.0;
/// The most a step turns its look-ahead towards the anchor (degrees).
const STEER_DEG: f32 = 20.0;
/// A node more than this off the look-ahead's direction is behind or
/// across: not taken.
const OFF_DEG: f32 = 70.0;
/// The cache file's name and first line.
pub(super) const CACHE: &str = "drive-path-v1.txt";
const CACHE_HEAD: &str = "# larp drive path v1: x, y, road z (metres)";

/// The seconds of path a route needs: a benchmark's warm-up and
/// measurement and some to spare, else a lap of about four minutes.
pub(super) fn needed_m(seconds: f32) -> f32 {
    (seconds.max(240.0) + 30.0) * SPEED
}

/// The scene before its path is known: the anchors' first place, noon,
/// clear weather, a path camera. [`with_path`] gives it its path.
pub(super) fn scene() -> Scene {
    let start = ANCHORS[0];
    Scene {
        name: NAME.into(),
        about: format!(
            "a drive along the title's own main roads through downtown, {EYE_M} m over the road at {SPEED:.0} m/s, traffic and pedestrians on"
        ),
        clock: (12, 0),
        weather: "sunny".into(),
        spawn: start,
        path: vec![Waypoint { x: start.0, y: start.1, z: 0.0, speed: SPEED, hold: 0.0 }],
        heights: Heights::Absolute,
        look: Look::Travel,
        yaw: 0.0,
        pitch: Some(-2f32.to_radians()),
        sweep: (0.0, 0.0),
        hold: None,
        cinema: Box::new(Cinema {
            camera: Camera::Path { smooth: 1.5 },
            subject: Subject::Player,
            ..Cinema::default()
        }),
    }
}

/// `scene` given the road `points` (x, y, road z): the camera [`EYE_M`]
/// over them, there and back so a lapping route never cuts across.
pub(super) fn with_path(mut scene: Scene, points: &[(f32, f32, f32)]) -> Scene {
    let way: Vec<Waypoint> =
        points.iter().map(|&(x, y, z)| Waypoint { x, y, z: z + EYE_M, speed: SPEED, hold: 0.0 }).collect();
    scene.path = scene::there_and_back(&way);
    scene.about = format!(
        "{}; {} road points, {:.1} km, path {:016x}",
        scene.about,
        points.len(),
        length_m(points) / 1000.0,
        path_hash(points)
    );
    scene
}

pub(super) fn length_m(points: &[(f32, f32, f32)]) -> f32 {
    points.windows(2).map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1)).sum()
}

/// FNV-1a over the points' bits: the same path, the same hash.
pub(super) fn path_hash(points: &[(f32, f32, f32)]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &(x, y, z) in points {
        for v in [x, y, z] {
            for b in v.to_bits().to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    h
}

/// The cache file's text.
pub(super) fn cache_text(points: &[(f32, f32, f32)]) -> String {
    let mut o = format!("{CACHE_HEAD}\n");
    for &(x, y, z) in points {
        o += &format!("{x:?}, {y:?}, {z:?}\n");
    }
    o
}

/// The cache file read back: none unless every line parses and the path
/// is at least `least_m` long.
pub(super) fn parse_cache(text: &str, least_m: f32) -> Option<Vec<(f32, f32, f32)>> {
    let mut lines = text.lines();
    if lines.next()?.trim() != CACHE_HEAD {
        return None;
    }
    let mut points = Vec::new();
    for line in lines.filter(|l| !l.trim().is_empty()) {
        let v: Vec<f32> = line.split(',').map(|p| p.trim().parse::<f32>()).collect::<Result<_, _>>().ok()?;
        let [x, y, z] = v[..] else { return None };
        if ![x, y, z].iter().all(|c| c.is_finite()) {
            return None;
        }
        points.push((x, y, z));
    }
    (points.len() >= 2 && length_m(&points) >= least_m).then_some(points)
}

/// A heading's difference, in (-180, 180].
fn wrap(d: f32) -> f32 {
    let d = d.rem_euclid(360.0);
    if d > 180.0 { d - 360.0 } else { d }
}

/// The walker along the roads.
#[derive(Debug, Clone)]
pub(super) struct Walk {
    pub(super) points: Vec<(f32, f32, f32)>,
    /// The heading of travel (degrees, the title's).
    pub(super) heading: f32,
    anchor: usize,
    pub(super) length: f32,
    /// Asks in a row that found no node to take.
    pub(super) misses: u32,
    /// The first node is still to be found (at the first anchor).
    started: bool,
}

/// What the walker asks the title for next: the node closest to a point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Ask {
    pub(super) at: (f32, f32, f32),
    /// The direction the next node is wanted in (degrees).
    pub(super) towards: f32,
}

impl Walk {
    pub(super) fn new() -> Walk {
        let a = ANCHORS[0];
        let b = ANCHORS[1];
        Walk { points: Vec::new(), heading: heading(a, b), anchor: 1, length: 0.0, misses: 0, started: false }
    }

    /// The head of the walk (the first anchor before the first node).
    pub(super) fn head(&self) -> (f32, f32, f32) {
        self.points.last().copied().unwrap_or((ANCHORS[0].0, ANCHORS[0].1, 0.0))
    }

    /// The next point to ask about: ahead along the travel, turned towards
    /// the anchor; further and turned more after misses.
    pub(super) fn ask(&self) -> Ask {
        let head = self.head();
        if !self.started {
            return Ask { at: head, towards: self.heading };
        }
        let anchor = ANCHORS[self.anchor];
        let bearing = heading((head.0, head.1), anchor);
        let steer = if self.misses >= 2 { 90.0 } else { STEER_DEG };
        let towards = self.heading + wrap(bearing - self.heading).clamp(-steer, steer);
        let reach = STEP_M * (1.0 + 0.6 * self.misses.min(3) as f32);
        let (fx, fy) = forward(towards);
        Ask { at: (head.0 + fx * reach, head.1 + fy * reach, head.2), towards }
    }

    /// The title's answer to [`Walk::ask`]: the node found (its place and
    /// its road's heading) or none. Whether it was taken.
    pub(super) fn answer(&mut self, ask: Ask, node: Option<((f32, f32, f32), f32)>) -> bool {
        let Some((at, road)) = node.filter(|(p, h)| p.0.is_finite() && p.1.is_finite() && p.2.is_finite() && h.is_finite())
        else {
            self.misses += 1;
            return false;
        };
        if !self.started {
            if (at.0 - ask.at.0).hypot(at.1 - ask.at.1) > 400.0 {
                self.misses += 1;
                return false;
            }
            self.started = true;
            self.points.push(at);
            self.heading = if wrap(road - self.heading).abs() <= 90.0 { road } else { road + 180.0 };
            self.misses = 0;
            return true;
        }
        let head = self.head();
        let d = (at.0 - head.0).hypot(at.1 - head.1);
        let went = heading((head.0, head.1), (at.0, at.1));
        if !(0.4 * STEP_M..=3.5 * STEP_M).contains(&d) || wrap(went - ask.towards).abs() > OFF_DEG || (at.2 - head.2).abs() > 0.5 * d {
            self.misses += 1;
            return false;
        }
        self.points.push(at);
        self.length += d;
        // Along the road, the way it was travelled.
        self.heading = if wrap(road - went).abs() <= 90.0 { road } else { road + 180.0 };
        self.misses = 0;
        let anchor = ANCHORS[self.anchor];
        if (at.0 - anchor.0).hypot(at.1 - anchor.1) < REACHED_M {
            self.anchor = (self.anchor + 1) % ANCHORS.len();
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid of roads every 100 m, east-west and north-south: the node
    /// closest to a point is on the nearer line, its heading that line's.
    fn grid(p: (f32, f32, f32)) -> ((f32, f32, f32), f32) {
        let gx = (p.0 / 100.0).round() * 100.0;
        let gy = (p.1 / 100.0).round() * 100.0;
        if (p.0 - gx).abs() < (p.1 - gy).abs() { ((gx, p.1, 5.0), 0.0) } else { ((p.0, gy, 5.0), 90.0) }
    }

    #[test]
    fn the_walk_stays_on_the_roads_and_heads_for_the_anchors() {
        let mut w = Walk::new();
        for _ in 0..400 {
            let a = w.ask();
            w.answer(a, Some(grid(a.at)));
            assert!(w.misses < 20, "stuck at {:?}", w.head());
        }
        assert!(w.length > 8000.0, "{}", w.length);
        for &(x, y, z) in &w.points {
            assert!((x / 100.0).round() * 100.0 == x || (y / 100.0).round() * 100.0 == y, "off road at {x}, {y}");
            assert_eq!(z, 5.0);
        }
        // It got near the second anchor.
        let a = ANCHORS[1];
        assert!(w.points.iter().any(|p| (p.0 - a.0).hypot(p.1 - a.1) < REACHED_M + 1.0));
    }

    #[test]
    fn nodes_behind_or_far_off_are_not_taken() {
        let mut w = Walk::new();
        let a = w.ask();
        assert!(w.answer(a, Some(((a.at.0, a.at.1, 3.0), w.heading))));
        let h = w.head();
        let a = w.ask();
        let (bx, by) = forward(a.towards + 180.0);
        assert!(!w.answer(a, Some(((h.0 + bx * 30.0, h.1 + by * 30.0, 3.0), 0.0))));
        assert_eq!(w.misses, 1);
        assert!(!w.answer(w.ask(), None));
        assert!(!w.answer(w.ask(), Some(((f32::NAN, 0.0, 0.0), 0.0))));
        assert_eq!(w.points.len(), 1);
    }

    #[test]
    fn the_cache_round_trips_and_checks_its_length() {
        let pts = vec![(-2200.5, -700.25, 3.5), (-2170.0, -700.0, 3.75), (-2100.0, -690.0, 4.0)];
        let text = cache_text(&pts);
        assert_eq!(parse_cache(&text, 50.0), Some(pts.clone()));
        assert_eq!(parse_cache(&text, 500.0), None);
        assert_eq!(parse_cache("x\n1, 2, 3\n", 0.0), None);
        assert_eq!(parse_cache(&format!("{CACHE_HEAD}\n1, 2\n3, 4, 5\n"), 0.0), None);
        assert_eq!(path_hash(&pts), path_hash(&parse_cache(&text, 0.0).unwrap()));
    }

    #[test]
    fn the_scene_flies_at_car_height_there_and_back() {
        let pts = vec![(0.0, 0.0, 10.0), (0.0, 30.0, 10.5), (0.0, 60.0, 11.0)];
        let s = with_path(scene(), &pts);
        assert_eq!(s.path.len(), 4);
        assert_eq!(s.path[0].z, 10.0 + EYE_M);
        assert!(s.path.iter().all(|w| w.speed == SPEED));
        assert!(matches!(s.cinema.camera, Camera::Path { .. }));
        assert!(s.about.contains("3 road points"));
        assert!(needed_m(165.0) >= 165.0 * SPEED);
    }
}
