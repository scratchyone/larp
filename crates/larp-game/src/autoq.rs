//! Auto quality: holds a frame rate by the render size and the title's
//! own quality settings, from the card's measured time each frame.
//!
//! This module is the controller alone, with no platform in it: frames go
//! in ([`Controller::frame`]), and out come the render scale wanted and the
//! settings to move ([`Step`]). `larp_gpu::autoq` measures the frames, and
//! `larp_hle::settings` puts the moves into the title's settings block by
//! the title's own settings manager, as the menu does.
//!
//! How it decides:
//! - The goal is the card's time a frame: a share ([`GOAL_SHARE`]) of the
//!   frame time of the target rate. The target is the rate the title renders
//!   at (frame generation multiplies it; it never counts here).
//! - The render size moves first, smoothly and every frame where it can
//!   ([`Controller::scale`]): a PI loop on the log of the card's time, with
//!   a dead band, a limit on each frame's change, and slower up than down.
//! - The settings move only when the render size is pinned at an end of its
//!   range for a while, one step at a time, with a dwell after each move, a
//!   longer one before a move undoes the last, and a backoff that grows for
//!   a setting that keeps flipping. Down, the step that frees the most card
//!   time for the least visible change goes first; up, the step that buys
//!   the most visible change for its time, if it fits with room to spare.
//! - A frame the card was not the bottleneck of (it sat idle while the frame
//!   took longer than the budget) is CPU-bound: nothing goes down for it.
//! - A setting the title takes only by its frame reset (its render targets
//!   made again, a hitch) moves only at a masked moment: a loading screen,
//!   a pause, a menu ([`Moment`]).

use crate::settings::Kind;

/// The card's time a frame aimed for, as a share of the target's frame time:
/// room for the frame-to-frame spread.
pub const GOAL_SHARE: f64 = 0.90;

/// How a change of a setting shows while the title runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// Taken at the title's next settings apply, nothing made again, and
    /// gradual or unseen in the picture: moves after the common dwell.
    Live,
    /// Taken at once but seen (a shadow or detail distance that pops): moves
    /// after a longer dwell, one step at a time.
    Pop,
    /// Taken only by the title's frame reset, which makes its render targets
    /// again (a hitch): moves only at a masked moment ([`Moment`]).
    Masked,
}

/// Where a knob's value goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    /// A field of the title's settings block.
    Field { at: usize, kind: Kind },
    /// The render size as a part of the output's (`upscaler_mode`), taken
    /// at the title's frame reset: a knob only where the size cannot change
    /// frame by frame ([`Ask::dynamic_scale`]).
    UpscalerScale,
}

/// One of the title's settings the controller may move.
#[derive(Debug, Clone, Copy)]
pub struct Knob {
    /// The settings file's key (`crate::settings::SETTINGS`).
    pub key: &'static str,
    pub place: Place,
    /// The values offered, from the cheapest to the best.
    pub levels: &'static [f64],
    /// The index of the console's value in `levels`: the floor unless
    /// [`Ask::below_console`].
    pub console: usize,
    /// The card's time each step up costs, `levels[i]` to `levels[i + 1]`,
    /// in ms at 4K output: a first guess that measured moves replace
    /// ([`Controller::cost`]).
    pub step_ms: &'static [f32],
    /// How much each step up shows, 0 to 1 (a judgement, not a measure).
    pub visual: &'static [f32],
    pub change: Change,
}

impl Knob {
    fn steps(&self) -> usize {
        self.levels.len().saturating_sub(1)
    }
}

const SWITCH: &[f64] = &[0.0, 1.0];

/// The settings the controller moves. Each knob's levels run from below the
/// console's value (offered only with [`Ask::below_console`]) to the best the
/// title takes; `console` is the index of the console's own (the title's
/// boot value under larp, HOME-2978 `block_rows.csv`). Values and readers per
/// reports HOME-2978 and HOME-3013. Costs are first guesses except
/// rt_local_shadows (+1.4 ms, measured on windy) and the LOD scale (+11.7 ms
/// from 1 to 2, measured; each step here is a share of it); the probe
/// (`LARP_AUTO_QUALITY_PROBE`) measures them all. A step below the console
/// is weighted as more visible than one above it: it takes away what the
/// game was made with.
pub const KNOBS: &[Knob] = &[
    Knob {
        key: "rt_local_shadows",
        place: Place::Field { at: 0x58c, kind: Kind::I32 },
        levels: SWITCH,
        console: 0,
        step_ms: &[1.4],
        visual: &[0.45],
        change: Change::Pop,
    },
    Knob {
        // Masked, not live: switched on in play (features smoke 56ba06b2,
        // 2026-12-11) it preceded a crash in the title by 22 s; until the
        // probe shows a live switch is safe it moves only at loading
        // screens and in menus.
        key: "rt_directional_shadows",
        place: Place::Field { at: 0x588, kind: Kind::I32 },
        levels: SWITCH,
        console: 0,
        step_ms: &[2.5],
        visual: &[0.7],
        change: Change::Masked,
    },
    Knob {
        key: "object_detail_distance",
        place: Place::Field { at: 0x524, kind: Kind::F32 },
        levels: &[0.75, 0.875, 1.0, 1.125, 1.25, 1.375, 1.5],
        console: 2,
        step_ms: &[1.2, 1.2, 1.5, 1.5, 1.5, 1.5],
        visual: &[0.3, 0.25, 0.12, 0.1, 0.08, 0.06],
        change: Change::Pop,
    },
    Knob {
        key: "grass_lod",
        place: Place::Field { at: 0x518, kind: Kind::F32 },
        levels: &[0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
        console: 2,
        step_ms: &[0.4, 0.4, 0.4, 0.4, 0.8],
        visual: &[0.25, 0.2, 0.1, 0.08, 0.08],
        change: Change::Pop,
    },
    Knob {
        key: "bvh_quality",
        place: Place::Field { at: 0x4f8, kind: Kind::I32 },
        levels: &[1.0, 2.0, 3.0, 4.0],
        console: 1,
        step_ms: &[0.5, 0.5, 1.5],
        visual: &[0.3, 0.1, 0.2],
        change: Change::Masked,
    },
    Knob {
        // Cascade size by level: low 1536, medium 1280, high 2048, ultra
        // 4096 (HOME-3013), so the levels go medium, low, high, ultra.
        key: "directional_shadow_quality",
        place: Place::Field { at: 0x4a0, kind: Kind::I32 },
        levels: &[1.0, 0.0, 2.0, 3.0],
        console: 2,
        step_ms: &[0.3, 0.6, 2.0],
        visual: &[0.4, 0.5, 0.5],
        change: Change::Masked,
    },
    Knob {
        // Local shadow size by level: 384, 512, 512, 1024 (HOME-3013).
        key: "local_shadow_quality",
        place: Place::Field { at: 0x4b8, kind: Kind::I32 },
        levels: &[0.0, 2.0, 3.0],
        console: 1,
        step_ms: &[0.3, 0.8],
        visual: &[0.4, 0.25],
        change: Change::Masked,
    },
    Knob {
        key: "global_illumination_quality",
        place: Place::Field { at: 0x4a8, kind: Kind::I32 },
        levels: &[0.0, 1.0, 2.0, 3.0],
        console: 1,
        step_ms: &[0.8, 1.0, 2.0],
        visual: &[0.6, 0.3, 0.3],
        change: Change::Masked,
    },
    Knob {
        key: "volumetrics_lighting_quality",
        place: Place::Field { at: 0x5e0, kind: Kind::I32 },
        levels: &[0.0, 1.0, 2.0, 3.0],
        console: 1,
        step_ms: &[0.5, 1.0, 1.0],
        visual: &[0.4, 0.2, 0.2],
        change: Change::Masked,
    },
    Knob {
        // The player's own render scale is the floor unless below the
        // console is allowed (0.5, performance, is what windy plays at).
        key: "upscaler_mode",
        place: Place::UpscalerScale,
        levels: &[0.42, 0.5, 0.58, 2.0 / 3.0, 0.77],
        console: 1,
        step_ms: &[3.0, 4.0, 5.0, 7.0],
        visual: &[0.7, 0.6, 0.5, 0.35],
        change: Change::Masked,
    },
];

/// Whether auto quality moves the setting of this key (the menu greys it
/// while auto quality is on). The render size is `upscaler_mode`.
pub fn driven(key: &str) -> bool {
    KNOBS.iter().any(|k| k.key == key)
}

/// What the player asks of auto quality.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ask {
    /// Frames a second the title should render (before frame generation).
    pub target_fps: f64,
    /// The render size's range, each side as a part of the output's.
    pub scale_min: f64,
    pub scale_max: f64,
    /// Whether the render size can change frame by frame (the title's own
    /// dynamic resolution or ours); without it only the settings move.
    pub dynamic_scale: bool,
    /// Whether the settings may go below the console's values (and the
    /// render scale below the player's) to hold the target.
    pub below_console: bool,
}

/// What a frame's measures say.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Frame {
    /// From the frame's present to the next one's, ms.
    pub interval_ms: f64,
    /// The card's time with something of ours to run in that interval, ms.
    pub busy_ms: f64,
    /// The render scale the frame was made at (each side's part).
    pub scale: f64,
}

/// What the frame's moment allows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Moment {
    /// A loading screen, a pause or a menu over the game: a frame reset is
    /// not seen.
    pub masked: bool,
}

/// A setting moved by one step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    pub knob: usize,
    pub level: usize,
    pub value: f64,
    pub up: bool,
}

/// Why the controller holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hold {
    /// The card's time is near the goal.
    Steady,
    /// The frames are long but the card is not what holds them.
    CpuBound,
    /// The render size is at its least and every setting at its floor or
    /// unmovable now.
    AtFloor,
    /// Everything is at its best with room to spare.
    AtCeiling,
    /// Waiting out a dwell.
    Dwell,
}

/// Exponential average.
#[derive(Debug, Clone, Copy)]
struct Ema {
    value: Option<f64>,
    alpha: f64,
}

impl Ema {
    const fn new(alpha: f64) -> Self {
        Self { value: None, alpha }
    }
    fn add(&mut self, x: f64) -> f64 {
        let v = match self.value {
            None => x,
            Some(v) => v + self.alpha * (x - v),
        };
        self.value = Some(v);
        v
    }
    fn get(&self) -> f64 {
        self.value.unwrap_or(0.0)
    }
}

/// The last frames' card times, for a high percentile.
#[derive(Debug, Clone)]
struct Window {
    ring: [f64; Self::LEN],
    at: usize,
    full: bool,
}

impl Window {
    const LEN: usize = 64;
    fn new() -> Self {
        Self {
            ring: [0.0; Self::LEN],
            at: 0,
            full: false,
        }
    }
    fn add(&mut self, x: f64) {
        self.ring[self.at] = x;
        self.at = (self.at + 1) % Self::LEN;
        self.full |= self.at == 0;
    }
    fn len(&self) -> usize {
        if self.full { Self::LEN } else { self.at }
    }
    /// The value `q` of the way up the sorted window (0 with none).
    fn quantile(&self, q: f64) -> f64 {
        let n = self.len();
        if n == 0 {
            return 0.0;
        }
        let mut v: Vec<f64> = self.ring[..n].to_vec();
        v.sort_by(f64::total_cmp);
        v[((n - 1) as f64 * q).round() as usize]
    }
}

/// A measured step's cost against the guess.
#[derive(Debug, Clone, Copy)]
struct Measuring {
    knob: usize,
    /// The step's lower level.
    step: usize,
    up: bool,
    before_ms: f64,
    /// The render scale at the move: a measure stops if it moves.
    scale: f64,
    frames: u32,
    sum_ms: f64,
}

/// Frames before a measure of a move's cost starts (the move settles) and
/// frames it averages.
const MEASURE_SETTLE: u32 = 8;
const MEASURE_FRAMES: u32 = 45;

/// Timings, in seconds of frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Timing {
    /// After any settings move, before the next.
    pub dwell_s: f64,
    /// Extra for a [`Change::Pop`] move.
    pub pop_dwell_s: f64,
    /// Before a move undoes the one before it, doubled for each flip.
    pub reverse_s: f64,
    /// The render size pinned at its least this long before a setting goes
    /// down (or the card over the goal this long without a dynamic size).
    pub down_after_s: f64,
    /// The render size at its most, with room, this long before a setting
    /// goes up.
    pub up_after_s: f64,
}

impl Default for Timing {
    fn default() -> Self {
        Self {
            dwell_s: 2.0,
            pop_dwell_s: 6.0,
            reverse_s: 15.0,
            down_after_s: 0.75,
            up_after_s: 5.0,
        }
    }
}

/// The controller's state.
#[derive(Debug, Clone)]
pub struct Controller {
    ask: Ask,
    timing: Timing,
    knobs: &'static [Knob],
    /// Each knob's level now, an index into its `levels`.
    level: Vec<usize>,
    /// Each knob's step costs, measured into the guesses.
    cost: Vec<Vec<f64>>,
    /// Each knob's last move: when (frame), which way, and its flips.
    last_move: Vec<Option<(u64, bool)>>,
    flips: Vec<u32>,
    frame: u64,
    seconds: f64,
    since_move_s: f64,
    since_pop_s: f64,
    busy_fast: Ema,
    busy_slow: Ema,
    interval_slow: Ema,
    window: Window,
    cpu_bound: bool,
    /// Render scale (each side), its integral, and how long it has sat at
    /// its least and most with the card over or under the goal.
    scale: f64,
    integral: f64,
    pinned_low_s: f64,
    pinned_high_s: f64,
    measuring: Option<Measuring>,
    hold: Hold,
}

/// The render scale's largest change a frame, each side, down and up.
const SCALE_STEP_DOWN: f64 = 0.012;
const SCALE_STEP_UP: f64 = 0.004;
/// The PI gains on the log of goal over time.
const KP: f64 = 0.35;
const KI: f64 = 0.04;
/// No change while the card's time is this near the goal (log).
const DEAD_BAND: f64 = 0.03;

impl Controller {
    /// A controller at the levels `level` (the player's, clamped to each
    /// knob's range) and the render scale `scale`.
    pub fn new(
        ask: Ask,
        knobs: &'static [Knob],
        level: &[Option<f64>],
        scale: f64,
        timing: Timing,
    ) -> Self {
        let level = knobs
            .iter()
            .enumerate()
            .map(|(i, k)| {
                level
                    .get(i)
                    .copied()
                    .flatten()
                    .map_or(k.console, |v| nearest(k.levels, v))
            })
            .collect();
        Self {
            ask,
            timing,
            knobs,
            level,
            cost: knobs
                .iter()
                .map(|k| k.step_ms.iter().map(|&c| f64::from(c)).collect())
                .collect(),
            last_move: vec![None; knobs.len()],
            flips: vec![0; knobs.len()],
            frame: 0,
            seconds: 0.0,
            since_move_s: f64::INFINITY,
            since_pop_s: f64::INFINITY,
            busy_fast: Ema::new(0.25),
            busy_slow: Ema::new(0.04),
            interval_slow: Ema::new(0.04),
            window: Window::new(),
            cpu_bound: false,
            scale: scale.clamp(ask.scale_min, ask.scale_max),
            integral: 0.0,
            pinned_low_s: 0.0,
            pinned_high_s: 0.0,
            measuring: None,
            hold: Hold::Steady,
        }
    }

    /// The player changed the target or the range.
    pub fn ask(&mut self, ask: Ask) {
        self.ask = ask;
        self.scale = self.scale.clamp(ask.scale_min, ask.scale_max);
        self.integral = 0.0;
    }

    pub fn budget_ms(&self) -> f64 {
        1000.0 / self.ask.target_fps.max(1.0)
    }

    pub fn goal_ms(&self) -> f64 {
        self.budget_ms() * GOAL_SHARE
    }

    /// The render scale wanted now (each side's part of the output's).
    pub fn scale(&self) -> f64 {
        self.scale
    }

    pub fn level(&self, knob: usize) -> usize {
        self.level[knob]
    }

    pub fn hold(&self) -> Hold {
        self.hold
    }

    pub fn cpu_bound(&self) -> bool {
        self.cpu_bound
    }

    /// The card's time a frame, smoothed (fast, slow).
    pub fn busy_ms(&self) -> (f64, f64) {
        (self.busy_fast.get(), self.busy_slow.get())
    }

    /// The step cost the controller now believes, ms (`step` is the lower
    /// level).
    pub fn cost(&self, knob: usize, step: usize) -> f64 {
        self.cost[knob][step]
    }

    /// One frame: its measures in, the settings move (at most one) out. The
    /// render scale for the next frame is [`Self::scale`] after it.
    pub fn frame(&mut self, f: Frame, moment: Moment) -> Option<Step> {
        if !(f.interval_ms.is_finite() && f.busy_ms.is_finite()) || f.interval_ms <= 0.0 {
            return None;
        }
        // A frame of more than a quarter second is a load or a stall: it
        // says nothing of the scene's cost.
        if f.interval_ms > 250.0 {
            return None;
        }
        let busy = f.busy_ms.clamp(0.0, f.interval_ms);
        self.frame += 1;
        let dt = f.interval_ms / 1000.0;
        self.seconds += dt;
        self.since_move_s += dt;
        self.since_pop_s += dt;
        let fast = self.busy_fast.add(busy);
        let slow = self.busy_slow.add(busy);
        let interval = self.interval_slow.add(f.interval_ms);
        self.window.add(busy);
        self.measure(busy, f.scale);

        let budget = self.budget_ms();
        let goal = self.goal_ms();
        // CPU-bound: the frames run long while the card sits idle. Set
        // above 1.04 of the budget with the card under 80% of the frame,
        // cleared once the card has 88% or the frames are back in budget.
        if self.cpu_bound {
            if slow > interval * 0.88 || interval < budget * 1.01 {
                self.cpu_bound = false;
            }
        } else if interval > budget * 1.04 && slow < interval * 0.80 {
            self.cpu_bound = true;
        }

        if self.ask.dynamic_scale {
            self.steer_scale(fast, goal, f.scale);
        }
        let at_low = !self.ask.dynamic_scale || self.scale <= self.ask.scale_min + 1e-6;
        let at_high = !self.ask.dynamic_scale || self.scale >= self.ask.scale_max - 1e-6;
        self.pinned_low_s = if at_low && slow > goal && !self.cpu_bound {
            self.pinned_low_s + dt
        } else {
            0.0
        };
        let p90 = self.window.quantile(0.9);
        self.pinned_high_s = if at_high && p90 < goal {
            self.pinned_high_s + dt
        } else {
            0.0
        };

        if self.cpu_bound {
            self.hold = Hold::CpuBound;
            return None;
        }
        // Far over budget for a while (a heavy area all at once): a live
        // step down without waiting out the dwell.
        let urgent = fast > budget * 1.2 && slow > goal && at_low;
        if self.pinned_low_s >= self.timing.down_after_s || urgent {
            return self.step_down(moment, urgent);
        }
        if self.pinned_high_s >= self.timing.up_after_s {
            return self.step_up(moment, slow, p90, goal);
        }
        self.hold = Hold::Steady;
        None
    }

    /// The PI loop on the render scale: in the log of goal over time, the
    /// area answers about in proportion; a side is the area's root.
    fn steer_scale(&mut self, fast: f64, goal: f64, made_at: f64) {
        if fast <= 0.0 {
            return;
        }
        let e = (goal / fast).ln();
        if e.abs() < DEAD_BAND {
            return;
        }
        // No raising while CPU-bound: the card has room only because the
        // frames are long.
        if self.cpu_bound && e > 0.0 {
            return;
        }
        let low = self.scale <= self.ask.scale_min + 1e-6;
        let high = self.scale >= self.ask.scale_max - 1e-6;
        // Anti-windup: no integration against a limit.
        if !(low && e < 0.0 || high && e > 0.0) {
            self.integral = (self.integral + e).clamp(-3.0, 3.0);
        }
        let area_log = KP * e + KI * self.integral;
        let base = if made_at > 0.0 { made_at } else { self.scale };
        let want = base * (area_log / 2.0).exp();
        let step = if want < self.scale {
            SCALE_STEP_DOWN
        } else {
            SCALE_STEP_UP
        };
        let next = want.clamp(self.scale - step, self.scale + step);
        self.scale = next.clamp(self.ask.scale_min, self.ask.scale_max);
        if (low && e < 0.0) || (high && e > 0.0) {
            self.integral *= 0.9;
        }
    }

    /// Whether knob `k` may move now, that way.
    fn movable(&self, k: usize, up: bool, moment: Moment, urgent: bool) -> bool {
        let knob = &self.knobs[k];
        let level = self.level[k];
        let floor = if self.ask.below_console { 0 } else { knob.console };
        if up && level >= knob.steps() || !up && level <= floor {
            return false;
        }
        if knob.place == Place::UpscalerScale && self.ask.dynamic_scale {
            return false;
        }
        match knob.change {
            Change::Masked if !moment.masked => return false,
            Change::Pop if !urgent && self.since_pop_s < self.timing.pop_dwell_s => return false,
            _ => {}
        }
        if let Some((at, was_up)) = self.last_move[k]
            && was_up != up
        {
            let wait = self.timing.reverse_s * f64::from(1u32 << self.flips[k].min(4));
            let since = (self.frame - at) as f64 * self.budget_ms() / 1000.0;
            if since < wait {
                return false;
            }
        }
        true
    }

    fn step_down(&mut self, moment: Moment, urgent: bool) -> Option<Step> {
        if self.since_move_s < self.timing.dwell_s && !urgent {
            self.hold = Hold::Dwell;
            return None;
        }
        // The most card time freed for the least seen, among those that may
        // move now.
        let best = (0..self.knobs.len())
            .filter(|&k| self.movable(k, false, moment, urgent))
            .map(|k| {
                let step = self.level[k] - 1;
                let ms = self.cost[k][step].max(0.05);
                (k, ms / f64::from(self.knobs[k].visual[step]).max(0.01))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1));
        match best {
            Some((k, _)) => Some(self.moved(k, false)),
            None => {
                self.hold = Hold::AtFloor;
                None
            }
        }
    }

    fn step_up(&mut self, moment: Moment, slow: f64, p90: f64, goal: f64) -> Option<Step> {
        if self.since_move_s < self.timing.dwell_s {
            self.hold = Hold::Dwell;
            return None;
        }
        // A step fits if both the average and the 90th percentile, plus a
        // third more than its believed cost, stay under the goal.
        let best = (0..self.knobs.len())
            .filter(|&k| self.movable(k, true, moment, false))
            .filter(|&k| {
                let ms = self.cost[k][self.level[k]] * 1.33;
                slow + ms < goal && p90 + ms < goal
            })
            .map(|k| {
                let step = self.level[k];
                (
                    k,
                    f64::from(self.knobs[k].visual[step]) / self.cost[k][step].max(0.05),
                )
            })
            .max_by(|a, b| a.1.total_cmp(&b.1));
        match best {
            Some((k, _)) => Some(self.moved(k, true)),
            None => {
                self.hold = Hold::AtCeiling;
                None
            }
        }
    }

    fn moved(&mut self, k: usize, up: bool) -> Step {
        if let Some((_, was_up)) = self.last_move[k] {
            if was_up != up {
                self.flips[k] += 1;
            } else {
                self.flips[k] = self.flips[k].saturating_sub(1);
            }
        }
        let step = if up { self.level[k] } else { self.level[k] - 1 };
        self.level[k] = if up {
            self.level[k] + 1
        } else {
            self.level[k] - 1
        };
        self.last_move[k] = Some((self.frame, up));
        self.since_move_s = 0.0;
        if self.knobs[k].change == Change::Pop {
            self.since_pop_s = 0.0;
        }
        self.pinned_low_s = 0.0;
        self.pinned_high_s = 0.0;
        self.measuring = Some(Measuring {
            knob: k,
            step,
            up,
            before_ms: self.busy_slow.get(),
            scale: self.scale,
            frames: 0,
            sum_ms: 0.0,
        });
        self.hold = Hold::Dwell;
        Step {
            knob: k,
            level: self.level[k],
            value: self.knobs[k].levels[self.level[k]],
            up,
        }
    }

    /// After a move, the card's time over the frames that follow it, against
    /// the time before: the step's cost, blended into the belief. Only while
    /// the render scale stood still (else the scale moved the time too).
    fn measure(&mut self, busy: f64, scale: f64) {
        let Some(m) = self.measuring.as_mut() else {
            return;
        };
        if (scale - m.scale).abs() > 0.004 {
            self.measuring = None;
            return;
        }
        m.frames += 1;
        if m.frames <= MEASURE_SETTLE {
            return;
        }
        m.sum_ms += busy;
        if m.frames < MEASURE_SETTLE + MEASURE_FRAMES {
            return;
        }
        let after = m.sum_ms / f64::from(MEASURE_FRAMES);
        let delta = if m.up {
            after - m.before_ms
        } else {
            m.before_ms - after
        };
        let guess = &mut self.cost[m.knob][m.step];
        // A scene moves the time as much as a step: blend a third in, and
        // keep within a quarter and four times the first guess.
        let first = f64::from(self.knobs[m.knob].step_ms[m.step]);
        *guess = (*guess * 2.0 / 3.0 + delta / 3.0).clamp(first * 0.25, first * 4.0);
        self.measuring = None;
    }
}

/// The index of the level nearest `v`.
fn nearest(levels: &[f64], v: f64) -> usize {
    levels
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - v).abs().total_cmp(&(b.1 - v).abs()))
        .map_or(0, |(i, _)| i)
}

/// The render size for a scale: each side to the nearest multiple of `grid`,
/// not past the output, and kept where it was while the scale has not moved
/// past `hold` of a grid step from it (no flicker between two sizes).
pub fn snapped(output: u32, scale: f64, grid: u32, was: Option<u32>) -> u32 {
    let exact = f64::from(output) * scale / f64::from(grid);
    if let Some(was) = was {
        let was_lines = f64::from(was) / f64::from(grid);
        if (exact - was_lines).abs() < 0.75 {
            return was;
        }
    }
    ((exact.round() as u32).clamp(1, output / grid)) * grid
}

#[cfg(test)]
mod tests {
    use super::*;

    const ASK: Ask = Ask {
        target_fps: 30.0,
        scale_min: 0.45,
        scale_max: 0.75,
        dynamic_scale: true,
        below_console: false,
    };

    fn console() -> Vec<Option<f64>> {
        vec![None; KNOBS.len()]
    }

    /// A scene whose card time is `fixed` plus `per_area` times the area
    /// scale (side squared), plus the knobs' costs above their floors.
    fn run(
        c: &mut Controller,
        frames: usize,
        fixed: f64,
        per_area: f64,
        masked: bool,
    ) -> Vec<Step> {
        let mut steps = Vec::new();
        for _ in 0..frames {
            let knobs: f64 = (0..KNOBS.len())
                .map(|k| {
                    let to = |level: usize| {
                        (0..level)
                            .map(|s| f64::from(KNOBS[k].step_ms[s]))
                            .sum::<f64>()
                    };
                    to(c.level(k)) - to(KNOBS[k].console)
                })
                .sum();
            let scale = c.scale();
            let busy = fixed + per_area * scale * scale + knobs;
            let interval = busy.max(c.budget_ms());
            if let Some(s) = c.frame(
                Frame {
                    interval_ms: interval,
                    busy_ms: busy,
                    scale,
                },
                Moment { masked },
            ) {
                steps.push(s);
            }
        }
        steps
    }

    #[test]
    fn the_render_scale_settles_on_the_goal() {
        let mut c = Controller::new(ASK, KNOBS, &console(), 0.5, Timing::default());
        // 12 ms fixed + 40 ms at full area: the goal (30 ms) is at a side
        // of sqrt(18/40) = 0.67.
        run(&mut c, 600, 12.0, 40.0, false);
        let s = c.scale();
        assert!((s - 0.67).abs() < 0.02, "{s}");
        let busy = 12.0 + 40.0 * s * s;
        assert!((busy / c.goal_ms() - 1.0).abs() < 0.05, "{busy}");
    }

    #[test]
    fn the_scale_never_jumps_more_than_its_step_a_frame() {
        let mut c = Controller::new(ASK, KNOBS, &console(), 0.75, Timing::default());
        let mut was = c.scale();
        for i in 0..300 {
            let busy: f64 = if i < 150 { 20.0 } else { 45.0 };
            c.frame(
                Frame {
                    interval_ms: busy.max(33.3),
                    busy_ms: busy,
                    scale: c.scale(),
                },
                Moment::default(),
            );
            let d = c.scale() - was;
            assert!(
                d <= SCALE_STEP_UP + 1e-9 && d >= -SCALE_STEP_DOWN - 1e-9,
                "frame {i}: {d}"
            );
            was = c.scale();
        }
    }

    #[test]
    fn headroom_goes_to_the_most_visible_live_step_first_and_masked_ones_wait() {
        let mut c = Controller::new(ASK, KNOBS, &console(), 0.75, Timing::default());
        // Light scene: 8 ms at most even at 0.75.
        let steps = run(&mut c, 30 * 60, 4.0, 6.0, false);
        assert!(!steps.is_empty());
        assert!(
            steps.iter().all(|s| KNOBS[s.knob].change != Change::Masked),
            "{steps:?}"
        );
        // rt_local_shadows has the best seen-per-ms of the live ones.
        assert_eq!(KNOBS[steps[0].knob].key, "rt_local_shadows");
        assert!(steps.iter().all(|s| KNOBS[s.knob].key != "rt_directional_shadows"));
        // At a masked moment the reset-only ones go up too.
        let more = run(&mut c, 30 * 120, 4.0, 6.0, true);
        assert!(
            more.iter().any(|s| KNOBS[s.knob].change == Change::Masked),
            "{more:?}"
        );
    }

    #[test]
    fn a_heavy_area_drops_the_least_visible_ms_first_after_the_scale() {
        let mut c = Controller::new(ASK, KNOBS, &console(), 0.75, Timing::default());
        run(&mut c, 30 * 120, 4.0, 6.0, true);
        let up: Vec<usize> = (0..KNOBS.len()).map(|k| c.level(k)).collect();
        assert!(up.iter().zip(KNOBS).any(|(&l, k)| l > k.console));
        // Heavy: 26 ms fixed + 30 at full area.
        let steps = run(&mut c, 30 * 30, 26.0, 30.0, false);
        assert!(c.scale() <= ASK.scale_min + 1e-6, "{}", c.scale());
        assert!(
            !steps.is_empty() && steps.iter().all(|s| !s.up),
            "{steps:?}"
        );
        // Only live or pop ones move outside a masked moment.
        assert!(steps.iter().all(|s| KNOBS[s.knob].change != Change::Masked));
    }

    #[test]
    fn nothing_goes_below_the_console_unless_asked() {
        let ask = Ask {
            dynamic_scale: false,
            ..ASK
        };
        let mut c = Controller::new(ask, KNOBS, &console(), 0.5, Timing::default());
        // Far over budget everywhere, menus included.
        run(&mut c, 30 * 120, 40.0, 0.0, true);
        assert!((0..KNOBS.len()).all(|k| c.level(k) == KNOBS[k].console));
        assert_eq!(c.hold(), Hold::AtFloor);
        c.ask(Ask {
            below_console: true,
            ..ask
        });
        let steps = run(&mut c, 30 * 120, 40.0, 0.0, true);
        assert!(!steps.is_empty() && steps.iter().all(|s| !s.up));
        assert!((0..KNOBS.len()).any(|k| c.level(k) < KNOBS[k].console));
    }

    #[test]
    fn cpu_bound_frames_move_nothing_down() {
        let mut c = Controller::new(ASK, KNOBS, &console(), 0.6, Timing::default());
        let mut steps = 0;
        for _ in 0..600 {
            // 50 ms frames, the card busy 15 of them.
            if c.frame(
                Frame {
                    interval_ms: 50.0,
                    busy_ms: 15.0,
                    scale: c.scale(),
                },
                Moment::default(),
            )
            .is_some()
            {
                steps += 1;
            }
        }
        assert!(c.cpu_bound());
        assert_eq!(steps, 0);
        assert!(
            c.scale() <= 0.6 + 1e-9,
            "no raise while CPU-bound: {}",
            c.scale()
        );
    }

    #[test]
    fn a_setting_that_flips_waits_longer_each_time() {
        let t = Timing {
            dwell_s: 0.0,
            pop_dwell_s: 0.0,
            reverse_s: 1.0,
            down_after_s: 0.01,
            up_after_s: 0.01,
        };
        let ask = Ask {
            dynamic_scale: false,
            ..ASK
        };
        let mut c = Controller::new(ask, &KNOBS[..1], &[None], 0.5, t);
        let mut moves = Vec::new();
        for i in 0..9000u64 {
            // The card swings between light and heavy every 90 frames (3 s).
            let busy = if (i / 90) % 2 == 0 { 10.0 } else { 40.0 };
            if c.frame(
                Frame {
                    interval_ms: 33.3,
                    busy_ms: busy,
                    scale: 0.5,
                },
                Moment::default(),
            )
            .is_some()
            {
                moves.push(i);
            }
        }
        let gaps: Vec<u64> = moves.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(gaps.len() >= 6, "{moves:?}");
        // Each flip doubles the wait before the next (to 16 s at most).
        assert!(gaps[2] < gaps[3] && gaps[3] < gaps[4], "{gaps:?}");
        assert!(gaps[4] >= 4 * gaps[1], "{gaps:?}");
    }

    #[test]
    fn loads_and_stalls_are_not_measures() {
        let mut c = Controller::new(ASK, KNOBS, &console(), 0.6, Timing::default());
        assert!(
            c.frame(
                Frame {
                    interval_ms: 900.0,
                    busy_ms: 900.0,
                    scale: 0.6
                },
                Moment::default()
            )
            .is_none()
        );
        assert_eq!(c.busy_ms(), (0.0, 0.0));
    }

    #[test]
    fn the_snapped_size_holds_against_small_moves() {
        assert_eq!(snapped(2160, 0.5, 16, None), 1088);
        assert_eq!(snapped(2160, 0.503, 16, Some(1088)), 1088);
        assert_eq!(snapped(2160, 0.52, 16, Some(1088)), 1120);
        assert_eq!(snapped(2160, 2.0, 16, None), 2160);
    }

    #[test]
    fn every_knob_has_a_cost_and_a_seen_weight_per_step_and_names_a_setting() {
        for k in KNOBS {
            assert_eq!(k.step_ms.len(), k.steps(), "{}", k.key);
            assert_eq!(k.visual.len(), k.steps(), "{}", k.key);
            let s = crate::settings::SETTINGS
                .iter()
                .find(|s| s.key == k.key)
                .unwrap_or_else(|| panic!("{}", k.key));
            match k.place {
                Place::Field { at, kind } => assert_eq!(
                    s.target,
                    crate::settings::Target::Field { at, kind },
                    "{}",
                    k.key
                ),
                Place::UpscalerScale => {
                    assert_eq!(s.target, crate::settings::Target::UpscalerScale)
                }
            }
        }
    }
}
