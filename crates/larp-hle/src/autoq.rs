//! Auto quality in the running title: the controller (`larp_game::autoq`)
//! stepped once a frame on the measures of the title's presents
//! (`larp_gpu::autoq`), at the place the settings hand changes to the
//! title ([`crate::settings::asking`]): a setting it moves goes to the
//! title's settings manager the way a change of the menu goes, and the
//! render size to the upscaler, which asks the title for its frame reset.
//!
//! The settings file keeps the player's values; auto's are never written
//! to it. Turned off, every setting auto moved goes back to the player's.
//!
//! `LARP_AUTO_QUALITY_PROBE=1` runs no controller but a measure of each
//! knob: in the world, each step of each knob is switched on and off a few
//! times ([`probe`]), and the log has the card's time on each side, the
//! longest frame after each switch and whether a frame reset ran: what each
//! step costs and whether it can change in play without a hitch.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use larp_game::autoq::{Ask, Change, Controller, Frame, Hold, KNOBS, Moment, Place, Timing};

static ON: AtomicBool = AtomicBool::new(false);
/// The target asked, f64 bits (0: the frame-rate cap's).
static TARGET: AtomicU64 = AtomicU64::new(0);

/// Turns auto quality on or off (from the settings: menu, file or
/// `LARP_AUTO_QUALITY`).
pub fn set_on(on: bool) {
    ON.store(on, Relaxed);
}

/// The frame rate to hold, before frame generation (0: the cap's).
pub fn set_target(fps: f64) {
    TARGET.store(fps.to_bits(), Relaxed);
}

pub fn on() -> bool {
    ON.load(Relaxed) || probing()
}

fn probing() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| larp_core::switch::on("LARP_AUTO_QUALITY_PROBE"))
}

/// The render scale's range (`LARP_AUTO_QUALITY_SCALE=min-max`, each side's
/// part of the output's); 0.5 to 0.77 by default.
fn scale_range() -> (f64, f64) {
    static R: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        parse_range(std::env::var("LARP_AUTO_QUALITY_SCALE").ok().as_deref()).unwrap_or((0.5, 0.77))
    })
}

fn parse_range(v: Option<&str>) -> Option<(f64, f64)> {
    let (a, b) = v?.trim().split_once('-')?;
    let (a, b) = (a.trim().parse::<f64>().ok()?, b.trim().parse::<f64>().ok()?);
    (0.25..=1.0).contains(&a).then_some(())?;
    (a..=1.0).contains(&b).then_some((a, b))
}

/// A setting value auto gives the title.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Give {
    pub knob: usize,
    pub value: f64,
}

struct State {
    ctrl: Controller,
    /// The player's value of each knob when auto took over (to go back to).
    player: Vec<Option<f64>>,
    /// The value auto gives each knob now (`None`: the player's).
    giving: Vec<Option<f64>>,
    /// Frames and moves, for the log's lines.
    frames: u64,
    moves: u64,
    since_line: u32,
    probe: Option<probe::Probe>,
    /// Presents in a row with no world drawn.
    no_world: u32,
}

/// Presents in a row with no world drawn that make a loading screen (about
/// a second at 30 fps).
const LOADING_PRESENTS: u32 = 30;

static STATE: Mutex<Option<State>> = Mutex::new(None);
static STATUS: Mutex<String> = Mutex::new(String::new());

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's frame-rate cap now (0: none known).
fn cap_fps() -> f64 {
    larp_gpu::autoq::paced_fps()
}

fn ask() -> Ask {
    let cap = cap_fps();
    let asked = f64::from_bits(TARGET.load(Relaxed));
    let target = match asked {
        a if a <= 0.0 => cap,
        a if cap > 0.0 => a.min(cap),
        a => a,
    };
    let (scale_min, scale_max) = scale_range();
    Ask {
        target_fps: if target > 0.0 { target } else { 30.0 },
        scale_min,
        scale_max,
        dynamic_scale: false,
        below_console: below_console(),
    }
}

/// `LARP_AUTO_QUALITY_FLOOR=low`: the settings may go below the console's
/// values (and the render scale below the player's) to hold the target;
/// `console` (the default) keeps them at or above.
fn below_console() -> bool {
    static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        larp_core::switch::word("LARP_AUTO_QUALITY_FLOOR", &["console", "low"]) == Some("low")
    })
}

/// One frame of the title, at the settings manager's ask: the measures
/// since the last one go to the controller. `player` gives the player's
/// value of a knob by its key. Returns what to give the title now: knob
/// values changed since the last frame (the player's again when auto goes
/// off).
pub fn tick(player: impl Fn(&str) -> Option<f64>, menu_open: bool) -> Vec<Give> {
    let samples = larp_gpu::autoq::take();
    let mut guard = state();
    if !on() {
        let Some(s) = guard.take() else {
            return Vec::new();
        };
        // Back to the player's values.
        let back: Vec<Give> = s
            .giving
            .iter()
            .enumerate()
            .filter(|(_, g)| g.is_some())
            .filter_map(|(k, _)| s.player[k].map(|value| Give { knob: k, value }))
            .collect();
        println!(
            "auto quality   off: {} setting(s) back to the player's",
            back.len()
        );
        set_status(String::new());
        return back;
    }
    let s = guard.get_or_insert_with(|| {
        let player: Vec<Option<f64>> = KNOBS.iter().map(|k| player(k.key)).collect();
        let scale = player_scale(&player);
        let ask = ask();
        println!(
            "auto quality   on: holding {:.0} fps (card goal {:.1} ms), render scale {:.2} to {:.2} at frame resets, \
             {} settings from the player's",
            ask.target_fps,
            1000.0 / ask.target_fps * larp_game::autoq::GOAL_SHARE,
            ask.scale_min,
            ask.scale_max,
            KNOBS.len()
        );
        let _ = scale;
        State {
            ctrl: Controller::new(ask, KNOBS, &player, scale, Timing::default()),
            giving: vec![None; KNOBS.len()],
            player,
            frames: 0,
            moves: 0,
            since_line: 0,
            probe: probing().then(probe::Probe::new),
            no_world: 0,
        }
    });
    let wanted = ask();
    if (s.ctrl.budget_ms() - 1000.0 / wanted.target_fps).abs() > 1e-6 {
        s.ctrl.ask(wanted);
    }
    let upscaling = larp_gpu::dlss::answers();
    let mut gives = Vec::new();
    for f in samples {
        s.frames += 1;
        s.since_line += 1;
        // A loading screen is a run of presents with no world drawn, not
        // one present without it: a single one happens in play (a frame
        // reset, a skipped dispatch), and a reset there is a seen stall.
        s.no_world = if upscaling && !f.world { s.no_world + 1 } else { 0 };
        let moment = Moment {
            masked: menu_open || s.no_world >= LOADING_PRESENTS,
        };
        if let Some(p) = s.probe.as_mut() {
            for g in p.frame(&f, moment, larp_gpu::dlss::frame_resets()) {
                s.giving[g.knob] = Some(g.value);
                gives.push(g);
            }
            continue;
        }
        // A frame with pipelines in the making is no measure of the scene
        // (a wait, dropped draws, the workers' CPU): not counted.
        if f.pipelines {
            continue;
        }
        let frame = Frame {
            interval_ms: f.interval_ms,
            busy_ms: f.busy_ms,
            scale: 0.0,
        };
        if let Some(step) = s.ctrl.frame(frame, moment) {
            s.moves += 1;
            let knob = &KNOBS[step.knob];
            let (fast, slow) = s.ctrl.busy_ms();
            println!(
                "auto quality   {} {} -> {} ({}; card {:.1} ms now, {:.1} ms smoothed, goal {:.1} ms; step believed {:.2} ms; {})",
                knob.key,
                fmt(knob.levels[if step.up {
                    step.level - 1
                } else {
                    step.level + 1
                }]),
                fmt(step.value),
                if step.up { "up" } else { "down" },
                fast,
                slow,
                s.ctrl.goal_ms(),
                s.ctrl
                    .cost(step.knob, if step.up { step.level - 1 } else { step.level }),
                match knob.change {
                    Change::Live => "live",
                    Change::Pop => "live, seen",
                    Change::Masked => "at a masked moment, by the frame reset",
                }
            );
            s.giving[step.knob] = Some(step.value);
            gives.push(Give {
                knob: step.knob,
                value: step.value,
            });
            capture_move();
        }
    }
    if s.since_line >= 300 && s.probe.is_none() {
        s.since_line = 0;
        let (fast, slow) = s.ctrl.busy_ms();
        println!(
            "auto quality   {:?}: card {:.1} ms ({:.1} smoothed) of a {:.1} ms goal, {} moves so far; {}",
            s.ctrl.hold(),
            fast,
            slow,
            s.ctrl.goal_ms(),
            s.moves,
            levels(s)
        );
    }
    set_status(status_of(s));
    gives
}

/// With `LARP_CAPTURE=<folder>`, a move captures the frames after it (the
/// capture's `now` file; `LARP_CAPTURE_FRAMES` of them): the transition as
/// a sequence, to see whether it shows.
fn capture_move() {
    if let Ok(folder) = std::env::var("LARP_CAPTURE")
        && !folder.trim().is_empty()
    {
        let _ = std::fs::write(std::path::Path::new(folder.trim()).join("now"), b"");
    }
}

/// The render scale the player's `upscaler_mode` asks (0.5 by default).
fn player_scale(player: &[Option<f64>]) -> f64 {
    KNOBS
        .iter()
        .position(|k| k.place == Place::UpscalerScale)
        .and_then(|i| player[i])
        .unwrap_or(0.5)
}

fn fmt(v: f64) -> String {
    let t = format!("{v:.3}");
    t.trim_end_matches('0').trim_end_matches('.').to_owned()
}

fn levels(s: &State) -> String {
    KNOBS
        .iter()
        .enumerate()
        .map(|(k, knob)| format!("{}={}", knob.key, fmt(knob.levels[s.ctrl.level(k)])))
        .collect::<Vec<_>>()
        .join(" ")
}

fn status_of(s: &State) -> String {
    let (fast, _) = s.ctrl.busy_ms();
    let fps = 1000.0 / s.ctrl.budget_ms();
    let hold = match s.ctrl.hold() {
        Hold::CpuBound => "CPU-bound: settings held",
        Hold::AtFloor if below_console() => "everything at its least",
        Hold::AtFloor => "at the console's settings",
        Hold::AtCeiling => "everything at its best",
        Hold::Dwell | Hold::Steady => "",
    };
    let raised: Vec<String> = KNOBS
        .iter()
        .enumerate()
        .filter(|&(k, knob)| s.ctrl.level(k) != knob.console)
        .map(|(k, knob)| format!("{} {}", knob.key, fmt(knob.levels[s.ctrl.level(k)])))
        .collect();
    let mut t = format!(
        "holding {fps:.0} fps: card {fast:.1} ms of {:.1}",
        s.ctrl.goal_ms()
    );
    if !hold.is_empty() {
        t.push_str("; ");
        t.push_str(hold);
    }
    if !raised.is_empty() {
        t.push_str("; not the console's: ");
        t.push_str(&raised.join(", "));
    }
    t
}

fn set_status(t: String) {
    *STATUS.lock().unwrap_or_else(|e| e.into_inner()) = t;
}

/// How auto quality stands, for the menu (empty while off).
pub fn status() -> String {
    STATUS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The value auto gives the block field at `at` now, if it drives it.
pub fn field_value(at: usize) -> Option<f64> {
    let guard = state();
    let s = guard.as_ref()?;
    KNOBS
        .iter()
        .position(|k| {
            k.place
                == Place::Field {
                    at,
                    kind: k_kind(k),
                }
        })
        .and_then(|k| s.giving[k])
}

fn k_kind(k: &larp_game::autoq::Knob) -> larp_game::settings::Kind {
    match k.place {
        Place::Field { kind, .. } => kind,
        Place::UpscalerScale => larp_game::settings::Kind::F32,
    }
}

/// A knob's place and key, for the settings to give a value to.
pub fn knob(k: usize) -> (&'static str, Place) {
    (KNOBS[k].key, KNOBS[k].place)
}

mod probe {
    //! The knobs measured one step at a time ([`super`]'s module comment).

    use super::{Give, KNOBS};

    /// Frames before the first switch (the world settles), frames each
    /// side of a switch is held, switches each step, frames after a switch
    /// whose longest is its hitch.
    const SETTLE: u32 = 600;
    const HOLD: u32 = 90;
    const SWITCHES: u32 = 2;
    const HITCH_WINDOW: u32 = 30;

    pub(super) struct Probe {
        frames: u32,
        /// The knob and its step measured now, the switch in the step, the
        /// frames since that switch.
        knob: usize,
        step: usize,
        switch: u32,
        since: u32,
        busy: Vec<f64>,
        worst: f64,
        resets_at_switch: u64,
        piped: u32,
        done: bool,
    }

    impl Probe {
        pub(super) fn new() -> Self {
            println!(
                "auto quality   probe: each step of {} knobs switched {} times, {} frames a side, after {} frames",
                KNOBS.len(),
                SWITCHES,
                HOLD,
                SETTLE
            );
            println!(
                "autoq probe,key,from,to,switch,side,mean_busy_ms,p95_busy_ms,worst_interval_after_ms,frame_resets,frames_with_pipelines_queued"
            );
            Self {
                frames: 0,
                knob: 0,
                step: 0,
                switch: 0,
                since: 0,
                busy: Vec::new(),
                worst: 0.0,
                resets_at_switch: 0,
                piped: 0,
                done: false,
            }
        }

        pub(super) fn frame(
            &mut self,
            f: &larp_gpu::autoq::Sample,
            moment: larp_game::autoq::Moment,
            resets: u64,
        ) -> Vec<Give> {
            if self.done || !f.world || moment.masked {
                return Vec::new();
            }
            self.frames += 1;
            if self.frames < SETTLE {
                return Vec::new();
            }
            if self.frames == SETTLE {
                return self.switch_to(resets);
            }
            self.since += 1;
            self.piped += u32::from(f.pipelines);
            if self.since <= HITCH_WINDOW {
                self.worst = self.worst.max(f.interval_ms);
            }
            self.busy.push(f.busy_ms);
            if self.since < HOLD {
                return Vec::new();
            }
            self.line(resets);
            self.switch += 1;
            if self.switch >= SWITCHES * 2 {
                self.switch = 0;
                self.step += 1;
                if self.step >= KNOBS[self.knob].levels.len() - 1 {
                    self.step = 0;
                    self.knob += 1;
                }
                if self.knob >= KNOBS.len() {
                    self.done = true;
                    println!("auto quality   probe: done");
                    let last = &KNOBS[KNOBS.len() - 1];
                    return vec![Give {
                        knob: KNOBS.len() - 1,
                        value: last.levels[last.console],
                    }];
                }
            }
            self.switch_to(resets)
        }

        /// Even switches put the step's lower level, odd ones its upper; the
        /// first of a knob's steps puts the knob before back at the
        /// console's value.
        fn switch_to(&mut self, resets: u64) -> Vec<Give> {
            let k = &KNOBS[self.knob];
            let mut gives = Vec::new();
            if self.switch == 0 && self.step == 0 && self.knob > 0 {
                gives.push(Give {
                    knob: self.knob - 1,
                    value: KNOBS[self.knob - 1].levels[KNOBS[self.knob - 1].console],
                });
            }
            let level = self.step + (self.switch % 2) as usize;
            gives.push(Give {
                knob: self.knob,
                value: k.levels[level],
            });
            self.since = 0;
            self.busy.clear();
            self.worst = 0.0;
            self.resets_at_switch = resets;
            self.piped = 0;
            gives
        }

        fn line(&self, resets: u64) {
            let k = &KNOBS[self.knob];
            let mut b = self.busy.clone();
            b.sort_by(f64::total_cmp);
            let mean = b.iter().sum::<f64>() / b.len().max(1) as f64;
            let p95 = b
                .get(((b.len().max(1) - 1) as f64 * 0.95) as usize)
                .copied()
                .unwrap_or(0.0);
            let side = if self.switch % 2 == 0 { "low" } else { "high" };
            println!(
                "autoq probe,{},{},{},{},{side},{mean:.2},{p95:.2},{:.1},{},{}",
                k.key,
                k.levels[self.step],
                k.levels[self.step + 1],
                self.switch,
                self.worst,
                resets - self.resets_at_switch,
                self.piped
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::parse_range;

    #[test]
    fn the_scale_range_takes_two_parts_in_order() {
        assert_eq!(parse_range(Some("0.45-0.8")), Some((0.45, 0.8)));
        assert_eq!(parse_range(Some(" 0.5 - 0.5 ")), Some((0.5, 0.5)));
        assert_eq!(parse_range(Some("0.8-0.5")), None);
        assert_eq!(parse_range(Some("0.1-0.5")), None);
        assert_eq!(parse_range(Some("0.5")), None);
        assert_eq!(parse_range(None), None);
    }
}
