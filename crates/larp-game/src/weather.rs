//! The free-roam clock and weather of 1.0.2.1, and when they are stuck.
//!
//! In 1.0.2.1 the weather a free-roam player sees is a pure function of the
//! game clock: the weather cycle's slot is the clock's day (days since
//! 1970) modulo the cycle's length, and within the day its keyframes are
//! picked by the hour (`weather_cycle_eval`, title+0x15812E0). Nothing else
//! moves it. So a clock that has stopped is weather that has stopped, and
//! the launch build's stuck weather and its Chapter 2 frozen clock are one
//! symptom wherever the clock is the cause.
//!
//! The clock's tick (title+0x15120B0) adds no minute while any of these
//! holds: the script pause (`PAUSE_CLOCK`, byte [`StuckWeather::clock_paused`],
//! also written by the title's time-of-day directives), a second pause byte
//! ([`StuckWeather::clock_paused_too`], owner unknown), or the stop-at-time
//! latch ([`StuckWeather::clock_stopped_at`]): with the stop-at-time mode on
//! ([`StuckWeather::clock_stop_at`]), the tick sets the latch once the clock
//! reaches the directive's target, and only the directive's own end clears
//! it. A directive that never ends leaves the clock stopped for good.
//!
//! The weather's own update (title+0x2370F50) skips the cycle while the
//! weather is frozen ([`StuckWeather::weather_frozen`],
//! `_SET_WEATHER_TYPE_FROZEN`) or persisted ([`StuckWeather::weather_persist`],
//! a type index, -1 for none; `SET_WEATHER_TYPE`'s persist, ended by
//! `CLEAR_WEATHER_TYPE_PERSIST`). A script that sets either and never
//! clears it holds one weather for the rest of the session.
//!
//! [`Watch`] decides from samples of all that when a hold has outlived any
//! mission: never while the mission flag (`SET_MISSION_FLAG`, byte
//! [`StuckWeather::mission_flag`]) is up, only after the clock has stood
//! still for [`CLOCK_STILL_MS`] or the weather has been held for
//! [`WEATHER_HELD_MS`] of free roam, and never again in that stretch of free
//! roam once a script has put back what it released (that hold is a
//! script's, live). The layer releases with the title's own natives where
//! there is one (`larp_hle::benchroute` `unstick`).

/// A global of the title's, with one instruction of the title's own code
/// that addresses it RIP-relative: the global is where the table says only
/// if that instruction is there and points at it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Global {
    /// The global's offset in the image.
    pub rva: usize,
    /// The instruction's offset in the image.
    pub site: usize,
    /// The instruction's bytes before its 32-bit displacement.
    pub opcode: &'static [u8],
    /// The instruction's length (the displacement is relative to its end).
    pub len: usize,
}

impl Global {
    /// Whether `code`, the `len` bytes at `site`, is the instruction and
    /// addresses `rva`.
    pub fn matches(&self, code: &[u8]) -> bool {
        code.len() == self.len
            && code.starts_with(self.opcode)
            && rip_target(self.site, code, self.opcode.len()) == Some(self.rva)
    }
}

/// Where the RIP-relative operand of the instruction `code` at `site`
/// points: its displacement at `disp_at` plus the instruction's end.
pub fn rip_target(site: usize, code: &[u8], disp_at: usize) -> Option<usize> {
    let disp = code.get(disp_at..disp_at + 4)?;
    let disp = i32::from_le_bytes(disp.try_into().ok()?);
    (site.checked_add(code.len())? as isize)
        .checked_add(disp as isize)
        .map(|t| t as usize)
}

/// The globals [`Watch`] samples, for one build.
#[derive(Debug, Clone, Copy)]
pub struct StuckWeather {
    /// Byte: `SET_MISSION_FLAG`'s (read by native 0xDDDB538E4C474272).
    pub mission_flag: Global,
    /// Byte: the clock's script pause (`PAUSE_CLOCK`).
    pub clock_paused: Global,
    /// Byte: the clock's other pause, or-ed with the first by the tick.
    pub clock_paused_too: Global,
    /// Byte: the stop-at-time mode is on.
    pub clock_stop_at: Global,
    /// Byte: the stop-at-time latch (the clock has reached the target).
    pub clock_stopped_at: Global,
    /// i32: the persisted weather type's index, -1 for none.
    pub weather_persist: Global,
    /// Byte: the weather is frozen.
    pub weather_frozen: Global,
}

impl StuckWeather {
    pub fn globals(&self) -> [(&'static str, Global); 7] {
        [
            ("mission flag", self.mission_flag),
            ("clock pause", self.clock_paused),
            ("clock pause (other)", self.clock_paused_too),
            ("clock stop-at mode", self.clock_stop_at),
            ("clock stop-at latch", self.clock_stopped_at),
            ("weather persist", self.weather_persist),
            ("weather frozen", self.weather_frozen),
        ]
    }
}

/// 1.0.2.1's (`game_scarlett_master.exe`, BLAKE3 b99f876b…).
pub const STUCK_WEATHER_1_0_2_1: StuckWeather = StuckWeather {
    // GET_MISSION_FLAG's impl: mov al, [rip+d].
    mission_flag: Global {
        rva: 0x98F_84A8,
        site: 0x3EB_0740,
        opcode: &[0x8A, 0x05],
        len: 6,
    },
    // The pause getter (native 0xE140157F368C1995's impl): mov al, [rip+d].
    clock_paused: Global {
        rva: 0x92E_0031,
        site: 0x3CE_13C0,
        opcode: &[0x8A, 0x05],
        len: 6,
    },
    // clock_is_paused: or al, [rip+d].
    clock_paused_too: Global {
        rva: 0x800_4560,
        site: 0x301_3896,
        opcode: &[0x0A, 0x05],
        len: 6,
    },
    // clock_set_stop_at(on): mov [rip+d], cl.
    clock_stop_at: Global {
        rva: 0x856_E490,
        site: 0x301_3A57,
        opcode: &[0x88, 0x0D],
        len: 6,
    },
    // clock_set_stop_at(on): mov byte [rip+d], 0.
    clock_stopped_at: Global {
        rva: 0x7F0_28EA,
        site: 0x301_3A5D,
        opcode: &[0xC6, 0x05],
        len: 7,
    },
    // CLEAR_WEATHER_TYPE_PERSIST's impl: mov ecx, [rip+d].
    weather_persist: Global {
        rva: 0xAB4_61CC,
        site: 0x3EB_8510,
        opcode: &[0x8B, 0x0D],
        len: 6,
    },
    // _SET_WEATHER_TYPE_FROZEN's impl: mov [rip+d], cl.
    weather_frozen: Global {
        rva: 0xAB4_61D0,
        site: 0x237_21A0,
        opcode: &[0x88, 0x0D],
        len: 6,
    },
};

/// The free-roam clock stands still this long (game timer) before a hold
/// on it is released: 18 game minutes at the title's 5 s a minute.
pub const CLOCK_STILL_MS: u32 = 90_000;
/// The weather is held this long in free roam (game timer) before the
/// hold is released.
pub const WEATHER_HELD_MS: u32 = 600_000;
/// A gap between samples longer than this (a load, a pause) starts the
/// counts again.
pub const MAX_GAP_MS: u32 = 10_000;

/// One look at the clock and the weather.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Sample {
    /// `GET_GAME_TIMER`.
    pub timer_ms: u32,
    /// The clock to the minute (day of month, hour, minute), only compared.
    pub clock: (i32, i32, i32),
    pub mission: bool,
    pub clock_paused: bool,
    pub clock_paused_too: bool,
    pub clock_stop_at: bool,
    pub clock_stopped_at: bool,
    pub weather_persist: bool,
    pub weather_frozen: bool,
}

/// What to release.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Release {
    /// `PAUSE_CLOCK(false)`.
    ClockPause,
    /// The stop-at-time mode off and its latch cleared, as the directive's
    /// end does.
    ClockStopAt,
    /// `_SET_WEATHER_TYPE_FROZEN(false)`.
    WeatherFrozen,
    /// `CLEAR_WEATHER_TYPE_PERSIST()`.
    WeatherPersist,
}

/// What [`Watch::sample`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Release(Release),
    /// The clock has stood still in free roam with none of the holds we
    /// know of set (said once a stretch).
    ClockStillUnknown,
    /// A hold we released is back: a script holds it; left alone for the
    /// rest of this stretch of free roam (said once).
    HeldByScript(Release),
}

/// Decides, sample by sample, which free-roam holds have outlived their
/// script. Pure: the caller samples and releases.
#[derive(Debug, Default)]
pub struct Watch {
    last: Option<Sample>,
    /// Since when (game timer) the clock has stood still in free roam.
    clock_still_since: Option<u32>,
    /// Since when the weather has been held in free roam.
    weather_held_since: Option<u32>,
    /// Released in this stretch of free roam, and whether found back.
    released: Vec<(Release, bool)>,
    told_unknown: bool,
}

impl Watch {
    pub fn new() -> Self {
        Self::default()
    }

    /// The next sample; at most one verdict for it.
    pub fn sample(&mut self, s: Sample) -> Option<Verdict> {
        let prev = self.last.replace(s);
        let gap_ok =
            prev.is_some_and(|p| s.timer_ms >= p.timer_ms && s.timer_ms - p.timer_ms <= MAX_GAP_MS);
        if s.mission || prev.is_some_and(|p| p.mission) {
            // A mission's holds are its own; free roam after it starts afresh.
            *self = Self {
                last: Some(s),
                ..Self::default()
            };
            return None;
        }
        if !gap_ok {
            self.clock_still_since = None;
            self.weather_held_since = None;
            return None;
        }
        let prev = prev.expect("gap_ok needs a previous sample");

        if let Some(v) = self.came_back(&s) {
            return Some(v);
        }

        if s.clock != prev.clock {
            self.clock_still_since = None;
            self.told_unknown = false;
        } else {
            let since = *self.clock_still_since.get_or_insert(prev.timer_ms);
            if s.timer_ms - since >= CLOCK_STILL_MS {
                let release = if s.clock_paused {
                    Some(Release::ClockPause)
                } else if s.clock_stop_at && s.clock_stopped_at {
                    Some(Release::ClockStopAt)
                } else {
                    None
                };
                match release {
                    Some(r) if self.may_release(r) => {
                        self.clock_still_since = None;
                        return Some(self.release(r));
                    }
                    Some(_) => {}
                    None if !self.told_unknown && !s.clock_paused_too => {
                        self.told_unknown = true;
                        return Some(Verdict::ClockStillUnknown);
                    }
                    None => {}
                }
            }
        }

        if s.weather_frozen || s.weather_persist {
            let since = *self.weather_held_since.get_or_insert(prev.timer_ms);
            if s.timer_ms - since >= WEATHER_HELD_MS {
                let r = if s.weather_frozen {
                    Release::WeatherFrozen
                } else {
                    Release::WeatherPersist
                };
                if self.may_release(r) {
                    self.weather_held_since = None;
                    return Some(self.release(r));
                }
            }
        } else {
            self.weather_held_since = None;
        }
        None
    }

    fn may_release(&self, r: Release) -> bool {
        !self.released.iter().any(|&(x, _)| x == r)
    }

    fn release(&mut self, r: Release) -> Verdict {
        self.released.push((r, false));
        Verdict::Release(r)
    }

    /// A released hold set again: said once, and never released again in
    /// this stretch.
    fn came_back(&mut self, s: &Sample) -> Option<Verdict> {
        for (r, back) in &mut self.released {
            let set = match r {
                Release::ClockPause => s.clock_paused,
                Release::ClockStopAt => s.clock_stop_at && s.clock_stopped_at,
                Release::WeatherFrozen => s.weather_frozen,
                Release::WeatherPersist => s.weather_persist,
            };
            if set && !*back {
                *back = true;
                return Some(Verdict::HeldByScript(*r));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A world the watch samples once a second: the holds as set, a clock
    /// that runs a minute every 5 s unless held, releases applied to it, and
    /// a script that may hold things again at once.
    #[derive(Clone, Copy, Default)]
    struct World {
        minute: i32,
        mission: bool,
        paused: bool,
        paused_too: bool,
        stop_at: bool,
        persist: bool,
        frozen: bool,
        /// A live script: what it holds is set again after a release.
        reasserts: bool,
    }

    impl World {
        fn held(&self) -> bool {
            self.paused || self.paused_too || self.stop_at
        }

        fn sample(&mut self, t: u32) -> Sample {
            if !self.held() && t % 5000 == 0 {
                self.minute += 1;
            }
            Sample {
                timer_ms: t,
                clock: (1, 12 + self.minute / 60, self.minute % 60),
                mission: self.mission,
                clock_paused: self.paused,
                clock_paused_too: self.paused_too,
                clock_stop_at: self.stop_at,
                clock_stopped_at: self.stop_at,
                weather_persist: self.persist,
                weather_frozen: self.frozen,
            }
        }

        fn apply(&mut self, v: Verdict) {
            if self.reasserts {
                return;
            }
            match v {
                Verdict::Release(Release::ClockPause) => self.paused = false,
                Verdict::Release(Release::ClockStopAt) => self.stop_at = false,
                Verdict::Release(Release::WeatherFrozen) => self.frozen = false,
                Verdict::Release(Release::WeatherPersist) => self.persist = false,
                _ => {}
            }
        }
    }

    /// A sample a second from `from` to `to` (inclusive); the verdicts with
    /// their times.
    fn run(w: &mut Watch, world: &mut World, from: u32, to: u32) -> Vec<(u32, Verdict)> {
        let mut out = Vec::new();
        for t in (from..=to).step_by(1000) {
            let s = world.sample(t);
            if let Some(v) = w.sample(s) {
                world.apply(v);
                out.push((t, v));
            }
        }
        out
    }

    #[test]
    fn the_table_matches_the_instructions_dumped_from_1_0_2_1() {
        // The instructions at each site in 1.0.2.1, as disassembled.
        let dumped: [(&str, &[u8]); 7] = [
            ("mission flag", &[0x8A, 0x05, 0x62, 0x7D, 0xA4, 0x05]),
            ("clock pause", &[0x8A, 0x05, 0x6B, 0xEC, 0x5F, 0x05]),
            ("clock pause (other)", &[0x0A, 0x05, 0xC4, 0x0C, 0xFF, 0x04]),
            ("clock stop-at mode", &[0x88, 0x0D, 0x33, 0xAA, 0x55, 0x05]),
            (
                "clock stop-at latch",
                &[0xC6, 0x05, 0x86, 0xEE, 0xEE, 0x04, 0x00],
            ),
            ("weather persist", &[0x8B, 0x0D, 0xB6, 0xDC, 0xC8, 0x06]),
            ("weather frozen", &[0x88, 0x0D, 0x2A, 0x40, 0x7D, 0x08]),
        ];
        for ((name, g), (dumped_name, code)) in
            STUCK_WEATHER_1_0_2_1.globals().into_iter().zip(dumped)
        {
            assert_eq!(name, dumped_name);
            assert!(
                g.matches(code),
                "{name}: {:#x} -> {:?}",
                g.site,
                rip_target(g.site, code, g.opcode.len()).map(|t| format!("{t:#x}"))
            );
        }
        let g = STUCK_WEATHER_1_0_2_1.weather_frozen;
        assert!(
            !g.matches(&[0x88, 0x0D, 0x2B, 0x40, 0x7D, 0x08]),
            "a global one byte off"
        );
        assert!(
            !g.matches(&[0x89, 0x0D, 0x2A, 0x40, 0x7D, 0x08]),
            "another instruction"
        );
        assert!(!g.matches(&[0x88, 0x0D, 0x2A, 0x40, 0x7D]), "short");
    }

    #[test]
    fn a_running_clock_and_free_weather_are_left_alone() {
        let (mut w, mut world) = (Watch::new(), World::default());
        assert_eq!(run(&mut w, &mut world, 0, 7_200_000), vec![]);
    }

    #[test]
    fn a_paused_clock_in_free_roam_is_resumed_after_the_still_time() {
        let (mut w, mut world) = (
            Watch::new(),
            World {
                paused: true,
                ..World::default()
            },
        );
        // The first sample only starts the count.
        assert_eq!(
            run(&mut w, &mut world, 0, 1_000_000),
            vec![(CLOCK_STILL_MS, Verdict::Release(Release::ClockPause))]
        );
        assert!(!world.paused);
    }

    #[test]
    fn a_latched_stop_at_time_is_released_when_no_pause_explains_the_clock() {
        let (mut w, mut world) = (
            Watch::new(),
            World {
                stop_at: true,
                ..World::default()
            },
        );
        assert_eq!(
            run(&mut w, &mut world, 0, 1_000_000),
            vec![(CLOCK_STILL_MS, Verdict::Release(Release::ClockStopAt))]
        );
    }

    #[test]
    fn a_mission_holds_whatever_it_likes_for_as_long_as_it_likes() {
        let mut world = World {
            mission: true,
            paused: true,
            stop_at: true,
            persist: true,
            frozen: true,
            ..World::default()
        };
        assert_eq!(run(&mut Watch::new(), &mut world, 0, 7_200_000), vec![]);
    }

    #[test]
    fn the_counts_start_when_the_mission_ends() {
        let (mut w, mut world) = (
            Watch::new(),
            World {
                mission: true,
                paused: true,
                ..World::default()
            },
        );
        assert_eq!(run(&mut w, &mut world, 0, 299_000), vec![]);
        world.mission = false;
        // The count starts at the first free sample.
        assert_eq!(
            run(&mut w, &mut world, 300_000, 600_000),
            vec![(
                300_000 + CLOCK_STILL_MS,
                Verdict::Release(Release::ClockPause)
            )]
        );
    }

    #[test]
    fn a_hold_a_script_puts_back_is_its_own_and_left_alone() {
        let (mut w, mut world) = (
            Watch::new(),
            World {
                paused: true,
                reasserts: true,
                ..World::default()
            },
        );
        assert_eq!(
            run(&mut w, &mut world, 0, 3_600_000),
            vec![
                (CLOCK_STILL_MS, Verdict::Release(Release::ClockPause)),
                (
                    CLOCK_STILL_MS + 1000,
                    Verdict::HeldByScript(Release::ClockPause)
                ),
            ]
        );
    }

    #[test]
    fn a_hold_left_alone_may_be_released_again_after_a_mission() {
        let (mut w, mut world) = (
            Watch::new(),
            World {
                paused: true,
                reasserts: true,
                ..World::default()
            },
        );
        run(&mut w, &mut world, 0, 200_000);
        world.mission = true;
        run(&mut w, &mut world, 201_000, 210_000);
        world.mission = false;
        world.reasserts = false;
        assert_eq!(
            run(&mut w, &mut world, 211_000, 400_000),
            vec![(
                211_000 + CLOCK_STILL_MS,
                Verdict::Release(Release::ClockPause)
            )]
        );
    }

    #[test]
    fn a_persisted_weather_outliving_free_roam_is_cleared_with_the_clock_running() {
        let (mut w, mut world) = (
            Watch::new(),
            World {
                persist: true,
                ..World::default()
            },
        );
        assert_eq!(
            run(&mut w, &mut world, 0, 3_600_000),
            vec![(WEATHER_HELD_MS, Verdict::Release(Release::WeatherPersist))]
        );
    }

    #[test]
    fn frozen_weather_is_thawed_then_its_persist_cleared() {
        let (mut w, mut world) = (
            Watch::new(),
            World {
                persist: true,
                frozen: true,
                ..World::default()
            },
        );
        assert_eq!(
            run(&mut w, &mut world, 0, 3_600_000),
            vec![
                (WEATHER_HELD_MS, Verdict::Release(Release::WeatherFrozen)),
                (
                    2 * WEATHER_HELD_MS,
                    Verdict::Release(Release::WeatherPersist)
                ),
            ]
        );
    }

    #[test]
    fn a_stopped_clock_and_held_weather_are_both_released() {
        let (mut w, mut world) = (
            Watch::new(),
            World {
                paused: true,
                persist: true,
                ..World::default()
            },
        );
        assert_eq!(
            run(&mut w, &mut world, 0, 3_600_000),
            vec![
                (CLOCK_STILL_MS, Verdict::Release(Release::ClockPause)),
                (WEATHER_HELD_MS, Verdict::Release(Release::WeatherPersist))
            ]
        );
    }

    #[test]
    fn a_still_clock_with_no_known_hold_is_reported_once_and_not_touched() {
        // The other pause byte: its owner is unknown, so it is not released,
        // and it is the reason, so nothing is reported either.
        let (mut w, mut world) = (
            Watch::new(),
            World {
                paused_too: true,
                ..World::default()
            },
        );
        assert_eq!(run(&mut w, &mut world, 0, 1_000_000), vec![]);
        // A clock still for no reason the table knows: said once.
        let mut w = Watch::new();
        let mut v = Vec::new();
        for t in (0..=1_000_000).step_by(1000) {
            v.extend(
                w.sample(Sample {
                    timer_ms: t,
                    clock: (1, 12, 0),
                    ..Sample::default()
                })
                .map(|x| (t, x)),
            );
        }
        assert_eq!(v, vec![(CLOCK_STILL_MS, Verdict::ClockStillUnknown)]);
    }

    #[test]
    fn a_gap_in_the_samples_starts_the_counts_again() {
        let (mut w, mut world) = (
            Watch::new(),
            World {
                paused: true,
                ..World::default()
            },
        );
        assert_eq!(run(&mut w, &mut world, 0, 80_000), vec![]);
        // A load: the timer jumps 60 s; the count starts again from there.
        assert_eq!(
            run(&mut w, &mut world, 140_000, 400_000),
            vec![(
                140_000 + CLOCK_STILL_MS,
                Verdict::Release(Release::ClockPause)
            )]
        );
        // The timer going back (a new session) restarts too.
        let (mut w, mut world) = (
            Watch::new(),
            World {
                paused: true,
                ..World::default()
            },
        );
        run(&mut w, &mut world, 500_000, 580_000);
        assert_eq!(
            run(&mut w, &mut world, 0, 200_000),
            vec![(CLOCK_STILL_MS, Verdict::Release(Release::ClockPause))]
        );
    }
}
