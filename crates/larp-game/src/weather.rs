//! The clock and weather holds of 1.0.2.1, and a ledger of who set them.
//!
//! In 1.0.2.1 free-roam weather is a function of the game clock (the cycle
//! slot is the clock's day modulo the cycle's length, the keyframe its
//! hour: `weather_cycle_eval`, title+0x15812E0), so a clock that stops is
//! weather that stops. The clock's tick (title+0x15120B0) adds no minute
//! while the script pause ([`ClockWeather::clock_paused`]), a second pause
//! byte ([`ClockWeather::clock_paused_too`]) or the stop-at-time latch
//! ([`ClockWeather::clock_stopped_at`], with the mode
//! [`ClockWeather::clock_stop_at`] on) is set. The weather's update
//! (title+0x2370F50) skips the cycle while the weather is frozen or
//! persisted.
//!
//! Who releases what: `PAUSE_CLOCK(true)` also sets a bit in the calling
//! thread's script handler (+0x123, bit 1), and the thread's teardown
//! (title+0x19035D0) unpauses the clock when that bit is still set. The
//! time-of-day directives (native 0x9E1672BF38BA217A, controller
//! title+0x334A6F0) write the pause byte and the stop-at latch with no such
//! bit; their entries are dropped, and pause and latch cleared, only when
//! their program leaves the script store (its `RemoveFromStore` listener,
//! title+0x3345FE0). A persisted or frozen weather has no owner at all.
//!
//! [`Ledger`] is the log-only tracer's bookkeeping (`larp_hle::benchroute`
//! `leaktrace`): which script thread set a hold, which call or teardown
//! released it, and which thread ended with its hold still in force.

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

/// The clock and weather hold globals, for one build.
#[derive(Debug, Clone, Copy)]
pub struct ClockWeather {
    /// Byte: the clock's script pause (`PAUSE_CLOCK`, the directives).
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

impl ClockWeather {
    pub fn globals(&self) -> [(&'static str, Global); 6] {
        [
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
pub const CLOCK_WEATHER_1_0_2_1: ClockWeather = ClockWeather {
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

/// The holds as the globals have them now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Holds {
    pub clock_paused: bool,
    pub clock_paused_too: bool,
    /// The stop-at-time mode is on and its latch is set.
    pub clock_stopped_at: bool,
    pub weather_persist: bool,
    pub weather_frozen: bool,
}

impl Holds {
    fn set(&mut self, k: Kind, on: bool) {
        match k {
            Kind::ClockPause => self.clock_paused = on,
            Kind::WeatherPersist => self.weather_persist = on,
            Kind::WeatherFrozen => self.weather_frozen = on,
        }
    }

    fn get(&self, k: Kind) -> bool {
        match k {
            Kind::ClockPause => self.clock_paused,
            Kind::WeatherPersist => self.weather_persist,
            Kind::WeatherFrozen => self.weather_frozen,
        }
    }
}

/// A hold a script sets by a native.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    ClockPause,
    WeatherPersist,
    WeatherFrozen,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::ClockPause => "clock pause",
            Kind::WeatherPersist => "persisted weather",
            Kind::WeatherFrozen => "frozen weather",
        }
    }
}

/// The calling script: its thread and the hash of its script's name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Caller {
    pub thread: i32,
    pub script: u32,
}

/// Where in the game a line happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct When {
    pub frame: i64,
    /// The clock (hours, minutes).
    pub clock: (i32, i32),
}

/// `SET_WEATHER_TYPE(type, instant, persist, overtime, seconds, _, _)`
/// persists the type when `persist` is set and the call takes the
/// immediate path (no `overtime`, or no seconds); otherwise it is a blend
/// of its own (title+0x3E950F0).
pub fn persists(instant: bool, persist: bool, overtime: bool, seconds: f32) -> bool {
    let _ = instant;
    persist && (!overtime || seconds == 0.0)
}

/// What the tracer logs.
#[derive(Debug, Clone, PartialEq)]
pub enum Line {
    /// A script set a hold that was not set.
    Set { kind: Kind, by: Caller, at: When },
    /// A script cleared a hold that was set (by `set_by`, if known).
    Cleared {
        kind: Kind,
        by: Caller,
        set_by: Option<Caller>,
        at: When,
    },
    /// A hold went away with no traced call: a thread's teardown, a
    /// directive's end, a store removal (`set_by` if known).
    Released {
        kind: Kind,
        set_by: Option<Caller>,
        at: When,
    },
    /// The thread that set a hold has ended and the hold is still in force.
    Leak {
        kind: Kind,
        set_by: Caller,
        set_at: When,
        at: When,
    },
    /// The stop-at latch or the other pause changed (no traced setter: the
    /// directives and the engine write them).
    Engine {
        what: &'static str,
        on: bool,
        last_directive: Option<(Caller, u32, u32)>,
        at: When,
    },
    /// A time-of-day directive call (native 0x9E1672BF38BA217A).
    Directive {
        by: Caller,
        scene: u32,
        mode: u32,
        at: When,
    },
}

#[derive(Debug, Clone, Copy)]
struct Held {
    kind: Kind,
    by: Caller,
    at: When,
}

/// The tracer's bookkeeping. Pure: the caller reads the globals and the
/// natives and logs the lines.
#[derive(Debug, Default)]
pub struct Ledger {
    held: Vec<Held>,
    last: Option<Holds>,
    last_directive: Option<(Caller, u32, u32)>,
}

impl Ledger {
    pub fn new() -> Self {
        Self::default()
    }

    /// A traced native set (`on`) or cleared a hold; `before` is how the
    /// globals were just before the call.
    pub fn call(
        &mut self,
        kind: Kind,
        on: bool,
        by: Caller,
        before: Holds,
        at: When,
    ) -> Option<Line> {
        let was = before.get(kind);
        // The call is about to make the global `on`: the next frame compares
        // against that, so the change is this call's and not the engine's.
        if let Some(last) = self.last.as_mut() {
            last.set(kind, on);
        }
        if on {
            let fresh = !self.held.iter().any(|h| h.kind == kind && h.by == by);
            if fresh {
                self.held.push(Held { kind, by, at });
            }
            return (!was).then_some(Line::Set { kind, by, at });
        }
        let set_by = self.setter(kind);
        self.held.retain(|h| h.kind != kind);
        was.then_some(Line::Cleared {
            kind,
            by,
            set_by,
            at,
        })
    }

    /// A time-of-day directive call.
    pub fn directive(&mut self, by: Caller, scene: u32, mode: u32, at: When) -> Line {
        self.last_directive = Some((by, scene, mode));
        Line::Directive {
            by,
            scene,
            mode,
            at,
        }
    }

    /// Once a frame: the globals now and which threads still run. Lines for
    /// holds that went away with no traced call, engine-side changes, and
    /// threads that ended holding a hold still in force.
    pub fn frame(&mut self, now: Holds, at: When, alive: impl Fn(i32) -> bool) -> Vec<Line> {
        let mut out = Vec::new();
        let prev = self.last.replace(now);
        if let Some(p) = prev {
            for kind in [Kind::ClockPause, Kind::WeatherPersist, Kind::WeatherFrozen] {
                if p.get(kind) && !now.get(kind) {
                    let set_by = self.setter(kind);
                    self.held.retain(|h| h.kind != kind);
                    out.push(Line::Released { kind, set_by, at });
                }
            }
            if p.clock_stopped_at != now.clock_stopped_at {
                out.push(Line::Engine {
                    what: "clock stop-at latch",
                    on: now.clock_stopped_at,
                    last_directive: self.last_directive,
                    at,
                });
            }
            if p.clock_paused_too != now.clock_paused_too {
                out.push(Line::Engine {
                    what: "clock pause (other)",
                    on: now.clock_paused_too,
                    last_directive: self.last_directive,
                    at,
                });
            }
            for (kind, what) in [
                (Kind::ClockPause, "clock pause"),
                (Kind::WeatherPersist, "weather persist"),
                (Kind::WeatherFrozen, "weather frozen"),
            ] {
                if !p.get(kind) && now.get(kind) && self.setter(kind).is_none() {
                    out.push(Line::Engine {
                        what,
                        on: true,
                        last_directive: self.last_directive,
                        at,
                    });
                }
            }
        }
        let mut gone = Vec::new();
        self.held.retain(|h| {
            if alive(h.by.thread) {
                return true;
            }
            gone.push(*h);
            false
        });
        for h in gone {
            if now.get(h.kind) && !self.held.iter().any(|o| o.kind == h.kind) {
                out.push(Line::Leak {
                    kind: h.kind,
                    set_by: h.by,
                    set_at: h.at,
                    at,
                });
            }
        }
        out
    }

    /// Who set `kind` last, if a traced call did.
    fn setter(&self, kind: Kind) -> Option<Caller> {
        self.held
            .iter()
            .rev()
            .find(|h| h.kind == kind)
            .map(|h| h.by)
    }

    /// The threads holding something, to ask whether they still run.
    pub fn threads(&self) -> Vec<i32> {
        let mut t: Vec<i32> = self.held.iter().map(|h| h.by.thread).collect();
        t.sort_unstable();
        t.dedup();
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Caller = Caller {
        thread: 7,
        script: 0x9178_0D4D,
    };
    const B: Caller = Caller {
        thread: 9,
        script: 0x08D1_7348,
    };

    fn at(frame: i64) -> When {
        When {
            frame,
            clock: (12, 0),
        }
    }

    fn paused() -> Holds {
        Holds {
            clock_paused: true,
            ..Holds::default()
        }
    }

    #[test]
    fn the_table_matches_the_instructions_dumped_from_1_0_2_1() {
        let dumped: [(&str, &[u8]); 6] = [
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
            CLOCK_WEATHER_1_0_2_1.globals().into_iter().zip(dumped)
        {
            assert_eq!(name, dumped_name);
            assert!(g.matches(code), "{name}");
        }
        let g = CLOCK_WEATHER_1_0_2_1.weather_frozen;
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
    fn set_weather_type_persists_only_on_its_immediate_path() {
        assert!(persists(true, true, false, 0.0));
        assert!(persists(false, true, true, 0.0));
        assert!(
            !persists(true, true, true, 20.0),
            "a timed blend is an override, not a persist"
        );
        assert!(!persists(true, false, false, 0.0));
    }

    #[test]
    fn a_pause_and_its_own_unpause_are_two_lines_and_no_leak() {
        let mut l = Ledger::new();
        assert_eq!(
            l.call(Kind::ClockPause, true, A, Holds::default(), at(1)),
            Some(Line::Set {
                kind: Kind::ClockPause,
                by: A,
                at: at(1)
            })
        );
        assert_eq!(l.frame(paused(), at(1), |_| true), vec![]);
        assert_eq!(
            l.call(Kind::ClockPause, false, A, paused(), at(5)),
            Some(Line::Cleared {
                kind: Kind::ClockPause,
                by: A,
                set_by: Some(A),
                at: at(5)
            })
        );
        assert_eq!(l.frame(Holds::default(), at(5), |_| false), vec![]);
    }

    #[test]
    fn a_repeated_call_that_changes_nothing_says_nothing() {
        let mut l = Ledger::new();
        l.call(Kind::ClockPause, true, A, Holds::default(), at(1));
        assert_eq!(l.call(Kind::ClockPause, true, A, paused(), at(2)), None);
        assert_eq!(
            l.call(Kind::ClockPause, false, B, Holds::default(), at(3)),
            None
        );
    }

    #[test]
    fn a_thread_that_ends_with_its_pause_in_force_is_a_leak() {
        let mut l = Ledger::new();
        l.call(Kind::ClockPause, true, A, Holds::default(), at(1));
        l.frame(paused(), at(1), |_| true);
        assert_eq!(
            l.frame(paused(), at(9), |t| t != A.thread),
            vec![Line::Leak {
                kind: Kind::ClockPause,
                set_by: A,
                set_at: at(1),
                at: at(9)
            }]
        );
        assert!(l.threads().is_empty(), "said once");
        assert_eq!(l.frame(paused(), at(10), |_| false), vec![]);
    }

    #[test]
    fn a_teardown_that_releases_the_pause_is_named_and_not_a_leak() {
        let mut l = Ledger::new();
        l.call(Kind::ClockPause, true, A, Holds::default(), at(1));
        l.frame(paused(), at(1), |_| true);
        assert_eq!(
            l.frame(Holds::default(), at(9), |_| false),
            vec![Line::Released {
                kind: Kind::ClockPause,
                set_by: Some(A),
                at: at(9)
            }]
        );
    }

    #[test]
    fn a_pause_another_live_thread_also_holds_is_not_a_leak() {
        let mut l = Ledger::new();
        l.call(Kind::ClockPause, true, A, Holds::default(), at(1));
        l.call(Kind::ClockPause, true, B, paused(), at(2));
        l.frame(paused(), at(2), |_| true);
        assert_eq!(l.frame(paused(), at(9), |t| t == B.thread), vec![]);
        assert_eq!(
            l.frame(paused(), at(12), |_| false),
            vec![Line::Leak {
                kind: Kind::ClockPause,
                set_by: B,
                set_at: at(2),
                at: at(12)
            }]
        );
    }

    #[test]
    fn engine_writes_name_the_last_directive() {
        let mut l = Ledger::new();
        l.frame(Holds::default(), at(1), |_| true);
        let d = l.directive(A, 0xDEAD_BEEF, 1, at(2));
        assert_eq!(
            d,
            Line::Directive {
                by: A,
                scene: 0xDEAD_BEEF,
                mode: 1,
                at: at(2)
            }
        );
        let latched = Holds {
            clock_stopped_at: true,
            clock_paused: true,
            ..Holds::default()
        };
        assert_eq!(
            l.frame(latched, at(3), |_| true),
            vec![
                Line::Engine {
                    what: "clock stop-at latch",
                    on: true,
                    last_directive: Some((A, 0xDEAD_BEEF, 1)),
                    at: at(3)
                },
                Line::Engine {
                    what: "clock pause",
                    on: true,
                    last_directive: Some((A, 0xDEAD_BEEF, 1)),
                    at: at(3)
                },
            ]
        );
    }

    #[test]
    fn a_weather_hold_no_traced_call_set_is_the_engine_s() {
        let mut l = Ledger::new();
        l.frame(Holds::default(), at(1), |_| true);
        let persisted = Holds {
            weather_persist: true,
            ..Holds::default()
        };
        assert_eq!(
            l.frame(persisted, at(2), |_| true),
            vec![Line::Engine {
                what: "weather persist",
                on: true,
                last_directive: None,
                at: at(2)
            }]
        );
    }

    #[test]
    fn weather_holds_are_tracked_like_the_clock() {
        let mut l = Ledger::new();
        let persisted = Holds {
            weather_persist: true,
            ..Holds::default()
        };
        assert!(matches!(
            l.call(Kind::WeatherPersist, true, A, Holds::default(), at(1)),
            Some(Line::Set { .. })
        ));
        l.frame(persisted, at(1), |_| true);
        assert_eq!(
            l.frame(persisted, at(4), |_| false),
            vec![Line::Leak {
                kind: Kind::WeatherPersist,
                set_by: A,
                set_at: at(1),
                at: at(4)
            }]
        );
        assert_eq!(
            l.call(Kind::WeatherPersist, false, B, persisted, at(6)),
            Some(Line::Cleared {
                kind: Kind::WeatherPersist,
                by: B,
                set_by: None,
                at: at(6)
            })
        );
    }
}
