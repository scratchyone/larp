use super::*;
use crate::gpuprof::provenance::Generation;
use crate::gpuprof::report::{Capture, Run, Stretch};

/// A JSON value, parsed back from what [`render`] wrote.
#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    /// Integers are kept exact: raw card ticks do not fit an f64.
    Int(u64),
    /// A number with a fraction, sign or exponent (counter values).
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> &Json {
        match self {
            Json::Obj(fields) => {
                &fields
                    .iter()
                    .find(|(k, _)| k == key)
                    .unwrap_or_else(|| panic!("no {key}"))
                    .1
            }
            _ => panic!("not an object: {key}"),
        }
    }

    fn keys(&self) -> Vec<&str> {
        match self {
            Json::Obj(fields) => fields.iter().map(|(k, _)| k.as_str()).collect(),
            _ => panic!("not an object"),
        }
    }

    fn int(&self) -> u64 {
        match self {
            Json::Int(n) => *n,
            v => panic!("not an integer: {v:?}"),
        }
    }

    fn num(&self) -> f64 {
        match self {
            Json::Num(n) => *n,
            Json::Int(n) => *n as f64,
            v => panic!("not a number: {v:?}"),
        }
    }

    fn str(&self) -> &str {
        match self {
            Json::Str(s) => s,
            v => panic!("not a string: {v:?}"),
        }
    }

    fn arr(&self) -> &[Json] {
        match self {
            Json::Arr(a) => a,
            v => panic!("not an array: {v:?}"),
        }
    }
}

/// A strict parser of the subset [`render`] writes.
struct Parser<'a> {
    s: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn parse(text: &str) -> Json {
        let mut p = Parser {
            s: text.as_bytes(),
            at: 0,
        };
        let v = p.value();
        p.ws();
        assert_eq!(p.at, p.s.len(), "trailing bytes");
        v
    }

    fn ws(&mut self) {
        while self.at < self.s.len() && self.s[self.at].is_ascii_whitespace() {
            self.at += 1;
        }
    }

    fn eat(&mut self, b: u8) {
        self.ws();
        assert_eq!(self.s[self.at] as char, b as char, "at byte {}", self.at);
        self.at += 1;
    }

    fn lit(&mut self, word: &str) {
        assert!(self.s[self.at..].starts_with(word.as_bytes()));
        self.at += word.len();
    }

    fn value(&mut self) -> Json {
        self.ws();
        match self.s[self.at] {
            b'n' => {
                self.lit("null");
                Json::Null
            }
            b't' => {
                self.lit("true");
                Json::Bool(true)
            }
            b'f' => {
                self.lit("false");
                Json::Bool(false)
            }
            b'"' => Json::Str(self.string()),
            b'[' => {
                self.at += 1;
                let mut a = Vec::new();
                self.ws();
                if self.s[self.at] == b']' {
                    self.at += 1;
                    return Json::Arr(a);
                }
                loop {
                    a.push(self.value());
                    self.ws();
                    let b = self.s[self.at];
                    self.at += 1;
                    match b {
                        b',' => {}
                        b']' => return Json::Arr(a),
                        b => panic!("unexpected {}", b as char),
                    }
                }
            }
            b'{' => {
                self.at += 1;
                let mut o = Vec::new();
                self.ws();
                if self.s[self.at] == b'}' {
                    self.at += 1;
                    return Json::Obj(o);
                }
                loop {
                    self.ws();
                    let k = self.string();
                    self.eat(b':');
                    let v = self.value();
                    assert!(!o.iter().any(|(seen, _)| *seen == k), "duplicate key {k}");
                    o.push((k, v));
                    self.ws();
                    let b = self.s[self.at];
                    self.at += 1;
                    match b {
                        b',' => {}
                        b'}' => return Json::Obj(o),
                        b => panic!("unexpected {}", b as char),
                    }
                }
            }
            b'0'..=b'9' | b'-' => {
                let from = self.at;
                while self.at < self.s.len()
                    && matches!(self.s[self.at], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
                {
                    self.at += 1;
                }
                let text = std::str::from_utf8(&self.s[from..self.at]).unwrap();
                if text.bytes().all(|b| b.is_ascii_digit()) {
                    Json::Int(text.parse().unwrap())
                } else {
                    Json::Num(text.parse().expect("a JSON number"))
                }
            }
            b => panic!("unexpected {}", b as char),
        }
    }

    fn string(&mut self) -> String {
        assert_eq!(self.s[self.at], b'"');
        self.at += 1;
        let mut out = String::new();
        loop {
            let rest = std::str::from_utf8(&self.s[self.at..]).unwrap();
            let ch = rest.chars().next().unwrap();
            self.at += ch.len_utf8();
            match ch {
                '"' => return out,
                '\\' => {
                    let e = self.s[self.at];
                    self.at += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(&self.s[self.at..self.at + 4]).unwrap();
                            self.at += 4;
                            out.push(
                                char::from_u32(u32::from_str_radix(hex, 16).unwrap()).unwrap(),
                            );
                        }
                        e => panic!("bad escape {}", e as char),
                    }
                }
                c => {
                    assert!(c as u32 >= 0x20, "raw control character in a string");
                    out.push(c);
                }
            }
        }
    }
}

/// A synthetic capture: a pass of vertex draws, a mesh pass, a compute
/// dispatch run, an indirect run on the compute queue, a copy and the
/// present bracket. No title data.
fn synthetic() -> (Capture, Taken) {
    let mut draws = Work::default();
    draws.add(&Work::draw(3, 1, false));
    draws.add(&Work::draw(36, 100, true));
    draws.add(&Work::draw(6, 2, true));
    let mut dispatches = Work::default();
    dispatches.add(&Work::dispatch([120, 68, 1], Some(64)));
    dispatches.add(&Work::dispatch([8, 8, 2], Some(256)));
    let mut unknown = Work::dispatch([4, 1, 1], None);
    unknown.add(&Work::indirect(64));
    let records: Vec<u8> = [16u32, 1, 1, 0, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    let layout = crate::gpuprof::args::Layout {
        kind: crate::gpuprof::args::ArgKind::Dispatch,
        stride: 12,
        at: 0,
    };
    unknown.add(&crate::gpuprof::args::decode(layout, &records, 64, Some(2), Some(64)));
    let base = 1_234_567_890_123_456_789u64;
    let capture = Capture {
        frame: 4242,
        runs: vec![
            Run {
                queue: crate::queues::GRAPHICS,
                list: "title",
                stretches: vec![
                    Stretch {
                        name: "vs 0011aabb + ps 2233ccdd".to_owned(),
                        kind: Some(Kind::Vertex),
                        pass: Some("3840x2160 x3 + depth".to_owned()),
                        programs: vec![
                            ("vs", "0011aabb".to_owned()),
                            ("ps", "2233ccdd".to_owned()),
                        ],
                        calls: 3,
                        start: base,
                        end: base + 51_200,
                        generation: Some(Generation::NewGen),
                        work: draws,
                        ..Default::default()
                    },
                    Stretch {
                        name: "as 44 + ms 55 + ps 66".to_owned(),
                        kind: Some(Kind::Mesh),
                        pass: Some("1920x1080 x1".to_owned()),
                        programs: vec![
                            ("as", "44".to_owned()),
                            ("ms", "55".to_owned()),
                            ("ps", "66".to_owned()),
                        ],
                        calls: 2,
                        start: base + 51_200,
                        end: base + 90_000,
                        generation: Some(Generation::FallbackOldGen),
                        fallback: vec![("as 44 + ms 55 + ps 66".to_owned(), 2)],
                        work: {
                            let mut w = Work::mesh([1024, 1, 1]);
                            w.add(&Work::mesh([7, 1, 1]));
                            w
                        },
                        range: None,
                        counters: None,
                    },
                    Stretch {
                        name: "copy: \"buffer\" region\\x".to_owned(),
                        calls: 1,
                        start: base + 90_000,
                        end: base + 91_000,
                        ..Default::default()
                    },
                ],
            },
            Run {
                queue: crate::queues::COMPUTE,
                list: "title",
                stretches: vec![
                    Stretch {
                        name: "cs 77".to_owned(),
                        kind: Some(Kind::Compute),
                        programs: vec![("cs", "77".to_owned())],
                        calls: 2,
                        start: base + 10,
                        end: base + 40_010,
                        generation: Some(Generation::NewGen),
                        work: dispatches,
                        ..Default::default()
                    },
                    Stretch {
                        name: "cs 88".to_owned(),
                        kind: Some(Kind::Compute),
                        programs: vec![("cs", "88".to_owned())],
                        calls: 2,
                        start: base + 40_010,
                        end: base + 41_000,
                        generation: Some(Generation::NewGen),
                        work: unknown,
                        ..Default::default()
                    },
                ],
            },
            Run {
                queue: crate::queues::GRAPHICS,
                list: "present",
                stretches: vec![Stretch {
                    name: "present (with frame generation)".to_owned(),
                    calls: 1,
                    start: base + 95_000,
                    end: base + 99_000,
                    ..Default::default()
                }],
            },
        ],
        hz: [1_000_000_000, 1_000_000_000],
        lists_missing: 0,
        marks_dropped: 1,
        stamps_used: 64,
        stamps_cap: 4096,
        retro: None,
        window: None,
        counters: None,
    };
    let taken = Taken {
        trigger: Some(Trigger {
            source: Source::File,
            label: Some("sol run 1, \"vinewood\"".to_owned()),
            qpc: 98_765_432_100,
        }),
        clock: Some(Clock {
            qpc: 98_765_432_400,
            qpc_hz: 10_000_000,
            utc_ns: 1_796_927_400_123_456_789,
        }),
        calibration: vec![
            Calibration {
                queue: 0,
                gpu_ticks: base - 1000,
                qpc: 98_765_432_300,
                qpc_hz: 10_000_000,
                when: When::Before,
            },
            Calibration {
                queue: 1,
                gpu_ticks: base - 990,
                qpc: 98_765_432_301,
                qpc_hz: 10_000_000,
                when: When::Before,
            },
            Calibration {
                queue: 0,
                gpu_ticks: base + 900_000,
                qpc: 98_765_441_300,
                qpc_hz: 10_000_000,
                when: When::After,
            },
            Calibration {
                queue: 1,
                gpu_ticks: base + 900_010,
                qpc: 98_765_441_301,
                qpc_hz: 10_000_000,
                when: When::After,
            },
        ],
    };
    (capture, taken)
}

#[test]
fn gpuprof_export_json_round_trips_with_every_field_of_the_schema() {
    let (capture, taken) = synthetic();
    let text = render(&capture, &taken);
    if let Some(out) = std::env::var_os("LARP_GPUPROF_SAMPLE_OUT") {
        std::fs::write(out, &text).expect("sample written");
    }
    let json = Parser::parse(&text);
    assert_eq!(
        json.keys(),
        [
            "schema",
            "frame",
            "wall_utc",
            "clock",
            "trigger",
            "hz",
            "calibration",
            "lists_missing",
            "marks_dropped",
            "stamps_used",
            "stamps_cap",
            "runs"
        ]
    );
    assert_eq!(json.get("schema").str(), "larp-gpuprof-1");
    assert_eq!(json.get("frame").int(), 4242);
    assert_eq!(json.get("wall_utc").str(), "2026-12-10T18:30:00.123456Z");
    assert_eq!(
        json.get("clock").get("utc_ns").int(),
        1_796_927_400_123_456_789
    );
    assert_eq!(json.get("clock").get("qpc_hz").int(), 10_000_000);
    assert_eq!(json.get("trigger").get("source").str(), "file");
    assert_eq!(
        json.get("trigger").get("label").str(),
        "sol run 1, \"vinewood\""
    );
    assert_eq!(
        json.get("hz").arr(),
        [Json::Int(1_000_000_000), Json::Int(1_000_000_000)]
    );
    let cal = json.get("calibration").arr();
    assert_eq!(cal.len(), 4);
    assert_eq!(
        cal[0].keys(),
        ["queue", "gpu_ticks", "qpc", "qpc_hz", "when"]
    );
    assert_eq!(cal[2].get("when").str(), "after");
    assert_eq!(
        cal[3].get("gpu_ticks").int(),
        taken.calibration[3].gpu_ticks
    );
    assert_eq!(json.get("marks_dropped").int(), 1);
    assert_eq!(json.get("stamps_cap").int(), 4096);

    let runs = json.get("runs").arr();
    assert_eq!(runs.len(), capture.runs.len());
    for (run, want) in runs.iter().zip(&capture.runs) {
        assert_eq!(run.keys(), ["queue", "list", "stretches"]);
        assert_eq!(run.get("queue").int(), want.queue as u64);
        assert_eq!(run.get("list").str(), want.list);
        for (s, w) in run.get("stretches").arr().iter().zip(&want.stretches) {
            assert_eq!(
                s.keys(),
                [
                    "name",
                    "kind",
                    "category",
                    "pass",
                    "programs",
                    "calls",
                    "start",
                    "end",
                    "generation",
                    "fallback",
                    "work"
                ]
            );
            assert_eq!(s.get("name").str(), w.name);
            // Raw ticks come back exactly, past what an f64 holds.
            assert_eq!((s.get("start").int(), s.get("end").int()), (w.start, w.end));
            assert_eq!(s.get("calls").int(), u64::from(w.calls));
            let programs: Vec<(String, String)> = s
                .get("programs")
                .arr()
                .iter()
                .map(|p| (p.arr()[0].str().to_owned(), p.arr()[1].str().to_owned()))
                .collect();
            let want_programs: Vec<(String, String)> = w
                .programs
                .iter()
                .map(|(t, h)| ((*t).to_owned(), h.clone()))
                .collect();
            assert_eq!(programs, want_programs);
            let work = s.get("work");
            for (name, n) in w.work.fields() {
                assert_eq!(work.get(name).int(), n, "{name}");
            }
            assert_eq!(work.keys().len(), 15);
        }
    }
    let title = runs[0].get("stretches").arr();
    assert_eq!(title[0].get("kind").str(), "vertex");
    assert_eq!(title[0].get("category").str(), "graphics");
    assert_eq!(title[0].get("pass").str(), "3840x2160 x3 + depth");
    assert_eq!(title[0].get("generation").str(), "new-gen");
    assert_eq!(title[1].get("kind").str(), "mesh");
    assert_eq!(title[1].get("generation").str(), "fallback-old-gen");
    assert_eq!(title[1].get("fallback").arr()[0].arr()[1].int(), 2);
    assert_eq!(title[2].get("kind"), &Json::Null);
    assert_eq!(title[2].get("category").str(), "copies");
    assert_eq!(title[2].get("pass"), &Json::Null);
    assert_eq!(title[2].get("generation"), &Json::Null);
    assert_eq!(
        runs[1].get("stretches").arr()[0].get("category").str(),
        "compute"
    );
    assert_eq!(
        runs[2].get("stretches").arr()[0].get("category").str(),
        "present"
    );
}

#[test]
fn gpuprof_export_json_without_clocks_or_trigger_has_nulls() {
    let (capture, _) = synthetic();
    let json = Parser::parse(&render(&capture, &Taken::default()));
    assert_eq!(json.get("wall_utc"), &Json::Null);
    assert_eq!(json.get("clock"), &Json::Null);
    assert_eq!(json.get("trigger"), &Json::Null);
    assert_eq!(json.get("calibration").arr(), []);
}

#[test]
fn gpuprof_export_work_sums_draws_dispatches_mesh_and_indirect() {
    let mut w = Work::default();
    w.add(&Work::draw(3, 1, false));
    w.add(&Work::draw(36, 100, true));
    w.add(&Work::draw(4, 0, false));
    w.add(&Work::dispatch([120, 68, 1], Some(64)));
    w.add(&Work::dispatch([2, 3, 4], None));
    w.add(&Work::mesh([1024, 1, 1]));
    w.add(&Work::indirect(64));
    w.add(&Work::indirect(0));
    assert_eq!(
        w,
        Work {
            dispatches: 2,
            groups: 120 * 68 + 24,
            threads: 120 * 68 * 64,
            threads_unknown: 1,
            draws: 3,
            vertices: 3,
            indices: 3600,
            instances: 101,
            mesh_dispatches: 1,
            mesh_groups: 1024,
            indirect: 2,
            indirect_max: 64,
            ..Work::default()
        }
    );
    // Products of u32 counts do not overflow, and sums saturate.
    let big = Work::dispatch([u32::MAX; 3], Some(1024));
    assert_eq!(big.groups, u64::MAX);
    assert_eq!(big.threads, u64::MAX);
    let mut twice = big;
    twice.add(&big);
    assert_eq!((twice.groups, twice.dispatches), (u64::MAX, 2));
}

#[test]
fn gpuprof_export_arm_file_and_after_seconds_parse() {
    assert_eq!(parse_arm_file(""), None);
    assert_eq!(parse_arm_file("\n  \r\n"), None);
    assert_eq!(parse_arm_file("label="), None);
    assert_eq!(
        parse_arm_file("vinewood run 3\nignored"),
        Some("vinewood run 3".to_owned())
    );
    assert_eq!(
        parse_arm_file("\n label= sol pass 2 \r\n"),
        Some("sol pass 2".to_owned())
    );
    assert_eq!(parse_arm_file(&"x".repeat(500)).map(|l| l.len()), Some(200));
    assert_eq!(parse_after("30"), Some(Duration::from_secs(30)));
    assert_eq!(parse_after(" 2.5 "), Some(Duration::from_millis(2500)));
    assert_eq!(parse_after("0"), Some(Duration::ZERO));
    assert_eq!(parse_after("-1"), None);
    assert_eq!(parse_after("NaN"), None);
    assert_eq!(parse_after("inf"), None);
    assert_eq!(parse_after("soon"), None);
}

#[test]
fn gpuprof_export_utc_is_iso_8601() {
    assert_eq!(iso(0), "1970-01-01T00:00:00.000000Z");
    assert_eq!(iso(951_782_400_000_000_000), "2000-02-29T00:00:00.000000Z");
    assert_eq!(
        iso(1_796_927_400_123_456_789),
        "2026-12-10T18:30:00.123456Z"
    );
    assert_eq!(string("a\"b\\c\n\u{1}é"), "\"a\\\"b\\\\c\\n\\u0001é\"");
}

#[test]
fn gpuprof_export_json_with_counters_has_counters_and_meta() {
    use crate::gpuprof::nvperf::{self, Meta};
    let (mut capture, taken) = synthetic();
    // Ranges as the marks name them; the second title stretch had none
    // decoded, the present bracket never had one.
    capture.runs[0].stretches[0].range = Some("L0.0 vs 0011aabb + ps 2233ccdd".to_owned());
    capture.runs[0].stretches[1].range = Some("L0.1 cs 44556677".to_owned());
    let meta = Meta {
        status: "ok".to_owned(),
        sdk_version: Some("2026.4.0 (d3d12 profiler api 0.1.0)".to_owned()),
        chip: Some("GB203".to_owned()),
        metrics: vec![
            "gpu__time_duration.sum".to_owned(),
            "sm__throughput.avg.pct_of_peak_sustained_elapsed".to_owned(),
            "sm__inst_executed.sum".to_owned(),
        ],
        left_out: vec![("prop__throughput.avg.pct_of_peak_sustained_elapsed".to_owned(), "would need 2 passes".to_owned())],
        group: Some((1, 3)),
        passes: 1,
        full_list_passes: Some(42),
        queue: "direct",
        ranges_pushed: 2,
        ..Meta::default()
    };
    let ranges = vec![("L0.0 vs 0011aabb + ps 2233ccdd".to_owned(), vec![81_920.0, 37.25, f64::NAN])];
    nvperf::join(&mut capture, meta, ranges);
    let text = render(&capture, &taken);
    let json = Parser::parse(&text);
    assert_eq!(
        json.keys(),
        [
            "schema",
            "frame",
            "wall_utc",
            "clock",
            "trigger",
            "hz",
            "calibration",
            "lists_missing",
            "marks_dropped",
            "stamps_used",
            "stamps_cap",
            "counters_meta",
            "runs"
        ]
    );
    let meta = json.get("counters_meta");
    assert_eq!(
        meta.keys(),
        [
            "status",
            "sdk_version",
            "chip",
            "metrics",
            "group",
            "metrics_left_out",
            "passes",
            "full_list_passes",
            "queue",
            "isolation",
            "ranges_pushed",
            "ranges_decoded",
            "ranges_dropped",
            "stretches_with_counters",
            "note"
        ]
    );
    assert_eq!(meta.get("status").str(), "ok");
    assert_eq!(meta.get("chip").str(), "GB203");
    assert_eq!(meta.get("metrics").arr().len(), 3);
    assert_eq!(meta.get("metrics_left_out").arr()[0].arr()[1].str(), "would need 2 passes");
    assert_eq!(meta.get("passes").int(), 1);
    assert_eq!(meta.get("full_list_passes").int(), 42);
    let group = meta.get("group");
    assert_eq!(group.keys(), ["index", "of", "metrics"]);
    assert_eq!(group.get("index").int(), 1);
    assert_eq!(group.get("of").int(), 3);
    assert_eq!(group.get("metrics").arr()[0].str(), "gpu__time_duration.sum");
    assert_eq!(group.get("metrics").arr().len(), 3);
    assert_eq!(meta.get("queue").str(), "direct");
    assert_eq!(meta.get("isolation").str(), "range-profiler");
    assert_eq!(meta.get("ranges_pushed").int(), 2);
    assert_eq!(meta.get("ranges_decoded").int(), 1);
    assert_eq!(meta.get("stretches_with_counters").int(), 1);
    assert!(meta.get("note").str().contains("serializes"));

    let runs = json.get("runs").arr();
    let first = &runs[0].get("stretches").arr()[0];
    assert_eq!(*first.keys().last().unwrap(), "counters");
    assert_eq!(first.get("range").str(), "L0.0 vs 0011aabb + ps 2233ccdd");
    let c = first.get("counters");
    assert_eq!(
        c.keys(),
        ["gpu__time_duration.sum", "sm__throughput.avg.pct_of_peak_sustained_elapsed", "sm__inst_executed.sum"]
    );
    assert_eq!(c.get("gpu__time_duration.sum").num(), 81_920.0);
    assert_eq!(c.get("sm__throughput.avg.pct_of_peak_sustained_elapsed").num(), 37.25);
    assert_eq!(c.get("sm__inst_executed.sum"), &Json::Null);
    let second = &runs[0].get("stretches").arr()[1];
    assert_eq!(second.get("range").str(), "L0.1 cs 44556677");
    assert_eq!(second.get("counters"), &Json::Null);
    for run in runs {
        for s in run.get("stretches").arr() {
            assert!(s.get("start").int() <= s.get("end").int());
            s.get("range");
            s.get("counters");
        }
    }
}

#[test]
fn gpuprof_export_every_s_arms_on_schedule_up_to_count() {
    let first = Instant::now();
    let at = |s: u64| first + Duration::from_secs(s);
    let (after, every) = (Duration::from_secs(10), Duration::from_secs(5));
    // Not before the start offset.
    assert!(!every_due(first, at(9), after, every, 3, 0, None));
    assert!(every_due(first, at(10), after, every, 3, 0, None));
    // Then every 5 s after the last taken arm.
    assert!(!every_due(first, at(14), after, every, 3, 1, Some(at(10))));
    assert!(every_due(first, at(15), after, every, 3, 1, Some(at(10))));
    // A refused arm (capture still read) leaves `last`: due again next second.
    assert!(every_due(first, at(16), after, every, 3, 1, Some(at(10))));
    // Capped by the count.
    assert!(!every_due(first, at(100), after, every, 3, 3, Some(at(20))));
    assert!(!every_due(first, at(100), after, every, 0, 0, None));
    assert_eq!(parse_count(" 12 "), Some(12));
    assert_eq!(parse_count("-1"), None);
    assert_eq!(parse_count("lots"), None);
    assert_eq!(Source::Every.label(), "every_s");
}
