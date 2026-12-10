// SPDX-License-Identifier: GPL-3.0-or-later
//! T1 known answers on synthetic tapes: hand-written frames for each rule,
//! and a game-shaped scene (shadow cascades, LUTs, G-buffer, lighting, TAA
//! ping-pong, post, UI, Halton jitter) whose memory is simulated, so output
//! hashes are ground truth.

use framec::fnv::Fnv;
use framec::ir::Ir;
use framec::t1::{self, CUTOFF, CUTOFF_U, KEY, T1, T1Opts};
use framec::tape::{Tape, parse_frame};
use framec::timing::{self, Timing};
use serde_json::{Value, json};
use std::collections::HashMap;

type Span = (u64, u64);

const CB: Span = (0x1000_0000, 0x1000_0100);
const BIG: Span = (0x2000_0000, 0x2010_0000);
const TEX_A: Span = (0x3000_0000, 0x3040_0000);
const TEX_B: Span = (0x3100_0000, 0x3140_0000);
const OUT1: Span = (0x4000_0000, 0x4040_0000);
const OUT2: Span = (0x4100_0000, 0x4140_0000);
const RT: Span = (0x5000_0000, 0x5080_0000);

fn sp(s: &[Span]) -> Value {
    json!(s.iter().map(|x| [x.0, x.1]).collect::<Vec<_>>())
}

/// A dispatch by default; tweak with the builder methods.
#[derive(Clone)]
struct C(serde_json::Map<String, Value>, f64);

fn cmd() -> C {
    let mut m = serde_json::Map::new();
    m.insert("t".into(), json!("cmd"));
    m.insert("k".into(), json!("dispatch"));
    m.insert("p".into(), json!(["cs:a"]));
    m.insert("shape".into(), json!([1, 1, 1]));
    m.insert("rc".into(), json!("0"));
    m.insert("u".into(), json!(false));
    C(m, 1.0)
}

impl C {
    fn set(mut self, k: &str, v: Value) -> C {
        self.0.insert(k.into(), v);
        self
    }
    fn k(self, k: &str) -> C {
        self.set("k", json!(k))
    }
    fn p(self, p: &[&str]) -> C {
        self.set("p", json!(p))
    }
    fn r(self, r: &[Span]) -> C {
        self.set("r", sp(r))
    }
    fn w(self, w: &[Span]) -> C {
        self.set("w", sp(w))
    }
    /// Must overwrite every byte it writes (else the prior content is an input too).
    fn wf(self) -> C {
        let w = self.0.get("w").cloned().unwrap_or(json!([]));
        self.set("wf", w)
    }
    fn rh(self, j: usize, h: &str) -> C {
        self.set("rh", json!([[j, h]]))
    }
    fn oh(self, hs: &[&str]) -> C {
        self.set(
            "oh",
            json!(
                hs.iter()
                    .enumerate()
                    .map(|(i, h)| json!([i, h]))
                    .collect::<Vec<_>>()
            ),
        )
    }
    fn rc(self, rc: &str) -> C {
        self.set("rc", json!(rc))
    }
    fn ms(mut self, ms: f64) -> C {
        self.1 = ms;
        self
    }
}

fn frame(f: u64, cmds: &[C], dirty: &[Span]) -> String {
    let mut lines = vec![
        json!({"t": "frame", "f": f}),
        json!({"t": "dirty", "spans": sp(dirty)}),
        json!({"t": "submit", "q": "direct", "lists": [1], "seq": 0}),
    ];
    let mut t = f * 1_000_000_000;
    for (i, c) in cmds.iter().enumerate() {
        let mut m = c.0.clone();
        let d = (c.1 * 1e6) as u64;
        m.insert("l".into(), json!(1));
        m.insert("i".into(), json!(i));
        m.insert("q".into(), json!("direct"));
        m.insert("ts".into(), json!([t, t + d]));
        t += d;
        lines.push(Value::Object(m));
    }
    lines
        .iter()
        .map(|l| l.to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

fn build(frames: &[String]) -> (Ir, Timing) {
    let mut tape = Tape::default();
    for f in frames {
        tape.frames
            .push(parse_frame(std::io::Cursor::new(f.as_bytes())).unwrap());
    }
    let ir = Ir::build(&tape);
    let t = timing::time(&ir, None);
    (ir, t)
}

fn opts(lags: &[usize]) -> T1Opts {
    T1Opts {
        lags: lags.to_vec(),
        ..Default::default()
    }
}

/// Node id of work cmd `i` in frame `fi`.
fn id(t: &T1, fi: usize, i: usize) -> usize {
    t.cap.work[fi][i]
}

fn mask(t: &T1, mode: usize, x: usize) -> Vec<&'static str> {
    let m = t.lags[&1].mask.as_ref().unwrap()[mode][x];
    (0..t1::CAUSES.len())
        .filter(|c| m & (1 << c) != 0)
        .map(|c| t1::CAUSES[c])
        .collect()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-6, "{a} != {b}");
}

#[test]
fn t1_root_constant_change_is_u_not_p() {
    let fr: Vec<String> = (0..3)
        .map(|f| {
            frame(
                f,
                &[cmd()
                    .r(&[CB])
                    .w(&[OUT1])
                    .wf()
                    .rc(&format!("fc{f}"))
                    .rh(0, "cb")
                    .oh(&["lut"])],
                &[CB],
            )
        })
        .collect();
    let (ir, tm) = build(&fr);
    let t = T1::run(&ir, &tm, opts(&[1]));
    for fi in 1..3 {
        let x = id(&t, fi, 0);
        assert_eq!(t.lags[&1].u[x], 1);
        assert!(!t.lags[&1].ppass(CUTOFF, x));
        assert_eq!(mask(&t, CUTOFF, x), ["root_constants"]);
    }
}

#[test]
fn t1_early_cutoff_makes_consumer_provable() {
    let fr: Vec<String> = (0..3)
        .map(|f| {
            frame(
                f,
                &[
                    cmd()
                        .p(&["cs:prod"])
                        .r(&[CB])
                        .w(&[OUT1])
                        .wf()
                        .rh(0, &format!("cb{f}"))
                        .oh(&["same"]),
                    cmd()
                        .p(&["cs:cons"])
                        .r(&[OUT1])
                        .w(&[OUT2])
                        .wf()
                        .oh(&["o2"])
                        .ms(2.0),
                ],
                &[CB],
            )
        })
        .collect();
    let (ir, tm) = build(&fr);
    let t = T1::run(&ir, &tm, opts(&[1]));
    let (p, c) = (id(&t, 2, 0), id(&t, 2, 1));
    assert_eq!(mask(&t, KEY, p), ["cbv_bytes"]);
    assert_eq!(mask(&t, KEY, c), ["card_input"]);
    assert!(t.lags[&1].p(CUTOFF, c));
    let s = t.sums(2, 1);
    close(s.u, 3.0);
    close(s.p[KEY], 0.0);
    close(s.p[CUTOFF], 2.0);
    close(s.gap["cbv_bytes"], 1.0);
}

#[test]
fn t1_unknown_access_lever() {
    let fr: Vec<String> = (0..2)
        .map(|f| {
            frame(
                f,
                &[cmd()
                    .r(&[TEX_A])
                    .w(&[OUT1])
                    .wf()
                    .set("u", json!(true))
                    .oh(&["x"])],
                &[],
            )
        })
        .collect();
    let (ir, tm) = build(&fr);
    let t = T1::run(&ir, &tm, opts(&[1]));
    let x = id(&t, 1, 0);
    assert_eq!(t.lags[&1].u[x], 1);
    assert_eq!(mask(&t, CUTOFF, x), ["reads_unknown"]);
    assert!(t.lags[&1].p(CUTOFF_U, x));
    // a changed output keeps it unresolved
    let fr: Vec<String> = (0..2)
        .map(|f| {
            frame(
                f,
                &[cmd()
                    .r(&[TEX_A])
                    .w(&[OUT1])
                    .wf()
                    .set("u", json!(true))
                    .oh(&[&format!("x{f}")])],
                &[],
            )
        })
        .collect();
    let (ir, tm) = build(&fr);
    let t = T1::run(&ir, &tm, opts(&[1]));
    assert!(!t.lags[&1].p(CUTOFF_U, id(&t, 1, 0)));
}

#[test]
fn t1_unknown_access_between_blocks_old_bytes() {
    // an unknown-access cmd runs before the reader each frame and may write anything
    let mk = |f: u64, uw: Span, uo: &str, rd: Span| {
        frame(
            f,
            &[
                cmd().p(&["cs:u"]).w(&[uw]).set("u", json!(true)).oh(&[uo]),
                cmd().p(&["cs:r"]).r(&[rd]).w(&[OUT1]).wf().oh(&["r"]),
            ],
            &[],
        )
    };
    // reads bytes the unknown cmd does not declare: blocked unless resolved
    let (ir, tm) = build(&[mk(0, OUT2, "a", TEX_B), mk(1, OUT2, "b", TEX_B)]);
    let t = T1::run(&ir, &tm, opts(&[1]));
    let r = id(&t, 1, 1);
    assert_eq!(mask(&t, CUTOFF, r), ["reads_unknown"]);
    assert!(
        t.lags[&1].p(CUTOFF_U, r),
        "resolved = declared writes taken as exact"
    );
    // reads bytes it declares and changes: never provable
    let (ir, tm) = build(&[mk(0, TEX_A, "a", TEX_A), mk(1, TEX_A, "b", TEX_A)]);
    let t = T1::run(&ir, &tm, opts(&[1]));
    assert!(
        [KEY, CUTOFF, CUTOFF_U]
            .iter()
            .all(|&m| !t.lags[&1].p(m, id(&t, 1, 1)))
    );
    // declares and leaves equal: early cutoff through it
    let (ir, tm) = build(&[mk(0, TEX_A, "a", TEX_A), mk(1, TEX_A, "a", TEX_A)]);
    let t = T1::run(&ir, &tm, opts(&[1]));
    assert!(t.lags[&1].p(CUTOFF, id(&t, 1, 1)));
}

#[test]
fn t1_inserted_draw_keeps_neighbours_aligned() {
    let draws = |extra: bool| {
        let mut v: Vec<C> = (0..6)
            .map(|j| {
                cmd()
                    .k("draw")
                    .p(&["vs:a", "ps:a"])
                    .r(&[CB])
                    .w(&[RT])
                    .set("rt", sp(&[RT]))
                    .set("shape", json!({"vtx": 100 + j}))
            })
            .collect();
        if extra {
            v.insert(
                3,
                cmd()
                    .k("draw")
                    .p(&["vs:p", "ps:p"])
                    .r(&[CB])
                    .w(&[RT])
                    .set("rt", sp(&[RT]))
                    .set("shape", json!({"vtx": 6})),
            );
        }
        v
    };
    let (ir, tm) = build(&[
        frame(0, &draws(false), &[]),
        frame(1, &draws(true), &[]),
        frame(2, &draws(false), &[]),
    ]);
    let t = T1::run(&ir, &tm, opts(&[1]));
    assert_eq!(
        t.cap.aligns[&(1, 1)],
        [Some(0), Some(1), Some(2), None, Some(3), Some(4), Some(5)]
    );
    assert_eq!(
        t.cap.aligns[&(2, 1)],
        [Some(0), Some(1), Some(2), Some(4), Some(5), Some(6)]
    );
    let q = &t.cap.quality[&(1, 1)];
    assert_eq!(
        (
            q.nodes - q.matched,
            q.prev_nodes - q.matched,
            q.unmatched_runs
        ),
        (1, 0, 1)
    );
}

#[test]
fn t1_repeated_tokens_align_by_exact_key_first() {
    let mk = |f: u64, rcs: &[&str]| {
        frame(
            f,
            &rcs.iter()
                .map(|rc| cmd().rc(rc).w(&[OUT1]))
                .collect::<Vec<_>>(),
            &[],
        )
    };
    let (ir, tm) = build(&[mk(0, &["a", "b", "c", "d"]), mk(1, &["b", "c", "d"])]);
    let t = T1::run(&ir, &tm, opts(&[1]));
    assert_eq!(t.cap.aligns[&(1, 1)], [Some(1), Some(2), Some(3)]);
}

#[test]
fn t1_pingpong_texture_provable_at_lag2_only() {
    let fr: Vec<String> = (0..4)
        .map(|f| {
            frame(
                f,
                &[cmd()
                    .r(&[if f % 2 == 1 { TEX_A } else { TEX_B }])
                    .w(&[OUT1])
                    .wf()
                    .oh(&["o"])],
                &[],
            )
        })
        .collect();
    let (ir, tm) = build(&fr);
    let t = T1::run(&ir, &tm, opts(&[1, 2]));
    let x = id(&t, 3, 0);
    assert_eq!(mask(&t, CUTOFF, x), ["cpu_moved"]);
    assert!(t.lags[&2].p(CUTOFF, x));
    let r = t.lagset_row("2", &[1, 2]).unwrap();
    close(r.num("P_cutoff"), 1.0);
    close(
        r.num("retained_MiB_max"),
        2.0 * (OUT1.1 - OUT1.0) as f64 / (1 << 20) as f64,
    );
}

#[test]
fn t1_pingpong_target_aligns_by_role() {
    let fr: Vec<String> = (0..4)
        .map(|f| {
            let (src, dst) = if f % 2 == 1 {
                (OUT1, OUT2)
            } else {
                (OUT2, OUT1)
            };
            frame(
                f,
                &[cmd().p(&["cs:taa"]).r(&[src]).w(&[dst]).wf().oh(&["h"])],
                &[],
            )
        })
        .collect();
    let (ir, tm) = build(&fr);
    let t = T1::run(&ir, &tm, opts(&[1, 2]));
    assert_eq!(t.lags[&1].u[id(&t, 2, 0)], 1);
    assert!(t.lags[&1].p(CUTOFF, id(&t, 3, 0)));
    assert!(t.lags[&2].p(CUTOFF, id(&t, 3, 0)));
    assert!(!t.lags[&1].p(KEY, id(&t, 3, 0)));
}

#[test]
fn t1_dirty_journal_vs_read_hash() {
    let fr: Vec<String> = (0..2)
        .map(|f| {
            frame(
                f,
                &[
                    cmd().p(&["cs:big"]).r(&[BIG]).w(&[OUT1]).wf().oh(&["o"]),
                    cmd()
                        .p(&["cs:cb"])
                        .r(&[CB])
                        .w(&[OUT2])
                        .wf()
                        .rh(0, "same")
                        .oh(&["o2"]),
                ],
                &[BIG, CB],
            )
        })
        .collect();
    let (ir, tm) = build(&fr);
    let t = T1::run(&ir, &tm, opts(&[1]));
    assert_eq!(mask(&t, CUTOFF, id(&t, 1, 0)), ["cpu_written"]);
    assert!(t.lags[&1].p(CUTOFF, id(&t, 1, 1)));
    let fr: Vec<String> = (0..2)
        .map(|f| frame(f, &[cmd().r(&[BIG]).w(&[OUT1]).wf().oh(&["o"])], &[]))
        .collect();
    let (ir, tm) = build(&fr);
    let t = T1::run(&ir, &tm, opts(&[1]));
    assert!(t.lags[&1].p(KEY, id(&t, 1, 0)));
}

#[test]
fn t1_may_write_prior_content_is_an_input() {
    // a draw that may write RT without reading it: its prior content (left by a cmd whose
    // output changes) must count, else a partial draw could fake equality
    let mk = |f: u64| {
        frame(
            f,
            &[
                cmd()
                    .p(&["cs:fill"])
                    .w(&[RT])
                    .rh(0, "x")
                    .oh(&[&format!("fill{f}")]),
                cmd()
                    .k("draw")
                    .p(&["vs", "ps"])
                    .r(&[CB])
                    .rh(0, "c")
                    .w(&[RT])
                    .set("rt", sp(&[RT]))
                    .oh(&[&format!("d{f}")]),
            ],
            &[],
        )
    };
    let (ir, tm) = build(&[mk(0), mk(1)]);
    let t = T1::run(&ir, &tm, opts(&[1]));
    let d = id(&t, 1, 1);
    assert!(!t.lags[&1].p(CUTOFF, d));
    assert!(mask(&t, CUTOFF, d).contains(&"card_input"));
}

#[test]
fn t1_self_read_write_needs_cutoff() {
    let fr: Vec<String> = (0..4)
        .map(|f| {
            frame(
                f,
                &[cmd().r(&[CB, OUT1]).w(&[OUT1]).rh(0, "c").oh(&["s"])],
                &[],
            )
        })
        .collect();
    let (ir, tm) = build(&fr);
    let t = T1::run(&ir, &tm, opts(&[1]));
    assert!((1..4).all(|fi| !t.lags[&1].p(KEY, id(&t, fi, 0))));
    assert!(
        !t.lags[&1].p(CUTOFF, id(&t, 1, 0)),
        "frame 0's own input predates the capture"
    );
    assert!((2..4).all(|fi| t.lags[&1].p(CUTOFF, id(&t, fi, 0))));
}

#[test]
fn t1_pass_end_hash_and_cut() {
    let draws = |f: u64| {
        let mut v: Vec<C> = (0..3)
            .map(|j| {
                cmd()
                    .k("draw")
                    .p(&["vs", "ps"])
                    .r(&[CB])
                    .rh(0, "c")
                    .w(&[RT])
                    .set("rt", sp(&[RT]))
                    .set("shape", json!({"vtx": j}))
            })
            .collect();
        v[2] = v[2]
            .clone()
            .set("oh", json!([[0, "h", [0, 0]]]))
            .set("oh_at", json!("pass_end"));
        let _ = f;
        v
    };
    let (ir, tm) = build(&[frame(0, &draws(0), &[]), frame(1, &draws(1), &[])]);
    let t = T1::run(&ir, &tm, opts(&[1]));
    assert!((0..3).all(|j| t.lags[&1].u[id(&t, 1, j)] == 1));
    assert_eq!(t.lags[&1].uexec[id(&t, 1, 0)], -1);
    let fr: Vec<String> = (0..2)
        .map(|f| {
            frame(
                f,
                &[cmd().w(&[OUT1]).oh(&["x"]).set("oh_cut", json!([0]))],
                &[],
            )
        })
        .collect();
    let (ir, tm) = build(&fr);
    let t = T1::run(&ir, &tm, opts(&[1]));
    assert_eq!(t.lags[&1].u[id(&t, 1, 0)], -1);
}

#[test]
fn t1_in_place_vs_restore() {
    let mk = |f: u64, same: bool| {
        let tag = if same {
            "c".to_string()
        } else {
            format!("c{f}")
        };
        let d = if same {
            "d".to_string()
        } else {
            format!("d{f}")
        };
        frame(
            f,
            &[
                cmd()
                    .k("clear_rtv")
                    .p(&[])
                    .w(&[RT])
                    .set("shape", Value::Null)
                    .oh(&["c"]),
                cmd()
                    .k("draw")
                    .p(&["vs", "ps"])
                    .r(&[CB, RT])
                    .w(&[RT])
                    .set("rt", sp(&[RT]))
                    .rh(0, &tag)
                    .oh(&[&d]),
            ],
            &[CB],
        )
    };
    let (ir, tm) = build(&[mk(0, false), mk(1, false)]);
    let t = T1::run(&ir, &tm, opts(&[1]));
    let ip = t.in_place(1);
    assert_eq!(ip.len(), 1);
    assert_eq!(ip.values().next(), Some(&false));
    let (ir, tm) = build(&[mk(0, true), mk(1, true)]);
    let t = T1::run(&ir, &tm, opts(&[1]));
    assert!(t.in_place(1).values().all(|&v| v));
}

#[test]
fn t1_tile_lever() {
    let fr: Vec<String> = (0..3)
        .map(|f| {
            frame(
                f,
                &[cmd()
                    .r(&[CB])
                    .rh(0, &format!("c{f}"))
                    .w(&[OUT1])
                    .oh(&[&format!("x{f}")])
                    .set("oht", json!([[0, 64, ["a", "b", "c", format!("d{f}")]]]))
                    .ms(4.0)],
                &[CB],
            )
        })
        .collect();
    let (ir, tm) = build(&fr);
    let t = T1::run(&ir, &tm, opts(&[1]));
    let (red, gpu, _, _) = t.tile_row().unwrap();
    close(red, 3.0);
    close(gpu, 4.0);
}

// ---------- game-shaped scene ----------

const W: u64 = 1920;
const H: u64 = 1088;

fn hx(parts: &[&str]) -> String {
    let mut f = Fnv::new();
    for p in parts {
        f.str(p);
        f.u64(0xff);
    }
    format!("{:016x}", f.finish())
}

fn halton(mut i: u64, b: u64) -> f64 {
    let (mut f, mut r) = (1.0, 0.0);
    while i > 0 {
        f /= b as f64;
        r += f * (i % b) as f64;
        i /= b;
    }
    r
}

#[derive(Clone, Copy, PartialEq)]
enum Scene {
    Still,
    Walk,
}

struct Game {
    scene: Scene,
    jitter: bool,
    period: u64,
    n_obj: usize,
    particles: bool,
    car: bool,
    probe_unknown: bool,
    dims: bool,
    mem: HashMap<Span, String>,
    next: u64,
    cb_view: Span,
    cb_pos: Span,
    cb_sun: Span,
    cb_ui: Span,
    cb_casc: Vec<Span>,
    cb_obj: Vec<Span>,
    vb: Vec<Span>,
    instances: Span,
    static_tex: Span,
    trans: Span,
    sky: Span,
    probes: Span,
    visible: Span,
    shadow: Vec<Span>,
    depth: Span,
    gb: Vec<Span>,
    light: Span,
    hist: Vec<Span>,
    bloom: Vec<Span>,
    ldr: Span,
    ui: Span,
    bb: Span,
}

struct Truth(HashMap<(u64, usize), Vec<String>>);

impl Game {
    fn new(scene: Scene, jitter: bool, period: u64) -> Game {
        let mut g = Game {
            scene,
            jitter,
            period,
            n_obj: 24,
            particles: true,
            car: true,
            probe_unknown: true,
            dims: true,
            mem: HashMap::new(),
            next: 1 << 32,
            cb_view: (0, 0),
            cb_pos: (0, 0),
            cb_sun: (0, 0),
            cb_ui: (0, 0),
            cb_casc: vec![],
            cb_obj: vec![],
            vb: vec![],
            instances: (0, 0),
            static_tex: (0, 0),
            trans: (0, 0),
            sky: (0, 0),
            probes: (0, 0),
            visible: (0, 0),
            shadow: vec![],
            depth: (0, 0),
            gb: vec![],
            light: (0, 0),
            hist: vec![],
            bloom: vec![],
            ldr: (0, 0),
            ui: (0, 0),
            bb: (0, 0),
        };
        g.cb_view = g.alloc(256);
        g.cb_pos = g.alloc(256);
        g.cb_sun = g.alloc(256);
        g.cb_ui = g.alloc(256);
        g.cb_casc = (0..4).map(|_| g.alloc(256)).collect();
        g.cb_obj = (0..=g.n_obj).map(|_| g.alloc(256)).collect();
        g.vb = (0..=g.n_obj).map(|_| g.alloc(256 << 10)).collect();
        g.instances = g.alloc(1 << 20);
        g.static_tex = g.alloc(4 << 20);
        g.trans = g.alloc(256 * 64 * 8);
        g.sky = g.alloc(192 * 108 * 8);
        g.probes = g.alloc(2 << 20);
        g.visible = g.alloc(64 << 10);
        g.shadow = (0..4).map(|_| g.alloc(2048 * 2048 * 4)).collect();
        g.depth = g.alloc(W * H * 4);
        g.gb = (0..3).map(|_| g.alloc(W * H * 4)).collect();
        g.light = g.alloc(W * H * 8);
        g.hist = (0..2).map(|_| g.alloc(W * H * 8)).collect();
        g.bloom = (1..=3).map(|i| g.alloc((W >> i) * (H >> i) * 8)).collect();
        g.ldr = g.alloc(W * H * 4);
        g.ui = g.alloc(W * H * 4);
        g.bb = g.alloc(W * H * 4);
        g
    }

    fn alloc(&mut self, size: u64) -> Span {
        let s = self.next;
        self.next += (size + 0xffff) & !0xffff;
        self.mem
            .insert((s, s + size), hx(&["init", &s.to_string()]));
        (s, s + size)
    }

    fn is_cpu(&self, s: Span) -> bool {
        [self.cb_view, self.cb_pos, self.cb_sun, self.cb_ui].contains(&s)
            || self.cb_casc.contains(&s)
            || self.cb_obj.contains(&s)
    }

    fn dim(&self, s: Span) -> Value {
        if self.shadow.contains(&s) {
            return json!([2048, 2048, 1, "40"]);
        }
        if s == self.trans {
            return json!([256, 64, 1, "10"]);
        }
        if s == self.sky {
            return json!([192, 108, 1, "10"]);
        }
        if let Some(i) = self.bloom.iter().position(|&b| b == s) {
            return json!([W >> (i + 1), H >> (i + 1), 1, "10"]);
        }
        json!([W, H, 1, "28"])
    }

    /// Simulates frame f: (tape text, truth outputs per (list, i)).
    fn frame(&mut self, f: u64, truth: &mut Truth) -> String {
        let pos = match self.scene {
            Scene::Still => 0.0,
            Scene::Walk => f as f64 * 0.05,
        };
        let (jx, jy) = if self.jitter {
            let i = f % self.period + 1;
            (halton(i, 2) - 0.5, halton(i, 3) - 0.5)
        } else {
            (0.0, 0.0)
        };
        let car = if self.car {
            10.0 + f as f64 * 0.3
        } else {
            10.0
        };
        let mut dirty = Vec::new();
        let mut cpu = |mem: &mut HashMap<Span, String>, s: Span, v: String| {
            mem.insert(s, hx(&["cpu", &v]));
            dirty.push(s);
        };
        cpu(&mut self.mem, self.cb_view, format!("view {pos} {jx} {jy}"));
        cpu(&mut self.mem, self.cb_pos, format!("pos {pos}"));
        cpu(&mut self.mem, self.cb_sun, "sun".into());
        cpu(&mut self.mem, self.cb_ui, "ui".into());
        for i in 0..4 {
            let g = 2.0 * 4f64.powi(i as i32);
            cpu(
                &mut self.mem,
                self.cb_casc[i],
                format!("casc {i} {}", (pos / g).floor()),
            );
        }
        for o in 0..self.n_obj {
            cpu(&mut self.mem, self.cb_obj[o], format!("obj {o}"));
        }
        cpu(&mut self.mem, self.cb_obj[self.n_obj], format!("car {car}"));
        cpu(&mut self.mem, self.instances, "instances".into());
        let mut lines = vec![
            json!({"t": "frame", "f": f}),
            json!({"t": "dirty", "spans": sp(&dirty)}),
        ];
        let mut lists: [Vec<Value>; 2] = [Vec::new(), Vec::new()];
        let mut clock = [f * 1_000_000_000, f * 1_000_000_000 + 500_000_000];
        struct Spec<'a> {
            l: usize,
            k: &'a str,
            p: &'a [&'a str],
            reads: Vec<Span>,
            writes: Vec<Span>,
            ms: f64,
            rc: Option<String>,
            uses_rc: bool,
            true_reads: Option<Vec<Span>>,
            rt: Vec<Span>,
            ds: Option<Span>,
            u: bool,
            rmw: bool,
            hashed: bool,
            shape: Value,
            wd: bool,
        }
        let mut emit = |g: &mut Game, s: Spec| {
            let tr = s.true_reads.clone().unwrap_or(s.reads.clone());
            let mut ins: Vec<String> = tr.iter().map(|r| g.mem[r].clone()).collect();
            let mut reads = s.reads.clone();
            if s.rmw {
                ins.extend(s.writes.iter().map(|w| g.mem[w].clone()));
                for w in &s.writes {
                    if !reads.contains(w) {
                        reads.push(*w);
                    }
                }
            }
            let ins_s = ins.join(",");
            let rc = s.rc.clone().unwrap_or("0".into());
            let mut out = Vec::new();
            for (wi, w) in s.writes.iter().enumerate() {
                let h = hx(&[
                    &s.p.join("+"),
                    s.k,
                    if s.uses_rc { &rc } else { "" },
                    &ins_s,
                    &wi.to_string(),
                ]);
                g.mem.insert(*w, h.clone());
                out.push(h);
            }
            let i = lists[s.l].len();
            let d = (s.ms * 1e6).round() as u64;
            let mut o = json!({"t": "cmd", "l": 100 + s.l, "i": i, "q": if s.l == 0 { "compute" } else { "direct" }, "k": s.k, "src": "title",
                "p": s.p, "r": sp(&reads), "w": sp(&s.writes), "u": s.u, "rc": rc, "shape": s.shape, "ts": [clock[s.l], clock[s.l] + d]});
            clock[s.l] += d;
            let m = o.as_object_mut().unwrap();
            if !s.rt.is_empty() {
                m.insert("rt".into(), sp(&s.rt));
            }
            if let Some(ds) = s.ds {
                m.insert("ds".into(), json!([ds.0, ds.1]));
            }
            let rh: Vec<Value> = reads
                .iter()
                .enumerate()
                .filter(|(_, r)| r.1 - r.0 <= 65536 && g.is_cpu(**r))
                .map(|(j, r)| json!([j, g.mem[r]]))
                .collect();
            if !rh.is_empty() {
                m.insert("rh".into(), json!(rh));
            }
            if g.dims {
                if !s.rt.is_empty() {
                    m.insert(
                        "rtd".into(),
                        json!(s.rt.iter().map(|r| g.dim(*r)).collect::<Vec<_>>()),
                    );
                }
                if let Some(ds) = s.ds {
                    let d = g.dim(ds);
                    m.insert("dsd".into(), json!([d[0], d[1], "40"]));
                }
                if s.wd {
                    m.insert(
                        "wd".into(),
                        json!(
                            s.writes
                                .iter()
                                .enumerate()
                                .map(|(wi, w)| {
                                    let d = g.dim(*w);
                                    json!([wi, d[0], d[1], d[2], d[3]])
                                })
                                .collect::<Vec<_>>()
                        ),
                    );
                }
            }
            if s.hashed {
                m.insert(
                    "oh".into(),
                    json!(
                        out.iter()
                            .enumerate()
                            .map(|(wi, h)| json!([wi, h]))
                            .collect::<Vec<_>>()
                    ),
                );
                m.insert(
                    "oh_at".into(),
                    json!(if s.k.starts_with("draw") {
                        "pass_end"
                    } else {
                        "cmd"
                    }),
                );
            }
            truth.0.insert(
                (f, lists[s.l].len() + if s.l == 1 { 1_000_000 } else { 0 }),
                out,
            );
            lists[s.l].push(o);
        };
        let sp0 = |l: usize,
                   k: &'static str,
                   p: &'static [&'static str],
                   reads: Vec<Span>,
                   writes: Vec<Span>,
                   ms: f64| Spec {
            l,
            k,
            p,
            reads,
            writes,
            ms,
            rc: None,
            uses_rc: false,
            true_reads: None,
            rt: vec![],
            ds: None,
            u: false,
            rmw: false,
            hashed: true,
            shape: json!([1, 1, 1]),
            wd: false,
        };
        let (trans, sky, probes, visible, sun, cpos, tex, inst, view) = (
            self.trans,
            self.sky,
            self.probes,
            self.visible,
            self.cb_sun,
            self.cb_pos,
            self.static_tex,
            self.instances,
            self.cb_view,
        );
        emit(
            self,
            Spec {
                rc: Some(hx(&["fc", &f.to_string()])),
                wd: true,
                ..sp0(0, "dispatch", &["cs:trans"], vec![sun], vec![trans], 0.10)
            },
        );
        emit(
            self,
            Spec {
                wd: true,
                ..sp0(
                    0,
                    "dispatch",
                    &["cs:skyview"],
                    vec![cpos, trans],
                    vec![sky],
                    0.20,
                )
            },
        );
        emit(
            self,
            Spec {
                u: self.probe_unknown,
                ..sp0(0, "dispatch", &["cs:probes"], vec![tex], vec![probes], 0.50)
            },
        );
        emit(
            self,
            Spec {
                true_reads: Some(vec![inst, cpos]),
                ..sp0(
                    0,
                    "dispatch",
                    &["cs:cull"],
                    vec![inst, view],
                    vec![visible],
                    0.30,
                )
            },
        );
        for c in 0..4 {
            let sm = self.shadow[c];
            emit(
                self,
                Spec {
                    wd: true,
                    shape: Value::Null,
                    ..sp0(1, "clear_dsv", &[], vec![], vec![sm], 0.02)
                },
            );
            let objs: Vec<usize> = (0..self.n_obj)
                .chain(if c < 2 { Some(self.n_obj) } else { None })
                .collect();
            for (j, &o) in objs.iter().enumerate() {
                let (cc, co, vb) = (self.cb_casc[c], self.cb_obj[o], self.vb[o]);
                emit(
                    self,
                    Spec {
                        ds: Some(sm),
                        rmw: true,
                        hashed: j + 1 == objs.len(),
                        shape: json!({"idx": 3000 + o, "inst": 1}),
                        true_reads: Some(vec![cc, co, vb]),
                        ..sp0(
                            1,
                            "draw_indexed",
                            &["vs:shadow", "ps:none"],
                            vec![cc, co, vb, visible],
                            vec![sm],
                            0.02,
                        )
                    },
                );
            }
        }
        let depth = self.depth;
        emit(
            self,
            Spec {
                wd: true,
                shape: Value::Null,
                ..sp0(1, "clear_dsv", &[], vec![], vec![depth], 0.03)
            },
        );
        for g in self.gb.clone() {
            emit(
                self,
                Spec {
                    wd: true,
                    shape: Value::Null,
                    ..sp0(1, "clear_rtv", &[], vec![], vec![g], 0.02)
                },
            );
        }
        let n_part = if self.particles { (f * 7) % 3 } else { 0 } as usize;
        let mut draws: Vec<(bool, usize)> = (0..=self.n_obj).map(|o| (true, o)).collect();
        if n_part > 0 {
            let at = 1 + (f as usize * 5) % (draws.len() - 1);
            for q in 0..n_part {
                draws.insert(at + q, (false, q));
            }
        }
        let gbw: Vec<Span> = self.gb.iter().copied().chain(Some(depth)).collect();
        for (j, &(obj, o)) in draws.iter().enumerate() {
            let last = j + 1 == draws.len();
            let base = Spec {
                rt: self.gb.clone(),
                ds: Some(depth),
                rmw: true,
                hashed: last,
                ..sp0(
                    1,
                    "draw_indexed",
                    &["vs:gbuf", "ps:gbuf"],
                    vec![],
                    gbw.clone(),
                    0.03,
                )
            };
            if obj {
                let (co, vb) = (self.cb_obj[o], self.vb[o]);
                emit(
                    self,
                    Spec {
                        reads: vec![view, co, vb, tex],
                        shape: json!({"idx": 3000 + o, "inst": 1}),
                        ..base
                    },
                );
            } else {
                emit(
                    self,
                    Spec {
                        k: "draw",
                        p: &["vs:part", "ps:part"],
                        reads: vec![view],
                        ms: 0.01,
                        rc: Some(hx(&["part", &f.to_string(), &o.to_string()])),
                        uses_rc: true,
                        shape: json!({"vtx": 6, "inst": 40}),
                        ..base
                    },
                );
            }
        }
        let light = self.light;
        let mut lr: Vec<Span> = self.gb.clone();
        lr.push(depth);
        lr.extend(self.shadow.iter().copied());
        lr.extend([sky, view, probes]);
        emit(
            self,
            Spec {
                rt: vec![light],
                shape: json!({"vtx": 3, "inst": 1}),
                ..sp0(1, "draw", &["vs:fs", "ps:light"], lr, vec![light], 1.20)
            },
        );
        let (src, dst) = (
            self.hist[((f + 1) % 2) as usize],
            self.hist[(f % 2) as usize],
        );
        emit(
            self,
            Spec {
                wd: true,
                ..sp0(
                    1,
                    "dispatch",
                    &["cs:taa"],
                    vec![light, src, view],
                    vec![dst],
                    0.40,
                )
            },
        );
        let mut prev = dst;
        for (i, b) in self.bloom.clone().into_iter().enumerate() {
            emit(
                self,
                Spec {
                    rt: vec![b],
                    shape: json!({"vtx": 3, "inst": 1}),
                    ..sp0(
                        1,
                        "draw",
                        &["vs:fs", "ps:down"],
                        vec![prev],
                        vec![b],
                        0.08 / (i + 1) as f64,
                    )
                },
            );
            prev = b;
        }
        let (ldr, ui, bb, cbui) = (self.ldr, self.ui, self.bb, self.cb_ui);
        let mut tr = vec![dst];
        tr.extend(self.bloom.iter().copied());
        emit(
            self,
            Spec {
                rt: vec![ldr],
                shape: json!({"vtx": 3, "inst": 1}),
                ..sp0(1, "draw", &["vs:fs", "ps:tonemap"], tr, vec![ldr], 0.25)
            },
        );
        emit(
            self,
            Spec {
                wd: true,
                shape: Value::Null,
                ..sp0(1, "clear_rtv", &[], vec![], vec![ui], 0.01)
            },
        );
        emit(
            self,
            Spec {
                rt: vec![ui],
                rmw: true,
                shape: json!({"vtx": 600, "inst": 1}),
                ..sp0(
                    1,
                    "draw",
                    &["vs:ui", "ps:ui"],
                    vec![cbui, tex],
                    vec![ui],
                    0.05,
                )
            },
        );
        emit(
            self,
            Spec {
                rt: vec![bb],
                shape: json!({"vtx": 3, "inst": 1}),
                ..sp0(
                    1,
                    "draw",
                    &["vs:fs", "ps:comp"],
                    vec![ldr, ui],
                    vec![bb],
                    0.10,
                )
            },
        );
        lines.push(json!({"t": "submit", "q": "compute", "lists": [100], "seq": 0}));
        lines.push(json!({"t": "submit", "q": "direct", "lists": [101], "seq": 1}));
        for l in &lists {
            lines.extend(l.iter().cloned());
        }
        lines
            .iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn game(mut g: Game, frames: u64) -> (Vec<String>, Truth) {
    let mut truth = Truth(HashMap::new());
    let fr = (0..frames).map(|f| g.frame(f, &mut truth)).collect();
    (fr, truth)
}

fn cat_rows(t: &T1, set: &[usize]) -> HashMap<String, t1::out::Row> {
    t.by_category(set)
        .into_iter()
        .map(|r| (r.get("category").unwrap().to_string(), r))
        .collect()
}

#[test]
fn t1_game_jitter_period_memo() {
    let mut g = Game::new(Scene::Still, true, 4);
    g.particles = false;
    g.car = false;
    let (fr, _) = game(g, 12);
    let (ir, tm) = build(&fr);
    let t = T1::run(
        &ir,
        &tm,
        T1Opts {
            lags: vec![1, 2, 3, 4],
            period: Some(4),
            screen: Some((W, H)),
            ..Default::default()
        },
    );
    let c1 = cat_rows(&t, &[1]);
    let c4 = cat_rows(&t, &[1, 2, 3, 4]);
    close(c1["g-buffer"].num("U"), 0.0);
    close(c4["g-buffer"].num("U_best"), c4["g-buffer"].num("gpu_ms"));
    close(c4["g-buffer"].num("P_cutoff_best"), 0.0); // the unknown-access probe dispatch blocks proofs after it
    close(c1["shadow"].num("P_cutoff_u"), c1["shadow"].num("gpu_ms"));
    close(c1["shadow"].num("P_key"), 0.0);
    // once past the first frames (self-dependent may-write chains need hashed history), the 4-entry
    // memo brings back the 25 G-buffer draws and the lighting pass
    close(
        t.sums(11, 4).p[CUTOFF_U] - t.sums(11, 1).p[CUTOFF_U],
        25.0 * 0.03 + 1.2,
    );
    let one = t.lagset_row("1", &[1]).unwrap();
    let four = t.lagset_row("4", &[1, 2, 3, 4]).unwrap();
    assert!(four.num("P_cutoff_u") > one.num("P_cutoff_u") + 1.5);
    assert!(four.num("retained_MiB_max_u") > 0.0);
}

#[test]
fn t1_game_known_reads_make_everything_provable_that_is_redundant() {
    let mut g = Game::new(Scene::Still, false, 4);
    g.particles = false;
    g.car = false;
    g.probe_unknown = false;
    let (fr, _) = game(g, 4);
    let (ir, tm) = build(&fr);
    let t = T1::run(
        &ir,
        &tm,
        T1Opts {
            lags: vec![1],
            screen: Some((W, H)),
            ..Default::default()
        },
    );
    let s = t.sums(3, 1);
    // U - P cutoff = transmittance LUT (unused frame counter in rc) + culling (jittered view CB declared, not used)
    // + TAA chain (accumulates: not U) => only rc and the CPU view block stand between U and P
    close(s.u - s.p[CUTOFF], 0.10 + 0.30);
    // culling reads the 1 MiB instance buffer the CPU rewrites (same bytes, no read hash)
    assert_eq!(
        s.gap.keys().copied().collect::<Vec<_>>(),
        ["cpu_written", "root_constants"]
    );
}

#[test]
fn t1_game_u_matches_truth_and_p_is_sound() {
    for (scene, jitter) in [
        (Scene::Still, true),
        (Scene::Walk, true),
        (Scene::Still, false),
    ] {
        for probe_unknown in [true, false] {
            let mut g = Game::new(scene, jitter, 4);
            g.probe_unknown = probe_unknown;
            let (fr, truth) = game(g, 8);
            let (ir, tm) = build(&fr);
            let t = T1::run(
                &ir,
                &tm,
                T1Opts {
                    lags: vec![1, 2, 4],
                    ..Default::default()
                },
            );
            for (&k, lag) in &t.lags {
                for fi in k..8 {
                    for &x in &t.cap.work[fi] {
                        let nd = &ir.nodes[x];
                        for m in [KEY, CUTOFF, CUTOFF_U] {
                            if lag.p(m, x) {
                                assert_ne!(
                                    lag.uexec[x], 0,
                                    "provable but changed: k{k} f{fi} {:?}",
                                    nd.progs
                                );
                            }
                            if lag.ppass(m, x) {
                                assert_eq!(
                                    lag.u[x], 1,
                                    "provable pass not U: k{k} f{fi} {:?}",
                                    nd.progs
                                );
                            }
                        }
                        if !nd.oh.is_empty() {
                            if let Some(y) = t.cap.partner(x, k) {
                                let ny = &ir.nodes[y];
                                let key = |n: &framec::ir::Node| {
                                    (
                                        ir.frames[n.frame].f,
                                        n.i as usize + if n.list == 101 { 1_000_000 } else { 0 },
                                    )
                                };
                                let same = truth.0[&key(nd)] == truth.0[&key(ny)];
                                assert_eq!(
                                    lag.uexec[x], same as i8,
                                    "U vs truth k{k} f{fi} {:?}",
                                    nd.progs
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn t1_game_walk_gap_causes() {
    let mut g = Game::new(Scene::Walk, true, 4);
    g.probe_unknown = false;
    let (fr, _) = game(g, 6);
    let (ir, tm) = build(&fr);
    let t = T1::run(
        &ir,
        &tm,
        T1Opts {
            lags: vec![1],
            ..Default::default()
        },
    );
    let mut gap: HashMap<&str, f64> = HashMap::new();
    for s in t.lag_sums(1) {
        for (c, v) in s.gap {
            *gap.entry(c).or_default() += v / 5.0;
        }
    }
    close(gap["root_constants"], 0.10); // transmittance LUT: unused frame counter
    close(gap["card_input"], 2.0 * 24.0 * 0.02); // far cascades' draws read the changed culling output
}

#[test]
fn t1_game_categories() {
    for dims in [true, false] {
        let mut g = Game::new(Scene::Still, true, 4);
        g.dims = dims;
        let (fr, _) = game(g, 2);
        let (ir, tm) = build(&fr);
        let t = T1::run(
            &ir,
            &tm,
            T1Opts {
                lags: vec![1],
                screen: Some((W, H)),
                ..Default::default()
            },
        );
        let mut got: HashMap<String, &str> = HashMap::new();
        for &x in &t.cap.work[0] {
            let nd = &ir.nodes[x];
            got.entry(if nd.progs.is_empty() {
                nd.kind.clone()
            } else {
                nd.progs.join("|")
            })
            .or_insert(t.cap.cat[x]);
        }
        assert_eq!(got["vs:gbuf|ps:gbuf"], "g-buffer");
        assert_eq!(got["vs:fs|ps:light"], "fullscreen (lighting/post)");
        if dims {
            // bytes alone cannot tell a 2048^2 D32 shadow map from a full-res RGBA16F target
            assert_eq!(got["vs:shadow|ps:none"], "shadow");
            assert_eq!(got["cs:trans"], "compute: lut/sky");
            assert_eq!(got["cs:taa"], "compute: screen");
            assert_eq!(got["vs:fs|ps:down"], "post (downsampled)");
        }
    }
}

#[test]
fn t1_game_outputs_written() {
    let (fr, _) = game(Game::new(Scene::Walk, true, 4), 6);
    let (ir, tm) = build(&fr);
    let t = T1::run(
        &ir,
        &tm,
        T1Opts {
            lags: (1..=5).collect(),
            period: Some(4),
            ..Default::default()
        },
    );
    let (fr2, _) = game(Game::new(Scene::Walk, false, 4), 3);
    let (ir2, tm2) = build(&fr2);
    let off = T1::run(
        &ir2,
        &tm2,
        T1Opts {
            lags: vec![1],
            ..Default::default()
        },
    );
    let dir = std::env::temp_dir().join(format!("framec-t1-{}", std::process::id()));
    let md = t1::out::write_all(&t, Some(&off), &dir, true).unwrap();
    for f in [
        "summary.md",
        "levers.csv",
        "frames.csv",
        "categories.csv",
        "programs.csv",
        "gap.csv",
        "alignment.csv",
        "nodes.csv",
    ] {
        assert!(std::fs::metadata(dir.join(f)).unwrap().len() > 0, "{f}");
    }
    assert!(md.contains("jitter-off capture: U (lag 1)"));
    assert!(md.contains("4-entry (lags 1-4, jitter period)"));
    let rep = t1::analyze(
        &ir,
        &tm,
        &T1Opts {
            lags: vec![1, 2],
            ..Default::default()
        },
    );
    assert_eq!(rep.frames.len(), 5);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn t1_jitter_period_from_tape() {
    let mk = |f: u64, x: f64, n: Option<u64>| {
        let mut j = json!({"t": "jitter", "f": f, "x": x, "y": 0.25, "i": f});
        if let Some(n) = n {
            j["n"] = json!(n);
        }
        format!("{}\n{}", json!({"t": "frame", "f": f}), j)
    };
    let tape_of = |v: Vec<String>| {
        let mut t = Tape::default();
        for s in v {
            t.frames
                .push(parse_frame(std::io::Cursor::new(s.into_bytes())).unwrap());
        }
        t
    };
    let xs = [0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.1];
    assert_eq!(
        t1::jitter_period(&tape_of(
            xs.iter()
                .enumerate()
                .map(|(f, &x)| mk(f as u64, x, None))
                .collect()
        )),
        Some(3)
    );
    assert_eq!(
        t1::jitter_period(&tape_of(
            xs.iter()
                .enumerate()
                .map(|(f, &x)| mk(f as u64, x, Some(32)))
                .collect()
        )),
        Some(32)
    );
}
