// SPDX-License-Identifier: GPL-3.0-or-later
//! Synthetic tapes, written by hand, with known answers. Includes the
//! adversarial cases: partial overlaps, aliasing views, unknown accesses,
//! may-write vs must-write, cross-frame history, unfenced queues.

use framec::ir::{Class, Dep, Ev, Ir};
use framec::spanmap::{SpanMap, SpanSet};
use framec::tape::{Tape, parse_frame};
use framec::{dead, locality, sched, structure, timing};

fn tape(frames: &[&str]) -> Tape {
    let mut t = Tape::default();
    for (n, f) in frames.iter().enumerate() {
        let mut ft = parse_frame(std::io::Cursor::new(f.as_bytes())).unwrap();
        if ft.f == 0 {
            ft.f = n as u64;
        }
        t.frames.push(ft);
    }
    t
}

fn ir(frames: &[&str]) -> Ir {
    Ir::build(&tape(frames))
}

/// A cmd line on list 1, direct queue.
fn c(i: u64, k: &str, r: &str, w: &str) -> String {
    format!(
        r#"{{"t":"cmd","l":1,"i":{i},"q":"direct","k":"{k}","p":["p{i}"],"r":{r},"w":{w},"u":false,"ts":[{},{}]}}"#,
        i * 10000,
        i * 10000 + 10000
    )
}

/// The work node at list 1 index `i` of frame `fi`.
fn node(ir: &Ir, fi: usize, i: u64) -> usize {
    ir.frame_nodes(fi)
        .find(|&n| ir.nodes[n].class().is_work() && ir.nodes[n].i == i && ir.nodes[n].list == 1)
        .unwrap()
}

fn edge(ir: &Ir, from: usize, to: usize, dep: Dep) -> Option<u64> {
    ir.edges
        .iter()
        .find(|e| e.from == from && e.to == to && e.dep == dep)
        .map(|e| e.bytes)
}

#[test]
fn spanmap_matches_bytes() {
    let mut rng = 12345u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut m: SpanMap<u32> = SpanMap::new();
    let mut naive = vec![None::<u32>; 300];
    for step in 0..3000u32 {
        let a = next() % 300;
        let b = a + next() % 40;
        let b = b.min(300);
        if next() % 4 == 0 {
            m.remove(a, b);
            for x in a..b {
                naive[x as usize] = None;
            }
        } else {
            m.assign(a, b, step);
            for x in a..b {
                naive[x as usize] = Some(step);
            }
        }
        let (qa, qb) = (next() % 300, next() % 300);
        let (qa, qb) = (qa.min(qb), qa.max(qb));
        let mut got = vec![None; 300];
        m.query_gaps(qa, qb, |s, e, v| {
            for x in s..e {
                got[x as usize] = Some(v.copied());
            }
        });
        for x in qa..qb {
            assert_eq!(
                got[x as usize],
                Some(naive[x as usize]),
                "byte {x} step {step}"
            );
        }
    }
    let mut set = SpanSet::new();
    set.insert(10, 20);
    set.insert(20, 30);
    set.insert(5, 8);
    assert_eq!(set.spans(), vec![(5, 8), (10, 30)]);
    assert_eq!(set.missing(0, 40), vec![(0, 5), (8, 10), (30, 40)]);
    set.remove(12, 14);
    assert_eq!(set.bytes(), 3 + 18);
}

#[test]
fn raw_partial_overlap_and_last_writer_per_byte() {
    let f = [
        c(0, "dispatch", "[]", "[[0,100]]"),
        c(1, "dispatch", "[]", "[[50,60]]"),
        c(2, "dispatch", "[[0,150]]", "[[1000,1001]]"),
    ]
    .join("\n");
    let ir = ir(&[&f]);
    let (a, b, r) = (node(&ir, 0, 0), node(&ir, 0, 1), node(&ir, 0, 2));
    assert_eq!(edge(&ir, a, r, Dep::Raw), Some(90));
    assert_eq!(edge(&ir, b, r, Dep::Raw), Some(10));
    assert_eq!(edge(&ir, a, b, Dep::Waw), Some(10));
    let rd: Vec<(u64, u64, Ev)> = ir.nodes[r].rd.iter().map(|p| (p.s, p.e, p.ev)).collect();
    assert_eq!(
        rd,
        vec![
            (0, 50, Ev::Node(a)),
            (50, 60, Ev::Node(b)),
            (60, 100, Ev::Node(a)),
            (100, 150, Ev::Pre)
        ]
    );
}

#[test]
fn war_and_aliasing_views() {
    // Two views of one allocation at different offsets: [0,64) and [32,96).
    let f = [
        c(0, "dispatch", "[[0,64]]", "[[500,501]]"),
        c(1, "dispatch", "[]", "[[32,96]]"),
        c(2, "draw", "[[48,50]]", "[[600,601]]"),
    ]
    .join("\n");
    let ir = ir(&[&f]);
    let (r0, w1, r2) = (node(&ir, 0, 0), node(&ir, 0, 1), node(&ir, 0, 2));
    assert_eq!(edge(&ir, r0, w1, Dep::War), Some(32));
    assert_eq!(edge(&ir, w1, r2, Dep::Raw), Some(2));
    assert_eq!(edge(&ir, r0, r2, Dep::Raw), None);
}

#[test]
fn unknown_access_orders_everything_and_kills_nothing() {
    let u =
        r#"{"t":"cmd","l":1,"i":1,"q":"direct","k":"dispatch","p":["u"],"r":[],"w":[],"u":true}"#;
    let f = [
        c(0, "dispatch", "[]", "[[0,10]]"),
        u.to_string(),
        c(2, "dispatch", "[[100,110]]", "[[200,210]]"),
        c(3, "clear_uav", "[]", "[[0,10]]"),
    ]
    .join("\n");
    let g = [c(0, "dispatch", "[[200,210]]", "[[300,310]]")].join("\n");
    let ir = ir(&[&f, &g]);
    let (a, un, b, cl) = (
        node(&ir, 0, 0),
        node(&ir, 0, 1),
        node(&ir, 0, 2),
        node(&ir, 0, 3),
    );
    assert!(edge(&ir, a, un, Dep::Unknown).is_some());
    assert!(edge(&ir, un, b, Dep::Unknown).is_some());
    assert!(edge(&ir, un, cl, Dep::Unknown).is_some());
    assert_eq!(ir.nodes[b].unk_before, Some(un));
    // B's read has no writer: the unknown node never counts as a writer.
    assert!(ir.nodes[b].rd.iter().all(|p| p.ev == Ev::Pre));
    // A's write is overwritten by the clear, but the unknown access in
    // between may read it: A is live.
    let d = dead::analyze(&ir);
    assert!(!d.dead[a]);
}

#[test]
fn cross_frame_history_edge() {
    let f0 = [c(0, "dispatch", "[[0,10]]", "[[100,200]]")].join("\n");
    let f1 = [c(0, "dispatch", "[[100,200]]", "[[300,400]]")].join("\n");
    let ir = ir(&[&f0, &f1]);
    let (p, q) = (node(&ir, 0, 0), node(&ir, 1, 0));
    let e = ir.edges.iter().find(|e| e.from == p && e.to == q).unwrap();
    assert!(e.cross_frame && e.dep == Dep::Raw && e.bytes == 100);
}

#[test]
fn cpu_dirty_is_the_host_writer() {
    let f0 = [c(0, "dispatch", "[[0,64]]", "[[100,200]]")].join("\n");
    let f1 = [
        r#"{"t":"dirty","spans":[[0,4096]]}"#.to_string(),
        c(0, "dispatch", "[[0,64]]", "[[100,200]]"),
    ]
    .join("\n");
    let ir = ir(&[&f0, &f1]);
    let q = node(&ir, 1, 0);
    assert_eq!(ir.nodes[q].rd[0].ev, Ev::Node(ir.frames[1].host));
    assert_eq!(edge(&ir, ir.frames[1].host, q, Dep::Raw), Some(64));
}

#[test]
fn submission_order_and_fences() {
    let f = r#"
{"t":"frame","f":7}
{"t":"cmd","l":2,"i":0,"q":"direct","k":"dispatch","p":["b"],"r":[[0,10]],"w":[[20,30]]}
{"t":"cmd","l":1,"i":1,"q":"compute","k":"dispatch","p":["a1"],"r":[],"w":[[0,10]]}
{"t":"cmd","l":1,"i":0,"q":"compute","k":"dispatch","p":["a0"],"r":[],"w":[[50,60]]}
{"t":"cmd","l":3,"i":0,"q":"copy","k":"dispatch","p":["c"],"r":[[50,60]],"w":[[70,80]]}
{"t":"submit","q":"direct","lists":[2],"waits":[[9,1]],"signals":[],"seq":2}
{"t":"submit","q":"compute","lists":[1],"waits":[],"signals":[[9,1]],"seq":1}
"#;
    let ir = ir(&[f]);
    let order: Vec<&str> = ir
        .nodes
        .iter()
        .filter(|n| n.class().is_work())
        .map(|n| n.progs[0].as_str())
        .collect();
    assert_eq!(order, vec!["a0", "a1", "b", "c"]);
    let id = |p: &str| {
        ir.nodes
            .iter()
            .position(|n| n.progs.first().map(|s| s.as_str()) == Some(p))
            .unwrap()
    };
    assert!(ir.happens_before(id("a1"), id("b")));
    // List 3 was never submitted: placed after, with a warning; it waits on nothing,
    // so its read of a0's write is an unfenced cross-queue dependence.
    assert!(ir.warnings.iter().any(|w| w.contains("not submitted")));
    assert!(ir.races.contains(&(id("a0"), id("c"))));
}

#[test]
fn oh_lines_wf_alias_and_extra_fields() {
    let f = r#"
{"t":"cmd","l":1,"i":0,"q":"direct","k":"dispatch","p":["x"],"r":[],"w":[[0,8],[16,24]],"wf":[[0,8]],"rtd":[[1,2,1,"10"]]}
{"t":"oh","l":1,"i":0,"oh":[[0,"aa"],[1,"bb",[0,2]]],"oh_at":"cmd"}
"#;
    let ir = ir(&[f]);
    let n = ir.nodes.iter().find(|n| n.class().is_work()).unwrap();
    assert_eq!(n.mw, vec![(0, 8)]);
    assert_eq!(n.oh.len(), 2);
    assert_eq!(n.oh[1].sub, Some([0, 2]));
    assert!(n.extra.contains_key("rtd") && n.extra.contains_key("oh_at"));
    assert_eq!(n.may_only(), vec![(16, 24)]);
}

#[test]
fn dead_work_must_vs_may_writes_and_iteration() {
    let f = [
        c(0, "clear_rtv", "[]", "[[0,100]]"), // dead: cleared again before any read
        c(1, "clear_rtv", "[]", "[[0,100]]"), // live: read by 2
        c(2, "draw", "[[0,100]]", "[[200,300]]"), // may-write 200..300
        c(3, "draw", "[]", "[[200,300]]"),    // may-write: does not kill 2's pixels
        c(4, "dispatch", "[[200,300]]", "[[400,500]]"),
        c(5, "dispatch", "[]", "[[600,700]]"), // A: feeds only B
        c(6, "dispatch", "[[600,700]]", "[[800,900]]"), // B: its output is cleared unread
        c(7, "clear_uav", "[]", "[[800,900]]"),
        c(8, "query", "[]", "[[5000,5008]]"), // query results: never dead
        c(9, "copy_buffer", "[[0,1]]", "[[7000,7100]]"), // CPU-readable: never dead
        c(10, "copy_buffer", "[[0,1]]", "[[8000,8100]]"), // presented
    ]
    .join("\n");
    let next = [
        c(0, "clear_uav", "[]", "[[400,500]]"),
        c(5, "clear_uav", "[]", "[[200,300]]"),
        c(6, "clear_uav", "[]", "[[600,700]]"),
        c(1, "clear_uav", "[]", "[[7000,7100]]"),
        c(2, "clear_uav", "[]", "[[5000,5008]]"),
        c(3, "clear_uav", "[]", "[[8000,8100]]"),
        c(4, "clear_uav", "[]", "[[0,100]]"),
    ]
    .join("\n");
    let mut t = tape(&[&f, &next, ""]);
    t.cpu_readable = vec![(7000, 7100)];
    t.frames[0].presents = vec![(8000, 8100)];
    let ir = Ir::build(&t);
    let d = dead::analyze(&ir);
    let n = |i| node(&ir, 0, i);
    assert!(d.dead[n(0)] && d.first_order[n(0)]);
    // 1 is read by the copies: live.
    assert!(!d.dead[n(1)]);
    // 4's output is cleared next frame before any read: dead. 2 and 3 only
    // feed 4, so they die by iteration (not first order).
    assert!(d.dead[n(4)] && d.first_order[n(4)]);
    assert!(d.dead[n(2)] && d.dead[n(3)] && !d.first_order[n(2)] && !d.first_order[n(3)]);
    assert!(d.dead[n(6)] && d.dead[n(5)]);
    assert!(d.first_order[n(6)] && !d.first_order[n(5)]);
    assert!(!d.dead[n(8)] && !d.dead[n(9)] && !d.dead[n(10)]);
    assert_eq!(dead::killers(&ir, n(6)), vec![n(7)]);
    // Last frame: everything live after the capture.
    let last = node(&ir, 1, 4);
    assert!(!d.dead[last]);
}

#[test]
fn draws_that_may_write_keep_earlier_pixels_live() {
    let f = [
        c(0, "draw", "[]", "[[0,100]]"),
        c(1, "draw", "[]", "[[0,100]]"),
        c(2, "dispatch", "[[0,100]]", "[[900,901]]"),
    ]
    .join("\n");
    let ir = ir(&[&f, ""]);
    let d = dead::analyze(&ir);
    assert!(!d.dead[node(&ir, 0, 0)]);
}

#[test]
fn exclusive_share_splits_overlap() {
    let f = r#"
{"t":"cmd","l":1,"i":0,"q":"direct","k":"dispatch","p":["a"],"r":[],"w":[[0,1]],"ts":[0,10000]}
{"t":"cmd","l":2,"i":0,"q":"compute","k":"dispatch","p":["b"],"r":[],"w":[[2,3]],"ts":[5000,15000]}
"#;
    let ir = ir(&[f]);
    let t = timing::time(&ir, None);
    let ids: Vec<usize> = ir
        .nodes
        .iter()
        .filter(|n| n.class().is_work())
        .map(|n| n.id)
        .collect();
    assert!((t.share_ms[ids[0]] - 0.0075).abs() < 1e-9);
    assert!((t.share_ms[ids[1]] - 0.0075).abs() < 1e-9);
    assert!((t.frame_busy_ms[0] - 0.015).abs() < 1e-9);
}

#[test]
fn untimed_tape_uses_cost_model() {
    let f = r#"{"t":"cmd","l":1,"i":0,"q":"direct","k":"dispatch","p":["a"],"r":[],"w":[[0,1]]}"#;
    let ir = ir(&[f]);
    let mut m = timing::CostModel::default();
    m.per_key.insert("dispatch|a".into(), 4.0);
    m.launch_us = 1.0;
    let t = timing::time(&ir, Some(&m));
    let id = ir.nodes.iter().find(|n| n.class().is_work()).unwrap().id;
    assert_eq!(t.dur_us[id], 5.0);
    assert!(!t.measured[id]);
}

#[test]
fn levels_critical_path_and_raster_order() {
    let chain = [
        c(0, "dispatch", "[]", "[[0,10]]"),
        c(1, "dispatch", "[[0,10]]", "[[20,30]]"),
        c(2, "dispatch", "[[20,30]]", "[[40,50]]"),
    ]
    .join("\n");
    let indep = [
        c(0, "dispatch", "[]", "[[0,10]]"),
        c(1, "dispatch", "[]", "[[20,30]]"),
        c(2, "dispatch", "[]", "[[40,50]]"),
    ]
    .join("\n");
    let draws = [
        r#"{"t":"cmd","l":1,"i":0,"q":"direct","k":"clear_rtv","p":[],"r":[],"w":[[0,100]],"rt":[[0,100]],"ts":[0,10000]}"#,
        r#"{"t":"cmd","l":1,"i":1,"q":"direct","k":"draw","p":["v"],"r":[],"w":[[0,100]],"rt":[[0,100]],"ts":[10000,20000]}"#,
        r#"{"t":"cmd","l":1,"i":2,"q":"direct","k":"draw","p":["v"],"r":[],"w":[[0,100]],"rt":[[0,100]],"ts":[20000,30000]}"#,
    ]
    .join("\n");
    for (f, levels, crit) in [(chain, 3, 0.030), (indep, 1, 0.010), (draws, 1, 0.030)] {
        let ir = ir(&[&f]);
        let t = timing::time(&ir, None);
        let s = sched::analyze(&ir, &t, &sched::Params::default());
        assert_eq!(s[0].levels, levels);
        assert!(
            (s[0].crit_ms - crit).abs() < 1e-9,
            "{} vs {crit}",
            s[0].crit_ms
        );
        let lb = s[0]
            .models
            .iter()
            .filter(|m| m.model == "levels" && m.width >= 4)
            .map(|m| m.ms)
            .fold(f64::MAX, f64::min);
        assert!(lb + 1e-9 >= s[0].crit_ms);
    }
}

#[test]
fn graph_model_one_launch_per_level() {
    let indep: String = (0..10)
        .map(|i| {
            c(
                i,
                "dispatch",
                "[]",
                &format!("[[{},{}]]", i * 10, i * 10 + 10),
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let ir = ir(&[&indep]);
    let t = timing::time(&ir, None);
    let p = sched::Params {
        widths: vec![1000],
        overhead_us: vec![0.0],
        graph_launch_us: 5.0,
        ..Default::default()
    };
    let s = sched::analyze(&ir, &t, &p);
    let g = s[0].models.iter().find(|m| m.model == "graph").unwrap();
    assert!((g.ms - 0.015).abs() < 1e-9, "{}", g.ms);
    assert_eq!(s[0].single_dispatch_levels, 0);
}

#[test]
fn locality_classes_and_hoisting() {
    let f = [
        r#"{"t":"cmd","l":1,"i":0,"q":"direct","k":"dispatch","p":["a"],"shape":[8,8,1],"r":[],"w":[[0,1000]]}"#.to_string(),
        r#"{"t":"cmd","l":1,"i":1,"q":"direct","k":"dispatch","p":["big"],"shape":[1,1,1],"r":[],"w":[[100000000,160000000]]}"#.to_string(),
        r#"{"t":"cmd","l":1,"i":2,"q":"direct","k":"dispatch","p":["b"],"shape":[8,8,1],"r":[[0,1000]],"w":[[2000,3000]]}"#.to_string(),
        r#"{"t":"cmd","l":1,"i":3,"q":"direct","k":"dispatch","p":["c"],"shape":[2,2,1],"r":[[2000,3000]],"w":[[4000,4100]]}"#.to_string(),
    ]
    .join("\n");
    let ir = ir(&[&f]);
    let t = timing::time(&ir, None);
    let l = locality::analyze(&ir, &t, &locality::Params::default());
    let e = l[0]
        .edges
        .iter()
        .find(|e| e.class.ends_with("same_grid"))
        .unwrap();
    // 60 MB in between: a miss today, a hit if b runs right after a.
    assert!(!e.hit_now && e.hoistable && e.new_hit && e.bytes == 1000);
    assert!(
        l[0].edges
            .iter()
            .any(|e| e.class.ends_with("reduce") && e.hit_now)
    );
    assert_eq!(l[0].fusable_chains, 1);
}

#[test]
fn structure_is_modulo_arguments() {
    let mk = |rc: &str, idx: u32, prog: &str| {
        format!(
            r#"{{"t":"cmd","l":1,"i":0,"q":"direct","k":"draw","p":["{prog}"],"shape":{{"vtx":0,"inst":1,"idx":{idx}}},"rc":"{rc}","r":[[0,{idx}]],"w":[[9000,9100]]}}"#
        )
    };
    let ir = ir(&[&mk("aa", 30, "v"), &mk("bb", 60, "v"), &mk("bb", 60, "w")]);
    let t = timing::time(&ir, None);
    let s = structure::analyze(&ir, &t);
    assert_ne!(s.frames[0].exact, s.frames[1].exact);
    assert_eq!(s.frames[0].structure, s.frames[1].structure);
    assert_ne!(s.frames[1].structure, s.frames[2].structure);
    assert_eq!(s.misses, [2, 1, 1]);
    assert_eq!(s.frames[1].lists_recurring, 1);
    assert_eq!(s.frames[2].lists_recurring, 0);
}

#[test]
fn generator_round_trip() {
    let dir = std::env::temp_dir().join(format!("framec-gen-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let p = framec::synth::GenParams {
        unknown: 0,
        ..framec::synth::GenParams::small()
    };
    framec::synth::generate(&dir, &p).unwrap();
    let tape = framec::tape::load_dir(&dir).unwrap();
    assert_eq!(tape.frames.len(), p.frames);
    let ir = Ir::build(&tape);
    let d = dead::analyze(&ir);
    for fi in 0..p.frames - 1 {
        let dead: Vec<&str> = ir
            .frame_nodes(fi)
            .filter(|&n| d.dead[n])
            .map(|n| ir.nodes[n].kind.as_str())
            .collect();
        // The scratch target's clear and the copy into it nobody reads, the
        // debug buffer's clear and its dispatch.
        assert_eq!(
            dead,
            vec!["clear_rtv", "copy_resource", "clear_uav", "dispatch"],
            "frame {fi}"
        );
    }
    assert!(ir.nodes.iter().all(|n| n.class() != Class::Other));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v01_wait_signal_lines_untaped_and_list_queue() {
    let f = r#"
{"t":"frame","f":3,"cpu_ms":33.0,"present_ns":1}
{"t":"submit","f":3,"seq":1,"q":"compute","lists":[1]}
{"t":"list","f":3,"l":1,"seq":1,"at":0,"q":"compute","n":1}
{"t":"cmd","f":3,"l":1,"i":0,"q":"compute","seq":1,"k":"dispatch","p":["cs:a"],"r":[],"w":[[0,10]]}
{"t":"signal","f":3,"seq":2,"q":"compute","fence":140000,"v":5}
{"t":"wait","f":3,"seq":3,"q":"direct","fence":140000,"v":5}
{"t":"submit","f":3,"seq":4,"q":"direct","lists":[2,9],"untaped":[9]}
{"t":"cmd","f":3,"l":2,"i":0,"q":"direct","seq":4,"k":"dispatch","p":["cs:b"],"r":[[0,10]],"w":[[20,30]]}
{"t":"jitter","f":3,"x":0.25,"y":-0.25,"i":1,"n":8}
"#;
    let ir = ir(&[f]);
    let id = |p: &str| {
        ir.nodes
            .iter()
            .position(|n| n.progs.first().map(|s| s.as_str()) == Some(p))
            .unwrap()
    };
    assert!(ir.happens_before(id("cs:a"), id("cs:b")));
    assert!(ir.races.is_empty());
    let untaped = ir.nodes.iter().find(|n| n.kind == "untaped").unwrap();
    assert!(untaped.u && untaped.list == 9);
    assert!(edge(&ir, id("cs:b"), untaped.id, Dep::Unknown).is_some());
}

#[test]
fn wf_present_means_only_wf_is_must_write() {
    // With wf on the tape, a copy without wf (a sub-region copy whose w is the
    // whole texture) must not kill: the earlier draw stays live.
    let f = r#"
{"t":"cmd","l":1,"i":0,"q":"direct","k":"draw","p":["v"],"r":[],"w":[[0,100]]}
{"t":"cmd","l":1,"i":1,"q":"direct","k":"copy_texture","p":[],"r":[[500,510]],"w":[[0,100]]}
{"t":"cmd","l":1,"i":2,"q":"direct","k":"clear_rtv","p":[],"r":[],"w":[[200,300]],"wf":[[200,300]]}
{"t":"cmd","l":1,"i":3,"q":"direct","k":"dispatch","p":["c"],"r":[[0,100]],"w":[[900,901]]}
"#;
    let ir = ir(&[f, ""]);
    let n = |i| node(&ir, 0, i);
    assert!(ir.nodes[n(1)].mw.is_empty());
    assert_eq!(ir.nodes[n(2)].mw, vec![(200, 300)]);
    let d = dead::analyze(&ir);
    assert!(!d.dead[n(0)]);
}

#[test]
fn loads_late_lines_and_newest_capture_folder() {
    let root = std::env::temp_dir().join(format!("framec-load-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let old = root.join("tape-100-1700000000");
    let new = root.join("tape-200-1700000500");
    for d in [&old, &new] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(old.join("tape-100.jsonl"), "{\"t\":\"frame\",\"f\":100}\n").unwrap();
    std::fs::write(new.join("tape-200.jsonl"), "{\"t\":\"frame\",\"f\":200}\n{\"t\":\"cmd\",\"f\":200,\"l\":4,\"i\":0,\"q\":\"direct\",\"k\":\"dispatch\",\"p\":[\"x\"],\"r\":[],\"w\":[[0,8]]}\n").unwrap();
    std::fs::write(new.join("tape-201.jsonl"), "{\"t\":\"frame\",\"f\":201}\n").unwrap();
    std::fs::write(
        new.join("late.jsonl"),
        "{\"t\":\"submit\",\"f\":200,\"seq\":9,\"q\":\"direct\",\"lists\":[4]}\n{\"t\":\"oh\",\"f\":200,\"l\":4,\"i\":0,\"oh\":[[0,\"ab\"]]}\n{\"t\":\"submit\",\"f\":999,\"seq\":1,\"q\":\"direct\",\"lists\":[]}\n",
    )
    .unwrap();
    let t = framec::tape::load_dir(&root).unwrap();
    assert_eq!(
        t.frames.iter().map(|f| f.f).collect::<Vec<_>>(),
        vec![200, 201]
    );
    assert_eq!(t.frames[0].submits.len(), 1);
    assert_eq!(t.frames[0].cmds[0].oh[0].h, "ab");
    assert!(
        t.notes.iter().any(|n| n.contains("newest"))
            && t.notes.iter().any(|n| n.contains("not on tape"))
    );
    let ir = Ir::build(&t);
    assert!(!ir.warnings.iter().any(|w| w.contains("not submitted")));
    let _ = std::fs::remove_dir_all(&root);
}
