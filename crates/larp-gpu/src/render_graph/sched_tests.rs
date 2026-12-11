//! The dependence-level scheduler's soundness (`super::sched`), on the
//! symbolic programs of the render graph's suite (`super`).
//!
//! A program is run through a [`Window`] the way `crate::framec` drives it:
//! dispatches are held, the title's barrier calls are offered (recorded at
//! once with nothing held), and any other command (work the window does not
//! see) takes the window first. The commands recorded are checked:
//!
//! 1. Every dispatch and other command is recorded once; other commands keep
//!    their place: what came before one in the program is recorded before
//!    it, what came after, after.
//! 2. Any two commands with a hazard keep their order.
//! 3. Any two commands with a hazard and a barrier between them in the
//!    program that orders them have a recorded barrier between them that
//!    orders them.
//! 4. Every barrier of the program is recorded; on a program free of races
//!    no more barrier calls are recorded than the program has.
//! 5. Equivalence: on a program free of races, every interleaving of the
//!    recorded commands that their barriers allow leaves memory as running
//!    the program one command at a time does (`super::equivalent`).

use super::*;
use crate::render_graph::sched::{LevelSink, Window};

/// Records a schedule as the suite's commands.
struct Sink<'a>(&'a mut Vec<Out>);

impl LevelSink<usize, u32> for Sink<'_> {
    fn barrier(&mut self, barriers: &[u32], _: &[()]) {
        self.0.push(Out::Barrier(barriers.to_vec()));
    }
    fn level(&mut self, nodes: &[usize]) {
        self.0.extend(nodes.iter().map(|&i| Out::Dispatch(i)));
    }
}

/// The group a dispatch of the suite is in: its cells, as a stand-in for
/// its pipeline.
fn group_of(access: &Access) -> u64 {
    access.reads.iter().chain(&access.writes).fold(u64::from(access.unknown), |g, s| g * 31 + s.0 + 7)
}

/// The commands recorded for `program`, with the window taken at the end
/// and before every other command; the counts of all windows.
fn schedule(program: &[Op]) -> (Vec<Out>, sched::Counts) {
    schedule_seen(program, |_, a| a.clone())
}

/// [`schedule`], with the window shown `seen(i, access)` for dispatch `i`
/// instead of its access: what the layer resolved when it held it.
fn schedule_seen(program: &[Op], seen: impl Fn(usize, &Access) -> Access) -> (Vec<Out>, sched::Counts) {
    let mut w: Window<usize, u32> = Window::default();
    let mut out = Vec::new();
    let mut counts = sched::Counts::default();
    let mut take = |w: &mut Window<usize, u32>, out: &mut Vec<Out>| {
        let s = w.take();
        counts.add(&s.counts);
        s.emit(&mut Sink(out));
    };
    for (i, op) in program.iter().enumerate() {
        match op {
            Op::Dispatch(access, _) => w.dispatch(&seen(i, access), group_of(access), i),
            Op::Barrier(id, _) => {
                if let Some(b) = w.barrier(&[*id]) {
                    out.push(Out::Barrier(b));
                }
            }
            Op::Other(_) => {
                take(&mut w, &mut out);
                out.push(Out::Other(i));
            }
        }
    }
    take(&mut w, &mut out);
    (out, counts)
}

fn check_schedule(program: &[Op]) -> (Vec<Out>, sched::Counts) {
    let (out, counts) = schedule(program);
    check_out(program, &out, true);
    (out, counts)
}

/// Checks 1 to 4 of the recorded commands `out` against `program` (4, the
/// count of barrier calls, only with `calls`).
fn check_out(program: &[Op], out: &[Out], check_calls: bool) {
    let out = out.to_vec();
    let at = |i: usize| {
        let found: Vec<usize> = out
            .iter()
            .enumerate()
            .filter(|(_, o)| matches!(o, Out::Dispatch(k) | Out::Other(k) if *k == i))
            .map(|(p, _)| p)
            .collect();
        assert_eq!(found.len(), 1, "command {i} recorded {} times: {program:?} -> {out:?}", found.len());
        found[0]
    };
    let commands: Vec<usize> = (0..program.len()).filter(|&i| !is_barrier(&program[i])).collect();
    // 1. Once each; other commands keep their place.
    let recorded = out.iter().filter(|o| !matches!(o, Out::Barrier(_))).count();
    assert_eq!(recorded, commands.len(), "{program:?} -> {out:?}");
    for &j in &commands {
        if !matches!(program[j], Op::Other(_)) {
            continue;
        }
        for &i in &commands {
            if i < j {
                assert!(at(i) < at(j), "{i} after other command {j}: {program:?} -> {out:?}");
            } else if i > j {
                assert!(at(i) > at(j), "{i} before other command {j}: {program:?} -> {out:?}");
            }
        }
    }
    for (jj, &j) in commands.iter().enumerate() {
        for &i in &commands[..jj] {
            if access_of(program, i).hazard(&access_of(program, j)).is_none() {
                continue;
            }
            // 2. Hazards keep their order.
            assert!(at(i) < at(j), "hazard between {i} and {j} reordered: {program:?} -> {out:?}");
            // 3. ...and a barrier that orders them, where the title had one.
            if ordered_in_program(program, i, j) {
                assert!(
                    ordered_in_out(program, &out, (at(i), i), (at(j), j)),
                    "hazard between {i} and {j} lost its barrier: {program:?} -> {out:?}"
                );
            }
        }
    }
    // 4. Every barrier recorded; no more calls than the title's without races.
    let mut ids: Vec<u32> = out
        .iter()
        .flat_map(|o| match o {
            Out::Barrier(b) => b.clone(),
            _ => Vec::new(),
        })
        .collect();
    ids.sort_unstable();
    ids.dedup();
    let want: Vec<u32> = program
        .iter()
        .filter_map(|o| match o {
            Op::Barrier(id, _) => Some(*id),
            _ => None,
        })
        .collect();
    for id in &want {
        assert!(ids.binary_search(id).is_ok(), "barrier {id} not recorded: {program:?} -> {out:?}");
    }
    let calls = out.iter().filter(|o| matches!(o, Out::Barrier(_))).count();
    if !racy(program) && check_calls {
        assert!(calls <= want.len(), "{calls} barrier calls for {}: {program:?} -> {out:?}", want.len());
    }
}

/// A descriptor record rewritten between the spans and the bind
/// (`crate::framec`'s `stale`): the layer resolved the dispatch's spans from
/// the old record, while the card reads the view the bind took. Such a
/// dispatch is shown to the window as unknown, and every program keeps its
/// hazards and results with its real accesses. Shown its stale spans
/// instead, the window does reorder some program wrongly: the case is real.
#[test]
fn a_descriptor_rewritten_after_the_spans_makes_a_fence() {
    let mut rng = Rng(0x5747_e5ca_1ab1_e000);
    let (mut checked, mut wrong_if_trusted) = (0, 0);
    for _ in 0..4000 {
        let len = 4 + rng.below(12) as usize;
        let mut program = Vec::with_capacity(len);
        let mut stale_spans = Vec::new();
        for i in 0..len {
            program.push(match rng.below(8) {
                0..=2 => Op::Barrier(0, Kind::Compute),
                3 => Op::Other(Stage::Compute),
                _ => dispatch(rng.below(8) as u32, rng.below(8) as u32),
            });
            // A third of the dispatches were held with a record since
            // rewritten: the spans the layer found are other cells.
            if matches!(program[i], Op::Dispatch(..)) && rng.below(3) == 0 {
                let other = dispatch(rng.below(8) as u32, rng.below(8) as u32);
                if let Op::Dispatch(a, _) = other {
                    stale_spans.push((i, a));
                }
            }
        }
        let program = numbered(program);
        let stale = |i: usize| stale_spans.iter().find(|s| s.0 == i).map(|s| s.1.clone());
        let (out, _) = schedule_seen(&program, |i, a| if stale(i).is_some() { Access::unknown() } else { a.clone() });
        // (A fence may cost barrier calls the title did not make: 4 is not checked.)
        check_out(&program, &out, false);
        if !racy(&program) {
            equivalent(&program, &out, 3, &mut rng);
            checked += 1;
        }
        let (trusted, _) = schedule_seen(&program, |i, a| stale(i).unwrap_or_else(|| a.clone()));
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_out(&program, &trusted, false))).is_err() {
            wrong_if_trusted += 1;
        }
    }
    assert!(checked > 300, "{checked}");
    assert!(wrong_if_trusted > 0);
}

#[test]
fn every_short_program_keeps_its_hazards_and_its_results() {
    let ops = alphabet(2);
    let mut rng = Rng(0x5eed_1e7e_15ca_1ed5);
    let (mut programs, mut race_free, mut saved, mut moved) = (0u64, 0u64, 0i64, 0u64);
    for len in 1..=4u32 {
        let count = (ops.len() as u64).pow(len);
        for mut n in 0..count {
            let mut program = Vec::with_capacity(len as usize);
            for _ in 0..len {
                program.push(ops[(n % ops.len() as u64) as usize].clone());
                n /= ops.len() as u64;
            }
            let program = numbered(program);
            let (out, counts) = check_schedule(&program);
            if !racy(&program) {
                equivalent(&program, &out, 2, &mut rng);
                race_free += 1;
                saved += program.iter().filter(|o| is_barrier(o)).count() as i64 - barrier_calls(&out) as i64;
            }
            moved += counts.moved;
            programs += 1;
        }
    }
    let n = ops.len() as u64;
    assert_eq!(programs, n + n.pow(2) + n.pow(3) + n.pow(4));
    assert!(race_free > programs / 10, "{race_free} of {programs}");
    assert!(saved > 0 && moved > 0, "saved {saved}, moved {moved}");
}

#[test]
fn every_five_long_program_of_dispatches_and_compute_barriers() {
    // Longer programs over a smaller alphabet: dispatches over two cells
    // (some of them), unknown dispatches, compute barriers, other commands.
    let mut ops: Vec<Op> = vec![Op::Barrier(0, Kind::Compute), Op::Barrier(0, Kind::Partial), Op::Other(Stage::Compute)];
    ops.push(Op::Dispatch(Access::unknown(), None));
    for (r, w) in [(0, 1), (1, 0), (1, 2), (2, 1), (0, 2), (2, 0), (3, 0), (0, 3), (1, 1), (0, 0)] {
        ops.push(dispatch(r, w));
    }
    let mut rng = Rng(0x0dd_ba11);
    let mut checked = 0u64;
    let count = (ops.len() as u64).pow(5);
    for mut n in 0..count {
        let mut program = Vec::with_capacity(5);
        for _ in 0..5 {
            program.push(ops[(n % ops.len() as u64) as usize].clone());
            n /= ops.len() as u64;
        }
        let program = numbered(program);
        let (out, _) = check_schedule(&program);
        if !racy(&program) && rng.below(16) == 0 {
            equivalent(&program, &out, 2, &mut rng);
            checked += 1;
        }
    }
    assert!(checked > 1000, "{checked}");
}

#[test]
fn random_programs_keep_their_hazards_and_their_results() {
    let mut rng = Rng(0xfeed_face_0bad_f00d);
    let mut checked = 0;
    for round in 0..6000 {
        let len = 6 + rng.below(if round % 2 == 0 { 13 } else { 40 }) as usize;
        let cells = if round % 3 == 0 { 5 } else { 3 };
        let mut program = Vec::with_capacity(len);
        for _ in 0..len {
            program.push(match rng.below(26) {
                0..=5 => Op::Barrier(0, Kind::Compute),
                6 => Op::Barrier(0, Kind::Partial),
                7 => Op::Barrier(0, Kind::All),
                8 => Op::Barrier(0, Kind::Graphics),
                9 => Op::Other(Stage::Graphics),
                10 => Op::Other(Stage::Compute),
                11 => Op::Dispatch(Access::unknown(), None),
                12 => dispatch(0, 0),
                _ => dispatch(rng.below(1 << cells) as u32, rng.below(1 << cells) as u32),
            });
        }
        let program = numbered(program);
        let (out, _) = check_schedule(&program);
        if !racy(&program) && len <= 18 {
            equivalent(&program, &out, cells, &mut rng);
            checked += 1;
        }
    }
    assert!(checked > 100, "too few race-free programs: {checked}");
}

#[test]
fn independent_chains_interleave_into_levels() {
    // Two chains a0 -> a1 -> a2 and b0 -> b1 -> b2 over cells 0..3 and 3..6,
    // recorded one after the other with a barrier between every step: six
    // dispatches and five barriers become four levels and three barriers (b0
    // is after a barrier, so after the work before the window: level one).
    let step = |from: u32, to: u32| dispatch(1 << from, 1 << to);
    let program = numbered(vec![
        step(0, 1),
        Op::Barrier(0, Kind::Compute),
        step(1, 2),
        Op::Barrier(0, Kind::Compute),
        step(2, 0),
        Op::Barrier(0, Kind::Compute),
        step(3, 4),
        Op::Barrier(0, Kind::Compute),
        step(4, 5),
        Op::Barrier(0, Kind::Compute),
        step(5, 3),
    ]);
    let (out, counts) = check_schedule(&program);
    assert_eq!(barrier_calls(&out), 3, "{out:?}");
    assert_eq!(counts.levels, 4);
    let level: Vec<Vec<usize>> = out
        .split(|o| matches!(o, Out::Barrier(_)))
        .map(|l| {
            let mut v: Vec<usize> = l.iter().filter_map(|o| if let Out::Dispatch(i) = o { Some(*i) } else { None }).collect();
            v.sort_unstable();
            v
        })
        .collect();
    assert_eq!(level, vec![vec![0], vec![2, 6], vec![4, 8], vec![10]]);
    equivalent(&program, &out, 6, &mut Rng(1));
}

#[test]
fn a_dispatch_after_a_barrier_never_runs_beside_the_work_before_the_window() {
    // The copy before is unknown to the window: the dispatch after the
    // barrier stays behind a barrier, though it shares nothing with the
    // dispatch before it.
    let program = numbered(vec![Op::Other(Stage::Graphics), dispatch(1, 2), Op::Barrier(0, Kind::All), dispatch(4, 8)]);
    let (out, _) = check_schedule(&program);
    assert_eq!(out, vec![Out::Other(0), Out::Dispatch(1), Out::Barrier(vec![0]), Out::Dispatch(3)]);
}

#[test]
fn the_barrier_after_the_last_level_stays_for_the_work_after() {
    let program = numbered(vec![dispatch(1, 2), Op::Barrier(0, Kind::All), Op::Other(Stage::Graphics)]);
    let (out, _) = check_schedule(&program);
    assert_eq!(out, vec![Out::Dispatch(0), Out::Barrier(vec![0]), Out::Other(2)]);
}

#[test]
fn unknown_dispatches_are_fences_inside_the_window() {
    let program = numbered(vec![
        dispatch(1, 2),
        Op::Barrier(0, Kind::Compute),
        Op::Dispatch(Access::unknown(), None),
        Op::Barrier(0, Kind::Compute),
        dispatch(4, 8),
    ]);
    let (out, _) = check_schedule(&program);
    assert_eq!(
        out,
        vec![Out::Dispatch(0), Out::Barrier(vec![0, 1]), Out::Dispatch(2), Out::Barrier(vec![0, 1]), Out::Dispatch(4)]
    );
}

#[test]
fn levels_group_by_pipeline() {
    // Four independent dispatches of two pipelines, alternating, behind one
    // barrier each: one level, grouped.
    let mut w: Window<usize, u32> = Window::default();
    let cells = [1u32, 2, 4, 8];
    for (i, c) in cells.iter().enumerate() {
        if i > 0 {
            assert!(w.barrier(&[0]).is_none());
        }
        w.dispatch(&Access { reads: spans(*c), writes: spans(*c << 4), unknown: false }, (i % 2) as u64, i);
    }
    let s = w.take();
    assert_eq!(s.levels.len(), 2);
    assert_eq!(s.levels[0].nodes, vec![0]);
    assert_eq!(s.levels[1].nodes, vec![2, 1, 3]);
    assert!(s.levels[1].barrier && !s.first() && s.trailing);
    assert_eq!(s.counts.switches_title, 3);
    assert_eq!(s.counts.switches, 1);
}

#[test]
fn wide_spans_are_joined_and_stay_safe() {
    // Many small writes at rising levels, then one read over all of them:
    // the read is after every write; a later write of one of the cells is
    // after the read.
    let mut w: Window<usize, u32> = Window::default();
    let mut expect_level = 0;
    for i in 0..40u64 {
        let mut a = Access::default();
        if i > 0 {
            a.read(2 * (i - 1), 1);
        }
        a.write(2 * i, 1);
        if i > 0 {
            assert!(w.barrier(&[0]).is_none());
        }
        w.dispatch(&a, 0, i as usize);
        expect_level = i;
    }
    let mut all = Access::default();
    all.read(0, 80);
    w.dispatch(&all, 0, 40);
    let mut again = Access::default();
    again.write(10, 1);
    w.dispatch(&again, 0, 41);
    let s = w.take();
    let level_of = |n: usize| s.levels.iter().position(|l| l.nodes.contains(&n)).expect("held");
    assert_eq!(level_of(39) as u64, expect_level);
    assert!(level_of(40) > level_of(39));
    assert!(level_of(41) > level_of(40));
}
