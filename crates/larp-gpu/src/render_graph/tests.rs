//! The graph's soundness, checked on symbolic programs.
//!
//! A program is the title's commands on one list: dispatches with their
//! accesses, compute-to-compute barrier calls, and other commands (work the
//! graph does not see, which has a hazard with everything). It is run
//! through the graph the way `crate::draw` and `crate::barriers` drive it,
//! and the commands recorded are checked against the program:
//!
//! 1. Dispatches and other commands keep their order.
//! 2. Every barrier call is recorded once, merged or not, no earlier than
//!    its place: nothing before it in the program comes after it.
//! 3. Any two commands with a hazard and a barrier between them in the
//!    program that orders them have a barrier between them as recorded
//!    that orders them.
//! 4. No more barrier calls are recorded than the program has.
//! 5. Equivalence: on a program free of races (no hazard between two
//!    commands without a barrier between them that orders them), every
//!    interleaving of the recorded commands that their barriers allow (each
//!    command a read step then a write step; a command reads after the
//!    writes of every command a barrier between them orders it after)
//!    leaves memory as running the program one command at a time does.
//!
//! Barrier calls come in four kinds (compute to compute for every access or
//! for some, everything to everything, graphics to graphics), other
//! commands in two stages (compute, graphics). Programs: every one up to
//! four commands long over two memory locations, and seeded random ones up
//! to 18 commands over three.

use super::*;

const LIST: u64 = 7;

/// The stage a command runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Compute,
    Graphics,
}

/// The barrier calls a program holds, by what they order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Compute to compute, every access.
    Compute,
    /// Compute to compute, some accesses (unordered access to shader
    /// resource, say): it orders the title's pairs, but the graph does not
    /// forget the work before it.
    Partial,
    /// Everything to everything.
    All,
    /// Graphics stages to graphics stages (a copy to a copy, say).
    Graphics,
}

impl Kind {
    fn order(self) -> Order {
        match self {
            Kind::Compute => Order { after_compute: true, compute: true, all: false },
            Kind::Partial => Order { after_compute: true, compute: false, all: false },
            Kind::All => Order { after_compute: false, compute: true, all: true },
            Kind::Graphics => Order::default(),
        }
    }

    fn orders(self, first: Stage, then: Stage) -> bool {
        match self {
            Kind::Compute | Kind::Partial => first == Stage::Compute && then == Stage::Compute,
            Kind::All => true,
            Kind::Graphics => first == Stage::Graphics && then == Stage::Graphics,
        }
    }
}

#[derive(Clone, Debug)]
enum Op {
    Dispatch(Access, Option<Grid>),
    Barrier(u32, Kind),
    /// Work the graph does not see.
    Other(Stage),
}

#[derive(Clone, Debug, PartialEq)]
enum Out {
    Dispatch(usize),
    Other(usize),
    Barrier(Vec<u32>),
}

fn is_barrier(op: &Op) -> bool {
    matches!(op, Op::Barrier(..))
}

/// The commands recorded for `program`, driven as the layer drives the graph.
fn run(program: &[Op], graph: &mut Graph<u32>) -> Vec<Out> {
    let mut out = Vec::new();
    for (i, op) in program.iter().enumerate() {
        match op {
            Op::Dispatch(access, grid) => {
                if let Some(b) = graph.dispatch(LIST, access, *grid) {
                    out.push(Out::Barrier(b));
                }
                out.push(Out::Dispatch(i));
            }
            Op::Barrier(id, kind) => {
                if let Some(b) = graph.defer(LIST, &[*id], kind.order()) {
                    out.push(Out::Barrier(b));
                }
            }
            Op::Other(_) => {
                if let Some(b) = graph.settle() {
                    out.push(Out::Barrier(b));
                }
                graph.unseen();
                out.push(Out::Other(i));
            }
        }
    }
    if let Some(b) = graph.settle() {
        out.push(Out::Barrier(b));
    }
    graph.unseen();
    out
}

/// What command `i` of the program accesses; other commands are unknown.
fn access_of(program: &[Op], i: usize) -> Access {
    match &program[i] {
        Op::Dispatch(a, _) => a.clone(),
        _ => Access::unknown(),
    }
}

fn stage_of(program: &[Op], i: usize) -> Stage {
    match &program[i] {
        Op::Other(stage) => *stage,
        _ => Stage::Compute,
    }
}

fn kind_of(program: &[Op], id: u32) -> Kind {
    program
        .iter()
        .find_map(|op| match op {
            Op::Barrier(b, kind) if *b == id => Some(*kind),
            _ => None,
        })
        .expect("a barrier of the program")
}

/// Whether the program has a barrier between commands `i` and `j` that
/// orders them.
fn ordered_in_program(program: &[Op], i: usize, j: usize) -> bool {
    let (a, b) = (stage_of(program, i), stage_of(program, j));
    program[i + 1..j].iter().any(|op| matches!(op, Op::Barrier(_, kind) if kind.orders(a, b)))
}

/// Whether the recorded commands have a barrier between the places `a` and
/// `b` that orders commands `i` and `j` of the program.
fn ordered_in_out(program: &[Op], out: &[Out], (a, i): (usize, usize), (b, j): (usize, usize)) -> bool {
    let (si, sj) = (stage_of(program, i), stage_of(program, j));
    out[a + 1..b]
        .iter()
        .any(|o| matches!(o, Out::Barrier(ids) if ids.iter().any(|&id| kind_of(program, id).orders(si, sj))))
}

fn check(program: &[Op]) -> Vec<Out> {
    let mut graph = Graph::default();
    // A list starts with its work before unknown; begin each program from
    // an ordering of all, as after the title's first such barrier.
    graph.on(LIST);
    graph.recorded(Kind::All.order());
    let out = run(program, &mut graph);
    let at = |i: usize| {
        out.iter()
            .position(|o| matches!(o, Out::Dispatch(k) | Out::Other(k) if *k == i))
            .unwrap_or_else(|| panic!("command {i} not recorded: {program:?} -> {out:?}"))
    };
    // 1. Order kept.
    let commands: Vec<usize> = out
        .iter()
        .filter_map(|o| match o {
            Out::Dispatch(k) | Out::Other(k) => Some(*k),
            Out::Barrier(_) => None,
        })
        .collect();
    let expected: Vec<usize> = (0..program.len()).filter(|&i| !is_barrier(&program[i])).collect();
    assert_eq!(commands, expected, "order: {program:?} -> {out:?}");
    // 2. Every barrier once, no earlier than its place.
    let mut ids: Vec<u32> = out
        .iter()
        .flat_map(|o| match o {
            Out::Barrier(b) => b.clone(),
            _ => Vec::new(),
        })
        .collect();
    ids.sort_unstable();
    let mut want: Vec<u32> = program
        .iter()
        .filter_map(|o| match o {
            Op::Barrier(id, _) => Some(*id),
            _ => None,
        })
        .collect();
    want.sort_unstable();
    assert_eq!(ids, want, "barriers: {program:?} -> {out:?}");
    for (p, op) in program.iter().enumerate() {
        let Op::Barrier(id, _) = op else { continue };
        let b = out
            .iter()
            .position(|o| matches!(o, Out::Barrier(v) if v.contains(id)))
            .expect("recorded");
        for i in (0..p).filter(|&i| !is_barrier(&program[i])) {
            assert!(at(i) < b, "barrier {id} recorded before command {i}: {program:?} -> {out:?}");
        }
    }
    // 3. Hazards keep a barrier that orders them.
    for j in (0..program.len()).filter(|&j| !is_barrier(&program[j])) {
        for i in (0..j).filter(|&i| !is_barrier(&program[i])) {
            if !ordered_in_program(program, i, j) || access_of(program, i).hazard(&access_of(program, j)).is_none() {
                continue;
            }
            assert!(
                ordered_in_out(program, &out, (at(i), i), (at(j), j)),
                "hazard between {i} and {j} lost its barrier: {program:?} -> {out:?}"
            );
        }
    }
    // 4. No more barrier calls.
    let calls = out.iter().filter(|o| matches!(o, Out::Barrier(_))).count();
    assert!(calls <= want.len());
    out
}

/// Whether the program has a race: two commands with a hazard and no
/// barrier between them that orders them.
fn racy(program: &[Op]) -> bool {
    (0..program.len()).any(|j| {
        !is_barrier(&program[j])
            && (0..j).any(|i| {
                !is_barrier(&program[i])
                    && !ordered_in_program(program, i, j)
                    && access_of(program, i).hazard(&access_of(program, j)).is_some()
            })
    })
}

/// Memory of `locations` unit cells, for the equivalence check.
type Memory = Vec<u64>;

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// The cells command `i` reads and writes.
fn cells(program: &[Op], i: usize, locations: u64) -> (Vec<u64>, Vec<u64>) {
    let a = access_of(program, i);
    if a.unknown {
        let all: Vec<u64> = (0..locations).collect();
        return (all.clone(), all);
    }
    let of = |spans: &[Span]| -> Vec<u64> {
        (0..locations).filter(|&c| spans.iter().any(|&(s, e)| s <= c && c < e)).collect()
    };
    (of(&a.reads), of(&a.writes))
}

/// What command `i` writes, given what it read.
fn written(i: usize, seen: &[u64]) -> u64 {
    seen.iter().fold(mix(i as u64 + 1), |h, &v| mix(h ^ v))
}

fn start(locations: u64) -> Memory {
    (0..locations).map(|c| mix(1000 + c)).collect()
}

fn sequential(program: &[Op], locations: u64) -> Memory {
    let mut m = start(locations);
    for i in (0..program.len()).filter(|&i| !is_barrier(&program[i])) {
        let (r, w) = cells(program, i, locations);
        let seen: Vec<u64> = r.iter().map(|&c| m[c as usize]).collect();
        let v = written(i, &seen);
        for c in w {
            m[c as usize] = v;
        }
    }
    m
}

/// Runs the recorded commands `commands` (program indices) in the step
/// order `steps` (2k: command k reads, 2k + 1: it writes).
fn run_steps(program: &[Op], commands: &[usize], steps: &[usize], locations: u64) -> Memory {
    let mut m = start(locations);
    let mut seen: Vec<Vec<u64>> = vec![Vec::new(); commands.len()];
    for &step in steps {
        let k = step / 2;
        let (r, w) = cells(program, commands[k], locations);
        if step % 2 == 0 {
            seen[k] = r.iter().map(|&c| m[c as usize]).collect();
        } else {
            let v = written(commands[k], &seen[k]);
            for c in w {
                m[c as usize] = v;
            }
        }
    }
    m
}

/// Step orders the recorded commands allow: a command writes after it
/// reads, and reads after the writes of every command a barrier between
/// them orders it after. Every order up to `limit`, else `sample` random ones.
fn step_orders(after: &[Vec<usize>], rng: &mut Rng, limit: usize, sample: usize) -> Vec<Vec<usize>> {
    let n = after.len();
    let ready = |done: &[bool], step: usize| {
        let k = step / 2;
        !done[step] && if step % 2 == 1 { done[2 * k] } else { after[k].iter().all(|&p| done[2 * p + 1]) }
    };
    fn all(
        done: &mut Vec<bool>,
        now: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
        limit: usize,
        ready: &dyn Fn(&[bool], usize) -> bool,
    ) -> bool {
        if now.len() == done.len() {
            out.push(now.clone());
            return out.len() < limit;
        }
        for step in 0..done.len() {
            if ready(done, step) {
                done[step] = true;
                now.push(step);
                let more = all(done, now, out, limit, ready);
                now.pop();
                done[step] = false;
                if !more {
                    return false;
                }
            }
        }
        true
    }
    let mut out = Vec::new();
    if all(&mut vec![false; 2 * n], &mut Vec::new(), &mut out, limit, &ready) {
        return out;
    }
    (0..sample)
        .map(|_| {
            let mut done = vec![false; 2 * n];
            let mut order = Vec::with_capacity(2 * n);
            while order.len() < 2 * n {
                let can: Vec<usize> = (0..2 * n).filter(|&s| ready(&done, s)).collect();
                let step = can[rng.below(can.len() as u64) as usize];
                done[step] = true;
                order.push(step);
            }
            order
        })
        .collect()
}

/// 5. Every step order the recorded commands allow leaves memory as the
/// program run one command at a time does.
fn equivalent(program: &[Op], out: &[Out], locations: u64, rng: &mut Rng) {
    let want = sequential(program, locations);
    let placed: Vec<(usize, usize)> = out
        .iter()
        .enumerate()
        .filter_map(|(at, o)| match o {
            Out::Dispatch(i) | Out::Other(i) => Some((at, *i)),
            Out::Barrier(_) => None,
        })
        .collect();
    let commands: Vec<usize> = placed.iter().map(|p| p.1).collect();
    let after: Vec<Vec<usize>> = (0..placed.len())
        .map(|k| (0..k).filter(|&p| ordered_in_out(program, out, placed[p], placed[k])).collect())
        .collect();
    for steps in step_orders(&after, rng, 5000, 96) {
        assert_eq!(
            run_steps(program, &commands, &steps, locations),
            want,
            "recorded commands differ from the program in order {steps:?}: {program:?} -> {out:?}"
        );
    }
}

/// xorshift64*.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Unit cells as spans.
fn spans(bits: u32) -> Vec<Span> {
    (0..32u64).filter(|c| bits & 1 << c != 0).map(|c| (c, c + 1)).collect()
}

fn dispatch(reads: u32, writes: u32) -> Op {
    Op::Dispatch(Access { reads: spans(reads), writes: spans(writes), unknown: false }, None)
}

const KINDS: [Kind; 4] = [Kind::Compute, Kind::Partial, Kind::All, Kind::Graphics];

/// The commands a program may hold over `locations` cells.
fn alphabet(locations: u32) -> Vec<Op> {
    let mut ops: Vec<Op> = KINDS.iter().map(|&k| Op::Barrier(0, k)).collect();
    ops.extend([Op::Other(Stage::Compute), Op::Other(Stage::Graphics), Op::Dispatch(Access::unknown(), None)]);
    for r in 0..1u32 << locations {
        for w in 0..1u32 << locations {
            ops.push(dispatch(r, w));
        }
    }
    ops
}

/// Numbers the barriers of a program 0, 1, 2...
fn numbered(mut program: Vec<Op>) -> Vec<Op> {
    let mut n = 0;
    for op in &mut program {
        if let Op::Barrier(id, _) = op {
            *id = n;
            n += 1;
        }
    }
    program
}

fn barrier_calls(out: &[Out]) -> usize {
    out.iter().filter(|o| matches!(o, Out::Barrier(_))).count()
}

#[test]
fn every_short_program_keeps_its_hazards_and_its_results() {
    let ops = alphabet(2);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut programs, mut saved, mut race_free) = (0u64, 0usize, 0u64);
    for len in 1..=4u32 {
        let count = (ops.len() as u64).pow(len);
        for mut n in 0..count {
            let mut program = Vec::with_capacity(len as usize);
            for _ in 0..len {
                program.push(ops[(n % ops.len() as u64) as usize].clone());
                n /= ops.len() as u64;
            }
            let program = numbered(program);
            let out = check(&program);
            if !racy(&program) {
                equivalent(&program, &out, 2, &mut rng);
                race_free += 1;
            }
            saved += program.iter().filter(|o| is_barrier(o)).count() - barrier_calls(&out);
            programs += 1;
        }
    }
    let n = ops.len() as u64;
    assert_eq!(programs, n + n.pow(2) + n.pow(3) + n.pow(4));
    assert!(race_free > programs / 10, "{race_free} of {programs}");
    // The graph does merge: some programs record fewer barrier calls.
    assert!(saved > 0);
}

#[test]
fn random_programs_keep_their_hazards_and_their_results() {
    let mut rng = Rng(0xdead_beef_cafe_f00d);
    let mut checked = 0;
    for _ in 0..4000 {
        let len = 6 + rng.below(13) as usize;
        let mut program = Vec::with_capacity(len);
        for _ in 0..len {
            program.push(match rng.below(24) {
                0..=4 => Op::Barrier(0, Kind::Compute),
                5 => Op::Barrier(0, Kind::Partial),
                6 => Op::Barrier(0, Kind::All),
                7 => Op::Barrier(0, Kind::Graphics),
                8 => Op::Other(Stage::Graphics),
                9 => Op::Other(Stage::Compute),
                10 => Op::Dispatch(Access::unknown(), None),
                _ => dispatch(rng.below(8) as u32, rng.below(8) as u32),
            });
        }
        let program = numbered(program);
        let out = check(&program);
        if !racy(&program) {
            equivalent(&program, &out, 3, &mut rng);
            checked += 1;
        }
    }
    assert!(checked > 100, "too few race-free programs: {checked}");
}

#[test]
fn independent_chain_becomes_one_wave() {
    // Eight dispatches, each writing its own cell, each fenced by the title.
    let mut program = Vec::new();
    for k in 0..8 {
        program.push(dispatch(0, 1 << k));
        program.push(Op::Barrier(0, Kind::Compute));
    }
    program.push(Op::Other(Stage::Graphics));
    let program = numbered(program);
    let out = check(&program);
    assert_eq!(barrier_calls(&out), 1, "{out:?}");
    assert_eq!(out[8], Out::Barrier((0..8).collect()));
    assert!(matches!(out[9], Out::Other(16)));
}

#[test]
fn dependent_chain_keeps_every_barrier() {
    // Each dispatch reads the cell the one before wrote.
    let mut program = vec![dispatch(0, 1)];
    for k in 1..6 {
        program.push(Op::Barrier(0, Kind::Compute));
        program.push(dispatch(1 << (k - 1), 1 << k));
    }
    let program = numbered(program);
    let out = check(&program);
    assert_eq!(barrier_calls(&out), 5);
}

#[test]
fn barriers_that_order_more_than_compute_wait_for_an_ordering_of_all() {
    // A copy, then a barrier from everything: the dispatch after it may
    // read what the copy wrote, and stays behind it.
    let program = numbered(vec![
        Op::Other(Stage::Graphics),
        Op::Barrier(0, Kind::Compute),
        dispatch(0, 1),
        Op::Barrier(0, Kind::All),
        dispatch(0, 2),
    ]);
    let out = check(&program);
    assert_eq!(out, vec![Out::Other(0), Out::Barrier(vec![0]), Out::Dispatch(2), Out::Barrier(vec![1]), Out::Dispatch(4)]);
    // A compute-only barrier there is owed.
    let program = numbered(vec![
        Op::Other(Stage::Graphics),
        Op::Barrier(0, Kind::Compute),
        dispatch(0, 1),
        Op::Barrier(0, Kind::Compute),
        dispatch(0, 2),
    ]);
    let out = check(&program);
    assert_eq!(out, vec![Out::Other(0), Out::Barrier(vec![0]), Out::Dispatch(2), Out::Dispatch(4), Out::Barrier(vec![1])]);
}

#[test]
fn partial_orderings_are_not_forgotten() {
    // The partial barrier is recorded (its dispatch has a hazard), but the
    // graph still knows the first dispatch's write when the next is owed.
    let program = numbered(vec![
        dispatch(0, 1),
        Op::Barrier(0, Kind::Partial),
        dispatch(1, 2),
        Op::Barrier(0, Kind::Compute),
        dispatch(0, 1),
    ]);
    let out = check(&program);
    assert_eq!(barrier_calls(&out), 2, "{out:?}");
}

#[test]
fn hazards_by_kind() {
    let a = |r: u32, w: u32| Access { reads: spans(r), writes: spans(w), unknown: false };
    assert_eq!(a(0, 1).hazard(&a(1, 0)), Some(Hazard::ReadAfterWrite));
    assert_eq!(a(0, 1).hazard(&a(0, 1)), Some(Hazard::WriteAfterWrite));
    assert_eq!(a(1, 0).hazard(&a(0, 1)), Some(Hazard::WriteAfterRead));
    assert_eq!(a(1, 0).hazard(&a(1, 0)), None, "reads after reads");
    assert_eq!(a(1, 2).hazard(&a(4, 8)), None);
    assert_eq!(Access::unknown().hazard(&a(1, 0)), Some(Hazard::Unknown));
    assert_eq!(Access::unknown().hazard(&Access::default()), None, "nothing to order");
    // Half-open spans: touching ends do not meet.
    let s = |reads: Vec<Span>, writes: Vec<Span>| Access { reads, writes, unknown: false };
    assert_eq!(s(vec![], vec![(0, 256)]).hazard(&s(vec![(256, 512)], vec![])), None);
    assert_eq!(s(vec![], vec![(0, 257)]).hazard(&s(vec![(256, 512)], vec![])), Some(Hazard::ReadAfterWrite));
    // Too many spans: joined into fewer that cover every one of them.
    let mut many = Access::default();
    for k in 0..=MOST_SPANS as u64 {
        many.read(k * 16, 4);
    }
    assert!(!many.unknown);
    assert!(many.reads.len() <= MOST_SPANS / 2, "{:?}", many.reads);
    for k in 0..=MOST_SPANS as u64 {
        let one = s(vec![], vec![(k * 16, k * 16 + 4)]);
        assert_eq!(many.hazard(&one), Some(Hazard::WriteAfterRead), "span {k} is still read");
    }
    assert_eq!(many.hazard(&s(vec![], vec![(MOST_SPANS as u64 * 16 + 4, u64::MAX)])), None, "past the last");
}

#[test]
fn joined_spans_cover_every_span_they_join() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..200 {
        let n = (next() % 300) as usize;
        let spans: Vec<Span> = (0..n)
            .map(|_| {
                let at = next() % (1 << 20);
                (at, at + next() % 4096)
            })
            .collect();
        let mut joined = spans.clone();
        coalesce(&mut joined);
        assert!(joined.len() <= MOST_SPANS / 2, "{}", joined.len());
        assert!(joined.windows(2).all(|w| w[0].1 < w[1].0), "in order, apart: {joined:?}");
        for &(s, e) in spans.iter().filter(|s| s.0 < s.1) {
            assert!(joined.iter().any(|&(t, f)| t <= s && e <= f), "({s}, {e}) not covered by {joined:?}");
        }
    }
}

#[test]
fn unknown_work_is_never_moved_past() {
    let program = numbered(vec![
        dispatch(0, 1),
        Op::Barrier(0, Kind::Compute),
        Op::Dispatch(Access::unknown(), None),
        Op::Barrier(0, Kind::Compute),
        dispatch(0, 2),
    ]);
    let out = check(&program);
    assert_eq!(out[1], Out::Barrier(vec![0]));
    assert_eq!(out[3], Out::Barrier(vec![1]), "{out:?}");
}

#[test]
fn same_grid_producer_and_consumer_are_counted_for_fusion() {
    let grid = Some(Grid { groups: [240, 136, 1], threads: [8, 8, 1], pointwise: true });
    let tex = (0x1000_0000u64, 0x1000_0000 + 1920 * 1088 * 8);
    let producer = Access { reads: vec![(0, 64)], writes: vec![tex], unknown: false };
    let consumer = Access { reads: vec![tex], writes: vec![(0x4000_0000, 0x4000_1000)], unknown: false };
    let compute = Kind::Compute.order();
    let mut g: Graph<u32> = Graph::default();
    g.on(LIST);
    g.recorded(Kind::All.order());
    assert!(g.dispatch(LIST, &producer, grid).is_none());
    assert!(g.defer(LIST, &[0], compute).is_none());
    assert_eq!(g.dispatch(LIST, &consumer, grid), Some(vec![0]));
    assert_eq!(g.stats.fusable, 1);
    assert_eq!(g.stats.fusable_bytes, tex.1 - tex.0);
    assert_eq!((g.stats.pointwise, g.stats.pointwise_bytes), (1, tex.1 - tex.0));
    assert_eq!(g.stats.read_after_write, 1);

    // Another grid: a hazard, but no pair.
    assert!(g.defer(LIST, &[1], compute).is_none());
    let other = Some(Grid { groups: [120, 68, 1], threads: [8, 8, 1], pointwise: true });
    let reread = Access { reads: vec![(0x4000_0000, 0x4000_0004)], writes: vec![], unknown: false };
    assert_eq!(g.dispatch(LIST, &reread, other), Some(vec![1]));
    assert_eq!(g.stats.fusable, 1);
    assert_eq!(g.settle(), None);
    // A program that is not pointwise: a pair, not a fusable one.
    let mut blur = grid;
    if let Some(b) = &mut blur {
        b.pointwise = false;
    }
    assert!(g.dispatch(LIST, &producer, grid).is_none());
    assert!(g.defer(LIST, &[2], compute).is_none());
    assert_eq!(g.dispatch(LIST, &consumer, blur), Some(vec![2]));
    assert_eq!((g.stats.fusable, g.stats.pointwise), (2, 1));
    assert_eq!(g.settle(), None);
    assert_eq!(g.stats.offered, 3);
    assert_eq!(g.stats.deferred, 3);
    assert_eq!(g.stats.recorded, 3);
}

#[test]
fn another_list_starts_unknown() {
    let compute = Kind::Compute.order();
    let mut g: Graph<u32> = Graph::default();
    g.on(LIST);
    g.recorded(Kind::All.order());
    assert!(g.dispatch(LIST, &Access::default(), None).is_none());
    assert_eq!(g.settle(), None);
    // The work before a list's first barrier is not known: the barrier is
    // recorded at once.
    assert_eq!(g.defer(LIST + 1, &[4], compute), Some(vec![4]));
    // After it, the next is owed.
    assert_eq!(g.defer(LIST + 1, &[5], compute), None);
    assert!(g.owes());
    assert_eq!(g.settle(), Some(vec![5]));
}

#[path = "sched_tests.rs"]
mod sched_tests;
