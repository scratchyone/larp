//! Texture barriers in the dependence-level scheduler (`super::Window::transition`)
//! and the access of a program that reaches title memory no record names
//! (`crate::render_graph::Unnamed`).
//!
//! A program of dispatches, global barrier calls, calls with texture barriers
//! and other commands is run through a [`Window`] the way `crate::framec`
//! drives it, and what is recorded is checked:
//!
//! 1. Every dispatch and other command is recorded once; other commands keep
//!    their place.
//! 2. Two dispatches with a hazard (read after write, write after write,
//!    write after read; unknown with anything) keep their order, and where
//!    the program had a barrier call that orders them between them (one
//!    with a global barrier), a barrier call stays between them.
//! 3. Every texture barrier is recorded once, and every dispatch with any
//!    access to its texture's memory stays on the side of it the program
//!    had it on: the texture's layout at each access is the program's.
//!    Two texture barriers of one texture keep their order, in two calls.
//! 4. Every global barrier is recorded.

use super::{LevelSink, Window};
use crate::render_graph::{Access, Span, Unnamed};

/// A texture barrier: the texture and the barrier's number in the program.
type Tex = (usize, u32);

#[derive(Clone, Debug)]
enum Op {
    Dispatch(Access),
    /// A call of global barriers alone.
    Barrier(u32),
    /// A call of global barriers (the texture barriers' sync and access, as
    /// `crate::barriers` adds them) and texture barriers.
    Textures(Vec<u32>, Vec<Tex>),
    Other,
}

#[derive(Clone, Debug, PartialEq)]
enum Out {
    Dispatch(usize),
    Barrier(Vec<u32>, Vec<Tex>),
    Other(usize),
}

struct Sink<'a>(&'a mut Vec<Out>);

impl LevelSink<usize, u32, Tex> for Sink<'_> {
    fn barrier(&mut self, barriers: &[u32], textures: &[Tex]) {
        self.0.push(Out::Barrier(barriers.to_vec(), textures.to_vec()));
    }
    fn level(&mut self, nodes: &[usize]) {
        self.0.extend(nodes.iter().map(|&i| Out::Dispatch(i)));
    }
}

/// Texture `t`'s memory: cells 16 + 2t and 17 + 2t.
fn texture(t: usize) -> Span {
    (16 + 2 * t as u64, 18 + 2 * t as u64)
}

fn cells(cs: &[u64]) -> Vec<Span> {
    cs.iter().map(|&c| (c, c + 1)).collect()
}

fn access(reads: &[u64], writes: &[u64]) -> Access {
    Access { reads: cells(reads), writes: cells(writes), unknown: false }
}

/// Reads and writes texture memory: of textures, both their cells.
fn on(reads: &[usize], writes: &[usize], buffers_read: &[u64], buffers_written: &[u64]) -> Access {
    let mut a = access(buffers_read, buffers_written);
    for &t in reads {
        let (s, e) = texture(t);
        a.read(s, e - s);
    }
    for &t in writes {
        let (s, e) = texture(t);
        a.write(s, e - s);
    }
    a
}

fn group_of(a: &Access) -> u64 {
    a.reads.iter().chain(&a.writes).fold(u64::from(a.unknown), |g, s| g * 31 + s.0 + 7)
}

#[derive(Default)]
struct Run {
    out: Vec<Out>,
    counts: super::Counts,
}

fn run(program: &[Op]) -> Run {
    let mut w: Window<usize, u32, Tex> = Window::default();
    let mut r = Run::default();
    let take = |w: &mut Window<usize, u32, Tex>, r: &mut Run| {
        let s = w.take();
        r.counts.add(&s.counts);
        s.emit(&mut Sink(&mut r.out));
    };
    for (i, op) in program.iter().enumerate() {
        match op {
            Op::Dispatch(a) => w.dispatch(a, group_of(a), i),
            Op::Barrier(id) => {
                if let Some(b) = w.barrier(&[*id]) {
                    r.out.push(Out::Barrier(b, Vec::new()));
                }
            }
            Op::Textures(globals, textures) => {
                let held = textures.iter().map(|&x| (texture(x.0), x)).collect();
                if !w.transition(globals, held) {
                    r.out.push(Out::Barrier(globals.clone(), textures.clone()));
                }
            }
            Op::Other => {
                take(&mut w, &mut r);
                r.out.push(Out::Other(i));
            }
        }
    }
    take(&mut w, &mut r);
    r
}

fn meets(a: &Access, span: Span) -> bool {
    a.unknown || a.reads.iter().chain(&a.writes).any(|&(s, e)| s < span.1 && span.0 < e)
}

fn is_call(op: &Op) -> bool {
    matches!(op, Op::Barrier(_) | Op::Textures(..))
}

/// Checks 1 to 4 of `run` against `program`.
fn check(program: &[Op], run: &Run) {
    let out = &run.out;
    let at = |i: usize| {
        let found: Vec<usize> =
            (0..out.len()).filter(|&p| matches!(out[p], Out::Dispatch(k) | Out::Other(k) if k == i)).collect();
        assert_eq!(found.len(), 1, "command {i} recorded {} times: {program:?} -> {out:?}", found.len());
        found[0]
    };
    let commands: Vec<usize> = (0..program.len()).filter(|&i| !is_call(&program[i])).collect();
    assert_eq!(out.iter().filter(|o| !matches!(o, Out::Barrier(..))).count(), commands.len());
    // 1. Other commands keep their place.
    for &j in &commands {
        if matches!(program[j], Op::Other) {
            for &i in &commands {
                assert_eq!(i < j, at(i) < at(j), "{i} moved across other command {j}: {program:?} -> {out:?}");
            }
        }
    }
    let call_between = |a: usize, b: usize| out[a + 1..b].iter().any(|o| matches!(o, Out::Barrier(..)));
    // 2. Hazards keep their order, and their barrier.
    let dispatches: Vec<usize> = commands.iter().copied().filter(|&i| matches!(program[i], Op::Dispatch(_))).collect();
    for (jj, &j) in dispatches.iter().enumerate() {
        for &i in &dispatches[..jj] {
            let (Op::Dispatch(a), Op::Dispatch(b)) = (&program[i], &program[j]) else { unreachable!() };
            if a.hazard(b).is_none() {
                continue;
            }
            assert!(at(i) < at(j), "hazard between {i} and {j} reordered: {program:?} -> {out:?}");
            // (A call of texture barriers that sync nothing else orders
            // only its textures.)
            if program[i + 1..j].iter().any(|o| matches!(o, Op::Barrier(_)) || matches!(o, Op::Textures(g, _) if !g.is_empty())) {
                assert!(call_between(at(i), at(j)), "hazard between {i} and {j} lost its barrier: {program:?} -> {out:?}");
            }
        }
    }
    // 3. Texture barriers: once each, every access on its side, in order.
    let recorded_at = |x: Tex| {
        let found: Vec<usize> =
            (0..out.len()).filter(|&p| matches!(&out[p], Out::Barrier(_, t) if t.contains(&x))).collect();
        assert_eq!(found.len(), 1, "texture barrier {x:?} recorded {} times: {program:?} -> {out:?}", found.len());
        found[0]
    };
    let mut last_of: Vec<Option<usize>> = vec![None; 16];
    for (p, op) in program.iter().enumerate() {
        let Op::Textures(_, textures) = op else { continue };
        for &x in textures {
            let call = recorded_at(x);
            for &d in &dispatches {
                let Op::Dispatch(a) = &program[d] else { unreachable!() };
                if meets(a, texture(x.0)) {
                    assert_eq!(d < p, at(d) < call, "dispatch {d} crossed texture barrier {x:?}: {program:?} -> {out:?}");
                }
            }
            if let Some(before) = last_of[x.0] {
                assert!(before < call, "texture {} transitions reordered or in one call: {program:?} -> {out:?}", x.0);
            }
            last_of[x.0] = Some(call);
        }
    }
    // 4. Every global barrier recorded.
    let recorded: Vec<u32> = out.iter().flat_map(|o| if let Out::Barrier(b, _) = o { b.clone() } else { Vec::new() }).collect();
    for op in program {
        let ids = match op {
            Op::Barrier(id) => vec![*id],
            Op::Textures(g, _) => g.clone(),
            _ => Vec::new(),
        };
        for id in ids {
            assert!(recorded.contains(&id), "barrier {id} not recorded: {program:?} -> {out:?}");
        }
    }
}

/// Whether two dispatches of `program` with a hazard have no call that
/// orders them (one with a global barrier) between them: a race, which the
/// window orders with barrier calls of its own.
fn racy(program: &[Op]) -> bool {
    let orders = |o: &Op| matches!(o, Op::Barrier(_)) || matches!(o, Op::Textures(g, _) if !g.is_empty());
    (0..program.len()).any(|j| {
        (0..j).any(|i| match (&program[i], &program[j]) {
            (Op::Dispatch(a), Op::Dispatch(b)) => {
                a.hazard(b).is_some() && !program[i + 1..j].iter().any(|o| orders(o) || matches!(o, Op::Other))
            }
            _ => false,
        })
    })
}

fn width(c: &super::Counts) -> f64 {
    c.dispatches as f64 / c.levels.max(1) as f64
}

/// Barrier calls the program made, less those recorded.
fn saved(program: &[Op], run: &Run) -> i64 {
    program.iter().filter(|o| is_call(o)).count() as i64 - run.out.iter().filter(|o| matches!(o, Out::Barrier(..))).count() as i64
}

/// A texture barrier call: texture `t`, barrier `id`, with its sync and
/// access as global barrier 100.
fn tex(t: usize, id: u32) -> Op {
    Op::Textures(vec![100], vec![(t, id)])
}

#[test]
fn texture_read_after_write_stays_behind_its_transition() {
    // Written as unordered access, moved to shader resource, read.
    let program = vec![Op::Dispatch(on(&[], &[0], &[], &[])), tex(0, 1), Op::Dispatch(on(&[0], &[], &[], &[2]))];
    let r = run(&program);
    check(&program, &r);
    assert_eq!(r.out, vec![Out::Dispatch(0), Out::Barrier(vec![100], vec![(0, 1)]), Out::Dispatch(2)]);
}

#[test]
fn texture_write_after_read_and_write_after_write_stay_behind_their_transitions() {
    for first in [on(&[0], &[], &[], &[3]), on(&[], &[0], &[], &[])] {
        let program = vec![Op::Dispatch(first), tex(0, 1), Op::Dispatch(on(&[], &[0], &[], &[]))];
        let r = run(&program);
        check(&program, &r);
        assert_eq!(r.out, vec![Out::Dispatch(0), Out::Barrier(vec![100], vec![(0, 1)]), Out::Dispatch(2)]);
    }
}

#[test]
fn a_texture_barrier_orders_buffer_hazards_across_it() {
    // A buffer written, a texture barrier of another texture, the buffer read:
    // the read stays behind a barrier call that holds the texture barrier's
    // sync and access as a global barrier.
    let program = vec![Op::Dispatch(access(&[], &[3])), tex(1, 1), Op::Dispatch(access(&[3], &[]))];
    let r = run(&program);
    check(&program, &r);
    assert_eq!(r.out, vec![Out::Dispatch(0), Out::Barrier(vec![100], vec![(1, 1)]), Out::Dispatch(2)]);
}

#[test]
fn two_transitions_of_one_texture_never_share_a_call() {
    // Back to back with nothing between, then a dispatch of another texture:
    // the second transition goes in a call of its own after the first.
    let program = vec![
        Op::Dispatch(on(&[], &[0], &[], &[])),
        tex(0, 1),
        tex(0, 2),
        Op::Dispatch(on(&[], &[1], &[], &[])),
        tex(0, 3),
    ];
    let r = run(&program);
    check(&program, &r);
}

#[test]
fn unknown_dispatches_stay_on_their_side_of_every_transition() {
    let program = vec![
        Op::Dispatch(on(&[], &[0], &[], &[])),
        tex(0, 1),
        Op::Dispatch(Access::unknown()),
        tex(1, 2),
        Op::Dispatch(on(&[1], &[], &[], &[4])),
    ];
    let r = run(&program);
    check(&program, &r);
}

#[test]
fn a_transition_with_nothing_held_is_recorded_at_once() {
    let program = vec![tex(0, 1), Op::Dispatch(on(&[0], &[], &[], &[]))];
    let r = run(&program);
    check(&program, &r);
    assert_eq!(r.out, vec![Out::Barrier(vec![100], vec![(0, 1)]), Out::Dispatch(1)]);
}

/// A dispatch the way `dispatch_access` resolves a program of the
/// `draw.rs` pattern (reads by address, through views from the heap or
/// through structures; writes through views): all title memory read, its
/// views' writes exact.
fn unnamed(u: Unnamed, writes: &[usize]) -> Access {
    match u.reach(|| false) {
        Ok(true) => {
            let mut a = on(&[], writes, &[], &[]);
            a.read(0, u64::MAX);
            a
        }
        Ok(false) => on(&[], writes, &[], &[]),
        Err(_) => Access::unknown(),
    }
}

#[test]
fn programs_that_reach_unnamed_memory() {
    let walker = Unnamed { by_address: true, structures: true, writes: true, ..Unnamed::default() };
    assert_eq!(walker.reach(|| unreachable!()), Ok(true));
    let heap_reader = Unnamed { heap: true, ..Unnamed::default() };
    assert_eq!(heap_reader.reach(|| unreachable!()), Ok(true));
    // A program that picks views from the heap and stores reads all memory
    // only where its stores are proven to go through no view from the heap.
    let heap_writer = Unnamed { heap: true, writes: true, ..Unnamed::default() };
    assert_eq!(heap_writer.reach(|| false), Ok(true));
    assert_eq!(heap_writer.reach(|| true), Err("may write through heap views"));
    // A store by address writes anywhere; a replacement's code is not the
    // console's.
    assert_eq!(Unnamed { stores_by_address: true, by_address: true, ..walker }.reach(|| false), Err("stores by address"));
    assert_eq!(Unnamed { stores_by_address: true, ..Unnamed::default() }.reach(|| false), Err("stores by address"));
    assert_eq!(Unnamed { replaced: true, ..walker }.reach(|| false), Err("replaced code reaching memory"));
    assert_eq!(Unnamed::default().reach(|| unreachable!()), Ok(false));
    assert_eq!(Unnamed { replaced: true, writes: true, ..Unnamed::default() }.reach(|| unreachable!()), Ok(false));
}

#[test]
fn reading_all_memory_keeps_every_hazard() {
    // A walker of the `draw.rs` pattern reads every write before it and is
    // read-ordered before every write after it, of buffers and textures.
    let walker = unnamed(Unnamed { by_address: true, writes: true, ..Unnamed::default() }, &[3]);
    let program = vec![
        Op::Dispatch(access(&[], &[2])),
        Op::Barrier(1),
        Op::Dispatch(on(&[], &[0], &[], &[])),
        tex(0, 2),
        Op::Dispatch(walker.clone()),
        tex(3, 3),
        Op::Dispatch(access(&[], &[5])),
        Op::Barrier(4),
        Op::Dispatch(on(&[3], &[], &[], &[])),
    ];
    let r = run(&program);
    check(&program, &r);
    let at = |i: usize| r.out.iter().position(|o| *o == Out::Dispatch(i)).expect("recorded");
    assert!(at(0) < at(4) && at(2) < at(4) && at(4) < at(6) && at(4) < at(8));
}

#[test]
fn passes_behind_texture_barriers_merge() {
    // Four post-processing chains, each a pass that writes its texture
    // (reading a buffer), the texture moved to shader resource, a pass that
    // reads it into a second texture, moved too; the title runs them one
    // after another, a texture barrier call after every pass. Then a walker
    // of the `draw.rs` pattern (reads all memory, writes its output
    // texture), and its output moved.
    let mut program = Vec::new();
    let mut id = 0;
    let mut next = || {
        id += 1;
        id
    };
    for step in 0..2 {
        for chain in 0..4 {
            let (src, dst) = (2 * chain, 2 * chain + 1);
            let pass = if step == 0 { on(&[], &[src], &[chain as u64], &[]) } else { on(&[src], &[dst], &[], &[]) };
            program.push(Op::Dispatch(pass));
            program.push(tex(if step == 0 { src } else { dst }, next()));
        }
    }
    let walker = unnamed(Unnamed { by_address: true, structures: true, writes: true, ..Unnamed::default() }, &[8]);
    program.push(Op::Dispatch(walker));
    program.push(tex(8, next()));
    program.push(Op::Other);
    let r = run(&program);
    check(&program, &r);
    let w = width(&r.counts);
    let s = saved(&program, &r);
    eprintln!(
        "passes_behind_texture_barriers_merge: {} dispatches in {} levels (mean width {w:.2}); barrier calls {} in the program, \
         {} recorded ({s} saved)",
        r.counts.dispatches,
        r.counts.levels,
        program.iter().filter(|o| is_call(o)).count(),
        r.out.iter().filter(|o| matches!(o, Out::Barrier(..))).count(),
    );
    assert!(w >= 1.5, "mean width {w}: {:?}", r.out);
    assert!(s > 0, "saved {s}: {:?}", r.out);
}

/// xorshift.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn random_programs_with_texture_barriers_keep_hazards_and_layouts() {
    let mut rng = Rng(0x7e47_b0a7_5c4e_d001);
    let (mut race_free, mut saved_total, mut moved) = (0u64, 0i64, 0u64);
    for _ in 0..20_000 {
        let len = 2 + rng.below(14) as usize;
        let mut program = Vec::with_capacity(len);
        let mut id = 0;
        for _ in 0..len {
            id += 1;
            program.push(match rng.below(16) {
                0 => Op::Other,
                1 => Op::Dispatch(Access::unknown()),
                2..=3 => Op::Barrier(rng.below(3) as u32),
                4..=6 => {
                    // One or two textures (a call names a texture once).
                    let first = rng.below(3) as usize;
                    let mut textures = vec![(first, id * 4)];
                    if rng.below(2) == 0 {
                        textures.push(((first + 1 + rng.below(2) as usize) % 3, id * 4 + 1));
                    }
                    // Some calls are texture barriers alone that sync nothing.
                    let globals = if rng.below(4) == 0 { Vec::new() } else { vec![100 + rng.below(2) as u32] };
                    Op::Textures(globals, textures)
                }
                _ => {
                    let pick = |rng: &mut Rng| {
                        let mut a = Vec::new();
                        for t in 0..3 {
                            if rng.below(4) == 0 {
                                a.push(t);
                            }
                        }
                        a
                    };
                    let (rt, wt) = (pick(&mut rng), pick(&mut rng));
                    let rb: Vec<u64> = (0..4).filter(|_| rng.below(4) == 0).collect();
                    let wb: Vec<u64> = (0..4).filter(|_| rng.below(5) == 0).collect();
                    let mut a = on(&rt, &wt, &rb, &wb);
                    if rng.below(6) == 0 {
                        a.read(0, u64::MAX);
                    }
                    Op::Dispatch(a)
                }
            });
        }
        let r = run(&program);
        check(&program, &r);
        // Without races, no more barrier calls than the program's.
        if !racy(&program) {
            let s = saved(&program, &r);
            assert!(s >= 0, "{s} saved: {program:?} -> {:?}", r.out);
            saved_total += s;
            race_free += 1;
        }
        moved += r.counts.moved;
    }
    assert!(race_free > 2000 && moved > 0 && saved_total > 0, "{race_free} race-free, moved {moved}, saved {saved_total}");
}
