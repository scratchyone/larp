//! The legacy barriers around one call's host ray-tracing builds ([`super::record_jobs`]), as
//! plans of symbolic entries the call turns into `D3D12_RESOURCE_BARRIER`s
//! ([`super::emit_plan`]). Each inner `Vec` is one `ResourceBarrier` call.
//!
//! A call records, in order: the passes that decode inputs and write the top levels' instance
//! descriptions and instance arrays, the copies of the positions, the builds (with their
//! post-build sizes into the call's post-build buffer), and the copies of those sizes into the
//! title's buffers. With `LARP_OPT_BARRIERS` on (the default):
//!
//! - an instance pass waits on the positions' pool only where it must ([`PoolWrites`]): the
//!   first of the call (after any dispatch on the list that read an array), and one whose
//!   array overlaps one written since the pool's last wait. Each pass writes its own top
//!   level's array, so the passes of a call overlap on the card;
//! - the inputs the passes wrote go to the builds' read state in the same call as the wait
//!   before the builds ([`before_builds`]): that wait is a UAV barrier on every resource, which
//!   holds the targeted ones on the instance counters and the pool;
//! - behind the builds one call waits on everything they and the copies of the positions wrote
//!   and takes the post-build buffer to the copy source state ([`after_builds`]), where the
//!   flag used to make three: targeted UAV barriers, then the buffer's transition with a UAV
//!   barrier on every resource, then a last one after the sizes' copies even when there were
//!   none ([`sizes_head`], [`sizes_tail`]).
//!
//! With the flag off every plan is the recording before the flag existed.

/// A resource a plan's entry names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Res {
    /// The sites' counters (the instance passes' misses).
    Counts,
    /// The positions' pool (the bottom levels' copies and the top levels' instance arrays).
    Pool,
}

/// One entry of a plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Bar {
    /// A UAV barrier on every resource (`pResource` NULL).
    AllUav,
    /// A UAV barrier on one resource.
    Uav(Res),
    /// The `i`-th input the call's passes wrote (decoded indices and positions, instance
    /// descriptions), UNORDERED_ACCESS to NON_PIXEL_SHADER_RESOURCE: the builds read it.
    InputRead(usize),
    /// The call's post-build buffer, COMMON to UNORDERED_ACCESS: the builds write it.
    PostIn,
    /// The call's post-build buffer, UNORDERED_ACCESS to COPY_SOURCE: the sizes' copies read it.
    PostOut,
}

/// One `ResourceBarrier` call.
pub(super) type Call = Vec<Bar>;

/// The call that readies `inputs` inputs the passes wrote for the builds, by itself: the
/// counters and the pool waited on, each input in the read state. With the flag on it is
/// recorded only where the call ends before its builds ([`before_builds`] holds it
/// otherwise).
pub(super) fn inputs_ready(inputs: usize) -> Call {
    let mut call = vec![Bar::Uav(Res::Counts), Bar::Uav(Res::Pool)];
    call.extend((0..inputs).map(Bar::InputRead));
    call
}

/// The calls between the passes and the builds: every resource waited on (the builds and the
/// copies of the positions read what shaders wrote earlier on the list, and a copy written in
/// place may have been read by a dispatch before it), the inputs in the read state, and the
/// post-build buffer (`post`) in unordered access.
pub(super) fn before_builds(opt: bool, inputs: usize, post: bool) -> Vec<Call> {
    let mut calls = Vec::with_capacity(2);
    let mut call = vec![Bar::AllUav];
    if opt {
        call.extend((0..inputs).map(Bar::InputRead));
    } else if inputs > 0 {
        calls.push(inputs_ready(inputs));
    }
    if post {
        call.push(Bar::PostIn);
    }
    calls.push(call);
    calls
}

/// The call behind the builds: every resource waited on (the structures, the copies of the
/// positions, the post-build sizes, the scratch), and with the flag on the post-build buffer
/// taken to the copy source state for [`super::give_sizes`] in the same call.
pub(super) fn after_builds(opt: bool, post: bool) -> Call {
    let mut call = vec![Bar::AllUav];
    if opt && post {
        call.push(Bar::PostOut);
    }
    call
}

/// The call [`super::give_sizes`] starts with: the post-build buffer to the copy source state
/// behind a wait on everything. With the flag on [`after_builds`] did both.
pub(super) fn sizes_head(opt: bool, post: bool) -> Option<Call> {
    (!opt && post).then(|| vec![Bar::PostOut, Bar::AllUav])
}

/// The call [`super::give_sizes`] ends with, after `copies` copies of sizes into the title's
/// buffers. With the flag on, none when it copied nothing: the call before it then is
/// [`after_builds`]'s, with no work between.
pub(super) fn sizes_tail(opt: bool, copies: usize) -> Option<Call> {
    (!opt || copies > 0).then(|| vec![Bar::AllUav])
}

/// The pool ranges a call's instance passes wrote since the pool's last UAV barrier.
#[derive(Debug, Default)]
pub(super) struct PoolWrites {
    waited: bool,
    ranges: Vec<(u64, u64)>,
}

impl PoolWrites {
    /// Whether the instance pass about to write the pool's `len` bytes at `at` is to wait on
    /// the pool first: always with the flag off; with it on, the call's first pass (a dispatch
    /// earlier on the list may have read the array) and one whose range overlaps a range
    /// written since the last wait (the same top level twice in a call). The range is noted.
    pub(super) fn wait_before(&mut self, opt: bool, at: u64, len: u64) -> bool {
        let overlaps = self
            .ranges
            .iter()
            .any(|&(a, n)| at < a.saturating_add(n) && a < at.saturating_add(len));
        let wait = !opt || !self.waited || overlaps;
        if wait {
            self.waited = true;
            self.ranges.clear();
        }
        self.ranges.push((at, len));
        wait
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a model of a call's work touches.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum R {
        /// The title's vertices (skinned by shaders earlier on the list).
        Vertices,
        Input(usize),
        /// A range of the positions' pool (an id: equal ids overlap).
        Pool(u32),
        Post,
        Dest,
        Scratch,
        /// The title buffers' slots the sizes are copied into (an id each).
        Shadow(u32),
    }

    /// A barrier entry of the model: a plan's, or the earlier recording's targeted UAV barriers on the
    /// built structures and the post-build buffer.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum E {
        Plan(Bar),
        DestUav,
        PostUav,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Need {
        None,
        /// The builds: every input read, the post-build buffer written.
        Builds,
        /// The sizes' copies: the post-build buffer read.
        Copies,
    }

    #[derive(Debug)]
    enum Ev {
        Work {
            name: &'static str,
            reads: Vec<R>,
            writes: Vec<R>,
            need: Need,
        },
        Call(Vec<E>),
    }

    #[derive(Clone, Copy, Debug)]
    struct Shape {
        /// A decode pass (one input).
        decode: bool,
        /// Top levels with an instance pass (one input each); `same` gives them all one array.
        tops: usize,
        same: bool,
        /// Bottom levels whose positions are copied.
        positions: bool,
        post: bool,
        copies: usize,
    }

    impl Shape {
        fn inputs(&self) -> usize {
            usize::from(self.decode) + self.tops
        }
    }

    fn plan(call: Call) -> Ev {
        Ev::Call(call.into_iter().map(E::Plan).collect())
    }

    /// The pool ranges the model's instance passes write.
    fn array(shape: &Shape, t: usize) -> u32 {
        if shape.same { 0 } else { t as u32 }
    }

    /// The events of one call, in `record_jobs`'s order; `reference` gives the earlier
    /// recording with the flag on in place of the plans.
    fn timeline(shape: Shape, opt: bool, reference: bool) -> Vec<Ev> {
        let pools: Vec<R> = (0..shape.tops.max(1) as u32)
            .map(R::Pool)
            .chain([R::Pool(100)])
            .collect();
        let shadows: Vec<R> = (0..shape.copies.max(1) as u32).map(R::Shadow).collect();
        let mut ev = vec![Ev::Work {
            name: "earlier on the list",
            reads: [&pools[..], &shadows[..], &[R::Dest]].concat(),
            writes: vec![R::Vertices, R::Scratch, R::Dest],
            need: Need::None,
        }];
        let mut input = 0;
        if shape.decode {
            // (It reads the title's packed indices or quantised positions, which no shader
            // writes.)
            ev.push(Ev::Work {
                name: "decode",
                reads: vec![],
                writes: vec![R::Input(input)],
                need: Need::None,
            });
            input += 1;
        }
        let mut writes = PoolWrites::default();
        for t in 0..shape.tops {
            let a = array(&shape, t);
            if reference || writes.wait_before(opt, u64::from(a) * 64, 64) {
                ev.push(Ev::Call(vec![E::Plan(Bar::Uav(Res::Pool))]));
            }
            ev.push(Ev::Work {
                name: "instances",
                reads: vec![],
                writes: vec![R::Input(input), R::Pool(a)],
                need: Need::None,
            });
            input += 1;
        }
        let inputs = shape.inputs();
        if reference {
            if inputs > 0 {
                ev.push(plan(inputs_ready(inputs)));
            }
            ev.push(plan(before_builds(false, 0, shape.post).remove(0)));
        } else {
            for call in before_builds(opt, inputs, shape.post) {
                ev.push(plan(call));
            }
        }
        if shape.positions {
            ev.push(Ev::Work {
                name: "positions",
                reads: (0..inputs).map(R::Input).chain([R::Vertices]).collect(),
                writes: vec![R::Pool(100)],
                need: Need::None,
            });
        }
        let mut built = vec![R::Dest, R::Scratch];
        if shape.post {
            built.push(R::Post);
        }
        ev.push(Ev::Work {
            name: "builds",
            reads: (0..inputs)
                .map(R::Input)
                .chain([R::Vertices, R::Dest])
                .collect(),
            writes: built,
            need: Need::Builds,
        });
        if reference {
            let mut after = vec![E::DestUav];
            if shape.post {
                after.push(E::PostUav);
            }
            ev.push(Ev::Call(after));
            if shape.post {
                ev.push(Ev::Call(vec![E::Plan(Bar::PostOut), E::Plan(Bar::AllUav)]));
            }
        } else {
            ev.push(plan(after_builds(opt, shape.post)));
            if let Some(call) = sizes_head(opt, shape.post) {
                ev.push(plan(call));
            }
        }
        if shape.post {
            for c in 0..shape.copies as u32 {
                ev.push(Ev::Work {
                    name: "sizes",
                    reads: vec![R::Post],
                    writes: vec![R::Shadow(c)],
                    need: Need::Copies,
                });
            }
        }
        let copies = if shape.post { shape.copies } else { 0 };
        let tail = if reference {
            Some(vec![Bar::AllUav])
        } else {
            sizes_tail(opt, copies)
        };
        if let Some(call) = tail {
            ev.push(plan(call));
        }
        ev.push(Ev::Work {
            name: "after the call (traces, positions, the next builds)",
            reads: [&pools[..], &shadows[..], &[R::Dest]].concat(),
            writes: vec![R::Scratch, R::Dest],
            need: Need::None,
        });
        ev
    }

    fn covers(e: &E, r: R) -> bool {
        match (e, r) {
            (E::Plan(Bar::AllUav), _) => true,
            (E::Plan(Bar::Uav(Res::Pool)), R::Pool(_)) => true,
            (E::Plan(Bar::InputRead(i)), R::Input(j)) => *i == j,
            (E::Plan(Bar::PostIn | Bar::PostOut), R::Post) => true,
            (E::DestUav, R::Dest) | (E::PostUav, R::Post) => true,
            _ => false,
        }
    }

    fn conflicts(a: R, b: R) -> bool {
        a == b
    }

    /// Every pair of work items that touch one resource with a write between them has a call
    /// between them that orders the resource, and every transition starts from the state the
    /// resource is in, with the builds and the copies finding the states they need. The
    /// problems found, as text.
    fn check(ev: &[Ev]) -> Vec<String> {
        let mut problems = Vec::new();
        let mut post = "COMMON";
        let mut inputs: Vec<&str> = vec!["UNORDERED_ACCESS"; 8];
        for (i, e) in ev.iter().enumerate() {
            match e {
                Ev::Call(entries) => {
                    for entry in entries {
                        match entry {
                            E::Plan(Bar::PostIn) => {
                                if post != "COMMON" {
                                    problems.push(format!("PostIn from {post}"));
                                }
                                post = "UNORDERED_ACCESS";
                            }
                            E::Plan(Bar::PostOut) => {
                                if post != "UNORDERED_ACCESS" {
                                    problems.push(format!("PostOut from {post}"));
                                }
                                post = "COPY_SOURCE";
                            }
                            E::Plan(Bar::InputRead(k)) => {
                                if inputs[*k] != "UNORDERED_ACCESS" {
                                    problems.push(format!("input {k} to read from {}", inputs[*k]));
                                }
                                inputs[*k] = "NON_PIXEL_SHADER_RESOURCE";
                            }
                            _ => {}
                        }
                    }
                }
                Ev::Work {
                    name,
                    reads,
                    writes,
                    need,
                } => {
                    match need {
                        Need::Builds => {
                            for r in reads {
                                if let R::Input(k) = r
                                    && inputs[*k] != "NON_PIXEL_SHADER_RESOURCE"
                                {
                                    problems
                                        .push(format!("builds read input {k} in {}", inputs[*k]));
                                }
                            }
                            if writes.contains(&R::Post) && post != "UNORDERED_ACCESS" {
                                problems
                                    .push(format!("builds write the post-build buffer in {post}"));
                            }
                        }
                        Need::Copies if post != "COPY_SOURCE" => {
                            problems.push(format!("copies read the post-build buffer in {post}"));
                        }
                        _ => {}
                    }
                    for (j, earlier) in ev[..i].iter().enumerate() {
                        let Ev::Work {
                            name: before,
                            reads: r0,
                            writes: w0,
                            ..
                        } = earlier
                        else {
                            continue;
                        };
                        let mut hazards = Vec::new();
                        for &w in w0 {
                            hazards.extend(
                                reads
                                    .iter()
                                    .chain(writes)
                                    .filter(|&&x| conflicts(w, x))
                                    .copied(),
                            );
                        }
                        for &r in r0 {
                            hazards.extend(writes.iter().filter(|&&x| conflicts(r, x)).copied());
                        }
                        for r in hazards {
                            let ordered = ev[j + 1..i].iter().any(|c| match c {
                                Ev::Call(entries) => entries.iter().any(|e| covers(e, r)),
                                Ev::Work { .. } => false,
                            });
                            if !ordered {
                                problems.push(format!("{before} -> {name} on {r:?} unordered"));
                            }
                        }
                    }
                }
            }
        }
        problems
    }

    fn calls(ev: &[Ev]) -> usize {
        ev.iter().filter(|e| matches!(e, Ev::Call(_))).count()
    }

    fn shapes() -> Vec<Shape> {
        let mut all = Vec::new();
        for decode in [false, true] {
            for tops in [0, 1, 3] {
                for same in [false, true] {
                    for positions in [false, true] {
                        for post in [false, true] {
                            for copies in [0, 2] {
                                all.push(Shape {
                                    decode,
                                    tops,
                                    same,
                                    positions,
                                    post,
                                    copies,
                                });
                            }
                        }
                    }
                }
            }
        }
        all
    }

    #[test]
    fn every_plan_orders_every_hazard_and_keeps_states_valid() {
        for shape in shapes() {
            for opt in [false, true] {
                let problems = check(&timeline(shape, opt, false));
                assert!(problems.is_empty(), "{shape:?} opt {opt}: {problems:?}");
            }
        }
    }

    #[test]
    fn the_earlier_recording_passes_the_same_check() {
        for shape in shapes() {
            let problems = check(&timeline(shape, true, true));
            assert!(problems.is_empty(), "{shape:?}: {problems:?}");
        }
    }

    #[test]
    fn the_check_finds_a_missing_wait() {
        let shape = Shape {
            decode: false,
            tops: 1,
            same: false,
            positions: true,
            post: true,
            copies: 0,
        };
        let mut ev = timeline(shape, true, false);
        // The wait behind the builds, with the transition kept.
        let at = ev
            .iter()
            .position(|e| matches!(e, Ev::Call(c) if c.contains(&E::Plan(Bar::PostOut))))
            .unwrap();
        ev[at] = Ev::Call(vec![E::Plan(Bar::PostOut)]);
        let problems = check(&ev);
        assert!(
            problems
                .iter()
                .any(|p| p.contains("builds -> after the call") && p.contains("Dest")),
            "{problems:?}"
        );
        assert!(
            problems
                .iter()
                .any(|p| p.contains("positions -> after the call")),
            "{problems:?}"
        );
    }

    #[test]
    fn the_check_finds_overlapping_arrays_left_unordered() {
        let shape = Shape {
            decode: false,
            tops: 2,
            same: true,
            positions: false,
            post: false,
            copies: 0,
        };
        let mut ev = timeline(shape, true, false);
        let second = ev
            .iter()
            .enumerate()
            .filter(|(_, e)| matches!(e, Ev::Call(c) if c == &vec![E::Plan(Bar::Uav(Res::Pool))]))
            .map(|(i, _)| i)
            .nth(1)
            .expect("a second wait on the pool for the same array");
        ev.remove(second);
        assert!(
            check(&ev)
                .iter()
                .any(|p| p.contains("instances -> instances on Pool(0)"))
        );
    }

    #[test]
    fn the_check_finds_a_transition_from_the_wrong_state() {
        let shape = Shape {
            decode: true,
            tops: 0,
            same: false,
            positions: false,
            post: true,
            copies: 1,
        };
        let mut ev = timeline(shape, true, false);
        ev.insert(ev.len() - 1, plan(vec![Bar::PostOut]));
        assert!(
            check(&ev)
                .iter()
                .any(|p| p.contains("PostOut from COPY_SOURCE"))
        );
    }

    #[test]
    fn the_flag_on_records_fewer_calls_than_before_for_every_shape() {
        for shape in shapes() {
            let ours = calls(&timeline(shape, true, false));
            let theirs = calls(&timeline(shape, true, true));
            assert!(ours < theirs, "{shape:?}: {ours} >= {theirs}");
        }
    }

    #[test]
    fn the_flag_off_is_the_recording_before_the_flag() {
        assert_eq!(
            before_builds(false, 2, true),
            vec![inputs_ready(2), vec![Bar::AllUav, Bar::PostIn]]
        );
        assert_eq!(before_builds(false, 0, false), vec![vec![Bar::AllUav]]);
        assert_eq!(after_builds(false, true), vec![Bar::AllUav]);
        assert_eq!(
            sizes_head(false, true),
            Some(vec![Bar::PostOut, Bar::AllUav])
        );
        assert_eq!(sizes_head(false, false), None);
        assert_eq!(sizes_tail(false, 0), Some(vec![Bar::AllUav]));
        let mut w = PoolWrites::default();
        assert!((0..4).all(|i| w.wait_before(false, i * 64, 64)));
    }

    #[test]
    fn typical_calls_record_fewer_barrier_calls() {
        // A top level, no compaction: 5 calls before (pool, inputs, before, after, tail).
        let tlas = Shape {
            decode: false,
            tops: 1,
            same: false,
            positions: false,
            post: false,
            copies: 0,
        };
        assert_eq!(
            (
                calls(&timeline(tlas, true, true)),
                calls(&timeline(tlas, true, false))
            ),
            (5, 3)
        );
        // Bottom-level builds with compaction sizes copied out: 4 calls to 3.
        let blas = Shape {
            decode: false,
            tops: 0,
            same: false,
            positions: true,
            post: true,
            copies: 3,
        };
        assert_eq!(
            (
                calls(&timeline(blas, true, true)),
                calls(&timeline(blas, true, false))
            ),
            (4, 3)
        );
        // Packed inputs decoded, compaction asked but no size given back: 5 calls to 2.
        let packed = Shape {
            decode: true,
            tops: 0,
            same: false,
            positions: true,
            post: true,
            copies: 0,
        };
        assert_eq!(
            (
                calls(&timeline(packed, true, true)),
                calls(&timeline(packed, true, false))
            ),
            (5, 2)
        );
    }

    #[test]
    fn the_opt_plans_merge_what_was_split() {
        assert_eq!(
            before_builds(true, 2, true),
            vec![vec![
                Bar::AllUav,
                Bar::InputRead(0),
                Bar::InputRead(1),
                Bar::PostIn
            ]]
        );
        assert_eq!(after_builds(true, true), vec![Bar::AllUav, Bar::PostOut]);
        assert_eq!(after_builds(true, false), vec![Bar::AllUav]);
        assert_eq!(sizes_head(true, true), None);
        assert_eq!(sizes_tail(true, 0), None);
        assert_eq!(sizes_tail(true, 1), Some(vec![Bar::AllUav]));
    }

    #[test]
    fn pool_waits_only_for_the_first_pass_and_overlaps() {
        let mut w = PoolWrites::default();
        assert!(
            w.wait_before(true, 0, 256),
            "the first pass waits on earlier readers"
        );
        assert!(!w.wait_before(true, 256, 256), "disjoint");
        assert!(!w.wait_before(true, 1024, 64), "disjoint");
        assert!(w.wait_before(true, 300, 8), "overlaps the second");
        // The wait ordered everything before it: only the range since then counts.
        assert!(!w.wait_before(true, 0, 256));
        assert!(
            w.wait_before(true, 304, 4),
            "overlaps the range noted at the last wait"
        );
    }

    #[test]
    fn pool_ranges_that_touch_do_not_overlap() {
        let mut w = PoolWrites::default();
        assert!(w.wait_before(true, 64, 64));
        assert!(!w.wait_before(true, 128, 64));
        assert!(!w.wait_before(true, 0, 64));
        assert!(w.wait_before(true, 127, 1));
        assert!(
            !w.wait_before(true, u64::MAX - 8, 16),
            "no overflow at the top"
        );
    }
}
