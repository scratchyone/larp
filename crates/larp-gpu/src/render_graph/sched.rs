//! Dependence-level scheduling of a run of the title's compute dispatches,
//! for `LARP_FRAMEC_SCHED=1` (default off).
//!
//! A [`Window`] holds the dispatches the title recorded on one host list
//! since the last command the window does not see, with the global barrier
//! calls between them, without recording any of it. Each dispatch gets a
//! *level*: one more than the highest level of an earlier dispatch it has a
//! hazard with ([`Access::hazard`]: read after write, write after write,
//! write after read on exact spans; an unknown access has a hazard with
//! every access that is not empty). When the window is taken
//! ([`Window::take`]) its dispatches come out level by level, with one
//! barrier call between two levels: every barrier the title recorded in
//! the window, merged into one call. Within a level no two dispatches have
//! a hazard, so they run as one wave; the title's barriers between them,
//! which ordered work with nothing in common, are gone. Within a level the
//! dispatches are grouped by pipeline (fewer pipeline switches).
//!
//! Exactness. For every two commands the title ordered with a barrier and
//! that have a hazard, the recorded commands keep a barrier between them
//! that orders at least as much (the merge of all the window's barriers):
//! - two dispatches of the window: different levels, the earlier first;
//! - the work before the window (unknown to it) and a dispatch recorded
//!   after one of the window's barriers: such a dispatch is at level one or
//!   more ([`Window::barrier`]), and a barrier is recorded before level one
//!   ([`Schedule::first`]);
//! - a dispatch with a barrier after it in the window and the work after
//!   the window: either a later level follows it, behind a barrier, or the
//!   barrier goes after the last level ([`Schedule::trailing`]).
//!   Dispatches with a hazard that the title did not order (a race) keep
//!   their order and are put on different levels too.
//!
//! On a window free of such races no more barrier calls are recorded than
//! the title made: a dispatch's level is never more than the count of the
//! window's barriers before it. The symbolic suite (`sched_tests`) checks
//! all of this, and that every interleaving the recorded barriers allow
//! leaves memory as the title's program run one command at a time does.
//!
//! Texture barriers ([`Window::transition`]). A title call with texture
//! barriers is taken in too: its global barriers (and each texture
//! barrier's sync and access, as a global barrier) join the merged barrier,
//! and each texture barrier, which changes its texture's layout, goes once,
//! in the barrier call before one level: the lowest above every dispatch
//! held before it with any access to the texture's memory, and above the
//! texture's last transition; a dispatch after it with any access to that
//! memory is at that level or above. So every access to the texture keeps
//! its side of each of its transitions, and two transitions of one texture
//! never share a call. A transition to a level no dispatch is at gets a
//! barrier call of its own there (after the last level: after them all).
//!
//! A level is a unit of its own ([`Level`]): the dispatches, and whether a
//! barrier goes before it. A [`LevelSink`] records it; the plain one
//! records the dispatches one by one; another backend (a work graph) may
//! take the whole level.

use super::{Access, Span};
use std::collections::BTreeMap;

/// Past this many segments under one access, the segments are joined into
/// one with the highest levels of them all: more order, never less.
const MOST_SEGMENTS: usize = 16;

/// The highest level that wrote and that read each byte of title memory, in
/// disjoint segments: start -> (end, write level, read level); -1: none.
#[derive(Debug, Default)]
struct Levels {
    segs: BTreeMap<u64, (u64, i64, i64)>,
}

impl Levels {
    /// The highest `f(write, read)` of the segments that meet `[s, e)`, or -1.
    fn most(&self, (s, e): Span, f: impl Fn(i64, i64) -> i64) -> i64 {
        let mut m = -1;
        if let Some((_, &(end, w, r))) = self.segs.range(..s).next_back()
            && end > s
        {
            m = m.max(f(w, r));
        }
        for (_, &(_, w, r)) in self.segs.range(s..e) {
            m = m.max(f(w, r));
        }
        m
    }

    /// Splits the segment that holds `x` inside it at `x`.
    fn split(&mut self, x: u64) {
        let Some((&k, &(end, w, r))) = self.segs.range(..x).next_back() else { return };
        if end > x {
            self.segs.insert(k, (x, w, r));
            self.segs.insert(x, (end, w, r));
        }
    }

    /// Raises the write (or read) level of `[s, e)` to at least `level`.
    fn raise(&mut self, (s, e): Span, write: bool, level: i64) {
        if s >= e {
            return;
        }
        self.split(s);
        self.split(e);
        let keys: Vec<u64> = self.segs.range(s..e).map(|(&k, _)| k).collect();
        let mut gaps = Vec::new();
        let mut at = s;
        for &k in &keys {
            if k > at {
                gaps.push((at, k));
            }
            let seg = self.segs.get_mut(&k).expect("a segment");
            if write {
                seg.1 = seg.1.max(level);
            } else {
                seg.2 = seg.2.max(level);
            }
            at = seg.0;
        }
        if at < e {
            gaps.push((at, e));
        }
        for (a, b) in gaps {
            self.segs.insert(a, if write { (b, level, -1) } else { (b, -1, level) });
        }
        if keys.len() > MOST_SEGMENTS {
            let (mut w, mut r) = (-1, -1);
            let all: Vec<u64> = self.segs.range(s..e).map(|(&k, _)| k).collect();
            for k in all {
                let (_, sw, sr) = self.segs.remove(&k).expect("a segment");
                (w, r) = (w.max(sw), r.max(sr));
            }
            self.segs.insert(s, (e, w, r));
        }
    }
}

/// A dispatch held by the window.
#[derive(Debug)]
struct Held<N> {
    level: i64,
    /// What it is grouped by within its level (its pipeline).
    group: u64,
    node: N,
}

/// What a window did, counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Windows taken, and their dispatches.
    pub(crate) windows: u64,
    pub(crate) dispatches: u64,
    /// Of them, dispatches with an unknown access.
    pub(crate) unknown: u64,
    /// Title barrier calls the windows took in, and barrier calls recorded
    /// for them.
    pub(crate) absorbed: u64,
    pub(crate) recorded: u64,
    /// Levels recorded, and the dispatches recorded at another place among
    /// the window's than the title's.
    pub(crate) levels: u64,
    pub(crate) moved: u64,
    /// Pipeline switches between consecutive dispatches, in the title's
    /// order and as recorded.
    pub(crate) switches_title: u64,
    pub(crate) switches: u64,
}

impl Counts {
    pub(crate) fn add(&mut self, o: &Counts) {
        self.windows += o.windows;
        self.dispatches += o.dispatches;
        self.unknown += o.unknown;
        self.absorbed += o.absorbed;
        self.recorded += o.recorded;
        self.levels += o.levels;
        self.moved += o.moved;
        self.switches_title += o.switches_title;
        self.switches += o.switches;
    }
}

/// Dispatches and barrier calls of one host list, held to be recorded in
/// levels. `N`: a dispatch as the sink records it; `T`: a barrier; `X`: a
/// texture barrier.
#[derive(Debug)]
pub(crate) struct Window<N, T, X = ()> {
    held: Vec<Held<N>>,
    /// Every barrier taken in, once.
    barriers: Vec<T>,
    absorbed: u64,
    /// The lowest level of a dispatch with a hazard with the work before the
    /// window: one once a barrier was taken in (that work is unknown).
    floor: i64,
    /// The lowest level of a dispatch that is not empty: one more than the
    /// last unknown dispatch's.
    after_unknown: i64,
    /// The highest level of a dispatch that is not empty.
    top: i64,
    /// The dispatches before the last barrier taken in: `held[..fenced]`.
    fenced: usize,
    levels: Levels,
    /// The level of the last transition of each byte of title memory, as
    /// [`Levels`]' write level.
    moves: Levels,
    /// The texture barriers taken in, each with the level it goes before.
    transitions: Vec<(i64, X)>,
    unknown: u64,
}

impl<N, T, X> Default for Window<N, T, X> {
    fn default() -> Self {
        Window {
            held: Vec::new(),
            barriers: Vec::new(),
            absorbed: 0,
            floor: 0,
            after_unknown: 0,
            top: -1,
            fenced: 0,
            levels: Levels::default(),
            moves: Levels::default(),
            transitions: Vec::new(),
            unknown: 0,
        }
    }
}

/// One level: its dispatches, none with a hazard with another, whether
/// the window's barrier is recorded before them, and the texture barriers
/// recorded in that call (a level of texture barriers alone has no
/// dispatches).
#[derive(Debug)]
pub(crate) struct Level<N, X = ()> {
    pub(crate) barrier: bool,
    pub(crate) textures: Vec<X>,
    pub(crate) nodes: Vec<N>,
}

/// A window taken: its levels in order, the merged barrier, and whether it
/// is recorded after the last level too.
#[derive(Debug)]
pub(crate) struct Schedule<N, T, X = ()> {
    pub(crate) levels: Vec<Level<N, X>>,
    pub(crate) barriers: Vec<T>,
    pub(crate) trailing: bool,
    pub(crate) counts: Counts,
}

/// Records a [`Schedule`]: the merged barrier where it goes, with the
/// texture barriers that go there, then each level's dispatches.
pub(crate) trait LevelSink<N, T, X = ()> {
    fn barrier(&mut self, barriers: &[T], textures: &[X]);
    fn level(&mut self, nodes: &[N]);
}

impl<N, T, X> Schedule<N, T, X> {
    /// Hands the schedule to `sink`, in order.
    pub(crate) fn emit(&self, sink: &mut impl LevelSink<N, T, X>) {
        for level in &self.levels {
            if level.barrier {
                sink.barrier(&self.barriers, &level.textures);
            }
            if !level.nodes.is_empty() {
                sink.level(&level.nodes);
            }
        }
        if self.trailing {
            sink.barrier(&self.barriers, &[]);
        }
    }

    /// Whether a barrier goes before the first level.
    #[cfg(test)]
    pub(crate) fn first(&self) -> bool {
        self.levels.first().is_some_and(|l| l.barrier)
    }
}

impl<N, T: Clone + PartialEq, X> Window<N, T, X> {
    pub(crate) fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    pub(crate) fn len(&self) -> usize {
        self.held.len()
    }

    /// The title's barrier call `barriers`: taken in (`None`), or, with no
    /// dispatch held, handed back to be recorded now.
    pub(crate) fn barrier(&mut self, barriers: &[T]) -> Option<Vec<T>> {
        if self.held.is_empty() {
            return Some(barriers.to_vec());
        }
        for b in barriers {
            if !self.barriers.contains(b) {
                self.barriers.push(b.clone());
            }
        }
        self.absorbed += 1;
        self.floor = 1;
        self.fenced = self.held.len();
        None
    }

    /// The title's barrier call of the global barriers `barriers` (with its
    /// texture barriers' sync and access as global barriers) and the texture
    /// barriers `textures`, each with the span of title memory its texture
    /// lies in: taken in (true), or, with no dispatch held, not (false: the
    /// caller records it as it is).
    pub(crate) fn transition(&mut self, barriers: &[T], textures: Vec<(Span, X)>) -> bool {
        if self.barrier(barriers).is_some() {
            return false;
        }
        for (span, x) in textures {
            debug_assert!(span.0 < span.1, "a texture span is [start, end): {span:?}");
            let level = 1
                .max(self.after_unknown)
                .max(self.levels.most(span, |w, r| w.max(r)) + 1)
                .max(self.moves.most(span, |w, _| w) + 1);
            // What follows with any access to the memory is at `level` or
            // above: as if written just below it.
            self.levels.raise(span, true, level - 1);
            self.moves.raise(span, true, level);
            self.top = self.top.max(level - 1);
            self.transitions.push((level, x));
        }
        true
    }

    /// A dispatch with `access`, grouped by `group`, to hold.
    pub(crate) fn dispatch(&mut self, access: &Access, group: u64, node: N) {
        let level = if access.is_empty() {
            0
        } else if access.unknown {
            self.unknown += 1;
            self.floor.max(self.after_unknown).max(self.top + 1)
        } else {
            let mut l = self.floor.max(self.after_unknown);
            for &r in &access.reads {
                l = l.max(self.levels.most(r, |w, _| w) + 1);
            }
            for &w in &access.writes {
                l = l.max(self.levels.most(w, |w, r| w.max(r)) + 1);
            }
            l
        };
        if !access.is_empty() {
            self.top = self.top.max(level);
            if access.unknown {
                self.after_unknown = level + 1;
            } else {
                for &r in &access.reads {
                    self.levels.raise(r, false, level);
                }
                for &w in &access.writes {
                    self.levels.raise(w, true, level);
                }
            }
        }
        self.held.push(Held { level, group, node });
    }

    /// The dispatches held, in levels, and the window emptied.
    pub(crate) fn take(&mut self) -> Schedule<N, T, X> {
        let w = std::mem::take(self);
        let mut counts = Counts {
            windows: u64::from(!w.held.is_empty()),
            dispatches: w.held.len() as u64,
            unknown: w.unknown,
            absorbed: w.absorbed,
            ..Counts::default()
        };
        counts.switches_title = w.held.windows(2).filter(|p| p[0].group != p[1].group).count() as u64;
        let mut order: Vec<usize> = (0..w.held.len()).collect();
        order.sort_by_key(|&i| (w.held[i].level, w.held[i].group, i));
        counts.moved = order.iter().enumerate().filter(|&(at, &i)| at != i).count() as u64;
        counts.switches = order.windows(2).filter(|p| w.held[p[0]].group != w.held[p[1]].group).count() as u64;
        let merged = !w.barriers.is_empty();
        let last = order.last().map(|&i| w.held[i].level);
        let mut transitions = w.transitions;
        transitions.sort_by_key(|t| t.0);
        // A transition above the last level puts a barrier call after them all.
        let moved_after = transitions.last().is_some_and(|t| Some(t.0) > last);
        let trailing = merged && !moved_after && order.iter().any(|&i| i < w.fenced && Some(w.held[i].level) == last);
        let mut levels: Vec<Level<N, X>> = Vec::new();
        let mut at_level = None;
        let mut nodes: Vec<Option<N>> = w.held.iter().map(|_| None).collect();
        let mut levels_of = Vec::with_capacity(w.held.len());
        for (i, h) in w.held.into_iter().enumerate() {
            levels_of.push(h.level);
            nodes[i] = Some(h.node);
        }
        let mut moves = transitions.into_iter().peekable();
        // The level `level` begins: its barrier call, with the texture
        // barriers that go before it.
        let open = |moves: &mut std::iter::Peekable<std::vec::IntoIter<(i64, X)>>,
                    levels: &mut Vec<Level<N, X>>,
                    at_level: &mut Option<i64>,
                    level: i64| {
            let mut textures = Vec::new();
            while let Some(t) = moves.next_if(|t| t.0 == level) {
                textures.push(t.1);
            }
            let barrier = !textures.is_empty() || (merged && (at_level.is_some() || level > 0));
            levels.push(Level { barrier, textures, nodes: Vec::new() });
            *at_level = Some(level);
        };
        for i in order {
            let level = levels_of[i];
            if at_level != Some(level) {
                // Transitions to levels no dispatch is at, each its own call.
                while let Some(t) = moves.peek().map(|t| t.0).filter(|&t| t < level) {
                    open(&mut moves, &mut levels, &mut at_level, t);
                }
                open(&mut moves, &mut levels, &mut at_level, level);
            }
            levels.last_mut().expect("a level").nodes.push(nodes[i].take().expect("each once"));
        }
        while let Some(t) = moves.peek().map(|t| t.0) {
            open(&mut moves, &mut levels, &mut at_level, t);
        }
        counts.levels = levels.iter().filter(|l| !l.nodes.is_empty()).count() as u64;
        counts.recorded = levels.iter().filter(|l| l.barrier).count() as u64 + u64::from(trailing);
        Schedule { levels, barriers: w.barriers, trailing, counts }
    }
}

#[cfg(test)]
#[path = "sched_texture_tests.rs"]
mod texture_tests;
