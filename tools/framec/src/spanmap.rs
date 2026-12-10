// SPDX-License-Identifier: GPL-3.0-or-later
//! Interval index over byte addresses: disjoint `[start, end)` pieces, each
//! with a value. Assigning a range splits the pieces it cuts, so a query
//! answers exactly per byte.

use std::collections::BTreeMap;

/// A byte range `[start, end)`.
pub type Span = (u64, u64);

/// Disjoint pieces of the address space, each carrying a `T`.
#[derive(Clone, Debug, Default)]
pub struct SpanMap<T> {
    m: BTreeMap<u64, (u64, T)>,
}

impl<T: Clone> SpanMap<T> {
    pub fn new() -> Self {
        SpanMap { m: BTreeMap::new() }
    }

    pub fn len(&self) -> usize {
        self.m.len()
    }

    pub fn is_empty(&self) -> bool {
        self.m.is_empty()
    }

    /// Every piece in order.
    pub fn iter(&self) -> impl Iterator<Item = (u64, u64, &T)> {
        self.m.iter().map(|(&s, (e, v))| (s, *e, v))
    }

    /// Calls `f(start, end, value)` for each piece overlapping `[s, e)`,
    /// clipped to it, in address order.
    pub fn query(&self, s: u64, e: u64, mut f: impl FnMut(u64, u64, &T)) {
        if s >= e {
            return;
        }
        if let Some((&ps, (pe, v))) = self.m.range(..s).next_back() {
            if *pe > s {
                f(s.max(ps), (*pe).min(e), v);
            }
        }
        for (&ps, (pe, v)) in self.m.range(s..e) {
            f(ps, (*pe).min(e), v);
        }
    }

    /// Like [`query`](Self::query), also reporting the gaps (no piece) as `None`.
    pub fn query_gaps(&self, s: u64, e: u64, mut f: impl FnMut(u64, u64, Option<&T>)) {
        let mut at = s;
        self.query(s, e, |ps, pe, v| {
            if ps > at {
                f(at, ps, None);
            }
            f(ps, pe, Some(v));
            at = pe;
        });
        if at < e {
            f(at, e, None);
        }
    }

    /// Whether any piece overlaps `[s, e)`.
    pub fn overlaps(&self, s: u64, e: u64) -> bool {
        let mut any = false;
        self.query(s, e, |_, _, _| any = true);
        any
    }

    /// Bytes of `[s, e)` covered by pieces.
    pub fn covered(&self, s: u64, e: u64) -> u64 {
        let mut n = 0;
        self.query(s, e, |a, b, _| n += b - a);
        n
    }

    fn split_at(&mut self, p: u64) {
        let hit = match self.m.range(..p).next_back() {
            Some((&ps, (pe, v))) if *pe > p => Some((ps, *pe, v.clone())),
            _ => None,
        };
        if let Some((ps, pe, v)) = hit {
            self.m.get_mut(&ps).unwrap().0 = p;
            self.m.insert(p, (pe, v));
        }
    }

    /// Removes `[s, e)` from every piece.
    pub fn remove(&mut self, s: u64, e: u64) {
        if s >= e {
            return;
        }
        self.split_at(s);
        self.split_at(e);
        let keys: Vec<u64> = self.m.range(s..e).map(|(&k, _)| k).collect();
        for k in keys {
            self.m.remove(&k);
        }
    }

    /// Sets `[s, e)` to `v`.
    pub fn assign(&mut self, s: u64, e: u64, v: T) {
        if s >= e {
            return;
        }
        self.remove(s, e);
        self.m.insert(s, (e, v));
    }

    /// Rewrites `[s, e)` piece by piece, gaps included (`None`): `f` returns
    /// the new value, `None` to leave the bytes empty.
    pub fn update(&mut self, s: u64, e: u64, mut f: impl FnMut(Option<&T>) -> Option<T>) {
        if s >= e {
            return;
        }
        self.split_at(s);
        self.split_at(e);
        let mut parts: Vec<(u64, u64, Option<T>)> = Vec::new();
        self.query_gaps(s, e, |a, b, v| parts.push((a, b, f(v))));
        let keys: Vec<u64> = self.m.range(s..e).map(|(&k, _)| k).collect();
        for k in keys {
            self.m.remove(&k);
        }
        for (a, b, v) in parts {
            if let Some(v) = v {
                self.m.insert(a, (b, v));
            }
        }
    }

    /// Keeps the pieces for which `f` (which may change them) returns true.
    pub fn retain(&mut self, mut f: impl FnMut(&mut T) -> bool) {
        self.m.retain(|_, (_, v)| f(v));
    }

    /// Changes, in place, every piece inside `[s, e)` (after splitting at the
    /// bounds); gaps stay gaps.
    pub fn modify(&mut self, s: u64, e: u64, mut f: impl FnMut(&mut T)) {
        if s >= e {
            return;
        }
        self.split_at(s);
        self.split_at(e);
        for (_, (_, v)) in self.m.range_mut(s..e) {
            f(v);
        }
    }
}

/// A set of bytes, as disjoint spans; `all` stands for every address.
#[derive(Clone, Debug, Default)]
pub struct SpanSet {
    pub all: bool,
    m: SpanMap<()>,
}

impl SpanSet {
    pub fn new() -> Self {
        SpanSet::default()
    }

    pub fn everything() -> Self {
        SpanSet {
            all: true,
            m: SpanMap::new(),
        }
    }

    pub fn from_spans(spans: &[Span]) -> Self {
        let mut s = SpanSet::new();
        for &(a, b) in spans {
            s.insert(a, b);
        }
        s
    }

    pub fn insert(&mut self, s: u64, e: u64) {
        if !self.all && s < e {
            // Join with neighbours that touch, so the set stays small.
            let mut lo = s;
            let mut hi = e;
            if let Some((ps, pe, _)) = self
                .m
                .m
                .range(..=s)
                .next_back()
                .map(|(&a, (b, v))| (a, *b, v))
            {
                if pe >= s {
                    lo = lo.min(ps);
                    hi = hi.max(pe);
                }
            }
            let mut touching = Vec::new();
            for (&ps, (pe, _)) in self.m.m.range(s..=e) {
                touching.push(ps);
                hi = hi.max(*pe);
            }
            for k in touching {
                self.m.m.remove(&k);
            }
            self.m.remove(lo, hi);
            self.m.m.insert(lo, (hi, ()));
        }
    }

    /// Removes `[s, e)`; a no-op on `all` (an infinite set minus a span is
    /// not tracked, and keeping it is the safe side wherever this is used).
    pub fn remove(&mut self, s: u64, e: u64) {
        if !self.all {
            self.m.remove(s, e);
        }
    }

    pub fn contains_any(&self, s: u64, e: u64) -> bool {
        s < e && (self.all || self.m.overlaps(s, e))
    }

    /// Bytes of `[s, e)` in the set.
    pub fn covered(&self, s: u64, e: u64) -> u64 {
        if s >= e {
            0
        } else if self.all {
            e - s
        } else {
            self.m.covered(s, e)
        }
    }

    /// The parts of `[s, e)` not in the set.
    pub fn missing(&self, s: u64, e: u64) -> Vec<Span> {
        let mut out = Vec::new();
        if self.all {
            return out;
        }
        self.m.query_gaps(s, e, |a, b, v| {
            if v.is_none() {
                out.push((a, b));
            }
        });
        out
    }

    /// The parts of `[s, e)` in the set (not for `all`).
    pub fn parts(&self, s: u64, e: u64) -> Vec<Span> {
        if self.all {
            return if s < e { vec![(s, e)] } else { Vec::new() };
        }
        let mut out = Vec::new();
        self.m.query(s, e, |a, b, _| out.push((a, b)));
        out
    }

    pub fn spans(&self) -> Vec<Span> {
        self.m.iter().map(|(a, b, _)| (a, b)).collect()
    }

    pub fn bytes(&self) -> u64 {
        self.m.iter().map(|(a, b, _)| b - a).sum()
    }
}

/// Total bytes of a span list (overlaps counted once).
pub fn span_bytes(spans: &[Span]) -> u64 {
    SpanSet::from_spans(spans).bytes()
}

/// Bytes where two span lists overlap (each list's own overlaps counted once).
pub fn overlap_bytes(a: &[Span], b: &[Span]) -> u64 {
    let sa = SpanSet::from_spans(a);
    let mut n = 0;
    for (s, e) in SpanSet::from_spans(b).spans() {
        n += sa.covered(s, e);
    }
    n
}
