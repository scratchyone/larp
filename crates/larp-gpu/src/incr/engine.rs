//! The executor's model of title memory and its decisions, with nothing of
//! the host in it (so it is tested on its own, `tests.rs`).
//!
//! Each byte of title memory has a version in two models ([`Spans`]):
//! the symbolic one (what the title's commands, all run in order, leave
//! there) and the physical one (what the card holds, skipped executions
//! having left their outputs as they were). An execution's full key
//! ([`full_key`]) is its own key (program, roots, views, grid) with the
//! symbolic versions of every byte it reads and their CPU stamps; its
//! output version is a function of that key alone, so an execution that
//! runs again with the same full key writes the version it wrote before,
//! and what reads it after stays unchanged (early cutoff by construction).
//!
//! An execution is skipped when the physical model already holds, over
//! every byte it writes, the version it would write. Within one host list
//! a skip may leave the two models apart for a while (a clear skipped
//! because the pass after it, which overwrites its target, is skipped
//! too): [`Engine::decide`] tries every candidate skipped, and while an
//! execution that runs reads or writes bytes where the models differ, or
//! the list ends with them apart, the skips that made them differ are
//! taken back and the list is decided again. So at every execution that
//! runs, and at every list's end, the card holds what the title's commands
//! would have left: the exactness argument of `incr.rs`.

use std::collections::{BTreeMap, HashMap, HashSet};

pub(crate) use crate::render_graph::Span;

/// A version of some bytes of title memory.
pub(crate) type Ver = u64;

/// Where CPU writes to title memory are told ([`super::runtime`]: the
/// write watch's journal and the fed heap's announcements).
pub(crate) trait Cpu {
    /// The stamp of the last CPU write to any byte of `span` (0: none
    /// seen), `None` if writes to it are not seen.
    fn stamp(&mut self, span: Span) -> Option<u64>;
    /// A stamp at least that of every write seen so far.
    fn now(&mut self) -> u64;
}

/// A run of bytes last written on the card with version `ver`, at CPU
/// stamp `cpu` (a CPU write after it, a stamp above `cpu`, replaced it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    end: u64,
    ver: Ver,
    cpu: u64,
}

/// Versions of title memory: disjoint runs by start, and an epoch for
/// bytes in no run (bumped when a write of unknown bytes makes every byte
/// new).
#[derive(Clone, Debug, Default)]
pub(crate) struct Spans {
    runs: BTreeMap<u64, Run>,
    epoch: u64,
}

/// FNV-1a over 64-bit words: versions and keys are hashes of hashes.
#[derive(Clone, Copy)]
pub(crate) struct Mix(u64);

impl Default for Mix {
    fn default() -> Self {
        Mix(0xcbf2_9ce4_8422_2325)
    }
}

impl Mix {
    pub(crate) fn word(mut self, w: u64) -> Self {
        for b in w.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self
    }

    pub(crate) fn words(self, ws: impl IntoIterator<Item = u64>) -> Self {
        ws.into_iter().fold(self, Mix::word)
    }

    /// The hash; never 0 (0 is no version).
    pub(crate) fn done(self) -> u64 {
        // A finalizer, so that near keys give far versions.
        let mut x = self.0;
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x.max(1)
    }
}

impl Spans {
    /// The runs that meet `span`, clipped to it, in order.
    fn meeting(&self, (s, e): Span) -> impl Iterator<Item = (u64, u64, Run)> + '_ {
        let first = self.runs.range(..=s).next_back().filter(|(_, r)| r.end > s).map(|(&k, _)| k).unwrap_or(s);
        self.runs.range(first..e).filter(move |(_, r)| r.end > s).map(move |(&k, &r)| (k.max(s), r.end.min(e), r))
    }

    /// The version of `span` on the card: its runs, where they lie, and the
    /// epoch of the bytes between them.
    pub(crate) fn version(&self, span: Span) -> Ver {
        let mut m = Mix::default().word(self.epoch).word(span.0).word(span.1);
        for (s, e, r) in self.meeting(span) {
            m = m.words([s, e, r.ver]);
        }
        m.done()
    }

    /// The one version every byte of `spans` has, if they have one, and
    /// the lowest CPU stamp it was written at.
    pub(crate) fn uniform(&self, spans: &[Span]) -> Option<(Ver, u64)> {
        let mut out: Option<(Ver, u64)> = None;
        for &(s, e) in spans {
            let mut at = s;
            for (rs, re, r) in self.meeting((s, e)) {
                if rs != at {
                    return None;
                }
                match &mut out {
                    Some((v, cpu)) if *v == r.ver => *cpu = (*cpu).min(r.cpu),
                    Some(_) => return None,
                    None => out = Some((r.ver, r.cpu)),
                }
                at = re;
            }
            if at < e {
                return None;
            }
        }
        out
    }

    /// `span` now has version `ver`, written at CPU stamp `cpu`.
    pub(crate) fn set(&mut self, (s, e): Span, ver: Ver, cpu: u64) {
        if s >= e {
            return;
        }
        // The run that starts before `s` and reaches into it is cut at `s`
        // (and its tail past `e` kept).
        if let Some((&k, &r)) = self.runs.range(..s).next_back() {
            if r.end > s {
                self.runs.insert(k, Run { end: s, ..r });
                if r.end > e {
                    self.runs.insert(e, r);
                }
            }
        }
        let inside: Vec<u64> = self.runs.range(s..e).map(|(&k, _)| k).collect();
        for k in inside {
            let r = self.runs.remove(&k).expect("a run just listed");
            if r.end > e {
                self.runs.insert(e, r);
            }
        }
        self.runs.insert(s, Run { end: e, ver, cpu });
    }

    /// Every byte is new: a write of unknown bytes.
    pub(crate) fn wipe(&mut self, epoch: u64) {
        self.runs.clear();
        self.epoch = epoch;
    }

    /// Whether the card may have written any byte of `span` since the
    /// model began: a run meets it, or every run was wiped.
    pub(crate) fn touched(&self, span: Span) -> bool {
        self.epoch != 0 || self.meeting(span).next().is_some()
    }

    /// Whether the two models give `span` the same bytes.
    fn same(&self, other: &Spans, span: Span) -> bool {
        self.version(span) == other.version(span)
    }

    /// A copy of the runs that meet `spans` (and the epoch): what a list's
    /// decisions look at.
    fn part(&self, spans: impl Iterator<Item = Span>) -> Spans {
        let mut out = Spans { runs: BTreeMap::new(), epoch: self.epoch };
        for span in spans {
            let first = self.runs.range(..=span.0).next_back().filter(|(_, r)| r.end > span.0).map(|(&k, _)| k).unwrap_or(span.0);
            for (&k, &r) in self.runs.range(first..span.1) {
                out.runs.insert(k, r);
            }
        }
        out
    }

    pub(crate) fn len(&self) -> usize {
        self.runs.len()
    }
}

/// What an execution may be: its kind and what the program allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code, reason = "draws and copies are logged by the sub-pass work (HOME-3007) next")]
pub(crate) enum Kind {
    Dispatch,
    Draw,
    Clear,
    Copy,
}

/// Whether a program's outputs are a function of its inputs, from its code
/// ([`super::determinism`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Program {
    /// Deterministic, and it never reads what it writes: running it twice
    /// in a row leaves what running it once does (its writes may be
    /// partial; the bytes it leaves are its inputs').
    WriteOnly,
    /// Deterministic, and it may read what it writes.
    ReadsOutputs,
    /// Not provably deterministic: never skipped.
    Nondeterministic(&'static str),
}

/// One execution of a title command, as a list recorded it.
#[derive(Clone, Debug)]
pub(crate) struct Exec {
    /// Everything it depends on but memory: program, root arguments, the
    /// views its tables name, grid (0: no key, never skipped).
    pub(crate) key: u64,
    /// Its program, for the census's alignment and the blacklist.
    pub(crate) program: u64,
    pub(crate) access: crate::render_graph::Access,
    pub(crate) code: Program,
    pub(crate) kind: Kind,
    /// It writes every byte of its write spans (a clear or a copy of whole
    /// resources): what lay under them does not matter.
    pub(crate) covers: bool,
    /// Its predicate's place in the list ([`super::runtime`]), if it can be
    /// skipped at all.
    pub(crate) slot: Option<u32>,
    /// The card zone it ran in (`crate::cardzones`), for the census.
    pub(crate) zone: u32,
}

/// What a list did, in recorded order.
#[derive(Clone, Debug)]
pub(crate) enum Item {
    Exec(Exec),
    /// Work the executor does not follow that writes `Some(spans)` (each
    /// byte of them new), or `None`: any byte.
    Untracked(Option<Vec<Span>>),
}

/// Why an execution ran, or that it did not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Why {
    /// Skipped (with `LARP_INCR=on`), or would have been (verify).
    Skipped,
    /// Not followed: what it reads or writes is not known.
    UnknownAccess,
    /// Its program is not provably deterministic.
    Nondeterministic,
    /// It has no key (the layer could not name what it depends on).
    NoKey,
    /// It reads memory whose CPU writes are not seen.
    UnwatchedRead,
    /// Its program was disabled by a verify mismatch.
    Blacklisted,
    /// First of its program this frame or the last ([`Engine`]'s alignment).
    New,
    /// Its own key (roots, views, grid) changed since the aligned one.
    KeyChanged,
    /// The CPU wrote something it reads.
    CpuDirtyRead,
    /// The card wrote something it reads with a new version.
    GpuWrittenRead,
    /// Same full key, but what it wrote was written over since.
    OutputsOverwritten,
    /// Kind not skipped yet (draws, clears, copies are followed only).
    NotSkippable,
}

impl Why {
    pub(crate) fn word(self) -> &'static str {
        match self {
            Why::Skipped => "skipped",
            Why::UnknownAccess => "unknown-access",
            Why::Nondeterministic => "nondeterministic",
            Why::NoKey => "no-key",
            Why::UnwatchedRead => "unwatched-read",
            Why::Blacklisted => "blacklisted",
            Why::New => "new",
            Why::KeyChanged => "key-changed",
            Why::CpuDirtyRead => "cpu-dirty-read",
            Why::GpuWrittenRead => "gpu-written-read",
            Why::OutputsOverwritten => "outputs-overwritten",
            Why::NotSkippable => "not-skippable",
        }
    }
}

/// An execution's decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Decision {
    /// Its index among the list's items.
    pub(crate) item: usize,
    pub(crate) slot: Option<u32>,
    /// Whether the card skips it.
    pub(crate) skip: bool,
    pub(crate) why: Why,
    /// The version it writes (0: not followed).
    pub(crate) out: Ver,
    /// Its full key (0: none).
    pub(crate) full: u64,
}

/// What the census compares with the aligned execution of the frame before:
/// its own key, and its reads' CPU stamps and card versions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Seen {
    key: u64,
    cpu: u64,
    gpu: u64,
}

/// The executor's state across lists: the card's versions (both models
/// agree between lists), which full key wrote each version, the alignment
/// of the frame before, and the blacklist.
#[derive(Default)]
pub(crate) struct Engine {
    spans: Spans,
    epochs: u64,
    /// Version → the full key of the execution that wrote it (for programs
    /// that never read their outputs: running one again on its own output
    /// leaves it).
    wrote_by: HashMap<Ver, u64>,
    /// Programs a verify mismatch disabled.
    blacklist: HashSet<u64>,
    /// Alignment: (program, occurrence in the frame) → what it had, for
    /// this frame and the last.
    seen: HashMap<(u64, u32), Seen>,
    seen_before: HashMap<(u64, u32), Seen>,
    occurrences: HashMap<u64, u32>,
    frame: u64,
}

/// The most versions kept in `wrote_by` before it is forgotten (forgetting
/// only costs skips).
const WROTE_BY_MOST: usize = 1 << 20;

/// The longest span followed: past it (a root view with no size) a read is
/// not followed.
pub(crate) const LONGEST: u64 = 1 << 30;

/// The most times a list is decided again before skips that need a later
/// skip are given up.
const PASSES: usize = 8;

/// The full key of `e`: its key, then for each span it reads (but the
/// outputs of a program that never reads them) the bytes' card version
/// (`gpu`) and CPU stamp (`cpu`), folded apart for the census.
struct Full {
    full: u64,
    cpu: u64,
    gpu: u64,
}

fn full_key(e: &Exec, spans: &Spans, cpu: &mut dyn Cpu) -> Result<Full, Why> {
    let (mut c, mut g) = (Mix::default(), Mix::default());
    let write_only = e.code == Program::WriteOnly;
    for &r in &e.access.reads {
        if write_only && e.access.writes.contains(&r) {
            continue;
        }
        if r.1.saturating_sub(r.0) > LONGEST {
            return Err(Why::UnwatchedRead);
        }
        let stamp = cpu.stamp(r).ok_or(Why::UnwatchedRead)?;
        c = c.words([r.0, r.1, stamp]);
        g = g.word(spans.version(r));
    }
    let (cpu, gpu) = (c.done(), g.done());
    Ok(Full { full: Mix::default().words([e.key, cpu, gpu]).done(), cpu, gpu })
}

impl Engine {
    pub(crate) fn blacklist(&mut self, program: u64) {
        self.blacklist.insert(program);
    }

    /// A frame began: the alignment's occurrences start again.
    pub(crate) fn frame(&mut self, frame: u64) {
        if frame == self.frame {
            return;
        }
        self.frame = frame;
        self.seen_before = std::mem::take(&mut self.seen);
        self.occurrences.clear();
    }

    /// The card's version of `span` between lists.
    #[allow(dead_code, reason = "the API other passes key draws with (`super::version`)")]
    pub(crate) fn version(&self, span: Span) -> Ver {
        self.spans.version(span)
    }

    /// Whether the card may have written any byte of `span` (`Spans::touched`).
    pub(crate) fn card_touched(&self, span: Span) -> bool {
        self.spans.touched(span)
    }

    /// Card writes the executor does not follow, outside any list it
    /// decides (the layer's own work): `None` for any byte.
    pub(crate) fn untracked(&mut self, writes: Option<&[Span]>, cpu: &mut dyn Cpu) {
        self.epochs += 1;
        let fresh = Mix::default().word(0x756e_6b6e_6f77_6e).word(self.epochs).done();
        match writes {
            None => self.spans.wipe(fresh),
            Some(ws) => {
                let now = cpu.now();
                for &w in ws {
                    self.spans.set(w, fresh, now);
                }
            }
        }
    }

    /// Decides a list's executions (at its submission, in submission order
    /// among lists) and takes in what they write. `skips`: whether a skip
    /// may be decided at all (off in verify mode the card runs everything,
    /// and the decisions say what would have been skipped).
    pub(crate) fn decide(&mut self, items: &[Item], cpu: &mut dyn Cpu, skips: bool) -> Vec<Decision> {
        let touched = items.iter().flat_map(|i| match i {
            Item::Exec(e) => e.access.reads.iter().chain(&e.access.writes).copied().collect::<Vec<_>>(),
            Item::Untracked(Some(ws)) => ws.clone(),
            Item::Untracked(None) => Vec::new(),
        });
        let base = self.spans.part(touched);
        let mut forced: HashSet<usize> = HashSet::new();
        let mut strict = false;
        let mut pass = 0;
        loop {
            pass += 1;
            if pass > PASSES {
                strict = true;
            }
            match self.pass(items, cpu, &base, &forced, strict, skips) {
                Ok(done) => return self.commit(done),
                Err(more) => {
                    debug_assert!(!more.is_empty() || !strict);
                    if more.is_empty() || more.iter().all(|m| forced.contains(m)) {
                        strict = true;
                    }
                    forced.extend(more);
                }
            }
        }
    }

    /// One decision of the list: `Err` with the skips to take back when
    /// the models would differ where they may not.
    fn pass(
        &self,
        items: &[Item],
        cpu: &mut dyn Cpu,
        base: &Spans,
        forced: &HashSet<usize>,
        strict: bool,
        skips: bool,
    ) -> Result<Pass, Vec<usize>> {
        let mut sym = base.clone();
        let mut phys = base.clone();
        let mut epochs = self.epochs;
        let mut wrote_by: HashMap<Ver, u64> = HashMap::new();
        // Skips that left the models apart, with the spans they wrote.
        let mut apart: Vec<(usize, Vec<Span>)> = Vec::new();
        let mut decisions = Vec::new();
        let mut wiped = None;
        let mut seen = Vec::new();
        let mut occurrences: HashMap<u64, u32> = HashMap::new();
        let culprits = |apart: &[(usize, Vec<Span>)], spans: Option<&[Span]>| -> Vec<usize> {
            apart
                .iter()
                .filter(|(_, ws)| match spans {
                    None => true,
                    Some(spans) => ws.iter().any(|w| spans.iter().any(|s| s.0 < w.1 && w.0 < s.1)),
                })
                .map(|(i, _)| *i)
                .collect()
        };
        let differ = |sym: &Spans, phys: &Spans, spans: &[Span]| spans.iter().any(|&s| !sym.same(phys, s));
        for (i, item) in items.iter().enumerate() {
            let e = match item {
                Item::Untracked(None) => {
                    if !apart.is_empty() {
                        return Err(culprits(&apart, None));
                    }
                    epochs += 1;
                    let fresh = Mix::default().word(0x756e_6b6e_6f77_6e).word(epochs).done();
                    sym.wipe(fresh);
                    phys.wipe(fresh);
                    wiped = Some(fresh);
                    continue;
                }
                Item::Untracked(Some(ws)) => {
                    if differ(&sym, &phys, ws) {
                        return Err(culprits(&apart, Some(ws)));
                    }
                    epochs += 1;
                    let fresh = Mix::default().word(0x756e_6b6e_6f77_6e).word(epochs).done();
                    let now = cpu.now();
                    for &w in ws {
                        sym.set(w, fresh, now);
                        phys.set(w, fresh, now);
                    }
                    continue;
                }
                Item::Exec(e) => e,
            };
            let occurrence = {
                let n = occurrences.entry(e.program).or_insert(0);
                *n += 1;
                self.occurrences.get(&e.program).copied().unwrap_or(0) + *n - 1
            };
            let mut decision = Decision { item: i, slot: e.slot, skip: false, why: Why::NotSkippable, out: 0, full: 0 };
            if e.access.unknown {
                // Reads anything, writes anything.
                if !apart.is_empty() {
                    return Err(culprits(&apart, None));
                }
                epochs += 1;
                let fresh = Mix::default().word(0x756e_6b6e_6f77_6e).word(epochs).done();
                sym.wipe(fresh);
                phys.wipe(fresh);
                wiped = Some(fresh);
                decision.why = Why::UnknownAccess;
                decisions.push(decision);
                continue;
            }
            let full = full_key(e, &sym, cpu);
            let now = cpu.now();
            let reads_writes: Vec<Span> = e.access.reads.iter().chain(&e.access.writes).copied().collect();
            let run = |sym: &mut Spans, phys: &mut Spans, out: Ver| {
                for &w in &e.access.writes {
                    sym.set(w, out, now);
                    phys.set(w, out, now);
                }
            };
            let full = match full {
                Ok(f) => f,
                Err(why) => {
                    if differ(&sym, &phys, &reads_writes) {
                        return Err(culprits(&apart, Some(&reads_writes)));
                    }
                    epochs += 1;
                    let fresh = Mix::default().word(0x756e_6b6e_6f77_6e).word(epochs).done();
                    run(&mut sym, &mut phys, fresh);
                    decision.why = why;
                    decision.out = fresh;
                    decisions.push(decision);
                    continue;
                }
            };
            seen.push(((e.program, occurrence), Seen { key: e.key, cpu: full.cpu, gpu: full.gpu }));
            // The version it writes: a program that never reads its outputs,
            // run on what its own run with this full key left, leaves it.
            let prior = sym.uniform(&e.access.writes);
            let out = match prior {
                _ if e.covers => Mix::default().words([full.full, 0x636f_7665_7273]).done(),
                Some((v, _))
                    if e.code == Program::WriteOnly
                        && (wrote_by.get(&v).or_else(|| self.wrote_by.get(&v)) == Some(&full.full)) =>
                {
                    v
                }
                _ => {
                    let before = e.access.writes.iter().fold(Mix::default(), |m, &w| m.word(sym.version(w)));
                    Mix::default().words([full.full, before.done()]).done()
                }
            };
            decision.out = out;
            decision.full = full.full;
            let eligible = match (e.key, e.code, e.kind, e.slot) {
                (0, ..) => Err(Why::NoKey),
                (_, Program::Nondeterministic(_), ..) => Err(Why::Nondeterministic),
                _ if self.blacklist.contains(&e.program) => Err(Why::Blacklisted),
                (_, _, Kind::Dispatch, Some(_)) => Ok(()),
                _ => Err(Why::NotSkippable),
            };
            let holds = phys.uniform(&e.access.writes).is_some_and(|(v, at)| {
                v == out && e.access.writes.iter().all(|&w| cpu.stamp(w).is_some_and(|s| s <= at))
            });
            // Not held: skipped for now only if this very version was
            // written before (so a skip after it may bring it back).
            let healable = !strict && (self.produced(out) || wrote_by.contains_key(&out));
            let skip = eligible.is_ok() && !forced.contains(&i) && (holds || healable) && !e.access.writes.is_empty();
            if skip {
                sym_set(&mut sym, &e.access.writes, out, now);
                if !holds {
                    apart.push((i, e.access.writes.clone()));
                } else {
                    // Its writes agree again: skips before it that wrote
                    // only here are healed.
                    apart.retain(|(_, ws)| differ(&sym, &phys, ws));
                }
                decision.skip = skips;
                decision.why = Why::Skipped;
            } else {
                if differ(&sym, &phys, &reads_writes) {
                    return Err(culprits(&apart, Some(&reads_writes)));
                }
                run(&mut sym, &mut phys, out);
                apart.retain(|(_, ws)| differ(&sym, &phys, ws));
                decision.why = match eligible {
                    Err(why) => why,
                    Ok(()) => self.why_ran(e, occurrence, &full, prior.is_some_and(|(v, _)| v == out) || self.produced(out)),
                };
            }
            if e.code == Program::WriteOnly || e.code == Program::ReadsOutputs {
                wrote_by.insert(out, full.full);
            }
            decisions.push(decision);
        }
        if !apart.is_empty() {
            return Err(apart.into_iter().map(|(i, _)| i).collect());
        }
        Ok(Pass { sym, decisions, wrote_by, epochs, wiped, seen, occurrences })
    }

    /// Whether `out` is a version some execution wrote.
    fn produced(&self, out: Ver) -> bool {
        self.wrote_by.contains_key(&out)
    }

    /// Why an eligible execution ran: against the aligned execution of the
    /// frame before (this frame's, if it ran earlier in it).
    fn why_ran(&self, e: &Exec, occurrence: u32, full: &Full, produced: bool) -> Why {
        if produced {
            return Why::OutputsOverwritten;
        }
        let at = (e.program, occurrence);
        let Some(before) = self.seen_before.get(&at) else { return Why::New };
        if before.key != e.key {
            Why::KeyChanged
        } else if before.cpu != full.cpu {
            Why::CpuDirtyRead
        } else if before.gpu != full.gpu {
            Why::GpuWrittenRead
        } else {
            // Same inputs as the aligned one, but its output version was
            // never written: the aligned one's outputs were the version of
            // what lay under them (a program that reads its outputs).
            Why::OutputsOverwritten
        }
    }

    fn commit(&mut self, done: Pass) -> Vec<Decision> {
        let Pass { sym, decisions, wrote_by, epochs, wiped, seen, occurrences } = done;
        if let Some(fresh) = wiped {
            self.spans.wipe(fresh);
        }
        self.epochs = epochs;
        for (k, r) in sym.runs {
            self.spans.set((k, r.end), r.ver, r.cpu);
        }
        if self.wrote_by.len() + wrote_by.len() > WROTE_BY_MOST {
            self.wrote_by.clear();
        }
        self.wrote_by.extend(wrote_by);
        for (at, s) in seen {
            self.seen.insert(at, s);
        }
        for (p, n) in occurrences {
            *self.occurrences.entry(p).or_insert(0) += n;
        }
        decisions
    }

    pub(crate) fn runs(&self) -> usize {
        self.spans.len()
    }
}

fn sym_set(sym: &mut Spans, writes: &[Span], out: Ver, now: u64) {
    for &w in writes {
        sym.set(w, out, now);
    }
}

/// A list's decided pass, to take in.
struct Pass {
    sym: Spans,
    decisions: Vec<Decision>,
    wrote_by: HashMap<Ver, u64>,
    epochs: u64,
    wiped: Option<Ver>,
    seen: Vec<((u64, u32), Seen)>,
    occurrences: HashMap<u64, u32>,
}
