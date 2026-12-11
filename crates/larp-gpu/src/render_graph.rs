//! A per-list render graph of the title's compute dispatches, for
//! `LARP_OPT_PASS_FUSION=1` (default off).
//!
//! The title separates its compute passes with barrier groups of global
//! barriers (`crate::barriers::title_groups`), most of them compute shading
//! to compute shading. Many of those separate dispatches that touch nothing
//! in common, and each costs the card a drain of the shader engines. The graph
//! keeps, for the host list being recorded, what the dispatches since the
//! last compute ordering read and write ([`Access`]: ranges of title
//! memory). Such a barrier is not recorded at once but owed ([`Graph::defer`]):
//! a following dispatch that has no hazard with the work before the owed
//! barrier is recorded ahead of it, one that has a hazard gets the owed
//! barrier first ([`Graph::dispatch`]), and any other command settles it
//! ([`Graph::settle`]). Barriers owed in a row become one call, so a chain
//! of independent dispatches the title fenced one by one runs as one wave
//! behind one barrier.
//!
//! What moves is only ever a dispatch ahead of an owed barrier, so the
//! dispatches keep their order and every barrier the title recorded is
//! still recorded (merged with the ones owed beside it), no earlier than
//! its place. A dispatch whose accesses are not known exactly ([`Access::unknown`]:
//! raw memory reads, stores by address, tables read through lists, heap
//! indexing, a view that does not resolve) has a hazard with everything, and
//! leaves the work before it unknown too. Work the graph does not see (any
//! other command) settles the owed barriers and leaves the work since the
//! last ordering unknown; a barrier that orders more than compute work is
//! owed only while no such work was recorded since a barrier that orders
//! all ([`Order`]). The work since the last ordering is forgotten only at a
//! barrier that orders compute work for every access ([`Order::compute`]).
//!
//! The graph also counts producer and consumer pairs that a compute pass
//! fusion could join ([`Stats::fusable`]): a dispatch with a read after the
//! write of the dispatch right before the owed barrier, on the same grid
//! of the same group size; and of them, those whose programs are both
//! pointwise ([`Stats::pointwise`], [`fusion`]), which a fused kernel
//! could run as one. Those pairs keep the barrier; the counts say what
//! fused kernels would win.

/// A range of title memory, `[start, end)`.
pub(crate) type Span = (u64, u64);

/// Past this many spans on a side, an access's spans are joined into fewer
/// that cover them ([`coalesce`]): hazard checks stay short, and the answer
/// stays safe (more memory, never less).
const MOST_SPANS: usize = 64;

/// `spans` as at most half of [`MOST_SPANS`] spans that cover every byte
/// they did: in order, those that meet or touch joined, then the two
/// nearest each other joined until few enough are left.
fn coalesce(spans: &mut Vec<Span>) {
    spans.retain(|s| s.0 < s.1);
    spans.sort_unstable();
    let mut out: Vec<Span> = Vec::with_capacity(spans.len());
    for &(s, e) in spans.iter() {
        match out.last_mut() {
            Some(last) if s <= last.1 => last.1 = last.1.max(e),
            _ => out.push((s, e)),
        }
    }
    while out.len() > MOST_SPANS / 2 {
        let Some(i) = (1..out.len()).min_by_key(|&i| out[i].0 - out[i - 1].1) else { break };
        out[i - 1].1 = out[i].1;
        out.remove(i);
    }
    *spans = out;
}

/// What a dispatch, or the work since a compute ordering, reads and writes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Access {
    pub(crate) reads: Vec<Span>,
    pub(crate) writes: Vec<Span>,
    /// Not known exactly: has a hazard with any access.
    pub(crate) unknown: bool,
}

/// Why two accesses must stay ordered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hazard {
    Unknown,
    ReadAfterWrite,
    WriteAfterWrite,
    WriteAfterRead,
}

fn meets(a: &[Span], b: &[Span]) -> bool {
    a.iter().any(|&(s, e)| s < e && b.iter().any(|&(t, f)| t < f && s < f && t < e))
}

impl Access {
    pub(crate) fn unknown() -> Access {
        Access { unknown: true, ..Access::default() }
    }

    pub(crate) fn read(&mut self, start: u64, len: u64) {
        if len > 0 {
            self.reads.push((start, start.saturating_add(len)));
        }
        self.cap();
    }

    pub(crate) fn write(&mut self, start: u64, len: u64) {
        if len > 0 {
            self.writes.push((start, start.saturating_add(len)));
        }
        self.cap();
    }

    fn cap(&mut self) {
        if self.reads.len() > MOST_SPANS {
            coalesce(&mut self.reads);
        }
        if self.writes.len() > MOST_SPANS {
            coalesce(&mut self.writes);
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        !self.unknown && self.reads.is_empty() && self.writes.is_empty()
    }

    /// The hazard of `later` running beside this access, if any.
    pub(crate) fn hazard(&self, later: &Access) -> Option<Hazard> {
        if self.unknown || later.unknown {
            return (!self.is_empty() && !later.is_empty()).then_some(Hazard::Unknown);
        }
        if meets(&self.writes, &later.reads) {
            Some(Hazard::ReadAfterWrite)
        } else if meets(&self.writes, &later.writes) {
            Some(Hazard::WriteAfterWrite)
        } else if meets(&self.reads, &later.writes) {
            Some(Hazard::WriteAfterRead)
        } else {
            None
        }
    }

    /// Takes in `other`'s accesses.
    pub(crate) fn absorb(&mut self, other: &Access) {
        if self.unknown {
            return;
        }
        if other.unknown {
            *self = Access::unknown();
            return;
        }
        self.reads.extend_from_slice(&other.reads);
        self.writes.extend_from_slice(&other.writes);
        self.cap();
    }
}

/// A dispatch's grid, for the fusion count: the groups it runs and the
/// threads of a group; and whether its program is pointwise
/// ([`fusion::pointwise`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Grid {
    pub(crate) groups: [u32; 3],
    pub(crate) threads: [u32; 3],
    pub(crate) pointwise: bool,
}

/// What the graph did, counted by the graph that did it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    /// Title barrier calls the graph was given to owe.
    pub(crate) offered: u64,
    /// Of them, those owed (the others were recorded at once: the work
    /// before them was unknown, or not on this list).
    pub(crate) deferred: u64,
    /// Barrier calls recorded for owed ones: deferred minus this is the
    /// calls (and drains) saved.
    pub(crate) recorded: u64,
    /// Dispatches recorded ahead of an owed barrier.
    pub(crate) moved: u64,
    /// Dispatches that met an owed barrier and took it, by hazard.
    pub(crate) unknown: u64,
    pub(crate) read_after_write: u64,
    pub(crate) write_after_write: u64,
    pub(crate) write_after_read: u64,
    /// Owed barriers settled by another command.
    pub(crate) settled: u64,
    /// Producer and consumer pairs on one grid (see the module's text), and
    /// the bytes of the consumer's reads of the producer's writes.
    pub(crate) fusable: u64,
    pub(crate) fusable_bytes: u64,
    /// Of those pairs, the ones whose programs are both pointwise: the
    /// pairs a fusion could join ([`fusion::fusable`]).
    pub(crate) pointwise: u64,
    pub(crate) pointwise_bytes: u64,
}

impl Stats {
    pub(crate) fn add(&mut self, o: &Stats) {
        self.offered += o.offered;
        self.deferred += o.deferred;
        self.recorded += o.recorded;
        self.moved += o.moved;
        self.unknown += o.unknown;
        self.read_after_write += o.read_after_write;
        self.write_after_write += o.write_after_write;
        self.write_after_read += o.write_after_read;
        self.settled += o.settled;
        self.fusable += o.fusable;
        self.fusable_bytes += o.fusable_bytes;
        self.pointwise += o.pointwise;
        self.pointwise_bytes += o.pointwise_bytes;
    }
}

/// What a barrier call orders, as far as the graph is concerned
/// (`crate::barriers` reads it off the call's global barriers).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Order {
    /// Every barrier of the call waits for compute shading alone: it orders
    /// no other work recorded before it.
    pub(crate) after_compute: bool,
    /// One barrier of the call orders all compute work before it against
    /// all compute work after it, for every access a dispatch makes.
    pub(crate) compute: bool,
    /// One barrier orders all work before it against all work after it.
    pub(crate) all: bool,
}

impl Order {
    fn merge(&mut self, o: Order) {
        self.after_compute &= o.after_compute;
        self.compute |= o.compute;
        self.all |= o.all;
    }
}

/// Barriers owed, merged, and the work they order.
#[derive(Debug)]
struct Owed<T> {
    barriers: Vec<T>,
    order: Order,
    /// Everything recorded since the last compute ordering up to the last
    /// owed barrier.
    before: Access,
    /// The last dispatch ahead of the first owed barrier, if it is the
    /// last one before it, for the fusion count.
    producer: Option<(Grid, Access)>,
}

/// The graph of one host list; `T` is a barrier the list records.
#[derive(Debug)]
pub(crate) struct Graph<T> {
    /// The host list it describes (`crate::host::HostList::id`).
    list: u64,
    /// The dispatches since the last barrier that ordered compute work
    /// ([`Order::compute`]); unknown if other compute work was recorded
    /// since.
    wave: Access,
    /// Work the graph does not see was recorded since the last barrier that
    /// ordered all work ([`Order::all`]): only barriers that wait for
    /// compute shading alone may be owed.
    unseen: bool,
    owed: Option<Owed<T>>,
    /// The last dispatch recorded, if nothing else was recorded since.
    last: Option<(Grid, Access)>,
    pub(crate) stats: Stats,
}

impl<T> Default for Graph<T> {
    fn default() -> Self {
        Graph { list: 0, wave: Access::unknown(), unseen: true, owed: None, last: None, stats: Stats::default() }
    }
}

impl<T: Clone> Graph<T> {
    /// Commands for host list `list` follow: a graph of another list starts
    /// again, knowing nothing of the work before (an owed barrier never
    /// outlives its list: it is settled at the list's next other command).
    fn on(&mut self, list: u64) {
        if self.list != list {
            debug_assert!(self.owed.is_none(), "a barrier owed on a list another list followed");
            *self = Graph { list, stats: self.stats, ..Graph::default() };
        }
    }

    /// Whether barriers are owed.
    #[cfg(test)]
    pub(crate) fn owes(&self) -> bool {
        self.owed.is_some()
    }

    /// The title's barrier call `barriers` on `list`, which orders as
    /// `order` says: owed (`None`), or handed back to be recorded now
    /// (`Some`), with any owed before it.
    pub(crate) fn defer(&mut self, list: u64, barriers: &[T], order: Order) -> Option<Vec<T>> {
        self.on(list);
        self.stats.offered += 1;
        if self.wave.unknown || (self.unseen && !order.after_compute) {
            let mut out = self.take().unwrap_or_default();
            out.extend_from_slice(barriers);
            self.recorded(order);
            self.last = None;
            return Some(out);
        }
        self.stats.deferred += 1;
        match &mut self.owed {
            Some(owed) => {
                owed.barriers.extend_from_slice(barriers);
                owed.order.merge(order);
                owed.before = self.wave.clone();
                owed.producer = None;
            }
            None => {
                self.owed = Some(Owed {
                    barriers: barriers.to_vec(),
                    order,
                    before: self.wave.clone(),
                    producer: self.last.take(),
                });
            }
        }
        self.last = None;
        None
    }

    /// A dispatch with `access` is about to be recorded on `list`: the
    /// barriers it must follow, if any are owed and it has a hazard with
    /// the work before them, to be recorded first.
    pub(crate) fn dispatch(&mut self, list: u64, access: &Access, grid: Option<Grid>) -> Option<Vec<T>> {
        self.on(list);
        let mut out = None;
        if let Some(owed) = &self.owed {
            match owed.before.hazard(access) {
                None => self.stats.moved += 1,
                Some(h) => {
                    match h {
                        Hazard::Unknown => self.stats.unknown += 1,
                        Hazard::ReadAfterWrite => {
                            self.stats.read_after_write += 1;
                            if let (Some((pg, pa)), Some(g)) = (&owed.producer, grid)
                                && pg.groups == g.groups
                                && pg.threads == g.threads
                                && !pa.unknown
                                && !access.unknown
                            {
                                let bytes = overlap(&pa.writes, &access.reads);
                                if bytes > 0 {
                                    self.stats.fusable += 1;
                                    self.stats.fusable_bytes += bytes;
                                    if pg.pointwise && g.pointwise {
                                        self.stats.pointwise += 1;
                                        self.stats.pointwise_bytes += bytes;
                                    }
                                }
                            }
                        }
                        Hazard::WriteAfterWrite => self.stats.write_after_write += 1,
                        Hazard::WriteAfterRead => self.stats.write_after_read += 1,
                    }
                    out = self.take();
                }
            }
        }
        self.wave.absorb(access);
        self.last = grid.map(|g| (g, access.clone()));
        out
    }

    /// Another command follows: the owed barriers, to be recorded first.
    /// The command is work the graph does not see ([`Graph::unseen`]).
    pub(crate) fn settle(&mut self) -> Option<Vec<T>> {
        let out = self.take();
        if out.is_some() {
            self.stats.settled += 1;
        }
        self.last = None;
        out
    }

    /// The owed barriers, recorded now.
    fn take(&mut self) -> Option<Vec<T>> {
        let owed = self.owed.take()?;
        self.stats.recorded += 1;
        self.recorded(owed.order);
        Some(owed.barriers)
    }

    /// A barrier call ordering as `order` says was recorded (with no
    /// barriers owed).
    pub(crate) fn recorded(&mut self, order: Order) {
        debug_assert!(self.owed.is_none());
        if order.compute {
            self.wave = Access::default();
        }
        if order.all {
            self.unseen = false;
        }
    }

    /// The title list is reset: a graph of no list, keeping its counts.
    pub(crate) fn reset(&mut self) {
        *self = Graph { stats: self.stats, ..Graph::default() };
    }

    /// Work the graph does not see was recorded (anything but a tracked
    /// dispatch and the barriers it was given): nothing is known of the
    /// work since the last ordering. Owed barriers must have been settled.
    pub(crate) fn unseen(&mut self) {
        debug_assert!(self.owed.is_none());
        self.wave = Access::unknown();
        self.unseen = true;
        self.last = None;
    }
}

/// The graphs' counts since the last report, and when it was.
static TOTAL: std::sync::Mutex<(Stats, Option<std::time::Instant>)> = std::sync::Mutex::new((
    Stats {
        offered: 0,
        deferred: 0,
        recorded: 0,
        moved: 0,
        unknown: 0,
        read_after_write: 0,
        write_after_write: 0,
        write_after_read: 0,
        settled: 0,
        fusable: 0,
        fusable_bytes: 0,
        pointwise: 0,
        pointwise_bytes: 0,
    },
    None,
));

/// How often the counts are reported.
const REPORT_EVERY: std::time::Duration = std::time::Duration::from_secs(10);

/// Adds a graph's counts to the report's (at a list's end or cut), and
/// reports every [`REPORT_EVERY`].
pub(crate) fn publish(stats: &mut Stats) {
    if *stats == Stats::default() {
        return;
    }
    let mut total = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    total.0.add(stats);
    *stats = Stats::default();
    let now = std::time::Instant::now();
    let Some(since) = total.1 else {
        total.1 = Some(now);
        return;
    };
    let secs = now.duration_since(since);
    if secs < REPORT_EVERY {
        return;
    }
    let t = std::mem::take(&mut total.0);
    total.1 = Some(now);
    drop(total);
    tracing::info!("{}", report(&t, secs.as_secs_f64()));
}

/// The report's line: counts per second.
pub(crate) fn report(t: &Stats, secs: f64) -> String {
    let per = |n: u64| n as f64 / secs.max(1e-9);
    format!(
        "pass fusion (LARP_OPT_PASS_FUSION), per second over {secs:.1} s: {:.0} title barrier calls offered, {:.0} owed, \
         {:.0} recorded for them ({:.0} calls saved); {:.0} dispatches moved ahead of an owed barrier; dispatches that \
         took one: {:.0} read after write, {:.0} write after write, {:.0} write after read, {:.0} unknown; {:.0} settled \
         by other commands; same-grid producer and consumer pairs: {:.1}, reading {:.1} MB of what the producer wrote; \
         of them with both programs pointwise (fusable): {:.1}, reading {:.1} MB",
        per(t.offered),
        per(t.deferred),
        per(t.recorded),
        per(t.deferred.saturating_sub(t.recorded)),
        per(t.moved),
        per(t.read_after_write),
        per(t.write_after_write),
        per(t.write_after_read),
        per(t.unknown),
        per(t.settled),
        per(t.fusable),
        per(t.fusable_bytes) / 1e6,
        per(t.pointwise),
        per(t.pointwise_bytes) / 1e6,
    )
}

/// What a stage's program reaches of title memory that no descriptor
/// record names (`crate::draw`'s `dispatch_access`): by address
/// (`t<SLOT_MEMORY>`), through views it picks from the heap by an index it
/// computes (`t<SLOT_STRIDES>`), or through ray-tracing structures.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Unnamed {
    /// It may store through raw addresses (a global or scalar store, an
    /// atomic, a jump the decoder does not follow).
    pub(crate) stores_by_address: bool,
    pub(crate) by_address: bool,
    pub(crate) heap: bool,
    pub(crate) structures: bool,
    /// It may store at all (through buffers or images).
    pub(crate) writes: bool,
    /// The code that runs is not the console's (a replacement, a reload):
    /// what the flags say of the console's says nothing of it.
    pub(crate) replaced: bool,
}

impl Unnamed {
    /// How the stage's access stands: `Ok(false)`, nothing unnamed;
    /// `Ok(true)`, it reads all title memory (every write of the program's
    /// goes through a view the records name); `Err(why)`, unknown.
    /// `heap_written`: whether it may write through a view from the heap
    /// (asked only of a program that picks views from the heap and stores).
    ///
    /// Reads by address, through the heap and through structures write
    /// nothing: a store by address is `stores_by_address`; a store through
    /// a view from the heap is `heap_written`; a structure is only traced.
    pub(crate) fn reach(&self, heap_written: impl FnOnce() -> bool) -> Result<bool, &'static str> {
        if self.stores_by_address {
            return Err("stores by address");
        }
        if !(self.by_address || self.heap || self.structures) {
            return Ok(false);
        }
        if self.replaced {
            return Err("replaced code reaching memory");
        }
        if self.heap && self.writes && heap_written() {
            return Err("may write through heap views");
        }
        Ok(true)
    }
}

/// The bytes the two sets of spans have in common, counting each pair.
fn overlap(a: &[Span], b: &[Span]) -> u64 {
    let mut n = 0;
    for &(s, e) in a {
        for &(t, f) in b {
            let (lo, hi) = (s.max(t), e.min(f));
            if lo < hi {
                n += hi - lo;
            }
        }
    }
    n
}

pub(crate) mod fusion;
pub(crate) mod reach;
pub(crate) mod sched;

#[cfg(test)]
mod tests;
