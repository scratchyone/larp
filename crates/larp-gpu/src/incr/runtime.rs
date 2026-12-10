//! The executor on the host: its switch, the CPU stamps of title memory,
//! each list's log of executions and their predicates, the decisions at
//! submission, verify mode's copies and hashes, and the census.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::engine::{Cpu, Decision, Engine, Exec, Item, Program, Span};
use crate::host::HostList;

/// `LARP_INCR`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Nothing is logged or decided (the default).
    Off,
    /// Every execution runs; the decisions say what would have been
    /// skipped, and the outputs of skippable dispatches are hashed and
    /// compared with the hash their version had when it was first written.
    Verify,
    /// Executions decided skippable are skipped on the card.
    On,
}

static MODE: AtomicU8 = AtomicU8::new(u8::MAX);

pub(crate) fn mode() -> Mode {
    match MODE.load(Relaxed) {
        0 => Mode::Off,
        1 => Mode::Verify,
        2 => Mode::On,
        _ => {
            let m = match std::env::var("LARP_INCR").as_deref() {
                Ok("on") => Mode::On,
                Ok("verify") => Mode::Verify,
                _ => Mode::Off,
            };
            if m != Mode::Off {
                tracing::info!(mode = ?m, "LARP_INCR: exact incremental execution");
            }
            MODE.store(m as u8, Relaxed);
            m
        }
    }
}

/// Whether the executor follows anything (one load when off).
#[inline]
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

static SERIAL: AtomicU64 = AtomicU64::new(0);

/// What the executor keeps on a host pipeline: a serial no other pipeline
/// of the run has (keys name pipelines by it, never by a pointer the next
/// pipeline may reuse) and its program's class, found once.
pub(crate) struct PipelineFacts {
    pub(crate) serial: u64,
    program: OnceLock<Program>,
}

impl PipelineFacts {
    pub(crate) fn new() -> Self {
        PipelineFacts { serial: SERIAL.fetch_add(1, Relaxed) + 1, program: OnceLock::new() }
    }

    /// Its program's class: of its one compute stage, or the least of its
    /// stages'. A replaced or reloaded program is not followed.
    pub(crate) fn program(&self, p: &crate::pipeline::host::HostPipeline) -> Program {
        *self.program.get_or_init(|| {
            let mut out = Program::WriteOnly;
            for stage in &p.stages {
                if stage.translated().replaced || stage.shader.hot_reloaded() {
                    return Program::Nondeterministic("replaced or reloaded");
                }
                match super::determinism::container(stage.shader.container()) {
                    Program::Nondeterministic(why) => return Program::Nondeterministic(why),
                    Program::ReadsOutputs => out = Program::ReadsOutputs,
                    Program::WriteOnly => {}
                }
            }
            out
        })
    }
}

// CPU stamps.

/// The fed heap's pages (`crate::heapfeed`): the stamp of the last
/// announcement that sent bytes of each to the card. The card gets that
/// memory only from announcements, so these are its CPU stamps there.
static FED: Mutex<BTreeMap<usize, u64>> = Mutex::new(BTreeMap::new());

const PAGE: usize = 4096;

/// The title announced `[at, at + len)` of the fed heap written (or the
/// layer wrote it there): its stamp is after every asking so far.
pub(crate) fn fed(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let stamp = crate::watch::asking() + 1;
    let mut fed = FED.lock().unwrap_or_else(|e| e.into_inner());
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        fed.insert(page, stamp);
    }
}

/// The CPU stamps of title memory: the fed heap's announcements, and
/// elsewhere the write watch's journal (`crate::watch`), which a
/// submission's asking keeps current.
pub(crate) struct Stamps;

impl Cpu for Stamps {
    fn stamp(&mut self, (s, e): Span) -> Option<u64> {
        if e <= s {
            return Some(0);
        }
        if crate::heapfeed::holds(s, e - s) {
            let fed = FED.lock().unwrap_or_else(|e| e.into_inner());
            return Some(fed.range(s as usize / PAGE..(e as usize).div_ceil(PAGE)).map(|(_, &w)| w).max().unwrap_or(0));
        }
        let (_, pages) = crate::watch::writes(s as usize, e as usize)?;
        Some(pages.iter().map(|p| p.1).max().unwrap_or(0))
    }

    fn now(&mut self) -> u64 {
        crate::watch::asking()
    }
}

/// For other parts of the layer: the version of `span` on the card as of
/// the last submission decided (the card's GPU version and the CPU stamp
/// folded), `None` if CPU writes to it are not seen. Exact only at a
/// submission, in submission order; at a list's recording it is an
/// estimate (a list recorded later may be submitted earlier).
#[allow(dead_code, reason = "the API other passes key draws with")]
pub(crate) fn version(span: Span) -> Option<u64> {
    let stamp = Stamps.stamp(span)?;
    let g = global();
    Some(super::engine::Mix::default().words([g.engine.version(span), stamp]).done())
}

/// For other parts of the layer: whether the card may have written any
/// byte of `span` (a writer the executor followed, or work it did not).
/// The same estimate as [`version`] at a list's recording.
pub(crate) fn card_written(span: Span) -> bool {
    global().engine.card_touched(span)
}

// The lists' logs.

/// A list's predicates are 8-byte words in its scratch memory, taken 32
/// at a time.
const SLOTS_A_BLOCK: u32 = 32;

struct Block {
    buffer: ID3D12Resource,
    offset: u64,
    data: *mut u64,
    used: u32,
}

/// Verify mode: a copy of subresource 0 of an output texture, for its hash
/// once the list has run.
struct Copy {
    item: usize,
    resource: u64,
    buffer: ID3D12Resource,
    row_bytes: usize,
    pitch: usize,
    rows: usize,
}

/// What a host list recorded for the executor ([`HostList`]'s `incr`).
#[derive(Default)]
pub(crate) struct Log {
    items: Vec<Item>,
    /// The CPU addresses of the list's predicates, by slot.
    slots: Vec<usize>,
    block: Option<Block>,
    /// The command being recorded told what it writes ([`claim`]).
    claimed: bool,
    copies: Vec<Copy>,
    /// Decisions of the last submission, for verify's landing.
    decided: Vec<Decision>,
    programs: Vec<u64>,
}

// SAFETY: the pointers are persistent mappings of upload memory the list
// holds; the log is used under its lock.
unsafe impl Send for Log {}

impl Log {
    /// The list was reset: its scratch memory went back.
    pub(crate) fn clear(&mut self) {
        self.items.clear();
        self.slots.clear();
        self.block = None;
        self.claimed = false;
        self.copies.clear();
        self.decided.clear();
        self.programs.clear();
    }
}

fn log(list: &HostList) -> std::sync::MutexGuard<'_, Log> {
    list.incr.lock().unwrap_or_else(|e| e.into_inner())
}

/// A predicate for a command about to be recorded on `list`: its slot,
/// and the buffer and offset to predicate on. It reads 1 (run) until the
/// list's submission decides.
pub(crate) fn predicate(list: &HostList) -> Option<(u32, ID3D12Resource, u64)> {
    let mut l = log(list);
    let full = l.block.as_ref().is_none_or(|b| b.used == SLOTS_A_BLOCK);
    if full {
        let (buffer, offset, _, data) = list.scratch_view(u64::from(SLOTS_A_BLOCK) * 8)?;
        l.block = Some(Block { buffer: buffer.to_owned(), offset, data: data.cast(), used: 0 });
    }
    let b = l.block.as_mut()?;
    let k = b.used;
    b.used += 1;
    // SAFETY: inside the block the list holds until it is reset.
    let word = unsafe { b.data.add(k as usize) };
    // SAFETY: as above; the card reads it only once the list is submitted.
    unsafe { word.write_volatile(1) };
    let at = (b.buffer.clone(), b.offset + 8 * u64::from(k));
    let slot = l.slots.len() as u32;
    l.slots.push(word as usize);
    Some((slot, at.0, at.1))
}

/// The command being recorded is an execution the executor follows.
pub(crate) fn exec(list: &HostList, e: Exec) {
    let mut l = log(list);
    l.items.push(Item::Exec(e));
    l.claimed = true;
}

/// The command being recorded writes `spans` of title memory on the card
/// and the executor follows nothing else of it (`None`: it may write any).
pub(crate) fn wrote(list: &HostList, spans: Option<Vec<Span>>) {
    if !on() {
        return;
    }
    let mut l = log(list);
    l.items.push(Item::Untracked(spans));
    l.claimed = true;
}

/// [`wrote`] the memory of title resources `resources` (none: nothing of
/// the title's; one not found: any).
pub(crate) fn wrote_resources(list: &HostList, resources: &[crate::object::This]) {
    if !on() {
        return;
    }
    let spans: Option<Vec<Span>> = resources.iter().map(|&r| resource_span(r)).collect();
    wrote(list, spans);
}

/// The title memory of resource `r`, `[start, end)`.
pub(crate) fn resource_span(r: crate::object::This) -> Option<Span> {
    let (at, len) = crate::resource::buffer_bytes(r)
        .map(|(at, len)| (at as u64, len))
        .or_else(|| crate::resource::texture_span(r))?;
    Some((at, at.saturating_add(len.max(1))))
}

/// GPU work was recorded on `list` (`HostList::note_gpu_work`): work no
/// command told the executor of writes anything. Counted by where it was
/// recorded, for the report: each makes every byte new.
#[inline]
#[track_caller]
pub(crate) fn work(list: &HostList) {
    if !on() {
        return;
    }
    let mut l = log(list);
    if std::mem::take(&mut l.claimed) {
        return;
    }
    l.items.push(Item::Untracked(None));
    drop(l);
    let at = std::panic::Location::caller();
    *WIPES.lock().unwrap_or_else(|e| e.into_inner()).entry((at.file(), at.line())).or_insert(0) += 1;
}

/// Work that told the executor nothing, by where it was recorded.
static WIPES: Mutex<BTreeMap<(&'static str, u32), u64>> = Mutex::new(BTreeMap::new());

/// A title clear of `resource` was recorded on `list`: `whole` if it
/// writes every byte of the resource's memory; its rectangles, values and
/// view record make its key.
pub(crate) fn cleared(list: &HostList, resource: crate::object::This, whole: bool, rects: Option<Vec<u64>>, values: &[u64], record: &[u64]) {
    let Some(span) = resource_span(resource) else {
        wrote(list, None);
        return;
    };
    let key = super::engine::Mix::default()
        .words([0x636c_6561_72, resource as usize as u64, u64::from(rects.is_some())])
        .words(values.iter().copied())
        .words(record.iter().copied())
        .words(rects.unwrap_or_default())
        .done();
    let mut access = crate::render_graph::Access::default();
    access.write(span.0, span.1 - span.0);
    exec(
        list,
        Exec { key, program: 0, access, code: Program::WriteOnly, kind: super::engine::Kind::Clear, covers: whole, slot: None, zone: 0 },
    );
}

/// A descriptor as the title's records have it, into a key.
pub(crate) fn view_key(m: super::engine::Mix, v: &crate::descriptor::View) -> super::engine::Mix {
    use crate::descriptor::View;
    let opt = |m: super::engine::Mix, d: &Option<[u32; 10]>| match d {
        None => m.word(0),
        Some(d) => m.word(1).words(d.iter().map(|&w| u64::from(w))),
    };
    match v {
        View::Constant(at, size) => m.words([1, *at, u64::from(*size)]),
        View::Shader(r, d) => opt(m.words([2, *r as u64]), d),
        View::Unordered(r, c, d) => opt(m.words([3, *r as u64, *c as u64]), d),
        View::Sampler(w) => m.word(4).words(w.iter().map(|&x| u64::from(x))),
        View::ConsoleSampler(w) => m.word(5).words(w.iter().map(|&x| u64::from(x))),
        View::Placed(u, d, w) => m.words([6, u64::from(*u)]).words(d.iter().chain(w).map(|&x| u64::from(x))),
    }
}

/// The census names each program once by its serial.
pub(crate) fn name(serial: u64, name: &str) {
    static NAMED: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("LARP_INCR_CENSUS").is_some()) {
        return;
    }
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    if !named.get_or_insert_with(Default::default).insert(serial) {
        return;
    }
    drop(named);
    let mut g = global();
    if let Some(c) = g.census.as_mut() {
        use std::io::Write;
        let _ = writeln!(c, "{{\"prog\":{serial},\"name\":{name:?}}}");
    }
}

/// Verify mode, after a followed dispatch recorded on `list`: copies of
/// subresource 0 of each texture in `outputs` (title resources it writes
/// through unordered views) for their hash once the list has run.
pub(crate) fn verify_copies(list: &HostList, outputs: &[crate::object::This]) {
    if mode() != Mode::Verify || outputs.is_empty() {
        return;
    }
    let item = log(list).items.len().saturating_sub(1);
    let Some(host) = crate::host::host() else { return };
    for &r in outputs {
        let Some(tex) = crate::resource::host_copy_made(r) else { continue };
        let Some(state) = list.last_use(&tex) else { continue };
        // SAFETY: a live texture.
        let d = unsafe { tex.texture.GetDesc() };
        if d.SampleDesc.Count > 1 || d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            continue;
        }
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
        // SAFETY: outputs for one subresource of a description.
        unsafe {
            host.device.GetCopyableFootprints(&d, 0, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total))
        };
        if total == 0 || total == u64::MAX || rows == 0 {
            continue;
        }
        let Some(buffer) = readback(&host.device, total) else { continue };
        const DEPTH_STENCIL: u32 = 0x2;
        let depth = d.Flags.0 as u32 & DEPTH_STENCIL != 0;
        let moved = crate::barriers::read_first(&tex.texture, state, depth);
        let l = &list.list;
        // SAFETY: an open list; live resources; the copy fills the buffer
        // made for it.
        unsafe {
            if let Some([read, _]) = &moved {
                crate::barriers::record_textures(l, std::slice::from_ref(read));
            }
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&tex.texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            if let Some([_, back]) = &moved {
                crate::barriers::record_textures(l, std::slice::from_ref(back));
            }
        }
        list.keep(&buffer);
        let rows = rows as usize * fp.Footprint.Depth.max(1) as usize;
        log(list).copies.push(Copy { item, resource: r as usize as u64, buffer, row_bytes: row_bytes as usize, pitch: fp.Footprint.RowPitch as usize, rows });
    }
}

fn readback(device: &ID3D12Device, size: u64) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: valid descriptions; the out pointer is ours.
    unsafe {
        device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut out)
            .ok()?;
    }
    out
}

// Decisions.

/// The executor's state, and its counts since the last report.
struct Global {
    engine: Engine,
    counts: HashMap<(&'static str, &'static str), u64>,
    skipped: u64,
    decided: u64,
    since: Option<std::time::Instant>,
    /// Verify: the hash each version had when first written, and the
    /// program that wrote it.
    hashes: HashMap<u64, [u8; 16]>,
    mismatches: u64,
    census: Option<std::io::BufWriter<std::fs::File>>,
    census_left: u64,
}

static GLOBAL: Mutex<Option<Global>> = Mutex::new(None);

fn global() -> impl std::ops::DerefMut<Target = Global> {
    struct G(std::sync::MutexGuard<'static, Option<Global>>);
    impl std::ops::Deref for G {
        type Target = Global;
        fn deref(&self) -> &Global {
            self.0.as_ref().expect("made")
        }
    }
    impl std::ops::DerefMut for G {
        fn deref_mut(&mut self) -> &mut Global {
            self.0.as_mut().expect("made")
        }
    }
    let mut g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_none() {
        // `LARP_INCR_CENSUS=<executions>`: a line for each of the first
        // that many decided executions, in `incr-census.jsonl`.
        let left = std::env::var("LARP_INCR_CENSUS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let census = (left > 0)
            .then(|| std::fs::File::create("incr-census.jsonl").ok().map(std::io::BufWriter::new))
            .flatten();
        *g = Some(Global {
            engine: Engine::default(),
            counts: HashMap::new(),
            skipped: 0,
            decided: 0,
            since: None,
            hashes: HashMap::new(),
            mismatches: 0,
            census,
            census_left: left,
        });
    }
    G(g)
}

fn kind_word(e: &Exec) -> &'static str {
    match e.kind {
        super::engine::Kind::Dispatch => "dispatch",
        super::engine::Kind::Draw => "draw",
        super::engine::Kind::Clear => "clear",
        super::engine::Kind::Copy => "copy",
    }
}

/// At `list`'s submission (in the order the host queues are sent lists,
/// under the submission lock): decides its executions, sets the
/// predicates of those skipped to 0, and takes in what it writes. Called
/// for every list sent to the card; a list not sent leaves its log to its
/// reset.
pub(crate) fn submitted(list: &HostList) {
    if !on() {
        return;
    }
    let mut l = log(list);
    if l.items.is_empty() {
        return;
    }
    let items = std::mem::take(&mut l.items);
    let mut g = global();
    g.engine.frame(crate::frame::current());
    let skips = mode() == Mode::On;
    let decisions = g.engine.decide(&items, &mut Stamps, skips);
    let frame = crate::frame::current();
    for d in &decisions {
        let Item::Exec(e) = &items[d.item] else { continue };
        if d.skip
            && let Some(slot) = d.slot
            && let Some(&word) = l.slots.get(slot as usize)
        {
            // SAFETY: the list's predicate word, in memory it holds; the
            // card reads it once the list is sent, after this.
            unsafe { (word as *mut u64).write_volatile(0) };
            g.skipped += 1;
        }
        g.decided += 1;
        *g.counts.entry((kind_word(e), d.why.word())).or_insert(0) += 1;
        if g.census_left > 0 {
            g.census_left -= 1;
            let line = format!(
                "{{\"f\":{frame},\"list\":{},\"seq\":{},\"kind\":\"{}\",\"prog\":{},\"zone\":{},\"skip\":{},\"why\":\"{}\",\"key\":\"{:016x}\",\"full\":\"{:016x}\",\"out\":\"{:016x}\",\"reads\":{},\"writes\":{}}}\n",
                list.id(),
                d.item,
                kind_word(e),
                e.program,
                e.zone,
                d.skip,
                d.why.word(),
                e.key,
                d.full,
                d.out,
                e.access.reads.len(),
                e.access.writes.len(),
            );
            let last = g.census_left == 0;
            if let Some(c) = g.census.as_mut() {
                use std::io::Write;
                let _ = c.write_all(line.as_bytes());
                if last {
                    let _ = c.flush();
                }
            }
        }
    }
    l.programs = items.iter().map(|i| if let Item::Exec(e) = i { e.program } else { 0 }).collect();
    l.decided = decisions;
    report(&mut g);
}

/// Work on the card the executor does not see in any list (the layer's
/// own lists): `None` for any byte.
pub(crate) fn untracked(writes: Option<&[Span]>) {
    if !on() {
        return;
    }
    global().engine.untracked(writes, &mut Stamps);
}

/// Verify mode, once the card ran `list`: each copied output's hash is
/// compared with the hash its version had when first seen; a version seen
/// with two hashes is a program whose outputs are not a function of the
/// key, and the program is not skipped again.
pub(crate) fn landed(list: &HostList) {
    if mode() != Mode::Verify {
        return;
    }
    let mut l = log(list);
    if l.copies.is_empty() {
        return;
    }
    let copies = std::mem::take(&mut l.copies);
    let decided = std::mem::take(&mut l.decided);
    let programs = std::mem::take(&mut l.programs);
    drop(l);
    let mut g = global();
    for c in copies {
        let Some(d) = decided.iter().find(|d| d.item == c.item) else { continue };
        if d.out == 0 || d.full == 0 {
            continue;
        }
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: c.pitch * c.rows };
        // SAFETY: a readback buffer the card finished writing.
        if unsafe { c.buffer.Map(0, Some(&range), Some(&mut data)) }.is_err() || data.is_null() {
            continue;
        }
        let mut h = blake3::Hasher::new();
        for row in 0..c.rows {
            // SAFETY: inside the mapped buffer.
            let bytes = unsafe { std::slice::from_raw_parts((data as *const u8).add(row * c.pitch), c.row_bytes) };
            h.update(bytes);
        }
        // SAFETY: mapped above.
        unsafe { c.buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
        let mut hash = [0u8; 16];
        hash.copy_from_slice(&h.finalize().as_bytes()[..16]);
        let key = super::engine::Mix::default().words([d.out, c.resource]).done();
        let program = programs.get(d.item).copied().unwrap_or(0);
        match g.hashes.get(&key) {
            Some(was) if *was != hash => {
                g.mismatches += 1;
                g.engine.blacklist(program);
                tracing::warn!(
                    program,
                    version = format_args!("{:016x}", d.out),
                    why = d.why.word(),
                    "LARP_INCR verify: an output's bytes differ from its version's first bytes: the program is not skipped again"
                );
            }
            Some(_) => {}
            None => {
                if g.hashes.len() > 1 << 20 {
                    g.hashes.clear();
                }
                g.hashes.insert(key, hash);
            }
        }
    }
}

const REPORT_EVERY: std::time::Duration = std::time::Duration::from_secs(10);

fn report(g: &mut Global) {
    let now = std::time::Instant::now();
    let Some(since) = g.since else {
        g.since = Some(now);
        return;
    };
    if now - since < REPORT_EVERY {
        return;
    }
    g.since = Some(now);
    let mut counts: Vec<_> = g.counts.drain().collect();
    counts.sort_by(|a, b| b.1.cmp(&a.1));
    let line: Vec<String> = counts.iter().map(|((k, w), n)| format!("{k} {w} {n}")).collect();
    let wipes: Vec<String> = std::mem::take(&mut *WIPES.lock().unwrap_or_else(|e| e.into_inner()))
        .into_iter()
        .map(|((file, at), n)| format!("{file}:{at} {n}"))
        .collect();
    tracing::info!(
        mode = ?mode(),
        decided = g.decided,
        skipped = g.skipped,
        verify_mismatches = g.mismatches,
        runs = g.engine.runs(),
        "LARP_INCR over {:.1} s: {}; work that told nothing (every byte new): {}",
        (now - since).as_secs_f64(),
        line.join(", "),
        wipes.join(", ")
    );
    g.decided = 0;
    g.skipped = 0;
}
