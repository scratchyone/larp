//! The regression oracle's probes inside a play (HOME-3152, SCR-1745):
//! where in a frame two builds first part ways.
//!
//! Replay-only, each switched on by its own variable:
//!
//! - `LARP_REPLAY_CHECKPOINTS=<frames>` (`7`, `7,9`, `7:10`, comma-joined):
//!   in those frames, after every played `ExecuteCommandLists`, the card's
//!   state of title resources is hashed ([`super::card::snapshot`] into a
//!   [`super::card::HashSink`]) and written to `checkpoints.tsv` in the
//!   oracle's format ([`super::oracle`]) with checkpoint `s<index>`, the
//!   submission's index in its frame. `larp replay-diff` reads them with
//!   `oracle.tsv` and names the first checkpoint whose hashes differ.
//! - `LARP_REPLAY_CHECKPOINT_KEYS=<file>`: only these pieces are read and
//!   hashed at a checkpoint (a snapshot of every piece costs seconds).
//! - `LARP_REPLAY_DUMP=<file>`: these pieces are written raw at the end of
//!   their frame into `dump/<frame>/` ([`super::card::DumpSink`]: `.bin`,
//!   `.meta`, `.json` with the format), for heatmaps of a frame's
//!   intermediate targets and to tell a piece's class.
//! - `LARP_REPLAY_DUMP_EACH=<kind[:address],...>` (`texture,twin,placed`,
//!   `*`): at each checkpoint, the pieces of those kinds whose bytes
//!   changed since the checkpoint before are written raw into
//!   `dump/<frame>/s<index>/`, so a frame's targets can be stepped through
//!   submission by submission (the first checkpoint dumps every one).
//! - `LARP_REPLAY_CUT=<seq>:<k>[,<seq>:<k>...]`: the list whose reset is
//!   record `seq` plays only its first `k` work calls (draws, dispatches,
//!   copies, clears, resolves, memory writes); after the first submission
//!   that holds a cut list, the card's state is hashed (checkpoint `cut`)
//!   and nothing more is played. Two builds cut at the same place compare
//!   draw by draw.
//!
//! Every played submission of a probed frame is a line of
//! `submissions.tsv`: `frame, index, seq, queue, lists` with each list as
//! `address@reset_seq:work_calls:passes` (passes: the title's PIX event
//! paths in the list, `|`-joined), so a checkpoint's index names its
//! passes and the lists a draw-level cut needs.
//!
//! Key files (`CHECKPOINT_KEYS`, `DUMP`): tab-separated
//! `frame kind address sub variant` per line, as `replay-diff`'s
//! `different-keys.tsv` writes them (a `checkpoint` column between frame
//! and kind is skipped; a first line that does not start with a number is
//! a header). For `CHECKPOINT_KEYS` the frame is ignored.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::card::{HashSink, Key, Sink};
use super::rec::{self, Rd, Record};

/// What one list has recorded since its last reset.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ListState {
    pub reset_seq: u64,
    /// Work calls recorded so far (the cut counts these).
    pub work: u32,
    /// Work calls not played (past the cut).
    pub skipped: u32,
    /// The open PIX events, outermost first.
    open: Vec<String>,
    /// Every event path that held work, in order of first use.
    pub passes: Vec<String>,
    /// Plays only this many work calls.
    pub cut: Option<u32>,
    /// The event path of the last work call played under the cut.
    pub cut_at: Option<String>,
}

/// A submission about to play.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Submission {
    pub seq: u64,
    pub queue: u64,
    pub lists: Vec<(u64, ListState)>,
}

/// The probe's state; pure logic (the card is reached through the caller).
#[derive(Default)]
pub(crate) struct Probe {
    checkpoints: Vec<(u64, u64)>,
    keys: Option<BTreeSet<Key>>,
    dump: BTreeMap<u64, BTreeSet<Key>>,
    cuts: HashMap<u64, u32>,
    lists: HashMap<u64, ListState>,
    pending: Option<Submission>,
    /// The frame of the last submission and its index in it.
    at: Option<(u64, u32)>,
    /// A cut was taken: nothing more plays.
    done: bool,
}

/// Work calls of a list: (old table slot, newer table slot).
const WORK: &[(u16, u16)] = &[
    (12, 12),   // draw
    (13, 13),   // draw_indexed
    (14, 14),   // dispatch
    (15, 15),   // copy_buffer_region
    (16, 16),   // copy_texture_region
    (17, 17),   // copy_resource
    (19, 19),   // resolve
    (30, 30),   // resolve_queries
    (51, 51),   // clear_dsv
    (52, 52),   // clear_rtv
    (59, 61),   // execute_indirect
    (60, 62),   // copy_memory
    (69, 71),   // write32
    (70, 72),   // write64
    (78, 80),   // dispatch_x
    (83, 85),   // copy_texture_region_x
    (84, 86),   // copy_resource_x
    (98, 100),  // dispatch_mesh_x
    (127, 129), // dispatch_mesh
];

fn is_list(t: u8) -> bool {
    t == rec::T_LIST || t == rec::T_NEWER_LIST
}

fn is_work(t: u8, slot: u16) -> bool {
    WORK.iter()
        .any(|&(old, newer)| slot == if t == rec::T_LIST { old } else { newer })
}

fn is_reset(t: u8, slot: u16) -> bool {
    matches!(
        (t, slot),
        (rec::T_LIST, 10 | 137) | (rec::T_NEWER_LIST, 10 | 139)
    )
}

fn is_execute(t: u8, slot: u16) -> bool {
    matches!(
        (t, slot),
        (rec::T_QUEUE, 10 | 33) | (rec::T_NEWER_QUEUE, 12 | 35)
    )
}

fn this_of(r: &Record<'_>) -> u64 {
    r.payload
        .get(..8)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u64::from_le_bytes)
}

/// A recorded bytes argument as a slice (the copy `Rd` keeps lives as long
/// as `rd`).
fn bytes<'a>(rd: &'a mut Rd<'_>) -> &'a [u8] {
    let (p, n) = rd.bytes();
    if p.is_null() {
        return &[];
    }
    // SAFETY: `n` bytes of the copy `rd` keeps.
    unsafe { std::slice::from_raw_parts(p, n) }
}

/// What a PIX record does to a list's open events: `Some(Some(name))`
/// opens one, `Some(None)` closes one.
fn pix(r: &Record<'_>) -> Option<Option<String>> {
    use crate::pix::EventKind;
    match (r.table, r.slot) {
        (_, 58) => Some(None),
        (_, 57) => {
            let mut rd = Rd::new(r.payload);
            let _this = rd.p();
            let metadata: u32 = rd.v();
            let data = bytes(&mut rd).to_vec();
            let m = crate::pix::decode_marker(EventKind::BeginEvent, metadata, &data);
            Some(Some(m.map_or_else(|| "?".to_string(), |m| m.name)))
        }
        (rec::T_NEWER_LIST, 59) => {
            let mut rd = Rd::new(r.payload);
            let _this = rd.p();
            let opcode: u8 = rd.v();
            let data = bytes(&mut rd).to_vec();
            match crate::pix::decode_gpu_marker(opcode, &data) {
                Some(m) if m.kind == EventKind::BeginEvent => Some(Some(m.name)),
                Some(m) if m.kind == EventKind::EndEvent => Some(None),
                _ => None,
            }
        }
        _ => None,
    }
}

/// `7`, `7,9`, `7:10` (end excluded), comma-joined.
pub(crate) fn parse_frames(text: &str) -> anyhow::Result<Vec<(u64, u64)>> {
    let mut out = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let n = |s: &str| {
            s.trim()
                .parse::<u64>()
                .map_err(|_| anyhow::anyhow!("replay probe: bad frame {s:?}"))
        };
        out.push(match part.split_once(':') {
            Some((a, b)) => (n(a)?, n(b)?),
            None => {
                let a = n(part)?;
                (a, a + 1)
            }
        });
    }
    Ok(out)
}

/// `seq:k`, comma-joined.
pub(crate) fn parse_cuts(text: &str) -> anyhow::Result<HashMap<u64, u32>> {
    let mut out = HashMap::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (s, k) = part
            .split_once(':')
            .ok_or_else(|| anyhow::anyhow!("replay probe: cut {part:?} is not seq:k"))?;
        let s = s
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("replay probe: cut {part:?}: bad seq"))?;
        let k = k
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("replay probe: cut {part:?}: bad count"))?;
        out.insert(s, k);
    }
    Ok(out)
}

/// A key file: per frame, the keys (see the module's doc).
pub(crate) fn parse_keys(text: &str) -> anyhow::Result<BTreeMap<u64, BTreeSet<Key>>> {
    let mut out: BTreeMap<u64, BTreeSet<Key>> = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim_end_matches('\r');
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f[0].parse::<u64>().is_err() {
            anyhow::ensure!(
                i == 0,
                "replay probe: key line {}: bad frame {:?}",
                i + 1,
                f[0]
            );
            continue;
        }
        let f: Vec<&str> = match f.len() {
            5 => f,
            6 => [&f[..1], &f[2..]].concat(),
            n => anyhow::bail!("replay probe: key line {}: {n} fields, not 5 or 6", i + 1),
        };
        let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16);
        let bad = || anyhow::anyhow!("replay probe: key line {}: {line:?}", i + 1);
        let key = Key {
            kind: f[1].parse().map_err(|_| bad())?,
            address: hex(f[2]).map_err(|_| bad())?,
            sub: f[3].parse().map_err(|_| bad())?,
            variant: hex(f[4]).map_err(|_| bad())?,
        };
        out.entry(f[0].parse().map_err(|_| bad())?)
            .or_default()
            .insert(key);
    }
    Ok(out)
}

/// What the caller does after a submission played.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum After {
    Nothing,
    /// Hash the card's state under this checkpoint.
    Checkpoint(u64, String),
}

impl Probe {
    pub(crate) fn new(
        checkpoints: Vec<(u64, u64)>,
        keys: Option<BTreeSet<Key>>,
        dump: BTreeMap<u64, BTreeSet<Key>>,
        cuts: HashMap<u64, u32>,
    ) -> Probe {
        Probe {
            checkpoints,
            keys,
            dump,
            cuts,
            ..Probe::default()
        }
    }

    fn on(&self) -> bool {
        !self.checkpoints.is_empty() || !self.cuts.is_empty()
    }

    fn checkpointed(&self, frame: u64) -> bool {
        self.checkpoints
            .iter()
            .any(|&(a, b)| (a..b).contains(&frame))
    }

    /// A record about to play: `true` when it must not.
    pub(crate) fn skip(&mut self, r: &Record<'_>) -> bool {
        if self.done {
            return true;
        }
        if !self.on() {
            return false;
        }
        if is_list(r.table) {
            let this = this_of(r);
            if is_reset(r.table, r.slot) {
                let cut = self.cuts.get(&r.seq).copied();
                self.lists.insert(
                    this,
                    ListState {
                        reset_seq: r.seq,
                        cut,
                        ..ListState::default()
                    },
                );
                return false;
            }
            let list = self.lists.entry(this).or_default();
            if let Some(event) = pix(r) {
                match event {
                    Some(name) => list.open.push(name),
                    None => drop(list.open.pop()),
                }
                return false;
            }
            if is_work(r.table, r.slot) {
                list.work += 1;
                let path = list.open.join("/");
                if !list.passes.contains(&path) {
                    list.passes.push(path.clone());
                }
                match list.cut {
                    Some(k) if list.work > k => {
                        list.skipped += 1;
                        return true;
                    }
                    Some(k) if list.work == k => list.cut_at = Some(path),
                    _ => {}
                }
            }
        } else if is_execute(r.table, r.slot) {
            let mut rd = Rd::new(r.payload);
            let queue = rd.p();
            let _count: u32 = rd.v();
            let raw = bytes(&mut rd);
            let lists = raw
                .chunks_exact(8)
                .map(|w| {
                    let a = u64::from_le_bytes(w.try_into().unwrap_or_default());
                    (a, self.lists.get(&a).cloned().unwrap_or_default())
                })
                .collect();
            self.pending = Some(Submission {
                seq: r.seq,
                queue,
                lists,
            });
        }
        false
    }

    /// The submission [`Probe::skip`] last saw has played in `frame`: its
    /// line for `submissions.tsv` (probed frames only) and what to take.
    pub(crate) fn after_submission(&mut self, frame: u64) -> (Option<String>, After) {
        let Some(s) = self.pending.take() else {
            return (None, After::Nothing);
        };
        let index = match self.at {
            Some((f, i)) if f == frame => i + 1,
            _ => 0,
        };
        self.at = Some((frame, index));
        let cut = s.lists.iter().any(|(_, l)| l.cut.is_some());
        if !cut && !self.checkpointed(frame) {
            return (None, After::Nothing);
        }
        let lists: Vec<String> = s
            .lists
            .iter()
            .map(|(a, l)| {
                let mut x = format!("{a:#x}@{}:{}:{}", l.reset_seq, l.work, l.passes.join("|"));
                if let Some(k) = l.cut {
                    x.push_str(&format!(
                        " cut {k} skipped {} at {}",
                        l.skipped,
                        l.cut_at.as_deref().unwrap_or("-")
                    ));
                }
                x
            })
            .collect();
        let line = format!(
            "{frame}\t{index}\t{}\t{:#x}\t{}\n",
            s.seq,
            s.queue,
            lists.join(" ; ")
        );
        if cut {
            self.done = true;
            return (Some(line), After::Checkpoint(frame, "cut".into()));
        }
        (Some(line), After::Checkpoint(frame, format!("s{index:04}")))
    }

    /// Whether a played record was the cut's last (nothing more plays).
    pub(crate) fn done(&self) -> bool {
        self.done
    }

    fn wanted_keys(&self) -> Option<&BTreeSet<Key>> {
        self.keys.as_ref()
    }
}

/// Whether `keys` holds a piece of `key`'s resource (any subresource).
fn same_resource(keys: &BTreeSet<Key>, key: &Key) -> bool {
    keys.iter()
        .any(|k| k.kind == key.kind && k.address == key.address && k.variant == key.variant)
}

/// A sink that reads and hashes only some pieces.
pub(crate) struct Only<'a> {
    pub inner: &'a mut dyn Sink,
    pub keys: Option<&'a BTreeSet<Key>>,
}

impl Sink for Only<'_> {
    fn wants(&self, key: &Key) -> bool {
        self.keys.is_none_or(|k| same_resource(k, key))
    }

    fn put(&mut self, key: &Key, meta: &[u8], bytes: &[u8]) -> anyhow::Result<()> {
        if self.keys.is_none_or(|k| k.contains(key)) {
            self.inner.put(key, meta, bytes)
        } else {
            Ok(())
        }
    }
}

struct Active {
    probe: Probe,
    out: PathBuf,
    failed: bool,
    /// `LARP_REPLAY_DUMP_EACH=<kind[:address],...>`: at each checkpoint,
    /// the wanted pieces whose bytes changed since the checkpoint before.
    each: Vec<super::card::Wanted>,
    /// Each piece's data hash at the last checkpoint.
    last: BTreeMap<Key, [u8; 32]>,
}

static ACTIVE: Mutex<Option<Active>> = Mutex::new(None);

fn active() -> std::sync::MutexGuard<'static, Option<Active>> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner())
}

fn read_keys(var: &str) -> anyhow::Result<Option<BTreeMap<u64, BTreeSet<Key>>>> {
    let Some(p) = std::env::var_os(var) else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(&p)
        .map_err(|e| anyhow::anyhow!("{var}={}: {e}", Path::new(&p).display()))?;
    Ok(Some(parse_keys(&text)?))
}

/// Before the player runs: the probes the environment asks for, writing
/// into `out` (the play's output folder).
pub fn start(out: &Path) -> anyhow::Result<()> {
    let checkpoints = std::env::var("LARP_REPLAY_CHECKPOINTS")
        .map(|t| parse_frames(&t))
        .unwrap_or(Ok(Vec::new()))?;
    let cuts = std::env::var("LARP_REPLAY_CUT")
        .map(|t| parse_cuts(&t))
        .unwrap_or(Ok(HashMap::new()))?;
    let keys =
        read_keys("LARP_REPLAY_CHECKPOINT_KEYS")?.map(|m| m.into_values().flatten().collect());
    let dump = read_keys("LARP_REPLAY_DUMP")?.unwrap_or_default();
    let probe = Probe::new(checkpoints, keys, dump, cuts);
    if !probe.on() && probe.dump.is_empty() {
        *active() = None;
        return Ok(());
    }
    std::fs::create_dir_all(out)?;
    let mut f = std::fs::File::create(out.join("checkpoints.tsv"))?;
    writeln!(f, "{}", super::oracle::HEADER)?;
    let mut f = std::fs::File::create(out.join("submissions.tsv"))?;
    writeln!(f, "frame\tindex\tseq\tqueue\tlists")?;
    tracing::info!(
        checkpoints = ?probe.checkpoints,
        cuts = probe.cuts.len(),
        keys = probe.keys.as_ref().map_or(0, BTreeSet::len),
        dumps = probe.dump.values().map(BTreeSet::len).sum::<usize>(),
        "replay probe: on"
    );
    let each = match std::env::var("LARP_REPLAY_DUMP_EACH") {
        Ok(t) => super::card::parse_wanted(&t)?,
        Err(_) => Vec::new(),
    };
    *active() = Some(Active {
        probe,
        out: out.to_path_buf(),
        failed: false,
        each,
        last: BTreeMap::new(),
    });
    Ok(())
}

/// Hook (player loop): a record about to play; `true`: skip it.
pub(crate) fn skip(r: &Record<'_>) -> bool {
    active().as_mut().is_some_and(|a| a.probe.skip(r))
}

fn append(path: &Path, text: &str) -> anyhow::Result<()> {
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)?;
    f.write_all(text.as_bytes())?;
    Ok(())
}

/// A hashing sink's pieces as the oracle's lines at `checkpoint`.
fn entries(hashes: &HashSink, frame: u64, checkpoint: &str) -> Vec<super::oracle::Entry> {
    let hex = |h: &[u8; 32]| blake3::Hash::from_bytes(*h).to_hex().to_string();
    hashes
        .hashes
        .iter()
        .map(|(k, (_, data, meta))| super::oracle::Entry {
            frame,
            kind: k.kind,
            address: k.address,
            sub: k.sub,
            variant: k.variant,
            hash: hex(data),
            meta_hash: hex(meta),
            checkpoint: checkpoint.to_string(),
        })
        .collect()
}

/// Hook (played `ExecuteCommandLists`): the submission has played.
pub(crate) fn after_submission() {
    let mut guard = active();
    let Some(a) = guard.as_mut() else { return };
    let frame = super::play::frame();
    let (line, after) = a.probe.after_submission(frame);
    let result = (|| -> anyhow::Result<()> {
        if let Some(line) = line {
            append(&a.out.join("submissions.tsv"), &line)?;
        }
        if let After::Checkpoint(frame, checkpoint) = after {
            let mut hashes = HashSink::default();
            if a.each.is_empty() {
                super::card::snapshot(&mut Only {
                    inner: &mut hashes,
                    keys: a.probe.wanted_keys(),
                })?;
            } else {
                let mut changed = Changed {
                    hashes: &mut hashes,
                    last: &a.last,
                    wanted: &a.each,
                    folder: a.out.join("dump").join(frame.to_string()).join(&checkpoint),
                    written: 0,
                };
                super::card::snapshot(&mut Only {
                    inner: &mut changed,
                    keys: a.probe.wanted_keys(),
                })?;
                tracing::info!(
                    frame,
                    checkpoint,
                    changed = changed.written,
                    "replay probe: changed pieces dumped"
                );
                a.last = hashes
                    .hashes
                    .iter()
                    .map(|(k, (_, data, _))| (*k, *data))
                    .collect();
            }
            append(
                &a.out.join("checkpoints.tsv"),
                &super::oracle::lines(&entries(&hashes, frame, &checkpoint)),
            )?;
            if a.probe.done() {
                tracing::info!(frame, "replay probe: the cut is taken; nothing more plays");
            }
        }
        Ok(())
    })();
    if let Err(e) = result
        && !std::mem::replace(&mut a.failed, true)
    {
        tracing::warn!(error = %e, "replay probe: a checkpoint was not taken (said once)");
    }
}

/// Hook (a frame presented, after its oracle): the frame's dumps.
pub(crate) fn presented(frame: u64) {
    let mut guard = active();
    let Some(a) = guard.as_mut() else { return };
    let Some(keys) = a.probe.dump.remove(&frame) else {
        return;
    };
    let mut none = Discard;
    let mut dump = super::card::DumpSink {
        inner: &mut none,
        folder: a.out.join("dump").join(frame.to_string()),
        wanted: vec![super::card::Wanted {
            kind: None,
            address: None,
        }],
    };
    match super::card::snapshot(&mut DumpOnly {
        inner: &mut dump,
        keys: &keys,
    }) {
        Ok(()) => tracing::info!(frame, pieces = keys.len(), "replay probe: pieces dumped"),
        Err(e) => {
            tracing::warn!(frame, error = %e, "replay probe: the frame's pieces were not dumped")
        }
    }
}

/// Hashes every piece into `hashes` and writes the wanted ones whose bytes
/// differ from `last` raw into `folder` (as [`super::card::DumpSink`]).
struct Changed<'a> {
    hashes: &'a mut HashSink,
    last: &'a BTreeMap<Key, [u8; 32]>,
    wanted: &'a [super::card::Wanted],
    folder: PathBuf,
    written: usize,
}

impl Sink for Changed<'_> {
    fn put(&mut self, key: &Key, meta: &[u8], bytes: &[u8]) -> anyhow::Result<()> {
        self.hashes.put(key, meta, bytes)?;
        let wanted = self.wanted.iter().any(|w| {
            w.kind.is_none_or(|k| k == key.kind) && w.address.is_none_or(|a| a == key.address)
        });
        let now = self.hashes.hashes.get(key).map(|(_, data, _)| *data);
        if wanted && self.last.get(key).copied() != now {
            let mut none = Discard;
            let mut dump = super::card::DumpSink {
                inner: &mut none,
                folder: self.folder.clone(),
                wanted: vec![super::card::Wanted {
                    kind: None,
                    address: None,
                }],
            };
            dump.put(key, meta, bytes)?;
            self.written += 1;
        }
        Ok(())
    }
}

/// A sink that drops everything.
struct Discard;

impl Sink for Discard {
    fn put(&mut self, _: &Key, _: &[u8], _: &[u8]) -> anyhow::Result<()> {
        Ok(())
    }
}

/// Passes on only `keys` (and reads only them).
struct DumpOnly<'a, 'b> {
    inner: &'a mut super::card::DumpSink<'b>,
    keys: &'a BTreeSet<Key>,
}

impl Sink for DumpOnly<'_, '_> {
    fn wants(&self, key: &Key) -> bool {
        same_resource(self.keys, key)
    }

    fn put(&mut self, key: &Key, meta: &[u8], bytes: &[u8]) -> anyhow::Result<()> {
        if self.keys.contains(key) {
            self.inner.put(key, meta, bytes)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(seq: u64, table: u8, slot: u16, payload: Vec<u8>) -> (u64, u8, u16, Vec<u8>) {
        (seq, table, slot, payload)
    }

    fn obj(this: u64) -> Vec<u8> {
        this.to_le_bytes().to_vec()
    }

    fn execute(queue: u64, lists: &[u64]) -> Vec<u8> {
        let mut p = queue.to_le_bytes().to_vec();
        p.extend_from_slice(&(lists.len() as u32).to_le_bytes());
        p.push(1);
        p.extend_from_slice(&((lists.len() * 8) as u32).to_le_bytes());
        for l in lists {
            p.extend_from_slice(&l.to_le_bytes());
        }
        p
    }

    fn begin(this: u64, name: &str) -> Vec<u8> {
        // An ANSI (metadata 1) event: the name's bytes.
        let mut p = this.to_le_bytes().to_vec();
        p.extend_from_slice(&1u32.to_le_bytes());
        let mut s = name.as_bytes().to_vec();
        s.push(0);
        p.push(1);
        p.extend_from_slice(&(s.len() as u32).to_le_bytes());
        p.extend_from_slice(&s);
        p.extend_from_slice(&(s.len() as u32).to_le_bytes());
        p
    }

    fn run(
        probe: &mut Probe,
        records: &[(u64, u8, u16, Vec<u8>)],
        frame: u64,
    ) -> (Vec<bool>, Vec<(Option<String>, After)>) {
        let mut skips = Vec::new();
        let mut afters = Vec::new();
        for (seq, table, slot, payload) in records {
            let r = Record {
                seq: *seq,
                thread: 0,
                table: *table,
                slot: *slot,
                payload,
            };
            let s = probe.skip(&r);
            skips.push(s);
            if !s && is_execute(*table, *slot) {
                afters.push(probe.after_submission(frame));
            }
        }
        (skips, afters)
    }

    fn frame_records() -> Vec<(u64, u8, u16, Vec<u8>)> {
        vec![
            rec(1, rec::T_LIST, 10, obj(0xa0)),
            rec(2, rec::T_LIST, 57, begin(0xa0, "Shadows")),
            rec(3, rec::T_LIST, 13, obj(0xa0)),
            rec(4, rec::T_LIST, 13, obj(0xa0)),
            rec(5, rec::T_LIST, 58, obj(0xa0)),
            rec(6, rec::T_LIST, 12, obj(0xa0)),
            rec(7, rec::T_LIST, 25, obj(0xa0)),
            rec(8, rec::T_LIST, 9, obj(0xa0)),
            rec(9, rec::T_QUEUE, 10, execute(0xc0, &[0xa0])),
            rec(10, rec::T_NEWER_LIST, 10, obj(0xb0)),
            rec(11, rec::T_NEWER_LIST, 129, obj(0xb0)),
            rec(12, rec::T_NEWER_QUEUE, 35, execute(0xc0, &[0xb0])),
            rec(13, rec::T_LIST, 12, obj(0xa0)),
        ]
    }

    #[test]
    fn checkpoints_follow_each_submission_of_the_asked_frames() {
        let mut p = Probe::new(
            parse_frames("5").unwrap(),
            None,
            BTreeMap::new(),
            HashMap::new(),
        );
        let (skips, afters) = run(&mut p, &frame_records(), 5);
        assert!(skips.iter().all(|s| !s));
        assert_eq!(afters.len(), 2);
        assert_eq!(afters[0].1, After::Checkpoint(5, "s0000".into()));
        assert_eq!(afters[1].1, After::Checkpoint(5, "s0001".into()));
        let line = afters[0].0.as_deref().unwrap();
        assert!(
            line.starts_with("5\t0\t9\t0xc0\t0xa0@1:3:Shadows|\n"),
            "{line:?}"
        );
        let line = afters[1].0.as_deref().unwrap();
        assert!(line.starts_with("5\t1\t12\t0xc0\t0xb0@10:1:\n"), "{line:?}");
    }

    #[test]
    fn other_frames_are_left_alone() {
        let mut p = Probe::new(
            parse_frames("6:8").unwrap(),
            None,
            BTreeMap::new(),
            HashMap::new(),
        );
        let (_, afters) = run(&mut p, &frame_records(), 5);
        assert!(afters.iter().all(|a| *a == (None, After::Nothing)));
        let mut off = Probe::default();
        let (skips, afters) = run(&mut off, &frame_records(), 5);
        assert!(skips.iter().all(|s| !s) && afters.iter().all(|a| *a == (None, After::Nothing)));
    }

    #[test]
    fn a_cut_plays_k_work_calls_then_stops_after_its_submission() {
        let mut p = Probe::new(
            Vec::new(),
            None,
            BTreeMap::new(),
            parse_cuts("1:1").unwrap(),
        );
        let (skips, afters) = run(&mut p, &frame_records(), 5);
        // seq 3 plays (work 1), 4 and 6 are past the cut; state calls play.
        assert_eq!(
            &skips[..8],
            &[false, false, false, true, false, true, false, false]
        );
        assert_eq!(afters.len(), 1);
        assert_eq!(afters[0].1, After::Checkpoint(5, "cut".into()));
        assert!(
            afters[0]
                .0
                .as_deref()
                .unwrap()
                .contains("cut 1 skipped 2 at Shadows"),
            "{:?}",
            afters[0].0
        );
        // Everything after the cut's submission is skipped.
        assert!(skips[9..].iter().all(|&s| s));
    }

    #[test]
    fn specs_parse() {
        assert_eq!(parse_frames("7, 9:11").unwrap(), vec![(7, 8), (9, 11)]);
        assert!(parse_frames("x").is_err());
        assert_eq!(
            parse_cuts("10:0,12:5").unwrap(),
            HashMap::from([(10, 0), (12, 5)])
        );
        assert!(parse_cuts("10").is_err());
        let keys = parse_keys("frame\tcheckpoint\tkind\taddress\tsub\tvariant\n8\ts0003\t1\t0x2000\t0\t0x1f\n9\t2\t0x40\t1\t0x0\n").unwrap();
        assert_eq!(
            keys[&8].iter().next().unwrap(),
            &Key {
                kind: 1,
                address: 0x2000,
                sub: 0,
                variant: 0x1f
            }
        );
        assert_eq!(
            keys[&9].iter().next().unwrap(),
            &Key {
                kind: 2,
                address: 0x40,
                sub: 1,
                variant: 0
            }
        );
        assert!(parse_keys("8\t1\t0x2000\n").is_err());
    }
}
