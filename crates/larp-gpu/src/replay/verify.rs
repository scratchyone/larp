//! Self-checks of a play (`LARP_REPLAY_VERIFY=1`, HOME-3145): that a
//! trimmed play starts where the run was, and where it parts from the run.
//!
//! - **The seed** ([`check_seed`]): right after `card::seed`, the card's
//!   state is read into a [`HashSink`] and held against the capture's
//!   `card.pack`, key by key. Every key the pack holds must come back with
//!   its bytes, except buffer copies the run's process mirrored from title
//!   memory that the player has not made yet: those are made at their first
//!   use from restored title memory, as a refresh of the run's copy would
//!   have been ([`Verdict::Derived`]).
//! - **Each frame** ([`frame`]): the play's oracle lines for a frame
//!   against the capture's golden oracle (`<capture>/golden/oracle.tsv`,
//!   written in the live run by `LARP_REPLAY_ORACLE`), with the first key
//!   that differs, in key order.
//!
//! Both write `verify.tsv` into the play's output folder and log a line.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::card::{self, HashSink, Key, Meta, Source};
use super::oracle::Entry;

/// What became of one key of the pack after the seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The bytes are the pack's.
    Same,
    /// The bytes are the pack's; the bookkeeping (layout, flags, stale
    /// pages) is not.
    MetaDiffers,
    /// The bytes differ.
    Differs,
    /// The player holds nothing under the key, and should.
    Missing,
    /// The player has not made this mirrored copy yet; it is made from
    /// restored title memory at its first use.
    Derived,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Verdict::Same => "same",
            Verdict::MetaDiffers => "meta-differs",
            Verdict::Differs => "differs",
            Verdict::Missing => "missing",
            Verdict::Derived => "derived-later",
        }
    }

    /// Whether the play is not where the run was.
    pub fn bad(self) -> bool {
        matches!(self, Verdict::Differs | Verdict::Missing)
    }
}

/// The seed against the pack.
#[derive(Debug, Default)]
pub struct SeedCheck {
    /// Per verdict, how many keys.
    pub counts: BTreeMap<&'static str, u64>,
    /// Every key that is not [`Verdict::Same`], with its verdict, in key
    /// order.
    pub listed: Vec<(Key, Verdict)>,
    /// Keys the player holds that the pack does not (host copies the player
    /// made that the run had not made by the window).
    pub extra: Vec<Key>,
}

impl SeedCheck {
    /// Whether every key came back (none [`Verdict::bad`]).
    pub fn holds(&self) -> bool {
        !self.listed.iter().any(|(_, v)| v.bad())
    }

    /// One line for the log.
    pub fn line(&self) -> String {
        let mut s = if self.holds() {
            "holds:".to_owned()
        } else {
            "FAILS:".to_owned()
        };
        for (v, n) in &self.counts {
            s += &format!(" {v} {n}");
        }
        s += &format!(" extra {}", self.extra.len());
        if let Some((k, v)) = self.listed.iter().find(|(_, v)| v.bad()) {
            s += &format!("; first {} at {}", v.name(), key_text(k));
        }
        s
    }

    /// `verify.tsv` lines: `seed\t<verdict>\t<key>`.
    pub fn tsv(&self) -> String {
        let mut s = String::new();
        for (k, v) in &self.listed {
            s += &format!("seed\t{}\t{}\n", v.name(), key_text(k));
        }
        for k in &self.extra {
            s += &format!("seed\textra\t{}\n", key_text(k));
        }
        s
    }
}

/// A key as the oracle writes it: `kind address sub variant`.
pub fn key_text(k: &Key) -> String {
    format!(
        "{} {:#x} {} {:016x}",
        card::kind::name(k.kind),
        k.address,
        k.sub,
        k.variant
    )
}

/// Holds what the player's card has after the seed (`got`, a snapshot into
/// a hashing sink) against the pack the seed put back (`expected`).
pub fn check_seed(expected: &dyn Source, got: &HashSink) -> anyhow::Result<SeedCheck> {
    let mut out = SeedCheck::default();
    let keys = expected.keys();
    let started = std::time::Instant::now();
    for (i, key) in keys.iter().enumerate() {
        super::play::progress(i as u64 + 1);
        if i % 1000 == 999 {
            tracing::info!(
                done = i + 1,
                of = keys.len(),
                ms = started.elapsed().as_millis() as u64,
                "replay verify: the seed check"
            );
        }
        let (meta, data_hash, meta_hash) = expected.hashed(key)?;
        let verdict = match got.hashes.get(key) {
            None => missing_verdict(key, &meta),
            Some((_, data, m)) => {
                if *data != data_hash {
                    Verdict::Differs
                } else if *m != meta_hash {
                    Verdict::MetaDiffers
                } else {
                    Verdict::Same
                }
            }
        };
        *out.counts.entry(verdict.name()).or_default() += 1;
        if verdict != Verdict::Same {
            out.listed.push((*key, verdict));
        }
    }
    let held: std::collections::BTreeSet<Key> = keys.into_iter().collect();
    out.extra = got
        .hashes
        .keys()
        .filter(|k| !held.contains(k))
        .copied()
        .collect();
    Ok(out)
}

/// A key the player does not hold: a mirrored buffer copy (title memory is
/// its truth, refreshed at each use) is made later from restored memory;
/// anything else is lost.
fn missing_verdict(key: &Key, meta: &[u8]) -> Verdict {
    match (key.kind, Meta::decode(meta)) {
        (card::kind::BUFFER | card::kind::WINDOW, Ok(Meta::Buffer(b)))
            if b.flags & card::flag::CARD_ONLY == 0 =>
        {
            Verdict::Derived
        }
        _ => Verdict::Missing,
    }
}

/// One frame of the play against the golden oracle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameCheck {
    pub frame: u64,
    /// Keys in both with the same hash.
    pub same: u64,
    /// Keys in both whose hashes differ.
    pub differ: u64,
    /// Keys only the golden oracle has, and only the play has.
    pub only_golden: u64,
    pub only_play: u64,
    /// The first key, in key order, that is not the same, and why.
    pub first: Option<(OracleKey, &'static str)>,
    /// The presented picture's line: `Some(true)` same, `Some(false)`
    /// differs, `None` not in both.
    pub picture: Option<bool>,
}

/// An oracle line's key: kind, address, subresource, variant.
pub type OracleKey = (u16, u64, u32, u64);

impl FrameCheck {
    pub fn holds(&self) -> bool {
        self.differ == 0 && self.only_golden == 0
    }

    pub fn line(&self) -> String {
        let mut s = format!(
            "frame {}: {} same {} differ {} only-golden {} only-play {} picture {}",
            self.frame,
            if self.holds() { "holds" } else { "DIFFERS" },
            self.same,
            self.differ,
            self.only_golden,
            self.only_play,
            match self.picture {
                Some(true) => "same",
                Some(false) => "differs",
                None => "-",
            }
        );
        if let Some((k, why)) = &self.first {
            s += &format!("; first {why}: {}", oracle_key_text(k));
        }
        s
    }

    /// `verify.tsv` line: `frame\t<frame>\t<holds|differs>\t<first key or ->\t<counts>`.
    pub fn tsv(&self) -> String {
        format!(
            "frame\t{}\t{}\t{}\tsame={} differ={} only_golden={} only_play={} picture={}\n",
            self.frame,
            if self.holds() { "holds" } else { "differs" },
            self.first
                .as_ref()
                .map_or("-".to_owned(), |(k, why)| format!(
                    "{why}: {}",
                    oracle_key_text(k)
                )),
            self.same,
            self.differ,
            self.only_golden,
            self.only_play,
            self.picture
                .map_or("-", |p| if p { "same" } else { "differs" })
        )
    }
}

fn oracle_key_text(&(kind, address, sub, variant): &OracleKey) -> String {
    let name = if kind == super::oracle::PRESENT_KIND {
        "presented"
    } else {
        card::kind::name(kind)
    };
    format!("{name} {address:#x} {sub} {variant:016x}")
}

/// The frame-end lines of one frame (checkpoints aside) by key.
fn by_key<'a>(entries: impl Iterator<Item = &'a Entry>) -> BTreeMap<OracleKey, &'a str> {
    entries
        .filter(|e| e.checkpoint.is_empty())
        .map(|e| ((e.kind, e.address, e.sub, e.variant), e.hash.as_str()))
        .collect()
}

/// Holds the play's lines of `frame` against the golden oracle's lines of
/// the same frame. Lines of other frames are not looked at.
pub fn check_frame(frame: u64, golden: &[Entry], play: &[Entry]) -> FrameCheck {
    let g = by_key(golden.iter().filter(|e| e.frame == frame));
    let p = by_key(play.iter().filter(|e| e.frame == frame));
    let mut c = FrameCheck {
        frame,
        same: 0,
        differ: 0,
        only_golden: 0,
        only_play: 0,
        first: None,
        picture: None,
    };
    let mut note = |c: &mut FrameCheck, k: &OracleKey, why: &'static str| {
        if c.first.as_ref().is_none_or(|(f, _)| k < f) {
            c.first = Some((*k, why));
        }
    };
    for (k, h) in &g {
        match p.get(k) {
            Some(ph) if ph == h => c.same += 1,
            Some(_) => {
                c.differ += 1;
                note(&mut c, k, "bytes differ");
            }
            None => {
                c.only_golden += 1;
                note(&mut c, k, "not in the play");
            }
        }
        if k.0 == super::oracle::PRESENT_KIND {
            c.picture = p.get(k).map(|ph| ph == h);
        }
    }
    for k in p.keys() {
        if !g.contains_key(k) {
            c.only_play += 1;
        }
    }
    c
}

// --- the play's side ---------------------------------------------------------

struct Active {
    out: PathBuf,
    /// The golden oracle by frame (none: the capture has none).
    golden: Option<BTreeMap<u64, Vec<Entry>>>,
}

static ACTIVE: Mutex<Option<Active>> = Mutex::new(None);

fn active() -> std::sync::MutexGuard<'static, Option<Active>> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Turns the checks on for a play of `capture` writing into `out` (before
/// the player runs): `verify.tsv` is started, and the capture's golden
/// oracle read if it has one.
pub fn start(out: &Path, capture: &Path) -> anyhow::Result<()> {
    let path = capture.join("golden").join("oracle.tsv");
    let golden = match std::fs::read_to_string(&path) {
        Ok(text) => {
            let mut by: BTreeMap<u64, Vec<Entry>> = BTreeMap::new();
            for e in super::oracle::parse(&text)? {
                by.entry(e.frame).or_default().push(e);
            }
            tracing::info!(frames = by.len(), path = %path.display(), "replay verify: the golden oracle is read");
            Some(by)
        }
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "replay verify: no golden oracle; frames are not checked");
            None
        }
    };
    std::fs::write(out.join("verify.tsv"), "what\tresult\tfirst\tdetail\n")?;
    *active() = Some(Active {
        out: out.to_path_buf(),
        golden,
    });
    Ok(())
}

/// Whether the checks are on in this process.
pub fn on() -> bool {
    active().is_some()
}

fn append(out: &Path, text: &str) {
    let written = std::fs::OpenOptions::new()
        .append(true)
        .open(out.join("verify.tsv"))
        .and_then(|mut f| f.write_all(text.as_bytes()));
    if let Err(e) = written {
        tracing::warn!(error = %e, "replay verify: verify.tsv not written");
    }
}

/// Right after the seed: the card's state against the pack.
pub(crate) fn after_seed(pack: &dyn Source) {
    let Some(out) = active().as_ref().map(|a| a.out.clone()) else {
        return;
    };
    super::play::stage(super::play::Stage::VerifySeed);
    let mut got = HashSink::default();
    let started = std::time::Instant::now();
    let result = card::snapshot(&mut got).and_then(|()| {
        tracing::info!(
            pieces = got.hashes.len(),
            ms = started.elapsed().as_millis() as u64,
            "replay verify: the seed's state read; held against card.pack"
        );
        check_seed(pack, &got)
    });
    tracing::info!(
        ms = started.elapsed().as_millis() as u64,
        "replay verify: the seed check took"
    );
    match result {
        Ok(check) => {
            let line = check.line();
            if check.holds() {
                tracing::info!(check = %line, "replay verify: the seed");
            } else {
                tracing::error!(check = %line, "replay verify: the seed");
            }
            eprintln!("replay verify: the seed {line}");
            append(
                &out,
                &format!(
                    "seed\t{}\t-\t{line}\n{}",
                    if check.holds() { "holds" } else { "fails" },
                    check.tsv()
                ),
            );
        }
        Err(e) => {
            tracing::error!(error = %e, "replay verify: the card's state could not be read after the seed");
            append(&out, &format!("seed\terror\t-\t{e:#}\n"));
        }
    }
}

/// A frame's oracle lines are written: held against the golden oracle's.
pub(crate) fn frame(frame: u64, lines: &[Entry]) {
    let guard = active();
    let Some(a) = guard.as_ref() else { return };
    let Some(golden) = &a.golden else { return };
    let Some(g) = golden.get(&frame) else {
        append(
            &a.out,
            &format!("frame\t{frame}\tno-golden\t-\tthe golden oracle has no line of this frame\n"),
        );
        return;
    };
    let check = check_frame(frame, g, lines);
    let line = check.line();
    if check.holds() {
        tracing::info!(check = %line, "replay verify");
    } else {
        tracing::warn!(check = %line, "replay verify");
    }
    eprintln!("replay verify: {line}");
    append(&a.out, &check.tsv());
}

#[cfg(test)]
mod tests {
    use super::*;
    use card::{BufferMeta, Pack, Sink, TextureMeta, flag, kind};

    fn key(kind: u16, address: u64, sub: u32) -> Key {
        Key {
            kind,
            address,
            sub,
            variant: 7,
        }
    }

    fn buffer_meta(flags: u32) -> Vec<u8> {
        Meta::Buffer(BufferMeta {
            start: 0x1000,
            len: 0x10000,
            placement: 0,
            flags,
            stale: vec![false],
        })
        .encode()
    }

    fn texture_meta(layout: u32) -> Vec<u8> {
        Meta::Texture(TextureMeta {
            layout,
            row_bytes: 4,
            rows: 1,
            depth: 1,
            ..Default::default()
        })
        .encode()
    }

    #[test]
    fn a_seed_check_sorts_every_key_of_a_synthetic_pack() {
        let path =
            std::env::temp_dir().join(format!("larp-verify-pack-{}.bin", std::process::id()));
        let same = key(kind::TEXTURE, 0x10, 0);
        let meta_only = key(kind::TEXTURE, 0x10, 1);
        let differs = key(kind::TWIN, 0x10, 0);
        let lost = key(kind::BUFFER, 0x2000, 0);
        let derived = key(kind::BUFFER, 0x3000, 0);
        let window = key(kind::WINDOW, 0x4000, 0);
        {
            let mut p = Pack::create(&path).unwrap();
            p.put(&same, &texture_meta(2), b"same").unwrap();
            p.put(&meta_only, &texture_meta(2), b"bytes").unwrap();
            p.put(&differs, &texture_meta(2), b"run").unwrap();
            p.put(&lost, &buffer_meta(flag::CARD_ONLY), b"owned")
                .unwrap();
            p.put(&derived, &buffer_meta(0), b"mirrored").unwrap();
            p.put(&window, &buffer_meta(0), b"window").unwrap();
        }
        let pack = Pack::open(&path).unwrap();
        let mut got = HashSink::default();
        got.put(&same, &texture_meta(2), b"same").unwrap();
        got.put(&meta_only, &texture_meta(5), b"bytes").unwrap();
        got.put(&differs, &texture_meta(2), b"player").unwrap();
        let extra = key(kind::TEXTURE, 0x99, 0);
        got.put(&extra, &texture_meta(2), b"new").unwrap();
        let check = check_seed(&pack, &got).unwrap();
        assert_eq!(
            check.listed,
            vec![
                (meta_only, Verdict::MetaDiffers),
                (differs, Verdict::Differs),
                (lost, Verdict::Missing),
                (derived, Verdict::Derived),
                (window, Verdict::Derived),
            ]
        );
        assert_eq!(check.extra, vec![extra]);
        assert_eq!(check.counts["same"], 1);
        assert!(!check.holds());
        let line = check.line();
        assert!(line.starts_with("FAILS:"), "{line}");
        assert!(
            line.contains("first differs at twin 0x10 0 0000000000000007"),
            "{line}"
        );
        assert!(
            check
                .tsv()
                .contains("seed\tmissing\tbuffer 0x2000 0 0000000000000007\n")
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_seed_that_put_everything_back_holds() {
        let path =
            std::env::temp_dir().join(format!("larp-verify-pack-ok-{}.bin", std::process::id()));
        let t = key(kind::TEXTURE, 0x10, 0);
        let undefined = key(kind::TEXTURE, 0x10, 1);
        {
            let mut p = Pack::create(&path).unwrap();
            p.put(&t, &texture_meta(2), b"abc").unwrap();
            p.put(&undefined, &texture_meta(0), b"").unwrap();
        }
        let pack = Pack::open(&path).unwrap();
        let mut got = HashSink::default();
        got.put(&t, &texture_meta(2), b"abc").unwrap();
        got.put(&undefined, &texture_meta(0), b"").unwrap();
        let check = check_seed(&pack, &got).unwrap();
        assert!(check.holds());
        assert!(check.listed.is_empty());
        assert_eq!(check.line(), "holds: same 2 extra 0");
        std::fs::remove_file(&path).unwrap();
    }

    fn e(frame: u64, kind: u16, address: u64, hash: &str) -> Entry {
        Entry {
            frame,
            kind,
            address,
            sub: 0,
            variant: 0,
            hash: hash.into(),
            meta_hash: "-".into(),
            checkpoint: String::new(),
        }
    }

    #[test]
    fn a_frame_check_names_the_first_key_that_parts_in_key_order() {
        let present = super::super::oracle::PRESENT_KIND;
        let golden = vec![
            e(5, kind::TEXTURE, 0x30, "a"),
            e(5, kind::TEXTURE, 0x20, "b"),
            e(5, kind::BUFFER, 0x10, "c"),
            e(5, present, 0, "p"),
            e(6, kind::TEXTURE, 0x20, "zz"),
        ];
        let play = vec![
            e(5, kind::TEXTURE, 0x30, "a"),
            e(5, kind::TEXTURE, 0x20, "B"),
            e(5, present, 0, "p"),
            e(5, kind::TWIN, 0x20, "new"),
        ];
        let c = check_frame(5, &golden, &play);
        assert_eq!((c.same, c.differ, c.only_golden, c.only_play), (2, 1, 1, 1));
        assert_eq!(c.first, Some(((kind::TEXTURE, 0x20, 0, 0), "bytes differ")));
        assert_eq!(c.picture, Some(true));
        assert!(!c.holds());
        assert!(
            c.line().contains("first bytes differ: texture 0x20 0"),
            "{}",
            c.line()
        );
        let mut checkpoint = e(6, kind::TEXTURE, 0x20, "other");
        checkpoint.checkpoint = "Frame/Shadows".into();
        let c6 = check_frame(6, &golden, &[e(6, kind::TEXTURE, 0x20, "zz"), checkpoint]);
        assert!(
            c6.holds(),
            "checkpoint lines are not the frame's end: {}",
            c6.line()
        );
        assert_eq!(
            c6.tsv(),
            "frame\t6\tholds\t-\tsame=1 differ=0 only_golden=0 only_play=0 picture=-\n"
        );
    }
}
