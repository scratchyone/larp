//! The achievements ledger: every achievement the title reported progress
//! on, kept beside the title's saves (`<data>\<title id>\`) in two files.
//!
//! * `achievements.log`, append-only, one line per change: the UTC time,
//!   `PROGRESS` or `UNLOCKED`, the achievement's id, its progress and (when
//!   the names file has it) its name. A line is written and flushed to disk
//!   before anything else changes; nothing ever rewrites or shortens it.
//! * `achievements.json`, the state as it stands (each achievement's
//!   highest progress, when it was first seen, last raised and unlocked),
//!   written whole to a temporary file and renamed over the old one.
//!
//! Opening reads both and keeps, per achievement, the highest progress and
//! the earliest times: losing or damaging either file loses nothing the
//! other has. An unreadable `achievements.json` is renamed aside, never
//! overwritten. Progress only goes up; a report at or under what is kept
//! changes nothing and writes nothing.
//!
//! Names, descriptions and which achievements are secret come from an
//! optional `achievements-meta.json` in the same folder ([`Meta`]); the
//! title's package carries none of them (they live with the service).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use super::json::{self, Value};

pub(crate) const LOG_FILE: &str = "achievements.log";
pub(crate) const STATE_FILE: &str = "achievements.json";
pub(crate) const META_FILE: &str = "achievements-meta.json";

/// One achievement as kept: progress in percent, times in milliseconds
/// since 1970 (UTC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) id: String,
    pub(crate) progress: u8,
    pub(crate) first_seen: u64,
    pub(crate) updated: u64,
    pub(crate) unlocked: Option<u64>,
}

/// What a report changed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Change {
    Progress { id: String, from: u8, to: u8 },
    Unlocked { id: String },
}

/// What the names file says about an achievement.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Info {
    pub(crate) name: String,
    pub(crate) description: String,
    /// What is shown before it is unlocked (the service's
    /// `lockedDescription`); the description when the file has none.
    pub(crate) locked_description: String,
    pub(crate) secret: bool,
    pub(crate) gamerscore: Option<u32>,
}

/// The names file, by achievement id, in the file's order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Meta {
    pub(crate) order: Vec<String>,
    pub(crate) by_id: BTreeMap<String, Info>,
}

impl Meta {
    pub(crate) fn get(&self, id: &str) -> Option<&Info> {
        self.by_id.get(id)
    }

    /// The names file in `dir`, or an empty one (no file, or one that does
    /// not read: logged).
    pub(crate) fn load(dir: &Path) -> Meta {
        let path = dir.join(META_FILE);
        match fs::read_to_string(&path) {
            Ok(text) => Meta::parse(&text).unwrap_or_else(|| {
                tracing::warn!(path = %path.display(), "achievements: the names file is not a list of achievements, not used");
                Meta::default()
            }),
            Err(_) => Meta::default(),
        }
    }

    /// A list of achievements, or an object with one under
    /// `achievements` (the service's own answer reads as it is). Each has
    /// an `id` and may have `name`, `description`, `lockedDescription`,
    /// `isSecret` (or `secret`) and `gamerscore` (or the service's
    /// `rewards`).
    pub(crate) fn parse(text: &str) -> Option<Meta> {
        let root = json::parse(text.trim_start_matches('\u{feff}'))?;
        let items = root
            .list()
            .or_else(|| root.get("achievements").and_then(Value::list))?;
        let mut meta = Meta::default();
        for item in items {
            let Some(id) = item.get("id").and_then(Value::id) else {
                continue;
            };
            let text = |k: &str| {
                item.get(k)
                    .and_then(Value::text)
                    .unwrap_or_default()
                    .trim()
                    .to_owned()
            };
            let description = text("description");
            let locked = [text("lockedDescription"), text("locked_description")]
                .into_iter()
                .find(|t| !t.is_empty());
            let secret = item
                .get("isSecret")
                .or_else(|| item.get("secret"))
                .and_then(Value::boolean)
                .unwrap_or(false);
            let gamerscore = item.get("gamerscore").and_then(number_like).or_else(|| {
                item.get("rewards")?.list()?.iter().find_map(|r| {
                    let kind = r
                        .get("type")
                        .or_else(|| r.get("valueType"))
                        .and_then(Value::text)?;
                    kind.eq_ignore_ascii_case("gamerscore")
                        .then(|| r.get("value").and_then(number_like))
                        .flatten()
                })
            });
            if !meta.by_id.contains_key(&id) {
                meta.order.push(id.clone());
            }
            meta.by_id.insert(
                id,
                Info {
                    name: text("name"),
                    locked_description: locked.unwrap_or_else(|| description.clone()),
                    description,
                    secret,
                    gamerscore,
                },
            );
        }
        Some(meta)
    }
}

fn number_like(v: &Value) -> Option<u32> {
    match v {
        Value::Number(n) if *n >= 0.0 && *n <= f64::from(u32::MAX) => Some(*n as u32),
        Value::Text(t) => t.trim().parse().ok(),
        _ => None,
    }
}

/// Ids in the order a person reads them: numbers by value, before the rest.
pub(crate) fn id_order(a: &str, b: &str) -> std::cmp::Ordering {
    match (a.parse::<u64>(), b.parse::<u64>()) {
        (Ok(x), Ok(y)) => x.cmp(&y),
        (Ok(_), Err(_)) => std::cmp::Ordering::Less,
        (Err(_), Ok(_)) => std::cmp::Ordering::Greater,
        _ => a.cmp(b),
    }
}

pub(crate) struct Ledger {
    dir: PathBuf,
    title: u32,
    entries: BTreeMap<String, Entry>,
    meta: Meta,
}

impl Ledger {
    /// The ledger kept in `dir` for title `title`: what both files hold,
    /// merged. Creates nothing until the first change.
    pub(crate) fn open(dir: &Path, title: u32) -> Ledger {
        let mut ledger = Ledger {
            dir: dir.to_owned(),
            title,
            entries: BTreeMap::new(),
            meta: Meta::load(dir),
        };
        let state = dir.join(STATE_FILE);
        match fs::read_to_string(&state) {
            Ok(text) => match parse_state(&text) {
                Some(entries) => entries.into_iter().for_each(|e| ledger.merge(e)),
                None => {
                    let aside = dir.join(format!("{STATE_FILE}.unreadable-{}", now_ms()));
                    tracing::warn!(
                        path = %state.display(),
                        aside = %aside.display(),
                        "achievements: the state file does not read; kept aside, the log has every change"
                    );
                    let _ = fs::rename(&state, &aside);
                }
            },
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => {
                tracing::warn!(path = %state.display(), error = %e, "achievements: the state file could not be read")
            }
        }
        if let Ok(text) = fs::read_to_string(dir.join(LOG_FILE)) {
            replay(&text).into_iter().for_each(|e| ledger.merge(e));
        }
        ledger
    }

    pub(crate) fn meta(&self) -> &Meta {
        &self.meta
    }

    pub(crate) fn get(&self, id: &str) -> Option<&Entry> {
        self.entries.get(id)
    }

    /// Every achievement kept, ids in reading order.
    pub(crate) fn entries(&self) -> Vec<&Entry> {
        let mut all: Vec<&Entry> = self.entries.values().collect();
        all.sort_by(|a, b| id_order(&a.id, &b.id));
        all
    }

    /// Keeps the higher progress and the earlier times of `e` and what is
    /// kept for its id.
    fn merge(&mut self, e: Entry) {
        match self.entries.get_mut(&e.id) {
            None => {
                self.entries.insert(e.id.clone(), e);
            }
            Some(k) => {
                k.progress = k.progress.max(e.progress);
                k.first_seen = k.first_seen.min(e.first_seen);
                k.updated = k.updated.max(e.updated);
                k.unlocked = match (k.unlocked, e.unlocked) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
                if k.progress >= 100 && k.unlocked.is_none() {
                    k.unlocked = Some(k.updated);
                }
            }
        }
    }

    /// The title reported `percent` for achievement `id` at `now` (ms since
    /// 1970): the change it makes, written to both files, or none when it
    /// raises nothing. The log line is on disk before the state changes.
    pub(crate) fn record(
        &mut self,
        id: &str,
        percent: u32,
        now: u64,
    ) -> io::Result<Option<Change>> {
        let id = id.trim();
        let to = percent.min(100) as u8;
        if id.is_empty() || id.contains(['\t', '\r', '\n']) {
            return Ok(None);
        }
        let from = self.entries.get(id).map_or(0, |e| e.progress);
        if to <= from {
            return Ok(None);
        }
        let change = if to >= 100 {
            Change::Unlocked { id: id.to_owned() }
        } else {
            Change::Progress {
                id: id.to_owned(),
                from,
                to,
            }
        };
        self.append(&change, to, now)?;
        let e = self.entries.entry(id.to_owned()).or_insert_with(|| Entry {
            id: id.to_owned(),
            progress: 0,
            first_seen: now,
            updated: now,
            unlocked: None,
        });
        e.progress = to;
        e.updated = now;
        if to >= 100 && e.unlocked.is_none() {
            e.unlocked = Some(now);
        }
        if let Err(err) = self.write_state() {
            tracing::warn!(error = %err, "achievements: the state file was not written; the log has the change");
        }
        Ok(Some(change))
    }

    fn append(&self, change: &Change, to: u8, now: u64) -> io::Result<()> {
        fs::create_dir_all(&self.dir)?;
        let path = self.dir.join(LOG_FILE);
        let new = !path.exists();
        let mut f = OpenOptions::new().create(true).append(true).open(&path)?;
        let mut text = String::new();
        if new {
            text.push_str(&format!(
                "# larp achievements ledger, title {:08X}: one line per change the title reported, UTC; append-only\n",
                self.title
            ));
        }
        let (kind, id) = match change {
            Change::Progress { id, .. } => ("PROGRESS", id),
            Change::Unlocked { id } => ("UNLOCKED", id),
        };
        text.push_str(&format!("{}\t{kind}\tid={id}\tprogress={to}%", utc(now)));
        if let Some(info) = self.meta.get(id).filter(|i| !i.name.is_empty()) {
            text.push_str(&format!(
                "\tname={}",
                info.name.replace(['\t', '\r', '\n'], " ")
            ));
        }
        text.push('\n');
        f.write_all(text.as_bytes())?;
        f.sync_data()
    }

    fn write_state(&self) -> io::Result<()> {
        let path = self.dir.join(STATE_FILE);
        let tmp = self.dir.join(format!("{STATE_FILE}.tmp"));
        {
            let mut f = File::create(&tmp)?;
            f.write_all(self.state_text().as_bytes())?;
            f.sync_all()?;
        }
        fs::rename(&tmp, &path)
    }

    fn state_text(&self) -> String {
        let mut out = format!(
            "{{\n  \"format\": 1,\n  \"title_id\": \"{:08X}\",\n  \"achievements\": [",
            self.title
        );
        for (i, e) in self.entries().into_iter().enumerate() {
            out.push_str(if i == 0 { "\n" } else { ",\n" });
            out.push_str(&format!("    {{\"id\": {}", json::quote(&e.id)));
            if let Some(info) = self.meta.get(&e.id).filter(|i| !i.name.is_empty()) {
                out.push_str(&format!(", \"name\": {}", json::quote(&info.name)));
            }
            out.push_str(&format!(
                ", \"progress\": {}, \"unlocked\": {}, \"first_seen_utc\": \"{}\", \"updated_utc\": \"{}\"",
                e.progress,
                e.unlocked.is_some(),
                utc(e.first_seen),
                utc(e.updated)
            ));
            if let Some(at) = e.unlocked {
                out.push_str(&format!(", \"unlocked_utc\": \"{}\"", utc(at)));
            }
            out.push('}');
        }
        out.push_str("\n  ]\n}\n");
        out
    }
}

fn parse_state(text: &str) -> Option<Vec<Entry>> {
    let root = json::parse(text)?;
    let items = root.get("achievements")?.list()?;
    let mut out = Vec::new();
    for item in items {
        let id = item.get("id").and_then(Value::id)?;
        let progress = item
            .get("progress")
            .and_then(Value::number)?
            .clamp(0.0, 100.0) as u8;
        let time = |k: &str| item.get(k).and_then(Value::text).and_then(parse_utc);
        let updated = time("updated_utc").unwrap_or(0);
        let first_seen = time("first_seen_utc").unwrap_or(updated);
        let unlocked = time("unlocked_utc").or((progress >= 100).then_some(updated));
        out.push(Entry {
            id,
            progress,
            first_seen,
            updated,
            unlocked,
        });
    }
    Some(out)
}

/// The changes the log's lines name (lines that do not read are passed
/// over).
fn replay(text: &str) -> Vec<Entry> {
    let mut out = Vec::new();
    for line in text.lines() {
        if line.starts_with('#') {
            continue;
        }
        let mut fields = line.split('\t');
        let (Some(at), Some(kind)) = (fields.next().and_then(parse_utc), fields.next()) else {
            continue;
        };
        let mut id = None;
        let mut progress = None;
        for f in fields {
            if let Some(v) = f.strip_prefix("id=") {
                id = Some(v.to_owned());
            } else if let Some(v) = f.strip_prefix("progress=") {
                progress = v.trim_end_matches('%').parse::<u32>().ok();
            }
        }
        let (Some(id), Some(p)) = (id.filter(|i| !i.is_empty()), progress) else {
            continue;
        };
        let p = if kind == "UNLOCKED" {
            100
        } else {
            p.min(100) as u8
        };
        out.push(Entry {
            id,
            progress: p,
            first_seen: at,
            updated: at,
            unlocked: (p >= 100).then_some(at),
        });
    }
    out
}

pub(crate) fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Days since 1970-01-01 of a civil date (proleptic Gregorian).
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (i64::from(m) + 9) % 12;
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// The calendar parts of `ms` since 1970: year, month, day, hour, minute,
/// second, millisecond.
pub(crate) fn parts(ms: u64) -> (i64, u32, u32, u32, u32, u32, u32) {
    let secs = (ms / 1000) as i64;
    let (y, mo, d) = civil_from_days(secs.div_euclid(86_400));
    let s = secs.rem_euclid(86_400) as u32;
    (y, mo, d, s / 3600, s / 60 % 60, s % 60, (ms % 1000) as u32)
}

/// `ms` since 1970 as ISO 8601 UTC with milliseconds.
pub(crate) fn utc(ms: u64) -> String {
    let (y, mo, d, h, mi, s, milli) = parts(ms);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{milli:03}Z")
}

/// [`utc`]'s form (milliseconds optional) back to ms since 1970.
pub(crate) fn parse_utc(text: &str) -> Option<u64> {
    let t = text.trim().strip_suffix('Z')?;
    let (date, time) = t.split_once('T')?;
    let mut d = date.split('-');
    let (y, mo, da) = (
        d.next()?.parse::<i64>().ok()?,
        d.next()?.parse::<u32>().ok()?,
        d.next()?.parse::<u32>().ok()?,
    );
    let (hms, milli) = time.split_once('.').map_or((time, "0"), |(a, b)| (a, b));
    let mut h = hms.split(':');
    let (hh, mm, ss) = (
        h.next()?.parse::<u64>().ok()?,
        h.next()?.parse::<u64>().ok()?,
        h.next()?.parse::<u64>().ok()?,
    );
    let milli: u64 = milli.parse().ok().filter(|_| milli.len() == 3).unwrap_or(0);
    if !(1..=12).contains(&mo)
        || !(1..=31).contains(&da)
        || hh > 23
        || mm > 59
        || ss > 60
        || y < 1970
    {
        return None;
    }
    let days = u64::try_from(days_from_civil(y, mo, da)).ok()?;
    Some((days * 86_400 + hh * 3600 + mm * 60 + ss) * 1000 + milli)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2026-12-11T07:30:00.000Z.
    const T0: u64 = 1_796_974_200_000;

    fn dir(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("larp-achievements-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn utc_round_trips() {
        assert_eq!(utc(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(utc(T0), "2026-12-11T07:30:00.000Z");
        assert_eq!(utc(951_825_600_123), "2000-02-29T12:00:00.123Z");
        for ms in [0, T0, T0 + 86_399_999, 951_825_600_123, 4_102_444_800_000] {
            assert_eq!(parse_utc(&utc(ms)), Some(ms));
        }
        assert_eq!(parse_utc("2026-12-11T07:30:00Z"), Some(T0));
        assert_eq!(parse_utc("2026-13-01T00:00:00Z"), None);
        assert_eq!(parse_utc("garbage"), None);
    }

    #[test]
    fn progress_only_rises_and_repeats_write_nothing() {
        let d = dir("monotonic");
        let mut l = Ledger::open(&d, 0x7952_987A);
        assert_eq!(
            l.record("7", 40, T0).unwrap(),
            Some(Change::Progress {
                id: "7".into(),
                from: 0,
                to: 40
            })
        );
        assert_eq!(l.record("7", 40, T0 + 1).unwrap(), None);
        assert_eq!(l.record("7", 25, T0 + 2).unwrap(), None);
        assert_eq!(l.get("7").unwrap().progress, 40);
        assert_eq!(
            l.record("7", 100, T0 + 3).unwrap(),
            Some(Change::Unlocked { id: "7".into() })
        );
        assert_eq!(l.record("7", 100, T0 + 4).unwrap(), None);
        assert_eq!(l.record("7", 250, T0 + 5).unwrap(), None);
        assert_eq!(l.record("8", 0, T0 + 6).unwrap(), None);
        let e = l.get("7").unwrap();
        assert_eq!(
            (e.progress, e.first_seen, e.unlocked),
            (100, T0, Some(T0 + 3))
        );
        let log = fs::read_to_string(d.join(LOG_FILE)).unwrap();
        let lines: Vec<&str> = log.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(
            lines,
            [
                "2026-12-11T07:30:00.000Z\tPROGRESS\tid=7\tprogress=40%",
                "2026-12-11T07:30:00.003Z\tUNLOCKED\tid=7\tprogress=100%"
            ]
        );
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn everything_survives_a_restart() {
        let d = dir("restart");
        {
            let mut l = Ledger::open(&d, 0x7952_987A);
            l.record("12", 100, T0).unwrap();
            l.record("3", 55, T0 + 10).unwrap();
        }
        let mut l = Ledger::open(&d, 0x7952_987A);
        assert_eq!(l.get("12").unwrap().unlocked, Some(T0));
        assert_eq!(l.get("3").unwrap().progress, 55);
        assert_eq!(l.record("3", 50, T0 + 20).unwrap(), None);
        assert_eq!(l.record("12", 100, T0 + 30).unwrap(), None);
        assert_eq!(
            l.entries()
                .iter()
                .map(|e| e.id.as_str())
                .collect::<Vec<_>>(),
            ["3", "12"]
        );
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_lost_or_damaged_file_loses_nothing() {
        let d = dir("damage");
        {
            let mut l = Ledger::open(&d, 0x7952_987A);
            l.record("1", 100, T0).unwrap();
            l.record("2", 30, T0 + 1).unwrap();
        }
        // The state file gone: the log alone has it all.
        fs::remove_file(d.join(STATE_FILE)).unwrap();
        let l = Ledger::open(&d, 0x7952_987A);
        assert_eq!(l.get("1").unwrap().unlocked, Some(T0));
        assert_eq!(l.get("2").unwrap().progress, 30);
        // The state file damaged: kept aside, not overwritten, nothing lost.
        fs::write(d.join(STATE_FILE), "{ not json").unwrap();
        let mut l = Ledger::open(&d, 0x7952_987A);
        assert_eq!(l.get("1").unwrap().unlocked, Some(T0));
        let aside: Vec<_> = fs::read_dir(&d)
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter(|n| n.starts_with("achievements.json.unreadable-"))
            .collect();
        assert_eq!(aside.len(), 1);
        assert_eq!(fs::read_to_string(d.join(&aside[0])).unwrap(), "{ not json");
        l.record("2", 60, T0 + 2).unwrap();
        // The log gone: the state file alone has it all.
        fs::remove_file(d.join(LOG_FILE)).unwrap();
        let l = Ledger::open(&d, 0x7952_987A);
        assert_eq!(l.get("1").unwrap().unlocked, Some(T0));
        assert_eq!(l.get("2").unwrap().progress, 60);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn the_two_files_merge_to_the_highest_progress_and_earliest_unlock() {
        let d = dir("merge");
        fs::create_dir_all(&d).unwrap();
        fs::write(
            d.join(STATE_FILE),
            r#"{"format":1,"title_id":"7952987A","achievements":[{"id":"5","progress":80,"unlocked":false,"first_seen_utc":"2026-12-11T07:30:00.000Z","updated_utc":"2026-12-11T07:31:00.000Z"}]}"#,
        )
        .unwrap();
        fs::write(
            d.join(LOG_FILE),
            "# header\n2026-12-11T07:29:00.000Z\tPROGRESS\tid=5\tprogress=10%\nnot a line\n2026-12-11T07:40:00.000Z\tUNLOCKED\tid=9\tprogress=100%\n",
        )
        .unwrap();
        let l = Ledger::open(&d, 0x7952_987A);
        let five = l.get("5").unwrap();
        assert_eq!(
            (five.progress, five.first_seen, five.unlocked),
            (80, T0 - 60_000, None)
        );
        assert_eq!(l.get("9").unwrap().unlocked, Some(T0 + 600_000));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn the_state_file_reads_back_with_names() {
        let d = dir("names");
        fs::create_dir_all(&d).unwrap();
        fs::write(
            d.join(META_FILE),
            r#"[{"id":"4","name":"Quote \"this\"","isSecret":true}]"#,
        )
        .unwrap();
        let mut l = Ledger::open(&d, 0x7952_987A);
        l.record("4", 100, T0).unwrap();
        let text = fs::read_to_string(d.join(STATE_FILE)).unwrap();
        let v = json::parse(&text).unwrap();
        let a = &v.get("achievements").unwrap().list().unwrap()[0];
        assert_eq!(a.get("name").and_then(Value::text), Some("Quote \"this\""));
        assert_eq!(
            a.get("unlocked_utc").and_then(Value::text),
            Some("2026-12-11T07:30:00.000Z")
        );
        assert_eq!(parse_state(&text).unwrap()[0].unlocked, Some(T0));
        assert!(
            fs::read_to_string(d.join(LOG_FILE))
                .unwrap()
                .contains("\tname=Quote \"this\"\n")
        );
        assert!(!d.join(format!("{STATE_FILE}.tmp")).exists());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn the_names_file_reads_the_services_own_answer() {
        let service = r#"{"achievements":[{"id":"1","name":"First","description":"Did it.","lockedDescription":"Do it.","isSecret":false,"rewards":[{"value":"15","type":"Gamerscore","valueType":"Int"}]},{"id":"2","name":"Hidden","description":"Spoiler","lockedDescription":"","isSecret":true,"rewards":[]}],"pagingInfo":{}}"#;
        let m = Meta::parse(service).unwrap();
        assert_eq!(m.order, ["1", "2"]);
        let one = m.get("1").unwrap();
        assert_eq!(
            (one.locked_description.as_str(), one.gamerscore, one.secret),
            ("Do it.", Some(15), false)
        );
        assert!(m.get("2").unwrap().secret);
        let plain =
            Meta::parse(r#"[{"id":3,"name":"Three","secret":true,"gamerscore":50}]"#).unwrap();
        assert_eq!(plain.get("3").unwrap().gamerscore, Some(50));
        assert_eq!(Meta::parse("{\"nope\":1}"), None);
    }

    #[test]
    fn ids_sort_as_numbers() {
        let mut ids = vec!["10", "2", "b", "1", "a"];
        ids.sort_by(|a, b| id_order(a, b));
        assert_eq!(ids, ["1", "2", "10", "a", "b"]);
    }
}
