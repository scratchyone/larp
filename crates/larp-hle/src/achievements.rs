//! Achievements the title earns, kept for good.
//!
//! The title reports achievement progress through the Xbox services library
//! it links in: a `POST` to the achievements service's
//! `/users/xuid(..)/achievements/<scid>/update` with
//! `{"achievements":[{"id":..,"percentComplete":..}],..}`. Every such call
//! first asks the user for a token and signature over its method, address
//! and body (`crate::modules::xuser`), and that is where the report is read
//! here. The token is still refused, as with no network: nothing is sent
//! anywhere, and the library writes its own offline copy as on a console.
//!
//! What is read goes into the ledger beside the saves ([`ledger`]), shows a
//! toast when an achievement unlocks ([`toast`]) and is listed in the F10
//! menu's Achievements tab. Only real play is recorded: never while a
//! benchmark runs or any of [`NOT_PLAY`] is set (benchmark routes, scripted
//! input, replays, test applies). Every report is logged, recorded or not.

pub(crate) mod json;
pub(crate) mod ledger;
pub(crate) mod toast;

use std::path::PathBuf;
use std::sync::Mutex;

use json::Value;
use ledger::{Change, Ledger};

/// Variables that make a run something other than a person playing: while
/// any is set (even empty) nothing is recorded and no toast shows.
pub(crate) const NOT_PLAY: [&str; 6] = [
    "LARP_BENCH_ROUTE",
    "LARP_BENCHMARK",
    "LARP_INPUT_SCRIPT",
    "LARP_REPLAY_CAPTURE",
    "LARP_REPLAY_CARD",
    "LARP_TEST_APPLY",
];

/// Why progress is not recorded now, or none for real play. `set` tells
/// whether a variable is set; `benchmark` whether one runs from the menu.
pub(crate) fn not_play_reason(set: impl Fn(&str) -> bool, benchmark: bool) -> Option<&'static str> {
    if let Some(name) = NOT_PLAY.iter().find(|n| set(n)) {
        return Some(name);
    }
    benchmark.then_some("a benchmark is running")
}

fn not_play_now() -> Option<&'static str> {
    not_play_reason(
        |n| larp_core::switch::var_os(n).is_some(),
        crate::benchroute::benchmark::running(),
    )
}

/// A call to the achievements service, as its address reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Call {
    /// Progress reported (`POST .../update`).
    Update,
    /// Anything else (reading the list, mostly).
    Other(String),
}

/// The achievements service's call `method` `url` names, or none for
/// another service.
pub(crate) fn call(method: &str, url: &str) -> Option<Call> {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))?;
    let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
    let host = host.split(':').next().unwrap_or(host);
    if !host.eq_ignore_ascii_case("achievements.xboxlive.com") {
        return None;
    }
    let path = path.split(['?', '#']).next().unwrap_or("");
    if method.eq_ignore_ascii_case("POST")
        && path.contains("/achievements/")
        && path.ends_with("/update")
    {
        Some(Call::Update)
    } else {
        Some(Call::Other(format!(
            "{} /{}",
            method.to_ascii_uppercase(),
            path
        )))
    }
}

/// The (id, percent) pairs an update body reports for title `title` (any
/// title when 0), or none if it is not one.
pub(crate) fn updates(body: &[u8], title: u32) -> Option<Vec<(String, u32)>> {
    let v = json::parse(std::str::from_utf8(body).ok()?)?;
    if let Some(id) = v.get("titleId").and_then(Value::number)
        && title != 0
        && id != f64::from(title)
    {
        return Some(Vec::new());
    }
    let list = v.get("achievements")?.list()?;
    Some(
        list.iter()
            .filter_map(|a| {
                let id = a.get("id").and_then(Value::id)?;
                let p = a.get("percentComplete").and_then(Value::number)?;
                (p >= 0.0).then(|| (id, p.min(100.0) as u32))
            })
            .collect(),
    )
}

struct Kept {
    dir: PathBuf,
    ledger: Ledger,
}

static LEDGER: Mutex<Option<Kept>> = Mutex::new(None);

/// The folder of the running title's data (`<data>\<title id>`): where its
/// settings and saves are.
fn title_dir() -> Option<(PathBuf, u32)> {
    let title = crate::runtime::title();
    let dir = title.storage.parent()?.to_owned();
    (title.id != 0 && !dir.as_os_str().is_empty()).then_some((dir, title.id))
}

fn with_ledger<R>(f: impl FnOnce(&mut Ledger) -> R) -> Option<R> {
    let (dir, id) = title_dir()?;
    let mut kept = LEDGER.lock().unwrap_or_else(|e| e.into_inner());
    if kept.as_ref().is_none_or(|k| k.dir != dir) {
        let ledger = Ledger::open(&dir, id);
        tracing::info!(
            dir = %dir.display(),
            kept = ledger.entries().len(),
            unlocked = ledger.entries().iter().filter(|e| e.unlocked.is_some()).count(),
            named = ledger.meta().by_id.len(),
            "achievements: ledger open"
        );
        *kept = Some(Kept { dir, ledger });
    }
    kept.as_mut().map(|k| f(&mut k.ledger))
}

/// The title asked for a token for `method` `url` with `body`: read an
/// achievements report out of it.
pub(crate) fn token_request(method: &str, url: &str, body: &[u8]) {
    let Some(call) = call(method, url) else {
        return;
    };
    let Call::Update = call else {
        if let Call::Other(what) = call {
            once(what);
        }
        return;
    };
    let title = title_dir().map_or(0, |(_, id)| id);
    let Some(reports) = updates(body, title) else {
        tracing::warn!(
            bytes = body.len(),
            "achievements: an update the layer cannot read, not recorded"
        );
        return;
    };
    let blocked = not_play_now();
    for (id, percent) in reports {
        if let Some(why) = blocked {
            tracing::info!(id = %id, percent, why, "achievements: progress reported, not recorded (not real play)");
            continue;
        }
        let now = ledger::now_ms();
        let done = with_ledger(|l| {
            let change = l.record(&id, percent, now);
            let info = l.meta().get(&id).cloned();
            (change, info)
        });
        match done {
            None => {
                tracing::warn!(id = %id, percent, "achievements: progress reported, no title data folder to keep it in")
            }
            Some((Err(e), _)) => {
                tracing::error!(id = %id, percent, error = %e, "achievements: progress NOT recorded")
            }
            Some((Ok(None), _)) => {
                tracing::info!(id = %id, percent, "achievements: progress reported, already kept")
            }
            Some((Ok(Some(Change::Progress { from, to, .. })), _)) => {
                tracing::info!(id = %id, from, to, "achievements: progress recorded");
            }
            Some((Ok(Some(Change::Unlocked { .. })), info)) => {
                tracing::info!(id = %id, name = info.as_ref().map_or("", |i| i.name.as_str()), "achievements: UNLOCKED, recorded");
                toast::unlocked(&id, info);
            }
        }
    }
}

/// Logs each other kind of call once.
fn once(what: String) {
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&what) {
        tracing::info!(call = %what, "achievements: the title called the achievements service (offline, refused)");
        seen.push(what);
    }
}

/// An achievement as the menu lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Shown {
    pub(crate) id: String,
    /// The name, or none: secret and not unlocked (hidden), or unnamed.
    pub(crate) name: Option<String>,
    pub(crate) description: Option<String>,
    pub(crate) secret: bool,
    pub(crate) progress: u8,
    pub(crate) unlocked: Option<u64>,
    pub(crate) gamerscore: Option<u32>,
}

impl Shown {
    pub(crate) fn hidden(&self) -> bool {
        self.secret && self.unlocked.is_none()
    }
}

/// Every achievement there is to list: those the names file has (in its
/// order) and those kept that it does not; unlocked first (latest first),
/// then in progress (furthest first), then locked. A secret one not yet
/// unlocked shows no name nor description.
pub(crate) fn listed(ledger: &Ledger) -> Vec<Shown> {
    let meta = ledger.meta();
    let mut ids: Vec<String> = meta.order.clone();
    for e in ledger.entries() {
        if meta.get(&e.id).is_none() {
            ids.push(e.id.clone());
        }
    }
    let mut out: Vec<Shown> = ids
        .into_iter()
        .map(|id| {
            let e = ledger.get(&id);
            let info = meta.get(&id);
            let unlocked = e.and_then(|e| e.unlocked);
            let secret = info.is_some_and(|i| i.secret);
            let hide = secret && unlocked.is_none();
            let nonempty = |t: &str| (!t.is_empty()).then(|| t.to_owned());
            Shown {
                name: if hide {
                    None
                } else {
                    info.and_then(|i| nonempty(&i.name))
                },
                description: if hide {
                    None
                } else {
                    info.and_then(|i| {
                        nonempty(if unlocked.is_some() {
                            &i.description
                        } else {
                            &i.locked_description
                        })
                    })
                },
                secret,
                progress: e.map_or(0, |e| e.progress),
                unlocked,
                gamerscore: info.and_then(|i| i.gamerscore),
                id,
            }
        })
        .collect();
    out.sort_by(|a, b| {
        let rank = |s: &Shown| match (s.unlocked, s.progress) {
            (Some(_), _) => 0,
            (None, p) if p > 0 => 1,
            _ => 2,
        };
        rank(a)
            .cmp(&rank(b))
            .then_with(|| b.unlocked.cmp(&a.unlocked))
            .then_with(|| b.progress.cmp(&a.progress))
    });
    out
}

/// The list for the menu (empty without a title folder).
pub(crate) fn shown() -> Vec<Shown> {
    with_ledger(|l| listed(l)).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_update_call_only() {
        let url = "https://achievements.xboxlive.com/users/xuid(2533274792693551)/achievements/00000000-0000-0000-0000-00007952987a/update";
        assert_eq!(call("POST", url), Some(Call::Update));
        assert_eq!(call("post", &format!("{url}?x=1")), Some(Call::Update));
        assert!(matches!(
            call(
                "GET",
                "https://achievements.xboxlive.com/users/xuid(1)/achievements?titleId=1"
            ),
            Some(Call::Other(_))
        ));
        assert_eq!(
            call(
                "POST",
                "https://userpresence.xboxlive.com/users/xuid(1)/devices/current/titles/current"
            ),
            None
        );
        assert_eq!(
            call(
                "POST",
                "https://achievements.xboxlive.com.evil.example/a/achievements/b/update"
            ),
            None
        );
        assert_eq!(call("POST", "not a url"), None);
    }

    #[test]
    fn reads_every_achievement_of_an_update_for_this_title() {
        let body = br#"{"action":"progressUpdate","serviceConfigId":"x","titleId":2035456122,"userId":"1","achievements":[{"id":"12","percentComplete":100},{"id":"3","percentComplete":45},{"id":"","percentComplete":5}]}"#;
        assert_eq!(
            updates(body, 0x7952_987A),
            Some(vec![("12".into(), 100), ("3".into(), 45)])
        );
        assert_eq!(
            updates(body, 0),
            Some(vec![("12".into(), 100), ("3".into(), 45)])
        );
        assert_eq!(updates(body, 0x1234_5678), Some(vec![]));
        assert_eq!(updates(b"not json", 0), None);
        assert_eq!(
            updates(br#"{"achievements":[{"id":7,"percentComplete":250}]}"#, 0),
            Some(vec![("7".into(), 100)])
        );
    }

    #[test]
    fn records_only_real_play() {
        assert_eq!(not_play_reason(|_| false, false), None);
        assert_eq!(
            not_play_reason(|_| false, true),
            Some("a benchmark is running")
        );
        for name in NOT_PLAY {
            assert_eq!(not_play_reason(|n| n == name, false), Some(name));
        }
        assert_eq!(not_play_reason(|n| n == "LARP_HDR", false), None);
    }

    #[test]
    fn secret_achievements_stay_hidden_until_unlocked() {
        let d =
            std::env::temp_dir().join(format!("larp-achievements-listed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join(ledger::META_FILE),
            r#"[{"id":"1","name":"Open","description":"Done.","lockedDescription":"Do it."},
               {"id":"2","name":"Twist","description":"The twist.","isSecret":true},
               {"id":"3","name":"Other twist","description":"Another.","isSecret":true},
               {"id":"4","name":"Grind","description":"Grind.","lockedDescription":"Grind 100."}]"#,
        )
        .unwrap();
        let mut l = Ledger::open(&d, 0x7952_987A);
        l.record("3", 100, 1_000).unwrap();
        l.record("4", 40, 2_000).unwrap();
        l.record("2", 50, 3_000).unwrap();
        l.record("99", 100, 4_000).unwrap();
        let shown = listed(&l);
        let order: Vec<&str> = shown.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(order, ["99", "3", "2", "4", "1"]);
        let by = |id: &str| shown.iter().find(|s| s.id == id).unwrap().clone();
        assert_eq!(
            (by("3").name.as_deref(), by("3").description.as_deref()),
            (Some("Other twist"), Some("Another."))
        );
        assert!(by("2").hidden());
        assert_eq!(
            (by("2").name, by("2").description, by("2").progress),
            (None, None, 50)
        );
        assert_eq!(by("4").description.as_deref(), Some("Grind 100."));
        assert_eq!(by("1").description.as_deref(), Some("Do it."));
        assert_eq!((by("99").name, by("99").unlocked), (None, Some(4_000)));
        let _ = std::fs::remove_dir_all(&d);
    }
}
