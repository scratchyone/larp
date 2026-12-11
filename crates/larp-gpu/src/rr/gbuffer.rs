//! Watches `OMSetRenderTargets` bindings to track the title's G-buffer pass at render
//! size (or any pass named by `LARP_DLSS_RR_GBUFFER` / `LARP_RR_GBUFFER`), plus optional
//! `LARP_DLSS_RR_PROBE=<n>` / `LARP_RR_PROBE=<n>` binding dump to inspect target formats on
//! unknown scenes/builds.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use super::Map;

const MAX_TRACKED_SIZES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Slot {
    resource: usize,
    view_format: u32,
    format: u32,
    width: u64,
    height: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Bound {
    pub frame: u64,
    pub slots: Vec<usize>,
    pub size: [u32; 2],
}

/// Latest matched G-buffer binding per distinct `(width, height)` so secondary MRT passes
/// sharing the same format signature (e.g. 1024x1024 reflection probe / cubemap passes)
/// never clobber the main render-size G-buffer while dynamic resolution scaling still hits.
static LATEST: Mutex<Vec<Bound>> = Mutex::new(Vec::new());

fn record_bound(entries: &mut Vec<Bound>, bound: Bound) {
    if let Some(existing) = entries.iter_mut().find(|e| e.size == bound.size) {
        *existing = bound;
        return;
    }
    if entries.len() >= MAX_TRACKED_SIZES
        && let Some((oldest_idx, _)) = entries.iter().enumerate().min_by_key(|(_, e)| e.frame)
    {
        entries.swap_remove(oldest_idx);
    }
    entries.push(bound);
}

fn latest_for_in(entries: &[Bound], size: [u32; 2]) -> Option<Bound> {
    entries.iter().find(|e| e.size == size).cloned()
}

fn freshest_in(entries: &[Bound]) -> Option<Bound> {
    entries.iter().max_by_key(|e| e.frame).cloned()
}

pub(crate) fn latest_for(size: [u32; 2]) -> Option<Bound> {
    let entries = LATEST.lock().unwrap_or_else(|e| e.into_inner());
    latest_for_in(&entries, size)
}

pub(crate) fn latest() -> Option<Bound> {
    let entries = LATEST.lock().unwrap_or_else(|e| e.into_inner());
    freshest_in(&entries)
}

pub(crate) fn pass_key(formats: &[u32]) -> String {
    let formats: Vec<String> = formats
        .iter()
        .map(|&f| {
            if f == 0 {
                "_".to_owned()
            } else {
                f.to_string()
            }
        })
        .collect();
    format!("pass:{}", formats.join("/"))
}

pub(crate) fn active() -> bool {
    super::asked() || probe_frames().is_some()
}

fn probe_frames() -> Option<u64> {
    static FRAMES: OnceLock<Option<u64>> = OnceLock::new();
    *FRAMES.get_or_init(|| {
        let val = super::first_env(&["LARP_DLSS_RR_PROBE", "LARP_RR_PROBE", "DARNER_RR_PROBE"])?;
        match val.trim().parse::<u64>().ok()? {
            0 => None,
            1 => Some(120),
            n => Some(n.min(10_000)),
        }
    })
}

fn probe_dir() -> PathBuf {
    ["LARP_DLSS_RR_PROBE_DIR", "LARP_RR_PROBE_DIR"]
        .into_iter()
        .find_map(std::env::var_os)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
}

#[derive(Default)]
struct Entry {
    count: u64,
    first_order: usize,
    last_frame: u64,
    depth_format: u32,
    depth_resource: usize,
    example: Vec<Slot>,
}

struct Probe {
    frames: u64,
    first_frame: Option<u64>,
    finished: bool,
    bindings: u64,
    entries: BTreeMap<String, Entry>,
}

static PROBE: Mutex<Option<Probe>> = Mutex::new(None);
const G_BUFFER_LIKE: (usize, u64, u32) = (3, 640, 360);

fn looks_like_gbuffer(slots: &[Slot]) -> bool {
    let live = slots.iter().filter(|s| s.resource != 0).collect::<Vec<_>>();
    live.len() >= G_BUFFER_LIKE.0
        && live
            .iter()
            .all(|s| s.width >= G_BUFFER_LIKE.1 && s.height >= G_BUFFER_LIKE.2)
}

fn fits(slots: &[Slot], map: &Map, has_depth: bool) -> Option<[u32; 2]> {
    if !has_depth || slots.len() != map.pass.len() {
        return None;
    }
    if !slots
        .iter()
        .zip(&map.pass)
        .all(|(s, &f)| (s.resource == 0 && f == 0) || (s.resource != 0 && s.view_format == f))
    {
        return None;
    }
    let mut size: Option<[u32; 2]> = None;
    for (_, slot) in map.slots() {
        let s = slots.get(slot)?;
        if s.resource == 0 {
            return None;
        }
        let target = [u32::try_from(s.width).ok()?, s.height];
        if *size.get_or_insert(target) != target {
            return None;
        }
    }
    size
}

fn record_probe(
    frame: u64,
    slots: &[Slot],
    depth_resource: usize,
    depth_format: u32,
    key: &str,
    frames: u64,
) {
    let report;
    {
        let mut guard = PROBE.lock().unwrap_or_else(|e| e.into_inner());
        let probe = guard.get_or_insert_with(|| Probe {
            frames,
            first_frame: None,
            finished: false,
            bindings: 0,
            entries: BTreeMap::new(),
        });
        if probe.finished {
            return;
        }
        if probe.first_frame.is_none() {
            if !looks_like_gbuffer(slots) {
                return;
            }
            probe.first_frame = Some(frame);
        }
        let first = probe.first_frame.unwrap();
        if frame < first + probe.frames {
            probe.bindings += 1;
            let order = probe.entries.len();
            let entry = probe
                .entries
                .entry(key.to_owned())
                .or_insert_with(|| Entry {
                    first_order: order,
                    ..Default::default()
                });
            entry.count += 1;
            entry.last_frame = frame;
            entry.depth_format = depth_format;
            entry.depth_resource = depth_resource;
            entry.example = slots.to_vec();
            return;
        }
        probe.finished = true;
        let mut rows: Vec<(&String, &Entry)> = probe.entries.iter().collect();
        rows.sort_by_key(|(_, e)| (std::cmp::Reverse(e.count), e.first_order));
        let mut out = String::new();
        let _ = writeln!(
            out,
            "# Ray Reconstruction G-buffer probe: {} bindings across frames {first}..{}",
            probe.bindings,
            first + probe.frames
        );
        for (k, e) in rows {
            let _ = writeln!(
                out,
                "{}  (count={}, order={}, last_frame={}, depth={:#x} f{})",
                k, e.count, e.first_order, e.last_frame, e.depth_resource, e.depth_format
            );
            for (i, s) in e.example.iter().enumerate() {
                let _ = writeln!(
                    out,
                    "  slot {i}: res={:#x} view=f{} tex=f{} {}x{}",
                    s.resource, s.view_format, s.format, s.width, s.height
                );
            }
        }
        report = Some((first, first + probe.frames - 1, out));
    }
    if let Some((start, end, body)) = report {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let path = probe_dir().join(format!("rr-gbuffer-{secs}.txt"));
        match std::fs::write(&path, body) {
            Ok(()) => {
                tracing::info!(path = %path.display(), frames = format_args!("{start}..={end}"), "LARP_DLSS_RR_PROBE: wrote G-buffer bindings")
            }
            Err(e) => {
                tracing::warn!(path = %path.display(), "LARP_DLSS_RR_PROBE: write failed: {e}")
            }
        }
    }
}

/// Inspects an `OMSetRenderTargets` binding with `(resource_address, rtv_view_format)` per slot.
pub(crate) fn bound(slots: &[(usize, u32)], depth_resource: usize, depth_format: u32) {
    let want_rr = super::asked() && matches!(super::map(), Some(Ok(_)));
    let want_probe = probe_frames();
    if !want_rr && want_probe.is_none() {
        return;
    }
    let resolved: Vec<Slot> = slots
        .iter()
        .map(|&(resource, view_format)| {
            let Some(held) = crate::resource::held_texture(resource) else {
                return Slot {
                    resource: 0,
                    view_format: 0,
                    format: 0,
                    width: 0,
                    height: 0,
                };
            };
            let Some(host_tex) = crate::resource::host_copy_made(held.get()) else {
                return Slot {
                    resource: 0,
                    view_format: 0,
                    format: 0,
                    width: 0,
                    height: 0,
                };
            };
            // SAFETY: live host texture while `held` keeps the title resource referenced.
            let desc = unsafe { host_tex.texture.GetDesc() };
            Slot {
                resource,
                view_format: if view_format != 0 {
                    view_format
                } else {
                    desc.Format.0 as u32
                },
                format: desc.Format.0 as u32,
                width: desc.Width,
                height: desc.Height,
            }
        })
        .collect();
    let frame = crate::queue::presented() + 1;
    let formats: Vec<u32> = resolved
        .iter()
        .map(|s| if s.resource == 0 { 0 } else { s.view_format })
        .collect();
    let key = pass_key(&formats);
    if want_rr
        && let Some(Ok(map)) = super::map()
        && let Some(size) = fits(&resolved, map, depth_resource != 0)
    {
        static LOGGED_SIZES: Mutex<Vec<[u32; 2]>> = Mutex::new(Vec::new());
        let first_for_size = {
            let mut logged = LOGGED_SIZES.lock().unwrap_or_else(|e| e.into_inner());
            if logged.contains(&size) {
                false
            } else {
                if logged.len() < MAX_TRACKED_SIZES {
                    logged.push(size);
                }
                true
            }
        };
        if first_for_size {
            let slot_desc: Vec<(usize, u32, u32)> = resolved
                .iter()
                .enumerate()
                .map(|(i, s)| (i, s.view_format, s.format))
                .collect();
            tracing::info!(pass = %key, ?size, slots = ?slot_desc, "Ray Reconstruction: G-buffer pass matched");
        }
        let mut entries = LATEST.lock().unwrap_or_else(|e| e.into_inner());
        record_bound(
            &mut entries,
            Bound {
                frame,
                slots: resolved.iter().map(|s| s.resource).collect(),
                size,
            },
        );
    }
    if let Some(frames) = want_probe
        && crate::dlss::evaluated_count() > 0
    {
        record_probe(frame, &resolved, depth_resource, depth_format, &key, frames);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_slot(res: usize, fmt: u32, w: u64, h: u32) -> Slot {
        Slot {
            resource: res,
            view_format: fmt,
            format: fmt,
            width: w,
            height: h,
        }
    }

    #[test]
    fn fits_matches_built_in_gbuffer_and_rejects_mismatches() {
        let map = Map::parse(super::super::BUILT_IN).unwrap();
        let good = [
            mk_slot(1, 29, 2048, 1152),
            mk_slot(2, 28, 2048, 1152),
            mk_slot(3, 28, 2048, 1152),
            mk_slot(4, 28, 2048, 1152),
            mk_slot(5, 34, 2048, 1152),
            mk_slot(6, 28, 2048, 1152),
        ];
        assert_eq!(fits(&good, &map, true), Some([2048, 1152]));
        assert_eq!(fits(&good, &map, false), None);

        let mut bad_size = good;
        bad_size[2].height = 1080;
        assert_eq!(fits(&bad_size, &map, true), None);

        let mut bad_fmt = good;
        bad_fmt[0].view_format = 28;
        assert_eq!(fits(&bad_fmt, &map, true), None);
    }

    #[test]
    fn pass_key_formats_null_slots_as_underscores() {
        assert_eq!(pass_key(&[29, 28, 0, 34]), "pass:29/28/_/34");
    }

    #[test]
    fn looks_like_gbuffer_checks_min_count_and_resolution() {
        let small = [
            mk_slot(1, 29, 320, 180),
            mk_slot(2, 28, 320, 180),
            mk_slot(3, 28, 320, 180),
        ];
        assert!(!looks_like_gbuffer(&small));
        let ok = [
            mk_slot(1, 29, 1920, 1080),
            mk_slot(2, 28, 1920, 1080),
            mk_slot(3, 28, 1920, 1080),
        ];
        assert!(looks_like_gbuffer(&ok));
    }

    #[test]
    fn probe_pass_at_different_size_does_not_clobber_render_gbuffer() {
        let mut entries = Vec::new();
        record_bound(
            &mut entries,
            Bound {
                frame: 100,
                slots: vec![1, 2, 3, 4, 5, 6],
                size: [1920, 1088],
            },
        );
        // Secondary 1024x1024 reflection probe / minimap pass bound later in the same frame:
        record_bound(
            &mut entries,
            Bound {
                frame: 100,
                slots: vec![11, 12, 13, 14, 15, 16],
                size: [1024, 1024],
            },
        );
        let main = latest_for_in(&entries, [1920, 1088]).expect("main G-buffer preserved");
        assert_eq!(main.slots, vec![1, 2, 3, 4, 5, 6]);
        let probe = latest_for_in(&entries, [1024, 1024]).expect("probe entry tracked separately");
        assert_eq!(probe.slots, vec![11, 12, 13, 14, 15, 16]);
        // Dynamic resolution change creates a new slot without losing the previous one:
        record_bound(
            &mut entries,
            Bound {
                frame: 101,
                slots: vec![21, 22, 23, 24, 25, 26],
                size: [1728, 972],
            },
        );
        assert_eq!(latest_for_in(&entries, [1728, 972]).unwrap().frame, 101);
        assert_eq!(latest_for_in(&entries, [1920, 1088]).unwrap().frame, 100);
    }
}
