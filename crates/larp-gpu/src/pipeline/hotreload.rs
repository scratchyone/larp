//! Shader replacements reloaded while the title runs (`crate::shader_reload`
//! asks): the folder is read again (`crate::shader_replace::rescan`), the
//! changes are put in use together (`crate::shader_replace::commit`), the
//! translations of the programs they change are made again with them
//! (`Shader::current_translation`), and every host pipeline made with one of
//! those programs is made again and put in place of the one in use.
//!
//! All or nothing for each replacement: one whose file the folder refuses
//! keeps what it had (`rescan`); one the host refuses (its bindings are not
//! the translation's, its program then does not translate, or a pipeline
//! that was made with its program before is not made with it) is taken back
//! to what it had, and the pipelines made with it keep the ones in use. A
//! replacement taken away gives its program the translation's code again.
//!
//! The host pipelines are all made first, then put in place at once: the
//! next frame draws with the new ones. One that is replaced is not let go
//! while the card may still run it: the lists recorded with it hold it until
//! they are reset (`crate::host::HostList::keep`), and the layer's own
//! reference goes to the host's retirement (`crate::host::retire`), dropped
//! once every submission running when it was replaced has finished.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::Shader;
use super::host::HostPipeline;
use super::make::{self, Pending};
use crate::shader_replace::{self, Change, ChangeKind};

/// What a reload did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Outcome {
    pub(crate) added: usize,
    pub(crate) modified: usize,
    pub(crate) removed: usize,
    /// Host pipelines made again and put in use.
    pub(crate) pipelines: usize,
    /// Replacements the host refused, taken back to what they had.
    pub(crate) kept: usize,
    /// Each file refused and each replacement taken back, with why.
    pub(crate) errors: Vec<String>,
}

impl Outcome {
    /// Replacements now in use as the folder has them.
    pub(crate) fn shaders(&self) -> usize {
        self.added + self.modified + self.removed
    }
}

/// One reload at a time; and a pipeline made while one ran, made again
/// after it ([`made_during_reload`]).
static ONE: Mutex<()> = Mutex::new(());

/// Reads the folder again and puts what changed in use (the module's doc).
/// `Err` when the folder cannot be read again (or none is used).
pub(crate) fn reload() -> Result<Outcome, String> {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let scan = shader_replace::rescan()?;
    let mut out = Outcome {
        errors: scan.errors,
        ..Outcome::default()
    };
    if scan.changes.is_empty() {
        return Ok(out);
    }
    let all: Vec<&Change> = scan.changes.iter().collect();
    let of = |s: &Shader| {
        all.iter()
            .position(|c| c.hash == s.hash && c.stage == s.stage)
    };

    // The programs translated already: made again below, with the replacements in use then.
    let shaders = super::shaders_where(|s| s.was_translated() && of(s).is_some());
    let had: Vec<bool> = shaders.iter().map(|s| s.translated().is_some()).collect();
    shader_replace::commit(&all, false);
    let mut failed: HashSet<usize> = HashSet::new();
    for (s, had) in shaders.iter().zip(had) {
        let at = of(s).expect("picked by it");
        let _ = shader_replace::take_refusal();
        let now = s.translated().is_some();
        let refused = shader_replace::take_refusal();
        let why = match refused {
            Some(why) if all[at].kind != ChangeKind::Removed => why,
            _ if had && !now => "the program does not translate with it".to_owned(),
            _ => continue,
        };
        if failed.insert(at) {
            out.errors.push(format!(
                "{}.{}: {why}; kept as it was",
                all[at].hash, all[at].stage
            ));
        }
    }

    // Every pipeline made (or found not makeable) with a program that changed, made again.
    let pipelines = make::every_where(|p| {
        p.made_or_failed() && !p.left_out() && p.shaders().iter().any(|s| of(s).is_some())
    });
    let was_made: Vec<bool> = pipelines.iter().map(|p| make::peek(p).is_some()).collect();
    let mut built = build_all(&pipelines);
    let quad: Vec<bool> = pipelines.iter().map(|p| p.is_quad_variant()).collect();
    let changes_of: Vec<Vec<usize>> = pipelines
        .iter()
        .map(|p| p.shaders().iter().filter_map(|s| of(s)).collect())
        .collect();
    let ok: Vec<bool> = built.iter().map(Option::is_some).collect();
    let refused_before = failed.clone();
    let actions = settle(&quad, &was_made, &ok, &changes_of, &mut failed);
    let mut by_pipeline: Vec<usize> = failed.difference(&refused_before).copied().collect();
    by_pipeline.sort_unstable();
    for at in by_pipeline {
        out.errors.push(format!(
            "{}.{}: a pipeline made with it before is not made with it (see the log); kept as it was",
            all[at].hash, all[at].stage
        ));
    }

    // Replacements the host refused: back to what they had, their pipelines with them.
    if !failed.is_empty() {
        let back: Vec<&Change> = failed.iter().map(|&at| all[at]).collect();
        shader_replace::commit(&back, true);
        out.kept = back.len();
    }

    for (i, p) in pipelines.iter().enumerate() {
        let made = match actions[i] {
            Action::Keep => continue,
            Action::Unmake => {
                p.put_made(None);
                continue;
            }
            Action::Put => built[i].take(),
            Action::Again => p.build_again(),
        };
        match made {
            Some(made) => {
                p.put_made(Some(Arc::new(made)));
                out.pipelines += 1;
            }
            None => out.errors.push(format!(
                "a pipeline with {:?} is not made again; the one in use is kept",
                p.shaders()
            )),
        }
    }
    for (at, c) in all.iter().enumerate() {
        if failed.contains(&at) {
            continue;
        }
        match c.kind {
            ChangeKind::Added => out.added += 1,
            ChangeKind::Modified => out.modified += 1,
            ChangeKind::Removed => out.removed += 1,
        }
    }
    Ok(out)
}

/// What becomes of a pipeline made with a program a reload changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    /// The one in use stays: every program of it that changed is taken back.
    Keep,
    /// The one made again goes in.
    Put,
    /// A quad mask variant not made now (its pixel program is replaced): none, drawn whole.
    Unmake,
    /// Made again once the refused replacements are taken back: another of its programs changed.
    Again,
}

/// For each pipeline (a quad mask variant or not, made before or not, made
/// again or not, the changes its programs have, by index), what becomes of
/// it; a replacement a pipeline made before is not made again with goes into
/// `failed` with those the host refused already. All or nothing for each
/// replacement: a pipeline with one that failed keeps the one in use, or is
/// made again with the rest of its changes.
fn settle(
    quad: &[bool],
    was_made: &[bool],
    ok: &[bool],
    changes_of: &[Vec<usize>],
    failed: &mut HashSet<usize>,
) -> Vec<Action> {
    for i in 0..ok.len() {
        if !quad[i] && was_made[i] && !ok[i] {
            failed.extend(&changes_of[i]);
        }
    }
    (0..ok.len())
        .map(|i| {
            let changes = &changes_of[i];
            if changes.iter().any(|at| failed.contains(at)) {
                if changes.iter().all(|at| failed.contains(at)) {
                    Action::Keep
                } else {
                    Action::Again
                }
            } else if ok[i] {
                Action::Put
            } else if quad[i] {
                Action::Unmake
            } else {
                Action::Keep
            }
        })
        .collect()
}

/// A host pipeline made on one thread for another.
struct Made(Option<HostPipeline>);

// SAFETY: D3D12 pipeline states and root signatures are free-threaded.
unsafe impl Send for Made {}

/// Makes the host pipelines of `pipelines` again, some side by side.
fn build_all(pipelines: &[Arc<Pending>]) -> Vec<Option<HostPipeline>> {
    let workers = std::thread::available_parallelism()
        .map_or(2, |n| n.get() / 2)
        .clamp(1, 4)
        .min(pipelines.len().max(1));
    let next = AtomicUsize::new(0);
    let made: Vec<Mutex<Made>> = pipelines.iter().map(|_| Mutex::new(Made(None))).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(p) = pipelines.get(i) else {
                        break;
                    };
                    *made[i].lock().unwrap_or_else(|e| e.into_inner()) = Made(p.build_again());
                }
            });
        }
    });
    made.into_iter()
        .map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()).0)
        .collect()
}

/// A pipeline made while a reload committed (its making began at reload
/// `since`): if one of its programs changed since, made again now with the
/// replacements in use, after the reload under way.
pub(super) fn made_during_reload(p: &Arc<Pending>, since: u64) {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let snap = shader_replace::current();
    if !p
        .shaders()
        .iter()
        .any(|s| snap.changed_at(&s.hash, s.stage) > since)
    {
        return;
    }
    if let Some(made) = p.build_again() {
        p.put_made(Some(Arc::new(made)));
    }
}

/// Puts `val` in `made` as the host pipeline in use (`state`: `states.0`
/// with one, `states.1` without) and hands the one it replaces to the host's
/// retirement, which drops it once every submission running now has finished
/// (`crate::host::retire`); a list recorded with it holds its own reference
/// until it is reset. Whoever took the old one before (a recording thread)
/// keeps it for as long as it holds it.
pub(crate) fn put_made_in<T: 'static>(
    made: &Mutex<Option<Option<Arc<T>>>>,
    state: &AtomicU8,
    states: (u8, u8),
    val: Option<Arc<T>>,
) {
    let new_state = if val.is_some() { states.0 } else { states.1 };
    let old = {
        let mut slot = made.lock().unwrap_or_else(|e| e.into_inner());
        let old = slot.replace(val).flatten();
        state.store(new_state, Ordering::Release);
        old
    };
    if let Some(old) = old {
        crate::host::retire(old);
    }
}

#[cfg(test)]
mod tests {
    use super::{Action, settle};
    use std::collections::HashSet;

    #[test]
    fn a_pipeline_made_again_goes_in_and_one_that_is_not_keeps_the_old_one() {
        // 0: VS+PS with change 0, made again. 1: change 1, made before, not made again.
        // 2: changes 1 and 2 (made again): 1 failed, so made again with 2 alone.
        // 3: change 2 alone, made again. 4: never made, still not: nothing.
        let quad = [false; 5];
        let was_made = [true, true, true, true, false];
        let ok = [true, false, true, true, false];
        let changes = vec![vec![0], vec![1], vec![1, 2], vec![2], vec![0]];
        let mut failed = HashSet::new();
        let actions = settle(&quad, &was_made, &ok, &changes, &mut failed);
        assert_eq!(failed, HashSet::from([1]));
        assert_eq!(
            actions,
            vec![
                Action::Put,
                Action::Keep,
                Action::Again,
                Action::Put,
                Action::Keep
            ]
        );
    }

    #[test]
    fn a_replacement_the_host_refused_keeps_every_pipeline_with_it() {
        let mut failed = HashSet::from([0]);
        let actions = settle(
            &[false, false],
            &[true, true],
            &[true, true],
            &[vec![0], vec![0, 1]],
            &mut failed,
        );
        assert_eq!(actions, vec![Action::Keep, Action::Again]);
        assert_eq!(failed, HashSet::from([0]));
    }

    #[test]
    fn a_quad_mask_variant_with_none_now_is_drawn_whole_and_blames_nothing() {
        let mut failed = HashSet::new();
        let actions = settle(
            &[true, false],
            &[true, true],
            &[false, true],
            &[vec![0], vec![0]],
            &mut failed,
        );
        assert!(failed.is_empty());
        assert_eq!(actions, vec![Action::Unmake, Action::Put]);
    }

    #[test]
    fn a_pipeline_never_made_before_blames_nothing() {
        let mut failed = HashSet::new();
        let actions = settle(&[false], &[false], &[false], &[vec![3]], &mut failed);
        assert!(failed.is_empty());
        assert_eq!(actions, vec![Action::Keep]);
    }
}
