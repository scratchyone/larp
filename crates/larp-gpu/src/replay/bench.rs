//! What a replay writes besides the oracle (HOME-3059): the card's time of
//! each frame by list and pass (`timing.csv`, [`super::timing`]) and the
//! presented picture (`present/<frame>.png`, `present.tsv`).
//!
//! The player calls [`Bench::frame_begin`] before it plays a frame's calls
//! and [`Bench::frame_end`] once the frame's work is done on the card.
//!
//! A replay's output folder:
//! - `timing.csv`: every frame of every repeat.
//! - `present/<frame>.png`: the picture the frame presented, from the
//!   first repeat, as `crate::screenshot` takes it (8-bit sRGB; an HDR
//!   frame tone-mapped).
//! - `present.tsv`: `frame, repeat, width, height, blake3 of the PNG's
//!   pixels`, for every repeat (a later repeat that differs is the
//!   player's own nondeterminism).

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// How a capture plays (`larp replay`).
#[derive(Clone, Debug)]
pub struct PlayOptions {
    /// The window's frames to play, `[first, end)` counted from the
    /// window's first; all of them when `None`.
    pub frames: Option<(u64, u64)>,
    /// How many times the frames play (the oracle and pictures are the
    /// first time's; the timing is every time's).
    pub repeat: u32,
    /// Where the output goes.
    pub out: PathBuf,
}

/// How long a frame's end waits for its lists' timestamps and its picture
/// once the card is done (they land on threads of their own).
const PATIENCE: Duration = Duration::from_secs(5);

/// The timing and picture writer of one replay.
pub struct Bench {
    out: PathBuf,
    timing: std::fs::File,
    present: std::fs::File,
    shot: Option<u64>,
    timed: bool,
}

impl Bench {
    /// Makes the output folder and its files (any earlier run's there are
    /// replaced).
    pub fn open(out: &Path) -> anyhow::Result<Bench> {
        use anyhow::Context;
        std::fs::create_dir_all(out.join("present")).with_context(|| format!("making {}", out.display()))?;
        let mut timing = std::fs::File::create(out.join("timing.csv")).context("timing.csv")?;
        writeln!(timing, "{}", super::timing::HEADER)?;
        let mut present = std::fs::File::create(out.join("present.tsv")).context("present.tsv")?;
        writeln!(present, "frame\trepeat\twidth\theight\tpixels_blake3")?;
        Ok(Bench { out: out.to_path_buf(), timing, present, shot: None, timed: false })
    }

    /// Before frame `frame`'s calls play, time `repeat`.
    pub fn frame_begin(&mut self, frame: u64, repeat: u32) {
        let _ = frame;
        self.timed = crate::gpuprof::replay_frame_begin();
        if !self.timed {
            tracing::warn!(frame, repeat, "replay: the frame's lists are not timed (a capture is under way, or no timestamp heap)");
        }
        self.shot = Some(crate::screenshot::request());
    }

    /// Once frame `frame`'s work is done on the card: its timing rows and
    /// its picture.
    pub fn frame_end(&mut self, frame: u64, repeat: u32) -> anyhow::Result<()> {
        if self.timed
            && let Some(capture) = crate::gpuprof::replay_frame_end(PATIENCE)
        {
            if capture.lists_missing != 0 || capture.marks_dropped != 0 {
                tracing::warn!(
                    frame,
                    repeat,
                    lists_missing = capture.lists_missing,
                    marks_dropped = capture.marks_dropped,
                    "replay: the frame's timing is not whole"
                );
            }
            let rows = super::timing::rows(&capture, frame, repeat);
            self.timing.write_all(super::timing::csv(&rows).as_bytes())?;
        }
        self.timed = false;
        if let Some(ticket) = self.shot.take() {
            match crate::screenshot::wait(ticket, PATIENCE) {
                Ok(shot) => {
                    let hash = super::png::pixels_hash(&shot.png).unwrap_or_default();
                    writeln!(self.present, "{frame}\t{repeat}\t{}\t{}\t{hash}", shot.width, shot.height)?;
                    if repeat == 0 {
                        std::fs::write(self.out.join("present").join(format!("{frame:06}.png")), &shot.png)?;
                    }
                }
                Err(e) => {
                    crate::screenshot::cancel(ticket);
                    tracing::warn!(frame, repeat, error = %e, "replay: no picture of the frame");
                }
            }
        }
        Ok(())
    }

    /// Writes what is buffered.
    pub fn finish(mut self) -> anyhow::Result<()> {
        self.timing.flush()?;
        self.present.flush()?;
        Ok(())
    }
}

/// The open PIX events of a title list, outermost first, as the pass a
/// replayed stretch is under (`crate::cardzones::title_records`): one
/// name kept for the process per distinct path.
pub(crate) fn pass_scope(open: &[String]) -> Option<&'static str> {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static NAMES: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
    if open.is_empty() {
        return None;
    }
    let path = open.join("/");
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let names = names.get_or_insert_with(HashSet::new);
    if let Some(&kept) = names.get(path.as_str()) {
        return Some(kept);
    }
    let kept: &'static str = Box::leak(path.into_boxed_str());
    names.insert(kept);
    Some(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_is_its_open_events_joined_and_kept_once() {
        assert_eq!(pass_scope(&[]), None);
        let a = pass_scope(&["Frame".into(), "Shadows".into()]).unwrap();
        assert_eq!(a, "Frame/Shadows");
        let b = pass_scope(&["Frame".into(), "Shadows".into()]).unwrap();
        assert!(std::ptr::eq(a, b), "one name per path: marks tell scopes apart by address");
    }
}
