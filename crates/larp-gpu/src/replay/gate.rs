//! In a live capture, the card's state is read at a present (the window's
//! `card.pack`, the golden oracle's frames) on the presenting thread while
//! the title's other threads go on. A submission of theirs that reached
//! the card during the read would put the next frame's work into what is
//! read as this frame's end. The gate holds the title's submissions (queue
//! executes, from their recording wrapper's start to its end) while a read
//! runs, and the read waits for those under way (HOME-3145).
//!
//! The read waits at most [`PATIENCE`] for submissions under way (one of
//! them may wait for the presenting thread); past it, it goes on without
//! the gate and says so, as before the gate.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{RwLock, RwLockReadGuard, TryLockError};
use std::time::{Duration, Instant};

/// How long a read waits for the submissions under way.
pub(crate) const PATIENCE: Duration = Duration::from_secs(2);

static GATE: RwLock<()> = RwLock::new(());
/// A read wants the gate: new submissions wait for it before they enter.
static CLOSING: AtomicBool = AtomicBool::new(false);
static OPENED_WITHOUT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static HELD: RefCell<Vec<RwLockReadGuard<'static, ()>>> = const { RefCell::new(Vec::new()) };
}

/// A title submission begins (its wrapper, before the layer's method).
pub(crate) fn submission_begins() {
    while CLOSING.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_micros(200));
    }
    let guard = GATE.read().unwrap_or_else(|e| e.into_inner());
    HELD.with(|h| h.borrow_mut().push(guard));
}

/// The submission [`submission_begins`] began has returned.
pub(crate) fn submission_ends() {
    HELD.with(|h| drop(h.borrow_mut().pop()));
}

/// Runs `read` with no title submission under way or entering. Whether
/// the gate was had (false: `read` ran without it, after [`PATIENCE`]).
pub(crate) fn closed<R>(read: impl FnOnce() -> R) -> (R, bool) {
    CLOSING.store(true, Ordering::Release);
    let until = Instant::now() + PATIENCE;
    let guard = loop {
        match GATE.try_write() {
            Ok(g) => break Some(g),
            Err(TryLockError::Poisoned(p)) => break Some(p.into_inner()),
            Err(TryLockError::WouldBlock) if Instant::now() < until => {
                std::thread::sleep(Duration::from_micros(200))
            }
            Err(TryLockError::WouldBlock) => break None,
        }
    };
    if guard.is_none() {
        let n = OPENED_WITHOUT.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::warn!(
            times = n,
            "replay capture: a title submission stayed under way; the card's state is read without the gate"
        );
        CLOSING.store(false, Ordering::Release);
    }
    let had = guard.is_some();
    let out = read();
    drop(guard);
    CLOSING.store(false, Ordering::Release);
    (out, had)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_waits_for_a_submission_under_way_and_holds_new_ones() {
        submission_begins();
        let (_, had) = std::thread::scope(|s| {
            let t = s.spawn(|| {
                let started = Instant::now();
                closed(|| started.elapsed())
            });
            std::thread::sleep(Duration::from_millis(50));
            submission_ends();
            t.join().unwrap()
        });
        assert!(had);
        let order = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|s| {
            let order = &order;
            closed(|| {
                s.spawn(move || {
                    submission_begins();
                    order.lock().unwrap().push("submission");
                    submission_ends();
                });
                std::thread::sleep(Duration::from_millis(50));
                order.lock().unwrap().push("read");
            });
        });
        assert_eq!(*order.lock().unwrap(), ["read", "submission"]);
    }
}
