//! The copy sender (`LARP_OPT_ASYNC_COPY`, with `LARP_OPT_COPY_BATCH`): one
//! thread that plans, records and sends each submission's copy-queue batch
//! (the fed heap's copies, taken buffers' and buffer objects' bytes, the
//! pieces') in place of the submitting thread, which only takes the batch
//! and reserves the copy fence's value behind it.
//!
//! A submission's batch was thousands of `CopyBufferRegion` calls (9.3k a
//! frame, 3.4 ms, in a city scene) on the submitting thread while the card
//! waited for its lists. Now the submission's queue goes behind the
//! reserved value at once ([`Host::behind_copies`]: a wait on the card for
//! a value signalled later, which a fence allows), and the submitting
//! thread goes on while the sender records.
//!
//! Order: batches are sent in the order taken (one thread, first in first
//! out), so the copy fence's values are signalled in order and a later
//! batch's bytes land after an earlier one's. Everything else of the
//! submitting thread's on the copy queue (its own copies, the mip handles'
//! copies, a wait, a signal) first waits for the sender to be idle
//! ([`drain`]), so nothing goes on the queue between a reserved value and
//! its signal. What a batch uses (upload memory, staging arenas, the
//! buffers) is kept by its submission, which cannot finish before the
//! batch has run: its queue waits for the batch's value.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{CopyUp, host};

/// A submission's copy-queue batch.
pub(super) struct Job {
    pub(super) number: u64,
    /// The copy fence's value reserved for it.
    pub(super) value: u64,
    /// The tile mappings' fence value the copy queue must wait for first.
    pub(super) tiles: Option<u64>,
    pub(super) pieces: Vec<CopyUp>,
    pub(super) up: Vec<crate::shadow::OwnedSend>,
    pub(super) heap: Option<(Vec<crate::heapfeed::Queued>, ID3D12Resource)>,
}

// SAFETY: D3D12 objects are free-threaded; the rest is owned data the
// submitting thread hands over and no longer touches.
unsafe impl Send for Job {}

/// The sender thread's name.
const SENDER_NAME: &str = "larp copy sender";

struct Line<J> {
    jobs: VecDeque<J>,
    /// Jobs taken and not yet sent (in `jobs` or being sent).
    pending: usize,
}

/// A first-in, first-out line of jobs and the one thread that sends them.
struct Sender<J> {
    line: Mutex<Line<J>>,
    /// Signalled when a job arrives and when the line empties.
    changed: Condvar,
}

impl<J> Sender<J> {
    const fn new() -> Self {
        Self {
            line: Mutex::new(Line {
                jobs: VecDeque::new(),
                pending: 0,
            }),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Line<J>> {
        self.line.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn push(&self, job: J) {
        let mut line = self.lock();
        line.pending += 1;
        line.jobs.push_back(job);
        self.changed.notify_all();
    }

    /// Waits until every job pushed so far has been sent; `waiting` is
    /// called (and what it returns held) only if there is one to wait for.
    fn drain<T>(&self, waiting: impl FnOnce() -> T) {
        let mut line = self.lock();
        if line.pending == 0 {
            return;
        }
        let _w = waiting();
        while line.pending != 0 {
            line = self.changed.wait(line).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Sends the jobs in the order pushed, one at a time, forever; a job
    /// stays pending until `send` has returned.
    fn run(&self, mut send: impl FnMut(J)) -> ! {
        loop {
            let job = {
                let mut line = self.lock();
                loop {
                    if let Some(job) = line.jobs.pop_front() {
                        break job;
                    }
                    line = self.changed.wait(line).unwrap_or_else(|e| e.into_inner());
                }
            };
            send(job);
            let mut line = self.lock();
            line.pending -= 1;
            if line.pending == 0 {
                self.changed.notify_all();
            }
        }
    }
}

fn sender() -> &'static Sender<Job> {
    static SENDER: OnceLock<&'static Sender<Job>> = OnceLock::new();
    SENDER.get_or_init(|| {
        let sender: &'static Sender<Job> = Box::leak(Box::new(Sender::new()));
        std::thread::Builder::new()
            .name(SENDER_NAME.to_owned())
            .spawn(move || sender.run(send_or_fail))
            .expect("the copy sender thread could not start");
        sender
    })
}

/// Hands `job` to the sender.
pub(super) fn push(job: Job) {
    sender().push(job);
}

/// Waits until every batch handed over so far is on the copy queue with
/// its signal (none with the sender off or never used).
pub(super) fn drain() {
    if !crate::perf_flags::opt_async_copy() {
        return;
    }
    debug_assert!(
        std::thread::current().name() != Some(SENDER_NAME),
        "the copy sender waited for itself"
    );
    sender().drain(|| crate::submitzones::part(crate::submitzones::Part::AsyncDrain));
}

/// [`send`]; a panic in it ends the process as a failure does: the batch
/// would otherwise stay pending, and the next [`drain`] (under the
/// submission lock) would wait for it forever.
fn send_or_fail(job: Job) {
    send_catching(job, send, |what| super::fail(format_args!("the copy sender panicked sending a batch ({what})")));
}

/// Sends `job` with `send`; a panic in it is caught and handed, as text, to
/// `failed` (which ends the process in [`send_or_fail`]).
fn send_catching<J>(job: J, send: impl FnOnce(J), failed: impl FnOnce(String)) {
    if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| send(job))) {
        let what = panic
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        failed(what);
    }
}

fn send(job: Job) {
    let Some(host) = host() else {
        super::fail(format_args!("the copy sender has a batch and no host"));
    };
    let _p = crate::submitzones::part(crate::submitzones::Part::Sender);
    if let Some(tiles) = job.tiles {
        host.copy_queue_behind_tiles(tiles);
    }
    host.send_copy_batch(job.number, job.pieces, job.up, job.heap, Some(job.value));
}

#[cfg(test)]
#[path = "copy_async_tests.rs"]
mod tests;
