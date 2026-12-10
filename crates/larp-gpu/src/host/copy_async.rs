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

struct Line {
    jobs: VecDeque<Job>,
    /// Jobs taken and not yet sent (in `jobs` or being sent).
    pending: usize,
}

struct Sender {
    line: Mutex<Line>,
    /// Signalled when a job arrives and when the line empties.
    changed: Condvar,
}

fn sender() -> &'static Sender {
    static SENDER: OnceLock<&'static Sender> = OnceLock::new();
    SENDER.get_or_init(|| {
        let sender: &'static Sender =
            Box::leak(Box::new(Sender { line: Mutex::new(Line { jobs: VecDeque::new(), pending: 0 }), changed: Condvar::new() }));
        std::thread::Builder::new()
            .name(SENDER_NAME.to_owned())
            .spawn(move || run(sender))
            .expect("the copy sender thread could not start");
        sender
    })
}

/// Hands `job` to the sender.
pub(super) fn push(job: Job) {
    let s = sender();
    let mut line = s.line.lock().unwrap_or_else(|e| e.into_inner());
    line.pending += 1;
    line.jobs.push_back(job);
    s.changed.notify_all();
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
    let s = sender();
    let mut line = s.line.lock().unwrap_or_else(|e| e.into_inner());
    if line.pending == 0 {
        return;
    }
    let _p = crate::submitzones::part(crate::submitzones::Part::AsyncDrain);
    while line.pending != 0 {
        line = s.changed.wait(line).unwrap_or_else(|e| e.into_inner());
    }
}

fn run(s: &'static Sender) {
    loop {
        let job = {
            let mut line = s.line.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = line.jobs.pop_front() {
                    break job;
                }
                line = s.changed.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(host) = host() else {
            super::fail(format_args!("the copy sender has a batch and no host"));
        };
        {
            let _p = crate::submitzones::part(crate::submitzones::Part::Sender);
            if let Some(tiles) = job.tiles {
                host.copy_queue_behind_tiles(tiles);
            }
            host.send_copy_batch(job.number, job.pieces, job.up, job.heap, Some(job.value));
        }
        let mut line = s.line.lock().unwrap_or_else(|e| e.into_inner());
        line.pending -= 1;
        if line.pending == 0 {
            s.changed.notify_all();
        }
    }
}
