//! The mip stream (`LARP_OPT_MIP_STREAM=1`; off by default): the streamed
//! mip handles' copies recorded and sent by a thread of their own as their
//! bytes land, instead of by the title's submitting thread at its next
//! submission ([`Host::mips_send`]).
//!
//! While the city streams in, the drain of the mip handles' ops (making the
//! textures it names, recording thousands of uploads and card copies,
//! sending them) costs the submitting thread milliseconds a frame. The
//! stream takes the ops as they are queued (`crate::mips::queue`), in
//! order, records them with the same recorder ([`Host::record_mip_copies`])
//! into a copy list of the same pool, and sends it on a copy queue of its
//! own with a fence of its own. Nothing of what the drain does after the
//! send moves: at the next submission the submitting thread takes the
//! stream's sent batches in order ([`consume`]), puts its graphics and
//! compute queues behind the stream's fence (a wait on the card, not on the
//! CPU, and none at all when the copies are done), and then does exactly
//! what it did after its own send: the textures drained, the shown handles
//! sent with this submission, the upload buffers and the list kept for it,
//! the slots made again. A list of the title's that reads a shown handle's
//! texture runs behind its copies, as before; the same bytes land in the
//! same textures by the same copies.
//!
//! What the stream does not take, it leaves in the queue for the drain, and
//! from that op on it takes nothing more until the drain has run: a copy
//! into a texture that lists may read (one sent, or one the stream has shown
//! and the drain not yet taken), which must wait for the lists before it,
//! and the direct-only ops (tile mappings, GPU detiling). The drain sends
//! those on the copy queue behind the stream's fence
//! ([`copy_queue_behind`]), so every op still runs in its queued order.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::{Host, RecordedMips, Small, fail, keep_copy};

/// Ops recorded into one list at most: bounds how long the submitting
/// thread can wait for a batch under way at its drain.
const BATCH_MOST: usize = 256;

/// How long the thread sleeps with nothing to take before it looks again
/// (it is woken when ops are queued).
const IDLE: Duration = Duration::from_millis(4);

struct Stream {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The fence's last value signalled (after a batch's send).
    sent: AtomicU64,
    state: Mutex<State>,
    wake: Condvar,
}

// SAFETY: D3D12 queues and fences are free-threaded.
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

#[derive(Default)]
struct State {
    /// Batches sent, not yet taken by a drain: the list with its lease,
    /// what it recorded, and the fence value behind it.
    ready: Vec<(Small, RecordedMips, u64)>,
    /// Textures (by address) a batch here showed: lists may read them once
    /// a drain takes the batch, so a later copy into one is the drain's.
    shown: std::collections::HashSet<usize>,
    /// An op the stream does not take is first in the queue: nothing more
    /// is taken until the drain.
    blocked: bool,
}

static STREAM: OnceLock<Option<Stream>> = OnceLock::new();

/// Whether the mip stream is on (`LARP_OPT_MIP_STREAM=1`, with the
/// copy-queue mips path).
pub(super) fn on() -> bool {
    crate::perf_flags::opt_mip_stream() && crate::perf_flags::copy_queue_mips()
}

/// The stream, made (with its thread) the first time it is on and asked.
fn stream() -> Option<&'static Stream> {
    let host = super::host()?;
    STREAM
        .get_or_init(|| {
            if !on() {
                return None;
            }
            // SAFETY: plain object creation on the host's device.
            let made = unsafe {
                (|| -> windows::core::Result<(ID3D12CommandQueue, ID3D12Fence)> {
                    let queue: ID3D12CommandQueue = host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })?;
                    let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                    Ok((queue, fence))
                })()
            };
            let (queue, fence) = match made {
                Ok(made) => made,
                Err(error) => {
                    tracing::warn!(%error, "mip stream: no copy queue of its own; the drain sends the mips' copies");
                    return None;
                }
            };
            tracing::info!("mip stream: on (the mip handles' copies are sent by a thread of their own)");
            Some(Stream { queue, fence, sent: AtomicU64::new(0), state: Mutex::new(State::default()), wake: Condvar::new() })
        })
        .as_ref()
        .inspect(|&s: &&'static Stream| {
            static THREAD: std::sync::Once = std::sync::Once::new();
            THREAD.call_once(|| {
                let started = std::thread::Builder::new()
                    .name("larp: mip stream".into())
                    .spawn(move || run(host, s));
                if let Err(error) = started {
                    tracing::warn!(%error, "mip stream: no thread; the drain sends every mip copy");
                }
            });
        })
}

/// Ops were queued (`crate::mips::queue`): the stream looks now.
pub(crate) fn queued() {
    if let Some(Some(s)) = STREAM.get() {
        s.wake.notify_one();
    }
}

/// Whether the stream takes `op` now: not a direct-only op, not a copy
/// into a texture lists may read. A show marks its texture so.
fn takes(op: &crate::mips::Op, shown: &mut std::collections::HashSet<usize>) -> bool {
    use crate::mips::Op;
    let readable = |into: &std::sync::Arc<crate::texevents::Hosted>| {
        into.was_sent() || shown.contains(&(std::sync::Arc::as_ptr(into) as usize))
    };
    match op {
        Op::Upload { into, .. } | Op::Copy { into, .. } => !readable(into),
        Op::Shows { hosted, .. } => {
            shown.insert(std::sync::Arc::as_ptr(hosted) as usize);
            true
        }
        Op::MapTiles { .. } | Op::GpuDetile { .. } | Op::UnmapMips { .. } => false,
    }
}

fn run(host: &'static Host, s: &'static Stream) {
    loop {
        // The textures the next ops name are made first, outside the
        // state: a drain waits for a batch being recorded, and making a
        // texture takes tens of microseconds (made once; the recording
        // finds it made).
        for hosted in crate::mips::peek_textures(BATCH_MOST) {
            let _ = hosted.texture(crate::texevents::Maker::Thread);
        }
        let mut state = s.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.blocked || !crate::mips::has_ops() {
            drop(s.wake.wait_timeout(state, IDLE).unwrap_or_else(|e| e.into_inner()));
            continue;
        }
        let State { shown, blocked, .. } = &mut *state;
        let (ops, stopped) = crate::mips::take_while(BATCH_MOST, |op| takes(op, shown));
        if stopped {
            *blocked = true;
        }
        if ops.is_empty() {
            continue;
        }
        let _zone = larp_tracy::zone!("mip stream: a batch");
        let began = std::time::Instant::now();
        let Some((lease, list)) = host.copy_list() else {
            fail(format_args!("no copy list for the mip stream"));
        };
        let recorded = match host.record_mip_copies(&list, &ops, crate::texevents::Maker::Thread) {
            Ok(recorded) => recorded,
            Err(e) => fail(format_args!("the mip stream's copies could not be recorded ({e})")),
        };
        let value = s.sent.load(Ordering::Relaxed) + 1;
        // SAFETY: a list recorded above on a copy allocator; our queue and
        // fence; the host's copy fence at a value signalled (or reserved to
        // be) on the host's copy queue.
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                list.Close()?;
                // The textures this copies from may have been filled by the
                // drain on the host's copy queue.
                let copies = host.copy_sent.load(Ordering::Acquire);
                if copies > 0 && host.copy_fence.GetCompletedValue() < copies {
                    s.queue.Wait(&host.copy_fence, copies)?;
                }
                s.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                s.queue.Signal(&s.fence, value)
            })()
        };
        if let Err(e) = sent {
            fail(format_args!("the mip stream's copies could not be sent ({e})"));
        }
        s.sent.store(value, Ordering::Release);
        STREAMED[0].fetch_add(1, Ordering::Relaxed);
        STREAMED[1].fetch_add(ops.len() as u64, Ordering::Relaxed);
        STREAMED[2].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        state.ready.push(((lease, list), recorded, value));
        drop(state);
        drop(ops);
    }
}

/// Batches and ops the stream sent since the start, and its microseconds
/// recording and sending them.
static STREAMED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// At the drain of submission `number`, before it takes the ops left
/// (`crate::mips::take`): the stream's sent batches, in order, finished
/// as the drain finishes its own (`Host::mip_copies_sent`), with every
/// host queue behind the stream's fence from here on. The stream takes
/// nothing while the drain holds the guard returned.
pub(super) fn consume(number: u64) -> Option<StateGuard> {
    let host = super::host()?;
    let s = stream()?;
    let mut state = s.state.lock().unwrap_or_else(|e| e.into_inner());
    let ready = std::mem::take(&mut state.ready);
    state.shown.clear();
    state.blocked = false;
    if let Some(&(_, _, last)) = ready.last() {
        // SAFETY: plain query; our fence at a value signalled on our queue.
        if unsafe { s.fence.GetCompletedValue() } < last {
            for q in [crate::queues::GRAPHICS, crate::queues::COMPUTE] {
                // SAFETY: a host queue waiting on our fence's signalled value.
                if let Err(e) = unsafe { host.queues[q].Wait(&s.fence, last) } {
                    fail(format_args!("a host queue could not be told to wait for the mip stream ({e})"));
                }
            }
        }
    }
    for (small, recorded, _) in ready {
        keep_copy(number, small);
        Host::mip_copies_sent(number, recorded);
    }
    Some(StateGuard(state, s))
}

/// The stream's state held by a drain ([`consume`]); the stream is woken
/// when it goes.
pub(super) struct StateGuard(#[allow(dead_code)] MutexGuard<'static, State>, &'static Stream);

impl Drop for StateGuard {
    fn drop(&mut self) {
        self.1.wake.notify_one();
    }
}

/// Puts the host's copy queue behind everything the stream sent (the
/// drain's copies may read textures the stream filled). No lock: the
/// drain holds the stream's state.
pub(super) fn copy_queue_behind(host: &Host) {
    let Some(Some(s)) = STREAM.get() else { return };
    let last = s.sent.load(Ordering::Acquire);
    // SAFETY: plain query; the host's copy queue waiting on our fence's
    // signalled value.
    unsafe {
        if last > 0 && s.fence.GetCompletedValue() < last {
            if let Err(e) = host.copy_queue.Wait(&s.fence, last) {
                fail(format_args!("the copy queue could not be told to wait for the mip stream ({e})"));
            }
        }
    }
}

/// Puts the stream's batches on the stream tape.
pub(crate) fn tape_group() {
    crate::streamtape::group("mipstream", &STREAMED, &["batches", "ops", "us"]);
}

#[cfg(test)]
mod tests {
    use super::takes;
    use crate::mips::{Op, take_prefix};
    use crate::texevents::Hosted;
    use std::collections::HashSet;

    fn copy(from: &std::sync::Arc<Hosted>, into: &std::sync::Arc<Hosted>) -> Op {
        Op::Copy { from: from.clone(), into: into.clone(), subresources: vec![(0, 0)] }
    }

    fn shows(handle: u64, hosted: &std::sync::Arc<Hosted>) -> Op {
        Op::Shows { handle, hosted: hosted.clone() }
    }

    fn into_of(op: &Op) -> usize {
        match op {
            Op::Copy { into, .. } | Op::Upload { into, .. } => std::sync::Arc::as_ptr(into) as usize,
            Op::Shows { hosted, .. } => std::sync::Arc::as_ptr(hosted) as usize,
            _ => 0,
        }
    }

    /// The stream takes ops in their queued order up to the first copy into
    /// a texture it has shown itself (lists may read it once the drain takes
    /// the batch): that op and every one after it stay, first in the queue,
    /// for the drain.
    #[test]
    fn a_copy_into_a_texture_the_stream_showed_stops_the_batch_and_stays_first() {
        let (old, a, b) = (Hosted::unmade_for_test(), Hosted::unmade_for_test(), Hosted::unmade_for_test());
        let mut ops = vec![copy(&old, &a), shows(1, &a), copy(&old, &b), copy(&a, &a), shows(2, &b)];
        let order: Vec<usize> = ops.iter().map(into_of).collect();
        let mut shown = HashSet::new();
        let (taken, stopped) = take_prefix(&mut ops, 256, |op| takes(op, &mut shown));
        assert!(stopped);
        assert_eq!(taken.iter().map(into_of).collect::<Vec<_>>(), order[..3]);
        assert_eq!(ops.iter().map(into_of).collect::<Vec<_>>(), order[3..]);
    }

    /// A copy into a texture a drain has already sent (lists may be reading
    /// it now) is never the stream's.
    #[test]
    fn a_copy_into_a_sent_texture_is_left_for_the_drain() {
        let (old, sent) = (Hosted::unmade_for_test(), Hosted::unmade_for_test());
        sent.set_sent(7);
        let mut ops = vec![copy(&old, &sent), shows(1, &sent)];
        let mut shown = HashSet::new();
        let (taken, stopped) = take_prefix(&mut ops, 256, |op| takes(op, &mut shown));
        assert!(stopped && taken.is_empty() && ops.len() == 2);
    }

    /// A batch ends at its size without stopping the stream; the rest stays
    /// queued in order.
    #[test]
    fn a_batch_ends_at_its_size_without_stopping() {
        let old = Hosted::unmade_for_test();
        let targets: Vec<_> = (0..5).map(|_| Hosted::unmade_for_test()).collect();
        let mut ops: Vec<Op> = targets.iter().map(|t| copy(&old, t)).collect();
        let order: Vec<usize> = ops.iter().map(into_of).collect();
        let mut shown = HashSet::new();
        let (taken, stopped) = take_prefix(&mut ops, 3, |op| takes(op, &mut shown));
        assert!(!stopped);
        assert_eq!(taken.iter().map(into_of).collect::<Vec<_>>(), order[..3]);
        assert_eq!(ops.iter().map(into_of).collect::<Vec<_>>(), order[3..]);
    }
}
